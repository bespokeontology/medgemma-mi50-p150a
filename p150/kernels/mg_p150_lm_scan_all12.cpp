// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma Single-Launch 12-Slice Direct-L1 Min-Heap LM-Head Scanner + Top-64 (BRISC)
// Scans 12 core-local L1 matmul slices in registers without softcap (final_logit_softcap=null)
// and reduces across 43 (TP2) or 86 (TP1) cores to top64_out_l1_ (+ optional full logits_row0_dram_).

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

namespace {

union U32F32 {
    uint32_t u;
    float f;
};

FORCE_INLINE float bf16_to_f32(uint16_t b) {
    U32F32 v;
    v.u = uint32_t(b) << 16;
    return v.f;
}

FORCE_INLINE uint16_t f32_to_bf16_rne(float f) {
    U32F32 v;
    v.f = f;
    const uint32_t u = v.u;
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

FORCE_INLINE float exp_f32_exact(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    constexpr float inv_ln2 = 1.4426950408889634f;
    constexpr float ln2_hi  = 0.693145751953125f;
    constexpr float ln2_lo  = 1.428606765330187e-6f;
    const float kf = x * inv_ln2;
    const int32_t k = (kf >= 0.0f) ? int32_t(kf + 0.5f) : int32_t(kf - 0.5f);
    const float fk = float(k);
    const float r = (x - fk * ln2_hi) - fk * ln2_lo;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
                    r * (0.041666668f + r * (0.0083333338f + r * 0.0013888889f)))));
    U32F32 sc;
    sc.u = uint32_t(k + 127) << 23;
    return p * sc.f;
}

FORCE_INLINE uint16_t softcap_30_bf16(uint16_t b) {
    const float x = bf16_to_f32(b);
    const float z = x * (1.0f / 30.0f);
    const float az = (z < 0.0f) ? -z : z;
    float sc = 0.0f;
    if (az >= 12.0f) {
        sc = (z < 0.0f) ? -30.0f : 30.0f;
    } else {
        const float e = exp_f32_exact(-2.0f * az);
        const float t = (1.0f - e) / (1.0f + e);
        sc = (z < 0.0f) ? (-30.0f * t) : (30.0f * t);
    }
    return f32_to_bf16_rne(sc);
}

FORCE_INLINE uint32_t bf16_sort_key(uint16_t b) {
    return (b & 0x8000u) ? (uint32_t(~b) & 0xFFFFu) : (uint32_t(b) | 0x8000u);
}

FORCE_INLINE void heap64_replace_min(uint32_t* h_pk, uint32_t* h_id, uint32_t new_pk, uint32_t new_id) {
    const uint32_t new_k = new_pk >> 16;
    uint32_t i = 0u;
    while (true) {
        uint32_t l = (i << 1) + 1u;
        if (l >= 64u) break;
        uint32_t r = l + 1u;
        uint32_t best = l;
        uint32_t best_k = h_pk[l] >> 16;
        if (r < 64u) {
            const uint32_t rk = h_pk[r] >> 16;
            if (rk < best_k) { best = r; best_k = rk; }
        }
        if (best_k >= new_k) break;
        h_pk[i] = h_pk[best];
        h_id[i] = h_id[best];
        i = best;
    }
    h_pk[i] = new_pk;
    h_id[i] = new_id;
}

}  // namespace

void kernel_main() {
    const uint32_t step_in_addr   = get_arg_val<uint32_t>(0);
    const uint32_t card_id_addr   = get_arg_val<uint32_t>(1);
    const uint32_t row0_dram_addr = get_arg_val<uint32_t>(2);
    const uint32_t top64_out_addr = get_arg_val<uint32_t>(3);
    const uint32_t core_c         = get_arg_val<uint32_t>(4);
    const uint32_t grp_x          = get_arg_val<uint32_t>(5);
    const uint32_t grp_y          = get_arg_val<uint32_t>(6);
    const uint32_t red0_x         = get_arg_val<uint32_t>(7);
    const uint32_t red0_y         = get_arg_val<uint32_t>(8);
    const uint32_t n_cores        = get_arg_val<uint32_t>(9);  // 43 (TP2) or 86 (TP1)
    const uint32_t tp_vocab       = get_arg_val<uint32_t>(10); // 131072 (TP2) or 262144 (TP1)
    uint32_t lm_addrs[12];
    for (uint32_t s = 0u; s < 12u; ++s) lm_addrs[s] = get_arg_val<uint32_t>(11u + s);

    constexpr uint32_t kStepInBytes = 64u;
    constexpr uint32_t kCoreTiles   = 8u;
    constexpr uint32_t kCoreCols    = 256u;
    constexpr uint32_t kTopK        = 64u;
    constexpr uint32_t kGrpSize     = 6u;
    const uint32_t slice_cols       = n_cores * kCoreCols;
    const uint32_t n_grps           = (n_cores + kGrpSize - 1u) / kGrpSize;

    constexpr auto step_args = TensorAccessorArgs<0>();
    constexpr auto cid_args  = TensorAccessorArgs<step_args.next_compile_time_args_offset(), step_args.next_common_runtime_args_offset()>();
    constexpr auto row0_args = TensorAccessorArgs<cid_args.next_compile_time_args_offset(), cid_args.next_common_runtime_args_offset()>();
    constexpr auto out_args  = TensorAccessorArgs<row0_args.next_compile_time_args_offset(), row0_args.next_common_runtime_args_offset()>();

    const auto step_acc = TensorAccessor(step_args, step_in_addr,   kStepInBytes);
    const auto cid_acc  = TensorAccessor(cid_args,  card_id_addr,   64u);
    const auto row0_acc = TensorAccessor(row0_args, row0_dram_addr, tp_vocab * 2u);
    const auto out_acc  = TensorAccessor(out_args,  top64_out_addr, 512u);

    cb_reserve_back(0, 1);
    const uint32_t base_l1    = get_write_ptr(0);
    const uint32_t ctrl_l1    = base_l1;
    const uint32_t cid_l1     = base_l1 + 64u;
    const uint32_t logits_l1  = base_l1 + 128u;   // 512 B
    const uint32_t my_out_l1  = base_l1 + 640u;   // 512 B
    const uint32_t fin_out_l1 = base_l1 + 1152u;  // 512 B
    const uint32_t grp_tk_l1  = base_l1 + 1664u;  // 6 * 512 = 3072 B
    const uint32_t red_tk_l1  = base_l1 + 4736u;  // <= 15 * 512 = 7680 B (total <= 12416 B)

    noc_async_read(step_acc.get_noc_addr(0u, 0u), ctrl_l1, 64u);
    noc_async_read(cid_acc.get_noc_addr(0u, 0u),  cid_l1,  64u);

    uint32_t my_pk[kTopK];
    uint32_t my_id[kTopK];
    for (uint32_t k = 0u; k < kTopK; ++k) {
        my_pk[k] = 0x0000FF80u; // -inf BF16
        my_id[k] = 0u;
    }

    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t write_full = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ctrl_l1)[3];
    const uint32_t card_id    = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cid_l1)[0];

    uint32_t min_key = my_pk[0] >> 16;
    volatile tt_l1_ptr uint16_t* full_dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(logits_l1);

    // Note: since final_logit_softcap(30) is strictly monotonic, heap64 selection in BF16 order
    // matches post-softcap order; softcap_30_bf16 is applied on all exported winners and row0_dram!
    if (write_full == 0u) {
        for (uint32_t s = 0u; s < 12u; ++s) {
            const uint32_t local_col_start = s * slice_cols + core_c * kCoreCols;
            if (local_col_start >= tp_vocab) continue;
            const uint32_t valid_cols = (local_col_start + kCoreCols <= tp_vocab)
                ? kCoreCols : (tp_vocab - local_col_start);
            const uint32_t card_vocab_base = card_id * tp_vocab + local_col_start;
            const uint32_t slice_addr = lm_addrs[s];

            if (valid_cols == kCoreCols) {
                for (uint32_t t = 0u; t < kCoreTiles; ++t) {
                    const uint32_t base_col = card_vocab_base + t * 32u;
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(slice_addr + t * 1024u);
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(slice_addr + t * 1024u + 512u);
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t w = p0[j];
                        if (min_key >= 0x8000u && (w & 0x80008000u) == 0x80008000u) continue;
                        const uint32_t r0 = w & 0xFFFFu;
                        const uint32_t k0 = (r0 & 0x8000u) ? ((~r0) & 0xFFFFu) : (r0 | 0x8000u);
                        if (k0 > min_key) {
                            heap64_replace_min(my_pk, my_id, (k0 << 16) | r0, base_col + (j << 1));
                            min_key = my_pk[0] >> 16;
                        }
                        const uint32_t r1 = w >> 16;
                        const uint32_t k1 = (r1 & 0x8000u) ? ((~r1) & 0xFFFFu) : (r1 | 0x8000u);
                        if (k1 > min_key) {
                            heap64_replace_min(my_pk, my_id, (k1 << 16) | r1, base_col + (j << 1) + 1u);
                            min_key = my_pk[0] >> 16;
                        }
                    }
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t w = p1[j];
                        if (min_key >= 0x8000u && (w & 0x80008000u) == 0x80008000u) continue;
                        const uint32_t r0 = w & 0xFFFFu;
                        const uint32_t k0 = (r0 & 0x8000u) ? ((~r0) & 0xFFFFu) : (r0 | 0x8000u);
                        if (k0 > min_key) {
                            heap64_replace_min(my_pk, my_id, (k0 << 16) | r0, base_col + 16u + (j << 1));
                            min_key = my_pk[0] >> 16;
                        }
                        const uint32_t r1 = w >> 16;
                        const uint32_t k1 = (r1 & 0x8000u) ? ((~r1) & 0xFFFFu) : (r1 | 0x8000u);
                        if (k1 > min_key) {
                            heap64_replace_min(my_pk, my_id, (k1 << 16) | r1, base_col + 16u + (j << 1) + 1u);
                            min_key = my_pk[0] >> 16;
                        }
                    }
                }
            } else {
                uint32_t col = 0u;
                for (uint32_t t = 0u; t < kCoreTiles && col < valid_cols; ++t) {
                    const uint16_t* tp = reinterpret_cast<const uint16_t*>(slice_addr + t * 1024u);
                    for (uint32_t j = 0u; j < 16u && col < valid_cols; ++j, ++col) {
                        const uint16_t raw = tp[j];
                        const uint32_t key = bf16_sort_key(raw);
                        if (key > min_key) {
                            heap64_replace_min(my_pk, my_id, (key << 16) | uint32_t(raw), card_vocab_base + col);
                            min_key = my_pk[0] >> 16;
                        }
                    }
                    for (uint32_t j = 0u; j < 16u && col < valid_cols; ++j, ++col) {
                        const uint16_t raw = tp[256u + j];
                        const uint32_t key = bf16_sort_key(raw);
                        if (key > min_key) {
                            heap64_replace_min(my_pk, my_id, (key << 16) | uint32_t(raw), card_vocab_base + col);
                            min_key = my_pk[0] >> 16;
                        }
                    }
                }
            }
        }
    } else {
        for (uint32_t s = 0u; s < 12u; ++s) {
            const uint32_t local_col_start = s * slice_cols + core_c * kCoreCols;
            if (local_col_start >= tp_vocab) continue;
            const uint32_t valid_cols = (local_col_start + kCoreCols <= tp_vocab)
                ? kCoreCols : (tp_vocab - local_col_start);
            const uint32_t card_vocab_base = card_id * tp_vocab + local_col_start;
            const uint32_t slice_addr = lm_addrs[s];

            uint32_t col = 0u;
            for (uint32_t t = 0u; t < kCoreTiles && col < valid_cols; ++t) {
                const uint16_t* tp = reinterpret_cast<const uint16_t*>(slice_addr + t * 1024u);
                for (uint32_t j = 0u; j < 16u && col < valid_cols; ++j, ++col) {
                    const uint16_t raw = softcap_30_bf16(tp[j]);
                    full_dst[col] = raw;
                    const uint32_t key = bf16_sort_key(raw);
                    if (key > min_key) {
                        heap64_replace_min(my_pk, my_id, (key << 16) | uint32_t(raw), card_vocab_base + col);
                        min_key = my_pk[0] >> 16;
                    }
                }
                for (uint32_t j = 0u; j < 16u && col < valid_cols; ++j, ++col) {
                    const uint16_t raw = softcap_30_bf16(tp[256u + j]);
                    full_dst[col] = raw;
                    const uint32_t key = bf16_sort_key(raw);
                    if (key > min_key) {
                        heap64_replace_min(my_pk, my_id, (key << 16) | uint32_t(raw), card_vocab_base + col);
                        min_key = my_pk[0] >> 16;
                    }
                }
            }
            if (valid_cols > 0u) {
                noc_async_write(logits_l1, row0_acc.get_noc_addr(0u, local_col_start * 2u), valid_cols * 2u);
                noc_async_write_barrier();
            }
        }
    }

    const uint32_t grp_id    = core_c / kGrpSize;
    const uint32_t grp_slot  = core_c - grp_id * kGrpSize;
    const uint32_t grp_count = ((grp_id + 1u) * kGrpSize <= n_cores) ? kGrpSize : (n_cores - grp_id * kGrpSize);
    const uint32_t sem_grp   = get_semaphore(0u);
    const uint32_t sem_fin   = get_semaphore(1u);

    if (grp_slot != 0u) {
        volatile tt_l1_ptr uint32_t* mout = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_out_l1);
        for (uint32_t k = 0u; k < kTopK; ++k) {
            mout[k]         = my_pk[k];
            mout[kTopK + k] = my_id[k];
        }
        noc_async_write(my_out_l1, get_noc_addr(grp_x, grp_y, grp_tk_l1 + grp_slot * 512u), 512u);
        noc_async_writes_flushed();
        noc_semaphore_inc(get_noc_addr(grp_x, grp_y, sem_grp), 1u);
        noc_async_write_barrier();
        return;
    }

    if (grp_count > 1u) {
        volatile tt_l1_ptr uint32_t* sg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_grp);
        noc_semaphore_wait(sg, grp_count - 1u);
        noc_semaphore_set(sg, 0u);
        invalidate_l1_cache();

        uint32_t g_min = my_pk[0] >> 16;
        for (uint32_t s = 1u; s < grp_count; ++s) {
            const volatile tt_l1_ptr uint32_t* cp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(grp_tk_l1 + s * 512u);
            const volatile tt_l1_ptr uint32_t* ci = cp + kTopK;
            for (uint32_t k = 0u; k < kTopK; ++k) {
                const uint32_t pk = cp[k];
                if ((pk >> 16) > g_min) {
                    heap64_replace_min(my_pk, my_id, pk, ci[k]);
                    g_min = my_pk[0] >> 16;
                }
            }
        }
    }

    if (grp_id != 0u) {
        volatile tt_l1_ptr uint32_t* mout = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_out_l1);
        for (uint32_t k = 0u; k < kTopK; ++k) {
            mout[k]         = my_pk[k];
            mout[kTopK + k] = my_id[k];
        }
        noc_async_write(my_out_l1, get_noc_addr(red0_x, red0_y, red_tk_l1 + grp_id * 512u), 512u);
        noc_async_writes_flushed();
        noc_semaphore_inc(get_noc_addr(red0_x, red0_y, sem_fin), 1u);
        noc_async_write_barrier();
        return;
    }

    {
        volatile tt_l1_ptr uint32_t* sf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_fin);
        noc_semaphore_wait(sf, n_grps - 1u);
        noc_semaphore_set(sf, 0u);
        invalidate_l1_cache();

        uint32_t g_min = my_pk[0] >> 16;
        for (uint32_t g = 1u; g < n_grps; ++g) {
            const volatile tt_l1_ptr uint32_t* cp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(red_tk_l1 + g * 512u);
            const volatile tt_l1_ptr uint32_t* ci = cp + kTopK;
            for (uint32_t k = 0u; k < kTopK; ++k) {
                const uint32_t pk = cp[k];
                if ((pk >> 16) > g_min) {
                    heap64_replace_min(my_pk, my_id, pk, ci[k]);
                    g_min = my_pk[0] >> 16;
                }
            }
        }

        for (uint32_t i = 1u; i < kTopK; ++i) {
            const uint32_t pk = my_pk[i];
            const uint32_t id = my_id[i];
            int32_t j = int32_t(i) - 1;
            while (j >= 0 && ((my_pk[j] >> 16) < (pk >> 16) ||
                              ((my_pk[j] >> 16) == (pk >> 16) && my_id[j] > id))) {
                my_pk[j + 1] = my_pk[j];
                my_id[j + 1] = my_id[j];
                --j;
            }
            my_pk[j + 1] = pk;
            my_id[j + 1] = id;
        }

        volatile tt_l1_ptr float* out_vals  = reinterpret_cast<volatile tt_l1_ptr float*>(fin_out_l1);
        volatile tt_l1_ptr int32_t* out_ids = reinterpret_cast<volatile tt_l1_ptr int32_t*>(fin_out_l1 + kTopK * 4u);
        for (uint32_t k = 0u; k < kTopK; ++k) {
            const uint16_t raw = uint16_t(my_pk[k] & 0xFFFFu);
            out_vals[k] = bf16_to_f32(write_full == 0u ? softcap_30_bf16(raw) : raw);
            out_ids[k]  = int32_t(my_id[k]);
        }

        noc_async_write(fin_out_l1, out_acc.get_noc_addr(0u, 0u), 512u);
    }
    noc_async_write_barrier();
}
