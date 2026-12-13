// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma On-Device Multi-Token Prefill HeadNorm + RoPE + KV Update Kernel (BRISC)
// Runs across up to 96 cores: each core handles strided (tile_row tm, head_role 0..q_tp+2*kv_tp-1) tasks,
// writing Q_sdpa [1, q_tp, M_pad, hd], K_sdpa [1, kv_tp, M_pad, hd], V_sdpa [1, kv_tp, M_pad, hd]
// AND simultaneously populating kv_k / kv_v (1024-ring sliding or linear global cache)!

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

FORCE_INLINE float rsqrt_f32_exact(float x) {
    U32F32 v;
    v.f = x;
    v.u = 0x5F375A86u - (v.u >> 1);
    float y = v.f;
    const float xh = 0.5f * x;
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    return y;
}

}  // namespace

void kernel_main() {
    const uint32_t qkv_addr      = get_arg_val<uint32_t>(0);
    const uint32_t qnorm_addr    = get_arg_val<uint32_t>(1);
    const uint32_t knorm_addr    = get_arg_val<uint32_t>(2);
    const uint32_t rope_addr     = get_arg_val<uint32_t>(3);
    const uint32_t q_sdpa_addr   = get_arg_val<uint32_t>(4);
    const uint32_t k_sdpa_addr   = get_arg_val<uint32_t>(5);
    const uint32_t v_sdpa_addr   = get_arg_val<uint32_t>(6);
    const uint32_t kv_k_addr     = get_arg_val<uint32_t>(7);
    const uint32_t kv_v_addr     = get_arg_val<uint32_t>(8);
    const uint32_t core_id       = get_arg_val<uint32_t>(9);
    const uint32_t num_cores     = get_arg_val<uint32_t>(10);
    const uint32_t m_tokens      = get_arg_val<uint32_t>(11);
    const uint32_t m_tiles       = get_arg_val<uint32_t>(12);
    const uint32_t pos_start     = get_arg_val<uint32_t>(13);
    const uint32_t is_full       = get_arg_val<uint32_t>(14);
    const uint32_t layer_idx     = get_arg_val<uint32_t>(15);
    const uint32_t q_tp          = get_arg_val<uint32_t>(16); // 8 (26B), 4 or 8 (E4B)
    const uint32_t kv_tp         = get_arg_val<uint32_t>(17); // 4/1 (26B), 1 or 2 (E4B)
    const uint32_t hd            = get_arg_val<uint32_t>(18); // 256 or 512
    const uint32_t kv_slot_tiles = get_arg_val<uint32_t>(19); // 32 (W=1024), 16 (W=512), or max_ctx/32 (global)
    const uint32_t k_eq_v        = get_arg_val<uint32_t>(20); // 1 on 26B global layers
    const uint32_t is_kv_shared  = get_arg_val<uint32_t>(21); // 1 on E4B KV-shared layers

    constexpr float kEps = 1e-6f;
    const uint32_t dht            = hd >> 5;
    const uint32_t half           = hd >> 1;
    const uint32_t rope_ang       = is_full ? (hd >> 3) : half; // 64 (D=512, 25% partial) or 128 (D=256)
    const uint32_t rope_row_bytes = hd * 4u; // cos[half] + sin[half] FP32
    const uint32_t n_roles        = is_kv_shared ? q_tp : (q_tp + 2u * kv_tp);
    const uint32_t qkv_proj_roles = is_kv_shared ? q_tp : (q_tp + (k_eq_v ? 1u : 2u) * kv_tp);
    const uint32_t qkv_wt         = qkv_proj_roles * dht;
    const float inv_hd            = 1.0f / static_cast<float>(hd);

    constexpr auto qkv_args = TensorAccessorArgs<0>();
    constexpr auto qn_args  = TensorAccessorArgs<qkv_args.next_compile_time_args_offset(), qkv_args.next_common_runtime_args_offset()>();
    constexpr auto kn_args  = TensorAccessorArgs<qn_args.next_compile_time_args_offset(), qn_args.next_common_runtime_args_offset()>();
    constexpr auto rp_args  = TensorAccessorArgs<kn_args.next_compile_time_args_offset(), kn_args.next_common_runtime_args_offset()>();
    constexpr auto qs_args  = TensorAccessorArgs<rp_args.next_compile_time_args_offset(), rp_args.next_common_runtime_args_offset()>();
    constexpr auto ks_args  = TensorAccessorArgs<qs_args.next_compile_time_args_offset(), qs_args.next_common_runtime_args_offset()>();
    constexpr auto vs_args  = TensorAccessorArgs<ks_args.next_compile_time_args_offset(), ks_args.next_common_runtime_args_offset()>();
    constexpr auto kvk_args = TensorAccessorArgs<vs_args.next_compile_time_args_offset(), vs_args.next_common_runtime_args_offset()>();
    constexpr auto kvv_args = TensorAccessorArgs<kvk_args.next_compile_time_args_offset(), kvk_args.next_common_runtime_args_offset()>();

    const auto qkv_acc = TensorAccessor(qkv_args, qkv_addr,    2048u);
    const auto qn_acc  = TensorAccessor(qn_args,  qnorm_addr,  512u * 4u);
    const auto kn_acc  = TensorAccessor(kn_args,  knorm_addr,  512u * 4u);
    const auto rp_acc  = TensorAccessor(rp_args,  rope_addr,   rope_row_bytes);
    const auto qs_acc  = TensorAccessor(qs_args,  q_sdpa_addr, 2048u);
    const auto ks_acc  = TensorAccessor(ks_args,  k_sdpa_addr, 2048u);
    const auto vs_acc  = TensorAccessor(vs_args,  v_sdpa_addr, 2048u);
    const auto kvk_acc = TensorAccessor(kvk_args, kv_k_addr,   2048u);
    const auto kvv_acc = TensorAccessor(kvv_args, kv_v_addr,   2048u);

    cb_reserve_back(0, 1);
    const uint32_t base_l1  = get_write_ptr(0);
    const uint32_t qn_l1    = base_l1;                  // 2048 B (<= 512 floats)
    const uint32_t kn_l1    = base_l1 + 2048u;          // 2048 B
    const uint32_t rp_l1    = base_l1 + 4096u;          // 2048 B
    float* tmp_f32          = reinterpret_cast<float*>(base_l1 + 6144u); // 2048 B
    const uint32_t tiles_l1 = base_l1 + 8192u;          // 2 * 16 * 2048 = 65536 B (total = 73728 B)

    noc_async_read(qn_acc.get_noc_addr(layer_idx, 0u), qn_l1, hd * 4u);
    if (!is_kv_shared) {
        noc_async_read(kn_acc.get_noc_addr(layer_idx, 0u), kn_l1, hd * 4u);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr float* qnw  = reinterpret_cast<const volatile tt_l1_ptr float*>(qn_l1);
    const volatile tt_l1_ptr float* knw  = reinterpret_cast<const volatile tt_l1_ptr float*>(kn_l1);
    const volatile tt_l1_ptr float* rcos = reinterpret_cast<const volatile tt_l1_ptr float*>(rp_l1);
    const volatile tt_l1_ptr float* rsin = rcos + half;

    const uint32_t total_tasks   = m_tiles * n_roles;
    const uint32_t valid_tiles   = (m_tokens + 31u) >> 5;
    const uint32_t sliding_tiles = kv_slot_tiles;
    const uint32_t sliding_tmask = sliding_tiles - 1u;
    const uint32_t sliding_win   = sliding_tiles * 32u;

    for (uint32_t task = core_id; task < total_tasks; task += num_cores) {
        const uint32_t tm   = task / n_roles;
        const uint32_t role = task - tm * n_roles;
        const bool is_q = (role < q_tp);
        const bool is_k = (!is_kv_shared && role >= q_tp && role < q_tp + kv_tp);
        const bool is_v = (!is_kv_shared && role >= q_tp + kv_tp);

        const uint32_t src_role = (is_v && k_eq_v != 0u) ? (role - kv_tp) : role;
        const uint32_t src_base = tm * qkv_wt + src_role * dht;
        for (uint32_t t = 0u; t < dht; ++t) {
            noc_async_read_tile(src_base + t, qkv_acc, tiles_l1 + t * 2048u);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        const volatile tt_l1_ptr float* nw = is_q ? qnw : (is_k ? knw : nullptr);

        for (uint32_t r = 0u; r < 32u; ++r) {
            const uint32_t m_idx  = tm * 32u + r;
            const uint32_t r_face = (r >= 16u) ? 512u : 0u;
            const uint32_t rr_u16 = (r & 15u) * 16u;

            if (m_idx >= m_tokens) {
                for (uint32_t t = 0u; t < dht; ++t) {
                    volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tiles_l1 + t * 2048u);
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        tp[r_face + rr_u16 + c]        = 0u;
                        tp[r_face + 256u + rr_u16 + c] = 0u;
                    }
                }
                continue;
            }

            if (!is_v) {
                const uint32_t pos = pos_start + m_idx;
                noc_async_read(rp_acc.get_noc_addr(pos, 0u), rp_l1, rope_row_bytes);
            }

            float ss = 0.0f;
            for (uint32_t t = 0u; t < dht; ++t) {
                const volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(tiles_l1 + t * 2048u);
                const uint32_t col0 = t * 32u;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const float v0 = bf16_to_f32(tp[r_face + rr_u16 + c]);
                    const float v1 = bf16_to_f32(tp[r_face + 256u + rr_u16 + c]);
                    tmp_f32[col0 + c]       = v0;
                    tmp_f32[col0 + 16u + c] = v1;
                    ss += v0 * v0 + v1 * v1;
                }
            }
            if (!is_v) {
                noc_async_read_barrier();
                invalidate_l1_cache();
            }

            const float inv = rsqrt_f32_exact(ss * inv_hd + kEps);
            if (nw != nullptr) {
                for (uint32_t d = 0u; d < hd; ++d) {
                    tmp_f32[d] *= inv * nw[d];
                }
            } else {
                // Weightless Gemma 4 V-norm
                for (uint32_t d = 0u; d < hd; ++d) {
                    tmp_f32[d] *= inv;
                }
            }
            if (!is_v) {
                for (uint32_t j = 0u; j < rope_ang; ++j) {
                    const float x0 = tmp_f32[j];
                    const float x1 = tmp_f32[j + half];
                    const float cs = rcos[j];
                    const float sn = rsin[j];
                    tmp_f32[j]        = x0 * cs - x1 * sn;
                    tmp_f32[j + half] = x1 * cs + x0 * sn;
                }
            }

            for (uint32_t t = 0u; t < dht; ++t) {
                volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tiles_l1 + t * 2048u);
                const uint32_t col0 = t * 32u;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    tp[r_face + rr_u16 + c]        = f32_to_bf16_rne(tmp_f32[col0 + c]);
                    tp[r_face + 256u + rr_u16 + c] = f32_to_bf16_rne(tmp_f32[col0 + 16u + c]);
                }
            }
        }

        if (is_q) {
            const uint32_t q_dst_base = (role * m_tiles + tm) * dht;
            for (uint32_t t = 0u; t < dht; ++t) {
                noc_async_write_tile(q_dst_base + t, qs_acc, tiles_l1 + t * 2048u);
            }
        } else {
            const uint32_t kh = is_v ? (role - q_tp - kv_tp) : (role - q_tp);
            const uint32_t sdpa_dst_base = (kh * m_tiles + tm) * dht;
            for (uint32_t t = 0u; t < dht; ++t) {
                if (is_k) noc_async_write_tile(sdpa_dst_base + t, ks_acc, tiles_l1 + t * 2048u);
                else      noc_async_write_tile(sdpa_dst_base + t, vs_acc, tiles_l1 + t * 2048u);
            }
            const bool write_cache = is_full
                ? (tm < valid_tiles)
                : (tm < valid_tiles && (valid_tiles <= sliding_tiles || tm + sliding_tiles >= valid_tiles));
            if (write_cache) {
                const uint32_t rem = m_tokens & 31u;
                if (!is_full && m_tokens > sliding_win && tm + 1u == valid_tiles && rem != 0u) {
                    noc_async_write_barrier();
                    const uint32_t tm_prev = tm - sliding_tiles;
                    const uint32_t prev_src_base = tm_prev * qkv_wt + src_role * dht;
                    const uint32_t prev_tiles_l1 = tiles_l1 + 16u * 2048u;
                    for (uint32_t t = 0u; t < dht; ++t) {
                        noc_async_read_tile(prev_src_base + t, qkv_acc, prev_tiles_l1 + t * 2048u);
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();

                    for (uint32_t r = rem; r < 32u; ++r) {
                        const uint32_t r_face = (r >= 16u) ? 512u : 0u;
                        const uint32_t rr_u16 = (r & 15u) * 16u;
                        if (is_k) {
                            const uint32_t pos_prev = pos_start + tm_prev * 32u + r;
                            noc_async_read(rp_acc.get_noc_addr(pos_prev, 0u), rp_l1, rope_row_bytes);
                        }
                        float ss = 0.0f;
                        for (uint32_t t = 0u; t < dht; ++t) {
                            const volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(prev_tiles_l1 + t * 2048u);
                            const uint32_t col0 = t * 32u;
                            for (uint32_t c = 0u; c < 16u; ++c) {
                                const float v0 = bf16_to_f32(tp[r_face + rr_u16 + c]);
                                const float v1 = bf16_to_f32(tp[r_face + 256u + rr_u16 + c]);
                                tmp_f32[col0 + c]       = v0;
                                tmp_f32[col0 + 16u + c] = v1;
                                ss += v0 * v0 + v1 * v1;
                            }
                        }
                        if (is_k) {
                            noc_async_read_barrier();
                            invalidate_l1_cache();
                        }
                        const float inv = rsqrt_f32_exact(ss * inv_hd + kEps);
                        if (is_k) {
                            for (uint32_t d = 0u; d < hd; ++d) {
                                tmp_f32[d] *= inv * knw[d];
                            }
                            for (uint32_t j = 0u; j < rope_ang; ++j) {
                                const float x0 = tmp_f32[j];
                                const float x1 = tmp_f32[j + half];
                                const float cs = rcos[j];
                                const float sn = rsin[j];
                                tmp_f32[j]        = x0 * cs - x1 * sn;
                                tmp_f32[j + half] = x1 * cs + x0 * sn;
                            }
                        } else {
                            for (uint32_t d = 0u; d < hd; ++d) {
                                tmp_f32[d] = bf16_to_f32(f32_to_bf16_rne(tmp_f32[d] * inv));
                            }
                        }
                        for (uint32_t t = 0u; t < dht; ++t) {
                            volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tiles_l1 + t * 2048u);
                            const uint32_t col0 = t * 32u;
                            for (uint32_t c = 0u; c < 16u; ++c) {
                                tp[r_face + rr_u16 + c]        = f32_to_bf16_rne(tmp_f32[col0 + c]);
                                tp[r_face + 256u + rr_u16 + c] = f32_to_bf16_rne(tmp_f32[col0 + 16u + c]);
                            }
                        }
                    }
                }
                const uint32_t cache_tr   = is_full ? ((pos_start >> 5) + tm) : (((pos_start >> 5) + tm) & sliding_tmask);
                const uint32_t cache_base = (kh * kv_slot_tiles + cache_tr) * dht;
                for (uint32_t t = 0u; t < dht; ++t) {
                    if (is_k) noc_async_write_tile(cache_base + t, kvk_acc, tiles_l1 + t * 2048u);
                    else      noc_async_write_tile(cache_base + t, kvv_acc, tiles_l1 + t * 2048u);
                }
            }
        }
        noc_async_write_barrier();
    }
}
