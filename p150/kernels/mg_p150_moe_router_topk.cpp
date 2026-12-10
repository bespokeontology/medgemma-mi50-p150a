// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma 2 26B-A4B MoE Router Softmax + Top-8 + Per-Expert-Scale Kernel (BRISC, 1 core)
// Reads 128 BF16 router logits (4 tiles from 4 cores), computes exact softmax + Top-8 (ids, weights*per_expert_scale),
// writes 64-byte payload [uint32_t top_ids[8], float top_weights[8]] into moe_topk_l1_.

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

}  // namespace

void kernel_main() {
    const uint32_t rlogits_addr = get_arg_val<uint32_t>(0);
    const uint32_t pscale_addr  = get_arg_val<uint32_t>(1);
    const uint32_t topk_out     = get_arg_val<uint32_t>(2);
    const uint32_t layer_idx    = get_arg_val<uint32_t>(3);
    const uint32_t num_experts  = get_arg_val<uint32_t>(4); // 128
    const uint32_t top_k        = get_arg_val<uint32_t>(5); // 8

    constexpr auto rlog_args = TensorAccessorArgs<0>();
    constexpr auto psc_args  = TensorAccessorArgs<rlog_args.next_compile_time_args_offset(), rlog_args.next_common_runtime_args_offset()>();
    constexpr auto out_args  = TensorAccessorArgs<psc_args.next_compile_time_args_offset(), psc_args.next_common_runtime_args_offset()>();

    const auto rlog_acc = TensorAccessor(rlog_args, rlogits_addr, 2048u);
    const auto psc_acc  = TensorAccessor(psc_args,  pscale_addr,  num_experts * 4u);
    const auto out_acc  = TensorAccessor(out_args,  topk_out,     64u);

    cb_reserve_back(0, 1);
    const uint32_t base_l1 = get_write_ptr(0);
    const uint32_t tiles_l1 = base_l1;                  // 4 * 2048 = 8192 B
    const uint32_t psc_l1   = base_l1 + 8192u;          // 512 B
    float* scores_f32       = reinterpret_cast<float*>(base_l1 + 8704u); // 512 B
    const uint32_t out_l1   = base_l1 + 9216u;          // 64 B

    const uint32_t n_tiles = (num_experts + 31u) >> 5;
    for (uint32_t t = 0u; t < n_tiles; ++t) {
        noc_async_read_page(t, rlog_acc, tiles_l1 + t * 2048u);
    }
    noc_async_read(psc_acc.get_noc_addr(layer_idx, 0u), psc_l1, num_experts * 4u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    float max_v = -1.0e30f;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        const uint32_t t  = e >> 5;
        const uint32_t c  = e & 31u;
        const uint32_t off = (c < 16u) ? c : (256u + (c - 16u));
        const volatile tt_l1_ptr uint16_t* tp = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(tiles_l1 + t * 2048u);
        const float v = bf16_to_f32(tp[off]);
        scores_f32[e] = v;
        if (v > max_v) max_v = v;
    }

    float sum_e = 0.0f;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        const float p = exp_f32_exact(scores_f32[e] - max_v);
        scores_f32[e] = p;
        sum_e += p;
    }
    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        scores_f32[e] *= inv_sum;
    }

    uint32_t top_ids[8]{};
    float top_probs[8]{};
    uint8_t used[128]{};
    float top_sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        uint32_t best_id = 0u;
        float best_p = -1.0f;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            if (!used[e] && scores_f32[e] > best_p) {
                best_p = scores_f32[e];
                best_id = e;
            }
        }
        used[best_id] = 1u;
        top_ids[k] = best_id;
        top_probs[k] = best_p;
        top_sum += best_p;
    }

    const volatile tt_l1_ptr float* psc = reinterpret_cast<const volatile tt_l1_ptr float*>(psc_l1);
    const float renorm = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.0f;
    volatile tt_l1_ptr uint32_t* out_ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);
    volatile tt_l1_ptr float* out_w      = reinterpret_cast<volatile tt_l1_ptr float*>(out_l1 + 32u);
    for (uint32_t k = 0u; k < 8u; ++k) {
        if (k < top_k) {
            out_ids[k] = top_ids[k];
            out_w[k]   = top_probs[k] * renorm * psc[top_ids[k]];
        } else {
            out_ids[k] = 0u;
            out_w[k]   = 0.0f;
        }
    }

    noc_async_write(out_l1, out_acc.get_noc_addr(0u, 0u), 64u);
    noc_async_write_barrier();
}
