// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma 2 E4B On-Device PLE Projection RMSNorm + Combine Kernel (BRISC, 21 cores TP2 or 42 cores TP1)
// Processes layer_g = card_id * 21 + j_local:
//   v = ple_raw[j*256..j*256+255] * (1/sqrt(2560))
//   pn = RMSNorm(v, 1e-6) * per_layer_projection_norm
//   out = bf16((pn + tok_ple[layer_g] * 16.0) * (1/sqrt(2)))
// Writes directly to row row_ple of tile-row tr_ple of ple_half_l1 [1, 1, 64, 256].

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
    const uint32_t ple_raw_addr   = get_arg_val<uint32_t>(0);
    const uint32_t tok_ple_addr   = get_arg_val<uint32_t>(1);
    const uint32_t proj_norm_addr = get_arg_val<uint32_t>(2);
    const uint32_t card_id_addr   = get_arg_val<uint32_t>(3);
    const uint32_t ple_half_addr  = get_arg_val<uint32_t>(4);
    const uint32_t j_local        = get_arg_val<uint32_t>(5); // 0..20 (TP2) or 0..41 (TP1)

    constexpr float kPleProjScale    = 0.01976423537605237f; // 1 / sqrt(2560)
    constexpr float kPleEmbedScale   = 16.0f;                // sqrt(256)
    constexpr float kPleCombineScale = 0.7071067811865475f;  // 1 / sqrt(2)
    constexpr float kEps             = 1e-6f;

    constexpr auto raw_args  = TensorAccessorArgs<0>();
    constexpr auto tple_args = TensorAccessorArgs<raw_args.next_compile_time_args_offset(), raw_args.next_common_runtime_args_offset()>();
    constexpr auto norm_args = TensorAccessorArgs<tple_args.next_compile_time_args_offset(), tple_args.next_common_runtime_args_offset()>();
    constexpr auto cid_args  = TensorAccessorArgs<norm_args.next_compile_time_args_offset(), norm_args.next_common_runtime_args_offset()>();
    constexpr auto out_args  = TensorAccessorArgs<cid_args.next_compile_time_args_offset(), cid_args.next_common_runtime_args_offset()>();

    const auto raw_acc  = TensorAccessor(raw_args,  ple_raw_addr,   2048u); // 32x32 BF16
    const auto tple_acc = TensorAccessor(tple_args, tok_ple_addr,   512u);  // [42, 256] BF16 row-major
    const auto norm_acc = TensorAccessor(norm_args, proj_norm_addr, 512u);
    const auto cid_acc  = TensorAccessor(cid_args,  card_id_addr,   64u);
    const auto out_acc  = TensorAccessor(out_args,  ple_half_addr,  2048u);

    cb_reserve_back(0, 1);
    const uint32_t base_l1 = get_write_ptr(0);
    const uint32_t raw_l1  = base_l1;
    const uint32_t tok_l1  = base_l1 + 512u;
    const uint32_t nrm_l1  = base_l1 + 1024u;
    const uint32_t out_l1  = base_l1 + 1536u;
    float* v_f32           = reinterpret_cast<float*>(base_l1 + 2048u);
    const uint32_t cid_l1  = base_l1 + 3072u;

    noc_async_read(cid_acc.get_noc_addr(0u, 0u), cid_l1, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t card_id = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cid_l1)[0];

    const uint32_t tile_base = j_local * 8u;
    for (uint32_t t = 0u; t < 8u; ++t) {
        const uint64_t t_noc = raw_acc.get_noc_addr(tile_base + t, 0u);
        noc_async_read(t_noc,        raw_l1 + t * 64u,       32u);
        noc_async_read(t_noc + 512u, raw_l1 + t * 64u + 32u, 32u);
    }
    const uint32_t layer_g = card_id * 21u + j_local;
    noc_async_read(tple_acc.get_noc_addr(layer_g, 0u), tok_l1, 512u);
    noc_async_read(norm_acc.get_noc_addr(0u, 0u),      nrm_l1, 512u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint16_t* raw_b = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(raw_l1);
    const volatile tt_l1_ptr uint16_t* tok_b = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(tok_l1);
    const volatile tt_l1_ptr uint16_t* nrm_b = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(nrm_l1);
    volatile tt_l1_ptr uint16_t* out_b       = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1);

    float ss = 0.0f;
    for (uint32_t d = 0u; d < 256u; ++d) {
        const float fv = bf16_to_f32(raw_b[d]) * kPleProjScale;
        v_f32[d] = fv;
        ss += fv * fv;
    }
    const float inv = rsqrt_f32_exact(ss * (1.0f / 256.0f) + kEps);
    for (uint32_t d = 0u; d < 256u; ++d) {
        const float pn = v_f32[d] * inv * bf16_to_f32(nrm_b[d]);
        const float pt = bf16_to_f32(tok_b[d]) * kPleEmbedScale;
        out_b[d] = f32_to_bf16_rne((pn + pt) * kPleCombineScale);
    }

    const uint32_t out_tr       = (layer_g < 21u) ? 0u : 8u;
    const uint32_t row_ple      = (layer_g < 21u) ? layer_g : (layer_g - 21u);
    const uint32_t r_face_bytes = (row_ple >= 16u) ? 1024u : 0u;
    const uint32_t rr_bytes     = (row_ple & 15u) * 32u;
    const uint32_t off0         = r_face_bytes + rr_bytes;
    const uint32_t off1         = r_face_bytes + 512u + rr_bytes;

    for (uint32_t t = 0u; t < 8u; ++t) {
        const uint64_t dst_noc = out_acc.get_noc_addr(out_tr + t, 0u);
        noc_async_write(out_l1 + t * 64u,       dst_noc + off0, 32u);
        noc_async_write(out_l1 + t * 64u + 32u, dst_noc + off1, 32u);
    }
    noc_async_write_barrier();
}
