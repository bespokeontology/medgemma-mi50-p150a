// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma On-Device Tied Embedding Lookup Kernel (BRISC, 8 DRAM-optimal cores)
// Reads column `token_id` directly from the 12-slice TP2/TP1 DRAM-sharded w_lm_head [H, slice_cols]
// on the owning card, scales by embed_scale_bf16, and writes row 0 of [1, 1, 32, H] L1 WIDTH_SHARDED.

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

}  // namespace

void kernel_main() {
    const uint32_t step_in_addr = get_arg_val<uint32_t>(0);
    const uint32_t card_id_addr = get_arg_val<uint32_t>(1);
    const uint32_t x_out_addr   = get_arg_val<uint32_t>(2);
    const uint32_t core_c       = get_arg_val<uint32_t>(3);  // 0..7
    const uint32_t tpc          = get_arg_val<uint32_t>(4);  // 11 (H=2816) or 10 (H=2560)
    const uint32_t tp_vocab     = get_arg_val<uint32_t>(5);  // 131072 (TP2) or 262144 (TP1)
    const uint32_t slice_cols   = get_arg_val<uint32_t>(6);  // 11008 (TP2) or 22016 (TP1)
    const uint32_t scale_bits   = get_arg_val<uint32_t>(7);  // bf16(sqrt(H)) as float bits
    uint32_t slice_addrs[12];
    for (uint32_t s = 0u; s < 12u; ++s) {
        slice_addrs[s] = get_arg_val<uint32_t>(8u + s);
    }

    constexpr uint32_t kStepInBytes = 64u;
    const uint32_t slice_tiles = slice_cols >> 5;

    constexpr auto step_args = TensorAccessorArgs<0>();
    constexpr auto cid_args  = TensorAccessorArgs<step_args.next_compile_time_args_offset(), step_args.next_common_runtime_args_offset()>();
    constexpr auto w_args    = TensorAccessorArgs<cid_args.next_compile_time_args_offset(), cid_args.next_common_runtime_args_offset()>();
    constexpr auto out_args  = TensorAccessorArgs<w_args.next_compile_time_args_offset(), w_args.next_common_runtime_args_offset()>();

    const auto step_acc = TensorAccessor(step_args, step_in_addr, kStepInBytes);
    const auto cid_acc  = TensorAccessor(cid_args,  card_id_addr, 64u);
    const auto out_acc  = TensorAccessor(out_args,  x_out_addr,   2048u);  // 32x32 BF16!

    cb_reserve_back(0, 1);
    const uint32_t scratch_l1  = get_write_ptr(0);
    const uint32_t cid_l1      = scratch_l1 + 64u;
    const uint32_t tile_in_l1  = scratch_l1 + 128u;
    const uint32_t tile_out_l1 = scratch_l1 + 128u + 2048u;

    noc_async_read(step_acc.get_noc_addr(0u, 0u), scratch_l1, 64u);
    noc_async_read(cid_acc.get_noc_addr(0u, 0u),  cid_l1,     64u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t token_id = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch_l1)[0];
    const uint32_t card_id  = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cid_l1)[0];

    U32F32 sc;
    sc.u = scale_bits;
    const float embed_scale = sc.f;

    volatile tt_l1_ptr uint32_t* z32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_out_l1);
    for (uint32_t i = 0u; i < 512u; ++i) z32[i] = 0u;

    const uint32_t owner_card = (token_id >= tp_vocab) ? 1u : 0u;
    const uint32_t tk_base = core_c * tpc;

    if (owner_card == card_id) {
        const uint32_t local_tok = token_id - card_id * tp_vocab;
        const uint32_t s_idx     = local_tok / slice_cols;
        const uint32_t col_in_s  = local_tok - s_idx * slice_cols;
        const uint32_t tn        = col_in_s >> 5;
        const uint32_t cc        = col_in_s & 31u;
        const uint32_t c_face    = (cc >= 16u) ? 256u : 0u;
        const uint32_t cc_in     = cc & 15u;

        const auto w_acc = TensorAccessor(w_args, slice_addrs[s_idx], 2048u);
        volatile tt_l1_ptr uint16_t* dst_t = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_out_l1);
        const volatile tt_l1_ptr uint16_t* src_t = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(tile_in_l1);

        for (uint32_t i = 0u; i < tpc; ++i) {
            const uint32_t tk = tk_base + i;
            noc_async_read_page(tk * slice_tiles + tn, w_acc, tile_in_l1);
            noc_async_read_barrier();
            invalidate_l1_cache();

            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint16_t raw = src_t[c_face + r * 16u + cc_in];
                dst_t[r] = f32_to_bf16_rne(bf16_to_f32(raw) * embed_scale);
            }
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint16_t raw = src_t[512u + c_face + r * 16u + cc_in];
                dst_t[256u + r] = f32_to_bf16_rne(bf16_to_f32(raw) * embed_scale);
            }
            noc_async_write_page(tk, out_acc, tile_out_l1);
            noc_async_writes_flushed();
        }
    } else {
        for (uint32_t i = 0u; i < tpc; ++i) {
            noc_async_write_page(tk_base + i, out_acc, tile_out_l1);
        }
    }
    noc_async_write_barrier();
}
