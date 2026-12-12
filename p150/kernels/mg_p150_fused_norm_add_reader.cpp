// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma 2 Fused 8-Core (8x1) 16x32 L1 RMSNorm + Add + PreNorm Reader (NCRISC)
// Supports 26B-A4B (H=2816, tpc=11, n_sub=1) and E4B (H=2560, tpc=10, n_sub=1) with direct gammas.

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

namespace {

FORCE_INLINE void zero_rows_tail_bf16(uint32_t l1_addr, uint32_t active_rows) {
    if (active_rows >= 16u) return;
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_addr);
    const uint32_t u0 = active_rows * 8u;
    for (uint32_t i = u0; i < 128u; ++i) p[i] = 0u;
    for (uint32_t i = 128u + u0; i < 256u; ++i) p[i] = 0u;
}

template <typename Acc>
FORCE_INLINE void read_tiles_to_rows(const Acc& acc, uint32_t t0, uint32_t tpc, uint32_t dst_l1) {
    for (uint32_t r = 0u; r < tpc; ++r) {
        const uint32_t s   = r >> 4;
        const uint32_t rr  = r & 15u;
        const uint32_t dst = dst_l1 + s * 1024u;
        const uint64_t a   = acc.get_noc_addr(t0 + r, 0u);
        noc_async_read(a,        dst + rr * 32u,        32u);
        noc_async_read(a + 512u, dst + 512u + rr * 32u, 32u);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t x_addr     = get_arg_val<uint32_t>(0);
    const uint32_t res_addr   = get_arg_val<uint32_t>(1);
    const uint32_t norms_addr = get_arg_val<uint32_t>(2);
    const uint32_t w1_nid     = get_arg_val<uint32_t>(3);
    const uint32_t w2_nid     = get_arg_val<uint32_t>(4);
    const uint32_t core_c     = get_arg_val<uint32_t>(5);  // 0..7
    const uint32_t flags      = get_arg_val<uint32_t>(6);  // bit0: do_add_res, bit1: do_norm2
    const uint32_t tpc        = get_arg_val<uint32_t>(7);  // 21 (27B) or 10 (4B)
    const uint32_t n_sub      = get_arg_val<uint32_t>(8);  // 2 (27B) or 1 (4B)
    const uint32_t x_page_b   = get_arg_val<uint32_t>(9);  // 1024 (16x32) or 2048 (32x32)

    const bool do_add_res = (flags & 1u) != 0u;
    const bool do_norm2   = (flags & 2u) != 0u;
    const uint32_t t0     = core_c * tpc;
    const uint32_t tail_rows = tpc - (n_sub - 1u) * 16u;

    constexpr auto x_args   = TensorAccessorArgs<0>();
    constexpr auto res_args = TensorAccessorArgs<x_args.next_compile_time_args_offset(), x_args.next_common_runtime_args_offset()>();
    constexpr auto nrm_args = TensorAccessorArgs<res_args.next_compile_time_args_offset(), res_args.next_common_runtime_args_offset()>();

    const auto x_acc   = TensorAccessor(x_args,   x_addr,     x_page_b);
    const auto res_acc = TensorAccessor(res_args, res_addr,   2048u);
    const auto nrm_acc = TensorAccessor(nrm_args, norms_addr, 1024u);

    // 1. Push cb_scaler (c_4, 16x32: row 0 of faces 0 & 1 = 1.0f for REDUCE_SCALAR!)
    cb_reserve_back(4, 1);
    volatile tt_l1_ptr uint32_t* sc_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4));
    for (uint32_t i = 0u; i < 8u; ++i) {
        sc_u32[i]        = 0x3F803F80u;
        sc_u32[128u + i] = 0x3F803F80u;
    }
    cb_push_back(4, 1);

    // 2. Read x (c_0) and pre-packed 16x32 norm weights w1 (c_2), w2 (c_3)
    cb_reserve_back(0, n_sub);
    cb_reserve_back(2, n_sub);
    const uint32_t x_l1 = get_write_ptr(0);
    zero_rows_tail_bf16(x_l1 + (n_sub - 1u) * 1024u, tail_rows);
    read_tiles_to_rows(x_acc, t0, tpc, x_l1);
    const uint32_t w1_l1 = get_write_ptr(2);
    for (uint32_t s = 0u; s < n_sub; ++s) {
        noc_async_read_page((w1_nid * 8u + core_c) * n_sub + s, nrm_acc, w1_l1 + s * 1024u);
    }

    if (do_add_res) {
        cb_reserve_back(1, n_sub);
        const uint32_t res_l1 = get_write_ptr(1);
        if (do_norm2) zero_rows_tail_bf16(res_l1 + (n_sub - 1u) * 1024u, tail_rows);
        read_tiles_to_rows(res_acc, t0, tpc, res_l1);
    }
    if (do_norm2) {
        cb_reserve_back(3, n_sub);
        const uint32_t w2_l1 = get_write_ptr(3);
        for (uint32_t s = 0u; s < n_sub; ++s) {
            noc_async_read_page((w2_nid * 8u + core_c) * n_sub + s, nrm_acc, w2_l1 + s * 1024u);
        }
    }

    noc_async_read_barrier();
    cb_push_back(0, n_sub);
    cb_push_back(2, n_sub);
    if (do_add_res) cb_push_back(1, n_sub);
    if (do_norm2)   cb_push_back(3, n_sub);
}
