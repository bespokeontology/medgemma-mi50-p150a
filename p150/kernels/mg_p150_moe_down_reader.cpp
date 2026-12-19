// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma 2 26B-A4B MoE Down-Projection Reader (NCRISC, 44 cores)
// Reads weighted expert activations [8 * 11 = 88 tiles] once and streams selected expert down_proj tiles.

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t topk_addr = get_arg_val<uint32_t>(0);
    const uint32_t act_addr  = get_arg_val<uint32_t>(1);
    const uint32_t w_addr    = get_arg_val<uint32_t>(2);
    const uint32_t core_c    = get_arg_val<uint32_t>(3); // 0..43 (each owns 2 tiles of 2816 = 88 tiles)
    const uint32_t top_k     = get_arg_val<uint32_t>(4); // 8
    const uint32_t k_tiles   = get_arg_val<uint32_t>(5); // 11 (moe_inter_tp = 352 / 32)
    const uint32_t h_tiles   = get_arg_val<uint32_t>(6); // 88 (H = 2816 / 32)

    const uint32_t exp_tiles = k_tiles * h_tiles; // 11 * 88 = 968 tiles/expert
    const uint32_t nt0       = core_c * 2u;
    const uint32_t nt1       = nt0 + 1u;

    constexpr auto tk_args  = TensorAccessorArgs<0>();
    constexpr auto act_args = TensorAccessorArgs<tk_args.next_compile_time_args_offset(), tk_args.next_common_runtime_args_offset()>();
    constexpr auto w_args   = TensorAccessorArgs<act_args.next_compile_time_args_offset(), act_args.next_common_runtime_args_offset()>();

    const auto tk_acc  = TensorAccessor(tk_args,  topk_addr, 64u);
    const auto act_acc = TensorAccessor(act_args, act_addr,  1024u); // 16x32 BF16
    const auto w_acc   = TensorAccessor(w_args,   w_addr,    2048u); // 32x32 BF16

    cb_reserve_back(7, 1);
    const uint32_t tk_l1 = get_write_ptr(7);
    noc_async_read(tk_acc.get_noc_addr(0u, 0u), tk_l1, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    uint32_t top_ids[8]{};
    const volatile tt_l1_ptr uint32_t* tk_u32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tk_l1);
    for (uint32_t k = 0u; k < top_k; ++k) top_ids[k] = tk_u32[k];

    // Read weighted activations [top_k * k_tiles = 88 tiles]
    const uint32_t act_total = top_k * k_tiles;
    cb_reserve_back(0, act_total);
    const uint32_t act_l1 = get_write_ptr(0);
    for (uint32_t idx = 0u; idx < act_total; ++idx) {
        noc_async_read_page(idx, act_acc, act_l1 + idx * 1024u);
    }
    noc_async_read_barrier();
    cb_push_back(0, act_total);

    // Stream w_down for each selected expert: k_tiles * 2 tiles (22 tiles)
    const uint32_t w_per_exp = k_tiles * 2u;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const uint32_t exp_base = top_ids[k] * exp_tiles;
        cb_reserve_back(1, w_per_exp);
        const uint32_t w_l1 = get_write_ptr(1);
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const uint32_t row_base = exp_base + kt * h_tiles;
            noc_async_read_page(row_base + nt0, w_acc, w_l1 + (kt * 2u + 0u) * 2048u);
            noc_async_read_page(row_base + nt1, w_acc, w_l1 + (kt * 2u + 1u) * 2048u);
        }
        noc_async_read_barrier();
        cb_push_back(1, w_per_exp);
    }
}
