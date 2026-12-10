// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma 2 26B-A4B MoE Gate/Up Reader (NCRISC, 11 cores)
// Reads xn_moe_l1_ (88 K-tiles = 2816) once, moe_topk_l1_ (top-8 ids & weights),
// and streams only the 8 selected experts' gate+up tiles from w_moe_gate_up_dram [128, 2816, 704].

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t topk_addr = get_arg_val<uint32_t>(0);
    const uint32_t xn_addr   = get_arg_val<uint32_t>(1);
    const uint32_t w_addr    = get_arg_val<uint32_t>(2);
    const uint32_t core_c     = get_arg_val<uint32_t>(3); // 0..10 (moe_inter_tp = 352 = 11 tiles)
    const uint32_t top_k      = get_arg_val<uint32_t>(4); // 8
    const uint32_t k_tiles    = get_arg_val<uint32_t>(5); // 88 (2816 / 32)
    const uint32_t n_tiles    = get_arg_val<uint32_t>(6); // 11 (moe_inter_tp / 32)
    const uint32_t src_page_b = get_arg_val<uint32_t>(7); // 1024 (L1 16x32) or 2048 (DRAM 32x32)
    const uint32_t src_row    = get_arg_val<uint32_t>(8); // 0 (decode) or m (prefill)

    constexpr uint32_t kBlk = 8u; // 88 = 11 * 8 K-tiles
    const uint32_t n_blks      = k_tiles / kBlk;
    const uint32_t w_n_tiles   = n_tiles * 2u;         // 22 (gate[0..10], up[11..21])
    const uint32_t exp_tiles   = k_tiles * w_n_tiles;  // 88 * 22 = 1936 tiles/expert

    constexpr auto tk_args = TensorAccessorArgs<0>();
    constexpr auto xn_args = TensorAccessorArgs<tk_args.next_compile_time_args_offset(), tk_args.next_common_runtime_args_offset()>();
    constexpr auto w_args  = TensorAccessorArgs<xn_args.next_compile_time_args_offset(), xn_args.next_common_runtime_args_offset()>();

    const auto tk_acc = TensorAccessor(tk_args, topk_addr, 64u);
    const auto xn_acc = TensorAccessor(xn_args, xn_addr,   src_page_b);
    const auto w_acc  = TensorAccessor(w_args,  w_addr,    2048u); // 32x32 BF16

    // 1. Read topk [ids[8], weights[8]] -> push cb_meta (c_7)
    cb_reserve_back(7, 1);
    const uint32_t meta_l1 = get_write_ptr(7);
    noc_async_read(tk_acc.get_noc_addr(0u, 0u), meta_l1, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    uint32_t top_ids[8]{};
    const volatile tt_l1_ptr uint32_t* tk_u32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_l1);
    for (uint32_t k = 0u; k < top_k; ++k) top_ids[k] = tk_u32[k];
    cb_push_back(7, 1);

    // 2. Read row src_row of x [88 K-tiles] into row 0 of cb_x (c_0, 16x32 BF16) once for all 8 experts
    cb_reserve_back(0, k_tiles);
    const uint32_t x_l1 = get_write_ptr(0);
    if (src_page_b == 1024u && src_row == 0u) {
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            noc_async_read_page(kt, xn_acc, x_l1 + kt * 1024u);
        }
    } else {
        const uint32_t tm     = src_row >> 5;
        const uint32_t rr     = src_row & 31u;
        const uint32_t r_face = (rr >= 16u) ? 1024u : 0u;
        const uint32_t rr_off = (rr & 15u) * 32u;
        volatile tt_l1_ptr uint32_t* zx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x_l1);
        for (uint32_t i = 0u; i < k_tiles * 256u; ++i) zx[i] = 0u;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const uint64_t s = xn_acc.get_noc_addr(tm * k_tiles + kt, 0u);
            const uint32_t d = x_l1 + kt * 1024u;
            noc_async_read(s + r_face + rr_off,        d,        32u);
            noc_async_read(s + r_face + 512u + rr_off, d + 512u, 32u);
        }
    }
    noc_async_read_barrier();
    cb_push_back(0, k_tiles);

    // 3. Stream gate & up blocks [8 gate, 8 up] into cb_w (c_1)
    for (uint32_t k = 0u; k < top_k; ++k) {
        const uint32_t exp_base = top_ids[k] * exp_tiles;
        for (uint32_t b = 0u; b < n_blks; ++b) {
            cb_reserve_back(1, kBlk * 2u);
            const uint32_t w_l1 = get_write_ptr(1);
            for (uint32_t i = 0u; i < kBlk; ++i) {
                const uint32_t kt = b * kBlk + i;
                const uint32_t g_tid = exp_base + kt * w_n_tiles + core_c;
                const uint32_t u_tid = exp_base + kt * w_n_tiles + n_tiles + core_c;
                noc_async_read_page(g_tid, w_acc, w_l1 + i * 2048u);
                noc_async_read_page(u_tid, w_acc, w_l1 + (kBlk + i) * 2048u);
            }
            noc_async_read_barrier();
            cb_push_back(1, kBlk * 2u);
        }
    }
}
