// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma 2 26B-A4B MoE Down-Projection Compute (TRISC, 44 cores)
// Accumulates top_k weighted expert activations * w_moe_down directly in FP32 DST regs!

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"

void kernel_main() {
    constexpr uint32_t top_k   = get_compile_time_arg_val(0); // 8
    constexpr uint32_t k_tiles = get_compile_time_arg_val(1); // 11 (moe_inter_tp = 352 / 32)

    constexpr uint32_t cb_act = tt::CBIndex::c_0;  // 16x32 BF16 (top_k * k_tiles = 88)
    constexpr uint32_t cb_w   = tt::CBIndex::c_1;  // 32x32 BF16 (k_tiles * 2 = 22 per expert)
    constexpr uint32_t cb_out = tt::CBIndex::c_16; // 16x32 BF16 (2 tiles)

    const uint32_t act_total = top_k * k_tiles;
    const uint32_t w_per_exp = k_tiles * 2u;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_w, cb_out);
    reconfig_full_operand<SrcOrder::Reverse>(cb_act, cb_w);
    matmul_init(cb_act, cb_w, 0u);

    cb_wait_front(cb_act, act_total);

    tile_regs_acquire();
    for (uint32_t k = 0u; k < top_k; ++k) {
        cb_wait_front(cb_w, w_per_exp);
        const uint32_t act_base = k * k_tiles;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            matmul_tiles(cb_act, cb_w, act_base + kt, kt * 2u + 0u, 0u);
            matmul_tiles(cb_act, cb_w, act_base + kt, kt * 2u + 1u, 1u);
        }
        cb_pop_front(cb_w, w_per_exp);
    }
    tile_regs_commit();

    cb_reserve_back(cb_out, 2);
    tile_regs_wait();
    pack_reconfig_data_format(cb_out);
    pack_tile(0u, cb_out);
    pack_tile(1u, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 2);

    cb_pop_front(cb_act, act_total);
}
