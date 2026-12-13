// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma Prefill Fused GeGLU-Tanh Compute (TRISC, 32x32 tiles)

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t g_count = get_arg_val<uint32_t>(0);
    const uint32_t n_tpc   = get_arg_val<uint32_t>(1); // 8 (27B/4B-TP1) or 4 (4B-TP2)
    const uint32_t grp_tiles = n_tpc * 2u;

    constexpr uint32_t cb_in  = tt::CBIndex::c_0;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    compute_kernel_hw_startup(cb_in, cb_in, cb_out);
    copy_init(cb_in);

    for (uint32_t i = 0u; i < g_count; ++i) {
        cb_wait_front(cb_in, grp_tiles);
        for (uint32_t t = 0u; t < n_tpc; t += 2u) {
            copy_init(cb_in);
            tile_regs_acquire();
            copy_tile(cb_in, t,         0u);
            copy_tile(cb_in, n_tpc + t, 2u);
            const bool two = (t + 1u < n_tpc);
            if (two) {
                copy_tile(cb_in, t + 1u,         1u);
                copy_tile(cb_in, n_tpc + t + 1u, 3u);
            }
            gelu_tanh_tile_init();
            gelu_tanh_tile(0u);
            if (two) {
                gelu_tanh_tile(1u);
            }
            mul_binary_tile_init();
            mul_binary_tile(0u, 2u, 0u);
            if (two) {
                mul_binary_tile(1u, 3u, 1u);
            }
            tile_regs_commit();

            const uint32_t cnt = two ? 2u : 1u;
            cb_reserve_back(cb_out, cnt);
            tile_regs_wait();
            pack_tile(0u, cb_out);
            if (two) {
                pack_tile(1u, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, cnt);
        }
        cb_pop_front(cb_in, grp_tiles);
    }
}
