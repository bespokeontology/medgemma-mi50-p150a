// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma 42c/40c Local L1 GeGLU-Tanh Compute (TRISC)
// Computes act[t] = gelu_tanh(gu[t]) * gu[n_tiles + t] in FP32 DST regs, VectorMode::R (16x32).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t n_tiles = get_compile_time_arg_val(0); // 8 (27B/4B-TP1) or 4 (4B-TP2)
    constexpr uint32_t cb_in   = tt::CBIndex::c_0;
    constexpr uint32_t cb_out  = tt::CBIndex::c_16;

    compute_kernel_hw_startup(cb_in, cb_in, cb_out);
    copy_init(cb_in);

    cb_wait_front(cb_in, n_tiles * 2u);

    for (uint32_t t = 0u; t < n_tiles; t += 2u) {
        copy_init(cb_in);
        tile_regs_acquire();
        copy_tile(cb_in, t,           0u);
        copy_tile(cb_in, n_tiles + t, 2u);
        const bool two = (t + 1u < n_tiles);
        if (two) {
            copy_tile(cb_in, t + 1u,           1u);
            copy_tile(cb_in, n_tiles + t + 1u, 3u);
        }
        gelu_tanh_tile_init();
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_gelu_tanh, (true), 0u, VectorMode::R));
        if (two) {
            MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_gelu_tanh, (true), 1u, VectorMode::R));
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

    cb_pop_front(cb_in, n_tiles * 2u);
}
