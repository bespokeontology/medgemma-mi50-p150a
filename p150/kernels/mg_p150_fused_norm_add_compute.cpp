// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma Fused 8-Core (8x1) 16x32 L1 RMSNorm + Residual Add + Next-PreNorm (TRISC)
// 100% Tensix FPU + SFPU hardware execution (REDUCE_SCALAR + hardware rsqrt_tile).

#include <cstdint>
#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/reg_api.h"

void kernel_main() {
    constexpr uint32_t n_sub      = get_compile_time_arg_val(0);  // 1 (26B H=2816 or E4B H=2560)
    constexpr uint32_t inv_h_bits = get_compile_time_arg_val(1);  // float(1.0f / H) bits
    constexpr uint32_t kEpsBits   = 0x358637BDu;                  // 1.0e-6f

    const uint32_t is_core0    = get_arg_val<uint32_t>(0);
    const uint32_t flags       = get_arg_val<uint32_t>(1);
    const uint32_t scalar_bits = get_arg_val<uint32_t>(2);        // layer_scalar (0x3F800000 = 1.0f)

    const bool do_add_res = (flags & 1u) != 0u;
    const bool do_norm2   = (flags & 2u) != 0u;
    const bool emit_h     = (flags & 8u) != 0u;

    constexpr uint32_t cb_x        = tt::CBIndex::c_0;
    constexpr uint32_t cb_res      = tt::CBIndex::c_1;
    constexpr uint32_t cb_w1       = tt::CBIndex::c_2;
    constexpr uint32_t cb_w2       = tt::CBIndex::c_3;
    constexpr uint32_t cb_scaler   = tt::CBIndex::c_4;
    constexpr uint32_t cb_inv_in   = tt::CBIndex::c_5;
    constexpr uint32_t cb_reduce   = tt::CBIndex::c_6;

    constexpr uint32_t cb_sq       = tt::CBIndex::c_16;
    constexpr uint32_t cb_ss_local = tt::CBIndex::c_17;
    constexpr uint32_t cb_inv_out  = tt::CBIndex::c_18;
    constexpr uint32_t cb_tmp      = tt::CBIndex::c_19;
    constexpr uint32_t cb_h_out    = tt::CBIndex::c_20;
    constexpr uint32_t cb_xn_out   = tt::CBIndex::c_21;
    constexpr uint32_t cb_h_keep   = tt::CBIndex::c_22;

    compute_kernel_hw_startup(cb_x, cb_x, cb_sq);

    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_x, n_sub);
    cb_wait_front(cb_w1, n_sub);
    if (do_add_res) cb_wait_front(cb_res, n_sub);
    if (do_norm2)   cb_wait_front(cb_w2, n_sub);

    auto run_rms_stats = [&](uint32_t in_cb) {
        reconfig_full_operand(in_cb, in_cb);
        pack_reconfig_data_format(cb_sq);
        mul_init(in_cb, in_cb);
        tile_regs_acquire();
        for (uint32_t s = 0u; s < n_sub; ++s) {
            mul_tiles(in_cb, in_cb, s, s, s);
        }
        tile_regs_commit();
        cb_reserve_back(cb_sq, n_sub);
        tile_regs_wait();
        for (uint32_t s = 0u; s < n_sub; ++s) {
            pack_tile(s, cb_sq);
        }
        tile_regs_release();
        cb_push_back(cb_sq, n_sub);

        cb_wait_front(cb_sq, n_sub);
        reconfig_full_operand(cb_sq, cb_scaler);
        pack_reconfig_data_format(cb_ss_local);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_sq, cb_scaler, cb_ss_local);
        tile_regs_acquire();
        for (uint32_t s = 0u; s < n_sub; ++s) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_sq, cb_scaler, s, 0u, 0u);
        }
        tile_regs_commit();
        cb_reserve_back(cb_ss_local, 1);
        tile_regs_wait();
        pack_tile(0u, cb_ss_local);
        tile_regs_release();
        cb_push_back(cb_ss_local, 1);
        reduce_uninit();
        cb_pop_front(cb_sq, n_sub);

        if (is_core0 != 0u) {
            cb_wait_front(cb_reduce, 1);
            reconfig_full_operand(cb_reduce, cb_scaler);
            pack_reconfig_data_format(cb_inv_out);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_reduce, cb_scaler, cb_inv_out);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_reduce, cb_scaler, 0u, 0u, 0u);
            binop_with_scalar_tile_init();
            mul_unary_tile(0u, inv_h_bits);
            add_unary_tile(0u, kEpsBits);
            rsqrt_tile_init();
            rsqrt_tile(0u);
            tile_regs_commit();
            cb_reserve_back(cb_inv_out, 1);
            tile_regs_wait();
            pack_tile(0u, cb_inv_out);
            tile_regs_release();
            cb_push_back(cb_inv_out, 1);
            reduce_uninit();
            cb_pop_front(cb_reduce, 1);
        }
    };

    run_rms_stats(cb_x);

    cb_wait_front(cb_inv_in, 1);
    reconfig_full_operand(cb_x, cb_inv_in);
    pack_reconfig_data_format(cb_tmp);
    mul_bcast_scalar_init(cb_x, cb_inv_in);
    tile_regs_acquire();
    for (uint32_t s = 0u; s < n_sub; ++s) {
        mul_tiles_bcast_scalar(cb_x, cb_inv_in, s, 0u, s);
    }
    tile_regs_commit();
    cb_reserve_back(cb_tmp, n_sub);
    tile_regs_wait();
    for (uint32_t s = 0u; s < n_sub; ++s) {
        pack_tile(s, cb_tmp);
    }
    tile_regs_release();
    cb_push_back(cb_tmp, n_sub);
    cb_pop_front(cb_inv_in, 1);
    cb_pop_front(cb_x, n_sub);

    const uint32_t y1_dst = do_add_res ? cb_h_keep : cb_h_out;
    cb_wait_front(cb_tmp, n_sub);
    reconfig_full_operand(cb_tmp, cb_w1);
    pack_reconfig_data_format(y1_dst);
    mul_init(cb_tmp, cb_w1);
    tile_regs_acquire();
    for (uint32_t s = 0u; s < n_sub; ++s) {
        mul_tiles(cb_tmp, cb_w1, s, s, s);
    }
    tile_regs_commit();
    cb_reserve_back(y1_dst, n_sub);
    tile_regs_wait();
    for (uint32_t s = 0u; s < n_sub; ++s) {
        pack_tile(s, y1_dst);
    }
    tile_regs_release();
    cb_push_back(y1_dst, n_sub);
    cb_pop_front(cb_tmp, n_sub);
    cb_pop_front(cb_w1, n_sub);

    if (do_add_res) {
        cb_wait_front(cb_h_keep, n_sub);
        reconfig_full_operand(cb_res, cb_h_keep);
        add_init(cb_res, cb_h_keep);
        tile_regs_acquire();
        for (uint32_t s = 0u; s < n_sub; ++s) {
            add_tiles(cb_res, cb_h_keep, s, s, s);
        }
        if (scalar_bits != 0x3F800000u) {
            binop_with_scalar_tile_init();
            for (uint32_t s = 0u; s < n_sub; ++s) {
                mul_unary_tile(s, scalar_bits);
            }
        }
        tile_regs_commit();
        cb_pop_front(cb_h_keep, n_sub);
        cb_pop_front(cb_res, n_sub);

        if (emit_h)   cb_reserve_back(cb_h_out,  n_sub);
        if (do_norm2) cb_reserve_back(cb_h_keep, n_sub);
        tile_regs_wait();
        if (emit_h) {
            pack_reconfig_data_format(cb_h_out);
            for (uint32_t s = 0u; s < n_sub; ++s) pack_tile(s, cb_h_out);
        }
        if (do_norm2) {
            pack_reconfig_data_format(cb_h_keep);
            for (uint32_t s = 0u; s < n_sub; ++s) pack_tile(s, cb_h_keep);
        }
        tile_regs_release();
        if (emit_h)   cb_push_back(cb_h_out,  n_sub);
        if (do_norm2) cb_push_back(cb_h_keep, n_sub);
    }

    if (do_norm2) {
        cb_wait_front(cb_h_keep, n_sub);
        run_rms_stats(cb_h_keep);

        cb_wait_front(cb_inv_in, 1);
        reconfig_full_operand(cb_h_keep, cb_inv_in);
        pack_reconfig_data_format(cb_tmp);
        mul_bcast_scalar_init(cb_h_keep, cb_inv_in);
        tile_regs_acquire();
        for (uint32_t s = 0u; s < n_sub; ++s) {
            mul_tiles_bcast_scalar(cb_h_keep, cb_inv_in, s, 0u, s);
        }
        tile_regs_commit();
        cb_reserve_back(cb_tmp, n_sub);
        tile_regs_wait();
        for (uint32_t s = 0u; s < n_sub; ++s) {
            pack_tile(s, cb_tmp);
        }
        tile_regs_release();
        cb_push_back(cb_tmp, n_sub);
        cb_pop_front(cb_inv_in, 1);
        cb_pop_front(cb_h_keep, n_sub);

        cb_wait_front(cb_tmp, n_sub);
        reconfig_full_operand(cb_tmp, cb_w2);
        pack_reconfig_data_format(cb_xn_out);
        mul_init(cb_tmp, cb_w2);
        tile_regs_acquire();
        for (uint32_t s = 0u; s < n_sub; ++s) {
            mul_tiles(cb_tmp, cb_w2, s, s, s);
        }
        tile_regs_commit();
        cb_reserve_back(cb_xn_out, n_sub);
        tile_regs_wait();
        for (uint32_t s = 0u; s < n_sub; ++s) {
            pack_tile(s, cb_xn_out);
        }
        tile_regs_release();
        cb_push_back(cb_xn_out, n_sub);
        cb_pop_front(cb_tmp, n_sub);
        cb_pop_front(cb_w2, n_sub);
    }

    cb_pop_front(cb_scaler, 1);
}
