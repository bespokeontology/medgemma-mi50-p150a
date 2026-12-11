// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma Pure-Hardware HeadNorm + RoPE Compute (TRISC)
// For Q/K: RMSNorm (with pre-biased (1+w)*attn_scale or (1+w)) + BF16 round + RoPE.
// For V (is_v != 0): bit-exact pass-through without norm or RoPE.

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
#include "api/compute/tile_move_copy.h"

namespace {

ALWI uint32_t read_cb_u32_mailbox(uint32_t cb_id, uint32_t word_offset) {
    uint32_t value = 0u;
    UNPACK({
        const uint32_t op_id = get_operand_id(cb_id);
        const uint32_t base_addr = get_local_cb_interface(op_id).fifo_rd_ptr;
        const uint32_t byte_addr = base_addr << 4;
        value = reinterpret_cast<volatile uint32_t*>(byte_addr)[word_offset];
        mailbox_write(ckernel::ThreadId::MathThreadId, value);
        mailbox_write(ckernel::ThreadId::PackThreadId, value);
    })
    MATH(value = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    PACK(value = mailbox_read(ckernel::ThreadId::UnpackThreadId);)
    return value;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t inv_hd_bits = get_compile_time_arg_val(0); // 1/128 (27B) or 1/256 (4B)
    constexpr uint32_t kEpsBits    = 0x358637BDu;                 // 1e-6f

    constexpr uint32_t cb_x0     = tt::CBIndex::c_0;
    constexpr uint32_t cb_x1     = tt::CBIndex::c_1;
    constexpr uint32_t cb_g0     = tt::CBIndex::c_2;
    constexpr uint32_t cb_g1     = tt::CBIndex::c_3;
    constexpr uint32_t cb_cos    = tt::CBIndex::c_4;
    constexpr uint32_t cb_sin    = tt::CBIndex::c_5;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_6;
    constexpr uint32_t cb_meta   = tt::CBIndex::c_7;
    constexpr uint32_t cb_sq     = tt::CBIndex::c_16;
    constexpr uint32_t cb_inv    = tt::CBIndex::c_17;
    constexpr uint32_t cb_y0     = tt::CBIndex::c_18;
    constexpr uint32_t cb_y1     = tt::CBIndex::c_19;
    constexpr uint32_t cb_tmp    = tt::CBIndex::c_20;
    constexpr uint32_t cb_out0   = tt::CBIndex::c_21;
    constexpr uint32_t cb_out1   = tt::CBIndex::c_22;

    compute_kernel_hw_startup(cb_x0, cb_x0, cb_sq);

    cb_wait_front(cb_meta, 1);
    const uint32_t active = read_cb_u32_mailbox(cb_meta, 0u);
    cb_pop_front(cb_meta, 1);
    if (active == 0u) return;

    cb_wait_front(cb_x0, 1);
    cb_wait_front(cb_x1, 1);
    cb_wait_front(cb_g0, 1);
    cb_wait_front(cb_g1, 1);
    cb_wait_front(cb_cos, 1);
    cb_wait_front(cb_sin, 1);
    cb_wait_front(cb_scaler, 1);

    // 1. sq0 = x0^2, sq1 = x1^2 -> cb_sq
    reconfig_full_operand(cb_x0, cb_x0);
    pack_reconfig_data_format(cb_sq);
    mul_init(cb_x0, cb_x0);
    tile_regs_acquire();
    mul_tiles(cb_x0, cb_x0, 0u, 0u, 0u);
    mul_tiles(cb_x1, cb_x1, 0u, 0u, 1u);
    tile_regs_commit();
    cb_reserve_back(cb_sq, 2);
    tile_regs_wait();
    pack_tile(0u, cb_sq);
    pack_tile(1u, cb_sq);
    tile_regs_release();
    cb_push_back(cb_sq, 2);

    // 2. inv = rsqrt(sum(sq0 + sq1) / hd + 1e-6) -> cb_inv
    cb_wait_front(cb_sq, 2);
    reconfig_full_operand(cb_sq, cb_scaler);
    pack_reconfig_data_format(cb_inv);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_sq, cb_scaler, cb_inv);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_sq, cb_scaler, 0u, 0u, 0u);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_sq, cb_scaler, 1u, 0u, 0u);
    binop_with_scalar_tile_init();
    mul_unary_tile(0u, inv_hd_bits);
    add_unary_tile(0u, kEpsBits);
    rsqrt_tile_init();
    rsqrt_tile(0u);
    tile_regs_commit();
    cb_reserve_back(cb_inv, 1);
    tile_regs_wait();
    pack_tile(0u, cb_inv);
    tile_regs_release();
    cb_push_back(cb_inv, 1);
    reduce_uninit();
    cb_pop_front(cb_sq, 2);

    // 3. tmp = x * inv (FP32 in cb_sq) -> y = bf16(tmp * g)
    cb_wait_front(cb_inv, 1);
    reconfig_full_operand(cb_x0, cb_inv);
    pack_reconfig_data_format(cb_sq);
    mul_bcast_scalar_init(cb_x0, cb_inv);
    tile_regs_acquire();
    mul_tiles_bcast_scalar(cb_x0, cb_inv, 0u, 0u, 0u);
    mul_tiles_bcast_scalar(cb_x1, cb_inv, 0u, 0u, 1u);
    tile_regs_commit();
    cb_reserve_back(cb_sq, 2);
    tile_regs_wait();
    pack_tile(0u, cb_sq);
    pack_tile(1u, cb_sq);
    tile_regs_release();
    cb_push_back(cb_sq, 2);
    cb_pop_front(cb_inv, 1);

    cb_wait_front(cb_sq, 2);
    reconfig_full_operand(cb_sq, cb_g0);
    pack_reconfig_data_format(cb_y0);
    mul_init(cb_sq, cb_g0);
    tile_regs_acquire();
    mul_tiles(cb_sq, cb_g0, 0u, 0u, 0u);
    mul_tiles(cb_sq, cb_g1, 1u, 0u, 1u);
    tile_regs_commit();
    cb_reserve_back(cb_y0, 1);
    cb_reserve_back(cb_y1, 1);
    tile_regs_wait();
    pack_tile(0u, cb_y0);
    pack_tile(1u, cb_y1);
    tile_regs_release();
    cb_push_back(cb_y0, 1);
    cb_push_back(cb_y1, 1);
    cb_pop_front(cb_sq, 2);

    // 4. RoPE: out0 = y0*cos - y1*sin, out1 = y1*cos + y0*sin
    cb_wait_front(cb_y0, 1);
    cb_wait_front(cb_y1, 1);
    reconfig_full_operand(cb_y0, cb_cos);
    pack_reconfig_data_format(cb_tmp);
    mul_init(cb_y0, cb_cos);
    tile_regs_acquire();
    mul_tiles(cb_y0, cb_cos, 0u, 0u, 0u);
    mul_tiles(cb_y1, cb_sin, 0u, 0u, 1u);
    mul_tiles(cb_y1, cb_cos, 0u, 0u, 2u);
    mul_tiles(cb_y0, cb_sin, 0u, 0u, 3u);
    tile_regs_commit();
    cb_reserve_back(cb_tmp, 4);
    tile_regs_wait();
    for (uint32_t i = 0u; i < 4u; ++i) pack_tile(i, cb_tmp);
    tile_regs_release();
    cb_push_back(cb_tmp, 4);
    cb_pop_front(cb_y0, 1);
    cb_pop_front(cb_y1, 1);

    cb_wait_front(cb_tmp, 4);
    reconfig_full_operand(cb_tmp, cb_tmp);
    pack_reconfig_data_format(cb_out0);
    sub_init(cb_tmp, cb_tmp);
    tile_regs_acquire();
    sub_tiles(cb_tmp, cb_tmp, 0u, 1u, 0u);
    tile_regs_commit();
    cb_reserve_back(cb_out0, 1);
    tile_regs_wait();
    pack_tile(0u, cb_out0);
    tile_regs_release();
    cb_push_back(cb_out0, 1);

    add_init(cb_tmp, cb_tmp);
    tile_regs_acquire();
    add_tiles(cb_tmp, cb_tmp, 2u, 3u, 0u);
    tile_regs_commit();
    cb_reserve_back(cb_out1, 1);
    tile_regs_wait();
    pack_tile(0u, cb_out1);
    tile_regs_release();
    cb_push_back(cb_out1, 1);

    cb_pop_front(cb_tmp, 4);
    cb_pop_front(cb_x0, 1);
    cb_pop_front(cb_x1, 1);
    cb_pop_front(cb_g0, 1);
    cb_pop_front(cb_g1, 1);
    cb_pop_front(cb_cos, 1);
    cb_pop_front(cb_sin, 1);
    cb_pop_front(cb_scaler, 1);
}
