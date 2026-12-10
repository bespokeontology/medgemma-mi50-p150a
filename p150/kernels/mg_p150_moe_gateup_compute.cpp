// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma 2 26B-A4B MoE Gate/Up + GeGLU-Tanh + Top-K Weight Compute (TRISC, 11 cores)
// Uses Tensix FPU matmul_tiles across 88 K-tiles + SFPU gelu_tanh + top_w[k] scalar multiply!

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/gelu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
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
    constexpr uint32_t top_k   = get_compile_time_arg_val(0); // 8
    constexpr uint32_t k_tiles = get_compile_time_arg_val(1); // 88
    constexpr uint32_t kBlk    = 8u;
    const uint32_t n_blks      = k_tiles / kBlk;

    constexpr uint32_t cb_x    = tt::CBIndex::c_0;  // 16x32 BF16 (88 tiles)
    constexpr uint32_t cb_w    = tt::CBIndex::c_1;  // 32x32 BF16 (16 tiles per blk)
    constexpr uint32_t cb_meta = tt::CBIndex::c_7;  // 64 B ([ids[8], w_bits[8]])
    constexpr uint32_t cb_out  = tt::CBIndex::c_16; // 16x32 BF16 (1 tile/expert)

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);

    cb_wait_front(cb_meta, 1);
    uint32_t w_bits[8]{};
    for (uint32_t k = 0u; k < top_k; ++k) {
        w_bits[k] = read_cb_u32_mailbox(cb_meta, 8u + k);
    }
    cb_pop_front(cb_meta, 1);

    cb_wait_front(cb_x, k_tiles);

    for (uint32_t k = 0u; k < top_k; ++k) {
        reconfig_full_operand<SrcOrder::Reverse>(cb_x, cb_w);
        matmul_init(cb_x, cb_w, 0u);
        tile_regs_acquire();
        for (uint32_t b = 0u; b < n_blks; ++b) {
            cb_wait_front(cb_w, kBlk * 2u);
            for (uint32_t i = 0u; i < kBlk; ++i) {
                matmul_tiles(cb_x, cb_w, b * kBlk + i, i,        0u); // gate -> DST[0]
                matmul_tiles(cb_x, cb_w, b * kBlk + i, kBlk + i, 1u); // up   -> DST[1]
            }
            cb_pop_front(cb_w, kBlk * 2u);
        }
        gelu_tanh_tile_init();
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_gelu_tanh, (true), 0u, VectorMode::R));
        mul_binary_tile_init();
        mul_binary_tile(0u, 1u, 0u);
        binop_with_scalar_tile_init();
        mul_unary_tile(0u, w_bits[k]);
        tile_regs_commit();

        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0u, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }

    cb_pop_front(cb_x, k_tiles);
}
