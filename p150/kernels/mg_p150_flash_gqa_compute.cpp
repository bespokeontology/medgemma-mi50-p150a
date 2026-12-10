// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma Multi-Head Split-KV Flash-GQA Compute (TRISC, FP32 Online Softmax)
// 100% Tensix FPU + SFPU hardware execution: 4x split-KV per KV head + FP32 online-softmax merge.

#include <cstdint>
#include "api/compute/bcast.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace ckernel::sfpu {
template <int iterations>
inline void fill_neginf_dst() {
    for (int i = 0; i < iterations; ++i) {
        sfpi::dst_reg[0] = -1.0e30f;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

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
    constexpr uint32_t dht     = get_compile_time_arg_val(0); // 4 (27B D=128) or 8 (4B D=256)
    constexpr uint32_t s_chunk = get_compile_time_arg_val(1); // 4 or 2

    constexpr uint32_t cb_q       = tt::CBIndex::c_0;
    constexpr uint32_t cb_k       = tt::CBIndex::c_1;
    constexpr uint32_t cb_v       = tt::CBIndex::c_2;
    constexpr uint32_t cb_mask    = tt::CBIndex::c_3;
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_4;
    constexpr uint32_t cb_meta    = tt::CBIndex::c_7;
    constexpr uint32_t cb_peer_m  = tt::CBIndex::c_8;
    constexpr uint32_t cb_peer_l  = tt::CBIndex::c_9;
    constexpr uint32_t cb_peer_o  = tt::CBIndex::c_10;

    constexpr uint32_t cb_s       = tt::CBIndex::c_16;
    constexpr uint32_t cb_p_bf16  = tt::CBIndex::c_17;
    constexpr uint32_t cb_m_cur   = tt::CBIndex::c_18;
    constexpr uint32_t cb_m_prev  = tt::CBIndex::c_19;
    constexpr uint32_t cb_m_new   = tt::CBIndex::c_20;
    constexpr uint32_t cb_scale   = tt::CBIndex::c_21;
    constexpr uint32_t cb_l_cur   = tt::CBIndex::c_22;
    constexpr uint32_t cb_l_prev  = tt::CBIndex::c_23;
    constexpr uint32_t cb_o_cur   = tt::CBIndex::c_24;
    constexpr uint32_t cb_o_prev  = tt::CBIndex::c_25;
    constexpr uint32_t cb_o_final = tt::CBIndex::c_26;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_s);

    cb_wait_front(cb_meta, 1);
    const uint32_t my_tr      = read_cb_u32_mailbox(cb_meta, 0u);
    const uint32_t my_partial = read_cb_u32_mailbox(cb_meta, 1u);
    const uint32_t n_active   = read_cb_u32_mailbox(cb_meta, 2u);
    const uint32_t cid        = read_cb_u32_mailbox(cb_meta, 3u);
    cb_pop_front(cb_meta, 1);

    if (my_tr == 0u) return;

    cb_wait_front(cb_scaler, 1);
    if (my_partial != 0u) cb_wait_front(cb_mask, 1);
    cb_wait_front(cb_q, dht);

    uint32_t m_prev_cb = cb_m_prev;
    uint32_t m_next_cb = cb_m_new;
    uint32_t l_prev_cb = cb_l_prev;
    uint32_t o_prev_cb = cb_o_prev;
    uint32_t o_work_cb = cb_o_cur;

    for (uint32_t tr0 = 0u; tr0 < my_tr; tr0 += s_chunk) {
        const uint32_t t_cnt = (tr0 + s_chunk <= my_tr) ? s_chunk : (my_tr - tr0);
        const bool is_first  = (tr0 == 0u);
        const bool is_last   = (tr0 + t_cnt == my_tr);

        // 1. Scores S = Q @ K^T -> FP32 cb_s
        cb_wait_front(cb_k, t_cnt * dht);
        reconfig_full_operand<SrcOrder::Reverse>(cb_q, cb_k);
        pack_reconfig_data_format(cb_s);
        matmul_init(cb_q, cb_k, 1u);

        tile_regs_acquire();
        for (uint32_t j = 0u; j < t_cnt; ++j) {
            for (uint32_t k = 0u; k < dht; ++k) {
                matmul_tiles(cb_q, cb_k, k, j * dht + k, j);
            }
        }
        tile_regs_commit();
        if (is_last && my_partial != 0u) {
            const uint32_t n_full = t_cnt - 1u;
            if (n_full > 0u) cb_reserve_back(cb_s, n_full);
            cb_reserve_back(cb_m_cur, 1);
            tile_regs_wait();
            for (uint32_t j = 0u; j < n_full; ++j) pack_tile(j, cb_s);
            pack_reconfig_data_format(cb_m_cur);
            pack_tile(n_full, cb_m_cur);
            tile_regs_release();
            if (n_full > 0u) cb_push_back(cb_s, n_full);
            cb_push_back(cb_m_cur, 1);
            cb_pop_front(cb_k, t_cnt * dht);

            cb_wait_front(cb_m_cur, 1);
            reconfig_full_operand(cb_m_cur, cb_mask);
            add_init(cb_m_cur, cb_mask);
            tile_regs_acquire();
            add_tiles(cb_m_cur, cb_mask, 0u, 0u, 0u);
            tile_regs_commit();
            cb_reserve_back(cb_s, 1);
            tile_regs_wait();
            pack_reconfig_data_format(cb_s);
            pack_tile(0u, cb_s);
            tile_regs_release();
            cb_push_back(cb_s, 1);
            cb_pop_front(cb_m_cur, 1);
        } else {
            cb_reserve_back(cb_s, t_cnt);
            tile_regs_wait();
            for (uint32_t j = 0u; j < t_cnt; ++j) pack_tile(j, cb_s);
            tile_regs_release();
            cb_push_back(cb_s, t_cnt);
            cb_pop_front(cb_k, t_cnt * dht);
        }
        cb_wait_front(cb_s, t_cnt);

        // 2. Row-max m_cur
        const uint32_t m_dst_cb = is_first ? m_prev_cb : cb_m_cur;
        reconfig_full_operand(cb_s, cb_scaler);
        pack_reconfig_data_format(m_dst_cb);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(cb_s, cb_scaler, m_dst_cb);
        tile_regs_acquire();
        MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, true, fill_neginf_dst, (8), 0u, VectorMode::C)));
        for (uint32_t j = 0u; j < t_cnt; ++j) {
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW, true>(cb_s, cb_scaler, j, 0u, 0u);
        }
        tile_regs_commit();
        cb_reserve_back(m_dst_cb, 1);
        tile_regs_wait();
        pack_tile(0u, m_dst_cb);
        tile_regs_release();
        cb_push_back(m_dst_cb, 1);
        reduce_uninit();

        // 3. Running m update + scale = exp(m_prev - m_new)
        uint32_t m_use_cb = m_prev_cb;
        if (!is_first) {
            cb_wait_front(m_prev_cb, 1);
            cb_wait_front(cb_m_cur, 1);
            reconfig_full_operand_srca(m_prev_cb);
            copy_init(m_prev_cb);
            tile_regs_acquire();
            copy_tile(m_prev_cb, 0u, 0u);
            copy_tile(cb_m_cur,  0u, 1u);
            binary_max_tile_init();
            binary_max_tile(0u, 1u, 2u, VectorMode::C);
            sub_binary_tile_init();
            sub_binary_tile(0u, 2u, 0u);
            exp_tile_init<false, 0x3F800000u, InputClamping::ClampToNegative, true>();
            exp_tile<false, false, InputClamping::ClampToNegative, 8, true>(0u, VectorMode::C);
            tile_regs_commit();
            cb_reserve_back(m_next_cb, 1);
            cb_reserve_back(cb_scale, 1);
            tile_regs_wait();
            pack_reconfig_data_format(m_next_cb);
            pack_tile(2u, m_next_cb);
            pack_tile(0u, cb_scale);
            tile_regs_release();
            cb_push_back(m_next_cb, 1);
            cb_push_back(cb_scale, 1);
            cb_pop_front(m_prev_cb, 1);
            cb_pop_front(cb_m_cur, 1);
            m_use_cb = m_next_cb;
        }

        // 4. P = exp(S - m_use) -> cb_p_bf16 + cb_s (FP32)
        cb_wait_front(m_use_cb, 1);
        reconfig_full_operand(cb_s, m_use_cb);
        sub_bcast_cols_init(cb_s, m_use_cb);
        exp_tile_init<false, 0x3F800000u, InputClamping::ClampToNegative, true>();

        tile_regs_acquire();
        for (uint32_t j = 0u; j < t_cnt; ++j) {
            sub_tiles_bcast_cols(cb_s, m_use_cb, j, 0u, j);
            exp_tile<false, false, InputClamping::ClampToNegative, 8, true>(j, VectorMode::R);
        }
        tile_regs_commit();
        cb_pop_front(cb_s, t_cnt);
        cb_reserve_back(cb_s, t_cnt);
        cb_reserve_back(cb_p_bf16, t_cnt);
        tile_regs_wait();
        pack_reconfig_data_format(cb_p_bf16);
        for (uint32_t j = 0u; j < t_cnt; ++j) pack_tile(j, cb_p_bf16);
        pack_reconfig_data_format(cb_s);
        for (uint32_t j = 0u; j < t_cnt; ++j) pack_tile(j, cb_s);
        tile_regs_release();
        cb_push_back(cb_p_bf16, t_cnt);
        cb_push_back(cb_s, t_cnt);

        // 5. l_cur = sum_row(P)
        const uint32_t l_dst_cb = is_first ? l_prev_cb : cb_l_cur;
        cb_wait_front(cb_s, t_cnt);
        reconfig_full_operand(cb_scaler, cb_s);
        pack_reconfig_data_format(l_dst_cb);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_s, cb_scaler, l_dst_cb);
        tile_regs_acquire();
        for (uint32_t j = 0u; j < t_cnt; ++j) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_s, cb_scaler, j, 0u, 0u);
        }
        tile_regs_commit();
        cb_reserve_back(l_dst_cb, 1);
        tile_regs_wait();
        pack_tile(0u, l_dst_cb);
        tile_regs_release();
        cb_push_back(l_dst_cb, 1);
        reduce_uninit();
        cb_pop_front(cb_s, t_cnt);

        if (!is_first) {
            cb_wait_front(l_prev_cb, 1);
            cb_wait_front(cb_scale, 1);
            cb_wait_front(cb_l_cur, 1);
            reconfig_full_operand_srca(l_prev_cb);
            copy_init(l_prev_cb);
            tile_regs_acquire();
            copy_tile(l_prev_cb, 0u, 0u);
            copy_tile(cb_scale,  0u, 1u);
            copy_tile(cb_l_cur,  0u, 2u);
            mul_binary_tile_init();
            mul_binary_tile(0u, 1u, 0u);
            add_binary_tile_init();
            add_binary_tile(0u, 2u, 0u);
            tile_regs_commit();
            cb_pop_front(l_prev_cb, 1);
            cb_pop_front(cb_l_cur, 1);
            cb_reserve_back(l_prev_cb, 1);
            tile_regs_wait();
            pack_reconfig_data_format(l_prev_cb);
            pack_tile(0u, l_prev_cb);
            tile_regs_release();
            cb_push_back(l_prev_cb, 1);
        }

        // 6. O_block = P_bf16 @ V (chunked d0 += 4 for 4-reg FP32 DST budget)
        const uint32_t o_dst_cb = is_first ? o_prev_cb : o_work_cb;
        cb_wait_front(cb_p_bf16, t_cnt);
        cb_wait_front(cb_v, t_cnt * dht);
        reconfig_full_operand<SrcOrder::Reverse>(cb_p_bf16, cb_v);
        pack_reconfig_data_format(o_dst_cb);
        matmul_init(cb_p_bf16, cb_v, 0u);

        for (uint32_t d0 = 0u; d0 < dht; d0 += 4u) {
            tile_regs_acquire();
            for (uint32_t c = 0u; c < 4u; ++c) {
                for (uint32_t j = 0u; j < t_cnt; ++j) {
                    matmul_tiles(cb_p_bf16, cb_v, j, j * dht + d0 + c, c);
                }
            }
            tile_regs_commit();
            cb_reserve_back(o_dst_cb, 4);
            tile_regs_wait();
            for (uint32_t c = 0u; c < 4u; ++c) pack_tile(c, o_dst_cb);
            tile_regs_release();
            cb_push_back(o_dst_cb, 4);
        }
        cb_pop_front(cb_p_bf16, t_cnt);
        cb_pop_front(cb_v, t_cnt * dht);

        if (!is_first) {
            cb_wait_front(o_prev_cb, dht);
            cb_wait_front(o_work_cb, dht);
            for (uint32_t d0 = 0u; d0 < dht; d0 += 2u) {
                reconfig_full_operand(o_prev_cb, cb_scale);
                mul_bcast_cols_init(o_prev_cb, cb_scale);
                tile_regs_acquire();
                mul_tiles_bcast_cols(o_prev_cb, cb_scale, 0u, 0u, 0u);
                mul_tiles_bcast_cols(o_prev_cb, cb_scale, 1u, 0u, 1u);
                reconfig_full_operand_srca(o_work_cb);
                copy_init(o_work_cb);
                copy_tile(o_work_cb, 0u, 2u);
                copy_tile(o_work_cb, 1u, 3u);
                add_binary_tile_init();
                add_binary_tile(0u, 2u, 0u);
                add_binary_tile(1u, 3u, 1u);
                tile_regs_commit();
                cb_pop_front(o_prev_cb, 2);
                cb_pop_front(o_work_cb, 2);
                cb_reserve_back(o_prev_cb, 2);
                tile_regs_wait();
                pack_reconfig_data_format(o_prev_cb);
                pack_tile(0u, o_prev_cb);
                pack_tile(1u, o_prev_cb);
                tile_regs_release();
                cb_push_back(o_prev_cb, 2);
            }
            cb_pop_front(cb_scale, 1);

            const uint32_t tmp_m = m_prev_cb;
            m_prev_cb = m_next_cb;
            m_next_cb = tmp_m;
        }
    }

    if (cid != 0u) {
        cb_wait_front(m_prev_cb, 1);
        reconfig_full_operand_srca(m_prev_cb);
        copy_init(m_prev_cb);
        tile_regs_acquire();
        copy_tile(m_prev_cb, 0u, 0u);
        tile_regs_commit();
        cb_reserve_back(cb_m_cur, 1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_m_cur);
        pack_tile(0u, cb_m_cur);
        tile_regs_release();
        cb_push_back(cb_m_cur, 1);
        cb_pop_front(m_prev_cb, 1);

        cb_pop_front(cb_q, dht);
        cb_pop_front(cb_scaler, 1);
        if (my_partial != 0u) cb_pop_front(cb_mask, 1);
        return;
    }

    for (uint32_t p = 1u; p < n_active; ++p) {
        cb_wait_front(m_prev_cb, 1);
        cb_wait_front(cb_peer_m, 1);
        reconfig_full_operand_srca(m_prev_cb);
        copy_init(m_prev_cb);
        tile_regs_acquire();
        copy_tile(m_prev_cb, 0u, 0u);
        copy_tile(cb_peer_m, 0u, 1u);
        binary_max_tile_init();
        binary_max_tile(0u, 1u, 2u, VectorMode::C);
        sub_binary_tile_init();
        sub_binary_tile(0u, 2u, 0u);
        sub_binary_tile(1u, 2u, 1u);
        exp_tile_init<false, 0x3F800000u, InputClamping::ClampToNegative, true>();
        exp_tile<false, false, InputClamping::ClampToNegative, 8, true>(0u, VectorMode::C);
        exp_tile<false, false, InputClamping::ClampToNegative, 8, true>(1u, VectorMode::C);
        tile_regs_commit();
        cb_reserve_back(m_next_cb, 1);
        cb_reserve_back(cb_scale,  1);
        cb_reserve_back(cb_m_cur,  1);
        tile_regs_wait();
        pack_reconfig_data_format(m_next_cb);
        pack_tile(2u, m_next_cb);
        pack_tile(0u, cb_scale);
        pack_tile(1u, cb_m_cur);
        tile_regs_release();
        cb_push_back(m_next_cb, 1);
        cb_push_back(cb_scale,  1);
        cb_push_back(cb_m_cur,  1);
        cb_pop_front(m_prev_cb, 1);
        cb_pop_front(cb_peer_m, 1);

        cb_wait_front(l_prev_cb, 1);
        cb_wait_front(cb_peer_l, 1);
        cb_wait_front(cb_scale,  1);
        cb_wait_front(cb_m_cur,  1);
        reconfig_full_operand_srca(l_prev_cb);
        copy_init(l_prev_cb);
        tile_regs_acquire();
        copy_tile(l_prev_cb, 0u, 0u);
        copy_tile(cb_scale,  0u, 1u);
        copy_tile(cb_peer_l, 0u, 2u);
        copy_tile(cb_m_cur,  0u, 3u);
        mul_binary_tile_init();
        mul_binary_tile(0u, 1u, 0u);
        mul_binary_tile(2u, 3u, 2u);
        add_binary_tile_init();
        add_binary_tile(0u, 2u, 0u);
        tile_regs_commit();
        cb_pop_front(l_prev_cb, 1);
        cb_pop_front(cb_peer_l, 1);
        cb_reserve_back(l_prev_cb, 1);
        tile_regs_wait();
        pack_reconfig_data_format(l_prev_cb);
        pack_tile(0u, l_prev_cb);
        tile_regs_release();
        cb_push_back(l_prev_cb, 1);

        cb_wait_front(o_prev_cb, dht);
        cb_wait_front(cb_peer_o, dht);
        reconfig_full_operand(o_prev_cb, cb_scale);
        mul_bcast_cols_init(o_prev_cb, cb_scale);
        add_binary_tile_init();
        for (uint32_t d0 = 0u; d0 < dht; d0 += 2u) {
            tile_regs_acquire();
            mul_tiles_bcast_cols(o_prev_cb, cb_scale, 0u, 0u, 0u);
            mul_tiles_bcast_cols(o_prev_cb, cb_scale, 1u, 0u, 1u);
            mul_tiles_bcast_cols(cb_peer_o, cb_m_cur, 0u, 0u, 2u);
            mul_tiles_bcast_cols(cb_peer_o, cb_m_cur, 1u, 0u, 3u);
            add_binary_tile(0u, 2u, 0u);
            add_binary_tile(1u, 3u, 1u);
            tile_regs_commit();
            cb_pop_front(o_prev_cb, 2);
            cb_pop_front(cb_peer_o, 2);
            cb_reserve_back(o_prev_cb, 2);
            tile_regs_wait();
            pack_reconfig_data_format(o_prev_cb);
            pack_tile(0u, o_prev_cb);
            pack_tile(1u, o_prev_cb);
            tile_regs_release();
            cb_push_back(o_prev_cb, 2);
        }
        cb_pop_front(cb_scale, 1);
        cb_pop_front(cb_m_cur, 1);

        const uint32_t tmp_m = m_prev_cb;
        m_prev_cb = m_next_cb;
        m_next_cb = tmp_m;
    }

    cb_wait_front(l_prev_cb, 1);
    reconfig_full_operand_srca(l_prev_cb);
    copy_init(l_prev_cb);
    recip_tile_init();
    tile_regs_acquire();
    copy_tile(l_prev_cb, 0u, 0u);
    recip_tile(0u, VectorMode::C);
    tile_regs_commit();
    cb_reserve_back(cb_scale, 1);
    tile_regs_wait();
    pack_reconfig_data_format(cb_scale);
    pack_tile(0u, cb_scale);
    tile_regs_release();
    cb_push_back(cb_scale, 1);
    cb_pop_front(l_prev_cb, 1);
    cb_pop_front(m_prev_cb, 1);

    cb_wait_front(o_prev_cb, dht);
    cb_wait_front(cb_scale, 1);
    reconfig_full_operand(o_prev_cb, cb_scale);
    pack_reconfig_data_format(cb_o_final);
    mul_bcast_cols_init(o_prev_cb, cb_scale);
    for (uint32_t d0 = 0u; d0 < dht; d0 += 4u) {
        tile_regs_acquire();
        for (uint32_t c = 0u; c < 4u; ++c) {
            mul_tiles_bcast_cols(o_prev_cb, cb_scale, 0u + c, 0u, c);
        }
        tile_regs_commit();
        cb_pop_front(o_prev_cb, 4);
        cb_reserve_back(cb_o_final, 4);
        tile_regs_wait();
        for (uint32_t c = 0u; c < 4u; ++c) pack_tile(c, cb_o_final);
        tile_regs_release();
        cb_push_back(cb_o_final, 4);
    }
    cb_pop_front(cb_scale, 1);

    cb_pop_front(cb_q, dht);
    cb_pop_front(cb_scaler, 1);
    if (my_partial != 0u) cb_pop_front(cb_mask, 1);
}
