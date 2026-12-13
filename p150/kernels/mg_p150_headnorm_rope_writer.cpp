// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma Pure-Hardware HeadNorm + RoPE Writer (BRISC)
// Writes Q heads into [1, 1, 32, KV_tp * D] q_attn_l1 (GQA-grouped) and K/V heads into
// [1, KV_tp, kv_slots, D] 1024-ring sliding or linear global KV caches.

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t step_in_addr  = get_arg_val<uint32_t>(0);
    const uint32_t q_out_addr    = get_arg_val<uint32_t>(1);
    const uint32_t kv_dst_addr   = get_arg_val<uint32_t>(2);
    const uint32_t head_role     = get_arg_val<uint32_t>(3);
    const uint32_t is_full       = get_arg_val<uint32_t>(4);
    const uint32_t dht           = get_arg_val<uint32_t>(5); // 4 (D=128) or 8 (D=256)
    const uint32_t q_tp          = get_arg_val<uint32_t>(6); // 16 (27B), 4 or 8 (4B)
    const uint32_t kv_tp         = get_arg_val<uint32_t>(7); // 8 (27B), 2 or 4 (4B)
    const uint32_t kv_slot_tiles = get_arg_val<uint32_t>(8); // kv_slots / 32 (32 for sliding, max_ctx/32 for global)

    constexpr uint32_t kStepInBytes = 64u;
    const uint32_t half_t    = dht >> 1;
    const uint32_t gqa_group = q_tp / kv_tp;
    const bool is_q = (head_role < q_tp);
    const bool is_v = (head_role >= q_tp + kv_tp);

    constexpr auto step_args = TensorAccessorArgs<0>();
    constexpr auto qout_args = TensorAccessorArgs<step_args.next_compile_time_args_offset(), step_args.next_common_runtime_args_offset()>();
    constexpr auto kv_args   = TensorAccessorArgs<qout_args.next_compile_time_args_offset(), qout_args.next_common_runtime_args_offset()>();

    const auto step_acc = TensorAccessor(step_args, step_in_addr, kStepInBytes);
    const auto qout_acc = TensorAccessor(qout_args, q_out_addr,   2048u);
    const auto kv_acc   = TensorAccessor(kv_args,   kv_dst_addr,  2048u);

    cb_reserve_back(8, 1);
    const uint32_t scr_l1 = get_write_ptr(8);
    const uint32_t rmw_l1 = scr_l1 + 64u;
    noc_async_read(step_acc.get_noc_addr(0u, 0u), scr_l1, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint32_t* ctrl_u32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scr_l1);
    const uint32_t cur_pos   = ctrl_u32[1];
    const uint32_t update_kv = ctrl_u32[2];
    if (!is_q && update_kv == 0u) return;

    cb_wait_front(21, 1);
    cb_wait_front(22, 1);
    const uint32_t out0_l1 = get_read_ptr(21);
    const uint32_t out1_l1 = get_read_ptr(22);

    if (is_q) {
        const uint32_t kv_h     = head_role / gqa_group;
        const uint32_t q_in_grp = head_role - kv_h * gqa_group;
        const uint32_t rr_bytes = q_in_grp * 32u;
        const uint32_t q_base   = kv_h * dht;
        for (uint32_t t = 0u; t < half_t; ++t) {
            const uint64_t d0 = qout_acc.get_noc_addr(q_base + t, 0u);
            noc_async_write(out0_l1 + t * 64u,       d0 + rr_bytes,        32u);
            noc_async_write(out0_l1 + t * 64u + 32u, d0 + 512u + rr_bytes, 32u);

            const uint64_t d1 = qout_acc.get_noc_addr(q_base + half_t + t, 0u);
            noc_async_write(out1_l1 + t * 64u,       d1 + rr_bytes,        32u);
            noc_async_write(out1_l1 + t * 64u + 32u, d1 + 512u + rr_bytes, 32u);
        }
        noc_async_write_barrier();
    } else {
        const uint32_t kh           = is_v ? (head_role - q_tp - kv_tp) : (head_role - q_tp);
        const uint32_t sliding_mask = kv_slot_tiles * 32u - 1u;
        const uint32_t slot         = is_full ? cur_pos : (cur_pos & sliding_mask);
        const uint32_t tr     = slot >> 5;
        const uint32_t rr     = slot & 31u;
        const uint32_t r_face = (rr >= 16u) ? 512u : 0u;
        const uint32_t rr_u16 = (rr & 15u) * 16u;
        const uint32_t k_head_off = kh * kv_slot_tiles * dht;
        volatile tt_l1_ptr uint16_t* rmw_u16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rmw_l1);
        const volatile tt_l1_ptr uint16_t* b0 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(out0_l1);
        const volatile tt_l1_ptr uint16_t* b1 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(out1_l1);
        for (uint32_t t = 0u; t < dht; ++t) {
            const uint32_t tid = k_head_off + tr * dht + t;
            noc_async_read_tile(tid, kv_acc, rmw_l1);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint16_t* src = (t < half_t) ? (b0 + t * 32u) : (b1 + (t - half_t) * 32u);
            for (uint32_t c = 0u; c < 16u; ++c) {
                rmw_u16[r_face + rr_u16 + c]        = src[c];
                rmw_u16[r_face + 256u + rr_u16 + c] = src[16u + c];
            }
            noc_async_write_tile(tid, kv_acc, rmw_l1);
            noc_async_writes_flushed();
        }
        noc_async_write_barrier();
    }

    cb_pop_front(21, 1);
    cb_pop_front(22, 1);
}
