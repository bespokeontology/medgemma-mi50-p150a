// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma Multi-Head 4-Core-Per-KV-Head Split-KV Flash-GQA Reader (NCRISC)
// Supports sliding 1024-ring (32 tile-rows) & global DRAM, dht=4 (27B D=128) or dht=8 (4B D=256).

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t step_in_addr  = get_arg_val<uint32_t>(0);
    const uint32_t q_addr        = get_arg_val<uint32_t>(1);
    const uint32_t k_addr        = get_arg_val<uint32_t>(2);
    const uint32_t v_addr        = get_arg_val<uint32_t>(3);
    const uint32_t is_full       = get_arg_val<uint32_t>(4);
    const uint32_t cid           = get_arg_val<uint32_t>(5); // 0..split_k-1 within KV head group
    const uint32_t n_cores       = get_arg_val<uint32_t>(6); // split_k = 4
    const uint32_t dht           = get_arg_val<uint32_t>(7); // 4 (D=128) or 8 (D=256)
    const uint32_t s_chunk       = get_arg_val<uint32_t>(8); // 4 or 2
    const uint32_t kv_h          = get_arg_val<uint32_t>(9); // 0..KV_tp-1
    const uint32_t kv_slot_tiles = get_arg_val<uint32_t>(10);

    constexpr uint32_t kStepInBytes = 64u;
    constexpr auto step_args = TensorAccessorArgs<0>();
    constexpr auto q_args    = TensorAccessorArgs<step_args.next_compile_time_args_offset(), step_args.next_common_runtime_args_offset()>();
    constexpr auto k_args    = TensorAccessorArgs<q_args.next_compile_time_args_offset(), q_args.next_common_runtime_args_offset()>();
    constexpr auto v_args    = TensorAccessorArgs<k_args.next_compile_time_args_offset(), k_args.next_common_runtime_args_offset()>();

    const auto step_acc = TensorAccessor(step_args, step_in_addr, kStepInBytes);
    const auto q_acc    = TensorAccessor(q_args,    q_addr,       2048u);
    const auto k_acc    = TensorAccessor(k_args,    k_addr,       2048u);
    const auto v_acc    = TensorAccessor(v_args,    v_addr,       2048u);

    cb_reserve_back(7, 1);
    const uint32_t meta_l1 = get_write_ptr(7);
    noc_async_read(step_acc.get_noc_addr(0u, 0u), meta_l1, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t cur_pos = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_l1)[1];

    // Sliding window is 1024 tokens (32 tile-rows on 26B) or 512 tokens (16 tile-rows on E4B)
    const uint32_t sliding_tiles = kv_slot_tiles;
    const uint32_t sliding_mask  = sliding_tiles * 32u - 1u;
    const uint32_t active_tr     = (!is_full && cur_pos >= sliding_mask) ? sliding_tiles : ((cur_pos >> 5) + 1u);
    const uint32_t has_partial   = (!is_full && cur_pos >= sliding_mask) ? 0u : (((cur_pos & 31u) != 31u) ? 1u : 0u);
    const uint32_t valid_last    = (cur_pos & 31u) + 1u;

    const uint32_t tr_per_core = (active_tr + n_cores - 1u) / n_cores;
    const uint32_t tr_beg      = cid * tr_per_core;
    const uint32_t tr_end      = (tr_beg + tr_per_core < active_tr) ? (tr_beg + tr_per_core) : active_tr;
    const uint32_t my_tr       = (tr_beg < active_tr) ? (tr_end - tr_beg) : 0u;
    const uint32_t n_active    = (active_tr + tr_per_core - 1u) / tr_per_core;
    const uint32_t my_partial  = (has_partial != 0u && my_tr > 0u && tr_end == active_tr) ? 1u : 0u;

    volatile tt_l1_ptr uint32_t* meta_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1);
    meta_w[0] = my_tr;
    meta_w[1] = my_partial;
    meta_w[2] = n_active;
    meta_w[3] = cid;
    cb_push_back(7, 1);

    cb_reserve_back(11, 1);
    volatile tt_l1_ptr uint32_t* mw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(11));
    mw[0] = my_tr;
    mw[1] = n_active;
    mw[2] = cid;
    cb_push_back(11, 1);

    if (my_tr == 0u) return;

    cb_reserve_back(4, 1);
    volatile tt_l1_ptr uint32_t* sc_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(4));
    for (uint32_t i = 0u; i < 32u; ++i) {
        sc_u32[i]        = 0x3F803F80u;
        sc_u32[128u + i] = 0x3F803F80u;
    }
    cb_push_back(4, 1);

    if (my_partial != 0u) {
        cb_reserve_back(3, 1);
        volatile tt_l1_ptr uint32_t* m_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3));
        constexpr uint32_t kNegInfBits = 0xCE6E6B28u; // -1.0e9f
        for (uint32_t r = 0u; r < 16u; ++r) {
            for (uint32_t c = 0u; c < 16u; ++c) {
                m_u32[r * 16u + c]        = (c < valid_last) ? 0u : kNegInfBits;
                m_u32[256u + r * 16u + c] = ((16u + c) < valid_last) ? 0u : kNegInfBits;
            }
        }
        for (uint32_t i = 512u; i < 1024u; ++i) m_u32[i] = 0u;
        cb_push_back(3, 1);
    }

    cb_reserve_back(0, dht);
    const uint32_t q_l1   = get_write_ptr(0);
    const uint32_t q_base = kv_h * dht;
    for (uint32_t t = 0u; t < dht; ++t) {
        noc_async_read_page(q_base + t, q_acc, q_l1 + t * 2048u);
    }
    noc_async_read_barrier();
    cb_push_back(0, dht);

    const uint32_t kv_head_off = kv_h * kv_slot_tiles * dht;
    for (uint32_t off = 0u; off < my_tr; off += s_chunk) {
        const uint32_t t_cnt   = (off + s_chunk <= my_tr) ? s_chunk : (my_tr - off);
        const uint32_t n_tiles = t_cnt * dht;

        cb_reserve_back(1, n_tiles);
        const uint32_t k_l1 = get_write_ptr(1);
        for (uint32_t j = 0u; j < t_cnt; ++j) {
            const uint32_t base = kv_head_off + (tr_beg + off + j) * dht;
            for (uint32_t t = 0u; t < dht; ++t) {
                noc_async_read_page(base + t, k_acc, k_l1 + (j * dht + t) * 2048u);
            }
        }
        noc_async_read_barrier();
        cb_push_back(1, n_tiles);

        cb_reserve_back(2, n_tiles);
        const uint32_t v_l1 = get_write_ptr(2);
        for (uint32_t j = 0u; j < t_cnt; ++j) {
            const uint32_t base = kv_head_off + (tr_beg + off + j) * dht;
            for (uint32_t t = 0u; t < dht; ++t) {
                noc_async_read_page(base + t, v_acc, v_l1 + (j * dht + t) * 2048u);
            }
        }
        noc_async_read_barrier();
        cb_push_back(2, n_tiles);
    }
}
