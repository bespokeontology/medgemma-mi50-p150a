// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma 2 Pure-Hardware HeadNorm + RoPE Reader (NCRISC)
// Supports sliding (D=256, dht=8, half=128) and global (D=512, dht=16, half=256) heads, plus k_eq_v & weightless V-norm.
// Roles: [0..q_tp-1]=Q, [q_tp..q_tp+kv_tp-1]=K, [q_tp+kv_tp..q_tp+2*kv_tp-1]=V.

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t step_in_addr = get_arg_val<uint32_t>(0);
    const uint32_t qkv_addr     = get_arg_val<uint32_t>(1);
    const uint32_t hnorm_addr   = get_arg_val<uint32_t>(2);
    const uint32_t rope_addr    = get_arg_val<uint32_t>(3);
    const uint32_t head_role    = get_arg_val<uint32_t>(4);
    const uint32_t head_dim     = get_arg_val<uint32_t>(5); // 256 or 512
    const uint32_t norm_row     = get_arg_val<uint32_t>(6);
    const uint32_t q_tp         = get_arg_val<uint32_t>(7); // 8 (26B TP2), 4 (E4B TP2), 8 (E4B TP1)
    const uint32_t kv_tp        = get_arg_val<uint32_t>(8); // 4/1 (26B), 1/2 (E4B)
    const uint32_t k_eq_v       = get_arg_val<uint32_t>(9); // 1 when global attention_k_eq_v=true

    constexpr uint32_t kStepInBytes = 64u;
    const uint32_t dht            = head_dim >> 5;
    const uint32_t half           = head_dim >> 1;
    const uint32_t half_t         = dht >> 1;
    const uint32_t rope_ang       = head_dim >> 1;
    const uint32_t rope_row_bytes = rope_ang * 8u; // cos + sin FP32
    const bool is_q = (head_role < q_tp);
    const bool is_v = (head_role >= q_tp + kv_tp);

    constexpr auto step_args = TensorAccessorArgs<0>();
    constexpr auto qkv_args  = TensorAccessorArgs<step_args.next_compile_time_args_offset(), step_args.next_common_runtime_args_offset()>();
    constexpr auto nrm_args  = TensorAccessorArgs<qkv_args.next_compile_time_args_offset(), qkv_args.next_common_runtime_args_offset()>();
    constexpr auto rope_args = TensorAccessorArgs<nrm_args.next_compile_time_args_offset(), nrm_args.next_common_runtime_args_offset()>();

    const auto step_acc = TensorAccessor(step_args, step_in_addr, kStepInBytes);
    const auto qkv_acc  = TensorAccessor(qkv_args,  qkv_addr,     1024u); // 16x32 BF16 tiles!
    const auto nrm_acc  = TensorAccessor(nrm_args,  hnorm_addr,   512u * 4u); // Max global head_dim = 512
    const auto rope_acc = TensorAccessor(rope_args, rope_addr,    rope_row_bytes);

    cb_reserve_back(7, 1);
    const uint32_t meta_l1 = get_write_ptr(7);
    noc_async_read(step_acc.get_noc_addr(0u, 0u), meta_l1, 64u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint32_t* ctrl_u32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(meta_l1);
    const uint32_t cur_pos   = ctrl_u32[1];
    const uint32_t update_kv = ctrl_u32[2];
    const uint32_t active    = (!is_q && update_kv == 0u) ? 0u : 1u;

    volatile tt_l1_ptr uint32_t* meta_w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1);
    meta_w[0] = active;
    meta_w[1] = cur_pos;
    meta_w[2] = is_v ? 1u : 0u;
    cb_push_back(7, 1);
    if (active == 0u) return;

    for (uint32_t c = 0u; c < 7u; ++c) cb_reserve_back(c, 1);
    const uint32_t x0_l1  = get_write_ptr(0);
    const uint32_t x1_l1  = get_write_ptr(1);
    const uint32_t g0_l1  = get_write_ptr(2);
    const uint32_t g1_l1  = get_write_ptr(3);
    const uint32_t cos_l1 = get_write_ptr(4);
    const uint32_t sin_l1 = get_write_ptr(5);
    const uint32_t sc_l1  = get_write_ptr(6);

    volatile tt_l1_ptr uint32_t* zx0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x0_l1);
    volatile tt_l1_ptr uint32_t* zx1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x1_l1);
    for (uint32_t i = half / 2u; i < 256u; ++i) { zx0[i] = 0u; zx1[i] = 0u; }

    volatile tt_l1_ptr uint32_t* sc_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sc_l1);
    for (uint32_t i = 0u; i < 256u; ++i) sc_u32[i] = 0x3F803F80u;

    const uint32_t qkv_role   = (is_v && k_eq_v != 0u) ? (head_role - kv_tp) : head_role;
    const uint32_t tile_start = qkv_role * dht;
    for (uint32_t t = 0u; t < half_t; ++t) {
        const uint64_t n0 = qkv_acc.get_noc_addr(tile_start + t, 0u);
        noc_async_read(n0,        x0_l1 + t * 64u,       32u);
        noc_async_read(n0 + 512u, x0_l1 + t * 64u + 32u, 32u);

        const uint64_t n1 = qkv_acc.get_noc_addr(tile_start + half_t + t, 0u);
        noc_async_read(n1,        x1_l1 + t * 64u,       32u);
        noc_async_read(n1 + 512u, x1_l1 + t * 64u + 32u, 32u);
    }

    if (!is_v) {
        const uint64_t gn = nrm_acc.get_noc_addr(norm_row, 0u);
        noc_async_read(gn,             g0_l1, half * 4u);
        noc_async_read(gn + half * 4u, g1_l1, half * 4u);

        const uint64_t rn = rope_acc.get_noc_addr(cur_pos, 0u);
        noc_async_read(rn,                 cos_l1, rope_ang * 4u);
        noc_async_read(rn + rope_ang * 4u, sin_l1, rope_ang * 4u);
    } else {
        volatile tt_l1_ptr uint32_t* g0u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(g0_l1);
        volatile tt_l1_ptr uint32_t* g1u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(g1_l1);
        volatile tt_l1_ptr uint32_t* cu  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cos_l1);
        volatile tt_l1_ptr uint32_t* su  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sin_l1);
        for (uint32_t j = 0u; j < half; ++j) {
            g0u[j] = 0x3F800000u;
            g1u[j] = 0x3F800000u;
            cu[j]  = 0x3F800000u;
            su[j]  = 0x00000000u;
        }
    }

    noc_async_read_barrier();
    for (uint32_t c = 0u; c < 7u; ++c) cb_push_back(c, 1);
}
