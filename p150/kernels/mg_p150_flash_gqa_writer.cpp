// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma Multi-Head 4-Core-Per-KV-Head Split-KV Flash-GQA Writer (BRISC)
// Ships peer (m, l, O) tiles to KV-group leader, merges on leader, and scatters GQA Q heads to ao_l1.

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t ao_addr   = get_arg_val<uint32_t>(0);
    const uint32_t dht       = get_arg_val<uint32_t>(1); // 4 or 8
    const uint32_t lead_x    = get_arg_val<uint32_t>(2);
    const uint32_t lead_y    = get_arg_val<uint32_t>(3);
    const uint32_t n_peers   = get_arg_val<uint32_t>(4); // split_k - 1 = 3
    const uint32_t gqa_heads = get_arg_val<uint32_t>(5); // 2 (both 27B & 4B)
    const uint32_t kv_h      = get_arg_val<uint32_t>(6); // 0..KV_tp-1

    constexpr auto ao_args = TensorAccessorArgs<0>();
    const auto ao_acc = TensorAccessor(ao_args, ao_addr, 2048u);

    cb_wait_front(11, 1);
    const volatile tt_l1_ptr uint32_t* mw = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(11));
    const uint32_t my_tr    = mw[0];
    const uint32_t n_active = mw[1];
    const uint32_t cid      = mw[2];
    cb_pop_front(11, 1);

    if (my_tr == 0u) return;

    const uint32_t sem_addr = get_semaphore(0u);
    cb_reserve_back(8,  n_peers);
    cb_reserve_back(9,  n_peers);
    cb_reserve_back(10, n_peers * dht);
    const uint32_t peer_m_base = get_write_ptr(8);
    const uint32_t peer_l_base = get_write_ptr(9);
    const uint32_t peer_o_base = get_write_ptr(10);

    if (cid != 0u) {
        const uint32_t slot = cid - 1u;
        cb_wait_front(18, 1);   // cb_m_cur
        cb_wait_front(23, 1);   // cb_l_prev
        cb_wait_front(25, dht); // cb_o_prev
        noc_async_write(get_read_ptr(18), get_noc_addr(lead_x, lead_y, peer_m_base + slot * 4096u), 4096u);
        noc_async_write(get_read_ptr(23), get_noc_addr(lead_x, lead_y, peer_l_base + slot * 4096u), 4096u);
        noc_async_write(get_read_ptr(25), get_noc_addr(lead_x, lead_y, peer_o_base + slot * dht * 4096u), dht * 4096u);
        noc_async_writes_flushed();
        noc_semaphore_inc(get_noc_addr(lead_x, lead_y, sem_addr), 1u);
        noc_async_write_barrier();
        cb_pop_front(18, 1);
        cb_pop_front(23, 1);
        cb_pop_front(25, dht);
        return;
    }

    if (n_active > 1u) {
        volatile tt_l1_ptr uint32_t* sptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        noc_semaphore_wait(sptr, n_active - 1u);
        noc_semaphore_set(sptr, 0u);
        cb_push_back(8,  n_active - 1u);
        cb_push_back(9,  n_active - 1u);
        cb_push_back(10, (n_active - 1u) * dht);
    }

    cb_wait_front(26, dht);
    const uint32_t o_l1 = get_read_ptr(26);
    const uint32_t ao_head_base = kv_h * gqa_heads * dht;
    for (uint32_t qh = 0u; qh < gqa_heads; ++qh) {
        const uint32_t row_off = qh * 32u;
        for (uint32_t t = 0u; t < dht; ++t) {
            const uint32_t src_t = o_l1 + t * 2048u;
            const uint64_t dst_n = ao_acc.get_noc_addr(ao_head_base + qh * dht + t, 0u);
            noc_async_write(src_t + row_off,        dst_n,        32u);
            noc_async_write(src_t + 512u + row_off, dst_n + 512u, 32u);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(26, dht);
}
