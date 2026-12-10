// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma Fused 8-Core (8x1) 16x32 L1 RMSNorm + Add + PreNorm Writer (BRISC)
// 100% hardware gather/reduce/multicast via TRISC rsqrt_tile (zero BRISC float math).

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

namespace {

template <typename Acc>
FORCE_INLINE void write_rows_to_tiles(uint32_t src_l1, const Acc& acc, uint32_t t0, uint32_t tpc) {
    for (uint32_t r = 0u; r < tpc; ++r) {
        const uint32_t s   = r >> 4;
        const uint32_t rr  = r & 15u;
        const uint32_t src = src_l1 + s * 1024u;
        const uint64_t a   = acc.get_noc_addr(t0 + r, 0u);
        noc_async_write(src + rr * 32u,        a,        32u);
        noc_async_write(src + 512u + rr * 32u, a + 512u, 32u);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t h_out_addr  = get_arg_val<uint32_t>(0);
    const uint32_t h_alt_addr  = get_arg_val<uint32_t>(1);
    const uint32_t xn_out_addr = get_arg_val<uint32_t>(2);
    const uint32_t core_c      = get_arg_val<uint32_t>(3);  // 0..7
    const uint32_t flags       = get_arg_val<uint32_t>(4);  // bit0: do_add_res, bit1: do_norm2, bit3: emit_h, bit4: emit_h_alt
    const uint32_t c0_x        = get_arg_val<uint32_t>(5);
    const uint32_t c0_y        = get_arg_val<uint32_t>(6);
    const uint32_t mcast_x0    = get_arg_val<uint32_t>(7);
    const uint32_t mcast_y0    = get_arg_val<uint32_t>(8);
    const uint32_t mcast_x1    = get_arg_val<uint32_t>(9);
    const uint32_t mcast_y1    = get_arg_val<uint32_t>(10);
    const uint32_t xn_page_b   = get_arg_val<uint32_t>(11);
    const uint32_t h_page_b    = get_arg_val<uint32_t>(12);
    const uint32_t tpc         = get_arg_val<uint32_t>(13);
    const uint32_t n_sub       = get_arg_val<uint32_t>(14);

    const bool do_add_res = (flags & 1u) != 0u;
    const bool do_norm2   = (flags & 2u) != 0u;
    const bool emit_h     = (flags & 8u) != 0u;
    const bool emit_h_alt = (flags & 16u) != 0u;
    const uint32_t t0     = core_c * tpc;

    constexpr auto h_args    = TensorAccessorArgs<0>();
    constexpr auto halt_args = TensorAccessorArgs<h_args.next_compile_time_args_offset(), h_args.next_common_runtime_args_offset()>();
    constexpr auto xn_args   = TensorAccessorArgs<halt_args.next_compile_time_args_offset(), halt_args.next_common_runtime_args_offset()>();

    const auto h_acc    = TensorAccessor(h_args,    h_out_addr,  h_page_b);
    const auto halt_acc = TensorAccessor(halt_args, h_alt_addr,  2048u);
    const auto xn_acc   = TensorAccessor(xn_args,   xn_out_addr, xn_page_b);

    cb_reserve_back(7, 1);
    const uint32_t scratch_l1  = get_write_ptr(7);
    const uint32_t flag_one_l1 = scratch_l1 + 256u;

    if (core_c == 0u) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_one_l1) = 1u;
        cb_reserve_back(6, 1);
        volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
        for (uint32_t i = 0u; i < 512u; ++i) z[i] = 0u;
    }

    auto run_allreduce_inv = [&](uint32_t ss_off, uint32_t sem_gather_id, uint32_t sem_wake_id, bool reserve_c6) {
        cb_reserve_back(5, 1);
        const uint32_t inv_in_l1 = get_write_ptr(5);

        const uint32_t gather_sem_addr = get_semaphore(sem_gather_id);
        const uint32_t wake_sem_addr   = get_semaphore(sem_wake_id);

        cb_wait_front(17, 1);
        const uint32_t ss_l1 = get_read_ptr(17);
        noc_async_write(ss_l1, get_noc_addr(c0_x, c0_y, scratch_l1 + ss_off + core_c * 16u), 16u);
        noc_async_writes_flushed();
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, gather_sem_addr), 1u);
        cb_pop_front(17, 1);

        if (core_c == 0u) {
            volatile tt_l1_ptr uint32_t* gsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_sem_addr);
            noc_semaphore_wait(gsem, 8u);
            noc_semaphore_set(gsem, 0u);
            invalidate_l1_cache();

            if (reserve_c6) cb_reserve_back(6, 1);
            const uint32_t red_l1 = get_write_ptr(6);
            const volatile tt_l1_ptr uint32_t* src = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scratch_l1 + ss_off);
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(red_l1);
            for (uint32_t c = 0u; c < 8u; ++c) dst[c] = src[c * 4u];
            cb_push_back(6, 1);

            cb_wait_front(18, 1);
            const uint32_t inv_out_l1 = get_read_ptr(18);
            const uint64_t mcast_inv = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, inv_in_l1);
            const uint64_t mcast_sem = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, wake_sem_addr);
            noc_async_write_multicast_loopback_src(inv_out_l1, mcast_inv, 16u, 8u);
            noc_async_writes_flushed();
            noc_semaphore_set_multicast_loopback_src(flag_one_l1, mcast_sem, 8u);
            noc_async_write_barrier();
            cb_pop_front(18, 1);
        }

        volatile tt_l1_ptr uint32_t* wsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wake_sem_addr);
        noc_semaphore_wait(wsem, 1u);
        noc_semaphore_set(wsem, 0u);
        cb_push_back(5, 1);
    };

    run_allreduce_inv(0u, 0u, 1u, false);

    if (!do_add_res || emit_h) {
        cb_wait_front(20, n_sub);
        const uint32_t h_l1 = get_read_ptr(20);
        write_rows_to_tiles(h_l1, h_acc, t0, tpc);
        if (emit_h_alt) {
            write_rows_to_tiles(h_l1, halt_acc, t0, tpc);
        }
        noc_async_writes_flushed();
        cb_pop_front(20, n_sub);
    }

    if (do_norm2) {
        run_allreduce_inv(128u, 2u, 3u, true);
        cb_wait_front(21, n_sub);
        write_rows_to_tiles(get_read_ptr(21), xn_acc, t0, tpc);
        noc_async_writes_flushed();
        cb_pop_front(21, n_sub);
    }

    noc_async_write_barrier();
}
