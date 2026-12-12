// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma 2 26B-A4B MoE Down-Projection Writer (BRISC, 44 cores)
// Writes 2 16x32 BF16 output tiles per core directly into row 0..15 of moe_part_l1_ (mc_x_8_ar_ 32x32 tiles).

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t core_c   = get_arg_val<uint32_t>(1); // 0..43
    const uint32_t h_tiles  = get_arg_val<uint32_t>(2); // 88
    const uint32_t dst_row  = get_arg_val<uint32_t>(3); // 0 (decode) or m (prefill)

    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out_acc = TensorAccessor(out_args, out_addr, 2048u); // 32x32 BF16 tiles

    cb_wait_front(16, 2);
    const uint32_t src    = get_read_ptr(16);
    const uint32_t tm     = dst_row >> 5;
    const uint32_t rr     = dst_row & 31u;
    const uint32_t r_face = (rr >= 16u) ? 1024u : 0u;
    const uint32_t rr_off = (rr & 15u) * 32u;
    for (uint32_t t = 0u; t < 2u; ++t) {
        const uint64_t d = out_acc.get_noc_addr(tm * h_tiles + core_c * 2u + t, 0u);
        const uint32_t s = src + t * 1024u;
        noc_async_write(s,        d + r_face + rr_off,        32u);
        noc_async_write(s + 512u, d + r_face + 512u + rr_off, 32u);
    }
    noc_async_write_barrier();
    cb_pop_front(16, 2);
}
