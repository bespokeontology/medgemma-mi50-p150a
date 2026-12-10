// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma Prefill Fused GeGLU-Tanh Writer (BRISC, DRAM 32x32 tiles)

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t act_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_start  = get_arg_val<uint32_t>(1);
    const uint32_t g_count  = get_arg_val<uint32_t>(2);
    const uint32_t n_tpc    = get_arg_val<uint32_t>(3); // 8 (27B/4B-TP1) or 4 (4B-TP2)

    constexpr auto act_args = TensorAccessorArgs<0>();
    const auto act_acc = TensorAccessor(act_args, act_addr, 2048u);

    for (uint32_t i = 0u; i < g_count; ++i) {
        const uint32_t gid  = g_start + i;
        const uint32_t base = gid * n_tpc;
        cb_wait_front(16, n_tpc);
        const uint32_t src = get_read_ptr(16);
        for (uint32_t t = 0u; t < n_tpc; ++t) {
            noc_async_write_page(base + t, act_acc, src + t * 2048u);
        }
        noc_async_writes_flushed();
        cb_pop_front(16, n_tpc);
    }
    noc_async_write_barrier();
}
