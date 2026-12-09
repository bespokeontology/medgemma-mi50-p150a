// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma Prefill Fused GeGLU-Tanh Reader (NCRISC, DRAM 32x32 tiles)
// Streams interleaved [n_tpc gate, n_tpc up] groups from gu [1, 1, M_pad, 2*I_tp] to TRISC.

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t gu_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_start = get_arg_val<uint32_t>(1);
    const uint32_t g_count = get_arg_val<uint32_t>(2);
    const uint32_t n_tpc   = get_arg_val<uint32_t>(3); // 8 (27B/4B-TP1) or 4 (4B-TP2)

    constexpr auto gu_args = TensorAccessorArgs<0>();
    const auto gu_acc = TensorAccessor(gu_args, gu_addr, 2048u);
    const uint32_t grp_tiles = n_tpc * 2u;

    for (uint32_t i = 0u; i < g_count; ++i) {
        const uint32_t gid  = g_start + i;
        const uint32_t base = gid * grp_tiles;
        cb_reserve_back(0, grp_tiles);
        const uint32_t dst = get_write_ptr(0);
        for (uint32_t t = 0u; t < grp_tiles; ++t) {
            noc_async_read_page(base + t, gu_acc, dst + t * 2048u);
        }
        noc_async_read_barrier();
        cb_push_back(0, grp_tiles);
    }
}
