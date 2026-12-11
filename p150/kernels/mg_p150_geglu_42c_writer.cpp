// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma 42c/40c Local L1 GeGLU-Tanh Writer (BRISC)
// Copies n_tiles 16x32 BF16 tiles (1024 B each) into top halves of 32x32 tiles in act_ffn_l1_.

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t act_addr = get_arg_val<uint32_t>(0);
    const uint32_t n_tiles  = get_arg_val<uint32_t>(1);
    cb_wait_front(16, n_tiles);
    const uint32_t src = get_read_ptr(16);
    for (uint32_t t = 0u; t < n_tiles; ++t) {
        noc_async_write(src + t * 1024u, get_noc_addr(act_addr + t * 2048u), 1024u);
    }
    noc_async_write_barrier();
    cb_pop_front(16, n_tiles);
}
