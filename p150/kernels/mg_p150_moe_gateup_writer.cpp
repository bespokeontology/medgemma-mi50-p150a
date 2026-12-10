// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma 2 26B-A4B MoE Gate/Up Activation Writer (BRISC, 11 cores)
// Writes weighted GeGLU-Tanh activation tiles [top_k, 16, 352] into moe_act_l1_.

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t act_addr = get_arg_val<uint32_t>(0);
    const uint32_t core_c   = get_arg_val<uint32_t>(1); // 0..10
    const uint32_t top_k    = get_arg_val<uint32_t>(2); // 8
    const uint32_t n_tiles  = get_arg_val<uint32_t>(3); // 11

    constexpr auto act_args = TensorAccessorArgs<0>();
    const auto act_acc = TensorAccessor(act_args, act_addr, 1024u); // 16x32 BF16

    for (uint32_t k = 0u; k < top_k; ++k) {
        cb_wait_front(16, 1);
        const uint32_t src = get_read_ptr(16);
        noc_async_write_page(k * n_tiles + core_c, act_acc, src);
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }
}
