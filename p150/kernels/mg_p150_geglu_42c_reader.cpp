// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma 42c/40c Local L1 GeGLU-Tanh Reader (NCRISC)
// Signals that 2 * n_tiles (n_tiles gate + n_tiles up) 16x32 BF16 tiles in sharded cb_0 are ready.

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t n_tiles = get_arg_val<uint32_t>(0); // 8 (27B/4B-TP1) or 4 (4B-TP2)
    cb_reserve_back(0, n_tiles * 2u);
    cb_push_back(0, n_tiles * 2u);
}
