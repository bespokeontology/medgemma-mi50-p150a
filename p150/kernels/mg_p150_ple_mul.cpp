// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A MedGemma 2 E4B Core-Local PLE Gate Multiply Kernel (BRISC, 8 cores)
// Multiplies row 0 of pg_l1 [1, 1, 32, 256] (GELU-tanh fused) by row l of
// replicated ple_all_l1 [1, 1, 64, 256] -> writes row 0 of pm_out_l1 [1, 1, 32, 256].

#include "api/dataflow/dataflow_api.h"
#include <cstdint>

namespace {

union U32F32 {
    uint32_t u;
    float f;
};

FORCE_INLINE float bf16_to_f32(uint16_t b) {
    U32F32 v;
    v.u = uint32_t(b) << 16;
    return v.f;
}

FORCE_INLINE uint16_t f32_to_bf16_rne(float f) {
    U32F32 v;
    v.f = f;
    const uint32_t u = v.u;
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

}  // namespace

void kernel_main() {
    const uint32_t pg_addr      = get_arg_val<uint32_t>(0);
    const uint32_t ple_all_addr = get_arg_val<uint32_t>(1);
    const uint32_t pm_out_addr  = get_arg_val<uint32_t>(2);
    const uint32_t core_c       = get_arg_val<uint32_t>(3);  // 0..7
    const uint32_t layer_idx    = get_arg_val<uint32_t>(4);  // 0..41

    constexpr auto pg_args  = TensorAccessorArgs<0>();
    constexpr auto ple_args = TensorAccessorArgs<pg_args.next_compile_time_args_offset(), pg_args.next_common_runtime_args_offset()>();
    constexpr auto pm_args  = TensorAccessorArgs<ple_args.next_compile_time_args_offset(), ple_args.next_common_runtime_args_offset()>();

    const auto pg_acc  = TensorAccessor(pg_args,  pg_addr,      2048u); // 32x32 BF16
    const auto ple_acc = TensorAccessor(ple_args, ple_all_addr, 2048u);
    const auto pm_acc  = TensorAccessor(pm_args,  pm_out_addr,  2048u); // 32x32 BF16

    cb_reserve_back(0, 1);
    const uint32_t base_l1 = get_write_ptr(0);
    const uint32_t pg_l1   = base_l1;
    const uint32_t ple_l1  = base_l1 + 64u;
    const uint32_t out_l1  = base_l1 + 128u;

    const uint32_t tr_ple  = (layer_idx < 21u) ? 0u : 8u;
    const uint32_t row_ple = (layer_idx < 21u) ? layer_idx : (layer_idx - 21u);
    const uint32_t r_face  = (row_ple >= 16u) ? 1024u : 0u;
    const uint32_t rr_off  = (row_ple & 15u) * 32u;

    const uint64_t pg_noc  = pg_acc.get_noc_addr(core_c, 0u);
    const uint64_t ple_noc = ple_acc.get_noc_addr(tr_ple + core_c, 0u);
    noc_async_read(pg_noc,                           pg_l1,        32u);
    noc_async_read(pg_noc + 512u,                    pg_l1 + 32u,  32u);
    noc_async_read(ple_noc + r_face + rr_off,        ple_l1,       32u);
    noc_async_read(ple_noc + r_face + 512u + rr_off, ple_l1 + 32u, 32u);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint16_t* a = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(pg_l1);
    const volatile tt_l1_ptr uint16_t* b = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ple_l1);
    uint16_t* c       = reinterpret_cast<uint16_t*>(out_l1);
    for (uint32_t i = 0u; i < 32u; ++i) {
        c[i] = f32_to_bf16_rne(bf16_to_f32(a[i]) * bf16_to_f32(b[i]));
    }

    const uint64_t pm_noc = pm_acc.get_noc_addr(core_c, 0u);
    noc_async_write(out_l1,       pm_noc,        32u);
    noc_async_write(out_l1 + 32u, pm_noc + 512u, 32u);
    noc_async_write_barrier();
}
