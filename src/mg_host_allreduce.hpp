// SPDX-License-Identifier: Apache-2.0
// Zero-PCIe-atomic host-CPU reduction & barrier primitives for TP=1..4.
#pragma once

#include "mg_config.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace medgemma {

struct HostReduceCoordinator {
    std::atomic<int> arrived{0};
    std::atomic<int> generation{0};

    void reset() noexcept {
        arrived.store(0, std::memory_order_relaxed);
        generation.store(0, std::memory_order_relaxed);
    }

    template <typename ReduceFn>
    void barrier_and_reduce(int tp_world, ReduceFn&& fn) {
        if (tp_world <= 1) {
            fn();
            return;
        }
        const int gen = generation.load(std::memory_order_acquire);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == tp_world - 1) {
            fn();
            arrived.store(0, std::memory_order_release);
            generation.fetch_add(1, std::memory_order_acq_rel);
        } else {
            while (generation.load(std::memory_order_acquire) == gen) {
#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
                __builtin_ia32_pause();
#endif
            }
        }
    }
};

inline void reduce_ranks_bf16(const uint16_t* const* rank_ptrs,
                              int tp_world,
                              size_t elems,
                              uint16_t* out_bf16) noexcept
{
    for (size_t i = 0; i < elems; ++i) {
        float s = 0.0f;
        for (int r = 0; r < tp_world; ++r) {
            s += bf16_to_f32(rank_ptrs[r][i]);
        }
        out_bf16[i] = f32_to_bf16_rne(s);
    }
}

inline void reduce_ranks_f32(const float* const* rank_ptrs,
                             int tp_world,
                             size_t elems,
                             float* out_f32) noexcept
{
    for (size_t i = 0; i < elems; ++i) {
        float s = 0.0f;
        for (int r = 0; r < tp_world; ++r) {
            s += rank_ptrs[r][i];
        }
        out_f32[i] = s;
    }
}

} // namespace medgemma
