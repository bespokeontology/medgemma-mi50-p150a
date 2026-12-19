// SPDX-License-Identifier: Apache-2.0
// Pure-CPU unit/regression test verifying 3-rank host-CPU pinned-DMA reduction math (BF16 & F32)
// and HostReduceCoordinator barrier safety across repeated multi-threaded steps.

#include "mg_host_allreduce.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>

namespace {

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

float rand_signed_float(uint64_t& rng, float scale) {
    uint32_t u = static_cast<uint32_t>(splitmix64(rng) & 0xFFFFFFu);
    float t = static_cast<float>(u) / static_cast<float>(0x1000000u); // [0, 1)
    return (t * 2.0f - 1.0f) * scale;
}

bool test_bf16_3rank_multithreaded() {
    constexpr int kWorld = 3;
    constexpr int kSteps = 124; // 62 layers * 2 allreduces/layer
    const std::vector<size_t> sizes = {1, 7, 257, 5376, 16384};

    medgemma::HostReduceCoordinator coord;
    coord.reset();

    size_t max_n = *std::max_element(sizes.begin(), sizes.end());
    std::vector<std::vector<uint16_t>> host_buf(kWorld, std::vector<uint16_t>(max_n, 0));
    std::vector<uint16_t> reduced_buf(max_n, 0);
    std::vector<std::vector<uint16_t>> rank_out(kWorld, std::vector<uint16_t>(max_n, 0));

    std::vector<uint16_t> ref_bf16(max_n, 0);
    std::vector<double> ref_fp64(max_n, 0.0);

    // Precompute deterministic per-step inputs and references
    struct StepData {
        size_t n = 0;
        std::vector<uint16_t> r[kWorld];
        std::vector<uint16_t> expected_bf16;
        std::vector<double> expected_fp64;
    };
    std::vector<StepData> steps(kSteps);
    uint64_t rng = 0x55504443413135ULL;

    for (int s = 0; s < kSteps; ++s) {
        size_t n = sizes[static_cast<size_t>(s) % sizes.size()];
        steps[s].n = n;
        for (int rk = 0; rk < kWorld; ++rk) {
            steps[s].r[rk].resize(n);
            for (size_t i = 0; i < n; ++i) {
                float v = rand_signed_float(rng, 4.0f);
                steps[s].r[rk][i] = medgemma::f32_to_bf16_rne(v);
            }
        }
        // Inject cancellation / boundary edge cases into step 0
        if (s == 0 && n >= 1) {
            // Will test on next step with >= 5 elems
        }
        if (n >= 7) {
            steps[s].r[0][0] = medgemma::f32_to_bf16_rne(1024.0f);
            steps[s].r[1][0] = medgemma::f32_to_bf16_rne(-1024.0f);
            steps[s].r[2][0] = medgemma::f32_to_bf16_rne(0.125f);

            steps[s].r[0][1] = 0x0000u; // +0
            steps[s].r[1][1] = 0x8000u; // -0
            steps[s].r[2][1] = 0x0000u;

            steps[s].r[0][2] = medgemma::f32_to_bf16_rne(1.0f);
            steps[s].r[1][2] = medgemma::f32_to_bf16_rne(1e-3f);
            steps[s].r[2][2] = medgemma::f32_to_bf16_rne(-1e-3f);
        }

        steps[s].expected_bf16.resize(n);
        steps[s].expected_fp64.resize(n);
        for (size_t i = 0; i < n; ++i) {
            float f0 = medgemma::bf16_to_f32(steps[s].r[0][i]);
            float f1 = medgemma::bf16_to_f32(steps[s].r[1][i]);
            float f2 = medgemma::bf16_to_f32(steps[s].r[2][i]);
            float sum_f32 = (0.0f + f0) + f1 + f2;
            steps[s].expected_bf16[i] = medgemma::f32_to_bf16_rne(sum_f32);
            steps[s].expected_fp64[i] = static_cast<double>(f0) + static_cast<double>(f1) + static_cast<double>(f2);
        }
    }

    bool ok = true;
    double max_abs_err_vs_fp64 = 0.0;
    double max_rel_err_vs_fp64 = 0.0;

    for (int s = 0; s < kSteps; ++s) {
        const size_t n = steps[s].n;
        // Launch 3 worker threads only once? Even better: spawn once across all kSteps
        // so consecutive barrier reuse without external sync is directly stressed!
        (void)n;
    }

    std::atomic<int> mismatches{0};
    std::vector<std::thread> workers;
    workers.reserve(kWorld);
    for (int rk = 0; rk < kWorld; ++rk) {
        workers.emplace_back([&, rk]() {
            const uint16_t* rank_ptrs[kWorld] = {host_buf[0].data(), host_buf[1].data(), host_buf[2].data()};
            for (int s = 0; s < kSteps; ++s) {
                const size_t n = steps[s].n;
                // Deliberate asymmetric jitter per rank/step to test barrier ordering
                if (((s + rk) % 11) == 0) {
                    std::this_thread::yield();
                }
                // Simulate D2H copy into non-coherent pinned host buffer
                std::copy_n(steps[s].r[rk].data(), n, host_buf[rk].data());

                coord.barrier_and_reduce(kWorld, [&]() {
                    medgemma::reduce_ranks_bf16(rank_ptrs, kWorld, n, reduced_buf.data());
                });

                // Simulate H2D copy back to device buffer
                std::copy_n(reduced_buf.data(), n, rank_out[rk].data());

                for (size_t i = 0; i < n; ++i) {
                    if (rank_out[rk][i] != steps[s].expected_bf16[i]) {
                        mismatches.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    for (auto& th : workers) th.join();

    if (mismatches.load() != 0) {
        std::cerr << "[FAIL] test_bf16_3rank_multithreaded mismatches=" << mismatches.load() << "\n";
        ok = false;
    }

    // Check FP64 error on the last step / all steps via single-thread verify
    for (int s = 0; s < kSteps; ++s) {
        const size_t n = steps[s].n;
        for (size_t i = 0; i < n; ++i) {
            double got = static_cast<double>(medgemma::bf16_to_f32(steps[s].expected_bf16[i]));
            double ref = steps[s].expected_fp64[i];
            double err = std::abs(got - ref);
            max_abs_err_vs_fp64 = std::max(max_abs_err_vs_fp64, err);
            double denom = std::max(1.0, std::abs(ref));
            max_rel_err_vs_fp64 = std::max(max_rel_err_vs_fp64, err / denom);
        }
    }
    if (max_rel_err_vs_fp64 > 0.01) {
        std::cerr << "[FAIL] test_bf16_3rank_multithreaded max_rel_err=" << max_rel_err_vs_fp64 << "\n";
        ok = false;
    }

    if (ok) {
        std::cout << "[PASS] test_bf16_3rank_multithreaded steps=" << kSteps
                  << " max_abs_err=" << max_abs_err_vs_fp64
                  << " max_rel_err=" << max_rel_err_vs_fp64 << "\n";
    }
    return ok;
}

bool test_f32_3rank_multithreaded() {
    constexpr int kWorld = 3;
    constexpr int kSteps = 64;
    const std::vector<size_t> sizes = {1, 13, 512, 5376, 16384};

    medgemma::HostReduceCoordinator coord;
    coord.reset();

    size_t max_n = *std::max_element(sizes.begin(), sizes.end());
    std::vector<std::vector<float>> host_buf(kWorld, std::vector<float>(max_n, 0.0f));
    std::vector<float> reduced_buf(max_n, 0.0f);
    std::vector<std::vector<float>> rank_out(kWorld, std::vector<float>(max_n, 0.0f));

    struct StepData {
        size_t n = 0;
        std::vector<float> r[kWorld];
        std::vector<float> expected_f32;
        std::vector<double> expected_fp64;
    };
    std::vector<StepData> steps(kSteps);
    uint64_t rng = 0x4633325F524546ULL;

    for (int s = 0; s < kSteps; ++s) {
        size_t n = sizes[static_cast<size_t>(s) % sizes.size()];
        steps[s].n = n;
        for (int rk = 0; rk < kWorld; ++rk) {
            steps[s].r[rk].resize(n);
            for (size_t i = 0; i < n; ++i) {
                steps[s].r[rk][i] = rand_signed_float(rng, 100.0f);
            }
        }
        if (n >= 13) {
            steps[s].r[0][0] = 65536.0f;
            steps[s].r[1][0] = -65536.0f;
            steps[s].r[2][0] = 0.03125f;
            steps[s].r[0][1] = 1e-20f;
            steps[s].r[1][1] = 2e-20f;
            steps[s].r[2][1] = -1e-20f;
        }
        steps[s].expected_f32.resize(n);
        steps[s].expected_fp64.resize(n);
        for (size_t i = 0; i < n; ++i) {
            float f0 = steps[s].r[0][i];
            float f1 = steps[s].r[1][i];
            float f2 = steps[s].r[2][i];
            steps[s].expected_f32[i] = ((0.0f + f0) + f1) + f2;
            steps[s].expected_fp64[i] = static_cast<double>(f0) + static_cast<double>(f1) + static_cast<double>(f2);
        }
    }

    std::atomic<int> mismatches{0};
    std::vector<std::thread> workers;
    workers.reserve(kWorld);
    for (int rk = 0; rk < kWorld; ++rk) {
        workers.emplace_back([&, rk]() {
            const float* rank_ptrs[kWorld] = {host_buf[0].data(), host_buf[1].data(), host_buf[2].data()};
            for (int s = 0; s < kSteps; ++s) {
                const size_t n = steps[s].n;
                if (((s * 3 + rk) % 7) == 0) {
                    std::this_thread::yield();
                }
                std::copy_n(steps[s].r[rk].data(), n, host_buf[rk].data());

                coord.barrier_and_reduce(kWorld, [&]() {
                    medgemma::reduce_ranks_f32(rank_ptrs, kWorld, n, reduced_buf.data());
                });

                std::copy_n(reduced_buf.data(), n, rank_out[rk].data());

                for (size_t i = 0; i < n; ++i) {
                    if (rank_out[rk][i] != steps[s].expected_f32[i]) {
                        mismatches.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    for (auto& th : workers) th.join();

    bool ok = (mismatches.load() == 0);
    double max_abs_err_vs_fp64 = 0.0;
    for (int s = 0; s < kSteps; ++s) {
        for (size_t i = 0; i < steps[s].n; ++i) {
            double err = std::abs(static_cast<double>(steps[s].expected_f32[i]) - steps[s].expected_fp64[i]);
            max_abs_err_vs_fp64 = std::max(max_abs_err_vs_fp64, err);
        }
    }
    if (!ok || max_abs_err_vs_fp64 > 1e-4) {
        std::cerr << "[FAIL] test_f32_3rank_multithreaded mismatches=" << mismatches.load()
                  << " max_abs_err=" << max_abs_err_vs_fp64 << "\n";
        return false;
    }

    std::cout << "[PASS] test_f32_3rank_multithreaded steps=" << kSteps
              << " max_abs_err=" << max_abs_err_vs_fp64 << "\n";
    return true;
}

bool test_single_rank_and_zero_elems() {
    medgemma::HostReduceCoordinator coord;
    coord.reset();

    std::vector<uint16_t> b_in = {medgemma::f32_to_bf16_rne(1.5f), medgemma::f32_to_bf16_rne(-2.25f)};
    std::vector<uint16_t> b_out(2, 0);
    const uint16_t* b_ptrs[1] = {b_in.data()};
    coord.barrier_and_reduce(1, [&]() {
        medgemma::reduce_ranks_bf16(b_ptrs, 1, b_in.size(), b_out.data());
    });
    if (b_out[0] != b_in[0] || b_out[1] != b_in[1]) {
        std::cerr << "[FAIL] test_single_rank_and_zero_elems bf16 mismatch\n";
        return false;
    }

    std::vector<float> f_in = {3.25f, -0.5f};
    std::vector<float> f_out(2, 0.0f);
    const float* f_ptrs[1] = {f_in.data()};
    coord.barrier_and_reduce(1, [&]() {
        medgemma::reduce_ranks_f32(f_ptrs, 1, 0, f_out.data()); // zero-elem no-op
    });
    if (f_out[0] != 0.0f || f_out[1] != 0.0f) {
        std::cerr << "[FAIL] test_single_rank_and_zero_elems zero-elem wrote output\n";
        return false;
    }
    coord.barrier_and_reduce(1, [&]() {
        medgemma::reduce_ranks_f32(f_ptrs, 1, f_in.size(), f_out.data());
    });
    if (f_out[0] != 3.25f || f_out[1] != -0.5f) {
        std::cerr << "[FAIL] test_single_rank_and_zero_elems f32 mismatch\n";
        return false;
    }

    std::cout << "[PASS] test_single_rank_and_zero_elems\n";
    return true;
}

} // namespace

int main() {
    int passed = 0;
    constexpr int kTotal = 3;
    if (test_bf16_3rank_multithreaded()) ++passed;
    if (test_f32_3rank_multithreaded()) ++passed;
    if (test_single_rank_and_zero_elems()) ++passed;
    std::cout << "[mg_host_allreduce_test] " << passed << "/" << kTotal << " PASS\n";
    return (passed == kTotal) ? 0 : 1;
}
