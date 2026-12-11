// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 FP64 Cholesky LDLQ + 7-Stage Fast WHT128 + 16-Level Monotonic HLUT4 Planar SoA Packer
// for google/medgemma-2-26b-a4b-it (3840 routed experts, clean K%128!=0 704->768 zero-padding)
// & google/medgemma-2-e4b-it (42L text linears, 0% padding). Zero Python.
#pragma once

#include "mg_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace medgemma {
namespace hlut4 {

inline constexpr uint64_t kWhtBlock = 128ULL;

// Planar SoA Block Layout (64-byte cacheline / NOC / Wave64 aligned, zero struct padding):
//   Stream A (q_idx64):   64 B per 128-weight block (16 x uint32_t, 8 x 4-bit monotonic 0..15 indices per uint32_t)
//   Stream B (scale_f16):  2 B per 128-weight block (IEEE FP16 1x128 row-block RMS scale)
//   Stream C (cb_meta64): 64 B per matrix (16 x FP16 monotonic Lloyd-Max centroids + 128-bit sign seed + stats)
struct alignas(64) PackedBlockIndices64 {
    uint32_t nibbles[16];
};
static_assert(sizeof(PackedBlockIndices64) == 64, "PackedBlockIndices64 must be exact 64 bytes");

struct alignas(64) MatrixHlut4Header64 {
    uint16_t centroids_fp16[16];  // 32 B: 16 monotonic symmetric Gaussian Lloyd-Max levels (idx 0..15)
    uint64_t sign_seed_lo;        //  8 B: Rademacher sign mask [0..63]
    uint64_t sign_seed_hi;        //  8 B: Rademacher sign mask [64..127]
    float    inv_sqrt_128;        //  4 B: 1.0f / sqrt(128.0f)
    float    calibration_sqnr_db; //  4 B: recorded FP64 LDLQ SQNR receipt
    uint32_t rows;                //  4 B: output features N
    uint32_t cols;                //  4 B: padded input features K (exact multiple of 128)
};
static_assert(sizeof(MatrixHlut4Header64) == 64, "MatrixHlut4Header64 must be exact 64 bytes");

// Exact MedGemma 2 26B-A4B MoE & E4B WHT128-HLUT4 Byte Geometry (clean K%128!=0 zero-padding 704->768)
struct MedGemma2_26bHlut4Geometry {
    static constexpr uint64_t kLayers          = 30ULL;
    static constexpr uint64_t kExperts         = 128ULL;
    static constexpr uint64_t kHidden          = 2816ULL;
    static constexpr uint64_t kMoeInter        = 704ULL;
    static constexpr uint64_t kMoeInterPad     = ((kMoeInter + kWhtBlock - 1ULL) / kWhtBlock) * kWhtBlock; // 768
    static constexpr uint64_t kGateUpRows      = 2ULL * kMoeInter; // 1408
    static constexpr uint64_t kVocab           = 262144ULL;
    static constexpr uint64_t kExpertMatrices  = kLayers * kExperts * 2ULL; // 7,680 expert matrices

    static constexpr uint64_t kBlocksPerExpert =
        (kGateUpRows * kHidden) / kWhtBlock + (kHidden * kMoeInterPad) / kWhtBlock; // 30,976 + 16,896 = 47,872
    static constexpr uint64_t kTotalExpertBlocks = kLayers * kExperts * kBlocksPerExpert; // 183,828,480
    static constexpr uint64_t kHlut4ExpertBytes  =
        kTotalExpertBlocks * (sizeof(PackedBlockIndices64) + sizeof(uint16_t)) +
        kExpertMatrices * sizeof(MatrixHlut4Header64); // 12,133,171,200 B (~11.30 GiB)
    static constexpr uint64_t kBf16TiedEmbBytes  = kVocab * kHidden * 2ULL; // 1,476,395,008 B (1.375 GiB)
    static constexpr uint64_t kBf16NonExpertBytes = 2520ULL * 1024ULL * 1024ULL; // ~2.46 GiB (attn + shared_mlp + routers + vision + norms)
    static constexpr uint64_t kTotalCheckpoint   = kHlut4ExpertBytes + kBf16TiedEmbBytes + kBf16NonExpertBytes; // ~15.13 GiB (4 shards <= 4.25 GiB)
};
static_assert(MedGemma2_26bHlut4Geometry::kHidden % 128ULL == 0 &&
              MedGemma2_26bHlut4Geometry::kMoeInterPad % 128ULL == 0,
              "26B-A4B expert hidden & zero-padded down_proj K must align to 128");
static_assert(MedGemma2_26bHlut4Geometry::kHlut4ExpertBytes == 12133171200ULL,
              "Exact 26B-A4B routed expert HLUT4 byte size");

struct MedGemma2_E4bHlut4Geometry {
    static constexpr uint64_t kLayers          = 42ULL;
    static constexpr uint64_t kUnsharedKvLayers = 24ULL;
    static constexpr uint64_t kHidden          = 2560ULL;
    static constexpr uint64_t kInter           = 10240ULL;
    static constexpr uint64_t kQDim            = 8ULL * 256ULL; // 2,048 (sliding) / 4,096 (global)
    static constexpr uint64_t kKvDim           = 2ULL * 256ULL; //   512 (sliding) / 1,024 (global)
    static constexpr uint64_t kVocab           = 262144ULL;
    static constexpr uint64_t kTotalMatrices   = 210ULL + 24ULL * 2ULL; // 258 text matrices across 42L (k/v omitted on 18 shared KV layers or if unquantized)
};
static_assert(MedGemma2_E4bHlut4Geometry::kHidden % 128ULL == 0 &&
              MedGemma2_E4bHlut4Geometry::kInter  % 128ULL == 0,
              "Zero WHT128 padding needed for E4B text linears");

// ---- Analytic FP64 16-Level Monotonic Gaussian Lloyd-Max Solver ----
struct LloydMax16Solution {
    std::array<double, 8>  pos_levels{};       // 0..7 positive magnitudes
    std::array<double, 7>  pos_thresholds{};   // 0..6 positive decision boundaries
    std::array<double, 16> monotonic_levels{}; // idx 0..15 strictly increasing (-2.7326..+2.7326)
    std::array<uint16_t, 16> centroids_fp16{}; // exact IEEE FP16 values stored in MatrixHlut4Header64
    double mse = 0.0;
};

inline const LloydMax16Solution& hlut4_lloyd_max() {
    static const LloydMax16Solution sol = []() {
        auto gpdf = [](double x) noexcept -> double {
            static const double kInvSqrt2Pi = 1.0 / std::sqrt(2.0 * std::acos(-1.0));
            return kInvSqrt2Pi * std::exp(-0.5 * x * x);
        };
        auto gcdf = [](double x) noexcept -> double { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
        auto pos_q = [&](double p) noexcept -> double {
            const double target = 0.5 * (1.0 + p);
            double lo = 0.0, hi = 1.0;
            while (gcdf(hi) < target) hi *= 2.0;
            for (int it = 0; it < 256; ++it) {
                const double mid = 0.5 * (lo + hi);
                if (gcdf(mid) < target) lo = mid; else hi = mid;
                if (hi - lo <= 1e-15) break;
            }
            return 0.5 * (lo + hi);
        };
        LloydMax16Solution s;
        for (int i = 0; i < 8; ++i) s.pos_levels[size_t(i)] = pos_q((double(i) + 0.5) / 8.0);
        for (int it = 0; it < 4000; ++it) {
            for (int i = 0; i < 7; ++i) {
                s.pos_thresholds[size_t(i)] = 0.5 * (s.pos_levels[size_t(i)] + s.pos_levels[size_t(i + 1)]);
            }
            double max_delta = 0.0;
            for (int i = 0; i < 8; ++i) {
                const double a = (i == 0) ? 0.0 : s.pos_thresholds[size_t(i - 1)];
                const bool inf_b = (i == 7);
                const double b = inf_b ? 1e308 : s.pos_thresholds[size_t(i)];
                const double pb = inf_b ? 1.0 : gcdf(b);
                const double fb = inf_b ? 0.0 : gpdf(b);
                const double pa = gcdf(a);
                const double fa = gpdf(a);
                const double mass = 2.0 * (pb - pa);
                const double first = 2.0 * (fa - fb);
                const double c = (mass > 1e-30) ? (first / mass) : s.pos_levels[size_t(i)];
                max_delta = std::max(max_delta, std::abs(c - s.pos_levels[size_t(i)]));
                s.pos_levels[size_t(i)] = c;
            }
            if (max_delta <= 1e-13) break;
        }
        for (int i = 0; i < 7; ++i) {
            s.pos_thresholds[size_t(i)] = 0.5 * (s.pos_levels[size_t(i)] + s.pos_levels[size_t(i + 1)]);
        }
        double sq = 0.0;
        for (int i = 0; i < 8; ++i) {
            const double a = (i == 0) ? 0.0 : s.pos_thresholds[size_t(i - 1)];
            const bool inf_b = (i == 7);
            const double b = inf_b ? 1e308 : s.pos_thresholds[size_t(i)];
            const double mass = 2.0 * ((inf_b ? 1.0 : gcdf(b)) - gcdf(a));
            sq += mass * s.pos_levels[size_t(i)] * s.pos_levels[size_t(i)];
        }
        s.mse = 1.0 - sq;
        for (int i = 0; i < 8; ++i) {
            s.monotonic_levels[size_t(7 - i)] = -s.pos_levels[size_t(i)];
            s.monotonic_levels[size_t(8 + i)] =  s.pos_levels[size_t(i)];
        }
        for (int i = 0; i < 16; ++i) {
            s.centroids_fp16[size_t(i)] = f32_to_fp16_rne(static_cast<float>(s.monotonic_levels[size_t(i)]));
        }
        return s;
    }();
    return sol;
}

inline uint8_t hlut4_quant_monotonic_16(double z, const LloydMax16Solution& sol) noexcept {
    const double az = std::abs(z);
    uint32_t mag = 0u;
    if (az >= sol.pos_thresholds[3]) {
        if (az >= sol.pos_thresholds[5]) mag = (az >= sol.pos_thresholds[6]) ? 7u : 6u;
        else mag = (az >= sol.pos_thresholds[4]) ? 5u : 4u;
    } else {
        if (az >= sol.pos_thresholds[1]) mag = (az >= sol.pos_thresholds[2]) ? 3u : 2u;
        else mag = (az >= sol.pos_thresholds[0]) ? 1u : 0u;
    }
    return std::signbit(z) ? static_cast<uint8_t>(7u - mag) : static_cast<uint8_t>(8u + mag);
}

// ---- Deterministic 128-bit Rademacher Sign Seeds & FP64 Fast WHT128 ----
inline std::pair<uint64_t, uint64_t> make_matrix_rademacher_seed(uint64_t matrix_tag) noexcept {
    auto splitmix64 = [](uint64_t& st) noexcept -> uint64_t {
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    uint64_t st = 0x4D47574854313238ULL ^ (matrix_tag * 0x9E3779B97F4A7C15ULL);
    const uint64_t lo = splitmix64(st);
    const uint64_t hi = splitmix64(st);
    return {lo, hi};
}

inline void fwht128_fp64(double* x, uint64_t sign_lo, uint64_t sign_hi, bool apply_signs_before) noexcept {
    constexpr double kNorm = 0.08838834764831845; // 1.0 / sqrt(128.0)
    if (apply_signs_before) {
        for (uint32_t i = 0; i < 64u; ++i) {
            if ((sign_lo >> i) & 1ULL) x[i] = -x[i];
            if ((sign_hi >> i) & 1ULL) x[i + 64u] = -x[i + 64u];
        }
    }
    for (uint32_t len = 1u; len < 128u; len <<= 1u) {
        for (uint32_t i = 0u; i < 128u; i += (len << 1u)) {
            for (uint32_t j = 0u; j < len; ++j) {
                const double u = x[i + j];
                const double v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (uint32_t i = 0u; i < 128u; ++i) x[i] *= kNorm;
    if (!apply_signs_before) {
        for (uint32_t i = 0u; i < 64u; ++i) {
            if ((sign_lo >> i) & 1ULL) x[i] = -x[i];
            if ((sign_hi >> i) & 1ULL) x[i + 64u] = -x[i + 64u];
        }
    }
}

// ---- TARQ RAREBAL-Weighted FP64 Hessian Builder (from ernie55_hlut4_pack.hpp) ----
struct RarebalStats {
    int    m_cal = 0, m_common = 0, m_rare = 0;
    double tr_common = 0.0, tr_rare = 0.0, lambda_tarq = 1.0, cond_est = 1.0;
};

inline std::vector<double> build_rarebal_fp64_hessian(
    const float* x_rot, int M_cal, int K, bool enable_rarebal = true, RarebalStats* out_stats = nullptr)
{
    if (out_stats) *out_stats = RarebalStats{};
    std::vector<uint8_t> rare(size_t(M_cal), 0u);
    if (enable_rarebal && M_cal >= 8) {
        std::vector<double> mean_dir(size_t(K), 0.0);
        std::vector<float> inv_n(size_t(M_cal), 0.0f);
        for (int m = 0; m < M_cal; ++m) {
            const float* xm = x_rot + size_t(m) * size_t(K);
            double n2 = 0.0;
            for (int k = 0; k < K; ++k) n2 += double(xm[k]) * double(xm[k]);
            const double inv = (n2 > 1e-30) ? (1.0 / std::sqrt(n2)) : 0.0;
            inv_n[size_t(m)] = float(inv);
            for (int k = 0; k < K; ++k) mean_dir[size_t(k)] += double(xm[k]) * inv;
        }
        double mn2 = 0.0;
        for (int k = 0; k < K; ++k) mn2 += mean_dir[size_t(k)] * mean_dir[size_t(k)];
        const double inv_mn = (mn2 > 1e-30) ? (1.0 / std::sqrt(mn2)) : 0.0;
        for (int k = 0; k < K; ++k) mean_dir[size_t(k)] *= inv_mn;
        std::vector<std::pair<float, int>> align(static_cast<size_t>(M_cal));
        for (int m = 0; m < M_cal; ++m) {
            const float* xm = x_rot + size_t(m) * size_t(K);
            double dot = 0.0;
            for (int k = 0; k < K; ++k) dot += double(xm[k]) * mean_dir[size_t(k)];
            align[size_t(m)] = {float(std::fabs(dot) * double(inv_n[size_t(m)])), m};
        }
        const int rt = std::max(1, M_cal / 8);
        std::nth_element(align.begin(), align.begin() + rt, align.end());
        for (int i = 0; i < rt; ++i) rare[size_t(align[size_t(i)].second)] = 1u;
    }

    double tr_c = 0.0, tr_r = 0.0;
    int mc = 0, mr = 0;
    for (int m = 0; m < M_cal; ++m) {
        const float* xm = x_rot + size_t(m) * size_t(K);
        double sq = 0.0;
        for (int k = 0; k < K; ++k) sq += double(xm[k]) * double(xm[k]);
        if (enable_rarebal && rare[size_t(m)]) { tr_r += sq; ++mr; } else { tr_c += sq; ++mc; }
    }
    const double lam = (enable_rarebal && mc > 0 && mr > 0 && tr_c > 0.0 && tr_r > 0.0)
                     ? std::min(16.0, tr_c / std::max(1e-12, tr_r)) : 1.0;

    const double wc = 1.0 / double(std::max(1, M_cal));
    const double wr = lam * wc;
    std::vector<double> H(size_t(K) * size_t(K), 0.0);

    #pragma omp parallel for schedule(dynamic, 4) if(K > 128)
    for (int i = 0; i < K; ++i) {
        double* hrow = H.data() + size_t(i) * size_t(K);
        for (int m = 0; m < M_cal; ++m) {
            const float* xm = x_rot + size_t(m) * size_t(K);
            const double wi = (rare[size_t(m)] ? wr : wc) * double(xm[i]);
            for (int j = i; j < K; ++j) hrow[j] += wi * double(xm[j]);
        }
    }
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < i; ++j) {
            H[size_t(i) * size_t(K) + size_t(j)] = H[size_t(j) * size_t(K) + size_t(i)];
        }
    }

    if (out_stats) {
        out_stats->m_cal = M_cal; out_stats->m_common = mc; out_stats->m_rare = mr;
        out_stats->tr_common = tr_c; out_stats->tr_rare = tr_r; out_stats->lambda_tarq = lam;
    }
    return H;
}

// ---- FP64 Cholesky LDL^T Feedback for 128-Column Block (reverse-order LDLQ) ----
// Factors H_rot = L D L^T (L unit lower-triangular) with adaptive damping retry, and stores
// u_feedback[i * 128 + k] = L[k, i] (i < k) so k = 127..0 back-substitution minimizes
// (w - q)^T H (w - q) = || D^(1/2) L^T (w - q) ||_2^2 via work[i] += L[k, i] * (w_rot[k] - q_val).
inline bool cholesky_ldlt_feedback_128(const double* h_hess, double* u_feedback, double damp_rel = 0.01) noexcept {
    double diag_mean = 0.0;
    for (uint32_t i = 0u; i < 128u; ++i) diag_mean += h_hess[i * 128u + i];
    diag_mean = (diag_mean > 0.0) ? (diag_mean / 128.0) : 1.0;

    std::array<double, 128 * 128> a{};
    std::array<double, 128 * 128> l_mat{};
    std::array<double, 128> d_vec{};
    double damp = damp_rel * diag_mean;

    bool ok = false;
    for (int attempt = 0; attempt < 8 && !ok; ++attempt) {
        ok = true;
        for (size_t i = 0; i < a.size(); ++i) a[i] = h_hess[i];
        for (uint32_t i = 0u; i < 128u; ++i) a[i * 128u + i] += damp;
        std::fill(l_mat.begin(), l_mat.end(), 0.0);
        std::fill(d_vec.begin(), d_vec.end(), 0.0);

        for (int j = 0; j < 128; ++j) {
            double sum_d = a[size_t(j) * 128u + size_t(j)];
            for (int m = 0; m < j; ++m) {
                const double ljm = l_mat[size_t(j) * 128u + size_t(m)];
                sum_d -= ljm * ljm * d_vec[size_t(m)];
            }
            if (!(sum_d > 1e-18)) {
                ok = false;
                damp = (damp > 0.0) ? (damp * 4.0) : 1e-6;
                break;
            }
            d_vec[size_t(j)] = sum_d;
            l_mat[size_t(j) * 128u + size_t(j)] = 1.0;
            const double inv_d = 1.0 / sum_d;
            for (int i = j + 1; i < 128; ++i) {
                double s = a[size_t(i) * 128u + size_t(j)];
                for (int m = 0; m < j; ++m) {
                    s -= l_mat[size_t(i) * 128u + size_t(m)] *
                         l_mat[size_t(j) * 128u + size_t(m)] *
                         d_vec[size_t(m)];
                }
                l_mat[size_t(i) * 128u + size_t(j)] = s * inv_d;
            }
        }
    }
    if (!ok) {
        std::fill(u_feedback, u_feedback + 128u * 128u, 0.0);
        for (uint32_t i = 0u; i < 128u; ++i) u_feedback[i * 128u + i] = 1.0;
        return false;
    }

    std::fill(u_feedback, u_feedback + 128u * 128u, 0.0);
    for (int i = 0; i < 128; ++i) {
        u_feedback[size_t(i) * 128u + size_t(i)] = 1.0;
        for (int k = i + 1; k < 128; ++k) {
            u_feedback[size_t(i) * 128u + size_t(k)] = l_mat[size_t(k) * 128u + size_t(i)];
        }
    }
    return true;
}

// Quantize one [128] weight slice in FP64 WHT128-HLUT4 LDLQ -> PackedBlockIndices64 + scale_f16
inline void quantize_block128_ldlq_hlut4(
    const double* w_in,             // [128] raw row slice
    const double* u_feedback,       // [128, 128] LDLQ feedback (nullable -> H=I RTN)
    uint64_t sign_lo,
    uint64_t sign_hi,
    PackedBlockIndices64* out_idx,
    uint16_t* out_scale_fp16,
    double* w_dequant_out = nullptr // optional [128] reconstructed weight slice
) noexcept {
    const auto& sol = hlut4_lloyd_max();
    double w_rot[128];
    std::memcpy(w_rot, w_in, sizeof(w_rot));
    fwht128_fp64(w_rot, sign_lo, sign_hi, true);

    double sq_sum = 0.0;
    for (uint32_t i = 0u; i < 128u; ++i) sq_sum += w_rot[i] * w_rot[i];
    const float rms_f32 = static_cast<float>(std::sqrt(sq_sum / 128.0 + 1e-30));
    uint16_t scale_h = f32_to_fp16_rne(rms_f32);
    double scale = static_cast<double>(fp16_to_f32(scale_h));
    double inv_s = (scale > 1e-20) ? (1.0 / scale) : 0.0;

    std::array<uint8_t, 128> q_nib{};
    std::array<double, 128> w_q_rot{};
    if (u_feedback == nullptr) {
        for (int it = 0; it < 3; ++it) {
            double num = 0.0;
            double den = 0.0;
            for (int k = 0; k < 128; ++k) {
                const uint8_t idx = hlut4_quant_monotonic_16(w_rot[size_t(k)] * inv_s, sol);
                q_nib[size_t(k)] = idx;
                const double c = static_cast<double>(fp16_to_f32(sol.centroids_fp16[idx]));
                num += w_rot[size_t(k)] * c;
                den += c * c;
            }
            if (den > 1e-30 && num > 0.0) {
                const uint16_t next_h = f32_to_fp16_rne(static_cast<float>(num / den));
                if (next_h == scale_h) break;
                scale_h = next_h;
                scale = static_cast<double>(fp16_to_f32(scale_h));
                inv_s = (scale > 1e-20) ? (1.0 / scale) : 0.0;
            } else {
                break;
            }
        }
        for (int k = 0; k < 128; ++k) {
            const uint8_t best_idx = hlut4_quant_monotonic_16(w_rot[size_t(k)] * inv_s, sol);
            q_nib[size_t(k)] = best_idx;
            w_q_rot[size_t(k)] = static_cast<double>(fp16_to_f32(sol.centroids_fp16[best_idx])) * scale;
        }
    } else {
        std::array<double, 128> work{};
        for (uint32_t i = 0u; i < 128u; ++i) work[i] = w_rot[i];

        for (int k = 127; k >= 0; --k) {
            const double z = work[size_t(k)] * inv_s;
            const uint8_t best_idx = hlut4_quant_monotonic_16(z, sol);
            q_nib[size_t(k)] = best_idx;
            const double q_val = static_cast<double>(fp16_to_f32(sol.centroids_fp16[best_idx])) * scale;
            w_q_rot[size_t(k)] = q_val;
            if (k > 0) {
                const double err = w_rot[size_t(k)] - q_val;
                for (int i = 0; i < k; ++i) {
                    work[size_t(i)] += u_feedback[size_t(i) * 128u + size_t(k)] * err;
                }
            }
        }
    }
    *out_scale_fp16 = scale_h;

    std::memset(out_idx, 0, sizeof(*out_idx));
    for (uint32_t word = 0u; word < 16u; ++word) {
        uint32_t packed = 0u;
        for (uint32_t sub = 0u; sub < 8u; ++sub) {
            packed |= (static_cast<uint32_t>(q_nib[word * 8u + sub] & 0xFu) << (sub * 4u));
        }
        out_idx->nibbles[word] = packed;
    }

    if (w_dequant_out != nullptr) {
        std::memcpy(w_dequant_out, w_q_rot.data(), sizeof(w_rot));
        fwht128_fp64(w_dequant_out, sign_lo, sign_hi, false);
    }
}

struct MatrixHlut4SoaResult {
    std::vector<PackedBlockIndices64> q_idx64;
    std::vector<uint16_t> scale_f16;
    MatrixHlut4Header64 header{};
    double weight_sqnr_db = 0.0;
};

// Quantize a full [rows, cols] row-major BF16 weight matrix into Planar SoA WHT128-HLUT4
// (1x128 row blocks, monotonic 0..15 nibbles, optional per-128-block FP64 LDLQ feedback).
inline MatrixHlut4SoaResult quantize_matrix_wht128_hlut4_soa(
    const uint16_t* w_bf16,
    uint32_t rows,
    uint32_t cols,
    uint64_t sign_lo,
    uint64_t sign_hi,
    const double* u_feedback_128 = nullptr // [128, 128] or null for H=I
) {
    if (cols == 0u) {
        throw std::runtime_error("quantize_matrix_wht128_hlut4_soa: cols must be non-zero");
    }
    const uint32_t cols_padded = ((cols + 127u) / 128u) * 128u;
    const uint32_t blocks_per_row = cols_padded / 128u;
    const size_t total_blocks = size_t(rows) * size_t(blocks_per_row);

    MatrixHlut4SoaResult res;
    res.q_idx64.resize(total_blocks);
    res.scale_f16.resize(total_blocks);

    const auto& sol = hlut4_lloyd_max();
    for (int i = 0; i < 16; ++i) res.header.centroids_fp16[i] = sol.centroids_fp16[size_t(i)];
    res.header.sign_seed_lo = sign_lo;
    res.header.sign_seed_hi = sign_hi;
    res.header.inv_sqrt_128 = 0.08838834764831845f;
    res.header.rows = rows;
    res.header.cols = cols_padded;

    double sig_sum = 0.0;
    double err_sum = 0.0;

    #pragma omp parallel for reduction(+:sig_sum,err_sum) schedule(static) if(rows >= 16)
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint16_t* w_row = w_bf16 + size_t(r) * size_t(cols);
        double w_blk[128];
        double w_rec[128];
        for (uint32_t b = 0u; b < blocks_per_row; ++b) {
            const uint32_t col_base = b * 128u;
            const uint32_t valid = (col_base < cols) ? std::min(128u, cols - col_base) : 0u;
            for (uint32_t i = 0u; i < valid; ++i) {
                w_blk[i] = static_cast<double>(bf16_to_f32(w_row[size_t(col_base) + size_t(i)]));
            }
            for (uint32_t i = valid; i < 128u; ++i) w_blk[i] = 0.0;
            const size_t bidx = size_t(r) * size_t(blocks_per_row) + size_t(b);
            quantize_block128_ldlq_hlut4(
                w_blk, u_feedback_128, sign_lo, sign_hi,
                &res.q_idx64[bidx], &res.scale_f16[bidx], w_rec);
            for (uint32_t i = 0u; i < valid; ++i) {
                const double d = w_blk[i] - w_rec[i];
                sig_sum += w_blk[i] * w_blk[i];
                err_sum += d * d;
            }
        }
    }

    res.weight_sqnr_db = 10.0 * std::log10((sig_sum + 1e-30) / (err_sum + 1e-30));
    res.header.calibration_sqnr_db = static_cast<float>(res.weight_sqnr_db);
    return res;
}

// Reconstruct [rows, cols] FP32 matrix from Planar SoA WHT128-HLUT4 streams for roundtrip verification
inline std::vector<float> dequantize_matrix_wht128_hlut4_soa(
    const PackedBlockIndices64* q_idx64,
    const uint16_t* scale_f16,
    const MatrixHlut4Header64& hdr
) {
    const uint32_t rows = hdr.rows;
    const uint32_t cols = hdr.cols;
    const uint32_t blocks_per_row = cols / 128u;
    std::vector<float> out(size_t(rows) * size_t(cols), 0.0f);

    double centroids[16];
    for (int i = 0; i < 16; ++i) centroids[i] = static_cast<double>(fp16_to_f32(hdr.centroids_fp16[i]));

    #pragma omp parallel for schedule(static) if(rows >= 16)
    for (uint32_t r = 0u; r < rows; ++r) {
        double tmp[128];
        for (uint32_t b = 0u; b < blocks_per_row; ++b) {
            const size_t bidx = size_t(r) * size_t(blocks_per_row) + size_t(b);
            const double scale = static_cast<double>(fp16_to_f32(scale_f16[bidx]));
            const PackedBlockIndices64& blk = q_idx64[bidx];
            for (uint32_t word = 0u; word < 16u; ++word) {
                const uint32_t packed = blk.nibbles[word];
                for (uint32_t sub = 0u; sub < 8u; ++sub) {
                    const uint32_t nib = (packed >> (sub * 4u)) & 0xFu;
                    tmp[word * 8u + sub] = centroids[nib] * scale;
                }
            }
            fwht128_fp64(tmp, hdr.sign_seed_lo, hdr.sign_seed_hi, false);
            float* dst = out.data() + size_t(r) * size_t(cols) + size_t(b) * 128u;
            for (uint32_t i = 0u; i < 128u; ++i) dst[i] = static_cast<float>(tmp[i]);
        }
    }
    return out;
}

} // namespace hlut4
} // namespace medgemma
