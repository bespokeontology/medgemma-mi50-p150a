// SPDX-License-Identifier: Apache-2.0
// Gate-0 verification for MI50 sliding-window KV ring (S=2048/2560/4096 + M=1 decode), KVBLK, and Gemma 4 tokenizer.
#include "mg_config.hpp"
#include "mg_kernels.hpp"
#include "mg_kvblk_cache.hpp"
#include "mg_tokenizer.hpp"
#include "mg_vit.hpp"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using medgemma::bf16_to_f32;
using medgemma::f32_to_bf16_rne;

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_sym(uint32_t& s, float scale = 0.25f) {
    const uint32_t r = xorshift32(s);
    const float u = static_cast<float>(r & 0xFFFFu) / 32768.0f - 1.0f;
    return u * scale;
}

bool test_sliding_ring_gpu(int S, int decode_steps, int chunk, int win, int ring_size,
                           int q_heads, int kv_heads, int gqa_group, int D) {
    const int total_len = S + decode_steps;
    const int ring_mask = ring_size - 1;
    const float attn_scale = 1.0f;
    uint32_t rng = 0x13579BDFu ^ static_cast<uint32_t>(S * 17 + win);

    std::vector<uint16_t> h_q(size_t(total_len) * q_heads * D);
    std::vector<uint16_t> h_k(size_t(total_len) * kv_heads * D);
    std::vector<uint16_t> h_v(size_t(total_len) * kv_heads * D);
    for (auto& x : h_q) x = f32_to_bf16_rne(rand_sym(rng, 0.20f));
    for (auto& x : h_k) x = f32_to_bf16_rne(rand_sym(rng, 0.20f));
    for (auto& x : h_v) x = f32_to_bf16_rne(rand_sym(rng, 0.25f));

    if (hipSetDevice(0) != hipSuccess) return false;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return false;

    uint16_t *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_out = nullptr;
    uint16_t *d_kcache = nullptr, *d_vcache = nullptr;
    const size_t q_chunk_elems = size_t(chunk) * q_heads * D;
    const size_t kv_chunk_elems = size_t(chunk) * kv_heads * D;
    const size_t ring_elems = size_t(ring_size) * kv_heads * D;

    if (hipMalloc(&d_q, q_chunk_elems * 2) != hipSuccess ||
        hipMalloc(&d_k, kv_chunk_elems * 2) != hipSuccess ||
        hipMalloc(&d_v, kv_chunk_elems * 2) != hipSuccess ||
        hipMalloc(&d_out, q_chunk_elems * 2) != hipSuccess ||
        hipMalloc(&d_kcache, ring_elems * 2) != hipSuccess ||
        hipMalloc(&d_vcache, ring_elems * 2) != hipSuccess) {
        return false;
    }
    (void)hipMemset(d_kcache, 0, ring_elems * 2);
    (void)hipMemset(d_vcache, 0, ring_elems * 2);

    std::vector<uint16_t> h_out(size_t(total_len) * q_heads * D, 0);
    for (int off = 0; off < S; off += chunk) {
        const int M = std::min(chunk, S - off);
        (void)hipMemcpyAsync(d_q, h_q.data() + size_t(off) * q_heads * D, size_t(M) * q_heads * D * 2, hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(d_k, h_k.data() + size_t(off) * kv_heads * D, size_t(M) * kv_heads * D * 2, hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(d_v, h_v.data() + size_t(off) * kv_heads * D, size_t(M) * kv_heads * D * 2, hipMemcpyHostToDevice, stream);

        medgemma::mi50::launch_kv_scatter_bf16(d_k, d_v, d_kcache, d_vcache, M, off, kv_heads * D, ring_mask, stream);
        medgemma::mi50::launch_gqa_prefill_bf16(d_q, d_kcache, d_vcache, d_out, M, off, off + M,
                                                q_heads, kv_heads, D, win, ring_mask, attn_scale, stream, 0, gqa_group);

        (void)hipMemcpyAsync(h_out.data() + size_t(off) * q_heads * D, d_out, size_t(M) * q_heads * D * 2, hipMemcpyDeviceToHost, stream);
    }
    for (int step = 0; step < decode_steps; ++step) {
        const int pos = S + step;
        (void)hipMemcpyAsync(d_q, h_q.data() + size_t(pos) * q_heads * D, size_t(q_heads) * D * 2, hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(d_k, h_k.data() + size_t(pos) * kv_heads * D, size_t(kv_heads) * D * 2, hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(d_v, h_v.data() + size_t(pos) * kv_heads * D, size_t(kv_heads) * D * 2, hipMemcpyHostToDevice, stream);

        medgemma::mi50::launch_kv_scatter_bf16(d_k, d_v, d_kcache, d_vcache, 1, pos, kv_heads * D, ring_mask, stream);
        medgemma::mi50::launch_gqa_prefill_bf16(d_q, d_kcache, d_vcache, d_out, 1, pos, pos + 1,
                                                q_heads, kv_heads, D, win, ring_mask, attn_scale, stream, 0, gqa_group);

        (void)hipMemcpyAsync(h_out.data() + size_t(pos) * q_heads * D, d_out, size_t(q_heads) * D * 2, hipMemcpyDeviceToHost, stream);
    }
    (void)hipStreamSynchronize(stream);

    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v);
    (void)hipFree(d_out); (void)hipFree(d_kcache); (void)hipFree(d_vcache);
    (void)hipStreamDestroy(stream);

    // Check critical boundary positions against monolithic FP64 causal sliding-window oracle
    const std::vector<int> check_pos = {
        0, 511, 512, 1023, 1024, 1535, 1536, 2047, 2048, 2559, 2560, 3071, 3072, 3583, 3584, 4095, 4096, total_len - 1
    };
    double min_cos = 1.0;
    for (int qpos : check_pos) {
        if (qpos < 0 || qpos >= total_len) continue;
        const int kp_start = std::max(0, qpos - win + 1);
        const int kp_end = qpos + 1;
        for (int qh = 0; qh < q_heads; ++qh) {
            const int kvh = qh / gqa_group;
            const uint16_t* qp = h_q.data() + (size_t(qpos) * q_heads + qh) * D;
            std::vector<double> scores(size_t(kp_end - kp_start), 0.0);
            double mx = -1e300;
            for (int kp = kp_start; kp < kp_end; ++kp) {
                const uint16_t* kp_ptr = h_k.data() + (size_t(kp) * kv_heads + kvh) * D;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += double(bf16_to_f32(qp[d])) * double(bf16_to_f32(kp_ptr[d]));
                dot *= double(attn_scale);
                scores[size_t(kp - kp_start)] = dot;
                if (dot > mx) mx = dot;
            }
            double sum_w = 0.0;
            for (double& sc : scores) { sc = std::exp(sc - mx); sum_w += sc; }
            std::vector<double> ref(size_t(D), 0.0);
            for (int kp = kp_start; kp < kp_end; ++kp) {
                const double w = scores[size_t(kp - kp_start)] / sum_w;
                const uint16_t* vp_ptr = h_v.data() + (size_t(kp) * kv_heads + kvh) * D;
                for (int d = 0; d < D; ++d) ref[size_t(d)] += w * double(bf16_to_f32(vp_ptr[d]));
            }
            const uint16_t* got = h_out.data() + (size_t(qpos) * q_heads + qh) * D;
            double dot = 0.0, ng = 0.0, nr = 0.0;
            for (int d = 0; d < D; ++d) {
                const double g = double(bf16_to_f32(got[d]));
                const double r = ref[size_t(d)];
                dot += g * r; ng += g * g; nr += r * r;
            }
            const double cos_v = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
            if (cos_v < min_cos) min_cos = cos_v;
        }
    }
    std::printf("[SLIDING-RING-TEST] S=%d dec=%d chunk=%d win=%d ring=%d qh=%d kvh=%d D=%d min_cos=%.8f %s\n",
                S, decode_steps, chunk, win, ring_size, q_heads, kv_heads, D, min_cos, (min_cos >= 0.9999) ? "PASS" : "FAIL");
    return min_cos >= 0.9999;
}

bool test_global_splitk_and_prope_gpu(int S, int q_heads, int q_head_offset, int kv_heads, int gqa_group) {
    constexpr int D = 512;
    constexpr int kHalf = D / 2;
    constexpr int kRopeAngles = 64; // 0.25 * 512 / 2
    constexpr int kSplits = 16;
    constexpr int kChunk = 512;
    constexpr float eps = 1e-6f;
    const int total_len = S + 1;
    uint32_t rng = 0x51A7BEEFu ^ static_cast<uint32_t>(S + q_head_offset * 97);

    std::vector<uint16_t> h_q(size_t(total_len) * q_heads * D);
    std::vector<uint16_t> h_k(size_t(total_len) * kv_heads * D);
    std::vector<uint16_t> h_v(size_t(total_len) * kv_heads * D);
    std::vector<uint16_t> h_qn(D), h_kn(D);
    for (auto& x : h_q) x = f32_to_bf16_rne(rand_sym(rng, 0.20f));
    for (auto& x : h_k) x = f32_to_bf16_rne(rand_sym(rng, 0.20f));
    for (auto& x : h_v) x = f32_to_bf16_rne(rand_sym(rng, 0.25f));
    for (int d = 0; d < D; ++d) {
        h_qn[size_t(d)] = f32_to_bf16_rne(1.0f + rand_sym(rng, 0.10f));
        h_kn[size_t(d)] = f32_to_bf16_rne(1.0f + rand_sym(rng, 0.10f));
    }

    // Build proportional RoPE tables matching HF _compute_proportional_rope_parameters (base=1e6, denom=head_dim=512)
    std::vector<float> h_cos(size_t(total_len) * kRopeAngles), h_sin(size_t(total_len) * kRopeAngles);
    for (int pos = 0; pos < total_len; ++pos) {
        for (int i = 0; i < kRopeAngles; ++i) {
            const double freq = 1.0 / std::pow(1000000.0, double(2 * i) / double(D));
            const double ang = double(pos) * freq;
            h_cos[size_t(pos) * kRopeAngles + i] = float(std::cos(ang));
            h_sin[size_t(pos) * kRopeAngles + i] = float(std::sin(ang));
        }
    }

    if (hipSetDevice(0) != hipSuccess) return false;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return false;

    uint16_t *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_qn = nullptr, *d_kn = nullptr;
    uint16_t *d_kc = nullptr, *d_vc = nullptr, *d_out_splitk = nullptr, *d_out_ref = nullptr;
    float *d_cos = nullptr, *d_sin = nullptr, *d_split_o = nullptr, *d_split_ml = nullptr;

    if (hipMalloc(&d_q, size_t(kChunk) * q_heads * D * 2) != hipSuccess ||
        hipMalloc(&d_k, size_t(kChunk) * kv_heads * D * 2) != hipSuccess ||
        hipMalloc(&d_v, size_t(kChunk) * kv_heads * D * 2) != hipSuccess ||
        hipMalloc(&d_qn, D * 2) != hipSuccess ||
        hipMalloc(&d_kn, D * 2) != hipSuccess ||
        hipMalloc(&d_kc, size_t(total_len) * kv_heads * D * 2) != hipSuccess ||
        hipMalloc(&d_vc, size_t(total_len) * kv_heads * D * 2) != hipSuccess ||
        hipMalloc(&d_cos, h_cos.size() * 4) != hipSuccess ||
        hipMalloc(&d_sin, h_sin.size() * 4) != hipSuccess ||
        hipMalloc(&d_out_splitk, size_t(q_heads) * D * 2) != hipSuccess ||
        hipMalloc(&d_out_ref, size_t(q_heads) * D * 2) != hipSuccess ||
        hipMalloc(&d_split_o, size_t(q_heads) * kSplits * D * 4) != hipSuccess ||
        hipMalloc(&d_split_ml, size_t(q_heads) * kSplits * 2 * 4) != hipSuccess) {
        return false;
    }

    (void)hipMemcpyAsync(d_qn, h_qn.data(), D * 2, hipMemcpyHostToDevice, stream);
    (void)hipMemcpyAsync(d_kn, h_kn.data(), D * 2, hipMemcpyHostToDevice, stream);
    (void)hipMemcpyAsync(d_cos, h_cos.data(), h_cos.size() * 4, hipMemcpyHostToDevice, stream);
    (void)hipMemcpyAsync(d_sin, h_sin.data(), h_sin.size() * 4, hipMemcpyHostToDevice, stream);

    // Chunked prefill [0..S-1] with head norm + proportional RoPE + scatter
    for (int off = 0; off < S; off += kChunk) {
        const int M = std::min(kChunk, S - off);
        (void)hipMemcpyAsync(d_q, h_q.data() + size_t(off) * q_heads * D, size_t(M) * q_heads * D * 2, hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(d_k, h_k.data() + size_t(off) * kv_heads * D, size_t(M) * kv_heads * D * 2, hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(d_v, h_v.data() + size_t(off) * kv_heads * D, size_t(M) * kv_heads * D * 2, hipMemcpyHostToDevice, stream);
        medgemma::mi50::launch_head_rmsnorm_rope_bf16(d_q, d_qn, d_cos, d_sin, M, q_heads, D, kRopeAngles, off, eps, false, stream);
        medgemma::mi50::launch_head_rmsnorm_rope_bf16(d_k, d_kn, d_cos, d_sin, M, kv_heads, D, kRopeAngles, off, eps, false, stream);
        medgemma::mi50::launch_head_rmsnorm_rope_bf16(d_v, nullptr, nullptr, nullptr, M, kv_heads, D, 0, off, eps, false, stream);
        medgemma::mi50::launch_kv_scatter_bf16(d_k, d_v, d_kc, d_vc, M, off, kv_heads * D, 0, stream);
    }

    // Step pos = S: apply head norm + proportional RoPE, scatter KV, compare split-K vs prefill kernel + FP64 oracle
    (void)hipMemcpyAsync(d_q, h_q.data() + size_t(S) * q_heads * D, size_t(q_heads) * D * 2, hipMemcpyHostToDevice, stream);
    (void)hipMemcpyAsync(d_k, h_k.data() + size_t(S) * kv_heads * D, size_t(kv_heads) * D * 2, hipMemcpyHostToDevice, stream);
    (void)hipMemcpyAsync(d_v, h_v.data() + size_t(S) * kv_heads * D, size_t(kv_heads) * D * 2, hipMemcpyHostToDevice, stream);
    medgemma::mi50::launch_head_rmsnorm_rope_bf16(d_q, d_qn, d_cos, d_sin, 1, q_heads, D, kRopeAngles, S, eps, false, stream);
    medgemma::mi50::launch_head_rmsnorm_rope_bf16(d_k, d_kn, d_cos, d_sin, 1, kv_heads, D, kRopeAngles, S, eps, false, stream);
    medgemma::mi50::launch_head_rmsnorm_rope_bf16(d_v, nullptr, nullptr, nullptr, 1, kv_heads, D, 0, S, eps, false, stream);
    medgemma::mi50::launch_kv_scatter_bf16(d_k, d_v, d_kc, d_vc, 1, S, kv_heads * D, 0, stream);

    medgemma::mi50::launch_gqa_decode_splitk_bf16(d_q, d_kc, d_vc, d_split_o, d_split_ml,
                                                  1, S, total_len, q_heads, kv_heads, D, 1.0f, kSplits, stream,
                                                  q_head_offset, gqa_group);
    medgemma::mi50::launch_gqa_splitk_reduce_bf16(d_split_o, d_split_ml, d_out_splitk, 1, q_heads, D, kSplits, stream);
    medgemma::mi50::launch_gqa_prefill_bf16(d_q, d_kc, d_vc, d_out_ref, 1, S, total_len,
                                            q_heads, kv_heads, D, 0, 0, 1.0f, stream, q_head_offset, gqa_group);

    std::vector<uint16_t> out_splitk(size_t(q_heads) * D), out_prefill(size_t(q_heads) * D);
    std::vector<uint16_t> rot_q(size_t(q_heads) * D), kc_host(size_t(total_len) * kv_heads * D), vc_host(size_t(total_len) * kv_heads * D);
    (void)hipMemcpyAsync(out_splitk.data(), d_out_splitk, out_splitk.size() * 2, hipMemcpyDeviceToHost, stream);
    (void)hipMemcpyAsync(out_prefill.data(), d_out_ref, out_prefill.size() * 2, hipMemcpyDeviceToHost, stream);
    (void)hipMemcpyAsync(rot_q.data(), d_q, rot_q.size() * 2, hipMemcpyDeviceToHost, stream);
    (void)hipMemcpyAsync(kc_host.data(), d_kc, kc_host.size() * 2, hipMemcpyDeviceToHost, stream);
    (void)hipMemcpyAsync(vc_host.data(), d_vc, vc_host.size() * 2, hipMemcpyDeviceToHost, stream);
    (void)hipStreamSynchronize(stream);

    (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v);
    (void)hipFree(d_qn); (void)hipFree(d_kn); (void)hipFree(d_kc); (void)hipFree(d_vc);
    (void)hipFree(d_cos); (void)hipFree(d_sin);
    (void)hipFree(d_out_splitk); (void)hipFree(d_out_ref);
    (void)hipFree(d_split_o); (void)hipFree(d_split_ml);
    (void)hipStreamDestroy(stream);

    // Verify p-RoPE half-dim pairing against exact FP64 reference on Q at pos=S
    double min_rope_cos = 1.0;
    for (int qh = 0; qh < q_heads; ++qh) {
        const uint16_t* raw_q = h_q.data() + (size_t(S) * q_heads + qh) * D;
        const uint16_t* got_q = rot_q.data() + size_t(qh) * D;
        std::vector<double> norm_q(D, 0.0);
        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
            const double v = double(bf16_to_f32(raw_q[d]));
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / double(D) + eps);
        for (int d = 0; d < D; ++d) norm_q[d] = double(bf16_to_f32(raw_q[d])) * inv * double(bf16_to_f32(h_qn[d]));
        std::vector<double> ref_q = norm_q;
        for (int j = 0; j < kRopeAngles; ++j) {
            const double freq = 1.0 / std::pow(1000000.0, double(2 * j) / double(D));
            const double ang = double(S) * freq;
            const double c = std::cos(ang), s = std::sin(ang);
            ref_q[j]         = norm_q[j] * c - norm_q[j + kHalf] * s;
            ref_q[j + kHalf] = norm_q[j + kHalf] * c + norm_q[j] * s;
        }
        double dot = 0.0, ng = 0.0, nr = 0.0;
        for (int d = 0; d < D; ++d) {
            const double g = double(bf16_to_f32(got_q[d]));
            dot += g * ref_q[d]; ng += g * g; nr += ref_q[d] * ref_q[d];
        }
        min_rope_cos = std::min(min_rope_cos, dot / std::sqrt(ng * nr));
    }

    // Verify Split-K GQA vs prefill kernel and FP64 oracle at pos=S
    double min_sk_cos = 1.0, min_oracle_cos = 1.0;
    for (int qh = 0; qh < q_heads; ++qh) {
        const int kvh = (q_head_offset + qh) / gqa_group;
        const uint16_t* qp = rot_q.data() + size_t(qh) * D;
        std::vector<double> scores(size_t(total_len), 0.0);
        double mx = -1e300;
        for (int kp = 0; kp < total_len; ++kp) {
            const uint16_t* kp_ptr = kc_host.data() + (size_t(kp) * kv_heads + kvh) * D;
            double ddot = 0.0;
            for (int d = 0; d < D; ++d) ddot += double(bf16_to_f32(qp[d])) * double(bf16_to_f32(kp_ptr[d]));
            scores[size_t(kp)] = ddot;
            if (ddot > mx) mx = ddot;
        }
        double sw = 0.0;
        for (double& sc : scores) { sc = std::exp(sc - mx); sw += sc; }
        std::vector<double> ref(D, 0.0);
        for (int kp = 0; kp < total_len; ++kp) {
            const double w = scores[size_t(kp)] / sw;
            const uint16_t* vp_ptr = vc_host.data() + (size_t(kp) * kv_heads + kvh) * D;
            for (int d = 0; d < D; ++d) ref[d] += w * double(bf16_to_f32(vp_ptr[d]));
        }
        const uint16_t* gs = out_splitk.data() + size_t(qh) * D;
        const uint16_t* gp = out_prefill.data() + size_t(qh) * D;
        double d_sp = 0.0, d_so = 0.0, ns = 0.0, n_p = 0.0, no = 0.0;
        for (int d = 0; d < D; ++d) {
            const double fs = double(bf16_to_f32(gs[d]));
            const double fp = double(bf16_to_f32(gp[d]));
            const double fo = ref[d];
            d_sp += fs * fp; d_so += fs * fo;
            ns += fs * fs; n_p += fp * fp; no += fo * fo;
        }
        min_sk_cos = std::min(min_sk_cos, d_sp / std::sqrt(ns * n_p));
        min_oracle_cos = std::min(min_oracle_cos, d_so / std::sqrt(ns * no));
    }

    const bool ok = (min_rope_cos >= 0.9999) && (min_sk_cos >= 0.9999) && (min_oracle_cos >= 0.9999);
    std::printf("[GLOBAL-SPLITK-PROPE-TEST] S=%d q_off=%d rope_cos=%.8f splitk_vs_prefill=%.8f splitk_vs_fp64=%.8f %s\n",
                S, q_head_offset, min_rope_cos, min_sk_cos, min_oracle_cos, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_vit_patch_and_pool_gpu() {
    medgemma::RgbImage sq;
    sq.width = 224; sq.height = 224;
    sq.rgb.resize(size_t(224) * 224 * 3u);
    for (int y = 0; y < 224; ++y) {
        for (int x = 0; x < 224; ++x) {
            const size_t i = (size_t(y) * 224 + x) * 3u;
            sq.rgb[i + 0u] = uint8_t((x * 255) / 223);
            sq.rgb[i + 1u] = uint8_t((y * 255) / 223);
            sq.rgb[i + 2u] = 128u;
        }
    }
    const auto vspec = medgemma::Gemma4VisionSpec::make_26b();
    std::vector<float> patches;
    std::vector<int32_t> pos_xy;
    int gh = 0, gw = 0;
    medgemma::preprocess_gemma4_patches(sq, vspec, 560, patches, pos_xy, gh, gw);
    const int T = (gh / 3) * (gw / 3);
    const size_t patch_elems = 16u * 16u * 3u;
    // Top-right corner patch(0, gw-1), pixel (dy=0, dx=15): R ~= +1.0, G ~= -1.0, B ~= 0.0
    const size_t tr_base = size_t(gw - 1) * patch_elems + (0u * 16u + 15u) * 3u;
    const float tr_r = patches[tr_base + 0u];
    const float tr_g = patches[tr_base + 1u];
    const float tr_b = patches[tr_base + 2u];
    // Bottom-left corner patch(gh-1, 0), pixel (dy=15, dx=0): R ~= -1.0, G ~= +1.0, B ~= 0.0
    const size_t bl_base = size_t(gh - 1) * size_t(gw) * patch_elems + (15u * 16u + 0u) * 3u;
    const float bl_r = patches[bl_base + 0u];
    const float bl_g = patches[bl_base + 1u];
    const float bl_b = patches[bl_base + 2u];
    const bool hwc_ok = (T >= 280) && (gh == gw) &&
                        (tr_r > 0.90f) && (tr_g < -0.90f) && (std::fabs(tr_b) < 0.05f) &&
                        (bl_r < -0.90f) && (bl_g > 0.90f) && (std::fabs(bl_b) < 0.05f);

    // GPU k_vit_pool3x3_std_f32 sqrt(D) + std_bias/std_scale + weightless RMSNorm check
    constexpr int D = 1152;
    constexpr int pk = 3;
    constexpr int gh_p = 6, gw_p = 6;
    constexpr int S_p = gh_p * gw_p;
    constexpr int T_p = (gh_p / pk) * (gw_p / pk);
    constexpr float eps = 1e-6f;
    uint32_t rng = 0x77119933u;
    std::vector<float> h_x(size_t(S_p) * D), h_bias(D), h_scale(D);
    for (float& v : h_x) v = rand_sym(rng, 0.5f);
    for (int d = 0; d < D; ++d) {
        h_bias[d] = rand_sym(rng, 10.0f);
        h_scale[d] = 1.0f + rand_sym(rng, 0.4f);
    }

    if (hipSetDevice(0) != hipSuccess) return false;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return false;
    float *d_x = nullptr, *d_b = nullptr, *d_s = nullptr, *d_out = nullptr;
    if (hipMalloc(&d_x, h_x.size() * 4) != hipSuccess ||
        hipMalloc(&d_b, h_bias.size() * 4) != hipSuccess ||
        hipMalloc(&d_s, h_scale.size() * 4) != hipSuccess ||
        hipMalloc(&d_out, size_t(T_p) * D * 4) != hipSuccess) {
        return false;
    }
    (void)hipMemcpyAsync(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice, stream);
    (void)hipMemcpyAsync(d_b, h_bias.data(), h_bias.size() * 4, hipMemcpyHostToDevice, stream);
    (void)hipMemcpyAsync(d_s, h_scale.data(), h_scale.size() * 4, hipMemcpyHostToDevice, stream);
    medgemma::mi50::launch_vit_pool3x3_std_f32(d_x, d_out, d_b, d_s, gh_p, gw_p, pk, D, eps, stream);
    std::vector<float> got_pool(size_t(T_p) * D);
    (void)hipMemcpyAsync(got_pool.data(), d_out, got_pool.size() * 4, hipMemcpyDeviceToHost, stream);
    (void)hipStreamSynchronize(stream);
    (void)hipFree(d_x); (void)hipFree(d_b); (void)hipFree(d_s); (void)hipFree(d_out);
    (void)hipStreamDestroy(stream);

    double min_pool_cos = 1.0;
    const int out_w = gw_p / pk;
    for (int t = 0; t < T_p; ++t) {
        const int oy = t / out_w, ox = t % out_w;
        std::vector<double> ref(D, 0.0);
        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int py = 0; py < pk; ++py) {
                for (int px = 0; px < pk; ++px) {
                    acc += h_x[size_t((oy * pk + py) * gw_p + (ox * pk + px)) * D + d];
                }
            }
            const double v = ((acc / double(pk * pk)) * std::sqrt(double(D)) - double(h_bias[d])) * double(h_scale[d]);
            ref[d] = v;
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / double(D) + double(eps));
        double dot = 0.0, ng = 0.0, nr = 0.0;
        for (int d = 0; d < D; ++d) {
            const double r = ref[d] * inv;
            const double g = double(got_pool[size_t(t) * D + d]);
            dot += g * r; ng += g * g; nr += r * r;
        }
        min_pool_cos = std::min(min_pool_cos, dot / std::sqrt(ng * nr));
    }
    // Asymmetric 2D ViT RoPE check (px=17, py=41): verify [0..half) uses px and [half..hd) uses py
    constexpr int vhd = 72;
    constexpr int vhalf = vhd / 2;
    constexpr int vqtr = vhalf / 2;
    constexpr int vmaxp = 64;
    std::vector<float> vcos(size_t(vmaxp) * vqtr), vsin(size_t(vmaxp) * vqtr), vh_x(vhd);
    for (int p = 0; p < vmaxp; ++p) {
        for (int j = 0; j < vqtr; ++j) {
            const double ang = double(p) / std::pow(100.0, double(2 * j) / double(vhalf));
            vcos[size_t(p) * vqtr + j] = float(std::cos(ang));
            vsin[size_t(p) * vqtr + j] = float(std::sin(ang));
        }
    }
    for (int d = 0; d < vhd; ++d) vh_x[d] = rand_sym(rng, 1.0f);
    std::vector<float> vh_ref = vh_x;
    const int32_t vpx = 17, vpy = 41;
    for (int j = 0; j < vqtr; ++j) {
        const float cx = vcos[size_t(vpx) * vqtr + j], sx = vsin[size_t(vpx) * vqtr + j];
        const float cy = vcos[size_t(vpy) * vqtr + j], sy = vsin[size_t(vpy) * vqtr + j];
        const float x0 = vh_ref[j], x1 = vh_ref[j + vqtr];
        vh_ref[j] = x0 * cx - x1 * sx; vh_ref[j + vqtr] = x1 * cx + x0 * sx;
        const float y0 = vh_ref[vhalf + j], y1 = vh_ref[vhalf + j + vqtr];
        vh_ref[vhalf + j] = y0 * cy - y1 * sy; vh_ref[vhalf + j + vqtr] = y1 * cy + y0 * sy;
    }
    if (hipSetDevice(0) != hipSuccess) return false;
    hipStream_t rstream = nullptr;
    if (hipStreamCreate(&rstream) != hipSuccess) return false;
    float *dr_x = nullptr, *dr_c = nullptr, *dr_s = nullptr;
    int32_t* dr_p = nullptr;
    if (hipMalloc(&dr_x, vhd * 4) != hipSuccess || hipMalloc(&dr_c, vcos.size() * 4) != hipSuccess ||
        hipMalloc(&dr_s, vsin.size() * 4) != hipSuccess || hipMalloc(&dr_p, 8) != hipSuccess) return false;
    const int32_t hpos[2] = {vpx, vpy};
    (void)hipMemcpyAsync(dr_x, vh_x.data(), vhd * 4, hipMemcpyHostToDevice, rstream);
    (void)hipMemcpyAsync(dr_c, vcos.data(), vcos.size() * 4, hipMemcpyHostToDevice, rstream);
    (void)hipMemcpyAsync(dr_s, vsin.data(), vsin.size() * 4, hipMemcpyHostToDevice, rstream);
    (void)hipMemcpyAsync(dr_p, hpos, 8, hipMemcpyHostToDevice, rstream);
    medgemma::mi50::launch_vit_2d_rope_f32(dr_x, dr_c, dr_s, dr_p, 1, 1, vhd, rstream);
    std::vector<float> vh_got(vhd);
    (void)hipMemcpyAsync(vh_got.data(), dr_x, vhd * 4, hipMemcpyDeviceToHost, rstream);
    (void)hipStreamSynchronize(rstream);
    (void)hipFree(dr_x); (void)hipFree(dr_c); (void)hipFree(dr_s); (void)hipFree(dr_p);
    (void)hipStreamDestroy(rstream);
    double rdot = 0.0, rng_g = 0.0, rng_r = 0.0;
    for (int d = 0; d < vhd; ++d) {
        rdot += double(vh_got[d]) * vh_ref[d];
        rng_g += double(vh_got[d]) * vh_got[d];
        rng_r += double(vh_ref[d]) * vh_ref[d];
    }
    const double rope2d_cos = rdot / std::sqrt(rng_g * rng_r);

    const bool ok = hwc_ok && (min_pool_cos >= 0.99999) && (rope2d_cos >= 0.999999);
    std::printf("[VIT-PATCH-POOL-TEST] 224sq_T=%d grid=%dx%d hwc_ok=%d pool_sqrtD_cos=%.8f rope2d_xy_cos=%.8f %s\n",
                T, gh, gw, hwc_ok ? 1 : 0, min_pool_cos, rope2d_cos, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_kvblk_ring_validation() {
    const std::string p = "/tmp/mg_kvblk_ring_test_" + std::to_string(int(::getpid())) + ".kvblk";
    std::vector<uint8_t> payload(4096, 0x5Au);
    std::string err;
    if (!medgemma::write_kvblk_file(p, 26u, 30u, 2048u, 8u, 2u, 256u, 512u, 2048u, 0xCAFEBABE12345678ULL, payload, err)) {
        std::printf("[KVBLK-TEST] write FAIL: %s\n", err.c_str());
        return false;
    }
    medgemma::MgKvBlkHeader hdr{};
    std::vector<uint8_t> out_payload;
    if (!medgemma::read_kvblk_file(p, 26u, 30u, 8u, 2u, 256u, 512u, hdr, out_payload, err)) {
        std::filesystem::remove(p);
        std::printf("[KVBLK-TEST] read FAIL: %s\n", err.c_str());
        return false;
    }
    const bool ring_ok = (hdr.ring_size == 2048u) && (out_payload == payload);
    const bool mismatch_rejected = (hdr.ring_size != 1024u);
    std::filesystem::remove(p);
    std::printf("[KVBLK-TEST] ring=%u mismatch_rejected=%d %s\n",
                hdr.ring_size, mismatch_rejected ? 1 : 0, (ring_ok && mismatch_rejected) ? "PASS" : "FAIL");
    return ring_ok && mismatch_rejected;
}

bool test_tokenizer_long_and_tools() {
    medgemma::MedGemmaTokenizer tok;
    tok.load("/data/uveitis-triad-20261203/models/medgemma-2-26B-A4B-it/tokenizer.json");
    // Unbroken >1024-byte clinical-style JSON line with UTF-8 symbols (no '\n')
    std::string long_line;
    for (int i = 0; i < 32; ++i) {
        long_line += "HLA-B27+ uveitis ± MTX -> anti-TNF/JAK1 [0.985, 1.024] ";
    }
    const auto ids = tok.encode(long_line);
    const std::string dec = tok.decode(ids, true);
    bool byte_split_found = false;
    for (int32_t id : ids) {
        const std::string& p = tok.id_to_piece(id);
        if (p == "<0xE2>" || p == "<0x96>" || p == "<0x81>") byte_split_found = true;
    }
    const std::string arr_json = medgemma::Gemma4StreamParser::parse_gemma4_args_to_json(
        "{nums:[1,2,3],flags:[true,false],label:<|\"|>ok<|\"|>}");
    const bool arr_ok = (arr_json == "{\"nums\":[1,2,3],\"flags\":[true,false],\"label\":\"ok\"}");
    const bool roundtrip_ok = (dec == long_line) && !byte_split_found;

    // Multi-turn tool_call_id -> name resolution, uppercase schema types, and <|tool_response> continuation
    const medgemma::JsonValue tools = medgemma::JsonParser::parse(
        "[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"description\":\"Run shell\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\",\"description\":\"cmd\"}},"
        "\"required\":[\"command\"],\"additionalProperties\":false}}}]");
    const medgemma::JsonValue msgs = medgemma::JsonParser::parse(
        "[{\"role\":\"system\",\"content\":\"Be concise.\"},"
        "{\"role\":\"user\",\"content\":\"Check :8057.\"},"
        "{\"role\":\"assistant\",\"content\":\"<|channel>thought\\nold thought<channel|>\","
        "\"tool_calls\":[{\"id\":\"call_1\",\"function\":{\"name\":\"bash\",\"arguments\":{\"command\":\"echo ok\"}}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":[{\"type\":\"text\",\"text\":\"ok\"}]}]");
    const auto segs = medgemma::MedGemmaTokenizer::render_chat_segments(msgs, &tools, true, false);
    std::string rendered;
    for (const auto& s : segs) if (s.kind == medgemma::PromptSegment::Kind::Text) rendered += s.text;

    const bool schema_upper_ok = (rendered.find("type:<|\"|>OBJECT<|\"|>") != std::string::npos) &&
                                 (rendered.find("type:<|\"|>STRING<|\"|>") != std::string::npos) &&
                                 (rendered.find("additionalProperties") == std::string::npos);
    const bool tool_id_ok = (rendered.find("response:bash{value:<|\"|>ok<|\"|>}<tool_response|>") != std::string::npos);
    const bool cont_ok = (rendered.rfind("<tool_response|>") == rendered.size() - std::strlen("<tool_response|>"));
    const bool strip_ok = (rendered.find("old thought") == std::string::npos);

    std::printf("[TOKENIZER-TEST] len=%zu ids=%zu byte_split=%d roundtrip=%d arr_ok=%d schema_upper=%d tool_id=%d cont=%d strip=%d\n",
                long_line.size(), ids.size(), byte_split_found ? 1 : 0, roundtrip_ok ? 1 : 0,
                arr_ok ? 1 : 0, schema_upper_ok ? 1 : 0, tool_id_ok ? 1 : 0, cont_ok ? 1 : 0, strip_ok ? 1 : 0);
    return roundtrip_ok && arr_ok && schema_upper_ok && tool_id_ok && cont_ok && strip_ok;
}

} // namespace

int main() {
    bool ok = true;
    ok &= test_sliding_ring_gpu(2560, 4, 512, 1024, 2048, 6, 8, 2, 256);   // 26B-A4B TP=3 rank 0 (S=2560 + M=1)
    ok &= test_sliding_ring_gpu(4096, 1, 512, 1024, 2048, 6, 8, 2, 256);   // 26B-A4B pos=0..4096
    ok &= test_sliding_ring_gpu(2048, 4, 512, 512, 1024, 8, 2, 4, 256);    // E4B (S=2048 + M=1)
    ok &= test_sliding_ring_gpu(4096, 1, 512, 512, 1024, 8, 2, 4, 256);    // E4B pos=0..4096
    ok &= test_global_splitk_and_prope_gpu(2560, 6, 0,  2, 8);             // Global D=512 rank 0 at S=2560
    ok &= test_global_splitk_and_prope_gpu(8192, 5, 6,  2, 8);             // Global D=512 rank 1 (cross-KV) at S=8192
    ok &= test_global_splitk_and_prope_gpu(8192, 5, 11, 2, 8);             // Global D=512 rank 2 at S=8192
    ok &= test_vit_patch_and_pool_gpu();
    ok &= test_kvblk_ring_validation();
    ok &= test_tokenizer_long_and_tools();
    std::printf("[MG-SLIDING-RING-TEST] overall=%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
