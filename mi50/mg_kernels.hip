// SPDX-License-Identifier: Apache-2.0
// Zero-scratch gfx906 (AMD Instinct MI50) HIP kernels for google/medgemma-2-26b-a4b-it & google/medgemma-2-e4b-it.
#include "mg_kernels.hpp"
#include <algorithm>
#include <cmath>

namespace medgemma {
namespace mi50 {

namespace {

typedef __fp16 half2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float d_bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t d_f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float d_fast_exp(float x) {
    // Clamp to avoid Inf/NaN in intermediate arithmetic
    float xc = fmaxf(fminf(x, 88.0f), -88.0f);
    return exp2f(xc * 1.4426950408889634f);
}

__device__ __forceinline__ float d_fast_tanh(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    if (fabsf(x) < 1.0e-3f) return x - x * x * x * (1.0f / 3.0f);
    float e2 = d_fast_exp(2.0f * x);
    return (e2 - 1.0f) / (e2 + 1.0f);
}

__device__ __forceinline__ float d_warp_sum64(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

__device__ __forceinline__ float d_block_sum256(float v) {
    __shared__ float s_w0, s_w1, s_w2, s_w3;
    float ws = d_warp_sum64(v);
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    if (lane == 0) {
        if (wid == 0) s_w0 = ws;
        else if (wid == 1) s_w1 = ws;
        else if (wid == 2) s_w2 = ws;
        else s_w3 = ws;
    }
    __syncthreads();
    float total = (s_w0 + s_w1) + (s_w2 + s_w3);
    __syncthreads();
    return total;
}

// ---------- RMSNorm Kernels (Gemma3 (1 + w) unit_offset support) ----------

__global__ __launch_bounds__(256)
void k_rmsnorm_bf16(const uint16_t* __restrict__ x,
                    const uint16_t* __restrict__ w,
                    uint16_t* __restrict__ out,
                    int dim, float eps, int unit_offset)
{
    int r = int(blockIdx.x);
    const uint16_t* xr = x + static_cast<size_t>(r) * dim;
    uint16_t* outr = out + static_cast<size_t>(r) * dim;
    float ss = 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float v = d_bf16_to_f32(xr[d]);
        ss += v * v;
    }
    ss = d_block_sum256(ss);
    float inv = rsqrtf(ss / float(dim) + eps);
    float bias = unit_offset ? 1.0f : 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float v = d_bf16_to_f32(xr[d]) * inv;
        if (w != nullptr) {
            v *= (bias + d_bf16_to_f32(w[d]));
        }
        outr[d] = d_f32_to_bf16_rne(v);
    }
}

__global__ __launch_bounds__(256)
void k_rmsnorm_f32_to_bf16(const float* __restrict__ x,
                           const uint16_t* __restrict__ w,
                           uint16_t* __restrict__ out,
                           int dim, float eps, int unit_offset)
{
    int r = int(blockIdx.x);
    const float* xr = x + static_cast<size_t>(r) * dim;
    uint16_t* outr = out + static_cast<size_t>(r) * dim;
    float ss = 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float v = xr[d];
        ss += v * v;
    }
    ss = d_block_sum256(ss);
    float inv = rsqrtf(ss / float(dim) + eps);
    float bias = unit_offset ? 1.0f : 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float v = xr[d] * inv;
        if (w != nullptr) {
            v *= (bias + d_bf16_to_f32(w[d]));
        }
        outr[d] = d_f32_to_bf16_rne(v);
    }
}

__global__ __launch_bounds__(256)
void k_rmsnorm_add_scale_f32(const uint16_t* __restrict__ x,
                             const uint16_t* __restrict__ w,
                             float* __restrict__ residual_f32,
                             int dim, float eps, float out_scale, int unit_offset)
{
    int r = int(blockIdx.x);
    const uint16_t* xr = x + static_cast<size_t>(r) * dim;
    float* resr = residual_f32 + static_cast<size_t>(r) * dim;
    float ss = 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float v = d_bf16_to_f32(xr[d]);
        ss += v * v;
    }
    ss = d_block_sum256(ss);
    float inv = rsqrtf(ss / float(dim) + eps);
    float bias = unit_offset ? 1.0f : 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float v = d_bf16_to_f32(xr[d]) * inv;
        if (w != nullptr) {
            v *= (bias + d_bf16_to_f32(w[d]));
        }
        resr[d] = (resr[d] + v) * out_scale;
    }
}

__global__ __launch_bounds__(256)
void k_rmsnorm_f32_to_f32(const float* __restrict__ x,
                          const uint16_t* __restrict__ w,
                          float* __restrict__ out,
                          int dim, float eps, int unit_offset)
{
    int r = int(blockIdx.x);
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* outr = out + static_cast<size_t>(r) * dim;
    float ss = 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float v = xr[d];
        ss = fmaf(v, v, ss);
    }
    ss = d_block_sum256(ss);
    float inv = rsqrtf(ss / float(dim) + eps);
    float bias = unit_offset ? 1.0f : 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float v = xr[d] * inv;
        if (w != nullptr) {
            v *= (bias + d_bf16_to_f32(w[d]));
        }
        outr[d] = v;
    }
}

__global__ __launch_bounds__(256)
void k_rmsnorm_f32_add_scale_f32(const float* __restrict__ x,
                                 const uint16_t* __restrict__ w,
                                 float* __restrict__ residual_f32,
                                 int dim, float eps, float out_scale, int unit_offset)
{
    int r = int(blockIdx.x);
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* resr = residual_f32 + static_cast<size_t>(r) * dim;
    float ss = 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float v = xr[d];
        ss = fmaf(v, v, ss);
    }
    ss = d_block_sum256(ss);
    float inv = rsqrtf(ss / float(dim) + eps);
    float bias = unit_offset ? 1.0f : 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float v = xr[d] * inv;
        if (w != nullptr) {
            v *= (bias + d_bf16_to_f32(w[d]));
        }
        resr[d] = (resr[d] + v) * out_scale;
    }
}

__global__ __launch_bounds__(256)
void k_add_f32(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        dst[idx] += src[idx];
    }
}

__global__ __launch_bounds__(256)
void k_add_bf16_to_f32(const uint16_t* __restrict__ x, float* __restrict__ residual_f32, int64_t n) {
    int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        residual_f32[idx] += d_bf16_to_f32(x[idx]);
    }
}

__global__ __launch_bounds__(256)
void k_f32_to_bf16(const float* __restrict__ x, uint16_t* __restrict__ out, int64_t n) {
    int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        out[idx] = d_f32_to_bf16_rne(x[idx]);
    }
}

__global__ __launch_bounds__(256)
void k_bf16_to_f32(const uint16_t* __restrict__ x, float* __restrict__ out, int64_t n) {
    int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        out[idx] = d_bf16_to_f32(x[idx]);
    }
}

__global__ __launch_bounds__(256)
void k_bf16_to_f16(const uint16_t* __restrict__ x, uint16_t* __restrict__ out_f16, int64_t n) {
    int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        float f = d_bf16_to_f32(x[idx]);
        __fp16 h = static_cast<__fp16>(f);
        uint16_t hbits = 0;
        __builtin_memcpy(&hbits, &h, 2);
        out_f16[idx] = hbits;
    }
}

__global__ __launch_bounds__(256)
void k_embed_lookup_scaled_f32(const uint16_t* __restrict__ embed_table,
                               const int32_t* __restrict__ token_ids,
                               float* __restrict__ out_f32,
                               int H, float embed_scale)
{
    int m = int(blockIdx.x);
    int32_t tid_tok = token_ids[m];
    const uint16_t* row = embed_table + static_cast<size_t>(tid_tok) * H;
    float* outr = out_f32 + static_cast<size_t>(m) * H;
    for (int d = int(threadIdx.x); d < H; d += 256) {
        outr[d] = d_bf16_to_f32(row[d]) * embed_scale;
    }
}

__global__ __launch_bounds__(256)
void k_inject_visual_span_f32(float* __restrict__ hidden_f32,
                              const uint16_t* __restrict__ vis_embeds_bf16,
                              int dst_token_offset, int n_vis_tokens, int H)
{
    int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    int64_t total = int64_t(n_vis_tokens) * H;
    if (idx < total) {
        int64_t dst = int64_t(dst_token_offset) * H + idx;
        hidden_f32[dst] = d_bf16_to_f32(vis_embeds_bf16[idx]);
    }
}

// ---------- Per-Head RMSNorm (optional weight + unit_offset) + Proportional RoPE (Zero Hardware Trig!) ----------

__global__ __launch_bounds__(256)
void k_head_rmsnorm_rope_bf16(uint16_t* __restrict__ x,
                              const uint16_t* __restrict__ w,
                              const float* __restrict__ cos_tbl,
                              const float* __restrict__ sin_tbl,
                              int num_heads, int head_dim, int rope_angles,
                              int pos_start, float eps, int unit_offset)
{
    const int h   = int(blockIdx.x);
    const int m   = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..255
    uint16_t* xh  = x + (static_cast<size_t>(m) * num_heads + h) * head_dim;
    __shared__ float s_x[512]; // 2 KiB LDS -> supports D <= 512 with 0 stack scratch

    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += 256) {
        const float v = d_bf16_to_f32(xh[d]);
        s_x[d] = v;
        ss = fmaf(v, v, ss);
    }
    ss = d_block_sum256(ss);
    const float inv = rsqrtf(ss / float(head_dim) + eps);
    const float bias = unit_offset ? 1.0f : 0.0f;

    for (int d = tid; d < head_dim; d += 256) {
        float v = s_x[d] * inv;
        if (w != nullptr) {
            v *= (bias + d_bf16_to_f32(w[d]));
        }
        s_x[d] = v;
    }
    __syncthreads();

    if (cos_tbl != nullptr && sin_tbl != nullptr && rope_angles > 0) {
        const int half_dim = head_dim >> 1;
        const size_t rbase = static_cast<size_t>(pos_start + m) * rope_angles;
        for (int j = tid; j < rope_angles; j += 256) {
            const float x0 = s_x[j];
            const float x1 = s_x[j + half_dim];
            const float c = cos_tbl[rbase + j];
            const float s = sin_tbl[rbase + j];
            xh[j]            = d_f32_to_bf16_rne(fmaf(x0, c, -x1 * s));
            xh[j + half_dim] = d_f32_to_bf16_rne(fmaf(x1, c,  x0 * s));
        }
        for (int d = rope_angles + tid; d < half_dim; d += 256) {
            xh[d]            = d_f32_to_bf16_rne(s_x[d]);
            xh[d + half_dim] = d_f32_to_bf16_rne(s_x[d + half_dim]);
        }
    } else {
        for (int d = tid; d < head_dim; d += 256) {
            xh[d] = d_f32_to_bf16_rne(s_x[d]);
        }
    }
}

// ---------- KV Cache Scatter / Ring Sync ----------

__global__ __launch_bounds__(256)
void k_kv_scatter_bf16(const uint16_t* __restrict__ k_in,
                       const uint16_t* __restrict__ v_in,
                       uint16_t* __restrict__ k_cache,
                       uint16_t* __restrict__ v_cache,
                       int pos_start, int kv_stride, int ring_mask)
{
    int m = int(blockIdx.x);
    int dst_pos = pos_start + m;
    if (ring_mask > 0) dst_pos &= ring_mask;
    const uint16_t* ks = k_in + static_cast<size_t>(m) * kv_stride;
    const uint16_t* vs = v_in + static_cast<size_t>(m) * kv_stride;
    uint16_t* kd = k_cache + static_cast<size_t>(dst_pos) * kv_stride;
    uint16_t* vd = v_cache + static_cast<size_t>(dst_pos) * kv_stride;
    for (int d = int(threadIdx.x); d < kv_stride; d += 256) {
        kd[d] = ks[d];
        vd[d] = vs[d];
    }
}

__global__ __launch_bounds__(256)
void k_kv_linear_to_ring_bf16(const uint16_t* __restrict__ k_lin,
                              const uint16_t* __restrict__ v_lin,
                              uint16_t* __restrict__ k_ring,
                              uint16_t* __restrict__ v_ring,
                              int lin_pos_start, int kv_stride, int ring_mask)
{
    int i = int(blockIdx.x);
    int abs_pos = lin_pos_start + i;
    int ring_pos = abs_pos & ring_mask;
    const uint16_t* ks = k_lin + static_cast<size_t>(abs_pos) * kv_stride;
    const uint16_t* vs = v_lin + static_cast<size_t>(abs_pos) * kv_stride;
    uint16_t* kd = k_ring + static_cast<size_t>(ring_pos) * kv_stride;
    uint16_t* vd = v_ring + static_cast<size_t>(ring_pos) * kv_stride;
    for (int d = int(threadIdx.x); d < kv_stride; d += 256) {
        kd[d] = ks[d];
        vd[d] = vs[d];
    }
}

// ---------- Flash-GQA Prefill & Decode (D=128 and D=256, wave64 zero-scratch) ----------

template <int HEAD_DIM>
__global__ __launch_bounds__(64, 4)
void k_gqa_prefill_bf16_t(const uint16_t* __restrict__ q,
                          const uint16_t* __restrict__ k_cache,
                          const uint16_t* __restrict__ v_cache,
                          uint16_t* __restrict__ out,
                          int pos_start, int kv_len,
                          int num_q_heads, int num_kv_heads,
                          int window_size, int ring_mask, float attn_scale,
                          int q_head_offset, int gqa_group,
                          int bidir_start, int bidir_end)
{
    constexpr int kRegs = HEAD_DIM / 64;
    int qh = int(blockIdx.x);
    int m  = int(blockIdx.y);
    int lane = int(threadIdx.x);
    int q_pos = pos_start + m;

    int gqa_ratio = (gqa_group > 0) ? gqa_group : (num_q_heads / num_kv_heads);
    int kvh = (q_head_offset + qh) / gqa_ratio;
    int kv_stride = num_kv_heads * HEAD_DIM;

    const uint16_t* q_ptr = q + (static_cast<size_t>(m) * num_q_heads + qh) * HEAD_DIM;
    float qv[kRegs];
    float ov[kRegs];
    #pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        qv[r] = d_bf16_to_f32(q_ptr[lane + r * 64]) * attn_scale;
        ov[r] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    int kp_start = 0;
    if (window_size > 0 && q_pos - window_size + 1 > 0) {
        kp_start = q_pos - window_size + 1;
    }
    int kp_end = q_pos + 1;
    if (bidir_end > bidir_start && q_pos >= bidir_start && q_pos < bidir_end && bidir_end > kp_end) {
        kp_end = bidir_end;
    }
    if (kp_end > kv_len) kp_end = kv_len;

    for (int kp = kp_start; kp < kp_end; ++kp) {
        int slot = (ring_mask > 0) ? (kp & ring_mask) : kp;
        size_t kv_off = static_cast<size_t>(slot) * kv_stride + static_cast<size_t>(kvh) * HEAD_DIM;
        const uint16_t* kp_ptr = k_cache + kv_off;
        const uint16_t* vp_ptr = v_cache + kv_off;

        float part = 0.0f;
        #pragma unroll
        for (int r = 0; r < kRegs; ++r) {
            part = fmaf(qv[r], d_bf16_to_f32(kp_ptr[lane + r * 64]), part);
        }
        float score = d_warp_sum64(part);

        float m_new = fmaxf(m_i, score);
        float alpha = (m_i <= -1e20f) ? 0.0f : d_fast_exp(m_i - m_new);
        float p = d_fast_exp(score - m_new);
        l_i = l_i * alpha + p;

        #pragma unroll
        for (int r = 0; r < kRegs; ++r) {
            ov[r] = fmaf(ov[r], alpha, p * d_bf16_to_f32(vp_ptr[lane + r * 64]));
        }
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint16_t* o_ptr = out + (static_cast<size_t>(m) * num_q_heads + qh) * HEAD_DIM;
    #pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        o_ptr[lane + r * 64] = d_f32_to_bf16_rne(ov[r] * inv_l);
    }
}

// LDS-tiled causal Flash-GQA Prefill for GQA=2 (4 M-positions x 2 Q heads = 8 queries sharing Bc=16 K/V rows in LDS, 0 scratch)
template <int HEAD_DIM>
__global__ __launch_bounds__(256, 2)
void k_gqa_prefill_tiled_bf16_t(const uint16_t* __restrict__ q,
                                const uint16_t* __restrict__ k_cache,
                                const uint16_t* __restrict__ v_cache,
                                uint16_t* __restrict__ out,
                                int M, int pos_start, int kv_len,
                                int num_q_heads, int num_kv_heads,
                                int window_size, int ring_mask, float attn_scale,
                                int bidir_start, int bidir_end)
{
    constexpr int kBc = 16;
    __shared__ uint16_t s_k[kBc * HEAD_DIM];
    __shared__ uint16_t s_v[kBc * HEAD_DIM];

    const int kvh = int(blockIdx.x);
    const int wid = int(threadIdx.x >> 6);
    const int lane = int(threadIdx.x & 63);
    const int m_base = int(blockIdx.y) * 4;
    const int m = m_base + wid;
    const int kv_stride = num_kv_heads * HEAD_DIM;

    const int qha = kvh * 2;
    const int qhb = qha + 1;
    const bool valid_m = (m < M);

    float q0a = 0.0f, q1a = 0.0f, q2a = 0.0f, q3a = 0.0f;
    float q0b = 0.0f, q1b = 0.0f, q2b = 0.0f, q3b = 0.0f;
    if (valid_m) {
        const uint16_t* qa = q + (static_cast<size_t>(m) * num_q_heads + qha) * HEAD_DIM;
        const uint16_t* qb = q + (static_cast<size_t>(m) * num_q_heads + qhb) * HEAD_DIM;
        q0a = d_bf16_to_f32(qa[lane]) * attn_scale;
        q1a = d_bf16_to_f32(qa[lane + 64]) * attn_scale;
        q0b = d_bf16_to_f32(qb[lane]) * attn_scale;
        q1b = d_bf16_to_f32(qb[lane + 64]) * attn_scale;
        if (HEAD_DIM == 256) {
            q2a = d_bf16_to_f32(qa[lane + 128]) * attn_scale;
            q3a = d_bf16_to_f32(qa[lane + 192]) * attn_scale;
            q2b = d_bf16_to_f32(qb[lane + 128]) * attn_scale;
            q3b = d_bf16_to_f32(qb[lane + 192]) * attn_scale;
        }
    }

    float o0a = 0.0f, o1a = 0.0f, o2a = 0.0f, o3a = 0.0f;
    float o0b = 0.0f, o1b = 0.0f, o2b = 0.0f, o3b = 0.0f;
    float ma = -1e30f, la = 0.0f;
    float mb = -1e30f, lb = 0.0f;

    const int q_pos = pos_start + m;
    int q_kp_start = 0;
    if (window_size > 0 && q_pos - window_size + 1 > 0) q_kp_start = q_pos - window_size + 1;
    int q_kp_end = q_pos + 1;
    if (bidir_end > bidir_start && q_pos >= bidir_start && q_pos < bidir_end && bidir_end > q_kp_end) {
        q_kp_end = bidir_end;
    }
    if (q_kp_end > kv_len) q_kp_end = kv_len;

    const int blk_first_pos = pos_start + m_base;
    int blk_kp_start = 0;
    if (window_size > 0 && blk_first_pos - window_size + 1 > 0) blk_kp_start = blk_first_pos - window_size + 1;
    int m_last = m_base + 3;
    if (m_last >= M) m_last = M - 1;
    const int blk_last_pos = pos_start + m_last;
    int blk_kp_end = blk_last_pos + 1;
    if (bidir_end > bidir_start && blk_last_pos >= bidir_start && blk_first_pos < bidir_end && bidir_end > blk_kp_end) {
        blk_kp_end = bidir_end;
    }
    if (blk_kp_end > kv_len) blk_kp_end = kv_len;

    for (int k_base = blk_kp_start; k_base < blk_kp_end; k_base += kBc) {
        const int rem = blk_kp_end - k_base;
        const int cnt = (rem > kBc) ? kBc : rem;

        for (int t = wid; t < cnt; t += 4) {
            const int kp = k_base + t;
            const int slot = (ring_mask > 0) ? (kp & ring_mask) : kp;
            const size_t kv_off = static_cast<size_t>(slot) * kv_stride + static_cast<size_t>(kvh) * HEAD_DIM;
            const uint16_t* kp_ptr = k_cache + kv_off;
            const uint16_t* vp_ptr = v_cache + kv_off;
            s_k[t * HEAD_DIM + lane]      = kp_ptr[lane];
            s_k[t * HEAD_DIM + lane + 64] = kp_ptr[lane + 64];
            s_v[t * HEAD_DIM + lane]      = vp_ptr[lane];
            s_v[t * HEAD_DIM + lane + 64] = vp_ptr[lane + 64];
            if (HEAD_DIM == 256) {
                s_k[t * HEAD_DIM + lane + 128] = kp_ptr[lane + 128];
                s_k[t * HEAD_DIM + lane + 192] = kp_ptr[lane + 192];
                s_v[t * HEAD_DIM + lane + 128] = vp_ptr[lane + 128];
                s_v[t * HEAD_DIM + lane + 192] = vp_ptr[lane + 192];
            }
        }
        __syncthreads();

        for (int t = 0; t < cnt; ++t) {
            const int kp = k_base + t;
            if (valid_m && kp >= q_kp_start && kp < q_kp_end) {
                const float k0 = d_bf16_to_f32(s_k[t * HEAD_DIM + lane]);
                const float k1 = d_bf16_to_f32(s_k[t * HEAD_DIM + lane + 64]);
                float parta = q0a * k0 + q1a * k1;
                float partb = q0b * k0 + q1b * k1;
                if (HEAD_DIM == 256) {
                    const float k2 = d_bf16_to_f32(s_k[t * HEAD_DIM + lane + 128]);
                    const float k3 = d_bf16_to_f32(s_k[t * HEAD_DIM + lane + 192]);
                    parta += q2a * k2 + q3a * k3;
                    partb += q2b * k2 + q3b * k3;
                }
                const float sa = d_warp_sum64(parta);
                const float sb = d_warp_sum64(partb);

                const float v0 = d_bf16_to_f32(s_v[t * HEAD_DIM + lane]);
                const float v1 = d_bf16_to_f32(s_v[t * HEAD_DIM + lane + 64]);

                const float mna = fmaxf(ma, sa);
                const float aa  = (ma <= -1e20f) ? 0.0f : d_fast_exp(ma - mna);
                const float pa  = d_fast_exp(sa - mna);
                la = la * aa + pa;
                o0a = o0a * aa + pa * v0;
                o1a = o1a * aa + pa * v1;

                const float mnb = fmaxf(mb, sb);
                const float ab  = (mb <= -1e20f) ? 0.0f : d_fast_exp(mb - mnb);
                const float pb  = d_fast_exp(sb - mnb);
                lb = lb * ab + pb;
                o0b = o0b * ab + pb * v0;
                o1b = o1b * ab + pb * v1;

                if (HEAD_DIM == 256) {
                    const float v2 = d_bf16_to_f32(s_v[t * HEAD_DIM + lane + 128]);
                    const float v3 = d_bf16_to_f32(s_v[t * HEAD_DIM + lane + 192]);
                    o2a = o2a * aa + pa * v2;
                    o3a = o3a * aa + pa * v3;
                    o2b = o2b * ab + pb * v2;
                    o3b = o3b * ab + pb * v3;
                }
                ma = mna;
                mb = mnb;
            }
        }
        __syncthreads();
    }

    if (valid_m) {
        const float inv_la = (la > 0.0f) ? (1.0f / la) : 0.0f;
        const float inv_lb = (lb > 0.0f) ? (1.0f / lb) : 0.0f;
        uint16_t* oa = out + (static_cast<size_t>(m) * num_q_heads + qha) * HEAD_DIM;
        uint16_t* ob = out + (static_cast<size_t>(m) * num_q_heads + qhb) * HEAD_DIM;
        oa[lane]      = d_f32_to_bf16_rne(o0a * inv_la);
        oa[lane + 64] = d_f32_to_bf16_rne(o1a * inv_la);
        ob[lane]      = d_f32_to_bf16_rne(o0b * inv_lb);
        ob[lane + 64] = d_f32_to_bf16_rne(o1b * inv_lb);
        if (HEAD_DIM == 256) {
            oa[lane + 128] = d_f32_to_bf16_rne(o2a * inv_la);
            oa[lane + 192] = d_f32_to_bf16_rne(o3a * inv_la);
            ob[lane + 128] = d_f32_to_bf16_rne(o2b * inv_lb);
            ob[lane + 192] = d_f32_to_bf16_rne(o3b * inv_lb);
        }
    }
}

template <int HEAD_DIM>
__global__ __launch_bounds__(64, 4)
void k_gqa_decode_splitk_bf16_t(const uint16_t* __restrict__ q,
                                const uint16_t* __restrict__ k_cache,
                                const uint16_t* __restrict__ v_cache,
                                float* __restrict__ partial_o,
                                float* __restrict__ partial_ml,
                                int pos_start, int kv_len,
                                int num_q_heads, int num_kv_heads,
                                float attn_scale, int num_splits,
                                int q_head_offset, int gqa_group)
{
    constexpr int kRegs = HEAD_DIM / 64;
    int split_idx = int(blockIdx.x);
    int qh        = int(blockIdx.y);
    int m         = int(blockIdx.z);
    int lane      = int(threadIdx.x);
    int q_pos     = pos_start + m;

    int gqa_ratio = (gqa_group > 0) ? gqa_group : (num_q_heads / num_kv_heads);
    int kvh = (q_head_offset + qh) / gqa_ratio;
    int kv_stride = num_kv_heads * HEAD_DIM;

    int kp_end = q_pos + 1;
    if (kp_end > kv_len) kp_end = kv_len;

    int chunk = (kp_end + num_splits - 1) / num_splits;
    int kp_start = split_idx * chunk;
    int kp_stop  = kp_start + chunk;
    if (kp_stop > kp_end) kp_stop = kp_end;

    size_t ml_idx = ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_idx) * 2;
    size_t po_off = ((static_cast<size_t>(m) * num_q_heads + qh) * num_splits + split_idx) * HEAD_DIM;

    if (kp_start >= kp_stop) {
        if (lane == 0) {
            partial_ml[ml_idx]     = -1e30f;
            partial_ml[ml_idx + 1] = 0.0f;
        }
        #pragma unroll
        for (int r = 0; r < kRegs; ++r) {
            partial_o[po_off + lane + r * 64] = 0.0f;
        }
        return;
    }

    const uint16_t* q_ptr = q + (static_cast<size_t>(m) * num_q_heads + qh) * HEAD_DIM;
    float qv[kRegs];
    float ov[kRegs];
    #pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        qv[r] = d_bf16_to_f32(q_ptr[lane + r * 64]) * attn_scale;
        ov[r] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int kp = kp_start; kp < kp_stop; ++kp) {
        size_t kv_off = static_cast<size_t>(kp) * kv_stride + static_cast<size_t>(kvh) * HEAD_DIM;
        const uint16_t* kp_ptr = k_cache + kv_off;
        const uint16_t* vp_ptr = v_cache + kv_off;

        float part = 0.0f;
        #pragma unroll
        for (int r = 0; r < kRegs; ++r) {
            part = fmaf(qv[r], d_bf16_to_f32(kp_ptr[lane + r * 64]), part);
        }
        float score = d_warp_sum64(part);

        float m_new = fmaxf(m_i, score);
        float alpha = (m_i <= -1e20f) ? 0.0f : d_fast_exp(m_i - m_new);
        float p = d_fast_exp(score - m_new);
        l_i = l_i * alpha + p;

        #pragma unroll
        for (int r = 0; r < kRegs; ++r) {
            ov[r] = fmaf(ov[r], alpha, p * d_bf16_to_f32(vp_ptr[lane + r * 64]));
        }
        m_i = m_new;
    }

    if (lane == 0) {
        partial_ml[ml_idx]     = m_i;
        partial_ml[ml_idx + 1] = l_i;
    }
    #pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        partial_o[po_off + lane + r * 64] = ov[r];
    }
}

template <int HEAD_DIM>
__global__ __launch_bounds__(64)
void k_gqa_splitk_reduce_bf16_t(const float* __restrict__ partial_o,
                                const float* __restrict__ partial_ml,
                                uint16_t* __restrict__ out,
                                int num_q_heads, int num_splits)
{
    constexpr int kRegs = HEAD_DIM / 64;
    int qh = int(blockIdx.x);
    int m  = int(blockIdx.y);
    int lane = int(threadIdx.x);

    size_t base_s = (static_cast<size_t>(m) * num_q_heads + qh) * num_splits;

    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        float ms = partial_ml[(base_s + s) * 2];
        m_max = fmaxf(m_max, ms);
    }

    float l_sum = 0.0f;
    float ov[kRegs];
    #pragma unroll
    for (int r = 0; r < kRegs; ++r) ov[r] = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ms = partial_ml[(base_s + s) * 2];
        float ls = partial_ml[(base_s + s) * 2 + 1];
        if (ls <= 0.0f) continue;
        float w = d_fast_exp(ms - m_max);
        l_sum += ls * w;
        size_t po_off = (base_s + s) * HEAD_DIM;
        #pragma unroll
        for (int r = 0; r < kRegs; ++r) {
            ov[r] = fmaf(partial_o[po_off + lane + r * 64], w, ov[r]);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint16_t* o_ptr = out + (static_cast<size_t>(m) * num_q_heads + qh) * HEAD_DIM;
    #pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        o_ptr[lane + r * 64] = d_f32_to_bf16_rne(ov[r] * inv_l);
    }
}

// ---------- GeGLU Tanh, GEMV, LM Head, Argmax, and v_dot2_f32_f16 ----------

__global__ __launch_bounds__(256)
void k_geglu_tanh_bf16(const uint16_t* __restrict__ gate,
                       const uint16_t* __restrict__ up,
                       uint16_t* __restrict__ out,
                       int64_t n)
{
    int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        float g = d_bf16_to_f32(gate[idx]);
        float u = d_bf16_to_f32(up[idx]);
        // gelu_pytorch_tanh: 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3)))
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        float t = kSqrt2OverPi * (g + 0.044715f * g * g * g);
        float gelu = 0.5f * g * (1.0f + d_fast_tanh(t));
        out[idx] = d_f32_to_bf16_rne(gelu * u);
    }
}

// Fast BF16 GEMV for M=1..8 (4 warps per block = 4 output rows per block, uint4 vectorized when K%8==0, 0 stack scratch)
__global__ __launch_bounds__(256, 4)
void k_bf16_gemv_m(const uint16_t* __restrict__ x,
                   const uint16_t* __restrict__ w,
                   uint16_t* __restrict__ y,
                   int M, int N, int K, float alpha, int accumulate)
{
    int wid  = int(threadIdx.x >> 6);
    int lane = int(threadIdx.x & 63);
    int row  = int(blockIdx.x) * 4 + wid;
    if (row >= N) return;

    const uint16_t* wr = w + static_cast<size_t>(row) * K;
    const bool vec8 = ((K & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x)  & 15u) == 0u);

    if (M == 1) {
        float a0 = 0.0f;
        if (vec8) {
            const int k8 = K >> 3;
            const uint4* w4 = reinterpret_cast<const uint4*>(wr);
            const uint4* x4 = reinterpret_cast<const uint4*>(x);
            for (int c = lane; c < k8; c += 64) {
                const uint4 ww = w4[c];
                const uint4 xx = x4[c];
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.x & 0xFFFFu)), d_bf16_to_f32(uint16_t(xx.x & 0xFFFFu)), a0);
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.x >> 16)),    d_bf16_to_f32(uint16_t(xx.x >> 16)),    a0);
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.y & 0xFFFFu)), d_bf16_to_f32(uint16_t(xx.y & 0xFFFFu)), a0);
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.y >> 16)),    d_bf16_to_f32(uint16_t(xx.y >> 16)),    a0);
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.z & 0xFFFFu)), d_bf16_to_f32(uint16_t(xx.z & 0xFFFFu)), a0);
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.z >> 16)),    d_bf16_to_f32(uint16_t(xx.z >> 16)),    a0);
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.w & 0xFFFFu)), d_bf16_to_f32(uint16_t(xx.w & 0xFFFFu)), a0);
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.w >> 16)),    d_bf16_to_f32(uint16_t(xx.w >> 16)),    a0);
            }
        } else {
            for (int col = lane; col < K; col += 64) {
                a0 = fmaf(d_bf16_to_f32(wr[col]), d_bf16_to_f32(x[col]), a0);
            }
        }
        a0 = d_warp_sum64(a0) * alpha;
        if (lane == 0) {
            float s = accumulate ? (d_bf16_to_f32(y[row]) + a0) : a0;
            y[row] = d_f32_to_bf16_rne(s);
        }
        return;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int col = lane; col < K; col += 64) {
        float wv = d_bf16_to_f32(wr[col]);
        if (M > 0) a0 += wv * d_bf16_to_f32(x[0 * K + col]);
        if (M > 1) a1 += wv * d_bf16_to_f32(x[1 * K + col]);
        if (M > 2) a2 += wv * d_bf16_to_f32(x[2 * K + col]);
        if (M > 3) a3 += wv * d_bf16_to_f32(x[3 * K + col]);
        if (M > 4) a4 += wv * d_bf16_to_f32(x[4 * K + col]);
        if (M > 5) a5 += wv * d_bf16_to_f32(x[5 * K + col]);
        if (M > 6) a6 += wv * d_bf16_to_f32(x[6 * K + col]);
        if (M > 7) a7 += wv * d_bf16_to_f32(x[7 * K + col]);
    }

    if (M > 0) a0 = d_warp_sum64(a0) * alpha;
    if (M > 1) a1 = d_warp_sum64(a1) * alpha;
    if (M > 2) a2 = d_warp_sum64(a2) * alpha;
    if (M > 3) a3 = d_warp_sum64(a3) * alpha;
    if (M > 4) a4 = d_warp_sum64(a4) * alpha;
    if (M > 5) a5 = d_warp_sum64(a5) * alpha;
    if (M > 6) a6 = d_warp_sum64(a6) * alpha;
    if (M > 7) a7 = d_warp_sum64(a7) * alpha;

    if (lane == 0) {
        if (M > 0) { float s = accumulate ? (d_bf16_to_f32(y[0 * N + row]) + a0) : a0; y[0 * N + row] = d_f32_to_bf16_rne(s); }
        if (M > 1) { float s = accumulate ? (d_bf16_to_f32(y[1 * N + row]) + a1) : a1; y[1 * N + row] = d_f32_to_bf16_rne(s); }
        if (M > 2) { float s = accumulate ? (d_bf16_to_f32(y[2 * N + row]) + a2) : a2; y[2 * N + row] = d_f32_to_bf16_rne(s); }
        if (M > 3) { float s = accumulate ? (d_bf16_to_f32(y[3 * N + row]) + a3) : a3; y[3 * N + row] = d_f32_to_bf16_rne(s); }
        if (M > 4) { float s = accumulate ? (d_bf16_to_f32(y[4 * N + row]) + a4) : a4; y[4 * N + row] = d_f32_to_bf16_rne(s); }
        if (M > 5) { float s = accumulate ? (d_bf16_to_f32(y[5 * N + row]) + a5) : a5; y[5 * N + row] = d_f32_to_bf16_rne(s); }
        if (M > 6) { float s = accumulate ? (d_bf16_to_f32(y[6 * N + row]) + a6) : a6; y[6 * N + row] = d_f32_to_bf16_rne(s); }
        if (M > 7) { float s = accumulate ? (d_bf16_to_f32(y[7 * N + row]) + a7) : a7; y[7 * N + row] = d_f32_to_bf16_rne(s); }
    }
}

// Fast BF16 GEMV -> FP32 output for M=1..4 (preserves full FP32 accumulation into AllReduce/RMSNorm)
__global__ __launch_bounds__(256, 4)
void k_bf16_gemv_m_f32(const uint16_t* __restrict__ x,
                       const uint16_t* __restrict__ w,
                       float* __restrict__ y_f32,
                       int M, int N, int K, float alpha)
{
    int wid  = int(threadIdx.x >> 6);
    int lane = int(threadIdx.x & 63);
    int row  = int(blockIdx.x) * 4 + wid;
    if (row >= N) return;

    const uint16_t* wr = w + static_cast<size_t>(row) * K;
    const bool vec8 = ((K & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x)  & 15u) == 0u);

    if (M == 1) {
        float a0 = 0.0f;
        if (vec8) {
            const int k8 = K >> 3;
            const uint4* w4 = reinterpret_cast<const uint4*>(wr);
            const uint4* x4 = reinterpret_cast<const uint4*>(x);
            for (int c = lane; c < k8; c += 64) {
                const uint4 ww = w4[c];
                const uint4 xx = x4[c];
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.x & 0xFFFFu)), d_bf16_to_f32(uint16_t(xx.x & 0xFFFFu)), a0);
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.x >> 16)),    d_bf16_to_f32(uint16_t(xx.x >> 16)),    a0);
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.y & 0xFFFFu)), d_bf16_to_f32(uint16_t(xx.y & 0xFFFFu)), a0);
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.y >> 16)),    d_bf16_to_f32(uint16_t(xx.y >> 16)),    a0);
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.z & 0xFFFFu)), d_bf16_to_f32(uint16_t(xx.z & 0xFFFFu)), a0);
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.z >> 16)),    d_bf16_to_f32(uint16_t(xx.z >> 16)),    a0);
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.w & 0xFFFFu)), d_bf16_to_f32(uint16_t(xx.w & 0xFFFFu)), a0);
                a0 = fmaf(d_bf16_to_f32(uint16_t(ww.w >> 16)),    d_bf16_to_f32(uint16_t(xx.w >> 16)),    a0);
            }
        } else {
            for (int col = lane; col < K; col += 64) {
                a0 = fmaf(d_bf16_to_f32(wr[col]), d_bf16_to_f32(x[col]), a0);
            }
        }
        a0 = d_warp_sum64(a0) * alpha;
        if (lane == 0) y_f32[row] = a0;
        return;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int col = lane; col < K; col += 64) {
        float wv = d_bf16_to_f32(wr[col]);
        if (M > 0) a0 += wv * d_bf16_to_f32(x[0 * K + col]);
        if (M > 1) a1 += wv * d_bf16_to_f32(x[1 * K + col]);
        if (M > 2) a2 += wv * d_bf16_to_f32(x[2 * K + col]);
        if (M > 3) a3 += wv * d_bf16_to_f32(x[3 * K + col]);
    }
    if (M > 0) a0 = d_warp_sum64(a0) * alpha;
    if (M > 1) a1 = d_warp_sum64(a1) * alpha;
    if (M > 2) a2 = d_warp_sum64(a2) * alpha;
    if (M > 3) a3 = d_warp_sum64(a3) * alpha;
    if (lane == 0) {
        if (M > 0) y_f32[0 * N + row] = a0;
        if (M > 1) y_f32[1 * N + row] = a1;
        if (M > 2) y_f32[2 * N + row] = a2;
        if (M > 3) y_f32[3 * N + row] = a3;
    }
}

// Native gfx906 v_dot2_f32_f16 GEMV kernel (pairs 2 FP16 elements per cycle)
__global__ __launch_bounds__(256, 4)
void k_fp16_gemv_fdot2(const uint16_t* __restrict__ x_f16,
                       const uint16_t* __restrict__ w_f16,
                       uint16_t* __restrict__ y_bf16,
                       int M, int N, int K, float alpha, int accumulate)
{
    int wid  = int(threadIdx.x >> 6);
    int lane = int(threadIdx.x & 63);
    int row  = int(blockIdx.x) * 4 + wid;
    if (row >= N) return;

    const half2* wr2 = reinterpret_cast<const half2*>(w_f16 + static_cast<size_t>(row) * K);
    const int k2 = K >> 1;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int col2 = lane; col2 < k2; col2 += 64) {
        half2 wv = wr2[col2];
        if (M > 0) {
            half2 xv = reinterpret_cast<const half2*>(x_f16 + static_cast<size_t>(0) * K)[col2];
            a0 = __builtin_amdgcn_fdot2(wv, xv, a0, false);
        }
        if (M > 1) {
            half2 xv = reinterpret_cast<const half2*>(x_f16 + static_cast<size_t>(1) * K)[col2];
            a1 = __builtin_amdgcn_fdot2(wv, xv, a1, false);
        }
        if (M > 2) {
            half2 xv = reinterpret_cast<const half2*>(x_f16 + static_cast<size_t>(2) * K)[col2];
            a2 = __builtin_amdgcn_fdot2(wv, xv, a2, false);
        }
        if (M > 3) {
            half2 xv = reinterpret_cast<const half2*>(x_f16 + static_cast<size_t>(3) * K)[col2];
            a3 = __builtin_amdgcn_fdot2(wv, xv, a3, false);
        }
    }

    if (M > 0) a0 = d_warp_sum64(a0) * alpha;
    if (M > 1) a1 = d_warp_sum64(a1) * alpha;
    if (M > 2) a2 = d_warp_sum64(a2) * alpha;
    if (M > 3) a3 = d_warp_sum64(a3) * alpha;

    if (lane == 0) {
        if (M > 0) { float s = accumulate ? (d_bf16_to_f32(y_bf16[0 * N + row]) + a0) : a0; y_bf16[0 * N + row] = d_f32_to_bf16_rne(s); }
        if (M > 1) { float s = accumulate ? (d_bf16_to_f32(y_bf16[1 * N + row]) + a1) : a1; y_bf16[1 * N + row] = d_f32_to_bf16_rne(s); }
        if (M > 2) { float s = accumulate ? (d_bf16_to_f32(y_bf16[2 * N + row]) + a2) : a2; y_bf16[2 * N + row] = d_f32_to_bf16_rne(s); }
        if (M > 3) { float s = accumulate ? (d_bf16_to_f32(y_bf16[3 * N + row]) + a3) : a3; y_bf16[3 * N + row] = d_f32_to_bf16_rne(s); }
    }
}

__global__ __launch_bounds__(256, 4)
void k_bf16_lmhead_f32(const uint16_t* __restrict__ x,
                       const uint16_t* __restrict__ w,
                       float* __restrict__ logits_f32,
                       int M, int vocab, int K, float softcap)
{
    int wid  = int(threadIdx.x >> 6);
    int lane = int(threadIdx.x & 63);
    int row  = int(blockIdx.x) * 4 + wid;
    if (row >= vocab) return;

    const uint16_t* wr = w + static_cast<size_t>(row) * K;
    const bool vec8 = ((K & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x)  & 15u) == 0u);
    if (M == 1 && vec8) {
        float a0 = 0.0f;
        const int k8 = K >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(wr);
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        for (int c = lane; c < k8; c += 64) {
            const uint4 ww = w4[c];
            const uint4 xx = x4[c];
            a0 = fmaf(d_bf16_to_f32(uint16_t(ww.x & 0xFFFFu)), d_bf16_to_f32(uint16_t(xx.x & 0xFFFFu)), a0);
            a0 = fmaf(d_bf16_to_f32(uint16_t(ww.x >> 16)),    d_bf16_to_f32(uint16_t(xx.x >> 16)),    a0);
            a0 = fmaf(d_bf16_to_f32(uint16_t(ww.y & 0xFFFFu)), d_bf16_to_f32(uint16_t(xx.y & 0xFFFFu)), a0);
            a0 = fmaf(d_bf16_to_f32(uint16_t(ww.y >> 16)),    d_bf16_to_f32(uint16_t(xx.y >> 16)),    a0);
            a0 = fmaf(d_bf16_to_f32(uint16_t(ww.z & 0xFFFFu)), d_bf16_to_f32(uint16_t(xx.z & 0xFFFFu)), a0);
            a0 = fmaf(d_bf16_to_f32(uint16_t(ww.z >> 16)),    d_bf16_to_f32(uint16_t(xx.z >> 16)),    a0);
            a0 = fmaf(d_bf16_to_f32(uint16_t(ww.w & 0xFFFFu)), d_bf16_to_f32(uint16_t(xx.w & 0xFFFFu)), a0);
            a0 = fmaf(d_bf16_to_f32(uint16_t(ww.w >> 16)),    d_bf16_to_f32(uint16_t(xx.w >> 16)),    a0);
        }
        a0 = d_warp_sum64(a0);
        if (lane == 0) {
            logits_f32[row] = (softcap > 0.0f) ? (softcap * d_fast_tanh(a0 / softcap)) : a0;
        }
        return;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int col = lane; col < K; col += 64) {
        float wv = d_bf16_to_f32(wr[col]);
        if (M > 0) a0 += wv * d_bf16_to_f32(x[0 * K + col]);
        if (M > 1) a1 += wv * d_bf16_to_f32(x[1 * K + col]);
        if (M > 2) a2 += wv * d_bf16_to_f32(x[2 * K + col]);
        if (M > 3) a3 += wv * d_bf16_to_f32(x[3 * K + col]);
    }
    if (M > 0) a0 = d_warp_sum64(a0);
    if (M > 1) a1 = d_warp_sum64(a1);
    if (M > 2) a2 = d_warp_sum64(a2);
    if (M > 3) a3 = d_warp_sum64(a3);
    if (lane == 0) {
        if (M > 0) logits_f32[0 * vocab + row] = (softcap > 0.0f) ? (softcap * d_fast_tanh(a0 / softcap)) : a0;
        if (M > 1) logits_f32[1 * vocab + row] = (softcap > 0.0f) ? (softcap * d_fast_tanh(a1 / softcap)) : a1;
        if (M > 2) logits_f32[2 * vocab + row] = (softcap > 0.0f) ? (softcap * d_fast_tanh(a2 / softcap)) : a2;
        if (M > 3) logits_f32[3 * vocab + row] = (softcap > 0.0f) ? (softcap * d_fast_tanh(a3 / softcap)) : a3;
    }
}

__global__ __launch_bounds__(256)
void k_argmax_f32(const float* __restrict__ logits_f32, int32_t* __restrict__ out_ids, int vocab)
{
    int m = int(blockIdx.x);
    const float* row = logits_f32 + static_cast<size_t>(m) * vocab;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = int(threadIdx.x); i < vocab; i += 256) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (int(threadIdx.x) < stride) {
            float ov = s_val[threadIdx.x + stride];
            int32_t oi = s_idx[threadIdx.x + stride];
            if (ov > s_val[threadIdx.x] || (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = ov;
                s_idx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_ids[m] = s_idx[0];
    }
}

// ---------- Gemma4ViT Vision Encoder Kernels (FP32, 0 stack scratch) ----------

__global__ __launch_bounds__(256)
void k_vit_add_bias_pos_f32(float* __restrict__ x,
                            const float* __restrict__ bias,
                            const float* __restrict__ pos_emb,
                            int dim)
{
    int r = int(blockIdx.x);
    float* row = x + static_cast<size_t>(r) * dim;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float v = row[d];
        if (bias != nullptr) v += bias[d];
        if (pos_emb != nullptr) v += pos_emb[static_cast<size_t>(r) * dim + d];
        row[d] = v;
    }
}

__global__ __launch_bounds__(256)
void k_vit_layernorm_f32(const float* __restrict__ x,
                         const float* __restrict__ w,
                         const float* __restrict__ b,
                         float* __restrict__ out,
                         int dim, float eps)
{
    int r = int(blockIdx.x);
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* outr = out + static_cast<size_t>(r) * dim;

    float sum = 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        sum += xr[d];
    }
    float mean = d_block_sum256(sum) / float(dim);

    float var = 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float diff = xr[d] - mean;
        var += diff * diff;
    }
    float inv_std = rsqrtf(d_block_sum256(var) / float(dim) + eps);

    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float norm = (xr[d] - mean) * inv_std;
        float ww = (w != nullptr) ? w[d] : 1.0f;
        float bb = (b != nullptr) ? b[d] : 0.0f;
        outr[d] = norm * ww + bb;
    }
}

__global__ __launch_bounds__(256)
void k_vit_add_f32(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

__global__ __launch_bounds__(256)
void k_vit_gelu_tanh_f32(float* __restrict__ x, int64_t n) {
    int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        float g = x[idx];
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        float t = kSqrt2OverPi * (g + 0.044715f * g * g * g);
        x[idx] = 0.5f * g * (1.0f + d_fast_tanh(t));
    }
}

// LDS-tiled non-causal full ViT FlashAttention for head_dim <= 128 (Gemma4ViT head_dim=72, 16 heads, 0 scratch)
__global__ __launch_bounds__(256, 2)
void k_vit_attn_f32(const float* __restrict__ q,
                    const float* __restrict__ k,
                    const float* __restrict__ v,
                    float* __restrict__ out,
                    int seq_len, int num_heads, int head_dim, float scale)
{
    constexpr int kBc = 16;
    __shared__ float s_k[kBc * 128];
    __shared__ float s_v[kBc * 128];

    const int h = int(blockIdx.x);
    const int wid = int(threadIdx.x >> 6);
    const int lane = int(threadIdx.x & 63);
    const int row_stride = num_heads * head_dim;

    const int qia = int(blockIdx.y) * 8 + wid * 2;
    const int qib = qia + 1;

    float q0a = 0.0f, q1a = 0.0f;
    float q0b = 0.0f, q1b = 0.0f;
    if (qia < seq_len) {
        const float* qp = q + static_cast<size_t>(qia) * row_stride + static_cast<size_t>(h) * head_dim;
        if (lane < head_dim) q0a = qp[lane] * scale;
        if (lane + 64 < head_dim) q1a = qp[lane + 64] * scale;
    }
    if (qib < seq_len) {
        const float* qp = q + static_cast<size_t>(qib) * row_stride + static_cast<size_t>(h) * head_dim;
        if (lane < head_dim) q0b = qp[lane] * scale;
        if (lane + 64 < head_dim) q1b = qp[lane + 64] * scale;
    }

    float o0a = 0.0f, o1a = 0.0f, ma = -1e30f, la = 0.0f;
    float o0b = 0.0f, o1b = 0.0f, mb = -1e30f, lb = 0.0f;

    for (int k_base = 0; k_base < seq_len; k_base += kBc) {
        const int rem = seq_len - k_base;
        const int cnt = (rem > kBc) ? kBc : rem;

        for (int t = wid; t < cnt; t += 4) {
            const size_t kv_off = static_cast<size_t>(k_base + t) * row_stride + static_cast<size_t>(h) * head_dim;
            const float* kp = k + kv_off;
            const float* vp = v + kv_off;
            s_k[t * 128 + lane] = (lane < head_dim) ? kp[lane] : 0.0f;
            s_k[t * 128 + lane + 64] = (lane + 64 < head_dim) ? kp[lane + 64] : 0.0f;
            s_v[t * 128 + lane] = (lane < head_dim) ? vp[lane] : 0.0f;
            s_v[t * 128 + lane + 64] = (lane + 64 < head_dim) ? vp[lane + 64] : 0.0f;
        }
        __syncthreads();

        for (int t = 0; t < cnt; ++t) {
            const float k0 = s_k[t * 128 + lane];
            const float k1 = s_k[t * 128 + lane + 64];
            const float v0 = s_v[t * 128 + lane];
            const float v1 = s_v[t * 128 + lane + 64];

            const float sa = d_warp_sum64(q0a * k0 + q1a * k1);
            const float sb = d_warp_sum64(q0b * k0 + q1b * k1);

            const float mna = fmaxf(ma, sa);
            const float aa  = (ma <= -1e20f) ? 0.0f : d_fast_exp(ma - mna);
            const float pa  = d_fast_exp(sa - mna);
            la  = la * aa + pa;
            o0a = o0a * aa + pa * v0;
            o1a = o1a * aa + pa * v1;
            ma  = mna;

            const float mnb = fmaxf(mb, sb);
            const float ab  = (mb <= -1e20f) ? 0.0f : d_fast_exp(mb - mnb);
            const float pb  = d_fast_exp(sb - mnb);
            lb  = lb * ab + pb;
            o0b = o0b * ab + pb * v0;
            o1b = o1b * ab + pb * v1;
            mb  = mnb;
        }
        __syncthreads();
    }

    if (qia < seq_len) {
        const float inv_la = (la > 0.0f) ? (1.0f / la) : 0.0f;
        float* op = out + static_cast<size_t>(qia) * row_stride + static_cast<size_t>(h) * head_dim;
        if (lane < head_dim) op[lane] = o0a * inv_la;
        if (lane + 64 < head_dim) op[lane + 64] = o1a * inv_la;
    }
    if (qib < seq_len) {
        const float inv_lb = (lb > 0.0f) ? (1.0f / lb) : 0.0f;
        float* op = out + static_cast<size_t>(qib) * row_stride + static_cast<size_t>(h) * head_dim;
        if (lane < head_dim) op[lane] = o0b * inv_lb;
        if (lane + 64 < head_dim) op[lane + 64] = o1b * inv_lb;
    }
}

// 4x4 spatial AvgPool + Gemma3 (1 + w) RMSNorm (`mm_soft_emb_norm`)
__global__ __launch_bounds__(256)
void k_vit_avgpool4x4_rmsnorm_f32(const float* __restrict__ x_in,
                                  const uint16_t* __restrict__ soft_emb_norm_w,
                                  float* __restrict__ out,
                                  int grid_in, int pool_k, int dim, float eps)
{
    int grid_out = grid_in / pool_k;
    int out_idx  = int(blockIdx.x);
    int oy = out_idx / grid_out;
    int ox = out_idx % grid_out;
    float inv_area = 1.0f / float(pool_k * pool_k);

    float* outr = out + static_cast<size_t>(out_idx) * dim;
    float ss = 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float acc = 0.0f;
        for (int dy = 0; dy < pool_k; ++dy) {
            int iy = oy * pool_k + dy;
            for (int dx = 0; dx < pool_k; ++dx) {
                int ix = ox * pool_k + dx;
                acc += x_in[(static_cast<size_t>(iy) * grid_in + ix) * dim + d];
            }
        }
        float val = acc * inv_area;
        outr[d] = val;
        ss += val * val;
    }
    ss = d_block_sum256(ss);
    float inv_rms = rsqrtf(ss / float(dim) + eps);
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float s = 1.0f + d_bf16_to_f32(soft_emb_norm_w[d]);
        outr[d] = outr[d] * inv_rms * s;
    }
}

// Fused (1+w) Peri-LN + single-pass 7-stage WHT128(x) in 21.0 KiB LDS (s_x[5376], zero scratch)
__global__ __launch_bounds__(256, 4)
void k_rmsnorm_wht128_lds_f32(const float* __restrict__ x,
                              const uint16_t* __restrict__ w,
                              uint16_t* __restrict__ out_bf16,
                              uint16_t* __restrict__ out_wht_f16,
                              uint64_t sign_lo,
                              uint64_t sign_hi,
                              int dim,
                              float eps,
                              int unit_offset)
{
    __shared__ float s_x[5376]; // 21,504 B = 21.0 KiB LDS (MedGemma27bMi50LdsBudget::kXRotFp32Bytes)
    const int r = int(blockIdx.x);
    const float* xr = x + static_cast<size_t>(r) * dim;

    float ss = 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float v = xr[d];
        ss += v * v;
    }
    ss = d_block_sum256(ss);
    const float inv = rsqrtf(ss / float(dim) + eps);
    const float bias = unit_offset ? 1.0f : 0.0f;

    uint16_t* out_b = out_bf16 ? (out_bf16 + static_cast<size_t>(r) * dim) : nullptr;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float v = xr[d] * inv;
        if (w != nullptr) v *= (bias + d_bf16_to_f32(w[d]));
        if (out_b != nullptr) out_b[d] = d_f32_to_bf16_rne(v);
        const uint32_t lane128 = static_cast<uint32_t>(d) & 127u;
        const uint64_t mask = (lane128 < 64u) ? sign_lo : sign_hi;
        if ((mask >> (lane128 & 63u)) & 1ULL) v = -v;
        s_x[d] = v;
    }
    __syncthreads();

    if (out_wht_f16 != nullptr) {
        uint16_t* out_h = out_wht_f16 + static_cast<size_t>(r) * dim;
        const int wid = int(threadIdx.x >> 6);
        const int lane = int(threadIdx.x & 63);
        const int nblk = dim >> 7;
        constexpr float kInvSqrt128 = 0.08838834764831845f;

        for (int blk = wid; blk < nblk; blk += 4) {
            const int off = blk << 7;
            float a = s_x[off + lane];
            float b = s_x[off + lane + 64];

            // Stage len=64 in-register across (a, b), then stages 32..1 via Wave64 __shfl_xor
            float u = a + b;
            float v = a - b;
            a = u;
            b = v;
            for (int len = 32; len >= 1; len >>= 1) {
                float pa = __shfl_xor(a, len, 64);
                float pb = __shfl_xor(b, len, 64);
                a = (lane & len) ? (pa - a) : (a + pa);
                b = (lane & len) ? (pb - b) : (b + pb);
            }
            a *= kInvSqrt128;
            b *= kInvSqrt128;

            __fp16 ha = static_cast<__fp16>(a);
            __fp16 hb = static_cast<__fp16>(b);
            uint16_t ba = 0, bb = 0;
            __builtin_memcpy(&ba, &ha, 2);
            __builtin_memcpy(&bb, &hb, 2);
            out_h[off + lane] = ba;
            out_h[off + lane + 64] = bb;
        }
    }
}

// Double-buffered 32.0 KiB LDS sliding-ring GQA kernel for D=128 (2 FP32 VGPRs/lane for Q and O_acc)
__global__ __launch_bounds__(128, 2)
void k_gqa_decode_ring_lds_bf16_d128(const uint16_t* __restrict__ q,
                                     const uint16_t* __restrict__ k_ring,
                                     const uint16_t* __restrict__ v_ring,
                                     uint16_t* __restrict__ out,
                                     int pos_start, int kv_len,
                                     int num_q_heads, int num_kv_heads,
                                     int window_size, int ring_mask, float attn_scale)
{
    // 2 * 64 * 128 * 2 B = 32,768 B (32.0 KiB double-buffered K/V tile in LDS)
    __shared__ uint16_t s_kv[2][64 * 128];

    const int kvh = int(blockIdx.x);
    const int m   = int(blockIdx.y);
    const int wid = int(threadIdx.x >> 6); // 0 or 1 (2 Q heads per KV head in MedGemma 27B)
    const int lane = int(threadIdx.x & 63);
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int qh = kvh * gqa_ratio + wid;
    const int kv_stride = num_kv_heads * 128;
    const int q_pos = pos_start + m;

    const bool active_q = (wid < gqa_ratio && qh < num_q_heads);
    float q0 = 0.0f, q1 = 0.0f;
    if (active_q) {
        const uint16_t* q_ptr = q + (static_cast<size_t>(m) * num_q_heads + qh) * 128;
        q0 = d_bf16_to_f32(q_ptr[lane]) * attn_scale;
        q1 = d_bf16_to_f32(q_ptr[lane + 64]) * attn_scale;
    }

    float o0 = 0.0f, o1 = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;

    int kp_start = 0;
    if (window_size > 0 && q_pos - window_size + 1 > 0) kp_start = q_pos - window_size + 1;
    int kp_end = q_pos + 1;
    if (kp_end > kv_len) kp_end = kv_len;

    const int total_k = kp_end - kp_start;
    if (total_k <= 0) {
        if (active_q) {
            uint16_t* o_ptr = out + (static_cast<size_t>(m) * num_q_heads + qh) * 128;
            o_ptr[lane] = 0;
            o_ptr[lane + 64] = 0;
        }
        return;
    }

    auto load_tile = [&](int buf, int base_kp, int cnt) {
        // 32 K rows in first half of s_kv[buf], 32 V rows in second half of s_kv[buf]
        const int tid = int(threadIdx.x); // 0..127 -> 1 row/iter
        for (int t = 0; t < cnt; ++t) {
            const int slot = (ring_mask > 0) ? ((base_kp + t) & ring_mask) : (base_kp + t);
            const size_t kv_off = static_cast<size_t>(slot) * kv_stride + static_cast<size_t>(kvh) * 128;
            s_kv[buf][t * 128 + tid] = k_ring[kv_off + tid];
            s_kv[buf][(32 + t) * 128 + tid] = v_ring[kv_off + tid];
        }
    };

    int cur_buf = 0;
    int cur_cnt = (total_k > 32) ? 32 : total_k;
    load_tile(cur_buf, kp_start, cur_cnt);
    __syncthreads();

    for (int off = 0; off < total_k; off += 32) {
        const int cnt = ((total_k - off) > 32) ? 32 : (total_k - off);
        for (int t = 0; t < cnt; ++t) {
            const uint16_t* kp = &s_kv[cur_buf][t * 128];
            const uint16_t* vp = &s_kv[cur_buf][(32 + t) * 128];
            float k0 = d_bf16_to_f32(kp[lane]);
            float k1 = d_bf16_to_f32(kp[lane + 64]);
            float score = d_warp_sum64(q0 * k0 + q1 * k1);

            float m_new = fmaxf(m_i, score);
            float alpha = (m_i <= -1e20f) ? 0.0f : d_fast_exp(m_i - m_new);
            float p = d_fast_exp(score - m_new);
            l_i = l_i * alpha + p;

            float v0 = d_bf16_to_f32(vp[lane]);
            float v1 = d_bf16_to_f32(vp[lane + 64]);
            o0 = o0 * alpha + p * v0;
            o1 = o1 * alpha + p * v1;
            m_i = m_new;
        }
        const int next_off = off + 32;
        if (next_off < total_k) {
            const int nxt_buf = cur_buf ^ 1;
            const int nxt_cnt = ((total_k - next_off) > 32) ? 32 : (total_k - next_off);
            load_tile(nxt_buf, kp_start + next_off, nxt_cnt);
            __syncthreads();
            cur_buf = nxt_buf;
        }
    }

    if (active_q) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        uint16_t* o_ptr = out + (static_cast<size_t>(m) * num_q_heads + qh) * 128;
        o_ptr[lane]      = d_f32_to_bf16_rne(o0 * inv_l);
        o_ptr[lane + 64] = d_f32_to_bf16_rne(o1 * inv_l);
    }
}

// ---------- Gemma 4 Vision, PLE, Router Top-K, and 60-CU MoE M=1 Decode Kernels (0 scratch) ----------

__global__ __launch_bounds__(256)
void k_add_bf16(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, int64_t n) {
    const int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) dst[idx] = d_f32_to_bf16_rne(d_bf16_to_f32(dst[idx]) + d_bf16_to_f32(src[idx]));
}

__global__ __launch_bounds__(256)
void k_vit_mul_f32(float* __restrict__ dst, const float* __restrict__ up, int64_t n) {
    const int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) dst[idx] *= up[idx];
}

__global__ __launch_bounds__(256)
void k_vit_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w,
                       float* __restrict__ out, int dim, float eps) {
    const int r = int(blockIdx.x);
    const float* xr = x + static_cast<size_t>(r) * dim;
    float* outr = out + static_cast<size_t>(r) * dim;
    float ss = 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        const float v = xr[d];
        ss = fmaf(v, v, ss);
    }
    ss = d_block_sum256(ss);
    const float inv = rsqrtf(ss / float(dim) + eps);
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float v = xr[d] * inv;
        if (w != nullptr) v *= w[d];
        outr[d] = v;
    }
}

__global__ __launch_bounds__(64)
void k_vit_head_rmsnorm_f32(float* __restrict__ x, const float* __restrict__ w,
                            int num_heads, int head_dim, float eps) {
    const int h = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int lid = int(threadIdx.x);
    float* hp = x + (static_cast<size_t>(t) * num_heads + h) * head_dim;
    float ss = 0.0f;
    for (int d = lid; d < head_dim; d += 64) {
        const float v = hp[d];
        ss = fmaf(v, v, ss);
    }
    ss = d_warp_sum64(ss);
    const float inv = rsqrtf(ss / float(head_dim) + eps);
    for (int d = lid; d < head_dim; d += 64) {
        float v = hp[d] * inv;
        if (w != nullptr) v *= w[d];
        hp[d] = v;
    }
}

__global__ __launch_bounds__(256)
void k_vit_clamp_f32(float* __restrict__ x, int64_t n, float lo, float hi) {
    const int64_t idx = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        x[idx] = v;
    }
}

__global__ __launch_bounds__(64)
void k_vit_2d_rope_f32(float* __restrict__ x,
                       const float* __restrict__ cos_tbl,
                       const float* __restrict__ sin_tbl,
                       const int32_t* __restrict__ pos_xy,
                       int seq_len, int num_heads, int head_dim) {
    const int h   = int(blockIdx.x);
    const int t   = int(blockIdx.y);
    const int lid = int(threadIdx.x);
    if (t >= seq_len || h >= num_heads) return;

    const int half = head_dim >> 1;
    const int qtr  = half >> 1;
    if (lid >= qtr) return;

    const int px = pos_xy[t * 2 + 0];
    const int py = pos_xy[t * 2 + 1];
    float* hp = x + (static_cast<size_t>(t) * num_heads + h) * head_dim;

    const float cx = cos_tbl[static_cast<size_t>(px) * qtr + lid];
    const float sx = sin_tbl[static_cast<size_t>(px) * qtr + lid];
    const float x0 = hp[lid];
    const float x1 = hp[lid + qtr];
    hp[lid]       = fmaf(x0, cx, -x1 * sx);
    hp[lid + qtr] = fmaf(x1, cx,  x0 * sx);

    const float cy = cos_tbl[static_cast<size_t>(py) * qtr + lid];
    const float sy = sin_tbl[static_cast<size_t>(py) * qtr + lid];
    const float y0 = hp[half + lid];
    const float y1 = hp[half + lid + qtr];
    hp[half + lid]       = fmaf(y0, cy, -y1 * sy);
    hp[half + lid + qtr] = fmaf(y1, cy,  y0 * sy);
}

__global__ __launch_bounds__(256)
void k_vit_pool3x3_std_f32(const float* __restrict__ x_in,
                           float* __restrict__ out,
                           const float* __restrict__ std_bias,
                           const float* __restrict__ std_scale,
                           int grid_h, int grid_w, int pool_k, int dim, float eps) {
    const int out_tok = int(blockIdx.x);
    const int out_w = grid_w / pool_k;
    const int oy = out_tok / out_w;
    if (oy >= grid_h / pool_k) return;
    const int ox = out_tok % out_w;
    const float inv_area = 1.0f / float(pool_k * pool_k);

    float* outr = out + static_cast<size_t>(out_tok) * dim;
    float ss = 0.0f;
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        float acc = 0.0f;
        for (int py = 0; py < pool_k; ++py) {
            const int iy = oy * pool_k + py;
            for (int px = 0; px < pool_k; ++px) {
                const int ix = ox * pool_k + px;
                acc += x_in[static_cast<size_t>(iy * grid_w + ix) * dim + d];
            }
        }
        float v = acc * inv_area * sqrtf(float(dim));
        if (std_bias != nullptr && std_scale != nullptr) {
            v = (v - std_bias[d]) * std_scale[d];
        }
        outr[d] = v;
        ss = fmaf(v, v, ss);
    }
    ss = d_block_sum256(ss);
    const float inv_rms = rsqrtf(ss / float(dim) + eps);
    for (int d = int(threadIdx.x); d < dim; d += 256) {
        outr[d] *= inv_rms;
    }
}

__global__ __launch_bounds__(256)
void k_ple_combine_transpose_bf16(const uint16_t* __restrict__ ple_proj,
                                  const uint16_t* __restrict__ ple_tok,
                                  uint16_t* __restrict__ ple_out_lmd,
                                  int M, int L, int D,
                                  float tok_scale, float comb_scale) {
    const int64_t i = int64_t(blockIdx.x) * 256 + threadIdx.x;
    const int64_t tot = int64_t(M) * int64_t(L) * int64_t(D);
    if (i < tot) {
        const int d = int(i % D);
        const int64_t ml = i / D;
        const int l = int(ml % L);
        const int m = int(ml / L);
        const float p = d_bf16_to_f32(ple_proj[i]);
        const float t = d_bf16_to_f32(ple_tok[i]) * tok_scale;
        ple_out_lmd[(static_cast<size_t>(l) * M + m) * D + d] = d_f32_to_bf16_rne((p + t) * comb_scale);
    }
}

__global__ __launch_bounds__(256)
void k_gemma4_router_topk_bf16(const float* __restrict__ hidden_f32,
                               const uint16_t* __restrict__ pre_ffn2_norm_bf16,
                               const uint16_t* __restrict__ router_proj_bf16,
                               const uint16_t* __restrict__ router_scale_bf16,
                               const uint16_t* __restrict__ per_expert_scale_bf16,
                               int32_t* __restrict__ out_ids,
                               float* __restrict__ out_weights,
                               int H, int num_experts, int top_k, float eps) {
    const int m   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* xr = hidden_f32 + static_cast<size_t>(m) * H;
    __shared__ float s_x[2816];
    __shared__ float s_logits[256];

    float ss = 0.0f;
    if (pre_ffn2_norm_bf16 != nullptr) {
        float ss_pre = 0.0f;
        for (int d = tid; d < H; d += 256) {
            const float v = xr[d];
            ss_pre = fmaf(v, v, ss_pre);
        }
        ss_pre = d_block_sum256(ss_pre);
        const float inv_pre = rsqrtf(ss_pre / float(H) + eps);
        for (int d = tid; d < H; d += 256) {
            float v = xr[d] * inv_pre * d_bf16_to_f32(pre_ffn2_norm_bf16[d]);
            s_x[d] = v;
            ss = fmaf(v, v, ss);
        }
    } else {
        for (int d = tid; d < H; d += 256) {
            const float v = xr[d];
            s_x[d] = v;
            ss = fmaf(v, v, ss);
        }
    }
    ss = d_block_sum256(ss);
    const float root_size = rsqrtf(float(H));
    const float inv_rms = rsqrtf(ss / float(H) + eps) * root_size;

    for (int d = tid; d < H; d += 256) {
        const float sc = router_scale_bf16 ? d_bf16_to_f32(router_scale_bf16[d]) : 1.0f;
        s_x[d] = d_bf16_to_f32(d_f32_to_bf16_rne(s_x[d] * inv_rms * sc));
    }
    __syncthreads();

    if (tid < num_experts) {
        const uint16_t* w = router_proj_bf16 + static_cast<size_t>(tid) * H;
        float acc = 0.0f;
        if (((H & 7) == 0) && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u)) {
            const int k8 = H >> 3;
            const uint4* w4 = reinterpret_cast<const uint4*>(w);
            for (int c = 0; c < k8; ++c) {
                const uint4 ww = w4[c];
                const int d0 = c << 3;
                acc = fmaf(s_x[d0 + 0], d_bf16_to_f32(uint16_t(ww.x & 0xFFFFu)), acc);
                acc = fmaf(s_x[d0 + 1], d_bf16_to_f32(uint16_t(ww.x >> 16)),    acc);
                acc = fmaf(s_x[d0 + 2], d_bf16_to_f32(uint16_t(ww.y & 0xFFFFu)), acc);
                acc = fmaf(s_x[d0 + 3], d_bf16_to_f32(uint16_t(ww.y >> 16)),    acc);
                acc = fmaf(s_x[d0 + 4], d_bf16_to_f32(uint16_t(ww.z & 0xFFFFu)), acc);
                acc = fmaf(s_x[d0 + 5], d_bf16_to_f32(uint16_t(ww.z >> 16)),    acc);
                acc = fmaf(s_x[d0 + 6], d_bf16_to_f32(uint16_t(ww.w & 0xFFFFu)), acc);
                acc = fmaf(s_x[d0 + 7], d_bf16_to_f32(uint16_t(ww.w >> 16)),    acc);
            }
        } else {
            for (int d = 0; d < H; ++d) {
                acc = fmaf(s_x[d], d_bf16_to_f32(w[d]), acc);
            }
        }
        s_logits[tid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float lmax = -1e30f;
        for (int e = 0; e < num_experts; ++e) lmax = fmaxf(lmax, s_logits[e]);
        float sum_e = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            const float p = d_fast_exp(s_logits[e] - lmax);
            s_logits[e] = p;
            sum_e += p;
        }
        const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (int e = 0; e < num_experts; ++e) s_logits[e] *= inv_sum;

        float picked_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = 0;
            float best_p = -1.0f;
            for (int e = 0; e < num_experts; ++e) {
                if (s_logits[e] > best_p) {
                    best_p = s_logits[e];
                    best_e = e;
                }
            }
            out_ids[m * top_k + k] = best_e;
            out_weights[m * top_k + k] = best_p;
            picked_sum += best_p;
            s_logits[best_e] = -2.0f;
        }
        const float norm_p = (picked_sum > 0.0f) ? (1.0f / picked_sum) : 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int eid = out_ids[m * top_k + k];
            const float pes = per_expert_scale_bf16 ? d_bf16_to_f32(per_expert_scale_bf16[eid]) : 1.0f;
            out_weights[m * top_k + k] = out_weights[m * top_k + k] * norm_p * pes;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_moe_gate_up_geglu_60cu(const uint16_t* __restrict__ norm_x_bf16,
                              const uint16_t* __restrict__ local_gate_up_bf16,
                              const int32_t* __restrict__ top_ids,
                              float* __restrict__ moe_act_f32_tmp,
                              int top_k, int H, int local_moe_inter) {
    const int wid  = int(threadIdx.x >> 6);
    const int lane = int(threadIdx.x & 63);
    const int total_items = top_k * local_moe_inter;
    const size_t expert_stride = size_t(2) * size_t(local_moe_inter) * size_t(H);
    const int k8 = H >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(norm_x_bf16);

    for (int idx = int(blockIdx.x) * 4 + wid; idx < total_items; idx += int(gridDim.x) * 4) {
        const int k_slot = idx / local_moe_inter;
        const int row    = idx % local_moe_inter;
        const int eid    = top_ids[k_slot];
        const uint4* wg = reinterpret_cast<const uint4*>(
            local_gate_up_bf16 + size_t(eid) * expert_stride + size_t(row) * H);
        const uint4* wu = reinterpret_cast<const uint4*>(
            local_gate_up_bf16 + size_t(eid) * expert_stride + size_t(local_moe_inter + row) * H);

        float ag = 0.0f, au = 0.0f;
        for (int c = lane; c < k8; c += 64) {
            const uint4 xx = x4[c];
            const uint4 gg = wg[c];
            const uint4 uu = wu[c];
            float x0, x1;
            x0 = d_bf16_to_f32(uint16_t(xx.x & 0xFFFFu)); x1 = d_bf16_to_f32(uint16_t(xx.x >> 16));
            ag = fmaf(x0, d_bf16_to_f32(uint16_t(gg.x & 0xFFFFu)), ag);
            ag = fmaf(x1, d_bf16_to_f32(uint16_t(gg.x >> 16)), ag);
            au = fmaf(x0, d_bf16_to_f32(uint16_t(uu.x & 0xFFFFu)), au);
            au = fmaf(x1, d_bf16_to_f32(uint16_t(uu.x >> 16)), au);
            x0 = d_bf16_to_f32(uint16_t(xx.y & 0xFFFFu)); x1 = d_bf16_to_f32(uint16_t(xx.y >> 16));
            ag = fmaf(x0, d_bf16_to_f32(uint16_t(gg.y & 0xFFFFu)), ag);
            ag = fmaf(x1, d_bf16_to_f32(uint16_t(gg.y >> 16)), ag);
            au = fmaf(x0, d_bf16_to_f32(uint16_t(uu.y & 0xFFFFu)), au);
            au = fmaf(x1, d_bf16_to_f32(uint16_t(uu.y >> 16)), au);
            x0 = d_bf16_to_f32(uint16_t(xx.z & 0xFFFFu)); x1 = d_bf16_to_f32(uint16_t(xx.z >> 16));
            ag = fmaf(x0, d_bf16_to_f32(uint16_t(gg.z & 0xFFFFu)), ag);
            ag = fmaf(x1, d_bf16_to_f32(uint16_t(gg.z >> 16)), ag);
            au = fmaf(x0, d_bf16_to_f32(uint16_t(uu.z & 0xFFFFu)), au);
            au = fmaf(x1, d_bf16_to_f32(uint16_t(uu.z >> 16)), au);
            x0 = d_bf16_to_f32(uint16_t(xx.w & 0xFFFFu)); x1 = d_bf16_to_f32(uint16_t(xx.w >> 16));
            ag = fmaf(x0, d_bf16_to_f32(uint16_t(gg.w & 0xFFFFu)), ag);
            ag = fmaf(x1, d_bf16_to_f32(uint16_t(gg.w >> 16)), ag);
            au = fmaf(x0, d_bf16_to_f32(uint16_t(uu.w & 0xFFFFu)), au);
            au = fmaf(x1, d_bf16_to_f32(uint16_t(uu.w >> 16)), au);
        }
        ag = d_warp_sum64(ag);
        au = d_warp_sum64(au);
        if (lane == 0) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            const float t = kSqrt2OverPi * (ag + 0.044715f * ag * ag * ag);
            const float gelu = 0.5f * ag * (1.0f + d_fast_tanh(t));
            moe_act_f32_tmp[idx] = gelu * au;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_moe_down_accum_60cu(const float* __restrict__ moe_act_f32_tmp,
                           const uint16_t* __restrict__ local_down_bf16,
                           const int32_t* __restrict__ top_ids,
                           const float* __restrict__ top_weights,
                           uint16_t* __restrict__ moe_out_bf16,
                           int top_k, int H, int local_moe_inter) {
    const int wid  = int(threadIdx.x >> 6);
    const int lane = int(threadIdx.x & 63);
    const size_t expert_stride = size_t(H) * size_t(local_moe_inter);

    for (int row = int(blockIdx.x) * 4 + wid; row < H; row += int(gridDim.x) * 4) {
        float acc = 0.0f;
        for (int k_slot = 0; k_slot < top_k; ++k_slot) {
            const int eid = top_ids[k_slot];
            const float kw = top_weights[k_slot];
            const uint16_t* wd = local_down_bf16 + size_t(eid) * expert_stride + size_t(row) * local_moe_inter;
            const float* act = moe_act_f32_tmp + size_t(k_slot) * local_moe_inter;
            float part = 0.0f;
            for (int c = lane; c < local_moe_inter; c += 64) {
                part = fmaf(d_bf16_to_f32(wd[c]), act[c], part);
            }
            acc = fmaf(part, kw, acc);
        }
        acc = d_warp_sum64(acc);
        if (lane == 0) {
            moe_out_bf16[row] = d_f32_to_bf16_rne(acc);
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_moe_down_accum_60cu_f32(const float* __restrict__ moe_act_f32_tmp,
                               const uint16_t* __restrict__ local_down_bf16,
                               const int32_t* __restrict__ top_ids,
                               const float* __restrict__ top_weights,
                               float* __restrict__ moe_out_f32,
                               int top_k, int H, int local_moe_inter) {
    const int wid  = int(threadIdx.x >> 6);
    const int lane = int(threadIdx.x & 63);
    const size_t expert_stride = size_t(H) * size_t(local_moe_inter);

    for (int row = int(blockIdx.x) * 4 + wid; row < H; row += int(gridDim.x) * 4) {
        float acc = 0.0f;
        for (int k_slot = 0; k_slot < top_k; ++k_slot) {
            const int eid = top_ids[k_slot];
            const float kw = top_weights[k_slot];
            const uint16_t* wd = local_down_bf16 + size_t(eid) * expert_stride + size_t(row) * local_moe_inter;
            const float* act = moe_act_f32_tmp + size_t(k_slot) * local_moe_inter;
            float part = 0.0f;
            for (int c = lane; c < local_moe_inter; c += 64) {
                part = fmaf(d_bf16_to_f32(wd[c]), act[c], part);
            }
            acc = fmaf(part, kw, acc);
        }
        acc = d_warp_sum64(acc);
        if (lane == 0) {
            moe_out_f32[row] = acc;
        }
    }
}

} // namespace

bool HostRingAllReduceSlot::allocate(int world, size_t elems) {
    free_all();
    if (world < 1 || world > kMaxRanks || elems == 0) return false;
    tp_world = world;
    max_elems = elems;
    for (int s = 0; s < 2; ++s) {
        for (int r = 0; r < tp_world; ++r) {
            if (hipHostMalloc(reinterpret_cast<void**>(&host_bf16[s][r]), elems * sizeof(uint16_t), hipHostMallocDefault) != hipSuccess) {
                free_all();
                return false;
            }
            if (hipHostMalloc(reinterpret_cast<void**>(&host_f32[s][r]), elems * sizeof(float), hipHostMallocDefault) != hipSuccess) {
                free_all();
                return false;
            }
        }
        if (hipHostMalloc(reinterpret_cast<void**>(&reduced_f32[s]), elems * sizeof(float), hipHostMallocDefault) != hipSuccess) {
            free_all();
            return false;
        }
        if (hipHostMalloc(reinterpret_cast<void**>(&reduced_bf16[s]), elems * sizeof(uint16_t), hipHostMallocDefault) != hipSuccess) {
            free_all();
            return false;
        }
    }
    generation.store(0, std::memory_order_release);
    arrived.store(0, std::memory_order_release);
    coord.reset();
    return true;
}

void HostRingAllReduceSlot::free_all() {
    for (int s = 0; s < 2; ++s) {
        for (int r = 0; r < kMaxRanks; ++r) {
            if (host_bf16[s][r]) {
                (void)hipHostFree(host_bf16[s][r]);
                host_bf16[s][r] = nullptr;
            }
            if (host_f32[s][r]) {
                (void)hipHostFree(host_f32[s][r]);
                host_f32[s][r] = nullptr;
            }
        }
        if (reduced_f32[s]) {
            (void)hipHostFree(reduced_f32[s]);
            reduced_f32[s] = nullptr;
        }
        if (reduced_bf16[s]) {
            (void)hipHostFree(reduced_bf16[s]);
            reduced_bf16[s] = nullptr;
        }
    }
    tp_world = 1;
    max_elems = 0;
    generation.store(0, std::memory_order_release);
    arrived.store(0, std::memory_order_release);
    coord.reset();
}

void HostRingAllReduceSlot::allreduce_bf16(int rank, const uint16_t* d_src, uint16_t* d_dst, size_t elems, hipStream_t stream) {
    if (elems == 0 || rank < 0 || rank >= tp_world) return;
    if (tp_world <= 1) {
        if (d_dst != d_src) {
            (void)hipMemcpyAsync(d_dst, d_src, elems * sizeof(uint16_t), hipMemcpyDeviceToDevice, stream);
        }
        return;
    }
    for (size_t off = 0; off < elems; off += max_elems) {
        const size_t chunk = std::min(max_elems, elems - off);
        const size_t bytes = chunk * sizeof(uint16_t);
        const int gen = generation.load(std::memory_order_acquire);
        const int slot = gen & 1;

        (void)hipMemcpyAsync(host_bf16[slot][rank], d_src + off, bytes, hipMemcpyDeviceToHost, stream);
        (void)hipStreamSynchronize(stream);

        if (arrived.fetch_add(1, std::memory_order_acq_rel) == tp_world - 1) {
            reduce_ranks_bf16(host_bf16[slot], tp_world, chunk, reduced_bf16[slot]);
            arrived.store(0, std::memory_order_release);
            generation.fetch_add(1, std::memory_order_acq_rel);
        } else {
            while (generation.load(std::memory_order_acquire) == gen) {
                __builtin_ia32_pause();
            }
        }

        (void)hipMemcpyAsync(d_dst + off, reduced_bf16[slot], bytes, hipMemcpyHostToDevice, stream);
    }
}

void HostRingAllReduceSlot::allreduce_f32(int rank, const float* d_src, float* d_dst, size_t elems, hipStream_t stream) {
    if (elems == 0 || rank < 0 || rank >= tp_world) return;
    if (tp_world <= 1) {
        if (d_dst != d_src) {
            (void)hipMemcpyAsync(d_dst, d_src, elems * sizeof(float), hipMemcpyDeviceToDevice, stream);
        }
        return;
    }
    for (size_t off = 0; off < elems; off += max_elems) {
        const size_t chunk = std::min(max_elems, elems - off);
        const size_t bytes = chunk * sizeof(float);
        const int gen = generation.load(std::memory_order_acquire);
        const int slot = gen & 1;

        (void)hipMemcpyAsync(host_f32[slot][rank], d_src + off, bytes, hipMemcpyDeviceToHost, stream);
        (void)hipStreamSynchronize(stream);

        if (arrived.fetch_add(1, std::memory_order_acq_rel) == tp_world - 1) {
            const int w = tp_world;
            float* __restrict__ out = reduced_f32[slot];
            if (w == 3) {
                const float* __restrict__ p0 = host_f32[slot][0];
                const float* __restrict__ p1 = host_f32[slot][1];
                const float* __restrict__ p2 = host_f32[slot][2];
                for (size_t i = 0; i < chunk; ++i) {
                    out[i] = p0[i] + p1[i] + p2[i];
                }
            } else {
                reduce_ranks_f32(host_f32[slot], w, chunk, out);
            }
            arrived.store(0, std::memory_order_release);
            generation.fetch_add(1, std::memory_order_acq_rel);
        } else {
            while (generation.load(std::memory_order_acquire) == gen) {
                __builtin_ia32_pause();
            }
        }

        (void)hipMemcpyAsync(d_dst + off, reduced_f32[slot], bytes, hipMemcpyHostToDevice, stream);
    }
}

void launch_rmsnorm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out,
                         int rows, int dim, float eps, bool unit_offset, hipStream_t stream)
{
    if (rows <= 0) return;
    hipLaunchKernelGGL(k_rmsnorm_bf16, dim3(rows), dim3(256), 0, stream,
                       x, w, out, dim, eps, unit_offset ? 1 : 0);
}

void launch_rmsnorm_f32_to_bf16(const float* x, const uint16_t* w, uint16_t* out,
                                int rows, int dim, float eps, bool unit_offset, hipStream_t stream)
{
    if (rows <= 0) return;
    hipLaunchKernelGGL(k_rmsnorm_f32_to_bf16, dim3(rows), dim3(256), 0, stream,
                       x, w, out, dim, eps, unit_offset ? 1 : 0);
}

void launch_rmsnorm_f32_to_f32(const float* x, const uint16_t* w, float* out,
                               int rows, int dim, float eps, bool unit_offset, hipStream_t stream)
{
    if (rows <= 0) return;
    hipLaunchKernelGGL(k_rmsnorm_f32_to_f32, dim3(rows), dim3(256), 0, stream,
                       x, w, out, dim, eps, unit_offset ? 1 : 0);
}

void launch_rmsnorm_add_scale_f32(const uint16_t* x, const uint16_t* w, float* residual_f32,
                                  int rows, int dim, float eps, float out_scale,
                                  bool unit_offset, hipStream_t stream)
{
    if (rows <= 0) return;
    hipLaunchKernelGGL(k_rmsnorm_add_scale_f32, dim3(rows), dim3(256), 0, stream,
                       x, w, residual_f32, dim, eps, out_scale, unit_offset ? 1 : 0);
}

void launch_rmsnorm_f32_add_scale_f32(const float* x, const uint16_t* w, float* residual_f32,
                                      int rows, int dim, float eps, float out_scale,
                                      bool unit_offset, hipStream_t stream)
{
    if (rows <= 0) return;
    hipLaunchKernelGGL(k_rmsnorm_f32_add_scale_f32, dim3(rows), dim3(256), 0, stream,
                       x, w, residual_f32, dim, eps, out_scale, unit_offset ? 1 : 0);
}

void launch_add_bf16_to_f32(const uint16_t* x, float* residual_f32, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    int blocks = static_cast<int>((n + 255) / 256);
    hipLaunchKernelGGL(k_add_bf16_to_f32, dim3(blocks), dim3(256), 0, stream, x, residual_f32, n);
}

void launch_add_bf16(uint16_t* dst, const uint16_t* src, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    int blocks = static_cast<int>((n + 255) / 256);
    hipLaunchKernelGGL(k_add_bf16, dim3(blocks), dim3(256), 0, stream, dst, src, n);
}

void launch_add_f32(float* dst, const float* src, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    int blocks = static_cast<int>((n + 255) / 256);
    hipLaunchKernelGGL(k_add_f32, dim3(blocks), dim3(256), 0, stream, dst, src, n);
}

void launch_f32_to_bf16(const float* x, uint16_t* out, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    int blocks = static_cast<int>((n + 255) / 256);
    hipLaunchKernelGGL(k_f32_to_bf16, dim3(blocks), dim3(256), 0, stream, x, out, n);
}

void launch_bf16_to_f32(const uint16_t* x, float* out, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    int blocks = static_cast<int>((n + 255) / 256);
    hipLaunchKernelGGL(k_bf16_to_f32, dim3(blocks), dim3(256), 0, stream, x, out, n);
}

void launch_bf16_to_f16(const uint16_t* x, uint16_t* out_f16, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    int blocks = static_cast<int>((n + 255) / 256);
    hipLaunchKernelGGL(k_bf16_to_f16, dim3(blocks), dim3(256), 0, stream, x, out_f16, n);
}

void launch_embed_lookup_scaled_f32(const uint16_t* embed_table, const int32_t* token_ids,
                                    float* out_f32, int M, int H, float embed_scale,
                                    hipStream_t stream)
{
    if (M <= 0) return;
    hipLaunchKernelGGL(k_embed_lookup_scaled_f32, dim3(M), dim3(256), 0, stream,
                       embed_table, token_ids, out_f32, H, embed_scale);
}

void launch_inject_visual_span_f32(float* hidden_f32, const uint16_t* vis_embeds_bf16,
                                   int dst_token_offset, int n_vis_tokens, int H,
                                   hipStream_t stream)
{
    int64_t total = static_cast<int64_t>(n_vis_tokens) * H;
    if (total <= 0) return;
    int blocks = static_cast<int>((total + 255) / 256);
    hipLaunchKernelGGL(k_inject_visual_span_f32, dim3(blocks), dim3(256), 0, stream,
                       hidden_f32, vis_embeds_bf16, dst_token_offset, n_vis_tokens, H);
}

void launch_head_rmsnorm_rope_bf16(uint16_t* x, const uint16_t* w,
                                   const float* cos_tbl, const float* sin_tbl,
                                   int M, int num_heads, int head_dim, int rope_angles,
                                   int pos_start, float eps, bool unit_offset, hipStream_t stream)
{
    if (M <= 0 || num_heads <= 0) return;
    hipLaunchKernelGGL(k_head_rmsnorm_rope_bf16, dim3(num_heads, M), dim3(256), 0, stream,
                       x, w, cos_tbl, sin_tbl, num_heads, head_dim, rope_angles,
                       pos_start, eps, unit_offset ? 1 : 0);
}

void launch_kv_scatter_bf16(const uint16_t* k_in, const uint16_t* v_in,
                            uint16_t* k_cache, uint16_t* v_cache,
                            int M, int pos_start, int kv_stride, int ring_mask, hipStream_t stream)
{
    if (M <= 0) return;
    hipLaunchKernelGGL(k_kv_scatter_bf16, dim3(M), dim3(256), 0, stream,
                       k_in, v_in, k_cache, v_cache, pos_start, kv_stride, ring_mask);
}

void launch_kv_linear_to_ring_bf16(const uint16_t* k_lin, const uint16_t* v_lin,
                                   uint16_t* k_ring, uint16_t* v_ring,
                                   int lin_pos_start, int lin_len, int kv_stride, int ring_mask,
                                   hipStream_t stream)
{
    if (lin_len <= 0) return;
    hipLaunchKernelGGL(k_kv_linear_to_ring_bf16, dim3(lin_len), dim3(256), 0, stream,
                       k_lin, v_lin, k_ring, v_ring, lin_pos_start, kv_stride, ring_mask);
}

void launch_gqa_prefill_bf16(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                             uint16_t* out, int M, int pos_start, int kv_len,
                             int num_q_heads, int num_kv_heads, int head_dim,
                             int window_size, int ring_mask, float attn_scale, hipStream_t stream,
                             int q_head_offset, int gqa_group,
                             int bidir_start, int bidir_end)
{
    if (M <= 0 || num_q_heads <= 0) return;
    if (M > 4 && q_head_offset == 0 && num_kv_heads > 0 && num_q_heads == num_kv_heads * 2 &&
        (gqa_group == 0 || gqa_group == 2)) {
        int m_blocks = (M + 3) / 4;
        if (head_dim == 128) {
            hipLaunchKernelGGL((k_gqa_prefill_tiled_bf16_t<128>), dim3(num_kv_heads, m_blocks), dim3(256), 0, stream,
                               q, k_cache, v_cache, out, M, pos_start, kv_len,
                               num_q_heads, num_kv_heads, window_size, ring_mask, attn_scale,
                               bidir_start, bidir_end);
            return;
        }
        if (head_dim == 256) {
            hipLaunchKernelGGL((k_gqa_prefill_tiled_bf16_t<256>), dim3(num_kv_heads, m_blocks), dim3(256), 0, stream,
                               q, k_cache, v_cache, out, M, pos_start, kv_len,
                               num_q_heads, num_kv_heads, window_size, ring_mask, attn_scale,
                               bidir_start, bidir_end);
            return;
        }
    }
    if (head_dim == 128) {
        hipLaunchKernelGGL((k_gqa_prefill_bf16_t<128>), dim3(num_q_heads, M), dim3(64), 0, stream,
                           q, k_cache, v_cache, out, pos_start, kv_len,
                           num_q_heads, num_kv_heads, window_size, ring_mask, attn_scale,
                           q_head_offset, gqa_group, bidir_start, bidir_end);
    } else if (head_dim == 512) {
        hipLaunchKernelGGL((k_gqa_prefill_bf16_t<512>), dim3(num_q_heads, M), dim3(64), 0, stream,
                           q, k_cache, v_cache, out, pos_start, kv_len,
                           num_q_heads, num_kv_heads, window_size, ring_mask, attn_scale,
                           q_head_offset, gqa_group, bidir_start, bidir_end);
    } else {
        hipLaunchKernelGGL((k_gqa_prefill_bf16_t<256>), dim3(num_q_heads, M), dim3(64), 0, stream,
                           q, k_cache, v_cache, out, pos_start, kv_len,
                           num_q_heads, num_kv_heads, window_size, ring_mask, attn_scale,
                           q_head_offset, gqa_group, bidir_start, bidir_end);
    }
}

void launch_gqa_decode_ring_bf16(const uint16_t* q, const uint16_t* k_ring, const uint16_t* v_ring,
                                 uint16_t* out, int M, int pos_start, int kv_len,
                                 int num_q_heads, int num_kv_heads, int head_dim,
                                 int window_size, int ring_mask, float attn_scale, hipStream_t stream,
                                 int q_head_offset, int gqa_group)
{
    launch_gqa_prefill_bf16(q, k_ring, v_ring, out, M, pos_start, kv_len,
                            num_q_heads, num_kv_heads, head_dim,
                            window_size, ring_mask, attn_scale, stream,
                            q_head_offset, gqa_group);
}

void launch_gqa_decode_splitk_bf16(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                   float* partial_o, float* partial_ml,
                                   int M, int pos_start, int kv_len,
                                   int num_q_heads, int num_kv_heads, int head_dim,
                                   float attn_scale, int num_splits, hipStream_t stream,
                                   int q_head_offset, int gqa_group)
{
    if (M <= 0 || num_q_heads <= 0 || num_splits <= 0) return;
    if (head_dim == 128) {
        hipLaunchKernelGGL((k_gqa_decode_splitk_bf16_t<128>), dim3(num_splits, num_q_heads, M), dim3(64), 0, stream,
                           q, k_cache, v_cache, partial_o, partial_ml,
                           pos_start, kv_len, num_q_heads, num_kv_heads, attn_scale, num_splits,
                           q_head_offset, gqa_group);
    } else if (head_dim == 512) {
        hipLaunchKernelGGL((k_gqa_decode_splitk_bf16_t<512>), dim3(num_splits, num_q_heads, M), dim3(64), 0, stream,
                           q, k_cache, v_cache, partial_o, partial_ml,
                           pos_start, kv_len, num_q_heads, num_kv_heads, attn_scale, num_splits,
                           q_head_offset, gqa_group);
    } else {
        hipLaunchKernelGGL((k_gqa_decode_splitk_bf16_t<256>), dim3(num_splits, num_q_heads, M), dim3(64), 0, stream,
                           q, k_cache, v_cache, partial_o, partial_ml,
                           pos_start, kv_len, num_q_heads, num_kv_heads, attn_scale, num_splits,
                           q_head_offset, gqa_group);
    }
}

void launch_gqa_splitk_reduce_bf16(const float* partial_o, const float* partial_ml,
                                   uint16_t* out, int M, int num_q_heads, int head_dim,
                                   int num_splits, hipStream_t stream)
{
    if (M <= 0 || num_q_heads <= 0 || num_splits <= 0) return;
    if (head_dim == 128) {
        hipLaunchKernelGGL((k_gqa_splitk_reduce_bf16_t<128>), dim3(num_q_heads, M), dim3(64), 0, stream,
                           partial_o, partial_ml, out, num_q_heads, num_splits);
    } else if (head_dim == 512) {
        hipLaunchKernelGGL((k_gqa_splitk_reduce_bf16_t<512>), dim3(num_q_heads, M), dim3(64), 0, stream,
                           partial_o, partial_ml, out, num_q_heads, num_splits);
    } else {
        hipLaunchKernelGGL((k_gqa_splitk_reduce_bf16_t<256>), dim3(num_q_heads, M), dim3(64), 0, stream,
                           partial_o, partial_ml, out, num_q_heads, num_splits);
    }
}

void launch_geglu_tanh_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out,
                            int64_t n, hipStream_t stream)
{
    if (n <= 0) return;
    int blocks = static_cast<int>((n + 255) / 256);
    hipLaunchKernelGGL(k_geglu_tanh_bf16, dim3(blocks), dim3(256), 0, stream, gate, up, out, n);
}

void launch_bf16_gemv_m(const uint16_t* x, const uint16_t* w, uint16_t* y,
                        int M, int N, int K, float alpha, int accumulate, hipStream_t stream)
{
    if (M <= 0 || N <= 0) return;
    int blocks = (N + 3) / 4;
    hipLaunchKernelGGL(k_bf16_gemv_m, dim3(blocks), dim3(256), 0, stream,
                       x, w, y, M, N, K, alpha, accumulate);
}

void launch_bf16_gemv_m_f32(const uint16_t* x, const uint16_t* w, float* y_f32,
                            int M, int N, int K, float alpha, hipStream_t stream)
{
    if (M <= 0 || N <= 0) return;
    int blocks = (N + 3) / 4;
    hipLaunchKernelGGL(k_bf16_gemv_m_f32, dim3(blocks), dim3(256), 0, stream,
                       x, w, y_f32, M, N, K, alpha);
}

void launch_fp16_gemv_fdot2(const uint16_t* x_f16, const uint16_t* w_f16, uint16_t* y_bf16,
                            int M, int N, int K, float alpha, int accumulate, hipStream_t stream)
{
    if (M <= 0 || N <= 0) return;
    int blocks = (N + 3) / 4;
    hipLaunchKernelGGL(k_fp16_gemv_fdot2, dim3(blocks), dim3(256), 0, stream,
                       x_f16, w_f16, y_bf16, M, N, K, alpha, accumulate);
}

void launch_bf16_lmhead_f32(const uint16_t* x, const uint16_t* w, float* logits_f32,
                            int M, int vocab, int K, hipStream_t stream,
                            float final_logit_softcap)
{
    if (M <= 0 || vocab <= 0) return;
    int blocks = (vocab + 3) / 4;
    hipLaunchKernelGGL(k_bf16_lmhead_f32, dim3(blocks), dim3(256), 0, stream,
                       x, w, logits_f32, M, vocab, K, final_logit_softcap);
}

void launch_argmax_f32(const float* logits_f32, int32_t* out_ids, int M, int vocab, hipStream_t stream) {
    if (M <= 0 || vocab <= 0) return;
    hipLaunchKernelGGL(k_argmax_f32, dim3(M), dim3(256), 0, stream, logits_f32, out_ids, vocab);
}

void launch_vit_add_bias_pos_f32(float* x, const float* bias, const float* pos_emb,
                                 int rows, int dim, hipStream_t stream)
{
    if (rows <= 0) return;
    hipLaunchKernelGGL(k_vit_add_bias_pos_f32, dim3(rows), dim3(256), 0, stream, x, bias, pos_emb, dim);
}

void launch_vit_layernorm_f32(const float* x, const float* w, const float* b, float* out,
                              int rows, int dim, float eps, hipStream_t stream)
{
    if (rows <= 0) return;
    hipLaunchKernelGGL(k_vit_layernorm_f32, dim3(rows), dim3(256), 0, stream, x, w, b, out, dim, eps);
}

void launch_vit_add_f32(float* dst, const float* src, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    int blocks = static_cast<int>((n + 255) / 256);
    hipLaunchKernelGGL(k_vit_add_f32, dim3(blocks), dim3(256), 0, stream, dst, src, n);
}

void launch_vit_gelu_tanh_f32(float* x, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    int blocks = static_cast<int>((n + 255) / 256);
    hipLaunchKernelGGL(k_vit_gelu_tanh_f32, dim3(blocks), dim3(256), 0, stream, x, n);
}

void launch_vit_mul_f32(float* dst, const float* up, int64_t n, hipStream_t stream) {
    if (n <= 0) return;
    int blocks = static_cast<int>((n + 255) / 256);
    hipLaunchKernelGGL(k_vit_mul_f32, dim3(blocks), dim3(256), 0, stream, dst, up, n);
}

void launch_vit_rmsnorm_f32(const float* x, const float* w, float* out,
                            int rows, int dim, float eps, hipStream_t stream) {
    if (rows <= 0) return;
    hipLaunchKernelGGL(k_vit_rmsnorm_f32, dim3(rows), dim3(256), 0, stream, x, w, out, dim, eps);
}

void launch_vit_head_rmsnorm_f32(float* x, const float* w,
                                 int seq_len, int num_heads, int head_dim, float eps,
                                 hipStream_t stream) {
    if (seq_len <= 0 || num_heads <= 0) return;
    hipLaunchKernelGGL(k_vit_head_rmsnorm_f32, dim3(num_heads, seq_len), dim3(64), 0, stream,
                       x, w, num_heads, head_dim, eps);
}

void launch_vit_clamp_f32(float* x, int64_t n, float lo, float hi, hipStream_t stream) {
    if (n <= 0) return;
    int blocks = static_cast<int>((n + 255) / 256);
    hipLaunchKernelGGL(k_vit_clamp_f32, dim3(blocks), dim3(256), 0, stream, x, n, lo, hi);
}

void launch_vit_2d_rope_f32(float* x, const float* cos_tbl, const float* sin_tbl,
                            const int32_t* pos_xy, int seq_len, int num_heads, int head_dim,
                            hipStream_t stream)
{
    if (seq_len <= 0 || num_heads <= 0) return;
    hipLaunchKernelGGL(k_vit_2d_rope_f32, dim3(num_heads, seq_len), dim3(64), 0, stream,
                       x, cos_tbl, sin_tbl, pos_xy, seq_len, num_heads, head_dim);
}

void launch_vit_attn_f32(const float* q, const float* k, const float* v, float* out,
                         int seq_len, int num_heads, int head_dim, float scale, hipStream_t stream)
{
    if (seq_len <= 0 || num_heads <= 0) return;
    int q_blocks = (seq_len + 7) / 8;
    hipLaunchKernelGGL(k_vit_attn_f32, dim3(num_heads, q_blocks), dim3(256), 0, stream,
                       q, k, v, out, seq_len, num_heads, head_dim, scale);
}

void launch_vit_pool3x3_std_f32(const float* x_in, float* out,
                                const float* std_bias, const float* std_scale,
                                int grid_h, int grid_w, int pool_k, int dim,
                                float eps, hipStream_t stream)
{
    const int num_out = (grid_h / pool_k) * (grid_w / pool_k);
    if (num_out <= 0) return;
    hipLaunchKernelGGL(k_vit_pool3x3_std_f32, dim3(num_out), dim3(256), 0, stream,
                       x_in, out, std_bias, std_scale, grid_h, grid_w, pool_k, dim, eps);
}

void launch_vit_avgpool4x4_rmsnorm_f32(const float* x_in, const uint16_t* soft_emb_norm_w,
                                       float* out, int grid_in, int pool_k, int dim,
                                       float eps, hipStream_t stream)
{
    int grid_out = grid_in / pool_k;
    int num_out = grid_out * grid_out;
    if (num_out <= 0) return;
    hipLaunchKernelGGL(k_vit_avgpool4x4_rmsnorm_f32, dim3(num_out), dim3(256), 0, stream,
                       x_in, soft_emb_norm_w, out, grid_in, pool_k, dim, eps);
}

void launch_ple_combine_transpose_bf16(const uint16_t* ple_proj_normed, const uint16_t* ple_tok,
                                       uint16_t* ple_out_lmd, int M, int L, int D,
                                       float tok_scale, float comb_scale, hipStream_t stream)
{
    const int64_t tot = int64_t(M) * int64_t(L) * int64_t(D);
    if (tot <= 0) return;
    int blocks = static_cast<int>((tot + 255) / 256);
    hipLaunchKernelGGL(k_ple_combine_transpose_bf16, dim3(blocks), dim3(256), 0, stream,
                       ple_proj_normed, ple_tok, ple_out_lmd, M, L, D, tok_scale, comb_scale);
}

void launch_gemma4_router_topk_bf16(const float* hidden_f32,
                                    const uint16_t* pre_ffn2_norm_bf16,
                                    const uint16_t* router_proj_bf16,
                                    const uint16_t* router_scale_bf16,
                                    const uint16_t* per_expert_scale_bf16,
                                    int32_t* out_ids, float* out_weights,
                                    int M, int H, int num_experts, int top_k,
                                    float eps, hipStream_t stream)
{
    if (M <= 0 || H <= 0 || num_experts <= 0) return;
    hipLaunchKernelGGL(k_gemma4_router_topk_bf16, dim3(M), dim3(256), 0, stream,
                       hidden_f32, pre_ffn2_norm_bf16, router_proj_bf16, router_scale_bf16,
                       per_expert_scale_bf16, out_ids, out_weights, H, num_experts, top_k, eps);
}

void launch_moe_expert_decode_m1_bf16(const uint16_t* norm_x_bf16,
                                      const uint16_t* local_gate_up_bf16,
                                      const uint16_t* local_down_bf16,
                                      const int32_t* top_ids,
                                      const float* top_weights,
                                      uint16_t* moe_out_bf16,
                                      float* moe_act_f32_tmp,
                                      int top_k, int H, int local_moe_inter,
                                      hipStream_t stream)
{
    if (top_k <= 0 || local_moe_inter <= 0 || H <= 0) return;
    hipLaunchKernelGGL(k_moe_gate_up_geglu_60cu, dim3(60), dim3(256), 0, stream,
                       norm_x_bf16, local_gate_up_bf16, top_ids, moe_act_f32_tmp,
                       top_k, H, local_moe_inter);
    hipLaunchKernelGGL(k_moe_down_accum_60cu, dim3(60), dim3(256), 0, stream,
                       moe_act_f32_tmp, local_down_bf16, top_ids, top_weights, moe_out_bf16,
                       top_k, H, local_moe_inter);
}

void launch_moe_expert_decode_m1_f32(const uint16_t* norm_x_bf16,
                                     const uint16_t* local_gate_up_bf16,
                                     const uint16_t* local_down_bf16,
                                     const int32_t* top_ids,
                                     const float* top_weights,
                                     float* moe_out_f32,
                                     float* moe_act_f32_tmp,
                                     int top_k, int H, int local_moe_inter,
                                     hipStream_t stream)
{
    if (top_k <= 0 || local_moe_inter <= 0 || H <= 0) return;
    hipLaunchKernelGGL(k_moe_gate_up_geglu_60cu, dim3(60), dim3(256), 0, stream,
                       norm_x_bf16, local_gate_up_bf16, top_ids, moe_act_f32_tmp,
                       top_k, H, local_moe_inter);
    hipLaunchKernelGGL(k_moe_down_accum_60cu_f32, dim3(60), dim3(256), 0, stream,
                       moe_act_f32_tmp, local_down_bf16, top_ids, top_weights, moe_out_f32,
                       top_k, H, local_moe_inter);
}

void launch_rmsnorm_wht128_lds_f32_to_f16(const float* x, const uint16_t* w,
                                          uint16_t* out_bf16, uint16_t* out_wht_f16,
                                          uint64_t sign_lo, uint64_t sign_hi,
                                          int rows, int dim, float eps, bool unit_offset,
                                          hipStream_t stream)
{
    if (rows <= 0 || dim <= 0 || dim > 5376 || (dim & 127) != 0) return;
    hipLaunchKernelGGL(k_rmsnorm_wht128_lds_f32, dim3(rows), dim3(256), 0, stream,
                       x, w, out_bf16, out_wht_f16, sign_lo, sign_hi, dim, eps, unit_offset ? 1 : 0);
}

void launch_gqa_decode_ring_lds_bf16(const uint16_t* q, const uint16_t* k_ring, const uint16_t* v_ring,
                                     uint16_t* out, int M, int pos_start, int kv_len,
                                     int num_q_heads, int num_kv_heads, int head_dim,
                                     int window_size, int ring_mask, float attn_scale, hipStream_t stream)
{
    if (M <= 0 || num_q_heads <= 0 || num_kv_heads <= 0) return;
    if (head_dim == 128 && (num_q_heads / num_kv_heads) <= 2) {
        hipLaunchKernelGGL(k_gqa_decode_ring_lds_bf16_d128, dim3(num_kv_heads, M), dim3(128), 0, stream,
                           q, k_ring, v_ring, out, pos_start, kv_len,
                           num_q_heads, num_kv_heads, window_size, ring_mask, attn_scale);
    } else {
        launch_gqa_prefill_bf16(q, k_ring, v_ring, out, M, pos_start, kv_len,
                                num_q_heads, num_kv_heads, head_dim,
                                window_size, ring_mask, attn_scale, stream);
    }
}

// ---------- Packed WHT128-HLUT4 + Native gfx906 v_dot2_f32_f16 Kernels ----------

__device__ __forceinline__ uint16_t d_f32_to_f16_u16(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u = 0;
    __builtin_memcpy(&u, &h, 2);
    return u;
}

__device__ __forceinline__ float d_f16_u16_to_f32(uint16_t u) {
    __fp16 h;
    __builtin_memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

__device__ __forceinline__ half2 d_u32_to_half2(uint32_t u) {
    half2 h2;
    __builtin_memcpy(&h2, &u, 4);
    return h2;
}

__device__ __forceinline__ void d_load_c16_vgpr(
    const DeviceHlut4Header64* __restrict__ hdr,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3,
    uint32_t& p4, uint32_t& p5, uint32_t& p6, uint32_t& p7)
{
    const uint32_t* __restrict__ c32 = reinterpret_cast<const uint32_t*>(hdr->centroids_fp16);
    p0 = c32[0]; p1 = c32[1]; p2 = c32[2]; p3 = c32[3];
    p4 = c32[4]; p5 = c32[5]; p6 = c32[6]; p7 = c32[7];
}

__device__ __forceinline__ uint32_t d_pick_c16(
    uint32_t nib,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    uint32_t p4, uint32_t p5, uint32_t p6, uint32_t p7)
{
    const uint32_t a01 = (nib & 2u) ? p1 : p0;
    const uint32_t a23 = (nib & 2u) ? p3 : p2;
    const uint32_t a45 = (nib & 2u) ? p5 : p4;
    const uint32_t a67 = (nib & 2u) ? p7 : p6;
    const uint32_t b03 = (nib & 4u) ? a23 : a01;
    const uint32_t b47 = (nib & 4u) ? a67 : a45;
    const uint32_t pair = (nib & 8u) ? b47 : b03;
    return (nib & 1u) ? (pair >> 16) : (pair & 0xFFFFu);
}

__global__ __launch_bounds__(64, 4)
void k_wht128_bf16_to_f16(const uint16_t* __restrict__ x_bf16,
                          uint16_t* __restrict__ out_wht_f16,
                          uint64_t sign_lo, uint64_t sign_hi,
                          int dim)
{
    const int b = int(blockIdx.x);
    const int m = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int base = b * 128;
    if (base >= dim) return;

    const uint16_t* __restrict__ src = x_bf16 + static_cast<size_t>(m) * dim + base;
    float v0 = (base + lane < dim) ? d_bf16_to_f32(src[lane]) : 0.0f;
    float v1 = (base + lane + 64 < dim) ? d_bf16_to_f32(src[lane + 64]) : 0.0f;
    if ((sign_lo >> lane) & 1ULL) v0 = -v0;
    if ((sign_hi >> lane) & 1ULL) v1 = -v1;

    #pragma unroll
    for (int len = 1; len <= 32; len <<= 1) {
        const float p0 = __shfl_xor(v0, len, 64);
        const float p1 = __shfl_xor(v1, len, 64);
        v0 = (lane & len) ? (p0 - v0) : (v0 + p0);
        v1 = (lane & len) ? (p1 - v1) : (v1 + p1);
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    uint16_t* __restrict__ dst = out_wht_f16 + static_cast<size_t>(m) * dim + base;
    dst[lane]      = d_f32_to_f16_u16((v0 + v1) * kInvSqrt128);
    dst[lane + 64] = d_f32_to_f16_u16((v0 - v1) * kInvSqrt128);
}

template <bool WriteF32>
__global__ __launch_bounds__(256, 4)
void k_hlut4_gemv_fdot2_t(const uint16_t* __restrict__ x_wht_f16,
                          const uint32_t* __restrict__ w_q_idx64,
                          const uint16_t* __restrict__ w_scale_f16,
                          const DeviceHlut4Header64* __restrict__ d_hdr,
                          uint16_t* __restrict__ y_bf16,
                          float* __restrict__ y_f32,
                          int m_cnt, int N, int K_padded,
                          float alpha, int accumulate)
{
    const int wid  = int(threadIdx.x >> 6);
    const int lane = int(threadIdx.x & 63);
    const int row  = int(blockIdx.x) * 4 + wid;
    if (row >= N) return;

    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    d_load_c16_vgpr(d_hdr, p0, p1, p2, p3, p4, p5, p6, p7);

    const int nblk = K_padded >> 7;
    const int k2 = K_padded >> 1;
    const size_t row_blk_off = static_cast<size_t>(row) * static_cast<size_t>(nblk);
    const uint32_t word_idx = static_cast<uint32_t>(lane >> 2);
    const uint32_t pair_sh  = static_cast<uint32_t>((lane & 3) * 8);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        const size_t bidx = row_blk_off + static_cast<size_t>(b);
        const uint32_t word = w_q_idx64[bidx * 16u + word_idx];
        const float sc = d_f16_u16_to_f32(w_scale_f16[bidx]);
        const uint32_t c0 = d_pick_c16((word >> pair_sh) & 0xFu, p0, p1, p2, p3, p4, p5, p6, p7);
        const uint32_t c1 = d_pick_c16((word >> (pair_sh + 4u)) & 0xFu, p0, p1, p2, p3, p4, p5, p6, p7);
        const half2 c_h2 = d_u32_to_half2(c0 | (c1 << 16));
        const int col2 = b * 64 + lane;
        if (m_cnt > 0) {
            const half2 x0 = reinterpret_cast<const half2*>(x_wht_f16)[static_cast<size_t>(0) * k2 + col2];
            a0 += sc * __builtin_amdgcn_fdot2(c_h2, x0, 0.0f, false);
        }
        if (m_cnt > 1) {
            const half2 x1 = reinterpret_cast<const half2*>(x_wht_f16)[static_cast<size_t>(1) * k2 + col2];
            a1 += sc * __builtin_amdgcn_fdot2(c_h2, x1, 0.0f, false);
        }
        if (m_cnt > 2) {
            const half2 x2 = reinterpret_cast<const half2*>(x_wht_f16)[static_cast<size_t>(2) * k2 + col2];
            a2 += sc * __builtin_amdgcn_fdot2(c_h2, x2, 0.0f, false);
        }
        if (m_cnt > 3) {
            const half2 x3 = reinterpret_cast<const half2*>(x_wht_f16)[static_cast<size_t>(3) * k2 + col2];
            a3 += sc * __builtin_amdgcn_fdot2(c_h2, x3, 0.0f, false);
        }
    }

    if (m_cnt > 0) a0 = d_warp_sum64(a0) * alpha;
    if (m_cnt > 1) a1 = d_warp_sum64(a1) * alpha;
    if (m_cnt > 2) a2 = d_warp_sum64(a2) * alpha;
    if (m_cnt > 3) a3 = d_warp_sum64(a3) * alpha;

    if (lane == 0) {
        if constexpr (WriteF32) {
            if (m_cnt > 0) y_f32[static_cast<size_t>(0) * N + row] = a0;
            if (m_cnt > 1) y_f32[static_cast<size_t>(1) * N + row] = a1;
            if (m_cnt > 2) y_f32[static_cast<size_t>(2) * N + row] = a2;
            if (m_cnt > 3) y_f32[static_cast<size_t>(3) * N + row] = a3;
        } else {
            if (m_cnt > 0) {
                float s = accumulate ? (d_bf16_to_f32(y_bf16[static_cast<size_t>(0) * N + row]) + a0) : a0;
                y_bf16[static_cast<size_t>(0) * N + row] = d_f32_to_bf16_rne(s);
            }
            if (m_cnt > 1) {
                float s = accumulate ? (d_bf16_to_f32(y_bf16[static_cast<size_t>(1) * N + row]) + a1) : a1;
                y_bf16[static_cast<size_t>(1) * N + row] = d_f32_to_bf16_rne(s);
            }
            if (m_cnt > 2) {
                float s = accumulate ? (d_bf16_to_f32(y_bf16[static_cast<size_t>(2) * N + row]) + a2) : a2;
                y_bf16[static_cast<size_t>(2) * N + row] = d_f32_to_bf16_rne(s);
            }
            if (m_cnt > 3) {
                float s = accumulate ? (d_bf16_to_f32(y_bf16[static_cast<size_t>(3) * N + row]) + a3) : a3;
                y_bf16[static_cast<size_t>(3) * N + row] = d_f32_to_bf16_rne(s);
            }
        }
    }
}

__global__ __launch_bounds__(64, 4)
void k_wht128_experts_bf16_to_f16(const uint16_t* __restrict__ norm_x_bf16,
                                  const DeviceHlut4Header64* __restrict__ moe_gu_hdr,
                                  const int32_t* __restrict__ top_ids,
                                  uint16_t* __restrict__ tmp_x_rot_f16,
                                  int H)
{
    const int b    = int(blockIdx.x);
    const int slot = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int e    = top_ids[slot];
    const DeviceHlut4Header64& hdr = moe_gu_hdr[e];
    const uint64_t sign_lo = hdr.sign_seed_lo;
    const uint64_t sign_hi = hdr.sign_seed_hi;

    const int base = b * 128;
    float v0 = d_bf16_to_f32(norm_x_bf16[base + lane]);
    float v1 = d_bf16_to_f32(norm_x_bf16[base + lane + 64]);
    if ((sign_lo >> lane) & 1ULL) v0 = -v0;
    if ((sign_hi >> lane) & 1ULL) v1 = -v1;

    #pragma unroll
    for (int len = 1; len <= 32; len <<= 1) {
        const float p0 = __shfl_xor(v0, len, 64);
        const float p1 = __shfl_xor(v1, len, 64);
        v0 = (lane & len) ? (p0 - v0) : (v0 + p0);
        v1 = (lane & len) ? (p1 - v1) : (v1 + p1);
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    uint16_t* __restrict__ dst = tmp_x_rot_f16 + static_cast<size_t>(slot) * H + base;
    dst[lane]      = d_f32_to_f16_u16((v0 + v1) * kInvSqrt128);
    dst[lane + 64] = d_f32_to_f16_u16((v0 - v1) * kInvSqrt128);
}

__global__ __launch_bounds__(256, 4)
void k_moe_hlut4_gu_geglu_f32(const uint16_t* __restrict__ tmp_x_rot_f16,
                              const uint32_t* __restrict__ moe_gu_q,
                              const uint16_t* __restrict__ moe_gu_s,
                              const DeviceHlut4Header64* __restrict__ moe_gu_hdr,
                              const int32_t* __restrict__ top_ids,
                              float* __restrict__ moe_act_f32_tmp,
                              int H, int local_moe_inter, int local_moe_inter_pad128,
                              int total_gu_rows_per_exp, int gu_blocks_per_row)
{
    const int wid  = int(threadIdx.x >> 6);
    const int lane = int(threadIdx.x & 63);
    const int row  = int(blockIdx.x) * 4 + wid;
    const int slot = int(blockIdx.y);
    if (row >= local_moe_inter) return;

    const int e = top_ids[slot];
    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    d_load_c16_vgpr(&moe_gu_hdr[e], p0, p1, p2, p3, p4, p5, p6, p7);

    const size_t exp_blk_base = static_cast<size_t>(e) * static_cast<size_t>(total_gu_rows_per_exp) * gu_blocks_per_row;
    const size_t g_blk_row = exp_blk_base + static_cast<size_t>(row) * gu_blocks_per_row;
    const size_t u_blk_row = exp_blk_base + static_cast<size_t>(local_moe_inter + row) * gu_blocks_per_row;
    const half2* __restrict__ x_h2_ptr = reinterpret_cast<const half2*>(
        tmp_x_rot_f16 + static_cast<size_t>(slot) * H);

    const uint32_t word_idx = static_cast<uint32_t>(lane >> 2);
    const uint32_t pair_sh  = static_cast<uint32_t>((lane & 3) * 8);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = 0; b < gu_blocks_per_row; ++b) {
        const half2 x_h2 = x_h2_ptr[b * 64 + lane];

        const size_t gb = g_blk_row + static_cast<size_t>(b);
        const uint32_t gw = moe_gu_q[gb * 16u + word_idx];
        const float gs = d_f16_u16_to_f32(moe_gu_s[gb]);
        const uint32_t gc0 = d_pick_c16((gw >> pair_sh) & 0xFu, p0, p1, p2, p3, p4, p5, p6, p7);
        const uint32_t gc1 = d_pick_c16((gw >> (pair_sh + 4u)) & 0xFu, p0, p1, p2, p3, p4, p5, p6, p7);
        acc_g += gs * __builtin_amdgcn_fdot2(d_u32_to_half2(gc0 | (gc1 << 16)), x_h2, 0.0f, false);

        const size_t ub = u_blk_row + static_cast<size_t>(b);
        const uint32_t uw = moe_gu_q[ub * 16u + word_idx];
        const float us = d_f16_u16_to_f32(moe_gu_s[ub]);
        const uint32_t uc0 = d_pick_c16((uw >> pair_sh) & 0xFu, p0, p1, p2, p3, p4, p5, p6, p7);
        const uint32_t uc1 = d_pick_c16((uw >> (pair_sh + 4u)) & 0xFu, p0, p1, p2, p3, p4, p5, p6, p7);
        acc_u += us * __builtin_amdgcn_fdot2(d_u32_to_half2(uc0 | (uc1 << 16)), x_h2, 0.0f, false);
    }

    const float g_sum = d_warp_sum64(acc_g);
    const float u_sum = d_warp_sum64(acc_u);
    if (lane == 0) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float t = kSqrt2OverPi * (g_sum + 0.044715f * g_sum * g_sum * g_sum);
        const float gelu = 0.5f * g_sum * (1.0f + tanhf(t));
        const size_t out_off = static_cast<size_t>(slot) * static_cast<size_t>(local_moe_inter_pad128);
        moe_act_f32_tmp[out_off + row] = gelu * u_sum;
        const int tail = local_moe_inter_pad128 - local_moe_inter;
        if (row < tail) {
            moe_act_f32_tmp[out_off + local_moe_inter + row] = 0.0f;
        }
    }
}

__global__ __launch_bounds__(64, 4)
void k_wht128_experts_f32_to_f16(const float* __restrict__ moe_act_f32_tmp,
                                 const DeviceHlut4Header64* __restrict__ moe_dn_hdr,
                                 const int32_t* __restrict__ top_ids,
                                 uint16_t* __restrict__ tmp_act_rot_f16,
                                 int local_moe_inter_pad128)
{
    const int b    = int(blockIdx.x);
    const int slot = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int e    = top_ids[slot];
    const DeviceHlut4Header64& hdr = moe_dn_hdr[e];
    const uint64_t sign_lo = hdr.sign_seed_lo;
    const uint64_t sign_hi = hdr.sign_seed_hi;

    const size_t off = static_cast<size_t>(slot) * static_cast<size_t>(local_moe_inter_pad128) + b * 128;
    float v0 = moe_act_f32_tmp[off + lane];
    float v1 = moe_act_f32_tmp[off + lane + 64];
    if ((sign_lo >> lane) & 1ULL) v0 = -v0;
    if ((sign_hi >> lane) & 1ULL) v1 = -v1;

    #pragma unroll
    for (int len = 1; len <= 32; len <<= 1) {
        const float p0 = __shfl_xor(v0, len, 64);
        const float p1 = __shfl_xor(v1, len, 64);
        v0 = (lane & len) ? (p0 - v0) : (v0 + p0);
        v1 = (lane & len) ? (p1 - v1) : (v1 + p1);
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    tmp_act_rot_f16[off + lane]      = d_f32_to_f16_u16((v0 + v1) * kInvSqrt128);
    tmp_act_rot_f16[off + lane + 64] = d_f32_to_f16_u16((v0 - v1) * kInvSqrt128);
}

__global__ __launch_bounds__(256, 4)
void k_moe_hlut4_down_fdot2_f32(const uint16_t* __restrict__ tmp_act_rot_f16,
                                const uint32_t* __restrict__ moe_dn_q,
                                const uint16_t* __restrict__ moe_dn_s,
                                const DeviceHlut4Header64* __restrict__ moe_dn_hdr,
                                const int32_t* __restrict__ top_ids,
                                const float* __restrict__ top_weights,
                                float* __restrict__ moe_out_f32,
                                int top_k, int H, int local_moe_inter_pad128,
                                int dn_blocks_per_row)
{
    const int wid  = int(threadIdx.x >> 6);
    const int lane = int(threadIdx.x & 63);
    const int row  = int(blockIdx.x) * 4 + wid;
    if (row >= H) return;

    const uint32_t word_idx = static_cast<uint32_t>(lane >> 2);
    const uint32_t pair_sh  = static_cast<uint32_t>((lane & 3) * 8);

    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int e = top_ids[slot];
        const float w_e = top_weights[slot];
        uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
        d_load_c16_vgpr(&moe_dn_hdr[e], p0, p1, p2, p3, p4, p5, p6, p7);

        const size_t row_blk_off = (static_cast<size_t>(e) * H + row) * static_cast<size_t>(dn_blocks_per_row);
        const half2* __restrict__ a_h2_ptr = reinterpret_cast<const half2*>(
            tmp_act_rot_f16 + static_cast<size_t>(slot) * static_cast<size_t>(local_moe_inter_pad128));

        float acc = 0.0f;
        for (int b = 0; b < dn_blocks_per_row; ++b) {
            const size_t bidx = row_blk_off + static_cast<size_t>(b);
            const uint32_t word = moe_dn_q[bidx * 16u + word_idx];
            const float sc = d_f16_u16_to_f32(moe_dn_s[bidx]);
            const uint32_t c0 = d_pick_c16((word >> pair_sh) & 0xFu, p0, p1, p2, p3, p4, p5, p6, p7);
            const uint32_t c1 = d_pick_c16((word >> (pair_sh + 4u)) & 0xFu, p0, p1, p2, p3, p4, p5, p6, p7);
            const half2 a_h2 = a_h2_ptr[b * 64 + lane];
            acc += sc * __builtin_amdgcn_fdot2(d_u32_to_half2(c0 | (c1 << 16)), a_h2, 0.0f, false);
        }
        const float s = d_warp_sum64(acc);
        if (lane == 0) total += s * w_e;
    }

    if (lane == 0) {
        moe_out_f32[row] = total;
    }
}

void launch_wht128_bf16_to_f16(const uint16_t* x_bf16, uint16_t* out_wht_f16,
                               uint64_t sign_lo, uint64_t sign_hi,
                               int rows, int dim, hipStream_t stream)
{
    if (rows <= 0 || dim <= 0) return;
    int nblk = (dim + 127) / 128;
    hipLaunchKernelGGL(k_wht128_bf16_to_f16, dim3(nblk, rows), dim3(64), 0, stream,
                       x_bf16, out_wht_f16, sign_lo, sign_hi, dim);
}

void launch_hlut4_gemv_fdot2(const uint16_t* x_wht_f16, const uint32_t* w_q_idx64,
                              const uint16_t* w_scale_f16, const DeviceHlut4Header64* d_hdr,
                              uint16_t* y_bf16, int M, int N, int K_padded,
                              float alpha, int accumulate, hipStream_t stream)
{
    if (M <= 0 || N <= 0 || K_padded <= 0) return;
    int blocks = (N + 3) / 4;
    for (int m_off = 0; m_off < M; m_off += 4) {
        int m_cnt = (M - m_off < 4) ? (M - m_off) : 4;
        hipLaunchKernelGGL((k_hlut4_gemv_fdot2_t<false>), dim3(blocks), dim3(256), 0, stream,
                           x_wht_f16 + static_cast<size_t>(m_off) * K_padded,
                           w_q_idx64, w_scale_f16, d_hdr,
                           y_bf16 + static_cast<size_t>(m_off) * N, nullptr,
                           m_cnt, N, K_padded, alpha, accumulate);
    }
}

void launch_hlut4_gemv_fdot2_f32(const uint16_t* x_wht_f16, const uint32_t* w_q_idx64,
                                  const uint16_t* w_scale_f16, const DeviceHlut4Header64* d_hdr,
                                  float* y_f32, int M, int N, int K_padded,
                                  float alpha, hipStream_t stream)
{
    if (M <= 0 || N <= 0 || K_padded <= 0) return;
    int blocks = (N + 3) / 4;
    for (int m_off = 0; m_off < M; m_off += 4) {
        int m_cnt = (M - m_off < 4) ? (M - m_off) : 4;
        hipLaunchKernelGGL((k_hlut4_gemv_fdot2_t<true>), dim3(blocks), dim3(256), 0, stream,
                           x_wht_f16 + static_cast<size_t>(m_off) * K_padded,
                           w_q_idx64, w_scale_f16, d_hdr,
                           nullptr, y_f32 + static_cast<size_t>(m_off) * N,
                           m_cnt, N, K_padded, alpha, 0);
    }
}

void launch_moe_hlut4_decode_m1_f32(
    const uint16_t* norm_x_bf16,
    const uint32_t* moe_gu_q, const uint16_t* moe_gu_s, const DeviceHlut4Header64* moe_gu_hdr,
    const uint32_t* moe_dn_q, const uint16_t* moe_dn_s, const DeviceHlut4Header64* moe_dn_hdr,
    const int32_t* top_ids, const float* top_weights,
    float* moe_out_f32, float* moe_act_f32_tmp,
    uint16_t* tmp_x_rot_f16, uint16_t* tmp_act_rot_f16,
    int top_k, int H, int local_moe_inter, int local_moe_inter_pad128,
    int total_gu_rows_per_exp, int gu_blocks_per_row, int dn_blocks_per_row,
    hipStream_t stream)
{
    if (top_k <= 0 || H <= 0 || local_moe_inter <= 0) return;
    hipLaunchKernelGGL(k_wht128_experts_bf16_to_f16, dim3(H >> 7, top_k), dim3(64), 0, stream,
                       norm_x_bf16, moe_gu_hdr, top_ids, tmp_x_rot_f16, H);
    hipLaunchKernelGGL(k_moe_hlut4_gu_geglu_f32, dim3((local_moe_inter + 3) / 4, top_k), dim3(256), 0, stream,
                       tmp_x_rot_f16, moe_gu_q, moe_gu_s, moe_gu_hdr, top_ids, moe_act_f32_tmp,
                       H, local_moe_inter, local_moe_inter_pad128,
                       total_gu_rows_per_exp, gu_blocks_per_row);
    hipLaunchKernelGGL(k_wht128_experts_f32_to_f16, dim3(local_moe_inter_pad128 >> 7, top_k), dim3(64), 0, stream,
                       moe_act_f32_tmp, moe_dn_hdr, top_ids, tmp_act_rot_f16, local_moe_inter_pad128);
    hipLaunchKernelGGL(k_moe_hlut4_down_fdot2_f32, dim3((H + 3) / 4), dim3(256), 0, stream,
                       tmp_act_rot_f16, moe_dn_q, moe_dn_s, moe_dn_hdr, top_ids, top_weights,
                       moe_out_f32, top_k, H, local_moe_inter_pad128, dn_blocks_per_row);
}

} // namespace mi50
} // namespace medgemma
