// SPDX-License-Identifier: Apache-2.0
// Zero-scratch gfx906 (AMD Instinct MI50) HIP kernel launchers for google/medgemma-2-26b-a4b-it & google/medgemma-2-e4b-it.
#pragma once

#include "mg_host_allreduce.hpp"
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace medgemma {
namespace mi50 {

// Host-pinned AllReduce Slot supporting TP=1..4 (zero PCIe atomics, non-coherent hipHostMallocDefault).
struct HostRingAllReduceSlot {
    static constexpr int kMaxRanks = 4;

    int tp_world = 1;
    size_t max_elems = 0;
    uint16_t* host_bf16[2][kMaxRanks] = {{nullptr, nullptr, nullptr, nullptr},
                                         {nullptr, nullptr, nullptr, nullptr}};
    float*    host_f32[2][kMaxRanks]  = {{nullptr, nullptr, nullptr, nullptr},
                                         {nullptr, nullptr, nullptr, nullptr}};
    float*    reduced_f32[2]          = {nullptr, nullptr};
    uint16_t* reduced_bf16[2]         = {nullptr, nullptr};

    std::atomic<int> generation{0};
    std::atomic<int> arrived{0};
    HostReduceCoordinator coord;

    bool allocate(int world, size_t elems);
    void free_all();

    // Double-buffered host-CPU pinned-DMA reduction across all tp_world ranks.
    void allreduce_bf16(int rank, const uint16_t* d_src, uint16_t* d_dst, size_t elems, hipStream_t stream);
    void allreduce_f32(int rank, const float* d_src, float* d_dst, size_t elems, hipStream_t stream);
};

// Gemma (1 + w) unit-offset RMSNorm kernels
void launch_rmsnorm_bf16(const uint16_t* x, const uint16_t* w, uint16_t* out,
                         int rows, int dim, float eps, bool unit_offset, hipStream_t stream);

void launch_rmsnorm_f32_to_bf16(const float* x, const uint16_t* w, uint16_t* out,
                                int rows, int dim, float eps, bool unit_offset, hipStream_t stream);

void launch_rmsnorm_f32_to_f32(const float* x, const uint16_t* w, float* out,
                               int rows, int dim, float eps, bool unit_offset, hipStream_t stream);

void launch_rmsnorm_add_scale_f32(const uint16_t* x, const uint16_t* w, float* residual_f32,
                                  int rows, int dim, float eps, float out_scale,
                                  bool unit_offset, hipStream_t stream);

void launch_rmsnorm_f32_add_scale_f32(const float* x, const uint16_t* w, float* residual_f32,
                                      int rows, int dim, float eps, float out_scale,
                                      bool unit_offset, hipStream_t stream);

void launch_add_bf16_to_f32(const uint16_t* x, float* residual_f32, int64_t n, hipStream_t stream);
void launch_add_bf16(uint16_t* dst, const uint16_t* src, int64_t n, hipStream_t stream);
void launch_add_f32(float* dst, const float* src, int64_t n, hipStream_t stream);
void launch_f32_to_bf16(const float* x, uint16_t* out, int64_t n, hipStream_t stream);
void launch_bf16_to_f32(const uint16_t* x, float* out, int64_t n, hipStream_t stream);
void launch_bf16_to_f16(const uint16_t* x, uint16_t* out_f16, int64_t n, hipStream_t stream);

// Embedding lookup * embed_scale -> FP32 residual + visual span injection
void launch_embed_lookup_scaled_f32(const uint16_t* embed_table, const int32_t* token_ids,
                                    float* out_f32, int M, int H, float embed_scale,
                                    hipStream_t stream);

void launch_inject_visual_span_f32(float* hidden_f32, const uint16_t* vis_embeds_bf16,
                                   int dst_token_offset, int n_vis_tokens, int H,
                                   hipStream_t stream);

// Fused per-head (1+w) RMSNorm + precomputed-table RoPE (0 hardware trig!)
void launch_head_rmsnorm_rope_bf16(uint16_t* x, const uint16_t* w,
                                   const float* cos_tbl, const float* sin_tbl,
                                   int M, int num_heads, int head_dim, int rope_angles,
                                   int pos_start, float eps, bool unit_offset, hipStream_t stream);

// Scatter K,V [M, kv_stride] into linear or ring KV cache
void launch_kv_scatter_bf16(const uint16_t* k_in, const uint16_t* v_in,
                            uint16_t* k_cache, uint16_t* v_cache,
                            int M, int pos_start, int kv_stride, int ring_mask, hipStream_t stream);

void launch_kv_linear_to_ring_bf16(const uint16_t* k_lin, const uint16_t* v_lin,
                                   uint16_t* k_ring, uint16_t* v_ring,
                                   int lin_pos_start, int lin_len, int kv_stride, int ring_mask,
                                   hipStream_t stream);

// Flash-GQA Prefill & Decode supporting head_dim=128, 256 (sliding), 512 (global) + TP=3 KV replication
void launch_gqa_prefill_bf16(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                             uint16_t* out, int M, int pos_start, int kv_len,
                             int num_q_heads, int num_kv_heads, int head_dim,
                             int window_size, int ring_mask, float attn_scale, hipStream_t stream,
                             int q_head_offset = 0, int gqa_group = 0,
                             int bidir_start = 0, int bidir_end = 0);

void launch_gqa_decode_ring_bf16(const uint16_t* q, const uint16_t* k_ring, const uint16_t* v_ring,
                                 uint16_t* out, int M, int pos_start, int kv_len,
                                 int num_q_heads, int num_kv_heads, int head_dim,
                                 int window_size, int ring_mask, float attn_scale, hipStream_t stream,
                                 int q_head_offset = 0, int gqa_group = 0);

void launch_gqa_decode_splitk_bf16(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                   float* partial_o, float* partial_ml,
                                   int M, int pos_start, int kv_len,
                                   int num_q_heads, int num_kv_heads, int head_dim,
                                   float attn_scale, int num_splits, hipStream_t stream,
                                   int q_head_offset = 0, int gqa_group = 0);

void launch_gqa_splitk_reduce_bf16(const float* partial_o, const float* partial_ml,
                                   uint16_t* out, int M, int num_q_heads, int head_dim,
                                   int num_splits, hipStream_t stream);

// GeGLU tanh & Matrix-Vector kernels (including gfx906 v_dot2_f32_f16)
void launch_geglu_tanh_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out,
                            int64_t n, hipStream_t stream);

void launch_bf16_gemv_m(const uint16_t* x, const uint16_t* w, uint16_t* y,
                        int M, int N, int K, float alpha, int accumulate, hipStream_t stream);

void launch_bf16_gemv_m_f32(const uint16_t* x, const uint16_t* w, float* y_f32,
                            int M, int N, int K, float alpha, hipStream_t stream);

void launch_fp16_gemv_fdot2(const uint16_t* x_f16, const uint16_t* w_f16, uint16_t* y_bf16,
                            int M, int N, int K, float alpha, int accumulate, hipStream_t stream);

void launch_bf16_lmhead_f32(const uint16_t* x, const uint16_t* w, float* logits_f32,
                            int M, int vocab, int K, hipStream_t stream,
                            float final_logit_softcap = 0.0f);

void launch_argmax_f32(const float* logits_f32, int32_t* out_ids, int M, int vocab, hipStream_t stream);

// Gemma 4 Vision Encoder helpers (FP32, zero-scratch gfx906)
void launch_vit_add_bias_pos_f32(float* x, const float* bias, const float* pos_emb,
                                 int rows, int dim, hipStream_t stream);

void launch_vit_layernorm_f32(const float* x, const float* w, const float* b, float* out,
                              int rows, int dim, float eps, hipStream_t stream);

void launch_vit_add_f32(float* dst, const float* src, int64_t n, hipStream_t stream);

void launch_vit_gelu_tanh_f32(float* x, int64_t n, hipStream_t stream);

void launch_vit_mul_f32(float* dst, const float* up, int64_t n, hipStream_t stream);

void launch_vit_rmsnorm_f32(const float* x, const float* w, float* out,
                            int rows, int dim, float eps, hipStream_t stream);

void launch_vit_head_rmsnorm_f32(float* x, const float* w,
                                 int seq_len, int num_heads, int head_dim, float eps,
                                 hipStream_t stream);

void launch_vit_clamp_f32(float* x, int64_t n, float lo, float hi, hipStream_t stream);

void launch_vit_2d_rope_f32(float* x, const float* cos_tbl, const float* sin_tbl,
                            const int32_t* pos_xy, int seq_len, int num_heads, int head_dim,
                            hipStream_t stream);

void launch_vit_attn_f32(const float* q, const float* k, const float* v, float* out,
                         int seq_len, int num_heads, int head_dim, float scale, hipStream_t stream);

void launch_vit_pool3x3_std_f32(const float* x_in, float* out,
                                const float* std_bias, const float* std_scale,
                                int grid_h, int grid_w, int pool_k, int dim,
                                float eps, hipStream_t stream);

// Legacy alias kept cleanly for compatibility
void launch_vit_avgpool4x4_rmsnorm_f32(const float* x_in, const uint16_t* soft_emb_norm_w,
                                       float* out, int grid_in, int pool_k, int dim,
                                       float eps, hipStream_t stream);

// Gemma 4 E4B Per-Layer Embeddings (PLE) combine + transpose [M, L, D] -> [L, M, D]
void launch_ple_combine_transpose_bf16(const uint16_t* ple_proj_normed, const uint16_t* ple_tok,
                                       uint16_t* ple_out_lmd, int M, int L, int D,
                                       float tok_scale, float comb_scale, hipStream_t stream);

// Gemma 4 26B-A4B Router Top-K + 60-CU Zero-Scratch M=1 MoE Decode
void launch_gemma4_router_topk_bf16(const float* hidden_f32,
                                    const uint16_t* pre_ffn2_norm_bf16,
                                    const uint16_t* router_proj_bf16,
                                    const uint16_t* router_scale_bf16,
                                    const uint16_t* per_expert_scale_bf16,
                                    int32_t* out_ids, float* out_weights,
                                    int M, int H, int num_experts, int top_k,
                                    float eps, hipStream_t stream);

void launch_moe_expert_decode_m1_bf16(const uint16_t* norm_x_bf16,
                                      const uint16_t* local_gate_up_bf16,
                                      const uint16_t* local_down_bf16,
                                      const int32_t* top_ids,
                                      const float* top_weights,
                                      uint16_t* moe_out_bf16,
                                      float* moe_act_f32_tmp,
                                      int top_k, int H, int local_moe_inter,
                                      hipStream_t stream);

void launch_moe_expert_decode_m1_f32(const uint16_t* norm_x_bf16,
                                     const uint16_t* local_gate_up_bf16,
                                     const uint16_t* local_down_bf16,
                                     const int32_t* top_ids,
                                     const float* top_weights,
                                     float* moe_out_f32,
                                     float* moe_act_f32_tmp,
                                     int top_k, int H, int local_moe_inter,
                                     hipStream_t stream);

// Fused Peri-LN + single-pass LDS WHT128(x) (zero scratch)
void launch_rmsnorm_wht128_lds_f32_to_f16(const float* x, const uint16_t* w,
                                          uint16_t* out_bf16, uint16_t* out_wht_f16,
                                          uint64_t sign_lo, uint64_t sign_hi,
                                          int rows, int dim, float eps, bool unit_offset,
                                          hipStream_t stream);

// Double-buffered 32.0 KiB LDS sliding-ring GQA kernel (zero scratch)
void launch_gqa_decode_ring_lds_bf16(const uint16_t* q, const uint16_t* k_ring, const uint16_t* v_ring,
                                     uint16_t* out, int M, int pos_start, int kv_len,
                                     int num_q_heads, int num_kv_heads, int head_dim,
                                     int window_size, int ring_mask, float attn_scale, hipStream_t stream);

// Binary-compatible 64-byte header matching hlut4::MatrixHlut4Header64
struct DeviceHlut4Header64 {
    uint16_t centroids_fp16[16];
    uint64_t sign_seed_lo;
    uint64_t sign_seed_hi;
    float    inv_sqrt_128;
    float    calibration_sqnr_db;
    uint32_t rows;
    uint32_t cols;
};

// Standalone WHT128(D(sign) * x) -> FP16 for dense HLUT4 inputs
void launch_wht128_bf16_to_f16(const uint16_t* x_bf16, uint16_t* out_wht_f16,
                               uint64_t sign_lo, uint64_t sign_hi,
                               int rows, int dim, hipStream_t stream);

// Packed WHT128-HLUT4 dense GEMV/GEMM using gfx906 v_dot2_f32_f16 (fdot2)
void launch_hlut4_gemv_fdot2(const uint16_t* x_wht_f16, const uint32_t* w_q_idx64,
                              const uint16_t* w_scale_f16, const DeviceHlut4Header64* d_hdr,
                              uint16_t* y_bf16, int M, int N, int K_padded,
                              float alpha, int accumulate, hipStream_t stream);

void launch_hlut4_gemv_fdot2_f32(const uint16_t* x_wht_f16, const uint32_t* w_q_idx64,
                                  const uint16_t* w_scale_f16, const DeviceHlut4Header64* d_hdr,
                                  float* y_f32, int M, int N, int K_padded,
                                  float alpha, hipStream_t stream);

// Packed WHT128-HLUT4 M=1 MoE decode (supports arbitrary per-expert headers, TP=3 padded rows)
void launch_moe_hlut4_decode_m1_f32(
    const uint16_t* norm_x_bf16,
    const uint32_t* moe_gu_q, const uint16_t* moe_gu_s, const DeviceHlut4Header64* moe_gu_hdr,
    const uint32_t* moe_dn_q, const uint16_t* moe_dn_s, const DeviceHlut4Header64* moe_dn_hdr,
    const int32_t* top_ids, const float* top_weights,
    float* moe_out_f32, float* moe_act_f32_tmp,
    uint16_t* tmp_x_rot_f16, uint16_t* tmp_act_rot_f16,
    int top_k, int H, int local_moe_inter, int local_moe_inter_pad128,
    int total_gu_rows_per_exp, int gu_blocks_per_row, int dn_blocks_per_row,
    hipStream_t stream);

} // namespace mi50
} // namespace medgemma
