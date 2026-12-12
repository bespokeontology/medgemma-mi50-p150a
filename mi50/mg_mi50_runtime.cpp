// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 3x AMD Instinct MI50 (TP=3 w/ KV replication for MedGemma 2 26B-A4B MoE & E4B) runtime.
#include "mg_mi50_runtime.hpp"
#include "mg_hlut4_pack.hpp"
#include "mg_kernels.hpp"
#include "mg_kvblk_cache.hpp"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace medgemma {

namespace {

constexpr int kPrefillChunk    = 576;
constexpr int kMaxDecodeBatch  = 8;
constexpr int kGlobalSplitK    = 32;

struct Hlut4DevWeight {
    uint32_t* q_idx64   = nullptr;
    uint16_t* scale_f16 = nullptr;
    mi50::DeviceHlut4Header64* d_hdr = nullptr;
    uint64_t sign_lo    = 0;
    uint64_t sign_hi    = 0;
    int rows            = 0;
    int cols_padded     = 0;
    int blocks_per_row  = 0;
    bool valid() const { return q_idx64 != nullptr && scale_f16 != nullptr && d_hdr != nullptr; }
};

struct LayerDeviceWeights {
    bool is_global    = false;
    bool is_kv_shared = false;
    bool k_eq_v       = false;
    int  head_dim     = 256;
    int  kv_heads     = 8;
    int  rope_angles  = 128;
    int  stored_slot  = 0;
    float layer_scalar = 1.0f;

    uint16_t* input_norm_w     = nullptr;
    uint16_t* post_attn_norm_w = nullptr;
    uint16_t* pre_ffn_norm_w   = nullptr;
    uint16_t* post_ffn_norm_w  = nullptr;
    uint16_t* pre_ffn2_norm_w  = nullptr; // 26B MoE branch
    uint16_t* post_ffn1_norm_w = nullptr; // 26B shared MLP branch
    uint16_t* post_ffn2_norm_w = nullptr; // 26B MoE branch

    uint16_t* q_proj = nullptr;
    uint16_t* k_proj = nullptr;
    uint16_t* v_proj = nullptr;
    uint16_t* o_proj = nullptr;
    uint16_t* q_norm = nullptr;
    uint16_t* k_norm = nullptr;

    // Dense MLP (E4B inter=10240) or Shared Dense MLP (26B inter=2112)
    uint16_t* gate_proj = nullptr;
    uint16_t* up_proj   = nullptr;
    uint16_t* down_proj = nullptr;

    // Packed WHT128-HLUT4 dense projections (when checkpoint is WHT128-HLUT4)
    Hlut4DevWeight q_hlut4;
    Hlut4DevWeight k_hlut4;
    Hlut4DevWeight v_hlut4;
    Hlut4DevWeight o_hlut4;
    Hlut4DevWeight gate_hlut4;
    Hlut4DevWeight up_hlut4;
    Hlut4DevWeight down_hlut4;

    // 26B-A4B MoE router & local sliced experts [128, ...]
    uint16_t* router_proj      = nullptr;
    uint16_t* router_scale     = nullptr;
    uint16_t* per_expert_scale = nullptr;
    uint16_t* moe_gate_up      = nullptr;
    uint16_t* moe_down         = nullptr;
    Hlut4DevWeight moe_gu_hlut4;
    Hlut4DevWeight moe_dn_hlut4;

    // E4B Per-Layer Embeddings (PLE)
    uint16_t* ple_gate      = nullptr;
    uint16_t* ple_proj      = nullptr;
    uint16_t* post_ple_norm = nullptr;

    // KV Cache (replicated across ranks at TP=3; shared layers alias source layer)
    uint16_t* k_cache = nullptr;
    uint16_t* v_cache = nullptr;
};

struct RankContext {
    int rank = 0;
    int gpu_id = 0;
    int world_size = 1;

    int q_start_head = 0;
    int local_q_heads = 0;
    int inter_start = 0;
    int inter_tp = 0;
    int moe_inter_start = 0;
    int local_moe_inter = 0;
    int local_moe_inter_pad128 = 0;
    int vocab_start = 0;
    int vocab_tp = 0;

    hipStream_t stream = nullptr;
    rocblas_handle blas = nullptr;
    std::vector<void*> allocs;

    float* d_cos_global = nullptr;
    float* d_sin_global = nullptr;
    float* d_cos_sliding = nullptr;
    float* d_sin_sliding = nullptr;

    uint16_t* d_final_norm_w = nullptr;
    uint16_t* d_lm_head_w    = nullptr;

    // E4B PLE root weights
    uint16_t* d_ple_model_proj_w = nullptr;
    uint16_t* d_ple_proj_norm_w  = nullptr;

    std::vector<LayerDeviceWeights> layers;

    float*    d_residual_f32    = nullptr;
    uint16_t* d_norm_bf16       = nullptr;
    uint16_t* d_q_bf16          = nullptr;
    uint16_t* d_k_bf16          = nullptr;
    uint16_t* d_v_bf16          = nullptr;
    uint16_t* d_attn_bf16       = nullptr;
    uint16_t* d_proj_bf16       = nullptr;
    float*    d_proj_f32        = nullptr;
    uint16_t* d_ar_bf16         = nullptr;
    uint16_t* d_shared_mlp_bf16 = nullptr;
    float*    d_shared_mlp_f32  = nullptr;
    uint16_t* d_gate_bf16       = nullptr;
    uint16_t* d_up_bf16         = nullptr;
    uint16_t* d_x_wht_f16       = nullptr;

    // MoE workspace
    int32_t*  d_top_ids         = nullptr;
    float*    d_top_weights     = nullptr;
    float*    d_moe_act_f32     = nullptr;
    uint16_t* d_moe_x_rot_f16   = nullptr;
    uint16_t* d_moe_act_rot_f16 = nullptr;

    // E4B PLE workspace
    uint16_t* d_ple_tok_bf16    = nullptr;
    uint16_t* d_ple_proj_bf16   = nullptr;
    uint16_t* d_ple_lmd_bf16    = nullptr;
    uint16_t* d_ple_g_bf16      = nullptr;

    float* d_split_o  = nullptr;
    float* d_split_ml = nullptr;

    float* d_logits_f32 = nullptr;
    std::vector<float> h_logits_f32;
};

template <typename T>
bool dev_alloc(RankContext& rc, size_t count, T*& ptr) {
    if (count == 0) {
        ptr = nullptr;
        return true;
    }
    void* p = nullptr;
    if (hipMalloc(&p, count * sizeof(T)) != hipSuccess) return false;
    rc.allocs.push_back(p);
    ptr = static_cast<T*>(p);
    return true;
}

struct ResolvedBf16 {
    const uint16_t* ptr = nullptr;
    std::vector<uint16_t> owned;
};

ResolvedBf16 resolve_bf16_weight(const SafeTensorsShards& shards,
                                 const std::string& full_name,
                                 uint32_t expected_cols)
{
    ResolvedBf16 out;
    if (shards.has(full_name)) {
        out.ptr = shards.at(full_name).as_bf16();
        return out;
    }
    std::string pfx = full_name;
    const std::string suf = ".weight";
    if (pfx.size() > suf.size() && pfx.compare(pfx.size() - suf.size(), suf.size(), suf) == 0) {
        pfx.resize(pfx.size() - suf.size());
    }
    const TensorView& tv_q = shards.at(pfx + ".q_idx64");
    const TensorView& tv_s = shards.at(pfx + ".scale_f16");
    const TensorView& tv_h = shards.at(pfx + ".cb_meta64");

    const auto* q_all = reinterpret_cast<const hlut4::PackedBlockIndices64*>(tv_q.as_u32());
    const uint16_t* s_all = tv_s.as_f16();
    const uint8_t* h_all = tv_h.as_u8();

    if (tv_h.shape.size() == 2 && tv_h.shape[0] > 0) {
        // 3D MoE tensor: [E, 64] cb_meta64
        const size_t E = static_cast<size_t>(tv_h.shape[0]);
        hlut4::MatrixHlut4Header64 hdr0{};
        std::memcpy(&hdr0, h_all, sizeof(hdr0));
        const uint32_t rows = hdr0.rows;
        const uint32_t cols_pad = hdr0.cols;
        const uint32_t cols_out = (expected_cols > 0 && expected_cols <= cols_pad) ? expected_cols : cols_pad;
        const size_t blks_per_exp = size_t(rows) * size_t(cols_pad / 128u);
        const size_t elems_per_exp = size_t(rows) * size_t(cols_out);
        out.owned.resize(E * elems_per_exp);
        for (size_t e = 0; e < E; ++e) {
            hlut4::MatrixHlut4Header64 hdr{};
            std::memcpy(&hdr, h_all + e * sizeof(hdr), sizeof(hdr));
            const auto rec = hlut4::dequantize_matrix_wht128_hlut4_soa(
                q_all + e * blks_per_exp, s_all + e * blks_per_exp, hdr);
            uint16_t* dst = out.owned.data() + e * elems_per_exp;
            for (uint32_t r = 0; r < rows; ++r) {
                const float* srow = rec.data() + size_t(r) * cols_pad;
                uint16_t* drow = dst + size_t(r) * cols_out;
                for (uint32_t c = 0; c < cols_out; ++c) {
                    drow[c] = f32_to_bf16_rne(srow[c]);
                }
            }
        }
        out.ptr = out.owned.data();
        return out;
    }

    hlut4::MatrixHlut4Header64 hdr{};
    std::memcpy(&hdr, h_all, sizeof(hdr));
    const uint32_t rows = hdr.rows;
    const uint32_t cols_pad = hdr.cols;
    const uint32_t cols_out = (expected_cols > 0 && expected_cols <= cols_pad) ? expected_cols : cols_pad;
    const auto rec = hlut4::dequantize_matrix_wht128_hlut4_soa(q_all, s_all, hdr);
    out.owned.resize(size_t(rows) * size_t(cols_out));
    for (uint32_t r = 0; r < rows; ++r) {
        const float* srow = rec.data() + size_t(r) * cols_pad;
        uint16_t* drow = out.owned.data() + size_t(r) * cols_out;
        for (uint32_t c = 0; c < cols_out; ++c) {
            drow[c] = f32_to_bf16_rne(srow[c]);
        }
    }
    out.ptr = out.owned.data();
    return out;
}

bool dev_upload_slice_rows_ptr(RankContext& rc, const uint16_t* src_base,
                               int row_start, int num_rows, int cols, uint16_t*& d_ptr)
{
    size_t elems = static_cast<size_t>(num_rows) * cols;
    if (!dev_alloc(rc, elems, d_ptr)) return false;
    const uint16_t* src = src_base + static_cast<size_t>(row_start) * cols;
    return hipMemcpy(d_ptr, src, elems * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess;
}

bool dev_upload_slice_rows(RankContext& rc, const TensorView& tv,
                           int row_start, int num_rows, int cols, uint16_t*& d_ptr)
{
    return dev_upload_slice_rows_ptr(rc, tv.as_bf16(), row_start, num_rows, cols, d_ptr);
}

bool dev_upload_slice_cols_ptr(RankContext& rc, const uint16_t* src,
                               int rows, int full_cols, int col_start, int num_cols, uint16_t*& d_ptr)
{
    size_t elems = static_cast<size_t>(rows) * num_cols;
    if (!dev_alloc(rc, elems, d_ptr)) return false;
    std::vector<uint16_t> tmp(elems);
    for (int r = 0; r < rows; ++r) {
        std::memcpy(tmp.data() + static_cast<size_t>(r) * num_cols,
                    src + static_cast<size_t>(r) * full_cols + col_start,
                    static_cast<size_t>(num_cols) * sizeof(uint16_t));
    }
    return hipMemcpy(d_ptr, tmp.data(), elems * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess;
}

bool dev_upload_moe_gate_up_slice_ptr(RankContext& rc, const uint16_t* src,
                                      int num_experts, int full_moe_inter, int H,
                                      int moe_start, int local_moe_inter, uint16_t*& d_ptr)
{
    const size_t exp_dst = size_t(2) * size_t(local_moe_inter) * size_t(H);
    const size_t total = size_t(num_experts) * exp_dst;
    if (!dev_alloc(rc, total, d_ptr)) return false;
    std::vector<uint16_t> tmp(total);
    const size_t exp_src = size_t(2) * size_t(full_moe_inter) * size_t(H);
    for (int e = 0; e < num_experts; ++e) {
        const uint16_t* es = src + size_t(e) * exp_src;
        uint16_t* ed = tmp.data() + size_t(e) * exp_dst;
        std::memcpy(ed, es + size_t(moe_start) * H, size_t(local_moe_inter) * H * sizeof(uint16_t));
        std::memcpy(ed + size_t(local_moe_inter) * H,
                    es + size_t(full_moe_inter + moe_start) * H,
                    size_t(local_moe_inter) * H * sizeof(uint16_t));
    }
    return hipMemcpy(d_ptr, tmp.data(), total * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess;
}

bool dev_upload_moe_down_slice_ptr(RankContext& rc, const uint16_t* src,
                                   int num_experts, int H, int full_moe_inter,
                                   int moe_start, int local_moe_inter, uint16_t*& d_ptr)
{
    const size_t exp_dst = size_t(H) * size_t(local_moe_inter);
    const size_t total = size_t(num_experts) * exp_dst;
    if (!dev_alloc(rc, total, d_ptr)) return false;
    std::vector<uint16_t> tmp(total);
    const size_t exp_src = size_t(H) * size_t(full_moe_inter);
    for (int e = 0; e < num_experts; ++e) {
        const uint16_t* es = src + size_t(e) * exp_src;
        uint16_t* ed = tmp.data() + size_t(e) * exp_dst;
        for (int r = 0; r < H; ++r) {
            std::memcpy(ed + size_t(r) * local_moe_inter,
                        es + size_t(r) * full_moe_inter + moe_start,
                        size_t(local_moe_inter) * sizeof(uint16_t));
        }
    }
    return hipMemcpy(d_ptr, tmp.data(), total * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess;
}

static_assert(sizeof(mi50::DeviceHlut4Header64) == sizeof(hlut4::MatrixHlut4Header64),
              "DeviceHlut4Header64 must match MatrixHlut4Header64 binary layout");

bool has_hlut4_tensor(const SafeTensorsShards& shards, const std::string& prefix) {
    return shards.has(prefix + ".q_idx64") &&
           shards.has(prefix + ".scale_f16") &&
           shards.has(prefix + ".cb_meta64");
}

bool dev_upload_hlut4_dense_rows(RankContext& rc, const SafeTensorsShards& shards,
                                 const std::string& prefix, int row_start, int num_rows,
                                 Hlut4DevWeight& out)
{
    if (!has_hlut4_tensor(shards, prefix)) return false;
    const auto tv_q  = shards.at(prefix + ".q_idx64");
    const auto tv_s  = shards.at(prefix + ".scale_f16");
    const auto tv_cb = shards.at(prefix + ".cb_meta64");
    hlut4::MatrixHlut4Header64 hdr{};
    std::memcpy(&hdr, tv_cb.as_u8(), sizeof(hdr));
    if (hdr.cols == 0u || (hdr.cols & 127u) != 0u) return false;
    const int nblk = int(hdr.cols / 128u);
    const size_t total_blks = size_t(num_rows) * size_t(nblk);
    if (!dev_alloc(rc, total_blks * 16u, out.q_idx64) ||
        !dev_alloc(rc, total_blks, out.scale_f16) ||
        !dev_alloc(rc, size_t(1), out.d_hdr)) {
        return false;
    }
    const size_t src_blk_off = size_t(row_start) * size_t(nblk);
    const uint32_t* q_src = tv_q.as_u32() + src_blk_off * 16u;
    const uint16_t* s_src = tv_s.as_f16() + src_blk_off;
    mi50::DeviceHlut4Header64 dhdr{};
    std::memcpy(&dhdr, &hdr, sizeof(dhdr));
    out.sign_lo = hdr.sign_seed_lo;
    out.sign_hi = hdr.sign_seed_hi;
    out.rows = num_rows;
    out.cols_padded = int(hdr.cols);
    out.blocks_per_row = nblk;
    return hipMemcpy(out.q_idx64, q_src, total_blks * 16u * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(out.scale_f16, s_src, total_blks * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(out.d_hdr, &dhdr, sizeof(dhdr), hipMemcpyHostToDevice) == hipSuccess;
}

bool dev_upload_hlut4_dense_cols(RankContext& rc, const SafeTensorsShards& shards,
                                 const std::string& prefix, int num_rows,
                                 int col_start, int local_cols, Hlut4DevWeight& out)
{
    if (!has_hlut4_tensor(shards, prefix)) return false;
    if ((col_start & 127) != 0 || (local_cols & 127) != 0) return false;
    const auto tv_q  = shards.at(prefix + ".q_idx64");
    const auto tv_s  = shards.at(prefix + ".scale_f16");
    const auto tv_cb = shards.at(prefix + ".cb_meta64");
    hlut4::MatrixHlut4Header64 hdr{};
    std::memcpy(&hdr, tv_cb.as_u8(), sizeof(hdr));
    if (hdr.cols == 0u || (hdr.cols & 127u) != 0u) return false;
    const int full_nblk = int(hdr.cols / 128u);
    const int blk_start = col_start / 128;
    const int loc_nblk  = local_cols / 128;
    if (blk_start + loc_nblk > full_nblk) return false;

    const size_t total_blks = size_t(num_rows) * size_t(loc_nblk);
    if (!dev_alloc(rc, total_blks * 16u, out.q_idx64) ||
        !dev_alloc(rc, total_blks, out.scale_f16) ||
        !dev_alloc(rc, size_t(1), out.d_hdr)) {
        return false;
    }
    const uint32_t* q_src = tv_q.as_u32();
    const uint16_t* s_src = tv_s.as_f16();
    std::vector<uint32_t> q_tmp(total_blks * 16u);
    std::vector<uint16_t> s_tmp(total_blks);
    for (int r = 0; r < num_rows; ++r) {
        const size_t src_b = size_t(r) * size_t(full_nblk) + size_t(blk_start);
        const size_t dst_b = size_t(r) * size_t(loc_nblk);
        std::memcpy(q_tmp.data() + dst_b * 16u, q_src + src_b * 16u,
                    size_t(loc_nblk) * 16u * sizeof(uint32_t));
        std::memcpy(s_tmp.data() + dst_b, s_src + src_b,
                    size_t(loc_nblk) * sizeof(uint16_t));
    }
    mi50::DeviceHlut4Header64 dhdr{};
    std::memcpy(&dhdr, &hdr, sizeof(dhdr));
    dhdr.cols = static_cast<uint32_t>(local_cols);
    out.sign_lo = hdr.sign_seed_lo;
    out.sign_hi = hdr.sign_seed_hi;
    out.rows = num_rows;
    out.cols_padded = local_cols;
    out.blocks_per_row = loc_nblk;
    return hipMemcpy(out.q_idx64, q_tmp.data(), q_tmp.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(out.scale_f16, s_tmp.data(), s_tmp.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(out.d_hdr, &dhdr, sizeof(dhdr), hipMemcpyHostToDevice) == hipSuccess;
}

bool dev_upload_moe_hlut4_gu_slice(RankContext& rc, const SafeTensorsShards& shards,
                                   const std::string& prefix, int num_experts,
                                   int full_moe_inter, int H, int moe_start, int local_moe_inter,
                                   Hlut4DevWeight& out)
{
    if (!has_hlut4_tensor(shards, prefix)) return false;
    const auto tv_q  = shards.at(prefix + ".q_idx64");
    const auto tv_s  = shards.at(prefix + ".scale_f16");
    const auto tv_cb = shards.at(prefix + ".cb_meta64");
    const int nblk = (H + 127) / 128;
    const size_t exp_src_blks = size_t(2) * size_t(full_moe_inter) * size_t(nblk);
    const size_t exp_dst_blks = size_t(2) * size_t(local_moe_inter) * size_t(nblk);
    const size_t total_blks   = size_t(num_experts) * exp_dst_blks;
    if (!dev_alloc(rc, total_blks * 16u, out.q_idx64) ||
        !dev_alloc(rc, total_blks, out.scale_f16) ||
        !dev_alloc(rc, size_t(num_experts), out.d_hdr)) {
        return false;
    }
    const uint32_t* q_src = tv_q.as_u32();
    const uint16_t* s_src = tv_s.as_f16();
    std::vector<uint32_t> q_tmp(total_blks * 16u);
    std::vector<uint16_t> s_tmp(total_blks);
    for (int e = 0; e < num_experts; ++e) {
        const size_t eb_src = size_t(e) * exp_src_blks;
        const size_t eb_dst = size_t(e) * exp_dst_blks;
        const size_t slice_blks = size_t(local_moe_inter) * size_t(nblk);
        const size_t g_off = eb_src + size_t(moe_start) * size_t(nblk);
        const size_t u_off = eb_src + size_t(full_moe_inter + moe_start) * size_t(nblk);
        std::memcpy(q_tmp.data() + eb_dst * 16u, q_src + g_off * 16u, slice_blks * 16u * sizeof(uint32_t));
        std::memcpy(q_tmp.data() + (eb_dst + slice_blks) * 16u, q_src + u_off * 16u, slice_blks * 16u * sizeof(uint32_t));
        std::memcpy(s_tmp.data() + eb_dst, s_src + g_off, slice_blks * sizeof(uint16_t));
        std::memcpy(s_tmp.data() + eb_dst + slice_blks, s_src + u_off, slice_blks * sizeof(uint16_t));
    }
    out.rows = 2 * local_moe_inter;
    out.cols_padded = nblk * 128;
    out.blocks_per_row = nblk;
    return hipMemcpy(out.q_idx64, q_tmp.data(), q_tmp.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(out.scale_f16, s_tmp.data(), s_tmp.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(out.d_hdr, tv_cb.as_u8(), size_t(num_experts) * sizeof(mi50::DeviceHlut4Header64), hipMemcpyHostToDevice) == hipSuccess;
}

bool dev_upload_moe_hlut4_dn_slice(RankContext& rc, const SafeTensorsShards& shards,
                                   const std::string& prefix, int num_experts,
                                   int H, int full_moe_inter, int moe_start, int local_moe_inter_pad128,
                                   Hlut4DevWeight& out)
{
    if (!has_hlut4_tensor(shards, prefix)) return false;
    if ((moe_start & 127) != 0 || (local_moe_inter_pad128 & 127) != 0) return false;
    const auto tv_q  = shards.at(prefix + ".q_idx64");
    const auto tv_s  = shards.at(prefix + ".scale_f16");
    const auto tv_cb = shards.at(prefix + ".cb_meta64");
    const int full_nblk = ((full_moe_inter + 127) / 128);
    const int blk_start = moe_start / 128;
    const int loc_nblk  = local_moe_inter_pad128 / 128;
    if (blk_start + loc_nblk > full_nblk) return false;

    const size_t exp_src_blks = size_t(H) * size_t(full_nblk);
    const size_t exp_dst_blks = size_t(H) * size_t(loc_nblk);
    const size_t total_blks   = size_t(num_experts) * exp_dst_blks;
    if (!dev_alloc(rc, total_blks * 16u, out.q_idx64) ||
        !dev_alloc(rc, total_blks, out.scale_f16) ||
        !dev_alloc(rc, size_t(num_experts), out.d_hdr)) {
        return false;
    }
    const uint32_t* q_src = tv_q.as_u32();
    const uint16_t* s_src = tv_s.as_f16();
    std::vector<uint32_t> q_tmp(total_blks * 16u);
    std::vector<uint16_t> s_tmp(total_blks);
    for (int e = 0; e < num_experts; ++e) {
        const size_t eb_src = size_t(e) * exp_src_blks;
        const size_t eb_dst = size_t(e) * exp_dst_blks;
        for (int r = 0; r < H; ++r) {
            const size_t sb = eb_src + size_t(r) * size_t(full_nblk) + size_t(blk_start);
            const size_t db = eb_dst + size_t(r) * size_t(loc_nblk);
            std::memcpy(q_tmp.data() + db * 16u, q_src + sb * 16u, size_t(loc_nblk) * 16u * sizeof(uint32_t));
            std::memcpy(s_tmp.data() + db, s_src + sb, size_t(loc_nblk) * sizeof(uint16_t));
        }
    }
    out.rows = H;
    out.cols_padded = local_moe_inter_pad128;
    out.blocks_per_row = loc_nblk;
    return hipMemcpy(out.q_idx64, q_tmp.data(), q_tmp.size() * sizeof(uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(out.scale_f16, s_tmp.data(), s_tmp.size() * sizeof(uint16_t), hipMemcpyHostToDevice) == hipSuccess &&
           hipMemcpy(out.d_hdr, tv_cb.as_u8(), size_t(num_experts) * sizeof(mi50::DeviceHlut4Header64), hipMemcpyHostToDevice) == hipSuccess;
}

bool blas_bf16_gemm_nt(rocblas_handle blas, int M, int N, int K,
                       const uint16_t* d_X, const uint16_t* d_W_nk, uint16_t* d_Y,
                       float alpha = 1.0f)
{
    float beta = 0.0f;
    rocblas_status st = rocblas_gemm_ex(
        blas,
        rocblas_operation_transpose,
        rocblas_operation_none,
        N, M, K,
        &alpha,
        d_W_nk, rocblas_datatype_bf16_r, K,
        d_X,    rocblas_datatype_bf16_r, K,
        &beta,
        d_Y,    rocblas_datatype_bf16_r, N,
        d_Y,    rocblas_datatype_bf16_r, N,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0);
    return st == rocblas_status_success;
}

bool blas_bf16_gemm_nt_f32(rocblas_handle blas, int M, int N, int K,
                           const uint16_t* d_X, const uint16_t* d_W_nk, float* d_Y_f32,
                           float alpha = 1.0f)
{
    float beta = 0.0f;
    rocblas_status st = rocblas_gemm_ex(
        blas,
        rocblas_operation_transpose,
        rocblas_operation_none,
        N, M, K,
        &alpha,
        d_W_nk,  rocblas_datatype_bf16_r, K,
        d_X,     rocblas_datatype_bf16_r, K,
        &beta,
        d_Y_f32, rocblas_datatype_f32_r, N,
        d_Y_f32, rocblas_datatype_f32_r, N,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0);
    return st == rocblas_status_success;
}

void build_rope_tables(const ModelSpec& spec, bool is_global, int max_ctx,
                       std::vector<float>& cos_tbl, std::vector<float>& sin_tbl)
{
    const int head_dim = is_global ? spec.global_head_dim : spec.head_dim;
    const int angles   = is_global ? spec.rope_angles(5) : spec.rope_angles(0);
    cos_tbl.resize(static_cast<size_t>(max_ctx) * angles);
    sin_tbl.resize(static_cast<size_t>(max_ctx) * angles);
    const double theta = is_global ? double(spec.rope_theta_global) : double(spec.rope_theta_sliding);

    for (int pos = 0; pos < max_ctx; ++pos) {
        const double p = static_cast<double>(pos);
        for (int i = 0; i < angles; ++i) {
            const double exponent = static_cast<double>(2 * i) / static_cast<double>(head_dim);
            const double freq = 1.0 / std::pow(theta, exponent);
            const double ang = p * freq;
            cos_tbl[static_cast<size_t>(pos) * angles + i] = static_cast<float>(std::cos(ang));
            sin_tbl[static_cast<size_t>(pos) * angles + i] = static_cast<float>(std::sin(ang));
        }
    }
}

uint64_t fnv1a_tokens(const std::vector<int32_t>& toks) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t t : toks) {
        uint32_t v = static_cast<uint32_t>(t);
        for (int b = 0; b < 4; ++b) {
            h ^= (v >> (b * 8)) & 0xFFu;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

} // namespace

struct MgMi50Runtime::Impl {
    ModelSpec spec;
    SafeTensorsShards shards;
    MgViT vit;
    std::vector<int> gpu_ids;
    int world_size = 1;
    int max_context = 8192;
    int cur_kv_len = 0;
    uint64_t last_hash = 0;
    bool ok = false;
    bool use_fused_periln_wht128 = false;

    const uint16_t* embed_table_host = nullptr;
    const uint16_t* ple_table_host = nullptr;
    mi50::HostRingAllReduceSlot host_ar_slot;
    std::vector<RankContext> ranks;
    std::mutex exec_mu;

    // Persistent TP rank worker threads (spawned once in init(), joined in shutdown())
    std::vector<std::thread> rank_threads_;
    std::mutex worker_mtx_;
    std::condition_variable worker_cv_;
    std::condition_variable worker_done_cv_;
    bool workers_stop_ = false;
    uint64_t work_epoch_ = 0;
    int workers_pending_ = 0;
    int step_M_ = 0;
    int step_pos_start_ = 0;
    const float* step_emb_ = nullptr;
    const int32_t* step_tid_ = nullptr;
    bool step_want_logits_ = false;
    int step_bidir_start_ = 0;
    int step_bidir_end_ = 0;

    ~Impl() { shutdown(); }

    void start_rank_workers() {
        stop_rank_workers();
        if (world_size <= 1 || ranks.size() != static_cast<size_t>(world_size)) return;
        workers_stop_ = false;
        work_epoch_ = 0;
        workers_pending_ = 0;
        rank_threads_.reserve(static_cast<size_t>(world_size));
        for (int r = 0; r < world_size; ++r) {
            rank_threads_.emplace_back([this, r]() {
                RankContext& rc = ranks[static_cast<size_t>(r)];
                (void)hipSetDevice(rc.gpu_id);
                uint64_t seen_epoch = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(worker_mtx_);
                    worker_cv_.wait(lk, [&]() { return workers_stop_ || work_epoch_ != seen_epoch; });
                    if (workers_stop_) break;
                    seen_epoch = work_epoch_;
                    const int M = step_M_;
                    const int pos_start = step_pos_start_;
                    const float* emb_ptr = step_emb_;
                    const int32_t* tid_ptr = step_tid_;
                    const bool want_logits = step_want_logits_;
                    const int bidir_start = step_bidir_start_;
                    const int bidir_end = step_bidir_end_;
                    lk.unlock();

                    forward_tokens_on_rank(rc, M, pos_start, emb_ptr, tid_ptr, bidir_start, bidir_end);
                    if (want_logits) compute_last_logits_on_rank(rc, M - 1);

                    lk.lock();
                    if (--workers_pending_ == 0) {
                        worker_done_cv_.notify_one();
                    }
                }
            });
        }
    }

    void stop_rank_workers() {
        if (!rank_threads_.empty()) {
            {
                std::lock_guard<std::mutex> lk(worker_mtx_);
                workers_stop_ = true;
            }
            worker_cv_.notify_all();
            for (auto& th : rank_threads_) {
                if (th.joinable()) th.join();
            }
            rank_threads_.clear();
        }
        workers_stop_ = false;
        workers_pending_ = 0;
    }

    void run_parallel_ranks(int M, int pos_start, const float* emb_ptr,
                            const int32_t* tid_ptr, bool want_logits,
                            int bidir_start = 0, int bidir_end = 0)
    {
        if (world_size == 1 || rank_threads_.size() != static_cast<size_t>(world_size)) {
            if (world_size == 1) {
                forward_tokens_on_rank(ranks[0], M, pos_start, emb_ptr, tid_ptr, bidir_start, bidir_end);
                if (want_logits) compute_last_logits_on_rank(ranks[0], M - 1);
                return;
            }
            std::vector<std::thread> workers;
            workers.reserve(size_t(world_size));
            for (int r = 0; r < world_size; ++r) {
                workers.emplace_back([&, r]() {
                    forward_tokens_on_rank(ranks[size_t(r)], M, pos_start, emb_ptr, tid_ptr, bidir_start, bidir_end);
                    if (want_logits) compute_last_logits_on_rank(ranks[size_t(r)], M - 1);
                });
            }
            for (auto& th : workers) th.join();
            return;
        }
        {
            std::lock_guard<std::mutex> lk(worker_mtx_);
            step_M_ = M;
            step_pos_start_ = pos_start;
            step_emb_ = emb_ptr;
            step_tid_ = tid_ptr;
            step_want_logits_ = want_logits;
            step_bidir_start_ = bidir_start;
            step_bidir_end_ = bidir_end;
            workers_pending_ = world_size;
            ++work_epoch_;
        }
        worker_cv_.notify_all();
        std::unique_lock<std::mutex> lk(worker_mtx_);
        worker_done_cv_.wait(lk, [&]() { return workers_pending_ == 0; });
    }

    void shutdown() {
        stop_rank_workers();
        for (auto& rc : ranks) {
            (void)hipSetDevice(rc.gpu_id);
            if (rc.blas) {
                rocblas_destroy_handle(rc.blas);
                rc.blas = nullptr;
            }
            if (rc.stream) {
                (void)hipStreamDestroy(rc.stream);
                rc.stream = nullptr;
            }
            for (void* p : rc.allocs) {
                if (p) (void)hipFree(p);
            }
            rc.allocs.clear();
            rc.layers.clear();
        }
        ranks.clear();
        vit.release();
        host_ar_slot.free_all();
        shards.close();
        ok = false;
        cur_kv_len = 0;
    }

    void run_linear(RankContext& rc, int M, int N, int K,
                    const uint16_t* d_x, const uint16_t* d_w, uint16_t* d_y,
                    float alpha = 1.0f)
    {
        if (M <= 4) {
            mi50::launch_bf16_gemv_m(d_x, d_w, d_y, M, N, K, alpha, 0, rc.stream);
        } else {
            blas_bf16_gemm_nt(rc.blas, M, N, K, d_x, d_w, d_y, alpha);
        }
    }

    void run_linear_f32(RankContext& rc, int M, int N, int K,
                        const uint16_t* d_x, const uint16_t* d_w, float* d_y_f32,
                        float alpha = 1.0f)
    {
        if (M <= 4) {
            mi50::launch_bf16_gemv_m_f32(d_x, d_w, d_y_f32, M, N, K, alpha, rc.stream);
        } else {
            blas_bf16_gemm_nt_f32(rc.blas, M, N, K, d_x, d_w, d_y_f32, alpha);
        }
    }

    void forward_tokens_on_rank(RankContext& rc,
                                int M, int pos_start,
                                const float* h_embeds_f32,
                                const int32_t* h_token_ids,
                                int bidir_start = 0,
                                int bidir_end = 0)
    {
        (void)hipSetDevice(rc.gpu_id);
        const int H = spec.hidden_size;
        const float eps = spec.rms_norm_eps;
        const float attn_scale = spec.attn_scale; // 1.0f for Gemma 4
        const int new_kv_len = pos_start + M;

        static_assert(MedGemma2_26bMi50LdsBudget::kTotalLdsUsedBytes <= MedGemma2_26bMi50LdsBudget::kLdsCapacityBytes,
                      "MI50 x_rot + D=512 K/V tile must fit in 64 KiB LDS");

        (void)hipMemcpyAsync(rc.d_residual_f32, h_embeds_f32,
                             static_cast<size_t>(M) * H * sizeof(float),
                             hipMemcpyHostToDevice, rc.stream);

        // Precompute E4B Per-Layer Embeddings (PLE) for this chunk
        if (spec.ple_dim > 0 && ple_table_host != nullptr && h_token_ids != nullptr) {
            const int L = spec.num_layers;
            const int P = spec.ple_dim;
            const size_t row_stride = size_t(L) * size_t(P);
            std::vector<uint16_t> h_ple_tok(static_cast<size_t>(M) * row_stride);
            for (int m = 0; m < M; ++m) {
                const int32_t tid = std::max(0, std::min(spec.vocab_size - 1, h_token_ids[m]));
                std::memcpy(h_ple_tok.data() + static_cast<size_t>(m) * row_stride,
                            ple_table_host + static_cast<size_t>(tid) * row_stride,
                            row_stride * sizeof(uint16_t));
            }
            (void)hipMemcpyAsync(rc.d_ple_tok_bf16, h_ple_tok.data(),
                                 h_ple_tok.size() * sizeof(uint16_t),
                                 hipMemcpyHostToDevice, rc.stream);
            mi50::launch_f32_to_bf16(rc.d_residual_f32, rc.d_norm_bf16, int64_t(M) * H, rc.stream);
            run_linear(rc, M, L * P, H, rc.d_norm_bf16, rc.d_ple_model_proj_w, rc.d_ple_proj_bf16,
                       1.0f / std::sqrt(float(H)));
            mi50::launch_head_rmsnorm_rope_bf16(rc.d_ple_proj_bf16, rc.d_ple_proj_norm_w,
                                                nullptr, nullptr, M, L, P, 0, 0, eps, false, rc.stream);
            const float tok_scale = std::sqrt(float(P));
            const float comb_scale = 1.0f / std::sqrt(2.0f);
            mi50::launch_ple_combine_transpose_bf16(rc.d_ple_proj_bf16, rc.d_ple_tok_bf16,
                                                    rc.d_ple_lmd_bf16, M, L, P,
                                                    tok_scale, comb_scale, rc.stream);
        }

        for (int l = 0; l < spec.num_layers; ++l) {
            const LayerDeviceWeights& lw = rc.layers[size_t(l)];
            const int D = lw.head_dim;
            const int KVH = lw.kv_heads;
            const float* cos_t = lw.is_global ? rc.d_cos_global : rc.d_cos_sliding;
            const float* sin_t = lw.is_global ? rc.d_sin_global : rc.d_sin_sliding;

            // 1. Pre-Attention RMSNorm (direct w: unit_offset=false) + optional fused WHT128
            if (lw.q_hlut4.valid() && rc.d_x_wht_f16 != nullptr && (H % 128) == 0) {
                mi50::launch_rmsnorm_wht128_lds_f32_to_f16(
                    rc.d_residual_f32, lw.input_norm_w, rc.d_norm_bf16, rc.d_x_wht_f16,
                    lw.q_hlut4.sign_lo, lw.q_hlut4.sign_hi, M, H, eps, false, rc.stream);
            } else if (use_fused_periln_wht128 && rc.d_x_wht_f16 != nullptr && (H % 128) == 0) {
                const uint64_t s_lo = 0x4D47325748543132ULL ^ (uint64_t(l + 1) * 0x9E3779B97F4A7C15ULL);
                const uint64_t s_hi = 0x4D47325748543132ULL ^ (uint64_t(l + 1) * 0xBF58476D1CE4E5B9ULL);
                mi50::launch_rmsnorm_wht128_lds_f32_to_f16(
                    rc.d_residual_f32, lw.input_norm_w, rc.d_norm_bf16, rc.d_x_wht_f16,
                    s_lo, s_hi, M, H, eps, false, rc.stream);
            } else {
                mi50::launch_rmsnorm_f32_to_bf16(rc.d_residual_f32, lw.input_norm_w,
                                                 rc.d_norm_bf16, M, H, eps, false, rc.stream);
            }

            // 2. Q (and K/V if not KV-shared) + Gemma 4 q_norm / k_norm / weightless v_norm
            if (lw.q_hlut4.valid() && rc.d_x_wht_f16 != nullptr) {
                mi50::launch_hlut4_gemv_fdot2(rc.d_x_wht_f16, lw.q_hlut4.q_idx64,
                                              lw.q_hlut4.scale_f16, lw.q_hlut4.d_hdr,
                                              rc.d_q_bf16, M, rc.local_q_heads * D, H,
                                              1.0f, 0, rc.stream);
            } else {
                run_linear(rc, M, rc.local_q_heads * D, H, rc.d_norm_bf16, lw.q_proj, rc.d_q_bf16);
            }
            mi50::launch_head_rmsnorm_rope_bf16(rc.d_q_bf16, lw.q_norm, cos_t, sin_t,
                                                M, rc.local_q_heads, D, lw.rope_angles,
                                                pos_start, eps, false, rc.stream);

            const int ring_mask = lw.is_global ? 0 : spec.sliding_ring_mask;
            const int win_size  = lw.is_global ? 0 : spec.sliding_window;
            if (!lw.is_kv_shared) {
                if (lw.k_hlut4.valid() && rc.d_x_wht_f16 != nullptr) {
                    mi50::launch_wht128_bf16_to_f16(rc.d_norm_bf16, rc.d_x_wht_f16,
                                                   lw.k_hlut4.sign_lo, lw.k_hlut4.sign_hi,
                                                   M, H, rc.stream);
                    mi50::launch_hlut4_gemv_fdot2(rc.d_x_wht_f16, lw.k_hlut4.q_idx64,
                                                  lw.k_hlut4.scale_f16, lw.k_hlut4.d_hdr,
                                                  rc.d_k_bf16, M, KVH * D, H, 1.0f, 0, rc.stream);
                } else {
                    run_linear(rc, M, KVH * D, H, rc.d_norm_bf16, lw.k_proj, rc.d_k_bf16);
                }
                if (lw.k_eq_v) {
                    (void)hipMemcpyAsync(rc.d_v_bf16, rc.d_k_bf16,
                                         static_cast<size_t>(M) * KVH * D * sizeof(uint16_t),
                                         hipMemcpyDeviceToDevice, rc.stream);
                } else if (lw.v_hlut4.valid() && rc.d_x_wht_f16 != nullptr) {
                    mi50::launch_wht128_bf16_to_f16(rc.d_norm_bf16, rc.d_x_wht_f16,
                                                   lw.v_hlut4.sign_lo, lw.v_hlut4.sign_hi,
                                                   M, H, rc.stream);
                    mi50::launch_hlut4_gemv_fdot2(rc.d_x_wht_f16, lw.v_hlut4.q_idx64,
                                                  lw.v_hlut4.scale_f16, lw.v_hlut4.d_hdr,
                                                  rc.d_v_bf16, M, KVH * D, H, 1.0f, 0, rc.stream);
                } else {
                    run_linear(rc, M, KVH * D, H, rc.d_norm_bf16, lw.v_proj, rc.d_v_bf16);
                }
                mi50::launch_head_rmsnorm_rope_bf16(rc.d_k_bf16, lw.k_norm, cos_t, sin_t,
                                                    M, KVH, D, lw.rope_angles,
                                                    pos_start, eps, false, rc.stream);
                mi50::launch_head_rmsnorm_rope_bf16(rc.d_v_bf16, nullptr, nullptr, nullptr,
                                                    M, KVH, D, 0, pos_start, eps, false, rc.stream);
                mi50::launch_kv_scatter_bf16(rc.d_k_bf16, rc.d_v_bf16,
                                             lw.k_cache, lw.v_cache,
                                             M, pos_start, KVH * D, ring_mask, rc.stream);
            }

            // 3. Flash-GQA w/ TP=3 KV head replication mapping + dynamic split-K (up to 32)
            const int gqa_group = spec.num_q_heads / KVH;
            if (M <= 4 && lw.is_global && new_kv_len > 64) {
                const int splits = (new_kv_len <= 128) ? 4 : ((new_kv_len <= 1024) ? 16 : kGlobalSplitK);
                mi50::launch_gqa_decode_splitk_bf16(rc.d_q_bf16, lw.k_cache, lw.v_cache,
                                                    rc.d_split_o, rc.d_split_ml,
                                                    M, pos_start, new_kv_len,
                                                    rc.local_q_heads, KVH, D,
                                                    attn_scale, splits, rc.stream,
                                                    rc.q_start_head, gqa_group);
                mi50::launch_gqa_splitk_reduce_bf16(rc.d_split_o, rc.d_split_ml,
                                                    rc.d_attn_bf16, M, rc.local_q_heads, D,
                                                    splits, rc.stream);
            } else {
                const int bs = (!lw.is_global && spec.use_bidirectional_vision) ? bidir_start : 0;
                const int be = (!lw.is_global && spec.use_bidirectional_vision) ? bidir_end : 0;
                mi50::launch_gqa_prefill_bf16(rc.d_q_bf16, lw.k_cache, lw.v_cache,
                                              rc.d_attn_bf16, M, pos_start, new_kv_len,
                                              rc.local_q_heads, KVH, D,
                                              win_size, ring_mask, attn_scale, rc.stream,
                                              rc.q_start_head, gqa_group, bs, be);
            }

            // 4. o_proj + HostRingAllReduce(FP32) + Post-Attn RMSNorm + Residual
            if (lw.o_hlut4.valid() && rc.d_x_wht_f16 != nullptr) {
                mi50::launch_wht128_bf16_to_f16(rc.d_attn_bf16, rc.d_x_wht_f16,
                                               lw.o_hlut4.sign_lo, lw.o_hlut4.sign_hi,
                                               M, rc.local_q_heads * D, rc.stream);
                mi50::launch_hlut4_gemv_fdot2_f32(rc.d_x_wht_f16, lw.o_hlut4.q_idx64,
                                                  lw.o_hlut4.scale_f16, lw.o_hlut4.d_hdr,
                                                  rc.d_proj_f32, M, H, rc.local_q_heads * D,
                                                  1.0f, rc.stream);
            } else {
                run_linear_f32(rc, M, H, rc.local_q_heads * D, rc.d_attn_bf16, lw.o_proj, rc.d_proj_f32);
            }
            if (world_size > 1) {
                host_ar_slot.allreduce_f32(rc.rank, rc.d_proj_f32, rc.d_proj_f32,
                                           static_cast<size_t>(M) * H, rc.stream);
            }
            mi50::launch_rmsnorm_f32_add_scale_f32(rc.d_proj_f32, lw.post_attn_norm_w,
                                                   rc.d_residual_f32, M, H, eps, 1.0f, false, rc.stream);

            // 5. FFN / MoE Block
            if (spec.enable_moe_block) {
                // 5a. Shared Dense MLP (inter=2112, 704/rank)
                mi50::launch_rmsnorm_f32_to_bf16(rc.d_residual_f32, lw.pre_ffn_norm_w,
                                                 rc.d_norm_bf16, M, H, eps, false, rc.stream);
                run_linear(rc, M, rc.inter_tp, H, rc.d_norm_bf16, lw.gate_proj, rc.d_gate_bf16);
                run_linear(rc, M, rc.inter_tp, H, rc.d_norm_bf16, lw.up_proj,   rc.d_up_bf16);
                mi50::launch_geglu_tanh_bf16(rc.d_gate_bf16, rc.d_up_bf16, rc.d_gate_bf16,
                                             static_cast<int64_t>(M) * rc.inter_tp, rc.stream);
                run_linear_f32(rc, M, H, rc.inter_tp, rc.d_gate_bf16, lw.down_proj, rc.d_proj_f32);
                if (world_size > 1) {
                    host_ar_slot.allreduce_f32(rc.rank, rc.d_proj_f32, rc.d_proj_f32,
                                               static_cast<size_t>(M) * H, rc.stream);
                }
                mi50::launch_rmsnorm_f32_to_f32(rc.d_proj_f32, lw.post_ffn1_norm_w, rc.d_shared_mlp_f32,
                                              M, H, eps, false, rc.stream);

                // 5b. Routed Top-8 MoE (128 experts, zero-scratch packed HLUT4 or BF16 decode kernel)
                mi50::launch_gemma4_router_topk_bf16(rc.d_residual_f32, nullptr,
                                                     lw.router_proj, lw.router_scale,
                                                     lw.per_expert_scale, rc.d_top_ids,
                                                     rc.d_top_weights, M, H,
                                                     spec.num_experts, spec.top_k_experts,
                                                     eps, rc.stream);
                mi50::launch_rmsnorm_f32_to_bf16(rc.d_residual_f32, lw.pre_ffn2_norm_w,
                                                 rc.d_norm_bf16, M, H, eps, false, rc.stream);
                for (int m = 0; m < M; ++m) {
                    if (lw.moe_gu_hlut4.valid() && lw.moe_dn_hlut4.valid()) {
                        mi50::launch_moe_hlut4_decode_m1_f32(
                            rc.d_norm_bf16 + static_cast<size_t>(m) * H,
                            lw.moe_gu_hlut4.q_idx64, lw.moe_gu_hlut4.scale_f16, lw.moe_gu_hlut4.d_hdr,
                            lw.moe_dn_hlut4.q_idx64, lw.moe_dn_hlut4.scale_f16, lw.moe_dn_hlut4.d_hdr,
                            rc.d_top_ids + static_cast<size_t>(m) * spec.top_k_experts,
                            rc.d_top_weights + static_cast<size_t>(m) * spec.top_k_experts,
                            rc.d_proj_f32 + static_cast<size_t>(m) * H,
                            rc.d_moe_act_f32, rc.d_moe_x_rot_f16, rc.d_moe_act_rot_f16,
                            spec.top_k_experts, H, rc.local_moe_inter, rc.local_moe_inter_pad128,
                            2 * rc.local_moe_inter, lw.moe_gu_hlut4.blocks_per_row,
                            lw.moe_dn_hlut4.blocks_per_row, rc.stream);
                    } else {
                        mi50::launch_moe_expert_decode_m1_f32(
                            rc.d_norm_bf16 + static_cast<size_t>(m) * H,
                            lw.moe_gate_up, lw.moe_down,
                            rc.d_top_ids + static_cast<size_t>(m) * spec.top_k_experts,
                            rc.d_top_weights + static_cast<size_t>(m) * spec.top_k_experts,
                            rc.d_proj_f32 + static_cast<size_t>(m) * H,
                            rc.d_moe_act_f32, spec.top_k_experts, H, rc.local_moe_inter, rc.stream);
                    }
                }
                if (world_size > 1) {
                    host_ar_slot.allreduce_f32(rc.rank, rc.d_proj_f32, rc.d_proj_f32,
                                               static_cast<size_t>(M) * H, rc.stream);
                }
                mi50::launch_rmsnorm_f32_to_f32(rc.d_proj_f32, lw.post_ffn2_norm_w, rc.d_proj_f32,
                                              M, H, eps, false, rc.stream);

                // 5c. Sum branches in FP32 + Post-FFN RMSNorm + Residual + LayerScalar
                mi50::launch_add_f32(rc.d_shared_mlp_f32, rc.d_proj_f32, int64_t(M) * H, rc.stream);
                mi50::launch_rmsnorm_f32_add_scale_f32(rc.d_shared_mlp_f32, lw.post_ffn_norm_w,
                                                       rc.d_residual_f32, M, H, eps, lw.layer_scalar,
                                                       false, rc.stream);
            } else {
                // E4B Dense FFN + optional PLE
                if (lw.gate_hlut4.valid() && lw.up_hlut4.valid() && lw.down_hlut4.valid() &&
                    rc.d_x_wht_f16 != nullptr && (H % 128) == 0) {
                    mi50::launch_rmsnorm_wht128_lds_f32_to_f16(
                        rc.d_residual_f32, lw.pre_ffn_norm_w, rc.d_norm_bf16, rc.d_x_wht_f16,
                        lw.gate_hlut4.sign_lo, lw.gate_hlut4.sign_hi, M, H, eps, false, rc.stream);
                    mi50::launch_hlut4_gemv_fdot2(rc.d_x_wht_f16, lw.gate_hlut4.q_idx64,
                                                  lw.gate_hlut4.scale_f16, lw.gate_hlut4.d_hdr,
                                                  rc.d_gate_bf16, M, rc.inter_tp, H, 1.0f, 0, rc.stream);
                    mi50::launch_wht128_bf16_to_f16(rc.d_norm_bf16, rc.d_x_wht_f16,
                                                   lw.up_hlut4.sign_lo, lw.up_hlut4.sign_hi,
                                                   M, H, rc.stream);
                    mi50::launch_hlut4_gemv_fdot2(rc.d_x_wht_f16, lw.up_hlut4.q_idx64,
                                                  lw.up_hlut4.scale_f16, lw.up_hlut4.d_hdr,
                                                  rc.d_up_bf16, M, rc.inter_tp, H, 1.0f, 0, rc.stream);
                    mi50::launch_geglu_tanh_bf16(rc.d_gate_bf16, rc.d_up_bf16, rc.d_gate_bf16,
                                                 static_cast<int64_t>(M) * rc.inter_tp, rc.stream);
                    mi50::launch_wht128_bf16_to_f16(rc.d_gate_bf16, rc.d_x_wht_f16,
                                                   lw.down_hlut4.sign_lo, lw.down_hlut4.sign_hi,
                                                   M, rc.inter_tp, rc.stream);
                    mi50::launch_hlut4_gemv_fdot2_f32(rc.d_x_wht_f16, lw.down_hlut4.q_idx64,
                                                      lw.down_hlut4.scale_f16, lw.down_hlut4.d_hdr,
                                                      rc.d_proj_f32, M, H, rc.inter_tp, 1.0f, rc.stream);
                } else {
                    mi50::launch_rmsnorm_f32_to_bf16(rc.d_residual_f32, lw.pre_ffn_norm_w,
                                                     rc.d_norm_bf16, M, H, eps, false, rc.stream);
                    run_linear(rc, M, rc.inter_tp, H, rc.d_norm_bf16, lw.gate_proj, rc.d_gate_bf16);
                    run_linear(rc, M, rc.inter_tp, H, rc.d_norm_bf16, lw.up_proj,   rc.d_up_bf16);
                    mi50::launch_geglu_tanh_bf16(rc.d_gate_bf16, rc.d_up_bf16, rc.d_gate_bf16,
                                                 static_cast<int64_t>(M) * rc.inter_tp, rc.stream);
                    run_linear_f32(rc, M, H, rc.inter_tp, rc.d_gate_bf16, lw.down_proj, rc.d_proj_f32);
                }

                if (world_size > 1) {
                    host_ar_slot.allreduce_f32(rc.rank, rc.d_proj_f32, rc.d_proj_f32,
                                               static_cast<size_t>(M) * H, rc.stream);
                }
                const float ffn_scale = (spec.ple_dim > 0) ? 1.0f : lw.layer_scalar;
                mi50::launch_rmsnorm_f32_add_scale_f32(rc.d_proj_f32, lw.post_ffn_norm_w,
                                                       rc.d_residual_f32, M, H, eps, ffn_scale,
                                                       false, rc.stream);

                if (spec.ple_dim > 0) {
                    const int P = spec.ple_dim;
                    mi50::launch_f32_to_bf16(rc.d_residual_f32, rc.d_norm_bf16, int64_t(M) * H, rc.stream);
                    run_linear(rc, M, P, H, rc.d_norm_bf16, lw.ple_gate, rc.d_ple_g_bf16);
                    const uint16_t* ple_l = rc.d_ple_lmd_bf16 + static_cast<size_t>(l) * M * P;
                    mi50::launch_geglu_tanh_bf16(rc.d_ple_g_bf16, ple_l, rc.d_ple_g_bf16, int64_t(M) * P, rc.stream);
                    run_linear_f32(rc, M, H, P, rc.d_ple_g_bf16, lw.ple_proj, rc.d_proj_f32);
                    mi50::launch_rmsnorm_f32_add_scale_f32(rc.d_proj_f32, lw.post_ple_norm,
                                                           rc.d_residual_f32, M, H, eps, lw.layer_scalar,
                                                           false, rc.stream);
                }
            }
        }

        (void)hipStreamSynchronize(rc.stream);
    }

    void compute_last_logits_on_rank(RankContext& rc, int last_row_idx) {
        (void)hipSetDevice(rc.gpu_id);
        const int H = spec.hidden_size;
        const float* d_last_res = rc.d_residual_f32 + static_cast<size_t>(last_row_idx) * H;
        mi50::launch_rmsnorm_f32_to_bf16(d_last_res, rc.d_final_norm_w,
                                         rc.d_norm_bf16, 1, H, spec.rms_norm_eps, false, rc.stream);
        mi50::launch_bf16_lmhead_f32(rc.d_norm_bf16, rc.d_lm_head_w,
                                     rc.d_logits_f32, 1, rc.vocab_tp, H, rc.stream,
                                     spec.final_logit_softcap);
        rc.h_logits_f32.resize(static_cast<size_t>(rc.vocab_tp));
        (void)hipMemcpyAsync(rc.h_logits_f32.data(), rc.d_logits_f32,
                             static_cast<size_t>(rc.vocab_tp) * sizeof(float),
                             hipMemcpyDeviceToHost, rc.stream);
        (void)hipStreamSynchronize(rc.stream);
    }
};

MgMi50Runtime::MgMi50Runtime() : impl_(std::make_unique<Impl>()) {}
MgMi50Runtime::~MgMi50Runtime() = default;

bool MgMi50Runtime::init(const std::string& model_dir,
                         const ModelSpec& spec,
                         const std::vector<int>& gpu_ids,
                         int max_context,
                         std::string& err)
{
    impl_->shutdown();
    impl_->spec = spec;
    impl_->max_context = std::max(1024, max_context);
    const char* env_wht = std::getenv("MG_USE_FUSED_PERILN_WHT128");
    impl_->use_fused_periln_wht128 = (env_wht != nullptr && env_wht[0] == '1');

    try {
        impl_->shards.open_dir(model_dir);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (!impl_->shards.has("model.language_model.embed_tokens.weight")) {
        err = "missing model.language_model.embed_tokens.weight";
        return false;
    }
    impl_->embed_table_host = impl_->shards.at("model.language_model.embed_tokens.weight").as_bf16();
    if (spec.ple_dim > 0) {
        if (!impl_->shards.has("model.language_model.embed_tokens_per_layer.weight")) {
            err = "missing model.language_model.embed_tokens_per_layer.weight";
            return false;
        }
        impl_->ple_table_host = impl_->shards.at("model.language_model.embed_tokens_per_layer.weight").as_bf16();
    }

    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        err = "no ROCm HIP devices detected";
        return false;
    }

    if (spec.variant == ModelVariant::MedGemma2_E4B && gpu_ids.size() < 3) {
        int gid = gpu_ids.empty() ? 0 : gpu_ids[0];
        if (gid < 0 || gid >= dev_count) gid = 0;
        impl_->gpu_ids = {gid};
        impl_->world_size = 1;
    } else {
        if (gpu_ids.size() >= 3 && dev_count >= 3) {
            impl_->gpu_ids = {gpu_ids[0], gpu_ids[1], gpu_ids[2]};
            impl_->world_size = 3;
        } else if (dev_count >= 3) {
            impl_->gpu_ids = {0, 1, 2};
            impl_->world_size = 3;
        } else {
            err = spec.model_id + " requires 3x MI50 (TP=3); detected " + std::to_string(dev_count);
            return false;
        }
    }

    if (!impl_->vit.init(impl_->shards, spec.vision, spec.hidden_size,
                         spec.mm_tokens_per_image, impl_->gpu_ids[0], err)) {
        return false;
    }

    if (impl_->world_size > 1) {
        const size_t max_ar_elems = static_cast<size_t>(kPrefillChunk) * static_cast<size_t>(spec.hidden_size);
        if (!impl_->host_ar_slot.allocate(impl_->world_size, max_ar_elems)) {
            err = "hipHostMalloc failed for HostRingAllReduceSlot";
            impl_->shutdown();
            return false;
        }
    }

    std::vector<float> cos_g, sin_g, cos_s, sin_s;
    build_rope_tables(spec, true, impl_->max_context, cos_g, sin_g);
    build_rope_tables(spec, false, impl_->max_context, cos_s, sin_s);

    const TensorView& tv_emb   = impl_->shards.at("model.language_model.embed_tokens.weight");
    const TensorView& tv_fnorm = impl_->shards.at("model.language_model.norm.weight");

    impl_->ranks.resize(size_t(impl_->world_size));
    for (int r = 0; r < impl_->world_size; ++r) {
        RankContext& rc = impl_->ranks[size_t(r)];
        rc.rank = r;
        rc.gpu_id = impl_->gpu_ids[size_t(r)];
        rc.world_size = impl_->world_size;

        if (hipSetDevice(rc.gpu_id) != hipSuccess) {
            err = "hipSetDevice failed";
            impl_->shutdown();
            return false;
        }
        if (hipStreamCreate(&rc.stream) != hipSuccess ||
            rocblas_create_handle(&rc.blas) != rocblas_status_success ||
            rocblas_set_stream(rc.blas, rc.stream) != rocblas_status_success) {
            err = "failed initializing stream/rocblas on MI50 rank " + std::to_string(r);
            impl_->shutdown();
            return false;
        }

        if (impl_->world_size == 1) {
            rc.q_start_head           = 0;
            rc.local_q_heads          = spec.num_q_heads;
            rc.inter_start            = 0;
            rc.inter_tp               = spec.inter_size;
            rc.moe_inter_start        = 0;
            rc.local_moe_inter        = spec.moe_inter_size;
            rc.local_moe_inter_pad128 = ((spec.moe_inter_size + 127) / 128) * 128;
            rc.vocab_start            = 0;
            rc.vocab_tp               = spec.vocab_size;
        } else {
            if (spec.num_q_heads == 16) {
                const int q_cnt[3] = {6, 5, 5};
                const int q_off[3] = {0, 6, 11};
                rc.q_start_head  = q_off[r];
                rc.local_q_heads = q_cnt[r];
            } else { // E4B 8 Q heads -> 3+3+2 (6+6+4 WHT128 blocks for o_proj)
                const int q_cnt[3] = {3, 3, 2};
                const int q_off[3] = {0, 3, 6};
                rc.q_start_head  = q_off[r];
                rc.local_q_heads = q_cnt[r];
            }

            if (spec.inter_size == 10240) {
                // Exact 128-aligned TP=3 partition: 28 + 28 + 24 = 80 blocks
                const int i_cnt[3] = {3584, 3584, 3072};
                const int i_off[3] = {0, 3584, 7168};
                rc.inter_tp    = i_cnt[r];
                rc.inter_start = i_off[r];
            } else {
                const int base_i = spec.inter_size / 3;
                const int rem_i  = spec.inter_size % 3;
                rc.inter_tp      = base_i + (r < rem_i ? 1 : 0);
                rc.inter_start   = r * base_i + std::min(r, rem_i);
            }

            if (spec.enable_moe_block) {
                if (spec.moe_inter_size == 704) {
                    // Exact 128-aligned TP=3 partition: 256 + 256 + 192 (rank 2 padded to 256) = 6 WHT128 blocks
                    const int m_cnt[3] = {256, 256, 192};
                    const int m_off[3] = {0, 256, 512};
                    rc.local_moe_inter        = m_cnt[r];
                    rc.moe_inter_start        = m_off[r];
                    rc.local_moe_inter_pad128 = 256;
                } else {
                    const int base_m = spec.moe_inter_size / 3;
                    const int rem_m  = spec.moe_inter_size % 3;
                    rc.local_moe_inter        = base_m + (r < rem_m ? 1 : 0);
                    rc.moe_inter_start        = r * base_m + std::min(r, rem_m);
                    rc.local_moe_inter_pad128 = ((rc.local_moe_inter + 127) / 128) * 128;
                }
            }

            const int base_v = spec.vocab_size / 3;
            const int rem_v  = spec.vocab_size % 3;
            rc.vocab_tp    = base_v + (r < rem_v ? 1 : 0);
            rc.vocab_start = r * base_v + std::min(r, rem_v);
        }

        auto upload_f32 = [&](const std::vector<float>& host, float*& dev) -> bool {
            if (!dev_alloc(rc, host.size(), dev)) return false;
            return hipMemcpy(dev, host.data(), host.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess;
        };
        if (!upload_f32(cos_g, rc.d_cos_global) || !upload_f32(sin_g, rc.d_sin_global) ||
            !upload_f32(cos_s, rc.d_cos_sliding) || !upload_f32(sin_s, rc.d_sin_sliding)) {
            err = "failed uploading RoPE tables";
            impl_->shutdown();
            return false;
        }
        if (!dev_upload_slice_rows(rc, tv_fnorm, 0, 1, spec.hidden_size, rc.d_final_norm_w) ||
            !dev_upload_slice_rows(rc, tv_emb, rc.vocab_start, rc.vocab_tp, spec.hidden_size, rc.d_lm_head_w)) {
            err = "failed uploading root weights to MI50 rank " + std::to_string(r);
            impl_->shutdown();
            return false;
        }
        if (spec.ple_dim > 0) {
            if (!dev_upload_slice_rows(rc, impl_->shards.at("model.language_model.per_layer_model_projection.weight"),
                                       0, spec.num_layers * spec.ple_dim, spec.hidden_size, rc.d_ple_model_proj_w) ||
                !dev_upload_slice_rows(rc, impl_->shards.at("model.language_model.per_layer_projection_norm.weight"),
                                       0, 1, spec.ple_dim, rc.d_ple_proj_norm_w)) {
                err = "failed uploading E4B PLE root weights";
                impl_->shutdown();
                return false;
            }
        }

        const int H = spec.hidden_size;
        rc.layers.resize(size_t(spec.num_layers));

        const size_t M_c = static_cast<size_t>(kPrefillChunk);
        const int max_hd = std::max(spec.head_dim, spec.global_head_dim);
        const int max_kv = std::max(spec.num_kv_heads, spec.num_global_kv_heads);
        const bool need_dense_wht = impl_->use_fused_periln_wht128 ||
            has_hlut4_tensor(impl_->shards, "model.language_model.layers.0.self_attn.q_proj") ||
            has_hlut4_tensor(impl_->shards, "model.language_model.layers.0.mlp.gate_proj");
        const size_t max_wht_cols = static_cast<size_t>(std::max({H, rc.inter_tp, rc.local_q_heads * max_hd}));
        if (!dev_alloc(rc, M_c * H, rc.d_residual_f32) ||
            !dev_alloc(rc, M_c * H, rc.d_norm_bf16) ||
            (need_dense_wht && !dev_alloc(rc, M_c * max_wht_cols, rc.d_x_wht_f16)) ||
            !dev_alloc(rc, M_c * rc.local_q_heads * max_hd, rc.d_q_bf16) ||
            !dev_alloc(rc, M_c * max_kv * max_hd, rc.d_k_bf16) ||
            !dev_alloc(rc, M_c * max_kv * max_hd, rc.d_v_bf16) ||
            !dev_alloc(rc, M_c * rc.local_q_heads * max_hd, rc.d_attn_bf16) ||
            !dev_alloc(rc, M_c * H, rc.d_proj_bf16) ||
            !dev_alloc(rc, M_c * H, rc.d_proj_f32) ||
            !dev_alloc(rc, M_c * H, rc.d_ar_bf16) ||
            !dev_alloc(rc, M_c * H, rc.d_shared_mlp_bf16) ||
            !dev_alloc(rc, M_c * H, rc.d_shared_mlp_f32) ||
            !dev_alloc(rc, M_c * rc.inter_tp, rc.d_gate_bf16) ||
            !dev_alloc(rc, M_c * rc.inter_tp, rc.d_up_bf16) ||
            !dev_alloc(rc, static_cast<size_t>(kMaxDecodeBatch) * rc.local_q_heads * kGlobalSplitK * max_hd, rc.d_split_o) ||
            !dev_alloc(rc, static_cast<size_t>(kMaxDecodeBatch) * rc.local_q_heads * kGlobalSplitK * 2, rc.d_split_ml) ||
            !dev_alloc(rc, rc.vocab_tp, rc.d_logits_f32)) {
            err = "failed allocating activation scratch on rank " + std::to_string(r);
            impl_->shutdown();
            return false;
        }
        if (spec.enable_moe_block) {
            if (!dev_alloc(rc, M_c * spec.top_k_experts, rc.d_top_ids) ||
                !dev_alloc(rc, M_c * spec.top_k_experts, rc.d_top_weights) ||
                !dev_alloc(rc, size_t(spec.top_k_experts) * rc.local_moe_inter_pad128, rc.d_moe_act_f32) ||
                !dev_alloc(rc, size_t(spec.top_k_experts) * H, rc.d_moe_x_rot_f16) ||
                !dev_alloc(rc, size_t(spec.top_k_experts) * rc.local_moe_inter_pad128, rc.d_moe_act_rot_f16)) {
                err = "failed allocating MoE workspace";
                impl_->shutdown();
                return false;
            }
        }
        if (spec.ple_dim > 0) {
            if (!dev_alloc(rc, M_c * spec.num_layers * spec.ple_dim, rc.d_ple_tok_bf16) ||
                !dev_alloc(rc, M_c * spec.num_layers * spec.ple_dim, rc.d_ple_proj_bf16) ||
                !dev_alloc(rc, M_c * spec.num_layers * spec.ple_dim, rc.d_ple_lmd_bf16) ||
                !dev_alloc(rc, M_c * spec.ple_dim, rc.d_ple_g_bf16)) {
                err = "failed allocating PLE workspace";
                impl_->shutdown();
                return false;
            }
        }
    }

    const int H = spec.hidden_size;
    for (int l = 0; l < spec.num_layers; ++l) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        auto tview = [&](const std::string& suf) -> TensorView { return impl_->shards.at(p + suf); };

        const bool is_global = ModelSpec::is_global_layer(l);
        const bool is_kv_shared = spec.is_kv_shared_layer(l);
        const bool k_eq_v = spec.layer_has_k_eq_v(l);
        const int D = spec.layer_head_dim(l);
        const int KVH = spec.layer_kv_heads(l);
        const int rope_angles = spec.rope_angles(l);
        const int stored_slot = is_global ? spec.stored_global_slot(l) : spec.stored_sliding_slot(l);
        float layer_scalar = 1.0f;
        if (impl_->shards.has(p + "layer_scalar")) {
            layer_scalar = bf16_to_f32(tview("layer_scalar").as_bf16()[0]);
        }

        const bool q_is_hlut4    = has_hlut4_tensor(impl_->shards, p + "self_attn.q_proj");
        const bool o_is_hlut4    = has_hlut4_tensor(impl_->shards, p + "self_attn.o_proj");
        const bool gate_is_hlut4 = has_hlut4_tensor(impl_->shards, p + "mlp.gate_proj");
        const bool up_is_hlut4   = has_hlut4_tensor(impl_->shards, p + "mlp.up_proj");
        const bool down_is_hlut4 = has_hlut4_tensor(impl_->shards, p + "mlp.down_proj");
        const bool k_is_hlut4    = !is_kv_shared && has_hlut4_tensor(impl_->shards, p + "self_attn.k_proj");
        const bool v_is_hlut4    = !is_kv_shared && !k_eq_v && has_hlut4_tensor(impl_->shards, p + "self_attn.v_proj");
        const bool moe_is_hlut4  = spec.enable_moe_block &&
                                   has_hlut4_tensor(impl_->shards, p + "experts.gate_up_proj") &&
                                   has_hlut4_tensor(impl_->shards, p + "experts.down_proj");

        ResolvedBf16 w_q, w_o, w_gate, w_up, w_down;
        if (!q_is_hlut4)    w_q    = resolve_bf16_weight(impl_->shards, p + "self_attn.q_proj.weight", uint32_t(H));
        if (!o_is_hlut4)    w_o    = resolve_bf16_weight(impl_->shards, p + "self_attn.o_proj.weight", uint32_t(spec.num_q_heads * D));
        if (!gate_is_hlut4) w_gate = resolve_bf16_weight(impl_->shards, p + "mlp.gate_proj.weight", uint32_t(H));
        if (!up_is_hlut4)   w_up   = resolve_bf16_weight(impl_->shards, p + "mlp.up_proj.weight", uint32_t(H));
        if (!down_is_hlut4) w_down = resolve_bf16_weight(impl_->shards, p + "mlp.down_proj.weight", uint32_t(spec.inter_size));

        ResolvedBf16 w_k, w_v;
        if (!is_kv_shared) {
            if (!k_is_hlut4) w_k = resolve_bf16_weight(impl_->shards, p + "self_attn.k_proj.weight", uint32_t(H));
            if (!k_eq_v && !v_is_hlut4) {
                w_v = resolve_bf16_weight(impl_->shards, p + "self_attn.v_proj.weight", uint32_t(H));
            }
        }

        ResolvedBf16 w_moe_gu, w_moe_dn;
        if (spec.enable_moe_block && !moe_is_hlut4) {
            w_moe_gu = resolve_bf16_weight(impl_->shards, p + "experts.gate_up_proj", uint32_t(H));
            w_moe_dn = resolve_bf16_weight(impl_->shards, p + "experts.down_proj", uint32_t(spec.moe_inter_size));
        }

        for (int r = 0; r < impl_->world_size; ++r) {
            RankContext& rc = impl_->ranks[size_t(r)];
            if (hipSetDevice(rc.gpu_id) != hipSuccess) {
                err = "hipSetDevice failed on rank " + std::to_string(r);
                impl_->shutdown();
                return false;
            }
            LayerDeviceWeights& lw = rc.layers[size_t(l)];
            lw.is_global    = is_global;
            lw.is_kv_shared = is_kv_shared;
            lw.k_eq_v       = k_eq_v;
            lw.head_dim     = D;
            lw.kv_heads     = KVH;
            lw.rope_angles  = rope_angles;
            lw.stored_slot  = stored_slot;
            lw.layer_scalar = layer_scalar;

            bool core_ok =
                dev_upload_slice_rows(rc, tview("input_layernorm.weight"), 0, 1, H, lw.input_norm_w) &&
                dev_upload_slice_rows(rc, tview("post_attention_layernorm.weight"), 0, 1, H, lw.post_attn_norm_w) &&
                dev_upload_slice_rows(rc, tview("pre_feedforward_layernorm.weight"), 0, 1, H, lw.pre_ffn_norm_w) &&
                dev_upload_slice_rows(rc, tview("post_feedforward_layernorm.weight"), 0, 1, H, lw.post_ffn_norm_w) &&
                dev_upload_slice_rows(rc, tview("self_attn.q_norm.weight"), 0, 1, D, lw.q_norm);
            if (core_ok) {
                core_ok = q_is_hlut4
                    ? dev_upload_hlut4_dense_rows(rc, impl_->shards, p + "self_attn.q_proj", rc.q_start_head * D, rc.local_q_heads * D, lw.q_hlut4)
                    : dev_upload_slice_rows_ptr(rc, w_q.ptr, rc.q_start_head * D, rc.local_q_heads * D, H, lw.q_proj);
            }
            if (core_ok) {
                core_ok = o_is_hlut4
                    ? dev_upload_hlut4_dense_cols(rc, impl_->shards, p + "self_attn.o_proj", H, rc.q_start_head * D, rc.local_q_heads * D, lw.o_hlut4)
                    : dev_upload_slice_cols_ptr(rc, w_o.ptr, H, spec.num_q_heads * D, rc.q_start_head * D, rc.local_q_heads * D, lw.o_proj);
            }
            if (core_ok) {
                core_ok = gate_is_hlut4
                    ? dev_upload_hlut4_dense_rows(rc, impl_->shards, p + "mlp.gate_proj", rc.inter_start, rc.inter_tp, lw.gate_hlut4)
                    : dev_upload_slice_rows_ptr(rc, w_gate.ptr, rc.inter_start, rc.inter_tp, H, lw.gate_proj);
            }
            if (core_ok) {
                core_ok = up_is_hlut4
                    ? dev_upload_hlut4_dense_rows(rc, impl_->shards, p + "mlp.up_proj", rc.inter_start, rc.inter_tp, lw.up_hlut4)
                    : dev_upload_slice_rows_ptr(rc, w_up.ptr, rc.inter_start, rc.inter_tp, H, lw.up_proj);
            }
            if (core_ok) {
                core_ok = down_is_hlut4
                    ? dev_upload_hlut4_dense_cols(rc, impl_->shards, p + "mlp.down_proj", H, rc.inter_start, rc.inter_tp, lw.down_hlut4)
                    : dev_upload_slice_cols_ptr(rc, w_down.ptr, H, spec.inter_size, rc.inter_start, rc.inter_tp, lw.down_proj);
            }
            if (!core_ok) {
                err = "failed uploading core layer " + std::to_string(l) + " weights on rank " + std::to_string(r);
                impl_->shutdown();
                return false;
            }

            if (!lw.is_kv_shared) {
                bool kv_ok = dev_upload_slice_rows(rc, tview("self_attn.k_norm.weight"), 0, 1, D, lw.k_norm);
                if (kv_ok) {
                    kv_ok = k_is_hlut4
                        ? dev_upload_hlut4_dense_rows(rc, impl_->shards, p + "self_attn.k_proj", 0, KVH * D, lw.k_hlut4)
                        : dev_upload_slice_rows_ptr(rc, w_k.ptr, 0, KVH * D, H, lw.k_proj);
                }
                if (!kv_ok) {
                    err = "failed uploading KV weights on layer " + std::to_string(l);
                    impl_->shutdown();
                    return false;
                }
                if (!lw.k_eq_v) {
                    bool v_ok = v_is_hlut4
                        ? dev_upload_hlut4_dense_rows(rc, impl_->shards, p + "self_attn.v_proj", 0, KVH * D, lw.v_hlut4)
                        : dev_upload_slice_rows_ptr(rc, w_v.ptr, 0, KVH * D, H, lw.v_proj);
                    if (!v_ok) {
                        err = "failed uploading v_proj on layer " + std::to_string(l);
                        impl_->shutdown();
                        return false;
                    }
                }
                const int chunk_cap = (spec.sliding_ring_size >= 2048) ? kPrefillChunk : 512;
                if (!lw.is_global &&
                    (spec.sliding_ring_size < spec.sliding_window + chunk_cap ||
                     (spec.sliding_ring_size & spec.sliding_ring_mask) != 0)) {
                    err = "invalid sliding_ring_size: must be power-of-2 >= sliding_window + prefill_chunk_cap";
                    impl_->shutdown();
                    return false;
                }
                const size_t kv_slots = lw.is_global ? static_cast<size_t>(impl_->max_context)
                                                     : static_cast<size_t>(spec.sliding_ring_size);
                const size_t kv_elems = kv_slots * KVH * D;
                if (!dev_alloc(rc, kv_elems, lw.k_cache) || !dev_alloc(rc, kv_elems, lw.v_cache) ||
                    hipMemset(lw.k_cache, 0, kv_elems * sizeof(uint16_t)) != hipSuccess ||
                    hipMemset(lw.v_cache, 0, kv_elems * sizeof(uint16_t)) != hipSuccess) {
                    err = "failed allocating KV cache on layer " + std::to_string(l);
                    impl_->shutdown();
                    return false;
                }
            } else {
                const int src_l = spec.kv_source_layer(l);
                lw.k_cache = rc.layers[size_t(src_l)].k_cache;
                lw.v_cache = rc.layers[size_t(src_l)].v_cache;
            }

            if (spec.enable_moe_block) {
                bool moe_ok =
                    dev_upload_slice_rows(rc, tview("pre_feedforward_layernorm_2.weight"), 0, 1, H, lw.pre_ffn2_norm_w) &&
                    dev_upload_slice_rows(rc, tview("post_feedforward_layernorm_1.weight"), 0, 1, H, lw.post_ffn1_norm_w) &&
                    dev_upload_slice_rows(rc, tview("post_feedforward_layernorm_2.weight"), 0, 1, H, lw.post_ffn2_norm_w) &&
                    dev_upload_slice_rows(rc, tview("router.proj.weight"), 0, spec.num_experts, H, lw.router_proj) &&
                    dev_upload_slice_rows(rc, tview("router.scale"), 0, 1, H, lw.router_scale) &&
                    dev_upload_slice_rows(rc, tview("router.per_expert_scale"), 0, 1, spec.num_experts, lw.per_expert_scale);
                if (moe_ok) {
                    if (moe_is_hlut4) {
                        moe_ok = dev_upload_moe_hlut4_gu_slice(rc, impl_->shards, p + "experts.gate_up_proj",
                                                               spec.num_experts, spec.moe_inter_size, H,
                                                               rc.moe_inter_start, rc.local_moe_inter, lw.moe_gu_hlut4) &&
                                 dev_upload_moe_hlut4_dn_slice(rc, impl_->shards, p + "experts.down_proj",
                                                               spec.num_experts, H, spec.moe_inter_size,
                                                               rc.moe_inter_start, rc.local_moe_inter_pad128, lw.moe_dn_hlut4);
                    } else {
                        moe_ok = dev_upload_moe_gate_up_slice_ptr(rc, w_moe_gu.ptr, spec.num_experts, spec.moe_inter_size, H,
                                                                  rc.moe_inter_start, rc.local_moe_inter, lw.moe_gate_up) &&
                                 dev_upload_moe_down_slice_ptr(rc, w_moe_dn.ptr, spec.num_experts, H, spec.moe_inter_size,
                                                               rc.moe_inter_start, rc.local_moe_inter, lw.moe_down);
                    }
                }
                if (!moe_ok) {
                    err = "failed uploading MoE weights on layer " + std::to_string(l);
                    impl_->shutdown();
                    return false;
                }
            }

            if (spec.ple_dim > 0) {
                if (!dev_upload_slice_rows(rc, tview("per_layer_input_gate.weight"), 0, spec.ple_dim, H, lw.ple_gate) ||
                    !dev_upload_slice_rows(rc, tview("per_layer_projection.weight"), 0, H, spec.ple_dim, lw.ple_proj) ||
                    !dev_upload_slice_rows(rc, tview("post_per_layer_input_norm.weight"), 0, 1, H, lw.post_ple_norm)) {
                    err = "failed uploading E4B PLE layer weights on layer " + std::to_string(l);
                    impl_->shutdown();
                    return false;
                }
            }
        }
    }

    impl_->start_rank_workers();
    impl_->ok = true;
    impl_->cur_kv_len = 0;
    return true;
}

void MgMi50Runtime::shutdown() { impl_->shutdown(); }
bool MgMi50Runtime::initialized() const { return impl_->ok; }
const ModelSpec& MgMi50Runtime::spec() const { return impl_->spec; }
const SafeTensorsShards& MgMi50Runtime::shards() const { return impl_->shards; }
int MgMi50Runtime::kv_len() const { return impl_->cur_kv_len; }
uint64_t MgMi50Runtime::last_prompt_hash() const { return impl_->last_hash; }

bool MgMi50Runtime::encode_image(const RgbImage& img,
                                 std::vector<uint16_t>& out_embeds_bf16,
                                 std::string& err,
                                 int* out_soft_tokens) const
{
    return impl_->vit.encode_image(img, out_embeds_bf16, err, out_soft_tokens);
}

bool MgMi50Runtime::encode_image_url(const std::string& url,
                                     std::vector<uint16_t>& out_embeds_bf16,
                                     std::string& err,
                                     int* out_soft_tokens) const
{
    return impl_->vit.encode_image_url(url, out_embeds_bf16, err, out_soft_tokens);
}

Mi50GenerateResult MgMi50Runtime::generate(const Mi50GenerateRequest& req) {
    Mi50GenerateResult res;
    if (!impl_->ok) {
        res.error = "MI50 runtime not initialized";
        return res;
    }
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    auto t_start = std::chrono::steady_clock::now();

    const int H = impl_->spec.hidden_size;
    const int prompt_len = static_cast<int>(req.prompt_tokens.size());
    if (prompt_len <= 0 || prompt_len >= impl_->max_context) {
        res.error = "invalid prompt token length: " + std::to_string(prompt_len);
        return res;
    }

    impl_->cur_kv_len = 0;
    impl_->last_hash = fnv1a_tokens(req.prompt_tokens);

    std::vector<float> full_embeds_f32(static_cast<size_t>(prompt_len) * H);
    const float escale = impl_->spec.embed_scale_bf16;
    for (int i = 0; i < prompt_len; ++i) {
        int32_t tid = std::max(0, std::min(impl_->spec.vocab_size - 1, req.prompt_tokens[size_t(i)]));
        const uint16_t* row = impl_->embed_table_host + static_cast<size_t>(tid) * H;
        float* dst = full_embeds_f32.data() + static_cast<size_t>(i) * H;
        for (int d = 0; d < H; ++d) dst[d] = bf16_to_f32(row[d]) * escale;
    }
    for (const auto& vs : req.visual_spans) {
        if (vs.token_offset >= 0 && vs.token_offset + vs.num_tokens <= prompt_len &&
            vs.embeds_bf16.size() == static_cast<size_t>(vs.num_tokens) * H) {
            for (int t = 0; t < vs.num_tokens; ++t) {
                float* dst = full_embeds_f32.data() + static_cast<size_t>(vs.token_offset + t) * H;
                const uint16_t* src = vs.embeds_bf16.data() + static_cast<size_t>(t) * H;
                for (int d = 0; d < H; ++d) dst[d] = bf16_to_f32(src[d]);
            }
        }
    }

    const int max_gen = std::max(1, std::min(req.max_tokens, impl_->max_context - prompt_len));

    auto next_chunk_span = [&](int off, int& out_chunk, int& out_bs, int& out_be) {
        const int max_chunk = (impl_->spec.sliding_ring_size >= 2048) ? kPrefillChunk : 512;
        int end_pos = std::min(prompt_len, off + max_chunk);
        out_bs = 0;
        out_be = 0;
        for (const auto& vs : req.visual_spans) {
            const int vs_s = vs.token_offset;
            const int vs_e = vs.token_offset + vs.num_tokens;
            if (vs_e <= off || vs_s >= end_pos) continue;
            if (vs_s > off) {
                if (vs.num_tokens <= max_chunk && vs_e > end_pos) {
                    end_pos = std::min(end_pos, vs_s);
                    continue;
                }
                if (out_be == 0 && vs_e <= end_pos) {
                    out_bs = vs_s;
                    out_be = vs_e;
                } else if (out_be > 0) {
                    end_pos = std::min(end_pos, vs_s);
                }
            } else {
                out_bs = vs_s;
                out_be = vs_e;
            }
        }
        out_chunk = std::max(1, end_pos - off);
    };

    for (int off = 0; off < prompt_len; ) {
        int chunk = 0, bs = 0, be = 0;
        next_chunk_span(off, chunk, bs, be);
        bool is_last = (off + chunk == prompt_len);
        const float* chunk_ptr = full_embeds_f32.data() + static_cast<size_t>(off) * H;
        const int32_t* tid_ptr = req.prompt_tokens.data() + off;
        impl_->run_parallel_ranks(chunk, off, chunk_ptr, tid_ptr, is_last, bs, be);
        off += chunk;
        impl_->cur_kv_len = off;
        if (req.on_prefill && !req.on_prefill(off, prompt_len)) {
            res.ok = true;
            res.prompt_tokens = prompt_len;
            return res;
        }
    }

    auto t_first_logits = std::chrono::steady_clock::now();
    res.ttft_ms = std::chrono::duration<double, std::milli>(t_first_logits - t_start).count();

    Xoroshiro128PP rng(req.sampling.seed);
    std::vector<float> full_logits(static_cast<size_t>(impl_->spec.vocab_size));
    std::vector<float> step_emb(static_cast<size_t>(H));
    std::vector<int32_t> rep_history;
    rep_history.reserve(static_cast<size_t>(max_gen));

    auto has_repeat_cycle = [&]() -> bool {
        const size_t n = res.generated_tokens.size();
        for (size_t p = 1; p <= 128; ++p) {
            const size_t reps = std::max<size_t>(3u, (24u + p - 1u) / p);
            const size_t need = p * reps;
            if (n < need) continue;
            const size_t base = n - need;
            bool match = true;
            for (size_t i = p; i < need; ++i) {
                if (res.generated_tokens[base + i] != res.generated_tokens[base + (i % p)]) {
                    match = false;
                    break;
                }
            }
            if (match) return true;
        }
        return false;
    };

    auto t_dec_start = std::chrono::steady_clock::now();
    for (int step = 0; step < max_gen; ++step) {
        if (impl_->world_size == 1) {
            std::memcpy(full_logits.data(), impl_->ranks[0].h_logits_f32.data(),
                        static_cast<size_t>(impl_->spec.vocab_size) * sizeof(float));
        } else {
            for (const auto& rc : impl_->ranks) {
                std::memcpy(full_logits.data() + rc.vocab_start, rc.h_logits_f32.data(),
                            static_cast<size_t>(rc.vocab_tp) * sizeof(float));
            }
        }

        if (step == 0 && res.generated_tokens.empty()) {
            for (int32_t st : req.stop_tokens) {
                if (st >= 0 && st < impl_->spec.vocab_size) {
                    full_logits[size_t(st)] = -1.0e30f;
                }
            }
        }

        int32_t next_tok = sample_logits(full_logits.data(), impl_->spec.vocab_size, req.sampling, rng,
                                         &rep_history, req.rep_exempt);
        res.generated_tokens.push_back(next_tok);
        rep_history.push_back(next_tok);
        if (rep_history.size() > 256u) {
            rep_history.erase(rep_history.begin(),
                              rep_history.begin() + static_cast<std::ptrdiff_t>(rep_history.size() - 256u));
        }

        if (req.on_token && !req.on_token(next_tok, step)) break;
        bool is_stop = std::find(req.stop_tokens.begin(), req.stop_tokens.end(), next_tok) != req.stop_tokens.end();
        if (is_stop || has_repeat_cycle() || step + 1 >= max_gen) break;

        const uint16_t* row = impl_->embed_table_host + static_cast<size_t>(next_tok) * H;
        for (int d = 0; d < H; ++d) step_emb[size_t(d)] = bf16_to_f32(row[d]) * escale;

        impl_->run_parallel_ranks(1, impl_->cur_kv_len, step_emb.data(), &next_tok, true);
        impl_->cur_kv_len += 1;
    }

    auto t_end = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_end - t_dec_start).count();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    res.prompt_tokens = prompt_len;
    res.completion_tokens = static_cast<int>(res.generated_tokens.size());
    res.decode_tps = (dec_ms > 0.0) ? (static_cast<double>(res.completion_tokens) * 1000.0 / dec_ms) : 0.0;
    res.ok = true;
    return res;
}

bool MgMi50Runtime::forward_logits(const std::vector<int32_t>& prompt_tokens,
                                   const std::vector<VisualSpanHost>& visual_spans,
                                   std::vector<float>& out_logits_f32,
                                   std::string& err)
{
    if (!impl_->ok) {
        err = "MI50 runtime not initialized";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    const int H = impl_->spec.hidden_size;
    const int prompt_len = static_cast<int>(prompt_tokens.size());
    if (prompt_len <= 0 || prompt_len >= impl_->max_context) {
        err = "invalid prompt token length: " + std::to_string(prompt_len);
        return false;
    }

    impl_->cur_kv_len = 0;
    impl_->last_hash = fnv1a_tokens(prompt_tokens);

    std::vector<float> full_embeds_f32(static_cast<size_t>(prompt_len) * H);
    const float escale = impl_->spec.embed_scale_bf16;
    for (int i = 0; i < prompt_len; ++i) {
        int32_t tid = std::max(0, std::min(impl_->spec.vocab_size - 1, prompt_tokens[size_t(i)]));
        const uint16_t* row = impl_->embed_table_host + static_cast<size_t>(tid) * H;
        float* dst = full_embeds_f32.data() + static_cast<size_t>(i) * H;
        for (int d = 0; d < H; ++d) dst[d] = bf16_to_f32(row[d]) * escale;
    }
    for (const auto& vs : visual_spans) {
        if (vs.token_offset >= 0 && vs.token_offset + vs.num_tokens <= prompt_len &&
            vs.embeds_bf16.size() == static_cast<size_t>(vs.num_tokens) * H) {
            for (int t = 0; t < vs.num_tokens; ++t) {
                float* dst = full_embeds_f32.data() + static_cast<size_t>(vs.token_offset + t) * H;
                const uint16_t* src = vs.embeds_bf16.data() + static_cast<size_t>(t) * H;
                for (int d = 0; d < H; ++d) dst[d] = bf16_to_f32(src[d]);
            }
        }
    }

    const int max_chunk = (impl_->spec.sliding_ring_size >= 2048) ? kPrefillChunk : 512;
    for (int off = 0; off < prompt_len; ) {
        int end_pos = std::min(prompt_len, off + max_chunk);
        int bs = 0, be = 0;
        for (const auto& vs : visual_spans) {
            const int vs_s = vs.token_offset;
            const int vs_e = vs.token_offset + vs.num_tokens;
            if (vs_e <= off || vs_s >= end_pos) continue;
            if (vs_s > off) {
                if (vs.num_tokens <= max_chunk && vs_e > end_pos) {
                    end_pos = std::min(end_pos, vs_s);
                    continue;
                }
                if (be == 0 && vs_e <= end_pos) {
                    bs = vs_s;
                    be = vs_e;
                } else if (be > 0) {
                    end_pos = std::min(end_pos, vs_s);
                }
            } else {
                bs = vs_s;
                be = vs_e;
            }
        }
        const int chunk = std::max(1, end_pos - off);
        bool is_last = (off + chunk == prompt_len);
        const float* chunk_ptr = full_embeds_f32.data() + static_cast<size_t>(off) * H;
        const int32_t* tid_ptr = prompt_tokens.data() + off;
        impl_->run_parallel_ranks(chunk, off, chunk_ptr, tid_ptr, is_last, bs, be);
        off += chunk;
        impl_->cur_kv_len = off;
    }

    out_logits_f32.resize(static_cast<size_t>(impl_->spec.vocab_size));
    if (impl_->world_size == 1) {
        std::memcpy(out_logits_f32.data(), impl_->ranks[0].h_logits_f32.data(),
                    static_cast<size_t>(impl_->spec.vocab_size) * sizeof(float));
    } else {
        for (const auto& rc : impl_->ranks) {
            std::memcpy(out_logits_f32.data() + rc.vocab_start, rc.h_logits_f32.data(),
                        static_cast<size_t>(rc.vocab_tp) * sizeof(float));
        }
    }
    return true;
}

bool MgMi50Runtime::forward_logits_decode_last(const std::vector<int32_t>& prompt_tokens,
                                               const std::vector<VisualSpanHost>& visual_spans,
                                               std::vector<float>& out_logits_f32,
                                               std::string& err)
{
    if (!impl_->ok) {
        err = "MI50 runtime not initialized";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    const int H = impl_->spec.hidden_size;
    const int prompt_len = static_cast<int>(prompt_tokens.size());
    if (prompt_len <= 1 || prompt_len >= impl_->max_context) {
        err = "invalid prompt token length: " + std::to_string(prompt_len);
        return false;
    }

    impl_->cur_kv_len = 0;
    impl_->last_hash = fnv1a_tokens(prompt_tokens);

    std::vector<float> full_embeds_f32(static_cast<size_t>(prompt_len) * H);
    const float escale = impl_->spec.embed_scale_bf16;
    for (int i = 0; i < prompt_len; ++i) {
        int32_t tid = std::max(0, std::min(impl_->spec.vocab_size - 1, prompt_tokens[size_t(i)]));
        const uint16_t* row = impl_->embed_table_host + static_cast<size_t>(tid) * H;
        float* dst = full_embeds_f32.data() + static_cast<size_t>(i) * H;
        for (int d = 0; d < H; ++d) dst[d] = bf16_to_f32(row[d]) * escale;
    }
    for (const auto& vs : visual_spans) {
        if (vs.token_offset >= 0 && vs.token_offset + vs.num_tokens <= prompt_len &&
            vs.embeds_bf16.size() == static_cast<size_t>(vs.num_tokens) * H) {
            for (int t = 0; t < vs.num_tokens; ++t) {
                float* dst = full_embeds_f32.data() + static_cast<size_t>(vs.token_offset + t) * H;
                const uint16_t* src = vs.embeds_bf16.data() + static_cast<size_t>(t) * H;
                for (int d = 0; d < H; ++d) dst[d] = bf16_to_f32(src[d]);
            }
        }
    }

    const int pf_len = prompt_len - 1;
    const int max_chunk = (impl_->spec.sliding_ring_size >= 2048) ? kPrefillChunk : 512;
    for (int off = 0; off < pf_len; ) {
        int end_pos = std::min(pf_len, off + max_chunk);
        int bs = 0, be = 0;
        for (const auto& vs : visual_spans) {
            const int vs_s = vs.token_offset;
            const int vs_e = vs.token_offset + vs.num_tokens;
            if (vs_e <= off || vs_s >= end_pos) continue;
            if (vs_s > off) {
                if (vs.num_tokens <= max_chunk && vs_e > end_pos) {
                    end_pos = std::min(end_pos, vs_s);
                    continue;
                }
                if (be == 0 && vs_e <= end_pos) {
                    bs = vs_s;
                    be = vs_e;
                } else if (be > 0) {
                    end_pos = std::min(end_pos, vs_s);
                }
            } else {
                bs = vs_s;
                be = vs_e;
            }
        }
        const int chunk = std::max(1, end_pos - off);
        const float* chunk_ptr = full_embeds_f32.data() + static_cast<size_t>(off) * H;
        const int32_t* tid_ptr = prompt_tokens.data() + off;
        impl_->run_parallel_ranks(chunk, off, chunk_ptr, tid_ptr, false, bs, be);
        off += chunk;
        impl_->cur_kv_len = off;
    }

    // Final token as explicit M=1 split-K decode step
    const float* last_emb = full_embeds_f32.data() + static_cast<size_t>(pf_len) * H;
    const int32_t last_tid = prompt_tokens[size_t(pf_len)];
    impl_->run_parallel_ranks(1, pf_len, last_emb, &last_tid, true, 0, 0);
    impl_->cur_kv_len = prompt_len;

    out_logits_f32.resize(static_cast<size_t>(impl_->spec.vocab_size));
    if (impl_->world_size == 1) {
        std::memcpy(out_logits_f32.data(), impl_->ranks[0].h_logits_f32.data(),
                    static_cast<size_t>(impl_->spec.vocab_size) * sizeof(float));
    } else {
        for (const auto& rc : impl_->ranks) {
            std::memcpy(out_logits_f32.data() + rc.vocab_start, rc.h_logits_f32.data(),
                        static_cast<size_t>(rc.vocab_tp) * sizeof(float));
        }
    }
    return true;
}

void MgMi50Runtime::reset_kv() {
    if (!impl_->ok) return;
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    impl_->cur_kv_len = 0;
    impl_->last_hash = 0;
}

bool MgMi50Runtime::save_kv(const std::string& path, std::string& err) {
    if (!impl_->ok) {
        err = "MI50 runtime not initialized";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    const RankContext& rc = impl_->ranks[0]; // Replicated KV across ranks
    if (hipSetDevice(rc.gpu_id) != hipSuccess) {
        err = "hipSetDevice failed during save_kv";
        return false;
    }
    std::vector<uint8_t> payload;
    for (int l = 0; l < impl_->spec.num_layers; ++l) {
        const LayerDeviceWeights& lw = rc.layers[size_t(l)];
        if (lw.is_kv_shared) continue;
        const int slots = lw.is_global ? impl_->cur_kv_len : impl_->spec.sliding_ring_size;
        const size_t bytes = static_cast<size_t>(slots) * lw.kv_heads * lw.head_dim * sizeof(uint16_t);
        if (bytes == 0) continue;
        const size_t old_sz = payload.size();
        payload.resize(old_sz + 2u * bytes);
        if (hipMemcpy(payload.data() + old_sz, lw.k_cache, bytes, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(payload.data() + old_sz + bytes, lw.v_cache, bytes, hipMemcpyDeviceToHost) != hipSuccess) {
            err = "hipMemcpy D2H failed during save_kv";
            return false;
        }
    }

    const uint32_t vid = (impl_->spec.variant == ModelVariant::MedGemma2_26B_A4B) ? 26u : 4u;
    return write_kvblk_file(path, vid,
                            static_cast<uint32_t>(impl_->spec.num_layers),
                            static_cast<uint32_t>(impl_->cur_kv_len),
                            static_cast<uint32_t>(impl_->spec.num_kv_heads),
                            static_cast<uint32_t>(impl_->spec.num_global_kv_heads),
                            static_cast<uint32_t>(impl_->spec.head_dim),
                            static_cast<uint32_t>(impl_->spec.global_head_dim),
                            static_cast<uint32_t>(impl_->spec.sliding_ring_size),
                            impl_->last_hash, payload, err);
}

bool MgMi50Runtime::load_kv(const std::string& path, std::string& err) {
    if (!impl_->ok) {
        err = "MI50 runtime not initialized";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    MgKvBlkHeader hdr{};
    std::vector<uint8_t> payload;
    const uint32_t vid = (impl_->spec.variant == ModelVariant::MedGemma2_26B_A4B) ? 26u : 4u;
    if (!read_kvblk_file(path, vid,
                         static_cast<uint32_t>(impl_->spec.num_layers),
                         static_cast<uint32_t>(impl_->spec.num_kv_heads),
                         static_cast<uint32_t>(impl_->spec.num_global_kv_heads),
                         static_cast<uint32_t>(impl_->spec.head_dim),
                         static_cast<uint32_t>(impl_->spec.global_head_dim),
                         hdr, payload, err)) {
        return false;
    }
    if (static_cast<int>(hdr.seq_len) > impl_->max_context) {
        err = "kvblk seq_len exceeds max_context";
        return false;
    }
    if (hdr.ring_size != static_cast<uint32_t>(impl_->spec.sliding_ring_size)) {
        err = "kvblk ring_size mismatch";
        return false;
    }

    for (int r = 0; r < impl_->world_size; ++r) {
        const RankContext& rc = impl_->ranks[size_t(r)];
        if (hipSetDevice(rc.gpu_id) != hipSuccess) {
            err = "hipSetDevice failed during load_kv";
            return false;
        }
        size_t offset = 0;
        for (int l = 0; l < impl_->spec.num_layers; ++l) {
            const LayerDeviceWeights& lw = rc.layers[size_t(l)];
            if (lw.is_kv_shared) continue;
            const int slots = lw.is_global ? static_cast<int>(hdr.seq_len) : static_cast<int>(hdr.ring_size);
            const size_t bytes = static_cast<size_t>(slots) * lw.kv_heads * lw.head_dim * sizeof(uint16_t);
            if (bytes == 0) continue;
            if (offset + 2u * bytes > payload.size()) {
                err = "kvblk payload underflow during restore";
                return false;
            }
            if (hipMemcpy(lw.k_cache, payload.data() + offset, bytes, hipMemcpyHostToDevice) != hipSuccess ||
                hipMemcpy(lw.v_cache, payload.data() + offset + bytes, bytes, hipMemcpyHostToDevice) != hipSuccess) {
                err = "hipMemcpy H2D failed during load_kv";
                return false;
            }
            offset += 2u * bytes;
        }
    }
    impl_->cur_kv_len = static_cast<int>(hdr.seq_len);
    impl_->last_hash = hdr.prompt_hash;
    return true;
}

} // namespace medgemma
