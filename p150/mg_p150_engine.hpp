// SPDX-License-Identifier: Apache-2.0
// Pure-C++20 2x Blackhole P150A (1x2 FABRIC_1D TP2 --hifi4, + E4B TP1 fallback) MedGemma 2 Engine.
// Full on-die MeshTrace + ProgramDescriptor/generic_op Tensix kernel dispatch across 30L MoE (26B-A4B) & 42L PLE (E4B).
#pragma once

#include "mg_p150_shm.hpp"
#include "../src/mg_config.hpp"
#include "../src/mg_safetensors.hpp"

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/mesh_coord.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/cluster.hpp>
#include <ttnn/config.hpp>
#include <ttnn/device.hpp>
#include <ttnn/distributed/api.hpp>
#include <ttnn/global_semaphore.hpp>
#include <ttnn/operations/ccl/all_reduce/all_reduce.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/ccl/all_reduce_async/all_reduce_async.hpp>
#include <ttnn/operations/generic/generic_op.hpp>
#include <ttnn/operations/matmul/device/config/matmul_program_config_types.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/normalization/layernorm/device/layernorm_types.hpp>
#include <ttnn/operations/normalization/rmsnorm/rmsnorm.hpp>
#include <ttnn/operations/transformer/sdpa/sdpa.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace medgemma {
namespace p150 {

namespace detail {

using namespace tt::tt_metal;

inline constexpr uint64_t kL1BankBytesPerCore = 1459200ULL;
inline constexpr uint64_t kL1SafeLimitPerCore = 1447328ULL;
inline constexpr int kLmSlices = 12;
inline constexpr int kTopKOut  = 64;

struct TraceStorageContextGuard {
    TraceStorageContextGuard()  { tt::tt_metal::push_allocation_context("trace_storage"); }
    ~TraceStorageContextGuard() { tt::tt_metal::pop_allocation_context(); }
    TraceStorageContextGuard(const TraceStorageContextGuard&) = delete;
    TraceStorageContextGuard& operator=(const TraceStorageContextGuard&) = delete;
};

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

inline void check_no_existing_p150_owner() {
    namespace fs = std::filesystem;
    const std::string self_pid = std::to_string(::getpid());
    std::error_code top_ec;
    for (const auto& proc : fs::directory_iterator("/proc", fs::directory_options::skip_permission_denied, top_ec)) {
        const auto pid = proc.path().filename().string();
        if (pid.empty() || pid.find_first_not_of("0123456789") != std::string::npos || pid == self_pid) continue;
        std::error_code ec;
        fs::directory_iterator fd_it(proc.path() / "fd", fs::directory_options::skip_permission_denied, ec);
        if (ec) continue;
        for (const auto& entry : fd_it) {
            const auto link = fs::read_symlink(entry.path(), ec);
            if (ec) { ec.clear(); continue; }
            if (link.string().rfind("/dev/tenstorrent/", 0) == 0) {
                throw std::runtime_error("Blackhole P150A already owned by PID " + pid);
            }
        }
    }
}

inline constexpr uint32_t tensix_tile_offset(int r, int c) noexcept {
    const int face = ((r >= 16) ? 2 : 0) + ((c >= 16) ? 1 : 0);
    return uint32_t(face * 256 + (r & 15) * 16 + (c & 15));
}

inline const std::array<std::array<uint16_t, 32>, 32>& tile_lut() {
    static const auto lut = []() {
        std::array<std::array<uint16_t, 32>, 32> t{};
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 32; ++c)
                t[size_t(r)][size_t(c)] = static_cast<uint16_t>(tensix_tile_offset(r, c));
        return t;
    }();
    return lut;
}

inline void pack_rm_to_tile_bf16(const uint16_t* src, int M, int K, int M_pad, std::vector<uint16_t>& dst) {
    const int mt = M_pad / 32;
    const int kt = K / 32;
    dst.assign(size_t(mt) * size_t(kt) * 1024u, 0u);
    const auto& lut = tile_lut();
    #pragma omp parallel for schedule(static) if(M >= 64)
    for (int r = 0; r < M; ++r) {
        const int tm = r >> 5, rr = r & 31;
        const uint16_t* srow = src + size_t(r) * size_t(K);
        for (int tk = 0; tk < kt; ++tk) {
            uint16_t* tile = dst.data() + (size_t(tm) * size_t(kt) + size_t(tk)) * 1024u;
            const uint16_t* sp = srow + size_t(tk) * 32u;
            for (int cc = 0; cc < 32; ++cc) tile[lut[size_t(rr)][size_t(cc)]] = sp[cc];
        }
    }
}

inline void pack_weight_t_tile_bf16_padded(const uint16_t* w_nk, int K_full,
                                           int n0, int N_valid, int N_pad, int k0, int K_sub,
                                           std::vector<uint16_t>& dst) {
    const int kt = K_sub / 32;
    const int nt = N_pad / 32;
    dst.assign(size_t(kt) * size_t(nt) * 1024u, 0u);
    const auto& lut = tile_lut();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int tk = 0; tk < kt; ++tk) {
        for (int tn = 0; tn < nt; ++tn) {
            uint16_t* tile = dst.data() + (size_t(tk) * size_t(nt) + size_t(tn)) * 1024u;
            for (int cc = 0; cc < 32; ++cc) {
                const int n_local = tn * 32 + cc;
                if (n_local >= N_valid) continue;
                const uint16_t* wrow = w_nk + size_t(n0 + n_local) * size_t(K_full) + size_t(k0 + tk * 32);
                for (int rr = 0; rr < 32; ++rr) {
                    tile[lut[size_t(rr)][size_t(cc)]] = wrow[rr];
                }
            }
        }
    }
}

inline CoreRangeSet make_row_major_core_range_set(uint32_t n_cores, const CoreCoord& grid) {
    std::vector<CoreRange> ranges;
    const uint32_t full_rows = n_cores / grid.x;
    const uint32_t rem_cols  = n_cores % grid.x;
    if (full_rows > 0u) ranges.emplace_back(CoreCoord{0u, 0u}, CoreCoord{grid.x - 1u, full_rows - 1u});
    if (rem_cols > 0u)  ranges.emplace_back(CoreCoord{0u, full_rows}, CoreCoord{rem_cols - 1u, full_rows});
    return CoreRangeSet(ranges);
}

inline CoreRangeSet make_core_set(const std::vector<CoreCoord>& coords) {
    std::set<CoreRange> ranges;
    for (const auto& c : coords) ranges.emplace(c, c);
    return CoreRangeSet(ranges);
}

inline std::vector<CoreCoord> row_major_cores(uint32_t count, const CoreCoord& grid) {
    std::vector<CoreCoord> out;
    out.reserve(count);
    for (uint32_t y = 0u; y < grid.y && out.size() < count; ++y) {
        for (uint32_t x = 0u; x < grid.x && out.size() < count; ++x) {
            out.emplace_back(x, y);
        }
    }
    return out;
}

inline CBDescriptor make_cb(uint32_t id, uint32_t pages, uint32_t page_bytes, tt::DataFormat fmt, const CoreRangeSet& cores) {
    CBDescriptor cb;
    cb.total_size = pages * page_bytes;
    cb.core_ranges = cores;
    cb.format_descriptors.push_back(CBFormatDescriptor{static_cast<uint8_t>(id), fmt, page_bytes, {}, {}});
    return cb;
}

inline CBDescriptor make_cb_tiled(uint32_t id, uint32_t pages, uint32_t page_bytes, tt::DataFormat fmt,
                                  const CoreRangeSet& cores, uint32_t tile_h) {
    CBDescriptor cb;
    cb.total_size = pages * page_bytes;
    cb.core_ranges = cores;
    cb.format_descriptors.push_back(
        CBFormatDescriptor{static_cast<uint8_t>(id), fmt, page_bytes, TileDescriptor(Tile({tile_h, 32u})), {}});
    return cb;
}

inline CBDescriptor make_cb_sharded_tiled(uint32_t id, uint32_t pages, uint32_t page_bytes, tt::DataFormat fmt,
                                          const CoreRangeSet& cores, Buffer* buf, uint32_t tile_h = 16u) {
    CBDescriptor cb;
    cb.total_size = pages * page_bytes;
    cb.core_ranges = cores;
    cb.buffer = buf;
    cb.format_descriptors.push_back(
        CBFormatDescriptor{static_cast<uint8_t>(id), fmt, page_bytes, TileDescriptor(Tile({tile_h, 32u})), {}});
    return cb;
}

inline std::vector<uint32_t> make_accessor_args(std::initializer_list<const ttnn::Tensor*> tensors, std::vector<uint32_t> prefix = {}) {
    std::vector<uint32_t> out = std::move(prefix);
    for (const auto* t : tensors) {
        const auto a = TensorAccessorArgs(t->buffer()).get_compile_time_args();
        out.insert(out.end(), a.begin(), a.end());
    }
    return out;
}

inline KernelDescriptor make_kernel(
    const std::string& path,
    const CoreRangeSet& cores,
    KernelDescriptor::ConfigDescriptor config,
    std::vector<uint32_t> ct_args = {})
{
    if (!std::filesystem::is_regular_file(path)) {
        throw std::runtime_error("Missing P150 kernel file: " + path);
    }
    KernelDescriptor kd;
    kd.kernel_source = path;
    kd.source_type = KernelDescriptor::SourceType::FILE_PATH;
    kd.core_ranges = cores;
    kd.config = std::move(config);
    kd.compile_time_args = std::move(ct_args);
    return kd;
}

inline ttnn::Tensor run_generic_preserving_topology(
    const std::vector<ttnn::Tensor>& tensors,
    const ProgramDescriptor& program)
{
    if (tensors.empty()) throw std::invalid_argument("run_generic_preserving_topology: empty tensor list");
    const auto topo = tensors.back().tensor_topology();
    auto res = ttnn::generic_op(tensors, program);
    if (res.buffer() != tensors.back().buffer()) {
        throw std::runtime_error("ttnn::generic_op replaced caller-owned output buffer");
    }
    res.update_tensor_topology(topo);
    return res;
}

inline MemoryConfig make_l1_width_ncores(uint32_t rows, uint32_t total_cols, uint32_t n_cores, const CoreCoord& grid) {
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(
            make_row_major_core_range_set(n_cores, grid),
            {rows, total_cols / n_cores},
            ShardOrientation::ROW_MAJOR));
}

inline MemoryConfig make_dram_width_sharded(const distributed::MeshDevice& mesh, uint32_t K, uint32_t N) {
    const CoreCoord dram_grid = mesh.dram_grid_size();
    const uint32_t num_banks = uint32_t(dram_grid.x * dram_grid.y);
    const uint32_t per_bank_n = ((N / 32u + num_banks - 1u) / num_banks) * 32u;
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::DRAM,
        ShardSpec(
            CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{dram_grid.x - 1u, dram_grid.y - 1u})),
            {K, per_bank_n},
            ShardOrientation::ROW_MAJOR));
}

inline ttnn::Tensor alloc_tensor_mc(distributed::MeshDevice& mesh, const Shape& shape, DataType dtype,
                                    Layout layout, const MemoryConfig& mc, bool sharded_axis0, uint32_t tile_h = 32u) {
    const PageConfig pc = (layout == Layout::TILE) ? PageConfig(layout, Tile({tile_h, 32u})) : PageConfig(layout);
    return ttnn::create_device_tensor(
        TensorSpec(shape, TensorLayout(dtype, pc, mc)),
        &mesh,
        sharded_axis0
            ? TensorTopology::create_sharded_tensor_topology(mesh.shape(), 0)
            : TensorTopology::create_fully_replicated_tensor_topology(mesh.shape()));
}

inline void write_tp_shards(distributed::MeshDevice& mesh, ttnn::Tensor& dst, int tp,
                            const void* tp0, const void* tp1, bool blocking = true) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&dst.mesh_buffer()), [](auto*) {});
    std::vector<distributed::ShardDataTransfer> xf;
    xf.push_back(distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(const_cast<void*>(tp0)));
    if (tp >= 2) {
        xf.push_back(distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(const_cast<void*>(tp1)));
    }
    mesh.mesh_command_queue().enqueue_write_shards(borrowed, xf, blocking);
}

inline void write_replicated_all_devs(distributed::MeshDevice& mesh, ttnn::Tensor& dst, const void* data, bool blocking = false) {
    const distributed::MeshCoordinateRange all_devs(mesh.shape());
    mesh.mesh_command_queue().enqueue_write_shard_to_sub_grid(
        dst.mesh_buffer(), const_cast<void*>(data), all_devs, blocking, BufferRegion(0, dst.buffer()->size()));
}

inline void read_tp_shards_blocking(distributed::MeshDevice& mesh, const ttnn::Tensor& src, int tp,
                                    void* dst0, void* dst1) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&src.mesh_buffer()), [](auto*) {});
    std::vector<distributed::ShardDataTransfer> xf;
    xf.push_back(distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 0}}.host_data(dst0));
    if (tp >= 2) {
        xf.push_back(distributed::ShardDataTransfer{distributed::MeshCoordinate{0, 1}}.host_data(dst1));
    }
    mesh.mesh_command_queue().enqueue_read_shards(xf, borrowed, true);
}

inline void read_shard_region_blocking(distributed::MeshDevice& mesh, const ttnn::Tensor& src, int col,
                                       size_t offset, size_t size, void* dst) {
    auto borrowed = std::shared_ptr<distributed::MeshBuffer>(
        const_cast<distributed::MeshBuffer*>(&src.mesh_buffer()), [](auto*) {});
    mesh.mesh_command_queue().enqueue_read_shards(
        {distributed::ShardDataTransfer{distributed::MeshCoordinate{0, uint32_t(col)}}
             .host_data(dst)
             .region(BufferRegion(offset, size))},
        borrowed, true);
}

inline uint32_t largest_divisor_le(uint32_t x, uint32_t max_d) {
    for (uint32_t d = std::min(x, max_d); d >= 1u; --d) {
        if (x % d == 0u) return d;
    }
    return 1u;
}

} // namespace detail

struct LayerP150Tensors {
    bool is_global = false;
    bool is_kv_shared = false;
    bool k_eq_v = false;
    int head_dim = 256;
    int kv_tp = 4;
    float layer_scalar = 1.0f;
    uint32_t layer_scalar_bits = 0x3F800000u;

    // Compact TILE [1, 1, 1, H] direct BF16 RMSNorm gammas (for prefill)
    ttnn::Tensor in_norm_rm;
    ttnn::Tensor post_attn_norm_rm;
    ttnn::Tensor pre_ffn_norm_rm;
    ttnn::Tensor post_ffn_norm_rm;
    // Extra 26B-A4B MoE norms
    ttnn::Tensor post_ffn1_norm_rm;
    ttnn::Tensor pre_ffn2_norm_rm;
    ttnn::Tensor post_ffn2_norm_rm;
    // Extra E4B PLE norm & weights
    ttnn::Tensor post_ple_norm_rm;
    ttnn::Tensor w_ple_gate_dram;
    ttnn::Tensor w_ple_proj_dram;

    // DRAM WIDTH_SHARDED (8 banks) lossless BF16 weights
    ttnn::Tensor w_qkv_dram;     // [H, (Q_tp + (k_eq_v?1:2)*KV_tp) * D] or [H, Q_tp*D] if kv_shared
    ttnn::Tensor w_o_dram;       // [Q_tp * D, H]
    ttnn::Tensor w_gate_up_dram; // [H, 2 * I_tp] interleaved across ffn_cores
    ttnn::Tensor w_down_dram;    // [I_tp, H]

    // 26B-A4B MoE tensors
    ttnn::Tensor w_router_dram;      // [H, 128] DRAM WIDTH_SHARDED (pre-folded router_scale / sqrt(H))
    ttnn::Tensor w_moe_gate_up_dram; // [128 * H, 2 * moe_I_tp] DRAM interleaved TILE
    ttnn::Tensor w_moe_down_dram;    // [128 * moe_I_tp, H] DRAM interleaved TILE

    // GDDR6 / L1 [1, KV_tp, kv_slots, D] sliding ring or max_ctx global KV caches
    ttnn::Tensor k_cache;
    ttnn::Tensor v_cache;
};

class MgP150Engine {
public:
    struct Top64StepResult {
        std::array<float, 128>   vals{};
        std::array<int32_t, 128> ids{};
        int count = 0;
        int32_t top1_token = -1;
    };

    MgP150Engine() = default;
    ~MgP150Engine() { shutdown(); }

    MgP150Engine(const MgP150Engine&) = delete;
    MgP150Engine& operator=(const MgP150Engine&) = delete;

    void init(const std::string& model_dir,
              const ModelSpec& spec,
              const std::vector<int>& device_ids,
              bool hifi4,
              int max_ctx)
    {
        shutdown();
        spec_ = spec;
        hifi4_ = hifi4;
        max_ctx_ = std::max(512, max_ctx);
        sliding_kv_slots_ = (max_ctx_ <= 512)
            ? std::min<uint32_t>(512u, uint32_t(spec_.sliding_window))
            : uint32_t(spec_.sliding_window);
        pinned_sliding_layers_ = 0u;
        kernel_dir_ = resolve_kernel_dir();

        shards_.open_dir(model_dir);
        if (!shards_.has("model.language_model.embed_tokens.weight")) {
            throw std::runtime_error("MgP150Engine: missing model.language_model.embed_tokens.weight");
        }
        embed_host_ = shards_.at("model.language_model.embed_tokens.weight").as_bf16();
        if (spec_.ple_dim > 0) {
            if (!shards_.has("model.language_model.embed_tokens_per_layer.weight")) {
                throw std::runtime_error("MgP150Engine: missing model.language_model.embed_tokens_per_layer.weight");
            }
            ple_host_ = shards_.at("model.language_model.embed_tokens_per_layer.weight").as_bf16();
        }

        tp_ = (device_ids.size() >= 2) ? 2 : 1;
        if (spec_.variant == ModelVariant::MedGemma2_26B_A4B && tp_ < 2) {
            throw std::runtime_error("MgP150Engine: medgemma-2-26b-a4b-it requires 2x P150A (--devices 0,1)");
        }
        configure_geometry();

        detail::check_no_existing_p150_owner();
        if (tp_ == 2) {
            tt::tt_fabric::FabricRouterConfig router_cfg{};
            router_cfg.max_packet_payload_size_bytes = 8192u;
            tt::tt_fabric::SetFabricConfig(
                tt::tt_fabric::FabricConfig::FABRIC_1D,
                tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
                std::nullopt,
                tt::tt_fabric::FabricTensixConfig::DISABLED,
                tt::tt_fabric::FabricUDMMode::DISABLED,
                tt::tt_fabric::FabricManagerMode::DEFAULT,
                router_cfg);
        }

        ttnn::MeshShape shape(1u, static_cast<uint32_t>(tp_));
        std::vector<int> phys_ids;
        for (int i = 0; i < tp_; ++i) {
            phys_ids.push_back(i < int(device_ids.size()) ? device_ids[size_t(i)] : i);
        }

        const auto dispatch = ttnn::device::create_cluster_aware_dispatch_config();
        const uint32_t trace_bytes = 160u << 20;
        mesh_ = ttnn::distributed::open_mesh_device(
            shape, 0u, trace_bytes, 1u, dispatch, std::nullopt, phys_ids);
        if (!mesh_) {
            throw std::runtime_error("MgP150Engine: open_mesh_device returned null");
        }

        grid_ = mesh_->compute_with_storage_grid_size();
        cores_per_card_ = uint32_t(grid_.x * grid_.y);

        ck_hifi4_ = ttnn::ComputeKernelConfig{
            tt::tt_metal::MathFidelity::HiFi4, /*math_approx_mode=*/false,
            /*fp32_dest_acc_en=*/true, /*packer_l1_acc=*/true, /*dst_full_sync_en=*/false};
        ck_matmul_ = ttnn::ComputeKernelConfig{
            hifi4_ ? tt::tt_metal::MathFidelity::HiFi4 : tt::tt_metal::MathFidelity::HiFi2,
            /*math_approx_mode=*/false,
            /*fp32_dest_acc_en=*/true, /*packer_l1_acc=*/true, /*dst_full_sync_en=*/false};

        const uint32_t H = uint32_t(spec_.hidden_size);
        mc_x_8_     = detail::make_l1_width_ncores(32u, H, 8u, grid_);
        mc_ao_s_8_  = detail::make_l1_width_ncores(32u, uint32_t(q_tp_ * spec_.head_dim), 8u, grid_);
        mc_ao_g_8_  = detail::make_l1_width_ncores(32u, uint32_t(q_tp_ * spec_.global_head_dim), 8u, grid_);
        mc_act_ffn_ = detail::make_l1_width_ncores(32u, uint32_t(inter_tp_), ffn_cores_, grid_);
        mc_l1_ws_auto_ = tt::tt_metal::MemoryConfig(tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED, tt::tt_metal::BufferType::L1);

        {
            const tt::tt_metal::CoreCoord p0 = mesh_->worker_core_from_logical_core(tt::tt_metal::CoreCoord{0, 0});
            c0_phys_x_ = uint32_t(p0.x);
            c0_phys_y_ = uint32_t(p0.y);
            mcast8_x0_ = mcast8_x1_ = c0_phys_x_;
            mcast8_y0_ = mcast8_y1_ = c0_phys_y_;
            for (uint32_t x = 0u; x < 8u; ++x) {
                const tt::tt_metal::CoreCoord pp = mesh_->worker_core_from_logical_core(tt::tt_metal::CoreCoord{x, 0});
                mcast8_x0_ = std::min(mcast8_x0_, uint32_t(pp.x));
                mcast8_y0_ = std::min(mcast8_y0_, uint32_t(pp.y));
                mcast8_x1_ = std::max(mcast8_x1_, uint32_t(pp.x));
                mcast8_y1_ = std::max(mcast8_y1_, uint32_t(pp.y));
            }
            if (tp_ == 2) {
                const size_t planes = tt::tt_fabric::experimental::get_number_of_available_routing_planes(*mesh_, 1, 0);
                num_ar_links_ = uint32_t(std::max<size_t>(2u, std::min<size_t>(4u, planes)));
            } else {
                num_ar_links_ = 1u;
            }
        }

        init_rope_and_kv_caches();
        upload_weights();
        init_decode_buffers_and_capture_traces();

        const uint64_t l1_per_core = l1_bytes_per_card_ / std::max(1u, cores_per_card_);
        if (l1_per_core > detail::kL1SafeLimitPerCore) {
            throw std::runtime_error("MgP150Engine: L1 SRAM ceiling exceeded (" + std::to_string(l1_per_core) + " B/core)");
        }

        initialized_ = true;
        cur_seq_len_ = 0;
    }

    void shutdown() noexcept {
        if (mesh_) {
            try {
                mesh_->mesh_command_queue().finish();
                if (tr_decode_full_) mesh_->release_mesh_trace(*tr_decode_full_);
                if (tr_lm_head_)     mesh_->release_mesh_trace(*tr_lm_head_);
            } catch (...) {}
        }
        tr_decode_full_.reset();
        tr_lm_head_.reset();

        step_in_l1_ = ttnn::Tensor();
        card_id_l1_ = ttnn::Tensor();
        x_emb_part_l1_ = ttnn::Tensor();
        x_tail_in_l1_ = ttnn::Tensor();
        x_cur_l1_ = ttnn::Tensor();
        h1_l1_ = ttnn::Tensor();
        h2_l1_ = ttnn::Tensor();
        xn_8_l1_ = ttnn::Tensor();
        fn_ffn_l1_ = ttnn::Tensor();
        fn_lm_l1_ = ttnn::Tensor();
        act_ffn_l1_ = ttnn::Tensor();
        q_attn_s_l1_ = ttnn::Tensor();
        q_attn_g_l1_ = ttnn::Tensor();
        ao_s_l1_ = ttnn::Tensor();
        ao_g_l1_ = ttnn::Tensor();
        xn_router_l1_ = ttnn::Tensor();
        fn_moe_l1_ = ttnn::Tensor();
        h_shared_l1_ = ttnn::Tensor();
        h_moe_l1_ = ttnn::Tensor();
        moe_part_l1_ = ttnn::Tensor();
        moe_topk_l1_ = ttnn::Tensor();
        moe_act_l1_ = ttnn::Tensor();
        per_expert_scale_l1_ = ttnn::Tensor();
        tok_ple_l1_ = ttnn::Tensor();
        ple_half_l1_ = ttnn::Tensor();
        ple_ar_buf_l1_ = ttnn::Tensor();
        ple_proj_norm_l1_ = ttnn::Tensor();
        pm_out_l1_ = ttnn::Tensor();
        w_ple_model_proj_dram_ = ttnn::Tensor();
        top64_out_l1_ = ttnn::Tensor();
        logits_row0_dram_ = ttnn::Tensor();
        for (auto& t : ar_buf_8_l1_) t = ttnn::Tensor();
        ar_sem_.clear();

        rope_global_dram_ = ttnn::Tensor();
        rope_sliding_dram_ = ttnn::Tensor();
        q_norms_dev_ = ttnn::Tensor();
        k_norms_dev_ = ttnn::Tensor();
        final_norm_rm_ = ttnn::Tensor();
        unit_norm_rm_ = ttnn::Tensor();
        all_norms_l1_ = ttnn::Tensor();
        for (auto& t : w_lm_slice_dram_) t = ttnn::Tensor();
        for (auto& L : layers_) {
            L.in_norm_rm = ttnn::Tensor();
            L.post_attn_norm_rm = ttnn::Tensor();
            L.pre_ffn_norm_rm = ttnn::Tensor();
            L.post_ffn_norm_rm = ttnn::Tensor();
            L.post_ffn1_norm_rm = ttnn::Tensor();
            L.pre_ffn2_norm_rm = ttnn::Tensor();
            L.post_ffn2_norm_rm = ttnn::Tensor();
            L.post_ple_norm_rm = ttnn::Tensor();
            L.w_ple_gate_dram = ttnn::Tensor();
            L.w_ple_proj_dram = ttnn::Tensor();
            L.w_qkv_dram = ttnn::Tensor();
            L.w_o_dram = ttnn::Tensor();
            L.w_gate_up_dram = ttnn::Tensor();
            L.w_down_dram = ttnn::Tensor();
            L.w_router_dram = ttnn::Tensor();
            L.w_moe_gate_up_dram = ttnn::Tensor();
            L.w_moe_down_dram = ttnn::Tensor();
            L.k_cache = ttnn::Tensor();
            L.v_cache = ttnn::Tensor();
        }
        layers_.clear();

        if (mesh_) {
            try {
                mesh_->mesh_command_queue().finish();
                ttnn::distributed::close_mesh_device(mesh_);
            } catch (...) {}
            mesh_.reset();
        }
        if (tp_ == 2) {
            try {
                tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::DISABLED);
            } catch (...) {}
        }
        shards_.close();
        embed_host_ = nullptr;
        ple_host_ = nullptr;
        initialized_ = false;
        trace_captured_ = false;
        l1_bytes_per_card_ = 0;
        gddr6_bytes_per_card_ = 0;
        pinned_sliding_layers_ = 0u;
        sliding_kv_slots_ = uint32_t(ModelSpec::kSlidingWindowMax);
        cur_seq_len_ = 0;
    }

    bool initialized() const noexcept { return initialized_; }
    const ModelSpec& spec() const noexcept { return spec_; }
    int tp() const noexcept { return tp_; }
    bool hifi4() const noexcept { return hifi4_; }
    int cur_seq_len() const noexcept { return cur_seq_len_; }
    uint32_t cores_per_card() const noexcept { return cores_per_card_; }
    uint32_t trace_captured() const noexcept { return trace_captured_ ? 1u : 0u; }
    uint64_t l1_bytes_per_card() const noexcept { return l1_bytes_per_card_; }
    uint64_t l1_bytes_per_core() const noexcept { return l1_bytes_per_card_ / std::max(1u, cores_per_card_); }
    uint64_t gddr6_bytes_per_card() const noexcept { return gddr6_bytes_per_card_; }
    uint32_t pinned_sliding_layers() const noexcept { return pinned_sliding_layers_; }
    uint32_t sliding_kv_slots() const noexcept { return sliding_kv_slots_; }
    uint64_t l1_headroom_bytes() const noexcept {
        const uint64_t lim = uint64_t(std::max(1u, cores_per_card_)) * detail::kL1SafeLimitPerCore;
        return (lim > l1_bytes_per_card_) ? (lim - l1_bytes_per_card_) : 0ULL;
    }
    uint32_t mid_token_host_barriers() const noexcept { return trace_captured_ ? 0u : 1u; }
    uint32_t trace_replays_per_token() const noexcept { return trace_captured_ ? 1u : 0u; }

    void reset_kv() noexcept {
        cur_seq_len_ = 0;
    }

    static int32_t sample_top128(const Top64StepResult& r, const SamplingParams& sp, Xoroshiro128PP& rng,
                                 const std::vector<int32_t>* rep_history = nullptr,
                                 const std::vector<uint8_t>* rep_exempt = nullptr) {
        if (r.count <= 0) return r.top1_token;
        struct Item { float v; int32_t id; };
        std::array<Item, 128> items{};
        for (int i = 0; i < r.count; ++i) items[size_t(i)] = {r.vals[size_t(i)], r.ids[size_t(i)]};
        if (rep_history && !rep_history->empty() &&
            std::isfinite(sp.repetition_penalty) && sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f) {
            constexpr size_t kRepWindow = 256u;
            const size_t n = std::min(rep_history->size(), kRepWindow);
            const size_t beg = rep_history->size() - n;
            for (int i = 0; i < r.count; ++i) {
                const int32_t id = items[size_t(i)].id;
                const bool exempt = is_gemma4_control_token(id) ||
                    (rep_exempt != nullptr && id >= 0 && size_t(id) < rep_exempt->size() &&
                     (*rep_exempt)[size_t(id)] != 0u);
                if (exempt) continue;
                bool seen = false;
                for (size_t j = beg; j < rep_history->size(); ++j) {
                    if ((*rep_history)[j] == id) { seen = true; break; }
                }
                if (seen) {
                    float& v = items[size_t(i)].v;
                    v = (v < 0.0f) ? (v * sp.repetition_penalty) : (v / sp.repetition_penalty);
                }
            }
        }
        const int k = (sp.temperature <= 0.0f || sp.top_k == 1)
            ? 1
            : std::min(r.count, (sp.top_k > 0 && sp.top_k <= 64) ? sp.top_k : 64);
        std::partial_sort(items.begin(), items.begin() + k, items.begin() + r.count,
                          [](const Item& a, const Item& b) {
                              if (a.v != b.v) return a.v > b.v;
                              return a.id < b.id;
                          });
        if (sp.temperature <= 0.0f || sp.top_k == 1) return items[0].id;
        const float max_l = items[0].v;
        const double inv_t = 1.0 / double(sp.temperature);
        double probs[64];
        double sum = 0.0;
        for (int i = 0; i < k; ++i) {
            probs[i] = std::exp((double(items[size_t(i)].v) - double(max_l)) * inv_t);
            sum += probs[i];
        }
        int keep = k;
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            const double thr = double(sp.top_p) * sum;
            for (int i = 0; i < k; ++i) {
                cum += probs[i];
                if (cum >= thr) { keep = i + 1; break; }
            }
            sum = 0.0;
            for (int i = 0; i < keep; ++i) sum += probs[i];
        }
        const double u = rng.next_f64() * sum;
        double acc = 0.0;
        for (int i = 0; i < keep; ++i) {
            acc += probs[i];
            if (u <= acc) return items[size_t(i)].id;
        }
        return items[size_t(keep - 1)].id;
    }

    void prepare_prefill_embeds(const int32_t* prompt_ids,
                                int num_tokens,
                                const MgP150VisualSpanDesc* spans,
                                int num_spans,
                                const uint16_t* visual_embeds_bf16,
                                std::vector<uint16_t>& out_bf16) const
    {
        const int H = spec_.hidden_size;
        const float escale = spec_.embed_scale_bf16;
        out_bf16.resize(static_cast<size_t>(num_tokens) * size_t(H));
        #pragma omp parallel for schedule(static) if(num_tokens >= 64)
        for (int i = 0; i < num_tokens; ++i) {
            int32_t tok = prompt_ids[i];
            if (tok < 0 || tok >= spec_.vocab_size) tok = 0;
            const uint16_t* src = embed_host_ + static_cast<size_t>(tok) * size_t(H);
            uint16_t* dst = out_bf16.data() + static_cast<size_t>(i) * size_t(H);
            for (int d = 0; d < H; ++d) {
                dst[d] = f32_to_bf16_rne(bf16_to_f32(src[d]) * escale);
            }
        }
        for (int s = 0; s < num_spans; ++s) {
            const auto& sp = spans[s];
            if (sp.pos_start >= 0 && sp.pos_start + sp.num_tokens <= num_tokens && visual_embeds_bf16 != nullptr) {
                std::memcpy(out_bf16.data() + static_cast<size_t>(sp.pos_start) * size_t(H),
                            visual_embeds_bf16 + static_cast<size_t>(sp.embed_offset) * size_t(H),
                            static_cast<size_t>(sp.num_tokens) * size_t(H) * sizeof(uint16_t));
            }
        }
    }

    double prefill(const int32_t* prompt_ids,
                   int num_tokens,
                   const MgP150VisualSpanDesc* spans,
                   int num_spans,
                   const uint16_t* visual_embeds_bf16,
                   float* logits_out,
                   int32_t* top1_out,
                   Top64StepResult* top64_out = nullptr)
    {
        using namespace detail;
        if (!initialized_) throw std::runtime_error("MgP150Engine: not initialized");
        if (num_tokens <= 0 || num_tokens > max_ctx_) {
            throw std::runtime_error("MgP150Engine::prefill: invalid num_tokens");
        }
        reset_kv();

        if (num_tokens == 1 && num_spans == 0) {
            return decode_step(prompt_ids[0], logits_out, top1_out, top64_out);
        }

        const auto t0 = std::chrono::steady_clock::now();
        const int M_pf  = num_tokens;
        const int M_pad = (M_pf >= 256) ? (((M_pf + 255) / 256) * 256)
                                        : ((M_pf >= 64) ? (((M_pf + 63) / 64) * 64) : (((M_pf + 31) / 32) * 32));
        const int H = spec_.hidden_size;

        // 1. Prepare embeddings [M_pf, H] BF16 (with Gemma 4 Vision spans) -> upload to P150 DRAM TILE
        std::vector<uint16_t> host_embeds;
        prepare_prefill_embeds(prompt_ids, M_pf, spans, num_spans, visual_embeds_bf16, host_embeds);

        std::vector<uint16_t> h_tile;
        pack_rm_to_tile_bf16(host_embeds.data(), M_pf, H, M_pad, h_tile);
        auto h_dev = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, uint32_t(M_pad), uint32_t(H)}),
                                     tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                     ttnn::DRAM_MEMORY_CONFIG, false);
        write_replicated_all_devs(*mesh_, h_dev, h_tile.data(), false);

        // If E4B PLE enabled, precompute [num_layers, M_pf, P] host per-layer combined PLE embeddings
        // = (RMSNorm(matmul(h_dev, w_ple_model_proj) / sqrt(H)) * proj_norm + tok_ple * sqrt(P)) / sqrt(2)
        std::vector<std::vector<uint16_t>> ple_prefill_per_layer;
        if (spec_.ple_dim > 0) {
            const int P = spec_.ple_dim;
            const int NL = spec_.num_layers;
            auto ple_proj_full = matmul_prefill(h_dev, w_ple_model_proj_dram_, uint32_t(M_pad), uint32_t(H),
                                                uint32_t((NL * P) / tp_));
            const int total_ple_cols = NL * P;
            const int shard_cols = total_ple_cols / tp_;
            const int kt_shard = shard_cols / 32;
            const size_t shard_elems = size_t(M_pad / 32) * size_t(kt_shard) * 1024u;
            std::vector<uint16_t> raw_s0(shard_elems);
            std::vector<uint16_t> raw_s1;
            read_shard_region_blocking(*mesh_, ple_proj_full, 0, 0, raw_s0.size() * 2u, raw_s0.data());
            if (tp_ == 2) {
                raw_s1.resize(shard_elems);
                read_shard_region_blocking(*mesh_, ple_proj_full, 1, 0, raw_s1.size() * 2u, raw_s1.data());
            }
            ple_proj_full.deallocate();

            const uint16_t* pnorm_w = shards_.at("model.language_model.per_layer_projection_norm.weight").as_bf16();
            const float inv_sq_h = 1.0f / std::sqrt(float(H));
            const float sq_p = std::sqrt(float(P));
            const float inv_sq2 = 0.7071067811865475f;
            const auto& lut = tile_lut();
            ple_prefill_per_layer.resize(size_t(NL));
            for (int l = 0; l < NL; ++l) {
                ple_prefill_per_layer[size_t(l)].resize(size_t(M_pf) * size_t(P));
            }
            #pragma omp parallel for schedule(static) if(M_pf >= 32)
            for (int m = 0; m < M_pf; ++m) {
                const int tm = m >> 5, rr = m & 31;
                const int32_t tid = std::max(0, std::min(spec_.vocab_size - 1, prompt_ids[m]));
                const uint16_t* tok_row = ple_host_ + size_t(tid) * size_t(NL * P);
                for (int l = 0; l < NL; ++l) {
                    float buf[256];
                    float ss = 0.0f;
                    const int col_base = l * P;
                    for (int d = 0; d < P; ++d) {
                        const int global_col = col_base + d;
                        const int rank = global_col / shard_cols;
                        const int local_col = global_col - rank * shard_cols;
                        const int tk = local_col >> 5;
                        const int cc = local_col & 31;
                        const uint16_t* sbuf = (rank == 0) ? raw_s0.data() : raw_s1.data();
                        const uint16_t raw = sbuf[(size_t(tm) * size_t(kt_shard) + size_t(tk)) * 1024u + lut[size_t(rr)][size_t(cc)]];
                        const float v = bf16_to_f32(raw) * inv_sq_h;
                        buf[d] = v;
                        ss += v * v;
                    }
                    const float inv = 1.0f / std::sqrt(ss / float(P) + spec_.rms_norm_eps);
                    uint16_t* dst = ple_prefill_per_layer[size_t(l)].data() + size_t(m) * size_t(P);
                    for (int d = 0; d < P; ++d) {
                        const float pn = buf[d] * inv * bf16_to_f32(pnorm_w[d]);
                        const float pt = bf16_to_f32(tok_row[size_t(l) * size_t(P) + size_t(d)]) * sq_p;
                        dst[d] = f32_to_bf16_rne((pn + pt) * inv_sq2);
                    }
                }
            }
        }

        // 2. Preallocate sliding (D=256) and global (D=512) prefill SDPA scratch tensors
        const int D_s = spec_.head_dim;
        const int D_g = spec_.global_head_dim;
        auto q_s_sdpa = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, uint32_t(q_tp_), uint32_t(M_pad), uint32_t(D_s)}),
                                        tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, tp_ == 2);
        auto k_s_sdpa = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, uint32_t(kv_s_tp_), uint32_t(M_pad), uint32_t(D_s)}),
                                        tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, tp_ == 2);
        auto v_s_sdpa = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, uint32_t(kv_s_tp_), uint32_t(M_pad), uint32_t(D_s)}),
                                        tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, tp_ == 2);

        auto q_g_sdpa = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, uint32_t(q_tp_), uint32_t(M_pad), uint32_t(D_g)}),
                                        tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, tp_ == 2);
        auto k_g_sdpa = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, uint32_t(kv_g_tp_), uint32_t(M_pad), uint32_t(D_g)}),
                                        tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, tp_ == 2);
        auto v_g_sdpa = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, uint32_t(kv_g_tp_), uint32_t(M_pad), uint32_t(D_g)}),
                                        tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, tp_ == 2);

        // Cached SDPA K/V tensors for E4B KV-shared layers
        ttnn::Tensor shared_k_s, shared_v_s, shared_k_g, shared_v_g;
        int last_unshared_s = -1, last_unshared_g = -1;
        if (spec_.num_kv_shared_layers > 0) {
            for (int l = 0; l < spec_.num_layers; ++l) {
                if (!layers_[size_t(l)].is_kv_shared) {
                    if (layers_[size_t(l)].is_global) last_unshared_g = l;
                    else last_unshared_s = l;
                }
            }
            shared_k_s = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, uint32_t(kv_s_tp_), uint32_t(M_pad), uint32_t(D_s)}),
                                         tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, tp_ == 2);
            shared_v_s = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, uint32_t(kv_s_tp_), uint32_t(M_pad), uint32_t(D_s)}),
                                         tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, tp_ == 2);
            shared_k_g = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, uint32_t(kv_g_tp_), uint32_t(M_pad), uint32_t(D_g)}),
                                         tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, tp_ == 2);
            shared_v_g = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, uint32_t(kv_g_tp_), uint32_t(M_pad), uint32_t(D_g)}),
                                         tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, tp_ == 2);
        }

        const uint32_t sdpa_chunk_s = (M_pad >= 64) ? 64u : uint32_t(M_pad);
        const uint32_t sdpa_chunk_g = (M_pad >= 32) ? 32u : uint32_t(M_pad);
        ttnn::operations::transformer::SDPAProgramConfig sdpa_pc_s{};
        sdpa_pc_s.compute_with_storage_grid_size = tt::tt_metal::CoreCoord{8, 8};
        sdpa_pc_s.q_chunk_size = sdpa_chunk_s;
        sdpa_pc_s.k_chunk_size = sdpa_chunk_s;
        sdpa_pc_s.exp_approx_mode = false;

        ttnn::operations::transformer::SDPAProgramConfig sdpa_pc_g{};
        sdpa_pc_g.compute_with_storage_grid_size = tt::tt_metal::CoreCoord{8, 8};
        sdpa_pc_g.q_chunk_size = sdpa_chunk_g;
        sdpa_pc_g.k_chunk_size = sdpa_chunk_g;
        sdpa_pc_g.exp_approx_mode = false;

        // 3. Execute all transformer layers (30L MoE on 26B-A4B, 42L Dense+PLE on E4B)
        for (int l = 0; l < spec_.num_layers; ++l) {
            auto& L = layers_[size_t(l)];
            const int D = L.head_dim;
            const uint32_t q_tp_cols = uint32_t(q_tp_ * D);
            const uint32_t qkv_proj_cols = L.is_kv_shared
                ? q_tp_cols
                : uint32_t((q_tp_ + (L.k_eq_v ? 1 : 2) * L.kv_tp) * D);

            auto xn = ttnn::rms_norm(h_dev, spec_.rms_norm_eps, L.in_norm_rm,
                                     std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
            auto qkv = matmul_prefill(xn, L.w_qkv_dram, uint32_t(M_pad), uint32_t(H), qkv_proj_cols);
            xn.deallocate();

            auto& q_sdpa = L.is_global ? q_g_sdpa : q_s_sdpa;
            auto& k_sdpa = (l == last_unshared_s) ? shared_k_s : ((l == last_unshared_g) ? shared_k_g : (L.is_global ? k_g_sdpa : k_s_sdpa));
            auto& v_sdpa = (l == last_unshared_s) ? shared_v_s : ((l == last_unshared_g) ? shared_v_g : (L.is_global ? v_g_sdpa : v_s_sdpa));

            launch_prefill_headnorm_rope_kv(qkv, q_sdpa, k_sdpa, v_sdpa, L.k_cache, L.v_cache, l, M_pf, M_pad, 0);
            qkv.deallocate();

            const auto& k_use = L.is_kv_shared ? (L.is_global ? shared_k_g : shared_k_s) : k_sdpa;
            const auto& v_use = L.is_kv_shared ? (L.is_global ? shared_v_g : shared_v_s) : v_sdpa;

            auto ao = ttnn::transformer::scaled_dot_product_attention(
                q_sdpa, k_use, v_use, std::nullopt, /*is_causal=*/true, /*scale=*/1.0f,
                L.is_global ? std::nullopt : std::optional<uint32_t>(uint32_t(spec_.sliding_window)),
                ttnn::DRAM_MEMORY_CONFIG, L.is_global ? sdpa_pc_g : sdpa_pc_s, ck_hifi4_,
                std::nullopt, std::nullopt, 0u, std::nullopt, /*output_concat_heads=*/true);

            auto op = matmul_prefill(ao, L.w_o_dram, uint32_t(M_pad), q_tp_cols, uint32_t(H));
            ao.deallocate();
            auto os = (tp_ == 2)
                ? ttnn::all_reduce(op, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear)
                : op;
            if (tp_ == 2) op.deallocate();

            auto on = ttnn::rms_norm(os, spec_.rms_norm_eps, L.post_attn_norm_rm,
                                     std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
            os.deallocate();
            auto h1 = ttnn::add(h_dev, on, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
            on.deallocate();
            h_dev.deallocate();

            if (spec_.enable_moe_block) {
                // 3a. Shared Dense MLP
                auto fn = ttnn::rms_norm(h1, spec_.rms_norm_eps, L.pre_ffn_norm_rm,
                                         std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
                auto gu = matmul_prefill(fn, L.w_gate_up_dram, uint32_t(M_pad), uint32_t(H), uint32_t(inter_tp_ * 2));
                fn.deallocate();
                auto act = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, uint32_t(M_pad), uint32_t(inter_tp_)}),
                                           tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                           ttnn::DRAM_MEMORY_CONFIG, tp_ == 2);
                launch_prefill_geglu(gu, act, M_pad);
                gu.deallocate();
                auto dp = matmul_prefill(act, L.w_down_dram, uint32_t(M_pad), uint32_t(inter_tp_), uint32_t(H));
                act.deallocate();
                auto ds = ttnn::all_reduce(dp, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
                dp.deallocate();
                auto shared_n = ttnn::rms_norm(ds, spec_.rms_norm_eps, L.post_ffn1_norm_rm,
                                               std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
                ds.deallocate();

                // 3b. Router + Top-8 MoE across M_pf tokens using hardware Tensix FPU MoE kernels
                auto fn2   = ttnn::rms_norm(h1, spec_.rms_norm_eps, L.pre_ffn2_norm_rm,
                                            std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
                auto r_in  = ttnn::rms_norm(h1, spec_.rms_norm_eps, unit_norm_rm_,
                                            std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
                auto r_log = matmul_prefill(r_in, L.w_router_dram, uint32_t(M_pad), uint32_t(H), 128u);
                r_in.deallocate();

                std::vector<uint16_t> r_tiles(size_t(M_pad / 32) * 4u * 1024u);
                read_shard_region_blocking(*mesh_, r_log, 0, 0, r_tiles.size() * 2u, r_tiles.data());
                r_log.deallocate();

                auto moe_out_dev = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, uint32_t(M_pad), uint32_t(H)}),
                                                   tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                                   ttnn::DRAM_MEMORY_CONFIG, true);
                {
                    std::vector<uint8_t> z(moe_out_dev.buffer()->size(), 0u);
                    write_replicated_all_devs(*mesh_, moe_out_dev, z.data(), true);
                }

                const auto& lut = tile_lut();
                const auto& psc = host_per_expert_scale_[size_t(l)];
                for (int m = 0; m < M_pf; ++m) {
                    const int tm = m >> 5, rr = m & 31;
                    float sc_f[128];
                    float mx = -1e30f;
                    for (int e = 0; e < spec_.num_experts; ++e) {
                        const int tk = e >> 5, cc = e & 31;
                        const uint16_t raw = r_tiles[(size_t(tm) * 4u + size_t(tk)) * 1024u + lut[size_t(rr)][size_t(cc)]];
                        sc_f[e] = bf16_to_f32(raw);
                        if (sc_f[e] > mx) mx = sc_f[e];
                    }
                    double sum_e = 0.0;
                    for (int e = 0; e < spec_.num_experts; ++e) {
                        sc_f[e] = std::exp(sc_f[e] - mx);
                        sum_e += sc_f[e];
                    }
                    const double inv_sum = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
                    std::array<uint32_t, 16> tk_pkt{};
                    std::array<uint8_t, 128> used{};
                    double top_sum = 0.0;
                    float probs[8]{};
                    for (int k = 0; k < spec_.top_k_experts; ++k) {
                        int bid = 0;
                        float bp = -1.0f;
                        for (int e = 0; e < spec_.num_experts; ++e) {
                            const float p = float(double(sc_f[e]) * inv_sum);
                            if (!used[size_t(e)] && p > bp) { bp = p; bid = e; }
                        }
                        used[size_t(bid)] = 1u;
                        tk_pkt[size_t(k)] = uint32_t(bid);
                        probs[k] = bp;
                        top_sum += bp;
                    }
                    const float renorm = (top_sum > 0.0) ? float(1.0 / top_sum) : 0.0f;
                    for (int k = 0; k < spec_.top_k_experts; ++k) {
                        const float wf = probs[k] * renorm * psc[size_t(tk_pkt[size_t(k)])];
                        std::memcpy(&tk_pkt[size_t(8 + k)], &wf, sizeof(uint32_t));
                    }
                    write_replicated_all_devs(*mesh_, moe_topk_l1_, tk_pkt.data(), false);
                    launch_moe_experts(l, fn2, 2048u, uint32_t(m), moe_out_dev, uint32_t(m));
                }
                fn2.deallocate();

                auto moe_ar = ttnn::all_reduce(moe_out_dev, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear);
                moe_out_dev.deallocate();
                auto moe_n = ttnn::rms_norm(moe_ar, spec_.rms_norm_eps, L.post_ffn2_norm_rm,
                                            std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
                moe_ar.deallocate();

                auto ffn_comb = ttnn::add(shared_n, moe_n, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                shared_n.deallocate();
                moe_n.deallocate();

                auto ffn_post = ttnn::rms_norm(ffn_comb, spec_.rms_norm_eps, L.post_ffn_norm_rm,
                                               std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
                ffn_comb.deallocate();
                auto h_sum = ttnn::add(h1, ffn_post, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                h1.deallocate();
                ffn_post.deallocate();
                if (L.layer_scalar != 1.0f) {
                    h_dev = ttnn::multiply(h_sum, L.layer_scalar);
                    h_sum.deallocate();
                } else {
                    h_dev = std::move(h_sum);
                }
            } else {
                // E4B Dense FFN + PLE
                auto fn = ttnn::rms_norm(h1, spec_.rms_norm_eps, L.pre_ffn_norm_rm,
                                         std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
                auto gu = matmul_prefill(fn, L.w_gate_up_dram, uint32_t(M_pad), uint32_t(H), uint32_t(inter_tp_ * 2));
                fn.deallocate();

                auto act = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, uint32_t(M_pad), uint32_t(inter_tp_)}),
                                           tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                           ttnn::DRAM_MEMORY_CONFIG, tp_ == 2);
                launch_prefill_geglu(gu, act, M_pad);
                gu.deallocate();

                auto dp = matmul_prefill(act, L.w_down_dram, uint32_t(M_pad), uint32_t(inter_tp_), uint32_t(H));
                act.deallocate();
                auto ds = (tp_ == 2)
                    ? ttnn::all_reduce(dp, 1, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, tt::tt_fabric::Topology::Linear)
                    : dp;
                if (tp_ == 2) dp.deallocate();

                auto dn = ttnn::rms_norm(ds, spec_.rms_norm_eps, L.post_ffn_norm_rm,
                                         std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
                ds.deallocate();
                auto h2 = ttnn::add(h1, dn, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                h1.deallocate();
                dn.deallocate();

                if (spec_.ple_dim > 0) {
                    const int P = spec_.ple_dim;
                    auto pg = matmul_prefill(h2, L.w_ple_gate_dram, uint32_t(M_pad), uint32_t(H), uint32_t(P),
                                             ttnn::operations::unary::UnaryWithParam(ttnn::operations::unary::UnaryOpType::GELU_TANH));
                    std::vector<uint16_t> ple_t;
                    pack_rm_to_tile_bf16(ple_prefill_per_layer[size_t(l)].data(), M_pf, P, M_pad, ple_t);
                    auto ple_dev = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, uint32_t(M_pad), uint32_t(P)}),
                                                   tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                                   ttnn::DRAM_MEMORY_CONFIG, false);
                    write_replicated_all_devs(*mesh_, ple_dev, ple_t.data(), false);
                    auto pm = ttnn::multiply(pg, ple_dev);
                    pg.deallocate();
                    ple_dev.deallocate();
                    auto pp = matmul_prefill(pm, L.w_ple_proj_dram, uint32_t(M_pad), uint32_t(P), uint32_t(H));
                    pm.deallocate();
                    auto ppn = ttnn::rms_norm(pp, spec_.rms_norm_eps, L.post_ple_norm_rm,
                                              std::nullopt, std::nullopt, ttnn::DRAM_MEMORY_CONFIG, std::nullopt, ck_hifi4_);
                    pp.deallocate();
                    auto h3 = ttnn::add(h2, ppn, std::nullopt, ttnn::DRAM_MEMORY_CONFIG);
                    h2.deallocate();
                    ppn.deallocate();
                    if (L.layer_scalar != 1.0f) {
                        h_dev = ttnn::multiply(h3, L.layer_scalar);
                        h3.deallocate();
                    } else {
                        h_dev = std::move(h3);
                    }
                } else {
                    h_dev = std::move(h2);
                }
            }
        }

        q_s_sdpa.deallocate();
        k_s_sdpa.deallocate();
        v_s_sdpa.deallocate();
        q_g_sdpa.deallocate();
        k_g_sdpa.deallocate();
        v_g_sdpa.deallocate();
        if (spec_.num_kv_shared_layers > 0) {
            shared_k_s.deallocate();
            shared_v_s.deallocate();
            shared_k_g.deallocate();
            shared_v_g.deallocate();
        }

        // 4. Read ONLY the single last tile-row of h_dev -> pack row (M_pf - 1) -> on-device FinalNorm + 12-slice LM head!
        const int last_r  = M_pf - 1;
        const int last_tm = last_r >> 5;
        const int last_rr = last_r & 31;
        const size_t trow_bytes = static_cast<size_t>(h_tiles_) * 2048u;
        std::vector<uint16_t> last_trow_tiles(static_cast<size_t>(h_tiles_) * 1024u);
        read_shard_region_blocking(*mesh_, h_dev, 0, static_cast<size_t>(last_tm) * trow_bytes, trow_bytes, last_trow_tiles.data());
        h_dev.deallocate();

        const auto& lut = tile_lut();
        std::vector<uint16_t> x_last_t(32u * static_cast<size_t>(H), 0u);
        for (int td = 0; td < h_tiles_; ++td) {
            const uint16_t* st = last_trow_tiles.data() + static_cast<size_t>(td) * 1024u;
            uint16_t* dt = x_last_t.data() + static_cast<size_t>(td) * 1024u;
            for (int cc = 0; cc < 16; ++cc) dt[cc]        = st[lut[size_t(last_rr)][size_t(cc)]];
            for (int cc = 0; cc < 16; ++cc) dt[256 + cc]  = st[lut[size_t(last_rr)][size_t(16 + cc)]];
        }
        write_replicated_all_devs(*mesh_, x_tail_in_l1_, x_last_t.data(), false);

        auto* ctrl = reinterpret_cast<uint32_t*>(host_step_in_.data());
        ctrl[0] = uint32_t(prompt_ids[last_r]);
        ctrl[1] = uint32_t(last_r);
        ctrl[2] = 0u;
        ctrl[3] = (logits_out != nullptr) ? 1u : 0u;
        write_replicated_all_devs(*mesh_, step_in_l1_, host_step_in_.data(), false);

        if (trace_captured_ && tr_lm_head_.has_value()) {
            mesh_->replay_mesh_trace(mesh_->mesh_command_queue(), *tr_lm_head_, false);
        } else {
            run_lm_head_only();
        }
        cur_seq_len_ = M_pf;

        read_top64_and_logits(logits_out, top1_out, top64_out);
        return elapsed_ms(t0);
    }

    double decode_step(int32_t token_id, float* logits_out, int32_t* top1_out,
                       Top64StepResult* top64_out = nullptr, bool update_kv = true)
    {
        using namespace detail;
        if (!initialized_) throw std::runtime_error("MgP150Engine: not initialized");
        const auto t0 = std::chrono::steady_clock::now();

        const int32_t tid = std::max(0, std::min(spec_.vocab_size - 1, token_id));
        const uint32_t pos = uint32_t(cur_seq_len_);
        if (int(pos) >= max_ctx_) {
            throw std::runtime_error("MgP150Engine::decode_step: cur_seq_len >= max_ctx");
        }

        auto* ctrl = reinterpret_cast<uint32_t*>(host_step_in_.data());
        ctrl[0] = uint32_t(tid);
        ctrl[1] = pos;
        ctrl[2] = update_kv ? 1u : 0u;
        ctrl[3] = (logits_out != nullptr) ? 1u : 0u;

        write_replicated_all_devs(*mesh_, step_in_l1_, host_step_in_.data(), false);
        if (spec_.ple_dim > 0) {
            const uint16_t* ple_row = ple_host_ + size_t(tid) * size_t(spec_.num_layers * spec_.ple_dim);
            write_replicated_all_devs(*mesh_, tok_ple_l1_, ple_row, false);
        }

        if (trace_captured_ && tr_decode_full_.has_value()) {
            mesh_->replay_mesh_trace(mesh_->mesh_command_queue(), *tr_decode_full_, false);
        } else {
            run_full_decode_graph();
        }

        if (update_kv) cur_seq_len_ = int(pos + 1u);

        read_top64_and_logits(logits_out, top1_out, top64_out);
        return elapsed_ms(t0);
    }

private:
    static std::string resolve_kernel_dir() {
        namespace fs = std::filesystem;
        if (fs::is_regular_file("p150/kernels/mg_p150_embed_lookup.cpp")) {
            return "p150/kernels";
        }
        std::error_code ec;
        const auto exe = fs::read_symlink("/proc/self/exe", ec);
        if (!ec) {
            const auto c1 = exe.parent_path() / "kernels";
            if (fs::is_regular_file(c1 / "mg_p150_embed_lookup.cpp")) return c1.string();
            const auto c2 = exe.parent_path().parent_path() / "p150" / "kernels";
            if (fs::is_regular_file(c2 / "mg_p150_embed_lookup.cpp")) return c2.string();
        }
        throw std::runtime_error("MgP150Engine: cannot locate p150/kernels directory");
    }

    void configure_geometry() {
        const int H = spec_.hidden_size;
        const int I = spec_.inter_size;

        h_tiles_   = H / 32;                    // 88 (26B) or 80 (E4B)
        norm_tpc_  = h_tiles_ / 8;              // 11 (26B) or 10 (E4B)
        norm_nsub_ = 1;                         // <= 16 tiles/core on both!

        inter_tp_       = I / tp_;              // 1056 (26B TP2), 5120 (E4B TP2), 10240 (E4B TP1)
        ffn_cores_      = spec_.enable_moe_block ? 33u : 40u;
        fn_cores_       = (H == 2816) ? 44u : 40u;
        ffn_tpc_        = (inter_tp_ / 32) / int(ffn_cores_); // 1 (26B), 4 (E4B TP2), 8 (E4B TP1)
        moe_inter_tp_   = spec_.enable_moe_block ? (spec_.moe_inter_size / tp_) : 0; // 352 (26B TP2)

        q_tp_           = spec_.num_q_heads / tp_;         // 8 (26B TP2), 4 (E4B TP2), 8 (E4B TP1)
        kv_s_tp_        = spec_.num_kv_heads / tp_;        // 4 (26B TP2), 1 (E4B TP2), 2 (E4B TP1)
        kv_g_tp_        = spec_.num_global_kv_heads / tp_; // 1 (26B TP2 / E4B TP2), 2 (E4B TP1)
        norms_per_layer_= spec_.enable_moe_block ? 7 : 5;
        flash_split_k_  = 4u;

        tp_vocab_       = (spec_.vocab_size + tp_ - 1) / tp_; // 131072 (TP2) or 262144 (TP1)
        lm_scan_cores_  = (tp_ == 2) ? 43u : 86u;
        lm_slice_cols_  = int(lm_scan_cores_) * 256; // 11008 (TP2) or 22016 (TP1)
    }

    void read_top64_and_logits(float* logits_out, int32_t* top1_out, Top64StepResult* top64_out) {
        using namespace detail;
        alignas(64) uint32_t pkt0[128]{}, pkt1[128]{};
        read_tp_shards_blocking(*mesh_, top64_out_l1_, tp_, pkt0, pkt1);

        Top64StepResult res;
        res.count = tp_ * 64;
        std::memcpy(res.vals.data(), pkt0, 64u * sizeof(float));
        std::memcpy(res.ids.data(),  pkt0 + 64, 64u * sizeof(int32_t));
        if (tp_ == 2) {
            std::memcpy(res.vals.data() + 64u, pkt1, 64u * sizeof(float));
            std::memcpy(res.ids.data() + 64u,  pkt1 + 64, 64u * sizeof(int32_t));
            if (res.vals[0] > res.vals[64] || (res.vals[0] == res.vals[64] && res.ids[0] <= res.ids[64])) {
                res.top1_token = res.ids[0];
            } else {
                res.top1_token = res.ids[64];
            }
        } else {
            res.top1_token = res.ids[0];
        }
        if (top64_out) *top64_out = res;
        if (top1_out) *top1_out = res.top1_token;

        if (logits_out != nullptr) {
            const int V = spec_.vocab_size;
            std::vector<uint16_t> r0(static_cast<size_t>(tp_vocab_), uint16_t{0});
            std::vector<uint16_t> r1(tp_ == 2 ? static_cast<size_t>(tp_vocab_) : size_t{1}, uint16_t{0});
            read_tp_shards_blocking(*mesh_, logits_row0_dram_, tp_, r0.data(), r1.data());
            const int n0 = std::min(tp_vocab_, V);
            #pragma omp parallel for schedule(static)
            for (int v = 0; v < n0; ++v) {
                logits_out[v] = bf16_to_f32(r0[size_t(v)]);
            }
            if (tp_ == 2 && V > tp_vocab_) {
                const int n1 = V - tp_vocab_;
                #pragma omp parallel for schedule(static)
                for (int v = 0; v < n1; ++v) {
                    logits_out[tp_vocab_ + v] = bf16_to_f32(r1[size_t(v)]);
                }
            }
            if (top1_out) {
                int32_t best_id = 0;
                float best_val = logits_out[0];
                for (int i = 1; i < V; ++i) {
                    if (logits_out[i] > best_val) { best_val = logits_out[i]; best_id = i; }
                }
                *top1_out = best_id;
            }
        }
    }

    void init_rope_and_kv_caches() {
        using namespace detail;
        const bool pin_rope_l1 = (max_ctx_ <= 2048);
        const auto rope_mc = pin_rope_l1 ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;

        auto upload_rope = [&](bool is_global, int D, int rot_ang, ttnn::Tensor& dst) {
            const int half = D / 2;
            std::vector<float> tbl(size_t(max_ctx_) * size_t(D), 0.0f);
            const double theta = is_global ? double(spec_.rope_theta_global) : double(spec_.rope_theta_sliding);
            const double scale = (is_global && spec_.rope_linear_factor > 1.0f) ? double(spec_.rope_linear_factor) : 1.0;
            #pragma omp parallel for schedule(static)
            for (int pos = 0; pos < max_ctx_; ++pos) {
                const double p = double(pos) / scale;
                float* row = tbl.data() + size_t(pos) * size_t(D);
                for (int i = 0; i < rot_ang; ++i) {
                    const double freq = 1.0 / std::pow(theta, double(2 * i) / double(D));
                    const double ang = p * freq;
                    row[i]        = static_cast<float>(std::cos(ang));
                    row[i + half] = static_cast<float>(std::sin(ang));
                }
                // Proportional RoPE identity tail [rot_ang .. half-1]
                for (int i = rot_ang; i < half; ++i) {
                    row[i]        = 1.0f;
                    row[i + half] = 0.0f;
                }
            }
            dst = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, uint32_t(max_ctx_), uint32_t(D)}),
                                  tt::tt_metal::DataType::FLOAT32, tt::tt_metal::Layout::ROW_MAJOR,
                                  rope_mc, false);
            write_replicated_all_devs(*mesh_, dst, tbl.data(), true);
            if (pin_rope_l1) l1_bytes_per_card_ += dst.buffer()->size();
            else gddr6_bytes_per_card_ += dst.buffer()->size();
        };
        upload_rope(true,  spec_.global_head_dim, spec_.rope_angles(5), rope_global_dram_);
        upload_rope(false, spec_.head_dim,        spec_.rope_angles(0), rope_sliding_dram_);

        // Explicit MedGemma2_26bP150SramMap L1 budget: pin 25/25 sliding rings at W=1024 (100.00 MiB/card)
        // or 20/20 E4B unshared sliding rings at W=512 (10.00 MiB/card), keeping per-core L1 <= kL1SafeLimitPerCore!
        const uint32_t n_banks = std::max(1u, cores_per_card_);
        const uint64_t rope_l1_per_core = pin_rope_l1
            ? ((uint64_t(max_ctx_) + n_banks - 1ULL) / n_banks) * uint64_t(spec_.head_dim + spec_.global_head_dim) * sizeof(float)
            : 0ULL;
        const uint64_t max_kv_cb_safe = (540000ULL > rope_l1_per_core) ? (540000ULL - rope_l1_per_core) : 0ULL;
        const uint64_t kv_l1_per_core_budget = std::min<uint64_t>(
            max_kv_cb_safe,
            (cores_per_card_ < 120u)
            ? ((960000ULL > rope_l1_per_core) ? (960000ULL - rope_l1_per_core) : 0ULL)
            : (MedGemma2_26bP150SramMap::kPinnedSlidingBytes / n_banks));
        uint64_t l1_kv_per_core_used = 0ULL;

        layers_.resize(size_t(spec_.num_layers));
        for (int l = 0; l < spec_.num_layers; ++l) {
            auto& L = layers_[size_t(l)];
            L.is_global    = ModelSpec::is_global_layer(l);
            L.is_kv_shared = spec_.is_kv_shared_layer(l);
            L.k_eq_v       = spec_.layer_has_k_eq_v(l);
            L.head_dim     = spec_.layer_head_dim(l);
            L.kv_tp        = L.is_global ? kv_g_tp_ : kv_s_tp_;

            if (L.is_kv_shared) {
                const int src = spec_.kv_source_layer(l);
                L.k_cache = layers_[size_t(src)].k_cache;
                L.v_cache = layers_[size_t(src)].v_cache;
                continue;
            }

            const uint32_t kv_slots = L.is_global ? uint32_t(max_ctx_) : sliding_kv_slots_;
            const uint64_t kv_tiles_per_tensor = uint64_t(L.kv_tp) * (uint64_t(kv_slots) / 32ULL) * uint64_t(L.head_dim / 32);
            const uint64_t kv_tiles_per_bank   = (kv_tiles_per_tensor + n_banks - 1ULL) / n_banks;
            const uint64_t ring_pair_per_core  = 2ULL * kv_tiles_per_bank * 2048ULL;
            const bool pin_in_l1 = (!L.is_global) &&
                                   (l1_kv_per_core_used + ring_pair_per_core <= kv_l1_per_core_budget);
            const auto kv_mc = pin_in_l1 ? ttnn::L1_MEMORY_CONFIG : ttnn::DRAM_MEMORY_CONFIG;
            L.k_cache = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, uint32_t(L.kv_tp), kv_slots, uint32_t(L.head_dim)}),
                                        tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                        kv_mc, tp_ == 2);
            L.v_cache = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, uint32_t(L.kv_tp), kv_slots, uint32_t(L.head_dim)}),
                                        tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                        kv_mc, tp_ == 2);
            std::vector<uint16_t> z(size_t(L.kv_tp) * size_t(kv_slots) * size_t(L.head_dim), 0u);
            write_replicated_all_devs(*mesh_, L.k_cache, z.data(), false);
            write_replicated_all_devs(*mesh_, L.v_cache, z.data(), false);
            const uint64_t kv_bytes = L.k_cache.buffer()->size() + L.v_cache.buffer()->size();
            if (pin_in_l1) {
                l1_bytes_per_card_ += kv_bytes;
                l1_kv_per_core_used += ring_pair_per_core;
                ++pinned_sliding_layers_;
            } else {
                gddr6_bytes_per_card_ += kv_bytes;
            }
        }
        mesh_->mesh_command_queue().finish();
    }

    ttnn::Tensor upload_norm_rm_direct(const uint16_t* src) {
        using namespace detail;
        const int H = spec_.hidden_size;
        std::vector<uint16_t> tiled;
        pack_rm_to_tile_bf16(src, 1, H, 32, tiled);
        auto dev = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 1u, uint32_t(H)}),
                                   tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                   ttnn::DRAM_MEMORY_CONFIG, false);
        write_replicated_all_devs(*mesh_, dev, tiled.data(), true);
        gddr6_bytes_per_card_ += dev.buffer()->size();
        return dev;
    }

    ttnn::Tensor upload_norm_rm(const std::string& name) {
        return upload_norm_rm_direct(shards_.at(name).as_bf16());
    }

    void pack_norm_into_l1_table_ptr(const uint16_t* src, std::vector<uint16_t>& tbl, uint32_t nid) {
        for (int c = 0; c < 8; ++c) {
            for (int r = 0; r < norm_tpc_; ++r) {
                const int s  = r >> 4;
                const int rr = r & 15;
                uint16_t* page = tbl.data() + ((size_t(nid) * 8u + size_t(c)) * size_t(norm_nsub_) + size_t(s)) * 512u;
                const uint16_t* row = src + size_t(c * norm_tpc_ + r) * 32u;
                for (int j = 0; j < 16; ++j) {
                    page[size_t(rr) * 16u + size_t(j)]        = row[j];
                    page[256u + size_t(rr) * 16u + size_t(j)] = row[16 + j];
                }
            }
        }
    }

    void pack_norm_into_l1_table(const std::string& name, std::vector<uint16_t>& tbl, uint32_t nid) {
        pack_norm_into_l1_table_ptr(shards_.at(name).as_bf16(), tbl, nid);
    }

    ttnn::Tensor upload_tp_dram_ws_bf16(const uint16_t* w_nk, int N_full, int K_full, bool col_split) {
        using namespace detail;
        const int N_sub = (tp_ == 2 && col_split)  ? (N_full / 2) : N_full;
        const int K_sub = (tp_ == 2 && !col_split) ? (K_full / 2) : K_full;
        const uint32_t n_banks = uint32_t(mesh_->dram_grid_size().x * mesh_->dram_grid_size().y);
        const int N_pad = int((((uint32_t(N_sub) + 31u) / 32u + n_banks - 1u) / n_banks) * n_banks * 32u);
        std::vector<uint16_t> t0, t1;
        pack_weight_t_tile_bf16_padded(w_nk, K_full, 0, N_sub, N_pad, 0, K_sub, t0);
        if (tp_ == 2) {
            pack_weight_t_tile_bf16_padded(w_nk, K_full, col_split ? N_sub : 0, N_sub, N_pad,
                                           col_split ? 0 : K_sub, K_sub, t1);
        }
        const auto mc = make_dram_width_sharded(*mesh_, uint32_t(K_sub), uint32_t(N_sub));
        auto dev = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, uint32_t(K_sub), uint32_t(N_sub)}),
                                   tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc, tp_ == 2);
        write_tp_shards(*mesh_, dev, tp_, t0.data(), t1.data(), true);
        gddr6_bytes_per_card_ += dev.buffer()->size();
        return dev;
    }

    ttnn::Tensor upload_replicated_dram_ws_bf16(const uint16_t* w_nk, int N_full, int K_full) {
        using namespace detail;
        const uint32_t n_banks = uint32_t(mesh_->dram_grid_size().x * mesh_->dram_grid_size().y);
        const int N_pad = int((((uint32_t(N_full) + 31u) / 32u + n_banks - 1u) / n_banks) * n_banks * 32u);
        std::vector<uint16_t> t0;
        pack_weight_t_tile_bf16_padded(w_nk, K_full, 0, N_full, N_pad, 0, K_full, t0);
        const auto mc = make_dram_width_sharded(*mesh_, uint32_t(K_full), uint32_t(N_full));
        auto dev = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, uint32_t(K_full), uint32_t(N_full)}),
                                   tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc, false);
        write_replicated_all_devs(*mesh_, dev, t0.data(), true);
        gddr6_bytes_per_card_ += dev.buffer()->size();
        return dev;
    }

    void upload_weights() {
        using namespace detail;
        const int H  = spec_.hidden_size;
        const int I  = spec_.inter_size;
        const int Q  = spec_.num_q_heads;
        const int maxD = spec_.global_head_dim; // 512

        const uint32_t kTotalNorms = uint32_t(spec_.num_layers * norms_per_layer_) + 1u + (spec_.enable_moe_block ? 1u : 0u);
        std::vector<uint16_t> norms_l1_host(size_t(kTotalNorms) * 8u * size_t(norm_nsub_) * 512u, 0u);

        final_norm_rm_ = upload_norm_rm("model.language_model.norm.weight");
        pack_norm_into_l1_table("model.language_model.norm.weight", norms_l1_host, uint32_t(spec_.num_layers * norms_per_layer_));

        if (spec_.enable_moe_block) {
            std::vector<uint16_t> ones_h(size_t(H), 0x3F80u);
            unit_norm_rm_ = upload_norm_rm_direct(ones_h.data());
            pack_norm_into_l1_table_ptr(ones_h.data(), norms_l1_host, uint32_t(spec_.num_layers * norms_per_layer_ + 1));
        }

        if (spec_.ple_dim > 0) {
            w_ple_model_proj_dram_ = upload_tp_dram_ws_bf16(
                shards_.at("model.language_model.per_layer_model_projection.weight").as_bf16(),
                spec_.num_layers * spec_.ple_dim, H, true);
            ple_proj_norm_l1_ = alloc_tensor_mc(
                *mesh_, tt::tt_metal::Shape({1, 1, 1u, uint32_t(spec_.ple_dim)}),
                tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::ROW_MAJOR,
                ttnn::L1_MEMORY_CONFIG, false);
            write_replicated_all_devs(*mesh_, ple_proj_norm_l1_,
                                      shards_.at("model.language_model.per_layer_projection_norm.weight").as_bf16(), true);
            l1_bytes_per_card_ += ple_proj_norm_l1_.buffer()->size();
        }

        // Tied lm_head [V, H] -> 12 TP2/TP1 vertical slices of [H, lm_slice_cols_]/card DRAM WIDTH_SHARDED
        for (int s = 0; s < kLmSlices; ++s) {
            const int n_off   = s * lm_slice_cols_;
            const int n_valid = std::max(0, std::min(lm_slice_cols_, tp_vocab_ - n_off));
            std::vector<uint16_t> t0_s, t1_s;
            pack_weight_t_tile_bf16_padded(embed_host_, H, n_off, n_valid, lm_slice_cols_, 0, H, t0_s);
            if (tp_ == 2) {
                const int n_valid1 = std::max(0, std::min(lm_slice_cols_, spec_.vocab_size - (tp_vocab_ + n_off)));
                pack_weight_t_tile_bf16_padded(embed_host_, H, tp_vocab_ + n_off, n_valid1, lm_slice_cols_, 0, H, t1_s);
            }
            const auto mc = make_dram_width_sharded(*mesh_, uint32_t(H), uint32_t(lm_slice_cols_));
            w_lm_slice_dram_[size_t(s)] = alloc_tensor_mc(
                *mesh_, tt::tt_metal::Shape({1, 1, uint32_t(H), uint32_t(lm_slice_cols_)}),
                tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc, tp_ == 2);
            write_tp_shards(*mesh_, w_lm_slice_dram_[size_t(s)], tp_, t0_s.data(), t1_s.data(), true);
            gddr6_bytes_per_card_ += w_lm_slice_dram_[size_t(s)].buffer()->size();
        }

        std::vector<float> qn_all(size_t(spec_.num_layers) * size_t(maxD), 0.0f);
        std::vector<float> kn_all(size_t(spec_.num_layers) * size_t(maxD), 0.0f);
        std::vector<float> psc_all;
        if (spec_.enable_moe_block) {
            psc_all.resize(size_t(spec_.num_layers) * size_t(spec_.num_experts), 0.0f);
            host_per_expert_scale_.resize(size_t(spec_.num_layers));
        }

        for (int l = 0; l < spec_.num_layers; ++l) {
            const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            auto& L = layers_[size_t(l)];
            const int D = L.head_dim;

            if (shards_.has(p + "layer_scalar")) {
                const auto& sc = shards_.at(p + "layer_scalar");
                L.layer_scalar = (sc.dtype == "BF16") ? bf16_to_f32(sc.as_bf16()[0]) : sc.as_f32()[0];
            } else {
                L.layer_scalar = 1.0f;
            }
            std::memcpy(&L.layer_scalar_bits, &L.layer_scalar, sizeof(uint32_t));

            L.in_norm_rm        = upload_norm_rm(p + "input_layernorm.weight");
            L.post_attn_norm_rm = upload_norm_rm(p + "post_attention_layernorm.weight");
            L.pre_ffn_norm_rm   = upload_norm_rm(p + "pre_feedforward_layernorm.weight");
            L.post_ffn_norm_rm  = upload_norm_rm(p + "post_feedforward_layernorm.weight");

            pack_norm_into_l1_table(p + "input_layernorm.weight",           norms_l1_host, uint32_t(l * norms_per_layer_ + 0));
            pack_norm_into_l1_table(p + "post_attention_layernorm.weight",  norms_l1_host, uint32_t(l * norms_per_layer_ + 1));
            pack_norm_into_l1_table(p + "pre_feedforward_layernorm.weight", norms_l1_host, uint32_t(l * norms_per_layer_ + 2));

            if (spec_.enable_moe_block) {
                L.post_ffn1_norm_rm = upload_norm_rm(p + "post_feedforward_layernorm_1.weight");
                L.pre_ffn2_norm_rm  = upload_norm_rm(p + "pre_feedforward_layernorm_2.weight");
                L.post_ffn2_norm_rm = upload_norm_rm(p + "post_feedforward_layernorm_2.weight");
                pack_norm_into_l1_table(p + "post_feedforward_layernorm_1.weight", norms_l1_host, uint32_t(l * norms_per_layer_ + 3));
                pack_norm_into_l1_table(p + "pre_feedforward_layernorm_2.weight",  norms_l1_host, uint32_t(l * norms_per_layer_ + 4));
                pack_norm_into_l1_table(p + "post_feedforward_layernorm_2.weight", norms_l1_host, uint32_t(l * norms_per_layer_ + 5));
                pack_norm_into_l1_table(p + "post_feedforward_layernorm.weight",   norms_l1_host, uint32_t(l * norms_per_layer_ + 6));
            } else {
                pack_norm_into_l1_table(p + "post_feedforward_layernorm.weight", norms_l1_host, uint32_t(l * norms_per_layer_ + 3));
                if (spec_.ple_dim > 0) {
                    L.post_ple_norm_rm = upload_norm_rm(p + "post_per_layer_input_norm.weight");
                    pack_norm_into_l1_table(p + "post_per_layer_input_norm.weight", norms_l1_host, uint32_t(l * norms_per_layer_ + 4));
                    L.w_ple_gate_dram = upload_replicated_dram_ws_bf16(
                        shards_.at(p + "per_layer_input_gate.weight").as_bf16(), spec_.ple_dim, H);
                    L.w_ple_proj_dram = upload_replicated_dram_ws_bf16(
                        shards_.at(p + "per_layer_projection.weight").as_bf16(), H, spec_.ple_dim);
                }
            }

            const uint16_t* qn = shards_.at(p + "self_attn.q_norm.weight").as_bf16();
            for (int i = 0; i < D; ++i) {
                qn_all[size_t(l) * size_t(maxD) + size_t(i)] = bf16_to_f32(qn[i]) * spec_.attn_scale;
            }
            const uint16_t* wq = shards_.at(p + "self_attn.q_proj.weight").as_bf16();
            if (!L.is_kv_shared) {
                const uint16_t* kn = shards_.at(p + "self_attn.k_norm.weight").as_bf16();
                for (int i = 0; i < D; ++i) {
                    kn_all[size_t(l) * size_t(maxD) + size_t(i)] = bf16_to_f32(kn[i]);
                }
                const uint16_t* wk = shards_.at(p + "self_attn.k_proj.weight").as_bf16();
                const uint16_t* wv = L.k_eq_v ? nullptr : shards_.at(p + "self_attn.v_proj.weight").as_bf16();
                const int q_cols_tp  = q_tp_ * D;
                const int kv_cols_tp = L.kv_tp * D;
                const int qkv_tp     = q_cols_tp + (L.k_eq_v ? 1 : 2) * kv_cols_tp;

                std::vector<uint16_t> qkv0(size_t(qkv_tp) * size_t(H)), qkv1;
                std::memcpy(qkv0.data(),                                 wq, size_t(q_cols_tp)  * size_t(H) * 2u);
                std::memcpy(qkv0.data() + size_t(q_cols_tp) * size_t(H), wk, size_t(kv_cols_tp) * size_t(H) * 2u);
                if (!L.k_eq_v) {
                    std::memcpy(qkv0.data() + size_t(q_cols_tp + kv_cols_tp) * size_t(H), wv, size_t(kv_cols_tp) * size_t(H) * 2u);
                }
                if (tp_ == 2) {
                    qkv1.resize(size_t(qkv_tp) * size_t(H));
                    std::memcpy(qkv1.data(),                                 wq + size_t(q_cols_tp)  * size_t(H), size_t(q_cols_tp)  * size_t(H) * 2u);
                    std::memcpy(qkv1.data() + size_t(q_cols_tp) * size_t(H), wk + size_t(kv_cols_tp) * size_t(H), size_t(kv_cols_tp) * size_t(H) * 2u);
                    if (!L.k_eq_v) {
                        std::memcpy(qkv1.data() + size_t(q_cols_tp + kv_cols_tp) * size_t(H), wv + size_t(kv_cols_tp) * size_t(H), size_t(kv_cols_tp) * size_t(H) * 2u);
                    }
                }

                const uint32_t n_banks_q = uint32_t(mesh_->dram_grid_size().x * mesh_->dram_grid_size().y);
                const int qkv_pad_cols = int((((uint32_t(qkv_tp) + 31u) / 32u + n_banks_q - 1u) / n_banks_q) * n_banks_q * 32u);
                std::vector<uint16_t> t0_q, t1_q;
                pack_weight_t_tile_bf16_padded(qkv0.data(), H, 0, qkv_tp, qkv_pad_cols, 0, H, t0_q);
                if (tp_ == 2) pack_weight_t_tile_bf16_padded(qkv1.data(), H, 0, qkv_tp, qkv_pad_cols, 0, H, t1_q);
                const auto mc = make_dram_width_sharded(*mesh_, uint32_t(H), uint32_t(qkv_tp));
                L.w_qkv_dram = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, uint32_t(H), uint32_t(qkv_tp)}),
                                               tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc, tp_ == 2);
                write_tp_shards(*mesh_, L.w_qkv_dram, tp_, t0_q.data(), t1_q.data(), true);
                gddr6_bytes_per_card_ += L.w_qkv_dram.buffer()->size();
            } else {
                L.w_qkv_dram = upload_tp_dram_ws_bf16(wq, Q * D, H, true);
            }

            L.w_o_dram = upload_tp_dram_ws_bf16(shards_.at(p + "self_attn.o_proj.weight").as_bf16(), H, Q * D, false);

            // Interleaved Shared MLP w_gate_up [H, 2 * I_tp] -> ffn_cores_ groups of [ffn_tpc_*32 gate, ffn_tpc_*32 up]
            {
                const uint16_t* wg = shards_.at(p + "mlp.gate_proj.weight").as_bf16();
                const uint16_t* wu = shards_.at(p + "mlp.up_proj.weight").as_bf16();
                const int gu_cols = inter_tp_ * 2;
                const int grp_cols = ffn_tpc_ * 32;
                std::vector<uint16_t> gu0(size_t(gu_cols) * size_t(H)), gu1;
                if (tp_ == 2) gu1.resize(size_t(gu_cols) * size_t(H));
                for (uint32_t g = 0u; g < ffn_cores_; ++g) {
                    const size_t dst_g = size_t(g) * 2u * size_t(grp_cols) * size_t(H);
                    const size_t dst_u = dst_g + size_t(grp_cols) * size_t(H);
                    const size_t src0  = size_t(g) * size_t(grp_cols) * size_t(H);
                    std::memcpy(gu0.data() + dst_g, wg + src0, size_t(grp_cols) * size_t(H) * 2u);
                    std::memcpy(gu0.data() + dst_u, wu + src0, size_t(grp_cols) * size_t(H) * 2u);
                    if (tp_ == 2) {
                        const size_t src1 = size_t(inter_tp_) * size_t(H) + src0;
                        std::memcpy(gu1.data() + dst_g, wg + src1, size_t(grp_cols) * size_t(H) * 2u);
                        std::memcpy(gu1.data() + dst_u, wu + src1, size_t(grp_cols) * size_t(H) * 2u);
                    }
                }
                const uint32_t n_banks = uint32_t(mesh_->dram_grid_size().x * mesh_->dram_grid_size().y);
                const int gu_pad_cols = int((((uint32_t(gu_cols) + 31u) / 32u + n_banks - 1u) / n_banks) * n_banks * 32u);
                std::vector<uint16_t> t0_gu, t1_gu;
                pack_weight_t_tile_bf16_padded(gu0.data(), H, 0, gu_cols, gu_pad_cols, 0, H, t0_gu);
                if (tp_ == 2) pack_weight_t_tile_bf16_padded(gu1.data(), H, 0, gu_cols, gu_pad_cols, 0, H, t1_gu);
                const auto mc = make_dram_width_sharded(*mesh_, uint32_t(H), uint32_t(gu_cols));
                L.w_gate_up_dram = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, uint32_t(H), uint32_t(gu_cols)}),
                                                   tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc, tp_ == 2);
                write_tp_shards(*mesh_, L.w_gate_up_dram, tp_, t0_gu.data(), t1_gu.data(), true);
                gddr6_bytes_per_card_ += L.w_gate_up_dram.buffer()->size();
            }
            L.w_down_dram = upload_tp_dram_ws_bf16(shards_.at(p + "mlp.down_proj.weight").as_bf16(), H, I, false);

            if (spec_.enable_moe_block) {
                const int E = spec_.num_experts;
                const int MI = spec_.moe_inter_size;
                const int MI_tp = moe_inter_tp_;

                // Router: pre-fold router_scale[j] / sqrt(H) directly into router.proj.weight
                const uint16_t* rp = shards_.at(p + "router.proj.weight").as_bf16();
                const uint16_t* rs = shards_.at(p + "router.scale").as_bf16();
                const float inv_sq_h = 1.0f / std::sqrt(float(H));
                std::vector<uint16_t> r_folded(size_t(E) * size_t(H));
                for (int e = 0; e < E; ++e) {
                    const uint16_t* srow = rp + size_t(e) * size_t(H);
                    uint16_t* drow = r_folded.data() + size_t(e) * size_t(H);
                    for (int j = 0; j < H; ++j) {
                        drow[j] = f32_to_bf16_rne(bf16_to_f32(srow[j]) * bf16_to_f32(rs[j]) * inv_sq_h);
                    }
                }
                L.w_router_dram = upload_replicated_dram_ws_bf16(r_folded.data(), E, H);

                const uint16_t* psc = shards_.at(p + "router.per_expert_scale").as_bf16();
                host_per_expert_scale_[size_t(l)].resize(size_t(E));
                for (int e = 0; e < E; ++e) {
                    const float fv = bf16_to_f32(psc[e]);
                    psc_all[size_t(l) * size_t(E) + size_t(e)] = fv;
                    host_per_expert_scale_[size_t(l)][size_t(e)] = fv;
                }

                // Packed Experts: [E * H, 2 * MI_tp] gate_up and [E * MI_tp, H] down
                const uint16_t* e_gu = shards_.at(p + "experts.gate_up_proj").as_bf16(); // [E, 2*MI, H]
                const size_t gu_tiles_per_exp = size_t(H / 32) * size_t((2 * MI_tp) / 32) * 1024u;
                std::vector<uint16_t> t0_egu(size_t(E) * gu_tiles_per_exp), t1_egu(size_t(E) * gu_tiles_per_exp);
                #pragma omp parallel for schedule(static)
                for (int e = 0; e < E; ++e) {
                    const uint16_t* base_e = e_gu + size_t(e) * size_t(2 * MI) * size_t(H);
                    std::vector<uint16_t> s0(size_t(2 * MI_tp) * size_t(H)), s1(size_t(2 * MI_tp) * size_t(H));
                    std::memcpy(s0.data(),                               base_e,                           size_t(MI_tp) * size_t(H) * 2u);
                    std::memcpy(s0.data() + size_t(MI_tp) * size_t(H),   base_e + size_t(MI) * size_t(H),  size_t(MI_tp) * size_t(H) * 2u);
                    std::memcpy(s1.data(),                               base_e + size_t(MI_tp) * size_t(H),           size_t(MI_tp) * size_t(H) * 2u);
                    std::memcpy(s1.data() + size_t(MI_tp) * size_t(H),   base_e + size_t(MI + MI_tp) * size_t(H),      size_t(MI_tp) * size_t(H) * 2u);
                    std::vector<uint16_t> p0, p1;
                    pack_weight_t_tile_bf16_padded(s0.data(), H, 0, 2 * MI_tp, 2 * MI_tp, 0, H, p0);
                    pack_weight_t_tile_bf16_padded(s1.data(), H, 0, 2 * MI_tp, 2 * MI_tp, 0, H, p1);
                    std::memcpy(t0_egu.data() + size_t(e) * gu_tiles_per_exp, p0.data(), gu_tiles_per_exp * 2u);
                    std::memcpy(t1_egu.data() + size_t(e) * gu_tiles_per_exp, p1.data(), gu_tiles_per_exp * 2u);
                }
                L.w_moe_gate_up_dram = alloc_tensor_mc(
                    *mesh_, tt::tt_metal::Shape({1, 1, uint32_t(E * H), uint32_t(2 * MI_tp)}),
                    tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, true);
                write_tp_shards(*mesh_, L.w_moe_gate_up_dram, tp_, t0_egu.data(), t1_egu.data(), true);
                gddr6_bytes_per_card_ += L.w_moe_gate_up_dram.buffer()->size();

                const uint16_t* e_dn = shards_.at(p + "experts.down_proj").as_bf16(); // [E, H, MI]
                const size_t dn_tiles_per_exp = size_t(MI_tp / 32) * size_t(H / 32) * 1024u;
                std::vector<uint16_t> t0_edn(size_t(E) * dn_tiles_per_exp), t1_edn(size_t(E) * dn_tiles_per_exp);
                #pragma omp parallel for schedule(static)
                for (int e = 0; e < E; ++e) {
                    const uint16_t* base_e = e_dn + size_t(e) * size_t(H) * size_t(MI);
                    std::vector<uint16_t> p0, p1;
                    pack_weight_t_tile_bf16_padded(base_e, MI, 0, H, H, 0,     MI_tp, p0);
                    pack_weight_t_tile_bf16_padded(base_e, MI, 0, H, H, MI_tp, MI_tp, p1);
                    std::memcpy(t0_edn.data() + size_t(e) * dn_tiles_per_exp, p0.data(), dn_tiles_per_exp * 2u);
                    std::memcpy(t1_edn.data() + size_t(e) * dn_tiles_per_exp, p1.data(), dn_tiles_per_exp * 2u);
                }
                L.w_moe_down_dram = alloc_tensor_mc(
                    *mesh_, tt::tt_metal::Shape({1, 1, uint32_t(E * MI_tp), uint32_t(H)}),
                    tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, ttnn::DRAM_MEMORY_CONFIG, true);
                write_tp_shards(*mesh_, L.w_moe_down_dram, tp_, t0_edn.data(), t1_edn.data(), true);
                gddr6_bytes_per_card_ += L.w_moe_down_dram.buffer()->size();
            }
        }

        all_norms_l1_ = alloc_tensor_mc(
            *mesh_, tt::tt_metal::Shape({1, 1, kTotalNorms * 8u * uint32_t(norm_nsub_), 512u}),
            tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::ROW_MAJOR,
            ttnn::L1_MEMORY_CONFIG, false);
        write_replicated_all_devs(*mesh_, all_norms_l1_, norms_l1_host.data(), true);
        l1_bytes_per_card_ += all_norms_l1_.buffer()->size();

        q_norms_dev_ = alloc_tensor_mc(
            *mesh_, tt::tt_metal::Shape({1, 1, uint32_t(spec_.num_layers), uint32_t(maxD)}),
            tt::tt_metal::DataType::FLOAT32, tt::tt_metal::Layout::ROW_MAJOR,
            ttnn::L1_MEMORY_CONFIG, false);
        k_norms_dev_ = alloc_tensor_mc(
            *mesh_, tt::tt_metal::Shape({1, 1, uint32_t(spec_.num_layers), uint32_t(maxD)}),
            tt::tt_metal::DataType::FLOAT32, tt::tt_metal::Layout::ROW_MAJOR,
            ttnn::L1_MEMORY_CONFIG, false);
        write_replicated_all_devs(*mesh_, q_norms_dev_, qn_all.data(), true);
        write_replicated_all_devs(*mesh_, k_norms_dev_, kn_all.data(), true);
        l1_bytes_per_card_ += q_norms_dev_.buffer()->size() + k_norms_dev_.buffer()->size();

        if (spec_.enable_moe_block) {
            per_expert_scale_l1_ = alloc_tensor_mc(
                *mesh_, tt::tt_metal::Shape({1, 1, uint32_t(spec_.num_layers), uint32_t(spec_.num_experts)}),
                tt::tt_metal::DataType::FLOAT32, tt::tt_metal::Layout::ROW_MAJOR,
                ttnn::L1_MEMORY_CONFIG, false);
            write_replicated_all_devs(*mesh_, per_expert_scale_l1_, psc_all.data(), true);
            l1_bytes_per_card_ += per_expert_scale_l1_.buffer()->size();
        }
    }

    ttnn::Tensor matmul_dram_sharded_m1(
        const ttnn::Tensor& in0, const ttnn::Tensor& in1,
        uint32_t K, uint32_t N, uint32_t out_cores,
        std::optional<ttnn::operations::unary::UnaryWithParam> fused_act = std::nullopt,
        uint32_t workers_per_bank_override = 0u,
        uint32_t bw_override = 0u)
    {
        using namespace detail;
        (void)K;
        const uint32_t N_tiles = N / 32u;
        const uint32_t in0_shard_wt = in0.shard_spec().value().shape[1] / 32u;
        const uint32_t per_core_N = (N_tiles + out_cores - 1u) / out_cores;
        const uint32_t per_bank_nt = (N_tiles + 7u) / 8u;
        uint32_t wpb = (workers_per_bank_override > 0u) ? workers_per_bank_override : 1u;
        while (wpb > 1u && (per_bank_nt % wpb != 0u)) --wpb;
        const uint32_t tiles_per_worker = std::max<uint32_t>(1u, per_bank_nt / wpb);
        const uint32_t max_bw_l1 = std::max<uint32_t>(1u, 80u / tiles_per_worker);
        const uint32_t in0_block_w = (bw_override > 0u)
            ? largest_divisor_le(in0_shard_wt, bw_override)
            : largest_divisor_le(in0_shard_wt, std::min<uint32_t>(10u, max_bw_l1));
        const ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig pc{
            .in0_block_w = in0_block_w,
            .per_core_M = 1u,
            .per_core_N = per_core_N,
            .fused_activation = fused_act,
            .num_workers_per_dram_bank = wpb};
        return ttnn::matmul(in0, in1, false, false, mc_l1_ws_auto_,
                            tt::tt_metal::DataType::BFLOAT16, pc, std::nullopt, ck_matmul_);
    }

    ttnn::Tensor matmul_prefill(
        const ttnn::Tensor& in0, const ttnn::Tensor& in1,
        uint32_t M_pad, uint32_t K, uint32_t N,
        std::optional<ttnn::operations::unary::UnaryWithParam> fused_act = std::nullopt)
    {
        using namespace detail;
        const uint32_t Mt = M_pad / 32u;
        const uint32_t Kt = K / 32u;
        const uint32_t Nt = N / 32u;
        const uint32_t gx = std::min<uint32_t>(8u, Nt);
        const uint32_t gy = std::min<uint32_t>(8u, Mt);
        const uint32_t per_core_M = (Mt + gy - 1u) / gy;
        const uint32_t per_core_N = (Nt + gx - 1u) / gx;
        const uint32_t in0_block_w = largest_divisor_le(Kt, (per_core_N >= 32u) ? 2u : 4u);
        uint32_t out_block_h = per_core_M;
        const uint32_t out_block_w = per_core_N; // Must equal per_core_N: IN1_DRAM_WIDTH_SHARDED requires num_blocks_w_dim == 1
        if (out_block_h * out_block_w > 80u) {
            out_block_h = 1u;
            for (uint32_t h = std::min<uint32_t>(per_core_M, 80u / std::max<uint32_t>(1u, out_block_w)); h >= 2u; --h) {
                if (per_core_M % h == 0u) { out_block_h = h; break; }
            }
        }
        const uint32_t out_subblock_w = largest_divisor_le(out_block_w, 4u);
        const ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig pc{
            .compute_with_storage_grid_size = tt::tt_metal::CoreCoord{gx, gy},
            .in0_block_w = in0_block_w,
            .out_subblock_h = 1u,
            .out_subblock_w = out_subblock_w,
            .out_block_h = out_block_h,
            .out_block_w = out_block_w,
            .per_core_M = per_core_M,
            .per_core_N = per_core_N,
            .transpose_mcast = false,
            .fused_activation = fused_act,
            .fuse_batch = true};
        return ttnn::matmul(in0, in1, false, false, ttnn::DRAM_MEMORY_CONFIG,
                            tt::tt_metal::DataType::BFLOAT16, pc, std::nullopt, ck_matmul_);
    }

    ttnn::Tensor all_reduce_l1_8(const ttnn::Tensor& x_part) {
        if (tp_ == 1) return x_part;
        const int p = ar_parity_;
        ar_parity_ ^= 1;
        return ttnn::experimental::all_reduce_async(
            x_part, ar_buf_8_l1_[size_t(p)], /*cluster_axis=*/1u, *mesh_, ar_sem_[size_t(p)],
            tt::tt_metal::DataType::BFLOAT16, mc_x_8_ar_, ttnn::ccl::Topology::Linear,
            /*num_preferred_links=*/num_ar_links_, std::nullopt,
            /*use_noc1_only=*/false, /*use_optimal_ccl_for_llama=*/false, /*fp32_dest_acc=*/true);
    }

    void launch_embed_lookup() {
        using namespace detail;
        const auto coords = row_major_cores(8u, grid_);
        const auto cores  = make_core_set(coords);
        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0, 1, 64u + 64u + 2048u + 2048u, tt::DataFormat::RawUInt32, cores));
        auto ct = make_accessor_args({&step_in_l1_, &card_id_l1_, &w_lm_slice_dram_[0], &x_emb_part_l1_});
        auto kd = make_kernel(kernel_dir_ + "/mg_p150_embed_lookup.cpp", cores,
                              DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct));
        uint32_t scale_bits = 0u;
        const float esc = spec_.embed_scale_bf16;
        std::memcpy(&scale_bits, &esc, sizeof(uint32_t));
        for (uint32_t c = 0u; c < 8u; ++c) {
            std::vector<uint32_t> rt = {
                uint32_t(step_in_l1_.buffer()->address()),
                uint32_t(card_id_l1_.buffer()->address()),
                uint32_t(x_emb_part_l1_.buffer()->address()),
                c, uint32_t(norm_tpc_), uint32_t(tp_vocab_), uint32_t(lm_slice_cols_), scale_bits
            };
            for (int s = 0; s < kLmSlices; ++s) rt.push_back(uint32_t(w_lm_slice_dram_[size_t(s)].buffer()->address()));
            kd.runtime_args.emplace_back(coords[c], std::move(rt));
        }
        prog.kernels.push_back(std::move(kd));
        run_generic_preserving_topology({step_in_l1_, card_id_l1_, w_lm_slice_dram_[0], x_emb_part_l1_}, prog);
    }

    void launch_fused_norm_add(const ttnn::Tensor& x_in, const ttnn::Tensor& res_in,
                               uint32_t w1_nid, uint32_t w2_nid,
                               ttnn::Tensor& h_out, ttnn::Tensor& h_alt, ttnn::Tensor& xn_out,
                               uint32_t flags, uint32_t scalar_bits = 0x3F800000u)
    {
        using namespace detail;
        const CoreRangeSet cores(CoreRange(CoreCoord{0, 0}, CoreCoord{7, 0}));
        const uint32_t nsub = uint32_t(norm_nsub_);

        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb_tiled(0,  nsub, 1024u, tt::DataFormat::Float16_b, cores, 16u));
        prog.cbs.push_back(make_cb_tiled(1,  nsub, 1024u, tt::DataFormat::Float16_b, cores, 16u));
        prog.cbs.push_back(make_cb_tiled(2,  nsub, 1024u, tt::DataFormat::Float16_b, cores, 16u));
        prog.cbs.push_back(make_cb_tiled(3,  nsub, 1024u, tt::DataFormat::Float16_b, cores, 16u));
        prog.cbs.push_back(make_cb_tiled(4,  1u,   1024u, tt::DataFormat::Float16_b, cores, 16u));
        prog.cbs.push_back(make_cb_tiled(5,  2u,   2048u, tt::DataFormat::Float32,   cores, 16u));
        prog.cbs.push_back(make_cb_tiled(6,  1u,   2048u, tt::DataFormat::Float32,   cores, 16u));
        prog.cbs.push_back(make_cb(7,        1u,    512u, tt::DataFormat::RawUInt32, cores));
        prog.cbs.push_back(make_cb_tiled(16, nsub, 2048u, tt::DataFormat::Float32,   cores, 16u));
        prog.cbs.push_back(make_cb_tiled(17, 1u,   2048u, tt::DataFormat::Float32,   cores, 16u));
        prog.cbs.push_back(make_cb_tiled(18, 1u,   2048u, tt::DataFormat::Float32,   cores, 16u));
        prog.cbs.push_back(make_cb_tiled(19, nsub, 2048u, tt::DataFormat::Float32,   cores, 16u));
        prog.cbs.push_back(make_cb_tiled(20, nsub, 1024u, tt::DataFormat::Float16_b, cores, 16u));
        prog.cbs.push_back(make_cb_tiled(21, nsub, 1024u, tt::DataFormat::Float16_b, cores, 16u));
        prog.cbs.push_back(make_cb_tiled(22, nsub, 1024u, tt::DataFormat::Float16_b, cores, 16u));

        for (uint32_t s = 0u; s < 4u; ++s) {
            prog.semaphores.push_back(SemaphoreDescriptor{s, tt::CoreType::WORKER, cores, 0u});
        }

        auto ct_r = make_accessor_args({&x_in, &res_in, &all_norms_l1_});
        auto kd_r = make_kernel(kernel_dir_ + "/mg_p150_fused_norm_add_reader.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_1, NOC::RISCV_1_default}, std::move(ct_r));

        ComputeConfigDescriptor ccfg;
        ccfg.math_fidelity = MathFidelity::HiFi4;
        ccfg.fp32_dest_acc_en = true;
        ccfg.dst_full_sync_en = false;
        ccfg.math_approx_mode = false;
        uint32_t inv_h_bits = 0u;
        const float inv_h = 1.0f / float(spec_.hidden_size);
        std::memcpy(&inv_h_bits, &inv_h, sizeof(uint32_t));
        auto kd_c = make_kernel(kernel_dir_ + "/mg_p150_fused_norm_add_compute.cpp", cores, ccfg, {nsub, inv_h_bits});

        auto ct_w = make_accessor_args({&h_out, &h_alt, &xn_out});
        auto kd_w = make_kernel(kernel_dir_ + "/mg_p150_fused_norm_add_writer.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct_w));

        const uint32_t x_page_b  = (x_in.tensor_spec().tile().get_height() == 16u)   ? 1024u : 2048u;
        const uint32_t xn_page_b = (xn_out.tensor_spec().tile().get_height() == 16u) ? 1024u : 2048u;
        const uint32_t h_page_b  = (h_out.tensor_spec().tile().get_height() == 16u)  ? 1024u : 2048u;
        for (uint32_t c = 0u; c < 8u; ++c) {
            const CoreCoord cc{c, 0};
            kd_r.runtime_args.emplace_back(cc, std::vector<uint32_t>{
                uint32_t(x_in.buffer()->address()),
                uint32_t(res_in.buffer()->address()),
                uint32_t(all_norms_l1_.buffer()->address()),
                w1_nid, w2_nid, c, flags, uint32_t(norm_tpc_), nsub, x_page_b
            });
            kd_c.runtime_args.emplace_back(cc, std::vector<uint32_t>{(c == 0u) ? 1u : 0u, flags, scalar_bits});
            kd_w.runtime_args.emplace_back(cc, std::vector<uint32_t>{
                uint32_t(h_out.buffer()->address()),
                uint32_t(h_alt.buffer()->address()),
                uint32_t(xn_out.buffer()->address()),
                c, flags, c0_phys_x_, c0_phys_y_, mcast8_x0_, mcast8_y0_, mcast8_x1_, mcast8_y1_,
                xn_page_b, h_page_b, uint32_t(norm_tpc_), nsub
            });
        }
        prog.kernels.push_back(std::move(kd_r));
        prog.kernels.push_back(std::move(kd_c));
        prog.kernels.push_back(std::move(kd_w));
        run_generic_preserving_topology({x_in, res_in, all_norms_l1_, h_alt, xn_out, h_out}, prog);
    }

    void launch_headnorm_rope_kv(const ttnn::Tensor& qkv, int l) {
        using namespace detail;
        auto& L = layers_[size_t(l)];
        auto& rope = L.is_global ? rope_global_dram_ : rope_sliding_dram_;
        auto& q_attn = L.is_global ? q_attn_g_l1_ : q_attn_s_l1_;
        const uint32_t D   = uint32_t(L.head_dim);
        const uint32_t dht = D / 32u;
        const uint32_t total_heads = L.is_kv_shared ? uint32_t(q_tp_) : uint32_t(q_tp_ + 2 * L.kv_tp);
        const auto coords = row_major_cores(total_heads, grid_);
        const auto cores  = make_core_set(coords);
        const uint32_t kv_slot_tiles = L.is_global ? uint32_t(max_ctx_ / 32) : (sliding_kv_slots_ / 32u);

        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb_tiled(0,  1u, 1024u, tt::DataFormat::Float16_b, cores, 16u));
        prog.cbs.push_back(make_cb_tiled(1,  1u, 1024u, tt::DataFormat::Float16_b, cores, 16u));
        prog.cbs.push_back(make_cb_tiled(2,  1u, 2048u, tt::DataFormat::Float32,   cores, 16u));
        prog.cbs.push_back(make_cb_tiled(3,  1u, 2048u, tt::DataFormat::Float32,   cores, 16u));
        prog.cbs.push_back(make_cb_tiled(4,  1u, 2048u, tt::DataFormat::Float32,   cores, 16u));
        prog.cbs.push_back(make_cb_tiled(5,  1u, 2048u, tt::DataFormat::Float32,   cores, 16u));
        prog.cbs.push_back(make_cb_tiled(6,  1u, 1024u, tt::DataFormat::Float16_b, cores, 16u));
        prog.cbs.push_back(make_cb(7,        1u,   64u, tt::DataFormat::UInt32,    cores));
        prog.cbs.push_back(make_cb(8,        1u, 2112u, tt::DataFormat::RawUInt32, cores));
        prog.cbs.push_back(make_cb_tiled(16, 2u, 2048u, tt::DataFormat::Float32,   cores, 16u));
        prog.cbs.push_back(make_cb_tiled(17, 1u, 2048u, tt::DataFormat::Float32,   cores, 16u));
        prog.cbs.push_back(make_cb_tiled(18, 1u, 1024u, tt::DataFormat::Float16_b, cores, 16u));
        prog.cbs.push_back(make_cb_tiled(19, 1u, 1024u, tt::DataFormat::Float16_b, cores, 16u));
        prog.cbs.push_back(make_cb_tiled(20, 4u, 2048u, tt::DataFormat::Float32,   cores, 16u));
        prog.cbs.push_back(make_cb_tiled(21, 1u, 1024u, tt::DataFormat::Float16_b, cores, 16u));
        prog.cbs.push_back(make_cb_tiled(22, 1u, 1024u, tt::DataFormat::Float16_b, cores, 16u));

        auto ct_r = make_accessor_args({&step_in_l1_, &qkv, &q_norms_dev_, &rope});
        auto kd_r = make_kernel(kernel_dir_ + "/mg_p150_headnorm_rope_reader.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_1, NOC::RISCV_1_default}, std::move(ct_r));
        for (uint32_t role = 0u; role < total_heads; ++role) {
            const uint32_t hnorm_addr = (role >= uint32_t(q_tp_)) ? uint32_t(k_norms_dev_.buffer()->address())
                                                                  : uint32_t(q_norms_dev_.buffer()->address());
            kd_r.runtime_args.emplace_back(coords[role], std::vector<uint32_t>{
                uint32_t(step_in_l1_.buffer()->address()),
                uint32_t(qkv.buffer()->address()),
                hnorm_addr,
                uint32_t(rope.buffer()->address()),
                role, D, uint32_t(l), uint32_t(q_tp_), uint32_t(L.kv_tp), L.k_eq_v ? 1u : 0u
            });
        }
        prog.kernels.push_back(std::move(kd_r));

        ComputeConfigDescriptor ccfg;
        ccfg.math_fidelity = MathFidelity::HiFi4;
        ccfg.fp32_dest_acc_en = true;
        ccfg.dst_full_sync_en = false;
        ccfg.math_approx_mode = false;
        uint32_t inv_hd_bits = 0u;
        const float inv_hd = 1.0f / float(D);
        std::memcpy(&inv_hd_bits, &inv_hd, sizeof(uint32_t));
        prog.kernels.push_back(make_kernel(kernel_dir_ + "/mg_p150_headnorm_rope_compute.cpp", cores, ccfg, {inv_hd_bits}));

        auto ct_w = make_accessor_args({&step_in_l1_, &q_attn, &L.k_cache});
        auto kd_w = make_kernel(kernel_dir_ + "/mg_p150_headnorm_rope_writer.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct_w));
        for (uint32_t role = 0u; role < total_heads; ++role) {
            const uint32_t kv_dst_addr = (role >= uint32_t(q_tp_ + L.kv_tp))
                ? uint32_t(L.v_cache.buffer()->address())
                : uint32_t(L.k_cache.buffer()->address());
            kd_w.runtime_args.emplace_back(coords[role], std::vector<uint32_t>{
                uint32_t(step_in_l1_.buffer()->address()),
                uint32_t(q_attn.buffer()->address()),
                kv_dst_addr,
                role, L.is_global ? 1u : 0u, dht, uint32_t(q_tp_), uint32_t(L.kv_tp), kv_slot_tiles
            });
        }
        prog.kernels.push_back(std::move(kd_w));

        run_generic_preserving_topology({step_in_l1_, qkv, q_norms_dev_, k_norms_dev_, rope, L.k_cache, L.v_cache, q_attn}, prog);
    }

    void launch_flash_gqa(int l) {
        using namespace detail;
        auto& L = layers_[size_t(l)];
        const uint32_t dht     = uint32_t(L.head_dim / 32);
        const uint32_t s_chunk = (dht <= 4u) ? 4u : ((dht <= 8u) ? 2u : 1u);
        const uint32_t split_k = flash_split_k_;
        const uint32_t n_peers = split_k - 1u;
        const uint32_t n_cores = uint32_t(L.kv_tp) * split_k;
        const auto coords = row_major_cores(n_cores, grid_);
        const auto cores  = make_core_set(coords);
        const uint32_t kv_slot_tiles = L.is_global ? uint32_t(max_ctx_ / 32) : (sliding_kv_slots_ / 32u);
        const uint32_t gqa_heads = uint32_t(q_tp_ / L.kv_tp);
        auto& q_attn = L.is_global ? q_attn_g_l1_ : q_attn_s_l1_;
        auto& ao_l1  = L.is_global ? ao_g_l1_     : ao_s_l1_;

        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0,  dht,           2048u, tt::DataFormat::Float16_b, cores));
        prog.cbs.push_back(make_cb(1,  s_chunk * dht, 2048u, tt::DataFormat::Float16_b, cores));
        prog.cbs.push_back(make_cb(2,  s_chunk * dht, 2048u, tt::DataFormat::Float16_b, cores));
        prog.cbs.push_back(make_cb(3,  1u,            4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(4,  1u,            2048u, tt::DataFormat::Float16_b, cores));
        prog.cbs.push_back(make_cb(7,  1u,              64u, tt::DataFormat::UInt32,    cores));
        prog.cbs.push_back(make_cb(8,  n_peers,       4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(9,  n_peers,       4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(10, n_peers * dht, 4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(11, 1u,              64u, tt::DataFormat::UInt32,    cores));
        prog.cbs.push_back(make_cb(16, s_chunk,       4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(17, s_chunk,       2048u, tt::DataFormat::Float16_b, cores));
        prog.cbs.push_back(make_cb(18, 1u,            4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(19, 1u,            4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(20, 1u,            4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(21, 1u,            4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(22, 1u,            4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(23, 1u,            4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(24, dht,           4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(25, dht,           4096u, tt::DataFormat::Float32,   cores));
        prog.cbs.push_back(make_cb(26, dht,           2048u, tt::DataFormat::Float16_b, cores));
        prog.semaphores.push_back(SemaphoreDescriptor{0u, tt::CoreType::WORKER, cores, 0u});

        auto ct_r = make_accessor_args({&step_in_l1_, &q_attn, &L.k_cache, &L.v_cache});
        auto kd_r = make_kernel(kernel_dir_ + "/mg_p150_flash_gqa_reader.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_1, NOC::RISCV_1_default}, std::move(ct_r));
        ComputeConfigDescriptor ccfg;
        ccfg.math_fidelity = hifi4_ ? MathFidelity::HiFi4 : MathFidelity::HiFi2;
        ccfg.fp32_dest_acc_en = true;
        ccfg.dst_full_sync_en = false;
        ccfg.math_approx_mode = false;
        auto kd_c = make_kernel(kernel_dir_ + "/mg_p150_flash_gqa_compute.cpp", cores, ccfg, {dht, s_chunk});
        auto ct_w = make_accessor_args({&ao_l1});
        auto kd_w = make_kernel(kernel_dir_ + "/mg_p150_flash_gqa_writer.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct_w));

        for (uint32_t idx = 0u; idx < n_cores; ++idx) {
            const uint32_t kv_h = idx / split_k;
            const uint32_t cid  = idx - kv_h * split_k;
            const CoreCoord lead_phys = mesh_->worker_core_from_logical_core(coords[kv_h * split_k]);
            kd_r.runtime_args.emplace_back(coords[idx], std::vector<uint32_t>{
                uint32_t(step_in_l1_.buffer()->address()),
                uint32_t(q_attn.buffer()->address()),
                uint32_t(L.k_cache.buffer()->address()),
                uint32_t(L.v_cache.buffer()->address()),
                L.is_global ? 1u : 0u, cid, split_k, dht, s_chunk, kv_h, kv_slot_tiles
            });
            kd_w.runtime_args.emplace_back(coords[idx], std::vector<uint32_t>{
                uint32_t(ao_l1.buffer()->address()),
                dht, uint32_t(lead_phys.x), uint32_t(lead_phys.y), n_peers, gqa_heads, kv_h
            });
        }
        prog.kernels.push_back(std::move(kd_r));
        prog.kernels.push_back(std::move(kd_c));
        prog.kernels.push_back(std::move(kd_w));

        run_generic_preserving_topology({step_in_l1_, q_attn, L.k_cache, L.v_cache, ao_l1}, prog);
    }

    void launch_geglu_ffn(const ttnn::Tensor& gu) {
        using namespace detail;
        const CoreRangeSet cores = gu.shard_spec().value().grid;
        const auto coords = row_major_cores(ffn_cores_, grid_);
        const uint32_t n_tiles = uint32_t(ffn_tpc_);

        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb_sharded_tiled(0, n_tiles * 2u, 1024u, tt::DataFormat::Float16_b, cores, gu.buffer(), 16u));
        prog.cbs.push_back(make_cb_tiled(16, n_tiles, 1024u, tt::DataFormat::Float16_b, cores, 16u));

        auto kd_r = make_kernel(kernel_dir_ + "/mg_p150_geglu_42c_reader.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_1, NOC::RISCV_1_default});
        ComputeConfigDescriptor ccfg;
        ccfg.math_fidelity = MathFidelity::HiFi4;
        ccfg.fp32_dest_acc_en = true;
        ccfg.dst_full_sync_en = false;
        ccfg.math_approx_mode = false;
        auto kd_c = make_kernel(kernel_dir_ + "/mg_p150_geglu_42c_compute.cpp", cores, ccfg, {n_tiles});
        auto kd_w = make_kernel(kernel_dir_ + "/mg_p150_geglu_42c_writer.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default});

        for (uint32_t c = 0u; c < ffn_cores_; ++c) {
            kd_r.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{n_tiles});
            kd_w.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{uint32_t(act_ffn_l1_.buffer()->address()), n_tiles});
        }
        prog.kernels.push_back(std::move(kd_r));
        prog.kernels.push_back(std::move(kd_c));
        prog.kernels.push_back(std::move(kd_w));
        run_generic_preserving_topology({gu, act_ffn_l1_}, prog);
    }

    void launch_prefill_geglu(const ttnn::Tensor& gu, ttnn::Tensor& act, int M_pad) {
        using namespace detail;
        const uint32_t n_tpc = uint32_t(ffn_tpc_);
        const uint32_t total_groups = uint32_t(M_pad / 32) * ffn_cores_;
        const uint32_t n_cores = std::min<uint32_t>(std::min<uint32_t>(64u, cores_per_card_), total_groups);
        const auto coords = row_major_cores(n_cores, grid_);
        const auto cores  = make_core_set(coords);

        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0,  n_tpc * 2u, 2048u, tt::DataFormat::Float16_b, cores));
        prog.cbs.push_back(make_cb(16, n_tpc,      2048u, tt::DataFormat::Float16_b, cores));

        auto ct_r = make_accessor_args({&gu});
        auto kd_r = make_kernel(kernel_dir_ + "/mg_p150_prefill_geglu_reader.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_1, NOC::RISCV_1_default}, std::move(ct_r));
        ComputeConfigDescriptor ccfg;
        ccfg.math_fidelity = MathFidelity::HiFi4;
        ccfg.fp32_dest_acc_en = true;
        ccfg.dst_full_sync_en = false;
        ccfg.math_approx_mode = false;
        auto kd_c = make_kernel(kernel_dir_ + "/mg_p150_prefill_geglu_compute.cpp", cores, ccfg);
        auto ct_w = make_accessor_args({&act});
        auto kd_w = make_kernel(kernel_dir_ + "/mg_p150_prefill_geglu_writer.cpp", cores,
                                DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct_w));

        const uint32_t base_g = total_groups / n_cores;
        const uint32_t rem_g  = total_groups % n_cores;
        uint32_t cur = 0u;
        for (uint32_t c = 0u; c < n_cores; ++c) {
            const uint32_t cnt = base_g + ((c < rem_g) ? 1u : 0u);
            kd_r.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{uint32_t(gu.buffer()->address()), cur, cnt, n_tpc});
            kd_c.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{cnt, n_tpc});
            kd_w.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{uint32_t(act.buffer()->address()), cur, cnt, n_tpc});
            cur += cnt;
        }
        prog.kernels.push_back(std::move(kd_r));
        prog.kernels.push_back(std::move(kd_c));
        prog.kernels.push_back(std::move(kd_w));
        run_generic_preserving_topology({gu, act}, prog);
    }

    void launch_prefill_headnorm_rope_kv(const ttnn::Tensor& qkv,
                                         ttnn::Tensor& q_sdpa, ttnn::Tensor& k_sdpa, ttnn::Tensor& v_sdpa,
                                         ttnn::Tensor& kv_k, ttnn::Tensor& kv_v,
                                         int l, int M_pf, int M_pad, int pos_start)
    {
        using namespace detail;
        const auto& L = layers_[size_t(l)];
        auto& rope = L.is_global ? rope_global_dram_ : rope_sliding_dram_;
        const uint32_t m_tiles = uint32_t(M_pad / 32);
        const uint32_t n_roles = L.is_kv_shared ? uint32_t(q_tp_) : uint32_t(q_tp_ + 2 * L.kv_tp);
        const uint32_t total_tasks = m_tiles * n_roles;
        const uint32_t n_cores = std::min<uint32_t>(std::min<uint32_t>(96u, cores_per_card_), total_tasks);
        const auto coords = row_major_cores(n_cores, grid_);
        const auto cores  = make_core_set(coords);
        const uint32_t kv_slot_tiles = L.is_global ? uint32_t(max_ctx_ / 32) : (sliding_kv_slots_ / 32u);

        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0, 1u, 73728u, tt::DataFormat::RawUInt32, cores));
        auto ct = make_accessor_args({&qkv, &q_norms_dev_, &k_norms_dev_, &rope, &q_sdpa, &k_sdpa, &v_sdpa, &kv_k, &kv_v});
        auto kd = make_kernel(kernel_dir_ + "/mg_p150_prefill_headnorm_rope_kv.cpp", cores,
                              DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct));
        for (uint32_t c = 0u; c < n_cores; ++c) {
            kd.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{
                uint32_t(qkv.buffer()->address()),
                uint32_t(q_norms_dev_.buffer()->address()),
                uint32_t(k_norms_dev_.buffer()->address()),
                uint32_t(rope.buffer()->address()),
                uint32_t(q_sdpa.buffer()->address()),
                uint32_t(k_sdpa.buffer()->address()),
                uint32_t(v_sdpa.buffer()->address()),
                uint32_t(kv_k.buffer()->address()),
                uint32_t(kv_v.buffer()->address()),
                c, n_cores, uint32_t(M_pf), m_tiles, uint32_t(pos_start),
                L.is_global ? 1u : 0u, uint32_t(l),
                uint32_t(q_tp_), uint32_t(L.kv_tp), uint32_t(L.head_dim), kv_slot_tiles,
                L.k_eq_v ? 1u : 0u, L.is_kv_shared ? 1u : 0u
            });
        }
        prog.kernels.push_back(std::move(kd));
        run_generic_preserving_topology({qkv, q_norms_dev_, k_norms_dev_, rope, k_sdpa, v_sdpa, kv_k, kv_v, q_sdpa}, prog);
    }

    void launch_moe_router_topk(const ttnn::Tensor& r_logits, int l) {
        using namespace detail;
        const CoreRangeSet cores(CoreRange(CoreCoord{0, 0}, CoreCoord{0, 0}));
        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0, 1u, 10240u, tt::DataFormat::RawUInt32, cores));
        auto ct = make_accessor_args({&r_logits, &per_expert_scale_l1_, &moe_topk_l1_});
        auto kd = make_kernel(kernel_dir_ + "/mg_p150_moe_router_topk.cpp", cores,
                              DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct));
        kd.runtime_args.emplace_back(CoreCoord{0, 0}, std::vector<uint32_t>{
            uint32_t(r_logits.buffer()->address()),
            uint32_t(per_expert_scale_l1_.buffer()->address()),
            uint32_t(moe_topk_l1_.buffer()->address()),
            uint32_t(l), uint32_t(spec_.num_experts), uint32_t(spec_.top_k_experts)
        });
        prog.kernels.push_back(std::move(kd));
        run_generic_preserving_topology({r_logits, per_expert_scale_l1_, moe_topk_l1_}, prog);
    }

    void launch_moe_experts(int l, const ttnn::Tensor& fn2_src, uint32_t src_page_b, uint32_t src_row,
                            ttnn::Tensor& moe_dst, uint32_t dst_row)
    {
        using namespace detail;
        const auto& L = layers_[size_t(l)];
        const uint32_t k_tiles   = uint32_t(h_tiles_);           // 88
        const uint32_t n_tiles   = uint32_t(moe_inter_tp_ / 32); // 11
        const uint32_t top_k     = uint32_t(spec_.top_k_experts);// 8

        // 1. Gate/Up + GeGLU-Tanh + top_k weight across 11 cores
        {
            const auto coords = row_major_cores(n_tiles, grid_);
            const auto cores  = make_core_set(coords);
            ProgramDescriptor prog;
            prog.cbs.push_back(make_cb_tiled(0,  k_tiles, 1024u, tt::DataFormat::Float16_b, cores, 16u));
            prog.cbs.push_back(make_cb_tiled(1,  32u,     2048u, tt::DataFormat::Float16_b, cores, 32u));
            prog.cbs.push_back(make_cb(7,        1u,        64u, tt::DataFormat::UInt32,    cores));
            prog.cbs.push_back(make_cb_tiled(16, 2u,      1024u, tt::DataFormat::Float16_b, cores, 16u));

            auto ct_r = make_accessor_args({&moe_topk_l1_, &fn2_src, &L.w_moe_gate_up_dram});
            auto kd_r = make_kernel(kernel_dir_ + "/mg_p150_moe_gateup_reader.cpp", cores,
                                    DataMovementConfigDescriptor{DataMovementProcessor::RISCV_1, NOC::RISCV_1_default}, std::move(ct_r));
            ComputeConfigDescriptor ccfg;
            ccfg.math_fidelity = hifi4_ ? MathFidelity::HiFi4 : MathFidelity::HiFi2;
            ccfg.fp32_dest_acc_en = true;
            ccfg.dst_full_sync_en = false;
            ccfg.math_approx_mode = false;
            auto kd_c = make_kernel(kernel_dir_ + "/mg_p150_moe_gateup_compute.cpp", cores, ccfg, {top_k, k_tiles});
            auto ct_w = make_accessor_args({&moe_act_l1_});
            auto kd_w = make_kernel(kernel_dir_ + "/mg_p150_moe_gateup_writer.cpp", cores,
                                    DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct_w));

            for (uint32_t c = 0u; c < n_tiles; ++c) {
                kd_r.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{
                    uint32_t(moe_topk_l1_.buffer()->address()),
                    uint32_t(fn2_src.buffer()->address()),
                    uint32_t(L.w_moe_gate_up_dram.buffer()->address()),
                    c, top_k, k_tiles, n_tiles, src_page_b, src_row
                });
                kd_w.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{
                    uint32_t(moe_act_l1_.buffer()->address()), c, top_k, n_tiles
                });
            }
            prog.kernels.push_back(std::move(kd_r));
            prog.kernels.push_back(std::move(kd_c));
            prog.kernels.push_back(std::move(kd_w));
            run_generic_preserving_topology({moe_topk_l1_, fn2_src, L.w_moe_gate_up_dram, moe_act_l1_}, prog);
        }

        // 2. Down projection across 44 cores (2 tiles of 2816 per core)
        {
            const uint32_t down_cores = k_tiles / 2u; // 44
            const auto coords = row_major_cores(down_cores, grid_);
            const auto cores  = make_core_set(coords);
            ProgramDescriptor prog;
            prog.cbs.push_back(make_cb_tiled(0,  top_k * n_tiles, 1024u, tt::DataFormat::Float16_b, cores, 16u));
            prog.cbs.push_back(make_cb_tiled(1,  n_tiles * 4u,    2048u, tt::DataFormat::Float16_b, cores, 32u));
            prog.cbs.push_back(make_cb(7,        1u,                64u, tt::DataFormat::UInt32,    cores));
            prog.cbs.push_back(make_cb_tiled(16, 2u,              1024u, tt::DataFormat::Float16_b, cores, 16u));

            auto ct_r = make_accessor_args({&moe_topk_l1_, &moe_act_l1_, &L.w_moe_down_dram});
            auto kd_r = make_kernel(kernel_dir_ + "/mg_p150_moe_down_reader.cpp", cores,
                                    DataMovementConfigDescriptor{DataMovementProcessor::RISCV_1, NOC::RISCV_1_default}, std::move(ct_r));
            ComputeConfigDescriptor ccfg;
            ccfg.math_fidelity = hifi4_ ? MathFidelity::HiFi4 : MathFidelity::HiFi2;
            ccfg.fp32_dest_acc_en = true;
            ccfg.dst_full_sync_en = false;
            ccfg.math_approx_mode = false;
            auto kd_c = make_kernel(kernel_dir_ + "/mg_p150_moe_down_compute.cpp", cores, ccfg, {top_k, n_tiles});
            auto ct_w = make_accessor_args({&moe_dst});
            auto kd_w = make_kernel(kernel_dir_ + "/mg_p150_moe_down_writer.cpp", cores,
                                    DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct_w));

            for (uint32_t c = 0u; c < down_cores; ++c) {
                kd_r.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{
                    uint32_t(moe_topk_l1_.buffer()->address()),
                    uint32_t(moe_act_l1_.buffer()->address()),
                    uint32_t(L.w_moe_down_dram.buffer()->address()),
                    c, top_k, n_tiles, k_tiles
                });
                kd_w.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{
                    uint32_t(moe_dst.buffer()->address()), c, k_tiles, dst_row
                });
            }
            prog.kernels.push_back(std::move(kd_r));
            prog.kernels.push_back(std::move(kd_c));
            prog.kernels.push_back(std::move(kd_w));
            run_generic_preserving_topology({moe_topk_l1_, moe_act_l1_, L.w_moe_down_dram, moe_dst}, prog);
        }
    }

    void launch_ple_combine(const ttnn::Tensor& ple_raw) {
        using namespace detail;
        const uint32_t n_cores = uint32_t(spec_.num_layers / tp_); // 21 (TP2) or 42 (TP1)
        const auto coords = row_major_cores(n_cores, grid_);
        const auto cores  = make_core_set(coords);
        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0, 1u, 4096u, tt::DataFormat::RawUInt32, cores));
        auto ct = make_accessor_args({&ple_raw, &tok_ple_l1_, &ple_proj_norm_l1_, &card_id_l1_, &ple_half_l1_});
        auto kd = make_kernel(kernel_dir_ + "/mg_p150_ple_combine.cpp", cores,
                              DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct));
        for (uint32_t j = 0u; j < n_cores; ++j) {
            kd.runtime_args.emplace_back(coords[j], std::vector<uint32_t>{
                uint32_t(ple_raw.buffer()->address()),
                uint32_t(tok_ple_l1_.buffer()->address()),
                uint32_t(ple_proj_norm_l1_.buffer()->address()),
                uint32_t(card_id_l1_.buffer()->address()),
                uint32_t(ple_half_l1_.buffer()->address()),
                j
            });
        }
        prog.kernels.push_back(std::move(kd));
        run_generic_preserving_topology({ple_raw, tok_ple_l1_, ple_proj_norm_l1_, card_id_l1_, ple_half_l1_}, prog);
    }

    void launch_ple_mul(const ttnn::Tensor& pg, const ttnn::Tensor& ple_all, int l) {
        using namespace detail;
        const auto coords = row_major_cores(8u, grid_);
        const auto cores  = make_core_set(coords);
        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0, 1u, 256u, tt::DataFormat::RawUInt32, cores));
        auto ct = make_accessor_args({&pg, &ple_all, &pm_out_l1_});
        auto kd = make_kernel(kernel_dir_ + "/mg_p150_ple_mul.cpp", cores,
                              DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct));
        for (uint32_t c = 0u; c < 8u; ++c) {
            kd.runtime_args.emplace_back(coords[c], std::vector<uint32_t>{
                uint32_t(pg.buffer()->address()),
                uint32_t(ple_all.buffer()->address()),
                uint32_t(pm_out_l1_.buffer()->address()),
                c, uint32_t(l)
            });
        }
        prog.kernels.push_back(std::move(kd));
        run_generic_preserving_topology({pg, ple_all, pm_out_l1_}, prog);
    }

    void launch_lm_scan_all12(const std::array<ttnn::Tensor, detail::kLmSlices>& lm_slices) {
        using namespace detail;
        const uint32_t n_cores = lm_scan_cores_;
        const auto coords = row_major_cores(n_cores, grid_);
        const auto cores  = make_row_major_core_range_set(n_cores, grid_);
        const CoreCoord phys0 = mesh_->worker_core_from_logical_core(coords[0]);

        ProgramDescriptor prog;
        prog.cbs.push_back(make_cb(0, 1u, 12800u, tt::DataFormat::RawUInt32, cores));
        prog.semaphores.push_back(SemaphoreDescriptor{0u, tt::CoreType::WORKER, cores, 0u});
        prog.semaphores.push_back(SemaphoreDescriptor{1u, tt::CoreType::WORKER, cores, 0u});

        auto ct = make_accessor_args({&step_in_l1_, &card_id_l1_, &logits_row0_dram_, &top64_out_l1_});
        auto kd = make_kernel(kernel_dir_ + "/mg_p150_lm_scan_all12.cpp", cores,
                              DataMovementConfigDescriptor{DataMovementProcessor::RISCV_0, NOC::RISCV_0_default}, std::move(ct));
        for (uint32_t c = 0u; c < n_cores; ++c) {
            const uint32_t grp_red = (c / 6u) * 6u;
            const CoreCoord phys_g = mesh_->worker_core_from_logical_core(coords[grp_red]);
            std::vector<uint32_t> rt = {
                uint32_t(step_in_l1_.buffer()->address()),
                uint32_t(card_id_l1_.buffer()->address()),
                uint32_t(logits_row0_dram_.buffer()->address()),
                uint32_t(top64_out_l1_.buffer()->address()),
                c, uint32_t(phys_g.x), uint32_t(phys_g.y), uint32_t(phys0.x), uint32_t(phys0.y),
                n_cores, uint32_t(tp_vocab_)
            };
            for (int s = 0; s < kLmSlices; ++s) rt.push_back(uint32_t(lm_slices[size_t(s)].buffer()->address()));
            kd.runtime_args.emplace_back(coords[c], std::move(rt));
        }
        prog.kernels.push_back(std::move(kd));
        std::vector<ttnn::Tensor> io = {step_in_l1_, card_id_l1_, logits_row0_dram_, top64_out_l1_};
        for (int s = 0; s < kLmSlices; ++s) io.push_back(lm_slices[size_t(s)]);
        run_generic_preserving_topology(io, prog);
    }

    void run_lm_head_slices() {
        using namespace detail;
        const uint32_t H = uint32_t(spec_.hidden_size);
        std::array<ttnn::Tensor, kLmSlices> lm_slices;
        for (int s = 0; s < kLmSlices; ++s) {
            lm_slices[size_t(s)] = matmul_dram_sharded_m1(
                fn_lm_l1_, w_lm_slice_dram_[size_t(s)], H, uint32_t(lm_slice_cols_), lm_scan_cores_,
                std::nullopt, 3u, 1u);
        }
        launch_lm_scan_all12(lm_slices);
        for (int s = 0; s < kLmSlices; ++s) lm_slices[size_t(s)].deallocate();
    }

    void run_lm_head_only() {
        const uint32_t final_nid = uint32_t(spec_.num_layers * norms_per_layer_);
        launch_fused_norm_add(x_tail_in_l1_, x_tail_in_l1_, final_nid, final_nid,
                              fn_lm_l1_, fn_lm_l1_, fn_lm_l1_, 0u);
        run_lm_head_slices();
    }

    void run_layers_and_lm_head(const ttnn::Tensor& x_init, const ttnn::Tensor* ple_all) {
        const uint32_t H = uint32_t(spec_.hidden_size);

        // Initial Pre-Attn RMSNorm -> xn_8_l1_ (8 cores, 16x32 BF16)
        launch_fused_norm_add(x_init, x_init, 0u, 0u, xn_8_l1_, h1_l1_, fn_ffn_l1_, 0u);

        for (int l = 0; l < spec_.num_layers; ++l) {
            const auto& L = layers_[size_t(l)];
            const uint32_t D = uint32_t(L.head_dim);
            const uint32_t q_tp_cols = uint32_t(q_tp_) * D;
            const uint32_t qkv_proj_cols = L.is_kv_shared
                ? q_tp_cols
                : uint32_t(q_tp_ + (L.k_eq_v ? 1 : 2) * L.kv_tp) * D;
            const ttnn::Tensor& x_res = (l == 0) ? x_init : x_cur_l1_;
            auto& ao_l1 = L.is_global ? ao_g_l1_ : ao_s_l1_;

            // 1. QKV projection -> HeadNorm+RoPE+KV -> Split-KV Flash-GQA
            auto qkv = matmul_dram_sharded_m1(xn_8_l1_, L.w_qkv_dram, H, qkv_proj_cols, 8u, std::nullopt, 2u, 1u);
            launch_headnorm_rope_kv(qkv, l);
            qkv.deallocate();

            launch_flash_gqa(l);

            // 2. O-proj -> L1 AllReduce -> Fused (PostAttnNorm + Residual -> h1_l1_ + PreFFNNorm -> fn_ffn_l1_)
            auto op = matmul_dram_sharded_m1(ao_l1, L.w_o_dram, q_tp_cols, H, 8u, std::nullopt, 3u, 1u);
            auto os = all_reduce_l1_8(op);
            if (tp_ == 2) op.deallocate();
            launch_fused_norm_add(os, x_res,
                                  uint32_t(l * norms_per_layer_ + 1),
                                  uint32_t(l * norms_per_layer_ + 2),
                                  h1_l1_, h1_l1_, fn_ffn_l1_, 1u | 2u | 8u);
            os.deallocate();

            const bool has_next = (l + 1 < spec_.num_layers);
            const uint32_t next_nid = has_next
                ? uint32_t((l + 1) * norms_per_layer_ + 0)
                : uint32_t(spec_.num_layers * norms_per_layer_);
            auto& xn_dst = has_next ? xn_8_l1_ : fn_lm_l1_;
            const uint32_t flags_tail = has_next ? (1u | 2u | 8u) : (1u | 2u);

            if (spec_.enable_moe_block) {
                // 3a. Shared Dense MLP -> h_shared_l1_
                auto gu = matmul_dram_sharded_m1(fn_ffn_l1_, L.w_gate_up_dram, H, uint32_t(inter_tp_ * 2),
                                                 ffn_cores_, std::nullopt, 3u, 1u);
                launch_geglu_ffn(gu);
                gu.deallocate();
                auto dp = matmul_dram_sharded_m1(act_ffn_l1_, L.w_down_dram, uint32_t(inter_tp_), H, 8u, std::nullopt, 3u, 1u);
                auto sds = all_reduce_l1_8(dp);
                if (tp_ == 2) dp.deallocate();
                launch_fused_norm_add(sds, sds, uint32_t(l * norms_per_layer_ + 3), uint32_t(l * norms_per_layer_ + 3),
                                      h_shared_l1_, h_shared_l1_, h_shared_l1_, 0u);
                sds.deallocate();

                // 3b. PreFFN2Norm (for experts & router) -> Router + Top-8 MoE -> h_moe_l1_
                launch_fused_norm_add(h1_l1_, h1_l1_,
                                      uint32_t(l * norms_per_layer_ + 4), uint32_t(l * norms_per_layer_ + 4),
                                      fn_moe_l1_, fn_moe_l1_, fn_moe_l1_, 0u);
                const uint32_t ones_nid = uint32_t(spec_.num_layers * norms_per_layer_ + 1);
                launch_fused_norm_add(h1_l1_, h1_l1_, ones_nid, ones_nid, xn_router_l1_, xn_router_l1_, xn_router_l1_, 0u);
                auto r_log = matmul_dram_sharded_m1(xn_router_l1_, L.w_router_dram, H, uint32_t(spec_.num_experts),
                                                    4u, std::nullopt, 1u, 11u);
                launch_moe_router_topk(r_log, l);
                r_log.deallocate();

                launch_moe_experts(l, fn_moe_l1_, 1024u, 0u, moe_part_l1_, 0u);
                auto mds = all_reduce_l1_8(moe_part_l1_);
                launch_fused_norm_add(mds, mds, uint32_t(l * norms_per_layer_ + 5), uint32_t(l * norms_per_layer_ + 5),
                                      h_moe_l1_, h_moe_l1_, h_moe_l1_, 0u);
                mds.deallocate();

                // 3c. Shared + MoE -> PostFFN norm + Residual * layer_scalar -> Next PreAttn / FinalNorm
                auto ffn_sum = ttnn::add(h_shared_l1_, h_moe_l1_, std::nullopt, mc_x_8_ar_);
                launch_fused_norm_add(ffn_sum, h1_l1_, uint32_t(l * norms_per_layer_ + 6), next_nid,
                                      x_cur_l1_, x_cur_l1_, xn_dst, flags_tail, L.layer_scalar_bits);
                ffn_sum.deallocate();
            } else {
                // E4B Dense FFN + PLE
                auto gu = matmul_dram_sharded_m1(fn_ffn_l1_, L.w_gate_up_dram, H, uint32_t(inter_tp_ * 2),
                                                 ffn_cores_, std::nullopt, 3u, 1u);
                launch_geglu_ffn(gu);
                gu.deallocate();
                auto dp = matmul_dram_sharded_m1(act_ffn_l1_, L.w_down_dram, uint32_t(inter_tp_), H, 8u, std::nullopt, 3u, 1u);
                auto ds = all_reduce_l1_8(dp);
                if (tp_ == 2) dp.deallocate();

                if (spec_.ple_dim > 0 && ple_all != nullptr) {
                    const uint32_t P = uint32_t(spec_.ple_dim);
                    launch_fused_norm_add(ds, h1_l1_, uint32_t(l * norms_per_layer_ + 3), uint32_t(l * norms_per_layer_ + 3),
                                          h2_l1_, h2_l1_, h2_l1_, 1u | 8u);
                    ds.deallocate();
                    auto pg = matmul_dram_sharded_m1(h2_l1_, L.w_ple_gate_dram, H, P, 8u,
                                                     ttnn::operations::unary::UnaryWithParam(ttnn::operations::unary::UnaryOpType::GELU_TANH),
                                                     1u, 10u);
                    launch_ple_mul(pg, *ple_all, l);
                    pg.deallocate();
                    auto pp = matmul_dram_sharded_m1(pm_out_l1_, L.w_ple_proj_dram, P, H, 8u, std::nullopt, 1u, 8u);
                    launch_fused_norm_add(pp, h2_l1_, uint32_t(l * norms_per_layer_ + 4), next_nid,
                                          x_cur_l1_, x_cur_l1_, xn_dst, flags_tail, L.layer_scalar_bits);
                    pp.deallocate();
                } else {
                    launch_fused_norm_add(ds, h1_l1_, uint32_t(l * norms_per_layer_ + 3), next_nid,
                                          x_cur_l1_, x_cur_l1_, xn_dst, flags_tail, L.layer_scalar_bits);
                    ds.deallocate();
                }
            }
        }

        // 4. 12-Slice TP2/TP1 lm_head -> Single-Launch Direct-L1 Min-Heap Softcap Top-64
        run_lm_head_slices();
    }

    void run_full_decode_graph() {
        launch_embed_lookup();
        auto x0 = all_reduce_l1_8(x_emb_part_l1_);
        if (spec_.ple_dim > 0) {
            const uint32_t P = uint32_t(spec_.ple_dim);
            const uint32_t H = uint32_t(spec_.hidden_size);
            auto ple_raw = matmul_dram_sharded_m1(x0, w_ple_model_proj_dram_, H,
                                                  uint32_t((spec_.num_layers * int(P)) / tp_), 8u, std::nullopt, 1u, 2u);
            launch_ple_combine(ple_raw);
            ple_raw.deallocate();
            auto ple_all = (tp_ == 2)
                ? ttnn::experimental::all_reduce_async(
                    ple_half_l1_, ple_ar_buf_l1_, /*cluster_axis=*/1u, *mesh_, ar_sem_[2],
                    tt::tt_metal::DataType::BFLOAT16, mc_ple64_8_, ttnn::ccl::Topology::Linear,
                    /*num_preferred_links=*/2u, std::nullopt, false, false, true)
                : ple_half_l1_;
            run_layers_and_lm_head(x0, &ple_all);
            if (tp_ == 2) ple_all.deallocate();
        } else {
            run_layers_and_lm_head(x0, nullptr);
        }
        if (tp_ == 2) x0.deallocate();
    }

    void init_decode_buffers_and_capture_traces() {
        using namespace detail;
        const uint32_t H = uint32_t(spec_.hidden_size);
        const uint32_t D_s = uint32_t(spec_.head_dim);
        const uint32_t D_g = uint32_t(spec_.global_head_dim);

        step_in_l1_ = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 1, 16u}),
                                      tt::tt_metal::DataType::UINT32, tt::tt_metal::Layout::ROW_MAJOR,
                                      ttnn::L1_MEMORY_CONFIG, false);
        card_id_l1_ = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 1, 16u}),
                                      tt::tt_metal::DataType::UINT32, tt::tt_metal::Layout::ROW_MAJOR,
                                      ttnn::L1_MEMORY_CONFIG, tp_ == 2);
        {
            std::array<uint32_t, 16> c0{}, c1{};
            c0[0] = 0u;
            c1[0] = 1u;
            write_tp_shards(*mesh_, card_id_l1_, tp_, c0.data(), c1.data(), true);
        }

        q_attn_s_l1_ = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 32u, uint32_t(kv_s_tp_) * D_s}),
                                       tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                       ttnn::L1_MEMORY_CONFIG, tp_ == 2, 32u);
        q_attn_g_l1_ = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 32u, uint32_t(kv_g_tp_) * D_g}),
                                       tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                       ttnn::L1_MEMORY_CONFIG, tp_ == 2, 32u);
        ao_s_l1_ = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 32u, uint32_t(q_tp_) * D_s}),
                                   tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                   mc_ao_s_8_, tp_ == 2, 32u);
        ao_g_l1_ = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 32u, uint32_t(q_tp_) * D_g}),
                                   tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                   mc_ao_g_8_, tp_ == 2, 32u);

        tt::tt_metal::ShardSpec ar8_spec = mc_x_8_.shard_spec().value();
        {
            auto probe_op = matmul_dram_sharded_m1(ao_s_l1_, layers_[0].w_o_dram, uint32_t(q_tp_) * D_s, H, 8u, std::nullopt, 3u, 1u);
            ar8_spec = probe_op.shard_spec().value();
            probe_op.deallocate();
        }
        mc_x_8_ar_ = tt::tt_metal::MemoryConfig(
            tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED, tt::tt_metal::BufferType::L1, ar8_spec);

        x_emb_part_l1_ = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 32u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc_x_8_ar_, tp_ == 2, 32u);
        x_tail_in_l1_  = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 32u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc_x_8_ar_, false, 32u);
        x_cur_l1_      = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 32u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc_x_8_ar_, false, 32u);
        h1_l1_         = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 32u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc_x_8_ar_, false, 32u);
        xn_8_l1_       = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 16u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                         make_l1_width_ncores(16u, H, 8u, grid_), false, 16u);
        fn_ffn_l1_     = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 16u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                         make_l1_width_ncores(16u, H, fn_cores_, grid_), false, 16u);
        fn_lm_l1_      = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 16u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                         make_l1_width_ncores(16u, H, fn_cores_, grid_), false, 16u);
        act_ffn_l1_    = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 32u, uint32_t(inter_tp_)}),
                                         tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                         mc_act_ffn_, tp_ == 2, 32u);
        top64_out_l1_  = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 1u, 128u}),
                                         tt::tt_metal::DataType::UINT32, tt::tt_metal::Layout::ROW_MAJOR,
                                         ttnn::L1_MEMORY_CONFIG, tp_ == 2);
        logits_row0_dram_ = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 1u, uint32_t(tp_vocab_)}),
                                            tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::ROW_MAJOR,
                                            ttnn::DRAM_MEMORY_CONFIG, tp_ == 2);

        const auto mc_ar8 = tt::tt_metal::MemoryConfig(
            tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED, tt::tt_metal::BufferType::L1,
            tt::tt_metal::ShardSpec(ar8_spec.grid, {64u, ar8_spec.shape[1]}, ar8_spec.orientation));
        ar_buf_8_l1_[0] = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 64u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc_ar8, tp_ == 2, 32u);
        ar_buf_8_l1_[1] = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 64u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc_ar8, tp_ == 2, 32u);

        const tt::tt_metal::CoreRangeSet full_grid(tt::tt_metal::CoreRange(tt::tt_metal::CoreCoord{0, 0},
                                                                           tt::tt_metal::CoreCoord{grid_.x - 1u, grid_.y - 1u}));
        for (int i = 0; i < 3; ++i) {
            ar_sem_.push_back(ttnn::global_semaphore::create_global_semaphore(mesh_.get(), full_grid, 0u, tt::tt_metal::BufferType::L1));
        }

        auto zero_dev = [&](ttnn::Tensor& t) {
            std::vector<uint8_t> z(t.buffer()->size(), 0u);
            write_replicated_all_devs(*mesh_, t, z.data(), false);
        };
        for (ttnn::Tensor* t : {&step_in_l1_, &x_emb_part_l1_, &x_tail_in_l1_, &x_cur_l1_, &h1_l1_,
                                &xn_8_l1_, &fn_ffn_l1_, &fn_lm_l1_, &act_ffn_l1_,
                                &q_attn_s_l1_, &q_attn_g_l1_, &ao_s_l1_, &ao_g_l1_}) {
            zero_dev(*t);
        }

        if (spec_.enable_moe_block) {
            xn_router_l1_ = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 16u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                            make_l1_width_ncores(16u, H, 8u, grid_), false, 16u);
            fn_moe_l1_    = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 16u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                            make_l1_width_ncores(16u, H, 8u, grid_), false, 16u);
            h_shared_l1_  = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 32u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc_x_8_ar_, false, 32u);
            h_moe_l1_     = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 32u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc_x_8_ar_, false, 32u);
            moe_part_l1_  = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 32u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc_x_8_ar_, tp_ == 2, 32u);
            moe_topk_l1_  = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 1u, 16u}), tt::tt_metal::DataType::UINT32, tt::tt_metal::Layout::ROW_MAJOR, ttnn::L1_MEMORY_CONFIG, false);
            moe_act_l1_   = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, uint32_t(spec_.top_k_experts * 16), uint32_t(moe_inter_tp_)}),
                                            tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, ttnn::L1_MEMORY_CONFIG, tp_ == 2, 16u);
            for (ttnn::Tensor* t : {&xn_router_l1_, &fn_moe_l1_, &h_shared_l1_, &h_moe_l1_, &moe_part_l1_, &moe_topk_l1_, &moe_act_l1_}) {
                zero_dev(*t);
                l1_bytes_per_card_ += t->buffer()->size();
            }
        }

        if (spec_.ple_dim > 0) {
            const uint32_t P = uint32_t(spec_.ple_dim);
            h2_l1_       = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 32u, H}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc_x_8_ar_, false, 32u);
            tok_ple_l1_  = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, uint32_t(spec_.num_layers), P}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::ROW_MAJOR, ttnn::L1_MEMORY_CONFIG, false);
            mc_ple64_8_  = make_l1_width_ncores(64u, P, 8u, grid_);
            ple_half_l1_ = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 64u, P}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, mc_ple64_8_, tp_ == 2, 32u);
            ple_ar_buf_l1_ = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 128u, P}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                             make_l1_width_ncores(128u, P, 8u, grid_), tp_ == 2, 32u);
            pm_out_l1_   = alloc_tensor_mc(*mesh_, tt::tt_metal::Shape({1, 1, 32u, P}), tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE,
                                           make_l1_width_ncores(32u, P, 8u, grid_), false, 32u);
            for (ttnn::Tensor* t : {&h2_l1_, &tok_ple_l1_, &ple_half_l1_, &ple_ar_buf_l1_, &pm_out_l1_}) {
                zero_dev(*t);
                l1_bytes_per_card_ += t->buffer()->size();
            }
        }
        mesh_->mesh_command_queue().finish();

        for (const ttnn::Tensor* t : {&step_in_l1_, &card_id_l1_, &x_emb_part_l1_, &x_tail_in_l1_, &x_cur_l1_,
                                      &h1_l1_, &xn_8_l1_, &fn_ffn_l1_, &fn_lm_l1_, &act_ffn_l1_,
                                      &q_attn_s_l1_, &q_attn_g_l1_, &ao_s_l1_, &ao_g_l1_,
                                      &top64_out_l1_, &ar_buf_8_l1_[0], &ar_buf_8_l1_[1]}) {
            l1_bytes_per_card_ += t->buffer()->size();
        }
        gddr6_bytes_per_card_ += logits_row0_dram_.buffer()->size();

        // Prewarm ALL kernels once (cur_pos=0, update_kv=0, write_full=0) before capturing MeshTraces
        ar_parity_ = 0;
        run_full_decode_graph();
        run_lm_head_only();
        mesh_->mesh_command_queue().finish();

        {
            TraceStorageContextGuard guard;
            ar_parity_ = 0;
            auto tid_full = mesh_->begin_mesh_trace(mesh_->mesh_command_queue());
            run_full_decode_graph();
            mesh_->end_mesh_trace(mesh_->mesh_command_queue(), tid_full);
            tr_decode_full_ = tid_full;

            ar_parity_ = 0;
            auto tid_lm = mesh_->begin_mesh_trace(mesh_->mesh_command_queue());
            run_lm_head_only();
            mesh_->end_mesh_trace(mesh_->mesh_command_queue(), tid_lm);
            tr_lm_head_ = tid_lm;
            mesh_->mesh_command_queue().finish();
        }
        trace_captured_ = true;
    }

    ModelSpec spec_;
    SafeTensorsShards shards_;
    const uint16_t* embed_host_ = nullptr;
    const uint16_t* ple_host_ = nullptr;
    std::vector<std::vector<float>> host_per_expert_scale_;
    std::string kernel_dir_;
    int tp_ = 2;
    bool hifi4_ = true;
    int max_ctx_ = 16384;
    bool initialized_ = false;
    bool trace_captured_ = false;
    int cur_seq_len_ = 0;
    int ar_parity_ = 0;

    int h_tiles_ = 88;
    int norm_tpc_ = 11;
    int norm_nsub_ = 1;
    int inter_tp_ = 1056;
    uint32_t ffn_cores_ = 33u;
    uint32_t fn_cores_ = 44u;
    int ffn_tpc_ = 1;
    int moe_inter_tp_ = 352;
    int q_tp_ = 8;
    int kv_s_tp_ = 4;
    int kv_g_tp_ = 1;
    int norms_per_layer_ = 7;
    uint32_t flash_split_k_ = 4u;
    int tp_vocab_ = 131072;
    uint32_t lm_scan_cores_ = 43u;
    int lm_slice_cols_ = 11008;

    tt::tt_metal::CoreCoord grid_{0, 0};
    uint32_t cores_per_card_ = 0;
    uint32_t c0_phys_x_ = 0, c0_phys_y_ = 0;
    uint32_t mcast8_x0_ = 0, mcast8_y0_ = 0, mcast8_x1_ = 0, mcast8_y1_ = 0;
    uint32_t num_ar_links_ = 2u;
    uint32_t sliding_kv_slots_ = uint32_t(ModelSpec::kSlidingWindowMax);
    uint32_t pinned_sliding_layers_ = 0u;
    uint64_t l1_bytes_per_card_ = 0;
    uint64_t gddr6_bytes_per_card_ = 0;

    ttnn::ComputeKernelConfig ck_hifi4_;
    ttnn::ComputeKernelConfig ck_matmul_;
    tt::tt_metal::MemoryConfig mc_x_8_, mc_x_8_ar_, mc_ao_s_8_, mc_ao_g_8_, mc_act_ffn_, mc_ple64_8_, mc_l1_ws_auto_;

    std::array<uint8_t, 64> host_step_in_{};

    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> mesh_;
    ttnn::Tensor rope_global_dram_, rope_sliding_dram_;
    ttnn::Tensor q_norms_dev_, k_norms_dev_;
    ttnn::Tensor final_norm_rm_, unit_norm_rm_, all_norms_l1_;
    std::array<ttnn::Tensor, detail::kLmSlices> w_lm_slice_dram_;
    std::vector<LayerP150Tensors> layers_;

    ttnn::Tensor step_in_l1_, card_id_l1_;
    ttnn::Tensor x_emb_part_l1_, x_tail_in_l1_, x_cur_l1_, h1_l1_, h2_l1_;
    ttnn::Tensor xn_8_l1_, fn_ffn_l1_, fn_lm_l1_, act_ffn_l1_;
    ttnn::Tensor q_attn_s_l1_, q_attn_g_l1_, ao_s_l1_, ao_g_l1_;
    ttnn::Tensor xn_router_l1_, fn_moe_l1_, h_shared_l1_, h_moe_l1_, moe_part_l1_, moe_topk_l1_, moe_act_l1_, per_expert_scale_l1_;
    ttnn::Tensor tok_ple_l1_, ple_half_l1_, ple_ar_buf_l1_, ple_proj_norm_l1_, pm_out_l1_, w_ple_model_proj_dram_;
    ttnn::Tensor top64_out_l1_, logits_row0_dram_;
    std::array<ttnn::Tensor, 2> ar_buf_8_l1_;
    std::vector<tt::tt_metal::GlobalSemaphore> ar_sem_;

    std::optional<tt::tt_metal::distributed::MeshTraceId> tr_decode_full_;
    std::optional<tt::tt_metal::distributed::MeshTraceId> tr_lm_head_;
};

} // namespace p150
} // namespace medgemma
