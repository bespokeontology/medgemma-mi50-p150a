// SPDX-License-Identifier: Apache-2.0
// POSIX Shared-Memory IPC Protocol for 2x Blackhole P150A (1x2 TP2 FABRIC_1D --hifi4) MedGemma 2 Worker.
// Supports both google/medgemma-2-26b-a4b-it (30L MoE) and google/medgemma-2-e4b-it (42L Dense+PLE)
// + Gemma 4 Vision H2D prefill spans (280/560/1120 soft tokens per image).
#pragma once

#include "../src/mg_config.hpp"

#include <atomic>
#include <cstdint>

namespace medgemma {

inline constexpr uint32_t kMgP150ShmMagic   = 0x4D475032u; // "MGP2"
inline constexpr uint32_t kMgP150ShmVersion = 2u;

enum MgP150Cmd : uint32_t {
    MG_CMD_NONE            = 0,
    MG_CMD_PING            = 1,
    MG_CMD_RESET_KV        = 2,
    MG_CMD_PREFILL         = 3, // Prefill prompt_ids[0..num_tokens-1] (+ optional visual spans) -> logits_out
    MG_CMD_DECODE_STEP     = 4, // Decode single token_id at cur_seq_len_ -> logits_out
    MG_CMD_IMPORT_KV       = 5, // Hybrid KV snapshot import
    MG_CMD_GENERATE        = 6, // Full standalone decode loop up to max_new_tokens
    MG_CMD_SELF_TEST       = 7,
    MG_CMD_SHUTDOWN        = 99
};

enum MgP150Status : uint32_t {
    MG_ST_IDLE  = 0,
    MG_ST_BUSY  = 1,
    MG_ST_OK    = 2,
    MG_ST_ERROR = 3
};

struct MgP150VisualSpanDesc {
    int32_t  pos_start;    // starting token index in prompt_ids
    int32_t  num_tokens;   // 280 / 560 / 1120 soft tokens per Gemma 4 image
    uint32_t embed_offset; // element offset in visual_embeds_bf16 (in tokens, i.e., token_idx * hidden_size)
};

// Fixed-size IPC arena in /dev/shm supporting both 26B-A4B (30L, H=2816, E=128) and E4B (42L, H=2560, PLE=256)
struct alignas(64) MgP150ShmArena {
    static constexpr int kMaxVisualSpans      = 8;
    static constexpr int kMaxVisualTokens     = 8960; // 8 * 1120 soft tokens
    static constexpr int kMaxImportSlidingL   = 35;
    static constexpr int kMaxImportGlobalL    = 7;
    static constexpr int kMaxImportFullTokens = 4096;
    static constexpr int kMaxKvHeads          = 8;
    static constexpr int kMaxHeadDim          = 512;

    uint32_t magic;
    uint32_t version;
    std::atomic<uint32_t> cmd;
    std::atomic<uint32_t> status;
    std::atomic<uint64_t> seq;
    uint32_t worker_ready;
    uint32_t worker_pid;

    // Active model geometry (populated by worker at startup)
    uint32_t model_variant; // 0 = MedGemma2_26B_A4B, 1 = MedGemma2_E4B
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t ple_dim;
    uint32_t moe_experts;

    // Telemetry filled at worker startup
    uint32_t cores_per_card;
    uint32_t trace_captured;
    uint64_t l1_bytes_per_card;
    uint64_t l1_bytes_per_core;
    uint64_t l1_limit_per_core;
    uint64_t gddr6_bytes_per_card;
    uint64_t amd_gpu_vram_bytes;

    // Request parameters
    int32_t  num_tokens;
    int32_t  max_new_tokens;
    int32_t  top_k;
    int32_t  import_seq_len;
    int32_t  num_visual_spans;
    int32_t  num_visual_tokens;
    float    temperature;
    float    top_p;
    float    repetition_penalty;
    uint64_t seed;
    uint32_t return_logits;
    uint32_t mid_token_host_barriers;

    // Response metrics
    int32_t  cur_seq_len;
    int32_t  num_generated;
    int32_t  top1_token;
    uint32_t trace_replays_per_token;
    double   prefill_ms;
    double   decode_ms;
    double   import_ms;
    char     error_msg[512];

    // Token buffers
    int32_t  prompt_ids[ModelSpec::kMaxContextCeiling];
    int32_t  generated_ids[ModelSpec::kMaxContextCeiling];

    // Gemma 4 Vision H2D prefill span descriptors + BF16 projected embeddings [token_idx * hidden_size]
    MgP150VisualSpanDesc visual_spans[kMaxVisualSpans];
    uint16_t visual_embeds_bf16[size_t(kMaxVisualTokens) * size_t(ModelSpec::kMaxHiddenCeiling)];

    // Full 262,144-vocab FP32 logits
    float    logits[ModelSpec::kMaxVocabCeiling];

    // Hybrid KV import slots
    uint16_t k_sliding_ring[kMaxImportSlidingL][size_t(ModelSpec::kSlidingWindowMax) * 2048u];
    uint16_t v_sliding_ring[kMaxImportSlidingL][size_t(ModelSpec::kSlidingWindowMax) * 2048u];
    uint16_t k_full_import[kMaxImportGlobalL][size_t(kMaxImportFullTokens) * 1024u];
    uint16_t v_full_import[kMaxImportGlobalL][size_t(kMaxImportFullTokens) * 1024u];
};

} // namespace medgemma
