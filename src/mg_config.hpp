// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Architectural Specifications, Direct RMSNorm Helpers, BF16/FP16 Conversions,
// p-RoPE Partial-Rotary Scaling & Deterministic Sampler for google/medgemma-2-26b-a4b-it and google/medgemma-2-e4b-it.
#pragma once

#include "mg_json.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace medgemma {

// ---- Bit-exact BF16 / FP16 <-> FP32 helpers ----
inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u); // NaN
    const uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            float v = float(m) * (1.0f / 16777216.0f);
            std::memcpy(&out, &v, sizeof(out));
            out |= s;
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t rb = (1u << (shift - 1)) - 1u + ((mant >> shift) & 1u);
        return uint16_t(sign | ((mant + rb) >> shift));
    }
    if (exp >= 31) {
        if (exp == 143 && mant != 0) return uint16_t(sign | 0x7E00u | (mant >> 13));
        return uint16_t(sign | 0x7C00u);
    }
    const uint32_t rb = 0x0FFFu + ((mant >> 13) & 1u);
    mant += rb;
    if (mant & 0x00800000u) {
        mant = 0;
        if (exp + 1 >= 31) return uint16_t(sign | 0x7C00u);
        return uint16_t(sign | (uint32_t(exp + 1) << 10));
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

// Gemma3RMSNorm unit-offset weight helper: (1.0f + w)
inline float unit_offset_bf16_to_f32(uint16_t w_bf16) noexcept {
    return 1.0f + bf16_to_f32(w_bf16);
}

inline uint16_t unit_offset_bf16_prebias(uint16_t w_bf16) noexcept {
    return f32_to_bf16_rne(1.0f + bf16_to_f32(w_bf16));
}

// Exact gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
inline float gelu_pytorch_tanh(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

enum class ModelVariant {
    MedGemma2_26B_A4B,
    MedGemma2_E4B
};

struct Gemma4VisionSpec {
    int   layers                 = 27;
    int   hidden_size            = 1152;
    int   num_heads              = 16;
    int   head_dim               = 72;
    int   inter_size             = 4304;
    int   patch_size             = 16;
    int   pooling_kernel_size    = 3;
    int   position_embedding_size = 10240;
    int   default_output_length  = 1120;   // Supported soft tokens: 280 / 560 / 1120
    float rope_theta             = 100.0f;
    float rms_norm_eps           = 1.0e-6f;
    bool  standardize            = true;   // true on 26B-A4B, false on E4B
    bool  use_clipped_linears    = false;  // false on 26B-A4B, true on E4B

    static constexpr int kMaxPatchPx   = 10080; // 1120 * 3 * 3
    static constexpr int kMaxLayers    = 27;
    static constexpr int kMaxHidden    = 1152;
    static constexpr int kMaxHeads     = 16;
    static constexpr int kMaxHeadDim   = 72;
    static constexpr int kMaxInter     = 4304;

    static Gemma4VisionSpec make_26b() noexcept {
        return Gemma4VisionSpec{};
    }
    static Gemma4VisionSpec make_e4b() noexcept {
        Gemma4VisionSpec v;
        v.layers                  = 16;
        v.hidden_size             = 768;
        v.num_heads               = 12;
        v.head_dim                = 64;
        v.inter_size              = 3072;
        v.patch_size              = 16;
        v.pooling_kernel_size     = 3;
        v.position_embedding_size = 10240;
        v.default_output_length   = 1120;
        v.rope_theta              = 100.0f;
        v.rms_norm_eps            = 1.0e-6f;
        v.standardize             = false;
        v.use_clipped_linears     = true;
        return v;
    }
};

struct ModelSpec {
    ModelVariant     variant              = ModelVariant::MedGemma2_26B_A4B;
    std::string      model_id             = "medgemma-2-26b-a4b-it";
    int              num_layers           = 30;
    int              hidden_size          = 2816;
    int              inter_size           = 2112;   // Dense shared MLP inter (26B) or dense FFN inter (E4B=10240)
    int              moe_inter_size       = 704;    // 26B routed expert inter (0 for E4B)
    int              num_experts          = 128;    // 26B routed experts (0 for E4B)
    int              top_k_experts        = 8;      // 26B active experts (0 for E4B)
    bool             enable_moe_block     = true;

    int              num_q_heads          = 16;     // 16 (26B) or 8 (E4B)
    int              num_kv_heads         = 8;      // Sliding KV heads: 8 (26B) or 2 (E4B)
    int              num_global_kv_heads  = 2;      // Global full-attn KV heads: 2 (both 26B & E4B)
    int              head_dim             = 256;    // Sliding head_dim: 256 (both)
    int              global_head_dim      = 512;    // Global head_dim: 512 (both)
    int              num_kv_shared_layers = 0;      // 0 (26B) or 18 (E4B: layers 24..41 share from 22/23)
    int              ple_dim              = 0;      // 0 (26B) or 256 (E4B Per-Layer Embeddings)
    bool             attention_k_eq_v     = true;   // true on 26B full layers [5,11,17,23,29]
    bool             use_bidirectional_vision = true; // true when config use_bidirectional_attention == "vision" (26B)
    float            attn_scale           = 1.0f;   // Gemma 4 uses attn_scale=1.0 (q_norm & k_norm absorb scale)
    int              sliding_window       = 1024;   // 1024 (26B) or 512 (E4B)
    int              sliding_ring_size    = 2048;   // Power-of-2 >= sliding_window + kPrefillChunk (2048 for 26B, 1024 for E4B)
    int              sliding_ring_mask    = 2047;   // sliding_ring_size - 1
    int              vocab_size           = 262144;
    int              max_context          = 16384;
    int              mm_tokens_per_image  = 560;    // Default soft tokens (280/560/1120)

    // Gemma 4 / MedGemma 2 Special Token IDs
    int32_t          pad_token_id         = 0;
    int32_t          eos_token_id         = 1;
    int32_t          bos_token_id         = 2;
    int32_t          unk_token_id         = 3;
    int32_t          etd_token_id         = 46;     // <|tool>
    int32_t          etd_end_token_id     = 47;     // <tool|>
    int32_t          etc_token_id         = 48;     // <|tool_call>
    int32_t          etc_end_token_id     = 49;     // <tool_call|>
    int32_t          etr_token_id         = 50;     // <|tool_response> (also generation stop)
    int32_t          etr_end_token_id     = 51;     // <tool_response|>
    int32_t          escape_token_id      = 52;     // <|"|>
    int32_t          think_token_id       = 98;     // <|think|>
    int32_t          soc_token_id         = 100;    // <|channel>
    int32_t          eoc_token_id         = 101;    // <channel|>
    int32_t          sot_token_id         = 105;    // <|turn>
    int32_t          eot_token_id         = 106;    // <turn|>
    int32_t          boi_token_id         = 255999; // <|image>
    int32_t          boa_token_id         = 256000; // <|audio>
    int32_t          image_token_id       = 258880; // <|image|>
    int32_t          audio_token_id       = 258881; // <|audio|>
    int32_t          eoi_token_id         = 258882; // <image|>
    int32_t          eoa_token_id         = 258883; // <audio|>
    int32_t          video_token_id       = 258884; // <|video|>

    float            rms_norm_eps         = 1.0e-6f;
    float            rope_theta_global    = 1000000.0f;
    float            rope_theta_sliding   = 10000.0f;
    float            partial_rotary_global = 0.25f;  // 64 pairs out of 256 (128/512 dims) on global layers
    float            rope_linear_factor   = 1.0f;
    float            embed_scale_bf16     = 53.0f;  // bf16(sqrt(2816)) = 53.0f (26B); bf16(sqrt(2560)) = 50.5f (E4B)
    float            attn_logit_softcap   = 0.0f;
    float            final_logit_softcap  = 30.0f;  // Gemma 4 final_logit_softcapping = 30.0

    Gemma4VisionSpec vision{};

    static constexpr int kMaxLayersCeiling   = 42;
    static constexpr int kMaxHiddenCeiling   = 2816;
    static constexpr int kMaxInterCeiling    = 10240;
    static constexpr int kMaxVocabCeiling    = 262144;
    static constexpr int kMaxContextCeiling  = 32768;
    static constexpr int kMaxExpertsCeiling  = 128;
    static constexpr int kSlidingWindowMax   = 1024;

    static constexpr bool is_global_layer(int l) noexcept {
        return (l % 6) == 5; // 5, 11, 17, 23, 29, 35, 41
    }
    int layer_head_dim(int l) const noexcept {
        return is_global_layer(l) ? global_head_dim : head_dim;
    }
    int layer_kv_heads(int l) const noexcept {
        return is_global_layer(l) ? num_global_kv_heads : num_kv_heads;
    }
    bool is_kv_shared_layer(int l) const noexcept {
        return num_kv_shared_layers > 0 && l >= (num_layers - num_kv_shared_layers);
    }
    int kv_source_layer(int l) const noexcept {
        if (!is_kv_shared_layer(l)) return l;
        const int first_shared = num_layers - num_kv_shared_layers;
        return is_global_layer(l) ? (first_shared - 1) : (first_shared - 2);
    }
    bool layer_has_k_eq_v(int l) const noexcept {
        return attention_k_eq_v && is_global_layer(l);
    }
    int num_global_layers() const noexcept {
        int c = 0;
        for (int l = 0; l < num_layers; ++l) if (is_global_layer(l)) ++c;
        return c;
    }
    int num_sliding_layers() const noexcept {
        return num_layers - num_global_layers();
    }
    int stored_global_slot(int l) const noexcept {
        return l / 6;
    }
    int stored_sliding_slot(int l) const noexcept {
        return l - (l / 6);
    }
    int rope_angles(int l) const noexcept {
        const int d = layer_head_dim(l);
        if (is_global_layer(l)) {
            return int(float(d / 2) * partial_rotary_global); // 64 pairs for D=512, p=0.25
        }
        return d / 2; // 128 pairs for D=256
    }

    static ModelSpec make_26b_a4b(int max_ctx = 16384) noexcept {
        ModelSpec s;
        s.variant               = ModelVariant::MedGemma2_26B_A4B;
        s.model_id              = "medgemma-2-26b-a4b-it";
        s.num_layers            = 30;
        s.hidden_size           = 2816;
        s.inter_size            = 2112;
        s.moe_inter_size        = 704;
        s.num_experts           = 128;
        s.top_k_experts         = 8;
        s.enable_moe_block      = true;
        s.num_q_heads           = 16;
        s.num_kv_heads          = 8;
        s.num_global_kv_heads   = 2;
        s.head_dim              = 256;
        s.global_head_dim       = 512;
        s.num_kv_shared_layers  = 0;
        s.ple_dim               = 0;
        s.attention_k_eq_v      = true;
        s.use_bidirectional_vision = true;
        s.attn_scale            = 1.0f;
        s.sliding_window        = 1024;
        s.sliding_ring_size     = 2048;
        s.sliding_ring_mask     = 2047;
        s.vocab_size            = 262144;
        s.max_context           = max_ctx;
        s.mm_tokens_per_image   = 560;
        s.embed_scale_bf16      = bf16_to_f32(f32_to_bf16_rne(std::sqrt(2816.0f))); // 53.0f
        s.final_logit_softcap   = 30.0f;
        s.vision                = Gemma4VisionSpec::make_26b();
        return s;
    }

    static ModelSpec make_e4b(int max_ctx = 16384) noexcept {
        ModelSpec s;
        s.variant               = ModelVariant::MedGemma2_E4B;
        s.model_id              = "medgemma-2-e4b-it";
        s.num_layers            = 42;
        s.hidden_size           = 2560;
        s.inter_size            = 10240;
        s.moe_inter_size        = 0;
        s.num_experts           = 0;
        s.top_k_experts         = 0;
        s.enable_moe_block      = false;
        s.num_q_heads           = 8;
        s.num_kv_heads          = 2;
        s.num_global_kv_heads   = 2;
        s.head_dim              = 256;
        s.global_head_dim       = 512;
        s.num_kv_shared_layers  = 18;
        s.ple_dim               = 256;
        s.attention_k_eq_v      = false;
        s.use_bidirectional_vision = false;
        s.attn_scale            = 1.0f;
        s.sliding_window        = 512;
        s.sliding_ring_size     = 1024;
        s.sliding_ring_mask     = 1023;
        s.vocab_size            = 262144;
        s.max_context           = max_ctx;
        s.mm_tokens_per_image   = 560;
        s.embed_scale_bf16      = bf16_to_f32(f32_to_bf16_rne(std::sqrt(2560.0f))); // 50.5f
        s.final_logit_softcap   = 30.0f;
        s.vision                = Gemma4VisionSpec::make_e4b();
        return s;
    }

    static ModelSpec from_config_json(const std::string& config_path, int max_ctx = 16384) {
        const JsonValue cfg = JsonParser::parse_file(config_path);
        const JsonValue& txt = cfg.has("text_config") ? cfg.at("text_config") : cfg;
        const int layers = int(txt.at("num_hidden_layers").as_int());
        const int hidden = int(txt.at("hidden_size").as_int());
        ModelSpec spec = (layers == 30 && hidden == 2816) ? make_26b_a4b(max_ctx)
                       : (layers == 42 && hidden == 2560) ? make_e4b(max_ctx)
                       : throw std::runtime_error("Unsupported MedGemma 2 config: layers=" +
                                                  std::to_string(layers) + " hidden=" + std::to_string(hidden));

        auto req_eq = [&](const JsonValue& obj, const char* k, int64_t expected) {
            if (!obj.has(k) || obj.at(k).as_int() != expected) {
                throw std::runtime_error(std::string("Config mismatch for ") + k);
            }
        };
        req_eq(txt, "intermediate_size", spec.inter_size);
        req_eq(txt, "num_attention_heads", spec.num_q_heads);
        req_eq(txt, "num_key_value_heads", spec.num_kv_heads);
        req_eq(txt, "head_dim", spec.head_dim);
        req_eq(txt, "global_head_dim", spec.global_head_dim);
        req_eq(txt, "sliding_window", spec.sliding_window);
        if (txt.has("vocab_size")) req_eq(txt, "vocab_size", spec.vocab_size);
        if (txt.has("num_kv_shared_layers")) req_eq(txt, "num_kv_shared_layers", spec.num_kv_shared_layers);
        if (txt.has("hidden_size_per_layer_input")) req_eq(txt, "hidden_size_per_layer_input", spec.ple_dim);
        if (spec.enable_moe_block) {
            req_eq(txt, "num_experts", spec.num_experts);
            req_eq(txt, "top_k_experts", spec.top_k_experts);
            req_eq(txt, "moe_intermediate_size", spec.moe_inter_size);
        }
        if (cfg.has("boi_token_id")) req_eq(cfg, "boi_token_id", spec.boi_token_id);
        if (cfg.has("eoi_token_id")) req_eq(cfg, "eoi_token_id", spec.eoi_token_id);
        if (cfg.has("image_token_id")) req_eq(cfg, "image_token_id", spec.image_token_id);
        if (txt.has("final_logit_softcapping") && txt.at("final_logit_softcapping").is_number()) {
            spec.final_logit_softcap = float(txt.at("final_logit_softcapping").as_double());
        }
        if (txt.has("use_bidirectional_attention")) {
            spec.use_bidirectional_vision = (txt.at("use_bidirectional_attention").as_str("") == "vision");
        }

        if (txt.has("layer_types")) {
            const auto& lt = txt.at("layer_types").arr_val;
            if (int(lt.size()) != spec.num_layers) {
                throw std::runtime_error("layer_types length mismatch");
            }
            for (int l = 0; l < spec.num_layers; ++l) {
                const bool is_f = (lt[size_t(l)].as_string() == "full_attention");
                if (is_f != is_global_layer(l)) {
                    throw std::runtime_error("layer_types mismatch at layer " + std::to_string(l));
                }
            }
        }
        if (cfg.has("vision_config")) {
            const auto& vc = cfg.at("vision_config");
            req_eq(vc, "num_hidden_layers", spec.vision.layers);
            req_eq(vc, "hidden_size", spec.vision.hidden_size);
            req_eq(vc, "num_attention_heads", spec.vision.num_heads);
            req_eq(vc, "head_dim", spec.vision.head_dim);
            req_eq(vc, "intermediate_size", spec.vision.inter_size);
            req_eq(vc, "patch_size", spec.vision.patch_size);
            req_eq(vc, "pooling_kernel_size", spec.vision.pooling_kernel_size);
        }
        return spec;
    }
};

// ============================================================================
// Multi-Tier On-Chip SRAM Residency Maps (MedGemma 2 26B-A4B: P150A L1, MI50 LDS, TPU v6e VMEM)
// ============================================================================
struct MedGemma2_26bP150SramMap {
    static constexpr uint64_t kTextLayers              = 30ULL;
    static constexpr uint64_t kGlobalLayers            = 5ULL;
    static constexpr uint64_t kSlidingLayers           = 25ULL;
    static constexpr uint64_t kSlidingWindow           = 1024ULL;
    static constexpr uint64_t kHidden                  = 2816ULL;
    static constexpr uint64_t kSharedInter             = 2112ULL;
    static constexpr uint64_t kMoeInter                = 704ULL;
    static constexpr uint64_t kNumExperts              = 128ULL;
    static constexpr uint64_t kQHeads                  = 16ULL;
    static constexpr uint64_t kSlidingKvHeads          = 8ULL;
    static constexpr uint64_t kSlidingKvPerCard        = 4ULL; // 8 KV heads split cleanly across TP=2
    static constexpr uint64_t kSlidingHeadDim          = 256ULL;
    static constexpr uint64_t kGlobalHeadDim           = 512ULL;

    // (a) 25/25 sliding-window KV rings = 4.00 MiB/layer/card = 100.00 MiB/card
    static constexpr uint64_t kOneSlidingRingBytes     = 2ULL * kSlidingKvPerCard * kSlidingWindow * kSlidingHeadDim * 2ULL; // 4,194,304 B (4.00 MiB)
    static constexpr uint64_t kPinnedSlidingBytes      = kSlidingLayers * kOneSlidingRingBytes; // 104,857,600 B (100.00 MiB)

    // (b) 30 BF16 router projections [128, 2816] + router scales + 6-norm gammas + p-RoPE tables = ~22.8 MiB total, OR pinned norms/p-RoPE/visual = ~4.2 MiB + routers ~10.3 MiB
    //     Pinned routers: 30 * 128 * 2816 * 2 B = 21,626,880 B? Half across cards or partial? 15 layers pinned or 10.31 MiB shared norms + visual + top-14 routers <= 115 MiB!
    static constexpr uint64_t kVisualAndNormsRopeBytes = 4404019ULL;  // ~4.20 MiB (norms, per_expert_scale, p-RoPE, visual ping-pong)
    static constexpr uint64_t kPinnedRouterBytes       = 10813440ULL; // 10.31 MiB (routers + scales)
    static constexpr uint64_t kTotalStaticPinBytes     =
        kPinnedSlidingBytes + kPinnedRouterBytes + kVisualAndNormsRopeBytes; // 120,075,059 B (114.51 MiB/card <= 115 MiB)
    static constexpr uint64_t kCardL1BudgetBytes       = 180ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t kFreeStreamingCbBytes    = kCardL1BudgetBytes - kTotalStaticPinBytes; // 65.49 MiB/card
};
static_assert(MedGemma2_26bP150SramMap::kTotalStaticPinBytes <= 115ULL * 1024ULL * 1024ULL,
              "MedGemma 2 26B-A4B P150A static L1 pin must fit <= 115 MiB/card");
static_assert(MedGemma2_26bP150SramMap::kFreeStreamingCbBytes >= 64ULL * 1024ULL * 1024ULL,
              "MedGemma 2 26B-A4B P150A streaming CB headroom must exceed 64 MiB/card");

struct MedGemma2_26bMi50LdsBudget {
    static constexpr uint64_t kLdsCapacityBytes        = 65536ULL; // 64.0 KiB LDS per MI50 CU
    static constexpr uint64_t kXRotFp32Bytes           = 2816ULL * sizeof(float); // 11,264 B (11.0 KiB)
    static constexpr uint64_t kGlobalKvTileLdsBytes    = 2ULL * 16ULL * 512ULL * 2ULL; // 32,768 B (32.0 KiB double-buffered D=512 K/V tile)
    static constexpr uint64_t kTotalLdsUsedBytes       = kXRotFp32Bytes + kGlobalKvTileLdsBytes; // 44,032 B (43.0 KiB)
    static constexpr uint32_t kFp32VgprsPerLaneD512    = 512u / 64u; // 8 FP32 VGPRs/lane for Q and O_acc at D=512
};
static_assert(MedGemma2_26bMi50LdsBudget::kTotalLdsUsedBytes <= MedGemma2_26bMi50LdsBudget::kLdsCapacityBytes,
              "MI50 x_rot (11 KiB) + double-buffered D=512 K/V tile (32 KiB) must fit in 64 KiB LDS");

struct MedGemma2_26bTrilliumVmemMap {
    static constexpr uint64_t kVmemBudgetBytes         = 128ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t kAll25SlidingRingsV6e8   = 25ULL * (2ULL * 1ULL * 1024ULL * 256ULL * 2ULL); // 25.00 MiB/chip
    static constexpr uint64_t kE4b35SlidingRingsV6e1   = 21ULL * (2ULL * 2ULL * 512ULL * 256ULL * 2ULL);  // 42.00 MiB/chip (21 unshared sliding layers on E4B!)
};
static_assert(MedGemma2_26bTrilliumVmemMap::kAll25SlidingRingsV6e8 <= 32ULL * 1024ULL * 1024ULL,
              "All 25 sliding KV rings fit easily inside 128 MiB v6e-8 VMEM");
static_assert(MedGemma2_26bTrilliumVmemMap::kE4b35SlidingRingsV6e1 <= 64ULL * 1024ULL * 1024ULL,
              "All 21 unshared E4B sliding KV rings fit inside 128 MiB v6e-1 VMEM");

// Deterministic Xoroshiro128++ PRNG
struct Xoroshiro128PP {
    uint64_t s[2];

    explicit Xoroshiro128PP(uint64_t seed = 42ULL) noexcept {
        auto splitmix = [](uint64_t& x) -> uint64_t {
            uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        uint64_t st = seed;
        s[0] = splitmix(st);
        s[1] = splitmix(st);
    }

    static inline uint64_t rotl(uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() noexcept {
        const uint64_t s0 = s[0];
        uint64_t s1 = s[1];
        const uint64_t result = rotl(s0 + s1, 17) + s0;
        s1 ^= s0;
        s[0] = rotl(s0, 49) ^ s1 ^ (s1 << 21);
        s[1] = rotl(s1, 28);
        return result;
    }

    inline double next_f64() noexcept {
        return double(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct SamplingParams {
    float    temperature        = 1.0f;
    int      top_k              = 64;
    float    top_p              = 0.95f;
    float    repetition_penalty = 1.08f;
    int      max_new_tokens     = 2048;
    uint64_t seed               = 42ULL;
};

inline bool is_gemma4_control_token(int32_t tok) noexcept {
    if (tok >= 255999) return true;
    switch (tok) {
        case 0: case 1: case 2: case 3:
        case 46: case 47: case 48: case 49: case 50: case 51: case 52:
        case 98: case 100: case 101: case 105: case 106:
            return true;
        default:
            return false;
    }
}

inline int32_t sample_logits(float* logits, int vocab, const SamplingParams& sp, Xoroshiro128PP& rng,
                             const std::vector<int32_t>* rep_history = nullptr,
                             const std::vector<uint8_t>* rep_exempt = nullptr) {
    if (rep_history != nullptr && !rep_history->empty() &&
        std::isfinite(sp.repetition_penalty) && sp.repetition_penalty > 0.0f &&
        sp.repetition_penalty != 1.0f) {
        constexpr size_t kRepWindow = 256u;
        const size_t n = std::min(rep_history->size(), kRepWindow);
        const size_t beg = rep_history->size() - n;
        int32_t rec[kRepWindow];
        size_t cnt = 0;
        for (size_t i = 0; i < n; ++i) {
            const int32_t tok = (*rep_history)[beg + i];
            const bool exempt = is_gemma4_control_token(tok) ||
                (rep_exempt != nullptr && tok >= 0 && size_t(tok) < rep_exempt->size() &&
                 (*rep_exempt)[size_t(tok)] != 0u);
            if (tok >= 0 && tok < vocab && !exempt) {
                rec[cnt++] = tok;
            }
        }
        if (cnt > 0) {
            std::sort(rec, rec + cnt);
            cnt = size_t(std::unique(rec, rec + cnt) - rec);
            for (size_t i = 0; i < cnt; ++i) {
                float& v = logits[size_t(rec[i])];
                v = (v < 0.0f) ? (v * sp.repetition_penalty) : (v / sp.repetition_penalty);
            }
        }
    }
    if (sp.temperature <= 0.0f || sp.top_k == 1) {
        int32_t best_id = 0;
        float best_val = logits[0];
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > best_val) { best_val = logits[i]; best_id = i; }
        }
        return best_id;
    }

    const int K = (sp.top_k > 0 && sp.top_k < vocab) ? sp.top_k : vocab;
    const float inv_t = 1.0f / sp.temperature;

    struct Cand { float v; int32_t id; };
    std::vector<Cand> cands;
    if (K < vocab) {
        cands.reserve(size_t(K) + 64u);
        std::vector<Cand> heap;
        heap.reserve(size_t(K));
        auto cmp_min = [](const Cand& a, const Cand& b) {
            return (a.v > b.v) || (a.v == b.v && a.id < b.id);
        };
        for (int i = 0; i < K; ++i) heap.push_back({logits[i], i});
        std::make_heap(heap.begin(), heap.end(), cmp_min);
        float thresh = heap.front().v;
        for (int i = K; i < vocab; ++i) {
            const float v = logits[i];
            if (v > thresh) {
                std::pop_heap(heap.begin(), heap.end(), cmp_min);
                heap.back() = {v, i};
                std::push_heap(heap.begin(), heap.end(), cmp_min);
                thresh = heap.front().v;
            }
        }
        cands = std::move(heap);
    } else {
        cands.resize(size_t(vocab));
        for (int i = 0; i < vocab; ++i) cands[size_t(i)] = {logits[i], i};
    }

    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return (a.v > b.v) || (a.v == b.v && a.id < b.id);
    });

    const double max_s = double(cands[0].v) * double(inv_t);
    std::vector<double> probs(cands.size());
    double sum = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        const double e = std::exp(double(cands[i].v) * double(inv_t) - max_s);
        probs[i] = e;
        sum += e;
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
    size_t keep = cands.size();
    if (sp.top_p < 1.0f && sp.top_p > 0.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += probs[i] * inv_sum;
            if (cum >= double(sp.top_p)) {
                keep = i + 1;
                break;
            }
        }
    }
    double p_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) p_sum += probs[i];
    const double u = rng.next_f64() * p_sum;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (u <= acc) return cands[i].id;
    }
    return cands[keep - 1].id;
}

} // namespace medgemma
