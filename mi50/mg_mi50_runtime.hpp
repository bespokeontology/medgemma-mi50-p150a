// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 3x AMD Instinct MI50 (TP=3 6+5+5 / 3+3+2 w/ KV replication for MedGemma 2) runtime.
#pragma once

#include "mg_config.hpp"
#include "mg_safetensors.hpp"
#include "mg_tokenizer.hpp"
#include "mg_vit.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace medgemma {

struct VisualSpanHost {
    int token_offset = 0;          // index within prompt tokens where <|image|> spans start
    int num_tokens = 280;          // 280 / 560 / 1120 soft tokens per image
    std::vector<uint16_t> embeds_bf16; // [num_tokens * hidden_size]
};

struct Mi50GenerateRequest {
    std::vector<int32_t> prompt_tokens;
    std::vector<VisualSpanHost> visual_spans;
    SamplingParams sampling;
    int max_tokens = 512;
    std::vector<int32_t> stop_tokens;
    const std::vector<uint8_t>* rep_exempt = nullptr;
    std::function<bool(int prefill_done, int prefill_total)> on_prefill;
    std::function<bool(int32_t token_id, int decode_step)> on_token;
};

struct Mi50GenerateResult {
    bool ok = false;
    std::string error;
    std::vector<int32_t> generated_tokens;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    double ttft_ms = 0.0;
    double decode_tps = 0.0;
    double elapsed_ms = 0.0;
};

class MgMi50Runtime {
public:
    MgMi50Runtime();
    ~MgMi50Runtime();

    MgMi50Runtime(const MgMi50Runtime&) = delete;
    MgMi50Runtime& operator=(const MgMi50Runtime&) = delete;

    // Initialize runtime for the specified model directory & GPU count.
    // 26B-A4B defaults to TP=3 (gpu_ids.size() == 3); E4B defaults to TP=1 (or TP=3 if requested).
    bool init(const std::string& model_dir,
              const ModelSpec& spec,
              const std::vector<int>& gpu_ids,
              int max_context,
              std::string& err);

    void shutdown();
    bool initialized() const;
    const ModelSpec& spec() const;
    const SafeTensorsShards& shards() const;
    int kv_len() const;
    uint64_t last_prompt_hash() const;

    bool encode_image(const RgbImage& img,
                      std::vector<uint16_t>& out_embeds_bf16,
                      std::string& err,
                      int* out_soft_tokens = nullptr) const;

    bool encode_image_url(const std::string& url,
                          std::vector<uint16_t>& out_embeds_bf16,
                          std::string& err,
                          int* out_soft_tokens = nullptr) const;

    Mi50GenerateResult generate(const Mi50GenerateRequest& req);

    bool forward_logits(const std::vector<int32_t>& prompt_tokens,
                        const std::vector<VisualSpanHost>& visual_spans,
                        std::vector<float>& out_logits_f32,
                        std::string& err);

    bool forward_logits_decode_last(const std::vector<int32_t>& prompt_tokens,
                                    const std::vector<VisualSpanHost>& visual_spans,
                                    std::vector<float>& out_logits_f32,
                                    std::string& err);

    void reset_kv();
    bool save_kv(const std::string& path, std::string& err);
    bool load_kv(const std::string& path, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace medgemma
