// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Exact Gemma 4 / MedGemma 2 Tokenizer + Chat Template + Multimodal Expander + Stream Parser.
#pragma once

#include "mg_config.hpp"
#include "mg_json.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace medgemma {

struct PromptSegment {
    enum class Kind { Text, ImagePlaceholder };
    Kind kind = Kind::Text;
    std::string text;
    int image_index = -1;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::vector<std::string> image_urls;
};

struct Gemma4ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct Gemma4Delta {
    std::string content_delta;
    std::string reasoning_delta;
    std::vector<Gemma4ParsedToolCall> tool_calls_delta;
};

class Gemma4StreamParser {
public:
    explicit Gemma4StreamParser(bool enable_thinking = true, bool starts_in_thought = false)
        : in_thought_(enable_thinking && starts_in_thought) {}
    Gemma4Delta feed(const std::string& piece, int32_t token_id = -1);
    Gemma4Delta finish();
    bool in_thought() const noexcept { return in_thought_; }

    static std::string parse_gemma4_args_to_json(const std::string& raw_obj);

private:
    std::string pending_;
    std::string utf8_tail_;
    bool utf8_tail_thought_ = false;
    bool in_thought_ = false;
    bool in_tool_call_ = false;
    std::string tool_buf_;
    int tool_counter_ = 0;
};

class MedGemmaTokenizer {
public:
    MedGemmaTokenizer();
    ~MedGemmaTokenizer();
    MedGemmaTokenizer(MedGemmaTokenizer&&) noexcept;
    MedGemmaTokenizer& operator=(MedGemmaTokenizer&&) noexcept;

    void load(const std::string& tokenizer_json_path);
    bool loaded() const noexcept;

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = true) const;
    std::string decode_token(int32_t id, bool skip_special_tokens = false) const;

    int32_t token_to_id(const std::string& tok) const noexcept;
    const std::string& id_to_piece(int32_t id) const;
    bool is_special_id(int32_t id) const noexcept;
    const std::vector<uint8_t>& rep_exempt_mask() const noexcept;
    int vocab_size() const noexcept;

    // Exact Gemma 4 chat_template.jinja renderer with image tokens placed BEFORE text:
    // <|turn>system\n...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n
    static std::vector<PromptSegment> render_chat_segments(const JsonValue& messages,
                                                           const JsonValue* tools = nullptr,
                                                           bool add_generation_prompt = true,
                                                           bool enable_thinking = false);

    // Expands each ImagePlaceholder to <|image>(255999) + soft_tokens*<|image|>(258880) + <image|>(258882)
    std::vector<int32_t> encode_chat_segments(const std::vector<PromptSegment>& segs,
                                              const ModelSpec& spec,
                                              std::vector<int>* out_image_token_starts = nullptr,
                                              const std::vector<int>* per_image_soft_tokens = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace medgemma
