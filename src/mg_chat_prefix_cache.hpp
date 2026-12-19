// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Zero-Copy Multi-Turn JSON Prefix Span Matcher for MedGemma 2 / Gemma 4.
#pragma once

#include "mg_config.hpp"
#include "mg_json.hpp"
#include "mg_tokenizer.hpp"

#include <cstdint>
#include <cstring>
#include <list>
#include <mutex>
#include <string>
#include <vector>

namespace medgemma {

struct MgPrefixParsedRequest {
    JsonValue            outer_json;
    std::vector<int32_t> prompt_ids;
    std::vector<int>     image_token_starts;
    bool                 delta_hit = false;
    bool                 starts_in_thought = false;
};

class MgChatPrefixCache {
public:
    static constexpr size_t kMaxEntries = 4u;

    bool parse_and_tokenize(const std::string& raw_body,
                            const MedGemmaTokenizer& tok,
                            const ModelSpec& spec,
                            MgPrefixParsedRequest& out,
                            const std::vector<int>* per_image_soft_tokens = nullptr) {
        out = MgPrefixParsedRequest{};
        JsonValue full_j = JsonParser::parse(raw_body);
        if (!full_j.is_object()) throw std::runtime_error("Request body must be JSON object");

        const JsonValue& msgs = full_j.get("messages");
        const JsonValue* tools = full_j.find("tools");
        bool enable_thinking = false;
        if (full_j.has("chat_template_kwargs") && full_j.get("chat_template_kwargs").is_object()) {
            enable_thinking = full_j.get("chat_template_kwargs").get("enable_thinking").as_bool(false);
        } else if (full_j.has("enable_thinking")) {
            enable_thinking = full_j.get("enable_thinking").as_bool(false);
        }
        const std::string sig = spec.model_id + "|" + (enable_thinking ? "1" : "0") + "|" +
                                (tools ? tools->dumps_compact() : "");

        // Fast exact-prefix match on serialized messages[0..n-1] for text-only multi-turn speed
        const std::string msgs_raw = msgs.dumps_compact();
        if (msgs.is_array() && msgs.arr_val.size() > 1u &&
            msgs_raw.find("\"image_url\"") == std::string::npos &&
            msgs_raw.find("\"type\":\"image\"") == std::string::npos) {
            std::lock_guard<std::mutex> lk(mtx_);
            for (auto it = lru_.begin(); it != lru_.end(); ++it) {
                if (it->header_sig == sig && it->full_messages_json == msgs_raw) {
                    out.prompt_ids = it->prompt_ids;
                    out.outer_json = std::move(full_j);
                    out.delta_hit  = true;
                    out.starts_in_thought = it->starts_in_thought;
                    lru_.splice(lru_.begin(), lru_, it);
                    return true;
                }
            }
        }

        const auto segs = MedGemmaTokenizer::render_chat_segments(msgs, tools, true, enable_thinking);
        static constexpr const char kThoughtPrefix[] = "<|channel>thought\n";
        static constexpr size_t kThoughtPrefixLen = sizeof(kThoughtPrefix) - 1u;
        bool starts_in_thought = false;
        if (enable_thinking && !segs.empty() && segs.back().kind == PromptSegment::Kind::Text) {
            const std::string& tail = segs.back().text;
            if (tail.size() >= kThoughtPrefixLen &&
                tail.compare(tail.size() - kThoughtPrefixLen, kThoughtPrefixLen, kThoughtPrefix) == 0) {
                starts_in_thought = true;
            }
        }
        out.prompt_ids = tok.encode_chat_segments(segs, spec, &out.image_token_starts, per_image_soft_tokens);
        out.outer_json = std::move(full_j);
        out.delta_hit  = false;
        out.starts_in_thought = starts_in_thought;

        if (out.image_token_starts.empty()) {
            std::lock_guard<std::mutex> lk(mtx_);
            Entry e;
            e.header_sig = sig;
            e.full_messages_json = msgs_raw;
            e.prompt_ids = out.prompt_ids;
            e.starts_in_thought = starts_in_thought;
            lru_.push_front(std::move(e));
            while (lru_.size() > kMaxEntries) lru_.pop_back();
        }
        return true;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mtx_);
        lru_.clear();
    }

private:
    struct Entry {
        std::string          header_sig;
        std::string          full_messages_json;
        std::vector<int32_t> prompt_ids;
        bool                 starts_in_thought = false;
    };

    mutable std::mutex mtx_;
    std::list<Entry> lru_;
};

} // namespace medgemma
