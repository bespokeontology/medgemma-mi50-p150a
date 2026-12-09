// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Exact Gemma 3 / MedGemma Tokenizer + Chat Template + Image Span Expander.
#include "mg_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace medgemma {
namespace {

constexpr const char* kMetaspace = "\xe2\x96\x81"; // U+2581

struct TrieNode {
    std::vector<std::pair<uint8_t, int32_t>> edges;
    int32_t tok_id = -1;

    int32_t next(uint8_t c) const noexcept {
        for (const auto& kv : edges) {
            if (kv.first == c) return kv.second;
        }
        return -1;
    }
};

struct LeftmostLongestTrie {
    std::vector<TrieNode> nodes;
    std::array<int32_t, 256> root_jump{};

    LeftmostLongestTrie() {
        nodes.emplace_back();
        root_jump.fill(-1);
    }

    void insert(const std::string& s, int32_t id) {
        if (s.empty()) return;
        const uint8_t c0 = static_cast<uint8_t>(s[0]);
        int32_t cur = root_jump[c0];
        if (cur < 0) {
            cur = int32_t(nodes.size());
            root_jump[c0] = cur;
            nodes[0].edges.emplace_back(c0, cur);
            nodes.emplace_back();
        }
        for (size_t i = 1; i < s.size(); ++i) {
            const uint8_t c = static_cast<uint8_t>(s[i]);
            int32_t nxt = nodes[size_t(cur)].next(c);
            if (nxt < 0) {
                nxt = int32_t(nodes.size());
                nodes[size_t(cur)].edges.emplace_back(c, nxt);
                nodes.emplace_back();
            }
            cur = nxt;
        }
        nodes[size_t(cur)].tok_id = id;
    }

    struct SplitPiece {
        bool is_tok = false;
        int32_t tok_id = -1;
        size_t beg = 0;
        size_t end = 0;
    };

    void split(const std::string& text, std::vector<SplitPiece>& out) const {
        out.clear();
        const size_t n = text.size();
        size_t plain_start = 0;
        size_t i = 0;
        while (i < n) {
            int32_t cur = root_jump[static_cast<uint8_t>(text[i])];
            if (cur < 0) {
                ++i;
                continue;
            }
            int32_t best_id = -1;
            size_t best_len = 0;
            size_t j = i;
            while (cur >= 0) {
                if (nodes[size_t(cur)].tok_id >= 0) {
                    best_id = nodes[size_t(cur)].tok_id;
                    best_len = (j - i) + 1u;
                }
                ++j;
                if (j >= n) break;
                cur = nodes[size_t(cur)].next(static_cast<uint8_t>(text[j]));
            }
            if (best_id >= 0) {
                if (i > plain_start) out.push_back({false, -1, plain_start, i});
                out.push_back({true, best_id, i, i + best_len});
                i += best_len;
                plain_start = i;
            } else {
                ++i;
            }
        }
        if (plain_start < n) out.push_back({false, -1, plain_start, n});
    }
};

std::string normalize_metaspace(const std::string& s, size_t beg, size_t end) {
    std::string out;
    out.reserve((end - beg) + 64u);
    for (size_t i = beg; i < end; ++i) {
        if (s[i] == ' ') out.append(kMetaspace, 3);
        else out.push_back(s[i]);
    }
    return out;
}

std::string byte_token_str(uint8_t b) {
    static const char kHex[] = "0123456789ABCDEF";
    char buf[7] = {'<', '0', 'x', kHex[b >> 4], kHex[b & 0x0Fu], '>', '\0'};
    return std::string(buf, 6);
}

int parse_byte_token(const std::string& s) noexcept {
    if (s.size() != 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return -1;
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    const int hi = hex(s[3]), lo = hex(s[4]);
    if (hi < 0 || lo < 0) return -1;
    return (hi << 4) | lo;
}

std::vector<std::string> split_utf8_chars(const std::string& s, size_t beg, size_t end) {
    std::vector<std::string> out;
    size_t i = beg;
    while (i < end) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t n = 1;
        if ((c & 0xE0u) == 0xC0u) n = 2;
        else if ((c & 0xF0u) == 0xE0u) n = 3;
        else if ((c & 0xF8u) == 0xF0u) n = 4;
        if (i + n > end) n = end - i;
        out.emplace_back(s, i, n);
        i += n;
    }
    return out;
}

std::string trim_copy(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

} // namespace

struct MedGemmaTokenizer::Impl {
    bool is_loaded = false;
    int vocab_sz = 0;
    int32_t unk_id = 3;
    std::unordered_map<std::string, int32_t> vocab;
    std::vector<std::string> id_to_tok;
    std::vector<uint8_t> id_is_special;
    std::vector<uint8_t> rep_exempt;
    std::unordered_map<std::string, int32_t> merge_rank;
    LeftmostLongestTrie trie_non_norm;
    LeftmostLongestTrie trie_norm;

    void bpe_encode_segment(const std::string& seg, size_t beg, size_t end, std::vector<int32_t>& out) const {
        if (beg >= end) return;
        std::vector<std::string> raw_chars = split_utf8_chars(seg, beg, end);
        struct BpeNode {
            std::string sym;
            int32_t prev = -1;
            int32_t next = -1;
            uint32_t ver = 0;
            bool alive = true;
        };
        std::vector<BpeNode> nodes;
        nodes.reserve(raw_chars.size());
        for (const auto& ch : raw_chars) {
            if (vocab.find(ch) != vocab.end()) {
                nodes.push_back({ch, -1, -1, 0u, true});
            } else {
                for (unsigned char b : ch) nodes.push_back({byte_token_str(b), -1, -1, 0u, true});
            }
        }
        const int32_t n_nodes = static_cast<int32_t>(nodes.size());
        if (n_nodes == 0) return;
        for (int32_t i = 0; i < n_nodes; ++i) {
            nodes[size_t(i)].prev = i - 1;
            nodes[size_t(i)].next = (i + 1 < n_nodes) ? (i + 1) : -1;
        }

        struct Cand {
            int32_t rank;
            int32_t left;
            int32_t right;
            uint32_t ver_l;
            uint32_t ver_r;
            bool operator>(const Cand& o) const noexcept {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        std::string key;
        auto try_push = [&](int32_t l, int32_t r) {
            if (l < 0 || r < 0 || !nodes[size_t(l)].alive || !nodes[size_t(r)].alive) return;
            key.clear();
            key.reserve(nodes[size_t(l)].sym.size() + 1u + nodes[size_t(r)].sym.size());
            key += nodes[size_t(l)].sym;
            key.push_back('\x01');
            key += nodes[size_t(r)].sym;
            auto it = merge_rank.find(key);
            if (it != merge_rank.end()) {
                pq.push({it->second, l, r, nodes[size_t(l)].ver, nodes[size_t(r)].ver});
            }
        };

        for (int32_t i = 0; i + 1 < n_nodes; ++i) try_push(i, i + 1);

        while (!pq.empty()) {
            const Cand c = pq.top();
            pq.pop();
            BpeNode& L = nodes[size_t(c.left)];
            BpeNode& R = nodes[size_t(c.right)];
            if (!L.alive || !R.alive || L.next != c.right || L.ver != c.ver_l || R.ver != c.ver_r) continue;
            L.sym += R.sym;
            L.ver++;
            L.next = R.next;
            R.alive = false;
            if (R.next >= 0) nodes[size_t(R.next)].prev = c.left;
            if (L.prev >= 0) try_push(L.prev, c.left);
            if (L.next >= 0) try_push(c.left, L.next);
        }

        bool prev_unk = false;
        for (int32_t idx = 0; idx >= 0; idx = nodes[size_t(idx)].next) {
            if (!nodes[size_t(idx)].alive) continue;
            const std::string& s = nodes[size_t(idx)].sym;
            auto it = vocab.find(s);
            if (it != vocab.end()) {
                out.push_back(it->second);
                prev_unk = false;
            } else {
                bool all_bytes_ok = true;
                std::vector<int32_t> bids;
                for (unsigned char b : s) {
                    auto bit = vocab.find(byte_token_str(b));
                    if (bit != vocab.end()) bids.push_back(bit->second);
                    else { all_bytes_ok = false; break; }
                }
                if (all_bytes_ok && !bids.empty()) {
                    out.insert(out.end(), bids.begin(), bids.end());
                    prev_unk = false;
                } else if (!prev_unk) {
                    out.push_back(unk_id);
                    prev_unk = true;
                }
            }
        }
    }
};

MedGemmaTokenizer::MedGemmaTokenizer() : impl_(std::make_unique<Impl>()) {}
MedGemmaTokenizer::~MedGemmaTokenizer() = default;
MedGemmaTokenizer::MedGemmaTokenizer(MedGemmaTokenizer&&) noexcept = default;
MedGemmaTokenizer& MedGemmaTokenizer::operator=(MedGemmaTokenizer&&) noexcept = default;

bool MedGemmaTokenizer::loaded() const noexcept { return impl_ && impl_->is_loaded; }

void MedGemmaTokenizer::load(const std::string& path) {
    const JsonValue root = JsonParser::parse_file(path);
    const auto& model = root.at("model");
    const auto& vobj = model.at("vocab").obj_val;

    int max_id = 0;
    for (const auto& kv : vobj) {
        const int id = int(kv.second.as_int());
        if (id > max_id) max_id = id;
    }
    if (root.has("added_tokens")) {
        for (const auto& at : root.at("added_tokens").arr_val) {
            const int id = int(at.at("id").as_int());
            if (id > max_id) max_id = id;
        }
    }

    impl_->vocab_sz = max_id + 1;
    impl_->id_to_tok.assign(size_t(impl_->vocab_sz), "");
    impl_->id_is_special.assign(size_t(impl_->vocab_sz), 0u);
    impl_->vocab.clear();
    impl_->vocab.reserve(vobj.size() + 4096u);

    for (const auto& kv : vobj) {
        const int32_t id = int32_t(kv.second.as_int());
        impl_->vocab.emplace(kv.first, id);
        if (id >= 0 && id < impl_->vocab_sz) impl_->id_to_tok[size_t(id)] = kv.first;
    }
    if (model.has("unk_token") && model.at("unk_token").is_string()) {
        auto it = impl_->vocab.find(model.at("unk_token").as_string());
        if (it != impl_->vocab.end()) impl_->unk_id = it->second;
    }

    if (root.has("added_tokens")) {
        for (const auto& at : root.at("added_tokens").arr_val) {
            const int32_t id = int32_t(at.at("id").as_int());
            const std::string& content = at.at("content").as_string();
            const bool special = at.has("special") && at.at("special").as_bool();
            const bool normalized = at.has("normalized") && at.at("normalized").as_bool();
            if (id >= 0 && id < impl_->vocab_sz) {
                impl_->id_to_tok[size_t(id)] = content;
                impl_->id_is_special[size_t(id)] = special ? 1u : 0u;
            }
            impl_->vocab[content] = id;
            if (normalized && !special) {
                const std::string norm_content = normalize_metaspace(content, 0, content.size());
                impl_->trie_norm.insert(norm_content, id);
            } else {
                impl_->trie_non_norm.insert(content, id);
            }
        }
    }

    impl_->merge_rank.clear();
    if (model.has("merges")) {
        const auto& merges = model.at("merges").arr_val;
        impl_->merge_rank.reserve(merges.size() + 1024u);
        std::string key;
        for (size_t r = 0; r < merges.size(); ++r) {
            const auto& m = merges[r];
            key.clear();
            if (m.is_array() && m.arr_val.size() == 2) {
                key += m.arr_val[0].as_string();
                key.push_back('\x01');
                key += m.arr_val[1].as_string();
            } else if (m.is_string()) {
                const std::string& s = m.as_string();
                const size_t sp = s.find(' ');
                if (sp == std::string::npos) continue;
                key.append(s, 0, sp);
                key.push_back('\x01');
                key.append(s, sp + 1, s.size() - sp - 1);
            } else {
                continue;
            }
            impl_->merge_rank.emplace(key, int32_t(r));
        }
    }
    impl_->is_loaded = true;
    impl_->rep_exempt.assign(static_cast<size_t>(impl_->vocab_sz), 0u);
    for (int32_t id = 0; id < impl_->vocab_sz; ++id) {
        if (is_gemma4_control_token(id) || impl_->id_is_special[size_t(id)] != 0u) {
            impl_->rep_exempt[size_t(id)] = 1u;
            continue;
        }
        const std::string dec = decode_token(id, false);
        for (unsigned char ch : dec) {
            if (ch == '\n' || ch == '\r' || (ch >= '0' && ch <= '9') ||
                ch == '{' || ch == '}' || ch == '[' || ch == ']' ||
                ch == ':' || ch == ',' || ch == '"') {
                impl_->rep_exempt[size_t(id)] = 1u;
                break;
            }
        }
    }
}

std::vector<int32_t> MedGemmaTokenizer::encode(const std::string& text) const {
    if (!loaded()) throw std::runtime_error("MedGemmaTokenizer: not loaded");
    std::vector<int32_t> out;
    out.reserve(text.size() / 3u + 16u);

    std::vector<LeftmostLongestTrie::SplitPiece> stage1;
    std::vector<LeftmostLongestTrie::SplitPiece> stage2;
    impl_->trie_non_norm.split(text, stage1);

    for (const auto& p1 : stage1) {
        if (p1.is_tok) {
            out.push_back(p1.tok_id);
            continue;
        }
        const std::string norm = normalize_metaspace(text, p1.beg, p1.end);
        impl_->trie_norm.split(norm, stage2);
        for (const auto& p2 : stage2) {
            if (p2.is_tok) {
                out.push_back(p2.tok_id);
            } else {
                // Split ONLY at isolated '\n' (proven 0 mixed newline+other merges in Gemma 4 tokenizer.json);
                // never split arbitrarily at byte offsets (which bisects multi-byte UTF-8 / metaspace ▁).
                size_t cur = p2.beg;
                while (cur < p2.end) {
                    size_t nxt = p2.end;
                    for (size_t pos = cur; pos < p2.end; ++pos) {
                        if (norm[pos] == '\n') {
                            const bool prev_nl = (pos > cur && norm[pos - 1u] == '\n');
                            const bool next_nl = (pos + 1u < p2.end && norm[pos + 1u] == '\n');
                            if (!prev_nl && !next_nl && (pos + 1u - cur) >= 128u) {
                                nxt = pos + 1u;
                                break;
                            }
                        }
                    }
                    impl_->bpe_encode_segment(norm, cur, nxt, out);
                    cur = nxt;
                }
            }
        }
    }
    return out;
}

std::string MedGemmaTokenizer::decode_token(int32_t id, bool skip_special_tokens) const {
    if (!loaded() || id < 0 || id >= impl_->vocab_sz) return "";
    if (skip_special_tokens && impl_->id_is_special[size_t(id)]) return "";
    const std::string& piece = impl_->id_to_tok[size_t(id)];
    const int bv = parse_byte_token(piece);
    if (bv >= 0) return std::string(1, char(uint8_t(bv)));
    std::string out;
    out.reserve(piece.size());
    for (size_t i = 0; i < piece.size();) {
        if (i + 3 <= piece.size() && std::memcmp(piece.data() + i, kMetaspace, 3) == 0) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(piece[i++]);
        }
    }
    return out;
}

std::string MedGemmaTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    std::string out;
    out.reserve(ids.size() * 6u);
    for (int32_t id : ids) out += decode_token(id, skip_special_tokens);
    return out;
}

int32_t MedGemmaTokenizer::token_to_id(const std::string& tok) const noexcept {
    if (!loaded()) return -1;
    auto it = impl_->vocab.find(tok);
    return (it != impl_->vocab.end()) ? it->second : -1;
}

const std::string& MedGemmaTokenizer::id_to_piece(int32_t id) const {
    static const std::string kEmpty;
    if (!loaded() || id < 0 || id >= impl_->vocab_sz) return kEmpty;
    return impl_->id_to_tok[size_t(id)];
}

bool MedGemmaTokenizer::is_special_id(int32_t id) const noexcept {
    if (!loaded() || id < 0 || id >= impl_->vocab_sz) return false;
    return impl_->id_is_special[size_t(id)] != 0u;
}

const std::vector<uint8_t>& MedGemmaTokenizer::rep_exempt_mask() const noexcept {
    static const std::vector<uint8_t> kEmpty;
    return loaded() ? impl_->rep_exempt : kEmpty;
}

int MedGemmaTokenizer::vocab_size() const noexcept {
    return loaded() ? impl_->vocab_sz : 0;
}

static std::string format_gemma4_arg(const JsonValue& v, bool escape_keys) {
    if (v.is_null()) return "null";
    if (v.is_string()) return "<|\"|>" + v.as_string() + "<|\"|>";
    if (v.is_bool()) return v.as_bool() ? "true" : "false";
    if (v.is_object()) {
        std::string s = "{";
        bool first = true;
        for (const auto& kv : v.obj_val) {
            if (!first) s += ",";
            first = false;
            if (escape_keys) s += "<|\"|>" + kv.first + "<|\"|>";
            else s += kv.first;
            s += ":" + format_gemma4_arg(kv.second, escape_keys);
        }
        s += "}";
        return s;
    }
    if (v.is_array()) {
        std::string s = "[";
        for (size_t i = 0; i < v.arr_val.size(); ++i) {
            if (i > 0) s += ",";
            s += format_gemma4_arg(v.arr_val[i], escape_keys);
        }
        s += "]";
        return s;
    }
    return v.dumps_compact();
}

static std::string to_upper_ascii(const std::string& in) {
    std::string out = in;
    for (char& ch : out) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    return out;
}

static std::string format_gemma4_parameters(const JsonValue& v) {
    if (!v.is_object()) return format_gemma4_arg(v, false);
    std::string s = "{";
    bool first = true;
    auto add_field = [&](const std::string& k, const std::string& val) {
        if (!first) s += ",";
        first = false;
        s += k + ":" + val;
    };
    if (v.has("description") && v.get("description").is_string()) {
        add_field("description", format_gemma4_arg(v.get("description"), false));
    }
    if (v.has("enum") && v.get("enum").is_array()) {
        add_field("enum", format_gemma4_arg(v.get("enum"), false));
    }
    if (v.has("items") && v.get("items").is_object()) {
        add_field("items", format_gemma4_parameters(v.get("items")));
    }
    if (v.has("nullable") && v.get("nullable").is_bool()) {
        add_field("nullable", v.get("nullable").as_bool() ? "true" : "false");
    }
    if (v.has("properties") && v.get("properties").is_object()) {
        std::string ps = "{";
        bool pfirst = true;
        for (const auto& kv : v.get("properties").obj_val) {
            if (!pfirst) ps += ",";
            pfirst = false;
            ps += kv.first + ":" + format_gemma4_parameters(kv.second);
        }
        ps += "}";
        add_field("properties", ps);
    }
    if (v.has("required") && v.get("required").is_array()) {
        add_field("required", format_gemma4_arg(v.get("required"), false));
    }
    if (v.has("type") && v.get("type").is_string()) {
        add_field("type", "<|\"|>" + to_upper_ascii(v.get("type").as_string()) + "<|\"|>");
    }
    s += "}";
    return s;
}

static std::string format_gemma4_declaration(const JsonValue& tool) {
    const JsonValue& fn = tool.has("function") ? tool.get("function") : tool;
    const std::string name = fn.get("name").as_str("unknown");
    const std::string desc = fn.get("description").as_str("");
    std::string out = "declaration:" + name + "{description:<|\"|>" + desc + "<|\"|>";
    if (fn.has("parameters") && fn.get("parameters").is_object()) {
        out += ",parameters:" + format_gemma4_parameters(fn.get("parameters"));
    }
    if (fn.has("response") && fn.get("response").is_object()) {
        out += ",response:" + format_gemma4_parameters(fn.get("response"));
    }
    out += "}";
    return out;
}

std::string Gemma4StreamParser::parse_gemma4_args_to_json(const std::string& raw_obj) {
    // Convert Gemma4 tool syntax {<|"|>k<|"|> / k:<|"|>v<|"|>, ...} into valid JSON
    std::string s = trim_copy(raw_obj);
    if (s.empty() || s.front() != '{') return "{}";
    std::string out;
    out.reserve(s.size() + 32u);
    size_t i = 0;
    const size_t n = s.size();
    std::vector<char> cstack;
    bool expect_ident_key = false;
    while (i < n) {
        if (i + 5 <= n && s.compare(i, 5, "<|\"|>") == 0) {
            i += 5;
            size_t end = s.find("<|\"|>", i);
            std::string inner = (end == std::string::npos) ? s.substr(i) : s.substr(i, end - i);
            out.push_back('"');
            for (char ch : inner) {
                if (ch == '"' || ch == '\\') out.push_back('\\');
                else if (ch == '\n') { out += "\\n"; continue; }
                else if (ch == '\r') { out += "\\r"; continue; }
                else if (ch == '\t') { out += "\\t"; continue; }
                out.push_back(ch);
            }
            out.push_back('"');
            i = (end == std::string::npos) ? n : (end + 5);
            expect_ident_key = false;
            continue;
        }
        char ch = s[i];
        if (ch == '{') {
            cstack.push_back('{');
            out.push_back(ch);
            ++i;
            expect_ident_key = true;
            continue;
        }
        if (ch == '[') {
            cstack.push_back('[');
            out.push_back(ch);
            ++i;
            expect_ident_key = false;
            continue;
        }
        if (ch == '}' || ch == ']') {
            if (!cstack.empty()) cstack.pop_back();
            out.push_back(ch);
            ++i;
            expect_ident_key = false;
            continue;
        }
        if (ch == ',') {
            out.push_back(ch);
            ++i;
            expect_ident_key = (!cstack.empty() && cstack.back() == '{');
            continue;
        }
        if (expect_ident_key) {
            while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
            if (i < n && s[i] != '}' && s[i] != '"' && s.compare(i, 5, "<|\"|>") != 0) {
                size_t kstart = i;
                while (i < n && s[i] != ':' && s[i] != '}' && s[i] != ',') ++i;
                std::string k = trim_copy(s.substr(kstart, i - kstart));
                if (!k.empty()) {
                    out.push_back('"');
                    out += k;
                    out.push_back('"');
                }
                expect_ident_key = false;
                continue;
            }
            expect_ident_key = false;
        }
        out.push_back(ch);
        ++i;
    }
    return out;
}

Gemma4Delta Gemma4StreamParser::feed(const std::string& piece, int32_t token_id) {
    Gemma4Delta d;
    if (token_id == 100) { // <|channel>
        pending_ += "<|channel>";
    } else if (token_id == 101) { // <channel|>
        pending_ += "<channel|>";
    } else if (token_id == 48) { // <|tool_call>
        pending_ += "<|tool_call>";
    } else if (token_id == 49) { // <tool_call|>
        pending_ += "<tool_call|>";
    } else if (token_id == 106 || token_id == 1 || token_id == 50) {
        return d;
    } else {
        pending_ += piece;
    }

    auto emit_utf8_safe = [&](std::string& dst, const std::string& txt, bool thought_mode) {
        if (txt.empty()) return;
        std::string combined;
        if (!utf8_tail_.empty()) {
            if (utf8_tail_thought_ == thought_mode) {
                combined.swap(utf8_tail_);
            } else {
                if (utf8_tail_thought_) d.reasoning_delta += utf8_tail_;
                else d.content_delta += utf8_tail_;
                utf8_tail_.clear();
            }
        }
        combined += txt;

        size_t safe_end = combined.size();
        size_t back = 0;
        while (back < combined.size() && back < 3u &&
               (static_cast<unsigned char>(combined[combined.size() - 1u - back]) & 0xC0u) == 0x80u) {
            ++back;
        }
        if (combined.size() > back) {
            const size_t lead_pos = combined.size() - 1u - back;
            const unsigned char lead = static_cast<unsigned char>(combined[lead_pos]);
            size_t need = 1u;
            if ((lead & 0xE0u) == 0xC0u) need = 2u;
            else if ((lead & 0xF0u) == 0xE0u) need = 3u;
            else if ((lead & 0xF8u) == 0xF0u) need = 4u;
            else if ((lead & 0xC0u) == 0x80u) need = 1u; // orphan continuation, flush
            const size_t avail = back + 1u;
            if (need > 1u && avail < need) {
                safe_end = lead_pos;
                utf8_tail_.assign(combined, lead_pos, combined.size() - lead_pos);
                utf8_tail_thought_ = thought_mode;
            }
        }
        if (safe_end > 0u) {
            dst.append(combined, 0u, safe_end);
        }
    };

    auto flush_text = [&](const std::string& txt) {
        if (txt.empty()) return;
        if (in_tool_call_) {
            tool_buf_ += txt;
        } else if (in_thought_) {
            emit_utf8_safe(d.reasoning_delta, txt, true);
        } else {
            emit_utf8_safe(d.content_delta, txt, false);
        }
    };

    static const std::string kChanThoughtNl = "<|channel>thought\n";
    static const std::string kChanThought   = "<|channel>thought";
    static const std::string kChanBare      = "<|channel>";
    const std::vector<std::string> tags = {
        kChanThoughtNl, "<channel|>",
        "<|tool_call>", "<tool_call|>", "<turn|>"
    };
    while (!pending_.empty()) {
        size_t best_pos = std::string::npos;
        std::string best_tag;
        for (const auto& t : tags) {
            size_t p = pending_.find(t);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos ||
                (p == best_pos && t.size() > best_tag.size()))) {
                best_pos = p;
                best_tag = t;
            }
        }
        if (best_pos == std::string::npos) {
            // If <|channel> is already complete in pending_, decide whether to hold for "thought\n"
            // or strip immediately if it already diverged.
            size_t ch_pos = pending_.find(kChanBare);
            if (ch_pos != std::string::npos) {
                const size_t rem = pending_.size() - ch_pos;
                if (rem < kChanThoughtNl.size() &&
                    kChanThoughtNl.compare(0, rem, pending_, ch_pos, rem) == 0) {
                    if (ch_pos > 0u) {
                        flush_text(pending_.substr(0u, ch_pos));
                        pending_.erase(0u, ch_pos);
                    }
                    break;
                }
                best_pos = ch_pos;
                if (rem >= kChanThought.size() &&
                    pending_.compare(ch_pos, kChanThought.size(), kChanThought) == 0) {
                    best_tag = kChanThought;
                } else {
                    best_tag = kChanBare;
                }
            }
        }
        if (best_pos == std::string::npos) {
            // Check for partial tag suffix starting with '<'
            size_t lt = pending_.rfind('<');
            if (lt != std::string::npos && pending_.size() - lt < 20u) {
                bool could_match = false;
                std::string tail = pending_.substr(lt);
                for (const auto& t : tags) {
                    if (t.rfind(tail, 0) == 0) { could_match = true; break; }
                }
                if (could_match) {
                    flush_text(pending_.substr(0, lt));
                    pending_.erase(0, lt);
                    break;
                }
            }
            flush_text(pending_);
            pending_.clear();
            break;
        }
        if (best_pos > 0) {
            flush_text(pending_.substr(0, best_pos));
        }
        pending_.erase(0, best_pos + best_tag.size());
        if (best_tag.rfind("<|channel>", 0) == 0) {
            in_thought_ = true;
        } else if (best_tag == "<channel|>") {
            in_thought_ = false;
        } else if (best_tag == "<|tool_call>") {
            in_tool_call_ = true;
            tool_buf_.clear();
        } else if (best_tag == "<tool_call|>") {
            in_tool_call_ = false;
            std::string tb = trim_copy(tool_buf_);
            tool_buf_.clear();
            if (tb.rfind("call:", 0) == 0) tb.erase(0, 5);
            size_t brace = tb.find('{');
            std::string name = (brace == std::string::npos) ? tb : trim_copy(tb.substr(0, brace));
            std::string args = (brace == std::string::npos) ? "{}" : parse_gemma4_args_to_json(tb.substr(brace));
            Gemma4ParsedToolCall tc;
            tc.id = "call_mg2_" + std::to_string(++tool_counter_);
            tc.name = std::move(name);
            tc.arguments_json = std::move(args);
            d.tool_calls_delta.push_back(std::move(tc));
        } else if (best_tag == "<turn|>") {
            in_thought_ = false;
            in_tool_call_ = false;
        }
    }
    return d;
}

Gemma4Delta Gemma4StreamParser::finish() {
    Gemma4Delta d;
    if (!utf8_tail_.empty()) {
        if (utf8_tail_thought_) d.reasoning_delta += utf8_tail_;
        else d.content_delta += utf8_tail_;
        utf8_tail_.clear();
    }
    if (!pending_.empty()) {
        if (pending_ == "<|channel>thought" || pending_ == "<|channel>") {
            in_thought_ = true;
        } else if (in_tool_call_) {
            tool_buf_ += pending_;
        } else if (in_thought_) {
            d.reasoning_delta += pending_;
        } else {
            d.content_delta += pending_;
        }
        pending_.clear();
    }
    return d;
}

std::vector<PromptSegment> MedGemmaTokenizer::render_chat_segments(const JsonValue& messages,
                                                                   const JsonValue* tools,
                                                                   bool add_generation_prompt,
                                                                   bool enable_thinking) {
    if (!messages.is_array() || messages.arr_val.empty()) {
        throw std::runtime_error("messages must be a non-empty array");
    }

    std::vector<PromptSegment> segs;
    auto push_text = [&](const std::string& t) {
        if (t.empty()) return;
        if (!segs.empty() && segs.back().kind == PromptSegment::Kind::Text) {
            segs.back().text += t;
        } else {
            segs.push_back({PromptSegment::Kind::Text, t, -1});
        }
    };

    push_text("<bos>");

    size_t start_idx = 0;
    bool has_sys_msg = messages.arr_val[0].is_object() &&
                       (messages.arr_val[0].get("role").as_str() == "system" ||
                        messages.arr_val[0].get("role").as_str() == "developer");
    bool has_tools = (tools && tools->is_array() && !tools->arr_val.empty());

    if (enable_thinking || has_tools || has_sys_msg) {
        push_text("<|turn>system\n");
        if (enable_thinking) push_text("<|think|>\n");
        if (has_sys_msg) {
            const auto& c = messages.arr_val[0].get("content");
            if (c.is_string()) {
                push_text(trim_copy(c.as_string()));
            } else if (c.is_array()) {
                for (const auto& item : c.arr_val) {
                    if (item.is_object() && item.has("text")) {
                        push_text(trim_copy(item.get("text").as_str()) + " ");
                    }
                }
            }
            start_idx = 1;
        }
        if (has_tools) {
            for (const auto& t : tools->arr_val) {
                push_text("<|tool>" + format_gemma4_declaration(t) + "<tool|>");
            }
        }
        push_text("<turn|>\n");
    }

    auto strip_thought_tags = [](const std::string& raw) -> std::string {
        const std::string open = "<|channel>thought\n";
        const std::string close = "<channel|>";
        std::string s = raw;
        while (true) {
            size_t p = s.find(open);
            if (p == std::string::npos) break;
            size_t e = s.find(close, p + open.size());
            if (e == std::string::npos) {
                s.erase(p);
                break;
            }
            s.erase(p, (e + close.size()) - p);
        }
        return trim_copy(s);
    };

    size_t last_user_idx = 0;
    for (size_t i = start_idx; i < messages.arr_val.size(); ++i) {
        if (messages.arr_val[i].is_object() && messages.arr_val[i].get("role").as_str() == "user") {
            last_user_idx = i;
        }
    }

    int img_counter = 0;
    std::string prev_non_tool_role;
    std::string prev_message_type = has_tools ? "tool" : "";
    for (size_t i = start_idx; i < messages.arr_val.size(); ++i) {
        const auto& m = messages.arr_val[i];
        if (!m.is_object()) continue;
        const std::string raw_role = m.get("role").as_str("user");
        if (raw_role == "tool") continue;
        prev_message_type.clear();
        const std::string role = (raw_role == "assistant") ? "model" : raw_role;
        const bool continue_same_model_turn = (role == "model" && prev_non_tool_role == "assistant");
        if (!continue_same_model_turn) {
            push_text("<|turn>" + role + "\n");
        }

        const JsonValue& rval = m.has("reasoning") ? m.get("reasoning") : m.get("reasoning_content");
        if (i > last_user_idx && rval.is_string() && !rval.as_string().empty()) {
            push_text("<|channel>thought\n" + rval.as_string() + "\n<channel|>");
        }

        std::unordered_map<std::string, std::string> tc_id_to_name;
        bool has_tc = (m.has("tool_calls") && m.get("tool_calls").is_array() && !m.get("tool_calls").arr_val.empty());
        if (has_tc) {
            for (const auto& tc : m.get("tool_calls").arr_val) {
                const JsonValue& fn = tc.has("function") ? tc.get("function") : tc;
                const std::string fname = fn.get("name").as_str("unknown");
                if (tc.has("id") && tc.get("id").is_string()) {
                    tc_id_to_name[tc.get("id").as_string()] = fname;
                }
                std::string arg_str = "{}";
                if (fn.has("arguments")) {
                    if (fn.get("arguments").is_object()) {
                        arg_str = format_gemma4_arg(fn.get("arguments"), false);
                    } else if (fn.get("arguments").is_string()) {
                        try {
                            JsonValue parsed = JsonParser::parse(fn.get("arguments").as_string());
                            arg_str = format_gemma4_arg(parsed, false);
                        } catch (...) {
                            arg_str = "{}";
                        }
                    }
                }
                push_text("<|tool_call>call:" + fname + arg_str + "<tool_call|>");
            }
            prev_message_type = "tool_call";
        }

        bool tr_out_flag = false;
        if (has_tc) {
            for (size_t k = i + 1; k < messages.arr_val.size(); ++k) {
                const auto& fm = messages.arr_val[k];
                if (!fm.is_object() || fm.get("role").as_str() != "tool") break;
                std::string tname = fm.get("name").as_str("");
                if (tname.empty() && fm.has("tool_call_id") && fm.get("tool_call_id").is_string()) {
                    auto it = tc_id_to_name.find(fm.get("tool_call_id").as_string());
                    if (it != tc_id_to_name.end()) tname = it->second;
                }
                if (tname.empty()) tname = "unknown";
                std::string resp_payload;
                if (fm.has("content")) {
                    const auto& rc = fm.get("content");
                    if (rc.is_string()) {
                        resp_payload = "{value:<|\"|>" + rc.as_string() + "<|\"|>}";
                    } else if (rc.is_object()) {
                        resp_payload = format_gemma4_arg(rc, false);
                    } else if (rc.is_array()) {
                        std::string txt;
                        for (const auto& item : rc.arr_val) {
                            if (item.is_object() && item.get("type").as_str("text") == "text" && item.has("text")) {
                                txt += item.get("text").as_str();
                            } else if (item.is_string()) {
                                txt += item.as_string();
                            }
                        }
                        resp_payload = "{value:<|\"|>" + txt + "<|\"|>}";
                    } else {
                        resp_payload = "{value:" + format_gemma4_arg(rc, false) + "}";
                    }
                } else {
                    resp_payload = "{value:<|\"|><|\"|>}";
                }
                push_text("<|tool_response>response:" + tname + resp_payload + "<tool_response|>");
                if (fm.has("content") && fm.get("content").is_array()) {
                    for (const auto& item : fm.get("content").arr_val) {
                        if (!item.is_object()) continue;
                        const std::string typ = item.get("type").as_str();
                        if (typ == "image_url" || typ == "image") {
                            segs.push_back({PromptSegment::Kind::ImagePlaceholder, "", img_counter++});
                        }
                    }
                }
                tr_out_flag = true;
                prev_message_type = "tool_response";
            }
        }

        bool has_content = false;
        if (m.has("content")) {
            const auto& c = m.get("content");
            if (c.is_string()) {
                const std::string clean = (role == "model") ? strip_thought_tags(c.as_string()) : trim_copy(c.as_string());
                if (!clean.empty()) {
                    push_text(clean);
                    has_content = true;
                }
            } else if (c.is_array()) {
                // Gemma 4 canonical multimodal convention: emit all image tokens BEFORE text in the turn
                for (const auto& item : c.arr_val) {
                    if (!item.is_object()) continue;
                    const std::string typ = item.get("type").as_str();
                    if (typ == "image_url" || typ == "image") {
                        segs.push_back({PromptSegment::Kind::ImagePlaceholder, "", img_counter++});
                        has_content = true;
                    }
                }
                for (const auto& item : c.arr_val) {
                    if (!item.is_object()) continue;
                    const std::string typ = item.get("type").as_str();
                    if (typ == "text") {
                        const std::string clean = (role == "model") ? strip_thought_tags(item.get("text").as_str()) : trim_copy(item.get("text").as_str());
                        if (!clean.empty()) {
                            push_text(clean);
                            has_content = true;
                        }
                    }
                }
            }
        }

        bool next_nt_found = false;
        std::string next_nt_role;
        for (size_t j = i + 1; j < messages.arr_val.size(); ++j) {
            const auto& nm = messages.arr_val[j];
            if (!nm.is_object()) continue;
            const std::string nr = nm.get("role").as_str();
            if (nr != "tool") {
                next_nt_role = nr;
                next_nt_found = true;
                break;
            }
        }
        const bool continues_into_next = (role == "model" && next_nt_role == "assistant" && (!has_tc || tr_out_flag));
        if (prev_message_type == "tool_call" && !tr_out_flag) {
            push_text("<|tool_response>");
        } else if (continues_into_next) {
            // Stay inside same <|turn>model turn across assistant->assistant continuation
        } else if (!(tr_out_flag && !has_content && !next_nt_found)) {
            push_text("<turn|>\n");
        }
        prev_non_tool_role = raw_role;
    }

    if (add_generation_prompt) {
        if (prev_message_type != "tool_response" && prev_message_type != "tool_call") {
            push_text("<|turn>model\n");
            if (!enable_thinking) {
                push_text("<|channel>thought\n<channel|>");
            }
        } else if (prev_message_type == "tool_response" && enable_thinking) {
            push_text("<|channel>thought\n");
        }
    }
    return segs;
}

std::vector<int32_t> MedGemmaTokenizer::encode_chat_segments(const std::vector<PromptSegment>& segs,
                                                             const ModelSpec& spec,
                                                             std::vector<int>* out_image_token_starts,
                                                             const std::vector<int>* per_image_soft_tokens) const {
    std::vector<int32_t> ids;
    if (out_image_token_starts) out_image_token_starts->clear();

    for (const auto& s : segs) {
        if (s.kind == PromptSegment::Kind::Text) {
            auto part = encode(s.text);
            ids.insert(ids.end(), part.begin(), part.end());
        } else {
            int n_soft = spec.mm_tokens_per_image;
            if (per_image_soft_tokens && s.image_index >= 0 &&
                size_t(s.image_index) < per_image_soft_tokens->size()) {
                n_soft = (*per_image_soft_tokens)[size_t(s.image_index)];
            }
            // Exact Gemma 4 multimodal expansion: <|image>(255999) + n_soft * <|image|>(258880) + <image|>(258882)
            ids.push_back(spec.boi_token_id);
            if (out_image_token_starts) out_image_token_starts->push_back(int(ids.size()));
            ids.insert(ids.end(), size_t(n_soft), spec.image_token_id);
            ids.push_back(spec.eoi_token_id);
        }
    }
    return ids;
}

} // namespace medgemma
