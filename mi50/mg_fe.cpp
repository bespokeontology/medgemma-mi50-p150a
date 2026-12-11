// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 HTTP/1.1 + SSE Inference Frontend for MedGemma 2 (:8059).
// Supports google/medgemma-2-26b-a4b-it & google/medgemma-2-e4b-it with Gemma 4 vision encoding
// across 3x MI50 (TP=3) and 2x Blackhole P150A (--hifi4) backends.

#include "mg_chat_prefix_cache.hpp"
#include "mg_config.hpp"
#include "mg_json.hpp"
#include "mg_live_progress.hpp"
#include "mg_mi50_runtime.hpp"
#include "mg_p150_client.hpp"
#include "mg_safetensors.hpp"
#include "mg_sse_keepalive.hpp"
#include "mg_tokenizer.hpp"
#include "mg_vit.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::atomic<bool> g_shutdown{false};

void handle_sigint(int) {
    g_shutdown.store(true);
}

enum class BackendMode { Auto, Mi50, P150 };

struct ServerOptions {
    int port = 8059;
    std::string host = "127.0.0.1";
    BackendMode mode = BackendMode::Auto;
    std::string precision = "bf16";
    std::string default_model = "google/medgemma-2-26b-a4b-it";
    std::string upstream_26b  = "/bulk/uveitis-triad-20261203/models/medgemma-2-26B-A4B-it";
    std::string upstream_e4b  = "/bulk/uveitis-triad-20261203/models/medgemma-2-E4B-it";
    std::string shm_name = "/medgemma2_p150_ipc";
    std::vector<int> gpus = {0, 1, 2};
    int max_context = 131072;
    int vit_gpu = 0;
    bool lazy_init = false;
};

bool parse_strict_int(const std::string& s, int& out) {
    if (s.empty()) return false;
    char* endp = nullptr;
    errno = 0;
    long v = std::strtol(s.c_str(), &endp, 10);
    if (errno != 0 || endp == s.c_str() || *endp != '\0') return false;
    if (v < -2147483647L || v > 2147483647L) return false;
    out = static_cast<int>(v);
    return true;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

std::string json_error_body(const std::string& msg, const std::string& type = "invalid_request_error") {
    medgemma::JsonValue err_obj = medgemma::JsonValue::make_object();
    err_obj.set("message", medgemma::JsonValue::make_string(msg));
    err_obj.set("type", medgemma::JsonValue::make_string(type));
    medgemma::JsonValue root = medgemma::JsonValue::make_object();
    root.set("error", std::move(err_obj));
    return root.dumps_compact();
}

void send_http_json(int fd, int status_code, const std::string& status_text, const std::string& body) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n";
    // Opt-in regulated deployment flag (--ca-statutory-headers / BESPOKE_CA_STATUTORY_HEADERS=1):
    // California AB 3030 (HSC 1339.75), AB 489, SB 1120 (HSC 1367.01) & Bus. & Prof. 17940 / SB 243 signaling
    if (medgemma::SseKeepaliveController::ca_statutory_headers_flag()) {
        hdr << "X-CA-NonHuman-Automated-System: true\r\n"
            << "X-CA-AB489-Licensed-Practitioner: false\r\n"
            << "X-CA-AB3030-Human-Review-Required: true\r\n"
            << "X-CA-SB1120-Autonomous-Denial-Prohibited: true\r\n";
    }
    hdr << "Connection: close\r\n\r\n";
    std::string h = hdr.str();
    if (send_str(fd, h)) {
        send_str(fd, body);
    }
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

bool read_http_request(int fd, HttpRequest& req, std::string& err) {
    constexpr size_t kMaxBodyBytes = 64u * 1024u * 1024u;
    std::string buf;
    char tmp[8192];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            err = "socket recv error";
            return false;
        }
        if (n == 0) {
            err = "client disconnected before request complete";
            return false;
        }
        buf.append(tmp, static_cast<size_t>(n));
        if (buf.size() > 1024u * 1024u && buf.find("\r\n\r\n") == std::string::npos) {
            err = "HTTP headers exceed 1 MiB limit";
            return false;
        }
        hdr_end = buf.find("\r\n\r\n");
    }

    std::string head = buf.substr(0, hdr_end);
    size_t line_end = head.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? head : head.substr(0, line_end);

    std::istringstream rls(req_line);
    std::string version;
    if (!(rls >> req.method >> req.path >> version)) {
        err = "malformed HTTP request line";
        return false;
    }
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    size_t pos = (line_end == std::string::npos) ? head.size() : (line_end + 2);
    while (pos < head.size()) {
        size_t next = head.find("\r\n", pos);
        std::string line = (next == std::string::npos) ? head.substr(pos) : head.substr(pos, next - pos);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = to_lower_ascii(line.substr(0, colon));
            std::string v = line.substr(colon + 1);
            size_t first = v.find_first_not_of(" \t");
            v = (first == std::string::npos) ? "" : v.substr(first);
            if (k == "content-length") {
                unsigned long cl = std::strtoul(v.c_str(), nullptr, 10);
                if (cl > kMaxBodyBytes) {
                    err = "Content-Length exceeds 64 MiB limit";
                    return false;
                }
                content_length = static_cast<size_t>(cl);
            }
        }
        if (next == std::string::npos) break;
        pos = next + 2;
    }

    req.body = buf.substr(hdr_end + 4);
    while (req.body.size() < content_length) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            err = "socket recv body error";
            return false;
        }
        if (n == 0) {
            err = "unexpected EOF in HTTP body";
            return false;
        }
        req.body.append(tmp, static_cast<size_t>(n));
    }
    if (req.body.size() > content_length) {
        req.body.resize(content_length);
    }
    return true;
}

std::vector<std::string> extract_message_image_urls(const medgemma::JsonValue& messages) {
    std::vector<std::string> urls;
    if (!messages.is_array()) return urls;
    size_t start_idx = 0;
    if (!messages.arr_val.empty() && messages.arr_val[0].is_object()) {
        const std::string r0 = messages.arr_val[0].get("role").as_str();
        if (r0 == "system" || r0 == "developer") start_idx = 1;
    }
    for (size_t i = start_idx; i < messages.arr_val.size(); ++i) {
        const auto& m = messages.arr_val[i];
        if (!m.is_object() || !m.has("content")) continue;
        const auto& c = m.get("content");
        if (!c.is_array()) continue;
        for (const auto& item : c.arr_val) {
            if (!item.is_object()) continue;
            const std::string typ = item.get("type").as_str();
            if (typ == "image_url") {
                const auto& iu = item.get("image_url");
                if (iu.is_object()) urls.push_back(iu.get("url").as_str());
                else if (iu.is_string()) urls.push_back(iu.as_str());
                else urls.emplace_back("");
            } else if (typ == "image") {
                if (item.has("image_url")) {
                    const auto& iu = item.get("image_url");
                    urls.push_back(iu.is_object() ? iu.get("url").as_str() : iu.as_str());
                } else {
                    urls.push_back(item.get("url").as_str());
                }
            }
        }
    }
    return urls;
}

medgemma::JsonValue build_tool_calls_json(const std::vector<medgemma::Gemma4ParsedToolCall>& tcs, int start_idx) {
    medgemma::JsonValue arr = medgemma::JsonValue::make_array();
    for (size_t i = 0; i < tcs.size(); ++i) {
        medgemma::JsonValue fn = medgemma::JsonValue::make_object();
        fn.set("name", tcs[i].name);
        fn.set("arguments", tcs[i].arguments_json);

        medgemma::JsonValue obj = medgemma::JsonValue::make_object();
        obj.set("index", static_cast<int64_t>(start_idx + static_cast<int>(i)));
        obj.set("id", tcs[i].id);
        obj.set("type", std::string("function"));
        obj.set("function", std::move(fn));
        arr.push(std::move(obj));
    }
    return arr;
}

class FrontendEngine {
public:
    explicit FrontendEngine(ServerOptions opts) : opts_(std::move(opts)) {}

    bool init(std::string& err) {
        auto try_load_tok = [&](const std::string& dir, medgemma::MedGemmaTokenizer& tok) {
            std::string tpath = dir + "/tokenizer.json";
            if (!std::filesystem::exists(tpath)) return;
            try {
                tok.load(tpath);
            } catch (const std::exception& e) {
                std::cerr << "[medgemma2_fe] warning: tokenizer load failed for " << tpath << ": " << e.what() << "\n";
            }
        };
        try_load_tok(opts_.upstream_26b, tok_26b_);
        try_load_tok(opts_.upstream_e4b, tok_e4b_);

        if (opts_.lazy_init) {
            return true;
        }

        medgemma::ModelVariant target_var = medgemma::ModelVariant::MedGemma2_26B_A4B;
        if (!resolve_variant(opts_.default_model, target_var)) {
            err = "unknown default model: " + opts_.default_model;
            return false;
        }
        std::string model_dir = (target_var == medgemma::ModelVariant::MedGemma2_E4B)
                                    ? opts_.upstream_e4b
                                    : opts_.upstream_26b;

        if (opts_.mode == BackendMode::P150) {
            try {
                p150_client_.connect(opts_.shm_name, 5000);
            } catch (const std::exception& e) {
                err = e.what();
                return false;
            }
            p150_connected_ = true;
            if (std::filesystem::exists(model_dir)) {
                if (!ensure_standalone_vit(target_var, err)) return false;
            }
            return true;
        }

        if (opts_.mode == BackendMode::Auto) {
            try {
                p150_client_.connect(opts_.shm_name, 500);
                p150_connected_ = true;
                active_mode_ = BackendMode::P150;
                std::string perr;
                if (std::filesystem::exists(model_dir)) {
                    ensure_standalone_vit(target_var, perr);
                }
                return true;
            } catch (...) {
                active_mode_ = BackendMode::Mi50;
            }
        } else {
            active_mode_ = BackendMode::Mi50;
        }

        if (active_mode_ == BackendMode::Mi50) {
            return ensure_mi50_loaded(target_var, err);
        }
        return true;
    }

    const ServerOptions& opts() const { return opts_; }

    bool resolve_explicit_variant(const std::string& model_name, medgemma::ModelVariant& out) const {
        std::string low = to_lower_ascii(model_name);
        if (low == "google/medgemma-2-26b-a4b-it" ||
            low == "medgemma-2-26b-a4b-it" ||
            low == "medgemma-2-26b-a4b-bf16" ||
            low == "medgemma-2-26b-a4b-hlut4" ||
            low == "medgemma-2-26b-a4b") {
            out = medgemma::ModelVariant::MedGemma2_26B_A4B;
            return true;
        }
        if (low == "google/medgemma-2-e4b-it" ||
            low == "medgemma-2-e4b-it" ||
            low == "medgemma-2-e4b-bf16" ||
            low == "medgemma-2-e4b-hlut4" ||
            low == "medgemma-2-e4b") {
            out = medgemma::ModelVariant::MedGemma2_E4B;
            return true;
        }
        return false;
    }

    bool resolve_variant(const std::string& model_name, medgemma::ModelVariant& out) const {
        if (resolve_explicit_variant(model_name, out)) {
            return true;
        }
        std::string low = to_lower_ascii(model_name);
        if (low == "medgemma" || low == "medgemma2" || low == "medgemma-2" ||
            low == "medgemma-bf16" || low == "medgemma-hlut4") {
            if (!resolve_explicit_variant(opts_.default_model, out)) {
                out = medgemma::ModelVariant::MedGemma2_26B_A4B;
            }
            return true;
        }
        return false;
    }

    std::string canonical_model_id(medgemma::ModelVariant v) const {
        return (v == medgemma::ModelVariant::MedGemma2_E4B)
                   ? "google/medgemma-2-e4b-it"
                   : "google/medgemma-2-26b-a4b-it";
    }

    std::string mode_string() const {
        if (opts_.mode == BackendMode::P150 || active_mode_ == BackendMode::P150) return "p150";
        if (opts_.mode == BackendMode::Mi50 || active_mode_ == BackendMode::Mi50) return "mi50";
        return "auto";
    }

    bool handle_chat_completions(const std::string& raw_body,
                                 const medgemma::JsonValue& req_json,
                                 bool force_stream,
                                 int client_fd,
                                 std::string& out_body,
                                 int& out_status)
    {
        out_status = 200;
        if (!req_json.is_object() || !req_json.has("messages") || !req_json.at("messages").is_array() ||
            req_json.at("messages").arr_val.empty()) {
            out_status = 400;
            out_body = json_error_body("Request must contain a non-empty 'messages' array");
            return false;
        }

        std::string req_model;
        if (req_json.has("model") && !req_json.at("model").is_null()) {
            if (!req_json.at("model").is_string()) {
                out_status = 400;
                out_body = json_error_body("Field 'model' must be a string");
                return false;
            }
            req_model = req_json.at("model").as_str();
        }
        if (req_model.empty()) {
            req_model = opts_.default_model;
        }
        medgemma::ModelVariant variant = medgemma::ModelVariant::MedGemma2_26B_A4B;
        if (!resolve_variant(req_model, variant)) {
            out_status = 404;
            out_body = json_error_body("Unknown model: " + req_model, "model_not_found");
            return false;
        }
        std::string model_id = canonical_model_id(variant);
        std::string model_dir = (variant == medgemma::ModelVariant::MedGemma2_E4B)
                                    ? opts_.upstream_e4b
                                    : opts_.upstream_26b;

        medgemma::ModelSpec spec = load_model_spec(variant, model_dir);

        medgemma::MedGemmaTokenizer& tok = (variant == medgemma::ModelVariant::MedGemma2_E4B) ? tok_e4b_ : tok_26b_;
        if (!tok.loaded()) {
            try {
                tok.load(model_dir + "/tokenizer.json");
            } catch (const std::exception& e) {
                out_status = 500;
                out_body = json_error_body("Tokenizer not loaded for " + model_id + ": " + e.what(), "server_error");
                return false;
            }
        }

        medgemma::SamplingParams sp; // Gemma 4 defaults: temperature=1.0, top_k=64, top_p=0.95, rep_penalty=1.08
        if (req_json.has("temperature") && !req_json.at("temperature").is_null()) {
            sp.temperature = static_cast<float>(req_json.at("temperature").as_double(sp.temperature));
        }
        if (req_json.has("top_p") && !req_json.at("top_p").is_null()) {
            sp.top_p = static_cast<float>(req_json.at("top_p").as_double(sp.top_p));
        }
        if (req_json.has("top_k") && !req_json.at("top_k").is_null()) {
            sp.top_k = static_cast<int>(req_json.at("top_k").as_int(sp.top_k));
        }
        if (req_json.has("repetition_penalty") && !req_json.at("repetition_penalty").is_null() &&
            req_json.at("repetition_penalty").is_number()) {
            const double rp = req_json.at("repetition_penalty").as_double(sp.repetition_penalty);
            sp.repetition_penalty = (std::isfinite(rp) && rp > 0.0) ? static_cast<float>(rp) : 1.0f;
        }
        if (req_json.has("seed") && !req_json.at("seed").is_null()) {
            sp.seed = static_cast<uint64_t>(req_json.at("seed").as_int(42));
        }

        bool enable_thinking = false;
        if (req_json.has("chat_template_kwargs") && req_json.at("chat_template_kwargs").is_object()) {
            enable_thinking = req_json.at("chat_template_kwargs").get("enable_thinking").as_bool(false);
        } else if (req_json.has("enable_thinking")) {
            enable_thinking = req_json.at("enable_thinking").as_bool(false);
        }
        if (enable_thinking && (sp.temperature <= 0.0f || sp.top_k == 1)) {
            if (sp.temperature < 0.2f) sp.temperature = 0.2f;
            if (sp.top_k == 1) sp.top_k = 64;
            sp.top_p = 0.95f;
        }

        int64_t raw_max_tokens = 2048;
        if (req_json.has("max_completion_tokens") && !req_json.at("max_completion_tokens").is_null()) {
            if (!req_json.at("max_completion_tokens").is_number()) {
                out_status = 400;
                out_body = json_error_body("Field 'max_completion_tokens' must be a number");
                return false;
            }
            raw_max_tokens = req_json.at("max_completion_tokens").as_int(2048);
        } else if (req_json.has("max_tokens") && !req_json.at("max_tokens").is_null()) {
            if (!req_json.at("max_tokens").is_number()) {
                out_status = 400;
                out_body = json_error_body("Field 'max_tokens' must be a number");
                return false;
            }
            raw_max_tokens = req_json.at("max_tokens").as_int(2048);
        }
        if (raw_max_tokens <= 0) {
            out_status = 400;
            out_body = json_error_body("max_tokens must be >= 1");
            return false;
        }

        bool stream = force_stream || (req_json.has("stream") && req_json.at("stream").as_bool(false));

        std::vector<std::string> image_urls = extract_message_image_urls(req_json.at("messages"));
        std::vector<medgemma::RgbImage> decoded_images;
        if (!image_urls.empty()) {
            decoded_images.resize(image_urls.size());
            for (size_t i = 0; i < image_urls.size(); ++i) {
                std::string derr;
                if (!medgemma::decode_image_url_or_path(image_urls[i], decoded_images[i], derr)) {
                    out_status = 400;
                    out_body = json_error_body("Failed processing image[" + std::to_string(i) + "]: " + derr);
                    return false;
                }
            }
        }

        std::lock_guard<std::mutex> lk(mu_);
        bool use_p150 = (opts_.mode == BackendMode::P150) ||
                        (opts_.mode == BackendMode::Auto && p150_connected_);

        if (!use_p150) {
            std::string merr;
            if (!ensure_mi50_loaded(variant, merr)) {
                out_status = 500;
                out_body = json_error_body("MI50 backend initialization failed: " + merr, "server_error");
                return false;
            }
        } else {
            if (!p150_connected_) {
                try {
                    p150_client_.connect(opts_.shm_name, 5000);
                    p150_connected_ = true;
                } catch (const std::exception& e) {
                    out_status = 503;
                    out_body = json_error_body(std::string("P150 IPC worker unavailable: ") + e.what(), "server_error");
                    return false;
                }
            }
            if (!decoded_images.empty()) {
                std::string verr;
                if (!ensure_standalone_vit(variant, verr)) {
                    out_status = 500;
                    out_body = json_error_body("Standalone Gemma 4 ViT initialization failed: " + verr, "server_error");
                    return false;
                }
            }
        }

        std::vector<int> per_image_soft_tokens;
        std::vector<medgemma::VisualSpanHost> mi50_vis;
        std::vector<std::vector<uint16_t>> p150_vis_storage;
        std::vector<medgemma::VisualSpan> p150_vis;

        for (size_t i = 0; i < decoded_images.size(); ++i) {
            if (g_shutdown.load(std::memory_order_relaxed)) {
                out_status = 503;
                out_body = json_error_body("server shutting down", "server_error");
                return false;
            }
            std::vector<uint16_t> emb_bf16;
            std::string verr;
            int n_soft = 0;
            if (use_p150) {
                if (!standalone_vit_.encode_image(decoded_images[i], emb_bf16, verr, &n_soft)) {
                    out_status = 400;
                    out_body = json_error_body("Failed processing image[" + std::to_string(i) + "]: " + verr);
                    return false;
                }
                p150_vis_storage.push_back(std::move(emb_bf16));
                medgemma::VisualSpan vs;
                vs.pos_start = 0;
                vs.num_tokens = n_soft;
                vs.embeddings_bf16 = p150_vis_storage.back().data();
                p150_vis.push_back(vs);
            } else {
                if (!mi50_rt_.encode_image(decoded_images[i], emb_bf16, verr, &n_soft)) {
                    out_status = 400;
                    out_body = json_error_body("Failed processing image[" + std::to_string(i) + "]: " + verr);
                    return false;
                }
                medgemma::VisualSpanHost vs;
                vs.token_offset = 0;
                vs.num_tokens = n_soft;
                vs.embeds_bf16 = std::move(emb_bf16);
                mi50_vis.push_back(std::move(vs));
            }
            per_image_soft_tokens.push_back(n_soft);
        }

        medgemma::MgPrefixParsedRequest parsed;
        try {
            prefix_cache_.parse_and_tokenize(
                raw_body, tok, spec, parsed,
                per_image_soft_tokens.empty() ? nullptr : &per_image_soft_tokens);
        } catch (const std::exception& e) {
            out_status = 400;
            out_body = json_error_body(e.what());
            return false;
        }

        if (parsed.image_token_starts.size() != decoded_images.size()) {
            out_status = 400;
            out_body = json_error_body(
                "Image count mismatch between payload (" + std::to_string(decoded_images.size()) +
                ") and prompt placeholders (" + std::to_string(parsed.image_token_starts.size()) + ")");
            return false;
        }

        const size_t aligned_imgs = decoded_images.size();
        int total_vis_tokens = 0;
        double vis_sq_sum = 0.0;
        size_t vis_elem_cnt = 0;
        auto accum_vis_norm = [&](const std::vector<uint16_t>& emb) {
            vis_elem_cnt += emb.size();
            for (uint16_t b : emb) {
                const float f = medgemma::bf16_to_f32(b);
                vis_sq_sum += double(f) * double(f);
            }
        };
        if (use_p150) {
            p150_vis.resize(aligned_imgs);
            for (size_t i = 0; i < aligned_imgs; ++i) {
                p150_vis[i].pos_start = parsed.image_token_starts[i];
                total_vis_tokens += p150_vis[i].num_tokens;
                accum_vis_norm(p150_vis_storage[i]);
            }
        } else {
            mi50_vis.resize(aligned_imgs);
            for (size_t i = 0; i < aligned_imgs; ++i) {
                mi50_vis[i].token_offset = parsed.image_token_starts[i];
                total_vis_tokens += mi50_vis[i].num_tokens;
                accum_vis_norm(mi50_vis[i].embeds_bf16);
            }
        }
        const double vis_norm = (vis_elem_cnt > 0u) ? std::sqrt(vis_sq_sum / double(vis_elem_cnt)) : 0.0;
        if (aligned_imgs > 0u) {
            std::cerr << "[medgemma2_fe] img_count=" << aligned_imgs
                      << " vis_tok=" << total_vis_tokens
                      << " vis_norm=" << vis_norm
                      << " offset0=" << parsed.image_token_starts[0]
                      << " enable_thinking=" << (enable_thinking ? 1 : 0)
                      << " prompt_tokens=" << parsed.prompt_ids.size() << "\n" << std::flush;
        }

        const int effective_max_ctx = use_p150
            ? std::min(opts_.max_context, medgemma::ModelSpec::kMaxContextCeiling)
            : opts_.max_context;
        const int prompt_len = static_cast<int>(parsed.prompt_ids.size());
        if (prompt_len > effective_max_ctx - 1) {
            out_status = 400;
            out_body = json_error_body(
                "Prompt length (" + std::to_string(prompt_len) +
                ") exceeds max_context - 1 (" + std::to_string(effective_max_ctx - 1) + ")");
            return false;
        }
        const int remaining_ctx = effective_max_ctx - prompt_len - 1;
        const int clamped_max_tokens = static_cast<int>(
            std::max<int64_t>(1, std::min<int64_t>(raw_max_tokens, static_cast<int64_t>(remaining_ctx))));
        sp.max_new_tokens = clamped_max_tokens;

        std::vector<int32_t> stop_tokens = {spec.eos_token_id, spec.eot_token_id, spec.etr_token_id};

        auto is_stop_id = [&](int32_t tid) -> bool {
            return tid == spec.eos_token_id || tid == spec.eot_token_id || tid == spec.etr_token_id;
        };

        if (stream) {
            medgemma::SseKeepaliveController ka(
                client_fd, make_req_id(), static_cast<int64_t>(std::time(nullptr)),
                model_id, parsed.prompt_ids.size());
            if (total_vis_tokens > 0) ka.set_vision_tokens(static_cast<size_t>(total_vis_tokens));
            if (!ka.start()) {
                return true;
            }

            if (ka.is_dead() || g_shutdown.load()) {
                ka.finish(0);
                return true;
            }

            medgemma::Gemma4StreamParser parser(enable_thinking, parsed.starts_in_thought);
            int streamed_cnt = 0;
            int tool_call_idx = 0;
            bool saw_tool_call = false;
            auto emit_parsed = [&](const medgemma::Gemma4Delta& d) -> bool {
                medgemma::JsonValue tc_arr;
                const medgemma::JsonValue* tc_ptr = nullptr;
                if (!d.tool_calls_delta.empty()) {
                    saw_tool_call = true;
                    tc_arr = build_tool_calls_json(d.tool_calls_delta, tool_call_idx);
                    tool_call_idx += static_cast<int>(d.tool_calls_delta.size());
                    tc_ptr = &tc_arr;
                }
                return ka.emit_delta(d.content_delta, d.reasoning_delta, tc_ptr, static_cast<size_t>(streamed_cnt));
            };

            if (use_p150) {
                try {
                    auto r = p150_client_.generate_standalone(parsed.prompt_ids, &p150_vis, sp, nullptr);
                    ka.observe_prefill_complete(parsed.prompt_ids.size(), r.prefill_ms);
                    for (int32_t tok_id : r.generated_ids) {
                        if (is_stop_id(tok_id)) break;
                        if (ka.is_dead() || g_shutdown.load()) break;
                        ++streamed_cnt;
                        std::string piece = tok.decode_token(tok_id, false);
                        if (!emit_parsed(parser.feed(piece, tok_id))) break;
                    }
                    if (!ka.is_dead() && !g_shutdown.load()) {
                        emit_parsed(parser.finish());
                    }
                } catch (const std::exception& e) {
                    if (!ka.is_dead()) {
                        ka.abort_with_error(json_error_body(std::string("P150 generation failed: ") + e.what(), "server_error"));
                    }
                    return true;
                }
            } else {
                medgemma::Mi50GenerateRequest greq;
                greq.prompt_tokens = parsed.prompt_ids;
                greq.visual_spans = std::move(mi50_vis);
                greq.sampling = sp;
                greq.max_tokens = clamped_max_tokens;
                greq.stop_tokens = stop_tokens;
                greq.rep_exempt = &tok.rep_exempt_mask();
                greq.on_prefill = [&](int done, int /*total*/) -> bool {
                    ka.observe_prefill(static_cast<size_t>(done), 0.0);
                    return !g_shutdown.load() && !ka.is_dead();
                };
                int32_t stop_tok_seen = -1;
                greq.on_token = [&](int32_t tok_id, int /*step*/) -> bool {
                    if (is_stop_id(tok_id)) { stop_tok_seen = tok_id; return false; }
                    if (g_shutdown.load() || ka.is_dead()) return false;
                    ++streamed_cnt;
                    std::string piece = tok.decode_token(tok_id, false);
                    return emit_parsed(parser.feed(piece, tok_id));
                };
                auto r = mi50_rt_.generate(greq);
                std::cerr << "[medgemma2_fe] stream_done prompt_tokens=" << parsed.prompt_ids.size()
                          << " gen=" << r.completion_tokens << " streamed=" << streamed_cnt
                          << " saw_tool=" << (saw_tool_call ? 1 : 0) << " stop_tok=" << stop_tok_seen << "\n" << std::flush;
                if (!r.ok && !ka.is_dead()) {
                    ka.abort_with_error(json_error_body("MI50 generation failed: " + r.error, "server_error"));
                    return true;
                }
                if (!ka.is_dead() && !g_shutdown.load()) {
                    emit_parsed(parser.finish());
                }
            }
            ka.finish(static_cast<size_t>(streamed_cnt), saw_tool_call ? "tool_calls" : "stop");
            return true;
        }

        // Non-streaming OpenAI JSON response
        std::vector<int32_t> out_tokens;
        double ttft_ms = 0.0, tps = 0.0;
        if (use_p150) {
            try {
                auto r = p150_client_.generate_standalone(parsed.prompt_ids, &p150_vis, sp, nullptr);
                out_tokens = std::move(r.generated_ids);
                ttft_ms = r.prefill_ms;
                tps = r.decode_tok_s;
            } catch (const std::exception& e) {
                out_status = 500;
                out_body = json_error_body(std::string("P150 generation failed: ") + e.what(), "server_error");
                return false;
            }
        } else {
            medgemma::Mi50GenerateRequest greq;
            greq.prompt_tokens = parsed.prompt_ids;
            greq.visual_spans = std::move(mi50_vis);
            greq.sampling = sp;
            greq.max_tokens = clamped_max_tokens;
            greq.stop_tokens = stop_tokens;
            greq.rep_exempt = &tok.rep_exempt_mask();
            auto r = mi50_rt_.generate(greq);
            if (!r.ok) {
                out_status = 500;
                out_body = json_error_body("MI50 generation failed: " + r.error, "server_error");
                return false;
            }
            out_tokens = std::move(r.generated_tokens);
            ttft_ms = r.ttft_ms;
            tps = r.decode_tps;
        }

        medgemma::Gemma4StreamParser parser(enable_thinking, parsed.starts_in_thought);
        std::string reply_content;
        std::string reply_reasoning;
        std::vector<medgemma::Gemma4ParsedToolCall> reply_tools;
        auto accum = [&](const medgemma::Gemma4Delta& d) {
            reply_content += d.content_delta;
            reply_reasoning += d.reasoning_delta;
            for (const auto& tc : d.tool_calls_delta) reply_tools.push_back(tc);
        };
        for (int32_t id : out_tokens) {
            if (is_stop_id(id)) break;
            accum(parser.feed(tok.decode_token(id, false), id));
        }
        accum(parser.finish());

        medgemma::JsonValue msg = medgemma::JsonValue::make_object();
        msg.set("role", std::string("assistant"));
        msg.set("content", reply_content);
        if (!reply_reasoning.empty()) {
            msg.set("reasoning_content", reply_reasoning);
        }
        if (!reply_tools.empty()) {
            msg.set("tool_calls", build_tool_calls_json(reply_tools, 0));
        }

        medgemma::JsonValue choice = medgemma::JsonValue::make_object();
        choice.set("index", static_cast<int64_t>(0));
        choice.set("message", std::move(msg));
        choice.set("finish_reason", std::string(reply_tools.empty() ? "stop" : "tool_calls"));

        medgemma::JsonValue choices = medgemma::JsonValue::make_array();
        choices.push(std::move(choice));

        medgemma::JsonValue usage = medgemma::JsonValue::make_object();
        usage.set("prompt_tokens", static_cast<int64_t>(parsed.prompt_ids.size()));
        usage.set("completion_tokens", static_cast<int64_t>(out_tokens.size()));
        usage.set("total_tokens", static_cast<int64_t>(parsed.prompt_ids.size() + out_tokens.size()));
        if (total_vis_tokens > 0) {
            usage.set("vision_tokens", static_cast<int64_t>(total_vis_tokens));
        }

        medgemma::JsonValue timing = medgemma::JsonValue::make_object();
        timing.set("ttft_ms", ttft_ms);
        timing.set("decode_tps", tps);

        medgemma::JsonValue resp = medgemma::JsonValue::make_object();
        resp.set("id", make_req_id());
        resp.set("object", std::string("chat.completion"));
        resp.set("created", static_cast<int64_t>(std::time(nullptr)));
        resp.set("model", model_id);
        resp.set("choices", std::move(choices));
        resp.set("usage", std::move(usage));
        if (total_vis_tokens > 0) {
            resp.set("x_vision_tokens", static_cast<int64_t>(total_vis_tokens));
        }
        resp.set("timings", std::move(timing));

        out_body = resp.dumps_compact();
        return true;
    }

    bool handle_kv_op(const std::string& op, const medgemma::JsonValue& req_json,
                      std::string& out_body, int& out_status)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!mi50_rt_.initialized()) {
            out_status = 400;
            out_body = json_error_body("KV operation requires active MI50 runtime");
            return false;
        }
        if (op == "reset") {
            mi50_rt_.reset_kv();
            out_status = 200;
            out_body = "{\"status\":\"ok\",\"kv_len\":0}";
            return true;
        }
        if (!req_json.is_object() || !req_json.has("path") || !req_json.at("path").is_string()) {
            out_status = 400;
            out_body = json_error_body("KV save/load requires JSON {\"path\":\"...\"}");
            return false;
        }
        std::string path = req_json.at("path").as_str();
        std::string err;
        if (op == "save") {
            if (!mi50_rt_.save_kv(path, err)) {
                out_status = 400;
                out_body = json_error_body(err);
                return false;
            }
            out_status = 200;
            out_body = "{\"status\":\"ok\",\"saved\":true,\"kv_len\":" + std::to_string(mi50_rt_.kv_len()) + "}";
            return true;
        }
        if (op == "load") {
            if (!mi50_rt_.load_kv(path, err)) {
                out_status = 400;
                out_body = json_error_body(err);
                return false;
            }
            out_status = 200;
            out_body = "{\"status\":\"ok\",\"loaded\":true,\"kv_len\":" + std::to_string(mi50_rt_.kv_len()) + "}";
            return true;
        }
        out_status = 404;
        out_body = json_error_body("unknown kv op");
        return false;
    }

    std::string health_json() const {
        medgemma::JsonValue models = medgemma::JsonValue::make_array();
        models.push(std::string("google/medgemma-2-26b-a4b-it"));
        models.push(std::string("medgemma-2-26b-a4b-bf16"));
        models.push(std::string("medgemma-2-26b-a4b-hlut4"));
        models.push(std::string("google/medgemma-2-e4b-it"));
        models.push(std::string("medgemma-2-e4b-bf16"));
        models.push(std::string("medgemma-2-e4b-hlut4"));
        medgemma::JsonValue root = medgemma::JsonValue::make_object();
        root.set("status", std::string("ok"));
        root.set("service", std::string("medgemma2_fe"));
        root.set("mode", mode_string());
        root.set("precision", opts_.precision);
        root.set("port", static_cast<int64_t>(opts_.port));
        root.set("models", std::move(models));
        return root.dumps_compact();
    }

    std::string models_json() const {
        medgemma::JsonValue data = medgemma::JsonValue::make_array();
        for (const char* id : {"google/medgemma-2-26b-a4b-it",
                                "medgemma-2-26b-a4b-bf16",
                                "google/medgemma-2-e4b-it",
                                "medgemma-2-e4b-bf16"}) {
            medgemma::JsonValue m = medgemma::JsonValue::make_object();
            m.set("id", std::string(id));
            m.set("object", std::string("model"));
            m.set("owned_by", std::string("bespoke-ontology"));
            data.push(std::move(m));
        }
        medgemma::JsonValue root = medgemma::JsonValue::make_object();
        root.set("object", std::string("list"));
        root.set("data", std::move(data));
        return root.dumps_compact();
    }

private:
    std::string make_req_id() {
        uint64_t n = req_counter_.fetch_add(1);
        return "chatcmpl-mg2-" + std::to_string(n);
    }

    medgemma::ModelSpec load_model_spec(medgemma::ModelVariant v, const std::string& dir) const {
        std::string cfg_path = dir + "/config.json";
        if (std::filesystem::exists(cfg_path)) {
            try {
                return medgemma::ModelSpec::from_config_json(cfg_path, opts_.max_context);
            } catch (...) {
            }
        }
        return (v == medgemma::ModelVariant::MedGemma2_E4B)
                   ? medgemma::ModelSpec::make_e4b(opts_.max_context)
                   : medgemma::ModelSpec::make_26b_a4b(opts_.max_context);
    }

    bool ensure_mi50_loaded(medgemma::ModelVariant v, std::string& err) {
        if (mi50_rt_.initialized() && mi50_rt_.spec().variant == v) return true;
        std::string dir = (v == medgemma::ModelVariant::MedGemma2_E4B) ? opts_.upstream_e4b : opts_.upstream_26b;
        medgemma::ModelSpec spec;
        std::string cfg_path = dir + "/config.json";
        if (std::filesystem::exists(cfg_path)) {
            try {
                spec = medgemma::ModelSpec::from_config_json(cfg_path, opts_.max_context);
            } catch (const std::exception& e) {
                err = e.what();
                return false;
            }
        } else {
            spec = (v == medgemma::ModelVariant::MedGemma2_E4B)
                       ? medgemma::ModelSpec::make_e4b(opts_.max_context)
                       : medgemma::ModelSpec::make_26b_a4b(opts_.max_context);
        }
        return mi50_rt_.init(dir, spec, opts_.gpus, opts_.max_context, err);
    }

    bool ensure_standalone_vit(medgemma::ModelVariant v, std::string& err) {
        std::string dir = (v == medgemma::ModelVariant::MedGemma2_E4B) ? opts_.upstream_e4b : opts_.upstream_26b;
        medgemma::ModelSpec spec = load_model_spec(v, dir);
        if (standalone_vit_.initialized() && standalone_vit_.text_hidden_size() == spec.hidden_size) {
            return true;
        }
        try {
            standalone_shards_.open_dir(dir);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return standalone_vit_.init(standalone_shards_, spec.vision, spec.hidden_size,
                                    spec.mm_tokens_per_image, opts_.vit_gpu, err);
    }

    ServerOptions opts_;
    BackendMode active_mode_ = BackendMode::Auto;
    std::mutex mu_;
    std::atomic<uint64_t> req_counter_{1};

    medgemma::MedGemmaTokenizer tok_26b_;
    medgemma::MedGemmaTokenizer tok_e4b_;
    medgemma::MgChatPrefixCache prefix_cache_;

    medgemma::MgMi50Runtime mi50_rt_;
    medgemma::MgP150Client p150_client_;
    bool p150_connected_ = false;

    medgemma::SafeTensorsShards standalone_shards_;
    medgemma::MgViT standalone_vit_;
};

void print_usage() {
    std::cout << "Usage: medgemma2_fe [options]\n"
              << "  --host <addr>           Bind IPv4 address (default 127.0.0.1)\n"
              << "  --port <1..65535>       HTTP listen port (default 8059)\n"
              << "  --mode <auto|mi50|tp3|p150> Execution backend mode\n"
              << "  --precision <bf16>      Execution precision (default bf16)\n"
              << "  --model <name>          Default model (google/medgemma-2-26b-a4b-it | google/medgemma-2-e4b-it)\n"
              << "  --upstream-26b <dir>    Path to medgemma-2-26B-A4B-it upstream dir\n"
              << "  --upstream-e4b <dir>    Path to medgemma-2-E4B-it upstream dir\n"
              << "  --shm <name>            P150 POSIX shm arena name (default /medgemma2_p150_ipc)\n"
              << "  --gpus <0,1,2>          MI50 GPU ordinals\n"
              << "  --max-ctx / --max-kv <N>  Max sequence context (default 131072)\n"
              << "  --vit-gpu <N>           GPU ordinal for standalone ViT (-1 = CPU OpenMP)\n"
              << "  --lazy-init             Defer backend weight loading until first request\n";
}

bool parse_args(int argc, char** argv, ServerOptions& opts, bool& help_only, std::string& err) {
    help_only = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](std::string& v) -> bool {
            if (i + 1 >= argc) {
                err = "missing value for " + arg;
                return false;
            }
            v = argv[++i];
            return true;
        };

        if (arg == "--help" || arg == "-h") {
            help_only = true;
            return true;
        } else if (arg == "--host") {
            if (!need_val(opts.host)) return false;
        } else if (arg == "--port") {
            std::string v;
            int p = 0;
            if (!need_val(v) || !parse_strict_int(v, p) || p < 1 || p > 65535) {
                err = "invalid --port value (must be in [1, 65535])";
                return false;
            }
            opts.port = p;
        } else if (arg == "--ca-statutory-headers") {
            medgemma::SseKeepaliveController::ca_statutory_headers_flag() = true;
        } else if (arg == "--mode") {
            std::string v;
            if (!need_val(v)) return false;
            std::string low = to_lower_ascii(v);
            if (low == "auto") opts.mode = BackendMode::Auto;
            else if (low == "mi50" || low == "tp3") opts.mode = BackendMode::Mi50;
            else if (low == "p150" || low == "hybrid") opts.mode = BackendMode::P150;
            else {
                err = "invalid --mode: " + v;
                return false;
            }
        } else if (arg == "--precision") {
            std::string v;
            if (!need_val(v)) return false;
            std::string low = to_lower_ascii(v);
            if (low != "bf16" && low != "hlut4") {
                err = "invalid --precision for medgemma2_fe: " + v;
                return false;
            }
            opts.precision = low;
            if (low == "hlut4") {
                if (opts.upstream_26b == "/bulk/uveitis-triad-20261203/models/medgemma-2-26B-A4B-it") {
                    opts.upstream_26b = "/bulk/uveitis-triad-20261203/models/MedGemma-2-26B-A4B-IT-WHT128-HLUT4";
                }
                if (opts.upstream_e4b == "/bulk/uveitis-triad-20261203/models/medgemma-2-E4B-it") {
                    opts.upstream_e4b = "/bulk/uveitis-triad-20261203/models/MedGemma-2-E4B-IT-WHT128-HLUT4";
                }
            }
        } else if (arg == "--hlut4") {
            opts.precision = "hlut4";
            if (opts.upstream_26b == "/bulk/uveitis-triad-20261203/models/medgemma-2-26B-A4B-it") {
                opts.upstream_26b = "/bulk/uveitis-triad-20261203/models/MedGemma-2-26B-A4B-IT-WHT128-HLUT4";
            }
            if (opts.upstream_e4b == "/bulk/uveitis-triad-20261203/models/medgemma-2-E4B-it") {
                opts.upstream_e4b = "/bulk/uveitis-triad-20261203/models/MedGemma-2-E4B-IT-WHT128-HLUT4";
            }
        } else if (arg == "--model") {
            if (!need_val(opts.default_model)) return false;
        } else if (arg == "--upstream-26b") {
            if (!need_val(opts.upstream_26b)) return false;
        } else if (arg == "--upstream-e4b") {
            if (!need_val(opts.upstream_e4b)) return false;
        } else if (arg == "--shm") {
            if (!need_val(opts.shm_name)) return false;
        } else if (arg == "--gpus") {
            std::string v;
            if (!need_val(v)) return false;
            opts.gpus.clear();
            std::istringstream ss(v);
            std::string item;
            while (std::getline(ss, item, ',')) {
                int g = 0;
                if (!parse_strict_int(item, g) || g < 0 || g > 15) {
                    err = "invalid --gpus entry: " + item;
                    return false;
                }
                opts.gpus.push_back(g);
            }
            if (opts.gpus.empty()) {
                err = "--gpus cannot be empty";
                return false;
            }
        } else if (arg == "--max-ctx" || arg == "--max-kv") {
            std::string v;
            int c = 0;
            if (!need_val(v) || !parse_strict_int(v, c) || c < 256 || c > 131072) {
                err = "invalid --max-ctx";
                return false;
            }
            opts.max_context = c;
        } else if (arg == "--vit-gpu") {
            std::string v;
            int g = 0;
            if (!need_val(v) || !parse_strict_int(v, g) || g < 0 || g > 15) {
                err = "invalid --vit-gpu (GPU ordinal >= 0 required; --vit-gpu -1 is disabled)";
                return false;
            }
            opts.vit_gpu = g;
        } else if (arg == "--lazy-init") {
            opts.lazy_init = true;
        } else {
            err = "unknown option: " + arg;
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    ::signal(SIGPIPE, SIG_IGN);
    ::signal(SIGINT, handle_sigint);
    ::signal(SIGTERM, handle_sigint);

    ServerOptions opts;
    bool help_only = false;
    std::string cli_err;
    if (!parse_args(argc, argv, opts, help_only, cli_err)) {
        std::cerr << "[medgemma2_fe] error: " << cli_err << "\n";
        return 1;
    }
    if (help_only) {
        print_usage();
        return 0;
    }

    FrontendEngine engine(opts);
    std::string init_err;
    if (!engine.init(init_err)) {
        std::cerr << "[medgemma2_fe] init failed: " << init_err << "\n";
        return 1;
    }

    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        std::cerr << "[medgemma2_fe] socket() failed\n";
        return 1;
    }
    int optval = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &optval, sizeof(optval));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    if (opts.host.empty() || opts.host == "0.0.0.0") {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, opts.host.c_str(), &addr.sin_addr) != 1) {
        std::cerr << "[medgemma2_fe] invalid --host address: " << opts.host << "\n";
        ::close(srv_fd);
        return 1;
    }
    addr.sin_port = htons(static_cast<uint16_t>(opts.port));

    if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::cerr << "[medgemma2_fe] bind() failed on port " << opts.port << ": " << std::strerror(errno) << "\n";
        ::close(srv_fd);
        return 1;
    }
    if (::listen(srv_fd, 64) != 0) {
        std::cerr << "[medgemma2_fe] listen() failed\n";
        ::close(srv_fd);
        return 1;
    }

    std::cout << "[medgemma2_fe] listening on " << opts.host << ":" << opts.port
              << " mode=" << engine.mode_string() << std::flush << "\n";

    while (!g_shutdown.load()) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv_fd, &rfds);
        timeval tv{0, 250000};
        int sel = ::select(srv_fd + 1, &rfds, nullptr, nullptr, &tv);
        if (sel <= 0) continue;

        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(srv_fd, reinterpret_cast<sockaddr*>(&caddr), &clen);
        if (cfd < 0) continue;

        int nodelay = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        HttpRequest req;
        std::string rerr;
        if (!read_http_request(cfd, req, rerr)) {
            send_http_json(cfd, 400, "Bad Request", json_error_body(rerr));
            ::close(cfd);
            continue;
        }

        if (req.method == "OPTIONS") {
            const std::string opt_resp =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Connection: close\r\n\r\n";
            send_str(cfd, opt_resp);
            ::close(cfd);
            continue;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/healthz")) {
            send_http_json(cfd, 200, "OK", engine.health_json());
        } else if (req.method == "GET" && req.path == "/v1/models") {
            send_http_json(cfd, 200, "OK", engine.models_json());
        } else if (req.method == "POST" && req.path == "/v1/shutdown") {
            send_http_json(cfd, 200, "OK", "{\"status\":\"shutting_down\"}");
            g_shutdown.store(true);
        } else if (req.method == "POST" &&
                   (req.path == "/v1/chat/completions" || req.path == "/v1/infer")) {
            try {
                medgemma::JsonValue jreq = medgemma::JsonParser::parse(req.body);
                std::string resp_body;
                int status = 200;
                bool streamed = jreq.is_object() && jreq.has("stream") && jreq.at("stream").as_bool(false);
                bool ok = engine.handle_chat_completions(req.body, jreq, false, cfd, resp_body, status);
                if (!streamed || !ok) {
                    if (status == 400) send_http_json(cfd, 400, "Bad Request", resp_body);
                    else if (status == 404) send_http_json(cfd, 404, "Not Found", resp_body);
                    else if (status == 503) send_http_json(cfd, 503, "Service Unavailable", resp_body);
                    else if (status >= 500) send_http_json(cfd, status, "Internal Server Error", resp_body);
                    else send_http_json(cfd, 200, "OK", resp_body);
                }
            } catch (const std::exception& e) {
                send_http_json(cfd, 400, "Bad Request", json_error_body(std::string("Malformed JSON: ") + e.what()));
            }
        } else if (req.method == "POST" && req.path.rfind("/v1/kv/", 0) == 0) {
            std::string op = req.path.substr(7);
            medgemma::JsonValue jreq = medgemma::JsonValue::make_object();
            if (!req.body.empty()) {
                try {
                    jreq = medgemma::JsonParser::parse(req.body);
                } catch (const std::exception& e) {
                    send_http_json(cfd, 400, "Bad Request", json_error_body(std::string("Malformed JSON: ") + e.what()));
                    ::close(cfd);
                    continue;
                }
            }
            std::string resp_body;
            int status = 200;
            engine.handle_kv_op(op, jreq, resp_body, status);
            send_http_json(cfd, status, (status == 200 ? "OK" : "Bad Request"), resp_body);
        } else {
            send_http_json(cfd, 404, "Not Found", json_error_body("Route not found: " + req.path, "not_found"));
        }

        ::close(cfd);
    }

    ::close(srv_fd);
    return 0;
}
