// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Thread-Safe SSE Keepalive & Native x_flash_progress Controller for MedGemma (:8059).
#pragma once

#include "mg_json.hpp"
#include "mg_live_progress.hpp"

#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

namespace medgemma {

inline bool sse_send_all(int fd, const char* data, size_t len) noexcept {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

inline bool sse_send_str(int fd, const std::string& s) noexcept {
    return sse_send_all(fd, s.data(), s.size());
}

inline bool sse_client_socket_closed(int fd) noexcept {
    char probe = 0;
    const ssize_t pk = ::recv(fd, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
    if (pk == 0) return true;
    if (pk < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
}

inline int64_t sse_steady_ms() noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct SseKeepaliveConfig {
    int poll_interval_ms = 200;
    int progress_interval_ms = 1000;
    int keepalive_interval_ms = 2000;
    int prefill_throttle_ms = 250;
};

class SseKeepaliveController {
public:
    SseKeepaliveController(int client_fd,
                           std::string req_id,
                           int64_t created_ts,
                           std::string model_id,
                           size_t prompt_tokens,
                           SseKeepaliveConfig cfg = {})
        : client_fd_(client_fd),
          req_id_(std::move(req_id)),
          created_ts_(created_ts),
          model_id_(std::move(model_id)),
          prompt_tokens_(prompt_tokens),
          cfg_(cfg) {}

    ~SseKeepaliveController() {
        stop_thread();
    }

    SseKeepaliveController(const SseKeepaliveController&) = delete;
    SseKeepaliveController& operator=(const SseKeepaliveController&) = delete;

    static bool& ca_statutory_headers_flag() {
        static bool enabled = []() {
            const char* env_ca = std::getenv("BESPOKE_CA_STATUTORY_HEADERS");
            return env_ca != nullptr && std::strcmp(env_ca, "1") == 0;
        }();
        return enabled;
    }

    bool start() {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n";
        // Opt-in regulated deployment flag (--ca-statutory-headers / BESPOKE_CA_STATUTORY_HEADERS=1):
        // California AB 3030 (HSC 1339.75), AB 489, SB 1120 (HSC 1367.01) & Bus. & Prof. 17940 / SB 243 signaling
        if (ca_statutory_headers_flag()) {
            hdr += "X-CA-NonHuman-Automated-System: true\r\n"
                   "X-CA-AB489-Licensed-Practitioner: false\r\n"
                   "X-CA-AB3030-Human-Review-Required: true\r\n"
                   "X-CA-SB1120-Autonomous-Denial-Prohibited: true\r\n";
        }
        hdr += "Connection: close\r\n\r\n";
        if (!sse_send_all(client_fd_, hdr.data(), hdr.size())) {
            dead_.store(true, std::memory_order_relaxed);
            return false;
        }
        headers_sent_ = true;

        progress_.configure_input(prompt_tokens_, 0, MgLiveProgress::now_ns());
        last_send_ms_.store(sse_steady_ms(), std::memory_order_relaxed);
        last_progress_ms_.store(last_send_ms_.load(std::memory_order_relaxed), std::memory_order_relaxed);

        // Opening assistant role chunk
        if (!emit_chunk_internal("", nullptr, nullptr, nullptr, 0, 0, nullptr, true)) {
            return false;
        }

        ka_thread_ = std::thread([this]() { run_keepalive_loop(); });
        return true;
    }

    bool headers_sent() const noexcept { return headers_sent_; }
    bool is_dead() const noexcept { return dead_.load(std::memory_order_relaxed); }
    void set_vision_tokens(size_t n) noexcept { vision_tokens_ = n; }

    void observe_prefill(size_t done_fresh, double chunk_ms = 0.0) {
        progress_.observe_prefill(done_fresh, chunk_ms);
        const int64_t now = sse_steady_ms();
        const int64_t prev = last_progress_ms_.load(std::memory_order_relaxed);
        if (now - prev >= cfg_.prefill_throttle_ms) {
            (void)emit_progress_frame(false);
        }
    }

    void observe_prefill_complete(size_t total_fresh, double prefill_ms) {
        progress_.observe_prefill(total_fresh, prefill_ms);
        (void)emit_progress_frame(false);
    }

    bool emit_token(const std::string& piece, size_t total_generated) {
        progress_.observe_decode_tokens(total_generated);
        return emit_chunk_internal(piece, nullptr, nullptr, nullptr, 0, 0, nullptr, false);
    }

    bool emit_delta(const std::string& content_delta,
                    const std::string& reasoning_delta,
                    const JsonValue* tool_calls_arr,
                    size_t total_generated) {
        progress_.observe_decode_tokens(total_generated);
        if (content_delta.empty() && reasoning_delta.empty() &&
            (!tool_calls_arr || tool_calls_arr->arr_val.empty())) {
            return true;
        }
        return emit_chunk_internal(content_delta,
                                   reasoning_delta.empty() ? nullptr : &reasoning_delta,
                                   tool_calls_arr,
                                   nullptr, 0, 0, nullptr, false);
    }

    bool emit_progress_frame(bool is_final) {
        if (dead_.load(std::memory_order_relaxed)) return false;
        if (!is_final && !progress_.input_ready.load(std::memory_order_acquire) &&
            progress_.gen_count.load(std::memory_order_acquire) == 0) {
            return true;
        }
        JsonValue pj = progress_.sample(req_id_, is_final);
        JsonValue chunk = JsonValue::make_object();
        chunk.set("id", req_id_);
        chunk.set("object", std::string("chat.completion.chunk"));
        chunk.set("created", created_ts_);
        chunk.set("model", model_id_);
        chunk.set("choices", JsonValue::make_array());
        chunk.set("x_flash_progress", std::move(pj));
        {
            JsonValue usage = JsonValue::make_object();
            usage.set("prompt_tokens", static_cast<int64_t>(prompt_tokens_));
            usage.set("completion_tokens", static_cast<int64_t>(progress_.gen_count.load(std::memory_order_relaxed)));
            usage.set("total_tokens", static_cast<int64_t>(prompt_tokens_ + progress_.gen_count.load(std::memory_order_relaxed)));
            chunk.set("usage", std::move(usage));
        }

        const std::string line = "data: " + chunk.dumps_compact() + "\n\n";
        std::lock_guard<std::mutex> lk(sse_mtx_);
        if (done_.load(std::memory_order_relaxed) && !is_final) return true;
        if (dead_.load(std::memory_order_relaxed)) return false;
        const bool ok = sse_send_str(client_fd_, line);
        if (ok) {
            const int64_t now = sse_steady_ms();
            last_send_ms_.store(now, std::memory_order_relaxed);
            last_progress_ms_.store(now, std::memory_order_relaxed);
        } else {
            dead_.store(true, std::memory_order_relaxed);
        }
        return ok;
    }

    void finish(size_t streamed_cnt, const char* finish_reason = "stop") {
        stop_thread();
        if (dead_.load(std::memory_order_relaxed)) return;
        progress_.finish(streamed_cnt);
        JsonValue final_prog = progress_.sample(req_id_, true);
        (void)emit_chunk_internal("", nullptr, nullptr, finish_reason ? finish_reason : "stop",
                                  static_cast<int>(prompt_tokens_),
                                  static_cast<int>(streamed_cnt), &final_prog, false);
        std::lock_guard<std::mutex> lk(sse_mtx_);
        if (!dead_.load(std::memory_order_relaxed)) {
            if (!sse_send_all(client_fd_, "data: [DONE]\n\n", 14)) {
                dead_.store(true, std::memory_order_relaxed);
            }
        }
    }

    void abort_with_error(const std::string& err_json_body) {
        stop_thread();
        std::lock_guard<std::mutex> lk(sse_mtx_);
        if (!dead_.load(std::memory_order_relaxed)) {
            std::string msg = "data: " + err_json_body + "\n\ndata: [DONE]\n\n";
            if (!sse_send_str(client_fd_, msg)) {
                dead_.store(true, std::memory_order_relaxed);
            }
        }
    }

private:
    void stop_thread() {
        done_.store(true, std::memory_order_relaxed);
        if (ka_thread_.joinable()) {
            ka_thread_.join();
        }
    }

    void run_keepalive_loop() {
        while (!done_.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.poll_interval_ms));
            if (done_.load(std::memory_order_relaxed)) break;
            if (sse_client_socket_closed(client_fd_)) {
                dead_.store(true, std::memory_order_relaxed);
                break;
            }
            const int64_t now = sse_steady_ms();
            if (now - last_progress_ms_.load(std::memory_order_relaxed) >= cfg_.progress_interval_ms) {
                if (!emit_progress_frame(false)) break;
            }
            const int64_t now2 = sse_steady_ms();
            if (now2 - last_send_ms_.load(std::memory_order_relaxed) >= cfg_.keepalive_interval_ms) {
                std::lock_guard<std::mutex> lk(sse_mtx_);
                if (done_.load(std::memory_order_relaxed) || dead_.load(std::memory_order_relaxed)) break;
                static constexpr const char* kKeep = ": keepalive\n\n";
                if (!sse_send_all(client_fd_, kKeep, 13)) {
                    dead_.store(true, std::memory_order_relaxed);
                    break;
                }
                last_send_ms_.store(sse_steady_ms(), std::memory_order_relaxed);
            }
        }
    }

    bool emit_chunk_internal(const std::string& delta_text,
                             const std::string* reasoning_text,
                             const JsonValue* tool_calls_arr,
                             const char* finish_reason,
                             int p_toks,
                             int c_toks,
                             const JsonValue* progress_j,
                             bool force_role)
    {
        if (dead_.load(std::memory_order_relaxed)) return false;

        JsonValue delta = JsonValue::make_object();
        if (!delta_text.empty()) delta.set("content", delta_text);
        if (reasoning_text && !reasoning_text->empty()) delta.set("reasoning_content", *reasoning_text);
        if (tool_calls_arr && tool_calls_arr->is_array() && !tool_calls_arr->arr_val.empty()) {
            delta.set("tool_calls", *tool_calls_arr);
        }
        const bool has_payload = !delta_text.empty() ||
                                 (reasoning_text && !reasoning_text->empty()) ||
                                 (tool_calls_arr && tool_calls_arr->is_array() && !tool_calls_arr->arr_val.empty());
        if (force_role || (finish_reason == nullptr && !has_payload && progress_j == nullptr)) {
            delta.set("role", "assistant");
        }

        JsonValue choice = JsonValue::make_object();
        choice.set("index", static_cast<int64_t>(0));
        choice.set("delta", std::move(delta));
        if (finish_reason != nullptr) choice.set("finish_reason", std::string(finish_reason));
        else choice.set("finish_reason", JsonValue::make_null());

        JsonValue choices = JsonValue::make_array();
        choices.push(std::move(choice));

        JsonValue chunk = JsonValue::make_object();
        chunk.set("id", req_id_);
        chunk.set("object", std::string("chat.completion.chunk"));
        chunk.set("created", created_ts_);
        chunk.set("model", model_id_);
        chunk.set("choices", std::move(choices));
        if (progress_j != nullptr) {
            chunk.set("x_flash_progress", *progress_j);
        }
        if (finish_reason != nullptr) {
            JsonValue usage = JsonValue::make_object();
            usage.set("prompt_tokens", static_cast<int64_t>(p_toks));
            usage.set("completion_tokens", static_cast<int64_t>(c_toks));
            usage.set("total_tokens", static_cast<int64_t>(p_toks + c_toks));
            if (vision_tokens_ > 0u) {
                usage.set("vision_tokens", static_cast<int64_t>(vision_tokens_));
            }
            chunk.set("usage", std::move(usage));
            if (vision_tokens_ > 0u) {
                chunk.set("x_vision_tokens", static_cast<int64_t>(vision_tokens_));
            }
        }

        const std::string line = "data: " + chunk.dumps_compact() + "\n\n";
        std::lock_guard<std::mutex> lk(sse_mtx_);
        if (dead_.load(std::memory_order_relaxed)) return false;
        const bool ok = sse_send_str(client_fd_, line);
        if (ok) {
            last_send_ms_.store(sse_steady_ms(), std::memory_order_relaxed);
        } else {
            dead_.store(true, std::memory_order_relaxed);
        }
        return ok;
    }

    int client_fd_ = -1;
    std::string req_id_;
    int64_t created_ts_ = 0;
    std::string model_id_;
    size_t prompt_tokens_ = 0;
    size_t vision_tokens_ = 0;
    SseKeepaliveConfig cfg_;

    bool headers_sent_ = false;
    std::mutex sse_mtx_;
    std::atomic<bool> done_{false};
    std::atomic<bool> dead_{false};
    std::atomic<int64_t> last_send_ms_{0};
    std::atomic<int64_t> last_progress_ms_{0};
    MgLiveProgress progress_;
    std::thread ka_thread_;
};

} // namespace medgemma
