// SPDX-License-Identifier: Apache-2.0
// Offline CPU-only loopback TCP test for SseKeepaliveController (Gemma4ViT + prefill keepalive & premature close).

#include "mg_config.hpp"
#include "mg_json.hpp"
#include "mg_sse_keepalive.hpp"
#include "mg_tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cassert>
#include <chrono>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

bool make_loopback_pair(int& out_srv_conn, int& out_cli_fd) {
    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) return false;
    int one = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 4) != 0) {
        ::close(lfd);
        return false;
    }

    socklen_t alen = sizeof(addr);
    if (::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) != 0) {
        ::close(lfd);
        return false;
    }

    int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (cfd < 0) {
        ::close(lfd);
        return false;
    }
    if (::connect(cfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(cfd);
        ::close(lfd);
        return false;
    }

    int sfd = ::accept(lfd, nullptr, nullptr);
    ::close(lfd);
    if (sfd < 0) {
        ::close(cfd);
        return false;
    }
    ::setsockopt(sfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    out_srv_conn = sfd;
    out_cli_fd = cfd;
    return true;
}

bool test_sse_keepalive_during_vit_and_prefill() {
    int sfd = -1, cfd = -1;
    if (!make_loopback_pair(sfd, cfd)) {
        std::cerr << "[FAIL] make_loopback_pair failed\n";
        return false;
    }

    std::string received;
    std::thread reader([&]() {
        char buf[4096];
        while (true) {
            ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            received.append(buf, static_cast<size_t>(n));
        }
        ::close(cfd);
    });

    medgemma::SseKeepaliveConfig cfg;
    cfg.poll_interval_ms = 25;
    cfg.progress_interval_ms = 90;
    cfg.keepalive_interval_ms = 180;
    cfg.prefill_throttle_ms = 50;

    medgemma::SseKeepaliveController ka(
        sfd, "chatcmpl-mg-test-1", 1700000000, "google/medgemma-2-26b-a4b-it", 4096, cfg);
    if (!ka.start()) {
        std::cerr << "[FAIL] ka.start() failed\n";
        ::close(sfd);
        reader.join();
        return false;
    }

    // Simulated Gemma4ViT vision encoding latency (350 ms, zero GPU)
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    if (ka.is_dead()) {
        std::cerr << "[FAIL] ka.is_dead() unexpectedly true during ViT\n";
        ::close(sfd);
        reader.join();
        return false;
    }

    // Simulated chunked prefill (4 x 1024 tokens, 110 ms/chunk)
    for (int done = 1024; done <= 4096; done += 1024) {
        std::this_thread::sleep_for(std::chrono::milliseconds(110));
        ka.observe_prefill(static_cast<size_t>(done), 110.0);
    }

    // Simulated token decode
    if (!ka.emit_token("OK", 1) || !ka.emit_token("!", 2)) {
        std::cerr << "[FAIL] emit_token failed\n";
        ::close(sfd);
        reader.join();
        return false;
    }
    ka.finish(2);
    ::close(sfd);
    reader.join();

    if (received.find("HTTP/1.1 200 OK\r\n") != 0 ||
        received.find("Content-Type: text/event-stream\r\n") == std::string::npos) {
        std::cerr << "[FAIL] Missing SSE HTTP headers\n";
        return false;
    }

    int prefill_progress_chunks = 0;
    int paused_progress_chunks = 0;
    int keepalive_comments = 0;
    bool saw_role = false;
    bool saw_tok1 = false;
    bool saw_tok2 = false;
    bool saw_stop = false;
    bool saw_done = false;

    size_t pos = received.find("\r\n\r\n");
    if (pos == std::string::npos) return false;
    pos += 4;

    while (pos < received.size()) {
        size_t sep = received.find("\n\n", pos);
        if (sep == std::string::npos) break;
        std::string ev = received.substr(pos, sep - pos);
        pos = sep + 2;

        if (ev == ": keepalive") {
            ++keepalive_comments;
            continue;
        }
        if (ev.rfind("data: ", 0) != 0) continue;
        std::string payload = ev.substr(6);
        if (payload == "[DONE]") {
            saw_done = true;
            continue;
        }
        medgemma::JsonValue j = medgemma::JsonParser::parse(payload);
        if (j.has("x_flash_progress")) {
            const auto& p = j.at("x_flash_progress");
            if (p.at("version").as_int() != 1 || p.at("request_id").as_str() != j.at("id").as_str()) {
                std::cerr << "[FAIL] Invalid x_flash_progress header fields\n";
                return false;
            }
            std::string phase = p.at("phase").as_str();
            if (phase == "prefill") ++prefill_progress_chunks;
            else if (phase == "paused") ++paused_progress_chunks;

            if (!p.has("input_serviced_tokens")) {
                std::cerr << "[FAIL] x_flash_progress missing input_serviced_tokens\n";
                return false;
            }
            const auto& w = p.at("token_work");
            int64_t serviced = p.at("input_serviced_tokens").as_int();
            if (w.at("cached_tokens").as_int() + w.at("fresh_tokens").as_int() > serviced) {
                std::cerr << "[FAIL] token_work exceeds input_serviced_tokens\n";
                return false;
            }
            for (const auto& iv : w.at("intervals").arr_val) {
                if (iv.at("end_ns").as_int() <= iv.at("start_ns").as_int()) {
                    std::cerr << "[FAIL] interval end_ns <= start_ns\n";
                    return false;
                }
            }
        }
        if (j.has("choices") && !j.at("choices").arr_val.empty()) {
            const auto& ch = j.at("choices").arr_val[0];
            if (ch.at("finish_reason").is_string() && ch.at("finish_reason").as_str() == "stop") {
                saw_stop = true;
            }
            const auto& d = ch.at("delta");
            if (d.has("role") && d.at("role").as_str() == "assistant") saw_role = true;
            if (d.has("content")) {
                if (d.at("content").as_str() == "OK") saw_tok1 = true;
                if (d.at("content").as_str() == "!") saw_tok2 = true;
            }
        }
    }

    if (prefill_progress_chunks < 3 || paused_progress_chunks != 1 ||
        !saw_role || !saw_tok1 || !saw_tok2 || !saw_stop || !saw_done) {
        std::cerr << "[FAIL] Unexpected SSE stream counts: prefill_prog=" << prefill_progress_chunks
                  << " paused_prog=" << paused_progress_chunks
                  << " keepalive=" << keepalive_comments
                  << " role=" << saw_role << " tok1=" << saw_tok1
                  << " tok2=" << saw_tok2 << " stop=" << saw_stop << " done=" << saw_done << "\n";
        return false;
    }
    std::cout << "[PASS] test_sse_keepalive_during_vit_and_prefill prefill_progress_chunks="
              << prefill_progress_chunks << " paused=" << paused_progress_chunks
              << " keepalive_comments=" << keepalive_comments << "\n";
    return true;
}

bool test_sse_premature_client_close_aborts_prefill() {
    int sfd = -1, cfd = -1;
    if (!make_loopback_pair(sfd, cfd)) {
        std::cerr << "[FAIL] make_loopback_pair failed\n";
        return false;
    }

    medgemma::SseKeepaliveConfig cfg;
    cfg.poll_interval_ms = 20;
    cfg.progress_interval_ms = 50;
    cfg.keepalive_interval_ms = 100;
    cfg.prefill_throttle_ms = 50;

    medgemma::SseKeepaliveController ka(
        sfd, "chatcmpl-mg-abort", 1700000000, "google/medgemma-2-26b-a4b-it", 2048, cfg);
    if (!ka.start()) {
        ::close(sfd);
        ::close(cfd);
        return false;
    }

    // Read initial bytes then abruptly close client socket
    char buf[1024];
    (void)::recv(cfd, buf, sizeof(buf), 0);
    ::close(cfd);

    auto t0 = std::chrono::steady_clock::now();
    bool aborted_early = false;
    for (int i = 0; i < 40; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        if (ka.is_dead()) {
            aborted_early = true;
            break;
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ka.finish(0);
    ::close(sfd);

    if (!aborted_early) {
        std::cerr << "[FAIL] ka.is_dead() did not detect premature TCP close\n";
        return false;
    }
    std::cout << "[PASS] test_sse_premature_client_close_aborts_prefill detected_ms=" << ms << "\n";
    return true;
}

bool test_gemma4_token_stream_roundtrip_zero_drops() {
    const std::string tok_path = "/data/uveitis-triad-20261203/models/medgemma-2-26B-A4B-it/tokenizer.json";
    medgemma::MedGemmaTokenizer tok;
    try {
        tok.load(tok_path);
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] tok.load failed: " << e.what() << "\n";
        return false;
    }

    // Verify rep_exempt covers special tokens, newlines, digits, and JSON braces/punct,
    // while regular text words remain penalizable.
    const auto& exempt = tok.rep_exempt_mask();
    auto is_ex = [&](const char* s) -> bool {
        auto ids = tok.encode(s);
        for (int32_t id : ids) {
            if (id < 0 || size_t(id) >= exempt.size() || exempt[size_t(id)] == 0u) return false;
        }
        return !ids.empty();
    };
    if (!exempt.at(1) || !exempt.at(48) || !exempt.at(49) || !exempt.at(50) ||
        !exempt.at(100) || !exempt.at(101) || !exempt.at(106) ||
        !is_ex("\n") || !is_ex("0123456789") || !is_ex("{}[]:,\"")) {
        std::cerr << "[FAIL] rep_exempt missing control/newline/digit/JSON punctuation token\n";
        return false;
    }
    const auto uveitis_ids = tok.encode(" uveitis");
    if (uveitis_ids.empty() || exempt[size_t(uveitis_ids[0])] != 0u) {
        std::cerr << "[FAIL] rep_exempt wrongly exempted normal clinical word\n";
        return false;
    }

    // Build token stream containing channel header, split byte tokens (<0xCE><0xBC> = μ),
    // digits, '<', JSON braces, tool call, and final answer.
    std::vector<int32_t> stream_ids;
    auto append_ids = [&](const std::vector<int32_t>& v) {
        stream_ids.insert(stream_ids.end(), v.begin(), v.end());
    };
    stream_ids.push_back(100); // <|channel>
    append_ids(tok.encode("thought\nIOP "));
    stream_ids.push_back(tok.token_to_id("<0xE2>"));
    stream_ids.push_back(tok.token_to_id("<0x89>"));
    stream_ids.push_back(tok.token_to_id("<0xA5>")); // ≥
    append_ids(tok.encode(" 22 mmHg, cells/"));
    stream_ids.push_back(tok.token_to_id("<0xCE>"));
    stream_ids.push_back(tok.token_to_id("<0xBC>")); // μ
    append_ids(tok.encode("L < 10.\n"));
    stream_ids.push_back(101); // <channel|>
    stream_ids.push_back(48);  // <|tool_call>
    append_ids(tok.encode("call:get_case_metadata{case_id:"));
    stream_ids.push_back(52);  // <|"|>
    append_ids(tok.encode("CASE_1"));
    stream_ids.push_back(52);  // <|"|>
    append_ids(tok.encode("}"));
    stream_ids.push_back(49);  // <tool_call|>
    append_ids(tok.encode("Score: {a:1, b:[2]}"));

    int sfd = -1, cfd = -1;
    if (!make_loopback_pair(sfd, cfd)) return false;

    std::string received;
    std::thread reader([&]() {
        char buf[4096];
        while (true) {
            ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            received.append(buf, static_cast<size_t>(n));
        }
        ::close(cfd);
    });

    medgemma::SseKeepaliveConfig cfg;
    cfg.poll_interval_ms = 50;
    cfg.progress_interval_ms = 500;
    cfg.keepalive_interval_ms = 1000;
    medgemma::SseKeepaliveController ka(
        sfd, "chatcmpl-mg-tokdiag", 1700000000, "google/medgemma-2-26b-a4b-it", 64, cfg);
    if (!ka.start()) {
        ::close(sfd);
        reader.join();
        return false;
    }

    medgemma::Gemma4StreamParser parser(true);
    size_t streamed_cnt = 0;
    bool saw_tool_call = false;
    for (int32_t tid : stream_ids) {
        ++streamed_cnt;
        const std::string piece = tok.decode_token(tid, false);
        const auto d = parser.feed(piece, tid);
        medgemma::JsonValue tc_arr;
        const medgemma::JsonValue* tc_ptr = nullptr;
        if (!d.tool_calls_delta.empty()) {
            saw_tool_call = true;
            tc_arr = medgemma::JsonValue::make_array();
            for (size_t i = 0; i < d.tool_calls_delta.size(); ++i) {
                medgemma::JsonValue obj = medgemma::JsonValue::make_object();
                obj.set("index", static_cast<int64_t>(i));
                obj.set("id", d.tool_calls_delta[i].id);
                obj.set("type", std::string("function"));
                medgemma::JsonValue fn = medgemma::JsonValue::make_object();
                fn.set("name", d.tool_calls_delta[i].name);
                fn.set("arguments", d.tool_calls_delta[i].arguments_json);
                obj.set("function", std::move(fn));
                tc_arr.push(std::move(obj));
            }
            tc_ptr = &tc_arr;
        }
        std::cout << "[tokdiag] tid=" << tid << " piece=\"" << piece
                  << "\" -> r=\"" << d.reasoning_delta << "\" c=\"" << d.content_delta
                  << "\" tc=" << d.tool_calls_delta.size() << "\n";
        if (!ka.emit_delta(d.content_delta, d.reasoning_delta, tc_ptr, streamed_cnt)) {
            ::close(sfd);
            reader.join();
            return false;
        }
    }
    const auto d_tail = parser.finish();
    if (!d_tail.content_delta.empty() || !d_tail.reasoning_delta.empty()) {
        ka.emit_delta(d_tail.content_delta, d_tail.reasoning_delta, nullptr, streamed_cnt);
    }
    ka.finish(streamed_cnt, saw_tool_call ? "tool_calls" : "stop");
    ::close(sfd);
    reader.join();

    std::string sse_reasoning, sse_content, sse_tc_name, sse_tc_args, sse_finish;
    size_t pos = received.find("\r\n\r\n");
    if (pos == std::string::npos) return false;
    pos += 4;
    while (pos < received.size()) {
        size_t sep = received.find("\n\n", pos);
        if (sep == std::string::npos) break;
        std::string ev = received.substr(pos, sep - pos);
        pos = sep + 2;
        if (ev.rfind("data: ", 0) != 0) continue;
        std::string payload = ev.substr(6);
        if (payload == "[DONE]") continue;
        auto j = medgemma::JsonParser::parse(payload);
        if (!j.has("choices") || j.at("choices").arr_val.empty()) continue;
        const auto& ch = j.at("choices").arr_val[0];
        if (ch.has("finish_reason") && ch.at("finish_reason").is_string()) {
            sse_finish = ch.at("finish_reason").as_str();
        }
        const auto& dl = ch.at("delta");
        if (dl.has("reasoning_content") && dl.at("reasoning_content").is_string()) {
            sse_reasoning += dl.at("reasoning_content").as_str();
        }
        if (dl.has("content") && dl.at("content").is_string()) {
            sse_content += dl.at("content").as_str();
        }
        if (dl.has("tool_calls") && dl.at("tool_calls").is_array() && !dl.at("tool_calls").arr_val.empty()) {
            const auto& fn = dl.at("tool_calls").arr_val[0].at("function");
            sse_tc_name = fn.at("name").as_str();
            sse_tc_args = fn.at("arguments").as_str();
        }
    }

    const std::string exp_reasoning = "IOP \xe2\x89\xa5 22 mmHg, cells/\xce\xbcL < 10.\n";
    const std::string exp_content = "Score: {a:1, b:[2]}";
    if (sse_reasoning != exp_reasoning || sse_content != exp_content ||
        sse_tc_name != "get_case_metadata" || sse_finish != "tool_calls") {
        std::cerr << "[FAIL] SSE roundtrip mismatch: r=\"" << sse_reasoning
                  << "\" exp_r=\"" << exp_reasoning << "\" c=\"" << sse_content
                  << "\" exp_c=\"" << exp_content << "\" tc=" << sse_tc_name
                  << " finish=" << sse_finish << "\n";
        return false;
    }
    std::cout << "[PASS] test_gemma4_token_stream_roundtrip_zero_drops r_bytes=" << sse_reasoning.size()
              << " c_bytes=" << sse_content.size() << " tc=" << sse_tc_name << " finish=" << sse_finish << "\n";
    return true;
}

bool test_gemma4_starts_in_thought_after_tool_response() {
    medgemma::Gemma4StreamParser parser(/*enable_thinking=*/true, /*starts_in_thought=*/true);
    std::string r_all, c_all;
    auto acc = [&](const medgemma::Gemma4Delta& d) {
        r_all += d.reasoning_delta;
        c_all += d.content_delta;
    };
    acc(parser.feed("Inspecting JSON... "));
    acc(parser.feed("9,268 cells."));
    acc(parser.feed("<channel|>", 101));
    acc(parser.feed("Final answer: HLA-B27+ has 9,268 cells."));
    acc(parser.finish());
    if (r_all != "Inspecting JSON... 9,268 cells." ||
        c_all != "Final answer: HLA-B27+ has 9,268 cells.") {
        std::cerr << "[FAIL] starts_in_thought split mismatch r=\"" << r_all
                  << "\" c=\"" << c_all << "\"\n";
        return false;
    }
    std::cout << "[PASS] test_gemma4_starts_in_thought_after_tool_response\n";
    return true;
}

} // namespace

int main() {
    ::signal(SIGPIPE, SIG_IGN);
    if (!test_sse_keepalive_during_vit_and_prefill()) return 1;
    if (!test_sse_premature_client_close_aborts_prefill()) return 1;
    if (!test_gemma4_token_stream_roundtrip_zero_drops()) return 1;
    if (!test_gemma4_starts_in_thought_after_tool_response()) return 1;
    std::cout << "[mg_sse_keepalive_test] 4/4 PASS\n";
    return 0;
}
