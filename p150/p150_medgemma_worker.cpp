// SPDX-License-Identifier: Apache-2.0
// Pure-C++20 2x Blackhole P150A (--hifi4, 1x2 TP2 FABRIC_1D) SHM IPC Worker for MedGemma 2 (26B-A4B MoE & E4B).

#include "mg_p150_engine.hpp"
#include "mg_p150_shm.hpp"
#include "../src/mg_config.hpp"
#include "../src/mg_tokenizer.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

volatile sig_atomic_t g_stop = 0;
void on_sig(int) { g_stop = 1; }

struct WorkerOptions {
    std::string upstream = "/bulk/uveitis-triad-20261203/models/medgemma-2-26B-A4B-it";
    std::string shm_name = "/medgemma2_p150_ipc";
    std::vector<int> devices = {0, 1};
    bool hifi4 = true;
    int max_ctx = 16384;
};

bool parse_int(const std::string& s, int& out) {
    if (s.empty()) return false;
    char* endp = nullptr;
    long v = std::strtol(s.c_str(), &endp, 10);
    if (endp == s.c_str() || *endp != '\0') return false;
    out = static_cast<int>(v);
    return true;
}

bool parse_args(int argc, char** argv, WorkerOptions& opts, bool& help_only, std::string& err) {
    help_only = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](std::string& v) -> bool {
            if (i + 1 >= argc) {
                err = "missing value for " + a;
                return false;
            }
            v = argv[++i];
            return true;
        };
        if (a == "--help" || a == "-h") {
            help_only = true;
            return true;
        } else if (a == "--upstream") {
            if (!need_val(opts.upstream)) return false;
        } else if (a == "--shm") {
            if (!need_val(opts.shm_name)) return false;
        } else if (a == "--devices") {
            std::string v;
            if (!need_val(v)) return false;
            opts.devices.clear();
            std::istringstream ss(v);
            std::string item;
            while (std::getline(ss, item, ',')) {
                int d = 0;
                if (!parse_int(item, d) || d < 0 || d > 15) {
                    err = "invalid device ordinal: " + item;
                    return false;
                }
                opts.devices.push_back(d);
            }
            if (opts.devices.empty()) {
                err = "--devices cannot be empty";
                return false;
            }
        } else if (a == "--hifi4") {
            opts.hifi4 = true;
        } else if (a == "--hifi2") {
            opts.hifi4 = false;
        } else if (a == "--max-ctx") {
            std::string v;
            if (!need_val(v) || !parse_int(v, opts.max_ctx) || opts.max_ctx < 512) {
                err = "invalid --max-ctx";
                return false;
            }
        } else {
            err = "unknown argument: " + a;
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);

    WorkerOptions opts;
    bool help_only = false;
    std::string cli_err;
    if (!parse_args(argc, argv, opts, help_only, cli_err)) {
        std::cerr << "[p150_medgemma2_worker] error: " << cli_err << "\n";
        return 1;
    }
    if (help_only) {
        std::cout << "Usage: p150_medgemma2_worker [--upstream dir] [--shm /medgemma2_p150_ipc] [--devices 0,1] [--hifi4] [--max-ctx 16384]\n";
        return 0;
    }

    medgemma::ModelSpec spec;
    try {
        std::string cfg = opts.upstream + "/config.json";
        if (std::filesystem::exists(cfg)) {
            spec = medgemma::ModelSpec::from_config_json(cfg, opts.max_ctx);
        } else if (opts.upstream.find("e4b") != std::string::npos || opts.upstream.find("E4B") != std::string::npos) {
            spec = medgemma::ModelSpec::make_e4b(opts.max_ctx);
        } else {
            spec = medgemma::ModelSpec::make_26b_a4b(opts.max_ctx);
        }
    } catch (const std::exception& e) {
        std::cerr << "[p150_medgemma2_worker] config error: " << e.what() << "\n";
        return 1;
    }

    medgemma::p150::MgP150Engine engine;
    try {
        engine.init(opts.upstream, spec, opts.devices, opts.hifi4, opts.max_ctx);
    } catch (const std::exception& e) {
        std::cerr << "[p150_medgemma2_worker] P150 init failed: " << e.what() << "\n";
        return 1;
    }

    int shm_fd = ::shm_open(opts.shm_name.c_str(), O_CREAT | O_RDWR, 0600);
    if (shm_fd < 0) {
        std::cerr << "[p150_medgemma2_worker] shm_open failed for " << opts.shm_name << "\n";
        return 1;
    }
    if (::ftruncate(shm_fd, static_cast<off_t>(sizeof(medgemma::MgP150ShmArena))) != 0) {
        ::close(shm_fd);
        return 1;
    }
    void* mapped = ::mmap(nullptr, sizeof(medgemma::MgP150ShmArena), PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
    ::close(shm_fd);
    if (mapped == MAP_FAILED) {
        std::cerr << "[p150_medgemma2_worker] mmap failed\n";
        return 1;
    }

    auto* shm = static_cast<medgemma::MgP150ShmArena*>(mapped);
    std::memset(shm, 0, sizeof(medgemma::MgP150ShmArena));
    shm->magic                   = medgemma::kMgP150ShmMagic;
    shm->version                 = medgemma::kMgP150ShmVersion;
    shm->worker_pid              = static_cast<uint32_t>(::getpid());
    shm->model_variant           = (spec.variant == medgemma::ModelVariant::MedGemma2_E4B) ? 1u : 0u;
    shm->num_layers              = static_cast<uint32_t>(spec.num_layers);
    shm->hidden_size             = static_cast<uint32_t>(spec.hidden_size);
    shm->vocab_size              = static_cast<uint32_t>(spec.vocab_size);
    shm->ple_dim                 = static_cast<uint32_t>(spec.ple_dim);
    shm->moe_experts             = static_cast<uint32_t>(spec.num_experts);
    shm->cores_per_card          = engine.cores_per_card();
    shm->trace_captured          = engine.trace_captured();
    shm->l1_bytes_per_card       = engine.l1_bytes_per_card();
    shm->l1_bytes_per_core       = engine.l1_bytes_per_core();
    shm->l1_limit_per_core       = medgemma::p150::detail::kL1SafeLimitPerCore;
    shm->gddr6_bytes_per_card    = engine.gddr6_bytes_per_card();
    shm->mid_token_host_barriers = engine.mid_token_host_barriers();
    shm->trace_replays_per_token = engine.trace_replays_per_token();
    shm->worker_ready            = 1u;

    std::cout << "[p150_medgemma2_worker] ready on " << opts.shm_name
              << " model=" << spec.model_id
              << " tp=" << engine.tp()
              << " hifi4=" << (opts.hifi4 ? 1 : 0)
              << " trace=" << engine.trace_captured() << "\n";

    std::vector<uint8_t> rep_exempt;
    {
        medgemma::MedGemmaTokenizer tok;
        try {
            tok.load(opts.upstream + "/tokenizer.json");
            rep_exempt = tok.rep_exempt_mask();
        } catch (const std::exception& e) {
            std::cerr << "[p150_medgemma2_worker] warning: failed loading tokenizer rep_exempt: " << e.what() << "\n";
        }
    }

    std::vector<float> logits(static_cast<size_t>(spec.vocab_size));

    while (!g_stop) {
        uint32_t cmd = shm->cmd.load(std::memory_order_acquire);
        if (cmd == medgemma::MG_CMD_NONE) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            continue;
        }
        shm->status.store(medgemma::MG_ST_BUSY, std::memory_order_release);
        shm->error_msg[0] = '\0';

        try {
            if (cmd == medgemma::MG_CMD_SHUTDOWN) {
                shm->status.store(medgemma::MG_ST_OK, std::memory_order_release);
                shm->cmd.store(medgemma::MG_CMD_NONE, std::memory_order_release);
                break;
            } else if (cmd == medgemma::MG_CMD_PING) {
                shm->status.store(medgemma::MG_ST_OK, std::memory_order_release);
            } else if (cmd == medgemma::MG_CMD_RESET_KV) {
                engine.reset_kv();
                shm->cur_seq_len = 0;
                shm->status.store(medgemma::MG_ST_OK, std::memory_order_release);
            } else if (cmd == medgemma::MG_CMD_PREFILL) {
                int32_t top1 = 0;
                double ms = engine.prefill(shm->prompt_ids, shm->num_tokens,
                                           shm->visual_spans, shm->num_visual_spans,
                                           shm->visual_embeds_bf16,
                                           shm->return_logits ? shm->logits : nullptr,
                                           &top1);
                shm->prefill_ms = ms;
                shm->top1_token = top1;
                shm->cur_seq_len = engine.cur_seq_len();
                shm->status.store(medgemma::MG_ST_OK, std::memory_order_release);
            } else if (cmd == medgemma::MG_CMD_DECODE_STEP) {
                int32_t tok = shm->prompt_ids[0];
                int32_t top1 = 0;
                double ms = engine.decode_step(tok, shm->return_logits ? shm->logits : nullptr, &top1);
                shm->decode_ms = ms;
                shm->top1_token = top1;
                shm->cur_seq_len = engine.cur_seq_len();
                shm->status.store(medgemma::MG_ST_OK, std::memory_order_release);
            } else if (cmd == medgemma::MG_CMD_GENERATE) {
                engine.reset_kv();
                medgemma::SamplingParams sp;
                sp.temperature        = shm->temperature;
                sp.top_k              = shm->top_k;
                sp.top_p              = shm->top_p;
                sp.repetition_penalty = (std::isfinite(shm->repetition_penalty) && shm->repetition_penalty > 0.0f)
                                            ? shm->repetition_penalty
                                            : 1.08f;
                sp.max_new_tokens     = shm->max_new_tokens;
                sp.seed               = shm->seed;
                medgemma::Xoroshiro128PP rng(sp.seed);

                const bool fast_top128 = (sp.temperature <= 0.0f || (sp.top_k > 0 && sp.top_k <= 64));
                const bool need_full_prefill = (shm->return_logits != 0u) || !fast_top128;

                int32_t top1 = 0;
                medgemma::p150::MgP150Engine::Top64StepResult top64;
                shm->prefill_ms = engine.prefill(shm->prompt_ids, shm->num_tokens,
                                                 shm->visual_spans, shm->num_visual_spans,
                                                 shm->visual_embeds_bf16,
                                                 need_full_prefill ? logits.data() : nullptr,
                                                 &top1, &top64);
                if (shm->return_logits) {
                    std::memcpy(shm->logits, logits.data(), logits.size() * sizeof(float));
                }

                auto t_dec0 = std::chrono::steady_clock::now();
                std::vector<int32_t> rep_history;
                rep_history.reserve(256u);
                auto has_repeat_cycle = [&](int32_t cur_len) -> bool {
                    if (cur_len < 24) return false;
                    for (int32_t p = 1; p <= 128; ++p) {
                        const int32_t reps = std::max<int32_t>(3, (24 + p - 1) / p);
                        if (cur_len < p * reps) continue;
                        bool match = true;
                        const int32_t base = cur_len - p * reps;
                        for (int32_t off = 0; off < p * (reps - 1); ++off) {
                            if (shm->generated_ids[base + off] != shm->generated_ids[base + off + p]) {
                                match = false;
                                break;
                            }
                        }
                        if (match) return true;
                    }
                    return false;
                };
                int32_t n_gen = 0;
                int32_t max_new = std::max(1, std::min(shm->max_new_tokens,
                                                       medgemma::ModelSpec::kMaxContextCeiling - shm->num_tokens));
                for (int32_t s = 0; s < max_new; ++s) {
                    int32_t next_tok = fast_top128
                        ? medgemma::p150::MgP150Engine::sample_top128(top64, sp, rng, &rep_history, &rep_exempt)
                        : medgemma::sample_logits(logits.data(), spec.vocab_size, sp, rng, &rep_history, &rep_exempt);
                    shm->generated_ids[n_gen++] = next_tok;
                    rep_history.push_back(next_tok);
                    if (rep_history.size() > 256u) {
                        rep_history.erase(rep_history.begin(),
                                          rep_history.begin() + static_cast<std::ptrdiff_t>(rep_history.size() - 256u));
                    }
                    if (next_tok == spec.eos_token_id ||
                        next_tok == spec.eot_token_id ||
                        next_tok == spec.etr_token_id ||
                        has_repeat_cycle(n_gen) ||
                        s + 1 >= max_new) {
                        break;
                    }
                    engine.decode_step(next_tok, fast_top128 ? nullptr : logits.data(), &top1, &top64);
                }
                auto t_dec1 = std::chrono::steady_clock::now();
                shm->decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
                shm->num_generated = n_gen;
                shm->top1_token = shm->generated_ids[0];
                shm->cur_seq_len = engine.cur_seq_len();
                shm->status.store(medgemma::MG_ST_OK, std::memory_order_release);
            } else {
                std::snprintf(shm->error_msg, sizeof(shm->error_msg), "Unsupported P150 IPC cmd %u", cmd);
                shm->status.store(medgemma::MG_ST_ERROR, std::memory_order_release);
            }
        } catch (const std::exception& e) {
            std::snprintf(shm->error_msg, sizeof(shm->error_msg), "%s", e.what());
            shm->status.store(medgemma::MG_ST_ERROR, std::memory_order_release);
        }
        shm->cmd.store(medgemma::MG_CMD_NONE, std::memory_order_release);
    }

    shm->worker_ready = 0u;
    ::munmap(mapped, sizeof(medgemma::MgP150ShmArena));
    ::shm_unlink(opts.shm_name.c_str());
    return 0;
}
