// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 SHM IPC Client for 2x Blackhole P150A MedGemma 2 Worker (--mode p150).
#pragma once

#include "../p150/mg_p150_shm.hpp"
#include "mg_config.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace medgemma {

struct VisualSpan {
    int pos_start = 0;
    int num_tokens = 0;
    const uint16_t* embeddings_bf16 = nullptr; // [num_tokens * hidden_size]
};

struct P150GenerateResult {
    std::vector<int32_t> generated_ids;
    double prefill_ms = 0.0;
    double decode_ms  = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s  = 0.0;
    int prompt_tokens = 0;
};

class MgP150Client {
public:
    MgP150Client() = default;
    ~MgP150Client() { disconnect(); }
    MgP150Client(const MgP150Client&) = delete;
    MgP150Client& operator=(const MgP150Client&) = delete;

    void connect(const std::string& shm_name = "/medgemma2_p150_ipc", int timeout_ms = 120000) {
        disconnect();
        const auto t0 = std::chrono::steady_clock::now();
        while (true) {
            int fd = ::shm_open(shm_name.c_str(), O_RDWR, 0600);
            if (fd >= 0) {
                void* p = ::mmap(nullptr, sizeof(MgP150ShmArena), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                ::close(fd);
                if (p != MAP_FAILED) {
                    auto* a = static_cast<MgP150ShmArena*>(p);
                    if (a->magic == kMgP150ShmMagic && a->worker_ready == 1u) {
                        shm_ = a;
                        shm_name_ = shm_name;
                        return;
                    }
                    ::munmap(p, sizeof(MgP150ShmArena));
                }
            }
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0).count();
            if (ms > timeout_ms) {
                throw std::runtime_error("MgP150Client: timed out waiting for worker at " + shm_name);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    void disconnect() noexcept {
        if (shm_) {
            ::munmap(shm_, sizeof(MgP150ShmArena));
            shm_ = nullptr;
        }
    }

    bool connected() const noexcept { return shm_ != nullptr && shm_->worker_ready == 1u; }
    const MgP150ShmArena& arena() const { return *shm_; }

    void send_and_wait(MgP150Cmd cmd) {
        if (!connected()) throw std::runtime_error("MgP150Client: not connected");
        shm_->status.store(MG_ST_IDLE, std::memory_order_release);
        shm_->cmd.store(uint32_t(cmd), std::memory_order_release);
        while (shm_->cmd.load(std::memory_order_acquire) != MG_CMD_NONE) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        const uint32_t st = shm_->status.load(std::memory_order_acquire);
        if (st == MG_ST_ERROR) {
            throw std::runtime_error(std::string("P150 worker error: ") + shm_->error_msg);
        }
    }

    double prefill(const std::vector<int32_t>& prompt_ids,
                   const std::vector<VisualSpan>* visual_spans,
                   std::vector<float>& logits_out,
                   int32_t* top1_out = nullptr) {
        if (prompt_ids.size() > size_t(ModelSpec::kMaxContextCeiling)) {
            throw std::runtime_error("MgP150Client: prompt exceeds kMaxContextCeiling");
        }
        shm_->num_tokens = int32_t(prompt_ids.size());
        std::memcpy(shm_->prompt_ids, prompt_ids.data(), prompt_ids.size() * sizeof(int32_t));
        pack_visual_spans(visual_spans);
        shm_->return_logits = 1u;
        send_and_wait(MG_CMD_PREFILL);
        const size_t vsz = size_t(shm_->vocab_size ? shm_->vocab_size : uint32_t(ModelSpec::kMaxVocabCeiling));
        logits_out.assign(shm_->logits, shm_->logits + vsz);
        if (top1_out) *top1_out = shm_->top1_token;
        return shm_->prefill_ms;
    }

    P150GenerateResult generate_standalone(const std::vector<int32_t>& prompt_ids,
                                           const std::vector<VisualSpan>* visual_spans,
                                           const SamplingParams& sp,
                                           std::vector<float>* step0_logits_out = nullptr) {
        if (prompt_ids.size() > size_t(ModelSpec::kMaxContextCeiling)) {
            throw std::runtime_error("MgP150Client: prompt exceeds kMaxContextCeiling");
        }
        shm_->num_tokens = int32_t(prompt_ids.size());
        std::memcpy(shm_->prompt_ids, prompt_ids.data(), prompt_ids.size() * sizeof(int32_t));
        pack_visual_spans(visual_spans);
        shm_->temperature = sp.temperature;
        shm_->top_k = sp.top_k;
        shm_->top_p = sp.top_p;
        shm_->repetition_penalty = sp.repetition_penalty;
        shm_->max_new_tokens = sp.max_new_tokens;
        shm_->seed = sp.seed;
        shm_->return_logits = step0_logits_out ? 1u : 0u;
        send_and_wait(MG_CMD_GENERATE);

        P150GenerateResult res;
        res.prompt_tokens = int(prompt_ids.size());
        res.prefill_ms = shm_->prefill_ms;
        res.decode_ms = shm_->decode_ms;
        res.prefill_tok_s = (res.prefill_ms > 0.0) ? (1000.0 * double(res.prompt_tokens) / res.prefill_ms) : 0.0;
        const int32_t n_gen = std::max(0, std::min(shm_->num_generated, int32_t(ModelSpec::kMaxContextCeiling)));
        res.generated_ids.assign(shm_->generated_ids, shm_->generated_ids + n_gen);
        res.decode_tok_s = (res.decode_ms > 0.0 && !res.generated_ids.empty())
                               ? (1000.0 * double(res.generated_ids.size()) / res.decode_ms) : 0.0;
        if (step0_logits_out) {
            const size_t vsz = size_t(shm_->vocab_size ? shm_->vocab_size : uint32_t(ModelSpec::kMaxVocabCeiling));
            step0_logits_out->assign(shm_->logits, shm_->logits + vsz);
        }
        return res;
    }

    void shutdown_worker() {
        if (connected()) send_and_wait(MG_CMD_SHUTDOWN);
        disconnect();
    }

private:
    void pack_visual_spans(const std::vector<VisualSpan>* spans) {
        shm_->num_visual_spans = 0;
        shm_->num_visual_tokens = 0;
        if (!spans || spans->empty()) return;
        const int h = int(shm_->hidden_size ? shm_->hidden_size : uint32_t(ModelSpec::kMaxHiddenCeiling));
        int cur_tok_off = 0;
        int n_sp = 0;
        for (const auto& sp : *spans) {
            if (n_sp >= MgP150ShmArena::kMaxVisualSpans) break;
            if (!sp.embeddings_bf16 || sp.num_tokens <= 0) continue;
            if (cur_tok_off + sp.num_tokens > MgP150ShmArena::kMaxVisualTokens) {
                throw std::runtime_error("MgP150Client: visual spans exceed kMaxVisualTokens");
            }
            shm_->visual_spans[n_sp].pos_start = sp.pos_start;
            shm_->visual_spans[n_sp].num_tokens = sp.num_tokens;
            shm_->visual_spans[n_sp].embed_offset = uint32_t(cur_tok_off);
            std::memcpy(shm_->visual_embeds_bf16 + size_t(cur_tok_off) * size_t(h),
                        sp.embeddings_bf16,
                        size_t(sp.num_tokens) * size_t(h) * sizeof(uint16_t));
            cur_tok_off += sp.num_tokens;
            ++n_sp;
        }
        shm_->num_visual_spans = n_sp;
        shm_->num_visual_tokens = cur_tok_off;
    }

    MgP150ShmArena* shm_ = nullptr;
    std::string shm_name_;
};

} // namespace medgemma
