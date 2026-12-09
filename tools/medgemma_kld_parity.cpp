// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 / HIP (64, 262144) KLD(BF16 || WHT128-HLUT4) Parity Evaluator
// against 0e85931b Cloud TPU v6e BF16 oracle receipts for MedGemma 2 (26B-A4B & E4B).
// Zero Python anywhere. U-PDCA-13 compliant (numeric/structural telemetry only).

#include "mg_config.hpp"
#include "mg_json.hpp"
#include "mg_mi50_runtime.hpp"
#include "mg_safetensors_writer.hpp"
#include "mg_vit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

// Exact NumPy SeedSequence + PCG64 (XSL-RR-128-64) + bounded uint32 + next_double
class NumpyPcg64 {
public:
    explicit NumpyPcg64(uint32_t seed) {
        // NumPy SeedSequence(seed) -> 4x uint32 pool -> generate_state(4, uint32)
        constexpr uint32_t kInitA = 0x43b0d7e5u;
        constexpr uint32_t kMultA = 0x931e8875u;
        constexpr uint32_t kInitB = 0x8b51f9ddu;
        constexpr uint32_t kMultB = 0x58f38dedu;
        constexpr uint32_t kMixL  = 0xca01f9ddu;
        constexpr uint32_t kMixR  = 0x4973f715u;

        uint32_t hc = kInitA;
        auto hashmix = [&](uint32_t v) -> uint32_t {
            v ^= hc;
            hc *= kMultA;
            v *= hc;
            v ^= (v >> 16);
            return v;
        };
        auto mix = [&](uint32_t x, uint32_t y) -> uint32_t {
            uint32_t r = kMixL * x - kMixR * y;
            r ^= (r >> 16);
            return r;
        };

        uint32_t mixer[4]{};
        mixer[0] = hashmix(seed);
        for (int i = 1; i < 4; ++i) mixer[i] = hashmix(0u);
        for (int s = 0; s < 4; ++s) {
            for (int d = 0; d < 4; ++d) {
                if (s != d) mixer[d] = mix(mixer[d], hashmix(mixer[s]));
            }
        }

        uint32_t w[8]{};
        uint32_t hc_b = kInitB;
        for (int i = 0; i < 8; ++i) {
            uint32_t dv = mixer[i % 4] ^ hc_b;
            hc_b *= kMultB;
            dv *= hc_b;
            dv ^= (dv >> 16);
            w[i] = dv;
        }
        uint64_t q[4]{};
        for (int i = 0; i < 4; ++i) {
            q[i] = uint64_t(w[2 * i]) | (uint64_t(w[2 * i + 1]) << 32);
        }
        const __uint128_t init_state = (static_cast<__uint128_t>(q[0]) << 64) | q[1];
        const __uint128_t init_inc   = (static_cast<__uint128_t>(q[2]) << 64) | q[3];
        state_ = 0;
        inc_ = (init_inc << 1) | 1u;
        step();
        state_ += init_state;
        step();
    }

    uint64_t next_u64() noexcept {
        step();
        const uint64_t x = static_cast<uint64_t>(state_ >> 64) ^ static_cast<uint64_t>(state_);
        const unsigned rot = static_cast<unsigned>(state_ >> 122);
        return (rot == 0u) ? x : ((x >> rot) | (x << (64u - rot)));
    }

    uint32_t next_u32() noexcept {
        if (!has_u32_) {
            u32_buf_ = next_u64();
            has_u32_ = true;
            return static_cast<uint32_t>(u32_buf_);
        }
        has_u32_ = false;
        return static_cast<uint32_t>(u32_buf_ >> 32);
    }

    double next_double() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    double uniform(double lo, double hi) noexcept {
        return lo + (hi - lo) * next_double();
    }

    // Matches NumPy Generator.integers (use_masked=False -> Lemire uint32) for [low, high)
    int32_t bounded_i32(int32_t low, int32_t high) noexcept {
        const uint32_t rng = static_cast<uint32_t>(high - low - 1);
        const uint32_t s = rng + 1u;
        uint64_t m = static_cast<uint64_t>(next_u32()) * static_cast<uint64_t>(s);
        uint32_t leftover = static_cast<uint32_t>(m);
        if (leftover < s) {
            const uint32_t t = (-s) % s;
            while (leftover < t) {
                m = static_cast<uint64_t>(next_u32()) * static_cast<uint64_t>(s);
                leftover = static_cast<uint32_t>(m);
            }
        }
        return low + static_cast<int32_t>(m >> 32);
    }

private:
    void step() noexcept {
        constexpr __uint128_t kMult =
            (static_cast<__uint128_t>(0x2360ed051fc65da4ULL) << 64) | 0x4385df649fccf645ULL;
        state_ = state_ * kMult + inc_;
    }

    __uint128_t state_ = 0;
    __uint128_t inc_   = 0;
    uint64_t u32_buf_  = 0;
    bool has_u32_      = false;
};

medgemma::RgbImage make_calibrated_slitlamp_phantom(int size = 720) {
    medgemma::RgbImage img;
    img.width = size;
    img.height = size;
    std::vector<float> buf(static_cast<size_t>(size) * size * 3u, 0.0f);

    const float half = static_cast<float>(size) * 0.5f;
    for (int y = 0; y < size; ++y) {
        const float cy = (static_cast<float>(y) - half) / half;
        for (int x = 0; x < size; ++x) {
            const float cx = (static_cast<float>(x) - half) / half;
            const float r = std::sqrt(cx * cx + cy * cy);
            const float flush = std::exp(-((r - 0.72f) * (r - 0.72f)) / (2.0f * 0.055f * 0.055f));

            float c0 = 18.0f + 95.0f * flush;
            float c1 = 10.0f + 18.0f * flush;
            float c2 = 12.0f + 14.0f * flush;

            const float iris_m = std::clamp((r - 0.27f) * 35.0f, 0.0f, 1.0f) *
                                 std::clamp((0.67f - r) * 35.0f, 0.0f, 1.0f);
            const float ang = std::atan2(cy, cx);
            const float iris_tex = 0.85f + 0.15f * std::cos(24.0f * ang);
            c0 += iris_m * 54.0f * iris_tex;
            c1 += iris_m * 44.0f * iris_tex;
            c2 += iris_m * 30.0f * iris_tex;

            const float beam_u = 0.866f * cx + 0.500f * cy;
            const float c_arc = std::exp(-((beam_u + 0.16f) * (beam_u + 0.16f)) / (2.0f * 0.022f * 0.022f)) *
                                std::clamp((0.70f - r) * 20.0f, 0.0f, 1.0f);
            const float flare = std::exp(-((beam_u - 0.02f) * (beam_u - 0.02f)) / (2.0f * 0.095f * 0.095f)) *
                                std::clamp((0.56f - r) * 15.0f, 0.0f, 1.0f);
            c0 += 135.0f * c_arc + 48.0f * flare;
            c1 += 148.0f * c_arc + 54.0f * flare;
            c2 += 162.0f * c_arc + 64.0f * flare;

            const size_t idx = (static_cast<size_t>(y) * size + x) * 3u;
            buf[idx + 0] = c0;
            buf[idx + 1] = c1;
            buf[idx + 2] = c2;
        }
    }

    NumpyPcg64 rng(20261203u);
    for (int i = 0; i < 22; ++i) {
        const float px = static_cast<float>(rng.uniform(-0.12, 0.16));
        const float py = static_cast<float>(rng.uniform(-0.22, 0.22));
        for (int y = 0; y < size; ++y) {
            const float cy = (static_cast<float>(y) - half) / half;
            for (int x = 0; x < size; ++x) {
                const float cx = (static_cast<float>(x) - half) / half;
                const float d2 = (cx - px) * (cx - px) + (cy - py) * (cy - py);
                const float cell = std::exp(-(d2 / (2.0f * 0.0055f * 0.0055f)));
                const size_t idx = (static_cast<size_t>(y) * size + x) * 3u;
                buf[idx + 0] += 180.0f * cell;
                buf[idx + 1] += 190.0f * cell;
                buf[idx + 2] += 205.0f * cell;
            }
        }
    }
    for (int i = 0; i < 28; ++i) {
        const double py_d = rng.uniform(0.18, 0.54);
        const double span = 0.28 * ((py_d - 0.14) / 0.42);
        const float py = static_cast<float>(py_d);
        const float px = static_cast<float>(rng.uniform(-span, span));
        for (int y = 0; y < size; ++y) {
            const float cy = (static_cast<float>(y) - half) / half;
            for (int x = 0; x < size; ++x) {
                const float cx = (static_cast<float>(x) - half) / half;
                const float d2 = (cx - px) * (cx - px) + (cy - py) * (cy - py);
                const float kp = std::exp(-(d2 / (2.0f * 0.0075f * 0.0075f)));
                const size_t idx = (static_cast<size_t>(y) * size + x) * 3u;
                buf[idx + 0] += 145.0f * kp;
                buf[idx + 1] += 138.0f * kp;
                buf[idx + 2] += 128.0f * kp;
            }
        }
    }

    img.rgb.resize(buf.size());
    for (size_t i = 0; i < buf.size(); ++i) {
        const float v = std::clamp(std::rintf(buf[i]), 0.0f, 255.0f);
        img.rgb[i] = static_cast<uint8_t>(v);
    }
    return img;
}

std::vector<std::vector<int32_t>> make_disjoint_64_probes(int vocab_size = 262144) {
    NumpyPcg64 rng(20261206u);
    std::vector<std::vector<int32_t>> probes(64, std::vector<int32_t>(16));
    for (int i = 0; i < 64; ++i) {
        probes[size_t(i)][0] = 2;   // BOS
        probes[size_t(i)][1] = 105; // <|turn>
        for (int j = 2; j < 16; ++j) {
            probes[size_t(i)][size_t(j)] = rng.bounded_i32(256, vocab_size - 8192);
        }
    }
    return probes;
}

bool load_oracle_f32(const std::string& path, size_t n_probes, size_t vocab, std::vector<float>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const auto sz = ifs.tellg();
    if (sz != static_cast<std::streamoff>(n_probes * vocab * sizeof(float))) return false;
    out.resize(n_probes * vocab);
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

struct ParityMetrics {
    double kld_mean = 0.0;
    double kld_max = 0.0;
    double kld_p95 = 0.0;
    double cosine_mean = 0.0;
    double logit_sqnr_db = 0.0;
    int top1_matches = 0;
    int top1_matches_text56 = 0;
    int top5_matches = 0;
    std::vector<int> top1_head8;
    std::vector<int> oracle_top1_head8;
};

ParityMetrics compute_kld_metrics(const float* p_logits, const float* q_logits, size_t n_probes, size_t vocab) {
    ParityMetrics m;
    std::vector<double> kls(n_probes, 0.0);
    double cos_sum = 0.0;
    double sig_pow = 0.0, err_pow = 0.0;

    for (size_t i = 0; i < n_probes; ++i) {
        const float* pr = p_logits + i * vocab;
        const float* qr = q_logits + i * vocab;

        double pmax = -1e300, qmax = -1e300;
        int p_top1 = 0, q_top1 = 0;
        double dot = 0.0, pn2 = 0.0, qn2 = 0.0;
        for (size_t v = 0; v < vocab; ++v) {
            const double pv = static_cast<double>(pr[v]);
            const double qv = static_cast<double>(qr[v]);
            if (pv > pmax) { pmax = pv; p_top1 = static_cast<int>(v); }
            if (qv > qmax) { qmax = qv; q_top1 = static_cast<int>(v); }
            dot += pv * qv;
            pn2 += pv * pv;
            qn2 += qv * qv;
            sig_pow += pv * pv;
            const double df = pv - qv;
            err_pow += df * df;
        }
        if (i < 8) {
            m.oracle_top1_head8.push_back(p_top1);
            m.top1_head8.push_back(q_top1);
        }
        if (p_top1 == q_top1) {
            ++m.top1_matches;
            if (i >= 8) ++m.top1_matches_text56;
        }
        // Check if q_top1 is in oracle top-5
        int better = 0;
        const double p_at_qtop = static_cast<double>(pr[q_top1]);
        for (size_t v = 0; v < vocab; ++v) {
            if (static_cast<double>(pr[v]) > p_at_qtop) ++better;
        }
        if (better < 5) ++m.top5_matches;

        cos_sum += dot / (std::sqrt(pn2 * qn2) + 1e-30);

        double sum_ep = 0.0, sum_eq = 0.0;
        for (size_t v = 0; v < vocab; ++v) {
            sum_ep += std::exp(static_cast<double>(pr[v]) - pmax);
            sum_eq += std::exp(static_cast<double>(qr[v]) - qmax);
        }
        const double lse_p = pmax + std::log(sum_ep);
        const double lse_q = qmax + std::log(sum_eq);

        double kl = 0.0;
        for (size_t v = 0; v < vocab; ++v) {
            const double lp = static_cast<double>(pr[v]) - lse_p;
            const double lq = static_cast<double>(qr[v]) - lse_q;
            kl += std::exp(lp) * (lp - lq);
        }
        kls[i] = std::max(0.0, kl);
    }

    double kl_sum = 0.0;
    for (double x : kls) kl_sum += x;
    std::vector<double> sorted = kls;
    std::sort(sorted.begin(), sorted.end());

    m.kld_mean = kl_sum / static_cast<double>(n_probes);
    m.kld_max = sorted.back();
    m.kld_p95 = sorted[std::min(sorted.size() - 1, size_t(std::floor(0.95 * double(n_probes - 1))))];
    m.cosine_mean = cos_sum / static_cast<double>(n_probes);
    m.logit_sqnr_db = 10.0 * std::log10((sig_pow + 1e-30) / (err_pow + 1e-30));
    return m;
}

bool eval_model_64(const std::string& model_dir,
                   const std::vector<int>& gpus,
                   const medgemma::RgbImage& phantom,
                   const std::vector<std::vector<int32_t>>& probes,
                   std::vector<float>& out_logits_64,
                   std::string& err,
                   bool long_ctx = false,
                   ParityMetrics* out_long_ctx = nullptr)
{
    medgemma::ModelSpec spec = medgemma::ModelSpec::from_config_json(model_dir + "/config.json", 4096);
    spec.mm_tokens_per_image = 272; // Match 48x51 -> 272 pooled tokens on 720x720 phantom

    medgemma::MgMi50Runtime rt;
    if (!rt.init(model_dir, spec, gpus, 4096, err)) return false;

    std::vector<uint16_t> vis_emb;
    int n_vis = 0;
    if (!rt.encode_image(phantom, vis_emb, err, &n_vis)) return false;

    out_logits_64.resize(64u * static_cast<size_t>(spec.vocab_size));
    for (size_t pi = 0; pi < 64u; ++pi) {
        std::vector<int32_t> tok_ids;
        std::vector<medgemma::VisualSpanHost> vspans;
        if (pi < 8u) {
            tok_ids.push_back(spec.bos_token_id);
            tok_ids.push_back(spec.boi_token_id);
            for (int k = 0; k < n_vis; ++k) tok_ids.push_back(spec.image_token_id);
            tok_ids.push_back(spec.eoi_token_id);
            for (size_t j = 2; j < probes[pi].size(); ++j) tok_ids.push_back(probes[pi][j]);

            medgemma::VisualSpanHost vs;
            vs.token_offset = 2;
            vs.num_tokens = n_vis;
            vs.embeds_bf16 = vis_emb;
            vspans.push_back(std::move(vs));
        } else {
            tok_ids = probes[pi];
        }

        std::vector<float> logits;
        if (!rt.forward_logits(tok_ids, vspans, logits, err)) return false;
        std::memcpy(out_logits_64.data() + pi * static_cast<size_t>(spec.vocab_size),
                    logits.data(), static_cast<size_t>(spec.vocab_size) * sizeof(float));
    }

    if (long_ctx && out_long_ctx != nullptr) {
        std::vector<int32_t> long_ids;
        long_ids.reserve(2056u);
        long_ids.push_back(spec.bos_token_id);
        for (size_t idx = 1; idx < 2056u; ++idx) {
            const auto& pr = probes[8u + (idx % 56u)];
            long_ids.push_back(pr[idx % pr.size()]);
        }
        std::vector<float> logits_pf, logits_dec;
        if (!rt.forward_logits(long_ids, {}, logits_pf, err)) return false;
        if (!rt.forward_logits_decode_last(long_ids, {}, logits_dec, err)) return false;
        *out_long_ctx = compute_kld_metrics(logits_pf.data(), logits_dec.data(), 1u, static_cast<size_t>(spec.vocab_size));
    }

    rt.shutdown();
    return true;
}

medgemma::JsonValue metrics_to_json(const ParityMetrics& m) {
    using medgemma::JsonValue;
    JsonValue j = JsonValue::make_object();
    j.set("kld_mean", m.kld_mean);
    j.set("kld_p95", m.kld_p95);
    j.set("kld_max", m.kld_max);
    j.set("cosine_mean", m.cosine_mean);
    j.set("logit_sqnr_db", m.logit_sqnr_db);
    j.set("top1_matches_64", static_cast<int64_t>(m.top1_matches));
    j.set("top1_matches_text56", static_cast<int64_t>(m.top1_matches_text56));
    j.set("top5_matches_64", static_cast<int64_t>(m.top5_matches));
    JsonValue oh8 = JsonValue::make_array();
    for (int v : m.oracle_top1_head8) oh8.push(static_cast<int64_t>(v));
    JsonValue th8 = JsonValue::make_array();
    for (int v : m.top1_head8) th8.push(static_cast<int64_t>(v));
    j.set("oracle_top1_head8", std::move(oh8));
    j.set("eval_top1_head8", std::move(th8));
    return j;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_json = "/data/uveitis-triad-20261203/study/receipts/medgemma2_hlut4_kld_parity.json";
    std::string oracle_e4b = "/data/uveitis-triad-20261203/study/receipts/hf_modeling_gemma4_e4b_oracle_64.f32";
    std::string oracle_26b = "/data/uveitis-triad-20261203/study/receipts/hf_modeling_gemma4_26b_a4b_oracle_64.f32";
    std::string oracle_label = "transformers.models.gemma4.modeling_gemma4_cpu_bf16";
    std::string dump_phantom_path;
    std::vector<int> gpus_26b = {0, 2, 4};
    std::vector<int> gpus_e4b = {0};
    bool eval_bf16_mi50 = true;
    bool eval_hlut4 = true;
    bool e4b_tp3 = false;
    bool long_ctx = false;
    bool legacy_tpu_f32 = true;
    std::string only_key;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) {
            out_json = argv[++i];
        } else if (a == "--oracle-e4b" && i + 1 < argc) {
            oracle_e4b = argv[++i];
        } else if (a == "--oracle-26b" && i + 1 < argc) {
            oracle_26b = argv[++i];
        } else if (a == "--oracle-label" && i + 1 < argc) {
            oracle_label = argv[++i];
        } else if (a == "--dump-phantom" && i + 1 < argc) {
            dump_phantom_path = argv[++i];
        } else if (a == "--legacy-tpu-f32") {
            legacy_tpu_f32 = true;
        } else if (a == "--no-legacy-tpu-f32") {
            legacy_tpu_f32 = false;
        } else if (a == "--skip-bf16-mi50") {
            eval_bf16_mi50 = false;
        } else if (a == "--bf16-only") {
            eval_hlut4 = false;
            eval_bf16_mi50 = true;
        } else if (a == "--e4b-tp3") {
            e4b_tp3 = true;
        } else if (a == "--long-ctx") {
            long_ctx = true;
        } else if (a == "--only" && i + 1 < argc) {
            only_key = argv[++i];
        } else if (a == "--gpus" && i + 1 < argc) {
            gpus_26b.clear();
            std::istringstream ss(argv[++i]);
            std::string item;
            while (std::getline(ss, item, ',')) gpus_26b.push_back(std::stoi(item));
            if (!gpus_26b.empty()) gpus_e4b = {gpus_26b[0]};
        } else if (a == "--help" || a == "-h") {
            std::cout << "Usage: medgemma_kld_parity [--out <receipt.json>] [--oracle-e4b <f32>] [--oracle-26b <f32>] "
                         "[--oracle-label <str>] [--dump-phantom <rgb>] [--legacy-tpu-f32] [--gpus 0,2,4] "
                         "[--skip-bf16-mi50] [--bf16-only] [--e4b-tp3] [--long-ctx] [--only e4b|26b]\n";
            return 0;
        }
    }
    if (e4b_tp3 && gpus_26b.size() >= 3) {
        gpus_e4b = gpus_26b;
    }

    const auto phantom = make_calibrated_slitlamp_phantom(720);
    if (!dump_phantom_path.empty()) {
        std::ofstream pofs(dump_phantom_path, std::ios::binary | std::ios::trunc);
        if (!pofs.is_open()) {
            std::cerr << "[medgemma_kld_parity] failed writing phantom RGB: " << dump_phantom_path << "\n";
            return 1;
        }
        pofs.write(reinterpret_cast<const char*>(phantom.rgb.data()),
                   static_cast<std::streamsize>(phantom.rgb.size()));
        pofs.close();
        medgemma::Sha256 psha;
        psha.update(phantom.rgb.data(), phantom.rgb.size());
        std::cout << "[medgemma_kld_parity] dumped phantom=" << dump_phantom_path
                  << " bytes=" << phantom.rgb.size() << " sha256=" << psha.final_hex() << "\n";
        return 0;
    }

    medgemma::Sha256 psha;
    psha.update(phantom.rgb.data(), phantom.rgb.size());
    const std::string phantom_hex = psha.final_hex();
    const auto probes = make_disjoint_64_probes(262144);

    std::cout << "[medgemma_kld_parity] phantom_sha256=" << phantom_hex
              << " oracle_source=" << oracle_label << "\n" << std::flush;

    struct SuiteCfg {
        std::string key;
        std::string model_id;
        std::string bf16_dir;
        std::string hlut4_dir;
        std::string oracle_f32;
        std::string legacy_tpu_f32_path;
        std::vector<int> gpus;
    };

    const std::vector<SuiteCfg> suites = {
        {
            "medgemma_2_e4b",
            "google/medgemma-2-e4b-it",
            "/data/uveitis-triad-20261203/models/medgemma-2-E4B-it",
            "/data/uveitis-triad-20261203/models/MedGemma-2-E4B-IT-WHT128-HLUT4",
            oracle_e4b,
            "/data/uveitis-triad-20261203/study/tpu_receipts/medgemma2_e4b_v6e1/bf16_oracle_logits_64.f32",
            gpus_e4b
        },
        {
            "medgemma_2_26b_a4b",
            "google/medgemma-2-26b-a4b-it",
            "/data/uveitis-triad-20261203/models/medgemma-2-26B-A4B-it",
            "/data/uveitis-triad-20261203/models/MedGemma-2-26B-A4B-IT-WHT128-HLUT4",
            oracle_26b,
            "/data/uveitis-triad-20261203/study/tpu_receipts/medgemma2_26b_a4b_v6e8/bf16_oracle_logits_64.f32",
            gpus_26b
        }
    };

    const bool is_hf_oracle = (oracle_label.find("modeling_gemma4") != std::string::npos ||
                               oracle_label.find("hf") != std::string::npos);
    const std::string key_vs_hlut4 = is_hf_oracle ? "hf_bf16_oracle_vs_wht128_hlut4" : "tpu_bf16_oracle_vs_wht128_hlut4";
    const std::string key_vs_mi50  = is_hf_oracle ? "hf_bf16_oracle_vs_mi50_bf16"    : "tpu_bf16_oracle_vs_mi50_bf16";
    const char* tag_prefix         = is_hf_oracle ? "HF_BF16" : "TPU_BF16";

    using medgemma::JsonValue;
    JsonValue root = JsonValue::make_object();
    root.set("schema", std::string("medgemma2_hlut4_kld_parity_v2"));
    root.set("oracle_source", oracle_label);
    root.set("probes", static_cast<int64_t>(64));
    root.set("vocab_size", static_cast<int64_t>(262144));
    root.set("slitlamp_phantom_sha256", phantom_hex);

    bool all_ok = true;
    for (const auto& s : suites) {
        if (!only_key.empty() && s.key.find(only_key) == std::string::npos) continue;
        std::vector<float> oracle_logits;
        if (!load_oracle_f32(s.oracle_f32, 64u, 262144u, oracle_logits)) {
            std::cerr << "[medgemma_kld_parity] failed loading oracle: " << s.oracle_f32 << "\n";
            return 1;
        }
        const std::string oracle_sha = medgemma::Sha256::file_hex(s.oracle_f32);

        JsonValue sj = JsonValue::make_object();
        sj.set("model_id", s.model_id);
        sj.set("oracle_f32_path", s.oracle_f32);
        sj.set("oracle_f32_sha256", oracle_sha);

        std::string err;
        std::vector<float> hlut4_logits;
        std::vector<float> bf16_logits;
        ParityMetrics m_oracle_vs_hlut4;
        ParityMetrics m_oracle_vs_mi50;
        ParityMetrics m_long_ctx;
        bool has_long_ctx = false;
        if (eval_hlut4) {
            if (!eval_model_64(s.hlut4_dir, s.gpus, phantom, probes, hlut4_logits, err,
                               long_ctx && !eval_bf16_mi50, &m_long_ctx)) {
                std::cerr << "[medgemma_kld_parity] HLUT4 eval failed for " << s.key << ": " << err << "\n";
                return 1;
            }
            if (long_ctx && !eval_bf16_mi50) has_long_ctx = true;
            m_oracle_vs_hlut4 = compute_kld_metrics(oracle_logits.data(), hlut4_logits.data(), 64u, 262144u);
            sj.set(key_vs_hlut4, metrics_to_json(m_oracle_vs_hlut4));
        }

        if (eval_bf16_mi50) {
            if (!eval_model_64(s.bf16_dir, s.gpus, phantom, probes, bf16_logits, err,
                               long_ctx, &m_long_ctx)) {
                std::cerr << "[medgemma_kld_parity] MI50 BF16 eval failed for " << s.key << ": " << err << "\n";
                return 1;
            }
            if (long_ctx) has_long_ctx = true;
            m_oracle_vs_mi50 = compute_kld_metrics(oracle_logits.data(), bf16_logits.data(), 64u, 262144u);
            sj.set(key_vs_mi50, metrics_to_json(m_oracle_vs_mi50));
            if (eval_hlut4) {
                const auto m_mi50_vs_hlut4 = compute_kld_metrics(bf16_logits.data(), hlut4_logits.data(), 64u, 262144u);
                sj.set("mi50_bf16_vs_wht128_hlut4", metrics_to_json(m_mi50_vs_hlut4));
                std::printf(
                    "[KLD-PARITY %s] kld(%s||HLUT4)=%.6f (max=%.6f, top1=%d/64, text56=%d/56, cos=%.6f) | "
                    "kld(MI50_BF16||HLUT4)=%.6f (top1=%d/64, cos=%.6f) | kld(%s||MI50_BF16)=%.6f (top1=%d/64, text56=%d/56, cos=%.6f)\n",
                    s.key.c_str(), tag_prefix,
                    m_oracle_vs_hlut4.kld_mean, m_oracle_vs_hlut4.kld_max, m_oracle_vs_hlut4.top1_matches,
                    m_oracle_vs_hlut4.top1_matches_text56, m_oracle_vs_hlut4.cosine_mean,
                    m_mi50_vs_hlut4.kld_mean, m_mi50_vs_hlut4.top1_matches, m_mi50_vs_hlut4.cosine_mean,
                    tag_prefix, m_oracle_vs_mi50.kld_mean, m_oracle_vs_mi50.top1_matches,
                    m_oracle_vs_mi50.top1_matches_text56, m_oracle_vs_mi50.cosine_mean);
            } else {
                std::printf(
                    "[KLD-PARITY %s BF16-ONLY] kld(%s||MI50_BF16)=%.6f (max=%.6f, top1=%d/64, text56=%d/56, top5=%d/64, cos=%.6f, sqnr=%.2f dB)\n",
                    s.key.c_str(), tag_prefix,
                    m_oracle_vs_mi50.kld_mean, m_oracle_vs_mi50.kld_max,
                    m_oracle_vs_mi50.top1_matches, m_oracle_vs_mi50.top1_matches_text56,
                    m_oracle_vs_mi50.top5_matches, m_oracle_vs_mi50.cosine_mean, m_oracle_vs_mi50.logit_sqnr_db);
            }
        } else if (eval_hlut4) {
            std::printf(
                "[KLD-PARITY %s] kld(%s||HLUT4)=%.6f (max=%.6f, top1=%d/64, text56=%d/56, cos=%.6f)\n",
                s.key.c_str(), tag_prefix,
                m_oracle_vs_hlut4.kld_mean, m_oracle_vs_hlut4.kld_max, m_oracle_vs_hlut4.top1_matches,
                m_oracle_vs_hlut4.top1_matches_text56, m_oracle_vs_hlut4.cosine_mean);
        }

        if (legacy_tpu_f32 && !s.legacy_tpu_f32_path.empty() && s.legacy_tpu_f32_path != s.oracle_f32) {
            std::vector<float> leg_logits;
            if (load_oracle_f32(s.legacy_tpu_f32_path, 64u, 262144u, leg_logits)) {
                JsonValue lj = JsonValue::make_object();
                lj.set("oracle_f32_path", s.legacy_tpu_f32_path);
                lj.set("oracle_f32_sha256", medgemma::Sha256::file_hex(s.legacy_tpu_f32_path));
                if (eval_bf16_mi50) {
                    const auto m_leg = compute_kld_metrics(leg_logits.data(), bf16_logits.data(), 64u, 262144u);
                    lj.set("tpu_bf16_oracle_vs_mi50_bf16", metrics_to_json(m_leg));
                }
                if (eval_hlut4) {
                    const auto m_leg_h = compute_kld_metrics(leg_logits.data(), hlut4_logits.data(), 64u, 262144u);
                    lj.set("tpu_bf16_oracle_vs_wht128_hlut4", metrics_to_json(m_leg_h));
                }
                lj.set("note", std::string("medgemma_tpu_all_hbm.py:1538-1542,1855 uses rot_g=128/(j,j+64) and :1719,1799 passes pre_ffn_norm2 to moe_forward; MI50 matches transformers/models/gemma4/modeling_gemma4.py"));
                sj.set("legacy_tpu_v6e_pre_hf_fix", std::move(lj));
            }
        }

        bool long_ctx_ok = true;
        if (has_long_ctx) {
            sj.set("long_ctx_pos2055_prefill_vs_splitk", metrics_to_json(m_long_ctx));
            long_ctx_ok = std::isfinite(m_long_ctx.cosine_mean) && (m_long_ctx.cosine_mean >= 0.9999);
            std::printf("[LONG-CTX %s pos=2055] cos=%.6f kld=%.6f sqnr=%.2f dB top1=%d/1 -> %s\n",
                        s.key.c_str(), m_long_ctx.cosine_mean, m_long_ctx.kld_mean,
                        m_long_ctx.logit_sqnr_db, m_long_ctx.top1_matches,
                        long_ctx_ok ? "PASS" : "FAIL");
        }
        std::fflush(stdout);

        const bool hlut4_ok = !eval_hlut4 || (std::isfinite(m_oracle_vs_hlut4.kld_mean) && (m_oracle_vs_hlut4.cosine_mean > 0.90));
        const bool bf16_ok = !eval_bf16_mi50 || (std::isfinite(m_oracle_vs_mi50.kld_mean) &&
                                                 (m_oracle_vs_mi50.cosine_mean >= 0.985) &&
                                                 (m_oracle_vs_mi50.top5_matches >= 60));
        const bool ok_s = hlut4_ok && bf16_ok && long_ctx_ok;
        sj.set("status", std::string(ok_s ? "PASS" : "FAIL"));
        all_ok = all_ok && ok_s;
        root.set(s.key, std::move(sj));
    }

    root.set("status", std::string(all_ok ? "PASS" : "FAIL"));
    fs::create_directories(fs::path(out_json).parent_path());
    medgemma::MgShardedSafetensorsExporter::write_text_atomic(out_json, root.dumps_pretty(2) + "\n");
    std::cout << "[medgemma_kld_parity] wrote " << out_json << " status=" << (all_ok ? "PASS" : "FAIL") << "\n";
    return all_ok ? 0 : 1;
}
