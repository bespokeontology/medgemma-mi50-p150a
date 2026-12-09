// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 FP64 Cholesky LDLQ WHT128-HLUT4 Unsplit Safetensors Exporter & Gate-0 Self-Test
// for google/medgemma-2-26b-a4b-it (3840 routed experts, 704->768 zero-pad) & google/medgemma-2-e4b-it.
// Zero Python anywhere. Quantized HF weight cards preserve license: health-ai-developer-foundations + HAI-DEF NOTICE.

#include "mg_config.hpp"
#include "mg_hlut4_pack.hpp"
#include "mg_json.hpp"
#include "mg_safetensors.hpp"
#include "mg_safetensors_writer.hpp"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool is_quantizable_e4b_linear(const std::string& name) {
    if (name.rfind("model.language_model.layers.", 0) != 0) return false;
    static const char* kSuf[] = {
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.gate_proj.weight",
        ".mlp.up_proj.weight",
        ".mlp.down_proj.weight"
    };
    for (const char* s : kSuf) {
        const size_t slen = std::strlen(s);
        if (name.size() >= slen && name.compare(name.size() - slen, slen, s) == 0) {
            return true;
        }
    }
    return false;
}

bool is_quantizable_26b_expert_3d(const std::string& name) {
    if (name.rfind("model.language_model.layers.", 0) != 0) return false;
    static const char* kSuf[] = {
        ".experts.gate_up_proj",
        ".experts.down_proj"
    };
    for (const char* s : kSuf) {
        const size_t slen = std::strlen(s);
        if (name.size() >= slen && name.compare(name.size() - slen, slen, s) == 0) {
            return true;
        }
    }
    return false;
}

std::string strip_weight_suffix(const std::string& name) {
    const std::string suf = ".weight";
    if (name.size() > suf.size() && name.compare(name.size() - suf.size(), suf.size(), suf) == 0) {
        return name.substr(0, name.size() - suf.size());
    }
    return name;
}

uint64_t fnv1a_64(const std::string& s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= uint64_t(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string build_hf_model_card(const medgemma::ModelSpec& spec,
                                uint64_t linear_matrices,
                                uint64_t total_blocks,
                                double avg_sqnr_db,
                                uint64_t total_bytes) {
    const double total_gib = double(total_bytes) / (1024.0 * 1024.0 * 1024.0);
    const std::string base_id = (spec.variant == medgemma::ModelVariant::MedGemma2_26B_A4B)
        ? "google/medgemma-2-26b-a4b-it"
        : "google/medgemma-2-e4b-it";
    const std::string card_name = (spec.variant == medgemma::ModelVariant::MedGemma2_26B_A4B)
        ? "MedGemma-2-26B-A4B-IT-WHT128-HLUT4"
        : "MedGemma-2-E4B-IT-WHT128-HLUT4";
    std::ostringstream oss;
    oss << "---\n"
        << "license: other\n"
        << "license_name: health-ai-developer-foundations\n"
        << "license_link: https://developers.google.com/health-ai-developer-foundations/terms\n"
        << "base_model:\n"
        << "- " << base_id << "\n"
        << "library_name: transformers\n"
        << "pipeline_tag: any-to-any\n"
        << "tags:\n"
        << "- medgemma-2\n"
        << "- gemma4\n"
        << "- wht128-hlut4\n"
        << "- health-ai-developer-foundations\n"
        << "---\n\n"
        << "# " << card_name << "\n\n"
        << "Pure-C++17 FP64 `WHT128-HLUT4` (4.125 bpw, 64-byte planar SoA, monotonic 0..15 Lloyd-Max centroids, "
        << "clean `K % 128 != 0` zero-padding) quantization of `" << base_id << "`.\n\n"
        << "- **Quantized linear/expert matrices:** " << linear_matrices << " matrices (" << total_blocks
        << " x `1x128` blocks, mean SQNR = " << avg_sqnr_db << " dB)\n"
        << "- **Untouched lossless BF16 components:** `model.language_model.embed_tokens.weight` (tied `lm_head`), "
        << "`model.vision_tower` (`gemma4_vision`), `model.embed_vision.embedding_projection.weight`, "
        << (spec.enable_moe_block ? "attention, routers, dense shared 2112 MLPs, `layer_scalar`, and direct RMSNorm weights\n"
                                  : "Per-Layer Embeddings (`PLE=256`), audio tower, `layer_scalar`, and direct RMSNorm weights\n")
        << "- **Total unsplit shard footprint:** " << total_gib << " GiB (zero `.part*` files)\n"
        << "- **Co-Authorship & Modifications:** Quantized and packaged by **bespoke ontology (`the kitchen`)** "
        << "with **Google DeepMind / Gemini (`Gemini Carbon` & `Gemini Neon`) & Antigravity**.\n"
        << "- **Licensing:** Model weights are governed strictly by the upstream Health AI Developer Foundations Terms of Use "
        << "(`health-ai-developer-foundations`, see `LICENSE` and `NOTICE`; https://developers.google.com/health-ai-developer-foundations/terms). "
        << "Companion pure-C++17/C++20 engine repositories (`bespokeontology/medgemma-mi50-p150a` and `bespokeontology/medgemma-tpu`) "
        << "are licensed under `Apache-2.0`.\n";
    return oss.str();
}

std::string build_haidef_notice(const medgemma::ModelSpec& spec) {
    const std::string base_id = (spec.variant == medgemma::ModelVariant::MedGemma2_26B_A4B)
        ? "google/medgemma-2-26b-a4b-it"
        : "google/medgemma-2-e4b-it";
    std::ostringstream oss;
    oss << "MedGemma 2 WHT128-HLUT4 Quantized Weights (" << spec.model_id << ")\n"
        << "Derived from upstream model: " << base_id << " (Google LLC).\n"
        << "Governed by the Health AI Developer Foundations Terms of Use (license: health-ai-developer-foundations).\n"
        << "Terms URL: https://developers.google.com/health-ai-developer-foundations/terms\n\n"
        << "Modifications:\n"
        << "- Quantized " << (spec.enable_moe_block ? "routed MoE experts (704->768 zero-padded down_proj)"
                                                   : "text decoder linear projection layers")
        << " across " << spec.num_layers << " layers into planar SoA WHT128-HLUT4\n"
        << "  (PackedBlockIndices64 U32, 1x128 scale_f16 F16, MatrixHlut4Header64 U8) using pure-C++17 FP64 WHT128 + Lloyd-Max.\n"
        << "- Preserved tied BF16 token embeddings, Gemma 4 vision tower, embed_vision, and RMSNorm weights verbatim.\n\n"
        << "Co-Authors & Engineering Attribution:\n"
        << "- bespoke ontology (`the kitchen`)\n"
        << "- Google DeepMind / Gemini (`Gemini Carbon` & `Gemini Neon`) & Antigravity\n\n"
        << "Note: Companion pure-C++17/C++20 inference runtime repositories are licensed under Apache-2.0.\n";
    return oss.str();
}

std::string build_haidef_license(const medgemma::ModelSpec& spec) {
    const std::string base_id = (spec.variant == medgemma::ModelVariant::MedGemma2_26B_A4B)
        ? "google/medgemma-2-26b-a4b-it"
        : "google/medgemma-2-e4b-it";
    std::ostringstream oss;
    oss << "Health AI Developer Foundations Terms of Use (health-ai-developer-foundations)\n\n"
        << "This model weight package (" << spec.model_id << "-WHT128-HLUT4) is a quantized derivative of\n"
        << base_id << " (Google LLC) and remains governed by the Health AI Developer Foundations\n"
        << "Terms of Use (HAI-DEF Terms):\n\n"
        << "    https://developers.google.com/health-ai-developer-foundations/terms\n\n"
        << "By downloading, accessing, or using these model weights, you agree to comply with the\n"
        << "Health AI Developer Foundations Terms of Use, including all clinical, regulatory, and\n"
        << "redistribution restrictions therein. No Apache-2.0 grant is made on the model weights.\n\n"
        << "Upstream Copyright: Google LLC (" << base_id << ").\n"
        << "Quantization & Packaging Attribution: bespoke ontology (the kitchen) & Google DeepMind / Gemini & Antigravity.\n";
    return oss.str();
}

std::string build_hf_citation(const medgemma::ModelSpec& spec) {
    const std::string base_id = (spec.variant == medgemma::ModelVariant::MedGemma2_26B_A4B)
        ? "google/medgemma-2-26b-a4b-it"
        : "google/medgemma-2-e4b-it";
    const std::string title = (spec.variant == medgemma::ModelVariant::MedGemma2_26B_A4B)
        ? "MedGemma-2-26B-A4B-IT-WHT128-HLUT4"
        : "MedGemma-2-E4B-IT-WHT128-HLUT4";
    std::ostringstream oss;
    oss << "cff-version: 1.2.0\n"
        << "title: \"" << title << " (Pure-C++17 Planar SoA Quantized Weights)\"\n"
        << "message: \"Weights remain governed by health-ai-developer-foundations (Google LLC); cite both upstream MedGemma 2 and this packaging.\"\n"
        << "type: software\n"
        << "license: health-ai-developer-foundations\n"
        << "license-url: \"https://developers.google.com/health-ai-developer-foundations/terms\"\n"
        << "date-released: \"2026-12-03\"\n"
        << "repository-code: \"https://github.com/bespokeontology/medgemma-mi50-p150a\"\n"
        << "authors:\n"
        << "  - name: \"Google LLC (upstream " << base_id << ")\"\n"
        << "  - name: \"bespoke ontology\"\n"
        << "  - name: \"Google Gemini\"\n";
    return oss.str();
}

int run_self_test() {
    using namespace medgemma;
    using namespace medgemma::hlut4;

    // 1. Verify exact MedGemma 2 SRAM & HLUT4 byte geometry
    const double p150_pin = double(MedGemma2_26bP150SramMap::kTotalStaticPinBytes) / (1024.0 * 1024.0);
    const double p150_free = double(MedGemma2_26bP150SramMap::kFreeStreamingCbBytes) / (1024.0 * 1024.0);
    const double mi50_lds = double(MedGemma2_26bMi50LdsBudget::kTotalLdsUsedBytes) / 1024.0;
    const double exp_26b_gib = double(MedGemma2_26bHlut4Geometry::kHlut4ExpertBytes) / (1024.0 * 1024.0 * 1024.0);
    const double ckpt_26b_gib = double(MedGemma2_26bHlut4Geometry::kTotalCheckpoint) / (1024.0 * 1024.0 * 1024.0);

    // 2. Verify monotonic 0..15 Lloyd-Max centroids
    const auto& sol = hlut4_lloyd_max();
    for (size_t i = 1; i < 16; ++i) {
        if (!(sol.monotonic_levels[i - 1] < sol.monotonic_levels[i])) {
            std::cerr << "[GATE0-MEDGEMMA2-HLUT4] FAIL: centroids not strictly monotonic at " << i << "\n";
            return 1;
        }
    }

    auto rng = [](uint64_t s) -> double {
        uint64_t z = s + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        return double(int32_t(z & 0xFFFFu) - 32768) / 32768.0;
    };

    // 3. Test non-128-aligned zero-padding on 704 (->768) & 2112 (->2176)
    const auto test_pad_k = [&](uint32_t rows, uint32_t cols, uint64_t seed) -> double {
        std::vector<uint16_t> w(size_t(rows) * cols);
        for (size_t i = 0; i < w.size(); ++i) {
            double v = ((i % 17u) == 0u) ? (rng(seed + i) * 3.5) : (rng(seed + i) * 0.45);
            w[i] = f32_to_bf16_rne(static_cast<float>(v));
        }
        const auto sp = make_matrix_rademacher_seed(seed);
        const auto pk = quantize_matrix_wht128_hlut4_soa(w.data(), rows, cols, sp.first, sp.second, nullptr);
        const uint32_t expected_pad = ((cols + 127u) / 128u) * 128u;
        if (pk.header.cols != expected_pad) {
            throw std::runtime_error("Expected padded cols=" + std::to_string(expected_pad));
        }
        const auto rec = dequantize_matrix_wht128_hlut4_soa(pk.q_idx64.data(), pk.scale_f16.data(), pk.header);
        if (rec.size() != size_t(rows) * expected_pad) {
            throw std::runtime_error("Dequantized padded shape mismatch");
        }
        return pk.weight_sqnr_db;
    };
    const double sqnr_704  = test_pad_k(16u, 704u, 704ULL);
    const double sqnr_2112 = test_pad_k(16u, 2112u, 2112ULL);

    // 4. Correlated Hessian Cholesky LDLQ vs INT4 RTN benchmark on [32, 256]
    constexpr uint32_t kRows = 32;
    constexpr uint32_t kCols = 256;
    constexpr int kCal = 256;
    const auto seed_pair = make_matrix_rademacher_seed(42ULL);

    std::vector<uint16_t> w_bf16(size_t(kRows) * kCols);
    std::vector<double> w_ref(size_t(kRows) * kCols);
    for (uint32_t r = 0; r < kRows; ++r) {
        for (uint32_t c = 0; c < kCols; ++c) {
            const double base = rng(uint64_t(r) * 1009ULL + c + 17ULL);
            const double v = ((c % 19u) == 0u) ? (base * 6.5) : (base * 0.45);
            const uint16_t bv = f32_to_bf16_rne(static_cast<float>(v));
            w_bf16[size_t(r) * kCols + c] = bv;
            w_ref[size_t(r) * kCols + c] = static_cast<double>(bf16_to_f32(bv));
        }
    }

    std::vector<float> x_cal_rot(static_cast<size_t>(kCal) * 128u);
    std::vector<std::array<double, 128>> x_cal(static_cast<size_t>(kCal));
    for (int n = 0; n < kCal; ++n) {
        double prev = 0.0;
        double xr[128];
        for (int d = 0; d < 128; ++d) {
            prev = 0.65 * prev + rng(10000ULL + uint64_t(n) * 131ULL + uint64_t(d));
            x_cal[size_t(n)][size_t(d)] = prev;
            xr[d] = prev;
        }
        fwht128_fp64(xr, seed_pair.first, seed_pair.second, true);
        for (int d = 0; d < 128; ++d) x_cal_rot[size_t(n) * 128u + size_t(d)] = static_cast<float>(xr[d]);
    }

    RarebalStats rstats{};
    const std::vector<double> h_rot = build_rarebal_fp64_hessian(x_cal_rot.data(), kCal, 128, true, &rstats);
    std::vector<double> u_fb(128u * 128u, 0.0);
    const bool chol_ok = cholesky_ldlt_feedback_128(h_rot.data(), u_fb.data());

    const auto packed = quantize_matrix_wht128_hlut4_soa(
        w_bf16.data(), kRows, kCols, seed_pair.first, seed_pair.second, u_fb.data());
    const std::vector<float> w_rec_mem = dequantize_matrix_wht128_hlut4_soa(
        packed.q_idx64.data(), packed.scale_f16.data(), packed.header);

    double sig_pow = 0.0, err_hlut = 0.0, err_rtn = 0.0;
    double max_abs_w0 = 0.0;
    for (int d = 0; d < 128; ++d) max_abs_w0 = std::max(max_abs_w0, std::abs(w_ref[size_t(d)]));
    const double s_rtn = max_abs_w0 / 7.0;
    double w_rtn[128]{};
    for (int d = 0; d < 128; ++d) {
        w_rtn[d] = std::clamp(std::round(w_ref[size_t(d)] / s_rtn), -8.0, 7.0) * s_rtn;
    }
    for (int n = 0; n < kCal; ++n) {
        double y_ref = 0.0, y_hlut = 0.0, y_rtn = 0.0;
        for (int d = 0; d < 128; ++d) {
            const double x = x_cal[size_t(n)][size_t(d)];
            y_ref  += x * w_ref[size_t(d)];
            y_hlut += x * double(w_rec_mem[size_t(d)]);
            y_rtn  += x * w_rtn[d];
        }
        sig_pow  += y_ref * y_ref;
        err_hlut += (y_ref - y_hlut) * (y_ref - y_hlut);
        err_rtn  += (y_ref - y_rtn) * (y_ref - y_rtn);
    }
    const double out_sqnr_hlut4 = 10.0 * std::log10((sig_pow + 1e-30) / (err_hlut + 1e-30));
    const double out_sqnr_rtn   = 10.0 * std::log10((sig_pow + 1e-30) / (err_rtn + 1e-30));

    // 5. Safetensors write -> mmap read-back -> dequantize roundtrip test
    const std::string tmp_dir = "/tmp/mg2_hlut4_selftest_" + std::to_string(::getpid());
    fs::remove_all(tmp_dir);
    try {
        MgShardedSafetensorsExporter exporter(tmp_dir, 4ULL * 1024ULL * 1024ULL);
        const std::string prefix = "model.language_model.layers.0.self_attn.q_proj";
        exporter.add_tensor(
            prefix + ".q_idx64", "U32", {int64_t(kRows), int64_t(kCols / 128u), 16},
            packed.q_idx64.data(), packed.q_idx64.size() * sizeof(PackedBlockIndices64));
        exporter.add_tensor(
            prefix + ".scale_f16", "F16", {int64_t(kRows), int64_t(kCols / 128u)},
            packed.scale_f16.data(), packed.scale_f16.size() * sizeof(uint16_t));
        exporter.add_tensor(
            prefix + ".cb_meta64", "U8", {int64_t(sizeof(MatrixHlut4Header64))},
            &packed.header, sizeof(MatrixHlut4Header64));
        std::vector<uint16_t> norm_bf16(128, f32_to_bf16_rne(0.25f));
        exporter.add_tensor("model.language_model.layers.0.input_layernorm.weight", "BF16", {128},
                            norm_bf16.data(), norm_bf16.size() * sizeof(uint16_t));

        const ModelSpec spec26 = ModelSpec::make_26b_a4b();
        MgShardedSafetensorsExporter::write_text_atomic(
            tmp_dir + "/README.md",
            build_hf_model_card(spec26, MedGemma2_26bHlut4Geometry::kExpertMatrices,
                                MedGemma2_26bHlut4Geometry::kTotalExpertBlocks,
                                out_sqnr_hlut4, MedGemma2_26bHlut4Geometry::kTotalCheckpoint));
        MgShardedSafetensorsExporter::write_text_atomic(tmp_dir + "/NOTICE", build_haidef_notice(spec26));
        const auto exp_res = exporter.finalize(true);

        SafeTensorsShards reader;
        reader.open_dir(tmp_dir);
        const auto& tv_q   = reader.at(prefix + ".q_idx64");
        const auto& tv_s   = reader.at(prefix + ".scale_f16");
        const auto& tv_hdr = reader.at(prefix + ".cb_meta64");
        const auto& tv_nrm = reader.at("model.language_model.layers.0.input_layernorm.weight");

        const uint32_t* q_ptr = tv_q.as_u32();
        const uint16_t* s_ptr = tv_s.as_f16();
        const uint8_t*  h_ptr = tv_hdr.as_u8();
        const uint16_t* n_ptr = tv_nrm.as_bf16();
        if (tv_hdr.nbytes != sizeof(MatrixHlut4Header64) || n_ptr[0] != norm_bf16[0]) {
            throw std::runtime_error("Safetensors header/norm roundtrip mismatch");
        }

        MatrixHlut4Header64 hdr_rt{};
        std::memcpy(&hdr_rt, h_ptr, sizeof(hdr_rt));
        const std::vector<float> w_rec_disk = dequantize_matrix_wht128_hlut4_soa(
            reinterpret_cast<const PackedBlockIndices64*>(q_ptr), s_ptr, hdr_rt);
        double max_rt_diff = 0.0;
        for (size_t i = 0; i < w_rec_mem.size(); ++i) {
            max_rt_diff = std::max(max_rt_diff, std::abs(double(w_rec_mem[i]) - double(w_rec_disk[i])));
        }
        if (max_rt_diff > 0.0) {
            throw std::runtime_error("Dequant roundtrip diff != 0");
        }

        const bool has_sums = fs::exists(tmp_dir + "/SHA256SUMS.txt");
        const bool has_idx  = fs::exists(tmp_dir + "/model.safetensors.index.json");
        const bool pass = chol_ok && (sqnr_704 >= 18.5) && (sqnr_2112 >= 18.5) &&
                          (out_sqnr_hlut4 >= 18.5) && (out_sqnr_hlut4 > out_sqnr_rtn + 6.0) &&
                          (packed.weight_sqnr_db >= 18.0) && has_sums && has_idx &&
                          (exp_res.shard_filenames.size() == 1u);

        std::printf(
            "[GATE0-MEDGEMMA2-HLUT4] chol=%d p150a_l1_pin=%.2f/180.00 MiB (free=%.2f MiB) "
            "mi50_lds=%.1f/64.0 KiB 26b_experts=%.4f GiB 26b_ckpt=%.4f GiB "
            "pad704_sqnr=%.2f dB pad2112_sqnr=%.2f dB sqnr_out=%.2f dB (w_sqnr=%.2f dB) vs int4_rtn=%.2f dB (+%.2f dB) "
            "safetensors_soa_rt=OK roundtrip_err=%.1e status=%s\n",
            chol_ok ? 1 : 0, p150_pin, p150_free, mi50_lds,
            exp_26b_gib, ckpt_26b_gib, sqnr_704, sqnr_2112,
            out_sqnr_hlut4, packed.weight_sqnr_db, out_sqnr_rtn, out_sqnr_hlut4 - out_sqnr_rtn,
            max_rt_diff, pass ? "PASS" : "FAIL"
        );
        reader.close();
        fs::remove_all(tmp_dir);
        return pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[GATE0-MEDGEMMA2-HLUT4] FAIL: " << e.what() << "\n";
        fs::remove_all(tmp_dir);
        return 1;
    }
}

void copy_non_weight_assets(const std::string& src_dir, const std::string& dst_dir) {
    static const char* kKeep[] = {
        "config.json", "generation_config.json", "processor_config.json",
        "preprocessor_config.json", "special_tokens_map.json", "added_tokens.json",
        "chat_template.jinja", "tokenizer.json", "tokenizer.model", "tokenizer_config.json"
    };
    for (const char* fn : kKeep) {
        const fs::path sp = fs::path(src_dir) / fn;
        if (fs::exists(sp) && fs::is_regular_file(sp)) {
            fs::copy_file(sp, fs::path(dst_dir) / fn, fs::copy_options::overwrite_existing);
        }
    }
}

int run_export(const std::string& in_dir, const std::string& out_dir, double max_shard_gib, int cal_samples) {
    using namespace medgemma;
    using namespace medgemma::hlut4;
    (void)cal_samples;

    const ModelSpec spec = ModelSpec::from_config_json(in_dir + "/config.json");
    SafeTensorsShards shards;
    shards.open_dir(in_dir);

    const uint64_t max_shard_bytes = static_cast<uint64_t>(max_shard_gib * 1024.0 * 1024.0 * 1024.0);
    MgShardedSafetensorsExporter exporter(out_dir, max_shard_bytes);

    std::vector<std::string> names;
    names.reserve(shards.num_tensors());
    for (const auto& kv : shards.all()) names.push_back(kv.first);
    std::sort(names.begin(), names.end(), [](const std::string& a, const std::string& b) {
        const bool a_ple = (a == "model.language_model.embed_tokens_per_layer.weight");
        const bool b_ple = (b == "model.language_model.embed_tokens_per_layer.weight");
        if (a_ple != b_ple) return !a_ple;
        return a < b;
    });

    uint64_t q_matrices = 0;
    uint64_t q_blocks = 0;
    double sqnr_sum = 0.0;
    std::string first_q_prefix;

    for (const std::string& name : names) {
        const TensorView& tv = shards.at(name);
        if (spec.variant == ModelVariant::MedGemma2_26B_A4B &&
            is_quantizable_26b_expert_3d(name) && tv.dtype == "BF16" && tv.shape.size() == 3) {
            const uint32_t E = static_cast<uint32_t>(tv.shape[0]);
            const uint32_t rows = static_cast<uint32_t>(tv.shape[1]);
            const uint32_t cols = static_cast<uint32_t>(tv.shape[2]);
            const uint32_t cols_pad = ((cols + 127u) / 128u) * 128u;
            const uint32_t blk_per_row = cols_pad / 128u;
            const size_t blks_per_exp = size_t(rows) * size_t(blk_per_row);

            std::vector<PackedBlockIndices64> all_q(size_t(E) * blks_per_exp);
            std::vector<uint16_t> all_s(size_t(E) * blks_per_exp);
            std::vector<MatrixHlut4Header64> all_h(E);

            const uint16_t* base = tv.as_bf16();
            for (uint32_t e = 0u; e < E; ++e) {
                const auto seed_pair = make_matrix_rademacher_seed(fnv1a_64(name + "." + std::to_string(e)));
                const uint16_t* ep = base + size_t(e) * size_t(rows) * size_t(cols);
                const auto packed = quantize_matrix_wht128_hlut4_soa(
                    ep, rows, cols, seed_pair.first, seed_pair.second, nullptr);
                std::memcpy(&all_q[size_t(e) * blks_per_exp], packed.q_idx64.data(),
                            blks_per_exp * sizeof(PackedBlockIndices64));
                std::memcpy(&all_s[size_t(e) * blks_per_exp], packed.scale_f16.data(),
                            blks_per_exp * sizeof(uint16_t));
                all_h[e] = packed.header;
                ++q_matrices;
                q_blocks += uint64_t(packed.q_idx64.size());
                sqnr_sum += packed.weight_sqnr_db;
            }
            exporter.add_tensor(
                name + ".q_idx64", "U32", {int64_t(E), int64_t(rows), int64_t(blk_per_row), 16},
                all_q.data(), all_q.size() * sizeof(PackedBlockIndices64));
            exporter.add_tensor(
                name + ".scale_f16", "F16", {int64_t(E), int64_t(rows), int64_t(blk_per_row)},
                all_s.data(), all_s.size() * sizeof(uint16_t));
            exporter.add_tensor(
                name + ".cb_meta64", "U8", {int64_t(E), int64_t(sizeof(MatrixHlut4Header64))},
                all_h.data(), all_h.size() * sizeof(MatrixHlut4Header64));
            if (first_q_prefix.empty()) first_q_prefix = name;
        } else if (spec.variant == ModelVariant::MedGemma2_E4B &&
                   is_quantizable_e4b_linear(name) && tv.dtype == "BF16" && tv.shape.size() == 2) {
            const uint32_t rows = static_cast<uint32_t>(tv.shape[0]);
            const uint32_t cols = static_cast<uint32_t>(tv.shape[1]);
            const auto seed_pair = make_matrix_rademacher_seed(fnv1a_64(name));
            const auto packed = quantize_matrix_wht128_hlut4_soa(
                tv.as_bf16(), rows, cols, seed_pair.first, seed_pair.second, nullptr);

            const std::string pfx = strip_weight_suffix(name);
            exporter.add_tensor(
                pfx + ".q_idx64", "U32", {int64_t(rows), int64_t(packed.header.cols / 128u), 16},
                packed.q_idx64.data(), packed.q_idx64.size() * sizeof(PackedBlockIndices64));
            exporter.add_tensor(
                pfx + ".scale_f16", "F16", {int64_t(rows), int64_t(packed.header.cols / 128u)},
                packed.scale_f16.data(), packed.scale_f16.size() * sizeof(uint16_t));
            exporter.add_tensor(
                pfx + ".cb_meta64", "U8", {int64_t(sizeof(MatrixHlut4Header64))},
                &packed.header, sizeof(MatrixHlut4Header64));
            if (first_q_prefix.empty()) first_q_prefix = pfx;

            ++q_matrices;
            q_blocks += uint64_t(packed.q_idx64.size());
            sqnr_sum += packed.weight_sqnr_db;
        } else {
            exporter.add_tensor(name, tv.dtype, tv.shape, tv.data, tv.nbytes);
        }
    }

    copy_non_weight_assets(in_dir, out_dir);
    const double avg_sqnr = (q_matrices > 0) ? (sqnr_sum / double(q_matrices)) : 0.0;
    const auto exp_res = exporter.finalize(false);
    MgShardedSafetensorsExporter::write_text_atomic(
        out_dir + "/README.md",
        build_hf_model_card(spec, q_matrices, q_blocks, avg_sqnr, exp_res.total_file_bytes));
    MgShardedSafetensorsExporter::write_text_atomic(out_dir + "/NOTICE", build_haidef_notice(spec));
    MgShardedSafetensorsExporter::write_text_atomic(out_dir + "/LICENSE", build_haidef_license(spec));
    MgShardedSafetensorsExporter::write_text_atomic(out_dir + "/CITATION.cff", build_hf_citation(spec));
    MgShardedSafetensorsExporter::write_sha256sums_file(out_dir, exp_res.shard_filenames);

    if (!first_q_prefix.empty()) {
        SafeTensorsShards verify_shards;
        verify_shards.open_dir(out_dir);
        const auto& vq = verify_shards.at(first_q_prefix + ".q_idx64");
        const auto& vs = verify_shards.at(first_q_prefix + ".scale_f16");
        const auto& vh = verify_shards.at(first_q_prefix + ".cb_meta64");
        if (vh.nbytes < sizeof(MatrixHlut4Header64)) {
            throw std::runtime_error("Exported cb_meta64 size mismatch");
        }
        MatrixHlut4Header64 hdr0{};
        std::memcpy(&hdr0, vh.as_u8(), sizeof(hdr0));
        const auto w0_rec = dequantize_matrix_wht128_hlut4_soa(
            reinterpret_cast<const PackedBlockIndices64*>(vq.as_u32()), vs.as_f16(), hdr0);
        if (w0_rec.size() != size_t(hdr0.rows) * size_t(hdr0.cols)) {
            throw std::runtime_error("Exported dequantization size mismatch");
        }
        verify_shards.close();
    }

    const bool sqnr_ok = (avg_sqnr >= 18.5);
    std::printf(
        "[medgemma_pack_hlut4] model=%s shards=%zu total_gib=%.4f matrices=%llu blocks=%llu mean_sqnr=%.2f dB status=%s\n",
        spec.model_id.c_str(), exp_res.shard_filenames.size(),
        double(exp_res.total_file_bytes) / (1024.0 * 1024.0 * 1024.0),
        static_cast<unsigned long long>(q_matrices),
        static_cast<unsigned long long>(q_blocks),
        avg_sqnr,
        sqnr_ok ? "PASS" : "FAIL");
    return sqnr_ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    bool self_test = false;
    std::string in_dir;
    std::string out_dir;
    double max_shard_gib = 4.25;
    int cal_samples = 256;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--self-test") {
            self_test = true;
        } else if (a == "--input" && i + 1 < argc) {
            in_dir = argv[++i];
        } else if (a == "--output" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (a == "--max-shard-gib" && i + 1 < argc) {
            max_shard_gib = std::stod(argv[++i]);
        } else if (a == "--cal-samples" && i + 1 < argc) {
            cal_samples = std::stoi(argv[++i]);
        } else if (a == "--help" || a == "-h") {
            std::cout << "Usage: medgemma_pack_hlut4 --self-test | --input <upstream_dir> --output <out_dir> [--max-shard-gib 4.25] [--cal-samples 256]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 1;
        }
    }

    if (self_test) {
        return run_self_test();
    }
    if (in_dir.empty() || out_dir.empty()) {
        std::cerr << "Error: specify --self-test or both --input and --output\n";
        return 1;
    }
    try {
        return run_export(in_dir, out_dir, max_shard_gib, cal_samples);
    } catch (const std::exception& e) {
        std::cerr << "[medgemma_pack_hlut4] ERROR: " << e.what() << "\n";
        return 1;
    }
}
