// SPDX-License-Identifier: Apache-2.0
// Gemma 4 Vision Encoder (gemma4_vision + embed_vision, 280/560/1120 soft tokens).
// Pure-C++17 + rocBLAS + zero-scratch gfx906 HIP kernels (with OpenMP CPU fallback).
#pragma once

#include "mg_config.hpp"
#include "mg_safetensors.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace medgemma {

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // width * height * 3
};

bool decode_base64_strict(const std::string& input, std::vector<uint8_t>& out, std::string& err);
bool decode_png_rgb_strict(const uint8_t* data, size_t size, RgbImage& out, std::string& err);
bool decode_ppm_rgb_strict(const uint8_t* data, size_t size, RgbImage& out, std::string& err);
bool decode_image_url_or_path(const std::string& url, RgbImage& out, std::string& err);

// Resize image cleanly to patch grid divisible by pooling_kernel_size (e.g. 280/560/1120 soft tokens),
// scale to [-1, 1], pack [grid_h * grid_w, 3 * P * P] and 2D (x, y) patch coordinates.
void preprocess_gemma4_patches(const RgbImage& img, const Gemma4VisionSpec& spec, int target_soft_tokens,
                               std::vector<float>& out_patches, std::vector<int32_t>& out_pos_xy,
                               int& out_grid_h, int& out_grid_w);

class MgViT {
public:
    MgViT();
    ~MgViT();

    MgViT(const MgViT&) = delete;
    MgViT& operator=(const MgViT&) = delete;

    // Load model.vision_tower + model.embed_vision from SafeTensorsShards.
    // If gpu_device >= 0, uses MI50 rocBLAS + HIP kernels; if gpu_device < 0, uses OpenMP CPU.
    bool init(const SafeTensorsShards& shards,
              const Gemma4VisionSpec& vis_spec,
              int text_hidden_size,
              int default_soft_tokens,
              int gpu_device,
              std::string& err);

    void release();
    bool initialized() const;
    int text_hidden_size() const;
    int tokens_per_image() const;

    // Encode a single RGB image to [soft_tokens, text_hidden_size] BF16 tokens (on host).
    bool encode_image(const RgbImage& img,
                      std::vector<uint16_t>& out_embeds_bf16,
                      std::string& err,
                      int* out_soft_tokens = nullptr) const;

    // Decode url/data-URI/file path and encode.
    bool encode_image_url(const std::string& url,
                          std::vector<uint16_t>& out_embeds_bf16,
                          std::string& err,
                          int* out_soft_tokens = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace medgemma
