// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 CRC32C-verified KV cache block serialization (.kvblk) for MedGemma 2 (26B-A4B / E4B).
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#if defined(__SSE4_2__)
#include <nmmintrin.h>
#endif

namespace medgemma {

struct MgKvBlkHeader {
    char     magic[8];             // "MG2KVBLK"
    uint32_t version;              // 2
    uint32_t header_crc;           // CRC32C of bytes [16 .. sizeof(MgKvBlkHeader))
    uint32_t payload_crc;          // CRC32C of payload bytes
    uint32_t variant_id;           // 26 or 4
    uint32_t num_layers;           // 30 or 42
    uint32_t seq_len;
    uint32_t num_kv_heads_sliding; // 8 (26B) or 2 (E4B)
    uint32_t num_kv_heads_full;    // 2 (both)
    uint32_t head_dim_sliding;     // 256
    uint32_t head_dim_full;        // 512
    uint32_t ring_size;            // 2048 (26B) or 1024 (E4B)
    uint32_t reserved;             // 0 (explicit 8-byte alignment pad)
    uint64_t prompt_hash;
    uint64_t payload_bytes;
};

static_assert(sizeof(MgKvBlkHeader) == 72, "MgKvBlkHeader packed size");

inline uint32_t crc32c_hw_or_sw(uint32_t crc, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    crc = ~crc;
    size_t i = 0;
#if defined(__SSE4_2__)
    uint64_t c64 = crc;
    for (; i + 8 <= len; i += 8) {
        uint64_t v = 0;
        std::memcpy(&v, p + i, 8);
        c64 = _mm_crc32_u64(c64, v);
    }
    crc = static_cast<uint32_t>(c64);
    for (; i < len; ++i) {
        crc = _mm_crc32_u8(crc, p[i]);
    }
#else
    for (; i < len; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
#endif
    return ~crc;
}

inline uint32_t compute_kvblk_header_crc(const MgKvBlkHeader& h) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&h);
    return crc32c_hw_or_sw(0u, bytes + 16, sizeof(MgKvBlkHeader) - 16);
}

inline bool write_kvblk_file(const std::string& path,
                             uint32_t variant_id,
                             uint32_t num_layers,
                             uint32_t seq_len,
                             uint32_t num_kv_heads_sliding,
                             uint32_t num_kv_heads_full,
                             uint32_t head_dim_sliding,
                             uint32_t head_dim_full,
                             uint32_t ring_size,
                             uint64_t prompt_hash,
                             const std::vector<uint8_t>& payload,
                             std::string& err)
{
    MgKvBlkHeader hdr{};
    std::memcpy(hdr.magic, "MG2KVBLK", 8);
    hdr.version = 2u;
    hdr.payload_crc = crc32c_hw_or_sw(0u, payload.data(), payload.size());
    hdr.variant_id = variant_id;
    hdr.num_layers = num_layers;
    hdr.seq_len = seq_len;
    hdr.num_kv_heads_sliding = num_kv_heads_sliding;
    hdr.num_kv_heads_full = num_kv_heads_full;
    hdr.head_dim_sliding = head_dim_sliding;
    hdr.head_dim_full = head_dim_full;
    hdr.ring_size = ring_size;
    hdr.prompt_hash = prompt_hash;
    hdr.payload_bytes = static_cast<uint64_t>(payload.size());
    hdr.header_crc = compute_kvblk_header_crc(hdr);

    std::string tmp_path = path + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        err = "cannot open kvblk file for write: " + tmp_path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!payload.empty()) {
        ofs.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size()));
    }
    ofs.flush();
    if (!ofs.good()) {
        err = "failed writing kvblk payload to: " + tmp_path;
        return false;
    }
    ofs.close();
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        err = "failed renaming kvblk temp file to: " + path;
        return false;
    }
    return true;
}

inline bool read_kvblk_file(const std::string& path,
                            uint32_t expected_variant_id,
                            uint32_t expected_num_layers,
                            uint32_t expected_kv_sliding,
                            uint32_t expected_kv_full,
                            uint32_t expected_hd_sliding,
                            uint32_t expected_hd_full,
                            MgKvBlkHeader& hdr_out,
                            std::vector<uint8_t>& payload_out,
                            std::string& err)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        err = "cannot open kvblk file: " + path;
        return false;
    }
    auto file_sz = ifs.tellg();
    if (file_sz < static_cast<std::streamoff>(sizeof(MgKvBlkHeader))) {
        err = "truncated kvblk header: " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(&hdr_out), sizeof(MgKvBlkHeader))) {
        err = "failed reading kvblk header: " + path;
        return false;
    }
    if (std::memcmp(hdr_out.magic, "MG2KVBLK", 8) != 0 || hdr_out.version != 2u) {
        err = "invalid kvblk magic or version (expected MG2KVBLK v2)";
        return false;
    }
    if (compute_kvblk_header_crc(hdr_out) != hdr_out.header_crc) {
        err = "kvblk header CRC32C mismatch";
        return false;
    }
    if (hdr_out.variant_id != expected_variant_id ||
        hdr_out.num_layers != expected_num_layers ||
        hdr_out.num_kv_heads_sliding != expected_kv_sliding ||
        hdr_out.num_kv_heads_full != expected_kv_full ||
        hdr_out.head_dim_sliding != expected_hd_sliding ||
        hdr_out.head_dim_full != expected_hd_full) {
        err = "kvblk architecture metadata mismatch";
        return false;
    }
    size_t actual_rem = static_cast<size_t>(file_sz) - sizeof(MgKvBlkHeader);
    if (hdr_out.payload_bytes != actual_rem) {
        err = "kvblk payload size mismatch";
        return false;
    }
    payload_out.resize(actual_rem);
    if (actual_rem > 0) {
        if (!ifs.read(reinterpret_cast<char*>(payload_out.data()),
                      static_cast<std::streamsize>(actual_rem))) {
            err = "failed reading kvblk payload";
            return false;
        }
    }
    if (crc32c_hw_or_sw(0u, payload_out.data(), payload_out.size()) != hdr_out.payload_crc) {
        payload_out.clear();
        err = "kvblk payload CRC32C mismatch";
        return false;
    }
    return true;
}

} // namespace medgemma
