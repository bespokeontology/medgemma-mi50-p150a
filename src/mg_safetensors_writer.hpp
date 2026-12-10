// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Streaming Sharded Safetensors Writer (<= 4.5 GiB unsplit shards, 0 .part*)
// + SHA-256 Digest Generator for MedGemma WHT128-HLUT4 & BF16 Export.
#pragma once

#include "mg_json.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace medgemma {

// ---- Pure-C++17 SHA-256 (FIPS 180-4) ----
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() noexcept {
        state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        bit_len_ = 0;
        buf_len_ = 0;
    }

    void update(const void* data, size_t len) noexcept {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            buf_[buf_len_++] = p[i];
            if (buf_len_ == 64u) {
                transform(buf_.data());
                bit_len_ += 512ULL;
                buf_len_ = 0;
            }
        }
    }

    std::string final_hex() noexcept {
        size_t i = buf_len_;
        if (buf_len_ < 56u) {
            buf_[i++] = 0x80u;
            while (i < 56u) buf_[i++] = 0x00u;
        } else {
            buf_[i++] = 0x80u;
            while (i < 64u) buf_[i++] = 0x00u;
            transform(buf_.data());
            std::memset(buf_.data(), 0, 56u);
        }
        bit_len_ += uint64_t(buf_len_) * 8ULL;
        for (int b = 0; b < 8; ++b) {
            buf_[63 - b] = static_cast<uint8_t>((bit_len_ >> (b * 8)) & 0xFFu);
        }
        transform(buf_.data());

        static const char kHex[] = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (uint32_t w : state_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(kHex[(w >> shift) & 0xFu]);
            }
        }
        return out;
    }

    static std::string file_hex(const std::string& path) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Sha256::file_hex: cannot open " + path);
        Sha256 ctx;
        std::vector<uint8_t> buf(1024u * 1024u);
        while (true) {
            const ssize_t r = ::read(fd, buf.data(), buf.size());
            if (r < 0) {
                ::close(fd);
                throw std::runtime_error("Sha256::file_hex: read error on " + path);
            }
            if (r == 0) break;
            ctx.update(buf.data(), static_cast<size_t>(r));
        }
        ::close(fd);
        return ctx.final_hex();
    }

private:
    static inline uint32_t rotr(uint32_t x, int n) noexcept {
        return (x >> n) | (x << (32 - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t m[64]{};
        for (int i = 0; i < 16; ++i) {
            m[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(m[i - 15], 7) ^ rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
            const uint32_t s1 = rotr(m[i - 2], 17) ^ rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
            m[i] = m[i - 16] + s0 + m[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + K[i] + m[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    uint64_t bit_len_ = 0;
    std::array<uint8_t, 64> buf_{};
    size_t buf_len_ = 0;
};

struct SafetensorsOutEntry {
    std::string name;
    std::string dtype; // "BF16", "F32", "F16", "U8", "U32", "I32", "U64", "I64"
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

class MgSafetensorsWriter {
public:
    void add_tensor(std::string name, std::string dtype, std::vector<int64_t> shape,
                    const void* bytes, size_t nbytes) {
        SafetensorsOutEntry e;
        e.name = std::move(name);
        e.dtype = std::move(dtype);
        e.shape = std::move(shape);
        e.data.resize(nbytes);
        if (nbytes > 0) std::memcpy(e.data.data(), bytes, nbytes);
        payload_bytes_ += (nbytes + 63ULL) & ~63ULL;
        entries_.push_back(std::move(e));
    }

    void add_f32(const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& v) {
        add_tensor(name, "F32", shape, v.data(), v.size() * sizeof(float));
    }
    void add_bf16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint16_t>& v) {
        add_tensor(name, "BF16", shape, v.data(), v.size() * sizeof(uint16_t));
    }
    void add_f16(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint16_t>& v) {
        add_tensor(name, "F16", shape, v.data(), v.size() * sizeof(uint16_t));
    }
    void add_u32(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint32_t>& v) {
        add_tensor(name, "U32", shape, v.data(), v.size() * sizeof(uint32_t));
    }
    void add_u8(const std::string& name, const std::vector<int64_t>& shape, const std::vector<uint8_t>& v) {
        add_tensor(name, "U8", shape, v.data(), v.size() * sizeof(uint8_t));
    }

    void clear() noexcept {
        entries_.clear();
        payload_bytes_ = 0;
    }

    size_t count() const noexcept { return entries_.size(); }
    uint64_t payload_bytes() const noexcept { return payload_bytes_; }
    const std::vector<SafetensorsOutEntry>& entries() const noexcept { return entries_; }

    void write_atomic(const std::string& out_path) const {
        JsonValue hdr = JsonValue::make_object();
        uint64_t offset = 0;
        for (const auto& e : entries_) {
            JsonValue meta = JsonValue::make_object();
            meta.set("dtype", JsonValue::make_string(e.dtype));
            JsonValue sh = JsonValue::make_array();
            for (int64_t d : e.shape) sh.arr_val.push_back(JsonValue::make_int(d));
            meta.set("shape", std::move(sh));
            JsonValue offs = JsonValue::make_array();
            const uint64_t start = offset;
            const uint64_t end = start + uint64_t(e.data.size());
            offs.arr_val.push_back(JsonValue::make_int(int64_t(start)));
            offs.arr_val.push_back(JsonValue::make_int(int64_t(end)));
            meta.set("data_offsets", std::move(offs));
            hdr.set(e.name, std::move(meta));
            offset = (end + 63ULL) & ~63ULL;
        }
        std::string hdr_json = hdr.dumps_compact();
        while ((8ULL + hdr_json.size()) % 64ULL != 0ULL) hdr_json.push_back(' ');
        const uint64_t hdr_len = uint64_t(hdr_json.size());

        const std::string tmp_path = out_path + ".tmp";
        const int fd = ::open(tmp_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (fd < 0) throw std::runtime_error("Cannot create safetensors file: " + tmp_path);

        auto write_all = [&](const void* p, size_t n) {
            const uint8_t* bp = static_cast<const uint8_t*>(p);
            size_t done = 0;
            while (done < n) {
                const ssize_t w = ::write(fd, bp + done, n - done);
                if (w <= 0) {
                    ::close(fd);
                    ::unlink(tmp_path.c_str());
                    throw std::runtime_error("Short write to safetensors file: " + tmp_path);
                }
                done += size_t(w);
            }
        };

        write_all(&hdr_len, sizeof(hdr_len));
        write_all(hdr_json.data(), hdr_json.size());

        const uint8_t zeros[64]{};
        uint64_t cur = 0;
        for (const auto& e : entries_) {
            if (!e.data.empty()) write_all(e.data.data(), e.data.size());
            cur += uint64_t(e.data.size());
            const uint64_t aligned = (cur + 63ULL) & ~63ULL;
            if (aligned > cur) {
                write_all(zeros, size_t(aligned - cur));
                cur = aligned;
            }
        }
        (void)::fdatasync(fd);
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
        if (::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            throw std::runtime_error("Atomic rename failed: " + out_path);
        }
    }

private:
    std::vector<SafetensorsOutEntry> entries_;
    uint64_t payload_bytes_ = 0;
};

// Multi-shard Safetensors exporter enforcing unsplit <= 4.5 GiB shards (0 .part* files)
// + model.safetensors.index.json + SHA256SUMS.txt.
class MgShardedSafetensorsExporter {
public:
    static constexpr uint64_t kHardMaxShardBytes = 4831838208ULL; // 4.50 GiB hard ceiling
    static constexpr uint64_t kDefaultShardBytes = 4563402752ULL; // 4.25 GiB default target

    struct ExportResult {
        std::vector<std::string> shard_filenames;
        uint64_t total_tensor_bytes = 0;
        uint64_t total_file_bytes = 0;
        size_t total_tensors = 0;
    };

    explicit MgShardedSafetensorsExporter(std::string out_dir, uint64_t max_shard_bytes = kDefaultShardBytes)
        : out_dir_(std::move(out_dir)),
          max_shard_bytes_(std::min(max_shard_bytes, kHardMaxShardBytes)) {
        std::filesystem::create_directories(out_dir_);
    }

    void add_tensor(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
                    const void* bytes, size_t nbytes) {
        const uint64_t padded = (uint64_t(nbytes) + 63ULL) & ~63ULL;
        if (writer_.count() > 0 && writer_.payload_bytes() + padded > max_shard_bytes_) {
            flush_current_shard();
        }
        writer_.add_tensor(name, dtype, shape, bytes, nbytes);
        pending_names_.push_back(name);
        total_tensor_bytes_ += uint64_t(nbytes);
        ++total_tensors_;
    }

    ExportResult finalize(bool write_sha256sums = true) {
        if (writer_.count() > 0) {
            flush_current_shard();
        }
        if (staged_shards_.empty()) {
            throw std::runtime_error("MgShardedSafetensorsExporter: no tensors written");
        }

        ExportResult res;
        res.total_tensor_bytes = total_tensor_bytes_;
        res.total_tensors = total_tensors_;

        const size_t n_shards = staged_shards_.size();
        std::vector<std::string> final_names(n_shards);
        for (size_t i = 0; i < n_shards; ++i) {
            if (n_shards == 1u) {
                final_names[i] = "model.safetensors";
            } else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "model-%05zu-of-%05zu.safetensors", i + 1u, n_shards);
                final_names[i] = buf;
            }
            const std::string src = out_dir_ + "/" + staged_shards_[i].staging_name;
            const std::string dst = out_dir_ + "/" + final_names[i];
            if (::rename(src.c_str(), dst.c_str()) != 0) {
                throw std::runtime_error("Failed renaming shard " + src + " -> " + dst);
            }
            std::error_code ec;
            res.total_file_bytes += uint64_t(std::filesystem::file_size(dst, ec));
            res.shard_filenames.push_back(final_names[i]);
        }

        // Write model.safetensors.index.json
        JsonValue idx = JsonValue::make_object();
        JsonValue meta = JsonValue::make_object();
        meta.set("total_size", JsonValue::make_int(int64_t(total_tensor_bytes_)));
        meta.set("quantization", JsonValue::make_string("WHT128-HLUT4-FP64-LDLQ"));
        idx.set("metadata", std::move(meta));
        JsonValue wmap = JsonValue::make_object();
        for (size_t i = 0; i < n_shards; ++i) {
            for (const auto& tname : staged_shards_[i].tensor_names) {
                wmap.set(tname, JsonValue::make_string(final_names[i]));
            }
        }
        idx.set("weight_map", std::move(wmap));
        write_text_atomic(out_dir_ + "/model.safetensors.index.json", idx.dumps_pretty(2) + "\n");

        if (write_sha256sums) {
            write_sha256sums_file(out_dir_, res.shard_filenames);
        }
        staged_shards_.clear();
        return res;
    }

    static void write_sha256sums_file(const std::string& dir, const std::vector<std::string>& extra_files = {}) {
        namespace fs = std::filesystem;
        std::vector<std::string> files;
        if (!extra_files.empty()) {
            std::error_code ec;
            for (const auto& ent : fs::directory_iterator(dir, ec)) {
                if (!ent.is_regular_file(ec)) continue;
                const std::string fn = ent.path().filename().string();
                if (fn == "SHA256SUMS.txt" || fn.find(".tmp") != std::string::npos || fn.find(".part") != std::string::npos) {
                    continue;
                }
                files.push_back(fn);
            }
        }
        std::sort(files.begin(), files.end());
        std::string body;
        for (const auto& fn : files) {
            const std::string h = Sha256::file_hex(dir + "/" + fn);
            body += h + "  " + fn + "\n";
        }
        write_text_atomic(dir + "/SHA256SUMS.txt", body);
    }

    static void write_text_atomic(const std::string& path, const std::string& text) {
        const std::string tmp = path + ".tmp";
        const int fd = ::open(tmp.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (fd < 0) throw std::runtime_error("Cannot open text file: " + tmp);
        size_t done = 0;
        while (done < text.size()) {
            const ssize_t w = ::write(fd, text.data() + done, text.size() - done);
            if (w <= 0) {
                ::close(fd);
                ::unlink(tmp.c_str());
                throw std::runtime_error("Write error on text file: " + tmp);
            }
            done += size_t(w);
        }
        (void)::fdatasync(fd);
        ::close(fd);
        if (::rename(tmp.c_str(), path.c_str()) != 0) {
            ::unlink(tmp.c_str());
            throw std::runtime_error("Rename failed on text file: " + path);
        }
    }

private:
    struct StagedShard {
        std::string staging_name;
        std::vector<std::string> tensor_names;
    };

    void flush_current_shard() {
        char buf[64];
        std::snprintf(buf, sizeof(buf), ".staging-%05zu.safetensors", staged_shards_.size() + 1u);
        const std::string sname(buf);
        writer_.write_atomic(out_dir_ + "/" + sname);
        writer_.clear();
        StagedShard st;
        st.staging_name = sname;
        st.tensor_names = std::move(pending_names_);
        pending_names_.clear();
        staged_shards_.push_back(std::move(st));
    }

    std::string out_dir_;
    uint64_t max_shard_bytes_;
    MgSafetensorsWriter writer_;
    std::vector<std::string> pending_names_;
    std::vector<StagedShard> staged_shards_;
    uint64_t total_tensor_bytes_ = 0;
    size_t total_tensors_ = 0;
};

} // namespace medgemma
