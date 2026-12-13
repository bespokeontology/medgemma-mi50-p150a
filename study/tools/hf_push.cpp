// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Hugging Face Hub REST + LFS Multipart Uploader (`curl --config -` stdin auth).
// Zero Python, zero temp token files (/dev/shm or /tmp), zero tokens in argv or logs.

#include "study_json.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

using uveitis_study::JsonParser;
using uveitis_study::JsonValue;

// ---------------------------------------------------------------------------
// Standalone FIPS 180-4 SHA-256
// ---------------------------------------------------------------------------
class Sha256 {
public:
    static constexpr size_t kDigestBytes = 32;

    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6A09E667u; h_[1] = 0xBB67AE85u; h_[2] = 0x3C6EF372u; h_[3] = 0xA54FF53Au;
        h_[4] = 0x510E527Fu; h_[5] = 0x9B05688Cu; h_[6] = 0x1F83D9ABu; h_[7] = 0x5BE0CD19u;
        buf_len_ = 0;
        total_ = 0;
    }

    void update(const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_ += uint64_t(len);
        if (buf_len_ != 0) {
            const size_t need = 64u - buf_len_;
            const size_t take = (len < need) ? len : need;
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                block(buf_);
                buf_len_ = 0;
            }
        }
        while (len >= 64u) {
            block(p);
            p += 64u;
            len -= 64u;
        }
        if (len != 0) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    void finish(uint8_t out[kDigestBytes]) {
        const uint64_t bit_len = total_ * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1);
        const uint8_t zero = 0x00u;
        while (buf_len_ != 56u) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[size_t(i)] = uint8_t(bit_len >> (56 - 8 * i));
        update(len_be, 8);
        for (int i = 0; i < 8; ++i) {
            out[size_t(4 * i + 0)] = uint8_t(h_[size_t(i)] >> 24);
            out[size_t(4 * i + 1)] = uint8_t(h_[size_t(i)] >> 16);
            out[size_t(4 * i + 2)] = uint8_t(h_[size_t(i)] >> 8);
            out[size_t(4 * i + 3)] = uint8_t(h_[size_t(i)]);
        }
    }

    static std::string hex(const uint8_t digest[kDigestBytes]) {
        static const char* kHex = "0123456789abcdef";
        std::string out;
        out.reserve(2 * kDigestBytes);
        for (size_t i = 0; i < kDigestBytes; ++i) {
            out.push_back(kHex[size_t(digest[i] >> 4)]);
            out.push_back(kHex[size_t(digest[i] & 0x0Fu)]);
        }
        return out;
    }

    static std::string hex_file(const std::string& path, bool* ok) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            if (ok) *ok = false;
            return std::string();
        }
        Sha256 s;
        std::vector<char> buf(1u << 20);
        while (ifs) {
            ifs.read(buf.data(), std::streamsize(buf.size()));
            const std::streamsize n = ifs.gcount();
            if (n > 0) s.update(buf.data(), size_t(n));
        }
        uint8_t d[kDigestBytes];
        s.finish(d);
        if (ok) *ok = true;
        return hex(d);
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void block(const uint8_t* p) {
        static const uint32_t kK[64] = {
            0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
            0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
            0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
            0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u, 0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
            0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
            0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
            0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
            0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u};

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[size_t(i)] = (uint32_t(p[size_t(4 * i)]) << 24) | (uint32_t(p[size_t(4 * i + 1)]) << 16) |
                           (uint32_t(p[size_t(4 * i + 2)]) << 8) | uint32_t(p[size_t(4 * i + 3)]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[size_t(i - 15)], 7) ^ rotr(w[size_t(i - 15)], 18) ^ (w[size_t(i - 15)] >> 3);
            const uint32_t s1 = rotr(w[size_t(i - 2)], 17) ^ rotr(w[size_t(i - 2)], 19) ^ (w[size_t(i - 2)] >> 10);
            w[size_t(i)] = w[size_t(i - 16)] + s0 + w[size_t(i - 7)] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + kK[size_t(i)] + w[size_t(i)];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8];
    uint8_t  buf_[64];
    size_t   buf_len_ = 0;
    uint64_t total_ = 0;
};

// ---------------------------------------------------------------------------
// Base64 & security helpers
// ---------------------------------------------------------------------------
std::string base64_encode(const uint8_t* data, size_t len) {
    static const char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0u;
        const uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0u;
        const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTbl[(triple >> 18) & 0x3Fu]);
        out.push_back(kTbl[(triple >> 12) & 0x3Fu]);
        out.push_back((i + 1 < len) ? kTbl[(triple >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2 < len) ? kTbl[triple & 0x3Fu] : '=');
    }
    return out;
}

void secure_zero(std::string& s) {
    volatile char* p = s.empty() ? nullptr : &s[0];
    for (size_t i = 0; i < s.size(); ++i) p[i] = '\0';
    s.clear();
}

std::string sanitize_token(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if (c > 0x20u && c != '"' && c != '\\') out.push_back(char(c));
    }
    return out;
}

std::string load_token_ram(const std::string& token_file) {
    if (!token_file.empty()) {
        std::ifstream ifs(token_file, std::ios::binary);
        if (!ifs) return std::string();
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string raw = oss.str();
        std::string tok = sanitize_token(raw);
        secure_zero(raw);
        return tok;
    }
    const char* env_tok = std::getenv("HF_TOKEN");
    if (!env_tok) return std::string();
    return sanitize_token(std::string(env_tok));
}

std::string escape_curl_cfg_val(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\' || c == '"') out.push_back('\\');
        if (c != '\r' && c != '\n') out.push_back(c);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Curl-backed HTTP client using stdin `--config -` & `/dev/fd/{3,4}` pipes
// ---------------------------------------------------------------------------
struct HttpResult {
    bool curl_ok = false;
    int status_code = 0;
    std::string body;
    std::string headers;
};

struct BodySource {
    const std::string* mem = nullptr;
    int file_fd = -1;
    uint64_t offset = 0;
    uint64_t length = 0;
    bool has_body() const { return mem != nullptr || file_fd >= 0; }
    uint64_t size() const { return mem ? uint64_t(mem->size()) : length; }
};

bool write_all_fd(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t off = 0;
    while (off < n) {
        const ssize_t wn = ::write(fd, p + off, n - off);
        if (wn < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += size_t(wn);
    }
    return true;
}

HttpResult run_curl_once(const std::string& method,
                         const std::string& url,
                         const std::vector<std::string>& headers,
                         const BodySource& body,
                         const char* max_time_str,
                         bool force_http11) {
    HttpResult res;
    std::string cfg;
    cfg.reserve(url.size() + 512);
    cfg += "url = \"" + escape_curl_cfg_val(url) + "\"\n";
    cfg += "request = \"" + method + "\"\n";
    for (const auto& h : headers) {
        cfg += "header = \"" + escape_curl_cfg_val(h) + "\"\n";
    }
    if (body.has_body()) {
        cfg += "header = \"Content-Length: " + std::to_string(body.size()) + "\"\n";
        cfg += "header = \"Expect:\"\n";
        cfg += "header = \"Transfer-Encoding:\"\n";
    }

    int cfg_pipe[2]{-1, -1};
    int out_pipe[2]{-1, -1};
    int hdr_pipe[2]{-1, -1};
    int data_pipe[2]{-1, -1};

    auto close_all = [&]() {
        for (int fd : {cfg_pipe[0], cfg_pipe[1], out_pipe[0], out_pipe[1],
                       hdr_pipe[0], hdr_pipe[1], data_pipe[0], data_pipe[1]}) {
            if (fd >= 0) ::close(fd);
        }
    };

    if (::pipe2(cfg_pipe, O_CLOEXEC) != 0 || ::pipe2(out_pipe, O_CLOEXEC) != 0 ||
        ::pipe2(hdr_pipe, O_CLOEXEC) != 0) {
        close_all();
        return res;
    }
    if (body.has_body() && ::pipe2(data_pipe, O_CLOEXEC) != 0) {
        close_all();
        return res;
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        close_all();
        return res;
    }

    if (pid == 0) {
        auto move_above_4 = [](int& fd) {
            if (fd >= 0 && fd <= 4) {
                int nfd = ::fcntl(fd, F_DUPFD_CLOEXEC, 10);
                ::close(fd);
                fd = nfd;
            }
        };
        move_above_4(cfg_pipe[0]);
        move_above_4(out_pipe[1]);
        move_above_4(hdr_pipe[1]);
        if (body.has_body()) move_above_4(data_pipe[0]);

        ::dup2(cfg_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        if (body.has_body()) {
            ::dup2(data_pipe[0], 3);
            ::fcntl(3, F_SETFD, 0);
        }
        ::dup2(hdr_pipe[1], 4);
        ::fcntl(4, F_SETFD, 0);
        ::fcntl(STDIN_FILENO, F_SETFD, 0);
        ::fcntl(STDOUT_FILENO, F_SETFD, 0);

        for (int fd = 5; fd < 1024; ++fd) ::close(fd);

        const char* http_flag = force_http11 ? "--http1.1" : "--http2";
        std::vector<const char*> argv = {
            "curl", "-sS", http_flag,
            "--connect-timeout", "30",
            "--speed-limit", "32768", "--speed-time", "45",
            "--max-time", max_time_str,
            "-D", "/dev/fd/4",
            "-w", "\n%{http_code}",
            "--config", "-"
        };
        if (body.has_body()) {
            argv.push_back("-T");
            argv.push_back("/dev/fd/3");
        }
        argv.push_back(nullptr);
        ::execvp("curl", const_cast<char* const*>(argv.data()));
        ::_exit(127);
    }

    ::close(cfg_pipe[0]); cfg_pipe[0] = -1;
    ::close(out_pipe[1]); out_pipe[1] = -1;
    ::close(hdr_pipe[1]); hdr_pipe[1] = -1;
    if (body.has_body()) {
        ::close(data_pipe[0]); data_pipe[0] = -1;
    }

    // Write curl config (containing URL + optional Bearer token) via stdin pipe, then zero cfg RAM.
    (void)write_all_fd(cfg_pipe[1], cfg.data(), cfg.size());
    ::close(cfg_pipe[1]); cfg_pipe[1] = -1;
    secure_zero(cfg);

    // Stream request body in a dedicated thread so pipes can never deadlock.
    std::thread writer;
    if (body.has_body()) {
        int wfd = data_pipe[1];
        data_pipe[1] = -1;
        writer = std::thread([wfd, body]() {
            if (body.mem != nullptr) {
                (void)write_all_fd(wfd, body.mem->data(), body.mem->size());
            } else if (body.file_fd >= 0 && body.length > 0) {
                std::vector<uint8_t> buf(1u << 20);
                uint64_t rem = body.length;
                uint64_t off = body.offset;
                while (rem > 0) {
                    const size_t want = size_t(std::min<uint64_t>(rem, buf.size()));
                    const ssize_t rn = ::pread(body.file_fd, buf.data(), want, off_t(off));
                    if (rn < 0) {
                        if (errno == EINTR) continue;
                        break;
                    }
                    if (rn == 0) break;
                    if (!write_all_fd(wfd, buf.data(), size_t(rn))) break;
                    off += uint64_t(rn);
                    rem -= uint64_t(rn);
                }
            }
            ::close(wfd);
        });
    }

    // Read stdout and header pipe concurrently via poll().
    struct pollfd pfds[2];
    pfds[0] = {out_pipe[0], POLLIN, 0};
    pfds[1] = {hdr_pipe[0], POLLIN, 0};
    bool open0 = true, open1 = true;
    std::string raw_out;
    std::string raw_hdr;
    char tmp[65536];
    while (open0 || open1) {
        pfds[0].fd = open0 ? out_pipe[0] : -1;
        pfds[1].fd = open1 ? hdr_pipe[0] : -1;
        const int rc = ::poll(pfds, 2, -1);
        if (rc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (open0 && (pfds[0].revents & (POLLIN | POLLHUP | POLLERR))) {
            const ssize_t rn = ::read(out_pipe[0], tmp, sizeof(tmp));
            if (rn > 0) raw_out.append(tmp, size_t(rn));
            else if (rn == 0 || errno != EINTR) open0 = false;
        }
        if (open1 && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR))) {
            const ssize_t rn = ::read(hdr_pipe[0], tmp, sizeof(tmp));
            if (rn > 0) raw_hdr.append(tmp, size_t(rn));
            else if (rn == 0 || errno != EINTR) open1 = false;
        }
    }
    ::close(out_pipe[0]); out_pipe[0] = -1;
    ::close(hdr_pipe[0]); hdr_pipe[0] = -1;

    if (writer.joinable()) writer.join();

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) { status = -1; break; }
    }

    res.curl_ok = (WIFEXITED(status) && WEXITSTATUS(status) == 0);
    res.headers = std::move(raw_hdr);

    const size_t nl = raw_out.rfind('\n');
    if (nl != std::string::npos) {
        const std::string code_str = raw_out.substr(nl + 1);
        res.status_code = std::atoi(code_str.c_str());
        res.body = raw_out.substr(0, nl);
    } else {
        res.status_code = std::atoi(raw_out.c_str());
    }
    return res;
}

HttpResult run_curl_retry(const std::string& method,
                          const std::string& url,
                          const std::vector<std::string>& headers,
                          const BodySource& body,
                          const char* max_time_str,
                          int max_retries = 6) {
    HttpResult last;
    for (int attempt = 0; attempt < max_retries; ++attempt) {
        const bool h11 = (attempt >= 2);
        last = run_curl_once(method, url, headers, body, max_time_str, h11);
        if (last.curl_ok && last.status_code > 0 && last.status_code < 500 && last.status_code != 429) {
            return last;
        }
        if (attempt + 1 < max_retries) {
            const int wait_s = std::min(30, 2 * (1 << std::min(attempt, 4)));
            std::this_thread::sleep_for(std::chrono::seconds(wait_s));
        }
    }
    return last;
}

std::string extract_header_ci(const std::string& headers, const std::string& key_lower) {
    std::string val;
    std::istringstream iss(headers);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string k = line.substr(0, colon);
        for (char& c : k) c = char(std::tolower(static_cast<unsigned char>(c)));
        if (k == key_lower) {
            size_t s = colon + 1;
            while (s < line.size() && (line[s] == ' ' || line[s] == '\t')) ++s;
            val = line.substr(s);
        }
    }
    return val;
}

// ---------------------------------------------------------------------------
// File inventory & SHA256SUMS.txt loader
// ---------------------------------------------------------------------------
struct UploadFile {
    std::string rel_path;
    std::string abs_path;
    uint64_t size = 0;
    std::string sha256;
    std::string upload_mode; // "regular" or "lfs"
    bool should_ignore = false;
};

std::map<std::string, std::string> load_sha256sums_map(const fs::path& dir) {
    std::map<std::string, std::string> m;
    std::ifstream ifs(dir / "SHA256SUMS.txt");
    if (!ifs) return m;
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.size() < 67) continue;
        std::string hex = line.substr(0, 64);
        bool hex_ok = true;
        for (char& c : hex) {
            c = char(std::tolower(static_cast<unsigned char>(c)));
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) { hex_ok = false; break; }
        }
        if (!hex_ok) continue;
        size_t pos = 64;
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t' || line[pos] == '*')) ++pos;
        if (pos < line.size()) {
            std::string rel = line.substr(pos);
            if (rel.rfind("./", 0) == 0) rel = rel.substr(2);
            m[rel] = hex;
        }
    }
    return m;
}

bool collect_files(const fs::path& root, bool trust_sha256sums, std::vector<UploadFile>& out, std::string& err) {
    std::error_code ec;
    if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) {
        err = "Directory does not exist: " + root.string();
        return false;
    }
    for (fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec);
         it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) { err = "Directory scan error: " + ec.message(); return false; }
        const fs::path p = it->path();
        std::string rel = fs::relative(p, root, ec).generic_string();
        if (rel == ".git" || rel.rfind(".git/", 0) == 0 || rel == ".huggingface" || rel.rfind(".huggingface/", 0) == 0) {
            it.disable_recursion_pending();
            continue;
        }
        if (!it->is_regular_file(ec)) continue;
        const std::string fname = p.filename().string();
        const std::string ext = p.extension().string();
        if (fname == ".DS_Store") continue;
        if (ext == ".py" || ext == ".key" || ext == ".pem" ||
            fname == ".env" || fname.rfind(".env.", 0) == 0 ||
            fname == "config.yaml" || fname.rfind(".hf_tok", 0) == 0 ||
            fname.find(".part") != std::string::npos) {
            err = "Prohibited file detected before upload: " + rel;
            return false;
        }
        UploadFile uf;
        uf.rel_path = rel;
        uf.abs_path = p.string();
        uf.size = uint64_t(fs::file_size(p, ec));
        if (ec) { err = "Failed to stat file: " + rel; return false; }
        out.push_back(std::move(uf));
    }
    std::sort(out.begin(), out.end(), [](const UploadFile& a, const UploadFile& b) {
        return a.rel_path < b.rel_path;
    });

    if (trust_sha256sums) {
        auto sums = load_sha256sums_map(root);
        for (auto& uf : out) {
            auto it = sums.find(uf.rel_path);
            if (it != sums.end()) uf.sha256 = it->second;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// HF Hub API workflow
// ---------------------------------------------------------------------------
struct Options {
    std::string repo;
    std::string dir;
    std::string token_file;
    std::string commit_msg = "Upload verified unsplit WHT128-HLUT4 FP64 model pack";
    int workers = 4;
    bool trust_sha256sums = false;
    bool dry_run = false;
};

void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s --repo <org/name> --dir <path> [--token-file <path>] [--workers N] "
        "[--commit-msg <msg>] [--trust-sha256sums] [--dry-run]\n", argv0);
}

bool parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* f) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", f); std::exit(2); }
            return argv[++i];
        };
        if (a == "--repo") o.repo = next("--repo");
        else if (a == "--dir") o.dir = next("--dir");
        else if (a == "--token-file") o.token_file = next("--token-file");
        else if (a == "--commit-msg") o.commit_msg = next("--commit-msg");
        else if (a == "--workers") o.workers = std::max(1, std::min(16, std::atoi(next("--workers").c_str())));
        else if (a == "--trust-sha256sums") o.trust_sha256sums = true;
        else if (a == "--dry-run") o.dry_run = true;
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); std::exit(0); }
        else { std::fprintf(stderr, "Unknown option: %s\n", a.c_str()); return false; }
    }
    return !o.repo.empty() && !o.dir.empty();
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);

    Options opt;
    if (!parse_args(argc, argv, opt)) {
        print_usage(argv[0]);
        return 2;
    }

    std::string hf_token = load_token_ram(opt.token_file);
    if (hf_token.empty() && !opt.dry_run) {
        std::fprintf(stderr, "[HF-PUSH] Error: missing HF token in RAM.\n");
        return 1;
    }

    std::vector<UploadFile> files;
    std::string err;
    if (!collect_files(fs::path(opt.dir), opt.trust_sha256sums, files, err)) {
        std::fprintf(stderr, "[HF-PUSH] Gate failed: %s\n", err.c_str());
        secure_zero(hf_token);
        return 1;
    }
    if (files.empty()) {
        std::fprintf(stderr, "[HF-PUSH] Error: no files found in %s\n", opt.dir.c_str());
        secure_zero(hf_token);
        return 1;
    }

    uint64_t total_bytes = 0;
    for (const auto& f : files) total_bytes += f.size;
    std::printf("[HF-PUSH] %s: %zu files, %.4f GiB\n",
                opt.repo.c_str(), files.size(), double(total_bytes) / double(1024ULL * 1024ULL * 1024ULL));
    std::fflush(stdout);

    if (opt.dry_run) {
        secure_zero(hf_token);
        return 0;
    }

    const std::string auth_hdr = "Authorization: Bearer " + hf_token;

    // 1. Ensure HF model repo exists.
    {
        const std::string check_url = "https://huggingface.co/api/models/" + opt.repo;
        HttpResult hr = run_curl_retry("GET", check_url, {auth_hdr}, BodySource{}, "60", 4);
        if (hr.status_code == 404) {
            const size_t slash = opt.repo.find('/');
            JsonValue payload = JsonValue::object();
            payload["type"] = "model";
            payload["private"] = false;
            if (slash != std::string::npos) {
                payload["organization"] = opt.repo.substr(0, slash);
                payload["name"] = opt.repo.substr(slash + 1);
            } else {
                payload["name"] = opt.repo;
            }
            const std::string pstr = payload.dumps_compact();
            HttpResult cr = run_curl_retry(
                "POST", "https://huggingface.co/api/repos/create",
                {auth_hdr, "Content-Type: application/json"},
                BodySource{&pstr, -1, 0, 0}, "60", 4);
            if (cr.status_code != 200 && cr.status_code != 201 && cr.status_code != 409) {
                std::fprintf(stderr, "[HF-PUSH] %s: failed to create repo HTTP %d: %s\n",
                             opt.repo.c_str(), cr.status_code, cr.body.c_str());
                secure_zero(hf_token);
                return 1;
            }
            std::printf("[HF-PUSH] %s: created/ensured repo (HTTP %d)\n", opt.repo.c_str(), cr.status_code);
        } else if (hr.status_code == 200) {
            std::printf("[HF-PUSH] %s: repo exists (HTTP 200)\n", opt.repo.c_str());
        } else {
            std::fprintf(stderr, "[HF-PUSH] %s: repo check HTTP %d: %s\n",
                         opt.repo.c_str(), hr.status_code, hr.body.c_str());
            secure_zero(hf_token);
            return 1;
        }
        std::fflush(stdout);
    }

    // 2. Preupload check in chunks of 128 files.
    for (size_t start = 0; start < files.size(); start += 128) {
        const size_t end = std::min(files.size(), start + 128);
        JsonValue payload = JsonValue::object();
        JsonValue arr = JsonValue::array();
        for (size_t i = start; i < end; ++i) {
            uint8_t sample[512];
            size_t sample_len = 0;
            {
                std::ifstream ifs(files[i].abs_path, std::ios::binary);
                if (!ifs) {
                    std::fprintf(stderr, "[HF-PUSH] Cannot read %s\n", files[i].abs_path.c_str());
                    secure_zero(hf_token);
                    return 1;
                }
                ifs.read(reinterpret_cast<char*>(sample), sizeof(sample));
                sample_len = size_t(ifs.gcount());
            }
            JsonValue item = JsonValue::object();
            item["path"] = files[i].rel_path;
            item["size"] = int64_t(files[i].size);
            item["sample"] = base64_encode(sample, sample_len);
            arr.push(std::move(item));
        }
        payload["files"] = std::move(arr);
        const std::string pstr = payload.dumps_compact();
        const std::string url = "https://huggingface.co/api/models/" + opt.repo + "/preupload/main";
        HttpResult pr = run_curl_retry(
            "POST", url, {auth_hdr, "Content-Type: application/json"},
            BodySource{&pstr, -1, 0, 0}, "120", 4);
        if (pr.status_code != 200) {
            std::fprintf(stderr, "[HF-PUSH] %s: preupload HTTP %d: %s\n",
                         opt.repo.c_str(), pr.status_code, pr.body.c_str());
            secure_zero(hf_token);
            return 1;
        }
        JsonValue resp;
        if (!JsonParser::try_parse(pr.body, resp) || !resp.get("files") || !resp.get("files")->is_array()) {
            std::fprintf(stderr, "[HF-PUSH] %s: malformed preupload JSON\n", opt.repo.c_str());
            secure_zero(hf_token);
            return 1;
        }
        std::map<std::string, size_t> idx_map;
        for (size_t i = start; i < end; ++i) idx_map[files[i].rel_path] = i;
        for (const auto& item : resp.get("files")->arr_val) {
            const std::string path = item.get("path") ? item.get("path")->as_string_or() : "";
            auto it = idx_map.find(path);
            if (it == idx_map.end()) continue;
            auto& uf = files[it->second];
            uf.upload_mode = item.get("uploadMode") ? item.get("uploadMode")->as_string_or("regular") : "regular";
            uf.should_ignore = item.get("shouldIgnore") ? item.get("shouldIgnore")->as_bool(false) : false;
            if (uf.size == 0) uf.upload_mode = "regular";
        }
    }

    // 3. Compute SHA-256 for any LFS file missing one.
    std::vector<size_t> lfs_indices;
    for (size_t i = 0; i < files.size(); ++i) {
        if (!files[i].should_ignore && files[i].upload_mode == "lfs") lfs_indices.push_back(i);
    }
    {
        std::atomic<size_t> next_idx{0};
        std::atomic<bool> hash_ok{true};
        const int hw = std::min<int>(opt.workers, std::max<int>(1, int(lfs_indices.size())));
        std::vector<std::thread> ths;
        for (int t = 0; t < hw; ++t) {
            ths.emplace_back([&]() {
                while (true) {
                    const size_t k = next_idx.fetch_add(1);
                    if (k >= lfs_indices.size()) break;
                    auto& uf = files[lfs_indices[k]];
                    if (uf.sha256.empty()) {
                        bool ok = false;
                        uf.sha256 = Sha256::hex_file(uf.abs_path, &ok);
                        if (!ok) hash_ok.store(false);
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
        if (!hash_ok.load()) {
            std::fprintf(stderr, "[HF-PUSH] %s: failed to hash LFS files\n", opt.repo.c_str());
            secure_zero(hf_token);
            return 1;
        }
    }

    std::printf("[HF-PUSH] %s: preupload complete (%zu lfs, %zu regular)\n",
                opt.repo.c_str(), lfs_indices.size(), files.size() - lfs_indices.size());
    std::fflush(stdout);

    // 4. LFS Batch API + Upload each LFS object.
    std::map<std::string, size_t> oid_to_idx;
    for (size_t idx : lfs_indices) oid_to_idx[files[idx].sha256] = idx;

    for (size_t bstart = 0; bstart < lfs_indices.size(); bstart += 64) {
        const size_t bend = std::min(lfs_indices.size(), bstart + 64);
        JsonValue batch_req = JsonValue::object();
        batch_req["operation"] = "upload";
        JsonValue transfers = JsonValue::array();
        transfers.push("basic");
        transfers.push("multipart");
        batch_req["transfers"] = std::move(transfers);
        batch_req["hash_algo"] = "sha256";
        JsonValue ref_obj = JsonValue::object();
        ref_obj["name"] = "main";
        batch_req["ref"] = std::move(ref_obj);
        JsonValue objs = JsonValue::array();
        for (size_t i = bstart; i < bend; ++i) {
            const auto& uf = files[lfs_indices[i]];
            JsonValue o = JsonValue::object();
            o["oid"] = uf.sha256;
            o["size"] = int64_t(uf.size);
            objs.push(std::move(o));
        }
        batch_req["objects"] = std::move(objs);
        const std::string breq_str = batch_req.dumps_compact();
        const std::string batch_url = "https://huggingface.co/" + opt.repo + ".git/info/lfs/objects/batch";
        HttpResult br = run_curl_retry(
            "POST", batch_url,
            {auth_hdr, "Accept: application/vnd.git-lfs+json", "Content-Type: application/vnd.git-lfs+json"},
            BodySource{&breq_str, -1, 0, 0}, "120", 4);
        if (br.status_code != 200) {
            std::fprintf(stderr, "[HF-PUSH] %s: LFS batch HTTP %d: %s\n",
                         opt.repo.c_str(), br.status_code, br.body.c_str());
            secure_zero(hf_token);
            return 1;
        }

        JsonValue bresp;
        if (!JsonParser::try_parse(br.body, bresp) || !bresp.get("objects") || !bresp.get("objects")->is_array()) {
            std::fprintf(stderr, "[HF-PUSH] %s: malformed LFS batch JSON\n", opt.repo.c_str());
            secure_zero(hf_token);
            return 1;
        }

        for (const auto& obj : bresp.get("objects")->arr_val) {
            const std::string oid = obj.get("oid") ? obj.get("oid")->as_string_or() : "";
            if (obj.get("error")) {
                std::fprintf(stderr, "[HF-PUSH] %s: LFS error for oid %s: %s\n",
                             opt.repo.c_str(), oid.c_str(), obj.get("error")->dumps_compact().c_str());
                secure_zero(hf_token);
                return 1;
            }
            auto oit = oid_to_idx.find(oid);
            if (oit == oid_to_idx.end()) continue;
            const auto& uf = files[oit->second];

            const JsonValue* actions = obj.get("actions");
            if (!actions || !actions->is_object() || !actions->get("upload")) {
                std::printf("[HF-PUSH] %s: LFS %s already present upstream (oid=%.12s...)\n",
                            opt.repo.c_str(), uf.rel_path.c_str(), oid.c_str());
                std::fflush(stdout);
                continue;
            }

            const JsonValue* upload_act = actions->get("upload");
            const std::string upload_href = upload_act->get("href") ? upload_act->get("href")->as_string_or() : "";
            const JsonValue* hdr_obj = upload_act->get("header");
            if (upload_href.empty()) {
                std::fprintf(stderr, "[HF-PUSH] %s: empty upload href for %s\n",
                             opt.repo.c_str(), uf.rel_path.c_str());
                secure_zero(hf_token);
                return 1;
            }

            const int file_fd = ::open(uf.abs_path.c_str(), O_RDONLY);
            if (file_fd < 0) {
                std::fprintf(stderr, "[HF-PUSH] Cannot open %s\n", uf.abs_path.c_str());
                secure_zero(hf_token);
                return 1;
            }

            uint64_t chunk_size = 0;
            if (hdr_obj && hdr_obj->is_object() && hdr_obj->get("chunk_size")) {
                const JsonValue* cs = hdr_obj->get("chunk_size");
                if (cs->is_number()) chunk_size = uint64_t(cs->as_int());
                else if (cs->is_string()) chunk_size = uint64_t(std::strtoull(cs->as_string_or().c_str(), nullptr, 10));
            }

            if (chunk_size > 0) {
                // Multipart LFS upload
                const uint64_t num_parts = (uf.size + chunk_size - 1ULL) / chunk_size;
                std::vector<std::string> part_urls(static_cast<size_t>(num_parts));
                for (const auto& kv : hdr_obj->obj_val) {
                    if (kv.first == "chunk_size" || kv.first.empty()) continue;
                    bool all_digits = true;
                    for (unsigned char c : kv.first) {
                        if (!std::isdigit(c)) { all_digits = false; break; }
                    }
                    if (!all_digits || !kv.second.is_string()) continue;
                    const uint64_t pnum = std::strtoull(kv.first.c_str(), nullptr, 10);
                    if (pnum >= 1 && pnum <= num_parts) {
                        part_urls[size_t(pnum - 1)] = kv.second.as_string_or();
                    }
                }
                for (uint64_t p = 1; p <= num_parts; ++p) {
                    if (part_urls[size_t(p - 1)].empty()) {
                        std::fprintf(stderr, "[HF-PUSH] %s: missing part %llu URL for %s\n",
                                     opt.repo.c_str(), static_cast<unsigned long long>(p), uf.rel_path.c_str());
                        ::close(file_fd);
                        secure_zero(hf_token);
                        return 1;
                    }
                }

                std::vector<std::string> etags(static_cast<size_t>(num_parts));
                std::atomic<uint64_t> next_part{0};
                std::atomic<uint64_t> done_parts{0};
                std::atomic<bool> part_failed{false};
                std::mutex log_mu;
                const int pw = std::min<int>(opt.workers, std::max<int>(1, int(num_parts)));
                std::vector<std::thread> pths;
                for (int t = 0; t < pw; ++t) {
                    pths.emplace_back([&]() {
                        while (!part_failed.load()) {
                            const uint64_t pidx = next_part.fetch_add(1);
                            if (pidx >= num_parts) break;
                            const uint64_t off = pidx * chunk_size;
                            const uint64_t len = std::min<uint64_t>(chunk_size, uf.size - off);
                            BodySource bs;
                            bs.file_fd = file_fd;
                            bs.offset = off;
                            bs.length = len;
                            HttpResult phr = run_curl_retry("PUT", part_urls[size_t(pidx)], {}, bs, "1800", 6);
                            if (phr.status_code < 200 || phr.status_code >= 300) {
                                std::lock_guard<std::mutex> lk(log_mu);
                                std::fprintf(stderr, "[HF-PUSH] %s: %s part %llu/%llu failed HTTP %d\n",
                                             opt.repo.c_str(), uf.rel_path.c_str(),
                                             static_cast<unsigned long long>(pidx + 1),
                                             static_cast<unsigned long long>(num_parts), phr.status_code);
                                part_failed.store(true);
                                break;
                            }
                            std::string etag = extract_header_ci(phr.headers, "etag");
                            if (etag.empty()) {
                                std::lock_guard<std::mutex> lk(log_mu);
                                std::fprintf(stderr, "[HF-PUSH] %s: %s part %llu missing ETag\n",
                                             opt.repo.c_str(), uf.rel_path.c_str(),
                                             static_cast<unsigned long long>(pidx + 1));
                                part_failed.store(true);
                                break;
                            }
                            etags[size_t(pidx)] = std::move(etag);
                            const uint64_t dp = done_parts.fetch_add(1) + 1;
                            if (dp == num_parts || (dp % 25u) == 0u) {
                                std::lock_guard<std::mutex> lk(log_mu);
                                std::printf("[HF-PUSH] %s: %s %llu/%llu parts\n",
                                            opt.repo.c_str(), uf.rel_path.c_str(),
                                            static_cast<unsigned long long>(dp),
                                            static_cast<unsigned long long>(num_parts));
                                std::fflush(stdout);
                            }
                        }
                    });
                }
                for (auto& th : pths) th.join();
                ::close(file_fd);

                if (part_failed.load()) {
                    secure_zero(hf_token);
                    return 1;
                }

                // Completion request
                JsonValue comp = JsonValue::object();
                comp["oid"] = oid;
                JsonValue parts_arr = JsonValue::array();
                for (uint64_t p = 0; p < num_parts; ++p) {
                    JsonValue po = JsonValue::object();
                    po["partNumber"] = int64_t(p + 1);
                    po["etag"] = etags[size_t(p)];
                    parts_arr.push(std::move(po));
                }
                comp["parts"] = std::move(parts_arr);
                const std::string comp_str = comp.dumps_compact();
                std::vector<std::string> chdrs = {
                    "Accept: application/vnd.git-lfs+json",
                    "Content-Type: application/vnd.git-lfs+json"
                };
                if (upload_href.rfind("https://huggingface.co/", 0) == 0) chdrs.push_back(auth_hdr);
                HttpResult cr = run_curl_retry("POST", upload_href, chdrs, BodySource{&comp_str, -1, 0, 0}, "300", 5);
                if (cr.status_code < 200 || cr.status_code >= 300) {
                    std::fprintf(stderr, "[HF-PUSH] %s: %s multipart complete HTTP %d: %s\n",
                                 opt.repo.c_str(), uf.rel_path.c_str(), cr.status_code, cr.body.c_str());
                    secure_zero(hf_token);
                    return 1;
                }
                std::printf("[HF-PUSH] %s: uploaded %s (%llu parts, %.3f GiB)\n",
                            opt.repo.c_str(), uf.rel_path.c_str(),
                            static_cast<unsigned long long>(num_parts),
                            double(uf.size) / double(1024ULL * 1024ULL * 1024ULL));
                std::fflush(stdout);
            } else {
                // Basic single-part PUT
                std::vector<std::string> put_hdrs;
                if (hdr_obj && hdr_obj->is_object()) {
                    for (const auto& kv : hdr_obj->obj_val) {
                        if (kv.second.is_string()) {
                            put_hdrs.push_back(kv.first + ": " + kv.second.as_string_or());
                        }
                    }
                }
                BodySource bs;
                bs.file_fd = file_fd;
                bs.offset = 0;
                bs.length = uf.size;
                HttpResult phr = run_curl_retry("PUT", upload_href, put_hdrs, bs, "1800", 6);
                ::close(file_fd);
                if (phr.status_code < 200 || phr.status_code >= 300) {
                    std::fprintf(stderr, "[HF-PUSH] %s: %s basic PUT HTTP %d: %s\n",
                                 opt.repo.c_str(), uf.rel_path.c_str(), phr.status_code, phr.body.c_str());
                    secure_zero(hf_token);
                    return 1;
                }
                std::printf("[HF-PUSH] %s: uploaded %s (basic, %.3f MiB)\n",
                            opt.repo.c_str(), uf.rel_path.c_str(),
                            double(uf.size) / double(1024ULL * 1024ULL));
                std::fflush(stdout);
            }

            // Optional verify action
            if (const JsonValue* ver_act = actions->get("verify")) {
                const std::string vhref = ver_act->get("href") ? ver_act->get("href")->as_string_or() : "";
                if (!vhref.empty()) {
                    JsonValue vbody = JsonValue::object();
                    vbody["oid"] = oid;
                    vbody["size"] = int64_t(uf.size);
                    const std::string vstr = vbody.dumps_compact();
                    std::vector<std::string> vhdrs = {
                        auth_hdr,
                        "Accept: application/vnd.git-lfs+json",
                        "Content-Type: application/vnd.git-lfs+json"
                    };
                    if (const JsonValue* vh = ver_act->get("header"); vh && vh->is_object()) {
                        for (const auto& kv : vh->obj_val) {
                            if (kv.second.is_string()) vhdrs.push_back(kv.first + ": " + kv.second.as_string_or());
                        }
                    }
                    HttpResult vr = run_curl_retry("POST", vhref, vhdrs, BodySource{&vstr, -1, 0, 0}, "120", 4);
                    if (vr.status_code < 200 || vr.status_code >= 300) {
                        std::fprintf(stderr, "[HF-PUSH] %s: %s verify HTTP %d: %s\n",
                                     opt.repo.c_str(), uf.rel_path.c_str(), vr.status_code, vr.body.c_str());
                        secure_zero(hf_token);
                        return 1;
                    }
                }
            }
        }
    }

    // 5. Commit all regular + lfs files in one atomic NDJSON commit to main.
    {
        std::string ndjson;
        {
            JsonValue hdr = JsonValue::object();
            hdr["key"] = "header";
            JsonValue hv = JsonValue::object();
            hv["summary"] = opt.commit_msg;
            hv["description"] = "";
            hdr["value"] = std::move(hv);
            ndjson += hdr.dumps_compact();
            ndjson.push_back('\n');
        }
        for (const auto& uf : files) {
            if (uf.should_ignore) continue;
            if (uf.upload_mode == "regular") {
                std::ifstream ifs(uf.abs_path, std::ios::binary | std::ios::ate);
                if (!ifs) {
                    std::fprintf(stderr, "[HF-PUSH] Failed to read regular file %s\n", uf.abs_path.c_str());
                    secure_zero(hf_token);
                    return 1;
                }
                const std::streamsize sz = ifs.tellg();
                ifs.seekg(0, std::ios::beg);
                std::vector<uint8_t> buf(size_t(sz > 0 ? sz : 0));
                if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
                    std::fprintf(stderr, "[HF-PUSH] Failed to read regular bytes %s\n", uf.abs_path.c_str());
                    secure_zero(hf_token);
                    return 1;
                }
                JsonValue row = JsonValue::object();
                row["key"] = "file";
                JsonValue rv = JsonValue::object();
                rv["content"] = base64_encode(buf.data(), buf.size());
                rv["path"] = uf.rel_path;
                rv["encoding"] = "base64";
                row["value"] = std::move(rv);
                ndjson += row.dumps_compact();
                ndjson.push_back('\n');
            } else {
                JsonValue row = JsonValue::object();
                row["key"] = "lfsFile";
                JsonValue rv = JsonValue::object();
                rv["path"] = uf.rel_path;
                rv["algo"] = "sha256";
                rv["oid"] = uf.sha256;
                rv["size"] = int64_t(uf.size);
                row["value"] = std::move(rv);
                ndjson += row.dumps_compact();
                ndjson.push_back('\n');
            }
        }

        const std::string commit_url = "https://huggingface.co/api/models/" + opt.repo + "/commit/main";
        HttpResult cmr = run_curl_retry(
            "POST", commit_url,
            {auth_hdr, "Content-Type: application/x-ndjson"},
            BodySource{&ndjson, -1, 0, 0}, "600", 4);
        if (cmr.status_code != 200 && cmr.status_code != 201) {
            std::fprintf(stderr, "[HF-PUSH] %s: commit HTTP %d: %s\n",
                         opt.repo.c_str(), cmr.status_code, cmr.body.c_str());
            secure_zero(hf_token);
            return 1;
        }
        std::printf("[HF-PUSH] %s: commit PASS (HTTP %d): %s\n",
                    opt.repo.c_str(), cmr.status_code, cmr.body.c_str());
    }

    secure_zero(hf_token);
    return 0;
}
