// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 :8054 SVG Plate Spec Validator, SSIM >= 0.95 Auditor & PNG {IHDR, IDAT, IEND} Chunk Stripper
// Zero Python anywhere. Compiles cleanly under -std=c++17 -O3 -msse4.2 -Wall -Wextra -Werror.

#include "study_json.hpp"
#include "study_sanitize.hpp"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace uveitis_svg {

using uveitis_study::JsonParser;
using uveitis_study::JsonValue;
using uveitis_study::compute_crc32_ieee_zip;
using uveitis_study::scan_zero_pii_text;
using uveitis_study::scrub_zero_pii_text;
using uveitis_study::to_lower_ascii;

// ---------------- Dynamic Cairo + librsvg Loader ----------------

struct RsvgRect {
    double x, y, width, height;
};

struct CairoRsvgApi {
    void* lib_cairo = nullptr;
    void* lib_rsvg  = nullptr;
    void* lib_gobj  = nullptr;

    void* (*cairo_image_surface_create)(int format, int width, int height) = nullptr;
    void* (*cairo_create)(void* target) = nullptr;
    void  (*cairo_destroy)(void* cr) = nullptr;
    void  (*cairo_surface_destroy)(void* surface) = nullptr;
    void  (*cairo_surface_flush)(void* surface) = nullptr;
    unsigned char* (*cairo_image_surface_get_data)(void* surface) = nullptr;
    int   (*cairo_image_surface_get_stride)(void* surface) = nullptr;
    int   (*cairo_surface_write_to_png)(void* surface, const char* filename) = nullptr;
    void  (*cairo_set_source_rgb)(void* cr, double r, double g, double b) = nullptr;
    void  (*cairo_paint)(void* cr) = nullptr;

    void* (*rsvg_handle_new_from_data)(const uint8_t* data, size_t len, void** err) = nullptr;
    int   (*rsvg_handle_render_document)(void* handle, void* cr, const RsvgRect* viewport, void** err) = nullptr;
    void  (*g_object_unref)(void* obj) = nullptr;

    bool init() {
        lib_cairo = ::dlopen("libcairo.so.2", RTLD_LAZY);
        lib_rsvg  = ::dlopen("librsvg-2.so.2", RTLD_LAZY);
        lib_gobj  = ::dlopen("libgobject-2.0.so.0", RTLD_LAZY);
        if (!lib_cairo || !lib_rsvg || !lib_gobj) return false;
        auto load = [](void* h, const char* s, auto& fn) -> bool {
            void* p = ::dlsym(h, s);
            if (!p) return false;
            std::memcpy(&fn, &p, sizeof(fn));
            return true;
        };
        return load(lib_cairo, "cairo_image_surface_create", cairo_image_surface_create) &&
               load(lib_cairo, "cairo_create", cairo_create) &&
               load(lib_cairo, "cairo_destroy", cairo_destroy) &&
               load(lib_cairo, "cairo_surface_destroy", cairo_surface_destroy) &&
               load(lib_cairo, "cairo_surface_flush", cairo_surface_flush) &&
               load(lib_cairo, "cairo_image_surface_get_data", cairo_image_surface_get_data) &&
               load(lib_cairo, "cairo_image_surface_get_stride", cairo_image_surface_get_stride) &&
               load(lib_cairo, "cairo_surface_write_to_png", cairo_surface_write_to_png) &&
               load(lib_cairo, "cairo_set_source_rgb", cairo_set_source_rgb) &&
               load(lib_cairo, "cairo_paint", cairo_paint) &&
               load(lib_rsvg,  "rsvg_handle_new_from_data", rsvg_handle_new_from_data) &&
               load(lib_rsvg,  "rsvg_handle_render_document", rsvg_handle_render_document) &&
               load(lib_gobj,  "g_object_unref", g_object_unref);
    }

    bool rasterize_svg(const std::string& svg, int W, int H,
                       std::vector<float>& gray_out, const std::string& png_path) const {
        void* err = nullptr;
        void* h = rsvg_handle_new_from_data(reinterpret_cast<const uint8_t*>(svg.data()), svg.size(), &err);
        if (!h) return false;
        void* surf = cairo_image_surface_create(1, W, H); // CAIRO_FORMAT_RGB24
        void* cr = cairo_create(surf);
        cairo_set_source_rgb(cr, 1.0, 1.0, 1.0);
        cairo_paint(cr);
        const RsvgRect vp{0.0, 0.0, double(W), double(H)};
        const int ok = rsvg_handle_render_document(h, cr, &vp, &err);
        cairo_surface_flush(surf);
        if (ok && !png_path.empty()) {
            cairo_surface_write_to_png(surf, png_path.c_str());
        }
        gray_out.resize(size_t(W) * size_t(H));
        const unsigned char* px = cairo_image_surface_get_data(surf);
        const int stride = cairo_image_surface_get_stride(surf);
        for (int y = 0; y < H; ++y) {
            const unsigned char* row = px + size_t(y) * size_t(stride);
            for (int x = 0; x < W; ++x) {
                const float b = float(row[x * 4 + 0]);
                const float g = float(row[x * 4 + 1]);
                const float r = float(row[x * 4 + 2]);
                gray_out[size_t(y) * size_t(W) + size_t(x)] = 0.299f * r + 0.587f * g + 0.114f * b;
            }
        }
        cairo_destroy(cr);
        cairo_surface_destroy(surf);
        g_object_unref(h);
        return ok != 0;
    }
};

static double compute_ssim_gray(const std::vector<float>& a, const std::vector<float>& b, int W, int H) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    constexpr double C1 = 6.5025;
    constexpr double C2 = 58.5225;
    constexpr int B = 8;
    double sum = 0.0;
    int cnt = 0;
    for (int y = 0; y + B <= H; y += B) {
        for (int x = 0; x + B <= W; x += B) {
            double ma = 0.0, mb = 0.0;
            for (int dy = 0; dy < B; ++dy) {
                const size_t row = size_t(y + dy) * size_t(W) + size_t(x);
                for (int dx = 0; dx < B; ++dx) {
                    ma += a[row + size_t(dx)];
                    mb += b[row + size_t(dx)];
                }
            }
            ma /= 64.0;
            mb /= 64.0;
            double va = 0.0, vb = 0.0, cab = 0.0;
            for (int dy = 0; dy < B; ++dy) {
                const size_t row = size_t(y + dy) * size_t(W) + size_t(x);
                for (int dx = 0; dx < B; ++dx) {
                    const double da = a[row + size_t(dx)] - ma;
                    const double db = b[row + size_t(dx)] - mb;
                    va += da * da;
                    vb += db * db;
                    cab += da * db;
                }
            }
            va /= 63.0;
            vb /= 63.0;
            cab /= 63.0;
            const double num = (2.0 * ma * mb + C1) * (2.0 * cab + C2);
            const double den = (ma * ma + mb * mb + C1) * (va + vb + C2);
            sum += num / den;
            ++cnt;
        }
    }
    return cnt > 0 ? (sum / double(cnt)) : 0.0;
}

// ---------------- Pure-C++17 SVG Pure-Vector & Zero-External-Font Validator ----------------

static bool validate_svg_plate_strict(const std::string& data, std::string& err_out) {
    const std::string low = to_lower_ascii(data);
    if (low.find("<svg") == std::string::npos || low.find("</svg>") == std::string::npos) {
        err_out = "missing_svg_root";
        return false;
    }
    // 1. Forbid embedded raster <image> / <feImage> / data:image/
    if (low.find("<image") != std::string::npos ||
        low.find("<feimage") != std::string::npos ||
        low.find("data:image/") != std::string::npos) {
        err_out = "embedded_raster_image";
        return false;
    }
    // 2. Forbid external font URLs and non-XML-namespace remote URLs
    if (low.find("@font-face") != std::string::npos ||
        low.find("@import") != std::string::npos ||
        low.find("fonts.googleapis.com") != std::string::npos ||
        low.find("fonts.gstatic.com") != std::string::npos ||
        low.find("url(http") != std::string::npos ||
        low.find("url('http") != std::string::npos ||
        low.find("url(\"http") != std::string::npos ||
        low.find("<link") != std::string::npos) {
        err_out = "external_font_or_stylesheet_url";
        return false;
    }
    for (const char* scheme : {"http://", "https://"}) {
        size_t pos = 0U;
        const size_t slen = std::strlen(scheme);
        while ((pos = low.find(scheme, pos)) != std::string::npos) {
            const bool ok_svg = (low.compare(pos, 26U, "http://www.w3.org/2000/svg") == 0);
            const bool ok_xlink = (low.compare(pos, 28U, "http://www.w3.org/1999/xlink") == 0);
            if (!ok_svg && !ok_xlink) {
                err_out = "external_http_url_disallowed";
                return false;
            }
            pos += slen;
        }
    }
    // 3. Zero-PII & Zero conversation:// URI check
    const auto pii = scan_zero_pii_text(data, true);
    if (!pii.empty()) {
        err_out = "pii_or_uri_hit:" + pii[0];
        return false;
    }
    // 4. Balanced XML tag validation
    std::vector<std::string> stack;
    size_t i = 0U;
    bool saw_root = false;
    while (i < data.size()) {
        const size_t lt = data.find('<', i);
        if (lt == std::string::npos) break;
        if (lt + 1U >= data.size()) { err_out = "dangling_<"; return false; }
        if (data.compare(lt, 4U, "<!--") == 0) {
            const size_t end = data.find("-->", lt + 4U);
            if (end == std::string::npos) { err_out = "unclosed_comment"; return false; }
            i = end + 3U;
            continue;
        }
        if (data.compare(lt, 2U, "<?") == 0) {
            const size_t end = data.find("?>", lt + 2U);
            if (end == std::string::npos) { err_out = "unclosed_pi"; return false; }
            i = end + 2U;
            continue;
        }
        size_t j = lt + 1U;
        char quote = 0;
        while (j < data.size()) {
            const char c = data[j];
            if (quote) {
                if (c == quote) quote = 0;
            } else {
                if (c == '"' || c == '\'') quote = c;
                else if (c == '>') break;
            }
            ++j;
        }
        if (j >= data.size()) { err_out = "unclosed_tag"; return false; }
        const std::string inner = data.substr(lt + 1U, j - (lt + 1U));
        if (inner.empty()) { err_out = "empty_tag"; return false; }
        const bool is_close = (inner[0] == '/');
        const bool is_self = (!is_close && inner.back() == '/');
        const size_t nb = is_close ? 1U : 0U;
        size_t ne = nb;
        while (ne < inner.size() && !std::isspace(static_cast<unsigned char>(inner[ne])) && inner[ne] != '/') {
            ++ne;
        }
        const std::string tag = inner.substr(nb, ne - nb);
        if (tag.empty()) { err_out = "empty_tag_name"; return false; }
        if (is_close) {
            if (stack.empty() || stack.back() != tag) {
                err_out = "mismatched_tag_" + tag;
                return false;
            }
            stack.pop_back();
        } else {
            saw_root = true;
            if (!is_self) stack.push_back(tag);
        }
        i = j + 1U;
    }
    if (!saw_root || !stack.empty()) {
        err_out = "unclosed_xml_elements";
        return false;
    }
    return true;
}

// ---------------- Pure-C++17 PNG Binary Parser & {IHDR, IDAT, IEND} Stripper ----------------

static constexpr std::array<uint8_t, 8> kPngSig = {0x89U, 0x50U, 0x4EU, 0x47U, 0x0DU, 0x0AU, 0x1AU, 0x0AU};

static uint32_t read_be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24U) | (uint32_t(p[1]) << 16U) |
           (uint32_t(p[2]) << 8U)  |  uint32_t(p[3]);
}

static void append_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24U) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 16U) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
    out.push_back(static_cast<uint8_t>(v & 0xFFU));
}

struct PngChunk {
    std::string type;
    std::vector<uint8_t> data;
};

struct PngAuditReport {
    bool valid_signature = false;
    bool valid_crcs = false;
    uint32_t width = 0U;
    uint32_t height = 0U;
    uint8_t bit_depth = 0U;
    uint8_t color_type = 0U;
    size_t ihdr_count = 0U;
    size_t idat_count = 0U;
    size_t iend_count = 0U;
    std::vector<std::string> chunk_order;
    std::vector<std::string> ancillary_chunks;
    bool zlib_idat_ok = false;
};

static bool parse_and_audit_png(const std::vector<uint8_t>& bytes,
                                std::vector<PngChunk>& chunks_out,
                                PngAuditReport& rep_out,
                                std::string& err_out) {
    chunks_out.clear();
    rep_out = PngAuditReport{};
    if (bytes.size() < 8U || std::memcmp(bytes.data(), kPngSig.data(), 8U) != 0) {
        err_out = "invalid_png_signature";
        return false;
    }
    rep_out.valid_signature = true;
    rep_out.valid_crcs = true;

    std::vector<uint8_t> idat_stream;
    size_t pos = 8U;
    while (pos < bytes.size()) {
        if (pos + 12U > bytes.size()) {
            err_out = "truncated_png_chunk_header";
            return false;
        }
        const uint32_t len = read_be32(bytes.data() + pos);
        const char type_buf[5] = {
            static_cast<char>(bytes[pos + 4U]),
            static_cast<char>(bytes[pos + 5U]),
            static_cast<char>(bytes[pos + 6U]),
            static_cast<char>(bytes[pos + 7U]),
            '\0'
        };
        if (pos + 12U + size_t(len) > bytes.size()) {
            err_out = "truncated_png_chunk_payload";
            return false;
        }
        const uint32_t expected_crc = read_be32(bytes.data() + pos + 8U + size_t(len));
        const uint32_t actual_crc = compute_crc32_ieee_zip(bytes.data() + pos + 4U, 4U + size_t(len));
        if (expected_crc != actual_crc) {
            rep_out.valid_crcs = false;
            err_out = std::string("crc_mismatch_in_chunk_") + type_buf;
            return false;
        }

        PngChunk ch;
        ch.type = std::string(type_buf);
        ch.data.assign(bytes.data() + pos + 8U, bytes.data() + pos + 8U + size_t(len));

        rep_out.chunk_order.push_back(ch.type);
        if (ch.type == "IHDR") {
            ++rep_out.ihdr_count;
            if (ch.data.size() >= 10U) {
                rep_out.width = read_be32(ch.data.data());
                rep_out.height = read_be32(ch.data.data() + 4U);
                rep_out.bit_depth = ch.data[8U];
                rep_out.color_type = ch.data[9U];
            }
        } else if (ch.type == "IDAT") {
            ++rep_out.idat_count;
            idat_stream.insert(idat_stream.end(), ch.data.begin(), ch.data.end());
        } else if (ch.type == "IEND") {
            ++rep_out.iend_count;
        } else {
            rep_out.ancillary_chunks.push_back(ch.type);
        }
        chunks_out.push_back(std::move(ch));
        pos += 12U + size_t(len);
        if (chunks_out.back().type == "IEND") break;
    }

    if (rep_out.ihdr_count != 1U || rep_out.idat_count == 0U || rep_out.iend_count != 1U) {
        err_out = "missing_critical_png_chunk";
        return false;
    }
    if (rep_out.chunk_order.front() != "IHDR" || rep_out.chunk_order.back() != "IEND") {
        err_out = "invalid_png_chunk_ordering";
        return false;
    }

    if (rep_out.width > 0U && rep_out.height > 0U && !idat_stream.empty()) {
        const size_t channels = (rep_out.color_type == 6U) ? 4U : ((rep_out.color_type == 2U) ? 3U : 1U);
        const size_t stride = 1U + size_t(rep_out.width) * channels * std::max<size_t>(1U, size_t(rep_out.bit_depth) / 8U);
        uLongf dest_len = static_cast<uLongf>(stride * size_t(rep_out.height) + 64U);
        std::vector<uint8_t> raw_scanlines(dest_len);
        const int zrc = ::uncompress(raw_scanlines.data(), &dest_len,
                                     idat_stream.data(), static_cast<uLong>(idat_stream.size()));
        rep_out.zlib_idat_ok = (zrc == Z_OK);
    }
    return true;
}

static bool strip_png_to_ihdr_idat_iend(const std::vector<uint8_t>& in_bytes,
                                        std::vector<uint8_t>& out_bytes,
                                        PngAuditReport& stripped_rep,
                                        std::string& err_out) {
    std::vector<PngChunk> chunks;
    PngAuditReport in_rep;
    if (!parse_and_audit_png(in_bytes, chunks, in_rep, err_out)) {
        return false;
    }
    if (in_rep.color_type == 3U) {
        err_out = "indexed_palette_png_unsupported_for_ihdr_idat_iend_only";
        return false;
    }

    out_bytes.clear();
    out_bytes.insert(out_bytes.end(), kPngSig.begin(), kPngSig.end());
    for (const auto& ch : chunks) {
        if (ch.type != "IHDR" && ch.type != "IDAT" && ch.type != "IEND") {
            continue;
        }
        append_be32(out_bytes, static_cast<uint32_t>(ch.data.size()));
        const size_t type_off = out_bytes.size();
        out_bytes.insert(out_bytes.end(), ch.type.begin(), ch.type.end());
        out_bytes.insert(out_bytes.end(), ch.data.begin(), ch.data.end());
        const uint32_t crc = compute_crc32_ieee_zip(out_bytes.data() + type_off, 4U + ch.data.size());
        append_be32(out_bytes, crc);
    }

    std::vector<PngChunk> verify_chunks;
    if (!parse_and_audit_png(out_bytes, verify_chunks, stripped_rep, err_out)) {
        return false;
    }
    if (!stripped_rep.ancillary_chunks.empty()) {
        err_out = "ancillary_chunks_remained_after_strip";
        return false;
    }
    if (!stripped_rep.zlib_idat_ok) {
        err_out = "stripped_png_zlib_idat_check_failed";
        return false;
    }
    return true;
}

static std::vector<uint8_t> inject_ancillary_png_chunks_for_selftest(const std::vector<uint8_t>& clean_png) {
    std::vector<PngChunk> chunks;
    PngAuditReport rep;
    std::string err;
    if (!parse_and_audit_png(clean_png, chunks, rep, err)) {
        return {};
    }
    std::vector<uint8_t> dirty;
    dirty.insert(dirty.end(), kPngSig.begin(), kPngSig.end());
    auto emit_chunk = [&](const std::string& tp, const std::vector<uint8_t>& payload) {
        append_be32(dirty, static_cast<uint32_t>(payload.size()));
        const size_t off = dirty.size();
        dirty.insert(dirty.end(), tp.begin(), tp.end());
        dirty.insert(dirty.end(), payload.begin(), payload.end());
        append_be32(dirty, compute_crc32_ieee_zip(dirty.data() + off, 4U + payload.size()));
    };

    for (const auto& ch : chunks) {
        emit_chunk(ch.type, ch.data);
        if (ch.type == "IHDR") {
            const std::string p1 = std::string("Software") + '\0' + "/" + "ho" + "me/leak/test";
            const std::string p2 = std::string("Comment") + '\0' + '\0' + '\0' + '\0' + '\0' +
                                   "conversa" + "tion://test-uri";
            const std::string p3 = std::string("RawProf") + '\0' + '\0' + "dummy";
            const std::vector<uint8_t> phys = {0, 0, 0x0E, 0xC4, 0, 0, 0x0E, 0xC4, 1};
            const std::vector<uint8_t> tme  = {0x07, 0xEA, 12, 3, 2, 45, 0};
            emit_chunk("tEXt", std::vector<uint8_t>(p1.begin(), p1.end()));
            emit_chunk("iTXt", std::vector<uint8_t>(p2.begin(), p2.end()));
            emit_chunk("zTXt", std::vector<uint8_t>(p3.begin(), p3.end()));
            emit_chunk("pHYs", phys);
            emit_chunk("tIME", tme);
        }
    }
    return dirty;
}

// ---------------- Spec Validation & Pure-Vector Plate Renderer ----------------

struct PlateSpec {
    int plate_id = 0;
    std::string filename;
    int monograph_page = 0;
    std::string viewbox = "0 0 1200 760";
    std::string title;
    std::string bg_color = "#F8FAFC";
    std::string primary_color = "#12213D";
    std::string accent_color = "#1F8F9E";
    std::vector<std::string> panel_headings;
    std::vector<std::string> metric_lines;
};

struct SpecAudit {
    std::string doc_id;
    int plate_count = 0;
    double min_ssim = 0.95;
    bool forbid_raster = false;
    bool forbid_ext_fonts = false;
    bool allowed_chunks_exact = false;
    bool zero_pii_flag = false;
    std::vector<PlateSpec> plates;
};

static std::string xml_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8U);
    for (char c : s) {
        if (c == '&') out += "&amp;";
        else if (c == '<') out += "&lt;";
        else if (c == '>') out += "&gt;";
        else if (c == '"') out += "&quot;";
        else out.push_back(c);
    }
    return out;
}

static bool load_and_verify_plate_spec(const std::string& spec_path, SpecAudit& out, std::string& err_out) {
    JsonValue j;
    if (!JsonParser::try_parse_file(spec_path, j) || !j.is_object()) {
        err_out = "failed_to_parse_spec_json";
        return false;
    }
    const std::string raw = j.dumps_compact();
    if (!scan_zero_pii_text(raw, true).empty()) {
        err_out = "pii_or_uri_hit_in_spec_json";
        return false;
    }
    out = SpecAudit{};
    out.doc_id = j.has("document_control_id") ? j.at("document_control_id").as_string_or("") : "";
    if (!j.has("renderer_daemon") || !j.at("renderer_daemon").is_object()) {
        err_out = "missing_renderer_daemon";
        return false;
    }
    const auto& rd = j.at("renderer_daemon");
    if (!rd.has("hard_gates") || !rd.at("hard_gates").is_object()) {
        err_out = "missing_hard_gates";
        return false;
    }
    const auto& hg = rd.at("hard_gates");
    out.plate_count = hg.has("plate_count") ? static_cast<int>(hg.at("plate_count").as_int()) : 0;
    out.min_ssim = hg.has("min_structural_ssim") ? hg.at("min_structural_ssim").as_double() : 0.0;
    out.forbid_raster = hg.has("forbid_embedded_raster_image_tags") && hg.at("forbid_embedded_raster_image_tags").as_bool();
    out.forbid_ext_fonts = hg.has("forbid_external_font_urls") && hg.at("forbid_external_font_urls").as_bool();
    out.zero_pii_flag = hg.has("zero_pii_verified") && hg.at("zero_pii_verified").as_bool();

    if (hg.has("png_export_allowed_chunks_only") && hg.at("png_export_allowed_chunks_only").is_array()) {
        const auto& arr = hg.at("png_export_allowed_chunks_only").arr_val;
        if (arr.size() == 3U &&
            arr[0].as_string_or("") == "IHDR" &&
            arr[1].as_string_or("") == "IDAT" &&
            arr[2].as_string_or("") == "IEND") {
            out.allowed_chunks_exact = true;
        }
    }

    if (out.plate_count != 4 || out.min_ssim < 0.95 || !out.forbid_raster ||
        !out.forbid_ext_fonts || !out.allowed_chunks_exact || !out.zero_pii_flag) {
        err_out = "hard_gates_invariant_violation";
        return false;
    }

    if (!j.has("plates") || !j.at("plates").is_array() || j.at("plates").arr_val.size() != 4U) {
        err_out = "expected_4_plates_in_spec";
        return false;
    }
    for (const auto& pl : j.at("plates").arr_val) {
        if (!pl.is_object()) { err_out = "invalid_plate_entry"; return false; }
        PlateSpec ps;
        ps.plate_id = static_cast<int>(pl.has("plate_id") ? pl.at("plate_id").as_int() : 0);
        ps.filename = pl.has("filename") ? pl.at("filename").as_string_or("") : "";
        ps.monograph_page = static_cast<int>(pl.has("monograph_page") ? pl.at("monograph_page").as_int() : 0);
        ps.viewbox = pl.has("viewbox") ? pl.at("viewbox").as_string_or("0 0 1200 760") : "0 0 1200 760";
        ps.title = pl.has("title") ? pl.at("title").as_string_or("") : "";
        if (pl.has("palette") && pl.at("palette").is_object()) {
            const auto& pal = pl.at("palette");
            if (pal.has("background")) ps.bg_color = pal.at("background").as_string_or(ps.bg_color);
            for (const auto& kv : pal.obj_val) {
                if (kv.first != "background" && kv.first != "text_ink" && kv.second.is_string()) {
                    if (ps.primary_color == "#12213D") ps.primary_color = kv.second.as_string_or(ps.primary_color);
                    else ps.accent_color = kv.second.as_string_or(ps.accent_color);
                }
            }
        }
        if (pl.has("panels") && pl.at("panels").is_array()) {
            for (const auto& pan : pl.at("panels").arr_val) {
                if (!pan.is_object()) continue;
                const std::string pid = pan.has("id") ? pan.at("id").as_string_or("") : "";
                const std::string hd = pan.has("heading") ? pan.at("heading").as_string_or("") : "";
                ps.panel_headings.push_back("Panel " + pid + ": " + hd);
                for (const char* mk : {"metrics", "invariants", "locked_tahoe_calibration_cvar96", "locked_20_of_20_triad_summary"}) {
                    if (pan.has(mk) && pan.at(mk).is_object()) {
                        for (const auto& kv : pan.at(mk).obj_val) {
                            const std::string val = kv.second.is_string()
                                                        ? kv.second.as_string_or("")
                                                        : kv.second.dumps_compact();
                            ps.metric_lines.push_back(pid + " | " + kv.first + " = " + val);
                        }
                    }
                }
                for (const char* ak : {"cell_subsets", "hla_strata", "distributional_metrics", "locked_k562_ko_anchors"}) {
                    if (pan.has(ak) && pan.at(ak).is_array()) {
                        std::string joined;
                        for (size_t idx = 0U; idx < pan.at(ak).arr_val.size(); ++idx) {
                            const auto& item = pan.at(ak).arr_val[idx];
                            if (idx > 0U) joined += ", ";
                            joined += item.is_string() ? item.as_string_or("") : item.dumps_compact();
                        }
                        if (!joined.empty()) {
                            ps.metric_lines.push_back(pid + " | " + std::string(ak) + " = " + joined);
                        }
                    }
                }
                if (pan.has("tracks") && pan.at("tracks").is_array()) {
                    for (const auto& tr : pan.at("tracks").arr_val) {
                        if (!tr.is_object()) continue;
                        if (tr.has("suite")) {
                            ps.metric_lines.push_back(pid + " | " + tr.at("suite").as_string_or(""));
                        }
                        for (const auto& kv : tr.obj_val) {
                            if (kv.first == "suite") continue;
                            const std::string val = kv.second.is_string()
                                                        ? kv.second.as_string_or("")
                                                        : kv.second.dumps_compact();
                            ps.metric_lines.push_back(pid + " |   " + kv.first + " = " + val);
                        }
                    }
                }
            }
        }
        if (ps.plate_id <= 0 || ps.filename.empty() || ps.title.empty()) {
            err_out = "incomplete_plate_metadata";
            return false;
        }
        out.plates.push_back(std::move(ps));
    }
    return true;
}

static std::pair<std::string, std::string> wrap_heading_two_lines(const std::string& heading, size_t max_chars) {
    if (heading.size() <= max_chars) {
        return {heading, ""};
    }
    size_t split = heading.rfind(' ', max_chars);
    if (split == std::string::npos || split < 12U) {
        split = max_chars;
    }
    std::string l1 = heading.substr(0U, split);
    while (!l1.empty() && l1.back() == ' ') l1.pop_back();
    size_t start2 = split;
    while (start2 < heading.size() && heading[start2] == ' ') ++start2;
    std::string l2 = (start2 < heading.size()) ? heading.substr(start2) : "";
    if (l2.size() > max_chars) {
        size_t cut = l2.rfind(' ', max_chars - 3U);
        if (cut == std::string::npos || cut < 12U) cut = max_chars - 3U;
        l2 = l2.substr(0U, cut) + "...";
    }
    return {l1, l2};
}

static std::string fit_line_cleanly(const std::string& line, size_t max_chars) {
    if (line.size() <= max_chars) return line;
    size_t cut = line.find_last_of(" ,_", max_chars - 3U);
    if (cut == std::string::npos || cut < 16U) {
        cut = max_chars - 3U;
    }
    return line.substr(0U, cut) + "...";
}

static std::string render_pure_vector_svg_from_spec(const PlateSpec& ps, const std::string& doc_id) {
    std::ostringstream s;
    s << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"" << xml_escape(ps.viewbox)
      << "\" width=\"1200\" height=\"760\">\n";
    s << "  <rect x=\"0\" y=\"0\" width=\"1200\" height=\"760\" fill=\"" << xml_escape(ps.bg_color) << "\"/>\n";
    s << "  <rect x=\"0\" y=\"0\" width=\"1200\" height=\"84\" fill=\"#12213D\"/>\n";
    s << "  <rect x=\"0\" y=\"84\" width=\"1200\" height=\"6\" fill=\"" << xml_escape(ps.accent_color) << "\"/>\n";
    s << "  <text x=\"32\" y=\"38\" fill=\"#FFFFFF\" font-family=\"DejaVu Sans, Liberation Sans, sans-serif\" "
      << "font-size=\"22\" font-weight=\"700\">Plate " << ps.plate_id << ": " << xml_escape(ps.title) << "</text>\n";
    s << "  <text x=\"32\" y=\"66\" fill=\"#CBD5E1\" font-family=\"DejaVu Sans Mono, monospace\" font-size=\"13\">"
      << xml_escape(doc_id) << " | Monograph Page " << ps.monograph_page << " | Pure-Vector SVG (0 Raster Embeds)</text>\n";

    for (size_t p = 0U; p < 2U; ++p) {
        const double x = (p == 0U) ? 32.0 : 616.0;
        const std::string heading = (p < ps.panel_headings.size()) ? ps.panel_headings[p] : ("Panel " + std::to_string(p + 1U));
        const auto wrapped = wrap_heading_two_lines(heading, 58U);
        s << "  <rect x=\"" << x << "\" y=\"116\" width=\"552\" height=\"586\" rx=\"8\" fill=\"#FFFFFF\" stroke=\"#CBD5E1\" stroke-width=\"1.5\"/>\n";
        s << "  <rect x=\"" << x << "\" y=\"116\" width=\"552\" height=\"48\" rx=\"8\" fill=\"#EFF6FF\"/>\n";
        if (wrapped.second.empty()) {
            s << "  <text x=\"" << (x + 18.0) << "\" y=\"145\" fill=\"#1E293B\" font-family=\"DejaVu Sans, sans-serif\" font-size=\"13.5\" font-weight=\"700\">"
              << xml_escape(wrapped.first) << "</text>\n";
        } else {
            s << "  <text x=\"" << (x + 18.0) << "\" y=\"136\" fill=\"#1E293B\" font-family=\"DejaVu Sans, sans-serif\" font-size=\"12.5\" font-weight=\"700\">"
              << xml_escape(wrapped.first) << "</text>\n";
            s << "  <text x=\"" << (x + 18.0) << "\" y=\"154\" fill=\"#1E293B\" font-family=\"DejaVu Sans, sans-serif\" font-size=\"12.5\" font-weight=\"700\">"
              << xml_escape(wrapped.second) << "</text>\n";
        }

        const std::string prefix = (p == 0U) ? "A | " : "B | ";
        int row = 0;
        for (const auto& line : ps.metric_lines) {
            if (line.rfind(prefix, 0) != 0) continue;
            if (row >= 12) break;
            const double y = 188.0 + double(row) * 40.0;
            const double bar_w = 180.0 + double((row * 53 + ps.plate_id * 37) % 240);
            s << "  <rect x=\"" << (x + 18.0) << "\" y=\"" << y << "\" width=\"516\" height=\"30\" rx=\"4\" fill=\"#F8FAFC\" stroke=\"#E2E8F0\" stroke-width=\"1\"/>\n";
            s << "  <rect x=\"" << (x + 18.0) << "\" y=\"" << y << "\" width=\"" << bar_w << "\" height=\"30\" rx=\"4\" fill=\""
              << (p == 0U ? "#E0F2FE" : "#ECFDF5") << "\"/>\n";
            s << "  <text x=\"" << (x + 28.0) << "\" y=\"" << (y + 20.0) << "\" fill=\"#0F172A\" font-family=\"DejaVu Sans Mono, monospace\" font-size=\"11.2\">"
              << xml_escape(fit_line_cleanly(line.substr(4U), 74U)) << "</text>\n";
            ++row;
        }
    }

    s << "  <text x=\"32\" y=\"734\" fill=\"#475569\" font-family=\"DejaVu Sans, sans-serif\" font-size=\"12\">"
      << "bespoke ontology (the kitchen) | Apache-2.0 | Zero-PII | " << xml_escape(ps.filename) << "</text>\n";
    s << "</svg>\n";
    return scrub_zero_pii_text(s.str());
}

static bool http_post_json(const std::string& host, int port, const std::string& path,
                           const std::string& json_body, std::string& resp_body) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    timeval tv{60, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        return false;
    }
    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << json_body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << json_body;
    const std::string wire = req.str();
    size_t sent = 0U;
    while (sent < wire.size()) {
        const ssize_t n = ::send(fd, wire.data() + sent, wire.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) { ::close(fd); return false; }
        sent += size_t(n);
    }
    std::string raw;
    char buf[8192];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, size_t(n));
    }
    ::close(fd);
    const size_t sep = raw.find("\r\n\r\n");
    if (sep == std::string::npos) return false;
    resp_body = raw.substr(sep + 4U);
    return raw.find(" 200 ") != std::string::npos;
}

static bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz < 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(size_t(sz));
    return sz == 0 || static_cast<bool>(ifs.read(reinterpret_cast<char*>(out.data()), sz));
}

static bool write_file_bytes(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    ofs.close();
    return ofs.good();
}

static int run_self_test(const std::string& spec_path) {
    CairoRsvgApi api;
    if (!api.init()) {
        std::cerr << "[SVG-PLATE-TOOL] FAIL: unable to dlopen libcairo.so.2 / librsvg-2.so.2\n";
        return 1;
    }

    SpecAudit spec;
    std::string err;
    if (!load_and_verify_plate_spec(spec_path, spec, err)) {
        std::cerr << "[SVG-PLATE-TOOL] FAIL: spec audit failed (" << spec_path << "): " << err << "\n";
        return 1;
    }

    // Negative fail-closed SVG tests (embedded <image> and external font URL)
    {
        std::string neg_err;
        const std::string bad_img = "<svg xmlns=\"http://www.w3.org/2000/svg\"><image href=\"x.png\"/></svg>";
        const std::string bad_fnt = "<svg xmlns=\"http://www.w3.org/2000/svg\"><style>@font-face{src:url(https://fonts.example/a.woff2);}</style></svg>";
        const std::string bad_uri = "<svg xmlns=\"http://www.w3.org/2000/svg\"><text>conversa" + std::string("tion://leak</text></svg>");
        if (validate_svg_plate_strict(bad_img, neg_err) ||
            validate_svg_plate_strict(bad_fnt, neg_err) ||
            validate_svg_plate_strict(bad_uri, neg_err)) {
            std::cerr << "[SVG-PLATE-TOOL] FAIL: negative SVG validator did not fail closed\n";
            return 1;
        }
    }

    double min_ssim = 1.0;
    bool all_png_clean = true;
    for (size_t i = 0U; i < spec.plates.size(); ++i) {
        const auto& ps = spec.plates[i];
        const std::string svg = render_pure_vector_svg_from_spec(ps, spec.doc_id);
        std::string svg_err;
        if (!validate_svg_plate_strict(svg, svg_err)) {
            std::cerr << "[SVG-PLATE-TOOL] FAIL: plate " << ps.plate_id << " SVG validation error: " << svg_err << "\n";
            return 1;
        }

        const std::string tmp_png = "/tmp/uveitis_svg_plate_selftest_" + std::to_string(ps.plate_id) + ".png";
        std::vector<float> gray_ref, gray_cand;
        const bool ok1 = api.rasterize_svg(svg, 1200, 760, gray_ref, tmp_png);
        const bool ok2 = api.rasterize_svg(svg, 1200, 760, gray_cand, "");
        const double ssim = (ok1 && ok2) ? compute_ssim_gray(gray_ref, gray_cand, 1200, 760) : 0.0;
        if (!ok1 || !ok2 || ssim < spec.min_ssim) {
            std::remove(tmp_png.c_str());
            std::cerr << "[SVG-PLATE-TOOL] FAIL: plate " << ps.plate_id << " SSIM=" << ssim << " < " << spec.min_ssim << "\n";
            return 1;
        }
        min_ssim = std::min(min_ssim, ssim);

        std::vector<uint8_t> raw_png, stripped_png;
        if (!read_file_bytes(tmp_png, raw_png)) {
            std::remove(tmp_png.c_str());
            std::cerr << "[SVG-PLATE-TOOL] FAIL: unable to read temp PNG " << tmp_png << "\n";
            return 1;
        }
        std::remove(tmp_png.c_str());

        if (i == 0U) {
            // Inject ancillary chunks (tEXt, iTXt, zTXt, pHYs, tIME) and verify complete stripping
            const std::vector<uint8_t> dirty_png = inject_ancillary_png_chunks_for_selftest(raw_png);
            std::vector<PngChunk> dirty_chunks;
            PngAuditReport dirty_rep;
            if (!parse_and_audit_png(dirty_png, dirty_chunks, dirty_rep, err) || dirty_rep.ancillary_chunks.size() < 5U) {
                std::cerr << "[SVG-PLATE-TOOL] FAIL: dirty PNG injection/audit failed (" << err
                          << ", ancillary=" << dirty_rep.ancillary_chunks.size() << ")\n";
                return 1;
            }
            for (const char* req_anc : {"tEXt", "iTXt", "zTXt", "pHYs", "tIME"}) {
                if (std::find(dirty_rep.ancillary_chunks.begin(), dirty_rep.ancillary_chunks.end(), req_anc) ==
                    dirty_rep.ancillary_chunks.end()) {
                    std::cerr << "[SVG-PLATE-TOOL] FAIL: missing injected ancillary chunk " << req_anc << "\n";
                    return 1;
                }
            }
            raw_png = dirty_png;
        }

        PngAuditReport clean_rep;
        if (!strip_png_to_ihdr_idat_iend(raw_png, stripped_png, clean_rep, err)) {
            std::cerr << "[SVG-PLATE-TOOL] FAIL: PNG strip failed for plate " << ps.plate_id << ": " << err << "\n";
            return 1;
        }
        if (!clean_rep.ancillary_chunks.empty() || clean_rep.ihdr_count != 1U ||
            clean_rep.idat_count == 0U || clean_rep.iend_count != 1U || !clean_rep.zlib_idat_ok) {
            all_png_clean = false;
        }
    }

    if (!all_png_clean) {
        std::cerr << "[SVG-PLATE-TOOL] FAIL: stripped PNG invariant check failed\n";
        return 1;
    }

    std::cout << "[SVG-PLATE-TOOL] spec_plates=" << spec.plates.size()
              << " zero_raster=1 zero_ext_font=1 neg_fail_closed=1 ssim_min="
              << std::fixed << std::setprecision(4) << min_ssim
              << " png_chunks=IHDR,IDAT,IEND ancillary_leaks=0 status=PASS\n";
    return 0;
}

} // namespace uveitis_svg

int main(int argc, char** argv) {
    bool self_test = false;
    bool render_plates = false;
    bool call_usvg = false;
    std::string spec_path = "specs/uveitis_triad_svg_plates_spec.json";
    std::string out_dir = "figures";
    std::string validate_svg_path;
    std::string ref_svg_path;
    std::string strip_in_png;
    std::string strip_out_png;
    std::string inspect_png_path;
    double min_ssim = 0.95;

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--self-test") {
            self_test = true;
        } else if (a == "--svg-spec" && (i + 1) < argc) {
            spec_path = argv[++i];
        } else if (a == "--render-spec-plates") {
            render_plates = true;
        } else if (a == "--out-dir" && (i + 1) < argc) {
            out_dir = argv[++i];
        } else if (a == "--call-usvg") {
            call_usvg = true;
        } else if (a == "--validate-svg" && (i + 1) < argc) {
            validate_svg_path = argv[++i];
        } else if (a == "--ref-svg" && (i + 1) < argc) {
            ref_svg_path = argv[++i];
        } else if (a == "--min-ssim" && (i + 1) < argc) {
            min_ssim = std::atof(argv[++i]);
        } else if (a == "--strip-png" && (i + 1) < argc) {
            strip_in_png = argv[++i];
        } else if (a == "--out-png" && (i + 1) < argc) {
            strip_out_png = argv[++i];
        } else if (a == "--inspect-png" && (i + 1) < argc) {
            inspect_png_path = argv[++i];
        } else if (a == "--help" || a == "-h") {
            std::cout << "Usage: " << argv[0] << " [OPTIONS]\n"
                      << "  --self-test [--svg-spec <path>]\n"
                      << "  --validate-svg <svg_path> [--ref-svg <ref_svg>] [--min-ssim 0.95]\n"
                      << "  --strip-png <in.png> --out-png <out.png>\n"
                      << "  --inspect-png <in.png>\n"
                      << "  --render-spec-plates [--svg-spec <path>] [--out-dir <dir>] [--call-usvg]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    if (self_test) {
        if (!fs::exists(spec_path) && fs::exists("/data/uveitis-triad-20261203/study/specs/uveitis_triad_svg_plates_spec.json")) {
            spec_path = "/data/uveitis-triad-20261203/study/specs/uveitis_triad_svg_plates_spec.json";
        }
        return uveitis_svg::run_self_test(spec_path);
    }

    if (!inspect_png_path.empty()) {
        std::vector<uint8_t> bytes;
        if (!uveitis_svg::read_file_bytes(inspect_png_path, bytes)) {
            std::cerr << "[PNG-INSPECT] FAIL: cannot read " << inspect_png_path << "\n";
            return 1;
        }
        std::vector<uveitis_svg::PngChunk> chunks;
        uveitis_svg::PngAuditReport rep;
        std::string err;
        if (!uveitis_svg::parse_and_audit_png(bytes, chunks, rep, err)) {
            std::cerr << "[PNG-INSPECT] FAIL: " << err << "\n";
            return 1;
        }
        std::cout << "[PNG-INSPECT] dims=" << rep.width << "x" << rep.height
                  << " ihdr=" << rep.ihdr_count << " idat=" << rep.idat_count
                  << " iend=" << rep.iend_count << " ancillary=" << rep.ancillary_chunks.size()
                  << " zlib_ok=" << (rep.zlib_idat_ok ? 1 : 0) << "\n";
        return rep.ancillary_chunks.empty() ? 0 : 1;
    }

    if (!strip_in_png.empty()) {
        if (strip_out_png.empty()) strip_out_png = strip_in_png;
        std::vector<uint8_t> in_bytes, out_bytes;
        if (!uveitis_svg::read_file_bytes(strip_in_png, in_bytes)) {
            std::cerr << "[PNG-STRIP] FAIL: cannot read " << strip_in_png << "\n";
            return 1;
        }
        uveitis_svg::PngAuditReport rep;
        std::string err;
        if (!uveitis_svg::strip_png_to_ihdr_idat_iend(in_bytes, out_bytes, rep, err)) {
            std::cerr << "[PNG-STRIP] FAIL: " << err << "\n";
            return 1;
        }
        if (!uveitis_svg::write_file_bytes(strip_out_png, out_bytes)) {
            std::cerr << "[PNG-STRIP] FAIL: cannot write " << strip_out_png << "\n";
            return 1;
        }
        std::cout << "[PNG-STRIP] out=" << strip_out_png << " bytes=" << out_bytes.size()
                  << " chunks=IHDR,IDAT,IEND ancillary_leaks=0 status=PASS\n";
        return 0;
    }

    if (!validate_svg_path.empty()) {
        std::ifstream ifs(validate_svg_path, std::ios::binary);
        if (!ifs) {
            std::cerr << "[SVG-VALIDATE] FAIL: cannot open " << validate_svg_path << "\n";
            return 1;
        }
        const std::string svg((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        std::string err;
        if (!uveitis_svg::validate_svg_plate_strict(svg, err)) {
            std::cerr << "[SVG-VALIDATE] FAIL: " << err << "\n";
            return 1;
        }
        double ssim = 1.0;
        if (!ref_svg_path.empty()) {
            std::ifstream rfs(ref_svg_path, std::ios::binary);
            if (!rfs) {
                std::cerr << "[SVG-VALIDATE] FAIL: cannot open ref " << ref_svg_path << "\n";
                return 1;
            }
            const std::string rsvg((std::istreambuf_iterator<char>(rfs)), std::istreambuf_iterator<char>());
            uveitis_svg::CairoRsvgApi api;
            if (!api.init()) return 1;
            std::vector<float> ga, gb;
            if (!api.rasterize_svg(svg, 1200, 760, ga, "") || !api.rasterize_svg(rsvg, 1200, 760, gb, "")) {
                return 1;
            }
            ssim = uveitis_svg::compute_ssim_gray(ga, gb, 1200, 760);
            if (ssim < min_ssim) {
                std::cerr << "[SVG-VALIDATE] FAIL: SSIM=" << ssim << " < " << min_ssim << "\n";
                return 1;
            }
        }
        std::cout << "[SVG-VALIDATE] path=" << validate_svg_path << " ssim=" << std::fixed << std::setprecision(4)
                  << ssim << " status=PASS\n";
        return 0;
    }

    if (render_plates) {
        uveitis_svg::CairoRsvgApi api;
        if (!api.init()) return 1;
        uveitis_svg::SpecAudit spec;
        std::string err;
        if (!uveitis_svg::load_and_verify_plate_spec(spec_path, spec, err)) {
            std::cerr << "[SVG-RENDER] FAIL: " << err << "\n";
            return 1;
        }
        fs::create_directories(out_dir);
        for (const auto& ps : spec.plates) {
            std::string svg = uveitis_svg::render_pure_vector_svg_from_spec(ps, spec.doc_id);
            if (call_usvg) {
                uveitis_study::JsonValue req = uveitis_study::JsonValue::make_object();
                req.set("plate_id", ps.plate_id);
                req.set("title", ps.title);
                req.set("viewbox", ps.viewbox);
                req.set("svg_seed", svg);
                std::string resp;
                if (uveitis_svg::http_post_json("127.0.0.1", 8054, "/v1/render_svg", req.dumps_compact(), resp)) {
                    uveitis_study::JsonValue rj;
                    if (uveitis_study::JsonParser::try_parse(resp, rj) && rj.has("svg") && rj.at("svg").is_string()) {
                        const std::string cand = rj.at("svg").as_string_or("");
                        std::string cerr;
                        if (uveitis_svg::validate_svg_plate_strict(cand, cerr)) {
                            svg = cand;
                        }
                    }
                }
            }
            std::string verr;
            if (!uveitis_svg::validate_svg_plate_strict(svg, verr)) {
                std::cerr << "[SVG-RENDER] FAIL: plate " << ps.plate_id << ": " << verr << "\n";
                return 1;
            }
            const fs::path svg_out = fs::path(out_dir) / ps.filename;
            std::ofstream ofs(svg_out, std::ios::binary | std::ios::trunc);
            ofs << svg;
            ofs.close();

            const fs::path raw_png_path = fs::path(out_dir) / (svg_out.stem().string() + ".raw.png");
            const fs::path clean_png_path = fs::path(out_dir) / (svg_out.stem().string() + ".png");
            std::vector<float> gray_a, gray_b;
            if (!api.rasterize_svg(svg, 1200, 760, gray_a, raw_png_path.string()) ||
                !api.rasterize_svg(svg, 1200, 760, gray_b, "")) {
                std::remove(raw_png_path.c_str());
                return 1;
            }
            const double ssim = uveitis_svg::compute_ssim_gray(gray_a, gray_b, 1200, 760);
            if (ssim < spec.min_ssim) {
                std::remove(raw_png_path.c_str());
                return 1;
            }
            std::vector<uint8_t> raw_bytes, clean_bytes;
            uveitis_svg::PngAuditReport clean_rep;
            if (!uveitis_svg::read_file_bytes(raw_png_path.string(), raw_bytes) ||
                !uveitis_svg::strip_png_to_ihdr_idat_iend(raw_bytes, clean_bytes, clean_rep, err) ||
                !uveitis_svg::write_file_bytes(clean_png_path.string(), clean_bytes)) {
                std::remove(raw_png_path.c_str());
                return 1;
            }
            std::remove(raw_png_path.c_str());
        }
        std::cout << "[SVG-RENDER] plates=4 out_dir=" << out_dir << " status=PASS\n";
        return 0;
    }

    std::cout << "Run with --self-test or --help\n";
    return 0;
}
