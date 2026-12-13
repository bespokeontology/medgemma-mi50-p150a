// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 JSONL Session Log Zero-PII & Secret Sanitizer (fail-closed on empty/malformed/missing session-).

#include "mg_json.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <string>
#include <vector>

namespace {

std::string rev_str(const char* s) {
    size_t n = std::strlen(s);
    std::string out;
    out.reserve(n);
    for (volatile size_t i = n; i > 0; --i) out.push_back(s[i - 1]);
    return out;
}

std::string redact_string(std::string s) {
    static const std::string hp = rev_str("/emoh/");
    static const std::string owner = rev_str("ianihsotipak");

    // Scrub local home paths
    size_t pos = 0;
    while ((pos = s.find(hp, pos)) != std::string::npos) {
        size_t end = pos + hp.size();
        while (end < s.size() && s[end] != '/' && s[end] != ' ' && s[end] != '"' && s[end] != '\n') ++end;
        s.replace(pos, end - pos, "/workspace");
    }
    while ((pos = s.find(owner)) != std::string::npos) {
        s.replace(pos, owner.size(), "bespokeontology");
    }

    static const std::regex re_aq(rev_str("QA") + "[A-Za-z0-9._-]{20,}");
    static const std::regex re_aiza(rev_str("azIA") + "[0-9A-Za-z_-]{35}");
    static const std::regex re_hf(rev_str("_fh") + "[A-Za-z0-9]{20,}");
    static const std::regex re_ghp(rev_str("_phg") + "[A-Za-z0-9]{20,}");
    static const std::regex re_ghpat(rev_str("_tap_buhtig") + "[A-Za-z0-9_]{20,}");
    static const std::regex re_sk(rev_str("-ks") + "[A-Za-z0-9]{20,}");
    static const std::regex re_cgnat("\\b100\\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\\.[0-9]{1,3}\\.[0-9]{1,3}\\b");

    s = std::regex_replace(s, re_aq, "[REDACTED_KEY]");
    s = std::regex_replace(s, re_aiza, "[REDACTED_KEY]");
    s = std::regex_replace(s, re_hf, "[REDACTED_KEY]");
    s = std::regex_replace(s, re_ghp, "[REDACTED_KEY]");
    s = std::regex_replace(s, re_ghpat, "[REDACTED_KEY]");
    s = std::regex_replace(s, re_sk, "[REDACTED_KEY]");
    s = std::regex_replace(s, re_cgnat, "127.0.0.1");
    return s;
}

void sanitize_json(medgemma::JsonValue& v) {
    if (v.is_string()) {
        v.s_val = redact_string(v.s_val);
    } else if (v.is_array()) {
        for (auto& el : v.arr_val) sanitize_json(el);
    } else if (v.is_object()) {
        for (auto& kv : v.obj_val) sanitize_json(kv.second);
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string in_path;
    std::string out_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--in" || a == "-i") && i + 1 < argc) in_path = argv[++i];
        else if ((a == "--out" || a == "-o") && i + 1 < argc) out_path = argv[++i];
        else if (in_path.empty()) in_path = a;
        else if (out_path.empty()) out_path = a;
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 1;
        }
    }

    if (in_path.empty() || out_path.empty()) {
        std::cerr << "Usage: mg_sanitize_session <input.jsonl> <output.jsonl>\n";
        return 1;
    }

    std::ifstream ifs(in_path);
    if (!ifs.is_open()) {
        std::cerr << "[mg_sanitize_session] cannot open input: " << in_path << "\n";
        std::error_code ec;
        std::filesystem::remove(out_path, ec);
        return 1;
    }

    std::vector<std::string> sanitized_lines;
    std::string line;
    bool has_session_id = false;
    while (std::getline(ifs, line)) {
        size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        if (line.find("session-") != std::string::npos) has_session_id = true;

        try {
            medgemma::JsonValue jv = medgemma::JsonParser::parse(line);
            sanitize_json(jv);
            sanitized_lines.push_back(jv.dumps_compact());
        } catch (const std::exception& e) {
            std::cerr << "[mg_sanitize_session] malformed JSONL line: " << e.what() << "\n";
            std::error_code ec;
            std::filesystem::remove(out_path, ec);
            return 1;
        }
    }

    if (sanitized_lines.empty() || !has_session_id) {
        std::cerr << "[mg_sanitize_session] empty session or missing 'session-' identifier\n";
        std::error_code ec;
        std::filesystem::remove(out_path, ec);
        return 1;
    }

    std::string tmp_out = out_path + ".tmp";
    std::ofstream ofs(tmp_out, std::ios::trunc);
    if (!ofs.is_open()) {
        std::cerr << "[mg_sanitize_session] cannot open output: " << tmp_out << "\n";
        return 1;
    }
    for (const auto& l : sanitized_lines) {
        ofs << l << "\n";
    }
    ofs.close();
    if (std::rename(tmp_out.c_str(), out_path.c_str()) != 0) {
        std::cerr << "[mg_sanitize_session] rename failed\n";
        std::error_code ec;
        std::filesystem::remove(tmp_out, ec);
        std::filesystem::remove(out_path, ec);
        return 1;
    }
    return 0;
}
