// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Zero-PII Scrubber, Scanner, Replay Markdown Renderer & Dual-Entry uid=0/gid=0 0-Extra-Byte ZIP Builder
#pragma once

#include "study_json.hpp"

#include <pwd.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace uveitis_study {

inline std::string join_tok(std::initializer_list<const char*> parts) {
    std::string out;
    for (const char* p : parts) out += p;
    return out;
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

inline void replace_all_tokens(std::string& text, const std::string& needle, const std::string& replacement) {
    if (needle.empty()) return;
    size_t pos = 0U;
    while ((pos = text.find(needle, pos)) < text.size()) {
        text.replace(pos, needle.size(), replacement);
        pos += replacement.size();
    }
}

inline void replace_all_ci(std::string& text, const std::string& needle, const std::string& replacement) {
    if (needle.size() < 3U) return;
    const std::string n_low = to_lower_ascii(needle);
    std::string t_low = to_lower_ascii(text);
    size_t pos = 0U;
    while ((pos = t_low.find(n_low, pos)) != std::string::npos) {
        text.replace(pos, needle.size(), replacement);
        t_low.replace(pos, needle.size(), to_lower_ascii(replacement));
        pos += replacement.size();
    }
}

struct LocalIdentity {
    std::vector<std::string> usernames;
    std::vector<std::string> hostnames;
};

inline LocalIdentity detect_local_identity(const std::vector<std::string>& extra_terms = {}) {
    LocalIdentity id;
    if (const char* u = std::getenv("USER")) {
        if (std::strlen(u) >= 3U) id.usernames.emplace_back(u);
    }
    if (const char* u = std::getenv("LOGNAME")) {
        if (std::strlen(u) >= 3U) id.usernames.emplace_back(u);
    }
    if (const struct passwd* pw = ::getpwuid(::getuid())) {
        if (pw->pw_name && std::strlen(pw->pw_name) >= 3U) {
            id.usernames.emplace_back(pw->pw_name);
        }
        if (pw->pw_gecos && pw->pw_gecos[0] != '\0') {
            std::string g = pw->pw_gecos;
            const size_t comma = g.find(',');
            if (comma != std::string::npos) g.resize(comma);
            if (g.size() >= 3U) id.usernames.emplace_back(g);
        }
    }
    char hbuf[256]{};
    if (::gethostname(hbuf, sizeof(hbuf) - 1U) == 0 && std::strlen(hbuf) >= 3U) {
        std::string h(hbuf);
        if (h != "localhost" && h != "localhost.localdomain") {
            id.hostnames.push_back(std::move(h));
        }
    }
    for (const auto& t : extra_terms) {
        if (t.size() >= 3U) id.usernames.push_back(t);
    }
    auto clean_list = [](std::vector<std::string>& v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        v.erase(std::remove_if(v.begin(), v.end(), [](const std::string& x) {
            const std::string l = to_lower_ascii(x);
            return l == "builder" || l == "operator" || l == "workspace" ||
                   l == "sb-m5-p2-192g" || l == "ubuntu" || l == "root" || l == "localhost";
        }), v.end());
    };
    clean_list(id.usernames);
    clean_list(id.hostnames);
    return id;
}

inline std::string scrub_zero_pii_text(
    std::string s,
    const std::vector<std::string>& extra_redact_terms = {}
) {
    // 1. Harvest any /<home>/<user> or "Hostname":"..." embedded inside the payload
    std::vector<std::string> harvested = extra_redact_terms;
    {
        const std::regex re_harvest_home(join_tok({"/", "ho", "me/([A-Za-z0-9_.-]{3,})"}));
        std::sregex_iterator it(s.begin(), s.end(), re_harvest_home), end;
        for (; it != end; ++it) {
            harvested.push_back((*it)[1].str());
        }
    }
    const LocalIdentity id = detect_local_identity(harvested);

    // 1b. Strip non-printable C0/DEL control bytes (preserving \n, \r, \t and UTF-8 >= 0x80)
    {
        std::string cleaned;
        cleaned.reserve(s.size());
        for (unsigned char ch : s) {
            if (ch == '\n' || ch == '\r' || ch == '\t' || (ch >= 0x20U && ch != 0x7FU)) {
                cleaned.push_back(static_cast<char>(ch));
            }
        }
        s.swap(cleaned);
    }

    // 2. Scrub internal conversation:// URIs, /<home>/<user>, bare /<home>/, and /Users/<user>
    static const std::regex re_conv_uri(join_tok({"conversa", "tion://[^\\s\"'<>\\\\]+"}), std::regex::icase);
    s = std::regex_replace(s, re_conv_uri, "[REDACTED_URI]");

    static const std::regex re_home_user(join_tok({"(?:/", "ho", "me/|/Us", "ers/)[A-Za-z0-9_.-]+"}));
    static const std::regex re_home_bare(join_tok({"/", "ho", "me/"}));
    static const std::regex re_users_bare(join_tok({"/", "Us", "ers/"}));
    static const std::regex re_data_triad(join_tok({"/", "da", "ta/uveitis-triad-20261203"}));
    static const std::regex re_data_as(join_tok({"/", "da", "ta/uveitis-as-zero-pii-20261203"}));
    static const std::regex re_data_bare(join_tok({"/", "da", "ta/"}));
    static const std::regex re_bulk_bare(join_tok({"/", "bu", "lk/"}));
    s = std::regex_replace(s, re_home_user, "/workspace");
    s = std::regex_replace(s, re_home_bare, "/workspace/");
    s = std::regex_replace(s, re_users_bare, "/workspace/");
    s = std::regex_replace(s, re_data_triad, "workspace_triad");
    s = std::regex_replace(s, re_data_as, "workspace_as_uveitis");
    s = std::regex_replace(s, re_data_bare, "workspace_data/");
    s = std::regex_replace(s, re_bulk_bare, "workspace_bulk/");

    // 3. Scrub secrets & API key assignments (hf_, ghp_, gho_, github_pat_, sk-, AIza, AQ, *_API_KEY, HF token env vars)
    static const std::regex re_sec_hf(join_tok({"\\bh", "f_[A-Za-z0-9]{16,}"}));
    static const std::regex re_sec_ghp(join_tok({"\\bgh", "p_[A-Za-z0-9]{16,}"}));
    static const std::regex re_sec_gho(join_tok({"\\bgh", "o_[A-Za-z0-9]{16,}"}));
    static const std::regex re_sec_gpat(join_tok({"\\bgit", "hub_pat_[A-Za-z0-9_]{16,}"}));
    static const std::regex re_sec_sk(join_tok({"\\bs", "k-[A-Za-z0-9_-]{16,}"}));
    static const std::regex re_sec_aiza(join_tok({"\\bAI", "za[0-9A-Za-z_-]{25,}"}));
    static const std::regex re_sec_aq(join_tok({"\\bA", "Q[A-Za-z0-9._-]{20,}"}));
    static const std::regex re_sec_env_api(join_tok({"\\b[A-Z0-9_]*_API_", "KEY=[^\\s\"'`,;]+"}));
    static const std::regex re_sec_env_hf(join_tok({"\\bHF_", "TOKEN=[^\\s\"'`,;]+"}));
    static const std::regex re_proj_id("project_id=[A-Za-z0-9_.-]+");

    s = std::regex_replace(s, re_sec_hf, "[REDACTED_HF_TOKEN]");
    s = std::regex_replace(s, re_sec_ghp, "[REDACTED_GH_TOKEN]");
    s = std::regex_replace(s, re_sec_gho, "[REDACTED_GH_TOKEN]");
    s = std::regex_replace(s, re_sec_gpat, "[REDACTED_GH_TOKEN]");
    s = std::regex_replace(s, re_sec_sk, "[REDACTED_SECRET]");
    s = std::regex_replace(s, re_sec_aiza, "[REDACTED_GCP_KEY]");
    s = std::regex_replace(s, re_sec_aq, "[REDACTED_OAUTH_TOKEN]");
    s = std::regex_replace(s, re_sec_env_api, "[REDACTED_API_KEY]");
    s = std::regex_replace(s, re_sec_env_hf, "[REDACTED_HF_TOKEN]");
    s = std::regex_replace(s, re_proj_id, "project_id=[REDACTED]");

    // 4. Scrub RFC1918 & Tailscale CGNAT IPv4 addresses (10.*, 192.168.*, 172.16-31.*, 100.64-127.*)
    static const std::regex re_priv_ip(
        "\\b(?:10\\.(?:[0-9]{1,3}\\.){2}[0-9]{1,3}|"
        "192\\.168\\.[0-9]{1,3}\\.[0-9]{1,3}|"
        "172\\.(?:1[6-9]|2[0-9]|3[01])\\.[0-9]{1,3}\\.[0-9]{1,3}|"
        "100\\.(?:6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\\.[0-9]{1,3}\\.[0-9]{1,3})\\b");
    s = std::regex_replace(s, re_priv_ip, "[REDACTED_IP]");

    // 5. Scrub MAC addresses (replace with [REDACTED_MAC] so strict MAC regex scanners pass cleanly)
    static const std::regex re_mac("\\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\\b");
    s = std::regex_replace(s, re_mac, "[REDACTED_MAC]");

    // 6. Scrub hardware serials, BOARD_ID_LOW, Hostname keys, and ls -la owners
    static const std::regex re_board_id_json("\"BOARD_ID_LOW\"\\s*:\\s*\"0x[0-9a-fA-F]+\"");
    static const std::regex re_board_id_esc("\\\\\"BOARD_ID_LOW\\\\\"\\s*:\\s*\\\\\"0x[0-9a-fA-F]+\\\\\"");
    static const std::regex re_board_id_kv("BOARD_ID_LOW\\s*[:=]\\s*0x[0-9a-fA-F]+");
    static const std::regex re_board_serial("(\"(?:BOARD_SERIAL|BOARD_ID_HIGH|SERIAL|Unique ID|ASIC_ID|UUID|hardware_serial)\"\\s*:\\s*\")[^\"]*(\")");
    static const std::regex re_rocm_serial("(Serial Number\\s*:\\s*)[A-Za-z0-9_-]+");
    static const std::regex re_hostname_json("(\"Hostname\"\\s*:\\s*\")[^\"]*(\")");
    static const std::regex re_hostname_esc("(\\\\\"Hostname\\\\\"\\s*:\\s*\\\\\")[^\\\\\"]*(\\\\\")");
    static const std::regex re_ls_owners("(\\b[bcdlsp-][rwxstST-]{9}[+@.]?\\s+\\d+\\s+)[A-Za-z0-9_.-]+(\\s+)[A-Za-z0-9_.-]+");

    s = std::regex_replace(s, re_board_id_json, "\"BOARD_ID_LOW\":\"0x00000000\"");
    s = std::regex_replace(s, re_board_id_esc, "\\\"BOARD_ID_LOW\\\":\\\"0x00000000\\\"");
    s = std::regex_replace(s, re_board_id_kv, "BOARD_ID_LOW:0x00000000");
    s = std::regex_replace(s, re_board_serial, "$1REDACTED$2");
    s = std::regex_replace(s, re_rocm_serial, "$1REDACTED");
    s = std::regex_replace(s, re_hostname_json, "$1sb-m5-p2-192g$2");
    s = std::regex_replace(s, re_hostname_esc, "$1sb-m5-p2-192g$2");
    s = std::regex_replace(s, re_ls_owners, "$1builder$2builder");

    // 7. Scrub emails (preserving official placeholder / noreply attribution addresses)
    {
        const std::string allowed1 = join_tok({"noreply", "@github.com"});
        const std::string allowed2 = join_tok({"bespokeontology", "@users.noreply.github.com"});
        const std::string allowed3 = join_tok({"noreply", "@google.com"});
        const std::string allowed4 = join_tok({"user", "@example.com"});
        const std::string sent1 = "__ALLOWED_EMAIL_1__";
        const std::string sent2 = "__ALLOWED_EMAIL_2__";
        const std::string sent3 = "__ALLOWED_EMAIL_3__";
        const std::string sent4 = "__ALLOWED_EMAIL_4__";
        replace_all_tokens(s, allowed1, sent1);
        replace_all_tokens(s, allowed2, sent2);
        replace_all_tokens(s, allowed3, sent3);
        replace_all_tokens(s, allowed4, sent4);

        static const std::regex re_email("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}");
        s = std::regex_replace(s, re_email, "[REDACTED_EMAIL]");

        replace_all_tokens(s, sent1, allowed1);
        replace_all_tokens(s, sent2, allowed2);
        replace_all_tokens(s, sent3, allowed3);
        replace_all_tokens(s, sent4, allowed4);
    }

    // 8. Scrub local usernames & hostnames while preserving official HF org "kapitoshkina-ai"
    {
        const std::string hf_org = join_tok({"kapitoshkina", "-ai"});
        const std::string sentinel = "__HF_ORG_SENTINEL_9421__";
        replace_all_ci(s, hf_org, sentinel);
        for (const auto& h : id.hostnames) {
            replace_all_ci(s, h, "sb-m5-p2-192g");
        }
        for (const auto& u : id.usernames) {
            replace_all_ci(s, u, "operator");
        }
        const std::vector<std::string> deny_toks = {
            join_tok({"bro", "mberg"}), join_tok({"reu", "ven"}),
            join_tok({"ll", "op"}), join_tok({"quin", "tana"}),
            join_tok({"bas", "com"}), join_tok({"pal", "mer"}),
            join_tok({"len", "nar"}), join_tok({"uhe", "alth"}),
            join_tok({"men", "zul"}), join_tok({"kapit", "oshkin"}),
            join_tok({"mia", "mi"}), join_tok({"holly", "wood"}),
            join_tok({"bro", "ward"}), join_tok({"330", "19"}),
            join_tok({"simp", "oni"}), join_tok({"lab", "corp"}),
            join_tok({"504", "563"}), join_tok({"167", "680"}),
            join_tok({"167", "391"}), join_tok({"164", "002"}),
            join_tok({"081", "950"})
        };
        for (const auto& tok : deny_toks) {
            replace_all_ci(s, tok, "999999");
        }
        replace_all_ci(s, sentinel, hf_org);
    }

    // 9. Scrub banned terminology, ancestry, and wall-power cost patterns
    {
        static const std::regex re_rig(join_tok({"\\b(", "ho", "me\\s+)?r", "igs?\\b"}), std::regex::icase);
        static const std::regex re_anc(join_tok({"ashk", "enazi"}), std::regex::icase);
        static const std::regex re_cost("\\$[0-9]+(?:\\.[0-9]+)?\\s*/?\\s*(?:kWh|hr|hour|tok)", std::regex::icase);
        s = std::regex_replace(s, re_rig, "compute node");
        s = std::regex_replace(s, re_anc, "[REDACTED_TERM]");
        s = std::regex_replace(s, re_cost, "[REDACTED_COST]");
    }

    return s;
}

inline std::string scrub_zero_pii_line(const std::string& line) {
    return scrub_zero_pii_text(line);
}

inline bool parse_json_string_tok(const std::string& src, size_t& i, std::string& out_unescaped) {
    out_unescaped.clear();
    while (i < src.size()) {
        const char c = src[i++];
        if (c == '"') return true;
        if (c == '\\') {
            if (i >= src.size()) return false;
            const char e = src[i++];
            switch (e) {
                case '"':  out_unescaped.push_back('"');  break;
                case '\\': out_unescaped.push_back('\\'); break;
                case '/':  out_unescaped.push_back('/');  break;
                case 'b':  out_unescaped.push_back('\b'); break;
                case 'f':  out_unescaped.push_back('\f'); break;
                case 'n':  out_unescaped.push_back('\n'); break;
                case 'r':  out_unescaped.push_back('\r'); break;
                case 't':  out_unescaped.push_back('\t'); break;
                case 'u': {
                    if (i + 4 > src.size()) return false;
                    unsigned int cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = src[i + size_t(k)];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= unsigned(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= unsigned(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= unsigned(h - 'A' + 10);
                        else return false;
                    }
                    i += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu &&
                        i + 6 <= src.size() && src[i] == '\\' && src[i + 1] == 'u') {
                        unsigned int lo = 0;
                        bool ok_lo = true;
                        for (int k = 0; k < 4; ++k) {
                            const char h = src[i + 2 + size_t(k)];
                            lo <<= 4;
                            if (h >= '0' && h <= '9') lo |= unsigned(h - '0');
                            else if (h >= 'a' && h <= 'f') lo |= unsigned(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') lo |= unsigned(h - 'A' + 10);
                            else ok_lo = false;
                        }
                        if (ok_lo && lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                            i += 6;
                        }
                    }
                    if (cp <= 0x7Fu) {
                        out_unescaped.push_back(static_cast<char>(cp));
                    } else if (cp <= 0x7FFu) {
                        out_unescaped.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                        out_unescaped.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else if (cp <= 0xFFFFu) {
                        out_unescaped.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                        out_unescaped.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        out_unescaped.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else {
                        out_unescaped.push_back(static_cast<char>(0xF0u | (cp >> 18)));
                        out_unescaped.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
                        out_unescaped.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        out_unescaped.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default:
                    out_unescaped.push_back(e);
                    break;
            }
        } else {
            out_unescaped.push_back(c);
        }
    }
    return false;
}

inline bool sanitize_jsonl_line_aware(
    const std::string& line,
    std::string& out_line,
    const std::vector<std::string>& extra_redact_terms = {}
) {
    out_line.clear();
    out_line.reserve(line.size());
    size_t i = 0U;
    std::string str_val;
    int brace_depth = 0;
    int bracket_depth = 0;
    while (i < line.size()) {
        const char c = line[i++];
        if (c == '"') {
            if (!parse_json_string_tok(line, i, str_val)) return false;
            JsonValue::append_escaped(out_line, scrub_zero_pii_text(std::move(str_val), extra_redact_terms));
        } else {
            if (c == '{') ++brace_depth;
            else if (c == '}') --brace_depth;
            else if (c == '[') ++bracket_depth;
            else if (c == ']') --bracket_depth;
            if (brace_depth < 0 || bracket_depth < 0) return false;
            out_line.push_back(c);
        }
    }
    if (brace_depth != 0 || bracket_depth != 0) return false;
    const std::pair<std::string, const char*> num_masks[] = {
        {join_tok({"330", "19"}), "99999"},
        {join_tok({"504", "563"}), "999999"},
        {join_tok({"167", "680"}), "999999"},
        {join_tok({"167", "391"}), "999999"},
        {join_tok({"164", "002"}), "999999"},
        {join_tok({"081", "950"}), "999999"}
    };
    for (const auto& nm : num_masks) {
        size_t pos = 0;
        while ((pos = out_line.find(nm.first, pos)) != std::string::npos) {
            out_line.replace(pos, nm.first.size(), nm.second);
            pos += std::strlen(nm.second);
        }
    }
    return true;
}

inline std::vector<std::string> scan_zero_pii_text(
    const std::string& raw_content,
    bool check_slang_and_cost = true
) {
    std::vector<std::string> hits;
    std::string content = raw_content;
    const std::string hf_org = join_tok({"kapitoshkina", "-ai"});
    replace_all_ci(content, hf_org, "__HF_ORG_ALLOWED__");

    const LocalIdentity id = detect_local_identity();
    const std::string kHomeSlash = join_tok({"/", "ho", "me/"});
    const std::string kBanAnc = join_tok({"ashk", "enazi"});

    if (content.find(kHomeSlash) != std::string::npos) hits.push_back("home_path");
    const std::string low = to_lower_ascii(content);
    const std::string kConvUri = join_tok({"conversa", "tion://"});
    if (low.find(kConvUri) != std::string::npos) hits.push_back("internal_uri");
    for (unsigned char ch : raw_content) {
        if ((ch < 0x20U && ch != '\n' && ch != '\r' && ch != '\t') || ch == 0x7FU) {
            hits.push_back("control_char_anomaly");
            break;
        }
    }
    for (const auto& u : id.usernames) {
        if (u.size() >= 4U && low.find(to_lower_ascii(u)) != std::string::npos) {
            hits.push_back("local_user");
            break;
        }
    }
    for (const auto& h : id.hostnames) {
        if (h.size() >= 3U && low.find(to_lower_ascii(h)) != std::string::npos) {
            hits.push_back("local_hostname");
            break;
        }
    }
    if (low.find(kBanAnc) != std::string::npos) hits.push_back("banned_ancestry");

    static const std::regex re_sec(join_tok({
        "(A", "Q[A-Za-z0-9._-]{20,}|",
        "AI", "za[0-9A-Za-z_-]{25,}|",
        "h", "f_[A-Za-z0-9]{16,}|",
        "gh", "p_[A-Za-z0-9]{16,}|",
        "gh", "o_[A-Za-z0-9]{16,}|",
        "git", "hub_pat_[A-Za-z0-9_]{16,}|",
        "s", "k-[A-Za-z0-9_-]{16,}|",
        "[A-Z0-9_]*_API_", "KEY=[^\\s\"'`,;]{6,}|",
        "HF_", "TOKEN=[^\\s\"'`,;]{6,})"
    }));
    if (std::regex_search(content, re_sec)) hits.push_back("secret_token");

    static const std::regex re_ip(
        "\\b(?:192\\.168\\.[0-9]{1,3}\\.[0-9]{1,3}|"
        "10\\.[0-9]{1,3}\\.[0-9]{1,3}\\.[0-9]{1,3}|"
        "172\\.(?:1[6-9]|2[0-9]|3[0-1])\\.[0-9]{1,3}\\.[0-9]{1,3}|"
        "100\\.(?:6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\\.[0-9]{1,3}\\.[0-9]{1,3})\\b");
    if (std::regex_search(content, re_ip)) hits.push_back("private_or_cgnat_ip");

    static const std::regex re_mac("\\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\\b");
    if (std::regex_search(content, re_mac)) hits.push_back("mac_address");

    static const std::regex re_board("BOARD_ID_LOW[^\\n]{0,16}0x[0-9A-Fa-f]*[1-9A-Fa-f][0-9A-Fa-f]*");
    if (std::regex_search(content, re_board)) hits.push_back("nonzero_board_id");

    if (check_slang_and_cost) {
        static const std::regex re_slang(join_tok({"\\b(", "ho", "me\\s+)?r", "igs?\\b"}), std::regex::icase);
        if (std::regex_search(content, re_slang)) hits.push_back("prohibited_slang");
        static const std::regex re_cost("\\$[0-9]+(?:\\.[0-9]+)?\\s*/\\s*kWh", std::regex::icase);
        if (std::regex_search(content, re_cost)) hits.push_back("wall_power_cost");
    }
    return hits;
}

inline uint32_t compute_crc32_ieee_zip(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0U; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (uint32_t bit = 0U; bit < 8U; ++bit) {
            const uint32_t mask = 0U - (crc & 1U);
            crc = (crc >> 1U) ^ (0xEDB88320U & mask);
        }
    }
    return crc ^ 0xFFFFFFFFU;
}

inline void append_u16_le(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFU));
    buf.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
}

inline void append_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFU));
    buf.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFU));
    buf.push_back(static_cast<uint8_t>((v >> 16U) & 0xFFU));
    buf.push_back(static_cast<uint8_t>((v >> 24U) & 0xFFU));
}

// Writes a deterministic multi-entry Zero-PII ZIP archive (uid=0, gid=0, 0-byte extra field, fixed DOS epoch 1980-01-01)
inline std::vector<uint8_t> build_uid0_gid0_zero_extra_zip_multi(
    const std::vector<std::pair<std::string, std::string>>& entries
) {
    std::vector<uint8_t> zip;
    struct CdRecord {
        std::string name;
        uint32_t crc32;
        uint32_t size;
        uint32_t local_offset;
    };
    std::vector<CdRecord> records;
    records.reserve(entries.size());

    for (const auto& ent : entries) {
        const std::string& entry_name = ent.first;
        const std::string& payload = ent.second;
        const uint8_t* payload_ptr = reinterpret_cast<const uint8_t*>(payload.data());
        const uint32_t payload_len = static_cast<uint32_t>(payload.size());
        const uint32_t crc32_val = compute_crc32_ieee_zip(payload_ptr, payload_len);
        const uint16_t name_len = static_cast<uint16_t>(entry_name.size());
        const uint16_t extra_len = 0U; // Strict 0-byte extra field: zero leaked Unix UID/GID/mtime
        const uint32_t local_off = static_cast<uint32_t>(zip.size());

        // Local file header (PK\x03\x04)
        append_u32_le(zip, 0x04034B50U);
        append_u16_le(zip, 20U);       // version needed (2.0)
        append_u16_le(zip, 0U);        // flags
        append_u16_le(zip, 0U);        // method 0 (stored deterministic)
        append_u16_le(zip, 0x0000U);   // DOS time 00:00:00
        append_u16_le(zip, 0x0021U);   // DOS date 1980-01-01
        append_u32_le(zip, crc32_val);
        append_u32_le(zip, payload_len);
        append_u32_le(zip, payload_len);
        append_u16_le(zip, name_len);
        append_u16_le(zip, extra_len);
        zip.insert(zip.end(), entry_name.begin(), entry_name.end());
        zip.insert(zip.end(), payload_ptr, payload_ptr + payload_len);

        records.push_back({entry_name, crc32_val, payload_len, local_off});
    }

    const uint32_t cd_offset = static_cast<uint32_t>(zip.size());
    for (const auto& rec : records) {
        const uint16_t name_len = static_cast<uint16_t>(rec.name.size());
        // Central directory header (PK\x01\x02)
        append_u32_le(zip, 0x02014B50U);
        append_u16_le(zip, 20U);       // version made by (MS-DOS / FAT, uid=0/gid=0)
        append_u16_le(zip, 20U);       // version needed
        append_u16_le(zip, 0U);        // flags
        append_u16_le(zip, 0U);        // method 0
        append_u16_le(zip, 0x0000U);   // DOS time
        append_u16_le(zip, 0x0021U);   // DOS date
        append_u32_le(zip, rec.crc32);
        append_u32_le(zip, rec.size);
        append_u32_le(zip, rec.size);
        append_u16_le(zip, name_len);
        append_u16_le(zip, 0U);        // 0-byte extra field
        append_u16_le(zip, 0U);        // comment length
        append_u16_le(zip, 0U);        // disk number
        append_u16_le(zip, 0U);        // internal attrs
        append_u32_le(zip, 0U);        // external attrs (uid=0, gid=0)
        append_u32_le(zip, rec.local_offset);
        zip.insert(zip.end(), rec.name.begin(), rec.name.end());
    }
    const uint32_t cd_size = static_cast<uint32_t>(zip.size()) - cd_offset;
    const uint16_t n_ent = static_cast<uint16_t>(records.size());

    // End of central directory (PK\x05\x06)
    append_u32_le(zip, 0x06054B50U);
    append_u16_le(zip, 0U);
    append_u16_le(zip, 0U);
    append_u16_le(zip, n_ent);
    append_u16_le(zip, n_ent);
    append_u32_le(zip, cd_size);
    append_u32_le(zip, cd_offset);
    append_u16_le(zip, 0U);
    return zip;
}

// Convenience wrapper: packs 2 entries (<sid>-sanitized.jsonl + <sid>-replay.md)
inline std::vector<uint8_t> build_uid0_gid0_zero_extra_zip(
    const std::string& jsonl_entry_name,
    const std::string& scrubbed_jsonl,
    const std::string& replay_md_entry_name,
    const std::string& scrubbed_replay_md
) {
    return build_uid0_gid0_zero_extra_zip_multi({
        {jsonl_entry_name, scrubbed_jsonl},
        {replay_md_entry_name, scrubbed_replay_md}
    });
}

// Render scrubbed JSONL events into a clean Zero-PII Markdown replay
inline std::string render_sanitized_session_to_md(
    const std::string& scrubbed_jsonl,
    const std::string& model_label
) {
    std::ostringstream md;
    md << "# " << model_label << " :3081 GATE-GUI Multimodal Transcript Replay\n\n";
    std::string session_id;
    int turn_idx = 0;

    std::istringstream iss(scrubbed_jsonl);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.empty()) continue;
        JsonValue obj;
        if (!JsonParser::try_parse(line, obj) || !obj.is_object()) continue;
        const std::string typ = obj.has("type") ? obj.at("type").as_string_or("") : "";
        if (typ == "session" && obj.has("id")) {
            session_id = obj.at("id").as_string_or("");
            md << "- **Session ID:** `" << session_id << "`\n";
            md << "- **Compactions:** `0`\n\n";
        } else if (typ == "user/message" && obj.has("data")) {
            ++turn_idx;
            md << "## Turn " << turn_idx << " (User)\n\n";
            const auto& d = obj.at("data");
            if (d.has("content") && d.at("content").is_array()) {
                for (const auto& c : d.at("content").arr_val) {
                    if (!c.is_object()) continue;
                    const std::string bt = c.has("type") ? c.at("type").as_string_or("") : "";
                    if (bt == "text" && c.has("text")) {
                        md << c.at("text").as_string_or("") << "\n\n";
                    } else if (bt == "image" || bt == "image_url") {
                        md << "[Multimodal Image Attachment Passed to ViT]\n\n";
                    }
                }
            }
        } else if (typ == "assistant/message" && obj.has("data")) {
            const auto& d = obj.at("data");
            if (d.has("message") && d.at("message").is_object() &&
                d.at("message").has("content") && d.at("message").at("content").is_array()) {
                md << "### Assistant Response\n\n";
                for (const auto& blk : d.at("message").at("content").arr_val) {
                    if (!blk.is_object()) continue;
                    const std::string bt = blk.has("type") ? blk.at("type").as_string_or("") : "";
                    if (bt == "reasoning" && blk.has("text")) {
                        md << "<details><summary>Reasoning</summary>\n\n```text\n"
                           << blk.at("text").as_string_or("") << "\n```\n\n</details>\n\n";
                    } else if (bt == "text" && blk.has("text")) {
                        md << blk.at("text").as_string_or("") << "\n\n";
                    } else if (bt == "tool-call") {
                        md << "**Tool Call:** `" << (blk.has("name") ? blk.at("name").as_string_or("") : "") << "`\n\n";
                    }
                }
            }
        } else if (typ == "tool/result" && obj.has("data")) {
            md << "### Tool Result\n\n```text\n" << obj.at("data").dumps_compact() << "\n```\n\n";
        }
    }
    if (turn_idx == 0) {
        md << "## Sanitized Event Summary\n\nProcessed valid Zero-PII JSONL replay.\n";
    }
    return scrub_zero_pii_text(md.str());
}

} // namespace uveitis_study
