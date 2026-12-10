// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Sanitized JSONL Session-to-Markdown Transcript Renderer.

#include "mg_json.hpp"

#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: mg_session_to_md <sanitized.jsonl> <output.md>\n";
        return 1;
    }
    std::ifstream ifs(argv[1]);
    if (!ifs.is_open()) {
        std::cerr << "Cannot open input: " << argv[1] << "\n";
        return 1;
    }
    std::ofstream ofs(argv[2], std::ios::trunc);
    if (!ofs.is_open()) {
        std::cerr << "Cannot open output: " << argv[2] << "\n";
        return 1;
    }

    ofs << "# MedGemma Session Transcript\n\n";
    std::string line;
    int turn = 0;
    while (std::getline(ifs, line)) {
        size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        try {
            medgemma::JsonValue jv = medgemma::JsonParser::parse(line);
            ++turn;
            std::string role = jv.has("role") ? jv.at("role").as_str("event") : "event";
            std::string content = jv.has("content") ? jv.at("content").as_str() : jv.dumps_compact();
            ofs << "## Turn " << turn << " (" << role << ")\n\n" << content << "\n\n";
        } catch (const std::exception& e) {
            std::cerr << "Malformed JSONL: " << e.what() << "\n";
            return 1;
        }
    }
    return (turn > 0) ? 0 : 1;
}
