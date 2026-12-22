// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Gemma 4 default-thinking token-id vectors (follow-up to engine#4807, spec ~/briefs/SOURCE-FIX-TESTS.md).
//
// The prompt-byte goldens in tests/data/templates/gemma4.json are driven through the production
// unified::build_chat_prompt route, then tokenized with the engine's npu::Tokenizer and compared to exact
// official token ids.  Expected ids were produced with the authors' official tokenizer.json
// (sha256 cc8d3a0ce364..., 32,169,626 B, google/gemma-4-26B-A4B-it@4d7ae498...) using
// tokenizers 0.23.3 .encode(rendered, add_special_tokens=False).  The checked-in tokenizer fixture is a
// 10,885 B prune of that file retaining every vocab id, added token, BPE merge and <0xNN> byte token the
// three asserted vectors need; both files produce the same ids in npu::Tokenizer.

#include "npu_template.h"
#include "unified_prompt.h"

#include "../npu/tokenizer.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string escaped(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c == '\\') out += "\\\\";
        else if (c < 0x20 || c >= 0x7f) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02x", c);
            out += buf;
        } else out += char(c);
    }
    return out;
}

onebit::npu::ChatTemplate template_of(const nlohmann::ordered_json& fixture) {
    onebit::npu::ChatTemplate t;
    t.text = fixture.at("template").get<std::string>();
    t.source = "chat_template.jinja";
    t.sha256 = onebit::sha256_hex(reinterpret_cast<const uint8_t*>(t.text.data()), t.text.size());
    t.wants_user_system_prompt = t.text.find("user_system_prompt") != std::string::npos;
    return t;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <gemma4.json> <gemma4-tokenizer-pruned.json>\n", argv[0]);
        return 2;
    }
    if (!onebit::npu::renderer_built()) {
        std::printf("skip  this build has no chat-template renderer (ONEBIT_JINJA=OFF)\n");
        return 77;
    }
    const std::string fixture_path = argv[1];
    const std::string tokenizer_path = argv[2];
    const nlohmann::ordered_json fixture = nlohmann::ordered_json::parse(read_file(fixture_path));
    const nlohmann::ordered_json& prov = fixture.at("provenance");
    const onebit::npu::ChatTemplate tmpl = template_of(fixture);
    check(tmpl.sha256 == prov.at("template_sha256").get<std::string>(),
          "template sha256 matches the pinned authors' chat_template.jinja");
    const std::string tok_bytes = read_file(tokenizer_path);
    const std::string tok_sha = onebit::sha256_hex(reinterpret_cast<const uint8_t*>(tok_bytes.data()), tok_bytes.size());
    check(tok_sha == prov.at("tokenizer_fixture_sha256").get<std::string>(),
          "pruned tokenizer fixture sha256 matches provenance");
    check(prov.at("official_tokenizer_sha256").get<std::string>() ==
              "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
          "provenance names the official tokenizer.json sha256");

    const onebit::npu::Tokenizer tok(tokenizer_path);
    const std::string bos = prov.value("bos_token", std::string());
    const std::string eos = prov.value("eos_token", std::string());
    const onebit::ThinkTemplate no_pack_template{};
    int asserted = 0;
    for (const auto& c : fixture.at("cases")) {
        if (!c.contains("tokens")) continue;
        const std::string name = c.at("name").get<std::string>();
        const std::string label = "gemma4 " + name;
        const nlohmann::ordered_json request = c.at("request");
        const std::string got = onebit::unified::build_chat_prompt(
            request, tmpl, bos, eos, /*route_opens_think=*/false, no_pack_template);
        const std::string want = c.at("expect").get<std::string>();
        const bool prompt_ok = got == want;
        check(prompt_ok, label + ": prompt bytes match the authors' template default");
        if (!prompt_ok) {
            std::printf("     prompt length expected %zu got %zu\n", want.size(), got.size());
            std::printf("     expected: %s\n     got:      %s\n", escaped(want).c_str(), escaped(got).c_str());
        }
        if (c.contains("prompt_sha256")) {
            const std::string got_sha =
                onebit::sha256_hex(reinterpret_cast<const uint8_t*>(got.data()), got.size());
            check(got_sha == c.at("prompt_sha256").get<std::string>(), label + ": prompt sha256 matches fixture");
        }
        const std::vector<int> got_ids = tok.encode(got);
        const std::vector<int> want_ids = c.at("tokens").get<std::vector<int>>();
        const bool ids_ok = got_ids == want_ids;
        check(ids_ok, label + ": token ids match official tokenizer (n=" + std::to_string(want_ids.size()) + ")");
        if (!ids_ok) {
            size_t at = 0;
            while (at < got_ids.size() && at < want_ids.size() && got_ids[at] == want_ids[at]) ++at;
            std::printf("     token mismatch: expected %zu ids, got %zu; first diff index %zu\n",
                        want_ids.size(), got_ids.size(), at);
            const size_t lo = at > 2 ? at - 2 : 0;
            const size_t hi = std::min<size_t>(std::max(want_ids.size(), got_ids.size()), at + 3);
            for (size_t i = lo; i < hi; ++i) {
                const int e = i < want_ids.size() ? want_ids[i] : -1;
                const int g = i < got_ids.size() ? got_ids[i] : -1;
                const std::string ep = e >= 0 ? escaped(tok.decode(std::vector<int>{e})) : "<none>";
                const std::string gp = g >= 0 ? escaped(tok.decode(std::vector<int>{g})) : "<none>";
                std::printf("       [%zu] want=%d (%s) got=%d (%s)\n", i, e, ep.c_str(), g, gp.c_str());
            }
        }
        if (prompt_ok && ids_ok)
            std::printf("ok   %s: ids=%zu template_sha=%.12s\n", name.c_str(), want_ids.size(), tmpl.sha256.c_str());
        ++asserted;
    }
    check(asserted == 3, "three Gemma 4 vectors assert token ids (default, system, thinking on)");
    std::printf("gemma4_token_vectors: %s (%d failure(s), %d vectors)\n", failures ? "FAIL" : "ok", failures, asserted);
    return failures ? 1 : 0;
}
