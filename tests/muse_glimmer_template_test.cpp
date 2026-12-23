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
//
// The Muse-Glimmer ATEM chat template against its authors' own template and rendered vectors
// (app/chat_template_override.h). Every expected string is Jinja2 3.1.6 rendering
// meta-models/Muse-Glimmer-30B@1b461a26 chat_template.jinja (Apache-2.0; NOTICE, full licence at
// config/templates/Muse-Glimmer.LICENSE), never this code's output. The renderer is the fork's own
// Jinja engine, the one the llama-server child runs.
//
// Cases (tests/data/muse-glimmer/vectors.json): simple, system, the authors' Reasoning effort ->
// Reasoning strength system directive normalisation, response_format JSON-schema instruction, tools,
// tool history, assistant reasoning, and an image content part. The two stale row templates fail
// response_format (both) and the system directive (unsloth); the authors' 10,621 B template passes all.
//
// usage: muse_glimmer_template_test --data DIR (--builtin | --template FILE)
//   --builtin renders the template serve compiles in and checks its sha256 against provenance.json;
//   --template FILE renders FILE (tests/muse_glimmer_template_route.sh hands it the template serve
//   really gives the child for each row, so the route is tested, not only this file).
#include "chat_template_override.h"
#include "npu_template.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

int fails = 0;

void expect_text(const std::string& name, const std::string& got, const std::string& want) {
    if (got == want) {
        std::printf("ok   %s: %zu bytes\n", name.c_str(), got.size());
        return;
    }
    size_t at = 0;
    while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
    auto excerpt = [](const std::string& s, size_t from, size_t len) {
        while (from > 0 && from < s.size() && (static_cast<unsigned char>(s[from]) & 0xC0) == 0x80) --from;
        size_t to = std::min(s.size(), from + len);
        while (to < s.size() && (static_cast<unsigned char>(s[to]) & 0xC0) == 0x80) ++to;
        return s.substr(from, to - from);
    };
    const size_t from = at > 50 ? at - 50 : 0;
    std::printf("FAIL %s: differs at byte %zu (got %zu bytes, want %zu)\n  got:  ...%s\n  want: ...%s\n", name.c_str(), at,
                got.size(), want.size(), excerpt(got, from, 140).c_str(), excerpt(want, from, 140).c_str());
    ++fails;
}

}  // namespace

int main(int argc, char** argv) {
    std::string data, file;
    bool builtin = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--data" && i + 1 < argc) data = argv[++i];
        else if (a == "--template" && i + 1 < argc) file = argv[++i];
        else if (a == "--builtin") builtin = true;
        else if (a == "--no-renderer") {
            std::printf("skip: this build has no chat-template renderer (ONEBIT_JINJA=OFF)\n");
            return 77;
        } else {
            std::fprintf(stderr, "usage: muse_glimmer_template_test --data DIR (--builtin | --template FILE)\n");
            return 2;
        }
    }
    if (data.empty() || builtin == !file.empty()) {
        std::fprintf(stderr, "usage: muse_glimmer_template_test --data DIR (--builtin | --template FILE)\n");
        return 2;
    }
    if (!onebit::npu::renderer_built()) {
        std::printf("skip: this build has no chat-template renderer (ONEBIT_JINJA=OFF)\n");
        return 77;
    }
    onebit::npu::ChatTemplate tmpl;
    std::string bos, eos, want_sha;
    try {
        const auto prov = nlohmann::ordered_json::parse(slurp(data + "/provenance.json"));
        want_sha = prov.at("template_sha256").get<std::string>();
        bos = prov.at("bos_token").get<std::string>();
        eos = prov.at("eos_token").get<std::string>();
        if (builtin) {
            const onebit::OfficialTemplate* t = onebit::official_chat_template("muse-glimmer");
            if (!t) {
                std::printf("FAIL serve has no template for general.architecture = muse-glimmer\n");
                return 1;
            }
            tmpl.text = t->text;
            tmpl.sha256 = t->sha256();
            if (tmpl.sha256 == want_sha) {
                std::printf("ok   the compiled-in template's sha256 is provenance.json's (%s)\n", want_sha.c_str());
            } else {
                std::printf("FAIL the compiled-in template's sha256 %s is not provenance.json's %s\n",
                            tmpl.sha256.c_str(), want_sha.c_str());
                ++fails;
            }
            if (onebit::official_chat_template("qwen3") || onebit::official_chat_template("muse-glimmer-assistant")) {
                std::printf("FAIL the override reaches an architecture it was not written for\n");
                ++fails;
            } else if (!onebit::official_chat_template("deepseek4")) {
                std::printf("FAIL the existing deepseek4 registry row was lost\n");
                ++fails;
            } else {
                std::printf("ok   the muse-glimmer row is registered without reaching qwen3 or muse-glimmer-assistant\n");
            }
            bool stale_ok = true;
            for (const auto& [row, info] : prov.at("row_templates").items()) {
                if (!onebit::official_template_replaces_embedded(t, info.at("sha256").get<std::string>())) {
                    std::printf("FAIL the muse-glimmer row does not replace stale row digest %s\n",
                                info.at("sha256").get<std::string>().c_str());
                    stale_ok = false;
                }
            }
            const std::string one_five_sha = prov.at("other_templates").at("Muse-Glimmer-1.5-30B").at("sha256").get<std::string>();
            if (onebit::official_template_replaces_embedded(t, one_five_sha) ||
                onebit::official_template_replaces_embedded(t, want_sha) ||
                onebit::official_template_replaces_embedded(t, std::string())) {
                std::printf("FAIL the muse-glimmer override reaches a non-stale template (1.5 %s, official 30B or empty)\n",
                            one_five_sha.c_str());
                stale_ok = false;
            }
            const auto* ds4 = onebit::official_chat_template("deepseek4");
            if (!ds4 || !onebit::official_template_replaces_embedded(ds4, std::string("anything"))) {
                std::printf("FAIL the existing deepseek4 row is no longer unconditional\n");
                stale_ok = false;
            }
            if (stale_ok) {
                std::printf("ok   the muse-glimmer override is gated to the two stale 30B row digests; 1.5 (%s...), official 30B and empty keep their own; deepseek4 stays unconditional\n",
                            one_five_sha.substr(0, 12).c_str());
            } else {
                ++fails;
            }
        } else {
            tmpl.text = slurp(file);
            tmpl.sha256 = onebit::sha256_hex(reinterpret_cast<const uint8_t*>(tmpl.text.data()), tmpl.text.size());
        }
        const auto doc = nlohmann::ordered_json::parse(slurp(data + "/vectors.json"));
        const auto& vectors = doc.at("vectors");
        for (const auto& v : vectors) {
            const std::string name = v.at("name").get<std::string>();
            const auto& request = v.at("request");
            nlohmann::ordered_json extra = nlohmann::ordered_json::object();
            for (const auto& [k, val] : request.items()) {
                if (k == "messages" || k == "add_generation_prompt") continue;
                extra[k] = val;
            }
            const auto messages = onebit::npu::messages_for_template(request.at("messages"));
            const std::string got = onebit::npu::render_chat_template(
                tmpl, messages, request.value("add_generation_prompt", false), extra, bos, eos);
            expect_text(name, got, v.at("expect").get<std::string>());
            const std::string got_sha =
                onebit::sha256_hex(reinterpret_cast<const uint8_t*>(got.data()), got.size());
            if (got_sha != v.at("expect_sha256").get<std::string>()) {
                std::printf("FAIL %s: rendered sha256 %s is not the official vector's %s\n", name.c_str(),
                            got_sha.c_str(), v.at("expect_sha256").get<std::string>().c_str());
                ++fails;
            }
        }
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    std::printf(fails ? "muse_glimmer_template: %d failed\n" : "muse_glimmer_template: all ok\n", fails);
    return fails ? 1 : 0;
}
