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
// The DeepSeek-V4 prompt encoding against its authors' own test vectors (app/chat_template_override.h). The expected
// strings are deepseek-ai's (tests/data/deepseek4: their vectors 1 and 2 verbatim, and goldens their encoder wrote,
// regen.py), never ours, and the renderer is the fork's own Jinja engine, the one the llama-server child runs.
//
// Cases, all from DeepSeek-V4-Flash-0731@7872f01b encoding/:
//   vector 1 (system + tools, a tool call, its result, thinking): the whole conversation, and the serving prompt
//     (every turn but the last, then the generation prompt). This is where "the user's question" lives.
//   vector 2 (two user turns, thinking): the same two renders. This is the drop of the earlier turn's reasoning.
//   vector 2 with an explicit drop_thinking=false (a request field beats the template's default), in chat mode,
//     and with reasoning_effort "high" and "max" (the 0731 release's two prefixes; "low", the default, adds none).
// Every case is checked twice: the rendered bytes against the golden text, then the token ids of the render (the
// engine's tokenizer on deepseek-ai's own tokenizer.json) against token_ids.json, which DeepSeek's tokenizer wrote
// from the golden (regen.py). Exact integer lists, BOS (id 0) included; a one-token difference fails.
// Not asserted: vectors 3 and 4. They use DeepSeek's internal roles and fields (latest_reminder, developer with
// tools, a user turn's task/mask), which its public API does not take; provenance.json lists them as out of scope.
//
// usage: deepseek4_template_test --data DIR --tokenizer TOKENIZER.json (--builtin | --template FILE)
//   --builtin renders the template serve compiles in and checks its sha256 against provenance.json; --template FILE
//   renders FILE (tests/deepseek4_template_route.sh hands it the template serve really gives the child, so the route
//   is tested, not only this file).
#include "chat_template_override.h"
#include "npu_template.h"
#include "tokenizer.h"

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
        std::printf("ok   %s\n", name.c_str());
        return;
    }
    size_t at = 0;
    while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
    // the excerpt starts and ends on whole UTF-8 characters (DeepSeek's markers are 3-byte fullwidth bars)
    auto excerpt = [](const std::string& s, size_t from, size_t len) {
        while (from > 0 && from < s.size() && (static_cast<unsigned char>(s[from]) & 0xC0) == 0x80) --from;
        size_t to = std::min(s.size(), from + len);
        while (to < s.size() && (static_cast<unsigned char>(s[to]) & 0xC0) == 0x80) ++to;
        return s.substr(from, to - from);
    };
    const size_t from = at > 60 ? at - 60 : 0;
    std::printf("FAIL %s: differs at byte %zu (got %zu bytes, want %zu)\n  got:  ...%s\n  want: ...%s\n", name.c_str(), at,
                got.size(), want.size(), excerpt(got, from, 140).c_str(), excerpt(want, from, 140).c_str());
    ++fails;
}

void expect_ids(const std::string& name, const std::vector<int>& got, const std::vector<int>& want) {
    if (got == want) {
        std::printf("ok   %s: %zu token ids\n", name.c_str(), got.size());
        return;
    }
    size_t at = 0;
    while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
    auto around = [at](const std::vector<int>& v) {
        std::string out;
        for (size_t i = at > 2 ? at - 2 : 0; i < v.size() && i < at + 3; ++i) out += (i == at ? " [" : " ") + std::to_string(v[i]) + (i == at ? "]" : "");
        return out;
    };
    std::printf("FAIL %s: token ids differ at index %zu (got %zu ids, want %zu)\n  got: %s\n  want:%s\n", name.c_str(), at,
                got.size(), want.size(), around(got).c_str(), around(want).c_str());
    ++fails;
}

// The render against the golden text, then its token ids against the ids DeepSeek's tokenizer gave that golden.
struct Check {
    const std::string& data;
    const onebit::npu::Tokenizer& tok;
    const nlohmann::json& ids;
    void operator()(const std::string& name, const std::string& got, const std::string& golden) const {
        expect_text(name, got, slurp(data + "/" + golden));
        if (!ids.contains(golden)) {
            std::printf("FAIL %s: token_ids.json has no ids for %s\n", name.c_str(), golden.c_str());
            ++fails;
            return;
        }
        expect_ids(name, tok.encode(got), ids.at(golden).get<std::vector<int>>());
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::string data, file, tokenizer;
    bool builtin = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--data" && i + 1 < argc) data = argv[++i];
        else if (a == "--template" && i + 1 < argc) file = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc) tokenizer = argv[++i];
        else if (a == "--builtin") builtin = true;
        else if (a == "--no-renderer") {
            std::printf("skip: this build has no chat-template renderer (ONEBIT_JINJA=OFF)\n");
            return 77;
        } else {
            std::fprintf(stderr, "usage: deepseek4_template_test --data DIR --tokenizer TOKENIZER.json (--builtin | --template FILE)\n");
            return 2;
        }
    }
    if (data.empty() || tokenizer.empty() || builtin == !file.empty()) {
        std::fprintf(stderr, "usage: deepseek4_template_test --data DIR --tokenizer TOKENIZER.json (--builtin | --template FILE)\n");
        return 2;
    }
    if (!onebit::npu::renderer_built()) {
        std::printf("skip: this build has no chat-template renderer (ONEBIT_JINJA=OFF)\n");
        return 77;
    }
    onebit::npu::ChatTemplate tmpl;
    if (builtin) {
        const onebit::OfficialTemplate* t = onebit::official_chat_template("deepseek4");
        if (!t) {
            std::printf("FAIL serve has no template for general.architecture = deepseek4\n");
            return 1;
        }
        tmpl.text = t->text;
        tmpl.sha256 = t->sha256();
        // the bytes serve compiles in are the ones provenance.json records
        const auto prov = nlohmann::json::parse(slurp(data + "/provenance.json"));
        const std::string want = prov.value("template_sha256", std::string());
        if (tmpl.sha256 == want) {
            std::printf("ok   the compiled-in template's sha256 is provenance.json's (%s)\n", want.c_str());
        } else {
            std::printf("FAIL the compiled-in template's sha256 %s is not provenance.json's %s\n", tmpl.sha256.c_str(),
                        want.c_str());
            ++fails;
        }
        // the table names this architecture only: a neighbour keeps its GGUF's own template
        if (onebit::official_chat_template("deepseek41") || onebit::official_chat_template("qwen3")) {
            std::printf("FAIL the override reaches an architecture it was not written for\n");
            ++fails;
        } else {
            std::printf("ok   only deepseek4 is overridden\n");
        }
    } else {
        tmpl.text = slurp(file);
    }
    const std::string bos = "<｜begin▁of▁sentence｜>";
    const std::string eos = "<｜end▁of▁sentence｜>";
    try {
        const onebit::npu::Tokenizer tok(tokenizer);
        const auto ids = nlohmann::json::parse(slurp(data + "/token_ids.json"));
        const Check expect{data, tok, ids};
        for (int n : {1, 2}) {
            const auto in = nlohmann::ordered_json::parse(slurp(data + "/test_input_" + std::to_string(n) + ".json"));
            nlohmann::ordered_json msgs = in.is_object() ? in.at("messages") : in;
            // what the child hands a template that takes object arguments (llama.cpp common/chat.cpp
            // func_args_not_string): a tool call's JSON-string arguments, parsed
            for (auto& m : msgs)
                if (m.contains("tool_calls"))
                    for (auto& tc : m["tool_calls"])
                        if (tc.contains("function") && tc["function"].contains("arguments") &&
                            tc["function"]["arguments"].is_string())
                            tc["function"]["arguments"] =
                                nlohmann::ordered_json::parse(tc["function"]["arguments"].get<std::string>());
            nlohmann::ordered_json vars = {{"enable_thinking", true}};
            if (in.is_object() && in.contains("tools")) vars["tools"] = in.at("tools");
            nlohmann::ordered_json head = nlohmann::ordered_json::array();
            for (size_t i = 0; i + 1 < msgs.size(); ++i) head.push_back(msgs[i]);
            const std::string v = "vector " + std::to_string(n);
            expect(v + ": the whole conversation",
                   onebit::npu::render_chat_template(tmpl, msgs, false, vars, bos, eos),
                   "test_output_" + std::to_string(n) + ".txt");
            expect(v + ": the serving prompt (generation prompt after the last user turn)",
                   onebit::npu::render_chat_template(tmpl, head, true, vars, bos, eos),
                   "case_" + std::to_string(n) + ".prompt.txt");
            if (n == 2) {
                nlohmann::ordered_json keep = vars;
                keep["drop_thinking"] = false;
                expect(v + ": a request's drop_thinking=false keeps the earlier reasoning",
                       onebit::npu::render_chat_template(tmpl, msgs, false, keep, bos, eos),
                       "case_2.keep.txt");
                nlohmann::ordered_json chat = vars;
                chat["enable_thinking"] = false;
                expect(v + ": thinking off (chat mode)",
                       onebit::npu::render_chat_template(tmpl, msgs, false, chat, bos, eos),
                       "case_2.chat.txt");
                for (const char* effort : {"high", "max"}) {
                    nlohmann::ordered_json e = vars;
                    e["reasoning_effort"] = effort;
                    expect(v + ": a request's reasoning_effort=" + effort + " (the encoder's prefix for it)",
                           onebit::npu::render_chat_template(tmpl, msgs, false, e, bos, eos),
                           std::string("case_2.") + effort + ".txt");
                }
            }
        }
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    std::printf(fails ? "deepseek4_template: %d failed\n" : "deepseek4_template: all ok\n", fails);
    return fails ? 1 : 0;
}
