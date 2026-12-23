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
// Source-vector checks for registry/sampling-defaults.json (shared spec
// ~/briefs/SOURCE-FIX-TESTS.md §2/§3C/§4/§5):
//   - the fixture tests/data/source_vectors/sampling-defaults/families.json carries the authors'
//     sampling blocks (generation_config.json + README file:line sources) and one rendered vector
//     from the official Qwen3-8B template;
//   - sampling expectations are asserted through the production resolver (SamplingDefaults::parse /
//     find / apply_sampling_defaults), not a copy of its matching logic;
//   - the prompt vectors (thinking default and explicit non-thinking) are rendered through
//     app/npu_template.h (production renderer) and tokenized through npu::Tokenizer (production
//     tokenizer path), compared byte-for-byte and token-id-for-token-id against the authors'
//     official template/tokenizer results.  qwen3-8b-tokenizer.json is a small pruned extract of
//     the official 11.4 MB tokenizer.json preserving official ids and the vectors' merge closure.
#include "sampling_defaults.h"
#include "npu_template.h"
#include "tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool same_number(const nlohmann::json& got, const nlohmann::json& want) {
    if (!got.is_number() || !want.is_number()) return false;
    if (got.is_number_integer() && want.is_number_integer()) return got.get<long long>() == want.get<long long>();
    return std::abs(got.get<double>() - want.get<double>()) < 1e-9;
}

const char* const kSamplingKeys[] = {"temperature", "top_p", "top_k", "min_p",
                                     "presence_penalty", "frequency_penalty", "repeat_penalty"};

std::string block_mismatch(const nlohmann::json& body, const nlohmann::json& want) {
    std::ostringstream os;
    for (const char* k : kSamplingKeys) {
        if (!want.contains(k)) continue;
        if (!body.contains(k) || !same_number(body[k], want[k])) {
            os << k << ": got "
               << (body.contains(k) ? body[k].dump() : std::string("absent")) << " want " << want[k].dump() << "; ";
        }
    }
    return os.str();
}

void check_sampling(const nlohmann::json& fixture, const onebit::SamplingDefaults& defaults) {
    for (const auto& m : fixture.at("models")) {
        const std::string id = m.at("registry_id").get<std::string>();
        for (const auto& alias_json : m.at("aliases")) {
            const std::string alias = alias_json.get<std::string>();
            const onebit::SamplingFacts facts = onebit::sampling_facts(alias, alias);
            const onebit::SamplingRule* rule = defaults.find(facts);
            if (!rule) {
                check(false, id + " resolves from alias " + alias);
                continue;
            }
            check(rule->id == id, id + " alias " + alias + " resolves to " + rule->id);

            nlohmann::json body = {{"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                                   {"max_tokens", 4}};
            const bool changed = onebit::apply_sampling_defaults(body, *rule);
            const std::string base_bad = block_mismatch(body, m.at("sampling"));
            check(changed && base_bad.empty(), id + " alias " + alias + " default mode sampling block" +
                                                   (base_bad.empty() ? "" : " (" + base_bad + ")"));
            if (!base_bad.empty()) std::printf("     fixture %s\n", m.at("sampling").dump().c_str());

            if (m.contains("non_thinking")) {
                nlohmann::json nt = {{"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                                     {"max_tokens", 4},
                                     {"chat_template_kwargs", {{"enable_thinking", false}}}};
                const bool nt_changed = onebit::apply_sampling_defaults(nt, *rule);
                const std::string nt_bad = block_mismatch(nt, m.at("non_thinking"));
                check(nt_changed && nt_bad.empty(), id + " alias " + alias + " non_thinking block" +
                                                        (nt_bad.empty() ? "" : " (" + nt_bad + ")"));
                // Qwen4 README.md:131: enable_thinking=false is equivalent to reasoning_effort="off".
                nlohmann::json off = {{"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                                      {"max_tokens", 4},
                                      {"chat_template_kwargs", {{"reasoning_effort", "off"}}}};
                onebit::apply_sampling_defaults(off, *rule);
                const std::string off_bad = block_mismatch(off, m.at("non_thinking"));
                check(off_bad.empty(), id + " alias " + alias + " reasoning_effort=off selects non_thinking block" +
                                           (off_bad.empty() ? "" : " (" + off_bad + ")"));
            } else {
                nlohmann::json nt = {{"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
                                     {"max_tokens", 4},
                                     {"chat_template_kwargs", {{"enable_thinking", false}}}};
                onebit::apply_sampling_defaults(nt, *rule);
                const std::string same = block_mismatch(nt, m.at("sampling"));
                check(same.empty(), id + " alias " + alias + " has no separate non_thinking block and stays on its authors block");
            }
        }
    }

    // Explicit fields always win; temperature <= 0 leaves the body untouched for the greedy short-circuit.
    const onebit::SamplingRule* qwen3 = nullptr;
    {
        const onebit::SamplingFacts facts = onebit::sampling_facts("Qwen3-8B", "Qwen3-8B");
        qwen3 = defaults.find(facts);
    }
    if (!qwen3) {
        check(false, "Qwen3-8B rule available for override checks");
        return;
    }
    nlohmann::json explicit_body = {{"temperature", 0.25}, {"top_p", 0.4}, {"top_k", 7},
                                    {"min_p", 0.02}, {"presence_penalty", 0.3}, {"frequency_penalty", 0.1},
                                    {"repeat_penalty", 1.1}};
    const nlohmann::json explicit_before = explicit_body;
    onebit::apply_sampling_defaults(explicit_body, *qwen3);
    check(explicit_body == explicit_before, "explicit sampling fields all win over defaults");
    nlohmann::json greedy_body = {{"messages", nlohmann::json::array()}, {"temperature", 0}};
    const nlohmann::json greedy_before = greedy_body;
    onebit::apply_sampling_defaults(greedy_body, *qwen3);
    check(greedy_body == greedy_before, "temperature 0 body is left untouched for the greedy short-circuit");
}

void check_tokens(const onebit::npu::Tokenizer& tok, const std::vector<int>& got, const std::vector<int>& want,
                  const std::string& label, const std::string& sha12) {
    if (got == want) {
        std::printf("ok  %s: ids=%zu template_sha=%s\n", label.c_str(), got.size(), sha12.c_str());
        return;
    }
    size_t i = 0;
    while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
    std::ostringstream os;
    os << label << ": token ids mismatch; expected count=" << want.size() << " got count=" << got.size()
       << "; first differing index=" << i;
    if (i < want.size() && i < got.size()) {
        os << " expected_id=" << want[i] << " got_id=" << got[i];
    } else if (i < want.size()) {
        os << " expected_id=" << want[i] << " got=<ended>";
    } else if (i < got.size()) {
        os << " expected=<ended> got_id=" << got[i];
    } else {
        os << " (length boundary)";
    }
    auto pieces = [&](const std::vector<int>& ids, size_t at) {
        std::string out;
        const size_t lo = at >= 2 ? at - 2 : 0;
        const size_t hi = std::min(ids.size(), at + 3);
        for (size_t j = lo; j < hi; ++j) {
            if (!out.empty()) out += " | ";
            out += std::to_string(ids[j]) + "=" + tok.decode(ids[j]);
        }
        return out;
    };
    if (i > 0 || i < want.size()) os << "; expected around: [" << pieces(want, i) << "]";
    if (i > 0 || i < got.size()) os << "; got around: [" << pieces(got, i) << "]";
    check(false, os.str());
    if (!got.empty() && got.size() >= want.size()) {
        // show the boundary context too when lengths differ
        if (got.size() != want.size()) {
            const size_t b = std::min(got.size(), want.size());
            std::printf("     boundary at %zu: expected_tail=[%s] got_tail=[%s]\n", b,
                        pieces(want, b > 0 ? b - 1 : 0).c_str(), pieces(got, b > 0 ? b - 1 : 0).c_str());
        }
    }
}

void check_vectors(const nlohmann::json& fixture, const std::string& fixture_path) {
    const std::string tmpl_text = fixture.at("template").get<std::string>();
    onebit::npu::ChatTemplate tmpl;
    tmpl.text = tmpl_text;
    tmpl.source = "tokenizer_config.json";
    tmpl.sha256 = onebit::sha256_hex(reinterpret_cast<const uint8_t*>(tmpl_text.data()), tmpl_text.size());
    tmpl.wants_user_system_prompt = tmpl_text.find("user_system_prompt") != std::string::npos;
    const std::string sha12 = tmpl.sha256.substr(0, 12);
    check(tmpl.sha256 == fixture.at("template_sha256").get<std::string>(),
          "official Qwen3-8B template bytes match the fixture sha256 (" + sha12 + ")");

    const std::string dir = fixture_path.substr(0, fixture_path.find_last_of('/'));
    const std::string tok_path = dir + "/" + fixture.at("provenance").at("tokenizer_fixture").get<std::string>();
    const std::string tok_bytes = read_file(tok_path);
    check(onebit::sha256_hex(reinterpret_cast<const uint8_t*>(tok_bytes.data()), tok_bytes.size()) ==
              fixture.at("provenance").at("tokenizer_fixture_sha256").get<std::string>(),
          "tokenizer fixture bytes match the fixture provenance sha256");
    const onebit::npu::Tokenizer tok(tok_path);

    onebit::SamplingDefaults defaults;
    std::string err;
    if (!defaults.parse(onebit::default_sampling_defaults_json(), err)) {
        check(false, "built-in registry parses for vector sampling: " + err);
        return;
    }
    const onebit::SamplingRule* qwen3 = defaults.find(onebit::sampling_facts("Qwen3-8B", "Qwen3-8B"));

    for (const auto& v : fixture.at("vectors")) {
        const std::string name = v.at("name").get<std::string>();
        const nlohmann::ordered_json request = nlohmann::ordered_json::parse(v.at("request").dump());
        const nlohmann::ordered_json extra = onebit::npu::request_template_vars(request);
        const std::string rendered =
            onebit::npu::render_chat_template(tmpl, onebit::npu::messages_for_template(request.at("messages")),
                                              request.value("add_generation_prompt", true), extra,
                                              fixture.value("bos_token", std::string()),
                                              fixture.value("eos_token", std::string()));
        const std::string expected = v.at("expect").at("prompt").get<std::string>();
        const std::string got_sha = onebit::sha256_hex(reinterpret_cast<const uint8_t*>(rendered.data()), rendered.size());
        bool same_prompt = rendered == expected && got_sha == v.at("expect").at("prompt_sha256").get<std::string>();
        if (!same_prompt) {
            size_t i = 0;
            while (i < rendered.size() && i < expected.size() && rendered[i] == expected[i]) ++i;
            check(false, "vector " + name + " prompt bytes mismatch at byte " + std::to_string(i) + " (got " +
                             std::to_string(rendered.size()) + " B, want " + std::to_string(expected.size()) + " B)");
        } else {
            check(true, "vector " + name + " prompt bytes match official template (" + std::to_string(rendered.size()) + " B)");
        }
        const std::vector<int> got_ids = tok.encode(rendered);
        const std::vector<int> want_ids = v.at("expect").at("tokens").get<std::vector<int>>();
        check_tokens(tok, got_ids, want_ids, "vector " + name + " (" + v.at("mode").get<std::string>() + ") prompt ids", sha12);

        if (qwen3 && v.contains("sampling")) {
            nlohmann::ordered_json body = request;
            onebit::apply_sampling_defaults(body, *qwen3);
            const std::string bad = block_mismatch(body, v.at("sampling"));
            check(bad.empty(), "vector " + name + " " + v.at("mode").get<std::string>() +
                                   " sampling block matches production resolver" + (bad.empty() ? "" : " (" + bad + ")"));
        }
    }
}

void check_order_preserved() {
    onebit::SamplingDefaults defaults;
    std::string err;
    if (!defaults.parse(onebit::default_sampling_defaults_json(), err)) {
        check(false, "registry parses for key-order check: " + err);
        return;
    }
    const onebit::SamplingRule* qwen3 = defaults.find(onebit::sampling_facts("Qwen3-8B", "Qwen3-8B"));
    if (!qwen3) {
        check(false, "Qwen3-8B rule available for key-order check");
        return;
    }
    std::string text = R"({"model":"Qwen3-8B","messages":[{"role":"user","content":"hi"}],"max_tokens":4})";
    const bool changed = onebit::apply_sampling_defaults_to_body(text, *qwen3);
    check(changed, "apply_sampling_defaults_to_body fills omitted fields");
    std::vector<std::string> keys;
    const nlohmann::ordered_json parsed = nlohmann::ordered_json::parse(text);
    for (const auto& [k, _] : parsed.items()) keys.push_back(k);
    const std::vector<std::string> want_prefix = {"model", "messages", "max_tokens", "temperature", "top_p", "top_k", "min_p",
                                                  "presence_penalty", "frequency_penalty", "repeat_penalty"};
    check(keys == want_prefix, "apply_sampling_defaults_to_body preserves caller key order and appends defaults last");
}
}  // namespace

int main(int argc, char** argv) {
#if !defined(ONEBIT_JINJA)
    (void)argc;
    (void)argv;
    std::printf("skip  this build has no chat-template renderer (ONEBIT_JINJA=OFF)\n");
    return 77;
#endif
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--no-renderer") {
            std::printf("skip  this build has no chat-template renderer (ONEBIT_JINJA=OFF)\n");
            return 77;
        }
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s tests/data/source_vectors/sampling-defaults/families.json\n", argv[0]);
        return 2;
    }
    try {
        const nlohmann::json fixture = nlohmann::json::parse(read_file(argv[1]));
        onebit::SamplingDefaults defaults;
        std::string err;
        if (!defaults.parse(onebit::default_sampling_defaults_json(), err)) {
            check(false, "built-in registry parses: " + err);
        } else {
            check(true, "built-in registry parses (" + std::to_string(defaults.models.size()) + " entries)");
            check_sampling(fixture, defaults);
            check_order_preserved();
        }
        check_vectors(fixture, argv[1]);
    } catch (const std::exception& e) {
        check(false, std::string("fixture/run error: ") + e.what());
    }
    std::printf("sampling_source_vectors: %s (%d failure(s))\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
