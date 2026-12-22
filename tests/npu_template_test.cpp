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

// app/npu_template.h: the container's own chat template, rendered (engine #963 option 2).
//
// The expectations in tests/data/templates/*.json are **not** this renderer's own output: each `expect`
// string was produced by Jinja2 3.1.6 (the implementation Hugging Face's `apply_chat_template` uses)
// rendering the same template with the same variables, so the row that says "we render what the model
// asked for" is a comparison against something that is not us.  Fixtures:
//
//   qwen3_flm.json  FastFlowLM/Qwen3-0.6B-NPU2's template (4449 B, a55ee1b1…'s sibling a136047ba140…),
//                   which is the ChatML family *plus* the `user_system_prompt` branch those packs add
//   zr1.json        Zyphra/ZR1-1.5B's template (2081 B, b6835114…), DeepSeek-style specials
//                   (`<｜User｜>`), i.e. the non-ChatML container #963 measured at 33 tokens against 15
//
// What each row is for: (1) the bytes match a real Jinja2 for the shapes a caller sends, (2) request
// bytes keep their `is_input` mark so the tokenizer will not turn a message into control tokens, (3) a
// template that cannot render is a TemplateError naming its sha256 rather than a fall back to ChatML,
// and (4) a container with no template is refused by this layer rather than rendered with something.
#include "npu_template.h"
#include "unified_prompt.h"

#include "../npu/tokenizer.h"

#include <cstdio>
#include <fstream>
#include <memory>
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

onebit::npu::ChatTemplate template_of(const nlohmann::ordered_json& fixture) {
    onebit::npu::ChatTemplate t;
    t.text = fixture.at("template").get<std::string>();
    t.source = "tokenizer_config.json";
    t.sha256 = onebit::sha256_hex(reinterpret_cast<const uint8_t*>(t.text.data()), t.text.size());
    t.wants_user_system_prompt = t.text.find("user_system_prompt") != std::string::npos;
    return t;
}

// The variables a request contributes, minus the ones the renderer owns (messages and the prompt flag).
nlohmann::ordered_json extra_of(const nlohmann::ordered_json& request) {
    nlohmann::ordered_json extra = nlohmann::ordered_json::object();
    for (const auto& [k, v] : request.items()) {
        if (k == "messages" || k == "add_generation_prompt") continue;
        extra[k] = v;
    }
    return extra;
}

// engine#3193: the FLM Qwen3 template opens with an EMPTY SYSTEM TURN ("<|im_start|>system\n<|im_end|>\n"). The private
// route's hand-rolled ChatML omitted it -- five tokens -- and Qwen3-1.7B then answered "the first five prime numbers" with
// "3, 5, 7, 11, 13" (5/5, greedy). Asserted on BYTES, not on an answer: 0.6B and 4B answered the wrong prompt "correctly",
// which is exactly why the defect survived. engine#3193 / #963 / #3272.
void check_empty_system_turn(const std::string& path) {
    const nlohmann::ordered_json fixture = nlohmann::ordered_json::parse(read_file(path));
    const onebit::npu::ChatTemplate tmpl = template_of(fixture);
    const std::string bos = fixture.at("provenance").value("bos_token", std::string());
    const std::string eos = fixture.at("provenance").value("eos_token", std::string());
    nlohmann::ordered_json messages = nlohmann::ordered_json::array();
    messages.push_back({{"role", "user"}, {"content", "List the first five prime numbers, comma-separated:"}});
    nlohmann::ordered_json extra = nlohmann::ordered_json::object();
    extra["enable_thinking"] = true;
    const std::string rendered = onebit::npu::render_chat_template(tmpl, messages, true, extra, bos, eos);
    check(rendered.find("<|im_start|>system\n<|im_end|>\n") != std::string::npos,
          "engine#3193 the FLM Qwen3 template renders an EMPTY SYSTEM TURN (the five tokens ChatML omitted; #3272)");
}

// The request's `chat_template_kwargs` reach the template as sent: when `enable_thinking` is omitted the
// template's OWN default applies, and when the request sends it that value wins.  Golden expectations are
// Jinja2 3.1.6's renders of the authors' official templates (gemma4.json: Gemma 4 default false; qwen3.json:
// Qwen3 default true with an explicit-false switch; glm53_flash.json: no enable_thinking switch at all).
void check_default_thinking(const std::string& path) {
    const nlohmann::ordered_json fixture = nlohmann::ordered_json::parse(read_file(path));
    const std::string name = path.substr(path.find_last_of('/') + 1);
    const onebit::npu::ChatTemplate tmpl = template_of(fixture);
    check(tmpl.sha256 == fixture.at("template_sha256").get<std::string>(),
          name + ": template sha256 matches the pinned authors' file");
    const std::string bos = fixture.at("provenance").value("bos_token", std::string());
    const std::string eos = fixture.at("provenance").value("eos_token", std::string());
    const onebit::ThinkTemplate no_pack_template{};
    for (const auto& c : fixture.at("cases")) {
        const std::string label = name + " " + c.at("name").get<std::string>();
        try {
            const nlohmann::ordered_json request = c.at("request");
            const std::string got = onebit::unified::build_chat_prompt(
                request, tmpl, bos, eos, /*route_opens_think=*/false, no_pack_template);
            const std::string want = c.at("expect").get<std::string>();
            check(got == want, label + ": the route prompt matches Jinja2's render of the authors' template");
            if (got != want) std::printf("     got:  %s\n     want: %s\n", got.c_str(), want.c_str());
        } catch (const std::exception& e) {
            check(false, label + ": rendered (" + e.what() + ")");
        }
    }
}

void run_fixture(const std::string& path) {
    // ordered: the fixtures carry the request order a caller sends, and `tojson` renders it
    const nlohmann::ordered_json fixture = nlohmann::ordered_json::parse(read_file(path));
    const std::string name = path.substr(path.find_last_of('/') + 1);
    const onebit::npu::ChatTemplate tmpl = template_of(fixture);
    const std::string bos = fixture.at("provenance").value("bos_token", std::string());
    const std::string eos = fixture.at("provenance").value("eos_token", std::string());
    for (const auto& c : fixture.at("cases")) {
        const std::string label = name + " " + c.at("name").get<std::string>();
        const auto& request = c.at("request");
        try {
            const std::string rendered = onebit::npu::render_chat_template(
                tmpl, request.at("messages"), request.value("add_generation_prompt", false), extra_of(request), bos, eos);
            const std::string got = rendered;
            const std::string want = c.at("expect").get<std::string>();
            check(got == want, label + ": the bytes are Jinja2's (" + std::to_string(got.size()) + " B)");
            if (got != want) std::printf("     got:  %s\n     want: %s\n", got.c_str(), want.c_str());
        } catch (const std::exception& e) {
            check(false, label + ": rendered (" + e.what() + ")");
        }
    }
}


// Source-vector fixtures (tests/data/source_vectors/...): prompt bytes AND exact official token ids
// through the production route (app/unified_prompt.h build_chat_prompt -> request_template_vars /
// messages_for_template -> npu::render_chat_template, then npu::Tokenizer::encode). The fixture pins
// the authors' template sha256 and provenance; expected tokens come from the authors' official
// tokenizer with recorded flags (see provenance.tokenizer_call).
void run_source_vectors(const std::string& path, const onebit::npu::Tokenizer* tok) {
    const nlohmann::ordered_json fixture = nlohmann::ordered_json::parse(read_file(path));
    const std::string name = path.substr(path.find_last_of('/') + 1);
    const onebit::npu::ChatTemplate tmpl = template_of(fixture);
    const std::string want_sha = fixture.at("template_sha256").get<std::string>();
    check(tmpl.sha256 == want_sha,
          name + ": template sha256 matches fixture provenance (" + tmpl.sha256.substr(0, 12) + "...)");
    const std::string bos = fixture.at("provenance").value("bos_token", std::string());
    const std::string eos = fixture.at("provenance").value("eos_token", std::string());
    for (const auto& v : fixture.at("vectors")) {
        const std::string label = name + " " + v.at("name").get<std::string>();
        const std::string short_sha = tmpl.sha256.substr(0, 12);
        try {
            const std::string rendered = onebit::unified::build_chat_prompt(
                v.at("request"), tmpl, bos, eos, /*route_opens_think=*/false, onebit::ThinkTemplate{});
            const auto& ex = v.at("expect");
            if (ex.contains("prompt")) {
                const std::string want = ex.at("prompt").get<std::string>();
                if (rendered == want) {
                    check(true, label + ": prompt bytes match the authors' official template");
                } else {
                    size_t d = 0; while (d < rendered.size() && d < want.size() && rendered[d] == want[d]) ++d;
                    check(false, label + ": prompt differs at byte " + std::to_string(d) + " (got " +
                                     std::to_string(rendered.size()) + " B, want " + std::to_string(want.size()) +
                                     " B) got=" + rendered.substr(d > 30 ? d - 30 : 0, 90) + " want=" +
                                     want.substr(d > 30 ? d - 30 : 0, 90));
                }
            }
            if (ex.contains("prompt_sha256")) {
                const std::string got = onebit::sha256_hex(reinterpret_cast<const uint8_t*>(rendered.data()), rendered.size());
                check(got == ex.at("prompt_sha256").get<std::string>(),
                      label + ": prompt sha256 matches official render (" + got.substr(0, 12) + "...)");
            }
            if (ex.contains("tokens")) {
                const std::vector<int> want = ex.at("tokens").get<std::vector<int>>();
                if (!tok) {
                    check(false, label + ": token-id vector needs --tokenizer FILE (official tokenizer.json)");
                } else {
                    const std::vector<int> got = tok->encode(rendered);
                    if (got == want) {
                        std::printf("ok   %s: ids=%zu template_sha=%s...\n", label.c_str(), got.size(), short_sha.c_str());
                    } else {
                        size_t d = 0; while (d < got.size() && d < want.size() && got[d] == want[d]) ++d;
                        std::printf("FAIL %s: ids got %zu want %zu; first diff at %zu want %d got %d\n",
                                    label.c_str(), got.size(), want.size(), d,
                                    d < want.size() ? want[d] : -1, d < got.size() ? got[d] : -1);
                        for (int side = 0; side < 2; ++side) {
                            const std::vector<int>& vv = side ? got : want;
                            std::printf("     %s[%zu..]:", side ? "got" : "want", d);
                            size_t lo = d > 2 ? d - 2 : 0, hi = std::min(vv.size(), d + 3);
                            for (size_t i = lo; i < hi; ++i)
                                std::printf(" %d('%s')", vv[i], tok->decode(vv[i]).c_str());
                            std::printf("\n");
                        }
                        ++failures;
                    }
                }
            }
        } catch (const std::exception& e) {
            check(false, label + ": rendered (" + e.what() + ")");
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--no-renderer") {
            // ONEBIT_JINJA=OFF: the claim this test makes is about a renderer that is not in this build.
            std::printf("skip  this build has no chat-template renderer (ONEBIT_JINJA=OFF)\n");
            return 77;
        }
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <tests/data/templates/FIXTURE.json>... [--tokenizer FILE]\n", argv[0]);
        return 2;
    }
    std::string tokenizer_path;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--tokenizer" && i + 1 < argc) tokenizer_path = argv[i + 1];
    std::unique_ptr<onebit::npu::Tokenizer> tokenizer;
    if (!tokenizer_path.empty()) {
        try {
            tokenizer = std::make_unique<onebit::npu::Tokenizer>(tokenizer_path);
        } catch (const std::exception& e) {
            std::printf("FAIL cannot load tokenizer %s: %s\n", tokenizer_path.c_str(), e.what());
            return 1;
        }
    }
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tokenizer") { ++i; continue; }
        // The default-thinking goldens carry OpenAI-shaped requests (`chat_template_kwargs`), so they go through
        // the route helper rather than `run_fixture`, which expands top-level request keys as template variables.
        if (a.find("gemma4.json") != std::string::npos || a.find("qwen3.json") != std::string::npos ||
            a.find("glm53_flash.json") != std::string::npos) {
            check_default_thinking(a);
            continue;
        }
        if (a.find("source_vectors/") != std::string::npos) {
            run_source_vectors(a, tokenizer.get());
            continue;
        }
        run_fixture(a);
        if (a.find("qwen3_flm") != std::string::npos) check_empty_system_turn(a);
    }

    // engine#2604: the turn-end probe takes the first user-content shape a template renders. A template that refuses a
    // string (translategemma's) still yields its marker, and an ordinary one is read with the plain shape.
    {
        onebit::npu::ChatTemplate strict;
        strict.text = "{% for m in messages %}{% if m.role == 'user' %}{% if m.content is string %}"
                      "{{ raise_exception('User role must provide content as an iterable') }}{% endif %}"
                      "{% if m.content[0].source_lang_code is not defined %}{{ raise_exception('no language codes') }}"
                      "{% endif %}"
                      "<start_of_turn>user\n{{ m.content[0].source_lang_code }}:{{ m.content[0].text }}<end_of_turn>\n"
                      "{% else %}<start_of_turn>model\n{{ m.content }}<end_of_turn>\n{% endif %}{% endfor %}";
        strict.source = "test";
        const onebit::npu::TurnEndProbe p = onebit::npu::turn_end_from_template(strict, "", "");
        check(p.marker == "<end_of_turn>" && p.form == "translation",
              "turn-end probe: a template that refuses string content still yields <end_of_turn> (form " + p.form +
                  ", " + p.why + ")");
        onebit::npu::ChatTemplate plain;
        plain.text = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";
        plain.source = "test";
        const onebit::npu::TurnEndProbe q = onebit::npu::turn_end_from_template(plain, "", "");
        check(q.marker == "<|im_end|>" && q.form == "plain", "turn-end probe: an ordinary template is read with the plain shape");
        onebit::npu::ChatTemplate broken;
        broken.text = "{{ raise_exception('never renders') }}";
        broken.source = "test";
        const onebit::npu::TurnEndProbe b = onebit::npu::turn_end_from_template(broken, "", "");
        check(b.marker.empty() && b.form.empty() && b.why.find("never renders") != std::string::npos,
              "turn-end probe: a template that renders no shape yields no marker and says why");
    }

    // The chat route's own variables (engine#1788): a request's `tools` reach the template, in the
    // caller's key order, and an empty list is "none offered".  The route used to pass only
    // chat_template_kwargs and enable_thinking, so a template's tools block never rendered.
    {
        onebit::npu::ChatTemplate t;
        t.text = "{% if tools %}TOOLS {{ tools | tojson }} {% endif %}{% if enable_thinking %}think {% endif %}"
                 "{{ k }}{{ messages[0].content }}";
        t.source = "test";
        const nlohmann::ordered_json body = nlohmann::ordered_json::parse(
            R"({"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"k":"K ","enable_thinking":true},)"
            R"("tools":[{"type":"function","function":{"name":"get_weather","description":"d","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"string"}}}}}]})");
        try {
            const nlohmann::ordered_json vars = onebit::npu::request_template_vars(body);
            const std::string out = onebit::npu::render_chat_template(t, body.at("messages"), true, vars);
            check(out.find("get_weather") != std::string::npos, "request tools: the template sees the request's tools");
            const size_t z = out.find("zeta"), a = out.find("alpha");
            check(z != std::string::npos && a != std::string::npos && z < a, "request tools: in the caller's key order");
            check(out.find("think K hi") != std::string::npos, "request tools: explicit enable_thinking true arrives");
            nlohmann::ordered_json none = body;
            none["tools"] = nlohmann::ordered_json::array();
            none["chat_template_kwargs"]["enable_thinking"] = false;
            const std::string plain = onebit::npu::render_chat_template(
                t, none.at("messages"), true, onebit::npu::request_template_vars(none));
            check(plain == "K hi", "request tools: an empty list renders no tools block and explicit false wins");
            // Omitting enable_thinking must leave the template variable undefined (no engine-forced true).
            nlohmann::ordered_json omitted = none;
            omitted["chat_template_kwargs"].erase("enable_thinking");
            const nlohmann::ordered_json omitted_vars = onebit::npu::request_template_vars(omitted);
            check(!omitted_vars.contains("enable_thinking"),
                  "request tools: an omitted enable_thinking is left undefined for the template default");
            const std::string undef = onebit::npu::render_chat_template(t, omitted.at("messages"), true, omitted_vars);
            check(undef == "K hi", "request tools: the template's own default applies to the omitted variable");
            nlohmann::ordered_json bad = body;
            bad["chat_template_kwargs"]["enable_thinking"] = 1;
            bool threw = false;
            try { (void)onebit::npu::request_template_vars(bad); } catch (const std::exception&) { threw = true; }
            check(threw, "request tools: a non-boolean enable_thinking still throws");
        } catch (const std::exception& e) {
            check(false, std::string("request tools: rendered (") + e.what() + ")");
        }
    }

    // An earlier call in the conversation (engine#1788): the API's arguments string reaches the template
    // as the object, so a template that walks it renders; the route used to answer 400 on the second turn.
    {
        onebit::npu::ChatTemplate t;
        t.text = "{% for m in messages %}{% if m.tool_calls %}{% for c in m.tool_calls %}{{ c.function.name }}("
                 "{% for k, v in c.function.arguments|items %}{{ k }}={{ v }};{% endfor %}){% endfor %}{% endif %}{% endfor %}";
        t.source = "test";
        const nlohmann::ordered_json msgs = nlohmann::ordered_json::parse(
            R"([{"role":"user","content":"q"},{"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function",)"
            R"("function":{"name":"get_weather","arguments":"{\"zeta\":\"Paris\",\"alpha\":2}"}}]},)"
            R"({"role":"tool","tool_call_id":"call_0","content":"17"}])");
        bool raw_threw = false;
        try {
            (void)onebit::npu::render_chat_template(t, msgs, true);
        } catch (const onebit::npu::TemplateError&) {
            raw_threw = true;
        }
        check(raw_threw, "call arguments: as the API sends them (a string) this template cannot walk them");
        try {
            const std::string out = onebit::npu::render_chat_template(t, onebit::npu::messages_for_template(msgs), true);
            check(out == "get_weather(zeta=Paris;alpha=2;)", "call arguments: the template walks the object, in the string's key order");
        } catch (const std::exception& e) {
            check(false, std::string("call arguments: rendered (") + e.what() + ")");
        }
        nlohmann::ordered_json odd = msgs;
        odd[1]["tool_calls"][0]["function"]["arguments"] = "not json";
        check(onebit::npu::messages_for_template(odd) == odd, "call arguments: a string that is not a JSON object is left as sent");
    }

    // engine#2324: which requests carry a PICTURE. The NPU route parses no pixels, so the route refuses by name instead of
    // rendering the part as text and answering; these arms are the predicate that decides, and both directions matter --
    // over-matching would break the tool-call requests above, under-matching would answer a picture as if it were text.
    {
        using onebit::npu::message_carries_an_image;
        const auto m = [](const char* text) { return nlohmann::ordered_json::parse(text); };
        check(!message_carries_an_image(m(R"([{"role":"user","content":"hello"}])")),
              "an image part: a plain string content is not a picture");
        check(!message_carries_an_image(m(R"([{"role":"user","content":[{"type":"text","text":"hello"}]}])")),
              "an image part: a text-only content ARRAY is not a picture");
        check(message_carries_an_image(
                  m(R"([{"role":"user","content":[{"type":"text","text":"what is this?"},{"type":"image_url","image_url":{"url":"data:image/ppm;base64,AAA"}}]}])")),
              "an image part: the OpenAI image_url part is a picture");
        check(message_carries_an_image(m(R"([{"role":"user","content":[{"type":"image","data":"AAA"}]}])")),
              "an image part: the bare image spelling several local servers accept is a picture too");
        check(message_carries_an_image(
                  m(R"([{"role":"system","content":"x"},{"role":"user","content":[{"type":"image_url","image_url":{"url":"http://h/i.png"}}]}])")),
              "an image part: it is found in a later message, not only the first");
        check(!message_carries_an_image(m(R"({"not":"an array"})")),
              "an image part: a body whose messages are not an array is not a picture");
        check(!message_carries_an_image(m(R"([{"role":"user","content":[{"no_type":1},{"type":2}]}])")),
              "an image part: parts without a string type are not pictures");
        check(!message_carries_an_image(m(R"([{"role":"assistant","tool_calls":[{"function":{"arguments":"{\"type\":\"image_url\"}"}}]}])")),
              "an image part: the string image_url inside tool arguments is not a picture (it is not a content part)");
    }

    // A container that declares no template is this layer's "no", not a ChatML render: the route decides
    // what to do about that (app/forward_serve.cpp: ChatML with anchors, else the #987 400).
    {
        onebit::npu::ChatTemplate empty;
        bool threw = false;
        try {
            nlohmann::ordered_json msgs = nlohmann::ordered_json::array();
            msgs.push_back({{"role", "user"}, {"content", "hi"}});
            (void)onebit::npu::render_chat_template(empty, msgs, true);
        } catch (const onebit::npu::TemplateError& e) {
            threw = std::string(e.what()).find("no chat template") != std::string::npos;
        }
        check(threw, "a container with no template is refused here, not rendered with another one");
    }
    // A template that does not parse is a refusal that names the sha256, never a fall back.
    {
        onebit::npu::ChatTemplate broken;
        broken.text = "{% for m in messages %}{{ m.content }";
        broken.source = "tokenizer_config.json";
        broken.sha256 = onebit::sha256_hex(reinterpret_cast<const uint8_t*>(broken.text.data()), broken.text.size());
        bool named = false;
        try {
            nlohmann::ordered_json msgs = nlohmann::ordered_json::array();
            msgs.push_back({{"role", "user"}, {"content", "hi"}});
            (void)onebit::npu::render_chat_template(broken, msgs, true);
        } catch (const onebit::npu::TemplateError& e) {
            named = std::string(e.what()).find(broken.sha256) != std::string::npos;
        }
        check(named, "a template that does not parse is a TemplateError naming its sha256");
    }

    std::printf("\n%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
