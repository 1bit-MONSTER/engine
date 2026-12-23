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
// The model authors' prompt encoding, for an architecture whose published GGUFs embed a template that does not
// produce it (docs/serve.md "Chat template"). Two architectures have rows today:
//   - deepseek4: deepseek-ai ships a Python encoder and test vectors, no Jinja (deepseek-ai/DeepSeek-V4-Flash-0731@
//     7872f01b encoding/), and the template inside antirez/deepseek-v4-gguf's files (sha256 872492071c22c8d2...,
//     both catalogue rows) fails two of the four vectors: tool requests read "the user question" for "the user's
//     question", and multi-turn requests keep the reasoning of earlier turns, which the encoder drops.
//     config/templates/deepseek4.jinja is our own Jinja written to the encoder.
//   - muse-glimmer: meta-models/Muse-Glimmer-30B@1b461a26 chat_template.jinja (10,621 B, sha256 a76e1758..., Apache-2.0;
//     config/templates/muse-glimmer.jinja verbatim) defines the ATEM protocol, response_format JSON-schema instruction
//     and Reasoning effort -> Reasoning strength system normalisation. Both published catalogue GGUFs embed stale
//     templates: unsloth's (7,167 B, sha256 114f55eb...) lacks response_format and the directive normalisation;
//     ggml-org's older revision (9,992 B, sha256 cfc67e5f...) lacks response_format.
// serve hands the authors' template to the llama-server child (`--chat-template`) for every matching GGUF regardless
// of the embedded digest.
//
// What the user set wins: LLAMA_ARG_CHAT_TEMPLATE or LLAMA_ARG_CHAT_TEMPLATE_FILE in serve's environment reach the
// child unchanged and the override stays off. A request's own fields (chat_template_kwargs thinking /
// enable_thinking, drop_thinking, reasoning_effort, response_format, reasoning_strength) are template variables, so
// they win over its defaults too.
#pragma once

#include "hrx_runtime.h"  // sha256_hex
#include "official_templates_default.h"  // config/templates/*.jinja, compiled in by CMakeLists.txt

#include <cstdint>
#include <cstdlib>
#include <string>

namespace onebit {

struct OfficialTemplate {
    const char* arch = nullptr;    // general.architecture it replaces the embedded template for
    const char* text = nullptr;    // the Jinja source, verbatim
    const char* source = nullptr;  // where it lives in this repository
    const char* follows = nullptr; // the authors' definition it reproduces
    std::string sha256() const {
        const std::string t = text ? text : "";
        return sha256_hex(reinterpret_cast<const uint8_t*>(t.data()), t.size());
    }
};

// The table: one row per architecture. An architecture not here keeps its GGUF's own template.
inline const OfficialTemplate* official_chat_template(const std::string& arch) {
    static const OfficialTemplate kDeepseek4{
        "deepseek4", kOfficialTemplateDeepseek4, "config/templates/deepseek4.jinja",
        "deepseek-ai/DeepSeek-V4-Flash-0731@7872f01b encoding/encoding_dsv4.py"};
    static const OfficialTemplate kMuseGlimmer{
        "muse-glimmer", kOfficialTemplateMuseGlimmer, "config/templates/muse-glimmer.jinja",
        "meta-models/Muse-Glimmer-30B@1b461a261934254dc8f8a1cdce71687c72498b50 chat_template.jinja (Apache-2.0)"};
    if (arch == kDeepseek4.arch) return &kDeepseek4;
    if (arch == kMuseGlimmer.arch) return &kMuseGlimmer;
    return nullptr;
}

// The user named a template for the child: then the override is not serve's to make.
inline bool user_sets_chat_template() {
    for (const char* key : {"LLAMA_ARG_CHAT_TEMPLATE", "LLAMA_ARG_CHAT_TEMPLATE_FILE"}) {
        const char* v = std::getenv(key);
        if (v && *v) return true;
    }
    return false;
}

}  // namespace onebit
