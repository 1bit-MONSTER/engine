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

// The Qwen3-lane chat prompt of `forward-serve` (issue #832).  It used to live in forward_serve.cpp with
// `(void)thinking;`, on the theory that the model-generic route serves architectures whose tokenizers do
// not know `<think>` -- but that file parses and masks every answer as `AnswerFamily::qwen3`, so the field
// was accepted and dropped.  The visible cost was not the answer text: `content_mask()` (issue #651 item 3)
// gives a reasoning delta no logprob entry, so a Qwen3 reply that opened inside `<think>` reported
// `logprobs.content: []` on every request, indistinguishable from "the model decided to think".
//
// `app/unified.cpp`'s lane has always honoured it, and this emits the same bytes.
#pragma once

#include "tokenizer.h"

#include <nlohmann/json.hpp>

#include <optional>
#include <string>

namespace onebit::npu {

// What Qwen3's own chat template emits after the assistant prefix when thinking is off: an empty think
// block, so the model answers directly instead of opening one.  Same literal as app/unified.cpp:112-117.
inline constexpr const char* kEmptyThink = "<think>\n\n</think>\n\n";

// `chat_template_kwargs.enable_thinking` when the request names it, else nullopt.  The template route
// forwards a named value unchanged and leaves an omitted one out, so the container's own template default
// applies (Gemma 4 `default(false)`, Qwen3 undefined-as-thinking-on, GLM-5.3 has no switch).  A non-boolean
// throws, and the caller answers 400 rather than guessing.
inline std::optional<bool> optional_thinking_from_body(const nlohmann::json& body) {
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        const auto& kwargs = body["chat_template_kwargs"];
        if (kwargs.contains("enable_thinking"))
            return kwargs.at("enable_thinking").get<bool>();
    }
    return std::nullopt;
}

// The ChatML fallback has no template whose default could apply; keep its legacy default (thinking on).
// A client that never sent the field gets the prompt it always got.  Explicit false still wins.
inline bool thinking_from_body(const nlohmann::json& body) {
    return optional_thinking_from_body(body).value_or(true);
}

inline std::string chatml(const nlohmann::json& messages, bool thinking = true) {
    std::string p;
    for (const auto& m : messages) {
        std::string content;
        const auto& c = m.at("content");
        if (c.is_string()) {
            content = c;
        } else if (c.is_array()) {
            for (const auto& part : c)
                if (part.value("type", "") == "text") content += part.value("text", "");
        }
        p += "<|im_start|>" + m.at("role").get<std::string>() + "\n" + content + "<|im_end|>\n";
    }
    p += "<|im_start|>assistant\n";
    if (!thinking) p += kEmptyThink;
    return p;
}

// The messages a chat route renders to find where a request's system turn ends (--prefix-pin, engine#1785): the
// request's leading system messages, then one user message whose text no question starts with.  The rendering of
// these and the rendering of the real request agree up to the first token of the user's text and differ there, so
// their common prefix is the part every question under this system prompt shares.
//
// The user message is there because a template may refuse to render without one.  Measured: the Qwen3.5 template
// rendered alone on its system message throws, and the early pin was silently not made on that container.
//
// Empty array when the request does not open with a system message: there is nothing to pin early.
template <typename Json>
Json pin_probe_messages(const Json& messages) {
    Json lead = Json::array();
    if (!messages.is_array()) return lead;
    for (const auto& m : messages) {
        if (!m.is_object() || !m.contains("role") || !m["role"].is_string() || m["role"].template get<std::string>() != "system") break;
        lead.push_back(m);
    }
    if (lead.empty()) return lead;
    Json probe = Json::object();
    probe["role"] = "user";
    probe["content"] = "\xC2\xA4\xC2\xA4 pin probe \xC2\xA4\xC2\xA4";
    lead.push_back(probe);
    return lead;
}

// Whether the container's tokenizer can represent the prompt above.  `chatml()` is rendered for
// every container (#832), and a tokenizer without the anchors spells `<|im_start|>` as ordinary
// pieces, so the model is prompted with text its own template never produces (#963: on
// Zyphra/ZR1-1.5B, whose specials are DeepSeek's, 33 tokens rendered against 15 under the model's
// template).  The route answers 400 in that case instead of answering plausibly from the wrong
// prompt.
//
// A necessary condition read off the container itself, not a proof that the template *is* ChatML: a
// container may carry both anchors and still use a different template.  Packing the model's own
// `chat_template` is the real fix and a format decision, not this check.
inline bool chatml_supported(const Tokenizer& tok) {
    return tok.token_id("<|im_start|>") >= 0 && tok.token_id("<|im_end|>") >= 0;
}

}  // namespace onebit::npu
