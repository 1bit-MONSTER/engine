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
// llama_reasoning.h - the one binary must not change what a client sees (owner, 12-13 15:00).
//
// Measured A/B on Qwen3-0.6B (engine#3847): the child path's llama-server, with `--jinja`, splits a thinking model's
// output into `message.reasoning_content` (the reasoning) and `message.content` (the answer). The in-process server
// returned the reasoning inline, think tags and all, in `content` -- so for one 32-token request the child answered
// `content: ""` with the reasoning in `reasoning_content`, and the in-process server answered `content: "<think>Okay,
// the user is asking..."`. An OpenAI client reads `content`: it got an answer from one route and an empty string from
// the other. Retiring the child on a throughput row would have shipped the faster route answering with less.
//
// This is that split, as a pure function so it can be tested without a model (tests/llama_reasoning_test.cpp).
//
// The tags are the ones a Qwen3-style template emits. llama.cpp reads them from the template itself; the in-process
// server pins the pair because it does not carry the template's reasoning marker, and an untagged model -- the common
// case -- produces no `<think>` at all and takes the "no reasoning" path unchanged.
#ifndef ONEBIT_LLAMA_REASONING_H
#define ONEBIT_LLAMA_REASONING_H

#include "npu_answer_parser.h"

#include <string>

namespace onebit {

struct ReasonedText {
    std::string reasoning;  // contents of the think block, tags removed (what the child puts in reasoning_content)
    std::string content;    // everything after the closing tag (what the child puts in content)
};

// Split `text` the way llama-server's chat parser does for a thinking model:
//
//   "<think>abc</think>def"  -> { "abc", "def" }
//   "<think>abc"             -> { "abc", "" }     (truncated before the closing tag: all reasoning, no answer yet)
//   "def"                    -> { "",    "def" }  (no think block: the model is not a thinking one, or did not reason)
//   "<think></think>def"     -> { "",    "def" }
//
// Whitespace before the opening tag is dropped rather than returned as content: a template that emits a newline before
// `<think>` would otherwise leave the client with a content field that is "\\n" and nothing else, which reads as an
// answer when it is not one.
inline ReasonedText split_reasoning(const std::string & text) {
    ReasonedText out;
    const char * kOpen  = "<think>";
    const char * kClose = "</think>";
    size_t start = 0;
    // allow leading whitespace before the tag, the way a rendered template does
    while (start < text.size() && (text[start] == ' ' || text[start] == '\n' || text[start] == '\r' || text[start] == '\t')) {
        start++;
    }
    const size_t open = text.compare(start, std::string(kOpen).size(), kOpen) == 0 ? start : std::string::npos;
    if (open == std::string::npos) {
        out.content = text;  // not a thinking response: unchanged, which is the whole of the common case
        return out;
    }
    const size_t body = open + std::string(kOpen).size();
    const size_t close = text.find(kClose, body);
    if (close == std::string::npos) {
        out.reasoning = text.substr(body);
        size_t first = 0;
        while (first < out.reasoning.size() &&
               (out.reasoning[first] == '\n' || out.reasoning[first] == '\r' || out.reasoning[first] == ' ' ||
                out.reasoning[first] == '\t')) first++;
        if (first > 0) out.reasoning.erase(0, first);
        return out;  // truncated inside the reasoning: content stays empty, as the child answers
    }
    out.reasoning = text.substr(body, close - body);
    // the child's parser does not hand the client the newline the template puts after <think>
    {
        size_t first = 0;
        while (first < out.reasoning.size() &&
               (out.reasoning[first] == '\n' || out.reasoning[first] == '\r' || out.reasoning[first] == ' ' ||
                out.reasoning[first] == '\t')) first++;
        if (first > 0) out.reasoning.erase(0, first);
        // ...and the newline before </think> is not part of it either
        while (!out.reasoning.empty() &&
               (out.reasoning.back() == '\n' || out.reasoning.back() == '\r' || out.reasoning.back() == ' ' ||
                out.reasoning.back() == '\t')) out.reasoning.pop_back();
    }
    out.content   = text.substr(close + std::string(kClose).size());
    // a template that leaves a newline after the closing tag does not turn it into an answer
    size_t first = 0;
    while (first < out.content.size() &&
           (out.content[first] == '\n' || out.content[first] == '\r' || out.content[first] == ' ' || out.content[first] == '\t')) {
        first++;
    }
    if (first > 0) out.content.erase(0, first);
    return out;
}

// The same split, with the family chosen by the template the container declares. gemma-4 writes its
// reasoning channel as `<|channel>thought … <channel|>` (and a completed think block as `<think>…
// </think>` only on a Qwen3 template); the marker tokens are USER_DEFINED, so the detokenizer prints
// them and a raw completion carries them in `text` unless they are split out here. The NPU route has
// split them this way since npu_answer_parser.h existed; this is the in-process route using the same
// parser so the two routes cannot disagree (engine#374 / BACKLOG line 374). An empty template keeps
// the <think>-only rule above, bit for bit.
inline ReasonedText split_reasoning_for(const std::string & text, const std::string & chat_template) {
    if (chat_template.empty()) return split_reasoning(text);
    const npu::ParsedAnswer a = npu::parse_answer(text, npu::answer_family_of_template(chat_template), false);
    return ReasonedText{a.reasoning, a.content};
}

}  // namespace onebit

#endif  // ONEBIT_LLAMA_REASONING_H
