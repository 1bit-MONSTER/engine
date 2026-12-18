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
// llama_reasoning_test.cpp -- the split a thinking model's output gets, against what the child path's llama-server
// answers for the same model (measured 12-13, engine#3847). Every case here is one the A/B showed or one that would
// have made the two routes disagree.
#include "llama_reasoning.h"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string & what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        failures++;
    }
}

void expect(const std::string & text, const std::string & reasoning, const std::string & content,
            const std::string & label) {
    const onebit::ReasonedText got = onebit::split_reasoning(text);
    check(got.reasoning == reasoning && got.content == content,
          label + ": reasoning " + (got.reasoning == reasoning ? "ok" : "'" + got.reasoning + "'") + ", content " +
              (got.content == content ? "ok" : "'" + got.content + "'"));
}

}  // namespace

int main() {
    // The measured case: 32 tokens of Qwen3-0.6B, truncated inside the reasoning. The child answered content "" and
    // reasoning_content "Okay, the user is asking ...", and the in-process server answered all of it in content.
    expect("<think>\nOkay, the user is asking for four operations", "Okay, the user is asking for four operations", "",
           "truncated inside the reasoning");

    // A completed think block: the reasoning is the block, the answer is what follows, and neither keeps a tag.
    expect("<think>2 + 2 is 4</think>The answer is 4.", "2 + 2 is 4", "The answer is 4.", "completed block");

    // The template's newlines are not part of either field, or a client sees content that is "\n" and reads it as an
    // answer when there is none.
    expect("<think>\nreason\n</think>\n\nfinal", "reason", "final", "template newlines stripped");

    // An empty block is not reasoning, and the answer still arrives.
    expect("<think></think>hi", "", "hi", "empty block");

    // Not a thinking model: unchanged, which is the common case and must not be altered by any of this.
    expect("plain answer", "", "plain answer", "no think block");

    // Leading whitespace before the tag (a rendered template) still decides the split.
    expect("  \n<think>r</think>c", "r", "c", "leading whitespace before the tag");

    // A `<think>` that is not at the start is text, not reasoning: only a template's own opening tag starts a block.
    expect("note: <think> is a tag", "", "note: <think> is a tag", "tag not at the start");

    // Empty input.
    expect("", "", "", "empty");

    // ---- the template-declared family (BACKLOG line 374) --------------------------------------------
    // gemma-4 writes its reasoning channel as <|channel>thought ... <channel|>; those tokens are USER_DEFINED, so
    // the detokenizer prints them and a raw completion carried them in `text` (unsloth/gemma-4-12b-it-GGUF,
    // gemma-4-12b-it-Q4_K_M.gguf: " a<|channel>thought\n<channel|>The capital of Germany is **Berlin**.").
    const std::string gemma_tmpl = "<|tool_call>call:foo{}<|tool_call|><|channel>thought";
    const std::string qwen_tmpl = "<think>\n</think>";
    auto expect_for = [&](const std::string & text, const std::string & tmpl, const std::string & reasoning,
                          const std::string & content, const std::string & label) {
        const onebit::ReasonedText got = onebit::split_reasoning_for(text, tmpl);
        check(got.reasoning == reasoning && got.content == content,
              label + ": reasoning " + (got.reasoning == reasoning ? "ok" : "'" + got.reasoning + "'") +
                  ", content " + (got.content == content ? "ok" : "'" + got.content + "'"));
    };
    expect_for(" a<|channel>thought\n<channel|>The capital of Germany is **Berlin**.", gemma_tmpl,
               "", " aThe capital of Germany is **Berlin**.",
               "gemma-4 measured completion: markers gone, model's leading text kept");
    expect_for("<|channel>thought\nThe user asks the capital\n<channel|>\nBerlin.", gemma_tmpl,
               "The user asks the capital\n", "Berlin.", "gemma-4 reasoning channel split");
    expect_for("<|channel>thought\nstill thinking", gemma_tmpl, "still thinking", "",
               "gemma-4 truncated inside the channel: content stays empty");
    expect_for("<think>r</think>c", gemma_tmpl, "", "<think>r</think>c",
               "a <think> block is text for a gemma-4 template, not reasoning");
    expect_for("<think>r</think>c", qwen_tmpl, "r", "c", "qwen3 template: same split as split_reasoning");
    expect_for("plain", "", "", "plain", "no template: falls back to the <think>-only rule");

    // The stream and the one-shot body are the same parser: every gemma-4 and qwen3 case above, fed one byte at a
    // time into AnswerStream, must produce the same reasoning and content. A stream that disagrees with the body is
    // the failure this whole header exists to prevent.
    struct StreamCase { const char * text; const char * tmpl; };
    const StreamCase stream_cases[] = {
        {" a<|channel>thought\n<channel|>The capital of Germany is **Berlin**.", gemma_tmpl.c_str()},
        {"<|channel>thought\nThe user asks\n<channel|>\nBerlin.", gemma_tmpl.c_str()},
        {"<think>\nreason\n</think>\n\nfinal", qwen_tmpl.c_str()},
        {"plain answer", qwen_tmpl.c_str()},
        {"<think>abc", qwen_tmpl.c_str()},
    };
    for (const StreamCase & sc : stream_cases) {
        const onebit::ReasonedText whole = onebit::split_reasoning_for(sc.text, sc.tmpl);
        onebit::npu::AnswerStream stream(onebit::npu::answer_family_of_template(sc.tmpl), false);
        std::string reasoning, content;
        for (size_t i = 0; i < std::string(sc.text).size(); i++) {
            std::vector<std::pair<bool, std::string>> out;
            stream.feed(std::string(sc.text).substr(i, 1), out);
            for (const auto & [is_reasoning, part] : out) (is_reasoning ? reasoning : content) += part;
        }
        std::vector<std::pair<bool, std::string>> out;
        stream.finish(out);
        for (const auto & [is_reasoning, part] : out) (is_reasoning ? reasoning : content) += part;
        check(reasoning == whole.reasoning && content == whole.content,
              std::string("stream == one-shot for '") + sc.text + "': reasoning '" + reasoning + "' content '" +
                  content + "'");
    }

    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
