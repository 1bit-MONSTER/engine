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
// reasoning_budget_field_test.cpp -- the request-field reader behind the 400 a route without a reasoning-budget
// sampler gives (app/reasoning_budget_field.h): a budget field must never be accepted and silently ignored.
#include "reasoning_budget_field.h"

#include <cstdio>
#include <string>

namespace {
int failures = 0;
void check(const std::string& what, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) failures++;
}
using nlohmann::json;
}  // namespace

int main() {
    using onebit::effective_reasoning_budget;
    using onebit::parse_reasoning_budget;
    using onebit::reasoning_budget_refusal;
    const std::string route = "this NPU route";

    // no field, or -1/null (unrestricted): no refusal
    check("no budget field: no refusal", reasoning_budget_refusal(json::object(), route).empty());
    check("-1 asks for no budget: no refusal",
          reasoning_budget_refusal(json{{"reasoning_budget_tokens", -1}}, route).empty());
    check("null asks for no budget: no refusal",
          reasoning_budget_refusal(json{{"reasoning_budget_tokens", nullptr}}, route).empty());
    check("thinking_budget_tokens -5: no refusal",
          reasoning_budget_refusal(json{{"thinking_budget_tokens", -5}}, route).empty());
    check("unrelated fields only: no refusal",
          reasoning_budget_refusal(json{{"messages", json::array()}, {"max_tokens", 8}}, route).empty());

    // 0 and N > 0 are a real request: refused, naming the field, the value, the route and the way out
    {
        const std::string why = reasoning_budget_refusal(json{{"reasoning_budget_tokens", 0}}, route);
        check("budget 0 is refused", !why.empty());
        check("...naming the field and value", why.find("reasoning_budget_tokens 0") != std::string::npos);
        check("...the route", why.find(route) != std::string::npos);
        check("...and what to do instead",
              why.find("enable_thinking: false") != std::string::npos && why.find("silently ignored") != std::string::npos);
    }
    {
        const std::string why = reasoning_budget_refusal(json{{"reasoning_budget_tokens", 8}}, route);
        check("budget 8 is refused with its value", why.find("reasoning_budget_tokens 8") != std::string::npos);
        const auto r = parse_reasoning_budget(json{{"reasoning_budget_tokens", 8}});
        check("the parse reports requested, tokens=8, key", r.present && r.requested && r.tokens == 8 &&
                                                                r.key == "reasoning_budget_tokens" && !r.invalid);
    }
    {
        const std::string why = reasoning_budget_refusal(json{{"thinking_budget_tokens", 4}}, route);
        check("the alias thinking_budget_tokens is refused by its own name",
              why.find("thinking_budget_tokens 4") != std::string::npos);
    }
    // wrong type: refused as invalid, whatever the route
    {
        const std::string why = reasoning_budget_refusal(json{{"reasoning_budget_tokens", "8"}}, route);
        check("a non-integer budget is refused", !why.empty() && why.find("must be an integer") != std::string::npos);
        check("...and the invalid parse is not reported as requested",
              parse_reasoning_budget(json{{"reasoning_budget_tokens", "8"}}).invalid);
        check("a bool budget is refused too",
              !reasoning_budget_refusal(json{{"reasoning_budget_tokens", true}}, route).empty());
        check("a float budget is refused too",
              !reasoning_budget_refusal(json{{"reasoning_budget_tokens", 4.5}}, route).empty());
    }
    // first spelling wins when both are present
    {
        const auto r = parse_reasoning_budget(json{{"reasoning_budget_tokens", 3}, {"thinking_budget_tokens", 9}});
        check("reasoning_budget_tokens is read first", r.tokens == 3 && r.key == "reasoning_budget_tokens");
    }
    // a non-object body: no refusal here (the route's own JSON check answers that)
    check("a non-object body is not this helper's refusal", reasoning_budget_refusal(json::array(), route).empty());

    // effective_reasoning_budget: the request field applied over the route's --reasoning-budget default.
    // Same rule as llama-server: only present && tokens != -1 overrides; -1/absent/null -> route default;
    // 0 and N > 0 override a CLI default. A mutant dropping `&& r.tokens != -1` must fail here.
    check("effective budget: absent field + no CLI default -> -1",
          effective_reasoning_budget(parse_reasoning_budget(json::object()), -1) == -1);
    check("effective budget: absent field + CLI default 5 -> 5",
          effective_reasoning_budget(parse_reasoning_budget(json::object()), 5) == 5);
    check("effective budget: null field + CLI default 5 -> 5",
          effective_reasoning_budget(parse_reasoning_budget(json{{"reasoning_budget_tokens", nullptr}}), 5) == 5);
    check("effective budget: -1 field + CLI default 8 -> 8",
          effective_reasoning_budget(parse_reasoning_budget(json{{"reasoning_budget_tokens", -1}}), 8) == 8);
    check("effective budget: alias -1 field + CLI default 8 -> 8",
          effective_reasoning_budget(parse_reasoning_budget(json{{"thinking_budget_tokens", -1}}), 8) == 8);
    check("effective budget: -1 field + no CLI default -> -1",
          effective_reasoning_budget(parse_reasoning_budget(json{{"reasoning_budget_tokens", -1}}), -1) == -1);
    check("effective budget: 0 field + CLI default 8 -> 0",
          effective_reasoning_budget(parse_reasoning_budget(json{{"reasoning_budget_tokens", 0}}), 8) == 0);
    check("effective budget: N field + CLI default 8 -> N",
          effective_reasoning_budget(parse_reasoning_budget(json{{"reasoning_budget_tokens", 12}}), 8) == 12);
    check("effective budget: alias N field + CLI default 8 -> N",
          effective_reasoning_budget(parse_reasoning_budget(json{{"thinking_budget_tokens", 3}}), 8) == 3);

    // one shared raw-completion sentence on every route, naming the caller's key (alias included; T45 edge D)
    using onebit::reasoning_budget_raw_completion_refusal;
    check("raw-completion refusal: exact shared sentence",
          reasoning_budget_raw_completion_refusal("reasoning_budget_tokens") ==
              "reasoning_budget_tokens is only supported on /v1/chat/completions on this route (a raw completion "
              "has no chat template or think block to budget)");
    check("raw-completion refusal names the alias when the caller used it",
          reasoning_budget_raw_completion_refusal("thinking_budget_tokens") ==
              "thinking_budget_tokens is only supported on /v1/chat/completions on this route (a raw completion "
              "has no chat template or think block to budget)");

    if (failures == 0) { std::printf("reasoning_budget_field: ok\n"); return 0; }
    std::printf("reasoning_budget_field: %d FAILED\n", failures);
    return 1;
}
