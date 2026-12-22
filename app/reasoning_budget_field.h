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
#pragma once

// reasoning_budget_field.h -- the request field that limits a thinking model's think block, and the refusal for
// the routes that do not implement it.
//
// The vendored llama-server reads `reasoning_budget_tokens` (alias `thinking_budget_tokens`; -1/unset =
// unrestricted, 0 = close the block at once, N > 0 = close it after N tokens; server-common.cpp:1685-1700) and
// enforces it in its sampler (common/reasoning-budget.cpp). On the routes that do NOT run that sampler (the
// legacy in-process llama loop, the NPU routes, Loom, --pm) the field used to be accepted and silently ignored:
// a client asking to stop the thinking block got a reply that looked normal and thought to the end anyway.
// "Silently accepting a field and discarding it is the one option that is indefensible" (app/forward_serve.cpp,
// id_slot) - so those routes answer 400 naming the field and what to do instead.
//
// Pure on the JSON body so the decision is host-tested (tests/reasoning_budget_field_test.cpp).
#include <nlohmann/json.hpp>

#include <algorithm>
#include <string>

namespace onebit {

struct ReasoningBudgetRequest {
    bool present = false;      // one of the two field names is in the body (and not null)
    bool invalid = false;      // present but not an integer -> the caller answers 400 with `error`
    bool requested = false;    // an integer >= 0: the caller asked for a token budget (0 = close at once)
    long long tokens = -1;     // the value asked for (-1 = unrestricted)
    std::string key;           // which spelling the caller used
    std::string error;         // the 400 message when `invalid`
};

// Reads `reasoning_budget_tokens` / its alias `thinking_budget_tokens`. -1 (or absent, or null) asks for no
// budget, so it is allowed everywhere; 0 and N > 0 are a real request.
inline ReasoningBudgetRequest parse_reasoning_budget(const nlohmann::json& body) {
    ReasoningBudgetRequest r;
    if (!body.is_object()) return r;
    for (const char* k : {"reasoning_budget_tokens", "thinking_budget_tokens"}) {
        if (!body.contains(k)) continue;
        const auto& v = body[k];
        if (v.is_null()) continue;
        r.present = true;
        r.key = k;
        if (!v.is_number_integer()) {
            r.invalid = true;
            r.error = std::string(k) + " must be an integer (-1 = unrestricted, 0 = close the thinking block at "
                                       "once, N > 0 = close it after N tokens)";
            return r;
        }
        r.tokens = v.get<long long>();
        if (r.tokens >= 0) r.requested = true;
        return r;
    }
    return r;
}

// The budget a request asks for once the route's CLI default (`--reasoning-budget N`, -1 = none) is applied.
// Same rule as the vendored llama-server (tools/server/server-common.cpp): an integer field other than -1 wins,
// -1 (or an absent/null field) means "use the route's default", so -1 is unrestricted when no default is set and
// cannot cancel a CLI default. 0 and N > 0 always override the default.
inline long long effective_reasoning_budget(const ReasoningBudgetRequest& r, long long route_default = -1) {
    if (!r.invalid && r.present && r.tokens != -1) return r.tokens;
    return route_default;
}

// The 400 message for a budget on a raw completion (/v1/completions, /completion) on a route that honours the
// budget only on /v1/chat/completions. One shared sentence so the llama.cpp, in-process, NPU unified and
// forward-serve routes cannot drift apart; `key` is the field spelling the caller used (alias included).
inline std::string reasoning_budget_raw_completion_refusal(const std::string& key) {
    return key + " is only supported on /v1/chat/completions on this route (a raw completion has no chat template "
                 "or think block to budget)";
}

// The 400 message for a route that has no reasoning-budget sampler, or "" when the request does not ask for a
// budget at all. `route` names the route in the sentence (e.g. "the NPU route").
inline std::string reasoning_budget_refusal(const nlohmann::json& body, const std::string& route) {
    const ReasoningBudgetRequest r = parse_reasoning_budget(body);
    if (r.invalid) return r.error;
    if (!r.requested) return std::string();
    return r.key + " " + std::to_string(r.tokens) + " is not supported on " + route +
           ": this route has no reasoning-budget sampler, so the field would be silently ignored. Drop the field, "
           "or send chat_template_kwargs.enable_thinking: false to switch thinking off (the llama.cpp/HRX route "
           "implements the budget)";
}

}  // namespace onebit
