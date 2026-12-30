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

#include "repetition_penalty_field.h"

#include <cstdio>
#include <limits>

int main() {
    using nlohmann::json;
    using onebit::parse_repetition_penalty;
    int failures = 0;
    const auto check = [&](const json& body, std::optional<float> expected) {
        try {
            if (parse_repetition_penalty(body, 1.1f) == expected) return;
        } catch (const json::exception&) {
            // A malformed field must produce a refusal without throwing out of the handler.
        }
        std::fprintf(stderr, "unexpected repetition penalty for %s\n", body.dump().c_str());
        ++failures;
    };
    check(json::object(), 1.1f);
    if (parse_repetition_penalty(json::object(), 1.25f) != 1.25f) ++failures;
    check({{"repetition_penalty", 1.1}}, 1.1f);
    check({{"repetition_penalty", 1.5}}, 1.5f);
    check({{"repetition_penalty", 1}}, 1.f);
    check({{"repetition_penalty", 0.75}}, 0.75f);
    check({{"repetition_penalty", std::numeric_limits<float>::max()}}, std::numeric_limits<float>::max());
    for (const auto& value : json::array({"1.1", nullptr, true, false, json::array(), json::object(),
                                         0, -1, 1e60, 1e-60, std::numeric_limits<double>::quiet_NaN()})) {
        check({{"repetition_penalty", value}}, std::nullopt);
    }
    return failures ? 1 : 0;
}
