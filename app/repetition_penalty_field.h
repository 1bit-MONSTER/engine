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

#include <limits>
#include <nlohmann/json.hpp>
#include <optional>

namespace onebit {

inline std::optional<float> parse_repetition_penalty(const nlohmann::json& body, float fallback) {
    const auto it = body.find("repetition_penalty");
    if (it == body.end()) return fallback;
    // JSON booleans can convert to arithmetic types. Require an actual number.
    if (!it->is_number()) return std::nullopt;
    const double value = it->get<double>();
    if (!(value > 0 && value <= std::numeric_limits<float>::max())) return std::nullopt;
    const float penalty = static_cast<float>(value);
    if (penalty == 0) return std::nullopt;  // underflow in the sampler's precision
    return penalty;
}

}  // namespace onebit
