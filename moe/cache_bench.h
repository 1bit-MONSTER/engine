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

namespace onebit::moe {

// How much faster one placement has to measure than the other before a probe this short is
// trusted to choose it: on this box a 16-step probe's own spread is 4 % and it got every
// decision under 5 % wrong in at least one trace (engine#4000, 2026-12-10).
constexpr double kProbeResolution = 0.05;

// What the probe's two replays decide (engine#4000): the budget cut a placement's steps short,
// so there is no measurement and the static plan stays; the inverted placement beat the static
// plan by more than kProbeResolution; or it did not.
enum class ProbeVerdict { kNotMeasured, kAdoptAlt, kKeepStatic };

// The rule run_moe_cache applies to the probe's two runs. `given` is the caller's plan, `alt`
// the inverted placement. Exposed so a test can pin the three decisions without a wall clock.
ProbeVerdict probe_verdict(int given_tokens, double given_tok_s, int alt_tokens, double alt_tok_s, int probe_tokens);

// `1bit moe-cache`: replays an expert trace through ExpertCache against the model file.
int run_moe_cache(int argc, char** argv);

}  // namespace onebit::moe
