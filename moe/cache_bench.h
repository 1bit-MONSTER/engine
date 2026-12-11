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

#include <algorithm>
#include <cstdint>
#include <exception>
#include <map>
#include <string>
#include <vector>

namespace onebit::moe {

// How much faster one placement has to measure than the other before a probe this short is
// trusted to choose it: on this box a 16-step probe's own spread is 4 % and it got every
// decision under 5 % wrong in at least one trace (engine#4000, 2026-12-10).
constexpr double kProbeResolution = 0.05;

// What the probe's replays decide (engine#4000): the budget cut a placement's steps short, so
// there is no measurement and the static plan stays; the inverted placement beat the static plan
// by more than kProbeResolution; or it did not.
enum class ProbeVerdict { kNotMeasured, kAdoptAlt, kKeepStatic };

// One placement's measurement across the probe's replays: the decode steps timed and their
// summed seconds. A paired probe adds the replays of both orders, so the rate is over the totals
// and one cold pass is never charged to a placement alone.
struct ProbeRun {
    int tokens = 0;
    double seconds = 0;
    double tok_s() const { return seconds > 0 ? tokens / seconds : 0.0; }
    ProbeRun& operator+=(const ProbeRun& o) {
        tokens += o.tokens;
        seconds += o.seconds;
        return *this;
    }
};

// The rule run_moe_cache applies to the probe's replays. `given` is the caller's plan and `alt`
// the inverted placement, each totalled over the runs that measured it; `probe_tokens` is the
// decode steps one full run needs, so a total short of it was cut off by the budget. `paired` is
// false when only one of the two orders finished: that comparison still carries the replay-order
// bias, in the direction of adoption, so no margin from it is trusted. Exposed so a test can pin
// the decisions without a wall clock.
ProbeVerdict probe_verdict(const ProbeRun& given, const ProbeRun& alt, int probe_tokens, bool paired);

// `1bit moe-cache`: replays an expert trace through ExpertCache against the model file.
int run_moe_cache(int argc, char** argv);

// The prefill window pass (engine#4164): a LAYER-MAJOR prefill reads one layer's union of a window's experts
// once, so the pass must acquire and release one layer at a time. Acquiring every layer before releasing any
// made `fits` test the SUM over layers instead: measured on the shipped 48-layer Qwen3-Coder-30B-A3B with
// `--window 64 --slots 1024` (default) it printed "one layer wants 128 experts ... the cache holds 1024" and
// gave up, refusing a window that fits by 8x. `--window 1` is the per-token demand the decode path issues.
//
// A template, so a test can drive it with a fake cache (no model, no device, no reads) and assert what the fit
// decision means: `Demand` is (begin, end) -> map<int, vector<int>>; `Cache` needs acquire/release/reset_stats.
struct WindowPass {
    size_t   prompt_tokens = 0;
    int      window        = 0;
    uint64_t windows       = 0;
    uint64_t layer_windows = 0;
    uint64_t union_sum     = 0;
    uint64_t union_max     = 0;
    bool     fits          = true;
    std::string why;                 // the cache's own refusal, when it refused
};

template <class Demand, class Cache>
WindowPass run_window_pass(size_t prompt_tokens, int window, int per_layer_slots, bool per_layer, Cache & cache,
                           Demand demand_for) {
    WindowPass pass;
    pass.prompt_tokens = prompt_tokens;
    pass.window        = window;
    (void) per_layer_slots;
    (void) per_layer;
    cache.reset_stats();
    for (size_t w0 = 0; w0 < prompt_tokens && pass.fits; w0 += size_t(window)) {
        const size_t w1 = std::min(prompt_tokens, w0 + size_t(window));
        ++pass.windows;
        auto demand = demand_for(w0, w1);
        for (auto & [l, experts] : demand) {   // what a layer-major pass reads, deduplicated
            std::sort(experts.begin(), experts.end());
            experts.erase(std::unique(experts.begin(), experts.end()), experts.end());
            ++pass.layer_windows;
            pass.union_sum += experts.size();
            pass.union_max = std::max(pass.union_max, (uint64_t) experts.size());
        }
        try {
            // one layer at a time -- acquire, read, release -- so `fits` answers "does one layer's union fit".
            for (auto & [l, experts] : demand) {
                cache.acquire(l, experts);
                cache.release(l, experts);
            }
        } catch (const std::exception & e) {
            pass.fits = false;
            pass.why  = e.what();
        }
    }
    return pass;
}

}  // namespace onebit::moe
