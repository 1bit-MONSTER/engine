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
// trusted to choose it, when the probe has ONE RUN PER ARM (engine#4000, 2026-12-10).
//
// The 4 % spread a 16-step probe quotes is per run, but a decision compares TWO runs, and the
// difference of two independent 4 % measurements spreads by √2 × 4 % ≈ 5.7 %: that is σ_diff, the
// noise of the comparison, not of a run. A floor under 2σ_diff sits inside the very noise it is
// meant to guard, so the old 0.05 "resolved" a 5 % effect that was one σ wide and inverted it.
// The honest single-run floor is 2 × 0.057 ≈ 0.11 -- the value here.
constexpr double kProbeResolution = 0.11;

// The probe pairs instead (engine#4000 review): kProbeWindows short windows per arm, alternating
// which placement runs first inside the window, decided on the MEDIANS of the per-window rates.
// Odd, so the middle sample is a real measurement; drift both arms share -- other tenants, the page
// cache, thermal -- moves both medians together and cancels. The median of N paired windows
// carries σ_diff/√N ≈ 5.7 %/√5 ≈ 2.5 %, so its floor is 2σ_diff/√N ≈ 0.049: the paired form is the
// default and kProbeResolution is only the fallback a single run per arm is held to.
constexpr int    kProbeWindows          = 5;
constexpr double kProbePairedResolution = kProbeResolution / 2.23606797749979;  // 2σ_diff/√5 ≈ 0.049

// What the probe's replays decide (engine#4000): the budget cut a placement's steps short, so
// there is no measurement and the static plan stays; the inverted placement beat the static plan
// by more than the floor for the form that measured it; or it did not.
enum class ProbeVerdict { kNotMeasured, kAdoptAlt, kKeepStatic };

// One placement's measurement over one window or one run: the decode steps timed and their summed
// seconds. A placement's per-window rates are kept separately (ProbeWindows); this carries what a
// single run measured, including the one the budget cut short.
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

// One placement's windows in a paired probe: the rate each window measured (tok/s, in the order
// the windows ran) and the slots the placement got. The decision reads the median of `rates`, so
// thermal drift, another tenant's page-cache churn or a scheduler burp that both arms saw moves
// both medians and cancels -- a single run per arm cannot tell that drift from placement.
// `spread()` is the median absolute deviation of the same rates: it is what a shortened or
// contended probe looks like in the audit line, next to the rate it qualifies.
struct ProbeWindows {
    std::vector<double> rates;
    int slots  = 0;
    int tokens = 0;   // decode steps the shortest window timed; short of the ask, the budget cut it
    double median() const;
    double spread() const;
};

// The rule run_moe_cache applies to the probe's replays. `given` is the caller's plan and `alt`
// the inverted placement, each totalled over the runs that measured it; `probe_tokens` is the
// decode steps one full run needs, so a total short of it was cut off by the budget. `paired` is
// false when only one of the two orders finished: that comparison still carries the replay-order
// bias, in the direction of adoption, so no margin from it is trusted. `windows` is how many
// windows the rates are medians of -- 1 for one run per arm, the single-run fallback held to
// kProbeResolution; the default is the paired form. Exposed so a test can pin the decisions
// without a wall clock.
ProbeVerdict probe_verdict(const ProbeRun& given, const ProbeRun& alt, int probe_tokens, bool paired,
                           int windows = kProbeWindows);

// The paired rule, and the one run_moe_cache uses by default: `given` and `alt` are the two
// placements' per-window rates from an odd number of alternating windows and `window_tokens` the
// decode steps one window was asked for. Fewer than three windows, or an even count with no middle
// sample, is not a paired median; the caller reports that as unpaired rather than deciding on one
// order. Exposed for the same reason: no wall clock in the assertions.
ProbeVerdict probe_verdict(const ProbeWindows& given, const ProbeWindows& alt, int window_tokens);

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
WindowPass run_window_pass(size_t prompt_tokens, int window, Cache & cache, Demand demand_for) {
    WindowPass pass;
    pass.prompt_tokens = prompt_tokens;
    pass.window        = window;
    // The loop below advances by `window`, so a zero (or negative) window must return here rather than spin:
    // the guard cannot live in the caller, because the second caller is a test and the third will be someone else.
    // It refuses rather than reporting a pass, so the sentence reaches the caller the way the cache's own does.
    if (window < 1) {
        pass.fits = false;
        pass.why  = "window must be at least 1";
        return pass;
    }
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
