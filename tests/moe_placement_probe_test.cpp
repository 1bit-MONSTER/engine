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

// moe_placement_probe_test
//
// The placement probe (engine#4000, moe/cache_bench.cpp): a short replay of the trace under
// the caller's plan and under the inverted placement may choose the inverted one only when it
// beats the plan by more than the probe can resolve; a placement the probe budget cut short is
// not a measurement and the static plan stays; an even or too-short set of paired windows is
// reported as unpaired and cannot adopt either; --no-placement-probe leaves the plan alone. The
// decision is pinned on the measured numbers through probe_verdict() so no wall clock can make
// it flake; the CLI arms run decode steps of a crafted GGUF trace, so they need no model.
//
// The probe pairs (engine#4000 review): kProbeWindows short windows per arm, alternating which
// placement runs first, decided on the medians. The floor that guards a comparison is 2σ_diff,
// not 2σ of a run: √2 × 4 % ≈ 5.7 %, so 0.11 for one run per arm and 0.11/√5 ≈ 0.049 for the
// paired median of five. The cases below pin both.
#include "cache_bench.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>
#include "tmp_root.h"   // engine#2029: scratch goes on disk, not in tmpfs

namespace fs = std::filesystem;
using onebit::moe::kProbePairedResolution;
using onebit::moe::kProbeResolution;
using onebit::moe::ProbeRun;
using onebit::moe::ProbeVerdict;
using onebit::moe::ProbeWindows;
using onebit::moe::probe_verdict;
using onebit::moe::run_moe_cache;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

bool has(const std::string& s, const std::string& what) { return s.find(what) != std::string::npos; }

struct Gguf {
    std::string b;
    template <class T> Gguf& put(T v) { b.append(reinterpret_cast<const char*>(&v), sizeof v); return *this; }
    Gguf& str(const std::string& s) { put<uint64_t>(s.size()); b += s; return *this; }
};

// One F32 routed-expert tensor [32, 2, 4] for layer 0, data aligned at 4096, and a file long
// enough for the O_DIRECT window the cache reads for expert 0 (4096..8192).
std::string tiny_gguf() {
    Gguf g;
    g.put<uint32_t>(0x46554747u).put<uint32_t>(3).put<uint64_t>(1).put<uint64_t>(1);
    g.str("general.alignment").put<uint32_t>(4).put<uint32_t>(4096);
    g.str("blk.0.ffn_up_exps.weight").put<uint32_t>(3).put<uint64_t>(32).put<uint64_t>(2).put<uint64_t>(4);
    g.put<uint32_t>(0).put<uint64_t>(0);
    g.b.resize(8192, '\0');
    return g.b;
}

std::vector<std::string> base_args(const std::string& model, const std::string& trace) {
    return {"--model", model, "--trace", trace, "--slots", "4", "--no-pin", "--compute-ms", "0.01"};
}

// run_moe_cache with stdout captured: the probe reports its decision in the lines it prints.
std::string capture(const fs::path& root, const std::vector<std::string>& args) {
    static int seq = 0;
    const fs::path out = root / ("stdout." + std::to_string(::getpid()) + "." + std::to_string(seq++));
    std::fflush(stdout);
    const int saved = ::dup(::fileno(stdout));
    if (saved < 0 || !std::freopen(out.c_str(), "w", stdout)) throw std::runtime_error("cannot capture stdout");
    auto restore = [&] {
        std::fflush(stdout);
        ::dup2(saved, ::fileno(stdout));
        ::close(saved);
    };
    try {
        std::vector<char*> argv;
        argv.reserve(args.size());
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        run_moe_cache((int) argv.size(), argv.data());
    } catch (...) {
        restore();  // the caller's refusal arm still needs the terminal back
        throw;
    }
    restore();
    std::ifstream f(out);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

}  // namespace

int main() {
    // 1. The decision rule itself, on the numbers a probe would measure (no clock involved).
    const int steps = 16;
    auto at = [](int tokens, double tok_s) { return ProbeRun{tokens, tok_s > 0 ? tokens / tok_s : 0.0}; };
    // A paired arm: the rate each window measured, and the steps one window is asked for.
    auto win = [](std::vector<double> rates, int tokens) {
        ProbeWindows w;
        w.rates = std::move(rates);
        w.tokens = tokens;
        w.slots = 4;
        return w;
    };
    check(probe_verdict(at(steps, 100.0), at(steps, 104.0), steps, true) == ProbeVerdict::kKeepStatic,
          "a tie inside the paired resolution (104 vs 100 tok/s) keeps the static plan");
    check(probe_verdict(at(steps, 100.0), at(steps, 100.0 * (1.0 + 0.98 * kProbePairedResolution)), steps, true) == ProbeVerdict::kKeepStatic,
          "just inside the paired resolution (0.98 of it) is not over it, so the static plan stays");
    check(probe_verdict(at(steps, 100.0), at(steps, 100.0 * (1.0 + 1.02 * kProbePairedResolution)), steps, true) == ProbeVerdict::kAdoptAlt,
          "just outside the paired resolution (1.02 of it) is over it, so the inverse placement is adopted");
    check(probe_verdict(at(steps, 100.0), at(steps, 106.0), steps, true) == ProbeVerdict::kAdoptAlt,
          "the inverse placement over the resolution (106 vs 100 tok/s) is adopted");
    check(probe_verdict(at(steps - 1, 500.0), at(steps, 100.0), steps, false) == ProbeVerdict::kNotMeasured,
          "a placement the budget cut short is not a measurement, even when it looks faster");
    check(probe_verdict(at(steps, 0.0), at(steps, 100.0), steps, true) == ProbeVerdict::kKeepStatic,
          "0 tok/s on the given plan is not a win to copy");
    //    The declining arms on both sides of the boundary.
    check(probe_verdict(at(steps, 100.0), at(steps, 100.0), steps, true) == ProbeVerdict::kKeepStatic,
          "equal rates keep the static plan");
    check(probe_verdict(at(steps, 110.0), at(steps, 100.0), steps, true) == ProbeVerdict::kKeepStatic,
          "a static plan faster by more than the resolution keeps the static plan: the faster side decides");
    check(probe_verdict(at(steps, 100.0), at(steps, 110.0), steps, true) == ProbeVerdict::kAdoptAlt,
          "neither role is special: the same margin the other way adopts the inverse placement");
    check(probe_verdict(at(0, 0.0), at(0, 0.0), steps, true) == ProbeVerdict::kNotMeasured,
          "no steps timed on either side is not a measurement at all");
    check(probe_verdict(at(steps, 100.0), at(0, 0.0), steps, true) == ProbeVerdict::kNotMeasured,
          "an absent inverse measurement never decides, however the given plan measured");

    // 2. The pair is the unit: both orders are totalled, and only the totals' rate decides.
    check(probe_verdict(at(2 * steps, 100.0), at(2 * steps, 106.0), steps, true) == ProbeVerdict::kAdoptAlt,
          "a pair totalled over both orders adopts when the total rates are over the resolution");
    check(probe_verdict(at(2 * steps, 100.0), at(2 * steps, 104.0), steps, true) == ProbeVerdict::kKeepStatic,
          "a pair whose total rates are inside the resolution keeps the static plan");
    check(probe_verdict(win({100.0, 130.0, 100.0}, 4), win({104.0, 134.0, 104.0}, 4), 4) == ProbeVerdict::kKeepStatic,
          "a mixed fast and slow window order inside the paired resolution does not adopt");

    // 2b. Paired windows: drift both arms see moves both medians and cancels, leaving only the gap
    //     the placements' own rates carry. The paired floor is 0.11/√5 ≈ 4.9 %, against the 11 % a
    //     single run per arm needs.
    check(probe_verdict(win({100.0, 150.0, 100.0}, 4), win({103.0, 154.0, 103.0}, 4), 4) == ProbeVerdict::kKeepStatic,
          "drift both arms share (+50 % on the middle window) cancels: a 3 % gap keeps the static plan");
    check(probe_verdict(win({100.0, 150.0, 100.0}, 4), win({115.0, 172.0, 115.0}, 4), 4) == ProbeVerdict::kAdoptAlt,
          "the same drift with a real 15 % margin still adopts: the median ignores the shared spike");
    check(win({100.0, 130.0, 140.0, 150.0, 160.0}, 4).median() == 140.0,
          "an odd window count takes the middle sample (5 windows -> the third)");
    check(win({100.0, 101.0, 130.0}, 4).spread() == 1.0,
          "the spread is the median absolute deviation of the windows (1.0 about a median of 101)");
    check(probe_verdict(win({100.0, 200.0}, 4), win({200.0, 400.0}, 4), 4) == ProbeVerdict::kKeepStatic,
          "an even window count has no middle sample, so it does not decide");
    check(probe_verdict(win({100.0, 100.0, 100.0}, 3), win({200.0, 200.0, 200.0}, 4), 4) == ProbeVerdict::kNotMeasured,
          "a window cut short of its steps is not a measurement, however fast it looks");

    // 3. Unpaired: only one of the two orders finished, so the replay that ran second is still
    //    in the number and its warm cache points at adoption. No margin from it is trusted.
    check(probe_verdict(at(steps, 100.0), at(steps, 400.0), steps, false) == ProbeVerdict::kKeepStatic,
          "an unpaired run cannot adopt, however large the margin looks");
    check(kProbeResolution == 0.11, "the single-run floor is 2σ_diff = 2 x √2 x 4 % ≈ 0.11, not one σ of a run");

    const fs::path root = ::onebit::test::tmp_root() / ("moe_placement_probe_test." + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root);
    const fs::path model = root / "tiny.gguf", trace = root / "trace.tsv", sixteen = root / "sixteen.tsv";
    std::ofstream(model, std::ios::binary) << tiny_gguf();
    std::ofstream(trace) << "0\t0\tD\t0\n";  // one decode step on layer 0, expert 0
    {
        std::ofstream f(sixteen);
        for (int i = 0; i < 16; ++i) f << i << "\t0\tD\t0\n";  // a probe window the budget can bite
    }

    // 4. --no-placement-probe: the plan as given runs, with no probe measurement and no change
    //    to a per-layer plan.
    {
        auto args = base_args(model.string(), trace.string());
        args.push_back("--no-placement-probe");
        args.push_back("--per-layer");
        const std::string out = capture(root, args);
        check(has(out, "placement probe: off (--no-placement-probe); the plan as given, per layer"),
              "--no-placement-probe takes the no-probe branch with the plan untouched");
        check(!has(out, "beats") && !has(out, "does not beat") && !has(out, "steps inside the budget"),
              "--no-placement-probe prints no probe measurement");
        check(has(out, ", per layer"), "the run still uses the per-layer placement");
    }

    // 5. A budget too small to time the probe's steps is the "not a measurement" path: the first
    //    token alone spends it, so each window stops at 1 of its 3 steps and the static plan stays.
    {
        auto args = base_args(model.string(), trace.string());
        args.push_back("--tokens");
        args.push_back("1");
        args.push_back("--compute-ms");
        args.push_back("5");
        args.push_back("--probe-budget");
        args.push_back("0.001");
        const std::string out = capture(root, args);
        check(has(out, "not a measurement, keeping the static plan, shared"),
              "a probe the budget cut short keeps the static plan");
    }

    // 6. A budget too small to buy three paired windows: the probe stops inside the windows, the
    //    audit line reports one run per arm as unpaired with the 0.11 floor that form needs, and
    //    nothing is adopted, because the one order it has is the one that ran first and cold.
    {
        auto args = base_args(model.string(), sixteen.string());
        args.push_back("--tokens");
        args.push_back("1");
        args.push_back("--compute-ms");
        args.push_back("20");  // 3-step windows ≈ 60 ms nominal
        args.push_back("--probe-tokens");
        args.push_back("16");  // 16 / 5 windows -> 3 decode steps per window
        // The decode stand-in is a wall-clock spin (moe/cache_bench.cpp:119), so on a loaded runner a 3-step window
        // can take much longer than 60 ms and a fixed 150 ms budget then buys ZERO windows (the "not a measurement"
        // branch) -- the #4489 build run 49346525743 failure. Measure the window first (--probe-budget 0 = no
        // deadline, all 5 windows), then buy 2.5 windows' worth. A single measurement can be off under contention,
        // so re-measure and retry when zero windows fit; the loop stops as soon as one run per arm is reported.
        std::string out;
        for (int attempt = 0; attempt < 4; ++attempt) {
            auto measure = args;
            measure.push_back("--probe-budget");
            measure.push_back("0");
            const std::string full = capture(root, measure);
            double budget_ms = 150;
            double slowest = 0;  // the lowest printed tok/s across both arms
            for (size_t at = full.find(" tok/s"); at != std::string::npos; at = full.find(" tok/s", at + 1)) {
                size_t b = at;
                while (b > 0 && full[b - 1] != ' ' && full[b - 1] != '\t') --b;
                try {
                    const double rate = std::stod(full.substr(b, at - b));
                    if (rate > 0 && (slowest == 0 || rate < slowest)) slowest = rate;
                } catch (...) {}
            }
            if (slowest > 0) budget_ms = 2.5 * 1000.0 * 3 / slowest;
            auto run_args = args;
            run_args.push_back("--probe-budget");
            run_args.push_back(std::to_string(budget_ms));
            out = capture(root, run_args);
            if (has(out, "one run per arm")) break;
        }
        check(has(out, "unpaired, keeping the static plan, shared"),
              "a budget too small for three windows reports one run per arm as unpaired and keeps the static plan");
        check(has(out, "single-run floor"), "the unpaired line names the 0.11 floor a single run per arm would need");
        check(!has(out, "beats") && !has(out, "both orders"),
              "an unpaired run prints neither an adoption nor a paired median");
    }

    // 7. A budget that fits every window: the probe prints the paired medians and their spreads,
    //    then one decision.
    {
        auto args = base_args(model.string(), sixteen.string());
        args.push_back("--tokens");
        args.push_back("1");
        const std::string out = capture(root, args);
        check(has(out, "windows of 3 decode steps, alternating which placement runs first"),
              "a budget that fits the windows runs a paired probe");
        check(has(out, "median of 5, spread"), "the audit line prints a median and a spread per arm");
        check(has(out, "beats") || has(out, "does not beat"), "a paired probe still prints exactly one decision");
    }

    // 8. --probe-tokens < 1 is refused by the existing validation, before any file is opened.
    {
        auto args = base_args("/nonexistent/model.gguf", "/nonexistent/trace.tsv");
        args.push_back("--probe-tokens");
        args.push_back("0");
        bool refused = false;
        std::string why;
        try {
            capture(root, args);
        } catch (const std::exception& e) {
            refused = true;
            why = e.what();
        }
        check(refused && why.find("--probe-tokens needs at least 1 decode step") != std::string::npos,
              "--probe-tokens 0 is refused");
    }

    fs::remove_all(root);
    std::printf("%s\n", failures ? "FAILED" : "all cases ok");
    return failures ? 1 : 0;
}
