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
#include "cache_bench.h"

#include "expert_cache.h"
#include "gguf_index.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace onebit::moe {

namespace {

struct Token {
    bool decode = false;
    std::map<int, std::vector<int>> routes, pred, pred2;  // layer -> experts
};

// tools/moe_trace.cpp traces: step \t layer \t kind \t experts [\t predicted]
std::vector<Token> load_trace(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<Token> out;
    std::string line;
    long cur = -1;
    struct Row { std::vector<int> routes, pred, pred2; };
    std::map<int, std::vector<Row>> rows;  // layer -> per-token
    char kind = 'P';
    auto split = [](const std::string& s) {
        std::vector<int> v;
        if (s == "-") return v;
        std::stringstream ss(s);
        std::string c;
        while (std::getline(ss, c, ',')) v.push_back(std::stoi(c));
        return v;
    };
    auto flush = [&] {
        if (rows.empty()) return;
        const size_t n = rows.begin()->second.size();
        for (size_t j = 0; j < n; ++j) {
            Token t;
            t.decode = kind == 'D';
            for (auto& [l, r] : rows)
                if (j < r.size()) { t.routes[l] = r[j].routes; t.pred[l] = r[j].pred; t.pred2[l] = r[j].pred2; }
            out.push_back(std::move(t));
        }
        rows.clear();
    };
    while (std::getline(f, line)) {
        std::vector<std::string> col;
        std::stringstream ss(line);
        std::string c;
        while (std::getline(ss, c, '\t')) col.push_back(c);
        if (col.size() < 4) continue;
        const long step = std::stol(col[0]);
        if (step != cur) { flush(); cur = step; kind = col[2][0]; }
        rows[std::stoi(col[1])].push_back({split(col[3]), col.size() > 4 ? split(col[4]) : std::vector<int>{},
                                           col.size() > 5 ? split(col[5]) : std::vector<int>{}});
    }
    flush();
    return out;
}

// One replay's plan: where the experts are resident (the slot budget and whether the layers
// share one LRU) and what the prefetch policy is.
struct Plan {
    CacheOptions opt;
    std::string prefetch = "k";
    int lookahead = 1;
};

struct Run {
    double tok_s = 0;       // timed decode rate
    int tokens = 0;         // decode steps timed (fewer than asked if the deadline cut in)
    double seconds = 0;
    int slots = 0;          // slots the placement actually got (per layer rounds each layer up)
    size_t pinned = 0, slot_bytes = 0;
    bool per_layer = false;
    CacheStats st;
};

// Replays the trace's prompt (the `warm` prompt tokens before the first decode token, untimed)
// and then up to `max_tokens` decode steps, timing them. `deadline_ms` > 0 stops the timed loop
// once it is spent, so a caller can bound a probe: the steps that ran are still measured.
Run replay(const GgufIndex& index, const std::vector<Token>& tokens, const Plan& plan, double compute_ms,
           double attn_frac, int warm, int max_tokens, double deadline_ms) {
    ExpertCache cache(index, plan.opt);
    Run r;
    r.slots = cache.slots();
    r.pinned = cache.pinned_bytes();
    r.slot_bytes = cache.slot_bytes();
    r.per_layer = plan.opt.per_layer;

    const int n_moe = (int) index.experts.size();
    const double layer_ms = compute_ms / std::max(1, n_moe);
    const std::string& prefetch = plan.prefetch;
    auto sleep_ms = [](double ms) {  // compute stand-in: spin for sub-millisecond precision
        const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double, std::milli>(ms);
        while (std::chrono::steady_clock::now() < end) {}
    };
    auto issue = [&](const Token& t, int l, const std::map<int, std::vector<int>>& pred) {
        auto it = pred.find(l);
        auto rt = t.routes.find(l);
        if (it == pred.end() || it->second.empty() || rt == t.routes.end() || !index.experts.count(l)) return;
        const size_t k = prefetch == "k" ? rt->second.size() : it->second.size();
        cache.prefetch(l, std::vector<int>(it->second.begin(), it->second.begin() + std::min(k, it->second.size())));
    };
    auto run_token = [&](const Token& t, bool timed) {
        if (timed && prefetch == "oracle")
            for (const auto& [l, experts] : t.routes) if (index.experts.count(l)) cache.prefetch(l, experts);
        for (const auto& [l, experts] : t.routes) {
            if (!index.experts.count(l)) continue;
            if (timed && prefetch != "none" && prefetch != "oracle") {
                if (plan.lookahead == 1) issue(t, l, t.pred);
                else issue(t, l + 1, t.pred2);  // the next layer's experts, while this layer runs
            }
            if (timed) sleep_ms(layer_ms * attn_frac);           // attention while the prefetch reads
            cache.acquire(l, experts);
            if (timed) sleep_ms(layer_ms * (1 - attn_frac));     // the experts
            cache.release(l, experts);
        }
    };

    // warm: the last prompt tokens before the first decode token, untimed
    size_t first_decode = 0;
    while (first_decode < tokens.size() && !tokens[first_decode].decode) ++first_decode;
    for (size_t i = first_decode > size_t(warm) ? first_decode - warm : 0; i < first_decode; ++i)
        run_token(tokens[i], false);
    cache.reset_stats();

    const auto t0 = std::chrono::steady_clock::now();
    auto spent_ms = [&] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    for (size_t i = first_decode; i < tokens.size() && r.tokens < max_tokens; ++i) {
        if (!tokens[i].decode) {  // a later prompt (chat turn): replayed untimed, like a prefill
            run_token(tokens[i], false);
            continue;
        }
        run_token(tokens[i], true);
        ++r.tokens;
        if (deadline_ms > 0 && spent_ms() >= deadline_ms) break;  // the caller's budget, spent
    }
    r.seconds = spent_ms() / 1000.0;
    r.tok_s = r.seconds > 0 ? r.tokens / r.seconds : 0.0;
    r.st = cache.stats();
    return r;
}

void usage() {
    std::printf(
        "usage: 1bit moe-cache --model <gguf> --trace <tsv> [options]\n"
        "  replays a tools/moe_trace.cpp trace through the expert cache with real O_DIRECT reads\n"
        "  from the model file and simulated compute, and prints the decode rate it allows\n"
        "  --slots N           experts held in RAM (default 1024)\n"
        "  --per-layer         slots / layers per layer instead of one shared LRU\n"
        "  --io N              reads in flight (default 8)\n"
        "  --chunk-kb N        read expert parts in N KiB chunks (default 0: whole parts)\n"
        "  --prefetch none|k|2k|oracle  gate-ahead prefetch of the trace's predictions (default k);\n"
        "                      oracle queues every layer's real experts when a token starts: the\n"
        "                      bound for a perfect predictor with every read in flight at once\n"
        "  --lookahead 1|2     prefetch a layer's experts at its own start (1, from the previous\n"
        "                      layer's output) or one layer earlier (2, from two layers back)\n"
        "  --compute-ms X      compute per token when every expert is resident (default 20)\n"
        "  --attn-frac F       share of a layer's compute before its experts are needed (default 0.5)\n"
        "  --warm N            prompt tokens replayed to warm the cache, untimed (default 64)\n"
        "  --tokens N          decode tokens replayed (default all)\n"
        "  --no-pin            do not mlock the slots\n"
        "  --no-placement-probe  run the plan as given. The default probes it first: a few decode\n"
        "                      steps over the trace's own prompt, the plan against the same slot\n"
        "                      budget partitioned per layer, and the winner runs (engine#4000)\n"
        "  --probe-tokens N    decode steps the probe times per placement, split across its windows\n"
        "                      (default 16); a probe too short to resolve anything shows in the audit\n"
        "                      line's spread, it is not refused\n"
        "  --probe-budget MS   wall-clock cap on one placement's timed steps, all its windows\n"
        "                      together (default 400); a placement that cannot finish a window's\n"
        "                      steps inside it stops the pairing, and fewer than three windows\n"
        "                      leaves one run per arm, reported as unpaired: the static plan runs\n"
        "  --probe-windows N   paired windows to attempt (default 5); fewer than three cannot\n"
        "                      pair a median and are reported as one run per arm, unpaired\n"
        "  --window N          replay the prompt in windows of N tokens as prefill: each window\n"
        "                      demands its per-layer expert union once (N = 1 is the per-token path)\n");
}

}  // namespace

namespace {

// 2σ_diff, split over `windows` paired windows: the margin a median of that many windows is held
// to (defined below, with the paired rule that uses it).
double probe_floor(int windows);

}  // namespace

ProbeVerdict probe_verdict(const ProbeRun& given, const ProbeRun& alt, int probe_tokens, bool paired, int windows) {
    if (given.tokens < probe_tokens || alt.tokens < probe_tokens) return ProbeVerdict::kNotMeasured;
    if (!paired) return ProbeVerdict::kKeepStatic;  // one order only: the second replay's warm cache is in it
    const double floor = probe_floor(windows);
    if (given.tok_s() > 0 && alt.tok_s() > given.tok_s() * (1.0 + floor)) return ProbeVerdict::kAdoptAlt;
    return ProbeVerdict::kKeepStatic;
}

// 2σ_diff / √windows: one window is one run per arm, so it carries the whole σ_diff and gets all
// of 0.11; three paired windows get 0.064, the default five get 0.049.
namespace {

double probe_floor(int windows) {
    return kProbePairedResolution * std::sqrt(double(kProbeWindows) / double(std::max(1, windows)));
}

}  // namespace

// The middle window's rate. An odd count of windows puts a measured sample in the middle, so one
// outlier window -- a scheduler burp, a cold read -- moves the median by nothing.
double ProbeWindows::median() const {
    if (rates.empty()) return 0.0;
    std::vector<double> v = rates;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

// The median absolute deviation: how far a typical window sits from the median, in tok/s. A probe
// the budget or another tenant cut short shows up here, and a reader comparing it with the margin
// can see whether the decision rests on anything.
double ProbeWindows::spread() const {
    if (rates.empty()) return 0.0;
    const double m = median();
    std::vector<double> v;
    v.reserve(rates.size());
    for (double r : rates) v.push_back(std::abs(r - m));
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

// The paired rule: medians of an odd number of windows per arm, each window timing both
// placements back to back. Drift shared inside a window moves both rates and cancels in the
// comparison, so the floor shrinks with the window count (probe_floor).
ProbeVerdict probe_verdict(const ProbeWindows& given, const ProbeWindows& alt, int window_tokens) {
    if (given.tokens < window_tokens || alt.tokens < window_tokens) return ProbeVerdict::kNotMeasured;
    const size_t n = std::min(given.rates.size(), alt.rates.size());
    if (n < 3 || n % 2 == 0) return ProbeVerdict::kKeepStatic;  // no middle sample: not a paired median
    const double g = given.median(), a = alt.median();
    if (g > 0 && a > g * (1.0 + probe_floor((int) n))) return ProbeVerdict::kAdoptAlt;
    return ProbeVerdict::kKeepStatic;
}

int run_moe_cache(int argc, char** argv) {
    std::string model, trace, prefetch = "k";
    CacheOptions opt;
    double compute_ms = 20, attn_frac = 0.5;
    int warm = 64, max_tokens = 1 << 30, lookahead = 1, window = 0;
    bool placement_probe = true;
    int probe_tokens = 16;
    int probe_windows = kProbeWindows;
    double probe_budget_ms = 400;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--trace") trace = next();
        else if (a == "--slots") opt.slots = std::stoi(next());
        else if (a == "--per-layer") opt.per_layer = true;
        else if (a == "--io") opt.io_threads = std::stoi(next());
        else if (a == "--chunk-kb") opt.read_chunk = size_t(std::stoi(next())) << 10;
        else if (a == "--prefetch") prefetch = next();
        else if (a == "--lookahead") lookahead = std::stoi(next());
        else if (a == "--compute-ms") compute_ms = std::stod(next());
        else if (a == "--attn-frac") attn_frac = std::stod(next());
        else if (a == "--warm") warm = std::stoi(next());
        else if (a == "--tokens") max_tokens = std::stoi(next());
        else if (a == "--window") window = std::stoi(next());
        else if (a == "--no-pin") opt.pin = false;
        else if (a == "--no-placement-probe") placement_probe = false;
        else if (a == "--probe-tokens") probe_tokens = std::stoi(next());
        else if (a == "--probe-budget") probe_budget_ms = std::stod(next());
        else if (a == "--probe-windows") probe_windows = std::stoi(next());
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else throw std::runtime_error("unknown option " + a);
    }
    if (model.empty() || trace.empty()) { usage(); return 2; }
    if (prefetch != "none" && prefetch != "k" && prefetch != "2k" && prefetch != "oracle")
        throw std::runtime_error("--prefetch none|k|2k|oracle");
    if (probe_tokens < 1) throw std::runtime_error("--probe-tokens needs at least 1 decode step");
    if (probe_windows < 1) throw std::runtime_error("--probe-windows needs at least 1 window");

    const GgufIndex index = GgufIndex::open(model);
    const auto tokens = load_trace(trace);

    if (window > 0) {
        ExpertCache cache(index, opt);
        const int n_moe = (int) index.experts.size();
        double expert_bytes = 0;
        for (const auto& [l, parts] : index.experts) expert_bytes += index.expert_bytes(l);
        std::printf("%s: %d MoE layers, %d experts, %.2f MiB per expert on average; %d slots, %.1f GiB pinned (largest slot %.2f MiB)%s\n",
                    model.c_str(), n_moe, index.n_expert, expert_bytes / n_moe / 1048576.0, cache.slots(),
                    cache.pinned_bytes() / double(1u << 30), cache.slot_bytes() / 1048576.0, opt.per_layer ? ", per layer" : ", shared");

        // Prefill replay. A streamed prefill reads the union of a window's experts per layer once
        // (the layer-major pass), not one token's worth at a time; --window 1 is the per-token
        // demand the decode loop below measures.
        size_t first_decode = 0;
        while (first_decode < tokens.size() && !tokens[first_decode].decode) ++first_decode;
        if (first_decode == 0) throw std::runtime_error("--window needs prompt tokens in the trace");
        const int per_layer_slots = opt.per_layer ? std::max(1, opt.slots / n_moe) : opt.slots;
        // engine#4164: the pass itself lives in moe/cache_bench.h so a test can drive it with a fake cache.
        const WindowPass pass = run_window_pass(
            first_decode, window, cache,
            [&](size_t w0, size_t w1) {
                std::map<int, std::vector<int>> demand;
                for (size_t i = w0; i < w1; ++i)
                    for (const auto& [l, experts] : tokens[i].routes)
                        if (index.experts.count(l))
                            demand[l].insert(demand[l].end(), experts.begin(), experts.end());
                return demand;
            });
        const bool fits = pass.fits;
        if (!fits) {
            std::printf("does not fit: %s\n  (one layer wants %llu experts in a window; the cache holds "
                        "%d%s)\n", pass.why.c_str(), (unsigned long long) pass.union_max, per_layer_slots,
                        opt.per_layer ? " per layer" : " over all layers");
        }
        const CacheStats st = cache.stats();
        const double acc = double(st.hits + st.prefetch_hits + st.misses);
        std::printf("prefill %zu tokens in %llu windows of %d%s: %llu demands over %llu layer-windows, "
                    "union %.1f per layer-window, max %llu\n",
                    first_decode, (unsigned long long) pass.windows, window,
                    fits ? "" : " (stopped at the first that does not fit)",
                    (unsigned long long) acc, (unsigned long long) pass.layer_windows,
                    pass.layer_windows ? double(pass.union_sum) / double(pass.layer_windows) : 0.0,
                    (unsigned long long) pass.union_max);
        std::printf("  hits %.1f%%, demand misses %.1f%%; read %.2f GB (%.1f MiB per token)\n",
                    acc ? 100 * st.hits / acc : 0.0, acc ? 100 * st.misses / acc : 0.0,
                    st.bytes_read / double(1u << 30),
                    first_decode ? st.bytes_read / double(first_decode) / 1048576.0 : 0.0);
        return 0;
    }

    auto header = [&](const Run& r) {
        double expert_bytes = 0;
        for (const auto& [l, parts] : index.experts) expert_bytes += index.expert_bytes(l);
        std::printf("%s: %d MoE layers, %d experts, %.2f MiB per expert on average; %d slots, %.1f GiB pinned (largest slot %.2f MiB)%s\n",
                    model.c_str(), (int) index.experts.size(), index.n_expert, expert_bytes / index.experts.size() / 1048576.0,
                    r.slots, r.pinned / double(1u << 30), r.slot_bytes / 1048576.0, r.per_layer ? ", per layer" : ", shared");
    };
    auto report = [&](const Run& r) {
        const CacheStats& st = r.st;
        const double acc = double(st.hits + st.prefetch_hits + st.misses);
        std::printf("decode %d tokens: %.2f tok/s (compute alone %.2f tok/s); stall %.1f ms/token\n", r.tokens, r.tok_s,
                    1000.0 / compute_ms, st.stall_ms / std::max(1, r.tokens));
        std::printf("  hits %.1f%%, prefetched %.1f%%, demand misses %.1f%%; prefetches %llu (%.1f%% wasted); read %.2f GB (%.1f MB/token)\n",
                    100 * st.hits / acc, 100 * st.prefetch_hits / acc, 100 * st.misses / acc,
                    (unsigned long long) st.prefetches, st.prefetches ? 100.0 * st.prefetch_wasted / st.prefetches : 0.0,
                    st.bytes_read / 1e9, st.bytes_read / 1e6 / std::max(1, r.tokens));
    };

    Plan plan;
    plan.opt = opt;
    plan.prefetch = prefetch;
    plan.lookahead = lookahead;

    if (!placement_probe) {
        std::printf("placement probe: off (--no-placement-probe); the plan as given, %s\n",
                    plan.opt.per_layer ? "per layer" : "shared");
        const Run r = replay(index, tokens, plan, compute_ms, attn_frac, warm, max_tokens, 0);
        header(r);
        report(r);
        return 0;
    }

    // The placement probe (engine#4000): the plan the caller configured against the same slot
    // budget residenced the other way, both timed on the trace's own prompt and a few decode
    // steps. The configured plan is the default and the fallback; the other placement only runs
    // if it wins by more than a probe this short can resolve.
    //
    // Replay order decides as much as placement does. Every replay pulls the trace's expert bytes
    // from the model file, so a replay that runs second finds the drive's cache holding what the
    // first one just read and looks faster by that cold-read cost -- on a real model a bias worth
    // part of a margin, always in the direction of adoption, the risky direction. So the probe
    // pays one untimed warm-up replay, and then PAIRS: kProbeWindows short windows per placement,
    // alternating which placement runs first inside the window, decided on the medians of the
    // per-window rates. Drift the box hands both arms in the same window -- another tenant, the
    // page cache, thermal -- moves both medians together and cancels, where a single run per arm
    // cannot tell it from placement; an odd window count puts a real measurement in the middle. The
    // audit line prints each arm's median, its spread and the steps and slots it was measured at,
    // so a shortened probe reads as a wide spread instead of looking like a coin toss.
    //
    // shortcut: nothing here refuses a --probe-tokens so small that every window's spread is wider
    // than the effect being measured -- the spread is printed for a human, not enforced. Wiring
    // this probe into `serve` needs a hard floor on the timed steps (and a refusal when the spread
    // exceeds the margin) before it may pick a placement for a real server.
    Plan other = plan;
    other.opt.per_layer = !plan.opt.per_layer;
    const char* given_name = plan.opt.per_layer ? "per layer" : "shared";
    const char* alt_name = other.opt.per_layer ? "per layer" : "shared";

    const int windows = probe_windows;
    const int window_tokens = std::max(1, probe_tokens / windows);  // --probe-tokens, split across them
    // What is left of a placement's cap; 0.001 rather than 0, which means "no deadline".
    const auto left = [&](double spent) {
        return probe_budget_ms > 0 ? std::max(probe_budget_ms - 1000.0 * spent, 0.001) : 0.0;
    };

    ProbeWindows given_series, alt_series;
    Run given_1, alt_1;  // the first window: the pair the single-run fallback reports
    double given_spent = 0, alt_spent = 0;
    int done = 0;  // windows that timed every step on both arms
    replay(index, tokens, plan, compute_ms, attn_frac, warm, window_tokens, left(0.0));  // untimed warm-up
    for (int w = 0; w < windows; ++w) {
        const bool plan_first = w % 2 == 0;  // the order alternates, so neither arm is always the second
        const Run a = replay(index, tokens, plan_first ? plan : other, compute_ms, attn_frac, warm, window_tokens,
                             left(plan_first ? given_spent : alt_spent));
        const Run b = replay(index, tokens, plan_first ? other : plan, compute_ms, attn_frac, warm, window_tokens,
                             left(plan_first ? alt_spent : given_spent));
        given_spent += plan_first ? a.seconds : b.seconds;
        alt_spent += plan_first ? b.seconds : a.seconds;
        if (w == 0) { given_1 = plan_first ? a : b; alt_1 = plan_first ? b : a; }
        if (a.tokens < window_tokens || b.tokens < window_tokens) break;  // the budget cut this window
        const Run& g = plan_first ? a : b;
        const Run& o = plan_first ? b : a;
        given_series.rates.push_back(g.tok_s);
        alt_series.rates.push_back(o.tok_s);
        given_series.slots = g.slots;
        alt_series.slots = o.slots;
        given_series.tokens = done ? std::min(given_series.tokens, g.tokens) : g.tokens;
        alt_series.tokens = done ? std::min(alt_series.tokens, o.tokens) : o.tokens;
        ++done;
    }

    if (done > 0) {
        std::printf("placement probe: %d windows of %d decode steps, alternating which placement runs first: "
                    "%s %.2f tok/s (median of %d, spread %.2f, %d slots), "
                    "%s %.2f tok/s (median of %d, spread %.2f, %d slots)\n",
                    done, window_tokens, given_name, given_series.median(), done, given_series.spread(),
                    given_series.slots, alt_name, alt_series.median(), done, alt_series.spread(), alt_series.slots);
    }

    const ProbeVerdict verdict =
        done == 0 ? ProbeVerdict::kNotMeasured
                  : done < 3
                        ? probe_verdict(ProbeRun{given_1.tokens, given_1.seconds}, ProbeRun{alt_1.tokens, alt_1.seconds},
                                        window_tokens, false, 1)
                        : probe_verdict(given_series, alt_series, window_tokens);
    Plan chosen = plan;
    if (verdict == ProbeVerdict::kNotMeasured) {
        std::printf("placement probe: %d and %d of %d decode steps timed in a window: not a measurement, keeping the static plan, %s\n",
                    given_1.tokens, alt_1.tokens, window_tokens, given_name);
    } else if (done < 3) {
        // One run per arm is all the budget bought, and the order it has is the cold-read-biased
        // one, so it does not decide; kProbeResolution is the floor that form would have to clear.
        std::printf("placement probe: %d of %d windows inside the budget: one run per arm, unpaired, keeping the static plan, %s "
                    "(%.1f %% at a %.0f %% single-run floor)\n",
                    done, windows, given_name,
                    given_1.tok_s > 0 ? 100.0 * (alt_1.tok_s / given_1.tok_s - 1.0) : 0.0, 100.0 * kProbeResolution);
    } else if (verdict == ProbeVerdict::kAdoptAlt) {
        chosen = other;
        std::printf("placement probe: %s beats %s by %.1f %% over the %.1f %% a median of %d windows resolves: running %s\n",
                    alt_name, given_name, 100.0 * (alt_series.median() / given_series.median() - 1.0),
                    100.0 * probe_floor(done), done, alt_name);
    } else {
        std::printf("placement probe: %s does not beat %s by more than %.1f %% (median of %d windows, measured %.1f %%): "
                    "keeping the static plan, %s\n",
                    alt_name, given_name, 100.0 * probe_floor(done), done,
                    given_series.median() > 0 ? 100.0 * (alt_series.median() / given_series.median() - 1.0) : 0.0,
                    given_name);
    }

    const Run r = replay(index, tokens, chosen, compute_ms, attn_frac, warm, max_tokens, 0);
    header(r);
    report(r);
    return 0;
}

}  // namespace onebit::moe
