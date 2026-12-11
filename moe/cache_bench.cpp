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
        "  --probe-tokens N    decode steps the probe times per placement (default 16)\n"
        "  --probe-budget MS   wall-clock cap on one placement's timed steps, both orders\n"
        "                      together (default 400); a placement that cannot finish its steps\n"
        "                      inside it is not a measurement, and a budget too small for the\n"
        "                      second order leaves the probe unpaired, so the static plan runs\n"
        "  --window N          replay the prompt in windows of N tokens as prefill: each window\n"
        "                      demands its per-layer expert union once (N = 1 is the per-token path)\n");
}

}  // namespace

ProbeVerdict probe_verdict(const ProbeRun& given, const ProbeRun& alt, int probe_tokens, bool paired) {
    if (given.tokens < probe_tokens || alt.tokens < probe_tokens) return ProbeVerdict::kNotMeasured;
    if (!paired) return ProbeVerdict::kKeepStatic;  // one order only: the second replay's warm cache is in it
    if (given.tok_s() > 0 && alt.tok_s() > given.tok_s() * (1.0 + kProbeResolution)) return ProbeVerdict::kAdoptAlt;
    return ProbeVerdict::kKeepStatic;
}

int run_moe_cache(int argc, char** argv) {
    std::string model, trace, prefetch = "k";
    CacheOptions opt;
    double compute_ms = 20, attn_frac = 0.5;
    int warm = 64, max_tokens = 1 << 30, lookahead = 1, window = 0;
    bool placement_probe = true;
    int probe_tokens = 16;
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
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else throw std::runtime_error("unknown option " + a);
    }
    if (model.empty() || trace.empty()) { usage(); return 2; }
    if (prefetch != "none" && prefetch != "k" && prefetch != "2k" && prefetch != "oracle")
        throw std::runtime_error("--prefetch none|k|2k|oracle");
    if (probe_tokens < 1) throw std::runtime_error("--probe-tokens needs at least 1 decode step");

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
        cache.reset_stats();
        uint64_t windows = 0, layer_windows = 0, union_sum = 0, union_max = 0;
        bool fits = true;
        for (size_t w0 = 0; w0 < first_decode && fits; w0 += size_t(window)) {
            const size_t w1 = std::min(first_decode, w0 + size_t(window));
            ++windows;
            std::map<int, std::vector<int>> demand;
            for (size_t i = w0; i < w1; ++i)
                for (const auto& [l, experts] : tokens[i].routes)
                    if (index.experts.count(l)) demand[l].insert(demand[l].end(), experts.begin(), experts.end());
            for (auto& [l, experts] : demand) {  // what a layer-major pass reads, deduplicated
                std::sort(experts.begin(), experts.end());
                experts.erase(std::unique(experts.begin(), experts.end()), experts.end());
                ++layer_windows;
                union_sum += experts.size();
                union_max = std::max(union_max, (uint64_t) experts.size());
            }
            try {
                for (auto& [l, experts] : demand) cache.acquire(l, experts);
                for (auto& [l, experts] : demand) cache.release(l, experts);
            } catch (const std::exception& e) {
                std::printf("does not fit: %s\n  (one layer wants %llu experts in a window; the cache holds "
                            "%d%s)\n", e.what(), (unsigned long long) union_max, per_layer_slots,
                            opt.per_layer ? " per layer" : " over all layers");
                fits = false;
            }
        }
        const CacheStats st = cache.stats();
        const double acc = double(st.hits + st.prefetch_hits + st.misses);
        std::printf("prefill %zu tokens in %llu windows of %d%s: %llu demands over %llu layer-windows, "
                    "union %.1f per layer-window, max %llu\n",
                    first_decode, (unsigned long long) windows, window, fits ? "" : " (stopped at the first that does not fit)",
                    (unsigned long long) acc, (unsigned long long) layer_windows,
                    layer_windows ? double(union_sum) / double(layer_windows) : 0.0, (unsigned long long) union_max);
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
    // part of the 5 % margin, always in the direction of adoption, the risky direction. So the
    // probe pays one untimed warm-up replay of the same window before any measurement, and then
    // measures each placement in both orders (plan then inverse, inverse then plan), totalling
    // the steps and seconds: every measured run starts from the same one-replay-old cache, and
    // the two orders average whatever drift is left. The pair is the unit, so a --probe-budget
    // too small for the second order cannot leave one placement measured twice and the other
    // once: the probe reports the run as unpaired and keeps the static plan, because the one
    // order it has is exactly the biased one.
    Plan other = plan;
    other.opt.per_layer = !plan.opt.per_layer;
    const char* given_name = plan.opt.per_layer ? "per layer" : "shared";
    const char* alt_name = other.opt.per_layer ? "per layer" : "shared";

    replay(index, tokens, plan, compute_ms, attn_frac, warm, probe_tokens, probe_budget_ms);  // untimed warm-up
    const Run given_1 = replay(index, tokens, plan, compute_ms, attn_frac, warm, probe_tokens, probe_budget_ms);
    const Run alt_1 = replay(index, tokens, other, compute_ms, attn_frac, warm, probe_tokens, probe_budget_ms);
    std::printf("placement probe: %s %.2f tok/s (%d slots), %s %.2f tok/s (%d slots); %d and %d of %d decode "
                "steps timed, %.2f s and %.2f s (budget %.0f ms each)\n",
                given_name, given_1.tok_s, given_1.slots, alt_name, alt_1.tok_s, alt_1.slots, given_1.tokens,
                alt_1.tokens, probe_tokens, given_1.seconds, alt_1.seconds, probe_budget_ms);

    ProbeRun given{given_1.tokens, given_1.seconds}, alt{alt_1.tokens, alt_1.seconds};
    Run alt_2, given_2;  // the inverse order; counted only if both of its runs finished
    bool paired = false;
    if (given.tokens >= probe_tokens && alt.tokens >= probe_tokens) {  // the first order was a measurement
        // What the second order has left of each placement's cap; 0.001 rather than 0, which means "no deadline".
        const auto left = [&](double spent) { return probe_budget_ms > 0 ? std::max(probe_budget_ms - 1000.0 * spent, 0.001) : 0.0; };
        const double alt_left = left(alt.seconds);
        const double given_left = left(given.seconds);
        alt_2 = replay(index, tokens, other, compute_ms, attn_frac, warm, probe_tokens, alt_left);
        given_2 = replay(index, tokens, plan, compute_ms, attn_frac, warm, probe_tokens, given_left);
        paired = alt_2.tokens >= probe_tokens && given_2.tokens >= probe_tokens;
        if (paired) {
            alt += ProbeRun{alt_2.tokens, alt_2.seconds};
            given += ProbeRun{given_2.tokens, given_2.seconds};
        }
    }

    const ProbeVerdict verdict = probe_verdict(given, alt, probe_tokens, paired);
    Plan chosen = plan;
    if (paired) {
        std::printf("placement probe: both orders, %d steps: %s %.2f tok/s over %.2f s, %s %.2f tok/s over %.2f s\n",
                    given.tokens, given_name, given.tok_s(), given.seconds, alt_name, alt.tok_s(), alt.seconds);
    }
    if (verdict == ProbeVerdict::kNotMeasured) {
        std::printf("placement probe: %d and %d of %d steps inside the budget: not a measurement, keeping the static plan, %s\n",
                    given.tokens, alt.tokens, probe_tokens, given_name);
    } else if (!paired) {
        std::printf("placement probe: the second order got %d and %d of %d steps inside its budget: unpaired, keeping the static plan, %s\n",
                    alt_2.tokens, given_2.tokens, probe_tokens, given_name);
    } else if (verdict == ProbeVerdict::kAdoptAlt) {
        chosen = other;
        std::printf("placement probe: %s beats %s by %.1f %%, over the %.0f %% a probe this short resolves: running %s\n",
                    alt_name, given_name, 100.0 * (alt.tok_s() / given.tok_s() - 1.0), 100.0 * kProbeResolution,
                    alt_name);
    } else {
        std::printf("placement probe: %s does not beat %s by %.0f %% (%.1f %%): keeping the static plan, %s\n",
                    alt_name, given_name, 100.0 * kProbeResolution,
                    given.tok_s() > 0 ? 100.0 * (alt.tok_s() / given.tok_s() - 1.0) : 0.0, given_name);
    }

    const Run r = replay(index, tokens, chosen, compute_ms, attn_frac, warm, max_tokens, 0);
    header(r);
    report(r);
    return 0;
}

}  // namespace onebit::moe
