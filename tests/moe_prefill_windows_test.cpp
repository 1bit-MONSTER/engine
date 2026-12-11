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
// moe_prefill_windows_test.cpp -- the prefill window pass's fit decision (engine#4164 review).
//
// No model, no device, no reads: a fake cache with N slots, a demand function over synthetic routes, and the
// three things the pass claims. The mutant this exists for is the one that shipped: acquiring every layer before
// releasing any turns `fits` into "does the SUM over layers fit", which refused a `--window 64 --slots 1024`
// prefill of a 48-layer model that fits by 8x ("one layer wants 128 experts ... the cache holds 1024").

#include "moe/cache_bench.h"

#include <cstdio>
#include <map>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char * what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    } else {
        std::printf("ok   %s\n", what);
    }
}

// A cache with a fixed number of slots that refuses an acquire the way ExpertCache does: a layer's request must
// fit the slots it is allowed. `per_layer` mirrors the option the bench reads.
struct FakeCache {
    int  slots      = 0;
    int  per_layer  = 0;
    bool per_layer_mode = false;
    std::map<int, std::vector<int>> held;
    int  acquires = 0, releases = 0;

    int capacity() const {
        return per_layer_mode && per_layer > 0 ? per_layer : slots;
    }
    size_t used() const {
        size_t n = 0;
        for (const auto & kv : held) n += kv.second.size();
        return n;
    }
    void reset_stats() { held.clear(); acquires = 0; releases = 0; }
    // The real ExpertCache holds every resident expert at once: an acquire that does not fit the slots it is
    // allowed fails, whether the pressure comes from ONE layer or from several held together. That distinction is
    // the bug engine#4164 shipped (acquire every layer, then release every layer), so the fake must model
    // occupancy and not just a single request's size.
    void acquire(int layer, const std::vector<int> & experts) {
        ++acquires;
        if ((int) (used() + experts.size()) > capacity())
            throw std::runtime_error("no free expert slot: every slot of this layer is in use or loading");
        held[layer] = experts;
    }
    void release(int layer, const std::vector<int> &) {
        ++releases;
        held.erase(layer);
    }
};

// A 48-layer model, `per_token` experts per layer per token, all distinct: a window of W tokens asks for
// W*per_token experts of every layer.
std::map<int, std::vector<int>> demand_of(int layers, int per_token, int tokens_in_window) {
    std::map<int, std::vector<int>> demand;
    for (int l = 0; l < layers; ++l) {
        auto & v = demand[l];
        for (int t = 0; t < tokens_in_window; ++t)
            for (int e = 0; e < per_token; ++e) v.push_back(1000 * l + 100 * t + e);
    }
    return demand;
}

}  // namespace

int main() {
    using onebit::moe::run_window_pass;

    // 1. one layer's union fits the default 1024 slots: the pass runs to the end and demands ONE union per
    //    layer-window (48 layers, not 48x48), which is what the shipped mutant could not do.
    {
        FakeCache cache;
        cache.slots = 1024;
        const auto pass = run_window_pass(
            64, 64, cache,
            [](size_t, size_t w1) { return demand_of(48, 8, (int) w1); });   // 8 experts/token, 64 tokens
        check(pass.fits, "a 64-token window of a 48-layer model fits 1024 slots");
        check(pass.layer_windows == 48, "… and demands one union per layer (48 layer-windows, not 48x48)");
        check(pass.union_max == 64 * 8, "… with the per-layer union = tokens x experts-per-token");
        check(cache.acquires == 48 && cache.releases == 48,
              "… acquiring and releasing each layer once, so only one union is held at a time");
        check(cache.held.empty(), "… and nothing is left held when the pass ends");
    }

    // 2. a union larger than the slots is refused, and the refusal is the cache's own sentence.
    {
        FakeCache cache;
        cache.slots = 64;
        const auto pass = run_window_pass(64, 64, cache,
                                          [](size_t, size_t w1) { return demand_of(48, 8, (int) w1); });
        check(!pass.fits, "a union of 512 experts against 64 slots does not fit");
        check(pass.why.find("no free expert slot") != std::string::npos,
              "… and the pass keeps the cache's own refusal sentence");
    }

    // 3. per-layer mode: the capacity is the per-layer share, not the total, so a union that fits the total but
    //    not its share is refused -- the case the message's "%d per layer" describes.
    {
        FakeCache cache;
        cache.slots = 1024;
        cache.per_layer_mode = true;
        cache.per_layer = 21;                                   // 1024 / 48, as the bench computes it
        const auto pass = run_window_pass(64, 64, cache,
                                          [](size_t, size_t w1) { return demand_of(48, 8, (int) w1); });
        check(!pass.fits, "per-layer mode refuses a union larger than the per-layer share");
    }

    // 4. the windows cover the prompt exactly: 100 prompt tokens in windows of 30 is 4 windows, and the last one
    //    is short. A pass that dropped the tail would under-report the demand it exists to measure.
    {
        FakeCache cache;
        cache.slots = 4096;
        std::vector<size_t> sizes;
        const auto pass = run_window_pass(100, 30, cache, [&](size_t w0, size_t w1) {
            sizes.push_back(w1 - w0);
            return demand_of(1, 1, (int) (w1 - w0));
        });
        check(pass.windows == 4, "100 tokens in windows of 30 is 4 windows");
        check(sizes == std::vector<size_t>({30, 30, 30, 10}), "… the last window is the 10-token remainder");
        check(pass.fits, "… and all of them fit");
    }

    // 5. deduplication is per window: the same expert demanded by every token of the window counts once.
    {
        FakeCache cache;
        cache.slots = 4096;
        const auto pass = run_window_pass(8, 8, cache, [](size_t, size_t) {
            std::map<int, std::vector<int>> demand;
            demand[0] = {3, 7, 7};
            demand[0].push_back(3);                    // 3,7,7,3 -> one union of two
            return demand;
        });
        check(pass.union_max == 2 && pass.union_sum == 2, "a window's repeated experts are deduplicated");
        check(pass.layer_windows == 1, "… and one layer-window is counted for them");
    }

    // 6. the stride guard: `window` is the loop's step, so a zero would never terminate and a negative one would
    // wrap through size_t. Both return with nothing measured and the cache untouched -- the caller's own
    // `if (window > 0)` is no longer the only thing between a bad argument and a hang.
    {
        FakeCache cache;
        cache.slots = 1024;
        const auto zero = run_window_pass(64, 0, cache, [](size_t, size_t) { return demand_of(1, 1, 1); });
        check(zero.windows == 0 && zero.layer_windows == 0,
              "window 0 returns at once: no window measured, nothing demanded, no spin");
        check(!zero.fits && zero.why == "window must be at least 1",
              "… and it refuses, the way the cache's own refusal reads");
        check(cache.acquires == 0 && cache.held.empty(), "… and it never touched the cache");
        const auto negative = run_window_pass(64, -1, cache, [](size_t, size_t) { return demand_of(1, 1, 1); });
        check(negative.windows == 0 && !negative.fits && negative.why == zero.why,
              "… and a negative window is the same early return, with the same sentence");
    }

    std::printf(failures == 0 ? "PASS: all prefill-window cases\n" : "FAIL: %d case(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
