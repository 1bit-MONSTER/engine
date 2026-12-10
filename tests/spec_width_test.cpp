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

// spec_width_test.cpp -- npu/forward/include/spec_width.h: choosing the draft width per cycle (engine#4036).
//
// Every arm is a hand-computed number: the header takes counts, a cost curve and the caller's hysteresis state, and
// returns a width. No clock, no device, no RNG -- close to the profile that any device measurement would have to
// produce before the width it implies can be believed.

#include <cstdio>

#include "spec_width.h"

using namespace onebit::npu;

static int g_fail = 0, g_n = 0;
static void check(bool ok, const char* what) {
    ++g_n;
    if (!ok) { std::printf("FAIL %s\n", what); ++g_fail; }
}

// The same counts at every depth: `acc` of `reach` chains offered a draft there, per the Stats table's denominators.
static void fill(int* a, int* r, int depths, int acc, int reach) {
    for (int d = 0; d < depths; ++d) { a[d] = acc; r[d] = reach; }
}

int main() {
    {
        // The prior: an unmeasured depth is 0.5, not 0. A request must not conclude from silence that depth 3 never
        // accepts, or it starts at width 1 and has to earn its way back one cycle at a time.
        check(width_rate(0, 0) == 0.5, "unmeasured depth reads the prior");
        check(width_rate(0, 100) < 0.01, "100 refusals read as ~0, not as the prior");
        check(width_rate(100, 100) > 0.99, "100 acceptances read as ~1");
        // A caller's counters can disagree (reset at different points, or a table merged from two sources). That has to
        // be a bounded error, not a rate above 1 that the chain product turns into a width nothing measured.
        check(width_rate(150, 100) == 1.0, "more acceptances than reaches clamps to 1");
    }
    {
        // A profile that accepts almost everything wants the widest width -- but reaches it one step per cycle once
        // two cycles agree, so a single lucky window cannot price a whole request at k_max.
        int a[8], r[8];
        fill(a, r, 8, 95, 100);
        WidthCost cost{1.0, 0.25};
        WidthHysteresis h;
        int k = 1;
        check(choose_width(a, r, 8, cost, 8, k, h) == 1, "first cycle: a jump to k_max is not taken");
        check(h.streak == 1, "first cycle records the direction");
        k = choose_width(a, r, 8, cost, 8, k, h);
        check(k == 2, "second agreeing cycle moves exactly one step");
        for (int i = 0; i < 20; ++i) k = choose_width(a, r, 8, cost, 8, k, h);
        check(k == 8, "and it converges to the widest width the caller allows");
    }
    {
        // Acceptance that dies after depth 2 must not buy depth 3..8: the marginal draft is priced, not counted.
        int a[8], r[8];
        const int acc[8] = {90, 85, 20, 5, 5, 5, 5, 5};
        for (int d = 0; d < 8; ++d) { a[d] = acc[d]; r[d] = 100; }
        WidthCost cost{1.0, 0.25};
        WidthHysteresis h;
        check(choose_width(a, r, 8, cost, 8, 2, h) == 2, "a profile that dies at depth 2 keeps width 2");
        h = WidthHysteresis{};
        check(choose_width(a, r, 8, cost, 8, 5, h) == 5, "and moving down also waits for two cycles");
        check(choose_width(a, r, 8, cost, 8, 5, h) == 4, "then steps down by one");
    }
    {
        // Nothing ever accepted: width 1. Never 0 -- "stop drafting" is SpecFallback's decision, not this rule's.
        int a[8], r[8];
        fill(a, r, 8, 0, 100);
        WidthCost cost{1.0, 0.25};
        WidthHysteresis h;
        int k = 4;
        for (int i = 0; i < 10; ++i) k = choose_width(a, r, 8, cost, 8, k, h);
        check(k == 1, "a profile that never accepts settles at width 1");
    }
    {
        // The cost curve is the other half of the decision: the same acceptance profile buys a wider draft when a
        // draft is cheap and a narrower one when it is expensive.
        int a[8], r[8];
        const int acc[8] = {95, 90, 80, 70, 60, 50, 40, 30};
        for (int d = 0; d < 8; ++d) { a[d] = acc[d]; r[d] = 100; }
        WidthHysteresis cheap_h, dear_h;
        int wide = 8, narrow = 8;
        for (int i = 0; i < 40; ++i) {
            wide = choose_width(a, r, 8, WidthCost{1.0, 0.02}, 8, wide, cheap_h);
            narrow = choose_width(a, r, 8, WidthCost{1.0, 3.0}, 8, narrow, dear_h);
        }
        check(wide > narrow, "a cheap draft buys a wider width than a dear one on the same profile");
    }
    {
        // No curve at all prices one draft as one plain step -- not as free, which would send every unmeasured box to
        // its widest width on the strength of a prior.
        int a[8], r[8];
        fill(a, r, 8, 60, 100);
        WidthHysteresis h;
        int k = 1;
        for (int i = 0; i < 40; ++i) k = choose_width(a, r, 8, WidthCost{0.0, 0.0}, 8, k, h);
        check(k >= 1 && k < 8, "unmeasured cost does not run to k_max");
    }
    {
        // Bounds: the caller's ceiling is not a preference to be exceeded, and the floor is 1 draft per round.
        int a[8], r[8];
        fill(a, r, 8, 99, 100);
        WidthCost cost{1.0, 0.01};
        WidthHysteresis h;
        check(choose_width(a, r, 8, cost, 1, 1, h) == 1, "k_max = 1 keeps width 1");
        check(choose_width(a, r, 8, cost, 4, 99, h) <= 4, "a current width past the ceiling is clamped, not returned");
        check(choose_width(a, r, 8, cost, 0, 3, h) == 0, "k_max = 0 means no drafting");
    }
    {
        // Past the measured depths the prior applies, so an unmeasured profile is a mild push toward exploring.
        int a[2] = {99, 99}, r[2] = {100, 100};
        WidthHysteresis h;
        WidthCost cost{1.0, 0.05};
        int k = 2;
        for (int i = 0; i < 40; ++i) k = choose_width(a, r, 2, cost, 8, k, h);
        check(k > 2, "depths past the table are explored on the prior, not assumed dead");
    }
    if (g_fail) { std::printf("spec_width: %d of %d checks FAILED\n", g_fail, g_n); return 1; }
    std::printf("spec_width: ok (%d checks)\n", g_n);
    return 0;
}
