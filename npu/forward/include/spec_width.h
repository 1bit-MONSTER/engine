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

// spec_width.h -- how many drafts a round may propose, from the acceptance the loop already measures (engine#4036).
//
// Today the width is one number for the whole run: app/forward_serve.cpp resolves --spec-draft-k once (:1436, :1861)
// and npu/mtp/draft.h takes it as a `const int k` before its round loop (:296). This is the decision that makes it
// per cycle instead, from Stats::accepted_at[] / reached_at[] -- the table npu/mtp/draft.h:215-240 already keeps and
// does not read back.
//
// Pure: no clock, no device, no RNG, no allocation. The caller owns the counts and the hysteresis state, so every arm
// in tests/spec_width_test.cpp is a hand-computed number.
#pragma once

namespace onebit::npu {

// One round's cost: the base verify pass plus the round's fixed overhead, and the marginal price of one more draft
// row (one draft step plus its row in the verify batch). Both come from measurement -- a zero pair means "not
// measured", and the rule then prices one draft as one plain step rather than inventing a curve.
struct WidthCost {
    double round = 0.0;
    double draft = 0.0;
};

// The caller carries this across cycles. Nothing here is derived from time: a cycle is a call.
struct WidthHysteresis {
    int last = 0;    // the width the rule returned last time
    int dir = 0;     // -1/0/+1: the direction the previous request pointed
    int streak = 0;  // consecutive cycles agreeing on `dir`; at 2+ the width steps one per cycle until it arrives
};

// Per-depth acceptance with a prior, so a cold window (reached == 0) reads 0.5 instead of 0: a request that has not
// measured depth d yet must not conclude that depth d never accepts, or it would start at width 1 and take many
// cycles to earn its way back. `reached` is the honest denominator (npu/mtp/draft.h:228-233).
inline double width_rate(int accepted, int reached) {
    if (reached <= 0) return 0.5;
    const double r = (double(accepted) + 0.5) / (double(reached) + 1.0);
    // `accepted > reached` is a caller bug -- counters reset at different points, or a table merged from two sources.
    // The target is the round's expected tokens, so a rate above 1 would inflate the chain product into a width no
    // measurement supports. Bounded here, where it is one line, instead of at every use.
    return r > 1.0 ? 1.0 : r;
}

// Expected tokens emitted by one round at width k: the verified token plus, for each draft, the chance that every
// draft up to it was accepted and it was too. `depths` counts the measured entries; past them the prior applies.
inline double width_expected(const int* accepted, const int* reached, int depths, int k) {
    double emitted = 1.0, chain = 1.0;
    for (int d = 0; d < k; ++d) {
        chain *= (d < depths) ? width_rate(accepted[d], reached[d]) : 0.5;
        emitted += chain;
    }
    return emitted;
}

// The width for the next cycle. `current` is what the loop is using now; the return is at most one step from it, so a
// wrong profile costs one round of mis-priced work rather than a whole request (acceptance is not stationary: a code
// block and the prose after it are different distributions, and a 16-round window is noisy).
//
// Ties go to the narrower width: the same expectation for less speculative work, and drafts past a rejection are
// never verified.
inline int choose_width(const int* accepted, const int* reached, int depths, const WidthCost& cost, int k_max,
                        int current, WidthHysteresis& h) {
    if (k_max < 1) return 0;  // the caller allows no drafting at all
    if (depths < 0) depths = 0;

    // Unmeasured: one draft costs one plain step, which prices width honestly against an unknown curve instead of
    // letting a free-draft fiction push the width to k_max.
    const bool unmeasured = !(cost.round > 0.0) && !(cost.draft > 0.0);
    const double fixed = unmeasured ? 1.0 : (cost.round > 0.0 ? cost.round : 1.0);
    const double per = unmeasured ? 1.0 : (cost.draft > 0.0 ? cost.draft : 0.0);

    int want = 1;
    double best = width_expected(accepted, reached, depths, 1) / (fixed + per);
    for (int k = 2; k <= k_max; ++k) {
        const double v = width_expected(accepted, reached, depths, k) / (fixed + per * double(k));
        if (v > best) {  // strict: an equal ratio keeps the narrower k
            best = v;
            want = k;
        }
    }

    const int cur = current < 1 ? 1 : (current > k_max ? k_max : current);
    if (want == cur) {
        h.last = cur;
        h.dir = 0;
        h.streak = 0;
        return cur;
    }
    const int dir = want > cur ? 1 : -1;
    if (h.dir == dir) {
        ++h.streak;
    } else {
        h.dir = dir;
        h.streak = 1;
    }
    // Two cycles agreeing before the width moves; then one step per cycle until it reaches `want`.
    int out = cur;
    if (h.streak >= 2) {
        out = cur + dir;
        if (out < 1) out = 1;
        if (out > k_max) out = k_max;
    }
    h.last = out;
    return out;
}

}  // namespace onebit::npu
