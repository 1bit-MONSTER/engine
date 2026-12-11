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

// spec_width_bias_test.cpp -- the correctness constraint on any per-cycle width policy (engine#4036).
//
// In sampled decoding, whether a draft gets verified may depend only on what was known *before* that draft was
// drawn. A policy that keys on the drawn token's own probability, or on a later draft, reweights the output --
// the issue records up to 5 % total variation on a three-token toy by exact enumeration. This is that toy, so the
// constraint is executable before any width policy ships rather than argued about in review.
//
// Everything here is enumerated, not sampled: three draft letters, two draft positions, nine sequences, closed
// form distributions. No RNG, no clock, no device -- so the arms are exact numbers and a failure means the *policy*
// leaked information, not that a seed was unlucky.
//
// The toy: target distribution p, drafter q, one round emits one token.
//   P(accept draft x) = min(q(x), p(x))              (i.e. q(x) * min(1, p(x)/q(x)))
//   P(reject)         = sum_x max(0, q(x) - p(x))    and the round then samples the residual
//   residual          = normalize(max(0, p - q))
// With a legal decision rule the output distribution is exactly p, for every width: proof by substitution below,
// asserted to 1e-12. A rule that looks at the drawn tokens moves it, and the arms below are that movement.

#include <cmath>
#include <cstdio>

namespace {

constexpr int N = 3;                       // letters a, b, c
using Dist = double[N];

// p = (0.6, 0.3, 0.1), q = (0.4, 0.4, 0.2). q over-proposes b and c, which is what gives a leak something to see:
// max(0, p - q) = (0.2, 0, 0), so the residual is a point mass on a and every leak shows up in p(a).
constexpr double P_TARGET[N] = {0.6, 0.3, 0.1};
constexpr double Q_DRAFT[N] = {0.4, 0.4, 0.2};
constexpr double LEAK_BAR = 0.05;          // the issue's "up to 5 %" — a policy at or above this is a bug

void residual(Dist out) {
    double z = 0.0;
    for (int i = 0; i < N; ++i) {
        out[i] = P_TARGET[i] > Q_DRAFT[i] ? P_TARGET[i] - Q_DRAFT[i] : 0.0;
        z += out[i];
    }
    for (int i = 0; i < N; ++i) out[i] = z > 0.0 ? out[i] / z : 1.0 / N;
}

double total_variation(const Dist a, const Dist b) {
    double tv = 0.0;
    for (int i = 0; i < N; ++i) tv += std::fabs(a[i] - b[i]);
    return 0.5 * tv;
}

// What a decision rule is allowed to know: nothing about the drawn letters, only the distributions it was given.
// `leak` is the illegal channel under test -- -1 none, 0 key on the first draft's own probability, 1 key on the
// second draft. `threshold` is the leak's trigger.
enum Leak { kNone = -1, kOnOwn = 0, kOnLater = 1 };

// Enumerate the round exactly. `width` is how many drafts the round draws (1 or 2); with 2, the second draft is
// drawn and then only decides whether the first is verified -- one emitted token either way, which is the smallest
// case that shows the channel.
void round_dist(Dist out, int width, Leak leak, double threshold) {
    Dist res;
    residual(res);
    for (int i = 0; i < N; ++i) out[i] = 0.0;

    double q1[N];
    for (int i = 0; i < N; ++i) q1[i] = Q_DRAFT[i];

    for (int x1 = 0; x1 < N; ++x1) {
        // The second draft exists only when width is 2; otherwise the rule has nothing later to peek at.
        int w2 = width == 2 ? N : 1;
        for (int x2 = 0; x2 < w2; ++x2) {
            const double seq = q1[x1] * (width == 2 ? Q_DRAFT[x2] : 1.0);

            bool drop = false;
            if (leak == kOnOwn) drop = q1[x1] < threshold;
            if (leak == kOnLater) drop = width == 2 && Q_DRAFT[x2] < threshold;

            if (drop) {  // the illegal rule throws the draft away after seeing it
                for (int i = 0; i < N; ++i) out[i] += seq * res[i];
                continue;
            }
            // seq already carries q(x1): the contribution is P(draw x1) * P(accept | x1), and the rejection mass
            // is the rest of that draw probability, max(0, q - p) after summing over letters.
            const double accept = P_TARGET[x1] < Q_DRAFT[x1] ? P_TARGET[x1] / Q_DRAFT[x1] : 1.0;
            out[x1] += seq * accept;
            const double reject = 1.0 - accept;
            if (reject > 0.0)
                for (int i = 0; i < N; ++i) out[i] += seq * reject * res[i];
        }
    }
}

int g_fail = 0, g_n = 0;
void check(bool ok, const char* what) {
    ++g_n;
    if (!ok) { std::printf("FAIL %s\n", what); ++g_fail; }
}
void check_near(double got, double want, double eps, const char* what) {
    ++g_n;
    if (std::fabs(got - want) > eps) {
        std::printf("FAIL %s (got %.12f, want %.12f)\n", what, got, want);
        ++g_fail;
    }
}

}  // namespace

int main() {
    Dist target;
    for (int i = 0; i < N; ++i) target[i] = P_TARGET[i];

    // -- a legal rule is distribution-preserving at every width ------------------------------------------------
    // This is the reason the constraint exists: it is not a tuning preference. Choosing the width from prefix
    // statistics can only change *how many* drafts are offered, never which ones survive, so the output stays p.
    for (int width = 1; width <= 2; ++width) {
        Dist got;
        round_dist(got, width, kNone, 0.0);
        char what[96];
        std::snprintf(what, sizeof what, "legal round, width %d, reproduces the target exactly", width);
        check_near(total_variation(got, target), 0.0, 1e-12, what);
    }

    // -- the toy's own arithmetic, so the arms below cannot be right by accident -------------------------------
    {
        Dist res;
        residual(res);
        check_near(res[0], 1.0, 1e-12, "residual is a point mass on a");
        check_near(res[1], 0.0, 1e-12, "residual has no mass on b");
        // sum_x max(0, q - p) = 0.1 + 0.1 = 0.2, the round's rejection mass
        check_near((Q_DRAFT[1] - P_TARGET[1]) + (Q_DRAFT[2] - P_TARGET[2]), 0.2, 1e-12,
                   "rejection mass is 0.2");
    }

    // -- keying on the drawn token's own probability is a bias, and this harness sees it ----------------------
    // q(c) = 0.2 < 0.25, so the round throws away the c draft and answers from the residual (all a) instead of from
    // p. The legal round gives that draw 0.1 to c and 0.1 to the residual; the leak sends all 0.2 to a, so
    // P(a) = 0.70 against 0.60 and P(c) = 0.00 against 0.10: total variation 0.10.
    {
        Dist got;
        round_dist(got, 1, kOnOwn, 0.25);
        check_near(got[0], 0.70, 1e-12, "own-probability leak moves P(a) to 0.70");
        check_near(got[2], 0.00, 1e-12, "own-probability leak wipes out P(c)");
        const double tv = total_variation(got, target);
        check_near(tv, 0.10, 1e-12, "own-probability leak is exactly 10 % total variation");
        check(tv >= LEAK_BAR, "own-probability leak trips the 5 % bar");
    }

    // -- looking past the first draft at the second is the same bug -------------------------------------------
    // The second draft never gets emitted here; it only decides whether the first is verified. Its probability is
    // 0.2 for c, so the same 20 % of rounds leak and the same 0.08 shows up. This is the arm that caught the
    // policy in review: the token it keys on is not even the token it changes.
    {
        Dist got;
        round_dist(got, 2, kOnLater, 0.25);
        check_near(got[0], 0.68, 1e-12, "later-draft leak moves P(a) to 0.68");
        check_near(total_variation(got, target), 0.08, 1e-12, "later-draft leak is exactly 8 % total variation");
    }

    // -- the detector is not always-on ------------------------------------------------------------------------
    // A threshold the drafts never cross leaves the distribution alone, so the arms above failed on the leak and
    // not on the harness. Without this arm a broken enumerator would look like a working guard.
    {
        Dist got;
        round_dist(got, 2, kOnLater, 0.0);
        check_near(total_variation(got, target), 0.0, 1e-12, "a leak that never fires does not bias the output");
        Dist own;
        round_dist(own, 1, kOnOwn, 0.0);
        check_near(total_variation(own, target), 0.0, 1e-12, "own-probability leak with a null threshold is inert");
    }

    // -- a width the rule cannot justify must not be able to change the answer --------------------------------
    // Width 1 and width 2 agree on the output distribution for a legal rule. A device measurement that "prefers"
    // one width is therefore a speed claim only; any correctness difference between the two is a leak, not a width.
    {
        Dist w1, w2;
        round_dist(w1, 1, kNone, 0.0);
        round_dist(w2, 2, kNone, 0.0);
        check_near(total_variation(w1, w2), 0.0, 1e-12, "width 1 and width 2 agree under a legal rule");
    }

    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_n, g_fail);
    return g_fail ? 1 : 0;
}
