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

// npu_pack_test [<model-dir> <bo-dump-dir>]
//
// Without arguments (CI): the tile reorder is a permutation for even and odd
// group sizes, and bf16 rounding is round-to-nearest-even.
// With arguments: the packed weight, i5 and i6 buffers equal, byte for byte, the
// ones the reference lane fed the device (its RT_DUMP_BOS dump: w_<L>.bin,
// i5_<L>.bin, i6_<L>.bin for layers 0 and 2).
#include "full_elf.h"
#include "pack.h"
#include "q4nx_pack.h"
#include "batch_split.h"
#include "batch_width.h"

#include "golden/host_gemm_i8_fixture.h"

#include <cmath>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace onebit::npu;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

/* engine#1839: an int4 code and its scale are only correct as a PAIR. The defect this pins: both sites that quantise
 * float weights into the container's int4 codes used `amax / 127` (an INT8 scale) with the int4 clamp [-8, 7], so every
 * code but the very largest saturated and the dequantised weight was ~18x too small — in the host arm the device gate
 * compares against. The arms below are a known input -> known code (not a property any pairing satisfies), the no-
 * saturation property at full range, and the two degenerate cases the floor exists for. */
static void quant_int4_arms() {
    const float amax = 7.0f;
    check(q4nx_quant_int4_scale(7.0f) == 1.0f, "int4 pair: amax 7 takes scale 1 (so the codes ARE the values)");
    check(q4nx_quant_int4_code(7.0f, amax) == 7, "int4 pair: +amax quantises to +7");
    check(q4nx_quant_int4_code(-7.0f, amax) == -7, "int4 pair: -amax quantises to -7");
    check(q4nx_quant_int4_code(0.0f, amax) == 0, "int4 pair: zero is zero");
    check(q4nx_quant_int4_code(3.5f, amax) == 4, "int4 pair: half of amax rounds to 4 (round-half-away)");
    /* The arm the old pairing fails: at amax/127 a mid-range value saturates. */
    check(q4nx_quant_int4_code(0.1f, 1.0f) == 1, "int4 pair: a small value is 1, not saturated — the 127 scale gives 13");
    /* THE LADDER: the sevenths of amax must come back as their own code number. This is the arm that can fail for the
     * wrong scale -- under amax/127 every one of these saturates to +-7 (checked: v=0.1 at amax=1 gives 7 where int4
     * expects 1), so it distinguishes the pairings rather than asserting a property the clamp makes unfailable. */
    {
        const float amax_l = 3.25f;
        int wrong = 0;
        for (int k = -7; k <= 7; k++) {
            const float v = (float)k / 7.0f * amax_l;
            if (q4nx_quant_int4_code(v, amax_l) != k) wrong++;
        }
        check(wrong == 0, "int4 pair: each seventh of amax comes back as its own code (k/7*amax -> k, k=-7..7)");
    }
    /* Degenerate groups: the floor keeps the scale usable and the code zero. */
    check(q4nx_quant_int4_scale(0.0f) == 1.0f, "int4 pair: an all-zero group floors the scale at 1");
    check(q4nx_quant_int4_code(0.0f, 0.0f) == 0, "int4 pair: and its code is 0, not a division by zero");
    check(q4nx_quant_int4_code(NAN, 1.0f) == 0, "int4 pair: a NaN value quantises to 0 rather than an undefined code");
    /* The dequantised value round-trips inside half a step: that is the accuracy the kernel's epilogue assumes. */
    int worst_ok = 1;
    for (int i = -127; i <= 127; i++) {
        const float v = (float)i / 127.0f * 2.0f;     /* amax 2.0 */
        const float s = q4nx_quant_int4_scale(2.0f);
        const float back = (float)q4nx_quant_int4_code(v, 2.0f) * s;
        if (std::fabs(back - v) > s / 2.0f + 1e-6f) worst_ok = 0;
    }
    check(worst_ok, "int4 pair: every value round-trips within half a step of amax/7");
    std::printf("  int4 pair: 11 arms (known codes, ladder, floor, NaN, round-trip)\n");
}

/* engine#1900: the batch width is the chunk width, and the activation BO holds exactly that many rows -- an OVER-wide
 * answer reads past the BO (engine#1372, memory corruption rather than a slow path). The old code returned the first
 * populated design's width, so a mixed set answered whichever role was index 0.
 *
 * These arms pin the RULE (minimise, skip empty slots, take a fallback), not a measurement: no pack on this box has been
 * shown to adopt mixed widths, so nothing here claims the old answer was wrong on a real pack -- only that it would be
 * the dangerous way round if one ever did. The sealed route's width is #1904's, read from the plan and measured on the
 * device. */
static void batch_width_arms() {
    using onebit::npu::batch_width_min;
    const int mixed[] = {16, 16, 128};
    check(batch_width_min(mixed, 3, 1) == 16, "batch width: 16/16/128 answers 16, not the 128 at index 2");
    const int wide_first[] = {128, 16, 16};
    check(batch_width_min(wide_first, 3, 1) == 16,
          "batch width: 128 at index 0 does not win (the old code returned the FIRST populated entry)");
    const int slots[] = {0, 0, 16, 0};
    check(batch_width_min(slots, 4, 1) == 16, "batch width: unloaded slots are skipped, not treated as a width");
    const int none[] = {0, 0, 0};
    check(batch_width_min(none, 3, 1) == 1, "batch width: no design at all falls back to 1 (a single-row launch)");
    check(batch_width_min(none, 3, 16) == 16, "batch width: the fallback is the loaded design's own M when the caller has it");
    check(batch_width_min(nullptr, 0, 128) == 128, "batch width: a null array reads as empty and takes the fallback");
    check(batch_width_min(mixed, 0, 4) == 4, "batch width: an n of 0 reads nothing and takes the fallback");
    std::printf("  batch width: 7 arms (min not first, empty slots, fallback)\n");
}

/* engine#1959: a 17-row chunk ran the 128-row design and paid for 128 rows (6992 ms against 1073 ms for 16 rows on an
 * imported 7B pack). batch_split_rows() decides from the two MEASURED launch costs whether a chunk is walked at the
 * twin's width. These arms pin the decision, including the direction that must not change anything: one family only,
 * an unmeasured side, and a family where the wide launch is the cheaper one. */
static void batch_split_arms() {
    using onebit::npu::batch_split_rows;
    const double n7b = 7.6, w7b = 56.3;   // per-launch device wait measured on the 7B b8 family (ms)
    check(batch_split_rows(17, 16, 128, n7b, w7b) == 16, "batch split: 17 rows run as 2 narrow launches (15.2 ms against 56.3)");
    check(batch_split_rows(96, 16, 128, n7b, w7b) == 16, "batch split: 96 rows run as 6 narrow launches (45.6 ms against 56.3)");
    check(batch_split_rows(97, 16, 128, n7b, w7b) == 0,
          "batch split: 97 rows stay one wide launch (7 x 7.6 = 53.2 is not a tenth below 56.3)");
    check(batch_split_rows(128, 16, 128, n7b, w7b) == 0, "batch split: a full 128-row chunk stays one wide launch (60.8 > 56.3)");
    check(batch_split_rows(16, 16, 128, n7b, w7b) == 0 && batch_split_rows(1, 16, 128, n7b, w7b) == 0,
          "batch split: a chunk the twin already takes is not split");
    check(batch_split_rows(129, 16, 128, n7b, w7b) == 0, "batch split: a chunk wider than the wide design is the block walk's, not this rule's");
    check(batch_split_rows(17, 16, 128, 0.0, w7b) == 0 && batch_split_rows(17, 16, 128, n7b, 0.0) == 0,
          "batch split: an unmeasured side keeps the wide launch (that launch is how it gets measured)");
    check(batch_split_rows(17, 16, 16, n7b, w7b) == 0 && batch_split_rows(17, 128, 128, n7b, w7b) == 0 &&
          batch_split_rows(17, 0, 128, n7b, w7b) == 0 && batch_split_rows(17, 1, 128, n7b, w7b) == 0,
          "batch split: one family only (no twin, or twin == wide) never splits");
    // a family whose wide launch costs twice a narrow one: the wide launch wins from 33 rows, and 17..32 is level
    check(batch_split_rows(17, 16, 128, 0.59, 1.20) == 0, "batch split: 2 x 0.59 = 1.18 is not a tenth below 1.20, so 17 rows stay wide there");
    check(batch_split_rows(40, 16, 128, 0.59, 1.20) == 0, "batch split: 40 rows stay wide on a family where wide = 2 x narrow");
    check(batch_split_rows(17, 16, 128, 0.50, 1.20) == 16, "batch split: 2 x 0.50 = 1.00 is a tenth below 1.20, so it splits");
    // The wide cost is believed only after kSplitWideSamples launches: the first launch of a kernel is a start-up.
    using onebit::npu::kSplitWideSamples;
    using onebit::npu::split_wide_cost;
    check(split_wide_cost(4.17, 1) == 0.0 && split_wide_cost(4.17, kSplitWideSamples - 1) == 0.0,
          "batch split: a wide cost from fewer than the required launches is 'not measured'");
    check(split_wide_cost(0.87, kSplitWideSamples) == 0.87 && split_wide_cost(0.87, 100) == 0.87,
          "batch split: the best wall counts once enough launches were timed");
    // the case that was wrong on the device: a 32-row sealed family, first launch 4.17 ms, real launch 0.87 ms
    check(batch_split_rows(32, 16, 32, 0.51, split_wide_cost(4.17, 1)) == 0,
          "batch split: one start-up sample of 4.17 ms does not split a 32-row chunk");
    check(batch_split_rows(32, 16, 32, 0.51, split_wide_cost(0.87, kSplitWideSamples)) == 0,
          "batch split: 2 x 0.51 against a real 0.87 ms keeps the 32-row launch");
    check(batch_split_rows(32, 16, 32, 0.51, 4.17) == 16,
          "batch split: (the old behaviour, for the record) the raw start-up sample would have split it");
    // The row stride of a walked chunk: a_k only when it is a real, narrower width.
    using onebit::npu::row_stride;
    check(row_stride(3584, 4096) == 3584, "row stride: a padded design steps by its real width");
    check(row_stride(0, 5120) == 5120, "row stride: a design that never set real_k steps by K, not by 0");
    check(row_stride(5120, 5120) == 5120 && row_stride(6000, 5120) == 5120 && row_stride(-1, 5120) == 5120,
          "row stride: K, more than K and a negative width all mean K");
    std::printf("  batch split: 19 arms (crossover, unmeasured, one family, a family where wide wins, start-up sample, row stride)\n");
}

/* engine#1990: a sealed set may carry a wide family beside the 16-row one. The rules that decide whether it is used,
 * how wide a chunk is and which launches take it are pure, and wrong in the dangerous direction means more rows in a
 * launch than a kernel's buffers hold. */
static void wide_family_arms() {
    using onebit::npu::chunk_rows;
    using onebit::npu::wide_family_complete;
    using onebit::npu::wide_takes;
    const int n16[] = {16, 16, 0, 16};
    const int w32[] = {32, 32, 0, 32};
    check(wide_family_complete(n16, w32, 4, 32), "wide family: every decode role has a 32-row kernel -> complete");
    const int hole[] = {32, 0, 0, 32};
    check(!wide_family_complete(n16, hole, 4, 32), "wide family: one decode role without a wide kernel -> not complete");
    const int mixed[] = {32, 64, 0, 32};
    check(!wide_family_complete(n16, mixed, 4, 32), "wide family: a role built for another row count -> not complete");
    const int extra[] = {32, 32, 32, 32};
    check(!wide_family_complete(n16, extra, 4, 32), "wide family: a wide kernel for a role with no decode one -> refused");
    const int w16[] = {16, 16, 0, 16};
    check(!wide_family_complete(n16, w16, 4, 16), "wide family: 'wide' must be wider than the decode family");
    const int none[] = {0, 0, 0, 0};
    check(!wide_family_complete(none, none, 4, 32), "wide family: no role at all is not a family");
    check(!wide_family_complete(nullptr, w32, 4, 32) && !wide_family_complete(n16, w32, 0, 32) &&
          !wide_family_complete(n16, w32, 4, 0), "wide family: null, empty and zero-row inputs are not complete");
    check(chunk_rows(16, 0) == 16, "chunk rows: no wide family keeps the decode width");
    check(chunk_rows(16, 32) == 32, "chunk rows: an adopted wide family widens the chunk");
    check(chunk_rows(16, 8) == 16, "chunk rows: a 'wide' value below the decode width never narrows the chunk");
    check(!wide_takes(1, 16, 32) && !wide_takes(16, 16, 32), "wide takes: 1 and 16 rows stay on the decode family");
    check(wide_takes(17, 16, 32) && wide_takes(32, 16, 32), "wide takes: 17 and 32 rows go to the wide family");
    check(!wide_takes(33, 16, 32), "wide takes: 33 rows are not routed to a 32-row kernel");
    check(!wide_takes(17, 16, 0) && !wide_takes(17, 16, 16), "wide takes: no family, or one no wider than decode, takes nothing");
    using onebit::npu::wide_elf_path;
    check(wide_elf_path(nullptr, "", "/k").empty() && wide_elf_path("", "", "/k").empty(),
          "wide elf: neither the environment nor the pack names one -> none");
    check(wide_elf_path(nullptr, "W.elf", "/k") == "/k/W.elf", "wide elf: the pack's name is looked up in the kernels dir");
    check(wide_elf_path("", "W.elf", "/k") == "/k/W.elf", "wide elf: an empty variable is not an override");
    check(wide_elf_path(nullptr, "/abs/W.elf", "/k") == "/abs/W.elf", "wide elf: an absolute pack name is used as given");
    check(wide_elf_path("/e/X.elf", "W.elf", "/k") == "/e/X.elf", "wide elf: the environment wins over the pack");
    check(wide_elf_path("0", "W.elf", "/k").empty(), "wide elf: NPU_WIDE_SEALED_ELF=0 switches a pack's wide family off");
    check(wide_elf_path("0x.elf", "", "/k") == "0x.elf", "wide elf: only the exact value 0 means off");
    std::printf("  wide family: 21 arms (complete or not, chunk width, which launch takes it, which file)\n");
    // The narrow (decode) family: the mirror rules.
    using onebit::npu::narrow_family_complete;
    using onebit::npu::narrow_takes;
    const int n4[] = {4, 4, 0, 4};
    check(narrow_family_complete(n16, n4, 4, 4), "narrow family: every decode role has a 4-row kernel -> complete");
    const int nhole[] = {4, 0, 0, 4};
    check(!narrow_family_complete(n16, nhole, 4, 4), "narrow family: one role without a narrow kernel -> not complete");
    const int nmixed[] = {4, 8, 0, 4};
    check(!narrow_family_complete(n16, nmixed, 4, 4), "narrow family: a role built for another row count -> not complete");
    const int nextra[] = {4, 4, 4, 4};
    check(!narrow_family_complete(n16, nextra, 4, 4), "narrow family: a kernel for a role with no decode one -> refused");
    check(!narrow_family_complete(n16, n16, 4, 16), "narrow family: 'narrow' must be narrower than the decode family");
    check(!narrow_family_complete(n16, w32, 4, 32), "narrow family: a wide set is not a narrow one");
    check(!narrow_family_complete(nullptr, n4, 4, 4) && !narrow_family_complete(n16, n4, 0, 4) &&
          !narrow_family_complete(n16, n4, 4, 0), "narrow family: null, empty and zero-row inputs are not complete");
    check(narrow_takes(1, 4) && narrow_takes(4, 4), "narrow takes: 1 and 4 rows go to a 4-row kernel");
    check(!narrow_takes(5, 4) && !narrow_takes(16, 4), "narrow takes: 5 rows never go to a 4-row kernel");
    check(!narrow_takes(1, 0) && !narrow_takes(0, 4), "narrow takes: no family takes nothing, and 0 rows is not a launch");
    std::printf("  narrow family: 10 arms (complete or not, which launch takes it)\n");
}

/* engine#1808's integer arm has golden fixtures for K=128/N=4 and a float comparison around the group boundary;
 * a boundary error is an off-by-one generator (one element on the wrong side of k = 128 changes the answer by a
 * code's worth), so these arms pin it with INTEGERS where nothing rounds. All codes are 1, so every multiplier is
 * 1.0f and each group's answer is exactly the signed sum of its activations. Deliberately NOT a -128 at the
 * boundary: roundf(-128) clamps to -127 in q4nx_host_gemm_i8_from_f32 (a deliberate int8 clamp, not a boundary
 * error), so the arms use -5 and +11, which the clamp does not touch. */
static void i8_group_boundary_arms() {
    const int K = 256, N = 1, groups = 2;
    std::vector<int8_t> codes(K * N, 1);
    std::vector<float> d(groups, 1.0f), out(N, 0.0f);
    /* Test A: -5 at the LAST element of group 0, 127 ones elsewhere. Group 0 = 126 - 5 = 121, group 1 = 128. */
    std::vector<int8_t> a(K, 1);
    a[127] = -5;
    q4nx_host_gemm_i8_grouped(a.data(), K, codes.data(), d.data(), groups, N, 1.0f, out.data());
    /* Group 0: 127 elements are 1 and element 127 is -5 = 122; group 1: 128 ones = 128; total = 250. */
    check(out[0] == 250.0f, "grouped: -5 at k=127 belongs to group 0 (122 + 128 = 250)");
    /* Test B: the same -5 one element later (k=128, the first element of group 1). Group 0 = 128, group 1 =
     * 127 - 5 = 122. The total is still 250 -- but the GROUP BREAKDOWN is what moved, and with a multiplier of
     * 2.0f on group 1 that difference is visible where a flat sum would hide it. */
    a[127] = 1;
    a[128] = -5;
    d[1] = 2.0f;
    q4nx_host_gemm_i8_grouped(a.data(), K, codes.data(), d.data(), groups, N, 1.0f, out.data());
    check(out[0] == 128.0f + 2.0f * 122.0f, "grouped: the multiplier is applied per 128-K group, not once at the end");
    d[1] = 1.0f;
    /* Test C: K = 130 (a short last group). Every code 1, every activation 1, so the answer is the element count:
     * 130, not 128 and not 256. */
    const int K2 = 130;
    std::vector<int8_t> a2(K2, 1), c2(K2 * N, 1);
    std::vector<float> d2(2, 1.0f), o2(N, 0.0f);
    q4nx_host_gemm_i8_grouped(a2.data(), K2, c2.data(), d2.data(), 2, N, 1.0f, o2.data());
    check(o2[0] == 130.0f, "grouped: a short last group (K=130) sums all 130 elements, not 128");
    /* Test D: from_f32 quantises the weight with amax/7 (int4 range), not amax/127 (int8). B all 1.0 -> q=7;
     * A all 1.0 -> aq=127; 127 * 7 * 128 = 113792 exactly. The int8-scale bug would give 127 * 127 * 128. */
    {
        const int K3 = 128;
        std::vector<float> A(K3, 1.0f), B((size_t)K3, 1.0f);
        int32_t out32[1] = {0};
        q4nx_host_gemm_i8_from_f32(A.data(), K3, 1, K3, 1, B.data(), out32);
        check(out32[0] == 113792, "from-f32: the weight uses the int4 scale (127*7*128 = 113792, not 127*127*128)");
    }
    std::printf("  i8 boundary: 4 arms (128-K boundary, per-group multiplier, short group, int4 not int8 scale)\n");
}

int main(int argc, char** argv) {
    batch_width_arms();
    batch_split_arms();
    wide_family_arms();
    quant_int4_arms();
    i8_group_boundary_arms();
    for (int G : {8, 9, 16}) {
        for (int n : {G, 3 * G}) {  // whole groups: a ragged tail is not a permutation
            // Tile i holds the value i in its first word; after the reorder every
            // source tile must appear exactly once.
            std::vector<uint8_t> src(size_t(n) * kTileBytes, 0), dst(src.size(), 0);
            for (int i = 0; i < n; ++i) std::memcpy(&src[size_t(i) * kTileBytes], &i, 4);
            reorder_tiles(dst.data(), src.data(), n, G);
            std::vector<int> seen;
            for (int o = 0; o < n; ++o) {
                int v;
                std::memcpy(&v, &dst[size_t(o) * kTileBytes], 4);
                seen.push_back(v);
            }
            std::sort(seen.begin(), seen.end());
            bool perm = true;
            for (int i = 0; i < n; ++i) perm &= seen[size_t(i)] == i;
            check(perm, "reorder is a permutation, G=" + std::to_string(G) + " n=" + std::to_string(n));
        }
    }
    check(f32_to_bf16(1.0f) == 0x3F80, "bf16(1.0)");
    check(f32_to_bf16(1.00390625f) == 0x3F80, "bf16 ties to even (down)");
    check(f32_to_bf16(1.01171875f) == 0x3F82, "bf16 ties to even (up)");
    // The integer host arm (engine#1808/#1809): "bit-exact against the host reference" needs a host path that
    // runs the SAME integer arithmetic as the kernel, and f32 cannot be bit-exact with int8 x int4 by
    // construction. These checks live here, next to the pack/tile checks they belong with, because ci.yml
    // builds this binary and a new ctest target would need a workflow edit this lane's token cannot make.
    {
        int32_t got[kHostI8N] = {0, 0, 0, 0};
        q4nx_host_gemm_i8(kHostI8A, kHostI8K, &kHostI8Codes[0][0], kHostI8N, got);
        bool same = true;
        for (int n = 0; n < kHostI8N; n++) same &= got[n] == kHostI8Expected[n];
        check(same, "int8 x int4 -> int32 matches the independent Python fixture (golden/host_gemm_i8_fixture.h)");
        bool in_range = true;
        for (int k = 0; k < kHostI8K; k++)
            for (int n = 0; n < kHostI8N; n++)
                if (kHostI8Codes[k][n] < -8 || kHostI8Codes[k][n] > 7) in_range = false;
        check(in_range, "every weight code is an int4 value in [-8, 7]");
        // a -128 activation is outside the quantiser's range but inside int8: it must accumulate exactly, and
        // the product bound for the largest K in use (14336) is 1.47e7, so int32 saturation would be a bug
        static int8_t a8[256], codes2[512];
        for (int k = 0; k < 256; k++) { a8[k] = (k == 0) ? -128 : 127; codes2[k * 2] = -8; codes2[k * 2 + 1] = 7; }
        int32_t edge[2] = {0, 0};
        q4nx_host_gemm_i8(a8, 256, codes2, 2, edge);
        check(edge[0] == -258056 && edge[1] == 225799,
              "a -128 activation accumulates exactly (no int8 intermediate, no int32 saturation)");
        // the reusable grouped form: inner sum int32, per-128-K multipliers applied outside it, K=130 so the
        // group boundary matters
        const int KK = 130, NN = 2, groups = 2;
        std::vector<float> A(KK), B((size_t)KK * NN);
        std::vector<int8_t> codes((size_t)KK * NN, 0);
        std::vector<float> d((size_t)groups * NN, 0.0f), want((size_t)NN, 0.0f);
        for (int k = 0; k < KK; k++) A[k] = float(k % 13) - 6.0f;
        for (int k = 0; k < KK; k++)
            for (int n = 0; n < NN; n++) B[(size_t)k * NN + n] = float((k * 3 + n) % 7) - 3.0f;
        float amax_all = 0.0f;
        for (int k = 0; k < KK; k++) amax_all = std::max(amax_all, std::fabs(A[k]));
        const float ascale = amax_all / 127.0f, tis = 1.0f / ascale;
        std::vector<int8_t> a8q(KK);
        for (int k = 0; k < KK; k++) {
            int q = int(std::round(A[k] * tis));
            a8q[k] = int8_t(q > 127 ? 127 : (q < -127 ? -127 : q));
        }
        for (int g = 0; g < groups; g++) {
            const int k0 = g * 128, k1 = (k0 + 128 < KK) ? k0 + 128 : KK;
            for (int n = 0; n < NN; n++) {
                float amax = 0.0f;
                for (int k = k0; k < k1; k++) amax = std::max(amax, std::fabs(B[(size_t)k * NN + n]));
                if (amax < 1e-12f) amax = 1.0f;
                d[(size_t)g * NN + n] = amax / 127.0f;
                for (int k = k0; k < k1; k++) {
                    int q = int(std::round(B[(size_t)k * NN + n] * (127.0f / amax)));
                    codes[(size_t)k * NN + n] = int8_t(q > 7 ? 7 : (q < -8 ? -8 : q));
                }
            }
        }
        for (int g = 0; g < groups; g++) {
            const int k0 = g * 128, k1 = (k0 + 128 < KK) ? k0 + 128 : KK;
            for (int n = 0; n < NN; n++) {
                double acc = 0;
                for (int k = k0; k < k1; k++) acc += double(codes[(size_t)k * NN + n]) * double(a8q[k]);
                want[(size_t)n] += float(d[(size_t)g * NN + n] * double(ascale * float(acc)));
            }
        }
        std::vector<float> outv((size_t)NN, 0.0f);
        q4nx_host_gemm_i8_grouped(a8q.data(), KK, codes.data(), d.data(), groups, NN, ascale, outv.data());
        bool ok = true;
        for (int n = 0; n < NN; n++)
            ok &= std::fabs(outv[(size_t)n] - want[(size_t)n]) <= 1e-5f * std::fabs(want[(size_t)n]) + 1e-6f;
        check(ok, "grouped form: int32 inner sum + per-128-K multipliers match an independent computation");
    }

    if (argc == 1) {
        std::printf("%s\n", failures ? "FAILED" : "ok (pass <model-dir> <bo-dump-dir> for the model checks)");
        return failures ? 1 : 0;
    }
    if (argc != 3) {
        std::fprintf(stderr, "usage: npu_pack_test [<model-dir> <bo-dump-dir>]\n");
        return 2;
    }
    const Model m(argv[1]);
    const std::string dump = argv[2];
    for (int L : {0, 2}) {
        char suffix[16];
        std::snprintf(suffix, sizeof suffix, "_%02d.bin", L);
        const Bytes w_ref = read_file(dump + "/w" + suffix), i5_ref = read_file(dump + "/i5" + suffix),
                    i6_ref = read_file(dump + "/i6" + suffix);
        std::vector<uint8_t> w(layer_weight_bytes(m)), i5(i5_ref.size(), 0), i6(i6_ref.size(), 0);
        pack_layer_weights(m, L, w.data());
        fill_i5(m, L, i5.data());
        fill_i6(m, L, i6.data());
        check(w == w_ref, "layer " + std::to_string(L) + " weights (" + std::to_string(w.size()) + " B)");
        check(i5 == i5_ref, "layer " + std::to_string(L) + " i5");
        check(i6 == i6_ref, "layer " + std::to_string(L) + " i6");
    }
    // At position 0 the RoPE half is cos = 1, sin = 0.
    uint16_t rope[128];
    fill_rope(rope, 0, 1000000.0f);
    check(rope[0] == 0x3F80 && rope[64] == 0, "rope pos 0");
    std::printf("%s\n", failures ? "FAILED" : "ok: weights, i5, i6 identical to the reference lane's buffers");
    return failures ? 1 : 0;
}
