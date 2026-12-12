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
// q4nx_gdn_ring_test.cpp -- the CPU equivalence proof the RFC (engine#4056) asks for before any device work:
// "logits and recurrent state after a partial accept must match a no-rollback reference run that
// prefill-evaluates only the accepted tokens, over 200 random accept patterns".
//
// The state half is what this file proves, and it proves it exactly: the comparison is memcmp, not an epsilon,
// because both paths call the same `Ring::apply_row()` on the same inputs in the same order. That is the whole
// claim -- a replay that recomputed anything differently (a softplus here, a repetition there) could only be
// approximately equal, and an approximate rollback is a model that answers differently after a rejected draft.
//
// Three blocks:
//
//   1. the RFC's arithmetic, checked rather than quoted, including a 16x disagreement inside the RFC itself;
//   2. 200 random verify cycles (S+1 = 4 candidates, 0..4 accepted) against the no-rollback reference;
//   3. the two edges a naive ring gets wrong -- a rewind past the recorded depth must refuse instead of
//      guessing, and a cycle that accepts everything must cost nothing but the record.
#include "q4nx_gdn_ring.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using q4nx_gdn::Geometry;
using q4nx_gdn::Ring;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        failures++;
    }
}

// Deterministic, so a failure is reproducible without writing a golden file: the test *is* the reference.
struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return uint32_t(s >> 33);
    }
    float uniform(float lo, float hi) {
        const float u = float(next() & 0xffffff) / float(0xffffff);
        return lo + (hi - lo) * u;
    }
};

const char* kQwen4 = "Qwen4-35B-A3B (30 of 40 layers recurrent, kheads 16, vheads 32, head 128)";
const char* kQwen38 = "Qwen3.8-27B (48 of 64 layers, kheads 16, vheads 48, head 128)";

size_t mib(size_t bytes) { return bytes / (1024 * 1024); }

void block_rfc_arithmetic() {
    std::printf("-- 1. the RFC's arithmetic\n");
    Geometry q4;
    q4.n_layers = 30;
    q4.n_kheads = 16;
    q4.n_vheads = 32;
    q4.head_k = 128;
    q4.head_v = 128;
    check(q4.valid(), "Qwen4 geometry is representable");
    // The RFC: 30 x (2048 + 2048 + 4096 + 32 + 32) x 4 B = 990 720 B = 0.94 MiB per token.
    check(q4.row_floats() * sizeof(float) == 990720,
          "Qwen4 row is 990 720 B (0.94 MiB), the RFC's per-token figure: got " +
              std::to_string(q4.row_floats() * sizeof(float)));
    // The RFC: 30 x (524288 + 24576) x 4 B + 73728 x 4 B = 63.09 MiB of state plane.
    // The RFC's 63.09 MiB checkpoint payload is the plane *plus* the conv state and the PLE row:
    // 30 x (524288 + 24576) x 4 B + 73 728 x 4 B = 66 158 592 B. The plane alone is 60.00 MiB, which is the
    // figure the RFC uses for "60.00 / 144.00 MiB of s plane" -- the ring replaces the plane, so that is the
    // one to compare against.
    const size_t plane = q4.plane_floats() * sizeof(float);
    check(plane == 62914560, "Qwen4 plane is 62 914 560 B (60.00 MiB): got " + std::to_string(plane));
    check(plane + size_t(30) * 24576 * 4 + 73728 * 4 == 66158592,
          "and plane + conv + PLE is the 66 158 592 B (63.09 MiB) the loader prints");

    // Now the disagreement. The RFC's geometry line is "24 slots, 16 rows per slot"; its memory line is
    // "24 slots ~ 23 MiB" and its amortised commit is "63.09 / 24 ~ 2.6 MiB per token". Both of those only
    // hold at ONE row per slot: 24 x 16 rows is 362 MiB, 5.7x the plane it replaces.
    const size_t row = q4.row_floats() * sizeof(float);
    check(row * 24 == 23777280, "24 rows is 22.7 MiB, which is the RFC's ~23 MiB: got " + std::to_string(row * 24));
    const size_t deep = row * 24 * 16;
    check(deep == 380436480, "24 slots x 16 rows is 362.8 MiB: got " + std::to_string(deep));
    std::printf("   24 rows = %zu MiB (RFC memory line, commit every 24 tokens)\n", mib(row * 24));
    std::printf("   24 x 16 rows = %zu MiB (RFC geometry line, %zux the 63.09 MiB plane it replaces)\n",
                mib(deep), deep / plane);
    check(deep > plane, "so the RFC's two lines cannot both be the design: 16 rows/slot costs more than the "
                        "state it was meant to replace");
    // The amend: a ring that keeps the RFC's memory and commit figures is 24 rows, i.e. one row per slot.
    // The code takes both as parameters, so whichever the RFC settles on is a constant.

    Geometry q38;
    q38.n_layers = 48;
    q38.n_kheads = 16;
    q38.n_vheads = 48;
    q38.head_k = 128;
    q38.head_v = 128;
    check(q38.valid(), "Qwen3.8 geometry is representable");
    // The RFC: 48 x (2048 + 2048 + 6144 + 48 + 48) x 4 B = 1.89 MiB per token.
    check(q38.row_floats() * sizeof(float) == 1984512,
          "Qwen3.8 row is 1 984 512 B (1.89 MiB): got " + std::to_string(q38.row_floats() * sizeof(float)));
    const size_t plane38 = q38.plane_floats() * sizeof(float);
    check(plane38 == 150994944, "Qwen3.8 plane is 150 994 944 B (144.00 MiB, the RFC's own figure): got " +
                                    std::to_string(plane38));
    std::printf("   %s\n   %s\n", kQwen4, kQwen38);
}

void block_equivalence() {
    std::printf("-- 2. 200 random verify cycles against the no-rollback reference\n");
    Geometry g;
    g.n_layers = 3;
    g.n_kheads = 2;
    g.n_vheads = 4;  // repetition 2, as in both real configs (NVH/NKH = 2)
    g.head_k = 4;
    g.head_v = 4;
    const size_t f = g.row_floats();
    // 3 slots x 2 rows = 6 rows of depth, so 4-candidate cycles wrap the ring many times inside the run.
    Ring ring(g, 3, 2);

    Rng rng;
    std::vector<float> start(g.plane_floats());
    for (float& x : start) x = rng.uniform(-1.0f, 1.0f);
    ring.reset(start);
    std::vector<float> ref = start;

    size_t cycles = 0, accepted_total = 0, rejections = 0, wraps = 0;
    uint64_t expected_total = 0;  // accepted rows are the only ones that survive a cycle
    uint64_t commits_seen = 0;
    std::vector<float> row(f);
    std::vector<std::vector<float>> cand_rows(size_t(4), std::vector<float>(f));
    for (int cycle = 0; cycle < 200; cycle++) {
        const int cand = 4;  // S+1: one accepted + three drafted
        const int accept = int(rng.next() % uint32_t(cand + 1));
        for (int c = 0; c < cand; c++) {
            for (size_t i = 0; i < 2 * g.n_kheads * g.head_k; i++) row[i] = rng.uniform(-2.0f, 2.0f);
            for (int l = 0; l < int(g.n_layers); l++) {
                const size_t off = size_t(l) * (2 * g.n_kheads * g.head_k + g.n_vheads * g.head_v + 2 * g.n_vheads);
                for (size_t i = 0; i < 2 * g.n_kheads * g.head_k; i++) row[off + i] = rng.uniform(-2.0f, 2.0f);
                for (size_t i = 0; i < g.n_vheads * g.head_v; i++)
                    row[off + 2 * g.n_kheads * g.head_k + i] = rng.uniform(-2.0f, 2.0f);
                for (size_t h = 0; h < g.n_vheads; h++) {
                    // Decay in (0,1] and a write strength in (0,1): the ranges the recurrence actually sees.
                    row[off + 2 * g.n_kheads * g.head_k + g.n_vheads * g.head_v + h] = rng.uniform(0.5f, 1.0f);
                    row[off + 2 * g.n_kheads * g.head_k + g.n_vheads * g.head_v + g.n_vheads + h] =
                        rng.uniform(0.0f, 1.0f);
                }
            }
            cand_rows[size_t(c)] = row;  // keep each candidate: the reference replays the accepted prefix
            ring.push(row.data());
            const uint64_t c2 = ring.committed_rows();
            if (c2 != commits_seen) { wraps += size_t(c2 - commits_seen); commits_seen = c2; }
        }
        // The reference is the run that never saw the rejected rows at all.
        for (int c = 0; c < accept; c++) ring.apply_row(ref.data(), cand_rows[size_t(c)].data());
        const size_t drop = size_t(cand - accept);
        const bool ok = ring.rewind(drop);
        check(ok, "a 4-candidate rewind is inside a 6-row ring (cycle " + std::to_string(cycle) + ")");
        if (!ok) return;
        const bool same = std::memcmp(ring.plane().data(), ref.data(), ref.size() * sizeof(float)) == 0;
        if (!same) {
            size_t first = 0;
            while (first < ref.size() && ring.plane()[first] == ref[first]) first++;
            check(false, "state is bit-identical after a partial accept (cycle " + std::to_string(cycle) +
                             ", accept " + std::to_string(accept) + ", first differing float " +
                             std::to_string(first) + ")");
            return;
        }
        expected_total += uint64_t(accept);
        if (ring.total_rows() != expected_total) {
            check(false, "row count after cycle " + std::to_string(cycle) + " is " +
                             std::to_string(ring.total_rows()) + ", expected " + std::to_string(expected_total));
            return;
        }
        cycles++;
        accepted_total += size_t(accept);
        rejections += drop;
    }
    check(cycles == 200, "200 cycles ran");
    check(rejections > 200, "the run exercised rejections, not just clean accepts: " + std::to_string(rejections));
    check(commits_seen > 200, "the ring wrapped, so the commit path is in the comparison: " +
                                  std::to_string(commits_seen) + " commits");
    std::printf("   200 cycles, %zu rows accepted, %zu rejected, %zu commits, %zu wraps\n", accepted_total,
                rejections, size_t(commits_seen), wraps);
}

void block_edges() {
    std::printf("-- 3. the edges a naive ring gets wrong\n");
    Geometry g;
    g.n_layers = 2;
    g.n_kheads = 1;
    g.n_vheads = 2;
    g.head_k = 3;
    g.head_v = 3;
    const size_t f = g.row_floats();
    Ring ring(g, 2, 2);  // 4 rows of depth

    Rng rng;
    std::vector<float> start(g.plane_floats(), 0.25f);
    ring.reset(start);
    std::vector<float> row(f, 0.5f);
    for (int i = 0; i < 3; i++) ring.push(row.data());
    check(ring.rollback_depth() == 3, "3 rows recorded, depth 3");
    check(ring.committed_rows() == 0, "nothing committed yet");

    // A rewind deeper than the record must refuse and leave the plane alone, because the alternative is
    // replaying from durable_ and silently landing somewhere the model never was.
    std::vector<float> before = ring.plane();
    check(!ring.rewind(4), "a 4-row rewind into a 3-row record refuses");
    check(!ring.can_rewind(4), "can_rewind agrees");
    check(ring.plane() == before, "a refused rewind does not move the plane");
    check(ring.total_rows() == 3, "a refused rewind does not change the bookkeeping");

    // Accepting everything: the state is where the eager path already is, and the ring must not move it.
    check(ring.rewind(0), "dropping nothing succeeds");
    check(ring.plane() == before, "and leaves the plane bit-identical");

    // The boundary: exactly the whole depth.
    std::vector<float> ref = start;
    check(ring.rewind(3), "a 3-row rewind of a 3-row record succeeds");
    check(std::memcmp(ring.plane().data(), ref.data(), ref.size() * sizeof(float)) == 0,
          "rewinding the whole record returns to the durable plane exactly");
    check(ring.rows_in_ring() == 0, "and empties the ring");
    check(ring.total_rows() == 0, "leaving no rows");

    // After a wrap the oldest slot is in durable_, so the depth is the ring's, not the sequence's.
    // A commit happens when a NEW slot is needed, not when the row count reaches the capacity, so the depth a
    // caller may rely on is "at least (slots-1)*rows+1, at most slots*rows" -- here 3..4 with 2 slots of 2.
    for (int i = 0; i < 3; i++) ring.push(row.data());
    check(ring.committed_rows() == 0 && ring.rollback_depth() == 3, "3 rows: depth 3, nothing committed");
    ring.push(row.data());
    check(ring.committed_rows() == 0 && ring.rollback_depth() == 4, "4 rows: both slots full, depth 4");
    ring.push(row.data());
    check(ring.committed_rows() == 2 && ring.rollback_depth() == 3,
          "5 rows: the oldest 2-row slot is committed, depth falls back to 3 (got committed " +
              std::to_string(ring.committed_rows()) + ", depth " + std::to_string(ring.rollback_depth()) + ")");
    check(!ring.rewind(4), "so a 4-row rewind is refused at this phase even though 5 rows were pushed");
    check(ring.rewind(3), "and 3 (the guaranteed depth) succeeds");
}

// Block 4 exists because blocks 2 and 3 compare the ring against itself: replay calls the same apply_row() the
// eager path calls, so a transcription error would be invisible. This block is an INDEPENDENT transcription of
// the production body (npu/forward/src/q4nx_forward.cpp, the `head_row` lambda at :3412-3443 -- the batched form
// the verify pass actually runs), written here from that source with its own loop order, its post-repetition
// q/k (the ring records one copy and expands), and its multiplication written the other way round. If the two
// agree bit-for-bit, the ring's recurrence is the engine's recurrence.
void batched_reference(std::vector<float>& plane, const std::vector<float>& row, const Geometry& g) {
    const size_t nk = g.n_kheads, nv = g.n_vheads, kd = g.head_k, vd = g.head_v;
    const size_t rep = nv / nk;  // the batch's q/k arrays are post-repetition, NVH x KHD; the ring keeps one copy
    for (size_t l = 0; l < g.n_layers; l++) {
        const size_t off = l * (2 * nk * kd + nv * vd + 2 * nv);
        const float* kl = row.data() + off + nk * kd;  // q occupies the row's first nk*kd floats
        const float* vl = row.data() + off + 2 * nk * kd;
        const float* gl = vl + nv * vd;
        const float* bl = gl + nv;
        float* pl = plane.data() + l * nv * kd * vd;
        for (size_t h = 0; h < nv; h++) {
            const size_t src = h / rep;
            float* sh = pl + h * kd * vd;
            const float eg = gl[h];
            const float beta = bl[h];
            std::vector<float> kvm(vd), delta(vd);
            for (size_t i = 0; i < kd * vd; i++) sh[i] = sh[i] * eg;
            for (size_t d = 0; d < vd; d++) kvm[d] = 0.0f;
            for (size_t d = 0; d < kd; d++) {
                const float k = kl[src * kd + d];
                const float* srow = sh + d * vd;
                for (size_t e = 0; e < vd; e++) kvm[e] += srow[e] * k;
            }
            for (size_t e = 0; e < vd; e++) delta[e] = (vl[h * vd + e] - kvm[e]) * beta;
            for (size_t d = 0; d < kd; d++) {
                const float k = kl[src * kd + d];
                float* srow = sh + d * vd;
                for (size_t e = 0; e < vd; e++) srow[e] += k * delta[e];
            }
        }
    }
}

void block_production_recurrence() {
    std::printf("-- 4. the ring's replay against an independent transcription of the batched verify body\n");
    Geometry g;
    g.n_layers = 2;
    g.n_kheads = 2;
    g.n_vheads = 4;
    g.head_k = 4;
    g.head_v = 4;
    const size_t f = g.row_floats();
    Ring ring(g, 4, 2);
    Rng rng;
    std::vector<float> start(g.plane_floats());
    for (float& x : start) x = rng.uniform(-1.0f, 1.0f);
    ring.reset(start);
    std::vector<std::vector<float>> pushed;  // kept, so the independent pass sees the same rows
    for (int t = 0; t < 40; t++) {
        std::vector<float> row(f);
        for (int l = 0; l < int(g.n_layers); l++) {
            const size_t off = size_t(l) * (2 * g.n_kheads * g.head_k + g.n_vheads * g.head_v + 2 * g.n_vheads);
            for (size_t i = 0; i < 2 * g.n_kheads * g.head_k; i++) row[off + i] = rng.uniform(-2.0f, 2.0f);
            for (size_t i = 0; i < g.n_vheads * g.head_v; i++)
                row[off + 2 * g.n_kheads * g.head_k + i] = rng.uniform(-2.0f, 2.0f);
            for (size_t h = 0; h < g.n_vheads; h++) {
                row[off + 2 * g.n_kheads * g.head_k + g.n_vheads * g.head_v + h] = rng.uniform(0.5f, 1.0f);
                row[off + 2 * g.n_kheads * g.head_k + g.n_vheads * g.head_v + g.n_vheads + h] =
                    rng.uniform(0.0f, 1.0f);
            }
        }
        ring.push(row.data());
        pushed.push_back(row);
    }
    std::vector<float> independent = start;
    for (const std::vector<float>& row : pushed) batched_reference(independent, row, g);
    size_t first = 0, ndiff = 0;
    for (size_t i = 0; i < independent.size(); i++)
        if (ring.plane()[i] != independent[i]) { if (!ndiff) first = i; ndiff++; }
    if (ndiff) std::printf("   first diff at %zu (layer %zu, head %zu): ring %.9g vs batched %.9g, %zu of %zu differ\n",
                           first, first / (g.n_vheads * g.head_k * g.head_v),
                           (first % (g.n_vheads * g.head_k * g.head_v)) / (g.head_k * g.head_v),
                           ring.plane()[first], independent[first], ndiff, independent.size());
    check(ndiff == 0, "40 rows through the ring equal the batched verify body bit-for-bit");
}


// Optional, off by default: the RFC's step 1 ("read the existing log ... the copy time per cycle is the baseline the
// ring must beat. This can be done on the CPU build, no profiler needed") at Qwen4's real geometry. It is a bench,
// not a check -- GDN_RING_BENCH=1 selects it and no assertion is made, because the number depends on the host.
void block_bench() {
    Geometry g;
    g.n_layers = 30;
    g.n_kheads = 16;
    g.n_vheads = 32;
    g.head_k = 128;
    g.head_v = 128;
    Ring ring(g, 24, 1);  // one row per slot: the RFC's memory line (24 rows ~ 23 MiB)
    std::vector<float> plane(g.plane_floats());
    for (size_t i = 0; i < plane.size(); i++) plane[i] = float(i % 251) * 0.001f;
    ring.reset(plane);
    std::vector<float> row(g.row_floats());
    for (size_t i = 0; i < row.size(); i++) row[i] = float(i % 97) * 0.01f;

    const size_t plane_bytes = plane.size() * sizeof(float);
    const size_t row_bytes = row.size() * sizeof(float);
    std::vector<float> dst(plane.size());

    using clk = std::chrono::steady_clock;
    // Without this the copies are dead stores and the timer measures nothing: the first run printed 0.000 ms for a
    // 60 MiB memcpy, which is the tell that the compiler had removed it.
    auto touch = [](std::vector<float>& v) {
        asm volatile("" ::"r"(v.data()) : "memory");
    };
    // The checkpoint path per verify cycle: one state-payload write, and a read back on a partial accept.
    auto t0 = clk::now();
    for (int r = 0; r < 20; r++) { std::memcpy(dst.data(), plane.data(), plane_bytes); touch(dst); }
    auto t1 = clk::now();
    for (int r = 0; r < 20; r++) { std::memcpy(dst.data(), plane.data(), plane_bytes); touch(dst); }
    auto t2 = clk::now();
    // The ring path per cycle: replay the accepted rows (3 of them), plus the commit amortised over 24 tokens.
    for (int r = 0; r < 3; r++) ring.apply_row(plane.data(), row.data());
    auto t3 = clk::now();
    for (int r = 0; r < 20; r++) { std::memcpy(dst.data(), plane.data(), plane_bytes); touch(dst); }
    auto t4 = clk::now();
    (void)t4;
    const double write_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 20.0;
    const double read_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / 20.0;
    const double replay_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / 3.0;
    std::printf("   plane %.2f MiB, row %.2f MiB (Qwen4-35B-A3B, 30 recurrent layers)\n",
                double(plane_bytes) / (1024.0 * 1024.0), double(row_bytes) / (1024.0 * 1024.0));
    std::printf("   checkpoint per cycle: %.3f ms write + %.3f ms read = %.3f ms\n", write_ms, read_ms,
                write_ms + read_ms);
    std::printf("   ring replay per accepted row: %.3f ms; 3 rows = %.3f ms + commit %.3f ms/token\n",
                replay_ms, 3 * replay_ms, write_ms / 24.0);
    std::printf("   ring total per cycle (3 accepted + 4 rows of amortised commit): %.3f ms\n",
                3 * replay_ms + (4.0 / 24.0) * write_ms);
}

}  // namespace

int main() {
    block_rfc_arithmetic();
    block_equivalence();
    block_edges();
    block_production_recurrence();
    if (std::getenv("GDN_RING_BENCH")) block_bench();
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
