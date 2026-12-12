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
// q4nx_gdn_ring.h -- the lazy GDN rollback ring (RFC engine#4056, docs/rfc/4042-lazy-gdn-rollback-ring.md),
// kept in isolation so the CPU equivalence proof runs without a device (tests/q4nx_gdn_ring_test.cpp).
//
// Speculative decoding rewinds the recurrent (delta-net) state when drafted tokens are rejected. The engine's
// answer today is a state *checkpoint* before every draft round: a 63.09 MiB payload write per cycle for
// Qwen4-35B-A3B, then a read plus a re-prefill of the accepted tokens when a draft is rejected. The RFC's
// alternative is to keep the *rows the recurrence consumed* instead of the state it produced, and to replay
// them: 0.94 MiB per token, 24 slots of 16 rows.
//
// What a rewind needs, and what this file provides:
//
//   durable_   the plane as of the last commit. Advancing it costs one O(state) pass, and it happens once per
//              slot (16 rows), which is the amortisation the RFC's 3.6 MiB/token figure counts.
//   ring_      the rows since that commit, as (slot, rows, first_row) slots. Every row is applied to plane_ as
//              it is pushed, so the forward pass is unchanged; recording is what the ring adds.
//   plane_     the live plane. A rewind drops the rejected rows by rebuilding it from durable_ and replaying
//              the rows that survive -- same inputs, same order, same arithmetic as the eager path, so the
//              result is bit-identical, not merely close (the test asserts memcmp, not an epsilon).
//
// A row records what the recurrence *consumed*, which is why replay cannot drift:
//
//   q, k   kheads*head_k floats, before the value-head repetition. Recording the repeated copy instead would
//          double them for nothing: the repeat is a copy, so the expansion at replay time is exact.
//   v      vheads*head_v.
//   eg     the decay per value head, `expf(ssm_a[h] * softplus(ah[h] + dt[h]))` as computed. Recording the
//          pre-activation inputs instead would make replay depend on softplus/expf reproducing on another
//          platform; recording the consumed float cannot.
//   beta   the write strength per value head, `1/(1+expf(-bh[h]))`, for the same reason.
//
// Not provided, deliberately: the replay does not recompute the rows' *outputs*. After a partial accept the
// accepted tokens' outputs were produced while the plane held the correct state for them, so they are already
// valid; only the rejected rows' outputs are garbage, and they are discarded. The state is the whole of what a
// rewind has to restore.
#ifndef Q4NX_GDN_RING_H
#define Q4NX_GDN_RING_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace q4nx_gdn {

// The RFC borrows this geometry from the Loom route's GDN chain (kGdnChainSlots = 24, rows = 16) and says it
// is borrowed, not derived here. Keeping them as constants makes the borrow checkable in one place.
inline constexpr size_t kSlots = 24;
inline constexpr size_t kRowsPerSlot = 16;

struct Geometry {
    size_t n_layers = 0;   // recurrent layers that carry a plane
    size_t n_kheads = 0;   // q/k heads as projected
    size_t n_vheads = 0;   // value heads; the recurrence runs once per value head
    size_t head_k = 0;
    size_t head_v = 0;

    size_t plane_floats() const { return n_layers * n_vheads * head_k * head_v; }
    size_t row_floats() const {
        return n_layers * (2 * n_kheads * head_k + n_vheads * head_v + 2 * n_vheads);
    }
    bool valid() const {
        return n_layers > 0 && n_vheads > 0 && head_k > 0 && head_v > 0 && n_kheads > 0 &&
               n_vheads % n_kheads == 0;
    }
};

// One slot of the ring: where it sits, how many rows it holds, and the absolute token index of its first row.
// This is the (slot, rows, first_row) triple the RFC names; `first_row` is what makes a rewind distance
// meaningful without walking the ring.
struct SlotInfo {
    uint32_t slot = 0;
    uint32_t rows = 0;
    uint64_t first_row = 0;
};

class Ring {
public:
    // `slots` and `rows_per_slot` default to the RFC's 24 x 16; the test shrinks both so that a ring wrap is
    // reachable inside a 200-pattern run.
    explicit Ring(Geometry g, size_t slots = kSlots, size_t rows_per_slot = kRowsPerSlot)
        : g_(g), slots_max_(slots ? slots : 1), rows_per_slot_(rows_per_slot ? rows_per_slot : 1) {
        plane_.assign(g_.plane_floats(), 0.0f);
        durable_.assign(g_.plane_floats(), 0.0f);
    }

    const Geometry& geometry() const { return g_; }
    size_t row_floats() const { return g_.row_floats(); }
    size_t plane_floats() const { return g_.plane_floats(); }
    size_t slot_capacity_rows() const { return slots_max_ * rows_per_slot_; }

    // Start from a plane with no rollback history (a fresh sequence or a restored checkpoint).
    void reset(const std::vector<float>& plane) {
        plane_ = plane;
        durable_ = plane;
        ring_.clear();
        total_rows_ = 0;
    }

    // Apply one token's rows to the live plane and record them. When the ring is full the oldest slot is
    // committed, which is the O(state) pass the RFC amortises over `rows_per_slot` tokens.
    void push(const float* row) {
        apply_row(plane_.data(), row);
        const size_t f = g_.row_floats();
        if (ring_.empty() || ring_.back().info.rows == rows_per_slot_) {
            if (ring_.size() == slots_max_) commit_oldest();
            Slot s;
            s.info.slot = uint32_t(ring_.empty() ? 0 : (ring_.back().info.slot + 1) % slots_max_);
            s.info.rows = 0;
            s.info.first_row = total_rows_;
            s.data.resize(f * rows_per_slot_);
            ring_.push_back(std::move(s));
        }
        Slot& back = ring_.back();
        std::memcpy(back.data.data() + size_t(back.info.rows) * f, row, f * sizeof(float));
        back.info.rows++;
        total_rows_++;
    }

    // How far a rewind can reach: the rows still held by the ring. Older states are only in durable_, so a
    // deeper rewind must fall back to the checkpoint path rather than guess.
    size_t rollback_depth() const { return rows_in_ring(); }

    bool can_rewind(size_t rows_to_drop) const { return rows_to_drop <= rows_in_ring(); }

    // Drop the last `rows_to_drop` rows: rebuild the live plane from durable_ and replay what survives.
    // Returns false (and changes nothing) when the rewind reaches past the ring.
    bool rewind(size_t rows_to_drop) {
        if (!can_rewind(rows_to_drop)) return false;
        const uint64_t kept = total_rows_ - rows_to_drop;
        plane_ = durable_;
        uint64_t seen = committed_rows();
        for (Slot& s : ring_) {
            for (uint32_t r = 0; r < s.info.rows; r++) {
                if (seen < kept) apply_row(plane_.data(), s.data.data() + size_t(r) * g_.row_floats());
                seen++;
            }
        }
        trim_to(kept);
        return true;
    }

    const std::vector<float>& plane() const { return plane_; }
    const std::vector<float>& durable() const { return durable_; }
    uint64_t total_rows() const { return total_rows_; }
    uint64_t committed_rows() const { return total_rows_ - rows_in_ring(); }
    size_t rows_in_ring() const {
        size_t n = 0;
        for (const Slot& s : ring_) n += s.info.rows;
        return n;
    }
    // Oldest first, which is the order a rewind replays.
    std::vector<SlotInfo> slots() const {
        std::vector<SlotInfo> out;
        out.reserve(ring_.size());
        for (const Slot& s : ring_) out.push_back(s.info);
        return out;
    }

    // The recurrence the forward pass runs for one token, applied to a plane. Public because the test drives
    // it as the eager reference: the same function both paths use is what makes the comparison bit-exact.
    void apply_row(float* plane, const float* row) const {
        const size_t nk = g_.n_kheads, nv = g_.n_vheads, kd = g_.head_k, vd = g_.head_v;
        const size_t rep = nv / nk;
        const float* q = row;                       // nk*kd
        // beta follows eg in the row; it is read as bl[h] below.
        std::vector<float> kh(kd), kvp(vd);  // kh is indexed by key dim, kvp by value dim
        for (size_t l = 0; l < g_.n_layers; l++) {
            const size_t row_off = l * (2 * nk * kd + nv * vd + 2 * nv);
            const float* ql = row + row_off;
            const float* kl = ql + nk * kd;
            const float* vl = kl + nk * kd;
            const float* gl = vl + nv * vd;
            const float* bl = gl + nv;
            float* pl = plane + l * nv * kd * vd;
            for (size_t h = 0; h < nv; h++) {
                const size_t src = h / rep;
                float* sh = pl + h * kd * vd;
                for (size_t d = 0; d < kd; d++) kh[d] = kl[src * kd + d];
                for (size_t i = 0; i < kd * vd; i++) sh[i] *= gl[h];
                for (size_t d = 0; d < vd; d++) kvp[d] = 0.0f;
                for (size_t d = 0; d < kd; d++) {
                    const float kk = kh[d];
                    const float* srow = sh + d * vd;
                    for (size_t e = 0; e < vd; e++) kvp[e] += kk * srow[e];
                }
                for (size_t e = 0; e < vd; e++) kvp[e] = (vl[h * vd + e] - kvp[e]) * bl[h];
                for (size_t d = 0; d < kd; d++) {
                    const float kk = kh[d];
                    float* srow = sh + d * vd;
                    for (size_t e = 0; e < vd; e++) srow[e] += kk * kvp[e];
                }
            }
        }
        (void)q;  // the query only produces the row's output, which a rewind does not need
    }

private:
    struct Slot {
        SlotInfo info;
        std::vector<float> data;  // rows_per_slot_ * row_floats, rows packed from 0
    };

    void commit_oldest() {
        if (ring_.empty()) return;
        const Slot& s = ring_.front();
        const size_t f = g_.row_floats();
        for (uint32_t r = 0; r < s.info.rows; r++) apply_row(durable_.data(), s.data.data() + size_t(r) * f);
        ring_.erase(ring_.begin());
    }

    // Keep exactly `kept` rows: drop rows past it, and drop slots that are entirely past it.
    void trim_to(uint64_t kept) {
        uint64_t seen = committed_rows();
        size_t keep_slots = ring_.size();
        for (size_t i = 0; i < ring_.size(); i++) {
            const uint64_t end = seen + ring_[i].info.rows;
            if (kept <= seen) { keep_slots = i; break; }
            if (kept < end) ring_[i].info.rows = uint32_t(kept - seen);
            seen = end;
        }
        ring_.resize(keep_slots);
        total_rows_ = kept;
    }

    Geometry g_;
    size_t slots_max_;
    size_t rows_per_slot_;
    std::vector<float> plane_;
    std::vector<float> durable_;
    std::vector<Slot> ring_;
    uint64_t total_rows_ = 0;
};

}  // namespace q4nx_gdn

#endif  // Q4NX_GDN_RING_H
