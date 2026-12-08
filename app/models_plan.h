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
// models_plan.h - what goes on the stick, and whether it fits (engine#3868, part 2).
//
// The picker already reads sizes and licences out of one snapshot (tools/model_picker_tsv.py). What was missing is
// the arithmetic and the refusals, in one place the console and `1bit` agree on:
//
//   reserve  the larger of 16 GiB or 25 % of the data partition, kept for KV/cache/logs (owner's call on #3868,
//            2026-12-05, decision 3). Models fill the rest.
//   room     data - already on the machine - reserve, never below zero.
//   default  the gate-pass entries that fit, in registry order: what a person who presses Enter gets. UNTESTED is
//            opt-in and never a default; an entry whose licence was not accepted is skipped with that reason.
//   refuses  an entry the caller asked for that cannot go in says why, and the plan is not produced for it.
//   explains an entry that is not selected without being refused says why instead of vanishing ("does not fit").
//
// Pure: no filesystem, no network, no clock. The caller measures the partition (statvfs in app/serve.cpp) and reads
// the accepted licences once (licence_accepted_keys), then passes both in, so every rule below is unit-tested without
// a machine - and a default plan does not re-read the store per entry.
#ifndef ONEBIT_MODELS_PLAN_H
#define ONEBIT_MODELS_PLAN_H

#include <algorithm>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "loom_community.h"

namespace onebit::loom {

constexpr uint64_t kMiB = 1024ull * 1024ull;
constexpr uint64_t kPlanReserveFloorMb = 16ull * 1024ull;  // 16 GiB

inline uint64_t bytes_to_mb(uint64_t bytes) { return (bytes + kMiB - 1) / kMiB; }

// A fixed floor plus a proportion, not a flat percentage: a 200 GiB partition keeps 50 GiB for KV/cache/logs, a
// 20 GiB one keeps the 16 GiB floor.
// A MiB count off a command line: digits only, so "-5" is not 1.8e19 MB (everything fits) and "204800x" is not 204800.
inline bool plan_parse_mb(const std::string& text, uint64_t& out) {
    if (text.empty()) return false;
    uint64_t v = 0;
    for (const char c : text) {
        if (c < '0' || c > '9') return false;
        if (v > (UINT64_MAX - uint64_t(c - '0')) / 10) return false;
        v = v * 10 + uint64_t(c - '0');
    }
    out = v;
    return true;
}

inline uint64_t plan_reserve_mb(uint64_t data_mb) {
    const uint64_t quarter = data_mb / 4;
    return quarter > kPlanReserveFloorMb ? quarter : kPlanReserveFloorMb;
}

struct PlanRow {
    std::string id;
    std::string name;  // last path component: what a fetched card is called under /data/models
    uint64_t bytes = 0;
    uint64_t mb = 0;
    std::string gate;  // gated | UNTESTED | gate-fail
    std::string licence;
    bool asked = false;      // the caller named it (--select), so a refusal is the plan's refusal
    bool selected = false;
    bool by_default = false;  // part of the set a person who presses Enter gets
    std::string refused;      // asked for, and cannot go in: why (the plan is not produced)
    std::string why_not;      // not selected and not refused: why, instead of vanishing
};

struct ModelPlan {
    uint64_t data_mb = 0, used_mb = 0, reserve_mb = 0, room_mb = 0;
    uint64_t selected_mb = 0;
    // fits means "produced a plan that puts something on the stick": a partition that is all reserve selects
    // nothing, and that is not a fit, it is the case the caller has to act on (grow the partition).
    bool fits = false;
    uint64_t min_default_mb = 0;  // smallest gate-pass entry: what to say when the room is smaller than all of them
    std::vector<PlanRow> rows;

    bool explicit_set = false;
    size_t refused() const {
        size_t n = 0;
        for (const auto& r : rows) n += r.refused.empty() ? 0 : 1;
        return n;
    }
    size_t selected() const {
        size_t n = 0;
        for (const auto& r : rows) n += r.selected ? 1 : 0;
        return n;
    }
    const PlanRow* find(const std::string& id) const {
        for (const auto& r : rows)
            if (r.id == id) return &r;
        return nullptr;
    }
    json to_json() const {
        json rows_j = json::array();
        for (const auto& r : rows)
            rows_j.push_back(json{{"id", r.id},
                                  {"name", r.name},
                                  {"bytes", r.bytes},
                                  {"mb", r.mb},
                                  {"gate", r.gate},
                                  {"licence", r.licence},
                                  {"asked", r.asked},
                                  {"selected", r.selected},
                                  {"default", r.by_default},
                                  {"refused", r.refused},
                                  {"why_not", r.why_not}});
        return json{{"data_mb", data_mb},
                    {"used_mb", used_mb},
                    {"reserve_mb", reserve_mb},
                    {"room_mb", room_mb},
                    {"selected_mb", selected_mb},
                    {"selected", selected()},
                    {"refused", refused()},
                    {"fits", fits},
                    {"min_default_mb", min_default_mb},
                    {"rows", rows_j}};
    }
};

inline std::string plan_gate_label(const std::string& gate) {
    if (gate == "gate-pass") return "gated";
    if (gate == "gate-fail") return "gate-fail";
    return "UNTESTED";
}

inline std::string plan_name(const std::string& id) {
    const size_t slash = id.rfind('/');
    return slash == std::string::npos ? id : id.substr(slash + 1);
}

// Why `e` may not be put on this machine, empty when it may. `allow_untested` is the explicit opt-in; a licence that
// was never accepted is a refusal with that reason (`1bit models accept-licence <licence|OWNER/REPO>`). `accepted` is
// `licence_accepted_keys(store)` - the store is read once, not once per entry.
inline std::string plan_refusal(const CommunityEntry& e, const std::set<std::string>& accepted, bool allow_untested) {
    if (e.gate == "gate-fail") return "the gate failed on this card: not offered";
    if (e.gate != "gate-pass" && !allow_untested)
        return "UNTESTED: opt in with --allow-untested (or pick it in the console, where it is labelled)";
    const std::string key = licence_key(e);
    if (!key.empty() && accepted.count(key) == 0)
        return "licence not accepted: 1bit models accept-licence " + key;
    return std::string();
}

// plan_models: the rows the caller asked for when `select` is non-empty, else the whole registry with the default set
// selected. The room arithmetic is filled in every case, and min_default_mb says why an empty selection is empty.
inline ModelPlan plan_models(const LoomCommunity& reg, const std::set<std::string>& accepted,
                             const std::vector<std::string>& select, bool allow_untested, uint64_t data_mb,
                             uint64_t used_mb) {
    ModelPlan p;
    p.data_mb = data_mb;
    p.used_mb = used_mb;
    p.reserve_mb = plan_reserve_mb(data_mb);
    const uint64_t taken = used_mb + p.reserve_mb;
    p.room_mb = data_mb > taken ? data_mb - taken : 0;
    p.explicit_set = !select.empty();

    const auto fill = [](PlanRow& r, const CommunityEntry& e) {
        r.id = e.id;
        r.name = plan_name(e.id);
        r.bytes = e.bytes;
        r.mb = bytes_to_mb(e.bytes);
        r.gate = plan_gate_label(e.gate);
        r.licence = licence_label(e);
    };

    for (const auto& e : reg.entries) {
        const bool asked = p.explicit_set ? std::find(select.begin(), select.end(), e.id) != select.end() : false;
        if (p.explicit_set && !asked) continue;
        PlanRow r;
        fill(r, e);
        r.asked = asked;
        const std::string refusal = plan_refusal(e, accepted, allow_untested);
        if (asked) {
            // an entry the caller named: a refusal is the plan's refusal
            if (!refusal.empty()) {
                r.refused = refusal;
                p.rows.push_back(std::move(r));
                continue;
            }
            if (p.selected_mb + r.mb > p.room_mb) {
                r.refused = "does not fit: needs " + std::to_string(r.mb) + " MB, room is " + std::to_string(p.room_mb) +
                            " MB";
                p.rows.push_back(std::move(r));
                continue;
            }
            r.selected = true;
            p.selected_mb += r.mb;
            p.rows.push_back(std::move(r));
            continue;
        }
        // the default set: gate-pass, licence accepted, while it fits - in registry order
        if (!refusal.empty()) {
            r.why_not = refusal;
            p.rows.push_back(std::move(r));
            continue;
        }
        if (p.min_default_mb == 0 || r.mb < p.min_default_mb) p.min_default_mb = r.mb;
        if (e.gate != "gate-pass") {
            r.why_not = "not a default: this release's gate has not passed it";
            p.rows.push_back(std::move(r));
            continue;
        }
        if (p.selected_mb + r.mb > p.room_mb) {
            r.why_not = "does not fit";
            p.rows.push_back(std::move(r));
            continue;
        }
        r.selected = true;
        r.by_default = true;
        p.selected_mb += r.mb;
        p.rows.push_back(std::move(r));
    }

    if (p.explicit_set) {
        // every named id must exist: a typo is a refusal, not a silently shorter plan
        for (const auto& want : select) {
            if (p.find(want)) continue;
            PlanRow r;
            r.id = want;
            r.name = plan_name(want);
            r.asked = true;
            r.refused = "not in this release's model list (the registry does not carry it)";
            p.rows.push_back(std::move(r));
        }
    }

    p.fits = p.refused() == 0 && p.selected() > 0 && p.selected_mb <= p.room_mb;
    return p;
}

}  // namespace onebit::loom

#endif  // ONEBIT_MODELS_PLAN_H
