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
// The model plan's pure parts (app/models_plan.h, engine#3868 part 2): the reserve, the room, the default set, and
// every refusal. No machine, no registry file, no partition: the entries below are built by hand and the numbers are
// passed in, which is the whole point of keeping the arithmetic out of app/serve.cpp.
#include "models_plan.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(const std::string& what, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) failures++;
}

constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;  // bytes

onebit::loom::CommunityEntry entry(const std::string& id, const std::string& gate, uint64_t bytes,
                                   const std::string& licence_weights, bool licence_flag) {
    onebit::loom::CommunityEntry e;
    e.id = id;
    e.revision = std::string(40, 'a');
    e.preset = "preset";
    e.gate = gate;
    e.ck_repo = id;
    e.ck_file = "model.q4nx";
    e.sha256 = std::string(64, 'b');
    e.size = 1;
    e.lock.push_back({"model.q4nx", std::string(64, 'b'), 1});
    e.bytes = bytes;
    e.licence_card = "mit";
    e.licence_weights = licence_weights;
    e.licence_flag = licence_flag;
    return e;
}

}  // namespace

int main() {
    using onebit::loom::bytes_to_mb;
    using onebit::loom::ModelPlan;
    using onebit::loom::licence_accepted_keys;
    using onebit::loom::plan_models;
    using onebit::loom::plan_parse_mb;
    using onebit::loom::plan_refusal;
    using onebit::loom::plan_reserve_mb;

    const std::set<std::string> no_store;  // no accepted licences

    {  // the reserve is a floor plus a proportion (owner's call on #3868, decision 3), never a flat percentage
        check("an 8 GiB partition keeps the 16 GiB floor, not 2 GiB", plan_reserve_mb(8 * 1024) == 16 * 1024);
        check("a 16 GiB partition keeps 16 GiB", plan_reserve_mb(16 * 1024) == 16 * 1024);
        check("a 64 GiB partition keeps a quarter (16 GiB)", plan_reserve_mb(64 * 1024) == 16 * 1024);
        check("a 4 GiB partition still keeps the floor", plan_reserve_mb(4 * 1024) == 16 * 1024);
        check("a 200 GiB partition keeps a quarter (50 GiB)", plan_reserve_mb(200 * 1024) == 50 * 1024);
        check("a 0 MB partition does not divide by nothing", plan_reserve_mb(0) == 16 * 1024);
    }
    {  // sizes are rounded UP: a model of 1 byte still costs a megabyte of partition
        check("1 byte rounds up to 1 MB", bytes_to_mb(1) == 1);
        check("exactly 1 MiB is 1 MB", bytes_to_mb(1024 * 1024) == 1);
        check("1 MiB + 1 byte is 2 MB", bytes_to_mb(1024 * 1024 + 1) == 2);
        check("none is none", bytes_to_mb(0) == 0);
        check("a 1 GiB card is 1024 MB", bytes_to_mb(GiB) == 1024);
    }

    onebit::loom::LoomCommunity reg;
    reg.entries.push_back(entry("1bit-MONSTER/small-loom", "gate-pass", 1 * GiB, "mit", false));
    reg.entries.push_back(entry("1bit-MONSTER/untested-loom", "untested", 1 * GiB, "mit", false));
    reg.entries.push_back(entry("1bit-MONSTER/failed-loom", "gate-fail", 1 * GiB, "mit", false));
    reg.entries.push_back(entry("1bit-MONSTER/licensed-loom", "gate-pass", 1 * GiB, "gemma", true));
    reg.entries.push_back(entry("1bit-MONSTER/huge-loom", "gate-pass", 100 * GiB, "mit", false));

    {  // the default set: gate-pass, licence accepted, in registry order, while it fits
        ModelPlan p = plan_models(reg, no_store, {}, false, /*data*/ 40 * 1024, /*used*/ 0);
        check("room is data - used - reserve (40 GiB - 0 - the 16 GiB floor)", p.room_mb == 40960 - 16384);
        check("the first gate-pass entry is a default", p.find("1bit-MONSTER/small-loom")->selected &&
                                                            p.find("1bit-MONSTER/small-loom")->by_default);
        check("UNTESTED is listed but never a default", !p.find("1bit-MONSTER/untested-loom")->selected &&
                                                           !p.find("1bit-MONSTER/untested-loom")->why_not.empty());
        check("a gate-fail entry is not offered", !p.find("1bit-MONSTER/failed-loom")->selected &&
                                                     p.find("1bit-MONSTER/failed-loom")->why_not.find("gate failed") !=
                                                         std::string::npos);
        check("a licence that was not accepted is skipped with that reason",
              !p.find("1bit-MONSTER/licensed-loom")->selected &&
                  p.find("1bit-MONSTER/licensed-loom")->why_not.find("licence not accepted: 1bit models accept-licence gemma") !=
                      std::string::npos);
        check("an entry too big for the room says so instead of vanishing",
              !p.find("1bit-MONSTER/huge-loom")->selected &&
                  p.find("1bit-MONSTER/huge-loom")->why_not == "does not fit");
        check("the default plan fits and counts one model", p.fits && p.selected() == 1 && p.selected_mb == 1024);
        check("nothing was refused: the caller asked for nothing", p.refused() == 0);
    }
    {  // a MiB count off the command line: digits only
        uint64_t mb = 7;
        check("a plain count is accepted", plan_parse_mb("204800", mb) && mb == 204800);
        check("zero is a legal count (an empty stick)", plan_parse_mb("0", mb) && mb == 0);
        check("an empty string is a usage error", !plan_parse_mb("", mb));
        check("a negative count is a usage error, not 1.8e19 MB", !plan_parse_mb("-5", mb));
        check("trailing text is a usage error, not a truncated number", !plan_parse_mb("204800x", mb));
        check("overflow is a usage error", !plan_parse_mb("99999999999999999999999", mb));
    }
    {  // on a big partition the reserve is a quarter, not the floor (200 GiB keeps 50 GiB)
        ModelPlan p = plan_models(reg, no_store, {}, false, /*data*/ 200 * 1024, /*used*/ 0);
        check("a 200 GiB partition reserves 50 GiB", p.reserve_mb == 50 * 1024);
        check("...leaving 150 GiB of room", p.room_mb == 150 * 1024);
        check("...so the 100 GiB gated card is a default too", p.find("1bit-MONSTER/huge-loom")->selected);
        check("...and the plan fits", p.fits && p.selected() == 2 && p.selected_mb == 101 * 1024);
    }
    {  // a partition smaller than the reserve has no room and no negative numbers
        ModelPlan p = plan_models(reg, no_store, {}, false, /*data*/ 8 * 1024, /*used*/ 0);
        check("room is 0, not negative, when the reserve eats the partition", p.room_mb == 0);
        check("no default fits, so no default is selected", p.selected() == 0);
        check("...and an empty plan is NOT a fit: nothing on the stick is not a plan", !p.fits && p.refused() == 0);
        check("...the smallest gated card is what to quote at the caller", p.min_default_mb == 1024);
        check("used more than data still gives room 0", plan_models(reg, no_store, {}, false, 100, 500).room_mb == 0);
        check("an empty registry is an empty plan, and not a fit", [&] {
            onebit::loom::LoomCommunity empty;
            const ModelPlan e = plan_models(empty, no_store, {}, false, 40 * 1024, 0);
            return e.rows.empty() && !e.fits && e.selected() == 0 && e.min_default_mb == 0;
        }());
    }

    {  // --select: what the caller names is either in the plan or refused with the reason
        ModelPlan p = plan_models(reg, no_store, {"1bit-MONSTER/untested-loom"}, false, 40 * 1024, 0);
        check("an untested entry cannot be selected without the opt-in",
              !p.find("1bit-MONSTER/untested-loom")->selected &&
                  p.find("1bit-MONSTER/untested-loom")->refused.find("--allow-untested") != std::string::npos);
        check("...and that refusal means the plan is not produced", !p.fits && p.refused() == 1);
        ModelPlan opt = plan_models(reg, no_store, {"1bit-MONSTER/untested-loom"}, true, 40 * 1024, 0);
        check("with --allow-untested it is selected", opt.find("1bit-MONSTER/untested-loom")->selected && opt.fits);
        check("...and it is not marked as a default", !opt.find("1bit-MONSTER/untested-loom")->by_default);

        ModelPlan typo = plan_models(reg, no_store, {"1bit-MONSTER/no-such-card"}, false, 40 * 1024, 0);
        check("an id the registry does not carry is refused, not silently dropped",
              typo.refused() == 1 && typo.find("1bit-MONSTER/no-such-card")->refused.find("not in this release") !=
                                         std::string::npos);

        ModelPlan fail = plan_models(reg, no_store, {"1bit-MONSTER/failed-loom"}, true, 40 * 1024, 0);
        check("the opt-in does not resurrect a failed gate",
              fail.find("1bit-MONSTER/failed-loom")->refused.find("gate failed") != std::string::npos);

        ModelPlan lic = plan_models(reg, no_store, {"1bit-MONSTER/licensed-loom"}, false, 40 * 1024, 0);
        check("a licence that was never accepted is refused with the command that fixes it",
              lic.find("1bit-MONSTER/licensed-loom")->refused ==
                  "licence not accepted: 1bit models accept-licence gemma");

        ModelPlan big = plan_models(reg, no_store, {"1bit-MONSTER/huge-loom"}, false, 40 * 1024, 0);
        check("an entry that does not fit is refused with the numbers",
              big.find("1bit-MONSTER/huge-loom")->refused.find("does not fit: needs 102400 MB, room is 24576 MB") !=
                  std::string::npos);
        check("...and a refused select means the plan is not produced", !big.fits && big.refused() == 1);
    }
    {  // the accepted-licence store is what flips a licence refusal, and it is the same store `list` reads
        const std::string store = "models_plan_test_store.json";  // cwd is the build dir
        std::remove(store.c_str());
        check("with an empty store the licence needs accepting",
              plan_refusal(reg.entries[3], licence_accepted_keys(store), false).find("licence not accepted") !=
                  std::string::npos);
        {
            std::ofstream out(store);
            out << R"({"accepted":{"gemma":{"at":"2026-12-07T00:00:00Z","label":"gemma"}}})";
        }
        check("once accepted, the same entry is selectable",
              plan_refusal(reg.entries[3], licence_accepted_keys(store), false).empty());
        ModelPlan p = plan_models(reg, licence_accepted_keys(store), {"1bit-MONSTER/licensed-loom"}, false, 40 * 1024, 0);
        check("...and the default set now includes it", p.fits && p.selected() == 1);
        std::remove(store.c_str());
    }
    {  // the JSON the console and the TUI render
        ModelPlan p = plan_models(reg, no_store, {"1bit-MONSTER/small-loom"}, false, 40 * 1024, 1024);
        const nlohmann::json j = p.to_json();
        check("json carries the arithmetic", j.contains("data_mb") && j.contains("reserve_mb") && j.contains("room_mb") &&
                                                 j.contains("selected_mb") && j.contains("fits") &&
                                                 j.contains("min_default_mb") && !j.contains("shortfall_mb"));
        check("json carries one row per entry asked for", j["rows"].size() == 1);
        check("json rows say selected and licence", j["rows"][0]["selected"] == true &&
                                                        j["rows"][0]["licence"].get<std::string>().find("mit") == 0);
        check("used counts against the room", p.room_mb == 40960 - 1024 - 16384);
    }

    std::printf("%s %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
