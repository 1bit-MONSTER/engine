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
// engine#3848 item 3, step 3a: `npu/q4nx_names.cpp` must answer exactly what
// `tools/gguf_to_q4nx.py hf_name()` answers -- the name, or the refusal and its message.
//
// The gate is that function's own output: tests/golden/q4nx_names/names.tsv, made by
// tests/golden/q4nx_names/make_golden.py. 174 rows: every LAYER/TOP/MOE key at four layer indices
// and two suffixes (the names a real Qwen3/Qwen3MoE file carries), plus the 13 shapes that must be
// refused. A wrong-but-plausible map is the failure mode this row exists for: a renamed tensor
// repacks cleanly and then loads the wrong weight under the right name.
//
// `part_of`/`is_router` are the planner's helpers (the next step), so they are pinned here on the
// names the map accepts. `part_of("blk.0.ssm_a")` is deliberately NOT in the golden: the Python's
// `part_of` raises IndexError on it, and no caller reaches it because `hf_name` refuses that name
// first -- the arm below states that instead of pretending the two agree.

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "q4nx_names.h"

namespace {

int g_fail  = 0;
int g_checks = 0;

void check(bool ok, const std::string & what) {
    ++g_checks;
    if (!ok) {
        fprintf(stderr, "FAIL %s\n", what.c_str());
        g_fail = 1;
    } else {
        printf("ok   %s\n", what.c_str());
    }
}

struct Row {
    std::string name;
    std::string want;  // the Q4NX name, or "!" + the refusal message
};

bool load_golden(const std::string & path, std::vector<Row> & rows, std::string & err) {
    std::ifstream in(path);
    if (!in) {
        err = "cannot read " + path;
        return false;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) {
            err = "no tab in golden line: " + line;
            return false;
        }
        rows.push_back({line.substr(0, tab), line.substr(tab + 1)});
    }
    return true;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: q4nx_names_test <golden dir>\n");
        return 2;
    }
    const std::string dir = argv[1];

    std::vector<Row> rows;
    std::string err;
    if (!load_golden(dir + "/names.tsv", rows, err)) {
        fprintf(stderr, "q4nx_names_test: %s\n", err.c_str());
        return 2;
    }
    // A golden that lost its rows would make every arm below vacuous, so the count and the presence of
    // refusals are arms of their own.
    check(rows.size() >= 170, "the golden carries every case (" + std::to_string(rows.size()) + " rows)");
    size_t refusals = 0;
    for (const auto & r : rows) {
        if (!r.want.empty() && r.want[0] == '!') {
            ++refusals;
        }
    }
    check(refusals >= 13, "the golden carries the refusals (" + std::to_string(refusals) + ")");

    int mismatched = 0;
    for (const auto & r : rows) {
        std::string got, why;
        const bool ok = q4nx::hf_name(r.name, got, why);
        const bool want_ok = r.want.empty() || r.want[0] != '!';
        if (ok != want_ok) {
            fprintf(stderr, "%s %s: names.cpp returned %s, the converter %s\n", "FAIL", r.name.c_str(),
                    ok ? "a name" : "a refusal", want_ok ? "a name" : "a refusal");
            ++mismatched;
            continue;
        }
        const std::string actual = ok ? got : "!" + why;
        if (actual != r.want) {
            fprintf(stderr, "%s %s: got `%s`, the converter said `%s`\n", "FAIL", r.name.c_str(),
                    actual.c_str(), r.want.c_str());
            ++mismatched;
        }
    }
    check(mismatched == 0, "every row of the converter's own answers is reproduced, refusals included");

    // A refusal has to name the tensor, not just say no: that message is what a repack prints.
    std::string got, why;
    check(!q4nx::hf_name("blk.0.ssm_a.weight", got, why),
          "an unnameable tensor is refused");
    check(why == "no Q4NX name for blk.0.ssm_a.weight", "the refusal names the tensor as the converter does (" + why + ")");
    check(!q4nx::hf_name("blk.0.ssm_a", got, why),
          "blk.N.ssm_a with no suffix is a refusal, not `model.layers.N.`");

    // part_of / is_router: the planner's two questions, on names the map accepts.
    check(q4nx::part_of("blk.3.attn_q.weight") == "attn_q", "part_of reads the part");
    check(q4nx::part_of("blk.3.ffn_gate_exps.weight") == "ffn_gate_exps", "part_of reads a MoE part");
    check(q4nx::part_of("token_embd.weight").empty(), "part_of is empty for a top-level tensor");
    check(q4nx::part_of("blk.3.ssm_a").empty(), "part_of is empty for a block name with no suffixed part");
    check(q4nx::is_router("ffn_gate_inp") && q4nx::is_router("ffn_gate_inp_shexp"),
          "the router parts stay on the host");
    check(!q4nx::is_router("ffn_gate_exps") && !q4nx::is_router("attn_q"),
          "routed experts and attention are not the router");

    printf("\n%d checks, %d failed\n", g_checks, g_fail);
    return g_fail;
}
