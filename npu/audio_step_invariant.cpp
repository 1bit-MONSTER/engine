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
// audio_step_invariant.cpp -- the decoder's step-invariant nodes, to a fixpoint (engine#4218).
//
// This lives in its own TU rather than in npu/audio_exec.cpp because that file is compiled twice (`onebit_audio_exec_base`
// and `onebit_audio_exec_avx2`, one namespace per flavour) and an analysis with no per-TU loops does not need two copies:
// `audio_exec.h` declares one name, both flavours call it.

#include <set>
#include <string>
#include <vector>

#include "audio_exec.h"

namespace onebit::npu::pack_import {

// engine#4218 / the audio decoder step cache: the invariant set is a property of the dataflow, not of the order
// `graph.node` was written in. One forward pass is NOT enough -- a node whose producer comes later in the file was
// skipped and never revisited, which is why turning on `sort_nodes` changed which tensors step 2 replayed. Each round
// can only add nodes, so the loop terminates in at most `g.nodes.size()` rounds.
StepInvariant step_invariant_nodes(const OnnxGraphInfo& g, const std::string& variant_input,
                                   const std::string& want_out) {
    StepInvariant iv;
    iv.node.assign(g.nodes.size(), 0);
    std::set<std::string> inv, made;
    for (const auto& ti : g.init_tensors) inv.insert(ti.name);
    for (const auto& in : g.inputs)
        if (in != variant_input) inv.insert(in);
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = 0; i < g.nodes.size(); ++i) {
            if (iv.node[i]) continue;
            bool ok = true;
            for (const auto& in : g.nodes[i].ins)
                if (!in.empty() && inv.count(in) == 0) { ok = false; break; }
            if (!ok) continue;
            iv.node[i] = 1;
            changed = true;
            for (const auto& o : g.nodes[i].outs)
                if (!o.empty()) { inv.insert(o); made.insert(o); }
        }
    }
    // The frontier -- invariant outputs a variant node or the fetch reads -- gets one more use, so no consumer moves it
    // out of `t` and the cache can keep it after the run.
    std::set<std::string> fr;
    for (size_t i = 0; i < g.nodes.size(); ++i)
        if (!iv.node[i])
            for (const auto& in : g.nodes[i].ins)
                if (!in.empty() && made.count(in) != 0) fr.insert(in);
    if (made.count(want_out) != 0) fr.insert(want_out);
    iv.frontier.assign(fr.begin(), fr.end());
    return iv;
}

}  // namespace onebit::npu::pack_import
