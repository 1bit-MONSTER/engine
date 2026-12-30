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
// Exercise the layer-major HC path, including PLE history, pooled QSA blocks,
// all-row continuation at a nonzero position and a final decode. Host only.
#include "q4nx_forward.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static bool same(const char* what, const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size()) {
        std::printf("FAIL %s: %zu vs %zu floats\n", what, a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || std::memcmp(&a[i], &b[i], sizeof(float))) {
            std::printf("FAIL %s[%zu]: %.9g vs %.9g\n", what, i, a[i], b[i]);
            return false;
        }
    }
    std::printf("PASS %s: %zu finite floats bit-identical\n", what, a.size());
    return true;
}

int main() {
    const char* dir = std::getenv("ONEBIT_TEST_Q4NX");
    if (!dir || !*dir) {
        std::printf("SKIP: set ONEBIT_TEST_Q4NX to a Q4NX model directory\n");
        return 77;
    }
    const std::string model = std::string(dir) + "/model.q4nx";
    const std::string kernels = std::string(dir) + "/kernels";
    Q4nxNpuForward f;
    auto failed = [&](const char* where) {
        std::printf("FAIL %s: %s\n", where, f.last_error());
        return 1;
    };
    if (!f.init_host(model.c_str(), kernels.c_str())) return failed("init");
    std::vector<int> toks(16);
    for (int i = 0; i < 16; ++i) toks[i] = i + 1;
    std::vector<float> batch, all, next;
    if (!f.step_batch(toks, 0, batch)) return failed("prefill");
    const auto hidden = f.last_hidden_rows();  // empty on the serial fallback
    const auto gates = f.last_ple_gate();
    if (hidden.empty()) return failed("no batched hidden rows");
    if (!f.step_batch_all({17, 18}, 16, all)) return failed("continuation");
    if (!f.step(19, 18, next)) return failed("decode");

    // Reuse the mapping and weights to keep the test's memory footprint bounded.
    f.reset();
    std::vector<float> one, expected_hidden, expected_all;
    for (int i = 0; i < 19; ++i) {
        if (!f.step(i + 1, i, one)) return failed("serial");
        if (i < 16)
            expected_hidden.insert(expected_hidden.end(), f.last_hidden().begin(), f.last_hidden().end());
        if (i == 15 && (!same("M=16 logits", batch, one) ||
                        !same("M=16 hidden", hidden, expected_hidden) ||
                        !same("PLE gates", gates, f.last_ple_gate()))) return 1;
        if (i == 16 || i == 17) expected_all.insert(expected_all.end(), one.begin(), one.end());
    }
    return same("continuation", all, expected_all) && same("decode", next, one) ? 0 : 1;
}
