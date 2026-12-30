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
// qwen4_host_step_test.cpp — load a Q4NX dir on host GEMM (no device) and run tokens through the
// forward; with Q4NX_QWEN4_HC=1 this exercises the Qwen4 HC lane (hyper-connections, QSA
// indexer, PLE n-gram hash, MoE).  Skips (77) unless ONEBIT_TEST_Q4NX names a container.
//
//   ONEBIT_TEST_Q4NX=/path/to/dir ./qwen4_host_step_test 1,2,3,4   (HC lane is default for qwen4; Q4NX_QWEN4_HC=0 disables)
//
// Prints, per token, the argmax and the top-3 logits, and the first residual's L2 norm, so a
// reference dump (tools/qwen4_ref_dump.py logits.npy) can be compared by eye or a script.
#include "q4nx_forward.h"
#include "residual-dump.h"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

int main(int argc, char** argv) {
    const char* dir = std::getenv("ONEBIT_TEST_Q4NX");
    if (!dir || !*dir) {
        std::printf("SKIP: set ONEBIT_TEST_Q4NX to a Q4NX model directory\n");
        return 77;
    }
    const std::string model = std::string(dir) + "/model.q4nx";
    Q4nxNpuForward fwd;
    if (!fwd.init_host(model.c_str(), std::string(dir) + "/kernels")) {
        std::printf("FAIL: init_host: %s\n", fwd.last_error());
        return 1;
    }
    bool dump_ok = true;
    if (const char* dir_out = std::getenv("NPU_INFER_DUMP_DIR"); dir_out && *dir_out) {
        fwd.set_activation_sink([root = std::string(dir_out), &dump_ok](const char* leaf, const float* data, size_t n) {
            std::string error;
            if (!onebit::npu::write_residual_dump((root + "/" + leaf).c_str(), data, n, &error)) {
                std::fprintf(stderr, "FAIL: %s\n", error.c_str());
                dump_ok = false;
            }
        });
    }
    std::vector<int> toks;
    if (argc > 1) {
        const char* s = argv[1];
        while (*s) {
            char* e = nullptr;
            long v = std::strtol(s, &e, 10);
            if (e == s) break;
            toks.push_back((int)v);
            s = (*e == ',') ? e + 1 : e;
        }
    }
    if (toks.empty()) toks = {1, 2, 3, 4};
    std::vector<float> logits;
    for (size_t i = 0; i < toks.size(); i++) {
        logits.clear();
        if (!fwd.step(toks[i], (int)i, logits)) {
            std::printf("FAIL: step(%d, %zu): %s\n", toks[i], i, fwd.last_error());
            return 1;
        }
        std::vector<std::pair<float, int>> top;
        for (int v = 0; v < (int)logits.size(); v++) top.push_back({logits[(size_t)v], v});
        std::partial_sort(top.begin(), top.begin() + 3, top.end(),
                          [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
        double l2 = 0;
        const auto& res = fwd.last_residual();
        for (float x : res) l2 += (double)x * x;
        std::printf("tok %zu (%d): argmax %d  top3 [%d %.4f, %d %.4f, %d %.4f]  |res|_2 %.4f  finite=%d\n",
                    i, toks[i], top[0].second, top[0].second, top[0].first, top[1].second, top[1].first,
                    top[2].second, top[2].first, std::sqrt(l2),
                    (int)std::isfinite(res.empty() ? 0.0f : res[0]));
        // Qwen4 HC lane (Q4NX_QWEN4_HC=1): the PLE signed-sqrt gate per HC stream, when the run hit
        // the PLE layer; dump it for qwen4_hc_regression_test (one f32 row per token, [hc]).
        if (const char* gd = std::getenv("NPU_INFER_GATE_DIR")) {
            const auto& g = fwd.last_ple_gate();
            if (!g.empty()) {
                char path[4096];
                std::snprintf(path, sizeof path, "%s/ple_gate_t%zu.f32", gd, i);
                onebit::npu::write_residual_dump(path, g.data(), g.size(), nullptr);
            }
        }
        std::fflush(stdout);
    }
    return dump_ok ? 0 : 1;
}
