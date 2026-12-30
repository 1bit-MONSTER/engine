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
// qwen4_batch_test.cpp — M=16 prefill on the Qwen4 HC lane: step_batch equals a per-token
// step() loop bit-for-bit (the lane falls back to per-token step for qwen4: HC streams +
// QSA indexer need the sequential single-sequence cache).  SKIP 77 unless ONEBIT_TEST_Q4NX.
#include "q4nx_forward.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main() {
    const char* dir = std::getenv("ONEBIT_TEST_Q4NX");
    if (!dir || !*dir) {
        std::printf("SKIP: set ONEBIT_TEST_Q4NX to a Q4NX model directory\n");
        return 77;
    }
    const std::string model = std::string(dir) + "/model.q4nx";
    const std::string kernels = std::string(dir) + "/kernels";
    Q4nxNpuForward b, s;
    if (!b.init_host(model.c_str(), kernels.c_str())) {
        std::printf("FAIL init batch: %s\n", b.last_error());
        return 1;
    }
    if (!s.init_host(model.c_str(), kernels.c_str())) {
        std::printf("FAIL init seq: %s\n", s.last_error());
        return 1;
    }
    std::vector<int> toks(16);
    for (int i = 0; i < 16; i++) toks[(size_t)i] = 1 + i;
    std::vector<float> bl, one, sl;
    if (!b.step_batch(toks, 0, bl)) {
        std::printf("FAIL step_batch M=16: %s\n", b.last_error());
        return 1;
    }
    for (int i = 0; i < 16; i++) {
        one.clear();
        if (!s.step(toks[(size_t)i], i, one)) {
            std::printf("FAIL seq %d: %s\n", i, s.last_error());
            return 1;
        }
        if (i == 15) sl = one;
    }
    if (bl.size() != sl.size() || bl.empty()) {
        std::printf("FAIL sizes batch=%zu seq=%zu\n", bl.size(), sl.size());
        return 1;
    }
    size_t diff = 0;
    for (size_t i = 0; i < bl.size(); i++)
        if (bl[i] != sl[i]) diff++;
    std::printf("M=16: batch last row %zu floats, differing %zu\n", bl.size(), diff);
    if (diff) {
        std::printf("FAIL: batch != per-token loop\n");
        return 1;
    }
    return 0;
}
