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
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "q4nx_qwen4_qsa.h"

using namespace q4nx;

static void check(QsaState& s, const float* q, const char* expected) {
    float mask[32] = {};
    int n = -1;
    qsa_mask(s, q, s.n_idx_heads, mask, &n);
    assert(n == static_cast<int>(std::strlen(expected)));
    for (int i = 0; i < n; ++i) {
        if (expected[i] == '+') {
            assert(mask[i] == 0.0f);
        } else {
            assert(std::isinf(mask[i]) && mask[i] < 0);
        }
    }
}

static void selection() {
    QsaState s;
    s.idx_dim = 2;
    s.n_idx_heads = 3;
    s.top_k = 4;
    // After per-head normalization the directions are +x, +y, -x.
    // Ignoring a common factor, rectified sums for x, (x+y)/sqrt(2),
    // and +y are 1, sqrt(2), 1. Max or summing before ReLU loses this ranking.
    const float q[] = {10, 0, 0, 1, -1, 0};
    const float keys[][2] = {{1, 0}, {1, 1}, {0, 1}};
    const char* expected[] = {
        "+", "++", "+++", "++++",
        "+++++", "++++++", "+++++++", "----++++",
        "----+++++", "----++++++", "----+++++++", "----++++----",
    };
    for (int p = 0; p < 12; ++p) {
        qsa_append_key(s, keys[p / 4], p, 10000, 0, 1e-6f);
        assert(s.n_blocks == (p + 1) / 4 && s.k_raw_count == (p + 1) % 4);
        check(s, q, expected[p]);
    }
    s.index_q_norm = {4, 1};
    check(s, q, "++++--------");
    s.top_k = 8;
    check(s, q, "++++++++----");
}

static void pooling_and_rotation() {
    QsaState s;
    s.idx_dim = 5;
    s.kpool = 2;
    s.index_k_norm = {2, 3, 1, 1, 4};
    const float a[] = {2, 0, 0, 0, 0}, b[] = {0, 4, 0, 0, 2};
    qsa_append_key(s, a, 3, 100, 4, 1);
    assert(s.k_pool.empty());
    qsa_append_key(s, b, 4, 100, 4, 1);
    // Mean (1,2,0,0,1), mean square 6/5. First position gives angles 3 and 0.3.
    const float expected[] = {2*std::cos(3.f), 6*std::cos(.3f),
                              2*std::sin(3.f), 6*std::sin(.3f), 4};
    for (int i = 0; i < 5; ++i) {
        assert(std::fabs(s.k_pool[i] - expected[i] / std::sqrt(2.2f)) < 1e-5f);
    }
}

static void query_rotation() {
    QsaState s;
    s.idx_dim = 2;
    s.n_idx_heads = 1;
    s.kpool = s.top_k = 2;
    const float x[] = {1, 0};
    for (int p = 0; p < 4; ++p) qsa_append_key(s, x, p, 100, 2, 1e-6f);
    // Query at 3 favors the key at 2 (cos(1) > 0) over 0 (cos(3) < 0).
    check(s, x, "--++");
}

int main() {
    selection();
    pooling_and_rotation();
    query_rotation();
    std::puts("q4nx_qwen4_qsa_test: PASS");
}
