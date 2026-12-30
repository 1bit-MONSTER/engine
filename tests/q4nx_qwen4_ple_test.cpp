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
// Keep the self-check active in Release builds.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include "q4nx_qwen4_ple.h"

#include <array>
#include <cmath>
#include <cstdio>

using q4nx::PleState;
using Vec = std::array<double, 16>;

// Batch oracle for the fixed 2+2 heads, two floats per row. Use double
// intermediates and retain the full normalized sequence for direct indexing.
static std::vector<Vec> reference(const PleState& s, const std::vector<int>& ids,
                                  const std::vector<float>& hidden) {
    std::vector<Vec> result(ids.size()), x(ids.size());
    auto rms = [&](const Vec& v) {
        double ss = 0;
        for (double a : v) ss += a * a;
        return std::sqrt(ss / 16 + s.eps);
    };
    for (int t = 0; t < int(ids.size()); ++t) {
        int prev = t ? ids[t-1] : s.eos_token_id;
        int older = t >= 2 && prev != s.eos_token_id ? ids[t-2] : s.eos_token_id;
        const auto& m = s.layer_multipliers;
        const std::uint64_t bi = ids[t]*m[0] ^ prev*m[1];
        const std::uint64_t tri = ids[t]*m[0] ^ prev*m[1] ^ older*m[2];
        Vec key{}, query{}, value{};
        for (int d = 0; d < 8; ++d) {
            int h = d / 2;
            auto row = (h < 2 ? bi : tri) % s.head_vocab_sizes[h] + s.head_offsets[h];
            double a = s.tables[0][2*row + d%2];
            for (int i = 0; i < 16; ++i) {
                key[i] += s.key_w[8*i+d] * a;
                value[i] += s.proj_w[8*i+d] * a;
            }
        }
        for (int i = 0; i < 16; ++i) query[i] = hidden[16*t+i];
        double dot = 0;
        for (int i = 0; i < 16; ++i) {
            dot += key[i]*s.norm_key_w[i] * query[i]*s.norm_query_w[i];
        }
        double score = dot / (4 * rms(key) * rms(query));
        double z = score == 0 ? 0 : std::copysign(std::sqrt(std::fmax(1e-6, std::abs(score))), score);
        for (double& a : value) a /= 1 + std::exp(-z);
        double denom = rms(value);
        for (int i = 0; i < 16; ++i) {
            x[t][i] = value[i]*s.norm_w[i]/denom;
            double conv = 0;
            for (int lag = 0; lag <= 9 && lag <= t; lag += 3) {
                conv += x[t-lag][i] * s.conv_w[4*i + 3-lag/3];
            }
            result[t][i] = value[i] + conv/(1 + std::exp(-conv));
        }
    }
    return result;
}

static std::vector<float> data(int n, int seed) {
    std::vector<float> v(n);
    for (auto& a : v) {
        seed = (seed * 73 + 19) % 997;
        a = (seed - 498) / 512.0f;
    }
    return v;
}

int main() {
    PleState s;
    s.ngram = 3;
    s.heads = 2;
    s.conv_k = 4;
    s.embed_dim = 8;
    s.H = 16;
    s.eos_token_id = 99;
    s.eps = 1e-4f;
    s.layer_multipliers = {0xf123456789abcdefULL, 0x98a76bdc12345671ULL, 0xdeadbeefcafebabeULL};
    s.head_offsets = {0, 7, 20, 31};
    s.head_vocab_sizes = {7, 13, 11, 17};
    auto table = data(48*2, 1);
    s.tables = {table.data()};
    s.key_w = data(128, 2);
    s.proj_w = data(128, 3);
    s.norm_key_w = data(16, 4);
    s.norm_query_w = data(16, 5);
    s.norm_w = data(16, 6);
    s.conv_w = data(64, 7);

    const std::vector<int> ids = {5,8,13,21,99,34,55,5,8,13,21,99,34,55,2,3,4,2,3,4,99,99,7};
    auto hidden = data(16*ids.size(), 8);
    for (int i = 0; i < 16; ++i) {
        hidden[i] = 0; // sign(0) = 0
        hidden[16+i] *= 1e-10f; // magnitude floor
    }
    auto expected = reference(s, ids, hidden);
    std::vector<std::array<float, 16>> first(ids.size());
    for (int pass = 0; pass < 2; ++pass) {
        for (int t = 0; t < int(ids.size()); ++t) {
            s.hidden = &hidden[16*t];
            std::array<float, 16> out;
            if (!pass) s.hist.clear(); // force use of the supplied predecessor list
            q4nx::ple_step(s, pass ? nullptr : ids.data(), pass ? 0 : t, ids[t], t, out.data());
            for (int i = 0; i < 16; ++i) {
                assert(std::abs(out[i] - expected[t][i]) < 3e-6);
            }
            if (pass) assert(out == first[t]);
            else first[t] = out;
            assert(s.hist.size() == (t ? 2u : 1u));
            assert(s.hist.back() == ids[t]);
            if (t) assert(s.hist.front() == ids[t-1]);
        }
    }
    std::puts("q4nx_qwen4_ple_test: PASS (23 positions, EOS, dilated conv, window shift and replay)");
}
