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
#include "q4nx_qwen4_qsa.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>

namespace q4nx {

// Text positions coincide on all M-RoPE axes. Qwen pairs the two halves
// of the rotary prefix and leaves the rest of the normalized head alone.
static void norm_rope(const QsaState& s, float* x, const std::vector<float>& weight, int pos) {
    assert(weight.empty() || weight.size() == static_cast<size_t>(s.idx_dim));
    double sum = 0;
    for (int i = 0; i < s.idx_dim; ++i) {
        sum += static_cast<double>(x[i]) * x[i];
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(sum / s.idx_dim) + s.eps);
    for (int i = 0; i < s.idx_dim; ++i) {
        x[i] *= inv;
        if (!weight.empty()) x[i] *= weight[i];
    }

    const int half = s.rotary_dim / 2;
    if (!half) return;
    const float step = std::pow(s.theta, -1.0f / half);
    float angle = static_cast<float>(pos);
    for (int i = 0; i < half; ++i, angle *= step) {
        const float c = std::cos(angle), sn = std::sin(angle);
        const float a = x[i], b = x[i + half];
        x[i] = a * c - b * sn;
        x[i + half] = a * sn + b * c;
    }
}

void qsa_append_key(QsaState& s, const float* ktoken, int pos, float theta, int rotary_dim, float eps) {
    assert(s.kpool > 0 && s.idx_dim > 0 && s.idx_kv_heads == 1);
    assert(rotary_dim >= 0 && rotary_dim <= s.idx_dim && rotary_dim % 2 == 0);
    s.pos = pos;
    s.theta = theta;
    s.rotary_dim = rotary_dim;
    s.eps = eps;
    if (s.k_raw_count == 0) s.block_start = pos;

    const size_t d = s.idx_dim;
    s.k_raw.resize(s.kpool * d);
    std::copy_n(ktoken, d, s.k_raw.data() + s.k_raw_count * d);
    if (++s.k_raw_count < s.kpool) return;

    s.k_pool.resize((s.n_blocks + 1) * d);
    float* pooled = s.k_pool.data() + s.n_blocks * d;
    const float scale = 1.0f / s.kpool;
    for (size_t i = 0; i < d; ++i) {
        float sum = 0;
        for (int j = 0; j < s.kpool; ++j) sum += s.k_raw[j * d + i];
        pooled[i] = sum * scale;
    }
    norm_rope(s, pooled, s.index_k_norm, s.block_start);
    ++s.n_blocks;
    s.k_raw_count = 0;
}

void qsa_mask(QsaState& s, const float* q_proj, int n_idx_heads, float* mask_out, int* n_kv_total_out) {
    assert(s.kpool > 0 && s.top_k >= 0 && n_idx_heads > 0);
    const int complete = s.n_blocks * s.kpool;
    const int total = complete + s.k_raw_count;
    *n_kv_total_out = total;
    const int keep = std::min(s.n_blocks, s.top_k / s.kpool);
    if (keep == s.n_blocks) {
        std::fill_n(mask_out, total, 0.0f);
        return;
    }

    // Only real tail cells are unconditional. A newly completed block
    // immediately competes with all earlier blocks in build_qsa_sel.
    std::fill_n(mask_out, complete, -std::numeric_limits<float>::infinity());
    std::fill_n(mask_out + complete, s.k_raw_count, 0.0f);
    if (!keep) return;

    const size_t d = s.idx_dim;
    std::vector<float> q(q_proj, q_proj + n_idx_heads * d);
    for (int h = 0; h < n_idx_heads; ++h) {
        norm_rope(s, q.data() + h * d, s.index_q_norm, s.pos);
    }

    const float weight = 1.0f / std::sqrt(static_cast<float>(d));
    std::vector<float> scores(s.n_blocks);
    for (int b = 0; b < s.n_blocks; ++b) {
        const float* k = s.k_pool.data() + b * d;
        for (int h = 0; h < n_idx_heads; ++h) {
            const float* head = q.data() + h * d;
            float dot = 0.0f;
            for (size_t i = 0; i < d; ++i) dot += head[i] * k[i];
            scores[b] += std::max(dot, 0.0f) * weight;
        }
    }

    // Match ggml's CPU top_k comparator, including equal scores.
    std::vector<int> order(s.n_blocks);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + keep, order.end(),
                      [&](int a, int b) { return scores[a] > scores[b]; });
    for (int i = 0; i < keep; ++i) {
        std::fill_n(mask_out + order[i] * s.kpool, s.kpool, 0.0f);
    }
}

}  // namespace q4nx
