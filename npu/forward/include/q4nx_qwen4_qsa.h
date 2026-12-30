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
#pragma once

#include <vector>

namespace q4nx {

// One layer, one text sequence, one shared indexer KV head.
struct QsaState {
    int kpool = 4;
    int idx_dim = 128;
    int n_idx_heads = 4;
    int idx_kv_heads = 1;
    int top_k = 2048;  // budget in tokens
    std::vector<float> k_pool;  // [n_blocks][idx_dim], normalized and rotated
    std::vector<float> k_raw;   // [kpool][idx_dim], incomplete block
    int k_raw_count = 0;
    int n_blocks = 0;

    // Set before the first append. Empty means unit RMSNorm weights.
    std::vector<float> index_k_norm;  // [idx_dim]
    std::vector<float> index_q_norm;  // [idx_dim], shared across heads

    int block_start = 0;
    int pos = 0;
    float theta = 1.0f;
    int rotary_dim = 0;
    float eps = 0.0f;
};

// Append the raw index_k_proj output [idx_dim] in sequence order.
void qsa_append_key(QsaState& s, const float* ktoken, int pos, float theta, int rotary_dim, float eps);

// Pass raw index_q_proj output [n_idx_heads][idx_dim] for the latest append.
// The caller adds mask_out (0 or -infinity) to attention logits before softmax.
// n_kv_total_out is the full mask length, n_blocks * kpool + k_raw_count.
void qsa_mask(QsaState& s, const float* q_proj, int n_idx_heads, float* mask_out, int* n_kv_total_out);

}  // namespace q4nx
