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

#include <cstdint>
#include <vector>

namespace q4nx {

// One sequence and one HC stream. Slice the stream-specific weights on the
// outer HC axis. The table and value projection are common to all streams.
struct PleState {
    int ngram = 3;
    int heads = 8;          // per length, starting with bigrams
    int conv_k = 4;
    int embed_dim = 2048;   // concatenated width, normally H
    int H = 2048;
    int eos_token_id = 0;
    float eps = 1e-6f;

    std::vector<std::uint64_t> layer_multipliers; // [ngram]
    std::vector<std::uint32_t> head_offsets, head_vocab_sizes; // [(ngram-1)*heads]
    // One borrowed flat table covering every offset + vocab size. Each row
    // contains embed_dim / ((ngram-1)*heads) contiguous floats.
    std::vector<const float*> tables;
    // Optional quantised table: when tables[0] is null, row reads go through this
    // (Q8_0 blocks, 34 bytes per 32 floats) instead of a float copy of the table.
    // A full F32 copy of the 160M x 128 table would be 82 GB; the Q8_0 form is 21.7 GB
    // mapped read-only from the container.
    const std::uint8_t* table_q8 = nullptr;
    std::uint64_t table_rows = 0;
    std::vector<float> key_w, proj_w; // key and value, each [H][embed_dim]
    std::vector<float> norm_key_w, norm_query_w, norm_w; // [H], last is norm_conv
    std::vector<float> conv_w; // [H][conv_k], oldest tap first
    const float* hidden = nullptr; // current pre-attention residual [H]

    std::vector<int> hist; // up to ngram-1 ids, oldest first
    std::vector<float> conv_hist; // ring of normalized gated values
    std::int64_t next_pos = 0;
};

// Call in order from pos 0 (resets both histories). A non-null past overrides
// hist for hashing only. Supply image positions as image_token_id or EOS if
// unset. Add out[H] to this stream's hidden before calling hc_mix.
// gate_out (optional) receives the signed-sqrt gate scalar; trace_out (optional,
// H floats) receives the gated value before the conv (per-stream, for tests).
void ple_step(PleState& s, const int* past, int n_past, int token, int pos, float* out,
              float* gate_out = nullptr);

// One row of `width` floats out of the table: copies from tables[0] when set, else dequantises
// Q8_0 from table_q8. width must be a multiple of 32 for the Q8_0 path and 4 | width for F32.
void ple_table_row(const PleState& s, std::uint64_t row, int width, float* dst);

} // namespace q4nx
