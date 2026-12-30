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
// engine#3848 item 3, step 3c (back): one planned tensor -> the bytes its blob holds.
//
// This is `encode()` in tools/gguf_to_q4nx.py, and it is where the pieces built in 3a-3c meet:
//
//   bf16          dequantise to f32, write the f32 values as bf16 (2 bytes each, no tiling);
//   tiles (4-bit) exact types (Q4_0/Q4_1/Q4_K) are SPLIT -- their own q4 parts are already the
//                 container's, nothing is re-quantised; every other type is dequantised and
//                 re-quantised against a per-group min/max;
//   Q8            dequantise and encode as Q8 chunks (npu/q4nx_encode, item 3 step 1);
//   expert-tiles  the same as tiles, with the rows being experts x the per-expert row count, which is
//                 how a `ffn_*_exps` stack is laid out in the file (ne2 is the slowest dimension).
//
// The caller passes `rows`/`cols` from the planner: cols is ne0 and rows is ne1 (times the expert count
// for a stack), because a GGUF's flat block stream is row-major in (ne1, ne0) -- ne0 varies fastest, so
// one row is a contiguous run of cols values. Getting that backwards produces a container whose bytes
// are the right length and whose weights are a transpose.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "q4nx_plan.h"  // Kind

namespace q4nx {

// What the blob holds for this tensor, and whether it is exact (a split) or re-quantised. `chunk` is
// kTile or kChunkQ8 and is ignored for a bf16 tensor.
struct Encoded {
    std::vector<uint8_t> bytes;
    bool                 exact = false;
};

// True for the types whose own blocks are already the container's 4-bit parts (Q4_0/Q4_1/Q4_K): a
// tensor of one of those has nothing to gain from 8 bits, and `--dtype8` must not grow it. Exposed
// because the packer has to decide that BEFORE it encodes (the converter prints "already exact at 4
// bits" and keeps q4_1).
bool has_exact_split(uint32_t ggml_type);

// `raw`/`bytes` is the GGUF tensor's own data for `ggml_type`; `rows`/`cols` are the planner's geometry.
bool encode_tensor(uint32_t ggml_type, const uint8_t * raw, size_t bytes, uint64_t rows, uint64_t cols,
                   Kind kind, uint64_t chunk, Encoded & out, std::string & err);

// The same encode from values a caller decoded itself: a C1_G16 tensor's rows live beside it in
// `.c1_rows`/`.c1_table`, so the packer assembles the f32 values and hands them here.
bool encode_values(const std::vector<float> & values, uint64_t rows, uint64_t cols, Kind kind, uint64_t chunk,
                   Encoded & out, std::string & err);

}  // namespace q4nx
