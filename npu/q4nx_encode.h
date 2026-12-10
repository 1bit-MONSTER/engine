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
// npu/q4nx_encode.h -- the encoder half of the Q4NX writer (engine#3848 item 3).
//
// npu/pack_import.cpp has the q4_1 tiler (`tile_q4_impl`) because an OGA pack carries (codes, scale,
// zero). A GGUF carries f32 weights, so the quantization that turns them into those parts lives in
// tools/q4nx_pack.py (`quantize_q8`/`tiles_q8`) and has no C++ twin. This is that twin, written to be
// bit-identical to the Python -- the same bf16 round-to-nearest-even on the scale, the same
// half-to-even rint on the codes, the same 32 x 256 tile walk -- so a C++ repack can be byte-compared
// against the Python one (tests/q4nx_encode_test.cpp, tests/golden/q4nx_encode/).
#pragma once

#include <cstdint>
#include <vector>

namespace onebit::npu::q4nx {

// Q8 chunk layout (npu/q4nx.h:46): 8704 B = 256 bf16 scales @0, int8 codes @512 at byte k*32 + r,
// tile 32 rows x 256 columns, tiles row-major over the N x K grid.
//
// `w` is row-major f32 [N][K] with N % 32 == 0 and K % 256 == 0 (the shapes tools/gguf_to_q4nx.py
// plans; anything else throws rather than silently reordering a partial tile).
void encode_q8_tiles(const float* w, int n, int k, std::vector<uint8_t>& out);

// Bytes one Q8 chunk occupies; the caller sizes `out` as (n/32) * (k/256) * chunk_bytes().
constexpr size_t q8_chunk_bytes() { return 8704; }

}  // namespace onebit::npu::q4nx
