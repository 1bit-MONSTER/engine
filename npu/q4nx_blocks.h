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
// engine#3848 item 3, step 3c (front): GGUF blocks -> (codes, scale, zero), and f32 -> q4_1 parts.
//
// The packer is `encode()` in tools/gguf_to_q4nx.py, and it has two halves. The back half already
// exists in C++: the tiler (`npu/pack_import.cpp`'s `tile_q4_1`) and the Q8 encoder
// (`npu/q4nx_encode`, item 3 step 1). This is the front half -- what turns a GGUF tensor into the
// `(codes, scale, zero)` the tiler consumes:
//
//   * an EXACT split for the types that already carry q4 parts (Q4_0, Q4_1): the block is unpacked,
//     nothing is re-quantised, and the result is exact by construction;
//   * `quantize_q4_1` for every other type: a 32-column group is rebased on its own min/max, and the
//     SCALE AND ZERO ARE ROUNDED TO BF16 BEFORE THE CODES ARE COMPUTED -- because the container stores
//     them as bf16, so codes computed against the f32 scale would be one code off wherever the rounding
//     crossed a boundary. That ordering is the whole reason this is gated byte-for-byte.
//
// Q4_K is NOT here: its split needs a fixture of real Q4_K blocks, which comes with the packer (the
// 0.6B Q4_K_M file the engine's own serve tests use has them). Rather than fake a block layout, this
// slice is the two exact types plus every non-exact type's frontier.
//
// `f16_to_f32`/`bf16_bits` are 15 lines that also exist in app/hf2gguf.cpp. If a third copy is ever
// wanted, move them to a shared header instead.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace q4nx {

uint16_t bf16_bits(float x);       // f32 -> bf16 bits, nearest even (with the carry into the exponent)
float    from_bf16(uint16_t bits);  // bf16 bits -> f32
float    f16_to_f32(uint16_t h);   // a GGUF block's f16 scale

// A tensor's q4 parts: codes [n, k] 0..15, and scale/zero [n, k/32] as f32 (the tiler rounds them to
// bf16 when it writes the container).
struct Parts {
    uint64_t             n = 0;
    uint64_t             k = 0;
    std::vector<uint8_t> codes;
    std::vector<float>   scale;
    std::vector<float>   zero;
};

// f32 [n, k] -> q4_1 parts, per 32-column group, the converter's `quantize_q4_1`.
// k must be a multiple of 32 and w.size() must be n*k.
bool quantize_q4_1(const std::vector<float> & w, uint64_t n, uint64_t k, Parts & out, std::string & err);

// GGUF Q4_0 blocks ([n, k/32, 18] bytes: f16 d, 16 packed nibble bytes) -> parts, exact.
bool split_q4_0(const std::vector<uint8_t> & raw, uint64_t n, uint64_t k, Parts & out, std::string & err);

// GGUF Q4_1 blocks ([n, k/32, 20] bytes: f16 d, f16 m, 16 packed nibble bytes) -> parts, exact.
bool split_q4_1(const std::vector<uint8_t> & raw, uint64_t n, uint64_t k, Parts & out, std::string & err);

// GGUF Q4_K blocks ([n, k/256, 144] bytes: f16 d, f16 dmin, 12 bytes of 6-bit scales and mins, 128
// bytes of 4-bit codes) -> parts, exact. Q4_K is the type most GGUF files ship, and its split is the one
// that is easy to get subtly wrong: the scale/min pairs are 6-bit values packed across a 12-byte field,
// and the codes are read per 32-byte chunk as that chunk's 32 LOW nibbles followed by its 32 HIGH nibbles
// (Q4_0/Q4_1 read 16 lows then 16 highs per 32-column group; Q4_K reads 32 then 32 per 64-column chunk,
// and my first attempt interleaved them per byte -- the golden caught it at code byte 1).
bool split_q4_k(const std::vector<uint8_t> & raw, uint64_t n, uint64_t k, Parts & out, std::string & err);

}  // namespace q4nx
