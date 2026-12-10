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
// The Q8 encoder, written against tools/q4nx_pack.py:
//
//   quantize_q8:  per 32-column group, scale = bf16(|max| / 127), codes = rint(w / scale) clipped
//                 to [-127, 127]
//   tiles_q8:     256 bf16 scales at g*32 + r, then the int8 codes at k*32 + r
//
// Two details are load-bearing for byte identity and are why this is not "the obvious code":
//
//   * numpy divides the float32 absmax by the *Python float* 127.0, so the quotient is computed in
//     double and then stored to float32 (`np.asarray(x, dtype=np.float32)` inside bf16_bits). Doing
//     the division in float here would round differently on some inputs and change a bf16 bit.
//   * the codes divide by the *bf16-rounded* scale, not by the exact one: Python rounds the scale to
//     bf16 first, decodes it back, and only then quantizes. Using the exact scale puts occasional
//     codes one step off.
#include "q4nx_encode.h"

#include "pack.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace onebit::npu::q4nx {
namespace {

constexpr int kRows = 32;   // q4nx::kRows
constexpr int kCols = 256;  // q4nx::kCols
constexpr int kGroup = 32;  // one scale per 32 columns

int8_t to_i8_clamped(float v) {
    // std::rint is round-half-to-even under the default rounding mode, which is np.rint.
    const float r = std::rint(v);
    if (r > 127.0f) return 127;
    if (r < -127.0f) return -127;
    return static_cast<int8_t>(r);
}

}  // namespace

void encode_q8_tiles(const float* w, int n, int k, std::vector<uint8_t>& out) {
    if (!w) throw std::runtime_error("encode_q8_tiles: null weights");
    if (n <= 0 || k <= 0) throw std::runtime_error("encode_q8_tiles: empty shape");
    if (n % kRows) throw std::runtime_error("encode_q8_tiles: N % 32 != 0");
    if (k % kCols) throw std::runtime_error("encode_q8_tiles: K % 256 != 0");

    const int rt = n / kRows;   // tile rows
    const int kt = k / kCols;   // tile columns
    out.assign(size_t(rt) * size_t(kt) * q8_chunk_bytes(), 0);
    uint8_t* tile = out.data();

    for (int r = 0; r < n; ++r) {
        const float* row = w + size_t(r) * size_t(k);
        const int tr = r / kRows;
        const int rr = r % kRows;
        for (int c = 0; c < k; c += kGroup) {
            const int tc = c / kCols;
            const int cc = c % kCols;          // column inside the tile
            const int g = cc / kGroup;         // scale slot inside the tile

            float absmax = 0.0f;
            for (int j = 0; j < kGroup; ++j) {
                const float a = std::fabs(row[c + j]);
                if (a > absmax) absmax = a;
            }
            // numpy: (float32 absmax / 127.0) in double, then float32, then bf16 round-to-even.
            const float scale32 = static_cast<float>(static_cast<double>(absmax) / 127.0);
            const uint16_t bits = f32_to_bf16(scale32);
            const float safe = bf16_to_f32(bits);  // codes divide by the bf16-rounded scale
            const float div = safe > 0.0f ? safe : 1.0f;

            uint8_t* chunk = tile + (size_t(tr) * size_t(kt) + size_t(tc)) * q8_chunk_bytes();
            // 256 bf16 scales at g*32 + r: two bytes each, little-endian like the container.
            const size_t soff = size_t(g) * size_t(kRows) + size_t(rr);
            chunk[2 * soff] = static_cast<uint8_t>(bits & 0xFF);
            chunk[2 * soff + 1] = static_cast<uint8_t>(bits >> 8);

            for (int j = 0; j < kGroup; ++j) {
                const int8_t code = to_i8_clamped(row[c + j] / div);
                // int8 codes at 512 + (column)*32 + row.
                chunk[512 + size_t(cc + j) * size_t(kRows) + size_t(rr)] = static_cast<uint8_t>(code);
            }
        }
    }
}

}  // namespace onebit::npu::q4nx
