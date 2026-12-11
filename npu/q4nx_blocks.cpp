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
// engine#3848 item 3, step 3c (front): twin of tools/q4nx_pack.py's bf16_bits/from_bf16/
// quantize_q4_1 and tools/gguf_to_q4nx.py's split_q4_0/split_q4_1.
#include "q4nx_blocks.h"

#include <cmath>
#include <cstring>

namespace q4nx {
namespace {

constexpr uint64_t kGroup = 32;

// The converter's rounding: `(u + 0x7FFF + ((u >> 16) & 1)) >> 16`, i.e. round to nearest even on the
// 16 bits being discarded. A carry out of the mantissa propagates into the exponent, which is what makes
// a value just below a power of two round up to it -- and what makes the codes computed against the
// rounded scale the same codes the converter writes.
inline uint16_t round_to_bf16(uint32_t u) {
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline uint32_t float_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

}  // namespace

uint16_t bf16_bits(float x) { return round_to_bf16(float_bits(x)); }

float from_bf16(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float          f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    if (exp == 0) {
        if (mant == 0) {
            return from_bf16(static_cast<uint16_t>(sign >> 16));  // +/- 0
        }
        // subnormal: mant * 2^-24, normalised (engine#3857's off-by-one in app/hf2gguf.cpp is why this
        // branch is written out rather than shifted)
        uint32_t m = mant;
        int32_t  e = 0;
        while ((m & 0x400u) == 0) {
            m <<= 1;
            ++e;
        }
        const uint32_t u = sign | static_cast<uint32_t>((127 - 14 - e) << 23) | ((m & 0x3ffu) << 13);
        float          f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
    if (exp == 0x1fu) {
        float f;
        if (mant == 0) {
            const uint32_t u = sign | 0x7f800000u;
            std::memcpy(&f, &u, sizeof(f));
        } else {
            // a NaN payload: keep it a NaN, the converter's f16->f32 does not preserve the payload either
            const uint32_t u = sign | 0x7fc00000u;
            std::memcpy(&f, &u, sizeof(f));
        }
        return f;
    }
    const uint32_t u = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    float          f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool quantize_q4_1(const std::vector<float> & w, uint64_t n, uint64_t k, Parts & out, std::string & err) {
    if (k == 0 || k % kGroup != 0) {
        err = "quantize_q4_1: k (" + std::to_string(k) + ") is not a multiple of 32";
        return false;
    }
    if (w.size() != n * k) {
        err = "quantize_q4_1: " + std::to_string(w.size()) + " values for " + std::to_string(n) + " x " +
              std::to_string(k);
        return false;
    }
    const uint64_t groups = k / kGroup;
    out.n     = n;
    out.k     = k;
    out.codes.assign(static_cast<size_t>(n * k), 0);
    out.scale.assign(static_cast<size_t>(n * groups), 0.0f);
    out.zero.assign(static_cast<size_t>(n * groups), 0.0f);

    for (uint64_t r = 0; r < n; ++r) {
        for (uint64_t g = 0; g < groups; ++g) {
            const float * src = w.data() + static_cast<size_t>(r * k + g * kGroup);
            float         lo = src[0], hi = src[0];
            for (uint64_t j = 1; j < kGroup; ++j) {
                lo = src[j] < lo ? src[j] : lo;
                hi = src[j] > hi ? src[j] : hi;
            }
            // the container stores scale and zero as bf16, so the codes have to be computed against the
            // ROUNDED values -- see this file's header
            const float zero  = from_bf16(bf16_bits(lo));
            const float scale = from_bf16(bf16_bits((hi - lo) / 15.0f));
            // np.where(scale > 0, scale, 1.0): a constant group (hi == lo) divides by 1 and lands on code 0
            const float safe = scale > 0.0f ? scale : 1.0f;
            out.scale[static_cast<size_t>(r * groups + g)] = scale;
            out.zero[static_cast<size_t>(r * groups + g)]  = zero;
            uint8_t * dst = out.codes.data() + static_cast<size_t>(r * k + g * kGroup);
            for (uint64_t j = 0; j < kGroup; ++j) {
                // np.rint is round-half-to-even, and rintf's default mode is the same
                const float  v = std::rint((src[j] - zero) / safe);
                const float  c = v < 0.0f ? 0.0f : (v > 15.0f ? 15.0f : v);
                dst[j]         = static_cast<uint8_t>(c);
            }
        }
    }
    return true;
}

namespace {

// The two exact splits share one block walk: `block_bytes` wide, `qs_offset` to the nibble bytes, and
// the two f16 parameters at the start.
bool split_q4_common(const std::vector<uint8_t> & raw, uint64_t n, uint64_t k, uint64_t block_bytes,
                     uint64_t qs_offset, bool has_zero, Parts & out, std::string & err) {
    if (k == 0 || k % kGroup != 0) {
        err = "split: k (" + std::to_string(k) + ") is not a multiple of 32";
        return false;
    }
    const uint64_t groups = k / kGroup;
    if (raw.size() != n * groups * block_bytes) {
        err = "split: " + std::to_string(raw.size()) + " bytes for " + std::to_string(n) + " x " +
              std::to_string(k) + " in " + std::to_string(block_bytes) + "-byte blocks";
        return false;
    }
    out.n     = n;
    out.k     = k;
    out.codes.assign(static_cast<size_t>(n * k), 0);
    out.scale.assign(static_cast<size_t>(n * groups), 0.0f);
    out.zero.assign(static_cast<size_t>(n * groups), 0.0f);

    for (uint64_t r = 0; r < n; ++r) {
        for (uint64_t g = 0; g < groups; ++g) {
            const uint8_t * blk = raw.data() + static_cast<size_t>((r * groups + g) * block_bytes);
            const float     d   = f16_to_f32(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
            // Q4_0 has no zero point and its code is offset by 8: `zero = -8*d`, scale = d.
            const float m = has_zero ? f16_to_f32(static_cast<uint16_t>(blk[2] | (blk[3] << 8))) : -8.0f * d;
            out.scale[static_cast<size_t>(r * groups + g)] = d;
            out.zero[static_cast<size_t>(r * groups + g)]  = m;
            const uint8_t * qs = blk + qs_offset;
            uint8_t *       dst = out.codes.data() + static_cast<size_t>(r * k + g * kGroup);
            // the converter's order: the 16 LOW nibbles first, then the 16 HIGH nibbles
            for (uint64_t j = 0; j < 16; ++j) {
                dst[j]      = static_cast<uint8_t>(qs[j] & 0x0fu);
                dst[16 + j] = static_cast<uint8_t>(qs[j] >> 4);
            }
        }
    }
    return true;
}

}  // namespace

bool split_q4_0(const std::vector<uint8_t> & raw, uint64_t n, uint64_t k, Parts & out, std::string & err) {
    return split_q4_common(raw, n, k, 18, 2, false, out, err);
}

bool split_q4_1(const std::vector<uint8_t> & raw, uint64_t n, uint64_t k, Parts & out, std::string & err) {
    return split_q4_common(raw, n, k, 20, 4, true, out, err);
}

bool split_q4_k(const std::vector<uint8_t> & raw, uint64_t n, uint64_t k, Parts & out, std::string & err) {
    constexpr uint64_t kBlockBytes = 144;  // f16 d, f16 dmin, 12 bytes of 6-bit sc/mn, 128 bytes of codes
    constexpr uint64_t kBlockWidth = 256;  // one block covers 256 columns = 8 groups of 32
    if (k == 0 || k % kBlockWidth != 0) {
        err = "split_q4_k: k (" + std::to_string(k) + ") is not a multiple of 256";
        return false;
    }
    const uint64_t blocks = k / kBlockWidth;
    if (raw.size() != n * blocks * kBlockBytes) {
        err = "split_q4_k: " + std::to_string(raw.size()) + " bytes for " + std::to_string(n) + " x " +
              std::to_string(k) + " in " + std::to_string(kBlockBytes) + "-byte blocks";
        return false;
    }
    out.n = n;
    out.k = k;
    out.codes.assign(static_cast<size_t>(n * k), 0);
    out.scale.assign(static_cast<size_t>(n * k / kGroup), 0.0f);
    out.zero.assign(static_cast<size_t>(n * k / kGroup), 0.0f);

    for (uint64_t r = 0; r < n; ++r) {
        for (uint64_t blk = 0; blk < blocks; ++blk) {
            const uint8_t * b = raw.data() + static_cast<size_t>((r * blocks + blk) * kBlockBytes);
            const float     d    = f16_to_f32(static_cast<uint16_t>(b[0] | (b[1] << 8)));
            const float     dmin = f16_to_f32(static_cast<uint16_t>(b[2] | (b[3] << 8)));
            uint16_t        s[12];
            for (int i = 0; i < 12; ++i) {
                s[i] = b[4 + i];
            }
            // eight 6-bit scales and eight 6-bit mins, packed three bytes per pair-group:
            //   sc[0..3] = low 6 of s[0..3]          mn[0..3] = low 6 of s[4..7]
            //   sc[4..7] = low 4 of s[8..11] | high 2 of s[0..3] << 4
            //   mn[4..7] = high 4 of s[8..11] | high 2 of s[4..7] << 4
            uint16_t sc[8], mn[8];
            for (int i = 0; i < 4; ++i) {
                sc[i]     = static_cast<uint16_t>(s[i] & 63u);
                mn[i]     = static_cast<uint16_t>(s[4 + i] & 63u);
                sc[4 + i] = static_cast<uint16_t>((s[8 + i] & 0x0fu) | ((s[i] >> 6) << 4));
                mn[4 + i] = static_cast<uint16_t>((s[8 + i] >> 4) | ((s[4 + i] >> 6) << 4));
            }
            for (int g = 0; g < 8; ++g) {
                const uint64_t gi = r * (k / kGroup) + blk * 8 + static_cast<uint64_t>(g);
                out.scale[static_cast<size_t>(gi)] = d * static_cast<float>(sc[g]);
                out.zero[static_cast<size_t>(gi)]  = -dmin * static_cast<float>(mn[g]);
            }
            // the 128 code bytes are four chunks of 32 bytes = 64 columns each: the converter reads the
            // chunk's 32 LOW nibbles and then its 32 HIGH nibbles (np.stack along the nibble axis), so the
            // high nibbles are NOT interleaved with the lows -- measured against the converter, not read
            const uint8_t * qs = b + 16;
            uint8_t *       dst = out.codes.data() + static_cast<size_t>(r * k + blk * kBlockWidth);
            for (uint64_t c = 0; c < 4; ++c) {
                for (uint64_t j = 0; j < 32; ++j) {
                    const uint8_t byte = qs[c * 32 + j];
                    dst[c * 64 + j]      = static_cast<uint8_t>(byte & 0x0fu);
                    dst[c * 64 + 32 + j] = static_cast<uint8_t>(byte >> 4);
                }
            }
        }
    }
    return true;
}

}  // namespace q4nx
