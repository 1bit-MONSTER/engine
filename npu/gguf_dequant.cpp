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
// engine#3848 item 3, step 3c (middle): GGUF quantised blocks -> f32.
//
// Each decoder below is transcribed from the layout's own definition, and every one of them is gated on
// `gguf.quants.dequantize` for the same bytes (tests/q4nx_dequant_test.cpp): two of these layouts have
// orders that are easy to get backwards (Q4_K's nibbles, Q6_K's scale per 16 values inside a 128-value
// half), so "looks like upstream" is not the standard this file is held to.
#include "gguf_dequant.h"

#include <cstring>

#include "q4nx_blocks.h"  // f16_to_f32/from_bf16

namespace q4nx {
namespace {

constexpr uint64_t kQK = 256;

uint64_t type_block_elems(uint32_t t) {
    switch (t) {
        case kTypeF32:
        case kTypeF16:
        case kTypeBF16: return 1;
        case kTypeQ4_0: return 32;
        case kTypeQ4_1: return 32;
        case kTypeQ8_0: return 32;
        case kTypeQ4_K: return kQK;
        case kTypeQ6_K: return kQK;
        default: return 0;
    }
}

uint64_t type_block_bytes(uint32_t t) {
    switch (t) {
        case kTypeF32: return 4;
        case kTypeF16: return 2;
        case kTypeBF16: return 2;
        case kTypeQ4_0: return 18;   // f16 d + 16 bytes of nibbles
        case kTypeQ4_1: return 20;   // f16 d, f16 m + 16 bytes of nibbles
        case kTypeQ8_0: return 34;   // f16 d + 32 int8
        case kTypeQ4_K: return 144;  // f16 d, f16 dmin, 12 bytes of 6-bit sc/mn, 128 bytes of nibbles
        case kTypeQ6_K: return 210;  // 128 bytes low 4 bits, 64 bytes high 2, 16 int8 scales, f16 d
        default: return 0;
    }
}

const char * type_name(uint32_t t) {
    switch (t) {
        case kTypeF32: return "F32";
        case kTypeF16: return "F16";
        case kTypeBF16: return "BF16";
        case kTypeQ4_0: return "Q4_0";
        case kTypeQ4_1: return "Q4_1";
        case kTypeQ8_0: return "Q8_0";
        case kTypeQ4_K: return "Q4_K";
        case kTypeQ6_K: return "Q6_K";
        default: return "unknown";
    }
}

float f16_at(const uint8_t * p) { return f16_to_f32(static_cast<uint16_t>(p[0] | (p[1] << 8))); }

// Q4_K's two 6-bit fields, from the same 12 packed bytes the split in q4nx_blocks unpacks: three bytes
// per pair-group, low 4 bits of the third byte for the scale, high 4 for the min, and the top 2 bits of
// the first two bytes extend each to 6 bits.
void q4_k_scale_min(const uint8_t * s, int j, uint8_t & sc, uint8_t & mn) {
    if (j < 4) {
        sc = static_cast<uint8_t>(s[j] & 63u);
        mn = static_cast<uint8_t>(s[j + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((s[j + 4] & 0x0fu) | ((s[j - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
    }
}

}  // namespace

bool dequant_layout(uint32_t ggml_type, uint64_t & block_elems, uint64_t & block_bytes, std::string & err) {
    block_elems = type_block_elems(ggml_type);
    block_bytes = type_block_bytes(ggml_type);
    if (block_elems == 0) {
        err = "ggml type " + std::to_string(ggml_type) + " is not a type this repack decodes";
        return false;
    }
    return true;
}

bool dequantize(uint32_t ggml_type, const uint8_t * raw, size_t bytes, uint64_t n_elements,
                std::vector<float> & out, std::string & err) {
    uint64_t block_elems = 0, block_bytes = 0;
    if (!dequant_layout(ggml_type, block_elems, block_bytes, err)) {
        return false;
    }
    if (n_elements % block_elems != 0) {
        err = std::string(type_name(ggml_type)) + ": " + std::to_string(n_elements) +
              " elements is not a whole number of " + std::to_string(block_elems) + "-element blocks";
        return false;
    }
    const uint64_t blocks = n_elements / block_elems;
    if (bytes != blocks * block_bytes) {
        err = std::string(type_name(ggml_type)) + ": " + std::to_string(bytes) + " bytes for " +
              std::to_string(n_elements) + " elements in " + std::to_string(block_bytes) + "-byte blocks";
        return false;
    }

    out.assign(static_cast<size_t>(n_elements), 0.0f);
    for (uint64_t b = 0; b < blocks; ++b) {
        const uint8_t * blk = raw + b * block_bytes;
        float *         y   = out.data() + b * block_elems;
        switch (ggml_type) {
            case kTypeF32:
                std::memcpy(y, blk, sizeof(float));
                break;
            case kTypeF16:
                y[0] = f16_at(blk);
                break;
            case kTypeBF16:
                y[0] = from_bf16(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
                break;
            case kTypeQ4_0: {
                const float d = f16_at(blk);
                for (int j = 0; j < 16; ++j) {
                    y[j]      = d * static_cast<float>(static_cast<int>(blk[2 + j] & 0x0fu) - 8);
                    y[16 + j] = d * static_cast<float>(static_cast<int>(blk[2 + j] >> 4) - 8);
                }
                break;
            }
            case kTypeQ4_1: {
                const float d = f16_at(blk);
                const float m = f16_at(blk + 2);
                for (int j = 0; j < 16; ++j) {
                    y[j]      = d * static_cast<float>(blk[4 + j] & 0x0fu) + m;
                    y[16 + j] = d * static_cast<float>(blk[4 + j] >> 4) + m;
                }
                break;
            }
            case kTypeQ8_0: {
                const float d = f16_at(blk);
                for (int j = 0; j < 32; ++j) {
                    y[j] = d * static_cast<float>(static_cast<int8_t>(blk[2 + j]));
                }
                break;
            }
            case kTypeQ4_K: {
                const float d    = f16_at(blk);
                const float dmin = f16_at(blk + 2);
                const uint8_t * sc = blk + 4;
                const uint8_t * qs = blk + 16;  // 128 bytes = four 32-byte chunks of 64 values
                // A 32-byte chunk is one 64-value span read as two 32-value groups: the chunk's 32 LOW
                // nibbles are group 2c and its 32 HIGH nibbles are group 2c+1. (My first version here
                // assumed 16 bytes per group with the halves interleaved, i.e. the arrangement I
                // remembered from the C decoder; the golden disagreed on real blocks and the C decoder
                // turned out to agree with gguf-py exactly -- see this file's git history.)
                for (int c = 0; c < 4; ++c) {
                    for (int h = 0; h < 2; ++h) {
                        const int g = 2 * c + h;
                        uint8_t   s = 0, m = 0;
                        q4_k_scale_min(sc, g, s, m);
                        const float d1 = d * static_cast<float>(s);
                        const float m1 = -dmin * static_cast<float>(m);
                        for (int j = 0; j < 32; ++j) {
                            const uint8_t byte = qs[c * 32 + j];
                            const uint8_t code = h == 0 ? static_cast<uint8_t>(byte & 0x0fu)
                                                        : static_cast<uint8_t>(byte >> 4);
                            y[g * 32 + j] = d1 * static_cast<float>(code) + m1;
                        }
                    }
                }
                break;
            }
            case kTypeQ6_K: {
                // 128 values per half: 32 low bytes, 32 more for the other 4-bit plane, then 2 bits
                // each from qh; the scale advances by 8 per half and is picked by l/16
                const float     d  = f16_at(blk + 208);
                const uint8_t * ql = blk;
                const uint8_t * qh = blk + 128;
                const int8_t *  sc = reinterpret_cast<const int8_t *>(blk + 192);
                for (int half = 0; half < 2; ++half) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = (static_cast<int>(ql[l] & 0x0fu) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = (static_cast<int>(ql[l + 32] & 0x0fu) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = (static_cast<int>(ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = (static_cast<int>(ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[half * 128 + l]        = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                        y[half * 128 + l + 32]   = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                        y[half * 128 + l + 64]   = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                        y[half * 128 + l + 96]   = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
                break;
            }
            default:
                err = std::string("ggml type ") + std::to_string(ggml_type) + " is not decoded";
                return false;
        }
    }
    return true;
}

}  // namespace q4nx
