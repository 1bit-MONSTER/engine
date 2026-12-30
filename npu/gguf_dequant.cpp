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
// Every decoder below is a transcription of ggml's own `dequantize_row_*` in
// third_party/llama.cpp/ggml/src/ggml-quants.c (the reference the converter and every backend agree
// with), not of the CFG/Ghidra output: the layouts are block-size-defined and the code is the spec.
// Every type is covered: gguf-py's own dequantise (tests/golden/q4nx_dequant, 30 types) is the oracle
// where it has a decoder; Q8_1/Q8_K and the local types (PrismML PQ2_0/PTQ1_0, ROCmFP4 pair) are
// pinned by an oracle transcribed from their format specs; C1_G16 (45/46) is row-decoded via
// dequantize_c1_g16_row (it needs .c1_rows/.c1_table; gated against tools/ciru_c1.py) and the
// per-block dequantize refuses it with that reason.
//
// The types a repack meets on the files this engine ships are F32/Q4_K/Q6_K; the rest are here so a
// repack of any GGUF the loader accepts does not stop at "type 23 is not decoded".
#include "gguf_dequant.h"

#include <cmath>
#include <cstring>

#include "gguf_dequant_tables.h"  // kmask_iq2xs/ksigns_iq2xs/iq*_grid/kvalues_*
#include "q4nx_blocks.h"          // f16_to_f32/from_bf16

namespace q4nx {
namespace {

constexpr uint64_t kQK = 256;

uint64_t type_block_elems(uint32_t t) {
    switch (t) {
        case kTypeF32:
        case kTypeF16:
        case kTypeBF16: return 1;
        case kTypeQ1_0: return 128;
        case kTypeQ2_0: return 64;
        case kTypeROCMFP4:
        case kTypeROCMFP4_FAST: return 32;
        case kTypePQ2_0:
        case kTypePTQ1_0: return 128;
        case kTypeQ4_0:
        case kTypeQ4_1:
        case kTypeQ5_0:
        case kTypeQ5_1:
        case kTypeQ8_0:
        case kTypeQ8_1: return 32;
        case kTypeMXFP4: return 32;
        case kTypeNVFP4: return 64;
        case kTypeQ2_K:
        case kTypeQ3_K:
        case kTypeQ4_K:
        case kTypeQ5_K:
        case kTypeQ6_K:
        case kTypeQ8_K: return kQK;
        case kTypeTQ1_0:
        case kTypeTQ2_0: return kQK;
        case kTypeIQ2_XXS:
        case kTypeIQ2_XS:
        case kTypeIQ2_S:
        case kTypeIQ3_XXS:
        case kTypeIQ3_S:
        case kTypeIQ4_XS:
        case kTypeIQ1_S:
        case kTypeIQ1_M: return kQK;
        case kTypeIQ4_NL: return 32;
        default: return 0;
    }
}

uint64_t type_block_bytes(uint32_t t) {
    switch (t) {
        case kTypeF32: return 4;
        case kTypeF16: return 2;
        case kTypeBF16: return 2;
        case kTypeQ1_0: return 2 + 128 / 8;              // f16 d + 16 bytes of 1-bit
        case kTypeQ2_0: return 2 + 64 / 4;               // f16 d + 16 bytes of 2-bit
        case kTypeQ4_0: return 18;
        case kTypeQ4_1: return 20;
        case kTypeQ5_0: return 22;                       // f16 d + 4 qh + 16 bytes
        case kTypeQ5_1: return 24;                       // f16 d,m + 4 qh + 16 bytes
        case kTypeQ8_0: return 34;
        case kTypeQ8_1: return 36;                       // f16 d,s + 32 int8
        case kTypeMXFP4: return 17;                      // u8 e + 16 bytes
        case kTypeNVFP4: return 4 + 32;                  // 4 ue4m3 scales + 32 bytes
        case kTypeQ2_K: return 84;                       // 2 f16 + 16 scales + 64 qs
        case kTypeQ3_K: return 110;                      // f16 + 32 qs + 32 hm + 12 scales
        case kTypeQ4_K: return 144;
        case kTypeQ5_K: return 176;                      // 2 f16 + 12 scales + 32 qh + 128 qs
        case kTypeQ6_K: return 210;
        case kTypeQ8_K: return 292;                      // f32 d + 256 int8 + 16 int16
        case kTypeTQ1_0: return 54;                      // f16 + 48 qs + 4 qh
        case kTypeTQ2_0: return 66;                      // f16 + 64 qs
        case kTypeIQ2_XXS: return 66;                    // f16 + 8 uint16
        case kTypeIQ2_XS: return 74;                     // f16 + 32 bytes qs + 8 scales
        case kTypeIQ2_S: return 82;                      // f16 + 64 qs + 8 qh + 8 scales
        case kTypeIQ3_XXS: return 98;                    // f16 + 96 bytes
        case kTypeIQ3_S: return 110;                     // f16 + 64 qs + 8 qh + 32 signs + 4 scales
        case kTypeIQ1_S: return 50;                      // f16 + 32 qs + 16 qh
        case kTypeIQ1_M: return 56;                      // f16 + 32 qs + 16 qh + 8 scales
        case kTypeIQ4_XS: return 136;                    // f16 + 2 scales_h + 4 scales_l + 128 qs
        case kTypeIQ4_NL: return 18;
        case kTypeROCMFP4: return 18;       // qs[16] + e[2]
        case kTypeROCMFP4_FAST: return 17;  // qs[16] + e
        case kTypePQ2_0: return 34;         // f16 + qs[32]
        case kTypePTQ1_0: return 28;        // qs[24] + qh[2] + f16
                     // f16 + 16 bytes
        default: return 0;
    }
}

const char * type_name(uint32_t t) {
    switch (t) {
        case kTypeF32: return "F32";
        case kTypeF16: return "F16";
        case kTypeBF16: return "BF16";
        case kTypeQ1_0: return "Q1_0";
        case kTypeQ2_0: return "Q2_0";
        case kTypeQ4_0: return "Q4_0";
        case kTypeQ4_1: return "Q4_1";
        case kTypeQ5_0: return "Q5_0";
        case kTypeQ5_1: return "Q5_1";
        case kTypeQ8_0: return "Q8_0";
        case kTypeQ8_1: return "Q8_1";
        case kTypeMXFP4: return "MXFP4";
        case kTypeNVFP4: return "NVFP4";
        case kTypeQ2_K: return "Q2_K";
        case kTypeQ3_K: return "Q3_K";
        case kTypeQ4_K: return "Q4_K";
        case kTypeQ5_K: return "Q5_K";
        case kTypeQ6_K: return "Q6_K";
        case kTypeQ8_K: return "Q8_K";
        case kTypeTQ1_0: return "TQ1_0";
        case kTypeTQ2_0: return "TQ2_0";
        case kTypeIQ2_XXS: return "IQ2_XXS";
        case kTypeIQ2_XS: return "IQ2_XS";
        case kTypeIQ2_S: return "IQ2_S";
        case kTypeIQ3_XXS: return "IQ3_XXS";
        case kTypeIQ3_S: return "IQ3_S";
        case kTypeIQ4_XS: return "IQ4_XS";
        case kTypeIQ4_NL: return "IQ4_NL";
        case kTypeIQ1_S: return "IQ1_S";
        case kTypeIQ1_M: return "IQ1_M";
        case kTypeROCMFP4: return "Q4_0_ROCMFP4";
        case kTypeROCMFP4_FAST: return "Q4_0_ROCMFP4_FAST";
        case kTypePQ2_0: return "PQ2_0";
        case kTypePTQ1_0: return "PTQ1_0";
        case kTypeC1_G16_K2048: return "C1_G16_K2048";
        case kTypeC1_G16_K512: return "C1_G16_K512";
        default: return "unknown";
    }
}

float f16_at(const uint8_t * p) { return f16_to_f32(static_cast<uint16_t>(p[0] | (p[1] << 8))); }

// --- helpers copied from ggml-impl.h / ggml-quants.c (the exact bits matter) -------------------------

// ggml_e8m0_to_fp32_half: 0.5 * 2^(e-127), what MXFP4's u8 scale means with the doubled E2M1 table.
float e8m0_half(uint8_t x) {
    uint32_t bits;
    if (x < 2) {
        bits = 0x00200000u << x;
    } else {
        bits = static_cast<uint32_t>(x - 1) << 23;
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ggml_ue4m3_to_fp32: unsigned 4-exp/3-mantissa, returned * 0.5 to match the doubled kvalues_fp4.
float ue4m3_half(uint8_t x) {
    if (x == 0 || x == 0x7f) return 0.0f;
    const int exp = (x >> 3) & 0xf;
    const int man = x & 7;
    float raw;
    if (exp == 0) raw = std::ldexp(static_cast<float>(man), -9);
    else          raw = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    return raw * 0.5f;
}

// ggml's get_scale_min_k4: the two 6-bit fields of Q4_K/Q5_K's 12 packed scale bytes. (The q4nx
// container stores these as plain bf16 scale/zero; q4nx_blocks.cpp splits this packing instead.)
inline void scale_min_k4(int j, const uint8_t * s, uint8_t & sc, uint8_t & mn) {
    if (j < 4) {
        sc = static_cast<uint8_t>(s[j] & 63u);
        mn = static_cast<uint8_t>(s[j + 4] & 63u);
    } else {
        sc = static_cast<uint8_t>((s[j + 4] & 0x0fu) | ((s[j - 4] >> 6) << 4));
        mn = static_cast<uint8_t>((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
    }
}

// --- per-type decoders (one block) -----------------------------------------------------------------

void dec_f32(const uint8_t * blk, float * y) { std::memcpy(y, blk, sizeof(float)); }
void dec_f16(const uint8_t * blk, float * y) { y[0] = f16_at(blk); }
void dec_bf16(const uint8_t * blk, float * y) {
    y[0] = from_bf16(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
}

void dec_q1_0(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    const uint8_t * qs = blk + 2;
    for (int j = 0; j < 128; ++j) {
        const int bit = (qs[j / 8] >> (j % 8)) & 1;
        y[j] = bit ? d : -d;
    }
}

void dec_q2_0(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    const uint8_t * qs = blk + 2;
    for (int j = 0; j < 64; ++j) {
        const int q = (qs[j / 4] >> ((j % 4) * 2)) & 3;
        y[j] = static_cast<float>(q - 1) * d;  // 00=-1, 01=0, 10=+1, 11=+2
    }
}

void dec_q4_0(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    for (int j = 0; j < 16; ++j) {
        y[j]      = d * static_cast<float>(static_cast<int>(blk[2 + j] & 0x0fu) - 8);
        y[16 + j] = d * static_cast<float>(static_cast<int>(blk[2 + j] >> 4) - 8);
    }
}

void dec_q4_1(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    const float m = f16_at(blk + 2);
    for (int j = 0; j < 16; ++j) {
        y[j]      = d * static_cast<float>(blk[4 + j] & 0x0fu) + m;
        y[16 + j] = d * static_cast<float>(blk[4 + j] >> 4) + m;
    }
}

void dec_q5_0(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    const uint8_t * qh = blk + 2;
    const uint8_t * qs = blk + 6;
    uint32_t qhv;
    std::memcpy(&qhv, qh, sizeof(qhv));
    for (int j = 0; j < 16; ++j) {
        const uint8_t xh0 = static_cast<uint8_t>(((qhv >> (j + 0)) << 4) & 0x10);
        const uint8_t xh1 = static_cast<uint8_t>(((qhv >> (j + 12))) & 0x10);
        const int32_t x0 = (static_cast<int32_t>(qs[j] & 0x0f) | xh0) - 16;
        const int32_t x1 = (static_cast<int32_t>(qs[j] >> 4) | xh1) - 16;
        y[j]      = x0 * d;
        y[16 + j] = x1 * d;
    }
}

void dec_q5_1(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    const float m = f16_at(blk + 2);
    const uint8_t * qh = blk + 4;
    const uint8_t * qs = blk + 8;
    uint32_t qhv;
    std::memcpy(&qhv, qh, sizeof(qhv));
    for (int j = 0; j < 16; ++j) {
        const uint8_t xh0 = static_cast<uint8_t>(((qhv >> (j + 0)) << 4) & 0x10);
        const uint8_t xh1 = static_cast<uint8_t>(((qhv >> (j + 12))) & 0x10);
        const int x0 = (qs[j] & 0x0f) | xh0;
        const int x1 = (qs[j] >> 4) | xh1;
        y[j]      = x0 * d + m;
        y[16 + j] = x1 * d + m;
    }
}

void dec_q8_0(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    for (int j = 0; j < 32; ++j) y[j] = d * static_cast<float>(static_cast<int8_t>(blk[2 + j]));
}

void dec_q8_1(const uint8_t * blk, float * y) {
    // ggml's own dequantize_row_q8_1 is commented out; the layout is a q8_0 with an extra s, and the
    // s is a precomputed sum, so the value is d * q like Q8_0.
    const float d = f16_at(blk);
    for (int j = 0; j < 32; ++j) y[j] = d * static_cast<float>(static_cast<int8_t>(blk[4 + j]));
}

void dec_mxfp4(const uint8_t * blk, float * y) {
    const float d = e8m0_half(blk[0]);
    for (int j = 0; j < 16; ++j) {
        y[j]      = static_cast<float>(kvalues_fp4[blk[1 + j] & 0x0f]) * d;
        y[16 + j] = static_cast<float>(kvalues_fp4[blk[1 + j] >> 4]) * d;
    }
}

void dec_nvfp4(const uint8_t * blk, float * y) {
    for (int s = 0; s < 4; ++s) {
        const float d = ue4m3_half(blk[s]);
        const uint8_t * qs = blk + 4 + s * 8;
        float * yb = y + s * 16;
        for (int j = 0; j < 8; ++j) {
            yb[j]      = static_cast<float>(kvalues_fp4[qs[j] & 0x0f]) * d;
            yb[j + 8]  = static_cast<float>(kvalues_fp4[qs[j] >> 4]) * d;
        }
    }
}

void dec_q2_K(const uint8_t * blk, float * y) {
    // layout: scales[16], qs[64], d (f16), dmin (f16)
    const uint8_t * scales = blk;
    const uint8_t * qs = blk + 16;
    const float d = f16_at(blk + 80);
    const float dmin = f16_at(blk + 82);
    for (int half = 0; half < 2; ++half) {
        const uint8_t * q = qs + half * 32;
        for (int j = 0; j < 4; ++j) {
            const int shift = 2 * j;
            for (int h = 0; h < 2; ++h) {
                const int g = half * 8 + j * 2 + h;   // group index, 16 values each
                const float dl = d * static_cast<float>(scales[g] & 0xf);
                const float ml = dmin * static_cast<float>(scales[g] >> 4);
                const uint8_t * qq = q + h * 16;
                for (int l = 0; l < 16; ++l)
                    y[g * 16 + l] = dl * static_cast<float>((qq[l] >> shift) & 3) - ml;
            }
        }
    }
}

void dec_q3_K(const uint8_t * blk, float * y) {
    // layout: hmask[32], qs[64], scales[12], d (f16). Index arithmetic is gguf-py's
    // Q3_K.dequantize_blocks reshapes put in flat form (see the comment above the loop).
    const uint8_t * hm = blk;
    const uint8_t * qs = blk + 32;
    const uint8_t * sc = blk + 96;
    const float d_all = f16_at(blk + 108);

    // bytes 0..7 give the LOW nibble of scale 0..7, then their HIGH nibble; the 4 high bytes
    // give bits 2*(i/4).. of scale i from byte 8 + (i&3).
    int8_t scales[16];
    for (int i = 0; i < 16; ++i) {
        const uint8_t lo = (sc[i < 8 ? i : i - 8] >> (i < 8 ? 0 : 4)) & 0x0f;
        const uint8_t hi = (sc[8 + (i & 3)] >> (2 * (i / 4))) & 0x03;
        scales[i] = static_cast<int8_t>((lo | (hi << 4)) - 32);
    }

    // A 16-value group g: ql is the 2 bits at shift 2*s of qs byte outer*32 + halfb*16 + l
    // (outer = g/8, s = (g%8)/2, halfb = g%2); qh is bit g/2 of hmask[halfb*16 + l], flipped.
    for (int g = 0; g < 16; ++g) {
        const float dl = d_all * static_cast<float>(scales[g]);
        const int outer = g / 8;
        const int s = (g % 8) / 2;
        const int halfb = g % 2;
        for (int l = 0; l < 16; ++l) {
            const uint8_t qbyte = qs[outer * 32 + halfb * 16 + l];
            const int ql = (qbyte >> (2 * s)) & 3;
            const int qh = (hm[halfb * 16 + l] >> (g / 2)) & 1;
            const int q = ql - ((qh ^ 1) << 2);
            y[g * 16 + l] = dl * static_cast<float>(q);
        }
    }
}

void dec_q4_K(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    const float mn = f16_at(blk + 2);
    const uint8_t * sc = blk + 4;
    const uint8_t * qs = blk + 16;  // 128 bytes = four 32-byte chunks of 64 values
    // chunk c: low nibbles of its 32 bytes are group 2c's 32 values, high nibbles group 2c+1's.
    // (ggml decodes q[l]&0xF for the first 32 and q[l]>>4 for the next 32 of a 64-value j-step.)
    for (int c = 0; c < 4; ++c) {
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * c + h;
            uint8_t s = 0, m = 0;
            scale_min_k4(g, sc, s, m);
            const float d1 = d * static_cast<float>(s);
            const float m1 = -mn * static_cast<float>(m);
            for (int j = 0; j < 32; ++j) {
                const uint8_t byte = qs[c * 32 + j];
                const uint8_t code = h == 0 ? static_cast<uint8_t>(byte & 0x0fu)
                                            : static_cast<uint8_t>(byte >> 4);
                y[g * 32 + j] = d1 * static_cast<float>(code) + m1;
            }
        }
    }
}

void dec_q5_K(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    const float mn = f16_at(blk + 2);
    const uint8_t * sc = blk + 4;      // 12 bytes
    const uint8_t * qh = blk + 16;     // 32 bytes
    const uint8_t * ql = blk + 48;     // 128 bytes
    uint8_t u1 = 1, u2 = 2;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t s0 = 0, m0 = 0, s1 = 0, m1 = 0;
        scale_min_k4(is + 0, sc, s0, m0);
        scale_min_k4(is + 1, sc, s1, m1);
        const float d1 = d * s0, mn1 = mn * m0;
        const float d2 = d * s1, mn2 = mn * m1;
        for (int l = 0; l < 32; ++l) {
            y[j + l] = d1 * ((ql[l] & 0xf) + (qh[l] & u1 ? 16 : 0)) - mn1;
            y[j + 32 + l] = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - mn2;
        }
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

void dec_q6_K(const uint8_t * blk, float * y) {
    // 128 values per half: 32 low bytes, 32 more for the other 4-bit plane, then 2 bits
    // each from qh; the scale advances by 8 per half and is picked by l/16
    const float d = f16_at(blk + 208);
    const uint8_t * ql = blk;
    const uint8_t * qh = blk + 128;
    const int8_t * sc = reinterpret_cast<const int8_t *>(blk + 192);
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
}

void dec_q8_K(const uint8_t * blk, float * y) {
    const float d = *reinterpret_cast<const float *>(blk);
    for (int j = 0; j < 256; ++j) y[j] = d * static_cast<float>(static_cast<int8_t>(blk[4 + j]));
}

void dec_tq1_0(const uint8_t * blk, float * y) {
    // layout: d (f16) at the END, qs[48] then qh[4]
    const float d = f16_at(blk + 52);
    const uint8_t * qs0 = blk;        // 32 bytes, 5 planes
    const uint8_t * qs1 = blk + 32;   // 16 bytes, 5 planes
    const uint8_t * qh = blk + 48;    // 4 bytes, 4 planes
    const uint8_t pow3_5[5] = {1, 3, 9, 27, 81};
    const uint8_t pow3_4[4] = {1, 3, 9, 27};
    for (int n = 0; n < 5; ++n)
        for (int m = 0; m < 32; ++m) {
            const uint8_t q = static_cast<uint8_t>(qs0[m] * pow3_5[n]);
            *y++ = static_cast<float>(static_cast<int16_t>((static_cast<uint16_t>(q) * 3) >> 8) - 1) * d;
        }
    for (int n = 0; n < 5; ++n)
        for (int m = 0; m < 16; ++m) {
            const uint8_t q = static_cast<uint8_t>(qs1[m] * pow3_5[n]);
            *y++ = static_cast<float>(static_cast<int16_t>((static_cast<uint16_t>(q) * 3) >> 8) - 1) * d;
        }
    for (int n = 0; n < 4; ++n)
        for (int m = 0; m < 4; ++m) {
            const uint8_t q = static_cast<uint8_t>(qh[m] * pow3_4[n]);
            *y++ = static_cast<float>(static_cast<int16_t>((static_cast<uint16_t>(q) * 3) >> 8) - 1) * d;
        }
}

void dec_tq2_0(const uint8_t * blk, float * y) {
    // layout: d (f16) at the END, qs[64]
    const float d = f16_at(blk + 64);
    const uint8_t * qs = blk;
    for (int j = 0; j < 64; j += 32) {
        for (int l = 0; l < 4; ++l) {
            for (int m = 0; m < 32; ++m) {
                const int q = (qs[j + m] >> (l * 2)) & 3;
                *y++ = static_cast<float>(q - 1) * d;
            }
        }
    }
}

// --- I-quants (ggml-quants.c dequantize_row_iq*) ---------------------------------------------------

void dec_iq2_xxs(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    const uint8_t * qs = blk + 2;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32[2];
        std::memcpy(aux32, qs + 8 * ib32, 8);
        const uint8_t * aux8 = reinterpret_cast<const uint8_t *>(aux32);
        const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t * grid = reinterpret_cast<const uint8_t *>(iq2xxs_grid + aux8[l]);
            const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
            for (int j = 0; j < 8; ++j)
                *y++ = db * static_cast<float>(grid[j]) * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f);
        }
    }
}

void dec_iq2_xs(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    const uint8_t * qs = blk + 2;            // 64 bytes: 32 uint16 grid idx (512-entry grid) + sign bits
    const uint8_t * scales = blk + 2 + 64;   // 8 bytes: 4-bit scale per 32-value group (8 groups)
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db[2] = {d * (0.5f + static_cast<float>(scales[ib32] & 0xf)) * 0.25f,
                             d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = static_cast<uint16_t>(qs[8 * ib32 + 2 * l] | (qs[8 * ib32 + 2 * l + 1] << 8));
            const uint8_t * grid = reinterpret_cast<const uint8_t *>(iq2xs_grid + (q & 511));
            const uint8_t signs = ksigns_iq2xs[q >> 9];
            for (int j = 0; j < 8; ++j)
                y[j] = db[l / 2] * static_cast<float>(grid[j]) * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f);
            y += 8;
        }
    }
}

void dec_iq2_s(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    const uint8_t * qs = blk + 2;              // 64 bytes
    const uint8_t * qh = qs + 64;              // 8 bytes
    const uint8_t * signs = qs + 32;           // QK_K/8 = 32 bytes into qs
    const uint8_t * scales = blk + 2 + 64 + 8; // 8 bytes at the end
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0 = d * (0.5f + static_cast<float>(scales[ib32] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(scales[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint16_t idx = static_cast<uint16_t>(qs[4 * ib32 + l] |
                                                       ((qh[ib32] << (8 - 2 * l)) & 0x300));
            const uint8_t * grid = reinterpret_cast<const uint8_t *>(iq2s_grid + idx);
            const uint8_t sg = signs[4 * ib32 + l];
            for (int j = 0; j < 8; ++j)
                *y++ = dl * static_cast<float>(grid[j]) * ((sg & kmask_iq2xs[j]) ? -1.f : 1.f);
        }
    }
}

void dec_iq3_xxs(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    const uint8_t * qs = blk + 2;               // 64 bytes, consumed 8 at a time (16 grid indices)
    const uint8_t * scales_and_signs = qs + 64; // 32 bytes: 4 bytes per 32-value group
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32;
        std::memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
            const uint8_t * g1 = reinterpret_cast<const uint8_t *>(iq3xxs_grid + qs[2 * l + 0]);
            const uint8_t * g2 = reinterpret_cast<const uint8_t *>(iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * static_cast<float>(g1[j]) * ((signs & kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                y[j + 4] = db * static_cast<float>(g2[j]) * ((signs & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
    }
}

void dec_iq3_s(const uint8_t * blk, float * y) {
    // layout: d (f16), qs[64], qh[8], signs[32], scales[4]. 64 grid indices (9 bits: qs byte
    // plus one qh bit), 4 values each = 256. Index b = qs[b] | bit(b%8 of qh[b/8]) << 8, and
    // group g = b/8 has scale (1 + 2*nibble of scales[g/2]), sign bit k of signs[g] flips the
    // value at 8g + k (flat mapping probed against gguf-py, then pinned by the golden).
    const float d = f16_at(blk);
    const uint8_t * qs = blk + 2;
    const uint8_t * qh = qs + 64;
    const uint8_t * signs = qh + 8;       // 32 bytes: 8 groups of 4 sign bytes
    const uint8_t * scales = signs + 32;  // 4 bytes: low/high nibble per pair of groups

    for (int g = 0; g < 8; ++g) {
        const float db = d * (1.0f + 2.0f * static_cast<float>((g % 2 == 0) ? (scales[g / 2] & 0xf)
                                                                            : (scales[g / 2] >> 4)));
        for (int k = 0; k < 4; ++k) {
            const int b = g * 8 + k * 2;
            const int idx0 = qs[b] | (((qh[b / 8] >> (b % 8)) & 1) << 8);
            const int idx1 = qs[b + 1] | (((qh[(b + 1) / 8] >> ((b + 1) % 8)) & 1) << 8);
            const uint8_t * g1 = reinterpret_cast<const uint8_t *>(iq3s_grid + idx0);
            const uint8_t * g2 = reinterpret_cast<const uint8_t *>(iq3s_grid + idx1);
            for (int j = 0; j < 4; ++j) y[g * 32 + k * 8 + j]     = db * static_cast<float>(g1[j]);
            for (int j = 0; j < 4; ++j) y[g * 32 + k * 8 + 4 + j] = db * static_cast<float>(g2[j]);
        }
    }
    for (int i = 0; i < 256; ++i) {
        if ((signs[i / 8] >> (i % 8)) & 1) y[i] = -y[i];
    }
}

void dec_iq1_s(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    const uint8_t * qs = blk + 2;             // 32 bytes
    const uint16_t * qh = reinterpret_cast<const uint16_t *>(blk + 2 + 32); // 16 bytes
    for (int ib = 0; ib < 8; ++ib) {
        const float dl = d * (2 * static_cast<float>((qh[ib] >> 12) & 7) + 1);
        const float delta = (qh[ib] & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; ++l) {
            const int8_t * grid = reinterpret_cast<const int8_t *>(iq1s_grid + (qs[l] | (((qh[ib] >> (3 * l)) & 7) << 8)));
            for (int j = 0; j < 8; ++j) y[j] = dl * (static_cast<float>(grid[j]) + delta);
            y += 8;
        }
        qs += 4;
    }
}

void dec_iq1_m(const uint8_t * blk, float * y) {
    const uint8_t * qs = blk;            // 32 bytes
    const uint8_t * qh = blk + 32;       // 16 bytes
    const uint8_t * sc_bytes = blk + 48; // 8 bytes of packed scales
    const uint16_t * sc = reinterpret_cast<const uint16_t *>(sc_bytes);
    const uint16_t d_bits = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                                  ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    const float d = f16_to_f32(d_bits);
    for (int ib = 0; ib < 8; ++ib) {
        const float dl1 = d * (2 * static_cast<float>((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);
        const float dl2 = d * (2 * static_cast<float>((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
        const uint16_t idx0 = static_cast<uint16_t>(qs[0] | ((qh[0] << 8) & 0x700));
        const uint16_t idx1 = static_cast<uint16_t>(qs[1] | ((qh[0] << 4) & 0x700));
        const uint16_t idx2 = static_cast<uint16_t>(qs[2] | ((qh[1] << 8) & 0x700));
        const uint16_t idx3 = static_cast<uint16_t>(qs[3] | ((qh[1] << 4) & 0x700));
        const float d0 = (qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
        const float d1 = (qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
        const float d2 = (qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
        const float d3 = (qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
        const int8_t * g0 = reinterpret_cast<const int8_t *>(iq1s_grid + idx0);
        const int8_t * g1 = reinterpret_cast<const int8_t *>(iq1s_grid + idx1);
        const int8_t * g2 = reinterpret_cast<const int8_t *>(iq1s_grid + idx2);
        const int8_t * g3 = reinterpret_cast<const int8_t *>(iq1s_grid + idx3);
        for (int j = 0; j < 8; ++j) y[j]      = dl1 * (static_cast<float>(g0[j]) + d0);
        for (int j = 0; j < 8; ++j) y[8 + j]  = dl1 * (static_cast<float>(g1[j]) + d1);
        for (int j = 0; j < 8; ++j) y[16 + j] = dl2 * (static_cast<float>(g2[j]) + d2);
        for (int j = 0; j < 8; ++j) y[24 + j] = dl2 * (static_cast<float>(g3[j]) + d3);
        y += 32;
        qs += 4;
        qh += 2;
    }
}

void dec_iq4_nl(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    for (int j = 0; j < 16; ++j) {
        y[j]      = d * static_cast<float>(kvalues_iq4nl[blk[2 + j] & 0xf]);
        y[16 + j] = d * static_cast<float>(kvalues_iq4nl[blk[2 + j] >> 4]);
    }
}

void dec_iq4_xs(const uint8_t * blk, float * y) {
    const float d = f16_at(blk);
    const uint16_t scales_h = static_cast<uint16_t>(blk[2] | (blk[3] << 8));
    const uint8_t * scales_l = blk + 4;   // 4 bytes
    const uint8_t * qs = blk + 8;         // 128 bytes
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[j]      = dl * static_cast<float>(kvalues_iq4nl[qs[j] & 0xf]);
            y[16 + j] = dl * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
        }
        y += 32;
        qs += 16;
    }
}

// --- local types: PrismML PQ2_0/PTQ1_0, ROCmFP4 pair, CIRU C1_G16 --------------------------------

int8_t rocmfp4_decode(uint8_t q) {
    q &= 0x0f;
    const int mag3 = q & 0x07;
    const int mag = mag3 <= 4 ? mag3 : 2 * mag3 - 4;
    return (q & 0x08) ? static_cast<int8_t>(-mag) : static_cast<int8_t>(mag);
}

// ggml-rocmfp4.c rocmfp4_scale_ue4m3_half: e > 0x7e is zero; subnormals e*2^-10; normal
// (8 + (e&7)) * 2^(e>>3 - 11).
float rocmfp4_scale_ue4m3_half(uint8_t e) {
    if (e > 0x7e) return 0.0f;
    if (e < 8) return static_cast<float>(e) * 0x1p-10f;
    return static_cast<float>(8 + (e & 7)) * std::ldexp(1.0f, static_cast<int>(e >> 3) - 11);
}

void dec_rocmfp4(const uint8_t * blk, float * y) {
    const float d0 = rocmfp4_scale_ue4m3_half(blk[16]);
    const float d1 = rocmfp4_scale_ue4m3_half(blk[17]);
    for (int j = 0; j < 16; ++j) {
        y[j]      = static_cast<float>(rocmfp4_decode(blk[j] & 0x0f)) * d0;
        y[j + 16] = static_cast<float>(rocmfp4_decode(blk[j] >> 4)) * d1;
    }
}

void dec_rocmfp4_fast(const uint8_t * blk, float * y) {
    const float d = rocmfp4_scale_ue4m3_half(blk[16]);
    for (int j = 0; j < 16; ++j) {
        y[j]      = static_cast<float>(rocmfp4_decode(blk[j] & 0x0f)) * d;
        y[j + 16] = static_cast<float>(rocmfp4_decode(blk[j] >> 4)) * d;
    }
}

void dec_pq2_0(const uint8_t * blk, float * y) {
    // d (f16) + qs[32]: value j at bits 2*(j%4) of byte j/4, c=0..3 -> (c-1)*d
    const float d = f16_at(blk);
    for (int j = 0; j < 128; ++j) {
        const int q = (blk[2 + j / 4] >> (2 * (j % 4))) & 3;
        y[j] = static_cast<float>(q - 1) * d;
    }
}

void dec_ptq1_0(const uint8_t * blk, float * y) {
    // qs[24] + qh[2] + d (f16). Base-3 trits, value order: qs stages 32/16/8 bytes * 5 trits
    // (values n*16+m, n*8, n*8), then qh bytes * 4 trits (120+n*2+h).
    const float d = f16_at(blk + 26);
    const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    int out = 0;
    const size_t stages[3] = {32, 16, 8};
    size_t j = 0;
    for (size_t s = 0; s < 3; ++s) {
        const size_t c = stages[s];
        for (; j + c <= 24; j += c) {
            for (int n = 0; n < 5; ++n)
                for (size_t m = 0; m < c; ++m) {
                    const uint8_t q = static_cast<uint8_t>(blk[j + m] * pow3[n]);
                    const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3) >> 8);
                    y[out++] = static_cast<float>(xi - 1) * d;
                }
        }
    }
    for (int n = 0; n < 4; ++n)
        for (int h = 0; h < 2; ++h) {
            const uint8_t q = static_cast<uint8_t>(blk[24 + h] * pow3[n]);
            const int16_t xi = static_cast<int16_t>((static_cast<uint16_t>(q) * 3) >> 8);
            y[out++] = static_cast<float>(xi - 1) * d;
        }
}

}  // namespace

bool dequantize_c1_g16_row(uint32_t ggml_type, const uint8_t * row, size_t bytes, uint64_t k, float r,
                           const float * table_pairs, std::vector<float> & out, std::string & err) {
    const uint64_t expect_k = ggml_type == kTypeC1_G16_K512  ? 512
                            : ggml_type == kTypeC1_G16_K2048 ? 2048
                                                             : 0;
    if (expect_k == 0) {
        err = "ggml type " + std::to_string(ggml_type) + " is not a C1_G16 type";
        return false;
    }
    if (k != expect_k) {
        err = std::string(type_name(ggml_type)) + ": k=" + std::to_string(k) + ", type needs " + std::to_string(expect_k);
        return false;
    }
    if (bytes != (k / 2 + k / 16)) {
        err = std::string(type_name(ggml_type)) + ": " + std::to_string(bytes) + " bytes for a k=" + std::to_string(k) +
              " row (" + std::to_string(k / 2 + k / 16) + " needed)";
        return false;
    }
    if (table_pairs == nullptr) {
        err = std::string(type_name(ggml_type)) + ": the c1_table companion is missing";
        return false;
    }
    // ggml-c1.h / ggml-c1.c: k/2 code bytes then k/16 index bytes; group g's 16 weights are code
    // bytes g*8..g*8+7, low nibble first (value 2j), high nibble value 2j+1; w = r*(d*q + m) with
    // (d, m) = table[2*index], table[2*index+1].
    const uint8_t * codes = row;
    const uint8_t * idxs = row + k / 2;
    out.assign(static_cast<size_t>(k), 0.0f);
    for (uint64_t g = 0; g < k / 16; ++g) {
        const uint8_t idx = idxs[g];
        const float d = table_pairs[2 * idx + 0];
        const float m = table_pairs[2 * idx + 1];
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = codes[g * 8 + j];
            out[g * 16 + 2 * j + 0] = r * (d * static_cast<float>(byte & 0x0f) + m);
            out[g * 16 + 2 * j + 1] = r * (d * static_cast<float>(byte >> 4) + m);
        }
    }
    return true;
}


bool dequant_layout(uint32_t ggml_type, uint64_t & block_elems, uint64_t & block_bytes, std::string & err) {
    if (ggml_type == kTypeC1_G16_K512 || ggml_type == kTypeC1_G16_K2048) {
        err = std::string(type_name(ggml_type)) + " is not self-describing: it needs the .c1_rows and .c1_table "
              "companion tensors (see tools/ciru_c1.py)";
        return false;
    }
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
        float * y = out.data() + b * block_elems;
        switch (ggml_type) {
            case kTypeF32: dec_f32(blk, y); break;
            case kTypeF16: dec_f16(blk, y); break;
            case kTypeBF16: dec_bf16(blk, y); break;
            case kTypeQ1_0: dec_q1_0(blk, y); break;
            case kTypeQ2_0: dec_q2_0(blk, y); break;
            case kTypeQ4_0: dec_q4_0(blk, y); break;
            case kTypeQ4_1: dec_q4_1(blk, y); break;
            case kTypeQ5_0: dec_q5_0(blk, y); break;
            case kTypeQ5_1: dec_q5_1(blk, y); break;
            case kTypeQ8_0: dec_q8_0(blk, y); break;
            case kTypeQ8_1: dec_q8_1(blk, y); break;
            case kTypeMXFP4: dec_mxfp4(blk, y); break;
            case kTypeNVFP4: dec_nvfp4(blk, y); break;
            case kTypeQ2_K: dec_q2_K(blk, y); break;
            case kTypeQ3_K: dec_q3_K(blk, y); break;
            case kTypeQ4_K: dec_q4_K(blk, y); break;
            case kTypeQ5_K: dec_q5_K(blk, y); break;
            case kTypeQ6_K: dec_q6_K(blk, y); break;
            case kTypeQ8_K: dec_q8_K(blk, y); break;
            case kTypeTQ1_0: dec_tq1_0(blk, y); break;
            case kTypeTQ2_0: dec_tq2_0(blk, y); break;
            case kTypeIQ2_XXS: dec_iq2_xxs(blk, y); break;
            case kTypeIQ2_XS: dec_iq2_xs(blk, y); break;
            case kTypeIQ2_S: dec_iq2_s(blk, y); break;
            case kTypeIQ3_XXS: dec_iq3_xxs(blk, y); break;
            case kTypeIQ3_S: dec_iq3_s(blk, y); break;
            case kTypeIQ1_S: dec_iq1_s(blk, y); break;
            case kTypeIQ1_M: dec_iq1_m(blk, y); break;
            case kTypeIQ4_NL: dec_iq4_nl(blk, y); break;
            case kTypeIQ4_XS: dec_iq4_xs(blk, y); break;
            case kTypeROCMFP4: dec_rocmfp4(blk, y); break;
            case kTypeROCMFP4_FAST: dec_rocmfp4_fast(blk, y); break;
            case kTypePQ2_0: dec_pq2_0(blk, y); break;
            case kTypePTQ1_0: dec_ptq1_0(blk, y); break;
            default:
                err = std::string("ggml type ") + std::to_string(ggml_type) + " is not decoded";
                return false;
        }
    }
    return true;
}

}  // namespace q4nx
