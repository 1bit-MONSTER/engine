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
// engine#3848 item 3, step 3c (middle): a GGUF tensor's bytes -> f32, for the types a repack meets.
//
// The packer needs this in two places, and neither is optional:
//   * the bf16 tensors (norms, the token embedding, the MoE router) are written as bf16, so whatever the
//     file stored them as has to become f32 first. In Qwen3-0.6B-Q4_K_M the token embedding is Q4_K and
//     the norms are F32, so "dequantise" is not a corner case;
//   * every tensor whose type has no exact split goes through `quantize_q4_1` (npu/q4nx_blocks) on its
//     f32 values, which means the same decode.
//
// The types here are the ones measured on the files this engine ships: Qwen3-0.6B-Q4_K_M holds F32 (113
// tensors), Q4_K (168) and Q6_K (29), and nothing else -- so F32/Q4_K/Q6_K are the load-bearing three.
// F16, BF16, Q4_0, Q4_1 and Q8_0 are here because other files and other lanes' fixtures use them, and
// because a refusal that names a type is only useful if the list it is refusing against is real.
//
// A type not in that list is REFUSED by name and number: a repack that guesses at a block layout it does
// not implement writes a container of plausible bytes, which is worse than a refusal.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace q4nx {

// GGML type numbers, as the GGUF file carries them (ggml.h).
enum : uint32_t {
    kTypeF32    = 0,
    kTypeF16    = 1,
    kTypeQ4_0   = 2,
    kTypeQ4_1   = 3,
    kTypeQ5_0   = 6,
    kTypeQ5_1   = 7,
    kTypeQ8_0   = 8,
    kTypeQ8_1   = 9,
    kTypeQ2_K   = 10,
    kTypeQ3_K   = 11,
    kTypeQ4_K   = 12,
    kTypeQ5_K   = 13,
    kTypeQ6_K   = 14,
    kTypeQ8_K   = 15,
    kTypeIQ2_XXS = 16,
    kTypeIQ2_XS = 17,
    kTypeIQ3_XXS = 18,
    kTypeIQ1_S  = 19,
    kTypeIQ4_NL = 20,
    kTypeIQ3_S  = 21,
    kTypeIQ2_S  = 22,
    kTypeIQ4_XS = 23,
    kTypeIQ1_M  = 29,
    kTypeBF16   = 30,
    kTypeTQ1_0  = 34,
    kTypeTQ2_0  = 35,
    kTypeMXFP4  = 39,
    kTypeNVFP4  = 40,
    kTypeQ1_0   = 41,
    kTypeQ2_0   = 42,
    // Local/CIRU/PrismML/ROCmFPX types this tree defines (ggml.h:439-446).
    kTypeC1_G16_K2048  = 45,
    kTypeC1_G16_K512   = 46,
    kTypeROCMFP4       = 100,
    kTypeROCMFP4_FAST  = 101,
    kTypePQ2_0         = 142,
    kTypePTQ1_0        = 143,
};

// The elements per block and the bytes per block for a type this module decodes, or false with the
// type's number in `err` when it does not. Exposed so the planner can ask before it reads anything.
bool dequant_layout(uint32_t ggml_type, uint64_t & block_elems, uint64_t & block_bytes, std::string & err);

// One tensor's bytes -> `n_elements` f32 values. `raw.size()` must be exactly the blocks the element
// count implies; anything else is refused rather than read past.
bool dequantize(uint32_t ggml_type, const uint8_t * raw, size_t bytes, uint64_t n_elements,
                std::vector<float> & out, std::string & err);

// C1_G16 (ggml types 45/46): one row, decoded with its companion tensors (see ggml-c1.h and
// tools/ciru_c1.py): `r` is the row's F16 scale, `table` the expert's 256 (d, m) F16 pairs. `k`
// is the row width (512 or 2048). The per-block `dequantize` refuses these types because the bytes
// alone are not self-describing.
bool dequantize_c1_g16_row(uint32_t ggml_type, const uint8_t * row, size_t bytes, uint64_t k, float r,
                           const float * table_pairs, std::vector<float> & out, std::string & err);

}  // namespace q4nx
