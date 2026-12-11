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
// engine#3848 item 3, step 3d: `1bit pack` -- a GGUF on one side, a Q4NX directory on the other.
//
// The pipeline, in the order the converter does it:
//   header  (app/gguf_kv.h: kv pairs, tensor table, data offset -- no ggml)
//   plan    (npu/q4nx_plan: which tensors, at what kind, recorded shape)
//   encode  (npu/q4nx_blob: split / dequantise + re-quantise / bf16 / Q8)
//   write   (npu/q4nx_container: table, header, sparse payload)
//   config  (npu/q4nx_config, item 3 step 2)
//   copy    tokenizer.json / tokenizer_config.json when the source directory has them
//
// The one deliberate difference from the converter: this runs no numpy and no gguf, so a model that a
// file's own metadata cannot name is refused BEFORE the output directory is created -- the converter
// makes the directory first and can leave an empty one behind on a refusal.
#pragma once

#include <cstdint>
#include <string>

namespace onebit::npu {

struct Q4nxPackOptions {
    std::string gguf;             // the source file
    std::string out_dir;          // where model.q4nx, config.json and the tokenizer files go
    std::string tokenizer_dir;    // where to look for tokenizer.json (default: the GGUF's directory)
    std::string weight_layout = "rm";
    // `--dtype8 REGEX`: tensors whose Q4NX name matches are stored as Q8 chunks instead of q4_1. Empty
    // means off. A tensor whose own type is already exact at 4 bits is NOT converted -- the converter
    // prints "already exact at 4 bits" and keeps q4_1, because growing it can only lose.
    std::string dtype8;
    bool        quiet = false;
};

struct Q4nxPackSummary {
    uint64_t tensors    = 0;
    uint64_t exact      = 0;   // tensors whose bytes are the file's own (a split, or a bf16 copy)
    uint64_t requant    = 0;   // tensors that went through quantize_q4_1 / the Q8 encoder
    uint64_t file_bytes = 0;
    uint64_t dtype8     = 0;   // tensors stored as Q8 chunks because --dtype8 named them
    bool     tokenizer_copied = false;
};

bool q4nx_pack(const Q4nxPackOptions & opt, Q4nxPackSummary & out, std::string & err);

}  // namespace onebit::npu
