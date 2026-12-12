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
// engine#3848 item 3, step 3d: a GGUF -> a Q4NX container, in one pass over the file.
//
// This is `pack()` from tools/gguf_to_q4nx.py with the pieces the earlier steps built: the name map
// (3a), the planner (3b), the splits and the re-quantiser (3c front), the dequantiser (3c middle) and
// `encode()` (3c back). What is new here is the container itself --
//
//   table:   {q4nx name: {dtype, shape, data_offsets}}, in the planner's order, then "__metadata__";
//   header:  that table as compact JSON (`,` and `:` with no spaces), padded with spaces to a 64-byte
//            multiple, behind an 8-byte little-endian length;
//   payload: each blob at its 64-byte-aligned offset, with the pads left as zeros (the file is
//            truncated to full size rather than written path by path, exactly as the converter does).
//
// The one thing that is NOT the converter's business to decide here: whether a model directory needs a
// tokenizer. It copies `tokenizer.json`/`tokenizer_config.json` when the source directory has them and
// says so loudly when it does not -- a container without one is a directory `1bit forward-serve`
// refuses, and reporting success on it is the failure mode the converter's own warning exists for.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace onebit::npu {

struct Q4nxBlob {
    std::string          name;   // the Q4NX (container) name
    bool                 bf16 = false;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
};

struct Q4nxPackResult {
    uint64_t header_bytes = 0;
    uint64_t file_bytes   = 0;
    uint64_t tensors      = 0;
};

// Write `<out_dir>/model.q4nx` from the blobs, in the order given, plus the two metadata lines the
// converter writes (format, source, converter). `source` is the GGUF's basename.
// `dtype8` is the --dtype8 pattern when there was one: the converter records it so a round trip
// (`tools/q4nx_to_gguf.py verify --roundtrip`) re-packs the same container. Empty = no such key.
bool write_container(const std::string & out_dir, const std::vector<Q4nxBlob> & blobs,
                     const std::string & source, const std::string & dtype8, Q4nxPackResult & result,
                     std::string & err);

// The metadata block, exposed so a test can compare it without a file on disk.
std::string container_metadata_json(const std::string & source, const std::string & dtype8 = std::string());

}  // namespace onebit::npu
