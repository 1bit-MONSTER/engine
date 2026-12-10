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
// repack.h -- `1bit onnx2gguf`: the write half of engine#3859.
#pragma once

#include <cstdint>
#include <string>

namespace onebit::onnx::repack {

// What a repack did, in the numbers a PR can quote: how many weights each type took, and how much of
// the 8-bit half is not a bit copy.
struct Report {
    std::string arch;
    uint64_t tensors = 0;        // tensors written into the GGUF
    uint64_t bytes = 0;          // their data, before alignment
    uint64_t q4_weights = 0, q8_weights = 0, f16_weights = 0;
    uint64_t q8_blocks = 0, q8_blocks_exact = 0, q8_blocks_requantised = 0;
    double q8_worst_delta = 0.0;  // |w - w'| / that block's max |w|, over re-quantised blocks
};

// Reads `<dir>` (an ORT GenAI package), decodes its weights and writes `<out>`. Throws when the read
// refused a weight, when a weight's geometry disagrees with itself, or when the write fails.
// `int8_f16` stores an 8-bit weight as f16 (exact to the half-precision bound) instead of Q8_0
// (smaller, but a step of amax/127 wherever `code - zero` does not fit an int8 -- which, in the pinned
// package, is most blocks).
Report repack(const std::string& dir, const std::string& out, bool int8_f16 = false);

// argv[0] is the subcommand. Returns 0 on success, 1 on a refusal or a write failure, 2 on a usage
// error.
int run(int argc, char** argv);

}  // namespace onebit::onnx::repack