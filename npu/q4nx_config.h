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
#pragma once
//
// config.json for a Q4NX container, read from the GGUF instead of from Python (engine#3848 item 3).
//
// `tools/gguf_to_q4nx.py` is the converter this has to match; its `config()` is the specification
// and `tests/golden/q4nx_config/config.json` is its output for one small model. The point of the
// port is that a repack can run on a box with no Python and no `gguf` package, so the reader here
// uses the vendored llama.cpp gguf API -- the same one the forward and `tools/moe_trace.cpp` use.
//
// Two of the converter's rules are load-bearing and are reproduced rather than reinterpreted:
//   * `tie_word_embeddings` is decided by the ABSENCE of `output.weight`, not by a metadata flag.
//   * a declared RoPE scaling this route cannot apply is refused, because a dropped block is served
//     as plain RoPE and stays fluent while going wrong past the original window (engine#1087).
#include <string>

namespace onebit {
namespace npu {

struct Q4nxConfigOptions {
    // Written into q4nx_source.converter. The Python route names its own script, so the two are
    // not byte-identical by design: the field says which program produced the container.
    std::string converter = "tools/gguf_to_q4nx.cpp";
    // q4nx_weight_layout: "rm" unless the caller also built the _b8 kernel family (docs/npu.md).
    std::string weight_layout = "rm";
};

struct Q4nxConfig {
    bool ok = false;
    std::string json;     // the file's bytes, when ok
    std::string concern;  // why not, when !ok
};

// Reads `path` (the first shard of a split GGUF is enough: config() reads metadata only) and
// returns the config.json bytes `tools/gguf_to_q4nx.py` would have written for it.
Q4nxConfig q4nx_config_from_gguf(const std::string& path, const Q4nxConfigOptions& opt);

}  // namespace npu
}  // namespace onebit
