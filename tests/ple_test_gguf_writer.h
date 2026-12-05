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
// A tiny GGUF writer, only as much as the PLE tests need: metadata keys and a tensor table, with no
// tensor data. Written here rather than generated so each arm states what it puts in the file -- an arm
// that reaches the shard scan has to be a real GGUF, because the scan asks the file whether it carries
// `<arch>.per_layer_token_embd.weight`.
//
// Layout per the spec: magic "GGUF", version 3, tensor count, kv count, the kv pairs, then per tensor:
// name, n_dims, dims, type, offset.

#ifndef PLE_TEST_GGUF_WRITER_H
#define PLE_TEST_GGUF_WRITER_H

#include <cstdint>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace pleg {

inline void put_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
inline void put_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
inline void put_str(std::ofstream& f, const std::string& s) {
    put_u64(f, s.size());
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

// GGUF metadata value types used below: 8 = string, 4 = uint32, 9 = array of strings.
inline void put_string_kv(std::ofstream& f, const std::string& key, const std::string& value) {
    put_str(f, key);
    put_u32(f, 8);
    put_str(f, value);
}

inline void put_string_array_kv(std::ofstream& f, const std::string& key, const std::vector<std::string>& values) {
    put_str(f, key);
    put_u32(f, 9);
    put_u32(f, 8);  // element type: string
    put_u64(f, values.size());
    for (const auto& v : values) put_str(f, v);
}

// `tensors` are the tensor names to declare (one dimension of 16, F32, type 0 -- the data is never written).
// The names are written VERBATIM: a real PLE shard names its table `per_layer_token_embd.weight` with no
// arch prefix (checked against PaoAI/Qwen4-35B-A3B-PaoAI-STRIX-GGUF, `-PaoAI-PLE-Q8_0.gguf`, whose single
// tensor is exactly that), so a fixture that adds a prefix would be testing a file that never ships.
// `extra_kv` adds uint32 keys (the per-layer-embedding size is one: it is what makes a table required).
// An empty `arch` writes NO `general.architecture` at all, which is what a later shard of a split looks like
// (unsloth's UD shard 2 has none).
inline void write_gguf(const std::string& path, const std::string& arch, const std::vector<std::string>& tensors,
                       const std::vector<std::pair<std::string, uint32_t>>& extra_kv = {}) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write("GGUF", 4);
    put_u32(f, 3);                                              // version
    put_u64(f, tensors.size());                                 // tensor count
    put_u64(f, 1 + (arch.empty() ? 0 : 1) + extra_kv.size());   // kv count
    if (!arch.empty()) put_string_kv(f, "general.architecture", arch);
    put_string_kv(f, "general.name", path);
    for (const auto& kv : extra_kv) {
        put_str(f, kv.first);
        put_u32(f, 4);                                          // type: uint32
        put_u32(f, kv.second);
    }
    for (const auto& bare : tensors) {
        put_str(f, bare);
        put_u32(f, 1);                                          // n_dims
        put_u64(f, 16);                                         // ne[0]
        put_u32(f, 0);                                          // type: f32
        put_u64(f, 0);                                          // offset
    }
}

}  // namespace pleg

#endif  // PLE_TEST_GGUF_WRITER_H
