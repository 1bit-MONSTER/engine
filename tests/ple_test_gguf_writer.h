// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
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
// A real file ALWAYS prefixes a tensor with the arch, so `arch` is prefixed for the caller: an arm that writes
// "per_layer_token_embd.weight" produces "qwen4.per_layer_token_embd.weight", which is what a reader looks for.
inline void write_gguf(const std::string& path, const std::string& arch, const std::vector<std::string>& tensors) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write("GGUF", 4);
    put_u32(f, 3);                                              // version
    put_u64(f, tensors.size());                                 // tensor count
    put_u64(f, 2);                                              // kv count: architecture, repo basename
    put_string_kv(f, "general.architecture", arch);
    put_string_kv(f, "general.name", path);
    for (const auto& bare : tensors) {
        put_str(f, arch + "." + bare);
        put_u32(f, 1);                                          // n_dims
        put_u64(f, 16);                                         // ne[0]
        put_u32(f, 0);                                          // type: f32
        put_u64(f, 0);                                          // offset
    }
}

}  // namespace pleg

#endif  // PLE_TEST_GGUF_WRITER_H
