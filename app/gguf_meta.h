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

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace onebit {

// Skipped bytes are read through (ignore), not seeked over: a seek drops the stream's buffer, and
// a tokenizer's 150K strings then cost a read and an lseek each.

// The string value of metadata key `key` in a GGUF's header, or "" when the file is not a GGUF, lacks
// the key, or stores something else under it. Reads only the key/value section (GGUF v2/v3, little
// endian); the tensors are never touched.
inline std::string gguf_string_meta(const std::string& path, const std::string& key) {
    std::ifstream f(path, std::ios::binary);
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), n)); };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(&magic, 4) || magic != 0x46554747u /* "GGUF" */ || !rd(&version, 4) || version < 2 ||
        !rd(&n_tensors, 8) || !rd(&n_kv, 8))
        return "";
    auto str = [&](std::string* out) {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (1u << 20)) return false;
        if (!out) return static_cast<bool>(f.ignore(static_cast<std::streamsize>(n)));
        out->resize(n);
        return rd(out->data(), n);
    };
    // bytes of each scalar value type: u8 i8 u16 i16 u32 i32 f32 bool (string) (array) u64 i64 f64
    auto scalar = [](uint32_t t) -> int {
        static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        return t < 13 ? size[t] : -1;
    };
    for (uint64_t i = 0; i < n_kv && i < 4096; ++i) {
        std::string k;
        uint32_t type = 0;
        if (!str(&k) || !rd(&type, 4)) return "";
        const bool want = k == key;
        if (type == 8) {  // string
            std::string v;
            if (!str(want ? &v : nullptr)) return "";
            if (want) return v;
        } else if (type == 9) {  // array: element type, count, elements
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd(&et, 4) || !rd(&n, 8)) return "";
            if (et == 8) {
                for (uint64_t j = 0; j < n; ++j)
                    if (!str(nullptr)) return "";
            } else if (scalar(et) > 0) {
                f.ignore(static_cast<std::streamsize>(n * scalar(et)));
            } else {
                return "";  // nested arrays do not occur in GGUF metadata
            }
        } else if (scalar(type) > 0) {
            f.ignore(static_cast<std::streamsize>(scalar(type)));
        } else {
            return "";
        }
        if (!f) return "";
    }
    return "";
}

// general.architecture from a GGUF's header, or "" when the file is not a GGUF or has none.
inline std::string gguf_architecture(const std::string& path) {
    return gguf_string_meta(path, "general.architecture");
}

// Walks a GGUF header up to its tensor directory: the key/value section exactly as gguf_has_keys does,
// then the directory is left at the first tensor name.
inline bool gguf_skip_to_tensors(const std::string& path, std::ifstream& f, uint64_t& n_tensors) {
    f.open(path, std::ios::binary);
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), n)); };
    uint32_t magic = 0, version = 0;
    uint64_t n_kv = 0;
    if (!rd(&magic, 4) || magic != 0x46554747u /* "GGUF" */ || !rd(&version, 4) || version < 2 ||
        !rd(&n_tensors, 8) || !rd(&n_kv, 8))
        return false;
    auto str = [&](std::string* out) {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (1u << 20)) return false;
        if (!out) return static_cast<bool>(f.ignore(static_cast<std::streamsize>(n)));
        out->resize(n);
        return rd(out->data(), n);
    };
    static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    auto scalar = [](uint32_t t) -> int { return t < 13 ? size[t] : -1; };
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!str(&key) || !rd(&type, 4)) return false;
        if (type == 8) {
            if (!str(nullptr)) return false;
        } else if (type == 9) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd(&et, 4) || !rd(&n, 8)) return false;
            if (et == 8) {
                for (uint64_t j = 0; j < n; ++j)
                    if (!str(nullptr)) return false;
            } else if (scalar(et) > 0) {
                f.ignore(static_cast<std::streamsize>(n * scalar(et)));
            } else {
                return false;
            }
        } else if (scalar(type) > 0) {
            f.ignore(static_cast<std::streamsize>(scalar(type)));
        } else {
            return false;
        }
        if (!f) return false;
    }
    return true;
}

// True when every name in `wanted` occurs in some tensor name of the file (a substring match, so
// "nextn.eh_proj" finds "blk.24.nextn.eh_proj.weight"). An empty list is true. Reads the header and
// the tensor directory only - never a tensor's bytes - and stops as soon as every name was seen.
inline bool gguf_has_tensors(const std::string& path, const std::vector<std::string>& wanted) {
    if (wanted.empty()) return true;
    std::ifstream f;
    uint64_t n_tensors = 0;
    if (!gguf_skip_to_tensors(path, f, n_tensors)) return false;
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), n)); };
    std::vector<bool> seen(wanted.size(), false);
    size_t left = wanted.size();
    for (uint64_t i = 0; i < n_tensors && left > 0; ++i) {
        // tensor_info: name, n_dims, dims[n_dims], type, offset
        uint64_t len = 0;
        if (!rd(&len, 8) || len > (1u << 20)) return false;
        std::string name(len, '\0');
        if (!rd(name.data(), len)) return false;
        uint32_t n_dims = 0;
        if (!rd(&n_dims, 4) || n_dims > 8) return false;   // a GGUF tensor has at most 8 dimensions
        f.ignore(static_cast<std::streamsize>(8 * n_dims + 4 + 8));
        if (!f) return false;
        for (size_t w = 0; w < wanted.size(); ++w)
            if (!seen[w] && name.find(wanted[w]) != std::string::npos) {
                seen[w] = true;
                --left;
            }
    }
    return left == 0;
}

// The tensors that head is made of - the ones llama.cpp's MTP graph reads (qwen35.cpp's graph_mtp
// asserts on each). A checkpoint can declare text_config.mtp_num_hidden_layers while shipping no
// mtp.* weights, and a converter that copies the config writes the key anyway, so the key alone is
// not evidence the head exists (engine#3792: serve enabled draft-mtp on such a file and the graph
// aborted before the server bound). gguf_declares_mtp_head is defined below, beside gguf_int.
inline bool gguf_mtp_block_present(const std::string& path) {
    return gguf_has_tensors(path, {"nextn.eh_proj", "nextn.enorm", "nextn.hnorm"});
}


// True when every key in `wanted` appears in the file's metadata section (GGUF v2/v3, little
// endian, same format assumptions as gguf_architecture). An empty list is true. Only the key/value
// header is read; the tensors are never touched, and the walk stops as soon as every key was seen.
inline bool gguf_has_keys(const std::string& path, const std::vector<std::string>& wanted) {
    if (wanted.empty()) return true;
    std::ifstream f(path, std::ios::binary);
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), n)); };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(&magic, 4) || magic != 0x46554747u /* "GGUF" */ || !rd(&version, 4) || version < 2 ||
        !rd(&n_tensors, 8) || !rd(&n_kv, 8))
        return false;
    auto str = [&](std::string* out) {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (1u << 20)) return false;
        if (!out) return static_cast<bool>(f.ignore(static_cast<std::streamsize>(n)));
        out->resize(n);
        return rd(out->data(), n);
    };
    static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    auto scalar = [](uint32_t t) -> int { return t < 13 ? size[t] : -1; };
    std::vector<bool> seen(wanted.size(), false);
    size_t left = wanted.size();
    for (uint64_t i = 0; i < n_kv && i < 4096 && left > 0; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!str(&key) || !rd(&type, 4)) return false;
        for (size_t w = 0; w < wanted.size(); ++w) {
            if (!seen[w] && wanted[w] == key) {
                seen[w] = true;
                --left;
            }
        }
        if (type == 8) {
            if (!str(nullptr)) return false;
        } else if (type == 9) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd(&et, 4) || !rd(&n, 8)) return false;
            if (et == 8) {
                for (uint64_t j = 0; j < n; ++j)
                    if (!str(nullptr)) return false;
            } else if (scalar(et) > 0) {
                f.ignore(static_cast<std::streamsize>(n * scalar(et)));
            } else {
                return false;
            }
        } else if (scalar(type) > 0) {
            f.ignore(static_cast<std::streamsize>(scalar(type)));
        } else {
            return false;
        }
        if (!f) return false;
    }
    return left == 0;
}

// The integer value of metadata key `key` (any GGUF integer type), or -1 when the file is not a
// GGUF, lacks the key, or stores something else under it.
inline long long gguf_int(const std::string& path, const std::string& key) {
    std::ifstream f(path, std::ios::binary);
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), n)); };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(&magic, 4) || magic != 0x46554747u || !rd(&version, 4) || version < 2 || !rd(&n_tensors, 8) || !rd(&n_kv, 8))
        return -1;
    auto str = [&](std::string* out) {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (1u << 20)) return false;
        if (!out) return static_cast<bool>(f.ignore(static_cast<std::streamsize>(n)));
        out->resize(n);
        return rd(out->data(), n);
    };
    static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    auto scalar = [](uint32_t t) -> int { return t < 13 ? size[t] : -1; };
    for (uint64_t i = 0; i < n_kv && i < 4096; ++i) {
        std::string k;
        uint32_t type = 0;
        if (!str(&k) || !rd(&type, 4)) return -1;
        if (k == key) {
            unsigned char b[8] = {};
            const int n = scalar(type);
            if (n <= 0 || type == 6 || type == 7 || type == 12 || !rd(b, n)) return -1;  // f32, bool, f64
            const bool is_signed = type == 1 || type == 3 || type == 5 || type == 11;
            long long v = 0;
            std::memcpy(&v, b, n);
            if (is_signed && n < 8 && (b[n - 1] & 0x80)) v -= 1LL << (8 * n);
            return v;
        }
        if (type == 8) {
            if (!str(nullptr)) return -1;
        } else if (type == 9) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd(&et, 4) || !rd(&n, 8)) return -1;
            if (et == 8) {
                for (uint64_t j = 0; j < n; ++j)
                    if (!str(nullptr)) return -1;
            } else if (scalar(et) > 0) {
                f.ignore(static_cast<std::streamsize>(n * scalar(et)));
            } else {
                return -1;
            }
        } else if (scalar(type) > 0) {
            f.ignore(static_cast<std::streamsize>(scalar(type)));
        } else {
            return -1;
        }
        if (!f) return -1;
    }
    return -1;
}

// The file's metadata says it carries an MTP head (<architecture>.nextn_predict_layers > 0). Defined
// here, after gguf_int, so the pair reads in one place.
inline bool gguf_declares_mtp_head(const std::string& path) {
    return gguf_int(path, gguf_architecture(path) + ".nextn_predict_layers") > 0;
}

}  // namespace onebit
