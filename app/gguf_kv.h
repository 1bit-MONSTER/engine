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
// A whole GGUF header -- every key/value pair, then every tensor's name and shape -- with no ggml.
//
// engine#3848 item 3: the C++ repack needs what `tools/gguf_to_q4nx.py` reads through the `gguf`
// package (numeric architecture keys, the tensor table, one tensor's shape for vocab_size), and the
// engine does not build llama.cpp's ggml at all -- `app/gguf_meta.h` parses this header by hand for
// exactly that reason. This is the same parse, typed, in the same house style: the key/value
// section and the tensor directory only, never a tensor's bytes.
//
// Types are normalised to four accessors rather than exposed as GGUF's thirteen: `get_int` reads
// every integer type, `get_float` the two float types, `get_bool` the bool, `get_str` the string.
// An array is parsed (so the walk stays in step) and is not a scalar: `has()` is true for it, the
// typed getters are false, and no caller in this tree reads one yet.
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace onebit {

struct GgufValue {
    enum Kind { INT, FLOAT, BOOL, STR, ARRAY } kind = INT;
    int64_t i = 0;
    double f = 0.0;
    bool b = false;
    std::string s;
};

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;  // ne[0], ne[1], ... -- exactly as the file stores them
    uint32_t type = 0;
    uint64_t offset = 0;          // from the data section, which is `data_start` in the file
};

struct GgufHeader {
    std::vector<std::pair<std::string, GgufValue>> kv;  // file order, which is the order a writer sees
    std::vector<GgufTensorInfo> tensors;
    // engine#3848 item 3: where the tensor DATA starts -- the header padded up to `general.alignment`
    // (32 unless the file says otherwise). A repack reads the tensors, so it needs this and the per-
    // tensor offsets above; the readers that only ask "which tensors does this file have" ignore both.
    uint64_t data_start = 0;

    const GgufValue* find(const std::string& key) const {
        for (const auto& p : kv)
            if (p.first == key) return &p.second;
        return nullptr;
    }
    bool has(const std::string& key) const { return find(key) != nullptr; }
    bool get_int(const std::string& key, int64_t* out) const {
        const GgufValue* v = find(key);
        if (!v || v->kind != GgufValue::INT) return false;
        *out = v->i;
        return true;
    }
    bool get_float(const std::string& key, double* out) const {
        const GgufValue* v = find(key);
        if (!v) return false;
        if (v->kind == GgufValue::FLOAT) { *out = v->f; return true; }
        if (v->kind == GgufValue::INT) { *out = (double)v->i; return true; }  // a writer may store 1e6 as u32
        return false;
    }
    bool get_bool(const std::string& key, bool* out) const {
        const GgufValue* v = find(key);
        if (!v || v->kind != GgufValue::BOOL) return false;
        *out = v->b;
        return true;
    }
    std::string get_str(const std::string& key) const {
        const GgufValue* v = find(key);
        return (v && v->kind == GgufValue::STR) ? v->s : std::string();
    }
    const GgufTensorInfo* tensor(const std::string& name) const {
        for (const auto& t : tensors)
            if (t.name == name) return &t;
        return nullptr;
    }
};

// False when the file is not a GGUF, is a version this does not know (v2/v3 only), or ends early --
// and a truncated directory is a false, not a shorter list: a caller deciding what a model HAS must
// not read a failed read as "it has nothing".
inline bool gguf_read_header(const std::string& path, GgufHeader* out) {
    std::ifstream f(path, std::ios::binary);
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), n)); };
    auto str = [&](std::string* s) {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (1u << 20)) return false;
        s->resize(n);
        return n == 0 || rd(s->data(), n);
    };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(&magic, 4) || magic != 0x46554747u /* "GGUF" */ || !rd(&version, 4) || version < 2 || version > 3 ||
        !rd(&n_tensors, 8) || !rd(&n_kv, 8))
        return false;

    static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    auto scalar_size = [](uint32_t t) -> int { return t < 13 ? size[t] : -1; };
    auto scalar_into = [&](uint32_t t, GgufValue* v) -> bool {
        v->kind = (t == 6) ? GgufValue::FLOAT : (t == 7) ? GgufValue::BOOL : GgufValue::INT;
        if (t == 6) { float x = 0; if (!rd(&x, 4)) return false; v->f = x; return true; }
        if (t == 7) { uint8_t x = 0; if (!rd(&x, 1)) return false; v->b = x != 0; return true; }
        if (t == 0) { uint8_t x = 0; if (!rd(&x, 1)) return false; v->i = x; return true; }
        if (t == 1) { int8_t x = 0; if (!rd(&x, 1)) return false; v->i = x; return true; }
        if (t == 2) { uint16_t x = 0; if (!rd(&x, 2)) return false; v->i = x; return true; }
        if (t == 3) { int16_t x = 0; if (!rd(&x, 2)) return false; v->i = x; return true; }
        if (t == 4) { uint32_t x = 0; if (!rd(&x, 4)) return false; v->i = x; return true; }
        if (t == 5) { int32_t x = 0; if (!rd(&x, 4)) return false; v->i = x; return true; }
        if (t == 10) { uint64_t x = 0; if (!rd(&x, 8)) return false; v->i = (int64_t)x; return true; }
        if (t == 11) { int64_t x = 0; if (!rd(&x, 8)) return false; v->i = x; return true; }
        if (t == 12) { double x = 0; if (!rd(&x, 8)) return false; v->f = x; return true; }
        return false;
    };

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!str(&key) || !rd(&type, 4)) return false;
        GgufValue v;
        if (type == 8) {
            if (!str(&v.s)) return false;
            v.kind = GgufValue::STR;
        } else if (type == 9) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd(&et, 4) || !rd(&n, 8)) return false;
            if (et == 8) {
                std::string tmp;
                for (uint64_t j = 0; j < n; ++j)
                    if (!str(&tmp)) return false;
            } else if (scalar_size(et) > 0) {
                if (!f.ignore(static_cast<std::streamsize>(n * scalar_size(et)))) return false;
            } else {
                return false;
            }
            v.kind = GgufValue::ARRAY;
        } else if (!scalar_into(type, &v)) {
            return false;
        }
        out->kv.emplace_back(std::move(key), std::move(v));
    }

    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo t;
        uint32_t n_dims = 0;
        if (!str(&t.name) || !rd(&n_dims, 4) || n_dims > 8) return false;
        t.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d)
            if (!rd(&t.dims[d], 8)) return false;
        uint64_t off = 0;
        if (!rd(&t.type, 4) || !rd(&off, 8)) return false;
        t.offset = off;
        out->tensors.push_back(std::move(t));
    }
    // the data section begins at the next alignment boundary after the directory, and `alignment` is a
    // u32 key in the file's own metadata (gguf spec: general.alignment, default 32)
    uint64_t alignment = 32;
    if (const GgufValue* a = out->find("general.alignment")) {
        if (a->kind == GgufValue::INT && a->i > 0 && a->i <= 4096) alignment = static_cast<uint64_t>(a->i);
    }
    const std::streamoff here = f.tellg();
    if (here < 0) return false;
    out->data_start = (static_cast<uint64_t>(here) + alignment - 1) / alignment * alignment;
    return true;
}

}  // namespace onebit
