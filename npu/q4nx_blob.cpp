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
// engine#3848 item 3, step 3c (back): twin of tools/gguf_to_q4nx.py's encode().
#include "q4nx_blob.h"

#include <cstring>

#include "gguf_dequant.h"
#include "pack_import.h"   // tile_q4_1 (the container's tiler, used by `1bit npu-pack import` too)
#include "q4nx_blocks.h"   // split_q4_0/1/k, quantize_q4_1, bf16_bits
#include "q4nx_encode.h"   // encode_q8_tiles (item 3 step 1)

namespace q4nx {
namespace {

bool is_exact_type(uint32_t t) {
    return t == kTypeQ4_0 || t == kTypeQ4_1 || t == kTypeQ4_K;
}

}  // namespace

bool has_exact_split(uint32_t ggml_type) { return is_exact_type(ggml_type); }

namespace {

bool split_exact(uint32_t t, const uint8_t * raw, size_t bytes, uint64_t rows, uint64_t cols, Parts & parts,
                 std::string & err) {
    std::vector<uint8_t> copy;
    if (raw == nullptr && bytes != 0) {
        err = "no data";
        return false;
    }
    copy.assign(raw, raw + bytes);
    switch (t) {
        case kTypeQ4_0: return split_q4_0(copy, rows, cols, parts, err);
        case kTypeQ4_1: return split_q4_1(copy, rows, cols, parts, err);
        case kTypeQ4_K: return split_q4_k(copy, rows, cols, parts, err);
        default: break;
    }
    err = "ggml type " + std::to_string(t) + " has no exact split";
    return false;
}

bool tile(const Parts & parts, std::vector<uint8_t> & out, std::string & err) {
    onebit::npu::pack_import::Q4 q;
    q.N     = static_cast<int>(parts.n);
    q.K     = static_cast<int>(parts.k);
    q.block = 32;
    q.codes = parts.codes;
    q.scale = parts.scale;
    q.zero  = parts.zero;
    try {
        onebit::npu::pack_import::tile_q4_1(q, out);
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
    return true;
}

}  // namespace

namespace {

// The tail shared by encode_tensor (after its decode) and encode_values: the container bytes for f32
// values that are already in hand.
bool encode_f32_values(const std::vector<float> & values, uint64_t rows, uint64_t cols, Kind kind, uint64_t chunk,
                       Encoded & out, std::string & err) {
    if (values.size() != rows * cols) {
        err = "encode: " + std::to_string(values.size()) + " values for a " + std::to_string(rows) + " x " +
              std::to_string(cols) + " tensor";
        return false;
    }
    if (kind == Kind::bf16) {
        out.bytes.resize(static_cast<size_t>(rows * cols) * 2);
        for (uint64_t i = 0; i < rows * cols; ++i) {
            const uint16_t bits = bf16_bits(values[static_cast<size_t>(i)]);
            out.bytes[static_cast<size_t>(i) * 2]      = static_cast<uint8_t>(bits & 0xff);
            out.bytes[static_cast<size_t>(i) * 2 + 1]  = static_cast<uint8_t>(bits >> 8);
        }
        out.exact = true;
        return true;
    }
    if (chunk == kChunkQ8) {
        std::vector<uint8_t> q8;
        onebit::npu::q4nx::encode_q8_tiles(values.data(), static_cast<int>(rows), static_cast<int>(cols), q8);
        out.bytes = std::move(q8);
        out.exact = false;
        return true;
    }
    Parts parts;
    if (!quantize_q4_1(values, rows, cols, parts, err)) {
        return false;
    }
    out.exact = false;
    return tile(parts, out.bytes, err);
}

}  // namespace

bool encode_values(const std::vector<float> & values, uint64_t rows, uint64_t cols, Kind kind, uint64_t chunk,
                   Encoded & out, std::string & err) {
    out = Encoded();
    if (rows == 0 || cols == 0) {
        err = "encode_values: a tensor needs two dimensions";
        return false;
    }
    return encode_f32_values(values, rows, cols, kind, chunk, out, err);
}

bool encode_tensor(uint32_t ggml_type, const uint8_t * raw, size_t bytes, uint64_t rows, uint64_t cols,
                   Kind kind, uint64_t chunk, Encoded & out, std::string & err) {
    out = Encoded();
    if (rows == 0 || cols == 0) {
        err = "encode_tensor: a tensor needs two dimensions";
        return false;
    }
    if (kind == Kind::bf16) {
        // bf16: the f32 values, two bytes each, in the file's own order -- no tiling, no transpose
        std::vector<float> values;
        if (!dequantize(ggml_type, raw, bytes, rows * cols, values, err)) {
            return false;
        }
        return encode_f32_values(values, rows, cols, kind, chunk, out, err);
    }

    // Mirror encode() exactly: the Q8 path is chosen by the CHUNK, before the type is consulted --
    // `1bit pack` only asks for Q8 on a non-exact type (an exact one gains nothing at 8 bits), but the
    // function has to agree with the converter for the shapes the converter can be called with.
    if (chunk == kChunkQ8) {
        std::vector<float> values;
        if (!dequantize(ggml_type, raw, bytes, rows * cols, values, err)) {
            return false;
        }
        return encode_f32_values(values, rows, cols, kind, chunk, out, err);
    }

    Parts parts;
    if (is_exact_type(ggml_type)) {
        if (!split_exact(ggml_type, raw, bytes, rows, cols, parts, err)) {
            return false;
        }
        out.exact = true;
    } else {
        std::vector<float> values;
        if (!dequantize(ggml_type, raw, bytes, rows * cols, values, err)) {
            return false;
        }
        if (!quantize_q4_1(values, rows, cols, parts, err)) {
            return false;
        }
        out.exact = false;
    }

    return tile(parts, out.bytes, err);
}

}  // namespace q4nx
