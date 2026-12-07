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

// A tiny Ryzen AI OGA pack that `1bit npu-pack import` represents exactly, written by hand:
// config.json + tokenizer.json + model.onnx + model.onnx.data (an fp32 embedding, a MatMulNBits head)
// + one dd_metastate_*.fconst block per layer. It was tests/npu_pack_import_test.cpp's own fixture
// (test_import_fp32_params) until engine#3860's serve test needed the same pack; two writers of a
// vendor-pack format is one too many, so both tests read this one.
//
// Shapes: hidden 896, 3 layers, 14 heads, 2 kv heads, head dim 64, intermediate 256, vocab 64, untied.
// Every parameter is storable in the container's fp32 form, so the import refuses nothing.
#pragma once

#include "pack_import.h"   // onebit::npu::pack_import: attn_tile_bytes, encode_tile, TileW, ...

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace packfix {

namespace pi = onebit::npu::pack_import;
namespace fs = std::filesystem;

namespace pb {
inline void varint(std::string& o, uint64_t v) {
    while (v >= 0x80) {
        o.push_back(char((v & 0x7F) | 0x80));
        v >>= 7;
    }
    o.push_back(char(v));
}
inline void tag(std::string& o, int field, int wire) { varint(o, (uint64_t(field) << 3) | uint64_t(wire)); }
inline void ints(std::string& o, int field, int64_t v) {
    tag(o, field, 0);
    varint(o, uint64_t(v));
}
inline void str(std::string& o, int field, const std::string& v) {
    tag(o, field, 2);
    varint(o, v.size());
    o += v;
}
inline std::string kv(const std::string& k, const std::string& v) {
    std::string o;
    str(o, 1, k);
    str(o, 2, v);
    return o;
}
// a tensor whose values live in an external file, optionally with dims that overstate it
inline std::string tensor(const std::string& name, const std::vector<int64_t>& dims, const std::string& location,
                   uint64_t offset, uint64_t length, int64_t type = 1) {
    std::string t;
    for (auto d : dims) ints(t, 1, d);                 // dims
    ints(t, 2, type);   // data_type: FLOAT unless the caller says otherwise (a quantised table is UINT8)
    str(t, 8, name);
    for (const auto& [k, v] : {std::pair<std::string, std::string>{"location", location},
                               {"offset", std::to_string(offset)}, {"length", std::to_string(length)}}) {
        tag(t, 13, 2);
        const auto e = kv(k, v);
        varint(t, e.size());
        t += e;
    }
    ints(t, 14, 1);                                    // data_location = EXTERNAL
    return t;
}
// An initializer with a name and nothing else: the `*.qweight.empty` placeholders a 1.9 external-data pack puts in
// the node's input slot while the bytes live in a `*.qweight.packed` sibling (engine#1503).
inline std::string placeholder(const std::string& name) {
    std::string t;
    ints(t, 2, 1);      // data_type FLOAT
    str(t, 8, name);
    return t;
}
inline std::string matmulnbits(const std::string& name, const std::vector<std::string>& ins, int64_t K, int64_t N,
                        int64_t bits, int64_t block, const std::string& op = "MatMulNBits") {
    std::string n;
    for (const auto& i : ins) str(n, 1, i);
    str(n, 4, op);
    for (const auto& [k, v] : {std::pair<std::string, int64_t>{"K", K}, {"N", N}, {"bits", bits},
                               {"block_size", block}}) {
        std::string a;
        str(a, 1, k);
        ints(a, 3, v);
        tag(n, 5, 2);
        varint(n, a.size());
        n += a;
    }
    return n;
}
inline std::string if_node(const std::string& name, const std::string& in, const std::string& out,
                     const std::string& branch, const std::string& graph) {
    std::string n;
    str(n, 1, in);
    str(n, 2, out);
    str(n, 4, "If");
    std::string a;
    str(a, 1, branch);
    tag(a, 6, 2);                                      // AttributeProto.graph = the branch GraphProto
    varint(a, graph.size());
    a += graph;
    tag(n, 5, 2);
    varint(n, a.size());
    n += a;
    return n;
}
// A bare GraphProto -- what an `If` branch attribute carries (ModelProto wraps one, a branch is one).
inline std::string graph(const std::vector<std::string>& tensors, const std::vector<std::string>& nodes) {
    std::string g;
    for (const auto& n : nodes) {
        tag(g, 1, 2);
        varint(g, n.size());
        g += n;
    }
    str(g, 2, "crafted");
    for (const auto& t : tensors) {
        tag(g, 5, 2);
        varint(g, t.size());
        g += t;
    }
    return g;
}
inline std::string model(const std::vector<std::string>& tensors, const std::vector<std::string>& nodes) {
    const std::string g = graph(tensors, nodes);
    std::string m;
    ints(m, 1, 8);                                     // ir_version
    tag(m, 7, 2);                                      // graph
    varint(m, g.size());
    m += g;
    return m;
}
}  // namespace pb

inline void put_file(const std::string& path, const std::string& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(bytes.data(), std::streamsize(bytes.size()));
}

struct Fp32Pack {
    std::string dir;   // what `1bit serve -m` and `1bit npu-pack import` are pointed at
    int64_t second_header = 0, stride = 0;
    int hidden = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0, intermediate = 0, vocab = 0;
    int n_kv = 0, n_q = 0;
    // The pack's own sources, for a test that compares the container's tensors back against them:
    // layer 0's attention and down_proj tiles, and the head's MatMulNBits tables.
    std::vector<pi::TileW> q_proj0, down0;
    std::vector<uint8_t> qw;
    std::vector<float> scales;
    std::vector<uint8_t> qz;
    int block = 128;
};

inline Fp32Pack write_fp32_pack(const std::string& root) {
    Fp32Pack out;
    const fs::path dir = fs::path(root) / "fp32-params";
    fs::remove_all(dir);
    fs::create_directories(dir / "cache");
    const int H = 896, L = 3, heads = 14, kv_heads = 2, hd = 64, inter = 256, V = 64;
    const int n_kv = (kv_heads * hd) / 64, n_q = (heads * hd) / 64;
    const int64_t tile = pi::attn_tile_bytes(H);              // 34,816 B, the 64-row tile
    const int64_t attn_off = pi::attn_payload_off(H);         // 1,856 B
    const int64_t second = attn_off + int64_t(2 * n_kv + 2 * n_q) * tile;
    const int64_t gu_unit = pi::group_bytes(H, 128), down_group = pi::group_bytes(inter, 64);
    const int64_t gu_units = inter / 64, down_units = H / 64;
    const int64_t mlp_off = second + 64 + 2 * H;
    const int64_t stride = mlp_off + gu_units * gu_unit + 64 + down_units * down_group;
    // the geometry the importer measures its own headers from
    if (second != 1115968)
        throw std::runtime_error("the crafted .fconst's second header is " + std::to_string(second) +
                                 ", not the 0.5B pack's 1115968");

    // Scales are bf16-storable f32 values and codes/zero points are in 0..7, so no tile byte pair
    // can look like the 86 35 + ten-zero epsilon header: the locator must see exactly the headers
    // this test writes, nothing else.
    auto scale_of = [](int i) {
        static const float v[8] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
        return v[i & 7];
    };
    auto make_tile = [&](int rows, int k, int seed) {
        pi::TileW t;
        t.k = k;
        t.rows = rows;
        t.code.assign(size_t(rows) * size_t(k), 0);
        t.scale.assign(size_t(rows) * size_t(k / 128), 0.0f);
        t.zp.assign(size_t(rows) * size_t(k / 128), 0);
        t.bias.assign(rows, 0);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < k; ++c) t.code[size_t(r) * k + c] = uint8_t((r * 3 + c * 5 + seed) % 8);
            for (int b = 0; b < k / 128; ++b) {
                t.scale[size_t(r) * (k / 128) + b] = scale_of(r + b + seed);
                t.zp[size_t(r) * (k / 128) + b] = uint8_t((r + b + seed) % 8);
            }
        }
        return pi::encode_tile(t);
    };
    std::string fc(size_t(int64_t(L) * stride + 64 + H * 2), '\0');
    auto put16 = [&](int64_t off, uint16_t v) {
        fc[size_t(off)] = char(v & 0xFF);
        fc[size_t(off) + 1] = char(v >> 8);
    };
    auto put_bytes = [&](int64_t off, const std::vector<uint8_t>& b) {
        std::memcpy(&fc[size_t(off)], b.data(), b.size());
    };
    std::vector<pi::TileW> q_proj0, down0;
    for (int l = 0; l < L; ++l) {
        const int64_t base = int64_t(l) * stride;
        put16(base, 0x3586);
        put16(base + second, 0x3586);
        for (int i = 0; i < H; ++i) {
            put16(base + 64 + 2 * i, pi::bf16_bits_of(float(i + 1)));
            put16(base + second + 64 + 2 * i, pi::bf16_bits_of(float(i + 1)));
        }
        // k, q, v, o share the one payload at K = hidden on a 2-header block
        for (int i = 0; i < 2 * n_kv + 2 * n_q; ++i) {
            const std::vector<uint8_t> b = make_tile(64, H, 40 + i);
            put_bytes(base + attn_off + int64_t(i) * tile, b);
            if (l == 0 && i >= n_kv && i < n_kv + n_q) q_proj0.push_back(pi::decode_tile(b.data(), H));
        }
        for (int u = 0; u < int(gu_units); ++u)
            put_bytes(base + mlp_off + int64_t(u) * gu_unit, make_tile(128, H, 200 + u));
        for (int u = 0; u < int(down_units); ++u) {
            const std::vector<uint8_t> b = make_tile(64, inter, 300 + u);
            put_bytes(base + mlp_off + gu_units * gu_unit + 64 + int64_t(u) * down_group, b);
            if (l == 0) down0.push_back(pi::decode_tile(b.data(), inter));
        }
    }
    const int64_t tail = int64_t(L) * stride;
    put16(tail, 0x3586);
    for (int i = 0; i < H; ++i) put16(tail + 64 + 2 * i, pi::bf16_bits_of(float(i + 1)));
    put_file((dir / "dd_metastate_Llm_Token_Token_crafted.fconst").string(), fc);

    // The head the importer reads from model.onnx: MatMulNBits, block 128, f32 scales (the other
    // half of what the container has to keep; these are deliberately not bf16-representable).
    const int block = 128, kblocks = H / block;
    std::vector<uint8_t> qw(size_t(V) * size_t(kblocks) * size_t(block / 2), 0);
    std::vector<float> scales(size_t(V) * size_t(kblocks), 0.0f);
    std::vector<uint8_t> qz(size_t(V) * size_t((kblocks + 1) / 2), 0);
    for (int n = 0; n < V; ++n)
        for (int b = 0; b < kblocks; ++b) {
            scales[size_t(n) * kblocks + b] = 0.017f * float(b + 1) + 0.0003f * float(n);
            const uint8_t z = uint8_t((n + 2 * b) % 8);
            qz[size_t(n) * ((kblocks + 1) / 2) + b / 2] |= uint8_t((b & 1) ? (z << 4) : (z & 0x0F));
            for (int i = 0; i < block / 2; ++i) {
                const int k = b * block + 2 * i;
                const uint8_t lo = uint8_t((n * 3 + k * 5 + 1) % 8);
                const uint8_t hi = uint8_t((n * 5 + k * 3 + 2) % 8);
                qw[(size_t(n) * kblocks + b) * (block / 2) + i] = uint8_t(lo | (hi << 4));
            }
        }
    std::string data;
    auto append = [&](const void* p, size_t n) {
        data.append(static_cast<const char*>(p), n);
        return int64_t(data.size() - n);
    };
    std::vector<float> embed(size_t(V) * size_t(H));
    for (size_t i = 0; i < embed.size(); ++i) embed[i] = 0.01f * float(i % 97) - 0.5f;
    const int64_t embed_off = append(embed.data(), embed.size() * sizeof(float));
    const int64_t qw_off = append(qw.data(), qw.size());
    const int64_t sc_off = append(scales.data(), scales.size() * sizeof(float));
    const int64_t qz_off = append(qz.data(), qz.size());
    put_file((dir / "model.onnx.data").string(), data);
    put_file((dir / "config.json").string(),
             R"({"model_type":"qwen2","hidden_size":896,"intermediate_size":256,"num_hidden_layers":3,)"
             R"("num_attention_heads":14,"num_key_value_heads":2,"head_dim":64,"vocab_size":64,)"
             R"("rope_theta":10000.0,"tie_word_embeddings":false,"rms_norm_eps":1e-06})");
    put_file((dir / "model.onnx").string(),
             pb::model({pb::tensor("model.embed_tokens.weight", {V, H}, "model.onnx.data",
                                   uint64_t(embed_off), uint64_t(V) * H * 4),
                        pb::tensor("lm_head_qweight", {}, "model.onnx.data", uint64_t(qw_off),
                                   uint64_t(qw.size())),
                        pb::tensor("lm_head_scales", {}, "model.onnx.data", uint64_t(sc_off),
                                   uint64_t(scales.size()) * 4),
                        pb::tensor("lm_head_zeros", {}, "model.onnx.data", uint64_t(qz_off),
                                   uint64_t(qz.size()))},
                       {pb::matmulnbits("lm_head", {"x", "lm_head_qweight", "lm_head_scales", "lm_head_zeros"},
                                        H, V, 4, block)}));
    // What makes the directory a PACK to serve (app/oga_pack.h) rather than to the importer: the 1.9
    // packs ship genai_config.json empty and name nothing in it, and so does this one. The tokenizer is
    // what a container needs to be servable at all, so it is here (the importer copies it through).
    put_file((dir / "genai_config.json").string(), "{}");
    put_file((dir / "tokenizer.json").string(),
             R"({"version":"1.0","model":{"type":"BPE","vocab":{},"merges":[]},"added_tokens":[]})");
    out.dir = dir.string();
    out.second_header = second;
    out.stride = stride;
    out.hidden = H; out.layers = L; out.heads = heads; out.kv_heads = kv_heads; out.head_dim = hd;
    out.intermediate = inter; out.vocab = V; out.n_kv = n_kv; out.n_q = n_q;
    out.q_proj0 = std::move(q_proj0);
    out.down0 = std::move(down0);
    out.qw = std::move(qw);
    out.scales = std::move(scales);
    out.qz = std::move(qz);
    out.block = block;
    return out;
}

}  // namespace packfix
