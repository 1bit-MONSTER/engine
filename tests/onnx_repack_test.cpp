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
// onnx_repack_test.cpp -- engine#3859: an ORT GenAI package repacked into a GGUF, and the bytes read
// back out of that GGUF checked against the package's own arithmetic.
//
// The fixture is a package the test writes itself (genai_config.json, config.json, a hand-built
// .onnx), so this runs on any runner: no model, no device, no ONNX Runtime. What it pins is the part
// a wrong answer hides in -- the block layout:
//
//   * a 4-bit weight lands as Q4_1 with `d = block scale` and `m = -zero * scale`, so the ONNX code
//     IS ggml's nibble (element t in the low nibble, element t + 16 in the high one -- the Q4_0
//     order reads as a plausible model with the wrong numbers);
//   * an 8-bit weight whose `code - zero` fits an int8 lands as Q8_0 with `d = scale` and keeps every
//     code; one whose offsets do not fit is re-quantised and counted;
//   * the dims are reversed into ggml order, the norms are copied as F32, and every tensor the read
//     half resolved is in the file;
//   * a package that carries a weight the repack cannot express writes nothing at all.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "repack.h"
#include "audio_exec.h"
#include "onnx_graph.h"
#include "pack_import.h"

namespace {

namespace fs = std::filesystem;
int g_failures = 0;

void check(bool cond, const std::string& what) {
    if (!cond) {
        std::printf("FAIL %s\n", what.c_str());
        ++g_failures;
    }
}

void check_eq(long long got, long long want, const std::string& what) {
    if (got != want) {
        std::printf("FAIL %s: got %lld, want %lld\n", what.c_str(), got, want);
        ++g_failures;
    }
}

void check_near(double got, double want, double tol, const std::string& what) {
    if (!(std::fabs(got - want) <= tol)) {
        std::printf("FAIL %s: got %.9g, want %.9g (+-%.3g)\n", what.c_str(), got, want, tol);
        ++g_failures;
    }
}

// ---------------------------------------------------------------- the ONNX fixture (protobuf)
namespace pb {

void varint(std::string& o, uint64_t v) {
    while (v >= 0x80) {
        o.push_back(char((v & 0x7F) | 0x80));
        v >>= 7;
    }
    o.push_back(char(v));
}
void tag(std::string& o, int field, int wire) { varint(o, (uint64_t(field) << 3) | uint64_t(wire)); }
void ints(std::string& o, int field, int64_t v) {
    tag(o, field, 0);
    varint(o, uint64_t(v));
}
void str(std::string& o, int field, const std::string& v) {
    tag(o, field, 2);
    varint(o, v.size());
    o += v;
}

std::string tensor(const std::string& name, const std::vector<int64_t>& dims, int dtype, const std::string& raw) {
    std::string t;
    for (auto d : dims) ints(t, 1, d);
    ints(t, 2, dtype);
    str(t, 8, name);
    str(t, 9, raw);
    return t;
}

std::string node(const std::string& op, const std::string& name, const std::vector<std::string>& ins,
                 const std::vector<std::string>& outs, const std::map<std::string, int64_t>& attrs = {}) {
    std::string n;
    for (const auto& i : ins) str(n, 1, i);
    for (const auto& o : outs) str(n, 2, o);
    str(n, 3, name);
    str(n, 4, op);
    for (const auto& [k, v] : attrs) {
        std::string a;
        str(a, 1, k);
        ints(a, 3, v);
        str(n, 5, a);
    }
    return n;
}

std::string model(const std::vector<std::string>& nodes, const std::vector<std::string>& inits) {
    std::string g;
    for (const auto& n : nodes) str(g, 1, n);
    str(g, 2, "fixture");
    for (const auto& t : inits) str(g, 5, t);
    str(g, 11, std::string("\x0a\x09" "input_ids", 11));
    std::string m;
    str(m, 7, g);
    return m;
}

}  // namespace pb

// ---------------------------------------------------------------- a minimal GGUF reader
uint16_t rd16(const char* p) { return uint16_t(uint8_t(p[0]) | (uint8_t(p[1]) << 8)); }
uint32_t rd32(const char* p) {
    return uint32_t(uint8_t(p[0])) | (uint32_t(uint8_t(p[1])) << 8) | (uint32_t(uint8_t(p[2])) << 16) |
           (uint32_t(uint8_t(p[3])) << 24);
}
uint64_t rd64(const char* p) { return uint64_t(rd32(p)) | (uint64_t(rd32(p + 4)) << 32); }

float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | exp << 23 | mant << 13;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | mant << 13;
    } else {
        bits = sign | (exp + 127 - 15) << 23 | mant << 13;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
};

struct Gguf {
    std::string bytes;
    std::map<std::string, TensorInfo> tensors;
    size_t data_start = 0;
};

Gguf read_gguf(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + p.string());
    Gguf g;
    g.bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    const char* b = g.bytes.data();
    size_t at = 0;
    auto u32 = [&]() { const uint32_t v = rd32(b + at); at += 4; return v; };
    auto u64 = [&]() { const uint64_t v = rd64(b + at); at += 8; return v; };
    auto str = [&]() {
        const uint64_t n = u64();
        std::string s(b + at, size_t(n));
        at += size_t(n);
        return s;
    };
    if (g.bytes.size() < 24 || std::memcmp(b, "GGUF", 4) != 0) throw std::runtime_error("not a GGUF");
    at = 4;
    (void)u32();                       // version
    const uint64_t n_tensors = u64();
    const uint64_t n_kv = u64();
    for (uint64_t i = 0; i < n_kv; ++i) {
        (void)str();                   // key
        const uint32_t type = u32();
        switch (type) {
            case 0: case 1: case 7: at += 1; break;
            case 2: case 3: at += 2; break;
            case 4: case 5: case 6: at += 4; break;
            case 10: case 11: case 12: at += 8; break;
            case 8: (void)str(); break;
            case 9: {                  // array
                const uint32_t et = u32();
                const uint64_t n = u64();
                if (et == 8) {
                    for (uint64_t k = 0; k < n; ++k) (void)str();
                } else {
                    const size_t elem = (et == 0 || et == 1 || et == 7) ? 1 : (et == 2 || et == 3) ? 2 : (et <= 6) ? 4 : 8;
                    at += elem * size_t(n);
                }
                break;
            }
            default: throw std::runtime_error("unknown GGUF value type " + std::to_string(type));
        }
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo t;
        t.name = str();
        const uint32_t nd = u32();
        for (uint32_t d = 0; d < nd; ++d) t.dims.push_back(u64());
        t.type = u32();
        t.offset = u64();
        g.tensors[t.name] = t;
    }
    g.data_start = (at + 31) / 32 * 32;
    return g;
}

// ---------------------------------------------------------------- the fixture package
struct Fixture {
    // hidden 64, one layer, block 32: two projections of 32 outputs over 64 inputs.
    static constexpr int64_t H = 64, N = 32, Block = 32;
    // The int4 weight's codes and scales, so the test can compute what Q4_1 must hold.
    std::vector<uint8_t> q4_codes;   // [N, H]
    std::vector<float> q4_scales;    // [N, H/Block]
    std::vector<uint8_t> q4_zeros;   // [N, H/Block]
    std::vector<uint8_t> q8_codes;   // [N, H], offsets fit an int8 (zero point 128)
    std::vector<uint8_t> q8_exact_codes;
    fs::path dir;
};

Fixture write_package(bool with_unrepresentable) {
    Fixture f;
    f.dir = fs::temp_directory_path() /
            ("onnx_repack_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(f.dir);
    {
        std::ofstream o(f.dir / "genai_config.json");
        o << R"({"model":{"type":"qwen3","vocab_size":32,"context_length":128,"decoder":{"filename":"model.onnx",)"
             R"("hidden_size":64,"num_attention_heads":4,"num_key_value_heads":2,"num_hidden_layers":1,"head_size":16}}})";
    }
    {
        std::ofstream o(f.dir / "config.json");
        o << R"({"architectures":["Qwen3ForCausalLM"],"hidden_size":64,"intermediate_size":128,)"
             R"("num_attention_heads":4,"num_key_value_heads":2,"num_hidden_layers":1,"head_dim":16,)"
             R"("max_position_embeddings":128,"rms_norm_eps":0.000001,"rope_theta":1000000.0,"vocab_size":32})";
    }

    // 4-bit q_proj: codes 0..15, one scale and one zero point per 32-column block.
    f.q4_codes.assign(size_t(Fixture::N * Fixture::H), 0);
    f.q4_scales.assign(size_t(Fixture::N * (Fixture::H / Fixture::Block)), 0.0f);
    f.q4_zeros.assign(size_t(Fixture::N * (Fixture::H / Fixture::Block)), 0);
    std::string q4_raw;
    for (int64_t n = 0; n < Fixture::N; ++n) {
        for (int64_t b = 0; b < Fixture::H / Fixture::Block; ++b) {
            const size_t gi = size_t(n * (Fixture::H / Fixture::Block) + b);
            f.q4_scales[gi] = 0.03125f * float(b + 1);
            f.q4_zeros[gi] = uint8_t(8);
            for (int64_t t = 0; t < Fixture::Block; t += 2) {
                const uint8_t lo = uint8_t((n + t) % 16);
                const uint8_t hi = uint8_t((n + t + 1) % 16);
                f.q4_codes[size_t(n * Fixture::H + b * Fixture::Block + t)] = lo;
                f.q4_codes[size_t(n * Fixture::H + b * Fixture::Block + t + 1)] = hi;
                q4_raw.push_back(char(uint8_t(lo | (hi << 4))));   // low nibble = even column
            }
        }
    }
    std::string q4_scales_raw, q4_zeros_raw;
    for (float s : f.q4_scales) q4_scales_raw.append(reinterpret_cast<const char*>(&s), 4);
    // int4 zero points are packed two per byte, block 0 in the low nibble (as MatMulNBits stores them).
    for (int64_t n = 0; n < Fixture::N; ++n)
        for (int64_t b = 0; b < Fixture::H / Fixture::Block; b += 2) {
            const uint8_t lo = f.q4_zeros[size_t(n * (Fixture::H / Fixture::Block) + b)];
            const uint8_t hi = f.q4_zeros[size_t(n * (Fixture::H / Fixture::Block) + b + 1)];
            q4_zeros_raw.push_back(char(uint8_t(lo | (hi << 4))));
        }

    // 8-bit o_proj with zero point 128: `code - 128` is an int8, so Q8_0 keeps every code.
    f.q8_codes.assign(size_t(Fixture::N * Fixture::H), 0);
    std::string q8_raw;
    for (int64_t n = 0; n < Fixture::N; ++n)
        for (int64_t k = 0; k < Fixture::H; ++k) {
            const uint8_t code = uint8_t(128 + ((n * 3 + k * 5) % 61) - 30);   // 98..158
            f.q8_codes[size_t(n * Fixture::H + k)] = code;
            q8_raw.push_back(char(code));
        }
    std::string q8_scales_raw, q8_zeros_raw;
    for (int64_t n = 0; n < Fixture::N; ++n)
        for (int64_t b = 0; b < Fixture::H / Fixture::Block; ++b) {
            const float s = 0.0078125f * float(b + 1);
            q8_scales_raw.append(reinterpret_cast<const char*>(&s), 4);
            q8_zeros_raw.push_back(char(128));
        }

    // 8-bit up_proj with zero point 0: `code - 0` reaches 255 and does not fit, so this one is the
    // re-quantising arm.
    std::string q8r_raw;
    for (int64_t n = 0; n < Fixture::N; ++n)
        for (int64_t k = 0; k < Fixture::H; ++k) q8r_raw.push_back(char(uint8_t((n * 7 + k * 11) % 256)));
    std::string q8r_scales_raw, q8r_zeros_raw;
    for (int64_t n = 0; n < Fixture::N; ++n)
        for (int64_t b = 0; b < Fixture::H / Fixture::Block; ++b) {
            const float s = 0.001953125f * float(b + 1);
            q8r_scales_raw.append(reinterpret_cast<const char*>(&s), 4);
            q8r_zeros_raw.push_back(char(0));
        }

    // An f32 norm, copied unchanged.
    std::string norm_raw;
    for (int64_t i = 0; i < Fixture::H; ++i) {
        const float v = 1.0f + 0.01f * float(i);
        norm_raw.append(reinterpret_cast<const char*>(&v), 4);
    }

    std::vector<std::string> inits, nodes;
    inits.push_back(pb::tensor("model.layers.0.attn.q_proj.MatMulNBits.qweight",
                               {Fixture::N, Fixture::H / Fixture::Block, Fixture::Block / 2}, 2, q4_raw));
    inits.push_back(pb::tensor("model.layers.0.attn.q_proj.MatMulNBits.scales", {Fixture::N, 1}, 1, q4_scales_raw));
    inits.push_back(pb::tensor("model.layers.0.attn.q_proj.MatMulNBits.qzeros",
                               {Fixture::N, (Fixture::H / Fixture::Block + 1) / 2}, 2, q4_zeros_raw));
    inits.push_back(pb::tensor("model.layers.0.attn.o_proj.MatMulNBits.qweight", {Fixture::N, Fixture::H}, 2, q8_raw));
    inits.push_back(pb::tensor("model.layers.0.attn.o_proj.MatMulNBits.scales", {Fixture::N, 2}, 1, q8_scales_raw));
    inits.push_back(pb::tensor("model.layers.0.attn.o_proj.MatMulNBits.qzeros", {Fixture::N, 2}, 2, q8_zeros_raw));
    inits.push_back(pb::tensor("model.layers.0.mlp.up_proj.MatMulNBits.qweight", {Fixture::N, Fixture::H}, 2, q8r_raw));
    inits.push_back(pb::tensor("model.layers.0.mlp.up_proj.MatMulNBits.scales", {Fixture::N, 2}, 1, q8r_scales_raw));
    inits.push_back(pb::tensor("model.layers.0.mlp.up_proj.MatMulNBits.qzeros", {Fixture::N, 2}, 2, q8r_zeros_raw));
    inits.push_back(pb::tensor("model.layers.0.input_layernorm.weight", {Fixture::H}, 1, norm_raw));

    nodes.push_back(pb::node("MatMulNBits", "/model/layers.0/attn/q_proj/MatMulNBits",
                             {"input_ids", "model.layers.0.attn.q_proj.MatMulNBits.qweight",
                              "model.layers.0.attn.q_proj.MatMulNBits.scales",
                              "model.layers.0.attn.q_proj.MatMulNBits.qzeros"},
                             {"q_out"}, {{"K", Fixture::H}, {"N", Fixture::N}, {"bits", 4}, {"block_size", 32}}));
    nodes.push_back(pb::node("MatMulNBits", "/model/layers.0/attn/o_proj/MatMulNBits",
                             {"q_out", "model.layers.0.attn.o_proj.MatMulNBits.qweight",
                              "model.layers.0.attn.o_proj.MatMulNBits.scales",
                              "model.layers.0.attn.o_proj.MatMulNBits.qzeros"},
                             {"o_out"}, {{"K", Fixture::H}, {"N", Fixture::N}, {"bits", 8}, {"block_size", 32}}));
    nodes.push_back(pb::node("MatMulNBits", "/model/layers.0/mlp/up_proj/MatMulNBits",
                             {"o_out", "model.layers.0.mlp.up_proj.MatMulNBits.qweight",
                              "model.layers.0.mlp.up_proj.MatMulNBits.scales",
                              "model.layers.0.mlp.up_proj.MatMulNBits.qzeros"},
                             {"up_out"}, {{"K", Fixture::H}, {"N", Fixture::N}, {"bits", 8}, {"block_size", 32}}));

    if (with_unrepresentable) {
        // A weight the graph computes: the repack must refuse it by name and write nothing.
        inits.push_back(pb::tensor("model.layers.0.mlp.down_proj.scaled", {Fixture::H, Fixture::H}, 1,
                                   std::string(size_t(Fixture::H * Fixture::H * 4), '\0')));
        nodes.push_back(pb::node("Mul", "/model/layers.0/mlp/down_proj/Mul",
                                 {"model.layers.0.mlp.down_proj.scaled", "one"}, {"down_computed"}));
        nodes.push_back(pb::node("MatMulNBits", "/model/layers.0/mlp/down_proj/MatMulNBits",
                                 {"up_out", "down_computed", "model.layers.0.mlp.up_proj.MatMulNBits.scales"},
                                 {"down_out"},
                                 {{"K", Fixture::H}, {"N", Fixture::N}, {"bits", 8}, {"block_size", 32}}));
    }

    // A tokenizer small enough to write here: the writer reads model.vocab and the merges, and takes
    // the vocabulary size from them (the GGUF's `vocab_size` is this list's length).
    {
        std::ofstream o(f.dir / "tokenizer.json");
        o << R"({"version":"1.0","model":{"type":"BPE","unk_token":"<unk>","vocab":{)"
             R"("<unk>":0,"<s>":1,"</s>":2,"a":3,"b":4,"c":5,"d":6,"e":7,"f":8,"g":9,"h":10,"i":11,)"
             R"("j":12,"k":13,"l":14,"m":15,"n":16,"o":17,"p":18,"q":19,"r":20,"s":21,"t":22,"u":23,)"
             R"("v":24,"w":25,"x":26,"y":27,"z":28,".":29,",":30,"\n":31},)"
             R"("merges":["a b","c d","e f"]},"added_tokens":[]})";
    }
    {
        std::ofstream o(f.dir / "tokenizer_config.json");
        o << R"({"bos_token":"<s>","eos_token":"</s>","unk_token":"<unk>","add_bos_token":true})";
    }
    {
        std::ofstream o(f.dir / "model.onnx", std::ios::binary);
        const std::string bytes = pb::model(nodes, inits);
        o.write(bytes.data(), std::streamsize(bytes.size()));
    }
    return f;
}

}  // namespace

int main() {
    // ---- arm 1: the repack itself, read back out of the GGUF --------------------------------------
    const Fixture f = write_package(false);
    const fs::path out = f.dir / "out.gguf";
    onebit::onnx::repack::Report rep;
    try {
        rep = onebit::onnx::repack::repack(f.dir.string(), out.string());
    } catch (const std::exception& e) {
        check(false, std::string("the fixture package repacks: ") + e.what());
        fs::remove_all(f.dir);
        std::printf("FAILED: %d\n", g_failures);
        return 1;
    }
    check_eq(static_cast<long long>(rep.tensors), 4, "four tensors written: two 4-bit arms and two 8-bit, plus the norm");
    check_eq(static_cast<long long>(rep.q4_weights), 1, "one Q4_1 weight");
    check_eq(static_cast<long long>(rep.q8_weights), 2, "two Q8_0 weights");
    check(rep.q8_blocks_exact > 0, "the zero-point-128 weight keeps its codes");
    check(rep.q8_blocks_requantised > 0, "the zero-point-0 weight is re-quantised, and counted");
    check(rep.q8_worst_delta < 5e-3, "the re-quantised blocks stay inside a Q8_0 step (bar 5e-3)");

    Gguf g;
    try {
        g = read_gguf(out);
    } catch (const std::exception& e) {
        check(false, std::string("the GGUF reads back: ") + e.what());
        fs::remove_all(f.dir);
        std::printf("FAILED: %d\n", g_failures);
        return 1;
    }
    check_eq(static_cast<long long>(g.tensors.size()), 4, "the file carries four tensors");
    const auto* q4 = g.tensors.count("blk.0.attn_q.weight") ? &g.tensors.at("blk.0.attn_q.weight") : nullptr;
    const auto* q8 = g.tensors.count("blk.0.attn_output.weight") ? &g.tensors.at("blk.0.attn_output.weight") : nullptr;
    const auto* norm = g.tensors.count("blk.0.attn_norm.weight") ? &g.tensors.at("blk.0.attn_norm.weight") : nullptr;
    check(q4 != nullptr, "the 4-bit q_proj is blk.0.attn_q.weight");
    check(q8 != nullptr, "the 8-bit o_proj is blk.0.attn_output.weight");
    check(norm != nullptr, "the norm is blk.0.attn_norm.weight");
    if (q4 != nullptr) {
        check_eq(q4->type, 3, "Q4_1 is ggml type 3");
        check(q4->dims.size() == 2 && q4->dims[0] == uint64_t(Fixture::H) && q4->dims[1] == uint64_t(Fixture::N),
              "the dims are reversed into ggml order (dims[0] is the input width)");
        // Decode the first block and compare with `(code - zero) * scale`.
        const char* base = g.bytes.data() + g.data_start + q4->offset;
        const double d = f16_to_f32(rd16(base));
        const double m = f16_to_f32(rd16(base + 2));
        const double s = double(f.q4_scales[0]);
        const double zp = double(f.q4_zeros[0]);
        check_near(d, s, std::fabs(s) * 6e-4, "Q4_1 d is the block scale");
        check_near(m, -zp * s, std::fabs(zp * s) * 6e-4, "Q4_1 m is -zero * scale");
        double worst = 0.0;
        for (int64_t t = 0; t < Fixture::Block; ++t) {
            const uint8_t byte = uint8_t(base[4 + (t < 16 ? t : t - 16)]);
            const int code = (t < 16) ? (byte & 0x0F) : (byte >> 4);
            const double want = (double(f.q4_codes[size_t(t)]) - zp) * s;
            const double got = double(code) * d + m;
            worst = std::max(worst, std::fabs(got - want));
        }
        check(worst <= std::fabs(s) * 6e-4 * 16.0, "every Q4_1 element is the ONNX value (f16 d/m rounding only)");
        check_near(worst, 0.0, 1e-9, "Q4_1 block 0 is bit-exact at this scale");
    }
    if (q8 != nullptr) {
        check_eq(q8->type, 8, "Q8_0 is ggml type 8");
        const char* base = g.bytes.data() + g.data_start + q8->offset;
        const double d = f16_to_f32(rd16(base));
        check_near(d, double(0.0078125f), 0.0078125 * 6e-4, "Q8_0 d is the ONNX block scale");
        int same = 0;
        for (int64_t t = 0; t < Fixture::Block; ++t) {
            const int8_t q = int8_t(uint8_t(base[2 + t]));
            if (q == int(f.q8_codes[size_t(t)]) - 128) ++same;
        }
        check_eq(same, Fixture::Block, "every Q8_0 code is the ONNX code's offset, unchanged");
    }
    if (norm != nullptr) check_eq(norm->type, 0, "the f32 norm is ggml type 0 (F32)");

    // ---- arm 2: a package with a weight the repack cannot express writes nothing -------------------
    const Fixture bad = write_package(true);
    const fs::path bad_out = bad.dir / "bad.gguf";
    bool threw = false;
    try {
        onebit::onnx::repack::repack(bad.dir.string(), bad_out.string());
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("down_proj") != std::string::npos;
    }
    check(threw, "a computed weight is refused by name");
    check(!fs::exists(bad_out), "and nothing is written");

    // ---- arm 3: the reader orders an UNSORTED graph, and refuses a cycle by name (engine#3865) ------------
    // ONNX does not require `graph.node` to be topologically sorted. A real Quark QDQ graph is not: `amd/sesr` puts the
    // `Transpose` producing `Model::input_0_transpose` at node 242 and its consumer at node 3. Before this arm, the
    // reader took file order as execution order, so such a graph was rejected ("... is not produced earlier").
    {
        const fs::path d = fs::temp_directory_path() /
                           ("onnx_order_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d);

        // consumer FIRST in the file, producer second: `mid` is not available when the first node is read.
        const std::string unsorted = pb::model({pb::node("Relu", "n1", {"mid"}, {"out"}),
                                                pb::node("Relu", "n2", {"input_ids"}, {"mid"})},
                                               {});
        { std::ofstream o(d / "unsorted.onnx", std::ios::binary); o << unsorted; }
        // The default must not move anything: a consumer that works on file order (the audio executor's step cache)
        // has to keep getting file order, so the first half of this arm is the flag being OFF.
        onebit::npu::pack_import::OnnxGraphInfo unsorted_default;
        bool default_kept = true;
        try {
            unsorted_default = onebit::npu::pack_import::parse_onnx_graph((d / "unsorted.onnx").string());
        } catch (const std::exception&) {
            default_kept = false;
        }
        check(default_kept && unsorted_default.nodes.size() == 2,
              "by default the reader leaves node order exactly as the file has it");
        if (default_kept && unsorted_default.nodes.size() == 2)
            check(unsorted_default.nodes[0].ins.size() == 1 && unsorted_default.nodes[0].ins[0] == "mid",
                  "and that means the consumer-first node is still first (opt-in only)");

        onebit::npu::pack_import::OnnxGraphInfo g;
        bool parsed = true;
        try {
            g = onebit::npu::pack_import::parse_onnx_graph((d / "unsorted.onnx").string(), /*fold_constants=*/false,
                                                           /*sort_nodes=*/true);
        } catch (const std::exception& e) {
            parsed = false;
            std::printf("FAIL an unsorted graph parses: %s\n", e.what());
            ++g_failures;
        }
        if (parsed) {
            check_eq(static_cast<long long>(g.nodes.size()), 2ll, "both nodes survive the sort");
            if (g.nodes.size() == 2) {
                check(g.nodes[0].ins.size() == 1 && g.nodes[0].ins[0] == "input_ids",
                      "the producer is ordered first, so its consumer can resolve it");
                check(g.nodes[0].outs.size() == 1 && g.nodes[0].outs[0] == "mid", "and it is the node that makes `mid`");
                check(g.nodes[1].ins.size() == 1 && g.nodes[1].ins[0] == "mid", "the consumer comes second");
            }
        }

        // a cycle cannot be ordered: refused, and the message names the op rather than a node index.
        const std::string cyclic = pb::model({pb::node("Relu", "a", {"y"}, {"x"}), pb::node("Relu", "b", {"x"}, {"y"})}, {});
        { std::ofstream o(d / "cyclic.onnx", std::ios::binary); o << cyclic; }
        bool cycle_refused = false;
        std::string why;
        try {
            onebit::npu::pack_import::parse_onnx_graph((d / "cyclic.onnx").string(), /*fold_constants=*/false,
                                                       /*sort_nodes=*/true);
        } catch (const std::runtime_error& e) {
            why = e.what();
            cycle_refused = why.find("not a DAG") != std::string::npos && why.find("Relu") != std::string::npos;
        }
        check(cycle_refused, "a cyclic graph is refused as 'not a DAG', naming the op");
        std::printf("  ordering: an unsorted graph comes back dependency-ordered, a cycle is refused by name\n");
        fs::remove_all(d);
    }

    // ---- arm 4: the step cache over a SORTED graph, without a whisper model (fleet BACKLOG 12-11, pi-npuload) ----
    // `sort_nodes` is opt-in because "the audio executor's step cache depends on the file's own order today --
    // turning the sort on for it changed which tensor it replayed at step 2 and broke a route that worked"
    // (npu/onnx_graph.h). That claim had no reproduction without a model, which is why it could not be fixed:
    // this arm is the reproduction, and it needs no model.
    //
    // The same graph is written twice -- once already topological, once shuffled -- and both are driven for two
    // steps with a DecoderStepCache. A cached step 2 must equal the same window run without a cache, byte for
    // byte, and the sort must not change how many nodes the cache calls step-invariant. The graph is
    // order-sensitive on purpose: `k = Mul(m, m)` is step-invariant only if `m = Add(B, B)` was already made
    // when the invariance pass reached it, so a single-pass pass over two different node orders can disagree.
    {
        const fs::path d = fs::temp_directory_path() /
                           ("onnx_stepcache_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d);
        auto raw_of = [](const std::vector<float>& v) {
            return std::string(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
        };
        // T is the embedding table [4,2]; B is shaped like the Gather's output so Add(p, k) broadcasts exactly.
        const std::string init_t = pb::tensor("T", {4, 2}, 1, raw_of({0.5f, -1.0f, 2.0f, 0.25f, -0.75f, 1.5f, 0.125f, 3.0f}));
        const std::string init_w = pb::tensor("W", {2, 2}, 1, raw_of({1.0f, 0.5f, -0.5f, 2.0f}));
        const std::string init_b = pb::tensor("B", {1, 4, 2}, 1,
                                              raw_of({0.25f, 0.5f, -0.25f, 0.75f, 0.125f, -0.5f, 0.375f, 1.0f}));
        const std::string n_m = pb::node("Add", "n_m", {"B", "B"}, {"m"});            // invariant: inits only
        const std::string n_k = pb::node("Mul", "n_k", {"m", "m"}, {"k"});            // invariant iff `m` came first
        const std::string n_e = pb::node("Gather", "n_e", {"T", "input_ids"}, {"e"}); // variant: the token window
        const std::string n_p = pb::node("MatMul", "n_p", {"e", "W"}, {"p"});         // variant
        const std::string n_q = pb::node("Add", "n_q", {"p", "k"}, {"out"});          // variant, reads the chain
        const std::string depth_first = pb::model({n_m, n_k, n_e, n_p, n_q}, {init_t, init_w, init_b});
        const std::string shuffled = pb::model({n_q, n_k, n_m, n_p, n_e}, {init_t, init_w, init_b});
        { std::ofstream o(d / "topo.onnx", std::ios::binary); o << depth_first; }
        { std::ofstream o(d / "shuffled.onnx", std::ios::binary); o << shuffled; }

        // two token windows over the same table, so step 2 differs from step 1 (the arm is not vacuous)
        const int64_t toks_a[4] = {0, 1, 2, 3};
        const int64_t toks_b[4] = {3, 2, 1, 0};
        struct Outcome {
            bool ok = false;
            std::string why;
            size_t invariant = 0;
            bool step2_matches = false;
            bool step2_differs_from_step1 = false;
        };
        auto drive = [&](const char* file, bool sorted) {
            Outcome r;
            onebit::npu::pack_import::OnnxGraphInfo g;
            try {
                g = onebit::npu::pack_import::parse_onnx_graph((d / file).string(), /*fold_constants=*/false, sorted);
            } catch (const std::exception& e) {
                r.why = std::string("parse: ") + e.what();
                return r;
            }
            using onebit::npu::pack_import::run_decoder_graph;
            onebit::npu::pack_import::DecoderStepCache sc;
            onebit::npu::pack_import::AudioRunResult c1, c2, u2;
            std::vector<int64_t> no_dims;
            const bool ok = run_decoder_graph(g, toks_a, 4, nullptr, no_dims, "out", &c1, &r.why, &sc) &&
                            run_decoder_graph(g, toks_b, 4, nullptr, no_dims, "out", &c2, &r.why, &sc) &&
                            run_decoder_graph(g, toks_b, 4, nullptr, no_dims, "out", &u2, &r.why);
            r.ok = ok;
            r.invariant = sc.invariant_nodes;
            if (!ok) return r;
            r.step2_matches = c2.data.size() == u2.data.size() &&
                              std::memcmp(c2.data.data(), u2.data.data(), u2.data.size() * sizeof(float)) == 0;
            r.step2_differs_from_step1 = c1.data != c2.data;
            return r;
        };
        const Outcome topo = drive("topo.onnx", /*sorted=*/false);
        const Outcome sorted = drive("shuffled.onnx", /*sorted=*/true);

        check(topo.ok, "a topological decoder runs two steps with a cache: " + topo.why);
        check(sorted.ok, "the same graph shuffled and sorted runs two steps with a cache: " + sorted.why);
        if (topo.ok && sorted.ok) {
            check(topo.step2_matches, "file order: the cached step 2 equals the uncached run byte for byte");
            check(sorted.step2_matches, "sorted: the cached step 2 equals the uncached run byte for byte");
            check(topo.step2_differs_from_step1 && sorted.step2_differs_from_step1,
                  "and both windows differ from each other, so neither arm is vacuous");
            check(sorted.invariant == topo.invariant,
                  "the sort does not change which nodes the cache treats as step-invariant (file " +
                      std::to_string(topo.invariant) + ", sorted " + std::to_string(sorted.invariant) + ")");
        }
        std::printf("  step cache x sort: topological %zu invariant, shuffled+sorted %zu invariant\n", topo.invariant,
                    sorted.invariant);
        fs::remove_all(d);
    }

    // ---- arm 5: an op whose DATA input is an initializer no earlier node loaded (fleet BACKLOG 12-11, cl-review) ----
    // Whisper ties its output head to the embedding: `Transpose(model.decoder.embed_tokens.weight)` feeds the last
    // MatMul, and the same table feeds the first Gather. In the export's own order the Gather runs first and loads
    // the table into the run as a side effect, so the Transpose finds it. Sorted, the Transpose depends on nothing
    // and runs first -- and it read its input as "a tensor an earlier node produced", so the real whisper pair
    // failed at window 0 with "node input 'model.decoder.embed_tokens.weight' was never produced". This graph is
    // that shape in four nodes, written with the Transpose FIRST (a valid order: its only input is an initializer),
    // and driven for two steps with a cache, so it fails the same way without a model and without the sort.
    {
        const fs::path d = fs::temp_directory_path() /
                           ("onnx_tiedhead_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(d);
        auto raw_of = [](const std::vector<float>& v) {
            return std::string(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
        };
        const std::string init_t = pb::tensor("T", {4, 2}, 1, raw_of({0.5f, -1.0f, 2.0f, 0.25f, -0.75f, 1.5f, 0.125f, 3.0f}));
        const std::string n_h = pb::node("Transpose", "n_h", {"T"}, {"Th"});           // the tied head: T^T, [2,4]
        const std::string n_e = pb::node("Gather", "n_e", {"T", "input_ids"}, {"e"});  // the embedding: [1,4,2]
        const std::string n_o = pb::node("MatMul", "n_o", {"e", "Th"}, {"out"});        // logits: [1,4,4]
        const std::string head_first = pb::model({n_h, n_e, n_o}, {init_t});
        const std::string gather_first = pb::model({n_e, n_h, n_o}, {init_t});
        { std::ofstream o(d / "head_first.onnx", std::ios::binary); o << head_first; }
        { std::ofstream o(d / "gather_first.onnx", std::ios::binary); o << gather_first; }

        const int64_t toks_a[4] = {0, 1, 2, 3};
        const int64_t toks_b[4] = {3, 2, 1, 0};
        auto run2 = [&](const char* file, bool sort, std::vector<float>* step2, std::string* why) {
            onebit::npu::pack_import::OnnxGraphInfo g;
            try {
                g = onebit::npu::pack_import::parse_onnx_graph((d / file).string(), /*fold_constants=*/false,
                                                               /*sort_nodes=*/sort);
            } catch (const std::exception& e) {
                *why = std::string("parse: ") + e.what();
                return false;
            }
            using onebit::npu::pack_import::run_decoder_graph;
            onebit::npu::pack_import::DecoderStepCache sc;
            onebit::npu::pack_import::AudioRunResult c1, c2, u2;
            std::vector<int64_t> no_dims;
            if (!run_decoder_graph(g, toks_a, 4, nullptr, no_dims, "out", &c1, why, &sc) ||
                !run_decoder_graph(g, toks_b, 4, nullptr, no_dims, "out", &c2, why, &sc) ||
                !run_decoder_graph(g, toks_b, 4, nullptr, no_dims, "out", &u2, why))
                return false;
            if (c2.data != u2.data) {
                *why = "the cached step 2 differs from the uncached run";
                return false;
            }
            *step2 = c2.data;
            return true;
        };
        std::vector<float> want, got;
        std::string why_g, why_h;
        const bool ok_g = run2("gather_first.onnx", false, &want, &why_g);
        const bool ok_h = run2("head_first.onnx", false, &got, &why_h);
        check(ok_g, "the tied head in the export's order (Gather first) runs two cached steps: " + why_g);
        check(ok_h, "the tied head with the Transpose first reads its initializer and runs two cached steps: " + why_h);
        if (ok_g && ok_h) {
            // logits[0][i][j] = T[tok_i] . T[j]; step 2's first token is 3, so element [0][0][3] is T[3] . T[3]
            check(want.size() == 16 && want[3] == 0.125f * 0.125f + 3.0f * 3.0f,
                  "the logits are T[tok] . T[j] (step 2, token 3 against row 3)");
            check(got == want, "and the node order does not change a single logit");
        }
        // engine#4287 + engine#4257: the SORTED graph, which is what the audio routes ask for. #4287 made
        // `Transpose` read an initializer operand, so a sorted decoder keeps this shape working; this arm is the
        // two-step witness the routes' `sort_nodes` needs -- sorted, cached for two steps, and the same logits as
        // the file-order run, for both exports.
        std::vector<float> want_s, got_s;
        std::string why_gs, why_hs;
        const bool ok_gs = run2("gather_first.onnx", true, &want_s, &why_gs);
        const bool ok_hs = run2("head_first.onnx", true, &got_s, &why_hs);
        check(ok_gs, "a sorted graph runs two cached steps: " + why_gs);
        check(ok_hs, "a sorted graph written Transpose-first runs two cached steps too: " + why_hs);
        if (ok_gs && ok_hs && ok_g) {
            check(want_s == want, "and the sort does not change a single logit of the export-order run");
            check(got_s == want, "nor of the Transpose-first one");
        }
        fs::remove_all(d);
    }

    fs::remove_all(f.dir);
    fs::remove_all(bad.dir);
    if (g_failures != 0) {
        std::printf("FAILED: %d\n", g_failures);
        return 1;
    }
    std::printf("onnx_repack: ok\n");
    return 0;
}
