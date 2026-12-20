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

// onnx/genai.cpp -- see onnx/genai.h. Two readers of ours are reused and none is copied: the graph
// comes from `parse_onnx_graph` (npu/onnx_graph.h, engine#1931), and the names become GGUF tensors
// through `hf2gguf::gguf_name_for` (app/hf2gguf.cpp, the pinned fork's own map, engine#3857).

#include "genai.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <nlohmann/json.hpp>

#include "hf2gguf.h"      // gguf_name_for / arch_for: the GGUF spelling of a name (engine#3857)
#include "onnx_graph.h"   // parse_onnx_graph: the ONNX graph, read by the engine (engine#1931)
#include "pack_import.h"  // rope_cache_best_theta: which theta a precomputed cos_cache was built with

namespace onebit::onnx::genai {
namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using onebit::npu::pack_import::OnnxGraphInfo;
using onebit::npu::pack_import::OnnxInit;
using onebit::npu::pack_import::OnnxNodeInfo;

// TensorProto.DataType: the four a GenAI package uses for weights.
constexpr int kFloat = 1, kUint8 = 2, kFloat16 = 10, kBfloat16 = 16;

bool ends_with(const std::string& s, const std::string& t) {
    return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
}

std::string dtype_name(int dt) {
    switch (dt) {
        case kFloat: return "FLOAT";
        case kUint8: return "UINT8";
        case kFloat16: return "FLOAT16";
        case kBfloat16: return "BFLOAT16";
        case 7: return "INT64";
        case 6: return "INT32";
        case 9: return "BOOL";
        default: return "type " + std::to_string(dt);
    }
}

uint64_t element_size(int dt) {
    switch (dt) {
        case kFloat: return 4;
        case kUint8: return 1;
        case kFloat16:
        case kBfloat16: return 2;
        default: return 0;
    }
}

uint64_t dims_product(const std::vector<int64_t>& d) {
    uint64_t n = 1;
    for (int64_t v : d) n *= static_cast<uint64_t>(v < 0 ? 0 : v);
    return n;
}

uint64_t tensor_bytes(const OnnxInit& t) {
    // An external initializer states its length; an inline one is its `raw_data`.
    return t.location.empty() ? t.raw_len : t.length;
}

// engine#3859: higher-precision packages keep cos_cache/sin_cache and the weights in the external
// `model.onnx.data` side file. Reading the cache's slice is enough to fit its theta (the weights stay
// unread until the repack). Inline data still takes the inline path.
float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            bits = sign | (exp << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

bool read_init_slice(const fs::path& root, const OnnxInit& t, uint64_t need, std::vector<uint8_t>& out) {
    out.resize(static_cast<size_t>(need));
    if (t.raw != nullptr) {
        if (t.raw_len < need) return false;
        std::memcpy(out.data(), t.raw, static_cast<size_t>(need));
        return true;
    }
    if (t.location.empty()) return false;
    std::ifstream in(root / t.location, std::ios::binary);
    if (!in) return false;
    in.seekg(static_cast<std::streamoff>(t.offset));
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(need));
    return static_cast<uint64_t>(in.gcount()) == need;
}

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + p.string());
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

json read_json(const fs::path& p, bool required) {
    std::error_code ec;
    if (!fs::exists(p, ec)) {
        if (required) throw std::runtime_error(p.string() + " is missing");
        return json::object();
    }
    try {
        return json::parse(read_file(p));
    } catch (const json::exception& e) {
        throw std::runtime_error(p.string() + ": " + e.what());
    }
}

int64_t json_int(const json& j, const char* key, int64_t fallback = 0) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_number()) return fallback;
    return it->get<int64_t>();
}

double json_num(const json& j, const char* key, double fallback) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_number()) return fallback;
    return it->get<double>();
}

// ------------------------------------------------------------------ the graph's spelling -> HF's
//
// engine#3859: an `onnx-community` export does not spell a tensor the way the checkpoint does, and
// the HF->GGUF map (engine#3857) keys on the checkpoint's spelling. Measured on
// `onnx-community/Qwen3-0.6B-ONNX` (`onnxruntime/cpu_and_mobile/cpu-int4-kld-block-128`, 2026-12-10):
//
//   model.layers.0.attn.q_proj.MatMulNBits.qweight   -> model.layers.0.self_attn.q_proj.weight
//   model.layers.0.attn.q_norm.layernorm.weight      -> model.layers.0.self_attn.q_norm.weight
//   model.layers.0.input_layernorm.weight            -> unchanged
//   model.layers.28.final_norm_layernorm.weight      -> model.norm.weight   (28 = block count)
//   model.embed_tokens.qweight                       -> model.embed_tokens.weight
//
// The rules are mechanical and the map decides the rest: a name this cannot reach is a refusal
// naming both spellings, never a tensor written under a guessed name.
// engine#3859: a higher-precision ORT GenAI export (Starling fp32, xiaoyao fp16) carries plain
// `MatMul` weights, not `MatMulNBits`: `<proj>.MatMul.weight` is the checkpoint's `<proj>.weight`.
// The suffix is stripped before the checkpoint spelling (`attn.` -> `self_attn.`) is mapped.
std::string hf_spelling(const std::string& onnx_name, int64_t layers) {
    std::string n = onnx_name;
    for (const char* suffix : {".MatMulNBits.qweight", ".MatMulNBits.scales", ".MatMulNBits.qzeros", ".qweight",
                                ".MatMul.weight"}) {
        const std::string sfx = suffix;
        if (ends_with(n, sfx)) {
            n.resize(n.size() - sfx.size());
            n += ".weight";
            break;
        }
    }
    // The export keeps `model.layers.<N>.final_norm_layernorm` beside the blocks; the checkpoint
    // (and the map) call it `model.norm`.
    if (layers > 0) {
        const std::string at = "model.layers." + std::to_string(layers) + ".final_norm_layernorm";
        if (n == at + ".weight") return "model.norm.weight";
    }
    // `attn.` is the export's block name; `self_attn.` is the checkpoint's.
    for (size_t at = n.find(".attn."); at != std::string::npos; at = n.find(".attn.", at + 1))
        n.replace(at, 6, ".self_attn.");
    // `...q_norm.layernorm.weight` is two names' worth of spelling for one tensor.
    if (ends_with(n, ".layernorm.weight")) n.resize(n.size() - std::strlen(".layernorm.weight")), n += ".weight";
    return n;
}

// ------------------------------------------------------------------ refusals, collected by name
struct Reader {
    const OnnxGraphInfo* g = nullptr;
    std::map<std::string, const OnnxInit*> inits;
    std::map<std::string, const OnnxNodeInfo*> producer;   // output name -> the node that makes it
    std::set<std::string> consumed;                        // initializers a quantised weight owns
    Model m;
    int64_t layers = 0;

    void refuse(const std::string& name, const std::string& why) {
        m.refusals.push_back((name.empty() ? std::string("<unnamed>") : name) + ": " + why);
    }

    // The GGUF tensor for an ONNX initializer, or "" with the reason in `*why`.
    std::string name_for(const std::string& onnx_name, const std::string& arch, std::string* why) const {
        const std::string hf = hf_spelling(onnx_name, layers);
        const std::string gguf = onebit::hf2gguf::gguf_name_for(arch, hf);
        if (gguf.empty()) {
            if (why != nullptr)
                *why = "no GGUF tensor for this name (ONNX `" + onnx_name + "`, read as the checkpoint's `" + hf +
                       "`, which the " + arch + " map in this build does not know)";
            return std::string();
        }
        return gguf;
    }

    // A quantised projection or embedding table. Returns false when the node is a refusal already
    // recorded (the caller keeps walking: one bad weight must not hide the rest of the report).
    bool weight_of(const OnnxNodeInfo& node, Kind kind, const std::string& arch) {
        const std::string label = node.name.empty() ? (kind == Kind::kMatMulNBits ? "/MatMulNBits"
                                                                                  : "/GatherBlockQuantized")
                                                    : node.name;
        // input 0 is what the node multiplies; 1..3 are the weight, the scales and (optionally) the
        // zeros. GatherBlockQuantized orders them (table, indices, scales, zeros).
        // `MatMulNBits` is (data, qweight, scales[, zeros]) and `GatherBlockQuantized` is
        // (table, indices, scales[, zeros]), so the scales are input 2 in both and the codes are
        // input 1 or 0. A node with fewer inputs than that is refused rather than read shifted.
        const size_t at = (kind == Kind::kMatMulNBits) ? 1 : 0;
        if (node.ins.size() < 3) {
            refuse(label, "the node carries " + std::to_string(node.ins.size()) +
                              " inputs; a quantised weight is (data, qweight, scales[, zeros])");
            return false;
        }
        auto input = [&](size_t i) -> std::string {
            return node.ins.size() > i ? node.ins[i] : std::string();
        };
        const std::string code_name = input(at);
        const std::string scale_name = input(2);
        std::string zero_name = input(3);   // "" when the node has none

        auto attr = [&](const char* k, int64_t fallback) -> int64_t {
            const auto it = node.attrs.find(k);
            return it == node.attrs.end() ? fallback : it->second;
        };

        Weight w;
        w.node = label;
        w.kind = kind;
        w.bits = attr("bits", 0);
        w.block = attr("block_size", 0);
        w.N = attr("N", 0);
        w.K = attr("K", 0);

        // The weight, which has to be a plain initializer -- possibly the tied head's, reached
        // through one Reshape.
        const OnnxInit* code = nullptr;
        if (code_name.empty()) {
            refuse(label, "the node names no weight input");
            return false;
        }
        auto it = inits.find(code_name);
        if (it != inits.end()) {
            code = it->second;
        } else {
            const auto prod = producer.find(code_name);
            const std::string op = prod == producer.end() ? std::string() : prod->second->op;
            if (op == "Reshape" && prod->second->ins.size() > 0) {
                const auto src = inits.find(prod->second->ins[0]);
                if (src != inits.end()) {
                    // engine#3859: the tied head. `lm_head` is `Reshape(embed_tokens.qweight)` in
                    // every onnx-community int4 package measured, so the output weight is the
                    // embedding's bytes, not a tensor of its own; llama.cpp ties them the same way,
                    // and this is reported rather than turned into a second copy.
                    m.tied_output = true;
                    m.tie_source = src->second->name;
                    m.ignored.push_back(label + ": tied to " + src->second->name +
                                        " (a Reshape of it; llama.cpp writes no second copy)");
                    return false;
                }
            }
            refuse(label, "the weight `" + code_name + "` is the output of " +
                              (op.empty() ? std::string("no node in this graph") : "`" + op + "`") +
                              ", not a plain initializer; the repack copies initializers and refuses anything the "
                              "graph computes at load");
            return false;
        }
        w.onnx = code->name;
        w.code_dtype = dtype_name(code->dtype);
        w.code_bytes = tensor_bytes(*code);
        w.external = !code->location.empty();
        w.code = Weight::Slab{code->raw, code->location, code->offset};
        consumed.insert(code->name);

        // A gathered embedding table states no K and N in the node (there is no matmul); its own
        // dims are [rows, hidden], which is the same N x K a projection declares.
        if (kind == Kind::kGatherBlockQuantized) {
            if (code->dims.size() != 2) {
                refuse(label, "the embedding table is " + std::to_string(code->dims.size()) + "-D; a block-quantised "
                              "gather is 2-D [rows, hidden]");
                return false;
            }
            w.N = code->dims[0];
            w.K = code->dims[1];
        }

        if (w.bits != 4 && w.bits != 8) {
            refuse(label, "the node declares bits " + std::to_string(w.bits) + "; MatMulNBits in this layout is 4 or 8");
            return false;
        }
        if (w.block != 16 && w.block != 32 && w.block != 64 && w.block != 128 && w.block != 256) {
            refuse(label, "the node declares block_size " + std::to_string(w.block) + ", which is not 16/32/64/128/256");
            return false;
        }
        if (code->dtype != kUint8) {
            refuse(label, "the codes are " + dtype_name(code->dtype) + ", and a block-quantised weight is stored UINT8");
            return false;
        }

        // Geometry, from the initializer's own dims and the node's N and K. For a projection the
        // codes are [N, K/block, block*bits/8]; the embedding table ships [V, K] with the same byte
        // count, so the check that holds for both is the byte count itself.
        const uint64_t blocks = w.K > 0 ? static_cast<uint64_t>(w.K) / static_cast<uint64_t>(w.block) : 0;
        if (w.N <= 0 || w.K <= 0 || w.block <= 0 || w.K % w.block != 0) {
            refuse(label, "the node's K " + std::to_string(w.K) + " is not a whole number of " +
                              std::to_string(w.block) + "-wide blocks at N " + std::to_string(w.N));
            return false;
        }
        const uint64_t need_code = static_cast<uint64_t>(w.N) * blocks * static_cast<uint64_t>(w.block) *
                                   static_cast<uint64_t>(w.bits) / 8;
        if (w.code_bytes != need_code || dims_product(code->dims) != need_code) {
            refuse(label, "the codes are " + std::to_string(w.code_bytes) + " bytes (" +
                              std::to_string(dims_product(code->dims)) + " from the dims) but N " +
                              std::to_string(w.N) + " x K " + std::to_string(w.K) + " at block " +
                              std::to_string(w.block) + " and " + std::to_string(w.bits) + " bits is " +
                              std::to_string(need_code));
            return false;
        }

        // The scales, one per (row, block), in f32 or f16 depending on the export.
        const auto sc = inits.find(scale_name);
        if (sc == inits.end()) {
            refuse(label, "the node's scales `" + scale_name + "` are not an initializer");
            return false;
        }
        w.scale_dtype = dtype_name(sc->second->dtype);
        w.scale_bytes = tensor_bytes(*sc->second);
        w.scales_at = Weight::Slab{sc->second->raw, sc->second->location, sc->second->offset};
        consumed.insert(scale_name);
        const uint64_t elt = element_size(sc->second->dtype);
        if (elt == 0) {
            refuse(label, "the scales are " + dtype_name(sc->second->dtype) + "; only FLOAT and FLOAT16 carry them");
            return false;
        }
        const uint64_t need_scale = static_cast<uint64_t>(w.N) * blocks * elt;
        if (w.scale_bytes != need_scale) {
            refuse(label, "the scales are " + std::to_string(w.scale_bytes) + " bytes but N " + std::to_string(w.N) +
                              " rows x " + std::to_string(blocks) + " blocks of " + dtype_name(sc->second->dtype) +
                              " is " + std::to_string(need_scale));
            return false;
        }

        // The zero points, when the export ships them. Absent means an implicit 2**(bits-1), which is
        // what MatMulNBits itself does (npu/pack_import.h's `implicit_zp_zero`).
        if (!zero_name.empty()) {
            const auto z = inits.find(zero_name);
            if (z == inits.end()) {
                refuse(label, "the node's qzeros `" + zero_name + "` are not an initializer");
                return false;
            }
            w.zero_dtype = dtype_name(z->second->dtype);
            w.zero_bytes = tensor_bytes(*z->second);
            w.zeros_at = Weight::Slab{z->second->raw, z->second->location, z->second->offset};
            consumed.insert(zero_name);
            const uint64_t need_zero = static_cast<uint64_t>(w.N) * ((blocks * static_cast<uint64_t>(w.bits) + 7) / 8);
            if (z->second->dtype != kUint8 || w.zero_bytes != need_zero) {
                refuse(label, "the qzeros are " + std::to_string(w.zero_bytes) + " bytes of " +
                                  dtype_name(z->second->dtype) + " but N " + std::to_string(w.N) + " x " +
                                  std::to_string(blocks) + " blocks at " + std::to_string(w.bits) + " bits is " +
                                  std::to_string(need_zero) + " UINT8");
                return false;
            }
        }

        // The GGUF tensor, and the type the repack plans for it. A 4-bit weight keeps its codes: Q4_1
        // is an int4 with one (d, m) per 32 values and the ONNX block is a multiple of 32, so the
        // decode is exact (engine#3858's rule, and #3859 asks for it). An 8-bit one is requantised to
        // Q8_0, which is a measurement the write reports rather than a bit copy.
        w.gguf = name_for(w.onnx, arch, nullptr);
        if (w.gguf.empty()) {
            std::string why;
            name_for(w.onnx, arch, &why);
            refuse(label, why);
            return false;
        }
        if (w.K % 32 != 0) {
            refuse(label, "K " + std::to_string(w.K) + " is not a whole number of 32-wide ggml blocks, so no ggml quant holds it");
            return false;
        }
        if (w.bits == 4 && w.block % 32 != 0) {
            refuse(label, "block_size " + std::to_string(w.block) +
                              " splits a 32-wide Q4_1 block across two ONNX blocks with different scales");
            return false;
        }
        // engine#4128 review: the same rule for an 8-bit weight, which the first cut only half-applied. A
        // `block_size` below 32 gives the writer 0 whole 32-wide blocks per ONNX block, so it reached the
        // writer and failed there on a byte count -- loud, but naming neither the block size nor the node.
        // No published package does this; the guard exists so that one would say so.
        if (w.bits == 8 && w.block % 32 != 0) {
            refuse(label, "block_size " + std::to_string(w.block) +
                              " does not divide a 32-wide Q8_0 block, which is the grid this repack writes");
            return false;
        }
        w.plan_dtype = w.bits == 4 ? "Q4_1" : "Q8_0";
        const uint64_t ggml_blocks = static_cast<uint64_t>(w.N) * (static_cast<uint64_t>(w.K) / 32);
        w.plan_bytes = ggml_blocks * (w.bits == 4 ? 20u : 34u);
        m.weights.push_back(w);
        return true;
    }

    // engine#3859: higher-precision ORT GenAI packages carry plain `MatMul` weights instead of
    // `MatMulNBits` nodes. These helpers recognise a plain MatMul weight, the tied logits/embedding
    // weight (used by Transpose->Gather and by a logits MatMul), and add the [K,N] -> [N,K]
    // transpose the ggml tensor expects, optionally sliced to one of the fused qkv_proj outputs.
    bool is_matmul_weight(const std::string& name) const {
        for (const auto& n : g->nodes)
            if (n.op == "MatMul" && std::find(n.ins.begin(), n.ins.end(), name) != n.ins.end()) return true;
        return false;
    }
    bool is_embedded_by_gather(const std::string& name) const {
        for (const auto& n : g->nodes) {
            if (n.op != "Transpose" || n.ins.empty() || n.ins[0] != name) continue;
            const std::string out = n.outs.empty() ? std::string() : n.outs[0];
            for (const auto& m2 : g->nodes)
                if (m2.op == "Gather" && !m2.ins.empty() && m2.ins[0] == out) return true;
        }
        return false;
    }
    bool add_transposed(const OnnxInit& t, const std::string& gguf, int64_t K, int64_t N, int64_t off,
                        int64_t rows) {
        const uint64_t elem = element_size(t.dtype);
        const uint64_t need = uint64_t(K) * uint64_t(N) * elem;
        if (K <= 0 || N <= 0 || rows <= 0 || off < 0 || off + rows > N) return false;
        if (tensor_bytes(t) != need) {
            m.refusals.push_back(t.name + ": a MatMul weight of [" + std::to_string(K) + ", " + std::to_string(N) +
                                 "] needs " + std::to_string(need) + " bytes, the initializer has " +
                                 std::to_string(tensor_bytes(t)));
            return false;
        }
        Passed p;
        p.onnx = t.name;
        p.gguf = gguf;
        p.dtype = dtype_name(t.dtype);
        p.dims = {K, rows};
        p.bytes = uint64_t(K) * uint64_t(rows) * elem;
        p.external = !t.location.empty();
        p.raw = Passed::Slab{t.raw, t.location, t.offset};
        p.transpose = true;
        p.K = K;
        p.N = N;
        p.row_offset = off;
        p.rows = rows;
        m.passed.push_back(p);
        return true;
    }

    // Everything the graph declares that no quantised weight owns. A weight is a tensor with a GGUF
    // name; anything else is named in `ignored` rather than silently dropped, because a constant that
    // mattered would otherwise look like a package that had no such tensor. Then the plan's totals.
    void finish() {
        for (const auto& t : g->init_tensors) {
            if (consumed.count(t.name) != 0) continue;
            if (t.name == m.tie_source) continue;
            std::string why;
            // A plain MatMul weight (Starling fp32 / xiaoyao fp16 exports): source is [K,N], ggml
            // stores N rows of K. Split fused qkv_proj into q/k/v; tie lm_head used by Gather.
            if (is_matmul_weight(t.name) && t.dims.size() == 2 && (t.dtype == kFloat || t.dtype == kFloat16)) {
                const int64_t K = t.dims[0], N = t.dims[1];
                const uint64_t need = uint64_t(K) * uint64_t(N) * element_size(t.dtype);
                if (K <= 0 || N <= 0 || tensor_bytes(t) != need) {
                    m.refusals.push_back(t.name + ": a MatMul weight of [" + std::to_string(K) + ", " +
                                         std::to_string(N) + "] needs " + std::to_string(need) + " bytes, the initializer has " +
                                         std::to_string(tensor_bytes(t)));
                    continue;
                }
                if (ends_with(t.name, ".attn.qkv_proj.MatMul.weight")) {
                    const std::string suffix = ".attn.qkv_proj.MatMul.weight";
                    const std::string prefix = t.name.substr(0, t.name.size() - suffix.size());
                    const int64_t qn = m.heads * m.head_dim, kvn = m.kv_heads * m.head_dim;
                    if (m.heads <= 0 || m.kv_heads <= 0 || m.head_dim <= 0 || qn + 2 * kvn != N) {
                        m.refusals.push_back(t.name + ": fused qkv_proj [" + std::to_string(K) + ", " + std::to_string(N) +
                                             "] does not match q " + std::to_string(qn) + " + k/v " +
                                             std::to_string(kvn) + " each from the package geometry");
                        continue;
                    }
                    const struct Part { const char* name; int64_t rows, off; } parts[] = {
                        {".self_attn.q_proj.weight", qn, 0},
                        {".self_attn.k_proj.weight", kvn, qn},
                        {".self_attn.v_proj.weight", kvn, qn + kvn},
                    };
                    std::vector<std::string> names;
                    bool ok = true;
                    for (const auto& part : parts) {
                        std::string gwhy;
                        const std::string g = name_for(prefix + part.name, m.arch, &gwhy);
                        if (g.empty()) {
                            m.refusals.push_back(t.name + ": " + gwhy);
                            ok = false;
                            break;
                        }
                        names.push_back(g);
                    }
                    if (!ok) continue;
                    for (size_t i = 0; i < 3; ++i) add_transposed(t, names[i], K, N, parts[i].off, parts[i].rows);
                    continue;
                }
                if (ends_with(t.name, "lm_head.MatMul.weight") && is_embedded_by_gather(t.name)) {
                    const std::string g = name_for(std::string("model.embed_tokens.weight"), m.arch, &why);
                    if (g.empty()) {
                        m.refusals.push_back(t.name + ": " + why);
                        continue;
                    }
                    m.tied_output = true;
                    m.tie_source = t.name;
                    add_transposed(t, g, K, N, 0, N);
                    m.ignored.push_back(t.name + ": tied to " + g + " (embedding Gather + logits MatMul)");
                    continue;
                }
                const std::string gguf = name_for(t.name, m.arch, &why);
                if (gguf.empty()) {
                    m.refusals.push_back(t.name + ": " + why);
                    continue;
                }
                add_transposed(t, gguf, K, N, 0, N);
                continue;
            }
            const std::string gguf = name_for(t.name, m.arch, &why);
            if (!gguf.empty()) {
                Passed p;
                p.onnx = t.name;
                p.gguf = gguf;
                p.dtype = dtype_name(t.dtype);
                p.dims = t.dims;
                p.bytes = tensor_bytes(t);
                p.external = !t.location.empty();
                p.raw = Passed::Slab{t.raw, t.location, t.offset};
                m.passed.push_back(p);
                continue;
            }
            // A weight-shaped tensor with no name is a refusal: the map knows the architecture, so the
            // missing spelling is the thing to fix, not something to copy under a guessed name.
            const bool weight_shaped = (t.dtype == kFloat || t.dtype == kFloat16 || t.dtype == kBfloat16) &&
                                       (ends_with(t.name, ".weight") || ends_with(t.name, ".bias"));
            if (weight_shaped) m.refusals.push_back(t.name + ": " + why);
            else m.ignored.push_back(t.name + " (" + dtype_name(t.dtype) + ", " +
                                     std::to_string(dims_product(t.dims)) + " values)");
        }
        for (const auto& w : m.weights) {
            m.plan_tensors += 1;
            m.plan_bytes += w.plan_bytes;
            m.quant_bytes += w.code_bytes + w.scale_bytes + w.zero_bytes;
        }
        for (const auto& p : m.passed) {
            m.plan_tensors += 1;
            m.plan_bytes += p.bytes;
        }
    }
};

}  // namespace

Model read(const std::string& dir) {
    const fs::path root(dir);
    std::error_code ec;
    if (!fs::is_directory(root, ec)) throw std::runtime_error(dir + " is not a directory");
    const fs::path genai = root / "genai_config.json";
    if (!fs::exists(genai, ec))
        throw std::runtime_error(dir + " has no genai_config.json: this is not an ORT GenAI package (a Ryzen AI "
                                       "pack is `1bit npu-pack`'s)");
    const json cfg = read_json(genai, true);
    const json model = cfg.value("model", json::object());

    // The decoder's graph, as genai_config.json names it. `model.onnx` is the default name.
    std::string graph_file = "model.onnx";
    json decoder = json::object();
    if (model.contains("decoder") && model["decoder"].is_object()) {
        decoder = model["decoder"];
        auto it = decoder.find("filename");
        if (it != decoder.end() && it->is_string() && !it->get<std::string>().empty())
            graph_file = it->get<std::string>();
    }
    if (decoder.empty() || decoder.find("filename") == decoder.end())
        throw std::runtime_error(dir + ": genai_config.json has no model.decoder.filename, so there is no graph to "
                                       "repack (a multi-component package is out of scope here)");
    const fs::path graph = root / graph_file;
    if (!fs::exists(graph, ec)) throw std::runtime_error(genai.string() + " names " + graph_file + ", which is missing");

    // The architecture: the checkpoint's own `architectures[0]`, mapped through the table this build
    // carries. `model.type` is the fallback (both are "qwen3" for the pinned package).
    const json pkg = read_json(root / "config.json", false);
    std::string hf_arch;
    if (pkg.contains("architectures") && pkg["architectures"].is_array() && !pkg["architectures"].empty()) {
        const auto& a0 = pkg["architectures"][0];
        if (a0.is_string()) hf_arch = a0.get<std::string>();
    }
    Model m;
    m.dir = dir;
    m.graph = graph.string();
    m.hf_arch = hf_arch;
    m.arch = onebit::hf2gguf::arch_for(hf_arch);
    m.model_type = model.value("type", std::string());
    if (m.arch.empty() && !m.model_type.empty()) m.arch = onebit::hf2gguf::arch_for(m.model_type);
    if (m.arch.empty()) m.arch = m.model_type;
    if (m.arch.empty() || onebit::hf2gguf::gguf_name_for(m.arch, "model.embed_tokens.weight").empty())
        throw std::runtime_error(dir + ": no tensor-name map for architecture \"" +
                                 (hf_arch.empty() ? m.model_type : hf_arch) +
                                 "\" in this build (convert-hf --help lists the ones it has)");

    // Shapes: the decoder block first, then the checkpoint's config.json.
    auto shape = [&](const char* key, int64_t fallback = 0) {
        const int64_t v = json_int(decoder, key, 0);
        return v != 0 ? v : json_int(pkg, key, fallback);
    };
    m.layers = shape("num_hidden_layers");
    m.hidden = shape("hidden_size");
    m.heads = shape("num_attention_heads");
    m.kv_heads = shape("num_key_value_heads", m.heads);
    m.head_dim = shape("head_size");
    m.vocab = json_int(model, "vocab_size", json_int(pkg, "vocab_size", 0));
    m.context = json_int(model, "context_length", json_int(pkg, "max_position_embeddings", 0));
    m.graph_bytes = static_cast<uint64_t>(fs::file_size(graph, ec));

    const OnnxGraphInfo g = onebit::npu::pack_import::parse_onnx_graph(graph.string());

    // Higher-precision exports have no config.json; the MLP width is read from the gate/up weight
    // shape ([K=hidden, N=intermediate]) for the metadata the GGUF writer emits.
    for (const auto& t : g.init_tensors) {
        if (t.dims.size() == 2 &&
            (ends_with(t.name, ".mlp.gate_proj.MatMul.weight") || ends_with(t.name, ".mlp.up_proj.MatMul.weight"))) {
            m.intermediate = t.dims[1];
            break;
        }
    }

    // engine#3859: which rotary base the graph was exported with. A GenAI export bakes the RoPE tables as
    // initializers, and they were built with the theta the model was TRAINED with, which the package's
    // config.json need not agree with: the pinned package declares 10000 and its own cos_cache fits 1e6.
    // Fitting the cache is the rule `1bit npu-pack` already applies to Ryzen AI packs (engine#2561); here it
    // decides a GGUF metadata key, and a wrong one makes attention wrong at every position.
    {
        const double declared = json_num(pkg, "rope_theta", 10000.0);
        m.rope_theta = declared;
        m.rope_theta_source = "config.json";
        for (const auto& t : g.init_tensors) {
            if (t.name != "cos_cache" || t.dims.size() != 2 || (t.dtype != kFloat && t.dtype != kFloat16)) continue;
            const int64_t rows = t.dims[0], half = t.dims[1];
            const uint64_t elem = element_size(t.dtype);
            const uint64_t need = uint64_t(rows) * uint64_t(half) * elem;
            if (rows <= 0 || half <= 0 || tensor_bytes(t) < need) break;
            std::vector<uint8_t> raw;
            if (!read_init_slice(root, t, need, raw)) break;
            std::vector<float> cache(static_cast<size_t>(rows * half));
            if (t.dtype == kFloat) {
                std::memcpy(cache.data(), raw.data(), static_cast<size_t>(need));
            } else {
                const auto* h = reinterpret_cast<const uint16_t*>(raw.data());
                for (size_t i = 0; i < cache.size(); ++i) cache[i] = f16_bits_to_f32(h[i]);
            }
            const std::vector<double> cands{declared, 1e4, 5e4, 1e5, 2.5e5, 5e5, 1e6, 5e6, 1e7};
            double best = 0.0;
            const double corr =
                onebit::npu::pack_import::rope_cache_best_theta(cache, rows, half, cands, &best);
            if (corr > 0.99 && best > 0.0) {
                m.rope_theta = best;
                m.rope_theta_source = "the graph's cos_cache";
            }
            break;
        }
    }

    Reader r;
    r.m = std::move(m);
    r.g = &g;
    r.layers = r.m.layers;
    r.m.initializers = static_cast<int64_t>(g.init_tensors.size());
    for (const auto& t : g.init_tensors) r.inits[t.name] = &t;
    for (const auto& n : g.nodes)
        for (const auto& out : n.outs) r.producer[out] = &n;

    for (const auto& n : g.nodes) {
        if (n.op == "MatMulNBits") r.weight_of(n, Kind::kMatMulNBits, r.m.arch);
        else if (n.op == "GatherBlockQuantized") r.weight_of(n, Kind::kGatherBlockQuantized, r.m.arch);
    }
    r.finish();

    return std::move(r.m);
}

// ------------------------------------------------------------------ `1bit onnx-info`
namespace {

std::string mb(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f MB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    return buf;
}

std::string join(const std::set<std::string>& s) {
    std::string out;
    for (const auto& v : s) out += (out.empty() ? "" : ", ") + v;
    return out.empty() ? "none" : out;
}

}  // namespace

int run(int argc, char** argv) {
    std::string dir;
    bool verbose = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            std::printf("usage: 1bit onnx-info <genai package dir> [--verbose]\n"
                        "\n"
                        "  Reads an ORT GenAI text-generation package (genai_config.json + the decoder's\n"
                        "  .onnx, `MatMulNBits` int4/int8 weights) and prints the repack plan: every\n"
                        "  quantised weight with the GGUF tensor it becomes, every tensor copied\n"
                        "  unchanged, and every weight the repack cannot express, refused by name.\n"
                        "  Nothing is written; no device is opened (engine#3859).\n");
            return 0;
        }
        if (a == "--verbose" || a == "-v") verbose = true;
        else if (!a.empty() && a[0] != '-') dir = a;
        else {
            std::fprintf(stderr, "1bit onnx-info: unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (dir.empty()) {
        std::fprintf(stderr, "usage: 1bit onnx-info <genai package dir> [--verbose]\n");
        return 2;
    }
    Model m;
    try {
        m = read(dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "1bit onnx-info: %s\n", e.what());
        return 1;
    }

    std::map<std::string, int> by_plan;      // "Q4_1"/"Q8_0"/"FLOAT" -> tensors
    std::map<std::string, uint64_t> bytes_by;  // ... -> bytes
    std::set<std::string> blocks;            // the (bits, block) pairs seen
    for (const auto& w : m.weights) {
        by_plan[w.plan_dtype] += 1;
        bytes_by[w.plan_dtype] += w.plan_bytes;
        blocks.insert(std::to_string(w.bits) + "-bit block " + std::to_string(w.block));
    }
    for (const auto& p : m.passed) {
        by_plan[p.dtype] += 1;
        bytes_by[p.dtype] += p.bytes;
    }

    std::printf("onebit onnx-info\n");
    std::printf("  dir      : %s\n", m.dir.c_str());
    if (m.hf_arch.empty()) std::printf("  arch     : %s\n", m.arch.c_str());
    else std::printf("  arch     : %s (%s)\n", m.arch.c_str(), m.hf_arch.c_str());
    std::printf("  graph    : %s (%s), %lld initializers, %zu quantised weights\n",
                std::filesystem::path(m.graph).filename().string().c_str(), mb(m.graph_bytes).c_str(),
                static_cast<long long>(m.initializers), m.weights.size());
    std::printf("  shape    : %lld layers, hidden %lld, %lld heads (%lld kv), head_dim %lld, vocab %lld\n",
                static_cast<long long>(m.layers), static_cast<long long>(m.hidden),
                static_cast<long long>(m.heads), static_cast<long long>(m.kv_heads),
                static_cast<long long>(m.head_dim), static_cast<long long>(m.vocab));
    std::printf("  rope     : theta %.6g from %s%s\n", m.rope_theta, m.rope_theta_source.c_str(),
                m.rope_theta_source == "config.json" ? "" : " (config.json disagrees: attention depends on this)");
    std::printf("  quant    : %s\n", join(blocks).c_str());
    std::string plans;
    for (const auto& [dtype, n] : by_plan) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "%s%s %d (%s)", plans.empty() ? "" : ", ", dtype.c_str(), n,
                      mb(bytes_by[dtype]).c_str());
        plans += buf;
    }
    std::printf("  plan     : %llu tensors, %s -> %s\n", static_cast<unsigned long long>(m.plan_tensors),
                plans.c_str(), mb(m.plan_bytes).c_str());
    std::printf("  on disk  : %s of quantised weights today\n", mb(m.quant_bytes).c_str());
    if (m.tied_output)
        std::printf("  tied     : output.weight <- %s (no second copy is written)\n", m.tie_source.c_str());
    std::printf("  ignored  : %zu initializers nothing needs%s\n", m.ignored.size(),
                m.ignored.empty() ? "" : " (--verbose lists them)");

    if (verbose) {
        std::printf("\nweights:\n");
        for (const auto& w : m.weights)
            std::printf("  %-44s %-28s %s %lldx%lld block %lld, %s scales -> %s\n", w.gguf.c_str(), w.node.c_str(),
                        (std::to_string(w.bits) + "-bit").c_str(), static_cast<long long>(w.N),
                        static_cast<long long>(w.K), static_cast<long long>(w.block), w.scale_dtype.c_str(),
                        w.plan_dtype.c_str());
        std::printf("\npassed unchanged (%zu):\n", m.passed.size());
        for (const auto& p : m.passed) std::printf("  %-44s %-40s %s\n", p.gguf.c_str(), p.onnx.c_str(), p.dtype.c_str());
        std::printf("\nignored (%zu):\n", m.ignored.size());
        for (const auto& i : m.ignored) std::printf("  %s\n", i.c_str());
    }

    if (m.refusals.empty()) {
        std::printf("  refusals : none\n");
        return 0;
    }
    std::printf("  refusals : %zu\n", m.refusals.size());
    for (const auto& r : m.refusals) std::printf("    %s\n", r.c_str());
    return 1;
}

}  // namespace onebit::onnx::genai