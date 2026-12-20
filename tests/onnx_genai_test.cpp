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
// onnx_genai_test.cpp -- engine#3859: an ORT GenAI package read into a repack plan.
//
// The fixture arm is a package the test writes itself (a genai_config.json, a config.json and a
// hand-built .onnx), so it runs on any runner, with no model and no device. It pins the four things
// the repack depends on and none of which the graph states explicitly:
//
//   * the export's spelling becomes the checkpoint's (`attn.q_proj.MatMulNBits.qweight` ->
//     `blk.<n>.attn_q.weight`), including the final norm the export numbers as another block;
//   * a 4-bit weight plans for Q4_1 and an 8-bit one for Q8_0, with the byte counts of those types;
//   * the tied head -- `lm_head` reading `Reshape(embed_tokens.qweight)` -- is reported and writes no
//     second copy, rather than being counted twice;
//   * a weight that is not a plain initializer, a bit width the layout has no width for, and a code
//     blob whose bytes disagree with N x K are REFUSALS BY NAME, and the listing still carries them
//     beside the tensors that did resolve.
//
// The real-package arm (ONEBIT_ONNX_GENAI, or the directory as argv[1]) reads a package off disk and
// prints what it plans; it asserts only that the read resolves and refuses nothing.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "genai.h"

namespace {

namespace fs = std::filesystem;
int g_failures = 0;

void check(bool cond, const std::string& what) {
    if (!cond) {
        std::printf("FAIL %s\n", what.c_str());
        ++g_failures;
    }
}

void check_near(double got, double want, double tol, const std::string& what) {
    if (!(std::fabs(got - want) <= tol)) {
        std::printf("FAIL %s: got %.9g, want %.9g (+-%.3g)\n", what.c_str(), got, want, tol);
        ++g_failures;
    }
}

void check_eq(const std::string& got, const std::string& want, const std::string& what) {
    if (got != want) {
        std::printf("FAIL %s: got \"%s\", want \"%s\"\n", what.c_str(), got.c_str(), want.c_str());
        ++g_failures;
    }
}

void check_eq(long long got, long long want, const std::string& what) {
    if (got != want) {
        std::printf("FAIL %s: got %lld, want %lld\n", what.c_str(), got, want);
        ++g_failures;
    }
}

// ---------------------------------------------------------------- a hand-built ONNX protobuf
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
void sub(std::string& o, int field, const std::string& v) { str(o, field, v); }

// TensorProto: dims (1, repeated), data_type (2), name (8), raw_data (9). The bytes are the initializer
// itself, which is the case the issue names "plain initializer" (external_data is the other, and the
// reader takes both).
// The same, with the initializer's bytes given: a precomputed rotary table is read, not just sized.
std::string tensor_raw(const std::string& name, const std::vector<int64_t>& dims, int dtype, const std::string& raw) {
    std::string t;
    for (auto d : dims) ints(t, 1, d);
    ints(t, 2, dtype);
    str(t, 8, name);
    str(t, 9, raw);
    return t;
}

std::string tensor(const std::string& name, const std::vector<int64_t>& dims, int dtype, uint64_t bytes) {
    return tensor_raw(name, dims, dtype, std::string(size_t(bytes), '\0'));
}

std::string value_info(const std::string& name) {
    std::string v;
    str(v, 1, name);
    return v;
}

// NodeProto: input (1, repeated), output (2, repeated), name (3), op_type (4), attribute (5).
std::string node(const std::string& op, const std::string& name, const std::vector<std::string>& ins,
                 const std::vector<std::string>& outs, const std::map<std::string, int64_t>& attrs = {}) {
    std::string n;
    for (const auto& i : ins) str(n, 1, i);
    for (const auto& o : outs) str(n, 2, o);
    str(n, 3, name);
    str(n, 4, op);
    for (const auto& [k, v] : attrs) {
        std::string a;
        str(a, 1, k);      // AttributeProto.name
        ints(a, 3, v);     // AttributeProto.i (INT)
        sub(n, 5, a);
    }
    return n;
}

std::string graph(const std::vector<std::string>& nodes, const std::vector<std::string>& inits,
                  const std::vector<std::string>& inputs, const std::vector<std::string>& outputs) {
    std::string g;
    for (const auto& n : nodes) sub(g, 1, n);
    str(g, 2, "fixture");
    for (const auto& t : inits) sub(g, 5, t);
    for (const auto& v : inputs) sub(g, 11, v);
    for (const auto& v : outputs) sub(g, 12, v);
    return g;
}

std::string model(const std::string& g) {
    std::string m;
    sub(m, 7, g);   // ModelProto.graph
    return m;
}

}  // namespace pb

void put_file(const fs::path& p, const std::string& bytes) {
    std::ofstream out(p, std::ios::binary);
    out.write(bytes.data(), std::streamsize(bytes.size()));
}

// The fixture: 2 layers, hidden 64, vocab 96, head_dim 16, block 32 for the projections.
constexpr int64_t kHidden = 64, kLayers = 2;

const onebit::onnx::genai::Weight* weight_named(const onebit::onnx::genai::Model& m, const std::string& gguf) {
    for (const auto& w : m.weights)
        if (w.gguf == gguf) return &w;
    return nullptr;
}

const onebit::onnx::genai::Passed* passed_named(const onebit::onnx::genai::Model& m, const std::string& gguf) {
    for (const auto& p : m.passed)
        if (p.gguf == gguf) return &p;
    return nullptr;
}

bool refusal_names(const onebit::onnx::genai::Model& m, const std::string& needle) {
    for (const auto& r : m.refusals)
        if (r.find(needle) != std::string::npos) return true;
    return false;
}

fs::path write_fixture() {
    const fs::path dir = fs::temp_directory_path() /
                        ("onnx_genai_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(dir);
    fs::create_directories(dir);

    // genai_config.json: the decoder block the reader takes the graph name and the geometry from.
    put_file(dir / "genai_config.json",
             std::string("{\"model\":{\"type\":\"qwen3\",\"vocab_size\":96,\"context_length\":128,"
                         "\"decoder\":{\"filename\":\"model.onnx\",\"hidden_size\":64,\"num_attention_heads\":4,"
                         "\"num_key_value_heads\":2,\"num_hidden_layers\":2,\"head_size\":16}}}"));
    put_file(dir / "config.json",
             std::string("{\"architectures\":[\"Qwen3ForCausalLM\"],\"vocab_size\":96,\"rope_theta\":1234.0}"));

    std::vector<std::string> inits, nodes;
    // The embedding table: int8, block 64, [V, H] with one byte per value.
    inits.push_back(pb::tensor("model.embed_tokens.qweight", {96, 64}, 2, 96 * 64));
    inits.push_back(pb::tensor("model.embed_tokens.scales", {96, 1}, 1, 96 * 4));
    inits.push_back(pb::tensor("model.embed_tokens.qzeros", {96, 1}, 2, 96));
    nodes.push_back(pb::node("GatherBlockQuantized", "/model/embed_tokens/GatherBlockQuantized",
                             {"model.embed_tokens.qweight", "input_ids", "model.embed_tokens.scales",
                              "model.embed_tokens.qzeros"},
                             {"/model/embed_tokens/output_0"}, {{"bits", 8}, {"block_size", 64}}));

    for (int64_t b = 0; b < kLayers; ++b) {
        const std::string at = "model.layers." + std::to_string(b);
        // The norms: f32, one vector each, copied unchanged.
        inits.push_back(pb::tensor(at + ".input_layernorm.weight", {64}, 1, 64 * 4));
        inits.push_back(pb::tensor(at + ".post_attention_layernorm.weight", {64}, 1, 64 * 4));
        inits.push_back(pb::tensor(at + ".attn.q_norm.layernorm.weight", {16}, 1, 16 * 4));
        // q_proj: 4-bit, block 32, N 128 x K 64.
        inits.push_back(pb::tensor(at + ".attn.q_proj.MatMulNBits.qweight", {128, 2, 16}, 2, 128 * 2 * 16));
        inits.push_back(pb::tensor(at + ".attn.q_proj.MatMulNBits.scales", {128, 2}, 1, 128 * 2 * 4));
        inits.push_back(pb::tensor(at + ".attn.q_proj.MatMulNBits.qzeros", {128, 1}, 2, 128));
        nodes.push_back(pb::node("MatMulNBits", "/model/layers." + std::to_string(b) + "/attn/q_proj/MatMulNBits",
                                 {at + ".input_layernorm/output_0", at + ".attn.q_proj.MatMulNBits.qweight",
                                  at + ".attn.q_proj.MatMulNBits.scales", at + ".attn.q_proj.MatMulNBits.qzeros"},
                                 {at + ".attn.q_proj.output_0"},
                                 {{"K", 64}, {"N", 128}, {"bits", 4}, {"block_size", 32}}));
    }
    // The final norm, numbered as one more block -- the export's spelling for `output_norm`.
    inits.push_back(pb::tensor("model.layers.2.final_norm_layernorm.weight", {64}, 1, 64 * 4));
    // The rotary table the export bakes in: built with theta 10000, while config.json below declares 1234.
    // The cache is the authority (engine#3859 -- the pinned package declares 10000 and its cache fits 1e6).
    {
        std::string cache;
        const int64_t rows = 64, half = 4;
        for (int64_t p = 0; p < rows; ++p)
            for (int64_t i = 0; i < half; ++i) {
                const float v = float(std::cos(double(p) * std::pow(10000.0, -2.0 * double(i) / double(2 * half))));
                cache.append(reinterpret_cast<const char*>(&v), 4);
            }
        inits.push_back(pb::tensor_raw("cos_cache", {rows, half}, 1, cache));
    }
    // The tied head: `Reshape(embed_tokens.qweight)` feeding an lm_head MatMulNBits.
    nodes.push_back(pb::node("Reshape", "/lm_head/Reshape_tied",
                             {"model.embed_tokens.qweight", "/lm_head/Reshape_tied_shape"},
                             {"/lm_head/Reshape_tied_output"}));
    inits.push_back(pb::tensor("/lm_head/Reshape_tied_shape", {2}, 7, 16));
    nodes.push_back(pb::node("MatMulNBits", "/lm_head/MatMulNBits",
                             {"/model/embed_tokens/output_0", "/lm_head/Reshape_tied_output",
                              "/lm_head/MatMulNBits.scales", "/lm_head/MatMulNBits.qzeros"},
                             {"/lm_head/output_0"}, {{"K", 64}, {"N", 96}, {"bits", 8}, {"block_size", 64}}));
    inits.push_back(pb::tensor("/lm_head/MatMulNBits.scales", {96, 1}, 1, 96 * 4));
    inits.push_back(pb::tensor("/lm_head/MatMulNBits.qzeros", {96, 1}, 2, 96));

    // Refusal 1: a weight the graph computes (`Mul`) instead of carrying.
    inits.push_back(pb::tensor("model.layers.0.mlp.down_proj.scaled", {64, 64}, 1, 64 * 64 * 4));
    nodes.push_back(pb::node("Mul", "/model/layers.0/mlp/down_proj/Mul",
                             {"model.layers.0.mlp.down_proj.scaled", "1.0"}, {"model.layers.0.mlp.down_proj.computed"}));
    inits.push_back(pb::tensor("model.layers.0.mlp.down_proj.MatMulNBits.qweight", {64, 2, 16}, 2, 64 * 2 * 16));
    inits.push_back(pb::tensor("model.layers.0.mlp.down_proj.MatMulNBits.scales", {64, 2}, 1, 64 * 2 * 4));
    // The node reads the computed tensor, so its qweight initializer above is never the one it uses.
    nodes.push_back(pb::node("MatMulNBits", "/model/layers.0/mlp/down_proj/MatMulNBits",
                             {"model.layers.0.post_attention_layernorm/output_0", "model.layers.0.mlp.down_proj.computed",
                              "model.layers.0.mlp.down_proj.MatMulNBits.scales"},
                             {"/model/layers.0/mlp/down_proj/output_0"},
                             {{"K", 64}, {"N", 64}, {"bits", 4}, {"block_size", 32}}));

    // Refusal 2: a bit width the layout has no block for.
    inits.push_back(pb::tensor("model.layers.1.mlp.gate_proj.MatMulNBits.qweight", {64, 2, 8}, 2, 64 * 2 * 8));
    inits.push_back(pb::tensor("model.layers.1.mlp.gate_proj.MatMulNBits.scales", {64, 2}, 1, 64 * 2 * 4));
    nodes.push_back(pb::node("MatMulNBits", "/model/layers.1/mlp/gate_proj/MatMulNBits",
                             {"model.layers.1.post_attention_layernorm/output_0",
                              "model.layers.1.mlp.gate_proj.MatMulNBits.qweight",
                              "model.layers.1.mlp.gate_proj.MatMulNBits.scales"},
                             {"/model/layers.1/mlp/gate_proj/output_0"},
                             {{"K", 64}, {"N", 64}, {"bits", 3}, {"block_size", 32}}));

    // Refusal 3: codes whose bytes disagree with N x K. 64 x 64 at 4 bits is 2,048 bytes; this says 1,024.
    inits.push_back(pb::tensor("model.layers.1.mlp.up_proj.MatMulNBits.qweight", {64, 1, 16}, 2, 64 * 16));
    inits.push_back(pb::tensor("model.layers.1.mlp.up_proj.MatMulNBits.scales", {64, 2}, 1, 64 * 2 * 4));
    nodes.push_back(pb::node("MatMulNBits", "/model/layers.1/mlp/up_proj/MatMulNBits",
                             {"model.layers.1.post_attention_layernorm/output_0",
                              "model.layers.1.mlp.up_proj.MatMulNBits.qweight",
                              "model.layers.1.mlp.up_proj.MatMulNBits.scales"},
                             {"/model/layers.1/mlp/up_proj/output_0"},
                             {{"K", 64}, {"N", 64}, {"bits", 4}, {"block_size", 32}}));

    // Refusal 4 (engine#4128 review): bits 8 at block_size 16. The read half used to accept it and let the
    // writer fail on a byte count, naming neither the block size nor the node.
    inits.push_back(pb::tensor("model.layers.1.mlp.down_proj.MatMulNBits.qweight", {64, 64}, 2, 64 * 64));
    inits.push_back(pb::tensor("model.layers.1.mlp.down_proj.MatMulNBits.scales", {64, 4}, 1, 64 * 4 * 4));
    nodes.push_back(pb::node("MatMulNBits", "/model/layers.1/mlp/down_proj/MatMulNBits",
                             {"model.layers.1.post_attention_layernorm/output_0",
                              "model.layers.1.mlp.down_proj.MatMulNBits.qweight",
                              "model.layers.1.mlp.down_proj.MatMulNBits.scales"},
                             {"/model/layers.1/mlp/down_proj/output_0"},
                             {{"K", 64}, {"N", 64}, {"bits", 8}, {"block_size", 16}}));

    const std::string g = pb::graph(nodes, inits, {pb::value_info("input_ids")}, {pb::value_info("/lm_head/output_0")});
    put_file(dir / "model.onnx", pb::model(g));
    return dir;
}

void test_fixture(const fs::path& dir) {
    onebit::onnx::genai::Model m;
    try {
        m = onebit::onnx::genai::read(dir.string());
    } catch (const std::exception& e) {
        check(false, std::string("the fixture package reads: ") + e.what());
        return;
    }
    check_eq(m.arch, "qwen3", "arch comes from config.json's architectures[0]");
    check_eq(m.layers, 2, "the decoder block states the layer count");
    check_near(m.rope_theta, 10000.0, 1.0, "the rotary base comes from the graph's own cos_cache, not config.json");
    check(m.rope_theta_source.find("cos_cache") != std::string::npos, "and the listing says where it came from");
    check_eq(m.vocab, 96, "vocab_size comes from genai_config.json");

    // Q4_1 for the 4-bit projection, with Q4_1's 20 bytes per 32 values.
    const auto* q = weight_named(m, "blk.0.attn_q.weight");
    check(q != nullptr, "the 4-bit q_proj maps to blk.0.attn_q.weight");
    if (q != nullptr) {
        check_eq(q->plan_dtype, "Q4_1", "a 4-bit weight plans for Q4_1");
        check_eq(static_cast<long long>(q->plan_bytes), 128 * 2 * 20, "Q4_1 bytes: 128 x 64 at 32-wide blocks");
        check_eq(static_cast<long long>(q->K), 64, "K is the node's");
        check_eq(static_cast<long long>(q->block), 32, "block_size is the node's");
        check_eq(q->onnx, "model.layers.0.attn.q_proj.MatMulNBits.qweight", "the weight names its initializer");
        check_eq(q->scale_dtype, "FLOAT", "the scales are f32 in this export");
    }
    // The embedding table: no K/N on the node, its own dims are [rows, hidden].
    const auto* e = weight_named(m, "token_embd.weight");
    check(e != nullptr, "the embedding table maps to token_embd.weight");
    if (e != nullptr) {
        check_eq(e->plan_dtype, "Q8_0", "an 8-bit weight plans for Q8_0");
        check_eq(static_cast<long long>(e->N), 96, "the table's rows are its N");
        check_eq(static_cast<long long>(e->K), 64, "the table's width is its K");
        check_eq(static_cast<long long>(e->plan_bytes), 96 * 2 * 34, "Q8_0 bytes: 96 x 64 at 32-wide blocks");
    }

    check(passed_named(m, "blk.0.attn_norm.weight") != nullptr, "input_layernorm -> blk.0.attn_norm.weight");
    check(passed_named(m, "blk.0.ffn_norm.weight") != nullptr, "post_attention_layernorm -> blk.0.ffn_norm.weight");
    check(passed_named(m, "blk.0.attn_q_norm.weight") != nullptr,
          "attn.q_norm.layernorm.weight -> blk.0.attn_q_norm.weight");
    check(passed_named(m, "output_norm.weight") != nullptr,
          "the final norm is numbered as one more block, and still lands on output_norm.weight");

    // The tied head: reported, and no second copy planned.
    check(m.tied_output, "the graph's lm_head is reported as tied");
    check_eq(m.tie_source, "model.embed_tokens.qweight", "the tied head names the embedding it reads");
    check(weight_named(m, "output.weight") == nullptr, "a tied head writes no output.weight of its own");

    // The three refusals, each by name, and everything else still listed.
    check_eq(static_cast<long long>(m.refusals.size()), 4, "exactly the four unresolvable weights are refused");
    check(refusal_names(m, "/model/layers.0/mlp/down_proj/MatMulNBits"),
          "a weight the graph computes is refused by the node's name");
    check(refusal_names(m, "/model/layers.1/mlp/gate_proj/MatMulNBits"), "bits 3 is refused");
    check(refusal_names(m, "/model/layers.1/mlp/up_proj/MatMulNBits"), "a code blob of the wrong size is refused");
    check(refusal_names(m, "/model/layers.1/mlp/down_proj/MatMulNBits"),
          "8-bit at block_size 16 is refused, by node");
    check(refusal_names(m, "block_size 16"), "and the refusal names the block size");
    for (const auto& r : m.refusals) std::printf("  refused: %s\n", r.c_str());
    check_eq(static_cast<long long>(m.weights.size()), 3, "two projections and the table resolved");
    check(!m.passed.empty(), "the norms resolved too");

    // The constant is named, not silently dropped, and not called a weight.
    bool constant_listed = false;
    for (const auto& i : m.ignored)
        if (i.find("cos_cache") != std::string::npos) constant_listed = true;
    check(constant_listed, "cos_cache is listed as ignored rather than refused");

    // The plan adds up: the tensors it would write, and their bytes.
    uint64_t want_bytes = 0;
    for (const auto& w : m.weights) want_bytes += w.plan_bytes;
    for (const auto& p : m.passed) want_bytes += p.bytes;
    check_eq(static_cast<long long>(m.plan_bytes), static_cast<long long>(want_bytes), "plan_bytes is the sum of the parts");
    check_eq(static_cast<long long>(m.plan_tensors),
             static_cast<long long>(m.weights.size() + m.passed.size()), "plan_tensors counts every planned tensor");
}

void test_rejections(const fs::path& dir) {
    // Not a package at all.
    const fs::path bare = dir / "not_a_package";
    fs::create_directories(bare);
    bool threw = false;
    try {
        onebit::onnx::genai::read(bare.string());
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("genai_config.json") != std::string::npos;
    }
    check(threw, "a directory with no genai_config.json is refused, and says which file it wanted");

    // A genai_config.json that names no decoder: a multi-component package, out of scope here.
    const fs::path nocfg = dir / "no_decoder";
    fs::create_directories(nocfg);
    put_file(nocfg / "genai_config.json", std::string("{\"model\":{\"type\":\"qwen3\"}}"));
    threw = false;
    try {
        onebit::onnx::genai::read(nocfg.string());
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("decoder") != std::string::npos;
    }
    check(threw, "a package with no decoder filename is refused by that name");

    // An architecture this build has no map for.
    const fs::path unknown = dir / "unknown_arch";
    fs::create_directories(unknown);
    put_file(unknown / "genai_config.json",
             std::string("{\"model\":{\"type\":\"notanarch\",\"decoder\":{\"filename\":\"model.onnx\"}}}"));
    put_file(unknown / "config.json", std::string("{\"architectures\":[\"NotAnArchForCausalLM\"]}"));
    put_file(unknown / "model.onnx", pb::model(pb::graph({}, {}, {}, {})));
    threw = false;
    try {
        onebit::onnx::genai::read(unknown.string());
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("no tensor-name map") != std::string::npos;
    }
    check(threw, "an architecture with no tensor-name map is refused, and says why");
}

void test_real_package(const std::string& dir) {
    onebit::onnx::genai::Model m;
    try {
        m = onebit::onnx::genai::read(dir);
    } catch (const std::exception& e) {
        check(false, std::string("the real package reads: ") + e.what());
        return;
    }
    std::printf("real package: %s, arch %s, %lld layers, %zu quantised weights, %zu passed, plan %llu tensors / %.1f MB\n",
                dir.c_str(), m.arch.c_str(), static_cast<long long>(m.layers), m.weights.size(), m.passed.size(),
                static_cast<unsigned long long>(m.plan_tensors),
                static_cast<double>(m.plan_bytes) / (1024.0 * 1024.0));
    check(!m.weights.empty(), "a real package resolves its quantised weights");
    check(!m.passed.empty(), "a real package resolves its norms");
    // The reader's whole claim for the pinned package: every weight resolves.
    check(m.refusals.empty(), "the pinned package refuses nothing");
    for (const auto& r : m.refusals) std::printf("  refused: %s\n", r.c_str());
}

fs::path write_higher_precision_fixture() {
    // engine#3859: a higher-precision GenAI package (plain MatMul F32 weights, fused qkv_proj,
    // tied lm_head used by Transpose->Gather, no config.json). 1 layer, hidden 64, heads 4,
    // kv-heads 2, head_dim 16, intermediate 128, vocab 96.
    const fs::path dir = fs::temp_directory_path() /
                        ("onnx_genai_hp_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    put_file(dir / "genai_config.json",
             std::string("{\"model\":{\"type\":\"qwen3\",\"vocab_size\":96,\"context_length\":128,"
                         "\"decoder\":{\"filename\":\"model.onnx\",\"hidden_size\":64,\"num_attention_heads\":4,"
                         "\"num_key_value_heads\":2,\"num_hidden_layers\":1,\"head_size\":16}}}"));
    std::vector<std::string> inits, nodes;
    const int F32 = 1;
    auto w = [&](const std::string& n, const std::vector<int64_t>& d) {
        uint64_t elems = 1; for (auto v : d) elems *= uint64_t(v);
        inits.push_back(pb::tensor(n, d, F32, elems * 4));
    };
    w("model.layers.0.attn.qkv_proj.MatMul.weight", {64, 128});   // q 64 + k 32 + v 32
    w("model.layers.0.attn.o_proj.MatMul.weight", {64, 64});
    w("model.layers.0.mlp.gate_proj.MatMul.weight", {64, 128});
    w("model.layers.0.mlp.up_proj.MatMul.weight", {64, 128});
    w("model.layers.0.mlp.down_proj.MatMul.weight", {128, 64});
    w("lm_head.MatMul.weight", {64, 96});
    w("model.layers.0.input_layernorm.weight", {64});
    w("model.layers.0.attn.q_norm.layernorm.weight", {16});
    w("model.layers.0.attn.k_norm.layernorm.weight", {16});
    w("model.layers.0.post_attention_layernorm.weight", {64});
    w("model.layers.1.final_norm_layernorm.weight", {64});
    nodes.push_back(pb::node("MatMul", "/model/layers.0/attn/qkv_proj/MatMul",
                             {"/x", "model.layers.0.attn.qkv_proj.MatMul.weight"}, {"/qkv"}));
    nodes.push_back(pb::node("MatMul", "/model/layers.0/attn/o_proj/MatMul",
                             {"/o_in", "model.layers.0.attn.o_proj.MatMul.weight"}, {"/o"}));
    nodes.push_back(pb::node("MatMul", "/model/layers.0/mlp/gate_proj/MatMul",
                             {"/x", "model.layers.0.mlp.gate_proj.MatMul.weight"}, {"/gate"}));
    nodes.push_back(pb::node("MatMul", "/model/layers.0/mlp/up_proj/MatMul",
                             {"/x", "model.layers.0.mlp.up_proj.MatMul.weight"}, {"/up"}));
    nodes.push_back(pb::node("MatMul", "/model/layers.0/mlp/down_proj/MatMul",
                             {"/up", "model.layers.0.mlp.down_proj.MatMul.weight"}, {"/down"}));
    nodes.push_back(pb::node("Transpose", "/model/embed_tokens/Transpose", {"lm_head.MatMul.weight"}, {"/embT"}));
    nodes.push_back(pb::node("Gather", "/model/embed_tokens/Gather", {"/embT", "input_ids"}, {"/emb"}));
    nodes.push_back(pb::node("MatMul", "/lm_head/MatMul", {"/norm", "lm_head.MatMul.weight"}, {"logits"}));
    put_file(dir / "model.onnx", pb::model(pb::graph(nodes, inits, {pb::value_info("input_ids")}, {pb::value_info("logits")})));
    return dir;
}

void test_higher_precision_fixture(const fs::path& dir) {
    onebit::onnx::genai::Model m;
    try {
        m = onebit::onnx::genai::read(dir.string());
    } catch (const std::exception& e) {
        check(false, std::string("higher-precision fixture reads: ") + e.what());
        return;
    }
    check(m.refusals.empty(), "higher-precision MatMul package refuses nothing");
    check(m.weights.empty(), "plain MatMul weights are not quantised weights");
    check(m.tied_output, "lm_head.MatMul.weight is detected as the tied embedding/output weight");
    check_eq(m.intermediate, 128, "intermediate size comes from the gate/up MatMul shape");
    const auto* q = passed_named(m, "blk.0.attn_q.weight");
    const auto* k = passed_named(m, "blk.0.attn_k.weight");
    const auto* v = passed_named(m, "blk.0.attn_v.weight");
    check(q && q->transpose && q->K == 64 && q->N == 128 && q->rows == 64 && q->row_offset == 0,
          "qkv_proj is split: q is rows 0..63 of the transposed [64,128] weight");
    check(k && k->transpose && k->rows == 32 && k->row_offset == 64, "qkv_proj split: k is rows 64..95");
    check(v && v->transpose && v->rows == 32 && v->row_offset == 96, "qkv_proj split: v is rows 96..127");
    const auto* o = passed_named(m, "blk.0.attn_output.weight");
    check(o && o->transpose && o->K == 64 && o->N == 64 && o->rows == 64, "o_proj MatMul weight is transposed");
    const auto* gate = passed_named(m, "blk.0.ffn_gate.weight");
    check(gate && gate->transpose && gate->K == 64 && gate->N == 128, "gate_proj MatMul weight is transposed");
    const auto* emb = passed_named(m, "token_embd.weight");
    check(emb && emb->transpose && emb->K == 64 && emb->N == 96 && emb->rows == 96,
          "tied lm_head is written once as token_embd.weight [64,96]");
    check(passed_named(m, "output.weight") == nullptr, "no second copy of the tied output weight");
    const auto* norm = passed_named(m, "blk.0.attn_norm.weight");
    check(norm && !norm->transpose && norm->bytes == 64 * 4, "norms keep the byte-for-byte copy path");
    check(m.plan_tensors == 13, "plan: 13 GGUF tensors (7 projections from 5 MatMul weights + tied embed + 5 norms)");
}

}  // namespace

int main(int argc, char** argv) {
    const fs::path dir = write_fixture();
    test_fixture(dir);
    test_rejections(dir);
    const fs::path hp = write_higher_precision_fixture();
    test_higher_precision_fixture(hp);
    fs::remove_all(hp);

    const char* real = argc > 1 ? argv[1] : std::getenv("ONEBIT_ONNX_GENAI");
    if (real != nullptr && *real != '\0') test_real_package(real);
    else std::printf("note: set ONEBIT_ONNX_GENAI (or pass a package directory) to read a real package too\n");

    fs::remove_all(dir);
    if (g_failures != 0) {
        std::printf("FAILED: %d\n", g_failures);
        return 1;
    }
    std::printf("onnx_genai: ok\n");
    return 0;
}