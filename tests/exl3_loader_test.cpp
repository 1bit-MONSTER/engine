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
// EXL3 S4 loader tests (CPU only): synthetic EXL3 checkpoints built as real safetensors headers and payloads,
// covering config/index parsing, tensor mapping, inventory validation/refusals, and the --inspect JSON mode that
// tests/exl3_loader_oracle_test.py checks against tools/exl3_oracle.py on a real checkpoint.

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <chrono>
#include <string>
#include <vector>

#include "exl3_loader.h"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {
int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

void write_text(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);  // file-create-ok: the test's own synthetic fixture in its temp dir
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

std::string u64le(uint64_t v) {
    std::string s(8, '\0');
    for (int i = 0; i < 8; ++i) s[i] = static_cast<char>((v >> (8 * i)) & 0xff);
    return s;
}

struct SynthTensor {
    std::string name, dtype;
    std::vector<uint64_t> shape;
    std::vector<char> bytes;
};

uint64_t shape_n(const std::vector<uint64_t>& shape) {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    return n;
}

void write_safetensors(const fs::path& path, const std::vector<SynthTensor>& ts) {
    json header = json::object();
    uint64_t at = 0;
    for (const auto& t : ts) {
        header[t.name] = {{"dtype", t.dtype}, {"shape", t.shape}, {"data_offsets", {at, at + t.bytes.size()}}};
        at += t.bytes.size();
    }
    const std::string h = header.dump();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);  // file-create-ok: the test's own synthetic safetensors fixture in its temp dir
    const std::string len = u64le(h.size());
    f.write(len.data(), 8);
    f.write(h.data(), static_cast<std::streamsize>(h.size()));
    for (const auto& t : ts) f.write(t.bytes.data(), static_cast<std::streamsize>(t.bytes.size()));
}

std::vector<char> zeros(uint64_t n) { return std::vector<char>(static_cast<size_t>(n), '\0'); }

void resize_bytes(SynthTensor& t) {
    uint64_t width = 1;
    if (t.dtype == "F32" || t.dtype == "I32" || t.dtype == "U32") width = 4;
    else if (t.dtype == "F16" || t.dtype == "BF16" || t.dtype == "I16" || t.dtype == "U16") width = 2;
    else if (t.dtype == "I64" || t.dtype == "U64" || t.dtype == "F64") width = 8;
    t.bytes.assign(static_cast<size_t>(shape_n(t.shape) * width), '\0');
}

SynthTensor tensor(const std::string& name, const std::string& dtype, std::vector<uint64_t> shape) {
    uint64_t width = 1;
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") width = 4;
    else if (dtype == "F16" || dtype == "BF16" || dtype == "I16" || dtype == "U16") width = 2;
    else if (dtype == "I64" || dtype == "U64" || dtype == "F64") width = 8;
    const uint64_t n = shape_n(shape) * width;
    return SynthTensor{name, dtype, std::move(shape), zeros(n)};
}

void add_linear(std::vector<SynthTensor>& ts, const std::string& key, uint64_t in, uint64_t out, uint64_t K,
                const std::string& marker = "mul1", bool bias = false, bool legacy = false) {
    ts.push_back(tensor(key + ".trellis", "I16", {in / 16, out / 16, 16 * K}));
    if (legacy) {
        ts.push_back(tensor(key + ".su", "I16", {in / 16}));
        ts.push_back(tensor(key + ".sv", "I16", {out / 16}));
    } else {
        ts.push_back(tensor(key + ".suh", "F16", {in}));
        ts.push_back(tensor(key + ".svh", "F16", {out}));
    }
    if (!marker.empty()) ts.push_back(tensor(key + "." + marker, "I32", {}));
    if (bias) ts.push_back(tensor(key + ".bias", "F16", {out}));
}

void write_common_files(const fs::path& dir) {
    write_text(dir / "tokenizer.json", "{\"version\":\"1\"}\n");
    write_text(dir / "tokenizer_config.json", "{}\n");
}

json qwen2_config(uint64_t layers = 2) {
    return json{{"architectures", {"Qwen2ForCausalLM"}},
                {"model_type", "qwen2"},
                {"hidden_size", 128},
                {"intermediate_size", 256},
                {"num_hidden_layers", layers},
                {"num_attention_heads", 2},
                {"num_key_value_heads", 1},
                {"vocab_size", 128},
                {"max_position_embeddings", 128},
                {"rms_norm_eps", 1e-6},
                {"bos_token_id", 1},
                {"eos_token_id", 2},
                {"tie_word_embeddings", false},
                {"quantization_config", {{"quant_method", "exl3"}, {"bits", 4.0}, {"head_bits", 6}, {"codebook", "mul1"}}}};
}

std::vector<SynthTensor> qwen2_tensors(uint64_t layers = 2) {
    std::vector<SynthTensor> ts;
    ts.push_back(tensor("model.embed_tokens.weight", "F16", {16, 128}));
    ts.push_back(tensor("model.norm.weight", "F16", {128}));
    add_linear(ts, "lm_head", 128, 128, 4);
    for (uint64_t i = 0; i < layers; ++i) {
        const std::string b = "model.layers." + std::to_string(i) + ".";
        ts.push_back(tensor(b + "input_layernorm.weight", "F16", {128}));
        ts.push_back(tensor(b + "post_attention_layernorm.weight", "F16", {128}));
        add_linear(ts, b + "self_attn.q_proj", 128, 128, 4, "mul1", i == 0);
        add_linear(ts, b + "self_attn.k_proj", 128, 128, 4);
        add_linear(ts, b + "self_attn.v_proj", 128, 128, 4);
        add_linear(ts, b + "self_attn.o_proj", 128, 128, 4);
        add_linear(ts, b + "mlp.gate_proj", 128, 128, 4);
        add_linear(ts, b + "mlp.up_proj", 128, 128, 4);
        add_linear(ts, b + "mlp.down_proj", 128, 128, 4);
    }
    return ts;
}

json qwen35_config() {
    json tc{{"hidden_size", 128},       {"intermediate_size", 256}, {"num_hidden_layers", 1},
            {"num_attention_heads", 2}, {"num_key_value_heads", 1},  {"vocab_size", 128},
            {"max_position_embeddings", 128}, {"rms_norm_eps", 1e-6}, {"bos_token_id", 1},
            {"eos_token_id", 2},        {"tie_word_embeddings", false}, {"head_dim", 64}};
    return json{{"architectures", {"Qwen3_5ForConditionalGeneration"}},
                {"model_type", "qwen3_5"},
                {"text_config", tc},
                {"vision_config", {{"hidden_size", 64}}},
                {"quantization_config", {{"quant_method", "exl3"}, {"bits", 4.0}, {"head_bits", 6}, {"codebook", "mul1"}}}};
}

std::vector<SynthTensor> qwen35_tensors() {
    std::vector<SynthTensor> ts;
    ts.push_back(tensor("model.language_model.embed_tokens.weight", "F16", {16, 128}));
    ts.push_back(tensor("model.language_model.norm.weight", "F16", {128}));
    add_linear(ts, "lm_head", 128, 128, 4);
    const std::string b = "model.language_model.layers.0.";
    ts.push_back(tensor(b + "input_layernorm.weight", "F16", {128}));
    ts.push_back(tensor(b + "post_attention_layernorm.weight", "F16", {128}));
    ts.push_back(tensor(b + "linear_attn.norm.weight", "F16", {128}));
    ts.push_back(tensor(b + "linear_attn.A_log", "F32", {4}));
    ts.push_back(tensor(b + "linear_attn.conv1d.weight", "F16", {4, 128}));
    ts.push_back(tensor(b + "linear_attn.dt_bias", "F32", {4}));
    ts.push_back(tensor(b + "linear_attn.in_proj_a.weight", "F16", {4, 128}));
    ts.push_back(tensor(b + "linear_attn.in_proj_b.weight", "F16", {4, 128}));
    add_linear(ts, b + "linear_attn.in_proj_qkv", 128, 128, 4);
    add_linear(ts, b + "linear_attn.in_proj_z", 128, 128, 4);
    add_linear(ts, b + "linear_attn.out_proj", 128, 128, 4);
    ts.push_back(tensor(b + "self_attn.q_norm.weight", "F16", {64}));
    ts.push_back(tensor(b + "self_attn.k_norm.weight", "F16", {64}));
    add_linear(ts, b + "self_attn.q_proj", 128, 128, 4);
    add_linear(ts, b + "self_attn.k_proj", 128, 128, 4);
    add_linear(ts, b + "self_attn.v_proj", 128, 128, 4);
    add_linear(ts, b + "self_attn.o_proj", 128, 128, 4);
    add_linear(ts, b + "mlp.gate_proj", 128, 128, 4);
    add_linear(ts, b + "mlp.up_proj", 128, 128, 4);
    add_linear(ts, b + "mlp.down_proj", 128, 128, 4);
    add_linear(ts, "mtp.fc", 128, 128, 4);
    ts.push_back(tensor("model.visual.blocks.0.norm1.weight", "F16", {64}));
    return ts;
}

bool throws_naming(const std::string& dir, const std::string& needle, const std::string& what) {
    try {
        (void)onebit::exl3::prepare(dir);
        check(false, what + " (no throw)");
        return false;
    } catch (const std::exception& e) {
        const std::string msg = e.what();
        const bool ok = msg.find("EXL3:") != std::string::npos && msg.find(needle) != std::string::npos;
        check(ok, what + (ok ? "" : " got: " + msg));
        return ok;
    }
}

int inspect_main(const std::string& dir, bool as_json) {
    try {
        const auto plan = onebit::exl3::prepare(dir);
        std::cout << (as_json ? onebit::exl3::plan_json(plan) : onebit::exl3::summary(plan)) << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--write-fixture") {
        if (argc < 3) {
            std::cerr << "usage: exl3_loader_test --write-fixture DIR\n";
            return 2;
        }
        const fs::path dir = argv[2];
        fs::create_directories(dir);
        write_common_files(dir);
        write_text(dir / "config.json", qwen2_config(2).dump(1));
        write_safetensors(dir / "model.safetensors", qwen2_tensors(2));
        std::cout << dir.string() << "\n";
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "--inspect") {
        if (argc < 3) {
            std::cerr << "usage: exl3_loader_test --inspect DIR [--json]\n";
            return 2;
        }
        return inspect_main(argv[2], argc >= 4 && std::string(argv[3]) == "--json");
    }

    const fs::path root = fs::temp_directory_path() /
        ("exl3-loader-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(root);

    // 1. detection + default-off gate
    {
        const fs::path empty = root / "empty";
        fs::create_directories(empty);
        check(!onebit::exl3::is_exl3_dir(empty.string()), "an empty directory is not an EXL3 directory");
        const fs::path hf = root / "hf";
        write_text(hf / "config.json", R"({"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2"})");
        write_text(hf / "model.safetensors", "st");
        check(!onebit::exl3::is_exl3_dir(hf.string()), "a plain HF safetensors checkpoint is not EXL3");
        check(!onebit::exl3::enabled(false), "loader is off by default with no flag/env");
        setenv("ONEBIT_EXL3", "1", 1);
        check(onebit::exl3::enabled(), "ONEBIT_EXL3=1 turns the loader flag on");
        unsetenv("ONEBIT_EXL3");
        check(onebit::exl3::enabled(true), "--exl3 flag turns the loader on");
        check(!onebit::exl3::enabled(false), "unset env leaves it off again");
    }

    // 2. synthetic qwen2 model mapping
    {
        const fs::path dir = root / "qwen2";
        write_common_files(dir);
        write_text(dir / "config.json", qwen2_config().dump(1));
        write_safetensors(dir / "model.safetensors", qwen2_tensors());
        check(onebit::exl3::is_exl3_dir(dir.string()), "config quantization_config.quant_method=exl3 detects the dir");
        const auto plan = onebit::exl3::prepare(dir.string());
        check(plan.hf_class == "Qwen2ForCausalLM" && plan.model_type == "qwen2" && plan.graph == "qwen2",
              "qwen2 class/model_type/graph mapped");
        check(plan.linears.size() == 15, "qwen2 synthetic maps 15 linears (2 layers x 7 + lm_head)");
        check(plan.tensors.size() == 6, "qwen2 synthetic maps 6 plain tensors (embed, final_norm, 4 norms)");
        bool found_lm = false, found_q = false, found_bias = false;
        for (const auto& l : plan.linears) {
            if (l.key == "lm_head") {
                found_lm = l.slot == "lm_head" && l.K == 4.0 && l.codebook == "mul1" && l.scale_format == "suh+svh";
            }
            if (l.key == "model.layers.0.self_attn.q_proj") {
                found_q = l.slot == "layers.0.self_attn.q" && l.in_features == 128 && l.out_features == 128;
                found_bias = l.has_bias;
            }
        }
        check(found_lm, "lm_head mapped with K=4 MUL1 and fp16 scales");
        check(found_q && found_bias, "layer 0 q_proj mapped with bias part");
        check(plan.features.empty() && plan.unsupported_features.empty(), "qwen2 synthetic has no unsupported features");
        check(!plan.config_sha256.empty() && !plan.index_sha256.empty() && !plan.content_sha256.empty(),
              "plan records config/index/content digests");
    }

    // 3. synthetic qwen35 wrapper + vision/MTP feature tags
    {
        const fs::path dir = root / "qwen35";
        write_common_files(dir);
        write_text(dir / "config.json", qwen35_config().dump(1));
        write_safetensors(dir / "model.safetensors", qwen35_tensors());
        const auto plan = onebit::exl3::prepare(dir.string());
        check(plan.hf_class == "Qwen3_5ForConditionalGeneration" && plan.graph == "qwen35",
              "qwen35 wrapper class maps to graph qwen35");
        check(plan.geometry.count("hidden_size") && plan.geometry.at("hidden_size") == "128",
              "qwen35 geometry read from text_config");
        bool mtp = false, vision = false;
        for (const auto& l : plan.linears)
            if (l.key == "mtp.fc" && l.slot == "mtp.fc") mtp = true;
        for (const auto& t : plan.tensors)
            if (t.key == "model.visual.blocks.0.norm1.weight" && t.slot == "vision.blocks.0.norm1.weight" &&
                t.feature == "vision")
                vision = true;
        check(mtp && vision, "qwen35 MTP linear and vision tensor mapped with feature tags");
        check(plan.features == std::vector<std::string>({"mtp", "vision"}), "features recorded mtp+vision");
        check(plan.unsupported_features == std::vector<std::string>({"mtp", "vision"}),
              "refused features mtp+vision marked unsupported");
    }

    // 4. named refusals (each synthetic dir differs in exactly the thing being refused)
    {
        const fs::path dir = root / "bad_arch";
        write_common_files(dir);
        auto cfg = qwen2_config();
        cfg["architectures"][0] = "Qwen3_5MLAForConditionalGeneration";
        write_text(dir / "config.json", cfg.dump(1));
        write_safetensors(dir / "model.safetensors", qwen2_tensors(1));
        check(onebit::exl3::is_exl3_dir(dir.string()), "unmapped class is still positively an EXL3 dir");
        throws_naming(dir.string(), "not mapped in config/exl3-graphs.json", "unmapped class refused by name");
    }
    {
        const fs::path dir = root / "bad_cfg";
        write_common_files(dir);
        auto cfg = qwen2_config();
        cfg.erase("hidden_size");
        write_text(dir / "config.json", cfg.dump(1));
        write_safetensors(dir / "model.safetensors", qwen2_tensors());
        throws_naming(dir.string(), "missing hidden_size", "missing required config geometry refused");
    }
    {
        const fs::path dir = root / "no_tok";
        auto cfg = qwen2_config();
        write_text(dir / "config.json", cfg.dump(1));
        write_text(dir / "tokenizer_config.json", "{}\n");
        write_safetensors(dir / "model.safetensors", qwen2_tensors());
        throws_naming(dir.string(), "missing tokenizer.json", "missing tokenizer.json refused");
    }
    {
        const fs::path dir = root / "bad_k";
        write_common_files(dir);
        write_text(dir / "config.json", qwen2_config(1).dump(1));
        auto ts = qwen2_tensors(1);
        for (auto& t : ts)
            if (t.name == "model.layers.0.self_attn.k_proj.trellis") {
                t.shape[2] = 8;  // K=0.5, invalid
                resize_bytes(t);
            }
        write_safetensors(dir / "model.safetensors", ts);
        throws_naming(dir.string(), "bitrate 0.5", "invalid K refused with its bitrate");
    }
    {
        const fs::path dir = root / "both_markers";
        write_common_files(dir);
        write_text(dir / "config.json", qwen2_config(1).dump(1));
        auto ts = qwen2_tensors(1);
        ts.push_back(tensor("model.layers.0.self_attn.k_proj.mcg", "I32", {}));
        write_safetensors(dir / "model.safetensors", ts);
        throws_naming(dir.string(), "both mcg and mul1", "two codebook markers refused");
    }
    {
        const fs::path dir = root / "half_mcg";
        write_common_files(dir);
        write_text(dir / "config.json", qwen2_config(1).dump(1));
        auto ts = qwen2_tensors(1);
        for (auto& t : ts) {
            if (t.name == "model.layers.0.self_attn.k_proj.trellis") {
                t.shape[2] = 40;  // K=2.5
                resize_bytes(t);
            }
            if (t.name == "model.layers.0.self_attn.k_proj.mul1") t.name = "model.layers.0.self_attn.k_proj.mcg";
        }
        write_safetensors(dir / "model.safetensors", ts);
        throws_naming(dir.string(), "needs the mul1 codebook", "half K with mcg codebook refused");
    }
    {
        const fs::path dir = root / "no_scales";
        write_common_files(dir);
        write_text(dir / "config.json", qwen2_config(1).dump(1));
        auto ts = qwen2_tensors(1);
        ts.erase(std::remove_if(ts.begin(), ts.end(), [](const SynthTensor& t) {
                     return t.name == "model.layers.0.self_attn.k_proj.suh" ||
                            t.name == "model.layers.0.self_attn.k_proj.svh";
                 }),
                 ts.end());
        write_safetensors(dir / "model.safetensors", ts);
        throws_naming(dir.string(), "no suh/svh", "linear without scales refused");
    }
    {
        const fs::path dir = root / "bad_scale";
        write_common_files(dir);
        write_text(dir / "config.json", qwen2_config(1).dump(1));
        auto ts = qwen2_tensors(1);
        for (auto& t : ts)
            if (t.name == "model.layers.0.self_attn.k_proj.suh") {
                t.shape[0] = 64;
                resize_bytes(t);
            }
        write_safetensors(dir / "model.safetensors", ts);
        throws_naming(dir.string(), ".suh:", "suh length mismatch refused");
    }
    {
        const fs::path dir = root / "bad_align";
        write_common_files(dir);
        write_text(dir / "config.json", qwen2_config(1).dump(1));
        auto ts = qwen2_tensors(1);
        for (auto& t : ts) {
            if (t.name == "model.layers.0.self_attn.k_proj.trellis") {
                t.shape[0] = 4;  // in=64
                resize_bytes(t);
            }
            if (t.name == "model.layers.0.self_attn.k_proj.suh") {
                t.shape[0] = 64;
                resize_bytes(t);
            }
        }
        write_safetensors(dir / "model.safetensors", ts);
        throws_naming(dir.string(), "multiples of 128", "in/out not multiple of 128 refused");
    }
    {
        const fs::path dir = root / "unknown_tensor";
        write_common_files(dir);
        write_text(dir / "config.json", qwen2_config(1).dump(1));
        auto ts = qwen2_tensors(1);
        ts.push_back(tensor("model.layers.0.mystery.weight", "F16", {128}));
        write_safetensors(dir / "model.safetensors", ts);
        throws_naming(dir.string(), "not in the qwen2 tensor map", "unknown tensor refused by name");
    }
    {
        const fs::path dir = root / "missing_slot";
        write_common_files(dir);
        write_text(dir / "config.json", qwen2_config(1).dump(1));
        auto ts = qwen2_tensors(1);
        ts.erase(std::remove_if(ts.begin(), ts.end(), [](const SynthTensor& t) {
                     return t.name == "model.embed_tokens.weight";
                 }),
                 ts.end());
        write_safetensors(dir / "model.safetensors", ts);
        throws_naming(dir.string(), "missing required graph slot embed_tokens", "missing required graph slot refused");
    }
    {
        const fs::path dir = root / "bad_index";
        write_common_files(dir);
        write_text(dir / "config.json", qwen2_config(1).dump(1));
        write_safetensors(dir / "model-00001-of-00001.safetensors", qwen2_tensors(1));
        json idx{{"metadata", {{"total_size", 1}}},
                 {"weight_map", {{"model.layers.0.self_attn.k_proj.trellis", "model-00001-of-00001.safetensors"},
                                 {"ghost.weight", "ghost.safetensors"}}}};
        write_text(dir / "model.safetensors.index.json", idx.dump(1));
        throws_naming(dir.string(), "shard ghost.safetensors: file is missing", "index naming a missing shard refused");
    }

    fs::remove_all(root);
    std::printf("exl3_loader_test: %s\n", failures == 0 ? "ok" : "FAIL");
    return failures == 0 ? 0 : 1;
}
