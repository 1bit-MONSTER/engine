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
// engine#3848 item 3: `npu/q4nx_config.cpp` must write the config.json `tools/gguf_to_q4nx.py`
// writes. The gate is the converter's own output -- tests/golden/q4nx_config/config.json, made by
// tests/golden/q4nx_config/make_golden.py, which calls that converter's `config()` -- against the
// bytes this reads out of an equivalent GGUF.
//
// The GGUF is written here as bytes, not through ggml: the engine does not build llama.cpp's ggml
// (app/gguf_meta.h parses the same header by hand for that reason), so a fixture with a ggml
// dependency would gate a file that could not be built in the lane it is for. The shape of the
// writer is tests/gguf_meta_test.cpp's.
//
// The one byte that differs on purpose is q4nx_source.converter: the Python route names its own
// script. It is substituted before the comparison, and that is the only substitution.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "q4nx_config.h"
#include "tmp_root.h"  // engine#2029: scratch goes on disk, not in tmpfs

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        fprintf(stderr, "FAIL %s\n", what.c_str());
        g_fail = 1;
    } else {
        printf("ok   %s\n", what.c_str());
    }
}

struct Gguf {
    std::string b;
    uint64_t n_kv = 0;
    std::vector<std::string> names;
    std::vector<std::vector<uint64_t>> dims;

    template <class T>
    void raw(T v) {
        b.append(reinterpret_cast<const char*>(&v), sizeof v);
    }
    void str(const std::string& s) {
        raw<uint64_t>(s.size());
        b += s;
    }
    void kv_u32(const std::string& k, uint32_t v) {
        str(k);
        raw<uint32_t>(4);
        raw(v);
        ++n_kv;
    }
    void kv_f32(const std::string& k, float v) {
        str(k);
        raw<uint32_t>(6);
        raw(v);
        ++n_kv;
    }
    void kv_bool(const std::string& k, bool v) {
        str(k);
        raw<uint32_t>(7);
        raw<uint8_t>(v ? 1 : 0);
        ++n_kv;
    }
    void kv_str(const std::string& k, const std::string& v) {
        str(k);
        raw<uint32_t>(8);
        str(v);
        ++n_kv;
    }
    void tensor(const std::string& name, const std::vector<uint64_t>& ne) {
        names.push_back(name);
        dims.push_back(ne);
    }
    void write(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        const uint32_t magic = 0x46554747u /* "GGUF" */, version = 3;
        const uint64_t n_tensors = names.size();
        f.write(reinterpret_cast<const char*>(&magic), 4);
        f.write(reinterpret_cast<const char*>(&version), 4);
        f.write(reinterpret_cast<const char*>(&n_tensors), 8);
        f.write(reinterpret_cast<const char*>(&n_kv), 8);
        f << b;
        for (size_t i = 0; i < names.size(); ++i) {
            const uint64_t len = names[i].size();
            const uint32_t n_dims = static_cast<uint32_t>(dims[i].size()), type = 0 /* F32 */;
            const uint64_t off = 0;
            f.write(reinterpret_cast<const char*>(&len), 8);
            f.write(names[i].data(), static_cast<std::streamsize>(names[i].size()));
            f.write(reinterpret_cast<const char*>(&n_dims), 4);
            for (uint64_t d : dims[i]) f.write(reinterpret_cast<const char*>(&d), 8);
            f.write(reinterpret_cast<const char*>(&type), 4);
            f.write(reinterpret_cast<const char*>(&off), 8);
        }
    }
};

// The metadata make_golden.py lists, in the same order, as the types a converter emits.
Gguf make(const char* arch, bool moe = false, bool qwen2_bias = false, const char* rope_scaling = nullptr,
          bool with_output = false) {
    Gguf g;
    const std::string pre = arch;
    g.kv_str("general.architecture", arch);
    g.kv_u32(pre + ".embedding_length", 16);
    g.kv_u32(pre + ".block_count", 2);
    g.kv_u32(pre + ".attention.head_count", 4);
    g.kv_u32(pre + ".attention.head_count_kv", 2);
    g.kv_u32(pre + ".attention.key_length", 4);
    g.kv_u32(pre + ".context_length", 64);
    g.kv_f32(pre + ".attention.layer_norm_rms_epsilon", 1e-06f);
    g.kv_f32(pre + ".rope.freq_base", 1000000.0f);
    if (moe) {
        g.kv_u32(pre + ".expert_feed_forward_length", 32);
        g.kv_u32(pre + ".expert_count", 8);
        g.kv_u32(pre + ".expert_used_count", 2);
        g.kv_u32(pre + ".expert_shared_feed_forward_length", 0);
    } else {
        g.kv_u32(pre + ".feed_forward_length", 32);
    }
    if (rope_scaling) g.kv_str(pre + ".rope.scaling.type", rope_scaling);
    g.kv_u32("tokenizer.ggml.bos_token_id", 1);
    g.kv_u32("tokenizer.ggml.eos_token_id", 2);
    g.kv_bool("tokenizer.ggml.add_bos_token", true);
    g.kv_bool("tokenizer.ggml.add_eos_token", false);
    // token_embd is 16 x 8: vocab_size is ne1, exactly as the converter takes it from the table.
    g.tensor("token_embd.weight", {16, 8});
    if (with_output) g.tensor("output.weight", {16, 8});
    if (qwen2_bias) g.tensor("blk.0.attn_q.bias", {16});
    return g;
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

}  // namespace

int main(int argc, char** argv) {
    const std::string golden = std::string(argc > 1 ? argv[1] : "tests/golden/q4nx_config") + "/config.json";
    const std::filesystem::path dir = onebit::test::tmp_root() / "q4nx_config";
    std::filesystem::create_directories(dir);
    // q4nx_source.gguf records the converted file's NAME, so the scratch file carries the golden's.
    const std::string gguf = (dir / "tiny-qwen3.gguf").string();
    const onebit::npu::Q4nxConfigOptions opt;  // converter + layout default to the C++ route

    // Arm 1: the golden. Every field the converter writes, read back out of a GGUF.
    make("qwen3").write(gguf);
    const onebit::npu::Q4nxConfig got = onebit::npu::q4nx_config_from_gguf(gguf, opt);
    check(got.ok, "a qwen3 GGUF yields a config");
    std::string want = read_file(golden);
    check(!want.empty(), "the golden is readable at " + golden);
    const std::string py = "\"converter\": \"tools/gguf_to_q4nx.py\"";
    const std::string cpp = "\"converter\": \"tools/gguf_to_q4nx.cpp\"";
    const size_t at = want.find(py);
    check(at != std::string::npos, "the golden names the Python converter");
    if (at != std::string::npos) want.replace(at, py.size(), cpp);
    check(got.json == want, "the C++ config.json is byte-identical to the converter's");
    if (got.json != want) fprintf(stderr, "--- want\n%s--- got\n%s", want.c_str(), got.json.c_str());

    // Arm 2: the tensor table decides tie_word_embeddings -- getting it backwards silently doubles
    // or halves the output layer, and the metadata has no flag this could fall back on.
    make("qwen3", false, false, nullptr, /*with_output=*/true).write(gguf);
    const onebit::npu::Q4nxConfig untied = onebit::npu::q4nx_config_from_gguf(gguf, opt);
    check(untied.ok && untied.json.find("\"tie_word_embeddings\": false") != std::string::npos,
          "output.weight present -> tie_word_embeddings false");

    // Arm 3: qwen2's two declared differences.
    make("qwen2", false, /*qwen2_bias=*/true).write(gguf);
    const onebit::npu::Q4nxConfig q2 = onebit::npu::q4nx_config_from_gguf(gguf, opt);
    check(q2.ok && q2.json.find("\"attention_bias\": true") != std::string::npos &&
              q2.json.find("\"qk_norm\": false") != std::string::npos,
          "qwen2 declares attention_bias from the tensor table and qk_norm false");

    // Arm 4: qwen3moe's routed-expert block, with the dense feed_forward_length absent on purpose.
    make("qwen3moe", /*moe=*/true).write(gguf);
    const onebit::npu::Q4nxConfig moe = onebit::npu::q4nx_config_from_gguf(gguf, opt);
    check(moe.ok && moe.json.find("\"moe_intermediate_size\": 32") != std::string::npos &&
              moe.json.find("\"num_experts\": 8") != std::string::npos &&
              moe.json.find("\"num_experts_per_tok\": 2") != std::string::npos &&
              moe.json.find("\"norm_topk_prob\": true") != std::string::npos &&
              moe.json.find("shared_expert_intermediate_size") == std::string::npos,
          "qwen3moe writes the routed-expert block and no shared-expert key at length 0");

    // Arm 5: a declared RoPE scaling is refused by name, not dropped (engine#1087).
    make("qwen3", false, false, "linear").write(gguf);
    const onebit::npu::Q4nxConfig rope = onebit::npu::q4nx_config_from_gguf(gguf, opt);
    check(!rope.ok && rope.concern.find("linear") != std::string::npos &&
              rope.concern.find("engine#1087") != std::string::npos,
          "a declared rope.scaling.type is refused, and the refusal names it");

    // Arm 6: an architecture this route cannot name is refused before any file exists.
    make("llama").write(gguf);
    const onebit::npu::Q4nxConfig other = onebit::npu::q4nx_config_from_gguf(gguf, opt);
    check(!other.ok && other.concern.find("only qwen3, qwen2 and qwen3moe are supported") != std::string::npos,
          "an unsupported architecture is refused by name");

    // Arm 7: a file that is not a GGUF is a refusal, not a config full of zeroes.
    {
        std::ofstream f(gguf, std::ios::binary);
        f << "not a gguf";
    }
    const onebit::npu::Q4nxConfig junk = onebit::npu::q4nx_config_from_gguf(gguf, opt);
    check(!junk.ok && junk.concern.find("cannot read the GGUF header") != std::string::npos,
          "a non-GGUF file is refused, not converted");

    std::filesystem::remove_all(dir);
    printf(g_fail ? "q4nx_config_test: FAIL\n" : "q4nx_config_test: ok\n");
    return g_fail;
}
