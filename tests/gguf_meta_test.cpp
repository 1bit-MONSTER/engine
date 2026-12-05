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

// gguf_architecture and gguf_string_meta (app/gguf_meta.h) on GGUF headers written here: the key found
// after scalars and arrays, a string value longer than one read (the template case), and "" for files
// that are not GGUFs, carry no such key, or store something else under it.
#include "gguf_meta.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include "tmp_root.h"   // engine#2029: scratch goes on disk, not in tmpfs

namespace {

struct Gguf {
    std::string b;
    uint64_t n_kv = 0;
    std::vector<std::string> tensors;
    template <class T> void raw(T v) { b.append(reinterpret_cast<const char*>(&v), sizeof v); }
    void str(const std::string& s) { raw<uint64_t>(s.size()); b += s; }
    void kv_u32(const std::string& k, uint32_t v) { str(k); raw<uint32_t>(4); raw(v); ++n_kv; }
    void kv_str(const std::string& k, const std::string& v) { str(k); raw<uint32_t>(8); str(v); ++n_kv; }
    void kv_strs(const std::string& k, const std::vector<std::string>& v) {
        str(k); raw<uint32_t>(9); raw<uint32_t>(8); raw<uint64_t>(v.size());
        for (const auto& s : v) str(s);
        ++n_kv;
    }
    void kv_f32s(const std::string& k, size_t n) {
        str(k); raw<uint32_t>(9); raw<uint32_t>(6); raw<uint64_t>(n);
        for (size_t i = 0; i < n; ++i) raw<float>(0.5f * i);
        ++n_kv;
    }
    void tensor(const std::string& name) { tensors.push_back(name); }
    std::string write(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        const uint32_t magic = 0x46554747u, version = 3;
        const uint64_t n_tensors = tensors.size();
        f.write(reinterpret_cast<const char*>(&magic), 4);
        f.write(reinterpret_cast<const char*>(&version), 4);
        f.write(reinterpret_cast<const char*>(&n_tensors), 8);
        f.write(reinterpret_cast<const char*>(&n_kv), 8);
        f << b;
        // tensor_info: name, n_dims, dims[n_dims], type (0 = F32), offset
        for (const auto& t : tensors) {
            const uint64_t len = t.size();
            const uint32_t n_dims = 1, type = 0;
            const uint64_t dim = 1, off = 0;
            f.write(reinterpret_cast<const char*>(&len), 8);
            f.write(t.data(), static_cast<std::streamsize>(t.size()));
            f.write(reinterpret_cast<const char*>(&n_dims), 4);
            f.write(reinterpret_cast<const char*>(&dim), 8);
            f.write(reinterpret_cast<const char*>(&type), 4);
            f.write(reinterpret_cast<const char*>(&off), 8);
        }
        return path;
    }
};

int failures = 0;
void expect(const std::string& what, const std::string& got, const std::string& want) {
    const bool ok = got == want;
    std::printf("%s %s: \"%s\"\n", ok ? "ok  " : "FAIL", what.c_str(), got.c_str());
    failures += !ok;
}
void expect(const std::string& what, bool got) {
    const bool ok = got;
    std::printf("%s %s: %s\n", ok ? "ok  " : "FAIL", what.c_str(), got ? "yes" : "no");
    failures += !ok;
}

}  // namespace

int main() {
    const auto dir = ::onebit::test::tmp_root() / "onebit_gguf_meta_test";
    std::filesystem::create_directories(dir);

    Gguf first;
    first.kv_str("general.architecture", "qwen3");
    expect("architecture first", onebit::gguf_architecture(first.write(dir / "first.gguf")), "qwen3");

    Gguf later;
    later.kv_u32("general.quantization_version", 2);
    later.kv_strs("tokenizer.ggml.tokens", {"<bos>", "\n", "hello"});
    later.kv_f32s("tokenizer.ggml.scores", 3);
    later.kv_str("general.name", "ZAYA1 8B");
    later.kv_str("general.architecture", "zaya");
    expect("architecture after arrays", onebit::gguf_architecture(later.write(dir / "later.gguf")), "zaya");

    Gguf none;
    none.kv_u32("general.quantization_version", 2);
    expect("no architecture", onebit::gguf_architecture(none.write(dir / "none.gguf")), "");

    // the template: a long string after arrays and scalars, which is what a real GGUF looks like
    Gguf tpl;
    tpl.kv_u32("general.quantization_version", 2);
    tpl.kv_strs("tokenizer.ggml.tokens", {"<bos>", "\n", "hello"});
    tpl.kv_str("general.architecture", "qwen3");
    tpl.kv_str("tokenizer.chat_template", "{% for m in messages %}{{ m['role'] }}\n{% endfor %}");
    tpl.kv_str("tokenizer.chat_template.tool_use", "{% if tools %}{{ tools }}{% endif %}");
    tpl.kv_u32("qwen3.block_count", 28);
    const std::string tpl_path = tpl.write(dir / "tpl.gguf");
    expect("string value after arrays", onebit::gguf_string_meta(tpl_path, "tokenizer.chat_template"),
           "{% for m in messages %}{{ m['role'] }}\n{% endfor %}");
    expect("first match wins", onebit::gguf_string_meta(tpl_path, "general.architecture"), "qwen3");
    expect("a named template keeps its own key",
           onebit::gguf_string_meta(tpl_path, "tokenizer.chat_template.tool_use"),
           "{% if tools %}{{ tools }}{% endif %}");
    expect("key after the template", onebit::gguf_string_meta(tpl_path, "qwen3.block_count"), "");
    expect("missing key", onebit::gguf_string_meta(tpl_path, "tokenizer.chat_template.nope"), "");
    expect("an empty string value", onebit::gguf_string_meta((dir / "empty.gguf").string(), "x"), "");
    Gguf empty_val;
    empty_val.kv_str("tokenizer.chat_template", "");
    expect("empty value reads as none", onebit::gguf_string_meta(empty_val.write(dir / "emptyval.gguf"),
                                                                "tokenizer.chat_template"), "");
    Gguf wrong_type;
    wrong_type.kv_u32("tokenizer.chat_template", 7);
    expect("an integer under the key", onebit::gguf_string_meta(wrong_type.write(dir / "int.gguf"),
                                                               "tokenizer.chat_template"), "");

    { std::ofstream(dir / "text.gguf") << "not a gguf file at all"; }
    expect("not a GGUF", onebit::gguf_architecture((dir / "text.gguf").string()), "");
    expect("not a GGUF, string key", onebit::gguf_string_meta((dir / "text.gguf").string(), "general.architecture"), "");
    expect("missing file", onebit::gguf_architecture((dir / "missing.gguf").string()), "");

    // The MTP head: the metadata key is a claim, the nextn.* tensors are what the graph reads
    // (engine#3792: microsoft/Sico-GUI declares mtp_num_hidden_layers = 1 and carries no mtp weights,
    // so serve enabled draft-mtp and the qwen35 MTP graph aborted before the server bound).
    Gguf claims;      // exactly that shape: the key, a block_count that counts a phantom block, no tensors
    claims.kv_str("general.architecture", "qwen35");
    claims.kv_u32("qwen35.block_count", 25);
    claims.kv_u32("qwen35.nextn_predict_layers", 1);
    claims.tensor("blk.0.attn_q.weight");
    claims.tensor("blk.23.ffn_down.weight");
    const std::string claims_path = claims.write(dir / "claims.gguf");
    expect("a file that declares an MTP head", onebit::gguf_declares_mtp_head(claims_path));
    expect("  but carries no nextn tensor is not a head", !onebit::gguf_mtp_block_present(claims_path));
    expect("  and naming one tensor that is not nextn changes nothing",
           !onebit::gguf_has_tensors(claims_path, {"nextn.eh_proj"}));

    Gguf whole = claims;
    whole.tensor("blk.24.nextn.eh_proj.weight");
    whole.tensor("blk.24.nextn.enorm.weight");
    whole.tensor("blk.24.nextn.hnorm.weight");
    const std::string whole_path = whole.write(dir / "whole.gguf");
    expect("a complete MTP block is a head", onebit::gguf_mtp_block_present(whole_path));
    expect("  the names match inside a tensor name", onebit::gguf_has_tensors(whole_path, {"nextn.hnorm"}));

    Gguf partial = claims;
    partial.tensor("blk.24.nextn.eh_proj.weight");
    const std::string partial_path = partial.write(dir / "partial.gguf");
    expect("an incomplete MTP block is not a head", !onebit::gguf_mtp_block_present(partial_path));
    expect("  though the one tensor it has is found", onebit::gguf_has_tensors(partial_path, {"nextn.eh_proj"}));

    Gguf bare;
    bare.kv_str("general.architecture", "qwen3");
    bare.tensor("blk.0.attn_q.weight");
    expect("no key, no head", !onebit::gguf_declares_mtp_head(bare.write(dir / "bare.gguf")));
    expect("an empty wanted list is true", onebit::gguf_has_tensors(claims_path, {}));
    expect("tensors in a file that is not a GGUF", !onebit::gguf_has_tensors((dir / "text.gguf").string(), {"nextn.eh_proj"}));
    expect("tensors in a missing file", !onebit::gguf_has_tensors((dir / "missing.gguf").string(), {"nextn.eh_proj"}));

    {   // a directory that claims more tensors than it holds must read as "not found", never as a crash
        std::string trunc = whole.write(dir / "trunc.gguf");
        std::filesystem::resize_file(trunc, std::filesystem::file_size(trunc) - 40);
        expect("a truncated tensor directory", !onebit::gguf_mtp_block_present(trunc));
    }

    std::filesystem::remove_all(dir);
    return failures ? 1 : 0;
}
