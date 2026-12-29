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
    std::vector<uint32_t> types;
    std::vector<std::vector<uint64_t>> shapes;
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
    void tensor(const std::string& name, uint32_t type = 0, std::vector<uint64_t> shape = {1}) {
        tensors.push_back(name);
        types.push_back(type);
        shapes.push_back(shape);
    }
    std::string write(const std::filesystem::path& p) const {  // a path: on Windows fs::path is wide (engine#3883)
        const std::string path = p.string();
        std::ofstream f(path, std::ios::binary);
        const uint32_t magic = 0x46554747u, version = 3;
        const uint64_t n_tensors = tensors.size();
        f.write(reinterpret_cast<const char*>(&magic), 4);
        f.write(reinterpret_cast<const char*>(&version), 4);
        f.write(reinterpret_cast<const char*>(&n_tensors), 8);
        f.write(reinterpret_cast<const char*>(&n_kv), 8);
        f << b;
        // tensor_info: name, n_dims, dims[n_dims], type (0 = F32), offset
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            const uint64_t len = t.size();
            const uint32_t n_dims = shapes[i].size(), type = types[i];
            const uint64_t off = 0;
            f.write(reinterpret_cast<const char*>(&len), 8);
            f.write(t.data(), static_cast<std::streamsize>(t.size()));
            f.write(reinterpret_cast<const char*>(&n_dims), 4);
            f.write(reinterpret_cast<const char*>(shapes[i].data()), 8 * n_dims);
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

    // Llama 4's <|eom|> is found by token text in tokenizer.ggml.tokens (no hard-coded id), and the
    // helper gives the child route its llama.cpp metadata override only when the spelling is present.
    Gguf eom;
    eom.kv_str("general.architecture", "llama4");
    eom.kv_strs("tokenizer.ggml.tokens", {"<bos>", "<|eom|>", "<|eot|>"});
    eom.kv_f32s("tokenizer.ggml.scores", 3);
    const std::string eom_path = eom.write(dir / "eom.gguf");
    expect("eom token id found by text", onebit::gguf_llama4_eom_token_id(eom_path) == 1);
    const auto eom_args = onebit::gguf_llama4_eom_override_args(eom_path);
    expect("eom override argv pair",
           eom_args.size() == 2 && eom_args[0] == "--override-kv" &&
               eom_args[1] == "tokenizer.ggml.eom_token_id=int:1");
    Gguf no_eom;
    no_eom.kv_str("general.architecture", "llama4");
    no_eom.kv_strs("tokenizer.ggml.tokens", {"<bos>", "<|eom_id|>", "<|eot|>"});
    const std::string no_eom_path = no_eom.write(dir / "no_eom.gguf");
    expect("a different eom spelling is not matched", onebit::gguf_llama4_eom_token_id(no_eom_path) == -1);
    expect("no override when the vocabulary lacks <|eom|>",
           onebit::gguf_llama4_eom_override_args(no_eom_path).empty());
    expect("missing file has no eom token", onebit::gguf_llama4_eom_token_id((dir / "missing.gguf").string()) == -1);

    { std::ofstream(dir / "text.gguf") << "not a gguf file at all"; }
    expect("not a GGUF", onebit::gguf_architecture((dir / "text.gguf").string()), "");
    expect("not a GGUF, string key", onebit::gguf_string_meta((dir / "text.gguf").string(), "general.architecture"), "");
    expect("missing file", onebit::gguf_architecture((dir / "missing.gguf").string()), "");

    // The MTP head: the metadata key is a claim, the nextn.* tensors are what the graph reads
    // (engine#3792: microsoft/Sico-GUI declares mtp_num_hidden_layers = 1 and carries no mtp weights,
    // so serve enabled draft-mtp and the qwen35 MTP graph aborted before the server bound).
    using onebit::MtpBlock;
    Gguf claims;      // exactly that shape: the key, a block_count that counts a phantom block, no tensors
    claims.kv_str("general.architecture", "qwen35");
    claims.kv_u32("qwen35.block_count", 25);
    claims.kv_u32("qwen35.nextn_predict_layers", 1);
    claims.tensor("blk.0.attn_q.weight");
    claims.tensor("blk.23.ffn_down.weight");
    const std::string claims_path = claims.write(dir / "claims.gguf");
    expect("a file that declares an MTP head", onebit::gguf_declares_mtp_head(claims_path));
    expect("  but carries no nextn tensor is absent", onebit::gguf_mtp_block(claims_path) == MtpBlock::absent);
    expect("  and naming one tensor that is not nextn changes nothing",
           !onebit::gguf_has_tensors(claims_path, {"nextn.eh_proj"}));

    Gguf whole = claims;
    whole.tensor("blk.24.nextn.eh_proj.weight");
    whole.tensor("blk.24.nextn.enorm.weight");
    whole.tensor("blk.24.nextn.hnorm.weight");
    const std::string whole_path = whole.write(dir / "whole.gguf");
    expect("a complete MTP block is present", onebit::gguf_mtp_block(whole_path) == MtpBlock::present);
    expect("  the names match inside a tensor name", onebit::gguf_has_tensors(whole_path, {"nextn.hnorm"}));

    Gguf partial = claims;
    partial.tensor("blk.24.nextn.eh_proj.weight");
    const std::string partial_path = partial.write(dir / "partial.gguf");
    expect("an incomplete MTP block is absent", onebit::gguf_mtp_block(partial_path) == MtpBlock::absent);
    expect("  though the one tensor it has is found", onebit::gguf_has_tensors(partial_path, {"nextn.eh_proj"}));

    Gguf bare;
    bare.kv_str("general.architecture", "qwen3");
    bare.tensor("blk.0.attn_q.weight");
    expect("no key, no head", !onebit::gguf_declares_mtp_head(bare.write(dir / "bare.gguf")));
    expect("an empty wanted list is true", onebit::gguf_has_tensors(claims_path, {}));
    expect("tensors in a file that is not a GGUF", !onebit::gguf_has_tensors((dir / "text.gguf").string(), {"nextn.eh_proj"}));
    expect("tensors in a missing file", !onebit::gguf_has_tensors((dir / "missing.gguf").string(), {"nextn.eh_proj"}));

    // A header that cannot be walked is "cannot confirm", never "no tensors": a truncated tensor
    // directory must not be read as evidence of absence (review 7438335500).
    expect("a truncated single file is unknown", onebit::gguf_mtp_block([&] {
        std::string trunc = whole.write(dir / "trunc.gguf");
        std::filesystem::resize_file(trunc, std::filesystem::file_size(trunc) - 40);
        return trunc;
    }()) == MtpBlock::unknown);

    // Split GGUFs: the block can live in a later shard (GLM-4.5-Air UD puts all of it in shard 2),
    // so every shard is searched before concluding "absent".
    const std::string split2 = (dir / "glm-00002-of-00002.gguf").string();
    Gguf shard1 = claims;                       // declares the head, carries nothing
    shard1.kv_u32("split.count", 2);
    shard1.write((dir / "glm-00001-of-00002.gguf").string());
    Gguf shard2 = whole;                        // the tensors are here
    shard2.kv_u32("split.count", 2);
    shard2.write(split2);
    expect("a split whose block is in shard 2 is present",
           onebit::gguf_mtp_block((dir / "glm-00001-of-00002.gguf").string()) == MtpBlock::present);
    expect("  and asking through shard 2 agrees", onebit::gguf_mtp_block(split2) == MtpBlock::present);

    const std::string gone2 = (dir / "half-00002-of-00002.gguf").string();
    Gguf half2 = whole;
    half2.kv_u32("split.count", 2);
    half2.write(gone2);
    std::filesystem::remove(gone2);             // shard 1 is readable, shard 2 is not on disk
    Gguf half1 = claims;
    half1.kv_u32("split.count", 2);
    const std::string half1_path = half1.write((dir / "half-00001-of-00002.gguf").string());
    expect("a split with a missing shard is unknown", onebit::gguf_mtp_block(half1_path) == MtpBlock::unknown);

    Gguf says_split = claims;                   // split.count says 2, but the name does not, so the
    says_split.kv_u32("split.count", 2);        // siblings cannot be named
    expect("split.count > 1 with an unsplit name is unknown",
           onebit::gguf_mtp_block(says_split.write(dir / "nosplit.gguf")) == MtpBlock::unknown);

    Gguf split_all = claims;                    // every shard readable, none carries the block
    split_all.kv_u32("split.count", 2);
    split_all.write((dir / "none-00001-of-00002.gguf").string());
    split_all.write((dir / "none-00002-of-00002.gguf").string());
    expect("a split searched in full with no block is absent",
           onebit::gguf_mtp_block((dir / "none-00001-of-00002.gguf").string()) == MtpBlock::absent);

    // A block that STRADDLES shards: gguf-split cuts at tensor boundaries by size, not by block, so one
    // shard can hold eh_proj and the next the two norms. Only the union across shards is evidence
    // (review 7438717415).
    Gguf strad1 = claims;
    strad1.kv_u32("split.count", 2);
    strad1.tensor("blk.46.nextn.eh_proj.weight");
    const std::string strad1_path = strad1.write((dir / "strad-00001-of-00002.gguf").string());
    Gguf strad2 = claims;
    strad2.kv_u32("split.count", 2);
    strad2.tensor("blk.46.nextn.enorm.weight");
    strad2.tensor("blk.46.nextn.hnorm.weight");
    const std::string strad2_path = strad2.write((dir / "strad-00002-of-00002.gguf").string());
    expect("a block split across two shards is present", onebit::gguf_mtp_block(strad1_path) == MtpBlock::present);
    expect("  asked through shard 2 too", onebit::gguf_mtp_block(strad2_path) == MtpBlock::present);
    expect("  while shard 2 on its own does not carry eh_proj",
           !onebit::gguf_has_tensors(strad2_path, {"nextn.eh_proj"}));

    // ROCmFP4 (engine#3851): the tensor directory records each tensor's ggml type, and serve decides whether to
    // pass --dequant-rocmfp4 f16 on exactly this count. A directory that cannot be walked is "cannot confirm",
    // never "none": the cost of guessing wrong is a bare loader refusal naming a flag serve never passed.
    Gguf fp4;
    fp4.kv_str("general.architecture", "qwen35");
    fp4.tensor("blk.0.attn_q.weight");
    fp4.tensor("blk.1.attn_q.weight", 101);
    fp4.tensor("blk.2.attn_q.weight", 100);
    fp4.tensor("blk.3.attn_k.weight", 101);
    const std::string fp4_path = fp4.write(dir / "fp4.gguf");
    const auto fp4_use = onebit::gguf_rocmfp4_use(fp4_path);
    expect("ROCmFP4 type 100 tensors", fp4_use.tensors100 == 1);
    expect("ROCmFP4 type 101 tensors", fp4_use.tensors101 == 2);
    expect("  a walkable tensor directory is known", fp4_use.ok);
    expect("  their weights are counted once", fp4_use.elements == 3);
    expect("  and priced as two bytes each, not as the codes", fp4_use.extra_bytes() == 6);
    Gguf fp4_first, fp4_second;
    fp4_first.tensor("token_embd.weight", 14, {2816, 262144});
    fp4_first.tensor("blk.0.ffn_down_exps.weight", 100, {32, 2, 4});
    fp4_first.tensor("blk.0.ffn_gate_up_exps.weight", 101, {32, 1, 2});
    fp4_first.tensor("blk.0.attn_q.weight", 101, {32, 1});
    fp4_first.tensor("blk.1.ffn_down_exps.weight", 101, {32, 1, 513});
    fp4_first.tensor("blk.2.ffn_down_exps.weight", 100, {32, 1, 2});
    const auto fp4_shard1 = fp4_first.write(dir / "mixed-00001-of-00002.gguf");
    fp4_second.tensor("blk.0.ffn_down_exps.scale", 0, {4});
    fp4_second.tensor("blk.0.ffn_gate_up_exps.scale", 0, {3});
    fp4_second.tensor("blk.2.ffn_down_exps.input_scale", 1, {2});
    const auto fp4_shard2 = fp4_second.write(dir / "mixed-00002-of-00002.gguf");
    const auto use = onebit::gguf_rocmfp4_use(fp4_shard1);
    const auto mixed = use.budget(true, true);
    const auto full = use.budget(false, true);
    expect("retain eligible expert only across shards, reject mismatched scale, input scale and 513 experts",
           use.ok && mixed.retained == 1 && mixed.converted == 4 && mixed.expansion == 516*47 + 2*46);
    expect("F16 fallback charges every conversion", full.retained == 0 && full.converted == 5 &&
           full.expansion == mixed.expansion + 8*46 && full.expansion == use.extra_bytes());
    expect("tied Q6_K embedding charged only for separate placement",
           full.tied == 605552640 && use.budget(false, false).tied == 0);
    fp4_second.tensor("output.weight", 14, {2816, 262144});
    fp4_second.write(fp4_shard2);
    expect("explicit output in another shard prevents duplication",
           onebit::gguf_rocmfp4_use(fp4_shard1).budget(true, true).tied == 0);
    fp4_second.kv_u32("split.count", 3);
    fp4_second.write(fp4_shard2);
    expect("mismatched split count cannot authorize a discount", !onebit::gguf_rocmfp4_use(fp4_shard1).ok);
    const auto missing = onebit::gguf_rocmfp4_use(half1_path);
    expect("a missing second shard is unknown even before finding an FP4 weight", missing.split && !missing.ok);
    const auto plain_use = onebit::gguf_rocmfp4_use(whole_path);
    expect("plain GGUF has no surcharge", plain_use.budget(true, true).extra() == 0);
    expect("a file with only F32 tensors has none",
           plain_use.ok && plain_use.tensors100 == 0 && plain_use.tensors101 == 0);
    expect("ROCmFP4 in a file that is not a GGUF is unknown", !onebit::gguf_rocmfp4_use((dir / "text.gguf").string()).ok);
    expect("  and so is a missing file", !onebit::gguf_rocmfp4_use((dir / "missing.gguf").string()).ok);
    std::string trunc_fp4 = fp4.write(dir / "truncfp4.gguf");
    std::filesystem::resize_file(trunc_fp4, std::filesystem::file_size(trunc_fp4) - 12);
    expect("  and a truncated tensor directory", !onebit::gguf_rocmfp4_use(trunc_fp4).ok);

    std::filesystem::remove_all(dir);
    return failures ? 1 : 0;
}
