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

// tests/hf2gguf_map_test.cpp — the HF -> GGUF name table the converter uses is the pinned
// fork's (tools/hf2gguf/gen_tensor_map.py over gguf-py), and these are the names a wrong
// table would get wrong silently: a block substitution, a shared name (lm_head), a qwen3
// tensor llama does not have (q_norm), and the refusal of anything unmapped.

#include <cstdio>
#include <cstring>
#include <string>

#include "hf2gguf.h"

namespace {

int failures = 0;

void check(bool ok, const std::string& what, const std::string& detail = "") {
    if (ok) {
        std::printf("ok   %s\n", what.c_str());
        return;
    }
    std::printf("FAIL %s%s%s\n", what.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    ++failures;
}

void same(const std::string& got, const std::string& want, const std::string& what) {
    check(got == want, what, "got '" + got + "', want '" + want + "'");
}

}  // namespace

int main() {
    using onebit::hf2gguf::arch_for;
    using onebit::hf2gguf::gguf_name_for;

    // HF architecture name -> the arch this build converts
    same(arch_for("GptOssForCausalLM"), "gpt-oss", "GPT-OSS GGUF architecture");
    same(gguf_name_for("gpt-oss", "model.layers.3.self_attn.sinks"), "blk.3.attn_sinks.weight",
         "bare GPT-OSS sinks acquire a weight suffix");
    same(gguf_name_for("gpt-oss", "model.layers.3.self_attn.sinks.weight"), "blk.3.attn_sinks.weight",
         "explicit sink suffix is preserved exactly once");
    same(arch_for("Qwen3ForCausalLM"), "qwen3", "Qwen3ForCausalLM is qwen3");
    same(arch_for("BitNetForCausalLM"), "bitnet", "Microsoft BitNet");
    same(arch_for("BitnetForCausalLM"), "bitnet", "legacy BitNet");
    same(gguf_name_for("bitnet", "model.layers.0.self_attn.attn_sub_norm.weight"), "blk.0.attn_sub_norm.weight",
         "BitNet attention sub norm");
    same(gguf_name_for("bitnet", "model.layers.0.mlp.ffn_sub_norm.weight"), "blk.0.ffn_sub_norm.weight",
         "BitNet FFN sub norm");
    same(arch_for("LlamaForCausalLM"), "llama", "LlamaForCausalLM is llama");
    same(arch_for("MistralForCausalLM"), "llama", "MistralForCausalLM shares the llama map");
    // engine#3857 step 2: gpt2 has a map of its own now, with the bare `h.N.` spelling openai-community/gpt2 ships
    same(arch_for("GPT2LMHeadModel"), "gpt2", "GPT2LMHeadModel is gpt2");
    // engine#3857 phase 2: the dense qwen2 family answers to both HF spellings, and shares qwen3's block layout
    same(arch_for("Qwen2ForCausalLM"), "qwen2", "Qwen2ForCausalLM is qwen2");
    same(arch_for("Qwen3MoeForCausalLM"), "qwen3moe", "Qwen3MoeForCausalLM is qwen3moe");
    same(gguf_name_for("qwen3moe", "model.layers.2.mlp.experts.gate_proj.weight"), "blk.2.ffn_gate_exps.weight",
         "the aggregated spelling maps to the stacked tensor");
    same(arch_for("Qwen2Model"), "",
         "the bare inner text model is refused, as LlamaModel is: no lm_head, and llama.cpp would tie it silently");
    same(gguf_name_for("qwen2", "model.layers.3.self_attn.q_proj.weight"), "blk.3.attn_q.weight",
         "qwen2 q_proj passes the block index through");
    // the per-head q/k norms are qwen3's tensors; a qwen2 checkpoint has none, so the map must not offer one
    same(gguf_name_for("qwen2", "model.layers.3.self_attn.q_norm.weight"), "",
         "qwen2 has no q_norm entry (the map follows the arch's tensor list, not every key it knows)");

    // qwen3: blocks, the shared output name, and the two per-head norms llama has no equivalent for
    same(gguf_name_for("qwen3", "model.embed_tokens.weight"), "token_embd.weight", "qwen3 embed_tokens -> token_embd");
    same(gguf_name_for("qwen3", "model.layers.7.self_attn.q_proj.weight"), "blk.7.attn_q.weight",
         "qwen3 q_proj passes the block index through");
    same(gguf_name_for("qwen3", "model.layers.7.self_attn.k_proj.bias"), "blk.7.attn_k.bias",
         "qwen3 k_proj keeps its .bias suffix");
    same(gguf_name_for("qwen3", "model.layers.7.self_attn.q_norm.weight"), "blk.7.attn_q_norm.weight",
         "qwen3 q_norm is not a q_proj");
    same(gguf_name_for("qwen3", "model.layers.7.mlp.down_proj.weight"), "blk.7.ffn_down.weight",
         "qwen3 down_proj -> ffn_down");
    same(gguf_name_for("qwen3", "model.norm.weight"), "output_norm.weight", "qwen3 final norm -> output_norm");
    same(gguf_name_for("qwen3", "lm_head.weight"), "output.weight", "qwen3 lm_head -> output");

    // llama: the same block layout, and the BitNet-style no-perm tensor sharing attn_q's name
    same(gguf_name_for("llama", "model.layers.3.self_attn.v_proj.weight"), "blk.3.attn_v.weight",
         "llama v_proj -> attn_v");
    same(gguf_name_for("llama", "model.layers.3.self_attn.q_proj_no_perm.weight"), "blk.3.attn_q.weight",
         "llama q_proj_no_perm shares attn_q's name");
    same(gguf_name_for("llama", "model.layers.0.input_layernorm.weight"), "blk.0.attn_norm.weight",
         "llama input_layernorm -> attn_norm");

    // refusals: no map for the arch, no entry for the tensor -- the converter must not guess
    same(gguf_name_for("qwen3", "model.layers.7.mystery.weight"), "", "an unmapped tensor maps to nothing");
    // Non-block keys are shared between arches: the table is built from the union of the keys the
    // arch's MODEL_TENSORS lists name, so token_embd answers to model.embed_tokens in every arch.
    same(gguf_name_for("gpt2", "model.embed_tokens.weight"), "token_embd.weight",
         "a non-block key is shared: model.embed_tokens is token_embd in any arch");
    same(gguf_name_for("gpt2", "wte.weight"), "token_embd.weight", "gpt2 wte -> token_embd");
    // gpt2: Conv1D projections, the mask buffer that must NOT map, and the two embeddings
    same(gguf_name_for("gpt2", "h.0.attn.c_attn.weight"), "blk.0.attn_qkv.weight", "gpt2 c_attn -> attn_qkv");
    same(gguf_name_for("gpt2", "h.11.attn.c_proj.bias"), "blk.11.attn_output.bias",
         "gpt2 c_proj bias -> attn_output bias");
    same(gguf_name_for("gpt2", "h.3.mlp.c_fc.weight"), "blk.3.ffn_up.weight", "gpt2 c_fc -> ffn_up");
    same(gguf_name_for("gpt2", "h.3.mlp.c_proj.weight"), "blk.3.ffn_down.weight", "gpt2 mlp c_proj -> ffn_down");
    same(gguf_name_for("gpt2", "wte.weight"), "token_embd.weight", "gpt2 wte -> token_embd");
    same(gguf_name_for("gpt2", "wpe.weight"), "position_embd.weight", "gpt2 wpe -> position_embd");
    same(gguf_name_for("gpt2", "ln_f.weight"), "output_norm.weight", "gpt2 ln_f -> output_norm");
    same(gguf_name_for("gpt2", "h.0.attn.bias"), "",
         "the causal-mask buffer has no entry, so the converter must skip it by name, not map it");
    same(gguf_name_for("qwen3", "blk.0.attn_q.weight"), "", "a GGUF-style name is not a checkpoint name");

    // engine#3857: a conversion writes a second copy, so it must refuse before creating a file and must be
    // able to say both numbers; `--quant auto` chooses between the exact copy and Q8_0 with those numbers.
    check(onebit::hf2gguf::space_refusal(100, 100, "none").empty(), "a conversion that exactly fits is allowed");
    check(!onebit::hf2gguf::space_refusal(101, 100, "none").empty(), "one byte short is refused");
    {
        const std::string why = onebit::hf2gguf::space_refusal(8ull << 30, 1ull << 30, "none");
        check(why.find("8589934592") != std::string::npos && why.find("1073741824") != std::string::npos,
              "the refusal names the need and the free space", why);
        // auto picks q8_0 and the preflight can still refuse: the advice must not name the plan already chosen
        check(why.find("--quant q8_0 about half") != std::string::npos, "the exact-plan refusal points at q8_0", why);
        const std::string why_q8 = onebit::hf2gguf::space_refusal(8ull << 30, 1ull << 30, "q8_0");
        check(why_q8.find("already the q8_0 plan") != std::string::npos && why_q8.find("q4_1") != std::string::npos,
              "the q8_0 refusal points at the smaller plans, not at itself", why_q8);
        // q8_0 is larger than q4_1/mxfp4, so advising it there points the wrong way
        for (const char* packed : {"q4_1", "mxfp4"}) {
            const std::string why_packed = onebit::hf2gguf::space_refusal(8ull << 30, 1ull << 30, packed);
            check(why_packed.find("already the smallest plan") != std::string::npos &&
                      why_packed.find("--quant q8_0") == std::string::npos,
                  std::string("the ") + packed + " refusal does not advise q8_0", why_packed);
        }
        // nothing sweeps <out>.tmp.<pid>, so a refusal that is short by less than those leftovers must say so
        check(onebit::hf2gguf::space_refusal(101, 100, "none", 0).find(".tmp.") == std::string::npos,
              "a refusal without leftovers says nothing about them");
        const std::string why_stale = onebit::hf2gguf::space_refusal(101, 100, "none", 40ull << 30);
        check(why_stale.find("42949672960 bytes sit in *.tmp.*") != std::string::npos,
              "the refusal names what interrupted conversions left", why_stale);
        check(onebit::hf2gguf::space_refusal(100, 100, "none", 40ull << 30).empty(),
              "leftovers do not change a conversion that fits");
    }
    // exact_bytes is the size --quant none writes at the requested dtype (the caller doubles it for f32)
    same(onebit::hf2gguf::quant_auto(1000, 2000), "none", "auto keeps the exact dtype when there is room");
    same(onebit::hf2gguf::quant_auto(1000, 1000), "q8_0", "auto falls back to q8_0 when the exact copy does not fit");
    same(onebit::hf2gguf::quant_auto(1000, 1050), "none", "auto accepts exactly its 5 % margin");
    same(onebit::hf2gguf::quant_auto(1000, 1049), "q8_0", "auto refuses one byte inside the margin");
    same(onebit::hf2gguf::quant_auto(65ull << 30, 70ull << 30), "none", "auto accepts a real checkpoint with room");
    same(onebit::hf2gguf::quant_auto(2000, 1050), "q8_0", "an f32 plan that doubles the checkpoint is sized as f32");

    // the help text names what is actually convertible
    const std::string known = onebit::hf2gguf::known_architectures();
    check(known.find("qwen3") != std::string::npos && known.find("llama") != std::string::npos &&
              known.find("qwen2") != std::string::npos && known.find("gpt2") != std::string::npos,
          "known_architectures names all four", known);
    check(known.find("Qwen3ForCausalLM") != std::string::npos, "known_architectures names the HF spelling", known);

    if (failures != 0) {
        std::printf("\nhf2gguf_map: %d FAIL\n", failures);
        return 1;
    }
    std::printf("\nhf2gguf_map: ok\n");
    return 0;
}
