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
#include "q4nx_config.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <nlohmann/json.hpp>

#include "gguf_kv.h"

namespace onebit {
namespace npu {
namespace {

// `float(f'{x:.7g}')` -- the converter narrows rms_norm_eps through 7 significant digits before it
// writes it, and the resulting double is what json.dump renders. An f32 read straight into a double
// gives 9.999999974752427e-07 instead of 1e-06, so the rounding step is part of the format.
double seven_g(float x) {
    char b[32];
    snprintf(b, sizeof b, "%.7g", (double)x);
    return strtod(b, nullptr);
}

bool ends_with(const std::string& s, const char* suf) {
    const size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

}  // namespace

Q4nxConfig q4nx_config_from_gguf(const std::string& path, const Q4nxConfigOptions& opt) {
    Q4nxConfig out;

    GgufHeader h;
    if (!gguf_read_header(path, &h)) {
        out.concern = "cannot read the GGUF header at " + path;
        return out;
    }

    // `refuse_unsupported_rope` -- before anything is written, and for every declared type.
    const std::string arch = h.get_str("general.architecture");
    const std::string scaling = h.get_str(arch + ".rope.scaling.type");
    if (!scaling.empty() && scaling != "none" && scaling != "default") {
        out.concern = arch + ".rope.scaling.type is " + scaling +
                      ": this converter has no RoPE scaling rule, so the container would be served plain RoPE and "
                      "reply wrongly past the model's original window (engine#1087)";
        return out;
    }

    const char* hf_arch = nullptr;
    bool moe = false;
    if (arch == "qwen3") {
        hf_arch = "Qwen3ForCausalLM";
    } else if (arch == "qwen2") {
        hf_arch = "Qwen2ForCausalLM";
    } else if (arch == "qwen3moe") {
        hf_arch = "Qwen3MoeForCausalLM";
        moe = true;
    } else {
        out.concern = "architecture " + arch + ": only qwen3, qwen2 and qwen3moe are supported";
        return out;
    }

    const std::string pre = arch + ".";
    int64_t hidden = 0, heads = 0, blocks = 0, ff = 0, ctx = 0;
    if (!h.get_int(pre + "embedding_length", &hidden) || !h.get_int(pre + "attention.head_count", &heads) ||
        !h.get_int(pre + "block_count", &blocks) || !h.get_int(pre + "context_length", &ctx)) {
        out.concern =
            "the GGUF is missing one of " + pre + "{embedding_length,attention.head_count,block_count,context_length}";
        return out;
    }
    // A MoE layer's FFN is the routed expert; the dense feed_forward_length is unused.
    const std::string ff_key = moe ? pre + "expert_feed_forward_length" : pre + "feed_forward_length";
    if (!h.get_int(ff_key, &ff)) {
        out.concern = "the GGUF is missing " + ff_key;
        return out;
    }
    int64_t kv_heads = heads, head_dim = hidden / heads;
    h.get_int(pre + "attention.head_count_kv", &kv_heads);
    h.get_int(pre + "attention.key_length", &head_dim);

    // `tied = not any(t.name == "output.weight" ...)`: the tensor table decides, not a metadata flag.
    bool tied = true, has_bias = false;
    int64_t vocab = 0;
    for (const GgufTensorInfo& t : h.tensors) {
        if (t.name == "output.weight") tied = false;
        if (ends_with(t.name, "attn_q.bias") || ends_with(t.name, "attn_k.bias") || ends_with(t.name, "attn_v.bias"))
            has_bias = true;
    }
    if (const GgufTensorInfo* embd = h.tensor("token_embd.weight"); embd && embd->dims.size() >= 2)
        vocab = (int64_t)embd->dims[1];  // the converter takes it from the embedding's row count

    // Insertion order is the file's order -- json.dump preserves the dict's, and a diff of two
    // config.json files should be a diff of values, not of key order.
    nlohmann::ordered_json c;
    c["architectures"] = nlohmann::ordered_json::array({hf_arch});
    c["model_type"] = arch;
    c["hidden_size"] = hidden;
    c["intermediate_size"] = ff;
    c["num_hidden_layers"] = blocks;
    c["num_attention_heads"] = heads;
    c["num_key_value_heads"] = kv_heads;
    c["head_dim"] = head_dim;
    c["max_position_embeddings"] = ctx;
    double eps = 0.0, theta = 0.0;
    // The GGUF stores eps as f32; the converter rounds it to 7 significant digits, so this does too.
    if (h.get_float(pre + "attention.layer_norm_rms_epsilon", &eps)) c["rms_norm_eps"] = seven_g((float)eps);
    if (h.get_float(pre + "rope.freq_base", &theta)) c["rope_theta"] = theta;
    c["vocab_size"] = vocab;
    int64_t bos = 0, eos = 0;
    if (h.get_int("tokenizer.ggml.bos_token_id", &bos)) c["bos_token_id"] = bos;
    if (h.get_int("tokenizer.ggml.eos_token_id", &eos)) c["eos_token_id"] = eos;
    c["tie_word_embeddings"] = tied;
    c["torch_dtype"] = "bfloat16";
    c["hidden_act"] = "silu";
    c["q4nx_source"] = nlohmann::ordered_json{{"converter", opt.converter}};

    // The tokenizer's add_bos/add_eos flags are part of the prompt, not decoration: forward_serve
    // defaults add_bos_token to 0 when the key is absent, and a checkpoint that sets it true was
    // then served a prompt with no BOS (the Zyphra/ZR1-1.5B measurement in the converter).
    bool flag = false;
    if (h.get_bool("tokenizer.ggml.add_bos_token", &flag)) c["add_bos_token"] = flag;
    if (h.get_bool("tokenizer.ggml.add_eos_token", &flag)) c["add_eos_token"] = flag;

    if (arch == "qwen2") {
        // qwen2 differs in exactly two attention ways: no per-head q/k RMSNorm, and q/k/v bias.
        c["attention_bias"] = has_bias;
        c["qk_norm"] = false;
    }
    if (moe) {
        int64_t n_exp = 0, n_used = 0, shared = 0;
        c["moe_intermediate_size"] = ff;
        if (h.get_int(pre + "expert_count", &n_exp)) c["num_experts"] = n_exp;
        if (h.get_int(pre + "expert_used_count", &n_used)) c["num_experts_per_tok"] = n_used;
        c["norm_topk_prob"] = true;  // Qwen3MoE renormalises the top-k weights (llama.cpp too)
        if (h.get_int(pre + "expert_shared_feed_forward_length", &shared) && shared)
            c["shared_expert_intermediate_size"] = shared;
    }

    // The two keys pack() adds after config(): the source file's name, and the artifact's layout.
    c["q4nx_source"]["gguf"] = path.substr(path.find_last_of('/') + 1);
    c["q4nx_weight_layout"] = opt.weight_layout;

    out.json = c.dump(2) + "\n";
    out.ok = true;
    return out;
}

}  // namespace npu
}  // namespace onebit
