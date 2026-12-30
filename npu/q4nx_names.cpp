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
// engine#3848 item 3, step 3a: the GGUF -> Q4NX name map, twin of tools/gguf_to_q4nx.py.
//
// The tables below are that file's LAYER/TOP/MOE verbatim (same keys, same targets, same order does
// not matter). Keep them in one place and in one shape: if a key is missing here, a real model's
// tensor becomes "no Q4NX name for ..." at repack time, which is the failure the golden's refusal
// arms exist to make loud rather than silent.
#include "q4nx_names.h"

#include <string>
#include <string_view>
#include <utility>

namespace q4nx {
namespace {

// blk.N.<part> -> model.layers.N.<this>
constexpr std::pair<std::string_view, std::string_view> kLayer[] = {
    {"attn_norm", "input_layernorm"},        {"ffn_norm", "post_attention_layernorm"},
    {"attn_q_norm", "self_attn.q_norm"},     {"attn_k_norm", "self_attn.k_norm"},
    {"attn_q", "self_attn.q_proj"},          {"attn_k", "self_attn.k_proj"},
    {"attn_v", "self_attn.v_proj"},          {"attn_output", "self_attn.o_proj"},
    {"ffn_gate", "mlp.gate_proj"},           {"ffn_up", "mlp.up_proj"},
    {"ffn_down", "mlp.down_proj"},
    // MoE block parts (Qwen3MoE): the router is a plain linear on the hidden state, _exps are the
    // routed expert stacks, _shexp is a shared expert.
    {"ffn_gate_inp", "mlp.gate"},            {"ffn_gate_inp_shexp", "mlp.shared_expert_gate"},
    {"ffn_gate_exps", "mlp.experts.gate_proj"}, {"ffn_up_exps", "mlp.experts.up_proj"},
    {"ffn_down_exps", "mlp.experts.down_proj"}, {"ffn_gate_shexp", "mlp.shared_expert.gate_proj"},
    {"ffn_up_shexp", "mlp.shared_expert.up_proj"}, {"ffn_down_shexp", "mlp.shared_expert.down_proj"},
    // qwen4exp (Qwen4 / Qwen3.8-Flash-Next). Hyper-connection mixers: one mixer per sub-layer, its
    // down and inject halves already merged in the container (`hc_*_down_inject`). The names are
    // this tree's own Q4NX spelling (docs/qwen4exp-architecture.md §9); the forward reads them
    // through the same name map, so they only have to agree with the packer.
    {"hc_attn_norm", "attn_hyper_connection.hc_norm"},
    {"hc_attn_up", "attn_hyper_connection.input_mix_weight_up"},
    {"hc_attn_down_inject", "attn_hyper_connection.input_mix_weight_down"},
    {"hc_ffn_norm", "mlp_hyper_connection.hc_norm"},
    {"hc_ffn_up", "mlp_hyper_connection.input_mix_weight_up"},
    {"hc_ffn_down_inject", "mlp_hyper_connection.input_mix_weight_down"},
    // GDN linear-attention layers (qwen4exp merges q|k|v|gate and beta|alpha in the container)
    {"attn_qkv_gate", "linear_attn.qkv_gate_proj"},
    {"ssm_conv1d", "linear_attn.ssm_conv1d"},
    {"ssm_out", "linear_attn.ssm_out_proj"},
    {"ssm_beta_alpha", "linear_attn.ssm_beta_alpha_proj"},
    {"ssm_norm", "linear_attn.ssm_norm"},
    // PLE n-gram hash embedding (one layer: blk.2 in the 35B-A3B)
    {"ple_key", "ple.key_proj"}, {"ple_value", "ple.value_proj"},
    {"ple_norm_key", "ple.norm_key"}, {"ple_norm_query", "ple.norm_query"},
    {"ple_norm_conv", "ple.norm_conv"}, {"ple_conv1d", "ple.conv1d"},
    // ssm_a / ssm_dt (the suffix-less and .bias names alike) are deliberately NOT named here:
    // a base with a dot is two parts in `base.split(".", 2)`, refused by the converter (the golden
    // carries `blk.0.ssm_a` as a refusal); qwen35_to_q4nx.py packs those two by their own rule.
    // QSA (block-sparse attention) indexer on the full-attention layers, and the MTP block's
    // nextn.* parts (the block lives at blk.<n_layer>).
    {"indexer.q_proj", "self_attn.indexer.q_proj"},
    {"indexer.k_proj", "self_attn.indexer.k_proj"},
    {"indexer.q_norm", "self_attn.indexer.q_norm"},
    {"indexer.k_norm", "self_attn.indexer.k_norm"},
    {"nextn.eh_proj", "nextn.eh_proj"},
    {"nextn.enorm", "nextn.enorm"},
    {"nextn.hnorm", "nextn.hnorm"},
    {"nextn.hc_head_norm", "nextn.hc_head.hc_norm"},
    {"nextn.hc_head_down", "nextn.hc_head.input_mix_weight_down"},
    {"nextn.hc_head_up", "nextn.hc_head.input_mix_weight_up"},
};

// <base>.<suffix> -> <this>.<suffix>
constexpr std::pair<std::string_view, std::string_view> kTop[] = {
    {"token_embd", "model.embed_tokens"},
    {"output_norm", "model.norm"},
    {"output", "lm_head"},
    {"output_hc_norm", "model.output_hyper_connection.hc_norm"},
    {"output_hc_down", "model.output_hyper_connection.input_mix_weight_down"},
    {"output_hc_up", "model.output_hyper_connection.input_mix_weight_up"},
    {"per_layer_token_embd", "model.per_layer_token_embd"},
};

constexpr std::string_view kNoName = "no Q4NX name for ";

std::string_view lookup(const std::pair<std::string_view, std::string_view> * table, size_t n,
                        std::string_view key, bool & found) {
    for (size_t i = 0; i < n; ++i) {
        if (table[i].first == key) {
            found = true;
            return table[i].second;
        }
    }
    found = false;
    return {};
}

// `str.rpartition(".")`: everything before the last dot, and everything after it. No dot means base
// is empty and the whole string is the suffix -- which is what the Python does, so `token_embd`
// alone has base "" and is refused rather than silently resolving as a top-level name.
void rpartition(std::string_view s, std::string_view & base, std::string_view & suffix) {
    const size_t dot = s.rfind('.');
    if (dot == std::string_view::npos) {
        base   = std::string_view();
        suffix = s;
        return;
    }
    base   = s.substr(0, dot);
    suffix = s.substr(dot + 1);
}

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

}  // namespace

bool hf_name(const std::string & gguf_name, std::string & out, std::string & err) {
    std::string_view base, suffix;
    rpartition(gguf_name, base, suffix);

    if (starts_with(base, "blk.")) {
        // base.split(".", 2): ["blk", N, part] -- and `blk.N.ssm_a` gives base `blk.N`, only two
        // parts, so an unnamed tensor is refused here rather than producing `model.layers.N.`.
        std::string_view rest = base.substr(4);  // past "blk."
        const size_t dot = rest.find('.');
        if (dot == std::string_view::npos) {
            err = std::string(kNoName) + gguf_name;
            return false;
        }
        std::string_view index = rest.substr(0, dot);
        // `blk.N.ssm_a` (no suffix) and `blk.N.ssm_dt.bias` reach here as base `blk.N.ssm_a` and
        // `blk.N.ssm_dt` -- two parts again, so the part is empty and the name is refused, exactly
        // as the Python's `base.split(".", 2)` (len < 3) does.
        if (index.find('.') != std::string_view::npos) {
            err = std::string(kNoName) + gguf_name;
            return false;
        }
        std::string_view part  = rest.substr(dot + 1);
        // A part that itself carries dots (`attn_q.weight.extra` reaches here as part
        // `attn_q.weight`) can never match a table key, so one lookup covers that refusal too.
        bool found = false;
        const std::string_view target = lookup(kLayer, sizeof(kLayer) / sizeof(kLayer[0]), part, found);
        if (!found) {
            err = std::string(kNoName) + gguf_name;
            return false;
        }
        out = "model.layers.";
        out.append(index).append(".").append(target).append(".").append(suffix);
        return true;
    }

    bool found = false;
    const std::string_view target = lookup(kTop, sizeof(kTop) / sizeof(kTop[0]), base, found);
    if (!found) {
        err = std::string(kNoName) + gguf_name;
        return false;
    }
    out.assign(target);
    out.append(".").append(suffix);
    return true;
}

std::string part_of(const std::string & gguf_name) {
    std::string_view base, suffix;
    rpartition(gguf_name, base, suffix);
    if (!starts_with(base, "blk.")) {
        return {};
    }
    // base.split(".", 2)[2]
    std::string_view rest = base.substr(4);
    const size_t dot = rest.find('.');
    if (dot == std::string_view::npos) {
        return {};
    }
    return std::string(rest.substr(dot + 1));
}

bool is_router(const std::string & part) {
    return part == "ffn_gate_inp" || part == "ffn_gate_inp_shexp";
}

}  // namespace q4nx
