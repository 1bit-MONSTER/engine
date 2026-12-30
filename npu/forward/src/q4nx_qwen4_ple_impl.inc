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
// Included after q4nx_qwen4_hc_impl.inc for hc_decode_f32.
#include "q4nx_qwen4_ple.h"
#include <fstream>
#include <nlohmann/json.hpp>
#include <unordered_map>

namespace {
struct Qwen4Ple {
    std::vector<float> table; // BF16 backing after conversion; borrow mapped F32 directly
    std::vector<q4nx::PleState> streams;
};

auto& qwen4_ple_cache() {
    static std::unordered_map<const Q4nxNpuForward*, Qwen4Ple> by_object;
    return by_object;
}
} // namespace

bool Q4nxNpuForward::load_ple_weights() {
    auto& cache = qwen4_ple_cache();
    cache.erase(this);
    if (!sem_.qwen4 || sem_.ple_layer < 0 || !sem_.ple_ngram_size) return true;

    // qwen4exp_to_q4nx copies the already zero-based GGUF layer number.
    const std::string prefix = "model.layers." + std::to_string(sem_.ple_layer) + ".ple.";
    auto* table = model_tensor_by_name(mw_, "model.per_layer_token_embd.weight");
    if (!table) table = model_tensor_by_name(mw_, "per_layer_token_embd.weight");
    if (!table) table = model_tensor_by_name(mw_, (prefix + "ngram_embedding.weight").c_str());
    if (!table) {
        err_ = "Qwen4: missing model.per_layer_token_embd.weight (PLE sidecar unsupported)";
        return false;
    }

    q4nx::PleState base;
    base.H = c_.H;
    base.ngram = sem_.ple_ngram_size;
    base.heads = sem_.ple_heads_per_ngram;
    base.conv_k = sem_.ple_conv_kernel;
    base.embed_dim = sem_.ple_embed_dim;
    base.eps = sem_.eps;
    if (hc_ <= 0 || sem_.ple_layer >= (int)c_.NL || base.H <= 0 || base.conv_k <= 0 ||
        base.ngram < 2 || base.ngram > 8 || base.heads < 1 || base.heads > 64 / (base.ngram - 1) ||
        base.embed_dim <= 0 || base.embed_dim % ((base.ngram - 1) * base.heads) || !(base.eps > 0)) {
        err_ = "Qwen4: invalid PLE configuration";
        return false;
    }
    const size_t heads = static_cast<size_t>(base.ngram - 1) * base.heads;
    const size_t H = base.H, E = base.embed_dim;

    // These GGUF metadata arrays are not in Q4nxSemantic. Never round the
    // 64-bit multipliers through float or infer head ranges from a vocab base.
    try {
        std::ifstream file(cfg_path_);
        const auto root = nlohmann::json::parse(file);
        const auto& cfg = root.contains("text_config") ? root.at("text_config") : root;
        auto metadata = [&](const std::string& key) -> const nlohmann::json& {
            if (cfg.contains("qwen4exp.ple." + key)) return cfg.at("qwen4exp.ple." + key);
            if (cfg.contains("ple." + key)) return cfg.at("ple." + key);
            if (key == "eos_token_id" && !cfg.contains("ple_eos_token_id")) return cfg.at(key);
            return cfg.at("ple_" + key);
        };
        const auto& eos = metadata("eos_token_id");
        base.eos_token_id = (eos.is_array() ? eos.at(eos.size() - 1) : eos).get<int>();
        auto constants = [&](const char* key, const char* tensor, size_t count, auto& dst) {
            const auto name = prefix + "ple_embedding." + tensor;
            auto* d = model_tensor_by_name(mw_, name.c_str());
            if (!d) {
                metadata(key).get_to(dst);
                return;
            }
            const auto* bytes = (const uint8_t*)model_tensor_data(mw_, d);
            if (!bytes || strcmp(d->dtype, "I64") || d->data_size != count * 8)
                throw std::invalid_argument(name);
            for (size_t i = 0; i < count; ++i) {
                uint64_t value;
                memcpy(&value, bytes + i * 8, 8);
                if (sizeof(dst[0]) == 4 && value > INT32_MAX) throw std::invalid_argument(name);
                dst.push_back(value);
            }
        };
        constants("layer_multipliers", "layer_multipliers", base.ngram, base.layer_multipliers);
        constants("head_offsets", "ngram_heads_offsets", heads, base.head_offsets);
        constants("head_vocab_sizes", "ngram_heads_vocab_sizes", heads, base.head_vocab_sizes);
    } catch (const std::exception& e) {
        err_ = std::string("Qwen4: missing or invalid PLE hash metadata: ") + e.what();
        return false;
    }
    if (base.layer_multipliers.size() != (size_t)base.ngram ||
        base.head_offsets.size() != heads || base.head_vocab_sizes.size() != heads) {
        err_ = "Qwen4: incorrect PLE hash array lengths";
        return false;
    }
    size_t rows = 0;
    for (size_t i = 0; i < heads; ++i) {
        const size_t end = (size_t)base.head_offsets[i] + base.head_vocab_sizes[i];
        if (!base.head_vocab_sizes[i] || end > INT32_MAX) {
            err_ = "Qwen4: invalid PLE head range";
            return false;
        }
        rows = std::max(rows, end);
    }

    Qwen4Ple loaded;
    const size_t width = E / heads;
    const float* data = nullptr;
    const uint8_t* q8 = nullptr;
    if (!strcmp(table->dtype, "F32") && table->data_size / 4 / width >= rows)
        data = (const float*)model_tensor_data(mw_, table);
    if (!strcmp(table->dtype, "BF16") && table->data_size / 2 / width >= rows &&
        hc_decode_f32(mw_, table, rows * width, loaded.table))
        data = loaded.table.data();
    // Q8_0 rows: 34 bytes per 32 elements, width=128 -> 4 blocks = 136 bytes per row.  The
    // table is borrowed straight from the mmapped container (21.7 GB for the 160M-row table);
    // a float copy would be 82 GB.  Rows are dequantised on demand in ple_table_row.
    if (!strcmp(table->dtype, "I8") && width % 32 == 0 && table->data_size / (width / 32 * 34) >= rows)
        q8 = (const uint8_t*)model_tensor_data(mw_, table);
    if (!data && !q8) {
        err_ = "Qwen4: invalid or short F32/BF16/Q8_0 model.per_layer_token_embd.weight";
        return false;
    }
    base.tables = {data};
    base.table_q8 = q8;
    base.table_rows = rows;
    loaded.streams.assign(hc_, base);

    // The GGUF norms already include +1. Only the value projection is broadcast.
    using State = q4nx::PleState;
    auto read = [&](const char* suffix, std::vector<float> State::*field, size_t n, bool shared = false,
                    int cols = 0) {
        const std::string name = prefix + suffix;
        auto* d = model_tensor_by_name(mw_, (name + ".weight").c_str());
        if (!d) d = model_tensor_by_name(mw_, name.c_str());
        std::vector<float> all;
        const size_t total = shared ? n : hc_ * n;
        const int rows = (cols && total % (size_t)cols == 0) ? (int)(total / (size_t)cols) : 0;
        if (!d || !hc_decode_f32(mw_, d, total, all, rows, cols)) {
            err_ = "Qwen4: missing or invalid PLE tensor " + name + ".weight";
            return false;
        }
        for (int s = 0; s < hc_; ++s) {
            auto first = all.begin() + (shared ? 0 : s * n);
            (loaded.streams[s].*field).assign(first, first + n);
        }
        return true;
    };
    if (!read("key_proj", &State::key_w, H * E, false, (int)E) ||
        !read("value_proj", &State::proj_w, H * E, true, (int)E) ||
        !read("norm_key", &State::norm_key_w, H) ||
        !read("norm_query", &State::norm_query_w, H) ||
        !read("norm_conv", &State::norm_w, H) ||
        !read("conv1d", &State::conv_w, H * base.conv_k)) return false;
    cache.emplace(this, std::move(loaded));
    return true;
}

bool Q4nxNpuForward::ple_add(int l, int token, int pos, std::vector<float>& res) {
    if (!sem_.qwen4 || !sem_.ple_ngram_size || l != sem_.ple_layer) return true;
    auto& cache = qwen4_ple_cache();
    auto it = cache.find(this);
    const size_t H = c_.H;
    if (it == cache.end() || it->second.streams.size() != (size_t)hc_ || res.size() < hc_ * H) {
        err_ = "Qwen4: PLE weights not loaded or short HC residual";
        return false;
    }
    std::vector<float> out(H);
    last_ple_gate_.assign((size_t)hc_, 0.0f);
    for (int s = 0; s < hc_; ++s) {
        auto& state = it->second.streams[s];
        float* hidden = res.data() + s * H;
        state.hidden = hidden;
        try {
            q4nx::ple_step(state, nullptr, 0, token, pos, out.data(), &last_ple_gate_[(size_t)s]);
            // pos 0 resets both histories
        } catch (const std::invalid_argument& e) {
            state.hidden = nullptr;
            err_ = e.what();
            return false;
        }
        state.hidden = nullptr;
        for (size_t h = 0; h < H; ++h) hidden[h] += out[h];
    }
    return true;
}
