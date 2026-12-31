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

#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace onebit::hf {

enum class GptqLayout { none, legacy, v2 };

// GPTQModel accepts quantize_config.json, quant_config.json and the nested
// config.json payload. Packed tensors cannot disambiguate z from z-1. Honor
// an explicit layout in any source and refuse contradictions before cache lookup.
inline GptqLayout resolve_gptq(const std::filesystem::path& dir, const nlohmann::json& cfg) {
    using json = nlohmann::json;
    auto read = [&](const char* name) {
        const auto path = dir / name;
        if (!std::filesystem::exists(path)) return json::object();
        std::ifstream f(path);
        return json::parse(f, nullptr, false);
    };
    const auto primary = read("quantize_config.json");
    const auto compat = read("quant_config.json");
    const auto it = cfg.find("quantization_config");
    const json empty = json::object();
    const json& embedded = it == cfg.end() || it->is_null() ? empty : *it;
    const json* sources[] = {&embedded, &primary, &compat};
    bool gptq = false;
    for (const auto* q : sources) {
        // Other families (e.g. compressed-tensors) interpret their own format field.
        if (q->contains("quant_method")) {
            if (q->at("quant_method") == "gptq") gptq = true;
            continue;
        }
        for (const char* key : {"checkpoint_format", "format"})
            if (q->contains(key) && (q->at(key) == "gptq" || q->at(key) == "gptq_v2")) gptq = true;
    }
    if (!gptq) return GptqLayout::none;

    GptqLayout layout = GptqLayout::none;
    for (const auto* q : sources) {
        if (!q->is_object())
            throw std::runtime_error("GPTQ: invalid quantization metadata in config.json, quantize_config.json or quant_config.json");
        if (q->contains("quant_method") && q->at("quant_method") != "gptq")
            throw std::runtime_error("GPTQ: conflicting quant_method declarations");
        if (q->contains("bits") && q->at("bits") != 4)
            throw std::runtime_error("GPTQ requires 4-bit packed weights in this converter");
        for (const char* key : {"checkpoint_format", "format"}) {
            const auto field = q->find(key);
            if (field == q->end()) continue;
            if (*field != "gptq" && *field != "gptq_v2")
                throw std::runtime_error("unsupported GPTQ checkpoint format " + field->dump() + " (expected gptq or gptq_v2)");
            const auto declared = *field == "gptq_v2" ? GptqLayout::v2 : GptqLayout::legacy;
            if (layout != GptqLayout::none && layout != declared)
                throw std::runtime_error("GPTQ: conflicting checkpoint_format or format declarations");
            layout = declared;
        }
    }
    return layout == GptqLayout::none ? GptqLayout::legacy : layout;
}

}  // namespace onebit::hf
