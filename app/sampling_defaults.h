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
// registry/sampling-defaults.json is the authors' recommended sampling defaults per model
// family/mode (generation_config.json / model card), compiled into the binary. serve applies
// them only to fields the request omits; an explicit request field always wins, and a request
// naming temperature <= 0 is left greedy (the existing temperature-0 top_k=1 short-circuit).
#pragma once

#include "gguf_meta.h"
#include "sampling_defaults_default.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace onebit {

inline std::string sampling_normalize(const std::string& s) {
    std::string out;
    bool sep = false;
    for (unsigned char c : s) {
        if (std::isalnum(c)) {
            if (sep && !out.empty()) out.push_back('-');
            sep = false;
            out.push_back(static_cast<char>(std::tolower(c)));
        } else {
            sep = true;
        }
    }
    while (!out.empty() && out.back() == '-') out.pop_back();
    return out;
}

struct SamplingFacts {
    std::string architecture;
    std::vector<std::string> names;  // normalized alias / file / GGUF general.name / basename
};

struct SamplingValues {
    std::optional<double> temperature, top_p, min_p, presence_penalty, frequency_penalty, repeat_penalty;
    std::optional<long long> top_k;

    bool empty() const {
        return !temperature && !top_p && !top_k && !min_p && !presence_penalty && !frequency_penalty && !repeat_penalty;
    }

    void append_summary(std::ostringstream& os) const {
        auto add = [&](const char* k, const std::optional<double>& v) {
            if (!v) return;
            if (!os.str().empty()) os << " ";
            os << k << "=" << *v;
        };
        if (top_k) {
            if (!os.str().empty()) os << " ";
            os << "top_k=" << *top_k;
        }
        add("temperature", temperature);
        add("top_p", top_p);
        add("min_p", min_p);
        add("presence_penalty", presence_penalty);
        add("frequency_penalty", frequency_penalty);
        add("repeat_penalty", repeat_penalty);
    }
};

struct SamplingRule {
    std::string id, source;
    std::vector<std::string> patterns;       // normalized, matched at '-' boundaries
    std::vector<std::string> architectures;  // exact lower-cased general.architecture fallback
    SamplingValues sampling;                 // authors' default mode (thinking where applicable)
    std::optional<SamplingValues> non_thinking;

    std::string summary() const {
        std::ostringstream os;
        sampling.append_summary(os);
        if (non_thinking) {
            os << " | non_thinking: ";
            non_thinking->append_summary(os);
        }
        return os.str();
    }
};

struct SamplingDefaults {
    std::vector<SamplingRule> models;

    static bool parse_values(const nlohmann::json& j, const std::string& id, const char* key, SamplingValues& out,
                             std::string& err) {
        try {
            if (!j.is_object()) throw std::runtime_error(std::string(key) + " is not an object");
            for (const auto& [sk, sv] : j.items()) {
                const bool is_num = sv.is_number() && !sv.is_boolean();
                if (sk == "temperature") {
                    if (!is_num || sv.get<double>() < 0.0) throw std::runtime_error("bad temperature");
                    out.temperature = sv.get<double>();
                } else if (sk == "top_p") {
                    if (!is_num || !(sv.get<double>() > 0.0 && sv.get<double>() <= 1.0)) throw std::runtime_error("bad top_p");
                    out.top_p = sv.get<double>();
                } else if (sk == "min_p") {
                    if (!is_num || sv.get<double>() < 0.0 || sv.get<double>() > 1.0) throw std::runtime_error("bad min_p");
                    out.min_p = sv.get<double>();
                } else if (sk == "top_k") {
                    if (!sv.is_number_integer() || sv.is_boolean() || sv.get<long long>() < 0) throw std::runtime_error("bad top_k");
                    out.top_k = sv.get<long long>();
                } else if (sk == "presence_penalty" || sk == "frequency_penalty") {
                    if (!is_num || sv.get<double>() < -2.0 || sv.get<double>() > 2.0)
                        throw std::runtime_error("bad " + sk);
                    (sk == "presence_penalty" ? out.presence_penalty : out.frequency_penalty) = sv.get<double>();
                } else if (sk == "repeat_penalty") {
                    if (!is_num || !(sv.get<double>() > 0.0)) throw std::runtime_error("bad repeat_penalty");
                    out.repeat_penalty = sv.get<double>();
                } else {
                    throw std::runtime_error("unknown sampling key \"" + sk + "\"");
                }
            }
            if (out.empty()) throw std::runtime_error(std::string(key) + " is empty");
        } catch (const std::exception& e) {
            err = "sampling default " + id + ": " + e.what();
            return false;
        }
        return true;
    }

    bool parse(const std::string& text, std::string& err) {
        models.clear();
        try {
            const nlohmann::json doc = nlohmann::json::parse(text);
            if (!doc.is_object() || !doc.contains("models") || !doc["models"].is_array())
                throw std::runtime_error("expected an object with a \"models\" list");
            std::set<std::string> ids;
            for (const auto& m : doc["models"]) {
                if (!m.is_object()) throw std::runtime_error("every sampling default needs an object entry");
                SamplingRule r;
                if (!m.contains("id") || !m["id"].is_string()) throw std::runtime_error("every sampling default needs a string \"id\"");
                r.id = m["id"].get<std::string>();
                if (!ids.insert(r.id).second) throw std::runtime_error("sampling default " + r.id + " is listed twice");
                if (!m.contains("source") || !m["source"].is_string() || m["source"].get<std::string>().empty())
                    throw std::runtime_error("sampling default " + r.id + " has no \"source\"");
                r.source = m["source"].get<std::string>();
                if (!m.contains("match") || !m["match"].is_object())
                    throw std::runtime_error("sampling default " + r.id + ": match is not an object");
                for (const auto& [mk, mv] : m["match"].items()) {
                    auto strings = [&](const char* key) {
                        if (!mv.is_array()) throw std::runtime_error("sampling default " + r.id + ": match." + key + " is not a list");
                        std::vector<std::string> out;
                        for (const auto& v : mv) {
                            if (!v.is_string()) throw std::runtime_error("sampling default " + r.id + ": match." + key + " holds a non-string");
                            out.push_back(v.get<std::string>());
                        }
                        return out;
                    };
                    if (mk == "patterns") {
                        for (const auto& p : strings("patterns")) {
                            const std::string n = sampling_normalize(p);
                            if (n.empty()) throw std::runtime_error("sampling default " + r.id + ": empty match pattern");
                            r.patterns.push_back(n);
                        }
                    } else if (mk == "architectures") {
                        for (const auto& a : strings("architectures")) {
                            std::string l = a;
                            std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return std::tolower(c); });
                            if (!l.empty()) r.architectures.push_back(l);
                        }
                    } else {
                        throw std::runtime_error("sampling default " + r.id + ": unknown match key \"" + mk + "\"");
                    }
                }
                if (r.patterns.empty() && r.architectures.empty())
                    throw std::runtime_error("sampling default " + r.id + ": match has neither patterns nor architectures");
                if (!m.contains("sampling") || !m["sampling"].is_object())
                    throw std::runtime_error("sampling default " + r.id + ": sampling is not an object");
                std::string verr;
                if (!parse_values(m["sampling"], r.id, "sampling", r.sampling, verr)) throw std::runtime_error(verr);
                if (m.contains("non_thinking")) {
                    SamplingValues nt;
                    if (!parse_values(m["non_thinking"], r.id, "non_thinking", nt, verr)) throw std::runtime_error(verr);
                    r.non_thinking = std::move(nt);
                }
                models.push_back(std::move(r));
            }
        } catch (const std::exception& e) {
            err = e.what();
            models.clear();
            return false;
        }
        return true;
    }

    static bool boundary_match(const std::string& hay, const std::string& needle) {
        size_t pos = 0;
        while ((pos = hay.find(needle, pos)) != std::string::npos) {
            const bool left = pos == 0 || hay[pos - 1] == '-';
            const size_t end = pos + needle.size();
            const bool right = end == hay.size() || hay[end] == '-';
            if (left && right) return true;
            ++pos;
        }
        return false;
    }

    const SamplingRule* find(const SamplingFacts& facts) const {
        const SamplingRule* best = nullptr;
        size_t best_len = 0;
        for (const auto& r : models) {
            for (const auto& p : r.patterns) {
                for (const auto& n : facts.names) {
                    if (boundary_match(n, p) && (best == nullptr || p.size() > best_len)) {
                        best = &r;
                        best_len = p.size();
                    }
                }
            }
        }
        if (best) return best;
        for (const auto& r : models)
            if (std::find(r.architectures.begin(), r.architectures.end(), facts.architecture) != r.architectures.end())
                return &r;
        return nullptr;
    }
};

inline SamplingFacts sampling_facts(const std::string& model, const std::string& alias) {
    SamplingFacts f;
    auto add = [&](const std::string& raw) {
        const std::string n = sampling_normalize(raw);
        if (!n.empty() && std::find(f.names.begin(), f.names.end(), n) == f.names.end()) f.names.push_back(n);
    };
    add(alias);
    const std::filesystem::path p(model);
    add(p.filename().string());
    add(p.stem().string());
    add(p.parent_path().filename().string());
    if (p.extension() == ".gguf") {
        f.architecture = gguf_architecture(model);
        add(gguf_string_meta(model, "general.name"));
        add(gguf_string_meta(model, "general.basename"));
    }
    return f;
}

// Does the request select the authors' non-thinking mode? The Qwen templates read
// chat_template_kwargs.enable_thinking (llama-server also accepts top-level enable_thinking in
// some clients), and Qwen4 documents enable_thinking=false == reasoning_effort="off".
template <typename Json>
inline bool request_non_thinking(const Json& body) {
    if (!body.is_object()) return false;
    const Json* kw = nullptr;
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object())
        kw = &body["chat_template_kwargs"];
    auto bool_key = [&](const char* k) -> std::optional<bool> {
        if (kw && kw->contains(k) && (*kw)[k].is_boolean()) return (*kw)[k].template get<bool>();
        if (body.contains(k) && body[k].is_boolean()) return body[k].template get<bool>();
        return std::nullopt;
    };
    if (const auto e = bool_key("enable_thinking")) return !*e;
    auto effort_key = [&]() -> std::string {
        if (kw && kw->contains("reasoning_effort") && (*kw)["reasoning_effort"].is_string())
            return (*kw)["reasoning_effort"].template get<std::string>();
        if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string())
            return body["reasoning_effort"].template get<std::string>();
        return std::string();
    };
    return effort_key() == "off";
}

template <typename Json>
inline const SamplingValues& effective_sampling_values(const Json& body, const SamplingRule& rule) {
    if (rule.non_thinking && request_non_thinking(body)) return *rule.non_thinking;
    return rule.sampling;
}

// Apply the rule to a JSON request body for fields the request omits. An explicit temperature <= 0
// means the caller asked for greedy: leave the whole body alone so serve's top_k=1 short-circuit and
// the caller's own fields stand. Returns true when any field was added.
template <typename Json>
inline bool apply_sampling_defaults(Json& body, const SamplingRule& rule) {
    if (!body.is_object()) return false;
    if (body.contains("temperature") && body["temperature"].is_number() &&
        body["temperature"].template get<double>() <= 0.0)
        return false;
    const SamplingValues& v = effective_sampling_values(body, rule);
    bool changed = false;
    if (v.temperature && !body.contains("temperature")) {
        body["temperature"] = *v.temperature;
        changed = true;
    }
    if (v.top_p && !body.contains("top_p")) {
        body["top_p"] = *v.top_p;
        changed = true;
    }
    if (v.top_k && !body.contains("top_k")) {
        body["top_k"] = *v.top_k;
        changed = true;
    }
    if (v.min_p && !body.contains("min_p")) {
        body["min_p"] = *v.min_p;
        changed = true;
    }
    if (v.presence_penalty && !body.contains("presence_penalty")) {
        body["presence_penalty"] = *v.presence_penalty;
        changed = true;
    }
    if (v.frequency_penalty && !body.contains("frequency_penalty")) {
        body["frequency_penalty"] = *v.frequency_penalty;
        changed = true;
    }
    if (v.repeat_penalty && !body.contains("repeat_penalty")) {
        body["repeat_penalty"] = *v.repeat_penalty;
        changed = true;
    }
    return changed;
}

inline bool apply_sampling_defaults_to_body(std::string& body_text, const SamplingRule& rule) {
    // ordered_json, not json: nlohmann::json is a std::map, so a parse/dump round trip would
    // reorder the caller's request keys and change a template's tojson output.
    nlohmann::ordered_json body = nlohmann::ordered_json::parse(body_text, nullptr, /*allow_exceptions=*/false);
    if (body.is_discarded() || !body.is_object()) return false;
    if (!apply_sampling_defaults(body, rule)) return false;
    body_text = body.dump();
    return true;
}

inline const char* default_sampling_defaults_json() { return kDefaultSamplingDefaultsJson; }

}  // namespace onebit
