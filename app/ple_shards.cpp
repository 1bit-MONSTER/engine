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

#include "ple_shards.h"

#include "gguf_meta.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>

namespace onebit {
namespace fs = std::filesystem;

void ple_split(const std::string& value, std::vector<std::string>& out) {
    std::string cur;
    for (const char c : value) {
        if (c == ',') {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(cur);
}

std::vector<std::string> PleShardPlan::argv() const {
    if (attach.empty()) return {};
    std::string csv;
    for (const auto& p : attach) csv += (csv.empty() ? "" : ",") + p;
    return {"--ple", csv};
}

namespace {

// A candidate the model does not already carry: the same file named twice is llama-server's error.
bool same_file(const std::string& a, const std::string& b) {
    std::error_code ec;
    const bool ea = fs::exists(a, ec) && !ec;
    const bool eb = fs::exists(b, ec) && !ec;
    if (ea && eb) {
        std::error_code ec2;
        const bool eq = fs::equivalent(a, b, ec2) && !ec2;
        if (eq) return true;
    }
    return fs::path(a).lexically_normal() == fs::path(b).lexically_normal();
}

}  // namespace

namespace {

// "Qwen3.8-Flash-Next-UD-Q4_K_XL-Q4_0.gguf" -> "Qwen3.8-Flash-Next"; "-PLE-", a quant tail or a split suffix ends
// the stem. Two files that agree on this share a model, not just a prefix.
std::string name_stem(const std::string& file) {
    std::string n = file;
    const auto dot = n.rfind(".gguf");
    if (dot != std::string::npos) n.resize(dot);
    const auto ple = n.find("-PLE-");
    if (ple != std::string::npos) n.resize(ple);
    // a quant or split tail: "-UD-Q4_K_XL", "-Q4_0", "-IQ4_NL", "-Q8_0", "-00001-of-00002"
    static const char* tails[] = {"-UD-", "-Q", "-IQ", "-F16", "-BF16", "-0000", "-MTP", "-DFlash2", "-1bit"};
    std::string best = n;
    for (const char* t : tails) {
        const auto p = n.find(t);
        if (p != std::string::npos && p < best.size()) best = n.substr(0, p);
    }
    return best;
}

// Two files whose names agree once the "-00001-of-00004" suffix is cut are shards of one model: llama.cpp loads
// every shard from the -m name alone.
bool same_split(const std::string& a, const std::string& b) {
    const auto cut = [](std::string n) {
        const auto at = n.find("-of-");
        if (at == std::string::npos) return n;
        const auto dash = n.rfind('-', at == 0 ? 0 : at - 1);
        return dash == std::string::npos ? n : n.substr(0, dash);
    };
    return cut(a) == cut(b);
}

// Does this file carry the per-layer-embedding table itself? Real shards name it with NO arch prefix -- only
// metadata KEYS carry one (PaoAI's `-PaoAI-PLE-Q8_0.gguf` holds exactly `per_layer_token_embd.weight`) -- so the
// bare name is the question, and it needs no `general.architecture`, which a later shard of a split lacks.
bool holds_ple_table(const std::string& path) { return gguf_has_any_tensor(path, {"per_layer_token_embd.weight"}); }

}  // namespace

PleShardPlan ple_plan(const std::string& model, const std::vector<std::string>& requested, const std::string& dir,
                      bool needs_table) {
    PleShardPlan plan;
    if (!requested.empty()) {
        for (const auto& f : requested) {
            std::error_code ec;
            if (!fs::exists(f, ec) || ec) throw std::runtime_error("--ple/--shard " + f + ": no such file");
            if (same_file(f, model)) continue;  // -m already carries it
            plan.attach.push_back(f);
        }
        if (!plan.attach.empty()) {
            std::string csv;
            for (const auto& f : plan.attach) csv += (csv.empty() ? "" : ",") + f;
            plan.note = "--ple " + csv + ": extra GGUF file(s) named on the command line";
        }
        return plan;
    }
    if (!needs_table) return plan;
    // An engram-named model already holds the table: `PaoAI/Qwen4-35B-A3B-PaoAI-STRIX-GGUF` ships
    // `Qwen4-35B-A3B-PaoAI-PLE-Q8_0.gguf` beside `Qwen4-35B-A3B-STRIX-Q4-1.0.gguf`, and the packager means the table
    // to be named with --ple, never guessed: the quant is the user's choice (IQ4_NL is half the size of Q8_0).
    if (fs::path(model).filename().string().find("-PLE-") != std::string::npos) return plan;
    // A split puts the table in SOME shard, and llama.cpp loads every shard from the -m name: when a sibling shard
    // holds it, nothing is missing and nothing may be attached (a same-stem table would add a second one).
    {
        const std::string model_name = fs::path(model).filename().string();
        std::error_code sec;
        for (const auto& entry : fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, sec)) {
            if (sec) break;
            if (!entry.is_regular_file()) continue;
            const std::string name = entry.path().filename().string();
            if (entry.path().extension() != ".gguf" || name == model_name) continue;
            if (!same_split(name, model_name)) continue;
            if (!holds_ple_table(entry.path().string())) continue;
            plan.note = "the per-layer table is in " + name + ", a shard of this model: nothing to attach";
            return plan;
        }
    }
    // A shared directory holds other people's files: only a `*-PLE-*` whose name stem matches the model's is this
    // model's table. `Qwen3.8-Flash-Next-PLE-Q8_0.gguf` beside `Qwen3.8-Flash-Next-UD-Q4_K_XL-Q4_0.gguf` shares
    // the prefix up to the quant, so the stem is the model name up to its first quant-ish tail.
    const std::string model_stem = name_stem(fs::path(model).filename().string());
    // A model that needs a per-layer-embedding table but was served without one: look beside it.
    std::error_code ec;
    std::vector<std::string> found;
    for (const auto& entry : fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec)) {
        if (ec) break;
        if (!entry.is_regular_file()) continue;   // never through `ec`: a cleared error_code hides a throw
        const std::string name = entry.path().filename().string();
        if (entry.path().extension() != ".gguf") continue;
        if (name.find("-PLE-") == std::string::npos) continue;
        if (name_stem(name) != model_stem) continue;   // a stranger's table in a shared directory
        if (same_file(entry.path().string(), model)) continue;
        found.push_back(entry.path().string());
    }
    if (found.empty()) {
        const fs::path eng = fs::path(dir) / "engram";
        if (fs::is_directory(eng, ec) && !ec) {
            for (const auto& entry : fs::directory_iterator(eng, fs::directory_options::skip_permission_denied, ec)) {
                if (ec) break;
                if (!entry.is_regular_file()) continue;
                // unsloth names its table `engram/<name>.gguf_file` (Qwen4-35B-A3B-engram-BF16.gguf_file): a GGUF
                // under another extension, which llama-server's --ple loads by content. Both spellings are the table.
                const std::string ext = entry.path().extension().string();
                if (ext != ".gguf" && ext != ".gguf_file") continue;
                found.push_back(entry.path().string());
            }
        }
    }
    std::sort(found.begin(), found.end());
    if (found.size() > 1) {
        std::string list;
        for (const auto& f : found) list += (list.empty() ? "" : ", ") + fs::path(f).filename().string();
        throw std::runtime_error(fs::path(model).filename().string() +
                                 " needs a PLE table and has more than one candidate beside it (" + list +
                                 "): name the one to load with --ple FILE");
    }
    if (found.size() == 1) {
        plan.attach.push_back(found.front());
        plan.note = "--ple " + found.front() + ": the PLE table shipped beside the model (name one with --ple)";
    }
    return plan;
}

}  // namespace onebit
