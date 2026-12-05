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
    // A model that needs a per-layer-embedding table but was served without one: look beside it.
    std::error_code ec;
    std::vector<std::string> found;
    for (const auto& entry : fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec)) {
        if (ec) break;
        if (!entry.is_regular_file()) continue;   // never through `ec`: a cleared error_code hides a throw
        const std::string name = entry.path().filename().string();
        if (entry.path().extension() != ".gguf") continue;
        if (name.find("-PLE-") == std::string::npos) continue;
        if (same_file(entry.path().string(), model)) continue;
        found.push_back(entry.path().string());
    }
    if (found.empty()) {
        const fs::path eng = fs::path(dir) / "engram";
        if (fs::is_directory(eng, ec) && !ec) {
            for (const auto& entry : fs::directory_iterator(eng, fs::directory_options::skip_permission_denied, ec)) {
                if (ec) break;
                if (!entry.is_regular_file()) continue;
                if (entry.path().extension() != ".gguf") continue;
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
