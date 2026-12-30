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

#include "hf_pack.h"
#include "hf_gptq.h"

#include "hrx_runtime.h"        // sha256_hex (FIPS 180-4, no OpenSSL)
#include "q4nx_cache_sweep.h"   // the cache bound this entry respects (engine#1956/#2263)

#include <nlohmann/json.hpp>
#include <unistd.h>  // getpid: the temporary directory's owner

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>   // getenv: ONEBIT_Q4NX_CACHE_MAX_GIB, one bound for the whole model cache
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace onebit::hf_pack {
namespace {

// `<cache root>/hf-checkpoints/<sha>/model.gguf`, beside `genai-packs/` and `oga-packs/` in the same cache so one
// bound and one sweep cover them all.
constexpr const char* kHfCheckpointsDir = "hf-checkpoints";

std::vector<std::string> sorted_files(const std::string& dir) {
    std::vector<std::string> files;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
        std::error_code e2;
        if (!it->is_regular_file(e2)) continue;
        files.push_back(fs::relative(it->path(), dir, e2).generic_string());
    }
    std::sort(files.begin(), files.end());
    return files;
}

}  // namespace

bool is_checkpoint(const std::string& dir) {
    std::error_code ec;
    const fs::path root(dir);
    if (!fs::is_directory(root, ec)) return false;
    if (!fs::is_regular_file(root / "config.json", ec)) return false;
    // The other directory shapes serve already owns. An NPU/Q4NX container carries model.q4nx or npu/; an OGA or
    // GenAI package carries genai_config.json; a Loom card carries model.json; an OGA pack also has its compiled
    // dd_metastate_* programs. None of those is a safetensors checkpoint, and converting one as if it were would
    // send it down the wrong route entirely.
    if (fs::exists(root / "model.q4nx", ec) || fs::exists(root / "npu", ec) ||
        fs::exists(root / "genai_config.json", ec) || fs::exists(root / "model.json", ec)) return false;
    bool safetensors = false;
    for (const auto& entry : fs::directory_iterator(root, ec)) {
        std::error_code e2;
        if (!entry.is_regular_file(e2)) continue;
        const std::string name = entry.path().filename().string();
        if (name.rfind("dd_metastate_", 0) == 0) return false;  // an OGA pack
        if (name.size() > 12 && name.compare(name.size() - 12, 12, ".safetensors") == 0) safetensors = true;
    }
    return safetensors;
}

static std::string content_hash(const std::string& dir, bool& quantised) {
    std::string blob;
    // Previous conversions added one to every GPTQ v2 zero point. Leave other
    // checkpoints in place and give corrected v2 conversions a distinct cache key.
    std::ifstream config(fs::path(dir) / "config.json");
    if (config) {
        const auto cfg = nlohmann::json::parse(config, nullptr, false);
        const auto layout = hf::resolve_gptq(dir, cfg);
        quantised = cfg.contains("quantization_config") || layout != hf::GptqLayout::none;
        if (layout == hf::GptqLayout::v2) blob = "gptq_v2-raw-zeros:";
    }
    for (const std::string& rel : sorted_files(dir)) {
        std::error_code ec;
        const fs::path p = fs::path(dir) / rel;
        const uintmax_t size = fs::file_size(p, ec);
        if (ec) continue;
        const auto mtime = fs::last_write_time(p, ec);
        const long long secs = ec ? 0 : (long long)std::chrono::duration_cast<std::chrono::seconds>(
                                           mtime.time_since_epoch()).count();
        blob += rel;
        blob += '\0';
        blob += std::to_string(size);
        blob += '\0';
        blob += std::to_string(secs);
        blob += '\0';
        if (size <= (1u << 20)) {
            std::ifstream f(p, std::ios::binary);
            if (f) blob.append(std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()));
            blob += '\0';
        }
    }
    return sha256_hex(reinterpret_cast<const uint8_t*>(blob.data()), blob.size());
}

std::string content_hash(const std::string& dir) {
    bool ignored = false;
    return content_hash(dir, ignored);
}

Cached convert_once(const std::string& checkpoint, const std::string& cache_root, const Converter& convert) {
    Cached c;
    c.hash = content_hash(checkpoint, c.quantised);
    // Match convert()'s primary architecture. Older GPT-OSS entries have the wrong GGUF
    // schema, and older Llama/Mistral entries can contain misordered Q/K projections.
    // Keep unrelated checkpoints reusable and let the normal cache sweep retire old entries.
    std::ifstream config(fs::path(checkpoint) / "config.json");
    if (config) {
        const auto cfg = nlohmann::json::parse(config, nullptr, false);
        const auto archs = cfg.find("architectures");
        if (archs != cfg.end() && archs->is_array() && !archs->empty()) {
            const auto& primary = archs->front();
            std::string revision;
            if (primary == "GptOssForCausalLM") revision = "gpt-oss-v2:";
            if (primary == "LlamaForCausalLM" || primary == "MistralForCausalLM") revision = "llama-qk-v2:";
            if (!revision.empty()) {
                const std::string key = revision + c.hash;
                c.hash = sha256_hex(reinterpret_cast<const uint8_t*>(key.data()), key.size());
            }
        }
    }
    const fs::path root = fs::path(cache_root) / kHfCheckpointsDir;
    std::error_code ec;
    fs::create_directories(root, ec);
    if (ec) throw std::runtime_error("cannot create the model cache " + root.string() + ": " + ec.message());
    const fs::path entry = root / c.hash;
    c.gguf = (entry / "model.gguf").string();
    if (fs::is_regular_file(c.gguf, ec)) {
        // A reuse is a use: the sweep is LRU by this directory's mtime.
        q4nx_cache_touch(entry.string());
        return c;  // the second start: no conversion, no write
    }

    const fs::path tmp = root / (c.hash + ".tmp." + std::to_string(::getpid()));
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    if (ec) throw std::runtime_error("cannot create " + tmp.string() + ": " + ec.message());
    try {
        convert(checkpoint, (tmp / "model.gguf").string());
    } catch (const std::exception& e) {
        fs::remove_all(tmp, ec);
        throw std::runtime_error("converting the Hugging Face checkpoint " + checkpoint +
                                 " failed, so nothing was cached: " + e.what());
    }
    // A half-written entry from an interrupted earlier run is the only thing that can stand in the way.
    fs::remove_all(entry, ec);
    fs::rename(tmp, entry, ec);
    if (ec) {
        fs::remove_all(tmp, ec);
        if (!fs::is_regular_file(c.gguf, ec))
            throw std::runtime_error("cannot move the converted checkpoint into the model cache at " +
                                     entry.string() + ": " + ec.message());
        return c;  // another start converted the same checkpoint first; its GGUF is the one to run
    }
    c.converted = true;
    // The entry is a whole model in a cache whose bound every other entry respects, so it sweeps now.
    q4nx_cache_evict(cache_root, entry.string(), q4nx_cache_bound_bytes(std::getenv("ONEBIT_Q4NX_CACHE_MAX_GIB")));
    return c;
}

std::string converted_line(const std::string& checkpoint_name, const Cached& c) {
    return "1bit serve: converting the Hugging Face checkpoint " + checkpoint_name + " once (sha " + c.hash.substr(0, 12) +
           ") -> " + c.gguf + " (on the next start it is reused; 1bit convert-hf " + checkpoint_name +
           " does the same step by hand)";
}

std::string reused_line(const std::string& checkpoint_name, const Cached& c) {
    return "1bit serve: the Hugging Face checkpoint " + checkpoint_name + " is already converted (sha " +
           c.hash.substr(0, 12) + "): serving " + c.gguf;
}

}  // namespace onebit::hf_pack
