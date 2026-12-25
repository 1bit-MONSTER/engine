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

#include "genai_pack.h"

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
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace onebit::genai {
namespace {

// `<cache root>/genai-packs/<sha>/model.gguf`, beside `oga-packs/` in the same cache so one bound and one
// sweep cover both.
constexpr const char* kGenaiPacksDir = "genai-packs";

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

json read_json(const fs::path& p) {
    std::ifstream f(p);
    if (!f) return json::object();
    try {
        return json::parse(f);
    } catch (const std::exception&) {
        return json::object();
    }
}

// The decoder graph genai_config.json names, resolved the way onnx/genai.cpp resolves it.
std::string decoder_graph(const fs::path& dir, const json& cfg) {
    if (!cfg.contains("model") || !cfg["model"].is_object()) return std::string();
    const auto& model = cfg["model"];
    if (!model.contains("decoder") || !model["decoder"].is_object()) return std::string();
    std::string file = "model.onnx";
    const auto& dec = model["decoder"];
    if (dec.contains("filename") && dec["filename"].is_string() && !dec["filename"].get<std::string>().empty())
        file = dec["filename"].get<std::string>();
    std::error_code ec;
    const fs::path g = dir / file;
    if (!fs::is_regular_file(g, ec)) return std::string();
    return g.string();
}

}  // namespace

bool is_package(const std::string& dir) {
    std::error_code ec;
    const fs::path root(dir);
    if (!fs::is_directory(root, ec)) return false;
    const fs::path cfg = root / "genai_config.json";
    if (!fs::is_regular_file(cfg, ec)) return false;
    // An OGA pack is also a genai_config.json directory and is `1bit npu-pack`'s (npu/pack_import.h); serve must
    // NOT repack one as a GGUF. Two facts say so, matching app/oga_pack.h: compiled dd_metastate_* programs at
    // the root or one directory down (the 1.8 layouts keep them in decoder/, named by genai_config.json), and a
    // `*_rai_*_hybrid` pack's model.bin (is_hybrid_pack: model.bin at the root, no Token .fconst). The root-only
    // program scan let a 1.8 hybrid pack through as an ORT GenAI package, so `serve -m <pack> --device npu`
    // refused it as one instead of pointing at the importer/sibling (engine#3861).
    auto has_programs = [](const fs::path& d) {
        std::error_code e;
        if (!fs::is_directory(d, e)) return false;
        for (fs::directory_iterator it(d, e), end; !e && it != end; it.increment(e)) {
            std::error_code fec;
            if (!it->is_regular_file(fec) || fec) continue;
            const std::string name = it->path().filename().string();
            if (name.rfind("dd_metastate_", 0) == 0) return true;
        }
        return false;
    };
    if (has_programs(root)) return false;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code dec;
        if (!it->is_directory(dec) || dec) continue;
        if (has_programs(it->path())) return false;
    }
    if (fs::is_regular_file(root / "model.bin", ec) && !ec) return false;
    return !decoder_graph(root, read_json(cfg)).empty();
}

std::string content_hash(const std::string& dir) {
    std::string blob;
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

Cached repack_once(const std::string& package, const std::string& cache_root, const Repacker& repack) {
    Cached c;
    c.hash = content_hash(package);
    const fs::path root = fs::path(cache_root) / kGenaiPacksDir;
    std::error_code ec;
    fs::create_directories(root, ec);
    if (ec) throw std::runtime_error("cannot create the model cache " + root.string() + ": " + ec.message());
    const fs::path entry = root / c.hash;
    c.gguf = (entry / "model.gguf").string();
    if (fs::is_regular_file(c.gguf, ec)) {
        // A reuse is a use: the sweep is LRU by this directory's mtime.
        q4nx_cache_touch(entry.string());
        return c;  // the second start: no repack, no write
    }

    const fs::path tmp = root / (c.hash + ".tmp." + std::to_string(::getpid()));
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    if (ec) throw std::runtime_error("cannot create " + tmp.string() + ": " + ec.message());
    try {
        repack(package, (tmp / "model.gguf").string());
    } catch (const std::exception& e) {
        fs::remove_all(tmp, ec);
        throw std::runtime_error("repacking the ORT GenAI package " + package + " failed, so nothing was cached: " +
                                 e.what());
    }
    // A half-written entry from an interrupted earlier run is the only thing that can stand in the way.
    fs::remove_all(entry, ec);
    fs::rename(tmp, entry, ec);
    if (ec) {
        fs::remove_all(tmp, ec);
        if (!fs::is_regular_file(c.gguf, ec))
            throw std::runtime_error("cannot move the repacked package into the model cache at " + entry.string() +
                                     ": " + ec.message());
        return c;  // another start repacked the same package first; its GGUF is the one to run
    }
    c.repacked = true;
    // The entry is a whole model in a cache whose bound every other entry respects, so it sweeps now.
    q4nx_cache_evict(cache_root, entry.string(), q4nx_cache_bound_bytes(std::getenv("ONEBIT_Q4NX_CACHE_MAX_GIB")));
    return c;
}

std::string repacked_line(const std::string& package_name, const Cached& c) {
    return "1bit serve: repacking the ORT GenAI package " + package_name + " once (sha " + c.hash.substr(0, 12) +
           ") -> " + c.gguf + " (on the next start it is reused; 1bit onnx-info " + package_name +
           " shows the plan this ran)";
}

std::string reused_line(const std::string& package_name, const Cached& c) {
    return "1bit serve: the ORT GenAI package " + package_name + " is already repacked (sha " + c.hash.substr(0, 12) +
           "): serving " + c.gguf;
}

}  // namespace onebit::genai
