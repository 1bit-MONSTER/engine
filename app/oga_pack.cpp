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

#include "oga_pack.h"

#include "hrx_runtime.h"    // sha256_hex (FIPS 180-4, no OpenSSL)
#include "pack_import.h"    // onebit::npu::pack_import: the import this wraps
#include "q4nx_cache_sweep.h"   // the cache's bound (engine#1956/#2263): an imported pack is an entry like any other

#include <nlohmann/json.hpp>

#include <unistd.h>  // getpid: the temporary import directory's owner

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>   // getenv: ONEBIT_Q4NX_CACHE_MAX_GIB, the bound the rest of the cache respects
#include <filesystem>
#include <fstream>
#include <iterator>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace onebit::oga {
namespace {

bool has_prefix(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

// The pack's programs or weights, at the root or one directory down (the 1.8 packs keep
// model.onnx[.data] and the .fconst blocks in decoder/, named by genai_config.json).
bool pack_payload_at(const fs::path& root) {
    auto scan = [](const fs::path& d) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) return false;
        for (fs::directory_iterator it(d, ec), end; !ec && it != end; it.increment(ec)) {
            // A directory that happens to be called model.onnx is not the weights: every consumer opens these
            // as files, so counting it as payload made `is_pack` true and failed the import instead of detection.
            std::error_code fec;
            if (!it->is_regular_file(fec) || fec) continue;
            const std::string name = it->path().filename().string();
            if (has_prefix(name, "dd_metastate_") || name == "model.onnx" || name == "model.onnx.data" ||
                name == "model.bin")
                return true;
        }
        return false;
    };
    if (scan(root)) return true;
    std::error_code ec;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec))
        if (scan(it->path())) return true;
    return false;
}

// What a finished import leaves. tokenizer.json is NOT part of it: a pack may ship no tokenizer, the
// importer copies what is there, and serve's own refusal names that. Re-importing gigabytes on every
// start to rediscover it would not.
bool container_ready(const std::string& dir) {
    for (const char* name : {"model.q4nx", "config.json"}) {
        std::error_code ec;
        const fs::path p = fs::path(dir) / name;
        if (!fs::is_regular_file(p, ec) || fs::file_size(p, ec) == 0 || ec) return false;
    }
    return true;
}

// Files under `dir`, relative and sorted, so the hash does not depend on the order the filesystem
// hands them back.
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

bool is_pack(const std::string& dir) {
    std::error_code ec;
    const fs::path root(dir);
    if (!fs::is_regular_file(root / "genai_config.json", ec)) return false;
    return pack_payload_at(root);
}

std::string content_hash(const std::string& dir) {
    std::string blob;
    for (const std::string& rel : sorted_files(dir)) {
        std::error_code ec;
        const fs::path p = fs::path(dir) / rel;
        const uintmax_t size = fs::file_size(p, ec);
        if (ec) continue;
        // Seconds: the pack's identity, not a timestamp anyone reads. A copy that keeps the bytes and
        // changes them re-imports, which is the safe direction for a wrong key to err in.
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

Cached import_once(const std::string& pack, const std::string& cache_root) {
    Cached c;
    c.hash = content_hash(pack);
    const fs::path root = fs::path(cache_root) / kQ4nxOgaPacksDir;
    c.dir = (root / c.hash).string();
    std::error_code ec;
    fs::create_directories(root, ec);
    if (ec) throw std::runtime_error("cannot create the model cache " + root.string() + ": " + ec.message());
    if (container_ready(c.dir)) {
        // A reuse is a use: the sweep is LRU by this directory's mtime, so the pack served every day is not evicted
        // ahead of yesterday's one-off (the same rule as a GGUF cache hit, app/serve.cpp).
        q4nx_cache_touch(c.dir);
        return c;  // the second start: no import, no write
    }

    const fs::path tmp = root / (c.hash + ".tmp." + std::to_string(::getpid()));
    fs::remove_all(tmp, ec);
    onebit::npu::pack_import::Report r;
    try {
        r = onebit::npu::pack_import::import_pack(pack, tmp.string(), onebit::npu::pack_import::Options{});
    } catch (const std::exception& e) {
        fs::remove_all(tmp, ec);
        throw std::runtime_error("importing the Ryzen AI pack " + pack + " failed, so nothing was cached: " + e.what());
    }
    if (!r.refused.empty()) {
        fs::remove_all(tmp, ec);
        // The importer refuses rather than write a container that would answer wrong text, and
        // --allow-incomplete is not something serve should decide on the operator's behalf.
        std::string why;
        for (size_t i = 0; i < r.refused.size() && i < 5; ++i) why += "\n  - " + r.refused[i];
        if (r.refused.size() > 5) why += "\n  - (and " + std::to_string(r.refused.size() - 5) + " more)";
        // "cannot import from this pack", not "cannot represent yet": the same Report carries a corrupt pack's own
        // cause (a truncated .fconst reads "fewer than 6 RMSNorm epsilon headers"), and "yet" would misdescribe it.
        throw std::runtime_error("cannot import from this pack: " + pack + ": " + std::to_string(r.refused.size()) +
                                 " tensor(s) were refused, so nothing was imported (1bit npu-pack info <pack> names "
                                 "every one):" + why);
    }
    // engine#4130: the pack located no layer weights. `refused` is empty here -- every tensor that was written is
    // right -- so without this check the cache would hold a container that opens, serves, and has no layer weights.
    if (const std::string why = onebit::npu::pack_import::no_layer_weights_note(r); !why.empty()) {
        fs::remove_all(tmp, ec);
        throw std::runtime_error("cannot import from this pack: " + pack + ": " + why + " (1bit npu-pack info <pack> "
                                 "reports what the pack does carry), so nothing was cached");
    }
    // A half-written entry from an interrupted earlier run is the only thing that can stand in the way.
    fs::remove_all(c.dir, ec);
    fs::rename(tmp, c.dir, ec);
    if (ec) {
        fs::remove_all(tmp, ec);
        if (!container_ready(c.dir))
            throw std::runtime_error("cannot move the imported pack into the model cache at " + c.dir + ": " +
                                     ec.message());
        return c;  // another start imported the same pack first; its container is the one to run
    }
    c.imported = true;
    c.tensors = r.tensors;
    c.tiles = r.tiles;
    // engine#1956/#2263: the import wrote a whole model container into a cache whose bound every other entry
    // respects, so it sweeps now -- keeping the entry just written and honouring the age window, so a serve already
    // reading an older entry is not the one that goes. ONEBIT_Q4NX_CACHE_MAX_GIB=0 restores the unbounded behaviour.
    q4nx_cache_evict(cache_root, c.dir, q4nx_cache_bound_bytes(std::getenv("ONEBIT_Q4NX_CACHE_MAX_GIB")));
    return c;
}

std::string shape(const std::string& container) {
    std::ifstream f(fs::path(container) / "config.json");
    if (!f) return "";
    json doc;
    try {
        doc = json::parse(f);
    } catch (const std::exception&) {
        return "";
    }
    if (!doc.is_object()) return "";
    auto num = [&](const char* key) { return doc.contains(key) && doc[key].is_number() ? doc[key].get<long long>() : 0LL; };
    const long long hidden = num("hidden_size"), layers = num("num_hidden_layers"),
                    heads = num("num_attention_heads"), kv = num("num_key_value_heads"),
                    hd = num("head_dim"), inter = num("intermediate_size");
    std::string s;
    auto add = [&](const std::string& part) {
        if (!s.empty()) s += ", ";
        s += part;
    };
    if (hidden > 0) add("hidden " + std::to_string(hidden));
    if (layers > 0) add(std::to_string(layers) + " layers");
    if (heads > 0) add(std::to_string(heads) + " heads");
    if (kv > 0) add(std::to_string(kv) + " kv heads");
    if (hd > 0) add("head dim " + std::to_string(hd));
    if (inter > 0) add("intermediate " + std::to_string(inter));
    return s;
}

std::string imported_line(const std::string& pack_name, const Cached& c) {
    // Deliberately no tile count: it is a property of the container's layout rather than of the pack, and this line is
    // public text. Tensors and the content hash are what identify the pack the operator gave.
    return "1bit serve: importing the Ryzen AI pack " + pack_name + " once (" + std::to_string(c.tensors) +
           " tensors, sha " + c.hash.substr(0, 12) + ") -> " + c.dir;
}

std::string reused_line(const std::string& pack_name, const Cached& c) {
    return "1bit serve: the Ryzen AI pack " + pack_name + " is already imported (sha " + c.hash.substr(0, 12) +
           "): serving " + c.dir;
}

std::string no_kernel_line(const std::string& pack_name, const std::string& shape, const std::string& container) {
    return "1bit serve: the Ryzen AI pack " + pack_name + " imports to a container for " +
           (shape.empty() ? "a shape this container does not describe" : shape) +
           ", and this build has no NPU kernel set for that shape: the container is model-generic, and the "
           "forward opens one full ELF per design.\n"
           "  pass --kernels <dir> with a set built for that shape (or set ONEBIT_NPU_KERNELS; docs/npu.md) and "
           "start again.\n"
           "  the container is at " +
           container + ", and the next start reuses it instead of importing again.";
}

}  // namespace onebit::oga
