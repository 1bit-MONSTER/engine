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
#include <cctype>    // tolower, for the ONNX graph names beside a `.rai`
#include <filesystem>
#include <fstream>
#include <functional>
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

namespace {

// A regular file called `name` at the root or one directory down (the 1.8 layouts).
bool file_at(const fs::path& root, const std::string& name) {
    std::error_code ec;
    if (fs::is_regular_file(root / name, ec) && !ec) return true;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code fec;
        if (!it->is_directory(fec) || fec) continue;
        std::error_code e2;
        if (fs::is_regular_file(it->path() / name, e2) && !e2) return true;
    }
    return false;
}

// The 1.9/1.8 readable genre carries its Token weights in `dd_metastate_Llm_Token_*.fconst`; a hybrid's graph
// external data does not, which is the absence the importer names before it points at model.bin.
bool has_token_fconst(const fs::path& root) {
    auto scan = [](const fs::path& d) {
        std::error_code ec;
        if (!fs::is_directory(d, ec)) return false;
        for (fs::directory_iterator it(d, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code fec;
            if (!it->is_regular_file(fec) || fec) continue;
            const std::string name = it->path().filename().string();
            if (has_prefix(name, "dd_metastate_Llm_Token_") && name.size() > 7 &&
                name.compare(name.size() - 7, 7, ".fconst") == 0)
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

// The name without its `_rai_…` suffix: `Qwen2.5-7B-Instruct_rai_1.8.0_hybrid` -> `Qwen2.5-7B-Instruct`.
std::string base_name(const std::string& name) {
    const size_t at = name.find("_rai_");
    return at == std::string::npos ? name : name.substr(0, at);
}

// What the zoo publishes the same model as, lower is preferred. Anything else readable ranks last rather than
// being dropped: a locally built set is still the right pack to serve, and serve says which one it used.
int suffix_rank(const std::string& name) {
    if (name.find("_rai_1.9.0_npu") != std::string::npos) return 0;
    if (name.find("_rai_1.7.1_npu") != std::string::npos) return 1;
    if (name.find("_rai_1.8.0_npu") != std::string::npos) return 2;
    return 3;
}

}  // namespace

bool is_hybrid_pack(const std::string& dir) {
    std::error_code ec;
    const fs::path root(dir);
    if (!fs::is_regular_file(root / "genai_config.json", ec)) return false;
    if (!fs::is_regular_file(root / "model.bin", ec) || ec) return false;
    return !has_token_fconst(root);
}

bool readable_sibling(const std::string& dir, std::string* out) {
    std::error_code ec;
    const fs::path root(dir);
    const fs::path parent = root.parent_path();
    if (parent.empty()) return false;
    const std::string want = base_name(root.filename().string());
    std::string best;
    int best_rank = 0;
    for (fs::directory_iterator it(parent, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code fec;
        if (!it->is_directory(fec) || fec) continue;
        const fs::path cand = it->path();
        const std::string name = cand.filename().string();
        if (name == root.filename().string()) continue;
        if (base_name(name) != want) continue;
        if (!is_pack(cand.string()) || is_hybrid_pack(cand.string())) continue;
        const int rank = suffix_rank(name);
        if (best.empty() || rank < best_rank || (rank == best_rank && name < fs::path(best).filename().string())) {
            best = cand.string();
            best_rank = rank;
        }
    }
    if (best.empty()) return false;
    if (out) *out = best;
    return true;
}

std::string vendor_pack_problem(const std::string& dir) {
    std::error_code ec;
    const fs::path root(dir);
    if (!fs::is_directory(root, ec) || ec) return {};
    // An OGA pack also carries dd_metastate_* programs and is imported rather than refused; the manifest is what
    // tells the two apart (the image packs are diffusers layouts, with no genai_config.json at the root).
    if (fs::is_regular_file(root / "genai_config.json", ec) && !ec) return {};

    // Three levels below the root, which is what the two layouts need: `unet/dd/x.fconst` for the SD family and
    // `transformer/dynamic/dd/x.fconst` for FLUX. Bounded, and no file is opened -- names and structure only.
    std::vector<std::string> compiled;  // components (first path segment) whose weights are vendor programs
    bool rai = false, xar = false, meta = false;
    std::function<void(const fs::path&, int)> walk = [&](const fs::path& d, int depth) {
        std::error_code e;
        for (fs::directory_iterator it(d, e), end; !e && it != end; it.increment(e)) {
            std::error_code fec;
            const fs::path p = it->path();
            if (it->is_directory(fec) && !fec) {
                if (depth < 3) walk(p, depth + 1);
                continue;
            }
            if (!it->is_regular_file(fec) || fec) continue;
            const std::string ext = p.extension().string();
            if (ext == ".fconst" || ext == ".ctrlpkt" || ext == ".super") {
                const fs::path rel = fs::relative(p, root, fec);
                const std::string part = rel.empty() ? std::string() : rel.begin()->string();
                if (!part.empty() && std::find(compiled.begin(), compiled.end(), part) == compiled.end())
                    compiled.push_back(part);
            } else if (ext == ".rai") {
                rai = true;
            } else if (ext == ".xar") {
                xar = true;
            } else if (ext == ".meta") {
                meta = true;
            }
        }
    };
    walk(root, 0);

    std::string named;
    for (const std::string& c : compiled) named += (named.empty() ? "" : ", ") + c + "/";
    if (!compiled.empty())
        return dir + " looks like an AMD -amdnpu pack: " + named +
               " keep their weights inside the vendor's compiled dd/ programs, so only the text encoder is a "
               "readable graph and nothing here can load the image model. Serve the upstream diffusers model the "
               "pack was converted from, on --device hrx or cpu (engine#3864)";
    if (xar && meta)
        return dir + " is a vendor-compiled image pack (*.xar with its *.meta): the weights are inside the "
               "vendor's own archive, which no route here reads. Serve the upstream diffusers model the pack was "
               "converted from, on --device hrx or cpu (engine#3864)";
    if (rai) {
        // The Vitis AI cache is inert here (AMD's runtime for it is Windows-only) and every consumer ignores it. What
        // decides the answer is what sits beside it: a GGUF (`ggml-base.bin`, whisper.cpp's own package) or the ONNX
        // encoder/decoder pair AMD's repos ship. The graph-name rule is npu/audio_pack.cpp's (:40-121): an encoder and
        // a decoder, never a `with_past` decoder, which takes a different input list.
        bool gguf = false, q4nx = false, encoder_onnx = false, decoder_onnx = false;
        std::error_code e;
        for (fs::directory_iterator it(root, e), end; !e && it != end; it.increment(e)) {
            std::error_code fec;
            if (!it->is_regular_file(fec) || fec) continue;
            const std::string name = it->path().filename().string();
            std::string lower;
            for (const char c : name) lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            const std::string ext = it->path().extension().string();
            // A `.bin` is only a servable GGUF when it is whisper.cpp's own package name (`ggml-*.bin`); a
            // `pytorch_model.bin` beside a `.rai` is not something this engine can serve, and counting it would
            // suppress the "nothing else here could serve this model" refusal (review, engine#3864).
            gguf = gguf || ext == ".gguf" || (ext == ".bin" && name.rfind("ggml-", 0) == 0);
            q4nx = q4nx || name == "model.q4nx";
            if (ext == ".onnx") {
                encoder_onnx = encoder_onnx || lower.find("encoder") != std::string::npos;
                decoder_onnx = decoder_onnx || (lower.find("decoder") != std::string::npos &&
                                                lower.find("with_past") == std::string::npos);
            }
        }
        if (encoder_onnx && decoder_onnx)
            // The wanted case, and the one #3864 is about: the repo's own pair runs, the cache is ignored. Named because
            // a user pointing serve at it gets no audio route at all, and "serve a GGUF instead" would be wrong advice.
            return dir + " is an AMD Whisper NPU pack: the *.rai is a Vitis AI encoder cache for AMD's Windows-only "
                   "runtime and is ignored here, and the repo's own ONNX encoder/decoder pair is what runs -- "
                   "npu/audio_pack.h finds them and tools/whisper_transcribe.cpp transcribes with them (exact "
                   "transcripts against whisper.cpp's jfk.wav for tiny, base, small and small-en). serve has no audio "
                   "route, so this directory is not a chat model (engine#3864)";
        if (!gguf && !q4nx)
            return dir + " is a Vitis AI Whisper encoder cache (*.rai) and nothing else that could serve this "
                   "model: the encoder's weights are inside the vendor's compiled blob. Serve the same Whisper as a "
                   "GGUF, on --device hrx or cpu -- a `.rai` beside a GGUF is ignored, and that is the route "
                   "(engine#3864)";
    }
    return {};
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

std::string sibling_line(const std::string& hybrid_name, const std::string& used_name, const std::string& used_dir) {
    return "1bit serve: the Ryzen AI pack " + hybrid_name +
           " is a 1.8 hybrid pack: its matmul weights are in its model.bin, which this importer does not read "
           "(engine#1503). Serving the same model's readable pack " +
           used_name + " from " + used_dir + " instead.";
}

std::string hybrid_refusal(const std::string& hybrid_name) {
    const std::string base = base_name(hybrid_name);
    return "1bit serve: the Ryzen AI pack " + hybrid_name +
           " is a 1.8 hybrid pack: its matmul weights are in its model.bin, which this importer does not read "
           "(engine#1503), so it cannot be served on its own.\n"
           "  The same model ships as a readable pack, and any one of these serves it:\n    amd/" +
           base + "_rai_1.9.0_npu   (the 1.9 NPU pack: this is the one measured serving here)\n    amd/" +
           base + "_rai_1.7.1_npu_4K / _16K, or amd/" + base + "_rai_1.8.0_npu_4K / _16K\n"
           "  fetch one beside this pack (same parent directory, same model name) and start again, or point -m at "
           "it directly.";
}

}  // namespace onebit::oga
