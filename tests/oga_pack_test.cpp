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
// tests/oga_pack_test: engine#3860 part 1, `1bit serve -m <Ryzen AI OGA pack>` without the manual
// import. app/oga_pack.h is the whole of it -- detection, the cache key, one import, and the two
// messages serve prints -- so this runs on any host with no NPU and no vendor stack:
//
//  1. what counts as a pack, and what does not (a container, an empty dir, a genai_config.json with
//     nothing beside it);
//  2. the cache key: stable for one pack, different for two, and it moves when a file does;
//  3. the import happens ONCE: the first call writes and says so, the second reuses the same directory
//     and writes nothing into it (a marker file survives, model.q4nx is not touched);
//  4. the shape the refusal names, read from the container's own config.json;
//  5. the refusal's text carries that shape and the --kernels flag;
//  6. a pack the importer refuses leaves NO cache entry behind -- a half-imported container must never
//     be something a later start picks up.
//
// The pack is tests/oga_pack_fixture.h's, the same one npu_pack_import_test imports: 896 hidden, 3
// layers, fp32 parameters, fully representable.

#include "oga_pack.h"

#include "tmp_root.h"   // engine#2029: scratch goes on disk, not in tmpfs

#include "oga_pack_fixture.h"   // packfix::write_fp32_pack
#include "pack_import.h"        // import_pack, for the refusal case's own result

#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++failures;
    } else {
        std::fprintf(stderr, "ok   %s\n", what.c_str());
    }
}

bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

}  // namespace

int main() {
    const std::string root = (::onebit::test::tmp_root() / ("oga_pack_serve." + std::to_string(::getpid()))).string();
    fs::remove_all(root);
    fs::create_directories(root);

    const packfix::Fp32Pack pack = packfix::write_fp32_pack(root);
    const std::string cache = root + "/cache";

    // ── 1. what is a pack ──────────────────────────────────────────────────
    check(onebit::oga::is_pack(pack.dir), "a pack: genai_config.json + the dd_metastate_* programs");
    {
        const std::string bare = root + "/bare";
        fs::create_directories(bare);
        std::ofstream(bare + "/genai_config.json") << "{}";
        check(!onebit::oga::is_pack(bare), "not a pack: genai_config.json and no programs or weights beside it");
        fs::create_directories(bare + "/decoder");
        std::ofstream(bare + "/decoder/dd_metastate_Llm_Token_Token_x.fconst") << "x";
        check(onebit::oga::is_pack(bare), "a pack: the programs one directory down (the 1.8 layout)");
        check(!onebit::oga::is_pack(root + "/nothing-here"), "not a pack: a directory that does not exist");
    }

    // ── 2. the cache key ───────────────────────────────────────────────────
    const std::string h0 = onebit::oga::content_hash(pack.dir);
    check(h0.size() == 64, "the key is a sha256 hex (" + std::to_string(h0.size()) + " chars)");
    check(h0 == onebit::oga::content_hash(pack.dir), "the key is stable across calls");
    {
        const fs::path victim = fs::path(pack.dir) / "config.json";
        const auto before = fs::last_write_time(victim);
        fs::last_write_time(victim, before + std::chrono::seconds(5));
        const std::string h1 = onebit::oga::content_hash(pack.dir);
        check(h1 != h0, "a touched file moves the key, so a changed pack is never served from a stale container");
        fs::last_write_time(victim, before);
        check(onebit::oga::content_hash(pack.dir) == h0, "restoring the mtime restores the key");
    }

    // ── 3. import once, then reuse ─────────────────────────────────────────
    const onebit::oga::Cached first = onebit::oga::import_once(pack.dir, cache);
    check(first.imported, "the first start imports the pack");
    check(first.hash == h0, "the cache entry is keyed by the pack's content");
    check(first.dir == cache + "/oga-packs/" + h0, "the entry is <cache>/oga-packs/<hash> (" + first.dir + ")");
    check(first.tensors > 0 && first.tiles > 0,
          "the import reported what it carried (" + std::to_string(first.tensors) + " tensors, " +
              std::to_string(first.tiles) + " tiles)");
    for (const char* f : {"model.q4nx", "config.json", "tokenizer.json"})
        check(fs::exists(fs::path(first.dir) / f), std::string("the entry carries ") + f);
    check(!fs::exists(fs::path(first.dir + ".tmp." + std::to_string(::getpid()))),
          "no temporary import directory is left behind");

    const std::string line = onebit::oga::imported_line("fp32-params", first);
    check(contains(line, "importing the Ryzen AI pack fp32-params once"),
          "the operator is told it is importing, once: " + line);

    const auto q4nx_before = fs::last_write_time(fs::path(first.dir) / "model.q4nx");
    const auto size_before = fs::file_size(fs::path(first.dir) / "model.q4nx");
    std::ofstream(first.dir + "/marker") << "left by the first start";
    const onebit::oga::Cached second = onebit::oga::import_once(pack.dir, cache);
    check(!second.imported, "the second start does not import again");
    check(second.dir == first.dir, "the second start serves the same container");
    check(fs::exists(first.dir + "/marker"), "nothing in the entry was rewritten by the second start");
    check(fs::last_write_time(fs::path(first.dir) / "model.q4nx") == q4nx_before &&
              fs::file_size(fs::path(first.dir) / "model.q4nx") == size_before,
          "model.q4nx is the same bytes after the second start");
    check(contains(onebit::oga::reused_line("fp32-params", second), "is already imported"),
          "the second start says it is reusing: " + onebit::oga::reused_line("fp32-params", second));

    // ── 4. the shape the refusal names ─────────────────────────────────────
    const std::string shape = onebit::oga::shape(first.dir);
    check(shape == "hidden 896, 3 layers, 14 heads, 2 kv heads, head dim 64, intermediate 256",
          "the shape comes from the container's config.json: " + shape);
    check(onebit::oga::shape(onebit::oga::Cached{}.dir).empty(), "no container, no shape, no crash");

    // ── 5. the refusal ─────────────────────────────────────────────────────
    {
        const std::string why = onebit::oga::no_kernel_line("fp32-params", shape, first.dir);
        check(contains(why, shape), "the refusal names the shape the pack asked for");
        check(contains(why, "--kernels <dir>"), "the refusal names --kernels");
        check(contains(why, "ONEBIT_NPU_KERNELS"), "the refusal names the variable the flag sets");
        check(contains(why, first.dir), "the refusal says where the container is, so the retry is free");
    }

    // ── 6. a refused pack leaves no entry ──────────────────────────────────
    {
        // Same pack, one program truncated: the importer cannot walk its tiles and must refuse rather
        // than write a container that would answer wrong text.
        const std::string broken = root + "/broken";
        fs::copy(pack.dir, broken, fs::copy_options::recursive);
        for (const auto& e : fs::directory_iterator(broken))
            if (e.path().filename().string().rfind("dd_metastate_", 0) == 0) {
                std::ofstream f(e.path(), std::ios::binary | std::ios::trunc);
                f << "not a .fconst";
            }
        const std::string broken_hash = onebit::oga::content_hash(broken);
        bool threw = false;
        try {
            onebit::oga::import_once(broken, cache);
        } catch (const std::exception& e) {
            threw = true;
            check(contains(e.what(), "nothing was"), "the refusal says nothing was written: " + std::string(e.what()));
        }
        check(threw, "a pack the importer refuses throws instead of serving");
        check(!fs::exists(fs::path(cache) / "oga-packs" / broken_hash),
              "and leaves no cache entry for a later start to pick up");
        check(onebit::oga::is_pack(broken), "the broken pack was still a pack to detect, not a silent skip");
    }

    // `OGA_PACK_KEEP_DIR=1` leaves the pack and its cache entry behind: `1bit serve -m <pack>` on a
    // host-only build imports them and then says the build has no NPU lane, which is how this lane
    // checked the serve wiring without a device.
    if (std::getenv("OGA_PACK_KEEP_DIR")) std::fprintf(stderr, "kept: %s\n", root.c_str());
    else fs::remove_all(root);
    if (failures) std::fprintf(stderr, "%d FAILED\n", failures);
    else std::fprintf(stderr, "oga_pack: all checks passed\n");
    return failures ? 1 : 0;
}
