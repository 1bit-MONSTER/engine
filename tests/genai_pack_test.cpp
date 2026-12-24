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
// tests/genai_pack_test.cpp -- engine#3859's last step: `1bit serve -m <ORT GenAI package>`.
//
// The repack itself is #4128's and has its own test; what this file holds is the layer serve adds, and
// the repacker is injected so none of it needs a real package, a device or a runtime:
//
//   * a directory is a package only when genai_config.json names a decoder graph that exists -- and NOT
//     when it carries compiled `dd_metastate_*` programs, because those are an OGA pack (`1bit npu-pack`)
//     and repacking one as a GGUF would be the wrong route entirely;
//   * the second start reuses the cache (one repack, one write, the same path);
//   * a repack that throws caches nothing -- serve must not be able to start on a half-written entry;
//   * the key moves when the package's bytes move, which is what keeps a reused entry honest.

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include "genai_pack.h"

namespace fs = std::filesystem;
namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        std::printf("ok   %s\n", what.c_str());
    } else {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

void write(const fs::path& p, const std::string& body) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << body;
}

}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / "genai-pack-test";
    fs::remove_all(root);

    // 1. what counts as a package
    {
        const fs::path empty = root / "empty";
        fs::create_directories(empty);
        check(!onebit::genai::is_package(empty.string()), "an empty directory is not a package");

        const fs::path cfg_only = root / "cfg-only";
        write(cfg_only / "genai_config.json", R"({"model":{"decoder":{"filename":"model.onnx"}}})");
        check(!onebit::genai::is_package(cfg_only.string()),
              "genai_config.json alone is not a package: the graph it names must exist");

        const fs::path good = root / "good";
        write(good / "genai_config.json", R"({"model":{"decoder":{"filename":"model.onnx"}}})");
        write(good / "model.onnx", "not really a graph");
        check(onebit::genai::is_package(good.string()), "genai_config.json + its decoder graph is a package");

        const fs::path oga = root / "oga";
        write(oga / "genai_config.json", R"({"model":{"decoder":{"filename":"model.onnx"}}})");
        write(oga / "model.onnx", "x");
        write(oga / "dd_metastate_something.fconst", "x");
        check(!onebit::genai::is_package(oga.string()),
              "a directory carrying compiled dd_metastate_* programs is an OGA pack, not a GGUF source");

        // engine#3861: the 1.8 layouts keep the compiled programs in decoder/, and a hybrid pack carries its
        // matmul weights in model.bin with no Token .fconst. Both are OGA packs (app/oga_pack.h), and repacking
        // one as an ORT GenAI package is what made `serve -m <1.8 hybrid pack> --device npu` refuse it as the
        // wrong family.
        const fs::path oga18 = root / "oga18";
        write(oga18 / "genai_config.json", R"({"model":{"decoder":{"filename":"decoder/model.onnx"}}})");
        write(oga18 / "decoder" / "model.onnx", "x");
        write(oga18 / "decoder" / "dd_metastate_Llm_Token_MatMulNBits_2_0.fconst", "x");
        check(!onebit::genai::is_package(oga18.string()),
              "compiled programs one directory down (the 1.8 layout) are an OGA pack too, not a GGUF source");

        const fs::path hybrid = root / "hybrid";
        write(hybrid / "genai_config.json", R"({"model":{"decoder":{"filename":"model.onnx"}}})");
        write(hybrid / "model.onnx", "x");
        write(hybrid / "model.bin", "matmuls the importer does not read");
        check(!onebit::genai::is_package(hybrid.string()),
              "a 1.8 hybrid pack (model.bin, no Token .fconst) is an OGA pack, not an ORT GenAI package");

        // Control: the same decoder layout with neither fact stays a package (the new exclusions are not a
        // blanket refusal of subdirectory graphs).
        const fs::path subdec = root / "subdec";
        write(subdec / "genai_config.json", R"({"model":{"decoder":{"filename":"decoder/model.onnx"}}})");
        write(subdec / "decoder" / "model.onnx", "x");
        check(onebit::genai::is_package(subdec.string()),
              "a decoder graph in a subdirectory with no programs and no model.bin is still a package");
    }

    // 2. repack once, reuse after
    {
        const fs::path pkg = root / "once" / "pkg";
        write(pkg / "genai_config.json", R"({"model":{"decoder":{"filename":"model.onnx"}}})");
        write(pkg / "model.onnx", "graph bytes");
        const fs::path cache = root / "once" / "cache";
        int calls = 0;
        const onebit::genai::Repacker stub = [&](const std::string& dir, const std::string& out) {
            ++calls;
            write(out, "GGUF-ish " + dir);
        };
        const auto first = onebit::genai::repack_once(pkg.string(), cache.string(), stub);
        check(first.repacked, "the first start repacks");
        check(fs::is_regular_file(first.gguf), "and the entry is where it says it is");
        check(first.gguf.find("genai-packs") != std::string::npos, "under the model cache's genai-packs/");
        check(first.gguf.find(first.hash.substr(0, 12)) != std::string::npos, "keyed by the content hash");
        const auto second = onebit::genai::repack_once(pkg.string(), cache.string(), stub);
        check(!second.repacked, "the second start reuses it");
        check(second.gguf == first.gguf, "the same entry");
        check(calls == 1, "the repacker ran exactly once");

        const std::string line = onebit::genai::repacked_line("pkg", first);
        check(line.find(first.hash.substr(0, 12)) != std::string::npos, "the repacked line names the hash");
        check(line.find("onnx-info") != std::string::npos, "and the command that shows what it ran");
        const std::string reuse = onebit::genai::reused_line("pkg", second);
        check(reuse.find("already repacked") != std::string::npos, "the reuse line says so");
    }

    // 2b. a stale entry -- the directory present with no model.gguf -- is what a run killed between the write and
    // the rename leaves behind, and it is the only reason `remove_all(entry)` exists before the rename. Without
    // this arm, dropping that line changes nothing any test can see.
    {
        const fs::path pkg = root / "stale" / "pkg";
        write(pkg / "genai_config.json", R"({"model":{"decoder":{"filename":"model.onnx"}}})");
        write(pkg / "model.onnx", "graph bytes");
        const fs::path cache = root / "stale" / "cache";
        const std::string hash = onebit::genai::content_hash(pkg.string());
        const fs::path entry = cache / "genai-packs" / hash;
        write(entry / "half-written.tmp", "left by a killed run");
        int calls = 0;
        const auto c = onebit::genai::repack_once(pkg.string(), cache.string(),
                                                  [&](const std::string&, const std::string& out) {
                                                      ++calls;
                                                      write(out, "GGUF-ish");
                                                  });
        check(c.repacked && calls == 1, "a stale entry is repacked, once");
        check(fs::is_regular_file(c.gguf), "and the entry ends with a model.gguf");
        check(!fs::exists(entry / "half-written.tmp"), "and nothing of the stale entry survives beside it");
    }

    // 3. a repack that throws caches nothing
    {
        const fs::path pkg = root / "bad" / "pkg";
        write(pkg / "genai_config.json", R"({"model":{"decoder":{"filename":"model.onnx"}}})");
        write(pkg / "model.onnx", "graph bytes");
        const fs::path cache = root / "bad" / "cache";
        bool threw = false;
        std::string why;
        try {
            onebit::genai::repack_once(pkg.string(), cache.string(),
                                       [](const std::string&, const std::string&) {
                                           throw std::runtime_error("1 of 3 weights was refused");
                                       });
        } catch (const std::runtime_error& e) {
            threw = true;
            why = e.what();
        }
        check(threw, "a refused package throws");
        check(why.find(pkg.string()) != std::string::npos, "and the message names the package");
        check(why.find("nothing was cached") != std::string::npos, "and says nothing was kept");
        const fs::path entry = cache / "genai-packs";
        bool any_gguf = false;
        std::error_code ec;
        for (fs::recursive_directory_iterator it(entry, ec), end; !ec && it != end; it.increment(ec))
            if (it->path().filename() == "model.gguf") any_gguf = true;
        check(!any_gguf, "and there is no GGUF left behind for serve to load");
    }

    // 4. the key moves with the bytes
    {
        const fs::path pkg = root / "key" / "pkg";
        write(pkg / "genai_config.json", R"({"model":{"decoder":{"filename":"model.onnx"}}})");
        write(pkg / "model.onnx", "AAAA");
        const std::string a = onebit::genai::content_hash(pkg.string());
        write(pkg / "model.onnx", "BBBB");
        const std::string b = onebit::genai::content_hash(pkg.string());
        check(a != b, "a package whose bytes changed gets a new key");
        check(a.size() == 64 && b.size() == 64, "the key is a sha256 hex string");
    }

    fs::remove_all(root);
    if (failures != 0) {
        std::printf("FAILED: %d\n", failures);
        return 1;
    }
    std::printf("genai pack: all cases ok\n");
    return 0;
}
