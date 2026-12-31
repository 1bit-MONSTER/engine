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
// tests/hf_pack_test.cpp -- engine#3857 item 2: `1bit serve -m <HF safetensors checkpoint>` converts once into
// the model cache and reuses it (app/hf_pack.h, the shape of tests/genai_pack_test.cpp). The converter is
// injected, so none of this needs a checkpoint, a device or a runtime:
//
//   * a directory is a checkpoint only when config.json AND a *.safetensors file are there -- and NOT when it is
//     an NPU/Q4NX container (model.q4nx / npu/), an OGA or GenAI package (genai_config.json, dd_metastate_*), or a
//     Loom card (model.json), all of which serve already owns;
//   * the second start reuses the cache (one conversion, one write, the same path);
//   * a conversion that throws caches nothing -- serve must not be able to start on a half-written entry;
//   * the key moves when the checkpoint's bytes move, which is what keeps a reused entry honest.

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include "hf_pack.h"
#include "hrx_runtime.h"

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
    const fs::path root = fs::temp_directory_path() / "hf-pack-test";
    fs::remove_all(root);

    // 1. what counts as a checkpoint
    {
        const fs::path empty = root / "empty";
        fs::create_directories(empty);
        check(!onebit::hf_pack::is_checkpoint(empty.string()), "an empty directory is not a checkpoint");

        const fs::path cfg_only = root / "cfg-only";
        write(cfg_only / "config.json", R"({"architectures":["Qwen3ForCausalLM"]})");
        check(!onebit::hf_pack::is_checkpoint(cfg_only.string()),
              "config.json alone is not a checkpoint: no *.safetensors file");

        const fs::path st_only = root / "st-only";
        write(st_only / "model.safetensors", "st");
        check(!onebit::hf_pack::is_checkpoint(st_only.string()), "a safetensors file without config.json is not one");

        const fs::path good = root / "good";
        write(good / "config.json", R"({"architectures":["Qwen3ForCausalLM"]})");
        write(good / "model.safetensors", "st");
        check(onebit::hf_pack::is_checkpoint(good.string()), "config.json + model.safetensors is a checkpoint");

        const fs::path sharded = root / "sharded";
        write(sharded / "config.json", R"({"architectures":["Qwen3ForCausalLM"]})");
        write(sharded / "model-00001-of-00002.safetensors", "st");
        check(onebit::hf_pack::is_checkpoint(sharded.string()), "a sharded checkpoint (model-0000N-of-0000M) is one");

        // the directory shapes serve already owns are NOT a checkpoint
        const fs::path q4nx = root / "q4nx";
        write(q4nx / "config.json", "{}");
        write(q4nx / "model.safetensors", "st");
        write(q4nx / "model.q4nx", "q4nx");
        check(!onebit::hf_pack::is_checkpoint(q4nx.string()), "an NPU/Q4NX container (model.q4nx) is not a checkpoint");

        const fs::path npudir = root / "npudir";
        write(npudir / "config.json", "{}");
        write(npudir / "model.safetensors", "st");
        write(npudir / "npu" / "kernels.elf", "x");
        check(!onebit::hf_pack::is_checkpoint(npudir.string()), "a Q4NX dir with npu/ is not a checkpoint");

        const fs::path genai = root / "genai";
        write(genai / "config.json", "{}");
        write(genai / "model.safetensors", "st");
        write(genai / "genai_config.json", "{}");
        check(!onebit::hf_pack::is_checkpoint(genai.string()), "an ORT GenAI package is not a checkpoint");

        const fs::path oga = root / "oga";
        write(oga / "config.json", "{}");
        write(oga / "model.safetensors", "st");
        write(oga / "dd_metastate_x.fconst", "x");
        check(!onebit::hf_pack::is_checkpoint(oga.string()), "an OGA pack (dd_metastate_*) is not a checkpoint");

        const fs::path loom = root / "loom";
        write(loom / "config.json", "{}");
        write(loom / "model.safetensors", "st");
        write(loom / "model.json", "{}");
        check(!onebit::hf_pack::is_checkpoint(loom.string()), "a Loom card (model.json) is not a checkpoint");
    }

    // 2. convert once, reuse after
    {
        const fs::path ck = root / "once" / "ck";
        write(ck / "config.json", R"({"architectures":["Qwen3ForCausalLM"]})");
        write(ck / "model.safetensors", "st bytes");
        const fs::path cache = root / "once" / "cache";
        int calls = 0;
        const onebit::hf_pack::Converter stub = [&](const std::string& dir, const std::string& out) {
            ++calls;
            write(out, "GGUF-ish " + dir);
        };
        const auto first = onebit::hf_pack::convert_once(ck.string(), cache.string(), stub);
        check(first.converted, "the first start converts");
        check(fs::is_regular_file(first.gguf), "and the entry is where it says it is");
        check(first.gguf.find("hf-checkpoints") != std::string::npos, "under the model cache's hf-checkpoints/");
        check(first.gguf.find(first.hash.substr(0, 12)) != std::string::npos, "keyed by the content hash");
        const auto second = onebit::hf_pack::convert_once(ck.string(), cache.string(), stub);
        check(!second.converted, "the second start reuses it");
        check(second.gguf == first.gguf, "the same entry");
        check(calls == 1, "the converter ran exactly once");

        const std::string line = onebit::hf_pack::converted_line("ck", first);
        check(line.find("converting the Hugging Face checkpoint") != std::string::npos, "the converted line says so");
        check(line.find(first.hash.substr(0, 12)) != std::string::npos, "the converted line names the hash");
        check(line.find("convert-hf") != std::string::npos, "and the command that does it by hand");
        const std::string reuse = onebit::hf_pack::reused_line("ck", second);
        check(reuse.find("already converted") != std::string::npos, "the reuse line says so");

        // the key moves when a file's bytes move
        write(ck / "config.json", R"({"architectures":["Qwen3ForCausalLM"],"x":1})");
        const auto moved = onebit::hf_pack::convert_once(ck.string(), cache.string(), stub);
        check(moved.converted, "a changed checkpoint converts again");
        check(moved.hash != first.hash, "the key moved with the bytes");
    }

    // Pre-fix GGUFs can have stale GPT-OSS metadata or silently incorrect Llama/Mistral Q/K rows.
    // A secondary mention of any of those classes must leave the primary model's key alone.
    for (const std::string arch : {"GptOssForCausalLM", "LlamaForCausalLM", "MistralForCausalLM", "Qwen3ForCausalLM"}) {
        const bool refresh = arch != "Qwen3ForCausalLM";
        const fs::path ck = root / arch;
        const fs::path cache = root / "schema-cache";
        write(ck / "config.json", "{\"architectures\":[\"" + arch +
                                  R"(","GptOssForCausalLM","LlamaForCausalLM","MistralForCausalLM"]})");
        write(ck / "model.safetensors", "st");
        const auto old_hash = onebit::hf_pack::content_hash(ck.string());
        const auto old_file = cache / "hf-checkpoints" / old_hash / "model.gguf";
        write(old_file, "legacy");
        int calls = 0;
        const auto stub = [&](const std::string&, const std::string& out) {
            ++calls;
            write(out, "current");
        };
        const auto first = onebit::hf_pack::convert_once(ck.string(), cache.string(), stub);
        const auto second = onebit::hf_pack::convert_once(ck.string(), cache.string(), stub);
        check(first.converted == refresh && (first.hash != old_hash) == refresh,
              arch + " selects the correct conversion revision");
        check(!second.converted && second.hash == first.hash && calls == (refresh ? 1 : 0),
              arch + " reuses the selected conversion");
        check(fs::file_size(old_file) == 6, "the previous entry is untouched");
    }

    // A pre-fix GPTQ v2 cache entry contains every zero point shifted by one.
    // Recreate the original key over config.json and any GPTQ sidecar in filename order.
    for (const std::string format : {"gptq", "gptq_v2"}) {
        for (const std::string sidecar : {"", "quantize_config.json", "quant_config.json"}) {
            const fs::path ck = root / format / (sidecar.empty() ? "inline" : sidecar);
            std::string blob;
            auto add = [&](const std::string& name, const std::string& data) {
                write(ck / name, data);
                const auto time = fs::last_write_time(ck / name).time_since_epoch();
                const auto secs = std::chrono::duration_cast<std::chrono::seconds>(time).count();
                blob += name + '\0' + std::to_string(data.size()) + '\0' + std::to_string(secs) + '\0' + data + '\0';
            };
            const auto payload = R"({"quant_method":"gptq","checkpoint_format":")" + format + R"("})";
            add("config.json", R"({"quantization_config":)" +
                               (sidecar.empty() ? payload : R"({"quant_method":"gptq"})") + "}");
            if (!sidecar.empty()) add(sidecar, payload);
            const auto old = onebit::sha256_hex(reinterpret_cast<const uint8_t*>(blob.data()), blob.size());
            const auto key = onebit::hf_pack::content_hash(ck.string());
            check((key == old) == (format == "gptq"), format + " " + sidecar + ": only the v2 key changes");
        }
    }
    {
        const fs::path ck = root / "conflicting";
        write(ck / "config.json", R"({"quantization_config":{"quant_method":"gptq"}})");
        write(ck / "quant_config.json", R"({"format":"gptq"})");
        write(ck / "quantize_config.json", R"({"checkpoint_format":"gptq_v2"})");
        bool refused = false;
        try {
            onebit::hf_pack::content_hash(ck.string());
        } catch (const std::runtime_error& e) {
            refused = std::string(e.what()).find("conflicting") != std::string::npos;
        }
        check(refused, "GPTQ: reject conflicting sidecars before looking up a cached conversion");
    }

    // 2b. a stale entry -- the directory present with no model.gguf -- is what a run killed between the write and
    // the rename leaves behind, and it is the only reason `remove_all(entry)` exists before the rename.
    {
        const fs::path ck = root / "stale" / "ck";
        write(ck / "config.json", "{}");
        write(ck / "model.safetensors", "st bytes");
        const fs::path cache = root / "stale" / "cache";
        const std::string hash = onebit::hf_pack::content_hash(ck.string());
        const fs::path entry = cache / "hf-checkpoints" / hash;
        write(entry / "half-written.tmp", "left by a killed run");
        int calls = 0;
        const auto c = onebit::hf_pack::convert_once(ck.string(), cache.string(),
                                                    [&](const std::string&, const std::string& out) {
                                                        ++calls;
                                                        write(out, "GGUF-ish");
                                                    });
        check(c.converted && calls == 1, "a stale entry is converted, once");
        check(fs::is_regular_file(c.gguf), "and the entry ends with a model.gguf");
        check(!fs::exists(entry / "half-written.tmp"), "and nothing of the stale entry survives beside it");
    }

    // 3. a conversion that throws caches nothing
    {
        const fs::path ck = root / "bad" / "ck";
        write(ck / "config.json", "{}");
        write(ck / "model.safetensors", "st bytes");
        const fs::path cache = root / "bad" / "cache";
        bool threw = false;
        try {
            onebit::hf_pack::convert_once(ck.string(), cache.string(), [](const std::string&, const std::string&) {
                throw std::runtime_error("no tensor-name map for architecture MadeUp");
            });
        } catch (const std::exception& e) {
            threw = std::string(e.what()).find("no tensor-name map") != std::string::npos &&
                    std::string(e.what()).find("nothing was cached") != std::string::npos;
        }
        check(threw, "a refused checkpoint throws, naming the converter's reason and that nothing was cached");
        std::error_code ec;
        const fs::path dir = cache / "hf-checkpoints";
        bool any_entry = false;
        if (fs::is_directory(dir, ec)) {
            for (const auto& e : fs::directory_iterator(dir, ec)) {
                const std::string name = e.path().filename().string();
                if (name.find(".tmp.") == std::string::npos) any_entry = true;
            }
        }
        check(!any_entry, "and no cache entry is left behind");
    }

    fs::remove_all(root);
    std::printf("%s\n", failures == 0 ? "hf_pack_test: ok" : "hf_pack_test: FAILED");
    return failures == 0 ? 0 : 1;
}
