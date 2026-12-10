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
//  7. engine#3861: a 1.8 hybrid pack is recognised by opening files (model.bin, no Token `.fconst`), the same
//     model's readable pack beside it is preferred 1.9 > 1.7.1 > 1.8 by what the zoo publishes, another model's
//     pack and a second hybrid are never taken, and the text serve prints names what was used or what to fetch.
//
// The pack is tests/oga_pack_fixture.h's, the same one npu_pack_import_test imports: 896 hidden, 3
// layers, fp32 parameters, fully representable.

#include "oga_pack.h"

#include "tmp_root.h"   // engine#2029: scratch goes on disk, not in tmpfs

#include "oga_pack_fixture.h"   // packfix::write_fp32_pack
#include "pack_import.h"        // import_pack, for the refusal case's own result
#include "q4nx_cache_sweep.h"   // engine#3860: the bound an imported pack is subject to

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

int main(int argc, char** argv) {
    // engine#3860: the shell row (tests/oga_pack_serve_test.sh) needs the same pack bytes this binary checks
    // against, and nothing else writes them without a device. It dumps and exits; the checks below never see
    // an argument.
    if (argc == 3 && (std::string(argv[1]) == "--dump-pack" || std::string(argv[1]) == "--dump-broken-pack")) {
        const std::string dir = argv[2];
        fs::create_directories(dir);
        const packfix::Fp32Pack dumped = packfix::write_fp32_pack(dir);
        if (std::string(argv[1]) == "--dump-broken-pack") {
            // One program truncated: the importer cannot walk its tiles, so it refuses this pack by name and
            // writes nothing -- which is what the shell row asserts left no entry behind.
            for (const auto& e : fs::directory_iterator(dumped.dir))
                if (e.path().filename().string().rfind("dd_metastate_", 0) == 0)
                    std::ofstream(e.path(), std::ios::binary | std::ios::trunc) << "not a .fconst";
        }
        std::printf("%s\n", dumped.dir.c_str());
        return 0;
    }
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

        // A payload-NAMED DIRECTORY is not payload: these names are opened as files by every consumer, so
        // counting the name alone said "pack" and then failed inside the import instead of at detection.
        const std::string decoy = root + "/decoy";
        fs::create_directories(decoy + "/model.onnx");
        std::ofstream(decoy + "/genai_config.json") << "{}";
        check(!onebit::oga::is_pack(decoy), "not a pack: a directory called model.onnx is not the weights");
        fs::create_directories(decoy + "/decoder");
        std::ofstream(decoy + "/decoder/model.onnx.data") << "x";
        check(onebit::oga::is_pack(decoy), "a pack: the same name as a file one directory down does count");
    }
    {
        // Only the root and one level down are scanned (the 1.8 layout), never deeper -- its own directory,
        // with nothing payload-shaped above it, so this check cannot be satisfied by a root-level file.
        const std::string deep = root + "/deep";
        fs::create_directories(deep + "/decoder/deeper");
        std::ofstream(deep + "/genai_config.json") << "{}";
        std::ofstream(deep + "/decoder/deeper/dd_metastate_Llm_Token_Token_x.fconst") << "x";
        check(!onebit::oga::is_pack(deep), "not a pack: payload two directories down");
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

    // ── 7. engine#3861: a 1.8 hybrid pack, and the readable pack beside it ──
    {
        // The hybrid layout measured on amd/SmolLM2-135M-Instruct_rai_1.8.0_hybrid: genai_config.json, a graph
        // with its external data, model.bin holding the matmuls, and NO dd_metastate_Llm_Token_*.fconst -- which is
        // the absence the importer names before it points at model.bin. Built by hand so the test carries no pack.
        const std::string parent = root + "/zoo";
        auto write = [](const std::string& p, const std::string& bytes = "x") {
            fs::create_directories(fs::path(p).parent_path());
            std::ofstream(p, std::ios::binary) << bytes;
        };
        auto hybrid = [&](const std::string& name) {
            const std::string d = parent + "/" + name;
            write(d + "/genai_config.json", "{}");
            write(d + "/model.onnx", "x");
            write(d + "/model.onnx.data", "x");
            write(d + "/model.bin", "x");
            return d;
        };
        const std::string hyb = hybrid("Model_rai_1.8.0_hybrid");
        check(onebit::oga::is_pack(hyb), "a 1.8 hybrid pack is a pack to detection");
        check(onebit::oga::is_hybrid_pack(hyb), "and is recognised as hybrid: model.bin and no Token .fconst");
        // A readable pack of the SAME name shape: the Token .fconst is what the importer would read instead.
        const std::string p19 = parent + "/Model_rai_1.9.0_npu";
        write(p19 + "/genai_config.json", "{}");
        write(p19 + "/dd_metastate_Llm_Token_aie2_x.fconst", "x");
        write(p19 + "/model.bin", "x");
        check(!onebit::oga::is_hybrid_pack(p19), "a 1.9 pack with a Token .fconst is not hybrid, model.bin or not");
        std::string sib;
        check(onebit::oga::readable_sibling(hyb, &sib), "the hybrid finds the readable pack beside it");
        check(sib == p19, "and picks it: " + sib);
        // Preference, not directory order: the 1.7.1/1.8 readable forms exist too and the 1.9 one is measured.
        const std::string p17 = parent + "/Model_rai_1.7.1_npu_4K";
        write(p17 + "/genai_config.json", "{}");
        write(p17 + "/dd_metastate_Llm_Token_aie2_x.fconst", "x");
        check(onebit::oga::readable_sibling(hyb, &sib) && sib == p19, "the 1.9 pack outranks a 1.7.1 one");
        fs::remove_all(p19);
        check(onebit::oga::readable_sibling(hyb, &sib) && sib == p17, "and the 1.7.1 one is next");
        const std::string p18 = parent + "/Model_rai_1.8.0_npu_16K";
        write(p18 + "/genai_config.json", "{}");
        write(p18 + "/dd_metastate_Llm_Token_aie2_x.fconst", "x");
        check(onebit::oga::readable_sibling(hyb, &sib) && sib == p17, "a 1.8 NPU pack ranks after 1.7.1");
        // A DIFFERENT model beside it must never be served as "the same model".
        const std::string other = parent + "/Other_rai_1.9.0_npu";
        write(other + "/genai_config.json", "{}");
        write(other + "/dd_metastate_Llm_Token_aie2_x.fconst", "x");
        check(onebit::oga::readable_sibling(hyb, &sib) && sib == p17, "another model's pack is not a sibling");
        // Another HYBRID of the same model is not readable, so it cannot be the answer either.
        hybrid("Model_rai_1.8.0_hybrid_16K");
        check(onebit::oga::readable_sibling(hyb, &sib) && sib == p17, "a second hybrid of the model is skipped");
        fs::remove_all(p17);
        fs::remove_all(p18);
        check(!onebit::oga::readable_sibling(hyb, &sib), "with no readable pack beside it, there is no sibling");
        // The two texts serve prints, and the refusal has to name what to fetch.
        const std::string line = onebit::oga::sibling_line("Model_rai_1.8.0_hybrid", "Model_rai_1.9.0_npu", p19);
        check(contains(line, "is a 1.8 hybrid pack") && contains(line, "engine#1503"),
              "the swap line says why it swapped: " + line);
        check(contains(line, "Serving the same model's readable pack Model_rai_1.9.0_npu"),
              "and names the pack it used: " + line);
        const std::string refusal = onebit::oga::hybrid_refusal("Qwen2.5-7B-Instruct_rai_1.8.0_hybrid");
        check(contains(refusal, "amd/Qwen2.5-7B-Instruct_rai_1.9.0_npu"),
              "the refusal names the 1.9 pack to fetch: " + refusal);
        check(contains(refusal, "amd/Qwen2.5-7B-Instruct_rai_1.7.1_npu_4K"),
              "and the 1.7.1 alternative");
        check(contains(refusal, "same parent directory"),
              "and says where to put it, because that is where serve looks");
        check(!contains(refusal, "Model_rai"), "and derives the name from the pack it was given");
    }

    // ── 8. the cache's bound sees one entry per pack ────────────────────────
    {
        // engine#3860, from the review: `<cache>/oga-packs` is inside the cache the sweep bounds
        // (engine#1956/#2263). As ONE entry the sweep could only keep every imported pack or remove all of
        // them, and each is a whole model container -- so each pack directory has to be a candidate of its
        // own, aged by its own mtime, with the just-imported one protected.
        const fs::path sroot = fs::path(root) / "sweep";
        const fs::path packs = sroot / kQ4nxOgaPacksDir;
        for (const char* e : {"aaaa", "bbbb", "cccc.tmp.999"}) {
            fs::create_directories(packs / e);
            std::ofstream(packs / e / "model.q4nx", std::ios::binary) << std::string(4096, 'x');
        }
        const auto now = fs::file_time_type::clock::now();
        fs::last_write_time(packs / "aaaa", now - std::chrono::hours(3));  // least recently served
        fs::last_write_time(packs / "bbbb", now - std::chrono::hours(2));
        fs::last_write_time(packs / "cccc.tmp.999", now - std::chrono::hours(1));  // an abandoned import
        // A bound of 1 byte makes every pack a candidate, which is what "one entry per pack" has to mean:
        // with the bound met, the list stops, so a larger one would return only the packs it would remove.
        const std::vector<Q4nxCacheCandidate> cands = q4nx_cache_candidates(sroot.string(), "", 1, 0);
        check(cands.size() == 3, "each pack under oga-packs is its own cache candidate, not one for the directory");
        check(!cands.empty() && cands[0].name == "oga-packs/aaaa",
              "and the least recently served pack is the first to go: " + (cands.empty() ? std::string() : cands[0].name));
        const std::vector<Q4nxCacheCandidate> kept =
            q4nx_cache_candidates(sroot.string(), (packs / "aaaa").string(), 1, 0);
        bool names_kept = false;
        for (const auto& c : kept) names_kept = names_kept || c.name == "oga-packs/aaaa";
        check(!names_kept && kept.size() == 2, "the pack just imported is never a candidate");
        const Q4nxCacheSweep sw = q4nx_cache_evict(sroot.string(), (packs / "cccc.tmp.999").string(), 1, 0);
        check(sw.removed == 2, "the sweep removes whole packs, one at a time, until the bound holds");
        check(!fs::exists(packs / "aaaa") && !fs::exists(packs / "bbbb") &&
                  fs::exists(packs / "cccc.tmp.999" / "model.q4nx"),
              "and keeps the entry it was told to keep");
        check(q4nx_dir_bytes(sroot.string()) <= 4096, "the cache is inside its bound afterwards");
    }

    // ── 7. vendor-compiled packs (engine#3864) ─────────────────────────────
    {
        // AMD's `-amdnpu` layout: a diffusers tree whose UNet and VAE keep their weights in the vendor's compiled
        // `dd/` programs. Refused by structure, naming the components found -- never the model, which needs a read.
        const std::string sd = root + "/sd-turbo-amdnpu";
        fs::create_directories(sd + "/unet/dd");
        fs::create_directories(sd + "/vae_decoder/dd");
        std::ofstream(sd + "/unet/dd/dd_metastate_SD15_Unet_NhwcConv_0-conv_inConv.fconst") << "x";
        std::ofstream(sd + "/unet/dd/dd_metastate_SD15_Unet_NhwcConv_0-conv_inConv.ctrlpkt") << "x";
        std::ofstream(sd + "/vae_decoder/dd/dd_metastate_Sd15_Decoder_NhwcConv_0-post_quant_convConv.fconst") << "x";
        std::ofstream(sd + "/unet/replaced.onnx") << "x";
        const std::string sd_why = onebit::oga::vendor_pack_problem(sd);
        check(!sd_why.empty(), "an -amdnpu pack is refused by structure");
        check(sd_why.find("-amdnpu") != std::string::npos, "and the refusal names the family: " + sd_why);
        check(sd_why.find("unet/") != std::string::npos && sd_why.find("vae_decoder/") != std::string::npos,
              "and the components whose weights are compiled");
        check(sd_why.find("dd/") != std::string::npos, "and where those weights are");
        check(sd_why.find("diffusers") != std::string::npos, "and which model to serve instead");

        // FLUX keeps its programs one level deeper (transformer/dynamic/dd), so the walk is three levels and not two.
        const std::string flux = root + "/flux-amdnpu";
        fs::create_directories(flux + "/transformer/dynamic/dd");
        std::ofstream(flux + "/transformer/dynamic/dd/dd_metastate_Flux_Token_x.fconst") << "x";
        check(onebit::oga::vendor_pack_problem(flux).find("transformer/") != std::string::npos,
              "the same refusal reaches a component two levels down");

        // The gated `-medusa` packs: a compiled archive beside its meta description.
        const std::string medusa = root + "/sd15-medusa";
        fs::create_directories(medusa);
        std::ofstream(medusa + "/sd15_medusa.xar") << "x";
        std::ofstream(medusa + "/sd15_medusa.meta") << "x";
        check(onebit::oga::vendor_pack_problem(medusa).find("*.xar") != std::string::npos,
              "a .xar with its .meta is refused as a vendor-compiled image pack");

        // Vitis AI's Whisper encoder cache: named only when it is the model. Beside a GGUF it is ignored, which is
        // the wanted behaviour (the GGUF serves), so the refusal must NOT fire there.
        const std::string rai = root + "/whisper-rai-only";
        fs::create_directories(rai);
        std::ofstream(rai + "/ggml-base-encoder-vitisai.rai") << "x";
        check(onebit::oga::vendor_pack_problem(rai).find("*.rai") != std::string::npos,
              "a .rai with nothing else that could serve the model is refused");
        std::ofstream(rai + "/ggml-base.bin") << "x";
        check(onebit::oga::vendor_pack_problem(rai).empty(), "with a GGUF beside it, nothing is refused");

        // AMD's Whisper repos ship the .rai **beside** the ONNX pair, and that pair is what runs (npu/audio_pack.cpp), so
        // "serve it as a GGUF" would be wrong advice for exactly the packs this issue is about.
        const std::string whisper = root + "/whisper-onnx";
        fs::create_directories(whisper);
        std::ofstream(whisper + "/ggml-base-encoder-vitisai.rai") << "x";
        std::ofstream(whisper + "/encoder_model.onnx") << "x";
        std::ofstream(whisper + "/decoder_model.onnx") << "x";
        const std::string onnx = onebit::oga::vendor_pack_problem(whisper);
        check(onnx.find("encoder/decoder pair") != std::string::npos,
              "a .rai beside the ONNX pair names the ONNX route, not a GGUF");
        check(onnx.find("Windows-only") != std::string::npos, "...and says why the .rai itself is ignored");
        // A vendor-named pair resolves the same way; a `with_past` decoder is a different graph and does not count.
        const std::string vendor = root + "/whisper-vendor-names";
        fs::create_directories(vendor);
        std::ofstream(vendor + "/ggml-small-encoder-vitisai.rai") << "x";
        std::ofstream(vendor + "/whisper-small-_encoder.onnx") << "x";
        std::ofstream(vendor + "/whisper-small-decoder_with_past.onnx") << "x";
        check(onebit::oga::vendor_pack_problem(vendor).find("*.rai") != std::string::npos,
              "a with_past decoder alone does not make a pair, so the pack is still refused");

        // An OGA pack carries dd_metastate_* too and is imported, not refused: the manifest is the difference.
        check(onebit::oga::vendor_pack_problem(pack.dir).empty(), "an OGA pack is not a vendor-compiled pack");
        const std::string plain = root + "/plain-diffusers";
        fs::create_directories(plain + "/unet");
        std::ofstream(plain + "/unet/config.json") << "{}";
        check(onebit::oga::vendor_pack_problem(plain).empty(), "a diffusers tree with no compiled weights is not refused");
        check(onebit::oga::vendor_pack_problem(root + "/nothing-here").empty(), "a directory that does not exist is not refused");
        check(onebit::oga::vendor_pack_problem(root + "/bare/genai_config.json").empty(), "a file is not a pack");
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
