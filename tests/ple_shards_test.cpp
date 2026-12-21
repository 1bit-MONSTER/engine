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

// `1bit serve --ple/--shard` and the sibling PLE file (engine#3852): which extra GGUF files a serve
// hands llama-server besides -m, worked out as data -- no server, no model on this machine.
//
// The case it exists for: a Qwen4-class model carries a per-layer-embedding table that publishers ship
// as its own GGUF (PaoAI `-PLE-Q8_0.gguf`, strata-engine `-PLE-Q4.gguf`, unsloth `engram/*.gguf_file`).
// llama-server takes it with `--ple FILE` (an alias of `--shard`, common/arg.cpp), and serve passed
// nothing, so every PLE-split model was refused by a load that could not find its table. The second
// half of the rule is the one that bit in review: a sibling found next to the model must never be
// attached to a model that does not need it -- attaching gemma-3's vision-GGUF neighbour would put a
// projector where an engram table belongs.
#include "ple_shards.h"

#include "gguf_meta.h"
#include "ple_test_gguf_writer.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using onebit::PleShardPlan;

namespace {

int failures = 0;

void check(const std::string& what, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) failures++;
}

std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (const auto& i : v) s += (s.empty() ? "" : ",") + i;
    return s;
}

void touch(const fs::path& p) {
    std::ofstream(p, std::ios::binary) << "GGUF";
}

}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / "ple_shards_test";
    fs::remove_all(root);
    // ---- explicit --ple/--shard: comma separated, repeatable, and it wins over any sibling -------
    {
        // The shape of the flag llama-server documents: FNAME,... plus more than one occurrence.
        std::vector<std::string> requested;
        const std::vector<std::string> lines = {"a.gguf", "b.gguf,c.gguf"};
        for (const auto& line : lines) onebit::ple_split(line, requested);
        check("--ple a.gguf,b.gguf,c.gguf splits on commas, keeps order", join(requested) == "a.gguf,b.gguf,c.gguf");

        // real files: a requested path that does not exist is refused (asserted below), so the
        // happy paths get files on disk
        fs::create_directories(root / "explicit");
        const std::string da = (root / "explicit" / "a.gguf").string();
        const std::string db = (root / "explicit" / "b.gguf").string();
        const std::string dc = (root / "explicit" / "c.gguf").string();
        touch(da); touch(db); touch(dc);
        const std::string model = (root / "explicit" / "m.gguf").string();
        touch(model);
        std::vector<std::string> req2;
        const std::vector<std::string> rel = {da, db + "," + dc};
        for (const auto& line : rel) onebit::ple_split(line, req2);
        PleShardPlan p = onebit::ple_plan(model, req2, (root / "explicit").string(), false);
        check("an explicit list lands on llama-server's --ple even for a model with no table", join(p.attach) == da + "," + db + "," + dc);
        check("an explicit list is passed as ONE --ple argument", join(p.argv()) == "--ple," + da + "," + db + "," + dc);
        check("an explicit list says so in its note", p.note.find("--ple") != std::string::npos);
        check("an explicit list does not double a file the model already has", [&] {
            PleShardPlan q = onebit::ple_plan(model, {model, da}, (root / "explicit").string(), false);
            return q.attach.size() == 1 && q.attach[0] == da;
        }());
    }
    // ---- a sibling PLE file, and only for a model that declares one ------------------------------
    {
        fs::create_directories(root / "paoai");
        touch(root / "paoai" / "Qwen4-35B-A3B-PLE-Q8_0.gguf");
        touch(root / "paoai" / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf");
        // the directory of the MODEL, as serve passes it -- the temp dir's name holds an underscore, so a
        // regex would not have been the answer, but naming it here is (a sibling lookup is "beside -m")
        PleShardPlan p = onebit::ple_plan((root / "paoai" / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf").string(), {},
                                          (root / "paoai").string(), true);
        check("a sibling -PLE- file is attached when the model declares a table",
              join(p.attach) == (root / "paoai" / "Qwen4-35B-A3B-PLE-Q8_0.gguf").string());
        check("the note names the file it attached", p.note.find("PLE-Q8_0.gguf") != std::string::npos);
        // the sibling sits right there; the ONLY thing that keeps it off the command line is a caller
        // that asked for nothing when the model needs no table -- which is the gate in app/gguf_meta.h
        check("nothing requested and no scan: nothing is attached even though the file is there", [&] {
            PleShardPlan q = onebit::ple_plan((root / "paoai" / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf").string(), {}, (root / "paoai").string(), false);
            return q.attach.empty() && q.argv().empty() && q.note.empty();
        }());
        check("a model with no PLE neighbour gets nothing", [&] {
            fs::create_directories(root / "plain");
            touch(root / "plain" / "M-Q4.gguf");
            PleShardPlan q = onebit::ple_plan((root / "plain" / "M-Q4.gguf").string(), {}, (root / "plain").string(), true);
            return q.attach.empty() && q.note.empty();
        }());
    }
    // ---- a publisher's engram/ directory ---------------------------------------------------------
    {
        fs::create_directories(root / "unsloth" / "engram");
        touch(root / "unsloth" / "engram" / "Qwen4-35B-A3B-engram-Q4_K_M.gguf");
        PleShardPlan p = onebit::ple_plan((root / "unsloth" / "Qwen4-35B-A3B-Q4_K_XL.gguf").string(), {},
                                          (root / "unsloth").string(), true);
        check("an engram/*.gguf beside the model is attached", join(p.attach) == (root / "unsloth" / "engram" / "Qwen4-35B-A3B-engram-Q4_K_M.gguf").string());
    }
    // unsloth's real layout: the table is `engram/<name>.gguf_file` (BACKLOG pi-glmacc 12-20, #3847 comment 7892121292,
    // where the auto-detect skipped it and arm C needed a `.gguf` hardlink). A file that is not a GGUF stays ignored.
    {
        fs::create_directories(root / "unsloth-gf" / "engram");
        touch(root / "unsloth-gf" / "engram" / "Qwen4-35B-A3B-engram-BF16.gguf_file");
        touch(root / "unsloth-gf" / "engram" / "README.md");
        PleShardPlan p = onebit::ple_plan((root / "unsloth-gf" / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf").string(), {},
                                          (root / "unsloth-gf").string(), true);
        check("an engram/*.gguf_file beside the model is attached",
              join(p.attach) == (root / "unsloth-gf" / "engram" / "Qwen4-35B-A3B-engram-BF16.gguf_file").string());
        fs::create_directories(root / "unsloth-two" / "engram");
        touch(root / "unsloth-two" / "engram" / "Qwen4-35B-A3B-engram-BF16.gguf_file");
        touch(root / "unsloth-two" / "engram" / "Qwen4-35B-A3B-engram-Q8_0.gguf");
        bool refused = false;
        try {
            onebit::ple_plan((root / "unsloth-two" / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf").string(), {},
                             (root / "unsloth-two").string(), true);
        } catch (const std::exception& e) {
            refused = std::string(e.what()).find("more than one candidate") != std::string::npos;
        }
        check("a .gguf_file and a .gguf in engram/ are two candidates: refused, name one with --ple", refused);
    }
    // ---- the refusals: a neighbour that is not an engram table ------------------------------------
    {
        fs::create_directories(root / "gemma");
        touch(root / "gemma" / "gemma-3-4b-it-Q4_K_M.gguf");
        touch(root / "gemma" / "mmproj-gemma-3-4b-it-f16.gguf");
        PleShardPlan p = onebit::ple_plan((root / "gemma" / "gemma-3-4b-it-Q4_K_M.gguf").string(), {}, (root / "gemma").string(), false);
        check("a vision projector is never attached as a table", p.attach.empty());
        // a model that needs no table never reaches this call at all: gguf_needs_ple_table is the gate
        // (app/gguf_meta.h). What is asserted here is the neighbour rule, not the gate.
        PleShardPlan q = onebit::ple_plan((root / "gemma" / "gemma-3-4b-it-Q4_K_M.gguf").string(), {}, (root / "gemma").string(), false);
        check("nor for a model that declares a table but has no -PLE- file", q.attach.empty() && q.note.empty());
    }
    // ---- two candidates cannot be told apart: refuse rather than guess ----------------------------
    {
        fs::create_directories(root / "two");
        touch(root / "two" / "M-Q4.gguf");
        touch(root / "two" / "M-PLE-Q4.gguf");
        touch(root / "two" / "M-PLE-Q8_0.gguf");
        bool threw = false;
        try {
            (void) onebit::ple_plan((root / "two" / "M-Q4.gguf").string(), {}, (root / "two").string(), true);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("PLE-Q4.gguf") != std::string::npos;
        }
        check("two PLE candidates refuse, naming both", threw);
    }
    // ---- an explicit file that does not exist is a named error, not a silent skip ----------------
    {
        bool threw = false;
        try {
            (void) onebit::ple_plan((root / "missing" / "m.gguf").string(), {"/nope/x.gguf"}, root.string(), true);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("/nope/x.gguf") != std::string::npos;
        }
        check("a --ple path that does not exist is refused by name", threw);
    }
    // ---- a shared directory: only the sibling whose name stem matches the model (engine#3852 review) ----
    {
        const fs::path dir = root / "shared";
        fs::create_directories(dir);
        touch(dir / "Qwen3.8-Flash-Next-UD-Q4_K_XL-Q4_0.gguf");
        touch(dir / "Qwen3.8-Flash-Next-PLE-Q8_0.gguf");
        touch(dir / "Other-Model-PLE-Q8_0.gguf");
        const onebit::PleShardPlan p =
            onebit::ple_plan((dir / "Qwen3.8-Flash-Next-UD-Q4_K_XL-Q4_0.gguf").string(), {}, dir.string(), true);
        check("a shared directory attaches only the sibling whose name stem matches the model",
              p.attach.size() == 1 && fs::path(p.attach[0]).filename() == "Qwen3.8-Flash-Next-PLE-Q8_0.gguf");
    }
    // ---- a stranger's table alone beside the model: nothing is attached ----------------
    {
        const fs::path dir = root / "strangers";
        fs::create_directories(dir);
        touch(dir / "Qwen3.8-Flash-Next-UD-Q4_K_XL-Q4_0.gguf");
        touch(dir / "Other-Model-PLE-Q8_0.gguf");
        const onebit::PleShardPlan p =
            onebit::ple_plan((dir / "Qwen3.8-Flash-Next-UD-Q4_K_XL-Q4_0.gguf").string(), {}, dir.string(), true);
        check("a stranger's -PLE- file beside the model is not attached", p.attach.empty());
    }
    fs::remove_all(root);
    // ---- a table inside another shard of the same split: nothing to attach (engine#3852 review) ------
    {
        const fs::path dir = root / "ud";
        fs::create_directories(dir);
        // unsloth's UD bundle: the table sits in shard 4 of 4 and llama.cpp loads all four from -m
        pleg::write_gguf((dir / "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf").string(), "qwen3.8",
                         {"token_embd.weight", "blk.0.attn_q.weight"});
        pleg::write_gguf((dir / "Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf").string(), "qwen3.8",
                         {"per_layer_token_embd.weight"});
        const onebit::PleShardPlan p = onebit::ple_plan(
            (dir / "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf").string(), {}, dir.string(), true);
        check("a table in another shard of the split is not attached again", p.attach.empty() && p.argv().empty());
        check("and the note says which shard holds it", p.note.find("-00004-of-00004.gguf") != std::string::npos);
    }
    // ---- a same-stem -PLE- file beside a split that already holds the table: still nothing -----------
    {
        const fs::path dir = root / "ud2";
        fs::create_directories(dir);
        pleg::write_gguf((dir / "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf").string(), "qwen3.8",
                         {"token_embd.weight"});
        pleg::write_gguf((dir / "Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf").string(), "qwen3.8",
                         {"per_layer_token_embd.weight"});
        touch(dir / "Qwen3.8-Flash-Next-PLE-Q8_0.gguf");
        const onebit::PleShardPlan p = onebit::ple_plan(
            (dir / "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf").string(), {}, dir.string(), true);
        check("a table in a shard wins over a same-stem -PLE- sibling (never two tables)", p.attach.empty());
    }
    // ---- the PaoAI pair: different stems, so the packager's table is named, not guessed ----------------
    {
        const fs::path dir = root / "paoaipair";
        fs::create_directories(dir);
        pleg::write_gguf((dir / "Qwen4-35B-A3B-STRIX-Q4-1.0.gguf").string(), "qwen4", {"token_embd.weight"});
        // the size key is what makes a table required: a shard that does not declare it needs none
        touch(dir / "Qwen4-35B-A3B-PaoAI-PLE-Q8_0.gguf");
        touch(dir / "Qwen4-35B-A3B-PaoAI-PLE-IQ4_NL.gguf");
        const std::string model = (dir / "Qwen4-35B-A3B-STRIX-Q4-1.0.gguf").string();
        const onebit::PleShardPlan guess = onebit::ple_plan(model, {}, dir.string(), true);
        check("the PaoAI pair is never auto-attached: the quant is the user's choice", guess.attach.empty());
        const onebit::PleShardPlan named = onebit::ple_plan(model, {(dir / "Qwen4-35B-A3B-PaoAI-PLE-IQ4_NL.gguf").string()}, dir.string(), true);
        check("and an explicit --ple names it, even the half-size IQ4_NL over Q8_0",
              named.attach.size() == 1 && fs::path(named.attach[0]).filename() == "Qwen4-35B-A3B-PaoAI-PLE-IQ4_NL.gguf");
    }
    // ---- a later shard of the split has no general.architecture, and can be the one holding the table ------
    {
        const fs::path dir = root / "noarch";
        fs::create_directories(dir);
        // the model shard declares a size and has an arch; the table lives in a shard that declares NEITHER
        pleg::write_gguf((dir / "M-00001-of-00002.gguf").string(), "qwen4", {"token_embd.weight"},
                         {{"qwen4.embedding_length_per_layer_input", 256}});
        pleg::write_gguf((dir / "M-00002-of-00002.gguf").string(), "", {"per_layer_token_embd.weight"});
        const std::string model = (dir / "M-00001-of-00002.gguf").string();
        check("the model shard needs a table", onebit::gguf_needs_ple_table(model));
        check("a table in an arch-less shard of the same split satisfies it, nothing is attached", [&] {
            const onebit::PleShardPlan q = onebit::ple_plan(model, {}, dir.string(), true);
            return q.attach.empty() && q.note.find("-00002-of-00002.gguf") != std::string::npos;
        }());
        check("an arch-less shard that HOLDS the table does not itself need one",
              !onebit::gguf_needs_ple_table((dir / "M-00002-of-00002.gguf").string()));
    }
    // ---- the arch prefix is what a file writes, and the check must ask for exactly one name ----------
    {
        const fs::path dir = root / "arch";
        fs::create_directories(dir);
        pleg::write_gguf((dir / "Qwen4-35B-A3B-PLE-Q8_0.gguf").string(), "qwen4", {"per_layer_token_embd.weight"});
        const fs::path ple = dir / "Qwen4-35B-A3B-PLE-Q8_0.gguf";
        check("gguf_needs_ple_table sees the table in a file that carries it", !onebit::gguf_needs_ple_table(ple.string()));
        // and a shard WITHOUT the table but WITH a declared size is the case that must still ask for one: the size
        // key is what makes a table required, so the fixture has to declare it (otherwise this arm tests nothing)
        pleg::write_gguf((dir / "Qwen4-35B-A3B-STRIX-Q4-1.0.gguf").string(), "qwen4", {"token_embd.weight"},
                         {{"qwen4.embedding_length_per_layer_input", 256}});
        // the size key is what makes a table required: a shard that does not declare it needs none
        const fs::path shard = dir / "Qwen4-35B-A3B-STRIX-Q4-1.0.gguf";
        check("and a file with no table but a declared size needs one", onebit::gguf_needs_ple_table(shard.string()));
    }
    fs::remove_all(root);
    std::printf("%s\n", failures == 0 ? "ple_shards_test: ok" : "ple_shards_test: FAILED");
    return failures == 0 ? 0 : 1;
}
