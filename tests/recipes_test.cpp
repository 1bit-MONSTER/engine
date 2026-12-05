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

// The recipe set serve ships (config/recipes.json, docs/recipes.md), matched as data: no server, no
// model, no device. tests/recipes_route.sh runs the same decisions end to end through `1bit serve`;
// this one runs them where CI can, against the compiled default set, so the shape of a match is
// asserted rather than the presence of one recipe.
//
// The case it exists for: `bonsai-ternary-mtp-n2` used to match on `prism.hadamard.version`, a key
// tools/hadamard_fold.py stamps on ANY rotated file. Our rotated NVFP4 27B arm carries it too and was
// capped at 2 drafts (n2 9.25 / 10.78 / 10.84 tok/s against n3 10.67 / 12.12 / 12.03 on HRX0,
// 461-token prompt, 128 greedy tokens) for a measurement taken on the ternary model. The ternary
// file is named by general.file_type, which is a value and not a key.
#include "gguf_meta.h"
#include "recipes.h"
#include "recipes_default.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(const std::string& what, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) failures++;
}

onebit::RecipeFacts facts(const std::string& device, const std::string& arch, const std::string& drafter,
                          long long file_type, bool moe = false, std::vector<std::string> keys = {}) {
    onebit::RecipeFacts f;
    f.device = device;
    f.architecture = arch;
    f.moe = moe;
    f.drafter = drafter;
    f.file_type = file_type;
    f.gguf_keys = std::move(keys);
    return f;
}

// What apply() adds for these facts, and which recipe said so.
struct Result {
    std::vector<std::string> argv;
    std::vector<std::string> lines;
    std::string arg(const std::string& flag) const {  // the value after `flag` ("" when absent)
        for (size_t i = 0; i + 1 < argv.size(); ++i)
            if (argv[i] == flag) return argv[i + 1];
        return "";
    }
    size_t count(const std::string& token) const {
        size_t n = 0;
        for (const auto& a : argv) n += a == token;
        return n;
    }
    bool named(const std::string& id) const {
        for (const auto& l : lines)
            if (l.rfind(id + ":", 0) == 0) return true;
        return false;
    }
    std::string added() const {
        std::string out;
        for (const auto& l : lines) out += (out.empty() ? "" : " | ") + l;
        return out;
    }
};

Result applied(const onebit::Recipes& r, const onebit::RecipeFacts& f) {
    Result out;
    std::vector<std::string> env;
    out.lines = r.apply(f, out.argv, env);
    return out;
}

bool parses(const std::string& json, onebit::Recipes* out, std::string* err) {
    onebit::Recipes r;
    if (!r.parse(json, *err)) return false;
    if (out) *out = std::move(r);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    // `recipes_test --facts FILE [drafter]`: the facts serve gathers from a real -m file (the same
    // gguf_meta.h readers), and what the shipped set adds for them. Not a ctest case (it needs a model);
    // the box check for the fix above uses it on the real ternary and rotated files.
    if (argc > 2 && std::strcmp(argv[1], "--facts") == 0) {
        const std::string file = argv[2];
        onebit::Recipes r;
        std::string err;
        if (!r.parse(onebit::default_recipes_json(), err)) {
            std::printf("FAIL built-in recipes: %s\n", err.c_str());
            return 1;
        }
        onebit::RecipeFacts f;
        f.device = "hrx";
        f.architecture = onebit::gguf_architecture(file);
        f.moe = onebit::gguf_int(file, f.architecture + ".expert_count") > 0;
        f.file_type = onebit::gguf_int(file, "general.file_type");
        const onebit::MtpBlock block = onebit::gguf_mtp_block(file);
        // the same rule serve applies: absent means "the key has nothing behind it", unknown keeps the key
        const bool own_head = onebit::gguf_declares_mtp_head(file) && block != onebit::MtpBlock::absent;
        f.drafter = argc > 3 ? argv[3] : (own_head ? "mtp" : "none");
        for (const auto& rec : r.list)
            for (const auto& k : rec.gguf_keys)
                if (onebit::gguf_has_keys(file, {k})) f.gguf_keys.push_back(k);
        std::printf("facts %s: device=%s architecture=%s moe=%d file_type=%lld mtp_head=%d mtp_block=%s drafter=%s\n",
                    file.c_str(), f.device.c_str(), f.architecture.c_str(), f.moe ? 1 : 0, f.file_type,
                    own_head ? 1 : 0,
                    block == onebit::MtpBlock::present ? "present" : block == onebit::MtpBlock::absent ? "absent" : "unknown",
                    f.drafter.c_str());
        const Result res = applied(r, f);
        std::printf("applied: %s\n", res.added().empty() ? "(nothing)" : res.added().c_str());
        std::printf("argv: %s\n", [&] {
            std::string s;
            for (size_t i = 0; i < res.argv.size(); ++i) s += (i ? " " : "") + res.argv[i];
            return s.empty() ? std::string("(none)") : s;
        }().c_str());
        return 0;
    }

    onebit::Recipes shipped;
    std::string err;
    const bool parsed = parses(onebit::default_recipes_json(), &shipped, &err);
    check("the shipped config/recipes.json parses", parsed);
    if (!parsed) {
        std::printf("  %s\nFAIL\n", err.c_str());
        return 1;
    }

    {   // the measured case keeps its 2 drafts: PTQ1_0 (143, PrismML's ternary type) with a drafter on hrx
        const Result r = applied(shipped, facts("hrx", "qwen35", "mtp", 143, false, {"prism.hadamard.version"}));
        check("the ternary Bonsai file (general.file_type 143) gets --spec-draft-n-max 2, from bonsai-ternary-mtp-n2",
              r.arg("--spec-draft-n-max") == "2" && r.count("--spec-draft-n-max") == 1 &&
                  r.named("bonsai-ternary-mtp-n2") && !r.named("qwen35-mtp-max-3"));
        // every type prism_ternary_types() treats as PrismML's (app/serve.cpp): PQ2_0 142, PTQ1_0 143,
        // and the older 128 / 129 / 141 in the same loader path
        bool all = true;
        for (const long long t : {128LL, 129LL, 141LL, 142LL, 143LL}) all = all && applied(shipped, facts("hrx", "qwen35", "mtp", t)).arg("--spec-draft-n-max") == "2";
        check("  and so does every ternary type the HRX loader accepts (128, 129, 141, 142, 143)", all);
        const Result keyless = applied(shipped, facts("hrx", "qwen35", "mtp", 143));
        check("  the recipe does not need prism.hadamard.version: the file type is the statement "
              "(Ternary-Bonsai-1.7B ships without the keys, docs/hrx.md)",
              keyless.arg("--spec-draft-n-max") == "2" && keyless.named("bonsai-ternary-mtp-n2"));
    }

    {   // the bug: a rotated arm is a plain qwen35 whose weights were folded, and it carries the key too
        for (const long long t : {39LL /* MXFP4 */, 40LL /* NVFP4 */}) {
            const Result r = applied(shipped, facts("hrx", "qwen35", "mtp", t, false, {"prism.hadamard.version"}));
            check("a rotated qwen35 arm (file_type " + std::to_string(t) +
                      ") carrying prism.hadamard.version gets --spec-draft-n-max 3, not 2",
                  r.arg("--spec-draft-n-max") == "3" && r.count("--spec-draft-n-max") == 1 &&
                      r.named("qwen35-mtp-max-3") && !r.named("bonsai-ternary-mtp-n2"));
        }
        const Result plain = applied(shipped, facts("hrx", "qwen35", "mtp", 15 /* Q4_K_M */));
        check("a plain qwen35 file with a drafter keeps 3 drafts", plain.arg("--spec-draft-n-max") == "3");
        const Result q4 = applied(shipped, facts("hrx", "qwen35", "mtp", 2 /* Q4_0 */));
        check("  and a Q4_0 one too, converted ternary included (tools/ternary_to_q4_0.py writes MORE_Q4_0)",
              q4.arg("--spec-draft-n-max") == "3");
    }

    {   // what must not change: no drafter, no draft length; the CPU route is out of scope
        const Result none = applied(shipped, facts("hrx", "qwen35", "none", 143));
        check("with no drafter (--no-mtp / ONEBIT_NO_MTP=1) no --spec-draft-n-max is added, ternary or not",
              none.count("--spec-draft-n-max") == 0 && none.argv.empty());
        const Result dflash = applied(shipped, facts("hrx", "qwen35", "dflash", 143));
        check("  nor for a DFlash drafter, which takes the p-min recipe's flag instead",
              dflash.count("--spec-draft-n-max") == 0 && dflash.arg("--spec-draft-p-min") == "0");
        const Result cpu = applied(shipped, facts("cpu", "qwen35", "mtp", 143));
        check("--device cpu gets none of it: the recipes stay HRX-scoped", cpu.argv.empty() && cpu.lines.empty());
        const Result other = applied(shipped, facts("hrx", "llama", "mtp", 143));
        check("  and another architecture with the same file type is left alone", other.argv.empty());
    }

    {   // value matching is strict: a scalar, a string or a float in the list is a typo, not a match
        onebit::Recipes r;
        check("match.file_type as a scalar is refused",
              !parses(R"({"recipes": [{"id": "ft", "match": {"file_type": 143}, "args": ["--threads", "7"], "measured": "test"}]})", &r, &err) &&
                  err == "recipe ft: match.file_type is not a list");
        check("  a string in the list is refused",
              !parses(R"({"recipes": [{"id": "ft", "match": {"file_type": ["143"]}, "args": ["--threads", "7"], "measured": "test"}]})", &r, &err) &&
                  err == "recipe ft: match.file_type holds a non-integer");
        check("  a float is refused too (general.file_type is an integer in the file)",
              !parses(R"({"recipes": [{"id": "ft", "match": {"file_type": [143.5]}, "args": ["--threads", "7"], "measured": "test"}]})", &r, &err) &&
                  err == "recipe ft: match.file_type holds a non-integer");
        check("  an unknown match key is still an error",
              !parses(R"({"recipes": [{"id": "ft", "match": {"filetype": [143]}, "args": ["--threads", "7"], "measured": "test"}]})", &r, &err) &&
                  err == "recipe ft: unknown match key \"filetype\"");
        check("  a listed file type matches, an unlisted one and an absent (-1) one do not",
              parses(R"({"recipes": [{"id": "ft", "match": {"file_type": [143, 142]}, "args": ["--threads", "7"], "measured": "test"}]})", &r, &err) &&
                  applied(r, facts("hrx", "qwen35", "none", 143)).arg("--threads") == "7" &&
                  applied(r, facts("hrx", "qwen35", "none", 142)).arg("--threads") == "7" &&
                  applied(r, facts("hrx", "qwen35", "none", 39)).arg("--threads") == "" &&
                  applied(r, facts("hrx", "qwen35", "none", -1)).arg("--threads") == "");
        check("  needs_file_type() is true only for a set that names one (serve reads the header only then)",
              r.needs_file_type() && shipped.needs_file_type() && !onebit::Recipes().needs_file_type());
    }

    {   // the file order rule the docs state: the narrower recipe first wins the flag
        onebit::Recipes r;
        check("a narrower file_type recipe before the broad one wins, once",
              parses(R"({"recipes": [
                {"id": "narrow", "match": {"file_type": [143]}, "args": ["--spec-draft-n-max", "2"], "measured": "test"},
                {"id": "broad", "match": {"architecture": ["qwen35"]}, "args": ["--spec-draft-n-max", "3"], "measured": "test"}]})", &r, &err) &&
                  applied(r, facts("hrx", "qwen35", "mtp", 143)).arg("--spec-draft-n-max") == "2" &&
                  applied(r, facts("hrx", "qwen35", "mtp", 143)).count("--spec-draft-n-max") == 1 &&
                  applied(r, facts("hrx", "qwen35", "mtp", 39)).arg("--spec-draft-n-max") == "3");
    }

    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
