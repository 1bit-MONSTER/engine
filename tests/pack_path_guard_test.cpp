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

// pack_path_guard_test: where a DOWNLOADED PACK's `location` may point (npu/path_guard.h).
//
// This is the test for the path-injection fix in npu/pack_import.cpp and npu/audio_exec.cpp. Those sites
// used to do `dir + "/" + t.location` with `t.location` straight out of the pack's graph, so a pack could
// name "../../../home/<user>/.ssh/id_ed25519" and the importer would map it and copy its bytes into the
// container the user then ships on. Every one of those joins now goes through pack_file_path(), and the
// cases below are the ones that must come back empty: absolute, `..` in any position, drive letters,
// backslashes, empty components and the empty string.
//
// The last arm is the one that makes this more than a string test: it puts a real file OUTSIDE the pack
// directory and checks that no accepted location can reach it -- the refusal is a property of the joined
// path, not of whether somebody happens to have a file there.
#include "path_guard.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "tmp_root.h"   // scratch goes on disk, not in tmpfs (engine#2029)

namespace fs = std::filesystem;
using onebit::npu::is_plain_filename;
using onebit::npu::pack_file_path;
using onebit::npu::pack_relative_path;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
}

// A location that a real ONNX exporter writes: one or more ordinary components, no traversal.
void test_accepted() {
    const char* ok[] = {
        "embedding.onnx.data",
        "model.onnx.data",
        "sub/weights.bin",
        "onnx/model.onnx_data",
        "a/b/c.bin",
        "weights.v2.bin",
        "..hidden",          // a name that merely STARTS with dots is not a traversal
        "a..b",
    };
    for (const char* p : ok) check(pack_relative_path(p).has_value(), std::string("accepted: ") + p);
    // Accepted paths come back unchanged: the importer's own error text and cache keys are built from them.
    check(pack_relative_path("sub/weights.bin") == std::optional<std::string>("sub/weights.bin"),
          "an accepted location keeps its exact spelling");
}

// The traversal itself, in every form the fs::path join would have honoured.
void test_refused() {
    const char* bad[] = {
        "",                       // no location at all
        ".",
        "..",
        "../x",
        "../../etc/passwd",
        "../../../../home/user/.ssh/id_ed25519",
        "a/../../b",
        "sub/../../../x.onnx.data",
        "/etc/passwd",            // absolute
        "//etc/passwd",
        "C:evil.onnx.data",       // drive-relative
        "c:/windows/x",
        "a\\..\\..\\b",           // a Windows separator, accepted by some APIs on some hosts
        "..\\x",
        "a//b",                   // empty component
        "a/",                     // trailing separator
        "a/./b",
        "./x",
    };
    for (const char* p : bad) check(!pack_relative_path(p).has_value(), std::string("refused: ") + p);
    // control characters have no business in a file name and corrupt the log lines that quote it
    check(!pack_relative_path(std::string("a\nb")).has_value(), "refused: an embedded newline");
    check(!pack_relative_path(std::string("a\0b", 3)).has_value(), "refused: an embedded NUL");
}

// The env-named ELF override (NPU_I8_SEALED_PREFILL_ELF) is a bare file name in the kernel directory.
void test_plain_filename() {
    check(is_plain_filename("blk_main_pb16i.elf"), "a bare ELF name is accepted");
    for (const char* p : {"", ".", "..", "../x.elf", "a/b.elf", "/abs.elf", "a\\b.elf", "C:x.elf"})
        check(!is_plain_filename(p), std::string("not a plain file name: ") + p);
}

// The join keeps the caller's root spelling and puts exactly one separator between root and location.
void test_join() {
    check(pack_file_path("/packs/qwen", "model.onnx.data") == std::optional<std::string>("/packs/qwen/model.onnx.data"),
          "join: absolute root");
    check(pack_file_path("/packs/qwen/", "model.onnx.data") == std::optional<std::string>("/packs/qwen/model.onnx.data"),
          "join: a root that already ends in a separator does not double it");
    check(pack_file_path("qwen", "sub/w.bin") == std::optional<std::string>("qwen/sub/w.bin"),
          "join: a relative root stays relative (the importer's messages assume it)");
    check(pack_file_path("", "model.onnx.data") == std::optional<std::string>("model.onnx.data"),
          "join: no root means no join");
    check(!pack_file_path("/packs/qwen", "../secret").has_value(), "join: a traversal is refused before the join");
}

// A file really outside the pack directory, and no accepted location that reaches it.
void test_cannot_reach_outside(const std::string& root) {
    const fs::path pack = fs::path(root) / "traversal-pack";
    fs::remove_all(pack);
    fs::create_directories(pack);
    const fs::path secret = fs::path(root) / "outside-secret.bin";
    std::ofstream(secret) << "not yours\n";

    // The two spellings that a pack in `pack/` would use to reach `outside-secret.bin`, plus one that has to
    // climb through a subdirectory (the real pack's embedding graph declares its data in `embedding/`).
    for (const char* loc : {"../outside-secret.bin", "../../outside-secret.bin", "embedding/../../outside-secret.bin"}) {
        const std::optional<std::string> joined = pack_file_path(pack.string(), loc);
        check(!joined.has_value(), std::string("no path for ") + loc);
        if (joined) {
            check(!fs::exists(*joined), std::string("and none that exists for ") + loc);
        }
    }
    // Control: the same join for a legitimate side file resolves inside the pack, so the arm above is not
    // passing because every join is empty.
    std::ofstream(pack / "model.onnx.data") << "weights\n";
    const std::optional<std::string> good = pack_file_path(pack.string(), "model.onnx.data");
    check(good && fs::exists(*good), "control: a legitimate side file resolves inside the pack");
    check(good && fs::weakly_canonical(*good).string().rfind(fs::weakly_canonical(pack).string(), 0) == 0,
          "control: and it canonicalises inside the pack directory");
    // Contrast: the join the importer used before this guard (`dir + "/" + location`) really does reach the file
    // outside the pack, so the refusals above are testing the guard and not an unreachable fixture.
    check(fs::exists(pack.string() + "/" + "../outside-secret.bin"),
          "contrast: the pre-guard join reached the file outside the pack (the bug this guards)");
    fs::remove_all(pack);
    fs::remove(secret);
}

}  // namespace

int main() {
    test_accepted();
    test_refused();
    test_plain_filename();
    test_join();
    test_cannot_reach_outside(::onebit::test::tmp_root().string());
    std::printf("%s\n", failures ? "FAILED" : "pack_path_guard: ok");
    return failures ? 1 : 0;
}
