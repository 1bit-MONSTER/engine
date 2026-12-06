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

// engine#713 criterion 4 (app/hrx_runtime.h, docs/hrx.md "The HSA runtime"): the identity of the
// HSA runtime HRX will load - sha256 of a buffer, of a file, and the line that names both. Known
// FIPS 180-4 vectors, so the digest HRX prints can be checked against `sha256sum`. No GPU.
#include "hrx_runtime.h"

#include <sys/types.h>
#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

using namespace onebit;

static int failures = 0;

static void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

static std::string hex_of(const std::string& s) {
    return sha256_hex(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

int main() {
    // FIPS 180-4 / NIST vectors: the empty message, "abc", and the 56-byte two-block case.
    expect(hex_of("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
           "sha256(\"\")");
    expect(hex_of("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
           "sha256(\"abc\")");
    expect(hex_of("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
               "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
           "sha256(the 56-byte NIST message)");

    // A file hashes the same as its bytes, and an unreadable path says so instead of hashing air.
    const std::string path =
        std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/hrx_runtime_test.bin";
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f << "abc";
    }
    expect(sha256_file(path) == hex_of("abc"), "sha256_file: a real file hashes its bytes");
    std::remove(path.c_str());
    expect(sha256_file(path).empty(), "sha256_file: a missing file is \"\", not a digest");
    expect(sha256_file("/nonexistent/rocm/lib/libhsa-runtime64.so.1").empty(),
           "sha256_file: a missing runtime is \"\"");

    // The line HRX prints, and the unreadable variant that keeps HRX's intent visible.
    const std::string sha = "21a6682452e159cfcdc6bdc84676f6b7f9c1236f3a2957a97a2e7170889cdfa3";
    const std::string line = hrx_runtime_line("/opt/rocm-therock/lib/libhsa-runtime64.so.1", sha);
    expect(line == "HRX: HSA runtime /opt/rocm-therock/lib/libhsa-runtime64.so.1 sha256 " + sha,
           "hrx_runtime_line: path and sha256, nothing else (got \"" + line + "\")");
    const std::string unreadable = hrx_runtime_line("/gone/libhsa-runtime64.so.1", "");
    expect(unreadable ==
               "HRX: HSA runtime /gone/libhsa-runtime64.so.1 (unreadable: no sha256, HRX may fail to open it)",
           "hrx_runtime_line: an unreadable runtime says so (got \"" + unreadable + "\")");

    // engine#3919: which copy serve tries first, over fake directories - no GPU, no runtime, no /opt.
    // The image's pinned set wins whenever it is there, whatever a save layer left under /opt/rocm-therock.
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / ("hrx_libhsa_order_test." + std::to_string(getpid()));
    const fs::path pinned = root / "opt/1bit/libhsa";
    const fs::path therock = root / "opt/rocm-therock";
    const fs::path save_layer = therock / "lib/python3.14/site-packages/_rocm_sdk_devel/lib";
    fs::create_directories(pinned);
    fs::create_directories(save_layer);
    const auto touch = [](const fs::path& p) {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f << "not a real runtime";
    };
    touch(save_layer / "libhsa-runtime64.so.1");
    const auto cands = hrx_libhsa_candidates(pinned.string(), therock.string());
    const auto real = [](const std::string& p) {
        std::error_code ec;
        return fs::is_regular_file(p, ec);
    };
    expect(cands.size() == 2, "hrx_libhsa_candidates: the two fixed directories, a scan is serve's last resort");
    bool deeper = false;
    for (const auto& c : cands) deeper = deeper || c.path.find("site-packages") != std::string::npos;
    expect(!deeper, "hrx_libhsa_candidates: no SDK tree is a candidate (that is the engine#3919 fall-through)");

    // Only the save layer's SDK tree exists: neither fixed directory has one, so the candidates find nothing.
    expect(choose_hrx_libhsa(cands, real) == nullptr,
           "choose_hrx_libhsa: nothing when only a save layer's SDK tree has a runtime");

    // The fallback: /opt/rocm-therock's flat set, no pinned copy.
    fs::create_directories(therock / "lib");
    touch(therock / "lib/libhsa-runtime64.so.1");
    const HrxLibhsaSource* fallback = choose_hrx_libhsa(cands, real);
    expect(fallback && !fallback->pinned && fallback->path == (therock / "lib/libhsa-runtime64.so.1").string(),
           "choose_hrx_libhsa: /opt/rocm-therock when the pinned copy is missing");

    // Both present - the v2026.50 hardware run's layout - and the pinned one wins.
    touch(pinned / "libhsa-runtime64.so.1");
    const HrxLibhsaSource* chosen = choose_hrx_libhsa(cands, real);
    expect(chosen && chosen->pinned && chosen->path == (pinned / "libhsa-runtime64.so.1").string(),
           "choose_hrx_libhsa: the image's pinned runtime, with a save layer's tree beside the fallback");
    std::error_code ignored;
    fs::remove_all(root, ignored);

    // engine#3919: the note serve.log carries, asserted as strings - a swapped boolean or a dropped note must
    // fail here, not only in a reviewer's harness. The note takes the directory, so the fake tree above does
    // not have to be /opt/1bit.
    const std::string pinned_dir = "/opt/1bit/libhsa", therock_dir = "/opt/rocm-therock";
    expect(hrx_libhsa_note(cands[0], pinned_dir) == " (the image's pinned runtime)",
           "hrx_libhsa_note: the pinned copy says which copy it is");
    expect(hrx_libhsa_note(cands[1], pinned_dir) ==
               " (fallback: the pinned runtime under /opt/1bit/libhsa is missing)",
           "hrx_libhsa_note: the fallback says the pinned copy is missing");
    expect(hrx_libhsa_note(HrxLibhsaSource{therock_dir + "/lib/python3.14/site-packages/x/libhsa-runtime64.so.1", false},
                           pinned_dir, therock_dir) ==
               " (fallback: the pinned runtime under /opt/1bit/libhsa is missing), and this is the first one under "
               "/opt/rocm-therock",
           "hrx_libhsa_note: a scanned copy says it was scanned, and where");
    // ... and the join: serve prints hrx_runtime_line(path, sha256, note), so the note is part of the line.
    expect(hrx_runtime_line("/p/libhsa-runtime64.so.1", "ab12", " (the image's pinned runtime)") ==
               "HRX: HSA runtime /p/libhsa-runtime64.so.1 sha256 ab12 (the image's pinned runtime)",
           "hrx_runtime_line: the note is appended to the runtime's identity");
    expect(hrx_runtime_line("/p/libhsa-runtime64.so.1", "") ==
               "HRX: HSA runtime /p/libhsa-runtime64.so.1 (unreadable: no sha256, HRX may fail to open it)",
           "hrx_runtime_line: unreadable, and no note when the caller gave none");
    // ... and what serve says when nothing resolved names the pinned directory before the fallback.
    const std::string none = hrx_no_runtime_line(pinned_dir, therock_dir);
    expect(none.find("/opt/1bit/libhsa, /opt/rocm-therock)") != std::string::npos,
           "hrx_no_runtime_line: names the image's pinned directory, then the fallback");

    if (failures) return 1;
    std::printf("hrx_runtime: all checks passed\n");
    return 0;
}
