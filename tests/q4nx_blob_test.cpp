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
// engine#3848 item 3, step 3c (back): `npu/q4nx_blob.cpp` must produce the bytes
// `tools/gguf_to_q4nx.py`'s `encode()` produces, for every path the packer can take.
//
// `encode()` is where the earlier slices meet -- the split, the dequantiser, the re-quantiser, the tiler
// and the Q8 encoder -- so a single wrong piece shows up here and nowhere else. The golden
// (tests/golden/q4nx_blob) is one input tensor and one expected blob per case, all made by calling that
// function: bf16 from F32/BF16/Q4_K, exact tiles from Q4_0/Q4_1/Q4_K, re-quantised tiles from F32/Q6_K,
// an expert stack, and Q8 chunks from F32/Q6_K.
//
// The comparison is exact bytes on all ten, plus the converter's own `exact` flag for each -- a case that
// silently took the re-quantise path when the converter split it would otherwise still "pass" on size.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "gguf_dequant.h"  // kTypeQ4_K/kTypeF32, the GGML type numbers
#include "q4nx_blob.h"

namespace {

int g_fail   = 0;
int g_checks = 0;

void check(bool ok, const std::string & what) {
    ++g_checks;
    if (!ok) {
        fprintf(stderr, "FAIL %s\n", what.c_str());
        ++g_fail;
    } else {
        printf("ok   %s\n", what.c_str());
    }
}

bool read_file(const std::string & path, std::vector<uint8_t> & out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

std::string first_diff(const std::vector<uint8_t> & got, const std::vector<uint8_t> & want) {
    if (got.size() != want.size()) {
        return "size " + std::to_string(got.size()) + " vs " + std::to_string(want.size());
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != want[i]) {
            return "byte " + std::to_string(i) + ": " + std::to_string(int(got[i])) + " vs " +
                   std::to_string(int(want[i]));
        }
    }
    return "identical";
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: q4nx_blob_test <golden dir>\n");
        return 2;
    }
    const std::string dir = argv[1];

    std::ifstream meta(dir + "/meta.tsv");
    if (!meta) {
        fprintf(stderr, "q4nx_blob_test: cannot read %s/meta.tsv\n", dir.c_str());
        return 2;
    }
    std::string line;
    int         cases = 0, exact_cases = 0, requant_cases = 0;
    while (std::getline(meta, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        // name, ggml type, rows, cols, kind, chunk, exact, bytes
        std::string f[8];
        size_t      start = 0;
        for (int i = 0; i < 8; ++i) {
            const size_t tab = line.find('\t', start);
            f[i] = line.substr(start, tab == std::string::npos ? std::string::npos : tab - start);
            start = tab == std::string::npos ? line.size() : tab + 1;
        }
        const std::string name  = f[0];
        const uint32_t    type  = static_cast<uint32_t>(std::stoul(f[1]));
        const uint64_t    rows  = std::stoull(f[2]);
        const uint64_t    cols  = std::stoull(f[3]);
        q4nx::Kind        kind;
        if (!q4nx::kind_from_name(f[4], kind)) {
            check(false, name + ": kind '" + f[4] + "' is one of the three");
            continue;
        }
        const uint64_t chunk = std::stoull(f[5]);
        const bool     want_exact = f[6] == "1";
        ++cases;
        if (want_exact) {
            ++exact_cases;
        } else {
            ++requant_cases;
        }

        std::vector<uint8_t> in, want;
        if (!read_file(dir + "/" + name + ".in.bin", in) || !read_file(dir + "/" + name + ".out.bin", want)) {
            check(false, name + ": fixture files present");
            continue;
        }
        q4nx::Encoded got;
        std::string   err;
        const bool ok = q4nx::encode_tensor(type, in.data(), in.size(), rows, cols, kind, chunk, got, err);
        check(ok, name + ": encodes (" + err + ")");
        if (!ok) {
            continue;
        }
        check(got.bytes == want, name + ": blob bytes match encode() (" + first_diff(got.bytes, want) + ")");
        check(got.exact == want_exact,
              name + ": the converter's `exact` flag is reproduced (" + (got.exact ? "exact" : "re-quantised") + ")");
    }
    check(cases >= 10, "the golden carries every path (" + std::to_string(cases) + " cases)");
    check(exact_cases >= 5 && requant_cases >= 4,
          "the golden covers both the split and the re-quantise paths (" + std::to_string(exact_cases) +
              " exact, " + std::to_string(requant_cases) + " re-quantised)");

    // The refusals: a type this module cannot decode at all, and a geometry that does not match the data.
    {
        std::vector<uint8_t> in(64, 0);
        q4nx::Encoded        got;
        std::string          err;
        // I8 (24) is a float-free type this repack never decodes: the refusal arm for a type the
        // decoder does not know. (Q5_0 = 6 used to be the example; it is decoded since all quants.)
        check(!q4nx::encode_tensor(24, in.data(), in.size(), 32, 32, q4nx::Kind::tiles, q4nx::kTile, got, err),
              "an undecodable type is refused");
        check(err.find("ggml type 24") != std::string::npos, "the refusal names the type (" + err + ")");
        check(!q4nx::encode_tensor(q4nx::kTypeQ4_K, in.data(), in.size(), 32, 256, q4nx::Kind::tiles,
                                   q4nx::kTile, got, err),
              "a byte count that is not the geometry's is refused");
        check(err.find("144-byte blocks") != std::string::npos, "the refusal names the block size (" + err + ")");
        check(!q4nx::encode_tensor(q4nx::kTypeF32, in.data(), in.size(), 0, 32, q4nx::Kind::tiles,
                                   q4nx::kTile, got, err),
              "a zero dimension is refused");
    }

    printf("\n%d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
