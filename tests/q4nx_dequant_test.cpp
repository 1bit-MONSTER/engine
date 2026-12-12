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
// engine#3848 item 3, step 3c (middle): `npu/gguf_dequant.cpp` must produce the values
// `gguf.quants.dequantize` produces for the same bytes, bit for bit.
//
// Eight types, one file pair each (tests/golden/q4nx_dequant): the bytes in, gguf-py's own f32 out.
// The load-bearing ones are the types the files this engine ships actually contain -- Qwen3-0.6B-Q4_K_M
// is F32 + Q4_K + Q6_K and nothing else -- and the two that are easiest to get backwards are pinned
// here rather than by eye: Q4_K's nibble order inside a 32-value group, and Q6_K's 2-bit high halves
// plus the scale that advances by 8 per 128-value half.
//
// The comparison is a BIT comparison, not a tolerance: a decoder that differs in the last mantissa bit
// has read a different block layout, and a repack that inherits that difference ships weights nobody
// measured.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "gguf_dequant.h"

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

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: q4nx_dequant_test <golden dir>\n");
        return 2;
    }
    const std::string dir = argv[1];

    // meta.tsv drives the arms, so a type added to the generator is tested without touching this file.
    std::ifstream meta(dir + "/meta.tsv");
    if (!meta) {
        fprintf(stderr, "q4nx_dequant_test: cannot read %s/meta.tsv\n", dir.c_str());
        return 2;
    }
    std::string line;
    int         types = 0;
    while (std::getline(meta, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        // name, ggml type, elements, block bytes, values
        std::string f[5];
        size_t      start = 0;
        for (int i = 0; i < 5; ++i) {
            const size_t tab = line.find('\t', start);
            f[i] = line.substr(start, tab == std::string::npos ? std::string::npos : tab - start);
            start = tab == std::string::npos ? line.size() : tab + 1;
        }
        const std::string name     = f[0];
        const uint32_t    type_id  = static_cast<uint32_t>(std::stoul(f[1]));
        const uint64_t    elements = std::stoull(f[2]);
        ++types;

        std::vector<uint8_t> blocks, want_raw;
        if (!read_file(dir + "/" + name + ".blocks.bin", blocks) ||
            !read_file(dir + "/" + name + ".f32.bin", want_raw)) {
            check(false, name + ": fixture files present");
            continue;
        }
        std::vector<float> want(want_raw.size() / 4);
        std::memcpy(want.data(), want_raw.data(), want.size() * 4);

        std::vector<float> got;
        std::string        err;
        const bool ok = q4nx::dequantize(type_id, blocks.data(), blocks.size(), elements, got, err);
        check(ok, name + ": dequantizes (" + err + ")");
        if (!ok) {
            continue;
        }
        check(got.size() == want.size(),
              name + ": " + std::to_string(want.size()) + " values (" + std::to_string(got.size()) + ")");
        size_t diff = 0;
        std::string first;
        for (size_t i = 0; i < got.size() && i < want.size(); ++i) {
            if (std::memcmp(&got[i], &want[i], 4) != 0) {
                if (diff == 0) {
                    char buf[128];
                    snprintf(buf, sizeof(buf), "value %zu: %.9g vs gguf's %.9g", i, double(got[i]),
                             double(want[i]));
                    first = buf;
                }
                ++diff;
            }
        }
        check(diff == 0, name + ": every value matches gguf.quants.dequantize bit for bit (" +
                            (diff == 0 ? std::string("identical") : std::to_string(diff) + " differ, " + first) + ")");
    }
    check(types >= 8, "the golden covers every type this module claims (" + std::to_string(types) + ")");

    // The refusals: a type that is not decoded (Q5_0 = 6, Q2_K = 10), a byte count that is not whole
    // blocks, and a type the layout map does not know. Each must name what is wrong.
    {
        std::vector<float> got;
        std::string        err;
        check(!q4nx::dequantize(6, nullptr, 0, 32, got, err), "Q5_0 is refused");
        check(err.find("ggml type 6") != std::string::npos, "the refusal names the type number (" + err + ")");
        std::vector<uint8_t> short_blocks(10, 0);
        check(!q4nx::dequantize(q4nx::kTypeQ4_0, short_blocks.data(), short_blocks.size(), 32, got, err),
              "a short block array is refused");
        check(err.find("18-byte blocks") != std::string::npos, "the refusal names the block size (" + err + ")");
        check(!q4nx::dequantize(q4nx::kTypeQ4_K, short_blocks.data(), short_blocks.size(), 200, got, err),
              "an element count that is not whole 256-value blocks is refused");
        uint64_t be = 0, bb = 0;
        check(q4nx::dequant_layout(q4nx::kTypeQ4_K, be, bb, err) && be == 256 && bb == 144,
              "Q4_K is 256 values in 144 bytes");
        check(q4nx::dequant_layout(q4nx::kTypeQ6_K, be, bb, err) && be == 256 && bb == 210,
              "Q6_K is 256 values in 210 bytes");
    }

    printf("\n%d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
