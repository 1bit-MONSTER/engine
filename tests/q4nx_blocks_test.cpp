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
// engine#3848 item 3, step 3c (front): `npu/q4nx_blocks.cpp` must reproduce the converter's bytes.
//
// The gate is `tools/q4nx_pack.py` + `tools/gguf_to_q4nx.py` themselves: tests/golden/q4nx_blocks holds
// one 32 x 256 matrix, the converter's `quantize_q4_1` parts for it, the TILED bytes (so the parts and
// the existing tiler are gated together, not separately), and — for the exact types — blocks the gguf
// package quantised plus the converter's splits of them.
//
// The ordering that matters and that this catches: `quantize_q4_1` rounds scale and zero to BF16 and
// then computes the codes against the ROUNDED pair. Computing codes against the f32 scale first gives
// the same scale/zero and up to one code of difference wherever the rounding crossed a boundary.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "q4nx_blocks.h"
#include "pack_import.h"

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

std::vector<float> as_floats(const std::vector<uint8_t> & raw) {
    std::vector<float> out(raw.size() / 4);
    if (!out.empty()) {
        std::memcpy(out.data(), raw.data(), out.size() * 4);
    }
    return out;
}

// The first difference, for a message that says where and what rather than only "differs".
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

std::string first_diff_f(const std::vector<float> & got, const std::vector<float> & want) {
    if (got.size() != want.size()) {
        return "size " + std::to_string(got.size()) + " vs " + std::to_string(want.size());
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::memcmp(&got[i], &want[i], 4) != 0) {
            char buf[128];
            snprintf(buf, sizeof(buf), "group %zu: %.9g vs %.9g", i, double(got[i]), double(want[i]));
            return buf;
        }
    }
    return "identical";
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: q4nx_blocks_test <golden dir>\n");
        return 2;
    }
    const std::string dir  = argv[1];
    const uint64_t    n    = 32;
    const uint64_t    k    = 256;

    std::vector<uint8_t> raw_w, raw_codes, raw_scale, raw_zero, raw_tiles;
    if (!read_file(dir + "/w.f32", raw_w) || !read_file(dir + "/q4_1.codes.bin", raw_codes) ||
        !read_file(dir + "/q4_1.scale.bin", raw_scale) || !read_file(dir + "/q4_1.zero.bin", raw_zero) ||
        !read_file(dir + "/q4_1.tiles.bin", raw_tiles)) {
        fprintf(stderr, "q4nx_blocks_test: missing fixture files under %s\n", dir.c_str());
        return 2;
    }
    const std::vector<float> w = as_floats(raw_w);
    check(w.size() == n * k, "the fixture is 32 x 256 f32 (" + std::to_string(w.size()) + " values)");

    // 1. quantize_q4_1: codes, scale and zero, byte for byte
    q4nx::Parts parts;
    std::string err;
    check(q4nx::quantize_q4_1(w, n, k, parts, err), "quantize_q4_1 succeeds (" + err + ")");
    check(parts.codes == raw_codes, "codes match the converter (" + first_diff(parts.codes, raw_codes) + ")");
    const std::vector<float> want_scale = as_floats(raw_scale);
    const std::vector<float> want_zero  = as_floats(raw_zero);
    check(parts.scale == want_scale || first_diff_f(parts.scale, want_scale) == "identical",
          "scale matches the converter, bf16 rounding included (" + first_diff_f(parts.scale, want_scale) + ")");
    check(parts.zero == want_zero || first_diff_f(parts.zero, want_zero) == "identical",
          "zero matches the converter (" + first_diff_f(parts.zero, want_zero) + ")");

    // 2. the parts go through the EXISTING tiler and land on the converter's bytes: the front and back
    // halves of encode() are gated together, not one each
    onebit::npu::pack_import::Q4 q;
    q.N = int(n);
    q.K = int(k);
    q.block = 32;
    q.codes = parts.codes;
    q.scale = parts.scale;
    q.zero  = parts.zero;
    std::vector<uint8_t> tiled;
    long long inexact = 0;
    onebit::npu::pack_import::tile_q4_1(q, tiled, &inexact);
    check(tiled.size() == raw_tiles.size(),
          "the tiler writes " + std::to_string(raw_tiles.size()) + " bytes (" + std::to_string(tiled.size()) + ")");
    check(tiled == raw_tiles, "the tiled bytes match tools/q4nx_pack.tiles() (" + first_diff(tiled, raw_tiles) + ")");

    // 3. the exact splits, on blocks the gguf package quantised
    for (const auto & c : {std::make_pair(std::string("q4_0"), int(0)), std::make_pair(std::string("q4_1"), int(1))}) {
        const std::string name = c.first;
        std::vector<uint8_t> blocks, want_c, want_s, want_z;
        if (!read_file(dir + "/" + name + ".blocks.bin", blocks) ||
            !read_file(dir + "/" + name + ".split.codes.bin", want_c) ||
            !read_file(dir + "/" + name + ".split.scale.bin", want_s) ||
            !read_file(dir + "/" + name + ".split.zero.bin", want_z)) {
            check(false, name + ": fixture files present");
            continue;
        }
        q4nx::Parts sp;
        const bool ok = c.second == 0 ? q4nx::split_q4_0(blocks, n, k, sp, err)
                                      : q4nx::split_q4_1(blocks, n, k, sp, err);
        check(ok, name + ": split succeeds (" + err + ")");
        check(sp.codes == want_c, name + ": codes match the converter (" + first_diff(sp.codes, want_c) + ")");
        const std::vector<float> ws = as_floats(want_s), wz = as_floats(want_z);
        check(first_diff_f(sp.scale, ws) == "identical", name + ": scale matches the converter (" + first_diff_f(sp.scale, ws) + ")");
        check(first_diff_f(sp.zero, wz) == "identical", name + ": zero matches the converter (" + first_diff_f(sp.zero, wz) + ")");
    }

    // 3b. Q4_K: 8 rows x 512 columns, two 256-wide blocks per row. The two things that are easy to get
    // wrong are pinned by this arm rather than by a comment: the 6-bit scale/min pairs packed across a
    // 12-byte field, and the code order inside a 32-byte chunk -- each chunk's 32 LOW nibbles land at
    // c*64 + 0..31 and its 32 HIGH nibbles at c*64 + 32..63, i.e. the lows then the highs, which is NOT
    // the Q4_0/Q4_1 walk (those read 16 lows then 16 highs per 32-column group, because their chunk is
    // half as wide). My first split_q4_k interleaved low/high per byte and the golden caught it at code
    // byte 1; a reader who "fixes" this file toward Q4_0's order should expect the golden to fail.
    {
        std::vector<uint8_t> blocks_k, want_c, want_s, want_z;
        if (!read_file(dir + "/q4_k.blocks.bin", blocks_k) || !read_file(dir + "/q4_k.split.codes.bin", want_c) ||
            !read_file(dir + "/q4_k.split.scale.bin", want_s) || !read_file(dir + "/q4_k.split.zero.bin", want_z)) {
            check(false, "q4_k: fixture files present");
        } else {
            q4nx::Parts kp;
            const uint64_t kn = 8, kk = 512;
            const bool ok = q4nx::split_q4_k(blocks_k, kn, kk, kp, err);
            check(ok, "q4_k: split succeeds (" + err + ")");
            check(kp.codes == want_c, "q4_k: codes match the converter (" + first_diff(kp.codes, want_c) + ")");
            const std::vector<float> ks = as_floats(want_s), kz = as_floats(want_z);
            check(first_diff_f(kp.scale, ks) == "identical",
                  "q4_k: scale matches the converter, 6-bit pair unpack included (" + first_diff_f(kp.scale, ks) + ")");
            check(first_diff_f(kp.zero, kz) == "identical",
                  "q4_k: zero matches the converter (" + first_diff_f(kp.zero, kz) + ")");
            q4nx::Parts bad;
            check(!q4nx::split_q4_k(blocks_k, kn, 384, bad, err), "q4_k: a k that is not a multiple of 256 is refused");
        }
    }

    // 4. bf16: the rounding and the carry that makes it matter. 1 + 2^-8 is exactly halfway between two
    // bf16 values and rounds to even (1.0); 1 + 3*2^-8 rounds up past the tie; and a value whose mantissa
    // is all ones carries into the exponent instead of producing a sig of 0 with the old exponent.
    check(q4nx::from_bf16(q4nx::bf16_bits(1.0f)) == 1.0f, "bf16(1.0) round-trips");
    check(q4nx::bf16_bits(1.0f) == 0x3f80, "bf16(1.0) is 0x3f80");
    check(q4nx::from_bf16(q4nx::bf16_bits(1.0f + 1.0f / 256.0f)) == 1.0f,
          "bf16(1 + 2^-8) rounds to even, i.e. 1.0");
    check(q4nx::from_bf16(q4nx::bf16_bits(1.0f + 3.0f / 256.0f)) > 1.0f, "bf16(1 + 3*2^-8) rounds up");
    {
        // 0x3f7fffff: the largest f32 below 1.0 -- rounding it must carry into the exponent and give 1.0
        const float just_below_one = [] {
            uint32_t u = 0x3f7fffffu;
            float    f;
            std::memcpy(&f, &u, 4);
            return f;
        }();
        check(q4nx::from_bf16(q4nx::bf16_bits(just_below_one)) == 1.0f,
              "bf16 of the largest f32 below 1.0 carries into the exponent");
    }
    check(q4nx::f16_to_f32(0x3c00) == 1.0f, "f16 0x3c00 is 1.0");
    check(q4nx::f16_to_f32(0xbc00) == -1.0f, "f16 0xbc00 is -1.0");
    check(q4nx::f16_to_f32(0x3555) == 0.333251953125f, "f16 0x3555 is 1/3");
    check(q4nx::f16_to_f32(0x0001) == 5.9604644775390625e-08f, "f16 subnormal 0x0001 is 2^-24");

    // 5. the refusals: a group that is not whole, a block array that is not the size the shape implies
    {
        q4nx::Parts bad;
        check(!q4nx::quantize_q4_1(w, n, k - 1, bad, err), "a k that is not a multiple of 32 is refused");
        check(err.find("multiple of 32") != std::string::npos, "the refusal says so (" + err + ")");
        std::vector<uint8_t> short_blocks(raw_tiles.begin(), raw_tiles.begin() + 100);
        check(!q4nx::split_q4_0(short_blocks, n, k, bad, err), "a short block array is refused");
        check(err.find("18-byte blocks") != std::string::npos, "the refusal names the block size (" + err + ")");
    }

    printf("\n%d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
