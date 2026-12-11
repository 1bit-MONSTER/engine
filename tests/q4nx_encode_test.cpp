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
// tests/q4nx_encode_test.cpp -- npu/q4nx_encode.cpp against the Python it replaces (engine#3848 item 3).
//
// The golden was produced by the tree's own converter, not by this port:
//
//   python3 - <<'PY'
//   import numpy as np, sys; sys.path.insert(0, "tools")
//   from q4nx_pack import quantize_q8, tiles_q8
//   N, K = 32, 256
//   r, c = np.arange(N)[:, None], np.arange(K)[None, :]
//   w = (((r*37 + c*91) % 511) - 255).astype(np.float32)/np.float32(16.0) * (np.float32(1) + (c % 5).astype(np.float32))
//   open("q8_32x256.bin","wb").write(tiles_q8(*quantize_q8(w)).astype(np.uint8).tobytes())
//   PY
//
// The input is integer-derived so both sides build the same f32 bits without a libm call in the way
// (values are exact multiples of 1/16 below 2^24), and the golden is the whole 8704-byte chunk: a
// single differing bf16 bit or one code one step off fails the SHA-256. Then the chunk is decoded by
// the C++ decoder the forward uses (`q4nx_dequant_tile_q8`) and its error against the input is bounded,
// so a self-consistent-but-wrong byte order cannot pass by matching itself.
#include "../npu/q4nx.h"
#include "../npu/q4nx_encode.h"

#include "hrx_runtime.h"  // the one SHA-256 implementation, shared with serve's runtime line

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::vector<uint8_t> out;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return out;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n > 0) {
        out.resize(size_t(n));
        if (std::fread(out.data(), 1, size_t(n), f) != size_t(n)) out.clear();
    }
    std::fclose(f);
    return out;
}

// The same integer-derived tensor the golden was made from.
std::vector<float> make_input(int n, int k) {
    std::vector<float> w(size_t(n) * size_t(k));
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < k; ++c) {
            const int v = ((r * 37 + c * 91) % 511) - 255;
            w[size_t(r) * size_t(k) + size_t(c)] = float(v) / 16.0f * (1.0f + float(c % 5));
        }
    }
    return w;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "tests/golden/q4nx_encode";
    const std::string bin = dir + "/q8_32x256.bin";
    const std::string in_f32 = dir + "/q8_32x256.in.f32";

    const std::vector<uint8_t> golden = read_file(bin);
    if (golden.size() != onebit::npu::q4nx::q8_chunk_bytes()) {
        std::printf("FAIL golden %s: %zu bytes (want %zu)\n", bin.c_str(), golden.size(),
                    onebit::npu::q4nx::q8_chunk_bytes());
        return 1;
    }

    const std::vector<float> w = make_input(32, 256);
    // The golden's own input, so a change to make_input() cannot quietly move the goalposts.
    const std::vector<uint8_t> in_ref = read_file(in_f32);
    if (in_ref.size() == w.size() * sizeof(float)) {
        check(std::memcmp(in_ref.data(), w.data(), in_ref.size()) == 0,
              "the reconstructed input is bit-identical to the golden's input");
    }

    std::vector<uint8_t> chunk;
    onebit::npu::q4nx::encode_q8_tiles(w.data(), 32, 256, chunk);
    check(chunk.size() == golden.size(), "one 32x256 tensor is one 8704-byte chunk");

    const std::string got = onebit::sha256_hex(chunk.data(), chunk.size());
    const std::string want = onebit::sha256_hex(golden.data(), golden.size());
    check(got == want, "the chunk is byte-identical to tools/q4nx_pack.py (" + got.substr(0, 16) + ")");
    if (got != want) {
        for (size_t i = 0; i < chunk.size(); ++i) {
            if (chunk[i] != golden[i]) {
                std::printf("     first difference at byte %zu: got 0x%02x want 0x%02x\n", i, chunk[i],
                            golden[i]);
                break;
            }
        }
    }

    // Four tiles in a 64 x 512 tensor are four chunks in tile order (rt, kt) row-major. Only the (0,0) chunk repeats
    // the 32 x 256 input; the others cover different rows/columns, so they must differ -- a tiler that wrote every
    // tile from the first one would pass a count check and fail this one.
    std::vector<float> big = make_input(64, 512);
    std::vector<uint8_t> four;
    onebit::npu::q4nx::encode_q8_tiles(big.data(), 64, 512, four);
    check(four.size() == 4 * golden.size(), "64x512 is four chunks (rt 2, kt 2)");
    check(std::memcmp(four.data(), golden.data(), golden.size()) == 0,
          "the (0,0) chunk of the larger tensor is the same chunk");
    check(std::memcmp(four.data() + golden.size(), golden.data(), golden.size()) != 0,
          "the (0,1) chunk covers other columns and differs");
    check(std::memcmp(four.data() + 2 * golden.size(), golden.data(), golden.size()) != 0,
          "the (1,0) chunk covers other rows and differs");

    // Decode what we encoded with the forward's own decoder: an error bound catches a byte order that
    // happens to be self-consistent (the 35B's Q8 layout decodes correctly here, the k*32+r one).
    std::vector<float> dec(32 * 256, 0.0f);
    onebit::npu::q4nx::dequant_tile(onebit::npu::q4nx::Chunk::Q8, chunk.data(), dec.data(), 256);
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < dec.size(); ++i) {
        const double d = double(dec[i]) - double(w[i]);
        num += d * d;
        den += double(w[i]) * double(w[i]);
    }
    const double rel = den > 0 ? std::sqrt(num / den) : 0.0;
    std::printf("     decoded rel rms %.4f\n", rel);
    check(rel < 0.02, "the chunk decodes back within 2 % rms of the input (8-bit)");

    // Shapes the tiler cannot serve throw rather than silently reordering a partial tile.
    bool threw = false;
    try {
        std::vector<uint8_t> bad;
        std::vector<float> odd(size_t(31) * 256, 0.0f);
        onebit::npu::q4nx::encode_q8_tiles(odd.data(), 31, 256, bad);
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "N % 32 != 0 is refused");
    threw = false;
    try {
        std::vector<uint8_t> bad;
        std::vector<float> odd(size_t(32) * 260, 0.0f);
        onebit::npu::q4nx::encode_q8_tiles(odd.data(), 32, 260, bad);
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "K % 256 != 0 is refused");

    std::printf("%s q4nx_encode_test\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
