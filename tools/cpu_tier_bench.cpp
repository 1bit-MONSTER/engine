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
// cpu_tier_bench: which int8 dot-product tier THIS machine actually wins on, at a MoE expert's real shape (engine#4168).
//
// The engine chooses which experts are resident (`moe/expert_cache.cpp`), but the arithmetic of a resident expert comes
// from llama.cpp's CPU kernels, whose path is fixed by the build's `CPU_X86` feature detection -- nothing measures the
// alternatives on the machine it is about to run on. ExLlamaV3 runs a ~1 s mini-benchmark of every SIMD tier it supports
// at startup and keeps the winner; this is the measurement half of that idea for us, standalone (no ggml, no model, no
// device): the same u8 x i8 dot product over the shapes an expert's gate/up/down use, once per tier this CPU reports.
//
//   cpu_tier_bench                       measure the tiers at the default expert shape (K=2048 N=8192) and print the winner
//   cpu_tier_bench --dims KxN --reps N   another shape / repeat count
//   cpu_tier_bench --self-test           check every available tier is bit-exact against the scalar reference, and that the
//                                        choice is the fastest MEASURED tier; nothing is timed for a threshold
//
// Exit: 0 ok, 1 a tier disagrees with the scalar reference or the choice is not the fastest, 2 usage, 77 no AVX2 here.
// The tiers compute the SAME thing (uint8 activations x int8 weights, as llama.cpp's Q8 path does), so they are directly
// comparable and every one is checked against the scalar sum rather than against another vector tier.
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

int32_t dot_scalar(const uint8_t* a, const int8_t* b, int k) {
    int32_t s = 0;
    for (int i = 0; i < k; ++i) s += int32_t(a[i]) * int32_t(b[i]);
    return s;
}

// "Plain AVX2": no VNNI op, so the products are widened and summed in 16-bit lanes. This is the tier a machine without
// VNNI pays for, and it is deliberately the slowest: it is what the choice is measured against.
__attribute__((target("avx2"))) int32_t dot_avx2(const uint8_t* a, const int8_t* b, int k) {
    __m256i acc = _mm256_setzero_si256();
    const __m128i zero = _mm_setzero_si128();
    int i = 0;
    for (; i + 16 <= k; i += 16) {
        const __m128i au = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i bs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m256i a16 = _mm256_cvtepu8_epi16(au);
        const __m256i b16 = _mm256_cvtepi8_epi16(bs);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a16, b16));
        (void) zero;
    }
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
    int32_t s = 0;
    for (int t = 0; t < 8; ++t) s += lanes[t];
    for (; i < k; ++i) s += int32_t(a[i]) * int32_t(b[i]);
    return s;
}

// AVX-VNNI (256-bit): vpdpbusd accumulates four products per lane per instruction.
__attribute__((target("avxvnni,avx2"))) int32_t dot_vnni256(const uint8_t* a, const int8_t* b, int k) {
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= k; i += 32) {
        const __m256i au = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i bs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        acc = _mm256_dpbusd_epi32(acc, au, bs);
    }
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
    int32_t s = 0;
    for (int t = 0; t < 8; ++t) s += lanes[t];
    for (; i < k; ++i) s += int32_t(a[i]) * int32_t(b[i]);
    return s;
}

// AVX512-VNNI (512-bit): the same instruction at twice the width.
__attribute__((target("avx512vnni,avx512f"))) int32_t dot_vnni512(const uint8_t* a, const int8_t* b, int k) {
    __m512i acc = _mm512_setzero_si512();
    int i = 0;
    for (; i + 64 <= k; i += 64) {
        const __m512i au = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
        const __m512i bs = _mm512_loadu_si512(reinterpret_cast<const void*>(b + i));
        acc = _mm512_dpbusd_epi32(acc, au, bs);
    }
    alignas(64) int32_t lanes[16];
    _mm512_store_si512(reinterpret_cast<void*>(lanes), acc);
    int32_t s = 0;
    for (int t = 0; t < 16; ++t) s += lanes[t];
    for (; i < k; ++i) s += int32_t(a[i]) * int32_t(b[i]);
    return s;
}

struct Tier {
    const char* name;
    int32_t (*fn)(const uint8_t*, const int8_t*, int);
};

const Tier kTierAvx2 = {"avx2", dot_avx2};
const Tier kTierVnni256 = {"avxvnni", dot_vnni256};
const Tier kTierVnni512 = {"avx512vnni", dot_vnni512};

double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    int K = 2048, N = 8192, reps = 0;
    bool self_test = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "cpu_tier_bench: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--dims") {
            const std::string v = next();
            if (std::sscanf(v.c_str(), "%dx%d", &K, &N) != 2 || K <= 0 || N <= 0) {
                std::fprintf(stderr, "cpu_tier_bench: --dims wants KxN, got %s\n", v.c_str());
                return 2;
            }
        } else if (a == "--reps") {
            reps = std::stoi(next());
        } else if (a == "--self-test") {
            self_test = true;
        } else if (a == "--help" || a == "-h") {
            std::printf("usage: cpu_tier_bench [--dims KxN] [--reps N] [--self-test]\n");
            return 0;
        } else {
            std::fprintf(stderr, "cpu_tier_bench: unknown option %s\n", a.c_str());
            return 2;
        }
    }
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2")) {
        std::printf("cpu_tier_bench: this CPU reports no AVX2, so there is no tier to choose between\n");
        return 77;   // a skip, not a pass: the choice this tool exists for cannot be made here
    }

    // The same data for every tier: uint8 activations x int8 weights, which is llama.cpp's Q8 product.
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> u8d(0, 255), i8d(-127, 127);
    std::vector<uint8_t> act(static_cast<size_t>(K));
    std::vector<int8_t> wt(static_cast<size_t>(K) * static_cast<size_t>(N));
    for (auto& x : act) x = uint8_t(u8d(rng));
    for (auto& x : wt) x = int8_t(i8d(rng));

    // `__builtin_cpu_supports` takes a string LITERAL, so each tier is asked for by name here rather than through the
    // table: a table-driven probe does not compile, and a compiled-out tier must never be advertised.
    std::vector<const Tier*> avail;
    if (__builtin_cpu_supports("avx2")) avail.push_back(&kTierAvx2);
    if (__builtin_cpu_supports("avxvnni")) avail.push_back(&kTierVnni256);
    if (__builtin_cpu_supports("avx512vnni")) avail.push_back(&kTierVnni512);
    if (avail.empty()) { std::printf("cpu_tier_bench: no tier available\n"); return 77; }

    // 1. correctness: every available tier against the scalar reference, on the first rows of the real data
    std::vector<int32_t> ref(static_cast<size_t>(std::min(N, 8)));
    for (size_t r = 0; r < ref.size(); ++r) ref[r] = dot_scalar(act.data(), wt.data() + r * size_t(K), K);
    bool exact = true;
    for (const Tier* t : avail) {
        for (size_t r = 0; r < ref.size(); ++r) {
            const int32_t got = t->fn(act.data(), wt.data() + static_cast<size_t>(r) * static_cast<size_t>(K), K);
            if (got != ref[r]) {
                std::fprintf(stderr, "cpu_tier_bench: %s disagrees with the scalar reference at row %zu: %d vs %d\n",
                             t->name, r, got, ref[r]);
                exact = false;
            }
        }
    }
    if (!exact) return 1;
    std::printf("correctness: %zu tier(s) bit-exact against the scalar reference over %zu rows of K=%d\n", avail.size(),
                ref.size(), K);

    // 2. timing: enough passes over the shape to be a fraction of a second per tier (the "sub-second startup pass")
    if (reps <= 0) {
        // The whole pass is meant to be sub-second (the issue's "~0.5 s startup benchmark"): ~6e9 multiply-adds per tier
        // is 0.1-0.3 s at the tiers this class of CPU reaches, and 23 passes (4e8) was too short to be stable.
        const double macs_per_pass = double(K) * double(N);
        reps = int(std::max(1.0, 6.0e9 / macs_per_pass));
    }
    struct Row { const char* name; double gops; };
    std::vector<Row> rows;
    for (const Tier* t : avail) {
        const double t0 = now_s();
        int32_t sink = 0;
        for (int rep = 0; rep < reps; ++rep)
            for (int r = 0; r < N; ++r)
                sink += t->fn(act.data(), wt.data() + static_cast<size_t>(r) * static_cast<size_t>(K), K);
        const double dt = now_s() - t0;
        const double gops = double(reps) * double(N) * double(K) * 2.0 / dt / 1e9;   // 2 ops per multiply-add
        rows.push_back({t->name, gops});
        std::printf("timing: %-11s %7.1f GOP/s  (%d passes of K=%d N=%d in %.3f s, sink %d)\n", t->name, gops, reps, K, N,
                    dt, sink & 1);
    }
    const Row* best = &rows[0];
    for (const auto& r : rows)
        if (r.gops > best->gops) best = &r;
    const double base = rows[0].gops;
    for (const auto& r : rows)
        std::printf("  %-11s %6.1f GOP/s  %.2fx vs %s\n", r.name, r.gops, base > 0 ? r.gops / base : 0.0, rows[0].name);
    std::printf("choice: %s at K=%d N=%d (engine#4168)\n", best->name, K, N);
    if (self_test) {
        // the choice must be one of the measured tiers whose own timing is the maximum -- not a hard-coded name
        double max_gops = 0;
        for (const auto& r : rows) max_gops = std::max(max_gops, r.gops);
        if (best->gops < max_gops) { std::fprintf(stderr, "cpu_tier_bench: self-test: choice is not the fastest\n"); return 1; }
        std::printf("self-test: ok (%zu tier(s) available, every one bit-exact, choice is the measured fastest)\n", avail.size());
    }
    return 0;
}
