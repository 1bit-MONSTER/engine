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
/*
 * q4nx_qwen4_hc_test: the host-float hyper-connection block against a direct transcription of
 * the reference math in third_party/llama.cpp/src/models/qwen4exp.cpp (build_hc_mix /
 * build_hc_combine).  Pure math, no model, no device: a tiny H=4, hc=2, R=2 case with hand
 * values checked against an independent scalar transcription, plus structural properties:
 *  - a zero mixer is the plain stream mean and a zero injection is a residual add;
 *  - inject is [hc] and w = 2*sigmoid(inject) in (0,2), centred on 1;
 *  - the identity case (w_up = 0) gives mixed = mean(xn) (the sigmoid gate is 0.5 not 1, so the
 *    gate itself is pinned by a direct numeric case).
 */
#include "q4nx_qwen4_hc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static int failures = 0, checks = 0;
#define CHECK(cond, what) do { checks++; if (cond) printf("ok   %s\n", what); \
    else { printf("FAIL %s\n", what); failures++; } } while (0)

static float sig_(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Independent scalar transcription of the reference for a tiny case (no vectors, no loops over
// the library code) -- the oracle the library output is compared against.
static void oracle_mix(const float* res_hc, int hc, int H, int R, float eps,
                       const float* w_norm, const float* w_down, const float* w_up,
                       const float* w_inject, float* mixed, float* inject) {
    const int D = hc * H;
    std::vector<float> xn(D), lo(R);
    for (int s = 0; s < hc; s++) {
        float ss = 0;
        for (int i = 0; i < H; i++) ss += res_hc[s * H + i] * res_hc[s * H + i];
        const float inv = 1.0f / std::sqrt(ss / H + eps);
        for (int i = 0; i < H; i++) xn[s * H + i] = res_hc[s * H + i] * inv * w_norm[s * H + i];
    }
    for (int r = 0; r < R; r++) {
        float a = 0;
        for (int i = 0; i < D; i++) a += w_down[r * D + i] * xn[i];
        a /= hc;
        lo[r] = a / (1.0f + std::exp(-a));
    }
    for (int h = 0; h < H; h++) mixed[h] = 0;
    for (int s = 0; s < hc; s++)
        for (int h = 0; h < H; h++) {
            float g = 0;
            for (int r = 0; r < R; r++) g += w_up[(s * H + h) * R + r] * lo[r];
            mixed[h] += xn[s * H + h] * sig_(g);
        }
    for (int h = 0; h < H; h++) mixed[h] /= hc;
    for (int k = 0; k < hc; k++) {
        float a = 0;
        for (int i = 0; i < D; i++) a += w_inject[k * D + i] * xn[i];
        inject[k] = a / hc;
    }
}

int main() {
    const int H = 4, hc = 2, R = 2, D = H * hc;
    const float eps = 1e-6f;
    // Deliberately non-round values so any layout/order mistake shows up.
    std::vector<float> res_hc = {0.5f, -1.25f, 2.0f, 0.75f, -0.5f, 1.5f, -2.0f, 0.25f};
    std::vector<float> w_norm = {1.1f, 0.9f, 1.3f, 0.7f, 1.2f, 0.8f, 1.0f, 1.4f};
    std::vector<float> w_down(R * D), w_up(D * R), w_inject(hc * D);
    for (int i = 0; i < R * D; i++) w_down[i] = 0.1f * (float)((i * 7) % 11) - 0.4f;
    for (int i = 0; i < D * R; i++) w_up[i] = 0.1f * (float)((i * 5) % 13) - 0.6f;
    for (int i = 0; i < hc * D; i++) w_inject[i] = 0.05f * (float)((i * 3) % 7) - 0.15f;

    std::vector<float> mixed(H), inject(hc), omixed(H), oinject(hc);
    q4nx::hc_mix(res_hc.data(), hc, H, R, eps, w_norm.data(), w_down.data(), w_up.data(),
                 w_inject.data(), mixed.data(), inject.data());
    oracle_mix(res_hc.data(), hc, H, R, eps, w_norm.data(), w_down.data(), w_up.data(),
               w_inject.data(), omixed.data(), oinject.data());
    double dm = 0, di = 0;
    for (int i = 0; i < H; i++) dm = std::max(dm, (double)std::fabs(mixed[i] - omixed[i]));
    for (int i = 0; i < hc; i++) di = std::max(di, (double)std::fabs(inject[i] - oinject[i]));
    CHECK(dm < 1e-6, "hc_mix matches the independent reference transcription (mixed)");
    CHECK(di < 1e-6, "hc_mix matches the independent reference transcription (inject)");
    CHECK(std::fabs(mixed[0]) > 1e-4f, "the mixed value is not trivially zero (the case is real)");

    // combine: every stream adds w * block_out, w = 2*sigmoid(inject) in (0,2)
    std::vector<float> res2 = res_hc;
    std::vector<float> blk = {0.3f, -0.2f, 0.5f, 0.1f};
    q4nx::hc_combine(res2.data(), hc, H, blk.data(), inject.data());
    double dc = 0;
    for (int s = 0; s < hc; s++)
        for (int h = 0; h < H; h++) {
            const float exp = res_hc[s * H + h] + 2.0f * sig_(inject[s]) * blk[h];
            dc = std::max(dc, (double)std::fabs(res2[s * H + h] - exp));
        }
    CHECK(dc < 1e-7, "hc_combine adds 2*sigmoid(inject[s])*block_out to each stream");
    CHECK(inject[0] > 1e-4f || inject[1] > 1e-4f, "inject is non-zero on this case");

    // zero injection -> plain residual add (w = 2*sigmoid(0) = 1)
    std::vector<float> res3 = res_hc, zinj(hc, 0.0f);
    for (int s = 0; s < hc; s++) for (int h = 0; h < H; h++) res3[s * H + h] += blk[h];
    std::vector<float> res3b = res_hc;
    q4nx::hc_combine(res3b.data(), hc, H, blk.data(), zinj.data());
    CHECK(res3 == res3b, "zero injection is a plain residual add (w = 1)");

    // no mixer weights: plain stream mean
    std::vector<float> mean(H), smean(H);
    q4nx::hc_mix(res_hc.data(), hc, H, 0, eps, w_norm.data(), nullptr, nullptr, nullptr,
                 mean.data(), nullptr);
    q4nx::hc_stream_mean(res_hc.data(), hc, H, smean.data());
    double dd = 0;
    for (int h = 0; h < H; h++) {
        float e = 0;
        for (int s = 0; s < hc; s++) e += (res_hc[s * H + h] * (1.0f / std::sqrt(
            [&] { float ss = 0; for (int i = 0; i < H; i++) ss += res_hc[s * H + i] * res_hc[s * H + i]; return ss; }() / H + eps)))
            * w_norm[s * H + h];
        e /= hc;
        dd = std::max(dd, (double)std::fabs(mean[h] - e));
    }
    CHECK(dd < 1e-5, "no mixer: the grouped-RMS stream mean (xn averaged), not the raw mean");
    double dsm = 0;
    for (int h = 0; h < H; h++) {
        float e = 0.5f * (res_hc[h] + res_hc[H + h]);
        dsm = std::max(dsm, (double)std::fabs(smean[h] - e));
    }
    CHECK(dsm < 1e-7, "hc_stream_mean is the plain mean of the streams");

    printf("\nq4nx_qwen4_hc: %d check(s), %d failure(s)\n", checks, failures);
    return failures ? 1 : 0;
}
