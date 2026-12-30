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
// q4nx_qwen4_hc.cpp — Qwen4 (qwen4exp) hyper-connection (HC) residual, host float, T = 1.
//
// Why this file exists: Qwen4 replaces every layer norm with a hyper-connection block. The
// residual is `hc` parallel streams [H] instead of one vector; each sub-layer (attn, ffn) reads a
// mixed view of the streams and scatters its output back with per-stream gates
// (docs/qwen4exp-architecture.md §2, third_party/llama.cpp/src/models/qwen4exp.cpp
// build_hc_mix / build_hc_combine). The whole block is O(hc*H) per token for the norms and a
// [hc*H] x [hc_lr] and [hc_lr] x [hc*H] matmul — 8192x256 and 256x8192 on Qwen4 — so host float
// is the right first port.
//
// Weight layouts (row-major, [rows][cols], the layout qwen4exp_to_q4nx.py writes):
//   w_norm   [hc][H]           (GGUF hc_attn_norm, [H, hc] in ggml order; converter has folded
//                               the gamma to 1 + w, so it is used as-is)
//   w_down   [R][hc*H]         R = hc_lowrank (256)
//   w_up     [hc*H][R]
//   w_inject [hc][hc*H]        (or merged: w_down_inject = [R + hc][hc*H], down rows then inject
//                               rows; pass w_down/down_rows and w_inject explicitly from it)
// The math (build_hc_mix, build_hc_combine):
//   xn      = per-stream RMSNorm(res_hc, eps) * w_norm          (no mean subtraction)
//   lo      = silu(w_down @ xn / hc)                            [R]
//   gate    = w_up @ lo                                         [hc*H]
//   mixed   = mean_s(xn * sigmoid(gate))                        [H]
//   inject  = w_inject @ xn / hc                                [hc]
//   w       = 2 * sigmoid(inject)                                [hc]
//   res_hc += w[s] * block_out (same block_out to every stream)
//
// Scalars are accumulated in float; this matches ggml's F32 path closely enough for a port
// checkpoint (exact bit match is not claimed).

#include "q4nx_qwen4_hc.h"

#include <cmath>
#include <cstring>

namespace q4nx {

static inline float sigmoidf_(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float siluf_(float x) { return x * sigmoidf_(x); }

void hc_mix(const float* res_hc, int hc, int H, int R, float eps,
            const float* w_norm, const float* w_down, const float* w_up,
            const float* w_inject, float* mixed, float* inject) {
    const int D = hc * H;
    const float inv_hc = 1.0f / (float)hc;
    float* xn = new float[D];
    float* lo = new float[R > 0 ? R : 1];

    // xn: RMS over one stream (H values), then the [hc][H] gamma.
    for (int s = 0; s < hc; s++) {
        const float* r = res_hc + (size_t)s * H;
        double ss = 0.0;
        for (int i = 0; i < H; i++) ss += (double)r[i] * (double)r[i];
        const float scale = 1.0f / std::sqrt((float)(ss / (double)H) + eps);
        float* x = xn + (size_t)s * H;
        const float* g = w_norm + (size_t)s * H;
        for (int i = 0; i < H; i++) x[i] = r[i] * scale * g[i];
    }

    // lo = silu((w_down @ xn) / hc)
    if (R > 0 && w_down && w_up) {
        for (int r = 0; r < R; r++) {
            const float* row = w_down + (size_t)r * D;
            double s = 0.0;
            for (int i = 0; i < D; i++) s += (double)row[i] * (double)xn[i];
            lo[r] = siluf_((float)s * inv_hc);
        }
        // gate = w_up @ lo ; mixed = mean_s(xn * sigmoid(gate))
        for (int h = 0; h < H; h++) mixed[h] = 0.0f;
        for (int s = 0; s < hc; s++) {
            for (int h = 0; h < H; h++) {
                const size_t i = (size_t)s * H + h;
                const float* row = w_up + (size_t)i * R;
                double g = 0.0;
                for (int r = 0; r < R; r++) g += (double)row[r] * (double)lo[r];
                mixed[h] += xn[i] * sigmoidf_((float)g);
            }
        }
        for (int h = 0; h < H; h++) mixed[h] *= inv_hc;
    } else {
        // no mixer weights: the plain mean of the streams (safe default; refused by callers)
        for (int h = 0; h < H; h++) mixed[h] = 0.0f;
        for (int s = 0; s < hc; s++)
            for (int h = 0; h < H; h++) mixed[h] += xn[(size_t)s * H + h];
        for (int h = 0; h < H; h++) mixed[h] *= inv_hc;
    }

    // inject = (w_inject @ xn) / hc
    if (inject) {
        if (w_inject) {
            for (int k = 0; k < hc; k++) {
                const float* row = w_inject + (size_t)k * D;
                double s = 0.0;
                for (int i = 0; i < D; i++) s += (double)row[i] * (double)xn[i];
                inject[k] = (float)s * inv_hc;
            }
        } else {
            for (int k = 0; k < hc; k++) inject[k] = 0.0f;
        }
    }
    delete[] xn;
    delete[] lo;
}

void hc_combine(float* res_hc, int hc, int H, const float* block_out, const float* inject) {
    for (int s = 0; s < hc; s++) {
        const float w = 2.0f * sigmoidf_(inject[s]);   // centred on 1; inject already /hc
        float* r = res_hc + (size_t)s * H;
        for (int h = 0; h < H; h++) r[h] += w * block_out[h];
    }
}

void hc_stream_mean(const float* res_hc, int hc, int H, float* out) {
    for (int h = 0; h < H; h++) {
        float a = 0.0f;
        for (int s = 0; s < hc; s++) a += res_hc[(size_t)s * H + h];
        out[h] = a / (float)hc;
    }
}

}  // namespace q4nx
