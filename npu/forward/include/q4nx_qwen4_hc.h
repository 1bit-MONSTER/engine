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
// q4nx_qwen4_hc.h — Qwen4 (qwen4exp) hyper-connection (HC) residual, host float, T = 1.
// See npu/forward/src/q4nx_qwen4_hc.cpp for the math and the weight layouts.
#pragma once

namespace q4nx {

// Mix the hc streams into one [H] vector (grouped RMS + the [hc][H] gamma, the low-rank
// down->silu->up mixer with a sigmoid gate, averaged over the streams).  Also writes the
// [hc] inject values (w_inject @ xn / hc) used later by hc_combine.  R = hc_lowrank.
// w_down may be null when R == 0 (plain stream mean).
void hc_mix(const float* res_hc, int hc, int H, int R, float eps,
            const float* w_norm, const float* w_down, const float* w_up,
            const float* w_inject, float* mixed, float* inject);

// res_hc[s] += (2 * sigmoid(inject[s])) * block_out for every stream s.
void hc_combine(float* res_hc, int hc, int H, const float* block_out, const float* inject);

// Mean of the hc streams, [H]; the layer-input tap (Qwen4's hc_stream_mean).
void hc_stream_mean(const float* res_hc, int hc, int H, float* out);

}  // namespace q4nx
