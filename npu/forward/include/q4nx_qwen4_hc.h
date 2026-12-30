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
