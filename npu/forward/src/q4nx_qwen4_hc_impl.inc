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
// q4nx_qwen4_hc_impl.inc — Qwen4 HC host-float loader + per-layer mix, included inside
// q4nx_forward.cpp (it sees the class's private members and the static model helpers).
//
// Tensor names (what the packer writes, model.layers.N.<hf>.weight; HF spelling from
// docs/qwen4exp-architecture.md §9):
//   attn_hyper_connection.hc_norm.weight               [hc][H]          (bf16/f32)
//   attn_hyper_connection.input_mix_weight_down.weight [R][hc*H]
//   attn_hyper_connection.input_mix_weight_up.weight   [hc*H][R]
//   attn_hyper_connection.block_inject_weight.weight   [hc][hc*H]
//   mlp_hyper_connection.*                             the same four
//   hyper_connection_mixer.*                           the head (output-norm) mixer, three tensors
// (ggml names: hc_{attn,ffn}_{norm,down,up,inject} / output_hc_{norm,down,up}; the reference
// loader takes either).  The down tensor may be down_inject ([R + hc][hc*H], inject rows last).
//
// The math lives in q4nx_qwen4_hc.cpp (q4nx::hc_mix / hc_combine).

// Decode one tensor to floats whatever its storage (F32 / BF16 / Q4_1 tiles), [n] row-major values.
// rows/cols are the tile geometry when the container holds a tiled I8 tensor (its header shape
// is [tiles, 5120], not the matrix), ignored otherwise.
static bool hc_decode_f32(ModelWeights* mw, const TensorDesc* d, size_t n, std::vector<float>& out,
                          int rows = 0, int cols = 0) {
    out.assign(n, 0.0f);
    if (!d || d->data_size == 0) return false;
    const uint8_t* p = (const uint8_t*)model_tensor_data(mw, const_cast<TensorDesc*>(d));
    if (!p) return false;
    if (!strncmp(d->dtype, "F32", 3)) {
        if (d->data_size < n * 4) return false;
        memcpy(out.data(), p, n * 4);
        return true;
    }
    if (!strncmp(d->dtype, "BF16", 4)) {
        if (d->data_size < n * 2) return false;
        const uint16_t* b = (const uint16_t*)p;
        for (size_t i = 0; i < n; i++) { uint32_t u = (uint32_t)b[i] << 16; memcpy(&out[i], &u, 4); }
        return true;
    }
    // Q4_1/Q8 tiled matrices (I8): dequant_any decodes the [rows, cols] tile layout.  The HC
    // up/down matrices are [256][5120] tiles, which dequant_any reads; other small tensors
    // are packed BF16 by the converter so they never reach this path.
    if (!strncmp(d->dtype, "I8", 2) && rows > 0 && cols > 0) {
        if ((size_t)rows * (size_t)cols != n) return false;
        return dequant_any(p, d->data_size, rows, cols, out.data(), d) == 0;
    }
    return false;
}

// One HC mixer's four tensors: <prefix>{hc_norm,input_mix_weight_down,input_mix_weight_up,
// block_inject_weight}.weight.  A missing inject is allowed (zeros: the reference's default
// when there is no block-inject weight, weight 1 on every stream).  A missing down/up is allowed
// only when there is no low-rank part (R = 0); otherwise it is an error (a silently-mean mixer
// would answer wrong text).
static bool hc_load_mix(ModelWeights* mw, const char* layer_prefix, const char* prefix,
                        int hc, int H, int R, std::vector<float>& norm, std::vector<float>& down,
                        std::vector<float>& up, std::vector<float>& inject, std::string& err) {
    const int D = hc * H;
    auto get = [&](const char* suffix) -> TensorDesc* {
        std::string n = std::string(layer_prefix) + prefix + suffix;
        return model_tensor_by_name(mw, n.c_str());
    };
    TensorDesc* dn = get("hc_norm.weight");
    TensorDesc* dd = get("input_mix_weight_down.weight");
    TensorDesc* du = get("input_mix_weight_up.weight");
    TensorDesc* di = get("block_inject_weight.weight");
    if (!dn || !dd || !du) {
        err = std::string("Qwen4: missing HC tensor ") + prefix + "hc_norm/input_mix_weight_{down,up}";
        return false;
    }
    if (!hc_decode_f32(mw, dn, (size_t)hc * H, norm) ||
        !hc_decode_f32(mw, du, (size_t)D * R, up, D, R)) {
        err = std::string("Qwen4: HC tensor is not F32/BF16: ") + prefix;
        return false;
    }
    // down: either [R][D] or the merged [R + hc][D] (down rows then inject rows)
    const size_t dsz = dd->data_size;
    const char* dt = dd->dtype;
    const bool merged = !strncmp(dt, "F32", 3) && dsz >= (size_t)(R + hc) * D * 4
                        ? (dsz == (size_t)(R + hc) * D * 4)
                        : (!strncmp(dt, "BF16", 4) && dsz == (size_t)(R + hc) * D * 2);
    if (merged) {
        std::vector<float> all;
        if (!hc_decode_f32(mw, dd, (size_t)(R + hc) * D, all)) {
            err = std::string("Qwen4: HC down_inject is not F32/BF16: ") + prefix;
            return false;
        }
        down.assign(all.begin(), all.begin() + (size_t)R * D);
        inject.assign(all.begin() + (size_t)R * D, all.end());
        return true;
    }
    if (!hc_decode_f32(mw, dd, (size_t)R * D, down, R, D)) {
        err = std::string("Qwen4: HC down is not F32/BF16 or not [R][hc*H]: ") + prefix;
        return false;
    }
    if (di) {
        if (!hc_decode_f32(mw, di, (size_t)hc * D, inject)) {
            err = std::string("Qwen4: HC inject is not F32/BF16: ") + prefix;
            return false;
        }
    } else {
        inject.assign((size_t)hc * D, 0.0f);
    }
    return true;
}

bool Q4nxNpuForward::load_hc_weights() {
    if (!hc_ || !sem_.qwen4) return true;
    const int hc = hc_;
    const int H = (int)c_.H;
    const int R = sem_.hc_lowrank;
    const int NL_ = (int)c_.NL;
    if (R <= 0) { err_ = "Qwen4: hc_lowrank is 0 with the HC residual on"; return false; }
    hc_w_.assign((size_t)NL_, HcLayer());
    for (int l = 0; l < NL_; l++) {
        char lp[64];
        snprintf(lp, sizeof lp, "model.layers.%d.", l);
        HcLayer& w = hc_w_[(size_t)l];
        if (!hc_load_mix(mw_, lp, "attn_hyper_connection.", hc, H, R, w.attn.norm, w.attn.down,
                         w.attn.up, w.attn.inject, err_)) return false;
        if (!hc_load_mix(mw_, lp, "mlp_hyper_connection.", hc, H, R, w.ffn.norm, w.ffn.down,
                         w.ffn.up, w.ffn.inject, err_)) return false;
    }
    // the head mixer: hyper_connection_mixer.{hc_norm,input_mix_weight_down/up} (no inject)
    {
        HcMix& h = hc_head_;
        auto get = [&](const char* s) { return model_tensor_by_name(mw_, (std::string("hyper_connection_mixer.") + s).c_str()); };
        TensorDesc* dn = get("hc_norm.weight");
        TensorDesc* dd = get("input_mix_weight_down.weight");
        TensorDesc* du = get("input_mix_weight_up.weight");
        if (!dn || !dd || !du) {
            err_ = "Qwen4: no hyper_connection_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up} weights";
            return false;
        }
        if (!hc_decode_f32(mw_, dn, (size_t)hc * H, h.norm) ||
            !hc_decode_f32(mw_, dd, (size_t)R * hc * H, h.down, R, hc * H) ||
            !hc_decode_f32(mw_, du, (size_t)hc * H * R, h.up, hc * H, R)) {
            err_ = "Qwen4: head HC weights are not F32/BF16";
            return false;
        }
        h.inject.assign((size_t)hc * hc * H, 0.0f);
    }
    return true;
}

// The HC mix for one sub-layer (ffn = false: attn, true: ffn): mixed [H] and inject [hc].
bool Q4nxNpuForward::hc_mix_layer(int l, bool ffn, const std::vector<float>& res,
                                  std::vector<float>& mixed, std::vector<float>& inject) {
    if (l < 0 || l >= (int)hc_w_.size()) { err_ = "Qwen4 hc: layer out of range"; return false; }
    const HcMix& m = ffn ? hc_w_[(size_t)l].ffn : hc_w_[(size_t)l].attn;
    const int H = (int)c_.H;
    mixed.assign((size_t)H, 0.0f);
    inject.assign((size_t)hc_, 0.0f);
    q4nx::hc_mix(res.data(), hc_, H, sem_.hc_lowrank, sem_.eps, m.norm.data(), m.down.data(),
                 m.up.data(), m.inject.data(), mixed.data(), inject.data());
    return true;
}

// Mean of the streams [H] (the hc_stream_mean tap, and the fallback when there is no mixer).
static void q4nx_stream_mean(const std::vector<float>& res, int hc, int H, std::vector<float>& out) {
    out.assign((size_t)H, 0.0f);
    for (int s = 0; s < hc; s++)
        for (int h = 0; h < H; h++) out[(size_t)h] += res[(size_t)s * H + h];
    for (int h = 0; h < H; h++) out[(size_t)h] /= (float)hc;
}
