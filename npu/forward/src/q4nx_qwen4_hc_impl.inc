// q4nx_qwen4_hc_impl.inc — Qwen4 HC host-float pieces, included inside q4nx_forward.cpp so they
// see the class's private members and the file's static helpers (mw_, c_, NL, read_bf16-like
// paths).  The math lives in q4nx_qwen4_hc.cpp (q4nx::hc_mix / hc_combine), tested by
// tests/q4nx_qwen4_hc_test.cpp.
//
// Why HC needs a forward of its own: the standard step_impl rmsnorms one [H] vector; Qwen4's
// residual is [hc][H] streams and every layer reads a mixed view of them (docs/qwen4exp-
// architecture.md §2, third_party/llama.cpp/src/models/qwen4exp.cpp build_hc_mix/combine).

// Decode one tensor to float rows whatever it is stored as (F32 / BF16 / F16 / Q8_0 / I8).
// Returns false (and err_) when the dtype is not one the host reader knows: the Qwen4
// experiment lane only runs containers whose HC weights the converter wrote as F32 or BF16.
static bool hc_decode_f32(ModelWeights* mw, const TensorDesc* d, size_t n, std::vector<float>& out) {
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
    return false;
}

bool Q4nxNpuForward::load_hc_weights() {
    if (!hc_ || !sem_.qwen4) return true;
    const int H = (int)c_.H;
    const int R = sem_.hc_lowrank;
    hc_w_.assign(NL, HcLayer());
    for (int l = 0; l < NL; l++) {
        HcLayer& w = hc_w_[l];
        const TensorDesc* dn = model_tensor_by_name(mw_, ("model.layers." + std::to_string(l) + ".hc_attn_norm.weight").c_str());
        const TensorDesc* dd = model_tensor_by_name(mw_, ("model.layers." + std::to_string(l) + ".hc_attn_down.weight").c_str());
        const TensorDesc* di = model_tensor_by_name(mw_, ("model.layers." + std::to_string(l) + ".hc_attn_inject.weight").c_str());
        if (di) {
            // separate norm/down/inject (the CPU-lane shape: hc_attn_inject is [hc][hc*H])
            if (!dn || !dd || !di || !hc_decode_f32(mw_, dn, (size_t)hc_ * H, w.norm) ||
                !hc_decode_f32(mw_, dd, (size_t)R * hc_ * H, w.down) ||
                !hc_decode_f32(mw_, di, (size_t)hc_ * hc_ * H, w.inject)) {
                err_ = "Qwen4 experiment lane: layer " + std::to_string(l) + " attn HC weights are not F32/BF16";
                return false;
            }
        } else {
            // the packed/merged shape: hc_attn_down_inject [R + hc][hc*H] (down rows then inject rows)
            const TensorDesc* ddi = model_tensor_by_name(mw_, ("model.layers." + std::to_string(l) + ".hc_attn_down_inject.weight").c_str());
            if (!dn || !ddi) {
                err_ = "Qwen4 experiment lane: layer " + std::to_string(l) + " has no hc_attn_norm or hc_attn_{down,down_inject} weights";
                return false;
            }
            std::vector<float> all;
            if (!hc_decode_f32(mw_, dn, (size_t)hc_ * H, w.norm) ||
                !hc_decode_f32(mw_, ddi, (size_t)(R + hc_) * hc_ * H, all)) {
                err_ = "Qwen4 experiment lane: layer " + std::to_string(l) + " attn HC weights are not F32/BF16";
                return false;
            }
            w.down.assign(all.begin(), all.begin() + (size_t)R * hc_ * H);
            w.inject.assign(all.begin() + (size_t)R * hc_ * H, all.end());
            (void)dd;
        }
        const TensorDesc* du = model_tensor_by_name(mw_, ("model.layers." + std::to_string(l) + ".hc_attn_up.weight").c_str());
        if (!du || !hc_decode_f32(mw_, du, (size_t)hc_ * H * R, w.up)) {
            err_ = "Qwen4 experiment lane: layer " + std::to_string(l) + " hc_attn_up is missing or not F32/BF16";
            return false;
        }
        // the same for the FFN mixer (hc_ffn_{norm,down,down_inject,inject,up})
        HcLayer f;
        const TensorDesc* fn = model_tensor_by_name(mw_, ("model.layers." + std::to_string(l) + ".hc_ffn_norm.weight").c_str());
        const TensorDesc* fd = model_tensor_by_name(mw_, ("model.layers." + std::to_string(l) + ".hc_ffn_down.weight").c_str());
        const TensorDesc* fi = model_tensor_by_name(mw_, ("model.layers." + std::to_string(l) + ".hc_ffn_inject.weight").c_str());
        const TensorDesc* fdi = model_tensor_by_name(mw_, ("model.layers." + std::to_string(l) + ".hc_ffn_down_inject.weight").c_str());
        const TensorDesc* fu = model_tensor_by_name(mw_, ("model.layers." + std::to_string(l) + ".hc_ffn_up.weight").c_str());
        if (fn && fu) {
            if (!hc_decode_f32(mw_, fn, (size_t)hc_ * H, f.norm)) {
                err_ = "Qwen4 experiment lane: layer " + std::to_string(l) + " ffn HC weights are not F32/BF16";
                return false;
            }
            if (fi && fd) {
                if (!hc_decode_f32(mw_, fd, (size_t)R * hc_ * H, f.down) ||
                    !hc_decode_f32(mw_, fi, (size_t)hc_ * hc_ * H, f.inject)) {
                    err_ = "Qwen4 experiment lane: layer " + std::to_string(l) + " ffn HC weights are not F32/BF16";
                    return false;
                }
            } else if (fdi) {
                std::vector<float> all;
                if (!hc_decode_f32(mw_, fdi, (size_t)(R + hc_) * hc_ * H, all)) {
                    err_ = "Qwen4 experiment lane: layer " + std::to_string(l) + " ffn HC weights are not F32/BF16";
                    return false;
                }
                f.down.assign(all.begin(), all.begin() + (size_t)R * hc_ * H);
                f.inject.assign(all.begin() + (size_t)R * hc_ * H, all.end());
            }
            if (!hc_decode_f32(mw_, fu, (size_t)hc_ * H * R, f.up)) {
                err_ = "Qwen4 experiment lane: layer " + std::to_string(l) + " hc_ffn_up is not F32/BF16";
                return false;
            }
        }
        hc_w_[l].ffn = f;
    }
    // the head mixer
    const TensorDesc* hn = model_tensor_by_name(mw_, "hc_head_norm.weight");
    const TensorDesc* hd = model_tensor_by_name(mw_, "hc_head_down.weight");
    const TensorDesc* hu = model_tensor_by_name(mw_, "hc_head_up.weight");
    if (hn && hd && hu) {
        if (!hc_decode_f32(mw_, hn, (size_t)hc_ * H, hc_head_norm_) ||
            !hc_decode_f32(mw_, hd, (size_t)R * hc_ * H, hc_head_down_) ||
            !hc_decode_f32(mw_, hu, (size_t)hc_ * H * R, hc_head_up_)) {
            err_ = "Qwen4 experiment lane: hc_head weights are not F32/BF16";
            return false;
        }
    }
    return true;
}

// Mean of the streams of a layer's residual, [H]: the hc_stream_mean tap.
void q4nx_stream_mean(const std::vector<float>& res, int hc, int H, std::vector<float>& out) {
    out.assign((size_t)H, 0.0f);
    for (int s = 0; s < hc; s++)
        for (int h = 0; h < H; h++) out[(size_t)h] += res[(size_t)s * H + h];
    for (int h = 0; h < H; h++) out[(size_t)h] /= (float)hc;
}

// HC mix for one sub-layer (which = "attn" or "ffn"); returns the [H] mixed view and the [hc]
// inject.  The mixer weights are decoded at load (HcLayer for attn, HcLayer::ffn for ffn); the
// eps is the model's rms_norm_eps -- hc_mix does its own RMS, w_norm is applied after it.
bool Q4nxNpuForward::hc_mix_layer(int l, const char* which, const std::vector<float>& res,
                                  std::vector<float>& mixed, std::vector<float>& inject) {
    if (l < 0 || l >= (int)hc_w_.size()) { err_ = "hc: layer out of range"; return false; }
    const HcLayer& w = hc_w_[l];
    const HcLayer& m = (!strcmp(which, "attn")) ? w : w.ffn;
    const int H = (int)c_.H;
    mixed.assign((size_t)H + (size_t)hc_, 0.0f);
    inject.assign((size_t)hc_, 0.0f);
    // hc_mix (q4nx_qwen4_hc.cpp) writes mixed into the first H entries and inject separately;
    // here the mixed vector is exactly H floats, inject its own vector.
    std::vector<float> mix((size_t)H, 0.0f), inj((size_t)hc_, 0.0f);
    q4nx::hc_mix(res.data(), hc_, H, (int)m.down.empty() ? 0 : sem_.hc_lowrank, sem_.eps,
                 m.norm.data(), m.down.empty() ? nullptr : m.down.data(),
                 m.up.empty() ? nullptr : m.up.data(),
                 m.inject.empty() ? nullptr : m.inject.data(), mix.data(), inj.data());
    mixed.swap(mix);
    inject.swap(inj);
    return true;
}

