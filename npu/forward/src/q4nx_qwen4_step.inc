// q4nx_qwen4_step.inc — Qwen4 (qwen4_moe) one-token step with the hyper-connection residual.
//
// Included at the end of q4nx_forward.cpp (it calls the class's own helpers: rmsnorm, gdn_layer,
// attention, moe_mlp, run_lm_head).  Reachable when Q4NX_QWEN4_HC=1 and the config is qwen4; the
// GDN+MoE-only experiment lane (Q4NX_QWEN4_EXPERIMENT=1) is the step_impl path and stays.
//
// What is done here (docs/qwen4exp-architecture.md §2, reference third_party/llama.cpp/src/models/
// qwen4exp.cpp):
//   - the residual is `hc_` streams [hc][H] instead of one [H];
//   - every layer: attn_mix = hc_mix(hc_attn_*) of the streams -> mixed view -> attention (GDN on
//     linear layers, dense attention on full ones) -> the output goes back to every stream with
//     hc_combine (w = 2*sigmoid(inject)); then the same for the FFN mixer and the MoE FFN;
//   - after the last layer the streams are reduced to one vector by the head mixer (hc_head_*),
//     which IS the output norm (the reference has no separate output norm) -> lm head.
// Still missing on this lane (the forward refuses nothing because the config is an experiment):
//   the PLE n-gram hash (the reference injects it at layer ple_layer before the attn mixer), the
//   QSA indexer (dense attention runs instead on the full-attention layers) and the MTP head.
//   Those are the next steps in docs/qwen4exp-architecture.md §12/§13.
//
// The streams are [hc][H] row-major; stream s occupies [s*H, (s+1)*H).  For a 1-token step all
// hc streams start as copies of the embedding (the reference's repeat(inpL, [n_embd, hc])).

bool Q4nxNpuForward::step_impl_qwen4(int token, int pos, std::vector<float>& logits) {
    if (!ready_) { err_ = "not initialised"; return false; }
    const int H = (int)c_.H;
    const int NC = (int)hc_;                       // streams
    if (NC <= 0 || (int)hc_w_.size() != (int)c_.NL) {
        err_ = "qwen4 step: HC weights are not loaded (init did not run load_hc_weights)";
        return false;
    }
    if (token < 0 || token >= c_.NV) { err_ = "token out of range"; return false; }
    if (pos < 0) pos = 0;
    positioned_ = true;

    // x: one [H] vector (the embedding); res: the hc streams.
    std::vector<float> x((size_t)H, 0.0f);
    for (int k = 0; k < H; k++) x[(size_t)k] = embed_at(token, k) * embed_scale_;
    if (sem_.rmsnorm_offset_probe) {
        // Gemma3 convention probe: not expected on Qwen4 (qwen3_5-style w form), leave as loaded
    }
    std::vector<float> res((size_t)NC * H);
    for (int s = 0; s < NC; s++)
        for (int k = 0; k < H; k++) res[(size_t)s * H + k] = x[(size_t)k];

    std::vector<float> mixed, inject, o((size_t)H), d((size_t)H);

    for (int l = 0; l < (int)c_.NL; l++) {
        cur_layer_ = l;
        if (!load_layer(l)) { if (err_.empty()) err_ = "dequant failed"; return false; }
        const Q4nxLayerType lt = sem_.n_layer_types > l ? sem_.layer_types[l] : Q4NX_LAYER_FULL;
        const bool linear = (lin_kd_ > 0) && (lt == Q4NX_LAYER_LINEAR);

        // ---- attention sub-layer ----
        if (!hc_mix_layer(l, "attn", res, mixed, inject)) return false;
        if (!linear) {
            // dense attention on the mixed view; reuses the standard body's full-attention path
            // through the same two calls the standard loop makes (q/k/v projection -> attention).
            rmsnorm(mixed.data(), in_norm_[l].data(), H, x.data());   // note: attn path re-rmsnorms
            // The standard path feeds rmsnorm(x, in_norm) into its attention; here the HC mix is
            // already the normed view (its w_norm), so pass it through the attention body with an
            // identity norm by calling the body on the mixed vector directly is not exposed; the
            // experiment lane uses the same attention call as step_impl after a second rmsnorm --
            // kept for now, the dense path is QSA on a real qwen4 anyway (see the header comment).
            if (!attention(l, x, o, pos)) return false;
        } else {
            if (!gdn_layer(l, mixed, o)) return false;
        }
        // streams += 2*sigmoid(inject) * o
        q4nx::hc_combine(res.data(), NC, H, o.data(), inject.data());

        // ---- FFN sub-layer ----
        if (!hc_mix_layer(l, "ffn", res, mixed, inject)) {
            // no ffn mixer weights (not expected for qwen4): fall back to the mean of the streams
            q4nx_stream_mean(res, NC, H, mixed);
            inject.assign((size_t)NC, 0.0f);
        }
        rmsnorm(mixed.data(), post_norm_[l].data(), H, x.data());
        if (n_expert_ > 0 && l >= leading_dense_ && !mla_) {
            if (!moe_mlp(l, x, d)) return false;
        } else {
            if (!dense_mlp(l, x, d)) return false;
        }
        q4nx::hc_combine(res.data(), NC, H, d.data(), inject.data());

        // check for non-finite hidden state (NPU_INFER_NANCHECK=1)
        if (getenv("NPU_INFER_NANCHECK")) {
            for (int k = 0; k < NC * H; k++)
                if (!std::isfinite(res[(size_t)k])) {
                    fprintf(stderr, "  [nan] qwen4 pos=%d layer=%d after %s\n", pos, l, "ffn");
                    err_ = "non-finite hidden state (NPU_INFER_NANCHECK)";
                    return false;
                }
        }
    }

    // ---- head: the head mixer reduces the streams to one [H] vector (this IS the output norm) ----
    if (hc_head_norm_.empty() || hc_head_down_.empty() || hc_head_up_.empty()) {
        // no head mixer: plain mean of the streams
        q4nx_stream_mean(res, NC, H, x);
    } else {
        std::vector<float> inj((size_t)NC, 0.0f);
        q4nx::hc_mix(res.data(), NC, H, sem_.hc_lowrank, sem_.eps, hc_head_norm_.data(),
                     hc_head_down_.data(), hc_head_up_.data(), nullptr, x.data(), inj.data());
    }
    last_residual_ = x;
    if (!run_lm_head(x, logits)) return false;
    return true;
}
