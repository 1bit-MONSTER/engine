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
// q4nx_qwen4_step.inc — Qwen4 (qwen4_moe) one-token step with the hyper-connection residual.
//
// Included at the END of q4nx_forward.cpp.  Reachable when Q4NX_QWEN4_HC=1 and the config is
// qwen4; the GDN+MoE-only experiment lane (Q4NX_QWEN4_EXPERIMENT=1) is the step_impl path.
//
// What runs here (docs/qwen4exp-architecture.md §2/§5/§6/§7, reference
// third_party/llama.cpp/src/models/qwen4exp.cpp):
//   - the residual is `hc_` streams [hc][H]; all hc start as copies of the embedding;
//   - at a PLE layer, before the attention mixer, ple_add adds the per-stream PLE n-gram
//     embedding to the streams (the reference's build_ple, injected before attn_mix);
//   - linear (GDN) layers: attn_mix -> gdn_layer -> hc_combine;
//   - full (QSA) layers: attn_mix -> qsa_step (indexer mask + gated attention) -> hc_combine;
//   - FFN: ffn_mix of the streams -> moe_mlp (routed top-8 + sigmoid-gated shared expert) ->
//     hc_combine;
//   - after the last layer the head mixer (hyper_connection_mixer) reduces the streams to one
//     [H] vector, which IS the output norm -> lm head.
// Limits named for later (the reference has more): the MTP head (blk.40.nextn.*) is not run;
// the PLE n-gram table must be in the container (model.per_layer_token_embd.weight), a sidecar
// is refused by load_ple_weights; the QSA indexer requires the class's single-sequence KV cache
// to be sequential (qsa_step checks this), so prefill updates it in position order.

bool Q4nxNpuForward::step_impl_qwen4(int token, int pos, std::vector<float>& logits) {
    if (!ready_ || !xd_) { err_ = "not initialised"; return false; }
    const int H = (int)c_.H;
    const int NC = (int)hc_;
    const int NL_ = (int)c_.NL;
    if (NC <= 0 || (int)hc_w_.size() != NL_) {
        err_ = "qwen4 step: HC weights are not loaded (init did not run load_hc_weights)";
        return false;
    }
    if (token < 0 || token >= c_.NV) { err_ = "token out of range"; return false; }
    if (pos < 0) pos = 0;

    std::vector<float> x((size_t)H, 0.0f);
    for (int k = 0; k < H; k++) x[(size_t)k] = embed_at(token, k) * embed_scale_;
    if (const char* dd = getenv("NPU_INFER_DUMP_DIR")) {
        char path[4096];
        std::snprintf(path, sizeof path, "%s/embed_t%d.f32", dd, pos);
        onebit::npu::write_residual_dump(path, x.data(), H, nullptr);
    }
    std::vector<float> res((size_t)NC * H);
    for (int s = 0; s < NC; s++)
        for (int k = 0; k < H; k++) res[(size_t)s * H + k] = x[(size_t)k];

    std::vector<float> mixed, inject, o((size_t)H), d((size_t)H);

    for (int l = 0; l < NL_; l++) {
        cur_layer_ = l;
        if (!load_layer(l)) { if (err_.empty()) err_ = "dequant failed"; return false; }
        const int lt = (l < sem_.n_layer_types) ? sem_.layer_types[l] : (int)Q4NX_LAYER_FULL;
        const bool linear = (lin_kd_ > 0) && (lt == (int)Q4NX_LAYER_LINEAR);

        if (const char* dd = getenv("NPU_INFER_DUMP_DIR")) {
            char path[4096];
            std::snprintf(path, sizeof path, "%s/L%d_in_t%d.f32", dd, l, pos);
            onebit::npu::write_residual_dump(path, res.data(), res.size(), nullptr);
        }
        // PLE: the n-gram hash embedding is added to the streams before the layer's attn mixer.
        if (!ple_add(l, token, pos, res)) return false;
        if (const char* dd = getenv("NPU_INFER_DUMP_DIR")) {
            char path[4096];
            std::snprintf(path, sizeof path, "%s/L%d_ple_t%d.f32", dd, l, pos);
            onebit::npu::write_residual_dump(path, res.data(), res.size(), nullptr);
        }

        // ---- attention sub-layer ----
        if (!hc_mix_layer(l, false, res, mixed, inject)) return false;
        o.assign((size_t)H, 0.0f);
        if (linear) {
            if (!gdn_layer(l, mixed, o)) return false;
        } else {
            if (!qsa_step(l, mixed, pos, o)) return false;
        }
        if (const char* dd = getenv("NPU_INFER_DUMP_DIR")) {
            char path[4096];
            std::snprintf(path, sizeof path, "%s/L%d_mixed_a_t%d.f32", dd, l, pos);
            onebit::npu::write_residual_dump(path, mixed.data(), H, nullptr);
            std::snprintf(path, sizeof path, "%s/L%d_o_a_t%d.f32", dd, l, pos);
            onebit::npu::write_residual_dump(path, o.data(), H, nullptr);
            std::snprintf(path, sizeof path, "%s/L%d_inj_a_t%d.f32", dd, l, pos);
            onebit::npu::write_residual_dump(path, inject.data(), NC, nullptr);
        }
        q4nx::hc_combine(res.data(), NC, H, o.data(), inject.data());

        if (getenv("Q4NX_QWEN4_TRACE")) {
            double ss = 0; int bad = 0;
            for (float f : res) { ss += (double)f * f; if (!std::isfinite(f)) bad++; }
            double so = 0; for (float f : o) so += (double)f * f;
            double sm = 0; for (float f : mixed) sm += (double)f * f;
            fprintf(stderr, "  [tr] L%d %s pos=%d attn: |res|=%.4g bad=%d |o|=%.4g |mixed|=%.4g\n",
                    l, linear ? "lin" : "full", pos, std::sqrt(ss / (NC * H)), bad, std::sqrt(so / H), std::sqrt(sm / H));
        }
        // ---- FFN sub-layer ----
        if (!hc_mix_layer(l, true, res, mixed, inject)) {
            q4nx_stream_mean(res, NC, H, mixed);
            inject.assign((size_t)NC, 0.0f);
        }
        d.assign((size_t)H, 0.0f);
        if (n_expert_ > 0 && l >= leading_dense_ && !mla_) {
            if (!moe_mlp(l, mixed, d)) return false;
        } else {
            if (!dense_mlp(l, mixed, d)) return false;
        }
        q4nx::hc_combine(res.data(), NC, H, d.data(), inject.data());
        if (getenv("Q4NX_QWEN4_TRACE")) {
            double ss = 0; int bad = 0;
            for (float f : res) { ss += (double)f * f; if (!std::isfinite(f)) bad++; }
            double sd = 0; for (float f : d) sd += (double)f * f;
            double sm = 0; for (float f : mixed) sm += (double)f * f;
            fprintf(stderr, "  [tr] L%d ffn: |d|=%.4g |mixed|=%.4g |res|=%.4g bad=%d\n",
                    l, std::sqrt(sd / H), std::sqrt(sm / H), std::sqrt(ss / (NC * H)), bad);
        }

        if (const char* dd = getenv("NPU_INFER_DUMP_DIR")) {
            // one file per (layer, token): layer_<l>_t<pos>.f32 = stream mean of the post-FFN residual
            std::vector<float> mean((size_t)H);
            q4nx_stream_mean(res, NC, H, mean);
            char path[4096];
            std::snprintf(path, sizeof path, "%s/layer_%02d_out_t%d.f32", dd, l, pos);
            onebit::npu::write_residual_dump(path, mean.data(), H, nullptr);
            std::snprintf(path, sizeof path, "%s/layer_%02d_hc_t%d.f32", dd, l, pos);
            onebit::npu::write_residual_dump(path, res.data(), (size_t)NC * H, nullptr);
        }

        if (getenv("NPU_INFER_NANCHECK")) {
            for (int k = 0; k < NC * H; k++)
                if (!std::isfinite(res[(size_t)k])) {
                    fprintf(stderr, "  [nan] qwen4 pos=%d layer=%d after ffn\n", pos, l);
                    err_ = "non-finite hidden state (NPU_INFER_NANCHECK)";
                    return false;
                }
        }
    }

    // ---- head: the head mixer reduces the streams to one [H] vector (this IS the output norm) ----
    qwen4_head_mix(res, x);
    last_hidden_ = x;
    last_residual_ = x;
    if (!run_lm_head(x, logits)) return false;
    if (xd_->profiling()) {
        xd_->note_token();
        if (getenv("NPU_PROFILE_TOKEN")) xd_->dump_profile();
    }
    if (const char* dd = getenv("NPU_INFER_DUMP_DIR")) {
        char path[4096];
        std::snprintf(path, sizeof path, "%s/head_in_t%d.f32", dd, pos);
        onebit::npu::write_residual_dump(path, x.data(), H, nullptr);
        std::snprintf(path, sizeof path, "%s/logits_t%d.f32", dd, pos);
        onebit::npu::write_residual_dump(path, logits.data(), logits.size(), nullptr);
    }
    return true;
}

void Q4nxNpuForward::qwen4_head_mix(const std::vector<float>& res, std::vector<float>& x) const {
    const int H = (int)c_.H, NC = hc_;
    x.resize(H);
    if (hc_head_.norm.empty() || hc_head_.down.empty() || hc_head_.up.empty()) {
        q4nx_stream_mean(res, NC, H, x);
    } else {
        std::vector<float> inj((size_t)NC, 0.0f);
        q4nx::hc_mix(res.data(), NC, H, sem_.hc_lowrank, sem_.eps, hc_head_.norm.data(),
                     hc_head_.down.data(), hc_head_.up.data(), hc_head_.inject.data(),
                     x.data(), inj.data());
    }
}

// Single sequence, layer-major. The three GDN projections and both QSA projections
// use the same M-row launch path as the other architectures. PLE, the QSA indexer
// and GDN recurrence must consume each layer's tokens in position order. Routing
// and the per-expert FFN still run one token at a time.
bool Q4nxNpuForward::prefill_qwen4(const std::vector<int>& tokens, int start_pos,
                                   std::vector<float>& logits) {
    const int H = (int)c_.H, M = (int)tokens.size();
    if (start_pos < 0 || start_pos > INT_MAX - M || !xd_ || hc_w_.size() != (size_t)c_.NL) {
        err_ = "qwen4 prefill: invalid position or unloaded HC weights";
        return false;
    }
    if (getenv("NPU_BATCH_DBG"))
        std::fprintf(stderr, "[batch] qwen4 M=%d start=%d layer-major GDN/QSA projections host_gemm=%d\n",
                     M, start_pos, (int)host_gemm_);
    last_hidden_rows_.resize((size_t)M * H);

    // Bound HC and recurrence scratch even for a multi-thousand-token prompt.
    // npu_gemm_rows further blocks launches to the target's BO capacity.
    for (int base = 0; base < M; ) {
        const int rows = std::min(128, M - base);
        std::vector<std::vector<float>> res(rows, std::vector<float>((size_t)hc_ * H));
        std::vector<std::vector<float>> inject(rows);
        std::vector<float> inputs((size_t)rows * H), outputs, mixed, d;
        for (int m = 0; m < rows; ++m) {
            for (int k = 0; k < H; ++k)
                res[m][k] = embed_at(tokens[base + m], k) * embed_scale_;
            for (int stream = 1; stream < hc_; ++stream)
                std::copy_n(res[m].data(), H, res[m].data() + (size_t)stream * H);
        }
        for (int l = 0; l < (int)c_.NL; ++l) {
            cur_layer_ = l;
            if (!load_layer(l)) return false;
            for (int m = 0; m < rows; ++m) {
                if (!ple_add(l, tokens[base + m], start_pos + base + m, res[m]) ||
                    !hc_mix_layer(l, false, res[m], mixed, inject[m])) return false;
                std::copy_n(mixed.data(), H, inputs.data() + (size_t)m * H);
            }
            const bool linear = lin_kd_ > 0 && l < sem_.n_layer_types && sem_.layer_types[l] == Q4NX_LAYER_LINEAR;
            int stride = H;
            if (linear) {
                if (!gdn_layer_batch(l, inputs, rows, outputs) || !err_.empty()) return false;
                stride = designs_[idx_of(Q4NX_DESIGN_O)].N;
            } else if (!qsa_step(l, inputs, start_pos + base, outputs, rows)) {
                return false;
            }
            if (stride < H || outputs.size() < (size_t)rows * stride) {
                err_ = "qwen4 prefill: short attention output";
                return false;
            }
            for (int m = 0; m < rows; ++m) {
                q4nx::hc_combine(res[m].data(), hc_, H, outputs.data() + (size_t)m * stride, inject[m].data());
                if (!hc_mix_layer(l, true, res[m], mixed, inject[m])) {
                    q4nx_stream_mean(res[m], hc_, H, mixed);
                    inject[m].assign(hc_, 0.0f);
                }
                d.assign(H, 0.0f);
                const bool moe = n_expert_ > 0 && l >= leading_dense_ && !mla_;
                if (!(moe ? moe_mlp(l, mixed, d) : dense_mlp(l, mixed, d))) return false;
                q4nx::hc_combine(res[m].data(), hc_, H, d.data(), inject[m].data());
            }
        }
        for (int m = 0; m < rows; ++m) {
            qwen4_head_mix(res[m], mixed);
            std::copy_n(mixed.data(), H, last_hidden_rows_.data() + (size_t)(base + m) * H);
        }
        base += rows;
    }
    last_hidden_.assign(last_hidden_rows_.end() - H, last_hidden_rows_.end());
    last_residual_ = last_hidden_;
    if (batch_all_out_) {
        if (!run_lm_head_rows(last_hidden_rows_, M, *batch_all_out_)) return false;
        logits.assign(batch_all_out_->end() - c_.NV, batch_all_out_->end());
    } else if (!run_lm_head(last_hidden_, logits)) {
        return false;
    }
    if (xd_->profiling()) {
        // The target's token count measures decode. Label prompt rows separately
        // and flush the tail that falls between the periodic 100-launch dumps.
        std::fprintf(stderr, "[prof] qwen4 prefill rows=%d start=%d\n", M, start_pos);
        xd_->dump_profile();
    }
    return true;
}
