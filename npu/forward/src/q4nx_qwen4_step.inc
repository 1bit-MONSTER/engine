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
// to be sequential (qsa_step checks this), so a batch/prefill pass still goes through step_impl.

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
        if (FILE* f = std::fopen(path, "wb")) { std::fwrite(x.data(), 4, H, f); std::fclose(f); }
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
            if (FILE* f = std::fopen(path, "wb")) { std::fwrite(res.data(), 4, res.size(), f); std::fclose(f); }
        }
        // PLE: the n-gram hash embedding is added to the streams before the layer's attn mixer.
        if (!ple_add(l, token, pos, res)) return false;
        if (const char* dd = getenv("NPU_INFER_DUMP_DIR")) {
            char path[4096];
            std::snprintf(path, sizeof path, "%s/L%d_ple_t%d.f32", dd, l, pos);
            if (FILE* f = std::fopen(path, "wb")) { std::fwrite(res.data(), 4, res.size(), f); std::fclose(f); }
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
            if (FILE* f = std::fopen(path, "wb")) { std::fwrite(mixed.data(), 4, H, f); std::fclose(f); }
            std::snprintf(path, sizeof path, "%s/L%d_o_a_t%d.f32", dd, l, pos);
            if (FILE* f = std::fopen(path, "wb")) { std::fwrite(o.data(), 4, H, f); std::fclose(f); }
            std::snprintf(path, sizeof path, "%s/L%d_inj_a_t%d.f32", dd, l, pos);
            if (FILE* f = std::fopen(path, "wb")) { std::fwrite(inject.data(), 4, NC, f); std::fclose(f); }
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
            if (FILE* f = std::fopen(path, "wb")) { std::fwrite(mean.data(), 4, H, f); std::fclose(f); }
            std::snprintf(path, sizeof path, "%s/layer_%02d_hc_t%d.f32", dd, l, pos);
            if (FILE* f = std::fopen(path, "wb")) { std::fwrite(res.data(), 4, (size_t)NC * H, f); std::fclose(f); }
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
    if (hc_head_.norm.empty() || hc_head_.down.empty() || hc_head_.up.empty()) {
        q4nx_stream_mean(res, NC, H, x);
    } else {
        std::vector<float> inj((size_t)NC, 0.0f);
        q4nx::hc_mix(res.data(), NC, H, sem_.hc_lowrank, sem_.eps, hc_head_.norm.data(),
                     hc_head_.down.data(), hc_head_.up.data(), hc_head_.inject.data(),
                     x.data(), inj.data());
    }
    last_residual_ = x;
    if (!run_lm_head(x, logits)) return false;
    if (const char* dd = getenv("NPU_INFER_DUMP_DIR")) {
        char path[4096];
        std::snprintf(path, sizeof path, "%s/head_in_t%d.f32", dd, pos);
        if (FILE* f = std::fopen(path, "wb")) { std::fwrite(x.data(), 4, H, f); std::fclose(f); }
        std::snprintf(path, sizeof path, "%s/logits_t%d.f32", dd, pos);
        if (FILE* f = std::fopen(path, "wb")) { std::fwrite(logits.data(), 4, logits.size(), f); std::fclose(f); }
    }
    return true;
}
