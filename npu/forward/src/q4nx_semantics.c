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
// Copyright (c) 2026 bong-water-water-bong
// q4nx_semantics.c — see q4nx_semantics.h.
//
// A deliberately tiny JSON field reader: these config.json files are small flat
// maps, and the goal is only to read named scalar fields with defined defaults.
#include "q4nx_semantics.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char* kFields[Q4NX_SEM_COUNT] = {
    /* RMSNORM_OFFSET  */ "model_type/architectures (gemma2 uses the 1+w form; gemma3 containers carry the 1)",
    /* QK_NORM         */ "use_qk_norm when stated, else model_type/architectures",
    /* ROPE_THETA      */ "rope_theta",
    /* ROTARY_DIM      */ "partial_rotary_factor * head_dim",
    /* MLP_ACT         */ "hidden_act (falls back to model_type)",
    /* ATTENTION_BIAS  */ "attention_bias (or presence of q/k/v bias tensors)",
    /* MLP_BIAS        */ "mlp_bias (or presence of gate/up/down bias tensors)",
    /* EMBED_SCALE     */ "model_type (gemma* uses sqrt(hidden_size))",
    /* LOGIT_SOFTCAP   */ "final_logit_softcapping",
    /* SLIDING_WINDOW  */ "sliding_window",
    /* EPS             */ "rms_norm_eps (norm_eps when absent)",
    /* HYBRID_LAYERS   */ "layer_types (count of entries != full_attention)",
    /* MROPE           */ "rope_parameters.mrope_interleaved (rope_type)",
    /* PER_LAYER_ROPE  */ "rope_parameters.{full,sliding}_attention sub-blocks",
    /* LAYER_TYPES     */ "layer_types",
};

const char* q4nx_semantics_field(int flag) {
    if (flag < 0 || flag >= Q4NX_SEM_COUNT) return "?";
    return kFields[flag];
}

void q4nx_semantics_default(Q4nxSemantics* s) {
    if (!s) return;
    memset(s, 0, sizeof(*s));
    s->rope_theta = 10000.0f;   /* HF default when rope_theta is absent */
    s->mlp_act = Q4NX_ACT_SILU;
    s->embed_scale = 1.0f;
    s->eps = 1e-6f;
}

// ---- minimal JSON helpers -------------------------------------------------

static char* slurp(const char* path, long* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* buf = (char*)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)n, f);
    buf[rd] = 0;
    fclose(f);
    if (out_len) *out_len = (long)rd;
    return buf;
}

// Find "key" and return a pointer to the value that follows the colon.
static const char* value_for(const char* json, const char* key) {
    if (!json || !key) return NULL;
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = json;
    while ((p = strstr(p, pat)) != NULL) {
        const char* q = p + strlen(pat);
        while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') q++;
        if (*q == ':') {
            q++;
            while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') q++;
            return q;
        }
        p += strlen(pat);
    }
    return NULL;
}

// Return a pointer to the '}' matching the '{' at p (string-aware), or NULL.
// A plain strchr(p, '}') is wrong here: it stops at the FIRST closing brace,
// which for rope_parameters is the end of the full_attention sub-object, leaving
// the sliding_attention block outside the extracted slice (that is why Gemma4's
// sliding theta read back as the full-attention theta).
static const char* match_brace(const char* p) {
    if (!p || *p != '{') return NULL;
    int depth = 0, in_str = 0;
    for (const char* q = p; *q; q++) {
        if (in_str) {
            if (*q == '\\') { if (q[1]) q++; continue; }
            if (*q == '"') in_str = 0;
            continue;
        }
        if (*q == '"') { in_str = 1; continue; }
        if (*q == '{') depth++;
        else if (*q == '}') { if (--depth == 0) return q; }
    }
    return NULL;
}

// Like value_for(), but only matches keys inside the OUTERMOST object (brace
// depth 1).  Without this a flat scan reads sub-tower configs: Gemma4's
// hidden_size came from audio_config (1024 instead of 1536), and its rope_theta
// from rope_parameters.full_attention.  Passing a sub-object (e.g. the
// rope_parameters text) works too, since its own outermost braces are depth 1.
static const char* value_for_top(const char* json, const char* key) {
    if (!json || !key) return NULL;
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    int depth = 0, in_str = 0;
    for (const char* p = json; *p; p++) {
        if (in_str) {
            if (*p == '\\') { if (p[1]) p++; continue; }
            if (*p == '"') in_str = 0;
            continue;
        }
        if (*p == '"') {
            if (depth == 1 && strncmp(p, pat, strlen(pat)) == 0) {
                const char* q = p + strlen(pat);
                while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') q++;
                if (*q == ':') {
                    q++;
                    while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') q++;
                    return q;
                }
            }
            in_str = 1;
            continue;
        }
        if (*p == '{' || *p == '[') depth++;
        else if (*p == '}' || *p == ']') depth--;
    }
    return NULL;
}

static int get_str(const char* json, const char* key, char* out, size_t out_sz) {
    const char* v = value_for_top(json, key);
    if (!v || *v != '"') return 0;
    v++;
    size_t i = 0;
    while (*v && *v != '"' && i + 1 < out_sz) out[i++] = *v++;
    out[i] = 0;
    return 1;
}

static int get_num(const char* json, const char* key, double* out) {
    const char* v = value_for_top(json, key);
    if (!v) return 0;
    if (strncmp(v, "null", 4) == 0) return 0;
    if (strncmp(v, "true", 4) == 0) { *out = 1; return 1; }
    if (strncmp(v, "false", 5) == 0) { *out = 0; return 1; }
    char* end = NULL;
    double d = strtod(v, &end);
    if (end == v) return 0;
    *out = d;
    return 1;
}

static int starts_with(const char* s, const char* p) {
    return s && p && strncmp(s, p, strlen(p)) == 0;
}

int q4nx_semantics_from_config(const char* json_path, const char* model_dir,
                               Q4nxSemantics* s) {
    (void)model_dir;   /* reserved: tensor-level probing lives in the caller */
    if (!json_path || !s) return -1;
    q4nx_semantics_default(s);

    long len = 0;
    char* json = slurp(json_path, &len);
    if (!json) return -1;

    char model_type[64] = {0}, arch[128] = {0}, act[64] = {0};
    get_str(json, "model_type", model_type, sizeof(model_type));
    /* architectures is an array; read its first string element */
    {
        const char* v = value_for_top(json, "architectures");
        if (v && *v == '[') {
            const char* q = strchr(v, '"');
            if (q) {
                q++;
                size_t i = 0;
                while (*q && *q != '"' && i + 1 < sizeof(arch)) arch[i++] = *q++;
                arch[i] = 0;
            }
        }
    }
    /* activation: HF uses hidden_act or hidden_activation */
    if (!get_str(json, "hidden_act", act, sizeof(act)))
        get_str(json, "hidden_activation", act, sizeof(act));

    const int is_gemma = starts_with(model_type, "gemma") || starts_with(arch, "Gemma");
    /* Gemma4 is NOT the (1+w) form: Gemma4RMSNorm does `x/rms * w` with w
     * initialised to ones, whereas gemma2/gemma3 do `x/rms * (1 + w)`. */
    const int is_gemma4 = strstr(model_type, "gemma4") != NULL ||
                          strstr(arch, "Gemma4") != NULL;
    /* Gemma3 (gemma3, gemma3_text, FastFlowLM's gemma3_text_only): the sandwich norms, a local RoPE base for the sliding
     * layers and the 5:1 sliding pattern.  gemma3n is another architecture (AltUp, laurel) and is not this. */
    const int is_gemma3 = (starts_with(model_type, "gemma3") && !starts_with(model_type, "gemma3n")) ||
                          (starts_with(arch, "Gemma3") && !starts_with(arch, "Gemma3n"));
    const int is_qwen3 = starts_with(model_type, "qwen3") || starts_with(arch, "Qwen3");
    const int is_phi = starts_with(model_type, "phi") || starts_with(arch, "Phi");
    const int is_qwen35 = starts_with(model_type, "qwen3_5") || starts_with(arch, "Qwen3_5");
    /* Qwen4 (2026-12): `qwen4_moe`, a VLM whose text config sits in a nested text_config (the
     * top-level object only carries model_type, architectures and the tower configs).  The
     * architecture is qwen3_5's GDN + QSA full attention + HC residual + PLE n-gram hash + MoE;
     * the forward runs the GDN + MoE + [q|gate] parts today and refuses the rest by name (see
     * qwen4_layer_flags).  Detected by name only; every flag below that qwen4 adds is read from
     * the text_config object. */
    const int is_qwen4 = (strstr(model_type, "qwen4") != NULL || strstr(arch, "Qwen4") != NULL) ? 1 : 0;
    int json_owned = 0; /* 1 when json was replaced by the extracted text_config object */
    if (is_qwen4) {
        /* the nested text_config decides model_type; re-read inside it */
        const char* tc = value_for_top(json, "text_config");
        const char* tcb = (tc && *tc == '{') ? tc : NULL;
        if (tcb) {
            const char* end = match_brace(tcb);
            if (end) {
                size_t n = (size_t)(end - tcb + 1);
                char* sub = (char*)malloc(n + 1);
                if (sub) {
                    memcpy(sub, tcb, n);
                    sub[n] = 0;
                    char mt2[64] = {0};
                    if (get_str(sub, "model_type", mt2, sizeof(mt2))) {
                        strncpy(model_type, mt2, sizeof(model_type) - 1);
                    }
                    /* replace the scan buffer for the rest of this function: the text tower's
                     * values are all inside text_config */
                    free(json);
                    json = sub;
                    json_owned = 1;
                }
            }
        }
        s->qwen4 = 1;
        double d = 0;
        if (get_num(json, "hc_count", &d)) s->hc_count = (int)(d + 0.5);
        if (get_num(json, "hc_lowrank", &d)) s->hc_lowrank = (int)(d + 0.5);
        if (get_num(json, "indexer_budget", &d)) s->indexer_budget = (int)(d + 0.5);
        if (get_num(json, "indexer_compress_ratio", &d)) s->indexer_compress_ratio = (int)(d + 0.5);
        if (get_num(json, "indexer_head_dim", &d)) s->indexer_head_dim = (int)(d + 0.5);
        if (get_num(json, "indexer_n_heads", &d)) s->indexer_n_heads = (int)(d + 0.5);
        if (get_num(json, "indexer_kv_heads", &d)) s->indexer_kv_heads = (int)(d + 0.5);
        if (get_num(json, "ngram_size", &d)) s->ple_ngram_size = (int)(d + 0.5);
        if (get_num(json, "heads_per_ngram", &d)) s->ple_heads_per_ngram = (int)(d + 0.5);
        if (get_num(json, "ple_conv_kernel_size", &d)) s->ple_conv_kernel = (int)(d + 0.5);
        if (get_num(json, "ple_embed_dim", &d)) s->ple_embed_dim = (int)(d + 0.5);
        /* ple_layer_ids: [2] -- first element is the PLE layer */
        {
            const char* v = value_for_top(json, "ple_layer_ids");
            if (v && *v == '[') {
                const char* q = v + 1;
                while (*q == ' ') q++;
                s->ple_layer = (int)strtol(q, NULL, 10);
            }
        }
        /* mtp_num_hidden_layers: the MTP head is a block appended after the trunk */
        if (get_num(json, "mtp_num_hidden_layers", &d)) s->mtp_layers = (int)(d + 0.5);
        /* output_gate_type: "sigmoid" -- the attention output gate is sigmoid (qwen3_5 used
         * silu on the GDN z path); kept as a flag for the attention gate only. */
        {
            char gt[32] = {0};
            if (get_str(json, "output_gate_type", gt, sizeof(gt)) && strcmp(gt, "sigmoid") == 0)
                s->attn_gate_sigmoid = 1;
        }
        /* the GDN geometry (linear_* keys) is qwen3_5's spelling, read below via is_qwen35 */
    }

    /* RMSNorm convention: gemma2 scales by (1 + w); gemma4 by w.  Gemma3 is (1 + w) in HF, but the containers this
     * forward reads (FastFlowLM's gemma3 NPU2 packs) store the norm weights with the 1 already added, as llama.cpp's
     * GGUF does: on Medgemma-4B-NPU2 every norm kind (input, post-attention, pre/post feedforward, q, final) equals
     * the GGUF's to bf16 rounding, and adding 1 again answered the known-answer prompt "*,,,,,," where the plain
     * form answers "Paris" (engine#1786). */
    s->rmsnorm_offset = (is_gemma && !is_gemma4 && !is_gemma3) ? 1 : 0;
    /* qwen3_5 ships both conventions under the same model_type, so the forward resolves it from the
     * layer-0 input_layernorm weight it loads (a config-only answer would be a guess). */
    /* Qwen4's RMSNorm is the plain w form (HF Qwen4RMSNorm has no -1), and its attention layers
     * carry q_norm/k_norm exactly as qwen3_5 does; treat it as qwen35's alias for every
     * convention that is a name, and probe nothing. */
    const int is_qwen35_family = is_qwen35 || (s->qwen4 != 0);
    s->rmsnorm_offset_probe = (is_qwen35_family && !is_gemma) ? 1 : 0;
    /* engine#1786: a gemma3 pack whose projections are unquantised BF16 is a copy of the HF checkpoint, norms
     * included (Embedding-Gemma-300M-NPU2: every norm equals unsloth/embeddinggemma-300m's to bf16 rounding), so it
     * carries HF's raw w, not the converted 1 + w. The forward decides from layer 0's q_proj dtype. */
    s->gemma3_bf16_norm_probe = is_gemma3 ? 1 : 0;

    /* LFM2 / LFM2.5 (Lfm2ForCausalLM): its attention layers carry q_norm/k_norm, applied before RoPE */
    const int is_lfm2 = starts_with(model_type, "lfm2") || starts_with(arch, "Lfm2");
    const int is_lfm3 = starts_with(model_type, "lfm3") || starts_with(arch, "Lfm3");
    s->gpt_oss = (starts_with(model_type, "gpt_oss") || starts_with(arch, "GptOss")) ? 1 : 0;

    /* per-head q/k RMSNorm: qwen3*, gemma*, lfm2 and qwen4 have q_norm/k_norm; llama/phi do not */
    s->qk_norm = (is_qwen3 || is_gemma || is_lfm2 || is_lfm3 || s->qwen4) ? 1 : 0;
    /* engine#1889: a config that STATES `use_qk_norm` decides it, whatever the name table says. The table is a list
     * of the families measured so far, so a family it has never heard of got 0 silently: Hunyuan-7B is
     * `hunyuan_v1_dense` / `HunYuanDenseV1ForCausalLM` with `use_qk_norm: true`, its container carries
     * self_attn.{q,k}_norm.weight for all 32 layers, and the forward loaded them and never applied them -- the same
     * text with the gains, without them and with the key set to false, because nothing read the key. Families that
     * do not state the key (qwen3, gemma) keep the table's answer. */
    {
        double uq = 0;
        if (get_num(json, "use_qk_norm", &uq)) s->qk_norm = uq != 0 ? 1 : 0;
    }
    /* Hunyuan rotates q and k first and normalises them after (see the header); everyone else normalises first. */
    s->qk_norm_after_rope = (starts_with(model_type, "hunyuan") || starts_with(arch, "HunYuan")) ? 1 : 0;

    /* RoPE base.  Qwen3.5 nests it under rope_parameters (scalar); Gemma4 nests
     * it PER LAYER TYPE under rope_parameters.{full,sliding}_attention with
     * different thetas and types.  The latter is a variant this forward does not
     * implement, so it is flagged via per_layer_rope/mrope rather than silently
     * picking one of the two. */
    double d = 0;
    double prf_rope = 0;   /* partial_rotary_factor found inside rope_parameters */
    /* Deepstack layers: the vision tower emits extra feature sets that the decoder adds at these layer indexes. */
    {
        const char* vc = value_for_top(json, "vision_config");
        const char* at = vc ? strstr(vc, "deepstack_visual_indexes") : NULL;
        if (at) at = strchr(at, '[');
        if (at) {
            int got = 0;
            const char* p3 = at + 1;
            while (*p3 && *p3 != ']' && got < 8) {
                if (*p3 >= '0' && *p3 <= '9') {
                    char* end = NULL;
                    s->deepstack_layers[got++] = (int)strtol(p3, &end, 10);
                    p3 = end;   /* strtol already stopped on the separator; a for-clause p3++ would skip the ']' */
                } else {
                    p3++;
                }
            }
            s->n_deepstack = got;
        }
    }
    /* The sections say WHICH rotary frequencies belong to the (t, h, w) axes; without them an interleaved-MRoPE
     * consumer has nothing but a guess, so they are read next to the flag (both spellings) and a model that
     * declares mrope without them is refused by the consumer rather than assumed. */
    {
        const char* blocks[2] = {value_for_top(json, "rope_scaling"), value_for_top(json, "rope_parameters")};
        for (int b = 0; b < 2 && s->n_mrope_section == 0; b++) {
            const char* blk = blocks[b];
            if (!blk || *blk != '{') continue;
            const char* at = strstr(blk, "mrope_section");
            if (!at) continue;
            at = strchr(at, '[');
            if (!at) continue;
            int got = 0;
            const char* p2 = at + 1;
            while (*p2 && *p2 != ']' && got < 3) {
                if (*p2 >= '0' && *p2 <= '9') {
                    char* end = NULL;
                    s->mrope_section[got++] = (int)strtol(p2, &end, 10);
                    p2 = end;   /* as above: let strtol move the cursor, not the loop */
                } else {
                    p2++;
                }
            }
            s->n_mrope_section = got;
        }
    }
    /* Interleaved MRoPE is declarable in two spellings and only one was read here.  FastFlowLM/OGA packs and
     * Qwen3.5 nest the rotary block under `rope_parameters` (the block below); a Hugging Face `qwen3_vl` config
     * (Qwen3-VL, engine #1311/TQVL) declares the same thing under `rope_scaling`.  Reading only the first meant
     * such a container loaded as mrope=0 -- plain RoPE, silently: exact for a text-only prompt (with
     * pos_t = pos_h = pos_w the two are bit-identical, measured), wrong by ~0.29 rad on the rotary block once
     * image tokens are in it.  tests/q4nx_mrope_test.c pins both spellings and the controls (a yarn/linear
     * rope_scaling block must NOT be read as mrope). */
    {
        const char* rs = value_for_top(json, "rope_scaling");
        double mr = 0;
        if (rs && *rs == '{' && get_num(rs, "mrope_interleaved", &mr) && mr != 0) s->mrope = 1;
        /* Qwen2-VL / Qwen2.5-VL: the contiguous form, named by the block's type */
        char rt[32] = {0};
        if (rs && *rs == '{' && !s->mrope &&
            ((get_str(rs, "type", rt, sizeof rt) && strcmp(rt, "mrope") == 0) ||
             (get_str(rs, "rope_type", rt, sizeof rt) && strcmp(rt, "mrope") == 0))) {
            s->mrope = 1;
            s->mrope_sectioned = 1;
        }
    }
    const char* rope_blk = value_for_top(json, "rope_parameters");
    if (rope_blk && *rope_blk == '{') {
        const char* end = match_brace(rope_blk);
        size_t blen = end ? (size_t)(end - rope_blk) + 1 : strlen(rope_blk);
        char* sub = (char*)malloc(blen + 1);
        if (sub) {
            memcpy(sub, rope_blk, blen);
            sub[blen] = 0;
            const int has_scalar = get_num(sub, "rope_theta", &d);
            if (has_scalar && d > 0) s->rope_theta = (float)d;
            get_num(sub, "partial_rotary_factor", &prf_rope);
            if (get_num(sub, "mrope_interleaved", &d) && d != 0) s->mrope = 1;
            char rt[32] = {0};
            if (get_str(sub, "rope_type", rt, sizeof(rt)) && rt[0] &&
                strcmp(rt, "default") != 0)
                s->rope_type_named = 1;   /* e.g. gemma4 "proportional" */
            if (!has_scalar) {
                /* per-layer-type form: read the full_attention block as the
                 * representative theta, and flag the model as unimplemented. */
                const char* fa = value_for(sub, "full_attention");
                if (fa && *fa == '{') {
                    const char* fe = match_brace(fa);
                    size_t fl = fe ? (size_t)(fe - fa) + 1 : strlen(fa);
                    char* fsub = (char*)malloc(fl + 1);
                    if (fsub) {
                        memcpy(fsub, fa, fl);
                        fsub[fl] = 0;
                        if (get_num(fsub, "rope_theta", &d) && d > 0)
                            s->rope_theta = (float)d;
                        get_num(fsub, "partial_rotary_factor", &prf_rope);
                        char frt[32] = {0};
                        if (get_str(fsub, "rope_type", frt, sizeof(frt)) && frt[0] &&
                            strcmp(frt, "default") != 0)
                            s->rope_type_named = 1;
                        free(fsub);
                    }
                    s->per_layer_rope = 1;
                    /* the sliding_attention block, used by sliding layers */
                    s->rope_theta_sliding = s->rope_theta;
                    s->rotary_dim_sliding = s->rotary_dim;
                    const char* sa = value_for(sub, "sliding_attention");
                    if (sa && *sa == '{') {
                        const char* se = match_brace(sa);
                        size_t sl = se ? (size_t)(se - sa) + 1 : strlen(sa);
                        char* ssub = (char*)malloc(sl + 1);
                        if (ssub) {
                            memcpy(ssub, sa, sl);
                            ssub[sl] = 0;
                            if (get_num(ssub, "rope_theta", &d) && d > 0)
                                s->rope_theta_sliding = (float)d;
                            double sprf = 0, shd = 0;
                            if (get_num(ssub, "partial_rotary_factor", &sprf) && sprf > 0 &&
                                sprf < 1.0 && get_num(json, "head_dim", &shd) && shd > 0)
                                s->rotary_dim_sliding = (int)(sprf * shd + 0.5);
                            free(ssub);
                        }
                    }
                }
            }
            free(sub);
        }
    } else if (get_num(json, "rope_theta", &d) && d > 0) {
        s->rope_theta = (float)d;
    }
    /* Gemma3 gives the sliding layers their own base (10000 against the full layers' 1e6).  Without it a sliding
     * layer was rotated with theta 0, i.e. no usable rotation at all (engine#1786). */
    if (!s->per_layer_rope && get_num(json, "rope_local_base_freq", &d) && d > 0) {
        s->rope_theta_sliding = (float)d;
        s->rope_local_base = 1;
    }
    if (get_num(json, "query_pre_attn_scalar", &d) && d > 0) s->query_pre_attn_scalar = (float)d;

    /* partial rotary: top-level key, or nested in rope_parameters (scalar form),
     * or nested per layer type (Gemma4's full_attention.partial_rotary_factor). */
    double hs = 0, hd = 0, prf = 0;
    const int have_hd = get_num(json, "head_dim", &hd) && hd > 0;
    int have_prf = get_num(json, "partial_rotary_factor", &prf) && prf > 0 && prf < 1.0;
    if (!have_prf && prf_rope > 0 && prf_rope < 1.0) { prf = prf_rope; have_prf = 1; }
    /* Gemma4's full_attention layers use global_head_dim (512), not head_dim
     * (256), so the FULL rotary window must be sized from that dimension; with
     * no num_global_key_value_heads the head count is the same for both types. */
    if (get_num(json, "global_head_dim", &d) && d > 0)
        s->global_head_dim = (int)d;
    s->attention_k_eq_v = (strstr(json, "\"attention_k_eq_v\": true") != NULL ||
                           strstr(json, "\"attention_k_eq_v\":true") != NULL) ? 1 : 0;
    if (get_num(json, "num_global_key_value_heads", &d) && d > 0)
        s->num_global_kv_heads = (int)d;
    const double full_hd = s->global_head_dim > 0 ? (double)s->global_head_dim : hd;
    if (have_prf && (have_hd || s->global_head_dim > 0))
        s->rotary_dim = (int)(prf * full_hd + 0.5);
    else
        s->rotary_dim = 0;   /* full head_dim */

    /* Gemma4 attention semantics: scaling is 1.0 (q/k carry an RMSNorm), v is
     * normalised with a SCALE-FREE RMSNorm, and the full-attention layers use
     * "proportional" RoPE (rope_angles = partial*head_dim//2, rest identity). */
    s->attn_scaling_one = is_gemma4 ? 1 : 0;
    s->v_norm = is_gemma4 ? 1 : 0;
    s->proportional_rope = (is_gemma4 && s->per_layer_rope &&
                            strstr(json, "\"proportional\"") != NULL) ? 1 : 0;
    /* LFM3's partial RoPE is the same rule under rope_type "default" (modeling_lfm3.py,
     * compute_default_rope_parameters): the first partial*head_dim//2 frequencies follow the FULL head_dim's
     * progression, the rest are zero, and rotate_half pairs across the whole head.  The usual partial form
     * (pairs inside the first rotary_dim channels, frequencies over rotary_dim) differs from it at every
     * rotated pair. */
    if (is_lfm3) s->proportional_rope = 1;
    s->attn_head_gate = is_lfm3 ? 1 : 0;

    /* LM head: tied to the token embedding (the common case) or a SEPARATE
     * lm_head.weight (Nanbeige4.1-3B sets tie_word_embeddings = false). */
    s->tie_embeddings = 1;
    s->tie_stated = 0;
    s->bidirectional = 0;
    if (get_num(json, "use_bidirectional_attention", &d)) s->bidirectional = d != 0;
    if (get_num(json, "tie_word_embeddings", &d)) { s->tie_embeddings = d != 0; s->tie_stated = 1; }
    /* engine#2673: consecutive-pair RoPE (chatglm3), written by the importer from the graph's attention nodes */
    if (get_num(json, "rope_interleaved", &d)) s->rope_interleaved = d != 0;

    /* layer_types -> the per-layer attention kind the forward dispatches on */
    {
        const char* lt = value_for(json, "layer_types");
        if (lt && *lt == '[') {
            const char* end = strchr(lt, ']');
            const char* p = lt;
            int hybrid = 0, total = 0;
            while (p && (!end || p < end)) {
                const char* q = strchr(p, '"');
                if (!q || (end && q > end)) break;
                q++;
                const char* qe = strchr(q, '"');
                if (!qe) break;
                char nm[48];
                size_t n = (size_t)(qe - q);
                if (n >= sizeof(nm)) n = sizeof(nm) - 1;
                memcpy(nm, q, n);
                nm[n] = 0;
                int kind = Q4NX_LAYER_OTHER;
                /* EXACT match, not a substring, on the spellings that name attention math this forward has.  A
                 * substring test made the guard as wide as the substring: "chunked_linear_attention",
                 * "mamba2_linear" and "nonlinear_attention" all contain "linear" and were mapped to the GDN
                 * recurrence and served, fluently and silently, instead of refused (engine#1156).  Anything else
                 * stays OTHER, which is what the forward refuses by name below. */
                if (strcmp(nm, "full_attention") == 0) kind = Q4NX_LAYER_FULL;
                else if (strcmp(nm, "sliding_attention") == 0) kind = Q4NX_LAYER_SLIDING;
                else if (strcmp(nm, "linear_attention") == 0) kind = Q4NX_LAYER_LINEAR;
                else if (strcmp(nm, "conv") == 0) kind = Q4NX_LAYER_CONV;
                else if (!s->unknown_layer_type[0]) {
                    /* Remember the spelling: the forward refuses this container by name rather than serving an
                     * unimplemented layer kind as full attention (engine#1087's shape). */
                    size_t k = strlen(nm);
                    if (k >= sizeof(s->unknown_layer_type)) k = sizeof(s->unknown_layer_type) - 1;
                    memcpy(s->unknown_layer_type, nm, k);
                    s->unknown_layer_type[k] = 0;
                }
                if (total < Q4NX_MAX_LAYERS) s->layer_types[total] = kind;
                total++;
                if (kind != Q4NX_LAYER_FULL) hybrid++;
                p = qe + 1;
            }
            if (total > 0) {
                s->hybrid_layers = hybrid;
                s->n_layer_types = total < Q4NX_MAX_LAYERS ? total : Q4NX_MAX_LAYERS;
            }
        }
    }

    /* MLP activation */
    if (strstr(act, "gelu")) s->mlp_act = Q4NX_ACT_GELU;
    else if (act[0]) s->mlp_act = Q4NX_ACT_SILU;
    else s->mlp_act = is_gemma ? Q4NX_ACT_GELU : Q4NX_ACT_SILU;  /* gemma omits hidden_act */

    /* biases: absent field means "no bias" for llama-family configs, but Phi
     * and Gemma configs omit it as well, so default to 0 and let phase 2's
     * tensor-level probe (bias tensors present?) override it. */
    if (get_num(json, "attention_bias", &d)) { s->attention_bias = d != 0; s->attention_bias_stated = 1; }
    if (get_num(json, "mlp_bias", &d)) s->mlp_bias = d != 0;

    /* embedding scale: gemma scales embeddings by sqrt(hidden_size) */
    if (is_gemma && get_num(json, "hidden_size", &hs) && hs > 0)
        s->embed_scale = (float)sqrt(hs);
    else
        s->embed_scale = 1.0f;

    /* final-logit soft cap */
    if (get_num(json, "final_logit_softcapping", &d) && d > 0) s->logit_softcap = (float)d;
    else if (get_num(json, "final_logit_softcap", &d) && d > 0) s->logit_softcap = (float)d;

    /* sliding window: only when the config also enables it (qwen3 sets
     * use_sliding_window=false and sliding_window=null) */
    double sw = 0, use_sw = 1;
    get_num(json, "use_sliding_window", &use_sw);
    if (get_num(json, "sliding_window", &sw) && sw > 0 && use_sw != 0)
        s->sliding_window = (int)sw;
    else
        s->sliding_window = 0;

    /* Gemma3 configs that predate layer_types state the pattern instead: every `sliding_window_pattern`-th layer is
     * full attention, the rest slide (HF: is_sliding = bool((layer_idx + 1) % sliding_window_pattern)). */
    if (s->n_layer_types == 0 && s->sliding_window > 0 && get_num(json, "sliding_window_pattern", &d) && d >= 1) {
        double nl = 0;
        const int pat = (int)(d + 0.5);
        if (get_num(json, "num_hidden_layers", &nl) && nl > 0 && nl <= Q4NX_MAX_LAYERS) {
            int hybrid = 0;
            for (int i = 0; i < (int)nl; i++) {
                s->layer_types[i] = ((i + 1) % pat) ? Q4NX_LAYER_SLIDING : Q4NX_LAYER_FULL;
                if (s->layer_types[i] != Q4NX_LAYER_FULL) hybrid++;
            }
            s->n_layer_types = (int)nl;
            s->hybrid_layers = hybrid;
        }
    }
    /* A sliding layer with no base of its own uses the model's (theta 0 is not a base). */
    if (s->rope_theta_sliding <= 0) s->rope_theta_sliding = s->rope_theta;

    /* epsilon */
    if (get_num(json, "rms_norm_eps", &d) && d > 0) s->eps = (float)d;
    /* LFM2 spells it norm_eps (and has no rms_norm_eps at all) */
    else if (get_num(json, "norm_eps", &d) && d > 0) s->eps = (float)d;

    /* ── Gemma4-style per-layer embeddings (PLE) + KV sharing ── */
    if (get_num(json, "hidden_size_per_layer_input", &d) && d > 0)
        s->hidden_size_per_layer_input = (int)(d + 0.5);
    if (get_num(json, "vocab_size_per_layer_input", &d) && d > 0)
        s->vocab_size_per_layer_input = (int)(d + 0.5);
    if (get_num(json, "num_kv_shared_layers", &d) && d > 0)
        s->num_kv_shared_layers = (int)(d + 0.5);
    /* Gemma4 adds pre/post feedforward norms and a post-PLE norm. */
    s->extra_layer_norms = is_gemma4 ? 1 : (is_gemma3 ? 2 : 0);
    if (is_lfm3)
        s->extra_layer_norms = (strstr(json, "use_sandwich_norm\":false") != NULL ||
                                strstr(json, "use_sandwich_norm\": false") != NULL) ? 0 : 2;
    /* `use_double_wide_mlp` is a JSON boolean, so read it as "present in text". */
    s->double_wide_mlp = (strstr(json, "use_double_wide_mlp\":true") != NULL ||
                          strstr(json, "use_double_wide_mlp\": true") != NULL) ? 1 : 0;

    (void)is_phi;
    (void)len;
    free(json); /* json == the text_config copy when json_owned, the slurped file otherwise */
    return 0;
}

int q4nx_config_int(const char* json_path, const char* key, int def) {
    if (!json_path || !key) return def;
    long len = 0;
    char* json = slurp(json_path, &len);
    if (!json) return def;
    double d = 0;
    const int ok = get_num(json, key, &d);
    free(json);
    return ok ? (int)(d + (d < 0 ? -0.5 : 0.5)) : def;
}

int q4nx_semantics_uses_ple(const Q4nxSemantics* s) {
    return s && s->hidden_size_per_layer_input > 0;
}

int q4nx_rmsnorm_offset_from_norm(const float* w, int n) {
    if (!w || n <= 0) return 0;
    double sum = 0.0;
    float mn = w[0];
    for (int i = 0; i < n; i++) {
        sum += (double)w[i];
        if (w[i] < mn) mn = w[i];
    }
    /* A (1 + w) checkpoint's norm weight is a delta trained from 0, so it carries negatives and a mean
     * well under 1; a plain norm weight is a gain trained from 1. Either signal alone is enough. */
    return (mn < 0.0f || (sum / (double)n) < 0.5) ? 1 : 0;
}

int q4nx_semantics_linear_layers(const Q4nxSemantics* s) {
    if (!s) return 0;
    int n = 0;
    for (int i = 0; i < s->n_layer_types; i++)
        if (s->layer_types[i] == Q4NX_LAYER_LINEAR) n++;
    return n;
}

void q4nx_semantics_layer_mix(const Q4nxSemantics* s, char* out, size_t out_sz) {
    if (!out || out_sz == 0) return;
    int full = 0, slid = 0, lin = 0, conv = 0, oth = 0;
    const int n = s ? s->n_layer_types : 0;
    for (int i = 0; i < n; i++) {
        switch (s->layer_types[i]) {
            case Q4NX_LAYER_FULL:    full++; break;
            case Q4NX_LAYER_SLIDING: slid++; break;
            case Q4NX_LAYER_LINEAR:  lin++;  break;
            case Q4NX_LAYER_CONV:    conv++; break;
            default:                 oth++;  break;
        }
    }
    if (n == 0) { snprintf(out, out_sz, "no layer_types (all full attention)"); return; }
    if (conv)
        snprintf(out, out_sz, "full=%d sliding=%d linear=%d conv=%d other=%d", full, slid, lin, conv, oth);
    else
        snprintf(out, out_sz, "full=%d sliding=%d linear=%d other=%d", full, slid, lin, oth);
}

int q4nx_semantics_attention_bias_from_tensors(Q4nxSemantics* s, const unsigned char* has_bias, int layers) {
    if (!s || !has_bias || layers <= 0 || s->attention_bias) return -1;
    for (int l = 0; l < layers; l++)
        if (has_bias[l]) {
            if (s->attention_bias_stated) return -2;
            s->attention_bias = 1;
            return l;
        }
    return -1;
}

int q4nx_semantics_qk_norm_from_tensors(Q4nxSemantics* s, const unsigned char* has_q, const unsigned char* has_k, int layers) {
    if (!s || !has_q || !has_k || layers <= 0 || s->qk_norm) return -1;
    for (int l = 0; l < layers; l++)
        if (has_q[l] && has_k[l]) {
            s->qk_norm = 1;
            return l;
        }
    return -1;
}

void q4nx_semantics_dump(const Q4nxSemantics* s) {
    if (!s) return;
    fprintf(stderr, "  [semantics] rmsnorm_offset=%d  <- %s\n", s->rmsnorm_offset,
            q4nx_semantics_field(Q4NX_SEM_RMSNORM_OFFSET));
    fprintf(stderr, "  [semantics] qk_norm=%d  <- %s\n", s->qk_norm,
            q4nx_semantics_field(Q4NX_SEM_QK_NORM));
    if (s->qk_norm)
        fprintf(stderr, "  [semantics] qk_norm order: %s  <- model_type/architectures (hunyuan* normalises after RoPE)\n",
                s->qk_norm_after_rope ? "RoPE, then norm" : "norm, then RoPE");
    fprintf(stderr, "  [semantics] rope_theta=%.6g  <- %s\n", s->rope_theta,
            q4nx_semantics_field(Q4NX_SEM_ROPE_THETA));
    fprintf(stderr, "  [semantics] rotary_dim=%d  <- %s\n", s->rotary_dim,
            q4nx_semantics_field(Q4NX_SEM_ROTARY_DIM));
    fprintf(stderr, "  [semantics] mlp_act=%s  <- %s\n",
            s->mlp_act == Q4NX_ACT_GELU ? "gelu" : "silu",
            q4nx_semantics_field(Q4NX_SEM_MLP_ACT));
    fprintf(stderr, "  [semantics] attention_bias=%d mlp_bias=%d  <- %s / %s\n",
            s->attention_bias, s->mlp_bias,
            q4nx_semantics_field(Q4NX_SEM_ATTENTION_BIAS),
            q4nx_semantics_field(Q4NX_SEM_MLP_BIAS));
    fprintf(stderr, "  [semantics] embed_scale=%.6g  <- %s\n", s->embed_scale,
            q4nx_semantics_field(Q4NX_SEM_EMBED_SCALE));
    fprintf(stderr, "  [semantics] logit_softcap=%.6g  <- %s\n", s->logit_softcap,
            q4nx_semantics_field(Q4NX_SEM_LOGIT_SOFTCAP));
    fprintf(stderr, "  [semantics] sliding_window=%d  <- %s\n", s->sliding_window,
            q4nx_semantics_field(Q4NX_SEM_SLIDING_WINDOW));
    fprintf(stderr, "  [semantics] eps=%.6g  <- %s\n", s->eps,
            q4nx_semantics_field(Q4NX_SEM_EPS));
    fprintf(stderr, "  [semantics] hybrid_layers=%d mrope=%d  <- %s / %s\n",
            s->hybrid_layers, s->mrope,
            q4nx_semantics_field(Q4NX_SEM_HYBRID_LAYERS),
            q4nx_semantics_field(Q4NX_SEM_MROPE));
    fprintf(stderr, "  [semantics] per_layer_rope=%d  <- %s\n", s->per_layer_rope,
            q4nx_semantics_field(Q4NX_SEM_PER_LAYER_ROPE));
    {
        char mix[128];
        q4nx_semantics_layer_mix(s, mix, sizeof(mix));
        fprintf(stderr, "  [semantics] layer mix: %s  <- %s\n", mix,
                q4nx_semantics_field(Q4NX_SEM_LAYER_TYPES));
        fprintf(stderr, "  [semantics] per-type rope: full(theta=%.6g rot=%d) "
                        "sliding(theta=%.6g rot=%d%s)  rope_type_named=%d  query_pre_attn_scalar=%.6g\n",
                s->rope_theta, s->rotary_dim, s->rope_theta_sliding,
                s->rotary_dim_sliding, s->rope_local_base ? ", rope_local_base_freq" : "",
                s->rope_type_named, s->query_pre_attn_scalar);
        fprintf(stderr, "  [semantics] ple=%d (dim=%d vocab=%d) kv_shared_layers=%d "
                        "extra_layer_norms=%d double_wide_mlp=%d attn_head_gate=%d\n",
                q4nx_semantics_uses_ple(s), s->hidden_size_per_layer_input,
                s->vocab_size_per_layer_input, s->num_kv_shared_layers,
                s->extra_layer_norms, s->double_wide_mlp, s->attn_head_gate);
    }
}

int q4nx_attention_mode(const char* declared, int plan_loaded, int plan_noncausal, char* why, size_t why_len) {
    if (why && why_len) why[0] = '\0';
    const int declared_noncausal = declared && strcmp(declared, "noncausal_full_attention") == 0;
    if (plan_loaded && declared && *declared && declared_noncausal != plan_noncausal) {
        if (why && why_len)
            snprintf(why, why_len,
                     "plan.json says attention.mode %s but decision_config.json declares %s: the plan is "
                     "stale, since tools/npu_plan.py writes it from that declaration. Rerun "
                     "tools/npu_plan.py <model dir> --kernels <elf dir>; for a deliberate measurement arm "
                     "change the pack's own decision_config.json, not the plan",
                     plan_noncausal ? "noncausal_full_attention" : "causal", declared);
        return -1;
    }
    if (declared_noncausal) return 1;
    if (declared && *declared) return 0;    /* the pack declares causal, and any plan agrees */
    return plan_noncausal ? 1 : 0;          /* no declaration: the plan decides */
}

const char* q4nx_block_note(int rows, int block, int prefill_rows) {
    static char note[320];
    note[0] = '\0';
    if (block <= 0 || rows <= block) return note;              /* fits: nothing blocked */
    if (prefill_rows <= 0 || block >= prefill_rows) return note; /* already the prefill width */
    const int launches = (rows + block - 1) / block;
    const int at_prefill = (rows + prefill_rows - 1) / prefill_rows;
    snprintf(note, sizeof note,
             "prefill M=%d blocked at %d rows/launch (%d launch(es) per projection): the loaded context set accepts %d "
             "rows, not the %d the prefill designs are built for. The family's %d-row prefill ELFs would make it %d "
             "(engine#1582)",
             rows, block, launches, block, prefill_rows, prefill_rows, at_prefill);
    return note;
}
