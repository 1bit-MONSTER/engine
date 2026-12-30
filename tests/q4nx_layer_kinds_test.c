/* Copyright 2026 bong-water-water-bong
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* q4nx_layer_kinds_test: layer_types -> per-layer kind, and the name a refusal can quote.
 * No model, no device, no network: writes a config.json to a temp dir and parses it.
 *
 * Why this is a test rather than a comment: q4nx_semantics maps every layer_types entry it does not recognise to
 * Q4NX_LAYER_OTHER, and the forward's attention path treats OTHER as full attention. A container that declares a
 * layer kind nobody implements would therefore be served as a plain decoder - fluent, wrong at every position, and
 * silent. The forward now refuses such a container by name (the engine#1087 shape), and the name it quotes is what
 * these assertions check - the first unknown spelling, not the last, and not the count.
 *
 * The known kinds are checked at the same time so a future edit to the string matching cannot pass this test by
 * matching nothing.  The matching is EXACT (engine#1156): it used to be a substring test, which mapped
 * "chunked_linear_attention", "mamba2_linear" and "nonlinear_attention" to the GDN recurrence because they
 * contain "linear", and would have served attention math this forward does not have as a fluent, silent GDN
 * layer.  Case 5 pins that: a spelling that only *contains* a known kind is refused, by name, like any other.
 */
#define _POSIX_C_SOURCE 200809L  /* mkdtemp */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE  /* mkdtemp is hidden by _POSIX_C_SOURCE on Darwin (engine#3883) */
#endif
#include "q4nx_semantics.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures = 0;

static void check(int ok, const char* what) {
    if (!ok) {
        printf("FAIL %s\n", what);
        failures++;
    } else {
        printf("ok   %s\n", what);
    }
}

/* Write <dir>/config.json holding exactly `json`; returns the path in `out`. 0600, same as
 * open_private() in npu_forward_loader_test.c: mkdtemp already gives 0700, but the file's own mode is what CodeQL
 * cpp/world-writable-file-creation reads. */
static void write_config(const char* dir, const char* json, char* out, size_t out_sz) {
    snprintf(out, out_sz, "%s/config.json", dir);
    int fd = open(out, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    FILE* f = fd >= 0 ? fdopen(fd, "w") : NULL;
    if (!f) { printf("FAIL cannot write %s\n", out); failures++; return; }
    fputs(json, f);
    fclose(f);
}

int main(void) {
    char dir[] = "/tmp/q4nx-layer-kinds-XXXXXX";
    if (!mkdtemp(dir)) { printf("FAIL mkdtemp\n"); return 1; }
    char cfg[512];

    /* 1. The three spellings the containers on this box use, plus one that nothing implements. */
    write_config(dir,
                 "{\"num_hidden_layers\": 4, \"layer_types\": [\"full_attention\", \"linear_attention\","
                 " \"sliding_attention\", \"conv_attention\"], \"hidden_size\": 64}",
                 cfg, sizeof cfg);
    Q4nxSemantics s;
    q4nx_semantics_from_config(cfg, dir, &s);

    check(s.n_layer_types == 4, "four layer_types entries parsed");
    check(s.layer_types[0] == Q4NX_LAYER_FULL, "full_attention -> Q4NX_LAYER_FULL");
    check(s.layer_types[1] == Q4NX_LAYER_LINEAR, "linear_attention -> Q4NX_LAYER_LINEAR (the GDN path)");
    check(s.layer_types[2] == Q4NX_LAYER_SLIDING, "sliding_attention -> Q4NX_LAYER_SLIDING");
    check(s.layer_types[3] == Q4NX_LAYER_OTHER, "conv_attention -> Q4NX_LAYER_OTHER (nothing implements it)");
    check(strcmp(s.unknown_layer_type, "conv_attention") == 0,
          "the refusal can quote the unknown kind by name");
    check(s.hybrid_layers == 3, "hybrid count covers linear + sliding + other, as before");

    /* 2. Only known kinds: nothing to refuse, so the name must stay empty (this is every container on this box). */
    write_config(dir,
                 "{\"num_hidden_layers\": 2, \"layer_types\": [\"full_attention\", \"linear_attention\"]}",
                 cfg, sizeof cfg);
    q4nx_semantics_from_config(cfg, dir, &s);
    check(s.unknown_layer_type[0] == '\0', "known kinds only -> no refusal name (existing containers unaffected)");
    check(s.n_layer_types == 2, "two entries parsed in the known-only case");

    /* 3. No layer_types at all (qwen3/qwen2/qwen3moe containers): also nothing to refuse. */
    write_config(dir, "{\"num_hidden_layers\": 2}", cfg, sizeof cfg);
    q4nx_semantics_from_config(cfg, dir, &s);
    check(s.unknown_layer_type[0] == '\0', "no layer_types -> no refusal name");
    check(s.n_layer_types == 0, "no layer_types -> zero kinds (forward uses full attention)");

    /* 4. Only the FIRST unknown spelling is kept: the message must not depend on the layer order. */
    write_config(dir,
                 "{\"num_hidden_layers\": 3, \"layer_types\": [\"mamba2\", \"full_attention\", \"conv_attention\"]}",
                 cfg, sizeof cfg);
    q4nx_semantics_from_config(cfg, dir, &s);
    check(strcmp(s.unknown_layer_type, "mamba2") == 0, "the first unknown kind is the one quoted");

    /* 5. A spelling that merely CONTAINS a known kind is not that kind (engine#1156).  Every one of these used to
     * map to Q4NX_LAYER_LINEAR through strstr("linear"), i.e. the forward would have run the GDN recurrence over
     * layers whose config names attention math it does not have - the silent-wrong-answer shape #1124 exists to
     * remove, re-opened by the substring.  The whole list is refused, and the first spelling is the one quoted. */
    write_config(dir,
                 "{\"num_hidden_layers\": 5, \"layer_types\": [\"full_attention\", \"chunked_linear_attention\","
                 " \"mamba2_linear\", \"nonlinear_attention\", \"sliding_window_attention\"]}",
                 cfg, sizeof cfg);
    q4nx_semantics_from_config(cfg, dir, &s);
    check(s.n_layer_types == 5, "five entries parsed in the substring case");
    check(s.layer_types[0] == Q4NX_LAYER_FULL, "full_attention is still full_attention");
    check(s.layer_types[1] == Q4NX_LAYER_OTHER, "chunked_linear_attention -> OTHER, not the GDN path");
    check(s.layer_types[2] == Q4NX_LAYER_OTHER, "mamba2_linear -> OTHER, not the GDN path");
    check(s.layer_types[3] == Q4NX_LAYER_OTHER, "nonlinear_attention -> OTHER, not the GDN path");
    check(s.layer_types[4] == Q4NX_LAYER_OTHER,
          "sliding_window_attention -> OTHER (the HF spelling is sliding_attention)");
    check(strcmp(s.unknown_layer_type, "chunked_linear_attention") == 0,
          "a substring match is quoted by name, so the container is refused instead of served");
    check(s.hybrid_layers == 4, "all four refused kinds count as hybrid, as any non-full layer does");

    /* 6. LFM2 (Lfm2ForCausalLM): no layer_types at all (its hybrid is in full_attn_idxs and in the container's
     * own tensors), q/k norms on its attention layers, and an epsilon spelled norm_eps. Served with qk_norm off
     * and eps at the default it answered "France" to a question whose answer is "Paris". */
    write_config(dir, "{\"architectures\": [\"Lfm2ForCausalLM\"], \"model_type\": \"lfm2\", \"num_hidden_layers\": 16, "
                      "\"full_attn_idxs\": [2, 5, 8, 10, 12, 14], \"norm_eps\": 1e-05, \"block_norm_eps\": 1e-05, "
                      "\"conv_L_cache\": 3, \"rope_theta\": 1000000.0}", cfg, sizeof cfg);
    q4nx_semantics_from_config(cfg, dir, &s);
    check(s.qk_norm == 1, "lfm2: per-head q/k RMSNorm is on");
    check(s.eps > 0.9e-5f && s.eps < 1.1e-5f, "lfm2: epsilon is read from norm_eps when there is no rms_norm_eps");
    check(s.n_layer_types == 0 && s.unknown_layer_type[0] == '\0', "lfm2: no layer_types, so nothing is refused here");
    check(s.rmsnorm_offset == 0, "lfm2: plain x/rms * w norms");
    write_config(dir, "{\"model_type\": \"llama\", \"num_hidden_layers\": 2, \"rms_norm_eps\": 1e-06, \"norm_eps\": 1e-05}", cfg, sizeof cfg);
    q4nx_semantics_from_config(cfg, dir, &s);
    check(s.qk_norm == 0, "llama: still no q/k norm");
    check(s.eps > 0.9e-6f && s.eps < 1.1e-6f, "rms_norm_eps wins over norm_eps when a config has both");

    /* 7. A config this reader has never been given.  The rule under test is that an unrecognised layer kind is
     * refused BY NAME and the rest of the config still parses: the refusal path must not depend on how many
     * unknown spellings there are, and a single unknown in an otherwise ordinary qwen3 config must still be quoted
     * (nothing here is a model; it is the shape a future architecture's config.json arrives in). */
    write_config(dir, "{\"model_type\": \"qwen3\", \"num_hidden_layers\": 2,"
                      " \"layer_types\": [\"full_attention\", \"attention_with_rope\"]}",
                 cfg, sizeof cfg);
    q4nx_semantics_from_config(cfg, dir, &s);
    check(s.n_layer_types == 2, "one unknown among known kinds: both entries parsed");
    check(s.layer_types[0] == Q4NX_LAYER_FULL, "one unknown among known kinds: the known one is still full attention");
    check(s.layer_types[1] == Q4NX_LAYER_OTHER, "one unknown among known kinds: the unknown one is OTHER");
    check(strcmp(s.unknown_layer_type, "attention_with_rope") == 0,
          "one unknown among known kinds: quoted by name, not silently served as a decoder");
    /* A layer_types list longer than the model's own layer count: the arrays are sized to the model, so a list
     * that overruns them must not be read past (the parser clamps; this pins that the clamp exists at all). */
    write_config(dir, "{\"model_type\": \"qwen3\", \"num_hidden_layers\": 2,"
                      " \"layer_types\": [\"full_attention\", \"full_attention\", \"full_attention\","
                      " \"full_attention\", \"full_attention\"]}",
                 cfg, sizeof cfg);
    q4nx_semantics_from_config(cfg, dir, &s);
    check(s.n_layer_types <= Q4NX_MAX_LAYERS && s.n_layer_types >= 2,
          "a layer_types list longer than num_hidden_layers is clamped, not overrun");
    check(s.unknown_layer_type[0] == '\0', "a clamped all-known list still names no refusal");

    unlink(cfg);
    rmdir(dir);
    printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "passed", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
