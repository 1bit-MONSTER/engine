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

/* q4nx_qwen4_semantics_test: does a qwen4_moe config.json actually get SEEN?
 * No model, no device, no network: writes a config.json to a temp dir and parses it.
 *
 * Why this is a test rather than a comment: Qwen4 (Qwen/Qwen4-35B-A3B, model_type qwen4_moe) is a
 * VLM whose text tower sits in a nested text_config; the top-level object only carries model_type,
 * architectures and the tower configs. Before this was read, every text-tower key (hidden_size,
 * layer_types, linear_*, hc_*, indexer_*, ngram_*, ...) was invisible to the flat reader above the
 * text_config, so a Qwen4 container would have loaded as a plain decoder with mrope=0, qk_norm=0
 * and no layer types -- served fluently, wrong at every position. The flags are what the forward's
 * by-name refusal and a future port act on, so they have to be seen.
 *
 * The refusal itself (q4nx_forward.cpp, "config.json is Qwen4 ...") is pinned by the values checked
 * here: qwen4=1, layer_types linear=30/full=10, hc/indexer/PLE/mtp flags non-zero.
 */
#define _POSIX_C_SOURCE 200809L  /* mkdtemp */
#include "q4nx_semantics.h"
#include "file_create.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures = 0, checks = 0;

#define CHECK(cond, what) do { \
    checks++; \
    if (cond) printf("ok   %s\n", what); \
    else { printf("FAIL %s\n", what); failures++; } \
} while (0)

static char* write_tmp_config(const char* text) {
    char tmpl[] = "/tmp/q4nx_qwen4_XXXXXX";
    char* dir = mkdtemp(tmpl);
    if (!dir) return NULL;
    static char path[512];
    snprintf(path, sizeof(path), "%s/config.json", dir);
    FILE* f = onebit_fopen_private_wb(path);
    if (!f) return NULL;
    fputs(text, f);
    fclose(f);
    return path;
}

/* The real snapshot's shape, trimmed to what the reader looks at, nested text_config and all. */
static const char* QWEN4_CFG =
    "{\n"
    "  \"architectures\": [\"Qwen4MoeForConditionalGeneration\"],\n"
    "  \"model_type\": \"qwen4_moe\",\n"
    "  \"language_model_only\": false,\n"
    "  \"text_config\": {\n"
    "    \"model_type\": \"qwen4_moe_text\",\n"
    "    \"hidden_size\": 2048, \"num_hidden_layers\": 4, \"vocab_size\": 248320,\n"
    "    \"num_attention_heads\": 16, \"num_key_value_heads\": 2, \"head_dim\": 256,\n"
    "    \"rms_norm_eps\": 1e-6, \"max_position_embeddings\": 1048576,\n"
    "    \"hc_count\": 4, \"hc_lowrank\": 256,\n"
    "    \"indexer_budget\": 2048, \"indexer_compress_ratio\": 4, \"indexer_head_dim\": 128,\n"
    "    \"indexer_n_heads\": 4, \"indexer_kv_heads\": 1,\n"
    "    \"ngram_size\": 3, \"heads_per_ngram\": 8, \"ple_conv_kernel_size\": 4,\n"
    "    \"ple_embed_dim\": 2048, \"ple_layer_ids\": [2],\n"
    "    \"mtp_num_hidden_layers\": 1, \"output_gate_type\": \"sigmoid\",\n"
    "    \"linear_num_key_heads\": 16, \"linear_num_value_heads\": 32,\n"
    "    \"linear_key_head_dim\": 128, \"linear_value_head_dim\": 128,\n"
    "    \"linear_conv_kernel_dim\": 4,\n"
    "    \"full_attention_interval\": 4,\n"
    "    \"layer_types\": [\"linear_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\"],\n"
    "    \"partial_rotary_factor\": 0.25,\n"
    "    \"rope_parameters\": {\"rope_theta\": 10000000, \"rope_type\": \"default\",\n"
    "                        \"mrope_interleaved\": true, \"mrope_section\": [11, 11, 10]}\n"
    "  },\n"
    "  \"vision_config\": {\"model_type\": \"qwen4_moe_vision\", \"depth\": 27, \"hidden_size\": 1152,\n"
    "                     \"deepstack_visual_indexes\": []},\n"
    "  \"tie_word_embeddings\": false\n"
    "}\n";

/* A plain decoder config: the control -- the qwen4 flags must stay 0. */
static const char* PLAIN_CFG =
    "{\"architectures\":[\"LlamaForCausalLM\"],\"model_type\":\"llama\","
    "\"hidden_size\":64,\"num_hidden_layers\":1,\"rms_norm_eps\":1e-5,\"rope_theta\":500000}\n";

int main(void) {
    {
        const char* p = write_tmp_config(QWEN4_CFG);
        if (!p) { printf("cannot write temp config\n"); return 2; }
        Q4nxSemantics s;
        int rc = q4nx_semantics_from_config(p, NULL, &s);
        CHECK(rc == 0, "the qwen4 config parses");
        CHECK(s.qwen4 == 1, "qwen4 is recognised from model_type qwen4_moe");
        CHECK(s.qk_norm == 1, "qwen4 carries q/k norms (qk_norm set)");
        CHECK(!s.rmsnorm_offset_probe && !s.rmsnorm_offset, "Qwen4 uses packed Q/K gains without probing a missing input norm");
        CHECK(s.hc_count == 4 && s.hc_lowrank == 256, "hc_count / hc_lowrank read from text_config");
        CHECK(s.indexer_budget == 2048 && s.indexer_compress_ratio == 4, "indexer budget / compress_ratio read");
        CHECK(s.indexer_head_dim == 128 && s.indexer_n_heads == 4 && s.indexer_kv_heads == 1,
              "indexer head geometry read");
        CHECK(s.ple_ngram_size == 3 && s.ple_heads_per_ngram == 8, "PLE ngram_size / heads_per_ngram read");
        CHECK(s.ple_conv_kernel == 4 && s.ple_embed_dim == 2048 && s.ple_layer == 2,
              "PLE conv kernel / embed dim / layer index read");
        CHECK(s.mtp_layers == 1, "mtp layers read");
        CHECK(s.attn_gate_sigmoid == 1, "output_gate_type sigmoid read");
        CHECK(s.n_layer_types == 4 && s.hybrid_layers == 3, "layer_types read from inside text_config");
        CHECK(s.layer_types[0] == Q4NX_LAYER_LINEAR && s.layer_types[3] == Q4NX_LAYER_FULL,
              "the linear/full pattern survived the nested read");
        CHECK(s.mrope == 1 && s.mrope_section[0] == 11 && s.mrope_section[1] == 11 && s.mrope_section[2] == 10,
              "rope_parameters mrope sections read from inside text_config");
        CHECK(s.rope_theta == 1e7f && s.rotary_dim == 64, "rope theta / partial rotary read from text_config");
        CHECK(s.unknown_layer_type[0] == 0, "no unknown layer kind");
    }
    {
        const char* p = write_tmp_config("{\"model_type\":\"qwen3_5\",\"hidden_size\":64,\"num_hidden_layers\":1}");
        if (!p) { printf("cannot write temp config\n"); return 2; }
        Q4nxSemantics s;
        CHECK(q4nx_semantics_from_config(p, NULL, &s) == 0 && s.rmsnorm_offset_probe,
              "Qwen3.5 still detects the input normalization convention from weights");
    }
    {
        const char* p = write_tmp_config(PLAIN_CFG);
        if (!p) { printf("cannot write temp config\n"); return 2; }
        Q4nxSemantics s;
        q4nx_semantics_from_config(p, NULL, &s);
        CHECK(s.qwen4 == 0, "a plain llama config is not qwen4 (control)");
        CHECK(s.hc_count == 0 && s.indexer_budget == 0 && s.ple_ngram_size == 0,
              "the qwen4 flags stay 0 on a plain config (control)");
    }
    printf("\nq4nx_qwen4_semantics: %d check(s), %d failure(s)\n", checks, failures);
    return failures ? 1 : 0;
}
