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

// npu_forward_loader_test
//
// The model-generic forward's Q4NX loader (npu/forward/src/model.c) against
// crafted files written to a temporary directory: a file shorter than its
// length prefix, a header length past the end of the file, a header with no
// terminating NUL that ends exactly at the end of a page-sized file, and
// data_offsets that are reversed, wrap around, or end past the file are all
// refused or parsed without reading outside the mapping; a well-formed file
// loads and its tensor data stays inside the file.  The loader is plain C, so
// this runs without the NPU runtime.
#define _POSIX_C_SOURCE 200809L  /* mkdtemp */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE  /* mkdtemp is hidden by _POSIX_C_SOURCE on Darwin (engine#3883) */
#endif
#include "model.h"

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures = 0;
static char dir[64];

static void check(int ok, const char* what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) failures++;
}

/* fopen with 0600. These are crafted inputs in a temp directory, and the default umask
 * would leave them readable, and on a permissive umask writable, by every local user
 * (CodeQL cpp/world-writable-file-creation). */
static FILE* open_private(const char* path) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    return fd >= 0 ? fdopen(fd, "wb") : NULL;
}

/* Writes the length prefix `len`, `header`, then `data_bytes` zero bytes; returns the path. */
static const char* write_file(const char* name, uint64_t len, const char* header, size_t data_bytes) {
    static char path[128];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE* f = open_private(path);
    if (!f) return path;
    fwrite(&len, 8, 1, f);
    fwrite(header, 1, strlen(header), f);
    for (size_t i = 0; i < data_bytes; i++) fputc(0, f);
    fclose(f);
    return path;
}

static ModelWeights* load(const char* path) {
    ModelConfig c = QWEN3_0_6B_CONFIG;
    return model_load(path, c);
}

int main(void) {
    snprintf(dir, sizeof dir, "/tmp/npu_forward_loader_test.XXXXXX");
    if (!mkdtemp(dir)) return 2;

    {   /* well-formed */
        const char* h = "{\"model.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
        ModelWeights* m = load(write_file("good.q4nx", strlen(h), h, 8));
        check(m != NULL, "a well-formed file loads");
        if (m) {
            TensorDesc* t = model_tensor_by_name(m, "model.norm.weight");
            check(t && t->data_size == 8 && model_tensor_data(m, t) != NULL, "its tensor data is in the file");
            TensorDesc bad = *t;
            bad.data_offset = 1u << 30;
            check(model_tensor_data(m, &bad) == NULL, "a descriptor past the end of the file gets no data");
            model_free(m);
        }
    }
    {   /* LFM2's hybrid: a layer with shortconv.in_proj is a convolution layer, and the count names the first */
        const char* h =
            "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]},"
            "\"model.layers.1.shortconv.in_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[8,16]},"
            "\"model.layers.1.shortconv.conv.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[16,24]},"
            "\"model.layers.1.shortconv.out_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[24,32]},"
            "\"model.layers.2.self_attn.q_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[32,40]},"
            "\"model.layers.3.shortconv.in_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[40,48]},"
            "\"model.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[48,56]}}";
        ModelWeights* m = load(write_file("lfm2.q4nx", strlen(h), h, 56));
        check(m != NULL, "a container with short-convolution layers loads (the loader reads them)");
        if (m) {
            int first = -2;
            check(model_shortconv_layers(m, 4, &first) == 2 && first == 1,
                  "two of its first four layers are convolution layers, and the first is layer 1");
            check(model_shortconv_layers(m, 1, &first) == 0 && first == -1, "none among the layers before it");
            check(model_shortconv_layers(m, 4, NULL) == 2, "the count does not need the index");
            model_free(m);
        }
        const char* plain = "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
        ModelWeights* q = load(write_file("dense.q4nx", strlen(plain), plain, 8));
        if (q) {
            int first = -2;
            check(model_shortconv_layers(q, 4, &first) == 0 && first == -1, "an attention-only container has none");
            model_free(q);
        } else {
            check(0, "an attention-only container loads");
        }
        int first = -2;
        check(model_shortconv_layers(NULL, 4, &first) == 0 && first == -1, "no model, none");
    }
    {   /* shorter than the length prefix */
        char path[128];
        snprintf(path, sizeof path, "%s/short.q4nx", dir);
        FILE* f = open_private(path);
        fputs("abc", f);
        fclose(f);
        check(load(path) == NULL, "a file shorter than 8 bytes is refused");
    }
    {   /* header length past the end of the file */
        const char* h = "{}";
        check(load(write_file("len.q4nx", UINT64_MAX - 4, h, 0)) == NULL, "a header length past the end is refused");
    }
    {   /* a header with no closing quote or NUL, ending exactly at a page boundary */
        char h[4096 - 8 + 1];
        memset(h, 'x', sizeof h - 1);
        h[sizeof h - 1] = '\0';
        memcpy(h, "{\"a.weight\":{\"dtype\":\"", 22);
        ModelWeights* m = load(write_file("open.q4nx", sizeof h - 1, h, 0));
        check(1, "an unterminated header is parsed inside the file");
        if (m) model_free(m);
    }
    {   /* engine#845: the importer's own manifest lives under `__metadata__` and repeats every
         * tensor's name, dtype and shape (a `q4_1` source dtype, no data_offsets).  A flat walk of
         * the JSON paired those records with the real table and resolved this model's embedding to
         * a 4-bit descriptor over the next tensor's bytes, so init failed on a dequant of the wrong
         * thing.  The real table must win, and the manifest must contribute no tensor at all. */
        const char* h =
            "{\"__metadata__\":{\"format\":\"q4nx\",\"tensors\":["
            "{\"name\":\"model.embed_tokens.weight\",\"dtype\":\"q4_1\",\"shape\":[8,4]},"
            "{\"name\":\"lm_head.weight\",\"dtype\":\"q4_1\",\"shape\":[8,4]}]},"
            "\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[8,4],\"data_offsets\":[0,64]}}";
        ModelWeights* m = load(write_file("meta.q4nx", strlen(h), h, 64));
        check(m != NULL, "a container with a __metadata__ manifest loads");
        if (m) {
            TensorDesc* t = model_tensor_by_name(m, "model.embed_tokens.weight");
            check(t && strcmp(t->dtype, "BF16") == 0 && t->data_size == 64,
                  "the real tensor table wins over the manifest record with the same name");
            TensorDesc* lm = model_tensor_by_name(m, "lm_head.weight");
            check(lm == NULL || lm->data_size == 0,
                  "a manifest entry creates no tensor of its own");
            model_free(m);
        }
    }
    {   /* reversed, wrapping and past-the-end data_offsets */
        const char* cases[][2] = {
            {"rev.q4nx", "{\"w.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[8,0]}}"},
            {"wrap.q4nx", "{\"w.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":"
                          "[18446744073709550000,18446744073709551000]}}"},
            {"past.q4nx", "{\"w.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,1073741824]}}"},
        };
        for (int i = 0; i < 3; i++) {
            char what[96];
            snprintf(what, sizeof what, "bad data_offsets are refused (%s)", cases[i][0]);
            check(load(write_file(cases[i][0], strlen(cases[i][1]), cases[i][1], 8)) == NULL, what);
        }
    }
    {   /* engine#1185: an imported container's I8 weight rows are 6,144-byte q4_1f chunks (fp32
         * scale/zero). The kernels here dequantise 5,120-byte q4_1 tiles in-kernel, so reading those
         * bytes as one would silently decode parameters as codes; the loader must refuse by name. */
        const char* h = "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"I8\",\"shape\":[256,6144],"
                        "\"data_offsets\":[0,1572864]}}";
        check(load(write_file("fp32.q4nx", strlen(h), h, 1572864)) == NULL,
              "a 6,144-byte q4_1f (imported fp32) container is refused, not misdecoded");
        const char* b = "{\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[8,6144],"
                        "\"data_offsets\":[0,98304]}}";
        ModelWeights* m = load(write_file("wide.q4nx", strlen(b), b, 98304));
        check(m != NULL, "a plain bf16 tensor 6,144 columns wide (not I8) still loads");
        if (m) model_free(m);
        /* ... and the device form the serve layer hands it after q4nx::device_form()/as_q4_1()
         * (npu/q4nx_device.cpp) -- 5,120-byte I8 tiles -- is what loads. */
        const char* d = "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"I8\",\"shape\":[256,5120],"
                        "\"data_offsets\":[0,1310720]}}";
        ModelWeights* dm = load(write_file("devform.q4nx", strlen(d), d, 1310720));
        check(dm != NULL, "the converted 5,120-byte q4_1 device form loads");
        if (dm) {
            TensorDesc* t = model_tensor_by_name(dm, "model.layers.0.self_attn.q_proj.weight");
            check(t != NULL && t->ndim == 2 && t->shape[1] == 5120,
                  "its I8 rows are one 5,120-byte tile wide");
            model_free(dm);
        }
    }
    /* engine#1786 (item F1): three of the fifty-eight NPU2 model sources spell the per-layer prefix
     * `model.layer.` (singular) where this forward addresses `model.layers.`. model_tensor_by_name() retries the lookup
     * with the other spelling AFTER an exact match has failed, and this helper is the whole of that rewrite -- so it
     * must swap the leading prefix and nothing else: a global replace would corrupt a tensor that carries the same text
     * further along, and a near-miss prefix must be left alone rather than "helpfully" matched. */
    {
        char alt[512];
        check(model_tensor_name_alt("model.layers.0.input_layernorm.weight", alt, sizeof alt) == 1 &&
                  strcmp(alt, "model.layer.0.input_layernorm.weight") == 0,
              "ALT: model.layers. -> model.layer., the rest untouched");
        check(model_tensor_name_alt("model.layer.0.input_layernorm.weight", alt, sizeof alt) == 1 &&
                  strcmp(alt, "model.layers.0.input_layernorm.weight") == 0,
              "ALT: and back, model.layer. -> model.layers.");
        check(model_tensor_name_alt("lm_head.weight", alt, sizeof alt) == 0,
              "ALT: a model-level tensor has no per-layer spelling to try");
        check(model_tensor_name_alt("model.layersX.0.proj.weight", alt, sizeof alt) == 0,
              "ALT: a near-miss prefix is not matched helpfully");
        check(model_tensor_name_alt("model.layers.0.a.weight", alt, 16) == 0,
              "ALT: a too-small buffer reports no alternative rather than truncating");
    }
    char cmd[96];
    snprintf(cmd, sizeof cmd, "rm -rf %s", dir);
    if (system(cmd) != 0) fprintf(stderr, "could not remove %s\n", dir);
    printf("%s\n", failures ? "FAILED" : "all cases ok");
    return failures ? 1 : 0;
}
