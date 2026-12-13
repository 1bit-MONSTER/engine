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
//
// gguf_dump_tensor FILE.gguf TENSOR [OFF N] -- print N values of one tensor, dequantised by ggml itself.
//
// Why this exists: comparing two GGUF files tensor by tensor is how a conversion bug gets named, and a hand-written
// dequantiser cannot do it. Twice in one session a decoder written by hand agreed with the author's assumption rather
// than with the file (Q4_K unpacked as if it were 16-byte spans instead of 64; a type tag read as Q4_K when the tensor
// was Q5_K), and both times the disagreement looked like a defect in the *converted* file. ggml is the arbiter: this
// calls `ggml_get_type_traits(type)->to_float()`, the same code the runtime uses.
//
// Build (from the engine tree, with a llama.cpp build directory that has libggml):
//
//   gcc -O2 -o /tmp/gguf_dump_tensor tools/gguf_dump_tensor.c \
//       -I third_party/llama.cpp/ggml/include \
//       -L <build>/bin -lggml -lggml-base -Wl,-rpath,$PWD/<build>/bin
//
// Then compare the same window of the same tensor in two files:
//
//   ./gguf_dump_tensor A.gguf blk.0.ffn_gate_exps.weight 1048576 1024 > a.txt
//   ./gguf_dump_tensor B.gguf blk.0.ffn_gate_exps.weight 1048576 1024 > b.txt
//   python3 -c "import numpy as np;a=np.loadtxt('a.txt');b=np.loadtxt('b.txt');print(np.corrcoef(a,b)[0,1])"
//
// The offset matters: a comparison at element 0 only ever checks the first rows of the first expert, which is how a
// sweep once reported 756 of 756 tensors agreeing while the mixture-of-experts weights were wrong throughout.
#include "ggml.h"
#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s FILE.gguf TENSOR [OFF N]\n", argv[0]);
        return 2;
    }
    const long long off  = argc > 3 ? atoll(argv[3]) : 0;
    const long long want = argc > 4 ? atoll(argv[4]) : 16;

    struct ggml_context * ctx = NULL;
    struct gguf_init_params params = { .no_alloc = false, .ctx = &ctx };
    struct gguf_context * g = gguf_init_from_file(argv[1], params);
    if (g == NULL) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    struct ggml_tensor * t = ggml_get_tensor(ctx, argv[2]);
    if (t == NULL) { fprintf(stderr, "%s has no tensor %s\n", argv[1], argv[2]); gguf_free(g); return 1; }

    const int64_t n = ggml_nelements(t);
    float * buf = malloc(sizeof(float) * (size_t) n);
    if (buf == NULL) { fprintf(stderr, "out of memory for %lld values\n", (long long) n); gguf_free(g); return 1; }
    ggml_get_type_traits(t->type)->to_float(t->data, buf, n);

    printf("# %s %s ne=[%ld,%ld,%ld,%ld] n=%ld off=%lld\n", t->name, ggml_type_name(t->type),
           (long) t->ne[0], (long) t->ne[1], (long) t->ne[2], (long) t->ne[3], (long) n, off);
    for (long long i = 0; i < want && off + i < n; i++) {
        printf("%.9g\n", buf[off + i]);
    }
    free(buf);
    gguf_free(g);
    return 0;
}
