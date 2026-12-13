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
//   gcc -O2 -o /tmp/gguf_dump_tensor tools/gguf_dump_tensor.c -I third_party/llama.cpp/ggml/include
//       -L <build>/bin -lggml -lggml-base -Wl,-rpath,$PWD/<build>/bin        (one line; wrapped here for reading)
//
// Then compare the same window of the same tensor in two files:
//
//   ./gguf_dump_tensor A.gguf blk.0.ffn_gate_exps.weight 1048576 1024 > a.txt
//   ./gguf_dump_tensor B.gguf blk.0.ffn_gate_exps.weight 1048576 1024 > b.txt
//
// Memory: metadata only (`no_alloc = true`) plus a read-only mapping of the file, and only the blocks the window
// touches are dequantised -- measured 9.5 MB resident for four values deep inside a 745 MB file. A tensor whose type
// has no standalone dequantiser (the C1_G16_K* compound types) is refused by name rather than dereferenced.
//   python3 -c "import numpy as np;a=np.loadtxt('a.txt');b=np.loadtxt('b.txt');print(np.corrcoef(a,b)[0,1])"
//
// The offset matters: a comparison at element 0 only ever checks the first rows of the first expert, which is how a
// sweep once reported 756 of 756 tensors agreeing while the mixture-of-experts weights were wrong throughout.
#include "ggml.h"
#include "gguf.h"
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s FILE.gguf TENSOR [OFF N]\n", argv[0]);
        return 2;
    }
    const long long off  = argc > 3 ? atoll(argv[3]) : 0;
    long long want = argc > 4 ? atoll(argv[4]) : 16;

    struct ggml_context * ctx = NULL;
    // no_alloc: metadata only -- the tensor bytes come from our own read-only mapping, so a 66 GB container costs
    // address space and page cache rather than 66 GB of RSS (measured: 57 GB resident with no_alloc = false).
    struct gguf_init_params params = { .no_alloc = true, .ctx = &ctx };
    struct gguf_context * g = gguf_init_from_file(argv[1], params);
    if (g == NULL) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    struct ggml_tensor * t = ggml_get_tensor(ctx, argv[2]);
    if (t == NULL) { fprintf(stderr, "%s has no tensor %s\n", argv[1], argv[2]); gguf_free(g); return 1; }

    const int64_t n = ggml_nelements(t);
    if (off >= n) {
        // an empty output file reads, to a correlation script, as "identical input" -- say it instead
        fprintf(stderr, "off %lld is past the end (%lld values)\n", off, (long long) n);
        printf("# %s %s ne=[%ld,%ld,%ld,%ld] n=%ld off=%lld\n", t->name, ggml_type_name(t->type),
               (long) t->ne[0], (long) t->ne[1], (long) t->ne[2], (long) t->ne[3], (long) n, off);
        gguf_free(g);
        return 1;
    }
    if (want > n - off) want = n - off;

    // Only the BLOCKS this window touches are dequantised: a full-tensor buffer is 1.07 GB for the expert stacks this
    // tool exists to compare, and the whole point of the offset argument is to look deep inside one.  `to_float` works
    // a block at a time, so the window starts at its block boundary and the first few values are skipped when printing.
    const int64_t bs    = ggml_blck_size(t->type);           // values per block
    const int64_t bsize = ggml_type_size(t->type);           // bytes per block
    const int64_t first = (off / bs) * bs;                   // block-aligned start <= off
    const int64_t last  = ((off + want + bs - 1) / bs) * bs; // block-aligned end >= off+want
    const int64_t nvals = last - first;

    float * buf = malloc(sizeof(float) * (size_t) nvals);
    if (buf == NULL) { fprintf(stderr, "out of memory for %lld values\n", (long long) nvals); gguf_free(g); return 1; }
    // locate this tensor's bytes in the mapping: gguf gives the data-section offset, and the tensor's own offset
    // inside it. `t->data` is NULL under no_alloc.
    const int tidx = gguf_find_tensor(g, argv[2]);
    if (tidx < 0) { fprintf(stderr, "%s has no tensor %s\n", argv[1], argv[2]); gguf_free(g); return 1; }
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { fprintf(stderr, "cannot open %s\n", argv[1]); gguf_free(g); return 1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { fprintf(stderr, "cannot stat %s\n", argv[1]); close(fd); gguf_free(g); return 1; }
    void * map = mmap(NULL, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { fprintf(stderr, "cannot map %s\n", argv[1]); close(fd); gguf_free(g); return 1; }
    const char * data = (const char *) map + gguf_get_data_offset(g) + (size_t) gguf_get_tensor_offset(g, tidx);

    const struct ggml_type_traits * tr = ggml_get_type_traits(t->type);
    if (tr->to_float == NULL && t->type == GGML_TYPE_F32) {
        // f32 has no `to_float` because there is nothing to do: ggml's own convention is a NULL converter for the
        // identity case, and a value slice is a memcpy.
        memcpy(buf, data + (first / bs) * bsize, (size_t) nvals * sizeof(float));
    } else if (tr->to_float == NULL) {
        // The compound types our own converter writes for HGN code 5 (C1_G16_K2048 / C1_G16_K512) carry their scales
        // in companion tensors and have no standalone dequantiser, so the loader refuses rather than guess -- and so
        // does this, with a sentence instead of a NULL dereference. Without this the first use on a converted q4c
        // file (the files this tool exists for) dies with a signal.
        fprintf(stderr, "%s is %s, which has no standalone dequantiser (its companions carry the scales)\n",
                argv[2], ggml_type_name(t->type));
        free(buf); munmap(map, (size_t) st.st_size); close(fd); gguf_free(g);
        return 1;
    } else {
        tr->to_float(data + (first / bs) * bsize, buf, nvals);
    }

    printf("# %s %s ne=[%ld,%ld,%ld,%ld] n=%ld off=%lld\n", t->name, ggml_type_name(t->type),
           (long) t->ne[0], (long) t->ne[1], (long) t->ne[2], (long) t->ne[3], (long) n, off);
    for (long long i = off; i < off + want; i++) {
        printf("%.9g\n", buf[i - first]);
    }
    free(buf);
    munmap(map, (size_t) st.st_size);
    close(fd);
    gguf_free(g);
    return 0;
}
