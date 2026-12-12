#!/usr/bin/env python3
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Regenerates one blob per (type, kind, chunk) case: the input tensor bytes and `encode()`'s output.

engine#3848 item 3, step 3c (back). `npu/q4nx_blob.cpp` is `encode()` from tools/gguf_to_q4nx.py, and
`encode()` is the one place where every earlier slice meets -- the split, the dequantiser, the
re-quantiser, the tiler and the Q8 encoder. So the oracle is the converter itself, on every path the
packer can take:

  * bf16 from F32 / BF16 / Q4_K     (norms, the embedding, the router)
  * tiles, EXACT, from Q4_0 / Q4_1 / Q4_K
  * tiles, RE-QUANTISED, from F32 / Q6_K
  * expert-tiles from a Q4_K stack  (rows = experts x per-expert rows)
  * Q8 chunks from F32 / Q6_K       (--dtype8)

Each case writes `<name>.in.bin` (the GGUF tensor's own bytes), `<name>.out.bin` (what `encode()`
produced) and a line in `meta.tsv` with the ggml type, the geometry and whether the converter called the
result exact. The tensor data is synthetic but in the file's own encoding, so the block layouts are the
real ones; the magnitudes are small so a re-quantised case cannot saturate.

    python3 tests/golden/q4nx_blob/make_golden.py     # rewrites the files next to this one
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TILE, Q8 = 5120, 8704


class T:
    """The converter's tensor interface: name, shape (ne order), type, data, n_bytes."""

    def __init__(self, name, shape, tensor_type, data):
        self.name = name
        self.shape = tuple(shape)
        self.tensor_type = tensor_type
        self.data = data
        self.n_bytes = data.nbytes


def main():
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "third_party", "llama.cpp", "gguf-py"))
    import gguf
    import gguf_to_q4nx as G
    from gguf.quants import quantize

    rng = np.random.default_rng(31)
    rows, cols = 64, 256            # ne1 = 64 rows, ne0 = 256 columns (one 256-wide block per row)
    experts = 2
    w = (rng.standard_normal((rows, cols)) * 0.03).astype(np.float32)
    w_stack = (rng.standard_normal((experts * rows, cols)) * 0.03).astype(np.float32)

    def blocks(name, arr, ty):
        """The tensor's bytes in the file's own encoding.

        F32/BF16 are written directly; Q4_0/Q4_1 come from gguf's own quantiser; Q4_K/Q6_K cannot be
        quantised by gguf-py (`quantize_blocks` raises NotImplementedError), so their block FIELDS are
        filled from the seeded rng -- enough to exercise the split/encode path bit for bit, and honest
        about not pretending to be a quantiser's choices."""
        arr = np.asarray(arr, np.float32)
        if ty == gguf.GGMLQuantizationType.F32:
            return arr.astype("<f4").reshape(-1).view(np.uint8)
        if ty == gguf.GGMLQuantizationType.BF16:
            u = arr.view(np.uint32).astype(np.uint64)
            bits = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
            return bits.view(np.uint8).reshape(-1)
        if ty in (gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q6_K):
            rows_total = int(np.prod(arr.shape)) // (arr.shape[-1] if arr.ndim > 1 else arr.size)
            cols = arr.shape[-1]
            per_row = cols // 256
            n_blocks = rows_total * per_row
            width = 144 if ty == gguf.GGMLQuantizationType.Q4_K else 210
            raw = np.zeros((n_blocks, width), np.uint8)
            for i in range(n_blocks):
                d = np.float16(0.01 * (1 + i % 7))
                dmin = np.float16(0.004 * (1 + i % 5))
                f = 208 if width == 210 else 0
                if width == 210:
                    raw[i, 0:192] = rng.integers(0, 256, 192, dtype=np.uint8)
                    raw[i, 192:208] = rng.integers(-128, 128, 16, dtype=np.int8).view(np.uint8)
                else:
                    raw[i, 0:2] = np.frombuffer(d.tobytes(), np.uint8)
                    raw[i, 2:4] = np.frombuffer(dmin.tobytes(), np.uint8)
                    raw[i, 4:16] = rng.integers(0, 256, 12, dtype=np.uint8)
                    raw[i, 16:] = rng.integers(0, 256, 128, dtype=np.uint8)
                raw[i, f:f + 2] = np.frombuffer(d.tobytes(), np.uint8)
            return raw.reshape(-1)
        return np.frombuffer(np.asarray(quantize(arr.reshape(1, -1) if arr.ndim == 1 else arr, ty)).tobytes(),
                             np.uint8)

    cases = []

    def add(name, tensor, kind, chunk):
        enc, exact = G.encode(tensor, kind, chunk)
        np.frombuffer(tensor.data.tobytes(), np.uint8).tofile(os.path.join(HERE, f"{name}.in.bin"))
        np.frombuffer(enc, np.uint8).tofile(os.path.join(HERE, f"{name}.out.bin"))
        # a 1-D tensor (a norm) has no row/column pair: the C++ side takes rows=1, cols=n for it, and
        # the bf16 path only needs the element count
        # an expert stack's rows are experts x per-expert rows (its ne2 is the expert axis), so the
        # encoder is handed the effective row count, exactly as the planner's blob_shape computes it
        rows_c = int(np.prod(tensor.shape[1:])) if len(tensor.shape) > 1 else 1
        cols_c = tensor.shape[0]
        cases.append((name, int(tensor.tensor_type), rows_c, cols_c, kind, chunk, int(exact), len(enc)))

    # bf16 (norms / embedding / router)
    add("bf16_f32", T("output_norm.weight", (cols,), gguf.GGMLQuantizationType.F32,
                      blocks("", w.reshape(-1)[:cols], gguf.GGMLQuantizationType.F32)), "bf16", TILE)
    add("bf16_bf16", T("token_embd.weight", (cols, rows), gguf.GGMLQuantizationType.BF16,
                       blocks("", w, gguf.GGMLQuantizationType.BF16)), "bf16", TILE)
    # tiles, exact
    for ty, name in ((gguf.GGMLQuantizationType.Q4_0, "q4_0"), (gguf.GGMLQuantizationType.Q4_1, "q4_1"),
                     (gguf.GGMLQuantizationType.Q4_K, "q4_k")):
        add(f"tiles_{name}", T(f"blk.0.attn_q.weight", (cols, rows), ty, blocks("", w, ty)), "tiles", TILE)
    # tiles, re-quantised
    add("tiles_f32", T("blk.0.attn_q.weight", (cols, rows), gguf.GGMLQuantizationType.F32,
                       blocks("", w, gguf.GGMLQuantizationType.F32)), "tiles", TILE)
    add("tiles_q6_k", T("blk.0.ffn_down.weight", (cols, rows), gguf.GGMLQuantizationType.Q6_K,
                        blocks("", w, gguf.GGMLQuantizationType.Q6_K)), "tiles", TILE)
    # an expert stack: ne1 x ne0 x experts, so the rows are experts * rows
    stack = T("blk.0.ffn_gate_exps.weight", (cols, rows, experts), gguf.GGMLQuantizationType.Q4_K,
              blocks("", w_stack, gguf.GGMLQuantizationType.Q4_K))
    add("expert_tiles_q4_k", stack, "expert-tiles", TILE)
    # Q8 chunks (--dtype8): a type that is not exact, so the packer would ask for this
    add("q8_f32", T("blk.0.attn_q.weight", (cols, rows), gguf.GGMLQuantizationType.F32,
                    blocks("", w, gguf.GGMLQuantizationType.F32)), "tiles", Q8)
    add("q8_q6_k", T("blk.0.ffn_down.weight", (cols, rows), gguf.GGMLQuantizationType.Q6_K,
                     blocks("", w, gguf.GGMLQuantizationType.Q6_K)), "tiles", Q8)

    with open(os.path.join(HERE, "meta.tsv"), "w") as f:
        f.write("# engine#3848 item 3, step 3c (back), made by calling tools/gguf_to_q4nx.py encode()\n")
        f.write("# name\tggml type\tshape0\tshape1\tkind\tchunk\texact\tbytes\n")
        for c in cases:
            f.write("\t".join(str(x) for x in c) + "\n")
    print(f"wrote {len(cases)} cases to {HERE}")


if __name__ == "__main__":
    main()
