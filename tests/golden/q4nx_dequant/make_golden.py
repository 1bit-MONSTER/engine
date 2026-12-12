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
"""Regenerates the per-type blocks and gguf-py's own dequantised values.

engine#3848 item 3, step 3c (middle). `npu/gguf_dequant.cpp` decodes a GGUF tensor to f32, and the
oracle is `gguf.quants.dequantize` on the same bytes -- the package the converters themselves read
through. One file per type: `<name>.blocks.bin` in, `<name>.f32.bin` out, plus `meta.tsv`.

Where the bytes come from, and why it differs per type:

  * F32/F16/BF16: a deterministic f32 array encoded into the stored type (f16 and bf16 round, which is
    the point of testing them rather than comparing to the input);
  * Q4_0/Q4_1/Q8_0: `gguf.quants.quantize` -- the package implements those quantisers, so the blocks are
    real quantiser output;
  * Q4_K/Q6_K: gguf-py implements their DEQUANTISER but not their QUANTISER (`quantize_blocks` raises
    NotImplementedError), so the block FIELDS are filled directly from a seeded rng. That is enough for
    a decoder gate and it is honest about what it is: the layouts are exercised bit by bit, not the
    choices a quantiser would make. A decoder has no business knowing the latter.

    python3 tests/golden/q4nx_dequant/make_golden.py     # rewrites the files next to this one
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "third_party", "llama.cpp", "gguf-py"))
    import gguf
    from gguf.quants import quantize, dequantize

    rng = np.random.default_rng(21)
    meta = []

    def write(name, type_id, n_elements, blocks, values):
        blocks.astype(np.uint8).tofile(os.path.join(HERE, f"{name}.blocks.bin"))
        values.astype("<f4").tofile(os.path.join(HERE, f"{name}.f32.bin"))
        meta.append((name, type_id, n_elements, blocks.nbytes, values.size))

    # F32 / F16 / BF16: 512 values, encoded and read back (the rounding is the assertion)
    base = (rng.standard_normal(512) * 0.37).astype(np.float32)
    base[0], base[1], base[2] = 0.0, -1.0, 3.4028235e38  # zeros, negatives and a saturated value
    # engine#3848 review: the f16 arm covered normals, 0, -1 and an inf (FLT_MAX casts to +inf) and NOT a
    # subnormal -- the textbook bug in a hand-rolled fp16 decoder, and the one a future "simplification" of
    # `f16_at` would reintroduce with every other value still passing. The smallest subnormal (2^-24) and the
    # largest one pin both ends; both are exactly representable in f32, so the f32/F16/BF16 arms all get them.
    base[3] = float(np.float16(5.96e-08))    # 2^-24, the smallest f16 subnormal
    base[4] = float(np.float16(6.09e-05))    # the largest f16 subnormal
    for name, ty, np_ty in (("f32", gguf.GGMLQuantizationType.F32, np.float32),
                            ("f16", gguf.GGMLQuantizationType.F16, np.float16),
                            ("bf16", gguf.GGMLQuantizationType.BF16, None)):
        if np_ty is None:
            # bf16 has no numpy dtype: it is the top 16 bits of the f32, rounded to nearest even
            u = base.view(np.uint32).astype(np.uint64)
            bits = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
            blocks = bits.view(np.uint8).reshape(-1, 2)   # two bytes per element, not one
            values = (bits.astype(np.uint32) << 16).view(np.float32)
        else:
            raw = base.astype(np_ty)
            blocks = raw.view(np.uint8).reshape(-1, raw.dtype.itemsize)
            values = dequantize(blocks, ty)
        write(name, int(ty), base.size, blocks, values.reshape(-1))

    # Q4_0 / Q4_1 / Q8_0: two 32-value blocks each, from the package's own quantiser
    small = (rng.standard_normal(64) * 0.5).astype(np.float32)
    for name, ty in (("q4_0", gguf.GGMLQuantizationType.Q4_0),
                     ("q4_1", gguf.GGMLQuantizationType.Q4_1),
                     ("q8_0", gguf.GGMLQuantizationType.Q8_0)):
        blocks = quantize(small.reshape(1, -1), ty)
        blocks = np.asarray(blocks).reshape(-1)[None, :] if blocks.ndim == 1 else blocks
        blocks = np.frombuffer(blocks.tobytes(), np.uint8)
        per_block = {"q4_0": 18, "q4_1": 20, "q8_0": 34}[name]
        blocks = blocks.reshape(-1, per_block)

        # engine#3848 review: a block whose scale is ZERO never came out of `quantize()` on a normal draw, and
        # it is the case that separates `y = d * code` from anything that divides by the scale or normalises by
        # it. Built by hand (the Q4_K/Q6_K arms already do this): d = 0, codes left non-zero on purpose, and for
        # q4_1 a non-zero `m` so the block must decode to exactly m rather than to 0 or to a division by zero.
        zero = np.zeros(per_block, np.uint8)
        zero[0:2] = np.frombuffer(np.float16(0.0).tobytes(), np.uint8)          # d = 0
        body = np.frombuffer(rng.integers(0, 256, per_block - 2, dtype=np.uint8).tobytes(), np.uint8)
        zero[2:] = body
        if name == "q4_1":
            zero[2:4] = np.frombuffer(np.float16(0.5).tobytes(), np.uint8)      # m = 0.5, d stays 0
        blocks = np.vstack([blocks, zero[None, :]])
        values = dequantize(blocks, ty).reshape(-1)
        write(name, int(ty), blocks.size // per_block * 32, blocks, values)

    # Q4_K / Q6_K: fields filled directly (see the docstring), 2 blocks of 256 values
    n_k = 512
    q4k = np.zeros((2, 144), np.uint8)
    q6k = np.zeros((2, 210), np.uint8)
    for b in range(2):
        d = np.float16(0.01 * (1 + b))
        dmin = np.float16(0.004 * (1 + b))
        q4k[b, 0:2] = np.frombuffer(d.tobytes(), np.uint8)
        q4k[b, 2:4] = np.frombuffer(dmin.tobytes(), np.uint8)
        q4k[b, 4:16] = rng.integers(0, 256, 12, dtype=np.uint8)
        q4k[b, 16:144] = rng.integers(0, 256, 128, dtype=np.uint8)

        q6k[b, 0:128] = rng.integers(0, 256, 128, dtype=np.uint8)
        q6k[b, 128:192] = rng.integers(0, 256, 64, dtype=np.uint8)
        q6k[b, 192:208] = rng.integers(-128, 128, 16, dtype=np.int8).view(np.uint8)
        q6k[b, 208:210] = np.frombuffer(d.tobytes(), np.uint8)
    for name, ty, blocks in (("q4_k", gguf.GGMLQuantizationType.Q4_K, q4k),
                             ("q6_k", gguf.GGMLQuantizationType.Q6_K, q6k)):
        values = dequantize(blocks, ty).reshape(-1)
        write(name, int(ty), n_k, blocks, values)

    with open(os.path.join(HERE, "meta.tsv"), "w") as f:
        f.write("# engine#3848 item 3, step 3c (middle), made by make_golden.py from gguf.quants\n")
        f.write("# name\tggml type\telements\tblock bytes\tvalues\n")
        for row in meta:
            f.write("\t".join(str(x) for x in row) + "\n")
    print(f"wrote {len(meta)} type fixtures to {HERE}")


if __name__ == "__main__":
    main()
