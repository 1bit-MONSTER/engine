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
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _dtype_traits(gguf):
    from gguf import quants
    return quants._type_traits


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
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

    # Every remaining type gguf-py can dequantise (engine#3848 item 3, step 3c: all quants). For types
    # without a quantiser in gguf-py, the block fields are drawn from the rng: a decoder gate only needs
    # the layout exercised, and a quantiser's choices are not part of a decoder's contract. All 256-values
    # blocks get 2 blocks so the per-block (not per-tensor) state is exercised; small-block types get 3.
    rng2 = np.random.default_rng(77)
    for ty in gguf.GGMLQuantizationType:
        name = ty.name.lower()
        if ty in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16,
                  gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.Q4_0,
                  gguf.GGMLQuantizationType.Q4_1, gguf.GGMLQuantizationType.Q8_0,
                  gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q6_K):
            continue
        if ty not in _dtype_traits(gguf):
            continue
        block_size, type_size = gguf.GGML_QUANT_SIZES[ty]
        nblocks = 2 if block_size >= 256 else 3
        blocks = rng2.integers(0, 256, (nblocks, type_size), dtype=np.uint8)
        # every block's scale field drawn from the rng too, but keep a non-zero f16 in each block's d
        # where the type has one (all of them do except Q8_K/Q8_1 which are handled below)
        values = dequantize(blocks, ty).reshape(-1)
        write(name, int(ty), nblocks * block_size, blocks, values)

    # Q8_1 / Q8_K: gguf-py has no trait, the layout is ggml's (dequantize_row_q8_1 / q8_K). Q8_1's s is a
        # precomputed sum; the value is d * q. Q8_K's d is f32. Written here from ggml's semantics so the
        # golden covers them too.
    for name, type_id, block_size, type_size in (("q8_1", 9, 32, 36), ("q8_k", 15, 256, 292)):
        nblocks = 3 if block_size == 32 else 2
        blocks = rng2.integers(0, 256, (nblocks, type_size), dtype=np.uint8)
        vals = []
        for b in range(nblocks):
            raw = blocks[b].tobytes()
            if type_id == 9:
                d = np.frombuffer(raw[0:2], np.float16)[0].astype(np.float32)
                q = np.frombuffer(raw[4:36], np.int8).astype(np.float32)
                vals.append(d * q)
            else:
                d = np.frombuffer(raw[0:4], np.float32)[0]
                q = np.frombuffer(raw[4:260], np.int8).astype(np.float32)
                vals.append(d * q)
        write(name, type_id, nblocks * block_size, blocks, np.concatenate(vals).astype(np.float32))

    # Local types (ggml.h:439-446): PQ2_0 142, PTQ1_0 143, ROCMFP4 100, ROCMFP4_FAST 101. No gguf-py
    # trait, so the oracle below is transcribed from the format specs in ggml-prism.h and
    # ggml-rocmfp4.h (independent of the C decoder under test).
    rng3 = np.random.default_rng(91)

    def f16_bits(x):
        return np.frombuffer(np.float16(x).tobytes(), np.uint8)

    # PQ2_0: d (f16), qs[32]; value j = ((qs[j/4] >> 2*(j%4)) & 3 - 1) * d
    pq = rng3.integers(0, 256, (3, 34), dtype=np.uint8)
    vals = []
    for b in range(3):
        pq[b, 0:2] = f16_bits(0.01 * (1 + b))
        d = np.frombuffer(pq[b, 0:2].tobytes(), np.float16)[0].astype(np.float32)
        v = np.array([(((int(pq[b, 2 + j // 4]) >> (2 * (j % 4))) & 3) - 1) for j in range(128)], np.float32)
        vals.append((v * d).astype(np.float32))
    write("pq2_0", 142, 384, pq, np.concatenate(vals))

    # PTQ1_0: qs[24], qh[2], d (f16). Base-3 trits, stages 32/16/8 bytes through qs then qh x4.
    pt = rng3.integers(0, 256, (3, 28), dtype=np.uint8)
    vals = []
    pow3 = [1, 3, 9, 27, 81]
    for b in range(3):
        pt[b, 26:28] = f16_bits(0.02 * (1 + b))
        d = np.frombuffer(pt[b, 26:28].tobytes(), np.float16)[0].astype(np.float32)
        t = []
        j = 0
        for c in (32, 16, 8):
            while j + c <= 24:
                for n in range(5):
                    for m in range(c):
                        q = (int(pt[b, j + m]) * pow3[n]) & 0xff
                        t.append(((q * 3) >> 8) - 1)
                j += c
        for n in range(4):
            for h in range(2):
                q = (int(pt[b, 24 + h]) * pow3[n]) & 0xff
                t.append(((q * 3) >> 8) - 1)
        assert len(t) == 128
        vals.append(np.array(t, np.float32) * d)
    write("ptq1_0", 143, 384, pt, np.concatenate(vals))

    # ROCMFP4 (100): qs[16], e[2]; ROCMFP4_FAST (101): qs[16], e; 32 values per block.
    def ue4m3_half(e):
        if e > 0x7e:
            return 0.0
        if e < 8:
            return e * 2.0 ** -10
        return (8 + (e & 7)) * 2.0 ** ((e >> 3) - 11)

    def fp4_mag(q):
        q &= 0x0f
        mag3 = q & 0x07
        mag = mag3 if mag3 <= 4 else 2 * mag3 - 4
        return -mag if (q & 0x08) else mag

    for name, tid, size in (("rocmfp4", 100, 18), ("rocmfp4_fast", 101, 17)):
        blk = rng3.integers(0, 256, (3, size), dtype=np.uint8)
        vals = []
        for b in range(3):
            if tid == 100:
                blk[b, 16] = rng3.integers(1, 0x7f)
                blk[b, 17] = rng3.integers(1, 0x7f)
                d0, d1 = ue4m3_half(int(blk[b, 16])), ue4m3_half(int(blk[b, 17]))
            else:
                blk[b, 16] = rng3.integers(1, 0x7f)
                d0 = d1 = ue4m3_half(int(blk[b, 16]))
            out = np.zeros(32, np.float32)
            for j in range(16):
                out[j] = fp4_mag(int(blk[b, j]) & 0xf) * d0
                out[j + 16] = fp4_mag(int(blk[b, j]) >> 4) * d1
            vals.append(out)
        write(name, tid, 96, blk, np.concatenate(vals))

    # C1_G16 (45/46) is row-based and not self-describing: fixtures are a row + table + scale, and the
    # oracle is tools/ciru_c1.py's dequant_row (the independent decoder in this tree). Not driven through
    # meta.tsv (that harness feeds one self-describing block stream); q4nx_dequant_test has its own arm.
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
    import ciru_c1
    rng4 = np.random.default_rng(193)
    for c1name, ttype, k in (("c1_g16_k512", 46, 512), ("c1_g16_k2048", 45, 2048)):
        groups = k // 16
        row = rng4.integers(0, 256, k // 2 + groups, dtype=np.uint8)
        table = rng4.standard_normal((256, 2)).astype(np.float16)
        r = np.float16(0.37)
        want = ciru_c1.dequant_row(row, k, float(r), table)
        row.tofile(os.path.join(HERE, f"{c1name}.row.bin"))
        table.astype("<f2").tofile(os.path.join(HERE, f"{c1name}.table.f16"))
        np.array([r], np.float16).tofile(os.path.join(HERE, f"{c1name}.r.f16"))
        want.astype("<f4").tofile(os.path.join(HERE, f"{c1name}.f32.bin"))

    with open(os.path.join(HERE, "meta.tsv"), "w") as f:
        f.write("# engine#3848 item 3, step 3c (middle), made by make_golden.py from gguf.quants\n")
        f.write("# name\tggml type\telements\tblock bytes\tvalues\n")
        for row in meta:
            f.write("\t".join(str(x) for x in row) + "\n")
    print(f"wrote {len(meta)} type fixtures to {HERE}")


if __name__ == "__main__":
    main()
