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
"""Regenerates the fixture and the converter's answers for npu/q4nx_blocks.cpp.

engine#3848 item 3, step 3c (front). The module turns a GGUF tensor into (codes, scale, zero); the only
oracle worth gating on is the converter's own code -- `tools/q4nx_pack.py`'s `quantize_q4_1`/`tiles`
and `tools/gguf_to_q4nx.py`'s `split_q4_0`/`split_q4_1` -- so this script writes the INPUT bytes and
the converter's OUTPUT bytes, and the C++ test compares byte for byte.

One 32 x 256 matrix is enough for the split rows (one tile, eight 32-column groups) and small enough to
keep in git: 32 KB of f32, 9-10 KB per block form, 5 120 B of tiles.

    python3 tests/golden/q4nx_blocks/make_golden.py     # rewrites the files next to this one
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N, K = 32, 256
GROUP = 32


def main():
    tools = os.path.join(HERE, "..", "..", "..", "tools")
    sys.path.insert(0, tools)
    import q4nx_pack as P
    import gguf_to_q4nx as G
    import gguf
    from gguf.quants import quantize

    rng = np.random.default_rng(11)
    # A matrix with the shapes that matter: negatives, a constant row (hi == lo -> scale 0), exact
    # multiples of the scale, and values just below a power of two so the bf16 rounding carries.
    w = rng.standard_normal((N, K)).astype(np.float32)
    w[3, :] = 0.5
    w[4, :] = np.linspace(-1.0, 1.0, K, dtype=np.float32)
    w[5, :] = np.float32(0.99999994) * np.sign(rng.standard_normal(K)).astype(np.float32)
    w.astype("<f4").tofile(os.path.join(HERE, "w.f32"))

    # quantize_q4_1 -> parts, and the tiled bytes the packer would write
    codes, scale, zero = P.quantize_q4_1(w)
    codes.astype(np.uint8).tofile(os.path.join(HERE, "q4_1.codes"))
    scale.astype("<f4").tofile(os.path.join(HERE, "q4_1.scale"))
    zero.astype("<f4").tofile(os.path.join(HERE, "q4_1.zero"))
    P.tiles(codes, scale, zero).astype(np.uint8).tofile(os.path.join(HERE, "q4_1.tiles"))

    # the two exact splits, on blocks the gguf package itself quantises
    for name, qtype, split in (
        ("q4_0", gguf.GGMLQuantizationType.Q4_0, G.split_q4_0),
        ("q4_1", gguf.GGMLQuantizationType.Q4_1, G.split_q4_1),
    ):
        raw = quantize(w, qtype)
        raw.astype(np.uint8).tofile(os.path.join(HERE, f"{name}.blocks"))
        c, s, z = split(raw, N, K)
        c.astype(np.uint8).tofile(os.path.join(HERE, f"{name}.split.codes"))
        s.astype("<f4").tofile(os.path.join(HERE, f"{name}.split.scale"))
        z.astype("<f4").tofile(os.path.join(HERE, f"{name}.split.zero"))

    with open(os.path.join(HERE, "meta.txt"), "w") as f:
        f.write("# engine#3848 item 3, step 3c (front), made by make_golden.py\n")
        f.write(f"n\t{N}\nk\t{K}\n")
        f.write(f"q4_0_block_bytes\t{quantize(w, gguf.GGMLQuantizationType.Q4_0).nbytes // (N * (K // GROUP))}\n")
        f.write(f"q4_1_block_bytes\t{quantize(w, gguf.GGMLQuantizationType.Q4_1).nbytes // (N * (K // GROUP))}\n")
        f.write(f"tiles\t{P.tiles(codes, scale, zero).nbytes}\n")
    print("wrote w.f32, q4_1.{codes,scale,zero,tiles}, q4_{0,1}.blocks, q4_{0,1}.split.*, meta.txt")


if __name__ == "__main__":
    main()
