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
"""NumPy C1_G16 reference. Run without arguments for synthetic checks or pass a GGUF."""
import argparse
import time

import numpy as np

C1_WIDTH = {45: 2048, 46: 512}


def dequant_c1(blocks: np.ndarray, c1_rows: np.ndarray, c1_table: np.ndarray) -> np.ndarray:
    """Decode contiguous bytes using [E,R] row scales and [E,256,2] pairs to f32 [E,R,K]."""
    rows = np.asarray(c1_rows, dtype=np.float32)
    table = np.asarray(c1_table, dtype=np.float32)
    if rows.ndim != 2 or not rows.size or table.shape != (len(rows), 256, 2):
        raise ValueError("C1 expects scales [experts, rows] and pairs [experts, 256, 2]")
    raw = np.frombuffer(blocks, dtype=np.uint8)
    k = raw.size * 16 // (9 * rows.size)
    if k not in C1_WIDTH.values() or raw.size != rows.size * (k // 2 + k // 16):
        raise ValueError(f"invalid C1 payload of {raw.size} bytes for {rows.size} rows")
    raw = raw.reshape(*rows.shape, -1)
    out = np.empty((*rows.shape, k), np.float32)
    # Limit temporary storage to one expert even when returning the entire stack.
    for e, data in enumerate(raw):
        packed = data[:, :k // 2]
        out[e, :, ::2] = packed & 15
        out[e, :, 1::2] = packed >> 4
        pairs = table[e, data[:, k // 2:]]
        groups = out[e].reshape(rows.shape[1], k // 16, 16)
        groups *= pairs[..., :1]
        groups += pairs[..., 1:]
        out[e] *= rows[e, :, None]
    return out


def c1_inputs(gguf, name):
    """Validate GGUF metadata and return three expert-major views into the mmap."""
    dims, tt, _ = gguf.tensors[name]
    if len(dims) != 3 or tt not in C1_WIDTH or dims[0] != C1_WIDTH[tt]:
        raise ValueError(f"{name}: invalid C1 type {tt} or dimensions {dims}")
    k, n, experts = dims

    def companion(suffix, shape):
        key = name.removesuffix(".weight") + suffix
        if key not in gguf.tensors or gguf.tensors[key][:2] != (shape, 1):
            raise ValueError(f"{name}: expected {key} with F16 GGUF dimensions {shape}")
        return gguf.raw(key)[0].view("<f2").reshape(shape[::-1])

    rows = companion(".c1_rows", (n, experts))
    table = companion(".c1_table", (2, 256, experts))
    return gguf.raw(name)[0].reshape(experts, n, k // 2 + k // 16), rows, table


def selftest():
    rng = np.random.default_rng(45)
    for k in C1_WIDTH.values():
        # Two rows fit in 256 entries even at K=2048. Give each group its own
        # min/max pair, avoiding any error from clustering the codebook.
        x = rng.standard_normal((3, 2, k), dtype=np.float32)
        rows = np.max(np.abs(x), axis=-1).astype("<f2")
        g = (x / rows.astype(np.float32)[..., None]).reshape(3, 2, -1, 16)
        lo, hi = g.min(-1), g.max(-1)
        table = np.zeros((3, 256, 2), "<f2")
        idx = np.arange(k // 8, dtype=np.uint8).reshape(2, -1)
        table[:, idx] = np.stack(((hi - lo) / 15, lo), axis=-1)
        d, m = table[:, idx].astype(np.float32).transpose(3, 0, 1, 2)
        q = np.clip(np.rint((g - m[..., None]) / d[..., None]), 0, 15).astype(np.uint8)
        packed = (q[..., ::2] | (q[..., 1::2] << 4)).reshape(3, 2, -1)
        raw = np.concatenate((packed, np.broadcast_to(idx, d.shape)), axis=-1)
        got = dequant_c1(raw, rows, table)
        # Half a step plus any endpoint clipping due to F16 rounding.
        bound = rows[..., None] * (d / 2 + np.abs(lo - m) + np.abs(hi - (m + 15*d)))
        assert got.shape == x.shape and got.dtype == np.float32
        assert np.all(np.abs(got - x).reshape(g.shape) <= bound[..., None] + 1e-6)
        print(f"K={k} round-trip passed, max error {np.max(np.abs(got-x)):.6g}")


def check_expert(raw, rows, table, decoded):
    """Independently reconstruct all 16 possible values per group and check each nibble."""
    k = decoded.shape[-1]
    d, m = table.astype(np.float32).T
    levels = d[:, None] * np.arange(16, dtype=np.float32) + m[:, None]
    for i, row in enumerate(raw):
        codes = np.unpackbits(row[:k // 2], bitorder="little").reshape(-1, 4) @ np.array([1, 2, 4, 8])
        expected = np.float32(rows[i]) * levels[row[k // 2:].repeat(16), codes]
        np.testing.assert_array_equal(decoded[i], expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("gguf", nargs="?")
    inputs.add_argument("--self-test", action="store_true", help="run the synthetic round-trip checks only")
    parser.add_argument("--tensor", default="blk.0.ffn_gate_exps.weight")
    args = parser.parse_args()
    selftest()
    if args.gguf:
        from qwen4exp_to_q4nx import Gguf
        inputs = c1_inputs(Gguf(args.gguf), args.tensor)
        start = time.perf_counter()
        w = dequant_c1(*inputs)
        elapsed = time.perf_counter() - start
        check_expert(*(a[0] for a in inputs), w[0])
        print(f"{args.tensor} expert 0 passed, shape={w.shape} dtype={w.dtype} "
              f"min={w.min():.9g} max={w.max():.9g} mean={w.mean(dtype=np.float64):.9g} "
              f"nonfinite={1-np.isfinite(w).mean():.9g} decode={elapsed:.4f}s")


if __name__ == "__main__":
    main()
