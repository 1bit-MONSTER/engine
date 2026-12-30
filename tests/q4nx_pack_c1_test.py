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
"""`1bit pack` on a C1_G16 trunk (ggml types 45/46): the row+companion layout reaches the encoder.

C1_G16 is not self-describing: a weight of type 45/46 has no per-block layout, its rows are decoded by
`q4nx::dequantize_c1_g16_row` from `<weight>.c1_rows` (the F16 per-row scale) and `<weight>.c1_table`
(the 256 (d, m) pairs). This row builds a tiny qwen3moe GGUF with one C1 expert stack (k=512, type 46),
packs it with the C++ tool and compares every blob byte for byte with the oracle path: the C1 rows
dequantised by tools/ciru_c1.py and quantised with tools/q4nx_pack.py's own `quantize_q4_1` + `tiles`.

usage: tests/q4nx_pack_c1_test.py path/to/q4nx_pack_tool [path/to/1bit]
"""
import json
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
sys.path.insert(0, os.path.join(ROOT, "tools"))
FAIL = []


def check(ok, what, why=""):
    if ok:
        print("ok  ", what)
        return
    FAIL.append(what)
    print("FAIL", what, ("  -- " + why) if why else "")


def _s(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def kv(key, kind, val):
    out = _s(key) + struct.pack("<I", kind)
    if kind == 8:
        out += _s(val)
    elif kind == 4:
        out += struct.pack("<I", val)
    elif kind == 5:
        out += struct.pack("<i", val)
    elif kind == 6:
        out += struct.pack("<f", val)
    return out


def write_model(path, k=512, rows=256, experts=2, ttype=46, n_embd=512, vocab=288):
    """A tiny qwen3moe GGUF whose blk.0.ffn_gate_exps is a C1_G16 expert stack plus its companions."""
    import numpy as np

    n_ff = rows
    row_bytes = k // 2 + k // 16
    weight = bytes([0x21]) * (k // 2) + bytes([5]) * (k // 16)
    scales = np.zeros((rows, experts), dtype=np.float16)
    for e in range(experts):
        for r in range(rows):
            scales[r, e] = 0.25 * (e + 1)   # ne0-fastest: r + e*rows, the F16 file order
    table = np.zeros((experts, 256, 2), dtype=np.float16)
    table[:, 5] = (2.0, 0.5)
    table[:, 7] = (1.0, 0.25)
    rng = np.random.default_rng(1)

    tensors = []
    def T(name, dims, t, blob):
        tensors.append((name, dims, t, blob))

    emb = (rng.standard_normal((n_embd, vocab)) * 0.02).astype(np.float32)
    T("token_embd.weight", (n_embd, vocab), 0, emb.tobytes())
    T("output_norm.weight", (n_embd,), 0, np.ones(n_embd, np.float32).tobytes())
    for i in range(1):
        for n in ("attn_norm", "ffn_norm"):
            T(f"blk.{i}.{n}.weight", (n_embd,), 0, np.ones(n_embd, np.float32).tobytes())
        for n in ("attn_q", "attn_k", "attn_v", "attn_output"):
            T(f"blk.{i}.{n}.weight", (n_embd, n_embd), 0,
              (rng.standard_normal((n_embd, n_embd)) * 0.02).astype(np.float32).tobytes())
        T(f"blk.{i}.ffn_gate_inp.weight", (n_embd, experts), 0,
          (rng.standard_normal((n_embd, experts)) * 0.02).astype(np.float32).tobytes())
        T(f"blk.{i}.ffn_gate_exps.weight", (k, rows, experts), ttype, weight * (rows * experts))
        T(f"blk.{i}.ffn_gate_exps.c1_rows", (rows, experts), 1, scales.T.tobytes())
        T(f"blk.{i}.ffn_gate_exps.c1_table", (2, 256, experts), 1, table.tobytes())
        T(f"blk.{i}.ffn_up_exps.weight", (k, rows, experts), 0,
          (rng.standard_normal((k, rows, experts)) * 0.02).astype(np.float32).tobytes())
        T(f"blk.{i}.ffn_down_exps.weight", (rows, n_embd, experts), 0,
          (rng.standard_normal((rows, n_embd, experts)) * 0.02).astype(np.float32).tobytes())

    kvs = [
        ("general.architecture", 8, "qwen3moe"),
        ("general.file_type", 4, 0),
        ("general.name", 8, "tiny-c1-moe"),
        ("qwen3moe.context_length", 4, 512),
        ("qwen3moe.embedding_length", 4, n_embd),
        ("qwen3moe.block_count", 4, 1),
        ("qwen3moe.expert_feed_forward_length", 4, n_ff),
        ("qwen3moe.feed_forward_length", 4, n_ff),
        ("qwen3moe.attention.head_count", 4, 4),
        ("qwen3moe.attention.head_count_kv", 4, 4),
        ("qwen3moe.expert_count", 4, experts),
        ("qwen3moe.expert_used_count", 4, 1),
        ("qwen3moe.rope.dimension_count", 4, 128),
        ("qwen3moe.rope.freq_base", 6, 1000000.0),
        ("qwen3moe.attention.layer_norm_rms_epsilon", 6, 1e-5),
        ("general.alignment", 4, 64),
    ]
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for key, kind, val in kvs:
        head += kv(key, kind, val)
    offsets, cursor = [], 0
    for name, dims, t, blob in tensors:
        head += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims))
        head += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", t, cursor)
        offsets.append(cursor)
        cursor = (cursor + len(blob) + 63) // 64 * 64
    head += bytes((len(head) + 63) // 64 * 64 - len(head))
    body = bytearray()
    for (name, dims, t, blob), start in zip(tensors, offsets):
        body += bytes(start - len(body)) + blob
    with open(path, "wb") as f:
        f.write(bytes(head) + bytes(body))


def main(argv):
    tool = argv[1] if len(argv) > 1 else "build/q4nx_pack_tool"
    if not os.path.exists(tool):
        raise SystemExit(f"no {tool}: pass the path to q4nx_pack_tool")
    try:
        import numpy as np
    except ImportError:
        print("skip: needs numpy (CI installs numpy)")
        return 77
    try:
        import ciru_c1
        from q4nx_pack import quantize_q4_1, tiles
    except ImportError as e:
        print(f"skip: {e}")
        return 77

    k, rows, experts = 512, 256, 2
    scratch = tempfile.mkdtemp(prefix="q4nx-pack-c1-")
    try:
        gguf_path = os.path.join(scratch, "tiny-c1.gguf")
        write_model(gguf_path, k=k, rows=rows, experts=experts)
        out = os.path.join(scratch, "out")
        r = subprocess.run([tool, gguf_path, out], capture_output=True, text=True)
        check(r.returncode == 0, "the C1 trunk packs", r.stderr[-300:])
        if r.returncode != 0:
            return 1
        check("ffn_gate_exps.c1_rows" not in r.stdout and "c1_table" not in r.stdout,
              "the companions are consumed, not emitted as container tensors")
        path = os.path.join(out, "model.q4nx")
        with open(path, "rb") as f:
            b = f.read()
        n = struct.unpack_from("<Q", b, 0)[0]
        table = json.loads(b[8:8 + n])
        name = [x for x in table if x.startswith("model.layers.0.mlp.experts.") and "gate" in x][0]
        lo, hi = table[name]["data_offsets"]
        blob = np.frombuffer(b[8 + n + lo:8 + n + hi], dtype=np.uint8)

        codes = bytes([0x21]) * (k // 2) + bytes([5]) * (k // 16)
        tab = np.zeros((256, 2), np.float16)
        tab[5] = (2.0, 0.5)
        vals = np.empty((experts * rows, k), np.float32)
        for e in range(experts):
            for rr in range(rows):
                vals[e * rows + rr] = ciru_c1.dequant_row(codes, k, 0.25 * (e + 1), tab)
        cq, sc, zr = quantize_q4_1(vals)
        rt, kt = rows // 32, k // 256
        want = tiles(cq, sc, zr).reshape(experts * rt, kt, 5120).astype(np.uint8).ravel()
        check(np.array_equal(want, blob), "the C1 blob is the oracle's bytes (dequant -> q4_1 -> tiles)")
        check(tuple(table[name]["shape"]) == (experts * rt, kt, 5120),
              "the C1 shape records the expert-major tile grid")
    finally:
        import shutil
        shutil.rmtree(scratch, ignore_errors=True)
    print("all arms passed" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
