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
"""Graft a Q8_0 `per_layer_token_embd.weight` table from a PLE sidecar GGUF into a Q4NX container.

    ple_gguf_to_q4nx.py pack <model.q4nx> <ple.gguf> [--out <new.q4nx>]

The Q4NX writer (tools/qwen4exp_to_q4nx.py) stores the table as I8 raw Q8_0 rows (34 bytes per 32
floats) so load_ple_weights can borrow it from the mmap instead of a float copy (F32 would be
82 GB for the 160M-row CIRU table; Q8_0 is 21.8 GB).  Offsets in the Q4NX header are relative to
the body start (8 + padded header length), so the body is copied verbatim after the new header.
"""
import json
import os
import struct
import sys

BODY_CHUNK = 64 * 1024 * 1024


def read_q4nx_header(f):
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    return n, hdr


def q8_gguf_tensor(path, name):
    """(raw bytes, dims, ggml type) of the first tensor called `name` in a GGUF file."""
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", "not a GGUF file"
        ver = struct.unpack("<I", f.read(4))[0]
        if ver not in (2, 3):
            raise SystemExit(f"unsupported GGUF version {ver}")
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]

        def rstr():
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln).decode()

        def skip_value(t):
            sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}.get(t)
            if sz:
                f.seek(sz, 1)
                return
            if t == 8:
                ln = struct.unpack("<Q", f.read(8))[0]
                f.seek(ln, 1)
            elif t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                cnt = struct.unpack("<Q", f.read(8))[0]
                for _ in range(cnt):
                    skip_value(et)
            else:
                raise SystemExit(f"unknown GGUF value type {t}")

        for _ in range(n_kv):
            rstr()
            skip_value(struct.unpack("<I", f.read(4))[0])
        found = None
        for _ in range(n_tensors):
            tname = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            if tname == name:
                found = (dims, tt, off)
        if not found:
            raise SystemExit(f"{name} not found in {path}")
        dims, tt, off = found
        if tt != 8:
            raise SystemExit(f"{name}: ggml type {tt}, expected 8 (Q8_0)")
        # tensor data starts at the alignment boundary past the tensor-info table (GGUF default 32)
        data_start = (f.tell() + 31) // 32 * 32
        n = 1
        for d in dims:
            n *= int(d)
        nbytes = n // 32 * 34
        f.seek(data_start + off)
        data = f.read(nbytes)
        if len(data) != nbytes:
            raise SystemExit(f"{name}: short read {len(data)} != {nbytes}")
        return data, dims


def pack(model, ple, out=None):
    out = out or model + ".ple"
    with open(ple, "rb") as pf:
        hdr_in = None
    raw, dims = q8_gguf_tensor(ple, "per_layer_token_embd.weight")
    if dims[0] != 128:
        raise SystemExit(f"unexpected table dims {dims} (row width must be 128)")
    rows = int(dims[1])
    if len(raw) != rows * 128 // 32 * 34:
        raise SystemExit(f"table size {len(raw)} != {rows * 136}")

    with open(model, "rb") as f:
        old_n, hdr = read_q4nx_header(f)
        old_base = 8 + old_n
        f.seek(0, 2)
        old_size = f.tell()
        body_len = old_size - old_base
    if "model.per_layer_token_embd.weight" in hdr:
        raise SystemExit("container already has model.per_layer_token_embd.weight")

    data_off = (body_len + 63) // 64 * 64
    new_entry = {"dtype": "I8", "shape": [len(raw)], "data_offsets": [data_off, data_off + len(raw)]}
    hdr["model.per_layer_token_embd.weight"] = new_entry
    header = json.dumps(hdr, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 64)
    new_base = 8 + len(header)

    with open(out, "wb") as w, open(model, "rb") as r:
        w.write(struct.pack("<Q", len(header)))
        w.write(header)
        r.seek(old_base)
        left = body_len
        while left:
            chunk = r.read(min(BODY_CHUNK, left))
            if not chunk:
                raise SystemExit("short read copying body")
            w.write(chunk)
            left -= len(chunk)
        pad = data_off - body_len
        if pad:
            w.write(b"\0" * pad)
        w.write(raw)
        w.flush()
        os.fsync(w.fileno())
    print(f"wrote {out}: header {len(header)}B, body {body_len}B, table {len(raw)}B at body+{data_off}, "
          f"rows {rows}, dims {dims}")


if __name__ == "__main__":
    args = sys.argv[1:]
    o = None
    if "--out" in args:
        i = args.index("--out")
        o = args[i + 1]
        del args[i:i + 2]
    if len(args) != 3 or args[0] != "pack":
        raise SystemExit(__doc__)
    pack(args[1], args[2], o)
