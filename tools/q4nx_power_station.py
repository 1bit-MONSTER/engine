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
"""q4nx_power_station.py -- one place that answers "what is this Q4NX, and what do I do with it".

usage: tools/q4nx_power_station.py <model.q4nx | model-dir> [more...] [--json]

Reads the container the way npu/model.cpp does (8-byte LE header length, JSON table,
data at 8+len) and reports what the two producers of a Q4NX container actually wrote:

  * container genre -- `__metadata__` present (an imported OGA pack, layout q4nx-2)
    or absent (a converter / gguf_to_q4nx / safetensors_to_q4nx container, q4nx-1);
  * tensor inventory and, per tensor, which chunk kind its shape names, so a q4_1
    (5120) / q4_1f (6144) / Q4_K (4736) / Q8 (8704) / t2 (2176) is never guessed
    from a byte count that two kinds share;
  * the producer's own manifest (`__metadata__.tensors`, `graph_weights`,
    `text_artifacts`, `incomplete`) when it exists -- the facts an importer wrote;
  * the next command to run, named, not guessed: `1bit npu-pack` for an OGA pack,
    `1bit pack` / tools/gguf_to_q4nx.py for a GGUF, `1bit onnx2gguf` for an ORT
    GenAI package, `tools/q4nx_to_gguf.py` back to GGUF.

This is a reader. It writes nothing and opens no device.
"""
import json
import os
import struct
import sys

# npu/q4nx.h chunk enum: the byte count alone does not name the kind (Q4W 2304 vs a
# 4608 Q4S grid), so the shape's last dimension is the statement.
CHUNKS = {
    5120: ("q4_1", "32x256 bf16 scale/zero + 4-bit codes"),
    6144: ("q4_1f", "32x256 fp32 scale/zero + 4-bit codes (q4nx-2)"),
    4736: ("Q4_K", "32x256 u8 scales/mins + qs + bf16 S/M"),
    8704: ("Q8", "32x256 bf16 scales + int8 codes (two layouts)"),
    4608: ("Q4S", "32x256 symmetric 4-bit, no zero"),
    1280: ("Q4H", "16x128 quarter tile"),
    2304: ("Q4W", "16x256 wide 4-bit symmetric"),
    4352: ("Q8W", "16x256 wide int8 symmetric"),
    2560: ("D2560/MX2560", "32x128 (D2560 or MXFP4 E2M1; dtype picks)"),
    2176: ("t2", "32x256 ternary 2-bit + fp16 scales"),
}

OPS = ("npu-pack", "onnx2gguf", "convert-hf", "pack", "onnx-info")


def chunk_kind(shape, dtype):
    if not shape:
        return None, None
    n = int(shape[-1])
    if dtype == "BF16" or dtype in ("F16", "F32"):
        return None, None
    if n in CHUNKS:
        return CHUNKS[n][0], CHUNKS[n][1]
    return "?", None


def read_header(path):
    with open(path, "rb") as f:
        raw_n = f.read(8)
        if len(raw_n) != 8:
            raise ValueError(f"{path}: too short to carry a header length")
        n = struct.unpack("<Q", raw_n)[0]
        size = os.fstat(f.fileno()).st_size
        if n <= 0 or n > 64 << 20 or 8 + n > size:
            raise ValueError(f"{path}: implausible header length {n} for a {size} B file")
        hdr = json.loads(f.read(n))
    meta = hdr.pop("__metadata__", None) or {}
    return hdr, meta, n, size


def report(path):
    if os.path.isdir(path):
        path = os.path.join(path, "model.q4nx")
    hdr, meta, n, size = read_header(path)
    r = {
        "path": path,
        "file_bytes": size,
        "header_bytes": n,
        "data_start": 8 + n,
        "tensor_entries": len(hdr),
        "metadata_keys": sorted(meta),
        "genre": "oga-pack (q4nx-2)" if meta.get("layout") == "q4nx-2" else (
            "converter (q4nx-1)" if hdr else "no data tensors"),
    }
    if meta.get("layout"):
        r["layout"] = meta["layout"]
    if meta.get("format"):
        r["format"] = meta["format"]
    if meta.get("parameters"):
        r["parameters"] = meta["parameters"]
    if meta.get("dims"):
        r["dims"] = meta["dims"]

    rows = []
    for name, v in hdr.items():
        shape = v.get("shape", [])
        dtype = v.get("dtype", "?")
        kind, desc = chunk_kind(shape, dtype)
        rows.append({
            "name": name, "dtype": dtype, "shape": shape,
            "bytes": v["data_offsets"][1] - v["data_offsets"][0],
            "chunk": kind, "chunk_desc": desc,
        })
    r["tensors"] = rows
    kinds = {}
    for row in rows:
        k = row["chunk"] or row["dtype"]
        kinds[k] = kinds.get(k, 0) + 1
    r["chunk_counts"] = kinds

    # The producer's own manifest: an imported pack states what the importer placed.
    if meta.get("tensors"):
        r["manifest_tensors"] = meta["tensors"]
        r["manifest_count"] = len(meta["tensors"])
        r["refusals"] = [t for t in meta["tensors"] if t.get("refusal")]
        r["manifest_chunks"] = {}
        for t in meta["tensors"]:
            d = t.get("dtype", "?")
            r["manifest_chunks"][d] = r["manifest_chunks"].get(d, 0) + 1
        # A manifest entry whose `dtype` is the chunk spelling (q4_1) is a weight on disk
        # as a chunk, not as a table data tensor; only the table entries are read by the
        # decoder, and that difference is the one an importer must not confuse.
        r["chunk_manifest_entries"] = sum(
            v for k, v in r["manifest_chunks"].items()
            if k not in ("BF16", "F16", "F32", "Q4_1", "Q4_1F", "Q4_K", "Q8", "T2"))
        # The manifest's q4_1 rows name weights; a q4nx-2 container stores them as q4_1f
        # tiles, so reconcile once with the rule the reader uses: table dtype BF16/F16/F32
        # is a real safetensors tensor, anything else is a chunk named by the layout.
        r["manifest_on_disk"] = {}
        for t in meta["tensors"]:
            d = t.get("dtype", "?")
            if d == "q4_1" and r.get("layout") == "q4nx-2":
                d = "q4_1f"
            r["manifest_on_disk"][d] = r["manifest_on_disk"].get(d, 0) + 1
    for k in ("graph_weights", "text_artifacts", "incomplete", "source", "sections"):
        if meta.get(k) is not None:
            r[k if k != "source" else "manifest_source"] = meta[k]

    # Where this came from, and where it goes next.
    src = meta.get("source")
    r["producer"] = "oga-pack" if isinstance(src, dict) and src.get("importer") else (
        "converter" if meta.get("converter") else "unknown")
    if r["producer"] == "oga-pack":
        r["next"] = ["1bit npu-pack info <pack dir>", "1bit npu-pack import <pack dir> -o <dir>"]
        r["already"] = "imported OGA pack; model.q4nx + config.json is the model directory"
    else:
        r["next"] = ["1bit pack <model.gguf> <out dir>",
                     "tools/safetensors_to_q4nx.py pack <hf dir> <out dir>",
                     "tools/gguf_to_q4nx.py pack <model.gguf> <out dir>"]
        r["already"] = "converter container; 1bit forward-serve -m <model.q4nx> (q4nx-1 bf16 params)"
    return r


def fmt(r):
    out = [f"{r['path']}: {r['file_bytes']} B, header {r['header_bytes']} B, "
           f"{r['tensor_entries']} table entries, {len(r['metadata_keys'])} metadata keys"]
    out.append(f"  genre: {r['genre']}" +
               (f", layout {r.get('layout')}" if r.get("layout") else "") +
               f", producer: {r['producer']}")
    if r.get("parameters"):
        out.append(f"  parameters: {r['parameters']}")
    if r.get("dims"):
        out.append(f"  dims: {json.dumps(r['dims'], sort_keys=True)}")
    out.append(f"  chunks: {r['chunk_counts']}")
    if r.get("manifest_count") is not None:
        out.append(f"  manifest: {r['manifest_count']} tensors, {len(r.get('refusals', []))} refused")
        out.append(f"  encoded as: {r['manifest_chunks']}  on disk: {r['manifest_on_disk']}")
        out.append(f"  table: {r['chunk_counts']} (the only bytes the decoder addresses "
                   f"by safetensors name; the rest are chunks)")
    if r.get("graph_weights"):
        gw = r["graph_weights"]
        out.append(f"  graph: external {gw.get('external_tensors')}, "
                   f"MatMulNBits {gw.get('matmulnbits_ops')}, "
                   f"RyzenAI matmuls {gw.get('ryzenai_matmuls_ops')}")
    for t in r["tensors"][:8]:
        out.append(f"    {t['name']:52} {t['dtype']:5} {t['shape']}  {t['chunk'] or ''}")
    if len(r["tensors"]) > 8:
        out.append(f"    ... {len(r['tensors']) - 8} more")
    out.append(f"  next: {' ; '.join(r['next'])}")
    return "\n".join(out)


def main(argv):
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if len(argv) > 1 else 2
    as_json = "--json" in argv
    paths = [a for a in argv[1:] if a != "--json"]
    rc = 0
    reports = []
    for p in paths:
        try:
            r = report(p)
        except Exception as e:  # one bad file must not hide the others
            print(f"{p}: {e}", file=sys.stderr)
            rc = 1
            continue
        reports.append(r)
        if not as_json:
            print(fmt(r))
    if as_json:
        json.dump(reports, sys.stdout, indent=1)
        sys.stdout.write("\n")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
