"""Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Where a 1.5-era pack's packed blob keeps its scales (engine#3862).

A `*-awq-g128-int4-asym-bf16-onnx-ryzen-strix` pack keeps each projection's 4-bit weights in one flat
`*MatMulNBits_packed` initializer, and two readings of it agree on the LENGTH and disagree on the FIELDS:

  length rule        N * (K/128 + 1) * 68            (what `npu-pack info` reports as external_row_stride)
  subvolume rule     N/64 * 2 * (K/128 + 1) * 2176   (what `kSubvBytes` documents in npu/pack_import.cpp)

They are the same number -- 68 * 32 = 2176 -- so a length check cannot tell them apart, and a decoder built from the
per-68-byte-row story reads quants where the scales are. This tool measures which one the bytes follow, per blob:

  * 2,176-byte subvolumes, 32 bf16 scales at +2,112 of each: plausible (finite, 1e-6..1)
  * the same bytes read as a 68-byte row trailer (+64 of each 68-byte block): denormals and 1e38 magnitudes

usage: check_packed_blob_layout.py <pack dir> [--limit N] [--json]
       check_packed_blob_layout.py --self-test

The external data file is taken from each initializer's own `location` -- the 1.5-era packs name `model.data`, the 1.9
`.packed` genre names `<graph>.onnx.data`, and a pack may carry both, so assuming one would silently measure the wrong
file. Needs `onnx` (pip install onnx) to read the graph's initializer offsets; the pack itself is enough otherwise.
Measured on
`amd/Llama-3.2-1B-Instruct-...-ryzen-strix`: 81 of 81 blobs follow the subvolume rule, 100 % of the scales in every
sampled subvolume are plausible, and the per-64-byte trailer reading is implausible in ~95 % of blocks.
"""
import argparse
import json
import math
import os
import struct
import sys

# BACKLOG line 7: this tree carries an `onnx/` directory, so a bare `import onnx` succeeds here even when the onnx
# package is not installed (a namespace package, onnx.__file__ is None) and the failure surfaces later as
# "module 'onnx' has no attribute 'load'". Ask tools/onnx_probe.py, which requires the symbols this tool uses.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from onnx_probe import explain, have_onnx  # noqa: E402

SUBV_BYTES = 2176        # 64 columns of K=128: 2,048 quants + 16 B zeros + 32 bf16 scales
ZEROS_OFF = 2048
SCALES_OFF = 2112
SCALE_ROWS = 32          # one scale per row of a half-tile


def packed_blobs(model_onnx):
    """{name: (location, offset, length, N, K, block)} for every `*_packed` initializer the graph carries.

    The location is read from the initializer, not assumed: the 1.5-era packs name `model.data`, the 1.9 `.packed`
    genre names `<graph>.onnx.data`, and a pack may carry both. Taking it from the graph is also the only version that
    cannot silently measure the wrong file.
    """
    if not have_onnx():      # optional dependency, checked here so --self-test needs nothing
        raise SystemExit(explain())
    import onnx

    model = onnx.load(model_onnx, load_external_data=False)
    blobs = {}
    for tensor in model.graph.initializer:
        if not tensor.external_data or not tensor.name.endswith("_packed"):
            continue
        ext = {entry.key: entry.value for entry in tensor.external_data}
        blobs[tensor.name] = (ext.get("location", ""), int(ext.get("offset", 0)), int(ext.get("length", 0)))
    geometry = {}
    for node in model.graph.node:
        attrs = {a.name: a.i for a in node.attribute if a.type == onnx.AttributeProto.INT}
        if node.op_type == "MatMulNBits" and len(node.input) >= 6 and node.input[5] in blobs:
            geometry[node.input[5]] = (attrs.get("N", 0), attrs.get("K", 0), attrs.get("block_size", 128))
        elif node.op_type == "SSMLP":
            for role, index in (("gate", 8), ("up", 13), ("down", 18)):
                if len(node.input) > index and node.input[index] in blobs:
                    geometry[node.input[index]] = (attrs.get(role + "_N", 0), attrs.get(role + "_K", 0),
                                                   attrs.get(role + "_block_size", 128))
    out = {}
    for name, (location, offset, length) in blobs.items():
        N, K, block = geometry.get(name, (0, 0, 128))
        out[name] = (location, offset, length, N, K, block)
    return out


def bf16_values(raw):
    """Little-endian bf16 pairs -> float32 (bf16 is the top half of an f32)."""
    out = []
    for i in range(0, len(raw) - 1, 2):
        bits = raw[i] | (raw[i + 1] << 8)
        out.append(struct.unpack("<f", struct.pack("<I", bits << 16))[0])
    return out


def plausible(values):
    return sum(1 for v in values if not math.isnan(v) and 1e-6 < abs(v) < 1.0)


def check_blob(data, offset, length, N, K, block):
    """Both readings, on the same bytes. Returns a dict of what each one found."""
    row_rule = N * (K // block + 1) * 68
    subv_rule = (N // 64) * 2 * (K // block + 1) if N % 64 == 0 else 0
    subv_rule = subv_rule * SUBV_BYTES
    raw = data[offset:offset + length]
    result = {"bytes": length, "n": N, "k": K, "block": block,
              "length_rule": row_rule, "subvolume_rule": subv_rule,
              "rules_agree": row_rule == subv_rule == length}
    # The subvolume reading: 32 scales at +2112 of every WEIGHT subvolume. The writer puts an all-zero "bias pair" at
    # `index % (2*(K/block+1)) == 0,1` (npu/pack_import.cpp documents it, and it is where the engine's decoder starts
    # `kk` at 1); those two subvolumes carry no scales and would read as implausible if counted.
    per_tile = 2 * (K // block + 1) if block else 0
    subvolumes = length // SUBV_BYTES
    found, total, extremes, bias = 0, 0, 0, 0
    for index in range(subvolumes):
        if per_tile and index % per_tile < 2:
            bias += 1
            continue
        base = index * SUBV_BYTES
        if base + SCALES_OFF + 2 * SCALE_ROWS > length:
            break
        scales = bf16_values(raw[base + SCALES_OFF: base + SCALES_OFF + 2 * SCALE_ROWS])
        found += plausible(scales)
        total += len(scales)
        extremes += sum(1 for v in scales if math.isnan(v) or abs(v) > 1e4 or (v != 0 and abs(v) < 1e-30))
    result["subvolume_scales_plausible"] = f"{found}/{total}"
    result["subvolume_extremes"] = extremes
    result["bias_subvolumes"] = bias
    # the per-68-byte-row reading, on the same bytes: 4 bytes at +64 of each 68-byte block
    blocks = length // 68
    found2, total2, extremes2 = 0, 0, 0
    for index in range(0, blocks, max(1, blocks // 64) or 1):
        base = index * 68 + 64
        if base + 2 > length:
            break
        value = bf16_values(raw[base: base + 2])[0]
        total2 += 1
        found2 += 1 if not math.isnan(value) and 1e-6 < abs(value) < 1.0 else 0
        extremes2 += 1 if math.isnan(value) or abs(value) > 1e4 or (value != 0 and abs(value) < 1e-30) else 0
    result["row_trailer_plausible"] = f"{found2}/{total2}"
    result["row_trailer_extremes"] = extremes2
    return result


def self_test_location():
    """The external file comes from the graph, not from a name.

    The merged version of this tool opened `model.data` by name, so a pack whose blobs live in `<graph>.onnx.data` -- the
    1.9 `.packed` genre -- reported "no *MatMulNBits_packed initializer" and measured nothing. This arm builds such a
    pack (one `_packed` initializer whose `location` is `model.onnx.data`) and asserts the tool finds it there.
    """
    if not have_onnx():
        print("skip the external-file arm: " + explain())
        return 0
    import onnx
    try:
        import numpy as np
    except ImportError:
        print("skip the external-file arm: numpy is not installed")
        return 0
    import tempfile

    with tempfile.TemporaryDirectory() as pack:
        N, K, block = 64, 256, 128
        per_tile = 2 * (K // block + 1)
        subvolumes = (N // 64) * per_tile
        blob = bytearray(subvolumes * SUBV_BYTES)
        for index in range(subvolumes):
            base = index * SUBV_BYTES
            if index % per_tile < 2:
                continue
            blob[base: base + ZEROS_OFF] = b"\x11" * ZEROS_OFF
            for row in range(SCALE_ROWS):
                blob[base + SCALES_OFF + 2 * row: base + SCALES_OFF + 2 * row + 2] = b"\x00\x3f"
        with open(os.path.join(pack, "model.onnx.data"), "wb") as handle:
            handle.write(bytes(blob))
        initializer = onnx.numpy_helper.from_array(np.zeros(1, dtype=np.uint8), name="layer/MatMulNBits_packed")
        initializer.data_location = onnx.TensorProto.EXTERNAL
        initializer.ClearField("raw_data")
        for key, value in (("location", "model.onnx.data"), ("offset", "0"), ("length", str(len(blob)))):
            entry = initializer.external_data.add()
            entry.key, entry.value = key, value
        node = onnx.helper.make_node("MatMulNBits", ["x", "", "", "", "", "layer/MatMulNBits_packed"], ["y"])
        for key, value in (("K", K), ("N", N), ("bits", 4), ("block_size", block)):
            node.attribute.append(onnx.helper.make_attribute(key, value))
        graph = onnx.helper.make_graph(
            [node], "g",
            [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, K])],
            [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, N])], [initializer])
        onnx.save(onnx.helper.make_model(graph), os.path.join(pack, "model.onnx"))

        blobs = packed_blobs(os.path.join(pack, "model.onnx"))
        checks = [
            ('a blob whose data is in model.onnx.data is found (rather than "no *_packed initializer")',
             len(blobs) == 1),
            ("and its location is the file the graph names",
             next(iter(blobs.values()))[0] == "model.onnx.data" if blobs else False),
        ]
        failed = [name for name, ok in checks if not ok]
        for name, ok in checks:
            print(("ok   " if ok else "FAIL ") + name)
        return 1 if failed else 0


def self_test():
    """The two readings on one crafted blob: scales planted where the subvolume rule puts them."""
    N, K, block = 64, 256, 128
    per_tile = 2 * (K // block + 1)
    subvolumes = (N // 64) * per_tile
    blob = bytearray(subvolumes * SUBV_BYTES)
    for index in range(subvolumes):
        base = index * SUBV_BYTES
        if index % per_tile < 2:
            continue                                                   # the writer's all-zero bias pair
        blob[base: base + ZEROS_OFF] = b"\x11" * ZEROS_OFF            # int4 codes all 1, zeros all 0
        blob[base + ZEROS_OFF: base + SCALES_OFF] = b"\x00" * (SCALES_OFF - ZEROS_OFF)
        for row in range(SCALE_ROWS):                                  # bf16 0.5 = 0x3F00 -> LE 00 3F
            blob[base + SCALES_OFF + 2 * row: base + SCALES_OFF + 2 * row + 2] = b"\x00\x3f"
    result = check_blob(bytes(blob), 0, len(blob), N, K, block)
    checks = [
        ("both length rules agree with the blob", result["rules_agree"]),
        ("every subvolume scale is plausible", result["subvolume_scales_plausible"].split("/")[0]
         == result["subvolume_scales_plausible"].split("/")[1]),
        ("the per-68-byte-row reading is implausible", result["row_trailer_extremes"] > 0
         or result["row_trailer_plausible"].split("/")[0] != result["row_trailer_plausible"].split("/")[1]),
    ]
    failed = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(("ok   " if ok else "FAIL ") + name)
    print(f"self-test: {len(checks) - len(failed)}/{len(checks)} checks")
    return 1 if failed else 0


def main(argv):
    ap = argparse.ArgumentParser(description="where a 1.5-era packed blob keeps its scales (engine#3862)")
    ap.add_argument("pack", nargs="?", help="an extracted *-onnx-ryzen-strix pack directory")
    ap.add_argument("--limit", type=int, default=0, help="check at most N blobs")
    ap.add_argument("--json", action="store_true", help="print rows as JSON")
    ap.add_argument("--self-test", action="store_true", help="check the two readings on a crafted blob")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test() | self_test_location()
    if not args.pack:
        ap.error("a pack directory or --self-test is required")
    graph = os.path.join(args.pack, "model.onnx")
    if not os.path.exists(graph):
        print(f"no model.onnx under {args.pack}", file=sys.stderr)
        return 2
    try:
        blobs = packed_blobs(graph)
    except ImportError:
        print("this tool needs onnx (`pip install onnx`) to read the graph's initializer offsets", file=sys.stderr)
        return 2
    if not blobs:
        print("no *MatMulNBits_packed initializer in this graph", file=sys.stderr)
        return 2
    files = {}
    rows = []
    for name, (location, offset, length, N, K, block) in sorted(blobs.items()):
        if args.limit and len(rows) >= args.limit:
            break
        path = os.path.join(args.pack, location)
        if location not in files:
            if not os.path.exists(path):
                print(f"{name}: external data {location} is not in the pack; skipped", file=sys.stderr)
                files[location] = None
                continue
            with open(path, "rb") as handle:
                files[location] = handle.read()
        data = files[location]
        if data is None:
            continue
        row = {"blob": name, "external_data": location}
        row.update(check_blob(data, offset, length, N, K, block))
        rows.append(row)
    if args.json:
        print(json.dumps(rows, indent=1))
    else:
        for row in rows:
            print(f"{row['blob']}  [{row['external_data']}]\n  {row['bytes']} B  N={row['n']} K={row['k']} block={row['block']}"
                  f"  lengths agree: {row['rules_agree']}"
                  f"  subvolume scales plausible: {row['subvolume_scales_plausible']}"
                  f"  row-trailer plausible: {row['row_trailer_plausible']} (extremes {row['row_trailer_extremes']})")
    agree = sum(1 for row in rows if row["rules_agree"])
    subv = sum(1 for row in rows if row["subvolume_extremes"] == 0)
    print(f"{agree}/{len(rows)} blobs satisfy both length rules; {subv}/{len(rows)} have no implausible subvolume scale")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
