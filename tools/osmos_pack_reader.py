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
"""Read a libosmos pack: osmos.json, the base/delta/patch GGUF assembly, the overlay patch (engine#3855).

The rules here are written from the public MIT tools in
https://github.com/mrsirg97-rgb/libosmos (at 0d26ae1): tools/install/manifest.py,
tools/install/overlay_q4x.py, tools/convert/gguf_assemble.py, tools/convert/gguf_delta.py.
See NOTICE ("libosmos"). Our own code; only the format rules are taken from theirs.

What a pack is (packs.json / osmos.json):
  model / shards   stock GGUF files the engine already reads
  delta / patch    a GGUF whose tensors replace same-named tensors of the base shards; a delta
                   (osmos.delta metadata key) also replaces/extends the first shard's metadata
                   (excluding general.alignment, split.*, general.architecture)
  overlay          an optional abliteration overlay: XOR decode a patch's <name>_<type> variants
                   into a GGUF of the model's tensor names (opt-in)
  drafter / picks / lsa / table / engram   side files read by the engine's loaders

`reconstruct` writes the base shards with the replacements in, preserving tensor order, metadata,
alignment and each tensor's offset modulo 4096 (libosmos' gguf_assemble.py layout); the result is
checked tensor by tensor against its source, so the reconstruction is bit-exact.

    tools/osmos_pack_reader.py info PACK/            # validate osmos.json and list the resolved files
    tools/osmos_pack_reader.py verify PACK/          # + reconstruct delta/patch shards and check bytes
    tools/osmos_pack_reader.py --self-test

No model and no device: the self-test builds synthetic base/delta/patch/overlay GGUFs and checks the
reconstruction byte for byte.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import tempfile

BLOCK = 4096
DEFAULT_ALIGN = 32
DELTA_KEY = "osmos.delta"
LAYOUT_PREFIXES = ("general.alignment", "split.")
# ggml tensor types used by the synthetic fixtures; the engine's GGUF reader carries the full table.
# (elements per block, bytes per block)
TYPES = {0: (1, 4), 1: (1, 2), 8: (32, 34)}
KV_TYPE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
KV_STRING = 8
KV_ARRAY = 9
OVERLAY_ARCH = "qwen4exp"
OVERLAY_MODES = {0: ("ssm_out", "ffn_down_shexp"), 1: ("ssm_out", "attn_output"),
                 2: ("ssm_out", "attn_output", "ffn_down_shexp")}
# libosmos' qtype.h table (name -> ggml id, block values, block bytes); dspark.json names types by these names
DSPARK_TYPES = {
    "F32": (0, 1, 4), "F16": (1, 1, 2), "Q4_0": (2, 32, 18), "Q4_1": (3, 32, 20),
    "Q5_1": (7, 32, 24), "Q8_0": (8, 32, 34), "Q4_K": (12, 256, 144), "Q5_K": (13, 256, 176),
    "Q2_K": (10, 256, 84), "Q3_K": (11, 256, 110), "Q6_K": (14, 256, 210),
    "IQ2_XXS": (16, 256, 66), "IQ2_XS": (17, 256, 74), "IQ3_XXS": (18, 256, 98),
    "IQ1_S": (19, 256, 50), "IQ3_S": (21, 256, 110), "IQ4_NL": (20, 32, 18),
    "IQ2_S": (22, 256, 82), "IQ4_XS": (23, 256, 136), "I32": (26, 1, 4), "I64": (27, 1, 8),
    "IQ1_M": (29, 256, 56), "BF16": (30, 1, 2), "MXFP4": (39, 32, 17), "NVFP4": (40, 64, 36),
    "Q2_0": (42, 64, 18), "MXFP8": (43, 32, 33), "FP8_128": (60, 128, 132), "F8_E4M3": (0x12B, 1, 1),
}
DSPARK_NAME_MAX = 64
DSPARK_MAX_DIMS = 4
DSPARK_MAX_TARGETS = 16
DSPARK_JSON_MAX = 16 << 20


class OsmosError(Exception):
    pass


# ----------------------------------------------------------------------------- GGUF (synthetic subset)

def _align_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def _gguf_string(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def encode_kv(key: str, vtype: int, value) -> bytes:
    """One GGUF metadata entry as raw bytes (key, type, value). Simple types + string + arrays of scalars/strings."""
    out = _gguf_string(key) + struct.pack("<I", vtype)
    if vtype == KV_STRING:
        out += _gguf_string(value)
    elif vtype in (0, 1, 7):
        out += struct.pack("<B", int(value))
    elif vtype in (2, 3):
        out += struct.pack("<h" if vtype == 3 else "<H", int(value))
    elif vtype in (4, 5):
        out += struct.pack("<i" if vtype == 5 else "<I", int(value))
    elif vtype == 6:
        out += struct.pack("<f", float(value))
    elif vtype in (10, 11, 12):
        out += struct.pack({10: "<Q", 11: "<q", 12: "<d"}[vtype], value)
    elif vtype == KV_ARRAY:
        etype, items = value
        out += struct.pack("<IQ", etype, len(items))
        for it in items:
            out += encode_kv("", etype, it)[8:]  # value only: drop the empty key length + empty name + type
    else:
        raise OsmosError(f"unsupported GGUF metadata type {vtype}")
    return out


def _skip_value(f, vtype: int):
    if vtype == KV_STRING:
        (n,) = struct.unpack("<Q", f.read(8))
        f.seek(n, 1)
    elif vtype == KV_ARRAY:
        etype, n = struct.unpack("<IQ", f.read(12))
        if etype == KV_STRING:
            for _ in range(n):
                (m,) = struct.unpack("<Q", f.read(8))
                f.seek(m, 1)
        else:
            f.seek(KV_TYPE_SIZES[etype] * n, 1)
    else:
        f.seek(KV_TYPE_SIZES[vtype], 1)


def _kv_value(raw_after_type: bytes, vtype: int):
    """Decode the simple metadata values we validate (strings, unsigned ints, bool); others stay raw."""
    if vtype == KV_STRING:
        (n,) = struct.unpack_from("<Q", raw_after_type, 0)
        return raw_after_type[8:8 + n].decode("utf-8", "replace")
    if vtype == 4:
        return struct.unpack_from("<I", raw_after_type, 0)[0]
    if vtype == 10:
        return struct.unpack_from("<Q", raw_after_type, 0)[0]
    if vtype == 7:
        return bool(raw_after_type[0])
    return None


def parse_gguf(path: str) -> dict:
    """Parse a single-shard GGUF: metadata entries (raw + simple decoded values), alignment, tensors."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise OsmosError(f"{path}: not a GGUF file")
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise OsmosError(f"{path}: GGUF version {ver} not supported")
        kv = []
        align = DEFAULT_ALIGN
        for _ in range(nkv):
            start = f.tell()
            (kn,) = struct.unpack("<Q", f.read(8))
            key = f.read(kn).decode("utf-8")
            (vtype,) = struct.unpack("<I", f.read(4))
            vstart = f.tell()
            _skip_value(f, vtype)
            end = f.tell()
            raw = f.read(0)  # no-op: keep raw bytes below
            f.seek(start)
            raw = f.read(end - start)
            f.seek(end)
            value = _kv_value(raw[vstart - start:end - start], vtype)
            kv.append({"key": key, "type": vtype, "value": value, "raw": raw})
            if key == "general.alignment":
                if vtype != 4:
                    raise OsmosError(f"{path}: general.alignment is not uint32")
                align = value
        tensors = []
        for _ in range(nt):
            (tn,) = struct.unpack("<Q", f.read(8))
            name = f.read(tn).decode("utf-8")
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd)) if nd else ()
            ty, offset = struct.unpack("<IQ", f.read(12))
            if ty not in TYPES:
                raise OsmosError(f"{path}: tensor {name} has GGML type {ty}; this skeleton covers {sorted(TYPES)}")
            values = 1
            for d in dims:
                values *= d
            per, nb = TYPES[ty]
            tensors.append({"name": name, "dims": tuple(dims), "type": ty, "rel_offset": offset,
                            "nbytes": values // per * nb})
        data0 = _align_up(f.tell(), align)
    for t in tensors:
        t["offset"] = data0 + t["rel_offset"]
    return {"path": path, "version": ver, "align": align, "kv": kv, "tensors": tensors, "data0": data0}


def _copy_tensor(src_path: str, src_off: int, dst, dst_off: int, nbytes: int):
    with open(src_path, "rb") as s:
        s.seek(src_off)
        data = s.read(nbytes)
    if len(data) != nbytes:
        raise OsmosError(f"{src_path}: short read at {src_off} ({len(data)} of {nbytes})")
    dst.seek(dst_off)
    dst.write(data)


def write_gguf(path: str, version: int, kv: list, align: int, entries: list):
    """Write a GGUF v3 shard from entries (name, dims, type, src_path, src_abs_off, nbytes).

    Each tensor is placed at the same absolute offset modulo 4096 as its source (libosmos gguf_assemble.py),
    so a filesystem with clones would share the blocks; our writer copies the bytes and verifies the result.
    """
    kv_bytes = b"".join(e["raw"] for e in kv)
    hd = b"GGUF" + struct.pack("<IQQ", version, len(entries), len(kv)) + kv_bytes
    info_len = sum(len(_gguf_string(e["name"])) + 4 + 8 * len(e["dims"]) + 12 for e in entries)
    data0 = _align_up(len(hd) + info_len, align)
    rel, cur = [], 0
    for e in entries:
        r = _align_up(cur, align)
        r += ((e["src_off"] - data0) % BLOCK - r) % BLOCK
        rel.append(r)
        cur = r + e["nbytes"]
    info = b"".join(_gguf_string(e["name"]) + struct.pack("<I", len(e["dims"])) +
                    struct.pack(f"<{len(e['dims'])}Q", *e["dims"]) + struct.pack("<IQ", e["type"], r)
                    for e, r in zip(entries, rel))
    head = hd + info + b"\0" * (data0 - len(hd) - len(info))
    with open(path, "wb") as w:
        w.write(head)
        w.truncate(data0 + cur)
        for e, r in zip(entries, rel):
            _copy_tensor(e["src_path"], e["src_off"], w, data0 + r, e["nbytes"])
    # checked: every tensor's bytes are its source's (libosmos verifies the same before renaming .part)
    got = parse_gguf(path)
    if len(got["tensors"]) != len(entries):
        raise OsmosError("written shard has the wrong tensor count")
    for e, g in zip(entries, got["tensors"]):
        if (e["name"], tuple(e["dims"]), e["type"], e["nbytes"]) != (g["name"], g["dims"], g["type"], g["nbytes"]):
            raise OsmosError(f"{path}: written tensor {e['name']} metadata differs")
        with open(e["src_path"], "rb") as s, open(path, "rb") as d:
            s.seek(e["src_off"])
            d.seek(g["offset"])
            if s.read(e["nbytes"]) != d.read(e["nbytes"]):
                raise OsmosError(f"{path}: tensor {e['name']} bytes differ from its source")
        if (g["offset"] % BLOCK) != (e["src_off"] % BLOCK):
            raise OsmosError(f"{path}: tensor {e['name']} breaks the offset-mod-4096 layout")


def reconstruct(base_shards: list, repl_paths: list, out_paths: list) -> list:
    """gguf_assemble.py semantics for our loader: base shards with replacement tensors/metadata in.

    Returns one dict per output shard: {"path", "linked": bool, "replaced": n}. Raises OsmosError for a
    replacement the base lacks, a dimension mismatch, or an output that fails its byte check.
    """
    if len(base_shards) != len(out_paths):
        raise OsmosError("base shard list and output list must have the same length")
    repl = {}
    meta = {}
    for rp in repl_paths:
        r = parse_gguf(rp)
        for t in r["tensors"]:
            repl[t["name"]] = dict(t, src_path=rp)
        if any(k["key"] == DELTA_KEY for k in r["kv"]):
            for k in r["kv"]:
                key = k["key"]
                if key.startswith(LAYOUT_PREFIXES) or key in (DELTA_KEY, "general.architecture"):
                    continue
                meta[key] = k
    used = set()
    out_info = []
    bases = [parse_gguf(p) for p in base_shards]
    base_names = {t["name"] for b in bases for t in b["tensors"]}
    missing = set(repl) - base_names
    if missing:
        raise OsmosError(f"replacement tensors the base does not have: {sorted(missing)[:5]}")
    for i, (base, out_path) in enumerate(zip(bases, out_paths)):
        kv = base["kv"]
        first_meta = i == 0 and bool(meta)
        if first_meta:
            have = {k["key"] for k in kv}
            kv = [dict(k, raw=meta[k["key"]]["raw"]) if k["key"] in meta else k for k in kv]
            kv = kv + [meta[k] for k in meta if k not in have]
        new_entries = []
        changed = False
        for t in base["tensors"]:
            if t["name"] in repl:
                rt = repl[t["name"]]
                if tuple(rt["dims"]) != tuple(t["dims"]):
                    raise OsmosError(f"{t['name']}: replacement dims {rt['dims']} != base {t['dims']}")
                new_entries.append({"name": t["name"], "dims": t["dims"], "type": rt["type"],
                                    "src_path": rt["src_path"], "src_off": rt["offset"], "nbytes": rt["nbytes"]})
                used.add(t["name"])
                changed = True
            else:
                new_entries.append({"name": t["name"], "dims": t["dims"], "type": t["type"],
                                    "src_path": base["path"], "src_off": t["offset"], "nbytes": t["nbytes"]})
        if not changed and not first_meta:
            with open(base["path"], "rb") as s, open(out_path, "wb") as d:
                d.write(s.read())
            out_info.append({"path": out_path, "linked": True, "replaced": 0})
            continue
        write_gguf(out_path, base["version"], kv, base["align"], new_entries)
        out_info.append({"path": out_path, "linked": False, "replaced": sum(1 for t in base["tensors"] if t["name"] in repl)})
    if set(repl) - used:
        raise OsmosError(f"replacement tensors not applied: {sorted(set(repl) - used)[:5]}")
    return out_info


# ----------------------------------------------------------------------------- overlay_q4x

def _xor(data: bytes, key: bytes) -> bytes:
    reps = -(-len(data) // len(key))
    k = int.from_bytes((key * reps)[:len(data)], "little")
    return (int.from_bytes(data, "little") ^ k).to_bytes(len(data), "little")


def build_overlay(model_shards: list, patch_path: str, key_path: str, mode: int, out_path: str) -> list:
    """overlay_q4x.py convert: the model's target tensors decoded from an XOR-'encrypted' patch into a GGUF."""
    if mode not in OVERLAY_MODES:
        raise OsmosError(f"overlay mode {mode}: one of {sorted(OVERLAY_MODES)}")
    with open(key_path, "rb") as f:
        key = f.read().strip()
    if not key:
        raise OsmosError(f"{key_path}: an empty key")
    want = re.compile(r"blk\.\d+\.(" + "|".join(OVERLAY_MODES[mode]) + r")\.weight$")
    targets = []
    for i, sp in enumerate(model_shards):
        m = parse_gguf(sp)
        arch = next((k["value"] for k in m["kv"] if k["key"] == "general.architecture"), None)
        if arch != OVERLAY_ARCH and (i == 0 or arch is not None):
            raise OsmosError(f"{sp}: architecture {arch}, not {OVERLAY_ARCH}")
        targets += [(t["name"], t["dims"], t["type"]) for t in m["tensors"] if want.match(t["name"])]
    if not targets:
        raise OsmosError("the model has none of the mode's tensors")
    p = parse_gguf(patch_path)
    pt = {(k["key"], k["value"]) for k in p["kv"] if k["key"] == "general.encrypt_type"}
    if ("general.encrypt_type", "xor") not in pt:
        raise OsmosError(f"{patch_path}: general.encrypt_type is not xor")
    pts = {t["name"]: t for t in p["tensors"]}
    picked = []
    for name, dims, ty in targets:
        vname = f"{name}_{ty}"
        if vname not in pts:
            raise OsmosError(f"{patch_path}: no {vname} (the model's {name} is type {ty})")
        v = pts[vname]
        if tuple(v["dims"]) != tuple(dims) or v["type"] != ty:
            raise OsmosError(f"{patch_path}: {vname} dims/type do not match the model's {name}")
        picked.append((name, dims, ty, v["offset"], v["nbytes"]))
    kv = [{"key": "general.architecture", "type": KV_STRING, "value": OVERLAY_ARCH,
           "raw": encode_kv("general.architecture", KV_STRING, OVERLAY_ARCH)}]
    head_kv = b"".join(k["raw"] for k in kv)
    hd = b"GGUF" + struct.pack("<IQQ", 3, len(picked), len(kv)) + head_kv
    info_len = sum(len(_gguf_string(n)) + 4 + 8 * len(d) + 12 for n, d, _, _, _ in picked)
    data0 = _align_up(len(hd) + info_len, DEFAULT_ALIGN)
    rel, cur = [], 0
    for _, _, _, _, nb in picked:
        cur = _align_up(cur, DEFAULT_ALIGN)
        rel.append(cur)
        cur += nb
    info = b"".join(_gguf_string(n) + struct.pack("<I", len(d)) + struct.pack(f"<{len(d)}Q", *d) +
                    struct.pack("<IQ", ty, r) for (n, d, ty, _, _), r in zip(picked, rel))
    with open(patch_path, "rb") as src, open(out_path, "wb") as dst:
        head = hd + info
        dst.write(head + b"\0" * (data0 - len(head)))
        for (name, dims, ty, off, nb), r in zip(picked, rel):
            dst.seek(data0 + r)
            src.seek(off)
            data = src.read(nb)
            if len(data) != nb:
                raise OsmosError(f"{patch_path}: {name} variant past the file's end")
            dst.write(_xor(data, key))  # the key restarts at each tensor's first byte
    return [p[0] for p in picked]


# ----------------------------------------------------------------------------- osmos.json

def parse_dspark_index(dir_path: str) -> dict:
    """Read a DSpark drafter directory's dspark.json + dspark.bin index (libosmos' dspark_index rules).

    dspark.json: {"tensors": [[name, type, offset, bytes, [dims ...]], ...], "target_layers": [ascending ...]?}
    Validate unique tensor names, disjoint byte ranges in dspark.bin, type sizes for dims (last dim block-aligned),
    at most 4 dims of positive integers without 64-bit overflow, targets strictly ascending (<=16).
    """
    bin_path = os.path.join(dir_path, "dspark.bin")
    json_path = os.path.join(dir_path, "dspark.json")
    if not os.path.isfile(bin_path):
        raise OsmosError(f"{dir_path}: no dspark.bin")
    bin_bytes = os.path.getsize(bin_path)
    if not os.path.isfile(json_path) or not (0 < os.path.getsize(json_path) <= DSPARK_JSON_MAX):
        raise OsmosError(f"{json_path}: dspark.json could not be read")

    def no_dup(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise OsmosError(f"dspark.json: duplicate JSON key {k!r}")
            out[k] = v
        return out

    try:
        with open(json_path, encoding="utf-8") as f:
            root = json.load(f, object_pairs_hook=no_dup)
    except OsmosError:
        raise
    except Exception as exc:
        raise OsmosError(f"dspark.json: {exc}") from None
    if not isinstance(root, dict):
        raise OsmosError("dspark.json: not a JSON object")
    targets = []
    if "target_layers" in root:
        tl = root["target_layers"]
        if not isinstance(tl, list) or not (1 <= len(tl) <= DSPARK_MAX_TARGETS):
            raise OsmosError("dspark.json: target_layers is not a non-empty list of ascending layers")
        for v in tl:
            if isinstance(v, bool) or not isinstance(v, int) or v < 0 or v > 0xFFFFFFFF or (targets and v <= targets[-1]):
                raise OsmosError("dspark.json: target_layers is not a list of ascending layers")
            targets.append(v)
    ts = root.get("tensors")
    if not isinstance(ts, list):
        raise OsmosError("dspark.json: tensors missing or not a list")
    tensors = []
    for row in ts:
        if not isinstance(row, list) or len(row) != 5:
            raise OsmosError("dspark.json: a tensor entry it cannot read")
        name, typ, off, nbytes, dims = row
        if not isinstance(name, str) or not name or len(name) >= DSPARK_NAME_MAX or "\0" in name:
            raise OsmosError("dspark.json: a tensor entry it cannot read")
        if not isinstance(typ, str) or typ not in DSPARK_TYPES:
            raise OsmosError("dspark.json: a tensor of a type it does not know")
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (off, nbytes)):
            raise OsmosError("dspark.json: a tensor entry it cannot read")
        if not isinstance(dims, list) or not (1 <= len(dims) <= DSPARK_MAX_DIMS):
            raise OsmosError("dspark.json: a tensor's dims it cannot read")
        values = 1
        for d in dims:
            if isinstance(d, bool) or not isinstance(d, int) or d <= 0:
                raise OsmosError("dspark.json: a tensor's dims of 0, or more values than 64 bits count")
            if values > ((1 << 64) - 1) // d:
                raise OsmosError("dspark.json: a tensor's dims of 0, or more values than 64 bits count")
            values *= d
        ty_id, per_block, block_bytes = DSPARK_TYPES[typ]
        if dims[-1] % per_block != 0 or values // per_block * block_bytes != nbytes:
            raise OsmosError("dspark.json: a tensor's bytes are not its type's for its dims")
        if off > bin_bytes or nbytes > bin_bytes - off:
            raise OsmosError("dspark.json: a tensor past the end of dspark.bin")
        tensors.append({"name": name, "type": typ, "type_id": ty_id, "offset": off, "bytes": nbytes, "dims": list(dims)})
    by_off = sorted(tensors, key=lambda t: t["offset"])
    for a, b in zip(by_off, by_off[1:]):
        if b["offset"] < a["offset"] + a["bytes"]:
            raise OsmosError("dspark.json: two tensors' bytes overlap")
    names = [t["name"] for t in tensors]
    if len(set(names)) != len(names):
        raise OsmosError("dspark.json: duplicate tensor name")
    return {"bin": bin_path, "bin_bytes": bin_bytes, "tensors": tensors, "targets": targets}


def is_osmos_pack(path: str) -> bool:
    if os.path.isdir(path):
        return os.path.isfile(os.path.join(path, "osmos.json"))
    return os.path.basename(path) == "osmos.json"


def parse_manifest(pack_dir: str) -> dict:
    """Read and minimally validate a pack folder's osmos.json."""
    mpath = os.path.join(pack_dir, "osmos.json") if os.path.isdir(pack_dir) else pack_dir
    try:
        with open(mpath, encoding="utf-8") as f:
            m = json.load(f)
    except Exception as exc:
        raise OsmosError(f"{mpath}: cannot read osmos.json: {exc}") from None
    if not isinstance(m, dict):
        raise OsmosError(f"{mpath}: osmos.json is not an object")
    if not isinstance(m.get("pack"), str) or not m["pack"]:
        raise OsmosError(f"{mpath}: no pack id")
    if not isinstance(m.get("model"), str) or not m["model"]:
        raise OsmosError(f"{mpath}: no model path")
    for key in ("shards", "delta", "patch", "overlay", "picks", "lsa", "table", "engram", "drafter"):
        if key in m and m[key] is not None and not isinstance(m[key], (str, list, dict)):
            raise OsmosError(f"{mpath}: field {key} must be a path, a list of paths or a table object")
    return m


DRAFTER_KINDS = ("dspark", "mtp", "dfly", "dflash", "dflash2", "inline")


def _path_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return list(value)
    raise OsmosError("pack field is not a path or a list of paths")


def resolve_pack_files(pack_dir: str) -> dict:
    """Resolve an osmos.json's file fields against the pack directory (manifest.py rules).

    Returns {"manifest", "files": {field: [absolute paths]}, "missing": [(field, path)], "drafter_kind"}.
    table may be a file id/path or {"file": path, "slot": [no, count]}; inline drafter has no files;
    drafter_kind must be one of DRAFTER_KINDS when present. Does not read model weights.
    """
    mpath = os.path.join(pack_dir, "osmos.json") if os.path.isdir(pack_dir) else pack_dir
    root = os.path.dirname(os.path.abspath(mpath))
    m = parse_manifest(pack_dir)
    kind = m.get("drafter_kind")
    if kind is not None and kind not in DRAFTER_KINDS:
        raise OsmosError(f"drafter_kind {kind!r}: one of {DRAFTER_KINDS}")
    files = {"model": [m["model"]]}
    for key in ("shards", "delta", "patch", "overlay", "picks", "lsa", "engram", "drafter"):
        if key in m:
            files[key] = _path_list(m[key])
    if "table" in m and m["table"] is not None:
        t = m["table"]
        if isinstance(t, str):
            files["table"] = [t]
        elif isinstance(t, dict):
            if not isinstance(t.get("file"), str) or not t["file"]:
                raise OsmosError("table: no file")
            slot = t.get("slot")
            if slot is not None and (not isinstance(slot, list) or len(slot) != 2 or
                                     any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in slot) or
                                     slot[1] == 0):
                raise OsmosError("table: slot must be [no, count] with non-negative integers and count > 0")
            files["table"] = [t["file"]]
        else:
            raise OsmosError("table: a path or {file, slot}")
    if kind == "inline":
        files["drafter"] = []
    if "inline" in files["drafter"] and len(files["drafter"]) > 1:
        raise OsmosError("drafter: 'inline' is a single token, not a list member")
    out, missing = {}, []
    for key, paths in files.items():
        out[key] = []
        for rel in paths:
            p = rel if os.path.isabs(rel) else os.path.join(root, rel)
            out[key].append(p)
            if rel != "inline" and not os.path.exists(p):
                missing.append((key, p))
    return {"manifest": m, "files": out, "missing": missing, "drafter_kind": kind}



# ----------------------------------------------------------------------------- self-test

def _write_simple(path: str, kv_items: list, tensor_specs: list, td: str):
    """Write a synthetic GGUF from kv_items [(key, type, value)] and tensor_specs [(name, dims, type, data)]."""
    kv = []
    for key, vtype, value in kv_items:
        raw = encode_kv(key, vtype, value)
        kv.append({"key": key, "type": vtype, "value": value, "raw": raw})
    align = next((k["value"] for k in kv if k["key"] == "general.alignment"), DEFAULT_ALIGN)
    raw_path = os.path.join(td, os.path.basename(path) + ".raw")
    entries, off = [], 0
    with open(raw_path, "wb") as r:
        for name, dims, ty, data in tensor_specs:
            values = 1
            for d in dims:
                values *= d
            per, nb = TYPES[ty]
            if len(data) != values // per * nb:
                raise OsmosError(f"fixture tensor {name}: {len(data)} bytes != expected {values // per * nb}")
            r.write(data)
            entries.append({"name": name, "dims": tuple(dims), "type": ty, "src_path": raw_path,
                            "src_off": off, "nbytes": len(data)})
            off += len(data)
    write_gguf(path, 3, kv, align, entries)


def _self_test() -> int:
    fails = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal fails
        if cond:
            print(f"ok   {name}")
        else:
            print(f"FAIL {name}: {detail}")
            fails += 1

    with tempfile.TemporaryDirectory(prefix="osmos-reader-") as td:
        b0 = bytes(range(32))                       # blk.0.weight F32[4,2]
        b1 = bytes((i * 7) % 256 for i in range(68))   # blk.1.weight Q8_0[32,2] base
        b2 = bytes((i * 11) % 256 for i in range(16))  # blk.2.weight F16[8] base
        d1 = bytes((i * 13 + 3) % 256 for i in range(68))
        d2 = bytes((i * 17 + 5) % 256 for i in range(16))
        base = os.path.join(td, "base-00001-of-00001.gguf")
        _write_simple(base, [("general.architecture", KV_STRING, "qwen4exp"),
                             ("general.alignment", 4, 32),
                             ("base.key", KV_STRING, "base"),
                             ("osmos.pack", KV_STRING, "synthetic")],
                      [("blk.0.weight", (4, 2), 0, b0),
                       ("blk.1.weight", (32, 2), 8, b1),
                       ("blk.2.weight", (8,), 1, b2)], td)
        delta = os.path.join(td, "delta.gguf")
        _write_simple(delta, [("general.architecture", KV_STRING, "qwen4exp"),
                              ("general.alignment", 4, 32),
                              (DELTA_KEY, KV_STRING, "synthetic delta"),
                              ("base.key", KV_STRING, "replaced"),
                              ("new.key", KV_STRING, "added")],
                      [("blk.1.weight", (32, 2), 8, d1),
                       ("blk.2.weight", (8,), 1, d2)], td)
        # one shard with no replacement: linked/copied verbatim, byte-identical
        base2 = os.path.join(td, "base-00002-of-00002.gguf")
        _write_simple(base2, [("general.architecture", KV_STRING, "qwen4exp"),
                              ("general.alignment", 4, 32)],
                      [("blk.9.weight", (4, 2), 0, bytes(range(32, 64)))], td)
        out1 = os.path.join(td, "out-1.gguf")
        out2 = os.path.join(td, "out-2.gguf")
        res = reconstruct([base, base2], [delta], [out1, out2])
        check("shard with replacements rewritten", res[0]["replaced"] == 2 and not res[0]["linked"], str(res[0]))
        check("shard without replacements copied", res[1]["linked"] and res[1]["replaced"] == 0, str(res[1]))
        with open(base2, "rb") as a, open(out2, "rb") as b:
            check("untouched shard byte-identical", a.read() == b.read())
        out = parse_gguf(out1)
        bkv = {k["key"]: k for k in out["kv"]}
        check("delta metadata replaces existing key", bkv["base.key"]["value"] == "replaced", str(bkv["base.key"]))
        check("delta metadata appends new key", bkv["new.key"]["value"] == "added", str(bkv["new.key"]))
        check("marker/layout keys not carried", DELTA_KEY not in bkv and bkv["general.alignment"]["value"] == 32)
        check("architecture preserved", bkv["general.architecture"]["value"] == "qwen4exp")
        got = {t["name"]: t for t in out["tensors"]}
        order = [t["name"] for t in out["tensors"]]
        check("tensor order preserved", order == ["blk.0.weight", "blk.1.weight", "blk.2.weight"], str(order))
        src = {t["name"]: t for t in parse_gguf(base)["tensors"]}
        dsrc = {t["name"]: t for t in parse_gguf(delta)["tensors"]}
        with open(out1, "rb") as f:
            for name, want_bytes, src_off in (("blk.0.weight", b0, src["blk.0.weight"]["offset"]),
                                              ("blk.1.weight", d1, dsrc["blk.1.weight"]["offset"]),
                                              ("blk.2.weight", d2, dsrc["blk.2.weight"]["offset"])):
                f.seek(got[name]["offset"])
                data = f.read(len(want_bytes))
                check(f"{name} bytes bit-exact", data == want_bytes)
                check(f"{name} offset mod 4096 preserved", got[name]["offset"] % BLOCK == src_off % BLOCK,
                      f"{got[name]['offset']} vs {src_off}")
        # determinism: a second reconstruction is byte-identical
        out1b = os.path.join(td, "out-1b.gguf")
        reconstruct([base], [delta], [out1b])
        with open(out1, "rb") as a, open(out1b, "rb") as b:
            check("reconstruction deterministic", a.read() == b.read())
        # refusal cases
        bad = os.path.join(td, "bad-repl.gguf")
        _write_simple(bad, [("general.architecture", KV_STRING, "qwen4exp"),
                            ("general.alignment", 4, 32)],
                      [("blk.99.weight", (8,), 1, d2)], td)
        try:
            reconstruct([base], [bad], [os.path.join(td, "o.gguf")])
            check("reject replacement missing in base", False, "no error")
        except OsmosError:
            check("reject replacement missing in base", True)
        wrong_dims = os.path.join(td, "wrong-dims.gguf")
        _write_simple(wrong_dims, [("general.architecture", KV_STRING, "qwen4exp"),
                                   ("general.alignment", 4, 32)],
                      [("blk.0.weight", (8,), 0, bytes(32))], td)
        try:
            reconstruct([base], [wrong_dims], [os.path.join(td, "o2.gguf")])
            check("reject dims mismatch", False, "no error")
        except OsmosError:
            check("reject dims mismatch", True)

        # model-level delta on multiple shards: replacement in shard 2 only -> shard 1 linked, shard 2 written
        base_b = os.path.join(td, "ms-00001-of-00002.gguf")
        base_c = os.path.join(td, "ms-00002-of-00002.gguf")
        _write_simple(base_b, [("general.architecture", KV_STRING, "qwen4exp"), ("general.alignment", 4, 32)],
                      [("a.weight", (4, 2), 0, b0)], td)
        _write_simple(base_c, [("general.architecture", KV_STRING, "qwen4exp"), ("general.alignment", 4, 32)],
                      [("b.weight", (8,), 1, b2)], td)
        rep_c = os.path.join(td, "rep-c.gguf")
        _write_simple(rep_c, [("general.architecture", KV_STRING, "qwen4exp"), ("general.alignment", 4, 32)],
                      [("b.weight", (8,), 1, d2)], td)
        o_b, o_c = os.path.join(td, "o-ms1.gguf"), os.path.join(td, "o-ms2.gguf")
        r = reconstruct([base_b, base_c], [rep_c], [o_b, o_c])
        check("multi-shard: only touched shard rewritten", r[0]["linked"] and r[1]["replaced"] == 1, str(r))
        check("multi-shard: replacement bytes", open(o_c, "rb").read() and
              parse_gguf(o_c)["tensors"][0]["nbytes"] == len(d2))

        # overlay: XOR-encrypted patch variants decoded into model tensor names
        key = b"osmos-synthetic-key"
        base_p = bytes(range(32))
        ffn_p = bytes((i * 3) % 256 for i in range(32))
        attn_p = bytes((i * 5 + 1) % 256 for i in range(32))
        model = os.path.join(td, "model-overlay.gguf")
        _write_simple(model, [("general.architecture", KV_STRING, OVERLAY_ARCH), ("general.alignment", 4, 32)],
                      [("blk.0.ssm_out.weight", (4, 2), 0, base_p),
                       ("blk.0.ffn_down_shexp.weight", (4, 2), 0, ffn_p),
                       ("blk.0.attn_output.weight", (4, 2), 0, attn_p),
                       ("blk.1.other.weight", (4, 2), 0, bytes(32))], td)
        patch = os.path.join(td, "overlay-patch.gguf")
        patch_specs = []
        for name, plain in (("blk.0.ssm_out.weight", base_p), ("blk.0.ffn_down_shexp.weight", ffn_p),
                            ("blk.0.attn_output.weight", attn_p)):
            patch_specs.append((f"{name}_0", (4, 2), 0, _xor(plain, key)))
        _write_simple(patch, [("general.encrypt_type", KV_STRING, "xor")], patch_specs, td)
        keyf = os.path.join(td, "overlay.key")
        with open(keyf, "wb") as f:
            f.write(key + b"\n")
        ov = os.path.join(td, "overlay.gguf")
        written = build_overlay([model], patch, keyf, 2, ov)
        check("overlay picks mode-2 targets", written == ["blk.0.ssm_out.weight", "blk.0.ffn_down_shexp.weight",
                                                          "blk.0.attn_output.weight"], str(written))
        ovp = parse_gguf(ov)
        got = {t["name"]: t for t in ovp["tensors"]}
        with open(ov, "rb") as f:
            for name, plain in (("blk.0.ssm_out.weight", base_p), ("blk.0.ffn_down_shexp.weight", ffn_p),
                                ("blk.0.attn_output.weight", attn_p)):
                f.seek(got[name]["offset"])
                check(f"overlay {name} XOR-decoded bit-exact", f.read(len(plain)) == plain)
        # negative overlay cases: missing variant / wrong encrypt type
        bad_patch = os.path.join(td, "overlay-bad.gguf")
        _write_simple(bad_patch, [("general.encrypt_type", KV_STRING, "xor")], [], td)
        try:
            build_overlay([model], bad_patch, keyf, 2, os.path.join(td, "o3.gguf"))
            check("reject overlay missing variant", False, "no error")
        except OsmosError:
            check("reject overlay missing variant", True)
        plain_patch = os.path.join(td, "overlay-plain.gguf")
        _write_simple(plain_patch, [("general.encrypt_type", KV_STRING, "none")], patch_specs, td)
        try:
            build_overlay([model], plain_patch, keyf, 2, os.path.join(td, "o4.gguf"))
            check("reject overlay non-xor patch", False, "no error")
        except OsmosError:
            check("reject overlay non-xor patch", True)

        # osmos.json manifest: parse, validation, folder detection
        pack = os.path.join(td, "pack")
        os.makedirs(pack)
        with open(os.path.join(pack, "osmos.json"), "w", encoding="utf-8") as f:
            json.dump({"pack": "synthetic", "model": os.path.basename(base), "shards": [os.path.basename(base)],
                       "delta": [os.path.basename(delta)], "overlay": None, "drafter_kind": "dspark"}, f)
        check("is_osmos_pack folder", is_osmos_pack(pack) and is_osmos_pack(os.path.join(pack, "osmos.json")))
        check("is_osmos_pack rejects plain folder/json", not is_osmos_pack(td) and not is_osmos_pack(base))
        m = parse_manifest(pack)
        check("parse_manifest fields", m["pack"] == "synthetic" and m["delta"] == [os.path.basename(delta)])
        # resolve_pack_files: paths against the pack folder, table object, inline drafter, missing report
        for name in ("model.gguf", "extra.safetensors", "table.bin", "drafter.bin", "picks.bin"):
            with open(os.path.join(pack, name), "wb") as f:
                f.write(b"x")
        with open(os.path.join(pack, "osmos.json"), "w", encoding="utf-8") as f:
            json.dump({"pack": "synthetic", "model": "model.gguf", "shards": ["model.gguf"],
                       "overlay": "extra.safetensors", "table": {"file": "table.bin", "slot": [0, 1]},
                       "drafter": ["drafter.bin"], "drafter_kind": "dspark", "picks": "picks.bin"}, f)
        rp = resolve_pack_files(pack)
        check("resolve_pack_files paths", rp["missing"] == [] and rp["files"]["table"] == [os.path.join(pack, "table.bin")]
              and rp["files"]["drafter"] == [os.path.join(pack, "drafter.bin")] and rp["drafter_kind"] == "dspark")
        with open(os.path.join(pack, "osmos.json"), "w", encoding="utf-8") as f:
            json.dump({"pack": "synthetic", "model": "absent.gguf", "drafter_kind": "inline"}, f)
        rp2 = resolve_pack_files(pack)
        check("resolve_pack_files missing + inline drafter", rp2["files"]["drafter"] == []
              and ("model", os.path.join(pack, "absent.gguf")) in rp2["missing"])
        with open(os.path.join(pack, "osmos.json"), "w", encoding="utf-8") as f:
            json.dump({"pack": "synthetic", "model": "model.gguf", "drafter_kind": "bogus"}, f)
        try:
            resolve_pack_files(pack)
            check("reject unknown drafter_kind", False, "no error")
        except OsmosError:
            check("reject unknown drafter_kind", True)
        with open(os.path.join(pack, "osmos.json"), "w", encoding="utf-8") as f:
            json.dump({"pack": "synthetic", "model": "model.gguf", "table": {"file": "table.bin", "slot": [0, 0]}}, f)
        try:
            resolve_pack_files(pack)
            check("reject bad table slot", False, "no error")
        except OsmosError:
            check("reject bad table slot", True)
        badpack = os.path.join(td, "badpack")
        os.makedirs(badpack)
        with open(os.path.join(badpack, "osmos.json"), "w", encoding="utf-8") as f:
            json.dump({"pack": "no-model"}, f)
        try:
            parse_manifest(badpack)
            check("reject osmos.json without model", False, "no error")
        except OsmosError:
            check("reject osmos.json without model", True)

        # DSpark drafter index: dspark.json + dspark.bin synthetic fixtures
        dsp = os.path.join(td, "dspark")
        os.makedirs(dsp)
        with open(os.path.join(dsp, "dspark.bin"), "wb") as f:
            f.write(bytes(4096))
        good_j = {"target_layers": [37, 38, 39], "tensors": [
            ["mtp.0.main_norm.weight", "BF16", 0, 8, [4]],
            ["mtp.0.ffn.experts.0.w1.weight", "MXFP4", 64, 34, [2, 32]],
            ["mtp.1.attn.weight", "IQ2_XS", 128, 74, [1, 256]],
        ]}
        with open(os.path.join(dsp, "dspark.json"), "w", encoding="utf-8") as f:
            json.dump(good_j, f)
        idx = parse_dspark_index(dsp)
        check("dspark good index", len(idx["tensors"]) == 3 and idx["targets"] == [37, 38, 39]
              and idx["tensors"][1]["type_id"] == 39 and idx["tensors"][2]["bytes"] == 74)
        dspark_bad = [
            ("unknown type", {"tensors": [["a", "Q5_0", 0, 22, [32]]]}),
            ("wrong bytes", {"tensors": [["a", "Q8_0", 0, 35, [32]]]}),
            ("ragged innermost", {"tensors": [["a", "Q8_0", 0, 68, [4, 16]]]}),
            ("past end", {"tensors": [["a", "F32", 4000, 400, [100]]]}),
            ("no tensors", {"other": 1}),
            ("dim zero", {"tensors": [["a", "F32", 0, 0, [0, 4]]]}),
            ("wrapping dims", {"tensors": [["a", "F32", 0, 1024, [256, 72057594037927937]]]}),
            ("dup name", {"tensors": [["a", "F32", 0, 16, [4]], ["a", "F32", 16, 16, [4]]]}),
            ("overlap", {"tensors": [["a", "F32", 0, 16, [4]], ["b", "F32", 8, 16, [4]]]}),
            ("targets not ascending", {"target_layers": [38, 37], "tensors": [["b", "BF16", 0, 8, [4]]]}),
            ("targets not list", {"target_layers": 37, "tensors": [["b", "BF16", 0, 8, [4]]]}),
            ("targets empty", {"target_layers": [], "tensors": [["b", "BF16", 0, 8, [4]]]}),
            ("too many targets", {"target_layers": list(range(17)), "tensors": [["b", "BF16", 0, 8, [4]]]}),
        ]
        for label, bad_j in dspark_bad:
            with open(os.path.join(dsp, "dspark.json"), "w", encoding="utf-8") as f:
                json.dump(bad_j, f)
            try:
                parse_dspark_index(dsp)
                check(f"dspark reject {label}", False, "no error")
            except OsmosError:
                check(f"dspark reject {label}", True)
        with open(os.path.join(dsp, "dspark.json"), "w", encoding="utf-8") as f:
            f.write('{"tensors": [["a", "F32", 0, 4, [1]]')  # truncated
        try:
            parse_dspark_index(dsp)
            check("dspark reject truncated json", False, "no error")
        except OsmosError:
            check("dspark reject truncated json", True)
        with open(os.path.join(dsp, "dspark.json"), "w", encoding="utf-8") as f:
            # a string value mentioning target_layers must not be taken for the key
            json.dump({"note": '"target_layers": [0]', "tensors": [["b", "BF16", 0, 8, [4]]]}, f)
        idx = parse_dspark_index(dsp)
        check("dspark note string not target_layers", idx["targets"] == [] and len(idx["tensors"]) == 1)
    print(f"osmos_pack_reader self-test: {'ok' if fails == 0 else 'FAIL'} ({fails} failed)")
    return 0 if fails == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Read/verify a libosmos pack (osmos.json, delta/patch, overlay)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("command", nargs="?", choices=("info", "verify"))
    ap.add_argument("pack", nargs="?")
    a = ap.parse_args(argv)
    if a.self_test:
        return _self_test()
    if not a.command or not a.pack:
        ap.error("info|verify PACK/, or --self-test")
    try:
        m = parse_manifest(a.pack)
        pack_dir = os.path.dirname(os.path.abspath(a.pack)) if os.path.isfile(a.pack) else a.pack
        rp = resolve_pack_files(a.pack)
        print(f"pack {m['pack']} model {m['model']} dir {pack_dir}")
        for key in ("shards", "delta", "patch", "overlay", "picks", "lsa", "table", "engram", "drafter"):
            if m.get(key):
                print(f"  {key}: {m[key]}")
        if rp["missing"]:
            for k, p in rp["missing"]:
                print(f"  MISSING {k}: {p}")
            if a.command == "verify":
                raise OsmosError(f"{len(rp['missing'])} pack file(s) are missing")
        if a.command == "verify" and (m.get("delta") or m.get("patch")):
            import tempfile
            with tempfile.TemporaryDirectory(prefix="osmos-verify-") as td:
                shards = m.get("shards") or [m["model"]]
                base = [os.path.join(pack_dir, s) for s in shards]
                repl = [os.path.join(pack_dir, s) for s in (m.get("delta") or []) + (m.get("patch") or [])]
                outs = [os.path.join(td, os.path.basename(p)) for p in base]
                res = reconstruct(base, repl, outs)
                print(f"  reconstructed: {sum(r['replaced'] for r in res)} tensor replacement(s), "
                      f"{sum(r['linked'] for r in res)} shard(s) untouched")
    except OsmosError as exc:
        print(f"osmos_pack_reader: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
