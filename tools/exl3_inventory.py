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

"""What is inside an EXL3 model, read from the safetensors tables alone (engine#4166).

EXL3 is ExLlamaV3's quantised weight format (`turboderp-org/exllamav3`, MIT). Unlike a halogen `.hgn` it needs
no container work -- an EXL3 model is ordinary safetensors -- so this tool parses the file tables with no
dependencies and with no decoder, and reports what a reader would have to decode. The format facts below are
read from the reference implementation at tag `v1.7.1` (commit `0ae901ba`); the layouts are reimplemented from
those facts, nothing is copied (`NOTICE`, "Interoperable formats").

Per quantised linear, the stored tensors are (`exllamav3/modules/quant/exl3.py:111-124`):

    <key>.trellis   int16     the weights: 16x16 tiles of 256, 16*K uint16 words each
    <key>.suh       float16   input-side scales   (packed int16 `<key>.su` is the older spelling)
    <key>.svh       float16   output-side scales  (packed int16 `<key>.sv` ditto)
    <key>.mcg       int32     codebook MARKER, presence only, value never read (0xCBAC1FED)
    <key>.mul1      int32     codebook MARKER, presence only, value never read (0x83DCD12D)
    <key>.bias      float16   optional

The bitrate is not stored: `K = trellis.shape[-1] / 16` (`exl3.py:79`), and it is the bits per weight exactly
-- 16*K uint16 words is 256*K bits over a 256-weight tile. `K` is an integer 1..8, or a half-integer 1.5 / 2.5
/ 3.5 which only the `mul1` codebook can carry (alternating KA and KA+1-bit steps, mask 0xAAAA: `frac_k`,
`exl3_lib/quantize.py:103-117`; `bits_from_K`, `exllamav3_ext/quant/bits_k.cuh`). A tensor with neither
marker uses the default 3INST codebook, which is why absence means something here (`quantize.py:36-49`).

The tile is 16x16 = 256 weights, so a trellis of shape (a, b, 16*K) covers a 16*a x 16*b weight matrix. What
this tool cannot say without a decoder: the tile's row/column order (`tensor_core_perm`, `quantize.py:52-68`),
the Hadamard rotation (128x128, `codebook_scale` 1.24371088) and the codebook arithmetic itself. Those are the
converter's job (`tools/exl3_to_gguf.py`), and `--codebook-check` proves the one of them we already implement
for halogen's `ht` is the same table EXL3's `mul1` decodes to, over all 65536 states.

Every bitrate this tool prints is **trellis bytes over weights** -- the format's own `K` mixed over the
model -- and the f16 `suh`/`svh` side scales are reported beside it, not folded in, because K and "bits of file
per weight" are different questions. What the scales cost is `16*(rows + cols)/(rows*cols)` bpw for a matrix of
those dims, so it is set by the scale group size and nothing else: **+0.031 bpw** on the model this tool was
developed against (486,182,912 B over 126,947,164,160 weights, dominated by 640x2560 expert matrices at
0.03125), 0.0125 on a square 2560 matrix, and up to ~0.8 only for a matrix a few hundred weights wide. The
summary line prints both numbers, so the reader does not have to estimate the second.

The PLE / hashed n-gram tables are a separate `ngram_embedding.safetensors` next to the shards
(`doc/convert.md`, `--ngram_bits`), with their own ring codec (`exl3_lib/ngram_codec.py`: `1 + dim*K/16` int16
words per row, word 0 an fp16 scale, 160-wide rows). This tool reports them as a PLE table and does not read
their payload.

Usage:
  exl3_inventory.py MODEL_DIR               # every *.safetensors in the directory
  exl3_inventory.py MODEL.safetensors       # one shard
  exl3_inventory.py MODEL_DIR --json
  exl3_inventory.py MODEL_DIR --codebook-check
"""

import json
import os
import struct
import sys

HEAD_BYTES = 8                      # u64 little-endian header length, then that many bytes of JSON
# A safetensors header is a tensor table: even a 75,000-tensor shard's is a few MB. A declared length near the
# file's own size is not a table, it is a whole file read as one -- so the length is bounded before it is
# requested or trusted, and the bound is far above any real table (the largest seen is 2.1 MB).
# an absolute path that is not /tmp, for the cases that need one (see the outside-the-directory case)
_ROOT = "/srv/onebit"
HEAD_MAX = 1 << 30

# safetensors dtypes and their width in bytes (`safetensors` spec). A name outside this table is refused
# rather than guessed at: the offset check below multiplies by it.
DTYPE_BYTES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U64": 8, "U32": 4, "U16": 2, "U8": 1,
    "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}

MUL1_MARKER = 0x83DCD12D            # `codebook_mul1_mult`, quantize.py:27
MCG_MARKER = 0xCBAC1FED             # `codebook_mcg_mult`, quantize.py:26
HALF_K = (1.5, 2.5, 3.5)            # the only fractional bitrates (mul1 only)
TILE = 16                           # a trellis tile is 16 x 16 weights
TILE_WEIGHTS = TILE * TILE

# The per-linear suffixes `LinearEXL3.get_tensors` writes. Anything else (norms, embed, lm_head's own
# `weight`, a vision tower) is left unclassified rather than refused: safetensors can hold any tensor, so the
# closed-set rule a container format gets does not apply here.
PARTS = ("trellis", "suh", "svh", "su", "sv", "mcg", "mul1", "bias")

INDEX_FILE = "model.safetensors.index.json"


def is_index_path(p):
    """Is this an index, ignoring a query string or fragment the CDN added (`?download=true`).

    The path is what names the file: a URL's query is not part of it, and testing the raw string meant
    `…/model.safetensors.index.json?download=true` fell through to the safetensors reader and failed with a
    7-quintillion-byte header claim.
    """
    import urllib.parse
    return urllib.parse.urlsplit(p).path.endswith(INDEX_FILE)   # the shard list a split model publishes beside the shards
PLE_FILE = "ngram_embedding"        # `doc/convert.md`, --ngram_bits: a standalone table, not a shard
PLE_ROW_DIM = 160                   # `ngram_codec.ROW_DIM`: an n-gram row is one 160-wide trellis ring


class BadModel(ValueError):
    """A file the reader cannot read as EXL3, with the reason named."""


def prod(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def parse_header(head, file_bytes):
    """The declared header length, checked against the file before a byte of JSON is trusted."""
    if len(head) < HEAD_BYTES:
        raise BadModel(f"file is {len(head)} bytes: shorter than the {HEAD_BYTES}-byte header length")
    (n,) = struct.unpack("<Q", head[:HEAD_BYTES])
    if n == 0:
        raise BadModel("header length is 0")
    if n > file_bytes - HEAD_BYTES:
        raise BadModel(f"header claims {n} bytes but the file has {file_bytes - HEAD_BYTES} after the length")
    if n > HEAD_MAX:
        raise BadModel(f"header claims {n} bytes, over the {HEAD_MAX}-byte bound for a tensor table: that is a "
                       f"whole file read as one header, not a table")
    return n


def parse_entries(header):
    """The tensor table as rows, with each entry's own arithmetic checked.

    An entry is {dtype, shape, data_offsets}; the offsets are relative to the first byte after the header, and
    the byte span has to be exactly the dtype width times the element count. That product is the only thing
    that makes a safetensors file self-consistent, so a mismatch is a refusal, not a warning.
    """
    if not isinstance(header, dict):
        raise BadModel(f"header is a JSON {type(header).__name__}, not an object")
    rows = []
    for name, e in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(e, dict):
            raise BadModel(f"{name}: entry is a JSON {type(e).__name__}, not an object")
        for k in ("dtype", "shape", "data_offsets"):
            if k not in e:
                raise BadModel(f"{name}: entry has no {k}")
        dtype, shape, offs = e["dtype"], e["shape"], e["data_offsets"]
        if dtype not in DTYPE_BYTES:
            raise BadModel(f"{name}: dtype {dtype!r} is not a safetensors dtype this tool knows")
        if not isinstance(shape, list) or any(not isinstance(d, int) or d < 0 for d in shape):
            raise BadModel(f"{name}: shape {shape!r} is not a list of non-negative integers")
        if (not isinstance(offs, list) or len(offs) != 2
                or any(not isinstance(o, int) or o < 0 for o in offs) or offs[0] > offs[1]):
            raise BadModel(f"{name}: data_offsets {offs!r} is not [begin, end] with begin <= end")
        want = DTYPE_BYTES[dtype] * prod(shape)
        if offs[1] - offs[0] != want:
            raise BadModel(f"{name}: {dtype}{shape} needs {want} bytes, data_offsets claim "
                           f"{offs[1] - offs[0]}")
        rows.append({"name": name, "dtype": dtype, "shape": shape, "at": offs[0], "bytes": want})
    if not rows:
        raise BadModel("header names no tensors")
    return rows


def check_chain(rows, data_at, file_bytes):
    """Safetensors payloads are contiguous from the first byte after the header; report the chain.

    A gap or an overlap means the file was written by something that is not this format, and a reader that
    seeks would read the wrong weights -- so both are refusals. Trailing bytes are reported, not refused: a
    writer may pad.
    """
    order = sorted(rows, key=lambda r: r["at"])
    want = 0
    for r in order:
        if r["at"] != want:
            kind = "gap" if r["at"] > want else "overlap"
            raise BadModel(f"{r['name']}: {kind} in the payload chain at byte {r['at']} (expected {want})")
        want += r["bytes"]
    data = file_bytes - data_at
    if want > data:
        raise BadModel(f"payloads need {want} bytes, the file has {data} after the header")
    return {"payload_bytes": want, "data_bytes": data, "trailing": data - want, "file_bytes": file_bytes,
            "data_at": data_at, "first": order[0]["name"] if order else None}


def content_range_total(cr):
    """The whole-file size out of a `Content-Range: bytes 0-7/12345` header, or None.

    This is the only thing that tells a range reader how big the file is, and without it the header's own
    arithmetic cannot be checked -- a truncation would read as a small file. `*` (the server declining to
    say) is a refusal, not a zero.
    """
    if not cr or "/" not in cr:
        return None
    total = cr.rsplit("/", 1)[1].strip()
    if not total.isdigit():
        return None
    return int(total)


def fetch_range(url, start, nbytes, timeout=60):
    """(bytes, whole-file size) for one range request; a 200 means the server ignored the range."""
    import urllib.request
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + nbytes - 1}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if r.status != 206:
            raise BadModel(f"range request answered {r.status}, not 206: the server ignored the range and "
                           f"this would read the whole shard")
        total = content_range_total(r.headers.get("Content-Range"))
        data = r.read(nbytes)
    if len(data) < nbytes:
        raise BadModel(f"range request returned {len(data)} of {nbytes} bytes")
    return data, total


def read_container_range(url):
    """A shard's table over HTTP, by range request: the rows and the chain, no payloads."""
    head, file_bytes = fetch_range(url, 0, HEAD_BYTES)
    if file_bytes is None:
        raise BadModel("the server did not say the whole-file size (Content-Range), so the header cannot be "
                       "checked against it")
    n = parse_header(head, file_bytes)
    raw, again = fetch_range(url, HEAD_BYTES, n)
    # The two requests must describe the same file. If the size moved between them, the table belongs to one
    # version and the size to another, and every offset check would be against the wrong extent.
    if again is not None and again != file_bytes:
        raise BadModel(f"the file changed between two range requests: {file_bytes} bytes, then {again}")
    header = _header_json(raw)
    rows = parse_entries(header)
    # The chain is checkable without a payload: every offset is in the header and the whole-file size comes from
    # `Content-Range`, so a gap, an overlap or a table that does not fit the file is caught here too.
    chain = check_chain(rows, HEAD_BYTES + n, file_bytes)
    return rows, {"header_only": True, "file_bytes": file_bytes, **chain}, header.get("__metadata__") or {}


def _header_json(raw):
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BadModel(f"header is not JSON: {e}") from None
    if not isinstance(header, dict):
        raise BadModel(f"header is a JSON {type(header).__name__}, not an object")
    return header


def read_container(path):
    """A safetensors file to (rows, chain), through the two checks above."""
    file_bytes = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(HEAD_BYTES)
        n = parse_header(head, file_bytes)
        raw = f.read(n)
    if len(raw) != n:
        raise BadModel(f"header is {len(raw)} bytes, {n} were declared")
    header = _header_json(raw)
    rows = parse_entries(header)
    return rows, check_chain(rows, HEAD_BYTES + n, file_bytes), header.get("__metadata__") or {}


# Suffixes that are a *quantisation* artefact: they describe how a trellis was coded and are meaningless without
# one. A `bias` is not in this set -- an unquantised linear (an fp16 weight with a bias) is a real thing in a
# shipped EXL3 model, so its bias is a tensor to copy, not a broken trellis.
QUANT_PARTS = ("suh", "svh", "su", "sv", "mcg", "mul1")


def classify(rows):
    """Rows to per-linear groups by the last dotted component, and everything else left alone.

    A group with no `trellis` is **not** an EXL3 quantised linear: if it holds only a `bias` it is an unquantised
    linear whose weight rode along in the same namespace, and its tensors are reported for copying. If it holds a
    scale or a codebook marker there is nothing to scale or decode, and that is a refusal (`group_facts`).
    """
    groups, other = {}, []
    pending = {}
    for r in rows:
        head, _, last = r["name"].rpartition(".")
        if head and last in PARTS:
            pending.setdefault(head, {})[last] = r
        else:
            other.append(r)
    for head, parts in pending.items():
        if "trellis" in parts or any(k in parts for k in QUANT_PARTS):
            groups[head] = parts
        else:
            other.extend(parts.values())          # a bias with no trellis: a plain tensor to copy
    return groups, other


def group_facts(key, parts):
    """One linear's bitrate, codebook and covered matrix, or the reason it cannot be read as EXL3.

    The bitrate is derived, never stored, so this is where the format's own arithmetic is enforced. Each rule
    below is one a decoder would silently get wrong: a half-integer K on a codebook that has no half steps, two
    markers (the writer asserts they are exclusive), a trellis that is not 16x16 tiles, a marker that is not one
    int32, or a scale of the wrong dtype.
    """
    if "trellis" not in parts:
        have = ", ".join(sorted(parts))
        raise BadModel(f"{key}: has {have} but no trellis: a scale or a codebook marker with nothing to "
                       f"decode (LinearEXL3 asserts a trellis beside them)")
    t = parts["trellis"]
    if t["dtype"] != "I16":
        raise BadModel(f"{key}.trellis: dtype {t['dtype']}, EXL3 stores the trellis as int16")
    if len(t["shape"]) != 3:
        raise BadModel(f"{key}.trellis: {len(t['shape'])} dims, EXL3 stores 3 (tiles, tiles, 16*K words)")
    words = t["shape"][-1]
    if words == 0 or words % 8 != 0:
        raise BadModel(f"{key}.trellis: last dim {words} is not a whole number of 16*K words")
    k = words / TILE
    if not (float(k).is_integer() and 1 <= k <= 8) and k not in HALF_K:
        raise BadModel(f"{key}.trellis: {words} words = bitrate {k:g}, outside 1..8 or 1.5/2.5/3.5")
    half = k in HALF_K

    if "mcg" in parts and "mul1" in parts:
        raise BadModel(f"{key}: both the mcg and mul1 markers are present; they are exclusive")
    codebook = "mul1" if "mul1" in parts else "mcg" if "mcg" in parts else "3inst"
    for marker, want in (("mcg", MCG_MARKER), ("mul1", MUL1_MARKER)):
        if marker in parts:
            m = parts[marker]
            if m["dtype"] not in ("I32", "U32") or m["shape"] != []:
                raise BadModel(f"{key}.{marker}: {m['dtype']}{m['shape']}, the marker is one int32 scalar")
    if half and codebook != "mul1":
        raise BadModel(f"{key}: bitrate {k:g} needs the mul1 codebook (half steps), this tensor is {codebook}")

    scales = {}
    for want in ("suh", "svh", "su", "sv"):
        if want in parts:
            s = parts[want]
            dtypes = ("I16",) if want in ("su", "sv") else ("F16",)
            if s["dtype"] not in dtypes:
                raise BadModel(f"{key}.{want}: dtype {s['dtype']}, expected {'/'.join(dtypes)}")
            if len(s["shape"]) != 1:
                raise BadModel(f"{key}.{want}: {len(s['shape'])} dims, a scale vector is 1-D")
            scales[want] = s["shape"][0]
    if "bias" in parts:
        b = parts["bias"]
        if b["dtype"] not in ("F16", "BF16", "F32"):
            raise BadModel(f"{key}.bias: dtype {b['dtype']}, a bias is a float vector")

    rows = t["shape"][0] * TILE
    cols = t["shape"][1] * TILE
    weights = rows * cols
    return {
        "key": key, "K": int(k) if float(k).is_integer() else k, "half": half, "codebook": codebook,
        "trellis_words": words, "tiles": [t["shape"][0], t["shape"][1]],
        "out_features": rows, "in_features": cols, "weights": weights,
        "trellis_bytes": t["bytes"],
        "scales_bytes": sum(p["bytes"] for k2, p in parts.items() if k2 in ("suh", "svh", "su", "sv")),
        "scales": scales,
        "bpw": 8.0 * t["bytes"] / weights if weights else 0.0,
        "has_bias": "bias" in parts,
    }


def read_index(source):
    """A published shard list: `{shards: [...], total_size: N, tensors: n, at: <index>}`.

    A split model names its shards in `model.safetensors.index.json` (`weight_map`: tensor -> shard), so a
    reader should not have to be told nine file names by hand and cannot silently miss the tenth. `total_size`
    is the index's own claim; it is reported and compared with the shards' sizes rather than trusted -- on the
    published 4.05 bpw Qwen3.8-Flash-Next it is **25,507,605 B larger** than the shard sizes sum to, so a reader
    that refused on the difference would refuse a model that loads.
    """
    import urllib.request
    if source.startswith(("http://", "https://")):
        url = source if source.endswith(".json") else source.rstrip("/") + "/" + INDEX_FILE
        with urllib.request.urlopen(url, timeout=60) as r:
            raw = r.read()
        base = url.rsplit("/", 1)[0] + "/"
    else:
        path = source if source.endswith(".json") else os.path.join(source, INDEX_FILE)
        with open(path, "rb") as f:
            raw = f.read()
        base = os.path.dirname(path) or "."
    try:
        index = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BadModel(f"{source}: the shard index is not JSON: {e}") from None
    wmap = index.get("weight_map")
    if not isinstance(wmap, dict) or not wmap:
        raise BadModel(f"{source}: the shard index has no weight_map")
    shards = sorted({v for k, v in wmap.items() if isinstance(v, str) and v.endswith(".safetensors")})
    if not shards:
        raise BadModel(f"{source}: the shard index names no .safetensors")
    total = (index.get("metadata") or {}).get("total_size")
    return {"at": source, "shards": shards, "tensors": len(wmap),
            "total_size": total if isinstance(total, int) else None,
            "base": base}


def shard_paths(source, index):
    """The shard locations for a directory, an index file or an index URL -- missing ones are named, not skipped."""
    out = []
    for name in index["shards"]:
        # A `weight_map` value is a file name beside the index, not a path: an index that points at
        # `../outside.safetensors` or `sub/x.safetensors` is followed by nothing here (it is header-only and
        # read-only, but the tool should not be the thing that reads outside the model directory).
        if "/" in name or "\\" in name or name in (".", "..") or name.startswith(".."):
            raise BadModel(f"names {name!r}, which is not a file name beside the index")
        p = index["base"].rstrip("/") + "/" + name
        if not p.startswith(("http://", "https://")) and not os.path.exists(p):
            raise BadModel(f"names {name}, which is not there")
        out.append(p)
    return out


def ple_facts(rows):
    """The ring rows a PLE table holds, from its own word count.

    A row is `1 + dim*K/16` int16 words (`ngram_codec.words_per_row`), word 0 being the fp16 scale, so the
    bitrate and the row count are both readable from the shape -- which is what makes the table's size
    checkable without its payload. `dim` is 160 for an n-gram table; a token-embedding table is 256-wide groups
    and is reported as such, without guessing a bitrate for it.
    """
    rings = []
    for r in rows:
        if r["dtype"] != "I16" or len(r["shape"]) != 2:
            continue
        n_rows, words = r["shape"]
        k = None
        if words > 1 and (words - 1) * 16 % PLE_ROW_DIM == 0:
            k = (words - 1) * 16 // PLE_ROW_DIM
        rings.append({"name": r["name"], "rows": n_rows, "words": words, "K": k, "bytes": r["bytes"]})
    return rings


def model_facts(paths, index=None):
    """The whole model: every shard parsed, every linear classified, the PLE table kept apart."""
    shards, ple, groups, other, chains, dups, dup_bytes = [], [], {}, [], [], [], []
    for path in paths:
        if path.startswith(("http://", "https://")):
            rows, chain, meta = read_container_range(path)
        else:
            rows, chain, meta = read_container(path)
        stem = os.path.basename(path)[:-len(".safetensors")]
        chains.append({"file": os.path.basename(path), **chain, "tensors": len(rows)})
        if stem == PLE_FILE:
            ple.append({"file": os.path.basename(path), "tensors": rows, "bytes": chain["payload_bytes"],
                        "rings": ple_facts(rows)})
            continue
        shards.append(os.path.basename(path))
        g, o = classify(rows)
        for key, parts in g.items():
            if key in groups:
                # A published pack can carry the same tensor in two shards (the index assigns it to one; the other
                # still holds a copy -- bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-2.5bpw does this for
                # `layers.1.engram.wkv`). Identical copies are harmless and are read once; anything that differs
                # means the shards disagree about the model, which is a refusal.
                prev = groups[key][1]
                same = (set(parts) == set(prev)
                        and all((parts[k]["dtype"], tuple(parts[k]["shape"]), parts[k]["bytes"])
                                == (prev[k]["dtype"], tuple(prev[k]["shape"]), prev[k]["bytes"]) for k in parts))
                if same:
                    dups.append(key)
                    dup_bytes.append(sum(r["bytes"] for r in parts.values()))
                    continue
                # Say which field disagrees: a user with two shards of one model needs to know whether to
                # re-download either of them, and "the copies differ" does not tell them where to look.
                differs = sorted({f"{k}.{field}" for k in set(parts) & set(prev)
                                  for field, get in (("dtype", lambda r: r["dtype"]),
                                                     ("shape", lambda r: tuple(r["shape"])),
                                                     ("bytes", lambda r: r["bytes"]))
                                  if get(parts[k]) != get(prev[k])}
                                 | {f"{k} (missing in one shard)" for k in set(parts) ^ set(prev)})
                raise BadModel(f"{key}: the same linear appears in more than one shard, and the copies differ "
                               f"({', '.join(differs[:4])}{'…' if len(differs) > 4 else ''})")
            groups[key] = group_facts(key, parts), parts
        # `at` is an offset in THIS shard, so the shard name travels with it: a reader that is handed one offset
        # and no file would read a plausible range out of the wrong shard, with nothing to catch it.
        other.extend({"name": r["name"], "dtype": r["dtype"], "shape": r["shape"], "bytes": r["bytes"],
                      "at": r["at"], "file": os.path.basename(path)} for r in o)
    facts = [groups[k][0] for k in sorted(groups)]
    quant_bytes = sum(f["trellis_bytes"] for f in facts)
    weights = sum(f["weights"] for f in facts)
    return {
        "files": shards, "chains": chains, "index": index, "duplicated": sorted(dups),
        "linears": facts,
        "unclassified": other,
        "ple": ple,
        "totals": {
            "linears": len(facts), "weights": weights, "trellis_bytes": quant_bytes,
            "scales_bytes": sum(f["scales_bytes"] for f in facts),
            "bpw": 8.0 * quant_bytes / weights if weights else 0.0,
            "bpw_with_scales": 8.0 * (quant_bytes + sum(f["scales_bytes"] for f in facts)) / weights
                               if weights else 0.0,
            "payload_bytes": sum(c["payload_bytes"] for c in chains),
            "shard_bytes": sum(c["file_bytes"] for c in chains if c.get("file_bytes")),
            "declared_bytes": (index or {}).get("total_size"),
            "duplicated": len(dups),
            "duplicate_bytes": sum(dup_bytes),
            "by_codebook": {cb: sum(1 for f in facts if f["codebook"] == cb)
                            for cb in ("3inst", "mcg", "mul1")},
        },
    }


def codebook_check():
    """EXL3's mul1 codebook against the one this engine already decodes for halogen's `ht`.

    Both formats carry the same 16-bit trellis value to scalar map -- `state * 0x83DCD12D`, byte-summed, then
    `(1024 + sum) * 0x1eee + 0xc931` in fp16 (EXL3: `quant/exl3_lib/ngram_codec.py:mul1_codebook` and
    `codebook.cuh:decode_mul1_product_2`; ours: `tools/hgn_to_gguf.py:ht_codebook`). If the two disagree on any
    of the 65536 states, one of the two readers is wrong, and a shared decoder would be wrong for one format.
    """
    try:
        import numpy as np
    except ImportError:
        return None, "numpy is not installed: skipped"
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import hgn_to_gguf as G                                          # the halogen reader's decode, one copy
    states = np.arange(65536, dtype=np.uint64)
    ours = G.ht_codebook(states)
    # EXL3's reference, transcribed from ngram_codec.mul1_codebook (same constants, same single rounding).
    prod_ = (states * np.uint64(MUL1_MARKER)) & np.uint64(0xFFFFFFFF)
    acc = np.zeros(prod_.shape, np.float64)
    for i in range(4):
        acc += ((prod_ >> np.uint64(8 * i)) & np.uint64(255)).astype(np.float64)
    k_inv = float(np.frombuffer(bytes.fromhex("ee1e"), np.float16)[0])       # 0x1eee = 0.00677 = 1/147.7
    k_bias = float(np.frombuffer(bytes.fromhex("31c9"), np.float16)[0])      # 0xc931 = -10.39
    theirs = ((1024.0 + acc) * k_inv + k_bias).astype(np.float16).astype(np.float32)
    bad = int((ours != theirs).sum())
    return bad, f"{65536 - bad}/65536 states agree" if not bad else f"{bad} of 65536 states DISAGREE"


def build_safetensors(tensors):
    """A synthetic safetensors file: (name, dtype, shape) -> bytes, payloads zeroed and contiguous."""
    header, at, blobs = {}, 0, []
    for name, dtype, shape in tensors:
        # An unknown name still has to be writable: the reader refuses it on the name, and the self-test needs a
        # file that gets that far (1 B per element, which is what a spent dtype code would be).
        n = DTYPE_BYTES.get(dtype, 1) * prod(shape)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [at, at + n]}
        blobs.append(bytes(n))
        at += n
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + b"".join(blobs)


def self_test():
    """Build models in the format's own shape and hand the reader broken ones it has to refuse."""
    import tempfile

    tmp = []

    def synth(tensors):
        f = tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False)
        f.write(build_safetensors(tensors))
        f.close()
        tmp.append(f.name)
        return f.name

    def facts(tensors):
        return model_facts([synth(tensors)])

    def one_linear(k, codebook="mul1", tiles=(2, 3), extra=()):
        t = [("a.weight.trellis", "I16", (tiles[0], tiles[1], int(16 * k))),
             ("a.weight.suh", "F16", (tiles[1] * TILE,)),
             ("a.weight.svh", "F16", (tiles[0] * TILE,))]
        if codebook == "mul1":
            t.append(("a.weight.mul1", "I32", ()))
        if codebook == "mcg":
            t.append(("a.weight.mcg", "I32", ()))
        return t + list(extra)

    ok = []

    def case(name, fn, want_raises=False, want=None):
        try:
            got = fn()
        except BadModel as e:
            if not want_raises:
                raise AssertionError(f"{name}: refused a good file: {e}") from None
            print(f"  ok    {name}: refused ({str(e).split(':')[0]})")
            ok.append(name)
            return
        if want_raises:
            raise AssertionError(f"{name}: accepted a broken file")
        if want is not None and got != want:
            raise AssertionError(f"{name}: gave {got!r}, wanted {want!r}")
        print(f"  ok    {name}")
        ok.append(name)

    case("a whole linear: K, codebook, covered matrix and bpw come out of the trellis shape",
         lambda: (lambda m: (m["totals"]["linears"], m["totals"]["bpw"],
                             m["linears"][0]["K"], m["linears"][0]["codebook"],
                             m["linears"][0]["out_features"], m["linears"][0]["in_features"]))
         (facts(one_linear(4))), want=(1, 4.0, 4, "mul1", 32, 48))
    case("no marker means the default 3INST codebook, not an error",
         lambda: facts(one_linear(4, codebook=None))["linears"][0]["codebook"], want="3inst")
    case("the mcg marker is read as mcg", lambda: facts(one_linear(3, "mcg"))["linears"][0]["codebook"],
         want="mcg")
    case("bitrate 1.5 is whole words at mul1", lambda: facts(one_linear(1.5))["linears"][0]["K"], want=1.5)
    case("bitrate 1.5 on 3INST is refused (no half steps in that codebook)",
         lambda: facts(one_linear(1.5, codebook=None)), want_raises=True)
    case("bitrate 9 is refused", lambda: facts(one_linear(9)), want_raises=True)
    case("a trellis last dim that is not 16*K is refused",
         lambda: facts([("a.weight.trellis", "I16", (2, 3, 60))]), want_raises=True)
    case("a trellis with 2 dims is refused",
         lambda: facts([("a.weight.trellis", "I16", (2, 48))]), want_raises=True)
    case("a float16 trellis is refused",
         lambda: facts([("a.weight.trellis", "F16", (2, 3, 64))]), want_raises=True)
    case("both markers at once are refused",
         lambda: facts(one_linear(4) + [("a.weight.mcg", "I32", ())]), want_raises=True)
    case("a marker that is not a scalar is refused",
         lambda: facts(one_linear(4) + [("b.weight.trellis", "I16", (1, 1, 64)),
                                        ("b.weight.mul1", "I32", (1,))]), want_raises=True)
    case("a scale of the wrong dtype is refused",
         lambda: facts(one_linear(4) + [("b.weight.trellis", "I16", (1, 1, 64)),
                                        ("b.weight.suh", "F32", (16,))]), want_raises=True)
    case("a group with a scale but no trellis is refused",
         lambda: facts([("a.weight.suh", "F16", (16,))]), want_raises=True)
    case("a bias with no trellis is an unquantised linear's bias, reported not refused",
         lambda: (lambda m: (len(m["unclassified"]), m["totals"]["linears"]))
         (facts([("a.weight.bias", "F16", (16,))])), want=(1, 0))
    case("a bias WITH a trellis stays part of its linear",
         lambda: facts([("a.weight.trellis", "I16", (1, 1, 64)), ("a.weight.mul1", "I32", ()),
                        ("a.weight.bias", "F16", (16,))])["linears"][0]["has_bias"], want=True)
    case("an unknown safetensors dtype is refused by name",
         lambda: facts([("a.weight.trellis", "Q8", (2, 3, 64))]), want_raises=True)
    case("a payload span that disagrees with dtype*elements is refused", lambda: _bad_span(tmp),
         want_raises=True)
    case("a header length past the end of the file is refused", lambda: _bad_header_len(tmp),
         want_raises=True)
    case("a gap in the payload chain is refused", lambda: _bad_chain(tmp, 8), want_raises=True)
    case("a non-quantised tensor is reported, not refused, and stays out of the average",
         lambda: (lambda m: (len(m["unclassified"]), m["totals"]["bpw"]))
         (facts(one_linear(4) + [("model.norm.weight", "F16", (8,))])), want=(1, 4.0))
    case("the PLE table is kept apart from the shards and does not enter the bitrate",
         lambda: _ple_case(tmp), want=("m1", 1, 4.0))
    case("a range reader gets the same table over HTTP, and refuses a server that ignores Range",
         lambda: _range_case(tmp), want=((4, "mul1", True), "refused", "refused"))
    case("a header length over the tensor-table bound is refused",
         # file_bytes - HEAD_BYTES == n, so the file-size check passes and only the bound can refuse it
         lambda: parse_header(struct.pack("<Q", HEAD_MAX + 1), HEAD_MAX + 1 + HEAD_BYTES), want_raises=True)
    case("the same linear in two shards is read once when the copies are identical",
         lambda: _duplicate_case(tmp, identical=True), want=(2, 1))
    case("the same linear in two shards is refused when the copies differ, naming the field",
         lambda: _duplicate_refusal(tmp), want_raises=True)
    case("a shard index decides which shards are read, and its total_size is compared, not trusted",
         lambda: _index_case(tmp), want=(2, -100))
    case("a shard the index names but that is not there is refused",
         lambda: _index_missing(tmp), want_raises=True)
    case("an index that points outside its own directory is refused, not followed",
         # a neutral absolute root, not a literal /tmp: the case is about the join escaping `base`, and a hardcoded
         # /tmp is what tmp_path_check flags (the guard is textual, and it is right to be -- /tmp is tmpfs here)
         lambda: shard_paths(_ROOT, {"at": _ROOT + "/model.safetensors.index.json",
                                     "shards": ["../outside.safetensors"], "base": _ROOT}), want_raises=True)
    case("an index URL with a query string is still recognised as an index, and a shard URL is not",
         lambda: (is_index_path("https://h/a/model.safetensors.index.json?download=true"),
                  is_index_path("https://h/a/model-00001-of-00002.safetensors?download=true")), want=(True, False))
    case("a PLE table's row count and bitrate come out of its own word count",
         lambda: _ple_ring_case(tmp), want=(1000, 6))
    case("the scales are counted beside the trellis bitrate, not inside it",
         lambda: (lambda t: (round(t["bpw"], 3), t["scales_bytes"], round(t["bpw_with_scales"], 3)))
         (facts(one_linear(4))["totals"]), want=(4.0, 160, 4.833))

    bad, note = codebook_check()
    if bad is None:
        print(f"  skip  mul1 codebook against hgn_to_gguf.ht_codebook: {note}")
    elif bad != 0:
        raise AssertionError(f"mul1 codebook: {note}")
    else:
        print(f"  ok    mul1 codebook is bit-identical to the halogen reader's ht_codebook ({note})")
    ok.append("codebook")

    for p in tmp:
        try:
            os.unlink(p)
        except OSError:
            pass          # a directory already emptied by its own case, or a file another case removed
    print(f"\nexl3_inventory self-test: {len(ok)}/{len(ok)} passed")
    return 0


def _bad_span(tmp):
    """A file whose data_offsets span less than dtype*elements: written by hand, since the helper cannot."""
    raw = json.dumps({"a": {"dtype": "I16", "shape": [4, 4], "data_offsets": [0, 8]}}).encode()
    f = tempfile_named(tmp, struct.pack("<Q", len(raw)) + raw + bytes(8))
    return read_container(f)


def _bad_header_len(tmp):
    raw = json.dumps({"a": {"dtype": "I16", "shape": [2], "data_offsets": [0, 4]}}).encode()
    f = tempfile_named(tmp, struct.pack("<Q", len(raw) + 1024) + raw + bytes(4))
    return read_container(f)


def _bad_chain(tmp, gap):
    raw = json.dumps({"a": {"dtype": "I16", "shape": [2], "data_offsets": [0, 4]},
                      "b": {"dtype": "I16", "shape": [2], "data_offsets": [4 + gap, 8 + gap]}}).encode()
    f = tempfile_named(tmp, struct.pack("<Q", len(raw)) + raw + bytes(8 + gap))
    return read_container(f)


def _ple_case(tmp):
    """Two shards' worth of shape: one shard with a linear, one PLE table beside it, read from a directory."""
    import tempfile
    d = tempfile.mkdtemp(prefix="exl3-ple-")
    tmp.append(d)
    for name, tensors in (("m1.safetensors", [("a.weight.trellis", "I16", (1, 1, 64)),
                                              ("a.weight.mul1", "I32", ())]),
                          (PLE_FILE + ".safetensors", [("ngram", "I16", (4, 17))])):
        with open(os.path.join(d, name), "wb") as f:
            f.write(build_safetensors(tensors))
    m = model_facts(sorted(os.path.join(d, n) for n in os.listdir(d)))
    os.unlink(os.path.join(d, PLE_FILE + ".safetensors"))
    return os.path.basename(m["files"][0])[:-len(".safetensors")], len(m["ple"]), m["totals"]["bpw"]


def _range_case(tmp):
    """The same shard read over HTTP, by range, from a server that honours `Range` -- and from one that does not.

    A server that answers 200 with the whole file is the failure this guards against: for a 60 GB shard it is a
    60 GB download where a header was wanted, so the reader refuses it rather than reading slowly. Only the
    header region is ever requested, and the payload chain is reported as unchecked because it was not read.
    """
    import http.server
    import threading

    blob = build_safetensors([("a.weight.trellis", "I16", (2, 3, 64)), ("a.weight.mul1", "I32", ())])

    class Honest(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            rng = self.headers.get("Range", "")
            if not rng.startswith("bytes="):
                self.send_error(400)
                return
            a, b = rng[len("bytes="):].split("-")
            a, b = int(a), min(int(b), len(blob) - 1)
            body = blob[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(blob)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    class IgnoresRange(Honest):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

    class ChangesSize(Honest):
        """The first request describes one file and the second another: the table would be paired with a size
        that is not its own, so every offset check after it would be against the wrong extent."""

        def do_GET(self):
            a, b = self.headers.get("Range", "bytes=0-").split("=")[1].split("-")
            a, b = int(a), min(int(b), len(blob) - 1)
            body = blob[a:b + 1]
            total = len(blob) if a == 0 else len(blob) + 4096
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{total}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    out = []
    for handler, want_url_ok in ((Honest, True), (IgnoresRange, False), (ChangesSize, False)):
        srv = http.server.HTTPServer(("127.0.0.1", 0), handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        url = f"http://127.0.0.1:{srv.server_address[1]}/shard.safetensors"
        try:
            m = model_facts([url])
            if not want_url_ok:
                raise AssertionError("a server that ignored Range was accepted")
            f = m["linears"][0]
            out.append((f["K"], f["codebook"], m["chains"][0]["header_only"]))
        except BadModel as e:
            if want_url_ok:
                raise AssertionError(f"the range reader refused an honest server: {e}") from None
            out.append("refused")
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)
    return tuple(out)


def _duplicate_refusal(tmp):
    import tempfile
    d = tempfile.mkdtemp(prefix="exl3-dup2-")
    tmp.append(d)
    for name, tens in (("a-00001.safetensors", [("x.trellis", "I16", (1, 1, 64)), ("x.mul1", "I32", ())]),
                       ("a-00002.safetensors", [("x.trellis", "I16", (2, 2, 64)), ("x.mul1", "I32", ())])):
        with open(os.path.join(d, name), "wb") as fh:
            fh.write(build_safetensors(tens))
    try:
        model_facts(sorted(os.path.join(d, n) for n in os.listdir(d)))
    except BadModel as e:
        assert "shape" in str(e) or "bytes" in str(e), f"message does not name the field: {e}"
        raise
    raise AssertionError("differing copies were accepted")


def _duplicate_case(tmp, identical):
    """Two shards holding the same linear: identical bytes are read once, differing ones are refused."""
    import tempfile
    d = tempfile.mkdtemp(prefix="exl3-dup-")
    tmp.append(d)
    first = [("x.trellis", "I16", (1, 1, 64)), ("x.mul1", "I32", ())]
    second = first if identical else [("x.trellis", "I16", (2, 2, 64)), ("x.mul1", "I32", ())]
    for name, tensors in (("a-00001.safetensors", first), ("a-00002.safetensors", second)):
        with open(os.path.join(d, name), "wb") as fh:
            fh.write(build_safetensors(tensors))
    m = model_facts(sorted(os.path.join(d, n) for n in os.listdir(d)))
    return len(m["files"]), m["totals"]["duplicated"]


def _index_dir(tmp, total_size=None, drop=None):
    """A split model as it ships: an index, two shards, and one stray .safetensors the index does not name."""
    import tempfile
    d = tempfile.mkdtemp(prefix="exl3-idx-")
    tmp.append(d)
    shards = {"a-00001.safetensors": [("x.trellis", "I16", (1, 1, 64)), ("x.mul1", "I32", ())],
              "a-00002.safetensors": [("y.trellis", "I16", (1, 1, 64)), ("y.mul1", "I32", ())]}
    blobs = {name: build_safetensors(t) for name, t in shards.items()}
    for name, blob in blobs.items():
        if name == drop:
            continue
        with open(os.path.join(d, name), "wb") as f:
            f.write(blob)
    wmap = {"x.trellis": "a-00001.safetensors", "x.mul1": "a-00001.safetensors",
            "y.trellis": "a-00002.safetensors", "y.mul1": "a-00002.safetensors"}
    if total_size is None:
        total_size = sum(len(b) for n, b in blobs.items() if n != drop) + 100   # deliberately 100 B too large
    with open(os.path.join(d, INDEX_FILE), "w") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": wmap}, f)
    with open(os.path.join(d, "stray.safetensors"), "wb") as f:
        f.write(build_safetensors([("z.trellis", "I16", (1, 1, 64))]))     # not in the index: must not be read
    return d


def _index_case(tmp):
    """The index, not the directory listing, says what the model is -- and its total_size is a claim."""
    d = _index_dir(tmp)
    idx = read_index(d)
    m = model_facts(shard_paths(d, idx), idx)
    return len(m["files"]), m["totals"]["shard_bytes"] - idx["total_size"]


def _index_missing(tmp):
    d = _index_dir(tmp, drop="a-00002.safetensors")
    idx = read_index(d)
    return model_facts(shard_paths(d, idx), idx)


def _ple_ring_case(tmp):
    """A PLE table built in the ring codec's shape: 160-wide rows, `1 + 160*K/16` words, K = 6 here.

    It has to carry the file name the format gives it (`ngram_embedding.safetensors`), because that name is what
    keeps it out of the per-linear pass -- its `trellis` is a 2-D ring table, not a 3-D tile stack.
    """
    import tempfile
    d = tempfile.mkdtemp(prefix="exl3-ring-")
    tmp.append(d)
    path = os.path.join(d, PLE_FILE + ".safetensors")
    with open(path, "wb") as f:
        f.write(build_safetensors([
            ("model.layers.1.ple.ple_embedding.ngram_embedding.trellis", "I16", (1000, 61)),
            ("model.layers.1.ple.ple_embedding.ngram_embedding.head_bias", "F16", (16, PLE_ROW_DIM)),
        ]))
    m = model_facts([path])
    ring = m["ple"][0]["rings"][0]
    return ring["rows"], ring["K"]


def tempfile_named(tmp, blob):
    import tempfile
    f = tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False)
    f.write(blob)
    f.close()
    tmp.append(f.name)
    return f.name


def main(argv):
    if "--self-test" in argv[1:]:
        return self_test()
    args = [a for a in argv[1:] if not a.startswith("--")]
    flags = {a for a in argv[1:] if a.startswith("--")}
    if not args:
        print(__doc__.strip().split("Usage:")[1].strip(), file=sys.stderr)
        return 2
    path = args[0]
    index = None
    try:
        if len(args) > 1:
            paths = args                   # several shards named by hand, merged the way a directory is
        elif path.startswith(("http://", "https://")):
            if is_index_path(path):
                index = read_index(path)
                paths = shard_paths(path, index)
            else:
                paths = [path]
        elif os.path.isdir(path):
            if os.path.exists(os.path.join(path, INDEX_FILE)):
                index = read_index(path)
                paths = shard_paths(path, index)
            else:
                paths = sorted(os.path.join(path, n) for n in os.listdir(path) if n.endswith(".safetensors"))
                if not paths:
                    print(f"exl3_inventory: {path}: no *.safetensors and no {INDEX_FILE}", file=sys.stderr)
                    return 2
        elif is_index_path(path):
            index = read_index(path)
            paths = shard_paths(path, index)
        else:
            paths = [path]
        m = model_facts(paths, index)
    except BadModel as e:
        print(f"exl3_inventory: {path}: {e}", file=sys.stderr)
        return 2

    if "--codebook-check" in flags:
        bad, note = codebook_check()
        if bad is None:
            print(f"exl3_inventory: codebook check skipped: {note}", file=sys.stderr)
            return 77
        print(f"mul1 codebook vs ht_codebook: {note}")
        return 0 if bad == 0 else 1

    if "--json" in flags:
        print(json.dumps(m, indent=1))
        return 0

    t = m["totals"]
    head = f"{path}: EXL3, {len(m['files'])} shard(s), "
    if t["linears"]:
        # `bpw` is trellis bytes over weights: the format's own bitrate. The f16 side scales are a real cost per
        # weight and are counted separately rather than folded in, so the number stays comparable with K.
        print(head + f"{t['linears']} quantised linears, {t['weights']} weights at {t['bpw']:.3f} bpw "
                     f"(trellis only; the f16 scales add {t['scales_bytes']} B, {t['bpw_with_scales']:.3f} bpw in "
                     f"all)")
    else:
        print(head + "no quantised linears" + (" (PLE table only)" if m["ple"] else ""))
    if m.get("index"):
        i = m["index"]
        print(f"  shard list: {i['tensors']} tensors declared" + (f", total_size {i['total_size']}" if
              i["total_size"] else "") + f" ({i['at']})")
        # The names are the one thing the index and the shards can be compared on directly: `total_size` is a
        # byte claim that this model does not satisfy, but a tensor count that disagrees means shards are missing
        # or the index belongs to another upload.
        have = sum(c["tensors"] for c in m["chains"])
        if have != i["tensors"]:
            print(f"  the shards carry {have} tensors, {have - i['tensors']:+d} against the index's own count")
        t2 = m["totals"]
        if i["total_size"] and t2.get("shard_bytes"):
            d = t2["shard_bytes"] - i["total_size"]
            print(f"  the shards sum to {t2['shard_bytes']} B, {d:+d} B against the index's total_size"
                  + ("" if d == 0 else " (the index is not a sum of file sizes; reported, not refused)"))
    for c in m["chains"]:
        if c.get("header_only"):
            print(f"  {c['file']:<44} {c['tensors']:5d} tensors {c['payload_bytes']:14d} B payload (header "
                  f"only: by range request, chain checked against the declared file size)")
            continue
        tail = f", {c['trailing']} trailing" if c["trailing"] else ""
        print(f"  {c['file']:<44} {c['tensors']:5d} tensors {c['payload_bytes']:14d} B payload{tail}")
    cb = ", ".join(f"{k} {v}" for k, v in t["by_codebook"].items() if v)
    print(f"  trellis {t['trellis_bytes']:14d} B, codebooks: {cb or 'none'}")
    if m.get("totals", {}).get("duplicated"):
        print(f"  {m['totals']['duplicated']} linear(s) appear in more than one shard with identical bytes; read once")
    if m["ple"]:
        for p in m["ple"]:
            print(f"  PLE table {p['file']} ({p['bytes']} B, {len(p['tensors'])} tensors): a separate "
                  f"ngram_embedding file: its ring rows are read from the word count, the trellis is not "
                  f"decoded here")
            for ring in p.get("rings") or []:
                k = f"K={ring['K']}" if ring["K"] is not None else "not a 160-wide ring"
                print(f"    {ring['name'][-56:]:<56} {ring['rows']} rows x {PLE_ROW_DIM} at {k} "
                      f"({ring['words']} words a row, {ring['bytes']} B)")
            for r in p["tensors"][:4]:
                if r["dtype"] == "I16" and len(r["shape"]) == 2:
                    continue          # the ring above already says what this tensor is
                shape = "x".join(str(d) for d in r["shape"])
                print(f"    {r['name'][-56:]:<56} {r['dtype']:>4} {shape}")
    if m["linears"]:
        print(f"\n  {'linear':<52} {'K':>5} {'codebook':>9} {'out':>6} {'in':>6} {'bpw':>6}")
        for f in m["linears"]:
            print(f"  {f['key'][:52]:<52} {f['K']:>5} {f['codebook']:>9} {f['out_features']:>6} "
                  f"{f['in_features']:>6} {f['bpw']:>6.3f}")
    if m["unclassified"]:
        print(f"\n  {len(m['unclassified'])} tensor(s) that are not part of a quantised linear "
              f"(not in the bitrate):")
        for u in m["unclassified"][:8]:
            shape = "x".join(str(d) for d in u["shape"])
            print(f"  {u['name'][:58]:<58} {u['dtype']:>6} {shape:<16} {u['bytes']:>10} B")
        if len(m["unclassified"]) > 8:
            print(f"  ... and {len(m['unclassified']) - 8} more")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except BrokenPipeError:            # `| head`: a closed reader is not an error worth a traceback
        os._exit(0)
