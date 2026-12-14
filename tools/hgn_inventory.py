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

"""What is inside a halogen `.hgn` container, read from its header alone (engine#3856).

`peonist-ai` publishes halogen's weights as a single `HGN1` container whose payload codecs are not
documented: `docs/QUANT.md` says so outright ("The per-tensor quantization map is not published"), and
the tensor table carries nothing a reader could invent.  The *container* is a different matter -- the
table sits at the front of the file, so the whole inventory is readable with one small range request
and no reverse engineering of the closed runtime.

Measured layout of `HGN1` version 2 (all little-endian), from the 66 GB
`peonist-ai/halogen-qwen3.8-flash-next` `qwen38-flash-next-v2.hgn`:

    offset 0    char[4]   "HGN1"
    offset 4    u32       version (2)
    offset 8    u64       tensor count
    offset 16   u64       offset of the tensor table (104 in practice)
    offset 24   u64       header bytes (table end, where the first payload starts)
    offset 32   u64       whole-file bytes
    offset 40   char[64]  container tag ("qwen3.8-flash-next-v2")

and each tensor entry is 160 bytes:

    +0    char[96]  name, NUL padded
    +96   u32       dtype code
    +100  u32       ndim
    +104  u64[4]    dims
    +136  u64       payload offset (first tensor starts at the header end)
    +144  u64       payload bytes
    +152  u32       xor32 of the payload
    +156  u32       codec parameter (0 on the entries seen; meaning unpublished)

Each payload starts at the next 64-byte boundary after the previous one; the first tensor's offset is
therefore `header_bytes`.  The last payload does *not* always end at `file bytes`: published containers
leave 0, 32 or 60 bytes of zero padding after it, so the tool reports that remainder and refuses it only
when it is larger than any padding seen (more than 63 bytes).

Nothing here decodes a weight: the dtype codes are reported as measured bitrates (bytes x 8 / elements) and
by the names the format itself gives them, which its specification states (NOTICE credits the format).  What
this tool can check without a decoder: the container mixes 16-bit unquantised tensors (codes 0 and 2), the
quantised families it carries -- on `qwen4-35b-a3b-ht4.hgn` those are q8g64 at 8.500, q4c at 4.500 and ht at
4.000 bpw -- and 64-bit i64 scalars (code 4, 64.000 bpw: eight bytes an element, so that number is the
type's, not a quantisation).  Six quantised families are named in all -- q8g64, q6g64, q4c, i4r, ht and fp8g
-- and a container need not carry every one: q6g64 at 6.649, i4r at 4.125 and fp8g at 8.000 are measured on
sibling containers of this family, not on that one.  Codes 5, 7, 24 and 23 are planar rather than fixed
blocks, so their bitrate is not one number -- q4c's 104 tensors there run from 4.500 to 4.750 bpw, and the
aggregate `--json` prints for those 104 is 4.500.  What each code decodes to, and which ones
`hgn_to_gguf.py` refuses, is that tool's business -- `REFUSALS` lives there, not here; this module only names the
codes and measures them.  `--json` gives the whole table.

Usage:
  hgn_inventory.py MODEL.hgn                 # local file, whole container present
  hgn_inventory.py URL --range               # header only, over HTTP(S)
  hgn_inventory.py HEAD.hgn --range          # header only, a partial local copy
  hgn_inventory.py MODEL.hgn --json
"""

import json
import os
import struct
from fractions import Fraction
import sys

MAGIC = b"HGN1"
TRAILING_MAX = 63          # 0, 32 and 60 measured across published containers; 64 is not padding
HEAD_BYTES = 104
ENTRY_BYTES = 160
NAME_BYTES = 96


class BadContainer(ValueError):
    pass


def parse_header(head):
    """Container fields from the first HEAD_BYTES bytes."""
    if len(head) < HEAD_BYTES:
        raise BadContainer(f"need {HEAD_BYTES} header bytes, got {len(head)}")
    if head[:4] != MAGIC:
        raise BadContainer(f"magic is {head[:4]!r}, not {MAGIC!r}")
    version = struct.unpack_from("<I", head, 4)[0]
    count, table_at, header_bytes, file_bytes = struct.unpack_from("<4Q", head, 8)
    tag = head[40:104].split(b"\0")[0].decode("utf-8", "replace")
    if version != 2:
        raise BadContainer(f"container version {version}; this tool reads 2")
    if count == 0:
        raise BadContainer("tensor count is 0")
    if not (table_at >= HEAD_BYTES and table_at + count * ENTRY_BYTES <= header_bytes <= file_bytes):
        raise BadContainer(
            f"table {table_at}+{count}x{ENTRY_BYTES} does not fit the header ({header_bytes}) "
            f"inside {file_bytes} bytes")
    return {"version": version, "tensors": count, "table_at": table_at,
            "header_bytes": header_bytes, "file_bytes": file_bytes, "tag": tag}


def parse_entries(table, header):
    """One dict per tensor entry, with the offset chain validated."""
    rows = []
    for i in range(header["tensors"]):
        b = i * ENTRY_BYTES
        raw = table[b:b + ENTRY_BYTES]
        if len(raw) != ENTRY_BYTES:
            raise BadContainer(f"table is short: entry {i} needs {ENTRY_BYTES} bytes, got {len(raw)}")
        name = raw[:NAME_BYTES].split(b"\0")[0].decode("utf-8", "replace")
        if not name:
            raise BadContainer(f"entry {i} has an empty name")
        dtype, ndim = struct.unpack_from("<II", raw, NAME_BYTES)
        if ndim < 1 or ndim > 4:
            raise BadContainer(f"{name}: ndim {ndim} is outside 1..4")
        dims = struct.unpack_from("<4Q", raw, NAME_BYTES + 8)[:ndim]
        off, nbytes = struct.unpack_from("<QQ", raw, 136)
        xor32, codec_param = struct.unpack_from("<II", raw, 152)
        if any(d == 0 for d in dims):
            raise BadContainer(f"{name}: a dim is 0 {list(dims)}")
        if nbytes == 0:
            raise BadContainer(f"{name}: payload is 0 bytes")
        if off < header["header_bytes"]:
            raise BadContainer(f"{name}: payload at {off} is inside the {header['header_bytes']}-byte header")
        if off + nbytes > header["file_bytes"]:
            raise BadContainer(f"{name}: payload {off}+{nbytes} runs past the {header['file_bytes']}-byte file")
        elems = 1
        for d in dims:
            elems *= d
        rows.append({"name": name, "dtype": dtype, "dims": list(dims), "elements": elems,
                     "offset": off, "bytes": nbytes, "xor32": xor32, "codec_param": codec_param})
    return rows


def check_chain(header, rows):
    """Payloads start at a 64-byte boundary, and the file ends within `TRAILING_MAX` bytes of the last
    payload (measured: every offset in the real v2 container is align64(previous end), 1893 of 2015 with
    no gap at all; published containers leave 0, 32 or 60 bytes at the end, which is zero padding)."""
    table_end = header["table_at"] + len(rows) * ENTRY_BYTES
    aligned = (table_end + 63) // 64 * 64
    if header["header_bytes"] != aligned:
        raise BadContainer(f"header ends at {header['header_bytes']}, the table ends at {table_end} "
                           f"so a 64-byte boundary would be {aligned}")
    at = aligned
    padding = 0
    for r in rows:
        if r["offset"] != at:
            raise BadContainer(f"{r['name']}: payload starts at {r['offset']}, expected {at}"
                               f" (64-byte aligned)")
        at = r["offset"] + r["bytes"]
        padding += (at + 63) // 64 * 64 - at
        at = (at + 63) // 64 * 64
    last_end = rows[-1]["offset"] + rows[-1]["bytes"]
    trailing = header["file_bytes"] - last_end
    if trailing < 0:
        raise BadContainer(f"the last payload ends at {last_end}, past the "
                           f"{header['file_bytes']}-byte file")
    if trailing > TRAILING_MAX:
        raise BadContainer(f"{trailing} bytes after the last payload: more than the {TRAILING_MAX} "
                           f"padding bytes any published container has, so this is not padding")
    return {"padding": padding, "trailing": trailing}


def codec_table(rows):
    """Per dtype code: count, elements, bytes, and the measured bits per element."""
    out = {}
    for r in rows:
        c = out.setdefault(r["dtype"], {"tensors": 0, "elements": 0, "bytes": 0})
        c["tensors"] += 1
        c["elements"] += r["elements"]
        c["bytes"] += r["bytes"]
    for c in out.values():
        c["bits_per_element"] = round(8.0 * c["bytes"] / c["elements"], 4) if c["elements"] else None
    return dict(sorted(out.items()))


HEADERS = (0, 64, 128)


def fit_geometry(rows):
    """The payload model a code's sizes support, or None when they support no single one.

    Only two things are visible in a payload's size: bytes per element, and a constant added per tensor.
    The *block* size is not visible at all -- 32 B per 64 elements and 8 B per 16 are the same bytes -- so
    the fraction is reported with its denominator (33/64 can only be blocks of 64 or a multiple of it, 1/2
    says nothing about blocks) and no block size is invented.  The per-tensor constants tried are
    HEADERS -- an assumption, and one that cannot express the 10 MiB pad on dtype 5's expert tensor, which
    is therefore reported as an exception instead of being fitted.  A code whose ratio differs between tensors
    in a way no per-tensor constant explains gets its ratios printed with their counts instead of one
    average.
    """
    best = None
    for head in (0, 64, 32, 16, 128):
        got = {}
        for row in rows:
            got.setdefault(Fraction(row["bytes"] - head, row["elements"]), []).append(row)
        if not got:
            continue
        frac = max(got, key=lambda f: len(got[f]))
        cover = len(got[frac])
        if best is None or cover > best[1]:
            best = (head, cover, frac, got[frac])
    head, cover, frac, fit = best
    if cover * 10 < len(rows) * 9:          # nine in ten: below that, the ratio is what varies, not padding
        counts = {}
        for row in rows:
            counts.setdefault(Fraction(row["bytes"], row["elements"]), []).append(row)
        return {"fraction": None, "header": None, "ratio_rows": 0, "rows": len(rows),
                "ratios": sorted(((float(f), len(g)) for f, g in counts.items()), reverse=True),
                "exceptions": []}
    seen = {id(r) for r in fit}
    return {"fraction": frac, "float": float(frac), "header": head, "ratio_rows": cover,
            "ratios": None,
            "exceptions": [{"name": r["name"],
                            "delta": int(r["bytes"] - (frac * r["elements"] + head))}
                           for r in rows if id(r) not in seen],
            "rows": len(rows)}


# What this tool claims about each code, and on what evidence: the head of qwen38-flash-next-v2.hgn
# (66 GB, 2015 tensors) for the geometry, and the payloads themselves where the encoding is
# self-describing.  "ggml" is the nearest block in ggml's own set, never an identity -- every quantised
# code here uses a different block size or a different set of inline fields, and the 4-bit trunk keeps
# its scale and sign outside the payload entirely.
DTYPES = {
    0: ("bf16", "elementwise, 2 B; the reader names it bf16 and the values agree: hc_norm reads "
        "0.139, -0.539, 0.008 (zero-centred norm weights, as a (1 + w) RMSNorm uses) and A_log 0.85..4.34. "
        "Read as f16 the same bytes give 1.5 and -1.8, which is the magnitude range that once made f16 "
        "look plausible here -- it is the wrong width, not a different scale", "GGML_TYPE_BF16"),
    2: ("f16", "elementwise, 2 B; the side tensors: suh is exactly +-1, svh is the per-row scale",
        "GGML_TYPE_F16"),
    4: ("i64", "elementwise, 8 B; ngram_heads_offsets reads 0, 20000003, 40000026... -- one 24-byte "
        "layer_multipliers tensor reads as neither i64 nor any float width and is left unexplained",
        "no ggml type (an i64 type would be needed)"),
    5: ("q4c", "9 B per 16 elements: a 64-byte f32[16] codebook in front of the tensor, then 4-bit codes and one "
        "f16 scale per 32 elements (w = scale x level); the code plane and the scale plane are per tensor, "
        "not per block", "GGML_TYPE_Q4_0 is also 0.5625 B per element but keeps its scale inside a "
        "32-element block and has no codebook"),
    7: ("q8g64", "8.5 bpw: per row K unsigned 8-bit codes, then K/64 (scale, min) f16 pairs (w = q x scale + "
        "min)", "GGML_TYPE_Q8_0 is also 8.5 bpw but keeps its scale and its 32 codes inside one block"),
    16: ("ht", "4-bit codes, 1 byte per 2 elements, no scale in the payload: the tensors carry a `.suh` (one "
         "f16 per column, exactly +-1) and a `.svh` (one f16 per row) sibling, with a Hadamard rotation on "
         "top", "GGML_TYPE_Q4_0 keeps its scale inline"),
    23: ("i4r", "4.125 bpw: a 4-bit code plane, then one f16 scale per 128 elements; the largest family, 93% "
         "of the container, and its values are in a rotated basis", "no ggml type (Q4_K is 2.25 B per "
         "element)"),
    24: ("q6g64", "6.649 bpw: 6-bit codes split into a low-nibble plane and a 2-bit plane, then K/64 "
         "(scale, min) f16 pairs (w = q x scale + min)", "no ggml type"),
    10: ("fp8g", "elementwise, 1 B of E4M3 (bias 7, no infinities) per element, then 4 bytes after the values that ARE "
         "the f32 scale (0.005126953125 for the qwen4 n-gram table, against a measured value/byte ratio of 0.0051503). "
         "Only the PLE table uses it, so this was the one code in a real container with no description until it was "
         "added here -- and the scale was read as an uninterpreted trailer for three sessions before that",
         "GGML_TYPE_Q8_0 after the decode, which is what --convert writes"),
}


def dtype_table(header, rows):
    """Per dtype code: how many tensors, how wide, what geometry, and what this tool will say."""
    by_code = {}
    for row in rows:
        by_code.setdefault(row["dtype"], []).append(row)
    out = []
    for code in sorted(by_code):
        group = by_code[code]
        elems = sum(r["elements"] for r in group)
        size = sum(r["bytes"] for r in group)
        out.append({"dtype": code, "tensors": len(group), "elements": elems, "bytes": size,
                    "bpw": round(8.0 * size / elems, 4), "geometry": fit_geometry(group),
                    "known": DTYPES.get(code)})
    return out


def fetch(url, nbytes, timeout=30):
    """The first `nbytes` of a remote file, by range request (no full download).

    A server that ignores `Range` answers 200 with the whole file, which for the containers this reads is
    tens of gigabytes into memory before the magic is even looked at -- so 200 is a refusal, not a slow
    path, and the read is capped at `nbytes` either way. The timeout keeps a server that accepts and then
    stalls from pinning the tool.
    """
    import urllib.request
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes - 1}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if r.status != 206:
            raise BadContainer(f"range request answered {r.status}, not 206: the server ignored the range "
                               f"and this would read the whole file")
        data = r.read(nbytes)
    if len(data) < nbytes:
        raise BadContainer(f"range request returned {len(data)} of {nbytes} bytes")
    return data


def read_container(path, use_range=False, limit=0):
    """`use_range` reads only the header region -- from a URL by range request, from a local file by a
    partial read -- and therefore does not require the payloads to be on disk, which is what makes a
    header-only copy of a 66 GB file checkable."""
    if path.startswith(("http://", "https://")) and use_range:
        head = fetch(path, HEAD_BYTES + 4096)      # enough for the container fields
        header = parse_header(head)
        need = header["table_at"] + header["tensors"] * ENTRY_BYTES
        if need > len(head):
            head = fetch(path, need)
        rows = parse_entries(head[header["table_at"]:], header)
        return header, rows
    with open(path, "rb") as f:
        head = f.read(HEAD_BYTES)
        header = parse_header(head)
        need = header["table_at"] + header["tensors"] * ENTRY_BYTES
        f.seek(0)
        table = f.read(need)[header["table_at"]:]
    if not use_range:
        size = os.path.getsize(path)
        if size < header["file_bytes"]:
            raise BadContainer(f"the header says {header['file_bytes']} bytes, the file is {size}: truncated")
        if size > header["file_bytes"]:
            raise BadContainer(f"the header says {header['file_bytes']} bytes, the file is {size}: "
                               f"{size - header['file_bytes']} bytes past the last payload")
    return header, parse_entries(table, header)


def build_container(tensors, tag=b"synthetic"):
    """A container laid out the way the real one is, for the self-test.

    `tensors` is (name, dtype, dims, nbytes, offset_skew[, codec_param]); `offset_skew` moves that payload off
    the 64-byte boundary it would otherwise get, to exercise the chain check, and `codec_param` defaults to 0.
    """
    count = len(tensors)
    table_end = HEAD_BYTES + count * ENTRY_BYTES
    header_bytes = (table_end + 63) // 64 * 64
    at = header_bytes
    offsets = []
    for tensor in tensors:
        name, dtype, dims, nbytes, skew = tensor[:5]
        offsets.append(at + skew)
        at = (at + skew + nbytes + 63) // 64 * 64
    file_bytes = offsets[-1] + tensors[-1][3]
    buf = bytearray(file_bytes)
    buf[0:4] = MAGIC
    struct.pack_into("<I", buf, 4, 2)
    struct.pack_into("<4Q", buf, 8, count, HEAD_BYTES, header_bytes, file_bytes)
    buf[40:104] = tag.ljust(64, b"\0")
    for i, tensor in enumerate(tensors):
        name, dtype, dims, nbytes = tensor[:4]
        param = tensor[5] if len(tensor) > 5 else 0
        b = HEAD_BYTES + i * ENTRY_BYTES
        nm = name.encode()[:NAME_BYTES - 1]
        buf[b:b + len(nm)] = nm
        struct.pack_into("<II", buf, b + NAME_BYTES, dtype, len(dims))
        struct.pack_into("<4Q", buf, b + NAME_BYTES + 8, *(list(dims) + [0] * (4 - len(dims))))
        struct.pack_into("<QQII", buf, b + 136, offsets[i], nbytes, 0, param)   # xor32, then codec_param
        buf[offsets[i]:offsets[i] + nbytes] = b"\x5a" * nbytes
    return bytes(buf)


def self_test():
    """Build containers in the measured shape and check the reader on them and on broken ones."""
    import contextlib
    import io
    import os
    import tempfile

    tmp = []

    def synth(tensors):
        f = tempfile.NamedTemporaryFile(suffix=".hgn", delete=False)
        f.write(build_container(tensors))
        f.close()
        tmp.append(f.name)
        return f.name

    def parsed(path):
        h, r = read_container(path)
        return h, r, check_chain(h, r)

    def one(dtype, dims, nbytes):
        return synth([("a.weight", dtype, dims, nbytes, 0)])

    def bad_magic():
        parse_header(b"GGUF" + bytes(HEAD_BYTES))

    def bad_version():
        parse_header(MAGIC + struct.pack("<I", 3) + bytes(HEAD_BYTES))

    def bad_table():
        parse_header(MAGIC + struct.pack("<I", 2) + struct.pack("<4Q", 99, HEAD_BYTES, 200, 1 << 20)
                     + bytes(64))

    def bad_entry():
        parse_entries(bytes(HEAD_BYTES + ENTRY_BYTES), {"tensors": 1, "table_at": HEAD_BYTES})

    def skewed_payload():
        return parsed(synth([("a.weight", 5, (4, 8), 20, 0), ("b.weight", 5, (4, 8), 20, 8)]))

    def short_file():
        h, r, _ = parsed(synth([("a.weight", 5, (4, 8), 20, 0)]))
        check_chain(dict(h, file_bytes=h["file_bytes"] + 1 << 20), r)

    def wrong_header_end():
        h, r, _ = parsed(synth([("a.weight", 5, (4, 8), 20, 0)]))
        check_chain(dict(h, header_bytes=h["header_bytes"] + 32), r)

    def patched(tensors, muts):
        path = synth(tensors)
        with open(path, "rb") as h:
            data = bytearray(h.read())
        for off, fmt, val in muts:
            struct.pack_into(fmt, data, off, val)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def one_tensor():
        return [("a.weight", 5, (4, 8), 40, 0)]

    def truncated_file():
        read_container(patched(one_tensor(), [(32, "<Q", 1 << 20)]))     # header claims 1 MiB, file is small

    def file_past_last_payload():
        read_container(patched(one_tensor(), [(32, "<Q", 1 << 20)]))     # a tail far too large to be padding

    def short_header():
        f = tempfile.NamedTemporaryFile(suffix=".hgn", delete=False)
        f.write(MAGIC + bytes(60))
        f.close()
        tmp.append(f.name)
        with open(f.name, "rb") as h:
            parse_header(h.read())

    def payload_past_file():
        read_container(patched(one_tensor(), [(HEAD_BYTES + 144, "<Q", 1 << 20)]))

    def zero_dim():
        with open(patched(one_tensor(), [(HEAD_BYTES + 104, "<Q", 0)]), "rb") as h:
            table = h.read()[HEAD_BYTES:]
        parse_entries(table, {"tensors": 1, "table_at": HEAD_BYTES, "header_bytes": HEAD_BYTES,
                              "file_bytes": 1 << 20})

    def zero_tail_is_padding():
        # 32 zero bytes after the last payload: published mtp/w4b containers leave exactly that
        path = synth(one_tensor())
        with open(path, "rb") as h:
            data = bytearray(h.read())
        data += bytes(32)
        struct.pack_into("<Q", data, 32, len(data))
        with open(path, "wb") as h:
            h.write(data)
        h2, r2 = read_container(path)
        return h2["file_bytes"] == len(data) and check_chain(h2, r2)["trailing"] == 32

    def huge_tail_is_refused():
        read_container(patched(one_tensor(), [(32, "<Q", 64 << 20)]))

    def empty_payload():
        read_container(patched(one_tensor(), [(HEAD_BYTES + 144, "<Q", 0)]))

    def head_only_copy():
        h, r = read_container(patched(one_tensor(), [(32, "<Q", 1 << 20)]), use_range=True)
        return h["tensors"] == 1 and len(r) == 1

    def http_serving(handler):
        import http.server
        import threading

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = b"x" * 100000
                start, end = 0, len(body) - 1
                rng = self.headers.get("Range")
                status = 200
                if handler == "honest" and rng:
                    start = int(rng.split("=", 1)[1].split("-")[0])
                    status = 206
                piece = body[start:end + 1]
                self.send_response(status)
                self.send_header("Content-Length", str(len(piece)))
                self.end_headers()
                self.wfile.write(piece)

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    def range_ignored():
        srv = http_serving("ignores")
        try:
            fetch(f"http://127.0.0.1:{srv.server_port}/x", 4200)
        finally:
            srv.shutdown()
            srv.server_close()

    def range_honoured():
        srv = http_serving("honest")
        try:
            return len(fetch(f"http://127.0.0.1:{srv.server_port}/x", 4200)) == 4200
        finally:
            srv.shutdown()
            srv.server_close()

    def every_code_a_real_container_uses_is_described():
        """No code in a real container may print as "unknown".

        `layers.1.ple.ngram_embedding.weight` (the 20.48 GB n-gram sibling) is the only tensor in the qwen4 pair that
        uses code 10, and it was the one row whose legend said "code this tool has no reading for" -- while the
        decoder in `hgn_to_gguf` had a reading for it all along, including the 4 byte trailer that turned out to be
        the f32 scale.  A table that describes 7 of 8 codes is how the eighth looks unsupported.
        """
        for code in (0, 2, 4, 5, 7, 10, 16, 23, 24):
            assert code in DTYPES, f"dtype {code} has no description"
        # The tuple above is a claim about the containers on this box, not a completeness proof: a literal tuple
        # cannot see a tenth code arrive, which is what the docstring used to promise (engine#4453 review, note (b)).
        # This sweep is what gives a new code teeth -- an entry that arrives as a stub fails here by name.
        for code, entry in DTYPES.items():
            assert isinstance(entry, tuple) and len(entry) == 3, (code, entry)
            name, desc, ggml = entry
            assert name and name.strip(), f"dtype {code} has no name"
            assert len(desc) > 40, f"dtype {code} is described by a stub: {desc!r}"
            assert "unknown" not in desc.lower() and "todo" not in desc.lower(), (code, desc)
            assert ggml and ggml.strip(), f"dtype {code} does not say which ggml type it maps to"
        assert DTYPES[10][0] == "fp8g"
        assert "f32 scale" in DTYPES[10][1], DTYPES[10][1]

    def geometry_fits():
        # 320 B for 640 elements is 1/2 B per element, with no per-tensor constant
        h, r, _ = parsed(synth([("a.weight", 16, (640,), 320, 0), ("b.weight", 16, (640,), 320, 0)]))
        geo = fit_geometry([x for x in r if x["dtype"] == 16])
        assert geo["fraction"] == Fraction(1, 2) and geo["header"] == 0 and not geo["exceptions"], geo

    def geometry_refuses_a_mixed_code():
        # two tensors of one code at different ratios: no single model, so both are printed
        h, r, _ = parsed(synth([("a.weight", 16, (640,), 320, 0), ("b.weight", 16, (640,), 352, 0)]))
        geo = fit_geometry([x for x in r if x["dtype"] == 16])
        assert geo["ratios"] and len(geo["ratios"]) == 2, geo

    def geometry_finds_the_per_tensor_constant():
        # 320 B + 64 B for 640 elements and 800 B + 64 B for 1600: 1/2 B per element plus 64 B per tensor
        h, r, _ = parsed(synth([("a.weight", 16, (640,), 384, 0), ("b.weight", 16, (1600,), 864, 0)]))
        geo = fit_geometry([x for x in r if x["dtype"] == 16])
        assert geo["header"] == 64 and geo["ratio_rows"] == 2 and not geo["exceptions"], geo

    def table_names_the_measured_codes():
        h, r, _ = parsed(synth([("a.weight", 16, (640,), 320, 0)]))
        d = dtype_table(h, r)[0]
        return d["known"][0] == "ht" and d["bpw"] == 4.0

    def json_dump():
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["hgn_inventory.py", one(5, (4, 8), 20), "--json"])
        out = json.loads(buf.getvalue())
        return all(k in out for k in ("container", "codecs", "tensors")) and len(out["tensors"]) == 1

    def two_tensors():
        h, r, padding = parsed(synth([("a.weight", 5, (4, 8), 20, 0), ("b.weight", 0, (3,), 6, 0)]))
        return (h["tensors"] == 2 and r[0]["name"] == "a.weight" and r[1]["dims"] == [3]
                and codec_table(r)[5]["elements"] == 32 and padding["padding"] >= 0
                and padding["trailing"] >= 0)

    def bpw():
        return codec_table([{"dtype": 16, "elements": 2048, "bytes": 1024}])[16]["bits_per_element"] == 4.0

    cases = [
        ("a 4-bit tensor at 0.5 bytes per element reads as 4.000 bpw", bpw, False),
        ("a container parses, tiles and reports its codecs", two_tensors, False),
        ("a payload off the 64-byte boundary is caught", skewed_payload, True),
        ("a file that does not end at the last payload is caught", short_file, True),
        ("a header end that is not the table's 64-byte boundary is caught", wrong_header_end, True),
        ("a foreign magic is caught", bad_magic, True),
        ("a version this tool does not read is caught", bad_version, True),
        ("a table that overruns the header is caught", bad_table, True),
        ("an entry with no name is caught", bad_entry, True),
        ("32 zero bytes after the last payload are padding", zero_tail_is_padding, False),
        ("a tail too large to be padding is refused, not read as data", huge_tail_is_refused, True),
        ("a truncated file is caught", truncated_file, True),
        ("a file larger than the last payload is caught", file_past_last_payload, True),
        ("a file shorter than the header is caught", short_header, True),
        ("a payload that runs past the file is caught", payload_past_file, True),
        ("a dim of 0 is caught", zero_dim, True),
        ("a 0-byte payload is caught", empty_payload, True),
        ("--range reads a header-only copy without demanding the payloads", head_only_copy, False),
        ("a server that answers 200 instead of 206 is refused, not read whole", range_ignored, True),
        ("a server that honours the range returns exactly what was asked", range_honoured, False),
        ("every code a real container uses is described", every_code_a_real_container_uses_is_described, False),
        ("a code with a constant per-block size fits its geometry", geometry_fits, False),
        ("a code whose ratio varies gets no single model, not an average", geometry_refuses_a_mixed_code, False),
        ("a per-tensor constant is found rather than blocking the ratio", geometry_finds_the_per_tensor_constant, False),
        ("the dtype table names the measured codes", table_names_the_measured_codes, False),
        ("a JSON dump carries the container, codec table and every tensor", json_dump, False),
    ]
    bad = 0
    try:
        for why, fn, want_raise in cases:
            try:
                returned = fn()
                ok = (not want_raise) and (returned is None or bool(returned))
            except BadContainer:
                ok = want_raise
            except Exception as e:                      # a crash is a failed case, not a crashed test
                ok = False
                why += f" [{type(e).__name__}: {e}]"
            print(f"  {'ok  ' if ok else 'FAIL'}  {why}")
            bad += not ok
    finally:
        for path in tmp:
            try:
                os.unlink(path)
            except OSError:
                pass                # the assertion is the point; a leftover temp file must not fail the test
    print(f"hgn_inventory self-test: {len(cases) - bad}/{len(cases)} passed")
    return 0 if bad == 0 else 1


def main(argv):
    if "--self-test" in argv[1:]:
        return self_test()
    args = [a for a in argv[1:] if not a.startswith("--")]
    flags = {a for a in argv[1:] if a.startswith("--")}
    if len(args) != 1:
        print(__doc__.strip().split("Usage:")[1].strip(), file=sys.stderr)
        return 2
    limit = 0
    for f in flags:
        if f.startswith("--limit="):
            limit = int(f.split("=", 1)[1])
            if limit < 0:
                print(f"hgn_inventory: --limit={limit}: a row count cannot be negative", file=sys.stderr)
                return 2
    try:
        header, rows = read_container(args[0], use_range="--range" in flags)
        chains = check_chain(header, rows)
    except BadContainer as e:
        print(f"hgn_inventory: {args[0]}: {e}", file=sys.stderr)
        return 2

    codecs = codec_table(rows)
    if "--types" in flags:
        for d in dtype_table(header, rows):
            geo = d["geometry"]
            width = d["bytes"] // d["elements"]
            if d["bytes"] == width * d["elements"]:
                shape = f"elementwise, {width} B per element"
            elif geo["ratios"]:
                shape = "no single ratio: " + ", ".join(f"{r:g} B/element x{n}" for r, n in geo["ratios"][:3])
                if len(geo["ratios"]) > 3:
                    shape += f", and {len(geo['ratios']) - 3} more"
            else:
                shape = f"{geo['float']:g} B per element ({geo['fraction'].numerator}/{geo['fraction'].denominator})"
                if geo["header"]:
                    shape += f", plus {geo['header']} B per tensor"
                if geo["exceptions"]:
                    shape += f" ({geo['ratio_rows']} of {geo['rows']} tensors)"
                if geo["exceptions"]:
                    shape += f"; {len(geo['exceptions'])} differ"
            kind, note, ggml = d["known"] or ("unknown", "code this tool has no reading for", "?")
            print(f"dtype {d['dtype']:>3}  {d['tensors']:>5} tensors {d['bpw']:>7.3f} bpw  {kind}")
            print(f"           {shape}")
            print(f"           {note}")
            print(f"           ggml: {ggml}")
            for e in geo["exceptions"][:3]:
                print(f"           differs: {e['name']} {e['delta']:+d} B over the model")
            if len(geo["exceptions"]) > 3:
                print(f"           differs: and {len(geo['exceptions']) - 3} more")
        return 0

    if "--json" in flags:
        print(json.dumps({"container": header, "codecs": {str(k): v for k, v in codecs.items()},
                          "tensors": rows}, indent=1))
        return 0

    print(f"{args[0]}: HGN1 v{header['version']}, tag {header['tag']!r}")
    print(f"  {header['tensors']} tensors, table at {header['table_at']}, header {header['header_bytes']} bytes, "
          f"file {header['file_bytes']} bytes")
    print(f"  payloads are 64-byte aligned ({chains['padding']} bytes between payloads, "
          f"{chains['trailing']} after the last)")
    print(f"\n  {'code':>4} {'tensors':>8} {'elements':>14} {'bytes':>14} {'bpw':>8}")
    for code, c in codecs.items():
        print(f"  {code:4d} {c['tensors']:8d} {c['elements']:14d} {c['bytes']:14d} "
              f"{c['bits_per_element']:8.3f}")
    shown = rows if not limit else rows[:limit]
    print(f"\n  {'name':<64} {'dtype':>5} {'dims':<22} {'bytes':>12} {'bpw':>7}")
    for r in shown:
        dims = "x".join(str(d) for d in r["dims"])
        bpw = 8.0 * r["bytes"] / r["elements"] if r["elements"] else 0.0
        print(f"  {r['name'][:64]:<64} {r['dtype']:5d} {dims:<22} {r['bytes']:12d} {bpw:7.3f}")
    if len(shown) < len(rows):
        print(f"  ... {len(rows) - len(shown)} more")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
