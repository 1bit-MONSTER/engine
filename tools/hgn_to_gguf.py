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
"""Write a .hgn container's tensors out as GGUF -- for the types whose ggml twin is bit-identical.

A conversion is only a conversion if the numbers survive it.  Of the eight dtype codes `hgn_inventory.py`
maps, three have a ggml type that stores exactly the same bytes:

| code | reading | ggml           | why it is bit-exact                         |
| ---- | ------- | -------------- | ------------------------------------------- |
| 0    | bf16    | GGML_TYPE_BF16 | both are bfloat16, 2 bytes per element      |
| 2    | f16     | GGML_TYPE_F16  | the `suh`/`svh` side tensors, IEEE binary16 |
| 4    | i64     | GGML_TYPE_I64  | both are little-endian int64, 8 bytes each  |

Code 0 is bf16, not f16 -- the reader's own `inspect` names it `bf16` and the values say so: the first four
words of `layers.0.attn_hyper_connection.hc_norm.weight` are 0e3e 0abf 023c 633d, which read as bf16 are
0.1387, -0.5391, 0.00793, 0.0554 -- zero-centred norm weights, as the (1 + w) RMSNorm of this family uses --
and read as f16 are 1.513, -1.760, 1.000, 1.346, which is the artefact that once made f16 look plausible.
The byte copy is identical either way; only the type tag was wrong, and a reader that believes it would
render every one of the 353 code-0 tensors as a different number.

A container written by halogen's own GGUF path holds a fourth bit-exact case, and it is not one of the
engine's checkpoint codes.  `flash_serve --repack IN.gguf --out OUT.hgn` (0.17.4 has no `convert` verb) rewrites
a Q8_0 tensor one row at a time: the row's 32-byte code runs, then the row's f16 scales, then padding to 16 B.
The payload is therefore the same ggml blocks permuted, and the inverse re-interleaves them into
`[f16 scale][32 int8 codes]` per block.  Measured on a repack of a real unsloth Q8_0 tensor (1,740,800 B,
1,638,400 elements): `--convert` reproduces the GGUF payload byte for byte.  Such a tensor is dtype 11 at
1.0625 B/element, which is how it is told apart from the engine's own 8-bit code at 8.25 B/element; a payload
that is neither arrangement stays refused, and `--audit` names the row-planar one.

The other five have no bit-exact twin.  Their *geometry* is no longer a guess: the container's own validator
(`halogen-tools verify`) names the field it rejected, so a synthetic container built at the model's geometry
and patched one field at a time turns that closed checker into an oracle.  Measured against it, and then
closed over all 2,015 tensors of qwen38-flash-next-v2.hgn (`--audit` reports 0 payloads that disagree):

| code | name  | payload                                                                        | bpw   |
| ---- | ----- | ------------------------------------------------------------------------------ | ----- |
| 5    | q4c   | 64-byte f32 codebook (16 ascending levels), then a 4-bit code plane (row stride K/2, 64-aligned), then one f16 per 32 elements | 4.527 |
| 7    | q8g64 | per row: K unsigned 8-bit codes, then K/64 (d, m) f16 pairs                     | 8.500 |
| 16   | ht    | 1 byte per 2 elements (int4); the scales are the `.suh`/`.svh` siblings and a Hadamard rotation sits on top | 4.000 |
| 23   | i4r   | a 4-bit code plane (row stride K/2, 64-aligned), then one f16 per 128 elements   | 4.125 |
| 24   | q6g64 | per row: K/2 low-nibble bytes, K/4 high-2-bit bytes, then K/64 (d, m) f16 pairs | 6.649 |

Note the shape of these: codes 5, 7 and 24 are **planar**, not fixed blocks -- a row holds all its codes, then
all its fields -- and 5 and 23 are plane-wise over the whole tensor.  A block reading of code 7 ("64 codes,
f16 at +64, f16 at +66") matches the byte count and is what a K = 64 probe sees, but it is wrong for any
longer row: it decodes real data to NaN, because the second group's scale is not at byte 66 of the row.
Sizes cannot tell the two readings apart, which is why the size model alone was never the answer.

`NOTICE` credits the format's author for this description.  What is still not described is i4r's rotated basis
and ht's rotation, so those two stay refused by name; q4c, q8g64 and q6g64 are fully specified.

So `--convert` writes a GGUF containing only the exact tensors and exits 3 with the byte count it refused.
`--allow-partial` writes that GGUF anyway and still exits 3: the result is a correct record of 0.3% (measured:
0.3063%) of a 66.7 GB container, not a model, and it does not load -- which is the point of reporting rather
than guessing.  `--audit` is the report on the other 99.7%: per dtype, the geometry it fits, and every
payload that disagrees with it.  It needs only the header and the tensor table, so a head-only copy of the
container answers it too.

    hgn_to_gguf.py FILE|URL --convert OUT.gguf [--range] [--allow-partial]
    hgn_to_gguf.py FILE|URL --verify [--range]     # compare the real bytes with what --convert writes
    hgn_to_gguf.py FILE|URL --audit [--range]      # every payload against the dtype geometry
    hgn_to_gguf.py --self-test
"""
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hgn_inventory as H                                        # the container parser, one copy

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_UINT32, GGUF_STRING, GGUF_UINT64 = 4, 8, 10
ALIGN = 32
GGML_TYPE_F16, GGML_TYPE_I64 = 1, 27                             # ggml.h: I32 = 26, I64 = 27
GGML_TYPE_BF16 = 30                                              # ggml.h: bfloat16

EXACT = {0: GGML_TYPE_BF16, 2: GGML_TYPE_F16, 4: GGML_TYPE_I64}
WIDTH = {0: 2, 2: 2, 4: 8}                                       # bytes per element, per exact code
GGML_TYPE_Q8_0 = 8

# A container written by halogen's own GGUF path is not byte-identical to the GGUF it came from.  That writer
# (`flash_serve --repack IN.gguf --out OUT.hgn`; there is no `convert` verb in 0.17.4) rewrites a Q8_0 tensor
# one row at a time: every 32-byte code run of the row first, the row's f16 scales after them, then padding to
# 16 B.  No value is requantised -- the inverse is a permutation of the same bytes -- so such a tensor does
# convert bit-exactly, and this is the whole of that path's arithmetic:
#
#     row -> codes[K] ++ f16[K/32] ++ pad to 16      (measured on a repack of a real Q8_0 tensor)
Q8_BLOCK, Q8_BLOCK_BYTES = 32, 34


def q8_planar_bytes(dims):
    """The payload one row-planar Q8 tensor occupies: codes, one f16 per 32, padded to 16 B per row."""
    row, rows = dims[-1], 1
    for d in dims[:-1]:
        rows *= d
    if row % Q8_BLOCK:
        return None
    return rows * ((row + row // 16 + 15) // 16 * 16)


def is_planar(row):
    """dtype 11 is 8.25 B/element in halogen's own checkpoints and 1.0625 B/element row-planar here -- the
    two sizes differ by far more than a row's padding, so the payload itself says which container it is in."""
    return row["dtype"] == 11 and row["bytes"] == q8_planar_bytes(row["dims"])


def q8_blocks(payload, dims):
    """Re-interleave a row-planar Q8 tensor into ggml blocks, `[f16 scale][32 int8 codes]` per block."""
    row, nb = dims[-1], dims[-1] // Q8_BLOCK
    stride = (row + row // 16 + 15) // 16 * 16
    out = bytearray()
    for y in range(len(payload) // stride):
        base, scales = y * stride, y * stride + nb * Q8_BLOCK
        for i in range(nb):
            out += payload[scales + 2 * i:scales + 2 * i + 2]
            out += payload[base + Q8_BLOCK * i:base + Q8_BLOCK * (i + 1)]
    return bytes(out)


def out_bytes(row):
    """The bytes a row occupies in the GGUF: a row-planar Q8 tensor is re-interleaved, so it shrinks."""
    return row["elements"] // Q8_BLOCK * Q8_BLOCK_BYTES if is_planar(row) else row["bytes"]

# One payload model per dtype code: (elements per block, bytes per block, inline fields as (offset, what),
# rows padded to a 16-byte boundary, the line --audit prints).  Every formula reproduces every declared
# payload size in the real container, all 2,015 tensors and 8 codes of it; the field offsets and roles were
# measured by patching one field at a time in a synthetic container and reading what the validator named.
def _pad(x, a):
    return (x + a - 1) // a * a


# One payload model per dtype code: (block along the row, size as a function of (rows, K), what --audit
# prints).  Every formula reproduces every declared payload size in the real container -- all 2,015 tensors and
# 8 codes of it -- and each is the layout itself rather than a bitrate: codes 5, 7 and 24 keep a row's codes
# apart from the row's fields, and 5 and 23 keep a tensor-wide code plane as well.
LAYOUTS = {
    0: (1, lambda n, k: n * k * 2, "bf16, 2 B per element"),
    2: (1, lambda n, k: n * k * 2, "f16, 2 B per element (the .suh/.svh side tensors)"),
    4: (1, lambda n, k: n * k * 8, "i64, 8 B per element"),
    5: (32, lambda n, k: 64 + _pad(n * k // 2, 64) + n * _pad(k // 16, 16),
        "q4c: f32[16] codebook, 4-bit code plane (64-aligned), one f16 per 32 elements"),
    7: (64, lambda n, k: n * (k + k // 16),
        "q8g64: per row K u8 codes then K/64 (d, m) f16 pairs"),
    16: (2, lambda n, k: n * k // 2,
         "ht: 4-bit codes; the scales are .suh/.svh siblings, and a Hadamard rotation is on top"),
    23: (128, lambda n, k: _pad(n * k // 2, 64) + n * (k // 128) * 2,
         "i4r: 4-bit code plane (64-aligned) then one f16 per 128 elements; values in a rotated basis"),
    24: (64, lambda n, k: n * _pad(k * 13 // 16, 16),
         "q6g64: per row K/2 low nibbles, K/4 high 2-bit crumbs, then K/64 (d, m) f16 pairs"),
}

REFUSALS = {
    5: "q4c: the codebook, the code plane and the f16 scale per 32 elements are pinned, but this tool has no "
       "decoder for the code plane yet",
    7: "q8g64: the row layout is pinned (codes then (d, m) pairs), but this tool has no decoder yet",
    16: "ht: the payload is 4-bit codes; the .suh/.svh scales and the Hadamard rotation on top are not "
        "described, so its values cannot be recovered from the file",
    23: "i4r (93% of the container): the planes are pinned, but the values live in a rotated basis -- "
        "(q - 8) * s has the same spread as the same weight stored as q4c and no correlation with it -- and "
        "the rotation is not described, so a decode would be an invention",
    24: "q6g64: the row layout is pinned (nibbles, 2-bit crumbs, then (d, m) pairs), but this tool has no "
        "decoder yet",
    11: "8-bit in an arrangement this tool has not seen: halogen's checkpoints use 1056 B per 128 (8.25 "
        "B/element) and its GGUF repack uses the row-planar Q8_0 layout (1.0625 B/element), which converts; "
        "a payload that is neither is a third arrangement",
}


def payload_bytes(code, dims):
    """The bytes one tensor of `code` occupies, from its dims alone.

    K is the last dim (the contiguous axis) and N the product of the rest; a 3-D expert tensor [E, R, K] is
    E*R rows.  A block that does not divide the row is a container that lies, not a tensor to guess at: the
    size would otherwise come out as a rounded number and pass.
    """
    if code not in LAYOUTS:
        raise H.BadContainer(f"dtype {code}: no geometry")
    block, size, _ = LAYOUTS[code]
    row = dims[-1]
    if row % block:
        raise H.BadContainer(f"dtype {code}: a {row}-element row is not a whole number of {block}-element "
                             f"groups")
    rows = 1
    for d in dims[:-1]:
        rows *= d
    return size(rows, row)


def ggml_type(row):
    code = row["dtype"]
    if is_planar(row):
        return GGML_TYPE_Q8_0
    if code not in EXACT:
        raise H.BadContainer(f"dtype {code}: no bit-exact ggml twin ({REFUSALS.get(code, 'unknown code')})")
    return EXACT[code]


def _s(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def write_gguf(out, header, rows, payload):
    """`payload(row)` returns exactly `row['bytes']` of tensor data; GGUF v3, one data section, 32 B aligned."""
    names = [r for r in rows]
    kv = [("general.architecture", "hgn"), ("general.name", header["tag"]),
          ("hgn.container.version", header["version"])]
    metas = b""
    for key, value in kv:
        if isinstance(value, str):
            metas += _s(key) + struct.pack("<I", GGUF_STRING) + _s(value)
        else:
            metas += _s(key) + struct.pack("<I", GGUF_UINT32) + struct.pack("<I", value)

    infos, offsets, cursor = b"", [], 0
    for row in names:
        ne = list(reversed(row["dims"])) if len(row["dims"]) > 1 else list(row["dims"])
        infos += _s(row["name"]) + struct.pack("<I", len(ne))
        infos += b"".join(struct.pack("<Q", d) for d in ne)
        infos += struct.pack("<I", ggml_type(row)) + struct.pack("<Q", cursor)
        offsets.append((cursor, row))
        cursor += (out_bytes(row) + ALIGN - 1) // ALIGN * ALIGN

    head = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(names), len(kv)) + metas + infos
    head += bytes((-len(head)) % ALIGN)
    out.write(head)
    for offset, row in offsets:
        out.write(payload(row))
        out.write(bytes((-out_bytes(row)) % ALIGN))
    return len(names)


def _check_width(row):
    """A payload must be exactly `payload_bytes` for its dims, or the GGUF would declare `ne` that the data
    does not fill and a reader would take the alignment padding after it as values.  Every exact row in the
    real container holds this, so a row that does not is a container that lies, not a tensor to convert."""
    want = payload_bytes(row["dtype"], row["dims"])
    if row["bytes"] != want:
        raise H.BadContainer(f"{row['name']}: dtype {row['dtype']} payload is {row['bytes']} bytes for "
                             f"{row['elements']} elements, so {want}; the dims and the payload disagree")


def convert(source, out_path, use_range=False, allow_partial=False):
    header, rows = _container(source, use_range)
    exact = [r for r in rows if r["dtype"] in EXACT or is_planar(r)]
    for row in exact:
        if not is_planar(row):
            _check_width(row)
    refused = [r for r in rows if r["dtype"] not in EXACT and not is_planar(r)]
    refused_bytes = sum(r["bytes"] for r in refused)
    for code in sorted({r["dtype"] for r in refused}):
        group = [r for r in refused if r["dtype"] == code]
        print(f"refused dtype {code}: {len(group)} tensors, {sum(r['bytes'] for r in group)} bytes -- "
              f"{REFUSALS.get(code, 'unknown code')}", file=sys.stderr)
    print(f"exact: {len(exact)} tensors, {sum(r['bytes'] for r in exact)} bytes; "
          f"refused: {len(refused)} tensors, {refused_bytes} bytes", file=sys.stderr)
    if refused and not allow_partial:
        print(f"hgn_to_gguf: refusing to write a GGUF missing {refused_bytes} bytes; "
              f"--allow-partial writes the exact tensors only", file=sys.stderr)
        return 3

    def payload(row):
        data = _region(source, row["offset"], row["bytes"], use_range=use_range)
        return q8_blocks(data, row["dims"]) if is_planar(row) else data

    with open(out_path, "wb") as out:
        written = write_gguf(out, header, exact, payload)
    print(f"wrote {written} tensors to {out_path} ({os.path.getsize(out_path)} bytes)")
    return 0 if not refused else 3


def verify(source, use_range=False):
    """Convert one tensor per exact code through the writer, read the GGUF back, and compare the bytes that
    landed in the file with the container's.

    This is a check of the conversion, not of the reader: `_region` raises unless it returned the declared
    length, so comparing a read with itself would be true by construction -- the comparison has to be against
    what was written.  A reader that misreads is `hgn_inventory`'s suite, and a sabotaged read would fool both
    sides of this check equally.
    """
    header, rows = _container(source, use_range)
    bad = 0
    for code in sorted(EXACT) + [11]:
        group = [r for r in rows if r["dtype"] == code and (code != 11 or is_planar(r))]
        if not group:
            continue
        row = group[0]
        if not is_planar(row):
            _check_width(row)
        before = _region(source, row["offset"], row["bytes"], use_range=use_range)
        want = q8_blocks(before, row["dims"]) if is_planar(row) else before
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            path = f.name
        try:
            with open(path, "wb") as out:
                write_gguf(out, header, [row], lambda r: want)
            infos, data, data_at = read_gguf(path)
            at = data_at + infos[0][3]
            written = data[at:at + out_bytes(row)]
            ok = (infos[0][0] == row["name"] and infos[0][2] == ggml_type(row)
                  and list(infos[0][1]) == list(reversed(row["dims"])) and written == want)
        finally:
            os.unlink(path)
        print(f"dtype {code} -> ggml {ggml_type(row)}  {row['name']}  {out_bytes(row)} bytes  "
              f"{'bit-exact' if ok else 'DIFFERS'}")
        bad += not ok
    return 1 if bad else 0


def audit(source):
    """Every payload against its dtype geometry: what is bit-exact, what needs a decode, and what fits neither.

    Metadata only -- the header and the tensor table, which is why a head-only copy of a 66 GB container and a
    range request over HTTP both answer it.  Per dtype the geometry line is the model `payload_bytes` applies;
    a payload that disagrees is printed by name and counted, and the exit status says whether any did.
    """
    header, rows = _container(source, True)
    per = {}
    for row in rows:
        c = per.setdefault(row["dtype"], {"tensors": 0, "elements": 0, "bytes": 0, "bad": [],
                                          "planar": 0})
        c["tensors"] += 1
        c["elements"] += row["elements"]
        c["bytes"] += row["bytes"]
        c["planar"] += is_planar(row)
        want = row["bytes"] if is_planar(row) else payload_bytes(row["dtype"], row["dims"])
        if want != row["bytes"]:
            c["bad"].append((row["name"], row["bytes"], want))
    exact = sum(c["bytes"] for code, c in per.items() if code in EXACT or c["planar"] == c["tensors"])
    total = sum(c["bytes"] for c in per.values())
    print(f"{header['tag']}: {len(rows)} tensors, {total} payload bytes in a {header['file_bytes']}-byte file")
    print(f"{'code':>4} {'tensors':>8} {'elements':>14} {'bytes':>13} {'bpw':>7}  geometry")
    for code in sorted(per):
        c = per[code]
        if c["planar"] and c["planar"] == c["tensors"]:
            line = "GGUF-repacked Q8_0: codes then f16 scales per row, padded to 16 B (converts bit-exactly)"
        else:
            line = LAYOUTS[code][2] if code in LAYOUTS else "no geometry"
        print(f"{code:>4} {c['tensors']:>8} {c['elements']:>14} {c['bytes']:>13} "
              f"{8.0 * c['bytes'] / c['elements']:>7.4f}  {line}")
        for name, got, want in c["bad"][:5]:
            print(f"     {name}: {got} bytes, the geometry says {want}")
    print(f"bit-exact: {exact} bytes ({100.0 * exact / total:.4f}%); decode not written: "
          f"{total - exact} bytes ({100.0 * (total - exact) / total:.4f}%)")
    bad = sum(len(c["bad"]) for c in per.values())
    if bad:
        print(f"{bad} payloads disagree with the geometry", file=sys.stderr)
    return 1 if bad else 0


def _token():
    """The HF token, when the container's repo is gated: `HF_TOKEN` or the CLI's cached token."""
    import pathlib
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if token:
        return token
    path = pathlib.Path.home() / ".cache" / "huggingface" / "token"
    return path.read_text().strip() if path.exists() else None


def _container(source, use_range):
    """`H.read_container`, but the header of a remote file is read by this tool's authenticated range
    request -- hgn_inventory.fetch() has no credential path, and a gated repo answers 401 without one."""
    if source.startswith(("http://", "https://")) and use_range:
        header = H.parse_header(_region(source, 0, H.HEAD_BYTES, use_range=True))
        need = header["table_at"] + header["tensors"] * H.ENTRY_BYTES
        blob = _region(source, 0, need, use_range=True)
        return header, H.parse_entries(blob[header["table_at"]:], header)
    return H.read_container(source, use_range=use_range)


def _region(source, offset, nbytes, use_range=False):
    """Exactly `nbytes` of a payload, from disk or by range request.

    hgn_inventory.fetch() reads from offset 0 only (it is the header reader), so a payload needs its own
    request -- with the same rule: a server that answers 200 instead of 206 is refusing, not cooperating.
    """
    if source.startswith(("http://", "https://")) and use_range:
        import urllib.request
        headers = {"Range": f"bytes={offset}-{offset + nbytes - 1}"}
        token = _token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(source, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as r:
            if r.status != 206:
                raise H.BadContainer(f"range request answered {r.status}, not 206")
            data = r.read(nbytes)
        if len(data) != nbytes:
            raise H.BadContainer(f"range request returned {len(data)} of {nbytes} bytes at {offset}")
        return data
    with open(source, "rb") as f:
        f.seek(offset)
        data = f.read(nbytes)
    if len(data) != nbytes:
        raise H.BadContainer(f"short read at {offset}: {len(data)} of {nbytes} bytes")
    return data


def read_gguf(path):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == GGUF_MAGIC, "magic"
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", data, 4)
    assert version == GGUF_VERSION and n_tensors and n_kv, (version, n_tensors, n_kv)
    pos = 24
    for _ in range(n_kv):
        n = struct.unpack_from("<Q", data, pos)[0]
        pos += 8 + n
        kind = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if kind == GGUF_STRING:
            n = struct.unpack_from("<Q", data, pos)[0]
            pos += 8 + n
        else:
            pos += 4
    infos = []
    for _ in range(n_tensors):
        n = struct.unpack_from("<Q", data, pos)[0]
        name = data[pos + 8:pos + 8 + n].decode()
        pos += 8 + n
        ndim = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        dims = struct.unpack_from(f"<{ndim}Q", data, pos)
        pos += 8 * ndim
        gtype, offset = struct.unpack_from("<IQ", data, pos)
        pos += 12
        infos.append((name, dims, gtype, offset))
    data_at = pos + (-pos % ALIGN)
    return infos, data, data_at


def self_test():
    cases, bad, tmp = [], 0, []

    def synth(tensors, tag=b"gguf-test"):
        with tempfile.NamedTemporaryFile(suffix=".hgn", delete=False) as f:
            f.write(H.build_container(tensors, tag))
            path = f.name
        tmp.append(path)
        return path

    def round_trip():
        path = synth([("a.weight", 0, (8, 4), 64, 0), ("b.weight", 4, (3,), 24, 0),
                      ("c.weight", 2, (20,), 40, 0), ("d.weight", 23, (64,), 33, 0)])
        out = path + ".gguf"
        tmp.append(out)
        rc = convert(path, out, allow_partial=True)
        infos, data, data_at = read_gguf(out)
        assert rc == 3, rc                        # the refused code is reported, the exact ones are written
        assert [i[0] for i in infos] == ["a.weight", "b.weight", "c.weight"], infos
        assert [i[2] for i in infos] == [GGML_TYPE_BF16, GGML_TYPE_I64, GGML_TYPE_F16], infos
        assert infos[0][1] == (4, 8), infos[0][1]          # ggml dims are fastest-varying first
        h, rows = H.read_container(path)
        exact_rows = [r for r in rows if r["dtype"] in EXACT or is_planar(r)]
        assert len(exact_rows) == len(infos), (len(exact_rows), len(infos))
        for (name, _, _, offset), row in zip(infos, exact_rows):
            got = data[data_at + offset:data_at + offset + row["bytes"]]
            want = _region(path, row["offset"], row["bytes"])
            assert got == want, f"{name} payload differs from the container"

    def refuses_a_code_with_no_twin():
        path = synth([("a.weight", 23, (64,), 33, 0)])
        out = path + ".gguf"
        tmp.append(out)
        rc = convert(path, out)
        assert rc == 3 and not os.path.exists(out), (rc, os.path.exists(out))

    def code_0_is_bf16_not_f16():
        """The tag, and the reason: the real hc_norm words are zero-centred norm weights as bf16, and ~1.5 as f16."""
        words = bytes.fromhex("0e3e0abf023c633d")            # the first 4 words of hc_norm.weight in v2
        as_bf16 = [struct.unpack("<f", b"\0\0" + words[2 * i:2 * i + 2])[0] for i in range(4)]
        as_f16 = [struct.unpack("<e", words[2 * i:2 * i + 2])[0] for i in range(4)]
        assert [round(v, 4) for v in as_bf16] == [0.1387, -0.5391, 0.0079, 0.0554], as_bf16
        assert [round(v, 2) for v in as_f16] == [1.51, -1.76, 1.0, 1.35], as_f16
        path = synth([("layers.0.attn_hyper_connection.hc_norm.weight", 0, (10240,), 20480, 0)])
        _, rows = H.read_container(path)
        with open(path, "r+b") as f:
            f.seek(rows[0]["offset"])
            f.write(words)
        out = path + ".gguf"
        tmp.append(out)
        assert convert(path, out) == 0
        infos, data, data_at = read_gguf(out)
        assert infos[0][2] == GGML_TYPE_BF16, infos[0][2]
        assert data[data_at + infos[0][3]:data_at + infos[0][3] + 8] == words, "the payload must be copied"

    def planar_q8_reinterleaves_into_ggml_q8_blocks():
        """halogen's GGUF path writes a Q8 row as codes-then-scales; the inverse is the ggml block order."""
        codes = [bytes(range(32)), bytes(range(32, 64))]
        scales = [struct.pack("<e", 0.5), struct.pack("<e", 0.25)]
        row = codes[0] + codes[1] + scales[0] + scales[1] + bytes(12)    # 64 elements, 80-byte row stride
        assert q8_planar_bytes((64,)) == 80 and q8_planar_bytes((2560, 640)) == 2560 * 688
        assert q8_blocks(row, (64,)) == scales[0] + codes[0] + scales[1] + codes[1]
        # the container's own 8.25 B/element q8 is a different arrangement and must not be read as this one
        assert not is_planar({"dtype": 11, "dims": (128,), "bytes": 1056})

    def planar_q8_converts_to_one_ggml_q8_tensor():
        plan = synth([("a.weight", 11, (64,), 80, 0)])
        payload = bytes(range(32)) + bytes(range(32, 64)) + struct.pack("<ee", 0.5, 0.25) + bytes(12)
        _, rows = H.read_container(plan)
        with open(plan, "r+b") as f:
            f.seek(rows[0]["offset"])
            f.write(payload)
        assert is_planar(rows[0]) and out_bytes(rows[0]) == 68, (is_planar(rows[0]), out_bytes(rows[0]))
        out = plan + ".gguf"
        tmp.append(out)
        assert convert(plan, out) == 0
        infos, data, data_at = read_gguf(out)
        assert len(infos) == 1 and infos[0][2] == GGML_TYPE_Q8_0 and infos[0][1] == (64,), infos
        got = data[data_at + infos[0][3]:data_at + infos[0][3] + 68]
        assert got == q8_blocks(payload, (64,)), "the GGUF must carry the re-interleaved ggml blocks"

    def geometry_reproduces_every_dtype():
        """The sizes the real container declares, one payload per code, all eight through `payload_bytes`."""
        want = [(0, (8, 4), 64), (2, (2,), 4), (4, (2,), 16), (5, (1, 2560), 64 + 1440),
                (7, (64, 64), 4352), (16, (8, 64), 256), (23, (128,), 66), (24, (10240, 320), 10240 * 272)]
        path = synth([(f"t{c}.weight", c, dims, nbytes, 0) for c, dims, nbytes in want])
        for code, dims, nbytes in want:
            assert payload_bytes(code, list(dims)) == nbytes, (code, dims, nbytes)
        assert audit(path) == 0, "the geometry must reproduce every payload it is given"

    def audit_names_a_payload_the_geometry_does_not_fit():
        path = synth([("a.weight", 7, (64, 64), 4352, 0), ("b.weight", 7, (64, 64), 4351, 0)])
        assert audit(path) == 1, "one byte short is a payload the geometry does not fit"

    def verify_identity_on_a_local_file():
        path = synth([("a.weight", 0, (16,), 32, 0), ("b.weight", 4, (2,), 16, 0)])
        assert verify(path) == 0

    def verify_catches_a_mangled_write():
        """The writer is the thing --verify has to see: zero the payloads it copies and the report must flip."""
        path = synth([("a.weight", 0, (16,), 32, 0)])
        real = write_gguf

        def zeroed(out, header, rows, payload):
            return real(out, header, rows, lambda r: bytes(r["bytes"]))

        globals()["write_gguf"] = zeroed
        try:
            assert verify(path) == 1, "a mangled write must not read as bit-exact"
        finally:
            globals()["write_gguf"] = real

    def a_payload_that_disagrees_with_its_dims_is_refused():
        # 32 elements of f16 are 64 bytes; a container that declares 40 must not convert silently
        path = synth([("a.weight", 0, (8, 4), 40, 0)])
        out = path + ".gguf"
        tmp.append(out)
        convert(path, out, allow_partial=True)
        assert not os.path.exists(out), "a container that lies about a payload length must not produce a file"

    cases = [("a container converts to a GGUF whose payloads are the container's bytes, bit for bit", round_trip, False),
             ("a code with no ggml twin is refused and no file is written", refuses_a_code_with_no_twin, False),
             ("a row-planar Q8 tensor is the same bytes in ggml block order", planar_q8_reinterleaves_into_ggml_q8_blocks, False),
             ("a row-planar Q8 tensor converts bit-exactly to one ggml Q8_0 tensor", planar_q8_converts_to_one_ggml_q8_tensor, False),
             ("the geometry reproduces every dtype code's declared payload size", geometry_reproduces_every_dtype, False),
             ("--audit names a payload the geometry does not fit", audit_names_a_payload_the_geometry_does_not_fit, False),
             ("code 0 converts as bf16, whose reading of the same words is the zero-centred one", code_0_is_bf16_not_f16, False),
             ("--verify reports identity for the exact codes", verify_identity_on_a_local_file, False),
             ("--verify reports a difference when the writer mangles a payload", verify_catches_a_mangled_write, False),
             ("a payload that disagrees with its dims stops the conversion", a_payload_that_disagrees_with_its_dims_is_refused, True)]
    for why, fn, want_raise in cases:
        ok, note = True, ""
        try:
            returned = fn()
            ok = (not want_raise) and (returned is None or bool(returned))
        except H.BadContainer as e:
            ok, note = want_raise, f" [{e}]"
        except Exception as e:                          # a crash is a failed case, not a crashed test
            ok, note = False, f" [{type(e).__name__}: {e}]"
        print(f"  {'ok  ' if ok else 'FAIL'}  {why}{note}")
        bad += not ok
    for path in tmp:
        try:
            os.unlink(path)
        except OSError:
            pass                                        # the assertion is the point; leftovers must not fail it
    print(f"hgn_to_gguf self-test: {len(cases) - bad}/{len(cases)} passed")
    return 0 if bad == 0 else 1


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    flags = [a for a in argv[1:] if a.startswith("--")]
    if "--self-test" in flags:
        return self_test()
    if not args:
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        print("usage: hgn_to_gguf.py FILE|URL (--convert OUT.gguf | --verify | --audit) [--range] [--allow-partial]",
              file=sys.stderr)
        return 2
    use_range = "--range" in flags
    if "--verify" in flags:
        return verify(args[0], use_range=use_range)
    if "--audit" in flags:
        return audit(args[0])
    out = None
    for flag in flags:
        if flag.startswith("--convert="):
            out = flag.split("=", 1)[1]
    if out is None:
        print("hgn_to_gguf: --convert=OUT.gguf is required", file=sys.stderr)
        return 2
    return convert(args[0], out, use_range=use_range, allow_partial="--allow-partial" in flags)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
