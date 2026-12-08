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

Code 23 (i4r, 93.4% of the trunk) is decoded here as one 128-row block at a time, un-rotated out of the
quantised basis: a bit-exact twin does not exist for it, because the vendor never materialises the weights --
their kernels rotate activations and round the output through f16/bf16.  `--i4r-check` decodes the format's
G4 vector with the file's own `suh`/`svh` sign planes and prints its sha256 and sum; both match the published
values exactly (128x640 values, `91af0751...`, -1.7032777070999146).  Converting the whole tensor is a
streaming job (62.3 GB in, 241 GB out if bf16), so `--convert` still refuses it by name.

`NOTICE` credits the format's author for this description.  What is still not described is i4r's rotated basis
and ht's rotation, so those two stay refused by name; q4c, q8g64 and q6g64 are fully specified and decode to
bf16 (`GGML_TYPE_BF16`), which is the store the format's own kernels write -- so the decoded values are the
ones the model's GPU would hold, not a re-quantisation.

The decoders are checked against the format's golden vectors: the expected f32 words of a real group of
`layers.0.mlp.shared_expert_gate.weight` (q4c), `mtp.layers.0.attn_hyper_connection.block_inject_weight` (q8g64)
and `layers.0.attn_hyper_connection.block_inject_weight` (q6g64) sit in `--self-test` as bit patterns, and
`--decode-check FILE` prints the sum and sha256 of a whole decoded tensor for the whole-tensor vectors.

`--convert` therefore writes every tensor whose values it can reproduce: codes 0, 2 and 4 byte for byte, and
codes 5, 7 and 24 decoded to bf16.  Measured on qwen38-flash-next-v2.hgn that is 3.93% of the payload
(0.3063% bit-exact, 3.6215% decoded); the other 96.07% is ht and i4r, and a container missing those is not a
model.  So `--convert` writes the part it can and exits 3 with the byte count it refused; `--allow-partial`
writes that partial GGUF anyway and still exits 3 -- a correct record of 3.93%, which will not load.  The
point is to report the missing 96% by name, not to guess it.

`--audit` is the same split per dtype: the geometry each code fits, whether any payload disagrees with it, and
how many bytes are exact, decodable and refused.  It needs only the header and the tensor table, so a
head-only copy of the container answers it too.

    hgn_to_gguf.py FILE|URL --convert=OUT.gguf [--range] [--allow-partial]
    hgn_to_gguf.py FILE|URL --verify [--range]     # compare the real bytes with what --convert writes
    hgn_to_gguf.py FILE|URL --audit [--range]      # every payload against the dtype geometry
    hgn_to_gguf.py FILE|URL --decode-check [--name=PATTERN]   # sum and sha256 of a decoded tensor
    hgn_to_gguf.py FILE|URL --i4r-check [--name=N] [--expert=E] [--first=R]   # one un-rotated 128-row block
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
GGML_TYPE_BF16 = 30                                              # ggml.h: the decoded codes land here

EXACT = {0: GGML_TYPE_BF16, 2: GGML_TYPE_F16, 4: GGML_TYPE_I64}
WIDTH = {0: 2, 2: 2, 4: 8}                                       # bytes per element, per exact code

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
    16: "ht: the payload is 4-bit codes; the .suh/.svh scales and the Hadamard rotation on top are not "
        "described, so its values cannot be recovered from the file",
    23: "i4r (93% of the container): the planes are pinned, but the values live in a rotated basis and the "
        "rotation is not described, so a decode would be an invention",
    11: "q8s32: 8-bit in an arrangement this tool has not seen: halogen's checkpoints use 1056 B per 128 (8.25 "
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


DECODES = {5, 7, 24}                        # the codes whose decode is written here


def _numpy():
    try:
        import numpy
    except ImportError:
        raise H.BadContainer("decoding a quantised payload needs numpy: the fields come apart elementwise, "
                             "and a pure-Python loop over 14.7e9 elements is not a decoder")
    return numpy


def _rows_k(dims):
    rows = 1
    for d in dims[:-1]:
        rows *= d
    return rows, dims[-1]


def _bf16(values):
    """f32 -> bf16 (ggml type 30), round to nearest even on the high half: the store the format's kernels use."""
    np = _numpy()
    u = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype("<u2").tobytes()


def _q4c(rows, k, payload):
    """64-byte f32 codebook, a 4-bit code plane (row stride k/2, 64-aligned), then one f16 per 32 elements."""
    np = _numpy()
    cb = np.frombuffer(payload, "<f4", count=16)
    codes = np.frombuffer(payload, np.uint8, count=rows * k // 2, offset=64).reshape(rows, k // 2)
    q = np.empty((rows, k), np.uint8)
    q[:, 0::2] = codes & 0x0F
    q[:, 1::2] = codes >> 4
    stride = _pad(k // 16, 16)                       # bytes per row: k/32 f16, padded to 16 B
    at = 64 + _pad(rows * k // 2, 64)
    d = np.frombuffer(payload, "<f2", count=rows * stride // 2, offset=at)
    d = d.reshape(rows, stride // 2)[:, :k // 32]
    return cb[q] * np.repeat(d.astype(np.float32), 32, axis=1)


def _q8g64(rows, k, payload):
    """Per row k unsigned 8-bit codes, then k/64 (d, m) f16 pairs: w = q*d + m, one multiply-add."""
    np = _numpy()
    stride = k + k // 16
    base = np.frombuffer(payload, np.uint8, count=rows * stride).reshape(rows, stride)
    q = base[:, :k].astype(np.float64)
    dm = np.ascontiguousarray(base[:, k:]).view("<f2").astype(np.float64).reshape(rows, k // 64, 2)
    w = q.reshape(rows, k // 64, 64) * dm[:, :, 0:1] + dm[:, :, 1:2]
    return w.astype(np.float32).reshape(rows, k)


def _q6g64(rows, k, payload):
    """Per row k/2 low-nibble bytes, k/4 high-2-bit bytes, then k/64 (d, m) f16 pairs; q = lo | hi << 4."""
    np = _numpy()
    stride = _pad(k * 13 // 16, 16)
    base = np.frombuffer(payload, np.uint8, count=rows * stride).reshape(rows, stride)
    lo, hi = base[:, :k // 2], base[:, k // 2:3 * k // 4]
    q = np.empty((rows, k), np.uint8)
    q[:, 0::2] = lo & 0x0F
    q[:, 1::2] = lo >> 4
    for i in range(4):
        q[:, i::4] |= ((hi >> (2 * i)) & 0x03) << 4
    wide = base[:, 3 * k // 4:3 * k // 4 + k // 16]   # k/32 f16 per row; rows are stride apart, not packed
    dm = np.ascontiguousarray(wide).view("<f2").astype(np.float64).reshape(rows, k // 64, 2)
    w = q.astype(np.float64).reshape(rows, k // 64, 64) * dm[:, :, 0:1] + dm[:, :, 1:2]
    return w.astype(np.float32).reshape(rows, k)


DECODER = {5: _q4c, 7: _q8g64, 24: _q6g64}


def decode_values(row, payload):
    """One payload as f32, element for element, row-major -- the tensor's values, not its bits.

    Each code is decoded the way the format's own kernel does it: q4c multiplies the f32 codebook level by the
    f16 scale in f32; q8g64 and q6g64 evaluate `q*d + m` (the product and sum are exact in f64, so the result
    equals the fused one).  A row whose qparam names the other form of the same code is refused rather than
    decoded with the wrong layout.
    """
    code = row["dtype"]
    if code not in DECODER:
        raise H.BadContainer(f"{row['name']}: dtype {code} has no decoder here "
                             f"({REFUSALS.get(code, 'unknown code')})")
    want = {5: 2, 7: 0, 24: 64}[code]
    if row["codec_param"] != want:
        raise H.BadContainer(f"{row['name']}: dtype {code} with qparam {row['codec_param']}; the layout "
                             f"decoded here is the qparam {want} one")
    rows, k = _rows_k(row["dims"])
    if len(payload) != payload_bytes(code, row["dims"]):
        raise H.BadContainer(f"{row['name']}: {len(payload)} bytes of payload for a {row['bytes']}-byte tensor")
    return DECODER[code](rows, k, payload)


def decode_bytes(row, payload):
    """One payload as bf16 LE, what `--convert` writes for a code that has to be decoded."""
    return _bf16(decode_values(row, payload))


def tensor_type(row):
    """The ggml type the GGUF declares: the bit-exact twin where ggml has one, bf16 where the payload has to be
    decoded (the store the format's own kernels write), and a refusal otherwise."""
    if row["dtype"] in DECODES:
        return GGML_TYPE_BF16
    if row["dtype"] not in EXACT:
        raise H.BadContainer(f"dtype {row['dtype']}: no bit-exact ggml twin and no decoder "
                             f"({REFUSALS.get(row['dtype'], 'unknown code')})")
    return EXACT[row["dtype"]]


def tensor_bytes(row):
    """The bytes the GGUF will hold for this row: the payload itself for an exact code, two per element for a
    decoded one."""
    return row["elements"] * 2 if row["dtype"] in DECODES else row["bytes"]


def _s(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def write_gguf(out, header, rows, payload):
    """`payload(row)` returns exactly `tensor_bytes(row)` of tensor data; GGUF v3, one data section, 32 B
    aligned."""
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
        infos += struct.pack("<I", tensor_type(row)) + struct.pack("<Q", cursor)
        offsets.append((cursor, row))
        cursor += (tensor_bytes(row) + ALIGN - 1) // ALIGN * ALIGN

    head = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(names), len(kv)) + metas + infos
    head += bytes((-len(head)) % ALIGN)
    out.write(head)
    for offset, row in offsets:
        out.write(payload(row))
        out.write(bytes((-tensor_bytes(row)) % ALIGN))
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
    written = [r for r in rows if r["dtype"] in EXACT or r["dtype"] in DECODES]
    for row in written:
        _check_width(row)                       # the container's payload must be the size its dims say
    refused = [r for r in rows if r["dtype"] not in EXACT and r["dtype"] not in DECODES]
    refused_bytes = sum(r["bytes"] for r in refused)
    for code in sorted({r["dtype"] for r in refused}):
        group = [r for r in refused if r["dtype"] == code]
        print(f"refused dtype {code}: {len(group)} tensors, {sum(r['bytes'] for r in group)} bytes -- "
              f"{REFUSALS.get(code, 'unknown code')}", file=sys.stderr)
    exact = [r for r in written if r["dtype"] in EXACT]
    decoded = [r for r in written if r["dtype"] in DECODES]
    print(f"bit-exact: {len(exact)} tensors, {sum(r['bytes'] for r in exact)} bytes; "
          f"decoded to bf16: {len(decoded)} tensors, {sum(r['bytes'] for r in decoded)} bytes in, "
          f"{sum(r['elements'] * 2 for r in decoded)} out; "
          f"refused: {len(refused)} tensors, {refused_bytes} bytes", file=sys.stderr)
    if refused and not allow_partial:
        print(f"hgn_to_gguf: refusing to write a GGUF missing {refused_bytes} bytes; "
              f"--allow-partial writes everything else", file=sys.stderr)
        return 3

    def payload(row):
        raw = _region(source, row["offset"], row["bytes"], use_range=use_range)
        return decode_bytes(row, raw) if row["dtype"] in DECODES else raw

    with open(out_path, "wb") as out:
        n = write_gguf(out, header, written, payload)
    print(f"wrote {n} tensors to {out_path} ({os.path.getsize(out_path)} bytes)")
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
    for code in sorted(set(EXACT) | DECODES):
        group = [r for r in rows if r["dtype"] == code]
        if not group:
            continue
        row = group[0]
        _check_width(row)
        before = _region(source, row["offset"], row["bytes"], use_range=use_range)
        want = decode_bytes(row, before) if code in DECODES else before
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            path = f.name
        try:
            with open(path, "wb") as out:
                write_gguf(out, header, [row], lambda r: want)
            infos, data, data_at = read_gguf(path)
            at = data_at + infos[0][3]
            written = data[at:at + len(want)]
            ok = (infos[0][0] == row["name"] and infos[0][2] == tensor_type(row)
                  and list(infos[0][1]) == list(reversed(row["dims"])) and written == want)
        finally:
            os.unlink(path)
        how = "decoded" if code in DECODES else "bit-exact"
        print(f"dtype {code} -> ggml {tensor_type(row)}  {row['name']}  {len(want)} bytes  {how}"
              f"{'' if ok else '  DIFFERS'}")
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
        c = per.setdefault(row["dtype"], {"tensors": 0, "elements": 0, "bytes": 0, "bad": []})
        c["tensors"] += 1
        c["elements"] += row["elements"]
        c["bytes"] += row["bytes"]
        want = payload_bytes(row["dtype"], row["dims"])
        if want != row["bytes"]:
            c["bad"].append((row["name"], row["bytes"], want))
    exact = sum(c["bytes"] for code, c in per.items() if code in EXACT)
    decoded = sum(c["bytes"] for code, c in per.items() if code in DECODES)
    total = sum(c["bytes"] for c in per.values())
    print(f"{header['tag']}: {len(rows)} tensors, {total} payload bytes in a {header['file_bytes']}-byte file")
    print(f"{'code':>4} {'tensors':>8} {'elements':>14} {'bytes':>13} {'bpw':>7}  geometry")
    for code in sorted(per):
        c = per[code]
        line = LAYOUTS[code][2] if code in LAYOUTS else "no geometry"
        print(f"{code:>4} {c['tensors']:>8} {c['elements']:>14} {c['bytes']:>13} "
              f"{8.0 * c['bytes'] / c['elements']:>7.4f}  {line}")
        for name, got, want in c["bad"][:5]:
            print(f"     {name}: {got} bytes, the geometry says {want}")
    refused = total - exact - decoded
    print(f"bit-exact: {exact} bytes ({100.0 * exact / total:.4f}%); decoded to bf16: {decoded} bytes "
          f"({100.0 * decoded / total:.4f}%); refused: {refused} bytes ({100.0 * refused / total:.4f}%)")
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


# The format's own test vectors: one group of a real tensor, as the codebook / codes / scales it reads and the
# f32 words it must decode to.  Group 0 of `layers.0.mlp.shared_expert_gate.weight` (q4c, [1, 2560]):
GOLD_Q4C_CODEBOOK = "9e197ebfc2fa2abf6f2eeabe01c09ebe108553bef2c603bea4aa94bd8baabebc44afbb3c3bdc9b3ddffb0a3e69245e3e4901a33ed6fae63e1c10283f0000803f"
GOLD_Q4C_NIBBLES = "b9a2288da68a547754732c89f8b8b286"
GOLD_Q4C_SCALE = "f023"                       # f16 0.0155029296875, file order (LE)
GOLD_Q4C_WORDS = [0x3a9aa483, 0x3b5c6820, 0xbbe85a12, 0x3b09e5e7, 0x39ba37e5, 0xbbe85a12, 0x3be52ce0,
                  0x39ba37e5, 0xba93814f, 0x3b09e5e7, 0x3b09e5e7, 0x39ba37e5, 0xbb51de06, 0xbb02bf64,
                  0xb9bd2d36, 0xb9bd2d36, 0xbb51de06, 0xbb02bf64, 0xbb9d8281, 0xb9bd2d36, 0x3ba1bb46,
                  0xbbe85a12, 0x3a9aa483, 0x39ba37e5, 0x39ba37e5, 0x3c7e0000, 0x39ba37e5, 0x3b5c6820,
                  0xbbe85a12, 0x3b5c6820, 0xba93814f, 0x39ba37e5]
GOLD_Q4C_BF16 = ["3a9b", "3b5c", "bbe8", "3b0a", "39ba", "bbe8", "3be5", "39ba", "ba94", "3b0a", "3b0a",
                 "39ba", "bb52", "bb03", "b9bd", "b9bd", "bb52", "bb03", "bb9e", "b9bd", "3ba2", "bbe8",
                 "3a9b", "39ba", "39ba", "3c7e", "39ba", "3b5c", "bbe8", "3b5c", "ba94", "39ba"]
# Row 0, group 0 of `mtp.layers.0.attn_hyper_connection.block_inject_weight` (q8g64, [4, 10240]):
GOLD_Q8_CODES = ("08475a645e3d4d355126835b00591838483f3565367846ad4f565c48ae7643537b47164f5a656453"
                 "533b32574963ff3c3d614f7147119b7325632c3e43184947")
GOLD_Q8_DM = "eb1438ae"                       # f16 d 0.001200676, f16 m -0.09716797
GOLD_Q8_WORDS = [0xbdb35400, 0xbc434c00, 0x3c327800, 0x3cbb9800, 0x3c809400, 0xbcc40200, 0xbb9a8800,
                 0xbd095900, 0x38b60000, 0xbd531e00, 0x3d764100, 0x3c462400, 0xbdc70000, 0x3c1ecc00,
                 0xbd8bfc00, 0xbcf53000, 0xbc2fa000, 0xbcb05600, 0xbd095900, 0x3cc56e00, 0xbd046e00,
                 0x3d402800, 0xbc56f800, 0x3de26780, 0xbb17b000, 0x3bc79000, 0x3c59d000, 0xbc2fa000,
                 0x3de4dd00, 0x3d365200, 0xbc88fe00, 0x3b231000, 0x3d4ee900, 0xbc434c00, 0xbd90e700,
                 0xbb17b000, 0x3c327800, 0x3cc56e00, 0x3cbb9800, 0x3b231000, 0x3b231000, 0xbcd7ae00,
                 0xbd181a00, 0x3beee800, 0xbc1bf400, 0x3cb1c200, 0x3e560540, 0xbccdd800, 0xbcc40200,
                 0x3c9e1600, 0xbb17b000, 0x3d1dbb00, 0xbc434c00, 0xbd9d3280, 0x3db62480, 0x3d279100,
                 0xbd580900, 0x3cb1c200, 0xbd359c00, 0xbcba2c00, 0xbc88fe00, 0xbd8bfc00, 0xbc1bf400,
                 0xbc434c00]
# Row 0, group 0 of `layers.0.attn_hyper_connection.block_inject_weight` (q6g64, [4, 10240]):
GOLD_Q6_LO = "f3cf8c5b55014f70ce6c3bc9734a1dfc169f51e7cfc0051123f56448682ad5a8"
GOLD_Q6_HI = "5659aaa9d5699e59555a65a1d9655a6a"
GOLD_Q6_DM = "c715a8a9"                       # f16 d 0.001410484, f16 m -0.04418945
GOLD_Q6_WORDS = [0x3ba9a800, 0xb9f38000, 0xb9f38000, 0xbb99e000, 0xbb99e000, 0x3c486000, 0xbbc81800,
                 0xbc6eb400, 0x3c030c00, 0x3c030c00, 0x3b1a7000, 0x3a780000, 0xb9f38000, 0x3bd7e000,
                 0x3a780000, 0x3c314400, 0xbaf5c000, 0xbb99e000, 0xbb99e000, 0x3d02fa00, 0xbbc81800,
                 0x3ba9a800, 0x3c5f7c00, 0xbb99e000, 0x3ba9a800, 0x3d08c100, 0xbbf65000, 0x3bd7e000,
                 0xbb575000, 0x3b1a7000, 0xbb99e000, 0xb9f38000, 0xbc579800, 0xbca59200, 0xb9f38000,
                 0xbc124400, 0x3b1a7000, 0x3c030c00, 0xbc407c00, 0xbaf5c000, 0xb9f38000, 0xbb99e000,
                 0x3a780000, 0xbb99e000, 0xbc6eb400, 0xbd350000, 0x3b1a7000, 0x3b1a7000, 0xbc8e7600,
                 0x3b76e000, 0xbc6eb400, 0x3d36f900, 0xbc82e800, 0xbc579800, 0x3c486000, 0xbc82e800,
                 0x3c486000, 0x3c1a2800, 0xbbf65000, 0xbc9a0400, 0x3c030c00, 0x3c9df600, 0x3c486000,
                 0xbbf65000]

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
        exact_rows = [r for r in rows if r["dtype"] in EXACT]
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

    def _golden_row(dtype, dims, param):
        elements = 1
        for d in dims:
            elements *= d
        return {"name": "g.weight", "dtype": dtype, "dims": list(dims), "elements": elements,
                "bytes": payload_bytes(dtype, list(dims)), "codec_param": param}

    def q4c_golden():
        np = _numpy()
        row = _golden_row(5, (1, 32), 2)
        payload = bytearray(row["bytes"])
        payload[0:64] = bytes.fromhex(GOLD_Q4C_CODEBOOK)
        payload[64:80] = bytes.fromhex(GOLD_Q4C_NIBBLES)
        at = 64 + _pad(1 * 32 // 2, 64)
        payload[at:at + 2] = bytes.fromhex(GOLD_Q4C_SCALE)
        vals = decode_values(row, bytes(payload))
        assert vals.ravel().view(np.uint32).tolist() == GOLD_Q4C_WORDS, vals.ravel().view(np.uint32).tolist()[:4]
        bf = np.frombuffer(decode_bytes(row, bytes(payload)), "<u2").tolist()
        assert bf == [int(w, 16) for w in GOLD_Q4C_BF16], "the bf16 store differs"

    def q8g64_golden():
        np = _numpy()
        row = _golden_row(7, (1, 64), 0)
        payload = bytes.fromhex(GOLD_Q8_CODES) + bytes.fromhex(GOLD_Q8_DM)
        assert len(payload) == row["bytes"], (len(payload), row["bytes"])
        vals = decode_values(row, payload)
        assert vals.ravel().view(np.uint32).tolist() == GOLD_Q8_WORDS, vals.ravel().view(np.uint32).tolist()[:4]

    def q6g64_golden():
        np = _numpy()
        row = _golden_row(24, (1, 64), 64)
        payload = bytes.fromhex(GOLD_Q6_LO) + bytes.fromhex(GOLD_Q6_HI) + bytes.fromhex(GOLD_Q6_DM)
        payload += bytes(row["bytes"] - len(payload))     # a 64-wide row pads 52 bytes of fields to 16 B
        vals = decode_values(row, payload)
        assert vals.ravel().view(np.uint32).tolist() == GOLD_Q6_WORDS, vals.ravel().view(np.uint32).tolist()[:4]

    def a_decoded_tensor_is_written_as_bf16():
        """One q6g64 tensor through the whole writer: type 30, elements x 2 bytes, and the decoded values."""
        np = _numpy()
        payload = bytes.fromhex(GOLD_Q6_LO) + bytes.fromhex(GOLD_Q6_HI) + bytes.fromhex(GOLD_Q6_DM)
        payload += bytes(64 - len(payload))
        path = synth([("q6.weight", 24, (1, 64), 64, 0, 64)])
        with open(path, "r+b") as f:                    # the fixture pads payloads; put the vector in place
            header, rows = H.read_container(path)
            f.seek(rows[0]["offset"])
            f.write(payload)
        out = path + ".gguf"
        tmp.append(out)
        assert convert(path, out) == 0, "a decodable code must not be refused"
        infos, data, data_at = read_gguf(out)
        want = decode_bytes(H.read_container(path)[1][0], payload)
        assert infos[0][2] == GGML_TYPE_BF16, infos[0][2]
        assert data[data_at + infos[0][3]:data_at + infos[0][3] + len(want)] == want
        assert len(want) == 64 * 2, len(want)

    def hadamard_is_orthonormal():
        np = _numpy()
        h = _h128()
        assert h.shape == (128, 128), h.shape
        assert np.allclose(h @ h.T, np.eye(128), atol=1e-15), "H128 must be its own inverse"
        assert h[0, 0] > 0 and abs(h[1, 0] - 1 / np.sqrt(128)) < 1e-15, "natural order, 1/sqrt(128)"

    def i4r_block_unrotates_both_axes():
        """A 128-row block with known codes, scales and sign planes, un-rotated against a direct computation."""
        np = _numpy()
        k, rows = 128, 128
        packed = np.arange(rows * k // 2, dtype=np.uint64) % 251
        packed = np.frombuffer((packed & 0xFF).astype(np.uint8).tobytes(), np.uint8).reshape(rows, k // 2)
        q = np.empty((rows, k), np.uint8)
        q[:, 0::2] = packed & 0x0F
        q[:, 1::2] = packed >> 4
        scales = np.where(np.arange(rows) % 2 == 0, 0.011, -0.007).astype("<f2")   # one per row: k is 128
        su = np.where(np.arange(k) % 3 == 0, -1.0, 1.0)
        sv = np.where(np.arange(rows) % 5 == 0, -1.0, 1.0)
        s = scales.astype(np.float64).reshape(rows, 1)
        wr = (q.astype(np.float64) - 8.0) * s
        got = i4r_block(packed.tobytes(), scales.tobytes(), rows, k, su, sv)
        h = _h128()
        want = (sv[:, None] * (h @ wr @ h) * su[None, :]).astype(np.float32)
        assert np.array_equal(got, want), np.abs(got - want).max()

    def q4c_in_its_other_qparam_is_refused():
        payload = bytes(64 + 64 + 16)
        row = _golden_row(5, (1, 32), 1)                 # qparam 1 is the interleaved form, not the planar one
        decode_values(row, payload)

    cases = [("a container converts to a GGUF whose payloads are the container's bytes, bit for bit", round_trip, False),
             ("a code with no ggml twin is refused and no file is written", refuses_a_code_with_no_twin, False),
             ("the geometry reproduces every dtype code's declared payload size", geometry_reproduces_every_dtype, False),
             ("--audit names a payload the geometry does not fit", audit_names_a_payload_the_geometry_does_not_fit, False),
             ("code 0 converts as bf16, whose reading of the same words is the zero-centred one", code_0_is_bf16_not_f16, False),
             ("--verify reports identity for the exact codes", verify_identity_on_a_local_file, False),
             ("--verify reports a difference when the writer mangles a payload", verify_catches_a_mangled_write, False),
             ("a payload that disagrees with its dims stops the conversion", a_payload_that_disagrees_with_its_dims_is_refused, True),
             ("q4c decodes the format's golden vector, value for value and in bf16", q4c_golden, False),
             ("q8g64 decodes the format's golden vector, value for value", q8g64_golden, False),
             ("q6g64 decodes the format's golden vector, value for value", q6g64_golden, False),
             ("a decoded tensor is written as bf16 and holds the decoded values", a_decoded_tensor_is_written_as_bf16, False),
             ("q4c in its other qparam is refused, not decoded as if it were planar", q4c_in_its_other_qparam_is_refused, True),
             ("the Sylvester Hadamard H128 is orthonormal, natural order", hadamard_is_orthonormal, False),
             ("an i4r block is un-rotated on both 128 axes with its sign planes", i4r_block_unrotates_both_axes, False)]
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


def _h128():
    """Sylvester Hadamard H128 in natural index order, H[i, j] = (-1)^popcount(i & j) / sqrt(128)."""
    np = _numpy()
    h = np.array([[1.0]])
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(128.0)


def i4r_block(codes, scales, rows, k, su, sv):
    """One 128-row block of an i4r tensor, un-rotated out of the quantised basis.

    `W = diag(sv) . H128blk(N) . Wr . H128blk(K) . diag(su)` with `Wr = (q - 8) * s`, computed in f64 and
    rounded once, because the vendor never materialises W: their kernels rotate activations and round the
    output through f16/bf16, so a second implementation agrees to about one f32 ulp, not bit for bit.
    """
    np = _numpy()
    q = np.empty((rows, k), np.uint8)
    packed = np.frombuffer(codes, np.uint8).reshape(rows, k // 2)
    q[:, 0::2] = packed & 0x0F
    q[:, 1::2] = packed >> 4
    s = np.frombuffer(scales, "<f2").astype(np.float64).reshape(rows, k // 128)
    wr = (q.astype(np.float64) - 8.0) * np.repeat(s, 128, axis=1)
    h = _h128()
    w = h @ wr
    for at in range(0, k, 128):
        w[:, at:at + 128] = w[:, at:at + 128] @ h
    return (sv[:, None] * w * su[None, :]).astype(np.float32)


def i4r_check(source, name, expert, first, use_range=True):
    """Decode one 128-row block of an i4r tensor with the file's own sign planes, and print its fingerprint.

    The block is the format's G4 vector: `layers.0.mlp.experts.down_proj.weight`, expert 0, rows 0..127, whose
    sha256 and sum are published with the layout.  A block starts on a 128-row boundary inside one expert,
    because a rotation block never straddles two.
    """
    import hashlib
    import math
    header, rows = _container(source, use_range)
    by_name = {r["name"]: r for r in rows}
    row = by_name[name]
    if row["dtype"] != 23:
        raise H.BadContainer(f"{name}: dtype {row['dtype']}, not i4r")
    dims = row["dims"]
    if len(dims) != 3:
        raise H.BadContainer(f"{name}: dims {dims}; an i4r tensor is [experts, n, k]")
    experts, n, k = dims
    rows_per = 128

    def plane(key):
        sibling = by_name[key]
        return np_f16(_region(source, sibling["offset"], sibling["bytes"], use_range=use_range))

    if ".down_proj.weight" in name:              # its input plane is its own .suh, its output .svh
        su_name, sv_name = name.replace(".weight", ".suh"), name.replace(".weight", ".svh")
    elif ".gate_up_proj.weight" in name:         # one input plane serves the layer's experts
        su_name = name.split(".experts.")[0] + ".experts.su"
        sv_name = name.replace(".weight", ".svh")
    else:
        raise H.BadContainer(f"{name}: no sign planes known for this tensor")
    su, sv = plane(su_name), plane(sv_name)
    if len(su) < k or len(sv) != n:
        raise H.BadContainer(f"{name}: planes are {len(su)} in / {len(sv)} out, the tensor is {k} in / {n} out")
    su = su[:k].astype(_numpy().float64)
    sv = sv[first:first + rows_per].astype(_numpy().float64)
    codes_at = row["offset"] + expert * n * (k // 2) + first * (k // 2)
    codes = _region(source, codes_at, rows_per * (k // 2), use_range=use_range)
    scales_at = (row["offset"] + _pad(experts * n * k // 2, 64)      # one plane after the whole code plane
                 + (expert * n + first) * (k // 128) * 2)
    scales = _region(source, scales_at, rows_per * (k // 128) * 2, use_range=use_range)
    w = i4r_block(codes, scales, rows_per, k, su, sv)
    print(f"{name}  expert {expert} rows {first}..{first + rows_per - 1}  [{rows_per}, {k}]  "
          f"sha256 {hashlib.sha256(w.astype('<f4').tobytes()).hexdigest()}  "
          f"sum {math.fsum(float(x) for x in w.ravel())!r}")
    return w


def np_f16(raw):
    np = _numpy()
    return np.frombuffer(raw, "<f2").astype(np.float32)


def decode_check(source, pattern, use_range=False):
    """Sum and sha256 of a decoded tensor's f32 values -- the shape the whole-tensor golden vectors are in.

    A group's words (the self-test) pin the arithmetic; a whole tensor's hash also pins the plane offsets, the
    row stride and the padding at the scale of the real file, which is where a layout mistake shows up.
    """
    import hashlib
    import math
    header, rows = _container(source, use_range)
    done = 0
    for row in rows:
        if row["dtype"] not in DECODES or (pattern and pattern not in row["name"]):
            continue
        raw = _region(source, row["offset"], row["bytes"], use_range=use_range)
        vals = decode_values(row, raw).astype("<f4")
        total = math.fsum(float(x) for x in vals.ravel())
        print(f"{row['name']}  dtype {row['dtype']}  dims {tuple(row['dims'])}  {vals.size} values  "
              f"sum {total!r}  sha256 {hashlib.sha256(vals.tobytes()).hexdigest()}")
        done += 1
    if not done:
        print(f"hgn_to_gguf: no decodable tensor matches {pattern!r}", file=sys.stderr)
        return 1
    return 0


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    flags = [a for a in argv[1:] if a.startswith("--")]
    if "--self-test" in flags:
        return self_test()
    if not args:
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        print("usage: hgn_to_gguf.py FILE|URL (--convert=OUT.gguf | --verify | --audit | --decode-check) "
              "[--range] [--allow-partial] [--name=PATTERN]",
              file=sys.stderr)
        return 2
    use_range = "--range" in flags or "--decode-check" in flags
    if "--decode-check" in flags:
        pattern = ""
        for flag in flags:
            if flag.startswith("--name="):
                pattern = flag.split("=", 1)[1]
        return decode_check(args[0], pattern, use_range=use_range)
    if "--i4r-check" in flags:
        name, expert, first = "layers.0.mlp.experts.down_proj.weight", 0, 0
        for flag in flags:
            key, _, value = flag.partition("=")
            if key == "--name":
                name = value
            elif key == "--expert":
                expert = int(value)
            elif key == "--first":
                first = int(value)
        i4r_check(args[0], name, expert, first, use_range=True)
        return 0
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
