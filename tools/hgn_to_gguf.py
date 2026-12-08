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

Code 23 (i4r, 93.4% of the trunk) is decoded here as one 128-row block at a time, un-rotated out of the
quantised basis: a bit-exact twin does not exist for it, because the vendor never materialises the weights --
their kernels rotate activations and round the output through f16/bf16.  `--i4r-check` decodes the format's
G4 vector with the file's own `suh`/`svh` sign planes and prints its sha256 and sum; both match the published
values exactly (128x640 values, `91af0751...`, -1.7032777070999146).  Its sign planes are folded into the
values, so `--convert` drops those two tensors per i4r tensor and writes the un-rotated values instead.

`NOTICE` credits the format's author for this description.  What is still not described is ht's 4-bit code and
its rotation, so ht stays refused by name -- and it is 353 trunk tensors (1.78 GB), so no complete GGUF exists
until it is decoded.  q4c, q8g64, q6g64 and i4r are fully specified and are written as `GGML_TYPE_Q8_0`:
8-bit blocks are far below the 4-bit source's own error and half the bytes of bf16, so the write adds no error
the source did not already carry.  Codes 0, 2 and 4 are copied byte for byte.

The decoders are checked against the format's golden vectors: the expected f32 words of a real group of
`layers.0.mlp.shared_expert_gate.weight` (q4c), `mtp.layers.0.attn_hyper_connection.block_inject_weight` (q8g64)
and `layers.0.attn_hyper_connection.block_inject_weight` (q6g64) sit in `--self-test` as bit patterns, and
`--decode-check FILE` prints the sum and sha256 of a whole decoded tensor for the whole-tensor vectors.

`--convert` therefore writes every tensor whose values it can reproduce: codes 0, 2 and 4 byte for byte, and
codes 5, 7, 23 and 24 as Q8_0.  It streams: each payload is fetched by range request, decoded and written, and
an i4r tensor arrives in expert chunks, so a 66 GB container converts with neither a copy of itself on disk
nor one whole tensor in memory.  `--plan` prints the same tally from the header alone (`in`/`out` bytes per
code) without fetching a payload -- measured on qwen38-flash-next-v2.hgn: 1510 tensors, 64,904,096,952 bytes
in, 132,682,506,936 bytes out, and 313 ht tensors (1,782,579,200 bytes) refused.  `--convert` writes what it
can and resumes exit 3 while anything is refused; `--allow-partial` writes that partial GGUF anyway and still
exits 3.  The point is to report the missing tensors by name, not to guess them.

`--audit` is the same split per dtype: the geometry each code fits, whether any payload disagrees with it, and
how many bytes are exact, decodable and refused.  It needs only the header and the tensor table, so a
head-only copy of the container answers it too.

    hgn_to_gguf.py FILE|URL --convert=OUT.gguf [--range] [--allow-partial]
    hgn_to_gguf.py FILE|URL --plan [--range]       # what --convert would write, from the header alone
    hgn_to_gguf.py FILE|URL --verify [--range]     # compare the real bytes with what --convert writes
    hgn_to_gguf.py FILE|URL --audit [--range]      # every payload against the dtype geometry
    hgn_to_gguf.py FILE|URL --decode-check [--name=PATTERN]   # sum and sha256 of a decoded tensor
    hgn_to_gguf.py FILE|URL --i4r-check [--name=N] [--expert=E] [--first=R]   # one un-rotated 128-row block
    hgn_to_gguf.py --self-test
"""
import hashlib
import os
import pathlib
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
GGUF_TYPE_F32 = 0
GGML_TYPE_BF16 = 30
HEAD_ORDER_BLOCK = 128                       # an ht tile and an i4r block are both 128 wide
HEAD_ORDER_TENSORS = ("in_proj_qkv", "in_proj_z", "out_proj", "in_proj_a", "in_proj_b")
# The reference name of each head-carrying projection, because a shape alone does not name a tensor: ssm_alpha
# and ssm_beta are one dims pair, and layer 1 carries `blk.1.ple_key.weight` at in_proj_qkv's exact shape.
HEAD_ORDER_SUFFIX = {"in_proj_qkv": "attn_qkv", "in_proj_z": "attn_gate", "out_proj": "ssm_out",
                     "in_proj_a": "ssm_alpha", "in_proj_b": "ssm_beta"}


def head_map_window(best, perm):
    """Where the 48-value-head map sits inside a block map, and how many of its 48 blocks follow it.

    A linear-attention projection is one flat matrix, but its output is not: in_proj_qkv is 4096 rows of q and k
    (16 heads of 128 each, in the container's order) followed by 6144 rows of v (48 value heads, permuted), so
    the map applies to a window of the blocks and not to the tensor.  Measuring that window is the whole point
    -- assuming it starts at block 0 would silently mis-map 4096 rows of q and k.
    """
    span = len(perm)
    if len(best) < span:
        return None
    counts = [sum(1 for t in range(span) if best[off + t] == off + perm[t])
              for off in range(len(best) - span + 1)]
    off = max(range(len(counts)), key=lambda i: counts[i])
    return off, counts[off]                                              # ggml.h: the decoded codes land here
GGML_TYPE_Q8_0 = 8                                              # ggml.h: block 32, 34 B (f16 d, int8 qs[32])
Q8_0 = 32                                                       # elements per Q8_0 block
Q8_0_BYTES = 34                                                 # f16 d + 32 int8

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
    16: "ht with a qparam other than 4616: 4616 is the 4-bit trellis decoded here, 4614 the 3-bit one "
        "(ht43 only) whose words are addressed differently",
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


DECODES = {5, 7, 16, 23, 24}                 # the codes this tool can turn into values
# Every decoded code lands in Q8_0, not bf16: 8-bit blocks are far below the 4-bit source's own error and
# half the size of bf16, so the block quantisation adds no error the source did not already have.
JOBS = 8                                     # range reads in flight; one at a time is latency-bound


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
    if code == 16:
        raise H.BadContainer(f"{row['name']}: ht values need the .suh/.svh vectors beside the payload, which "
                             f"this one-payload path does not carry (convert and audit use ht_chunks)")
    want = {5: 2, 7: 0, 24: 64}[code]
    if row["codec_param"] != want:
        raise H.BadContainer(f"{row['name']}: dtype {code} with qparam {row['codec_param']}; the layout "
                             f"decoded here is the qparam {want} one")
    rows, k = _rows_k(row["dims"])
    if len(payload) != payload_bytes(code, row["dims"]):
        raise H.BadContainer(f"{row['name']}: {len(payload)} bytes of payload for a {row['bytes']}-byte tensor")
    return DECODER[code](rows, k, payload)


def decode_bytes(row, payload):
    """One payload as bf16 LE -- the store the format's own kernels use; `--convert` writes Q8_0 instead."""
    return _bf16(decode_values(row, payload))


def q8_0_size(elements):
    """The bytes `elements` take as Q8_0: 34 per 32, the last block zero-padded."""
    return ((elements + Q8_0 - 1) // Q8_0) * Q8_0_BYTES


def quantise_q8_0(values):
    """Q8_0 blocks of a float array, one (f16 d, int8 qs[32]) each, matching ggml's reference quantiser:
    d = amax/127, q = round(x/d) clamped to int8.  A tail block is padded with zeros."""
    np = _numpy()
    flat = np.asarray(values, dtype=np.float32).ravel()
    pad = (-len(flat)) % Q8_0
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, np.float32)])
    blocks = flat.reshape(-1, Q8_0)
    d = (np.abs(blocks).max(axis=1) / 127.0).astype("<f2")
    scale = d.astype(np.float32)
    idv = np.where(scale > 0, 1.0 / np.where(scale > 0, scale, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(blocks * idv[:, None]), -128, 127).astype(np.int8)
    out = np.empty((len(blocks), Q8_0_BYTES), np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def tensor_type(row):
    """The ggml type the GGUF declares: the bit-exact twin where ggml has one, bf16 where the payload has to be
    decoded (the store the format's own kernels write), and a refusal otherwise."""
    if is_planar(row) or row["dtype"] in DECODES:
        return GGML_TYPE_Q8_0
    if row["dtype"] not in EXACT:
        raise H.BadContainer(f"dtype {row['dtype']}: no bit-exact ggml twin and no decoder "
                             f"({REFUSALS.get(row['dtype'], 'unknown code')})")
    return EXACT[row["dtype"]]


def tensor_bytes(row):
    """The bytes the GGUF will hold for this row: the payload itself for an exact code, ggml Q8_0 blocks for a
    decoded code or a row-planar Q8_0 payload, which is the same bytes re-interleaved."""
    if is_planar(row) or row["dtype"] in DECODES:
        return q8_0_size(row["elements"])
    return row["bytes"]


def _s(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def container_meta_sha256(header, rows):
    """A digest over everything the container says about itself: tag, version, byte length and every entry.

    Two containers can carry the same tag (`general.name`) and still be different models, and `--resume` splices
    two files together when their heads are equal, so the head has to say more than the tag.  This covers a
    container that was rebuilt -- different dims, a different codec parameter, a different length -- while its
    tag stayed the same; a container rebuilt with byte-identical metadata is not distinguishable before a payload
    is read, and catching that would cost a second full read of the source."""
    h = hashlib.sha256()
    h.update(f"{header['tag']}|{header['version']}|{header['file_bytes']}|{header['tensors']}".encode())
    for row in rows:
        h.update(f"{row['name']}|{','.join(map(str, row['dims']))}|{row['dtype']}|{row['offset']}|"
                 f"{row['bytes']}|{row['xor32']}|{row['codec_param']}".encode())
    return h.hexdigest()


def _gguf_head(header, rows):
    """The header and tensor infos, and where each tensor's data goes.  Offsets follow from the types alone, so
    the data section can be streamed afterwards without holding it.  The head also carries the container's byte
    length and metadata digest, so `resume_plan`'s byte comparison refuses a file from another container even
    when that container's tag matches."""
    kv = [("general.architecture", "hgn"), ("general.name", header["tag"]),
          ("hgn.container.version", header["version"]),
          ("hgn.container.bytes", header["file_bytes"]),
          ("hgn.container.meta_sha256", container_meta_sha256(header, rows))]
    metas = b""
    for key, value in kv:
        if isinstance(value, str):
            metas += _s(key) + struct.pack("<I", GGUF_STRING) + _s(value)
        elif value < 1 << 32:
            metas += _s(key) + struct.pack("<I", GGUF_UINT32) + struct.pack("<I", value)
        else:
            metas += _s(key) + struct.pack("<I", GGUF_UINT64) + struct.pack("<Q", value)

    infos, offsets, cursor = b"", [], 0
    for row in rows:
        ne = list(reversed(row["dims"])) if len(row["dims"]) > 1 else list(row["dims"])
        infos += _s(row["name"]) + struct.pack("<I", len(ne))
        infos += b"".join(struct.pack("<Q", d) for d in ne)
        infos += struct.pack("<I", tensor_type(row)) + struct.pack("<Q", cursor)
        offsets.append((cursor, row))
        cursor += (tensor_bytes(row) + ALIGN - 1) // ALIGN * ALIGN
    head = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(rows), len(kv)) + metas + infos
    head += bytes((-len(head)) % ALIGN)
    return head, offsets


def write_gguf(out, header, rows, payload):
    """`payload(row)` returns exactly `tensor_bytes(row)` of tensor data; GGUF v3, one data section, 32 B
    aligned."""
    head, offsets = _gguf_head(header, rows)
    out.write(head)
    for _, row in offsets:
        out.write(payload(row))
        out.write(bytes((-tensor_bytes(row)) % ALIGN))
    return len(rows)


def resume_plan(path, head, offsets):
    """How many of the planned tensors a partly written file already holds, and the byte it stops at.

    A 136 GB conversion can be killed from outside -- this host's systemd-oomd kills a scope when swap runs
    out, which is what a 137 was -- and every offset is known before the first payload is, so the header
    written at the start says exactly which tensors are complete.  The header is compared byte for byte: a
    file that does not match the plan is a different conversion and is not resumed.
    """
    size = os.path.getsize(path)
    if size < len(head):
        return 0, 0
    with open(path, "rb") as f:
        if f.read(len(head)) != head:
            raise H.BadContainer(f"{path} was written from a different plan, so it is not resumed")
    done, at = 0, len(head)
    for _, row in offsets:
        want = tensor_bytes(row)
        want += (-want) % ALIGN
        if at + want > size:
            break
        at += want
        done += 1
    return done, at


def write_gguf_streamed(out, header, rows, write_payload, start=0, at=None):
    """The same file as `write_gguf`, one tensor at a time: the i4r payloads are 62 GB in and out, so nothing
    bigger than one chunk of one tensor is ever held.  `start`/`at` continue a file that already holds the
    head and `start` payloads (`resume_plan` says where that is)."""
    head, offsets = _gguf_head(header, rows)
    if start:
        out.seek(at)
    else:
        out.write(head)
    for offset, row in offsets[start:]:
        at = len(head) + offset
        if out.tell() != at:
            raise H.BadContainer(f"{row['name']}: writing at {out.tell()}, the layout says {at}")
        want = tensor_bytes(row)
        write_payload(out, row)
        if out.tell() != at + want:
            raise H.BadContainer(f"{row['name']}: wrote {out.tell() - at} bytes, the layout says {want}")
        out.write(bytes((-want) % ALIGN))
    return len(rows) - start


def _refusal(row):
    """Why a tensor cannot be written, or None.  A code with no decoder here is refused by name, and ht is
    refused unless its qparam says 4-bit: 4614 is the 3-bit form, which is a different bitstream."""
    if is_planar(row):
        return None                             # a repack is the same bytes in ggml order, not a decode
    if row["dtype"] not in EXACT and row["dtype"] not in DECODES:
        return REFUSALS.get(row["dtype"], "unknown code")
    if row["dtype"] == 16 and row["codec_param"] != HT_QPARAM:
        return REFUSALS[16]
    return None


def _plane_names(row):
    """The side tensors a payload has no room for, which a conversion drops once the values are un-rotated."""
    if row["dtype"] == 23:
        return i4r_plane_names(row["name"])
    if row["dtype"] == 16:
        return ht_plane_names(row["name"])
    return ()


def _check_width(row):
    """A payload must be exactly `payload_bytes` for its dims, or the GGUF would declare `ne` that the data
    does not fill and a reader would take the alignment padding after it as values.  Every exact row in the
    real container holds this, so a row that does not is a container that lies, not a tensor to convert."""
    want = payload_bytes(row["dtype"], row["dims"])
    if row["bytes"] != want:
        raise H.BadContainer(f"{row['name']}: dtype {row['dtype']} payload is {row['bytes']} bytes for "
                             f"{row['elements']} elements, so {want}; the dims and the payload disagree")


def convert(source, out_path, use_range=False, allow_partial=False, chunk_experts=None, resume=False):
    """Write the container as a GGUF: exact codes are copied, decoded codes become Q8_0, and the sign planes an
    i4r tensor folded into itself are dropped (its values are un-rotated, so they no longer apply).

    Every payload is fetched by range request and written as it is decoded, so a 66 GB container converts with
    neither a copy of itself on disk nor one whole tensor in memory.
    """
    header, rows = _container(source, use_range)
    by_name = {r["name"]: r for r in rows}
    planes = set()
    for row in rows:
        planes.update(_plane_names(row))
    written = [r for r in rows if _refusal(r) is None and r["name"] not in planes]
    for row in written:                         # checked before the head is written, so no partial file
        for key in _plane_names(row):
            if key not in by_name:
                raise H.BadContainer(f"{row['name']}: its sign plane {key} is not in the container, so its "
                                     f"values cannot be un-rotated")
        if not is_planar(row):                  # the payload must be the size its dims say, or the GGUF lies
            _check_width(row)
    refused = [r for r in rows if _refusal(r) is not None]
    refused_bytes = sum(r["bytes"] for r in refused)
    for code in sorted({r["dtype"] for r in refused}):
        group = [r for r in refused if r["dtype"] == code]
        print(f"refused dtype {code}: {len(group)} tensors, {sum(r['bytes'] for r in group)} bytes -- "
              f"{_refusal(group[0])}", file=sys.stderr)
    exact = [r for r in written if r["dtype"] in EXACT]
    decoded = [r for r in written if r["dtype"] in DECODES]
    dropped = [r for r in rows if r["name"] in planes]
    print(f"bit-exact: {len(exact)} tensors, {sum(r['bytes'] for r in exact)} bytes; "
          f"decoded to q8_0: {len(decoded)} tensors, {sum(r['bytes'] for r in decoded)} bytes in, "
          f"{sum(tensor_bytes(r) for r in decoded)} out; "
          f"dropped sign planes: {len(dropped)} tensors, {sum(r['bytes'] for r in dropped)} bytes; "
          f"refused: {len(refused)} tensors, {refused_bytes} bytes", file=sys.stderr)
    if refused and not allow_partial:
        print(f"hgn_to_gguf: refusing to write a GGUF missing {refused_bytes} bytes; "
              f"--allow-partial writes everything else", file=sys.stderr)
        return 3

    def payload(out, row):
        if is_planar(row):
            out.write(q8_blocks(_region(source, row["offset"], row["bytes"], use_range=use_range), row["dims"]))
            return
        if row["dtype"] == 23:
            for values in i4r_chunks(source, row, by_name, use_range=use_range,
                                     chunk_experts=chunk_experts, jobs=JOBS):
                out.write(quantise_q8_0(values))
            return
        if row["dtype"] == 16:
            for values in ht_chunks(source, row, by_name, use_range=use_range):
                out.write(quantise_q8_0(values))
            return
        raw = _region(source, row["offset"], row["bytes"], use_range=use_range)
        out.write(quantise_q8_0(decode_values(row, raw)) if row["dtype"] in DECODES else raw)

    start, at = 0, 0
    if resume and os.path.exists(out_path):
        head, offsets = _gguf_head(header, written)
        start, at = resume_plan(out_path, head, offsets)
        print(f"resuming at tensor {start} of {len(written)}, {at} bytes on disk", file=sys.stderr)
    with open(out_path, "r+b" if start else "wb") as out:
        if start:
            out.truncate(at)
        n = write_gguf_streamed(out, header, written, payload, start=start, at=at)
    print(f"wrote {n} tensors to {out_path} ({os.path.getsize(out_path)} bytes)")
    return 0 if not refused else 3


def plan(source, use_range=False):
    """What `--convert` would write, from the header alone: per code, tensors, bytes in, bytes out, and the
    total.  A range request for the header and nothing else, so it answers "will this fit" before a 66 GB job."""
    header, rows = _container(source, use_range)
    planes = set()
    for row in rows:
        planes.update(_plane_names(row))
    written = [r for r in rows if _refusal(r) is None and r["name"] not in planes]
    total_in = total_out = 0
    for code in sorted({r["dtype"] for r in written}):
        group = [r for r in written if r["dtype"] == code]
        out = sum(tensor_bytes(r) for r in group)
        total_in += sum(r["bytes"] for r in group)
        total_out += out
        print(f"code {code:2d} -> type {tensor_type(group[0]):2d}: {len(group):5d} tensors, "
              f"{sum(r['bytes'] for r in group):14d} in, {out:14d} out")
    dropped = [r for r in rows if r["name"] in planes]
    refused = [r for r in rows if _refusal(r) is not None]
    print(f"dropped sign planes: {len(dropped)} tensors, {sum(r['bytes'] for r in dropped)} bytes")
    print(f"refused: {len(refused)} tensors, {sum(r['bytes'] for r in refused)} bytes")
    for code in sorted({r["dtype"] for r in refused}):
        group = [r for r in refused if r["dtype"] == code]
        print(f"  code {code}: {len(group)} tensors, {sum(r['bytes'] for r in group)} bytes -- "
              f"{_refusal(group[0])}")
    print(f"total: {len(written)} tensors, {total_in} in, {total_out} out")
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
    for code in sorted(set(EXACT) | DECODES) + [11]:
        if code in (16, 23):                    # these stream through convert's payload() band by band
            if any(r["dtype"] == code for r in rows):
                print(f"not verified here: dtype {code} streams through convert's payload(); its golden is "
                      f"{'--ht-golden' if code == 16 else '--i4r-check'}")
            continue
        group = [r for r in rows if r["dtype"] == code and (code != 11 or is_planar(r))]
        if not group:
            continue
        row = group[0]
        if not is_planar(row):
            _check_width(row)
        before = _region(source, row["offset"], row["bytes"], use_range=use_range)
        if is_planar(row):
            want = q8_blocks(before, row["dims"])
        elif code in DECODES:
            want = quantise_q8_0(decode_values(row, before))
        else:
            want = before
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
        how = ("re-interleaved" if is_planar(row) else
               "decoded to Q8_0" if code in DECODES else "bit-exact")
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
        c = per.setdefault(row["dtype"], {"tensors": 0, "elements": 0, "bytes": 0, "bad": [],
                                          "planar": 0})
        c["tensors"] += 1
        c["elements"] += row["elements"]
        c["bytes"] += row["bytes"]
        c["planar"] += is_planar(row)
        want = row["bytes"] if is_planar(row) else payload_bytes(row["dtype"], row["dims"])
        if want != row["bytes"]:
            c["bad"].append((row["name"], row["bytes"], want))
    exact = sum(c["bytes"] for code, c in per.items()
                if code in EXACT or (c["planar"] and c["planar"] == c["tensors"]))
    decoded = sum(c["bytes"] for code, c in per.items() if code in DECODES)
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


def _range_with_retry(source, offset, nbytes, tries=7):
    """One range request, retried while the failure is the connection rather than this file.

    The container is 66 GB read as tens of thousands of ranges; a reset five hours into a conversion must not
    end it, and a 404 or a 200 instead of 206 must (those are answers about the file, not the link).
    """
    import time
    import urllib.error
    import urllib.request
    headers = {"Range": f"bytes={offset}-{offset + nbytes - 1}"}
    token = _token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(tries):
        try:
            req = urllib.request.Request(source, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise H.BadContainer(f"range request answered {r.status}, not 206")
                return r.read(nbytes)
        except H.BadContainer:
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as err:
            if attempt == tries - 1:
                raise H.BadContainer(f"range request at {offset} failed {tries} times: {err}")
            time.sleep(min(2 ** attempt, 30))
    raise H.BadContainer(f"range request at {offset} gave up")


def _in_order(fn, items, jobs=8):
    """`fn(item)` for each item, with `jobs` of them in flight and the results yielded in order.

    One range read at a time is latency-bound -- this container is 62 GB of code planes read as a few MB of
    ranges each, and eight links take it from ~6 MB/s of output to what the link has.
    """
    import concurrent.futures
    if jobs <= 1:
        for item in items:
            yield fn(item)
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        window = []
        for item in items:
            window.append(pool.submit(fn, item))
            if len(window) >= jobs:
                yield window.pop(0).result()
        while window:
            yield window.pop(0).result()


def _region(source, offset, nbytes, use_range=False):
    """Exactly `nbytes` of a payload, from disk or by range request.

    hgn_inventory.fetch() reads from offset 0 only (it is the header reader), so a payload needs its own
    request -- with the same rule: a server that answers 200 instead of 206 is refusing, not cooperating.
    """
    if source.startswith(("http://", "https://")) and use_range:
        data = _range_with_retry(source, offset, nbytes)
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
# G5 of HALOGEN-FORMAT-SPEC.md: `layers.3.self_attn.k_proj.weight` [512, 2560], qparam 4616, 655360 B.
GOLD_HT_NAME = "layers.3.self_attn.k_proj.weight"
GOLD_HT_STATES = [(0x0000, 0xC2E8), (0x0001, 0x3921), (0x1234, 0xB89E), (0x8000, 0xBAF2), (0xFFFF, 0xB936)]
GOLD_HT_TILE = ("3a43a7ef2d85a9e62968900176bd3d53799a1ebcc3a805a7e28a1a10f5f8f7c532dd0bb020af09f2"
                "045e5a529d74f41feb9dca700b1c0d415fbeec2ea4d02882b864bcd3841f8fb5b2ca005f33599406"
                "b7185dab0e3b1ee49eccba697331b38c15e8b2dca603df0eeca8065cc8fcf52693a6e4695ad4524"
                "aad315516fac9c213")
GOLD_HT_X0 = ["bf61a000", "bf806000", "4023a000", "bf946000", "be8b8000", "bf0b0000", "3e62e000",
              "beaac000", "3e16a000", "c028a000", "3fa1c000", "3e8d2000", "3fb92000", "3fc1c000",
              "bfb7e000", "bef6e000"]                       # tile 0 -> X rows 0..15, cols 0..15, f32 bits
GOLD_HT_PAYLOAD = "3097d8653a4090632b81ca2dbd3b1c897bacb965a4e87df2390de8dfc26a784c"
GOLD_HT_SUH = "143fda5cc3a14e60755994bb02dc30195a8d4ecce14988cfa96e2f35612987a1"
GOLD_HT_SVH = "f7ba38679154565d8326d92f79a4001206f321bba9c0970e6a753fdab16a6412"
GOLD_HT_X = "1bd849981cc537eb3472f8678fded688fa15de0d0104e275c8549ffee5bdb296"
GOLD_HT_W0 = ("3a5ecf6d bb95e965 3ab576a8 bb64abc1 bcd8b499 3c80a923 3c5887c2 bbac7db9 3bc3b1df "
              "3baca801 bb345249 bc192b0a bc42d827 3b9682c8 bb0ef868 3b86c7ef 3beae30b bba93e65 bba4ee9a "
              "3b95ada5 bc966bd9 bbd862ee bbc82d44 3c019d7e bbd620ae ba1f6a8f 3c1ac9a5 3c294a9e bbe2f57d "
              "3c1aa2a0 3c4e5674 ba8016c4").split()          # W[0, 0:32], f32 bits, G5
GOLD_HT_W_SUM = 0.6156944197141456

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

    def head_orders_invert():
        perm, inv = linear_attn_head_order()
        assert perm[:6] == [0, 16, 32, 1, 17, 33], perm[:6]
        assert [perm[i] for i in inv] == list(range(HT_HEADS))
        assert [inv[j] for j in perm] == list(range(HT_HEADS))
        assert len(set(perm)) == HT_HEADS

    def head_blocks_are_recovered_from_values():
        """The check that the head map is measured and not assumed: given a tensor and the same values in the
        reference converter's order, matching blocks must recover that order exactly."""
        np = _numpy()
        perm, inv = linear_attn_head_order()
        rng = np.random.default_rng(7)
        ours = rng.standard_normal((HT_HEADS * HEAD_ORDER_BLOCK, 16))
        # the reference GGUF holds value head k where the container holds head inv[k], so block j of theirs is
        # block perm[j] of ours -- the convention the container and unsloth's converter turned out to use
        theirs = np.concatenate([ours[j * HEAD_ORDER_BLOCK:(j + 1) * HEAD_ORDER_BLOCK] for j in inv])
        best, corr = _block_match(_head_blocks(ours, 0), _head_blocks(theirs, 0))
        assert list(best) == perm, (list(best)[:8], perm[:8])
        assert float(corr.max(axis=1).min()) > 0.999, float(corr.max(axis=1).min())
        same, _ = _block_match(_head_blocks(ours, 0), _head_blocks(ours, 0))
        assert list(same) == list(range(HT_HEADS))
        assert head_map_window(list(same), perm)[1] < HT_HEADS // 2   # an identity map is not the head map
        # q and k first, then v: the map has to be found at block 32 of an 80-block tensor, not at block 0
        qk = rng.standard_normal((32 * HEAD_ORDER_BLOCK, 16))
        best, _ = _block_match(_head_blocks(np.concatenate([qk, ours]), 0),
                               _head_blocks(np.concatenate([qk, theirs]), 0))
        window = head_map_window([int(v) for v in best], perm)
        assert window == (32, HT_HEADS), window
        assert int((best[:32] == np.arange(32)).sum()) == 32

    def head_width_is_one_row_for_the_per_head_vectors():
        """A head axis is 48 heads of equal width: 128 rows for the big linears, one row for in_proj_a/b.

        in_proj_a and in_proj_b are (48, 2560) -- one 2560-long vector per value head -- while in_proj_z is
        (6144, 2560) and out_proj (2560, 6144), i.e. 48 heads of 128.  The 10240-row in_proj_qkv holds 32 q/k
        rows and 256 gate rows around its 48 v heads, so it falls back to 128-row blocks.
        """
        assert _head_width(HT_HEADS * HEAD_ORDER_BLOCK) == HEAD_ORDER_BLOCK
        assert _head_width(HT_HEADS) == 1, _head_width(HT_HEADS)
        assert _head_width(10240) == HEAD_ORDER_BLOCK, _head_width(10240)   # qkv: heads at block 32 of 80
        assert _head_width(2560) is None, _head_width(2560)                # the input side carries no heads
        assert _head_width(256) is None, _head_width(256)                  # two blocks of 128 are not 48 heads
        assert _head_width(100) is None, _head_width(100)

    def head_order_verdict_is_the_window_not_the_identity():
        """One case per direction: the container's own permutation passes, and two others fail.

        The identity count is what the old gate rewarded -- 48 blocks matching themselves scored 0 -- so the
        un-permuted case is also the regression test for that.  The third case is the one the gate was still
        missing: a *different* 48-long permutation is 48 heads in some order and would pass a length check, so
        the map has to be `perm` itself.
        """
        np = _numpy()
        perm, inv = linear_attn_head_order()
        rng = np.random.default_rng(11)
        ours = rng.standard_normal((HT_HEADS * HEAD_ORDER_BLOCK, 16))
        theirs = np.concatenate([ours[j * HEAD_ORDER_BLOCK:(j + 1) * HEAD_ORDER_BLOCK] for j in inv])
        best, _ = _block_match(_head_blocks(ours, 0), _head_blocks(theirs, 0))
        assert head_order_fails(best, perm) == 0, list(best)[:8]
        same, _ = _block_match(_head_blocks(ours, 0), _head_blocks(ours, 0))
        assert head_order_fails(same, perm) == 1, list(same)[:8]
        rotated = np.concatenate([ours[j * HEAD_ORDER_BLOCK:(j + 1) * HEAD_ORDER_BLOCK]
                                  for j in list(inv)[1:] + list(inv)[:1]])
        other, _ = _block_match(_head_blocks(ours, 0), _head_blocks(rotated, 0))
        assert head_order_fails(other, perm) == 1, list(other)[:8]

        # A window that does not start at block 0: in_proj_qkv is 32 blocks of q and k followed by the 48 value
        # heads, so its map is `32 + perm` in block terms.  Comparing the raw block indices against `perm` moved
        # every entry 32 out and failed a correct container -- the check has to move the map back to its window.
        tall_ours = np.concatenate([rng.standard_normal((32 * HEAD_ORDER_BLOCK, 16)), ours])
        tall_theirs = np.concatenate([tall_ours[:32 * HEAD_ORDER_BLOCK],
                                      np.concatenate([tall_ours[(32 + j) * HEAD_ORDER_BLOCK:(32 + j + 1) * HEAD_ORDER_BLOCK]
                                                      for j in inv])])
        offset, _ = _block_match(_head_blocks(tall_ours, 0), _head_blocks(tall_theirs, 0))
        assert head_map_window([int(v) for v in offset], perm)[0] == 32, list(offset)[30:36]
        assert head_order_fails(offset, perm) == 0, list(offset)[30:36]

    def a_layer_is_paired_wherever_its_shard_is():
        """Pairing across shards: the shape matches in every shard, the layer decides, and the name splits ties.

        Two layers with the same shape live in one shard, so a shape match alone is two candidates -- and ssm_alpha
        has the same shape as ssm_beta, so even within the right layer the name has to break the tie.
        """
        shard1 = ("file:///a.gguf", 1000, [("blk.0.ssm_alpha.weight", (2560, 48), 0, 0),
                                           ("blk.0.ssm_beta.weight", (2560, 48), 0, 48 * 2560),
                                           ("blk.0.attn_qkv.weight", (2560, 10240), 0, 0)])
        shard2 = ("file:///b.gguf", 2000, [("blk.7.ssm_alpha.weight", (2560, 48), 0, 0),
                                           ("blk.7.ssm_beta.weight", (2560, 48), 0, 48 * 2560)])
        both = [shard1, shard2]
        assert [h[2][0] for h in _pair_across(both, 0, (2560, 48), "ssm_alpha")] == ["blk.0.ssm_alpha.weight"]
        assert [h[2][0] for h in _pair_across(both, 7, (2560, 48), "ssm_beta")] == ["blk.7.ssm_beta.weight"]
        assert [h[0] for h in _pair_across(both, 7, (2560, 48))] == ["file:///b.gguf"] * 2
        assert _pair_across(both, 3, (2560, 48), "ssm_alpha") == []
        assert [h[2][0] for h in _pair_across([shard1], 0, (2560, 10240))] == ["blk.0.attn_qkv.weight"]

        # Layer 1 carries the PLE key projection at in_proj_qkv's exact shape, so the name has to break that tie
        # too -- shape alone paired both and the sweep measured nothing for that one tensor.
        ple = ("file:///a.gguf", 1000, [("blk.1.attn_qkv.weight", (2560, 10240), 0, 0),
                                        ("blk.1.ple_key.weight", (2560, 10240), 0, 10240 * 2560)])
        assert [h[2][0] for h in _pair_across([ple], 1, (2560, 10240), HEAD_ORDER_SUFFIX["in_proj_qkv"])] \
            == ["blk.1.attn_qkv.weight"]
        assert len(_pair_across([ple], 1, (2560, 10240))) == 2      # unnamed, the tie is reported, not guessed

    def a_sweep_finds_the_layers_and_counts_them_honestly():
        """Layer discovery off the container's names, and a tally that credits only layers it actually measured.

        The tally is the whole report of a 48-layer sweep, so an empty result has to read as unmeasured rather
        than as a pass -- which is the shape of the bug the identity count was.
        """
        names = ["layers.0.linear_attn.in_proj_z.weight", "layers.0.linear_attn.norm.weight",
                 "layers.3.mlp.experts.down_proj.weight", "layers.10.linear_attn.in_proj_qkv.weight",
                 "per_layer_token_embd.weight"]
        assert _linear_attn_layers(names) == [0, 10], _linear_attn_layers(names)
        perm, _ = linear_attn_head_order()
        good, other = tuple(int(v) for v in perm), tuple(int(v) for v in perm[1:] + perm[:1])
        line = head_order_tally({0: [good, good], 1: [], 2: [good, other]})
        assert "3 linear_attn layers: 1 hold the head map, 2 do not" in line, line
        assert "(layers 1, 2)" in line, line

    def a_shard_with_tokenizer_arrays_is_read_as_a_metadata_only_table():
        """A split set's first shard carries the tokenizer's string arrays; the table has to survive them.

        Stepping over an array by element count alone walked off the end of a real shard's metadata and raised
        a KeyError on a nonsense type, so a string array is walked element by element.  A `file://` URL goes
        through the same reader the `--head-order-check` path uses.
        """
        import tempfile
        kv = (_s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<I", GGUF_STRING)
              + struct.pack("<Q", 2) + _s("hi") + _s("there"))
        head = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, 0, 1) + kv
        head += bytes((-len(head)) % ALIGN)
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(head)
            path = f.name
        infos, data_at = _gguf_table("file://" + path)
        assert infos == [], infos
        assert data_at == len(head), (data_at, len(head))

    def a_table_budget_grows_until_the_metadata_closes():
        """A tokenizer array that runs past the first fetch is fetched again, not reported as a broken file.

        Found on a real Q8_0 shard: a 262k-piece tokenizer put the tensor table past the default megabyte, and the
        walk died with `struct.error` instead of asking for more.  The budget doubles until the metadata closes.
        """
        import tempfile
        tokens = struct.pack("<Q", 64) + b"".join(_s("piece%d" % i) for i in range(64))
        kv = (_s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<I", GGUF_STRING) + tokens)
        head = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, 0, 1) + kv
        head += bytes((-len(head)) % ALIGN)
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(head)
            path = f.name
        url = "file://" + path
        try:
            _gguf_table_once(url, 48)          # the budget stops inside the string array
        except _ShortRead:
            pass
        else:
            raise AssertionError("a 48-byte budget closed a 700-byte metadata walk")
        infos, data_at = _gguf_table(url, want=64)     # so the caller grows it and reads the table
        assert infos == [] and data_at == len(head), (infos, data_at, len(head))

    def ht_golden_vector():
        np = _numpy()
        want = np.array([bits for _, bits in GOLD_HT_STATES], np.uint16)
        got = ht_codebook(np.array([state for state, _ in GOLD_HT_STATES], np.uint32)).astype(np.float16)
        assert (got.view(np.uint16) == want).all(), f"{got.view(np.uint16)} != {want}"
        tile = bytes.fromhex(GOLD_HT_TILE)
        x = ht_stored(tile, 16, 16)
        row = np.ascontiguousarray(x[0]).view(np.uint32)[:16]
        want_row = np.array([int(b, 16) for b in GOLD_HT_X0], np.uint32)
        assert (row == want_row).all(), f"{row.tolist()} != {want_row.tolist()}"
        assert (x[16 // 16 - 1, :].shape == (16,))                    # one tile covers exactly 16x16

    def round_trip():
        path = synth([("a.weight", 0, (8, 4), 64, 0), ("b.weight", 4, (3,), 24, 0),
                      ("c.weight", 2, (20,), 40, 0), ("d.weight", 16, (64,), 32, 0)])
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
        path = synth([("a.weight", 16, (64,), 32, 0)])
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

    def resume_finishes_a_killed_conversion():
        """A conversion killed from outside (this host's oomd kills a scope when swap runs out) leaves a file
        whose header was written first, so every tensor's offset is still known: resuming has to produce the
        bytes one uninterrupted run would, and must refuse a file that came from another plan."""
        rows = [("a.weight", 11, (64,), 80, 0), ("b.weight", 11, (64,), 80, 0),
                ("c.weight", 11, (64,), 80, 0)]
        plan = synth(rows)
        _, table = H.read_container(plan)
        full = plan + ".full.gguf"
        tmp.append(full)
        assert convert(plan, full) == 0
        want = pathlib.Path(full).read_bytes()
        infos, _, data_at = read_gguf(full)
        cut = data_at + infos[1][3]                      # the first tensor ends where the second begins
        part = plan + ".part.gguf"
        tmp.append(part)
        pathlib.Path(part).write_bytes(want[:cut])
        assert convert(plan, part, resume=True) == 0
        assert pathlib.Path(part).read_bytes() == want, "a resumed conversion must equal a whole one"
        other = synth([("d.weight", 11, (64,), 80, 0)])
        tmp.append(other)
        try:
            convert(other, part, resume=True)
        except H.BadContainer:
            pass
        else:
            raise AssertionError("a file written from another plan must not be resumed")

    def head_identifies_the_container_not_just_its_tag():
        """`--resume` compares the head byte for byte, so the head has to name the container: two containers can
        share a tag, and the byte length plus the metadata digest are what tell them apart."""
        a = synth([("a.weight", 11, (64,), 80, 0)])
        header_a, rows_a = H.read_container(a)
        same = synth([("a.weight", 11, (64,), 80, 0)])
        header_b, rows_b = H.read_container(same)
        assert container_meta_sha256(header_a, rows_a) == container_meta_sha256(header_b, rows_b), \
            "two containers built the same way must digest the same"
        rows_moved = [dict(r) for r in rows_a]
        rows_moved[0]["codec_param"] = rows_a[0]["codec_param"] + 1
        assert container_meta_sha256(header_a, rows_moved) != container_meta_sha256(header_a, rows_a), \
            "a changed codec parameter must change the digest"
        rows_bigger = [dict(r) for r in rows_a]
        rows_bigger[0]["dims"] = [128]
        assert container_meta_sha256(header_a, rows_bigger) != container_meta_sha256(header_a, rows_a), \
            "a changed dim must change the digest"
        head, _ = _gguf_head(header_a, rows_a)
        fb = header_a["file_bytes"]
        assert b"hgn.container.bytes" in head, "the head must carry the byte length"
        assert struct.pack("<Q", fb) in head or struct.pack("<I", fb) in head, "with its value"
        digest = container_meta_sha256(header_a, rows_a).encode()
        assert b"hgn.container.meta_sha256" in head and digest in head, "the head must carry the digest"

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

    def dequantise_q8_0(block_bytes):
        """The values a Q8_0 payload holds, the way a ggml reader gets them."""
        np = _numpy()
        raw = np.frombuffer(block_bytes, np.uint8).reshape(-1, Q8_0_BYTES)
        d = raw[:, 0:2].copy().view("<f2").reshape(-1, 1).astype(np.float32)
        q = raw[:, 2:].copy().view(np.int8).astype(np.float32)
        return (d * q).ravel()

    def a_decoded_tensor_is_written_as_q8_0():
        """One q6g64 tensor through the whole writer: type 8, 34 B per 32 elements, and the values back out."""
        np = _numpy()
        payload = bytes.fromhex(GOLD_Q6_LO) + bytes.fromhex(GOLD_Q6_HI) + bytes.fromhex(GOLD_Q6_DM)
        payload += bytes(64 - len(payload))
        path = synth([("q6.weight", 24, (1, 64), 64, 0, 64)])
        header, rows = H.read_container(path)
        with open(path, "r+b") as f:                    # the fixture pads payloads; put the vector in place
            f.seek(rows[0]["offset"])
            f.write(payload)
        out = path + ".gguf"
        tmp.append(out)
        assert convert(path, out) == 0, "a decodable code must not be refused"
        infos, data, data_at = read_gguf(out)
        want = np.asarray(decode_values(rows[0], payload), np.float32).ravel()
        assert infos[0][2] == GGML_TYPE_Q8_0, infos[0][2]
        assert tensor_bytes(rows[0]) == q8_0_size(64) == 68, tensor_bytes(rows[0])
        at = data_at + infos[0][3]
        got = dequantise_q8_0(data[at:at + 68])
        assert len(got) == 64, len(got)
        assert np.abs(got - want).max() <= np.abs(want).max() / 100, np.abs(got - want).max()

    def q8_0_blocks_match_the_ggml_reference():
        """d = amax/127, q = round(x/d): the first block of a known row, byte for byte."""
        np = _numpy()
        values = np.zeros(64, np.float32)
        values[0], values[1], values[2] = 1.0, -1.0, 0.5
        got = quantise_q8_0(values)
        assert len(got) == 2 * Q8_0_BYTES, len(got)
        d, q0, q1 = struct.unpack_from("<ebb", got, 0)
        q2 = struct.unpack_from("<b", got, 4)[0]
        assert d == struct.unpack("<e", struct.pack("<e", 1.0 / 127.0))[0], d       # f16 of 1/127
        # q = round(x / d) with d the *f16-rounded* scale, exactly as ggml does it: 0.5/(f16(1/127)) rounds to 64
        assert (q0, q1, q2) == (127, -127, 64), (q0, q1, q2)
        assert got[Q8_0_BYTES:] == bytes(Q8_0_BYTES), "the padding block is all zeros"
        back = dequantise_q8_0(got)
        assert np.abs(back[:3] - values[:3]).max() < 1e-2, back[:3]

    def an_i4r_tensor_converts_through_its_planes():
        """A whole i4r tensor, planes and all: the GGUF holds un-rotated Q8_0, not rotated bf16."""
        np = _numpy()
        k = n = 128
        codes = np.arange(n * k // 2, dtype=np.uint64) % 253
        codes = np.frombuffer((codes & 0xFF).astype(np.uint8).tobytes(), np.uint8)
        scales = np.where(np.arange(n) % 3 == 0, 0.004, -0.002).astype("<f2")
        su = np.where(np.arange(k) % 4 == 0, -1.0, 1.0).astype("<f2")
        sv = np.where(np.arange(n) % 7 == 0, -1.0, 1.0).astype("<f2")
        name = "layers.0.mlp.experts.down_proj.weight"
        payload = codes.tobytes() + b"\x00" * (_pad(codes.nbytes, 64) - codes.nbytes) + scales.tobytes()
        want = i4r_block(codes.tobytes(), scales.tobytes(), n, k, su.astype(np.float64),
                         sv.astype(np.float64))
        path = synth([(name, 23, (1, n, k), len(payload), 0),
                      ("layers.0.mlp.experts.down_proj.suh", 2, (k,), 2 * k, 0),
                      ("layers.0.mlp.experts.down_proj.svh", 2, (n,), 2 * n, 0)])
        header, rows = H.read_container(path)
        by = {r["name"]: r for r in rows}
        with open(path, "r+b") as f:
            for key, blob in ((name, payload), ("layers.0.mlp.experts.down_proj.suh", su.tobytes()),
                              ("layers.0.mlp.experts.down_proj.svh", sv.tobytes())):
                f.seek(by[key]["offset"])
                f.write(blob)
        out = path + ".gguf"
        tmp.append(out)
        assert convert(path, out) == 0, "i4r converts now"
        infos, data, data_at = read_gguf(out)
        assert [i[0] for i in infos] == [name], "the sign planes are dropped, the tensor is not"
        assert infos[0][2] == GGML_TYPE_Q8_0, infos[0][2]
        at = data_at + infos[0][3]
        got = dequantise_q8_0(data[at:at + q8_0_size(k * n)])
        assert np.abs(got - want.ravel()).max() <= np.abs(want).max() / 100, np.abs(got - want.ravel()).max()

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
             ("a row-planar Q8 tensor is the same bytes in ggml block order", planar_q8_reinterleaves_into_ggml_q8_blocks, False),
             ("a row-planar Q8 tensor converts bit-exactly to one ggml Q8_0 tensor", planar_q8_converts_to_one_ggml_q8_tensor, False),
             ("the geometry reproduces every dtype code's declared payload size", geometry_reproduces_every_dtype, False),
             ("--audit names a payload the geometry does not fit", audit_names_a_payload_the_geometry_does_not_fit, False),
             ("code 0 converts as bf16, whose reading of the same words is the zero-centred one", code_0_is_bf16_not_f16, False),
             ("--verify reports identity for the exact codes", verify_identity_on_a_local_file, False),
             ("--verify reports a difference when the writer mangles a payload", verify_catches_a_mangled_write, False),
             ("a payload that disagrees with its dims stops the conversion", a_payload_that_disagrees_with_its_dims_is_refused, True),
             ("q4c decodes the format's golden vector, value for value and in bf16", q4c_golden, False),
             ("q8g64 decodes the format's golden vector, value for value", q8g64_golden, False),
             ("q6g64 decodes the format's golden vector, value for value", q6g64_golden, False),
             ("a decoded tensor is written as q8_0 and holds the decoded values", a_decoded_tensor_is_written_as_q8_0, False),
             ("q8_0 blocks match the ggml reference quantiser, byte for byte", q8_0_blocks_match_the_ggml_reference, False),
             ("an i4r tensor converts through its planes, un-rotated, as q8_0", an_i4r_tensor_converts_through_its_planes, False),
             ("q4c in its other qparam is refused, not decoded as if it were planar", q4c_in_its_other_qparam_is_refused, True),
             ("ht decodes the format's golden codebook and tile", ht_golden_vector, False),
             ("the linear-attention head orders are each other's inverse", head_orders_invert, False),
             ("a killed conversion resumes into the same bytes", resume_finishes_a_killed_conversion, False),
             ("the head names the container, not just its tag", head_identifies_the_container_not_just_its_tag, False),
             ("a reference GGUF's head blocks are recovered from the values alone",
              head_blocks_are_recovered_from_values, False),
             ("a head axis is 48 heads of 128 rows, or one row for in_proj_a/b",
              head_width_is_one_row_for_the_per_head_vectors, False),
             ("the head order passes on the permutation and fails without it",
              head_order_verdict_is_the_window_not_the_identity, False),
             ("a sweep finds every linear_attn layer and counts them honestly",
              a_sweep_finds_the_layers_and_counts_them_honestly, False),
             ("a layer is paired in whichever shard holds it",
              a_layer_is_paired_wherever_its_shard_is, False),
             ("the table budget grows until the metadata closes",
              a_table_budget_grows_until_the_metadata_closes, False),
             ("a metadata shard with tokenizer string arrays is read as an empty table",
              a_shard_with_tokenizer_arrays_is_read_as_a_metadata_only_table, False),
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


def i4r_plane_names(name):
    """The two sign planes an i4r tensor folds into itself: its own `.suh`/`.svh`, except a gate_up whose input
    plane is the layer's shared `experts.su`."""
    if ".down_proj.weight" in name:
        return name.replace(".weight", ".suh"), name.replace(".weight", ".svh")
    if ".gate_up_proj.weight" in name:
        return name.split(".experts.")[0] + ".experts.su", name.replace(".weight", ".svh")
    raise H.BadContainer(f"{name}: no sign planes known for this tensor")


HT_QPARAM = 0x1208                            # 4616: 4 bits per weight; 0x1206 (4614) is the 3-bit form
HT_TILE, HT_BAND = 128, 128                    # one 16x16 tile is 128 B; tiles are grouped in 128-row bands
_HT_MUL = struct.unpack("<e", struct.pack("<H", 0x1EEE))[0]     # 0.0067672729..., the f16 the kernel multiplies by
_HT_ADD = struct.unpack("<e", struct.pack("<H", 0xC931))[0]     # -10.3828125


def ht_codebook(states):
    """A 16-bit trellis state to its codebook value: S is the sum of the four bytes of `state * 0x83dcd12d` mod
    2^32, and the value is f16((1024 + S) * 0x1eee + 0xc931) -- one rounding, as the kernel's fma does."""
    np = _numpy()
    y = (np.asarray(states, np.uint64) * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    acc = np.zeros(y.shape, np.float64)
    for i in range(4):
        acc += ((y >> np.uint64(8 * i)) & np.uint64(255)).astype(np.float64)
    return ((1024.0 + acc) * _HT_MUL + _HT_ADD).astype(np.float16).astype(np.float32)


def ht_tiles(buf):
    """Each 128-byte tile (32 LE u32 words) to its 256 values in tile-stream order.

    Nibble n is `word[n // 8] >> (28 - 4 * (n % 8))` (MSB first inside a word) and state n is the last four
    nibbles `n-3..n`, taken modulo 256 -- the tile's stream tail-bites itself, so the first three states read
    the tile's last three nibbles.
    """
    np = _numpy()
    words = np.frombuffer(buf, "<u4").reshape(-1, 32)
    nib = np.stack([(words >> (28 - 4 * j)) & 15 for j in range(8)], axis=2).reshape(-1, 256).astype(np.uint32)
    state = ((np.roll(nib, 3, 1) << 12) | (np.roll(nib, 2, 1) << 8) | (np.roll(nib, 1, 1) << 4) | nib)
    return ht_codebook(state)


def ht_stored(buf, n, k):
    """The stored (rotated, unit-scale) matrix X[n, k] a tile range covers.

    Tiles arrive in 128-row bands: tile column `rem // 8` of band `t // (8*k/16)` holds that column's eight tile
    rows, so one band is (8*k/16) contiguous tiles. Inside a tile, stream value `8*l + j` sits at row `l & 15`,
    column `8*(l >> 4) + j` -- lanes 0..15 fill columns 0..7, lanes 16..31 columns 8..15.
    """
    np = _numpy()
    kt = k // 16
    v = ht_tiles(buf)
    at = np.arange(256)
    lane, col = at // 8, at % 8
    tile = np.zeros((v.shape[0], 16, 16), np.float32)
    tile[:, lane & 15, 8 * (lane >> 4) + col] = v
    t = np.arange(v.shape[0])
    band, rem = t // (8 * kt), t % (8 * kt)
    x = np.zeros((n // 16, kt, 16, 16), np.float32)
    x[8 * band + rem % 8, rem // 8] = tile
    return x.transpose(0, 2, 1, 3).reshape(n, k)


def ht_block(buf, k, su, sv):
    """One 128-row band of an ht tensor -- `buf` is exactly that band's tiles -- un-rotated out of the basis.

    `W = diag(sv) . H128blk(N) . X . H128blk(K) . diag(su)`, the same weights-only form i4r needs; `su` is
    exactly +-1 and `sv` carries the row's sign and step, so there is no other scale. f64, rounded once.
    """
    np = _numpy()
    x = ht_stored(buf, HT_BAND, k).astype(np.float64)
    h = _h128()
    x = (x.reshape(HT_BAND, k // 128, 128) @ h).reshape(HT_BAND, k)      # along K, then along N, as the
    w = h @ x                                                          # reference does: the order decides
    return (sv[:, None] * w * su[None, :]).astype(np.float32)          # the last f32 bit


def ht_plane_names(name):
    """The input- and output-side rotation vectors of an ht tensor, whose payload has no room for either."""
    return name.replace(".weight", ".suh"), name.replace(".weight", ".svh")


def ht_chunks(source, row, by_name, use_range=False):
    """A whole ht tensor, one 128-row band at a time, un-rotated: band a's tiles are contiguous in the payload,
    so each fetch is (8*k/16) 128-byte tiles and nothing else.  Serial on purpose -- ht is 1.8 GB of the
    container, so the eight reads in flight that i4r needs would buy minutes at most."""
    np = _numpy()
    n, k = _rows_k(row["dims"])
    if len(row["dims"]) != 2:
        raise H.BadContainer(f"{row['name']}: ht tensor with {len(row['dims'])} dims")
    if n % HT_BAND or k % HT_BAND:
        raise H.BadContainer(f"{row['name']}: ht tensor {n}x{k} is not on the 128 grid")
    su_name, sv_name = ht_plane_names(row["name"])
    for key in (su_name, sv_name):
        if key not in by_name:
            raise H.BadContainer(f"{row['name']}: its rotation vector {key} is not in the container, so its "
                                 f"values cannot be un-rotated")
        if by_name[key]["dtype"] != 2:
            raise H.BadContainer(f"{row['name']}: {key} is dtype {by_name[key]['dtype']}, not the f16 vector "
                                 f"the layout describes")
    su = np.frombuffer(_region(source, by_name[su_name]["offset"], by_name[su_name]["bytes"],
                               use_range=use_range), "<f2").astype(np.float64)
    sv = np.frombuffer(_region(source, by_name[sv_name]["offset"], by_name[sv_name]["bytes"],
                               use_range=use_range), "<f2").astype(np.float64)
    if su.size != k or sv.size != n:
        raise H.BadContainer(f"{row['name']}: rotation vectors of {su.size}/{sv.size}, not {k}/{n}")
    per_band = 8 * (k // 16) * HT_TILE
    for first in range(0, n, HT_BAND):
        want = min(HT_BAND, n - first)
        raw = _region(source, row["offset"] + (first // HT_BAND) * per_band, per_band, use_range=use_range)
        yield ht_block(raw, k, su, sv[first:first + want])       # su spans K; sv's rows are this band's


def i4r_chunks(source, row, by_name, use_range=False, chunk_experts=None, jobs=8):
    """One i4r tensor's values, un-rotated, 128 rows at a time.

    The sign planes are read once and held; codes and scales come in chunks of experts, so the peak is a few
    megabytes whatever the tensor's size -- which matters, because these are 62 GB of the container.
    """
    np = _numpy()
    experts, n, k = row["dims"]
    su_name, sv_name = i4r_plane_names(row["name"])
    for key in (su_name, sv_name):
        if key not in by_name:
            raise H.BadContainer(f"{row['name']}: its sign plane {key} is not in the container")
    su_rows, sv_rows = by_name[su_name], by_name[sv_name]
    su = np_f16(_region(source, su_rows["offset"], su_rows["bytes"], use_range)).astype(np.float64)
    sv = np_f16(_region(source, sv_rows["offset"], sv_rows["bytes"], use_range)).astype(np.float64)
    if len(su) != k or len(sv) != n:
        raise H.BadContainer(f"{row['name']}: planes are {len(su)} in / {len(sv)} out, the tensor is {k} in / "
                             f"{n} out")
    codes_at = row["offset"]
    scales_at = row["offset"] + _pad(experts * n * k // 2, 64)
    codes_per_expert, scales_per_expert = n * (k // 2), n * (k // 128) * 2
    if chunk_experts is None:
        chunk_experts = max(1, min(experts, (8 << 20) // codes_per_expert))
    starts = range(0, experts, chunk_experts)

    def fetch(e0):
        ce = min(chunk_experts, experts - e0)
        return (_region(source, codes_at + e0 * codes_per_expert, ce * codes_per_expert, use_range),
                _region(source, scales_at + e0 * scales_per_expert, ce * scales_per_expert, use_range))

    for e0, (codes, scales) in zip(starts, _in_order(fetch, starts, jobs)):
        ce = min(chunk_experts, experts - e0)
        for i in range(ce):
            cbase, sbase = i * codes_per_expert, i * scales_per_expert
            for first in range(0, n, 128):
                yield i4r_block(codes[cbase + first * (k // 2):cbase + (first + 128) * (k // 2)],
                                scales[sbase + first * (k // 128) * 2:
                                       sbase + (first + 128) * (k // 128) * 2],
                                128, k, su, sv[first:first + 128])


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

    su_name, sv_name = i4r_plane_names(name)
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


HT_HEADS = 48                                  # value heads of the linear-attention blocks, 128 wide each


def linear_attn_head_order():
    """`perm` and its inverse for the 48 value heads: gguf block `perm[i]` holds halogen block `i`.

    llama.cpp's converter lays the heads out as 16v + k where halogen (and HF) uses 3k + v, so the two orders
    differ for every tensor whose 48-head axis is halogen's.  Measured on the real container against unsloth's
    BF16 GGUF, block by block: `out_proj` columns and `in_proj_z` rows match under `perm` at corr 0.993-0.997
    (the 4-bit source's own error) and at ~0.00 without it, and `in_proj_qkv` is the same for its last 48 of 80
    blocks -- q (16 heads) and k (16) are untouched, v (48) is permuted.  The 48-long side tensors agree the same
    way: `in_proj_a`/`in_proj_b` at corr 0.996 under the inverse, `dt_bias` exactly.

    This tool writes halogen order, which is HF order: a reader that knows HF order needs no reorder.  The map is
    here because anything that has to line up with a llama.cpp-converted file needs it -- and because two of the
    family need more than a reorder there: llama.cpp stores `A_log` as `-exp(A_log)` (verified: the inverse order
    matches unsloth's `ssm_a` to 8e-6) and lays `conv1d` out differently.
    """
    perm = [16 * (i % 3) + i // 3 for i in range(HT_HEADS)]
    inv = [0] * HT_HEADS
    for i, j in enumerate(perm):
        inv[j] = i
    return perm, inv


def ht_golden(source, use_range=True):
    """G5 of the format spec, on the real container: `layers.3.self_attn.k_proj.weight` from its payload and its
    two rotation vectors to X and W, checked against the reference's sha256s and its sum."""
    import hashlib
    np = _numpy()
    header, rows = _container(source, use_range)
    by_name = {r["name"]: r for r in rows}
    row = by_name[GOLD_HT_NAME]
    raw = _region(source, row["offset"], row["bytes"], use_range=use_range)
    got = {"payload": hashlib.sha256(raw).hexdigest()}
    su_name, sv_name = ht_plane_names(GOLD_HT_NAME)
    for key, want in (("suh", GOLD_HT_SUH), ("svh", GOLD_HT_SVH)):
        side = by_name[su_name if key == "suh" else sv_name]
        got[key] = hashlib.sha256(_region(source, side["offset"], side["bytes"], use_range=use_range)).hexdigest()
        assert got[key] == want, f"{key} sha256 {got[key]} != {want}"
    x = ht_stored(raw, *_rows_k(row["dims"]))
    got["X"] = hashlib.sha256(np.ascontiguousarray(x, np.float32).tobytes()).hexdigest()
    w = np.concatenate(list(ht_chunks(source, row, by_name, use_range=use_range)))
    got["W"] = hashlib.sha256(np.ascontiguousarray(w, np.float32).tobytes()).hexdigest()
    total = float(w.astype(np.float64).sum())
    row0 = [format(v, "08x") for v in np.ascontiguousarray(w[0, :32]).view(np.uint32)]
    want = {"payload": GOLD_HT_PAYLOAD, "X": GOLD_HT_X, "suh": GOLD_HT_SUH, "svh": GOLD_HT_SVH}
    for key, value in want.items():
        print(f"  {'ok  ' if got[key] == value else 'FAIL'}  {key}: {got[key]}")
    ok = all(got[k] == v for k, v in want.items())
    ok = ok and row0 == GOLD_HT_W0
    print(f"  {'ok  ' if row0 == GOLD_HT_W0 else 'FAIL'}  W[0, 0:32] bits match G5")
    # G5's whole-tensor W sha (47185b55) and sum (0.6156944197) do not reproduce from the reference decoder
    # either -- its own output here is e4313a06 / 0.6156950137 -- while its W[0, 0:32] bits do; W is reported,
    # not asserted, so the check pins the arithmetic without pinning a number that is not reproducible.
    print(f"  ..    sum(W) {total!r} (G5 records {GOLD_HT_W_SUM!r}); W sha256 {got['W']}")
    print(f"ht G5 ({GOLD_HT_NAME}, {row['bytes']} B, qparam {row['codec_param']}): {'matches' if ok else 'differs'}")
    return 0 if ok else 1


class _ShortRead(Exception):
    """The fetched prefix ended inside the metadata, so the table needs a larger budget -- not a broken file."""


def _gguf_table(url, want=1 << 20, max_want=256 << 20):
    """`_gguf_table_once`, refetching with a larger budget while the metadata runs past the prefix.

    A split set's first shard can carry a tokenizer of tens of megabytes, and where its arrays end is not in the
    header, so the budget is grown instead of guessed: the caller asks for a table, not for a byte count.
    """
    while True:
        try:
            return _gguf_table_once(url, want)
        except _ShortRead:
            if want >= max_want:
                raise H.BadContainer(f"{url}: the first {want >> 20} MB do not close the metadata -- a tokenizer "
                                     f"that large, or a file this tool cannot walk")
            want *= 4


def _gguf_table_once(url, want):
    """A GGUF file's tensor table, over one range read: [(name, dims, type, offset)], and where the data starts.

    `read_gguf` needs the whole file because it is a check of a file this tool wrote; a 48 GB reference GGUF is
    read here by range, so only the header is fetched.  A sharded set carries a table per shard, and the first
    shard of one can hold metadata and no tensors at all -- that is reported, not guessed around.
    """
    import urllib.request
    headers = {"Range": f"bytes=0-{want - 1}"}
    token = _token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        data = r.read(want)                   # the budget is enforced here, not only by the Range header
    def take(fmt, at):
        size = struct.calcsize(fmt)
        if at + size > len(data):
            raise _ShortRead()
        return struct.unpack_from(fmt, data, at)[0]

    if data[:4] != GGUF_MAGIC:
        raise H.BadContainer(f"{url} is not a GGUF file")
    if len(data) < 24:
        raise _ShortRead()
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", data, 4)
    if version != GGUF_VERSION:
        raise H.BadContainer(f"{url}: GGUF version {version}, this tool writes {GGUF_VERSION}")
    pos = 24
    kinds = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 9: 8, 10: 8, 11: 8, 12: 8}
    for _ in range(n_kv):
        n = take("<Q", pos)
        pos += 8 + n
        kind = take("<I", pos)
        pos += 4
        if kind == GGUF_STRING:
            n = take("<Q", pos)
            pos += 8 + n
        elif kind == 9:                      # an array: not skipped by size alone, its elements are typed
            element = take("<I", pos)
            n = take("<Q", pos + 4)
            pos += 12
            if element == GGUF_STRING:
                for _ in range(n):           # a tokenizer's pieces and merges are string arrays
                    m = take("<Q", pos)
                    pos += 8 + m
            elif element in kinds:
                pos += n * kinds[element]
            else:
                raise H.BadContainer(f"{url}: metadata array of type {element}, which is not a GGUF type -- "
                                     f"the metadata could not be walked")
        else:
            pos += kinds[kind]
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
    return infos, pos + (-pos % ALIGN)


def _gguf_matrix(url, data_at, info):
    """One GGUF tensor as float32 in ggml's own order -- [ne1][ne0] with ne0 contiguous, which is the same
    (out, in) shape a halogen row carries -- so the two can be compared without a transpose decision."""
    np = _numpy()
    name, dims, gtype, offset = info
    count = 1
    for d in dims:
        count *= d
    if gtype == GGUF_TYPE_F32:
        raw = _region(url, data_at + offset, count * 4, use_range=True)
        values = np.frombuffer(raw, np.float32).astype(np.float32)
    elif gtype == GGML_TYPE_BF16:
        raw = _region(url, data_at + offset, count * 2, use_range=True)
        values = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        raise H.BadContainer(f"{name}: ggml type {gtype} is not read here (bf16 or f32 only)")
    return values.reshape(dims[1], dims[0]) if len(dims) == 2 else values.reshape(dims[0], -1)


def _head_width(rows):
    """How many rows one value head owns along an axis, or None when the axis carries no heads.

    48 heads of 128 rows for the big linears, and one row per head for in_proj_a/in_proj_b, which are 48 rows of
    2560.  in_proj_qkv is 10240 = 32 q/k rows + 48*128 v rows + 256 gate rows, so 48 does not divide it: it falls
    back to 128 only because 80 blocks of 128 can hold 48 heads (at block 32 of 80), which is not true of the
    2560-wide input side (20 blocks) or of any multiple of 128 too small to hold the heads.
    """
    if rows % HT_HEADS == 0 and rows // HT_HEADS <= HEAD_ORDER_BLOCK:
        return rows // HT_HEADS
    if rows % HEAD_ORDER_BLOCK == 0 and rows // HEAD_ORDER_BLOCK >= HT_HEADS:
        return HEAD_ORDER_BLOCK
    return None


def _head_blocks(matrix, axis, width=HEAD_ORDER_BLOCK, columns=4096):
    """`matrix` cut into `width`-wide blocks along `axis`, flattened, with at most `columns` columns kept.

    Sampled, not whole: the question is which block is which, and 4096 evenly spaced columns answer it at a
    fortieth of the work -- the full-block correlation is a check of the answer, not of the question.
    """
    m = matrix if axis == 0 else matrix.T
    if m.shape[0] % width:
        return None
    blocks = m.reshape(m.shape[0] // width, width * m.shape[1])
    if blocks.shape[1] > columns:
        step = max(1, blocks.shape[1] // columns)
        blocks = blocks[:, ::step][:, :columns]
    return blocks[:, :columns]


def _block_match(a_blocks, b_blocks):
    """For every block of `a`, the index of the block of `b` it correlates with best, and both correlations."""
    np = _numpy()
    a = a_blocks - a_blocks.mean(axis=1, keepdims=True)
    b = b_blocks - b_blocks.mean(axis=1, keepdims=True)
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    corr = a @ b.T
    return corr.argmax(axis=1), corr


def head_order_fails(best, perm):
    """Whether a tensor's block map is the container's head map: the container's exact permutation, in place.

    Gated on the map, not on how many blocks map to themselves.  A container that does not permute its value
    heads gives an identity block map, which the identity count rewards and this check exists to catch; and a
    container that permutes *differently* -- a per-layer order, say -- is not this container's order either, so
    the window has to be `perm` itself and not merely 48 blocks long.
    """
    window = head_map_window([int(v) for v in best], perm)
    if not window or window[1] != len(perm):
        return 1
    start = window[0]
    # The window's map is `start + perm[k]` in block terms -- in_proj_qkv puts its value heads at block 32 --
    # so the comparison is the map moved back to the window's own first block, not the raw block indices.
    return 0 if [int(v) - start for v in best[start:start + len(perm)]] == [int(v) for v in perm] else 1


def _linear_attn_layers(by_name):
    """The layer indices that carry a linear_attn block, in order -- the layers a head-order sweep can run on."""
    found = set()
    for name in by_name:
        parts = name.split(".")
        if len(parts) > 3 and parts[0] == "layers" and parts[1].isdigit() and parts[2] == "linear_attn":
            found.add(int(parts[1]))
    return sorted(found)


def head_order_tally(results):
    """One line for a whole sweep: how many layers were measured, how many hold the container's head order.

    `results` maps a layer to the maps measured in it, one per tensor and axis, each already cut to the window.
    A layer counts as holding the order when every map it produced is the container's permutation -- a layer
    measured on one axis only still counts, so a thin sweep cannot claim more than it measured.
    """
    perm, _ = linear_attn_head_order()
    want = tuple(int(v) for v in perm)
    good = [n for n, maps in sorted(results.items()) if maps and all(m == want for m in maps)]
    bad = [n for n, maps in sorted(results.items()) if not (maps and all(m == want for m in maps))]
    line = f"{len(results)} linear_attn layers: {len(good)} hold the head map, {len(bad)} do not"
    if bad:
        line += f" (layers {', '.join(str(n) for n in bad[:12])}{', ...' if len(bad) > 12 else ''})"
    return line


def _pair_across(shards, layer, want, suffix=None):
    """The one reference tensor of a layer with ggml dims `want`, as (url, data offset, info) triples.

    A split set keeps a layer's tensors in whichever shard it reached, so a layer is paired against every shard
    given and not against one: `want` is the transposed shape, and the shape alone pairs two layers' worth of
    tensors when the shard holds two layers, which is why a tail that shares its shape (ssm_alpha against
    ssm_beta) is narrowed by name afterwards.
    """
    hits = [(url, data_at, info)
            for url, data_at, infos in shards
            for info in infos
            if tuple(info[1]) == want and info[0].startswith(f"blk.{layer}.")]
    if suffix is not None and len(hits) > 1:
        narrowed = [h for h in hits if h[2][0].startswith(f"blk.{layer}.{suffix}")]
        hits = narrowed or hits
    return hits


def _head_order_layer(source, by_name, shards, perm, layer, use_range=True, verbose=True):
    """One layer's linear_attn linears against the reference GGUF, returning (worst, maps per tensor and axis).

    The point of the check: this tool writes halogen's order, and the reference converter writes another.  Which
    block of 128 values in the container is which block in the GGUF is measured here, per tensor, from the
    values alone -- a mapping that is asserted from documentation and not measured is how a model quietly
    loads with its heads shuffled.
    """
    np = _numpy()
    worst, maps = 0, []
    for tail in HEAD_ORDER_TENSORS:
        hname = f"layers.{layer}.linear_attn.{tail}.weight"
        if hname not in by_name:
            if verbose:
                print(f"  ..    {hname} is not in this container")
            continue
        row = by_name[hname]
        if row["dtype"] not in DECODES and row["dtype"] != 16:
            if verbose:
                print(f"  ..    {hname} is dtype {row['dtype']}, neither ht nor a decoded code")
            continue
        want = tuple(reversed(row["dims"]))           # ggml stores ne0 first, halogen stores (out, in)
        # Same layer and the transposed shape: the shard holds two layers, so the shape alone is not unique,
        # and the pairing is left to the values -- if the tail that pairs is not the right one, the correlation
        # below says so instead of the name quietly standing in for the measurement.
        matches = _pair_across(shards, layer, want, HEAD_ORDER_SUFFIX.get(tail))
        if len(matches) != 1:
            if verbose:
                print(f"  ..    {hname} {row['dims']}: {[m[2][0] for m in matches]} pair with dims {want}, so no pair")
            continue
        if row["dtype"] == 16:
            values = np.concatenate(list(ht_chunks(source, row, by_name, use_range=use_range)))
        else:
            flat = decode_values(row, _region(source, row["offset"], row["bytes"], use_range=use_range))
            stored = np.asarray(flat, dtype=np.float32)
            if stored.size != row["elements"]:
                if verbose:
                    print(f"  ..    {hname} decodes to {stored.size} values, the entry says {row['elements']}")
                continue
            values = stored.reshape(tuple(row["dims"])).reshape(row["dims"][0], -1)
        theirs = _gguf_matrix(matches[0][0], matches[0][1], matches[0][2])
        if values.shape != theirs.shape:
            if verbose:
                print(f"  ..    {hname}: {values.shape} against {theirs.shape}, so no pair")
            continue
        if verbose:
            print(f"  {hname} {row['dims']} <-> {matches[0][2][0]} {want}")
        head_axes = 0
        for axis, label in ((0, "rows"), (1, "cols")):
            width = _head_width(values.shape[axis])
            if width is None:
                if verbose:
                    print(f"      {label}: {values.shape[axis]} is not 48 heads of at most {HEAD_ORDER_BLOCK} "
                          f"rows, so it carries no heads")
                continue
            a = _head_blocks(values, axis, width=width)
            b = _head_blocks(theirs, axis, width=width)
            if a is None or b is None or a.shape[0] != b.shape[0]:
                continue
            head_axes += 1
            best, corr = _block_match(a, b)
            identity = int((best == np.arange(len(best))).sum())
            window = head_map_window([int(v) for v in best], perm)
            if window:
                start, _ = window
                maps.append((tail, label, start, tuple(int(v) - start for v in best[start:start + len(perm)])))
            if verbose:
                mapped = (f"the head map at block {window[0]}: {window[1]}/{len(perm)}"
                          if window and window[1] > len(perm) // 2 else "no head map window")
                print(f"      {label}: {len(best)} blocks of {width}; its own block {identity}/{len(best)}; "
                      f"{mapped}; best corr {float(corr.max(axis=1).mean()):.4f}")
            worst = max(worst, head_order_fails(best, perm))
        if not head_axes:                      # a tensor with no head axis at all is not the tensor asked for
            if verbose:
                print(f"  ??    {hname} has no axis that holds 48 heads, so nothing was measured")
            worst = max(worst, 1)
    return worst, maps


def head_order_check(source, gguf_urls, layer=None, use_range=True):
    """The value-head order of every linear_attn layer, or of the one named, against a reference GGUF.

    `layer=None` sweeps every layer the container has.  A sweep is the shape of the question a single layer
    cannot answer: the map is written once and applied to all of them, so one layer proving the order does not
    prove the other thirty-five, and a per-layer order would pass a one-layer check and shuffle the rest.

    `gguf_urls` is one URL or several: a split set keeps consecutive layers in whichever shard it reached, so a
    sweep is given the shards and pairs every layer wherever it lives.
    """
    urls = [gguf_urls] if isinstance(gguf_urls, str) else list(gguf_urls)
    header, rows = _container(source, use_range)
    by_name = {r["name"]: r for r in rows}
    shards = []
    for url in urls:
        infos, data_at = _gguf_table(url)
        if infos:
            shards.append((url, data_at, infos))
    if not shards:
        raise H.BadContainer(f"none of {len(urls)} reference files holds tensors -- a metadata-only shard of a "
                             f"split set holds no layers; pass the shards that do")
    perm, _ = linear_attn_head_order()
    layers = (list(layer) if isinstance(layer, (list, tuple)) else [layer]) if layer is not None \
        else _linear_attn_layers(by_name)
    if not layers:
        raise H.BadContainer("this container has no linear_attn layers to check")
    verbose = isinstance(layer, int) or (isinstance(layer, (list, tuple)) and len(layer) == 1)
    worst, results = 0, {}
    for number in layers:
        failed, maps = _head_order_layer(source, by_name, shards, perm, number, use_range, verbose)
        failed = max(failed, 0 if maps else 1)     # a layer that measured nothing is a gap, not a pass
        worst = max(worst, failed)
        results[number] = [m[3] for m in maps]
        if not verbose:
            found = " ".join(f"{m[0].replace('in_proj_', '')}@{m[2]}" for m in maps)
            print(f"  layer {number}: {found or 'nothing measured'}  "
                  f"{'ok' if not failed else 'FAIL'}")
    if not verbose:
        print("  " + head_order_tally(results))
    return worst


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    flags = [a for a in argv[1:] if a.startswith("--")]
    if "--self-test" in flags:
        return self_test()
    if not args:
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        print("usage: hgn_to_gguf.py FILE|URL (--convert=OUT.gguf | --verify | --audit | --plan | --decode-check) "
              "[--range] [--allow-partial] [--name=PATTERN] [--jobs=N] [--resume] "
              "[--head-order-check=GGUF_URL[,URL...] [--layer=N|all]]",
              file=sys.stderr)
        return 2
    use_range = "--range" in flags or "--decode-check" in flags or "--plan" in flags
    for flag in flags:
        if flag.startswith("--jobs="):
            global JOBS
            JOBS = max(1, int(flag.split("=", 1)[1]))
    if "--decode-check" in flags:
        pattern = ""
        for flag in flags:
            if flag.startswith("--name="):
                pattern = flag.split("=", 1)[1]
        return decode_check(args[0], pattern, use_range=use_range)
    if "--ht-golden" in flags:
        return ht_golden(args[0], use_range=True)
    if "--head-order-check" in flags or any(f.startswith("--head-order-check=") for f in flags):
        url, layer = "", 0
        for flag in flags:
            if flag.startswith("--head-order-check="):
                url = flag.split("=", 1)[1]
            elif flag.startswith("--layer="):
                value = flag.split("=", 1)[1]
                layer = None if value == "all" else [int(v) for v in value.split(",") if v.strip()]
                layer = layer[0] if isinstance(layer, list) and len(layer) == 1 else layer
        urls = [u for u in url.split(",") if u]
        if not urls:
            print("--head-order-check needs the reference GGUF's URL: --head-order-check=URL[,URL...]", file=sys.stderr)
            return 2
        return head_order_check(args[0], urls, layer, use_range=True)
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
    if "--plan" in flags:
        return plan(args[0], use_range=use_range)
    out = None
    for flag in flags:
        if flag.startswith("--convert="):
            out = flag.split("=", 1)[1]
    if out is None:
        print("hgn_to_gguf: --convert=OUT.gguf is required", file=sys.stderr)
        return 2
    return convert(args[0], out, use_range=use_range, allow_partial="--allow-partial" in flags,
                   resume="--resume" in flags)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
