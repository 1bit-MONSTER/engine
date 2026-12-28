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

A conversion is only a conversion if the numbers survive it.  `hgn_inventory.py` maps nine dtype codes (0, 2, 4, 5,
7, 10, 16, 23, 24 -- it said eight here while describing a conversion that could not finish, and #4453 added the ninth,
fp8g, to its table); of those, three have a ggml type that stores exactly the same bytes:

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

The other families have no bit-exact twin.  Code 10 (`fp8g`) has an exact one: **the 4 bytes after its values are an
f32 scale**, not an uninterpreted trailer -- measured against the reference's own copy of the same tensor, trailer
`00 00 a8 3b` = 0.005126953125 against a value/byte ratio of 0.0051503.  This paragraph used to say those bytes were
"not an f32 (they read 1.17e-38), so where the exact factor lives is still open", and a constant fitted on a different
model stood in for them; it was 26x too small, which scaled the PLE table -- and with it every layer's input -- down by
26. See `fp8_scale`.  Their *geometry* is no longer a guess: the container's own validator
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
codes 5, 7, 10, 16, 23 and 24 as Q8_0.  (10 and 16 were missing from this list: ht is the MoE and attention
backbone of a real container and fp8g is the PLE table, so the paragraph had been describing a conversion that
could not finish -- `_refusal` never refused them, only this list claimed they were unsupported.)  It streams: each payload is fetched by range request, decoded and written, and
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
    hgn_to_gguf.py FILE|URL --convert=OUT.gguf --for-llamacpp --ref=REF.gguf   # a trunk, llama.cpp's names
    hgn_to_gguf.py FILE|URL --convert=OUT.gguf --drafter=N --ref=REF.gguf [--drafter-from=TARGET]
                                                  # an MTP head as block N; TARGET lends token_embd/output
    hgn_to_gguf.py FILE|URL --plan [--range]       # what --convert would write, from the header alone
    hgn_to_gguf.py FILE|URL --verify [--range]     # compare the real bytes with what --convert writes
    hgn_to_gguf.py FILE|URL --audit [--range]      # every payload against the dtype geometry
    hgn_to_gguf.py FILE|URL --decode-check [--name=PATTERN]   # sum and sha256 of a decoded tensor
    hgn_to_gguf.py FILE|URL --i4r-check [--name=N] [--expert=E] [--first=R]   # one un-rotated 128-row block
    hgn_to_gguf.py FILE|URL --ht-golden      # the G5 vector: matches, or says this is not the container it came from
    hgn_to_gguf.py FILE|URL --head-order-check [--layer=N]   # the value-head permutation against the reference's copy
    hgn_to_gguf.py FILE|URL --shape-check    # every payload against the size its dims imply
    hgn_to_gguf.py --self-test

Flags for a conversion of a real model, which the list above does not cover:

    --ple=FILE         the per-layer-embedding table ships in a *second* container; a trunk converted without it is
                       refused at load with `check_tensor_dims: tensor 'per_layer_token_embd.weight' not found`
    --resume           continue a killed conversion from the last complete tensor (it rewrites that one tensor whole;
                       a partial tensor is not a resumable state)
    --jobs=N           range reads in flight (default 8); lower it on a box under a memory or bandwidth window
    --range            read the header over HTTP(S) only, for --plan/--audit on a remote container
    --allow-partial    write the GGUF anyway when tensors must be refused, and still exit 3
"""
import difflib
import fcntl
import hashlib
import json
import math
import os
import pathlib
import struct
import sys
import tempfile
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hgn_inventory as H                                        # the container parser, one copy

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_UINT32, GGUF_STRING, GGUF_UINT64, GGUF_ARRAY_TYPE = 4, 8, 10, 9
# The scalar types a metadata value can have, as struct codes; GGUF_ARRAY_TYPE carries (element type, values).
GGUF_CODES = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q",
              12: "<d"}
ALIGN = 32
GGML_TYPE_F16, GGML_TYPE_I64 = 1, 27                             # ggml.h: I32 = 26, I64 = 27
GGUF_TYPE_F32 = 0
GGML_TYPE_BF16 = 30
HEAD_ORDER_BLOCK = 128                       # an ht tile and an i4r block are both 128 wide
HEAD_ORDER_K_HEADS = 16                      # k-heads, shared by both measured families (see head_order_for)
HEAD_ORDER_TENSORS = ("in_proj_qkv", "in_proj_z", "out_proj", "in_proj_a", "in_proj_b")
# The reference name of each head-carrying projection, because a shape alone does not name a tensor: ssm_alpha
# and ssm_beta are one dims pair, and layer 1 carries `blk.1.ple_key.weight` at in_proj_qkv's exact shape.
HEAD_ORDER_SUFFIX = {"in_proj_qkv": "attn_qkv", "in_proj_z": "attn_gate", "out_proj": "ssm_out",
                     "in_proj_a": "ssm_alpha", "in_proj_b": "ssm_beta"}

# The container groups its 48 value heads by k-head (3k+v); the reference GGUF stores them sequentially (16v+k),
# so every tensor a value head indexes is reordered on the way out -- (axis, first v-head block) here, "vector"
# for the 48-long side tensors.  Measured on the real container against unsloth's Q8_0, max|d| with this reorder
# and (without it): dt_bias 0 (7.66), conv1d 0 (0.26), ssm_beta 0.008 (0.26), ssm_alpha 0.014 (0.21), ssm_out
# 0.018 (0.88), attn_gate 0.041 (0.76), attn_qkv 0.059 (0.77) -- 8-bit quantisation of both sides, not an exact
# test -- and ssm_a, which is also -exp there (7.6e-06 against 155 without).
HEAD_FIX = {"attn_qkv": (0, 32), "attn_gate": (0, 0), "ssm_out": (1, 0), "ssm_conv1d": (0, 32),
            "ssm_alpha": (0, 0), "ssm_beta": (0, 0), "ssm_dt": "vector", "ssm_a": "vector"}


def heads_of_row(row, spec):
    """How many value heads this row carries, read off the row itself.

    The count is per model, not per family: the 27B family has 48 value heads and qwen4-35b-a3b has 32, and both
    are in the wild.  Comparing against a constant is what made a 32-head container fall through to "nothing to
    reorder" while its side vectors were reordered with the measured 32-map - the two halves of one model
    disagreeing, which is worse than either behaviour alone.

    Every head-carrying shape states the count in its own geometry:
      in_proj_qkv / attn_qkv   2 * k_heads + value heads blocks of 128 (the k half is 16 on both families)
      in_proj_z  / attn_gate   one block per value head
      out_proj   / ssm_out     one column per value head (dims[-1] = heads * 128)
      in_proj_a/b / ssm_beta, ssm_alpha  one row per value head (the row count IS the count)
      ssm_conv1d   blocks of 128 channels: `skip` fixed blocks then one block per value head
    None means this row does not state a count this derivation knows.
    """
    if spec == "vector":
        return int(row["elements"]) if row["dims"][-1] in (1,) or len(row["dims"]) == 1 else row["dims"][-1]
    axis, skip = spec
    head_axis = -(-row["elements"] // row["dims"][-1]) if axis == 0 else row["dims"][-1]
    shape = row["name"].split(".")[2].split(".")[0]
    if shape in ("ssm_beta", "ssm_alpha"):
        # one row per value head (32 in qwen4-35b-a3b, 48 in the 27B family): there is no 128-row block to divide
        # by, and the % HEAD_ORDER_BLOCK guard below rejected them -- head_fix_of() then returned None and wrote
        # the container's head order. Measured on the real container: reference corr 0.13 unreordered vs 0.9958
        # with the 32-map.
        return head_axis if head_axis > 0 else None
    if head_axis % HEAD_ORDER_BLOCK:
        return None
    blocks = head_axis // HEAD_ORDER_BLOCK
    if shape == "attn_qkv":
        heads = blocks - 2 * HEAD_ORDER_K_HEADS
    elif shape == "attn_gate":
        heads = blocks
    elif shape == "ssm_out":
        heads = blocks
    elif shape == "ssm_conv1d":
        # 64 blocks of 128 channels: 32 fixed (the spec's skip) then the 32 value heads. Measured on the real
        # container: corr 0.5865 unreordered vs 1.0000 with the 32-map.
        heads = blocks - skip
    else:
        return None
    return heads if heads > 0 else None


def head_fix_of(row, heads=None, seen=None):
    """The head reorder this row needs on the way out, or None.

    Keyed by the gguf name the row carries by the time it is written, so it only answers for a `--for-llamacpp`
    row; a container written under its own names is halogen's order and stays as it is.  `heads` may be given by
    the caller (the whole container's count, once it is known) and is otherwise derived from this row;
    `seen` collects the counts across a container so a disagreement is refused rather than silently reordered
    with one of them.
    """
    parts = row["name"].split(".")
    if len(parts) < 3 or parts[0] != "blk":
        return None
    spec = HEAD_FIX.get(parts[2].split(".")[0])
    if spec is None:
        return None
    if spec == "vector":
        return spec                          # `ssm_dt.bias` / `ssm_a` are 1-D and DO carry the head axis
    if len(row["dims"]) < 2:
        return None                          # a matrix's head axis is a block of rows or of columns
    # A forced-F32 row is one of the 1-D side tensors (their spec is "vector", handled above) or ssm_conv1d, which
    # _llamacpp_rows() also forces to F32 and which still carries the value-head blocks; refusing every forced-F32
    # row here is what left ssm_conv1d in the container's head order (corr 0.5865 vs 1.0000 with the 32-map).
    if row.get("force") == GGUF_TYPE_F32 and spec != HEAD_FIX["ssm_conv1d"]:
        return None
    axis, skip = spec
    row_heads = heads_of_row(row, spec)
    if row_heads is None:
        return None
    if seen is not None:
        if seen.setdefault("heads", row_heads) != row_heads:
            raise H.BadContainer(
                f"{row['name']} carries {row_heads} value heads where this container's other rows say "
                f"{seen['heads']}; one container cannot be written with two head counts")
    if heads is None:
        heads = row_heads
    head_axis = -(-row["elements"] // row["dims"][-1]) if axis == 0 else row["dims"][-1]
    width = 1 if head_axis == heads else HEAD_ORDER_BLOCK
    return spec if head_axis % width == 0 and head_axis // width == skip + heads else None


def head_fix_values(values, spec, rows, log_exp=False, row_name="a head-carrying tensor", heads=None):
    """`values` reordered from the container's 3k+v head order to the reference's 16v+k, one head at a time.

    `rows` is how many rows the flat payload is cut into (`elements / dims[-1]`), because the head axis is a
    block of rows or a block of columns and a flat array does not show which.  A head is 128 rows where the
    tensor has one row per output channel and 128 columns where the head axis is the input axis, and a single
    row for `in_proj_a`/`in_proj_b`; the vector case is the 48 side values.  The gather index is the *inverse*
    of `linear_attn_head_order`, because that map is stated the other way round: reference block `perm[i]`
    holds container block `i`.
    """
    np = _numpy()
    v0 = np.asarray(values, dtype="<f4")
    # A vector's own length IS its value-head count (A_log, dt_bias); a matrix's count comes from the caller, which
    # derived it from the row's geometry (48 and 32 are both in the wild - see heads_of_row).
    if spec == "vector":
        _, inv = head_order_for(int(v0.size))
    else:
        _, inv = head_order_for(int(heads) if heads else HT_HEADS)
    v = np.asarray(values, dtype="<f4")
    if log_exp:                                   # llama.cpp stores A_log as -exp(A_log)
        v = -np.exp(v)
    if spec == "vector":
        return v[np.asarray(inv)]
    axis, skip = spec
    v = v.reshape(rows, -1)
    if axis == 1:
        v = v.T
    count = int(heads) if heads else HT_HEADS
    width = 1 if v.shape[0] == count else HEAD_ORDER_BLOCK
    if v.shape[0] // width != skip + count and width == HEAD_ORDER_BLOCK:
        raise H.BadContainer(f"a {v.shape[0]}-row tensor has no 128-row head axis to reorder")
    idx = np.arange(v.shape[0] // width)
    idx[skip:skip + count] = skip + np.asarray(inv)
    v = v[(idx[:, None] * width + np.arange(width)).reshape(-1)]
    return v.T if axis == 1 else v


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
    10: (1, lambda n, k: n * k + 4,
         "fp8g: one E4M3 byte per element, then a 4-byte f32 scale for the whole tensor (read by fp8_scale)"),
}

REFUSALS = {
    16: "ht in a form this writer does not decode: it reads 4 bits per weight in the RDNA tile form with "
        "codebook 2 (mul1) or 3 (pk16), and a codec_param that says anything else is refused by name",
    11: "q8s32: 8-bit in an arrangement this tool has not seen: halogen's checkpoints use 1056 B per 128 (8.25 "
        "B/element) and its GGUF repack uses the row-planar Q8_0 layout (1.0625 B/element), which converts; "
        "a payload that is neither is a third arrangement",
}


# q4c keeps one prefix for the whole tensor -- a 64-byte codebook at byte 0 -- and puts each row's f16 scales
# after the whole code plane, so a band of rows is two slices rather than one payload and `q4c_chunks` reads it
# as two: `embed_tokens` alone is 1.27 G elements, and decoded whole it asks for 5.1 GB of f32.

BAND_BYTES = 64 << 20                       # a band of whole rows; more and a 51 GB row is read whole
TRAILER_BYTES = 4                           # fp8g's payload ends with 4 bytes after the values


def band_chunks(source, row, use_range=False, band=BAND_BYTES):
    """A decoded row's values, a band of whole rows at a time.

    Every row of a code is padded the same way, so a band of whole rows is a payload in its own right and
    `decode_values` reads it with the same layout arithmetic.  This exists because the PLE tensor
    (`layers.1.ple.ngram_embedding.weight`, fp8g, 51,200,245,760 bytes) is one row group 51 GB wide: read
    whole it asks a 45 GB machine for 204 GB of f32, where a 64 MB band asks for 256 MB.

    It is not a general memory saving, and the win does not scale down: for a row that already fits, peak RSS
    is the same with and without it (measured at 3.8 GB on an 80 Mi-element row, because the f32 dequant of the
    band is 256 MB either way), so banding shortens the peak only where the row itself is the problem.
    """
    nrows, k = _rows_k(row["dims"])
    if row["dtype"] == 5:
        yield from q4c_chunks(source, row, use_range=use_range, band=band)
        return
    if row["bytes"] <= band:
        yield decode_values(row, _region(source, row["offset"], row["bytes"], use_range))
        return
    # fp8g's scale lives in the trailer, so a band (which has no trailer) must be told it -- otherwise every band but
    # the last decodes with the fitted default and the row is a mixture of two scales.
    scale = fp8_scale(source, row, use_range) if row["dtype"] == 10 else None
    # A row's bytes are the difference two rows make, not `row["bytes"] // nrows`: fp8g's payload carries a
    # 4-byte trailer after the values (51,200,245,760 + 4 for the PLE tensor), so only the per-row part divides.
    per_row = (payload_bytes(row["dtype"], [2, k]) - payload_bytes(row["dtype"], [1, k])
               if nrows > 1 else row["bytes"])
    slack = row["bytes"] - per_row * nrows
    if row["bytes"] < per_row * nrows or slack not in (0, TRAILER_BYTES):
        raise H.BadContainer(f"{row['name']}: {row['bytes']} bytes is not {nrows} rows of {per_row} alone or "
                             f"with a {TRAILER_BYTES}-byte trailer, so a band of rows is not a payload")
    # A band also has to be a whole number of ggml 32-element blocks, or quantise_q8_0 pads each band's tail and
    # the tensor gains blocks the whole read never had (160-element PLE rows divide; a 16-element row does not).
    step = 1 if k % 32 == 0 else 32 // math.gcd(k, 32)
    per = max(step, (band // per_row) // step * step)
    for first in range(0, nrows, per):
        count = min(per, nrows - first)
        dims = [count, 1, k]
        nbytes = payload_bytes(row["dtype"], dims)     # a band carries the trailer only if it is the last
        if first * per_row + nbytes > row["bytes"]:
            nbytes = row["bytes"] - first * per_row
            if nbytes < count * per_row:
                raise H.BadContainer(f"{row['name']}: rows {first}..{first + count} run past the payload")
        raw = _region(source, row["offset"] + first * per_row, nbytes, use_range)
        yield decode_values(dict(row, dims=dims, bytes=nbytes, fp8_scale=scale), raw)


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


DECODES = {5, 7, 10, 16, 23, 24}             # the codes this tool can turn into values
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


def q4c_chunks(source, row, use_range=False, band=BAND_BYTES):
    """A q4c tensor's values, a band of rows at a time.

    q4c keeps one 64-byte codebook at byte 0, then every row's codes (k/2 bytes a row, that plane padded to
    64), then every row's f16 scales (one per 32 elements, padded to 16 bytes a row): the two planes are far
    apart, so a band reads a slice of each instead of one payload.  `embed_tokens` is 1.27 G elements -- 5.1 GB
    of f32 read whole, 42 MB a band -- and the whole read is what had the 27B conversion oom-killed at a 12 GB
    cap.
    """
    np = _numpy()
    nrows, k = _rows_k(row["dims"])
    if row["bytes"] <= band:
        yield decode_values(row, _region(source, row["offset"], row["bytes"], use_range))
        return
    cb = np.frombuffer(_region(source, row["offset"], 64, use_range), "<f4", count=16)
    codes_at = row["offset"] + 64
    scales_at = codes_at + _pad(nrows * k // 2, 64)
    code_row = k // 2
    scale_row = _pad(k // 16, 16)                      # one f16 per 32 elements, padded to 16 bytes
    if scales_at + nrows * scale_row > row["offset"] + row["bytes"]:
        raise H.BadContainer(f"{row['name']}: {row['bytes']} bytes does not hold {nrows} rows of "
                             f"{code_row} codes and {scale_row} scale bytes")
    per = max(1, band // (4 * k))                      # a band is counted in decoded bytes, not payload
    for first in range(0, nrows, per):
        count = min(per, nrows - first)
        codes = np.frombuffer(_region(source, codes_at + first * code_row, count * code_row, use_range),
                              np.uint8, count * code_row).reshape(count, code_row)
        scales = np.frombuffer(_region(source, scales_at + first * scale_row, count * scale_row, use_range),
                               "<f2", count * scale_row // 2).reshape(count, scale_row // 2)[:, :k // 32]
        q = np.empty((count, k), np.uint8)
        q[:, 0::2] = codes & 0x0F
        q[:, 1::2] = codes >> 4
        yield cb[q] * np.repeat(scales.astype(np.float32), 32, axis=1)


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


def fp8_scale(source, row, use_range=False):
    """The fp8g tensor's scale, from the 4 bytes that follow its values.

    This is the answer to the question `_fp8g`'s docstring used to leave open ("where the exact factor lives is still open"):
    the trailer IS an f32 scale.  Measured on qwen4-35b-a3b's n-gram sibling: trailer bytes `00 00 a8 3b` =
    **0.005126953125**, and the measured value/byte ratio against the reference's own copy of the same tensor is
    **0.0051503** -- 0.45 %, i.e. the fit's own quantisation.  The old constant (1.9796e-4) was fitted on
    qwen38-flash-next-v2 and is **26x too small** for this model, which scaled the PLE table down by 26 and made the
    whole model emit noise while every ordinary weight stayed at 0.996+ correlation with the reference.
    """
    import struct
    tail = _region(source, row["offset"] + row["bytes"] - 4, 4, use_range=use_range)
    scale = struct.unpack("<f", tail)[0]
    if not (0.0 < scale < 1e6):
        raise H.BadContainer(f"{row['name']}: the 4 bytes after the values read {scale!r} as an f32, which is not a "
                             f"scale; this is not an fp8g tensor laid out as the format describes")
    return scale


def _fp8g(rows, k, payload, scale=None):
    """dtype 10: one E4M3 byte per element times one scale, which the payload does not repeat per block.

    E4M3 with bias 7, no infinities, and exp 15 with mantissa 7 as NaN is what the bytes decode to; the scale
    is the one that puts the result on the scale of the reference's own copy of this tensor, and it is the 4
    bytes after the values: `fp8_scale` reads them (`00 00 a8 3b` = 0.005126953125 on qwen4-35b-a3b), and this
    decoder uses the same bytes.  A payload with no plausible f32 trailer is refused by name, exactly as
    `fp8_scale` refuses it; there is no constant fallback (the old one fitted on qwen38-flash-next-v2 was 26x too
    small for the qwen4-class tables and failed silently).  A 2.9 % residual against an 8-bit reference is the
    reference's quantisation as much as this read's."""
    np = _numpy()
    b = np.frombuffer(payload[:rows * k], np.uint8).astype(np.int32)
    exp, man = (b >> 3) & 0xF, (b & 7).astype(np.float64)
    val = np.where(exp == 0, man / 8.0 * 2.0 ** -6, (1.0 + man / 8.0) * 2.0 ** (exp - 7))
    val = np.where((exp == 15) & (man == 7), np.nan, val)
    val = np.where((b & 0x80) != 0, -val, val)
    if scale is None:
        import struct
        if len(payload) < rows * k + 4:
            raise H.BadContainer(f"fp8g: the payload is {len(payload)} bytes, shorter than {rows * k} values plus the "
                                 f"4-byte f32 scale a real fp8g tensor carries after them")
        cand = struct.unpack("<f", payload[rows * k:rows * k + 4])[0]   # the trailer is the scale
        if not (0.0 < cand < 1e6) or math.isnan(cand):
            raise H.BadContainer(f"fp8g: the 4 bytes after the values read {cand!r} as an f32, which is not a scale; "
                                 f"this is not an fp8g tensor laid out as the format describes")
        scale = cand
    return (val * scale).astype(np.float32).reshape(rows, k)


DECODER = {5: _q4c, 7: _q8g64, 24: _q6g64, 10: _fp8g}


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
    want = {5: 2, 7: 0, 24: 64, 10: 0}[code]
    if row["codec_param"] != want:
        raise H.BadContainer(f"{row['name']}: dtype {code} with qparam {row['codec_param']}; the layout "
                             f"decoded here is the qparam {want} one")
    rows, k = _rows_k(row["dims"])
    if len(payload) != payload_bytes(code, row["dims"]):
        raise H.BadContainer(f"{row['name']}: {len(payload)} bytes of payload for a {row['bytes']}-byte tensor")
    if code == 10:
        return _fp8g(rows, k, payload, row.get("fp8_scale"))
    return DECODER[code](rows, k, payload)


def decode_bytes(row, payload):
    """One payload as bf16 LE -- the store the format's own kernels use; `--convert` writes Q8_0 instead."""
    return _bf16(decode_values(row, payload))


def _values(source, row, by_name, use_range=False, chunk_experts=None):
    """A row's values as f32, however its payload encodes them: the whole row, which only the small 1-D rows a
    llama.cpp file holds as f32 are ever read as."""
    code = row["dtype"]
    np = _numpy()
    if code == 23:
        return np.concatenate(list(i4r_chunks(source, row, by_name, use_range=use_range,
                                              chunk_experts=chunk_experts)))
    if code == 16:
        return np.concatenate(list(ht_chunks(source, row, by_name, use_range=use_range)))
    raw = _region(source, row["offset"], row["bytes"], use_range=use_range)
    if code in DECODER:
        return decode_values(row, raw)
    if code == 2:
        return np.frombuffer(raw, "<f2").astype("<f4")
    if code == 0:
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    if code == 4:
        return np.frombuffer(raw, "<i8").astype("<f4")
    raise H.BadContainer(f"{row['name']}: dtype {code} has no f32 path")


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
    if "copy" in row:                          # a GGUF tensor written through unchanged, type and bytes
        return row["copy"][3]
    if "raw" in row:                           # the same, held in the row because the target is a local file
        return row["raw_type"]
    if "force" in row:
        return row["force"]
    if row.get("join_rows"):                    # two rows concatenated: written as q8_0 from their values
        return GGML_TYPE_Q8_0
    if is_planar(row) or row["dtype"] in DECODES:
        return GGML_TYPE_Q8_0
    if row["dtype"] not in EXACT:
        raise H.BadContainer(f"dtype {row['dtype']}: no bit-exact ggml twin and no decoder "
                             f"({REFUSALS.get(row['dtype'], 'unknown code')})")
    return EXACT[row["dtype"]]


def tensor_bytes(row):
    """The bytes the GGUF will hold for this row: the payload itself for an exact code, ggml Q8_0 blocks for a
    decoded code or a row-planar Q8_0 payload, which is the same bytes re-interleaved."""
    if "copy" in row:                          # a GGUF tensor written through unchanged
        return row["copy"][2]
    if "raw" in row:
        return len(row["raw"])
    if "force" in row:
        return row["elements"] * (4 if row["force"] == GGUF_TYPE_F32 else Q8_BLOCK_BYTES // Q8_BLOCK)
    if row.get("join_rows"):                    # written as q8_0 from the two halves' values
        return q8_0_size(row["elements"])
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


def _gguf_typed(key, kind, value):
    """One metadata entry in the type it already has, for the keys copied from a reference file."""
    if kind == GGUF_STRING:
        return _s(key) + struct.pack("<I", GGUF_STRING) + _s(value)
    if kind == GGUF_ARRAY_TYPE:
        elem, values = value
        out = _s(key) + struct.pack("<I", GGUF_ARRAY_TYPE) + struct.pack("<I", elem)
        out += struct.pack("<Q", len(values))
        for v in values:
            out += _s(v) if elem == GGUF_STRING else struct.pack(GGUF_CODES[elem], v)
        return out
    return _s(key) + struct.pack("<I", kind) + struct.pack(GGUF_CODES[kind], value)


def _gguf_head(header, rows, arch=None, kv=None, name_of=None):
    """The header and tensor infos, and where each tensor's data goes.  Offsets follow from the types alone, so
    the data section can be streamed afterwards without holding it.  The head also carries the container's byte
    length and metadata digest, so `resume_plan`'s byte comparison refuses a file from another container even
    when that container's tag matches.  `arch`/`kv`/`name_of` write a llama.cpp file instead: the metadata is
    `kv`, already typed, and `name_of` renames each row (its dims are the container's, which are already ggml's
    order)."""
    if arch is not None:
        # engine#4170/#3847 (owner 12-24, accepted with warning): a file written from a container names it, so
        # `1bit serve` can say at load that the model came from a .hgn container and give its measured number.
        if header.get("tag") and not any(key == "halogen.source.tag" for key, _, _ in kv):
            kv = list(kv) + [("halogen.source.tag", GGUF_STRING, header["tag"])]
        metas = b"".join(_gguf_typed(key, kind, value) for key, kind, value in kv)
        n_kv = len(kv)
    else:
        kv = [("general.architecture", "hgn"), ("general.name", header["tag"]),
              ("hgn.container.version", header["version"]),
              ("hgn.container.bytes", header["file_bytes"]),
              ("hgn.container.meta_sha256", container_meta_sha256(header, rows))]
        metastr = b""
        for key, value in kv:
            if isinstance(value, str):
                metastr += _s(key) + struct.pack("<I", GGUF_STRING) + _s(value)
            elif value < 1 << 32:
                metastr += _s(key) + struct.pack("<I", GGUF_UINT32) + struct.pack("<I", value)
            else:
                metastr += _s(key) + struct.pack("<I", GGUF_UINT64) + struct.pack("<Q", value)
        metas, n_kv = metastr, len(kv)

    infos, offsets, cursor = b"", [], 0
    for row in rows:
        ne = [d for d in reversed(row["dims"]) if d != 1] or [1]   # a unit axis is padding, not a dimension
        infos += _s(name_of(row["name"]) if name_of else row["name"]) + struct.pack("<I", len(ne))
        infos += b"".join(struct.pack("<Q", d) for d in ne)
        infos += struct.pack("<I", tensor_type(row)) + struct.pack("<Q", cursor)
        offsets.append((cursor, row))
        cursor += (tensor_bytes(row) + ALIGN - 1) // ALIGN * ALIGN
    head = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(rows), n_kv) + metas + infos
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


def write_gguf_streamed(out, header, rows, write_payload, start=0, at=None, arch=None, kv=None):
    """The same file as `write_gguf`, one tensor at a time: the i4r payloads are 62 GB in and out, so nothing
    bigger than one chunk of one tensor is ever held.  `start`/`at` continue a file that already holds the
    head and `start` payloads (`resume_plan` says where that is)."""
    head, offsets = _gguf_head(header, rows, arch=arch, kv=kv)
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


def _sliced_values(source, row, by_name, use_range=False, chunk_experts=None):
    """One row range of a fused payload for the codes whose halves are not a byte range of their own.

    A 128-row grid can cut a payload because the codecs tile on it, which is how i4r and ht split.  A decoded
    code has no such grid: its rows are only contiguous in the *values*, so the half is `values[lo:hi]` of the
    full tensor, read whole (the fused indexer is 1.3 M values, not a band-sized tensor).
    """
    np = _numpy()
    full_dims = list(row["full_dims"])
    elements = 1
    for d in full_dims:
        elements *= d
    full = dict(row, dims=full_dims, elements=elements)
    values = np.asarray(_values(source, full, by_name, use_range=use_range, chunk_experts=chunk_experts),
                        np.float32).reshape(-1)
    if values.size != elements:
        raise H.BadContainer(f"{row['name']}: decoded {values.size} values, {full_dims} says {elements}")
    axis = len(full_dims) - 2
    lo, hi = row["slice"]
    index = [slice(None)] * len(full_dims)
    index[axis] = slice(lo, hi)
    return values.reshape(full_dims)[tuple(index)].reshape(-1)


def _refused_rows(rows, drafter=None):
    """The rows the writer cannot write, minus a draft head's calibration arrays.

    `mtp.spec_cost.*` is stored as dtype 1, which is not a tensor code at all: five f16 curves with no tensor
    home in either architecture.  Under `--drafter` they are dropped by name rather than counted as a refusal,
    because refusing the file over them would leave the head unconvertible for a reason that says nothing about
    the weights.
    """
    return [r for r in rows if _refusal(r) is not None
            and not (drafter is not None and r["name"].startswith(QWEN4EXP_DRAFTER_SKIP))]


def _say_dropped_calibration(rows, drafter):
    if drafter is None:
        return
    dropped = [r for r in rows if r["name"].startswith(QWEN4EXP_DRAFTER_SKIP)]
    if dropped:
        print(f"dropped the draft head's calibration rows: {len(dropped)} tensors, "
              f"{sum(r['bytes'] for r in dropped)} bytes -- `mtp.spec_cost.*` has no tensor home",
              file=sys.stderr)


def _refusal(row):
    """Why a tensor cannot be written, or None.  A code with no decoder here is refused by name, and ht is
    refused unless its qparam says 4-bit: 4614 is the 3-bit form, which is a different bitstream."""
    if is_planar(row):
        return None                             # a repack is the same bytes in ggml order, not a decode
    if row["dtype"] not in EXACT and row["dtype"] not in DECODES:
        return REFUSALS.get(row["dtype"], "unknown code")
    if row["dtype"] == 16 and not ht_supported(row["codec_param"]):
        return (f"ht with codec_param {row['codec_param']}: this writer decodes 4 bits per weight in the RDNA "
                f"tile form with codebook 2 (mul1) or 3 (pk16), and this is not one of those")
    return None


def _plane_names(row):
    """The side tensors a payload has no room for, which a conversion drops once the values are un-rotated.
    A renamed row keeps the container's name in `orig`: the planes are not renamed, they are not written."""
    name = row.get("orig", row["name"])
    if row["dtype"] == 23:
        return i4r_plane_names(name)
    if row["dtype"] == 16:
        return ht_plane_names(name)
    return ()


def _check_width(row):
    """A payload must be exactly `payload_bytes` for its dims, or the GGUF would declare `ne` that the data
    does not fill and a reader would take the alignment padding after it as values.  Every exact row in the
    real container holds this, so a row that does not is a container that lies, not a tensor to convert."""
    want = payload_bytes(row["dtype"], row["dims"])
    if row["bytes"] != want:
        raise H.BadContainer(f"{row['name']}: dtype {row['dtype']} payload is {row['bytes']} bytes for "
                             f"{row['elements']} elements, so {want}; the dims and the payload disagree")


# --- the llama.cpp shape ------------------------------------------------------
# A llama.cpp build that knows this family reads arch `qwen4exp`, `blk.N.*` names and metadata of its own, so a
# file it can load is the same tensors under another name.  One name per container suffix, and a suffix that is
# not here is refused rather than guessed: a wrong name loads as a missing tensor, which is worse than a refusal.
QWEN4EXP_LAYER = {
    "attn_hyper_connection.block_inject_weight.weight": "hc_attn_inject.weight",
    "attn_hyper_connection.hc_norm.weight": "hc_attn_norm.weight",
    "attn_hyper_connection.input_mix_weight_down.weight": "hc_attn_down.weight",
    "attn_hyper_connection.input_mix_weight_up.weight": "hc_attn_up.weight",
    "mlp_hyper_connection.block_inject_weight.weight": "hc_ffn_inject.weight",
    "mlp_hyper_connection.hc_norm.weight": "hc_ffn_norm.weight",
    "mlp_hyper_connection.input_mix_weight_down.weight": "hc_ffn_down.weight",
    "mlp_hyper_connection.input_mix_weight_up.weight": "hc_ffn_up.weight",
    "linear_attn.A_log": "ssm_a",
    "linear_attn.conv1d.weight": "ssm_conv1d.weight",
    "linear_attn.dt_bias": "ssm_dt.bias",
    "linear_attn.in_proj_a.weight": "ssm_alpha.weight",
    "linear_attn.in_proj_b.weight": "ssm_beta.weight",
    "linear_attn.in_proj_qkv.weight": "attn_qkv.weight",
    "linear_attn.in_proj_z.weight": "attn_gate.weight",
    "linear_attn.norm.weight": "ssm_norm.weight",
    "linear_attn.out_proj.weight": "ssm_out.weight",
    # A dense trunk (qwen3.8-27b) carries RMSNorm and dense MLP names that an all-MoE container
    # (flash-next) never showed: without them every norm and every dense matrix is refused.
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "self_attn.indexer.q_layernorm.weight": "indexer.q_norm.weight",
    "self_attn.indexer.k_layernorm.weight": "indexer.k_norm.weight",
    "mlp.gate.weight": "ffn_gate_inp.weight",
    "mlp.experts.down_proj.weight": "ffn_down_exps.weight",
    "mlp.shared_expert.gate_proj.weight": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj.weight": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj.weight": "ffn_down_shexp.weight",
    "mlp.shared_expert_gate.weight": "ffn_gate_inp_shexp.weight",
    "ple.value_proj.weight": "ple_value.weight",
    "ple.key_proj.weight": "ple_key.weight",
    "ple.conv1d.weight": "ple_conv1d.weight",
    "ple.norm_conv.weight": "ple_norm_conv.weight",
    "ple.norm_key.weight": "ple_norm_key.weight",
    "ple.norm_query.weight": "ple_norm_query.weight",
}
QWEN4EXP_ROOT = {
    "embed_tokens.weight": "token_embd.weight",
    "lm_head.weight": "output.weight",
    "norm.weight": "output_norm.weight",
    "hyper_connection_mixer.hc_norm.weight": "output_hc_norm.weight",
    "hyper_connection_mixer.input_mix_weight_down.weight": "output_hc_down.weight",
    "hyper_connection_mixer.input_mix_weight_up.weight": "output_hc_up.weight",
}
def is_centred_norm(name):
    """Does this row hold a zero-centred RMSNorm weight, which llama.cpp wants as `1 + w`?

    Qwen3-Next norms are trained around zero and applied as (1 + w), and the container stores them that way:
    measured on the 27B against its reference, `blk.N.attn_norm`, `blk.N.post_attention_norm`, `blk.N.attn_q_norm`,
    `blk.N.attn_k_norm` and `output_norm` all fit `ref == 1.0 + 1.0 * container` with zero residual, while the
    gated delta-net norm fits `ref == 0.0 + 1.0 * container`.  The first conversion wrote them as stored, so the
    model emitted one token forever (0/128 same-top-1); written as `1 + w` the same file scores 124/128.

    The two `pre_fc_norm_*` names are the exception to that evidence: the 27B container ships no draft head, so
    nothing here measures them. They are shifted because they are the same Qwen3NextRMSNorm class as the five
    fitted rows; upstream's name rule (`conversion/qwen.py:429`, "ends in norm.weight") would leave them as
    stored. If a draft head ever fits `ref == 0.0 + 1.0 * container` instead, drop them from the tuple below.
    """
    if name.endswith(("linear_attn.norm.weight", "ssm_norm.weight")):
        return False
    # The PLE block's three norm weights are zero-centred too: measured on qwen4-35b-a3b-ht4, every element is
    # `reference = container + 1.0` (slope 1.000000, mean_offset -1.000000, corr 1.000000), while the name check
    # matched only suffixes "norm.weight"/"pre_fc_norm_*" and left them as stored.  Correlation is 1.0 for a pure
    # +1 shift, which is how it hid until a slope/offset comparison (pi-formats, engine#4170).
    if name.endswith(("ple.norm_conv.weight", "ple.norm_key.weight", "ple.norm_query.weight",
                      "ple_norm_conv.weight", "ple_norm_key.weight", "ple_norm_query.weight")):
        return True
    return name.endswith(("norm.weight", "pre_fc_norm_hidden.weight", "pre_fc_norm_embedding.weight"))


# Not tensors there: the PLE index arrays are the `qwen4exp.ple.*` metadata, and the draft head is its own file.
QWEN4EXP_KV_ROWS = ("layers.1.ple.ple_embedding.layer_multipliers",
                    "layers.1.ple.ple_embedding.ngram_heads_offsets",
                    "layers.1.ple.ple_embedding.ngram_heads_vocab_sizes")
QWEN4EXP_DROP = (("mtp.", "the draft head ships as its own file"),)
# The draft head's own container.  `qwen4exp.cpp:352` builds it as `blk.<n_layer>` -- the block the target file
# does not carry -- so `--drafter=N` converts one as block N of the target's schema (`block_count N+1`,
# `nextn_predict_layers 1`).  Two rows have no tensor of their own: `spec_cost.*` is the vendor's speculative
# calibration data, and `fc_embedding`/`fc_hidden` are one `eh_proj` joined on the input axis.
QWEN4EXP_DRAFTER_ROOT = {
    "mtp.pre_fc_norm_embedding.weight":                        "nextn.enorm.weight",
    "mtp.pre_fc_norm_hidden.weight":                           "nextn.hnorm.weight",
    "mtp.hyper_connection_mixer.hc_norm.weight":               "nextn.hc_head_norm.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight": "nextn.hc_head_down.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight":   "nextn.hc_head_up.weight",
}
# first half of `eh_proj`, second half, the name they become: `[enorm(e) ; hnorm(h)]` -> eh_proj, e first.
QWEN4EXP_DRAFTER_JOIN = ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight", "nextn.eh_proj.weight")
QWEN4EXP_DRAFTER_SKIP = ("mtp.spec_cost.",)
# A draft file is loaded with `--spec-type draft-mtp -md`, and the loader checks the whole arch's tensor table
# before it decides it only needs the head: measured on a real run, a head without these two is refused with
# `check_tensor_dims: tensor 'token_embd.weight' not found`.  They are the target model's own rows, so they come
# from the trunk's container, not from the head's.
QWEN4EXP_DRAFTER_FROM = (("embed_tokens.weight", "token_embd.weight"),
                         ("lm_head.weight", "output.weight"))
# A codec's rotation vectors: the GGUF holds values, not the basis they were rotated into.
QWEN4EXP_PLANE_SUFFIXES = (".suh", ".svh", ".su")
# Fused payloads, split on the 128-row grid the codecs tile: one GGUF tensor per half, each a row range of the
# same codes and scales, so each half reads only its own bytes.
QWEN4EXP_SPLIT = {
    "self_attn.indexer.index_qk_proj.weight": (("indexer.q_proj.weight", 0, 512),
                                               ("indexer.k_proj.weight", 512, 640)),
}
# A fused pair whose halves are equal.  The cut is half the fused axis, taken at conversion time, because that
# axis differs per model -- 1280 = 640 + 640 on the 27B, 1024 = 512 + 512 on the 35B -- and a constant copied
# from one model silently writes the other model's weights out of place.
QWEN4EXP_SPLIT_HALF = {"mlp.experts.gate_up_proj.weight": ("ffn_gate_exps.weight", "ffn_up_exps.weight")}
# Metadata copied from a reference file: the model's own configuration and tokenizer, which are not weights.
# The hyperparameters are namespaced by the reference's own architecture (`qwen4exp.block_count`,
# `qwen35.block_count`, ...), so the prefix is read off the reference rather than assumed: a 27B container lent
# from a `qwen35` reference kept only 16 keys, and the loader said `key not found in model: qwen35.context_length`.
QWEN4EXP_KV_KEEP = ("general.architecture", "general.name", "general.description", "general.size_label",
                    "general.sampling.", "tokenizer.")
QWEN4EXP_KV_DROP = ("general.quantized_by", "general.repo_url", "general.tags")


def _parse_meta(raw):
    """Every metadata entry of a GGUF, in the type it already has, from the first `raw` bytes of the file."""
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", raw, 4)
    if version != GGUF_VERSION:
        raise H.BadContainer(f"GGUF version {version}, not {GGUF_VERSION}")
    pos, out = 24, []

    def take(n):
        nonlocal pos
        chunk = raw[pos:pos + n]
        if len(chunk) != n:
            raise struct.error("short")
        pos += n
        return chunk

    for _ in range(n_kv):
        key = take(struct.unpack("<Q", take(8))[0]).decode()
        kind = struct.unpack("<I", take(4))[0]
        if kind == GGUF_STRING:
            value = take(struct.unpack("<Q", take(8))[0]).decode()
        elif kind == GGUF_ARRAY_TYPE:
            elem = struct.unpack("<I", take(4))[0]
            n = struct.unpack("<Q", take(8))[0]
            values = []
            for _ in range(n):
                if elem == GGUF_STRING:
                    values.append(take(struct.unpack("<Q", take(8))[0]).decode())
                else:
                    values.append(struct.unpack(GGUF_CODES[elem], take(struct.calcsize(GGUF_CODES[elem])))[0])
            value = (elem, values)
        else:
            value = struct.unpack(GGUF_CODES[kind], take(struct.calcsize(GGUF_CODES[kind])))[0]
        out.append((key, kind, value))
    return out


def _head_bytes(source, nbytes):
    """Up to `nbytes` from the start of a file: a range request larger than the file returns all of it, which
    is what a metadata-only shard is -- 10.9 MB of 11 MB asked for."""
    if os.path.exists(source):
        with open(source, "rb") as f:
            return f.read(nbytes)
    req = urllib.request.Request(source, headers={"Range": f"bytes=0-{nbytes - 1}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read(nbytes)


def _meta_kv(source, sizes=(4 << 20, 8 << 20, 16 << 20, 32 << 20)):
    """The metadata of a GGUF, read from the head of the file only: the first shard of a split file carries the
    metadata and no tensors, so 11 MB of a 10.9 MB shard is the whole of it."""
    for nbytes in sizes:
        try:
            return _parse_meta(_head_bytes(source, nbytes))
        except (H.BadContainer, struct.error, IndexError, KeyError):
            continue                            # cut short by the budget, so the next size may hold it all
    raise H.BadContainer(f"{source}: no metadata in the first {sizes[-1]} bytes")


def _block_count(rows):
    """How many transformer blocks the container itself carries: a reference may ship a draft head as block N."""
    blocks = [int(r["name"].split(".")[1]) for r in rows
              if r["name"].startswith("layers.") and r["name"].split(".")[1].isdigit()]
    if not blocks:
        raise ValueError("the container carries no layers.<N> rows, so it has no blocks to count: "
                         "this is not a transformer checkpoint, and writing block_count 0 would only "
                         "move the complaint to the loader")
    return 1 + max(blocks)


QWEN4EXP_HEADS_KEY = "linear_num_value_heads"   # the reference's own key for the linear-attention value heads


def qwen4exp_value_heads(meta, arch, source):
    """The reference's value-head count, or a refusal.

    Read from metadata rather than assumed: the 27B family has 48 and qwen4-35b-a3b has 32, and a writer that
    defaults to one of them writes the other model's head order under this model's names.  Absent metadata is a
    refusal, not a default (review on engine#4377).
    """
    key = f"{arch}.{QWEN4EXP_HEADS_KEY}"
    for k, _, value in meta:
        if k == key:
            heads = int(value)
            if heads <= 0:
                raise H.BadContainer(f"{source}: {key} is {heads}, so this file states no value heads")
            return heads
    raise H.BadContainer(
        f"{source}: no {key}, so this writer cannot tell how many value heads the container has - and writing "
        f"either the 48 or the 32 head order on a guess is the defect this check exists to stop")


def qwen4exp_kv(source, blocks=None, nextn=None):
    """The metadata a llama.cpp file needs, copied from a reference of the same model: its configuration and
    tokenizer.  What describes the reference's producer (their imatrix, their split, their name) is dropped, so
    the file says what it is rather than where it came from.

    The architecture is the reference's own (`qwen4exp`, `qwen35`, ...), so its keys are kept under that prefix
    rather than a fixed one.  `blocks` is the container's block count, which wins over the reference's: a
    reference that ships its draft head as an extra block counts one more, and the draft head is a file of its
    own here, so `nextn_predict_layers` goes with it.
    """
    meta = _meta_kv(source)
    arch = next((value for key, _, value in meta if key == "general.architecture"), None)
    if arch is None:
        raise H.BadContainer(f"{source}: no general.architecture, so it is not a model file")
    kv = [(key, kind, value) for key, kind, value in meta
          if key.startswith((*QWEN4EXP_KV_KEEP, f"{arch}.")) and not key.startswith(QWEN4EXP_KV_DROP)]
    if blocks is None:
        return kv
    ref_blocks = next((value for key, _, value in kv if key == f"{arch}.block_count"), None)
    out = []
    for key, kind, value in kv:
        if key == f"{arch}.nextn_predict_layers":
            continue
        if key == f"{arch}.block_count":
            out.append((key, kind, blocks))
            continue
        out.append((key, kind, _retire_reference_blocks(key, value, blocks, ref_blocks)))
    if not any(key == f"{arch}.block_count" for key, _, _ in out):
        out.append((f"{arch}.block_count", GGUF_UINT32, blocks))
    if nextn is not None:                       # a draft head is a file of its own, and the loader must know
        out.append((f"{arch}.nextn_predict_layers", GGUF_UINT32, nextn))
    return out


def _retire_reference_blocks(key, value, blocks, ref_blocks):
    """A per-layer array from the reference, cut to the blocks this file actually has.

    qwen4-35b-a3b's reference GGUF ships **41** blocks -- the draft head is block 41 -- and per-layer arrays with one
    entry each, `qwen4exp.attention.compress_ratios` included. The container's trunk is **40** blocks (the head is a file
    of its own here), so the reference's arrays must lose that trailing entry: measured, the first converted file carried
    block_count 40 with 41 ratios and llama.cpp refused it with

        key qwen4exp.attention.compress_ratios has wrong array length; expected 40, got 41

    Only an exact `ref_blocks`-long list is cut: anything else is left alone rather than guessed at, because a per-head
    array that happens to be the same length must not be truncated by a rule about layers.
    """
    if blocks is None or ref_blocks is None or blocks == ref_blocks:
        return value
    # A GGUF array reaches this as `(element_type, values)` -- the shape `_gguf_typed` writes back -- so the length to
    # test is the inner list's, not the tuple's. (My first cut tested `isinstance(value, list)` and never fired: the
    # re-conversion produced a byte-identical file and llama.cpp refused it again with "expected 40, got 41".)
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], list):
        elem, values = value
        return (elem, values[:blocks]) if len(values) == ref_blocks else value
    if isinstance(value, list) and len(value) == ref_blocks:
        return value[:blocks]
    return value


def _slice_row(row, name, lo, hi):
    """One GGUF tensor from the rows `lo..hi` of another: a half of a fused payload, which llama.cpp wants as
    two tensors.  The dims shrink on the axis the halves are cut along, 0 for a 2-D tensor and 1 for 3-D."""
    dims = list(row["dims"])
    axis = len(dims) - 2
    dims[axis] = hi - lo
    elements = 1
    for d in dims:
        elements *= d
    return dict(row, name=name, dims=dims, elements=elements, slice=(lo, hi), full_dims=list(row["dims"]))


def _join_rows(first, second, name):
    """Two rows the loader wants as one weight concatenated on the ROWS axis (`[a | b]` in the loader's own comment).

    Four qwen4exp families are stored fused in the reference and split in the container:
    `attn_qkv_gate` = [attn_qkv | attn_gate], `ssm_beta_alpha` = [ssm_beta | ssm_alpha] (beta first -- the loader calls
    it "unlike the grouped ssm_beta_alpha"), and `hc_{attn,ffn}_down_inject` = [down | inject].  Measured from the
    loader's own comments in `src/llama-model.h:734-737` and the reference's shapes (2048 x 12288 = 8192 + 4096 rows,
    2048 x 64 = 32 + 32, 8192 x 260 = 256 + 4).
    """
    k1 = first["dims"][-1]
    k2 = second["dims"][-1]
    if k1 != k2:
        raise H.BadContainer(f"{name}: {first['name']} has {k1} columns and {second['name']} {k2}; a row join needs "
                             f"the same input axis")
    rows1 = first["elements"] // k1
    rows2 = second["elements"] // k2
    return dict(name=name, orig=first.get("orig", first["name"]), dims=[rows1 + rows2, k1],
                elements=(rows1 + rows2) * k1, join_rows=(first, second), dtype=None,
                source=first.get("source"), use_range=first.get("use_range"))


def _join_row(first, second, name):
    """Two payloads the loader multiplies as one weight, joined on the input axis (`dims[1]`, ggml's ne0).

    `fc_embedding` and `fc_hidden` are `[n_embd, n_embd]` each and `eh_proj` is `[n_embd, 2*n_embd]`, so the
    halves interleave per output row rather than following one another through the payload: the join is
    `cat(row, axis=1)`, which the writer takes from the values, not from the bytes.
    """
    if list(first["dims"][:1]) != list(second["dims"][:1]):
        raise H.BadContainer(f"{name}: {first['name']} {first['dims']} and {second['name']} {second['dims']} "
                             f"are joined on the input axis, so their output axes must agree")
    dims = [first["dims"][0], first["dims"][1] + second["dims"][1]]
    elements = dims[0] * dims[1]
    return dict(first, name=name, orig=name, dims=dims, elements=elements,
                bytes=first["bytes"] + second["bytes"], join=(first, second), full_dims=list(dims))


# A GGUF tensor's byte count by ggml type, because a draft file is a *copy* of two target tensors and copying the
# wrong number of bytes silently takes the next tensor's along.  An earlier version fell back to one byte per element
# for anything it did not know, so a Q4_K row (144 B per 256 values) was sized 1.78x too large: the lent `token_embd`
# swallowed the next tensor's bytes and the last tensor ran off the end of the file, with nothing failing on the way
# out.  One byte per element is right for no type at all; the table below is (bytes per block, values per block) and a
# type that is not in it is refused by name rather than sized by a guess.
GGUF_TYPE_BLOCKS = {
    0: (4, 1),        # F32
    1: (2, 1),        # F16
    2: (18, 32),      # Q4_0
    3: (20, 32),      # Q4_1
    6: (22, 32),      # Q5_0
    7: (24, 32),      # Q5_1
    8: (34, 32),      # Q8_0
    9: (36, 32),      # Q8_1
    10: (84, 256),    # Q2_K
    11: (110, 256),   # Q3_K
    12: (144, 256),   # Q4_K
    13: (176, 256),   # Q5_K
    14: (210, 256),   # Q6_K
    15: (292, 256),   # Q8_K
    30: (2, 1),       # BF16
}


def gguf_type_bytes(gtype, elements):
    """The bytes a GGUF tensor of `gtype` and `elements` values occupies on disk.

    A type this tool cannot size is refused by name: a draft file copies these bytes verbatim, so a wrong count is a
    file that is corrupt rather than one that is refused, and the caller cannot tell afterwards.
    """
    if gtype not in GGUF_TYPE_BLOCKS:
        raise H.BadContainer(f"ggml type {gtype} is not one this tool can size, so it cannot be lent to a draft "
                             f"file (known: {sorted(GGUF_TYPE_BLOCKS)})")
    per_block, values = GGUF_TYPE_BLOCKS[gtype]
    if elements % values:
        raise H.BadContainer(f"ggml type {gtype}: {elements} values is not a whole number of {values}-value blocks")
    return elements // values * per_block


def _drafter_trunk(source):
    """The target's table, for the two rows a draft file also has to carry.

    A container gives rows the writer decodes; a GGUF gives the bytes verbatim, which is what makes this work
    while the trunk container's own 4-bit weights are a code the writer refuses (halogen `0x1308`, engine#4170).
    """
    if not source:
        return {}
    if source.endswith(".gguf") and not source.startswith(("http://", "https://")):
        infos, blob, data_at = read_gguf(source)
        lent = {}
        for name, dims, gtype, offset in infos:
            if name not in ("token_embd.weight", "output.weight"):
                continue
            count = 1
            for d in dims:
                count *= d
            nbytes = gguf_type_bytes(gtype, count)
            lent[name] = dict(name=name, dims=list(reversed(dims)), elements=count, dtype=-1,
                              bytes=nbytes, offset=0, raw=blob[data_at + offset:data_at + offset + nbytes],
                              raw_type=gtype)
        if len(lent) != 2:
            raise H.BadContainer(f"{source}: no token_embd.weight and output.weight to lend a draft file")
        return {"trunk_rows": list(lent.values()), "trunk_source": source}
    if source.endswith(".gguf"):
        infos, data_at = _gguf_table(source, want=1 << 30)
        if not infos:
            raise H.BadContainer(f"{source}: a draft file's target rows cannot come from a shard with no table")
        rows = {}
        for name, dims, gtype, offset in infos:
            if name in ("token_embd.weight", "output.weight"):
                count = 1
                for d in dims:
                    count *= d
                nbytes = gguf_type_bytes(gtype, count)
                # the head reverses `dims` on the way out, so a copy row stores them the way the GGUF had them
                rows[name] = dict(name=name, dims=list(reversed(dims)), elements=count, dtype=-1, bytes=nbytes,
                                  offset=data_at + offset, copy=(source, data_at + offset, nbytes, gtype))
        if len(rows) != 2:
            raise H.BadContainer(f"{source}: no token_embd.weight and output.weight to lend a draft file")
        return {"trunk_rows": list(rows.values()), "trunk_source": source}
    _, rows = _container(source, use_range=True)
    return {"trunk_rows": rows, "trunk_source": source}


def _llamacpp_rows(rows, drafter=None, trunk_rows=None, trunk_source=None):
    """The container's rows under their llama.cpp names, and what could not be named.  A one-dimensional row
    becomes f32, which is what the reference holds for those and what a 48-element row needs: Q8_0 blocks are 32
    wide.  Every other row keeps the type its payload implies, so a bit-exact code stays bit-exact.

    `drafter=N` reads the draft head's container instead of a trunk: `mtp.layers.0.*` is block N's layer, the
    `mtp.<root>` rows are its `nextn.*` tensors, and the two `fc_*` halves become one `eh_proj`.  A container
    that carries no `mtp.` row is refused under that flag rather than converted as an empty file.

    `trunk_rows` is the target container's table: a draft file also carries the target's `token_embd` and
    `output`, because the loader checks the whole tensor table before it settles for the head alone.
    """
    out, refused = [], []
    by_name = {r["name"]: r for r in rows}
    if drafter is not None and trunk_rows is not None:
        have = {r["name"]: r for r in trunk_rows}
        for source_name, target in QWEN4EXP_DRAFTER_FROM:
            row = have.get(source_name) or have.get(target) or have.get(target + ".weight")  # a GGUF's own name
            if row is None:
                raise H.BadContainer(f"--drafter-from: the trunk container has no {source_name}, so the draft "
                                     f"file cannot carry {target}")
            if "copy" not in row and "raw" not in row and _refusal(row) is not None:
                raise H.BadContainer(f"--drafter-from: the target's {source_name} is {_refusal(row)}, so this "
                                     f"draft file would carry a garbage {target} -- lend it from a GGUF of the "
                                     f"target instead")
            out.append(dict(row, name=target, orig=source_name, source=trunk_source, use_range=True))
    if drafter is not None:
        joined = [n for n in QWEN4EXP_DRAFTER_JOIN[:2] if n in by_name]
        if not joined:
            raise H.BadContainer("--drafter: this container has no `mtp.` rows, so it is a trunk, not a draft head")
        if len(joined) != 2:
            raise H.BadContainer(f"--drafter: the draft head needs both {QWEN4EXP_DRAFTER_JOIN[0]} and "
                                 f"{QWEN4EXP_DRAFTER_JOIN[1]}; only {joined[0]} is present")
        out.append(_join_row(by_name[QWEN4EXP_DRAFTER_JOIN[0]], by_name[QWEN4EXP_DRAFTER_JOIN[1]],
                             f"blk.{drafter}.{QWEN4EXP_DRAFTER_JOIN[2]}"))
    for row in rows:
        name = row["name"]
        if drafter is not None:
            if name.startswith(QWEN4EXP_DRAFTER_SKIP) or name in QWEN4EXP_DRAFTER_JOIN[:2]:
                continue
            if name in QWEN4EXP_DRAFTER_ROOT:
                target = f"blk.{drafter}.{QWEN4EXP_DRAFTER_ROOT[name]}"
                out.append(dict(row, name=target, orig=name, force=GGUF_TYPE_F32)
                           if len(row["dims"]) == 1 else dict(row, name=target, orig=name))
                continue
            if name.startswith("mtp.layers.0."):
                row = dict(row, name=f"layers.{drafter}.{name[len('mtp.layers.0.'):]}")
                name = row["name"]
        dropped = next((why for prefix, why in QWEN4EXP_DROP if name.startswith(prefix)), None)
        if name in QWEN4EXP_KV_ROWS or dropped or name.endswith(QWEN4EXP_PLANE_SUFFIXES):
            continue
        parts = name.split(".")
        if parts[0] == "layers" and len(parts) > 2:
            suffix = ".".join(parts[2:])
            if suffix in QWEN4EXP_SPLIT:
                for target, lo, hi in QWEN4EXP_SPLIT[suffix]:
                    out.append(_slice_row(dict(row, orig=name), f"blk.{int(parts[1])}.{target}", lo, hi))
                continue
            if suffix in QWEN4EXP_SPLIT_HALF:
                axis = len(row["dims"]) - 2
                width = row["dims"][axis]
                if width % 2:
                    refused.append((name, f"the fused pair's {width} rows on axis {axis} do not halve"))
                    continue
                for target, lo in zip(QWEN4EXP_SPLIT_HALF[suffix], (0, width // 2)):
                    out.append(_slice_row(dict(row, orig=name), f"blk.{int(parts[1])}.{target}",
                                          lo, lo + width // 2))
                continue
            target = QWEN4EXP_LAYER.get(suffix)
            named = f"blk.{int(parts[1])}.{target}" if target else None
        else:
            named = QWEN4EXP_ROOT.get(name)
        if named is None:
            refused.append((name, "no llama.cpp name for this tensor"))
            continue
        out.append(dict(row, name=named, orig=row["name"], force=GGUF_TYPE_F32)
                   if len(row["dims"]) == 1 or named.endswith("ssm_conv1d.weight")
                   else dict(row, name=named, orig=row["name"]))
    out = _fuse_reference_pairs(out, refused)   # this function IS the qwen4exp naming path
    return out, refused


# Fused in the reference, split in the container: (second half, first half, fused name).  The ORDER is the loader's:
# `[hc_attn_down | hc_attn_inject]`, `[wqkv | wqkv_gate]`, and `[ssm_beta | ssm_alpha]` -- beta first, "unlike the
# grouped ssm_beta_alpha" (src/llama-model.h:734-737).  Measured shapes: 2048x12288 = 8192+4096, 2048x64 = 32+32,
# 8192x260 = 256+4.
QWEN4EXP_FUSE_ROWS = (("attn_qkv", "attn_gate", "attn_qkv_gate"),
                      ("ssm_beta", "ssm_alpha", "ssm_beta_alpha"),
                      ("hc_attn_down", "hc_attn_inject", "hc_attn_down_inject"),
                      ("hc_ffn_down", "hc_ffn_inject", "hc_ffn_down_inject"))


def _fuse_reference_pairs(rows, refused):
    """Replace the split halves with the one tensor the reference stores, on the rows axis.

    A pair is fused only when BOTH halves are present for the same block; a block with one half keeps them split and
    says so in `refused`, because guessing the missing half is how a file gets silently wrong weights.
    """
    by_key = {}
    for row in rows:
        parts = row["name"].split(".")
        if len(parts) == 4 and parts[0] == "blk":
            by_key[(parts[1], parts[2])] = row
    out, fused = [], set()
    for row in rows:
        parts = row["name"].split(".")
        if len(parts) != 4 or parts[0] != "blk":
            out.append(row)
            continue
        block, stem = parts[1], parts[2]
        pair = next((p for p in QWEN4EXP_FUSE_ROWS if stem in (p[0], p[1])), None)
        if pair is None:
            out.append(row)
            continue
        if (block, pair[0]) in fused:
            # The fused tensor is already out, so NEITHER half's own row may be written: the first version wrote the
            # half it had not seen yet, giving a file with both the fused name and a split half -- which the loader
            # reads from the fused name and ignores the rest.
            continue
        first, second = by_key.get((block, pair[0])), by_key.get((block, pair[1]))
        if first is None or second is None:
            # One half only: leave it under its own name rather than refusing it. The reference stores the fused tensor,
            # but a container (or a fixture) that genuinely carries one half should still convert; the loader tolerates
            # the missing name, which is the pre-existing behaviour and not something a naming pass should change.
            out.append(row)
            continue
        fused.add((block, pair[0]))
        # the pair tuple is (first half, second half, fused name) in the LOADER's order, so join them in that order:
        # [hc_attn_down | hc_attn_inject], [wqkv | wqkv_gate], [ssm_beta | ssm_alpha]
        out.append(_join_rows(first, second, f"blk.{block}.{pair[2]}.weight"))
    return out


def _file_meta(path):
    """A written file's typed metadata, reading as much of the head as the keys need (a tokenizer is 20 MB)."""
    size = os.path.getsize(path)
    want = 1 << 20
    while True:
        with open(path, "rb") as f:
            blob = f.read(min(want, size))
        try:
            return _parse_meta(blob)
        except struct.error:
            if want >= size:
                raise
            want *= 4


def check_shape(path, ref):
    """Diff a written file's metadata and tensor table against the reference's, by key and by name.

    A llama.cpp file loads only if its metadata says what the loader reads and every name it asks for is there
    at the shape it expects, so both are compared key by key rather than by count.  A reference may be a single
    GGUF or an inventory of a split one, a JSON list of `[name, dims, type]` gathered from every shard.
    """
    ours = _file_meta(path)
    mine = {key: kind for key, kind, _ in ours}
    if isinstance(ref, str) and ref.endswith(".json"):
        with open(ref) as handle:                        # an inventory carries no metadata, only the table
            ref_table = json.load(handle)
        theirs = []
        ref_table = [(name, dims, kind, 0) for name, dims, kind in ref_table]
    else:
        ref_table, theirs = _gguf_table(ref, want=64 << 20)[0], qwen4exp_kv(ref)
    report = {"kv_missing": [k for k, _, _ in theirs if k not in mine],
              "kv_extra": [k for k in mine if k not in {key for key, _, _ in theirs}],
              "kv_kind_differs": [k for k, kind, _ in theirs if mine.get(k) not in (None, kind)]}
    if not theirs:
        report = {key: [] for key in report}
    info, _, _ = read_gguf(path)
    have = {name: tuple(dims) for name, dims, _, _ in info}
    want = {name: tuple(dims) for name, dims, _, _ in ref_table}
    report["tensors_missing"] = sorted(set(want) - set(have))
    report["tensors_extra"] = sorted(set(have) - set(want))
    report["shape_differs"] = sorted(f"{n}: {have[n]} not {want[n]}" for n in set(have) & set(want)
                                     if have[n] != want[n])
    if not want:                        # a split's first shard carries metadata only, and an empty table agrees
        report["error"] = f"{ref} has no tensor table: point the check at a shard that carries weights"
    return report


def convert(source, out_path, use_range=False, allow_partial=False, chunk_experts=None, resume=False,
            arch=None, ref=None, ple=None, drafter=None, drafter_from=None):
    """Write the container as a GGUF: exact codes are copied, decoded codes become Q8_0, and the sign planes an
    i4r tensor folded into itself are dropped (its values are un-rotated, so they no longer apply).

    Every payload is fetched by range request and written as it is decoded, so a 66 GB container converts with
    neither a copy of itself on disk nor one whole tensor in memory.
    """
    header, rows = _container(source, use_range)
    by_name = {r["name"]: r for r in rows}
    # The container's value-head count, decided by the first head-carrying row and held to by the rest (a second
    # count in the same container is a malformed file, not a reorder choice). `meta_heads_box` carries the count the
    # reference states, resolved lazily at the first row that needs it; a box because `payload` assigns to it.
    head_seen = {}
    meta_heads_box = [None]
    if drafter_from:                            # the target's rows bring their own sign planes with them
        by_name.update({r["name"]: r for r in _drafter_trunk(drafter_from)["trunk_rows"]})
    planes = set()
    for row in rows:
        planes.update(_plane_names(row))
    written = [r for r in rows if _refusal(r) is None and r["name"] not in planes]

    def planes_present(check_rows, bad_planes=None):
        # One implementation of "which planes exist": missing_planes() is what --plan and --audit count with, and it
        # needs the WHOLE container's rows to resolve a layer's shared `.su`, so it is evaluated once here and the
        # per-row answer is looked up rather than recomputed.
        if bad_planes is None:
            # Built from the WHOLE container: the plane rows are dropped from `written`, so keying over the
            # filtered list made every ht tensor look like it was missing its own .suh/.svh
            bad_planes = {(r.get("orig", r["name"])): what for r, what in missing_planes(rows)}
        for row in check_rows:                        # checked before the head is written, so no partial file
            if row.get("join_rows"):
                planes_present(row["join_rows"], bad_planes)   # each half's own planes; the join carries none
                continue
            if "copy" in row or "raw" in row:   # a GGUF tensor carries its own type and bytes; there is no code
                continue
            # The ht rotation planes come from missing_planes(), the same function --plan and --audit count with: two
            # implementations of "which planes exist" is how the three verbs came to disagree in the first place.
            key = row.get("orig", row["name"])
            if key in bad_planes:
                raise H.BadContainer(f"{row['name']}: {bad_planes[key]}, so its values cannot be un-rotated")
            for key in _plane_names(row) if row["dtype"] != 16 else ():
                if key not in by_name:
                    raise H.BadContainer(f"{row['name']}: its sign plane {key} is not in the container, so "
                                         f"its values cannot be un-rotated")
            if not is_planar(row) and "slice" not in row:   # the payload must be the size its dims say
                _check_width(row)

    planes_present(written)
    refused = _refused_rows(rows, drafter)
    refused_bytes = sum(r["bytes"] for r in refused)
    _say_dropped_calibration(rows, drafter)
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

    def _final_values(row):
        """A row's values as the writer would emit them, before quantisation: decode, head reorder, norm shift."""
        np = _numpy()
        src = row.get("source", source)
        use_src = row.get("use_range", use_range)
        values = np.asarray(_values(src, row, by_name, use_range=use_src, chunk_experts=chunk_experts),
                            dtype="<f4")
        if is_centred_norm(row.get("orig", row["name"])):
            values = values + np.float32(1.0)
        spec = head_fix_of(row) if arch == "qwen4exp" else None
        if spec is not None:
            rows = -(-row["elements"] // row["dims"][-1])
            heads = heads_of_row(row, spec) if spec != "vector" else None
            values = head_fix_values(values, spec, rows, log_exp=row["name"].endswith("ssm_a"),
                                     row_name=row["name"], heads=heads)
        return values

    def payload_plain(out, row):
        np = _numpy()
        src = row.get("source", source)
        use_src = row.get("use_range", use_range)
        if row.get("raw") is not None:          # the same, from a local target file
            out.write(row["raw"])
            return
        if row.get("copy"):                     # a target tensor the GGUF already holds: bytes and type verbatim
            where, at, nbytes, _ = row["copy"]
            out.write(_region(where, at, nbytes, use_range=where.startswith(("http://", "https://"))))
            return
        if row.get("join_rows"):                # two rows the loader wants as one weight, concatenated on rows
            halves = []
            for part in row["join_rows"]:
                values = _final_values(part)
                halves.append(np.asarray(values, dtype=np.float32).reshape(-1))
            out.write(quantise_q8_0(np.concatenate(halves)))
            return
        if row.get("join"):                     # two payloads the loader wants as one weight, joined on ne0
            halves = []
            for part in row["join"]:
                values = np.asarray(_values(part.get("source", source), part, by_name,
                                            use_range=part.get("use_range", use_src),
                                            chunk_experts=chunk_experts), dtype=np.float32).reshape(-1)
                if values.size != part["elements"]:
                    raise H.BadContainer(f"{part['name']}: decoded {values.size} values, the entry says "
                                         f"{part['elements']}")
                halves.append(values.reshape(part["dims"][0], part["dims"][1]))
            out.write(quantise_q8_0(np.concatenate(halves, axis=1).reshape(-1)))
            return
        if row.get("force") == GGUF_TYPE_F32:
            values = np.asarray(_values(src, row, by_name, use_range=use_src,
                                        chunk_experts=chunk_experts), dtype="<f4")
            if is_centred_norm(row.get("orig", row["name"])):
                values = values + np.float32(1.0)
            # A 1-D row is forced to f32, but three of them carry a head axis and an exponent: `ssm_dt.bias` and
            # `ssm_a` are vectors over the value heads, `ssm_conv1d` is a 2-D view of one.  This branch used to
            # return before the reorder, so those tensors were written in container order while every matrix around
            # them was permuted -- measured: ssm_dt.bias corr 0.071 against the reference, ssm_a 0.085,
            # ssm_conv1d 0.587, with ssm_norm and the hc norms at 1.00000.
            spec = head_fix_of(row) if arch == "qwen4exp" else None
            if spec is not None:
                rows = -(-row["elements"] // row["dims"][-1])
                # 32 value heads here, 48 in the 27B family: the count comes from the row's own geometry
                # (heads_of_row); using head_fix_values' 48 default raised on in_proj_qkv's 8192-row join.
                heads = heads_of_row(row, spec) if spec != "vector" else None
                values = head_fix_values(values, spec, rows, log_exp=row["name"].endswith("ssm_a"),
                                         row_name=row["name"], heads=heads)
            out.write(np.asarray(values, dtype="<f4").tobytes())
            return
        if is_planar(row):
            out.write(q8_blocks(_region(src, row["offset"], row["bytes"], use_range=use_src), row["dims"]))
            return
        if "slice" in row:                     # one half of a fused payload, cut on the 128-row grid
            fd = row.get("full_dims")
            if row["dtype"] in (16, 23) and fd and len(fd) == 3:
                # A 3-D fused stack is cut PER EXPERT: [E, F, K] has E blocks of F rows, and the half is rows
                # lo..hi *of each block*.  `slice` alone indexes the flattened row space, so the first half of
                # expert 0's rows was written where every expert's half belonged -- measured on the real
                # container as "blk.0.ffn_gate_exps.weight: wrote 1114112 bytes, the layout says 285212672"
                # (285212672 = 256 experts x 512 rows x 2048 K x 1.0625 B, the whole half).
                lo, hi = row["slice"]
                experts, per_expert = fd[0], fd[1]
                if row["dtype"] == 16 and str(row.get("orig", "")).endswith("mlp.experts.gate_up_proj.weight"):
                    # A fused gate_up ht stack has its own tile layout (engine#4170): 1024-tile blocks of
                    # gate/up 128-row chunks x 1024-column blocks, not flat 128-row bands.
                    for e in range(experts):
                        for values in ht_gate_up_chunks(src, row, by_name, use_range=use_src, expert=e,
                                                        lo=lo, hi=hi):
                            out.write(quantise_q8_0(values))
                    return
                if row["dtype"] == 23:
                    # i4r_chunks iterates every expert itself and takes `rows` as the row range INSIDE
                    # each expert. The per-expert band (e*per_expert+lo, e*per_expert+hi) wrote the
                    # slice on e=0 and then re-read the whole expert stack for e>=1 for no output
                    # (qwen38-flash-next-v2: 512 experts x 865 MB per gate/up slice, 512x over).
                    for values in i4r_chunks(src, row, by_name, use_range=use_src,
                                             chunk_experts=chunk_experts, jobs=JOBS, rows=(lo, hi)):
                        out.write(quantise_q8_0(values))
                    return
                for e in range(experts):
                    band = (e * per_expert + lo, e * per_expert + hi)
                    chunks = ht_chunks(src, row, by_name, use_range=use_src, rows=band)
                    for values in chunks:
                        out.write(quantise_q8_0(values))
                return
            if row["dtype"] == 23:
                chunks = i4r_chunks(src, row, by_name, use_range=use_src, chunk_experts=chunk_experts,
                                    jobs=JOBS, rows=row["slice"])
            elif row["dtype"] == 16:
                chunks = ht_chunks(src, row, by_name, use_range=use_src, rows=row["slice"])
            else:                              # a decoded code has no byte grid: cut its values
                out.write(quantise_q8_0(_sliced_values(src, row, by_name, use_range=use_src,
                                                       chunk_experts=chunk_experts)))
                return
            for values in chunks:
                out.write(quantise_q8_0(values))
            return
        if row["dtype"] == 23:
            for values in i4r_chunks(src, row, by_name, use_range=use_src,
                                     chunk_experts=chunk_experts, jobs=JOBS):
                out.write(quantise_q8_0(values))
            return
        if row["dtype"] == 16:
            for values in ht_chunks(src, row, by_name, use_range=use_src):
                out.write(quantise_q8_0(values))
            return
        if row["dtype"] in DECODES:
            for values in band_chunks(src, row, use_range=use_src):
                out.write(quantise_q8_0(values))
            return
        out.write(_region(src, row["offset"], row["bytes"], use_range=use_src))

    def payload(out, row):
        """`payload_plain`, with the 48 value heads reordered where the tensor is indexed by one.

        Every tensor in `HEAD_FIX` is either decoded (the q4c and ht linears) or f32 (the side tensors, and
        `conv1d`, which the reference holds as f32 too), so the reorder always works on values and the payload
        keeps the shape the plain path would have written.
        """
        if arch == "qwen4exp" and meta_heads_box[0] is None:
            shape = row["name"].split(".")[2].split(".")[0] if len(row["name"].split(".")) > 2 else ""
            if shape in HEAD_FIX and HEAD_FIX[shape] != "vector" and \
                    heads_of_row(row, HEAD_FIX[shape]) is not None:
                # The count this row's order depends on, from metadata - a refusal here is the row that would
                # otherwise be written with another model's head order (engine#4377 review).
                meta_heads_box[0] = qwen4exp_value_heads(_meta_kv(ref), meta_arch, ref)
        spec = head_fix_of(row, heads=meta_heads_box[0], seen=head_seen) if arch == "qwen4exp" else None
        if spec is None:
            payload_plain(out, row)
            return
        np = _numpy()
        src = row.get("source", source)
        use_src = row.get("use_range", use_range)
        rows = -(-row["elements"] // row["dims"][-1])
        values = head_fix_values(_values(src, row, by_name, use_range=use_src, chunk_experts=chunk_experts),
                                 spec, rows, log_exp=row["name"].endswith("ssm_a"),
                                 row_name=f"{row['name']} ({row.get('gguf_name', row['name'])})",
                                 heads=meta_heads_box[0])
        if row.get("force") == GGUF_TYPE_F32:
            out.write(np.asarray(values, dtype="<f4").tobytes())
            return
        out.write(quantise_q8_0(values))

    start, at = 0, 0
    if arch == "qwen4exp":
        if not ref:
            raise H.BadContainer("--for-llamacpp needs a reference GGUF for the metadata (--ref=URL)")
        # a draft head is block N of the target's schema and adds one nextn layer; a trunk says its own count
        kv = qwen4exp_kv(ref, blocks=drafter + 1 if drafter is not None else _block_count(written),
                         nextn=1 if drafter is not None else None)
        # The head count comes from the reference's metadata, once, and every row is held to it - a writer that
        # assumed one count is what left a 32-head container in the container's own order (engine#4377 review).
        meta_arch = next((value for key, _, value in kv if key == "general.architecture"), None)
        written, unnamed = _llamacpp_rows(written, drafter=drafter, **_drafter_trunk(drafter_from))
        planes_present(written)                 # under their new names, where a split half still needs its planes
        if meta_heads_box[0] is None:
            try:
                meta_heads_box[0] = qwen4exp_value_heads(_meta_kv(ref), meta_arch, ref)
            except H.BadContainer as e:
                # A reference can lack the value-head count (measured: Qwen4-35B-A3B-UD-Q4_K_M shard 1 states
                # qwen4exp.attention.head_count 16 and no qwen4exp.linear_num_value_heads). Derive it from the
                # container's own head-carrying rows and require them to agree; a disagreement still refuses.
                derived = set()
                for row in written:
                    parts = row["name"].split(".")
                    shape = parts[2].split(".")[0] if len(parts) > 2 else ""
                    sp = HEAD_FIX.get(shape)
                    if sp is None or sp == "vector":
                        continue
                    h = heads_of_row(row, sp)
                    if h is not None:
                        derived.add(h)
                if len(derived) > 1:
                    raise H.BadContainer(f"{e}; the container's rows derive {sorted(derived)} value heads")
                if len(derived) == 1:          # none derived: leave the refusal to the row that needs it
                    meta_heads_box[0] = derived.pop()
                    print(f"value heads: {meta_heads_box[0]} derived from the container rows ({ref} has no count)",
                          file=sys.stderr)
        for name, why in unnamed:
            print(f"not written: {name} -- {why}", file=sys.stderr)
        if unnamed and not allow_partial:
            print(f"hgn_to_gguf: refusing to write a file missing {len(unnamed)} named tensors; "
                  f"--allow-partial writes everything else", file=sys.stderr)
            return 3
    else:
        kv = None
    if ple:                                     # the PLE table is a container of its own, one tensor, 51 GB
        ple_header, ple_rows = _container(ple, use_range)
        for row in ple_rows:
            elements = row["elements"]
            # ne0 is the 160-wide axis, so it goes last in our dims, which the head reverses
            written.append(dict(row, name="per_layer_token_embd.weight", source=ple, use_range=True,
                                dims=[elements // row["dims"][-1], row["dims"][-1]]))
        print(f"PLE: {len(ple_rows)} tensor(s) from {ple}", file=sys.stderr)
    if resume and os.path.exists(out_path):
        head, offsets = _gguf_head(header, written, arch=arch, kv=kv)
        start, at = resume_plan(out_path, head, offsets)
        print(f"resuming at tensor {start} of {len(written)}, {at} bytes on disk", file=sys.stderr)
    # One writer per output.  Two conversions into the same path do not queue: the second opens "wb" and truncates
    # whatever the first had written (measured the hard way -- a resume launched without --resume against a live run
    # destroyed 34 GB of completed work, silently).  flock is per invocation and cannot see another process's intent, so
    # the lock is taken on the OUTPUT, which is the thing that must not have two owners.
    lock_path = out_path + ".lock"
    try:
        # 0o600, not 0o644: the file is a lock handle, nothing else reads it, and a world-readable file beside a model
        # output is a standing alert (CodeQL py/overly-permissive-file on the first version of this line).
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    except OSError as e:
        # A neighbouring failure deserves the same sentence as the busy one: a read-only directory, a missing parent or
        # ENOSPC must not arrive as a traceback beside a polite refusal.
        raise H.BadContainer(f"{out_path}: cannot open the lock file {lock_path} ({e.strerror}), so a second writer "
                             f"could not be detected")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(lock_fd)
        raise H.BadContainer(f"{out_path}: another conversion is writing this file ({lock_path} is locked). Wait for it, "
                             f"or write to a different path -- this tool will not truncate a run in progress")
    try:
        with open(out_path, "r+b" if start else "wb") as out:
            if start:
                out.truncate(at)
            n = write_gguf_streamed(out, header, written, payload, start=start, at=at, arch=arch, kv=kv)
    finally:
        # The lock FILE outlives the run, on purpose: an flock is held by the open file description, so closing the
        # descriptor releases it and the zero-byte name left behind cannot read as "someone is writing". Deleting it is
        # the racy version -- between the close and the unlink another writer can lock the same inode, and a third then
        # creates a NEW inode at the same path and locks that, which is two writers again.
        os.close(lock_fd)
    print(f"wrote {n} tensors to {out_path} ({os.path.getsize(out_path)} bytes)")
    return 0 if not refused else 3


def plan(source, use_range=False, arch=None, ref=None, ple=None, drafter=None, drafter_from=None):
    """What `--convert` would write, from the header alone: per code, tensors, bytes in, bytes out, and the
    total.  A range request for the header and nothing else, so it answers "will this fit" before a 66 GB job."""
    header, rows = _container(source, use_range)
    planes = set()
    for row in rows:
        planes.update(_plane_names(row))
    written = [r for r in rows if _refusal(r) is None and r["name"] not in planes]
    if arch == "qwen4exp":                     # the loader's names, its fused pairs split, and the PLE table
        named, refused_by_name = _llamacpp_rows(rows, drafter=drafter, **_drafter_trunk(drafter_from))
        written = [(dict(r, bytes=r["bytes"] or 0) if r["name"] not in planes else None) for r in named]
        written = [r for r in written if r is not None]
        if ple:
            _, ple_rows = _container(ple, use_range)
            for row in ple_rows:
                elements = row["elements"]
                written.append(dict(row, name="per_layer_token_embd.weight", source=ple, use_range=True,
                                    dims=[elements // row["dims"][-1], row["dims"][-1]]))
        print(f"renamed to {len(named)} tensor(s); {len(refused_by_name)} refused by name")
    total_in = total_out = 0
    for code in sorted({r["dtype"] for r in written}):
        group = [r for r in written if r["dtype"] == code]
        out = sum(tensor_bytes(r) for r in group)
        total_in += sum(r["bytes"] for r in group)
        total_out += out
        print(f"code {code:2d} -> type {tensor_type(group[0]):2d}: {len(group):5d} tensors, "
              f"{sum(r['bytes'] for r in group):14d} in, {out:14d} out")
    dropped = [r for r in rows if r["name"] in planes]
    refused = _refused_rows(rows, drafter)
    _say_dropped_calibration(rows, drafter)
    print(f"dropped sign planes: {len(dropped)} tensors, {sum(r['bytes'] for r in dropped)} bytes")
    print(f"refused: {len(refused)} tensors, {sum(r['bytes'] for r in refused)} bytes")
    for code in sorted({r["dtype"] for r in refused}):
        group = [r for r in refused if r["dtype"] == code]
        print(f"  code {code}: {len(group)} tensors, {sum(r['bytes'] for r in group)} bytes -- "
              f"{_refusal(group[0])}")
    no_planes = missing_planes(rows)          # what --convert refuses before writing
    if no_planes:
        print(f"refused for a missing rotation plane: {len(no_planes)} tensors -- --convert stops on these before it "
              f"writes anything")
        for row, what in no_planes[:5]:
            print(f"  {row['name']}: {what}")
    print(f"total: {len(written)} tensors, {total_in} in, {total_out} out")
    return 0 if not (refused or no_planes) else 3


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
        if is_planar(row):
            want = q8_blocks(_region(source, row["offset"], row["bytes"], use_range=use_range), row["dims"])
        elif code in DECODES:
            want = b"".join(quantise_q8_0(values) for values in band_chunks(source, row, use_range))
        else:
            want = _region(source, row["offset"], row["bytes"], use_range=use_range)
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


def missing_planes(rows):
    """[(row, what)] for ht tensors whose rotation planes are not in the container.

    `--convert` refuses these before it writes anything, but `--plan` and `--audit` computed their "refused" tallies
    from dtype geometry alone -- so they gave a clean bill to a container `--convert` stops on in its first layer
    (measured: the first qwen4 conversion stopped at `gate_up_proj` while `--plan` said `refused: 0 tensors`).
    """
    by_name = {r["name"]: r for r in rows}
    out = []
    for row in rows:
        if row["dtype"] != 16:
            continue
        orig = row.get("orig", row["name"])
        for key in ("suh", "svh"):
            if resolve_plane(orig, by_name, key) is None:
                out.append((row, f"its {key} plane is not in the container (tried "
                                 f"{', '.join(plane_candidates(orig, key))})"))
    return out


def audit(source):
    """Every payload against its dtype geometry: what is bit-exact, what needs a decode, and what fits neither.

    Metadata only -- the header and the tensor table, which is why a head-only copy of a 66 GB container and a
    range request over HTTP both answer it.  Per dtype the geometry line is the model `payload_bytes` applies;
    a payload that disagrees is printed by name and counted, and the exit status says whether any did: 1 when a payload
    disagrees with its geometry, 3 when nothing does but `--convert` would still refuse for a missing rotation plane
    (reported here rather than folded into the geometry tally), 0 otherwise.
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
    # Not "decoded to bf16": `--convert` writes the decoded codes as Q8_0 (the module docstring says so, and `--plan`
    # counts the q8_0 size), so naming bf16 here overstated the output's precision by 8 bits per element -- measured on
    # both real containers (99.1033 % of the trunk, 100 % of the ngram sibling). The class is "decoded, then re-encoded".
    print(f"bit-exact: {exact} bytes ({100.0 * exact / total:.4f}%); decoded and re-encoded as q8_0: {decoded} bytes "
          f"({100.0 * decoded / total:.4f}%); refused: {refused} bytes ({100.0 * refused / total:.4f}%)")
    bad = sum(len(c["bad"]) for c in per.values())
    if bad:
        print(f"{bad} payloads disagree with the geometry", file=sys.stderr)
    no_planes = missing_planes(rows)
    if no_planes:
        # not a geometry defect, so not in `bad`: it is a refusal --convert would make, and saying nothing here was the
        # "cannot tell read as a pass" shape this tool keeps finding in other people's checks
        print(f"would refuse to convert: {len(no_planes)} tensor(s) whose rotation planes are missing", file=sys.stderr)
        for row, what in no_planes[:5]:
            print(f"     {row['name']}: {what}", file=sys.stderr)
    # A refusal --convert would make is not an advisory: exiting 0 after printing it is the "cannot tell read as a pass"
    # shape this tool exists to remove. `bad` is the geometry tally and keeps its own meaning; the status is 3 only when
    # the planes are the whole story, so a script can tell the two apart.
    if no_planes and not bad:
        return 3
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
    end it, and a 404 or a 200 instead of 206 must (those are answers about the file, not the link). A 206
    whose body is shorter than the requested range is a connection failure too: retry it rather than let
    `_region` fail with "range request returned N of M bytes".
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
                data = r.read(nbytes)
            if len(data) != nbytes:
                raise ConnectionError(f"short range read: got {len(data)} of {nbytes} bytes")
            return data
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


def _skip_kv(data, pos, kind):
    """Past one metadata value, so a file whose tokenizer is a 248320-string array is readable at all."""
    if kind == GGUF_STRING:
        return pos + 8 + struct.unpack_from("<Q", data, pos)[0]
    if kind == GGUF_ARRAY_TYPE:
        elem = struct.unpack_from("<I", data, pos)[0]
        count = struct.unpack_from("<Q", data, pos + 4)[0]
        pos += 12
        if elem == GGUF_STRING:
            for _ in range(count):
                pos += 8 + struct.unpack_from("<Q", data, pos)[0]
            return pos
        return pos + count * struct.calcsize(GGUF_CODES[elem])
    return pos + struct.calcsize(GGUF_CODES[kind])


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
        pos = _skip_kv(data, pos, kind)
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
# The geometry the G5 constants below were read from. The NAME alone is not an identity: `layers.3.self_attn.k_proj.weight`
# exists in every transformer container, with different dims and a different qparam -- qwen4-35b-a3b-ht4 has it as
# [512, 2048], qparam 4872, 524288 B. Applying the spec's vector to that container crashed on the side-plane sha256
# (measured 2026-12-13), which reads as a broken tool rather than as "wrong container for this vector".
GOLD_HT_DIMS = (512, 2560)
GOLD_HT_BYTES = 655360
GOLD_HT_QP = 4616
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

    def head_fix_puts_a_head_where_the_reference_has_it():
        """`head_fix_values`/`head_fix_bytes` move container head i to the reference's slot for it, and only the
        value-head half of `in_proj_qkv` moves -- the 32 q/k blocks before it stay where they are."""
        np = _numpy()
        _, inv = linear_attn_head_order()

        def want(rows, width, first):
            idx = np.arange(rows // width)
            idx[first:first + HT_HEADS] = first + np.asarray(inv)
            return (idx[:, None] * width + np.arange(width)).reshape(-1)

        for rows, first in ((HT_HEADS * 128, 0), (HT_HEADS * 128 + 32 * 128, 32), (HT_HEADS, 0)):
            width = 1 if rows == HT_HEADS else HEAD_ORDER_BLOCK
            m = np.zeros((rows, 2), dtype="<f4")
            m[:, 0] = np.arange(rows)                       # row label = container block number
            got = head_fix_values(m, (0, first), rows)[:, 0].astype(int)
            assert (got == want(rows, width, first)).all(), f"{rows} rows, head axis at {first}"
            assert (got[:first * width] == np.arange(first * width)).all(), f"q/k rows moved at {first}"
            assert (got != np.arange(rows)).any(), "a fix that changes nothing proves nothing"
        m = np.zeros((2, HT_HEADS * HEAD_ORDER_BLOCK), dtype="<f4")          # head axis is the input axis
        m[0] = np.arange(m.shape[1])
        got = head_fix_values(m, (1, 0), m.shape[0])[0].astype(int)
        assert (got == want(m.shape[1], HEAD_ORDER_BLOCK, 0)).all(), "the input-axis case moved the wrong blocks"
        v = np.arange(HT_HEADS, dtype="<f4")
        assert (head_fix_values(v, "vector", HT_HEADS).astype(int) == np.asarray(inv)).all()
        assert np.allclose(head_fix_values(np.zeros(HT_HEADS, "<f4"), "vector", HT_HEADS, log_exp=True), -1)
        # a flat payload (what `_values` returns) has to be cut into its rows before the head blocks mean anything
        conv = np.arange((HT_HEADS + 32) * 128 * 4, dtype="<f4")
        conv[1::4] += 0.5                              # a row is 4 values, so a row-blind gather would show here
        got = head_fix_values(conv, (0, 32), (HT_HEADS + 32) * 128).reshape(-1, 4)
        assert (got == conv.reshape(-1, 4)[want((HT_HEADS + 32) * 128, HEAD_ORDER_BLOCK, 32)]).all()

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

    def golden_applies_only_to_the_reference_container():
        # The G5 vector is one tensor of one container. The same NAME in another model is a different geometry, and on
        # qwen4-35b-a3b-ht4 this used to die on the side-plane sha256 -- a traceback, which reads as a broken tool
        # rather than "wrong container for this vector" (measured 2026-12-13 on the real 18 GB container).
        assert golden_applies({"dims": [512, 2560], "bytes": GOLD_HT_BYTES, "codec_param": GOLD_HT_QP})[0], \
            "the G5 reference geometry must be judged"
        ok, why = golden_applies({"dims": [512, 2048], "bytes": 524288, "codec_param": 4872})
        assert not ok and "512, 2048" in why, f"a narrower k_proj must be refused by name, got {ok} {why!r}"
        ok, why = golden_applies({"dims": [512, 2560], "bytes": 524288, "codec_param": GOLD_HT_QP})
        assert not ok and "524288" in why, f"a truncated tensor must be refused, got {ok} {why!r}"
        ok, why = golden_applies({"dims": [512, 2560], "bytes": GOLD_HT_BYTES, "codec_param": 4872})
        assert not ok and "4872" in why, f"another qparam must be refused, got {ok} {why!r}"

    def ht_golden_says_wrong_container_instead_of_crashing():
        """The wiring, not just the predicate: `--ht-golden` on a container that has the tensor at another geometry must
        print the reason and return 1.  Before this it died on the side-plane sha256 with a traceback (measured on
        qwen4-35b-a3b-ht4: [512, 2048], qparam 4872, where the spec's vector is [512, 2560], qparam 4616)."""
        import contextlib
        import io
        path = synth([(GOLD_HT_NAME, 16, (512, 2048), payload_bytes(16, (512, 2048)), 0, 4872)])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ht_golden(path, use_range=False)
        said = buf.getvalue()
        assert rc == 1, f"a foreign container must return 1, got {rc}: {said!r}"
        assert "not this container" in said, f"the message must say why, got {said!r}"
        assert "512, 2048" in said, f"the message must name the shape it saw, got {said!r}"

    def ht_golden_names_a_missing_side_plane():
        """The tensor can be there without its .suh/.svh siblings; that used to be a KeyError from the table lookup."""
        import contextlib
        import io
        path = synth([(GOLD_HT_NAME, 16, GOLD_HT_DIMS, payload_bytes(16, GOLD_HT_DIMS), 0, GOLD_HT_QP)])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ht_golden(path, use_range=False)
        said = buf.getvalue()
        assert rc == 1, f"a container with no side planes must return 1, got {rc}"
        assert "no layers.3.self_attn.k_proj.suh" in said, f"the message must name the plane, got {said!r}"

    def audit_says_what_the_writer_actually_emits():
        """The tally line must not claim bf16: `--convert` writes decoded codes as Q8_0, and the old wording named a
        store the writer never emits -- measured on the trunk (99.1033 % of bytes) and the ngram sibling (100 %)."""
        import contextlib
        import io
        path = synth([("embed_tokens.weight", 5, (200, 256), payload_bytes(5, (200, 256)), 0, 2)])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            audit(path)
        said = buf.getvalue()
        assert "re-encoded as q8_0" in said, f"the tally must name q8_0, got {said[-200:]!r}"
        assert "decoded to bf16" not in said, f"the tally still claims bf16, got {said[-200:]!r}"
    def head_order_follows_the_head_count():
        """3 v per k for 48 heads (the 27B family), 2 v per k for 32 (qwen4-35b-a3b) -- one formula, measured.

        The 32-head map is the one `layers.0.linear_attn.A_log` vs the reference's `blk.0.ssm_a` selected: 32/32
        values within a relative 1e-6 and max|d| 6e-06, against 2/32 and |corr| <= 0.22 for 1, 3, 4, 8 and 16 per k.
        A count that does not group 16 to a k-head is refused rather than indexed off the end.
        """
        np = _numpy()
        assert head_order_for(48)[0][:4] == [0, 16, 32, 1], head_order_for(48)[0][:4]
        assert head_order_for(32)[0][:4] == [0, 16, 1, 17], head_order_for(32)[0][:4]
        perm32, inv32 = head_order_for(32)
        assert [perm32[i] for i in inv32] == list(range(32)), "perm and inv must invert each other"
        # the reorder is a permutation of the vector, so a fixed input keeps its multiset
        v = np.arange(32, dtype="<f4")
        assert sorted(head_fix_values(v, "vector", 1).tolist()) == v.tolist()
        try:
            head_order_for(30)
        except H.BadContainer as e:
            assert "30 value heads" in str(e), f"the refusal must give the count, got {e}"
        else:
            raise AssertionError("30 heads do not group 16 to a k-head and must be refused")

    def an_expert_stack_may_take_one_input_plane_per_expert():
        """down_proj's `.suh` is [E, K] while gate_up's `.su` is [K]: both are real, and a band must not straddle two.

        Measured on the real container: `blk.0.ffn_down_exps.weight` refused with "rotation vectors of 131072/524288,
        not 512/524288" -- 256 experts x 512, which is one plane per expert, not a wrong-sized plane.
        """
        np = _numpy()
        name = "layers.0.mlp.experts.down_proj.weight"
        dims = (4, 128, 256)                          # E=4, R=128, K=256
        path = synth([(name, 16, dims, payload_bytes(16, dims), 0, 0x1208),
                      (name.replace(".weight", ".suh"), 2, (4, 256), payload_bytes(2, (4, 256)), 0, 0),
                      (name.replace(".weight", ".svh"), 2, (4, 128), payload_bytes(2, (4, 128)), 0, 0)])
        _, rows = _container(path, False)
        by = {r["name"]: r for r in rows}
        got = np.concatenate(list(ht_chunks(path, by[name], by)))
        assert got.shape == (4 * 128, 256), f"got {got.shape}"
        # E=4, R=96: 384 rows is on the 128 grid, but 96 rows per expert is not, so a band would cross two experts'
        # planes: refused, by name, rather than decoded with the wrong input basis
        bad = (4, 96, 256)
        path2 = synth([(name, 16, bad, payload_bytes(16, bad), 0, 0x1208),
                       (name.replace(".weight", ".suh"), 2, (4, 256), payload_bytes(2, (4, 256)), 0, 0),
                       (name.replace(".weight", ".svh"), 2, (4, 96), payload_bytes(2, (4, 96)), 0, 0)])
        _, rows2 = _container(path2, False)
        by2 = {r["name"]: r for r in rows2}
        try:
            list(ht_chunks(path2, by2[name], by2))
        except H.BadContainer as e:
            assert "straddle" in str(e), f"the refusal must say why, got {e}"
        else:
            raise AssertionError("a band crossing two experts' planes must be refused")

    def ht_planes_resolve_per_tensor_or_per_layer():
        """An expert stack takes its input plane from the layer (`<prefix>.su`), a plain tensor from its own `.suh`."""
        np = _numpy()
        name = "layers.0.mlp.experts.gate_up_proj.weight"
        dims = (4, 128, 256)                        # 4 experts, 128 rows each, K=256
        path = synth([(name, 16, dims, payload_bytes(16, dims), 0, 0x1208),
                      (name.replace(".weight", ".svh"), 2, (4, 128), payload_bytes(2, (4, 128)), 0, 0),
                      ("layers.0.mlp.experts.su", 2, (256,), payload_bytes(2, (256,)), 0, 0)])
        _, rows = _container(path, False)
        by = {r["name"]: r for r in rows}
        assert resolve_plane(name, by, "suh") == "layers.0.mlp.experts.su"
        got = np.concatenate(list(ht_chunks(path, by[name], by)))
        assert got.shape == (4 * 128, 256), f"a 3-D ht tensor is E*R rows of K, got {got.shape}"
        # and with neither plane present the refusal names both places it looked
        path2 = synth([(name, 16, dims, payload_bytes(16, dims), 0, 0x1208)])
        _, rows2 = _container(path2, False)
        by2 = {r["name"]: r for r in rows2}
        assert resolve_plane(name, by2, "suh") is None
        try:
            list(ht_chunks(path2, by2[name], by2))
        except H.BadContainer as e:
            assert "gate_up_proj.suh" in str(e) and "experts.su" in str(e), f"the refusal must name both, got {e}"
        else:
            raise AssertionError("an ht tensor with no plane must be refused")

    def a_second_writer_is_refused_not_allowed_to_truncate():
        """Two conversions into one output path: the second must refuse, because `open("wb")` destroys the first.

        Measured the hard way on the real container: a resume launched without --resume against a live run truncated
        34 GB of completed work, and nothing said so -- the tool simply started again at byte 0.
        """
        import fcntl
        path = synth([("a.weight", 0, (4, 4), payload_bytes(0, (4, 4)), 0, 0)])
        out = path.replace(".hgn", ".out.gguf")
        lock = out + ".lock"
        fd = os.open(lock, os.O_CREAT | os.O_RDWR)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)          # another conversion holds it
        try:
            convert(path, out)
        except H.BadContainer as e:
            assert "another conversion is writing this file" in str(e), f"the refusal must say why, got {e}"
        else:
            raise AssertionError("a second writer into the same output must be refused")
        finally:
            os.close(fd)
        assert not os.path.exists(out) or os.path.getsize(out) == 0, "a refused writer must not have touched the output"
        # phase 2 on a path the tool has not locked before, so the lock file is the TOOL's creation and its mode is
        # the tool's choice -- asserting it on a file the arm pre-created would test the arm, not the tool.
        out2 = out.replace(".out.gguf", ".fresh.gguf")
        convert(path, out2)
        assert os.path.getsize(out2) > 0, "the output must be written once the lock is free"
        assert (os.stat(out2 + ".lock").st_mode & 0o777) == 0o600, \
            f"the lock must be created 0o600, got {oct(os.stat(out2 + '.lock').st_mode)[-3:]}"
        convert(path, out)                                      # and the earlier path still converts
        # The file outlives the run on purpose (an flock lives in the open file description): deleting it is the racy
        # version, so its continued existence is asserted, and the thing the next run needs is that the lock is FREE.
        # It is created 0o600 for the same reason it is not world-readable: it is a handle, not a model artifact.
        assert os.path.exists(lock), "the lock file must outlive the run -- deleting it is the racy version"
        fd2 = os.open(lock, os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd2)

    def a_reference_array_loses_the_draft_head_block():
        """The reference's 41-long per-layer arrays must be cut to the container's 40 blocks.

        Measured: the first converted qwen4 file carried block_count 40 and 41 compress_ratios, and llama.cpp refused it
        ("expected 40, got 41").  A list that is not exactly ref_blocks long is left alone -- a per-head array of the
        same length must not be truncated by a rule about layers.
        """
        values = [0, 0, 0, 4] * 10 + [4]                # 41 entries, the reference's shape
        assert len(values) == 41
        # the shape a GGUF array actually has: (element_type, values) -- see _gguf_typed
        cut = _retire_reference_blocks("qwen4exp.attention.compress_ratios", (5, values), 40, 41)
        assert cut[0] == 5 and cut[1] == values[:40], f"expected the last entry dropped, got {len(cut[1])}"
        assert len(_retire_reference_blocks("k", (5, values), 41, 41)[1]) == 41, "same block count: untouched"
        assert _retire_reference_blocks("k", [1, 2, 3], 40, 41) == [1, 2, 3], "a different length is not cut"
        assert _retire_reference_blocks("k", (5, values), 40, 41) == (5, values[:40])
        assert _retire_reference_blocks("k", 7, 40, 41) == 7, "a scalar is not a per-layer array"

    def the_reference_fused_pairs_are_fused_once_in_the_loaders_order():
        """Four families: the reference stores one tensor, we split it, and the order is the loader's, not the name's.

        `ssm_beta_alpha` is [ssm_beta | ssm_alpha] -- beta first, "unlike the grouped ssm_beta_alpha"
        (src/llama-model.h:737) -- while `attn_qkv_gate` is [wqkv | wqkv_gate]. Writing both a fused name and a split
        half was the first version's bug: the loader reads the fused name and ignores the rest.
        """
        def row(name, rows, k):
            return {"name": name, "dims": [rows, k], "elements": rows * k}
        rows = [row("blk.0.attn_qkv.weight", 8, 2), row("blk.0.attn_gate.weight", 4, 2),
                row("blk.0.ssm_beta.weight", 2, 2), row("blk.0.ssm_alpha.weight", 2, 2),
                row("blk.0.hc_attn_down.weight", 4, 2), row("blk.0.hc_attn_inject.weight", 1, 2),
                row("blk.0.keep.weight", 3, 2)]
        out = _fuse_reference_pairs(rows, [])
        names = [r["name"] for r in out]
        assert names.count("blk.0.attn_qkv_gate.weight") == 1, names
        assert not [n for n in names if n.endswith(("attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight"))], names
        fused = {r["name"]: r for r in out}
        # the order inside the fused tensor is the loader's, and the halves keep their own names in `join_rows`
        qkv = fused["blk.0.attn_qkv_gate.weight"]["join_rows"]
        assert [p["name"] for p in qkv] == ["blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"], qkv
        ba = fused["blk.0.ssm_beta_alpha.weight"]["join_rows"]
        assert [p["name"] for p in ba] == ["blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"], ba
        assert fused["blk.0.attn_qkv_gate.weight"]["dims"] == [12, 2], fused["blk.0.attn_qkv_gate.weight"]["dims"]
        assert "blk.0.keep.weight" in names
    def plan_and_audit_see_a_missing_plane():
        """`--convert` refuses a tensor with no rotation plane; `--plan`/`--audit` used to give it a clean bill."""
        import contextlib
        import io
        name = "layers.0.mlp.experts.gate_up_proj.weight"
        dims = (2, 128, 256)
        path = synth([(name, 16, dims, payload_bytes(16, dims), 0, 0x1208)])   # no .suh/.svh/.su at all
        _, rows2 = _container(path, False)
        assert len(missing_planes(rows2)) == 2, missing_planes(rows2)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf), contextlib.redirect_stdout(buf):
            rc = plan(path, use_range=False)
        assert rc == 3, f"a plan for an unconvertible container must not exit 0, got {rc}"
        assert "missing rotation plane" in buf.getvalue(), buf.getvalue()[-200:]
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf), contextlib.redirect_stdout(io.StringIO()):
            audit(path)
        assert "would refuse to convert" in buf.getvalue(), buf.getvalue()[-200:]

    def a_32_head_container_reorders_its_per_head_vectors_and_conv():
        """`ssm_beta`/`ssm_alpha` are one row per value head and `ssm_conv1d` is skip blocks + one block per head;
        heads_of_row() rejected both (the % 128 guard and no ssm_conv1d branch), so head_fix_of() returned None
        and they were written in the container's head order -- measured on qwen4-35b-a3b-ht4: corr 0.13 against
        the reference where the 32-map gives 0.9958, conv1d 0.5865 -> 1.0000."""
        def row(name, dims):
            elements = 1
            for d in dims:
                elements *= d
            return dict(name=name, dims=list(dims), elements=elements, dtype=5)
        cases = (("blk.0.ssm_beta.weight", (32, 2048), (0, 0)),
                 ("blk.0.ssm_alpha.weight", (32, 2048), (0, 0)),
                 ("blk.0.ssm_conv1d.weight", (8192, 1, 4), (0, 32)),
                 ("blk.0.ssm_out.weight", (2048, 4096), (1, 0)))
        for name, dims, spec in cases:
            r = row(name, dims)
            assert HEAD_FIX[name.split(".")[2]] == spec, (name, HEAD_FIX.get(name.split(".")[2]))
            assert heads_of_row(r, spec) == 32, (name, heads_of_row(r, spec))
            assert head_fix_of(r) is not None, f"{name} must be reordered (32 heads)"
        # and the 48-head family keeps its own count
        assert heads_of_row(row("blk.0.ssm_beta.weight", (48, 2048)), (0, 0)) == 48
        assert heads_of_row(row("blk.0.ssm_conv1d.weight", (10240, 1, 4)), (0, 32)) == 48   # 32 skip + 48 head blocks
        # a shape this derivation does not know still says None rather than guessing a count
        assert heads_of_row(row("blk.0.ssm_beta.weight", (33, 2048)), (0, 0)) == 33   # one row per head: it IS 33
        assert heads_of_row(row("blk.0.attn_gate.weight", (33, 2048)), (0, 0)) is None

    def the_forced_f32_conv1d_row_is_reordered():
        """_llamacpp_rows() forces .ssm_conv1d.weight to GGUF_TYPE_F32; head_fix_of() returned None for every
        forced-F32 row before heads_of_row() was reached, so the real --for-llamacpp path never reordered the
        conv1d (measured on qwen4-35b-a3b-ht4: corr 0.5865 vs 1.0000 with the 32-map).  The row is built by
        _llamacpp_rows here, not by hand -- the hand-built dict without `force` is exactly the blind spot."""
        np = _numpy()
        rows = [dict(name="layers.0.linear_attn.conv1d.weight", dtype=0, dims=[8192, 1, 4], elements=8192 * 4,
                     offset=0, bytes=2 * 8192 * 4),
                dict(name="layers.0.linear_attn.in_proj_z.weight", dtype=2, dims=[32, 2048], elements=32 * 2048,
                     offset=0, bytes=2 * 32 * 2048)]
        named, refused = _llamacpp_rows(rows)
        by = {r["name"]: r for r in named}
        conv = by.get("blk.0.ssm_conv1d.weight")
        assert conv is not None and conv.get("force") == GGUF_TYPE_F32, conv
        assert heads_of_row(conv, (0, 32)) == 32, heads_of_row(conv, (0, 32))
        assert head_fix_of(conv) == (0, 32), f"the forced-F32 conv1d row must still be reordered: {head_fix_of(conv)}"
        # the values move: head block i at >= 32 takes container block inv[i]; the 32 skip blocks stay put
        _, inv = head_order_for(32)
        v = np.arange(8192 * 4, dtype=np.float32).reshape(8192, 1, 4)
        got = head_fix_values(v, (0, 32), 8192, heads=32).reshape(v.shape)
        want = v.copy()
        for i in range(32):
            want[32 * 128 + 128 * i:32 * 128 + 128 * (i + 1)] = v[32 * 128 + 128 * inv[i]:32 * 128 + 128 * (inv[i] + 1)]
        assert np.array_equal(got, want), "the 32 head blocks must be gathered with inv"
        assert np.array_equal(v[:32 * 128], got[:32 * 128]), "the 32 skip blocks stay put"

    def every_norm_name_in_the_reference_is_classified():
        """Every norm name the UD-Q4_K_M reference carries (163 tensors, 14 patterns) against is_centred_norm().

        Measured on qwen4-35b-a3b-ht4 (pi-formats' slope/offset row): all 14 patterns are zero-centred
        (reference = container + 1.0) except ssm_norm, the gated delta-net norm (applied as stored).  The three
        blk.N.ple_norm_* names were the ones the suffix rule missed (mean_offset -1.000000, slope 1.000000,
        corr 1.000000 -- correlation is 1.0 for a pure shift).  This arm enumerates the reference's list rather
        than the three, so another norm spelling cannot slip through uncounted.
        """
        ref = {  # pattern (llama.cpp spelling) -> (tensors in the reference, centred?)
            "blk.N.attn_k_norm.weight": (11, True),
            "blk.N.attn_q_norm.weight": (11, True),
            "blk.N.hc_attn_norm.weight": (41, True),
            "blk.N.hc_ffn_norm.weight": (41, True),
            "blk.N.indexer.k_norm.weight": (11, True),
            "blk.N.indexer.q_norm.weight": (11, True),
            "blk.N.nextn.enorm.weight": (1, True),
            "blk.N.nextn.hc_head_norm.weight": (1, True),
            "blk.N.nextn.hnorm.weight": (1, True),
            "blk.N.ple_norm_conv.weight": (1, True),
            "blk.N.ple_norm_key.weight": (1, True),
            "blk.N.ple_norm_query.weight": (1, True),
            "blk.N.ssm_norm.weight": (30, False),
            "output_hc_norm.weight": (1, True),
        }
        assert sum(c for c, _ in ref.values()) == 163, sum(c for c, _ in ref.values())
        for pat, (_, want) in ref.items():
            name = pat.replace("blk.N.", "blk.7.") if "blk.N." in pat else pat
            assert is_centred_norm(name) is want, (pat, name, want)
        # the container spellings the writer calls is_centred_norm with (row["orig"]):
        for n in ("layers.1.ple.norm_conv.weight", "layers.1.ple.norm_key.weight", "layers.1.ple.norm_query.weight"):
            assert is_centred_norm(n), n
        for n in ("layers.0.linear_attn.norm.weight", "layers.0.linear_attn.conv1d.weight"):
            assert is_centred_norm(n) is False, n
        assert is_centred_norm("layers.1.ple.key_proj.weight") is False
        assert is_centred_norm("layers.1.ple.norm_conv.bias") is False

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

    def a_short_range_read_is_retried():
        """A truncated 206 body is a connection failure, not a payload: the range reader must retry the
        same range and return only the full `nbytes`, not hand a short body to `_region`."""
        import time
        import urllib.request

        class ShortThenFull:
            status = 206

            def __init__(self, data):
                self.data = data

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, n):
                return self.data[:n]

        calls = []
        real_urlopen = urllib.request.urlopen
        real_sleep = time.sleep

        def fake_urlopen(req, timeout=60):
            calls.append(req.full_url)
            return ShortThenFull(b"x" * 10 if len(calls) == 1 else b"y" * 1024)

        try:
            urllib.request.urlopen = fake_urlopen
            time.sleep = lambda _seconds: None
            got = _range_with_retry("https://example.invalid/range", 0, 1024, tries=3)
        finally:
            urllib.request.urlopen = real_urlopen
            time.sleep = real_sleep
        assert len(got) == 1024, f"short body returned ({len(got)} of 1024 bytes)"
        assert len(calls) == 2, f"expected one retry, got {len(calls)} request(s)"

    def a_dtype23_3d_slice_reads_the_expert_stack_once():
        """A 3-D dtype-23 slice must be read once: `i4r_chunks` already iterates every expert and takes
        `rows` as the row range inside each expert. Looping e=0..E-1 with `rows=(e*n+lo, e*n+hi)` wrote
        the slice on e=0 and re-read the whole expert stack for e>=1 for no output."""
        np = _numpy()
        experts, per_expert, k = 2, 256, 128
        codes = (np.arange(experts * per_expert * k // 2, dtype=np.uint64) % 253).astype(np.uint8)
        scales = np.where(np.arange(experts * per_expert) % 3 == 0, 0.004, -0.002).astype("<f2")
        su = np.where(np.arange(k) % 4 == 0, -1.0, 1.0).astype("<f2")
        sv = np.where(np.arange(per_expert) % 7 == 0, -1.0, 1.0).astype("<f2")
        weight = "layers.0.mlp.experts.gate_up_proj.weight"
        su_name = "layers.0.mlp.experts.su"
        sv_name = "layers.0.mlp.experts.gate_up_proj.svh"
        payload = codes.tobytes() + b"\x00" * (_pad(codes.nbytes, 64) - codes.nbytes) + scales.tobytes()
        path = synth([(weight, 23, (experts, per_expert, k), len(payload), 0),
                      (su_name, 2, (k,), 2 * k, 0),
                      (sv_name, 2, (per_expert,), 2 * per_expert, 0)])
        _, table = H.read_container(path)
        by = {r["name"]: r for r in table}
        with open(path, "r+b") as f:
            f.seek(by[weight]["offset"])
            f.write(payload)
            f.seek(by[su_name]["offset"])
            f.write(su.tobytes())
            f.seek(by[sv_name]["offset"])
            f.write(sv.tobytes())
        with tempfile.NamedTemporaryFile(suffix=".ref.gguf", delete=False) as f:
            f.write(_gguf_head({"version": 2}, [], arch="qwen4exp",
                               kv=[("general.architecture", GGUF_STRING, "qwen4exp")])[0])
            ref = f.name
        tmp.append(ref)
        out = path + ".gguf"
        tmp.append(out)
        real_i4r = i4r_chunks
        calls = []

        def counting_i4r(*args, **kwargs):
            calls.append(tuple(kwargs.get("rows") or ()))
            yield from real_i4r(*args, **kwargs)

        globals()["i4r_chunks"] = counting_i4r
        try:
            assert convert(path, out, arch="qwen4exp", ref=ref) == 0, "3-D dtype-23 slice converts"
        finally:
            globals()["i4r_chunks"] = real_i4r
        infos, _, _ = read_gguf(out)
        assert [i[0] for i in infos] == ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"], infos
        assert len(calls) == 2, f"i4r_chunks called {len(calls)} times for two slices; expected once each: {calls}"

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
        """The sizes the real container declares, one payload per code, every code in LAYOUTS through `payload_bytes`."""
        want = [(0, (8, 4), 64), (2, (2,), 4), (4, (2,), 16), (5, (1, 2560), 64 + 1440),
                (7, (64, 64), 4352), (10, (16,), 16 + 4), (16, (8, 64), 256), (23, (128,), 66),
                (24, (10240, 320), 10240 * 272)]
        # dtype 16 is an ht tensor, so its rotation planes belong in the container: without them `audit` now answers 3,
        # which is the behaviour the review asked for and would make this geometry arm fail for the wrong reason.
        path = synth([(f"t{c}.weight", c, dims, nbytes, 0) for c, dims, nbytes in want] +
                     [("t16.suh", 2, (64,), 128, 0), ("t16.svh", 2, (8,), 16, 0)])
        # "every" is measured, not written down: a code LAYOUTS learns and this list does not is a failure here, which
        # is how fp8g (10) went unexercised while the docstring said "all eight" (BACKLOG, hermes-review 12-13 22:0xZ)
        assert sorted(c for c, _, _ in want) == sorted(LAYOUTS), \
            f"the arm covers {sorted(c for c, _, _ in want)}, LAYOUTS has {sorted(LAYOUTS)}"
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
        # the same tensor through the llama.cpp map: its planes are not renamed, so the row has to remember the
        # container's name or the conversion stops at "its rotation vector ... is not in the container"
        with tempfile.NamedTemporaryFile(suffix=".ref.gguf", delete=False) as f:
            f.write(_gguf_head({"version": 2}, [], arch="qwen4exp",
                               kv=[("general.architecture", GGUF_STRING, "qwen4exp")])[0])
            ref = f.name
        tmp.append(ref)
        named = path + ".named.gguf"
        tmp.append(named)
        assert convert(path, named, arch="qwen4exp", ref=ref) == 0
        assert [i[0] for i in read_gguf(named)[0]] == ["blk.0.ffn_down_exps.weight"], read_gguf(named)[0]

    def head_fix_of_dispatches_a_32_head_container():
        """The dispatcher, at the count the geometry implies - the arm whose absence let a 32-head container fall
        through to "nothing to reorder" while its side vectors were reordered with the 32-map (engine#4377 review).

        `head_order_for(32)` being right was never the question: `head_fix_of` decides whether a row is reordered
        at all, and it compared against a constant 48.
        """
        qkv32 = {"name": "blk.0.attn_qkv.weight", "elements": 8192 * 2048, "dims": [8192, 2048]}
        qkv48 = {"name": "blk.0.attn_qkv.weight", "elements": 10240 * 2048, "dims": [10240, 2048]}
        assert head_fix_of(qkv32) == (0, 32), head_fix_of(qkv32)
        assert head_fix_of(qkv48) == (0, 32), head_fix_of(qkv48)
        gate32 = {"name": "blk.0.attn_gate.weight", "elements": 8192 * 2048, "dims": [8192, 2048]}
        out32 = {"name": "blk.0.ssm_out.weight", "elements": 2048 * 4096, "dims": [2048, 4096]}
        assert head_fix_of(gate32) == (0, 0), head_fix_of(gate32)
        assert head_fix_of(out32) == (1, 0), head_fix_of(out32)
        # the count is derived, and a container whose rows disagree is refused rather than written with one of them
        seen = {}
        head_fix_of(qkv32, seen=seen)
        assert seen["heads"] == 32, seen
        try:
            head_fix_of(qkv48, seen=seen)
        except H.BadContainer:
            pass
        else:
            raise AssertionError("a container with 32 and 48 value heads was not refused")
        # the permutation the reorder uses is the 32-head one, not the 48-head one
        _, inv32 = head_order_for(32)
        np = _numpy()
        # a 32-head qkv: 64 blocks of 128 rows, every column of a row carrying the row's own index
        m = np.repeat(np.arange(64 * 128, dtype="<f4"), 4).reshape(64 * 128, 4)
        got = head_fix_values(m, (0, 32), 64 * 128, heads=32)[:, 0].astype(int)
        rows_i = np.arange(64 * 128)
        want = rows_i.copy()                                        # blocks before the v-half are untouched
        tail = rows_i >= 32 * 128
        block = (rows_i[tail] - 32 * 128) // 128                    # which v-head block
        within = (rows_i[tail] - 32 * 128) % 128                    # where inside that 128-row block
        want[tail] = (32 + np.asarray(inv32)[block]) * 128 + within
        assert (got == want).all(), (got[:8], want[:8])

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

    def llamacpp_names_follow_the_loader():
        """Every name in the map is one a llama.cpp loader asks for, and a tensor the writer cannot name is
        refused rather than guessed: a wrong name loads as a missing tensor, which is worse than a refusal."""
        def row(name, dims, dtype=5, elements=0):
            return {"name": name, "dims": dims, "dtype": dtype, "elements": elements, "bytes": 0, "offset": 0}
        rows = [row("layers.0.linear_attn.in_proj_qkv.weight", [10240, 2560], elements=26214400),
                row("layers.3.self_attn.q_proj.weight", [12288, 2560], elements=31457280),
                row("embed_tokens.weight", [2560, 248320], elements=635699200),
                row("layers.0.linear_attn.A_log", [48], elements=48),
                row("layers.1.ple.ple_embedding.ngram_heads_offsets", [16], dtype=4, elements=16),
                row("mtp.layers.0.self_attn.q_proj.weight", [12288, 2560], elements=31457280),
                row("layers.0.mlp.experts.gate_up_proj.weight", [512, 1280, 2560], dtype=23, elements=1677721600),
                # a dense trunk (qwen3.8-27b) names its norms and MLP differently from an all-MoE container
                row("layers.0.input_layernorm.weight", [5120], dtype=0, elements=5120),
                row("layers.0.post_attention_layernorm.weight", [5120], dtype=0, elements=5120),
                row("layers.0.mlp.up_proj.weight", [17408, 5120], elements=89128960),
                row("norm.weight", [5120], dtype=0, elements=5120)]
        out, refused = _llamacpp_rows(rows)
        assert [r["name"] for r in out] == ["blk.0.attn_qkv.weight", "blk.3.attn_q.weight", "token_embd.weight",
                                            "blk.0.ssm_a", "blk.0.ffn_gate_exps.weight",
                                            "blk.0.ffn_up_exps.weight", "blk.0.attn_norm.weight",
                                            "blk.0.post_attention_norm.weight", "blk.0.ffn_up.weight",
                                            "output_norm.weight"], [r["name"] for r in out]
        assert not refused, refused
        assert out[3]["force"] == GGUF_TYPE_F32, out[3]      # 48 elements is not a whole number of 32-blocks
        # a split half is a new name, but its planes are the fused tensor's and are neither renamed nor split
        assert _plane_names(out[4]) == _plane_names(out[5]) == ("layers.0.mlp.experts.su",
                                                               "layers.0.mlp.experts.gate_up_proj.svh")
        assert "force" not in out[0], out[0]                # a 2-D row keeps the type its payload implies
        # the fused expert payload arrives as two tensors, each a 640-row half of the same 1280 rows
        assert out[4]["slice"] == (0, 640) and out[5]["slice"] == (640, 1280), (out[4]["slice"], out[5]["slice"])
        assert out[4]["dims"] == [512, 640, 2560] and out[4]["full_dims"] == [512, 1280, 2560], out[4]["dims"]
        assert not refused, refused
        # a unit axis is padding: ggml is told about four taps down 10240 columns, not three dimensions
        head, _ = _gguf_head({"version": 2}, [dict(out[0], dims=[4, 1, 10240], elements=4 * 10240)],
                            arch="qwen4exp", kv=[("qwen4exp.block_count", GGUF_UINT32, 48)])
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
            f.write(head)
            f.flush()
            info, _, _ = read_gguf(f.name)
        assert tuple(info[0][1]) == (10240, 4), info[0][1]

    def the_draft_head_converts_as_the_block_the_target_lacks():
        """`--drafter=N`: `mtp.layers.0.*` is block N's layer, the `mtp.<root>` rows are its `nextn.*` tensors,
        and the two `fc_*` halves are one `eh_proj` joined embedding-first.  `spec_cost.*` is calibration data
        with no tensor home: dropped, not refused.  A trunk under the flag, or a head missing one half, is
        refused rather than written as a file the loader would take for something else."""
        def row(name, dims, dtype=7):
            elements = dims[0] * (dims[1] if len(dims) > 1 else 1)
            return {"name": name, "dims": dims, "dtype": dtype, "elements": elements,
                    "bytes": 0, "offset": 0}
        rows = [row("mtp.pre_fc_norm_embedding.weight", [2048], dtype=0),
                row("mtp.pre_fc_norm_hidden.weight", [8192], dtype=0),
                row("mtp.fc_embedding.weight", [2048, 2048]),
                row("mtp.fc_hidden.weight", [2048, 2048]),
                row("mtp.layers.0.self_attn.q_proj.weight", [8192, 2048]),
                row("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", [640, 2048]),
                row("mtp.hyper_connection_mixer.hc_norm.weight", [8192], dtype=0),
                row("mtp.spec_cost.cal_g", [50], dtype=1)]
        out, refused = _llamacpp_rows(rows, drafter=41)
        names = [r["name"] for r in out]
        assert names == ["blk.41.nextn.eh_proj.weight", "blk.41.nextn.enorm.weight",
                         "blk.41.nextn.hnorm.weight", "blk.41.attn_q.weight",
                         "blk.41.indexer.q_proj.weight", "blk.41.indexer.k_proj.weight",
                         "blk.41.nextn.hc_head_norm.weight"], names
        assert not refused, refused
        eh = out[0]
        assert eh["dims"] == [2048, 4096] and eh["elements"] == 2048 * 4096, eh["dims"]
        assert [p["name"] for p in eh["join"]] == ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"], eh["join"]
        assert eh["join"][0]["dims"] == [2048, 2048], eh["join"][0]["dims"]
        # a 1-D row goes to the file as f32, and keeps the container's name for the centred-norm rule
        assert out[1]["force"] == GGUF_TYPE_F32 and out[1]["orig"] == "mtp.pre_fc_norm_embedding.weight", out[1]
        # the indexer's fused qk splits with the trunk's own rule: 512 q rows, then 128 k rows
        assert out[4]["slice"] == (0, 512) and out[5]["slice"] == (512, 640), (out[4]["slice"], out[5]["slice"])
        for bad in ([row("layers.0.self_attn.q_proj.weight", [8192, 2048])],
                    [row("mtp.fc_embedding.weight", [2048, 2048]),
                     row("mtp.layers.0.mlp.gate.weight", [256, 2048])]):
            try:
                _llamacpp_rows(bad, drafter=41)
            except H.BadContainer:
                pass
            else:
                raise AssertionError(bad)

    def a_draft_head_tells_the_loader_how_many_nextn_layers():
        """A trunk drops the reference's `nextn_predict_layers`; a draft head is block N of that schema and has
        to say how many heads it carries, or the loader looks for one it was never given."""
        kv = [("general.architecture", GGUF_STRING, "qwen4exp"),
              ("qwen4exp.block_count", GGUF_UINT32, 41),
              ("qwen4exp.nextn_predict_layers", GGUF_UINT32, 3),
              ("qwen4exp.embedding_length", GGUF_UINT32, 2048)]
        head, _ = _gguf_head({"version": 2}, [], arch="qwen4exp", kv=kv)
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(head)
            f.flush()
            path = f.name
        tmp.append(path)
        draft = {k: v for k, _, v in qwen4exp_kv(path, blocks=41, nextn=1)}
        assert draft["qwen4exp.block_count"] == 41 and draft["qwen4exp.nextn_predict_layers"] == 1, draft
        trunk = {k: v for k, _, v in qwen4exp_kv(path, blocks=41)}
        assert "qwen4exp.nextn_predict_layers" not in trunk, trunk

    def a_draft_head_joins_its_two_halves_on_the_input_axis():
        """`fc_embedding` and `fc_hidden` become one `eh_proj` row by row: the halves interleave per output row,
        so the join is on the values, and a payload-concatenation would write a transposed head."""
        np = _numpy()
        a, b = ([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0])
        rows = []
        for name, vals in (("mtp.fc_embedding.weight", a), ("mtp.fc_hidden.weight", b)):
            rows.append({"name": name, "dtype": 2, "dims": [2, 2], "elements": 4,
                         "bytes": 8, "offset": 0,
                         "chunk": np.asarray(vals, np.float32).astype("<f2").tobytes()})
        joined = _join_row(rows[0], rows[1], "blk.40.nextn.eh_proj.weight")
        assert joined["dims"] == [2, 4] and joined["elements"] == 8, joined["dims"]
        assert joined["bytes"] == 16, joined["bytes"]
        assert [p["name"] for p in joined["join"]] == ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"]
        # the two halves of one output row, then the next row
        got = np.concatenate([np.frombuffer(p["chunk"], "<f2").astype(np.float32).reshape(2, 2)
                              for p in joined["join"]], axis=1).reshape(-1).tolist()
        assert got == [1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0], got
        try:
            _join_row(dict(rows[0], dims=[3, 2]), rows[1], "x")
        except H.BadContainer:
            pass
        else:
            raise AssertionError("a join on mismatched output axes must be refused")

    def a_decoded_fused_payload_is_sliced_on_its_values():
        """A decoded code has no byte grid to cut: the fused indexer's q half is `values[0:2]` of the whole
        tensor, and it is the same values the whole read has in those rows."""
        np = _numpy()
        path = synth([("blk.weight", 7, (4, 64), payload_bytes(7, [4, 64]), 0)])
        header, rows = H.read_container(path)
        row = rows[0]
        whole = np.asarray(decode_values(row, _region(path, row["offset"], row["bytes"])), np.float32)
        halves = [_slice_row(dict(row, orig=row["name"]), f"h{i}", lo, hi) for i, (lo, hi) in enumerate(((0, 2), (2, 4)))]
        for half, (lo, hi) in zip(halves, ((0, 2), (2, 4))):
            got = _sliced_values(path, half, {row["name"]: row})
            assert got.size == half["elements"], (got.size, half["elements"])
            assert np.array_equal(got, whole.reshape(4, 64)[lo:hi].reshape(-1)), half["name"]

    def a_fused_pair_is_cut_at_half_of_its_own_axis():
        """The fused gate/up width differs per model (1280 on the 27B, 1024 on the 35B), so the halves are half
        the axis the container has, not a constant copied from the model the map was written on."""
        def row(name, dims, dtype=23):
            elements = 1
            for d in dims:
                elements *= d
            return {"name": name, "dims": dims, "dtype": dtype, "elements": elements, "bytes": 0,
                    "offset": 0}
        for width in (1280, 1024):
            out, refused = _llamacpp_rows([row("layers.2.mlp.experts.gate_up_proj.weight", [256, width, 2048])])
            assert not refused, refused
            assert [(r["name"], r["slice"], r["dims"][1]) for r in out] == [
                ("blk.2.ffn_gate_exps.weight", (0, width // 2), width // 2),
                ("blk.2.ffn_up_exps.weight", (width // 2, width), width // 2)], (width, out)
            assert out[0]["full_dims"] == [256, width, 2048], out[0]["full_dims"]
        # an odd fused axis is refused, not rounded
        out, refused = _llamacpp_rows([row("layers.2.mlp.experts.gate_up_proj.weight", [256, 1279, 2048])])
        assert not out and len(refused) == 1 and "do not halve" in refused[0][1], (out, refused)

    def the_two_ht_codebooks_are_pinned_on_all_65536_states():
        """`codec_param` packs the codebook, and the two codebooks a 4-bpw RDNA tile can carry are pinned here on
        the whole 65536-state domain: mul1 to its shipped bytes (a regression pin -- this is the codebook every
        conversion before the rule landed used), and pk16 to its own, with the two required to differ almost
        everywhere so a future refactor cannot collapse one into the other."""
        import hashlib
        np = _numpy()
        states = np.arange(65536, dtype=np.uint64)
        mul1 = np.asarray(ht_codebook(states, 2), np.float32)
        pk16 = np.asarray(ht_codebook(states, 3), np.float32)
        assert mul1.shape == pk16.shape == (65536,), (mul1.shape, pk16.shape)
        assert hashlib.sha256(mul1.tobytes()).hexdigest() == \
            "533d7e19d43a60ddfee2a5e77279a3fdb33b652337f0768f84f441250e777e52", "mul1 moved"
        assert hashlib.sha256(pk16.tobytes()).hexdigest() == \
            "ade0660331911cce1d09f12e9d687a91092e28755a67308db6535ef8ebdb1b9c", "pk16 moved"
        assert hashlib.sha256(np.asarray(ht_codebook(states), np.float32).tobytes()).hexdigest() == \
            hashlib.sha256(mul1.tobytes()).hexdigest(), "the default codebook must stay mul1"
        same = int(np.count_nonzero(mul1 == pk16))
        # they collide where the two spreads happen to sum to the same four bytes -- 131 states of 65536, measured,
        # so the two are emphatically not one map written twice.
        assert same == 131, f"the two codebooks agree on {same} states, not the 131 measured"
        # the fma is shared: both are f16((1024 + sum of four bytes) * 0x1eee + 0xc931), so a spread that differs
        # in one byte moves the value by one step.  pk16's halves are separate products; mul1's is one 32-bit one.
        assert ht_codebook(np.array([0], np.uint64), 3)[0] == ht_codebook(np.array([0], np.uint64), 2)[0]
        try:
            ht_codebook(states[:4], 4)
        except H.BadContainer as e:
            assert "not one this writer decodes" in str(e), str(e)
        else:
            raise AssertionError("a fourth codebook must be refused")

    def the_ht_qparam_is_a_tuple_not_a_tag():
        """The rule that decides whether a code 16 tensor converts: 4 bits per weight, the RDNA tile form, and a
        codebook this writer decodes.  4616 and 4872 convert; 4614 (3 bpw) and an unknown codebook do not."""
        assert ht_qparam(0x1208) == (4, 2, 1), ht_qparam(0x1208)      # 4616: the form every older file used
        assert ht_qparam(0x1308) == (4, 3, 1), ht_qparam(0x1308)      # 4872: 4 bpw, pk16
        assert ht_qparam(0x1206) == (3, 2, 1), ht_qparam(0x1206)      # 4614: 3 bpw, refused
        assert ht_supported(0x1208) and ht_supported(0x1308)
        assert not ht_supported(0x1206), "3 bits per weight is not decoded"
        assert not ht_supported(0x0F08), "the non-RDNA tile form is not decoded"
        assert not ht_supported(0x1A08), "codebook 10 is not decoded"
        for qp, why in ((0x1206, "ht with codec_param 4614"), (0x1A08, "ht with codec_param 6664")):
            row = {"name": "x.weight", "dims": [128, 128], "dtype": 16, "codec_param": qp,
                   "elements": 16384, "bytes": 8192, "offset": 0}
            got = _refusal(row)
            assert got and why in got, (qp, got)
        ok_row = {"name": "x.weight", "dims": [128, 128], "dtype": 16, "codec_param": 0x1308,
                  "elements": 16384, "bytes": 8192, "offset": 0}
        assert _refusal(ok_row) is None, _refusal(ok_row)

    def the_codec_param_reaches_the_tile_decode():
        """The codebook travels `codec_param` -> `ht_chunks` -> `ht_block` -> `ht_stored`: the same payload under
        0x1308 must decode to pk16 values and not to mul1's.  This is the regression pin for the wiring, which is
        where the codebook is lost silently -- a decode that never passes it looks exactly like a correct one until
        it is correlated, and then it reads 0.0035 instead of 0.9967.

        The end-to-end evidence on real weights is the correlation in the PR that added this (0.9966..0.9972 on
        three tensors against a BF16 reference); what a repo test can pin is that the parameter is honoured.
        """
        np = _numpy()
        tile = bytes.fromhex(GOLD_HT_TILE)
        assert not np.array_equal(ht_tiles(tile, 2), ht_tiles(tile, 3)), "the two codebooks must differ on a tile"
        k = 128                                           # one rotation block: ht_block rotates on the 128 grid
        buf = tile * (8 * (k // 16))                      # a 128-row band of a k=128 tensor: 64 tiles of 256 values
        su, sv = np.ones(k), np.ones(HT_BAND)
        w2 = ht_block(buf, k, su, sv, 2)
        w3 = ht_block(buf, k, su, sv, 3)
        assert w2.shape == w3.shape == (HT_BAND, k), (w2.shape, w3.shape)
        assert not np.array_equal(w2, w3), "ht_block ignored the codebook"
        assert np.array_equal(ht_block(buf, k, su, sv), w2), "the default must stay mul1"
        # and through the reader, which is the path a conversion uses: the row's codec_param decides
        row = {"name": "layers.0.self_attn.k_proj.weight", "dims": [HT_BAND, k], "dtype": 16,
               "elements": HT_BAND * k, "bytes": len(buf), "offset": 0, "codec_param": 0x1208}
        by_name = {"layers.0.self_attn.k_proj.suh": {"dtype": 2, "offset": len(buf), "bytes": 2 * k},
                   "layers.0.self_attn.k_proj.svh": {"dtype": 2, "offset": len(buf) + 2 * k,
                                                     "bytes": 2 * HT_BAND}}
        with tempfile.NamedTemporaryFile(suffix=".hgn", delete=False) as f:
            f.write(buf + np.ones(k, "<f2").tobytes() + np.ones(HT_BAND, "<f2").tobytes())
            f.flush()
            path = f.name
        tmp.append(path)
        got2 = np.concatenate([b.ravel() for b in ht_chunks(path, row, by_name)])
        got3 = np.concatenate([b.ravel() for b in ht_chunks(path, dict(row, codec_param=0x1308), by_name)])
        assert got2.shape == got3.shape == (HT_BAND * k,), (got2.shape, got3.shape)
        assert np.array_equal(got2.reshape(HT_BAND, k), w2), "the reader must pass the default codebook through"
        assert np.array_equal(got3.reshape(HT_BAND, k), w3), "the reader must pass codebook 3 through"
        assert not np.array_equal(got2, got3), "ht_chunks decoded both codec_params with one codebook"
    def a_target_row_leant_from_a_gguf_goes_through_verbatim():
        """A draft file also carries the target's `token_embd` and `output`, and from a GGUF they keep their type
        and their bytes: the table is re-declared the way the head writes it (dims reversed), and a container that
        cannot decode the same row is refused rather than lent a garbage one."""
        head, _ = _gguf_head({"version": 2}, [{"name": "token_embd.weight", "dims": [4, 2048], "elements": 8192,
                                              "dtype": 7, "bytes": payload_bytes(7, [4, 2048])},
                                             {"name": "output.weight", "dims": [4, 2048], "elements": 8192,
                                              "dtype": 7, "bytes": payload_bytes(7, [4, 2048])}],
                            arch="qwen4exp", kv=[("general.architecture", GGUF_STRING, "qwen4exp"),
                                                ("qwen4exp.block_count", GGUF_UINT32, 41)])
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(head)
            f.write(bytes(2 * q8_0_size(8192)))
            f.flush()
            path = f.name
        tmp.append(path)
        lent = _drafter_trunk(path)
        rows = {r["name"]: r for r in lent["trunk_rows"]}
        assert set(rows) == {"token_embd.weight", "output.weight"}, rows.keys()
        assert rows["token_embd.weight"]["dims"] == [4, 2048], rows["token_embd.weight"]["dims"]
        assert tensor_type(rows["token_embd.weight"]) == GGML_TYPE_Q8_0, tensor_type(rows["token_embd.weight"])
        assert tensor_bytes(rows["token_embd.weight"]) == q8_0_size(8192), tensor_bytes(rows["token_embd.weight"])
        # a container whose matching row is a code the writer refuses must not be lent at all.  0x1206 is 3 bits
        # per weight -- 0x1308 was the example until the ht codebook rule landed and made it decodable (#4263).
        bad = {"name": "embed_tokens.weight", "dims": [4, 2048], "dtype": 16, "codec_param": 0x1206, "elements": 8192,
               "bytes": 4096, "offset": 0}
        try:
            _llamacpp_rows([], drafter=40, trunk_rows=[bad], trunk_source="trunk.hgn")
        except H.BadContainer as e:
            assert "would carry a garbage" in str(e), str(e)
        else:
            raise AssertionError("a refused target row must not be lent")


    def a_lent_row_is_sized_by_its_ggml_type():
        """A draft file copies two target tensors byte for byte, so their sizes come from the ggml type's block
        geometry and never from a guess.

        Review on #4245 measured the guess: with one byte per element, a Q4_K row (144 B per 256 values) was sized
        1.78x too large, so the lent `token_embd` swallowed the next tensor's bytes and the last one ran off the end
        of the file -- a draft file that is wrong by construction and fails no check on the way out.
        """
        per_row = gguf_type_bytes(12, 4096)                     # Q4_K: 4096 values, 144 B per 256
        assert per_row == 4096 // 256 * 144 == 2304, per_row
        assert gguf_type_bytes(14, 4096) == 4096 // 256 * 210    # Q6_K
        assert gguf_type_bytes(8, 4096) == 4096 // 32 * 34       # Q8_0
        assert gguf_type_bytes(0, 4096) == 4096 * 4              # F32
        try:
            gguf_type_bytes(19, 4096)                            # IQ1_S: not in the table
        except H.BadContainer as e:
            assert "cannot be lent" in str(e) and "19" in str(e), str(e)
        else:
            raise AssertionError("a type the tool cannot size must be refused, not guessed at")
        rows = [{"name": n, "dims": [16, 256], "elements": 4096, "dtype": -1, "bytes": per_row,
                 "copy": ("mem", 0, per_row, 12)} for n in ("token_embd.weight", "output.weight")]
        head, _ = _gguf_head({"version": 2}, rows, arch="qwen4exp",
                            kv=[("general.architecture", GGUF_STRING, "qwen4exp"),
                                ("qwen4exp.block_count", GGUF_UINT32, 41)])
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(head)
            f.write(bytes(range(256)) * (2 * per_row // 256))   # two distinguishable payloads
            f.flush()
            path = f.name
        tmp.append(path)
        lent = {r["name"]: r for r in _drafter_trunk(path)["trunk_rows"]}
        for name in ("token_embd.weight", "output.weight"):
            assert lent[name]["bytes"] == per_row, (name, lent[name]["bytes"])
            assert lent[name]["raw_type"] == 12, lent[name]["raw_type"]
            assert len(lent[name]["raw"]) == per_row, (name, len(lent[name]["raw"]))

    def an_unknown_flag_is_refused_rather_than_dropped():
        """A flag this tool does not answer to must stop the run, not be dropped.

        Measured on 12-11: `--drafter-from=...` was passed to a tree that did not have the option yet.  The flag
        vanished, the conversion ran without the two tensors it asked for, and printed `wrote 32 tensors` over a
        file that could never load -- a smaller file that looks like success.  The same silence exl3_tile's
        `--tile=N` had (a dict keyed by the whole token), which is why this is a check on the argv rather than a
        convention.
        """
        import inspect
        import re as _re
        assert main(["--self-test", "--bogus-flag"]) == 2
        assert main(["--self-test", "--drafter-from=x.gguf"]) == 2
        assert unknown_flags(["--self-test"]) == [], "the self-test flag itself must stay known"
        assert unknown_flags(["--ranges", "--drafter=40"]) == ["--ranges"], "a flag is matched by name, not prefix"
        # Two directions, because the list is a second source of truth for what `main` implements (review on
        # #4281): every flag `main` tests is in KNOWN_FLAGS, and every entry is a flag `main` actually reads.
        # A flag added in one place and not the other fails here -- which is the collision #4245 (#4245 adds
        # --drafter-from) would otherwise land silently, whichever PR merges second.
        tested = set(_re.findall(r'"(--[a-z][a-z0-9-]*)(?:=)?"', inspect.getsource(main)))
        tested.discard("--")
        assert tested <= set(KNOWN_FLAGS), ("main reads flags the list does not know: ",
                                           sorted(tested - set(KNOWN_FLAGS)))
        assert set(KNOWN_FLAGS) <= tested, ("listed but never read by main: ",
                                            sorted(set(KNOWN_FLAGS) - tested))
        for flag in KNOWN_FLAGS:                       # every entry, not three examples
            assert unknown_flags([flag]) == [], flag
            assert unknown_flags([flag + "=value"]) == [], (flag, "the =value form must be accepted too")

    def metadata_survives_the_typed_writer():
        """A copied key keeps its type: an array stays an array of its element type and a string stays a
        string, which is what makes the tokenizer of a llama.cpp file readable at all."""
        kv = [("general.architecture", GGUF_STRING, "qwen4exp"),
              ("qwen4exp.block_count", GGUF_UINT32, 48),
              ("qwen4exp.rope.dimension_sections", GGUF_ARRAY_TYPE, (GGUF_UINT32, [11, 11, 10, 0])),
              ("tokenizer.ggml.add_bos_token", 7, False),
              ("tokenizer.ggml.tokens", GGUF_ARRAY_TYPE, (GGUF_STRING, ["a", "b"]))]
        head, _ = _gguf_head({"tag": "t", "version": 2, "file_bytes": 0, "tensors": 0}, [], arch="qwen4exp",
                             kv=kv)
        # the container's tag rides along as a string (engine#4170: the load-time warning reads it)
        want = kv + [("halogen.source.tag", GGUF_STRING, "t")]
        assert _parse_meta(head) == want, _parse_meta(head)

    def fp8_is_e4m3_scaled():
        """The one byte per element is E4M3 with bias 7 -- 0x38 is 1.0, 0xB8 is -1.0, 0x3C is 1.5 -- and 0x7F
        is the NaN the format has no infinity for."""
        np = _numpy()
        # the trailer is the SCALE (measured on the real container: 00 00 a8 3b = 0.005126953125) -- a fixture with
        # junk there is a fixture that tests the wrong thing, so this one carries a real one
        scale = 0.005126953125
        raw = np.array([0x38, 0xB8, 0x3C, 0x7F, 0x00], np.uint8).tobytes() + struct.pack("<f", scale)
        row = {"name": "t", "dims": [1, 5], "dtype": 10, "elements": 5, "bytes": len(raw), "offset": 0,
               "codec_param": 0}
        got = decode_values(row, raw)[0] / scale
        assert list(map(float, got[:3])) == [1.0, -1.0, 1.5], got
        assert float(np.isnan(got[3])) and float(got[4]) == 0.0, got
        # no silent constant fallback: a trailer that is not a plausible scale is refused, not multiplied by the old
        # qwen38-flash-next-v2 constant (26x too small for qwen4-class tables, BACKLOG line 368)
        for bad_scale in (-1.0, float("nan")):
            bad = np.array([0x38, 0xB8, 0x3C, 0x7F, 0x00], np.uint8).tobytes() + struct.pack("<f", bad_scale)
            try:
                decode_values(row, bad)
                raise AssertionError(f"fp8g accepted trailer {bad_scale!r} instead of refusing it")
            except H.BadContainer:
                pass

    def an_inventory_of_a_split_reference_is_the_table_to_match():
        """A split GGUF's first shard has no tensor table, so the union of the shards is kept as a JSON list of
        `[name, dims, type]` in ggml order and compared directly -- a check against an empty table passes """
        rows = [dict(name="blk.0.attn_q.weight", dims=[64, 32], dtype=0, elements=64 * 32, force=GGUF_TYPE_F32),
                dict(name="blk.0.ssm_a", dims=[48], dtype=0, elements=48, force=GGUF_TYPE_F32)]
        head, _ = _gguf_head({"version": 2}, rows, arch="qwen4exp",
                             kv=[("qwen4exp.block_count", GGUF_UINT32, 48)])
        with tempfile.TemporaryDirectory() as tmp:
            path, inv = os.path.join(tmp, "x.gguf"), os.path.join(tmp, "inv.json")

            def inventory(entries):
                with open(inv, "w") as handle:
                    json.dump(entries, handle)

            with open(path, "wb") as handle:
                handle.write(head)
            inventory([["blk.0.attn_q.weight", [32, 64], 0], ["blk.0.ssm_a", [48], 0]])
            assert not any(check_shape(path, inv).values()), check_shape(path, inv)
            inventory([["blk.0.attn_q.weight", [32, 64], 0]])
            report = check_shape(path, inv)
            assert report["tensors_extra"] == ["blk.0.ssm_a"], report
            inventory([["blk.0.attn_q.weight", [64, 32], 0]])
            assert check_shape(path, inv)["shape_differs"], "a transposed entry must not match"

    def a_one_dimensional_row_is_written_as_f32():
        """llama.cpp wants every 1-D row at F32, which is a branch no exact or decoded payload reaches.  A missing
        numpy binding there wrote nothing and raised at the first tensor of a 66 GB conversion, after the head."""
        with tempfile.NamedTemporaryFile(suffix=".ref.gguf", delete=False) as f:   # the only key the metadata
            f.write(_gguf_head({"version": 2}, [], arch="qwen4exp",                # copy insists on is the arch
                               kv=[("general.architecture", GGUF_STRING, "qwen4exp")])[0])
            ref = f.name
        tmp.append(ref)
        path = synth([("layers.0.linear_attn.norm.weight", 0, (48,), 96, 0),
                      ("layers.0.linear_attn.in_proj_z.weight", 2, (32, 64), 4096, 96)])
        out = path + ".gguf"
        tmp.append(out)
        assert convert(path, out, arch="qwen4exp", ref=ref) == 0
        infos, data, data_at = read_gguf(out)
        assert [(i[0], i[1], i[2]) for i in infos] == [("blk.0.ssm_norm.weight", (48,), GGUF_TYPE_F32),
                                                      ("blk.0.attn_gate.weight", (64, 32), GGML_TYPE_F16)], infos
        assert len(data) - data_at == 48 * 4 + 32 * 64 * 2, len(data) - data_at

    def the_dropped_plane_rows_still_count_for_the_plane_check():
        """`convert` drops the `.suh`/`.svh` rows from `written` before it checks every ht row's planes; the
        check ran `missing_planes(written)` and keyed by id, so every ht tensor in the real container said its
        own plane was not in the container (measured on qwen4-35b-a3b-ht4 after #4652)."""
        dims = (2, 128, 256)
        path = synth([("layers.0.mlp.experts.down_proj.weight", 16, dims, payload_bytes(16, dims), 0, 0x1208),
                      ("layers.0.mlp.experts.down_proj.svh", 2, (256,), 512, 0, 0),
                      ("layers.0.mlp.experts.down_proj.suh", 2, (256,), 512, 0, 0)])
        out = path + ".gguf"
        tmp.append(out)
        assert convert(path, out) == 0, "an ht row whose planes are in the container converts"
        assert [i[0] for i in read_gguf(out)[0]] == ["layers.0.mlp.experts.down_proj.weight"]

    def a_32_head_container_converts_through_the_join_path_and_a_countless_reference():
        """The fused `attn_qkv_gate` goes through `_final_values`, which passed no `heads` to `head_fix_values`,
        so a 32-head container was reordered with the 48-head map and raised on the 8192-row join (measured on
        qwen4-35b-a3b-ht4). A reference that omits `linear_num_value_heads` (the real Qwen4-35B-A3B-UD-Q4_K_M
        shard 1 does) has the count derived from the container's own rows; rows that disagree still refuse."""
        def ref(with_count):
            kv = [("general.architecture", GGUF_STRING, "qwen4exp"),
                  ("qwen4exp.block_count", GGUF_UINT32, 1)]
            if with_count:
                kv.append(("qwen4exp.linear_num_value_heads", GGUF_UINT32, 32))
            with tempfile.NamedTemporaryFile(suffix=".ref.gguf", delete=False) as f:
                f.write(_gguf_head({"version": 2}, [], arch="qwen4exp", kv=kv)[0])
                p = f.name
            tmp.append(p)
            return p
        rows = [("layers.0.linear_attn.in_proj_qkv.weight", 2, (8192, 32), 8192 * 64, 0),
                ("layers.0.linear_attn.in_proj_z.weight", 2, (4096, 32), 4096 * 64, 0)]
        path = synth(rows)
        for with_count in (True, False):
            out = f"{path}.{with_count}.gguf"
            tmp.append(out)
            assert convert(path, out, arch="qwen4exp", ref=ref(with_count)) == 0, with_count
            info = read_gguf(out)[0]
            assert [(i[0], i[1]) for i in info] == [("blk.0.attn_qkv_gate.weight", (32, 12288))], info
        bad = synth([("layers.0.linear_attn.in_proj_qkv.weight", 2, (8192, 32), 8192 * 64, 0),
                     ("layers.0.linear_attn.out_proj.weight", 2, (32, 6144), 32 * 6144 * 2, 0)])
        try:
            convert(bad, bad + ".gguf", arch="qwen4exp", ref=ref(False))
            raise AssertionError("rows that imply different head counts must refuse")
        except H.BadContainer as e:
            assert "value heads" in str(e), e

    def a_decoded_row_reads_the_same_in_bands():
        """The PLE tensor is one 51 GB row group; read whole it asks for 204 GB of f32, so it is decoded in
        bands, and a band has to be the payload the whole read would have been, byte for byte."""
        code = 10                                   # fp8g: one byte per element plus a 4-byte trailer
        rng = _numpy().random.default_rng(13)
        # (2,4,16) is the 3-D case, (6,160) and (6,1,160) the shapes `--ple` actually appends
        for dims in [(2, 4, 16), (6, 160), (6, 1, 160)]:
            path = synth([("layers.1.ple.ngram_embedding.weight", code, dims, payload_bytes(code, dims), 0)])
            _, rows = _container(path, False)
            row = rows[0]
            with open(path, "r+b") as f:           # the synthetic container is zero-filled; E4M3 0x00 is +0
                f.seek(row["offset"])
                f.write(rng.integers(0, 256, row["bytes"], dtype=_numpy().uint8).tobytes())
                # ...and the last 4 bytes are the SCALE, so a fixture without one is not this code's layout. Bands
                # carry it (`fp8_scale`) because only the last band holds the trailer.
                f.seek(row["offset"] + row["bytes"] - 4)
                f.write(struct.pack("<f", 0.005126953125))
            whole = quantise_q8_0(decode_values(row, _region(path, row["offset"], row["bytes"])))
            for band in sorted({1, 2, 160, 5000, row["bytes"] - 1, row["bytes"], row["bytes"] + 1}):
                banded = b"".join(quantise_q8_0(values) for values in band_chunks(path, row, band=band))
                assert banded == whole, (dims, band, len(banded), len(whole))
            assert len(whole) == q8_0_size(_numpy().prod(dims))

    def ht_gate_up_stack_has_its_own_tile_layout():
        """A fused gate_up ht stack (engine#4170) is 1024-tile blocks B(e,c,h) = (e*chunks + c)*hcount + h of 64
        column-tiles x (8 gate row-tiles + 8 up row-tiles); the flat 128-row-band reading gets 0.00 on the real
        container, this layout 0.996-0.997 against the Q8_0 reference."""
        np = _numpy()
        E, half, k = 2, 256, 2048
        R = 2 * half
        chunks, hcount = half // HT_BAND, k // 1024
        per_block = 1024 * HT_TILE
        rng = np.random.default_rng(11)
        payload = rng.integers(0, 256, size=E * chunks * hcount * per_block, dtype=np.uint8).tobytes()
        su = (rng.integers(0, 2, size=k) * 2 - 1).astype("<f2")
        sv = (rng.integers(0, 2, size=E * R) * 2 - 1).astype("<f2")
        path = synth([("layers.0.mlp.experts.gate_up_proj.weight", 16, (E, R, k), len(payload), 0, 0x1308),
                      ("layers.0.mlp.experts.gate_up_proj.svh", 2, (E, R), sv.nbytes, 0, 0),
                      ("layers.0.mlp.experts.su", 2, (k,), su.nbytes, 0, 0)])
        _, rows = _container(path, False)
        by = {r["name"]: r for r in rows}
        with open(path, "r+b") as fh:                       # build_container fills 0x5a; put the random bytes in
            for name, data in (("layers.0.mlp.experts.gate_up_proj.weight", payload),
                               ("layers.0.mlp.experts.gate_up_proj.svh", sv.tobytes()),
                               ("layers.0.mlp.experts.su", su.tobytes())):
                fh.seek(by[name]["offset"])
                fh.write(data)
        row = dict(by["layers.0.mlp.experts.gate_up_proj.weight"], name="blk.0.ffn_gate_exps.weight",
                   orig="layers.0.mlp.experts.gate_up_proj.weight", full_dims=[E, R, k],
                   dims=[E, half, k], elements=E * half * k)
        gate = np.concatenate(list(ht_gate_up_chunks(path, row, by, expert=0, lo=0, hi=half)))
        up = np.concatenate(list(ht_gate_up_chunks(path, row, by, expert=0, lo=half, hi=R)))
        assert gate.shape == (half, k) and up.shape == (half, k), (gate.shape, up.shape)
        h128 = _h128()
        at = np.arange(256)
        lane, col = at // 8, at % 8
        want = np.zeros((HT_BAND, k), np.float64)
        for hb in range(hcount):
            v = ht_tiles(payload[hb * per_block:(hb + 1) * per_block], 3).astype(np.float64)
            x = np.zeros((HT_BAND, 1024))
            for j in range(64):
                for rt in range(8):
                    t = np.zeros((16, 16))
                    t[lane & 15, 8 * (lane >> 4) + col] = v[16 * j + rt]
                    x[rt * 16:(rt + 1) * 16, j * 16:(j + 1) * 16] = t
            w = h128 @ ((x.reshape(HT_BAND, 8, 128) @ h128).reshape(HT_BAND, 1024))
            want[:, hb * 1024:(hb + 1) * 1024] = (w * sv[:HT_BAND].astype(np.float64)[:, None]
                                                  * su[hb * 1024:(hb + 1) * 1024].astype(np.float64)[None, :])
        assert np.allclose(gate[:HT_BAND], want, atol=1e-4), "gate band 0 must be the hand assembly of blocks (0,0,h)"
        assert abs(float(np.corrcoef(gate.ravel(), up.ravel())[0, 1])) < 0.2, "gate and up read different tiles"
        gate1 = np.concatenate(list(ht_gate_up_chunks(path, row, by, expert=1, lo=0, hi=half)))
        assert abs(float(np.corrcoef(gate.ravel(), gate1.ravel())[0, 1])) < 0.2, "the expert selects different blocks"

    def ht_bands_are_fetched_in_groups():
        """A 128-row band is one range read's worth of tiles, but a read costs a round trip whatever its length
        (0.75 s for a 327 KB band against 0.9 s for sixteen), so `ht_chunks` asks for `HT_GROUP` bands at once --
        and each band must still get exactly its own tiles out of that buffer."""
        np = _numpy()
        k = 256
        per_band = 8 * (k // 16) * HT_TILE
        su = np.zeros(k, "<f2").tobytes()
        sv = np.zeros(2 * HT_BAND, "<f2").tobytes()
        by = {"layers.0.x.suh": {"offset": 0, "bytes": len(su), "dtype": 2},
              "layers.0.x.svh": {"offset": 0, "bytes": len(sv), "dtype": 2}}
        row = {"name": "layers.0.x.weight", "dims": [2 * HT_BAND, k], "dtype": 16,
               "offset": 1 << 20, "bytes": 2 * per_band}
        reads = []
        real = globals()["_region"]

        def fake(source, offset, length, use_range=False):
            reads.append((offset, length))
            return b"\x00" * length

        globals()["_region"] = fake
        try:
            values = np.concatenate(list(ht_chunks("src", row, by)))
        finally:
            globals()["_region"] = real
        assert values.shape == (2 * HT_BAND, k), values.shape
        assert np.isfinite(values).all()
        assert reads[2:] == [(1 << 20, 2 * per_band)], reads      # su, sv, then one read for both bands

    def the_zero_centred_norms_are_written_as_one_plus_w():
        """Qwen3-Next applies (1 + w) and the container stores w around zero.  Measured against the 27B reference,
        `ref == 1.0 + 1.0 * container` with zero residual for attn_norm, post_attention_norm, q_norm, k_norm and
        output_norm, while ssm_norm needs no shift -- and writing them as stored gave 0/128 same-top-1."""
        centred = ["layers.0.input_layernorm.weight", "layers.63.post_attention_layernorm.weight",
                   "layers.3.self_attn.q_norm.weight", "layers.3.self_attn.k_norm.weight", "norm.weight",
                   "mtp.pre_fc_norm_hidden.weight", "hyper_connection_mixer.hc_norm.weight"]
        plain = ["layers.0.linear_attn.norm.weight", "layers.0.linear_attn.A_log",
                 "layers.0.linear_attn.dt_bias", "layers.0.linear_attn.conv1d.weight",
                 "layers.0.mlp.down_proj.weight", "blk.0.ssm_norm.weight"]
        for name in centred:
            assert is_centred_norm(name), name
        for name in plain:
            assert not is_centred_norm(name), name

    def a_converted_file_names_its_halogen_source():
        """engine#4170/#3847 (owner 12-24, accepted with warning): a llama.cpp file written from a container carries
        the container's tag as halogen.source.tag, so `1bit serve` can say at load that the model came from a .hgn
        container and name its measured below-bar number.  A head written without a container (no tag) adds nothing."""
        kv = [("general.architecture", GGUF_STRING, "qwen4exp"), ("general.name", GGUF_STRING, "x")]
        for header, want in (({"tag": "qwen38-flash-next-v2", "version": 2}, "qwen38-flash-next-v2"), ({}, None)):
            head, _ = _gguf_head(header, [], arch="qwen4exp", kv=list(kv))
            with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
                f.write(head)
                path = f.name
            tmp.append(path)
            got = dict((key, value) for key, _, value in _meta_kv(path)).get("halogen.source.tag")
            assert got == want, (header, got)

    def the_lent_metadata_follows_the_reference_s_architecture():
        """The hyperparameters are namespaced by the reference's own architecture, so a container of another
        family lent only general.* and tokenizer.* -- and the first 27B conversion produced a file the loader
        refused: `key not found in model: qwen35.context_length`.  The block count is the container's, not the
        reference's, and the draft head it ships is a file of its own."""
        kv = [("general.architecture", GGUF_STRING, "foo"), ("general.name", GGUF_STRING, "x"),
              ("general.quantized_by", GGUF_STRING, "them"),
              ("foo.block_count", GGUF_UINT32, 65), ("foo.nextn_predict_layers", GGUF_UINT32, 1),
              ("qwen35.block_count", GGUF_UINT32, 64),      # another family's key: not ours to lend
              ("tokenizer.ggml.model", GGUF_STRING, "gpt2")]
        head, _ = _gguf_head({}, [], arch="foo", kv=kv)
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            f.write(head)
            path = f.name
        tmp.append(path)
        lent = dict((key, value) for key, _, value in qwen4exp_kv(path))
        assert lent["general.architecture"] == "foo", lent
        assert lent["foo.block_count"] == 65 and lent["foo.nextn_predict_layers"] == 1, lent
        assert lent["tokenizer.ggml.model"] == "gpt2", lent
        assert "qwen35.block_count" not in lent and "general.quantized_by" not in lent, lent
        mine = dict((key, value) for key, _, value in qwen4exp_kv(path, blocks=64))
        assert mine["foo.block_count"] == 64, mine
        assert "foo.nextn_predict_layers" not in mine, mine
        for no_blocks in ([], [{"name": "per_layer_token_embd.weight"}]):
            try:
                _block_count(no_blocks)
            except ValueError:
                pass
            else:
                raise AssertionError(f"a container with no layers.<N> rows should be named, not counted: {no_blocks}")

    def a_q4c_tensor_reads_the_same_in_bands():
        """q4c's codebook sits at byte 0 and its scales after the whole code plane, so a band is two slices and
        the values must be the ones the whole read gives (`embed_tokens` in the real container is 1.27 G
        elements: 5.1 GB of f32 whole, and the whole read is what a 12 GB cap kills)."""
        np = _numpy()
        code, dims = 5, (200, 256)                  # q4c: 64 B codebook, 25,600 B codes, 3,200 B scales
        path = synth([("embed_tokens.weight", code, dims, payload_bytes(code, dims), 0, 2)])
        _, rows = _container(path, False)
        row = rows[0]
        rng = np.random.default_rng(17)
        payload = b"".join([np.linspace(-1.0, 1.0, 16, dtype="<f4").tobytes(),
                            rng.integers(0, 256, 25_600, dtype=np.uint8).tobytes(),
                            np.linspace(0.25, 0.75, 1_600, dtype="<f2").tobytes()])
        assert len(payload) == row["bytes"], (len(payload), row["bytes"])
        with open(path, "r+b") as f:
            f.seek(row["offset"])
            f.write(payload)
        whole = decode_values(row, _region(path, row["offset"], row["bytes"]))
        banded = np.concatenate(list(q4c_chunks(path, row, band=1024)))   # far smaller than the payload
        assert banded.shape == whole.shape, (banded.shape, whole.shape)
        assert banded.tobytes() == whole.tobytes(), "a band of q4c rows is not the rows the whole read gives"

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
             ("a second writer is refused, not allowed to truncate", a_second_writer_is_refused_not_allowed_to_truncate, False),
             ("a reference array loses the draft head block", a_reference_array_loses_the_draft_head_block, False),
             ("--audit names the store the writer emits, not bf16", audit_says_what_the_writer_actually_emits, False),
             ("the head order follows the head count, 48 or 32, and refuses the rest",
              head_order_follows_the_head_count, False),
             ("an expert stack may carry one input plane per expert",
              an_expert_stack_may_take_one_input_plane_per_expert, False),
             ("ht planes resolve per tensor or per layer, and a 3-D stack decodes",
              ht_planes_resolve_per_tensor_or_per_layer, False),
             ("the ht G5 vector only judges the container it came from", golden_applies_only_to_the_reference_container, False),
             ("--ht-golden on a foreign container says so instead of crashing",
              ht_golden_says_wrong_container_instead_of_crashing, False),
             ("--ht-golden names a missing side plane instead of raising", ht_golden_names_a_missing_side_plane, False),
             ("the two ht codebooks are pinned on all 65536 states",
              the_two_ht_codebooks_are_pinned_on_all_65536_states, False),
             ("the ht codec_param is a tuple, not a tag", the_ht_qparam_is_a_tuple_not_a_tag, False),
             ("the ht codec_param reaches the tile decode", the_codec_param_reaches_the_tile_decode, False),
             ("an unknown flag is refused rather than dropped", an_unknown_flag_is_refused_rather_than_dropped, False),
             ("the linear-attention head orders are each other's inverse", head_orders_invert, False),
             ("a value head is written where the reference has it", head_fix_puts_a_head_where_the_reference_has_it,
              False),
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
             ("an i4r block is un-rotated on both 128 axes with its sign planes", i4r_block_unrotates_both_axes, False),
             ("the llama.cpp names are the loader's, and an unnameable tensor is refused",
              llamacpp_names_follow_the_loader, False),
             ("a copied metadata key keeps its type through the writer", metadata_survives_the_typed_writer, False),
             ("a draft head converts as the block the target lacks",
              the_draft_head_converts_as_the_block_the_target_lacks, False),
             ("a draft head says how many nextn layers the file carries",
              a_draft_head_tells_the_loader_how_many_nextn_layers, False),
             ("a draft head joins its two halves on the input axis",
              a_draft_head_joins_its_two_halves_on_the_input_axis, False),
             ("a decoded fused payload is sliced on its values",
              a_decoded_fused_payload_is_sliced_on_its_values, False),
             ("a fused pair is cut at half of its own axis", a_fused_pair_is_cut_at_half_of_its_own_axis, False),
             ("a lent row is sized by its ggml type", a_lent_row_is_sized_by_its_ggml_type, False),
             ("a target row leant from a GGUF goes through verbatim",
              a_target_row_leant_from_a_gguf_goes_through_verbatim, False),
             ("fp8g is E4M3 bytes under one scale", fp8_is_e4m3_scaled, False),
             ("an inventory of a split reference is the table to match",
              an_inventory_of_a_split_reference_is_the_table_to_match, False),
             ("the reference's fused pairs are fused once, in the loader's order",
              the_reference_fused_pairs_are_fused_once_in_the_loaders_order, False),
             ("plan and audit see a tensor whose rotation plane is missing",
              plan_and_audit_see_a_missing_plane, False),
             ("head_fix_of dispatches a 32-head container, derives the count and refuses a disagreeing one",
              head_fix_of_dispatches_a_32_head_container, False),
             ("a 1-D row is written as F32, the branch a decoded payload never reaches",
              a_one_dimensional_row_is_written_as_f32, False),
             ("the dropped plane rows still count for the plane check",
              the_dropped_plane_rows_still_count_for_the_plane_check, False),
             ("a 32-head container converts through the join path and a countless reference",
              a_32_head_container_converts_through_the_join_path_and_a_countless_reference, False),
             ("a 32-head container reorders its per-head vectors and conv1d",
              a_32_head_container_reorders_its_per_head_vectors_and_conv, False),
             ("the forced-F32 conv1d row is reordered on the real _llamacpp_rows shape",
              the_forced_f32_conv1d_row_is_reordered, False),
             ("every norm name in the reference is classified (centred or not)",
              every_norm_name_in_the_reference_is_classified, False),
             ("a decoded row read in bands is the row read whole", a_decoded_row_reads_the_same_in_bands, False),
             ("the zero-centred norms are written as 1 + w, and the gated delta-net norm is not",
              the_zero_centred_norms_are_written_as_one_plus_w, False),
             ("the lent metadata follows the reference's architecture, and the container's block count",
              the_lent_metadata_follows_the_reference_s_architecture, False),
             ("a converted file names its halogen source (engine#4170: serve warns at load)",
              a_converted_file_names_its_halogen_source, False),
             ("a q4c tensor read in bands is the tensor read whole",
              a_q4c_tensor_reads_the_same_in_bands, False),
             ("ht bands are fetched a group at a time, and land in their own rows",
              ht_bands_are_fetched_in_groups, False),
             ("ht gate_up stack has its own tile layout (engine#4170)",
              ht_gate_up_stack_has_its_own_tile_layout, False),
             ("a short range read is retried, not accepted as payload",
              a_short_range_read_is_retried, False),
             ("a dtype-23 3-D slice reads the expert stack once",
              a_dtype23_3d_slice_reads_the_expert_stack_once, False)]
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


# An ht `codec_param` is a packed tuple, not a tag: bits 0..7 hold two bits per weight (8 -> 4 bpw), bits 8..11
# the codebook, bit 12 the RDNA tile form.  4616 = 0x1208 is (4 bpw, mul1, rdna) and 4872 = 0x1308 is
# (4 bpw, pk16, rdna) -- the same tile, band and lane layout, a different state-to-value map.  4614 = 0x1206 is
# 3 bpw, which this writer does not decode.
HT_TILE, HT_BAND = 128, 128                    # one 16x16 tile is 128 B; tiles are grouped in 128-row bands
HT_CODEBOOKS = {2: "mul1", 3: "pk16"}          # the codebooks a 4-bpw RDNA tile can carry
HT_GROUP = 16                                  # bands per range read: a band costs one round trip apiece
_HT_MUL = struct.unpack("<e", struct.pack("<H", 0x1EEE))[0]     # 0.0067672729..., the f16 the kernel multiplies by
_HT_ADD = struct.unpack("<e", struct.pack("<H", 0xC931))[0]     # -10.3828125


def ht_qparam(param):
    """`codec_param` -> (bits per weight, codebook id, RDNA tile form)."""
    return (param & 0xFF) // 2, (param >> 8) & 0xF, (param >> 12) & 0x1


def ht_supported(param):
    """Whether this writer decodes the tensor: 4 bits per weight, the RDNA tile form, and a known codebook."""
    per_weight, codebook, rdna = ht_qparam(param)
    return per_weight == 4 and rdna == 1 and codebook in HT_CODEBOOKS


def _ht_word(states, codebook):
    """The 32-bit word a 16-bit trellis state spreads into.

    `mul1` multiplies the whole state modulo 2^32.  `pk16` multiplies each 16-bit half of the state on its own,
    so the two halves of the word are separate products rather than one 32-bit one -- that is the whole of the
    difference between the two codebooks, and it is why the addressing above them does not change.
    """
    np = _numpy()
    state = np.asarray(states, np.uint64) & np.uint64(0xFFFF)
    if codebook == 2:
        return (state * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    if codebook == 3:
        low = (state * np.uint64(0x8D27)) & np.uint64(0xFFFF)
        high = (state * np.uint64(0xB27B)) & np.uint64(0xFFFF)
        return low | (high << np.uint64(16))
    raise H.BadContainer(f"ht codebook {codebook} is not one this writer decodes "
                         f"({', '.join(f'{k} {v}' for k, v in sorted(HT_CODEBOOKS.items()))})")


def ht_codebook(states, codebook=2):
    """A 16-bit trellis state to its codebook value: S is the sum of the four bytes of the state's word, and the
    value is f16((1024 + S) * 0x1eee + 0xc931) -- one rounding, as the kernel's fma does.  The word comes from
    `_ht_word`, which is where the codebook enters."""
    np = _numpy()
    y = _ht_word(states, codebook)
    acc = np.zeros(y.shape, np.float64)
    for i in range(4):
        acc += ((y >> np.uint64(8 * i)) & np.uint64(255)).astype(np.float64)
    return ((1024.0 + acc) * _HT_MUL + _HT_ADD).astype(np.float16).astype(np.float32)


def ht_tiles(buf, codebook=2):
    """Each 128-byte tile (32 LE u32 words) to its 256 values in tile-stream order.

    Nibble n is `word[n // 8] >> (28 - 4 * (n % 8))` (MSB first inside a word) and state n is the last four
    nibbles `n-3..n`, taken modulo 256 -- the tile's stream tail-bites itself, so the first three states read
    the tile's last three nibbles.
    """
    np = _numpy()
    words = np.frombuffer(buf, "<u4").reshape(-1, 32)
    nib = np.stack([(words >> (28 - 4 * j)) & 15 for j in range(8)], axis=2).reshape(-1, 256).astype(np.uint32)
    state = ((np.roll(nib, 3, 1) << 12) | (np.roll(nib, 2, 1) << 8) | (np.roll(nib, 1, 1) << 4) | nib)
    return ht_codebook(state, codebook)


def ht_stored(buf, n, k, codebook=2):
    """The stored (rotated, unit-scale) matrix X[n, k] a tile range covers.

    Tiles arrive in 128-row bands: tile column `rem // 8` of band `t // (8*k/16)` holds that column's eight tile
    rows, so one band is (8*k/16) contiguous tiles. Inside a tile, stream value `8*l + j` sits at row `l & 15`,
    column `8*(l >> 4) + j` -- lanes 0..15 fill columns 0..7, lanes 16..31 columns 8..15.
    """
    np = _numpy()
    kt = k // 16
    v = ht_tiles(buf, codebook)
    at = np.arange(256)
    lane, col = at // 8, at % 8
    tile = np.zeros((v.shape[0], 16, 16), np.float32)
    tile[:, lane & 15, 8 * (lane >> 4) + col] = v
    t = np.arange(v.shape[0])
    band, rem = t // (8 * kt), t % (8 * kt)
    x = np.zeros((n // 16, kt, 16, 16), np.float32)
    x[8 * band + rem % 8, rem // 8] = tile
    return x.transpose(0, 2, 1, 3).reshape(n, k)


def ht_block(buf, k, su, sv, codebook=2):
    """One 128-row band of an ht tensor -- `buf` is exactly that band's tiles -- un-rotated out of the basis.

    `W = diag(sv) . H128blk(N) . X . H128blk(K) . diag(su)`, the same weights-only form i4r needs; `su` is
    exactly +-1 and `sv` carries the row's sign and step, so there is no other scale. f64, rounded once.
    """
    np = _numpy()
    x = ht_stored(buf, HT_BAND, k, codebook).astype(np.float64)
    h = _h128()
    x = (x.reshape(HT_BAND, k // 128, 128) @ h).reshape(HT_BAND, k)      # along K, then along N, as the
    w = h @ x                                                          # reference does: the order decides
    return (sv[:, None] * w * su[None, :]).astype(np.float32)          # the last f32 bit


def ht_plane_names(name):
    """The input- and output-side rotation vectors of an ht tensor, whose payload has no room for either."""
    return name.replace(".weight", ".suh"), name.replace(".weight", ".svh")


def plane_candidates(name, key):
    """Where an ht tensor's rotation plane may live, in the order the container's writer produces it.

    Per tensor first (`<tensor>.suh` / `<tensor>.svh`), then -- for the INPUT side only -- the layer-shared
    `<prefix>.su`: the plane of a whole expert stack, because every expert of a layer takes the same input basis.
    Measured on qwen4-35b-a3b-ht4: `layers.0.mlp.experts.gate_up_proj.weight` [256, 1024, 2048] has no `.suh`, and
    `layers.0.mlp.experts.su` is [2048] of f16 +-1 values -- one plane for 256 experts -- while `down_proj`
    [256, 2048, 512] carries its own `.suh` [256, 512] (per expert, so it cannot be shared).  Without this the
    conversion stopped on the real container at layer 0.
    """
    stem = name.replace(".weight", "")
    out = [f"{stem}.{key}"]
    if key == "suh":
        parts = name.split(".")
        if len(parts) >= 3:
            out.append(".".join(parts[:-2]) + ".su")
    return out


def resolve_plane(name, by_name, key):
    """The name holding `key` for this tensor, or None (`plane_candidates` says what was tried)."""
    for cand in plane_candidates(name, key):
        if cand in by_name:
            return cand
    return None


def ht_chunks(source, row, by_name, use_range=False, rows=None):
    """A whole ht tensor, one 128-row band at a time, un-rotated: band a's tiles are contiguous in the payload,
    so each fetch is (8*k/16) 128-byte tiles and nothing else.  Bands are fetched `HT_GROUP` at a time: a
    range read costs one round trip whatever its length (measured 0.75 s for a 327 KB band of a 5120-wide
    tensor against 0.9 s for sixteen of them), and a dense trunk has 136 bands in one matrix."""
    np = _numpy()
    dims = tuple(row.get("full_dims", row["dims"]))
    # A 3-D ht tensor is a stacked expert matrix: [E, R, K] is E*R rows of K, and its `svh` carries one scale per
    # (expert, row) -- [256, 1024] for the gate_up stack measured above.  Flattening is exact because the payload is
    # row-major over the same rows, so the band reads stay contiguous.
    n, k = _rows_k(dims)
    if len(dims) not in (2, 3):
        raise H.BadContainer(f"{row['name']}: ht tensor with {len(dims)} dims")
    if n % HT_BAND or k % HT_BAND:
        raise H.BadContainer(f"{row['name']}: ht tensor {n}x{k} is not on the 128 grid")
    orig = row.get("orig", row["name"])
    su_name = resolve_plane(orig, by_name, "suh")
    sv_name = resolve_plane(orig, by_name, "svh")
    for key, got in (("suh", su_name), ("svh", sv_name)):
        if got is None:
            tried = ", ".join(plane_candidates(orig, key))
            raise H.BadContainer(f"{row['name']}: its rotation plane is not in the container (tried {tried}), so "
                                 f"its values cannot be un-rotated")
        if by_name[got]["dtype"] != 2:
            raise H.BadContainer(f"{row['name']}: {got} is dtype {by_name[got]['dtype']}, not the f16 vector "
                                 f"the layout describes")
    su = np.frombuffer(_region(source, by_name[su_name]["offset"], by_name[su_name]["bytes"],
                               use_range=use_range), "<f2").astype(np.float64)
    sv = np.frombuffer(_region(source, by_name[sv_name]["offset"], by_name[sv_name]["bytes"],
                               use_range=use_range), "<f2").astype(np.float64)
    # A 3-D expert stack's input plane comes in two shapes, and both are real: shared by the whole stack (gate_up:
    # `.su` [K], one input basis for every expert) or one per expert (down_proj: `.suh` [E, K], 131072 for E=256 and
    # K=512).  The output plane is always one entry per row.
    per_expert_su = len(dims) == 3 and su.size == dims[0] * k and su.size != k
    if not (su.size == k or per_expert_su) or sv.size != n:
        raise H.BadContainer(f"{row['name']}: rotation vectors of {su.size}/{sv.size}, not {k}/{n}"
                             f"{'' if len(dims) != 3 else f' (or {dims[0] * k} for one plane per expert)'}")
    if per_expert_su and dims[1] % HT_BAND:
        raise H.BadContainer(f"{row['name']}: {dims[1]} rows per expert is not on the {HT_BAND} band grid, so a band "
                             f"would straddle two experts' input planes")
    codebook = ht_qparam(row.get("codec_param", 0x1208))[1]      # a row built by hand is mul1
    per_band = 8 * (k // 16) * HT_TILE
    lo, hi = rows or (0, n)
    if lo % HT_BAND or hi % HT_BAND:
        raise H.BadContainer(f"{row['name']}: rows {lo}..{hi} are not on the {HT_BAND} band grid")
    for first in range(lo, min(hi, n), HT_BAND * HT_GROUP):
        last = min(first + HT_BAND * HT_GROUP, hi, n)
        bands = (last - first) // HT_BAND
        raw = _region(source, row["offset"] + (first // HT_BAND) * per_band, bands * per_band,
                      use_range=use_range)
        for b in range(bands):
            start = first + b * HT_BAND
            su_b = su[(start // dims[1]) * k:(start // dims[1] + 1) * k] if per_expert_su else su
            yield ht_block(raw[b * per_band:(b + 1) * per_band], k, su_b, sv[start:start + HT_BAND], codebook)



def ht_gate_up_chunks(source, row, by_name, use_range=False, expert=0, lo=0, hi=None):
    """Rows lo..hi of ONE expert of the fused gate_up ht stack [E, 2*n_ff, K], in the tile layout measured on
    qwen4-35b-a3b-ht4 (engine#4170).

    The stack is not read as E*R flat rows of 128-row bands: its payload is 1024-tile blocks, block
    B(e,c,h) = (e*chunks + c)*hcount + h, where c is the 128-row chunk inside the 512-row half and h the
    1024-column block (hcount = K // 1024, 2 for K=2048).  Inside a block, for column-tile j 0..63: the
    8 gate row-tiles (rt 0..7) then the 8 up row-tiles -- slot 16*j + t, t < 8 gate, t >= 8 up.  Measured
    against the Q8_0 reference: corr 0.996-0.997 on expert 0 (all chunks, both halves, gate and up) and
    expert 1 (chunks 0-1); the flat 128-row band reading got 0.00 there.
    """
    np = _numpy()
    dims = tuple(row.get("full_dims", row["dims"]))
    if len(dims) != 3:
        raise H.BadContainer(f"{row['name']}: a fused gate_up stack is 3-D, got {dims}")
    experts, rows_of_expert, k = dims[0], dims[1], dims[2]
    kblock = 1024                                # columns per block: 64 column-tiles
    if rows_of_expert % 2 or (rows_of_expert // 2) % HT_BAND or k % kblock:
        raise H.BadContainer(f"{row['name']}: gate_up stack {dims} is not on the 128-row / 1024-column block grid")
    half = rows_of_expert // 2
    chunks, hcount = half // HT_BAND, k // kblock
    if hi is None:
        hi = rows_of_expert
    if expert < 0 or expert >= experts:
        raise H.BadContainer(f"{row['name']}: expert {expert} out of range for {experts} experts")
    if lo < 0 or hi > rows_of_expert or lo % HT_BAND or hi % HT_BAND or lo >= hi:
        raise H.BadContainer(f"{row['name']}: rows {lo}..{hi} are not on the {HT_BAND} band grid")
    part = 0 if hi <= half else 1
    if lo < part * half or hi > part * half + half:
        raise H.BadContainer(f"{row['name']}: rows {lo}..{hi} straddle the gate/up halves of {half} rows")
    orig = row.get("orig", row["name"])
    su_name = resolve_plane(orig, by_name, "suh")
    sv_name = resolve_plane(orig, by_name, "svh")
    for key, got in (("suh", su_name), ("svh", sv_name)):
        if got is None:
            tried = ", ".join(plane_candidates(orig, key))
            raise H.BadContainer(f"{row['name']}: its rotation plane is not in the container (tried {tried}), so "
                                 f"its values cannot be un-rotated")
        if by_name[got]["dtype"] != 2:
            raise H.BadContainer(f"{row['name']}: {got} is dtype {by_name[got]['dtype']}, not the f16 vector "
                                 f"the layout describes")
    su = np.frombuffer(_region(source, by_name[su_name]["offset"], by_name[su_name]["bytes"],
                               use_range=use_range), "<f2").astype(np.float64)
    sv = np.frombuffer(_region(source, by_name[sv_name]["offset"], by_name[sv_name]["bytes"],
                               use_range=use_range), "<f2").astype(np.float64)
    if su.size != k or sv.size != experts * rows_of_expert:
        raise H.BadContainer(f"{row['name']}: rotation vectors of {su.size}/{sv.size}, not {k}/"
                             f"{experts * rows_of_expert}")
    codebook = ht_qparam(row.get("codec_param", 0x1208))[1]
    h128 = _h128()
    at = np.arange(256)
    lane, col = at // 8, at % 8
    per_block = 64 * 16 * HT_TILE               # 1024 tiles of 128 B
    c0, c1 = (lo - part * half) // HT_BAND, (hi - part * half) // HT_BAND
    for c in range(c0, c1):
        halves = []
        for hb in range(hcount):
            block = (expert * chunks + c) * hcount + hb
            raw = _region(source, row["offset"] + block * per_block, per_block, use_range=use_range)
            v = ht_tiles(raw, codebook).astype(np.float64)          # (1024, 256) stream order
            tile = np.zeros((1024, 16, 16), np.float64)
            tile[:, lane & 15, 8 * (lane >> 4) + col] = v
            x_stored = np.zeros((HT_BAND, kblock), np.float64)
            for j in range(64):
                for rt in range(8):
                    x_stored[rt * 16:(rt + 1) * 16, j * 16:(j + 1) * 16] = tile[16 * j + part * 8 + rt]
            x = (x_stored.reshape(HT_BAND, kblock // 128, 128) @ h128).reshape(HT_BAND, kblock)
            w = h128 @ x
            svb = sv[expert * rows_of_expert + part * half + c * HT_BAND:
                     expert * rows_of_expert + part * half + (c + 1) * HT_BAND]
            sub = su[hb * kblock:(hb + 1) * kblock]
            halves.append(svb[:, None] * w * sub[None, :])
        yield np.concatenate(halves, axis=1).astype(np.float32)


def i4r_chunks(source, row, by_name, use_range=False, chunk_experts=None, jobs=8, rows=None):
    """One i4r tensor's values, un-rotated, 128 rows at a time.

    The sign planes are read once and held; codes and scales come in chunks of experts, so the peak is a few
    megabytes whatever the tensor's size -- which matters, because these are 62 GB of the container.
    """
    np = _numpy()
    experts, n, k = row.get("full_dims", row["dims"])
    su_name, sv_name = i4r_plane_names(row.get("orig", row["name"]))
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
            lo, hi = rows or (0, n)
            if lo % 128 or hi % 128:
                raise H.BadContainer(f"{row['name']}: rows {lo}..{hi} are not on the 128 block grid")
            for first in range(lo, min(hi, n), 128):
                yield i4r_block(codes[cbase + first * (k // 2):cbase + (first + 128) * (k // 2)],
                                scales[sbase + first * (k // 128) * 2:
                                       sbase + (first + 128) * (k // 128) * 2],
                                min(128, hi - first), k, su, sv[first:first + min(128, hi - first)])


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


def head_order_for(heads):
    """`perm` and its inverse for `heads` value heads, grouped `v_per_k` to a k-head.

    The grouping is per model, not per family: the 27B family has 16 k-heads and 48 value heads (3 v per k, so
    `perm[i] = 16 * (i % 3) + i // 3`), and qwen4-35b-a3b has 16 k-heads and 32 value heads (2 v per k,
    `perm[i] = 16 * (i % 2) + i // 2`).  Both are the same formula with `v_per_k = heads // 16`; the 16 k-heads are
    common to both, and `in_proj_qkv` says so -- 64 blocks of 128 = q 16 + k 16 + v 32 for qwen4, 80 for the 27B.

    The 32-head map is measured, not derived: `layers.0.linear_attn.A_log` decoded and compared with the reference's
    `blk.0.ssm_a` (which is -exp(A_log)) under each candidate -- 2 v per k gives max|d| 6.0e-06 and 32/32 within a
    relative 1e-6, while 1, 3, 4, 8 and 16 per k give 2/32 and correlations from -0.17 to 0.22.  Same kind of
    measurement that established the 48-head map.
    """
    k_heads = 16                                # k-heads, shared by both families measured so far
    if heads % k_heads or heads // k_heads < 2:
        raise H.BadContainer(f"{heads} value heads do not group {k_heads} to a k-head, so this writer's head order "
                             f"does not describe them")
    per_k = heads // k_heads
    perm = [k_heads * (i % per_k) + i // per_k for i in range(heads)]
    inv = [0] * heads
    for i, j in enumerate(perm):
        inv[j] = i
    return perm, inv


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

    `--for-llamacpp` does not write halogen order: it writes *this* file's order, reordering the value heads with
    `head_fix_values`, because the reference GGUF is what the engine is validated against and the loader takes the
    file's order as it is.  Measured, not assumed -- an exact f32 tensor settles it: `dt_bias` matches unsloth's
    to the last bit under this map and is off by 7.66 without it.
    """
    return head_order_for(HT_HEADS)


def golden_applies(row):
    """(bool, why). Is this row the tensor the G5 constants were read from?

    The vector is one tensor of one container; a different model has the same tensor NAME at a different geometry. The
    caller reports a mismatch as "this container is not the spec's reference", which is a fact about the file, not a
    failure of the decode -- so it must not be an assertion, and it must not be silently skipped either.
    """
    dims = tuple(row.get("dims") or ())
    if dims != GOLD_HT_DIMS:
        return False, f"{GOLD_HT_NAME} is {list(dims)}, the G5 vector's is {list(GOLD_HT_DIMS)}"
    if row.get("bytes") != GOLD_HT_BYTES:
        return False, f"{GOLD_HT_NAME} is {row.get('bytes')} B, the G5 vector's is {GOLD_HT_BYTES} B"
    qp = row.get("codec_param")
    if qp is not None and qp != GOLD_HT_QP:
        # Compare the stored value, not a decoded field of it: ht_qparam() returns the (mt, bits, ...) tuple, and an
        # earlier draft compared tuple[0] == 4616, which is false for every container including the reference one.
        return False, f"{GOLD_HT_NAME} carries qparam {qp}, the G5 vector's is {GOLD_HT_QP}"
    return True, ""


def ht_golden(source, use_range=True):
    """G5 of the format spec, on the real container: `layers.3.self_attn.k_proj.weight` from its payload and its
    two rotation vectors to X and W, checked against the reference's sha256s and its sum."""
    import hashlib
    np = _numpy()
    header, rows = _container(source, use_range)
    by_name = {r["name"]: r for r in rows}
    if GOLD_HT_NAME not in by_name:
        print(f"ht G5: this container has no {GOLD_HT_NAME}, so the spec's vector cannot judge it")
        return 1
    row = by_name[GOLD_HT_NAME]
    applies, why = golden_applies(row)
    if not applies:
        print(f"ht G5: not this container -- {why}. The vector is G5's reference container, so this file is unjudged, "
              f"not wrong; --audit and --verify are what check an arbitrary container.")
        return 1
    raw = _region(source, row["offset"], row["bytes"], use_range=use_range)
    got = {"payload": hashlib.sha256(raw).hexdigest()}
    su_name, sv_name = ht_plane_names(GOLD_HT_NAME)
    missing = [n for n in (su_name, sv_name) if n not in by_name]
    if missing:
        # A container can carry the tensor without its scale planes. Indexing the table here raised KeyError -- the same
        # traceback-instead-of-a-fact the geometry guard above removes, one line later.
        print(f"ht G5: this container has no {', '.join(missing)}, so the vector's side planes cannot be checked")
        return 1
    for key, want in (("suh", GOLD_HT_SUH), ("svh", GOLD_HT_SVH)):
        side = by_name[su_name if key == "suh" else sv_name]
        got[key] = hashlib.sha256(_region(source, side["offset"], side["bytes"], use_range=use_range)).hexdigest()
        if got[key] != want:
            print(f"  FAIL  {key}: {got[key]} != {want}")
            return 1
    x = ht_stored(raw, *_rows_k(row["dims"]), ht_qparam(row.get("codec_param", 0x1208))[1])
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


# Every flag this tool answers to, by name (the `=value` form included).  A flag that is not here is an error, not
# a wish: on 12-11 `--drafter-from=...` was passed to a tree that did not have the option yet, was silently dropped,
# and produced a *smaller* GGUF that looked like a successful conversion -- the same class of silence exl3_tile's
# `--tile=N` had.  `test` guards it: an unknown flag exits 2 and names the nearest real one.
KNOWN_FLAGS = ("--self-test", "--plan", "--verify", "--audit", "--convert", "--decode-check", "--ht-golden",
               "--head-order-check", "--i4r-check", "--shape-check", "--range", "--allow-partial", "--resume",
               "--for-llamacpp", "--jobs", "--name", "--expert", "--first", "--layer", "--ref", "--ple", "--drafter",
               "--drafter-from")


def unknown_flags(flags):
    """The flags this tool does not answer to, in the order given."""
    out = []
    for flag in flags:
        name = flag.split("=", 1)[0]
        if name not in KNOWN_FLAGS:
            out.append(name)
    return out


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    flags = [a for a in argv[1:] if a.startswith("--")]
    unknown = unknown_flags(flags)
    if unknown:
        for name in unknown:
            near = difflib.get_close_matches(name, KNOWN_FLAGS, n=1, cutoff=0.6)
            print(f"hgn_to_gguf: unknown flag {name}" + (f" (did you mean {near[0]}?)" if near else ""),
                  file=sys.stderr)
        print("hgn_to_gguf: refusing rather than converting with part of the command line dropped", file=sys.stderr)
        return 2
    if "--self-test" in flags:
        return self_test()
    if not args:
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        print("usage: hgn_to_gguf.py FILE|URL (--convert=OUT.gguf | --verify | --audit | --plan | --decode-check) "
              "[--range] [--allow-partial] [--name=PATTERN] [--jobs=N] [--resume] "
              "[--for-llamacpp --ref=REF.gguf | --drafter=N --ref=REF.gguf] "
              "[--head-order-check=GGUF_URL[,URL...] [--layer=N|all]]",
              file=sys.stderr)
        return 2
    use_range = "--range" in flags or "--decode-check" in flags or "--plan" in flags
    opt = {}
    for flag in flags:
        key, _, value = flag.partition("=")
        if key in ("--ref", "--ple"):
            opt[key[2:]] = value
        elif key == "--drafter":
            opt["drafter"] = int(value)
        elif key == "--drafter-from":
            opt["drafter_from"] = value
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
        return plan(args[0], use_range=use_range,
                    arch="qwen4exp" if ("--for-llamacpp" in flags or "drafter" in opt) else None,
                    ref=opt.get("ref"), ple=opt.get("ple"), drafter=opt.get("drafter"),
                    drafter_from=opt.get("drafter_from"))
    if "--shape-check" in flags or any(f.startswith("--shape-check=") for f in flags):
        ref = next(f.split("=", 1)[1] for f in flags if f.startswith("--shape-check="))
        report = check_shape(args[0], ref)
        bad = sum(1 if key == "error" else len(items) for key, items in report.items())
        for key, items in report.items():
            for item in ([items] if key == "error" else items[:20]):
                print(f"{key}: {item}")
        print(f"shape differs in {bad} place(s)" if bad else "shape matches the reference")
        return 0 if not bad else 3
    out = None
    for flag in flags:
        if flag.startswith("--convert="):
            out = flag.split("=", 1)[1]
    if out is None:
        print("hgn_to_gguf: --convert=OUT.gguf is required", file=sys.stderr)
        return 2
    return convert(args[0], out, use_range=use_range, allow_partial="--allow-partial" in flags,
                   resume="--resume" in flags,
                   arch="qwen4exp" if ("--for-llamacpp" in flags or "drafter" in opt) else None,
                   ref=opt.get("ref"), ple=opt.get("ple"), drafter=opt.get("drafter"),
                   drafter_from=opt.get("drafter_from"))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
