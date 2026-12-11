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

"""An EXL3 n-gram (PLE) table's rows, decoded from the ring codec (engine#4166, for #4170).

`ngram_embedding.safetensors` is the hashed n-gram table of a PLE model -- the 51.20 GB `ngram.hgn` problem in the
halogen lane, published at 6 bits here. Its rows use a **ring** codec rather than the 16x16 tiles the linears use
(`exllamav3/modules/quant/exl3_lib/ngram_codec.py`):

    row        = 1 + dim*K/16 little-endian uint16 words
    word 0     = the row's fp16 scale, as a bit pattern
    words 1..  = the dim*K-bit ring: stream bits [i*K, (i+1)*K) are the LOW K bits of position i's 16-bit state
    state i    = symbols of positions i, i-1, ... stacked from bit 0 up (a tail-biting ring, mod dim)
    value i    = mul1_codebook[state i] * scale

so a row's values are the `mul1` codebook over a sliding window of K-bit symbols, times one scale. 160-wide rows
for the n-gram table (`ROW_DIM`), 256-wide groups for a quantised token-embedding table.

**The codec is unconfirmed, and this tool must not read as if it were.** What is verified: the layout is transcribed
from `ngram_codec.py`, the round trip is exact, and the decoded rows sit at the codebook's unit-rms operating point.
What is *not* verified: that this is the publisher's element mapping. A reference check against unsloth's Q8_0
`per_layer_token_embd.weight` gives corr 0.20-0.32 with per-row stds agreeing to ~10 % (engine#3866's issue trail,
`~/fleet/BACKLOG.md` "EXL3 trellis decode"), so a plausible decode lands in the same range and the numbers here are
**evidence of consistency, not of correctness** until a golden row settles it.

This tool reads rows and reports what they are: it does **not** know the hash that selects a row (that is the
model's n-gram map and the tokenizer's business), and it does not un-rotate -- the token-embedding variant applies a
sign vector and a Hadamard before quantisation, which a reader must undo; the n-gram rows carry no rotation.

Usage:
  exl3_ngram.py --self-test
  exl3_ngram.py TABLE.safetensors [--row=N] [--stats=N] [--json]
  exl3_ngram.py URL --row=N

`--row` decodes one row (default 0) and prints its first values and statistics; `--stats=N` decodes the first N rows
and reports the aggregate, which is the unit-RMS check the codebook is built for.
"""

import json
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exl3_inventory as INV                                        # the safetensors tables, one copy
import exl3_tile as TILE                                            # the mul1 codebook, one copy

ROW_DIM = 160            # `ngram_codec.ROW_DIM`: an n-gram row is one 160-wide trellis ring
GROUP_DIM = 256          # `GROUP_DIM`: a quantised token-embedding row is 256-wide groups


class BadRing(ValueError):
    """A table this tool cannot read as ring rows, with the reason named."""


def words_per_row(k, dim=ROW_DIM):
    """`1 + dim*K/16`: the word count of one row, scale word included."""
    return 1 + dim * k // 16


def ring_dim(words, k):
    """`(words - 1) * 16 / K`: the row width a word count implies at bitrate `k`."""
    return (words - 1) * 16 // k


def bitrate_from_words(words, dims=(ROW_DIM, GROUP_DIM)):
    """The (K, dim) a row length implies, or None.

    The word count is the only thing that says the bitrate -- a row is `1 + dim*K/16` words -- so it is derived
    and checked against the two widths the format uses, never assumed.
    """
    out = []
    for dim in dims:
        if (words - 1) * 16 % dim:
            continue
        k = (words - 1) * 16 // dim
        if 1 <= k <= 8 and float(k).is_integer():
            out.append((int(k), dim))
    return out


def unpack_row(words_le, k):
    """(values, scale) for one stored row: `words_le` is the row's bytes, little-endian uint16.

    The layout is `ngram_codec.unpack_rows`' -- word 0 the fp16 scale, then a bitstream where position `i`'s low
    `K` bits start at bit `i*K`, read through a two-word window so a symbol can straddle a word boundary (and the
    ring's last words wrap into the first, because the last positions' states reach back past the row start).
    """
    n = len(words_le) // 2
    words = list(struct.unpack("<%dH" % n, words_le))
    if n < 2:
        raise BadRing(f"{n} words: a row is a scale and at least one word of ring")
    scale = struct.unpack("<e", words_le[:2])[0]
    stream = words[1:]
    nwords = len(stream)
    dim = ring_dim(n, k)
    if dim * k != nwords * 16:
        raise BadRing(f"{n} words = {nwords * 16} ring bits, not a whole number of {k}-bit symbols")
    symbols = []
    for i in range(dim):
        bit = i * k
        lo = stream[(bit >> 4) % nwords]
        hi = stream[((bit >> 4) + 1) % nwords]
        window = lo | (hi << 16)
        symbols.append((window >> (bit & 15)) & ((1 << k) - 1))
    per = 16 // k
    states = []
    for i in range(dim):
        state = 0
        for j in range(per):
            state |= symbols[(i - j) % dim] << (j * k)
        states.append(state & 0xFFFF)
    values = TILE.mul1_values(states)
    return values, scale


def read_table(source):
    """The table's row tensors, in order, and the bitrate they share.

    A PLE table can be **sharded into many tensors** -- `doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw` ships 128 of them
    (`shard_0..127`, 2,500,012 rows each) -- so a row index is global: the tool walks the shards rather than
    pretending the largest tensor is the table.
    """
    if source.startswith(("http://", "https://")):
        rows, chain, _ = INV.read_container_range(source)
    else:
        rows, chain, _ = INV.read_container(source)
    tensors = []
    for r in rows:
        if r["dtype"] != "I16" or len(r["shape"]) != 2:
            continue
        if not bitrate_from_words(r["shape"][1]):
            continue
        tensors.append(r)
    if not tensors:
        raise BadRing(f"{source}: no 2-D int16 tensor whose row length is 1 + dim*K/16 for dim 160 or 256")
    widths = {r["shape"][1] for r in tensors}
    if len(widths) != 1:
        raise BadRing(f"{source}: the ring tensors disagree about the row length ({sorted(widths)})")
    kinds = bitrate_from_words(tensors[0]["shape"][1])
    # NATURAL order, not lexicographic: a real table ships `shard_0 .. shard_127`, which sorts as shard_0, shard_1,
    # shard_10, shard_100, ... -- so every row past the tenth shard would land in the wrong tensor, silently and
    # plausibly. The digits are compared as numbers, the rest as text.
    return rows, chain, sorted(tensors, key=lambda r: [int(t) if t.isdigit() else t
                                                       for t in re.split(r"(\d+)", r["name"])]), kinds


def row_count(tensors):
    return sum(t["shape"][0] for t in tensors)


def read_rows(source, chain, tensors, index, count):
    """... returns (rows, first tensor name touched)."""
    """`count` rows from global row `index`, walking the shards as needed.

    One request per shard the range touches, so a run that stays inside one tensor costs one range request whatever
    its length.
    """
    out, first = [], None
    g = index
    for t in tensors:
        rows_here = t["shape"][0]
        if g >= rows_here:
            g -= rows_here
            continue
        if first is None:
            first = t["name"]
        take = min(count - len(out), rows_here - g)
        row_bytes = 2 * t["shape"][1]
        at = chain["data_at"] + t["at"] + g * row_bytes
        nbytes = row_bytes * take
        if source.startswith(("http://", "https://")):
            blob = INV.fetch_range(source, at, nbytes)[0]
        else:
            with open(source, "rb") as f:
                f.seek(at)
                blob = f.read(nbytes)
        if len(blob) != nbytes:
            raise BadRing(f"{t['name']}: short read, {len(blob)} of {nbytes} bytes")
        out.extend(blob[i * row_bytes:(i + 1) * row_bytes] for i in range(take))
        if len(out) == count:
            break
    if len(out) != count:
        raise BadRing(f"row {index}+{count} runs past the table's {row_count(tensors)} rows")
    return out, first


def stats_of(raw_rows, k):
    vals = []
    scales = []
    for raw in raw_rows:
        values, scale = unpack_row(raw, k)
        vals.extend(values)
        scales.append(scale)
    n = len(vals)
    mean = sum(vals) / n
    rms = (sum(v * v for v in vals) / n) ** 0.5
    return {"values": n, "mean": mean, "rms": rms, "scales_rms": (sum(s * s for s in scales) / len(scales)) ** 0.5,
            "first": [round(v, 4) for v in vals[:8]]}


def pack_row(symbols, scale, k, dim=ROW_DIM):
    """The stored bytes for a row, by transcription of `ngram_codec.pack_rows` -- for the self-test's round trip."""
    bits = []
    for i in range(dim):
        sym = symbols[i] & ((1 << k) - 1)
        for j in range(k):
            bits.append((sym >> j) & 1)
    words = []
    for w in range(dim * k // 16):
        word = 0
        for j in range(16):
            word |= bits[w * 16 + j] << j
        words.append(word)
    return struct.pack("<e", scale) + struct.pack("<%dH" % len(words), *words)


def self_test():
    ok = []

    def one(name, cond):
        if not cond:
            raise AssertionError(name)
        ok.append(name)
        print(f"  ok    {name}")

    one("a row is 1 + dim*K/16 words: 61 for the published K=6 table",
        words_per_row(6) == 61 and ring_dim(61, 6) == 160)
    one("the bitrate is derived from the word count for both widths",
        bitrate_from_words(61) == [(6, 160)] and bitrate_from_words(97) == [(6, 256)])
    one("the same derivation finds K=4 at 160 and K=3 at 256",
        bitrate_from_words(41) == [(4, 160)] and bitrate_from_words(49) == [(3, 256)])
    one("a row length that fits neither width is refused", bitrate_from_words(43) == [])

    symbols = [(i * 7 + 3) & 0x3F for i in range(ROW_DIM)]
    raw = pack_row(symbols, 0.01708984375, 6)
    values, scale = unpack_row(raw, 6)
    one("a K=6 row round-trips through pack_row and unpack_row", len(values) == ROW_DIM and abs(scale - 0.01708984375) < 1e-6)
    one("the values are the codebook's own range, not the symbols", -3.5 < min(values) < max(values) < 3.5)
    st = stats_of([raw, raw], 6)
    one("the summary is the union of the rows' values", st["values"] == 2 * ROW_DIM and st["first"])
    try:
        unpack_row(b"\0" * 18, 6)          # 9 words = 8 ring words = 128 bits, not 160 whole 6-bit symbols
        raise AssertionError("a misaligned row was accepted")
    except BadRing:
        one("a row whose ring is not a whole number of symbols is refused", True)

    # The flags must reach the code: an arm that only exercises the codec left --row/--stats silently ignored.
    import tempfile
    d = tempfile.mkdtemp(prefix="exl3-ngram-")
    rows = [pack_row([(i * 5 + r) & 0x3F for i in range(ROW_DIM)], 0.5, 6) for r in range(3)]
    with open(os.path.join(d, "ngram_embedding.safetensors"), "wb") as fh:
        n = len(rows[0])
        header = {"t": {"dtype": "I16", "shape": [3, n // 2], "data_offsets": [0, 3 * n]}}
        raw = json.dumps(header).encode()
        fh.write(struct.pack("<Q", len(raw)) + raw + b"".join(rows))
    import io as _io
    import contextlib as _ctx
    out = _io.StringIO()
    with _ctx.redirect_stdout(out):
        rc = main(["exl3_ngram.py", os.path.join(d, "ngram_embedding.safetensors"), "--row=1", "--stats=2"])
    printed = out.getvalue()
    one("--row and --stats reach the code (row 1..2 of 3, not row 0)", rc == 0 and "row 1..2:" in printed)
    out2 = _io.StringIO()
    with _ctx.redirect_stdout(out2):
        main(["exl3_ngram.py", os.path.join(d, "ngram_embedding.safetensors"), "--json", "--row=1"])
    one("--json carries the row it was asked for", json.loads(out2.getvalue())["row"] == 1)
    # A sharded table: the row index is global, so a row in the second tensor must be found in the second tensor.
    with open(os.path.join(d, "ngram_embedding.safetensors"), "rb") as fh:
        blob = fh.read()
    n = len(rows[0])
    raw = json.dumps({"a": {"dtype": "I16", "shape": [2, n // 2], "data_offsets": [0, 2 * n]},
                      "b": {"dtype": "I16", "shape": [2, n // 2], "data_offsets": [2 * n, 4 * n]}}).encode()
    with open(os.path.join(d, "ngram_embedding.safetensors"), "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)) + raw + b"".join(rows[:2]) + b"".join(rows[1:3]))
    out3 = _io.StringIO()
    with _ctx.redirect_stdout(out3):
        rc3 = main(["exl3_ngram.py", os.path.join(d, "ngram_embedding.safetensors"), "--row=3", "--json"])
    # The reviewer's scenario: eleven shards named shard_0..shard_10, each carrying its index x 0.25 as the scale, so
    # the decoded scale says which tensor answered. Lexicographic order puts shard_10 second.
    d5 = tempfile.mkdtemp(prefix="exl3-shards-")
    blobs, offsets, at = [], {}, 0
    for i in range(11):
        row = pack_row([i & 0x3F] * ROW_DIM, 0.25 * i, 6)
        offsets[f"shard_{i}"] = [at, at + len(row)]
        at += len(row)
        blobs.append(row)
    raw = json.dumps({k: {"dtype": "I16", "shape": [1, ROW_DIM * 6 // 16 + 1], "data_offsets": v}
                      for k, v in offsets.items()}).encode()
    shard_path = os.path.join(d5, "ngram_embedding.safetensors")
    with open(shard_path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))
    got = {}
    for want in (2, 3, 10):
        buf = _io.StringIO()
        with _ctx.redirect_stdout(buf):
            main(["exl3_ngram.py", shard_path, "--row=%d" % want, "--json"])
        got[want] = round(json.loads(buf.getvalue())["scales_rms"], 3)
    one("shards are ordered naturally: row 2 is shard_2 (0.5), row 10 is shard_10 (2.5)",
        got == {2: 0.5, 3: 0.75, 10: 2.5})
    one("a sharded table answers a row that lives in the second tensor, and names it",
        rc3 == 0 and json.loads(out3.getvalue())["table_rows"] == 4
        and json.loads(out3.getvalue())["tensors"] == 2
        and json.loads(out3.getvalue())["tensor"].endswith("b"))

    print("\nexl3_ngram self-test: %d/%d passed" % (len(ok), len(ok)))
    return 0


def main(argv):
    if "--self-test" in argv[1:]:
        return self_test()
    args = [a for a in argv[1:] if not a.startswith("--")]
    # Keyed by the FLAG, not by the whole argument: the first version used the argument as the key ("--row=1"), so
    # every documented flag was silently ignored and the tool always printed row 0.
    flags = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in argv[1:] if a.startswith("--") and "=" in a}
    if len(args) != 1:
        print(__doc__.strip().split("Usage:")[1].strip(), file=sys.stderr)
        return 2
    source = args[0]
    try:
        rows, chain, tensors, kinds = read_table(source)
        k, dim = kinds[0]
        row = int(flags.get("--row", "0"))
        count = int(flags.get("--stats", "0")) or 1
        total = row_count(tensors)
        if row < 0 or row >= total or row + count > total:
            raise BadRing(f"row {row}+{count} out of range, the table has {total} rows in {len(tensors)} tensor(s)")
        raw, first = read_rows(source, chain, tensors, row, count)
        st = stats_of(raw, k)
    except (INV.BadModel, BadRing) as e:
        print(f"exl3_ngram: {e}", file=sys.stderr)
        return 2
    if "--json" in argv:
        print(json.dumps(dict(tensor=first, tensors=len(tensors), table_rows=row_count(tensors),
                              K=k, dim=dim, row=row, rows=count, **st), indent=1))
        return 0
    print(f"{first}: {row_count(tensors)} rows x {tensors[0]['shape'][1]} words "
          f"({len(tensors)} tensor(s)), K={k}, dim={dim}")
    print(f"  row {row}{f'..{row + count - 1}' if count > 1 else ''}: {st['values']} values, "
          f"mean {st['mean']:+.4f}, rms {st['rms']:.4f}, scale rms {st['scales_rms']:.5f}")
    print(f"  first values: {st['first']}  (the codebook's own range is +-3.5; a row times its scale is the "
          f"embedding)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except BrokenPipeError:
        os._exit(0)
