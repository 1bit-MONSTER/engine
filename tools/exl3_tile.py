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

"""One EXL3 trellis tile, unpacked: the converter's first primitive (engine#4166).

A trellis tile is 256 weights at `K` bits each, stored as `16*K` uint16 words (`exllamav3_ext/quant/pack.cu`).
`tools/exl3_inventory.py` reports how many of those there are and why; this tool turns one of them into the 256
K-bit symbols the codebook is indexed by, and prints what the `mul1` codebook makes of them.

The layout is read from `pack_trellis_kernel` (`pack.cu:10-57`), which is 16 threads over 16 spans:

    span t           weights 16t .. 16t+15, in the K words at [K*t, K*(t+1)) -- K bits a weight, word aligned,
                     so a span decodes without touching the rest of the tile
    inside a span    MSB-first: a 32-bit buffer starts at k = 32 and each weight does
                     v = symbol & ((1 << K) - 1); k -= K; buf |= v << k, emitting `buf >> 16` when k <= 16
                     (then buf <<= 16; k += 16) -- so only the LOW K bits of a 16-bit state are carried and the
                     rest of the state is the ring over preceding positions
    before the store SWAP16 on every 32-bit pair, so the file's int16 sequence has each adjacent pair exchanged;
                     a reader swaps them back (the unpack kernel reads the stored form as uint32 directly, which is
                     the same statement)

Two things this tool deliberately does NOT claim:

1. That the layout is confirmed against ExLlamaV3's own kernel. It is read from `pack.cu`; the round trip below
   proves a reader and a writer that agree with that reading are inverse, and the real-data path proves the fetch
   and decode run, but only their `unpack_trellis` on the same bytes settles bit equality.
2. The matrix position of a tile and the scales. The encoder permutes a tile's 256 values by `tensor_core_perm`
   (`exl3_lib/quantize.py:713`), and applies `suh`/`svh` and a 128-point Hadamard around the decode; none of that
   is here. This tool stops at symbols and codebook values, in tile-stream order.

Usage:
  exl3_tile.py --self-test
  exl3_tile.py URL TENSOR [--tile=N] [--shard-at=BYTES]
  exl3_tile.py MODEL.safetensors TENSOR [--tile=N]

`TENSOR` is the tensor name as the inventory prints it (`…experts.0.down_proj.trellis`). `--tile=N` picks the
tile by its flat index in the tensor's first two dims (row-major), default 0.
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exl3_inventory as INV                                        # the safetensors tables, one copy

TILE = 16
TILE_WEIGHTS = TILE * TILE


class BadTile(ValueError):
    """A tile that cannot be unpacked, or a request that does not name one."""


def pack_tile(symbols, k):
    """256 symbols to the bytes `pack_trellis_kernel` writes, for a bitrate `k`.

    A transcription of the kernel's 16-thread loop, kept so the reader below has something that fails when it
    drifts: the span split, the MSB-first buffer and the pair swap are the three things a decoder can get wrong
    and still produce plausible numbers.
    """
    if len(symbols) != TILE_WEIGHTS:
        raise BadTile(f"a tile is {TILE_WEIGHTS} weights, got {len(symbols)}")
    if not (1 <= k <= 8):
        raise BadTile(f"bitrate {k}: pack_trellis_kernel is instantiated for 1..8")
    words = [0] * (TILE * k)
    span_bits = 16 * k
    mask = (1 << k) - 1
    for t in range(TILE):
        # The kernel's 32-bit buffer, kept in a Python int: what matters is where each symbol lands. The buffer
        # starts at k = 32 and each symbol goes in at the top of what is left, so the span is one MSB-first
        # big-endian bitstring of 16 * k bits -- which is what this builds directly.
        stream = 0
        for n in range(TILE):
            stream = (stream << k) | (int(symbols[t * TILE + n]) & mask)
        for w in range(k):
            shift = span_bits - (w + 1) * 16
            words[t * k + w] = (stream >> shift) & 0xFFFF if shift >= 0 else (stream << -shift) & 0xFFFF
    # SWAP16 on each 32-bit pair, in little-endian memory: the two words of each pair exchange places.
    out = bytearray()
    for i in range(0, len(words), 2):
        out += struct.pack("<HH", words[i + 1], words[i])
    return bytes(out)


def unpack_tile(blob, k):
    """The 256 symbols of one stored tile, by the reading described above."""
    words = list(struct.unpack("<%dH" % (TILE * k), blob))
    if len(words) != TILE * k:
        raise BadTile(f"a K={k} tile is {TILE * k} words ({2 * TILE * k} bytes), got {len(blob)} bytes")
    # Undo the packer's SWAP16: the two words of every 32-bit pair are exchanged in the stored form.
    logical = [0] * len(words)
    for i in range(0, len(words), 2):
        logical[i], logical[i + 1] = words[i + 1], words[i]
    symbols = []
    for t in range(TILE):
        stream = 0
        for w in range(k):
            stream = (stream << 16) | logical[t * k + w]
        span_bits = 16 * k
        for n in range(TILE):
            shift = span_bits - (n + 1) * k
            symbols.append((stream >> shift) & ((1 << k) - 1))
    return symbols


def states_of(symbols, k):
    """The 16-bit trellis state each position indexes the codebook with.

    A state carries the last `16 // k` symbols, the newest in the low bits -- the same ring the format uses for
    its embedding rows (`exl3_lib/ngram_codec.py:unpack_rows`: "state i stacks the symbols of positions i, i-1, ...
    from bit 0 up"). For a half-integer bitrate the step alternates KA and KA+1 bits (mask 0xAAAA), which this
    tool does not implement: it refuses those before reaching here.
    """
    per = 16 // k
    out = []
    for i in range(len(symbols)):
        state = 0
        for j in range(per):
            state |= (symbols[(i - j) % len(symbols)]) << (j * k)
        out.append(state & 0xFFFF)
    return out


def mul1_values(states):
    """The `mul1` codebook: f16((1024 + byte-sum(state * 0x83DCD12D)) * 0x1eee + 0xc931), one rounding.

    `hgn_to_gguf.ht_codebook` decodes halogen's `ht` with this same table; `--codebook-check` in
    `tools/exl3_inventory.py` shows the two transcriptions agree over all 65536 states.
    """
    k_inv = struct.unpack("<e", bytes.fromhex("ee1e"))[0]
    k_bias = struct.unpack("<e", bytes.fromhex("31c9"))[0]
    out = []
    for s in states:
        prod = (s * 0x83DCD12D) & 0xFFFFFFFF
        b = (prod & 0xFF) + ((prod >> 8) & 0xFF) + ((prod >> 16) & 0xFF) + ((prod >> 24) & 0xFF)
        out.append(struct.unpack("<e", struct.pack("<e", (1024.0 + b) * k_inv + k_bias))[0])
    return out


def tile_bytes(k):
    return 2 * TILE * k


def fetch_tile(source, tensor, tile=0):
    """(symbols, k) for one tile of one tensor, from a local file or by HTTP range request."""
    if source.startswith(("http://", "https://")):
        rows, chain, _ = INV.read_container_range(source)
        reader = lambda off, n: INV.fetch_range(source, off, n)[0]
    else:
        rows, chain, _ = INV.read_container(source)
        def reader(off, n):
            with open(source, "rb") as f:
                f.seek(off)
                return f.read(n)
    row = next((r for r in rows if r["name"] == tensor), None)
    if row is None:
        # The likeliest mistake is a truncated or renamed tensor: offer the names that share the longest prefix.
        def shared(n):
            i = 0
            while i < min(len(n), len(tensor)) and n[i] == tensor[i]:
                i += 1
            return i
        best = sorted((r["name"] for r in rows), key=shared, reverse=True)[:3]
        near = [n for n in best if shared(n) > len(tensor) // 2] or best[:1]
        raise BadTile(f"{source}: no tensor named {tensor}" + (f" (nearest: {', '.join(near)})" if near else ""))
    if row["dtype"] != "I16" or len(row["shape"]) != 3:
        raise BadTile(f"{tensor}: {row['dtype']} {row['shape']} is not a trellis (int16, 3-D)")
    if tensor.endswith(tuple(f".{p}" for p in ("suh", "svh", "su", "sv", "bias", "mcg", "mul1"))):
        raise BadTile(f"{tensor}: not a trellis")
    tiles_rows, tiles_cols, words = row["shape"]
    if words % TILE:
        raise BadTile(f"{tensor}: {words} words a tile is not a whole 16*K")
    k = words // TILE
    if not (1 <= k <= 8) or float(k) != int(k):
        raise BadTile(f"{tensor}: bitrate {words / TILE:g} is not an integer 1..8")
    k = int(k)
    ntiles = tiles_rows * tiles_cols
    if not (0 <= tile < ntiles):
        raise BadTile(f"{tensor}: tile {tile} out of range, the tensor has {ntiles}")
    off = chain["data_at"] + row["at"] + tile * tile_bytes(k)
    blob = reader(off, tile_bytes(k))
    if len(blob) != tile_bytes(k):
        raise BadTile(f"{tensor}: short read, {len(blob)} of {tile_bytes(k)} bytes")
    return unpack_tile(blob, k), k, {"tensor": tensor, "tile": tile, "tiles": [tiles_rows, tiles_cols],
                                     "K": k, "at": off}


def self_test():
    """Round-trip every bitrate the kernel instantiates, and pin the layout with two literal vectors.

    The round trip proves a reader and a writer that both follow the reading above are inverse. The literal
    vectors are what a *regression* in the reading fails on, since a wrong bit order or a missing pair swap still
    round-trips against itself.
    """
    ok = []

    def one(name, cond):
        if not cond:
            raise AssertionError(name)
        ok.append(name)
        print(f"  ok    {name}")

    # K=1: each span's 16 symbols are 16 bits, one word; the pair swap is the only reordering left.
    sym = [(i * 7 + 1) & 1 for i in range(TILE_WEIGHTS)]
    blob = pack_tile(sym, 1)
    one("K=1 packs to 16 words and unpacks back", unpack_tile(blob, 1) == sym and len(blob) == 32)
    # The pair swap is observable: the stored words are the logical ones with each adjacent pair exchanged.
    logical1 = [sum(sym[t * TILE + n] << (15 - n) for n in range(TILE)) for t in range(TILE)]
    stored1 = list(struct.unpack("<16H", blob))
    one("K=1: each stored word pair is the logical pair exchanged",
        all(stored1[2 * i] == logical1[2 * i + 1] and stored1[2 * i + 1] == logical1[2 * i] for i in range(8)))

    # K=4, the bitrate of the experts in the published models: 64 words = 128 B a tile.
    sym4 = [((i * 5) ^ (i >> 3)) & 0xF for i in range(TILE_WEIGHTS)]
    blob4 = pack_tile(sym4, 4)
    one("K=4 packs to 64 words (128 B) and unpacks back",
        unpack_tile(blob4, 4) == sym4 and len(blob4) == 128)

    # A literal: the first span of sixteen 4-bit symbols 0..15 is 0x0123456789ABCDEF, MSB-first, in two words.
    one("K=4: the first span of symbols 0..15 is the MSB-first word pair 0x0123 0x4567 0x89AB 0xCDEF",
        pack_tile(list(range(16)) + [0] * (TILE_WEIGHTS - 16), 4)[:8]
        == struct.pack("<HHHH", 0x4567, 0x0123, 0xCDEF, 0x89AB))

    # Every instantiated bitrate round-trips, and the length is 32*K bytes.
    good = all(unpack_tile(pack_tile([(i * 3 + k) & ((1 << k) - 1) for i in range(TILE_WEIGHTS)], k), k)
               == [(i * 3 + k) & ((1 << k) - 1) for i in range(TILE_WEIGHTS)] for k in range(1, 9))
    one("bitrates 1..8 all round-trip, each at 32*K bytes", good)

    # States: K=4 carries the last four symbols, newest in the low bits.
    st = states_of(list(range(16)) + [0] * (TILE_WEIGHTS - 16), 4)
    one("K=4: position 4's state is symbols 4,3,2,1 with the newest in the low bits",
        st[4] == 4 | (3 << 4) | (2 << 8) | (1 << 12))
    one("K=8: a state is the previous two symbols, newest low",
        states_of(list(range(8)) + [0] * 8, 8)[2] == 2 | (1 << 8))

    # The codebook: bounded, zero-centred, and the value of state 0 is the table's own bias.
    vals = mul1_values(list(range(4096)))
    one("mul1 values sit inside +-3.5 and are not all equal", -3.5 < min(vals) and max(vals) < 3.5
        and len(set(vals)) > 100)
    one("state 0 decodes to the codebook's bias end (-10.3828 * 0.006767 + ... is inside the range)",
        -3.5 < mul1_values([0])[0] < 0.0)

    # The CLI, which nothing above touches: every arm here calls `fetch_tile()` (or the codebook) directly, so the flag
    # parser was never exercised -- and it keyed the dict by the whole token (`{"--tile=2": "2"}`), so `flags.get("--tile")`
    # always missed and EVERY request decoded tile 0, printing numbers that looked plausible. A 2x2-tile container is
    # enough to tell the tiles apart, because each tile's bytes are distinct.
    import contextlib
    import io
    import json
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        rows_fix, cols_fix, k_fix = 2, 2, 4
        blob = b"".join(bytes([t + 1]) * tile_bytes(k_fix) for t in range(rows_fix * cols_fix))
        head = json.dumps({"w": {"dtype": "I16", "shape": [rows_fix, cols_fix, TILE * k_fix],
                                 "data_offsets": [0, len(blob)]}}, separators=(",", ":")).encode()
        head += b" " * (-len(head) % 8)
        fix = os.path.join(td, "tiles.safetensors")
        with open(fix, "wb") as f:
            f.write(struct.pack("<Q", len(head)) + head + blob)

        def run(*extra):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(["exl3_tile", fix, "w", *extra])
            return rc, buf.getvalue()

        rc0, out0 = run()
        one("no flag still decodes tile 0", rc0 == 0 and "tile 0 of 2x2" in out0)
        rc2, out2 = run("--tile=2")
        one("--tile=2 decodes tile 2, not tile 0", rc2 == 0 and "tile 2 of 2x2" in out2)
        rc3, out3 = run("--tile=3")
        one("--tile=3 decodes the last tile", rc3 == 0 and "tile 3 of 2x2" in out3)
        one("the tiles are different tiles: 2's symbols are not 0's",
            [ln for ln in out2.splitlines() if "symbols" in ln] != [ln for ln in out0.splitlines() if "symbols" in ln])
        rc4, _ = run("--tile=4")
        one("--tile=4 is refused by the range check, so the number reached fetch_tile", rc4 == 2)
        rc5, _ = run("--tile=x")
        one("a non-numeric tile is a usage answer, not a traceback", rc5 == 2)

    # The parser on its own, so a wiring regression and a parser regression are told apart (the four arms below are from
    # the duplicate PR #4268, whose `parse_flags()` shape this branch now carries).
    one("flags: --tile=3 keys by the flag", parse_flags(["--tile=3"]) == {"--tile": "3"})
    one("flags: flags.get('--tile') finds it", parse_flags(["--tile=3"]).get("--tile", "0") == "3")
    one("flags: no flag means the default", parse_flags([]).get("--tile", "0") == "0")
    one("flags: a path argument is not a flag", parse_flags(["a.safetensors"]).get("--tile", "0") == "0")

    print(f"\nexl3_tile self-test: {len(ok)}/{len(ok)} passed")
    return 0


def parse_flags(argv):
    """{flag: value} for the `--flag=value` tokens in argv; anything else is left to the caller.

    Keyed by the FLAG ("--tile"), never by the whole token ("--tile=3"): keying by the token made every
    `flags.get("--tile")` return None, so the option was accepted and ignored (BACKLOG, fixed 12-11).
    """
    return {a.split("=", 1)[0]: a.split("=", 1)[1] for a in argv if a.startswith("--") and "=" in a}


def main(argv):
    if "--self-test" in argv[1:]:
        return self_test()
    args = [a for a in argv[1:] if not a.startswith("--")]
    # Keyed by the flag name, not by the whole token: `{a: a.split("=", 1)[1] ...}` gives `{"--tile=2": "2"}`, so every
    # `flags.get("--tile")` missed and the tool decoded tile 0 for any request -- the same one-line bug #4229 fixed in
    # exl3_ngram.py, hidden here because the self-test drove `fetch_tile()` directly and never `main()`.
    flags = parse_flags(argv[1:])
    if len(args) != 2:
        print(__doc__.strip().split("Usage:")[1].strip(), file=sys.stderr)
        return 2
    source, tensor = args
    try:
        tile = int(flags.get("--tile", "0"))
    except ValueError:
        # Now that the flag parses it can also be wrong; say so instead of a traceback.
        print(f"exl3_tile: --tile={flags['--tile']!r} is not a number", file=sys.stderr)
        return 2
    try:
        symbols, k, where = fetch_tile(source, tensor, tile)
    except BadTile as e:
        print(f"exl3_tile: {e}", file=sys.stderr)
        return 2
    states = states_of(symbols, k)
    vals = mul1_values(states)
    rms = (sum(v * v for v in vals) / len(vals)) ** 0.5
    print(f"{where['tensor']} tile {where['tile']} of {where['tiles'][0]}x{where['tiles'][1]} "
          f"(K={k}, {tile_bytes(k)} B at offset {where['at']})")
    print(f"  symbols  {symbols[:24]}{' ...' if len(symbols) > 24 else ''}")
    print(f"  states   {[hex(s) for s in states[:6]]} ... {len(set(states))} distinct of {len(states)}")
    print(f"  values   {[round(v, 4) for v in vals[:8]]}")
    print(f"  stats    min {min(vals):.3f} max {max(vals):.3f} rms {rms:.4f} "
          f"(the codebook is built for unit rms at these scales)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except BrokenPipeError:            # `| head`: a closed reader is not an error worth a traceback
        os._exit(0)
