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

"""EXL3 S0 CPU reference decoder / test oracle (engine-tree oracle).

EXL3 (ExLlamaV3's quantised weight format, MIT, Copyright (c) 2025 Turboderp) stores a linear as
16x16 trellis tiles (`trellis` int16, shape `(in/16, out/16, 16*K)`), fp16 per-channel side
scales (`suh` on in, `svh` on out), and a codebook marker (`mcg` / `mul1`; absent = 3INST). This
module is the CPU oracle the native kernels are checked against; it is not the product hot path.

The format arithmetic here was written from the public format description and is cross-checked
bit-for-bit against ExLlamaV3's MIT-licensed independent reference (`tests/testlib/trellis.py`,
pin `4a6d9e2255f475bad2dee41a3e07c7e6783f3733`); no ExLlamaV3 source text was copied.

What is covered:
  - codebooks 3INST / MCG / MUL1, each one fp16 rounding (MUL1's fp16 multiply-add matches the
    reference's single rounding);
  - integer K=1..8 and half rates 1.5..7.5 (D(i) = KA + bit(i, 0xAAAA); ring bitstream);
  - packed tile bit order, SWAP16 word pairs, tail-biting 16-bit windows, tile_perm placement;
  - dense dequant: `W = diag(suh) H W_hat H diag(svh)`, H = 128-point normalized Sylvester
    Hadamard per 128 block, orientation `(in_features, out_features)`;
  - legacy packed sign scales (`su`/`sv` int16 bitfields -> +/-1) so old checkpoints decode too.

Public oracle API (numpy):
    dequant(trellis, suh, svh, K, codebook) -> W (float64, shape (in, out))
    dequant_rotated(trellis, K, codebook) -> W_hat (float16, tiled/unrotated weight)
    (codebook fp16 bits, windows, tiles and dequant_rotated are bit-exact vs the reference; dense
    float64 agrees to <1e-15 relative -- only float reduction order differs)
    unpack_windows(trellis, K) -> uint16 (..., 256) codebook windows per tile
    unpack_legacy_scale(bitfield, n=None) -> float16 +/-1 signs

Coverage of the self-test: all 3 codebook x 15 bitrate pairs (K=1..8 and half 1.5..7.5) are pinned as
rotated fp16 digests and dense samples against ExLlamaV3's independent CPU reference, plus shape coverage
(rotated 1x1/1x4/4x1/8x8/5x7 tile grids; dense 128x256 for every pair and 256x384/256x128 for K=4/2.5;
legacy su/sv across all codebooks at 128x256), plus a dedicated Qwen3.8-27B lm_head K=6 MUL1 slice
(in=5120/out=256, trellis (320,16,96), T=4 matvec) for the bandwidth pair. Real-tensor
verification is separate and uses a checkpoint only when it is on disk (the current ZR1 checkpoint is
mul1 K=4/K=6; real tensors of other codebooks/rates are not pulled without sizes first).

Usage:
  exl3_oracle.py --self-test
  exl3_oracle.py --show-codebook CODEBOOK [--index N]
"""

from __future__ import annotations

import hashlib
import struct
import sys
import zlib

try:
    import numpy as np
except ImportError:  # pragma: no cover - skip (77) when numpy is not installed
    print("exl3_oracle: numpy is not installed: skipped", file=sys.stderr)
    sys.exit(77)

TILE = 16
TILE_WEIGHTS = TILE * TILE
CODEBOOKS = ("3inst", "mcg", "mul1")
FRAC_MASK = 0xAAAA

# Codebook multipliers (format constants; the marker selects a table, never a stored multiplier).
M3INST_MUL = np.uint64(89226354)
M3INST_ADD = np.uint64(64248484)
MMCG_MUL = np.uint64(0xCBAC1FED)
MMUL1_MUL = np.uint64(0x83DCD12D)
MASK_32 = np.uint64(0xFFFFFFFF)
XOR_MASK = np.uint64(0x3B603B60)
AND_MASK = np.uint64(0x8FFF8FFF)


class BadEXL3(ValueError):
    """An input that is not a decodable EXL3 linear / trellis, with the reason named."""


def _as_numpy(x, what: str):
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x
    # Torch tensors are accepted by duck typing without importing torch (the oracle stays CPU/numpy).
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        return x.detach().cpu().numpy()
    try:
        return np.asarray(x)
    except Exception as e:  # pragma: no cover - defensive
        raise BadEXL3(f"{what}: cannot read as an array: {e}") from e


def validate_k(k):
    """K as int or half-integer float in 1..8, or a string from shape; returns int or float."""
    if isinstance(k, str):
        try:
            k = float(k)
        except ValueError as e:
            raise BadEXL3(f"bitrate {k!r} is not a number") from e
    if isinstance(k, (bool, np.bool_)) or k is None:
        raise BadEXL3(f"bitrate {k!r} is not a number")
    try:
        kf = float(k)
    except (TypeError, ValueError) as e:
        raise BadEXL3(f"bitrate {k!r} is not a number") from e
    if not (1.0 <= kf <= 8.0):
        raise BadEXL3(f"bitrate {kf:g} is outside 1..8")
    if kf != int(kf):
        if abs(kf - (int(kf) + 0.5)) > 1e-9:
            raise BadEXL3(f"bitrate {kf:g} is neither an integer nor a half step")
    return kf


def k_words(k) -> int:
    """Stored int16 words per 16x16 tile = 16*K (integer for every integer/half K)."""
    kf = validate_k(k)
    w = 16.0 * kf
    if w != int(w):
        raise BadEXL3(f"bitrate {kf:g}: 16*K={w:g} is not a whole number of words")
    return int(w)


def ring_step_widths(k):
    """(256,) bits each ring position advances: K, or KA + bit(i mod 16 of 0xAAAA) for half K."""
    kf = validate_k(k)
    if kf == int(kf):
        return np.full(256, int(kf), dtype=np.int64)
    ka = int(kf)
    bits = np.array([(FRAC_MASK >> (i & 15)) & 1 for i in range(256)], dtype=np.int64)
    return ka + bits


def _ring_bits_from_words(trellis, k):
    """(T, R) uint8 bits from stored int16 tile words (T, 16*K).

    Stored word pairs are SWAP16: for 32-bit ring word j the low/ high uint16 halves are stored
    exchanged. Reading each pair's logical words MSB-first recovers the ring bitstream, bit 0 at
    the MSB of the first ring word.
    """
    kf = validate_k(k)
    arr = _as_numpy(trellis, "trellis")
    if arr.ndim < 2:
        raise BadEXL3(f"trellis: expected at least 2 dims, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise BadEXL3(f"trellis: expected int16/uint16 words, got dtype {arr.dtype}")
    if arr.dtype.itemsize != 2:
        # int32 marker arrays are not trellises; refuse rather than silently truncating.
        raise BadEXL3(f"trellis: expected 16-bit words, got dtype {arr.dtype}")
    w = int(arr.shape[-1])
    want = k_words(kf)
    if w != want:
        raise BadEXL3(f"trellis: last dim {w} words is not 16*K={want} for K={kf:g}")
    if (w // 2) * 32 != 256 * kf:
        raise BadEXL3(f"trellis: {w} words does not form a {256 * kf:g}-bit ring")
    lead = arr.shape[:-1]
    t = int(np.prod(lead)) if lead else 1
    u16 = np.ascontiguousarray(arr).astype(np.uint16, copy=False).reshape(t, w)
    if w % 2:
        raise BadEXL3(f"trellis: {w} words is not an even number of uint16 (no 32-bit ring words)")
    # Undo SWAP16 per pair: stored [2j, 2j+1] -> ring word's halves in [logical 0, logical 1].
    logical = u16.reshape(t, w // 2, 2)[:, :, ::-1].reshape(t, w)
    # uint16 big-endian bytes, unpacked MSB-first = ring bits.
    raw = np.ascontiguousarray(logical.astype(">u2")).view(np.uint8).reshape(t, w * 2)
    return np.unpackbits(raw, axis=1)


def unpack_windows(trellis, k):
    """(..., 256) uint16 codebook windows per 16x16 tile, in ring-position order.

    The trellis's last axis is 16*K stored int16 words. For tile shape `(tk, tn, 16*K)` the
    result is `(tk, tn, 256)`; each window is the 16-bit tail-biting ring segment ending at that
    position, matching the format's codebook index.
    """
    kf = validate_k(k)
    arr = _as_numpy(trellis, "trellis")
    if arr.ndim < 2:
        raise BadEXL3(f"trellis: expected at least 2 dims, got shape {arr.shape}")
    lead = arr.shape[:-1]
    t = int(np.prod(lead)) if lead else 1
    bits = _ring_bits_from_words(arr, kf)  # (T, R)
    r = bits.shape[1]
    d = ring_step_widths(kf)
    s = np.cumsum(d)
    if int(s[-1]) != r:
        raise BadEXL3(f"trellis: ring has {r} bits, expected {int(s[-1])} for K={kf:g}")
    pos = (s[:, None] - 16 + np.arange(16)[None, :]) % r      # (256, 16), MSB-first
    weights = (np.uint32(1) << np.arange(15, -1, -1, dtype=np.uint32))
    out = np.empty((t, 256), dtype=np.uint16)
    chunk = 1024
    for start in range(0, t, chunk):
        end = min(t, start + chunk)
        b = bits[start:end]
        # (chunk, 256, 16) uint8 windows -> uint16 MSB-first
        seg = b[:, pos]                                      # (chunk, 256, 16)
        out[start:end] = (seg.astype(np.uint32) * weights).sum(axis=-1).astype(np.uint16)
    return out.reshape(lead + (256,))


def decode_codebook(indices, codebook):
    """fp16 codebook value for each 16-bit window index (low 16 bits count).

    Returns float16, with each codebook's own single fp16 rounding exactly as the reference does.
    """
    cb = str(codebook).lower()
    if cb not in CODEBOOKS:
        raise BadEXL3(f"unknown EXL3 codebook {codebook!r}; expected one of {CODEBOOKS}")
    idx = _as_numpy(indices, "indices")
    if not np.issubdtype(idx.dtype, np.integer):
        raise BadEXL3(f"indices: expected integer window values, got dtype {idx.dtype}")
    x = (idx.astype(np.int64) & 0xFFFF).astype(np.uint64)
    if cb in ("3inst", "mcg"):
        if cb == "3inst":
            x = (x * M3INST_MUL + M3INST_ADD) & MASK_32
        else:
            x = (x * MMCG_MUL) & MASK_32
        x = (x & AND_MASK) ^ XOR_MASK
        lo = (x & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
        hi = (x >> np.uint64(16)).astype(np.uint16).view(np.float16).astype(np.float64)
        return (lo + hi).astype(np.float16)
    x = (x * MMUL1_MUL) & MASK_32
    bsum = (
        (x & np.uint64(0xFF))
        + ((x >> np.uint64(8)) & np.uint64(0xFF))
        + ((x >> np.uint64(16)) & np.uint64(0xFF))
        + ((x >> np.uint64(24)) & np.uint64(0xFF))
    ).astype(np.int64)
    h = (1024 + bsum).astype(np.float64)
    k_inv = float(np.array(0x1EEE, dtype=np.uint16).view(np.float16))
    k_bias = float(np.array(0xC931, dtype=np.uint16).view(np.float16))
    return (h * k_inv + k_bias).astype(np.float16)


def tile_perm() -> np.ndarray:
    """(256,) row-major tile element held by each ring position (tensor-core fragment order)."""
    perm = np.zeros(256, dtype=np.int64)
    for t in range(32):
        for j in range(8):
            r = (t % 4) * 2 + (j & 1) + (8 if (j & 2) else 0)
            c = t // 4 + (8 if (j & 4) else 0)
            perm[t * 8 + j] = r * 16 + c
    return perm


def unpack_legacy_scale(bitfield, n=None):
    """Unpack legacy `su`/`sv` int16 sign bitfields to fp16 +/-1 signs.

    Each 16-bit word contributes 16 signs, bit 0 first; a set bit is -1, a clear bit is +1
    (the format's packed representation of the old unit-magnitude scales). If `n` is given the
    unpacked length must equal it.
    """
    bf = _as_numpy(bitfield, "bitfield")
    if bf is None:
        raise BadEXL3("legacy scale: missing bitfield")
    if not np.issubdtype(bf.dtype, np.integer) or bf.dtype.itemsize != 2:
        raise BadEXL3(f"legacy scale: expected int16 bitfield, got dtype {bf.dtype}")
    u = np.ascontiguousarray(bf).view(np.uint16).reshape(-1)
    shifts = np.arange(16, dtype=np.uint16)
    bits = ((u[:, None] >> shifts[None, :]) & np.uint16(1)).astype(np.uint8)
    signs = np.where(bits != 0, np.float16(-1.0), np.float16(1.0)).reshape(-1)
    if n is not None and signs.size != int(n):
        raise BadEXL3(f"legacy scale: {bf.size} int16 words unpack to {signs.size} signs, expected {int(n)}")
    return signs


def _scale_array(x, n, name, legacy_ok=True):
    if x is None:
        return np.ones(int(n), dtype=np.float64)
    arr = _as_numpy(x, name)
    if arr.ndim != 1:
        raise BadEXL3(f"{name}: expected a 1-D scale, got shape {arr.shape}")
    if legacy_ok and np.issubdtype(arr.dtype, np.integer) and arr.dtype.itemsize == 2:
        arr = unpack_legacy_scale(arr, n)
    if arr.size != int(n):
        raise BadEXL3(f"{name}: {arr.size} values do not match {int(n)} channels")
    return arr.astype(np.float64, copy=False)


def _sylvester(n: int) -> np.ndarray:
    if n != 128:
        raise BadEXL3(f"EXL3 Hadamard is 128-point, got {n}")
    h = np.ones((1, 1), dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(float(n))


_H128 = _sylvester(128)


def dequant_rotated(trellis, k, codebook):
    """(in, out) fp16 W_hat: decoded tiles in matrix order, before Hadamard and scales.

    `trellis` is `(in/16, out/16, 16*K)`; output is float16 (the reference's decoded domain).
    """
    kf = validate_k(k)
    arr = _as_numpy(trellis, "trellis")
    if arr.ndim != 3:
        raise BadEXL3(f"trellis: expected shape (in/16, out/16, 16*K), got {arr.shape}")
    tk, tn, _words = arr.shape
    if tk <= 0 or tn <= 0:
        raise BadEXL3(f"trellis: empty tile grid {arr.shape}")
    win = unpack_windows(arr, kf).reshape(-1, 256)
    vals = decode_codebook(win, codebook)                     # (T, 256) ring order
    perm = tile_perm()
    tiles = np.empty(vals.shape, dtype=np.float16)
    tiles[:, perm] = vals
    mat = tiles.reshape(tk, tn, 16, 16).transpose(0, 2, 1, 3).reshape(tk * 16, tn * 16)
    return mat


def dequant(trellis, suh, svh, K, codebook):
    """EXL3 dense weight oracle: W = diag(suh) H W_hat H diag(svh), float64 (in, out).

    Parameters match the format's stored linear:
      trellis  int16 (in/16, out/16, 16*K)
      suh/svh  fp16 per-channel scales (in,) and (out,), or legacy int16 sign bitfields
      K        bitrate 1..8 or half step 1.5..7.5
      codebook "3inst" | "mcg" | "mul1"
    """
    kf = validate_k(K)
    w = dequant_rotated(trellis, kf, codebook).astype(np.float64)
    k, n = w.shape
    if k % 128 != 0 or n % 128 != 0:
        raise BadEXL3(f"dense dequant needs 128-wide blocks; got {k}x{n} (multiples of 16 only)")
    su = _scale_array(suh, k, "suh")[:, None]
    sv = _scale_array(svh, n, "svh")[None, :]
    # Left Hadamard on each 128-row block, right Hadamard on each 128-column block.
    w = np.matmul(_H128, w.reshape(k // 128, 128, n)).reshape(k, n)
    w = np.matmul(w.reshape(k, n // 128, 128), _H128).reshape(k, n)
    w *= su
    w *= sv
    return w


def codebook_from_markers(has_mcg: bool, has_mul1: bool) -> str:
    """The codebook selected by marker presence: both is an error, neither is 3INST."""
    if has_mcg and has_mul1:
        raise BadEXL3("both .mcg and .mul1 markers are present on one linear")
    return "mcg" if has_mcg else ("mul1" if has_mul1 else "3inst")


def _sha16(arr) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _fixture_trellis(codebook: str, k, rows: int, cols: int) -> np.ndarray:
    """Deterministic synthetic tile grid used by the golden tests (not a model)."""
    # A stable per-(codebook,k) seed; no dependence on numpy global RNG.
    seed = (zlib.crc32(f"{codebook}:{validate_k(k):g}".encode()) ^ 0xE713) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    return rng.integers(-32768, 32768, size=(rows, cols, k_words(k)), dtype=np.int16)


def _dense_fixture(codebook: str, k):
    """(trellis 128x128, suh, svh) deterministic dense fixture for the golden sample values."""
    seed = (zlib.crc32(f"dense:{codebook}:{validate_k(k):g}".encode()) ^ 0xD3E5) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    t = rng.integers(-32768, 32768, size=(8, 8, k_words(k)), dtype=np.int16)
    su = (rng.standard_normal(128) * 0.2).astype(np.float16)
    sv = (rng.standard_normal(128) * 0.2).astype(np.float16)
    return t, su, sv


def _dense_fixture_shape(codebook: str, k, rows: int, cols: int):
    """Deterministic dense fixture of `rows` x `cols` 16-wide tiles (rows/cols multiples of 8).

    Used for the S3 shape coverage: non-square grids, and grids with more than one 128-block on
    both axes. `rows` and `cols` count 16-wide tiles, so e.g. (8,16) -> 128x256, (16,24) -> 256x384.
    """
    if rows % 8 or cols % 8 or rows <= 0 or cols <= 0:
        raise BadEXL3(f"dense shape fixture needs positive multiples of 8 tiles (128-wide blocks), got {rows}x{cols}")
    seed = (zlib.crc32(f"dense-shape:{codebook}:{validate_k(k):g}:{rows}x{cols}".encode()) ^ 0x5A17) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    t = rng.integers(-32768, 32768, size=(rows, cols, k_words(k)), dtype=np.int16)
    su = (rng.standard_normal(rows * 16) * 0.2).astype(np.float16)
    sv = (rng.standard_normal(cols * 16) * 0.2).astype(np.float16)
    return t, su, sv


def _h128_rows(v):
    """Normalised 128-point Hadamard on each contiguous 128-block along the last axis."""
    a = np.asarray(v, dtype=np.float64)
    return np.matmul(a.reshape(-1, a.shape[-1] // 128, 128), _H128).reshape(a.shape)


def _lm_head_slice_fixture():
    """Synthetic K=6 MUL1 head slice at the Qwen3.8-27B lm_head geometry.

    Qwen3.8-27B 4.00bpw's lm_head is (in=5120, out=248320, K=6, mul1): 320 tile rows,
    15520 tile cols, 40 input 128-blocks, 1940 output 128-blocks. This fixture exercises a
    representative slice of the same K/codebook/in geometry: in=5120 (40 blocks), out=256
    (2 blocks), trellis (320, 16, 96), with a T=4 f32 activation vector. It is synthetic
    (no checkpoint pulled) and deterministic.
    """
    tr, su, sv = _dense_fixture_shape("mul1", 6, 320, 16)
    seed = (zlib.crc32(b"lmhead-slice:qwen38:mul1:k6:5120x256") ^ 0x4C4D) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((4, 5120)) * 0.5).astype(np.float32)
    return tr, su, sv, x


def _golden_self_test() -> int:
    """Self-test: structure checks + golden digests pinned against the ExLlamaV3 CPU reference."""
    ok = 0

    def one(name, cond):
        nonlocal ok
        if not cond:
            raise AssertionError(name)
        ok += 1
        print(f"  ok    {name}")

    # 1. The all-65536-state codebook tables must match the reference exactly (fp16 bit patterns).
    # Golden sha256 over uint16 bit patterns of decode_codebook(np.arange(65536), cb):
    for cb, want in _GOLDEN_CODEBOOK_SHA256.items():
        got = _sha16(decode_codebook(np.arange(65536, dtype=np.uint32), cb).view(np.uint16))
        one(f"codebook {cb}: all 65536 window states match the reference fp16 table", got == want)

    # 2. Tile permutation is a permutation, and has the format's documented first/last entries.
    perm = tile_perm()
    one("tile_perm is a permutation of 0..255", sorted(perm.tolist()) == list(range(256)))
    one("tile_perm maps ring positions 0,1,4,8 to row-major (0,0),(1,0),(0,8),(2,0)",
        int(perm[0]) == 0 and int(perm[1]) == 16 and int(perm[4]) == 8 and int(perm[8]) == 32)

    # 3. Ring bit order / SWAP16: K=4 packed from exl3_tile's literal first span (symbols 0..15)
    #    must unpack windows whose low 4 bits are those symbols, and whose top 12 bits are the
    #    tail of the previous ring (all-zero symbols here -> 0).
    sym = list(range(16)) + [0] * (256 - 16)
    blob = bytearray()
    # Use a tiny local packer only for the literal check; relies on the format's span/SWAP16 rule.
    for t in range(16):
        stream = 0
        for n in range(16):
            stream = (stream << 4) | (sym[t * 16 + n] & 0xF)
        span_bits = 16 * 4
        words = [(stream >> (span_bits - (w + 1) * 16)) & 0xFFFF for w in range(4)]
        for i in range(0, 4, 2):
            blob += struct.pack("<HH", words[i + 1], words[i])
    trellis = np.frombuffer(bytes(blob), dtype=np.int16).reshape(1, 1, 64)
    win = unpack_windows(trellis, 4)[0, 0]
    one("K=4 unpack: low 4 bits are the stored symbols, high 12 bits tail-bite the ring",
        [int(x & 0xF) for x in win] == sym[:256]
        and int(win[15]) == (0xC << 12) | (0xD << 8) | (0xE << 4) | 0xF)
    one("K=4 unpack: position 4's sliding window is symbols 1,2,3,4 MSB-first",
        int(win[4]) == (1 << 12) | (2 << 8) | (3 << 4) | 4)

    # 4. Half-integer rate: K=1.5 ring has 384 bits (24 uint16 words), D alternates 1/2 bits.
    one("K=1.5 step widths sum to 256*K", int(ring_step_widths(1.5).sum()) == 384)
    one("K=1.5 words = 24, ring bits = 384", k_words(1.5) == 24)
    rng = np.random.default_rng(20261221)
    t15 = rng.integers(-32768, 32768, size=(2, 2, 24), dtype=np.int16)
    w15 = unpack_windows(t15, 1.5)
    one("K=1.5 unpack shape is (2,2,256) uint16", w15.shape == (2, 2, 256) and w15.dtype == np.uint16)
    # Check the ring bit length directly (not just the shape), and that all integer/half rates work.
    one("K=1.5 ring bitstream length is 384 per tile", _ring_bits_from_words(t15, 1.5).shape == (4, 384))
    for kk in _ALL_RATES:
        tt = rng.integers(-32768, 32768, size=(1, 1, k_words(kk)), dtype=np.int16)
        ww = unpack_windows(tt, kk)
        one(f"K={kk:g} unpacks to 256 uint16 windows", ww.shape == (1, 1, 256) and ww.dtype == np.uint16)

    # 5. Legacy su/sv: bit 0 first, set -> -1, clear -> +1.
    leg = np.array([0, -1, 0x5555, -32768], dtype=np.int16)
    signs = unpack_legacy_scale(leg, 64)
    one("legacy scale: 4 int16 words unpack to 64 signs", signs.size == 64 and signs.dtype == np.float16)
    one("legacy scale: set bits are -1: 0x5555 bit 0 is -1, bit 1 is +1, and 0xFFFF is all -1",
        float(signs[32]) == -1.0 and float(signs[33]) == 1.0
        and all(float(v) == -1.0 for v in signs[16:32]))
    one("legacy scale: 0x8000 sets only bit 15", float(signs[63]) == -1.0 and all(float(v) == 1.0 for v in signs[48:63]))

    # 6. Dense oracle shape/dtype + known constant-window case:
    #    a trellis whose ring is all zero gives every window the codebook's index-0 value c0; then
    #    W = c0 * (H 1) (H 1)^T * outer(suh, svh). H @ ones = sqrt(128) on entry 0 and 0 elsewhere.
    kd = 128
    tz = np.zeros((kd // 16, 128 // 16, 64), dtype=np.int16)
    su = np.ones(kd, dtype=np.float16)
    sv = np.ones(128, dtype=np.float16)
    wd = dequant(tz, su, sv, 4, "mul1")
    c0 = float(decode_codebook(np.array([0], dtype=np.uint16), "mul1")[0])
    want = np.zeros((kd, 128), dtype=np.float64)
    want[0, 0] = c0 * 128.0
    # The two float64 Hadamard matmuls cancel otherwise-exact zero entries; BLAS reduction order
    # leaves ~1e-12 here on some numpy/BLAS builds (review: numpy 2.5.2 measured wd[0,0] off by
    # 1.7e-12 from -442.0), so compare with an absolute tolerance that covers that cancellation.
    one("dense oracle: all-zero trellis gives c0 * (H 1)(H 1)^T / 128 = c0 at [0,0] only",
        wd.shape == (kd, 128) and np.allclose(wd, want, rtol=0, atol=1e-9))
    # Non-square orientation: trellis (in/16, out/16) -> W (in, out); 256 out = two 128 blocks.
    tz2 = np.zeros((kd // 16, 256 // 16, 64), dtype=np.int16)
    wn = dequant(tz2, np.ones(kd, np.float16), np.ones(256, np.float16), 4, "mul1")
    want2 = np.zeros((kd, 256), dtype=np.float64)
    want2[0, 0] = c0 * 128.0
    want2[0, 128] = c0 * 128.0
    one("dense oracle keeps (in, out) orientation on a 128x256 rectangular tensor",
        wn.shape == (128, 256) and np.allclose(wn, want2, rtol=0, atol=1e-9))

    # 7. Golden decode + tiled/rotated digests on deterministic fixtures, pinned against the
    #    ExLlamaV3 reference reconstruction. `dequant_rotated` is fp16 (exact bytes portable).
    for cb in CODEBOOKS:
        for k in _ALL_RATES:
            t = _fixture_trellis(cb, k, 2, 3)
            got = _sha16(dequant_rotated(t, k, cb).view(np.uint16))
            want = _GOLDEN_ROTATED_SHA256[(cb, k)]
            one(f"dequant_rotated {cb} K={k:g}: output matches the reference digest", got == want)

    # 8. Golden dense samples (float64 Hadamard/scales; reference agreement ~4e-16 relative,
    #    only floating reduction order differs, so compare the pinned samples with tolerance).
    for cb in CODEBOOKS:
        for k in _ALL_RATES:
            t, su, sv = _dense_fixture(cb, k)
            got = dequant(t, su, sv, k, cb)
            want = _GOLDEN_DENSE_SAMPLES[(cb, k)]
            for (r, c), exp in want.items():
                one(f"dense oracle {cb} K={k:g}: sample ({r},{c}) matches the reference within 1e-11",
                    abs(float(got[r, c]) - exp) <= 1e-11 * max(1.0, abs(exp)))

    # 8b. S3 shape coverage: rotated golden digests on grids other than 2x3 -- single tile,
    #     single-row/single-column, 128x128, non-square 80x112 -- across all 3 codebooks and
    #     integer/half rates (1, 4, 7, 2.5, 5.5).
    for shape in ((1, 1), (1, 4), (4, 1), (8, 8), (5, 7)):
        r, c = shape
        for cb in CODEBOOKS:
            for k in (1, 4, 7, 2.5, 5.5):
                tr = _fixture_trellis(cb, k, r, c)
                got = _sha16(dequant_rotated(tr, k, cb).view(np.uint16))
                want = _GOLDEN_ROTATED_SHAPE_SHA256[f"{cb}:{k:g}:{r}x{c}"]
                one(f"dequant_rotated {cb} K={k:g} shape {r}x{c} tiles: matches the reference digest", got == want)

    # 8c. S3 dense shape coverage: non-square 128x256 for every codebook x every rate; plus
    #     256x384 and 256x128 (multiple 128-blocks on both axes) for K=4 and the half 2.5.
    for cb in CODEBOOKS:
        for k in _ALL_RATES:
            tr, su, sv = _dense_fixture_shape(cb, k, 8, 16)
            got = dequant(tr, su, sv, k, cb)
            want = _GOLDEN_DENSE_SHAPE_SAMPLES[f"{cb}:{k:g}:8x16"]
            for (r, c), exp in want.items():
                one(f"dense oracle {cb} K={k:g} shape 128x256: sample ({r},{c}) matches reference within 1e-11",
                    abs(float(got[r, c]) - exp) <= 1e-11 * max(1.0, abs(exp)))
    for cb in CODEBOOKS:
        for k in (4, 2.5):
            for rows, cols in ((16, 24), (16, 8)):
                tr, su, sv = _dense_fixture_shape(cb, k, rows, cols)
                got = dequant(tr, su, sv, k, cb)
                want = _GOLDEN_DENSE_SHAPE_SAMPLES[f"{cb}:{k:g}:{rows}x{cols}"]
                for (r, c), exp in want.items():
                    one(f"dense oracle {cb} K={k:g} shape {rows * 16}x{cols * 16}: sample ({r},{c}) matches reference within 1e-11",
                        abs(float(got[r, c]) - exp) <= 1e-11 * max(1.0, abs(exp)))

    # 8d. K=6 MUL1 Qwen3.8-27B lm_head geometry: in=5120 (40 128-blocks), out=256 (2 blocks),
    #     trellis (320,16,96), T=4 matvec. Covers the head rate/codebook + multi-block input axis
    #     that the generic 128x128/128x256 cases did not exercise at this geometry.
    tr, su, sv, x = _lm_head_slice_fixture()
    one("lm_head fixture shape: (320,16,96) K6 MUL1, in=5120/out=256, x=(4,5120)",
        tr.shape == (320, 16, 96) and su.shape == (5120,) and sv.shape == (256,)
        and x.shape == (4, 5120) and k_words(6) == 96)
    rot = dequant_rotated(tr, 6, "mul1")
    one("lm_head K=6 MUL1 rotated fp16 digest matches the reference",
        _sha16(rot.view(np.uint16)) == _GOLDEN_LMHEAD_ROTATED_SHA256)
    dense = dequant(tr, su, sv, 6, "mul1")
    for (r, c), exp in _GOLDEN_LMHEAD_DENSE_SAMPLES.items():
        one(f"lm_head K=6 MUL1 dense ({r},{c}) matches reference within 1e-11",
            abs(float(dense[r, c]) - exp) <= 1e-11 * max(1.0, abs(exp)))
    x64 = x.astype(np.float64)
    su64 = su.astype(np.float64)
    sv64 = sv.astype(np.float64)
    xrot = _h128_rows(x64 * su64[None, :])
    z = xrot @ rot.astype(np.float64)
    y = _h128_rows(z) * sv64[None, :]
    one("lm_head K=6 MUL1 matvec: x_rot/z/y shapes are (4,5120)/(4,256)/(4,256)",
        xrot.shape == (4, 5120) and z.shape == (4, 256) and y.shape == (4, 256))
    one("lm_head K=6 MUL1 matvec: y matches x@dense within 1e-9 relative",
        np.allclose(y, x64 @ dense, rtol=1e-9, atol=1e-9))
    for (r, c), exp in _GOLDEN_LMHEAD_XROT_SAMPLES.items():
        one(f"lm_head K=6 MUL1 x_rot ({r},{c}) matches reference within 1e-9",
            abs(float(xrot[r, c]) - exp) <= 1e-9 * max(1.0, abs(exp)))
    for (r, c), exp in _GOLDEN_LMHEAD_Z_SAMPLES.items():
        one(f"lm_head K=6 MUL1 z ({r},{c}) matches reference within 1e-9",
            abs(float(z[r, c]) - exp) <= 1e-9 * max(1.0, abs(exp)))
    for (r, c), exp in _GOLDEN_LMHEAD_Y_SAMPLES.items():
        one(f"lm_head K=6 MUL1 y ({r},{c}) matches reference within 1e-9",
            abs(float(y[r, c]) - exp) <= 1e-9 * max(1.0, abs(exp)))

    # 9. Error paths: bad codebook, wrong word count, non-128 dims, both markers, bad half step.
    def refuses(fn, what):
        try:
            fn()
        except (BadEXL3, ValueError):
            one(what, True)
        else:
            raise AssertionError(what)

    refuses(lambda: decode_codebook(np.array([0], dtype=np.uint16), "nope"),
            "unknown codebook is refused by name")
    refuses(lambda: unpack_windows(np.zeros((1, 1, 63), dtype=np.int16), 4),
            "wrong trellis word count is refused")
    refuses(lambda: dequant(np.zeros((4, 8, 64), dtype=np.int16), np.ones(128, np.float16),
                            np.ones(128, np.float16), 4, "mul1"),
            "dense dequant refuses dimensions that are not 128-multiples")
    refuses(lambda: codebook_from_markers(True, True), "both codebook markers is an error")
    refuses(lambda: validate_k(1.25), "a non-half fractional bitrate is refused")
    refuses(lambda: _scale_array(np.zeros(15, np.float16), 16, "suh"),
            "a scale length mismatch is refused")

    # 10. Legacy sign bitfields accepted directly by dequant() match explicit unpacked signs.
    t = _fixture_trellis("mul1", 4, 8, 8)
    su_bf = np.array([0x5555, -1, 0, 1] * 2, dtype=np.int16)  # 8 words -> 128 signs
    sv_bf = np.array([0, -1, 0x5555, -32768] * 2, dtype=np.int16)
    w_legacy = dequant(t, su_bf, sv_bf, 4, "mul1")
    w_explicit = dequant(t, unpack_legacy_scale(su_bf, 128), unpack_legacy_scale(sv_bf, 128), 4, "mul1")
    one("dequant accepts legacy int16 su/sv bitfields as +/-1 scales",
        np.array_equal(w_legacy, w_explicit))
    for cb in CODEBOOKS:
        t = _fixture_trellis(cb, 4, 8, 16)
        su_bf = np.array([0x5555, -1, 0, 1] * 2, dtype=np.int16)  # 8 words -> 128 signs
        sv_bf = np.array([0, -1, 0x5555, -32768] * 4, dtype=np.int16)  # 16 words -> 256 signs
        wl = dequant(t, su_bf, sv_bf, 4, cb)
        we = dequant(t, unpack_legacy_scale(su_bf, 128), unpack_legacy_scale(sv_bf, 256), 4, cb)
        one(f"dequant accepts legacy int16 su/sv on {cb} K=4 128x256", np.array_equal(wl, we))
    one("codebook_from_markers: absence=3inst, mcg=MCG, mul1=MUL1",
        codebook_from_markers(False, False) == "3inst"
        and codebook_from_markers(True, False) == "mcg"
        and codebook_from_markers(False, True) == "mul1")

    print(f"\nexl3_oracle self-test: {ok}/{ok} passed")
    return 0


# Golden values generated with ExLlamaV3's MIT CPU reference (`tests/testlib/trellis.py`,
# pin 4a6d9e2255f475bad2dee41a3e07c7e6783f3733): sha256 of the fp16/float64 raw bytes.
_GOLDEN_CODEBOOK_SHA256 = {
    "3inst": "ad88de2dcff5bb05fff2faec37cceceb43aa1c2e8203f9d81a6fbd6dd3393eea",
    "mcg": "95383563929baa9d1ae5de0be22490284382673620bdd85929feea7bdbef04a9",
    "mul1": "bc48d02cb1c14939dc47b90f870dd689d63e3b1ab69a157e65538db68677a6c8",
}
_ALL_RATES = (1, 2, 3, 4, 5, 6, 7, 8, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5)
_GOLDEN_ROTATED_SHA256 = {
    ('3inst', 1): '446075e2340f0f45320b73b6daa42358a2d6098ae81f1e39ec3302caf326473d',
    ('3inst', 2): '8a4dec2ab2425fadd126d0b78b89b32b2cac019fe6554b8efed214cf3a87647b',
    ('3inst', 3): 'c24c265376f4b1b715666af6dd1717c3deb41d241c9c84ce911aafb62e2a7d54',
    ('3inst', 4): '2eb65355cc73d1cf7c531ed3a76a96f41cb0889736f84039c1ab841a7148e095',
    ('3inst', 5): 'da049ff22c664dc871e982bea0c2d07587f57055e67295d5b09870f9b039fec0',
    ('3inst', 6): '508b656442ffd8167cb3647df1fe84169650998e57ceb712780350a6afa4664c',
    ('3inst', 7): 'b5b3a40675e548d84f3770f1778dd7d55fc4408f4bfa659821271a08ff42c706',
    ('3inst', 8): '9d3fd3e4514dad04797c370d50b37c24e8edd8f6b4c54158e1e40e1f62479c48',
    ('3inst', 1.5): '5d6d030eacaa9af710bab66462038a00daa3ad2ab403453859b27fca866d4e02',
    ('3inst', 2.5): 'd24aac40826733445fc48d2787f3e7bc6e7cdb801a60f12b4b60d506ced9391c',
    ('3inst', 3.5): 'f480689dd77810caf8a128ff22ff484a802d5fc2a6860f327c9ceb83d18be789',
    ('3inst', 4.5): 'f38ddd4d23f9da33afd51853010634c8e5d84f995422f3607498c5315f3066e6',
    ('3inst', 5.5): '0d05114fd26207a2a889024402b872b3c143ff9e8a3752ac58343bd1dab72489',
    ('3inst', 6.5): '7a8ab8e977dc2c541a1364af91cda6f608520b0ae91e5cc3b6a6c03aa93e2db4',
    ('3inst', 7.5): '9a88f42365f301c7ded4e281dee9d3ce3b197dd597fd38cdb4b6e4775665f134',
    ('mcg', 1): '4fd2040251492d763d58055788c41d5cb2a00105d60aa485ce626a8e99e6ccd7',
    ('mcg', 2): 'c7d672d7f8b3de3bfe43eec97b06b23934eb9f9a695ce18dfe35eb7c41aa47d2',
    ('mcg', 3): '138e21489ef9194ce3a9476a4ad943ecf7658a8fff3fa7c39c3f5cf8b08ae130',
    ('mcg', 4): '7429314745d0f94c08ee858ae85e0cd9d77149a3b70c806c9010d6315c2054f1',
    ('mcg', 5): 'd96e97d068d8e5ee503cb6bc98b954f541f342fe0122560d836e5467c1b9b391',
    ('mcg', 6): '92b517b2bec9493b8f28387def125781debebb5dfc95a53fa32731e81de0e62e',
    ('mcg', 7): '805c038f3ad675f2c91109d05df4da46acde5a27ed533b7151a675484d1b6222',
    ('mcg', 8): '70e63be234ebeed26ac56c72075d7b7af7bfe081ac0fd77de16b3dc70cc9819e',
    ('mcg', 1.5): '6733c29b4121aa4de45917fcc2f00234f2766946dacd1701a302a349eefd2271',
    ('mcg', 2.5): '984fd71629aafdf708746bd14404197b5a99646b93366e74c2ee868110e3411f',
    ('mcg', 3.5): '6e16c09407a76f83d067b49d57ca7cdfc807e31e5659cedb4eaa32601d31ee1a',
    ('mcg', 4.5): '7d9544ecb9fd7f8306dffc851613268267b0851977952d18647f8bd0c2808955',
    ('mcg', 5.5): '47a11c677631fcd2819818a6322f675bfe1ff97f0ee1b04a75699c4421c662e4',
    ('mcg', 6.5): 'c46cb043ddb4bacea3189d6b02a3dd4955082cd19cb80065a3233c2e9f08e258',
    ('mcg', 7.5): 'd01bf78c4cae58a9054977001f0cdb53f6c55234d079e97aa248eb46f7c02bc9',
    ('mul1', 1): '73308f40909cf5e836996c67c1b8942021aee101a69194d9f4721f39b00a0109',
    ('mul1', 2): '2b8309af14df4d0e21b80951c758fd2c776934910163f17fe6d8400ea06904ac',
    ('mul1', 3): '4f8c3342e6af930b194cd9f76f1212512b027e4ea9b10f0961626f3a2399ec98',
    ('mul1', 4): '395b522eb3f33f521b8b14060bee173610d461a7be32b5943affc9fb75a2311e',
    ('mul1', 5): '255fa53476bad3830cc5394f00ce7b79662aaf9652095c7f1352b21da2780c02',
    ('mul1', 6): 'd54d51038d8caa022ef767953ca3bc5cff8f745787b248dcfec1703d6974413b',
    ('mul1', 7): '02d9408c8317f3f034148c2d41d85699bea5a37ffed9065d32089648300725b0',
    ('mul1', 8): 'd99a24c5750b9879ab5a737304008f0d35b183d974be9ff507da58f7a2398926',
    ('mul1', 1.5): '2eb37cb94813c22ac307540c734f008a1c4e0eec1a1c098e2e79ea5cb6aefbd7',
    ('mul1', 2.5): '53d91053f704ac072087041b8f897ab94a3c516e148539ff988d7924a551842c',
    ('mul1', 3.5): '5be82c779c497874cc8d8164722920691e8e7c457642b16099fac421a15087d9',
    ('mul1', 4.5): '61bef88cb93ee064d12e722c5f276e89b10597acff86385d0e660568c4337ed6',
    ('mul1', 5.5): 'afd5c5dfb888b7b66ff4dbab61428c2758c4ecd04bcdcd36501707b6c519f716',
    ('mul1', 6.5): '91d2578f4396eb61bbcd54191fbe6f15090ae1df8ff6ff3a847781f66282e638',
    ('mul1', 7.5): '08935e02d53757e4b62ea6e1701fb8d9be16699de3b0b9a7a5f409998fb103c4',
}
_GOLDEN_DENSE_SAMPLES = {
    ('3inst', 1): {(0,0): 0.008675281489445297, (1,17): 0.02071169222257651},
    ('3inst', 2): {(0,0): -0.010986216077828456, (1,17): -0.0013930648789903801},
    ('3inst', 3): {(0,0): -0.004011017286593705, (1,17): 0.028668732733748915},
    ('3inst', 4): {(0,0): -0.003168760635787742, (1,17): 0.015822551390314743},
    ('3inst', 5): {(0,0): 0.045765037357625715, (1,17): 0.0018743492291264363},
    ('3inst', 6): {(0,0): -0.011592469195903728, (1,17): -0.00025437149102813843},
    ('3inst', 7): {(0,0): -0.004835723004845248, (1,17): -0.00015334721886706113},
    ('3inst', 8): {(0,0): 0.01567399326859231, (1,17): -0.011004338584257312},
    ('3inst', 1.5): {(0,0): 0.00788740337137028, (1,17): -0.006582260714381508},
    ('3inst', 2.5): {(0,0): 0.005084819999616746, (1,17): -0.0019521841379699395},
    ('3inst', 3.5): {(0,0): 0.023779922770245314, (1,17): 0.02515517790868671},
    ('3inst', 4.5): {(0,0): 0.012909037410736334, (1,17): 0.04161862843261588},
    ('3inst', 5.5): {(0,0): 0.057854190038256086, (1,17): -0.050511354676018555},
    ('3inst', 6.5): {(0,0): 0.02909662273264503, (1,17): -0.026156813910205266},
    ('3inst', 7.5): {(0,0): -0.0012678255379938682, (1,17): -0.3050174951580401},
    ('mcg', 1): {(0,0): 0.16404201255772932, (1,17): -0.2797220914084163},
    ('mcg', 2): {(0,0): -0.030130023747346937, (1,17): -0.012926776179824616},
    ('mcg', 3): {(0,0): -0.0625349685780634, (1,17): -0.12129895248449428},
    ('mcg', 4): {(0,0): 0.00036856088763381756, (1,17): 0.012837902742255375},
    ('mcg', 5): {(0,0): 0.00010702592200484405, (1,17): 0.0006827856845248446},
    ('mcg', 6): {(0,0): 0.0020844544105500505, (1,17): 0.08948558692577524},
    ('mcg', 7): {(0,0): 0.016405238708721015, (1,17): 0.001917859493033803},
    ('mcg', 8): {(0,0): 0.021472892226924483, (1,17): 0.07478690418514577},
    ('mcg', 1.5): {(0,0): 0.0696678127491737, (1,17): 0.05762471538230328},
    ('mcg', 2.5): {(0,0): 0.08882627747198059, (1,17): 0.007582599929833134},
    ('mcg', 3.5): {(0,0): -0.0003225966695197291, (1,17): 0.00030676274423057027},
    ('mcg', 4.5): {(0,0): 0.045012641498942685, (1,17): 0.0020033239330174966},
    ('mcg', 5.5): {(0,0): -0.014279634747254022, (1,17): 0.010466745404642085},
    ('mcg', 6.5): {(0,0): 0.04990449693990227, (1,17): 0.008559327421288286},
    ('mcg', 7.5): {(0,0): -0.023840381341557294, (1,17): -0.006055800236055121},
    ('mul1', 1): {(0,0): 0.02373784495051544, (1,17): 0.03684724538703942},
    ('mul1', 2): {(0,0): 0.011694476642677636, (1,17): -0.010023942368809106},
    ('mul1', 3): {(0,0): -0.009815281464973688, (1,17): 0.005394137715271076},
    ('mul1', 4): {(0,0): -0.014010172216991601, (1,17): 0.06778981372977448},
    ('mul1', 5): {(0,0): -0.00509228112227644, (1,17): -0.1011522811168106},
    ('mul1', 6): {(0,0): 0.003343752354216577, (1,17): 0.0501209981218498},
    ('mul1', 7): {(0,0): 0.03487864750692182, (1,17): -0.008909528105043306},
    ('mul1', 8): {(0,0): 0.01370641097481417, (1,17): -0.014090503908809058},
    ('mul1', 1.5): {(0,0): -0.006829558042589658, (1,17): -0.0072557290404269385},
    ('mul1', 2.5): {(0,0): 0.0017607595533364326, (1,17): 0.005342566429511917},
    ('mul1', 3.5): {(0,0): 0.0001988586712945612, (1,17): -0.005767410882948074},
    ('mul1', 4.5): {(0,0): -0.019328766448906125, (1,17): 0.03954184842004161},
    ('mul1', 5.5): {(0,0): -0.01266490761199173, (1,17): -0.006896280558727599},
    ('mul1', 6.5): {(0,0): 0.0040738377564872846, (1,17): 0.0010771018648577091},
    ('mul1', 7.5): {(0,0): -0.01692887572033363, (1,17): 0.14142095962625234},
}

_GOLDEN_ROTATED_SHAPE_SHA256 = {
    '3inst:1:1x1': 'f76cfb40167008292d005ecd35f398d1b16a57444f9d074290a1b6b03bd0fecf',
    '3inst:1:1x4': '6040241e5ed72a2248e141834f947e41d817f60f3e8745d9a05acfdee89ed604',
    '3inst:1:4x1': '065d2066b9bbd23eee2913d21cd0491e6d4058d8e981fa0fc590d309070e27a5',
    '3inst:1:5x7': '2e023c3dc4921b9f5b167738e6ff290ef3475fd46c1e826528daa6a612a8a19a',
    '3inst:1:8x8': '877bfa3c74401fddd9a0c2c48cd87aa91242a5001713eeafe83be13bbc1691a5',
    '3inst:2.5:1x1': 'a8f41d97dc987fc5d370e568375ad54aad54967d2eaed9daaa26d2e16a46a550',
    '3inst:2.5:1x4': '43165b784d6720638d7dcbc32b6afd3f212910ff9070ff4f41aa67b76e2512fd',
    '3inst:2.5:4x1': '4b114d6f611f6b0c0eb338f373341e829b35225ba2af95ecd2205d1cddd869d2',
    '3inst:2.5:5x7': '6a087547ae3fa73984ffbcb3dc76f50430bdd2efdb15426f016f1f3f8fe0393d',
    '3inst:2.5:8x8': '688f3136f85211a602d7d3e9ba60ee9c954df7cc101510d4d4c8ed2a2c7762bd',
    '3inst:4:1x1': '26c1c2797dbd6c0b8dba1feb317f726775cb2b25157d46ef69c3b625c9ccebd2',
    '3inst:4:1x4': '3287ab507ed48a8c94ed3b0e05407ad22610077ef2c1168a16ba553e2bc32e15',
    '3inst:4:4x1': 'ba74b9613dc40c766e6ca9cc644c7063c2aca3a393a8c180033d75c2e89cae38',
    '3inst:4:5x7': '54a8accd78f1a26360eb69ae7220f9b71d50ce460271a8abda66dc7821a869fb',
    '3inst:4:8x8': 'acc305ad275d5808becd6914dbed4464983dddfc24e9d54247a89a64bc67a460',
    '3inst:5.5:1x1': '4d2e51651e67594506cac38441c22c5bba23336281c3bc442baf347ec75251a4',
    '3inst:5.5:1x4': '00ec3b1597df7e3d0c3f1c48de3f7495d152554a8db626c7e9d05834d98b709f',
    '3inst:5.5:4x1': '0501df1078d6b42c51c0e63a3a4d0218ea96e9ce73ae42aa9a038e6b1af964d5',
    '3inst:5.5:5x7': '70da0466bf6f550ea93de12b26a4ca203a2a6075c779a420d7d4f6fb763d4232',
    '3inst:5.5:8x8': '1d071f99c4f937c97ba378f84e2ed1612c8ab2971697b2268e7ac844d7782a82',
    '3inst:7:1x1': 'e667f01f51883041835770168852380085997e74247cb7ccf424a60b8dbd23b4',
    '3inst:7:1x4': 'c64a1456d5976c6191fda5685670c0a5310f2fc838d5ed3151183714c0e2c423',
    '3inst:7:4x1': 'bcbe9c5b851df6f522b733fda950831ecc9abed3e97ee9e64d017ce1268365b4',
    '3inst:7:5x7': 'fb62c5cd49408cf96dd8738a8349bd7e8381527f2c194c154c1f70012f0d0bb7',
    '3inst:7:8x8': '578e949caf5437f34fa6c0fa293dd7d76f1ede06b223a0b4e79a0b7042e45f93',
    'mcg:1:1x1': '34da707c3ab5e155c90fce537b4bc42199432c68521816202387c63c937e876a',
    'mcg:1:1x4': 'd021c79f1ca7b9d3f9d612b71c5569408039e37807d94462dc885f1369d7df54',
    'mcg:1:4x1': 'a8decff2f1c2c422a1e06a1ee039006b1824ca227e3cf3fae53ee6a4f080f12a',
    'mcg:1:5x7': '71ad0644108f8a5e56a6bd676291588ca27a6c102a08bc9b1d12fe6db2413b67',
    'mcg:1:8x8': '0d3399e5783a3d97e939d47329f317dc2addc529f01b852f0187031f2e7353a1',
    'mcg:2.5:1x1': '7f8ceb72fac32ccc603b172c97bef85fd2cbb774c4bbd900e274d4c09137ec71',
    'mcg:2.5:1x4': '7b5682075770c9adffbc1b468171799e46b9345d864c1f502e7d97204ba00175',
    'mcg:2.5:4x1': '2daf73b16a744ab10c9d6dc24d02f93ddd4131fdcc3059131676854bdee267e2',
    'mcg:2.5:5x7': '0162e3757b3435033d679fd44a79030ede6d28aec8ba9b153663aafb7c1a3380',
    'mcg:2.5:8x8': '82383ba3e9cd03dfa48bfa7bf0f069ac62f53e73da0fa24eda19a942f301353b',
    'mcg:4:1x1': 'ac5f3f3d0d85fd6f758129bc1228fe9069cd98d8299e97215755663ad150790d',
    'mcg:4:1x4': '160fa25acd7b47fa754c7706a023a13cb44d5eb46de5a96d02e0a5dc4139240f',
    'mcg:4:4x1': '79ad81f39313fe43be505fb544f1c13d079069156a9dfb81196d9b6ead02109a',
    'mcg:4:5x7': '7d1da34312c2e3fab3fce438354b8a7ef66c77262fa7a9ee12a3c838ab5891cd',
    'mcg:4:8x8': '6b06ba2e478b36e0c9ea3fa524e98917f788f3cd299094382f1f5c906f5b4424',
    'mcg:5.5:1x1': '1c6283fbcc451a502e02e2dc09e6064b7ccb62d3146b44cd414906597c35303c',
    'mcg:5.5:1x4': '88c659125b084691fdc671092a0816a5c9e55cc7b2ca9cfa497fde85f6f877bd',
    'mcg:5.5:4x1': '876df633f6944f4b8053f86da144b1654194fab06d5f3918ea00b314377f6e0f',
    'mcg:5.5:5x7': '9d222ce27efcd88b6a4b07256d538237a227a1bf4950df454252cebc3c903adb',
    'mcg:5.5:8x8': '8b030af698fc1647f67b69f0c52af20b4f03b88485f6f03534b60b45f06ad350',
    'mcg:7:1x1': '8a673322aca6c20e877db51572624dfa7888f8fab9b59abff5b14e6d8976ebd1',
    'mcg:7:1x4': '2568186d219e7fbf9b279467a8e542819fe4a094e417c0dfeabaebda9adb11ad',
    'mcg:7:4x1': 'add3a751431990e74deea36056f7cfcf28de6e2e6374fd74e2004f696711f0dd',
    'mcg:7:5x7': '50e036f54b04a55c1d43feb1e044bec34c23baf006ba12add012f817851da597',
    'mcg:7:8x8': '4512353c820cf34755947630c0252c95f19771cfb497fbefdcfa0dcd5c6b1a6b',
    'mul1:1:1x1': '9c4d48906c45fc1f5973a3b73531bb7e841881c6f1bf62eca13c71e83c56e044',
    'mul1:1:1x4': '8b3b71b528c171f696042126a519470ec285771709f7e4cdf2c59dbc9eb66eec',
    'mul1:1:4x1': '41eb78fdbd4d79478727b100294633ab42e1ca3cba091188941a2e6e098eb84e',
    'mul1:1:5x7': '23b4f07c2ec9192c71247334c531119916ecfa6093511da5ac4780cbaaa71d27',
    'mul1:1:8x8': 'dc0bd1298ed82fe340604664c8d669d5877abe3d599e57f504d3119d9f0dc56a',
    'mul1:2.5:1x1': 'e502f807e658d0fc325d6f438c7a64cdadb6c0fe339625c468fb03217d7888db',
    'mul1:2.5:1x4': '422f649a3948e0fc905d84721ba69e3c5620fad4dff7c396161632347654241e',
    'mul1:2.5:4x1': 'a1ab8ebb2c674986f5254fede6b5262894e45a6250b6101a0ceb06f2b675ea00',
    'mul1:2.5:5x7': '7b606a771c96a047fdcadf8e44137442dd2604df1172fe75c72c5df99fbc3f13',
    'mul1:2.5:8x8': '67e5609dd945ac4e8a1efb9ae5a306d50f9e240a3a87475291c9f6eeb84b6872',
    'mul1:4:1x1': '196d9502e11a0f6a13deeed2df74f6ad7e4f1e5de2ce926d250f9df902e58001',
    'mul1:4:1x4': 'bbb7aac3e53fb62e2a1068744950ea4ecd3e0bae0add5940271b816e7134c1ee',
    'mul1:4:4x1': 'd1cae946690f62e5d0cab242cc884baa2e66094543389e114a6dfad71b3c80f3',
    'mul1:4:5x7': 'cc4582a56100b99b1f0e0387916b9a17c39ea61d7b7ee7926249d3a586347b1b',
    'mul1:4:8x8': 'c89f07249f859189fe74997dfb80d20f26803cf1654d55889d388e994cd07945',
    'mul1:5.5:1x1': '8cd7fcb71fcaebfe36266196dfb2b8ac90a59cffc1b5e662a4350daf70578c1a',
    'mul1:5.5:1x4': '2cbecc2a92f1755e4d2ba0d282816231352ce92a6fcd6c380e75b98f08781061',
    'mul1:5.5:4x1': '55b9fb3692c5dcdae786767cad2978d3684c1791724aff3b40544e28527269f5',
    'mul1:5.5:5x7': 'c136cd6b6860630903b41527ded0a90d7bba857e1df7fd641fdc452ff84b36b7',
    'mul1:5.5:8x8': '918f113a12f2308a439dfe1010b8c09127d4dba58d71f719fe161cac32374a7c',
    'mul1:7:1x1': 'dbe290c95f8ebd0c072835f9ab3ca2ebc06c2ffcd991b0f057639dd1b2714918',
    'mul1:7:1x4': '614b529fe1301dfaffd23227dd4b524cfd225722741cc38956fdc6cf3bdb1498',
    'mul1:7:4x1': 'f0578ffdd044d94a29c3ddafb04b506ec551dcadc830548d346788ecf53dbba5',
    'mul1:7:5x7': '22ffaf17f9456a926df7bf30e266be0f8488637a8e87faae3190f007422792be',
    'mul1:7:8x8': '6980f6d20905e8053edf2b84e92ca905b0cd5838bcf09eac5747f1760c844fc7',
}
_GOLDEN_DENSE_SHAPE_SAMPLES = {
    '3inst:1.5:8x16': {(0, 0): 0.0015798047974158258, (127, 255): -0.004239633885827486},
    '3inst:1:8x16': {(0, 0): -0.009818961806104224, (127, 255): -0.014569799143288261},
    '3inst:2.5:16x24': {(0, 0): -6.228145401010445e-05, (129, 257): -0.09237010567858307, (255, 383): 0.0022305821518227025},
    '3inst:2.5:16x8': {(0, 0): 0.19830210369775614, (129, 33): 0.003413244202832294, (255, 127): -0.003379062803096747},
    '3inst:2.5:8x16': {(0, 0): 0.004110164823146094, (127, 255): -0.10542893477406776},
    '3inst:2:8x16': {(0, 0): 0.002162691349951731, (127, 255): 0.07120174457668327},
    '3inst:3.5:8x16': {(0, 0): 0.0018739242477749608, (127, 255): -0.0006616860372190571},
    '3inst:3:8x16': {(0, 0): 0.0027630099177145036, (127, 255): -0.11820556262986769},
    '3inst:4.5:8x16': {(0, 0): -0.0017829370282385056, (127, 255): -0.000523596557585826},
    '3inst:4:16x24': {(0, 0): 0.0030000441499034008, (129, 257): 0.008672778360434544, (255, 383): -0.01740378235271578},
    '3inst:4:16x8': {(0, 0): -0.003340214380127553, (129, 33): 0.06007106948291607, (255, 127): -0.09569696102175833},
    '3inst:4:8x16': {(0, 0): 0.0005199442859833415, (127, 255): -1.4427193392451764e-06},
    '3inst:5.5:8x16': {(0, 0): 0.008298228578951225, (127, 255): 0.0006981249476751836},
    '3inst:5:8x16': {(0, 0): -0.00016697991631176018, (127, 255): -0.005355542330462975},
    '3inst:6.5:8x16': {(0, 0): -0.010383618159096388, (127, 255): 0.1776768920535687},
    '3inst:6:8x16': {(0, 0): -0.0073638970857281515, (127, 255): -0.016823798493533087},
    '3inst:7.5:8x16': {(0, 0): 0.0786378809280563, (127, 255): -0.009729042451667167},
    '3inst:7:8x16': {(0, 0): -0.0049737963573050865, (127, 255): 0.0237156038367061},
    '3inst:8:8x16': {(0, 0): -0.026055094186403928, (127, 255): 0.0003727131908597411},
    'mcg:1.5:8x16': {(0, 0): -0.006306042356243301, (127, 255): 0.07642834058788127},
    'mcg:1:8x16': {(0, 0): -0.005532966923965428, (127, 255): 0.18893122941790352},
    'mcg:2.5:16x24': {(0, 0): -0.00419904742830468, (129, 257): 0.020394955232774247, (255, 383): -0.002855720399548291},
    'mcg:2.5:16x8': {(0, 0): -0.005576790658260221, (129, 33): -0.00018237878800442256, (255, 127): 0.04855301447156531},
    'mcg:2.5:8x16': {(0, 0): -0.027294490323015435, (127, 255): -0.0500045805717377},
    'mcg:2:8x16': {(0, 0): -0.028047697736838004, (127, 255): -0.010893241160019333},
    'mcg:3.5:8x16': {(0, 0): 0.0021505610672907247, (127, 255): 0.0014424247097188925},
    'mcg:3:8x16': {(0, 0): 0.06131336849284716, (127, 255): -0.10685964573053758},
    'mcg:4.5:8x16': {(0, 0): 0.1279850243058718, (127, 255): 0.029176426035490963},
    'mcg:4:16x24': {(0, 0): -0.008225588679096063, (129, 257): -0.0736112717963806, (255, 383): 0.059068371022590285},
    'mcg:4:16x8': {(0, 0): -0.04229960050963655, (129, 33): 0.005510914096689135, (255, 127): -0.003563691089105701},
    'mcg:4:8x16': {(0, 0): 0.01856260101362757, (127, 255): -0.0790187921633674},
    'mcg:5.5:8x16': {(0, 0): -0.006725769711962918, (127, 255): -0.002901204697680626},
    'mcg:5:8x16': {(0, 0): -0.012397610221945854, (127, 255): 0.004489462598030501},
    'mcg:6.5:8x16': {(0, 0): 0.043968585720790425, (127, 255): 0.011587522953746536},
    'mcg:6:8x16': {(0, 0): -0.006505741166051848, (127, 255): 0.00038458356668158574},
    'mcg:7.5:8x16': {(0, 0): -0.008442080683920475, (127, 255): 0.023217018729567926},
    'mcg:7:8x16': {(0, 0): 0.010186350272419993, (127, 255): 0.05759470044677073},
    'mcg:8:8x16': {(0, 0): 0.0014980311359238422, (127, 255): -0.009160258402957309},
    'mul1:1.5:8x16': {(0, 0): 0.007898371239442259, (127, 255): -0.05150420712540436},
    'mul1:1:8x16': {(0, 0): -0.005116553364838957, (127, 255): 0.004061394956536906},
    'mul1:2.5:16x24': {(0, 0): 0.01795243792562574, (129, 257): 0.004677199835994907, (255, 383): -0.0409079688641043},
    'mul1:2.5:16x8': {(0, 0): -0.001084916065675621, (129, 33): -0.000969038400851822, (255, 127): 0.0097075506957243},
    'mul1:2.5:8x16': {(0, 0): 0.006565501720615446, (127, 255): -0.020996059443557872},
    'mul1:2:8x16': {(0, 0): 0.046028358330289613, (127, 255): -0.0366802848429444},
    'mul1:3.5:8x16': {(0, 0): -0.0008712860848536477, (127, 255): 0.00017227219158399973},
    'mul1:3:8x16': {(0, 0): -0.00802123805658539, (127, 255): 0.0018960731891423668},
    'mul1:4.5:8x16': {(0, 0): -0.0035918484778962867, (127, 255): 0.005179005497488728},
    'mul1:4:16x24': {(0, 0): 0.034231277748985725, (129, 257): -0.0025336725672309183, (255, 383): -0.00035932901727431243},
    'mul1:4:16x8': {(0, 0): 4.332771345372257e-05, (129, 33): 0.016989165036278564, (255, 127): -0.02555887168060162},
    'mul1:4:8x16': {(0, 0): 0.0003810717768159558, (127, 255): -0.010113229229284922},
    'mul1:5.5:8x16': {(0, 0): -0.004062441982156884, (127, 255): -0.006438253799576631},
    'mul1:5:8x16': {(0, 0): -0.03558256010552085, (127, 255): 0.004024136042390937},
    'mul1:6.5:8x16': {(0, 0): -0.005897632025195776, (127, 255): -0.002612493514272174},
    'mul1:6:8x16': {(0, 0): -1.354955369235817e-05, (127, 255): 0.003181017470792468},
    'mul1:7.5:8x16': {(0, 0): -0.0975870085010513, (127, 255): 0.0051270050472624765},
    'mul1:7:8x16': {(0, 0): -0.04641721554287414, (127, 255): 0.05143366500102786},
    'mul1:8:8x16': {(0, 0): -0.04340468620388549, (127, 255): 0.032063451033716106},
}
# Qwen3.8-27B 4.00bpw lm_head geometry slice: K=6, MUL1, in=5120, out=256, trellis (320,16,96), T=4.
_GOLDEN_LMHEAD_ROTATED_SHA256 = "321a425d8df19d3e890c2e2d03b18808097e34554243dc9d783e531fcbbc3f93"
_GOLDEN_LMHEAD_DENSE_SAMPLES = {
    (0, 0): 0.01349427205732034,
    (127, 128): 0.03832246366002322,
    (5119, 255): -0.034271204718454115,
    (4096, 129): 0.031013023814523394,
}
_GOLDEN_LMHEAD_XROT_SAMPLES = {
    (0, 0): -0.06308563717940824,
    (1, 2048): -0.08243700412953046,
    (3, 5119): 0.008611018282920994,
}
_GOLDEN_LMHEAD_Z_SAMPLES = {
    (0, 0): 2.101195093954139,
    (1, 255): 1.9933953722113422,
    (2, 129): 5.822863695691664,
    (3, 128): -4.9844364242057715,
}
_GOLDEN_LMHEAD_Y_SAMPLES = {
    (0, 0): 0.38604020133002026,
    (1, 255): 2.6925132489693677,
    (2, 129): -1.8535889035864346,
    (3, 128): 2.8258875558186674,
}

def main(argv):
    if "--self-test" in argv[1:]:
        return _golden_self_test()
    if "--show-codebook" in argv[1:]:
        i = argv.index("--show-codebook")
        if i + 1 >= len(argv):
            print("usage: exl3_oracle.py --show-codebook CODEBOOK [--index N]", file=sys.stderr)
            return 2
        cb = argv[i + 1]
        idx = 0
        if "--index" in argv[1:]:
            j = argv.index("--index")
            if j + 1 >= len(argv):
                print("exl3_oracle: --index needs a value", file=sys.stderr)
                return 2
            idx = int(argv[j + 1])
        v = float(decode_codebook(np.array([idx], dtype=np.uint32), cb)[0])
        print(f"{cb} index {idx}: {v!r}")
        return 0
    print(__doc__.strip().split("Usage:")[1].strip(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except (BadEXL3, ValueError) as e:
        print(f"exl3_oracle: {e}", file=sys.stderr)
        sys.exit(2)
