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
rotated fp16 digests and dense samples against ExLlamaV3's independent CPU reference. Real-tensor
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
