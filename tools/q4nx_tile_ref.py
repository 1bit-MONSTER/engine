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
"""q4nx_tile_ref.py -- an independent Python reading of the Q4NX tile kinds.

usage: tools/q4nx_tile_ref.py <tile-file> <q4_1|q4k|q8|q4s> [--json]

This is deliberately NOT a port of npu/forward/src/q4nx_dequant.c. It is written
from the byte-layout comments in npu/forward/include/q4nx_dequant.h, in Python,
with no shared code and no shared index expression. The value of the pair is
that a bug in the C index arithmetic shows up as a disagreement with this
formula, not as two copies of the same bug agreeing.

Layout (from q4nx_dequant.h, 2026-12-29):

  q4_1  5120 B  value[r][c] = code * scale[g*32+r] + zero[g*32+r]
                scale/zero bf16 at 0 and 512, index g*32+r; code byte
                1024 + (h*8+g)*256 + 8*j + rr/2, low nibble even rr.
  q4k   4736 B  value[r][c] = S[r]*scale[g*32+r]*nib + M[r]*min[g*32+r]
                u8 scale @0, u8 min @256 (index g*32+r); code byte c*16+r/2
                (low nibble even r, over r=0..31); S bf16 @4608, M bf16 @4672 (index r).
  q8    8704 B  value[r][c] = d[g*32+r] * q[c*32+r]
                d bf16 @0; q int8 @512.
  q4s   4608 B  value[r][c] = code * scale[g*32+r], code is two's complement.
                scale bf16 @0; code byte c*16+r/2 (low nibble even r, over r=0..31).

Every group is 32 columns; g = c/32, j = c%32.
"""
import json
import struct
import sys

ROWS, COLS = 32, 256


def _bf16(b, off):
    return struct.unpack("<f", struct.pack("<I", struct.unpack("<H", b[off:off + 2])[0] << 16))[0]


def q4_1(t):
    out = [0.0] * (ROWS * COLS)
    for r in range(ROWS):
        for c in range(COLS):
            g, j = c // 32, c % 32
            rr = r % 16
            byte = t[1024 + ((r // 16) * 8 + g) * 256 + 8 * j + rr // 2]
            code = (byte & 0xF) if rr % 2 == 0 else (byte >> 4)
            i = g * 32 + r
            out[r * COLS + c] = code * _bf16(t, 2 * i) + _bf16(t, 512 + 2 * i)
    return out


def q4k(t):
    out = [0.0] * (ROWS * COLS)
    for r in range(ROWS):
        S, M = _bf16(t, 4608 + 2 * r), _bf16(t, 4672 + 2 * r)
        for c in range(COLS):
            g = c // 32
            byte = t[512 + c * 16 + r // 2]
            nib = (byte & 0xF) if r % 2 == 0 else (byte >> 4)
            i = g * 32 + r
            out[r * COLS + c] = S * t[i] * nib + M * t[256 + i]
    return out


def q8(t):
    out = [0.0] * (ROWS * COLS)
    for r in range(ROWS):
        for c in range(COLS):
            g = c // 32
            q = struct.unpack("b", bytes([t[512 + c * 32 + r]]))[0]
            out[r * COLS + c] = _bf16(t, 2 * (g * 32 + r)) * q
    return out


def q4s(t):
    out = [0.0] * (ROWS * COLS)
    for r in range(ROWS):
        for c in range(COLS):
            g = c // 32
            byte = t[512 + c * 16 + r // 2]
            code = (byte & 0xF) if r % 2 == 0 else (byte >> 4)
            if code >= 8:
                code -= 16
            out[r * COLS + c] = code * _bf16(t, 2 * (g * 32 + r))
    return out


KINDS = {"q4_1": (q4_1, 5120), "q4k": (q4k, 4736), "q8": (q8, 8704), "q4s": (q4s, 4608)}


def read_tile(path, kind):
    fn, size = KINDS[kind]
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) != size:
        raise ValueError(f"{path}: {len(raw)} B, expected {size} B for a {kind} tile")
    return fn(raw)


def main(argv):
    if len(argv) < 3:
        print(__doc__.strip())
        return 2
    values = read_tile(argv[1], argv[2])
    if "--json" in argv:
        json.dump(values, sys.stdout)
        sys.stdout.write("\n")
    else:
        print(f"{argv[2]} {argv[1]}: {len(values)} values, first {values[0]!r}, "
              f"min {min(values)!r}, max {max(values)!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
