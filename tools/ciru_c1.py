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
"""Decode a ggml C1_G16 tensor (the publisher's types 43-46) out of a `*-CIRU-STRIX-IU4` trunk.

C1 is a 4-bit codebook format that the CIRU runtime consumes in its own kernels. The layout below is read off
the publisher's runtime source (`runtime-v7.0.3-qwen4-source.tar.gz`): `ggml/src/ggml.c` for the block sizes,
`ggml/src/ggml-cuda/c1.cu` `c1_k16()` for the row layout and `c1_mat_id_reference()` for the scalar dequant.

  row     `k/2 + k/16` bytes: `k/2` code bytes, then `k/16` index bytes
          (k=2048 -> 1152, k=512 -> 288; those are the `type_size` values in `ggml.c`)
  group   one index byte per 16 values; group `g`'s 8 code bytes start at `g*8`, its index at `k/2 + g`
  value   `w = r * (d*q + m)` with `q` the 4-bit code, `(d, m)` the F16 pair `table[expert][index]`,
          `r` the F16 row multiplier `rows[expert][row]`
  order   plain low-nibble-first: code byte `j` holds elements `2j` (low) and `2j+1` (high)
  centred `LLAMA_C1_CENTERED=1` reads the code as `q - 8` and `m` as `m + 8*d`; it is off by default

The two F16 inputs are separate tensors, named `<weight>.c1_rows` (`{rows, n_expert}`) and `<weight>.c1_table`
(`{2, 256, n_expert}`) — `src/models/qwen4exp.cpp:477-500`.

    tools/ciru_c1.py info trunk.gguf                 # every C1 tensor with its K, rows and experts
    tools/ciru_c1.py row trunk.gguf blk.5.ffn_up_exps.weight --row 0 --expert 3
    tools/ciru_c1.py repack trunk.gguf out-q8_0.gguf     # a file llama.cpp can load
    tools/ciru_c1.py --self-test

`repack` turns a C1 trunk into a file this fork can load: every C1 row is decoded and quantised to Q8_0, the two
F16 aux tensors are folded in and dropped, and every other tensor is copied byte for byte. The fork has no C1
mul-mat, so a repack is the cheap way to *run* one of these checkpoints; a C1 kernel is a separate step.
"""
import argparse
import base64
import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

# All four widths are one layout and differ only in K, so one decoder covers them, but they are TWO numberings.
# 43/44 are the publisher's (`runtime-v7.0.3-qwen4-source.tar.gz` -> `ggml/src/ggml.c`); this fork at pin
# `21d201d7` defines only 45/46 (`third_party/llama.cpp/ggml/include/ggml.h:439-440`) and leaves 43/44 reserved
# with that meaning spelled out (`ggml.h:433`). So a k=2560 trunk is decoded and repacked to Q8_0 here -- it can
# never run as C1 on this build, because there is no such type in it. The publisher picks the width from the
# layer's shape, not the model's name: `src/models/qwen4exp.cpp:498-499` uses K2048/K512 when `n_embd == 2048`
# and K2560/K640 otherwise, i.e. a wider Qwen4 expert layer is 43/44 on their side.
C1_TYPES = {43: ("c1_g16_k2560", 2560, 1440), 44: ("c1_g16_k640", 640, 360),
            45: ("c1_g16_k2048", 2048, 1152), 46: ("c1_g16_k512", 512, 288)}

Q8_0 = 8
# (block elements, bytes per block) for the types a CIRU trunk carries besides C1. A type that is not here is
# refused by name rather than guessed: a repack that copies the wrong number of bytes corrupts silently.
CHUNK = 8 << 20
PLAIN_TYPES = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
               10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
               30: (1, 2)}   # bf16: the publisher's trunk carries one (0.03 GB) and it copies through untouched
F16 = np.float16
GGUF_ALIGN = 32
HEADER_READ = 1 << 26   # 64 MiB; the publisher's 20 GB trunk parses within 11 MB
GGUF_TYPES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 8: None, 10: 8, 11: 8, 12: 8}


class Bad(Exception):
    pass


def _str(buf, off):
    (n,) = struct.unpack_from("<Q", buf, off)
    return buf[off + 8:off + 8 + n].decode(), off + 8 + n


def _skip_value(buf, off, kind):
    """Advance past one GGUF metadata value. Arrays carry their element type and count."""
    if kind == 8:
        return _str(buf, off)[1]
    if kind == 9:
        etype, count = struct.unpack_from("<IQ", buf, off)
        off += 12
        for _ in range(count):
            off = _skip_value(buf, off, etype)
        return off
    size = GGUF_TYPES[kind]
    if size is None:
        raise Bad(f"unknown GGUF metadata type {kind}")
    return off + size


def parse_header(buf):
    try:
        return _parse_header(buf)
    except struct.error as exc:
        raise Bad(f"header runs past the {len(buf)} bytes read ({exc}); raise HEADER_READ") from None


def _parse_header(buf):
    """({name: (dims, type, offset)}, data_offset, alignment) from a GGUF header.

    Only the tensor table is kept, but `general.alignment` is read: a trunk that declares anything but 32 would
    shift every tensor offset, and a tool that decodes silently wrong numbers is worse than one that cannot run.
    """
    if buf[:4] != b"GGUF":
        raise Bad("not a GGUF file")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    if version != 3:
        raise Bad(f"GGUF version {version}, only v3 is read here")
    off, alignment = 24, GGUF_ALIGN
    for _ in range(n_kv):
        name, off = _str(buf, off)
        (kind,) = struct.unpack_from("<I", buf, off)
        if name == "general.alignment":
            if kind != 4:
                raise Bad(f"general.alignment is metadata type {kind}, not UINT32")
            (alignment,) = struct.unpack_from("<I", buf, off + 4)
            if alignment <= 0 or alignment % 4:
                raise Bad(f"general.alignment {alignment} is not a positive multiple of 4")
        off = _skip_value(buf, off + 4, kind)
    tensors = {}
    for _ in range(n_tensors):
        name, off = _str(buf, off)
        n_dims, = struct.unpack_from("<I", buf, off)
        off += 4
        dims = struct.unpack_from(f"<{n_dims}Q", buf, off)
        off += 8 * n_dims
        ttype, toff = struct.unpack_from("<IQ", buf, off)
        off += 12
        tensors[name] = (dims, ttype, toff)
    data = (off + alignment - 1) // alignment * alignment
    return tensors, data, alignment


def dequant_row(codes_idx, k, r, table, centered=False):
    """One row's `k/2 + k/16` bytes -> `k` float32 values."""
    half, groups = k // 2, k // 16
    if len(codes_idx) != half + groups:
        raise Bad(f"row is {len(codes_idx)} bytes, k={k} needs {half + groups}")
    codes = np.frombuffer(codes_idx[:half], dtype=np.uint8)
    index = np.frombuffer(codes_idx[half:], dtype=np.uint8)
    pair = table[index].astype(np.float32)
    d, m = pair[:, 0], pair[:, 1]
    if centered:
        m = m + 8.0 * d
    q = np.empty((groups, 16), dtype=np.float32)
    nib = codes.reshape(groups, 8)
    q[:, 0::2] = nib & 15
    q[:, 1::2] = nib >> 4
    if centered:
        q -= 8.0
    return (np.float32(r) * (d[:, None] * q + m[:, None])).reshape(-1)


def q8_0_values(blob):
    """A Q8_0 payload back to float32: one f16 scale then 32 int8 codes per 34-byte block."""
    out = []
    for start in range(0, len(blob), 34):
        (d,) = struct.unpack_from("<e", blob, start)
        codes = np.frombuffer(blob[start + 2:start + 34], dtype=np.int8).astype(np.float32)
        out.append(d * codes)
    return np.concatenate(out)


def stats(values):
    return {"n": int(values.size), "mean": float(values.mean()), "std": float(values.std()),
            "min": float(values.min()), "max": float(values.max())}


def c1_tensors(tensors):
    return {n: v for n, v in tensors.items() if v[1] in C1_TYPES}


def cmd_info(path):
    with open(path, "rb") as f:
        tensors, _, _ = parse_header(f.read(HEADER_READ))
    found = c1_tensors(tensors)
    if not found:
        print(f"{path}: no C1_G16 tensors")
        return 1
    for name, (dims, ttype, _) in sorted(found.items()):
        _, k, row_bytes = C1_TYPES[ttype]
        rows = dims[1] if len(dims) > 1 else 1
        experts = dims[2] if len(dims) > 2 else 1
        missing = [s for s in ("c1_rows", "c1_table") if f"{name[:name.rfind('.')]}.{s}" not in tensors]
        aux = "ok" if not missing else "MISSING " + ",".join(missing)
        print(f"{name}: {C1_TYPES[ttype][0]} k={dims[0]} rows={rows} experts={experts} row_bytes={row_bytes} aux={aux}")
    print(f"{len(found)} C1 tensor(s)")
    return 0


def cmd_row(path, name, row, expert, centered):
    with open(path, "rb") as f:
        tensors, data, _ = parse_header(f.read(HEADER_READ))
        if name not in tensors:
            raise Bad(f"no tensor {name}")
        dims, ttype, offset = tensors[name]
        if ttype not in C1_TYPES:
            raise Bad(f"{name} is type {ttype}, not a C1 type")
        k = dims[0]
        rows = dims[1] if len(dims) > 1 else 1
        experts = dims[2] if len(dims) > 2 else 1
        if not 0 <= row < rows:
            raise Bad(f"--row {row} is outside 0..{rows - 1} for {name}")
        if not 0 <= expert < experts:
            raise Bad(f"--expert {expert} is outside 0..{experts - 1} for {name}")
        expert_stride = rows * C1_TYPES[ttype][2]
        base = name[:name.rfind(".")]
        r_dims, r_type, r_off = tensors[f"{base}.c1_rows"]
        t_dims, t_type, t_off = tensors[f"{base}.c1_table"]
        if r_type != 1 or t_type != 1:
            raise Bad(f"aux tensors are types {r_type}/{t_type}, both must be F16")
        f.seek(data + offset + expert * expert_stride + row * C1_TYPES[ttype][2])
        raw = f.read(C1_TYPES[ttype][2])
        f.seek(data + r_off + (expert * r_dims[0] + row) * 2)
        (scale,) = struct.unpack("<e", f.read(2))
        f.seek(data + t_off + expert * t_dims[1] * 2 * 2)
        table = np.frombuffer(f.read(t_dims[1] * 2 * 2), dtype=F16).reshape(t_dims[1], 2)
    values = dequant_row(raw, k, scale, table, centered)
    used = sorted(set(raw[k // 2:]))
    print(f"{name} row={row} expert={expert} r={scale:.6g}")
    print(f"  index bytes used: {used[:8]}{' ...' if len(used) > 8 else ''}")
    print("  " + " ".join(f"{key}={value:.6g}" if isinstance(value, float) else f"{key}={value}"
                          for key, value in stats(values).items()))
    return 0


def write_test_gguf(path, aux=True, alignment=64, k=512, ttype=46, extra=None):
    """A minimal v3 GGUF with hand-computable C1 values: k=512 type 46 by default, 2 rows, 2 experts.

    Codes are all 0x21 (q = 1 then 2), every index byte is 5, `table[5] = (2.0, 0.5)` and the multipliers are
    0.125 / 0.5 / 0.25 / 2.0 for (expert 0 row 0, expert 0 row 1, expert 1 row 0, expert 1 row 1), so every value
    is exact in f32 and the `row` subcommand has a number to be wrong about.
    """
    rows, experts = 2, 2
    weight = (bytes([0x21]) * (k // 2) + bytes([5]) * (k // 16)) * (rows * experts)
    table = np.zeros((experts, 256, 2), dtype=F16)
    table[:, 5] = (2.0, 0.5)
    tensors = [("blk.0.ffn_up_exps.weight", (k, rows, experts), ttype, weight)]
    if aux:
        scales = np.array([0.125, 0.5, 0.25, 2.0], dtype=F16).tobytes()   # ne0-fastest: expert*rows + row
        tensors += [("blk.0.ffn_up_exps.c1_rows", (rows, experts), 1, scales),
                    ("blk.0.ffn_up_exps.c1_table", (2, 256, experts), 1, table.tobytes())]
    tensors += list(extra or [])
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1))
    head += struct.pack("<Q", 17) + b"general.alignment" + struct.pack("<II", 4, alignment)
    offsets, cursor = [], 0
    for name, dims, ttype, blob in tensors:
        head += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims))
        head += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", ttype, cursor)
        offsets.append(cursor)
        cursor = (cursor + len(blob) + alignment - 1) // alignment * alignment
    body = bytearray()
    for (name, dims, ttype, blob), start in zip(tensors, offsets):
        body += bytes(start - len(body)) + blob
    head += bytes((len(head) + alignment - 1) // alignment * alignment - len(head))
    with open(path, "wb") as f:
        f.write(bytes(head) + bytes(body))


def _kv_end(buf):
    """Where the metadata block ends, so it can be copied verbatim instead of re-encoded."""
    _, _, n_kv = struct.unpack_from("<IQQ", buf, 4)
    off = 24
    for _ in range(n_kv):
        _, off = _str(buf, off)
        (kind,) = struct.unpack_from("<I", buf, off)
        off = _skip_value(buf, off + 4, kind)
    return off


def _plain_layout(ttype):
    """(block elements, bytes per block) for a type this repack copies through, or a named refusal."""
    if ttype not in PLAIN_TYPES:
        raise Bad(f"type {ttype} is not a type this repack copies through ({sorted(PLAIN_TYPES)})")
    return PLAIN_TYPES[ttype]


def _plain_bytes(dims, ttype):
    block, size = _plain_layout(ttype)
    elements = 1
    for d in dims:
        elements *= d
    if elements % block:
        raise Bad(f"{elements} elements is not a multiple of type {ttype}'s block {block}")
    return elements // block * size


def _c1_rows(f, data, tensors, name, dims, ttype, offset, centered):
    """Yield one C1 tensor's rows as float32, in `ne0`-fastest order, expert by expert."""
    _, k, row_bytes = C1_TYPES[ttype]
    rows = dims[1] if len(dims) > 1 else 1
    experts = dims[2] if len(dims) > 2 else 1
    base = name[:name.rfind(".")]
    try:
        r_dims, r_type, r_off = tensors[f"{base}.c1_rows"]
        t_dims, t_type, t_off = tensors[f"{base}.c1_table"]
    except KeyError as exc:
        raise Bad(f"{name}: the {exc.args[0].rsplit('.', 1)[-1]} companion is missing") from None
    if r_type != 1 or t_type != 1:
        raise Bad(f"{name}: aux tensors are types {r_type}/{t_type}, both must be F16")
    for expert in range(experts):
        f.seek(data + t_off + expert * t_dims[1] * 2 * 2)
        table = np.frombuffer(f.read(t_dims[1] * 2 * 2), dtype=F16).reshape(t_dims[1], 2)
        for row in range(rows):
            f.seek(data + offset + expert * rows * row_bytes + row * row_bytes)
            raw = f.read(row_bytes)
            f.seek(data + r_off + (expert * r_dims[0] + row) * 2)
            (scale,) = struct.unpack("<e", f.read(2))
            yield dequant_row(raw, k, scale, table, centered)


def _payload_bytes(dims, ttype):
    """A tensor's payload length, computed from its dims so the header can be written before the data."""
    elements = 1
    for d in dims:
        elements *= d
    block, size = _plain_layout(ttype)
    if elements % block:
        raise Bad(f"{elements} elements is not a multiple of type {ttype}'s block {block}")
    return elements // block * size


def cmd_repack(path, out, centered=False):
    """C1 trank -> one file this fork loads: rows to Q8_0, companions folded in, everything else copied."""
    from hgn_to_gguf import quantise_q8_0   # the Q8_0 writer already exists there; a second one would drift

    with open(path, "rb") as f:
        buf = f.read(HEADER_READ)
        tensors, data, alignment = parse_header(buf)
        version, _, n_kv = struct.unpack_from("<IQQ", buf, 4)
        kv = buf[24:_kv_end(buf)]
        found = c1_tensors(tensors)
        if not found:
            raise Bad(f"{path} carries no C1_G16 tensors: there is nothing to repack")
        drop = set()
        for name in found:
            drop |= {f"{name[:name.rfind('.')]}.c1_rows", f"{name[:name.rfind('.')]}.c1_table"}
        order = [n for n in tensors if n not in drop]
        plan = []
        for name in order:
            dims, ttype, offset = tensors[name]
            plan.append((name, dims, Q8_0 if ttype in C1_TYPES else ttype, offset, ttype))

        head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(plan), n_kv)) + kv
        cursor, starts = 0, []
        for name, dims, ttype, _, _ in plan:
            if ttype == Q8_0 and tensors[name][1] in C1_TYPES:
                elements = 1
                for d in dims:
                    elements *= d
                size = elements // 32 * 34
            else:
                size = _payload_bytes(dims, ttype)
            head += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims))
            head += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", ttype, cursor)
            starts.append((cursor, size))
            cursor = (cursor + size + alignment - 1) // alignment * alignment
        head += bytes((len(head) + alignment - 1) // alignment * alignment - len(head))

        written = 0
        with open(out, "wb") as g:
            g.write(bytes(head))
            written = len(head)
            for (name, dims, ttype, offset, source_type), (start, size) in zip(plan, starts):
                pad = start - (written - len(head))
                if pad:
                    g.write(bytes(pad))
                if source_type in C1_TYPES:
                    wrote = 0
                    for values in _c1_rows(f, data, tensors, name, dims, source_type, offset, centered):
                        chunk = quantise_q8_0(values)
                        g.write(chunk)
                        wrote += len(chunk)
                    if wrote != size:
                        raise Bad(f"{name}: wrote {wrote} bytes, the header says {size}")
                else:
                    # a 20 GB trunk's largest tensor is hundreds of MB: copy it in slices, not in one read
                    f.seek(data + offset)
                    remaining = size
                    while remaining:
                        chunk = f.read(min(remaining, CHUNK))
                        if not chunk:
                            raise Bad(f"{name}: the file ends {remaining} bytes into this tensor")
                        g.write(chunk)
                        remaining -= len(chunk)
                written += size

    for name in found:
        print(f"{name}: {C1_TYPES[tensors[name][1]][0]} -> q8_0")
    print(f"repacked {len(found)} C1 tensor(s) to Q8_0, folded and dropped {len(drop)} companion(s), "
          f"{len(order)} tensors -> {out} ({cursor} bytes of data)")
    return 0


def run_cli(args):
    """stdout+stderr and the exit code of this tool as a subprocess, so the CLI path is what the test exercises."""
    proc = subprocess.run([sys.executable, os.path.abspath(__file__), *args], capture_output=True, text=True)
    return proc.stdout + proc.stderr, proc.returncode


def self_test():
    fails, checks = [], 0

    def check(what, ok, detail=""):
        nonlocal checks
        checks += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {what}{'' if ok else ' -- ' + detail}")
        if not ok:
            fails.append(what)

    # The row size in ggml.c is the per-row byte count these two constants produce.
    for _kind, (_n, k, row_bytes) in C1_TYPES.items():
        check(f"k={k} row is {k // 2 + k // 16} bytes = type_size {row_bytes}", k // 2 + k // 16 == row_bytes)

    # One group of 16 values: 8 code bytes then the index byte, values r*(d*q + m).
    table = np.zeros((256, 2), dtype=F16)
    table[7] = (0.25, -0.125)
    codes = bytes([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE])
    raw = codes + bytes([7])
    got = dequant_row(raw, 16, 2.0, table)
    want = np.array([2.0 * (0.25 * q - 0.125) for q in range(16)], dtype=np.float32)
    check("low nibble first, then high, within a code byte", np.array_equal(got, want), f"{got[:4]} != {want[:4]}")

    # The group's own index byte picks the table entry, so a different index changes every value in the group.
    table[9] = (1.0, 0.5)
    other = dequant_row(codes + bytes([9]), 16, 2.0, table)
    check("index byte selects the affine entry", not np.array_equal(got, other))

    # Centred reads the code as q-8 and shifts m by 8*d: the q=8 value lands on the same point as q=0 uncentred.
    centred = dequant_row(codes + bytes([7]), 16, 2.0, table, centered=True)
    check("centred and uncentred agree on the same code", np.allclose(centred, got), f"{centred[:2]} != {got[:2]}")

    # A full 2048-wide row: the index block starts at k/2, not at the end of the row.
    k = 2048
    raw = bytes([0x00] * (k // 2)) + bytes([7] * (k // 16))
    values = dequant_row(raw, k, 3.0, table)
    check("k=2048 row decodes to 2048 values", values.size == k, str(values.size))
    check("all codes 0 -> every value is r*m", np.allclose(values, 3.0 * -0.125), str(values[0]))

    # The row subcommand is where the evidence numbers come from, and it reads a file, not a buffer: build a trunk
    # with hand-computable values and run the CLI on it, so a breakage there is red here.
    with tempfile.TemporaryDirectory() as tmp:
        hand = os.path.join(tmp, "hand.gguf")
        write_test_gguf(hand)
        name = "blk.0.ffn_up_exps.weight"
        out, rc = run_cli(["row", hand, name, "--row", "0", "--expert", "1"])
        # codes all 0x21 -> q = 1, 2; index 5 -> table (2.0, 0.5); r = 0.25 -> 0.625 and 1.125
        want = "mean=0.875 std=0.25 min=0.625 max=1.125"
        check("row subcommand decodes a trunk file exactly", rc == 0 and want in out, f"rc={rc} {out.strip()}")
        out, rc = run_cli(["row", hand, name, "--row", "2"])
        check("--row past the tensor is refused", rc == 1 and "outside 0..1" in out, f"rc={rc} {out.strip()}")
        out, rc = run_cli(["row", hand, name, "--expert", "9"])
        check("--expert past the tensor is refused", rc == 1 and "outside 0..1" in out, f"rc={rc} {out.strip()}")

        missing = os.path.join(tmp, "noaux.gguf")
        write_test_gguf(missing, aux=False)
        out, rc = run_cli(["info", missing])
        check("info names the missing aux tensors", rc == 0 and "aux=MISSING c1_rows,c1_table" in out, out.strip())
        out, rc = run_cli(["row", missing, name])
        check("row on a trunk without aux reports, does not traceback", rc == 1 and "Traceback" not in out,
              out.strip()[-120:])

        # repack is the step that makes a C1 trunk loadable, so it is tested on the same hand-computable file:
        # the tensor must come out as Q8_0 with its dims, both companions must be gone, and the values must move
        # only by the Q8_0 rounding.
        packed = os.path.join(tmp, "packed.gguf")
        out, rc = run_cli(["repack", hand, packed])
        check("repack reports the C1 tensor it converted", rc == 0 and f"{name}: c1_g16_k512 -> q8_0" in out,
              out.strip()[-160:])
        with open(packed, "rb") as f:
            ptensors, pdata, palign = parse_header(f.read(HEADER_READ))
        check("repack leaves no C1 tensor and no companion behind", set(ptensors) == {name}, str(sorted(ptensors)))
        check("repack keeps the dims and writes Q8_0", ptensors[name][0] == (512, 2, 2) and ptensors[name][1] == 8,
              str(ptensors.get(name)))
        check("repack pads to the alignment it declares", palign == 64 and pdata % 64 == 0, f"{palign} {pdata}")
        # The publisher's trunk carries one bf16 tensor (type 30) beside the C1 experts, so a repack that
        # refuses it -- or copies it with the wrong stride -- cannot produce a loadable file at all.
        bf = np.array([1.5, -2.25, 0.0, 65504.0], dtype="<f2").tobytes()
        with_bf16 = os.path.join(tmp, "with-bf16.gguf")
        write_test_gguf(with_bf16, extra=[("blk.0.attn_v.weight", (4, 1, 1), 30, bf)])
        bf_out = os.path.join(tmp, "with-bf16-packed.gguf")
        out, rc = run_cli(["repack", with_bf16, bf_out])
        check("repack copies a bf16 tensor through instead of refusing the trunk", rc == 0, out.strip()[-160:])
        with open(bf_out, "rb") as f:
            btensors, bdata, _ = parse_header(f.read(HEADER_READ))
            kept = btensors.get("blk.0.attn_v.weight")
            same = None
            if kept is not None:
                f.seek(bdata + kept[2])
                same = f.read(len(bf))
        check("the bf16 tensor keeps its type, dims and bytes", kept == ((4, 1, 1), 30, kept[2]) and same == bf,
              f"{kept} {same!r} != {bf!r}")
        # A type this tool does not copy has to name itself, not raise a bare KeyError: the first real trunk
        # (bf16, type 30) failed as `ciru-c1: 30`, which says nothing about what was wrong.
        for unknown in (99, 4):
            try:
                _payload_bytes((4, 1, 1), unknown)
                named = None
            except Bad as exc:
                named = str(exc)
            except KeyError:
                named = "KeyError"
            check(f"an uncopied type ({unknown}) is refused by name", named is not None
                  and named != "KeyError" and f"type {unknown} " in named, str(named))
        with open(hand, "rb") as f:
            htensors, hdata, _ = parse_header(f.read(HEADER_READ))
            base = name[:name.rfind(".")]
            f.seek(hdata + htensors[base + ".c1_rows"][2] + 2)      # expert 0 row 1, r = 0.5
            (scale,) = struct.unpack("<e", f.read(2))
            f.seek(hdata + htensors[base + ".c1_table"][2])
            htable = np.frombuffer(f.read(256 * 2 * 2), dtype=F16).reshape(256, 2)
            f.seek(hdata + htensors[name][2])
            source = dequant_row(f.read(288), 512, scale, htable)
        with open(packed, "rb") as f:
            f.seek(pdata + ptensors[name][2] + 512 // 32 * 34)       # row 1 is the second 512-value row
            repacked = q8_0_values(f.read(512 // 32 * 34))
        check("repacked row keeps the source values within Q8_0 rounding",
              repacked.size == source.size and np.allclose(repacked, source, atol=0.02),
              f"max |diff| = {np.abs(repacked - source).max():.4g}")
        out, rc = run_cli(["repack", missing, os.path.join(tmp, "never.gguf")])
        check("repack refuses a C1 tensor whose companions are missing", rc == 1 and "c1_rows companion is missing" in out,
              out.strip()[-120:])
        out, rc = run_cli(["repack", packed, os.path.join(tmp, "never2.gguf")])
        check("repack refuses a trunk with no C1 tensor at all", rc == 1 and "nothing to repack" in out,
              out.strip()[-120:])

        # The alignment the file declares is the one the offsets use: this writer pads to 64.
        with open(hand, "rb") as f:
            _tensors, data, alignment = parse_header(f.read(HEADER_READ))
        check("general.alignment is read, not assumed", alignment == 64, str(alignment))
        check("data section starts at the declared alignment", data % 64 == 0, str(data))

    # The widths a wider Qwen4 expert layer uses (types 43/44). Same layout, so the same hand-computable file at
    # k=2560 must decode to the same numbers and repack by name -- a trunk that only differs in K otherwise reaches
    # the "copied byte for byte" branch and produces a file the fork still cannot load, silently.
    with tempfile.TemporaryDirectory() as tmp:
        wide = os.path.join(tmp, "wide.gguf")
        write_test_gguf(wide, k=2560, ttype=43)
        name = "blk.0.ffn_up_exps.weight"
        out, rc = run_cli(["info", wide])
        check("info names a k=2560 tensor c1_g16_k2560", rc == 0 and "c1_g16_k2560" in out and "k=2560" in out,
              out.strip()[-120:])
        out, rc = run_cli(["row", wide, name, "--row", "0", "--expert", "1"])
        check("k=2560 row decodes to the same hand-computable values", rc == 0 and
              "mean=0.875 std=0.25 min=0.625 max=1.125" in out, f"rc={rc} {out.strip()}")
        wide_out = os.path.join(tmp, "wide-packed.gguf")
        out, rc = run_cli(["repack", wide, wide_out])
        check("repack converts a k=2560 tensor by name", rc == 0 and f"{name}: c1_g16_k2560 -> q8_0" in out,
              out.strip()[-160:])
        with open(wide_out, "rb") as f:
            wtensors, _, _ = parse_header(f.read(HEADER_READ))
        check("repacked k=2560 tensor keeps its dims as Q8_0",
              wtensors[name][0] == (2560, 2, 2) and wtensors[name][1] == 8, str(wtensors.get(name)))

    # The publisher's own bytes (engine#3853: the CPU decode is the oracle a later kernel is checked against).
    # A synthetic row proves this decoder is self-consistent; it cannot prove it agrees with the runtime that
    # WROTE the format -- both sides of a round trip here are this file's own arithmetic. These two rows are
    # real slices of the 20 GB trunk with the publisher's decode (`ggml-cuda/c1.cu`: w = r*(d*code + m))
    # evaluated independently in the fixture generator, and the comparison is bit-exact on 64 weights of each
    # width, so a nibble order, a d/m swap or a byte order that drifted is a named failure rather than a
    # plausible-looking repack. Provenance is in the fixture's own `provenance` stanza.
    fixture = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "fixtures", "c1",
                           "publisher_rows.json")
    try:
        with open(fixture) as fh:
            published = json.load(fh)
    except (OSError, ValueError) as exc:
        check("the publisher's C1 fixture is readable", False, str(exc))
        published = None
    if published is not None:
        for tag, width in (("46", "type 46 K=512"), ("45", "type 45 K=2048")):
            case = published["rows"][tag]
            row = base64.b64decode(case["row_b64"])
            (r,) = struct.unpack("<e", base64.b64decode(case["r_b64"]))
            table = np.frombuffer(base64.b64decode(case["table_b64"]), dtype="<f2").astype(np.float32)
            got = dequant_row(row, case["k"], r, table.reshape(256, 2))[:len(case["ref_bits"])]
            want = np.array([struct.unpack("<f", struct.pack("<I", v))[0] for v in case["ref_bits"]],
                            dtype=np.float32)
            bad = [(i, float(got[i]), float(want[i])) for i in range(want.size)
                   if got[i].tobytes() != want[i].tobytes()]
            check(f"a real {width} row decodes bit-identically to the publisher's values", not bad,
                  f"{len(bad)} of {want.size} differ, first {bad[:3]}")
            check(f"the {width} fixture row is the size ggml.c declares",
                  len(row) == case["k"] // 2 + case["k"] // 16, f"{len(row)} bytes for k={case['k']}")

    print(f"ciru-c1 self-test: {checks - len(fails)}/{checks} arms passed")
    return 1 if fails else 0


def main(argv):
    if "--self-test" in argv:
        return self_test()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    info = sub.add_parser("info", help="list the C1 tensors and whether their F16 aux tensors are present")
    info.add_argument("path")
    row = sub.add_parser("row", help="dequantize one row of one expert")
    row.add_argument("path")
    row.add_argument("name")
    row.add_argument("--row", type=int, default=0)
    row.add_argument("--expert", type=int, default=0)
    row.add_argument("--centered", action="store_true", help="LLAMA_C1_CENTERED=1 semantics")
    rep = sub.add_parser("repack", help="decode every C1 row to Q8_0 so llama.cpp can load the trunk")
    rep.add_argument("path")
    rep.add_argument("out")
    rep.add_argument("--centered", action="store_true", help="LLAMA_C1_CENTERED=1 semantics")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "info":
            return cmd_info(args.path)
        if args.cmd == "repack":
            return cmd_repack(args.path, args.out, args.centered)
        return cmd_row(args.path, args.name, args.row, args.expert, args.centered)
    except (Bad, OSError, KeyError) as exc:
        print(f"ciru-c1: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
