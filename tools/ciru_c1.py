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
"""Decode a ggml C1_G16 tensor (type 45/46) out of a `*-CIRU-STRIX-IU4` trunk.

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
    tools/ciru_c1.py --self-test

What this does NOT do: write a runnable trunk. This fork still has no C1 block struct, so the repack that turns
C1 into Q8_0 for `llama-server` is a separate step (engine#3853).
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

C1_TYPES = {45: ("c1_g16_k2048", 2048, 1152), 46: ("c1_g16_k512", 512, 288)}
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


def write_test_gguf(path, aux=True, alignment=64):
    """A minimal v3 GGUF with hand-computable C1 values: k=512, 2 rows, 2 experts.

    Codes are all 0x21 (q = 1 then 2), every index byte is 5, `table[5] = (2.0, 0.5)` and the multipliers are
    0.125 / 0.5 / 0.25 / 2.0 for (expert 0 row 0, expert 0 row 1, expert 1 row 0, expert 1 row 1), so every value
    is exact in f32 and the `row` subcommand has a number to be wrong about.
    """
    k, rows, experts = 512, 2, 2
    weight = (bytes([0x21]) * (k // 2) + bytes([5]) * (k // 16)) * (rows * experts)
    table = np.zeros((experts, 256, 2), dtype=F16)
    table[:, 5] = (2.0, 0.5)
    tensors = [("blk.0.ffn_up_exps.weight", (k, rows, experts), 46, weight)]
    if aux:
        scales = np.array([0.125, 0.5, 0.25, 2.0], dtype=F16).tobytes()   # ne0-fastest: expert*rows + row
        tensors += [("blk.0.ffn_up_exps.c1_rows", (rows, experts), 1, scales),
                    ("blk.0.ffn_up_exps.c1_table", (2, 256, experts), 1, table.tobytes())]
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

        # The alignment the file declares is the one the offsets use: this writer pads to 64.
        with open(hand, "rb") as f:
            _tensors, data, alignment = parse_header(f.read(HEADER_READ))
        check("general.alignment is read, not assumed", alignment == 64, str(alignment))
        check("data section starts at the declared alignment", data % 64 == 0, str(data))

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
    args = parser.parse_args(argv)
    try:
        if args.cmd == "info":
            return cmd_info(args.path)
        return cmd_row(args.path, args.name, args.row, args.expert, args.centered)
    except (Bad, OSError, KeyError) as exc:
        print(f"ciru-c1: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
