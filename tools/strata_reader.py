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
"""Read the Strata `.strata` v1.x container: header layouts, section table, Section 0 manifest (engine#3854).

The container facts here are written from the public MIT reader in
https://github.com/Niko1221/Strata (at 1503ce9): engine/include/strata/artifact/strata_layout.hpp,
engine/include/strata/artifact/strata_reader.hpp, engine/src/artifact/strata_reader.cpp, and
terminal/strata_control/strata_manifest.py. See NOTICE ("Strata"). Our own code; only the layout
facts are taken from theirs.

Container (v1.x):
  magic          8 bytes  "STRATA\\0\\1"
  at +8          flags u32 (format_minor = flags & 0xff), profile u16, num_sections u16 (= 6)
  section table  6 entries of 64 bytes: <QQ32sIIQ = file_offset, byte_length, sha256, section_id, flags, reserved
                 at 0x10 in the 4 KiB layout (every pack up to Strata 0.2.22), at 0x20 in the 16 KiB layout
                 (the re-adjusted Inkling SQ-20 and later; the u16 at 0x10 is a tile_layout_id, not read here)
  engram sha     32 bytes right after the table (0x190 in 4 KiB, 0x1a0 in 16 KiB)
  sections       4 KiB / 16 KiB aligned; S0 is the zstd-compressed JSON manifest (arch, config, ...);
                 S1 trunk, S2 pre-knowing, S3 expert directory, S4 expert bodies, S5 selfcheck

The two layouts are not named in the file. As in strata_layout.hpp, each section table is validated
strictly (section_id == index, page alignment, inside the file, no overlap, at least one section) and
whichever validates is taken; a header that validates as both, or neither, is refused with the reason.
A split pack (`<name>.strata.part-aa`, ...) carries its header in the first part only.

    tools/strata_reader.py info FILE.strata      # header, layout, section table, manifest
    tools/strata_reader.py dump FILE.strata      # the same as JSON
    tools/strata_reader.py --self-test

What this does NOT do yet: the family transcode into our GGUF reader (S1 manifest offsets to ggml tensors,
S4 expert bodies, FWHT de-rotation and the per-family tensor-name mapping). The S_K superblock codecs
(S1.5, S2_K..S6_K, S2_E8P, S8_K) and FWHT-128 are decoded here and pinned bit-exact against golden
vectors from the public MIT reference; S1.25 is not decoded by that reference and is refused by name.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile

MAGIC = b"STRATA\x00\x01"
NUM_SECTIONS = 6
PAGE_4K = 4096
PAGE_16K = 16384
TABLE_OFFSET_4K = 0x10
TABLE_OFFSET_16K = 0x20
SECTION_FMT = struct.Struct("<QQ32sIIQ")          # 64 bytes: offset, length, sha256, section_id, flags, reserved
EXPERT_FMT = struct.Struct("<HBBHHQIIII")         # 32 bytes: id, gu, dn, cluster, flags, body_offset, body_bytes, dn_offset, aux[2]
SECTION_NAMES = ("manifest", "trunk", "pre_knowing", "expert_directory", "expert_bodies", "selfcheck")
# S_K weight codecs (public MIT qwen4_strata_reader.py / Ling hand-off golden): 256 weights per superblock =
# fp16 D (2 B), four u8 sub-scales u (eff = D*u/255 per 64 weights), packed payload.
SK_BYTES = {"S1.25": 48, "S1.5": 58, "S2_K": 70, "S2_E8P": 70, "S3_K": 102, "S4_K": 134, "S5_K": 166, "S6_K": 198,
            "S8_K": 262}
_F32 = struct.Struct("<f")


def f32(x: float) -> float:
    """Round a Python float to IEEE binary32, matching a float32 numpy step bit for bit."""
    return _F32.unpack(_F32.pack(x))[0]


def _trit5_table() -> list:
    t = [[0, 0, 0, 0, 0] for _ in range(256)]  # 243..255 stay zero, as in the reference table
    for v in range(243):
        x = v
        for j in range(5):
            t[v][j] = (x % 3) - 1
            x //= 3
    return t


_TRIT5 = _trit5_table()


def decode_sk(raw: bytes, code: str, e8p_table: bytes | None = None) -> bytes:
    """Decode S1.5/S2_K..S6_K/S2_E8P/S8_K superblocks to little-endian float32 bytes (256 values each).

    Matches the public MIT reference decode_sk bit for bit for the eight codecs it implements (S1.25 is not
    decoded by that reference; it stays a named refusal here). S2_E8P needs the 2048-byte sq.e8p_tables (256 x 8).
    """
    if code not in SK_BYTES or code == "S1.25":
        raise StrataError(f"unsupported S_K codec {code!r}")
    sb = SK_BYTES[code]
    if len(raw) % sb != 0:
        raise StrataError(f"{code}: {len(raw)} bytes is not a multiple of the {sb}-byte superblock")
    if code == "S2_E8P" and (e8p_table is None or len(e8p_table) != 256 * 8):
        raise StrataError("S2_E8P needs the 2048-byte sq.e8p_tables")
    out = []
    for off in range(0, len(raw), sb):
        D = f32(struct.unpack_from("<e", raw, off)[0])
        eff = [f32(D * f32(raw[off + 2 + g] / 255.0)) for g in range(4)]
        pl = raw[off + 6:off + sb]
        if code == "S2_E8P":
            for g in range(4):
                for j in range(8):
                    idx = pl[g * 16 + 2 * j]
                    sgn = pl[g * 16 + 2 * j + 1]
                    for b in range(8):
                        mag = float(e8p_table[idx * 8 + b])
                        signed = -mag if (sgn >> b) & 1 else mag
                        out.append(f32(signed * eff[g]))
        elif code == "S1.5":
            trits = []
            for p in pl:
                trits.extend(_TRIT5[p])
            for i in range(256):
                out.append(f32(f32(trits[i]) * eff[i // 64]))
        elif code == "S8_K":
            for i, p in enumerate(pl[:256]):
                q = p - 256 if p >= 128 else p
                out.append(f32(f32(q) * eff[i // 64]))
        else:
            bits = int(code[1])
            half = ((1 << bits) - 1) / 2.0
            qs = []
            if bits == 2:
                for p in pl:
                    qs.extend((p >> (2 * j)) & 3 for j in range(4))
            elif bits == 3:
                lo = [((p >> (2 * j)) & 3) for p in pl[:64] for j in range(4)]
                hi = [((p >> j) & 1) for p in pl[64:96] for j in range(8)]
                qs = [a | (b << 2) for a, b in zip(lo, hi)]
            elif bits == 4:
                for p in pl:
                    qs.extend((p & 15, (p >> 4) & 15))
            elif bits == 5:
                lo = []
                for p in pl[:128]:
                    lo.extend((p & 15, (p >> 4) & 15))
                hi = [((p >> j) & 1) for p in pl[128:160] for j in range(8)]
                qs = [a | (b << 4) for a, b in zip(lo, hi)]
            elif bits == 6:
                lo = []
                for p in pl[:128]:
                    lo.extend((p & 15, (p >> 4) & 15))
                hi = [((p >> (2 * j)) & 3) for p in pl[128:192] for j in range(4)]
                qs = [a | (b << 4) for a, b in zip(lo, hi)]
            else:
                raise StrataError(f"unsupported S_K codec {code!r}")
            for i, q in enumerate(qs[:256]):
                out.append(f32(f32(q - half) * eff[i // 64]))
    return struct.pack(f"<{len(out)}f", *out)


def fwht128_cols(values) -> list:
    """Normalised Sylvester Walsh-Hadamard transform on each consecutive 128-value block (float32 steps)."""
    a = [f32(float(v)) for v in values]
    if len(a) % 128 != 0:
        raise StrataError(f"FWHT-128 needs a multiple of 128 values, got {len(a)}")
    for base in range(0, len(a), 128):
        h = 1
        while h < 128:
            for start in range(base, base + 128, 2 * h):
                for j in range(h):
                    u, v = a[start + j], a[start + j + h]
                    a[start + j] = f32(u + v)
                    a[start + j + h] = f32(u - v)
            h *= 2
    nrm = f32(1.0 / (128.0 ** 0.5))
    return [f32(x * nrm) for x in a]

PROFILES = {0: "tiered", 1: "unified", 2: "engram_shard", 3: "vision_shard"}
HEADER_NEED = 0x20 + NUM_SECTIONS * SECTION_FMT.size + 32
MAX_MANIFEST = 64 * 1024 * 1024
ZSTD_MAGIC = 0xFD2FB528


class StrataError(Exception):
    pass


def _probe_table(frame: bytes, table_off: int, page: int, file_size: int):
    """Validate the six section entries at table_off; return (entries, aligned, ids, ranges, any_section, why)."""
    entries = []
    try:
        for i in range(NUM_SECTIONS):
            off, length, sha, sid, flags, reserved = SECTION_FMT.unpack_from(frame, table_off + i * SECTION_FMT.size)
            entries.append({"file_offset": off, "byte_length": length, "sha256": sha,
                            "section_id": sid, "flags": flags, "reserved": reserved})
    except struct.error:
        return None, False, False, False, False, "section table past the header frame"
    aligned = True
    ids = True
    ranges = True
    any_section = False
    why = ""
    for i, e in enumerate(entries):
        if e["section_id"] != i:
            ids = False
            if not why:
                why = f"entry {i} has section_id {e['section_id']}"
        if e["byte_length"] == 0:
            continue
        any_section = True
        if e["file_offset"] % page != 0:
            aligned = False
            if not why:
                why = f"section {i} is not {page // 1024} KiB aligned (offset {e['file_offset']})"
        if e["file_offset"] < PAGE_4K:
            ranges = False
            if not why:
                why = f"section {i} has an impossible offset {e['file_offset']}"
        elif e["file_offset"] + e["byte_length"] < e["file_offset"]:
            ranges = False
            if not why:
                why = f"section {i} length overflows"
        elif file_size and e["file_offset"] + e["byte_length"] > file_size:
            ranges = False
            if not why:
                why = f"section {i} ends past the end of the file (truncated file?)"
    if ranges:
        live = sorted((e for e in entries if e["byte_length"]), key=lambda e: e["file_offset"])
        for a, b in zip(live, live[1:]):
            if b["file_offset"] < a["file_offset"] + a["byte_length"]:
                ranges = False
                if not why:
                    why = f"sections {a['section_id']} and {b['section_id']} overlap"
                break
    return entries, aligned, ids, ranges, any_section, why


def parse_header_frame(frame: bytes, file_size: int = 0) -> dict:
    """Parse a .strata header frame (at least HEADER_NEED bytes) into header fields; raises StrataError."""
    if len(frame) < HEADER_NEED:
        raise StrataError(f"short .strata header frame: {len(frame)} bytes, need {HEADER_NEED}")
    if frame[:8] != MAGIC:
        raise StrataError("invalid .strata magic (expected STRATA\\0\\1)")
    flags, profile, nsec = struct.unpack_from("<IHH", frame, 8)
    if nsec != NUM_SECTIONS:
        raise StrataError(f"unexpected .strata num_sections {nsec} (expected {NUM_SECTIONS})")
    ea, aa, ia, ra, anya, why_a = _probe_table(frame, TABLE_OFFSET_4K, PAGE_4K, file_size)
    eb, ab, ib, rb, anyb, why_b = _probe_table(frame, TABLE_OFFSET_16K, PAGE_16K, file_size)
    strict_a = aa and ia and ra and anya
    strict_b = ab and ib and rb and anyb
    if strict_a and strict_b:
        raise StrataError("ambiguous .strata header: section table reads as both 4 KiB and 16 KiB layout")
    if strict_b:
        layout, page, table_off, entries = "16k", PAGE_16K, TABLE_OFFSET_16K, eb
    elif aa and ia and anya:  # old rule: 4 KiB aligned, section_id == index, at least one section
        layout, page, table_off, entries = "4k", PAGE_4K, TABLE_OFFSET_4K, ea
    else:
        detail = f"4 KiB: {why_a or 'invalid'}; 16 KiB: {why_b or 'invalid'}"
        raise StrataError(f"neither .strata section table is valid ({detail})")
    engram_off = table_off + NUM_SECTIONS * SECTION_FMT.size
    engram_sha = bytes(frame[engram_off:engram_off + 32])
    tile_layout_id = struct.unpack_from("<H", frame, 0x10)[0] if layout == "16k" else 0
    return {
        "flags": flags,
        "format_minor": flags & 0xFF,
        "profile": profile,
        "profile_name": PROFILES.get(profile, f"unknown({profile})"),
        "layout": layout,
        "page_size": page,
        "table_offset": table_off,
        "tile_layout_id": tile_layout_id,
        "sections": entries,
        "engram_sha256": engram_sha,
    }


def read_header(path: str) -> dict:
    """Open a .strata file and return its parsed header (raises StrataError with the reason)."""
    if not os.path.isfile(path):
        raise StrataError(f"not a regular file: {path}")
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        frame = f.read(PAGE_4K)
    if frame[:8] != MAGIC:
        raise StrataError("does not begin with a STRATA v1.x header")
    hdr = parse_header_frame(frame, size)
    hdr["size"] = size
    return hdr


def read_section(path: str, hdr: dict, section_id: int, verify: bool = False) -> bytes:
    if not 0 <= section_id < NUM_SECTIONS:
        raise StrataError(f"bad section id {section_id}")
    e = hdr["sections"][section_id]
    if e["byte_length"] == 0:
        return b""
    if hdr["size"] and e["file_offset"] + e["byte_length"] > hdr["size"]:
        raise StrataError(f"section {section_id} ends past the end of the file")
    with open(path, "rb") as f:
        f.seek(e["file_offset"])
        data = f.read(e["byte_length"])
    if len(data) != e["byte_length"]:
        raise StrataError(f"section {section_id} short read ({len(data)} of {e['byte_length']} bytes)")
    if verify:
        want = e["sha256"]
        if any(want) and hashlib.sha256(data).digest() != want:
            raise StrataError(f"section {section_id} sha256 mismatch")
    return data


def _zstd_stored_decode(raw: bytes) -> bytes:
    """Decode a zstd frame made of stored/RLE blocks only (what the synthetic fixtures and the public
    strata_manifest.py test fixtures write). Compressed blocks need a zstd module."""
    if len(raw) < 6 or struct.unpack_from("<I", raw, 0)[0] != ZSTD_MAGIC:
        raise StrataError("Section 0 is not a zstd frame")
    d = raw[4]
    pos = 5
    single = bool(d >> 5 & 1)
    if not single:
        pos += 1
    pos += (0, 1, 2, 4)[d & 3]
    pos += {0: 1 if single else 0, 1: 2, 2: 4, 3: 8}[d >> 6]
    out = bytearray()
    while True:
        if pos + 3 > len(raw):
            raise StrataError("Section 0 zstd frame is cut short")
        h = raw[pos] | raw[pos + 1] << 8 | raw[pos + 2] << 16
        pos += 3
        last, kind, size = h & 1, (h >> 1) & 3, h >> 3
        if kind == 0:
            if pos + size > len(raw):
                raise StrataError("Section 0 stored block is cut short")
            out += raw[pos:pos + size]
            pos += size
        elif kind == 1:
            if pos + 1 > len(raw):
                raise StrataError("Section 0 RLE block is cut short")
            out += raw[pos:pos + 1] * size
            pos += 1
        else:
            raise StrataError("Section 0 uses a compressed zstd block (install zstandard)")
        if len(out) > MAX_MANIFEST:
            raise StrataError("Section 0 is larger than Strata reads")
        if last:
            return bytes(out)


def decompress_manifest(raw: bytes) -> bytes:
    try:
        from compression import zstd as module  # Python 3.14
        return module.decompress(raw)
    except ImportError:
        pass
    try:
        import zstandard
        return zstandard.ZstdDecompressor().decompress(raw, max_output_size=MAX_MANIFEST)
    except ImportError:
        return _zstd_stored_decode(raw)


def read_manifest(path: str, hdr: dict | None = None) -> dict:
    hdr = hdr or read_header(path)
    raw = read_section(path, hdr, 0, verify=True)
    if len(raw) > MAX_MANIFEST:
        raise StrataError("manifest larger than Strata reads")
    try:
        text = decompress_manifest(raw)
        return json.loads(text.decode("utf-8"))
    except StrataError:
        raise
    except Exception as exc:  # damaged zstd or JSON is a damaged file
        raise StrataError(f"Section 0 manifest cannot be read: {exc}") from None


def _manifest_expert_count(manifest: dict):
    """num_physical_layers x num_experts_per_layer when both are top-level positive numbers (None when absent);
    out-of-range factors raise, as in strata_layout.hpp."""
    if "num_physical_layers" not in manifest or "num_experts_per_layer" not in manifest:
        return None
    nl, ne = manifest["num_physical_layers"], manifest["num_experts_per_layer"]
    if not isinstance(nl, int) or not isinstance(ne, int) or nl <= 0 or ne <= 0 or nl > (1 << 20) or ne > (1 << 20):
        raise StrataError("manifest's num_physical_layers/num_experts_per_layer is not a usable expert count")
    return nl * ne


def read_expert_directory(path: str, hdr: dict, manifest: dict) -> dict:
    """Read Section 3: 32-byte StrataExpertEntry records, plus a u16 vram_load_order per entry when flag bit 0 is set.

    The 4 KiB layout carries the exact byte length; the 16 KiB layout pads Section 3 to a page, so the
    entry count is the manifest's (layers x experts) when it names both. Without a manifest count the
    length is exact, except a 16 KiB table without vram order may end in zero padding entries (trimmed).
    """
    if hdr["sections"][3]["byte_length"] == 0:
        return {"entries": [], "vram_load_order": []}
    s3 = read_section(path, hdr, 3, verify=True)
    has_order = (hdr["sections"][3]["flags"] & 1) != 0
    entry_size = EXPERT_FMT.size + (2 if has_order else 0)
    manifest_n = _manifest_expert_count(manifest) if hdr["layout"] == "16k" else None
    if hdr["layout"] == "16k" and manifest_n is not None:
        exact = len(s3) // entry_size
        if manifest_n > exact or len(s3) - manifest_n * entry_size >= hdr["page_size"]:
            raise StrataError(f"Section 3 ({len(s3)} B) does not match the manifest's {manifest_n} expert entries")
        n = manifest_n
    else:
        if len(s3) % entry_size != 0:
            raise StrataError("Section 3 " + ("v1.1 byte_length not a multiple of 34 B (32 B entry + 2 B vram_load_order)"
                                               if has_order else "byte_length not a multiple of 32 B StrataExpertEntry"))
        n = len(s3) // entry_size
    entries = []
    for i in range(n):
        vals = EXPERT_FMT.unpack_from(s3, i * EXPERT_FMT.size)
        entries.append({"expert_id": vals[0], "gu_code_id": vals[1], "dn_code_id": vals[2],
                        "cluster_id": vals[3], "flags": vals[4], "body_offset": vals[5],
                        "body_bytes": vals[6], "dn_offset": vals[7], "aux_offsets": [vals[8], vals[9]]})
    order = []
    if has_order:
        base = n * EXPERT_FMT.size
        order = list(struct.unpack_from(f"<{n}H", s3, base)) if n else []
    elif hdr["layout"] == "16k" and manifest_n is None:
        # padded 16 KiB Section 3 without a manifest count: trailing all-zero records are padding
        while entries and all(v == 0 for v in EXPERT_FMT.unpack_from(s3, (len(entries) - 1) * EXPERT_FMT.size)):
            entries.pop()
    return {"entries": entries, "vram_load_order": order}


def read_expert_body(path: str, hdr: dict, section4: bytes, body_offset: int, body_bytes: int) -> bytes:
    """Read one expert body from Section 4 at `body_offset` (StrataExpertEntry.body_offset/body_bytes)."""
    if body_offset < 0 or body_bytes < 0 or body_offset + body_bytes > len(section4):
        raise StrataError(f"expert body [{body_offset}, +{body_bytes}) is past the end of Section 4 ({len(section4)} B)")
    return section4[body_offset:body_offset + body_bytes]


def trunk_tensor_names(manifest: dict) -> list:
    ts = manifest.get("trunk_tensors")
    if not isinstance(ts, list):
        raise StrataError("manifest has no trunk_tensors list")
    return [t.get("name") if isinstance(t, dict) else None for t in ts]


def read_trunk_tensor(path: str, hdr: dict, manifest: dict, name: str, decode: bool = False,
                      e8p_table: bytes | None = None) -> bytes:
    """Read a Section 1 trunk tensor by manifest name; with decode=True return little-endian float32 bytes.

    Manifest entry fields follow the public MIT qwen4_strata_reader.py: offset (relative to Section 1's file
    offset), bytes, format (F32/BF16/F16 or an S_K codec name), shape (row-major, K last for S_K rows).
    """
    ts = manifest.get("trunk_tensors")
    if not isinstance(ts, list):
        raise StrataError("manifest has no trunk_tensors list")
    ent = next((t for t in ts if isinstance(t, dict) and t.get("name") == name), None)
    if ent is None:
        raise StrataError(f"no trunk tensor named {name!r} in the manifest")
    for k in ("offset", "bytes", "format", "shape"):
        if k not in ent:
            raise StrataError(f"trunk tensor {name!r} has no {k}")
    off, nbytes, fmt, shape = ent["offset"], ent["bytes"], ent["format"], ent["shape"]
    if not isinstance(off, int) or not isinstance(nbytes, int) or off < 0 or nbytes < 0:
        raise StrataError(f"trunk tensor {name!r}: bad offset/bytes")
    if not isinstance(shape, list) or not shape or any(not isinstance(d, int) or d <= 0 for d in shape):
        raise StrataError(f"trunk tensor {name!r}: bad shape")
    nvals = 1
    for d in shape:
        nvals *= d
    s1 = hdr["sections"][1]
    if off + nbytes > s1["byte_length"]:
        raise StrataError(f"trunk tensor {name!r} [{off}, +{nbytes}) is past the end of Section 1 ({s1['byte_length']} B)")
    with open(path, "rb") as f:
        f.seek(s1["file_offset"] + off)
        raw = f.read(nbytes)
    if len(raw) != nbytes:
        raise StrataError(f"trunk tensor {name!r}: short read")
    if not decode:
        return raw
    if fmt == "F32":
        if nbytes != nvals * 4:
            raise StrataError(f"trunk tensor {name!r}: F32 {nvals} values need {nvals * 4} B, entry has {nbytes}")
        return raw
    if fmt in ("BF16", "F16"):
        if nbytes != nvals * 2:
            raise StrataError(f"trunk tensor {name!r}: {fmt} {nvals} values need {nvals * 2} B, entry has {nbytes}")
        if fmt == "BF16":
            vals = []
            for i in range(0, nbytes, 2):
                bits = struct.unpack_from("<H", raw, i)[0] << 16
                vals.append(struct.unpack("<f", struct.pack("<I", bits))[0])
        else:
            vals = [struct.unpack_from("<e", raw, i)[0] for i in range(0, nbytes, 2)]
        return struct.pack(f"<{len(vals)}f", *vals)
    if fmt in SK_BYTES:
        if len(shape) != 2:
            raise StrataError(f"trunk tensor {name!r}: S_K tensor shape must be [rows, K], got {shape}")
        rows, k = shape
        sb = SK_BYTES[fmt]
        if k % 256 != 0 or nbytes != rows * (k // 256) * sb:
            raise StrataError(f"trunk tensor {name!r}: {fmt} [{rows},{k}] needs {rows * (k // 256) * sb} B, entry has {nbytes}")
        return decode_sk(raw, fmt, e8p_table)
    raise StrataError(f"trunk tensor {name!r}: unknown format {fmt!r}")


def _zstd_stored_frame(data: bytes) -> bytes:
    """A zstd frame with one stored block (the public test fixtures' shape; synthetic manifests are small)."""
    if len(data) < 256:
        fhd, fcs = 0x20, bytes([len(data)])
    else:
        fhd, fcs = 0x60, struct.pack("<H", len(data))
    block = (len(data) << 3) | 1  # last=1, kind=0 stored
    return struct.pack("<I", ZSTD_MAGIC) + bytes([fhd]) + fcs + struct.pack("<I", block)[:3] + data


def build_fixture(path: str, layout: str, manifest: dict, section_data: dict, profile: int = 0,
                  flags: int = 1, tile_layout_id: int = 0x1234, section_flags: dict | None = None) -> dict:
    """Write a synthetic .strata file in the given layout ('4k'/'16k') and return its expected header.
    section_data maps section_id -> bytes for non-manifest sections; Section 0 is the stored-zstd manifest.
    section_flags maps section_id -> flags (e.g. 1 for a Section 3 with vram_load_order)."""
    page, table_off = (PAGE_4K, TABLE_OFFSET_4K) if layout == "4k" else (PAGE_16K, TABLE_OFFSET_16K)
    section_flags = section_flags or {}
    sections = {0: _zstd_stored_frame(json.dumps(manifest, separators=(",", ":")).encode())}
    sections.update({k: bytes(v) for k, v in section_data.items() if k != 0})
    cur = page
    entries = []
    for sid in range(NUM_SECTIONS):
        data = sections.get(sid, b"")
        if not data:
            entries.append({"file_offset": 0, "byte_length": 0, "sha256": b"\0" * 32, "section_id": sid,
                            "flags": 0, "reserved": 0})
            continue
        if sid == 3 and layout == "16k":
            data = data + b"\0" * (-len(data) % PAGE_16K)  # Section 3 is padded to the page in the 16 KiB layout
        entries.append({"file_offset": cur, "byte_length": len(data), "sha256": hashlib.sha256(data).digest(),
                        "section_id": sid, "flags": section_flags.get(sid, 0), "reserved": 0})
        cur += len(data)
        cur += -cur % page
    frame = bytearray(page)
    frame[0:8] = MAGIC
    struct.pack_into("<IHH", frame, 8, flags, profile, NUM_SECTIONS)
    if layout == "16k":
        struct.pack_into("<H", frame, 0x10, tile_layout_id)
    for i, e in enumerate(entries):
        SECTION_FMT.pack_into(frame, table_off + i * 64, e["file_offset"], e["byte_length"], e["sha256"],
                              e["section_id"], e["flags"], e["reserved"])
    engram = hashlib.sha256(b"engram-" + layout.encode()).digest()
    frame[table_off + NUM_SECTIONS * 64:table_off + NUM_SECTIONS * 64 + 32] = engram
    with open(path, "wb") as f:
        f.write(frame)
        for sid in range(NUM_SECTIONS):
            data = sections.get(sid)
            if not data:
                continue
            e = entries[sid]
            if sid == 3 and layout == "16k":
                data = data + b"\0" * (-len(data) % PAGE_16K)
            f.seek(e["file_offset"])
            f.write(data)
        f.truncate(cur)
    return {"layout": layout, "page_size": page, "profile": profile, "tile_layout_id": tile_layout_id if layout == "16k" else 0,
            "engram_sha256": engram, "sections": entries}


def _self_test() -> int:
    fails = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal fails
        if cond:
            print(f"ok   {name}")
        else:
            print(f"FAIL {name}: {detail}")
            fails += 1

    with tempfile.TemporaryDirectory(prefix="strata-reader-") as td:
        manifest = {"arch": "qwen4_moe", "config": {"model_type": "qwen4_moe"}, "num_physical_layers": 2,
                    "layout": "synthetic"}
        for layout in ("4k", "16k"):
            p = os.path.join(td, f"fixture-{layout}.strata")
            exp = build_fixture(p, layout, manifest, {1: b"trunk-bytes" * 64, 5: b"selfcheck" * 8})
            hdr = read_header(p)
            check(f"{layout}: layout", hdr["layout"] == layout and hdr["page_size"] == exp["page_size"], str(hdr))
            check(f"{layout}: profile/flags", hdr["profile"] == 0 and hdr["flags"] == 1, str(hdr["profile"]))
            if layout == "16k":
                check("16k: tile_layout_id recorded", hdr["tile_layout_id"] == 0x1234, str(hdr["tile_layout_id"]))
            else:
                check("4k: tile_layout_id not read", hdr["tile_layout_id"] == 0, str(hdr["tile_layout_id"]))
            check(f"{layout}: table offsets match", all(
                (h["file_offset"], h["byte_length"], h["sha256"]) == (e["file_offset"], e["byte_length"], e["sha256"])
                for h, e in zip(hdr["sections"], exp["sections"])), "entry mismatch")
            check(f"{layout}: engram sha", hdr["engram_sha256"] == exp["engram_sha256"])
            check(f"{layout}: manifest decodes", read_manifest(p, hdr) == manifest, "manifest mismatch")
            check(f"{layout}: section 1 bytes", read_section(p, hdr, 1, verify=True) == b"trunk-bytes" * 64)
            check(f"{layout}: section 5 bytes", read_section(p, hdr, 5, verify=True) == b"selfcheck" * 8)
            # corrupt one byte of section 1: verify catches it
            with open(p, "r+b") as f:
                f.seek(exp["sections"][1]["file_offset"])
                first = f.read(1)
                f.seek(exp["sections"][1]["file_offset"])
                f.write(bytes([first[0] ^ 0xFF]))
            try:
                read_section(p, hdr, 1, verify=True)
                check(f"{layout}: corrupted section caught", False, "no error")
            except StrataError:
                check(f"{layout}: corrupted section caught", True)
        # malformed headers
        with open(os.path.join(td, "fixture-4k.strata"), "rb") as f:
            bad = bytearray(f.read(PAGE_4K))
        cases = {
            "bad magic": bytes([0]) + bytes(bad[1:]),
            "short frame": bytes(bad[:64]),
            "wrong num_sections": bytes(bad[:14]) + struct.pack("<H", 5) + bytes(bad[16:]),
            "unaligned section": None,
            "truncated file": None,
        }
        for name in ("bad magic", "short frame", "wrong num_sections"):
            try:
                parse_header_frame(cases[name], 0)
                check(f"reject {name}", False, "no error")
            except StrataError:
                check(f"reject {name}", True)
        unaligned = bytearray(bad)
        struct.pack_into("<QQ", unaligned, TABLE_OFFSET_4K + 64, 4096 + 1, 32)  # section 1 offset not page aligned
        try:
            parse_header_frame(unaligned, 0)
            check("reject unaligned section", False, "no error")
        except StrataError:
            check("reject unaligned section", True)
        # 16 KiB layout is taken only on the strict table (as in strata_layout.hpp); overlap / truncation there are refused
        p16 = os.path.join(td, "fixture-16k.strata")
        with open(p16, "rb") as f:
            frame16 = bytearray(f.read(PAGE_16K))
        off0_16 = struct.unpack_from("<Q", frame16, TABLE_OFFSET_16K)[0]
        overlap = bytearray(frame16)
        struct.pack_into("<Q", overlap, TABLE_OFFSET_16K + 64, off0_16)  # section 1 starts where section 0 starts
        try:
            parse_header_frame(overlap, 0)
            check("reject overlapping 16k sections", False, "no error")
        except StrataError:
            check("reject overlapping 16k sections", True)
        e5 = struct.unpack_from("<QQ", frame16, TABLE_OFFSET_16K + 5 * 64)
        cut16 = e5[0] + e5[1] - 1  # one byte short of section 5's end
        try:
            parse_header_frame(bytes(frame16), cut16)
            check("reject truncated 16k file", False, "no error")
        except StrataError:
            check("reject truncated 16k file", True)
        # the 4 KiB layout keeps the old lenient fallback (a truncated old file still opens and fails at the read)
        p4 = os.path.join(td, "fixture-4k.strata")
        size4 = os.path.getsize(p4)
        hdr4 = parse_header_frame(bytes(bad), size4 - 1)
        check("4k old header opens lenient on truncated input", hdr4["layout"] == "4k")
        e1 = struct.unpack_from("<QQ", bad, TABLE_OFFSET_4K + 64)
        cut4 = e1[0] + e1[1] - 1
        try:
            read_section(p4, dict(hdr4, size=cut4), 1)
            check("truncated 4k section refused at read", False, "no error")
        except StrataError:
            check("truncated 4k section refused at read", True)
        # a file whose name says split part but is not the first part has no header
        later = os.path.join(td, "pack.strata.part-ab")
        with open(later, "wb") as f:
            f.write(b"no header in a later split part")
        try:
            read_header(later)
            check("reject later split part without header", False, "no error")
        except StrataError:
            check("reject later split part without header", True)
        # Section 3 expert directory: 32-byte records, optional 2-byte vram order per entry, manifest count in 16k
        rec = lambda eid, gu, dn, off, nbytes: EXPERT_FMT.pack(eid, gu, dn, 7, 0, off, nbytes, 0, 3, 4)
        s3_entries = rec(0, 1, 2, 4096, 100) + rec(1, 3, 4, 4196, 200) + rec(2, 5, 6, 4396, 300)
        for layout in ("4k", "16k"):
            p = os.path.join(td, f"s3-{layout}.strata")
            man = {"arch": "qwen4_moe", "num_physical_layers": 1, "num_experts_per_layer": 3}
            build_fixture(p, layout, man, {1: b"trunk" * 64, 3: s3_entries, 5: b"ok"})
            hdr = read_header(p)
            fd = read_expert_directory(p, hdr, man)
            check(f"{layout}: S3 entries", len(fd["entries"]) == 3 and fd["entries"][1]["expert_id"] == 1
                  and fd["entries"][2]["body_offset"] == 4396 and fd["entries"][0]["aux_offsets"] == [3, 4],
                  str(fd["entries"][:2]))
            check(f"{layout}: S3 no vram order", fd["vram_load_order"] == [])
            # v1.1 flag bit 0: 2-byte order after the records
            p2 = os.path.join(td, f"s3-order-{layout}.strata")
            order = struct.pack("<3H", 20, 10, 30)
            build_fixture(p2, layout, man, {1: b"trunk" * 64, 3: s3_entries + order, 5: b"ok"}, section_flags={3: 1})
            fd2 = read_expert_directory(p2, read_header(p2), man)
            check(f"{layout}: S3 v1.1 vram order", fd2["vram_load_order"] == [20, 10, 30] and len(fd2["entries"]) == 3,
                  str(fd2["vram_load_order"]))
        # 4k bad length refused; 16k padded without manifest count trims zero tail; count mismatch refused
        p = os.path.join(td, "s3-bad.strata")
        build_fixture(p, "4k", {"arch": "x"}, {1: b"t" * 64, 3: s3_entries + b"\0"})
        try:
            read_expert_directory(p, read_header(p), {"arch": "x"})
            check("reject 4k S3 non-multiple length", False, "no error")
        except StrataError:
            check("reject 4k S3 non-multiple length", True)
        p = os.path.join(td, "s3-pad.strata")
        build_fixture(p, "16k", {"arch": "x"}, {1: b"t" * 64, 3: s3_entries})  # build_fixture pads to 16 KiB
        fd = read_expert_directory(p, read_header(p), {"arch": "x"})
        check("16k padded S3 zero tail trimmed", len(fd["entries"]) == 3, str(len(fd["entries"])))
        p = os.path.join(td, "s3-mismatch.strata")
        man_bad = {"arch": "qwen4_moe", "num_physical_layers": 2, "num_experts_per_layer": 300}
        build_fixture(p, "16k", man_bad, {1: b"t" * 64, 3: s3_entries})
        try:
            read_expert_directory(p, read_header(p), man_bad)
            check("reject 16k S3 manifest count mismatch", False, "no error")
        except StrataError:
            check("reject 16k S3 manifest count mismatch", True)
        # S_K codec golden vectors (expected sha256 of float32 bytes from the public MIT reference decode_sk)
        goldens = {
            "S1.5": "287c712fca0cd1ef8abb421ccae6ad1aa34440288bede7b7c46eafcfd534e8f3",
            "S2_K": "e489d33656d7a5b85773e65d7ff2c2bf6a7ba4c2eb9dce75cf2fea76119493e5",
            "S3_K": "7d76a9f199f8bfed313040b72734f9d00fd66de0f3d467a32ec3687286d5a9ea",
            "S4_K": "68d591880ea6e8dede3afb2ccff74ef9dc839e20ab86c48d65d596be75a409c0",
            "S5_K": "4f29d528b6f0bc946c7d42a4cf9b7151c85eb35d8c6bb195a72d8c6ff48105a2",
            "S6_K": "5db2b8891da1d31fefe79c11d3335ae81bf5e7ef639d7140d4aea4b2462a714a",
            "S2_E8P": "1b1fb94fd50ecef2181a9ab02ce59c4bfa90832def7d2d313d2133a5b2239b8b",
            "S8_K": "d60f2640ea275e2280882edf827adc4de7dd903750961e6061cfcb67d6625ab0",
        }
        e8p = bytes((i * 37 + 11) % 256 for i in range(2048))
        for code, want in goldens.items():
            sb = SK_BYTES[code]
            raw = bytes([0x00, 0x3c, 255, 128, 64, 1]) + bytes((i * 37 + 11) % 256 for i in range(sb - 6))
            got = hashlib.sha256(decode_sk(raw, code, e8p if code == "S2_E8P" else None)).hexdigest()
            check(f"S_K codec {code} golden", got == want, got)
        try:
            decode_sk(bytes([0] * 100), "S2_K")
            check("reject non-multiple S_K length", False, "no error")
        except StrataError:
            check("reject non-multiple S_K length", True)
        try:
            decode_sk(bytes([0] * 48), "S1.25")
            check("reject unsupported S1.25", False, "no error")
        except StrataError:
            check("reject unsupported S1.25", True)
        vals = [f32(((i * 37) % 29 - 14) / 7.0) for i in range(256)]
        fw = fwht128_cols(vals)
        fwsha = hashlib.sha256(struct.pack(f"<{len(fw)}f", *fw)).hexdigest()
        check("FWHT-128 golden", fwsha == "ee3d5b30bf7ed61a405793cef937d19f2e4071019fcf7ba6a9406d6f05ee2e31", fwsha)
        # manifest-driven Section 1 trunk tensor access + Section 4 expert body
        # one 70-byte S2_K superblock (fp16 D, four sub-scales, 64-byte payload)
        s2raw = bytes([0x00, 0x3c, 255, 128, 64, 1]) + bytes((i * 37 + 11) % 256 for i in range(64))
        f32raw = struct.pack("<4f", 1.5, -2.0, 0.25, 7.0)
        bf16raw = b"".join(struct.pack("<H", x) for x in (0x3F80, 0x4000, 0xC000, 0x0000))
        f16raw = b"".join(struct.pack("<e", x) for x in (1.0, -2.0, 0.5, 0.0))
        s1 = f32raw + bf16raw + f16raw + s2raw
        ts = [
            {"name": "a.f32", "offset": 0, "bytes": len(f32raw), "format": "F32", "shape": [2, 2]},
            {"name": "b.bf16", "offset": len(f32raw), "bytes": len(bf16raw), "format": "BF16", "shape": [4]},
            {"name": "c.f16", "offset": len(f32raw) + len(bf16raw), "bytes": len(f16raw), "format": "F16", "shape": [4]},
            {"name": "d.s2", "offset": len(f32raw) + len(bf16raw) + len(f16raw), "bytes": len(s2raw), "format": "S2_K",
             "shape": [1, 256]},
        ]
        man = {"arch": "synthetic", "trunk_tensors": ts}
        body = b"expert-body-bytes" * 4
        s3 = EXPERT_FMT.pack(0, 1, 2, 0, 0, 0, len(body), 0, 0, 0)
        p = os.path.join(td, "trunk.strata")
        build_fixture(p, "4k", man, {1: s1, 3: s3, 4: body})
        hdr = read_header(p)
        check("trunk F32 raw/decode", read_trunk_tensor(p, hdr, man, "a.f32") == f32raw
              and read_trunk_tensor(p, hdr, man, "a.f32", decode=True) == f32raw)
        check("trunk BF16 decode", read_trunk_tensor(p, hdr, man, "b.bf16", decode=True)
              == struct.pack("<4f", 1.0, 2.0, -2.0, 0.0))
        check("trunk F16 decode", read_trunk_tensor(p, hdr, man, "c.f16", decode=True)
              == struct.pack("<4f", 1.0, -2.0, 0.5, 0.0))
        check("trunk S2_K decode matches codec golden",
              hashlib.sha256(read_trunk_tensor(p, hdr, man, "d.s2", decode=True)).hexdigest()
              == "e489d33656d7a5b85773e65d7ff2c2bf6a7ba4c2eb9dce75cf2fea76119493e5")
        try:
            read_trunk_tensor(p, hdr, man, "nope")
            check("reject unknown trunk tensor", False, "no error")
        except StrataError:
            check("reject unknown trunk tensor", True)
        badman = {"trunk_tensors": [{"name": "x", "offset": 0, "bytes": len(s1) + 1, "format": "F32",
                                    "shape": [1, 1]}]}
        try:
            read_trunk_tensor(p, hdr, badman, "x")
            check("reject trunk tensor past Section 1", False, "no error")
        except StrataError:
            check("reject trunk tensor past Section 1", True)
        badfmt = {"trunk_tensors": [{"name": "x", "offset": 0, "bytes": 4, "format": "S9_K", "shape": [1, 1]}]}
        try:
            read_trunk_tensor(p, hdr, badfmt, "x", decode=True)
            check("reject unknown trunk format", False, "no error")
        except StrataError:
            check("reject unknown trunk format", True)
        fd = read_expert_directory(p, hdr, man)
        check("expert body read", read_expert_body(p, hdr, body, fd["entries"][0]["body_offset"],
                                                     fd["entries"][0]["body_bytes"]) == body)
        try:
            read_expert_body(p, hdr, body, len(body) - 4, 8)
            check("reject expert body past Section 4", False, "no error")
        except StrataError:
            check("reject expert body past Section 4", True)
    print(f"strata_reader self-test: {'ok' if fails == 0 else 'FAIL'} ({fails} failed)")
    return 0 if fails == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Read a Strata .strata v1.x header, section table and manifest")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("command", nargs="?", choices=("info", "dump"))
    ap.add_argument("file", nargs="?")
    a = ap.parse_args(argv)
    if a.self_test:
        return _self_test()
    if not a.command or not a.file:
        ap.error("info|dump FILE.strata, or --self-test")
    try:
        hdr = read_header(a.file)
        manifest = read_manifest(a.file, hdr) if hdr["sections"][0]["byte_length"] else None
        out = {"header": {k: v for k, v in hdr.items() if k not in ("sections", "engram_sha256")},
               "engram_sha256": hdr["engram_sha256"].hex(),
               "sections": [dict(e, sha256=e["sha256"].hex()) for e in hdr["sections"]],
               "manifest": manifest}
        if a.command == "dump":
            print(json.dumps(out, indent=1))
        else:
            print(f"layout {hdr['layout']} page {hdr['page_size']} profile {hdr['profile_name']} "
                  f"flags {hdr['flags']} size {hdr['size']}")
            for i, e in enumerate(hdr["sections"]):
                print(f"  S{i} {SECTION_NAMES[i]:16s} off={e['file_offset']} len={e['byte_length']}")
            print(f"  manifest arch={manifest.get('arch') if isinstance(manifest, dict) else None}")
    except StrataError as exc:
        print(f"strata_reader: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
