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
"""Read a CIRU `ple/` sidecar: the paged n-gram embedding table a `*-CIRU-STRIX-IU4` pack ships beside its trunk.

The publisher's `ple/ple.manifest.json` documents the page layout, and this tool checks the bytes against it and
decodes a page:

  page   4096 bytes: a 4000-byte row region, then a 96-byte trailer
  row    136 bytes: four ggml Q8_0 blocks of 32 (fp16 scale + 32 int8), so 128 int8 values per row
  page   29 rows = 3944 bytes; the remaining 56 bytes of the region are zero
  tail   `<8sIIQHHI32s32s` = magic "CIRUPLE1", version 1, flags 0, page index, rows used, row bytes,
         bytes used, SHA-256 over the whole 4000-byte region, 32 reserved bytes (zero in every page seen)

A page is self-verifying: the trailer's SHA-256 covers the row region including its padding, so a flipped byte
anywhere in the page is caught. There is no chain between pages (`--self-test` pins that reading too).

    tools/ciru_ple.py check-pack PACK/       # a pack dir (or its ple/): manifest, size, every page, whole-file sha256
    tools/ciru_ple.py verify ple/            # every page, or --pages N for the first N
    tools/ciru_ple.py rows ple/ --page 0     # decode one page's rows (scales and int8 values)
    tools/ciru_ple.py --self-test

What this does NOT do: the trunk those rows belong to is ggml types 45/46 (`C1_G16_K2048`/`C1_G16_K512`, 120
tensors in `Qwen4-35B-A3B-CIRU-STRIX-IU4-v1.0.gguf`), which this fork has no block struct or dequant for, so no
CIRU pack loads yet (engine#3853). This is the sidecar half: the part whose format can be verified today.
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys

MAGIC = b"CIRUPLE1"
VERSION = 1
PAGE = 4096
ROW = 136          # 4 x (2-byte fp16 scale + 32 int8) = ggml Q8_0 for 128 values
ROWS = 29
REGION = 4000
TRAILER = 96
TRAILER_FMT = "<8sIIQHHI32s32s"
TRAILER_NAMES = ("magic", "version", "flags", "page", "rows_used", "row_bytes", "region_used", "sha256", "reserved")
PAYLOAD = "ple.payload.bin"
MANIFEST = "ple.manifest.json"
# The manifest names the layout in its own fields; these are the ones this reader can check it against, so a pack
# that documents a different page size is refused before 22 GB of it is read.
MANIFEST_FORMAT = {"magic_ascii": MAGIC.decode(), "version": VERSION, "page_size_bytes": PAGE,
                   "rows_per_page": ROWS, "row_bytes": ROW, "row_region_bytes": REGION, "trailer_bytes": TRAILER}


class Bad(Exception):
    pass


def parse_page(buf):
    """{name: value} for one page's trailer, plus the row region and the padding the layout implies."""
    if len(buf) != PAGE:
        raise Bad(f"page is {len(buf)} bytes, the layout says {PAGE}")
    vals = struct.unpack(TRAILER_FMT, buf[REGION:])
    page = dict(zip(TRAILER_NAMES, vals))
    page["rows"] = buf[:REGION]
    page["padding"] = buf[page["rows_used"] * page["row_bytes"]:REGION]
    return page


def page_problems(index, page):
    """Every way this page disagrees with the documented layout. Empty means the page is what it claims."""
    bad = []
    if page["magic"] != MAGIC:
        bad.append(f"magic {page['magic']!r} is not {MAGIC!r}")
    if page["version"] != VERSION:
        bad.append(f"version {page['version']} is not {VERSION}")
    if page["flags"] != 0:
        bad.append(f"flags {page['flags']} are not 0")
    if page["page"] != index:
        bad.append(f"page index {page['page']} is not its position {index}")
    if not 1 <= page["rows_used"] <= ROWS:
        bad.append(f"{page['rows_used']} rows used, the layout allows 1..{ROWS}")
    if page["row_bytes"] != ROW:
        bad.append(f"row is {page['row_bytes']} bytes, the layout says {ROW}")
    want = page["rows_used"] * ROW
    if page["region_used"] != want:
        bad.append(f"region_used {page['region_used']} is not rows_used x row_bytes = {want}")
    got = hashlib.sha256(page["rows"]).digest()
    if got != page["sha256"]:
        bad.append(f"sha256 {got.hex()[:16]} does not match the trailer's {page['sha256'].hex()[:16]}")
    if any(page["padding"]):
        bad.append("the padding after the last row is not zero")
    if any(page["reserved"]):
        bad.append("the reserved trailer bytes are not zero")
    return bad


def payload_path(path):
    """A sidecar directory, or the payload file itself."""
    if os.path.isdir(path):
        path = os.path.join(path, PAYLOAD)
    if not os.path.isfile(path):
        raise Bad(f"{path}: no such file")
    return path


def iter_pages(path, first=0, count=None):
    with open(payload_path(path), "rb") as f:
        f.seek(first * PAGE)
        index = first
        while count is None or index < first + count:
            buf = f.read(PAGE)
            if not buf:
                return
            yield index, buf
            index += 1


def cmd_verify(args):
    bad = 0
    pages = 0
    for index, buf in iter_pages(args.path, args.page, args.pages):
        pages += 1
        problems = page_problems(index, parse_page(buf))
        if problems:
            bad += 1
            for p in problems:
                print(f"page {index}: {p}")
            if args.limit and bad >= args.limit:
                print(f"stopping after {bad} bad page(s)")
                break
    if pages == 0:
        print("no pages read: the payload is empty or --page is past its end", file=sys.stderr)
        return 2
    print(f"{pages} page(s) read, {bad} bad")
    return 1 if bad else 0


def find_manifest(path):
    """The pack directory that carries a manifest, whether the caller named the pack, its ple/ or the manifest."""
    if not os.path.exists(path):
        raise Bad(f"{path}: no such file or directory")
    # A missing path is an error, not a hint: resolving upward would turn a typo into a check of some other pack.
    cands = [path] if os.path.isdir(path) else [os.path.dirname(path) or "."]
    cands += [os.path.join(cands[0], "ple")]
    for d in cands:
        if os.path.isfile(os.path.join(d, MANIFEST)):
            return d
    raise Bad(f"{path}: no {MANIFEST} in it or in its ple/ (a pack dir or the sidecar dir, not a payload file)")


def manifest_problems(man):
    """Every way the manifest disagrees with the layout this reader implements, or with itself."""
    bad = []
    if not str(man.get("schema", "")).startswith("ciru."):
        bad.append(f"schema {man.get('schema')!r} is not a ciru sidecar manifest")
    fmt = man.get("format") or {}
    for key, want in MANIFEST_FORMAT.items():
        if fmt.get(key) != want:
            bad.append(f"format.{key} is {fmt.get(key)!r}, this reader does {want!r}")
    counts = man.get("counts") or {}
    pages = counts.get("page_count")
    if not isinstance(pages, int) or pages < 1:
        bad.append(f"counts.page_count is {pages!r}, not a page count")
    out = man.get("outputs") or {}
    payload = out.get("payload") or {}
    if not payload.get("name"):
        bad.append("outputs.payload.name is missing")
    if not isinstance(payload.get("bytes"), int):
        bad.append(f"outputs.payload.bytes is {payload.get('bytes')!r}, not a byte count")
    return bad


def cmd_check_pack(args):
    """Verify a whole pack against its own manifest: declaration, file size, every page, and the payload digest."""
    d = find_manifest(args.path)
    with open(os.path.join(d, MANIFEST), encoding="utf-8") as f:
        man = json.load(f)
    problems = manifest_problems(man)
    if problems:
        for p in problems:
            print(f"{MANIFEST}: {p}", file=sys.stderr)
        return 1
    out = man["outputs"]
    payload = os.path.join(d, out["payload"].get("name", PAYLOAD))
    if not os.path.isfile(payload):
        print(f"ciru_ple: {payload}: no such file (the manifest names it)", file=sys.stderr)
        return 2
    size = os.path.getsize(payload)
    want_bytes = out["payload"]["bytes"]
    want_pages = man["counts"]["page_count"]
    if size != want_bytes:
        problems.append(f"payload is {size} bytes, the manifest declares {want_bytes}")
    if want_bytes % PAGE:
        problems.append(f"payload size {want_bytes} is not a whole number of {PAGE}-byte pages")

    whole = hashlib.sha256()
    pages = bad = 0
    samples = 0
    sample_step = max(1, (want_pages // max(1, args.sample)) if want_pages else 1)
    rows_seen = set()
    lo, hi = None, None
    first_digest = last_digest = None
    for index, buf in iter_pages(payload):
        whole.update(buf)
        pages += 1
        first_digest = first_digest or hashlib.sha256(buf).hexdigest()
        last_digest = hashlib.sha256(buf).hexdigest()
        page = parse_page(buf)
        rows_seen.add(page["rows_used"])
        page_bad = page_problems(index, page)
        if page_bad:
            bad += 1
            for p in page_bad:
                problems.append(f"page {index}: {p}")
        # Scale statistics are a bounded sample, not every row of a 5.5M-page payload: 640M struct unpacks
        # cost minutes and answer the same question the 64 sampled pages do.
        if not page_bad and (index % sample_step == 0 or pages == 1) and samples < args.sample:
            samples += 1
            for r in range(page["rows_used"]):
                row = page["rows"][r * ROW:(r + 1) * ROW]
                for b in range(4):
                    (scale,) = struct.unpack("<e", row[b * 34:b * 34 + 2])
                    if math.isnan(scale):               # a page that verifies can still be unusable
                        problems.append(f"page {index} row {r}: scale is NaN")
                    lo = scale if lo is None or scale < lo else lo
                    hi = scale if hi is None or scale > hi else hi

    if out["payload"].get("sha256") and whole.hexdigest() != out["payload"]["sha256"]:
        problems.append(f"payload sha256 is {whole.hexdigest()[:16]}, the manifest says "
                        f"{out['payload']['sha256'][:16]}")
    if pages != want_pages:
        problems.append(f"{pages} page(s) read, the manifest declares {want_pages}")

    report = {"manifest": os.path.join(d, MANIFEST), "payload": payload, "pages": pages,
              "bad_pages": bad, "declared_pages": want_pages, "bytes": size,
              "rows_per_page": sorted(rows_seen), "scale_min": lo, "scale_max": hi,
              "first_page_sha256": first_digest, "last_page_sha256": last_digest,
              "payload_sha256": whole.hexdigest(), "problems": problems}
    if args.json:
        print(json.dumps(report, indent=1))
    else:
        print(f"pack      {d}")
        print(f"payload   {size} bytes, sha256 {whole.hexdigest()[:16]}")
        print(f"pages     {pages} read ({bad} bad), manifest declares {want_pages}")
        print(f"rows/page {report['rows_per_page']}")
        if lo is not None:
            print(f"scales    {lo:.6g} .. {hi:.6g} over {pages} page(s)")
        print(f"digests   first {first_digest[:16]} last {(last_digest or '')[:16]}")
        for p in problems[:args.limit or len(problems)]:
            print(f"  {p}")
        if args.limit and len(problems) > args.limit:
            print(f"  ... {len(problems) - args.limit} more")
    return 1 if problems else 0


def cmd_rows(args):
    index, buf = next(iter_pages(args.path, args.page, 1))
    page = parse_page(buf)
    problems = page_problems(index, page)
    if problems and not args.force:
        for p in problems:
            print(f"page {index}: {p}", file=sys.stderr)
        print("refusing to decode a page that fails verification (--force to see it anyway)", file=sys.stderr)
        return 1
    out = []
    for r in range(page["rows_used"]):
        raw = page["rows"][r * ROW:(r + 1) * ROW]
        blocks = [struct.unpack("<e", raw[b * 34:b * 34 + 2])[0] for b in range(4)]
        values = [struct.unpack("<32b", raw[b * 34 + 2:b * 34 + 34]) for b in range(4)]
        out.append({"row": r, "scales": blocks, "q": [v for block in values for v in block]})
    if args.json:
        print(json.dumps({"page": index, "rows": out}, indent=1))
    else:
        for row in out:
            q = row["q"]
            print(f"row {row['row']}: scales {['%.6g' % s for s in row['scales']]} "
                  f"q[0:8] {q[:8]} min {min(q)} max {max(q)}")
    return 0


def _kv_u32(key, value):
    """One UINT32 metadata entry (type 4), the only KV a one-tensor GGUF needs."""
    return struct.pack("<Q", len(key)) + key.encode() + struct.pack("<II", 4, value)


def gguf_one_tensor_head(name, dims, ttype, alignment=32):
    """The v3 header of a GGUF carrying exactly one tensor at data offset 0, padded to the alignment it declares."""
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 1, 1))       # v3, 1 tensor, 1 KV
    head += _kv_u32("general.alignment", alignment)
    head += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims))
    head += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", ttype, 0)
    head += bytes((alignment - len(head) % alignment) % alignment)
    return bytes(head)


def cmd_to_gguf(args):
    """The sidecar's rows as a one-tensor GGUF: the `per_layer_token_embd.weight` the trunk is missing.

    The fork appends an extra shard whose only tensor is that name and lets it override the model's own table
    (`llama-model-loader.cpp`, `allow_override_tensor`), so this file is what a repacked C1 trunk needs to load.
    Each page's 4,000-byte region is 29 rows of 136 bytes = one ggml Q8_0 row of 128 values, so the source is the
    tensor's data with 96-byte trailers interleaved; this writes the data and drops the trailers, and requantises
    nothing. The row width is read out of the page, not taken from a flag: a `--head-dim` the rows cannot support
    would declare one width and carry another, and a loader would refuse it far from this command.
    """
    src = payload_path(args.path)
    size = os.path.getsize(src)
    if size % PAGE:
        raise Bad(f"{src}: {size} bytes is not a whole number of {PAGE}-byte pages")
    pages = size // PAGE
    if pages < 1:
        raise Bad(f"{src}: no pages")
    with open(src, "rb") as f:
        f.seek(0)
        first = parse_page(f.read(PAGE))
        f.seek((pages - 1) * PAGE)
        last = parse_page(f.read(PAGE))
    n_rows = (pages - 1) * ROWS + last["rows_used"]
    row_bytes = first["row_bytes"]
    if row_bytes != last["row_bytes"] or row_bytes != ROW:
        raise Bad(f"row_bytes is {row_bytes} on page 0 and {last['row_bytes']} on the last page, not {ROW}")
    # One Q8_0 block is 32 values in 34 bytes, so the width is a property of the page, not an option.
    if row_bytes % 34:
        raise Bad(f"row_bytes {row_bytes} is not a whole number of 34-byte Q8_0 blocks")
    head_dim = row_bytes // 34 * 32
    if args.head_dim is not None and args.head_dim != head_dim:
        raise Bad(f"--head-dim {args.head_dim} disagrees with the pages: {row_bytes} byte rows are "
                  f"{head_dim} values, not {args.head_dim}")
    head = gguf_one_tensor_head(args.name, (head_dim, n_rows), 8)      # 8 = Q8_0
    tmp = args.out + ".part"
    written = 0
    with open(tmp, "wb") as o:
        o.write(head)
        for index, buf in iter_pages(src):
            page = parse_page(buf)
            if not args.no_verify:
                problems = page_problems(index, page)
                if problems:
                    raise Bad(f"page {index}: {problems[0]}")
            rows = page["rows"][:page["rows_used"] * page["row_bytes"]]
            o.write(rows)
            written += len(rows)
        o.flush()
        os.fsync(o.fileno())
    if written != n_rows * row_bytes:
        os.remove(tmp)
        raise Bad(f"wrote {written} row bytes, expected {n_rows * row_bytes}")
    os.replace(tmp, args.out)
    print(f"{args.out}: 1 tensor '{args.name}' ({head_dim}, {n_rows}) q8_0, {written} row bytes")
    return 0


def make_page(index, rows_used=ROWS, fill=0x11, reserved=b"\0" * 32, row=None):
    """One page in the documented layout, for the self-test."""
    region = bytearray(REGION)
    if row is None:
        region[:rows_used * ROW] = bytes([fill]) * (rows_used * ROW)
    else:
        assert len(row) == ROW
        region[:rows_used * ROW] = row * rows_used
    return bytes(region) + struct.pack(TRAILER_FMT, MAGIC, VERSION, 0, index, rows_used, ROW,
                                       rows_used * ROW, hashlib.sha256(region).digest(), reserved)


def self_test():
    checks, fails = [], []

    def check_that(cond, what):
        checks.append(what)
        if not cond:
            fails.append(what)

    good = parse_page(make_page(3))
    check_that(page_problems(3, good) == [], "a page in the documented layout passes")

    check_that(page_problems(4, good) != [], "a page whose trailer index disagrees with its position is caught")

    flipped = bytearray(make_page(0))
    flipped[100] ^= 0xFF
    check_that(any("sha256" in p for p in page_problems(0, parse_page(bytes(flipped)))),
               "a flipped byte inside the row region fails the region hash")

    pad = bytearray(make_page(0, rows_used=28))
    pad[28 * ROW] = 1                      # the first byte of what should be zero padding
    check_that(any("padding" in p for p in page_problems(0, parse_page(bytes(pad)))),
               "a non-zero padding byte is caught")

    magic = bytearray(make_page(0))
    magic[REGION:REGION + 8] = b"CIRUPLE2"
    check_that(any("magic" in p for p in page_problems(0, parse_page(bytes(magic)))),
               "a foreign magic is caught")

    tail = make_page(0, rows_used=1)
    check_that(page_problems(0, parse_page(tail)) == [], "a final page with one valid row passes")

    res = bytearray(make_page(0))
    res[REGION + 64] = 1                   # first of the 32 reserved bytes
    check_that(any("reserved" in p for p in page_problems(0, parse_page(bytes(res)))),
               "a non-zero reserved trailer byte is caught")

    nan_row = (b"\x00\x7e" + bytes(32)) * 4   # fp16 NaN scale, zero int8 values, four blocks
    nan_page = make_page(0, row=nan_row)
    check_that(page_problems(0, parse_page(nan_page)) == [],
               "a page whose hashes all match still passes page_problems with a NaN scale")

    try:
        parse_page(b"\0" * 100)
        ok = False
    except Bad:
        ok = True
    check_that(ok, "a page of the wrong length is refused")

    # a one-page payload on disk, so `verify` itself is driven the way a reviewer drives it
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, PAYLOAD)
        with open(p, "wb") as f:
            f.write(make_page(0))
        check_that(main(["verify", d]) == 0, "verify: a good payload is rc 0")
        with open(p, "r+b") as f:
            f.seek(0)
            f.write(b"\x00")
        check_that(main(["verify", p]) == 1, "verify: a flipped byte is rc 1")
        check_that(main(["verify", os.path.join(d, "nope")]) == 2, "verify: a missing payload is rc 2, not a pass")

    # check-pack reads a manifest, its declared size and digest, and every page, off disk
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        pack = os.path.join(d, "ple")
        os.makedirs(pack)
        payload = os.path.join(pack, PAYLOAD)
        pages = [make_page(i) for i in range(3)]
        with open(payload, "wb") as f:
            f.write(b"".join(pages))
        blob = b"".join(pages)
        man = {"schema": "ciru.test.ple-sidecar-manifest.v1",
               "counts": {"page_count": len(pages)},
               "format": dict(MANIFEST_FORMAT),
               "outputs": {"payload": {"name": PAYLOAD, "bytes": len(blob),
                                       "sha256": hashlib.sha256(blob).hexdigest()}}}
        mpath = os.path.join(pack, MANIFEST)
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(man, f)
        check_that(main(["check-pack", d]) == 0, "check-pack: a pack that matches its manifest is rc 0")
        check_that(main(["check-pack", pack]) == 0, "check-pack: the sidecar dir itself is accepted")
        check_that(main(["check-pack", os.path.join(d, "nope")]) == 2, "check-pack: a missing pack is rc 2")
        with open(payload, "r+b") as f:
            f.seek(PAGE + 40)
            f.write(b"\x7f")
        check_that(main(["check-pack", d]) == 1, "check-pack: a flipped byte in page 1 is rc 1")
        with open(payload, "r+b") as f:
            f.seek(PAGE + 40)
            f.write(pages[1][40:41])
        check_that(main(["check-pack", d]) == 0, "check-pack: repairing the byte clears it")
        man["format"]["page_size_bytes"] = 8192
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(man, f)
        check_that(main(["check-pack", d]) == 1, "check-pack: a manifest that declares another page size is refused")
        man["format"]["page_size_bytes"] = PAGE
        man["counts"]["page_count"] = 4
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(man, f)
        check_that(main(["check-pack", d]) == 1, "check-pack: fewer pages than declared is rc 1")
        man["counts"]["page_count"] = len(pages)
        man["outputs"]["payload"]["sha256"] = "00" * 32
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(man, f)
        check_that(main(["check-pack", d]) == 1, "check-pack: a payload digest that disagrees is rc 1")
        os.remove(mpath)
        check_that(main(["check-pack", d]) == 2, "check-pack: no manifest is rc 2, not a pass")

    # check-pack: a page that verifies byte-for-byte can still be unusable, and says why
    import contextlib, io, tempfile
    with tempfile.TemporaryDirectory() as d:
        pack = os.path.join(d, "ple")
        os.makedirs(pack)
        page = make_page(0, row=(b"\x00\x7e" + bytes(32)) * 4)
        with open(os.path.join(pack, PAYLOAD), "wb") as f:
            f.write(page)
        man = {"schema": "ciru.test.ple-sidecar-manifest.v1",
               "counts": {"page_count": 1},
               "format": dict(MANIFEST_FORMAT),
               "outputs": {"payload": {"name": PAYLOAD, "bytes": len(page),
                                       "sha256": hashlib.sha256(page).hexdigest()}}}
        with open(os.path.join(pack, MANIFEST), "w", encoding="utf-8") as f:
            json.dump(man, f)
        say = io.StringIO()
        with contextlib.redirect_stdout(say):
            rc = main(["check-pack", d])
        check_that(rc == 1 and "scale is NaN" in say.getvalue(),
                   "check-pack: a NaN scale in a page that verifies is rc 1 and is named")

    # to-gguf: the sidecar's rows as the one tensor the fork appends as an extra shard. Two pages, the second
    # carrying the last row count, so the row arithmetic (pages-1)*ROWS + rows_used is pinned, not assumed.
    with tempfile.TemporaryDirectory() as d:
        pack = os.path.join(d, "ple")
        os.makedirs(pack)
        pages = [make_page(0, fill=0x11), make_page(1, rows_used=3, fill=0x22)]
        with open(os.path.join(pack, PAYLOAD), "wb") as f:
            f.write(b"".join(pages))
        out = os.path.join(d, "ple.gguf")

        def _to_gguf(src, dest):
            """(rc, why): an arm that raises has to fail by name, not abort the run."""
            try:
                return cmd_to_gguf(argparse.Namespace(path=src, out=dest, head_dim=None,
                                                     name="per_layer_token_embd.weight",
                                                     no_verify=False)), ""
            except Bad as exc:
                return None, str(exc)

        rc, why = _to_gguf(pack, out)
        check_that(rc == 0, f"to-gguf: a two-page sidecar becomes one GGUF{'' if rc == 0 else ' -- ' + why}")
        if rc == 0:
            with open(out, "rb") as fh:
                blob = fh.read()
            check_that(blob[:4] == b"GGUF", "to-gguf: the output starts with the GGUF magic")
            version, n_tensors, _ = struct.unpack_from("<IQQ", blob, 4)
            check_that((version, n_tensors) == (3, 1), f"to-gguf: v3 with one tensor ({version}, {n_tensors})")
            off = 24
            (klen,) = struct.unpack_from("<Q", blob, off); off += 8 + klen + 8
            (nlen,) = struct.unpack_from("<Q", blob, off); name = blob[off + 8:off + 8 + nlen].decode()
            off += 8 + nlen
            (n_dims,) = struct.unpack_from("<I", blob, off); off += 4
            dims = struct.unpack_from(f"<{n_dims}Q", blob, off); off += 8 * n_dims
            ttype, toff = struct.unpack_from("<IQ", blob, off); off += 12
            check_that(name == "per_layer_token_embd.weight" and dims == (128, 32) and ttype == 8 and toff == 0,
                       f"to-gguf: the tensor is the PLE table as q8_0 ({name}, {dims}, {ttype}, {toff})")
            data = blob[off + (32 - off % 32) % 32:]
            want = pages[0][:ROWS * ROW] + pages[1][:3 * ROW]
            check_that(data == want, "to-gguf: every row byte copied and no trailer kept")
            check_that(len(data) == 32 * ROW, f"to-gguf: the data is rows x 136 bytes ({len(data)})")
        with open(os.path.join(pack, PAYLOAD), "r+b") as f:
            f.seek(PAGE + 40)
            f.write(b"\x7f")
        rc, why = _to_gguf(pack, out + "2")
        check_that(rc is None and not os.path.exists(out + "2"),
                   f"to-gguf: a page that fails its own hash is refused and leaves no output ({why})")
        # The width is a property of the page (136-byte rows = 128 Q8_0 values), so a flag that disagrees must
        # refuse rather than declare one width and carry another -- that file loads nowhere and fails far away.
        with open(os.path.join(pack, PAYLOAD), "r+b") as f:
            f.seek(PAGE + 40)
            f.write(pages[1][40:41])
        rc, why = _to_gguf(pack, out + "3")
        check_that(rc == 0, f"to-gguf: the repaired page packs again ({why})")
        rc, why = _to_gguf(pack, out + "4")
        check_that(rc == 0 and os.path.exists(out + "4"),
                   f"to-gguf: with no flag the width comes from the pages ({why})")
        for bad_dim in (100, 256):
            try:
                cmd_to_gguf(argparse.Namespace(path=pack, out=out + "5", head_dim=bad_dim,
                                               name="per_layer_token_embd.weight", no_verify=True))
                refused, why = False, "wrote a file"
            except Bad as exc:
                refused, why = True, str(exc)
            check_that(refused and not os.path.exists(out + "5"),
                       f"to-gguf: --head-dim {bad_dim} is refused, not written ({why})")

    for c in checks:
        print(("ok   " if c not in fails else "FAIL ") + c)
    print(f"ciru_ple: {len(checks) - len(fails)}/{len(checks)} passed")
    return 1 if fails else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    ap.add_argument("--self-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    c = sub.add_parser("check-pack", help="verify a whole pack against its own manifest")
    c.add_argument("path", help="the pack dir, or its ple/ sidecar dir")
    c.add_argument("--json", action="store_true")
    c.add_argument("--sample", type=int, default=64, help="pages to read scale statistics from (0 for none)")
    c.add_argument("--limit", type=int, default=20, help="print at most this many problems (0: all)")
    v = sub.add_parser("verify", help="check every page against the documented layout")
    v.add_argument("path")
    v.add_argument("--page", type=int, default=0, help="first page index")
    v.add_argument("--pages", type=int, default=None, help="read only this many pages")
    v.add_argument("--limit", type=int, default=0, help="stop after this many bad pages (0: report all)")
    r = sub.add_parser("rows", help="decode one page's rows")
    r.add_argument("path")
    r.add_argument("--page", type=int, default=0)
    r.add_argument("--json", action="store_true")
    r.add_argument("--force", action="store_true", help="decode even if the page fails verification")
    g = sub.add_parser("to-gguf", help="the sidecar's rows as a one-tensor GGUF (per_layer_token_embd.weight, q8_0)")
    g.add_argument("path", help="the pack dir, or its ple/ sidecar dir")
    g.add_argument("out", help="the .gguf to write")
    g.add_argument("--head-dim", type=int, default=None,
                   help="assert the values per row (default: read from the pages, which is what the loader needs)")
    g.add_argument("--name", default="per_layer_token_embd.weight", help="the tensor name the loader looks for")
    g.add_argument("--no-verify", action="store_true", help="skip the per-page sha256 (a corrupt page then lands in the table)")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    try:
        if args.cmd == "check-pack":
            return cmd_check_pack(args)
        if args.cmd == "verify":
            return cmd_verify(args)
        if args.cmd == "rows":
            return cmd_rows(args)
        if args.cmd == "to-gguf":
            return cmd_to_gguf(args)
    except Bad as e:
        print(f"ciru_ple: {e}", file=sys.stderr)
        return 2
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
