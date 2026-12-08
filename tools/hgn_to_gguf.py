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

A conversion is only a conversion if the numbers survive it.  Of the eight dtype codes `hgn_inventory.py`
maps, three have a ggml type that stores exactly the same bytes:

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

The other five are refused by name, because a decoder for them would be an invention: the container says how
many bytes each element costs and nothing about the field order inside a block, and for code 16 the scale and
sign are not even in the payload -- they are two sibling tensors whose combination rule is not in the file.
`REFUSALS` carries the decode this tool would need to be given for each.

So `--convert` writes a GGUF containing only the exact tensors and exits 3 with the byte count it refused.
`--allow-partial` writes that GGUF anyway and still exits 3: the result is a correct record of 0.3% of a
66.7 GB container, not a model, and it does not load -- which is the point of reporting rather than guessing.

    hgn_to_gguf.py FILE|URL --convert OUT.gguf [--range] [--allow-partial]
    hgn_to_gguf.py FILE|URL --verify [--range]     # compare the real bytes with what --convert writes
    hgn_to_gguf.py --self-test
"""
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hgn_inventory as H                                        # the container parser, one copy

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_UINT32, GGUF_STRING, GGUF_UINT64 = 4, 8, 10
ALIGN = 32
GGML_TYPE_F16, GGML_TYPE_I64 = 1, 27                             # ggml.h: I32 = 26, I64 = 27
GGML_TYPE_BF16 = 30                                              # ggml.h: bfloat16

EXACT = {0: GGML_TYPE_BF16, 2: GGML_TYPE_F16, 4: GGML_TYPE_I64}
WIDTH = {0: 2, 2: 2, 4: 8}                                       # bytes per element, per exact code

REFUSALS = {
    5: "4-bit with two inline f16 fields at 0.5625 B/element: needs the field order (scale/min/offset) and "
       "the nibble order inside a block",
    7: "8-bit with two inline f16 fields at 1.0625 B/element: needs the same field order",
    16: "4-bit nibbles at 0.5 B/element with the scale and sign outside the payload: needs the rule that "
        "combines the payload with `.suh` (one f16 per column, exactly +-1) and `.svh` (one f16 per row)",
    23: "4-bit at 0.515625 B/element (93% of the container): needs the field order and whether the single "
        "f16 per 128 elements is a scale, a scale and a min, or a scale and a zero point",
    24: "6/8-bit mixed per column at 0.8125 or 0.85 B/element: needs how a column is chosen for the wider "
        "width, which the sizes only show as a function of the row length",
}


def ggml_type(code):
    if code not in EXACT:
        raise H.BadContainer(f"dtype {code}: no bit-exact ggml twin ({REFUSALS.get(code, 'unknown code')})")
    return EXACT[code]


def _s(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def write_gguf(out, header, rows, payload):
    """`payload(row)` returns exactly `row['bytes']` of tensor data; GGUF v3, one data section, 32 B aligned."""
    names = [r for r in rows]
    kv = [("general.architecture", "hgn"), ("general.name", header["tag"]),
          ("hgn.container.version", header["version"])]
    metas = b""
    for key, value in kv:
        if isinstance(value, str):
            metas += _s(key) + struct.pack("<I", GGUF_STRING) + _s(value)
        else:
            metas += _s(key) + struct.pack("<I", GGUF_UINT32) + struct.pack("<I", value)

    infos, offsets, cursor = b"", [], 0
    for row in names:
        ne = list(reversed(row["dims"])) if len(row["dims"]) > 1 else list(row["dims"])
        infos += _s(row["name"]) + struct.pack("<I", len(ne))
        infos += b"".join(struct.pack("<Q", d) for d in ne)
        infos += struct.pack("<I", ggml_type(row["dtype"])) + struct.pack("<Q", cursor)
        offsets.append((cursor, row))
        cursor += (row["bytes"] + ALIGN - 1) // ALIGN * ALIGN

    head = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(names), len(kv)) + metas + infos
    head += bytes((-len(head)) % ALIGN)
    out.write(head)
    for offset, row in offsets:
        out.write(payload(row))
        out.write(bytes((-row["bytes"]) % ALIGN))
    return len(names)


def _check_width(row):
    """A payload must be exactly `elements x width` bytes, or the GGUF would declare `ne` that the data does not
    fill and a reader would take the alignment padding after it as values.  1174 of 1174 exact rows in the real
    container hold this, so a row that does not is a container that lies, not a tensor to convert."""
    want = row["elements"] * WIDTH[row["dtype"]]
    if row["bytes"] != want:
        raise H.BadContainer(f"{row['name']}: dtype {row['dtype']} payload is {row['bytes']} bytes for "
                             f"{row['elements']} elements, so {want}; the dims and the payload disagree")


def convert(source, out_path, use_range=False, allow_partial=False):
    header, rows = _container(source, use_range)
    exact = [r for r in rows if r["dtype"] in EXACT]
    for row in exact:
        _check_width(row)
    refused = [r for r in rows if r["dtype"] not in EXACT]
    refused_bytes = sum(r["bytes"] for r in refused)
    for code in sorted({r["dtype"] for r in refused}):
        group = [r for r in refused if r["dtype"] == code]
        print(f"refused dtype {code}: {len(group)} tensors, {sum(r['bytes'] for r in group)} bytes -- "
              f"{REFUSALS.get(code, 'unknown code')}", file=sys.stderr)
    print(f"exact: {len(exact)} tensors, {sum(r['bytes'] for r in exact)} bytes; "
          f"refused: {len(refused)} tensors, {refused_bytes} bytes", file=sys.stderr)
    if refused and not allow_partial:
        print(f"hgn_to_gguf: refusing to write a GGUF missing {refused_bytes} bytes; "
              f"--allow-partial writes the exact tensors only", file=sys.stderr)
        return 3

    def payload(row):
        return _region(source, row["offset"], row["bytes"], use_range=use_range)

    with open(out_path, "wb") as out:
        written = write_gguf(out, header, exact, payload)
    print(f"wrote {written} tensors to {out_path} ({os.path.getsize(out_path)} bytes)")
    return 0 if not refused else 3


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
    for code in sorted(EXACT):
        group = [r for r in rows if r["dtype"] == code]
        if not group:
            continue
        row = group[0]
        _check_width(row)
        before = _region(source, row["offset"], row["bytes"], use_range=use_range)
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            path = f.name
        try:
            with open(path, "wb") as out:
                write_gguf(out, header, [row], lambda r: before)
            infos, data, data_at = read_gguf(path)
            at = data_at + infos[0][3]
            written = data[at:at + row["bytes"]]
            ok = (infos[0][0] == row["name"] and infos[0][2] == EXACT[code]
                  and list(infos[0][1]) == list(reversed(row["dims"])) and written == before)
        finally:
            os.unlink(path)
        print(f"dtype {code} -> ggml {EXACT[code]}  {row['name']}  {row['bytes']} bytes  "
              f"{'bit-exact' if ok else 'DIFFERS'}")
        bad += not ok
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


def _region(source, offset, nbytes, use_range=False):
    """Exactly `nbytes` of a payload, from disk or by range request.

    hgn_inventory.fetch() reads from offset 0 only (it is the header reader), so a payload needs its own
    request -- with the same rule: a server that answers 200 instead of 206 is refusing, not cooperating.
    """
    if source.startswith(("http://", "https://")) and use_range:
        import urllib.request
        headers = {"Range": f"bytes={offset}-{offset + nbytes - 1}"}
        token = _token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(source, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as r:
            if r.status != 206:
                raise H.BadContainer(f"range request answered {r.status}, not 206")
            data = r.read(nbytes)
        if len(data) != nbytes:
            raise H.BadContainer(f"range request returned {len(data)} of {nbytes} bytes at {offset}")
        return data
    with open(source, "rb") as f:
        f.seek(offset)
        data = f.read(nbytes)
    if len(data) != nbytes:
        raise H.BadContainer(f"short read at {offset}: {len(data)} of {nbytes} bytes")
    return data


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
        if kind == GGUF_STRING:
            n = struct.unpack_from("<Q", data, pos)[0]
            pos += 8 + n
        else:
            pos += 4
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


def self_test():
    cases, bad, tmp = [], 0, []

    def synth(tensors, tag=b"gguf-test"):
        with tempfile.NamedTemporaryFile(suffix=".hgn", delete=False) as f:
            f.write(H.build_container(tensors, tag))
            path = f.name
        tmp.append(path)
        return path

    def round_trip():
        path = synth([("a.weight", 0, (8, 4), 64, 0), ("b.weight", 4, (3,), 24, 0),
                      ("c.weight", 2, (20,), 40, 0), ("d.weight", 23, (64,), 33, 0)])
        out = path + ".gguf"
        tmp.append(out)
        rc = convert(path, out, allow_partial=True)
        infos, data, data_at = read_gguf(out)
        assert rc == 3, rc                        # the refused code is reported, the exact ones are written
        assert [i[0] for i in infos] == ["a.weight", "b.weight", "c.weight"], infos
        assert [i[2] for i in infos] == [GGML_TYPE_BF16, GGML_TYPE_I64, GGML_TYPE_F16], infos
        assert infos[0][1] == (4, 8), infos[0][1]          # ggml dims are fastest-varying first
        h, rows = H.read_container(path)
        exact_rows = [r for r in rows if r["dtype"] in EXACT]
        assert len(exact_rows) == len(infos), (len(exact_rows), len(infos))
        for (name, _, _, offset), row in zip(infos, exact_rows):
            got = data[data_at + offset:data_at + offset + row["bytes"]]
            want = _region(path, row["offset"], row["bytes"])
            assert got == want, f"{name} payload differs from the container"

    def refuses_a_code_with_no_twin():
        path = synth([("a.weight", 23, (64,), 33, 0)])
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

    cases = [("a container converts to a GGUF whose payloads are the container's bytes, bit for bit", round_trip, False),
             ("a code with no ggml twin is refused and no file is written", refuses_a_code_with_no_twin, False),
             ("code 0 converts as bf16, whose reading of the same words is the zero-centred one", code_0_is_bf16_not_f16, False),
             ("--verify reports identity for the exact codes", verify_identity_on_a_local_file, False),
             ("--verify reports a difference when the writer mangles a payload", verify_catches_a_mangled_write, False),
             ("a payload that disagrees with its dims stops the conversion", a_payload_that_disagrees_with_its_dims_is_refused, True)]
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


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    flags = [a for a in argv[1:] if a.startswith("--")]
    if "--self-test" in flags:
        return self_test()
    if not args:
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        print("usage: hgn_to_gguf.py FILE|URL (--convert OUT.gguf | --verify) [--range] [--allow-partial]",
              file=sys.stderr)
        return 2
    use_range = "--range" in flags
    if "--verify" in flags:
        return verify(args[0], use_range=use_range)
    out = None
    for flag in flags:
        if flag.startswith("--convert="):
            out = flag.split("=", 1)[1]
    if out is None:
        print("hgn_to_gguf: --convert=OUT.gguf is required", file=sys.stderr)
        return 2
    return convert(args[0], out, use_range=use_range, allow_partial="--allow-partial" in flags)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
