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
"""model_picker_tsv.py - the console's model picker reads ONE flat file, and this writes it (engine#3868).

The console (`1bit-console-menu`, POSIX sh on the appliance) has no Python and no JSON parser, so the picker cannot
read `registry/loom-community.json` itself. It reads a tab-separated snapshot instead, shipped in the image at
`/usr/share/1bit/model-picker.tsv`, and this tool is the only writer of that file.

Every field comes from the registry, and nothing is derived that the registry does not say:

  id      the registry id (`1bit-MONSTER/qwen3.5-4b-loom`)
  name    its last path component - what a fetched card is called under /data/models
  bytes   the registry's `bytes` (every file the package's lock pins, so the size the user pays)
  licence card/weights terms as `card <c> / weights <w>`, and where the registry records that the publisher stated
          no weights licence, its own `weights_note` sentence verbatim ("licence not stated by the publisher")
  link    the registry's licence link, or `-` when it has none (never a guessed URL)
  gate    the registry's `gate.status` (`untested`, `gated`), or `-` when the entry has no gate block

`--check` regenerates in memory and compares with the committed file, so the snapshot cannot drift from the registry
that a release was cut from. `--selftest` covers the formatting rules without touching the repository.

Usage: model_picker_tsv.py [--registry FILE] [--out FILE] [--check] [--selftest|--self-test]
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REGISTRY = os.path.join(ROOT, "registry", "loom-community.json")
DEFAULT_OUT = os.path.join(ROOT, "os", "v3", "puppy", "embed", "usr", "share", "1bit", "model-picker.tsv")
NO_LICENCE = "licence not stated by the publisher"  # the registry's own words (weights_note)


def licence_text(lic):
    """The terms the registry records, in one line. Absent terms say so; they are never filled in."""
    lic = lic or {}
    parts = []
    card, weights = lic.get("card"), lic.get("weights")
    if card:
        parts.append(f"card {card}")
    if weights:
        parts.append(f"weights {weights}")
    elif lic.get("weights_note"):
        parts.append(f"weights {lic['weights_note']}")  # the registry's own sentence, verbatim
    if not parts:
        return "not stated by the publisher"
    return " / ".join(parts)


def entries(doc):
    """The registry's loadable entries. The file is an object with `about`/`sdk`/`loads`/`entries`/`excluded`; a
    bare list is accepted too, because that is what earlier revisions held and a reader should not care."""
    if isinstance(doc, dict):
        return doc.get("entries") or []
    return doc or []


def rows(doc):
    out = []
    for e in entries(doc):
        ident = str(e.get("id") or "")
        if not ident:
            continue
        name = ident.rstrip("/").split("/")[-1]
        gate = ((e.get("gate") or {}).get("status") or "").strip()
        out.append([
            ident,
            name,
            str(int(e.get("bytes") or 0)),
            licence_text(e.get("licence")),
            ((e.get("licence") or {}).get("link") or "-"),
            gate or "-",
        ])
    out.sort(key=lambda r: r[0].lower())
    return out


def render(doc):
    lines = ["# id\tname\tbytes\tlicence\tlink\tgate",
             f"# {len(rows(doc))} entries from registry/loom-community.json (tools/model_picker_tsv.py)"]
    for r in rows(doc):
        for field in r:
            if "\t" in field or "\n" in field:  # a tab inside a field would shift every column after it
                raise SystemExit(f"model_picker_tsv: field {field!r} carries a tab or a newline")
        lines.append("\t".join(r))
    return "\n".join(lines) + "\n"


def selftest():
    fails = 0

    def ok(what, got, want):
        nonlocal fails
        if got != want:
            print(f"FAIL {what}: {got!r} != {want!r}")
            fails += 1
        else:
            print(f"ok   {what}")

    doc = {"entries": [
        {"id": "o/with-both", "bytes": 3, "gate": {"status": "gated"},
         "licence": {"card": "mit", "weights": "apache-2.0", "link": "https://x/y"}},
        {"id": "o/no-weights", "bytes": 2, "gate": {"status": "untested"},
         "licence": {"card": "mit", "weights": None, "weights_note": NO_LICENCE, "link": "https://x/z"}},
        {"id": "o/no-licence-at-all", "bytes": 1, "licence": {}},
    ]}
    text = render(doc)
    ok("header", text.splitlines()[0], "# id\tname\tbytes\tlicence\tlink\tgate")
    rows_by_id = {r[0]: r for r in rows(doc)}
    ok("both terms", rows_by_id["o/with-both"][3], "card mit / weights apache-2.0")
    ok("absent weights terms say so", rows_by_id["o/no-weights"][3], f"card mit / weights {NO_LICENCE}")
    ok("no terms at all", rows_by_id["o/no-licence-at-all"][3], "not stated by the publisher")
    ok("no link is a dash, not a guess", rows_by_id["o/no-licence-at-all"][4], "-")
    ok("gate label", rows_by_id["o/no-weights"][5], "untested")
    ok("no gate is a dash", rows_by_id["o/no-licence-at-all"][5], "-")
    ok("name is the last path component", rows_by_id["o/no-weights"][1], "no-weights")
    ok("sorted by id", [r[0] for r in rows(doc)], ["o/no-licence-at-all", "o/no-weights", "o/with-both"])
    ok("one line per entry", len(text.strip().splitlines()), 5)
    print("self-test:", "FAIL" if fails else "PASS")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", default=DEFAULT_REGISTRY)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true", help="compare with --out, write nothing")
    # both spellings: this tool's own docs say --selftest, and every other tool in tools/ answers --self-test
    # (add_python_test rows pass that one, which is how ctest row 92 found a parser that only knew the first)
    ap.add_argument("--selftest", "--self-test", dest="selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    with open(a.registry) as fh:
        doc = json.load(fh)
    text = render(doc)
    if a.check:
        try:
            with open(a.out) as fh:
                have = fh.read()
        except FileNotFoundError:
            have = None
        if have != text:
            print(f"model_picker_tsv: {a.out} is not what the registry says "
                  f"(`tools/model_picker_tsv.py` regenerates it)", file=sys.stderr)
            return 1
        print(f"model-picker: {len(rows(doc))} entries, in step with the registry")
        return 0
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write(text)
    print(f"model-picker: {len(rows(doc))} entries -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
