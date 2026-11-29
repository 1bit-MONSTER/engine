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
"""config/lemonade-pin.json must name the Lemonade fork commit the tree pins (third_party/lemonade).

The README's "Lemonade embedded" badge reads config/lemonade-pin.json from main through shields.io, so no page hard-codes
the Lemonade version (owner rule). The file carries two facts:

    "lemonade"  the upstream lemonade-sdk/lemonade release the fork carries (vYYYY.WW.N). Our fork PORTS each release
                onto its main rather than merging the tag, so git cannot derive it; whoever lands a release port sets it
                (`--write --lemonade vYYYY.WW.N`), and a bump that only follows the fork's main keeps it.
    "fork"      the 1bit-MONSTER/lemonade commit, 40 hex - this check holds it equal to the third_party/lemonade gitlink,
                so a pin bump that forgets the file fails here instead of leaving the badge on an older pin.

    --check [--root R]                       the file is valid and its fork commit is the gitlink (from the index, so a
                                             staged bump is checked as it will be committed)
    --write [--lemonade vX] [--root R]       rewrite the file from the gitlink; without --lemonade the release is kept
    --self-test                              the rules above, against a throwaway git repository
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile

PIN = "config/lemonade-pin.json"
SUB = "third_party/lemonade"
TAG = re.compile(r"v\d{4}\.\d{1,2}\.\d+")
ABOUT = ("The Lemonade this engine embeds: the upstream lemonade-sdk/lemonade release our fork carries, and the "
         "1bit-MONSTER/lemonade commit third_party/lemonade pins. Read by the README's 'Lemonade embedded' badge; "
         "tools/ci/lemonade_pin_check.py holds 'fork' equal to the gitlink and writes this file (--write).")


def gitlink(root):
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-s", "--", SUB], capture_output=True, text=True).stdout.split()
    if len(out) < 2 or out[0] != "160000":
        return None
    return out[1]


def problems(root):
    p = pathlib.Path(root) / PIN
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError) as e:
        return [f"{PIN}: unreadable ({e})"]
    errs = []
    if not isinstance(d, dict) or set(d) != {"about", "lemonade", "fork"}:
        return [f"{PIN}: must hold exactly the keys about, lemonade, fork"]
    if not isinstance(d["lemonade"], str) or not TAG.fullmatch(d["lemonade"]):
        errs.append(f"{PIN}: lemonade {d['lemonade']!r} is not a release tag (vYYYY.WW.N)")
    link = gitlink(root)
    if link is None:
        errs.append(f"{SUB} is not a gitlink in this tree's index")
    elif d["fork"] != link:
        errs.append(f"{PIN}: fork {str(d['fork'])[:12]} but {SUB} pins {link[:12]} - a Lemonade bump must update the file "
                    f"(python3 tools/ci/lemonade_pin_check.py --write, plus --lemonade vX for a release port)")
    return errs


def write(root, tag=None):
    p = pathlib.Path(root) / PIN
    link = gitlink(root)
    if link is None:
        sys.exit(f"lemonade_pin: {SUB} is not a gitlink in {root}")
    if tag is None:
        try:
            tag = json.loads(p.read_text())["lemonade"]
        except (OSError, ValueError, KeyError, TypeError):
            sys.exit(f"lemonade_pin: no release in {PIN} to keep; pass --lemonade vYYYY.WW.N")
    if not TAG.fullmatch(tag):
        sys.exit(f"lemonade_pin: {tag!r} is not a release tag (vYYYY.WW.N)")
    p.write_text(json.dumps({"about": ABOUT, "lemonade": tag, "fork": link}, indent=1) + "\n")
    return tag, link


def self_test():
    with tempfile.TemporaryDirectory() as t:
        def git(*a):
            subprocess.run(["git", "-C", t, *a], check=True, capture_output=True)
        git("init", "-q")
        a, b = "a" * 40, "b" * 40
        git("update-index", "--add", "--cacheinfo", f"160000,{a},{SUB}")
        (pathlib.Path(t) / "config").mkdir()
        cases = []
        write(t, "v2026.48.3")
        cases.append(("written from the gitlink: clean", problems(t) == []))
        git("update-index", "--cacheinfo", f"160000,{b},{SUB}")
        cases.append(("gitlink moved, file not: FAIL", len(problems(t)) == 1 and "pins bbbbbbbbbbbb" in problems(t)[0]))
        tag, link = write(t)
        cases.append(("--write without --lemonade keeps the release", (tag, link) == ("v2026.48.3", b) and problems(t) == []))
        p = pathlib.Path(t) / PIN
        d = json.loads(p.read_text()); d["lemonade"] = "2026.48.3"; p.write_text(json.dumps(d))
        cases.append(("a release without the v: FAIL", any("not a release tag" in e for e in problems(t))))
        d["lemonade"] = "v2026.48.3"; d["extra"] = 1; p.write_text(json.dumps(d))
        cases.append(("an extra key: FAIL", any("exactly the keys" in e for e in problems(t))))
        p.write_text("{")
        cases.append(("unreadable JSON: FAIL", any("unreadable" in e for e in problems(t))))
    bad = [n for n, ok in cases if not ok]
    for n, ok in cases:
        print(("ok   " if ok else "FAIL ") + n)
    print(f"lemonade_pin self-test: {len(cases) - len(bad)}/{len(cases)} ok")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    g.add_argument("--self-test", action="store_true")
    ap.add_argument("--lemonade")
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.write:
        tag, link = write(a.root, a.lemonade)
        print(f"lemonade_pin: wrote {PIN}: lemonade {tag}, fork {link[:12]}")
        return 0
    errs = problems(a.root)
    for e in errs:
        print(f"lemonade_pin: {e}")
    if not errs:
        d = json.loads((pathlib.Path(a.root) / PIN).read_text())
        print(f"lemonade_pin: {PIN} = Lemonade {d['lemonade']}, fork {d['fork'][:12]} = the {SUB} gitlink")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
