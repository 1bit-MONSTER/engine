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
"""`tools/onebp_import.py` refuses a 1BP package by name, because 1BP was retired (29 Nov 2026).

The importer's subject is gone -- the format is retired, its HF repos and local `.1bp` files were
deleted -- but its ctest row is a registration, and `tools/ci/registration_loss_check.py` reads a row
that disappears as a deletion the merge honours, with no way to declare one intended. So the row stays
and its subject is the refusal, and this pins that refusal where a reader will see it:

1. any invocation refuses with exit 2 and ONE line on stderr that names the retirement and the way out
   (GGUF, `--device hrx`, docs/serve.md) -- stdout stays empty, so a caller that reads stdout cannot
   mistake the refusal for a written container;
2. it refuses without reading its input: a file that really starts with the 1BP magic `1BP\\0` comes
   back byte-identical and no output directory is created (an importer that still parsed would have to
   touch one or the other);
3. no flag buys a pass: `--verify <model> <out>`, a bare call and a nonexistent input all produce the
   same exit and the same bytes on stderr -- a script from before the retirement does not get "this one
   still works" from the flag it happened to pass;
4. the exit is 2, not 1: 1 is this tree's "the input was refused", and a retirement is not a verdict on
   the caller's file (compare `tools/onebp_import.py`'s docstring, and docs/pre-pr-checks.md's rc 2).

No numpy, no gguf, no model, no device: the whole contract is argv in, one line out.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, os.pardir, "tools", "onebp_import.py")

FAIL = []
# The facts the refusal has to carry, not its exact wording: the retirement date, what models are now,
# and the route a caller can take. Spelled out here so a message that drifts to "cannot read 1BP" (which
# would read as a parser that might still work on another file) fails this row.
MUST_SAY = ("retired 29 Nov 2026", "GGUF", "Loom", "--device hrx", "docs/serve.md")


def check(ok, what, why=""):
    if ok:
        print("ok  ", what)
        return
    FAIL.append(what)
    print("FAIL", what, ("  -- " + why) if why else "")


def run(*argv, cwd=None):
    return subprocess.run([sys.executable, TOOL, *argv], capture_output=True, text=True, cwd=cwd)


def refused(p, want_same=None):
    """The three properties every invocation must have. Returns the stderr text for comparison."""
    check(p.returncode == 2, f"exit is 2 (got {p.returncode})", "1 is 'your file was refused'; a retirement is not a verdict on it")
    check(p.stdout == "", "stdout is empty", f"got {p.stdout!r}: a caller reading stdout would see a container that was never written")
    lines = p.stderr.splitlines()
    check(len(lines) == 1, f"one line on stderr (got {len(lines)})", p.stderr[:300])
    check("Traceback" not in p.stderr, "no traceback", p.stderr[:300])
    for fact in MUST_SAY:
        check(fact in p.stderr, f"the refusal names {fact!r}", p.stderr[:300])
    if want_same is not None:
        check(p.stderr == want_same, "identical refusal to the plain call", f"{p.stderr!r} != {want_same!r}")
    return p.stderr


def main():
    d = tempfile.mkdtemp(prefix="onebp-retired-")
    out = os.path.join(d, "container")
    model = os.path.join(d, "model.1bp")
    # A file that is a 1BP package as far as anything cheap can tell: the magic, then a header-shaped body.
    head = b"1BP\x00" + bytes(range(252))
    with open(model, "wb") as f:
        f.write(head * 4)
    before = open(model, "rb").read()

    plain = run(model, out, cwd=d)
    say = refused(plain)
    check(not os.path.exists(out), "no output directory was created", out)

    # 2. the input is not read: the same bytes, no container, the same message.
    after = open(model, "rb").read()
    check(after == before, "the .1bp input is byte-identical afterwards", "the tool modified its input")

    # 3. no flag buys a pass -- a stale script's flag or a missing file changes nothing.
    refused(run("--verify", model, out, cwd=d), want_same=say)
    refused(run(cwd=d), want_same=say)
    refused(run(os.path.join(d, "no-such.1bp"), out, cwd=d), want_same=say)
    check(not os.path.exists(out), "still no output directory after every arm", out)

    print("onebp_import_test:", "ok" if not FAIL else f"{len(FAIL)} FAILED")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
