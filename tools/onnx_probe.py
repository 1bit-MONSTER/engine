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
"""Is there a USABLE `onnx` module here, or only this repository's `onnx/` directory?

The tree carries an `onnx/` directory at its root (the engine's own graph reader). Python treats a bare directory
with no `__init__.py` as a *namespace package*, so from anywhere inside the tree

    import onnx            ->  succeeds, with onnx.__file__ == None

and a dependency probe written that way passes on a box where onnx is not installed at all. The failure then lands
later and pointed the wrong way: `AttributeError: module 'onnx' has no attribute 'load'` in a tool that meant to
say "onnx is not installed", or a test arm that fails instead of skipping (engine#4205 found two of those; the
BACKLOG line this file closes names the class).

Ask for the symbols the callers use, not for the package name. A regular package found anywhere on sys.path beats a
namespace directory (PEP 420), so the probe returns True only for a real installation.

Usage, from a tool or a test:

    from onnx_probe import have_onnx
    if not have_onnx():
        ...skip, or return the "onnx is not installed" message...

`--self-test` proves the trap and the fix on this interpreter without needing onnx installed:

    temp/onnx/            an empty directory, the shape this repo has
    python -S -c "import onnx; print(onnx.__file__)"     -> None, exit 0     (the false positive)
    python -S -c "from onnx import load, TensorProto"    -> ImportError      (what the probe asks for)

`-S` keeps site-packages off the path so the arm means the same thing on a box that has onnx and on CI that does not.
"""

import os
import subprocess
import sys

# The symbols the callers in this tree actually use. `load` is `onnx.load`; `TensorProto`/`helper` are what the
# fixture builders reach for. A module that has none of these is not the onnx anyone meant.
NEEDED = ("load", "TensorProto")

_PROBE = "from onnx import %s  # noqa: F401\n" % ", ".join(NEEDED)


def have_onnx():
    """True only when `from onnx import <NEEDED>` works -- i.e. a real onnx, not this tree's `onnx/` directory."""
    try:
        exec(compile(_PROBE, "<onnx probe>", "exec"), {})
        return True
    except Exception:
        return False


def why_not():
    """The short reason a caller can put in a machine-checked message. Stable text on purpose: `q4nx_tail_head.py`
    returns it as an exit-6 explanation and `tests/q4nx_tail_head_test.py` compares it, so the wording is a contract.
    The trap-specific detail lives in `explain()`, for the places that print to a person."""
    return "onnx is not importable"


def explain():
    """The long reason, for a human: it names the namespace-directory trap when that is what happened."""
    try:
        import onnx  # noqa: F401
    except ImportError:
        return "onnx is not importable: the module is not installed"
    where = getattr(onnx, "__file__", None)
    if where is None:
        return ("onnx is not importable: `import onnx` resolved to a namespace directory (this tree's own `onnx/`), "
                "not to the onnx package -- install onnx, or run from outside the source tree")
    return ("onnx is not importable: onnx %s is installed but provides no %s"
            % (getattr(onnx, "__version__", "?"), " / ".join(NEEDED)))


def self_test():
    import tempfile

    failures = 0

    def check(ok, what):
        nonlocal failures
        print(("ok    " if ok else "FAIL  ") + what)
        if not ok:
            failures += 1

    def run_in(cwd, code):
        r = subprocess.run([sys.executable, "-S", "-c", code], cwd=cwd, capture_output=True, text=True)
        return r.returncode, (r.stdout + r.stderr).strip()

    with tempfile.TemporaryDirectory() as d:
        # The shape this repository has: a directory named `onnx`, nothing in it, no __init__.py.
        os.makedirs(os.path.join(d, "onnx"), exist_ok=True)

        rc, out = run_in(d, "import onnx; print(onnx.__file__)")
        print("  bare probe from a tree with onnx/: rc=%d out=%r" % (rc, out))
        check(rc == 0 and out.endswith("None"),
              "`import onnx` SUCCEEDS against an empty `onnx/` directory -- the false positive this file fixes")

        rc, out = run_in(d, _PROBE)
        print("  symbol probe from the same tree: rc=%d out=%r" % (rc, (out.splitlines() or [""])[-1]))
        check(rc != 0, "the symbol probe REFUSES that directory, so a missing onnx is reported as missing")

        rc, out = run_in(d, "import sys; sys.path.insert(0, %r); from onnx_probe import have_onnx; "
                            "print(have_onnx())" % os.path.dirname(os.path.abspath(__file__)))
        print("  have_onnx() from the same tree: rc=%d out=%r" % (rc, out))
        check(rc == 0 and out.endswith("False"), "have_onnx() returns False in that tree")

    # And on this interpreter, with site-packages in play: whatever onnx is here, the answer must match the symbols.
    rc, _ = run_in(os.path.dirname(os.path.abspath(__file__)), "pass")
    here = have_onnx()
    print("  this interpreter: have_onnx() = %s (%s)" % (here, "real onnx present" if here else explain()))
    check(rc == 0, "the self-test itself runs under -S")

    print("onnx_probe --self-test: %d failure(s)" % failures)
    return 1 if failures else 0


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(self_test())
    print("have_onnx: %s" % have_onnx())
    if not have_onnx():
        print(explain())
    sys.exit(0 if have_onnx() else 1)
