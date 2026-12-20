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
"""The one binary's out-of-tree backend registration, checked where it can silently stop existing (engine#3848).

P2 (#4356) made `libggml-hrx.so` reachable without `GGML_BACKEND_PATH` by dlopen-ing the module that sits beside the
executable. Two properties make that work, and neither is visible to the compiler or to any existing test:

  1. BOTH paths that start the fork call it -- `app/llama_inproc.cpp` (serve) and `app/llama_probe.cpp` (the roster
     print). The header says why it exists: llama-serve found the module and llama-probe did not, so the probe
     printed a device list with no HRX0 in it while every endpoint still answered.
  2. The call comes AFTER `llama_backend_init()`. That function runs `ggml_backend_load_all()` only when no backend
     is registered yet (`if (!ggml_backend_reg_count())` in the pinned fork), so registering our module first
     suppresses the CPU backend and turns a DL build into "no backends at all" -- the opposite failure, and just as
     silent.

Reads three sources; no compiler, no device, no network, ~5 ms. Fixtures keep the test honest: a call placed before
init, a missing call, and a mention that exists only in a comment all have to fail.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CALL = "onebit_llama_load_out_of_tree_backends"
PATHS = ["app/llama_inproc.cpp", "app/llama_probe.cpp", "app/llama_embed.cpp"]


def strip_comments(text: str) -> str:
    """Drop // and /* */ comments so a commented-out call cannot pass as a live one."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def order_problem(text: str) -> str:
    """'' when the file registers after init, else what is wrong with it."""
    code = strip_comments(text)
    if "llama_backend_init()" not in code:
        return "does not call llama_backend_init()"
    if CALL not in code:
        return "never calls " + CALL + "()"
    return ""


def check_order(text: str) -> str:
    """order_problem(), plus the ordering rule itself -- the half a fixture is built to break."""
    problem = order_problem(text)
    if problem:
        return problem
    code = strip_comments(text)
    init_at = code.index("llama_backend_init()")
    call_at = code.index(CALL)
    if call_at < init_at:
        return "calls " + CALL + "() before llama_backend_init(), which suppresses the CPU backend"
    return ""


def main() -> int:
    failures = []

    header = ROOT / "app/llama_backends.h"
    if not header.exists() or CALL not in strip_comments(header.read_text()):
        failures.append("app/llama_backends.h does not declare " + CALL + "()")

    impl = ROOT / "app/llama_backends.cpp"
    body = strip_comments(impl.read_text()) if impl.exists() else ""
    if not body:
        failures.append("app/llama_backends.cpp is missing")
    else:
        if "#if defined(ONEBIT_LLAMA_HRX_DL)" not in body:
            failures.append("app/llama_backends.cpp has no ONEBIT_LLAMA_HRX_DL implementation")
        # A non-DL build must still link every caller, so the guarded implementation needs a stub beside it.
        if len(re.findall(r"\b" + CALL + r"\s*\([^)]*\)\s*\{", body)) < 2:
            failures.append("app/llama_backends.cpp has no stub for non-DL builds, so callers will not link")

    for rel in PATHS:
        path = ROOT / rel
        if not path.exists():
            failures.append(rel + " is missing")
            continue
        problem = check_order(path.read_text())
        if problem:
            failures.append(rel + " " + problem)

    # Fixtures: the three ways this can regress, each of which must be caught by check_order() itself.
    good = "int main() {\n  llama_backend_init();\n  onebit_llama_load_out_of_tree_backends();\n}\n"
    if check_order(good):
        failures.append("fixture: the correct order was rejected (" + check_order(good) + ")")
    for name, text, expected in [
        ("call before init", "llama_backend_init();", "before llama_backend_init()"),
        ("no call at all", "llama_backend_init();", "never calls "),
        ("comment only", "llama_backend_init(); // onebit_llama_load_out_of_tree_backends();", "never calls "),
    ]:
        if name == "call before init":
            text = ("onebit_llama_load_out_of_tree_backends();\n" + text)
        problem = check_order(text)
        if expected not in problem:
            failures.append("fixture '" + name + "': expected a '" + expected + "' failure, got '" + problem + "'")

    for f in failures:
        print("FAIL:", f)
    if not failures:
        print("ok: all fork start paths register out-of-tree backends after llama_backend_init()")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
