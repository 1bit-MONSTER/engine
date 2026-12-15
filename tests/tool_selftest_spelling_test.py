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
"""tool_selftest_spelling_test.py -- both self-test spellings run every tool's own arms.

BACKLOG line 268 (pi-npusweep 12-11): the fleet sweep looks for `--self-test`, but eight tools implemented only
`--selftest`, so their self-test was reported as broken instead of running. Each now takes both spellings; this drives
both on every one of them and compares the two outputs (temp paths normalised), so an alias that silently stops
dispatching to the self-test fails here.
"""
import os
import re
import subprocess
import sys

TOOLS = (
    "tools/batched_repeat.py",
    "tools/dflash_draft_info.py",
    "tools/gsm8k_eval.py",
    "tools/logprob_agree.py",
    "tools/mtp_depth_pool.py",
    "tools/mtp_head_ref.py",
    "tools/npu_pack_components.py",
    "tools/spec_decode_acceptance.py",
)


def run(root, tool, flag):
    return subprocess.run([sys.executable, os.path.join(root, tool), flag], cwd=root,
                          capture_output=True, text=True, timeout=180)


def normalise(text):
    return re.sub(r"/tmp/[^\s:]+", "/tmp/X", text)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fails = 0

    def check(label, ok, detail=""):
        nonlocal fails
        if ok:
            print("ok   " + label)
        else:
            print("FAIL " + label + ("  [" + detail + "]" if detail else ""))
            fails += 1

    for tool in TOOLS:
        old = run(root, tool, "--selftest")
        new = run(root, tool, "--self-test")
        check("%s --selftest runs its self-test (rc %d)" % (tool, old.returncode), old.returncode == 0,
              (old.stderr or old.stdout).strip()[-200:])
        check("%s --self-test runs its self-test (rc %d)" % (tool, new.returncode), new.returncode == 0,
              (new.stderr or new.stdout).strip()[-200:])
        check("%s: both spellings print the same self-test result" % tool,
              normalise(old.stdout) == normalise(new.stdout),
              "differences: %r" % (normalise(new.stdout)[:120],))

    print("tool_selftest_spelling: %s" % ("ok" if fails == 0 else "%d failure(s)" % fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
