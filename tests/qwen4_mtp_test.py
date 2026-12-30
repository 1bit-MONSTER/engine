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

"""Opt-in Qwen4 MTP regression. See docs/qwen4-mtp.md for the required fixtures."""
import argparse
import hashlib
import os
import re
import subprocess
import tempfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary")
    p.add_argument("gguf", help="UD-Q4_K_XL shard 1 with nextn")
    p.add_argument("replay", help="CIRU integer host dump for 1,2,3,4")
    p.add_argument("--q4nx")
    p.add_argument("--zero-loop")
    args = p.parse_args()
    # Two releases use identical filenames and shapes but different nextn weights.
    digest = hashlib.sha256()
    with open(args.gguf, "rb") as shard:
        for chunk in iter(lambda: shard.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6":
        raise RuntimeError("wrong MTP fixture: use UD-Q4_K_XL first shard from 252c8a4e65")
    help_text = subprocess.check_output([args.binary, "--help"], timeout=10, text=True)
    if "--tokens" not in help_text or "--loop-adapter" not in help_text:
        raise RuntimeError("missing probe help")
    cmd = [args.binary, "--gguf", args.gguf, "--tokens", "1,2,3,4"]

    def run(*options, error=None):
        result = subprocess.run(cmd + list(options), env=dict(os.environ, NPU_INFER_HOST_GEMM="i8"),
                                capture_output=True, text=True, timeout=900)
        if error:
            if result.returncode != 1 or error not in result.stderr:
                raise RuntimeError(f"expected {error!r}, got {result.returncode}: {result.stderr[-500:]}")
            return None
        if result.returncode:
            raise RuntimeError(f"probe failed with {result.returncode}: {result.stderr[-1000:]}")
        rows = [tuple(map(int, row)) for row in re.findall(
            r"^pos=(\d+) token=(\d+) draft=(\d+) target=(\d+)$", result.stdout, re.MULTILINE)]
        if not rows or any(row[0] != i for i, row in enumerate(rows)):
            raise RuntimeError(f"missing or reordered rows: {rows}")
        matches = sum(row[2] == row[3] for row in rows[1:])
        if f"matches={matches} scored={len(rows)-1} hc_width=8192" not in result.stdout.splitlines():
            raise RuntimeError("wrong warmup, score or HC width")
        return rows

    run("--replay", args.replay, "--generate", "1", error="recorded tokens only")
    run("--replay", args.replay, "--loop-adapter", "unused", error="requires the GGUF target")
    with tempfile.TemporaryDirectory() as tmp:
        run("--replay", tmp, error="missing or wrong-sized row")
    replay = run("--replay", args.replay)
    expected = [(0, 1, 77, 198), (1, 2, 220, 220), (2, 3, 16, 4), (3, 4, 5, 5)]
    if replay != expected:
        raise RuntimeError(f"UD nextn / CIRU replay changed: {replay}")
    if args.q4nx and run("--q4nx", args.q4nx) != replay:
        raise RuntimeError("live Q4NX target disagrees with recorded HC replay")
    if args.zero_loop:
        base = run("--generate", "2")
        if len(base) != 6 or any(base[i][1] != base[i-1][3] for i in (4, 5)):
            raise RuntimeError("continuation did not use the target choice")
        if run("--generate", "2", "--loop-adapter", args.zero_loop) != base:
            raise RuntimeError("zero-gate loop changed the greedy path")
    print("PASS Qwen4 MTP")


if __name__ == "__main__":
    main()
