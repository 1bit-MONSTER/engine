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
"""Fail a pull request that moves a submodule pin backwards or sideways.

usage: tools/check_pins.py <base-commit>

For every submodule whose gitlink differs between <base-commit> and HEAD, GitHub's compare API
must say the new commit is ahead of the old one. A pin that is behind or has diverged drops
commits the engine already shipped, as #154 did to third_party/llama.cpp (it lost ZAYA1-VL);
a deliberate rollback is merged with the "pin rollback" label, which skips this check.
An hrx-system pin must also match the commit recorded as passing the long-prompt
HRX check in config/hrx-long-prompt-validated-pin.config. Repositories the token cannot
read (private ones) are reported and skipped.
"""
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

HRX_PATH = "third_party/hrx-system"

# Every file whose last non-comment line names a commit the bump and the guard must read. Both readers grep
# forty hex, so a short or malformed line reads as "no hold": the guard passes vacuously and the bump moves
# the pin (engine#4067).
HOLD_FILES = ("config/hrx-system-hold.config", "config/llama-mirror-hold.config")

# Pins that are NOT gitlinks, so the submodule walk above cannot see them and a stale branch can revert one of
# these invisibly (BACKLOG 12-12, from the #4345 review): the private kernels the release compiles in, and the
# Lemonade fork commit the README badge reports. Both are 40-hex values in a file the bump edits by hand, which is
# exactly the shape `git diff` shows and nothing checks. Each entry is (path, repo, regex whose group 1 is the pin).
FILE_PINS = (
    ("config/gpu-kernels.config", "1bit-MONSTER/gpu-kernels", r"^sha=([0-9a-f]{40})\s*$"),
    ("config/lemonade-pin.json", "1bit-MONSTER/lemonade", r'"fork"\s*:\s*"([0-9a-f]{40})"'),
)


def file_pin(text, pattern):
    """The pinned 40-hex value in a config file's text, or None when the file does not name one.

    A file that names nothing is a lifted pin, like a hold file; a malformed one is left to the checker that owns
    the file's shape (`config_pin_check.py`, `lemonade_pin_check.py`), so this does not duplicate their rules.
    """
    m = re.search(pattern, text or "", re.MULTILINE)
    return m.group(1) if m else None


def pin_move_error(path, old, new, status):
    """None when a non-gitlink pin moved forward, else the sentence to print.

    Same rule as the gitlinks: forward is allowed, backwards or sideways drops commits the engine already shipped.
    """
    if status in ("ahead", "identical"):
        return None
    return (f"{path}: {old[:9]} -> {new[:9]} is {status}: a config pin moved backwards or sideways, which reverts "
            f"work the base already has")


def hold_shape_error(path):
    """None when the hold file is readable by the readers, else what is wrong with it.

    A file that names nothing is a lifted hold, which is how it is meant to be lifted. A sha line may carry
    a trailing note and prose lines are ignored, because that is the shape the readers implement.
    """
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    named = [l.strip() for l in lines if l.strip() and not l.lstrip().startswith("#")]
    if not named or any(re.match(r"^[0-9a-f]{40}", l) for l in named):
        return None
    return (f"{path} names {named[0]!r} but no line starts with a 40-character hex sha: the readers would "
            f"see no hold at all, and the bump would move the pin. Write the full commit sha, or delete the "
            f"line to lift the hold.")

HRX_VALIDATED_PIN = "config/hrx-long-prompt-validated-pin.config"


def git_show(ref_path):
    """"<ref>:<path>" as text, or None when either side of that is missing (a file the base does not have)."""
    r = subprocess.run(["git", "show", ref_path], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    if r.returncode != 0:
        # check=True turned a typo in the base ref into an uncaught CalledProcessError traceback.
        # A one-line message and a non-zero exit is what a command-line check should do.
        raise SystemExit(f"check_pins: `git {' '.join(args)}` failed: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode}")
    return r.stdout


def hrx_validation_error(path, new, validated):
    if path == HRX_PATH and new != validated:
        return (f"hrx-system pin {new[:12]} has not passed the long-prompt check; "
                f"run tests/hrx_long_prompt.py on Strix Halo and update {HRX_VALIDATED_PIN}")
    return None


def on_branch_error(path, branch, new, behind_by):
    """None when `new` is on the trunk `.gitmodules` names, else why a forward move is still not a pin.

    "Ahead of the old commit" is satisfied by any descendant, including the head of an unmerged PR branch: a
    CI-tooling PR once moved `third_party/llama.cpp` to a fork PR's branch tip, four commits of somebody else's
    feature, and this check said `ok` because the tip really was ahead (#4283). A pin has to be a commit the
    trunk contains, so the pin bump cannot smuggle a branch that is still under review.
    """
    if behind_by == 0:
        return None
    return (f"{path}: {new[:9]} is ahead of the old pin but {behind_by} commit(s) behind "
            f"`{branch}`, so it is a branch tip rather than a pin: point the gitlink at a commit on "
            f"`{branch}` (mainline), and land the feature that is on the branch first")


def gitlink(commit, path):
    out = git("ls-tree", commit, "--", path).split()
    return out[2] if len(out) >= 3 and out[1] == "commit" else None


def compare(repo, old, new):
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/compare/{old}...{new}",
                                 headers={"Accept": "application/vnd.github+json"})
    if os.environ.get("GITHUB_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["GITHUB_TOKEN"])
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def main():
    # `--help` used to pass `len(sys.argv) == 2`, so it became a base ref, `git diff` returned nothing
    # and the tool exited 0 having printed nothing: a check that answered a request for help with a
    # silent success. It is the worst shape of the three found in this family -- a crash at least says
    # it broke, and this says "all fine".
    if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        return self_test()
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    base = sys.argv[1]
    cfg = git("config", "-f", ".gitmodules", "--get-regexp", r"submodule\..*\.(path|url|branch)")
    subs = {}
    for line in cfg.splitlines():
        key, value = line.split(" ", 1)
        name, field = key[len("submodule."):].rsplit(".", 1)
        subs.setdefault(name, {})[field] = value
    with open(HRX_VALIDATED_PIN, encoding="utf-8") as f:
        validated_hrx_pin = next(
            (line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")),
            "",
        )
    bad = 0
    for hold in HOLD_FILES:
        shape_error = hold_shape_error(hold)
        if shape_error:
            print(f"FAIL {shape_error}")
            bad += 1
    for sub in subs.values():
        path, url = sub.get("path"), sub.get("url", "")
        old, new = gitlink(base, path), gitlink("HEAD", path)
        if not old or not new or old == new:
            continue
        validation_error = hrx_validation_error(path, new, validated_hrx_pin)
        if validation_error:
            print(f"FAIL {validation_error}")
            bad += 1
            continue
        m = re.match(r"https://github\.com/([^/]+/[^/]+?)(?:\.git)?/?$", url)
        if not m:
            print(f"skip {path}: {url} is not on GitHub")
            continue
        try:
            status = compare(m.group(1), old, new)["status"]
        except urllib.error.HTTPError as e:
            print(f"skip {path}: cannot compare in {m.group(1)} (HTTP {e.code})")
            continue
        ok = status in ("ahead", "identical")
        print(f"{'ok  ' if ok else 'FAIL'} {path}: {old[:9]} -> {new[:9]} is {status}")
        bad += not ok
        if not ok:
            continue
        # Forward is necessary, not sufficient: the new commit also has to be one the trunk CONTAINS, or a
        # branch tip passes as a pin (#4283 moved the llama.cpp gitlink to an unmerged PR's head, 4 commits of
        # another lane's feature, and the only question asked was whether it was ahead).
        branch = sub.get("branch")
        if not branch:
            print(f"skip {path}: .gitmodules names no branch for it, so a trunk commit cannot be told from a tip")
            continue
        try:
            behind = compare(m.group(1), new, branch)["behind_by"]
        except urllib.error.HTTPError as e:
            print(f"skip {path}: cannot compare {new[:9]} against `{branch}` (HTTP {e.code})")
            continue
        branch_error = on_branch_error(path, branch, new, behind)
        if branch_error:
            print(f"FAIL {branch_error}")
            bad += 1
    for path, repo, pattern in FILE_PINS:
        before, after = git_show(f"{base}:{path}"), git_show(f"HEAD:{path}")
        if before is None or after is None:
            print(f"skip {path}: not in both the base and HEAD")
            continue
        old, new = file_pin(before, pattern), file_pin(after, pattern)
        if not old or not new or old == new:
            continue
        try:
            status = compare(repo, old, new)["status"]
        except urllib.error.HTTPError as e:
            print(f"skip {path}: cannot compare in {repo} (HTTP {e.code})")
            continue
        error = pin_move_error(path, old, new, status)
        if error:
            print(f"FAIL {error}")
            bad += 1
        else:
            print(f"ok   {path}: {old[:9]} -> {new[:9]} is {status}")
    if bad:
        print("a pin moved backwards or sideways: point it at a commit that contains the old one "
              "(git submodule update --remote), or label the PR \"pin rollback\" if that is intended")
    return 1 if bad else 0


def self_test():
    """The file-pin rules, on strings: what the parse accepts and what a move is allowed to be.

    The network half (the compare API) is exercised by the required step on every pin bump; what can be wrong
    silently is the parsing and the verdict, and both are pure functions.
    """
    fails = 0

    def chk(what, got, want):
        nonlocal fails
        if got == want:
            print(f"  ok    {what}")
        else:
            print(f"  FAIL  {what}: got {got!r}, want {want!r}")
            fails += 1

    kernels = open("config/gpu-kernels.config", encoding="utf-8").read() if os.path.exists("config/gpu-kernels.config") else ""
    lemonade = open("config/lemonade-pin.json", encoding="utf-8").read() if os.path.exists("config/lemonade-pin.json") else ""
    kpat = next(p for f, _, p in FILE_PINS if f == "config/gpu-kernels.config")
    lpat = next(p for f, _, p in FILE_PINS if f == "config/lemonade-pin.json")
    chk("the kernels pin is read out of its config", bool(file_pin(kernels, kpat)), True)
    chk("the lemonade fork pin is read out of its json", bool(file_pin(lemonade, lpat)), True)
    chk("a file that names no pin reads as none", file_pin("# only comments\n", kpat), None)
    chk("a short sha is not read as a pin", file_pin("sha=abc1234\n", kpat), None)
    old, new = "a" * 40, "b" * 40
    chk("a forward move is allowed", pin_move_error("config/x", old, new, "ahead"), None)
    chk("an unchanged pin is not a move", pin_move_error("config/x", old, new, "identical"), None)
    for status in ("behind", "diverged"):
        got = pin_move_error("config/gpu-kernels.config", old, new, status) or ""
        chk(f"a {status} move is refused, naming the file", "config/gpu-kernels.config" in got and status in got, True)
    print(f"check_pins self-test: {'ok' if not fails else str(fails) + ' failure(s)'}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
