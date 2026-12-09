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
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    base = sys.argv[1]
    cfg = git("config", "-f", ".gitmodules", "--get-regexp", r"submodule\..*\.(path|url)")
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
    if bad:
        print("a pin moved backwards or sideways: point it at a commit that contains the old one "
              "(git submodule update --remote), or label the PR \"pin rollback\" if that is intended")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
