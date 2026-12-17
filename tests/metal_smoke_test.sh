#!/usr/bin/env bash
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
#
# tests/metal_smoke_test.sh -- the CPU-side contract of scripts/metal-smoke.sh (route 5, engine#3883).
# No Apple hardware here: this pins what CAN be checked off a Mac -- the script parses, the arms a
# rented Mac needs are named, a non-Darwin host is refused by arm 1 with exit 1 (not a silent pass),
# --help prints the usage, and metal-compile.yml stays disabled with its reason in the header
# (a red metal_compile that means "never started" is worse than a disabled row).
set -u
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
script="$root/scripts/metal-smoke.sh"
wf="$root/.github/workflows/metal-compile.yml"
fails=0
chk() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3: want '$1', got '$2'"; fails=$((fails + 1)); fi; }

[ -f "$script" ] || { echo "FAIL no $script"; exit 1; }
bash -n "$script" || { echo "FAIL $script does not parse"; exit 1; }

# the arms a rented Mac needs are all named
for a in "arm 1a:" "arm 1b:" "arm 2:" "arm 3a:" "arm 3b:" "arm 4:" "arm 5a:" "arm 5b:"; do
    grep -q "\"$a" "$script" && ok=1 || ok=0
    chk 1 "$ok" "the script has $a"
done

# arm 1b's fix-it names both toolchain paths: Xcode 16.3+ downloads MetalToolchain, older Xcode needs the app
grep -q 'on Xcode 16.3+' "$script" && ok=1 || ok=0
chk 1 "$ok" "arm 1b names the Xcode 16.3+ toolchain download"
grep -q 'full Xcode app' "$script" && ok=1 || ok=0
chk 1 "$ok" "and the older-Xcode path (full app + xcode-select)"

# --help prints the usage and exits 2 (usage() exits 2 everywhere)
out=$(bash "$script" --help 2>&1); rc=$?
chk 2 "$rc" "--help exits 2"
case "$out" in *"usage: scripts/metal-smoke.sh --engine DIR"*) ok=1 ;; *) ok=0 ;; esac
chk 1 "$ok" "--help prints the usage"

# no --engine is a usage error, not a silent nothing
out=$(bash "$script" 2>&1); rc=$?
chk 2 "$rc" "no --engine exits 2"
case "$out" in *"--engine is required"*) ok=1 ;; *) ok=0 ;; esac
chk 1 "$ok" "and says --engine is required"

# a directory that is not the engine checkout is refused before any build step
out=$(bash "$script" --engine "$(dirname "$script")" 2>&1); rc=$?
chk 2 "$rc" "a dir without CMakeLists.txt exits 2"

# off Darwin the smoke fails ARM 1 BY NAME (exit 1): a non-Apple host proves nothing and must not pass
if [ "$(uname -s)" != "Darwin" ]; then
    out=$(bash "$script" --engine "$root" 2>&1); rc=$?
    chk 1 "$rc" "off Darwin it exits 1"
    case "$out" in *"FAIL  arm 1: this is"*) ok=1 ;; *) ok=0 ;; esac
    chk 1 "$ok" "arm 1 fails by name on a non-Darwin host"
    case "$out" in *"refusing to run the remaining arms"*) ok=1 ;; *) ok=0 ;; esac
    chk 1 "$ok" "and refuses the remaining arms instead of running them"
fi

# the macOS compile workflow stays disabled with its reason written down (no Apple runner can start here)
grep -q 'if: \${{ false }}' "$wf" && ok=1 || ok=0
chk 1 "$ok" "metal-compile.yml keeps its if: false disable"
chk 1 "$(grep -c 'DISABLED' "$wf")" "and the header says DISABLED with the reason"
chk 1 "$(grep -c 'macos-14' "$wf")" "and it targets the arm64 macOS runner class"

if [ "$fails" != 0 ]; then echo "metal_smoke: $fails failure(s)"; exit 1; fi
echo "metal_smoke: ok"
