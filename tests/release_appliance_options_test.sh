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
# release_appliance_options_test.sh -- the options the APPLIANCE build sets by hand, checked against CMakeLists.
#
# ONE-BINARY-WHOLE-BOX P0 (BACKLOG, st-bpw 12-12, the "release" blocker): `ONEBIT_HRX` and `ONEBIT_NPU` are default-OFF
# because they need TheRock/HRX submodules and the private NPU runtime -- a plain `cmake` must not break -- so the
# release turns them on by hand in `scripts/weekly.sh`. That makes the appliance's feature set depend on four characters
# in a shell script nobody reads: drop `-DONEBIT_NPU=ON` in a refactor and the weekly build still succeeds, still ships,
# and the box simply has no NPU. `ONEBIT_HRX` is the same shape (no HRX server, no `--device hrx`).
#
# So this row asserts BOTH directions, which is the only interesting part:
#   1. every option `weekly.sh` passes is a real option in CMakeLists.txt (a renamed option would be accepted by cmake
#      as a cache entry and then ignored -- a silent no-op, which is how a release loses a backend);
#   2. the appliance's hand-set options are still there (the ones the release cannot do without).
# A third direction -- "the option is default-OFF in CMakeLists" -- is checked for the two that must stay that way.
#
# Pure text: no cmake, no build, no network. Runs anywhere, including in CI.
set -uo pipefail
# $1 overrides the tree under test (the arms below use it: a row that only ever reads the real tree cannot show that it
# would have caught anything).
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
weekly="$root/scripts/weekly.sh"
cml="$root/CMakeLists.txt"
fail=0
ok()  { printf 'ok   %s\n' "$1"; }
bad() { printf 'FAIL %s\n' "$1"; fail=1; }

[ -f "$weekly" ] || { echo "release_appliance_options: FAIL no scripts/weekly.sh"; exit 1; }
[ -f "$cml" ]    || { echo "release_appliance_options: FAIL no CMakeLists.txt"; exit 1; }

# The appliance's cmake invocation: from `cmake -S "$SRC" -B "$BUILD"` to the closing `> "$LOGS/configure.log"`.
inv=$(mktemp); trap 'rm -f "$inv"' EXIT
awk '/cmake -S "\$SRC" -B "\$BUILD"/{p=1} p{print} p && /configure\.log/{exit}' "$weekly" > "$inv"

if [ ! -s "$inv" ]; then
    bad "could not find the appliance cmake invocation in scripts/weekly.sh"
    echo "release_appliance_options: FAIL"; exit 1
fi
ok "found the appliance cmake invocation ($(wc -l < "$inv") lines)"

# 1. Every -DONEBIT_* the release passes is an option CMakeLists declares. cmake accepts an unknown -DVAR silently.
while read -r opt; do
    [ -n "$opt" ] || continue
    if grep -qE "^[[:space:]]*(option|set)\($opt([[:space:]\)])" "$cml"; then
        ok "-D$opt is a declared option"
    else
        bad "-D$opt is passed by the appliance but CMakeLists.txt declares no such option (a silent no-op: cmake makes a cache entry and nothing reads it)"
    fi
done < <(grep -oE '\-DONEBIT_[A-Z0-9_]+' "$inv" | sed 's/^-D//' | sort -u)

# 2. The hand-set options the release cannot do without. Each is default-OFF in CMakeLists on purpose (a plain cmake
#    must work without TheRock/HRX submodules or the private NPU runtime), so the release is the only thing that sets it.
for opt in ONEBIT_HRX ONEBIT_NPU ONEBIT_NPU_RUNTIME ONEBIT_NPU_RT_DIR ONEBIT_PYXRT ONEBIT_GPU_PRIVATE; do
    if grep -qE "\-D$opt=" "$inv"; then
        ok "the appliance still sets -D$opt"
    else
        bad "the appliance no longer sets -D$opt: the weekly build would ship without that route and still pass"
    fi
done

# 3. The two that must stay default-OFF, or a plain `cmake -S . -B build` breaks for everyone without the toolchains.
for opt in ONEBIT_HRX ONEBIT_NPU; do
    if grep -qE "^[[:space:]]*option\($opt .*[[:space:]]OFF\)[[:space:]]*$" "$cml"; then
        ok "$opt is still default-OFF (the appliance turns it on; a plain cmake must not need TheRock or the NPU runtime)"
    else
        bad "$opt is no longer default-OFF with an OFF default in CMakeLists.txt: check that a plain cmake still configures on a box without TheRock/HRX/the NPU runtime"
    fi
done

if [ "$fail" = 0 ]; then echo "release_appliance_options: ok"; else echo "release_appliance_options: FAIL"; fi
exit "$fail"
