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
# tests/box_hold_held_env_test.sh -- box-hold tells its job which devices it holds (BOX_HOLD_HELD), so a step of the job
# that would take a ticket for a device it already has can run directly (cl-flm, 2026-11-29: release-check's vulkan row
# inside a box-hold both ticket waited its 10 min behind that same ticket and reported the GPU "busy"). Stub jobs, a
# private BOX_HOLD_DIR, no device:
#   1. split off, every ticket takes both locks, so its job sees "gpu npu"; split on, a gpu / npu / both ticket sees
#      "gpu" / "npu" / "gpu npu" (what it actually holds)
#   2. the problem the variable exists for: a nested `box-hold gpu` inside a gpu ticket waits behind it (rc 4 at its
#      BOX_HOLD_WAIT), so a caller has to use BOX_HOLD_HELD instead of nesting
set -uo pipefail
BH=${1:?usage: box_hold_held_env_test.sh <box-hold>}
T=$(mktemp -d) || exit 1
trap 'kill $(jobs -p) 2> /dev/null; rm -rf "${T:?}" 2> /dev/null' EXIT
unset GITHUB_ACTIONS BOX_HOLD_WAIT BOX_HOLD_PRIORITY BOX_HOLD_HELD
export BOX_HOLD_DIR=$T/locks BOX_HOLD_POLL=0.2 BOX_HOLD_FOCUS_GRACE=1 BOX_HOLD_SPLIT_FILE=$T/no-split
mkdir -p "$T/locks"
fail=0; ok() { echo "ok   $*"; }; bad() { echo "FAIL $*"; fail=1; }
for split in off on; do
    if [ $split = on ]; then touch "$T/split"; export BOX_HOLD_SPLIT_FILE=$T/split; else export BOX_HOLD_SPLIT_FILE=$T/no-split; fi
    for dev in gpu npu both; do
        got=$(BOX_HOLD_WHO=cl-a sh "$BH" "$dev" sh -c 'printf "%s" "${BOX_HOLD_HELD-unset}"' 2>> "$T/err")
        if [ $split = off ] || [ $dev = both ]; then want="gpu npu"; else want=$dev; fi
        [ "$got" = "$want" ] && ok "split $split: a $dev ticket's job sees BOX_HOLD_HELD=\"$want\"" ||
            bad "split $split, $dev ticket: BOX_HOLD_HELD=\"$got\", want \"$want\""
    done
done
export BOX_HOLD_SPLIT_FILE=$T/no-split
# 2. nesting stalls: an inner gpu ticket inside a held gpu ticket cannot get the lock until the outer one ends
rc=$(BOX_HOLD_WHO=cl-a sh "$BH" gpu sh -c 'BOX_HOLD_WAIT=2 BOX_HOLD_WHO=cl-a-inner sh "$0" gpu true 2> /dev/null; echo $?' "$BH" 2>> "$T/err")
[ "$rc" = 4 ] && ok "a nested gpu ticket inside a gpu ticket times out (rc 4): callers must check BOX_HOLD_HELD instead" ||
    bad "nested ticket rc $rc (want 4: it waited behind its own ticket)"
[ "$fail" = 0 ] && echo "box_hold_held_env: PASS" || echo "box_hold_held_env: FAIL"
exit "$fail"
