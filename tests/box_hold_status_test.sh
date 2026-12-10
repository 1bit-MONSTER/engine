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
# tests/box_hold_status_test.sh -- `box-hold status` is `box-hold focus` under the name people reach for, and a bare or
# command-less invocation names the subcommands instead of saying only "no command" (engine#4109):
#   1. `box-hold status` prints exactly what `box-hold focus` prints, and exits 0
#   2. `box-hold` with no arguments prints the usage (status, focus, seed named), exit 2
#   3. `box-hold gpu` with no command prints the same usage, exit 2 (it used to say only "box-hold: no command")
#   4. an unknown device is still rejected as before, and is not swallowed by the usage path
set -uo pipefail
BH=${1:?usage: box_hold_status_test.sh <box-hold>}
T=$(mktemp -d) || exit 1
trap 'rm -rf "${T:?}" 2> /dev/null' EXIT
unset GITHUB_ACTIONS BOX_HOLD_WAIT
export BOX_HOLD_DIR=$T/locks BOX_HOLD_POLL=0.2 BOX_HOLD_FOCUS_GRACE=1 BOX_HOLD_SPLIT_FILE=$T/no-split
mkdir -p "$T/locks"
fail=0; ok() { echo "ok   $*"; }; bad() { echo "FAIL $*"; fail=1; }

# 1. status == focus, byte for byte, exit 0
out_s=$(BOX_HOLD_WHO=status-test sh "$BH" status 2> "$T/e1"); rc_s=$?
out_f=$(BOX_HOLD_WHO=status-test sh "$BH" focus 2> "$T/e2"); rc_f=$?
[ "$rc_s" = 0 ] && [ "$rc_f" = 0 ] || bad "status/focus exit codes: status=$rc_s focus=$rc_f"
if [ "$out_s" = "$out_f" ]; then ok "status prints exactly what focus prints"; else
    bad "status differs from focus"; diff <(printf '%s\n' "$out_f") <(printf '%s\n' "$out_s") | head -6; fi
case "$out_s" in *holder*) ok "status reports the holders";; *) bad "status lacks the holder lines: $(printf '%s' "$out_s" | head -2)";; esac

# 2. no arguments: usage naming the subcommands, exit 2
u0=$(sh "$BH" 2>&1); rc0=$?
[ "$rc0" = 2 ] && ok "bare invocation exits 2" || bad "bare invocation exit $rc0 (want 2)"
case "$u0" in *status*) ok "bare usage names status";; *) bad "bare usage does not name status: $u0";; esac
case "$u0" in *focus*) ok "bare usage names focus";; *) bad "bare usage does not name focus";; esac
case "$u0" in *seed*) ok "bare usage names seed";; *) bad "bare usage does not name seed";; esac

# 3. a device with no command: the same usage, not "no command"
u1=$(sh "$BH" gpu 2>&1); rc1=$?
[ "$rc1" = 2 ] && ok "device with no command exits 2" || bad "device with no command exit $rc1 (want 2)"
case "$u1" in *"no command"*) bad "still says only 'no command': $u1";; esac
[ "$u1" = "$u0" ] && ok "device with no command prints the same usage" || bad "usage differs between bare and device-only"

# 4. an unknown device is still rejected with its own message
u2=$(sh "$BH" bogus sleep 0 2>&1); rc2=$?
[ "$rc2" = 2 ] && ok "unknown device exits 2" || bad "unknown device exit $rc2 (want 2)"
case "$u2" in *"gpu, npu or both"*) ok "unknown device keeps its message";; *) bad "unknown device message changed: $u2";; esac

[ "$fail" = 0 ] && echo "PASS box_hold_status_test" || echo "FAIL box_hold_status_test"
exit "$fail"
