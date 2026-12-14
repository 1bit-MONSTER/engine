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
# tests/hw_gate_foreign_hrx_test.sh -- the gate's pre-flight scan for an HRX0 user its ticket cannot exclude:
#   1. a plain process is not reported, `--device HRX0` and `--device=HRX0` both are
#   2. warn (the default) names every one of them and still returns 0 - a foreign user is a warning, not a verdict
#   3. fail returns 1 (the caller turns that into the gate's INCOMPLETE exit 2) and says so in an ::error::
#   4. an empty box says nothing at all
#   5. wait does not sleep when there is nothing to wait for, and HW_GATE_PROC makes the whole thing hermetic
#
# Why it exists (BACKLOG 12-14, st-bpw): the co-operative ticket only excludes jobs that also take it, so a lane's own
# `llama-server --device HRX0` kept the GPU while a gate run was judged by it, and the run reported `rc 124` in two rows
# fifty minutes later. A clean-window A/B then showed the pin was fine.
set -uo pipefail
root=${1:-.}
script="$root/scripts/hw-gate.sh"
fails=0
chk() {  # want got what
    if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3: want '$1', got '$2'"; fails=$((fails + 1)); fi
}
has() {  # the extracted functions do not use it, but keep the shape honest if they ever do
    return 1
}

scan_fn=$(awk '/^foreign_hrx0\(\)/,/^}/' "$script")
pre_fn=$(awk '/^foreign_hrx0_preflight\(\)/,/^}/' "$script")
if [ -z "$scan_fn" ] || [ -z "$pre_fn" ]; then
    echo "FAIL cannot extract foreign_hrx0/foreign_hrx0_preflight from $script -- update the extraction" >&2
    exit 1
fi
eval "$scan_fn"
eval "$pre_fn"

T=$(mktemp -d) || exit 1
trap 'rm -rf "${T:?}"' EXIT
proc=$T/proc
mkdir -p "$proc"

# A fake /proc: 400 is an ordinary process, 401 and 402 are servers on HRX0 in both spellings, 403 has no cmdline.
mkdir -p "$proc/400" "$proc/401" "$proc/402" "$proc/403"
printf 'sleep\0 60\0' > "$proc/400/cmdline"
printf 'llama-server\0-m\0/m.gguf\0--device\0HRX0\0-ngl\0 99\0' > "$proc/401/cmdline"
printf 'server\0--device=HRX0\0--port\0 8080\0' > "$proc/402/cmdline"
printf '' > "$proc/403/cmdline"
export HW_GATE_PROC=$proc

notes=""
note() { notes="$notes$*|"; }

got=$(foreign_hrx0 | cut -f1 | sort | tr '\n' ' ')
chk "401 402 " "$got" "only the two HRX0 processes are reported, in either spelling"

notes=""
HW_GATE_FOREIGN_HRX=warn foreign_hrx0_preflight
chk 0 "$?" "warn proceeds (a foreign user is not this gate's verdict)"
chk 2 "$(printf '%s' "$notes" | tr '|' '\n' | grep -c '::warning::hw-gate: a foreign process is on HRX0')" "warn names each of them"
chk 2 "$(printf '%s' "$notes" | tr '|' '\n' | grep -cE '401|402')" "the warning carries the pid and the cmdline"
chk 0 "$(printf '%s' "$notes" | tr '|' '\n' | grep -c ' did not answer \|nothing is listening')" "it does not reuse the coder messages"

notes=""
HW_GATE_FOREIGN_HRX=fail foreign_hrx0_preflight
chk 1 "$?" "fail refuses the box"
chk 1 "$(printf '%s' "$notes" | tr '|' '\n' | grep -c '::error::hw-gate: refusing to judge the box')" "and says why in an ::error::"

notes=""
rm -rf "$proc"/*/cmdline
HW_GATE_FOREIGN_HRX=warn foreign_hrx0_preflight
chk 0 "$?" "an empty box returns 0"
chk "" "$notes" "and says nothing"

# wait with nothing to wait for must not sleep: the loop is only entered when a holder was found.
start=$(date +%s)
HW_GATE_FOREIGN_HRX=wait HW_GATE_FOREIGN_HRX_WAIT=600 foreign_hrx0_preflight
chk 0 "$?" "wait returns 0 on an empty box"
chk 1 "$([ $(( $(date +%s) - start )) -lt 5 ] && echo 1 || echo 0)" "and does not sit out the wait"

# ... and with a holder plus a zero-length budget it warns and returns without entering the loop either.
mkdir -p "$proc/404"; printf 'llama-server\0--device\0HRX0\0' > "$proc/404/cmdline"
notes=""
HW_GATE_FOREIGN_HRX=wait HW_GATE_FOREIGN_HRX_WAIT=0 foreign_hrx0_preflight
chk 0 "$?" "wait with a zero budget still proceeds"
chk 1 "$(printf '%s' "$notes" | tr '|' '\n' | grep -c '404')" "and still names the holder"

# The scan's redirect must be stderr-first: the pid can exit between the read test and the open, and a `<` failure
# reports to the stderr that is installed at that moment (engine#4467). Asserting the extracted line catches a reorder,
# which is the whole fix - a fake tree cannot stage the race itself.
case "$(printf '%s\n' "$scan_fn" | grep -F 'mapfile' )" in
    *'2> /dev/null < "$d/cmdline"'*) chk 1 1 "the scan's redirect is stderr-first, so a vanished entry cannot print" ;;
    *) chk 1 0 "the scan's redirect is stderr-first, so a vanished entry cannot print" ;;
esac
chk "" "$( { mapfile -t _a 2> /dev/null < /nonexistent; } 2>&1 )" "and stderr-first is what silences a failed redirect"

if [ "$fails" -ne 0 ]; then echo "hw_gate_foreign_hrx: FAIL ($fails)"; exit 1; fi
echo "hw_gate_foreign_hrx: PASS"
