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
# tests/hw_gate_cool_before_ticket_test.sh -- the thermal wait must be paid BEFORE the ticket, not out of the step's
# own budget (engine#4452).
#
# hw_gate run 49161498015 logged "3018 s waiting (heat, memory)" and then killed `ops` at 3084 s with rc=124 -- the
# wait was inside `gpu-step-reap ... timeout`, i.e. out of the step's ticket. The same phase took 234 s on a cool box.
# This pins the order hermetically: a Tctl file held hot for 2 s (lowered by a helper), a stub box-hold that records
# the Tctl it saw when it was called, and `cool()` run the shipped way.
set -u
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
gate=$root/scripts/hw-gate.sh
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
fails=0
chk() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3: want '$1', got '$2'"; fails=$((fails + 1)); fi; }

# the shipped functions, extracted (repo rule)
cool_fn=$(awk '/^cool\(\) \{/,/^\}/' "$gate")
tctl_fn=$(awk '/^tctl\(\) \{/,/^\}/' "$gate")
[ -n "$cool_fn" ] && [ -n "$tctl_fn" ] || { echo "FAIL cannot extract cool()/tctl() from $gate"; exit 1; }

printf '1000\n' > "$tmp/tctl"     # Tctl is MILLIDEGREES: 1000 = 1 C, above HW_GATE_COOL_C=0 so cool() waits

saw=""
box_hold() { saw=$(cat "$tmp/tctl"); }
export HW_GATE_COOL_C=0 HW_GATE_COOL_WAIT=6
TCTL="$tmp/tctl"
eval "$tctl_fn"
eval "$cool_fn"
( sleep 2; printf '0\n' > "$tmp/tctl" ) &        # the box cools after 2 s

tb=$(date +%s)
if [ "${HW_GATE_COOLED:-0}" != 1 ]; then cool; fi   # as gpu() now does: a wait per call, no export
box_hold
te=$(date +%s)
chk 0 "$saw" "the ticket is taken only after Tctl has fallen (cool before the ticket)"
chk 1 "$([ $((te - tb)) -ge 1 ] && echo 1 || echo 0)" "and it did wait for it (>= 1 s)"

# and the child does NOT wait again: HW_GATE_COOLED=1 makes cool() a no-op even with a hot box
printf '9000\n' > "$tmp/tctl"
tb=$(date +%s); HW_GATE_COOLED=1 cool; te=$(date +%s)
chk 1 "$([ $((te - tb)) -le 1 ] && echo 1 || echo 0)" "the --cool child does not wait a second time (HW_GATE_COOLED=1)"

# the order is in the shipped text as well: cool() is called before hold_for inside gpu()
cool_line=$(grep -n 'if \[ "${HW_GATE_COOLED:-0}" != 1 \]; then cool; fi' "$gate" | head -1 | cut -d: -f1)
hold_line=$(grep -n 'hold_for "${HW_GATE_STEP_EST_S:-600}"' "$gate" | head -1 | cut -d: -f1)
chk 1 "$([ -n "$cool_line" ] && [ -n "$hold_line" ] && [ "$cool_line" -lt "$hold_line" ] && echo 1 || echo 0)" \
    "cool() is called before hold_for() in the shipped script ($cool_line < $hold_line)"

# and the flag is a COMMAND PREFIX for the child only: an export made steps 2..n skip the wait (review on #4478)
chk 0 "$(grep -c 'export HW_GATE_COOLED' "$gate")" "HW_GATE_COOLED is never exported into the gate's own shell"
chk 1 "$(grep -c 'HW_GATE_COOLED=1 "${ticket\[@\]}" "$0" --cool' "$gate")" \
    "the child gets HW_GATE_COOLED=1 as a prefix on its own command line"

# a command prefix does not leak: after the child ran with HW_GATE_COOLED=1, the parent still has it unset, so the
# NEXT gpu() call waits again (three-call measurement in the #4478 review: steps 2 and 3 at 90 C, 0 s)
HW_GATE_COOLED=1 true
chk "" "${HW_GATE_COOLED:-}" "a command prefix leaves the parent unset, so the next gpu() waits again"

if [ "$fails" != 0 ]; then echo "hw_gate_cool_before_ticket: $fails failure(s)"; exit 1; fi
echo "hw_gate_cool_before_ticket: ok"
