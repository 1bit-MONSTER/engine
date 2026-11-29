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
# tests/box_hold_reentrant_test.sh -- a box-hold call from INSIDE a running ticket, for device(s) that ticket holds, runs
# its command directly instead of queueing behind its own ticket (cl-flm, 2026-11-29: release-check's vulkan row inside
# the board run's ticket waited 600 s and reported "busy"). The proof is structural (an ancestor box-hold has the lock
# file open), never an environment variable: every nested call here runs under `env -i` (what sudo's env_reset leaves).
# Stub jobs, a private BOX_HOLD_DIR, no device:
#   1. split off: a nested gpu, npu and both call inside a gpu ticket runs directly, at once, its rc passed through, and
#      logged; no ticket for it ever enters the queue
#   2. split on: a nested npu call inside a gpu-only ticket is NOT re-entrant (the ticket does not hold the npu): it goes
#      through the queue as an ordinary ticket (here the npu is free, so it is granted); a nested gpu call runs directly
#   3. an unrelated process (not a descendant of the holder) still queues while the ticket runs (rc 4)
#   4. split on: a nested `both` inside a gpu-only ticket (it holds the gpu, not the npu) is refused AT ONCE (rc 4, logged)
#      instead of queueing behind its own holder for ever (review cl-hf)
#   5. only the RECORDED holder counts (review cl-kernel): a process shaped like a box-hold call with the gpu lock file
#      open, that is not the holder the record names, grants nothing - a nested call under it queues (rc 4); and the
#      record is cleared when the ticket ends
set -uo pipefail
BH=${1:?usage: box_hold_reentrant_test.sh <box-hold>}
T=$(mktemp -d) || exit 1
trap 'kill $(jobs -p) 2> /dev/null; rm -rf "${T:?}" 2> /dev/null' EXIT
unset GITHUB_ACTIONS BOX_HOLD_WAIT BOX_HOLD_PRIORITY
export BOX_HOLD_DIR=$T/locks BOX_HOLD_POLL=0.2 BOX_HOLD_FOCUS_GRACE=1 BOX_HOLD_SPLIT_FILE=$T/no-split
mkdir -p "$T/locks"
fail=0; ok() { echo "ok   $*"; }; bad() { echo "FAIL $*"; fail=1; }
# inner <dev> <wait>: a nested box-hold call with the environment wiped (sudo env_reset), timed; prints "<rc> <seconds>"
cat > "$T/inner.sh" <<'IN'
t0=$(date +%s); env -i PATH="$PATH" BOX_HOLD_DIR="$BOX_HOLD_DIR" BOX_HOLD_SPLIT_FILE="$BOX_HOLD_SPLIT_FILE" BOX_HOLD_POLL=0.2 \
    BOX_HOLD_WAIT="$2" BOX_HOLD_WHO="inner-$1-$3" sh "$BH" "$1" sh -c 'ls "$0"/queue | wc -l > "$0"/inq; exit 7' "$BOX_HOLD_DIR" 2> /dev/null
echo "$? $(( $(date +%s) - t0 ))"
IN
inner() { BH=$BH sh "$T/inner.sh" "$@"; }
export -f inner 2> /dev/null; export BH T
for d in gpu npu both; do
    r=$(BOX_HOLD_WHO=outer sh "$BH" gpu sh -c 'BH=$0 sh "$1/inner.sh" '"$d"' 30 off' "$BH" "$T" 2>> "$T/err")
    [ "${r%% *}" = 7 ] && [ "${r##* }" -le 3 ] && [ "$(cat "$T/locks/inq")" = 0 ] &&
        ok "split off: nested $d inside a gpu ticket ran directly (rc 7 passed through, ${r##* } s, no queued ticket)" ||
        bad "split off: nested $d inside a gpu ticket: rc/secs '$r', queued then: $(cat "$T/locks/inq" 2>/dev/null)"
done
grep -q "inside a ticket that already holds" "$T/locks/box-hold.log" && ok "  ... and each was logged" || bad "no log line"
touch "$T/split"; export BOX_HOLD_SPLIT_FILE=$T/split
r=$(BOX_HOLD_WHO=outer sh "$BH" gpu sh -c 'BH=$0 sh "$1/inner.sh" npu 30 on' "$BH" "$T" 2>> "$T/err")
! grep -q "inner-npu-on: inside a ticket that already holds" "$T/locks/box-hold.log" && [ "${r%% *}" = 7 ] &&
    ok "split on: nested npu inside a gpu-only ticket is not re-entrant: it took the free npu as an ordinary ticket (rc 7)" ||
    bad "split on, nested npu: '$r', re-entrant log: $(grep -c 'inner-npu-on: inside' "$T/locks/box-hold.log")"
r=$(BOX_HOLD_WHO=outer sh "$BH" gpu sh -c 'BH=$0 sh "$1/inner.sh" gpu 30 on' "$BH" "$T" 2>> "$T/err")
[ "${r%% *}" = 7 ] && [ "${r##* }" -le 3 ] && ok "split on: nested gpu inside the gpu ticket ran directly (${r##* } s)" || bad "split on, nested gpu: '$r'"
export BOX_HOLD_SPLIT_FILE=$T/no-split; rm -f "$T/split"
BOX_HOLD_WHO=outer sh "$BH" gpu sleep 4 2>> "$T/err" & sleep 1
r=$(inner gpu 2 unrelated)
wait
[ "${r%% *}" = 4 ] && ok "an unrelated process still queues while a ticket runs (rc 4 at its wait)" || bad "unrelated process: '$r' (want rc 4)"
# 4. partial overlap: refused at once
touch "$T/split"; export BOX_HOLD_SPLIT_FILE=$T/split
r=$(BOX_HOLD_WHO=outer sh "$BH" gpu sh -c 'BH=$0 sh "$1/inner.sh" both 30 part' "$BH" "$T" 2>> "$T/err")
[ "${r%% *}" = 4 ] && [ "${r##* }" -le 2 ] && grep -q "inner-both-part: inside a ticket that holds gpu but not npu: refused" "$T/locks/box-hold.log" &&
    ok "split on: nested both inside a gpu-only ticket is refused at once (rc 4, ${r##* } s, logged), not left to wait behind itself" ||
    bad "split on, nested both: '$r' (want rc 4 within 2 s + the refused line)"
export BOX_HOLD_SPLIT_FILE=$T/no-split; rm -f "$T/split"
# 5. only the recorded holder counts: a fake "holder" (box-hold-shaped argv, the gpu lock open, not the record's pid)
printf 'exec 8>"$BOX_HOLD_DIR/box-gpu.lock"; BH=$2 sh "$3/inner.sh" gpu 2 fake\n' > "$T/fake.sh"
BOX_HOLD_WHO=outer sh "$BH" gpu sleep 4 2>> "$T/err" & sleep 1
r=$(sh "$T/fake.sh" gpu "$BH" "$T")    # argv: sh <script> gpu ... = the box-hold shape, and it has the lock file open
wait
[ "${r%% *}" = 4 ] && ! grep -q "inner-gpu-fake: inside a ticket" "$T/locks/box-hold.log" &&
    ok "a box-hold-shaped process with the lock open that is not the recorded holder grants nothing: the nested call queued (rc 4)" ||
    bad "fake holder: '$r' (want rc 4, no re-entry)"
[ -z "$(cat "$T/locks/box-holder-gpu" 2> /dev/null)" ] && ok "the holder record is cleared when the ticket ends" ||
    bad "holder record left: $(cat "$T/locks/box-holder-gpu")"
[ "$fail" = 0 ] && echo "box_hold_reentrant: PASS" || echo "box_hold_reentrant: FAIL"
exit "$fail"
