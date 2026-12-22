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
# tests/box_hold_lanes_test.sh -- box-hold v6 LANE RUNS (owner 2026-11-28: "give the box to ONE lane until its job is
# done"), one arm per rule, with stub jobs on a private BOX_HOLD_DIR (no device):
#   1. the FOCUS lane (oldest waiting lane ticket) runs its tickets back to back, before a lane queued in between
#   2. the focus lane has no queued cap; the others keep 2 (a lane whose ticket RUNS keeps the focus meanwhile)
#   3. the focus lane keeps the focus when it re-submits within the grace (a lane chaining steps is not cut off)
#   4. the focus passes to the next lane when the focus lane has nothing queued for the grace
#   5. after the budget the focus passes and the lane goes to the back (its tickets keep their order)
#   6. CI tickets run between the focus lane's tickets (alternating), never during one
#   7. `box-hold focus` prints the focus lane, its remaining tickets, the lane order after it and the holder
#   8. the focus goes by AGE (queue number), not by ticket name: a younger 0-b- ticket of the old board class must not
#      take it from an older 1- lane ticket (measured at the v6 install, 2026-11-28 04:32Z)
#   9. a lane whose queued tickets all have OLDER-copy waiters (no box-hold-v6 marker) is idle to v6: the next lane runs
#      (2026-11-28 05:10Z: such a focus lane left the box idle 36 min)
#  10. a holder SIGKILLed during its command does not pin the focus: the next lane runs after the grace (review cl-flm)
#  11. a leftover the command forked (it inherited the lock descriptors) is reaped at the end, the deadline's or a normal
#      one (2026-11-28 21:03Z: a normal end only logged one, and it pinned the box for 28 min)
#  12. a holder killed mid-ticket: the next waiter sees no holder alive but the lock held, reaps the leftovers and runs
#  13. a LIVE holder's daemon is never a waiter's to reap (it may be serving the holder's job); the holder's end reaps it
#  14. split devices: an NPU ticket's end reaps only NPU-lock leftovers, so the GPU ticket's live daemon survives it
#  15. a leftover that is (under) a system service (a pidfile names it) is not killed: one loud SERVICE line instead
#  16. a leftover KILL cannot end (a D-state process; stubbed) is KILLed once, then ONE loud STUCK line, not retried
set -uo pipefail
BH=${1:?usage: box_hold_lanes_test.sh <box-hold>}
T=$(mktemp -d) || exit 1
trap 'kill $(jobs -p) 2> /dev/null; rm -rf "${T:?}"' EXIT
unset GITHUB_ACTIONS BOX_HOLD_WAIT
export BOX_HOLD_DIR=$T/locks BOX_HOLD_POLL=0.2 BOX_HOLD_FOCUS_GRACE=1 BOX_HOLD_SPLIT_FILE=$T/no-split   # v7: switch off
fail=0; ok() { echo "ok   $*"; }; bad() { echo "FAIL $*"; fail=1; }
job() { printf 'if [ -e %q/busy ]; then echo overlap >> %q/overlap; fi; touch %q/busy; echo %s >> %q/order; date +%%s.%%N > %q/start.%s; sleep %s; date +%%s.%%N > %q/end.%s; rm -f %q/busy\n' "$T" "$T" "$T" "$1" "$T" "$T" "$1" "$2" "$T" "$1" "$T"; }
cp "$(command -v bash)" "$T/Runner.Worker"
ci() { GITHUB_ACTIONS=true BOX_HOLD_PRIORITY=ci "$T/Runner.Worker" -c 'sh "$0" "$@"; exit $?' "$BH" "$@"; }
reset() { : > "$T/order"; rm -f "$T/overlap"; mkdir -p "$T/locks"; for f in box-focus box-running box-focus-done box-last; do : > "$T/locks/$f"; done; rm -rf "${T:?}/locks/box-ages" 2> /dev/null; }
L() { BOX_HOLD_WHO="$1" sh "$BH" gpu sh -c "$(job "$2" "${3:-0.2}")" 2>> "$T/err"; }   # <label> <tag> [secs]
order() { tr '\n' ' ' < "$T/order"; }
# ---- NO assertion below may be timed by a fixed sleep (2026-12-01: arm 7 failed at 11:09Z on the busy self-hosted
# runner -- the box shares the machine with live GPU lanes -- and it blocked two innocent PRs). "submit, sleep 0.2, read
# the queue" is a bet on the runner's timing, not a setup: under load the tickets are not there yet when the assertion
# reads them. Two idioms, both already accepted here (arm 5 was the first, after #3608, #3611 and #3633):
#   * poll for the QUEUE STATE the assertion needs (waitq/waitci), bounded, and fail as SETUP -- a slow box, not a
#     scheduling result -- when it never arrives, instead of a misleading assertion failure;
#   * hold the ticket that must still be RUNNING on a GATE FILE (held/ciheld), so its end is this script's decision
#     rather than a race against a 2 s command.
# A `sleep` that stays is a duration inside a ticket's own command or a bounded observation window, never a wait for
# the scheduler; each one says why on its line.
queued() { [ "$(cat "$T"/locks/queue/* 2> /dev/null | grep -c "^$1 ")" -ge "$2" ]; }   # <lane> <n> lane tickets queued
waitq() { for _i in $(seq 1 "${3:-200}"); do queued "$1" "$2" && return 0; sleep 0.05; done; queued "$1" "$2"; }   # 10 s
qci() { [ "$(ls "$T"/locks/queue/0-* 2> /dev/null | wc -l)" -ge "$1" ]; }   # CI tickets are named 0-<n>
waitci() { for _i in $(seq 1 "${2:-200}"); do qci "$1" && return 0; sleep 0.05; done; qci "$1"; }
started() { for _i in $(seq 1 "${2:-200}"); do grep -qx "$1" "$T/order" 2> /dev/null && return 0; sleep 0.05; done; grep -qx "$1" "$T/order" 2> /dev/null; }   # its job wrote its first line: it runs
# a ticket that stays RUNNING until the gate file exists (capped at 60 s, so a broken arm cannot hang CI)
held() { BOX_HOLD_WHO="$1" sh "$BH" gpu sh -c "echo $2 >> $T/order; i=0; while [ ! -e $3 ] && [ \$i -lt 1200 ]; do sleep 0.05; i=\$((i + 1)); done" 2>> "$T/err"; }
ciheld() { ci gpu sh -c "echo $1 >> $T/order; i=0; while [ ! -e $2 ] && [ \$i -lt 1200 ]; do sleep 0.05; i=\$((i + 1)); done" 2>> "$T/err"; }
lockfree() { flock -n "$T/locks/box-$1.lock" true 2> /dev/null; }   # <gpu|npu>: the device's lock is not held

# 1. focus runs back to back
reset; rm -f "$T/go1"; _s=1
held cl-h H "$T/go1" & started H || _s=0                        # H holds the box; its end is the gate, not a 1.5 s bet
L cl-a A1 & waitq cl-a 1 || _s=0                                 # each ticket queued before the next is submitted:
L cl-b B1 & waitq cl-b 1 || _s=0                                 # submitted together they race for their numbers
L cl-a A2 & waitq cl-a 2 || _s=0
[ "$_s" = 1 ] || bad "back-to-back SETUP: A1, B1 and A2 were not all queued behind H within 10 s each (a slow box, not a scheduling result)"
touch "$T/go1"; wait
if [ "$_s" = 1 ]; then
[ "$(order)" = "H A1 A2 B1 " ] && ok "the focus lane runs back to back: H A1 A2 B1 (A2, queued after B1, runs first)" || bad "focus run: $(order)"
[ ! -e "$T/overlap" ] && ok "  ... never two jobs at once" || bad "overlap"
fi

# 2. no cap for the focus lane, cap 2 for the others
reset; rm -f "$T/go2"; _s=1
held cl-a A0 "$T/go2" & started A0 || _s=0                       # cl-a has the focus (its ticket runs)
for i in 1 2 3 4 5; do L cl-a "A$i" & waitq cl-a "$i" || _s=0; done   # the focus lane queues its whole job
L cl-b B1 & waitq cl-b 1 || _s=0; L cl-b B2 & waitq cl-b 2 || _s=0
[ "$_s" = 1 ] || bad "lane-cap SETUP: A0 running with A1..A5 and B1, B2 queued was not reached within 10 s each (a slow box, not a scheduling result)"
if [ "$_s" = 1 ]; then
BOX_HOLD_WHO=cl-b sh "$BH" gpu true 2> "$T/e2"; rc=$?
[ "$rc" = 4 ] && grep -q "lane cap: 2 queued for cl-b" "$T/e2" && ok "another lane keeps the cap of 2 (3rd refused)" || bad "cap for others: rc $rc [$(cat "$T/e2")]"
grep -q "lane cap.*cl-a" "$T/err" 2> /dev/null && bad "the focus lane was capped" || ok "the focus lane queued 5 more tickets, none refused"
fi
touch "$T/go2"; wait
if [ "$_s" = 1 ]; then
[ "$(order)" = "A0 A1 A2 A3 A4 A5 B1 B2 " ] && ok "  ... and runs them all before the next lane" || bad "focus job: $(order)"
fi

# 3. grace keeps the focus
reset; export BOX_HOLD_FOCUS_GRACE=3; rm -f "$T/go3"; _s=1
held cl-a A1 "$T/go3" & pa=$!; started A1 || _s=0                # A1 runs while B queues
L cl-b B1 & waitq cl-b 1 || _s=0                                 # B waits behind A1, as the arm needs
[ "$_s" = 1 ] || bad "grace SETUP: A1 running and B1 queued was not reached within 10 s each (a slow box, not a scheduling result)"
touch "$T/go3"; wait "$pa"                                       # A1 ends: the grace starts here, not on a clock
L cl-a A2 &                                                      # A re-submits inside the grace (3 s)
wait
if [ "$_s" = 1 ]; then
[ "$(order)" = "A1 A2 B1 " ] && ok "a re-submission within the grace keeps the focus (A1 A2 B1)" || bad "grace: $(order)"
fi
export BOX_HOLD_FOCUS_GRACE=1

# 4. the focus passes after the grace
reset; _s=1
L cl-a A1 0.3 & started A1 || _s=0                               # A1 runs (and has the focus) before B queues
[ "$_s" = 1 ] || bad "pass-on-idle SETUP: A1 never started within 10 s (a slow box, not a scheduling result)"
L cl-b B1 & wait
if [ "$_s" = 1 ]; then
# Time the event itself: the gap from A1's job END stamp to B1's job START stamp, not the whole arm (A1's
# box-hold startup and the `started` poll up to 10 s on a loaded box belong to neither). B1 must start within
# grace (1 s) + slack (5 s; the 2-3 s these runs show); a hand-over that waits 10x the grace (~10 s) still fails.
_a1e=$(cat "$T/end.A1" 2> /dev/null || echo 0); _b1s=$(cat "$T/start.B1" 2> /dev/null || echo 0)
gap=$(awk -v a="$_a1e" -v b="$_b1s" 'BEGIN { printf "%.2f", b - a }')
if [ "$(order)" = "A1 B1 " ] && awk -v g="$gap" 'BEGIN { exit !(g >= 0 && g <= 6.0) }'; then
    ok "with nothing queued for the grace, the focus passes after the grace (A1 B1, gap ${gap}s <= 1s grace + 5s slack)"
else
    bad "pass on idle: $(order) gap ${gap}s (want A1 B1 and gap <= 6 s: 1 s grace + 5 s slack)"
fi
grep -q "focus: cl-a has had nothing queued" "$T/locks/box-hold.log" && ok "  ... and the hand-over is logged" || bad "no hand-over line"
fi

# 5. the budget, with no wall-clock race (flaky under CI load twice: #3608, #3611, then #3633's build): A1 waits on a gate
#    file; once A2, A3 and B1 are all queued, the focus record is written (under its lock) as already past the budget while
#    A1 still runs (the budget is not enforced during a focus-lane ticket); then the gate opens. When A1 ends the focus
#    must pass: cl-b runs, then cl-a again, its tickets in their own order.
reset; export BOX_HOLD_FOCUS_BUDGET=600; rm -f "$T/go"
held cl-a A1 "$T/go" & started A1 || bad "budget arm SETUP: A1 never started within 10 s (a slow box, not a scheduling result)"   # A1 runs: cl-a has the focus
# submitted ONE AT A TIME, each queued before the next (concurrent submissions race for their numbers: A3 before A2)
_q=1
L cl-a A2 & waitq cl-a 1 || _q=0
L cl-a A3 & waitq cl-a 2 || _q=0
L cl-b B1 & waitq cl-b 1 || _q=0
[ "$_q" = 1 ] || bad "budget arm SETUP: A2, A3, B1 not all queued within 10 s each (a slow box, not a scheduling result)"
_now=$(date +%s); flock "$T/locks/box-focus.lock" sh -c "echo 'cl-a $((_now - 1000)) $_now' > '$T/locks/box-focus'"   # budget used
touch "$T/go"; wait
o=$(order); a2=${o%%A2*}; a3=${o%%A3*}
[ "${o%% *}" = A1 ] && [ "$(echo "$o" | awk '{ print $2 }')" = B1 ] && [ ${#a2} -lt ${#a3} ] \
  && ok "after its budget the focus lane goes to the back: $o (B1 before cl-a's next tickets; A2, A3 keep their order)" || bad "budget: $o"
grep -q "focus: cl-a used its 600s budget" "$T/locks/box-hold.log" && ok "  ... logged" || bad "no budget line"
unset BOX_HOLD_FOCUS_BUDGET

# 6. CI between the focus lane's tickets
reset; rm -f "$T/go6"; _s=1
ciheld C0 "$T/go6" & started C0 || _s=0                          # C0 (CI) holds the box until the gate
L cl-a A1 & waitq cl-a 1 || _s=0
L cl-a A2 & waitq cl-a 2 || _s=0
L cl-a A3 & waitq cl-a 3 || _s=0
ci gpu sh -c "$(job C1 0.2)" & waitci 1 || _s=0
ci gpu sh -c "$(job C2 0.2)" & waitci 2 || _s=0
[ "$_s" = 1 ] || bad "CI-interleave SETUP: A1..A3 and C1, C2 were not all queued behind C0 within 10 s each (a slow box, not a scheduling result)"
touch "$T/go6"; wait
if [ "$_s" = 1 ]; then
[ "$(order)" = "C0 A1 C1 A2 C2 A3 " ] && ok "CI runs between the focus lane's tickets: C0 A1 C1 A2 C2 A3" || bad "CI interleave: $(order)"
[ ! -e "$T/overlap" ] && ok "  ... never during one" || bad "overlap"
fi

# 7. box-hold focus: the focus lane, its remaining tickets, then the lane order and the holder. The running ticket and
#    the three queued ones are the setup, so they are POLLED for, not slept for (11:09Z: on the busy runner the fixed
#    sleeps left cl-b's ticket unsent, and the arm failed as a display regression -- "focus print" -- when nothing was wrong).
reset; rm -f "$T/go7"; _s=1
held cl-a A0 "$T/go7" & started A0 || _s=0                        # cl-a has the focus, its ticket running
L cl-a A1 & waitq cl-a 1 || _s=0
L cl-a A2 & waitq cl-a 2 || _s=0
L cl-b B1 & waitq cl-b 1 || _s=0
[ "$_s" = 1 ] || bad "focus print SETUP: cl-a running with 2 more queued and cl-b with 1 was not reached within 10 s each (a slow box, not a scheduling result)"
if [ "$_s" = 1 ]; then
out=$(sh "$BH" focus)
echo "$out" | grep -q "^focus: cl-a" && echo "$out" | grep -q "^remaining for cl-a:" && [ "$(echo "$out" | grep -c '^  1-')" = 2 ] \
  && echo "$out" | grep -q "1\. cl-b (1 queued)" && ok "box-hold focus: the focus lane, its 2 remaining tickets, then cl-b" || bad "focus print: $out"
echo "$out" | grep -q "^holder gpu: cl-a " && ok "  ... and who holds the box now (cl-a's running ticket)" || bad "no holder line: $out"
fi
touch "$T/go7"; wait

# 8. focus by age, not by name
reset; mkdir -p "$T/locks/queue"
sleep 60 & p1=$!; s1=$(sed 's/.*) //' "/proc/$p1/stat" | cut -d' ' -f20)
sleep 60 & p2=$!; s2=$(sed 's/.*) //' "/proc/$p2/stat" | cut -d' ' -f20)
printf 'cl-a %s x\nbox-hold-v3\nbox-hold-v6\n' "$(date -u +%FT%TZ)" > "$T/locks/queue/1-$(printf '%012d' 5).$p1.$s1"     # older
printf 'cl-lb-q %s y\nbox-hold-v3\n' "$(date -u +%FT%TZ)" > "$T/locks/queue/0-b-$(printf '%012d' 9).$p2.$s2"           # younger, old board name
out=$(sh "$BH" focus)
echo "$out" | grep -q "^focus: cl-a" && ok "the focus goes to the OLDEST lane ticket's lane (cl-a #5), not to a younger 0-b- name (cl-lb #9)" || bad "focus by name: $out"
kill "$p1" "$p2" 2> /dev/null; wait "$p1" "$p2" 2> /dev/null

# 9. old-copy-only lane: skipped, not a stall
reset; mkdir -p "$T/locks/queue"
sleep 60 & p1=$!; s1=$(sed 's/.*) //' "/proc/$p1/stat" | cut -d' ' -f20)
printf 'cl-old %s x\nbox-hold-v3\n' "$(date -u +%FT%TZ)" > "$T/locks/queue/1-$(printf '%012d' 1).$p1.$s1"   # older copy's waiter: never starts on v6's word
s=$(date +%s); timeout 10 env BOX_HOLD_WHO=cl-b sh "$BH" gpu sh -c "$(job B1 0.2)"; rc=$?; d=$(( $(date +%s) - s ))
[ "$rc" = 0 ] && [ "$(order)" = "B1 " ] && [ "$d" -le 3 ] && ok "a lane with only older-copy waiters is skipped: B1 ran in ${d}s (no stall)" || bad "old-copy focus stall: rc $rc $(order) ${d}s"
out=$(sh "$BH" focus)   # captured: under pipefail, grep -q would SIGPIPE the writer
echo "$out" | grep -q "^older-copy waiters (skipped by v6.*: 1$" && ok "  ... and box-hold focus counts it" || bad "old-copy count: $out"
kill "$p1" 2> /dev/null; wait "$p1" 2> /dev/null

# 10. SIGKILLed holder
reset; _s=1
BOX_HOLD_WHO=cl-aaa sh "$BH" both sh -c 'sleep 2' & pk=$!
for _i in $(seq 1 200); do lockfree gpu || break; sleep 0.05; done; lockfree gpu && _s=0   # the holder must HOLD before the kill
[ "$_s" = 1 ] || bad "SIGKILL-holder SETUP: cl-aaa did not take the lock within 10 s (a slow box, not a scheduling result)"
kill -9 "$pk"; wait "$pk" 2> /dev/null
for _i in $(seq 1 200); do lockfree gpu && break; sleep 0.05; done   # its command (sleep 2) ends on its own: poll for the lock, don't bet on 2 s
s=$(date +%s); timeout 10 env BOX_HOLD_WHO=cl-bbb sh "$BH" both sh -c "$(job B-RAN 0.1)"; rc=$?; d=$(( $(date +%s) - s ))
if [ "$_s" = 1 ]; then
[ "$rc" = 0 ] && [ "$(order)" = "B-RAN " ] && ok "a SIGKILLed holder does not pin the focus: the next lane ran (${d}s)" || bad "stale running: rc $rc $(order) [$(cat "$T/locks/box-running")]"
fi

# a killed orphan is a zombie until init reaps it, and kill -0 succeeds on a zombie: give init a moment (slow under load)
gone() { for _g in $(seq 1 20); do kill -0 "$1" 2> /dev/null || return 0; sleep 0.1; done; return 1; }
# 11. leftovers
reset; : > "$T/locks/box-hold.log"; _s=1
s=$(date +%s); BOX_HOLD_LANE_MAX_S=1 BOX_HOLD_REAP_GRACE_S=1 BOX_HOLD_WHO=cl-fork sh "$BH" gpu sh -c 'setsid sleep 30 & sleep 30' & pf=$!   # setsid: out of timeout's process group, as a daemonizing server is
for _i in $(seq 1 200); do lockfree gpu || break; sleep 0.05; done; lockfree gpu && _s=0   # the holder runs before the waiter queues behind it
[ "$_s" = 1 ] || bad "leftover SETUP: cl-fork did not take the lock within 10 s (a slow box, not a scheduling result)"
timeout 20 env BOX_HOLD_WHO=cl-next sh "$BH" gpu sh -c "$(job N 0.1)" & pn=$!   # a waiter meanwhile: its sleep holds the fds too
wait "$pf"; rc=$?; wait "$pn"; rc2=$?; d=$(( $(date +%s) - s ))
if [ "$_s" = 1 ]; then
[ "$rc" = 124 ] && [ "$rc2" = 0 ] && [ "$d" -le 12 ] && grep -q "cl-fork: ended: 1 leftover" "$T/locks/box-hold.log" \
  && ok "at the deadline only the forked leftover is reaped (not the waiter's children): the next ticket ran (${d}s), logged" || bad "deadline reap: rc $rc/$rc2 ${d}s [$(tail -2 "$T/locks/box-hold.log")]"
fi
reset; : > "$T/locks/box-hold.log"
BOX_HOLD_REAP_GRACE_S=1 BOX_HOLD_WHO=cl-bg sh "$BH" gpu sh -c 'setsid sleep 30 & echo $! > '"$T"'/bg.pid; sleep 0.2; exit 0'; rc=$?
bp=$(cat "$T/bg.pid" 2> /dev/null)
grep -q "cl-bg: ended: 1 leftover" "$T/locks/box-hold.log" && [ -n "$bp" ] && gone "$bp" \
  && ok "a leftover at a NORMAL end is killed too (2026-11-28 21:03Z: one logged and left running pinned the box)" || bad "normal-end leftover: rc $rc, pid $bp alive? [$(cat "$T/locks/box-hold.log")]"

# 12. a holder killed mid-ticket (no end reap): the next waiter finds no holder alive but the lock held, and reaps
reset; : > "$T/locks/box-hold.log"; rm -f "$T/job.pid" "$T/orph.pid"; _s=1
BOX_HOLD_WHO=cl-dead sh "$BH" gpu sh -c 'setsid sleep 60 & echo $! > '"$T"'/orph.pid; echo $$ > '"$T"'/job.pid; sleep 60' & ph=$!
for _i in $(seq 1 200); do [ -s "$T/job.pid" ] && break; sleep 0.05; done; [ -s "$T/job.pid" ] || _s=0   # the job runs (and wrote its pids) before the kill
[ "$_s" = 1 ] || bad "dead-holder SETUP: the cl-dead job did not start within 10 s (a slow box, not a scheduling result)"
kill -9 "$ph"; wait "$ph" 2> /dev/null   # the holder dies; its job (and the setsid'd daemon) keep the inherited lock fds
op=$(cat "$T/orph.pid" 2> /dev/null)
s=$(date +%s); BOX_HOLD_REAP_GRACE_S=1 timeout 30 env BOX_HOLD_WHO=cl-next2 sh "$BH" gpu sh -c "$(job N2 0.1)"; rc=$?; d=$(( $(date +%s) - s ))
if [ "$_s" = 1 ]; then
[ "$rc" = 0 ] && grep -q "no holder alive, the lock is held by leftovers" "$T/locks/box-hold.log" && gone "$op" \
  && ok "a dead holder does not pin the queue: the next waiter reaped its leftovers and ran (${d}s)" || bad "dead holder: rc $rc ${d}s, orphan $op alive? [$(tail -3 "$T/locks/box-hold.log")]"
fi
jp=$(cat "$T/job.pid" 2> /dev/null); [ -n "$jp" ] && { pkill -P "$jp" 2> /dev/null; kill "$jp" 2> /dev/null; }   # by pid: never pkill -f (it matches the caller's own command line)

# 13. a LIVE holder's daemon is not a waiter's to reap: the waiter waits for the holder's end, which reaps it
reset; : > "$T/locks/box-hold.log"; rm -f "$T/go13" "$T/d.pid"; _s=1
BOX_HOLD_REAP_GRACE_S=1 BOX_HOLD_WHO=cl-live sh "$BH" gpu sh -c '( setsid sleep 30 & echo $! > '"$T"'/d.pid ); i=0; while [ ! -e '"$T"'/go13 ] && [ $i -lt 1200 ]; do sleep 0.05; i=$((i + 1)); done' & pl=$!   # ( ): re-parented to init at once, as a daemon is; gated, so it cannot end under the waiter
for _i in $(seq 1 200); do [ -s "$T/d.pid" ] && break; sleep 0.05; done; [ -s "$T/d.pid" ] || _s=0
dp=$(cat "$T/d.pid" 2> /dev/null)
BOX_HOLD_WHO=cl-wait sh "$BH" gpu sh -c "$(job W 0.1)" & pw=$!
waitq cl-wait 1 || _s=0     # the waiter is queued and polling: its poll cycles follow
for _i in $(seq 1 30); do kill -0 "$dp" 2> /dev/null || break; sleep 0.1; done   # a bounded observation window (3 s) over those polls, not a bet on 3.5 s
if [ "$_s" = 1 ]; then
kill -0 "$dp" 2> /dev/null && ! grep -q "no holder alive" "$T/locks/box-hold.log" && ok "a live holder's daemon is left alone by the waiters during the ticket" || bad "live holder's daemon reaped mid-ticket [$(cat "$T/locks/box-hold.log")]"
fi
touch "$T/go13"; wait "$pl"; wait "$pw"
if [ "$_s" = 1 ]; then
gone "$dp" && grep -q "cl-live: ended: 1 leftover" "$T/locks/box-hold.log" && grep -qx W "$T/order" && ok "  ... and the holder's own end reaped it; the waiter then ran" || bad "end reap of a live holder's daemon [$(cat "$T/locks/box-hold.log")]"
fi

# 14. split: the other device's ticket end
reset; : > "$T/locks/box-hold.log"; touch "$T/split"; export BOX_HOLD_SPLIT_FILE=$T/split; rm -f "$T/go14" "$T/g.pid"; _s=1
BOX_HOLD_REAP_GRACE_S=1 BOX_HOLD_WHO=cl-g sh "$BH" gpu sh -c '( setsid sleep 30 & echo $! > '"$T"'/g.pid ); i=0; while [ ! -e '"$T"'/go14 ] && [ $i -lt 1200 ]; do sleep 0.05; i=$((i + 1)); done' & pg=$!   # a daemon (init's) of a live GPU ticket
for _i in $(seq 1 200); do [ -s "$T/g.pid" ] && break; sleep 0.05; done; [ -s "$T/g.pid" ] || _s=0
BOX_HOLD_REAP_GRACE_S=1 BOX_HOLD_WHO=cl-n sh "$BH" npu sh -c 'sleep 0.3'
gd=$(cat "$T/g.pid" 2> /dev/null)
if [ "$_s" = 1 ]; then
kill -0 "$gd" 2> /dev/null && ok "split: an NPU ticket's end left the GPU ticket's live daemon alone" || bad "split: the NPU ticket's end killed the GPU ticket's daemon [$(cat "$T/locks/box-hold.log")]"
fi
touch "$T/go14"; wait "$pg"
if [ "$_s" = 1 ]; then
gone "$gd" && ok "  ... the GPU ticket's own end reaped it" || bad "GPU end did not reap its daemon"
fi
export BOX_HOLD_SPLIT_FILE=$T/no-split; rm -f "$T/split"

# 15. a service's process is not killed
reset; : > "$T/locks/box-hold.log"; mkdir -p "$T/run"
BOX_HOLD_PIDFILES="$T/run/*.pid" BOX_HOLD_REAP_GRACE_S=1 BOX_HOLD_WHO=cl-svc sh "$BH" gpu sh -c 'setsid sleep 30 & echo $! > '"$T"'/run/fakesvc.pid; sleep 0.2' 2> "$T/e15"
sp=$(cat "$T/run/fakesvc.pid" 2> /dev/null)
kill -0 "$sp" 2> /dev/null && grep -q "SERVICE $T/run/fakesvc.pid (pid $sp) holds the box lock" "$T/locks/box-hold.log" && grep -q "restart it outside box-hold" "$T/e15" \
  && ok "a service's leftover is not killed: one loud SERVICE line (log + stderr)" || bad "service leftover: alive? $(kill -0 "$sp" 2>/dev/null && echo yes) [$(cat "$T/locks/box-hold.log")]"
kill "$sp" 2> /dev/null; rm -f "$T/run/fakesvc.pid"

# 16. an unkillable leftover: KILLed once, then one STUCK line
reset; : > "$T/locks/box-hold.log"; rm -f "$T/locks/box-reaped"
export BOX_HOLD_TEST_KILL=true BOX_HOLD_STUCK_S=1 BOX_HOLD_REAP_GRACE_S=0
# a long-lived fake unkillable leftover (the real KILL is a no-op under BOX_HOLD_TEST_KILL): the test removes it
# after the STUCK event instead of relying on a fixed 30 s sleep expiring (under freeze/load the old 10 s poll timed
# out first, the sleep expired during the arm, and the next ticket logged a second TERM, then KILL).
BOX_HOLD_WHO=cl-stuck sh "$BH" gpu sh -c 'setsid sleep 300 & echo $! > '"$T"'/s.pid; sleep 0.2'
up=$(cat "$T/s.pid" 2> /dev/null)
# next3's head scan sees the reaped leftover and emits the ONE STUCK line (STUCK_S=1); run it now and wait for that
# event + the driver-reset message on its stderr before removing the leftover so next3 can proceed.
BOX_HOLD_WHO=cl-next3 sh "$BH" gpu true 2> "$T/e16" & p3=$!
_i=0
while [ "$_i" -lt 600 ]; do
    grep -q "STUCK: the box lock is held by $up(sleep, state" "$T/locks/box-hold.log" 2> /dev/null &&
        grep -q "needs a driver reset or a reboot" "$T/e16" 2> /dev/null && break
    sleep 0.1; _i=$((_i + 1))
done
kill "$up" 2> /dev/null; wait "$p3" 2> /dev/null
BOX_HOLD_WHO=cl-next4 sh "$BH" gpu true 2>> "$T/e16"
[ "$(grep -c "still alive after KILL" "$T/locks/box-hold.log")" = 1 ] && [ "$(grep -c "STUCK: the box lock is held by $up(sleep, state" "$T/locks/box-hold.log")" = 1 ] \
  && grep -q "needs a driver reset or a reboot" "$T/e16" && [ "$(grep -c "TERM, then KILL" "$T/locks/box-hold.log")" = 1 ] \
  && ok "an unkillable leftover: signalled once, then ONE STUCK line naming its state (not retried every end)" || bad "stuck: [$(cat "$T/locks/box-hold.log")]"
unset BOX_HOLD_TEST_KILL BOX_HOLD_STUCK_S BOX_HOLD_REAP_GRACE_S; kill "$up" 2> /dev/null

[ "$fail" = 0 ] && echo "box_hold_lanes: PASS" || echo "box_hold_lanes: FAIL"
exit "$fail"
