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
# box-hold serves waiters in order (stub jobs, a private BOX_HOLD_DIR, no device).
#   1. five waiters queued one after another behind a holder run in that order, never two at once
#   2. a waiter killed with SIGKILL while queued is skipped: the one behind it still runs
#   3. BOX_HOLD_WAIT runs out behind a holder -> exit 4, its ticket leaves the queue
#   4. BOX_HOLD_WAIT runs out while still queued behind another waiter -> exit 4 ("still queued")
#   5. the command's rc comes back; the .who files name the holder
#   6. CI class (BOX_HOLD_PRIORITY=ci): served right after the holder, ahead of lanes queued earlier; FIFO among CI
#   7. a killed CI waiter is skipped: the lanes behind it still run
#   8. a ticket of the previous name format (lanes queued before the upgrade) is served before new lanes, after CI
#   9. a CI ticket's command is capped at BOX_HOLD_CI_MAX (rc 124)
#  10. the command's stderr reaches the caller (a bare `exec 9>lock 2>/dev/null` used to discard every job's stderr)
#  11. BOX_HOLD_PRIORITY=ci set by hand (no runner) is IGNORED: a lane ticket, and box-hold says so (stderr + box-hold.log)
#  12. under a Runner.Worker but without GITHUB_ACTIONS=true: still a lane ticket
#  13. v6: the board class is folded into lane runs - BOX_HOLD_PRIORITY=board queues a LANE ticket (reported)
#  14. (v6) a lane ticket's command is capped at BOX_HOLD_LANE_MAX_S (90 min on the box; rc 124)
#  17. lane cap: 2 queued tickets of one lane -> a 3rd from that lane is refused AT ONCE (exit 4, "lane cap"), not queued
#  18. a running ticket does not count: the lane's holder + 2 queued -> a 3rd is still queued
#  19. lanes are separate: another lane, and a dashed lane name from BOX_HOLD_LANES (cl-inkling-npu vs cl-inkling)
#  20. CI and board tickets are not counted or capped; a label of no cl-/pi- lane is not capped
#  21. alternation under a stream of CI tickets: lanes waiting + CI tickets queued behind them -> CI, lane, CI, lane...
#      (lanes progress every other turn; CI never twice in a row while a lane waits); with no lane waiting CI runs back
#      to back
#  22. an older copy's lane waiter (its ticket has no box-hold-v3 marker) is NOT preferred after a priority turn: the
#      next CI ticket runs at once instead of the queue stalling on a waiter that never takes the lock (21:57Z 11-27)
#  23. (v6, orchestrator 2026-11-28) an older copy's lane ticket is SKIPPED by v6: the younger v6 ticket takes the lane turn
#  24. v5: a lane ticket whose wait ran out and is re-submitted (same label + command) keeps its ORIGINAL age: it runs
#      before a lane ticket first queued after it; once it has run, the same job queued again is a new, young ticket
#  25. v5: a lane ticket waits for ever by default (no BOX_HOLD_WAIT) and with BOX_HOLD_WAIT=0; a CI ticket keeps 3600
#  26. v5.1: an OLDER copy's ticket file (no age record, no marker) gets its record seeded; when that waiter's wait runs
#      out and the job is re-submitted (same label + command) it keeps its place: H OLD B, not H B OLD. `box-hold seed`
#      seeds by hand, and seeding twice changes nothing
set -u
BH=${1:?usage: box_hold_fifo_test.sh <box-hold>}
T=$(mktemp -d); trap 'kill $(jobs -p) 2>/dev/null; rm -rf "$T"' EXIT
export BOX_HOLD_DIR=$T/locks BOX_HOLD_POLL=0.2 BOX_HOLD_FOCUS_GRACE=1 BOX_HOLD_SPLIT_FILE=$T/no-split   # v7: switch off whatever the box has; v6: a 1 s focus grace (300 s on the box) so lanes hand over fast
unset GITHUB_ACTIONS   # this test runs under a real Runner.Worker in CI: only ci() below may look like CI
fail=0; ok() { echo "ok   $*"; }; bad() { echo "FAIL $*"; fail=1; }
pid_running() {  # a pid that exists and is not a zombie (a finished background child stays until wait)
    [ -r "/proc/$1/stat" ] || return 1
    [ "$(sed 's/.*) //' "/proc/$1/stat" 2>/dev/null | cut -d' ' -f1)" != Z ]
}
cp "$(command -v bash)" "$T/Runner.Worker"   # a process's comm is its executable's name: this is what box-hold looks for
# ci <box-hold args...>: a ticket from "real CI" (GITHUB_ACTIONS=true, under a Runner.Worker); the trailing `exit $?`
# keeps bash from exec-ing the last command (so Runner.Worker stays box-hold's ancestor) and passes its rc on
ci() { GITHUB_ACTIONS=true BOX_HOLD_PRIORITY=ci "$T/Runner.Worker" -c 'sh "$0" "$@"; exit $?' "$BH" "$@"; }
killtree() { local c; for c in $(pgrep -P "$1"); do killtree "$c"; done; kill -9 "$1" 2> /dev/null; }
job() { # <tag> <secs>: record start order, flag any overlap
  printf 'if [ -e %q/busy ]; then echo overlap >> %q/overlap; fi; touch %q/busy; echo %s >> %q/order; sleep %s; rm -f %q/busy\n' \
    "$T" "$T" "$T" "$1" "$T" "$2" "$T"
}
# event helpers: "submit, sleep 0.3, read the queue" is a bet on the runner's timing; poll the queue/order/lock
# (bounded) instead, and hold ordering arm holders on a gate file so their end is this script's decision.
qany() { [ "$(ls "$T"/locks/queue/* 2> /dev/null | wc -l)" -ge "$1" ]; }
waitq() { for _i in $(seq 1 200); do qany "$1" && return 0; sleep 0.05; done; qany "$1"; }
qwho() { cat "$T"/locks/queue/* 2> /dev/null | grep -q "^$1 "; }
waitwho() { for _i in $(seq 1 200); do qwho "$1" && return 0; sleep 0.05; done; qwho "$1"; }
qci() { [ "$(ls "$T"/locks/queue/0-* 2> /dev/null | wc -l)" -ge "$1" ]; }
waitci() { for _i in $(seq 1 200); do qci "$1" && return 0; sleep 0.05; done; qci "$1"; }
started() { for _i in $(seq 1 200); do grep -qx "$1" "$T/order" 2> /dev/null && return 0; sleep 0.05; done; grep -qx "$1" "$T/order" 2> /dev/null; }
lockheld() { for _i in $(seq 1 200); do flock -n "$T/locks/box-$1.lock" true 2> /dev/null || return 0; sleep 0.05; done; return 1; }
gate_job() { # <tag> <gatefile>: job that starts like job(), then waits on the gate (60 s safety)
  printf 'if [ -e %q/busy ]; then echo overlap >> %q/overlap; fi; touch %q/busy; echo %s >> %q/order; i=0; while [ ! -e %q ] && [ $i -lt 1200 ]; do sleep 0.05; i=$((i + 1)); done; rm -f %q/busy\n' \
    "$T" "$T" "$T" "$1" "$T" "$2" "$T"
}
hold() { BOX_HOLD_WHO=test sh "$BH" gpu sh -c "$(gate_job "$1" "$2")"; }

# 1. order
: > "$T/order"; rm -rf "${T:?}/locks/box-ages"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # each ordering arm: no ages, no focus (v5/v6)
rm -f "$T/go1"; hold H "$T/go1" & h1=$!
started H || bad "arm 1 SETUP: holder H did not start"
for i in 1 2 3 4 5; do BOX_HOLD_WHO=test sh "$BH" both sh -c "$(job $i 0.3)" & waitq $i || bad "arm 1 SETUP: w$i did not queue"; done
touch "$T/go1"; wait
[ "$(tr '\n' ' ' < "$T/order")" = "H 1 2 3 4 5 " ] && ok "waiters served in arrival order" || bad "order: $(tr '\n' ' ' < "$T/order")"
[ ! -e "$T/overlap" ] && ok "never two jobs at once" || bad "overlap seen"
[ -z "$(ls "$T/locks/queue")" ] && ok "queue empty afterwards" || bad "queue left: $(ls "$T/locks/queue")"

# 2. killed waiter
: > "$T/order"; rm -rf "${T:?}/locks/box-ages"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # each ordering arm: no ages, no focus (v5/v6)
rm -f "$T/go2"; hold H "$T/go2" & started H || bad "arm 2 SETUP: holder H did not start"
BOX_HOLD_WHO=test sh "$BH" gpu sh -c "$(job A 0.2)" & waitq 1 || bad "arm 2 SETUP: A did not queue"
BOX_HOLD_WHO=test sh "$BH" gpu sh -c "$(job B 0.2)" & b=$!; waitq 2 || bad "arm 2 SETUP: B did not queue"
BOX_HOLD_WHO=test sh "$BH" gpu sh -c "$(job C 0.2)" & waitq 3 || bad "arm 2 SETUP: C did not queue"
kill -9 "$b"
touch "$T/go2"; wait
[ "$(tr '\n' ' ' < "$T/order")" = "H A C " ] && ok "killed waiter skipped, the next one runs" || bad "after kill: $(tr '\n' ' ' < "$T/order")"
[ -z "$(ls "$T/locks/queue")" ] && ok "dead waiter's ticket swept" || bad "queue left: $(ls "$T/locks/queue")"

# 3. timeout behind a holder
rm -f "$T/go3"; hold H "$T/go3" & started H || bad "arm 3 SETUP: holder H did not start"
s=$(date +%s); BOX_HOLD_WAIT=1 sh "$BH" gpu true 2> "$T/err3"; rc=$?; d=$(( $(date +%s) - s ))
[ "$rc" = 4 ] && ok "wait ran out behind a holder: rc 4 after ${d}s" || bad "timeout: rc $rc after ${d}s ($(cat "$T/err3"))"
touch "$T/go3"; wait

# 4. timeout while queued behind a waiter
rm -f "$T/go4"; hold H "$T/go4" & started H || bad "arm 4 SETUP: holder H did not start"
BOX_HOLD_WHO=w4a BOX_HOLD_WAIT=0 sh "$BH" gpu true & waitwho w4a || bad "arm 4 SETUP: the queued waiter did not queue"
BOX_HOLD_WHO=w4b BOX_HOLD_WAIT=1 sh "$BH" gpu true 2> "$T/err4"; rc=$?
[ "$rc" = 4 ] && grep -q "still queued" "$T/err4" && ok "wait ran out while queued: rc 4, still queued" || bad "queued timeout: rc $rc ($(cat "$T/err4"))"
touch "$T/go4"; wait
[ -z "$(ls "$T/locks/queue")" ] && ok "timed-out ticket left the queue" || bad "queue left: $(ls "$T/locks/queue")"

# 5. rc + who: the label names the holder while the ticket runs and is cleared when it ends (a stale label named a lane
# that no longer held the box: 12-11 09:10Z, `.who` read `gufo ...` while `st-glm` held the lock)
BOX_HOLD_WHO=lane-x sh "$BH" npu sh -c "cat '$T'/locks/box-gpu.who > '$T/who-during'; exit 5"; rc=$?
[ "$rc" = 5 ] && ok "command rc passes through" || bad "rc $rc, wanted 5"
grep -q "^lane-x " "$T/who-during" && ok ".who files name the holder (both locks)" || bad "who during: $(cat "$T/who-during")"
if [ -s "$T/locks/box-gpu.who" ] || [ -s "$T/locks/box-npu.who" ]; then bad "stale .who after the ticket ended: $(tr '\n' ' ' < "$T/locks/box-gpu.who")"; else ok ".who cleared when the ticket ends (no stale label)"; fi
BOX_HOLD_WHO=lane-y sh "$BH" npu sh -c "echo 'other-lane 2026-01-01T00:00:00Z foreign' > '$T/locks/box-gpu.who'"
grep -q "^other-lane " "$T/locks/box-gpu.who" && ok "a label this ticket did not write is left alone" || bad "a foreign label was cleared: $(cat "$T/locks/box-gpu.who")"

# 6. CI jumps the line, FIFO among CI
: > "$T/order"; rm -rf "${T:?}/locks/box-ages"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # each ordering arm: no ages, no focus (v5/v6)
rm -f "$T/go6"; hold H "$T/go6" & started H || bad "arm 6 SETUP: holder H did not start"
BOX_HOLD_WHO=test sh "$BH" gpu sh -c "$(job L1 0.2)" & waitq 1 || bad "arm 6 SETUP: L1 did not queue"
BOX_HOLD_WHO=test sh "$BH" gpu sh -c "$(job L2 0.2)" & waitq 2 || bad "arm 6 SETUP: L2 did not queue"
ci gpu sh -c "$(job C1 0.2)" & waitci 1 || bad "arm 6 SETUP: C1 did not queue"
ci both sh -c "$(job C2 0.2)" & waitci 2 || bad "arm 6 SETUP: C2 did not queue"
touch "$T/go6"; wait
[ "$(tr '\n' ' ' < "$T/order")" = "H C1 L1 C2 L2 " ] && ok "CI served next after a lane turn, then a lane (alternating), FIFO within each class" || bad "CI order: $(tr '\n' ' ' < "$T/order")"
[ ! -e "$T/overlap" ] && ok "never two jobs at once with CI in the queue" || bad "overlap seen"

# 7. a dead CI waiter is skipped
: > "$T/order"; rm -rf "${T:?}/locks/box-ages"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # each ordering arm: no ages, no focus (v5/v6)
rm -f "$T/go7"; hold H "$T/go7" & started H || bad "arm 7 SETUP: holder H did not start"
BOX_HOLD_WHO=test sh "$BH" gpu sh -c "$(job L1 0.2)" & waitq 1 || bad "arm 7 SETUP: L1 did not queue"
ci gpu sh -c "$(job C1 0.2)" & c=$!; waitci 1 || bad "arm 7 SETUP: C1 did not queue"
killtree "$c"; touch "$T/go7"; wait
[ "$(tr '\n' ' ' < "$T/order")" = "H L1 " ] && ok "killed CI waiter skipped, the lane behind it runs" || bad "after CI kill: $(tr '\n' ' ' < "$T/order")"
[ -z "$(ls "$T/locks/queue")" ] && ok "dead CI ticket swept" || bad "queue left: $(ls "$T/locks/queue")"

# 8. previous-format tickets: after CI, before new lanes
: > "$T/order"; rm -rf "${T:?}/locks/box-ages"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # each ordering arm: no ages, no focus (v5/v6)
rm -f "$T/go8"; hold H "$T/go8" & started H || bad "arm 8 SETUP: holder H did not start"
sleep 60 & old=$!; st=$(sed 's/.*) //' "/proc/$old/stat" | cut -d' ' -f20)
echo "old-lane $(date -u +%FT%TZ) x" > "$T/locks/queue/$(printf '%012d' 1).$old.$st"   # a live waiter of the old script
BOX_HOLD_WHO=test sh "$BH" gpu sh -c "$(job L1 0.2)" & waitq 2 || bad "arm 8 SETUP: L1 did not queue"
ci gpu sh -c "$(job C1 0.2)" & waitci 1 || bad "arm 8 SETUP: C1 did not queue"
touch "$T/go8"
kill "$old" 2> /dev/null; wait "$old" 2> /dev/null; wait
s0=$(grep -n '^C1$' "$T/order" | cut -d: -f1); s1=$(grep -n '^L1$' "$T/order" | cut -d: -f1)
[ "$(tr '\n' ' ' < "$T/order")" = "H C1 L1 " ] && ok "CI passes an old-format ticket; the new lane waits until it is gone" || bad "old-format order: $(tr '\n' ' ' < "$T/order")"
names=$(printf '%s\n' 1-000000000009.1.1 000000000001.1.1 0-000000000010.1.1 | LC_ALL=C sort | cut -c1-2 | tr '\n' ' ')
[ "$names" = "0- 00 1- " ] && ok "name order: CI < previous format < new lanes" || bad "name order: $names"

# 9. the CI cap
s=$(date +%s); BOX_HOLD_CI_MAX=1 ci gpu sleep 5; rc=$?; d=$(( $(date +%s) - s ))
[ "$rc" = 124 ] && ok "a CI ticket's command is capped (rc 124 after ${d}s)" || bad "CI cap: rc $rc after ${d}s"

# 10. stderr passes through
sh "$BH" gpu sh -c 'echo to-stderr >&2' 2> "$T/err10"
grep -qx to-stderr "$T/err10" && ok "the command's stderr reaches the caller" || bad "stderr lost: [$(cat "$T/err10")]"

# 11. the variable alone does not make a ticket CI
: > "$T/order"; rm -rf "${T:?}/locks/box-ages"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # each ordering arm: no ages, no focus (v5/v6)
rm -f "$T/go11"; hold H "$T/go11" & started H || bad "arm 11 SETUP: holder H did not start"
BOX_HOLD_WHO=test sh "$BH" gpu sh -c "$(job L1 0.2)" & waitq 1 || bad "arm 11 SETUP: L1 did not queue"
BOX_HOLD_WHO=lane-z BOX_HOLD_PRIORITY=ci sh "$BH" gpu sh -c "$(job Z 0.2)" 2> "$T/err11" & waitq 2 || bad "arm 11 SETUP: Z did not queue"
touch "$T/go11"; wait
[ "$(tr '\n' ' ' < "$T/order")" = "H L1 Z " ] && ok "BOX_HOLD_PRIORITY=ci by hand: queued as a lane (behind L1)" || bad "by-hand order: $(tr '\n' ' ' < "$T/order")"
grep -q "BOX_HOLD_PRIORITY=ci ignored for lane-z" "$T/err11" && grep -q "ignored for lane-z" "$T/locks/box-hold.log" \
  && ok "the ignored request is reported on stderr and in box-hold.log" || bad "no report: [$(cat "$T/err11")]"

# 12. a Runner.Worker ancestor without GITHUB_ACTIONS=true is not CI
: > "$T/order"; rm -rf "${T:?}/locks/box-ages"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # each ordering arm: no ages, no focus (v5/v6)
rm -f "$T/go12"; hold H "$T/go12" & started H || bad "arm 12 SETUP: holder H did not start"
BOX_HOLD_WHO=test sh "$BH" gpu sh -c "$(job L1 0.2)" & waitq 1 || bad "arm 12 SETUP: L1 did not queue"
BOX_HOLD_WHO=test BOX_HOLD_PRIORITY=ci "$T/Runner.Worker" -c 'sh "$0" "$@"; exit $?' "$BH" gpu sh -c "$(job W 0.2)" 2> /dev/null & waitq 2 || bad "arm 12 SETUP: W did not queue"
touch "$T/go12"; wait
[ "$(tr '\n' ' ' < "$T/order")" = "H L1 W " ] && ok "Runner.Worker without GITHUB_ACTIONS=true: a lane" || bad "worker-only order: $(tr '\n' ' ' < "$T/order")"

# 13. v6: board is a lane ticket now
: > "$T/order"; rm -rf "${T:?}/locks/box-ages"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # each ordering arm: no ages, no focus (v5/v6)
BOX_HOLD_PRIORITY=board BOX_HOLD_WHO=cl-lb-q38 sh "$BH" gpu sh -c "$(job B1 0.2)" 2> "$T/err13"; rc=$?
[ "$rc" = 0 ] && grep -q "folded into lane runs" "$T/err13" && [ "$(cat "$T/order")" = B1 ] && ok "board asks queue a lane ticket (folded into lane runs, reported)" || bad "board fold: rc $rc [$(cat "$T/err13")]"
# 14. v6: a lane ticket's command is capped
# The command outlives the cap by far (30 s against 1 s), so the bound below can be loose: a capped ticket ends in about a
# second plus box-hold's own start-up, an uncapped one at 30 s. The old `sleep 5` / `-le 3` pair left 2 s between the
# two, and under a loaded ctest -j start-up alone took 4-8 s (BACKLOG cl-review 12-11).
s=$(date +%s); BOX_HOLD_LANE_MAX_S=1 BOX_HOLD_WHO=cl-cap sh "$BH" gpu sleep 30; rc=$?; d=$(( $(date +%s) - s ))
[ "$rc" = 124 ] && ok "a lane ticket's command is capped at BOX_HOLD_LANE_MAX_S (rc 124 after ${d}s)" || bad "lane cap timeout: rc $rc after ${d}s"

# 17-20: the lane cap
printf 'cl-inkling-npu\n' > "$T/lanes"; export BOX_HOLD_LANES=$T/lanes
q() { BOX_HOLD_WHO="$1" sh "$BH" gpu sleep "${2:-0.1}" 2>> "$T/errq" & waitwho "$1" || bad "SETUP: $1 did not queue"; }
: > "$T/errq"
# The holder keeps the box until arms 17-20 have counted the queue (released below), not for a fixed 3 s: under a loaded
# ctest -j a timed holder could exit mid-block and the queue would drain, so a count could read low because a ticket
# had already RUN, not because it was capped (review cl-loomfun, #3797). 60 s is only a safety limit for a broken run.
rm -f "$T/release20"
sh "$BH" gpu sh -c 'i=0; while [ ! -e "$1" ] && [ "$i" -lt 600 ]; do sleep 0.1; i=$((i + 1)); done' _ "$T/release20" &
lockheld gpu || bad "arms 17-20 SETUP: the holder did not take the gpu lock"
q "cl-inkling a"; q "cl-inkling b"
s=$(date +%s); BOX_HOLD_WHO="cl-inkling d" timeout 120 sh "$BH" gpu true 2> "$T/err17"; rc=$?; d=$(( $(date +%s) - s ))
[ "$rc" = 4 ] && grep -q "lane cap: 2 queued for cl-inkling" "$T/err17" \
  && ok "lane cap: the 3rd queued ticket of a lane is refused at once (exit 4)" || bad "lane cap: rc $rc after ${d}s [$(cat "$T/err17")]"
[ -z "$(grep -l 'cl-inkling d' "$T"/locks/queue/* 2> /dev/null)" ] && ok "  ... and it was never queued" || bad "the refused ticket is in the queue"
BOX_HOLD_WHO="cl-inkling-npu x" sh "$BH" gpu true 2> "$T/err19a" & n1=$!
BOX_HOLD_WHO="cl-hf y" sh "$BH" gpu true 2> "$T/err19b" & n2=$!
waitwho "cl-inkling-npu x" || bad "SETUP: cl-inkling-npu x did not queue"
waitwho "cl-hf y" || bad "SETUP: cl-hf y did not queue"
# Poll for both tickets instead of a fixed 0.4 s (BACKLOG pi-recut 12-11): under a loaded ctest -j the two waiters had
# not registered yet and the arm read an empty queue (`FAIL other lanes: []`, CI and strixhalo on plain main). Same shape
# as arm 20's poll below. A capped lane is refused at once (exit 4, no ticket), so the timeout still fails a real cap.
q19=no; for _ in $(seq 1 75); do
  qs=$(cat "$T"/locks/queue/* 2> /dev/null)
  printf '%s\n' "$qs" | grep -q '^cl-inkling-npu x' && printf '%s\n' "$qs" | grep -q '^cl-hf y' && { q19=yes; break; }
  sleep 0.2
done
[ "$q19" = yes ] \
  && ok "other lanes queue normally, incl. a dashed lane name (cl-inkling-npu is not cl-inkling)" || bad "other lanes: [$(cat "$T/err19a" "$T/err19b")]"
BOX_HOLD_PRIORITY=board BOX_HOLD_WHO=cl-lb-z sh "$BH" gpu true & waitwho cl-lb-z || bad "SETUP: cl-lb-z did not queue"
for i in 1 2 3 4; do BOX_HOLD_WHO="coder-llm" sh "$BH" gpu true & done
# v6: submissions are serialised by the sequence lock, so under a loaded ctest -j the 4th can take well over a second to
# queue (CI run 47402591410 saw 3 after a fixed 1.2 s). Poll for the count instead of sleeping a fixed time: a capped
# label would stop at 2 and never reach 4, so the timeout still fails a real cap. The holder above keeps them queued,
# and the assertion judges the poll's own count (one count, not a re-count).
nq=0; for _ in $(seq 1 75); do nq=$(grep -l '^coder-llm' "$T"/locks/queue/* 2> /dev/null | wc -l); [ "$nq" -ge 4 ] && break; sleep 0.2; done
[ "$nq" = 4 ] && ok "a label of no cl-/pi- lane is not capped (4 queued)" || bad "coder-llm capped: $nq"
ls "$T/locks/queue" | grep -q '^1-' && ok "(v6) a board request is a lane ticket" || bad "no lane ticket from the board request"
touch "$T/release20"   # arms 17-20 have counted: let the holder go and the queue drain
wait
# 18. the running ticket does not count
: > "$T/errq"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # no focus left from arm 20
rm -f "$T/go18"
BOX_HOLD_WHO="cl-inkling run" sh "$BH" gpu sh -c 'i=0; while [ ! -e "$1" ] && [ "$i" -lt 600 ]; do sleep 0.1; i=$((i + 1)); done' _ "$T/go18" &
lockheld gpu || bad "arm 18 SETUP: the running holder did not take the gpu lock"
q "cl-inkling a"
BOX_HOLD_WHO="cl-inkling c" sh "$BH" gpu true 2> "$T/err18" & c18=$!
waitwho "cl-inkling c" || bad "arm 18 SETUP: cl-inkling c did not queue"
touch "$T/go18"
wait "$c18"; rc=$?
[ "$rc" = 0 ] && ! grep -q "lane cap" "$T/err18" && ok "the lane's running ticket does not count: a 2nd queued one is accepted" || bad "running counted: rc $rc [$(cat "$T/err18")]"
wait
unset BOX_HOLD_LANES

# 21. alternation: a stream of CI tickets does not starve the lanes
rm -f "$T/locks/box-last"; : > "$T/order"; rm -rf "${T:?}/locks/box-ages"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # each ordering arm: no ages, no focus (v5/v6)
rm -f "$T/go21"; hold H "$T/go21" & started H || bad "arm 21 SETUP: holder H did not start"
for l in L1 L2 L3; do BOX_HOLD_WHO=test sh "$BH" gpu sh -c "$(job $l 0.2)" & waitq "${l#L}" || bad "arm 21 SETUP: $l did not queue"; done
for c in C1 C2 C3 C4; do ci gpu sh -c "$(job $c 0.2)" & waitci "${c#C}" || bad "arm 21 SETUP: $c did not queue"; done
touch "$T/go21"; wait
[ "$(tr '\n' ' ' < "$T/order")" = "H C1 L1 C2 L2 C3 L3 C4 " ] && ok "a stream of CI tickets: lanes progress every other turn (H C1 L1 C2 L2 C3 L3 C4)" || bad "alternation: $(tr '\n' ' ' < "$T/order")"
[ ! -e "$T/overlap" ] && ok "  ... never two jobs at once" || bad "overlap seen"
: > "$T/order"; rm -rf "${T:?}/locks/box-ages"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # each ordering arm: no ages, no focus (v5/v6)
rm -f "$T/go21b"; hold H "$T/go21b" & started H || bad "arm 21b SETUP: holder H did not start"
for c in C1 C2 C3; do ci gpu sh -c "$(job $c 0.2)" & waitci "${c#C}" || bad "arm 21b SETUP: $c did not queue"; done
touch "$T/go21b"; wait
[ "$(tr '\n' ' ' < "$T/order")" = "H C1 C2 C3 " ] && ok "no lane waiting: CI tickets run back to back" || bad "CI only: $(tr '\n' ' ' < "$T/order")"

# 22. no stall on an older copy's lane waiter
rm -f "$T/locks/box-last"; : > "$T/order"; rm -rf "${T:?}/locks/box-ages"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # each ordering arm: no ages, no focus (v5/v6)
rm -f "$T/go22"; ci gpu sh -c "$(gate_job C0 "$T/go22")" & c0=$!
started C0 || bad "arm 22 SETUP: C0 did not start"
# The old waiter lives 60 s: a stall can only end when that waiter dies, so the no-stall proof is the event
# "C1 completed while the old waiter is still running", not a wall-clock bound (with `sleep 6` and `-le 4` the two
# were 2 s apart and under load a free C1 took 5-6 s, then 3.4-3.7 s at load ~20 with the waiter at 30 s; BACKLOG
# cl-review 12-11). A stalled C1 waits for the waiter to die (60 s) and fails on the event, never on a timer.
sleep 60 & old=$!; st=$(sed 's/.*) //' "/proc/$old/stat" | cut -d' ' -f20)
echo "cl-old-lane $(date -u +%FT%TZ) x" > "$T/locks/queue/1-$(printf '%012d' 2).$old.$st"   # live, no marker line
ci gpu sh -c "$(job C1 0.2)" & c1=$!
waitci 1 || bad "arm 22 SETUP: C1 did not queue"
touch "$T/go22"; wait "$c1"; wait "$c0"
if [ "$(tr '\n' ' ' < "$T/order")" = "C0 C1 " ] && pid_running "$old"; then
    ok "an older copy's lane waiter is not preferred: the next CI ticket ran while the 60s waiter was still alive (no stall)"
else
    bad "stall on an unmarked lane waiter: order $(tr '\n' ' ' < "$T/order"), old waiter running=$(pid_running "$old" && echo yes || echo no)"
fi
kill "$old" 2> /dev/null; wait 2> /dev/null

# 23. older copies' lane tickets are skipped by v6 (2026-11-28 05:10Z: waiting on one left the box idle 36 min): the
#     younger v6 ticket takes the lane turn after C0 (was v5: it waited behind the unmarked one, C0 C1 C2 L2)
rm -f "$T/locks/box-last"; : > "$T/order"; rm -rf "${T:?}/locks/box-ages"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # each ordering arm: no ages, no focus (v5/v6)
rm -f "$T/go23"; ci gpu sh -c "$(gate_job C0 "$T/go23")" & c0=$!
started C0 || bad "arm 23 SETUP: C0 did not start"
sleep 60 & old=$!; st=$(sed 's/.*) //' "/proc/$old/stat" | cut -d' ' -f20)
echo "cl-old-lane $(date -u +%FT%TZ) x" > "$T/locks/queue/1-$(printf '%012d' 3).$old.$st"   # live, no marker, oldest lane
BOX_HOLD_WHO=l23 sh "$BH" gpu sh -c "$(job L2 0.2)" & l2=$!; waitwho l23 || bad "arm 23 SETUP: L2 did not queue"
ci gpu sh -c "$(job C1 0.2)" & c23a=$!; waitci 1 || bad "arm 23 SETUP: C1 did not queue"
ci gpu sh -c "$(job C2 0.2)" & c23b=$!; waitci 2 || bad "arm 23 SETUP: C2 did not queue"
touch "$T/go23"
wait "$l2"; wait "$c23a"; wait "$c23b"; wait "$c0" 2> /dev/null
kill "$old" 2> /dev/null; wait "$old" 2> /dev/null
[ "$(tr '\n' ' ' < "$T/order")" = "C0 L2 C1 C2 " ] && ok "an older copy's lane ticket is skipped: the v6 ticket takes the lane turn (C0 L2 C1 C2)" \
  || bad "old-copy skip: $(tr '\n' ' ' < "$T/order") (want C0 L2 C1 C2)"

# 24. original age across a re-submission
rm -f "$T/locks/box-last"; rm -rf "${T:?}/locks/box-ages"; : > "$T/order"
rm -f "$T/go24"; hold H "$T/go24" & started H || bad "arm 24 SETUP: holder H did not start"
BOX_HOLD_WAIT=1 BOX_HOLD_WHO="cl-age A" sh "$BH" gpu sh -c "$(job A 0.2)" 2> /dev/null; rcA=$?   # its 1 s runs out
BOX_HOLD_WHO="cl-other B" sh "$BH" gpu sh -c "$(job B 0.2)" & waitwho "cl-other B" || bad "arm 24 SETUP: B did not queue"   # queued AFTER A first was
BOX_HOLD_WHO="cl-age A" sh "$BH" gpu sh -c "$(job A 0.2)" & waitwho "cl-age A" || bad "arm 24 SETUP: A re-submission did not queue"   # A again: same label + command
touch "$T/go24"; wait
[ "$rcA" = 4 ] && [ "$(tr '\n' ' ' < "$T/order")" = "H A B " ] && ok "a re-submitted lane ticket keeps its original age (H A B, not H B A)" \
  || bad "original age: first rc $rcA, order $(tr '\n' ' ' < "$T/order")"
: > "$T/order"; rm -rf "${T:?}/locks/box-ages"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # each ordering arm: no ages, no focus (v5/v6)
rm -f "$T/go24b"; hold H "$T/go24b" & started H || bad "arm 24b SETUP: holder H did not start"
BOX_HOLD_WHO="cl-other C" sh "$BH" gpu sh -c "$(job C 0.2)" & waitwho "cl-other C" || bad "arm 24b SETUP: C did not queue"
BOX_HOLD_WHO="cl-age A" sh "$BH" gpu sh -c "$(job A 0.2)" & waitwho "cl-age A" || bad "arm 24b SETUP: A did not queue"
touch "$T/go24b"; wait
[ "$(tr '\n' ' ' < "$T/order")" = "H C A " ] && ok "once it has run, the same job queued again is a new ticket (H C A)" || bad "age reuse after a grant: $(tr '\n' ' ' < "$T/order")"
# 25. no expiry by default for lane tickets
rm -f "$T/go25"; hold H "$T/go25" & started H || bad "arm 25 SETUP: holder H did not start"
s=$(date +%s)
( unset BOX_HOLD_WAIT; BOX_HOLD_WHO="cl-forever x" sh "$BH" gpu true ) & f25=$!
waitwho "cl-forever x" || bad "arm 25 SETUP: the lane ticket did not queue (or expired)"
touch "$T/go25"; wait "$f25"; rc1=$?; d=$(( $(date +%s) - s ))
[ "$rc1" = 0 ] && ok "a lane ticket with no BOX_HOLD_WAIT waits it out (rc 0 after ${d}s)" || bad "no-expiry default: rc $rc1 after ${d}s"
wait
grep -qF '[ -n "$w" ] || { { [ "$pfx" = 1- ] || [ "$pfx" = 0-r- ]; } && w=0 || w=3600; }' "$BH" && ok "defaults: lane + release 0 (no expiry), CI 3600" || bad "wait defaults not as specified"

# 26. v5.1: an older copy's ticket gets its age record seeded, and its re-submission keeps its place
rm -f "$T/locks/box-last"; : > "$T/order"; rm -rf "${T:?}/locks/box-ages"; : > "$T/locks/box-focus"; : > "$T/locks/box-running"; : > "$T/locks/box-focus-done"   # each ordering arm: no ages, no focus (v5/v6)
jo=$(job OLD 0.2)
rm -f "$T/go26"; hold H "$T/go26" & started H || bad "arm 26 SETUP: holder H did not start"
sleep 60 & old=$!; st=$(sed 's/.*) //' "/proc/$old/stat" | cut -d' ' -f20)
of="$T/locks/queue/1-$(printf '%012d' 2).$old.$st"
printf '%s %s %s\n' "cl-oldjob" "$(date -u +%FT%TZ)" "sh -c $jo" > "$of"          # what an older copy wrote: no marker
BOX_HOLD_WHO="cl-other B" sh "$BH" gpu sh -c "$(job B 0.2)" & waitwho "cl-other B" || bad "arm 26 SETUP: B did not queue"   # B queues after it (and seeds)
okey=$(printf '%s\0%s' "cl-oldjob" "sh -c $jo" | sha256sum | cut -c1-32)   # the key v5 computes for this job
v_seeded=$(cat "$T/locks/box-ages/$okey" 2> /dev/null)
n_seeded=$(ls "$T/locks/box-ages" 2> /dev/null | wc -l)
sh "$BH" seed; n_again=$(ls "$T/locks/box-ages" | wc -l)
kill "$old" 2> /dev/null; wait "$old" 2> /dev/null; rm -f "$of"                        # its wait ran out: the waiter is gone
BOX_HOLD_WHO="cl-oldjob" sh "$BH" gpu sh -c "$jo" & waitwho "cl-oldjob" || bad "arm 26 SETUP: the re-submitted job did not queue"   # the lane re-submits the same job
touch "$T/go26"; wait
[ "$v_seeded" = 2 ] && [ "$n_again" = "$n_seeded" ] && ok "an older copy's ticket gets ITS age record (its key = 2, seeded at a submission; seeding again changes nothing)" \
  || bad "seeding: record for the old ticket = [$v_seeded] (want 2); $n_seeded record(s), then $n_again"
[ "$(tr '\n' ' ' < "$T/order")" = "H OLD B " ] && ok "its re-submission keeps its original place (H OLD B, not H B OLD)" || bad "seeded age: $(tr '\n' ' ' < "$T/order")"

[ "$fail" = 0 ] && echo "box_hold_fifo: PASS" || echo "box_hold_fifo: FAIL"
exit "$fail"
