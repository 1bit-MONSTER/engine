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
# tests/box_hold_release_test.sh -- box-hold's RELEASE class (owner 2026-11-28, v2026.49), stub jobs on a private
# BOX_HOLD_DIR and a private allow-list (BOX_HOLD_RELEASE_CONF), no device:
#   1. a release ticket runs after CI and before EVERY lane ticket, even the focus lane's queued tickets (H C R1 R2 A2 B1)
#   2. a running lane ticket is never cut: the release ticket waits for it to end
#   3. honoured: a cl-release-rel* label; a listed lane whose label carries one of ITS issues (#3580), also as lane-suffix,
#      and a dashed lane (cl-inkling-npu) by its own issue
#   4. refused (queued as a lane ticket, reported): no issue number, another lane's issue, an unlisted lane, no label, and
#      cl-inkling-npu with cl-inkling's issue (exact lane match, review cl-loomfun)
#   5. release tickets never expire by default; focus prints them
#   6. split devices on: an npu release ticket goes before the npu lane's queued ticket, while the GPU keeps its own run
#   7. a focus-lane waiter of a copy OLDER than the release class (it reads 0-r- tickets as CI) does not jump the release
#      tickets either: A1 R1 R2 A2, not A1 R1 A2 R2 (2026-11-28 18:09:31Z, cl-220)
#   8. CI and release alternate: with two CI tickets and a release ticket waiting, C1 R1 C2 - a steady CI stream cannot
#      starve release verification (main ran C1 C2 R1: every CI ticket before every release ticket)
#   9. mixed copies do not stall: a release waiter of the copy BEFORE the alternation (it still puts CI first) and CI
#      waiters of this copy, after a CI turn, must still both run - in either order. Without a guard the new CI waiter
#      picks the release ticket and the old release waiter picks CI, and nothing starts (review cl-flm, #3635: 16 release
#      waiters of the installed copy were queued on strixhalo when this was written)
set -uo pipefail
BH=${1:?usage: box_hold_release_test.sh <box-hold>}
T=$(mktemp -d) || exit 1
trap 'kill $(jobs -p) 2> /dev/null; rm -rf "${T:?}" 2> /dev/null' EXIT
unset GITHUB_ACTIONS BOX_HOLD_WAIT BOX_HOLD_PRIORITY
export BOX_HOLD_DIR=$T/locks BOX_HOLD_POLL=0.2 BOX_HOLD_FOCUS_GRACE=1 BOX_HOLD_SPLIT_FILE=$T/no-split BOX_HOLD_RELEASE_CONF=$T/rel.conf
printf '# test list\ncl-hrxtest 3580 3554\ncl-loom 3521\ncl-inkling 3539\ncl-inkling-npu 3335\n' > "$T/rel.conf"
printf 'cl-inkling-npu\n' > "$T/lanes.conf"; export BOX_HOLD_LANES=$T/lanes.conf   # a dashed lane name, as on the box
fail=0; ok() { echo "ok   $*"; }; bad() { echo "FAIL $*"; fail=1; }
job() { printf 'if [ -e %q/busy ]; then echo overlap >> %q/overlap; fi; touch %q/busy; echo %s >> %q/order; sleep %s; rm -f %q/busy\n' "$T" "$T" "$T" "$1" "$T" "$2" "$T"; }
cp "$(command -v bash)" "$T/Runner.Worker"
ci() { GITHUB_ACTIONS=true BOX_HOLD_PRIORITY=ci "$T/Runner.Worker" -c 'sh "$0" "$@"; exit $?' "$BH" "$@"; }
L() { BOX_HOLD_WHO="$1" sh "$BH" gpu sh -c "$(job "$2" "${3:-0.2}")" 2>> "$T/err"; }
REL() { BOX_HOLD_PRIORITY=release BOX_HOLD_WHO="$1" sh "$BH" gpu sh -c "$(job "$2" "${3:-0.2}")" 2>> "$T/err"; }
reset() { : > "$T/order"; : > "$T/err"; rm -f "$T/overlap"; mkdir -p "$T/locks"; for f in box-focus box-running box-focus-done box-last; do : > "$T/locks/$f"; done; rm -rf "${T:?}/locks/box-ages" 2> /dev/null; }
order() { tr '\n' ' ' < "$T/order"; }
klass() { ls "$T/locks/queue" 2> /dev/null | awk -v p="$1" 'index($0, p) == 1' | wc -l; }   # queued tickets with a name prefix
# CI tickets are `0-<number>` -- box-hold's own classifier is `0-r-` release, `0-b-` board, `1-` lane, everything else
# under `0-` CI. A `klass 0-c-` poll therefore matches nothing and is a 10 s sleep with extra steps, which is what the
# first version of this fix was (caught in review).
ci_queued() { ls "$T/locks/queue" 2>/dev/null | awk '/^0-[0-9]/' | wc -l; }
# until_true reports whether the predicate arrived, not just that the loop stopped: leaving the `while` with
# status 1 on timeout is what makes the `|| bad "(poll timed out)"` guards below actually fire.
until_true() { _i=0; while ! eval "$1" && [ "$_i" -lt 100 ]; do sleep 0.1; _i=$((_i + 1)); done; eval "$1"; }   # at most 10 s
queued() { grep -l "^$1" "$T"/locks/queue/* > /dev/null 2>&1; }
gate_job() { printf 'if [ -e %q/busy ]; then echo overlap >> %q/overlap; fi; touch %q/busy; echo %s >> %q/order; i=0; while [ ! -e %q ] && [ $i -lt 2400 ]; do sleep 0.05; i=$((i + 1)); done; rm -f %q/busy\n' "$T" "$T" "$T" "$1" "$T" "$2" "$T"; }
hold() { BOX_HOLD_WHO="$1" sh "$BH" gpu sh -c "$(gate_job "$2" "$3")" 2>> "$T/err"; }

# 1 + 2. order
reset; rm -f "$T/go1"
hold cl-a A1 "$T/go1" & until_true 'grep -qx A1 "$T/order"' || bad "SETUP: holder A1 did not start"
L cl-a A2 & until_true '[ "$(klass 1-)" -ge 1 ]' || bad "SETUP: A2 did not queue"
L cl-b B1 & until_true '[ "$(klass 1-)" -ge 2 ]' || bad "SETUP: B1 did not queue"
REL "cl-hrxtest #3580 phi2" R1 & until_true '[ "$(klass 0-r-)" -ge 1 ]' || bad "SETUP: R1 did not queue"
REL "cl-release-rel-check" R2 & until_true '[ "$(klass 0-r-)" -ge 2 ]' || bad "SETUP: R2 did not queue"
ci gpu sh -c "$(job C 0.2)" & until_true '[ "$(ci_queued)" -ge 1 ]' || bad "SETUP: C did not queue"
touch "$T/go1"; wait
[ "$(order)" = "A1 C R1 R2 A2 B1 " ] && ok "release after CI and before every lane ticket, the focus lane's too: $(order)" || bad "order: $(order)"
[ ! -e "$T/overlap" ] && ok "  ... the running lane ticket was not cut (never two jobs at once)" || bad "overlap"

# 3. honoured
reset; : > "$T/locks/box-hold.log"
for who in "cl-release-rel-rc2" "cl-hrxtest #3554 openelm" "cl-hrxtest-phi2 #3580" "cl-loom #3521 prefill" "cl-inkling-npu #3335 npu" "cl-inkling-npu-b #3335"; do
    REL "$who" X 0.1; done
grep -q "ignored" "$T/err" && bad "an allowed label was refused: $(cat "$T/err")" || ok "honoured: cl-release-rel*, a listed lane with its issue (also lane-suffix labels)"

# 4. refused
reset; rm -f "$T/go4"
hold cl-h H "$T/go4" & until_true 'grep -qx H "$T/order"' || bad "SETUP: holder H did not start"   # a holder, so the refused tickets queue
for who in "cl-hrxtest phi2-no-issue" "cl-hrxtest #3521 not-mine" "cl-other #3580" "cl-inkling-npu #3539 not-its-lane"; do REL "$who" X 0.1 & done
until_true '[ "$(klass 1-)" -ge 3 ]'; r=$(klass 0-r-); l=$(klass 1-)
_i=0; while [ "$_i" -lt 200 ] && [ "$(grep -c "BOX_HOLD_PRIORITY=release ignored" "$T/err" 2> /dev/null)" -lt 4 ]; do sleep 0.05; _i=$((_i + 1)); done
[ "$r" = 0 ] && [ "$l" -ge 3 ] && ok "refused: no issue, another lane's issue, an unlisted lane, cl-inkling-npu with cl-inkling's issue -> lanes ($l), none in the release class" || bad "refused: $r release, $l lane queued"
[ "$(grep -c "BOX_HOLD_PRIORITY=release ignored" "$T/err")" -ge 4 ] && grep -q "release class: only labels" "$T/locks/box-hold.log" && ok "  ... each reported on stderr and in box-hold.log" || bad "not reported: $(cat "$T/err")"
touch "$T/go4"; wait
( unset BOX_HOLD_WHO; BOX_HOLD_PRIORITY=release sh "$BH" gpu true 2> "$T/e5" ); grep -q "ignored" "$T/e5" && ok "no label: refused" || bad "no label: $(cat "$T/e5")"

# 5. no expiry + focus
reset; rm -f "$T/go5"
hold cl-h H "$T/go5" & until_true 'grep -qx H "$T/order"' || bad "SETUP: holder H did not start"
s=$(date +%s); REL "cl-hrxtest #3580 wait" W 0.1 & pw=$!
until_true '[ "$(klass 0-r-)" -ge 1 ]' || bad "SETUP: release ticket W did not queue"
out=$(sh "$BH" focus); echo "$out" | grep -q "^release tickets waiting: 1 " && ok "box-hold focus counts the waiting release ticket" || bad "focus: $out"
# the 2 s is a minimum hold on the gated holder, not a race: a release ticket wrongly given a finite expiry (a 1 s
# mutant) exits 4 during it, while a slow/frozen host only stretches the elapsed time (the assertion is d >= 2).
sleep 2
touch "$T/go5"
wait "$pw"; rc=$?; d=$(( $(date +%s) - s ))
[ "$rc" = 0 ] && [ "$d" -ge 2 ] && ok "a release ticket with no BOX_HOLD_WAIT waited it out (rc 0 after ${d}s)" || bad "expiry: rc $rc ${d}s"
wait

# 6. split
reset; touch "$T/split"; export BOX_HOLD_SPLIT_FILE=$T/split
S() { BOX_HOLD_WHO="$1" sh "$BH" "$2" sh -c "$(job "$3" "$4")" 2>> "$T/err"; }
# N1 holds the NPU until N2 and RN are both queued (a release file, 30 s safety limit), and each step waits for the
# previous one to be TRUE rather than for a fixed time. Under a loaded ctest -j, N1's waiter could still be waiting
# when RN arrived 0.35 s later, and a release ticket rightly goes before a waiting lane ticket: main's CI at 351d4f10
# recorded "RN N1 N2" (a test timing assumption, not a box-hold fault).
hjob() { printf 'echo %s >> %q/order; i=0; while [ ! -e %q ] && [ "$i" -lt 300 ]; do sleep 0.1; i=$((i + 1)); done\n' "$1" "$T" "$2"; }
rm -f "$T/relN1"
S cl-g gpu G1 1.5 & until_true 'grep -qx G1 "$T/order"' || bad "SETUP: G1 did not start"
BOX_HOLD_WHO="cl-n n1" sh "$BH" npu sh -c "$(hjob N1 "$T/relN1")" 2>> "$T/err" &
until_true 'grep -qx N1 "$T/order"'                     # N1 has the NPU
BOX_HOLD_WHO="cl-n n2" sh "$BH" npu sh -c "$(job N2 0.2)" 2>> "$T/err" &
until_true 'queued "cl-n n2"'                            # the lane ticket queued first ...
BOX_HOLD_PRIORITY=release BOX_HOLD_WHO="cl-loom #3521 npu" sh "$BH" npu sh -c "$(job RN 0.2)" 2>> "$T/err" &
until_true 'queued "cl-loom #3521"'                      # ... and the release ticket behind it
touch "$T/relN1"
wait
o=$(awk '$1 ~ /^(N|RN)/ { printf "%s ", $1 }' "$T/order")
[ "$o" = "N1 RN N2 " ] && grep -q G1 "$T/order" && ok "split: the npu release ticket went before the npu lane's N2 ($o), the GPU ran its own lane" || bad "split release: $(order)"
export BOX_HOLD_SPLIT_FILE=$T/no-split

# 7. an older copy's focus-lane waiter
reset
# the older copy: this box-hold without the release kind (as v7.1: a 0-r- ticket is "ci" to it, no release-first rule)
sed -e 's|kind = (f ~ /^0-r-/) ? "rel" : |kind = |' "$BH" > "$T/bh-old"
grep -q '"rel"' "$T/bh-old" && grep -q 'kind = (f ~ /^0-r-/)' "$T/bh-old" && bad "could not derive the older copy"
# Each step waits for the previous one to be TRUE, as arms 6 and 8 do. With fixed sleeps a loaded runner let R2 queue
# before R1 (release tickets go by queue number, i.e. by arrival) or let A1's 1 s run end before both were queued, and
# the arm read "A1 R2 R1 A2" -- a scheduling artefact, not an older copy jumping anything (BACKLOG, hermes-review
# 12-14 01:0xZ, #4458's build run 49183310127). A1 now holds the box until all three waiters are queued.
rm -f "$T/relA1"
BOX_HOLD_WHO=cl-a sh "$BH" gpu sh -c "$(hjob A1 "$T/relA1")" 2>> "$T/err" &  # cl-a has the focus; A1 runs
until_true 'grep -qx A1 "$T/order"' || bad "A1 never ran (poll timed out)"
BOX_HOLD_WHO=cl-a sh "$T/bh-old" gpu sh -c "$(job A2 0.2)" 2>> "$T/err" &    # its next ticket, by the OLDER copy
until_true '[ "$(klass 1-)" -ge 1 ]' || bad "A2 never queued (poll timed out)"
REL "cl-hrxtest #3580 r1" R1 0.6 & until_true '[ "$(klass 0-r-)" -ge 1 ]' || bad "R1 never queued (poll timed out)"
REL "cl-loom #3521 r2" R2 0.2 & until_true '[ "$(klass 0-r-)" -ge 2 ]' || bad "R2 never queued (poll timed out)"
touch "$T/relA1"
wait
[ "$(order)" = "A1 R1 R2 A2 " ] && ok "an older copy's focus-lane waiter waits for every release ticket: $(order)" || bad "older copy jumped the release queue: $(order)"

# 8. CI and release alternate
reset
L cl-h H 1 & until_true 'grep -qx H "$T/order"'                               # a holder, so all three queue
# Poll for each ticket to BE in the queue instead of sleeping a fixed 0.15 s between launches. On a loaded CI runner
# C2 had not registered when R1 arrived, so the observed order was "H C2 R1 C1" and the arm failed on a scheduling
# artefact rather than on the rule it tests (BACKLOG, st-media 12-11, "release starved by CI: H C2 R1 C1").
# The order this arm asks about is the one it sets up -- C1, then R1, then C2 -- so each wait makes that order exact.
ci gpu sh -c "$(job C1 0.2)" & until_true '[ "$(ci_queued)" -ge 1 ]' || bad "C1 never queued (poll timed out)"
REL "cl-hrxtest #3580 r1" R1 0.2 & until_true '[ "$(klass 0-r-)" -ge 1 ]' || bad "R1 never queued (poll timed out)"
ci gpu sh -c "$(job C2 0.2)" & until_true '[ "$(ci_queued)" -ge 2 ]' || bad "C2 never queued (poll timed out)"
wait
[ "$(order)" = "H C1 R1 C2 " ] && ok "CI and release alternate: $(order) (a release ticket waits for at most one CI ticket)" || bad "release starved by CI: $(order)"

# 9. mixed copies: an older-copy release waiter + this copy's CI waiters must not wait for each other
reset
# the older copy: this box-hold with the head rule before the alternation (CI first whenever CI waits), and any v8.1
# marker renamed so it cannot pass for this copy
sed -e 's#if \[ -n "\$_rel" \]; then if \[ "\$_last" = priority \] || \[ -z "\$_ci" \]; then v6head=\$_rel; else v6head=\$_ci; fi#if [ -n "$_rel" ]; then v6head=${_ci:-$_rel}#' \
    -e 's/box-hold-v8\.1/box-hold-v8-pre-alternation/g' "$BH" > "$T/bh-prealt"
# the derivation must REMOVE the alternation (the old rule alone proves nothing: the gated copy keeps it as its fallback)
! grep -q 'then v6head=$_rel; else v6head=$_ci' "$T/bh-prealt" && grep -q 'v6head=${_ci:-$_rel}' "$T/bh-prealt" &&
    sh -n "$T/bh-prealt" || bad "could not derive the pre-alternation copy (has the head line changed? update the sed above)"
# polled, not slept, for the same reason as arm 7: under load H had not even started when the others queued ("C1 C2 R1 H")
rm -f "$T/relH"
BOX_HOLD_WHO=cl-h sh "$BH" gpu sh -c "$(hjob H "$T/relH")" 2>> "$T/err" &     # a holder, so all three queue
until_true 'grep -qx H "$T/order"' || bad "H never ran (poll timed out)"
ci gpu sh -c "$(job C1 0.2)" & until_true '[ "$(ci_queued)" -ge 1 ]' || bad "C1 never queued (poll timed out)"
BOX_HOLD_PRIORITY=release BOX_HOLD_WHO="cl-hrxtest #3580 r1" sh "$T/bh-prealt" gpu sh -c "$(job R1 0.2)" 2>> "$T/err" &
until_true '[ "$(klass 0-r-)" -ge 1 ]' || bad "R1 never queued (poll timed out)"
ci gpu sh -c "$(job C2 0.2)" & until_true '[ "$(ci_queued)" -ge 2 ]' || bad "C2 never queued (poll timed out)"
touch "$T/relH"
for _i in $(seq 1 100); do [ "$(wc -l < "$T/order")" -ge 4 ] && break; sleep 0.2; done     # all four, or 20 s
case "$(order)" in
    "H C1 C2 R1 "|"H C1 R1 C2 ") ok "mixed copies (older-copy release waiter, this copy's CI) do not stall: $(order)" ;;
    *) bad "mixed copies stalled: $(order)(an older-copy release waiter and this copy's CI waited for each other)"
       kill $(jobs -p) 2> /dev/null ;;
esac
wait

# until_true's contract, so the guards above cannot rot back into dead code: it must fail when the predicate never
# arrives and succeed when it does. Do not bound the failing arm's wall time: the 100 x 0.1 s poll loop still runs
# its 100 iterations, but a thermal freeze / loaded runner stretches wall time (ctest trust run2 saw 50 s) and the
# ctest timeout catches a loop that truly never returns.
until_true 'false' && bad "until_true returned success when the predicate never arrived" \
    || ok "until_true fails when the predicate never arrives (its 100-poll bound returns)"
until_true 'true' && ok "and returns 0 when the predicate does arrive" \
    || bad "until_true failed on a predicate that is already true"

[ "$fail" = 0 ] && echo "box_hold_release: PASS" || echo "box_hold_release: FAIL"
exit "$fail"
