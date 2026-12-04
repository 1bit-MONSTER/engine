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
# tests/box_hold_day0_test.sh -- box-hold's DAY0 class (owner 2026-12-04, day-0 model support): stub jobs on a private
# BOX_HOLD_DIR and a private launch list (BOX_HOLD_DAY0_CONF), no device:
#   1. a day0 ticket runs before every lane ticket (the focus lane's queued one too), after the running ticket ends
#   2. it is queued as a release-class ticket (0-r-), the same queue kind every waiter copy already orders
#   3. honoured: "day0" as a word (space- or dash-delimited) + a LISTED launch issue, from any lane
#   4. refused (queued as a lane ticket, reported): no day0 word, "today0"/"day01", an unlisted issue, a launch whose
#      line is commented out, no issue number, no label, no list file
set -uo pipefail
BH=${1:?usage: box_hold_day0_test.sh <box-hold>}
T=$(mktemp -d) || exit 1
trap 'kill $(jobs -p) 2> /dev/null; rm -rf "${T:?}" 2> /dev/null' EXIT
unset GITHUB_ACTIONS BOX_HOLD_WAIT BOX_HOLD_PRIORITY BOX_HOLD_WHO
export BOX_HOLD_DIR=$T/locks BOX_HOLD_POLL=0.2 BOX_HOLD_FOCUS_GRACE=1 BOX_HOLD_SPLIT_FILE=$T/no-split \
       BOX_HOLD_DAY0_CONF=$T/day0.conf BOX_HOLD_RELEASE_CONF=$T/rel.conf
# T0s relative to NOW, so the fixture does not expire: 3790 fresh (today), 3792 fresh in the ISO form, 3793 stale (100 h
# ago), 3794 an unreadable T0, 3795 no T0 (honoured until removed), 3791 commented out
TODAY=$(date -u +%F); ISO=$(date -u -d '-2 hours' +%FT%H:%MZ); OLD=$(date -u -d '-100 hours' +%FT%H:%MZ)
printf '# active launches\n3790 Qwen/Qwen4-35B-A3B %s\n3792 org/iso-launch %s\n3793 org/stale-launch %s\n3794 org/bad-t0 not-a-date\n3795 org/no-t0\n# 3791 org/old-launch (done)\n' \
    "$TODAY" "$ISO" "$OLD" > "$T/day0.conf"; : > "$T/rel.conf"
fail=0; ok() { echo "ok   $*"; }; bad() { echo "FAIL $*"; fail=1; }
job() { printf 'if [ -e %q/busy ]; then echo overlap >> %q/overlap; fi; touch %q/busy; echo %s >> %q/order; sleep %s; rm -f %q/busy\n' "$T" "$T" "$T" "$1" "$T" "$2" "$T"; }
L() { BOX_HOLD_WHO="$1" sh "$BH" gpu sh -c "$(job "$2" "${3:-0.2}")" 2>> "$T/err"; }
D0() { BOX_HOLD_PRIORITY=day0 BOX_HOLD_WHO="$1" sh "$BH" gpu sh -c "$(job "$2" "${3:-0.2}")" 2>> "$T/err"; }
reset() { : > "$T/order"; : > "$T/err"; rm -f "$T/overlap"; mkdir -p "$T/locks"; for f in box-focus box-running box-focus-done box-last; do : > "$T/locks/$f"; done; rm -rf "${T:?}/locks/queue"; }
order() { tr '\n' ' ' < "$T/order"; }
klass() { ls "$T/locks/queue" 2> /dev/null | awk -v p="$1" 'index($0, p) == 1' | wc -l; }

# 1. order: a day0 ticket goes before the focus lane's next ticket and another lane's
reset
L cl-a A1 1.2 & sleep 0.3                                  # cl-a has the focus; A1 runs
L cl-a A2 & sleep 0.15; L cl-b B1 & sleep 0.15             # its next ticket and another lane wait
D0 "cl-hyperloom day0 #3790 qwen4" D1 & sleep 0.15
wait
[ "$(order)" = "A1 D1 A2 B1 " ] && ok "day0 before every lane ticket, the focus lane's too: $(order)" || bad "order: $(order)"
[ ! -e "$T/overlap" ] && ok "  ... the running lane ticket was not cut" || bad "overlap"

# 2. queued as a release-class ticket
reset
L cl-h H 1.5 & sleep 0.3
D0 "cl-hf-day0 #3790 ladder" X 0.1 & sleep 0.5
[ "$(klass 0-r-)" = 1 ] && ok "a day0 ticket is queued as 0-r- (the release queue kind)" || bad "queue: $(ls "$T/locks/queue")"
wait

# 3. honoured
reset
for who in "cl-hyperloom day0 #3790 qwen4" "cl-hf-day0 #3790" "pi-qwen4 day0-probe #3790" "day0 #3790"; do D0 "$who" X 0.1; done
grep -q "ignored" "$T/err" && bad "an allowed label was refused: $(cat "$T/err")" || ok "honoured: day0 as a word (space/dash) + a listed launch, any lane"

# 4. refused
reset
L cl-h H 4 & sleep 0.3                                     # a holder, so the refused tickets queue
# six different lanes: box-hold queues at most BOX_HOLD_LANE_MAX (2) tickets per lane while another lane has the focus
for who in "cl-r1 #3790 no-word" "cl-r2 today0 #3790" "cl-r3 day01 #3790" "cl-r4 day0 #9999 unlisted" "cl-r5 day0 #3791 commented-out" "cl-r6 day0 no-issue"; do
    D0 "$who" X 0.1 & sleep 0.2; done
sleep 1.2; r=$(klass 0-r-); l=$(klass 1-)   # a waiter takes ~0.5 s to file its ticket
[ "$r" = 0 ] && [ "$l" -ge 6 ] && ok "refused: no day0 word, today0, day01, unlisted, commented-out, no issue -> lanes ($l), none in the priority queue" || bad "refused: 0-r-=$r 1-=$l"
[ "$(grep -c "BOX_HOLD_PRIORITY=day0 ignored" "$T/err")" -ge 6 ] && ok "  ... each reported on stderr" || bad "not reported: $(cat "$T/err")"
grep -q "day0 class: only labels" "$T/locks/box-hold.log" && ok "  ... and in box-hold.log" || bad "box-hold.log: $(cat "$T/locks/box-hold.log" 2> /dev/null)"
wait
( unset BOX_HOLD_WHO; BOX_HOLD_PRIORITY=day0 sh "$BH" gpu true 2> "$T/e5" ); grep -q "ignored" "$T/e5" && ok "no label: refused" || bad "no label: $(cat "$T/e5")"
( BOX_HOLD_DAY0_CONF=$T/missing BOX_HOLD_PRIORITY=day0 BOX_HOLD_WHO="cl-hf day0 #3790" sh "$BH" gpu true 2> "$T/e6" ); grep -q "ignored" "$T/e6" && ok "no list file: refused" || bad "no list file: $(cat "$T/e6")"

# 5. the T0 window (review cl-kernel, #3784): fresh T0 (date or ISO) and no T0 honoured; stale or unreadable T0 refused
reset
for who in "cl-x day0 #3792 iso" "cl-x day0 #3795 no-t0"; do D0 "$who" X 0.1; done
grep -q "ignored" "$T/err" && bad "fresh ISO T0 / no T0 refused: $(cat "$T/err")" || ok "T0 window: a fresh ISO T0 and a line without T0 are honoured"
reset
L cl-h H 3 & sleep 0.3
D0 "cl-s1 day0 #3793 stale" X 0.1 & sleep 0.2; D0 "cl-s2 day0 #3794 bad" X 0.1 & sleep 1.2
[ "$(klass 0-r-)" = 0 ] && [ "$(klass 1-)" -ge 2 ] && ok "T0 window: a stale T0 and an unreadable T0 are refused (queued as lanes)" || bad "stale/bad: 0-r-=$(klass 0-r-)"
grep -q "past its 72 h day-0 window (T0 $OLD): renew or remove its line" "$T/err" && ok "  ... stale: 'past its 72 h day-0 window ... renew or remove'" || bad "stale message: $(cat "$T/err")"
grep -q "launch #3794 has a T0 ('not-a-date') that is not a UTC date or time: renew or remove" "$T/err" && ok "  ... unreadable: names the T0" || bad "bad-T0 message: $(cat "$T/err")"
wait
# a future T0 (a year typo) is refused; 30 min ahead is clock skew and honoured (review cl-kernel #3784)
NEXT=$(date -u -d '+1 year' +%F); SOON=$(date -u -d '+30 minutes' +%FT%H:%MZ)
printf '3796 org/typo %s\n3797 org/skew %s\n' "$NEXT" "$SOON" >> "$T/day0.conf"
( BOX_HOLD_PRIORITY=day0 BOX_HOLD_WHO="cl-x day0 #3796 typo" sh "$BH" gpu true 2> "$T/e8" ); grep -q "launch #3796 has a T0 in the future ($NEXT): fix or remove" "$T/e8" && ok "T0 window: a T0 next year is refused ('fix or remove')" || bad "future T0: $(cat "$T/e8")"
( BOX_HOLD_PRIORITY=day0 BOX_HOLD_WHO="cl-x day0 #3797 skew" sh "$BH" gpu true 2> "$T/e9" ); grep -q "ignored" "$T/e9" && bad "30 min skew refused: $(cat "$T/e9")" || ok "T0 window: a T0 30 min ahead (clock skew) is honoured"
# a list whose last line has no trailing newline is still read
printf '3798 org/no-newline %s' "$(date -u +%F)" > "$T/nonl.conf"
( BOX_HOLD_DAY0_CONF=$T/nonl.conf BOX_HOLD_PRIORITY=day0 BOX_HOLD_WHO="cl-x day0 #3798" sh "$BH" gpu true 2> "$T/e10" ); grep -q "ignored" "$T/e10" && bad "last line without newline not read: $(cat "$T/e10")" || ok "a last line without a trailing newline is read"
( BOX_HOLD_DAY0_HOURS=1 BOX_HOLD_PRIORITY=day0 BOX_HOLD_WHO="cl-x day0 #3792 iso" sh "$BH" gpu true 2> "$T/e7" ); grep -q "past its 1 h day-0 window" "$T/e7" && ok "BOX_HOLD_DAY0_HOURS narrows the window (a 2 h old T0 is past 1 h)" || bad "hours knob: $(cat "$T/e7")"

echo "box_hold_day0_test: $([ $fail = 0 ] && echo ok || echo FAIL)"
exit $fail
