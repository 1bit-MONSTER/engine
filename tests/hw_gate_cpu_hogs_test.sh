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
# tests/hw_gate_cpu_hogs_test.sh -- the gate records who used the HOST CPU in the second before a GPU step (engine#4452
# attempt 5: a 3094 s ops kill with no record of the neighbour, no atop/sar/accounting, no dmesg, no grant log).
#
# The first version read `ps -o pcpu`, and the review (15:07Z) measured why that is wrong twice over: ps's pcpu is a
# LIFETIME AVERAGE (a 5 s burn then idle read 75.8 -> 18.2), and this box's ps is busybox, which has no --sort/-o pcpu.
# So the sampler reads /proc/<pid>/stat twice and reports the RATE over that interval; this drives both the pure delta
# (two synthetic snapshots) and the real snapshot (three fields per line).
set -u
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
script="$root/scripts/hw-gate.sh"
fails=0
chk() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3: want '$1', got '$2'"; fails=$((fails + 1)); fi; }

hogs_fn=$(awk '/^cpu_hogs\(\) \{/,/^\}/' "$script")
snap_fn=$(awk '/^cpu_snapshot\(\) \{/,/^\}/' "$script")
[ -n "$hogs_fn" ] && [ -n "$snap_fn" ] || { echo "FAIL cannot extract cpu_hogs/cpu_snapshot from $script" >&2; exit 1; }
eval "$hogs_fn"; eval "$snap_fn"

d=$(mktemp -d); trap 'rm -rf "$d"' EXIT
# t0/t1: "<pid> <ticks> <comm>"; a 200-tick delta over 1 s at CLK_TCK=100 is 200 %; a zero delta is not a hog
printf '100 500 llama-server\n200 100 idleone\n300 40 tiny\n' > "$d/t0"
printf '100 700 llama-server\n200 100 idleone\n300 45 tiny\n' > "$d/t1"
out=$(cpu_hogs "$d/t0" "$d/t1" 1 10)
chk 1 "$(printf '%s\n' "$out" | grep -c '^100 200.0 llama-server$')" "the RATE over the interval is the number (200 ticks/1 s at CLK_TCK 100 -> 200.0 %)"
chk 0 "$(printf '%s\n' "$out" | grep -c '^200 ')" "a process with no CPU in the interval is not listed (the lifetime-average bug)"
chk 0 "$(printf '%s\n' "$out" | grep -c '^300 ')" "a process under the threshold is not listed"
chk "" "$(cpu_hogs "$d/t0" "$d/t1" 1 500)" "nothing over the threshold -> nothing printed"
# the interval divides the delta: the same ticks over 2 s are half the rate
out2=$(cpu_hogs "$d/t0" "$d/t1" 2 10)
chk 1 "$(printf '%s\n' "$out2" | grep -c '^100 100.0 ')" "the interval divides the rate (200 ticks over 2 s -> 100.0 %)"

# the real snapshot reads /proc and prints three fields per line
cpu_snapshot "$d/real"
chk 1 "$([ -s "$d/real" ] && [ "$(awk '$1 !~ /^[0-9]+$/ || $2 !~ /^[0-9]+$/' "$d/real" | wc -l)" = 0 ] && echo 1 || echo 0)" \
    "cpu_snapshot prints a numeric pid and tick count for every /proc entry (comm may hold spaces: mt76-tx phy0)"
sleep 30 & sp=$!                       # a pid that cannot exit under the snapshot (our own shell's pid raced once)
cpu_snapshot "$d/real2"
chk 1 "$(awk -v me="$sp" '{ if ($1 == me) found = 1 } END { print (found ? 1 : 0) }' "$d/real2")" "and it includes a known live pid ($sp)"

# a process exiting between the glob and awk's open used to make awk FATAL on the missing path: the snapshot stopped
# at that pid, and in pid order that dropped the NEWEST processes (CI: 288 of 714 lines, the pid above gone). Churn
# short-lived children while snapshotting and the live pid must still be there every time.
( i=0; while [ "$i" -lt 200 ]; do i=$((i + 1)); /bin/true; done ) &
churn=$!
miss=0
for i in 1 2 3 4 5 6 7 8; do
    cpu_snapshot "$d/churn"
    grep -q "^$sp " "$d/churn" || miss=$((miss + 1))
done
wait "$churn" 2>/dev/null
chk 0 "$miss" "a pid that exits mid-scan does not truncate the snapshot (8 snapshots under churn, live pid $sp kept)"
kill "$sp" 2>/dev/null

# the wiring: gpu() samples before the step, the sample is over /proc (not ps), and the line labels the unit
grep -q 'cpu_before_step$' "$script" && echo "ok   gpu() calls cpu_before_step before the step" || { echo "FAIL gpu() does not call cpu_before_step"; fails=$((fails + 1)); }
chk 0 "$(grep -vE '^\s*#' "$script" | grep -cE 'ps -eo|--sort=-pcpu|ps -.*pcpu')" "no ps pcpu column is read in any live line (busybox has none, and it is a lifetime average)"
chk 1 "$(grep -c 'top CPU over the last' "$script")" "the printed line says it is a rate over the interval"

if [ "$fails" != 0 ]; then echo "hw_gate_cpu_hogs: $fails failure(s)"; exit 1; fi
echo "hw_gate_cpu_hogs: ok"
