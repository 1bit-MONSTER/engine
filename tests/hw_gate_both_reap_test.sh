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
# tests/hw_gate_both_reap_test.sh -- the gate's ticket covers BOTH devices, and the gate reaps its own leftovers.
#
# engine#4452 attempt 5: what slowed the gate 13x was host CPU shared with another process, and a lane that serves on the
# CPU (the coder) or drives the NPU shares those host threads too -- a gpu-only ticket did not exclude it. And a process
# the gate started must not outlive the run: a serve in D state / a cancelled job left 1bit and llama-server behind for
# the next box-hold "ended: N leftover" to kill.
#
# Hermetic: the shipped hold_acquire/reap_leftovers/own_descendants are extracted and driven against a stub box-hold and
# a sleep child; no device, no build.
set -u
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
gate=$root/scripts/hw-gate.sh
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
fails=0
ok() { echo "ok   $*"; }
bad() { echo "FAIL $*"; fails=$((fails + 1)); }

# 1. the default device is both, and the knob can restore gpu
grep -q '^BOX_HOLD_DEV=${HW_GATE_BOX_HOLD_DEV:-both}$' "$gate" && ok "the gate's ticket defaults to both devices" \
    || bad "BOX_HOLD_DEV does not default to both"
grep -q '"\$BOX_HOLD" "\$BOX_HOLD_DEV" timeout' "$gate" && ok "hold_acquire passes BOX_HOLD_DEV to box-hold" \
    || bad "hold_acquire does not use BOX_HOLD_DEV"

# 2. drive the shipped hold_acquire against a stub that records the device
cat > "$tmp/box-hold" <<'STUB'
#!/bin/sh
printf '%s\n' "$1" > "$STUBLOG"
shift
exec "$@"
STUB
chmod +x "$tmp/box-hold"
fn=$(awk '/^hold_acquire\(\) \{/,/^\}/' "$gate")
[ -n "$fn" ] || { echo "FAIL cannot extract hold_acquire from $gate" >&2; exit 1; }
: > "$tmp/dev.got"
STUBLOG="$tmp/dev.got" BOX_HOLD="$tmp/box-hold" BOX_HOLD_WAIT_S=1 HOLD_S=5 bash -c "
  eval \"\$(sed -n '/^BOX_HOLD_DEV=/p' $gate)\"
  $fn
  hold_acquire
  rc=\$?
  # release the holder so the stub exits
  rm -f \"\$HELD_DIR/keep\"; wait \"\$HELD_PID\" 2>/dev/null
  exit \$rc
" 2>/dev/null
dev=$(cat "$tmp/dev.got")
[ "$dev" = "both" ] && ok "hold_acquire asks box-hold for 'both' (stub recorded: $dev)" \
    || bad "hold_acquire asked for '${dev:-nothing}'"

# 3. reap_leftovers kills a child of this shell and says so
eval "$(awk '/^own_descendants\(\) \{/,/^\}/' "$gate")"
eval "$(awk '/^reap_leftovers\(\) \{/,/^\}/' "$gate")"
sleep 60 & child=$!
# event: the child is visible in /proc before the reap walks it (no fixed settle sleep)
for _i in $(seq 1 100); do [ -r "/proc/$child/stat" ] && break; sleep 0.05; done
said=$(reap_leftovers 2>&1)
# event: the child is gone (poll the process table; a fixed 0.5 s sleep raced a slow KILL/reap under load)
for _i in $(seq 1 200); do kill -0 "$child" 2> /dev/null || break; sleep 0.05; done
if kill -0 "$child" 2>/dev/null; then bad "reap_leftovers left its child alive ($child)"; else ok "reap_leftovers kills a leftover child"; fi
case "$said" in *"reaping leftover processes"*) ok "and names what it reaped: $(printf '%s' "$said" | head -1 | cut -c1-70)";;
  *) bad "reap_leftovers printed nothing: $said";; esac
[ -n "$(own_descendants $$)" ] && bad "own_descendants still lists the child" || ok "own_descendants empty after the reap"

# 4. own_descendants under child churn (st-review on #4487: awk on /proc/<pid>/stat argv is fatal on a vanished pid, END
# never runs, and the walk returned 0 pids 10 of 10; #4484 fixed cpu_snapshot the same way with cat | awk)
sleep 60 & churn_child=$!
( i=0; while [ "$i" -lt 300 ]; do i=$((i + 1)); /bin/true; done ) &
churn=$!
miss=0
for i in 1 2 3 4 5 6 7 8 9 10; do
    own_descendants $$ | grep -q "^$churn_child$" || miss=$((miss + 1))
done
wait "$churn" 2>/dev/null
[ "$miss" = 0 ] && ok "own_descendants lists the live child in every one of 10 walks under churn ($churn_child)" \
    || bad "own_descendants missed the live child in $miss of 10 walks under churn"
kill "$churn_child" 2>/dev/null; wait "$churn_child" 2>/dev/null

# 5. the exit trap: hold_release BEFORE reap_leftovers -- the gate's own holder (HELD_PID, $! of hold_acquire) is a
# direct child of the gate, so reaping first killed the live holder every run (st-review: hold_acquire rc=0
# HELD_PID=2806423, then "reaping leftover processes: 2806423 timeout; ...")
grep -q "trap 'hold_release; release_token; reap_leftovers' EXIT" "$gate" && ok "the EXIT trap releases the ticket before reaping" \
    || bad "the EXIT trap does not release the ticket before reaping"
# and the order is behaviourally right: hold_acquire -> hold_release -> reap_leftovers leaves nothing of the holder to name
fn_ha=$(awk '/^hold_acquire\(\) \{/,/^\}/' "$gate")
fn_hr=$(awk '/^hold_release\(\) \{/,/^\}/' "$gate")
[ -n "$fn_ha" ] && [ -n "$fn_hr" ] || { echo "FAIL cannot extract hold_acquire/hold_release" >&2; exit 1; }
fn_od=$(awk '/^own_descendants\(\) \{/,/^\}/' "$gate")
fn_rl=$(awk '/^reap_leftovers\(\) \{/,/^\}/' "$gate")
held_out=$(STUBLOG=/dev/null BOX_HOLD="$tmp/box-hold" BOX_HOLD_WAIT_S=1 HOLD_S=60 bash -c "
  eval \"\$(sed -n '/^BOX_HOLD_DEV=/p' $gate)\"
  $fn_od
  $fn_rl
  $fn_ha
  $fn_hr
  hold_acquire >/dev/null 2>&1 || exit 9
  hp=\$HELD_PID
  hold_release
  killed=\$(kill -0 \"\$hp\" 2>/dev/null && echo alive || echo gone)
  reap_leftovers > \"$tmp/reap.out\" 2>&1   # not in $( ): a subshell would be its own leftover
  [ -s \"$tmp/reap.out\" ] || : > \"$tmp/reap.out\"
  r=\$(cat \"$tmp/reap.out\")
  [ -z \"\$r\" ] || { printf 'reap-said: %s' \"\$r\"; exit 8; }
  printf '%s %s' \"\$killed\" \"\$(grep -q -- \"\$hp\" \"$tmp/reap.out\" && echo named || echo not-named)\"
" 2>/dev/null)
case "$held_out" in "gone not-named") ok "hold_release stops the holder itself and reap_leftovers has nothing of it to kill ($held_out)";;
  *) bad "trap order: holder state after hold_release+reap_leftovers = '${held_out:-<empty>}'";; esac

if [ "$fails" != 0 ]; then echo "hw_gate_both_reap: $fails failure(s)"; exit 1; fi
echo "hw_gate_both_reap: ok"
