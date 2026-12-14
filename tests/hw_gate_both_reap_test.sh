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
sleep 0.2
said=$(reap_leftovers 2>&1)
sleep 0.5
if kill -0 "$child" 2>/dev/null; then bad "reap_leftovers left its child alive ($child)"; else ok "reap_leftovers kills a leftover child"; fi
case "$said" in *"reaping leftover processes"*) ok "and names what it reaped: $(printf '%s' "$said" | head -1 | cut -c1-70)";;
  *) bad "reap_leftovers printed nothing: $said";; esac
[ -n "$(own_descendants $$)" ] && bad "own_descendants still lists the child" || ok "own_descendants empty after the reap"

# 4. the exit trap runs it
grep -q "trap 'reap_leftovers; release_token; hold_release' EXIT" "$gate" && ok "the EXIT trap calls reap_leftovers" \
    || bad "reap_leftovers is not in the EXIT trap"

if [ "$fails" != 0 ]; then echo "hw_gate_both_reap: $fails failure(s)"; exit 1; fi
echo "hw_gate_both_reap: ok"
