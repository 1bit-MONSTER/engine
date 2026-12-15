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
# tests/hw_gate_step_keepalive_test.sh -- one hrx-keepalive for EVERY device step, ops included (engine#4452, 12-15
# 10:25 AST): test-backend-ops is not a llama-server / 1bit serve process, so the server-beside keep-alive of #4513
# did not exist during ops; the fixed console TUI probes the GPU every 120 s on a box with no server, which is the
# publication stall. gpu() now starts keepalive_up for the step's own pid and reaps it with keepalive_down.
set -u
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
script="$root/scripts/hw-gate.sh"
fails=0
chk() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3: want '$1', got '$2'"; fails=$((fails + 1)); fi; }

up=$(awk '/^keepalive_up\(\) \{/,/^\}/' "$script")
down=$(awk '/^keepalive_down\(\) \{/,/^\}/' "$script")
[ -n "$up" ] && [ -n "$down" ] || { echo "FAIL cannot extract keepalive_up/keepalive_down" >&2; exit 1; }

d=$(mktemp -d); trap 'rm -rf "$d"' EXIT

# ---- 1. wiring in gpu(): start -> wait -> down, around the step's own pid --------------------------------
gbody=$(awk '/^gpu\(\) \{/,/^\}/' "$script")
chk 1 "$(printf '%s\n' "$gbody" | grep -cE '^    HW_GATE_COOLED=1 "\$\{ticket\[@\]\}" .* &$')" "gpu() backgrounds the step so its pid can be watched"
chk 1 "$(printf '%s\n' "$gbody" | grep -c '^    local step_pid=\$!$')" "and captures it as step_pid"
chk 1 "$(printf '%s\n' "$gbody" | grep -c '^    keepalive_up "\$step_pid" "\$step_tag"$')" "keepalive_up watches the step pid"
chk 1 "$(printf '%s\n' "$gbody" | grep -c '^    wait "\$step_pid"; rc=\$?$')" "the step is waited on, its status kept in rc"
chk 1 "$(printf '%s\n' "$gbody" | grep -c '^    keepalive_down$')" "keepalive_down reaps it after the step"
o_up=$(printf '%s\n' "$gbody" | grep -n '^    keepalive_up ' | cut -d: -f1)
o_wait=$(printf '%s\n' "$gbody" | grep -n '^    wait "\$step_pid"' | cut -d: -f1)
o_down=$(printf '%s\n' "$gbody" | grep -n '^    keepalive_down$' | cut -d: -f1)
chk 1 "$([ -n "$o_up" ] && [ "$o_up" -lt "$o_wait" ] && [ "$o_wait" -lt "$o_down" ] && echo 1 || echo 0)" "order: up -> wait -> down"
chk 0 "$(awk '/^serve_up\(\) \{/,/^\}/' "$script" | grep -c '^    keepalive_up')" "serve_up has no keepalive of its own (one per step, in gpu())"

# ---- 2. driven: the stub keepalive and the two helpers --------------------------------------------------
mkdir -p "$d/out" "$d/bin"
cat > "$d/out/hrx-keepalive" <<'STUB'
#!/bin/sh
printf '%s\n' "$*" >> "$KA_LOG"
echo $$ > "$KA_PIDFILE"
trap 'exit 0' TERM
while :; do sleep 1; done
STUB
chmod +x "$d/out/hrx-keepalive"
eval "$up"; eval "$down"

export KA_LOG="$d/args" KA_PIDFILE="$d/pid"
OUT="$d/out" BIN="$d/bin" ROOT="$root" HW_GATE_HRX_KEEPALIVE=1
sleep 30 & watch=$!
keepalive_up "$watch" "ops"
ka=$KEEPALIVE_PID
sleep 0.4
chk 1 "$([ -n "$ka" ] && kill -0 "$ka" 2>/dev/null && echo 1 || echo 0)" "the keepalive runs while the step runs"
chk "--lib-dir $d/bin --watch $watch" "$(cat "$d/args" 2>/dev/null)" "it is given --lib-dir \$BIN and --watch <step pid>"
keepalive_down
sleep 0.3
chk 0 "$(kill -0 "$ka" 2>/dev/null && echo 1 || echo 0)" "keepalive_down ends it (nothing left on HRX0)"
chk "" "$KEEPALIVE_PID" "and clears KEEPALIVE_PID"
kill "$watch" 2>/dev/null; wait "$watch" 2>/dev/null

# HW_GATE_HRX_KEEPALIVE=0: no process at all
: > "$d/args"
HW_GATE_HRX_KEEPALIVE=0 keepalive_up 1 "off"
chk "" "$KEEPALIVE_PID" "HW_GATE_HRX_KEEPALIVE=0 starts nothing"
chk 0 "$(wc -c < "$d/args" | tr -d ' ')" "and runs no stub"

# no BIN dir: said, not started
HW_GATE_HRX_KEEPALIVE=1 BIN="$d/nope" keepalive_up 1 "nobin" 2> "$d/nobin.err"
chk "" "$KEEPALIVE_PID" "a missing BIN dir starts nothing"
chk 1 "$(grep -c 'no BIN dir for hrx-keepalive' "$d/nobin.err")" "and says why"

# a keepalive that cannot build: reported, step proceeds, no process
mkdir -p "$d/out2"
CC=/bin/false OUT="$d/out2" BIN="$d/bin" HW_GATE_HRX_KEEPALIVE=1 keepalive_up 1 "nobuild" 2> "$d/nobuild.err"
chk "" "$KEEPALIVE_PID" "a keepalive that does not build starts nothing"
chk 1 "$(grep -c 'hrx-keepalive did not build' "$d/nobuild.err")" "and the log says so"

if [ "$fails" != 0 ]; then echo "hw_gate_step_keepalive: $fails failure(s)"; exit 1; fi
echo "hw_gate_step_keepalive: ok"
