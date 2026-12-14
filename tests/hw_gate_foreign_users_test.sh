#!/bin/bash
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
# tests/hw_gate_foreign_users_test.sh -- the gate must NAME a foreign device/coder user, and never itself.
#
# engine#4452: three red hw_gate runs, a different row stalling each time, because a lane `llama-server` on HRX0 or a
# 30B CPU coder on :8090 was live while the gate held its ticket. box-hold excludes jobs that also take a ticket; it
# cannot exclude a server started outside one. `foreign_device_users` is the filter that turns `pgrep -af` output into
# "who else is here", and this pins its three decisions: our own pid chain is never reported, the two real shapes are,
# and an unrelated process is not.
#
# The function is extracted from the real script (repo rule), so this test cannot pass on stale text.
set -u
root=${1:-.}
script="$root/scripts/hw-gate.sh"
fails=0
chk() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3: want '$1', got '$2'"; fails=$((fails + 1)); fi; }

fn=$(awk '/^foreign_device_users\(\)/,/^}/' "$script")
[ -n "$fn" ] || { echo "FAIL cannot extract foreign_device_users from $script" >&2; exit 1; }
eval "$fn"

# the gate's own child (777's ppid is the gate, 100) is in the tree, exactly as descendant_pids() supplies it
self="100 99 777"
lines=(
  "100 /usr/bin/1bit serve -m m.gguf --device HRX0 -ngl 99"
  "99  /bin/sh box-hold gpu scripts/hw-gate.sh"
  "777 /data/x/bin/llama-server -m m.gguf --device HRX0 -ngl 99"
  "4242 /data/dev/x/hrxprof/bin/llama-server -m m.gguf --device HRX0 -ngl 99"
  "4848 /opt/1bit-package/1bit/hrx/llama/bin/llama-server -m coder.gguf --host 127.0.0.1 --port 48883 -ngl 0 -c 65536"
  "4343 /opt/1bit-package/1bit serve -m coder.gguf --device cpu --port 8090"
  "4444 /usr/bin/python3 tools/kat.py check --url http://127.0.0.1:18471"
  "4545 nginx --port 8090"
)
out=$(for l in "${lines[@]}"; do printf '%s\n' "$l"; done | foreign_device_users "$self")

chk 0 "$(printf '%s\n' "$out" | grep -c '^100 \|^99 \|^777 ')" "the gate's own pid chain AND its own servers are never named"
chk 1 "$(printf '%s\n' "$out" | grep -c '^4848 ')" "a CPU coder that is not on :8090 (-ngl 0) is named"
chk 1 "$(printf '%s\n' "$out" | grep -c '^4242 ')" "a foreign HRX0 server is named"
chk 1 "$(printf '%s\n' "$out" | grep -c '^4343 ')" "a foreign :8090 coder is named"
chk 1 "$(printf '%s\n' "$out" | grep -c '^4545 ')" "another :8090 listener is named (port is port)"
chk 0 "$(printf '%s\n' "$out" | grep -c '^4444 ')" "an unrelated process is not"

# #4476 review (17:00Z): the normal step path invokes cool() as a `$0 --cool` CHILD (scripts/hw-gate.sh:841). Inside
# that child $$ is the child, not the gate, so a tree rooted at $$ cannot see the gate's own servers (siblings of the
# child) and names them as foreign on every step. gpu() now exports HW_GATE_SELF=$$ (the gate pid) and cool() roots the
# tree there; both halves and the behaviour are pinned.
chk 1 "$(grep -c 'export HW_GATE_SELF=\$\$' "$script")" "gpu() hands the gate pid to the --cool child"
chk 1 "$(grep -c 'root=${HW_GATE_SELF:-' "$script")" "cool() roots the foreign-user tree at HW_GATE_SELF"
sib_lines="777 /x/llama-server --device HRX0 -ngl 99
888 /x/llama-server --device HRX0 -ngl 99
999 /x/llama-server --device HRX0 -ngl 99"
chk 0 "$(printf '%s\n' "$sib_lines" | foreign_device_users "100 100 777 888 999" | grep -c .)" "a gate-rooted tree excludes the gate's own servers (siblings of the --cool child)"
chk 3 "$(printf '%s\n' "$sib_lines" | foreign_device_users "200 100 555" | grep -c .)" "the old child-rooted tree named all three (the bug this fixes)"

if [ "$fails" != 0 ]; then echo "hw_gate_foreign_users: $fails failure(s)"; exit 1; fi
echo "hw_gate_foreign_users: ok"
