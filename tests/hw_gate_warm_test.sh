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
# tests/hw_gate_warm_test.sh -- the gate pays the HRX kernel publication with a warm prefill BEFORE kat's 600 s requests.
#
# engine#4452 (measured 12-14 17:2x): the first big prefill after a pin rebuild publishes the kernel set inside the
# request. The same 3291-token prompt took 120.8 s (27.25 tok/s) once and 5.8 s (563.65 tok/s) warm; a cold enough
# publication outlived the client's 600 s and that is the 27B row's rc=124. One warm request, with its own longer
# budget, moves the publication out of kat and records how long it took.
set -u
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
script="$root/scripts/hw-gate.sh"
fails=0
chk() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3: want '$1', got '$2'"; fails=$((fails + 1)); fi; }

fn=$(awk '/^warm_prompt\(\) \{/,/^\}/' "$script")
[ -n "$fn" ] || { echo "FAIL cannot extract warm_prompt from $script" >&2; exit 1; }
eval "$fn"

p1=$(warm_prompt 13200)
p2=$(warm_prompt 13200)
chk 1 "$([ "${#p1}" -ge 13200 ] && echo 1 || echo 0)" "warm_prompt 13200 is at least 13200 characters (${#p1})"
chk 1 "$([ "$p1" = "$p2" ] && echo 1 || echo 0)" "deterministic: two calls are the same text"
chk 0 "$(printf '%s' "$p1" | LC_ALL=C grep -c '[\\"[:cntrl:]]')" "JSON-safe: no quote, backslash or control character"
chk 1 "$([ "$(warm_prompt 100 | wc -c)" -ge 100 ] && echo 1 || echo 0)" "the length argument is honoured (100 -> at least 100)"

# the request as the server will see it: valid JSON with the warm prompt in the user message
body=$(python3 - "$p1" <<'PY'
import json, sys
content = sys.argv[1]
print(json.dumps({"messages": [{"role": "user", "content": content}], "max_tokens": 1,
                  "temperature": 0, "cache_prompt": False}))
PY
)
chk 1 "$(printf '%s' "$body" | python3 -c 'import json,sys; b=json.load(sys.stdin); print(1 if len(b["messages"][0]["content"])>=13200 and b["max_tokens"]==1 and b["cache_prompt"] is False else 0)')" \
    "the warm body is valid JSON carrying the long prompt, max_tokens 1, cache_prompt false"

# wiring: inside the serve step, after the health check and before kat.py; with its own budget and a recorded duration
warm_ln=$(grep -n 'kernel publication pre-warm for \$name' "$script" | head -1 | cut -d: -f1)
health_ln=$(grep -n 'llama-server not ready after 600 s' "$script" | head -1 | cut -d: -f1)
kat_ln=$(grep -n 'tools/kat.py" check' "$script" | head -1 | cut -d: -f1)
drift_ln=$(grep -n 'Name three primary colors' "$script" | head -1 | cut -d: -f1)
chk 1 "$([ -n "$warm_ln" ] && [ "$health_ln" -lt "$warm_ln" ] && [ "$warm_ln" -lt "$kat_ln" ] && [ "$warm_ln" -lt "$drift_ln" ] && echo 1 || echo 0)" \
    "the pre-warm runs after health and before kat (and before the drift pair)"
chk 1 "$(grep -c 'HW_GATE_WARM_TIMEOUT_S:-1500' "$script")" "its client budget is its own (HW_GATE_WARM_TIMEOUT_S, default 1500 s, not kat's 600)"
chk 1 "$(grep -c 'warm-\$name-s' "$script")" "its duration is recorded (warm-<model>-s) beside t-<model>-loaded"

# engine#4452 (12-14): the warm's slot state makes the next long request nondeterministic on the HRX path (both pins,
# kat varied-1620w), so the warm is paid in one server and kat runs in a fresh one -- the kernels persist on disk.
chk 1 "$(grep -c '^serve_up() {' "$script")" "serve_up() starts the serve step's server and waits for /health"
warmln=$(grep -n 'kernel publication pre-warm for \$name' "$script" | head -1 | cut -d: -f1)
restartln=$(grep -n "restarting \$name's server after the pre-warm" "$script" | head -1 | cut -d: -f1)
katcheckln=$(grep -n 'tools/kat.py" check' "$script" | head -1 | cut -d: -f1)
chk 1 "$([ -n "$restartln" ] && [ "$warmln" -lt "$restartln" ] && [ "$restartln" -lt "$katcheckln" ] && echo 1 || echo 0)" \
    "after the pre-warm the server is restarted BEFORE kat (the warm is not run in the slot kat uses)"
chk 1 "$(awk -v r="$restartln" 'NR>=r && NR<=r+4 && /^ *serve_up *$/' "$script" | wc -l)" "and the restart calls serve_up (a fresh server)"
chk 2 "$(grep -c '^    serve_up$' "$script")" "serve_up is called twice: the warmed server and the fresh one kat runs on"
chk 1 "$(grep -c '^    : > "\$log"$' "$script")" "the server log is truncated once, before the warmed server starts"
chk 1 "$(grep -c 'pre-warm for \$name: \${warm_s}s, rc \$warm_rc' "$script")" "and named in the log with rc, so a failed warm says so"
warm_block=$(awk '/warm_t0=\$\(date \+%s\)/{f=1} f{print} /kernel publication pre-warm for \$name/{if(f) exit}' "$script")
chk 1 "$(printf '%s\n' "$warm_block" | grep -c '|| warm_rc=\$?')" "a warm failure lands in warm_rc, never in the row's rc (a note, not a FAIL)"

if [ "$fails" != 0 ]; then echo "hw_gate_warm: $fails failure(s)"; exit 1; fi
echo "hw_gate_warm: ok"
