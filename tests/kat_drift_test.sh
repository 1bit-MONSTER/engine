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
# tools/kat.py --drift-guard (engine#4185): the row's first case runs once more at the end, and its prompt-processing rate
# is compared with the one it read at the start of the same server session. A box that went two orders of magnitude slow
# inside the row (433 tok/s -> 4.83 tok/s, one process, one placement) must FAIL the row rather than be recorded as one.
#
# No device and no model: tests/fake_backend.py stands in for llama-server, its FAKE_PROMPT_PS_DROP_AFTER=N reports a
# 1/100 prompt rate from the (N+1)-th completion on, and N is chosen so the slow one is the canary itself.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

free_port() { python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'; }

start() { # $1 = extra env for the backend; echoes the port
    local port; port=$(free_port)
    env $1 python3 "$here/fake_backend.py" --port "$port" > "$scratch/fb-$port.log" 2>&1 &
    echo "$port"
}
scratch=$(mktemp -d)
trap 'pkill -f "fake_backend.py --port" 2>/dev/null; rm -rf "$scratch"' EXIT INT TERM

# 1. a steady server: both readings on the row, and the row is not failed *by the guard*
port=$(start "")
sleep 1
out=$(python3 "$here/../tools/kat.py" run --url "http://127.0.0.1:$port" --repeat 1 --no-cache-check --drift-guard 2>&1)
echo "$out" | grep -E "^drift|^PASS|^FAIL$" | head -3
check "the guard puts both rates and both ends on the row" '[[ "$out" == *"drift capital: prompt 500.0 -> 500.0 tok/s, decode 20.0 -> 20.0 tok/s"* ]]'
check "and a steady server is not called drifted" '[[ "$out" != *"drifted mid-row"* ]]' pkill -f "fake_backend.py --port $port" 2>/dev/null; sleep 0.3

# 2. the canary is the one that goes slow: 9 cases with --repeat 1 --no-cache-check, so the 10th completion is the repeat
port=$(start "FAKE_PROMPT_PS_DROP_AFTER=9")
sleep 1
out=$(python3 "$here/../tools/kat.py" run --url "http://127.0.0.1:$port" --repeat 1 --no-cache-check --drift-guard 2>&1)
rc=$?
echo "$out" | grep -E "^drift|^FAIL the box|^PASS$|^FAIL$" | head -4
check "a canary that came back slow is named" '[[ "$out" == *"drift capital: prompt 500.0 -> 5.0 tok/s"* ]]'
check "and the row fails with the reason, naming which rate fell" '[[ "$out" == *"FAIL the box drifted mid-row: capital read prompt 500.0 -> 5.0 tok/s"* ]]'
check "and says the collapse was in both closing samples" '[[ "$out" == *"sustained over both closing samples"* ]]'
check "exit status follows the row" '[ "$rc" -ne 0 ]'
pkill -f "fake_backend.py --port $port" 2>/dev/null

# 3. a DECODE-only collapse: prefill normal, decode 20 -> 2 tok/s on the closing samples. The row's own assertion is
# decode tok/s, so a guard that watched only prefill would pass this row (engine#4185 review, point 1).
port=$(start "FAKE_DECODE_PS_DROP_AFTER=9")
sleep 1
out=$(python3 "$here/../tools/kat.py" run --url "http://127.0.0.1:$port" --repeat 1 --no-cache-check --drift-guard 2>&1)
rc=$?
echo "$out" | grep -E "^drift|^FAIL the box" | head -2
check "a decode-only collapse is seen" '[[ "$out" == *"decode 20.0 -> 2.0 tok/s"* ]]'
check "and it fails the row by the rate that fell" '[[ "$out" == *"FAIL the box drifted mid-row: capital read decode 20.0 -> 2.0 tok/s"* ]]'
check "exit status follows it too" '[ "$rc" -ne 0 ]'
pkill -f "fake_backend.py --port $port" 2>/dev/null

# 4. a backend that reports no rate at all: "asked for the guard, got no rate" must FAIL the row, not record it as clean
# (engine#4185 review, point 2).
port=$(start "FAKE_NO_RATES=1")
sleep 1
out=$(python3 "$here/../tools/kat.py" run --url "http://127.0.0.1:$port" --repeat 1 --no-cache-check --no-logprobs \
      --drift-guard 2>&1)
rc=$?
echo "$out" | grep -E "^FAIL the drift guard" | head -1
check "a guard with no rate to compare fails the row" '[[ "$out" == *"FAIL the drift guard was asked for but capital reported no rate at either end"* ]]'
check "and does not record a clean row" '[ "$rc" -ne 0 ]'
pkill -f "fake_backend.py --port $port" 2>/dev/null

[ $fail = 0 ] && echo PASS || { echo FAIL; exit 1; }
