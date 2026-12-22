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
# engine#3875: when a client hangs up on a Loom request before its first byte, `1bit serve` frees loom-serve's slot
# within ONEBIT_LOOM_CANCEL_SECS (default 10 s), by killing the loom-serve child and starting it again. The test needs
# no GPU. tests/fake_loom_serve.py stands in for loom-serve, with FAKE_LOOM_PREFILL_SECS=300: a long prompt holds the
# one slot for 300 s and does not look at its connection, as the 9 cards of #3875 did.
#   - streamed and non-streamed: the client hangs up 2 s into a long prompt; the next request is answered well
#     inside 60 s (the issue's bar), the old loom-serve pid is gone and serve says why it restarted it;
#   - a slot that frees by itself (a 3 s prefill) is NOT restarted: the probe sees it free;
#   - another client's request that was in flight before the hang-up (review of #3895) is never killed: the restart
#     waits for it;
#   - a request that started after the hang-up and is being served is never killed either: serve restarts loom-serve
#     only when loom-serve's own inventory (GET /v1/requests) shows it is serving the given-up request and nothing else;
#   - a loom-serve without that inventory is not restarted (the known limit), and serve says so;
#   - the control: with ONEBIT_LOOM_CANCEL_SECS=0 the next request is still waiting 8 s later, so the restart above
#     is what freed the slot.
#
# usage: tests/loom_cancel.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: loom_cancel.sh path/to/1bit}
here=$(cd "$(dirname "$0")" && pwd)
. "$here/serve_port.sh"
scratch=$(mktemp -d)
pid=
cleanup() {
    [ -n "$pid" ] && { kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; }
    # fake children of a killed serve die by PDEATHSIG; any left over are ours by pid, never by name
    [ -s "$scratch/pids" ] && while read -r p; do kill -9 "$p" 2>/dev/null; done <"$scratch/pids"
    rm -rf "$scratch"
}
trap cleanup EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

python3 - "$scratch" <<'PY'
import struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
kv = [s("general.architecture") + struct.pack("<I", 8) + s("llama")]
open(sys.argv[1] + "/plain.gguf", "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))
PY
mkdir -p "$scratch/cards/q"
echo '{"schema_version": 1, "model": {"id": "Org/Plain-Loom"}, "presets": {"chat": {"service": "chat"}}}' >"$scratch/cards/q/model.json"
cat >"$scratch/routes.json" <<EOF
{"routes": [{"id": "plain-by-name", "card": "q", "gate": "test", "preset": "chat", "match": {"model": ["plain"]}}]}
EOF
long=$(python3 -c 'print("word " * 2000)')   # 10000 characters: over FAKE_LOOM_PREFILL_MIN (4096)
export FAKE_LOOM_PIDS="$scratch/pids"

start() {  # <log>: serve in the background on port 0; sets pid and api
    local log=$1
    "$bin" serve --port 0 -m "$scratch/plain.gguf" --loom-routes "$scratch/routes.json" --loom-serve "$here/fake_loom_serve.py" \
        --llama-server "$here/fake_backend.py" --loom-cards "$scratch/cards" >"$log" 2>&1 &
    pid=$!
    local port
    port=$(serve_port_wait "$log" "$pid" 120) || { echo "FAIL serve never became ready"; cat "$log"; fail=1; return 1; }
    api="http://127.0.0.1:$port"
}
stop() { [ -n "$pid" ] && { kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; }; pid=; }
abandon() {  # <stream true|false>: send the long prompt and hang up after 2 s
    curl -s --max-time 2 -o /dev/null "$api/v1/chat/completions" -H 'Content-Type: application/json' \
        -d "{\"model\": \"plain\", \"stream\": $1, \"messages\": [{\"role\": \"user\", \"content\": \"$long\"}]}"
    true
}
wait_loom_active() {  # <serve log>: event wait (20 s deadline) until the fake loom-serve lists an active request
    local log=$1 port i=0 body
    port=$(sed -n 's/.*"event": "ready", "address": "127.0.0.1:\([0-9]*\)".*/\1/p' "$log" | tail -1)
    [ -n "$port" ] || return 1
    while [ "$i" -lt 200 ]; do
        body=$(curl -s -m 2 -H 'X-Loom-Model: Org/Plain-Loom' "http://127.0.0.1:$port/v1/requests" 2>/dev/null) || body=
        case $body in *'"phase": "active"'*) return 0 ;; esac
        sleep 0.1; i=$((i + 1))
    done
    return 1
}
# seconds from now until a short chat is answered, retrying a 502/503 as a client would; "none" past <limit> s
next_answer() {
    python3 - "$api" "$1" <<'PY'
import json, sys, time, urllib.request, urllib.error
api, limit = sys.argv[1], float(sys.argv[2])
t0 = time.time()
body = json.dumps({"model": "plain", "messages": [{"role": "user", "content": "hi"}]}).encode()
while time.time() - t0 < limit:
    try:
        left = max(0.5, limit - (time.time() - t0))
        req = urllib.request.Request(api + "/v1/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=left) as r:
            if "Paris" in r.read().decode():
                print(f"{time.time() - t0:.1f}")
                sys.exit(0)
    except urllib.error.HTTPError as e:
        if e.code not in (502, 503):
            print(f"HTTP{e.code}")
            sys.exit(0)
    except Exception:
        pass
    time.sleep(0.5)
print("none")
PY
}
under() { [ "$1" != none ] && [ "${1#HTTP}" = "$1" ] && python3 -c "import sys; sys.exit(not float(sys.argv[1]) < float(sys.argv[2]))" "$1" "$2"; }
wait_log() {  # <log> <regex>: bounded event wait (10 s) for a serve log line instead of a settle sleep
    local i=0
    while [ "$i" -lt 100 ]; do grep -qE "$2" "$1" 2>/dev/null && return 0; sleep 0.1; i=$((i + 1)); done
    return 1
}

# --- the restart: streamed, then non-streamed ------------------------------------------------------------------------
export FAKE_LOOM_PREFILL_SECS=300
if ONEBIT_LOOM_CANCEL_SECS=3 start "$scratch/on.log"; then
    check "serve says the cancel deadline it runs with" 'grep -q "gets 3 s to free loom-serve.s slot" "$scratch/on.log"'
    first=$(head -1 "$scratch/pids")
    abandon true
    t=$(next_answer 60)
    check "streamed: after the client hangs up mid-prefill, the next request is answered in under 60 s (${t} s)" 'under "$t" 60'
    check "serve says it killed loom-serve and why" \
        'grep -q "loom route: the client hung up before the first byte; loom-serve (pid $first) has not freed its slot" "$scratch/on.log"'
    check "and that it is back (pid $first -> new)" 'grep -q "loom-serve restarted (pid $first -> [0-9]*)" "$scratch/on.log"'
    check "the old loom-serve is gone" '! kill -0 "$first" 2>/dev/null'
    check "/health is 200 after the restart" '[ "$(curl -s -o /dev/null -w "%{http_code}" "$api/health")" = 200 ]'
    second=$(sed -n 2p "$scratch/pids")
    abandon false
    t=$(next_answer 60)
    check "non-streamed: the same, in under 60 s (${t} s)" 'under "$t" 60'
    check "serve says the client hung up before the reply, and restarted pid $second" \
        'grep -q "the client hung up before the reply; loom-serve (pid $second) has not freed" "$scratch/on.log" &&
         grep -q "loom-serve restarted (pid $second -> [0-9]*)" "$scratch/on.log"'
    check "serve is still the same process" 'kill -0 "$pid" 2>/dev/null'
    stop
fi

# --- a slot that frees by itself is left alone -----------------------------------------------------------------------
: >"$scratch/pids"
export FAKE_LOOM_PREFILL_SECS=3
if ONEBIT_LOOM_CANCEL_SECS=8 start "$scratch/free.log"; then
    abandon true
    t=$(next_answer 30)
    check "a 3 s prefill: the next request is answered (${t} s)" 'under "$t" 30'
    wait_log "$scratch/free.log" "took the next request .* later: its slot is free" || true
    check "serve saw the slot free and did not restart loom-serve" \
        'grep -q "took the next request .* later: its slot is free" "$scratch/free.log" && ! grep -q "loom-serve restarted (pid" "$scratch/free.log" &&
         [ "$(wc -l <"$scratch/pids")" = 1 ]'
    stop
fi

# --- review of #3895: another client's request, in flight BEFORE the hang-up, is never killed ------------------------
# Client B sends a legitimate long prompt (a 12 s prefill) and waits; client A queues behind it and hangs up at 2 s.
# On 8278e17d serve killed loom-serve 3 s later and B got a 502. Now the restart waits for B, then probes again: A's
# short prompt is answered at once, so loom-serve has moved on and nothing restarts.
: >"$scratch/pids"
export FAKE_LOOM_PREFILL_SECS=12
if ONEBIT_LOOM_CANCEL_SECS=3 start "$scratch/other.log"; then
    # long-request hang guard: 12 s prefill inside a thermal freeze can stretch far past 90 s wall (ctest trust
    # run2 returned 000 at 90 s while the request was only frozen); 300 s still bounds a truly stuck request.
    ( curl -s --max-time 300 -o "$scratch/b.out" -w '%{http_code}' "$api/v1/chat/completions" -H 'Content-Type: application/json' \
        -d "{\"model\": \"plain\", \"stream\": false, \"messages\": [{\"role\": \"user\", \"content\": \"$long\"}]}" >"$scratch/b.code" ) &
    bpid=$!
    # event wait (20 s): B must be active at loom-serve before A is sent. A fixed sleep 1 raced B's slow
    # start under load (trust run2: A reached serve first, so the cancel check found no earlier in-flight
    # request and the held-restart log line never appeared).
    wait_loom_active "$scratch/other.log" || { echo "FAIL SETUP B: B was not active at loom-serve within 20 s"; fail=1; }
    curl -s --max-time 2 -o /dev/null "$api/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model": "plain", "stream": true, "messages": [{"role": "user", "content": "hi"}]}'
    wait $bpid
    wait_log "$scratch/other.log" "loom-serve moved on, nothing to restart" || true
    check "client B, which did not hang up, gets its answer ($(cat "$scratch/b.code"))" 'grep -q Paris "$scratch/b.out"'
    check "serve held the restart while B was in flight" \
        'grep -q "1 request(s) that started before it are still in flight: not restarting it" "$scratch/other.log"'
    check "and, B done, found loom-serve had moved on: it never restarted" \
        '! grep -q "loom-serve restarted (pid" "$scratch/other.log" && grep -q "loom-serve moved on, nothing to restart" "$scratch/other.log" &&
         [ "$(wc -l <"$scratch/pids")" = 1 ]'
    stop
fi

# --- review of #3895, round 2: a request that started AFTER the given-up one and is being served is never killed ------
# B: a long prompt (12 s); X: "hi" at 0.5 s, queued behind B, hangs up at 2.5 s; C: a long prompt at 3 s. On 29fa0f68
# serve re-armed once B ended and killed loom-serve while it served C (C 502). Now serve asks loom-serve what it holds
# (GET /v1/requests): X queued or gone means no restart, whatever C is doing.
: >"$scratch/pids"
export FAKE_LOOM_PREFILL_SECS=12
if ONEBIT_LOOM_CANCEL_SECS=3 start "$scratch/later.log"; then
    long_req() { curl -s --max-time 300 -o "$scratch/$1.out" -w '%{http_code}' "$api/v1/chat/completions" -H 'Content-Type: application/json' \
        -d "{\"model\": \"plain\", \"stream\": false, \"messages\": [{\"role\": \"user\", \"content\": \"$long\"}]}" >"$scratch/$1.code"; }
    long_req b & bpid=$!
    wait_loom_active "$scratch/later.log" || { echo "FAIL SETUP B2: B was not active at loom-serve within 20 s"; fail=1; }
    curl -s --max-time 2 -o /dev/null "$api/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model": "plain", "stream": true, "messages": [{"role": "user", "content": "hi"}]}'
    # event: wait for serve to evaluate X's hang-up while B is still in flight (the held-restart log line), instead
    # of a fixed 0.5 s before sending C; then C starts while B is still being served.
    wait_log "$scratch/later.log" "still in flight: not restarting it" || true
    long_req c & cpid=$!
    wait $bpid $cpid
    wait_log "$scratch/later.log" "loom-serve moved on, nothing to restart|not restarting it" || true
    check "B gets its answer ($(cat "$scratch/b.code"))" 'grep -q Paris "$scratch/b.out"'
    check "C, which started after X and was being served, gets its answer ($(cat "$scratch/c.code"))" 'grep -q Paris "$scratch/c.out"'
    check "loom-serve never restarted, and serve says why" \
        '! grep -q "loom-serve restarted (pid" "$scratch/later.log" && [ "$(wc -l <"$scratch/pids")" = 1 ] &&
         grep -qE "loom-serve moved on, nothing to restart|not restarting it" "$scratch/later.log"'
    stop
fi

# --- a loom-serve without the inventory: serve cannot tell, so it does not restart (the known limit) --------------
: >"$scratch/pids"
export FAKE_LOOM_PREFILL_SECS=300
if FAKE_LOOM_NO_INSPECT=1 ONEBIT_LOOM_CANCEL_SECS=3 start "$scratch/noinv.log"; then
    abandon true
    sleep 5
    check "no /v1/requests: serve says it cannot tell and does not restart" \
        'grep -q "cannot tell whether it is still on that request (loom-serve answers /v1/requests with 404): not restarting it" "$scratch/noinv.log" &&
         ! grep -q "loom-serve restarted (pid" "$scratch/noinv.log"'
    stop
fi

# --- the control: restart off, the slot stays taken ------------------------------------------------------------------
: >"$scratch/pids"
export FAKE_LOOM_PREFILL_SECS=300
if ONEBIT_LOOM_CANCEL_SECS=0 start "$scratch/off.log"; then
    abandon true
    t=$(next_answer 8)
    check "the control (ONEBIT_LOOM_CANCEL_SECS=0): the next request is still waiting 8 s later ($t)" '[ "$t" = none ]'
    check "and serve does not announce the restart" '! grep -q "gets .* s to free" "$scratch/off.log"'
    stop
fi

[ "$fail" = 0 ] && echo "loom_cancel: ok" || { echo "loom_cancel: FAIL"; for f in on free other later noinv off; do echo "--- $f.log"; tail -30 "$scratch/$f.log" 2>/dev/null; done; }
exit "$fail"
