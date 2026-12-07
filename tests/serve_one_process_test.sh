#!/bin/sh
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
# One process, not two: with the GGUF backend served in-process, `1bit serve` must not run a `llama-server`
# child at all (engine#3848 phase 1).
#
# Three assertions, because any one alone can lie:
#   1. no llama-server anywhere in serve's tree -- fails on main today, which is the point of this row
#   2. exactly one `1bit` process in that tree  -- alone it would pass if the backend never started, and an
#                                                 unscoped version counts another lane's `1bit` on a shared
#                                                 box (review at 726f4762)
#   3. a chat completion answers 200           -- alone this would pass with the child still there
#
# usage: tests/serve_one_process_test.sh path/to/1bit model.gguf [path/to/llama-server]
#
# The third argument pins the child binary explicitly, so the row fails for the right reason on a tree where
# llama-server is not installed system-wide.
#
# The model is the caller's: this row assumes a CPU-served GGUF of roughly 1-2 GB, which logs `server_on_li:
# listening` about 19 s in on four threads. SERVE_ONE_PROCESS_BUDGET_S (default 180) raises the startup wait
# for a slower box or a larger model, so a slow load cannot read as "the backend did not start".
set -u

bin=${1:?usage: serve_one_process_test.sh path/to/1bit model.gguf [path/to/llama-server]}
model=${2:-}
server=${3:-}

# ctest registers this row under ONEBIT_SERVE_TEST_GGUF (see CMakeLists.txt); run by hand without a model it
# skips rather than fails, the same 77 hybrid_e2e uses.
if [ ! -f "$model" ]; then
    echo "skip: no GGUF given (ONEBIT_SERVE_TEST_GGUF)"
    exit 77
fi

port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
scratch=$(mktemp -d)
pid=
pgid=
fail=0

check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

# serve is started with `setsid`, so it owns its process group: every exit path tears down the GROUP, not just
# the one pid. The row is the arbiter of child lifetime and must not depend on the code it is testing to reap
# what that code spawned -- tests/jit_cache_quarantine_test.sh kills the group for the same reason.
cleanup() {
    if [ -n "${pid:-}" ]; then
        target=${pgid:-$pid}
        kill -TERM "-$target" 2>/dev/null
        kill -TERM "$pid" 2>/dev/null
        # the same grace serve gives its own child, then escalate: a wedged run must not outlive the row
        i=0
        while [ "$i" -lt 50 ] && kill -0 "$pid" 2>/dev/null; do
            sleep 0.1
            i=$((i+1))
        done
        kill -KILL "-$target" 2>/dev/null
        kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
    fi
    rm -rf "$scratch"
}
trap cleanup EXIT INT TERM

# Every process under serve, root included, as "pid comm" lines. `ps -e` snapshots the whole box, so the walk
# is what makes the counts ours: another `1bit` or `llama-server` in a different tree is not evidence about
# this one.
tree() {
    ps -e -o pid=,ppid=,comm= 2>/dev/null | awk -v root="$pid" '
        { pp[$1] = $2; cm[$1] = $3 }
        END {
            for (p in pp) {
                q = p
                for (i = 0; i < 32 && q != ""; i++) {
                    if (q == root) { print p, cm[p]; break }
                    if (q == "0" || q == "1" || !(q in pp)) break
                    q = pp[q]
                }
            }
        }'
}

set -- "$bin" serve -m "$model" --device cpu --port "$port"
if [ -n "$server" ]; then
    set -- "$@" --llama-server "$server"
fi
setsid "$@" > "$scratch/serve.log" 2>&1 &
pid=$!
pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
[ -n "$pgid" ] || pgid=$pid

budget_s=${SERVE_ONE_PROCESS_BUDGET_S:-180}
case $budget_s in ''|*[!0-9]*) budget_s=180 ;; esac
deadline=$(( $(date +%s) + budget_s ))

up=0
while [ "$(date +%s)" -lt "$deadline" ]; do
    code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/health" 2>/dev/null)
    [ "$code" = "200" ] && { up=1; break; }
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.2
done

check "the backend answers /health (within ${budget_s}s)" '[ "$up" = "1" ]'
if [ "$up" != "1" ]; then
    echo "--- serve.log (tail) ---"
    tail -20 "$scratch/serve.log"
    exit 1
fi

# 1. the child that must not be there
children=$(tree | awk '$2 == "llama-server" {print $1}' | wc -l | tr -d ' ')
check "no llama-server child of serve (got $children)" '[ "$children" = "0" ]'

# 2. and the engine is one process, within this tree
running=$(tree | awk '$2 ~ /1bit/ {print $1}' | wc -l | tr -d ' ')
check "exactly one 1bit process is running in serve's tree (got $running)" '[ "$running" = "1" ]'

# 3. it really is serving: a completion, not just a health route
resp=$(curl -s -o "$scratch/chat.json" -w '%{http_code}' -H 'Content-Type: application/json' \
    -d '{"model":"test","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0}' \
    "http://127.0.0.1:$port/v1/chat/completions" 2>/dev/null)
check "a chat completion answers 200 (got $resp)" '[ "$resp" = "200" ]'

if [ "$fail" != "0" ]; then
    echo "--- serve.log (tail) ---"
    tail -30 "$scratch/serve.log"
    echo "serve_one_process: FAIL"
    exit 1
fi
echo "    serve_one_process: PASS"
