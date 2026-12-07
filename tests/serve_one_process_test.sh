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
# Two assertions, because either alone can lie:
#   1. no child of serve is a llama-server        -- fails on main today, which is the point of this row
#   2. exactly one `1bit` process is running      -- alone this would pass if the backend never started
#
# usage: tests/serve_one_process_test.sh path/to/1bit model.gguf [path/to/llama-server]
#
# The third argument pins the child binary explicitly, so the row fails for the right reason on a tree where
# llama-server is not installed system-wide.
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
fail=0

check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

cleanup() {
    [ -n "$pid" ] && { kill -TERM "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; }
    rm -rf "$scratch"
}
trap cleanup EXIT INT TERM

set -- "$bin" serve -m "$model" --device cpu --port "$port"
if [ -n "$server" ]; then
    set -- "$@" --llama-server "$server"
fi
"$@" > "$scratch/serve.log" 2>&1 &
pid=$!

up=0
for _ in $(seq 1 300); do
    code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/health" 2>/dev/null)
    [ "$code" = "200" ] && { up=1; break; }
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.2
done

check "the backend answers /health" '[ "$up" = "1" ]'
if [ "$up" != "1" ]; then
    echo "--- serve.log (tail) ---"
    tail -20 "$scratch/serve.log"
    exit 1
fi

# 1. the child that must not be there
children=$(ps -o pid=,comm= --ppid "$pid" 2>/dev/null | awk '$2 ~ /llama|server/ {print $1}' | wc -l | tr -d ' ')
check "no llama-server child of serve (got $children)" '[ "$children" = "0" ]'

# 2. and the engine is one process, with our pid
running=$(ps -o pid=,comm= -e 2>/dev/null | awk -v p="$pid" '$1 == p || $2 ~ /1bit/ {n++} END {print n+0}')
check "exactly one 1bit process is running (got $running)" '[ "$running" = "1" ]'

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
