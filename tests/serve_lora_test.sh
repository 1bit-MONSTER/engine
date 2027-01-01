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
# engine#3969: `1bit serve --lora` applies a llama.cpp LoRA adapter GGUF to its base GGUF, and an adapter that does
# not belong to that base is refused by name instead of failing as "backend did not become ready".
#
# Three rows, because any one alone can lie:
#   1. the base alone answers the same text twice   -- without this, "it changed" could be sampling noise
#   2. base + adapter answers DIFFERENT text        -- the adapter is actually applied
#   3. a file with no .lora_a/.lora_b pairs (the base itself) is refused by name
#
# usage: tests/serve_lora_test.sh path/to/1bit base.gguf adapter.gguf [path/to/llama-server]
#
# The adapter is the caller's: a rank-2 adapter on this base is enough (engine#3969 was opened with one on
# Qwen3-0.6B). Without a model or an adapter the row skips (77), the same way hybrid_e2e does, so it can be
# registered in every configure that has a GGUF to point at.
set -uo pipefail

bin=${1:?usage: serve_lora_test.sh path/to/1bit base.gguf adapter.gguf [llama-server]}
base=${2:-}
adapter=${3:-}
server=${4:-}

[ -f "$base" ] || { echo "skip: no base GGUF given (ONEBIT_SERVE_TEST_GGUF)"; exit 77; }
[ -f "$adapter" ] || { echo "skip: no adapter GGUF given (ONEBIT_SERVE_TEST_LORA)"; exit 77; }

scratch=$(mktemp -d)
pid=
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

cleanup() {
    if [ -n "${pid:-}" ]; then
        kill -TERM "-$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null
        i=0; while [ "$i" -lt 50 ] && kill -0 "$pid" 2>/dev/null; do sleep 0.1; i=$((i+1)); done
        kill -KILL "-$pid" 2>/dev/null; kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
    fi
    rm -rf "$scratch"
}
trap cleanup EXIT INT TERM

port() { python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'; }

# serve_start NAME [extra args...]: starts serve on a fresh port, waits for /health, keeps $pid/$port_now
serve_start() {
    local name=$1; shift
    port_now=$(port)
    set -- "$bin" serve -m "$base" --device cpu --port "$port_now" "$@"
    [ -n "$server" ] && set -- "$@" --llama-server "$server"
    setsid "$@" > "$scratch/$name.log" 2>&1 &
    pid=$!
    local up=0 deadline=$(( $(date +%s) + 180 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
        [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port_now/health" 2>/dev/null)" = "200" ] && { up=1; break; }
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.2
    done
    [ "$up" = "1" ] || { echo "FAIL $name: serve did not answer /health"; tail -20 "$scratch/$name.log"; exit 1; }
}

serve_stop() {
    [ -n "${pid:-}" ] || return 0
    kill -TERM "-$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
    pid=
}

# ask: one greedy completion (temperature 0, thinking off so a thinking model answers directly) and its text
ask() {
    curl -s -H 'Content-Type: application/json' \
        -d '{"model":"test","messages":[{"role":"user","content":"Name the capital of France in one word."}],"max_tokens":24,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' \
        "http://127.0.0.1:$port_now/v1/chat/completions" \
      | python3 -c 'import json,sys; d=json.load(sys.stdin); m=d["choices"][0]["message"]; print(m.get("content") or m.get("reasoning_content") or "")'
}

echo "base:    $base"
echo "adapter: $adapter"

serve_start base
plain1=$(ask)
plain2=$(ask)
serve_stop
if [ "$plain1" != "$plain2" ]; then
    printf 'base first=%q repeat=%q\n' "${plain1:0:120}" "${plain2:0:120}"
fi
check "the base answers the same text twice" '[ -n "$plain1" ] && [ "$plain1" = "$plain2" ]'

serve_start lora --lora "$adapter"
adapted=$(ask)
serve_stop
check "with --lora the adapter is reported as matching the base" 'grep -q -- "--lora $adapter: .* tensor pair(s) match" "$scratch/lora.log"'
check "with --lora the answer changes ($(printf %s "$plain1" | tr -d "\n" | cut -c1-40) -> $(printf %s "$adapted" | tr -d "\n" | cut -c1-40))" '[ -n "$adapted" ] && [ "$adapted" != "$plain1" ]'

# 2b. and the adapter is the ONLY variable: the same file at scale 0 must give the base's answer, so "it changed"
# cannot be a different serve answering differently for some other reason.
serve_start zero --lora-scaled "$adapter" 0.0
zeroed=$(ask)
zeroed2=$(ask)
serve_stop
check "the same adapter at scale 0.0 answers what the base does" '[ -n "$zeroed" ] && [ "$zeroed" = "$plain1" ]'
# A fresh start alone cannot catch a divergent answer on the cached prefix.
check "scale 0.0 repeats the base answer on the second request" '[ -n "$zeroed2" ] && [ "$zeroed2" = "$plain1" ]'

# 3. the base passed as an adapter is not an adapter GGUF: refused by name, before any child loads the model
out=$("$bin" serve -m "$base" --device cpu --port "$(port)" --lora "$base" ${server:+--llama-server "$server"} 2>&1)
rc=$?
check "the base itself is refused as an adapter by name" 'printf %s "$out" | grep -q "not a llama.cpp LoRA adapter GGUF (general.type is"'
check "...and serve exits non-zero without starting a backend (rc=$rc)" '[ "$rc" != "0" ]'

# 4. and the lane that has no loader for it names it instead of serving the base without the adapter
out=$("$bin" serve -m "$base" --device npu --port "$(port)" --lora "$adapter" 2>&1)
rc=$?
check "--device npu refuses --lora by name" 'printf %s "$out" | grep -q -- "--device npu takes no --lora"'
check "...and exits non-zero (rc=$rc)" '[ "$rc" != "0" ]'

if [ "$fail" != "0" ]; then
    echo "--- base.log (tail) ---"; tail -20 "$scratch/base.log"
    echo "--- lora.log (tail) ---"; tail -20 "$scratch/lora.log"
    echo "serve_lora: FAIL"
    exit 1
fi
echo "    serve_lora: PASS"
