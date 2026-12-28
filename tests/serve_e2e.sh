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
# End to end for `1bit serve` (docs/serve.md): serves one model on one device
# and checks the OpenAI-compatible API a host such as Lemonade relies on.
# /health goes 200, /v1/models names the model, a chat answers "Paris" under
# the served name, and a streamed chat arrives as SSE chunks.
#
# usage: tests/serve_e2e.sh path/to/1bit <model> <device> [--reference-parity FILE] [extra serve args]
# Device hrx skips (exit 77) on a machine without a GPU HRX has kernels for: ONEBIT_HRX_E2E_TARGETS
# (default gfx1151, Strix Halo), looked up in sysfs by scripts/gpu-targets.sh, which opens no GPU.
# --reference-parity FILE opts this model into the per-model known-answer /
# reference-parity mode for task and locale fine-tunes (see tests/serve_e2e_reference.py);
# the default probe below is unchanged without the flag.
set -uo pipefail

bin=${1:?usage: serve_e2e.sh path/to/1bit <model> <device> [args]}
root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=tests/serve_port.sh
. "$(dirname "$0")/serve_port.sh"   # serve_port_wait: read back the port serve bound (engine #1485)
model=${2-}
device=${3:?}
shift 3
reference_parity=""
serve_args=()
while [ $# -gt 0 ]; do
    case "$1" in
        --reference-parity)
            [ $# -ge 2 ] || { echo "serve_e2e.sh: --reference-parity needs a file" >&2; exit 2; }
            reference_parity=$2
            shift 2
            ;;
        --reference-parity=*)
            reference_parity=${1#*=}
            shift
            ;;
        --)
            shift
            serve_args+=("$@")
            break
            ;;
        *)
            serve_args+=("$1")
            shift
            ;;
    esac
done
if [ -n "$reference_parity" ]; then
    case "$reference_parity" in
        /*) ;;
        *) reference_parity="$root/$reference_parity" ;;
    esac
    [ -r "$reference_parity" ] || { echo "FAIL $device: reference parity config not readable: $reference_parity"; exit 1; }
fi
# engine#3023: the NPU route takes a Q4NX PACK DIRECTORY, not a GGUF, so the row is registered with a cache variable of its
# own (ONEBIT_SERVE_TEST_NPU_PACK). With none given it skips (77) rather than failing, which is what lets the row exist in
# every configure -- the hrx/cpu rows are registered only inside if(ONEBIT_SERVE_TEST_GGUF), and that is how the NPU serve
# path came to have no CI row at all (engine#3009 reached main that way).
if [ "$device" = npu ] && { [ -z "$model" ] || [ ! -d "$model" ]; }; then
    echo "skip: no NPU pack directory given (ONEBIT_SERVE_TEST_NPU_PACK); the NPU route serves a Q4NX pack, not a GGUF"
    exit 77
fi
[ -n "$model" ] || { echo "usage: serve_e2e.sh path/to/1bit <model> <device> [args]" >&2; exit 2; }
if [ "$device" = hrx ]; then
    have=$("$root/scripts/gpu-targets.sh" 2>/dev/null | tr '\n' ' ')
    want=${ONEBIT_HRX_E2E_TARGETS:-gfx1151}
    found=0
    for t in $want; do case " $have" in *" $t "*) found=1 ;; esac; done
    [ $found = 1 ] || { echo "skip: no $want GPU for HRX on this machine (GPUs: ${have:-none})"; exit 77; }
fi
log=$(mktemp)
# --port 0: the kernel picks and serve reports the port it bound, so nothing here picks a port and releases it before
# serve binds (engine #1444/#1485). The budget is generous because this test loads a real model before it is ready.
if [ ${#serve_args[@]} -gt 0 ]; then
    "$bin" serve -m "$model" --device "$device" --port 0 --alias e2e-model "${serve_args[@]}" >"$log" 2>&1 &
else
    "$bin" serve -m "$model" --device "$device" --port 0 --alias e2e-model >"$log" 2>&1 &
fi
pid=$!
# Registered BEFORE the wait, not after it (engine #1545 review): this branch fires when serve never became ready --
# i.e. while it is still loading a model and holding that model's GTT -- and an `exit 1` above the trap registration
# leaves that process running with nothing to reap it. That is the 51 GiB orphan shape from 11-08, produced by a test
# whose own failure path was the leak.
# And it ends the whole TREE, not the process the shell started: `1bit serve` is a wrapper and the model — with the
# GTT it holds — lives in the `llama-server` child it spawns (seen live: `1bit serve` 4642 -> `llama-server` 4644), so
# `kill "$pid"` would reap the wrapper and leave the only process that matters (engine #1653 review).
cleanup() { serve_kill_tree "$pid"; wait "$pid" 2>/dev/null; rm -f "$log"; }
trap cleanup EXIT
port=$(serve_port_wait "$log" "$pid" 12000) || { echo "FAIL serve never reported a port"; cat "$log"; exit 1; }
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
api="http://127.0.0.1:$port"

code=000
for _ in $(seq 1 1200); do
    code=$(curl -s -o /dev/null -w '%{http_code}' "$api/health")
    [ "$code" = 200 ] && break
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.5
done
check "$device: /health 200" '[ "$code" = 200 ]'
models=$(curl -s "$api/v1/models")
check "$device: /v1/models names e2e-model" '[[ "$models" == *e2e-model* ]]'
if [ -n "$reference_parity" ]; then
    if ! python3 "$root/tests/serve_e2e_reference.py" "$api" "$model" "$reference_parity" "$device"; then
        fail=1
    fi
else
    body='{"model": "e2e-model", "messages": [{"role": "user", "content": "What is the capital of France? One word."}],
           "temperature": 0, "max_tokens": 48, "chat_template_kwargs": {"enable_thinking": false}}'
    reply=$(curl -s "$api/v1/chat/completions" -H 'Content-Type: application/json' -d "$body")
    content=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["choices"][0]["message"]["content"])' "$reply" 2>/dev/null)
    name=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["model"])' "$reply" 2>/dev/null)
    echo "     said: ${content:-<no content: ${reply:0:300}>}"
    check "$device: answers Paris" '[[ "$content" == *Paris* ]]'
    check "$device: reply names e2e-model" '[ "$name" = e2e-model ]'
    chunks=$(curl -sN "$api/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model": "e2e-model", "stream": true, "messages": [{"role": "user", "content": "Count to five."}], "max_tokens": 32}' \
        | grep -c '^data: {')
    check "$device: streams ($chunks chunks)" '[ "$chunks" -gt 3 ]'
fi

if [ $fail -ne 0 ]; then echo "--- serve log (tail)"; tail -30 "$log"; echo FAIL; exit 1; fi
echo PASS
