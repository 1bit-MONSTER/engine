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
# serve applies the authors' recommended sampling defaults (registry/sampling-defaults.json)
# to the fields a request omits; explicit request fields always win, and a request that names
# temperature <= 0 stays greedy (temperature 0 + top_k 1, no default top_p/min_p).
# tests/fake_backend.py echoes the fields serve forwards, so no model weights or device are used.
#
# usage: tests/sampling_defaults.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: sampling_defaults.sh path/to/1bit}
# shellcheck source=tests/serve_port.sh
. "$(dirname "$0")/serve_port.sh"
here=$(cd "$(dirname "$0")" && pwd)
scratch=$(mktemp -d)
pid=
fail=0
cleanup() { [ -n "$pid" ] && serve_kill_tree "$pid" 5 >/dev/null 2>&1; [ -n "$pid" ] && wait "$pid" 2>/dev/null; rm -rf "$scratch"; }
trap cleanup EXIT
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

python3 - "$scratch" <<'PY'
import struct, sys
def gguf(path, arch="qwen3"):
    kv = []
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv.append(s("general.architecture") + struct.pack("<I", 8) + s(arch))
    open(path, "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))
gguf(sys.argv[1] + "/m.gguf")
PY

# start <logname> [--alias NAME] [--model FILE]
start_serve() {
    local log="$scratch/$1"; shift
    "$bin" serve -m "$scratch/m.gguf" --device auto --port 0 --no-recipes \
        --llama-server "$here/fake_backend.py" "$@" >"$log.log" 2>&1 &
    pid=$!
    port=$(serve_port_wait "$log.log" "$pid") || { echo "FAIL serve never reported a port"; cat "$log.log"; fail=1; return 1; }
    for _ in $(seq 1 100); do curl -sf "localhost:$port/health" >/dev/null 2>&1 && return 0; sleep 0.1; done
    echo "FAIL serve never became healthy"; fail=1; return 1
}
stop_serve() {
    [ -n "$pid" ] && serve_kill_tree "$pid" 5 >/dev/null 2>&1
    [ -n "$pid" ] && wait "$pid" 2>/dev/null
    pid=
}
ask() { curl -s -m 20 -X POST "localhost:$port$1" -H 'Content-Type: application/json' -d "$2"; }

# expect <label> <reply> <temperature|NULL> <top_p|NULL> <top_k|NULL> <min_p|NULL>
expect() {
    local label=$1 reply=$2; shift 2
    if python3 - "$reply" "$@" <<'PY'
import json, sys
r = json.loads(sys.argv[1])
got = {"temperature": r.get("fake_temperature"), "top_p": r.get("fake_top_p"),
       "top_k": r.get("fake_top_k"), "min_p": r.get("fake_min_p")}
want = dict(zip(("temperature", "top_p", "top_k", "min_p"), sys.argv[2:]))
ok = True
for k, w in want.items():
    g = got[k]
    if w == "NULL":
        if g is not None: ok = False
    elif k == "top_k":
        if g is None or int(g) != int(w): ok = False
    else:
        if g is None or abs(float(g) - float(w)) > 1e-9: ok = False
if not ok:
    print("  got", got, "want", want, file=sys.stderr)
sys.exit(0 if ok else 1)
PY
    then echo "ok   $label"; else echo "FAIL $label"; fail=1; fi
}

# 1. Qwen3-8B (thinking family): authors generation_config 0.6 / 0.95 / 20, min_p 0.
start_serve qwen3 --alias Qwen3-8B
r=$(ask /v1/chat/completions '{"model":"Qwen3-8B","messages":[{"role":"user","content":"hi"}],"max_tokens":4}')
expect "Qwen3-8B omitted sampling fields get authors defaults (0.6/0.95/20/0)" "$r" 0.6 0.95 20 0
r=$(ask /v1/completions '{"model":"Qwen3-8B","prompt":"hi","max_tokens":4}')
expect "  /v1/completions gets the same defaults" "$r" 0.6 0.95 20 0
r=$(ask /v1/chat/completions '{"model":"Qwen3-8B","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0}')
expect "explicit temperature 0 stays greedy (top_k 1; no default top_p/min_p)" "$r" 0 NULL 1 NULL
r=$(ask /v1/chat/completions '{"model":"Qwen3-8B","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0.25,"top_p":0.4,"top_k":7,"min_p":0.02}')
expect "explicit sampling fields always win over the defaults" "$r" 0.25 0.4 7 0.02
r=$(ask /v1/chat/completions '{"model":"Qwen3-8B","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0.25}')
expect "explicit temperature 0.25 wins; omitted top_p/top_k/min_p take defaults" "$r" 0.25 0.95 20 0
r=$(ask /v1/chat/completions '{"model":"Qwen3-8B","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"top_k":5}')
expect "explicit top_k 5 wins; omitted temperature/top_p/min_p take defaults" "$r" 0.6 0.95 5 0
stop_serve

# 2. Qwen3-4B-Instruct-2507: the specific non-thinking defaults beat the generic qwen3 ones.
start_serve qwen34 --alias Qwen3-4B-Instruct-2507-HRX
r=$(ask /v1/chat/completions '{"model":"x","messages":[{"role":"user","content":"hi"}],"max_tokens":4}')
expect "Qwen3-4B-Instruct-2507 gets 0.7/0.8/20/0 (not the Qwen3-thinking 0.6/0.95)" "$r" 0.7 0.8 20 0
stop_serve

# 3. One representative per remaining registered family/model.
for spec in \
    "Qwen3.6-35B-A3B-MTP-GGUF|1.0|0.95|20|0" \
    "Qwen3.8-27B-Gufo|1.0|0.95|20|0" \
    "Qwen4-35B-A3B-Gufo|1.0|0.95|20|0" \
    "Gemma-3-4b-it-GGUF|1.0|0.95|64|0" \
    "Gemma-4-12B-it-GGUF|1.0|0.95|64|0" \
    "GLM-5.3-Flash-Q2-DS4|1.0|0.95|0|0" \
    "DeepSeek-V4-Flash-IQ2XXS-DS4|1.0|1.0|0|0"
do
    IFS='|' read -r alias t p k m <<< "$spec"
    tag=$(echo "$alias" | tr '.-' '__')
    start_serve "$tag" --alias "$alias"
    r=$(ask /v1/chat/completions '{"model":"x","messages":[{"role":"user","content":"hi"}],"max_tokens":4}')
    expect "$alias gets $t/$p/$k/$m" "$r" "$t" "$p" "$k" "$m"
    stop_serve
done

# 4. A model name with no registered family keeps the engine's old untouched body.
start_serve none --alias plain-model
r=$(ask /v1/chat/completions '{"model":"x","messages":[{"role":"user","content":"hi"}],"max_tokens":4}')
expect "an unregistered model gets no sampling defaults" "$r" NULL NULL NULL NULL
stop_serve

if [ "$fail" -ne 0 ]; then echo FAIL; exit 1; fi
echo PASS
