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
# serve applies the authors' recommended sampling defaults (registry/sampling-defaults.json,
# expectations from tests/data/source_vectors/sampling-defaults/families.json) to the fields a
# request omits; explicit request fields always win, and a request that names temperature <= 0
# stays greedy (temperature 0 + top_k 1, no default top_p/min_p/penalties).  The fixture's
# sampling blocks come from the authors' generation_config.json / README sections; the
# production resolver is exercised end-to-end through serve (and directly, with the official
# template prompt bytes, in ctest `sampling_source_vectors`).
# tests/fake_backend.py echoes the sampling fields serve forwards, so no model weights or device
# are used.
#
# usage: tests/sampling_defaults.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: sampling_defaults.sh path/to/1bit}
# shellcheck source=tests/serve_port.sh
. "$(dirname "$0")/serve_port.sh"
here=$(cd "$(dirname "$0")" && pwd)
fixture="$here/data/source_vectors/sampling-defaults/families.json"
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

# expect_json <label> <reply> <want-json>
expect_json() {
    local label=$1 reply=$2 want=$3
    if python3 - "$reply" "$want" <<'PY'
import json, sys
r = json.loads(sys.argv[1])
want = json.loads(sys.argv[2])
keys = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty")
got = {k: r.get("fake_" + k) for k in keys}
ok = True
for k, w in want.items():
    g = got.get(k)
    if w is None:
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

# Emit one tab-separated case per line from the source-vector fixture: label, path, alias, body, want.
# The expected values come from the fixture's authors' sampling blocks, not from the registry or
# from a second copy of the production resolver logic.
while IFS=$'\x1f' read -r label path alias body want; do
    [ -z "$label" ] && continue
    tag=$(printf '%s' "$label" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-60)
    if ! start_serve "$tag" --alias "$alias"; then
        echo "FAIL $label (serve start)"
        stop_serve
        continue
    fi
    reply=$(ask "$path" "$body")
    expect_json "$label" "$reply" "$want"
    stop_serve
done < <(python3 - "$fixture" <<'PY'
import json, sys
fx = json.load(open(sys.argv[1]))
models = fx["models"]
def emit(label, path, alias, body, want):
    print("\x1f".join([label, path, alias, json.dumps(body), json.dumps(want)]))
for m in models:
    rid = m["registry_id"]
    alias = m["aliases"][0]
    base = {"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
    emit(f"{rid} default sampling defaults", "/v1/chat/completions", alias, base, m["sampling"])
    if "non_thinking" in m:
        body = dict(base)
        body["chat_template_kwargs"] = {"enable_thinking": False}
        emit(f"{rid} non-thinking sampling defaults", "/v1/chat/completions", alias, body, m["non_thinking"])
    elif rid == "qwen3-instruct-2507":
        body = dict(base)
        body["chat_template_kwargs"] = {"enable_thinking": False}
        emit(f"{rid} stays on its non-thinking block", "/v1/chat/completions", alias, body, m["sampling"])
qwen3 = next(m for m in models if m["registry_id"] == "qwen3")
q3_alias = qwen3["aliases"][0]
q3 = qwen3["sampling"]
q3n = qwen3["non_thinking"]
emit("Qwen3-8B /v1/completions gets the same defaults", "/v1/completions", q3_alias,
     {"model": "x", "prompt": "hi", "max_tokens": 4}, q3)
emit("Qwen3-8B /completion gets the same defaults", "/completion", q3_alias,
     {"model": "x", "prompt": "hi", "max_tokens": 4}, q3)
emit("Qwen3-8B explicit temperature 0 stays greedy (top_k 1; no default top_p/min_p)",
     "/v1/chat/completions", q3_alias,
     {"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "temperature": 0},
     {"temperature": 0, "top_p": None, "top_k": 1, "min_p": None,
      "presence_penalty": None, "frequency_penalty": None, "repeat_penalty": None})
explicit = {"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4,
            "temperature": 0.25, "top_p": 0.4, "top_k": 7, "min_p": 0.02,
            "presence_penalty": 0.3, "frequency_penalty": 0.1, "repeat_penalty": 1.1}
emit("explicit sampling fields always win over the defaults", "/v1/chat/completions", q3_alias,
     explicit, {k: explicit[k] for k in ("temperature", "top_p", "top_k", "min_p",
                                          "presence_penalty", "frequency_penalty", "repeat_penalty")})
emit("explicit temperature 0.25 wins; omitted fields take defaults", "/v1/chat/completions", q3_alias,
     {"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "temperature": 0.25},
     dict(q3, temperature=0.25))
emit("explicit top_k 5 wins; omitted fields take defaults", "/v1/chat/completions", q3_alias,
     {"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "top_k": 5},
     dict(q3, top_k=5))
emit("explicit presence_penalty wins over non-thinking default", "/v1/chat/completions", q3_alias,
     {"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4,
      "chat_template_kwargs": {"enable_thinking": False}, "presence_penalty": 0.4},
     dict(q3n, presence_penalty=0.4))
emit("unregistered model gets no sampling defaults", "/v1/chat/completions", "plain-model",
     {"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
     {"temperature": None, "top_p": None, "top_k": None, "min_p": None,
      "presence_penalty": None, "frequency_penalty": None, "repeat_penalty": None})
PY
)

if [ "$fail" -ne 0 ]; then echo FAIL; exit 1; fi
echo PASS
