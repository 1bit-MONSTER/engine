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
# The serve-through fallback (engine#3849, owner decision 12-20; docs/serve.md "Served through Lemonade"), without a
# GPU: a GGUF whose architecture the pinned llama.cpp does not build is served by Lemonade's own llamacpp (vulkan)
# llama-server -- here tests/fake_backend.py in a fabricated lemond cache -- and says so, instead of being refused.
#   - an unaccepted architecture is served through, labelled on the load line and in /health, and answers;
#   - --native-only keeps the refusal; no installed Lemonade backend is a refusal that names what was tried;
#   - --print-backend (Lemonade's one hop) carries the label and Lemonade's binary;
#   - a native GGUF is unchanged (no label); --through llamacpp asks for it on a native one; another recipe is refused;
#   - where --through cannot apply (a model directory, --device npu, --pm) it is refused by name, never ignored;
#   - every reply carries X-1bit-Served-Through and /metrics labels it; --through + --native-only and options the
#     plain llama-server cannot honour are refused by name; on --device hrx no keepalive and no HRX ctx cap.
#
# usage: tests/serve_through.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: serve_through.sh path/to/1bit}
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=tests/serve_port.sh
. "$here/serve_port.sh"   # serve_port_wait: read back the port serve bound (engine #1485)
scratch=$(mktemp -d)
pid=
trap 'kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null; rm -rf "$scratch"' EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

python3 - "$scratch" <<'PY'
import struct, sys
def gguf(path, arch):
    def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = s("general.architecture") + struct.pack("<I", 8) + s(arch)
    open(path, "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv)
gguf(sys.argv[1] + "/alien.gguf", "notanarch3849")
gguf(sys.argv[1] + "/llama.gguf", "llama")
gguf(sys.argv[1] + "/renamed.gguf", "metis")
# an unaccepted architecture whose own context is far beyond the box: the HRX ctx rule would cap it with -c
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
kv = s("general.architecture") + struct.pack("<I", 8) + s("notanarch3849") + s("notanarch3849.context_length") + \
     struct.pack("<I", 4) + struct.pack("<I", 4194304)
open(sys.argv[1] + "/alien-long.gguf", "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + kv)
PY
# a lemond cache with its llamacpp vulkan backend installed: <cache>/bin/llamacpp/vulkan/{llama-server,version.txt}
lc="$scratch/lemonade-cache"; mkdir -p "$lc/bin/llamacpp/vulkan"
ln -s "$here/fake_backend.py" "$lc/bin/llamacpp/vulkan/llama-server"
echo "b0000-fake" > "$lc/bin/llamacpp/vulkan/version.txt"
# no lemond cache of the box's may leak in: every default the lookup reads points into the scratch dir
iso=(env -u LEMONADE_CACHE_DIR -u CACHE_DIRECTORY HOME="$scratch/home" XDG_CACHE_HOME="$scratch/xdg")

start() {  # start <log> <serve args...>: serve on --port 0, $port and $pid set; 1 if it never reported a port
    local log=$1; shift
    "${iso[@]}" "$bin" serve --device cpu --port 0 "$@" >"$log" 2>&1 &
    pid=$!
    port=$(serve_port_wait "$log" "$pid") || return 1
    for _ in $(seq 1 100); do curl -sf "localhost:$port/health" >/dev/null 2>&1 && break; sleep 0.2; done
}
stop() { kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; pid=; }
health() { curl -s -m 5 "localhost:$port/health"; }
field() { python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(eval(sys.argv[2]))" "$1" "$2" 2>/dev/null; }

# 1. an architecture the pin does not build: served through Lemonade's llamacpp, labelled, and it answers
if start "$scratch/s1.log" -m "$scratch/alien.gguf" --lemonade-cache "$lc"; then
    h=$(health)
    check "an unaccepted architecture is served through, not refused (/health 200)" '[ "$(field "$h" "d[\"status\"]")" = ok ]'
    check "/health says who serves it: llamacpp vulkan b0000-fake, not native" \
        '[ "$(field "$h" "(d[\"served_through\"][\"recipe\"], d[\"served_through\"][\"backend\"], d[\"served_through\"][\"version\"], d[\"served_through\"][\"native\"])")" = "('"'"'llamacpp'"'"', '"'"'vulkan'"'"', '"'"'b0000-fake'"'"', False)" ]'
    check "the load line says served through Lemonade and why" \
        'grep -q "served through Lemonade llamacpp (vulkan b0000-fake.*not native (architecture \"notanarch3849\"" "$scratch/s1.log"'
    r=$(curl -s -m 20 "localhost:$port/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}')
    check "a chat request is answered by Lemonade's backend" '[[ "$r" == *Paris* ]]'
    hd=$(curl -s -m 20 -D - -o /dev/null "localhost:$port/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}' | tr -d '\r')
    check "every reply names its backend: X-1bit-Served-Through: llamacpp/vulkan/b0000-fake" \
        'grep -qi "^X-1bit-Served-Through: llamacpp/vulkan/b0000-fake$" <<<"$hd"'
    m=$(curl -s -m 5 "localhost:$port/metrics")
    check "/metrics labels the serve as served through (onebit_up + onebit_served_through_info)" \
        'grep -q "^onebit_up{.*served_through=\"llamacpp/vulkan/b0000-fake\"} 1" <<<"$m" && grep -q "^onebit_served_through_info{recipe=\"llamacpp\",backend=\"vulkan\",version=\"b0000-fake\"} 1" <<<"$m"'
    stop
else
    check "serve started for the unaccepted architecture" false
fi

# 2. --native-only: the refusal, as before this change, and no fallback looked for
"${iso[@]}" timeout 60 "$bin" serve --device cpu --port 0 -m "$scratch/alien.gguf" --lemonade-cache "$lc" --native-only \
    >"$scratch/s2.log" 2>&1; rc=$?
check "--native-only refuses the unaccepted architecture (rc != 0)" '[ $rc -ne 0 ] && [ $rc -ne 124 ]'
check "--native-only names the architecture and does not serve through" \
    'grep -q "is not one the pinned llama.cpp builds" "$scratch/s2.log" && ! grep -q "served through" "$scratch/s2.log"'

# 3. no Lemonade backend installed: still a refusal, and it says what it looked for and how to install it
"${iso[@]}" timeout 60 "$bin" serve --device cpu --port 0 -m "$scratch/alien.gguf" >"$scratch/s3.log" 2>&1; rc=$?
check "no installed Lemonade backend is a refusal (rc != 0)" '[ $rc -ne 0 ] && [ $rc -ne 124 ]'
check "the refusal names the lookup and the install command" \
    'grep -q "found no Lemonade llamacpp (vulkan) backend" "$scratch/s3.log" && grep -q "lemonade backends install llamacpp:vulkan" "$scratch/s3.log"'

# 4. --print-backend (Lemonade's one hop): Lemonade's own binary, with the label
"${iso[@]}" "$bin" serve --device cpu -m "$scratch/alien.gguf" --lemonade-cache "$lc" --print-backend \
    >"$scratch/s4.out" 2>"$scratch/s4.err"; rc=$?
j=$(grep '^{' "$scratch/s4.out" | tail -1)
check "--print-backend prints Lemonade's llama-server and the served_through label" \
    '[ $rc -eq 0 ] && [ "$(field "$j" "(d[\"argv\"][0].endswith(\"/bin/llamacpp/vulkan/llama-server\"), d[\"served_through\"][\"recipe\"], \"warmup\" in d)")" = "(True, '"'"'llamacpp'"'"', False)" ]'

# 5. a native GGUF is unchanged: no label anywhere
if start "$scratch/s5.log" -m "$scratch/llama.gguf" --lemonade-cache "$lc" --llama-server "$here/fake_backend.py"; then
    h=$(health)
    check "a native architecture is not served through (no served_through in /health)" \
        '[ "$(field "$h" "(d[\"status\"], \"served_through\" in d)")" = "('"'"'ok'"'"', False)" ] && ! grep -q "served through" "$scratch/s5.log"'
    stop
else
    check "serve started for the native architecture" false
fi

# 6. --through llamacpp on a native GGUF: the explicit choice wins, and says it was asked for
if start "$scratch/s6.log" -m "$scratch/llama.gguf" --lemonade-cache "$lc" --through llamacpp; then
    h=$(health)
    check "--through llamacpp serves a native GGUF through Lemonade, labelled as asked" \
        '[ "$(field "$h" "d[\"served_through\"][\"reason\"]")" = "--through llamacpp asked for it" ]'
    stop
else
    check "serve started with --through llamacpp" false
fi

# 7. a recipe the fallback does not cover yet is refused at the command line
"${iso[@]}" timeout 30 "$bin" serve --device cpu --port 0 -m "$scratch/llama.gguf" --through ds4 >"$scratch/s7.log" 2>&1; rc=$?
check "--through ds4 is refused by name (not covered yet)" '[ $rc -ne 0 ] && grep -q "covers the llamacpp recipe" "$scratch/s7.log"'

# 8. never silent (review of #4695): where --through cannot apply it is refused by name, not dropped by a route that
#    never asks for it -- a model directory, another device, a mode that runs its own servers
mkdir -p "$scratch/npu-model"
for case in "dir|-m $scratch/npu-model" "npu|-m $scratch/llama.gguf --device npu" "pm|-m $scratch/llama.gguf --pm"; do
    name=${case%%|*}; args=${case#*|}
    # shellcheck disable=SC2086
    "${iso[@]}" timeout 30 "$bin" serve --port 0 $args --lemonade-cache "$lc" --through llamacpp \
        >"$scratch/s8-$name.log" 2>&1; rc=$?
    check "--through llamacpp is refused, not ignored ($name)" \
        '[ $rc -ne 0 ] && [ $rc -ne 124 ] && grep -q "Refused rather than ignored\|cannot serve .* only a GGUF" "$scratch/s8-$name.log" && ! grep -q "ready on" "$scratch/s8-$name.log"'
done

# 9. the review of #4695 at d4c9a236: what serve-through cannot honour is refused by name, never dropped
"${iso[@]}" timeout 30 "$bin" serve --device cpu --port 0 -m "$scratch/llama.gguf" --lemonade-cache "$lc" \
    --through llamacpp --native-only >"$scratch/s9a.log" 2>&1; rc=$?
check "--through llamacpp with --native-only is refused (they contradict), not served through" \
    '[ $rc -ne 0 ] && [ $rc -ne 124 ] && grep -q "contradict" "$scratch/s9a.log" && ! grep -q "served through Lemonade" "$scratch/s9a.log"'
"${iso[@]}" timeout 30 "$bin" serve --device cpu --port 0 -m "$scratch/alien.gguf" --lemonade-cache "$lc" \
    --dflash "$scratch/llama.gguf" >"$scratch/s9b.log" 2>&1; rc=$?
check "an option Lemonade's llama-server cannot honour (--dflash) is refused by name" \
    '[ $rc -ne 0 ] && [ $rc -ne 124 ] && grep -q "cannot honour --dflash. Refused rather than ignored" "$scratch/s9b.log"'
"${iso[@]}" "$bin" serve --device cpu -m "$scratch/renamed.gguf" --lemonade-cache "$lc" --print-backend \
    --llama-server "$here/fake_backend.py" >"$scratch/refused.out" 2>"$scratch/refused.err"; rc=$?
check "an installed fallback preserves the native rename hint and refusal" \
    '[ $rc -eq 1 ] && grep -q "cannot honour --llama-server" "$scratch/refused.err" &&
     grep -Fq "did you mean \"metis16\"?" "$scratch/refused.err" &&
     grep -q "accepted, registry/architectures.json" "$scratch/refused.err" &&
     grep -q "tools/ci/arch_drift_check.py" "$scratch/refused.err" &&
     grep -q "docs/model-coverage.md" "$scratch/refused.err"'
"${iso[@]}" "$bin" serve --device cpu -m "$scratch/alien.gguf" --lemonade-cache "$lc" --print-backend \
    --alias pinned-name --parallel 2 >"$scratch/s9c.out" 2>"$scratch/s9c.err"; rc=$?
j=$(grep '^{' "$scratch/s9c.out" | tail -1)
check "options plain llama-server takes reach Lemonade's argv (--alias, --parallel)" \
    '[ $rc -eq 0 ] && [ "$(field "$j" "(\" \".join(d[\"argv\"]).count(\"--alias pinned-name\"), \" \".join(d[\"argv\"]).count(\"-np 2\"))")" = "(1, 1)" ]'

# 10. --device hrx (pi-npuload/cl-review on #4695): the through child is Lemonade's Vulkan server, not an HRX process --
#     no hrx-keepalive on HRX0 for it, and the HRX context rule does not cap its -c
ka="$scratch/keepalive"; printf '#!/bin/sh\ntouch "%s.ran"; sleep 60\n' "$ka" >"$ka"; chmod +x "$ka"
if start10() { local log=$1; shift
        "${iso[@]}" ONEBIT_HRX_KEEPALIVE_BIN="$ka" "$bin" serve --device hrx --port 0 "$@" >"$log" 2>&1 &
        pid=$!; port=$(serve_port_wait "$log" "$pid") || return 1
        for _ in $(seq 1 100); do curl -sf "localhost:$port/health" >/dev/null 2>&1 && break; sleep 0.2; done; }
   start10 "$scratch/s10.log" -m "$scratch/alien-long.gguf" --lemonade-cache "$lc"; then
    sleep 1
    check "--device hrx: a through serve starts no hrx-keepalive" \
        '[ ! -e "$ka.ran" ] && ! grep -q "hrx-keepalive" "$scratch/s10.log"'
    child=$(pgrep -P "$pid" -f "llamacpp/vulkan/llama-server" | head -1)
    check "--device hrx: the HRX ctx rule leaves the through child's argv alone (no -c added)" \
        '[ -n "$child" ] && ! tr "\0" " " </proc/$child/cmdline | grep -q " -c " && ! grep -q "memory: .*context" "$scratch/s10.log"'
    stop
else
    check "serve started with --device hrx for the through model" false
fi

if [ $fail -ne 0 ]; then for f in "$scratch"/s*.log "$scratch"/s4.err; do echo "--- $f"; tail -15 "$f"; done; echo FAIL; exit 1; fi
echo PASS
