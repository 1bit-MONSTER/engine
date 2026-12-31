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
# `1bit serve` refuses a model the box has no memory for before any backend starts (docs/serve.md,
# "Will it fit?"), without a GPU: a GGUF header extended to a sparse 4 TiB file stands in for a
# model no box holds, tests/fake_backend.py for llama-server.
#   - refused in under 2 s, one line naming what it needs and what is free, no backend started,
#   - --no-mem-check and ONEBIT_MEM_CHECK=0 skip the check,
#   - a small model starts as before, and serve logs its estimate,
#   - --mem-check prints the estimate and exits 0 (fits) or 3 (does not).
#
# usage: tests/mem_admit_route.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: mem_admit_route.sh path/to/1bit}
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=tests/serve_port.sh
. "$here/serve_port.sh"   # serve_port_wait: read back the port serve bound instead of guessing one (engine #1485)
scratch=$(mktemp -d)
pids=()
cleanup() {
    for p in "${pids[@]}"; do pkill -9 -P "$p" 2>/dev/null; kill -9 "$p" 2>/dev/null; done
    wait 2>/dev/null
    rm -rf "$scratch"
}
trap cleanup EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
export FAKE_BACKEND_EVENTS="$scratch/events"

if [ ! -r /proc/meminfo ]; then echo "SKIP: no /proc/meminfo, serve does not check memory here"; exit 0; fi

python3 - "$scratch" <<'PY'
import os, struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
def u32(k, v): return s(k) + struct.pack("<I", 4) + struct.pack("<I", v)
kv = [s("general.architecture") + struct.pack("<I", 8) + s("qwen3"), u32("qwen3.block_count", 28),
      u32("qwen3.context_length", 40960), u32("qwen3.embedding_length", 1024), u32("qwen3.attention.head_count", 16),
      u32("qwen3.attention.head_count_kv", 8)]
for name, size in (("huge", 4 << 40), ("small", 0)):
    p = f"{sys.argv[1]}/{name}.gguf"
    with open(p, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))
    if size:
        os.truncate(p, size)
PY

t0=$(date +%s%N)
# --port 0 and no readiness parse: this serve is refused before it binds anything, so the port is irrelevant
"$bin" serve -m "$scratch/huge.gguf" --device cpu -c 4096 --port 0 \
    --llama-server "$here/fake_backend.py" >"$scratch/huge.log" 2>&1
rc=$?
ms=$((($(date +%s%N) - t0) / 1000000))
check "a 4 TiB model is refused (rc $rc) in under 2 s (${ms} ms)" '[ "$rc" = 3 ] && [ "$ms" -lt 2000 ]'
check "  in one line with the numbers" '[ "$(wc -l < "$scratch/huge.log")" = 1 ] && grep -q "huge does not fit: need 4096.72 GiB (huge.gguf: weights 4096.00 + KV/state 0.22 + compute 0.50) at ctx 4096, free .* GiB (MemAvailable" "$scratch/huge.log"'
check "  before any backend started" '[ ! -e "$scratch/events" ] && ! grep -q "on cpu" "$scratch/huge.log"'

for how in flag env; do
    if [ $how = flag ]; then
        "$bin" serve -m "$scratch/huge.gguf" --device cpu --port 0 --no-mem-check \
            --llama-server "$here/fake_backend.py" >"$scratch/skip-$how.log" 2>&1 &
    else
        ONEBIT_MEM_CHECK=0 "$bin" serve -m "$scratch/huge.gguf" --device cpu --port 0 \
            --llama-server "$here/fake_backend.py" >"$scratch/skip-$how.log" 2>&1 &
    fi
    pid=$!; pids+=("$pid")
    port=$(serve_port_wait "$scratch/skip-$how.log" "$pid") || { echo "FAIL serve never reported a port ($how)"; cat "$scratch/skip-$how.log"; exit 1; }
    code=000
    for _ in $(seq 1 100); do code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/health"); [ "$code" = 200 ] && break; sleep 0.1; done
    check "--no-mem-check ($how) skips the check: the backend starts ($code)" '[ "$code" = 200 ] && ! grep -q "does not fit" "$scratch/skip-$how.log"'
    kill "$pid"; wait "$pid" 2>/dev/null
done

"$bin" serve -m "$scratch/small.gguf" --device cpu -c 4096 --port 0 \
    --llama-server "$here/fake_backend.py" >"$scratch/small.log" 2>&1 &
pid=$!; pids+=("$pid")
port=$(serve_port_wait "$scratch/small.log" "$pid") || { echo "FAIL serve never reported a port"; cat "$scratch/small.log"; exit 1; }
code=000
for _ in $(seq 1 100); do code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/health"); [ "$code" = 200 ] && break; sleep 0.1; done
check "a small model starts ($code)" '[ "$code" = 200 ]'
check "  and serve logs its estimate" 'grep -q "1bit serve: memory: need 0.72 GiB (small.gguf: weights 0.00 + KV/state 0.22 + compute 0.50) at ctx 4096, free" "$scratch/small.log"'
kill "$pid"; wait "$pid" 2>/dev/null

out=$("$bin" serve -m "$scratch/small.gguf" --device cpu -c 4096 --mem-check 2>"$scratch/small.err"); rc=$?
check "--mem-check on a small model: fits, rc 0" '[ "$rc" = 0 ] && [[ "$out" == "small: fits: need 0.72 GiB"* ]]'
check "explicit CPU --mem-check on small.gguf is silent on stderr" '[ ! -s "$scratch/small.err" ]'
out=$("$bin" serve -m "$scratch/huge.gguf" --device cpu -c 4096 --mem-check 2>"$scratch/huge.err"); rc=$?
check "--mem-check on a huge one: does not fit, rc 3" '[ "$rc" = 3 ] && [[ "$out" == "huge: does not fit: need"* ]]'
check "explicit CPU --mem-check on huge.gguf is silent on stderr" '[ ! -s "$scratch/huge.err" ]'

# engine#4644: the in-process HRX arm (the default GGUF route: its Launch argv is a description, "1bit in-process
# <model>", with no --device token) is priced and capped by default_ctx like the child route. A 1M-ctx no-FA model
# (inkling2_loop header) must print the serving-ctx-by-default cap line and --mem-check must price the capped ctx.
# Needs the box's GTT reading; without one default_ctx leaves the command line alone and this part is skipped.
if ls /sys/class/drm/card*/device/mem_info_gtt_total >/dev/null 2>&1; then
python3 - "$scratch/cap.gguf" <<'PY'
import os, struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
def u32(k, v): return s(k) + struct.pack("<I", 4) + struct.pack("<I", v)
def u32s(k, vs): return s(k) + struct.pack("<I", 9) + struct.pack("<I", 4) + struct.pack("<Q", len(vs)) + b"".join(struct.pack("<I", v) for v in vs)
kv = [s("general.architecture") + struct.pack("<I", 8) + s("inkling2_loop"),
      u32("inkling2_loop.block_count", 24), u32("inkling2_loop.context_length", 1048576),
      u32("inkling2_loop.embedding_length", 2304), u32s("inkling2_loop.attention.head_count", [24] * 24),
      u32s("inkling2_loop.attention.head_count_kv", [8] * 24), u32("inkling2_loop.attention.key_length", 128),
      u32("inkling2_loop.attention.value_length", 128), u32("inkling2_loop.attention.sliding_window", 1024)]
p = sys.argv[1]
with open(p, "wb") as f:
    f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))
os.truncate(p, 2 << 30)
PY
    out=$("$bin" serve -m "$scratch/cap.gguf" --device hrx --mem-check 2>&1); rc=$?
    check "in-process HRX arm, 1M-ctx no-FA model, --mem-check: fits (rc $rc)" '[ "$rc" = 0 ]'
    check "  prints the serving-ctx-by-default cap line" 'echo "$out" | grep -q "is above 262144 with no flash attention, so serving ctx .* by default"'
    sc=$(echo "$out" | sed -n 's/.*serving ctx \([0-9]*\) .*/\1/p' | head -1)
    mc=$(echo "$out" | sed -n 's/.* at ctx \([0-9]*\),.*/\1/p' | head -1)
    check "  --mem-check is priced at the capped ctx: serving ctx $sc, estimate at ctx $mc (4096..65536)" \
        '[ -n "$sc" ] && [ "$sc" = "$mc" ] && [ "$sc" -le 65536 ] && [ "$sc" -ge 4096 ]'
else
    echo "SKIP in-process HRX default-ctx cap: no amdgpu GTT reading on this box"
fi

if [ $fail -ne 0 ]; then for f in "$scratch"/*.log; do echo "--- $f"; cat "$f"; done; echo FAIL; exit 1; fi
echo PASS
