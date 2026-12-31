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
# engine#4611 follow-up (orchestrator 12-17 06:20): an in-process route asked for `--device hrx` with NO HRX device in
# THIS process must never load the model on the CPU while serve prints "on hrx (1bit)". Measured 12-17 on the shipped
# package 1bit (a build without ONEBIT_LLAMA_HRX_DL): `1bit llama-probe` -> "ggml devices (1): [0] CPU", the load log
# `load_tensors: layer N assigned to device CPU` for every layer, and Swift-1.5 IQ2_XS answered at 8.0 tok/s on the
# CPU. serve now asks the ggml roster (after the module is loaded) and falls back to the llama-server child, which
# has HRX, with the reason printed.
#
# No GPU and no weights: a header-only GGUF and a fake child server (the hrx_runtime_route.sh fixture).
# usage: tests/inproc_hrx_guard_test.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: inproc_hrx_guard_test.sh path/to/1bit}
[ -x "$bin" ] || { echo "no binary at $bin"; exit 4; }
scratch=$(mktemp -d)
pid=
trap 'kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null; rm -rf "$scratch"' EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
unset GGML_BACKEND_PATH ONEBIT_HRX_BACKEND

# A build whose ggml roster HAS an HRX device (a DL build with libggml-hrx.so beside the binary) never takes this
# path: the guard's subject - an hrx route with no HRX device in the process - does not exist there.
if "$bin" llama-probe 2>/dev/null | grep -q "HRX"; then
    echo "this build has an HRX device in-process (llama-probe); the guard's subject does not apply -- skipping"
    exit 77
fi

# A real GGUF when one is on the box: with it the OLD behaviour is unmistakable (the in-process route loads the
# model on the CPU and prints "served in this process"), so the row catches the bug itself and not only the message.
# Without one, a header-only fixture still exercises the route decision (the in-process load fails on metadata).
model=${ONEBIT_INPROC_TEST_GGUF:-}
if [ -z "$model" ] && [ -f /data/ci/hw-gate/models/Qwen3-0.6B-Q4_K_M.gguf ]; then
    model=/data/ci/hw-gate/models/Qwen3-0.6B-Q4_K_M.gguf
fi
real_gguf=yes
if [ -z "$model" ] || [ ! -f "$model" ]; then
    real_gguf=no
    model="$scratch/plain.gguf"
    python3 - "$scratch" <<'PY'
import struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
kv = s("general.architecture") + struct.pack("<I", 8) + s("llama")
open(f"{sys.argv[1]}/plain.gguf", "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv)
PY
fi

cat > "$scratch/backend.py" <<'PY'
#!/usr/bin/env python3
import os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
open(os.environ["RECORD"], "w").write("started\n")
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        b = b'{"status":"ok"}'
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
HTTPServer(("127.0.0.1", port), H).serve_forever()
PY
chmod +x "$scratch/backend.py"

run() {  # <log> [serve args]: serve's log in <log>; its fake child writes $scratch/child.json when started
    # ONEBIT_LLAMA_SERVER, not --llama-server: the flag NAMES the child, and launch_for only prints the fall-back
    # reason ("on the llama-server child: <why>") for a route that fell back without being asked to use the child.
    local log=$1; shift
    ONEBIT_LLAMA_SERVER="$scratch/backend.py" "$bin" serve -m "$model" --port 0 --no-mem-check "$@" \
        >"$log" 2>&1 &
    pid=$!
    for _ in $(seq 1 100); do [ -s "$scratch/child.json" ] && break; kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
    kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; pid=
}

# 1) --device hrx with no HRX device in this process: the in-process route is NOT taken, the child is, and the reason
#    is on the line serve prints for a fall-back.
rm -f "$scratch/child.json"
RECORD="$scratch/child.json" run "$scratch/hrx.log" --device hrx
check "hrx route with no HRX device: serve names the reason" \
    'grep -q "on the llama-server child: no HRX device in this process" "$scratch/hrx.log"'
check "and it does NOT claim the model is served in this process" \
    '! grep -q "embedded in this process" "$scratch/hrx.log"'
check "the llama-server child (which has HRX) was started instead" \
    '[ -s "$scratch/child.json" ]'

# 2) --device cpu is not affected: the guard belongs to the hrx route alone, so the cpu route still tries the
#    in-process load first (the header-only fixture then fails it and falls back to the child, as before).
rm -f "$scratch/child.json"
unset GGML_HRX_DISABLE
RECORD="$scratch/child.json" run "$scratch/cpu.log" --device cpu
# With both modules packaged, measuring Vulkan can initialize HRX before the
# embedded server applies its environment. Check the registry's own diagnostic
# even on a host where opening /dev/kfd would fail and leave no descriptor.
if [ -f "$(dirname "$bin")/libggml-hrx.so" ] && [ -f "$(dirname "$bin")/libggml-vulkan.so" ]; then
    check "cpu route: HRX sees its opt-out at registry creation" \
        'grep -q "ggml_hrx: GGML_HRX_DISABLE is set" "$scratch/cpu.log"'
fi
check "cpu route: the hrx guard's reason is not printed" \
    '! grep -q "no HRX device in this process" "$scratch/cpu.log"'
if [ "$real_gguf" = yes ]; then
    check "cpu route: the embedded server still serves the model here (positive control)" \
        'grep -q "embedded in this process" "$scratch/cpu.log"'
else
    # engine#3848 PR 0: the embedded fork loader is the route; a header-only fixture ends serve with its load
    # error instead of spawning a child (the guard's subject is the hrx reason, not this fallback).
    check "cpu route: the embedded route is selected (no HRX guard reason, no child)" \
        'grep -q "embedded in this process" "$scratch/cpu.log" && [ ! -s "$scratch/child.json" ]'
fi

if [ $fail = 0 ]; then echo "inproc_hrx_guard: OK"; else echo "inproc_hrx_guard: FAILED"; fi
exit $fail
