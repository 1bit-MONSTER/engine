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
# How `1bit serve` routes a PrismML Hadamard-folded file (Ternary Bonsai; prism.hadamard.* keys,
# docs/hrx.md), without a GPU:
#   - --device auto sends a converted file (tools/ternary_to_q4_0.py) to HRX0,
#   - --device cpu refuses it (only the HRX route is checked for these files),
#   - a file in PrismML's ternary types goes to HRX0 too (llama.cpp #62), with or without
#     prism.hadamard keys, and --device cpu refuses it with the converter's name,
#   - --device vulkan is selectable again (P3, owner ruling 12-15 on RFC #213): without the module the refusal
#     names -DONEBIT_LLAMA_VULKAN_DL=ON, and with it the device check passes,
#   - a plain file with --device auto still goes to HRX0 with HRX, else to the CPU.
#
# usage: tests/prism_route.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: prism_route.sh path/to/1bit}
# --device auto's route: HRX0 in a build with HRX; the CPU (no --device) in one without, like CI's
gpu=None
if grep -q "^ONEBIT_HRX:BOOL=ON" "$(dirname "$bin")/CMakeCache.txt" 2>/dev/null; then gpu=HRX0; fi
where=$([ "$gpu" = None ] && echo "the CPU" || echo "$gpu")
scratch=$(mktemp -d)
trap 'kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null; rm -rf "$scratch"' EXIT
pid=
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

python3 - "$scratch" <<'PY'
import struct, sys
def gguf(path, prism, file_type):
    kv = []
    def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv.append(s("general.architecture") + struct.pack("<I", 8) + s("qwen35"))
    kv.append(s("general.file_type") + struct.pack("<I", 4) + struct.pack("<I", file_type))
    if prism:
        names = [b"output.weight", b"blk.0.ffn_up.weight"]
        kv.append(s("prism.hadamard.weight_names") + struct.pack("<I", 9) + struct.pack("<IQ", 8, len(names))
                  + b"".join(struct.pack("<Q", len(n)) + n for n in names))
        kv.append(s("prism.hadamard.version") + struct.pack("<I", 4) + struct.pack("<I", 1))
    open(path, "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))
gguf(sys.argv[1] + "/bonsai-q4_0.gguf", True, 2)
gguf(sys.argv[1] + "/bonsai-ptq1_0.gguf", True, 143)
gguf(sys.argv[1] + "/bonsai-pq2_0-plain.gguf", False, 141)
gguf(sys.argv[1] + "/plain.gguf", False, 2)
PY

# a backend that records how it was started, then answers /health
cat > "$scratch/backend.py" <<'PY'
#!/usr/bin/env python3
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
argv = sys.argv[1:]
port = int(argv[argv.index("--port") + 1])
open(os.environ["RECORD"], "w").write(json.dumps({"argv": argv}))
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        b = b'{"status":"ok"}'
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
HTTPServer(("127.0.0.1", port), H).serve_forever()
PY
chmod +x "$scratch/backend.py"

refused=$("$bin" serve -m "$scratch/bonsai-q4_0.gguf" --device cpu --port 1 --llama-server "$scratch/backend.py" 2>&1)
check "--device cpu refuses a Hadamard-folded file" '[[ "$refused" == *"Hadamard-folded"* ]]'
refused=$("$bin" serve -m "$scratch/bonsai-pq2_0-plain.gguf" --device cpu --port 1 --llama-server "$scratch/backend.py" 2>&1)
check "--device cpu refuses PrismML ternary types with the converter's name" '[[ "$refused" == *"ternary_to_q4_0.py"* ]]'
refused=$("$bin" serve -m "$scratch/bonsai-q4_0.gguf" --device vulkan --port 1 --llama-server "$scratch/backend.py" 2>&1)
# P3 (owner ruling 12-15 on RFC #213): Vulkan is selectable again. A tree without the module beside the binary is told
# the build option; a tree with it gets past the device check entirely (the .gguf launch arm is the follow-up).
if [ -e "$(dirname "$bin")/libggml-vulkan.so" ]; then
    check "--device vulkan with the module present is not refused as removed" '[[ "$refused" != *"--device vulkan was removed"* ]]'
else
    check "--device vulkan without the module names the build option, not a removal" '[[ "$refused" == *"-DONEBIT_LLAMA_VULKAN_DL=ON"* ]]'
fi

run() {  # <model> <record>: serve with --device auto until the backend has recorded its start
    # --port 0: the kernel picks and serve reports it; this test reads its result from the backend's record file, so
    # it needs no readiness parse - and nothing is picked and released before serve binds (engine #1485)
    RECORD="$2" "$bin" serve -m "$1" --device auto --port 0 --llama-server "$scratch/backend.py" >"$2.log" 2>&1 &
    pid=$!
    # the liveness half of serve_port_wait, which these two need without the parse: a serve that dies at once must fail
    # in a tenth of a second with its log, not ten seconds later as a parse error from the record file
    for _ in $(seq 1 100); do [ -s "$2" ] && break; kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
    kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
}
field() { python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2"; }

run "$scratch/bonsai-q4_0.gguf" "$scratch/b.json"
check "--device auto sends a Hadamard-folded file to HRX0" '[ "$(field "$scratch/b.json" "r[\"argv\"][r[\"argv\"].index(\"--device\")+1]")" = HRX0 ]'
run "$scratch/bonsai-ptq1_0.gguf" "$scratch/t.json"
check "--device auto sends a PTQ1_0 file to HRX0" '[ "$(field "$scratch/t.json" "r[\"argv\"][r[\"argv\"].index(\"--device\")+1]")" = HRX0 ]'
run "$scratch/bonsai-pq2_0-plain.gguf" "$scratch/p.json"
check "--device auto sends an unrotated PQ2_0 file to HRX0" '[ "$(field "$scratch/p.json" "r[\"argv\"][r[\"argv\"].index(\"--device\")+1]")" = HRX0 ]'
run "$scratch/plain.gguf" "$scratch/plain.json"
check "a plain file still goes to $where" '[ "$(field "$scratch/plain.json" "r[\"argv\"][r[\"argv\"].index(\"--device\")+1] if \"--device\" in r[\"argv\"] else None")" = "$gpu" ]'

if [ $fail -ne 0 ]; then for f in "$scratch"/*.log; do echo "--- $f"; cat "$f"; done; echo FAIL; exit 1; fi
echo PASS
