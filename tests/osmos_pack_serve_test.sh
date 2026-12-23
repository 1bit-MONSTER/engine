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
# engine#3855: `1bit serve -m <libosmos pack>` resolves osmos.json, maps its Engram table to --ple, passes the
# stock GGUF to the llama-server child, and assembles delta/patch once into the model cache and reuses it.
# No model, no device: fake backend as in tests/hf_serve_test.sh.
#
#   tests/osmos_pack_serve_test.sh <path to 1bit>
set -uo pipefail
bin=${1:?usage: osmos_pack_serve_test.sh path/to/1bit}
work=$(mktemp -d "${TMPDIR:-/tmp}/1bit-osmos-serve.XXXXXX") || exit 1
trap 'rm -rf "$work"' EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

# tiny GGUFs (F32 tensor, enough for route inspection; the child is the fake backend)
python3 - "$work" <<'PY'
import os, struct, sys
work = sys.argv[1]
def gstr(s):
    b = s.encode(); return struct.pack("<Q", len(b)) + b
def kv_str(k, v): return gstr(k) + struct.pack("<I", 8) + gstr(v)
def kv_u32(k, v): return gstr(k) + struct.pack("<I", 4) + struct.pack("<I", v)
def gguf(arch, kvs, tensors):
    kv = kv_str("general.architecture", arch) + kv_u32("general.alignment", 32) + b"".join(kvs)
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 2 + len(kvs)) + kv
    rel = []; cur = 0
    for name, dims, ty, data in tensors:
        cur = (cur + 31)//32*32; rel.append(cur); cur += len(data)
    for (name, dims, ty, data), r in zip(tensors, rel):
        header += gstr(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        header += struct.pack("<IQ", ty, r)
    data0 = (len(header) + 31)//32*32
    out = bytearray(header); out.extend(b"\0" * (data0 - len(out)))
    for (name, dims, ty, data), r in zip(tensors, rel):
        out.extend(b"\0" * max(0, data0 + r - len(out))); out.extend(data)
    return bytes(out)
base = gguf("qwen4exp", [kv_str("base.key", "base")], [("t.a", [2, 2], 0, b"\x01" * 16)])
delta = gguf("qwen4exp", [kv_str("osmos.delta", "1")], [("t.a", [2, 2], 0, b"\x02" * 16)])
os.makedirs(work + "/stock", exist_ok=True)
open(work + "/stock/base.gguf", "wb").write(base)
open(work + "/stock/engram.gguf", "wb").write(b"engram")
open(work + "/stock/picks.bin", "wb").write(b"picks")
open(work + "/stock/osmos.json", "w").write('{"pack":"stock","model":"base.gguf","engram":"engram.gguf","picks":"picks.bin","drafter":"inline"}\n')
os.makedirs(work + "/delta", exist_ok=True)
open(work + "/delta/base.gguf", "wb").write(base)
open(work + "/delta/delta.gguf", "wb").write(delta)
open(work + "/delta/osmos.json", "w").write('{"pack":"delta","model":"base.gguf","delta":"delta.gguf"}\n')
os.makedirs(work + "/bad", exist_ok=True)
open(work + "/bad/osmos.json", "w").write('{"pack":"bad"}\n')
PY

cat > "$work/backend.py" <<'PY'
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
chmod +x "$work/backend.py"

cache=$work/cache
run() {
    local rec=$1 model=$2; shift 2
    RECORD="$rec" ONEBIT_Q4NX_CACHE="$cache" "$bin" serve -m "$model" --port 0 --llama-child \
        --llama-server "$work/backend.py" --device cpu "$@" > "$rec.log" 2>&1 &
    local pid=$!
    for _ in $(seq 1 300); do [ -s "$rec" ] && break; kill -0 $pid 2>/dev/null || break; sleep 0.1; done
    kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
}
argval() { python3 -c 'import json,sys; a=json.load(open(sys.argv[1]))["argv"]; k=sys.argv[2]; print(a[a.index(k)+1] if k in a else "")' "$1" "$2"; }

run "$work/r1.json" "$work/stock"
check "stock pack is accepted (not refused by structure)" '! grep -q "is a libosmos pack whose model is a GGUF" "$work/r1.json.log" && grep -q "libosmos pack stock" "$work/r1.json.log"'
check "  stock pack warns at load with its measured number (engine#3855)" \
      'grep -q "1bit serve: warning: .* is a libosmos pack (osmos.json): below this engine" "$work/r1.json.log" && grep -q "95 % same-top-1 bar: 91.667 % against F32" "$work/r1.json.log"'
check "  child gets the stock GGUF" '[ "$(argval "$work/r1.json" -m)" = "$work/stock/base.gguf" ]'
check "  engram table is passed as --ple" '[ "$(argval "$work/r1.json" --ple)" = "$work/stock/engram.gguf" ]'
check "  the --ple table warns at load with the PLE split's measured number (engine#3852)" \
      'grep -q "1bit serve: warning: .* carries its PLE (engram) table in a separate GGUF (--ple .*engram.gguf): this family is below this engine" "$work/r1.json.log" && grep -q "95 % same-top-1 bar: 90.662 % against F32" "$work/r1.json.log"'
check "  libosmos-only picks is named in the log" 'grep -q "picks file present" "$work/r1.json.log"'

run "$work/r2.json" "$work/delta"
check "delta pack assembles at load" 'grep -q "assembled libosmos pack delta" "$work/r2.json.log"'
g2=$(argval "$work/r2.json" -m)
check "  child gets a cached GGUF under cache/osmos-packs/" 'case "$g2" in *.gguf) true ;; *) false ;; esac && case "$g2" in *"/osmos-packs/"*) true ;; *) false ;; esac && test -f "$g2"'
check "  assembled bytes carry the delta tensor" 'python3 - "$g2" <<'"'"'PY'"'"'
import sys
b=open(sys.argv[1],"rb").read()
sys.exit(0 if b"\x02"*16 in b and b"\x01"*16 not in b else 1)
PY'
run "$work/r3.json" "$work/delta"
check "second start reuses the assembled entry" 'grep -q "already assembled" "$work/r3.json.log" && [ "$(argval "$work/r3.json" -m)" = "$g2" ]'

# --device npu refuses a pack by name, nothing assembled
out=$(ONEBIT_Q4NX_CACHE="$work/cache-npu" timeout 20 "$bin" serve -m "$work/delta" --device npu --port 1 2>&1); rc=$?
check "--device npu names the pack as GGUF-backed" '[ $rc -ne 0 ] && case "$out" in *"libosmos pack"*"hrx or cpu"*) true ;; *) false ;; esac'
check "  and nothing was assembled for it" '[ ! -d "$work/cache-npu/osmos-packs" ]'

# invalid manifest: named error, not the old structural refusal
out=$(ONEBIT_Q4NX_CACHE="$work/cache-bad" timeout 20 "$bin" serve -m "$work/bad" --port 1 2>&1); rc=$?
check "a pack with no model fails with a named osmos.json error" '[ $rc -ne 0 ] && case "$out" in *"osmos.json: no model path"*) true ;; *) false ;; esac'

if [ $fail = 0 ]; then echo "osmos_pack_serve_test: ok"; else echo "osmos_pack_serve_test: FAILED"; fi
exit $fail
