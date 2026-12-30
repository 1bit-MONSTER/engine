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
# engine#3857 item 2 (owner 12-20, the full #3847 bar), driven through the real binary: `1bit serve -m <HF
# safetensors checkpoint dir>` converts the checkpoint ONCE into the model cache (BF16 GGUF, app/hf2gguf) and
# serves that GGUF instead -- no manual `1bit convert-hf` step. tests/hf_pack_test.cpp covers app/hf_pack.h on
# its own; this row covers the WIRING in app/serve.cpp (deleting the `if (hf_pack::is_checkpoint(o.model))`
# block there leaves the unit test green): the converted path is the one the llama-server child is given, the
# second start reuses the cache, `--device npu` refuses by name, and an architecture with no tensor-name map
# refuses loudly with nothing cached. No device: the child is the same fake backend tests/device_route.sh uses.
#
#   tests/hf_serve_test.sh <path to 1bit>
set -uo pipefail
bin=${1:?usage: hf_serve_test.sh path/to/1bit}
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/1bit-hf-serve.XXXXXX") || exit 1
trap 'rm -rf "$work"' EXIT
fail=0
ok() { echo "ok   $1"; }
check() {
    if eval "$2"; then
        echo "ok   $1"
    else
        echo "FAIL $1"
        fail=1
    fi
}

# The tiny qwen3 HF checkpoint fixture comes from the convert-hf suite's own builder.
python3 - "$here" "$work/ck" <<'PY'
import os, sys
here, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, here)
import hf2gguf_convert_test as T
os.makedirs(out)
T.checkpoint(out)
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
run() {  # <record> <model> [serve args] -> log at <record>.log
    local rec=$1 model=$2; shift 2
    RECORD="$rec" ONEBIT_Q4NX_CACHE="$cache" "$bin" serve -m "$model" --port 0 --llama-child \
        --llama-server "$work/backend.py" "$@" > "$rec.log" 2>&1 &
    local pid=$!
    for _ in $(seq 1 300); do [ -s "$rec" ] && break; kill -0 $pid 2>/dev/null || break; sleep 0.1; done
    kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null
}
model_arg() { python3 -c 'import json,sys; a=json.load(open(sys.argv[1]))["argv"]; print(a[a.index("-m")+1] if "-m" in a else "")' "$1"; }

run "$work/r1.json" "$work/ck" --device cpu
check "first start converts the HF checkpoint into the model cache" \
      'grep -q "converting the Hugging Face checkpoint" "$work/r1.json.log"'
g1=$(model_arg "$work/r1.json")
check "the llama-server child is given a cached GGUF under hf-checkpoints/" \
      'case "$g1" in *.gguf) true ;; *) false ;; esac && case "$g1" in *"/hf-checkpoints/"*) true ;; *) false ;; esac'
check "  and that file exists (and no manual convert-hf was run)" 'test -f "$g1"'
check "a dense (bf16) checkpoint prints no below-bar warning" \
      '! grep -q "is a Hugging Face quantised safetensors checkpoint" "$work/r1.json.log"'

run "$work/r2.json" "$work/ck" --device cpu
check "second start reuses the cache (no conversion)" \
      'grep -q "already converted" "$work/r2.json.log" && ! grep -q "converting the Hugging Face checkpoint" "$work/r2.json.log"'
g2=$(model_arg "$work/r2.json")
check "  and serves the same entry" '[ "$g1" = "$g2" ]'

# a quantised checkpoint (Quark FP8 E4M3, one of the families app/hf2gguf decodes per tensor) goes through
# the same hook: the directory converts at load, the child is given a cached GGUF, and it is its own entry.
python3 - "$here" "$work/ck-q" <<'PY'
import os, sys
here, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, here)
import hf2gguf_convert_test as T
os.makedirs(out)
T.fp8_checkpoint(out)
PY
run "$work/q1.json" "$work/ck-q" --device cpu
check "a quantised (Quark FP8) checkpoint directory converts at load" \
      'grep -q "converting the Hugging Face checkpoint" "$work/q1.json.log"'
gq=$(model_arg "$work/q1.json")
check "  and the child is given its cached GGUF under hf-checkpoints/" \
      'test -f "$gq" && case "$gq" in *"/hf-checkpoints/"*.gguf) true ;; *) false ;; esac'
check "  and it is not the BF16 fixture's cache entry" '[ "$gq" != "$g1" ]'
check "a quantised checkpoint warns at load with its measured number (engine#3858)" \
      'grep -q "1bit serve: warning: .* is a Hugging Face quantised safetensors checkpoint: below this engine" "$work/q1.json.log" && grep -q "95 % same-top-1 bar against the F32 parent: 69.4-84.8 % for the 4-bit families, 93.824 % for Quark FP8" "$work/q1.json.log" && grep -q "engine#3858, engine#3847, docs/serve.md" "$work/q1.json.log"'
run "$work/q2.json" "$work/ck-q" --device cpu
check "  a second start of the quantised checkpoint reuses the same entry" \
      'grep -q "already converted" "$work/q2.json.log" && [ "$(model_arg "$work/q2.json")" = "$gq" ]'
check "  and the warning is printed again on the reused start" \
      'grep -q "is a Hugging Face quantised safetensors checkpoint" "$work/q2.json.log"'

# GPTQModel can declare quantization entirely outside config.json (engine#3847).
python3 - "$here" "$work/ck-sidecar" <<'PYCODE'
import json, os, sys
here, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, here)
import hf2gguf_convert_test as T
os.makedirs(out)
T.int4_checkpoint(out, family="gptq", formats={"checkpoint_format": "gptq_v2"})
path = os.path.join(out, "config.json")
with open(path) as f:
    cfg = json.load(f)
with open(os.path.join(out, "quantize_config.json"), "w") as f:
    json.dump(cfg.pop("quantization_config"), f)
with open(path, "w") as f:
    json.dump(cfg, f)
PYCODE
for n in 1 2; do
    run "$work/sidecar$n.json" "$work/ck-sidecar" --device cpu
    check "sidecar-only GPTQ v2 warns on start $n" \
          'grep -q "is a Hugging Face quantised safetensors checkpoint" "$work/sidecar$n.json.log"'
done
check "the second sidecar-only GPTQ start reused the conversion" \
      'grep -q "already converted" "$work/sidecar2.json.log"'

# --device npu on a checkpoint dir: refused by name, nothing converted
out=$(ONEBIT_Q4NX_CACHE="$work/cache-npu" timeout 20 "$bin" serve -m "$work/ck" --device npu --port 1 2>&1); rc=$?
check "a checkpoint dir on --device npu is refused by name" \
      '[ $rc -ne 0 ] && case "$out" in *"Hugging Face safetensors checkpoint"*) true ;; *) false ;; esac'
check "  and nothing was converted for it" '[ ! -d "$work/cache-npu/hf-checkpoints" ]'

# an architecture with no tensor-name map: refused loudly, nothing cached
cp -r "$work/ck" "$work/ck-bad"
python3 - "$work/ck-bad/config.json" <<'PY'
import json, sys
p = sys.argv[1]
c = json.load(open(p))
c["architectures"] = ["MadeUpForCausalLM"]
json.dump(c, open(p, "w"))
PY
out=$(ONEBIT_Q4NX_CACHE="$work/cache-bad" timeout 60 "$bin" serve -m "$work/ck-bad" --device cpu --port 1 2>&1); rc=$?
check "an architecture with no tensor-name map is refused loudly" \
      '[ $rc -ne 0 ] && case "$out" in *"no tensor-name map for architecture"*) true ;; *) false ;; esac'
check "  and nothing is cached for it" \
      'if [ -d "$work/cache-bad/hf-checkpoints" ]; then [ -z "$(ls -A "$work/cache-bad/hf-checkpoints" | grep -v "\.tmp\.")" ]; else true; fi'

if [ $fail = 0 ]; then echo "hf_serve_test: ok"; else echo "hf_serve_test: FAILED"; fi
exit $fail
