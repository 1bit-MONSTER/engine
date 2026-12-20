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
# engine#3847 row #3858: a Hugging Face safetensors checkpoint loads straight into `1bit serve`.
# A directory with config.json + *.safetensors (here a quantised checkpoint: Quark FP8 E4M3, one of
# the families convert-hf decodes) is converted at load to a GGUF in the loader cache, and the GGUF
# route serves that file -- no manual `1bit convert-hf` first. A second start reuses the cached
# GGUF, a changed checkpoint gets a new cache entry, and a directory that is not a checkpoint is
# still refused by name. CPU only; the backend is a fake that records its argv.
#
# usage: tests/serve_hf_checkpoint.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: serve_hf_checkpoint.sh path/to/1bit}
here=$(cd "$(dirname "$0")" && pwd)
scratch=$(mktemp -d)
trap 'kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null; rm -rf "$scratch"' EXIT
pid=
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

# the fixture: the convert-hf suite's own FP8 checkpoint builder (tests/hf2gguf_convert_test.py), so the
# quantised shapes stay in one place. Skip (77) where its gguf-py reference is missing, as that suite does.
if ! python3 - "$here/.." "$scratch" <<'PY'
import importlib.util, os, sys
repo, scratch = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location(
    "hf2gguf_convert_test", os.path.join(repo, "tests", "hf2gguf_convert_test.py"))
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)
d = os.path.join(scratch, "ck")
os.makedirs(d)
t.fp8_checkpoint(d)
PY
then
    echo "SKIP serve_hf_checkpoint: could not build the quantised checkpoint fixture (no gguf-py)"
    exit 77
fi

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

run() {  # <record> <model path> [serve args]
    RECORD="$1" ONEBIT_HF_CACHE="$scratch/cache" "$bin" serve -m "$2" --port 0 --llama-child \
        --llama-server "$scratch/backend.py" "${@:3}" >"$1.log" 2>&1 &
    pid=$!
    for _ in $(seq 1 200); do [ -s "$1" ] && break; kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
    kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
}
field() { python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2"; }
after() { field "$1" "r[\"argv\"][r[\"argv\"].index(\"$2\")+1] if \"$2\" in r[\"argv\"] else None"; }

# 1. First start: the checkpoint directory is converted at load, and the backend is handed the cached GGUF.
run "$scratch/first.json" "$scratch/ck" --device cpu
check "the first start converts the checkpoint at load" 'grep -q "converting at load (bf16)" "$scratch/first.json.log"'
check "  and says what it wrote" 'grep -q "converted at load: arch qwen3" "$scratch/first.json.log"'
gguf1=$(after "$scratch/first.json" -m)
check "the backend is spawned on a GGUF in the cache, not on the directory" '[ "$gguf1" != "$scratch/ck" ] && [ "${gguf1%.gguf}" != "$gguf1" ] && [[ "$gguf1" == "$scratch/cache/"*".gguf" ]]'
check "  and that file exists and is a GGUF" '[ -s "$gguf1" ] && [ "$(head -c 4 "$gguf1")" = GGUF ]'
check "  and the directory itself is still a directory of safetensors" '[ -s "$scratch/ck/model.safetensors" ] && [ ! -e "$scratch/ck/model.gguf" ]'
check "  no temporary conversion file is left behind" '[ -z "$(find "$scratch/cache" -name "*.tmp.*" 2>/dev/null)" ]'
check "--device cpu still runs no GPU layers on the converted GGUF" '[ "$(after "$scratch/first.json" -ngl)" = 0 ]'

# 2. Second start: the same checkpoint reuses the cache entry -- one conversion, one file.
run "$scratch/second.json" "$scratch/ck" --device cpu
check "the second start reuses the cached GGUF" 'grep -q "cached GGUF" "$scratch/second.json.log" && ! grep -q "converting at load" "$scratch/second.json.log"'
check "  the same file is served" '[ "$(after "$scratch/second.json" -m)" = "$gguf1" ]'
check "  and the cache holds exactly one GGUF for it" '[ "$(find "$scratch/cache" -maxdepth 1 -name "*.gguf" | wc -l)" = 1 ]'

# 3. A changed checkpoint (same directory, different config bytes) gets its own cache entry, not the old GGUF.
cp -r "$scratch/ck" "$scratch/ck2"
python3 - "$scratch/ck2/config.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c["rms_norm_eps"] = 1e-06
json.dump(c, open(sys.argv[1], "w"))
PY
run "$scratch/changed.json" "$scratch/ck2" --device cpu
gguf2=$(after "$scratch/changed.json" -m)
check "a changed checkpoint converts to its own cache entry" '[ "$gguf2" != "$gguf1" ] && [ -s "$gguf2" ]'
check "  and the first checkpoint's GGUF is untouched" '[ -s "$gguf1" ]'

# 4. A directory that is not a checkpoint keeps the old refusal instead of being converted.
mkdir -p "$scratch/notck"
echo '{"architectures":["Qwen3ForCausalLM"]}' > "$scratch/notck/config.json"
out=$(ONEBIT_HF_CACHE="$scratch/cache" timeout 20 "$bin" serve -m "$scratch/notck" --port 1 --device cpu \
      --llama-child --llama-server "$scratch/backend.py" 2>&1)
rc=$?
check "a directory without safetensors is still refused by name" '[ "$rc" != 0 ] && [[ "$out" == *"an NPU model directory runs on --device npu"* ]] && ! [[ "$out" == *"converting at load"* ]]'

# 5. A directory that is an NPU container (model.q4nx) is not taken as a HF checkpoint even with safetensors beside it.
cp -r "$scratch/ck" "$scratch/npuck"
: > "$scratch/npuck/model.q4nx"
out=$(ONEBIT_HF_CACHE="$scratch/cache" timeout 20 "$bin" serve -m "$scratch/npuck" --port 1 --device cpu \
      --llama-child --llama-server "$scratch/backend.py" 2>&1)
check "an NPU container directory is not converted as a HF checkpoint" '! [[ "$out" == *"converting at load"* ]]'

if [ "$fail" != 0 ]; then echo "serve_hf_checkpoint: FAIL"; exit 1; fi
echo "serve_hf_checkpoint: ok"
