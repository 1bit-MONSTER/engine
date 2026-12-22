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
# How `1bit serve` applies recipes (config/recipes.json, docs/recipes.md), without a GPU:
#   - the built-in set is scoped to Qwen3.8-27B (`qwen35`) on `hrx` (config/recipes.json), so a plain
#     or MoE test file gets nothing, with or without a drafter,
#   - a recipe file's flag is added and named on stderr, and a flag serve already set wins
#     (--mtp-p-min 0.5 stays the only p-min),
#   - --no-recipes adds nothing, --recipes FILE replaces the built-in set (flags and environment),
#   - a recipe can match on the model file's metadata keys (match.gguf_keys): a file that carries
#     every listed key matches, the same architecture without it does not, and a non-list is refused,
#   - a recipe can match on general.file_type (match.file_type, a list of integers): the quantisation is
#     a VALUE, and key presence cannot express it. The shipped set uses it to keep the Bonsai draft length
#     on PrismML's ternary types: prism.hadamard.version is stamped by tools/hadamard_fold.py on rotated
#     files too, so key matching was capping our rotated NVFP4 arms at 2 drafts (regression, below),
#   - the qwen4exp (Qwen3.8-Flash-Next) recipes are hrx-only: GGML_HRX_GRAPH_PROGRAM_CACHE=128 and -ub 2048 (engine #572),
#     added once, and nothing for another architecture on hrx or for qwen4exp on cpu,
#   - a recipe flag with a llama-server environment variable (-ub: LLAMA_ARG_UBATCH) is not added over that
#     variable, because llama-server's command line beats its environment, nor over the underscore spelling
#     (--ubatch_size) that llama-server's parser reads as --ubatch-size,
#   - a malformed recipe file stops serve with the reason.
#
# usage: tests/recipes_route.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: recipes_route.sh path/to/1bit}
scratch=$(mktemp -d)
trap 'kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null; rm -rf "$scratch"' EXIT
pid=
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

python3 - "$scratch" <<'PY'
import struct, sys
def gguf(path, arch="llama", ints=None, strs=None, tensors=()):
    kv = []
    def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv.append(s("general.architecture") + struct.pack("<I", 8) + s(arch))
    for k, v in (ints or {}).items():
        kv.append(s(k) + struct.pack("<I", 4) + struct.pack("<I", v))
    for k, v in (strs or {}).items():
        kv.append(s(k) + struct.pack("<I", 8) + s(v))
    # tensor-info entries (name, 1 dim of 1, F32, offset 0): the header walk only needs the names; a
    # qwen35 file that declares nextn_predict_layers must also name its nextn.* block to count as a head
    ti = b"".join(s(t) + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<I", 0) + struct.pack("<Q", 0) for t in tensors)
    open(path, "wb").write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv) + ti)
d = sys.argv[1]
gguf(d + "/moe.gguf", "qwen3moe", {"qwen3moe.expert_count": 128})
gguf(d + "/plain.gguf")
gguf(d + "/draft.gguf", "dflash", {"dflash.block_size": 8})
gguf(d + "/prism.gguf", "qwen35", {"general.file_type": 143}, strs={"prism.hadamard.version": "1"})   # PrismML ternary (PTQ1_0), folded
gguf(d + "/plainq35.gguf", "qwen35")                                      # same architecture, no PrismML key
# Two qwen35 arms with the same folded metadata key and the same in-file MTP head, told apart only by
# general.file_type: PrismML's ternary Bonsai (143) and our rotated NVFP4 arm (39, MXFP4).
_MTP = ("nextn.eh_proj", "nextn.enorm", "nextn.hnorm")
gguf(d + "/bonsai.gguf", "qwen35", {"general.file_type": 143, "qwen35.nextn_predict_layers": 1},
     strs={"prism.hadamard.version": "1"}, tensors=_MTP)
gguf(d + "/rot.gguf", "qwen35", {"general.file_type": 39, "qwen35.nextn_predict_layers": 1},
     strs={"prism.hadamard.version": "1", "prism.hadamard.sign_mode": "identity"}, tensors=_MTP)
gguf(d + "/q4exp.gguf", "qwen4exp", {"qwen4exp.expert_count": 128})        # Qwen3.8-Flash-Next's architecture
open(d + "/gk.json", "w").write("""{"recipes": [{"id": "gk", "match": {"architecture": ["qwen35"],
  "gguf_keys": ["prism.hadamard.version"]}, "args": ["--spec-draft-n-max", "2"], "measured": "test"}]}""")
open(d + "/gkbad.json", "w").write("""{"recipes": [{"id": "gkbad", "match": {"gguf_keys": "prism.hadamard.version"},
  "args": ["--spec-draft-n-max", "2"], "measured": "test"}]}""")
open(d + "/ft.json", "w").write("""{"recipes": [{"id": "ft", "match": {"architecture": ["qwen35"], "file_type": [143]},
  "args": ["--threads", "7"], "measured": "test"}]}""")
open(d + "/ftbad.json", "w").write("""{"recipes": [{"id": "ftbad", "match": {"file_type": 143},
  "args": ["--threads", "7"], "measured": "test"}]}""")
open(d + "/gkorder.json", "w").write("""{"recipes": [
  {"id": "gkb", "match": {"architecture": ["qwen35"], "gguf_keys": ["prism.hadamard.version"]},
   "args": ["--spec-draft-n-max", "2"], "measured": "test"},
  {"id": "gkg", "match": {"architecture": ["qwen35"]}, "args": ["--spec-draft-n-max", "3"], "measured": "test"}]}""")
open(d + "/pmin.json", "w").write("""{"recipes": [{"id": "pmin", "match": {"drafter": ["dflash"]},
  "args": ["--spec-draft-p-min", "0"], "measured": "test"}]}""")
open(d + "/ubu.json", "w").write("""{"recipes": [
  {"id": "ubu", "match": {"architecture": ["llama"]}, "args": ["--ubatch_size", "512"], "measured": "test"},
  {"id": "ub", "match": {"architecture": ["llama"]}, "args": ["-ub", "999"], "measured": "test"}]}""")
open(d + "/ub.json", "w").write("""{"recipes": [{"id": "ub", "match": {"architecture": ["llama"]},
  "args": ["-ub", "999"], "measured": "test"}]}""")
open(d + "/mine.json", "w").write("""{"recipes": [{"id": "mine", "match": {"architecture": ["llama"]},
  "args": ["--threads", "7"], "env": {"ONEBIT_RECIPE_TEST": "1"}, "measured": "test"}]}""")
open(d + "/bad.json", "w").write("""{"recipes": [{"id": "bad", "match": {"archtecture": ["llama"]},
  "args": ["--threads", "7"], "measured": "test"}]}""")
PY

# a backend that records how it was started, then answers /health
cat > "$scratch/backend.py" <<'PY'
#!/usr/bin/env python3
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
argv = sys.argv[1:]
port = int(argv[argv.index("--port") + 1])
env = {k: v for k, v in os.environ.items() if k.startswith("GGML_") or k.startswith("ONEBIT_RECIPE")}
open(os.environ["RECORD"], "w").write(json.dumps({"argv": argv, "env": env}))
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        b = b'{"status":"ok"}'
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
HTTPServer(("127.0.0.1", port), H).serve_forever()
PY
chmod +x "$scratch/backend.py"

run() {  # <model> <record> [serve args]: serve with --device ${SERVE_DEVICE:-auto} until the backend has recorded its start
    # --port 0: the kernel picks and serve reports it; this test reads the backend's record file, so no readiness
    # parse is needed, and nothing is picked and released before serve binds (engine #1485)
    env -u GGML_Q4_0_HADAMARD -u GGML_W4A4_TENSORS -u ONEBIT_RECIPE_TEST -u GGML_HRX_GRAPH_PROGRAM_CACHE \
        RECORD="$2" "$bin" serve -m "$1" --device "${SERVE_DEVICE:-auto}" \
        --port 0 --llama-server "$scratch/backend.py" "${@:3}" >"$2.log" 2>&1 &
    pid=$!
    # the liveness half of serve_port_wait, which these two need without the parse: a serve that dies at once must fail
    # in a tenth of a second with its log, not ten seconds later as a parse error from the record file
    for _ in $(seq 1 100); do [ -s "$2" ] && break; kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
    kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
}
field() { python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2"; }
after() { field "$1" "r[\"argv\"][r[\"argv\"].index(\"$2\")+1] if \"$2\" in r[\"argv\"] else None"; }
count() { field "$1" "r[\"argv\"].count(\"$2\")"; }

run "$scratch/moe.gguf" "$scratch/moe.json"
check "the built-in set adds nothing to a MoE file" '[ "$(after "$scratch/moe.json" -ub)" = None ] && ! grep -q recipe "$scratch/moe.json.log"'

run "$scratch/plain.gguf" "$scratch/dfv.json" --dflash "$scratch/draft.gguf"
check "  nor to --dflash" '[ "$(after "$scratch/dfv.json" --spec-draft-p-min)" = None ] && ! grep -q recipe "$scratch/dfv.json.log"'

SERVE_DEVICE=cpu run "$scratch/q4exp.gguf" "$scratch/q4exp.json"  # cpu by name: on a box with HRX, auto is hrx
check "the qwen4exp graph-program-cache recipe is hrx-scoped: nothing on cpu" \
      '! grep -q "hrx-graph-program-cache-128" "$scratch/q4exp.json.log"'
check "  and nothing is set for the other architectures" '[ "$(field "$scratch/moe.json" "r[\"env\"].get(\"GGML_HRX_GRAPH_PROGRAM_CACHE\")")" = None ]'
check "the qwen4exp -ub 2048 recipe is hrx-scoped too: no -ub on cpu" \
      '[ "$(after "$scratch/q4exp.json" -ub)" = None ] && ! grep -q "qwen4exp-hrx-ub2048" "$scratch/q4exp.json.log"'
# The positive case needs the HRX runtime to resolve the device; the model itself never loads (the backend is a stub),
# so skip rather than fail on a box without it.
hsalib=${IREE_HAL_AMDGPU_LIBHSA_PATH:-/opt/rocm-therock/lib/python3.14/site-packages/_rocm_sdk_core/lib/libhsa-runtime64.so.1}
if [ -e "$hsalib" ]; then
    SERVE_DEVICE=hrx run "$scratch/q4exp.gguf" "$scratch/q4exp-hrx.json"
    check "  on hrx it sets GGML_HRX_GRAPH_PROGRAM_CACHE=128 and names the recipe" \
          '[ "$(field "$scratch/q4exp-hrx.json" "r[\"env\"].get(\"GGML_HRX_GRAPH_PROGRAM_CACHE\")")" = 128 ] && grep -q "recipe hrx-graph-program-cache-128" "$scratch/q4exp-hrx.json.log"'
    check "  on hrx it adds -ub 2048 once and names the recipe (engine #572)" \
          '[ "$(after "$scratch/q4exp-hrx.json" -ub)" = 2048 ] && [ "$(count "$scratch/q4exp-hrx.json" -ub)" = 1 ] && grep -q "recipe qwen4exp-hrx-ub2048: -ub 2048" "$scratch/q4exp-hrx.json.log"'
    SERVE_DEVICE=hrx run "$scratch/plainq35.gguf" "$scratch/q35-hrx.json"
    check "  and leaves another hrx architecture alone" \
          '[ "$(field "$scratch/q35-hrx.json" "r[\"env\"].get(\"GGML_HRX_GRAPH_PROGRAM_CACHE\")")" = None ]'
    check "  nor gives another hrx architecture a micro-batch" '[ "$(after "$scratch/q35-hrx.json" -ub)" = None ]'

    # The regression: two qwen35 arms with the in-file MTP head and the same prism.hadamard.version, told apart
    # only by general.file_type. The ternary one keeps the measured 2 drafts; our rotated NVFP4 arm, which the
    # Hadamard key used to catch, keeps llama-server's 3 (n2 9.25 against n3 10.67 tok/s on the 27B rotated arm).
    ONEBIT_DEFAULT_DRAFT=1 SERVE_DEVICE=hrx run "$scratch/bonsai.gguf" "$scratch/bonsai-hrx.json"
    check "on hrx the ternary Bonsai arm gets --spec-draft-n-max 2 from bonsai-ternary-mtp-n2" \
          '[ "$(after "$scratch/bonsai-hrx.json" --spec-draft-n-max)" = 2 ] && [ "$(count "$scratch/bonsai-hrx.json" --spec-draft-n-max)" = 1 ] && grep -q "recipe bonsai-ternary-mtp-n2: --spec-draft-n-max 2" "$scratch/bonsai-hrx.json.log"'
    ONEBIT_DEFAULT_DRAFT=1 SERVE_DEVICE=hrx run "$scratch/rot.gguf" "$scratch/rot-hrx.json"
    check "  and the rotated NVFP4 arm, which carries prism.hadamard.version too, keeps 3" \
          '[ "$(after "$scratch/rot-hrx.json" --spec-draft-n-max)" = 3 ] && grep -q "recipe qwen35-mtp-max-3: --spec-draft-n-max 3" "$scratch/rot-hrx.json.log" && ! grep -q "recipe bonsai-ternary-mtp-n2" "$scratch/rot-hrx.json.log"'
    ONEBIT_DEFAULT_DRAFT=1 SERVE_DEVICE=hrx run "$scratch/rot.gguf" "$scratch/rot-nomtp.json" --no-mtp
    check "  --no-mtp still turns the head and the draft length off" \
          '[ "$(after "$scratch/rot-nomtp.json" --spec-draft-n-max)" = None ] && ! grep -q "spec-draft-n-max" "$scratch/rot-nomtp.json"'
    ONEBIT_DEFAULT_DRAFT=1 ONEBIT_NO_MTP=1 SERVE_DEVICE=hrx run "$scratch/rot.gguf" "$scratch/rot-envnomtp.json"
    check "  and ONEBIT_NO_MTP=1 does too" \
          '[ "$(after "$scratch/rot-envnomtp.json" --spec-draft-n-max)" = None ] && ! grep -q "spec-draft-n-max" "$scratch/rot-envnomtp.json"'
else
    echo "skip  qwen4exp recipe on hrx (no HSA runtime at $hsalib)"
fi

run "$scratch/plain.gguf" "$scratch/dfr.json" --dflash "$scratch/draft.gguf" --recipes "$scratch/pmin.json"
check "a recipe file's --dflash recipe adds --spec-draft-p-min 0" '[ "$(after "$scratch/dfr.json" --spec-draft-p-min)" = 0 ] && [ "$(count "$scratch/dfr.json" --spec-draft-p-min)" = 1 ]'
check "  and serve names the recipe on stderr" 'grep -q "recipe pmin" "$scratch/dfr.json.log"'

run "$scratch/plain.gguf" "$scratch/none.json" --dflash "$scratch/draft.gguf" --recipes "$scratch/pmin.json" --no-recipes
check "--no-recipes adds nothing" '[ "$(after "$scratch/none.json" --spec-draft-p-min)" = None ] && ! grep -q recipe "$scratch/none.json.log"'

run "$scratch/plain.gguf" "$scratch/dfp.json" --dflash "$scratch/draft.gguf" --mtp-p-min 0.5 --recipes "$scratch/pmin.json"
check "a flag serve set wins: --mtp-p-min 0.5 is the only p-min" '[ "$(after "$scratch/dfp.json" --spec-draft-p-min)" = 0.5 ] && [ "$(count "$scratch/dfp.json" --spec-draft-p-min)" = 1 ]'

run "$scratch/plain.gguf" "$scratch/ub-run.json" --recipes "$scratch/ub.json"
check "a recipe's -ub is added when nothing sets the micro-batch" '[ "$(after "$scratch/ub-run.json" -ub)" = 999 ] && grep -q "recipe ub: -ub 999" "$scratch/ub-run.json.log"'
LLAMA_ARG_UBATCH=1024 run "$scratch/plain.gguf" "$scratch/ub-env.json" --recipes "$scratch/ub.json"
check "  but not over LLAMA_ARG_UBATCH, which llama-server's command line would replace (engine #572)" \
      '[ "$(after "$scratch/ub-env.json" -ub)" = None ] && ! grep -q "recipe ub" "$scratch/ub-env.json.log"'
run "$scratch/plain.gguf" "$scratch/ub-us.json" --recipes "$scratch/ubu.json"
check "  nor over --ubatch_size, which llama-server's parser reads as --ubatch-size (engine #2292 review)" \
      '[ "$(after "$scratch/ub-us.json" --ubatch_size)" = 512 ] && [ "$(after "$scratch/ub-us.json" -ub)" = None ] && ! grep -q "recipe ub:" "$scratch/ub-us.json.log"'
run "$scratch/plain.gguf" "$scratch/mine-run.json" --recipes "$scratch/mine.json"
check "--recipes FILE adds its flags" '[ "$(after "$scratch/mine-run.json" --threads)" = 7 ]'
check "  and its environment" '[ "$(field "$scratch/mine-run.json" "r[\"env\"].get(\"ONEBIT_RECIPE_TEST\")")" = 1 ]'

run "$scratch/moe.gguf" "$scratch/repl.json" --recipes "$scratch/mine.json"
check "  and replaces the built-in set" '[ "$(after "$scratch/repl.json" -ub)" = None ]'

run "$scratch/prism.gguf" "$scratch/gk-on.json" --recipes "$scratch/gk.json"
check "a gguf_keys recipe matches the file that carries the key" '[ "$(after "$scratch/gk-on.json" --spec-draft-n-max)" = 2 ]'
run "$scratch/plainq35.gguf" "$scratch/gk-off.json" --recipes "$scratch/gk.json"
check "  and not the same architecture without it" '[ "$(after "$scratch/gk-off.json" --spec-draft-n-max)" = None ] && ! grep -q recipe "$scratch/gk-off.json.log"'
run "$scratch/prism.gguf" "$scratch/gk-order-prism.json" --recipes "$scratch/gkorder.json"
check "file order: the narrower gguf_keys recipe wins (2, once) on a file that carries the key" '[ "$(after "$scratch/gk-order-prism.json" --spec-draft-n-max)" = 2 ] && [ "$(count "$scratch/gk-order-prism.json" --spec-draft-n-max)" = 1 ] && grep -q "recipe gkb" "$scratch/gk-order-prism.json.log" && ! grep -q "recipe gkg" "$scratch/gk-order-prism.json.log"'
run "$scratch/plainq35.gguf" "$scratch/gk-order-plain.json" --recipes "$scratch/gkorder.json"
check "  and the broader one still applies without the key" '[ "$(after "$scratch/gk-order-plain.json" --spec-draft-n-max)" = 3 ] && grep -q "recipe gkg" "$scratch/gk-order-plain.json.log"'

run "$scratch/prism.gguf" "$scratch/ft-on.json" --recipes "$scratch/ft.json"
check "a file_type recipe matches the file whose general.file_type it names (143, PrismML ternary)" '[ "$(after "$scratch/ft-on.json" --threads)" = 7 ]'
run "$scratch/rot.gguf" "$scratch/ft-off.json" --recipes "$scratch/ft.json"
check "  and not a rotated file with the same prism.hadamard key and another quantisation (39)" '[ "$(after "$scratch/ft-off.json" --threads)" = None ] && ! grep -q recipe "$scratch/ft-off.json.log"'

# The shipped set on a CPU serve: a qwen35 file with an in-file MTP head gets nothing there (the recipes are
# hrx-scoped, and own_mtp_head() only heads on hrx). The ternary fixture itself cannot be served on the CPU:
# serve refuses PrismML's types there, tests/prism_route.sh.
SERVE_DEVICE=cpu run "$scratch/rot.gguf" "$scratch/rot-cpu.json"
check "the built-in draft-length recipes are hrx-scoped: nothing on cpu" '[ "$(after "$scratch/rot-cpu.json" --spec-draft-n-max)" = None ] && ! grep -q "recipe " "$scratch/rot-cpu.json.log"'

# serve exits on the malformed recipe before it binds anything, so no port is needed here
bad=$(timeout 20 "$bin" serve -m "$scratch/plain.gguf" --device auto --port 0 --llama-server "$scratch/backend.py" \
      --recipes "$scratch/bad.json" 2>&1)
check "a malformed recipe file stops serve with the reason" '[[ "$bad" == *"unknown match key \"archtecture\""* ]]'

badk=$(timeout 20 "$bin" serve -m "$scratch/plain.gguf" --device auto --port 0 --llama-server "$scratch/backend.py" \
       --recipes "$scratch/gkbad.json" 2>&1)
check "a non-list gguf_keys stops serve with the reason" '[[ "$badk" == *"match.gguf_keys is not a list"* ]]'

badft=$(timeout 20 "$bin" serve -m "$scratch/plain.gguf" --device auto --port 0 --llama-server "$scratch/backend.py" \
        --recipes "$scratch/ftbad.json" 2>&1)
check "a non-list file_type stops serve with the reason" '[[ "$badft" == *"match.file_type is not a list"* ]]'

if [ $fail -ne 0 ]; then for f in "$scratch"/*.log; do echo "--- $f"; cat "$f"; done; echo FAIL; exit 1; fi
echo PASS
