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
# engine#713 criterion 4 end to end, without a GPU: serve names the HSA runtime HRX will dlopen - path
# and sha256 (app/hrx_runtime.h) - once, at the first HRX backend, and that is the same path it hands
# the backend as IREE_HAL_AMDGPU_LIBHSA_PATH. A fake runtime file and a fake llama-server stand in for
# the real pair, so the test needs neither ROCm nor a device:
#   - --hrx-libhsa FILE: the line carries FILE and sha256sum(FILE), the backend's env carries FILE;
#   - announced exactly once, whatever else the route prints;
#   - a FILE that cannot be read: still named, with no digest, instead of a silent success;
#   - a user-set IREE_HAL_AMDGPU_LIBHSA_PATH is kept, and --hrx-libhsa beats it (engine#3314); a rejected one reaches
#     neither the log nor the backend;
#   - --device cpu: no runtime line at all (HRX is never initialised).
#
# usage: tests/hrx_runtime_route.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: hrx_runtime_route.sh path/to/1bit}
scratch=$(mktemp -d)
trap 'kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null; rm -rf "$scratch"' EXIT
pid=
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
unset HSA_USE_SVM HSA_USERPTR_FOR_PAGED_MEM HRX_ALLOW_NO_SVM IREE_HAL_AMDGPU_LIBHSA_PATH GGML_BACKEND_PATH

# A GGUF serve accepts without a tokenizer or weights (the cwsr route test's fixture).
python3 - "$scratch" <<'PY'
import struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
kv = s("general.architecture") + struct.pack("<I", 8) + s("llama")
open(f"{sys.argv[1]}/plain.gguf", "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv)
PY

# The runtime under test: content nobody else has, so the digest can only come from this file.
printf 'not really an HSA runtime\n' > "$scratch/fake-libhsa-runtime64.so.1"
want=$(sha256sum "$scratch/fake-libhsa-runtime64.so.1" | cut -d' ' -f1)

cat > "$scratch/backend.py" <<'PY'
#!/usr/bin/env python3
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
argv = sys.argv[1:]
port = int(argv[argv.index("--port") + 1])
rec = {"libhsa": os.environ.get("IREE_HAL_AMDGPU_LIBHSA_PATH", "")}
# only when set: the arms that compare the whole record assert the runtime line and nothing else
if os.environ.get("GGML_BACKEND_PATH"):
    rec["backend_path"] = os.environ["GGML_BACKEND_PATH"]
open(os.environ["RECORD"], "w").write(json.dumps(rec))
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        b = b'{"status":"ok"}'
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
HTTPServer(("127.0.0.1", port), H).serve_forever()
PY
chmod +x "$scratch/backend.py"

run() {  # <record> [serve args]: the backend's env, as JSON, in <record>; serve's log in <record>.log
    local port
    # a fresh record per run: the wait below ends on a non-empty <record>, and the bad-value loop reuses one name,
    # so a stale record from the previous value ended the wait at once and serve was killed before its log line
    # (CI flake on #3424: "user env '.../plain.gguf': serve says it is not used")
    rm -f "$1" "$1.log"
    # --port 0: the kernel picks and serve reports the port it bound, so nothing here picks a port and releases
    # it before serve binds (engine #1444/#1485). A bind failure can no longer be our own port collision.
    # --llama-child: this row's subject is the CHILD's environment, and since engine#3847/P2 (owner 12-13 16:00) a GGUF
    # on hrx/cpu is served in-process unless the child is asked for by name. Without it every arm here would be
    # measuring the route that replaced the child and recording nothing.
    RECORD="$1" "$bin" serve -m "$scratch/plain.gguf" --port 0 --llama-child --llama-server "$scratch/backend.py" \
        --no-mem-check "${@:2}" >"$1.log" 2>&1 &
    pid=$!
    for _ in $(seq 1 100); do [ -s "$1" ] && break; kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
    kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
}
env_is() { [ "$(cat "$1" 2>/dev/null)" = "$2" ]; }

# engine#3848 item 1 / P2: with ONEBIT_LLAMA_HRX_DL the HRX tree builds ggml-hrx as a MODULE, so its llama-server has
# no embedded backend -- and ggml's loader has no "hrx" in its name list, so the child died on its own command line with
# `invalid device: HRX0` (measured 12-13 on `1bit serve --device hrx`). serve now names the module that sits beside that
# server. Fake pair, no GPU: a server path in a directory that does or does not hold libggml-hrx.so.
mkdir -p "$scratch/dl-tree" "$scratch/plain-tree"
cp "$scratch/backend.py" "$scratch/dl-tree/llama-server"
cp "$scratch/backend.py" "$scratch/plain-tree/llama-server"
: > "$scratch/dl-tree/libggml-hrx.so"
ONEBIT_HRX_NO_TRIO_OK=1 run "$scratch/dlmod.json" --device hrx --llama-server "$scratch/dl-tree/llama-server" \
    --hrx-cwsr-placement off --hrx-libhsa "$scratch/fake-libhsa-runtime64.so.1"
check "DL tree: the child is told which module is its backend" \
    'grep -q "backend_path" "$scratch/dlmod.json"'
check "DL tree: and the path is the module beside that server" \
    'grep -q "$scratch/dl-tree/libggml-hrx.so" "$scratch/dlmod.json"'
ONEBIT_HRX_NO_TRIO_OK=1 run "$scratch/nomod.json" --device hrx --llama-server "$scratch/plain-tree/llama-server" \
    --hrx-cwsr-placement off --hrx-libhsa "$scratch/fake-libhsa-runtime64.so.1"
check "linked tree: nothing to name, so GGML_BACKEND_PATH is not invented" \
    '! grep -q "GGML_BACKEND_PATH" "$scratch/nomod.json"'
GGML_BACKEND_PATH=/somewhere/else/libggml-x.so ONEBIT_HRX_NO_TRIO_OK=1 run "$scratch/usermod.json" --device hrx \
    --llama-server "$scratch/dl-tree/llama-server" --hrx-cwsr-placement off --hrx-libhsa "$scratch/fake-libhsa-runtime64.so.1"
# The HSA path is serve's own choice when --hrx-libhsa names one (pick_hrx_libhsa takes the option first), so an
# inherited stale value must not win the merge -- the log would name one runtime and the child would open another.
mkdir -p "$scratch/stale"
printf 'a stale runtime from somewhere else\n' > "$scratch/stale/libhsa-runtime64.so.1"
IREE_HAL_AMDGPU_LIBHSA_PATH=$scratch/stale/libhsa-runtime64.so.1 ONEBIT_HRX_NO_TRIO_OK=1 \
    run "$scratch/stalehsa.json" --device hrx --hrx-cwsr-placement off --hrx-libhsa "$scratch/fake-libhsa-runtime64.so.1"
check "an inherited stale IREE_HAL_AMDGPU_LIBHSA_PATH does not beat --hrx-libhsa" \
    'grep -q "$scratch/fake-libhsa-runtime64.so.1" "$scratch/stalehsa.json" && ! grep -q "stale" "$scratch/stalehsa.json"'

# The CWSR trio is the opposite direction on purpose (app/hrx_cwsr.h:29-36: "a variable the user set still wins, as
# for every serve variable"), and WHICH line it produces depends on the build: with the HRX_ALLOW_NO_SVM gate the
# decision appends "kept from the environment"; without the gate it refuses and names the gate. The arm asserts
# whichever this build does, rather than pinning one shape and failing on the other.
if "$bin" serve -m "$scratch/plain.gguf" --device hrx --hrx-cwsr-placement on --print-backend >/dev/null 2>&1; then
    HSA_USE_SVM=1 ONEBIT_HRX_NO_TRIO_OK=1 \
        run "$scratch/cwsruser.json" --device hrx --hrx-cwsr-placement on --hrx-libhsa "$scratch/fake-libhsa-runtime64.so.1"
    check "with the gate: a CWSR variable the user set is kept (documented precedence)" \
        'grep -q "kept from the environment" "$scratch/cwsruser.json.log"'
else
    HSA_USE_SVM=1 ONEBIT_HRX_NO_TRIO_OK=1 \
        run "$scratch/cwsruser.json" --device hrx --hrx-cwsr-placement on --hrx-libhsa "$scratch/fake-libhsa-runtime64.so.1"
    check "without the gate: the on-request is refused by naming the gate" \
        'grep -q "no HRX_ALLOW_NO_SVM gate" "$scratch/cwsruser.json.log"'
fi

GGML_BACKEND_PATH= ONEBIT_HRX_NO_TRIO_OK=1 run "$scratch/emptyenv.json" --device hrx \
    --llama-server "$scratch/dl-tree/llama-server" --hrx-cwsr-placement off --hrx-libhsa "$scratch/fake-libhsa-runtime64.so.1"
check "an EMPTY GGML_BACKEND_PATH is not an explicit path: the child still gets the module beside it (measured 12-13: a harness that set it empty left the child with 'invalid device: HRX0')" \
    'grep -q "$scratch/dl-tree/libggml-hrx.so" "$scratch/emptyenv.json"'
check "an explicit GGML_BACKEND_PATH wins over the one beside the server" \
    'grep -q "/somewhere/else/libggml-x.so" "$scratch/usermod.json" && ! grep -q "$scratch/dl-tree" "$scratch/usermod.json"'

# --hrx-cwsr-placement off with the acknowledgement keeps this test out of engine#715's refusal, in
# builds with and without the HRX_ALLOW_NO_SVM gate; it is the CWSR variable test, not this one.
ONEBIT_HRX_NO_TRIO_OK=1 run "$scratch/hrx.json" --device hrx --hrx-cwsr-placement off \
    --hrx-libhsa "$scratch/fake-libhsa-runtime64.so.1"
check "hrx: the backend gets the runtime serve named" \
    'env_is "$scratch/hrx.json" "{\"libhsa\": \"$scratch/fake-libhsa-runtime64.so.1\"}"'
check "hrx: serve names the runtime and its sha256" \
    'grep -qx "1bit serve: HRX: HSA runtime $scratch/fake-libhsa-runtime64.so.1 sha256 $want" "$scratch/hrx.json.log"'
check "hrx: the digest is the file's, checked with sha256sum" \
    'grep -q "sha256 $want\$" "$scratch/hrx.json.log"'
check "hrx: announced exactly once" \
    '[ "$(grep -c "HRX: HSA runtime " "$scratch/hrx.json.log")" = 1 ]'

# A runtime path that cannot be read is still named, without a digest: HRX will try to dlopen it and
# the log has to say which file that was.
ONEBIT_HRX_NO_TRIO_OK=1 run "$scratch/missing.json" --device hrx --hrx-cwsr-placement off \
    --hrx-libhsa "$scratch/not-there/libhsa-runtime64.so.1"
check "missing: the line names the path and says it is unreadable" \
    'grep -qx "1bit serve: HRX: HSA runtime $scratch/not-there/libhsa-runtime64.so.1 (unreadable: no sha256, HRX may fail to open it)" "$scratch/missing.json.log"'
check "missing: no fabricated digest" '! grep -Eq "sha256 [0-9a-f]{64}" "$scratch/missing.json.log"'

# engine#3314: a runtime the user named with IREE_HAL_AMDGPU_LIBHSA_PATH is kept (docs/serve.md), and
# --hrx-libhsa still beats it. A second fake with its own bytes, so the digest says which file won.
mkdir -p "$scratch/user"
printf 'the user'"'"'s HSA runtime\n' > "$scratch/user/libhsa-runtime64.so.1"
want_user=$(sha256sum "$scratch/user/libhsa-runtime64.so.1" | cut -d' ' -f1)
IREE_HAL_AMDGPU_LIBHSA_PATH=$scratch/user/libhsa-runtime64.so.1 ONEBIT_HRX_NO_TRIO_OK=1 \
    run "$scratch/user.json" --device hrx --hrx-cwsr-placement off
check "user env: the backend gets the runtime the user named" \
    'env_is "$scratch/user.json" "{\"libhsa\": \"$scratch/user/libhsa-runtime64.so.1\"}"'
check "user env: serve names that runtime and its sha256" \
    'grep -qx "1bit serve: HRX: HSA runtime $scratch/user/libhsa-runtime64.so.1 sha256 $want_user" "$scratch/user.json.log"'
IREE_HAL_AMDGPU_LIBHSA_PATH=$scratch/user/libhsa-runtime64.so.1 ONEBIT_HRX_NO_TRIO_OK=1 \
    run "$scratch/both.json" --device hrx --hrx-cwsr-placement off --hrx-libhsa "$scratch/fake-libhsa-runtime64.so.1"
check "--hrx-libhsa beats the user's env" \
    'env_is "$scratch/both.json" "{\"libhsa\": \"$scratch/fake-libhsa-runtime64.so.1\"}"'
check "--hrx-libhsa beats the user's env: the log names the option's file" \
    'grep -qx "1bit serve: HRX: HSA runtime $scratch/fake-libhsa-runtime64.so.1 sha256 $want" "$scratch/both.json.log"'

# A value that is not the absolute path of a libhsa-runtime64.so* file is not used (serve hashes the file the variable
# names, so it is checked first: CodeQL cpp/path-injection), and serve says so instead of ignoring it silently.
for bad in "user/libhsa-runtime64.so.1" "$scratch/user/../user/libhsa-runtime64.so.1" "$scratch/plain.gguf" "$scratch/nope/libhsa-runtime64.so.1"; do
    IREE_HAL_AMDGPU_LIBHSA_PATH=$bad ONEBIT_HRX_NO_TRIO_OK=1 run "$scratch/bad.json" --device hrx --hrx-cwsr-placement off
    check "user env '$bad': not used" '! grep -q "HSA runtime $bad" "$scratch/bad.json.log"'
    check "user env '$bad': serve says it is not used" \
        'grep -q "IREE_HAL_AMDGPU_LIBHSA_PATH=$bad is not used" "$scratch/bad.json.log"'
    # ...and the backend does not get it either: inherited, it would beat serve's choice (merge_env) and the backend
    # would open a file the log says is not used. Which runtime serve falls back to depends on the build machine (the
    # build's copy, the image's pinned /opt/1bit/libhsa, /opt/rocm-therock, or none), so the row asserts that the
    # backend gets the one the log names. engine#3919 appends which of the two copies the line is, so the path is
    # taken up to the digest, not to the end of the line.
    named=$(sed -n 's/^1bit serve: HRX: HSA runtime \(.*\) sha256 [0-9a-f]\{64\}.*$/\1/p; s/^1bit serve: HRX: HSA runtime \(.*\) (unreadable.*$/\1/p' \
        "$scratch/bad.json.log" | head -n 1)
    check "user env '$bad': the backend gets the runtime the log names, not the rejected value" \
        'env_is "$scratch/bad.json" "{\"libhsa\": \"$named\"}"'
done
# The plan --print-backend-env hands a caller with a rejected value in its environment: the runtime line serve would
# print with no user value at all (the control), so the caller's rejected value is replaced, not kept.
plan() { "$bin" serve -m "$scratch/plain.gguf" --device hrx --llama-child --hrx-cwsr-placement off --no-mem-check --print-backend-env 2>/dev/null |
    grep '^IREE_HAL_AMDGPU_LIBHSA_PATH=' || true; }
want_plan=$(ONEBIT_HRX_NO_TRIO_OK=1 plan)
got_plan=$(IREE_HAL_AMDGPU_LIBHSA_PATH=user/libhsa-runtime64.so.1 ONEBIT_HRX_NO_TRIO_OK=1 plan)
check "--print-backend-env: a rejected user value gets serve's own runtime line (${want_plan:-none on this machine})" \
    '[ "$got_plan" = "$want_plan" ]'

# The plan --print-backend-env hands a caller (scripts/lemonade-hrx) carries the option's runtime too: that caller
# starts the backend with its own environment plus these lines, so a user value dropped here would win there.
IREE_HAL_AMDGPU_LIBHSA_PATH=$scratch/user/libhsa-runtime64.so.1 ONEBIT_HRX_NO_TRIO_OK=1 "$bin" serve -m "$scratch/plain.gguf" --llama-child \
    --device hrx --hrx-cwsr-placement off --no-mem-check --print-backend-env \
    --hrx-libhsa "$scratch/fake-libhsa-runtime64.so.1" > "$scratch/plan.env" 2>&1
check "--print-backend-env: --hrx-libhsa is in the plan despite the user's env" \
    'grep -qx "IREE_HAL_AMDGPU_LIBHSA_PATH=$scratch/fake-libhsa-runtime64.so.1" "$scratch/plan.env"'

# The CPU route never initialises HRX, so it must not claim a runtime.
run "$scratch/cpu.json" --device cpu
check "--device cpu: no runtime line" '! grep -q "HRX: HSA runtime" "$scratch/cpu.json.log"'
check "--device cpu: no IREE_HAL_AMDGPU_LIBHSA_PATH in the backend's env" \
    'env_is "$scratch/cpu.json" "{\"libhsa\": \"\"}"'

exit $fail
