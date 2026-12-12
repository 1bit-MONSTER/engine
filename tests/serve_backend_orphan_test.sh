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
# serve_backend_orphan_test -- a backend that ignores SIGTERM still dies when `1bit serve` is SIGKILLed.
#
# BACKLOG (cl-3849, 12-12): serve's backend was spawned with PR_SET_PDEATHSIG = SIGTERM, but a llama-server stuck in
# HRX code publication ignores SIGTERM (serve's own stop path logs "ignored SIGTERM for 30 s; sending SIGKILL"). When
# a ticket's `timeout -k` SIGKILLed serve, that backend lived on for 23 min holding ~37 GiB of GTT, with no ticket, and
# the next GPU job failed POOL_EXHAUSTED. A SIGKILLed serve has no stop path, so the death signal is the only thing
# that can end the backend: it has to be one the backend cannot ignore.
#
# The stand-in is tests/fake_backend.py behind a wrapper that sets SIGTERM to ignored before exec (an ignored
# disposition survives exec, and the fake installs no handler), so it has the stuck backend's one relevant property.
# Device-free: no model weights, no GPU.
#
# usage: tests/serve_backend_orphan_test.sh path/to/1bit    -> 0 pass, 1 fail, 77 cannot run here
set -uo pipefail

bin=${1:?usage: serve_backend_orphan_test.sh path/to/1bit}
here=$(cd "$(dirname "$0")" && pwd)
. "$here/serve_port.sh"
[ -x "$bin" ] || { echo "skip: no 1bit at $bin"; exit 77; }
[ "$(uname -s)" = Linux ] || { echo "skip: PR_SET_PDEATHSIG is Linux-only (Windows uses a kill-on-close job object)"; exit 77; }
command -v python3 > /dev/null || { echo "skip: no python3"; exit 77; }

scratch=$(mktemp -d)
srv=
cleanup() {
    [ -n "$srv" ] && kill -9 "$srv" 2> /dev/null
    # anything the wrapper started is ours by pid, never by name
    [ -s "$scratch/pids" ] && while read -r p; do kill -9 "$p" 2> /dev/null; done < "$scratch/pids"
    rm -rf "$scratch"
}
trap cleanup EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
alive() { kill -0 "$1" 2> /dev/null; }

python3 - "$scratch" << 'PY'
import struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
kv = [s("general.architecture") + struct.pack("<I", 8) + s("llama")]
open(sys.argv[1] + "/plain.gguf", "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))
PY
cat > "$scratch/stuck-backend" << EOF
#!/bin/sh
trap '' TERM
echo \$\$ >> "$scratch/pids"
exec python3 "$here/fake_backend.py" "\$@"
EOF
chmod +x "$scratch/stuck-backend"

"$bin" serve --port 0 -m "$scratch/plain.gguf" --llama-server "$scratch/stuck-backend" > "$scratch/log" 2>&1 &
srv=$!
if ! serve_port_wait "$scratch/log" "$srv" 600 > /dev/null; then
    echo "FAIL serve never became ready"; tail -20 "$scratch/log"; exit 1
fi
backend=$(head -1 "$scratch/pids" 2> /dev/null)
check "serve started the stand-in backend" '[ -n "$backend" ] && alive "$backend"'
[ -n "$backend" ] || exit 1

# the control: the stand-in really is the stuck shape, so a SIGTERM death signal could not end it
kill -TERM "$backend" 2> /dev/null
sleep 1
check "the stand-in backend ignores SIGTERM (as a llama-server stuck in HRX code publication does)" 'alive "$backend"'

# the case: serve is SIGKILLed, so its stop path never runs; only the death signal can end the backend
kill -9 "$srv"
wait "$srv" 2> /dev/null
srv=
gone=0
for _ in $(seq 1 50); do alive "$backend" || { gone=1; break; }; sleep 0.1; done
check "SIGKILL of serve takes a SIGTERM-ignoring backend with it within 5 s (PR_SET_PDEATHSIG)" '[ "$gone" = 1 ]'

# The Loom route is a backend too (owner 12-12: loom-serve stays a sidecar, but an invisible one -- 1bit starts it,
# supervises it and dies with it). It reaches Child by a different launch path (loom_launch_for -> ready_path
# /v1/status, --listen=127.0.0.1:PORT), so the lifetime guarantee is tested on that path as well rather than
# assumed from the llama-server one. The card, the route and the mock are fixtures: no GPU, no weights.
python3 - "$scratch" << 'PY2'
import hashlib, json, os, struct, sys
d = sys.argv[1]
# a model file the route table can match (any bytes: only size and sha256 are read)
blob = b"loom-orphan-fixture" * 64
open(os.path.join(d, "tiny.gguf"), "wb").write(blob)
os.makedirs(os.path.join(d, "cards", "fake-card"), exist_ok=True)
json.dump({"model": {"id": "fake/loom-model"}}, open(os.path.join(d, "cards", "fake-card", "model.json"), "w"))
json.dump({"routes": [{"id": "tiny", "match": {"gguf_sha256": hashlib.sha256(blob).hexdigest(),
                                               "gguf_size": len(blob), "model": ["tiny"]},
                      "card": "fake-card", "preset": "chat", "device": "amdgpu://",
                      "gate": "tests/serve_backend_orphan_test.sh: the table refuses an entry without one"}]},
          open(os.path.join(d, "loom-routes.json"), "w"))
PY2
cat > "$scratch/stuck-loom-serve" << EOF
#!/bin/sh
trap '' TERM
echo \$\$ >> "$scratch/pids"
exec python3 "$scratch/fake-loom-serve.py" "\$@"
EOF
chmod +x "$scratch/stuck-loom-serve"
cat > "$scratch/fake-loom-serve.py" << 'PY3'
# loom-serve's one relevant surface: --listen=127.0.0.1:PORT and GET /v1/status, whose `loom.registration` is what
# serve's readiness poll reads. Ignores SIGTERM (the wrapper sets the disposition before exec).
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port = int([a for a in sys.argv if a.startswith("--listen=")][0].rsplit(":", 1)[1])
body = json.dumps({"data": [{"id": "fake/loom-model", "loom": {"registration": "ready"}}]}).encode()
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/v1/status":
            self.send_response(200); self.send_header("content-length", str(len(body))); self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()
    def log_message(self, *a): pass
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
PY3
: > "$scratch/pids"
"$bin" serve --port 0 -m "$scratch/tiny.gguf" --loom-routes "$scratch/loom-routes.json" \
    --loom-cards "$scratch/cards" --loom-serve "$scratch/stuck-loom-serve" > "$scratch/log-loom" 2>&1 &
srv=$!
if ! serve_port_wait "$scratch/log-loom" "$srv" 600 > /dev/null; then
    echo "FAIL serve never became ready on the Loom route"; tail -20 "$scratch/log-loom"; exit 1
fi
grep -q "on loom (" "$scratch/log-loom" || grep -q "route order" "$scratch/log-loom"
loom=$(head -1 "$scratch/pids" 2> /dev/null)
check "serve started loom-serve for a model with a Loom route" '[ -n "$loom" ] && alive "$loom"'
[ -n "$loom" ] || exit 1
kill -9 "$srv"
wait "$srv" 2> /dev/null
srv=
gone=0
for _ in $(seq 1 50); do alive "$loom" || { gone=1; break; }; sleep 0.1; done
check "SIGKILL of serve takes loom-serve with it within 5 s (the sidecar is invisible, and dies with 1bit)" '[ "$gone" = 1 ]'

exit $fail
