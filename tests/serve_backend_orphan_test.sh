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

exit $fail
