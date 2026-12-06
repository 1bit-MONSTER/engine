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
# engine#3911: a backend that cannot publish compute code stays READY and answers 500 to every request (the real
# v2026.50 shape: `warm-up ... failed (500)`, then `ready on ...`, then every chat 500). serve must notice the
# child's code_queue lines whenever they arrive, move the CACHE'S OWN ENTRIES aside, stop the old child, and start
# that backend once more cold - one retry, no loop.
#
# usage: tests/jit_cache_quarantine_test.sh path/to/1bit
# No GPU: tests/fake_ready_then_deadline.py binds and answers /health 200, fails every POST with the two real
# code_queue.c lines and a 500, and delegates to tests/fake_backend.py on later spawns.
set -uo pipefail

bin=${1:?usage: jit_cache_quarantine_test.sh path/to/1bit}
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=tests/serve_port.sh
. "$here/serve_port.sh"     # serve_port_wait: read back the port serve bound instead of guessing one
scratch=$(mktemp -d)
fails=0
pids=
cleanup() {
    for p in $pids; do kill -9 "$p" 2>/dev/null; done
    wait 2>/dev/null
    rm -rf "$scratch"
}
trap cleanup EXIT

check() {  # <description> <rc>
    if [ "${2:-1}" = 0 ]; then echo "ok   $1"; else echo "FAIL $1${2:+}"; fails=$((fails + 1)); fi
}
note() { echo "     $*"; }

# the child must use the cache this test controls, never whatever the box has exported
unset GGML_HRX_JIT_CACHE_DIR
unset GGML_HRX_JIT_CACHE
export HOME="$scratch/home"
mkdir -p "$HOME"
cache="$HOME/.cache/1bit/hrx-jit"
mkdir -p "$cache"
# a warm cache: entries the fork would have written (<32 hex>.bin) plus a stray file that is NOT ours
for h in 7ce8677dee86db6112345678abcdef01 41118a52d499906ac3c18062b4b55c90; do
    printf '1BJC\x01\x00\x00\x00poisoned-entry' > "$cache/$h.bin"
done
printf 'notes, not a cache entry' > "$cache/README-keep-me"
touch "$scratch/tiny.gguf"

# start serve against the failing fake, return its port on stdout
start_serve() {  # <logfile> <marker> [extra env assignments...]
    local log=$1 marker=$2; shift 2
    env FAKE_PUBLISH_MARK="$marker" FAKE_TESTS_DIR="$here" "$@" \
        "$bin" serve -m "$scratch/tiny.gguf" --device cpu --port 0 --alias jit-test \
        --llama-server "$here/fake_ready_then_deadline.py" >"$log" 2>&1 &
    local p=$!
    pids="$pids $p"
    echo "$p" > "$log.pid"
    local port=
    for _ in $(seq 1 60); do
        port=$(sed -n 's/.*ready on http:\/\/127\.0\.0\.1:\([0-9]*\).*/\1/p' "$log" 2>/dev/null | head -1)
        [ -n "$port" ] && break
        kill -0 "$p" 2>/dev/null || break
        sleep 1
    done
    echo "$port"
}

# one compute request so the fake prints the code_queue lines
poke() {  # <port>
    [ -n "${1:-}" ] && curl -s -o /dev/null -m 30 -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"hello"}],"max_tokens":8}' \
        "http://127.0.0.1:$1/v1/chat/completions" 2>/dev/null
    return 0
}
wait_for() {  # <file> <pattern> <seconds>
    for _ in $(seq 1 "$3"); do grep -q "$2" "$1" 2>/dev/null && return 0; sleep 1; done
    return 1
}

# ---- row 1..: the main case -------------------------------------------------------------------------------
export FAKE_PUBLISH_MARK="$scratch/spawns"
port=$(start_serve "$scratch/serve.log" "$scratch/spawns")
[ -n "${port:-}" ]; check "serve reports ready (the backend binds and answers /health)" "$([ -n "${port:-}" ] && echo 0 || echo 1)"

ready=1
for _ in $(seq 1 30); do curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && { ready=0; break; }; sleep 1; done
check "serve comes up ready on a backend whose computes fail (the real shape)" "$ready"

code=000
for _ in $(seq 1 90); do
    code=$(curl -s -o /dev/null -w '%{http_code}' -m 20 -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"hello"}],"max_tokens":8}' \
        "http://127.0.0.1:$port/v1/chat/completions" 2>/dev/null)
    [ "$code" = 200 ] && break
    sleep 2
done
[ "$code" = 200 ]; check "chat answers 200 after the cold retry (got $code)" "$?"

grep -q "reported a compute-code publication failure" "$scratch/serve.log"; check "serve names the publication failure" "$?"
grep -q "engine#3911" "$scratch/serve.log"; check "serve says it took the guard" "$?"
grep -q "restarting that backend on a cold cache" "$scratch/serve.log"; check "serve says it retried cold" "$?"
grep -q "is up again on a cold HRX JIT cache" "$scratch/serve.log"; check "serve says the backend came back" "$?"

spawns=$(wc -l < "$scratch/spawns" 2>/dev/null || echo 0)
[ "$spawns" = 2 ]; check "exactly one cold retry (2 spawns, got $spawns)" "$?"

q=$(ls -d "$cache".poisoned-* 2>/dev/null | head -1)
[ -n "${q:-}" ]; check "a .poisoned-<ts> directory holds the moved entries" "$([ -n "${q:-}" ] && echo 0 || echo 1)"
moved=$(ls "$q"/*.bin 2>/dev/null | wc -l)
[ "$moved" = 2 ]; check "both cache entries were moved (got $moved)" "$?"
[ -d "$cache" ]; check "the cache directory itself was NOT renamed" "$?"
[ -f "$cache/README-keep-me" ]; check "a file that is not a cache entry was left alone" "$?"

# ---- row: the cap ------------------------------------------------------------------------------------------
# the cache is poisoned on every load, so a warm box would add one dir per start: keep the newest 3 only
for n in 1000 2000 3000 4000; do mkdir -p "$cache.poisoned-$n"; printf x > "$cache.poisoned-$n/old.bin"; done
mkdir -p "$cache"; printf '1BJC\x01\x00\x00\x00again' > "$cache/7ce8677dee86db6112345678abcdef01.bin"
export FAKE_PUBLISH_MARK="$scratch/spawns-cap"
port=$(start_serve "$scratch/cap.log" "$scratch/spawns-cap")
poke "$port"; wait_for "$scratch/cap.log" "moved 1 entry" 30
n_q=$(ls -d "$cache".poisoned-* 2>/dev/null | wc -l)
[ "$n_q" -le 3 ]; check "the quarantine cap keeps at most 3 dirs (got $n_q)" "$?"
grep -q "removed .* older quarantine director" "$scratch/cap.log"; check "the cap says what it removed" "$?"
[ ! -d "$cache.poisoned-1000" ] && [ -d "$cache.poisoned-4000" ]
check "the oldest quarantine dir was removed and the newest kept" "$?"
sleep 2; for p in $pids; do kill -9 "$p" 2>/dev/null; done; pids=; sleep 2

# ---- row: GGML_HRX_JIT_CACHE_DIR shaped like $HOME --------------------------------------------------------
# the user's own directory: entries move, nothing else does, and the directory itself stays
shaped="$scratch/user-dir"
mkdir -p "$shaped/subdir"
printf 'my notes' > "$shaped/notes.txt"
printf '1BJC\x01\x00\x00\x00x' > "$shaped/7ce8677dee86db6112345678abcdef01.bin"
export FAKE_PUBLISH_MARK="$scratch/spawns-home"
port=$(start_serve "$scratch/home.log" "$scratch/spawns-home" GGML_HRX_JIT_CACHE_DIR="$shaped")
poke "$port"; wait_for "$scratch/home.log" "moved 1 entry" 30
[ -d "$shaped" ]; check "a GGML_HRX_JIT_CACHE_DIR that looks like \$HOME is not renamed" "$?"
[ -f "$shaped/notes.txt" ]; check "its non-cache files are left alone" "$?"
[ -d "$shaped/subdir" ]; check "its subdirectories are left alone" "$?"
[ -f "$shaped"/.bin ] 2>/dev/null; hq=$(ls -d "$shaped".poisoned-* 2>/dev/null | head -1)
[ -n "${hq:-}" ] && [ -f "$hq/7ce8677dee86db6112345678abcdef01.bin" ]; check "its cache entry moved into the quarantine dir" "$?"
sleep 2; for p in $pids; do kill -9 "$p" 2>/dev/null; done; pids=; sleep 2
unset GGML_HRX_JIT_CACHE_DIR

# ---- rows: NOTHING TO MOVE, both timings ----------------------------------------------------------------
# The likely real case: an empty or cold cache still hits the #3916 stall. There is nothing to quarantine, so
# the backend must be RESTARTED ANYWAY - a closed code queue stays closed until the process is replaced. A
# recovery that returned here left a null child: SIGSEGV, rc 139.
for when in post pre; do
    nm="$scratch/nomove-$when"; mkdir -p "$nm"; printf 'not a cache entry' > "$nm/keep.txt"
    export FAKE_PUBLISH_MARK="$scratch/spawns-nm-$when"
    if [ "$when" = pre ]; then
        export FAKE_PRE_READY=1
        GGML_HRX_JIT_CACHE_DIR="$nm" FAKE_PRE_READY=1 FAKE_PUBLISH_MARK="$scratch/spawns-nm-$when" \
            FAKE_TESTS_DIR="$here" "$bin" serve -m "$scratch/tiny.gguf" --device cpu --port 0 --alias nm-pre \
            --llama-server "$here/fake_pre_ready.py" >"$scratch/nm-$when.log" 2>&1 &
        npid=$!
        pids="$pids $npid"
        nmport=
        for _ in $(seq 1 60); do
            nmport=$(sed -n 's/.*ready on http:\/\/127\.0\.0\.1:\([0-9]*\).*/\1/p' "$scratch/nm-$when.log" 2>/dev/null | head -1)
            [ -n "$nmport" ] && break
            kill -0 "$npid" 2>/dev/null || break
            sleep 1
        done
        poke "$nmport"
        unset FAKE_PRE_READY
    else
        nmport=$(start_serve "$scratch/nm-$when.log" "$scratch/spawns-nm-$when" GGML_HRX_JIT_CACHE_DIR="$nm")
        poke "$nmport"
    fi
    nmcode=000
    for _ in $(seq 1 90); do
        [ -n "${nmport:-}" ] || break
        nmcode=$(curl -s -o /dev/null -w '%{http_code}' -m 20 -H 'Content-Type: application/json' \
            -d '{"messages":[{"role":"user","content":"hello"}],"max_tokens":8}' \
            "http://127.0.0.1:$nmport/v1/chat/completions" 2>/dev/null)
        [ "$nmcode" = 200 ] && break
        sleep 2
    done
    [ "$nmcode" = 200 ]; check "NO-MOVE ($when-ready): chat answers 200 after the plain restart (got $nmcode)" "$?"
    read -r nmpid < "$scratch/nm-$when.log.pid" 2>/dev/null || nmpid=
    kill -0 "${nmpid:-0}" 2>/dev/null
    check "NO-MOVE ($when-ready): serve is still alive and answering (no rc 139)" "$?"
    nmspawns=$(wc -l < "$scratch/spawns-nm-$when" 2>/dev/null || echo 0)
    [ "$nmspawns" = 2 ]; check "NO-MOVE ($when-ready): exactly one restart (2 spawns, got $nmspawns)" "$?"
    grep -q "holds no cache entry to move" "$scratch/nm-$when.log"; check "NO-MOVE ($when-ready): says there was nothing to move" "$?"
    grep -q "restarting the backend anyway" "$scratch/nm-$when.log"; check "NO-MOVE ($when-ready): says it restarted anyway" "$?"
    grep -q "the HRX code queue was closed" "$scratch/nm-$when.log"; check "NO-MOVE ($when-ready): names the closed code queue" "$?"
    ls -d "$nm".poisoned-* >/dev/null 2>&1; check "NO-MOVE ($when-ready): no quarantine dir was invented" "$([ $? -ne 0 ] && echo 0 || echo 1)"
    [ -f "$nm/keep.txt" ]; check "NO-MOVE ($when-ready): the foreign file is untouched" "$?"
    sleep 1; for p in $pids; do kill -9 "$p" 2>/dev/null; done; pids=; sleep 2
done

# ---- row: the cold retry also fails -----------------------------------------------------------------------
always="$scratch/always.py"
cat > "$always" <<'PY'
#!/usr/bin/env python3
import os, sys, http.server
with open(os.environ["FAKE_PUBLISH_MARK"], "a") as f: f.write("spawn\n")
# spawn 1: binds and 500s every compute (the real shape). spawn 2 (the cold retry): prints the line and EXITS,
# so the retry cannot become ready and serve must report that - a fake that binds again cannot test it.
if sum(1 for _ in open(os.environ["FAKE_PUBLISH_MARK"])) > 1:
    sys.stderr.write("code_queue.c:350: DEADLINE_EXCEEDED; [wait for compute code publication]\n")
    sys.stderr.flush()
    sys.exit(1)
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _r(self, code, body=b'{}'):
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self): self._r(200, b'{"status":"ok"}')
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        sys.stderr.write("code_queue.c:350: DEADLINE_EXCEEDED; [wait for compute code publication]\n")
        sys.stderr.flush(); self._r(500, b'{"error":{"code":500,"message":"Compute error."}}')
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
PY
chmod +x "$always"
cache3="$scratch/cache3"; mkdir -p "$cache3"; printf '1BJC\x01\x00\x00\x00x' > "$cache3/7ce8677dee86db6112345678abcdef01.bin"
export FAKE_PUBLISH_MARK="$scratch/spawns-always"
GGML_HRX_JIT_CACHE_DIR="$cache3" "$bin" serve -m "$scratch/tiny.gguf" --device cpu --port 0 --alias jit-bad \
    --llama-server "$always" >"$scratch/always.log" 2>&1 &
pids="$pids $!"
sleep 3
aport=$(sed -n 's/.*ready on http:\/\/127\.0\.0\.1:\([0-9]*\).*/\1/p' "$scratch/always.log" 2>/dev/null | head -1)
poke "$aport"; poke "$aport"; poke "$aport"
wait_for "$scratch/always.log" "also failed (engine#3911)" 60
grep -q "the cold retry of backend 0 also failed (engine#3911)" "$scratch/always.log"; check "a failed cold retry is reported with #3911" "$?"
spawns=$(wc -l < "$scratch/spawns-always" 2>/dev/null || echo 0)
[ "$spawns" = 2 ]; check "the retry is not repeated when it fails (2 spawns, got $spawns)" "$?"

# ---- row: PRE-ready (the real order) ----------------------------------------------------------------------
# All four saved logs print the code_queue lines during llama-server's LOAD, 35-41 ms before it reports ready.
# The startup loop owns the child then, so it must do the recovery itself: a restarter freeing that child is a
# SIGSEGV (rc 139). The fake prints the :350 line, then binds and 500s its computes.
export FAKE_PRE_READY=1
export FAKE_PUBLISH_MARK="$scratch/spawns-pre"
cache4="$scratch/cache-pre"; mkdir -p "$cache4"; printf '1BJC\x01\x00\x00\x00x' > "$cache4/7ce8677dee86db6112345678abcdef01.bin"
GGML_HRX_JIT_CACHE_DIR="$cache4" FAKE_PRE_READY=1 FAKE_PUBLISH_MARK="$scratch/spawns-pre" FAKE_TESTS_DIR="$here" \
    "$bin" serve -m "$scratch/tiny.gguf" --device cpu --port 0 --alias jit-pre \
    --llama-server "$here/fake_pre_ready.py" >"$scratch/pre.log" 2>&1 &
ppid_=$!
pids="$pids $ppid_"
preport=
for _ in $(seq 1 60); do
    preport=$(sed -n 's/.*ready on http:\/\/127\.0\.0\.1:\([0-9]*\).*/\1/p' "$scratch/pre.log" 2>/dev/null | head -1)
    [ -n "$preport" ] && break
    kill -0 "$ppid_" 2>/dev/null || break
    sleep 1
done
precode=000
for _ in $(seq 1 90); do
    [ -n "$preport" ] || break
    precode=$(curl -s -o /dev/null -w '%{http_code}' -m 20 -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"hello"}],"max_tokens":8}' \
        "http://127.0.0.1:$preport/v1/chat/completions" 2>/dev/null)
    [ "$precode" = 200 ] && break
    kill -0 "$ppid_" 2>/dev/null || break
    sleep 2
done
[ "$precode" = 200 ]; check "PRE-ready: chat answers 200 after the cold retry (got $precode)" "$?"
kill -0 "$ppid_" 2>/dev/null; check "PRE-ready: serve did not crash (still alive, not rc 139)" "$?"
pre_spawns=$(wc -l < "$scratch/spawns-pre" 2>/dev/null || echo 0)
[ "$pre_spawns" = 2 ]; check "PRE-ready: exactly one cold retry (2 spawns, got $pre_spawns)" "$?"
ls -d "$cache4".poisoned-* >/dev/null 2>&1; check "PRE-ready: the cache was quarantined" "$?"
grep -q "is up again on a cold HRX JIT cache" "$scratch/pre.log"; check "PRE-ready: serve says the backend came back" "$?"
unset FAKE_PRE_READY
sleep 1; for p in $pids; do kill -9 "$p" 2>/dev/null; done; pids=; sleep 1

if [ "$fails" = 0 ]; then
    echo "PASS jit-cache-quarantine"
    exit 0
fi
echo "FAIL jit-cache-quarantine ($fails check(s))"
note "serve log:"; sed 's/^/     /' "$scratch/serve.log" | tail -30
exit 1
