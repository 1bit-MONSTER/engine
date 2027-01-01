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
# engine#3847 / P2 (owner 12-13 16:00): the GGUF route serves from THIS process by default and the llama-server child
# is the fallback, behind `--llama-child` for one release.
#
# No device, no HRX toolchain: the CPU route with a tiny GGUF is the whole test, because what changed is which process
# answers, not which device runs. What must hold:
#   * by default ONE process does the work: the serve line says "in this process" and NO child is spawned;
#   * `--llama-child` spawns the child again and the same request is answered;
#   * both answer the same chat payload shape (content + reasoning_content), which is what the A/B established and what
#     the default flip depends on;
#   * a child-only feature is named, not silently dropped -- the reason is printed and the route falls back.
set -uo pipefail
bin=${1:?usage: inproc_default_test.sh <1bit>}
[ -x "$bin" ] || { echo "no binary at $bin"; exit 4; }
scratch=$(mktemp -d)
# Every server this row starts, so the trap can stop them all. The previous trap knew only p1/p2/p3 and missed the four
# arms added later (the 5.4k-prompt, fallback, inkling2 and logits servers) -- and when the row was killed by a
# `timeout`, those four were orphaned to init and kept ~17 GiB of GTT for hours (orchestrator, 12-14). A trap that has to
# be edited whenever an arm is added is a trap that will be wrong again: `PIDS` is appended at every launch instead.
PIDS=""
tree_kill() {  # the pid AND anything it started: the fallback arm spawns a llama-server child
    for p in $PIDS; do
        [ -n "$p" ] || continue
        for c in $(pgrep -P "$p" 2>/dev/null); do kill -9 "$c" 2>/dev/null; done
        kill -9 "$p" 2>/dev/null
    done
}
# EXIT for the normal path, and a handler that EXITS on a signal: a trap that only kills and returns lets bash resume the
# interrupted command, so the row carries on after being told to stop and the next server it launches is in neither the
# signal's path nor the trap's list (measured by the reviewer with a stub: same code, 1 orphan after TERM; handler that
# exits, none).
trap 'tree_kill; rm -rf "$scratch"' EXIT
trap 'tree_kill; rm -rf "$scratch"; exit 130' INT TERM HUP
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

# A header-only fixture is enough for the ROUTE tests (they never load weights), but not here: this row is about which
# process loads the MODEL, and the in-process loader is stricter than the child about a file's metadata
# (`key not found in model: llama.context_length`). So the row takes a real GGUF, and skips (77) without one -- a row that
# quietly tested nothing because its fixture could not load would be the failure mode this lane keeps removing.
hrx_build=0
if [ -f "$(dirname "$bin")/CMakeCache.txt" ] && grep -q '^ONEBIT_HRX:BOOL=ON' "$(dirname "$bin")/CMakeCache.txt" 2>/dev/null &&    ! grep -q '^ONEBIT_BINARY_DROP_HRX_BIN:[^=]*=.' "$(dirname "$bin")/CMakeCache.txt" 2>/dev/null; then
    hrx_build=1
fi
model=${ONEBIT_INPROC_TEST_GGUF:-}
if [ -z "$model" ] && [ -f /data/ci/hw-gate/models/Qwen3-0.6B-Q4_K_M.gguf ]; then
    model=/data/ci/hw-gate/models/Qwen3-0.6B-Q4_K_M.gguf
fi
if [ -z "$model" ] || [ ! -f "$model" ]; then
    echo "no real GGUF to load (set ONEBIT_INPROC_TEST_GGUF); skipping"
    exit 77
fi

wait_up() {  # <port>
    for _ in $(seq 1 120); do
        [ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$1/health" 2>/dev/null)" = 200 ] && return 0
        sleep 0.25
    done
    return 1
}

env -u LLAMA_ARG_THREADS "$bin" serve -m "$model" --device cpu --port 0 >"$scratch/inproc.log" 2>&1 &
p1=$!; PIDS="$PIDS $p1"
port=$(for _ in $(seq 1 120); do sed -n 's/.*ready on http:\/\/127\.0\.0\.1:\([0-9]*\).*/\1/p' "$scratch/inproc.log" | head -1 | grep . && break; sleep 0.25; done)
if [ -z "${port:-}" ] || ! wait_up "$port"; then
    check "the default route starts" "false"
else
    check "the default route starts" "true"
    check "the default route says it serves in this process (embedded server)" 'grep -q "embedded in this process" "$scratch/inproc.log"'
    check "the default route spawns no llama-server child" '! grep -q "llama-server$" "$scratch/inproc.log"'
    check "the default route is opt-in: no routed-expert streaming without --moe-slots" '! grep -q "streaming routed experts from" "$scratch/inproc.log"'
    # engine#3848 follow-up: the child's default is common_cpu_get_num_math() (physical cores), not llama.cpp's
    # library default GGML_DEFAULT_N_THREADS=4; the in-process route must resolve the same number at defaults.
    inproc_threads=$(sed -n 's/.*llama threadpool init, n_threads = \([0-9]*\).*/\1/p' "$scratch/inproc.log" | head -1)
    check "the in-process default reports its resolved n_threads (${inproc_threads:-?})" '[ -n "${inproc_threads:-}" ]'
    # BACKLOG cl-3849 12-13 18:5xZ: the in-process route opened every --device cpu serve with ngl 999, so the "CPU" route
    # put the whole model on HRX (4-5 GiB of GTT per process). It must ask for the child's -ngl 0, and an explicit
    # --device cpu must keep the HRX runtime closed in THIS process (engine#3590's rule, which only the child env had).
    check "--device cpu in-process asks for ngl 0 with HRX disabled" \
        'grep -q "embedded in this process on cpu: ngl 0, GGML_HRX_DISABLE=1" "$scratch/inproc.log"'
    check "--device cpu in-process holds no /dev/kfd (vacuous on a box without one)" \
        '[ "$(ls -l /proc/$p1/fd 2>/dev/null | grep -c /dev/kfd)" = 0 ]'
    # A Vulkan module can be discovered on a CPU route. Compare this process's DRM engine time
    # after startup and through distinct prefills. A repeated prompt may reuse an entire prefill.
    drm_time() {
        local fd
        for fd in /proc/"$p1"/fd/*; do
            case "$(readlink "$fd")" in
                /dev/dri/*) awk '/^drm-engine-.*:.* ns$/ { print $1, $2 }' "/proc/$p1/fdinfo/${fd##*/}" || return 1 ;;
            esac
        done
    }
    before=$(drm_time) || fail=1
    for country in France Japan; do
        body=$(curl -fsS -m 60 -X POST "http://127.0.0.1:$port/v1/chat/completions" -H 'content-type: application/json' \
                    -d '{"model":"m","messages":[{"role":"user","content":"Name the capital of '"$country"' in one word."}],"max_tokens":4,"temperature":0}') || fail=1
        check "the default route answers chat with the split payload ($country)" 'case "$body" in *"\"content\""*) true;; *) false;; esac'
        after=$(drm_time) || fail=1
        if [ -n "$before$after" ]; then
            check "--device cpu consumed no GPU engine time ($country)" '[ "$before" = "$after" ]'
        else
            echo "no per-process DRM engine counters reported ($country)"
        fi
    done
# --print-backend's whole purpose is to hand a CALLER (Lemonade's onebit recipe) a command it can exec, so it must print
# the child's plan even under the in-process default -- an "1bit in-process model.gguf" argv is a plan nobody can run.
plan=$(env -u GGML_BACKEND_PATH "$bin" serve -m "$model" --device cpu --print-backend 2>/dev/null)
check "--print-backend still prints a runnable llama-server plan by default" \
    'echo "$plan" | grep -q "llama-server" && ! echo "$plan" | grep -q "in-process"'  

# engine#3848 PR 0: the embedded fork server answers the sibling routes itself (serve forwards to its loopback
# port, exactly as for the child), so /slots and /tokenize are 200 rather than the old small loop's 501.
code=$(curl -s -m 10 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/slots")
check "GET /slots on the embedded route is answered by the embedded server" '[ "$code" = 200 ]'
code=$(curl -s -m 10 -o /dev/null -w '%{http_code}' -X POST -H 'content-type: application/json' -d '{}' "http://127.0.0.1:$port/tokenize")
check "POST /tokenize on the embedded route is answered too" '[ "$code" = 200 ]'

# /metrics on the in-process route must not wait on a port nothing listens on (review on #4419): the route reserves the
# child's port and never binds it, so probing it spent the whole 1 s connection timeout on every request -- for a backend
# section that is empty either way. The arm times the request: 1 s is the tell, a correct answer is milliseconds.
if [ -n "${port:-}" ]; then
    mt=$(curl -s -m 10 -o /dev/null -w '%{time_total}' "http://127.0.0.1:$port/metrics" 2>/dev/null)
    mcode=$(curl -s -m 10 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/metrics" 2>/dev/null)
    fast=$(python3 -c "print(1 if float('${mt:-9}') < 0.5 else 0)" 2>/dev/null)
    check "/metrics answers without waiting on the unbound port (${mt:-?}s, http ${mcode:-?})" '[ "$mcode" = 200 ] && [ "${fast:-0}" = 1 ]'
fi
fi
kill -9 $p1 2>/dev/null; wait $p1 2>/dev/null; p1=

env -u LLAMA_ARG_THREADS "$bin" serve -m "$model" --device cpu --llama-child --port 0 >"$scratch/child.log" 2>&1 &
p2=$!; PIDS="$PIDS $p2"
port2=$(for _ in $(seq 1 120); do sed -n 's/.*ready on http:\/\/127\.0\.0\.1:\([0-9]*\).*/\1/p' "$scratch/child.log" | head -1 | grep . && break; sleep 0.25; done)
if [ -n "${port2:-}" ] && wait_up "$port2"; then
    check "--llama-child spawns the child again" 'grep -q "llama-server" "$scratch/child.log"'
    child_threads=$(sed -n 's/.*llama threadpool init, n_threads = \([0-9]*\).*/\1/p' "$scratch/child.log" | head -1)
    check "in-process default n_threads equals the child default (${inproc_threads:-?} vs ${child_threads:-?})" \
        '[ -n "${inproc_threads:-}" ] && [ -n "${child_threads:-}" ] && [ "$inproc_threads" = "$child_threads" ]'
    check "--llama-child answers chat" \
        'curl -s -m 60 -X POST "http://127.0.0.1:$port2/v1/chat/completions" -H "content-type: application/json" -d "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2}" | grep -q choices'
else
    # a build without the HRX tree has no llama-server to spawn: the fallback must SAY that, not hang
    check "--llama-child without a child binary names the problem" 'grep -qi "llama-server\|no child" "$scratch/child.log"'
fi
kill -9 $p2 2>/dev/null; wait $p2 2>/dev/null; p2=

# LLAMA_ARG_THREADS is the child's `-t` override (common/arg.cpp:set_env); the in-process route must use the
# same value instead of falling back to its own default on the same command line.
LLAMA_ARG_THREADS=3 "$bin" serve -m "$model" --device cpu --port 0 >"$scratch/env-inproc.log" 2>&1 &
pe1=$!; PIDS="$PIDS $pe1"
for _ in $(seq 1 120); do grep -q "llama threadpool init, n_threads = 3" "$scratch/env-inproc.log" && break; sleep 0.25; done
check "LLAMA_ARG_THREADS=3 reaches the in-process route" 'grep -q "llama threadpool init, n_threads = 3" "$scratch/env-inproc.log"'
kill -9 $pe1 2>/dev/null; wait $pe1 2>/dev/null; pe1=
LLAMA_ARG_THREADS=3 "$bin" serve -m "$model" --device cpu --llama-child --port 0 >"$scratch/env-child.log" 2>&1 &
pe2=$!; PIDS="$PIDS $pe2"
for _ in $(seq 1 120); do grep -q "ready on http" "$scratch/env-child.log" && break; sleep 0.25; done
check "the child sees the same LLAMA_ARG_THREADS=3" 'grep -q "llama threadpool init, n_threads = 3" "$scratch/env-child.log"'
kill -9 $pe2 2>/dev/null; wait $pe2 2>/dev/null; pe2=

# a flag nobody can find is a flag that does not exist: the help has to name it, next to the default it replaces.
# Capture the help first: under `set -o pipefail`, `serve --help | grep -q` lets grep exit at the matching line
# while serve still writes the rest, so serve dies of SIGPIPE (141) and pipefail turns a successful match into FAIL.
help_text=$("$bin" serve --help 2>&1)
check "--help documents --llama-child" 'case "$help_text" in *"--llama-child"*) true;; *) false;; esac'

# "the child is the fallback" has to mean a load the in-process path cannot do, not just a flag it cannot honour: a
# header-only GGUF is the case that found it in build (`smoke_serve`, 12-13). The route must fall back, print why, and
# then actually DISPATCH to the child -- the first version cleared nothing and answered 503 "model is loading" forever.
python3 - "$scratch" <<'GGUF'
import struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
kv = s("general.architecture") + struct.pack("<I", 8) + s("llama")
open(f"{sys.argv[1]}/header-only.gguf", "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv)
GGUF
# engine#3848 MoE streaming row: on an HRX source build with a device, --moe-slots must stay in the
# embedded server (the header-only fixture fails the embedded loader; no child fallback may be logged).
if [ $hrx_build = 1 ] && [ -e /dev/kfd ]; then
    "$bin" serve -m "$scratch/header-only.gguf" --device hrx --moe-slots 64 --port 0 >"$scratch/moe-route.log" 2>&1 &
    pmoe=$!; PIDS="$PIDS $pmoe"
    for _ in $(seq 1 120); do grep -q "embedded in this process" "$scratch/moe-route.log" && break; kill -0 $pmoe 2>/dev/null || break; sleep 0.25; done
    check "--moe-slots on an HRX build stays in the embedded server (no child fallback)" \
        'grep -q "embedded in this process" "$scratch/moe-route.log" && ! grep -q "on the llama-server child" "$scratch/moe-route.log"'
    kill -9 $pmoe 2>/dev/null; wait $pmoe 2>/dev/null; pmoe=
fi
"$bin" serve -m "$scratch/header-only.gguf" --device cpu --port 0 >"$scratch/fallback.log" 2>&1 &
pf=$!; PIDS="$PIDS $pf"
sleep 3
# engine#3848 PR 0: the embedded server is the fork's own loader; a file it refuses ends serve with the loader's
# error instead of falling back to a child process.
check "a file the embedded loader refuses runs the embedded route and names the loader error" \
    'grep -q "embedded in this process" "$scratch/fallback.log" && grep -q "failed to load model" "$scratch/fallback.log"'
check "and no child fallback is started" '! grep -q "falling back to the llama-server child" "$scratch/fallback.log"'
# The DISPATCH, not the log (review, 12-13): the regression was "503 model is loading forever", which a grep cannot catch.
# A header-only GGUF cannot be served by EITHER route -- the child refuses it too (`key not found in model:
# llama.context_length`) -- so the separating signal is what serve does next: stuck dispatch keeps the process up and
# answers 503 for ever, correct dispatch hands the file to the child, the child's load fails, and serve exits naming the
# child's own error. That is testable, and it is the difference the reviewer asked for.
exited=no
for _ in $(seq 1 40); do kill -0 $pf 2>/dev/null || { exited=yes; break; }; sleep 0.5; done
check "dispatch followed the fallback and serve exits on the child's load failure (not 503 for ever)" \
    '[ "$exited" = yes ] && grep -q "failed to load model" "$scratch/fallback.log"'
kill -9 $pf 2>/dev/null; wait $pf 2>/dev/null

# A GGUF that carries its own MTP head drafts on HRX when ONEBIT_DEFAULT_DRAFT=1 (opt-in release switch). The
# in-process route has no drafting, so serving it
# in-process would silently run the trunk with the head unused (llama logs "unused tensor blk.64.nextn..." and the
# server answers, just without drafting). It must be handed to the child and say why -- the same rule as an explicit
# --mtp. The header-only fixture declares qwen35.nextn_predict_layers=1 and the three nextn tensors the MTP graph reads.
python3 - "$scratch" <<'MTPGGUF'
import struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
kv = (s("general.architecture") + struct.pack("<I", 8) + s("qwen35") +
      s("qwen35.nextn_predict_layers") + struct.pack("<I", 4) + struct.pack("<I", 1))
tens = b""
for i, name in enumerate(("blk.64.nextn.eh_proj.weight", "blk.64.nextn.enorm.weight", "blk.64.nextn.hnorm.weight")):
    tens += s(name) + struct.pack("<I", 1) + struct.pack("<Q", 1) + struct.pack("<I", 0) + struct.pack("<Q", i * 4)
open(f"{sys.argv[1]}/own-mtp.gguf", "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 3, 2) + kv + tens)
MTPGGUF
ONEBIT_DEFAULT_DRAFT=1 "$bin" serve -m "$scratch/own-mtp.gguf" --device hrx --port 0 >"$scratch/own-mtp.log" 2>&1 &
pm=$!; PIDS="$PIDS $pm"
sleep 3
check "a model with its own MTP head is the child's, named (no silent in-process no-draft)" \
    'grep -q "on the llama-server child: a model with its own MTP head is the child" "$scratch/own-mtp.log"'
check "and it is not logged as an in-process route" '! grep -q "served in this process" "$scratch/own-mtp.log"'
kill -9 $pm 2>/dev/null; wait $pm 2>/dev/null; pm=

# The same model on a route that cannot draft with the head says so instead of running it silently unused.
ONEBIT_DEFAULT_DRAFT=1 "$bin" serve -m "$scratch/own-mtp.gguf" --device cpu --port 0 >"$scratch/own-mtp-cpu.log" 2>&1 &
pc=$!; PIDS="$PIDS $pc"
sleep 3
check "a model with its own MTP head on cpu says drafting is off and why" \
    'grep -q "carries its own MTP head; serving without drafting: cpu has no own-MTP drafting" "$scratch/own-mtp-cpu.log"'
kill -9 $pc 2>/dev/null; wait $pc 2>/dev/null; pc=

ONEBIT_DEFAULT_DRAFT=1 "$bin" serve -m "$scratch/own-mtp.gguf" --device hrx --parallel 2 --port 0 >"$scratch/own-mtp-par.log" 2>&1 &
pp=$!; PIDS="$PIDS $pp"
sleep 3
check "a model with its own MTP head with --parallel 2 says drafting is off and why" \
    'grep -q "carries its own MTP head; serving without drafting: --parallel > 1 turns drafting off" "$scratch/own-mtp-par.log"'
kill -9 $pp 2>/dev/null; wait $pp 2>/dev/null; pp=

# No --ctx-size means the MODEL's own context, as llama-server resolves the child's "no -c" (pi-tfold's fix on this
# branch). The prompt below is ~5.4k tokens: over any 4096 default, under the 0.6B model's own 40960.
"$bin" serve -m "$model" --device cpu --port 0 >"$scratch/ctx.log" 2>&1 &
pctx=$!; PIDS="$PIDS $pctx"
cport=$(for _ in $(seq 1 120); do sed -n 's/.*ready on http:\/\/127\.0\.0\.1:\([0-9]*\).*/\1/p' "$scratch/ctx.log" | head -1 | grep . && break; sleep 0.25; done)
if [ -n "${cport:-}" ]; then
    code=$(curl -s -m 300 -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$cport/v1/chat/completions" \
                -H 'content-type: application/json' \
                -d "$(python3 -c 'import json; print(json.dumps({"model":"m","messages":[{"role":"user","content":"a "*5400}],"max_tokens":1}))')")
    check "a prompt past 4096 tokens is served (no --ctx-size means the model's own context)" '[ "$code" = 200 ]'
fi
kill -9 $pctx 2>/dev/null; wait $pctx 2>/dev/null

# ONE output row (review, 12-13): the route reads llama_get_logits for the last token only, and leaving n_outputs_max at
# 0 makes llama.cpp size the logits buffer n_vocab * n_batch -- 151936 * 40960 * 4 B = 24.89 GB on a 40k context, which
# --mem-check cannot see (it prices weights + KV + compute).
#
# The bound is 12 GiB, not "a few hundred MB", and the difference matters: llama.cpp allocates the KV for the whole n_ctx
# at init (2 x 8 kv-heads x 128 x 2 B x 28 layers x 40960 = 4.37 GiB here), and VmHWM counts only the pages actually
# touched -- a served 5.4k prompt measured 627 MB resident, but a build that zeroes the KV would show 4.4 GiB. 12 GiB sits
# above both and 12.89 GiB below the 24.89 GB the bug allocates, so the arm separates the two states without guessing at
# graph buffers. (A bound of 4 GiB, my first version, would have reported the FIX as broken -- the one outcome a regression
# arm must never produce.)
"$bin" serve -m "$model" --device cpu --port 0 >"$scratch/oom.log" 2>&1 &
prow=$!; PIDS="$PIDS $prow"
rport=$(for _ in $(seq 1 120); do sed -n 's/.*ready on http:\/\/127\.0\.0\.1:\([0-9]*\).*/\1/p' "$scratch/oom.log" | head -1 | grep . && break; sleep 0.25; done)
if [ -n "${rport:-}" ]; then
    rowpid=$(ls /proc | grep -E '^[0-9]+$' | while read -r q; do
        tr '\0' ' ' < "/proc/$q/cmdline" 2>/dev/null | grep -q "1bit serve -m $model" && echo "$q" && break; done | head -1)
    hwm=$(sed -n 's/^VmHWM:[[:space:]]*\([0-9]*\) kB/\1/p' "/proc/${rowpid:-0}/status" 2>/dev/null)
    check "the logits buffer is one row, not one per batch slot (VmHWM ${hwm:-?} kB < 12 GiB)" \
        '[ -n "${hwm:-}" ] && [ "$hwm" -lt 12582912 ]'
fi
kill -9 $prow 2>/dev/null; wait $prow 2>/dev/null


# The PREDICTION has to match the allocation (review, 12-13): with no --ctx-size the route allocates the model's own
# context, so --mem-check must price that -- the child's 4096 floor under-estimates the KV by 10x on a 40k-context model,
# and under-estimating is the direction that answers "fits" for something that will then OOM.
memline=$("$bin" serve -m "$model" --device cpu --mem-check 2>/dev/null | grep -m1 "fits\|does not fit")
check "--mem-check prices the model's own context, not a 4096 floor" \
    'case "$memline" in *own\ ctx*) true;; *) false;; esac' 

# engine#3709: the `-fa` value serve passes the child must reach the IN-PROCESS route too, or the two answer from
# different graphs on an architecture whose -fa auto resolves to on. The resolved type is not observable from outside, so
# serve says it; the fixture only needs the architecture key (the load then fails, which is fine -- the line precedes it).
python3 - "$scratch" <<'ARCH'
import struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
kv = s("general.architecture") + struct.pack("<I", 8) + s("inkling2")
open(f"{sys.argv[1]}/inkling2.gguf", "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv)
ARCH
"$bin" serve -m "$scratch/inkling2.gguf" --device cpu --port 0 >"$scratch/fa.log" 2>&1 &
pfa=$!; PIDS="$PIDS $pfa"
sleep 3
check "an architecture whose -fa auto is wrong says the value it passed in-process" \
    'grep -q -- "-fa off for inkling2 in-process" "$scratch/fa.log"'
kill -9 $pfa 2>/dev/null; wait $pfa 2>/dev/null
# ... and a GGML_HRX_DISABLE the caller set wins in-process, as it does in the child's env (engine#3590)
GGML_HRX_DISABLE=0 "$bin" serve -m "$scratch/inkling2.gguf" --device cpu --port 0 >"$scratch/dis.log" 2>&1 &
pdis=$!; PIDS="$PIDS $pdis"
sleep 3
check "a GGML_HRX_DISABLE the caller set wins in-process" 'grep -q "embedded in this process on cpu: ngl 0, GGML_HRX_DISABLE=0" "$scratch/dis.log"'
kill -9 $pdis 2>/dev/null; wait $pdis 2>/dev/null
# engine#4170/#3847 (owner 12-24, accepted with warning): a GGUF that tools/hgn_to_gguf.py converted from a halogen
# .hgn container carries halogen.source.tag; serve names the measured below-bar number at load. The inkling2 fixture
# above has no such key and must stay silent.
python3 - "$scratch" <<'HGN'
import struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
kv = s("general.architecture") + struct.pack("<I", 8) + s("qwen4exp")
kv += s("halogen.source.tag") + struct.pack("<I", 8) + s("qwen38-flash-next-v2")
open(f"{sys.argv[1]}/from-hgn.gguf", "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + kv)
HGN
"$bin" serve -m "$scratch/from-hgn.gguf" --device cpu --port 0 >"$scratch/hgn.log" 2>&1 &
phgn=$!; PIDS="$PIDS $phgn"
for _ in $(seq 1 40); do grep -q "converted from a halogen" "$scratch/hgn.log" && break; kill -0 $phgn 2>/dev/null || break; sleep 0.25; done
check "a GGUF converted from a halogen .hgn container warns at load with its measured number (engine#4170)" \
    'grep -q "converted from a halogen .hgn container (qwen38-flash-next-v2): below this engine" "$scratch/hgn.log" && grep -q "95 % same-top-1 bar: 88.0-89.9 %" "$scratch/hgn.log"'
check "a GGUF without halogen.source.tag prints no halogen warning" '! grep -q "converted from a halogen" "$scratch/fa.log"'
kill -9 $phgn 2>/dev/null; wait $phgn 2>/dev/null

# engine#3848 multi-instance RAG row: --embed/--rerank beside a chat model stay in the embedded server
# (a missing model fails the embedded loader; it must not fall back to the child).
for ragflag in --embed --rerank; do
    tag=$(echo "$ragflag" | tr -d '-')
    "$bin" serve -m "$model" --device cpu $ragflag "$scratch/nonexistent.gguf" --port 0 >"$scratch/$tag.log" 2>&1 &
    prag=$!; PIDS="$PIDS $prag"
    for _ in $(seq 1 120); do grep -q "embedded in this process" "$scratch/$tag.log" && break; sleep 0.25; done
    check "RAG beside chat ($ragflag) stays in the embedded server (no child fallback)"         'grep -q "embedded in this process" "$scratch/'"$tag"'.log" && ! grep -q "on the llama-server child" "$scratch/'"$tag"'.log"'
    kill -9 $prag 2>/dev/null; wait $prag 2>/dev/null; prag=
done

# engine#3848 --dflash row: a DFlash drafter is the embedded server's (a missing draft fails the embedded
# loader, it must not fall back to the child).
"$bin" serve -m "$model" --device cpu --dflash "$scratch/nonexistent.gguf" --port 0 >"$scratch/dflash.log" 2>&1 &
pdf=$!; PIDS="$PIDS $pdf"
for _ in $(seq 1 120); do grep -q "embedded in this process" "$scratch/dflash.log" && break; sleep 0.25; done
check "--dflash route stays in the embedded server (no child fallback)" \
    'grep -q "embedded in this process" "$scratch/dflash.log" && ! grep -q "on the llama-server child" "$scratch/dflash.log"'
kill -9 $pdf 2>/dev/null; wait $pdf 2>/dev/null; pdf=

# engine#3848 parallel row: --parallel N stays in the embedded server (N slots in one process)
for par in 2 4; do
    "$bin" serve -m "$model" --device cpu --parallel $par --port 0 >"$scratch/par$par.log" 2>&1 &
    ppar=$!; PIDS="$PIDS $ppar"
    for _ in $(seq 1 120); do grep -q "embedded in this process" "$scratch/par$par.log" && break; sleep 0.25; done
    check "--parallel $par stays in the embedded server" \
        'grep -q "embedded in this process" "$scratch/par$par.log" && ! grep -q "on the llama-server child" "$scratch/par$par.log"'
    kill -9 $ppar 2>/dev/null; wait $ppar 2>/dev/null; ppar=
done

# engine#3848 --mtp row: an explicit MTP drafter is the embedded server's (a missing head fails the embedded
# loader, it must not fall back to the child).
"$bin" serve -m "$model" --device cpu --mtp "$scratch/nonexistent.gguf" --port 0 >"$scratch/mtp.log" 2>&1 &
pmt=$!; PIDS="$PIDS $pmt"
for _ in $(seq 1 120); do grep -q "embedded in this process" "$scratch/mtp.log" && break; sleep 0.25; done
check "--mtp route stays in the embedded server (no child fallback)" \
    'grep -q "embedded in this process" "$scratch/mtp.log" && ! grep -q "on the llama-server child" "$scratch/mtp.log"'
kill -9 $pmt 2>/dev/null; wait $pmt 2>/dev/null; pmt=

# engine#3848 --mmproj row: the projector route is the embedded server's (an unreadable projector fails the
# embedded loader, it must not fall back to the child).
"$bin" serve -m "$model" --device cpu --mmproj "$scratch/nonexistent.gguf" --port 0 >"$scratch/mmproj.log" 2>&1 &
pmm=$!; PIDS="$PIDS $pmm"
for _ in $(seq 1 120); do grep -q "embedded in this process" "$scratch/mmproj.log" && break; sleep 0.25; done
check "--mmproj route stays in the embedded server (no child fallback)" \
    'grep -q "embedded in this process" "$scratch/mmproj.log" && ! grep -q "on the llama-server child" "$scratch/mmproj.log"'
kill -9 $pmm 2>/dev/null; wait $pmm 2>/dev/null; pmm=

# engine#3848 PLE row: --ple and --ple-sidecar stay in the embedded server (the old gate selected the child).
mkdir -p "$scratch/ple-sidecar"
for pleflag in "--ple $model" "--ple-sidecar $scratch/ple-sidecar"; do
    tag=$(echo "$pleflag" | cut -d' ' -f1 | tr -d '-')
    "$bin" serve -m "$model" --device cpu $pleflag --port 0 >"$scratch/$tag.log" 2>&1 &
    pple=$!; PIDS="$PIDS $pple"
    for _ in $(seq 1 120); do grep -q "embedded in this process" "$scratch/$tag.log" && break; sleep 0.25; done
    check "PLE ($tag) stays in the embedded server" \
        'grep -q "embedded in this process" "$scratch/$tag.log" && ! grep -q "on the llama-server child: PLE" "$scratch/$tag.log"'
    if [ "$tag" = "ple" ]; then
        # --ple names the model itself here, so ple_plan attaches nothing and the split warning does not apply
        # (it is checked in tests/osmos_pack_serve_test.sh, where a separate table is passed as --ple)
        :
    else
        check "a CIRUPLE1 sidecar warns at load with its measured number (engine#3853)" \
            'grep -q "is a CIRU IU4 model (C1 tensor types, CIRUPLE1 paged sidecar): below this engine" "$scratch/plesidecar.log" && grep -q "95 % same-top-1 bar: 88 %" "$scratch/plesidecar.log"'
    fi
    kill -9 $pple 2>/dev/null; wait $pple 2>/dev/null; pple=
done

# engine#3848 RAG single-role row: --embedding/--reranking serve the model itself in the embedded server (not the child).
for rflag in --embedding --reranking; do
    "$bin" serve -m "$model" --device cpu $rflag --port 0 >"$scratch/ragrole.log" 2>&1 &
    pr=$!; PIDS="$PIDS $pr"
    for _ in $(seq 1 120); do grep -q "embedded in this process" "$scratch/ragrole.log" && break; sleep 0.25; done
    check "RAG role ($rflag) stays in the embedded server" \
        'grep -q "embedded in this process" "$scratch/ragrole.log" && ! grep -q "on the llama-server child" "$scratch/ragrole.log"'
    kill -9 $pr 2>/dev/null; wait $pr 2>/dev/null; pr=
done

# ... and the remaining answer-changing features: none may be accepted and ignored (LoRA has its own arm below).
for flag in "--flash-attn on" "--prefix-cache-mb 64"; do
    "$bin" serve -m "$model" --device cpu $flag --port 0 >"$scratch/answer.log" 2>&1 &
    pk=$!; PIDS="$PIDS $pk"
    sleep 3
    check "an answer-changing feature ($(echo "$flag" | cut -d' ' -f1)) is the child's, named" \
        'grep -q "on the llama-server child" "$scratch/answer.log"'
    kill -9 $pk 2>/dev/null; wait $pk 2>/dev/null
done

# engine#3848 LoRA row: --lora/--lora-scaled are the embedded route's; an unreadable adapter is refused by
# check_lora_adapters before any child fallback (a valid adapter is covered by embed_server_test).
for lflag in "--lora $scratch/nonexistent.gguf" "--lora-scaled $scratch/nonexistent.gguf:1.0"; do
    "$bin" serve -m "$model" --device cpu $lflag --port 0 >"$scratch/lora.log" 2>&1 &
    pl=$!; PIDS="$PIDS $pl"
    for _ in $(seq 1 120); do grep -q "not a readable GGUF adapter" "$scratch/lora.log" && break; sleep 0.25; done
    check "LoRA flag ($(echo "$lflag" | cut -d' ' -f1)) is validated, not silently sent to a child" \
        'grep -q "not a readable GGUF adapter" "$scratch/lora.log" && ! grep -q "on the llama-server child" "$scratch/lora.log"'
    kill -9 $pl 2>/dev/null; wait $pl 2>/dev/null; pl=
done

if [ "$fail" -ne 0 ]; then echo "1 or more checks failed"; exit 1; fi
echo "all checks passed"
