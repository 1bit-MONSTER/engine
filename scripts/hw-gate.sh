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
# hw-gate.sh: the HRX correctness gate on real hardware (docs/hw-gate.md). It builds this
# checkout's HRX llama.cpp pair (third_party/llama.cpp + third_party/hrx-system) with the private
# HIP kernels compiled in, as the release does (the gpu-kernels add-on at the commit
# config/gpu-kernels.config pins, fetched by scripts/fetch-private.sh), and checks it on the Radeon
# iGPU against goldens recorded at the release pin:
#
#   ops     test-backend-ops -b HRX0 on the ops the HRX correctness bugs touched, and the private
#           add-on's ggml-hrx-fa-decode-bench on the q8_0 KV decode kernel (K q8_0 with V f16 or q8_0)
#   kat     tools/kat.py check: known answers, determinism, cached prefix, varied lengths and drift
#           vs tests/golden/hw-gate/kat-<model>.json, on Qwen3-0.6B, ZAYA1-8B, Qwen3.8-27B
#           (K-quants), Qwen3-Coder-30B-A3B (MoE, Q4_K_M) and Qwen3-4B (IQ4_XS), and on Qwen3-0.6B
#           again with a q8_0 K cache (V f16) and with q8_0 K and V
#   kld     llama-perplexity --kl-divergence vs stored base logits (512 tokens x 8 chunks), on the
#           rows without server arguments
#   needle  tests/hrx_long_prompt.py: the 320-record needle (7.1K tokens on Qwen3, 7.4K on ZAYA1;
#           #319, #369) on Qwen3-0.6B (f16 and both q8_0 KV caches) and ZAYA1-8B
#   npu     the NPU engine's own correctness + speed check on Strix Halo, run through a private
#           checker ($HW_GATE_NPU_CHECK): dense Qwen3-0.6B decode vs an fp64 reference (oracle),
#           a 64-position greedy build, the prompt prefill, run-to-run reproducibility and a
#           tok/s floor (HW_GATE_NPU_FLOOR). Auto-skips with no NPU or no checker configured; not
#           in the default phases (add it with --phases npu).
#   npuserve  the shipped binary's `1bit serve --device npu` on a small model: the fast route's own log line, a
#           decode floor, the first token and a non-empty answer (tools/npu_serve_smoke.py; engine#2106, #2102).
#           Auto-skips with no NPU or no HW_GATE_NPU_SERVE_BIN / HW_GATE_NPU_SERVE_MODEL; not in the default phases.
#   placement  every graph the server scheduled for a gate model (load, warmup, the kat prompts,
#           the needle) is all on HRX: ggml-hrx's placement report (GGML_HRX_REPORT=2, engine #390)
#           names no node off HRX, as `1bit serve` now requires by default (docs/serve.md)
#
#   scripts/hw-gate.sh [--bin DIR] [--phases build,ops,kat,kld,needle,placement] [--models a,b] [--record]
#
#   --bin DIR   test the llama.cpp binaries in DIR (llama-server, test-backend-ops, llama-perplexity)
#               instead of building this checkout (the revert test uses it)
#   --record    record the goldens instead of checking them: kat-<model>.json under
#               tests/golden/hw-gate and the base logits under $HW_GATE_STORE/kld (manifest.json
#               keeps their sha256). Only at a release pin.
#
#   HW_GATE_PRIVATE=0  build the public HRX plumbing only, without the private kernels (a box with
#               no read access to gpu-kernels). The default builds them: a fetch failure is exit 2.
#
# The gate takes the fleet's GPU token (~/GPU-TOKEN) before its first GPU step. With the gpu-hold helper
# installed (scripts/gpu-hold; ~/.local/bin/gpu-hold on the box; the protocol is in ~/amd-oss/GPU-TOKEN.md)
# the whole run sits inside one fair claim: tickets are served in arrival order, the die temperature gates the
# start and aborts the run, the hold has a deadline (HW_GATE_HOLD_MINUTES, default 45), and a killed run
# cannot leave the token behind. HW_GATE_GPU_HOLD=0 turns that off. Without the helper the gate waits up to
# HW_GATE_TOKEN_WAIT s (default 3600) for the file to be free, logging the holder, then writes
# "hw-gate <run> <time>" into it and removes it on exit if the content is still its own; a wait that times out
# is exit 2. Two gate runs (#481) died "server failed (rc 137)" loading models while Hyperloom held the token.
# HW_GATE_TOKEN=none skips all of it (a caller that already holds the token).
#
# A GPU step takes NO ~/npu.lock (engine#682): an NPU serve and the GPU run concurrently on this box by
# measurement, not by assumption - engine#673 measured a GPU-busy NPU stream keeping ~87 % of its bandwidth
# (7.40 GB/s against 8.2-8.5 idle, 10.5-10.9 ms -> 12.0 ms per launch, 160/160 byte-exact, zero resets), so
# waiting behind an NPU serve only made the gate miss its window (c16's gate was cut 3x by its own 20-minute
# hold). The NPU phase, below, is the one that must not overlap another NPU dispatch - and it takes the whole
# fleet's NPU queue for that, not ~/npu.lock alone (see the npu phase's own note).
# model (coder-llm, :8090) to be idle before it starts, and afterwards reports any new amdgpu ring timeout
# (HRX dispatches starve that Vulkan service). Exit 0 = pass, 1 = a check failed, 2 = the box could not run
# the gate.
set -uo pipefail

# usage(): the header comment as prose, anchored on the comment block rather than a line range -- two of these ranges had
# drifted past the end of their header and printed code to whoever asked for help (engine#2129).
usage() { awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "$0"; }

# -h/--help is answered before anything else, in particular before the GPU queue below: printing the
# usage takes no hardware and must not claim the fleet's GPU token (measured: `hw-gate --help` queued on
# ~/GPU-TOKEN and held it for a moment while another pass was running).
case " $* " in
  *" -h "*|*" --help "*) usage; exit 0 ;;
esac

# No arguments at all is a usage error, not a hardware run. With an empty "$*" the case above does not match, so the gate used
# to walk straight into the GPU queue below: measured 2026-11-12, when an audit that ran every script's usage path took two
# tickets (`gpu-hold[...] queued 'hw-gate pid ...'`) instead of printing help. It claimed and released within seconds, but a
# usage path must take no hardware, and this one is now answered before the queue like -h/--help.
[ $# -gt 0 ] || { usage; exit 2; }

# Keep a failing row's server log outside the run dir and print where it went (engine#2500; #2513). The name must be
# unique per CALL, not per $OUT: CI sets HW_GATE_OUT=$RUNNER_TEMP/hw-gate, so basename "$OUT" is the constant "hw-gate"
# and a name built from it made every failing run on every PR overwrite the last one's evidence. UTC time and the CI
# run id tie the copy to the run that printed it; mktemp makes it unique even within one second. Prints nothing when
# the copy fails, so the caller's ${kept:-...} fallback names the original log instead of a file that does not exist.
keep_failed_log() {   # <source log> <model name>
  local dir="${STORE:-${HW_GATE_STORE:-$HOME/.cache/hw-gate}}/failed" kept
  mkdir -p "$dir" 2>/dev/null || return 0
  kept=$(mktemp --suffix=.log "$dir/$(date -u +%Y%m%dT%H%M%SZ)-run${GITHUB_RUN_ID:-local}.${GITHUB_RUN_ATTEMPT:-0}-$2-XXXXXX" 2>/dev/null) || return 0
  if cp "$1" "$kept" 2>/dev/null; then echo "$kept"; else rm -f "$kept"; fi
}

if [ "${1:-}" = --keep-failed-log ]; then keep_failed_log "$2" "$3"; exit 0; fi   # internal: tests/hw_gate_kept_log_test.sh; before the GPU queue, so it takes no ticket

# engine#4094: a failed decode in the run's own log is a failure, whatever the tools' exit codes say. llama-cli
# returned 0 after a prefill graph whose kernels ALL failed to prepare ("failed to prepare command N kind=Kernel",
# "ggml_backend_sched_graph_compute_async failed with error -1", "Compute error.", "[ Prompt: 0.0 t/s | Generation:
# 0.0 t/s ]"), so a gate that reads only rc and the timing columns records a run that produced no token as a pass.
#
# The predicate matches the FAILURE, not one spelling of it. The decode loop emits a single line through one SRV_ERR
# for every failed decode (tools/server/server-context.cpp, `SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", ...)`),
# and only `ret < -2` renders as "Compute error." -- the same line reads "Out of memory: ..." for ret == -2 (the #1618
# allocation case), "Invalid input batch." for -1, and "Context size has been exceeded." for ret == 1 with n_batch == 1.
# Matching the sentence would therefore catch a quarter of the failures it sits on, so the line's own shape
# (`off = N, n_batch = N, ret = N`) is matched instead -- but with `ret` required to be NEGATIVE, because that shape is
# printed twice. The terminal path above is one; the other is a RECOVERED batch at :4940,
#     SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d")
# where the server halves n_batch and the request completes with every token. Every terminal decode is ret < 0 (the loop
# throws for each of them) and the single terminal ret == 1 case has its own sentence, matched below, so requiring
# `ret = -N` keeps every real failure and drops the recoverable one. A retry warning reddening a row over a run that
# succeeded is the same harm the trailing period in "Compute error." exists to prevent, one line further down the file.
# For the same reason the prepare line is not pinned to `kind=Kernel` -- the emitter is outside this tree, and a failed
# copy or barrier command is the same failure.
#
# "Compute error." is kept as its own alternative for the path where the message travels without that suffix (the
# client-facing JSON error), and there the trailing period is load-bearing: without it a log line that merely mentions
# the phrase ("no Compute error was seen") would fail a healthy run.
#
# Prints the offending line (with its line number) and returns 0 when one is present, so `if line=$(...)` reads
# naturally; returns 1 on a clean or absent log.
fatal_line_in_log() {   # <log>
  [ -f "$1" ] || return 1
  grep -m1 -nE 'failed to prepare command [0-9]+ kind=[A-Za-z]+|ggml_backend_sched_graph_compute_async failed|failed to compute graph|off = [0-9]+, n_batch = [0-9]+, ret = -[0-9]+|Context size has been exceeded\.|Compute error\.' "$1" 2>/dev/null
}

# engine#4185: a row can record a number while the box goes two orders of magnitude slow INSIDE that row (measured on
# strixhalo twice: prompt processing at 433.42 tok/s and then 4.83 in one process, graphs reused unchanged).
#
# A statistic over a log full of mixed samples cannot see that: the four tried here and on the archived logs either
# flagged healthy rows (8/45 and 17/45, the second set including 12 of 39 healthy) or missed this very case (1.42x on the
# motivating log; 0/45 blind). tok/s is comparable only between samples of the SAME task. So the row asks its own
# question twice: the last two prompt and decode evaluations in a server log must each be the same task (same token
# count) and within a factor of each other; the worse one decides, so a decode-only collapse is caught too (BACKLOG
# line 94). Measured on a quiet box, five repetitions of one prompt spread 1.1-2.6 %, and two processes
# 1.5 %, so the default 2x is ~30x the honest spread.
#
# The factor is deliberately generous: a 2.6 % honest spread against a 2x threshold means "the row did not *change*
# inside itself", which is the claim a repeat pair can make. Do not tighten it to catch more - on a shared box 1.9x is
# contention, not a defect, and a tighter knob reds every row the box shares.
#
# Returns 0 every present pair within the factor (prints the prompt pair), 1 either pair's repeat is slower by more
# than HW_GATE_DRIFT_MAX (prints the worse pair), 2 nothing to judge (no log, or fewer than two evaluations in
# total), 3 the row's own pair is not in the log: the last two evaluations of a kind exist but disagree in token count
# (or one kind is missing). A drift (1) outranks an absent pair (3). That is NOT "cannot judge" when this row asked for the pair
# itself (engine#4185 review) -- it means a request did not land, was filtered, or the log is not the one this row
# wrote, and the caller decides: FAIL for a pair it asked for, SKIP for a log it merely found.
# engine#4452 (measured 12-14 17:2x): the first big prefill after a pin rebuild publishes the HRX kernel set, and
# that publication lands inside the first request: the same 3291-token prompt took 120.8 s (27.25 tok/s) once and
# 5.8 s (563.65 tok/s) warm, and a cold publication longer than a client's 600 s is the 27B row's rc=124. One warm
# request with a long prefill, before kat's own 600 s requests, pays the publication here and says how long it took.
# A note, never a FAIL: a warm cache answers it in ~7 s.
# engine#4452 (comment 7726343982): an HRX code publication on an otherwise idle device can wait until ANOTHER process
# creates and destroys KFD queues (the console TUI's probe, every ~121 s), which is what made first long prefills take
# 121, 242 ... 1100 s. Fresh 27B servers stalled in 30/30 rounds without a second process on HRX0 and in 0/20 with an
# idle one holding queues. tools/hrx-keepalive.c is that process: built here with cc (no ggml headers), it opens HRX0
# through the build's own libraries ($BIN) and idles; --watch ends it within 200 ms of the watched pid, and its
# parent-death signal ends it with this shell, so nothing stays on HRX0 after the ticket. HW_GATE_HRX_KEEPALIVE=0
# turns it off. Never fails a row: if it cannot be built or cannot open the device, the log says so and the step runs
# as before.
#
# engine#4452 (12-15 10:25 AST): ONE for EVERY device step, started in gpu() around the step's own pid -- not only
# beside a llama-server. The `ops` rows run test-backend-ops, which is neither llama-server nor `1bit serve`: the
# fixed console TUI (no periodic probe for 120 s while a server runs, #4503) considers a box with no server idle and
# probes the GPU every 120 s, and the server-only keep-alive (#4513) does not exist during ops -- so ops group 1 sat
# 2640 s at MUL_MAT_ID with no lane contention (attempt 8). The step-level one covers it and every other GPU step.
KEEPALIVE_PID=""
keepalive_up() {   # <watch pid> <tag> -- one idle HRX0 process for the length of a gpu() step; sets KEEPALIVE_PID
    local watch=$1 tag=$2 ka kalog
    KEEPALIVE_PID=""
    if [ "${HW_GATE_HRX_KEEPALIVE:-1}" = 0 ]; then
      echo "hw-gate: hrx-keepalive off for $tag (HW_GATE_HRX_KEEPALIVE=0; engine#4452)" >&2; return 0
    fi
    [ -n "${BIN:-}" ] && [ -d "$BIN" ] || { echo "hw-gate: no BIN dir for hrx-keepalive before $tag (engine#4452)" >&2; return 0; }
    mkdir -p "$OUT" 2>/dev/null
    ka=$OUT/hrx-keepalive; kalog=$OUT/keepalive-$tag.log
    if [ ! -x "$ka" ] && ! "${CC:-cc}" -O2 -o "$ka" "$ROOT/tools/hrx-keepalive.c" -ldl >> "$kalog" 2>&1; then
      echo "hw-gate: hrx-keepalive did not build (see $kalog); $tag runs without it (engine#4452)" >&2; return 0
    fi
    "$ka" --lib-dir "$BIN" --watch "$watch" >> "$kalog" 2>&1 &
    KEEPALIVE_PID=$!
    echo "hw-gate: hrx-keepalive pid $KEEPALIVE_PID holds HRX0 idle for $tag (engine#4452; log $kalog)" >&2
}
keepalive_down() {
    [ -n "${KEEPALIVE_PID:-}" ] || return 0
    kill "$KEEPALIVE_PID" 2>/dev/null
    wait "$KEEPALIVE_PID" 2>/dev/null
    KEEPALIVE_PID=""
}
# engine#4452: start the serve step's llama-server and wait for /health (log appended). Used twice: once for the
# pre-warm and once for the fresh server kat/needle run on -- see the restart below.
serve_up() {
    env "${place_env[@]}" "$BIN/llama-server" -m "$model" --device HRX0 -ngl 99 --jinja -c 8192 -np 1 \
      --host 127.0.0.1 --port "$PORT" --no-webui "${srvargs[@]}" "${place_args[@]}" >> "$log" 2>&1 &
    srv=$!
    trap 'kill $srv 2>/dev/null; wait $srv 2>/dev/null' EXIT

    for _ in $(seq 600); do
      curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 && break
      kill -0 $srv 2>/dev/null || { echo "llama-server died while loading (see $log)"; tail -n 20 "$log"; exit 3; }
      sleep 1
    done
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 || { echo "llama-server not ready after 600 s"; exit 3; }
}
warm_prompt() {   # <chars> -> a deterministic, JSON-safe prompt of at least that many characters
    local want=${1:-13200} s="The quick brown fox jumps over the lazy dog. " out=""
    while [ "${#out}" -lt "$want" ]; do out="$out$s"; done
    printf '%s' "$out"
}
repeat_pair_in_log() {   # <log>
    [ -f "$1" ] || return 2
    # Both timings the same pair of requests prints are compared (engine#4185, BACKLOG line 94): a row that collapses
    # on decode alone passes a prompt-only guard (the 12-09 shape was 271 -> 26 tok/s with a normal prefill). Each kind
    # keeps the same-prompt rule: the last two evaluations must have the same token count, or that pair is absent.
    awk -v max="${HW_GATE_DRIFT_MAX:-2}" '
        match($0, /eval time = *[0-9.]+ ms \/ *[0-9]+ tokens *\( *[0-9.]+ ms per token, *[0-9.]+ tokens per second\)/) {
            cell = substr($0, RSTART, RLENGTH)
            kind = (index($0, "prompt eval time") > 0) ? "prompt" : "decode"
            tok = cell; sub(/^.*\/ */, "", tok); sub(/ tokens.*/, "", tok)
            sp = cell; sub(/^.*, */, "", sp); sub(/ tokens per second.*/, "", sp)
            if (tok ~ /^[0-9]+$/ && sp ~ /^[0-9]+\.[0-9]+$/) {
                n[kind]++
                ktok[kind, n[kind]] = tok + 0
                kspeed[kind, n[kind]] = sp + 0
            }
        }
        END {
            if (n["prompt"] + n["decode"] < 2) exit 2
            worst = 0; detail = ""; prompt_detail = ""; drift = 0; missing = 0; pairs = 0
            split("prompt decode", kinds, " ")
            for (i = 1; i <= 2; i++) {
                kind = kinds[i]
                if (n[kind] < 2) { missing = 1; continue }          # the row asked for both timings; one is absent
                pairs++
                if (ktok[kind, n[kind]] != ktok[kind, n[kind] - 1]) { missing = 1; continue }  # not the same prompt
                ratio = (kspeed[kind, n[kind]] > 0) ? kspeed[kind, n[kind] - 1] / kspeed[kind, n[kind]] : 0
                if (ratio > max + 0) drift = 1
                if (ratio > worst) {
                    worst = ratio
                    detail = sprintf("same %d-token %s: first %.2f tok/s / repeat %.2f tok/s, ratio %.2f (max %s)", \
                                     ktok[kind, n[kind]], kind, kspeed[kind, n[kind] - 1], kspeed[kind, n[kind]], ratio, max)
                    if (kind == "prompt") prompt_detail = detail
                }
            }
            if (pairs == 0) exit 2
            if (drift) { print detail; exit 1 }                 # drift outranks an absent pair; worst ratio wins
            if (missing) exit 3
            if (prompt_detail != "") print prompt_detail
            else if (detail != "") print detail
            exit 0
        }' "$1"
}

# The drift row's verdict from the pair's own exit code and text (engine#4185). Pure, so tests/hw_gate_drift_test.sh
# can drive it: prints "<PASS|FAIL|SKIP><TAB><reason>" and the row above hands that straight to `result`. A row that
# asked its own pair twice gets FAIL when the pair is absent (exit 3) -- an absent measurement it did NOT ask for is
# a SKIP. That distinction is the whole point of the row, so it is a function with an arm instead of a case in a loop.
drift_row_verdict() {  # <repeat_pair exit code> <the pair's text>
  case ${1:-} in
    0) printf 'PASS\t%s\n' "${2:-}" ;;
    1) printf 'FAIL\tthe box drifted mid-row: %s\n' "${2:-}" ;;
    3) printf 'FAIL\tthe row asked its prompt twice and the last two prompt or decode evaluations differ in token count, so its own pair is not in the log\n' ;;
    *) printf 'SKIP\tfewer than two prompt/decode evaluations in the server log (cannot judge)\n' ;;
  esac
}

# The gate's base: on a pull_request checkout HEAD is GitHub's merge commit (HEAD^1 = the base branch tip at the
# PR's last push, HEAD^2 = the PR head), so the base sha is readable from the checkout itself. A re-run keeps the
# merge ref from that last push, so main's later gate fixes are absent until the branch is rebased (BACKLOG 12-14):
# naming the base sha and saying when scripts/hw-gate.sh is not the base's copy makes that visible in the log
# instead of leaving the reader to guess which gate script produced a verdict. Also driven by
# tests/hw_gate_base_test.sh through --base-line.
gate_base_lines() {  # <root>
  local root=$1 head fullhead base nparents ref main shallow parents tmp
  head=$(git -C "$root" rev-parse --short HEAD 2>/dev/null) || { echo "base: none (no git checkout at $root)"; return 0; }
  nparents=$(git -C "$root" rev-list --parents -n 1 HEAD 2>/dev/null | wc -w)
  if [ "$nparents" -lt 3 ]; then
    # A depth-1 checkout (the hw_gate job: actions/checkout has fetch-depth unset) holds no parent object, so
    # rev-list is one word even for GitHub's merge commit (BACKLOG 12-15 line 225). Ask the API for the parents --
    # the same source the workflow's identity step uses -- and compare the base's copy of this script the same way
    # (the object is not in the clone to `git diff` against). GH_TOKEN is in the gate step's env for this read.
    shallow=$(git -C "$root" rev-parse --is-shallow-repository 2>/dev/null) || shallow=false
    if [ "$shallow" = true ] && [ -n "${GITHUB_REPOSITORY:-}" ] && command -v gh >/dev/null 2>&1; then
      fullhead=$(git -C "$root" rev-parse HEAD 2>/dev/null)
      parents=$(gh api "repos/$GITHUB_REPOSITORY/commits/$fullhead" --jq '.parents | map(.sha) | join(" ")' 2>/dev/null) || parents=""
      set -- $parents
      if [ "$#" -ge 2 ]; then
        base=${1:0:7}
        echo "base: $base (first parent of the PR merge, from the API - shallow checkout, the object is not in the clone)"
        tmp=""
        tmp=$(mktemp "${TMPDIR:-/tmp}/hw-gate.base.XXXXXX") || tmp=""
        if [ -n "$tmp" ] && gh api "repos/$GITHUB_REPOSITORY/contents/scripts/hw-gate.sh?ref=$1" --jq .content 2>/dev/null \
             | base64 -d > "$tmp" 2>/dev/null && [ -s "$tmp" ]; then
          cmp -s "$tmp" "$root/scripts/hw-gate.sh" ||
            echo "::warning::scripts/hw-gate.sh differs from base $base's copy: this run executes the branch script, not the base's"
        fi
        [ -z "$tmp" ] || rm -f "$tmp"
        # origin/main's copy is the workflow identity step's comparison; a shallow clone has no origin/main ref
        return 0
      fi
    fi
    if [ "$shallow" = true ]; then
      echo "base: none (shallow checkout: HEAD $head has no parent object in the clone and no base came back from the API)"
    else
      echo "base: none (HEAD $head is not a merge commit - dispatched, or a plain ref: no PR base in this checkout)"
    fi
    return 0
  fi
  base=$(git -C "$root" rev-parse --short 'HEAD^1')
  echo "base: $base (HEAD^1 of the PR merge)"
  if ! git -C "$root" diff --quiet 'HEAD^1' HEAD -- scripts/hw-gate.sh 2>/dev/null; then
    echo "::warning::scripts/hw-gate.sh differs from base $base's copy: this run executes the branch script, not the base's"
  fi
  # the base the merge was made against is only as new as the PR's last push; when the checkout also carries a
  # base branch ref (a dispatch of main, a fetched branch), say when the script differs from THAT copy too
  ref=${HW_GATE_BASE_REF:-origin/main}
  main=$(git -C "$root" rev-parse --verify -q "$ref" 2>/dev/null) || main=
  if [ -n "$main" ] && [ "$main" != "$(git -C "$root" rev-parse 'HEAD^1')" ] &&
     ! git -C "$root" diff --quiet "$ref" HEAD -- scripts/hw-gate.sh 2>/dev/null; then
    echo "::warning::scripts/hw-gate.sh differs from $ref ($(git -C "$root" rev-parse --short "$ref")): main's later gate fixes are absent until the PR is rebased"
  fi
}

if [ "${1:-}" = --scan-repeat ]; then   # internal: tests/hw_gate_drift_test.sh; before the GPU queue
  repeat_pair_in_log "$2"
  exit $?
fi

if [ "${1:-}" = --drift-verdict ]; then   # internal: tests/hw_gate_drift_test.sh; prints the row's verdict
  drift_row_verdict "${2:-}" "${3:-}"
  exit 0
fi

if [ "${1:-}" = --base-line ]; then   # internal: tests/hw_gate_base_test.sh; before the GPU queue
  gate_base_lines "${2:-$PWD}"
  exit 0
fi

if [ "${1:-}" = --scan-log ]; then   # internal: tests/hw_gate_fatal_log_test.sh; before the GPU queue, takes no ticket
  if line=$(fatal_line_in_log "$2"); then echo "$line"; exit 1; fi
  exit 0
fi


# Fair GPU queue (the protocol is written down in ~/amd-oss/GPU-TOKEN.md on the box): when the gpu-hold helper
# is installed, the whole gate runs inside one claim on ~/GPU-TOKEN instead of racing for it with a noclobber
# open. Claims are served in arrival order, a killed run cannot leave the token behind, the die temperature
# gates the start and aborts the run, and the hold has a deadline. Without the helper this script behaves
# exactly as before. HW_GATE_GPU_HOLD=0 skips the queue; the inner run (GPU_HOLD=1) uses the outer claim.
# engine#2727: a lane that already runs the gate inside its OWN gpu-hold ticket ("gpu-hold -- scripts/hw-gate.sh") is
# inside a claim already, on this queue. gpu-hold now refuses a same-queue nest by name, so without this the gate would
# exit 2 on a pattern that used to run (wastefully: it queued behind its own ticket and waited). Use the outer claim
# instead, which is what HW_GATE_TOKEN=none has always meant for the inner run. A ticket on a DIFFERENT queue - npu-hold,
# which is how the release gate runs - is not this case and still takes its own GPU claim below.
if [ "${GPU_HOLD:-}" != 1 ] && [ "${HW_GATE_GPU_HOLD:-1}" != 0 ] && [ -z "${HW_GATE_TOKEN:-}" ] &&
   [ -n "${GPU_HOLD_HELD_QUEUE:-}" ]; then
    _gq=${GPU_QUEUE_DIR:-$([ -d "${ONEBIT_HOLD_DIR:-/var/lib/1bit-fleet}" ] && printf '%s' "${ONEBIT_HOLD_DIR:-/var/lib/1bit-fleet}/gpu-queue" || printf '%s' "$HOME/GPU-QUEUE")}
    _here=$(cd "$_gq" 2> /dev/null && pwd -P || printf '%s' "$_gq")
    _held=$(cd "$GPU_HOLD_HELD_QUEUE" 2> /dev/null && pwd -P || printf '%s' "$GPU_HOLD_HELD_QUEUE")
    if [ "$_here" = "$_held" ]; then
        GPU_HOLD=1 HW_GATE_TOKEN=none exec "$0" "$@"
    fi
fi
# The 1bit OS appliance (since 2026-11-22) has no gpu-hold and no ~/GPU-TOKEN protocol: its lanes queue with
# `box-hold gpu|npu|both <cmd>` (/usr/local/bin/box-hold, a flock on /tmp/box-locks that takes the GPU and the NPU lock
# for every ticket). The repo's scripts/gpu-hold sits next to this script, so without this the gate would queue on a
# ~/GPU-TOKEN nobody else on the box reads and run its GPU steps beside the lanes. With box-hold present each GPU step
# (and each NPU phase) is its own ticket, at most HW_GATE_HOLD_MINUTES (45, the box rule) long, waiting up to
# HW_GATE_BOX_HOLD_WAIT s (default 10800: lanes hold 45-min tickets and flock is not a FIFO). The step runs with the
# lock descriptors closed, so only box-hold's own shell holds the lock: a killed step, or a survivor of one, cannot
# keep the box. HW_GATE_BOX_HOLD=<path> names the helper, =none turns this off; a gate already running inside a box-hold
# ticket (an ancestor is box-hold) uses that ticket instead of queueing behind itself.
box_hold_ancestor() {   # the PROGRAM is box-hold (argv[0], or argv[1] under `sh box-hold`), not just a mention of it
    local pid=$PPID a0 a1
    while [ -n "$pid" ] && [ "$pid" -gt 1 ] 2> /dev/null; do
        { IFS= read -r -d '' a0; IFS= read -r -d '' a1; } < "/proc/$pid/cmdline" 2> /dev/null || [ -n "${a0:-}" ] || return 1
        [ "${a0##*/}" = box-hold ] || [ "${a1##*/}" = box-hold ] && return 0
        a0="" a1=""
        pid=$(awk '/^PPid:/ {print $2}' "/proc/$pid/status" 2> /dev/null)
    done
    return 1
}
BOX_HOLD=${HW_GATE_BOX_HOLD:-$(command -v box-hold 2> /dev/null || true)}
[ "$BOX_HOLD" = none ] && BOX_HOLD=""
if [ -n "$BOX_HOLD" ] && box_hold_ancestor; then BOX_HOLD=""; BOX_HOLD_OUTER=1; fi
BOX_HOLD_WAIT_S=${HW_GATE_BOX_HOLD_WAIT:-10800}
# one box-hold ticket for "$@": <gpu|npu> <label> <minutes> <cmd...>. rc 4 = the lock never came round (box-hold's own
# code); a step that outlives its ticket ends 124 (timeout's), its children KILLed 30 s after the TERM.
# ONE ticket across consecutive GPU steps (orchestrator, 27 Nov). Measured on run 46014683686: in the ~1 s between one
# step's ticket ending and the next one's being queued, the lane at the head of the queue took the GPU, so every GPU
# phase could wait out a 45-min lane ticket and the gate ran past its job timeout. Now gpu() holds one ticket while the
# steps fit: a background `box-hold gpu` whose command is a holder that only waits (it closes the lock descriptors, so
# only box-hold's own shell holds the lock, and it ends when the gate removes its keep file or the gate is gone). The
# steps run in the gate, never inside box-hold, so a killed or leftover step holds no lock descriptor. Before each step:
# if the time already held + this step's estimate + a margin does not fit in the ticket, the ticket is released and a
# new one taken (at the back of the CI class). Each step runs under `timeout` for the time left on its ticket, so it
# cannot outlive the lock. The estimate is max(HW_GATE_STEP_EST_S, the longest step this run has measured).
HELD_PID="" HELD_T0=0 HELD_DIR="" HELD_MAX_STEP=0
# engine#3626 follow-up: the boot-clock span of each held ticket, so the kernel-gpu-faults row counts only faults inside the
# gate's own tickets. Outside them (the wait for the first ticket, a release before a step that does not fit, before
# the memory retry or the NPU phase) other lanes' jobs hold the GPU, and their page faults are not this gate's.
HELD_UP0=""
up_now() { cut -d' ' -f1 /proc/uptime 2> /dev/null || echo 0; }
HOLD_S=${HW_GATE_HOLD_SECONDS:-$(( ${HW_GATE_HOLD_MINUTES:-45} * 60 ))}
HOLD_MARGIN_S=${HW_GATE_HOLD_MARGIN_S:-60}
hold_release() {
    [ -n "$HELD_PID" ] || return 0
    if [ -n "$HELD_UP0" ] && [ -n "${OUT:-}" ]; then echo "$HELD_UP0 $(up_now)" >> "$OUT/.held-windows"; fi
    HELD_UP0=""
    rm -f "$HELD_DIR/keep"
    wait "$HELD_PID" 2> /dev/null
    HELD_PID="" HELD_T0=0
    rm -rf "$HELD_DIR"; HELD_DIR=""
}
# engine#4452: the gate's ticket now covers BOTH devices (`box-hold both`). On this box the thing that slowed attempt 5
# 13x was host CPU shared with another process; a lane that serves a model on the CPU (the coder) or drives the NPU
# shares those host threads too, so a gpu-only ticket did not exclude it. HW_GATE_BOX_HOLD_DEV keeps the old behaviour
# available for a box that wants the gate to run beside NPU work.
BOX_HOLD_DEV=${HW_GATE_BOX_HOLD_DEV:-both}
hold_acquire() {   # -> 0 held, 4 the lock never came round (box-hold's code), other: box-hold could not run
    local rc
    HELD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/hw-gate-hold.XXXXXX") || return 3
    : > "$HELD_DIR/keep"
    BOX_HOLD_WAIT=$BOX_HOLD_WAIT_S BOX_HOLD_WHO="hw-gate${GITHUB_RUN_ID:+ run $GITHUB_RUN_ID} pid $$" \
        BOX_HOLD_PRIORITY=${HW_GATE_BOX_HOLD_PRIORITY:-${GITHUB_RUN_ID:+ci}} \
        "$BOX_HOLD" "$BOX_HOLD_DEV" timeout -k 5 "$HOLD_S" sh -c 'exec 8>&- 9>&-; : > "$1/granted"
            while [ -e "$1/keep" ] && kill -0 "$2" 2> /dev/null; do sleep 1; done' box-hold-holder "$HELD_DIR" "$$" &
    HELD_PID=$!
    while [ ! -e "$HELD_DIR/granted" ]; do
        if ! kill -0 "$HELD_PID" 2> /dev/null; then
            wait "$HELD_PID"; rc=$?
            HELD_PID=""; rm -rf "$HELD_DIR"; HELD_DIR=""
            return "$rc"
        fi
        sleep 1
    done
    HELD_T0=$(date +%s)
    HELD_UP0=$(up_now)
    return 0
}
# hold_for <estimate s>: make sure a ticket is held with room for a step of that length; sets HOLD_BUDGET to the seconds
# the step may run (the time left on the ticket minus the margin). Returns hold_acquire's code when no ticket could be
# taken. Not in $(...): the held ticket's state must stay in this shell, and a subshell would wait on the holder.
HOLD_BUDGET=0
hold_for() {
    local est=$1 left rc
    [ "$HELD_MAX_STEP" -gt "$est" ] && est=$HELD_MAX_STEP
    if [ -n "$HELD_PID" ]; then
        left=$(( HOLD_S - ($(date +%s) - HELD_T0) - HOLD_MARGIN_S ))
        if [ "$left" -lt "$est" ] || ! kill -0 "$HELD_PID" 2> /dev/null; then hold_release; fi
    fi
    if [ -z "$HELD_PID" ]; then
        hold_acquire; rc=$?
        [ "$rc" = 0 ] || return "$rc"
    fi
    HOLD_BUDGET=$(( HOLD_S - ($(date +%s) - HELD_T0) - HOLD_MARGIN_S ))
}
# Every device step runs through gpu-step-reap: in its own session, under the ticket's time, with every process it
# started reaped before the ticket ends. `timeout` alone signals only its direct child, so a hung server grandchild
# kept /dev/kfd open after the lock was released (#3543/#3568 review: GPU + a separate NPU job = the 11-23 reset).
GPU_STEP_REAP=${GPU_STEP_REAP:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2> /dev/null && pwd)/gpu-step-reap}
box_ticket() {
    local dev=$1 label=$2 minutes=$3; shift 3
    BOX_HOLD_WAIT=$BOX_HOLD_WAIT_S BOX_HOLD_WHO="$label${GITHUB_RUN_ID:+ run $GITHUB_RUN_ID} pid $$" BOX_HOLD_PRIORITY=${HW_GATE_BOX_HOLD_PRIORITY:-${GITHUB_RUN_ID:+ci}} \
        "$BOX_HOLD" "$dev" sh -c 'exec 8>&- 9>&-; exec "$@"' box-hold-step "$GPU_STEP_REAP" "$((minutes * 60))" "$@"
}

# engine#3030: a phase set with NO GPU phase in it does not claim the GPU token. Measured 2026-11-20: `--phases npuserve`
# waited 858 s for /home/bcloud/GPU-TOKEN behind GPU work and then held the GPU for an NPU-only test, which is both a wait
# nobody explains and a hold another lane pays for. The predicate is on the NAMES, before any phase runs, so it costs
# nothing when a GPU phase is present (the default set is untouched).
_npu_only=1
_seen_phases=0
_prev=""
for _a in "$@"; do
    if [ "$_prev" = "--phases" ]; then
        _seen_phases=1
        _set=${_a//,/ }
        for _p in $_set; do
            case "$_p" in
                npu|npuserve) ;;
                *) _npu_only=0 ;;
            esac
        done
    fi
    _prev=$_a
done
# no --phases named: the default set has GPU phases, so the claim stays
[ "$_seen_phases" = 1 ] || _npu_only=0
if [ "${GPU_HOLD:-}" != 1 ] && [ "${HW_GATE_GPU_HOLD:-1}" != 0 ] && [ -z "${HW_GATE_TOKEN:-}" ] && [ "$_npu_only" != 1 ] &&
   [ -z "$BOX_HOLD" ] && [ -z "${BOX_HOLD_OUTER:-}" ]; then
    hold=$(command -v gpu-hold 2> /dev/null || true)
    if [ -z "$hold" ] && [ -x "$(dirname "$0")/gpu-hold" ]; then hold="$(dirname "$0")/gpu-hold"; fi
    if [ -n "$hold" ]; then
        # A refused take costs the queue position: gpu-hold exits 78 while ANY lane's kernel log carries a GPU
        # fault in the last 10 min, so one neighbour that wedges the box every few minutes fails this gate
        # without a single phase running (2026-11-18: /home/bcloud/hrx-2861/repro page-faulted at 14:11 and
        # again at 14:21, and three takes in a row were refused). Wait the window out and retake, twice, then
        # give up with the helper's own status. HW_GATE_FAULT_RETRY_WAIT is the wait before each retake.
        tries=0
        while :; do
            rc=0
            GPU_HOLD=1 HW_GATE_TOKEN=none "$hold" \
                -l "hw-gate${GITHUB_RUN_ID:+ run $GITHUB_RUN_ID} pid $$" \
                -t "${HW_GATE_HOLD_MINUTES:-45}" -w "${HW_GATE_TOKEN_WAIT:-5400}" -- "$0" "$@" || rc=$?
            [ "$rc" = 78 ] || exit "$rc"
            tries=$((tries + 1))
            [ "$tries" -ge 2 ] && exit "$rc"
            echo "hw-gate: gpu-hold refused the take (a GPU fault in the last 10 min); retry $tries in ${HW_GATE_FAULT_RETRY_WAIT:-660}s"
            sleep "${HW_GATE_FAULT_RETRY_WAIT:-660}"
        done
    fi
fi

ROOT=$(cd "$(dirname "$0")/.." && pwd)
STORE=${HW_GATE_STORE:-$HOME/.cache/hw-gate}
MODELS=${HW_GATE_MODELS:-$HOME/models}
# engine #1504: the NPU lock is fleet state, like the GPU token - when the shared hold directory exists it is
# THE lock, so a process running under another account cannot take NPU work on a lock of its own
_HOLD=${ONEBIT_HOLD_DIR:-/var/lib/1bit-fleet}
LOCK=${HW_GATE_LOCK:-$([ -d "$_HOLD" ] && printf '%s' "$_HOLD/npu.lock" || printf '%s' "$HOME/npu.lock")}
LOCK_WAIT=${HW_GATE_LOCK_WAIT:-5400}
# The NPU array's fair claim, the one the rest of the box uses: npu-hold puts the command on ~/NPU-QUEUE and
# ~/NPU-TOKEN, and npu-serve-keeper stops the owner's serve while a ticket waits. ~/npu.lock is a *private*
# flock - only the gates that know about it take it - so on 2026-11-02 an npu phase held only ~/npu.lock while
# another lane held ~/NPU-TOKEN: two AIE2 contexts were live at once and the firmware fired two TDRs
# (aie2_legacy_tdr_detect, Context 6 and 8) inside a 65.49 tok/s row that had passed 50 minutes earlier.
NPU_TOKEN=${HW_GATE_NPU_TOKEN:-$HOME/NPU-TOKEN}
NPU_HOLD=${HW_GATE_NPU_HOLD_BIN:-$(command -v npu-hold 2> /dev/null || true)}
if [ -z "$NPU_HOLD" ] && [ -x "$HOME/.local/bin/npu-hold" ]; then NPU_HOLD=$HOME/.local/bin/npu-hold; fi
# Is <token file> held by an ancestor of this process? A chain already wrapped in one npu-hold (the release
# lane runs "npu-hold -- gate.sh ops kat kld ...") must use that claim, not queue behind itself - the same
# self-deadlock that wedged c18 for 51 min on the GPU queue. The token names its holder's pid.
token_held_by_ancestor() {
    local pid p
    pid=$(sed -n 's/.*pid \([0-9][0-9]*\).*/\1/p' "$1" 2> /dev/null | tail -n 1)
    [ -n "$pid" ] || return 1
    p=$$
    while [ "${p:-0}" -gt 1 ] 2> /dev/null; do
        [ "$p" = "$pid" ] && return 0
        p=$(sed 's/.*) //' "/proc/$p/stat" 2> /dev/null | awk '{print $2}')
        [ -n "${p:-}" ] || return 1
    done
    return 1
}
THERMAL=${HW_GATE_THERMAL:-$HOME/lb/thermal-run.sh}
MEM_FLOOR=${HW_GATE_MEM_FLOOR:-12}
# the build (engine#1504): do not start a compile below this much MemAvailable; wait this many minutes for it
BUILD_MEM_FLOOR=${HW_GATE_BUILD_MEM_FLOOR:-24}
BUILD_MEM_WAIT=${HW_GATE_BUILD_MEM_WAIT:-10}
CODER_URL=${HW_GATE_CODER_URL:-http://127.0.0.1:8090}
CODER_WAIT=${HW_GATE_CODER_WAIT:-900}
# on the appliance the lock is box-hold's (above), so there is no token file to take
TOKEN=${HW_GATE_TOKEN:-$([ -n "$BOX_HOLD" ] || [ -n "${BOX_HOLD_OUTER:-}" ] && printf none || printf '%s' "$HOME/GPU-TOKEN")}
TOKEN_WAIT=${HW_GATE_TOKEN_WAIT:-3600}
TOOLCHAIN=${ONEBIT_HRX_TOOLCHAIN:-/opt/rocm-therock}
PRIVATE=${HW_GATE_PRIVATE:-1}
TEXT=${HW_GATE_TEXT:-$MODELS/qwen38/wikitext-2-raw/wiki.test.raw}
PORT=${HW_GATE_PORT:-18471}
JOBS=${HW_GATE_JOBS:-4}
GOLDEN=$ROOT/tests/golden/hw-gate

# the first hwmon chip that calls itself k10temp. A loop, not `grep -l ... | head -1 | xargs dirname`:
# under pipefail head kills grep (141) and the assignment aborts the gate
TCTL=
for hw in /sys/class/hwmon/*/name; do
  if grep -q k10temp "$hw" 2>/dev/null; then TCTL=$(dirname "$hw")/temp1_input; break; fi
done
tctl() { echo $(( $(cat "$TCTL" 2>/dev/null || echo 0) / 1000 )); }
# thermal-run.sh kills its job at 93 C, so never start one on a box another job has heated: wait
# (up to HW_GATE_COOL_WAIT s) for Tctl <= HW_GATE_COOL_C first
# A process already using the device or the coder port when a step starts is the thing that turns a 151 s kat into
# 1947 s and reports it as rc=124 fifty minutes later (engine#4452: three red runs, different rows stalling each time,
# while a lane `llama-server` on HRX0 and a 30B CPU coder were live). box-hold excludes jobs that also take a ticket;
# it cannot exclude a server someone started outside one. This NAMES them at the start of a step, so the log says which
# process to look at instead of leaving a timeout to explain itself.
#
# Pure filter, so a test can drive it: stdin is "<pid> <cmdline>" lines from `pgrep -af`; the self tree is the gate's
# own pid chain AND descendants (space separated) and is never reported.
foreign_device_users() {
    local selftree="$1" line pid
    while IFS= read -r line; do
        pid=${line%% *}
        # a continuation line of a multi-line cmdline (the body of a heredoc) has no pid: `pgrep -af` joins argv with
        # spaces but embedded newlines stay newlines, so `bash -c "cat > x.sh <<'EOS'\n--device HRX0 …` arrives as extra
        # lines whose first field is a flag. They are text, not a process.
        case "$pid" in ''|*[!0-9]*) continue ;; esac
        case " $selftree " in *" $pid "*) continue ;; esac
        # engine#4452 attempt 4 (12-14): `pgrep -af` prints the whole `bash -c` SCRIPT TEXT, so a lane writing an A/B
        # script with a heredoc (`bash -c "cat > /data/dev/st-bpw/ab-zaya.sh <<'EOS' … --device HRX0 …"`) was named
        # FOREIGN DEVICE OR CODER USER twice while it held no device. A here-document is a program being written, not
        # an invocation: no server binary carries `<<` in its own argv, and the real shapes pinned in the test have not.
        case "$line" in *"<<"*) continue ;; esac
        case "$line" in
            *"--device HRX0"*|*"--device hrx"*|*"--device cpu"*|*"--port 8090"*|*"--port=8090"*|*"-ngl 0 "*|*"-ngl 0$"*) \
                printf '%s\n' "$line" ;;
        esac
    done
}

# every descendant of $1, recursively: the gate starts its OWN `llama-server --device HRX0 -ngl 99` per kat step, and
# `pgrep -af -- '--device HRX0'` finds it whenever one is still up as the next step's cool() runs -- naming our own
# child as foreign is how a warning becomes noise every reader skips (review on #4476).
descendant_pids() {
    local p
    for p in $(pgrep -P "$1" 2>/dev/null); do
        printf '%s\n' "$p"
        descendant_pids "$p"
    done
}

cool() {
  local waited=0
  # engine#4452: the wait is skipped when the caller already paid for it BEFORE the ticket (HW_GATE_COOLED, set in gpu()
  # after the parent's own cool): the wait inside `--cool` came out of the step's budget -- run 49161498015 logged
  # 3018 s of heat/memory waiting and `ops` was killed at 3084 s having spent most of it waiting, while the same phase
  # took 234 s on a cool box.
  if [ "${HW_GATE_COOLED:-0}" != 1 ]; then
    while [ "$(tctl)" -gt "${HW_GATE_COOL_C:-75}" ] && [ "$waited" -lt "${HW_GATE_COOL_WAIT:-600}" ]; do
      sleep 2; waited=$((waited + 2))
    done
    [ "$waited" -gt 0 ] && echo "hw-gate: waited ${waited}s for Tctl to fall to $(tctl) C" >&2
  fi
  # ... and name who else is on the device before the step starts (foreign_device_users above). A warning, not a gate:
  # the two live cases are legitimate servers that outlived their ticket, and refusing on them would freeze the row.
  # root at the GATE pid: the normal step path reaches cool() as a `$0 --cool` child, where $$ is that child and the
  # gate's own servers (siblings of it) would not be in `descendant_pids $$` and would be named as foreign every step.
  root=${HW_GATE_SELF:-$$}
  tree="$root $PPID $(descendant_pids "$root" | tr '\n' ' ')"
  pgrep -af -- '--device HRX0|--device hrx|--device cpu|--port 8090|--port=8090|-ngl 0' 2>/dev/null | {
    found=""
    while IFS= read -r line; do
      hit=$(printf '%s\n' "$line" | foreign_device_users "$tree")
      [ -n "$hit" ] && found="$found$hit; "
    done
    # "device or coder", not "device": a `--port 8090`-only match can be any listener (the test pins an nginx), and the
    # message must be true for the case that already exists.
    [ -n "$found" ] && printf 'hw-gate: ::warning::FOREIGN DEVICE OR CODER USER before this step -- %s\n' "$found" >&2
  }
  return 0
}

# The ops the HRX bugs touched: matmul (#370, the kquant/dot4i work), MoE matmul (#308),
# flash attention (#313 prompt FA NaN, #310 MLA dk 576, #140 decode-split), the gated delta net and
# its conv (Qwen3.5/3.8, #315), GET_ROWS (the IQ quant ports), ROPE and the norms of the fused
# qwen.attention path (#318, #319).
OPS=${HW_GATE_OPS:-MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT,GATED_DELTA_NET,SSM_CONV,GET_ROWS,ROPE,RMS_NORM,SOFT_MAX}
# The same ops as STEPS: `;` separates the groups, one `test-backend-ops` invocation (and one box-hold
# ticket) each. The first group is the matmul and flash-attention suites, which are where the time goes.
# `HW_GATE_OPS` still names the whole set for a caller that wants one run; `HW_GATE_OPS_GROUPS` overrides
# this split (a single group reproduces the old behaviour).
OPS_GROUPS=${HW_GATE_OPS_GROUPS:-MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT;GATED_DELTA_NET,SSM_CONV,GET_ROWS,ROPE,RMS_NORM,SOFT_MAX}
# Ops that legitimately run no case on HRX0 today, one "<OP> on <backend>" per line (fork #587, engine#4053).
# test-backend-ops used to count "a requested op ran no case" as a pass; with fork #587 it reports the op and exits 1,
# so the row has to decide. These are the fusion-claimed ops: fused-context-claim.h needs v produced by a fused op
# and the standalone cases feed it from a leaf, so GATED_DELTA_NET declines (as do LIGHTNING_INDEXER, TOP_K_MASK and
# the DSV4_HC_* ops, which are not in OPS). Listing one here keeps the row green and *names it in the detail*;
# every other op that runs no case fails the row, so a renamed op or a broken filter can never read as coverage.
# Empty this (HW_GATE_OPS_DECLINED=) to make every skipped op fail.
OPS_DECLINED_KNOWN=${HW_GATE_OPS_DECLINED-"GATED_DELTA_NET on HRX0"}
# Cases KNOWN-ISSUES.md lists as intermittent: a failure of only these is re-run once.
FLAKY_CASES=${HW_GATE_FLAKY:-"MUL_MAT(type_a=f32,type_b=f32,m=1,n=1,k=2048"}

# name | file under $MODELS | kat --repeat | needle (1 = run tests/hrx_long_prompt.py on it)
#   | extra llama-server arguments
# The first three are K-quants (ZAYA1-8B routes 1 of 16 experts). The Qwen3.6-35B-A3B row covers
# MUL_MAT_ID with top-8 of 256 experts (IQ4_XS / IQ3_S experts, qwen35moe), the IQ row the IQ4_XS matmul and GET_ROWS paths. The
# needle runs on a small and a mid-size model.
# The two -kq8/-kvq8 rows serve Qwen3-0.6B with a q8_0 K cache (V f16, `-ctk q8_0` alone) and with
# q8_0 K and V. Their kat needle (~4.7K tokens) and the 7.1K-token needle decode past 1024 KV
# cells, where the add-on's split decode kernel (fa_decode_q8_d128) takes over from the prompt
# kernel; the short cases cover the prompt kernel with one query. Both bugs of gpu-kernels #11
# showed only there: a launch parameter registered on the wrong kernel (every long decode failed
# with "compiled ABI does not match manifest", HTTP 500) and an f16 V read that covered dims
# 0..31 only (test-backend-ops has no FLASH_ATTN_EXT case with K and V of different types).
# Rows with server arguments run kat, needle and placement, not kld: the KLD bases are stored per
# model file and recorded with the default f16 cache.
# engine#2501: qwen3-coder-30b-a3b|Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf|2|0 -- re-enable when #2494 closes. Its
# multi-token prefill faults the GPU (MES REMOVE_QUEUE -> MODE2 reset), so every gate run would reproduce the crash
# trigger, and its GGUF was removed from ~/models. Its MoE coverage moved to the qwen3.6-35b-a3b row.
MODEL_TABLE="qwen3-0.6b|Qwen3-0.6B-Q4_K_M.gguf|3|1
zaya1-8b|zaya1-8b-Q4_K_M.gguf|2|1
qwen3.8-27b|qwen38/UD-Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf|2|0
qwen3.6-35b-a3b|qwen36/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf|2|0
qwen3-4b-iq4xs|Qwen3-4B-IQ4_XS.gguf|2|0
qwen3-0.6b-kq8|Qwen3-0.6B-Q4_K_M.gguf|2|1|-fa on -ctk q8_0
qwen3-0.6b-kvq8|Qwen3-0.6B-Q4_K_M.gguf|2|1|-fa on -ctk q8_0 -ctv q8_0"

# engine#4452 (12-15): the measured pair whose FRESH (prime) answer and repeats differ on the HRX path until the
# fork bug is fixed (BACKLOG line 197; st-onnx bisecting). Listed as <model>:<case>[,<case>]. The gate names it to
# kat with --known-fresh-nondet for that model only, and ALWAYS reports a row for it: KNOWN while the mismatch is
# seen, FAIL the day it is gone ("the known mismatch is gone: drop the allowance") so the allowance goes with the
# fix. Nothing else gets an allowance -- every other case keeps the golden-vs-repeat FAIL.
KAT_KNOWN_FRESH_NONDET="zaya1-8b:varied-1620w"
kat_known_cases() {   # <model> -> the allowed case list for that model, empty when the model has none
    local e
    for e in $KAT_KNOWN_FRESH_NONDET; do
        case "$e" in "$1":*) printf '%s' "${e#*:}"; return 0 ;; esac
    done
}
kat_known_row() {   # <model> <nk: the `known` lines kat printed> -> "<status>\t<detail>" or nothing
    local cases
    cases=$(kat_known_cases "$1")
    [ -n "$cases" ] || return 0
    if [ "${2:-0}" != 0 ]; then
        printf 'KNOWN\t%s known fresh-vs-repeat case(s) of %s -- the HRX bug, BACKLOG line 197, engine#4452\n' "$2" "$cases"
    else
        printf 'FAIL\tthe known mismatch is gone: %s has no fresh-vs-repeat difference -- drop the allowance (engine#4452, BACKLOG line 197)\n' "$cases"
    fi
}

# tools/mem_budget.py (through hw_gate_manifest.py): never start a GPU step that would push the box into
# the engine#315 regime (faults seen only at GTT >= 95 GiB) or past MemAvailable. "-" = no model.
memcheck() {
  python3 "$ROOT/tools/hw_gate_manifest.py" memcheck "$1" "$ROOT/third_party/llama.cpp"
}

BUILT=0 BIN="" PHASES="build,ops,kat,kld,needle,placement" ONLY_MODELS="" MODE=check SERVE_STEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --bin) BIN=$(cd "$2" && pwd); shift 2 ;;
    --phases) PHASES=$2; shift 2 ;;
    --models) ONLY_MODELS=$2; shift 2 ;;
    --record) MODE=record; shift ;;
    --cool)  # internal: wait for a cool box, check memory, then run the step
      shift; cool
      [ -n "${HW_GATE_STAMP:-}" ] && date +%s > "$HW_GATE_STAMP"   # the step starts here
      if [ "${1:-}" = --mem ]; then memcheck "$2" || exit 76; shift 2; fi
      exec "$@" ;;
    --serve-step) SERVE_STEP=1; shift; break ;;   # internal: one model's kat (+ needle) inside the lock
    *) echo "hw-gate: unknown argument $1" >&2; exit 2 ;;
  esac
done

# tools/mem_budget.py: never start a GPU step that would push the box into the engine#315 regime
# (faults seen only at GTT >= 95 GiB) or past MemAvailable. "-" = no model (test-backend-ops).
# sort reads all of find's output, so it is sort that a `head` would kill; take the first line instead
LIBHSA=$(find "$TOOLCHAIN" -path '*/libhsa-runtime64.so.1' 2>/dev/null | sort)
LIBHSA=${LIBHSA%%$'\n'*}
export IREE_HAL_AMDGPU_LIBHSA_PATH=${IREE_HAL_AMDGPU_LIBHSA_PATH:-$LIBHSA}

# engine#315 candidate 1: the hardware gate runs test-backend-ops / llama-bench / llama-server itself, so it needs
# the save-area trio in its own environment. engine#715 moved the definition into scripts/hrx-env.sh, which is the
# same block every such script now sources; a caller's own value still wins there, and HRX_SVM=1 opts out.
. "$(dirname "$0")/hrx-env.sh" --check

# engine#3916: a code publication that outlives its budget is retried once (llama.cpp, PR #589) but a
# cold JIT of a big kernel set can still outlast the library's 60 s default, and one lost case took the
# whole row down in run 48216654809 (kat qwen3.8-27b and qwen3.6-35b-a3b, needle, and the
# FLASH_ATTN_EXT kv=8192 ops cases). Every HRX child the gate starts — test-backend-ops, llama-server,
# llama-perplexity — inherits this budget; HW_GATE_CODE_PUBLICATION_TIMEOUT_MS overrides it, and the
# library clamps it to [1 ms, 1 h].
export HRX_CODE_PUBLICATION_TIMEOUT_MS=${HRX_CODE_PUBLICATION_TIMEOUT_MS:-${HW_GATE_CODE_PUBLICATION_TIMEOUT_MS:-600000}}

# ---- internal: one model in one step: serve it, run kat (and the needle), stop the server,
# then llama-perplexity for the KLD. Exit bits: 1 kat failed, 4 needle failed, 8 perplexity failed;
# 3 = the server did not come up. The placement verdict is read from the server log afterwards.
if [ "$SERVE_STEP" = 1 ]; then
  name=$1 model=$2 repeat=$3 out=$4 needle=$5 dokat=$6 dokld=$7 base=$8 doplace=${9:-0}
  read -r -a srvargs <<< "${10:-}"   # the row's extra llama-server arguments (MODEL_TABLE)
  log=$out/server-$name.log
  rc=0
  if [ "$dokat" = 1 ] || [ "$needle" = 1 ] || [ "$doplace" = 1 ]; then
    # placement: the report for every graph (GGML_HRX_REPORT=2) at the verbosity that lets the
    # library's INFO lines through (-lv 4), and no strict abort, so the gate reports the nodes
    # instead of losing the kat to a dead server
    place_env=() place_args=()
    [ "$doplace" = 1 ] && place_env=(GGML_HRX_REPORT=2 GGML_HRX_STRICT=0) place_args=(-lv 4)
    : > "$log"
    serve_up
    date +%s > "$out/t-$name-loaded"
    # engine#4452: pay the kernel publication (warm_prompt above) OUTSIDE kat's 600 s request budget. A cold
    # publication ran 2-4 minutes and timed out the first request; this request has the longer budget and its
    # duration is recorded either way, so the log says "publication" instead of a row whose rc=124 explains nothing.
    warm_t0=$(date +%s); warm_rc=0
    curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$(warm_prompt "${HW_GATE_WARM_CHARS:-13200}")\"}],\"max_tokens\":1,\"temperature\":0,\"cache_prompt\":false}" \
      --max-time "${HW_GATE_WARM_TIMEOUT_S:-1500}" > /dev/null 2>&1 || warm_rc=$?
    warm_s=$(( $(date +%s) - warm_t0 ))
    printf '%s\n' "$warm_s" > "$out/warm-$name-s"
    echo "hw-gate: kernel publication pre-warm for $name: ${warm_s}s, rc $warm_rc" >&2
    # engine#4452 (12-14): the warm request leaves server state that makes the FIRST request of a prompt after it
    # answer differently from the repeats -- measured on zaya1-8b at both pins: `varied-1620w` ran [x, A, A] with
    # the warm in this server, and without the first request only when the warm was in another process (which
    # bought nothing: the publication is per-process, a fresh server paid 486 s + 364 s inside kat). So there is
    # ONE server, the warm stays in it, and kat.py --prime sends one discarded request before each case's
    # determinism repeats -- the pair compares steady-state answers (proved both models: no nondet) and a prime
    # that still differs is reported as the known HRX bug, not a pair failure.
    if [ "$dokat" = 1 ]; then
      knn=$(kat_known_cases "$name"); knn_args=()
      [ -n "$knn" ] && knn_args=(--known-fresh-nondet "$knn")
      if [ "$MODE" = record ]; then
        python3 "$ROOT/tools/kat.py" run --url "http://127.0.0.1:$PORT" --repeat "$repeat" --prime \
          "${knn_args[@]}" --out "$GOLDEN/kat-$name.json" > "$out/kat-$name.txt" 2>&1 || rc=1
      else
        python3 "$ROOT/tools/kat.py" check --url "http://127.0.0.1:$PORT" --repeat "$repeat" --prime \
          "${knn_args[@]}" --golden "$GOLDEN/kat-$name.json" --out "$out/kat-$name.json" > "$out/kat-$name.txt" 2>&1 || rc=1
      fi
    fi
    if [ "$needle" = 1 ]; then
      python3 "$ROOT/tests/hrx_long_prompt.py" --url "http://127.0.0.1:$PORT" > "$out/needle-$name.txt" 2>&1 || rc=$((rc | 4))
    fi
    # engine#4185: the same prompt twice, back to back, so the row owns a like-for-like pair (engine#4185's design: a
    # repeat of the first prompt is the only comparison tok/s supports). Deterministic content, temperature 0, same
    # max_tokens, so the only difference the server can report is the speed.
    # "cache_prompt":false is what makes that pair two evaluations of the same prompt: `llama-server` caches the prefix by
    # default, so without it the repeat reports "prompt eval time = ... / 1 tokens" and repeat_pair_in_log sees 13 tokens
    # then 1 -- exit 3, "the pair is absent", on every healthy model (fleet BACKLOG 12-11, measured on ryzen: 13 tokens /
    # 366.7 tok/s then 1 / 54.2 cached, against 13 / 254.4 then 13 / 266.2 with the field). Same convention as
    # tools/kat.py:93, tests/hrx_long_prompt.py:83. Pinned by tests/hw_gate_drift_test.sh arm 8.
    for _ in 1 2; do
      curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"Name three primary colors."}],"max_tokens":16,"temperature":0,"cache_prompt":false}' \
        > /dev/null 2>&1 || true
    done
    if [ "$doplace" = 1 ] && [ "$dokat" = 0 ] && [ "$needle" = 0 ]; then
      # placement alone: one chat request, so a prompt graph and decode graphs are scheduled too
      curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"Name three primary colors."}],"max_tokens":16}' > /dev/null 2>&1 || true
    fi
    date +%s > "$out/t-$name-kat"
    kill $srv 2>/dev/null; wait $srv 2>/dev/null; trap - EXIT
  fi
  if [ "$dokld" = 1 ]; then
    kargs=(--kl-divergence-base "$base"); [ "$MODE" = check ] && kargs+=(--kl-divergence)
    "$BIN/llama-perplexity" -m "$model" -f "$TEXT" -c 512 --chunks 8 -b 512 -ub 512 --device HRX0 -ngl 99 \
      "${kargs[@]}" > "$out/kld-$name.log" 2>&1 || rc=$((rc | 8))
  fi
  exit $rc
fi

OUT=${HW_GATE_OUT:-$STORE/runs/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT" "$STORE/kld"
RESULTS=$OUT/results.tsv
: > "$RESULTS"
START=$(date +%s)
START_UP=$(cut -d' ' -f1 /proc/uptime 2> /dev/null || echo 0)   # the kernel log's clock: seconds since boot
infra=0

note() { printf '%s\n' "$*" | tee -a "$OUT/gate.log"; }
result() {  # check status secs detail
  printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> "$RESULTS"
  note "$(printf '%-28s %-4s %5ss  %s' "$1" "$2" "$3" "$4")"
}
has() { case ",$PHASES," in *",$1,"*) return 0 ;; esac; return 1; }
want_model() { [ -z "$ONLY_MODELS" ] && return 0; case ",$ONLY_MODELS," in *",$1,"*) return 0 ;; esac; return 1; }

# A foreign HRX0 user is invisible to the co-operative hold: the ticket only excludes jobs that also take it, so
# anything on HRX0 that does not use the protocol keeps the GPU and the run discovers it fifty minutes later as
# `rc 124` in whichever row happened to slow down. Measured (BACKLOG 12-14, st-bpw): a lane's own
# `llama-server --device HRX0` was live while this gate ran, and a clean-window A/B then showed the pin was not at
# fault. Naming it before the first GPU step turns "the row timed out" into "the box had a user this gate cannot
# exclude". Best-effort by construction: /proc is readable for our own processes, and a server started by another
# account may not expose its cmdline, so this reports what it can see rather than promising an empty box.
foreign_hrx0() {   # "<pid>\t<cmdline>" for processes on HRX0 that this run did not start
  # Builtins only, one mapfile per /proc entry: the first version forked `tr`, a command substitution and `cut` for every
  # process on the box (765 ms per scan against 599 entries, measured) - 600 forks to answer a pre-flight question, on a
  # box whose whole problem is contention. mapfile -d '' splits the NUL-separated cmdline without a fork (14 ms, same
  # answers on the same tree). `percent.140s` keeps the cmdline cap the earlier `cut -c1-140` had.
  local d pid proc=${HW_GATE_PROC:-/proc} args   # HW_GATE_PROC=<dir> reads a fake tree of <pid>/cmdline files (tests)
  for d in "$proc"/[0-9]*; do
    pid=${d##*/}
    [ "$pid" = "$$" ] && continue
    [ -r "$d/cmdline" ] || continue          # a /proc entry can vanish (or be unreadable for another account) mid-scan
    args=()
    # stderr first: redirections apply left to right, so a failure on `<` (the pid exited since the read test)
    # would be reported to the stderr in place *before* `2> /dev/null` is installed. The order is the fix.
    mapfile -d '' -t args 2> /dev/null < "$d/cmdline" || continue
    case " ${args[*]} " in
      *" --device HRX0 "* | *" --device=HRX0 "*) printf '%s\t%s\n' "$pid" "$(printf '%.140s' "${args[*]}")" ;;
    esac
  done
}

# HW_GATE_FOREIGN_HRX=warn (default) names every foreign HRX0 user and proceeds; =fail exits 2 (INCOMPLETE - a box this
# gate cannot judge); =wait polls up to HW_GATE_FOREIGN_HRX_WAIT seconds for the box to empty first; =off skips the scan.
foreign_hrx0_preflight() {
  local mode=${HW_GATE_FOREIGN_HRX:-warn} found waited=0 line
  found=$(foreign_hrx0)
  while [ -n "$found" ] && [ "$mode" = wait ] && [ "$waited" -lt "${HW_GATE_FOREIGN_HRX_WAIT:-300}" ]; do
    sleep 10; waited=$((waited + 10)); found=$(foreign_hrx0)
  done
  [ -z "$found" ] && return 0
  while IFS= read -r line; do
    note "::warning::hw-gate: a foreign process is on HRX0 and this gate's ticket does not exclude it: $line"
  done <<< "$found"
  if [ "$mode" = fail ]; then
    note "::error::hw-gate: refusing to judge the box with a foreign HRX0 user (HW_GATE_FOREIGN_HRX=fail)"
    return 1
  fi
  note "hw-gate: proceeding - a row that slows down may be this, not the pin"
  return 0
}

# The kernel log since the gate started, one "[<seconds since boot>] <message>" line each (engine#3626). journalctl alone
# was blind on the appliance (no journald: "No journal files were found", so the ring check always counted 0), and the
# runner account cannot read dmesg there (dmesg_restrict=1) except through its passwordless sudo. In order: dmesg,
# sudo -n dmesg, journalctl -k (only when it has entries). HW_GATE_KLOG=<file> reads a file instead (tests).
# Prints nothing and returns 1 when no source can be read.
kernel_log() {
  if [ -n "${HW_GATE_KLOG:-}" ]; then cat "$HW_GATE_KLOG" 2> /dev/null; return; fi
  local out
  out=$(dmesg 2> /dev/null) && [ -n "$out" ] && { printf '%s\n' "$out"; return 0; }
  out=$(sudo -n dmesg 2> /dev/null) && [ -n "$out" ] && { printf '%s\n' "$out"; return 0; }
  out=$(journalctl -k -o short-monotonic --no-pager 2> /dev/null | grep -v '^-- ') && [ -n "$out" ] && { printf '%s\n' "$out"; return 0; }
  return 1
}
klog_since() {   # lines logged at or after the gate's start (boot clock), from kernel_log
  kernel_log | awk -v s="$START_UP" 'match($0, /\[ *[0-9]+\.[0-9]+\]/) { t = substr($0, RSTART + 1, RLENGTH - 2) + 0; if (t >= s + 0) print }'
}
ring_timeouts() { klog_since | grep -c "ring .*timeout" || true; }
# the lines of klog_since this gate answers for (engine#3626 follow-up): with held box-hold tickets (BOX_HOLD set), only
# lines inside a held ticket's span (the closed ones in $OUT/.held-windows plus the one held now); without box-hold, or
# inside an outer ticket (BOX_HOLD_OUTER), the whole run is the gate's.
klog_counted() {
  if [ -z "$BOX_HOLD" ]; then klog_since; return; fi
  local w=$OUT/.windows-now
  { cat "$OUT/.held-windows" 2> /dev/null; [ -n "$HELD_UP0" ] && echo "$HELD_UP0 $(up_now)"; } > "$w"
  klog_since | awk -v W="$w" 'BEGIN { n = 0; while ((getline l < W) > 0) { split(l, x, " "); a[n] = x[1] + 0; b[n] = x[2] + 0; n++ } }
    match($0, /\[ *[0-9]+\.[0-9]+\]/) { t = substr($0, RSTART + 1, RLENGTH - 2) + 0; for (i = 0; i < n; i++) if (t >= a[i] && t <= b[i]) { print; next } }'
}
# A GPU page fault takes the whole GPU down on this hardware (engine#3626: gfxhub fault -> MES REMOVE_QUEUE timeout ->
# MODE2 reset of every process's queues), so ANY page-fault line during the run fails the gate. The MES and reset lines
# are counted too, for the detail.
GPU_FAULT_RE='\[gfxhub\] page fault'
gpu_faults() { klog_counted | grep -c "$GPU_FAULT_RE" || true; }

coder_busy_from_json() {  # stdin: the /slots body. prints the busy count, or -1 when it cannot be read
  python3 -c 'import json,sys
try: print(sum(1 for s in json.load(sys.stdin) if s.get("is_processing")))
except Exception: print(-1)'
}

wait_coder_idle() {  # the PR-Agent's Vulkan model: never start an HRX step while it is generating
  local waited=0
  while [ "$waited" -lt "$CODER_WAIT" ]; do
    # `curl -s` exits 0 on a 404 and the old parser answered 0 for every unreadable body, so "cannot ask" and
    # "idle" were the same answer and this probe could not fail. The guard is coder_busy_from_json's `-1` for an
    # unparseable body; `-f` is not what protects, it is what lets the message say "did not answer" rather than
    # "answered something that is not a slots list". Measured: with `-f` removed the safety arms still pass, which
    # is why the test pins the parse and not the flag.
    local body rc
    body=$(curl -sf --max-time 5 "$CODER_URL/slots" 2>/dev/null); rc=$?
    if [ "$rc" != 0 ]; then
      # curl 7 = could not connect, i.e. NOTHING is listening. That is the normal state of the bench box (the coder
      # model is a user unit that is usually off), and it used to print the same "did not answer" warning as a
      # timeout, so every green run carried a line that read like a fault (engine#4452 review, orchestrator 19:25).
      if [ "$rc" = 7 ]; then
        note "::warning::$CODER_URL/slots -- nothing is listening (curl exit 7): the coder model is not running on this box, so there is nothing to wait for; proceeding"
      else
        note "::warning::$CODER_URL/slots did not answer (curl exit $rc) - cannot tell whether the coder is busy, proceeding"
      fi
      return 0
    fi
    busy=$(printf '%s' "$body" | coder_busy_from_json)
    if [ "${busy:-}" = -1 ]; then
      note "::warning::$CODER_URL/slots answered something that is not a slots list - cannot tell whether the coder is busy, proceeding"
      return 0
    fi
    [ "${busy:-0}" = 0 ] && return 0
    [ "$waited" = 0 ] && note "waiting for coder-llm ($CODER_URL) to finish a request"
    sleep 15; waited=$((waited + 15))
  done
  note "::warning::coder-llm still busy after ${CODER_WAIT}s; running anyway"
}

# The fleet's GPU token (see the header): taken once, before the first GPU step, held to the end
TOKEN_HELD=""
take_token() {
  [ -n "$TOKEN_HELD" ] && return 0
  [ "$TOKEN" = none ] || [ -z "$TOKEN" ] && return 0
  local mine waited=0 holder last=""
  while :; do
    mine="hw-gate ${GITHUB_RUN_ID:+run $GITHUB_RUN_ID }pid $$ $(date -Is)"
    if ( set -o noclobber; printf '%s\n' "$mine" > "$TOKEN" ) 2> /dev/null; then
      TOKEN_HELD=$mine
      note "took $TOKEN ($mine) after waiting ${waited}s"
      return 0
    fi
    holder=$(cat "$TOKEN" 2> /dev/null || true)
    if [ "$holder" != "$last" ]; then note "waiting for $TOKEN, held by: ${holder:-?}"; last=$holder; fi
    if [ "$waited" -ge "$TOKEN_WAIT" ]; then
      note "::error::$TOKEN is still held after ${TOKEN_WAIT}s (by: ${holder:-?}); the gate did not run its GPU steps"
      return 1
    fi
    sleep 15; waited=$((waited + 15))
  done
}
release_token() {
  if [ -n "$TOKEN_HELD" ] && [ "$(cat "$TOKEN" 2> /dev/null)" = "$TOKEN_HELD" ]; then
    rm -f "$TOKEN"
  fi
  TOKEN_HELD=""
}
# engine#4452: a process this gate started must not outlive the run. A step whose reap missed something (a serve in D
# state, a cancelled job) left a 1bit/llama-server behind that the next box-hold "ended: N leftover" had to kill; this
# reaps the gate's own descendants on the way out and says which ones they were.
own_descendants() {   # <pid> -> every descendant, one per line; one awk over /proc, so no subshell of its own is listed
    # `cat` feeds awk, NOT `/proc/<pid>/stat` on awk's command line: a process that exits between the glob and awk's
    # open makes awk FATAL on the missing path and END never runs, so the walk returned nothing and reap_leftovers
    # killed nothing (measured by st-review on #4487: 10 of 10 runs under child churn, got 0 pids; the same fix
    # `cpu_snapshot` got in #4484). cat skips a vanished file, so the pid has to come from the line.
    local self=${BASHPID:-0}   # this shell (the $( ) in reap_leftovers), not the awk of the pipeline below
    cat /proc/[0-9]*/stat 2>/dev/null | awk -v root="$1" -v self="$self" '
        {
            pid = $0; sub(/ .*/, "", pid)
            line = $0; sub(/^.*\) /, "", line); n = split(line, f, " ")   # drop "pid (comm) ", then state is field 1
            kids[f[2]] = kids[f[2]] " " pid                                 # ppid is field 2 after the strip
        }
        END {
            q[1] = root; nq = 1
            for (i = 1; i <= nq; i++) {
                m = split(kids[q[i]], c, " ")
                for (j = 1; j <= m; j++) if (c[j] != "" && c[j] != self) { print c[j]; q[++nq] = c[j] }
            }
        }'
}
reap_leftovers() {
    local pids left i
    pids=$(own_descendants $$)
    [ -n "${pids// /}" ] || return 0
    echo "hw-gate: reaping leftover processes: $(for p in $pids; do printf '%s %s; ' "$p" "$(cat "/proc/$p/comm" 2>/dev/null)"; done)" >&2
    kill -TERM $pids 2>/dev/null
    for i in 1 2 3 4 5; do
        sleep 0.2
        left=$(own_descendants $$)
        [ -z "${left// /}" ] && break
    done
    [ -n "${left// /}" ] && kill -KILL $left 2>/dev/null
    wait $pids 2>/dev/null      # reap the zombies so the process table has nothing left to list
    return 0
}
# release the ticket BEFORE reaping: the gate's own box-hold holder is a direct child (`$!` of hold_acquire,
# HELD_PID), so reaping first killed the live holder every run and printed it as a leftover (st-review on
# #4487: hold_acquire rc=0 HELD_PID=2806423, then "reaping leftover processes: 2806423 timeout; ...").
trap 'hold_release; release_token; reap_leftovers' EXIT
trap 'exit 143' TERM INT HUP   # so a killed run (timeout, CI cancel) still releases it

# run "$@" on the GPU: hold the GPU token, wait for coder-llm, run it under mem-guard + thermal-run
# (no ~/npu.lock: engine#682, measured in engine#673). The guard is --term: its default SIGKILL ends
# thermal-run but not thermal-run's scope, so the step it "killed" kept running and kept its memory
# (engine#1504; tests/hw_gate_mem_test.sh).
# engine#4452 attempt 5: the gate ran 13x slow (ops group 1 rc=124 at 3094 s, 27B kat 2062 s) and the box could NOT say
# who: no atop/sar/accounting, no dmesg for the window, and box-hold logs focus and ended but not grants. So each GPU step
# now records who used the HOST CPU in the second before it started, with numbers, so the next slow run names its own
# neighbourhood instead of leaving a timeout to be blamed on the pin.
#
# Two review points (2026-12-14 15:07Z) are why this samples /proc instead of reading `ps -o pcpu`:
#   * ps's pcpu is a LIFETIME AVERAGE (cputime / elapsed since start), not "now": a server that burned for 5 s and then
#     idled read 75.8 -> 18.2 on this box (measured), so a long-lived process reads low while it hammers and high while
#     it idles. Two /proc/<pid>/stat reads `HW_GATE_HOG_SAMPLE_S` apart (default 1 s) give the rate over that interval.
#   * this box's ps is busybox, which has no --sort/-o pcpu: the previous version was silently dead here (2>/dev/null
#     turned "could not look" into "no hog"). /proc needs no ps.
# Pure function on its input (two snapshot files), so a test can drive it with no processes involved.
cpu_hogs() {   # <t0 snapshot> <t1 snapshot> <interval s> <min pcpu> -> "pid pcpu comm", busiest first, top 5
    local t0=$1 t1=$2 iv=${3:-1} min=${4:-10} tck
    tck=$(getconf CLK_TCK 2>/dev/null || echo 100)
    awk -v tck="$tck" -v iv="$iv" -v min="$min" '
        NR == FNR { a[$1] = $2; comm[$1] = $3; next }
        {
            if (!($1 in a)) next
            d = $2 - a[$1]
            if (d <= 0) next
            p = d / tck / iv * 100
            if (p >= min) printf "%.1f %s %s\n", p, $1, $3
        }
    ' "$t0" "$t1" | sort -rn | head -5 | awk '{ printf "%s %s %s\n", $2, $1, $3 }'
}

cpu_snapshot() {   # <file> -- "<pid> <utime+stime ticks> <comm>" for every /proc entry, one cat + one awk
    # `cat` feeds awk, not `/proc/<pid>/stat` on awk's command line: a process that exits between the glob and awk's
    # open makes awk FATAL on the missing path, so the snapshot ended at that pid -- and since the glob is in pid
    # order that silently dropped the NEWEST processes (measured in CI and locally: 288 of 714 lines, the pid under
    # test gone; engine#4484 red). cat skips a vanished file and carries on; the pid and comm are read from the line.
    cat /proc/[0-9]*/stat 2>/dev/null | awk '{
        line = $0
        pid = line; sub(/ .*/, "", pid)
        comm = line; sub(/^[0-9]+ \(/, "", comm); sub(/\).*/, "", comm)
        sub(/^.*\) /, "", line)                       # drop "pid (comm) ", then state is field 1
        n = split(line, f, " ")
        if (pid ~ /^[0-9]+$/) print pid, f[12] + f[13], comm
    }' > "$1"
}

cpu_before_step() {   # the line gpu() prints before a step: sample for HW_GATE_HOG_SAMPLE_S (default 1 s), then filter
    local iv=${HW_GATE_HOG_SAMPLE_S:-1} d hogs
    d=$(mktemp -d 2>/dev/null) || { echo "hw-gate: could not sample cpu (no temp dir)" >&2; return 0; }
    cpu_snapshot "$d/t0"
    sleep "$iv"
    cpu_snapshot "$d/t1"
    if [ ! -s "$d/t0" ] || [ ! -s "$d/t1" ]; then
        echo "hw-gate: could not read /proc/*/stat for the cpu sample" >&2   # not silent: "could not look" != "no hog"
    else
        hogs=$(cpu_hogs "$d/t0" "$d/t1" "$iv" "${HW_GATE_HOG_MIN_PCPU:-10}")
        [ -n "$hogs" ] && printf 'hw-gate: top CPU over the last %ss before the step (%%cpu, >=%s%%):\n%s\n' \
            "$iv" "${HW_GATE_HOG_MIN_PCPU:-10}" "$hogs" >&2
    fi
    rm -rf "$d"
}

gpu() {
  if ! take_token; then
    result gpu-token SKIP "$TOKEN_WAIT" "$TOKEN held by another job for ${TOKEN_WAIT}s: $(cat "$TOKEN" 2> /dev/null)"
    exit 2
  fi
  wait_coder_idle
  local before after rc
  before=$(ring_timeouts)
  local tries=0 t0 t1
  t0=$(date +%s)
  export HW_GATE_STAMP=$OUT/.stamp
  rm -f "$HW_GATE_STAMP"
  while :; do
    local ticket=() budget s0   # on the appliance the steps share one held box-hold ticket (see hold_for)
    # the thermal wait happens HERE, before the ticket is held: inside the ticket it is paid out of the step's own
    # time (engine#4452). It is paid on EVERY call, not once per run: an exported flag made steps 2..n start at 90 C
    # with no wait anywhere (review on #4478, measured by cl-review: three gpu() calls, steps 2 and 3 at 90 C 0 s).
    # Only the child below is told the wait is done -- a command prefix, not an export.
    if [ "${HW_GATE_COOLED:-0}" != 1 ]; then cool; fi
    if [ -n "$BOX_HOLD" ]; then
      hold_for "${HW_GATE_STEP_EST_S:-600}"; rc=$?; budget=$HOLD_BUDGET
      if [ $rc = 4 ]; then
        result gpu-token SKIP "$BOX_HOLD_WAIT_S" "box-hold: the GPU lock did not come round in ${BOX_HOLD_WAIT_S}s (box-hold printed the holder above)"
        exit 2
      fi
      [ $rc = 0 ] || { result gpu-token SKIP 0 "box-hold could not take a ticket (rc $rc)"; exit 2; }
      ticket=("$GPU_STEP_REAP" "$budget")
    fi
    s0=$(date +%s)
    # who used the host CPU in the second before this step (engine#4452 attempt 5: 3094 s ops kill, unnameable neighbour)
    cpu_before_step
    # HW_GATE_COOLED=1 for THIS child only (the wait is done); the parent keeps no flag, so its next gpu() waits again
    # HW_GATE_SELF: the --cool child's $$ is the child, not the gate -- cool()'s foreign-user tree has to be rooted at
    # the GATE pid or an own server that outlived an earlier step (a sibling of this child) reads as foreign (#4476
    # review, 17:00Z).
    export HW_GATE_SELF=$$
    # the idle HRX0 companion for EVERY device step (ops included -- see keepalive_up): started before the step and
    # watching its pid, so it ends with the step and cannot outlive the ticket
    local step_tag
    step_tag=$(printf '%s' "${1:-step}" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-40)
    HW_GATE_COOLED=1 "${ticket[@]}" "$0" --cool --mem "${GPU_MODEL:--}" "$ROOT/scripts/mem-guard.sh" --term "$MEM_FLOOR" "$THERMAL" "$@" &
    local step_pid=$!
    keepalive_up "$step_pid" "$step_tag"
    wait "$step_pid"; rc=$?
    keepalive_down
    [ $(( $(date +%s) - s0 )) -gt "$HELD_MAX_STEP" ] && HELD_MAX_STEP=$(( $(date +%s) - s0 ))
    # 76: the memory pre-check said no, and the step holds nothing. The gate still holds the GPU token, though,
    # and the jobs whose memory it is waiting for may be queued behind that token: so the token is given back
    # for the wait and taken again before the next try (review of engine#1936). Under the gpu-hold wrapper the
    # ticket is the wrapper's and cannot be given back from here; release_token is then a no-op.
    [ $rc = 76 ] && [ $tries -lt "${HW_GATE_MEM_RETRIES:-10}" ] || break
    tries=$((tries + 1))
    release_token
    hold_release   # the held ticket too: the memory those jobs need may be behind it
    sleep "${HW_GATE_MEM_RETRY_SLEEP:-60}"
    if ! take_token; then
      result gpu-token SKIP "$TOKEN_WAIT" "$TOKEN held by another job for ${TOKEN_WAIT}s: $(cat "$TOKEN" 2> /dev/null)"
      exit 2
    fi
  done
  [ $rc = 76 ] && { note "::error::memory pre-check refused the step ${tries} times"; infra=1; }
  t1=$(date +%s)
  # wall time split for the summary: waiting (heat, memory) vs running the step
  if [ -f "$HW_GATE_STAMP" ]; then
    LAST_HOLD=$(( t1 - $(cat "$HW_GATE_STAMP") )); LAST_WAIT=$(( $(cat "$HW_GATE_STAMP") - t0 ))
  else
    LAST_HOLD=0; LAST_WAIT=$(( t1 - t0 ))
  fi
  printf '%s\t%s\t%s\n' "$*" "$LAST_WAIT" "$LAST_HOLD" | cut -c1-400 >> "$OUT/timing.tsv"
  after=$(ring_timeouts)
  if [ "$after" -gt "$before" ]; then
    note "::warning::new amdgpu ring timeout(s) in the kernel log during: $*"
  fi
  local fa; fa=$(gpu_faults)
  if [ "$fa" -gt "${GPU_FAULTS_SEEN:-0}" ]; then
    note "::error::$((fa - ${GPU_FAULTS_SEEN:-0})) new GPU page fault line(s) in the kernel log during: $* (engine#3626)"
    GPU_FAULTS_SEEN=$fa
  fi
  return $rc
}

while IFS= read -r _l; do [ -n "$_l" ] && note "$_l"; done <<< "$(gate_base_lines "$ROOT")"
note "hw-gate $MODE at $(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null): llama.cpp $(git -C "$ROOT" ls-tree HEAD third_party/llama.cpp | awk '{print substr($3,1,12)}'), hrx-system $(git -C "$ROOT" ls-tree HEAD third_party/hrx-system | awk '{print substr($3,1,12)}'); logs $OUT"

# ---- build ---------------------------------------------------------------------------------
if [ -z "$BIN" ]; then
  src=$ROOT/third_party/llama.cpp
  # one persistent build tree per source path, per add-on choice AND per pinned pair, so the runner's checkout
  # rebuilds incrementally. The key used to be the path alone, which the runner keeps across a pin bump: the
  # previous pin's tree was reused and `build` reported PASS 5 s with nothing recompiled (BACKLOG 12-14 gufo,
  # #4452's red gate). The pins are read the way the note above reads them; no git (both empty) keeps a stable
  # key instead of failing the build.
  llama_pin=$(git -C "$ROOT" ls-tree HEAD third_party/llama.cpp 2>/dev/null | awk '{print $3}')
  hrx_pin=$(git -C "$ROOT" ls-tree HEAD third_party/hrx-system 2>/dev/null | awk '{print $3}')
  key=$(printf '%s|private=%s|llama=%s|hrx=%s' "$src" "$PRIVATE" "$llama_pin" "$hrx_pin" | sha1sum | cut -c1-10)
  build=$STORE/build-$key
  BIN=$build/bin
  if has build; then
    # relative paths in ccache's hash: a checkout elsewhere (another worktree) reuses the objects
    export CCACHE_BASEDIR=$ROOT
    for s in llama.cpp hrx-system; do
      [ -f "$ROOT/third_party/$s/CMakeLists.txt" ] || { note "::error::third_party/$s is not checked out"; exit 2; }
    done
    t0=$(date +%s)
    # the private HIP kernels, as cmake/hrx.cmake (ONEBIT_GPU_PRIVATE) and scripts/weekly.sh build
    # them: the gpu-kernels add-on at the pinned commit, through llama.cpp's GGML_HRX_HIP_ADDON_DIR.
    # A llama.cpp pin and a gpu-kernels pin that do not compile together fail the gate here (the
    # 2026-10-20 break: the add-on used HipSetRowsArgs, which the pinned llama.cpp did not have).
    addon_args=() addon_pin=none targets=(llama-server test-backend-ops llama-perplexity)
    if [ "$PRIVATE" = 1 ]; then
      addon_pin=$(sed -n 's/^sha=//p' "$ROOT/config/gpu-kernels.config" | tail -n 1)
      if ! addon=$("$ROOT/scripts/fetch-private.sh" "$ROOT/config/gpu-kernels.config" "$STORE/gpu-kernels" 2> "$OUT/private.log"); then
        note "::error::cannot fetch the private gpu-kernels add-on at ${addon_pin:0:12} (gh login with read access on this box?): $(tail -n 1 "$OUT/private.log")"
        note "  (HW_GATE_PRIVATE=0 gates the public plumbing only)"
        exit 2
      fi
      grep -q GGML_HRX_HIP_ADDON_DIR "$src/ggml/src/ggml-hrx/hip/ggml-hrx-hip.cmake" 2>/dev/null ||
        { note "::error::third_party/llama.cpp has no GGML_HRX_HIP_ADDON_DIR hook (needs the HIP plumbing)"; exit 2; }
      addon_args=(-DGGML_HRX_HIP_ADDON_DIR="$addon")
      # the add-on's own check (the ops phase runs it)
      targets+=(ggml-hrx-fa-decode-bench)
      note "private HIP kernels: gpu-kernels ${addon_pin:0:12} (addons/hip-hrx)"
      # engine#2406 put "audit the add-on's f16 narrowing on a pin bump" on the f16 ratchet's green line and
      # nothing ran it: the ratchet walks *.loom only, and this is the one flow that already has the tree (CI has
      # no checkout, so its row always takes the 77 path). Auditing here is the "on a pin bump" moment, and
      # --expect-sha makes it refuse a tree that is not the pin it just fetched rather than reporting clean.
      # --dir is the gpu-kernels CHECKOUT, not "$addon": fetch-private.sh echoes "$dest/$path", i.e. .../addons/hip-hrx,
      # which is the -DGGML_HRX_HIP_ADDON_DIR argument. The audit walks <dir>/addons/hip-hrx/kernels, so handing it
      # $addon made it look for .../addons/hip-hrx/addons/hip-hrx/kernels, refuse ("cannot tell, and that is not a
      # pass"), and this block turns that refusal into a failed gate -- on every run, with a message blaming the
      # kernels. engine#2439's own CHANGES called for the audit; the path is what makes it fire at all.
      if ! python3 "$ROOT/tools/ci/hip_f16_audit.py" --dir "$STORE/gpu-kernels" --expect-sha "$addon_pin" > "$OUT/hip-f16-audit.txt" 2>&1; then
        note "::error::the gpu-kernels add-on at ${addon_pin:0:12} fails the f16 audit (see hip-f16-audit.txt)"
        sed -n '1,6p' "$OUT/hip-f16-audit.txt" | sed 's/^/  /'
        exit 2
      fi
      note "add-on f16 audit: $(grep -c . "$OUT/hip-f16-audit.txt") line(s), no f16 accumulator"
    fi
    # configure once per add-on pin (a new pin can add kernel files the old configure never saw);
    # otherwise ninja re-runs cmake itself when a CMakeLists.txt changes
    [ "$(cat "$build/.gpu-kernels-pin" 2>/dev/null)" = "$addon_pin" ] || rm -f "$build/CMakeCache.txt"
    # TheRock's SDK keeps the gfx device library (the amdgcn bitcode) in its pip tree, not under
    # <root>/lib, since the 2026-10-31 rebuild; without it every HIP step dies with "cannot find ROCm
    # device library" (this is what failed #772's gate). Read it from the toolchain, and hand it to
    # the kernel-corpus compile too: ggml-hrx-hip.cmake runs its own amdclang++ that does not inherit
    # CMAKE_C/CXX_FLAGS, and its find_program would otherwise take /opt/rocm-therock/bin before
    # $ROCM_PATH. The same pair cmake/hrx.cmake passes (engine#713). A toolchain with no such
    # directory keeps hipcc's default, exactly as before.
    device_lib=""
    for d in "$TOOLCHAIN" $TOOLCHAIN/lib/python3*/site-packages/_rocm_sdk_core; do
      [ -d "$d/lib/llvm/amdgcn/bitcode" ] && { device_lib=$d/lib/llvm/amdgcn/bitcode; break; }
    done
    hip_flags="-O3"
    [ -n "$device_lib" ] && hip_flags="-O3 --rocm-device-lib-path=$device_lib"
    export HIP_DEVICE_LIB_PATH=${HIP_DEVICE_LIB_PATH:-$device_lib}
    # a changed flag set must not be read from an existing cache
    [ "$(cat "$build/.hip-flags" 2>/dev/null)" = "$hip_flags" ] || rm -f "$build/CMakeCache.txt"
    # No embedded Web UI (engine#2865). Every phase drives kernel entry points or llama-server over
    # HTTP, so the UI is not a gate input, but the prebuilt dist comes from the moving "latest" tag of
    # the ggml-org/llama-ui bucket and its SvelteKit layout bundles workbox into sw.js, which the fork's
    # ui_validate_assets (llama.cpp scripts/ui-assets.cmake) rejects - the configure died six times with
    # "missing required asset(s): workbox[hash].js" before any device phase. Emit an empty table instead:
    # no prebuilt fetch, no npm build.
    ui_flags="-DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF"
    [ "$(cat "$build/.ui-flags" 2>/dev/null)" = "$ui_flags" ] || rm -f "$build/CMakeCache.txt"
    # engine#2868: record what the tree held BEFORE the removals below, so a UI failure in the log names
    # the tree and the copy to clean. ui-assets.cmake checks ${UI_SOURCE_DIR}/dist (the checkout) before
    # ${DIST_DIR} (the build tree) and validates whichever exists even with the UI switched off.
    dist_state() { [ -e "$1/index.html" ] && echo "present($(find "$1" -type f | wc -l) files)" || echo absent; }
    ui_report="hw-gate: src=$src build=$build ui-checkout-dist=$(dist_state "$src/tools/ui/dist") ui-build-dist=$(dist_state "$build/tools/ui/dist") ui-stamp=$(cat "$build/tools/ui/.ui-stamp" 2>/dev/null || echo none) ui-cache=$(grep -m1 '^LLAMA_USE_PREBUILT_UI:' "$build/CMakeCache.txt" 2>/dev/null || echo none)"
    # engine#2868: log it on every run, not only when the validation fails -- a cache-hit build
    # (build PASS 2s) proves nothing about which dist the configure read, and that is the question.
    echo "$ui_report" >> "$OUT/build.log"
    # A tree that provisioned a dist earlier still embeds and validates it (ui-assets.cmake emit_files only
    # skips the check when the directory holds nothing), so the downloaded copy goes with the cache.
    rm -rf "$build/tools/ui/dist"
    rm -f "$build/tools/ui/dist.tar.gz" "$build/tools/ui/dist.tar.gz.sha256" "$build/tools/ui/.ui-stamp"
    # scripts/ui-assets.cmake:524 checks the SOURCE tree first -- if ${UI_SOURCE_DIR}/dist/index.html
    # exists it embeds and validates that copy, and ${UI_SOURCE_DIR} is the checkout, not the build dir.
    # A checkout that once provisioned a dist therefore still dies on "missing required asset(s)" no
    # matter what the build dir holds.
    rm -rf "$src/tools/ui/dist"
    # the same configuration as cmake/hrx.cmake (llama_hrx), plus the two test tools
    : > "$OUT/build.log"
    echo "$ui_report" >> "$OUT/build.log"
    built=1 guarded=0
    # Memory (engine#1504). On 2026-11-08 this job was handed to a just-restarted runner on a box with 0 swap
    # free and both runners were OOM-killed 76 s later; the compile was the one step here with no memory check.
    # So: no compile below BUILD_MEM_FLOOR GB MemAvailable (wait BUILD_MEM_WAIT min, then exit 2 with the
    # reading), and the compile runs under mem-guard --term, which ends the whole thermal-run scope below
    # MEM_FLOOR GB. A guard stop is not heat: the loop below does not resume it.
    if ! "$ROOT/scripts/mem-wait.sh" "$BUILD_MEM_FLOOR" "$BUILD_MEM_WAIT" >> "$OUT/build.log" 2>&1; then
      result build SKIP $(( $(date +%s) - t0 )) "not started (could not run): $(tail -n 1 "$OUT/build.log")"
      exit 2
    fi
    # thermal-run kills a build at 93 C (the box is shared); ninja resumes where it stopped
    for attempt in 1 2 3 4 5 6; do
      cool
      { [ -f "$build/CMakeCache.txt" ] || { "$THERMAL" cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_C_COMPILER="$TOOLCHAIN/bin/amdclang" -DCMAKE_CXX_COMPILER="$TOOLCHAIN/bin/amdclang++" \
          -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
          -DHRX_SOURCE_DIR="$ROOT/third_party/hrx-system" "${addon_args[@]}" \
          -DGGML_HRX=ON -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_NATIVE=ON -DGGML_CPU=ON \
          -DGGML_HRX_HIP_COMPILER="$TOOLCHAIN/bin/amdclang++" "-DGGML_HRX_HIP_FLAGS=$hip_flags" \
          -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF $ui_flags >> "$OUT/build.log" 2>&1 &&
          echo "$addon_pin" > "$build/.gpu-kernels-pin" && echo "$hip_flags" > "$build/.hip-flags" &&
          echo "$ui_flags" > "$build/.ui-flags"; }; } &&
      "$ROOT/scripts/mem-guard.sh" --term "$MEM_FLOOR" "$THERMAL" cmake --build "$build" -j "$JOBS" --target "${targets[@]}" >> "$OUT/build.log" 2>&1 && { built=0; break; }
      grep -q "^GUARD:" <(tail -n 40 "$OUT/build.log") && { guarded=1; break; }   # out of memory, not heat
      grep -q "error:" <(tail -n 40 "$OUT/build.log") && break   # a compile error, not heat
      note "build stopped (attempt $attempt, Tctl $(tctl) C); resuming"
    done
    # (grep -c, not grep -q: under pipefail grep's early exit would fail nm's side of the pipe)
    if [ $built = 0 ] && [ "$PRIVATE" = 1 ] &&
       [ "$(nm -D --defined-only "$BIN/libggml-hrx.so" 2>/dev/null | grep -c ggml_hrx_hip_addon_register)" = 0 ]; then
      note "::error::the build passed but libggml-hrx.so does not export ggml_hrx_hip_addon_register: the private kernels are not in it"
      built=1
    fi
    # engine#2935: this build goes to cmake directly, not through cmake/hrx.cmake, so the step llama_hrx ends with
    # does not run here. Same check, same place: after the build, before any phase takes a device. It reads the code
    # objects, the embedded table and the library, and lets the library run its own registration check, so a tree
    # whose embedded kernels are not the ones the add-on names fails as `build` instead of as the first model load.
    # The tool's answers are three, and only two of them fail the row: 1 is a mismatch and 2 is "cannot tell" (an
    # artefact is missing or unreadable, the tool itself included), and neither is a tree to hand to a device. 77 is
    # "this build directory holds no HRX tree at all" -- nothing was embedded, so there is nothing to mismatch; it is
    # noted, not failed. The first version of this block failed on any non-zero status and turned that answer into a
    # failed build row (hw_gate_mem, whose stub build makes bin/ and nothing else).
    if [ $built = 0 ]; then
      embedded_rc=0
      python3 "$ROOT/tools/ci/hrx_embedded_objects_check.py" --tree "$build" --registration > "$OUT/embedded-objects.txt" 2>&1 || embedded_rc=$?
      case $embedded_rc in
        0) ;;
        77) note "embedded code objects: not applicable, $build holds no HRX tree (embedded-objects.txt)" ;;
        1) note "::error::the build passed but its embedded HIP code objects do not match the kernels it names (see embedded-objects.txt)"
           sed -n '1,6p' "$OUT/embedded-objects.txt" | sed 's/^/  /'
           built=1 ;;
        *) note "::error::the build passed but its embedded HIP code objects could not be checked (rc $embedded_rc, see embedded-objects.txt)"
           sed -n '1,6p' "$OUT/embedded-objects.txt" | sed 's/^/  /'
           built=1 ;;
      esac
    fi
    # engine#3023: nothing in CI links an NPU target, so two pin moves shipped trees whose NPU tests could not link
    # (`undefined reference to npu_rt_api::ext::bo::bo(...)`, engine#3003) and every hosted job stayed green. The runtime
    # is private, so the only place this can be checked is a box that can fetch it -- here. On a runtime pin CHANGE only:
    # the check is a configure plus two objects, and a box that passes it once will pass it again for the same pin (the
    # same cache idiom as .gpu-kernels-pin above, and the pin-bump gate the issue asks for rather than a per-run cost).
    if [ $built = 0 ] && [ "$PRIVATE" = 1 ]; then
      npu_pin=$(sed -n 's/^sha=//p' "$ROOT/config/npu-runtime.config" | tail -n 1)
      if [ -n "$npu_pin" ] && [ "$(cat "$build/.npu-runtime-pin" 2>/dev/null)" != "$npu_pin" ]; then
        if ! npurt=$("$ROOT/scripts/fetch-private.sh" "$ROOT/config/npu-runtime.config" "$STORE/npu-runtime" 2> "$OUT/npu-private.log"); then
          note "::error::cannot fetch the private NPU runtime at ${npu_pin:0:12} (gh login with read access on this box?): $(tail -n 1 "$OUT/npu-private.log")"
          built=1
        else
          note "private NPU runtime: npu-kernels ${npu_pin:0:12}; linking the NPU test targets against it"
          # engine#3079: `-S "$ROOT"`, NOT `$src`. `src` is third_party/llama.cpp (set above for the HRX UI/build
          # path), so configuring it read llama.cpp's CMakeLists -- which has no npu_rt_shim_test -- and ninja answered
          # "unknown target", which this block then reported as "the runtime does not link". The check never ran: every
          # PR with a `build` phase got a permanent false red, it merged red on a pin bump, and each attempt spent a
          # gpu-hold wait configuring the wrong tree.
          # A cache configured against the submodule cannot be re-homed: CMake refuses a -S that differs from the one
          # that generated the cache in that directory, so a box that ran the old gate keeps its poisoned cache forever.
          # Hence a directory of its own (cl-hrxnan's finding on #3079).
          npu_build="${build}-npu-engine"
          { "$THERMAL" cmake -S "$ROOT" -B "$npu_build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
              -DONEBIT_NPU=ON -DONEBIT_NPU_RUNTIME=own -DONEBIT_NPU_RT_DIR="$npurt"; } > "$OUT/npu-link.log" 2>&1
          npu_rc=$?
          # The graph check comes first, and it is the one that catches a wrong `-S` even when the configure succeeds
          # (the shape of this bug): a configured tree with no `npu_rt_shim_test` is this script pointing at another
          # source, not a runtime failure. Then configure-vs-link, because "could not configure" (#3029's own class) and
          # "does not link" produce different diagnosis and used to share a sentence.
          if ! grep -q "npu_rt_shim_test" "$npu_build/build.ninja" 2>/dev/null; then
            # No graph at all is also this branch, and the two causes are worth separating: a configure that FAILED gets
            # its own sentence below, because "the runtime is broken" and "the gate could not configure the engine" are
            # different findings -- folding them together is exactly what #3079 was about.
            if [ $npu_rc -ne 0 ]; then
              note "::error::the NPU link gate could not configure the engine against the runtime at ${npu_pin:0:12}: see npu-link.log"
              grep -E "CMake Error" -A3 "$OUT/npu-link.log" | head -n 6 | sed 's/^/  /'
            else
              note "::error::the NPU link gate did not run: the tree configured from $ROOT has no npu_rt_shim_test target, so this script is pointing at the wrong source -- a defect in the gate, not in the runtime: see npu-link.log"
            fi
            built=1
          else
            "$THERMAL" cmake --build "$npu_build" -j "$JOBS" --target npu_rt_shim_test npu_dmabuf_import_test >> "$OUT/npu-link.log" 2>&1
            if [ $? -ne 0 ]; then
              if grep -qE "CMake Error" "$OUT/npu-link.log"; then
                note "::error::the NPU link gate could not configure the engine against the runtime at ${npu_pin:0:12}: see npu-link.log"
                grep -E "CMake Error" -A3 "$OUT/npu-link.log" | head -n 6 | sed 's/^/  /'
              else
                note "::error::the NPU runtime at ${npu_pin:0:12} does not link the engine's NPU targets (npu_rt_shim_test, npu_dmabuf_import_test): see npu-link.log"
                grep -E "undefined reference|error:" "$OUT/npu-link.log" | head -n 4 | sed 's/^/  /'
              fi
              built=1
            else
              echo "$npu_pin" > "$build/.npu-runtime-pin"
              note "NPU link gate: npu_rt_shim_test and npu_dmabuf_import_test link against ${npu_pin:0:12}"
            fi
          fi
        fi
      elif [ -n "$npu_pin" ]; then
        note "NPU link gate: runtime ${npu_pin:0:12} unchanged since the last pass, not relinked"
      fi
    fi
    if [ $built = 0 ]; then
      BUILT=1
      result build PASS $(( $(date +%s) - t0 )) "$build"
    else
      if [ $guarded = 1 ]; then
        result build SKIP $(( $(date +%s) - t0 )) "stopped by the memory guard (could not run): $(grep "^GUARD:" "$OUT/build.log" | tail -n 1); re-run once memory frees (engine#1504)"
        exit 2
      fi
      result build FAIL $(( $(date +%s) - t0 )) "see $OUT/build.log"
      # the compiler's error lines only, not its source excerpts: the job log is public and the
      # add-on's sources are not
      # a truncated diagnostic must not decide the exit code: under pipefail the killed grep would make
      # this 141 instead of the exit 2 below
      grep -E '(error|Error)[: ]' "$OUT/build.log" | grep -v -E '^ *[0-9]+ \|' | head -n 20 || true
      exit 2
    fi
  fi
fi
# the llama.cpp binaries, for the HRX phases (an npu-only run needs none of them)
if has build || has ops || has kat || has kld || has needle || has placement; then
  for b in llama-server test-backend-ops llama-perplexity; do
    [ -x "$BIN/$b" ] || { note "::error::$BIN/$b missing"; exit 2; }
  done
fi

# ---- the GPU token, before the first GPU step (gpu() would take it too, but its output is a step log)
if has ops || has kat || has needle || has kld || has placement; then
  # A foreign HRX0 user first: it is invisible to the ticket (see foreign_hrx0), and discovering it as `rc 124` an
  # hour later is how a contended box gets read as a bad pin (BACKLOG 12-14). warn (default) names it and proceeds;
  # fail exits 2 (INCOMPLETE), which is the gate's own code for "this box cannot be judged".
  if [ "${HW_GATE_FOREIGN_HRX:-warn}" != off ]; then
    foreign_hrx0_preflight || exit 2
  fi
  if ! take_token; then
    result gpu-token SKIP "$TOKEN_WAIT" "$TOKEN held by another job for ${TOKEN_WAIT}s: $(cat "$TOKEN" 2> /dev/null)"
    exit 2
  fi
fi

# ---- ops row verdict -----------------------------------------------------------------------------------------
# Decide one test-backend-ops log for the ops row. Sets ops_st (PASS/FAIL/SKIP), ops_detail, ops_infra=1 when the run
# tested nothing (engine#2522), ops_passed (the "N/M tests passed" line) and ops_retry (the failing cases, when every
# failing case is one KNOWN-ISSUES.md lists as intermittent - engine#370 - for the caller to re-run).
#
# A function rather than inline branches so tools/ci/hw_gate_ops_row_check.py can drive the shipped text with
# synthetic logs. The branch order is the contract:
#   1. a clean run is a pass;
#   2. the memory pre-check refusing the job is a fail;
#   3. a run that executed no case is an infra SKIP (engine#2522) - before branch 5, so an empty run can never be
#      mistaken for an op that was declined;
#   4. a failed case outranks a skipped op: PASS is reachable only when no case failed. (#4057 review: the known-gap
#      branch went first and returned PASS without looking at the failing case that was sitting in the same log.)
#   5. an op that ran no case (fork #587) is a named known gap, or a fail when it is not one.
ops_verdict() {
  local log=$1 rc=$2 fails skipped unknown_skips listed _sk
  ops_st=FAIL ops_detail="" ops_infra=0 ops_passed="" ops_retry=""
  fails=$(grep -E '^ +[A-Z_]+\(.*FAIL' "$log" | sed -E 's/^ +//; s/\): .*/)/' | sort -u)
  ops_passed=$(grep -oE '[0-9]+/[0-9]+ tests passed' "$log" | tail -n 1)
  # fork #587: an op the caller asked for that ran no case on the backend is reported (and exits 1) instead of
  # being counted in "backends passed". This report is the only place that distinguishes it from a clean run.
  skipped=$(grep -E '^ +[A-Za-z0-9_]+ on [^:]+: ' "$log" | sed -E 's/^ +//; s/: .*$//' | sort -u)

  if [ "$rc" = 0 ] && grep -q "Backend HRX0: OK" "$log"; then
    ops_st=PASS ops_detail="${ops_passed} ($OPS; step ${LAST_HOLD}s)"
  elif [ "$rc" = 76 ]; then
    ops_st=FAIL ops_detail="could not run: the memory pre-check refused it (rc 76)"
  elif [ -z "$fails" ] && grep -q "refusing to report a pass" "$log"; then
    # The pin's zero-cases guard (tests/test-backend-ops.cpp, fork engine#657): a run that executed no case exits 1
    # and says "error: no test case ran (check -b/-o/-p and --test-file): refusing to report a pass". That is a
    # *filter* problem, not a kernel result, and it must never read as a pass: report SKIP with the selection that
    # produced it, plus infra=1, because nothing was tested (engine#2522's rule).
    ops_st=SKIP ops_infra=1
    ops_detail="no case matched -b HRX0 -o \"$OPS\": the zero-cases guard refused to report a pass (fork engine#657) - fix the filter or the build"
  elif [ -n "$fails" ]; then
    # A failed case outranks a skipped one: the skip does not explain the failure away, so both are printed.
    ops_detail="${ops_passed:-rc=$rc}: $(printf '%s' "$fails" | head -n 3 | tr '\n' ' ')"
    if [ -n "$skipped" ]; then
      listed=$(printf '%s' "$skipped" | tr '\n' ';')
      ops_detail="$ops_detail (also ran no case: $(printf '%s' "${listed%;}" | sed 's/;/; /g'))"
    fi
    # every failing case is one KNOWN-ISSUES.md lists as intermittent (engine#370): the caller re-runs those
    if [ "$(printf '%s\n' "$fails" | grep -v -F "$FLAKY_CASES" | grep -c . || true)" = 0 ]; then
      ops_retry=$fails
    fi
  elif [ -n "$skipped" ]; then
    # A requested op ran no case on at least one run of this row. Either the case selection voided it (filter,
    # renamed op) or the backend declines it - neither used to be visible. An op named in OPS_DECLINED_KNOWN is a
    # known gap (engine#4053) and stays a PASS that says so; anything else fails the row, because the gate must not
    # claim coverage it did not get (the same rule as engine#2522's infra SKIPs).
    unknown_skips=""
    while IFS= read -r _sk; do
      [ -n "$_sk" ] || continue
      printf '%s\n' "$OPS_DECLINED_KNOWN" | grep -qxF "$_sk" || unknown_skips="$unknown_skips$_sk; "
    done <<< "$skipped"
    listed=$(printf '%s' "$skipped" | tr '\n' ';')
    listed=$(printf '%s' "${listed%;}" | sed 's/;/; /g')
    if [ -z "$unknown_skips" ]; then
      ops_st=PASS
      ops_detail="${ops_passed:-no case count} ($OPS; ran no case as a known gap, engine#4053: $listed)"
    else
      ops_st=FAIL
      ops_detail="${ops_passed:-rc=$rc}: requested op(s) ran no case (fork #587): ${unknown_skips%; }"
    fi
  else
    ops_detail="${ops_passed:-rc=$rc}"
  fi
}

# The ops row's state across the step groups (engine#4452 review, BACKLOG 168): the WORST group decides -
# FAIL > SKIP > PASS - not the first or the last one in the list. Both positional rules lose a failure:
#   `[ "$g_st" = PASS ] || st=$g_st`  -> FAIL then SKIP = SKIP   (the shipped bug, BACKLOG 168)
#   first non-PASS wins               -> SKIP then FAIL = SKIP   (my first cut, 7dede40c)
# and a SKIP is not a harmless one: `ops_verdict` sets ops_infra=1 on it, so the gate's exit path reports
# `exit 2` + "an input was absent, nothing was tested" about a group that had in fact failed. A real failure
# outranks "could not tell", and "could not tell" still outranks a pass (a skipped group cannot go green).
ops_group_state() {   # <state so far> <this group's state> -> the worse of the two
  local ra rb
  case "$1" in FAIL) ra=2 ;; SKIP) ra=1 ;; *) ra=0 ;; esac
  case "$2" in FAIL) rb=2 ;; SKIP) rb=1 ;; *) rb=0 ;; esac
  if [ "$rb" -gt "$ra" ]; then printf '%s' "$2"; else printf '%s' "$1"; fi
}

# ---- ops -----------------------------------------------------------------------------------
# engine#4452: the suites run as SEPARATE steps, one ticket each. A single `test-backend-ops -o "$OPS"` measured
# ~2254 s on a quiet box and was killed at 2648 s under contention, because a step runs under `timeout` for the time
# left on its 45-minute box-hold ticket (box-hold's CI cap, and a single ticket cannot be lengthened). The groups are
# independent suites, so splitting them costs one extra acquisition and makes the phase's worst case the largest
# group instead of the sum. `-j` workers are still for the CPU reference; each group is one step with its own log.
if has ops; then
  t0=$(date +%s); st=PASS detail="" ops_groups=0
  # Group iteration is pure string surgery, NOT `while read` from a heredoc: a `gpu` step consumes stdin (box-hold and
  # test-backend-ops both read it), which would eat the loop's own input and hang the phase (measured: the
  # hw_gate_gpu_faults fixture timed out at 90 s with the heredoc form).
  ops_rest=$OPS_GROUPS
  while [ -n "$ops_rest" ]; do
    grp=${ops_rest%%;*}
    case "$ops_rest" in *";"*) ops_rest=${ops_rest#*;} ;; *) ops_rest="" ;; esac
    [ -n "$grp" ] || continue
    ops_groups=$((ops_groups + 1)); log=$OUT/ops-$ops_groups.log
    gpu "$BIN/test-backend-ops" test -b HRX0 -o "$grp" -j "$JOBS" > "$log" 2>&1
    rc=$?
    sed -i 's/\x1b\[[0-9;]*m//g' "$log"   # test-backend-ops colours OK / FAIL
    # fork #587: an op the caller asked for that ran no case on the backend is reported (and exits 1) instead of
    # being counted in "backends passed"; ops_verdict parses exactly that report, so it is what decides PASS/FAIL.
    ops_verdict "$log" "$rc"
    g_st=$ops_st; g_detail=$ops_detail
    [ "$ops_infra" = 1 ] && infra=1
    if [ -n "$ops_retry" ]; then
      # KNOWN-ISSUES.md engine#370: re-run only the intermittent case(s), three times
      note "ops: only the known-intermittent case failed in this group; running it alone three times"
      ok=1
      while read -r c; do
        [ -n "$c" ] || continue
        for _ in 1 2 3; do
          op=${c%%(*}; params=${c#*(}; params=${params%)}
          re=$(python3 -c 'import re,sys; print("^" + re.escape(sys.argv[1]) + "$")' "$params")
          gpu "$BIN/test-backend-ops" test -b HRX0 -o "$op" -p "$re" > "$log.retry" 2>&1 || ok=0
          sed -i 's/\x1b\[[0-9;]*m//g' "$log.retry"
          grep -q "Backend HRX0: OK" "$log.retry" || ok=0
        done
      done <<< "$ops_retry"
      if [ $ok = 1 ]; then
        g_st=PASS g_detail="${ops_passed}; the known intermittent case (engine#370) failed once and passed 3/3 alone"
      fi
    fi
    st=$(ops_group_state "$st" "$g_st")
    detail="${detail:+$detail; }$grp: $g_detail"
  done
  result ops $st $(( $(date +%s) - t0 )) "$detail"
  # The q8_0 KV decode kernel (fa_decode_q8_d128) against its double-precision reference, with V f16
  # (-ctk q8_0 alone, v_f16 = 1) and V q8_0, on Qwen3-0.6B's heads (16 query, 8 KV) and a 4:1 GQA,
  # at KV lengths with one partial chunk and with several. test-backend-ops has no FLASH_ATTN_EXT
  # case with K and V of different types (gpu-kernels #11 read V dims 0..31 only, fixed in #13).
  # (binaries given with --bin may predate the tool: then it is skipped, not failed)
  if { [ "$PRIVATE" = 1 ] && [ "$BUILT" = 1 ]; } || [ -x "$BIN/ggml-hrx-fa-decode-bench" ]; then
    t0=$(date +%s); log=$OUT/ops-fa-decode-q8.log
    if [ ! -x "$BIN/ggml-hrx-fa-decode-bench" ]; then
      result fa-decode-q8 FAIL 0 "$BIN/ggml-hrx-fa-decode-bench missing (the private add-on builds it)"
    else
      gpu bash -c '
        bench=$1; rc=0
        for vq8 in 0 1; do
          for shape in "16 8 1031" "16 8 4103" "32 8 2048"; do
            echo "== FA_BENCH_KQ8=1 FA_BENCH_VQ8=$vq8 Hq Hkv n_kv = $shape"
            FA_BENCH_CO=fa_decode_q8 FA_BENCH_KQ8=1 FA_BENCH_VQ8=$vq8 "$bench" $shape 64 20 7 1 fa_decode_q8_d128 || rc=1
          done
        done
        exit $rc' fa-decode-q8 "$BIN/ggml-hrx-fa-decode-bench" > "$log" 2>&1
      rc=$?
      runs=$(grep -c '^== ' "$log" || true) pass=$(grep -c '^PASS$' "$log" || true)
      if [ $rc = 0 ] && [ "$runs" = 6 ] && [ "$pass" = 6 ]; then
        result fa-decode-q8 PASS $(( $(date +%s) - t0 )) "6/6 (K q8_0 x V f16 and q8_0; Hq/Hkv 16/8 and 32/8; n_kv 1031, 2048, 4103)"
      elif [ $rc = 76 ]; then
        result fa-decode-q8 FAIL $(( $(date +%s) - t0 )) "could not run: the memory pre-check refused it (rc 76)"
      else
        result fa-decode-q8 FAIL $(( $(date +%s) - t0 )) "${pass}/6 passed (rc $rc): $(awk '/NMSE/ {l = $0} /^FAIL/ {print (l != "" ? l : $0); l = ""}' "$log" | head -n 2 | tr '\n' ' ' | cut -c1-240)"
      fi
    fi
  fi
fi

# ---- kat + needle + KLD + placement: one step per model ------------------------------------
# `placement` must be in this guard. It was not, so `--phases build,placement` (and `placement` alone) entered nothing,
# produced no row, and the gate reported PASS over a run that never asked the question (2026-11-15, dispatch 43700775742:
# "PHASES: build,placement" then a summary table with `build` and nothing else, `## HRX hardware gate: PASS`).
if has kat || has needle || has kld || has placement; then
  [ -f "$TEXT" ] || { has kld && { result kld SKIP 0 "text missing (input absent): $TEXT"; infra=1; }; }
  while IFS='|' read -r name file repeat donee srvargs; do
    want_model "$name" || continue
    model=$MODELS/$file base=$STORE/kld/$name.kld
    if [ ! -f "$model" ]; then result "model $name" SKIP 0 "model missing (input absent): $model"; infra=1; continue; fi
    dokat=0; has kat && dokat=1
    needle=0; [ "$donee" = 1 ] && has needle && needle=1
    dokld=0; has kld && [ -f "$TEXT" ] && [ -z "$srvargs" ] && dokld=1
    doplace=0; has placement && doplace=1
    if [ $dokld = 1 ] && [ "$MODE" = check ] &&
       ! python3 "$ROOT/tools/hw_gate_manifest.py" verify "$GOLDEN/manifest.json" "$name" "$base" "$model" "$TEXT" > "$OUT/kld-$name.verify" 2>&1; then
      result "kld $name" FAIL 0 "$(tail -n 1 "$OUT/kld-$name.verify")"; infra=1; dokld=0
    fi
    [ $dokat = 0 ] && [ $needle = 0 ] && [ $dokld = 0 ] && [ $doplace = 0 ] && continue
    t0=$(date +%s)
    rec=(); [ "$MODE" = record ] && rec=(--record)
    GPU_MODEL=$model gpu "$0" --bin "$BIN" "${rec[@]}" --serve-step "$name" "$model" "$repeat" "$OUT" "$needle" "$dokat" "$dokld" "$base" "$doplace" "$srvargs"
    rc=$?
    secs=$(( $(date +%s) - t0 )) held=$LAST_HOLD
    if [ $rc = 76 ]; then result "model $name" FAIL "$secs" "could not run: the memory pre-check refused it (rc 76)"; continue; fi
    if [ $rc = 3 ] || [ $rc -ge 16 ]; then
      # A gate that deletes its own evidence turns an environmental flake into an unfalsifiable bug
      # (engine#2500: the failing row's log was gone before anyone could read it, and every hypothesis
      # was unverifiable). Keep a copy outside the run dir, which CI cleans, and name the path in the
      # failure line so a reader does not have to guess. The name is unique per failure (keep_failed_log).
      kept=$(keep_failed_log "$OUT/server-$name.log" "$name")
      [ -n "$kept" ] && echo "hw-gate: kept the failing server log at $kept" >&2
      # engine#2500 ask 2: at failure time, record what the box ACTUALLY looked like -- the pre-check
      # records the predicted need, which is the number that was satisfiable. A load that dies in the
      # allocator shows up here as GTT near the ceiling, and that is attributable in one line.
      gtt=$(awk '{printf "%.1f", $1/1073741824}' /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | head -1)
      avail=$(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo 2>/dev/null)
      box="GTT now ${gtt:-?} GiB, MemAvailable ${avail:-?} GiB"
      result "model $name" FAIL "$secs" "server failed (rc $rc): $(tail -n 3 "$OUT/server-$name.log" 2>/dev/null | tr '\n' ' ' | cut -c1-200) [$box] [log: ${kept:-$OUT/server-$name.log}]"
      continue
    fi
    if [ $dokat = 1 ]; then
      st=PASS; [ $((rc & 1)) = 1 ] && st=FAIL
      [ "$MODE" = record ] && st=REC
      nw=$(grep -c '~ WARN' "$OUT/kat-$name.txt" || true)
      result "kat $name" $st "$held" "$(grep -cE '^(ok|warn|FAIL) ' "$OUT/kat-$name.txt") cases, ${nw} warnings; $(grep -E '^ *- ' "$OUT/kat-$name.txt" | head -n 3 | sed -E 's/^ *- //' | tr '\n' ';' | cut -c1-240)"
      # engine#4452: a prime answer that differs from the repeats is the known HRX state-dependent nondeterminism
      # (BACKLOG), not a failure and not hidden: its own named row, status KNOWN, so the table shows it until the
      # fork fixes it.
      nk=$(grep -c '^known ' "$OUT/kat-$name.txt" || true)
      krow=$(kat_known_row "$name" "$nk")
      if [ -n "$krow" ]; then
        IFS=$'\t' read -r kst kdt <<< "$krow"
        [ "$kst" = KNOWN ] && kdt="$kdt: $(grep -E '^known ' "$OUT/kat-$name.txt" | head -n 3 | sed -E 's/^known //' | tr '\n' ';' | cut -c1-200)"
        result "kat-first-request-nondet $name" "$kst" 0 "$kdt"
      fi
    fi
    if [ $needle = 1 ]; then
      st=PASS; [ $((rc & 4)) = 4 ] && st=FAIL
      result "needle $name" $st - "$(tail -n 1 "$OUT/needle-$name.txt")"
    fi
    if [ $doplace = 1 ]; then
      # engine #390's report, read the way serve reads it: any graph with a node off HRX fails
      verdict=$(python3 "$ROOT/tools/hw_gate_manifest.py" placement "$OUT/server-$name.log")
      prc=$?
      st=PASS; [ $prc != 0 ] && st=FAIL
      result "placement $name" $st - "$verdict"
    fi
    if [ $dokld = 1 ]; then
      if [ "$MODE" = record ]; then
        if [ $((rc & 8)) = 0 ]; then
          python3 "$ROOT/tools/hw_gate_manifest.py" set "$GOLDEN/manifest.json" "$name" "$base" "$model" "$TEXT"
          result "kld $name" REC - "$(sha256sum "$base" | cut -c1-16) $(du -h "$base" | cut -f1)"
        else
          result "kld $name" FAIL - "record failed: $(tail -n 2 "$OUT/kld-$name.log" | tr '\n' ' ' | cut -c1-200)"
        fi
      else
        verdict=$(python3 "$ROOT/tools/hw_gate_manifest.py" judge "$GOLDEN/manifest.json" "$name" "$OUT/kld-$name.log")
        vrc=$?
        [ $((rc & 8)) = 8 ] && { verdict="llama-perplexity failed: $(tail -n 2 "$OUT/kld-$name.log" | tr '\n' ' ' | cut -c1-200)"; vrc=1; }
        st=PASS; [ $vrc != 0 ] && st=FAIL
        # engine#2643/#2676: judge exit 2 is INCOMPLETE -- the golden's base cannot be placed against the tested pin
        # in this clone (third_party/llama.cpp is shallow by .gitmodules), so the numbers were not judged. That is
        # "could not run", the engine#2522 rule: a SKIP row plus infra=1, never a FAIL row for a clone depth.
        [ $vrc = 2 ] && { st=SKIP; infra=1; }
        result "kld $name" $st - "$verdict"
      fi
    fi
    if [ $dokat = 1 ] || [ $needle = 1 ] || [ $doplace = 1 ]; then
      # engine#4094: this row is decided by the run's own log, not by the tools' exit codes. A graph that failed to
      # prepare every kernel produced 0 tokens and still exited 0, so a reader of rc alone saw a clean run.
      if line=$(fatal_line_in_log "$OUT/server-$name.log"); then
        result "log $name" FAIL - "compute failure in the server log: $(printf '%s' "$line" | cut -c1-200)"
      else
        result "log $name" PASS - "no compute failure in the server log"
      fi
      # engine#4185: and the row must not record a number for a run that went slow inside itself. The row asks its own
      # question twice (the same prompt, back to back, at the end of the loop); these two samples are the comparison.
      drift=$(repeat_pair_in_log "$OUT/server-$name.log"); drift_rc=$?
      # The verdict is drift_row_verdict's, not this loop's (engine#4185 review): the mapping is the row's whole claim,
      # so it lives in one function with an arm, and an exit code the function does not name can only ever be a SKIP.
      IFS=$(printf '\t') read -r drift_st drift_why <<EOF
$(drift_row_verdict "$drift_rc" "$drift")
EOF
      result "drift $name" "$drift_st" - "$drift_why"
    fi
  done <<< "$MODEL_TABLE"
fi

# ---- npu (the NPU engine on Strix Halo; neutral, auto-skips without an NPU) ----------------
# The checks themselves live in a private checker ($HW_GATE_NPU_CHECK): the NPU runtime and
# the add-on is closed source, so this phase only runs it, reads its neutral result lines and
# applies the speed floor. It prints: oracle/greedy64/prefill/reproducible <PASS|FAIL> and
# tok_s <float>. oracle is dense Qwen3-0.6B decode vs an fp64 reference (token for token over a
# prompt + teacher-forced steps), greedy64 the 64-position build, prefill the prompt prefill,
# reproducible that repeated runs match byte for byte. Set HW_GATE_NPU_CHECK to the private
# checker (it reads its own settings from the environment) and
# HW_GATE_NPU_FLOOR to the tok/s floor (default 30). The NPU shares the box: this runs under the fleet's NPU
# claim (npu-hold: ~/NPU-QUEUE + ~/NPU-TOKEN), with ~/npu.lock as the inner guard, so it cannot overlap
# another lane's NPU dispatch or the owner's serve - see the note at NPU_HOLD. HW_GATE_NPU_HOLD=0 uses only
# ~/npu.lock (a caller that already holds ~/NPU-TOKEN is detected and does the same), and is NOT wrapped in
# thermal-run (its freeze can abort an NPU dispatch); cool() gates the start instead.
if has npu; then
  t0=$(date +%s)
  if [ ! -e /dev/accel/accel0 ]; then
    result npu SKIP 0 "no NPU (/dev/accel/accel0) on this host"
  elif [ -z "${HW_GATE_NPU_CHECK:-}" ]; then
    result npu SKIP 0 "no NPU check configured (HW_GATE_NPU_CHECK); the checker and kernels are private"
  else
    cool
    log=$OUT/npu.log
    hold_args=()
    if [ "${HW_GATE_NPU_HOLD:-1}" != 0 ] && [ -n "$NPU_HOLD" ] && ! token_held_by_ancestor "$NPU_TOKEN"; then
        hold_args=("$NPU_HOLD" -l hw-gate-npu -t "${HW_GATE_NPU_HOLD_MINUTES:-20}" -w "$LOCK_WAIT" --)
    elif [ -n "$BOX_HOLD" ]; then
        hold_release   # box-hold takes both locks: a GPU ticket still held by this gate would block its own NPU ticket
        hold_args=(box_ticket npu hw-gate-npu "${HW_GATE_NPU_HOLD_MINUTES:-20}")
    fi
    "${hold_args[@]}" flock -w "$LOCK_WAIT" -E 75 "$LOCK" sh -c "$HW_GATE_NPU_CHECK" > "$log" 2>&1
    rc=$?
    floor=${HW_GATE_NPU_FLOOR:-30}
    get() { sed -n "s/^$1 //p" "$log" | tail -n 1; }
    oracle=$(get oracle); greedy=$(get greedy64); prefill=$(get prefill); repro=$(get reproducible); tps=$(get tok_s)
    st=PASS
    for v in "$oracle" "$greedy" "$prefill" "$repro"; do [ "$v" = PASS ] || st=FAIL; done
    [ "$rc" = 75 ] && { st=FAIL; infra=1; }
    slow=""
    # no number is a failure, not a skipped floor (the first on-device run printed an empty tok_s)
    if ! [[ "$tps" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then st=FAIL; slow=" (no tok/s reported: the speed floor cannot be checked)"
    elif awk -v t="$tps" -v f="$floor" 'BEGIN{exit !(t+0 < f+0)}'; then st=FAIL; slow=" (below the ${floor} tok/s floor)"; fi
    result npu $st $(( $(date +%s) - t0 )) "oracle=${oracle:-?} greedy64=${greedy:-?} prefill=${prefill:-?} reproducible=${repro:-?}${tps:+ tok/s=$tps}$slow"
  fi
fi

# ---- npuserve (the shipped binary's `serve --device npu`: on the fast route, at speed, with an answer) ----
# The npu phase above checks the engine through a private checker and never starts `1bit serve`, so it cannot see a
# shipped binary whose serve quietly takes the slow per-op route: that serve still answers, at about 2 tok/s where the
# fast route gives 80 to 100 (engine#2102, #2106). tools/npu_serve_smoke.py asserts the route's own log line, the decode
# floor, the first token and a non-empty answer. Set HW_GATE_NPU_SERVE_BIN to the 1bit under test and
# HW_GATE_NPU_SERVE_MODEL to the small model directory. The three numbers that decide the rate assertion are all
# passed from here, so none of them is a default in another file: HW_GATE_NPU_SERVE_FLOOR (tok/s, default 30),
# HW_GATE_NPU_SERVE_MAX_TOKENS (answer length, default 96) and HW_GATE_NPU_SERVE_REPLIES (requests, default 5; the
# rate is their median). The floor is 30 and not the demo's 60 because this box is shared: single replies of the
# release candidate on the fast route have been measured from 48.8 to 101 tok/s under load, and the slow route is
# 1.9, so 30 is 15 times above the failure it guards against and below every fast reply seen. The route assertion
# does not depend on load at all. It runs under the same NPU claim as the npu phase and, like it, is not in the
# default phases; when it is named, a FAIL fails the gate like any other phase.
if has npuserve; then
  t0=$(date +%s)
  smoke=$(cd "$(dirname "$0")/.." && pwd)/tools/npu_serve_smoke.py
  if [ ! -e "${HW_GATE_NPU_DEV:-/dev/accel/accel0}" ]; then
    result npuserve SKIP 0 "no NPU (/dev/accel/accel0) on this host"
  elif [ -z "${HW_GATE_NPU_SERVE_BIN:-}" ] || [ -z "${HW_GATE_NPU_SERVE_MODEL:-}" ]; then
    result npuserve SKIP 0 "no serve under test configured (HW_GATE_NPU_SERVE_BIN and HW_GATE_NPU_SERVE_MODEL)"
  else
    cool
    log=$OUT/npuserve.log
    hold_args=()
    if [ "${HW_GATE_NPU_HOLD:-1}" != 0 ] && [ -n "$NPU_HOLD" ] && ! token_held_by_ancestor "$NPU_TOKEN"; then
        hold_args=("$NPU_HOLD" -l hw-gate-npuserve -t "${HW_GATE_NPU_HOLD_MINUTES:-20}" -w "$LOCK_WAIT" --)
    elif [ -n "$BOX_HOLD" ]; then
        hold_release   # box-hold takes both locks: a GPU ticket still held by this gate would block its own NPU ticket
        hold_args=(box_ticket npu hw-gate-npuserve "${HW_GATE_NPU_HOLD_MINUTES:-20}")
    fi
    "${hold_args[@]}" flock -w "$LOCK_WAIT" -E 75 "$LOCK" python3 "$smoke" --bin "$HW_GATE_NPU_SERVE_BIN" \
        --model "$HW_GATE_NPU_SERVE_MODEL" --out "$OUT/npuserve" --floor "${HW_GATE_NPU_SERVE_FLOOR:-30}" \
        --max-tokens "${HW_GATE_NPU_SERVE_MAX_TOKENS:-96}" --replies "${HW_GATE_NPU_SERVE_REPLIES:-5}" \
        ${HW_GATE_NPU_SERVE_PORT:+--port "$HW_GATE_NPU_SERVE_PORT"} > "$log" 2>&1
    rc=$?
    st=FAIL
    # the tool's own verdict line AND its exit status: a pass needs both, so a truncated log cannot pass
    [ "$rc" = 0 ] && grep -q '^RESULT: PASS$' "$log" && st=PASS
    [ "$rc" = 75 ] && infra=1
    detail=$(grep -E '^(route|rate|first-token|content|serve) ' "$log" | sed -E 's/ +/ /g' | tr '\n' ';' | sed 's/;$//; s/;/; /g')
    result npuserve $st $(( $(date +%s) - t0 )) "${detail:-no assertion lines in the log (exit $rc)}"
  fi
fi

# ---- summary ---------------------------------------------------------------------------------
total=$(( $(date +%s) - START ))
# A REQUESTED PHASE THAT PRODUCED NO ROW IS A FAILURE, not a pass. `--phases placement` entered no model loop until the
# guard above was fixed, and the gate reported `## HRX hardware gate: PASS` over a run that never asked the question
# (dispatch 43700775742). Whatever the next such slip is, it must not be able to read as green: every phase named on the
# command line has to appear as a row (PASS, FAIL, SKIP, or a `model …` row), or the gate says so by name.
for _ph in $(printf '%s' "$PHASES" | tr ',' ' '); do
  case "$_ph" in ''|*' '*) continue ;; esac
  # The per-model phases report their missing/throttled models as a `model <name>` row, so that row satisfies the
  # request for any of them; only a phase that produced NO row at all is a slip.
  # `placement` has its OWN row kind, so a `model …` row must not satisfy a request for it: with the prefix rule
  # below covering all four phases, `--phases placement` was satisfied by any model row and a run with no placement
  # row at all still read as green -- the same defect one level in (review at 9dd6077). The per-model phases DO
  # report their missing/throttled models as `model <name>` rows, so only those three accept that alternative.
  # A phase is the ROW'S FIRST FIELD, not a prefix of it: `npu` is a prefix of `npuserve`, so `^npu` read an
  # `npuserve` row as proof that `npu` had run (review of engine#2523, measured on a results file holding only
  # `build` and `npuserve`). Rows are `name<TAB>status...`, so `[[:space:]]` is what makes it a field match.
  case "$_ph" in
    kat|kld|needle) _phre="^(${_ph}|model)[[:space:]]" ;;
    *)              _phre="^${_ph}[[:space:]]" ;;
  esac
  grep -qE "$_phre" "$RESULTS" 2>/dev/null ||
    printf '%s\tFAIL\t0\trequested but produced no result row: --phases %s ran nothing for it\n' "$_ph" "$_ph" >> "$RESULTS"
done
# the kernel log over the whole run (engine#3626): any GPU page fault fails the gate
if kernel_log > /dev/null; then
  _kl=$(klog_counted); _klall=$(klog_since)
  _pf=$(printf '%s\n' "$_kl" | grep -c "$GPU_FAULT_RE")
  _out=$(( $(printf '%s\n' "$_klall" | grep -c "$GPU_FAULT_RE") - _pf ))
  _outnote=""; [ "$_out" -gt 0 ] && _outnote="; $_out more outside this gate's box-hold tickets (other jobs held the GPU), not counted"
  # the process amdgpu names on the line after the first fault ("Process <comm> pid <n> thread ...")
  _proc=$(printf '%s\n' "$_kl" | grep -A3 -m1 "$GPU_FAULT_RE" | grep -m1 -oE "Process [^ ]+ pid [0-9]+")
  _mes=$(printf '%s\n' "$_kl" | grep -c "MES failed to respond")
  _rst=$(printf '%s\n' "$_kl" | grep -c "GPU reset begin")
  if [ "$_pf" != 0 ]; then
    result kernel-gpu-faults FAIL 0 "$_pf GPU page fault line(s), $_mes MES timeout(s), $_rst GPU reset(s) in the kernel log during the run${_proc:+ ($_proc)}; first: $(printf '%s\n' "$_kl" | grep -m1 "$GPU_FAULT_RE" | cut -c1-160)$_outnote"
  else
    result kernel-gpu-faults PASS 0 "no GPU page fault in the kernel log during the run ($_mes MES timeout(s), $_rst GPU reset(s))$_outnote"
  fi
else
  result kernel-gpu-faults SKIP 0 "the kernel log could not be read (dmesg, sudo -n dmesg, journalctl -k): GPU page faults were not checked"
  infra=1
fi
nfail=$(awk -F'\t' '$2 == "FAIL"' "$RESULTS" | wc -l)
rings=$(ring_timeouts)
{
  # A run that could not test an input is NOT a pass. `infra=1` marks that (an absent model, absent text, a refused
  # memory pre-check); before this, the flag was only consulted inside `if [ "$nfail" != 0 ]`, so once an absent input
  # became a SKIP row (engine#2522) a run with nothing to test reported `## HRX hardware gate: PASS` and exited 0.
  _verdict=PASS
  [ "$nfail" != 0 ] && _verdict="FAIL ($nfail)"
  [ "$infra" = 1 ] && [ "$_verdict" = PASS ] && _verdict="INCOMPLETE (an input was absent: nothing was tested)"
  echo "## HRX hardware gate: $_verdict"
  echo
  echo "Commit \`$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null)\`, llama.cpp \`$(git -C "$ROOT" ls-tree HEAD third_party/llama.cpp | awk '{print substr($3,1,12)}')\`, hrx-system \`$(git -C "$ROOT" ls-tree HEAD third_party/hrx-system | awk '{print substr($3,1,12)}')\`, binaries \`$BIN\`, ${total}s, Tctl at end $(tctl) C, amdgpu ring timeouts during the run: $rings."
  echo
  echo "| check | result | secs | detail |"
  echo "|---|---|---|---|"
  awk -F'\t' '{ gsub(/\|/, "\\|", $4); printf "| %s | %s | %s | %s |\n", $1, $2, $3, $4 }' "$RESULTS"
  if [ -s "$OUT/timing.tsv" ]; then
    echo
    echo "GPU steps: $(awk -F'\t' '{w+=$2; h+=$3} END {printf "%d s waiting (heat, memory), %d s running the step, longest step %d s", w, h, m}' m="$(cut -f3 "$OUT/timing.tsv" | sort -n | tail -n 1)" "$OUT/timing.tsv")."
  fi
} > "$OUT/summary.md"
[ -n "${GITHUB_STEP_SUMMARY:-}" ] && cat "$OUT/summary.md" >> "$GITHUB_STEP_SUMMARY"
cat "$OUT/summary.md"
[ "$infra" = 1 ] && exit 2      # not green: an input was absent, so the gate did not test what it was asked to
[ "$nfail" != 0 ] && exit 1
exit 0
