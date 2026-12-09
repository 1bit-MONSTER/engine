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
# engine#4094: the gate must not record a run whose log shows a failed decode, whatever the tools' exit codes said.
#
# The case: a prefill graph whose kernels all failed to prepare produced
#     failed to prepare command 101 kind=Kernel kernel_id=... bindings=2
#     ggml_backend_sched_graph_compute_async failed with error -1
#     process_ubatch: failed to compute graph, compute status: -1
#     [ Prompt: 0.0 t/s | Generation: 0.0 t/s ]
# and the process still exited 0, so anything reading only rc and the timing columns saw a clean run.
#
# COVERAGE. This exercises the predicate through the --scan-log subcommand, i.e. what counts as a fatal line and what
# does not. It does NOT exercise the row wiring that consumes it (scripts/hw-gate.sh, the `log <model>` row inside the
# per-model loop): that needs a served model and the private add-on, so it stays with the device gate. The wiring is
# three lines over the long-established result()/nfail path.
#
# The decode-failure cases below are one shape, four renderings: the server prints every failed decode through a single
# SRV_ERR, and only `ret < -2` says "Compute error." -- the rest are OOM (ret == -2, engine#1618), "Invalid input
# batch." (-1), and "Context size has been exceeded." (1, n_batch == 1). Before the widening, three of the four were
# read as clean.
#
# Drives scripts/hw-gate.sh's --scan-log subcommand on synthetic logs: no device, no model, no ticket, ~0 s.

set -u

here=$(cd "$(dirname "$0")" && pwd)
root=${1:-$(cd "$here/.." && pwd)}
gate=$root/scripts/hw-gate.sh

if [ ! -f "$gate" ]; then
    echo "FAIL: no hw-gate.sh at $gate" >&2
    exit 1
fi

tmp=$(mktemp -d "${TMPDIR:-/tmp}/hw-gate-fatal-log.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

# --scan-log answers 1 for "found something" and 0 for "clean": the inverse of a grep, deliberately, because the caller
# reads it as `if line=$(fatal_line_in_log ...)`.
scan() { bash "$gate" --scan-log "$1"; }

fail=0
check() {  # <name> <expected rc> <log file>
    local name=$1 want=$2 log=$3 got out
    out=$(scan "$log")
    got=$?
    if [ "$got" != "$want" ]; then
        echo "FAIL: $name: expected rc $want, got $got (output: ${out:0:160})" >&2
        fail=1
        return
    fi
    printf 'ok: %s (rc %s)\n' "$name" "$got"
}

# ---- clean logs must pass -------------------------------------------------------------------------------
cat > "$tmp/clean.log" <<'EOF'
llama_model_load: model loaded
slot launch_slot_: id  0 | task 0 | processing task
srv  update_slots: all slots are idle
llama_perf_context_print: prompt eval time =   184.10 ms /  450 tokens
EOF
check "clean log is not fatal" 0 "$tmp/clean.log"

: > "$tmp/empty.log"
check "empty log is not fatal" 0 "$tmp/empty.log"

check "missing log file is not fatal (nothing to read)" 0 "$tmp/does-not-exist.log"

# ---- prepare failures: any kind, not just Kernel ---------------------------------------------------------
printf '%s\n' 'graph_compute: failed to prepare command 101 kind=Kernel kernel_id=8062 bindings=2' \
              'graph_compute: (and 67 more reasons)' > "$tmp/prepare.log"
check "failed to prepare command (kind=Kernel)" 1 "$tmp/prepare.log"

printf '%s\n' 'graph_compute: failed to prepare command 7 kind=Copy kernel_id=42 bindings=2' > "$tmp/prepare-copy.log"
check "failed to prepare command (kind=Copy)" 1 "$tmp/prepare-copy.log"

printf '%s\n' 'graph_compute: failed to prepare command 9 kind=Barrier kernel_id=43 bindings=1' > "$tmp/prepare-barrier.log"
check "failed to prepare command (kind=Barrier)" 1 "$tmp/prepare-barrier.log"

# ---- the graph-level lines ------------------------------------------------------------------------------
printf '%s\n' 'ggml_backend_sched_graph_compute_async failed with error -1' > "$tmp/async.log"
check "graph_compute_async failed" 1 "$tmp/async.log"

printf '%s\n' 'process_ubatch: failed to compute graph, compute status: -1' > "$tmp/ubatch.log"
check "failed to compute graph" 1 "$tmp/ubatch.log"

# ---- every failed decode, whichever message it rendered -------------------------------------------------
# The four renderings of one SRV_ERR line. Only the first was matched before this change.
printf '%s\n' 'ggml_hrx dispatch: common.mul_mat_id.f32_f32_wmma (single)' \
              '2.26.381.273 E srv        decode: Compute error. off = 0, n_batch = 2048, ret = -3' \
              '[ Prompt: 0.0 t/s | Generation: 0.0 t/s ]' > "$tmp/decode-compute.log"
check "decode: Compute error. (ret < -2)" 1 "$tmp/decode-compute.log"

printf '%s\n' '2.10.000.001 E srv        decode: Out of memory: the device could not allocate the memory this step needs. Free the device (another process'"'"'s resident model, a smaller -c/-ngl, or a smaller -ub) and retry. off = 0, n_batch = 512, ret = -2' > "$tmp/decode-oom.log"
check "decode: Out of memory (ret == -2, engine#1618)" 1 "$tmp/decode-oom.log"

printf '%s\n' '2.10.000.002 E srv        decode: Invalid input batch. off = 64, n_batch = 512, ret = -1' > "$tmp/decode-invalid.log"
check "decode: Invalid input batch. (ret == -1)" 1 "$tmp/decode-invalid.log"

printf '%s\n' '2.10.000.003 E srv        decode: Context size has been exceeded. off = 0, n_batch = 1, ret = 1' > "$tmp/decode-ctx.log"
check "decode: Context size has been exceeded. (ret == 1)" 1 "$tmp/decode-ctx.log"

# A ret value nobody has enumerated yet, with a message that matches none of the sentences.
printf '%s\n' '2.10.000.004 E srv        decode: something new went wrong. off = 8, n_batch = 256, ret = -7' > "$tmp/decode-unknown.log"
check "decode: an unmapped ret/message (ret == -7)" 1 "$tmp/decode-unknown.log"

# The same shape, and NOT a failure: the server could not fit the batch in the KV cache, halved n_batch and carried on
# (server-context.cpp, SRV_WRN at :4940, always with ret = 1). A long-context row that fills the cache once must not red
# a run that produced every token -- the same harm the trailing period in "Compute error." prevents.
printf '%s\n' '0.14.002.113 W srv        update_slots: failed to find free space in the KV cache, retrying with smaller batch size, off = 512, n_batch = 256, ret = 1' > "$tmp/kv-retry.log"
check "KV-cache retry (recovered, ret = 1)" 0 "$tmp/kv-retry.log"

# ---- attribution: the scan names the first offending line, with its number ------------------------------
out=$(scan "$tmp/decode-compute.log")
case "$out" in
    *"decode: Compute error. off = 0, n_batch = 2048, ret = -3"*) echo "ok: the offending line is named" ;;
    *) echo "FAIL: expected the scan to print the offending line, got '${out:0:160}'" >&2; fail=1 ;;
esac

# Several failures in one log: the first is the one reported, because that is the one that started it.
printf '%s\n' 'line one is fine' \
              'graph_compute: failed to prepare command 3 kind=Kernel kernel_id=1 bindings=2' \
              '2.26.381.273 E srv        decode: Compute error. off = 0, n_batch = 2048, ret = -3' > "$tmp/multi.log"
out=$(scan "$tmp/multi.log")
case "$out" in
    2:*"failed to prepare command 3"*) echo "ok: with several failures the first line (and its number) is reported" ;;
    *) echo "FAIL: expected line 2 to be reported first, got '${out:0:160}'" >&2; fail=1 ;;
esac

# ---- and it must not fire on prose ----------------------------------------------------------------------
printf '%s\n' 'llama_perf: no Compute error was seen in 450 tokens' > "$tmp/negation.log"
check "a clean sentence mentioning the phrase in passing is left alone" 0 "$tmp/negation.log"

if [ "$fail" != 0 ]; then
    echo "hw-gate fatal-log guard: FAILED" >&2
    exit 1
fi
echo "hw-gate fatal-log guard: all cases passed"
exit 0
