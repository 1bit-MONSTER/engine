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
# engine#4094: the gate must not record a run whose log shows a compute failure, whatever the tools' exit codes said.
#
# The case: a prefill graph whose kernels all failed to prepare produced
#     failed to prepare command 101 kind=Kernel kernel_id=... bindings=2
#     ggml_backend_sched_graph_compute_async failed with error -1
#     process_ubatch: failed to compute graph, compute status: -1
#     [ Prompt: 0.0 t/s | Generation: 0.0 t/s ]
# and the process still exited 0, so anything reading only rc and the timing columns saw a clean run.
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

scan() { bash "$gate" --scan-log "$1"; }   # prints the offending line, exits 1 when the log is fatal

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

# ---- the #4094 lines, each on its own ----------------------------------------------------------------
printf '%s\n' 'ggml_hrx dispatch: common.mul_mat_id.f32_f32_wmma (single)' \
              'Compute error. off = 0, n_batch = 2048, ret = -3' \
              '[ Prompt: 0.0 t/s | Generation: 0.0 t/s ]' > "$tmp/compute-error.log"
check "Compute error" 1 "$tmp/compute-error.log"

printf '%s\n' 'graph_compute: failed to prepare command 101 kind=Kernel kernel_id=8062 bindings=2' \
              'graph_compute: (and 67 more reasons)' > "$tmp/prepare.log"
check "failed to prepare command" 1 "$tmp/prepare.log"

printf '%s\n' 'ggml_backend_sched_graph_compute_async failed with error -1' > "$tmp/async.log"
check "graph_compute_async failed" 1 "$tmp/async.log"

printf '%s\n' 'process_ubatch: failed to compute graph, compute status: -1' > "$tmp/ubatch.log"
check "failed to compute graph" 1 "$tmp/ubatch.log"

# ---- and it names the line it found, so the failure is attributable without opening the log -------------
out=$(scan "$tmp/compute-error.log")
case "$out" in
    *"Compute error. off = 0, n_batch = 2048, ret = -3"*) echo "ok: the offending line is named" ;;
    *) echo "FAIL: expected the scan to print the offending line, got '${out:0:160}'" >&2; fail=1 ;;
esac

# ---- a truncating word match must not fire: "no compute error" is not a compute error -------------------
printf '%s\n' 'llama_perf: no Compute error was seen in 450 tokens' > "$tmp/negation.log"
check "a clean sentence mentioning the phrase in passing is left alone" 0 "$tmp/negation.log"

if [ "$fail" != 0 ]; then
    echo "hw-gate fatal-log guard: FAILED" >&2
    exit 1
fi
echo "hw-gate fatal-log guard: all cases passed"
exit 0
