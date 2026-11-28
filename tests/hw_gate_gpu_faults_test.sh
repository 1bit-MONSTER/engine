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
# tests/hw_gate_gpu_faults_test.sh -- engine#3626's gate guard: a GPU page fault during the run fails the gate.
#   1. a "[gfxhub] page fault" line logged during the run -> a kernel-gpu-faults FAIL row (with the MES / reset counts)
#      and a FAIL verdict
#   2. the same lines logged BEFORE the run (boot clock earlier than the gate's start) are not counted -> PASS row
#   3. no readable kernel log -> a SKIP row, and the run is not green
# No GPU, no model: the zero-cases fixture (a fake --bin, HW_GATE_TOKEN=none) plus HW_GATE_KLOG, a file standing in for
# the kernel log ("[<seconds since boot>] <message>", as dmesg prints it).
set -u
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
fail=0
scratch=$(mktemp -d "${TMPDIR:-$HOME/.cache}/hwgate-pf.XXXXXX") || exit 1
trap 'rm -rf "$scratch"' EXIT
mkdir -p "$scratch/bin"
for b in llama-server test-backend-ops llama-perplexity; do
    printf '#!/bin/bash\nif [ "$(basename "$0")" = test-backend-ops ]; then echo "error: no test case ran (check -b/-o/-p and --test-file): refusing to report a pass"; exit 1; fi\nexit 0\n' > "$scratch/bin/$b"
    chmod +x "$scratch/bin/$b"
done
printf '#!/bin/sh\nexec "$@"\n' > "$scratch/thermal.sh"; chmod +x "$scratch/thermal.sh"
printf 'MemTotal: 67108864 kB\nMemAvailable: 50331648 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n' > "$scratch/meminfo"
gate() {   # <run dir> <klog>
    mkdir -p "$scratch/$1"
    env HW_GATE_MODELS="$scratch" HW_GATE_TOKEN=none HW_GATE_PRIVATE=0 HW_GATE_COOL_C=1000 \
        HW_GATE_MEM_FLOOR=1 HW_GATE_MEM_RETRIES=0 HW_GATE_THERMAL="$scratch/thermal.sh" \
        HW_GATE_CODER_URL=http://127.0.0.1:9 HW_GATE_LOCK="$scratch/npu.lock" MEM_GUARD_MEMINFO="$scratch/meminfo" \
        HW_GATE_KLOG="$2" HW_GATE_STORE="$scratch/$1/store" HW_GATE_OUT="$scratch/$1/out" GITHUB_STEP_SUMMARY= \
        timeout 90 "$root/scripts/hw-gate.sh" --phases ops --bin "$scratch/bin" > "$scratch/$1/stdout" 2>&1
    echo $?
}
late=99999999.000000   # after any gate start (boot clock)
cat > "$scratch/klog-fault" <<K
[    1.000000] amdgpu 0000:c5:00.0: [gfxhub] page fault (src_id:0 ring:24 vmid:8 pasid:65) - before the run, ignored
[$late] amdgpu 0000:c5:00.0: [gfxhub] page fault (src_id:0 ring:24 vmid:8 pasid:65)
[$late] amdgpu 0000:c5:00.0: [gfxhub] page fault (src_id:0 ring:24 vmid:8 pasid:65)
[$late] amdgpu 0000:c5:00.0: amdgpu: MES failed to respond to msg=REMOVE_QUEUE
[$late] amdgpu 0000:c5:00.0: amdgpu: GPU reset begin! Source: 3
K
printf '[    1.000000] amdgpu 0000:c5:00.0: [gfxhub] page fault (src_id:0 ring:24 vmid:8 pasid:65)\n[%s] amdgpu: ok\n' "$late" > "$scratch/klog-before"

# 1. a fault during the run
rc=$(gate f "$scratch/klog-fault"); out=$scratch/f/stdout
grep -qE '\| kernel-gpu-faults \| FAIL \| .*2 GPU page fault line\(s\), 1 MES timeout\(s\), 1 GPU reset\(s\)' "$out" \
  && echo "ok   a page fault during the run: kernel-gpu-faults FAIL (2 faults, 1 MES timeout, 1 reset)" || { echo "FAIL: no kernel-gpu-faults FAIL row"; fail=1; }
grep -q '## HRX hardware gate: FAIL' "$out" && [ "$rc" != 0 ] && echo "ok     ... the verdict is FAIL (rc $rc)" || { echo "FAIL: verdict not FAIL (rc $rc)"; fail=1; }

# 2. faults before the run only
rc=$(gate b "$scratch/klog-before"); out=$scratch/b/stdout
grep -q '| kernel-gpu-faults | PASS |' "$out" && echo "ok   faults logged before the run are not counted: PASS row" || { echo "FAIL: faults before the run were counted"; fail=1; }

# 3. unreadable kernel log
rc=$(gate u "$scratch/no-such-klog"); out=$scratch/u/stdout
grep -q '| kernel-gpu-faults | SKIP |' "$out" && ! grep -q '## HRX hardware gate: PASS' "$out" \
  && echo "ok   no readable kernel log: SKIP row, and the run is not green" || { echo "FAIL: unreadable kernel log"; fail=1; }

if [ "$fail" != 0 ]; then for d in f b u; do echo "--- $d:"; tail -15 "$scratch/$d/stdout" 2> /dev/null; done; fi
[ "$fail" = 0 ] && echo "hw_gate_gpu_faults: PASS" || echo "hw_gate_gpu_faults: FAIL"
[ "$fail" = 0 ]
