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
# tests/cuda_smoke_test.sh -- the CPU-side contract of scripts/cuda-smoke.sh (route 4, engine#3883 P4).
# No NVIDIA hardware here: this pins what CAN be checked without a card -- the script parses, every arm the
# rented 5090 hour needs is named, a host with no NVIDIA device fails arm 1b BY NAME and refuses the
# build/route arms with exit 1 (not a silent pass), --help / a missing --engine / a non-engine dir exit 2,
# arm 5b asks the printed plan's device and not only the `-> cuda` line (#4601), arm 6a keeps the
# Q6_K-or-above gate (the BPW sweet spot), and cuda-compile.yml still builds the fork CUDA module on a CPU
# runner with its arch pinned and checks the clean no-device load.
set -u
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
script="$root/scripts/cuda-smoke.sh"
wf="$root/.github/workflows/cuda-compile.yml"
fails=0
chk() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3: want '$1', got '$2'"; fails=$((fails + 1)); fi; }

[ -f "$script" ] || { echo "FAIL no $script"; exit 1; }
bash -n "$script" || { echo "FAIL $script does not parse"; exit 1; }

# the arms a rented NVIDIA box needs are all named
for a in "arm 1a:" "arm 1b:" "arm 1c:" "arm 1d:" "arm 1e:" "arm 2:" "arm 3a:" "arm 3b:" "arm 3c:" "arm 4:" \
         "arm 5a:" "arm 5b:" "arm 6a:" "arm 6b:" "arm 6c:" "arm 6d:"; do
    grep -q "\"$a" "$script" && ok=1 || ok=0
    chk 1 "$ok" "the script has $a"
done

# Exercise the placement and exact-text gates using real KAT reports and mock responses.
python3 -B "$root/tests/cuda_smoke_proof_test.py" || exit 1
grep -qF 'python3 tools/cuda_smoke_proof.py' "$script" && ok=1 || ok=0
chk 1 "$ok" "arm 6d checks the serving child and paired reports"
grep -qF -- '--no-logprobs' "$script" && ok=1 || ok=0
chk 1 "$ok" "arm 6 compares text on both endpoints"
chk 2 "$(grep -cF -- '--ctx-size "$kat_ctx"' "$script")" "both endpoints request the same KAT context"

# --help prints the usage and exits 2
out=$(bash "$script" --help 2>&1); rc=$?
chk 2 "$rc" "--help exits 2"
case "$out" in *"usage: scripts/cuda-smoke.sh --engine DIR"*) ok=1 ;; *) ok=0 ;; esac
chk 1 "$ok" "--help prints the usage"

# no --engine is a usage error, not a silent nothing
out=$(bash "$script" 2>&1); rc=$?
chk 2 "$rc" "no --engine exits 2"
case "$out" in *"--engine is required"*) ok=1 ;; *) ok=0 ;; esac
chk 1 "$ok" "and says --engine is required"

# a directory that is not the engine checkout is refused before any arm runs
out=$(bash "$script" --engine "$(dirname "$script")" 2>&1); rc=$?
chk 2 "$rc" "a dir without CMakeLists.txt exits 2"

# arm 5b's #4601 rule: the plan device is checked, so a `-> cuda` decision with a CPU plan cannot pass
grep -qF '"device":"cuda"' "$script" && ok=1 || ok=0
chk 1 "$ok" "arm 5b requires the printed plan's \"device\":\"cuda\", not only the -> cuda line"
grep -q 'route_device' "$script" && ok=1 || ok=0
chk 1 "$ok" "and its comment names the route_device() bug (#3883 ledger 5.1)"

# arm 6a keeps the Q6_K-or-above gate (BPW sweet spot: sub-4-bit loses >4 % top-1)
grep -q 'Q6_K|Q7_K|Q8_0|Q8_K|BF16|F16|F32' "$script" && ok=1 || ok=0
chk 1 "$ok" "arm 6a keeps the Q6_K-or-above quant gate"
grep -q 'below Q6_K' "$script" && ok=1 || ok=0
chk 1 "$ok" "and fails a lower quant by name"

# on a host with no NVIDIA card the smoke fails arm 1b BY NAME and exits 1 before any build (a host with
# no card can prove nothing about the row and must not pass)
if [ "$(uname -s)" = Linux ] && ! { command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -q .; }; then
    out=$(bash "$script" --engine "$root" 2>&1); rc=$?
    chk 1 "$rc" "with no NVIDIA device it exits 1"
    case "$out" in *"FAIL  arm 1b:"*) ok=1 ;; *) ok=0 ;; esac
    chk 1 "$ok" "arm 1b fails by name with no card"
    case "$out" in *"refusing to run the build and route arms"*) ok=1 ;; *) ok=0 ;; esac
    chk 1 "$ok" "and refuses the build/route arms instead of running them"
    case "$out" in *"ok    arm 1a: Linux"*) ok=1 ;; *) ok=0 ;; esac
    chk 1 "$ok" "arm 1a (Linux) passes before arm 1b fails"
fi

# cuda-compile.yml: CPU runner, the dynamic-backend module build with the arch pinned, the clean no-device load
grep -q 'runs-on: ubuntu-24.04' "$wf" && ok=1 || ok=0
chk 1 "$ok" "cuda-compile.yml runs on the CPU ubuntu-24.04 runner"
grep -q 'DGGML_BACKEND_DL=ON' "$wf" && ok=1 || ok=0
chk 1 "$ok" "and configures GGML_BACKEND_DL=ON (the module, not a link)"
grep -q 'DCMAKE_CUDA_ARCHITECTURES=80' "$wf" && ok=1 || ok=0
chk 1 "$ok" "and pins its compile arch (80; the 5090's 120 is derived by cuda-smoke.sh)"
grep -q 'no CUDA-capable device' "$wf" && ok=1 || ok=0
chk 1 "$ok" "and checks the clean no-device load message"

if [ "$fails" != 0 ]; then echo "cuda_smoke: $fails failure(s)"; exit 1; fi
echo "cuda_smoke: ok"
