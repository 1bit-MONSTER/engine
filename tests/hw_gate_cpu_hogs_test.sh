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
# tests/hw_gate_cpu_hogs_test.sh -- the gate records the top CPU consumers before a GPU step (engine#4452 attempt 5).
#
# The 3094 s `ops` kill and the 2062 s 27B kat of 2026-12-14 left NO trace of what shared the box: no atop/sar/accounting,
# no dmesg for the window, box-hold logging focus and ended but not grants. `cpu_hogs` is the pure filter that turns
# `ps -eo pid,pcpu,comm` into "who is burning the host", and this pins its four decisions.
set -u
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
script="$root/scripts/hw-gate.sh"
fails=0
chk() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3: want '$1', got '$2'"; fails=$((fails + 1)); fi; }

fn=$(awk '/^cpu_hogs\(\) \{/,/^\}/' "$script")
[ -n "$fn" ] || { echo "FAIL cannot extract cpu_hogs from $script" >&2; exit 1; }
eval "$fn"

out=$(printf '2481211 1843.2 llama-server\n2481212 810.5 python3\n2481213 3.1 systemd\n2481214 100.0 sh\n' | cpu_hogs 10)
chk 3 "$(printf '%s\n' "$out" | grep -c .)" "only processes at or over the threshold are listed"
chk 1 "$(printf '%s\n' "$out" | grep -c '^2481211 1843.2 llama-server$')" "a hot llama-server is named with its number"
chk 0 "$(printf '%s\n' "$out" | grep -c '^2481213 ')" "a quiet process is not"
chk "" "$(printf '1 2.0 x\n' | cpu_hogs 10)" "nothing over the threshold -> nothing printed"

# the call is wired in gpu(), before the step runs, with the env knob the test can set
grep -q 'cpu_hogs "${HW_GATE_HOG_MIN_PCPU:-10}"' "$script" && echo "ok   gpu() calls cpu_hogs with HW_GATE_HOG_MIN_PCPU" || { echo "FAIL gpu() does not call cpu_hogs"; fails=$((fails + 1)); }

if [ "$fails" != 0 ]; then echo "hw_gate_cpu_hogs: $fails failure(s)"; exit 1; fi
echo "hw_gate_cpu_hogs: ok"
