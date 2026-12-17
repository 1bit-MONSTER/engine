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
# tests/hw_gate_known_nondet_test.sh -- the fresh-vs-repeat allowance (KAT_KNOWN_FRESH_NONDET,
# "zaya1-8b:varied-1620w", engine#4452) is GONE: hw-gate.sh passes no --known-fresh-nondet to kat and
# prints no `kat-first-request-nondet` row, so a prime that differs from its repeats is a pair FAIL again.
# The allowance went with the fix (gpu-kernels #3, pinned by engine#4598).
set -u
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
script="$root/scripts/hw-gate.sh"
fails=0
chk() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3: want '$1', got '$2'"; fails=$((fails + 1)); fi; }

chk 0 "$(grep -c 'KAT_KNOWN_FRESH_NONDET' "$script")" "the allowance table is gone from hw-gate.sh"
chk 0 "$(grep -c 'kat_known_cases\|kat_known_row' "$script")" "the known-nondet helpers are gone"
chk 0 "$(grep -c -- '--known-fresh-nondet' "$script")" "hw-gate.sh passes no --known-fresh-nondet to kat"
chk 0 "$(grep -c 'kat-first-request-nondet' "$script")" "the named kat-first-request-nondet row is gone"
chk 2 "$(grep -c -- '--repeat "\$repeat" --prime' "$script")" "both kat calls still pass --prime"

if [ "$fails" != 0 ]; then echo "hw_gate_known_nondet: $fails failure(s)"; exit 1; fi
echo "hw_gate_known_nondet: ok"
