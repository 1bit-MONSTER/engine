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
# tests/hw_gate_known_nondet_test.sh -- the known fresh-vs-repeat allowance is SCOPED to the measured pair and
# reported as a named row in every summary: KNOWN while the mismatch is seen, FAIL when it is gone (cl-review
# CHANGES on #4506; engine#4452, BACKLOG line 197).
set -u
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
script="$root/scripts/hw-gate.sh"
fails=0
chk() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3: want '$1', got '$2'"; fails=$((fails + 1)); fi; }

eval "$(sed -n '/^KAT_KNOWN_FRESH_NONDET=/p' "$script")"
cn=$(awk '/^kat_known_cases\(\) \{/,/^\}/' "$script")
rw=$(awk '/^kat_known_row\(\) \{/,/^\}/' "$script")
[ -n "$cn" ] && [ -n "$rw" ] && [ -n "${KAT_KNOWN_FRESH_NONDET:-}" ] || { echo "FAIL cannot extract the known-nondet helpers from $script" >&2; exit 1; }
eval "$cn"; eval "$rw"

chk "varied-1620w" "$(kat_known_cases zaya1-8b)" "the measured pair is the allowance for zaya1-8b"
chk "" "$(kat_known_cases qwen3-0.6b)" "no other model gets an allowance"
chk "" "$(kat_known_cases zaya1-8b-kq8)" "the match is by whole model name (zaya1-8b-kq8 is not zaya1-8b)"

row=$(kat_known_row zaya1-8b 1)
chk "KNOWN" "$(printf '%s' "$row" | cut -f1)" "with the mismatch seen the row is KNOWN"
chk 1 "$(printf '%s' "$row" | cut -f2 | grep -c 'varied-1620w.*BACKLOG line 197')" "and names the case and the BACKLOG line"

row0=$(kat_known_row zaya1-8b 0)
chk "FAIL" "$(printf '%s' "$row0" | cut -f1)" "when the mismatch is gone the row FAILs (so the allowance is dropped with the fix)"
case "$row0" in *"the known mismatch is gone"*) ok=1 ;; *) ok=0 ;; esac
chk 1 "$ok" "and says why: the known mismatch is gone: drop the allowance"
chk "" "$(kat_known_row qwen3-0.6b 0)" "no row for a model with no allowance"

# wiring: the allowance reaches kat only through the table, and the row is decided by kat_known_row
chk 1 "$(grep -c 'knn_args=(--known-fresh-nondet "\$knn")' "$script")" "the allowance is passed to kat from the table"
chk 2 "$(grep -c '\${knn_args\[@\]}' "$script")" "on both kat calls (run and check)"
chk 1 "$(grep -c 'krow=$(kat_known_row "\$name" "\$nk")' "$script")" "the row is decided by kat_known_row"
chk 0 "$(grep -c '\[ "\$nk" != 0 \] && result "kat-first-request-nondet' "$script")" "the old KNOWN-only-when-seen row is gone"

if [ "$fails" != 0 ]; then echo "hw_gate_known_nondet: $fails failure(s)"; exit 1; fi
echo "hw_gate_known_nondet: ok"
