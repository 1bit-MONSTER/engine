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
# engine#4185: the gate must not record a number for a row that went 100x slow inside itself.
#
# The case, measured on strixhalo twice (2026-12-10): one process, one placement, `graphs reused` unchanged, prompt
# processing at 433.42 tok/s and then 4.83. The #4113 pin bump was held for a day on a "100x regression" that was this.
#
# The comparison is the SAME PROMPT twice, because that is the only one tok/s supports. Measured on a quiet box, five
# repetitions of one prompt spread 1.1-2.6 % and two processes 1.5 %, so the default 2x threshold is ~30x the honest
# spread. Four statistics over mixed samples were tried first and each failed on the archived logs -- flagged healthy
# rows (8/45, 17/45) or missed this case (1.42x, 0/45) -- which is why the predicate compares a same-size pair and
# refuses to judge anything else.
#
# COVERAGE. This drives scripts/hw-gate.sh's --scan-repeat subcommand on synthetic logs. It does NOT exercise the row
# wiring (two identical requests at the end of the per-model loop and the `drift <model>` row): that needs a served
# model, so it stays with the device gate, as tests/hw_gate_fatal_log_test.sh says of its own row.
set -u

here=$(cd "$(dirname "$0")" && pwd)
gate=$here/../scripts/hw-gate.sh
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hw-gate-drift.XXXXXX") || exit 1
trap 'rm -rf "$tmp"' EXIT
fails=0
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1"; fails=$((fails + 1)); }
scan() { bash "$gate" --scan-repeat "$1"; }

# one prompt evaluation, as llama-server prints it
ev() { # <task> <tokens> <tok/s>
    printf '0.01.519.813 I slot print_timing: id  0 | task %s | prompt eval time =     311.41 ms / %s tokens (   12.98 ms per token, %s tokens per second)\n' "$1" "$2" "$3"
    printf '0.01.519.815 I slot print_timing: id  0 | task %s |        eval time =     145.00 ms /     3 tokens (   72.50 ms per token,    13.79 tokens per second)\n' "$1"
}

# 1. A same-prompt pair on a quiet row passes, and says what it compared.
{ ev 0 24 77.07; ev 1 24 78.66; } > "$tmp/steady.log"
if out=$(scan "$tmp/steady.log"); then ok "a same-prompt pair within 2x passes"; else bad "a same-prompt pair within 2x passes (got: $out)"; fi
case $out in *"same "[0-9]*-token*) ok "and the verdict names the measurement and its size" ;; *) bad "and the verdict names the measurement and its size (got: $out)" ;; esac

# 2. The issue's own numbers: the repeat is 16x slower. That is a drift, and both numbers are on the row.
{ ev 0 24 77.07; ev 1 24 4.83; } > "$tmp/drift.log"
if out=$(scan "$tmp/drift.log"); then bad "a repeat 16x slower reads as a drift"; else ok "a repeat 16x slower reads as a drift"; fi
case $out in *"77.07"*"4.83"*) ok "and the row carries both numbers (first / repeat)" ;; *) bad "and the row carries both numbers (got: $out)" ;; esac

# 3. A slower prompt that is also a DIFFERENT size must never read as a drift - comparing those is what made every log
#    statistic fail (prefill is not decode, and a short prompt is not a long one). It also must not read as "nothing to
#    judge": this row asked its prompt twice, so two evaluations that disagree in token count mean the pair it asked for
#    is absent from the log (engine#4185 review). Exit 3, which the row turns into a FAIL.
{ ev 0 24 77.07; ev 1 513 103.26; } > "$tmp/sizes.log"
scan "$tmp/sizes.log" > /dev/null; rc=$?
[ "$rc" = 3 ] && ok "two different prompt sizes are 'the pair is absent' (exit 3), not a drift and not a skip" || bad "two different prompt sizes are 'the pair is absent' (exit 3), got $rc"
case $(bash "$gate" --scan-repeat "$tmp/sizes.log" 2>&1) in *drift*) bad "and the exit-3 case does not print a drift verdict" ;; *) ok "and the exit-3 case does not print a drift verdict" ;; esac

# 3b. The decode half: engine#4185's 12-09 log shows a collapse that a prompt-only pairing cannot see (271 -> 26 tok/s
#     with a normal prefill). Both measurements are compared now, and the worse one decides.
{
    printf '0.01.519.813 I slot print_timing: id 0 | task 0 | prompt eval time =     311.41 ms / 24 tokens ( 12.98 ms per token, 77.07 tokens per second)\n'
    printf '0.01.519.815 I slot print_timing: id 0 | task 0 |        eval time =   1100.00 ms / 271 tokens (  4.06 ms per token, 246.36 tokens per second)\n'
    printf '0.02.100.000 I slot print_timing: id 1 | task 1 | prompt eval time =     305.10 ms / 24 tokens ( 12.71 ms per token, 78.66 tokens per second)\n'
    printf '0.02.100.002 I slot print_timing: id 1 | task 1 |        eval time =  10423.00 ms / 271 tokens ( 38.46 ms per token,  26.00 tokens per second)\n'
} > "$tmp/decode-drift.log"
if out=$(scan "$tmp/decode-drift.log"); then bad "a decode-only collapse reads as a drift"; else ok "a decode-only collapse reads as a drift"; fi
case $out in *"246.36"*"26.00"*) ok "and the row carries both decode numbers" ;; *) bad "and the row carries both decode numbers (got: $out)" ;; esac

# 3c. The cache trap (review of #4237): llama-server caches the prompt prefix by default, so a repeat that omits
#     `cache_prompt: false` comes back with 1 prompt token against the first call's 13. That is not the same prompt, and
#     the row must not read it as a like-for-like pair -- while the fixed row (cache_prompt false on both calls) logs two
#     13-token evaluations and passes.
{
    printf '0.01.519.813 I slot print_timing: id 0 | task 0 | prompt eval time =   35.40 ms / 13 tokens (  2.72 ms per token, 366.70 tokens per second)\n'
    printf '0.02.100.000 I slot print_timing: id 1 | task 1 | prompt eval time =   18.45 ms /  1 tokens ( 18.45 ms per token,  54.20 tokens per second)\n'
} > "$tmp/cached.log"
scan "$tmp/cached.log" > /dev/null; rc=$?
[ "$rc" = 3 ] && ok "a cache-served repeat (13 then 1 tokens) is 'not like-for-like' (exit 3), not a drift" || bad "a cache-served repeat is exit 3, got $rc"
case $(bash "$gate" --scan-repeat "$tmp/cached.log" 2>&1) in *"vanishing"*) bad "and the row does not claim the request vanished" ;; *) ok "and the row does not claim the request vanished" ;; esac
{
    printf '0.01.519.813 I slot print_timing: id 0 | task 0 | prompt eval time =   35.40 ms / 13 tokens (  2.72 ms per token, 366.70 tokens per second)\n'
    printf '0.02.100.000 I slot print_timing: id 1 | task 1 | prompt eval time =   48.80 ms / 13 tokens (  3.75 ms per token, 266.20 tokens per second)\n'
} > "$tmp/uncached.log"
if out=$(scan "$tmp/uncached.log"); then ok "the fixed row's log (two 13-token evaluations) passes" ; else bad "the fixed row's log passes (got: $out)"; fi

# 4. One evaluation is "cannot judge", not a pass.
{ ev 0 24 77.07; } > "$tmp/one.log"
scan "$tmp/one.log" > /dev/null; rc=$?
[ "$rc" = 2 ] && ok "one evaluation cannot be judged (exit 2)" || bad "one evaluation cannot be judged (exit 2), got $rc"

# 5. A missing log is the same, not a crash.
scan "$tmp/nope.log" > /dev/null; rc=$?
[ "$rc" = 2 ] && ok "a missing log cannot be judged (exit 2)" || bad "a missing log cannot be judged (exit 2), got $rc"

# 6. Generation speed is not part of the comparison: a row whose decode halves but whose prompt is steady passes, because
#    only the prompt evaluation is like-for-like across the two requests.
{ ev 0 24 77.07; printf '0.09.000.000 I slot print_timing: id 0 | task 9 | eval time = 9000.00 ms / 3 tokens (3000.00 ms per token, 0.33 tokens per second)\n'; ev 1 24 76.00; } > "$tmp/decode.log"
if scan "$tmp/decode.log" > /dev/null; then ok "a slow decode sample does not fail the prompt comparison"; else bad "a slow decode sample does not fail the prompt comparison"; fi

# 7. The threshold is the row's own knob, and the default is 2x.
{ ev 0 24 300.00; ev 1 24 100.00; } > "$tmp/three-x.log"
if scan "$tmp/three-x.log" > /dev/null; then bad "3x slower counts as drift at the default threshold"; else ok "3x slower counts as drift at the default threshold"; fi
if HW_GATE_DRIFT_MAX=4 scan "$tmp/three-x.log" > /dev/null; then ok "and not at HW_GATE_DRIFT_MAX=4"; else bad "and not at HW_GATE_DRIFT_MAX=4"; fi

if [ "$fails" = 0 ]; then echo "hw_gate_drift_test: ok"; exit 0; fi
echo "hw_gate_drift_test: $fails FAILED"
exit 1
