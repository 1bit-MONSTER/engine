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

# one request's prompt + decode timings, as llama-server prints them
ev() { # <task> <prompt tokens> <prompt tok/s> [decode tokens] [decode tok/s]
    local dtok=${4:-3} dsp=${5:-13.79}
    printf '0.01.519.813 I slot print_timing: id  0 | task %s | prompt eval time =     311.41 ms / %s tokens (   12.98 ms per token, %s tokens per second)\n' "$1" "$2" "$3"
    printf '0.01.519.815 I slot print_timing: id  0 | task %s |        eval time =     145.00 ms /     %s tokens (   72.50 ms per token,    %s tokens per second)\n' "$1" "$dtok" "$dsp"
}

# 1. A same-prompt pair on a quiet row passes, and says what it compared.
{ ev 0 24 77.07; ev 1 24 78.66; } > "$tmp/steady.log"
if out=$(scan "$tmp/steady.log"); then ok "a same-prompt pair within 2x passes"; else bad "a same-prompt pair within 2x passes (got: $out)"; fi
case $out in *"24-token"*) ok "and the verdict names the prompt size it compared" ;; *) bad "and the verdict names the prompt size (got: $out)" ;; esac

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

# 4. One evaluation is "cannot judge", not a pass.
{ ev 0 24 77.07; } > "$tmp/one.log"
scan "$tmp/one.log" > /dev/null; rc=$?
[ "$rc" = 2 ] && ok "one evaluation cannot be judged (exit 2)" || bad "one evaluation cannot be judged (exit 2), got $rc"

# 5. A missing log is the same, not a crash.
scan "$tmp/nope.log" > /dev/null; rc=$?
[ "$rc" = 2 ] && ok "a missing log cannot be judged (exit 2)" || bad "a missing log cannot be judged (exit 2), got $rc"

# 6. The decode pair is compared too (BACKLOG line 94, engine#4185): the row already asks both timings in the same two
#    requests, so a collapse on generation alone -- the 12-09 shape, 271 -> 26 tok/s with a normal prefill -- must fail.
{ ev 0 24 77.07 271 246.36; ev 1 24 78.00 271 26.00; } > "$tmp/decode-drift.log"
if out=$(scan "$tmp/decode-drift.log"); then bad "a decode-only collapse reads as a drift"; else ok "a decode-only collapse reads as a drift"; fi
case $out in *"246.36"*"26.00"*) ok "and the row carries both decode numbers" ;; *) bad "and the row carries both decode numbers (got: $out)" ;; esac
case $out in *"271-token decode"*) ok "and the verdict names the decode measurement" ;; *) bad "and the verdict names the decode measurement (got: $out)" ;; esac

# 6b. The decode pair obeys the same same-prompt rule: two evaluations whose decode token counts differ are an absent
#     pair (exit 3), not a drift and not a pass; a drift on the prompt still outranks that absence (exit 1).
{ ev 0 24 77.07 3 13.79; ev 1 24 78.00 4 13.79; } > "$tmp/decode-sizes.log"
scan "$tmp/decode-sizes.log" > /dev/null; rc=$?
[ "$rc" = 3 ] && ok "two different decode sizes are 'the pair is absent' (exit 3)" || bad "two different decode sizes are 'the pair is absent' (exit 3), got $rc"
{ ev 0 24 77.07 3 13.79; ev 1 24 4.83 4 13.79; } > "$tmp/drift-and-missing.log"
scan "$tmp/drift-and-missing.log" > /dev/null; rc=$?
[ "$rc" = 1 ] && ok "a drift outranks an absent decode pair (exit 1)" || bad "a drift outranks an absent decode pair (exit 1), got $rc"

# 7. The threshold is the row's own knob, and the default is 2x.
{ ev 0 24 300.00; ev 1 24 100.00; } > "$tmp/three-x.log"
if scan "$tmp/three-x.log" > /dev/null; then bad "3x slower counts as drift at the default threshold"; else ok "3x slower counts as drift at the default threshold"; fi
if HW_GATE_DRIFT_MAX=4 scan "$tmp/three-x.log" > /dev/null; then ok "and not at HW_GATE_DRIFT_MAX=4"; else bad "and not at HW_GATE_DRIFT_MAX=4"; fi

# 8. The pair's requests must not take the server's prompt cache (fleet BACKLOG 12-11): `llama-server` caches the prefix
#    by default, so a repeat of the same prompt reports "prompt eval time = ... / 1 tokens" and the row's own pair is
#    absent -- exit 3 on every healthy model, which is a row that can never measure anything. The pin is the field
#    itself, on the request that asks for the pair, because a synthetic log cannot see how the gate asked.
pin=$(grep -c '"temperature":0,"cache_prompt":false' "$gate")
[ "$pin" = 1 ] && ok "the drift pair asks with cache_prompt:false, so both evaluations are the same prompt" \
                || bad "hw-gate.sh asks the drift pair without \"cache_prompt\":false ($pin matching bodies); the repeat then reuses the cached prefix and the row cannot judge its own pair"

# 4. The ROW's verdict, not only the scanner's exit (engine#4185 review): `drift_row_verdict` is what a reader of the
#    table sees, and until this drove it, flipping its `FAIL` to `SKIP` left the suite green. Exit 3 has to be FAIL
#    for a row that asked its own pair -- that is the sentence the change exists for.
verdict() { "$here/../scripts/hw-gate.sh" --drift-verdict "$1" "$2"; }
st=$(verdict 0 "same 13-token prompt: first 500.00 tok/s / repeat 500.00 tok/s, ratio 1.00 (max 2)" | cut -f1)
[ "$st" = PASS ] && ok "the row's verdict for a quiet pair is PASS" || bad "the row's verdict for a quiet pair is PASS (got $st)"
st=$(verdict 1 "ratio 100.00" | cut -f1); why=$(verdict 1 "ratio 100.00" | cut -f2)
[ "$st" = FAIL ] && ok "the row's verdict for a drifting pair is FAIL" || bad "the row's verdict for a drifting pair is FAIL (got $st)"
case $why in *"the box drifted mid-row"*) ok "… and the reason names the drift, not a failed judgement" ;; *) bad "… and the reason names the drift (got: $why)" ;; esac
st=$(verdict 3 "" | cut -f1)
[ "$st" = FAIL ] && ok "the row FAILS when the pair it asked for is absent (exit 3), it does not SKIP" || bad "exit 3 must be FAIL on the row (got $st)"
st=$(verdict 2 "" | cut -f1)
[ "$st" = SKIP ] && ok "a log with too few evaluations is still a SKIP, not a FAIL" || bad "a log with too few evaluations is a SKIP (got $st)"

if [ "$fails" = 0 ]; then echo "hw_gate_drift_test: ok"; exit 0; fi
echo "hw_gate_drift_test: $fails FAILED"
exit 1

