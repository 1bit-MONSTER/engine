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
# The case, measured on strixhalo twice (2026-12-10): one process, one placement, `graphs reused`/`graph reallocs`
# unchanged -- and prompt processing at 433.42 tok/s for the first tasks and 4.83 tok/s for the last, which the row
# recorded as if it were the row's speed. The #4113 pin bump was held for a day on a "100x regression" that was this.
#
# COVERAGE. This drives scripts/hw-gate.sh's --scan-drift subcommand on synthetic logs, i.e. what counts as a drift and
# what does not. It does NOT exercise the row wiring that consumes it (the `drift <model>` row inside the per-model loop
# of scripts/hw-gate.sh): that needs a served model, so it stays with the device gate, the same division
# tests/hw_gate_fatal_log_test.sh names for its own row. No device, no model, no ticket, ~0 s.
set -u

here=$(cd "$(dirname "$0")" && pwd)
gate=$here/../scripts/hw-gate.sh
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hw-gate-drift.XXXXXX") || exit 1
trap 'rm -rf "$tmp"' EXIT
fails=0
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1"; fails=$((fails + 1)); }

scan() { bash "$gate" --scan-drift "$1"; }

# 1. The issue's own table: 433.42 -> 4.83 in one process, nothing else changed. This is a drift.
cat > "$tmp/drift.txt" <<'LOG'
 line task tokens    tok/s
  679  114   4739   433.42
  732  124   4739   516.34
  837  146   4736   489.60
  890  153   4736   506.79
  924  160    519   357.05
  956  168    513   343.67
 1013  174    250   373.13
 1091  187    946     4.83
LOG
if out=$(scan "$tmp/drift.txt"); then bad "the issue's own table reads as a drift"; else ok "the issue's own table reads as a drift"; fi
case $out in *"4.83"*) ok "the verdict carries the slow number" ;; *) bad "the verdict carries the slow number (got: $out)" ;; esac
case $out in *ratio*) ok "and the ratio" ;; *) bad "and the ratio (got: $out)" ;; esac

# 2. A steady row is a PASS, and says what it measured.
cat > "$tmp/steady.txt" <<'LOG'
 line task tokens    tok/s
  679  114   4739   433.42
  732  124   4739   431.10
  837  146   4736   429.60
LOG
if out=$(scan "$tmp/steady.txt"); then ok "a steady row passes"; else bad "a steady row passes (got: $out)"; fi

# 3. llama-bench's markdown table is NOT a drift source: one aggregated row per test, repetitions folded into "+- x".
#    A single-run table therefore holds one sample per test, and the guard must say "cannot judge" rather than invent a
#    drift out of the spread column.
cat > "$tmp/bench.md" <<'LOG'
| model | size | params | backend | ngl | n_ubatch | test | t/s |
| ----- | ---: | ---: | -------- | --: | -------: | ---: | ---: |
| qwen3moe 30B.A3B Q4_K | 16.45 GiB | 30.53 B | HRX | -1 | 1024 | pp512 | 1904.39 ± 28.02 |
| qwen3moe 30B.A3B Q4_K | 16.45 GiB | 30.53 B | HRX | -1 | 1024 | pp4096 | 1908.04 ± 17.50 |
| qwen3moe 30B.A3B Q4_K | 16.45 GiB | 30.53 B | HRX | -1 | 1024 | pp16384 | 19.08 ± 0.50 |
LOG
scan "$tmp/bench.md" > /dev/null; rc=$?
[ "$rc" = 2 ] && ok "an aggregated llama-bench table cannot be judged (exit 2), not read as a drift" || bad "an aggregated llama-bench table cannot be judged (exit 2), got $rc"

# 4. llama-server's own timing lines ARE a source, and prompt is compared with prompt, not with generation: a healthy row
#    prints ~70 tok/s of prefill and ~15 of decode, and that must not read as a 4x drift.
cat > "$tmp/server.log" <<'LOG'
0.01.519.813 I slot print_timing: id  0 | task 0 | prompt eval time =     311.41 ms /    24 tokens (   12.98 ms per token,    77.07 tokens per second)
0.01.519.815 I slot print_timing: id  0 | task 0 |        eval time =     145.00 ms /     3 tokens (   72.50 ms per token,    13.79 tokens per second)
0.02.100.000 I slot print_timing: id  1 | task 1 | prompt eval time =     305.10 ms /    24 tokens (   12.71 ms per token,    78.66 tokens per second)
0.02.100.002 I slot print_timing: id  1 | task 1 |        eval time =     150.00 ms /     3 tokens (   75.00 ms per token,    13.33 tokens per second)
0.03.200.000 I slot print_timing: id  2 | task 2 | prompt eval time =     301.00 ms /    24 tokens (   12.54 ms per token,    79.73 tokens per second)
0.03.200.002 I slot print_timing: id  2 | task 2 |        eval time =     149.00 ms /     3 tokens (   74.50 ms per token,    13.42 tokens per second)
LOG
if out=$(scan "$tmp/server.log"); then ok "a healthy served row passes, prompt vs prompt and decode vs decode"; else bad "a healthy served row passes (got: $out)"; fi

# 5. The same shape with prefill collapsing mid-row: 79 tok/s then 4.83, which is the measurement this issue reports.
cat > "$tmp/server-drift.log" <<'LOG'
0.01.519.813 I slot print_timing: id  0 | task 0 | prompt eval time =     311.41 ms /    24 tokens (   12.98 ms per token,    77.07 tokens per second)
0.02.100.000 I slot print_timing: id  1 | task 1 | prompt eval time =     305.10 ms /    24 tokens (   12.71 ms per token,    78.66 tokens per second)
0.03.200.000 I slot print_timing: id  2 | task 2 | prompt eval time =   4969.00 ms /    24 tokens (  207.04 ms per token,     4.83 tokens per second)
LOG
if out=$(scan "$tmp/server-drift.log"); then bad "a served row whose prefill collapses reads as a drift"; else ok "a served row whose prefill collapses reads as a drift"; fi
case $out in *4.83*) ok "and the verdict carries the slow number" ;; *) bad "and the verdict carries the slow number (got: $out)" ;; esac

# 4. A row that cannot be judged is a SKIP (exit 2), never a PASS: fewer than three samples.
cat > "$tmp/one.txt" <<'LOG'
 line task tokens    tok/s
  679  114   4739   433.42
LOG
scan "$tmp/one.txt" > /dev/null; rc=$?
[ "$rc" = 2 ] && ok "one sample is 'cannot judge' (exit 2), not a pass" || bad "one sample is 'cannot judge' (exit 2), got $rc"

# 5. A missing log is the same "cannot judge", not a crash.
scan "$tmp/nope.txt" > /dev/null; rc=$?
[ "$rc" = 2 ] && ok "a missing log cannot be judged (exit 2)" || bad "a missing log cannot be judged (exit 2), got $rc"

# 6. The threshold is the row's own knob, and the default is 2x.
cat > "$tmp/three-x.txt" <<'LOG'
 line task tokens    tok/s
  679  114   4739   300.00
  732  124   4739   150.00
  837  146   4736   100.00
LOG
if scan "$tmp/three-x.txt" > /dev/null; then bad "3x slower counts as drift at the default threshold"; else ok "3x slower counts as drift at the default threshold"; fi
if HW_GATE_DRIFT_MAX=4 scan "$tmp/three-x.txt" > /dev/null; then ok "and not at HW_GATE_DRIFT_MAX=4"; else bad "and not at HW_GATE_DRIFT_MAX=4"; fi

if [ "$fails" = 0 ]; then echo "hw_gate_drift_test: ok"; exit 0; fi
echo "hw_gate_drift_test: $fails FAILED"
exit 1
