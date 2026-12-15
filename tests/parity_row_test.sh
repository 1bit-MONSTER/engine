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
# tests/parity_row_test.sh -- the CPU dry-run arm of scripts/parity-row.sh: fake engines, no device, no ticket.
#
# The harness is the generic parity row of the owner principle (2026-12-15 10:50 AST): THEIR engine vs OURS on the
# same file, 3 alternating warm rounds, prefill + decode tok/s with spread, same-top-1 + KLD vs a named reference,
# peak GTT/RAM, one TSV/markdown row, PASS only when ours >= theirs within spread and same-top-1 >= 95 %. Here the
# engines are fake OpenAI-compatible servers (timings + logprobs), so every branch is driven on CPU:
#   PASS (ours faster), PASS (equal, inside the spread), FAIL (ours slower beyond the spread), FAIL (same-top-1
#   below the bar), the alternating round order in the call log, the TSV + markdown rows, the box-hold ticket taken
#   once (stubbed box-hold) and not at all with --no-ticket.
set -u
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
script="$(cd "$root/scripts" && pwd)/parity-row.sh"  # absolute: arm 11 runs from a scratch cwd
tool="$root/tools/parity_row.py"
fails=0
chk() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3: want '$1', got '$2'"; fails=$((fails + 1)); fi; }

d=$(mktemp -d); trap 'rm -rf "$d"' EXIT

cp "$root/tests/fake_parity_engine.py" "$d/fake_engine.py"
chmod +x "$d/fake_engine.py"
: > "$d/model.gguf"

row() {  # <name> <theirs-prefill> <theirs-decode> <theirs-top> <ours-prefill> <ours-decode> <ours-top> <log>
    cat > "$d/$1.json" <<JSON
{
  "id": "$1",
  "file": "$d/model.gguf",
  "ours":   {"name": "ours-fake",   "start": ["python3", "$d/fake_engine.py", "--port", "{port}", "--name", "ours", "--prefill", "$5", "--decode", "$6", "--top", "$7", "--log", "$8"]},
  "theirs": {"name": "theirs-fake", "start": ["python3", "$d/fake_engine.py", "--port", "{port}", "--name", "theirs", "--prefill", "$2", "--decode", "$3", "--top", "$4", "--log", "$8"]},
  "reference": {"name": "ref-fake", "start": ["python3", "$d/fake_engine.py", "--port", "{port}", "--name", "ref", "--prefill", "10", "--decode", "10", "--top", "$4", "--log", "$8"]},
  "decode_tokens": 128
}
JSON
}

run_row() {  # <name> <log> -> sets rc, out
    out=$(bash "$script" "$d/$1.json" --no-ticket --no-keepalive --out "$d/out-$1" --tsv "$d/rows.tsv" \
          --md "$d/rows.md" --json "$d/res-$1.json" --tag "t-$1" 2> "$d/err-$1.txt")
    rc=$?
}

# 1. ours faster on both -> PASS
row pass_faster 100 50 a 120 60 a "$d/calls-pass.log"
run_row pass_faster "$d/calls-pass.log"
chk 0 "$rc" "ours faster on both metrics -> exit 0"
chk 1 "$(printf '%s\n' "$out" | grep -c '| PASS |')" "the markdown row prints PASS"
chk 1 "$(grep -c 'pass_faster' "$d/rows.tsv")" "a TSV row was appended"
chk 1 "$(grep -c '| pass_faster |' "$d/rows.md")" "a markdown row was appended"
chk 3 "$(python3 -c "import json;d=json.load(open('$d/res-pass_faster.json'));print(len(d['order']))")" "three rounds ran"

# 2. alternating order in the call log: timed calls are theirs,ours / ours,theirs / theirs,ours
timed=$(awk '$2 == "timed" { print $1 }' "$d/calls-pass.log" | tr '\n' ' ')
chk "theirs ours ours theirs theirs ours " "$timed" "3 rounds, alternating order (theirs,ours / ours,theirs / theirs,ours)"

# 3. equal speeds -> PASS (within spread 0)
row equal 100 50 a 100 50 a "$d/calls-eq.log"
run_row equal
chk 0 "$rc" "equal speeds -> PASS"

# 4. ours slower beyond the spread -> FAIL on decode
row slower 100 50 a 110 30 a "$d/calls-slow.log"
run_row slower
chk 1 "$rc" "ours slower on decode -> exit 1"
chk 1 "$(grep -E '^parity_row: ' "$d/err-slower.txt" | grep -c 'decode')" "the FAIL names decode"

# 5. same-top-1 below 95 % -> FAIL on quality even when speed passes
row badtop 100 50 a 120 60 b "$d/calls-top.log"
run_row badtop
chk 1 "$rc" "same-top-1 below the bar -> exit 1"
chk 1 "$(grep -E '^parity_row: ' "$d/err-badtop.txt" | grep -c 'same-top-1')" "the FAIL names same-top-1"

# 6. the box-hold ticket: stubbed box-hold records the call and runs the row inside it (once, both devices)
mkdir -p "$d/bin"
cat > "$d/bin/box-hold" <<'STUB'
#!/bin/sh
printf '%s\n' "$*" >> "$BOXHOLD_LOG"
shift
exec "$@"
STUB
chmod +x "$d/bin/box-hold"
r6_rc=0
BOXHOLD_LOG="$d/boxhold.log" PATH="$d/bin:$PATH" bash "$script" "$d/equal.json" --no-keepalive --out "$d/out-ticket" \
    --tag t-ticket > "$d/ticket.out" 2> "$d/ticket.err" || r6_rc=$?
chk 0 "$r6_rc" "the ticketed run (stub box-hold) exits 0"
chk 1 "$(grep -c '^both ' "$d/boxhold.log" 2>/dev/null || echo 0)" "box-hold was called once for both devices"

# 7. --no-ticket never calls box-hold
: > "$d/boxhold2.log"
BOXHOLD_LOG="$d/boxhold2.log" PATH="$d/bin:$PATH" bash "$script" "$d/equal.json" --no-ticket --no-keepalive \
    --out "$d/out-noticket" --tag t-noticket > /dev/null 2>&1
chk 0 "$(wc -c < "$d/boxhold2.log" | tr -d ' ')" "--no-ticket does not call box-hold"

# 8. no leftover: the tag's servers are gone after each run
chk 0 "$(python3 - "$d" <<'PY'
import pathlib, sys
tag = b"PARITY_ROW_TAG=t-ticket"
n = 0
for p in pathlib.Path("/proc").iterdir():
    if not p.name.isdigit():
        continue
    try:
        if tag in (p / "environ").read_bytes():
            n += 1
    except OSError:
        pass
print(n)
PY
)" "no process is left carrying the run's tag"

# 9. the shipped example descriptor runs on CPU (the command docs/parity-row.md opens with)
out=$(cd "$root" && bash scripts/parity-row.sh docs/parity-rows/example.json --no-ticket --no-keepalive --out "$d/out-ex" --tag t-example 2> "$d/err-ex.txt")
rc=$?
chk 0 "$rc" "docs/parity-rows/example.json runs (--no-ticket --no-keepalive) and PASSes"
chk 1 "$(printf '%s\n' "$out" | grep -c '| example-dry-run |')" "and prints its markdown row"

# 10. an arm that cannot start is INCOMPLETE (exit 2) with a row, not a traceback
cat > "$d/broken.json" <<JSON
{
  "id": "broken-arm",
  "file": "$d/model.gguf",
  "ours":   {"name": "ours-fake", "start": ["python3", "$d/fake_engine.py", "--port", "{port}", "--name", "ours"]},
  "theirs": {"name": "broken",    "start": ["/nonexistent/engine", "--port", "{port}"]},
  "reference": {"name": "ref-fake", "start": ["python3", "$d/fake_engine.py", "--port", "{port}", "--name", "ref"]},
  "decode_tokens": 128
}
JSON
out=$(bash "$script" "$d/broken.json" --no-ticket --no-keepalive --out "$d/out-broken" --tag t-broken 2> "$d/err-broken.txt")
rc=$?
chk 2 "$rc" "an arm that cannot start -> exit 2 (INCOMPLETE)"
chk 0 "$(grep -c 'Traceback' "$d/err-broken.txt")" "and no traceback"
chk 1 "$(printf '%s\n' "$out" | grep -c '| INCOMPLETE')" "the row still prints, marked INCOMPLETE"

# 11. the minimal form (the row and nothing else) works under a ticket: no empty argument between $row and the options
r11=0
( cd "$d" && BOXHOLD_LOG="$d/boxhold3.log" PATH="$d/bin:$PATH" bash "$script" "$d/equal.json" )     > "$d/min.out" 2> "$d/min.err" || r11=$?
chk 0 "$r11" "scripts/parity-row.sh row.json (no options at all) runs under a ticket"
chk 0 "$(grep -c "unexpected argument ''" "$d/min.err")" "and passes box-hold no empty argument"

# 12. a dead url-served arm fails its readiness check cleanly: INCOMPLETE with a row, no URLError traceback
cat > "$d/url-dead.json" <<JSON
{
  "id": "url-dead",
  "file": "$d/model.gguf",
  "ours":   {"name": "ours-fake",   "start": ["python3", "$d/fake_engine.py", "--port", "{port}", "--name", "ours"]},
  "theirs": {"name": "theirs-url",  "url": "http://127.0.0.1:1"},
  "reference": {"name": "ref-fake", "start": ["python3", "$d/fake_engine.py", "--port", "{port}", "--name", "ref"]},
  "decode_tokens": 128
}
JSON
out=$(bash "$script" "$d/url-dead.json" --no-ticket --no-keepalive --load-timeout 1 --out "$d/out-urldead" \
      --tag t-urldead 2> "$d/err-urldead.txt")
rc=$?
chk 2 "$rc" "a url arm that never answers /v1/models -> exit 2 (INCOMPLETE)"
chk 1 "$(grep -q 'did not answer /v1/models' "$d/err-urldead.txt" && echo 1 || echo 0)" "the readiness message is the one that fires"
chk 0 "$(grep -c 'Traceback' "$d/err-urldead.txt")" "and no traceback"
chk 1 "$(printf '%s\n' "$out" | grep -c '| INCOMPLETE')" "the row still prints, marked INCOMPLETE"

# 13. a round whose arm fails to start is INCOMPLETE (never PASS): one surviving round must not carry a row
cat > "$d/failrounds.json" <<JSON
{
  "id": "failrounds",
  "file": "$d/model.gguf",
  "ours":   {"name": "ours-fake",   "start": ["python3", "$d/fake_engine.py", "--port", "{port}", "--name", "ours",
             "--prefill", "120", "--decode", "60", "--counter", "$d/failrounds.cnt", "--fail-at", "2,3"]},
  "theirs": {"name": "theirs-fake", "start": ["python3", "$d/fake_engine.py", "--port", "{port}", "--name", "theirs",
             "--prefill", "100", "--decode", "50"]},
  "reference": {"name": "ref-fake", "start": ["python3", "$d/fake_engine.py", "--port", "{port}", "--name", "ref",
                "--prefill", "10", "--decode", "10"]},
  "decode_tokens": 128
}
JSON
out=$(bash "$script" "$d/failrounds.json" --no-ticket --no-keepalive --load-timeout 20 --out "$d/out-failrounds" \
      --tag t-failrounds 2> "$d/err-failrounds.txt")
rc=$?
chk 2 "$rc" "a round whose arm fails to start -> exit 2 (INCOMPLETE), never PASS"
chk 0 "$(printf '%s\n' "$out" | grep -c '| PASS |')" "and the row is not PASS"
chk 1 "$(printf '%s\n' "$out" | grep -c '| INCOMPLETE —')" "the row prints INCOMPLETE"
chk 1 "$(grep -c 'fewer than 3 measured round' "$d/err-failrounds.txt")" "the reason names the missing rounds"
chk 1 "$(grep -q 'process exited rc 3' "$d/err-failrounds.txt" && echo 1 || echo 0)" "wait_ready reports the exited process at once (rc 3)"

# 14. the band is half the larger spread: theirs 95/100/105 against ours 90 must FAIL on decode
cat > "$d/band.json" <<JSON
{
  "id": "band",
  "file": "$d/model.gguf",
  "ours":   {"name": "ours-fake",   "start": ["python3", "$d/fake_engine.py", "--port", "{port}", "--name", "ours",
             "--prefill", "100", "--decode", "90"]},
  "theirs": {"name": "theirs-fake", "start": ["python3", "$d/fake_engine.py", "--port", "{port}", "--name", "theirs",
             "--prefill", "100", "--decode", "100", "--counter", "$d/band.cnt", "--decode-cycle", "95,100,105"]},
  "reference": {"name": "ref-fake", "start": ["python3", "$d/fake_engine.py", "--port", "{port}", "--name", "ref",
                "--prefill", "10", "--decode", "10"]},
  "decode_tokens": 128
}
JSON
out=$(bash "$script" "$d/band.json" --no-ticket --no-keepalive --out "$d/out-band" --tag t-band 2> "$d/err-band.txt")
rc=$?
chk 1 "$rc" "theirs 95/100/105 vs ours 90 -> exit 1 (FAIL)"
chk 1 "$(grep -E '^parity_row: ' "$d/err-band.txt" | grep -c 'decode 90.0 < theirs 100.0 - spread 5.0')" \
    "the FAIL names decode against the 5-point band"
chk 0 "$(printf '%s\n' "$out" | grep -c '| PASS |')" "and the row is not PASS"

if [ "$fails" != 0 ]; then echo "parity_row_test: $fails failure(s)"; exit 1; fi
echo "parity_row_test: ok"
