#!/usr/bin/env python3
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
"""Check the ops row's verdict logic in scripts/hw-gate.sh against synthetic test-backend-ops logs.

The row that decides whether the HRX0 `ops` phase passed is a bash function, `ops_verdict`, and its branch
ORDER is the whole contract: #4057's review (pi-npuload) found that the known-gap branch returned PASS without
ever looking at the failing case sitting in the same log, so `failed case + known-gap skip` reported
`row ops PASS`. That window is dormant only while the pin is below fork 946fd513ca, and it goes live on the next
bump - so the four logs below are pinned as a test, and they drive the shipped text rather than a copy of it:
the function is extracted from `scripts/hw-gate.sh` and run with the shipped defaults for `OPS`,
`OPS_DECLINED_KNOWN` and `FLAKY_CASES`.

  clean run                      -> PASS
  known-gap skip only            -> PASS, and the detail names the known gap
  failing case + known-gap skip  -> FAIL, naming the failing case   (the #4057 review's case)
  zero cases ran (fork #657)     -> SKIP with infra=1, never PASS    (engine#2522)
  unknown skip                   -> FAIL

Exit: 0 every case agrees, 1 a case disagrees, 2 cannot tell (no bash, no gate script).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT / "scripts" / "hw-gate.sh"

# A real log line each, trimmed to what the row greps: the FAIL tag, the "N/M tests passed" count, the per-op
# "ran no case" report that fork #587 prints, the OK line, and the zero-cases guard's sentence.
FAIL_LINE = "  MUL_MAT_ID(type_a=q8_0,type_b=q8_0,type_ids=q2_K,n_mats=288,n_used=8,k=5120,m=256,n=1): FAIL"
PASSED_LINE = "9/9 tests passed"
OK_LINE = "  Backend HRX0: OK"
GUARD_LINE = (
    "error: no test case ran (check -b/-o/-p and --test-file): refusing to report a pass"
)


def skip_line(op: str) -> str:
    return f"  {op} on HRX0: 43 case(s) declined as not supported, 0 ran"


def diagnose() -> str:
    """Return the empty string when the sources are readable, else why not."""
    if not GATE.is_file():
        return f"{GATE} not found"
    text = GATE.read_text(encoding="utf-8")
    for name in ("ops_verdict", "ops_group_state"):
        if f"{name}() {{" not in text:
            return f"{GATE} has no {name} function"
    return ""


def extract_function(text: str, name: str = "ops_verdict") -> str:
    start = text.index(f"{name}() {{")
    end = text.index("\n}\n", start) + 3
    return text[start:end]


def extract_assignment(text: str, name: str) -> str:
    """The shipped `NAME=...` line, so the test uses the defaults the gate uses."""
    m = re.search(rf"^{name}=.*$", text, re.MULTILINE)
    if not m:
        raise SystemExit(f"cannot find {name}= in {GATE}")
    return m.group(0)


def run_case(func: str, prelude: str, log_text: str, rc: int) -> tuple[str, str, str]:
    """Drive ops_verdict with one synthetic log; return (state, infra, detail)."""
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as fh:
        fh.write(log_text)
        path = fh.name
    script = (
        "set -u\n"
        f"{prelude}\n"
        f"{func}\n"
        'ops_verdict "$1" "$2"\n'
        'printf "%s\\n%s\\n%s\\n" "$ops_st" "$ops_infra" "$ops_detail"\n'
    )
    try:
        out = subprocess.run(
            ["bash", "-c", script, "_", path, str(rc)],
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        Path(path).unlink(missing_ok=True)
    if out.returncode != 0:
        raise SystemExit(f"ops_verdict failed on a synthetic log: {out.stderr.strip()}")
    state, infra, detail = (out.stdout.split("\n") + ["", "", ""])[:3]
    return state, infra, detail


def cases(flaky_cases: str) -> list[tuple[str, str, int, str, str | None, list[str]]]:
    """(label, log, rc, want state, want infra, substrings the detail must carry)."""
    first_flaky = flaky_cases.split()[0] if flaky_cases.split() else ""
    table = [
        (
            "clean run",
            f"{PASSED_LINE}\n{OK_LINE}\n",
            0,
            "PASS",
            "0",
            [PASSED_LINE],
        ),
        (
            "known-gap skip only",
            f"{PASSED_LINE}\n{skip_line('GATED_DELTA_NET')}\n",
            1,
            "PASS",
            "0",
            ["known gap", "GATED_DELTA_NET"],
        ),
        # The #4057 review's case: a real failure and a declined op in one log. The row reported PASS.
        (
            "failing case + known-gap skip",
            f"{FAIL_LINE}\n{PASSED_LINE}\n{skip_line('GATED_DELTA_NET')}\n",
            1,
            "FAIL",
            "0",
            ["MUL_MAT_ID", "also ran no case"],
        ),
        (
            "zero cases ran",
            f"0/0 tests passed\n{GUARD_LINE}\n",
            1,
            "SKIP",
            "1",
            ["refused to report a pass"],
        ),
        (
            "unknown skip",
            f"{PASSED_LINE}\n{skip_line('FLASH_ATTN_EXT')}\n",
            1,
            "FAIL",
            "0",
            ["FLASH_ATTN_EXT", "ran no case"],
        ),
    ]
    if first_flaky:
        # The retry path moved out of the row's branch chain and now keys off ops_retry, so pin that it is still
        # filled when the only failure is a known-intermittent case (engine#370).
        table.append(
            (
                "only a known-intermittent case failed",
                f"  {first_flaky}(type_a=f32,n=1): FAIL\n{PASSED_LINE}\n",
                1,
                "FAIL",
                "0",
                [first_flaky],
            )
        )
    return table


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="check the shipped row (the default)")
    ap.add_argument("--selftest", "--self-test", dest="selftest", action="store_true",
                    help="alias for --check (before it answered only --selftest, which is not the fleet's flag)")
    ap.parse_args()   # --check / --selftest are the same run; the flags exist for the two row names

    why = diagnose()
    if why:
        print(f"cannot tell: {why}")
        return 2

    text = GATE.read_text(encoding="utf-8")
    func = extract_function(text)
    # engine#4452: the phase runs the suites as STEP groups (`;`-separated), so the split must name exactly the ops the
    # row claims to cover -- a group that drops one would shrink the gate's coverage while this row stayed green.
    def resolved(name: str) -> str:
        # evaluate the shipped assignment the way the gate does (it has an env default), not by string surgery
        got = subprocess.run(["bash", "-c", f'{extract_assignment(text, name)}\nprintf "%s" "${name}"'.replace("${name}", '"$' + name + '"')],
                             capture_output=True, text=True, timeout=30)
        return got.stdout.strip()

    ops_set = {op for op in resolved("OPS").split(",") if op}
    group_set = {op for g in resolved("OPS_GROUPS").split(";") for op in g.split(",") if op}
    if group_set != ops_set:
        print(f"cannot tell: OPS_GROUPS does not cover OPS exactly (missing {sorted(ops_set - group_set)}, "
              f"extra {sorted(group_set - ops_set)})")
        return 2
    prelude = "\n".join(
        [
            # the row's own globals, read from the gate so a default change here is a change the test follows
            extract_assignment(text, "OPS"),
            extract_assignment(text, "OPS_DECLINED_KNOWN"),
            extract_assignment(text, "FLAKY_CASES"),
            "LAST_HOLD=12",
        ]
    )
    flaky = subprocess.run(
        ["bash", "-c", f'{extract_assignment(text, "FLAKY_CASES")}\nprintf "%s" "$FLAKY_CASES"'],
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout

    failures = 0
    table = cases(flaky)
    for label, log, rc, want_state, want_infra, wanted in table:
        state, infra, detail = run_case(func, prelude, log, rc)
        bad = []
        if state != want_state:
            bad.append(f"state {state} want {want_state}")
        if infra != want_infra:
            bad.append(f"infra {infra} want {want_infra}")
        for needle in wanted:
            if needle not in detail:
                bad.append(f"detail lacks {needle!r}")
        if bad:
            failures += 1
            print(f"  [FAIL] {label}: {'; '.join(bad)}\n         detail: {detail}")
        else:
            print(f"  [PASS] {label} -> {state} ({detail[:90]})")
    print(f"hw_gate_ops_row: {len(table) - failures}/{len(table)} cases agree")

    # engine#4452 review, BACKLOG 168: the row's state across the step groups is the FIRST non-PASS group. The loop's
    # old line (`[ "$g_st" = PASS ] || st=$g_st`) let a later SKIP overwrite an earlier FAIL, and SKIP sets infra=1 -
    # so the gate reported "an input was absent, nothing was tested" for a group that had failed. Drive the shipped
    # function over all nine pairs rather than re-stating the rule here.
    comb = extract_function(text, "ops_group_state")
    comb_bad = 0
    for a in ("PASS", "FAIL", "SKIP"):
        for b in ("PASS", "FAIL", "SKIP"):
            # the rule is a severity, not a position: FAIL > SKIP > PASS (7dede40c's "first non-PASS wins" lost
            # FAIL behind an earlier SKIP, the shipped rule lost it behind a later one)
            rank = {"FAIL": 2, "SKIP": 1, "PASS": 0}
            want = a if rank[a] >= rank[b] else b
            got = subprocess.run(
                ["bash", "-c", f'{comb}\nprintf "%s" "$(ops_group_state "{a}" "{b}")"'],
                capture_output=True, text=True, timeout=30,
            ).stdout
            if got != want:
                comb_bad += 1
                print(f"  [FAIL] ops_group_state {a} then {b} -> {got!r}, want {want!r}")
    print(f"hw_gate_ops_row: {9 - comb_bad}/9 group-state pairs agree"
          + ("" if comb_bad else " (worst of FAIL > SKIP > PASS: FAIL then SKIP -> FAIL, SKIP then FAIL -> FAIL)"))
    return 0 if failures == 0 and comb_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
