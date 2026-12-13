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
# engine#3131: the two runner modes a CI row depends on are a CONTRACT, so they get arms rather than prose.
#
#   --tree-only     must drop EXACTLY the rows that read the open-PR queue. A row that reads the whole queue running in
#                   a gating job reds every PR for a condition no author can fix; that is #3131's own reason for the
#                   mode, and a renamed row is how it silently stops being safe (the list names rows, so a rename just
#                   runs the row).
#   --base-optional must turn an unresolvable --base into cannot-tell for the four rows that need one, and NOT into a
#                   pass: the summary has to count them, or a run with no base at all would read all-green.
#
# Three of these arms (the four names, the count, the summary line) are the ask on engine#3138's review -- the flag had
# measurements but no arm. The adapted shape comes from #3137's tests/pre_pr_checks_tree_only_test.sh, which could not be
# taken verbatim: it pins a DIFFERENT --tree-only (rows printed as `skip … tree-only: this row reads the open-PR set`),
# and main's merged one drops them and counts them ("2 open-PR row(s) not run (--tree-only)"), so two of its arms would
# fail here.
#
# Deliberately not covered: the resolvable-base control. `pre_pr_checks_tree` (the CI row) runs this script with
# `--base origin/main --base-optional --tree-only`, so a flag that broke the ordinary path would red that row; a third
# 20-second run here would only duplicate it.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root" || exit 1
fail=0
check() { if eval "$2"; then printf 'ok   %s\n' "$1"; else printf 'FAIL %s\n' "$1"; fail=1; fi; }

bogus="origin/this-ref-does-not-exist"
base_rows="tools/ci/registration_loss_check.py tools/ci/registry_loss_check.py tools/ci/branch_stale_check.py tools/ci/guard_loss_check.py tools/ci/ctest_row_name_check.py tools/ci/pr_gitlink_title_check.py"
open_rows="tools/ci/duplicate_fixes_check.py tools/ci/pr_branch_stale_check.py tools/ci/pr_conflict_check.py"

# A checkout with no history is the case the flag exists for, and a ref that cannot resolve is the same event: neither
# the tools nor the runner can tell "you mistyped" from "this clone has one ref".
out=$(timeout 900 scripts/pre-pr-checks.sh --base "$bogus" --base-optional --tree-only 2>&1); rc=$?
n_fail=$(grep -cE '^FAIL  +tools/ci/' <<<"$out")   # the runner's verdict lines, not the tools' output blocks

# rc 0 is the ordinary answer, but this arm runs the REAL runner in the real checkout, and one row in it is a property
# of the box rather than of the flag: `submodule_pin_check` reds whenever a submodule is checked out off its pin, which
# is the normal state of a lane's worktree (measured 12-13: `third_party/lemonade` f7b9b684 vs pinned 06e56da5,
# `third_party/llama.cpp` 1c2629f23 vs pinned 8589cc95, both of them a lane's last checkout). A bare `rc 0` therefore
# reds this row for a reason that has nothing to do with --base-optional -- it was red on main for exactly that.
#
# The verdict line the runner prints is `FAIL  <tool>  <message>` (two spaces, no colon after the tool):
#
#   FAIL  tools/ci/submodule_pin_check.py            submodule_pin: third_party/lemonade is checked out at f7b9b684…
#
# so both the count and the name come from THAT line. The `tools/ci/<tool>.py:` block further down is the tool's own
# output, not its verdict: keying the arm off it asserts a different thing from the one this file is about (review on
# #4447 -- the earlier version did exactly that and passed for the wrong reason).
check "the run completes with no base and --base-optional (rc=0, or rc=1 from this checkout's submodules only)" \
      '{ [ $rc -eq 0 ] || { [ $rc -eq 1 ] && [ "$n_fail" = 1 ] && \
          grep -qE "^FAIL  +tools/ci/submodule_pin_check\.py" <<<"$out"; }; }'
check "when it reds, the submodule row is the only FAIL line in the run (rc=$rc, FAIL lines=${n_fail:-0})" \
      '{ [ $rc -eq 0 ] || { [ "$n_fail" = 1 ] && \
          [ "$(grep -oE "^FAIL  +tools/ci/[a-z_]*_check\.py" <<<"$out" | grep -vc submodule_pin_check)" = 0 ]; }; }'
# The count is `base_rows` plus at most three MACHINE-dependent rows (`loom_pin_check`: no local clone carries the Loom pin;
# `loom_coverage_check`: the card trees are absent, CI's normal state; and whichever of `lemonade_coverage`/`lemonade_pin`
# cannot see what it needs on this box) -- so it is DERIVED here, not a literal. It was a literal once ("6|7|8") and drifted
# to 9 the moment a sixth `--base` row landed (`pr_gitlink_title_check`, orchestrator 12-11): measured on main 12-13,
# `pre-pr-checks: all 13 check(s) green, 3 skipped, 9 could not be told` against a `(6|7|8)` arm, so this row was red on a
# change nobody made to it. `base_rows` is the list this file already keeps; the floor is every one of them reported
# cannot-tell, the ceiling leaves the machine rows room. A machine-dependent row still cannot satisfy the arm by itself.
n_base=$(printf '%s\n' $base_rows | grep -c .)
n_told=$(sed -n 's/.*, \([0-9][0-9]*\) could not be told.*/\1/p' <<<"$out")
check "the summary counts them as cannot-tell, not as a pass" \
      '[ -n "$n_told" ] && [ "$n_told" -ge "$n_base" ] && [ "$n_told" -le "$((n_base + 3))" ]'
check "the summary says how many open-PR rows it did not run" \
      'grep -q "pre-pr-checks: .*3 open-PR row(s) not run (--tree-only)" <<<"$out"'
# engine#3138 review (cl-1077, whose #3137 the orchestrator closed as this PR's duplicate): the run path is a DIFFERENT
# branch from the `--list` path the self-test asserts, so pin the announcement itself and, above all, that the number of
# rows ANNOUNCED is the number the summary counts. A skip that is printed but not counted is the failure this script
# exists to prevent, and it is invisible to `--list` -- which is why the count below is compared against the lines rather
# than against a literal.
announced=$(printf '%s\n' "$out" | grep -cE '^skip +(tools/ci/duplicate_fixes_check|tools/ci/pr_branch_stale_check|tools/ci/pr_conflict_check)\.py +--tree-only: this row reads the open-PR set')
noted=$(printf '%s\n' "$out" | sed -n 's/.*, \([0-9][0-9]*\) open-PR row(s) not run (--tree-only).*/\1/p')
check "each open-PR row is announced with the tree-only reason" '[ "$announced" -eq 3 ]'
check "every announced row is counted in the summary (printed == counted)" '[ -n "$noted" ] && [ "$announced" -eq "$noted" ]'
check "the open-PR rows are not claimed as ordinary skips" \
      '! grep -qE "^skip +(tools/ci/(duplicate_fixes_check|pr_branch_stale_check)\.py) +(nothing compared|SKIPPED)" <<<"$out"'
# BACKLOG 12-12 (pi-npupacks): a lane that ran `git fetch --depth=1` in a working tree lost four rows to `cannot tell`, and the summary
# never said why or what to do -- `--fetch-base` went unused and the count only came back after a manual `git fetch --unshallow`. The
# shallow clone is simulated by a `git` shim answering only `rev-parse --is-shallow-repository` and delegating everything else, so this
# costs one extra --tree-only run and no fixture repository; the control is the run already in `$out`, which is a full clone.
stub=$(mktemp -d)
mkdir -p "$stub/bin"
printf '#!/usr/bin/env bash\nif [ "$1" = rev-parse ] && [ "$2" = --is-shallow-repository ]; then echo true; exit 0; fi\nexec %s "$@"\n' \
       "$(command -v git)" > "$stub/bin/git"
chmod +x "$stub/bin/git"
out_sh=$(PATH="$stub/bin:$PATH" timeout 900 scripts/pre-pr-checks.sh --base "$bogus" --base-optional --tree-only 2>&1)
# The row whose own sentence says it is shallow only runs without --tree-only (it is one of the three open-PR rows the mode drops), so
# this second shallow run is the only way to pin that the line names it. It reads the open-PR queue, so it is skipped where `gh` cannot
# authenticate rather than turned into a red; CI always has the token.
out_sh_full=""
if command -v gh > /dev/null && gh auth status > /dev/null 2>&1; then
    out_sh_full=$(PATH="$stub/bin:$PATH" timeout 900 scripts/pre-pr-checks.sh --base origin/main --base-optional 2>&1)
else
    # No backticks here: this string is double-quoted, so ``gh`` would be a command substitution and a runner without
    # `gh` prints "gh: command not found" above the real failure (measured on #4376's red build, 2026-12-12).
    echo "skip   (no gh auth here: the shallow run that names the open-PR row cannot reach the queue)"
fi
rm -rf "$stub"
check "a shallow clone's summary says the rows could not be told BECAUSE the clone is shallow" \
      'grep -q "clone is SHALLOW" <<<"$out_sh"'
check "and it names the flag that fetches the history" 'grep -q -- "--fetch-base" <<<"$out_sh"'
# The #4361 review: the first cut named EVERY cannot-tell row, so it blamed `loom_pin` (no hrx-system clone), `loom_coverage` (no card
# tree) and `cmake_configure` (submodule not checked out) -- three rows `--fetch-base` cannot answer, and the same three a FULL clone
# reports. The line must name only rows whose own sentence is about shallowness or an absent base.
check "the shallow line does NOT blame the rows history cannot fix (loom_pin / loom_coverage / cmake_configure)" \
      '! grep "clone is SHALLOW" <<<"$out_sh" | grep -qE "loom_pin|loom_coverage|cmake_configure"'
check "and it names the rows the absent base stopped, which --fetch-base answers" \
      'grep "clone is SHALLOW" <<<"$out_sh" | grep -q "branch_stale_check"'
if [ -n "$out_sh_full" ]; then
    check "the row whose own sentence says SHALLOW is the one named when it runs (pr_branch_stale_check)" \
          'grep "clone is SHALLOW" <<<"$out_sh_full" | grep -q "pr_branch_stale_check"'
    check "and that line still does not blame the three machine rows" \
          '! grep "clone is SHALLOW" <<<"$out_sh_full" | grep -qE "loom_pin|loom_coverage|cmake_configure"'
fi
# The control is THIS clone, and it is not always full: `actions/checkout` defaults to depth 1, so the build job's own run is shallow --
# measured the hard way, this arm FAILED in CI (2026-12-12, `pre_pr_checks_modes`, 59 s) while passing on a full local clone. That is the
# property under test and not a defect in it, so assert the property in whichever direction this clone makes available: the line appears
# exactly when the clone really is shallow. The shim arms above prove the mechanism either way.
if [ "$(git rev-parse --is-shallow-repository 2>/dev/null)" = true ]; then
    check "a really-shallow clone prints the line with no shim at all (CI's depth-1 checkout)" \
          'grep -q "clone is SHALLOW" <<<"$out"'
    # and the #4361 review's point, asserted where it actually bites: CI's own shallow run must not blame the three rows
    # that are cannot-tell for reasons history cannot fix.
    check "and CI's own shallow line does not blame loom_pin / loom_coverage / cmake_configure" \
          '! grep "clone is SHALLOW" <<<"$out" | grep -qE "loom_pin|loom_coverage|cmake_configure"'
else
    check "the same run on a full clone prints no such line" '! grep -q "clone is SHALLOW" <<<"$out"'
fi
check "the shallow line does not turn a cannot-tell into a pass or a skip" \
      '[ "$(printf "%s\n" "$out_sh" | sed -n "s/.*, \([0-9][0-9]*\) could not be told.*/\1/p")" -ge "$n_base" ] && [ "$(printf "%s\n" "$out_sh" | sed -n "s/.*, \([0-9][0-9]*\) could not be told.*/\1/p")" -le "$((n_base + 3))" ]'
# engine#3142 review (cl-review's mutant): the arms above are all about the OPEN-PR rows, so a `continue` that swallows
# the open-PR row AND the next one leaves every one of them green -- it was measured: 7 green where the tree gives 8,
# announced == noted still true, rc 0. So pin the other direction too: every row `--list --tree-only` names must appear
# in the run with a verdict, which is a statement about the rows that SHOULD have run rather than the two that should not.
listed=$(scripts/pre-pr-checks.sh --list --tree-only | awk '{print $2}' | sort -u)
seen=$(printf '%s\n' "$out" | awk '/^(ok|FAIL|cannot-tell|skip) +tools\// {print $2}' | sort -u)
missing=$(comm -23 <(printf '%s\n' "$listed") <(printf '%s\n' "$seen") | tr '\n' ' ')
check "every row --list --tree-only names actually ran (a swallowed row is not a clean run)" '[ -z "$missing" ]'
# ...and the set comparison above is SELF-CONSISTENT with the code under test: a `continue` that swallows a row drops it
# from `--list` too, so `listed` and `seen` shrink together and the two arms stay green. Measured: that mutant (cl-review's,
# applied verbatim) made this file report `ok` while one check had vanished from the run. So the expected SIZE cannot come
# from this file's own reading of `--list`.
#
# It comes from the process that OWNS the number: `scripts/pre-pr-checks.sh --self-test` prints
# `[PASS] --list <N> rows, --list --tree-only <M>`, and its own arm is the one that fails when a row is dropped or added
# without the count moving. This file reads M and compares. That is not a second reading of the filter under test (the
# runner's self-test enumerates `checks=()` itself), and it removes the SECOND place the number was written: it drifted
# twice in two days -- #4294 moved it here, the two-new-rows PR moved it there -- and a row added later must not need two
# edits. If the runner's self-test goes red, M is empty and this arm fails, which is the right direction: the file that
# owns the count is the one to fix.
want_tree=$(bash scripts/pre-pr-checks.sh --self-test 2>/dev/null |
            sed -n 's/.*\[PASS\] --list [0-9][0-9]* rows, --list --tree-only \([0-9][0-9]*\).*/\1/p' | head -1)
check "--list --tree-only names the ${want_tree:-?} rows the runner's own self-test says it will" \
      '[ -n "$want_tree" ] && [ "$(printf "%s\n" "$listed" | grep -c .)" = "$want_tree" ]'
# ...and the TOTAL, which is the arm #3145 arrived at independently 24 seconds after this branch (crediting it here
# because its reasoning is the better statement of the same property, and it catches one thing mine does not): a filter
# that drops a row it never announced changes this number and nothing else; a row that prints TWO lines changes it too.
# `--list` WITHOUT `--tree-only` is the correct baseline precisely because it never enters the filter under test -- that
# is what makes the expectation independent rather than a second reading of the same broken function.
listed_total=$(bash scripts/pre-pr-checks.sh --list | wc -l)
check "every listed row produces exactly one line (no filter swallowed or doubled a row)" \
      '[ "$(printf "%s\n" "$out" | grep -cE "^(ok|FAIL|skip|cannot-tell) ")" -eq "$listed_total" ]'
extra=$(comm -13 <(printf '%s\n' "$listed") <(printf '%s\n' "$seen") | sort -u | tr '\n' ' ')
want_extra=$(printf '%s\n' $open_rows | sort -u | tr '\n' ' ')
check "...and the only names outside --list are the two open-PR rows it announced" '[ "$extra" = "$want_extra" ]'
for row in $base_rows; do
    check "$row is reported cannot-tell, with its own line" \
          "grep -q '^cannot-tell  $row .*--base $bogus does not resolve' <<<\"\$out\""
done
for row in $open_rows; do
    check "$row does not run at all under --tree-only" '! grep -qE "^(ok|FAIL|cannot-tell) +$row" <<<"$out"'
done
for row in $base_rows $open_rows; do
    check "$row is still a row of the runner (a rename would silently readmit it)" \
          "grep -q '\"$row' scripts/pre-pr-checks.sh && [ -f '$row' ]"
done

# Without the flag the same invocation is a USAGE error, which is the behaviour a person relies on: a mistyped ref must
# not be reported as "could not look".
out2=$(timeout 900 scripts/pre-pr-checks.sh --base "$bogus" --tree-only 2>&1); rc2=$?
check "without --base-optional an unresolvable base is still rc 2" '[ $rc2 -eq 2 ]'
check "...and the message says how to run it deliberately" 'grep -q -- "--base-optional" <<<"$out2"'
# the --tree-only skip lines ARE printed before the base gate (they are announced first), so "nothing ran" means no row
# was executed and no summary was printed -- not that the output was empty.
check "...and no row ran, and no summary was printed" \
      '! grep -qE "^(ok|FAIL|cannot-tell) +tools/" <<<"$out2" && ! grep -qE "^pre-pr-checks: (all|[0-9]+ failed)" <<<"$out2"'

# engine#3150 review: the gpu-hold --strict-warnings decision is computed FROM $base, so `--fetch-base` has to run
# before it or the one run that made the base available still decides that arm against a ref that did not exist yet --
# measured in a faithful shallow checkout: the OFF line printed *before* the fetch and the arm stayed off on exactly the
# PRs that touch `scripts/gpu-hold`. A move, so the arm is about ORDER, and it is a source-order check on purpose: the
# behavioural version needs a clone of this repository with a `main` branch on its remote, which a unit test cannot have
# without the network. (A local `--depth 1` clone of a worktree does NOT substitute: measured, its remote has no `main`
# branch, so `--unshallow` can never produce `origin/main` and the arm would pass for the wrong reason.)
# The anchor is the ANNOUNCEMENT, not a sentence of it: the message covers two arms (the base ref is missing,
# and the base ref resolves while its history does not -- BACKLOG 12-12), so pinning the whole sentence made a
# wording change look like a reordering. This is still the source-order check the arm is about.
fetch_line=$(grep -nE 'fetch-base: .*shallow clone' scripts/pre-pr-checks.sh | head -1 | cut -d: -f1)
touches_line=$(grep -n '^if ! touches=' scripts/pre-pr-checks.sh | head -1 | cut -d: -f1)
check "--fetch-base is placed before the strict-warnings decision (order is the fix)" \
      '[ -n "$fetch_line" ] && [ -n "$touches_line" ] && [ "$fetch_line" -lt "$touches_line" ]'
# ...and with a base that resolves, the flag changes nothing: the control for the control.
check "--fetch-base on a full clone with a real base prints no fetch line" \
      '! grep -q "fetch-base:" <<<"$(bash scripts/pre-pr-checks.sh --base origin/main --base-optional --fetch-base --list --tree-only 2>&1)"'

if [ $fail -eq 0 ]; then echo "pre_pr_checks_modes: ok"; fi
exit $fail
