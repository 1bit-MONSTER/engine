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
"""pr_conflict_check: a CONFLICTING PR gets NO pull_request workflow runs.

GitHub builds the merge commit before it dispatches a `pull_request` workflow. When the PR is dirty it cannot, so it
creates no run at all: no queued job, no failed check, no "skipped" row -- just an empty check list. That reads inside
a lane as "CI has not started yet", and on a reviewer's page as "no checks", which is the one shape neither of them
looks at twice. The first fix is a rebase; this row says so before a lane waits on a run that does not exist.

Exit: 0 mergeable (or no open PR for this branch); 1 CONFLICTING/DIRTY; 2 CANNOT TELL (no gh, no network, or GitHub
has not computed mergeability yet). With --advisory, 1 becomes 0 (a warning, not a gate on another lane's PR) and 2
becomes 77, which scripts/pre-pr-checks.sh counts as a skip.

    tools/ci/pr_conflict_check.py --advisory
    tools/ci/pr_conflict_check.py --pr 4252 --advisory
    tools/ci/pr_conflict_check.py --self-test
"""
import argparse
import json
import subprocess
import sys

EXIT_OK, EXIT_CONFLICT, EXIT_CANNOT_TELL = 0, 1, 2

FIELDS = "number,title,state,mergeable,mergeStateStatus,headRefName"


def verdict(pr):
    """(code, message) for one `gh pr view --json ...` object, or None for "no PR".

    Pure so the self-test can assert GitHub's states without a network.
    """
    if pr is None:
        return EXIT_OK, "no open pull request for this branch"
    number = pr.get("number", "?")
    if pr.get("state", "OPEN") != "OPEN":
        return EXIT_OK, f"#{number} is {pr.get('state')}, not an open PR"
    mergeable = pr.get("mergeable", "UNKNOWN")
    state = pr.get("mergeStateStatus", "UNKNOWN")
    if mergeable == "CONFLICTING" or state == "DIRTY":
        return EXIT_CONFLICT, (
            f"#{number} is CONFLICTING ({mergeable}/{state}): GitHub creates NO pull_request workflow runs for a "
            "conflicted PR, so an empty check list is not a pass. Rebase onto main before trusting CI; run "
            "`git merge-tree --write-tree origin/main HEAD` to see the conflicting files."
        )
    if mergeable == "UNKNOWN" or state == "UNKNOWN":
        return EXIT_CANNOT_TELL, (
            f"#{number}: GitHub has not computed mergeability yet ({mergeable}/{state}); retry in a few seconds, "
            "and do not read the empty check list as green."
        )
    return EXIT_OK, f"#{number}: {mergeable}/{state}"


def read_pr(pr_number=None):
    """The PR object for `pr_number`, or for the current branch when omitted; raises RuntimeError when gh cannot tell."""
    cmd = ["gh", "pr", "view"] + ([str(pr_number)] if pr_number is not None else []) + ["--json", FIELDS]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"cannot run gh: {e}")
    if p.returncode != 0:
        err = (p.stderr or p.stdout).strip()
        if "no pull requests found" in err.lower() or "no open pull request" in err.lower():
            return None
        raise RuntimeError(err[:300] or f"gh exited {p.returncode}")
    try:
        return json.loads(p.stdout)
    except ValueError as e:
        raise RuntimeError(f"gh printed unreadable JSON: {e}")


def self_test():
    fails = 0

    def chk(label, pr, want):
        nonlocal fails
        got, msg = verdict(pr)
        if got == want:
            print(f"ok   {label} -> {got} ({msg})")
        else:
            print(f"FAIL {label}: got {got}, want {want} ({msg})")
            fails += 1

    chk("no PR", None, EXIT_OK)
    chk("conflicting/dirty", {"number": 7, "state": "OPEN", "mergeable": "CONFLICTING", "mergeStateStatus": "DIRTY"},
        EXIT_CONFLICT)
    chk("mergeable but dirty state", {"number": 7, "state": "OPEN", "mergeable": "MERGEABLE", "mergeStateStatus": "DIRTY"},
        EXIT_CONFLICT)
    chk("clean", {"number": 7, "state": "OPEN", "mergeable": "MERGEABLE", "mergeStateStatus": "CLEAN"}, EXIT_OK)
    chk("blocked by a review thread is not a conflict",
        {"number": 7, "state": "OPEN", "mergeable": "MERGEABLE", "mergeStateStatus": "BLOCKED"}, EXIT_OK)
    chk("unstable is not a conflict",
        {"number": 7, "state": "OPEN", "mergeable": "MERGEABLE", "mergeStateStatus": "UNSTABLE"}, EXIT_OK)
    chk("mergeability not computed yet", {"number": 7, "state": "OPEN", "mergeable": "UNKNOWN",
                                          "mergeStateStatus": "UNKNOWN"}, EXIT_CANNOT_TELL)
    chk("mergeable unknown, state known", {"number": 7, "state": "OPEN", "mergeable": "UNKNOWN",
                                             "mergeStateStatus": "CLEAN"}, EXIT_CANNOT_TELL)
    chk("mergeable known, state unknown", {"number": 7, "state": "OPEN", "mergeable": "MERGEABLE",
                                             "mergeStateStatus": "UNKNOWN"}, EXIT_CANNOT_TELL)
    chk("conflicting with an unknown state", {"number": 7, "state": "OPEN", "mergeable": "CONFLICTING",
                                                "mergeStateStatus": "UNKNOWN"}, EXIT_CONFLICT)
    chk("closed PR", {"number": 7, "state": "CLOSED", "mergeable": "CONFLICTING", "mergeStateStatus": "DIRTY"}, EXIT_OK)
    print("pr_conflict_check self-test: %s" % ("ok" if fails == 0 else f"{fails} failure(s)"))
    return EXIT_OK if fails == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pr", type=int, help="PR number (default: the current branch's PR)")
    ap.add_argument("--advisory", action="store_true", help="1 -> 0 (warning), 2 -> 77 (pre-pr skip)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    try:
        pr = read_pr(a.pr)
    except RuntimeError as e:
        print(f"pr_conflict_check: cannot tell: {e}", file=sys.stderr)
        return 77 if a.advisory else EXIT_CANNOT_TELL
    code, msg = verdict(pr)
    if a.advisory:
        print(f"{'warning' if code == EXIT_CONFLICT else 'pr_conflict_check'}: {msg}"
              + (" (advisory: not a gate on someone else's PR)" if code == EXIT_CONFLICT else ""))
        return 0 if code == EXIT_CONFLICT else (77 if code == EXIT_CANNOT_TELL else 0)
    print(msg)
    return code


if __name__ == "__main__":
    sys.exit(main())
