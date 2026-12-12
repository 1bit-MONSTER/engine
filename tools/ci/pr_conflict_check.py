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

`BLOCKED` is the second shape of the same defect, and it is the one this row used to pass over: `protect-main`
(ruleset 23838946) sets `required_review_thread_resolution: true`, so one open conversation -- usually
`github-code-quality`'s "Empty except" -- refuses the merge while every check stays green, and `MERGEABLE/BLOCKED` is
the only trace. A lane reads BLOCKED, sees a green list, and waits. This row now names the threads (the same GraphQL
read `pr_review_threads_check` uses, shared rather than re-derived): with the count and each `path:line author: text`
under `--advisory` it is a warning before a PR is opened, and without it a red row that says why. When BLOCKED has no
unresolved thread behind it, the row says so and returns 2 -- a required check or a dismissed review is not something
this tool can name, and guessing there is exactly the failure being fixed.

Exit: 0 mergeable (or no open PR for this branch); 1 CONFLICTING/DIRTY or BLOCKED by unresolved review thread(s);
2 CANNOT TELL (no gh, no network, GitHub has not computed mergeability yet, or BLOCKED for a reason this row cannot
name). With --advisory, 1 becomes 0 (a warning, not a gate on another lane's PR) and 2 becomes 77, which
scripts/pre-pr-checks.sh counts as a skip.

    tools/ci/pr_conflict_check.py --advisory
    tools/ci/pr_conflict_check.py --pr 4252 --advisory
    tools/ci/pr_conflict_check.py --self-test
"""
import argparse
import json
import os
import subprocess
import sys

EXIT_OK, EXIT_CONFLICT, EXIT_CANNOT_TELL = 0, 1, 2

FIELDS = "number,title,state,mergeable,mergeStateStatus,headRefName,url"

def _threads_tool():
    """`pr_review_threads_check` from this directory: one GraphQL read and one describer for the whole tree.

    Imported here rather than reimplemented, because a second copy of the query is a second place for the page-short
    and cannot-tell rules to rot. tools/ci is on sys.path when either runs as a script; the insert covers an import
    from anywhere else.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import pr_review_threads_check as t  # noqa: PLC0415 - after the sys.path insert, deliberately
    return t


def repo_from_url(url):
    """`owner/name` from a PR url, or None. `gh pr view --json url` is the only field that names the repository."""
    parts = (url or "").split("/")
    if len(parts) >= 5 and parts[2] in ("github.com", "www.github.com"):
        return f"{parts[3]}/{parts[4]}"
    return None


def gh_graphql_call(payload, token=None, endpoint=None):  # noqa: ARG001 - the shape read_threads() calls
    """One GraphQL POST through `gh api graphql`, so this row uses the same credentials as the rest of the tool."""
    t = _threads_tool()
    cmd = ["gh", "api", "graphql", "-f", f"query={t.QUERY}",
           "-F", f"owner={payload['owner']}", "-F", f"name={payload['name']}",
           "-F", f"pr={payload['pr']}", "-F", f"first={payload['first']}"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip()[:300] or f"gh exited {p.returncode}")
    try:
        return json.loads(p.stdout)
    except ValueError as e:
        raise RuntimeError(f"gh printed unreadable JSON: {e}")


def read_blocking_threads(pr):
    """(nodes, error) for the PR's unresolved review threads; nodes is None when they could not be read.

    None and [] are different answers -- "unknown" and "none" -- and BLOCKED must not be reported as clean on the first.

    Never raises: a BLOCKED PR is still worth reporting when the thread read fails, and the caller prints the error.
    """
    repo = repo_from_url(pr.get("url"))
    if repo is None:
        return None, "the PR carries no github.com url to name its repository"
    try:
        nodes = _threads_tool().read_threads(pr.get("number"), repo, "gh-cli", call=gh_graphql_call)
    except Exception as e:  # noqa: BLE001 - CannotTell, RuntimeError, and anything gh raises all mean "not read"
        return None, str(e)[:300]
    return [t for t in nodes if not t.get("isResolved")], None


def verdict(pr, threads=None, thread_error=None):
    """(code, message) for one `gh pr view --json ...` object, or None for "no PR".

    Pure so the self-test can assert GitHub's states without a network; `threads`/`thread_error` are what the caller
    read for a BLOCKED PR (see read_blocking_threads); threads=None means not read, [] means read and none.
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
    if state == "BLOCKED":
        head = f"#{number} is BLOCKED ({mergeable}/{state})"
        if thread_error is not None:
            return EXIT_CANNOT_TELL, (
                f"{head} and its review threads could not be read ({thread_error}): `required_review_thread_resolution` "
                "is on, so an open conversation is the usual reason and this row cannot rule it in or out. Rerun with a "
                "working `gh auth`, or read the threads on the PR page."
            )
        if threads is None:
            return EXIT_CANNOT_TELL, f"{head}; its review threads were not read, so this row cannot say why."
        if threads:
            named = "\n".join(_threads_tool().describe(t) for t in threads)
            return EXIT_CONFLICT, (
                f"{head} by {len(threads)} unresolved review thread(s) -- no check reports this, so every row can be "
                f"green while the merge is refused:\n{named}\n"
                "  The author resolves them on the PR page (`Resolve conversation`); a reviewer does not push to the "
                "branch. Resolving fires no event, so the PR's checks do not re-run -- the merge goes through on the "
                "next attempt, not on a green row."
            )
        return EXIT_CANNOT_TELL, (
            f"{head} with no unresolved review thread: a required check is red, or a review was dismissed. This row "
            "names the thread case only; read the checks list and the review timeline for the rest."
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

    # BLOCKED: the fixture that used to assert EXIT_OK ("not a conflict") now has to name its threads. The cases are
    # deliberately different answers -- unresolved, none, and not read -- because they are different jobs for whoever
    # reads the row.
    blocked = {"number": 7, "state": "OPEN", "mergeable": "MERGEABLE", "mergeStateStatus": "BLOCKED",
               "url": "https://github.com/1bit-MONSTER/engine/pull/7"}
    thread = {"isResolved": False, "isOutdated": False, "path": "tools/x.py", "line": 3,
              "comments": {"nodes": [{"author": {"login": "github-code-quality"}, "body": "Unused local variable"}]}}

    def say(label, cond):
        nonlocal fails
        print(f"{'ok  ' if cond else 'FAIL'}  {label}")
        fails += 0 if cond else 1

    code, msg = verdict(blocked, threads=[thread])
    say("BLOCKED with an unresolved thread is a finding, not a clean row", code == EXIT_CONFLICT)
    say("  ... and it names where the thread is", f"tools/x.py:3" in msg)
    say("  ... and who wrote it", "github-code-quality" in msg)
    code, msg = verdict(blocked)
    say("BLOCKED with the threads unread is cannot-tell, never clean", code == EXIT_CANNOT_TELL and "not read" in msg)
    code, msg = verdict(blocked, threads=[])
    say("BLOCKED with no unresolved thread says so instead of guessing",
        code == EXIT_CANNOT_TELL and "no unresolved review thread" in msg)
    code, msg = verdict(blocked, thread_error="gh exited 4")
    say("a thread read that failed is cannot-tell and carries the reason",
        code == EXIT_CANNOT_TELL and "gh exited 4" in msg)
    for want, url in (("1bit-MONSTER/engine", "https://github.com/1bit-MONSTER/engine/pull/7"),
                      (None, "https://example.com/a/b/pull/7"), (None, "")):
        say(f"repo_from_url({url!r}) -> {want!r}", repo_from_url(url) == want)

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
    threads, thread_error = None, None
    if pr is not None and pr.get("mergeStateStatus") == "BLOCKED":
        # Only on BLOCKED: every other state is answerable without a GraphQL round-trip, and a pre-pr row that calls
        # the API on every run is a row a lane turns off.
        threads, thread_error = read_blocking_threads(pr)
    code, msg = verdict(pr, threads, thread_error)
    if a.advisory:
        if code == EXIT_CONFLICT:
            why = ("the author resolves them; it is not a gate on someone else's PR"
                   if "unresolved review thread" in msg else "advisory: not a gate on someone else's PR")
            print(f"warning: {msg} ({why})")
            return 0
        print(f"pr_conflict_check: {msg}")
        return 77 if code == EXIT_CANNOT_TELL else 0
    print(msg)
    return code


if __name__ == "__main__":
    sys.exit(main())
