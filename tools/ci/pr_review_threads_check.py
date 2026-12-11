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
"""pr_review_threads_check: an unresolved review thread blocks a merge without turning any check red.

Exit: 0 nothing unresolved; 1 unresolved thread(s) -- the merge is blocked until they are resolved; 2 CANNOT TELL --
no token, an unreadable response, or a page too short to trust. A 0 means the threads were read.

`protect-main` is a repository **ruleset**, not branch protection (`GET /branches/main/protection` answers "Branch not
protected"), and its `pull_request` rule sets `required_review_thread_resolution: true` with
`required_approving_review_count: 0`. The consequence is a state with no owner: a PR whose every check is green and that
carries an APPROVE verdict still sits at `MERGEABLE/BLOCKED`, and nothing in the checks list says why. The blocking thread
is usually `github-code-quality`'s "Empty except" or "Unused local variable" -- the author's one-line fix -- so the cost is
not the fix but the hours between "approved" and "someone noticed".

This tool makes that state visible where authors look: it prints every unresolved thread (path, line, author, first line of
the body) and exits 1 while any remain, so the row is red for the reason the PR cannot merge. It never resolves anything:
a reviewer does not push to a PR branch, and hiding a thread is the author's call.

Live cases when this was written: #4213 (1 unresolved), #4137 (3), #4125 (2) -- all three mergeable otherwise, none of them
blocked by a check. Diagnosed by hand each time with a `reviewThreads{isResolved}` query; this is that query as a row.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

EXIT_CLEAN, EXIT_FINDING, EXIT_CANNOT_TELL = 0, 1, 2
PAGE = 100          # GraphQL `first:`; a PR with more threads than this is reported as cannot-tell, never as clean

QUERY = """
query($owner: String!, $name: String!, $pr: Int!, $first: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $pr) {
      number
      title
      mergeStateStatus
      reviewThreads(first: $first) {
        totalCount
        nodes {
          isResolved
          isOutdated
          path
          line
          comments(first: 1) {
            nodes { author { login } body }
          }
        }
      }
    }
  }
}
"""


class CannotTell(Exception):
    """The threads could not be read -- which is NOT the same answer as "none are unresolved"."""


def fetch(payload, token, endpoint="https://api.github.com/graphql"):
    """POST the GraphQL query. Split out so --self-test can run with no network and no token."""
    body = json.dumps({"query": QUERY, "variables": payload}).encode()
    req = urllib.request.Request(endpoint, data=body, method="POST",
                                 headers={"Authorization": f"bearer {token}",
                                          "Content-Type": "application/json",
                                          "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raise CannotTell(f"the GraphQL call answered HTTP {e.code}: {e.read()[:200].decode(errors='replace')}")
    except (urllib.error.URLError, TimeoutError) as e:
        raise CannotTell(f"the GraphQL call did not complete: {e}")


def read_threads(pr, repo, token, call=fetch):
    """The PR's review threads, or CannotTell. Raises rather than returning an empty list nobody can distinguish."""
    if "/" not in repo:
        raise CannotTell(f"--repo must be owner/name, not {repo!r}")
    owner, name = repo.split("/", 1)
    doc = call({"owner": owner, "name": name, "pr": int(pr), "first": PAGE}, token)
    if not isinstance(doc, dict):
        raise CannotTell(f"the GraphQL answer was {type(doc).__name__}, not an object")
    if doc.get("errors"):
        raise CannotTell(f"the GraphQL call returned errors: {json.dumps(doc['errors'])[:300]}")
    try:
        thread_list = doc["data"]["repository"]["pullRequest"]["reviewThreads"]
    except (KeyError, TypeError):
        raise CannotTell("the answer carries no pullRequest.reviewThreads (a private repo and a bad token look the same)")
    nodes = thread_list.get("nodes") or []
    if thread_list.get("totalCount", len(nodes)) > len(nodes):
        raise CannotTell(f"{thread_list['totalCount']} threads but only {len(nodes)} came back: the page is short, so "
                         f"the answer is not complete")
    return nodes


def unresolved(nodes):
    return [t for t in nodes if not t.get("isResolved")]


def describe(thread):
    """One line per thread: where, who, and the first line of what it says."""
    body = ((thread.get("comments") or {}).get("nodes") or [{}])[0]
    who = ((body.get("author") or {}).get("login")) or "?"
    text = (body.get("body") or "").strip().splitlines()
    first = text[0][:110] if text else "(no body)"
    where = thread.get("path") or "(no path)"
    line = thread.get("line")
    at = f"{where}:{line}" if line else where
    stale = " [outdated diff]" if thread.get("isOutdated") else ""
    return f"  {at}{stale}  {who}: {first}"


def main(argv):
    ap = argparse.ArgumentParser(description="list a PR's unresolved review threads, which block a merge without failing a check")
    ap.add_argument("--pr", type=int, help="pull request number")
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""), help="owner/name (default $GITHUB_REPOSITORY)")
    ap.add_argument("--token", default=os.environ.get("GITHUB_TOKEN", os.environ.get("GH_TOKEN", "")),
                    help="API token (default $GITHUB_TOKEN, then $GH_TOKEN)")
    ap.add_argument("--advisory", action="store_true", help="print the threads but exit 0 when there are some")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--self-test", action="store_true", help="run the fixtures; no network, no token")
    args = ap.parse_args(argv[1:])

    if args.self_test:
        return self_test()
    if args.pr is None:
        print("pr_review_threads_check: --pr is required (the merge state of a number)", file=sys.stderr)
        return EXIT_CANNOT_TELL
    if not args.token:
        print("pr_review_threads_check: no token: set GITHUB_TOKEN or GH_TOKEN, or pass --token. "
              "Without one the threads cannot be read, so this is cannot-tell rather than a pass.", file=sys.stderr)
        return EXIT_CANNOT_TELL

    try:
        nodes = read_threads(args.pr, args.repo, args.token)
    except CannotTell as e:
        print(f"pr_review_threads_check: {e}", file=sys.stderr)
        return EXIT_CANNOT_TELL

    open_threads = unresolved(nodes)
    if args.json:
        print(json.dumps({"pr": args.pr, "repo": args.repo, "unresolved": len(open_threads),
                          "threads": [{"path": t.get("path"), "line": t.get("line"),
                                       "outdated": bool(t.get("isOutdated")),
                                       "author": (((t.get("comments") or {}).get("nodes") or [{}])[0].get("author") or {}).get("login")}
                                      for t in open_threads]}, indent=1))
    elif not open_threads:
        print(f"#{args.pr}: no unresolved review threads ({len(nodes)} thread(s) on the PR, all resolved) -- as of this "
              f"run: a thread posted after it is not in this answer, and the row does not re-run when one is resolved")
    else:
        print(f"#{args.pr}: {len(open_threads)} unresolved review thread(s) of {len(nodes)} -- the merge stays BLOCKED "
              f"until each is resolved, which no check reports (as of this run):")
        for t in open_threads:
            print(describe(t))
        print("  The author resolves them on the PR page (a reviewer cannot push to the branch); "
              "the blocking one is usually a one-line fix plus Resolve conversation. "
              "Resolving a thread fires no event, so this row goes green on the next push, not on the resolve.")

    if open_threads and not args.advisory:
        return EXIT_FINDING
    return EXIT_CLEAN


def self_test():
    """Fixtures: a clean PR, an unresolved one, an outdated one, a short page, and the cannot-tell cases."""
    global read_threads
    ok = []

    def one(name, cond):
        ok.append((name, bool(cond)))

    def node(resolved, path="tools/x.py", line=3, who="github-code-quality", body="Unused local variable", outdated=False):
        return {"isResolved": resolved, "isOutdated": outdated, "path": path, "line": line,
                "comments": {"nodes": [{"author": {"login": who}, "body": body}]}}

    def answer(nodes, total=None):
        return {"data": {"repository": {"pullRequest": {"reviewThreads": {
            "totalCount": len(nodes) if total is None else total, "nodes": nodes}}}}}

    def call_for(doc):
        def call(payload, token, endpoint=None):
            if isinstance(doc, Exception):
                raise doc
            return doc
        return call

    nodes = read_threads(1, "o/r", "t", call_for(answer([node(True), node(False)])))
    one("a resolved thread is not reported", len(unresolved(nodes)) == 1)
    one("an unresolved thread is", unresolved(nodes)[0]["path"] == "tools/x.py")
    one("the fixture answer parses before the assertions above", len(nodes) == 2)

    line = describe(node(False))
    one("one line carries where, who and what", "tools/x.py:3" in line and "github-code-quality" in line
        and "Unused local variable" in line)
    one("an outdated thread is marked", "[outdated diff]" in describe(node(False, outdated=True)))
    one("a thread with no body still prints", "(no body)" in describe({"isResolved": False, "path": "p", "line": 1,
                                                                       "comments": {"nodes": []}}))

    # The cannot-tell shapes must raise, not return an empty list.
    for name, doc in (("a short page raises", answer([node(False)], total=5)),
                      ("graphql errors raise", {"errors": [{"message": "Bad credentials"}], "data": None}),
                      ("a bodiless answer raises", {"data": {"repository": {"pullRequest": None}}})):
        try:
            read_threads(1, "o/r", "t", call_for(doc))
            one(name, False)
        except CannotTell:
            one(name, True)

    try:
        read_threads(1, "not-a-repo", "t", call_for(answer([])))
        one("a repo without owner/name raises", False)
    except CannotTell:
        one("a repo without owner/name raises", True)

    try:
        read_threads(1, "o/r", "t", call_for(CannotTell("no network")))
        one("a transport failure raises", False)
    except CannotTell:
        one("a transport failure raises", True)

    # Exit codes through main(), with the network stubbed out at the module boundary.
    real = read_threads
    try:
        read_threads = lambda pr, repo, token, call=fetch: []                      # noqa: E731
        one("main is 0 when nothing is unresolved", main(["x", "--pr", "1", "--repo", "o/r", "--token", "t"]) == 0)
        read_threads = lambda pr, repo, token, call=fetch: [node(False)]           # noqa: E731
        one("main is 1 when a thread is unresolved", main(["x", "--pr", "1", "--repo", "o/r", "--token", "t"]) == 1)
        one("--advisory turns the finding into 0",
            main(["x", "--pr", "1", "--repo", "o/r", "--token", "t", "--advisory"]) == 0)
        read_threads = lambda pr, repo, token, call=fetch: (_ for _ in ()).throw(CannotTell("nope"))   # noqa: E731
        one("main is 2 when the threads cannot be read",
            main(["x", "--pr", "1", "--repo", "o/r", "--token", "t"]) == 2)
        one("main is 2 without a token", main(["x", "--pr", "1", "--repo", "o/r", "--token", ""]) == 2)
        one("main is 2 without a PR number", main(["x", "--repo", "o/r", "--token", "t"]) == 2)
    finally:
        read_threads = real

    failed = [n for n, good in ok if not good]
    for n, good in ok:
        print(f"{'ok  ' if good else 'FAIL'}  {n}")
    print(f"pr_review_threads_check self-test: {len(ok) - len(failed)}/{len(ok)} passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
