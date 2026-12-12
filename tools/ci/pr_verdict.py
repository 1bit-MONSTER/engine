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
"""Post a PR verdict that the fleet's tooling can read, and refuse the four ways it goes wrong.

Every lane shares one GitHub account, and a verdict is the fleet's unit of review. Four failures cost time on
2026-11-15/16, each measured, and each is a refusal here rather than a review afterwards:

  1. **A pending review blocks everyone.** GitHub allows one PENDING review per user per PR. Another lane's draft
     rejects every post with "User can only have one pending review per pull request", and a lane that does not
     know the rule reads it as a transient error. `--check` names the pending id to clear.
  2. **A verdict must name the head it is about.** `pr_review_queue` matches the 7-hex head in the first line, so a
     body starting "VERDICT: READY" is invisible and the PR stays in the queue: measured twice.
  3. **A stale body reviews the previous head.** Branches moved under me twice in one night; the body's sha must be
     the current head, or the verdict is about code that is gone.
  4. **An issue comment is not a review.** `gh pr view --json comments` lists issue comments only, so a posted
     review looks like a failure and gets posted twice: measured once, and the duplicate cannot be deleted.

Usage:
    tools/ci/pr_verdict.py --check REPO PR                 # pending review? head? verdicted at this head?
    tools/ci/pr_verdict.py --post REPO PR BODY_FILE VERDICT [--dry-run] [--as-comment]

`--as-comment` posts the verdict as an issue comment instead of a review. It exists because a PENDING review from
another lane blocks every review post on that PR (failure 1), and pr_review_queue reads the sha-first verdict from
*both* lists -- so a comment is a verdict when a review cannot be posted. Measured 2026-11-16: a peer's draft
blocked #2612's verdict, and the only way through was to post it by hand.

`--post` refuses (exit 2) when the body's first line does not carry the current head, or when a pending review
exists; it posts and then re-reads to prove the review landed with this head in it.
"""

import argparse
import json
import re
import subprocess
import sys

HEAD_RE = re.compile(r"\b([0-9a-f]{7,40})\b")
# The merge gate's own reader (~/lb/verdict_sweep.py STRICT, ~/lb/pr-scan.py): `VERDICT at <sha>: <STATE>` at the start
# of a line, nothing before it -- no `## ` heading, no state before the sha. A body this tool accepts must be one the
# gate counts, or the tool is one more way to post an invisible verdict (review of #2620).
GATE_RE = re.compile(r"^VERDICT at `?([0-9a-f]{7,40})`?:?\s*(READY|CHANGES|NOT READY)")
# engine#3848 (orchestrator 2026-12-11 ~22:00 AST, "the standard is `**APPROVE at <sha8>**` as the comment's first
# line (the merge watcher reads it)"): the gate also accepts the shape the reviewers actually post, so the two readers
# of one convention stop disagreeing. The head is still required and still captured, so a line that says "APPROVE at
# 87 % coverage" or "approved at 12:30" is not a verdict; the bold markers are optional because some lanes post plain.
# Same semantics as `pr_review_queue._KIND_AT` (which reads the declared shape for the queue, engine#3848 12-11): the
# kind must START the line apart from decoration (`**`, `-`, spaces), the head follows the word "at", and a kind inside
# an inline code span is a QUOTATION, not a verdict -- counted backticks, not guessed, exactly as that file does it.
GATE_AT_RE = re.compile(r"^[^A-Za-z0-9\n]*(APPROVE|CHANGES|NOT READY|READY)\b[ \t]+at[ \t]+`?([0-9a-f]{7,40})",
                        re.MULTILINE)
GATE_RE_LINES = re.compile(GATE_RE.pattern, re.M)
GATE_AT_RE_LINES = re.compile(GATE_AT_RE.pattern, re.M)


def gate_match(line):
    """(sha, kind) from a gate-readable verdict line in EITHER shape, else None.

    `VERDICT at <sha>: READY` (the canonical form this tool writes) and `**APPROVE at <sha>**` (the standard the fleet
    tells reviewers to post). One function so `first_line_sha`, `verdicted_at` and `--post`'s own validation cannot drift
    apart -- they each used `GATE_RE.match` before, which is how the second shape stayed invisible to all three.
    """
    m = GATE_RE.match(line)
    if m:
        return m.group(1), m.group(2)
    # ONE string for the match and the backtick count (review of #4308): the first version matched the stripped
    # text and counted backticks in the unstripped one, so two spaces of indentation turned a bold-wrapped code
    # span -- a lane quoting the format -- into a merge-eligible APPROVE.
    stripped = line.strip()
    a = GATE_AT_RE.match(stripped)
    if a and stripped.count("`", 0, a.start(1)) % 2 == 0:
        kind = a.group(1).upper()
        return a.group(2), ("READY" if kind == "APPROVE" else kind)
    return None
# NOT READY first: it contains READY, so a substring test in any other order reads it as READY (review of #2607).
VERDICTS = ("NOT READY", "READY", "CHANGES")


def first_line_sha(body):
    """The head a verdict is about: the sha of a gate-readable FIRST line (`VERDICT at <sha>: ...`), else any 7-40 hex
    run in that line (so a malformed line can still be told apart from a stale one)."""
    first = body.splitlines()[0] if body.strip() else ""
    g = gate_match(first)
    if g:
        return g[0]
    m = HEAD_RE.search(first)
    return m.group(1) if m else None


# whole words, NOT READY first: "READYs" in "(abc1234 has its READYs)" is not a verdict, and NOT READY is not READY
VERDICT_RE = re.compile(r"\b(NOT READY|READY|CHANGES)\b")


def verdict_in_first_line(body):
    first = body.splitlines()[0] if body.strip() else ""
    m = VERDICT_RE.search(first)
    return m.group(1) if m else None


def classify(body, head, verdict=None):
    """(ok, reason) for a body against a head -- pure, so the self-test can drive every case.

    `verdict`, when given, is the VERDICT argument of --post: a body whose first line says something else is refused,
    because that mismatch is exactly the mistake the argument exists to catch (review of #2607)."""
    if not body.strip():
        return False, "empty body"
    sha = first_line_sha(body)
    if sha is None:
        return False, "the first line names no head: pr_review_queue matches the 7-hex there and will not see this"
    if not head.startswith(sha) and not sha.startswith(head[:7]):
        return False, f"the first line names {sha}, the head is {head[:7]}: this would review code that is gone"
    if verdict_in_first_line(body) is None:
        return False, f"the first line names no verdict ({', '.join(VERDICTS)}); a reader cannot tell what it says"
    first = body.splitlines()[0]
    g = gate_match(first)
    if g is None:
        return False, ("the first line is neither `VERDICT at <sha>: READY|CHANGES|NOT READY` nor the fleet standard "
                       "`**APPROVE at <sha8>**` (or `**CHANGES at <sha8>**`): the gate reads those two shapes only")
    said = g[1]
    if verdict is not None and said != verdict:
        return False, f"the first line says {said}, the VERDICT argument is {verdict}"
    return True, "ok"


def pending_ids(reviews):
    """Ids of PENDING reviews from a /pulls/N/reviews payload: the ones that block every other lane's post."""
    return [r["id"] for r in reviews if r.get("state") == "PENDING"]


def verdicted_at(reviews_and_comments, head):
    """Whether any review or issue comment is a verdict about this head: its FIRST line names the head and a verdict.

    Anywhere-in-the-body matching counted a "**Not a verdict** (abc1234 has its READYs)" note as a verdict, and the
    post's read-back passed on any older one (review of #2616); the first line is also what pr_review_queue reads."""
    # Mirrors the gate: any line of the body that is a gate-readable verdict about this head. (A reply that QUOTES such a
    # line counts here exactly as it does for the gate -- which is the reason not to quote one.)
    for x in reviews_and_comments:
        # Line by line through gate_match, so BOTH shapes carry the code-span rule (review of #4308): the first
        # version scanned the declared shape with a bare regex here, so a comment QUOTING the format verdicted the
        # head while `pr_review_queue.declared_verdict` said nobody had reviewed it.
        for line in (x.get("body") or "").splitlines():
            g = gate_match(line)
            if g and (head.startswith(g[0]) or g[0].startswith(head[:7])):
                return True
    return False


def read_back_ok(obj, head, verdict, kind):
    """(ok, reason) for the ONE object a post returned, read again by its id -- pure, for the self-test.

    Proof that THIS post landed, not that some verdict exists: the body read back must classify as the verdict that
    was posted, and a review must be attached to the head it is about (`commit_id`)."""
    if not obj or "id" not in obj:
        return False, f"the {kind} could not be read back by id"
    ok, why = classify(obj.get("body") or "", head, verdict)
    if not ok:
        return False, f"the {kind} read back does not say it: {why}"
    if kind == "review" and (obj.get("commit_id") or "") != head:
        return False, f"the review is attached to {(obj.get('commit_id') or '?')[:7]}, not the head {head[:7]}"
    return True, "ok"


def gh(*args):
    p = subprocess.run(["gh", *args], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def api_json(path):
    rc, out, err = gh("api", path)
    if rc != 0:
        print(f"pr_verdict: cannot read {path}: {err.strip()[:120]}", file=sys.stderr)
        return None
    return json.loads(out)


def do_check(repo, pr):
    head = (api_json(f"repos/{repo}/pulls/{pr}") or {}).get("head", {}).get("sha", "")
    if not head:
        return 2
    reviews = api_json(f"repos/{repo}/pulls/{pr}/reviews?per_page=100") or []
    comments = api_json(f"repos/{repo}/issues/{pr}/comments?per_page=100") or []
    print(f"head {head[:7]}")
    pend = pending_ids(reviews)
    if pend:
        print(f"PENDING review(s) {pend}: every lane's post to this PR will be rejected until they are cleared")
        print("  post with --as-comment (pr_review_queue reads comments too); the draft belongs to the lane that opened it")
    verdict_seen = verdicted_at(reviews + comments, head)
    print(f"verdicted at this head: {'yes' if verdict_seen else 'NO'}")
    if not verdict_seen:
        note = declared_shape_note(head, reviews + comments)
        if note:
            for line in note:
                print(f"  note: {line}")
    return 0


def declared_shape_note(head, items):
    """Why this gate answered NO although a human approved: the declared shape, and how to make it readable.

    The fleet brief tells reviewers to write `**APPROVE at <sha8>**`.  This gate does not read that shape by design --
    a merge gate that accepts prose can be approved by mistake -- so a lane that sees `NO` on a PR a human approved
    reads it as a merge-watcher bug and re-pings the reviewer.  Measured 12-11: 23 open PRs were approved in that
    shape and unreadable here.  Prints the shape it DID find; the verdict itself is unchanged.
    """
    try:
        from pr_review_queue import declared_verdict          # the queue's reader: one vocabulary, not two readers
    except Exception:                                          # not importable when run from elsewhere
        return None
    for item in items:
        found = declared_verdict(item.get("body") or "")
        if found and (head.startswith(found[1]) or found[1].startswith(head[:7])):
            return [f"this head carries `{found[0]} at {found[1]}` in the declared reviewer shape, which this gate "
                    f"does not read (deliberately: a merge gate that accepts prose can be approved by mistake)",
                    f"to make it readable, post the verdict through `tools/ci/pr_verdict.py --post <repo> <pr> "
                    f"VERDICT --verdict READY --as-comment`, or add a line `VERDICT at {head[:7]}: READY`"]
    return None


def do_post(repo, pr, body_file, verdict, dry_run, as_comment=False):
    head = (api_json(f"repos/{repo}/pulls/{pr}") or {}).get("head", {}).get("sha", "")
    if not head:
        return 2
    try:
        with open(body_file, encoding="utf-8") as f:
            body = f.read()
    except OSError as e:
        print(f"pr_verdict: {e}", file=sys.stderr)
        return 2
    ok, why = classify(body, head, verdict)
    if not ok:
        print(f"pr_verdict: refusing to post: {why}", file=sys.stderr)
        return 2
    pend = pending_ids(api_json(f"repos/{repo}/pulls/{pr}/reviews?per_page=100") or [])
    if pend and not as_comment:
        print(f"pr_verdict: refusing to post: pending review(s) {pend} block it "
              f"(pass --as-comment, which pr_review_queue also reads; the draft is another lane's work and is "
              f"theirs to submit or delete)", file=sys.stderr)
        return 2
    if dry_run:
        how = "comment" if as_comment else "review"
        print(f"would post {verdict} about {head[:7]} to {repo}#{pr} as a {how}")
        return 0
    # Post through the REST API so the result carries the new object's id, and a review is pinned to `head` by
    # commit_id (gh pr review attaches to whatever the head is at that moment).
    kind = "comment" if as_comment else "review"
    if as_comment:
        rc, out, err = gh("api", "-X", "POST", f"repos/{repo}/issues/{pr}/comments", "-F", f"body=@{body_file}")
    else:
        rc, out, err = gh("api", "-X", "POST", f"repos/{repo}/pulls/{pr}/reviews", "-f", "event=COMMENT",
                          "-f", f"commit_id={head}", "-F", f"body=@{body_file}")
    if rc != 0:
        print(f"pr_verdict: post failed: {(err or out).strip()[:200]}", file=sys.stderr)
        return 2
    try:
        oid = json.loads(out).get("id")
    except ValueError:
        oid = None
    path = f"repos/{repo}/issues/comments/{oid}" if as_comment else f"repos/{repo}/pulls/{pr}/reviews/{oid}"
    ok, why = read_back_ok(api_json(path) if oid else None, head, verdict, kind)
    if not ok:
        print(f"pr_verdict: posted, but {why}: check the PR by hand", file=sys.stderr)
        return 2
    print(f"posted {verdict} about {head[:7]} as {kind} {oid} (read back by id)")
    return 0


def self_test():
    H = "abcdef1234567890"
    assert first_line_sha("VERDICT at abcdef1: READY\nmore") == "abcdef1"
    assert first_line_sha("VERDICT: READY\nabcdef1 in the body") is None          # the trap: sha not in line 1
    assert verdict_in_first_line("abcdef1 CHANGES — no") == "CHANGES"
    assert verdict_in_first_line("abcdef1 maybe") is None

    # The declared reviewer shape is NOT a gate verdict -- that is the point of it being separate -- but the gate must
    # say so, or a lane reads `NO` on a human-approved PR as a merge-watcher bug (23 such PRs on 12-11).
    note = declared_shape_note("abcdef1234567890", [{"body": "**APPROVE at abcdef1234**"}])
    assert note and "does not read" in note[0] and "--as-comment" in note[1], note
    assert declared_shape_note("abcdef1234567890", [{"body": "**APPROVE at 9999999999**"}]) is None, "other head"
    assert declared_shape_note("abcdef1234567890", [{"body": "`APPROVE at abcdef1234`"}]) is None, "quoted form"
    assert declared_shape_note("abcdef1234567890", [{"body": "VERDICT at abcdef1: READY"}]) is None, \
        "a real gate verdict needs no note -- it was read"

    ok, why = classify("VERDICT at abcdef1: READY", H)
    assert ok, why
    ok, why = classify("VERDICT: READY\nthe head is abcdef1", H)
    assert not ok and "first line names no head" in why, why
    ok, why = classify("VERDICT at 1234567: READY", H)                                     # stale head
    assert not ok and "code that is gone" in why, why
    ok, why = classify("abcdef1 approved", H)                                     # no verdict word in line 1
    assert not ok and "no verdict" in why, why
    ok, why = classify("", H)
    assert not ok and "empty" in why, why

    assert pending_ids([{"id": 1, "state": "PENDING"}, {"id": 2, "state": "COMMENTED"}]) == [1]
    assert pending_ids([{"id": 3, "state": "COMMENTED"}]) == []
    assert verdicted_at([{"body": "VERDICT at abcdef1: READY"}], H)
    # The fleet standard (orchestrator 2026-12-11 ~22:00 AST): the shape reviewers post.
    assert verdicted_at([{"body": "**APPROVE at `abcdef1`**  the reason"}], H), "the bold APPROVE-at shape counts"
    assert verdicted_at([{"body": "**CHANGES at `abcdef1`**  the reason"}], H), "bold CHANGES-at counts too (a verdict)"
    assert not verdicted_at([{"body": "**APPROVE at `9999999`**"}], H), "the shape at another head does not count"
    assert not verdicted_at([{"body": "APPROVE at 87 % coverage, no head"}], H), "no sha, no verdict"
    assert gate_match("**APPROVE at `abcdef1`**") == ("abcdef1", "READY"), "APPROVE normalises to READY"
    assert gate_match("VERDICT at abcdef1: READY") == ("abcdef1", "READY"), "the canonical form still parses"
    # The two holes the review of #4308 reproduced, as arms.
    assert gate_match("**`APPROVE at abcdef1`**") is None, "a bold-wrapped code span is a quotation"
    assert gate_match("  **`APPROVE at abcdef1`**") is None, "and two spaces of indent do not change that"
    assert not verdicted_at([{"body": "`**APPROVE at abcdef1`** -- the format"}], H), \
        "quoting the declared format is not a verdict about the head"
    assert verdicted_at([{"body": "  **APPROVE at `abcdef1`**"}], H), "but an indented real verdict still counts"
    assert not verdicted_at([{"body": "READY — no head here"}], H)
    assert not verdicted_at([{"body": "abcdef1 looks fine"}], H)
    # the --as-comment fallback is read back from the ISSUE-comment list, same shape
    assert verdicted_at([{"body": "VERDICT at abcdef1: READY\n(posted as a comment)"}], H)

    # review of #2607: NOT READY is its own verdict, never READY
    assert verdict_in_first_line("VERDICT at abcdef1: NOT READY") == "NOT READY"
    assert verdict_in_first_line("abcdef1 has its READYs") is None
    ok, why = classify("VERDICT at abcdef1: NOT READY", H, "READY")
    assert not ok and "says NOT READY" in why, why
    assert classify("VERDICT at abcdef1: NOT READY", H, "NOT READY") == (True, "ok")
    # ... and the VERDICT argument must match the body
    ok, why = classify("VERDICT at abcdef1: CHANGES", H, "READY")
    assert not ok and "says CHANGES, the VERDICT argument is READY" in why, why

    # review of #2616: a note that mentions the head is not a verdict, and an older verdict is not proof of this post
    assert not verdicted_at([{"body": "**Not a verdict** (abcdef1 has its READYs)."}], H)
    # the gate counts a verdict line anywhere in the body, so --check does too (and so a quoted one is a vote)
    assert verdicted_at([{"body": "context first\nVERDICT at abcdef1: READY"}], H)

    # review of #2620: only the gate's form is accepted -- the state after `at <sha>`, nothing before VERDICT
    for bad in ("VERDICT: READY at abcdef1", "## VERDICT at abcdef1: READY", "abcdef1 READY — ok", "Verdict at abcdef1: READY"):
        ok, why = classify(bad, H, "READY")
        assert not ok, (bad, why)
    assert classify("VERDICT at `abcdef1`: READY — fine", H, "READY") == (True, "ok")
    assert not verdicted_at([{"body": "VERDICT: READY at abcdef1"}], H)              # the gate cannot see it
    assert read_back_ok({"id": 7, "body": "VERDICT at abcdef1: READY", "commit_id": H}, H, "READY", "review") == (True, "ok")
    assert not read_back_ok(None, H, "READY", "comment")[0]                        # nothing came back by that id
    assert not read_back_ok({"id": 7, "body": "VERDICT at abcdef1: READY", "commit_id": "1234567890"}, H, "READY",
                            "review")[0]                                            # attached to another head
    assert not read_back_ok({"id": 7, "body": "VERDICT at abcdef1: CHANGES"}, H, "READY", "comment")[0]
    assert read_back_ok({"id": 8, "body": "VERDICT at abcdef1: READY"}, H, "READY", "comment") == (True, "ok")
    print("pr_verdict self-test: ok (head in line 1, stale head, missing verdict, empty, pending, NOT READY, "
          "verdict argument, first-line verdicts, read-back by id)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", nargs=2, metavar=("REPO", "PR"))
    ap.add_argument("--post", nargs=4, metavar=("REPO", "PR", "BODY_FILE", "VERDICT"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--as-comment", action="store_true",
                    help="post as an issue comment when a peer's pending review blocks a review")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.check:
        return do_check(*a.check)
    if a.post:
        repo, pr, body, verdict = a.post
        if verdict not in VERDICTS:
            print(f"pr_verdict: VERDICT must be one of {VERDICTS}", file=sys.stderr)
            return 2
        return do_post(repo, pr, body, verdict, a.dry_run, a.as_comment)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
