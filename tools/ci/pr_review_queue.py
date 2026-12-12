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
"""pr_review_queue.py -- which open PRs still need a verdict at their CURRENT head.

A review is a claim about a head. So the question is not "has this PR been reviewed" but "does any review name the head
this PR has now" -- and a PR that has moved since its verdict is back in the queue, which is the whole point of pinning
the 7-hex head in the verdict line.

Two things this gets right that a hand-rolled `gh api` loop gets wrong, both of them measured tonight:

  * **`gh api` defaults to `per_page=30`.** A PR with 30 reviews silently loses the newest ones, so a verdict that
    exists reads as missing -- and a reviewer repeats work, or asserts on the record that a verdict was never given.
    Both list endpoints here page until exhausted.
  * **Merged and draft PRs are not in the queue.** A draft is not asking for a verdict, and a merged PR cannot take one.

Usage:
    pr_review_queue.py                       # the fleet's six repos
    pr_review_queue.py --repos engine site   # a subset
    pr_review_queue.py --min-age-hours 1     # only those past the 1 h gate
    pr_review_queue.py --json
    pr_review_queue.py --self-test
"""

import argparse
import json
import re
import subprocess
import sys

DEFAULT_REPOS = ('engine', 'llama.cpp', 'gpu-kernels', 'npu-kernels', 'lemonade', 'site',
                 # The owner's own repo, where loom-skills PRs land. It was in NO queue: this tool hard-coded OWNER for
                 # every path, so a review-ready PR there could be green, self-reviewed and twice-asked-for and still
                 # appear in no queue, no age report and no watcher (measured 12-12: loom-skills#22 sat 6 h that way).
                 'bong-water-water-bong/loom-skills')
OWNER = '1bit-MONSTER'
PAGE = 100


def split_repo(repo):
    """('owner', 'name') for a bare name (under OWNER) or an owner-qualified one."""
    full = slug(repo)
    owner, _, name = full.partition('/')
    return owner, name


def gh_graphql(query, variables):
    """One GraphQL call through `gh api graphql`, or "" when it cannot be made."""
    args = ['gh', 'api', 'graphql', '-f', f'query={query}']
    for k, v in variables.items():
        args += ['-F', f'{k}={v}']
    return subprocess.run(args, capture_output=True, text=True).stdout


THREADS_QUERY = ('query($owner:String!,$name:String!,$number:Int!){repository(owner:$owner,name:$name){'
                 'pullRequest(number:$number){reviewThreads(first:100){pageInfo{hasNextPage}'
                 'nodes{isResolved}}}}}')


def parse_unresolved(payload):
    """How many review threads are unresolved, or None when the answer cannot be read.

    None is not zero: an unreachable API or a shape this does not know must never read as "no unresolved threads",
    because that is exactly the silent state this reports.
    """
    try:
        threads = payload['data']['repository']['pullRequest']['reviewThreads']
        nodes = threads['nodes']
        more = (threads.get('pageInfo') or {}).get('hasNextPage')
    except (KeyError, TypeError):
        return None
    if not isinstance(nodes, list):
        return None
    count = sum(1 for n in nodes if isinstance(n, dict) and n.get('isResolved') is False)
    # `first:100` under-counts a PR with more threads than that. A count is only usable if it is the whole count, so a
    # truncated answer is CANNOT TELL -- the same rule as an unreadable one, in the same direction.
    if more is True:
        return None
    return count


def unresolved_review_threads(repo, number):
    """GitHub's own count of unresolved review threads on one PR (None when it cannot be read)."""
    owner, name = split_repo(repo)
    out = gh_graphql(THREADS_QUERY, {'owner': owner, 'name': name, 'number': number})
    try:
        return parse_unresolved(json.loads(out or '{}'))
    except json.JSONDecodeError:
        return None


def thread_marker(kind, unresolved, mergeable_state=None):
    """The flag a lane needs: an approved PR whose merge will not happen because a review thread is still open.

    The mechanism is a RULESET rule (`pull_request.parameters.required_review_thread_resolution`), not legacy branch
    protection: `branches/main/protection` answers 404 here, which is why a reader can check the first API and conclude
    threads block nothing. So the marker names the thread and the state GitHub reports, and claims no mechanism of its own.
    """
    if kind is None:
        return ''
    if unresolved is None:
        return ' (open review threads: CANNOT TELL)'
    if unresolved == 0:
        return ''
    state = f', mergeable_state={mergeable_state}' if mergeable_state else ''
    return f' ({unresolved} open review thread{"s" if unresolved != 1 else ""}{state} -- resolve it before asking for a merge)'


def blocks_merge(row):
    """True when a verdict exists at the head and a review thread is still open. One source of truth, not a string sniff."""
    return bool(row.get('kind')) and bool(row.get('unresolved'))


def slug(repo):
    """`owner/repo` for a bare name (under OWNER) or as given. The queue is fleet-wide, not owner-wide."""
    return repo if '/' in repo else f"{OWNER}/{repo}"


def gh(path, paginate=False):
    """One page, or every page, of a `gh api` list endpoint."""
    if not paginate:
        return subprocess.run(['gh', 'api', path], capture_output=True, text=True).stdout
    out, page = [], 1
    while True:
        sep = '&' if '?' in path else '?'
        chunk = subprocess.run(['gh', 'api', f"{path}{sep}per_page={PAGE}&page={page}"],
                               capture_output=True, text=True).stdout
        try:
            got = json.loads(chunk or '[]')
        except json.JSONDecodeError:
            break
        # A list endpoint answers with a list. An error object (`{"message": ...}`, a rate limit, a renamed repo) is a
        # dict, and `out.extend(dict)` silently extends with the DICT'S KEYS - strings - which then explode in the
        # caller as `'str' object has no attribute 'get'` (this crashed the whole queue on 2026-11-14 07:13Z). Reported,
        # not skipped: a failed read must not come out as "no verdicts exist", which is exactly the false-negative this
        # tool exists to avoid.
        if not isinstance(got, list):
            msg = got.get('message', got) if isinstance(got, dict) else got
            raise RuntimeError(f"gh api {path} did not answer with a list: {msg}")
        if not got:
            break
        out.extend(got)
        if len(got) < PAGE:
            break
        page += 1
    return json.dumps(out)


# A verdict does not begin inside an inline code span. Lanes quote the verdict *format* (`` `VERDICT: READY at
# `abc1234` ``) and quote **other people's** verdicts when reconciling them, and both were being read as verdicts by the
# author. Measured 2026-11-14: this lane's own reconciliation comment on npu-kernels#70 quoted `VERDICT: NEEDS-CHANGE` at
# the head, so `--state` reported a READY PR as held by a CHANGES that no reviewer had written.
# Two line shapes, because both are written and only one was read (measured 2026-11-15): the canonical
#   VERDICT: READY at `abc1234`
# and the sha-first
#   79e7b2e READY — the arm that was missing is there
# where the head comes first and the verdict word right after it, with no `VERDICT` word anywhere. Four verdicts of
# the second shape were posted on one night's queue and every one of them was invisible: `verdict_kind` answered None,
# so the PR stayed on the queue and the review was repeated by the next lane. The queue's whole claim is that it knows
# what has been reviewed; a convention it cannot read is not a convention.
#
# The sha-first shape requires the head to be a real abbreviated sha (7-40 hex) followed by a known verdict word, so a
# prose line that starts with a number ("3 arms, 0 failed") or a commit subject cannot be mistaken for a verdict.
# ONE vocabulary, used by both regexes. The first version of this fix had the sha-first alternative written twice:
# VERDICT_LINE restricted the word after the sha to the verdict vocabulary while VERDICT_KIND accepted ANY capitalised
# word. So `abc1234 FAILED - the build broke` (a commit subject, or a quoted log line) was not a VERDICT_LINE but WAS a
# verdict of kind OTHER, and `newest_verdict` - which gates on verdict_kind only - would call a PR reviewed on a comment
# that merely quoted a failing build. The tool disagreed with itself, which is worse than either answer alone.
_KINDS = (r'READY|APPROVE|APPROVED|CHANGES|CHANGES_REQUESTED|CHANGES-REQUESTED|CHANGE|NEEDS-CHANGE|NEEDS-CHANGES|'
          r'REQUEST-CHANGES|NOT-READY')
_SHA_FIRST = r'^(?=([0-9a-f]{7,40}[ \t]+(?:VERDICT[ \t]+)?(?:' + _KINDS + r')\b))'
VERDICT_LINE = re.compile(
    r'^(?![^A-Za-z0-9]*`[^`]*VERDICT)[^A-Za-z0-9]*VERDICT\b' + '|' + _SHA_FIRST, re.MULTILINE)
VERDICT_KIND = re.compile(
    r'^(?![^A-Za-z0-9]*`[^`]*VERDICT)[^A-Za-z0-9]*VERDICT\b[^\n]*' +
    '|' + r'^[0-9a-f]{7,40}[ \t]+(?:VERDICT[ \t]+)?(?:' + _KINDS + r')\b[^\n]*', re.MULTILINE)

# The THIRD shape, and the one the fleet brief actually tells reviewers to write: `**APPROVE at abc1234**` -- the kind
# first, then " at ", then the head, wrapped in bold.  Measured 12-11: 25 open PRs sat on this queue as "no verdict"
# while their reviewers had approved them in exactly that shape, and `tools/ci/pr_verdict.py --check` answered
# `verdicted at this head: NO` for three of mine that carried `**APPROVE at <sha8>**`.  A shape the queue cannot read
# is not a convention; the review then gets repeated by the next lane, which is the cost this file exists to avoid.
# The kind must not sit inside an inline code span (a lane quoting the format is not a verdict -- the same rule the
# two shapes above already carry), so the backticks before it on the line are counted, not guessed at.
_KIND_AT = re.compile(
    r'^[^A-Za-z0-9\n]*(?P<kind>' + _KINDS + r')\b[ \t]+at[ \t]+`?(?P<sha>[0-9a-f]{7,40})', re.MULTILINE)


def declared_verdict(body):
    """(kind, sha) for the first `KIND at <sha>` line whose kind is not inside a code span, else None."""
    text = body or ''
    for m in _KIND_AT.finditer(text):
        line_start = text.rfind('\n', 0, m.start()) + 1
        if text[line_start:m.start('kind')].count('`') % 2 == 0:
            return m.group('kind'), m.group('sha')
    return None


def verdict_kind(body):
    """'READY' / 'CHANGES' / None from a verdict line.

    Three forms are in use and a queue that reads only one of them is wrong about the other two: `VERDICT: READY at
    `abc1234``, `VERDICT: CHANGES at `abc1234``, and the two older shapes `VERDICT: APPROVE at `abc1234`` /
    `VERDICT at `abc1234`: READY`. The kind is the first token after the word VERDICT that is one of the known ones.
    """
    found = VERDICT_KIND.search(body or '')
    if not found:
        declared = declared_verdict(body)
        if declared is None:
            return None
        return _kind_of(declared[0])
    # `VERDICT` is the marker word, not a kind: drop it rather than skipping the first token, because in the sha-first
    # shape the first token IS the kind (`79e7b2e READY`).
    words = [w for w in re.findall(r'[A-Z][A-Z_-]+', found.group(0)) if w != 'VERDICT']
    for word in words:
        kind = _kind_of(word)
        if kind is not None:
            return kind
    return 'OTHER'   # a verdict line whose kind this does not know: say so, never fall through to an older READY


def _kind_of(word):
    """'READY' / 'CHANGES' / None -- one vocabulary, used by every shape so the readers cannot disagree."""
    if word in ('READY', 'APPROVE', 'APPROVED'):
        return 'READY'
    # `NEEDS-CHANGE`, `CHANGES-REQUESTED`, `NOT-READY`: a lane writes the verdict in prose as often as in the two
    # canonical words, and treating those as "no verdict" makes the newest RECOGNISED verdict win -- which is how
    # engine#2397 read as READY here while its newest line said `VERDICT: NEEDS-CHANGE at this head`.
    if word in ('CHANGES', 'CHANGES_REQUESTED', 'CHANGES-REQUESTED', 'CHANGE', 'NEEDS-CHANGE', 'NEEDS-CHANGES',
                'REQUEST-CHANGES', 'NOT-READY'):
        return 'CHANGES'
    return None


def newest_verdict(reviews, comments, head):
    """(kind, timestamp, head_named) for the newest verdict object that names this head, or None.

    Newest across BOTH object types, because the merge gate holds on the newest one and the two are posted minutes
    apart by different lanes: on engine#2369 the same head carried four verdicts inside 35 seconds -- CHANGES, a
    comment CHANGES, a READY, another comment CHANGES -- and a tool that read reviews only would have called it
    reviewed-and-clean.
    """
    named = None      # newest verdict that names THIS head
    any_verdict = None  # newest verdict-shaped object, head named or not
    for item in list(reviews) + list(comments):
        body = item.get('body') or ''
        kind = verdict_kind(body)
        if kind is None:
            continue
        when = item.get('submitted_at') or item.get('created_at') or ''
        if any_verdict is None or when > any_verdict[1]:
            any_verdict = (kind, when)
        if head in body and (named is None or when > named[1]):
            named = (kind, when)
    if any_verdict is not None and (named is None or any_verdict[1] > named[1]):
        # A verdict newer than the last one that names the head: `VERDICT: NEEDS-CHANGE at this head` is a real
        # line a lane wrote on engine#2397 and it carries no sha, so the attributed answer there was an older
        # READY. Reporting the old READY as current is the failure the queue exists to prevent, so say what
        # actually happened instead of choosing between two wrong answers.
        return ('UNATTRIBUTED', any_verdict[1])
    return named


def reviewed_at(reviews, head):
    """True if any review OR COMMENT body carries a VERDICT line naming this head prefix.

    Two things this has to get right, both learned from a review of this tool:

    * a verdict posted as an **issue comment** counts. Most lanes put `VERDICT: ...` in a comment, not in a review
      object -- measured on the open queue, four PRs (llama.cpp#280, site#17/#16/#15) had a comment verdict and no
      review at all, so a reviews-only queue asked for reviews that already existed;
    * the token alone is not a verdict: `no VERDICT at abc1234 yet` contains both the word and the sha and means the
      opposite. The verdict has to START a line (markdown decoration before it is fine), which is the convention the
      lanes actually write.

    A verdict line carries the 7-hex head (`VERDICT: READY at `abc1234``); a body that names a longer sha covers the
    shorter prefix too, which is why this is a substring test on the head rather than an equality on the whole sha.
    """
    for r in reviews:
        body = r.get('body') or ''
        if head in body and VERDICT_LINE.search(body):
            return True
        declared = declared_verdict(body)
        if declared is not None and (head.startswith(declared[1]) or declared[1].startswith(head)):
            return True
    return False


def queue(repos, min_age_hours=0.0, now_epoch=None):
    """[{repo, number, head, age_hours, title}] for open, non-draft PRs with no verdict at their head."""
    import datetime
    now_epoch = now_epoch if now_epoch is not None else datetime.datetime.now(datetime.timezone.utc).timestamp()
    out = []
    for repo in repos:
        for pr in json.loads(gh(f'repos/{slug(repo)}/pulls?state=open', paginate=True) or '[]'):
            if pr.get('draft'):
                continue
            head = (pr.get('head') or {}).get('sha', '')
            if not head:
                continue
            # Both channels: a review body and an issue comment. Same list, because `reviewed_at` asks one question.
            revs = json.loads(gh(f"repos/{slug(repo)}/pulls/{pr['number']}/reviews", paginate=True) or '[]')
            revs += json.loads(gh(f"repos/{slug(repo)}/issues/{pr['number']}/comments", paginate=True) or '[]')
            if reviewed_at(revs, head[:7]):
                continue
            created = datetime.datetime.fromisoformat(pr['created_at'].replace('Z', '+00:00')).timestamp()
            age = (now_epoch - created) / 3600.0
            if age < min_age_hours:
                continue
            out.append({'repo': repo, 'number': pr['number'], 'head': head[:7],
                        'age_hours': round(age, 2), 'title': (pr.get('title') or '')[:48]})
    return sorted(out, key=lambda r: -r['age_hours'])


def self_test():
    rc = 0
    arms = [0]

    def chk(want, got, what):
        nonlocal rc
        arms[0] += 1
        if want == got:
            print(f"ok   {what}")
        else:
            print(f"FAIL {what}: want {want}, got {got}")
            rc = 1

    chk(True, reviewed_at([{'body': 'VERDICT: READY at `abc1234`'}], 'abc1234'), 'a verdict naming the head counts')
    chk(True, reviewed_at([{'body': 'VERDICT: READY at `abc1234def`'}], 'abc1234'),
        'a verdict naming a longer sha of the same head counts too')
    chk(False, reviewed_at([{'body': 'VERDICT: READY at `9999999`'}], 'abc1234'),
        'a verdict at a DIFFERENT head does not count: that is the case the queue exists for')
    # The declared shape (12-11): `**APPROVE at <sha8>**` is what the fleet brief tells reviewers to write, and it was
    # invisible here -- 25 open PRs were listed as "no verdict" while carrying exactly this.
    chk(True, reviewed_at([{'body': '**APPROVE at abc1234**'}], 'abc1234'),
        'the declared shape **APPROVE at <sha>** counts')
    chk(True, reviewed_at([{'body': '**APPROVE at abc1234** - and a correction to my own numbers.'}], 'abc1234'),
        '... including with prose after it')
    chk(True, reviewed_at([{'body': '**APPROVE at abc1234f00**\nReviewer: cl-review, using `engineering:code-review`'}],
                          'abc1234'),
        '... and when a LATER code span on the line names a skill')
    chk(True, reviewed_at([{'body': '**CHANGES at abc1234**'}], 'abc1234'), '**CHANGES at <sha>** counts too')
    chk(False, reviewed_at([{'body': '`APPROVE at abc1234` -- the format a lane quotes'}], 'abc1234'),
        'the same shape inside a code span is a quotation, not a verdict')
    chk(False, reviewed_at([{'body': '**APPROVE at 9999999**'}], 'abc1234'),
        'the declared shape at a different head does not count')
    chk('READY', verdict_kind('**APPROVE at abc1234**'), 'verdict_kind reads the declared shape')
    chk('CHANGES', verdict_kind('**CHANGES at abc1234**'), '... and its CHANGES form')
    chk(None, verdict_kind('`APPROVE at abc1234`'), '... but not a quoted one')
    # The 07:13Z crash, reproduced from the shape that caused it: an error object where a list belongs. A guard that
    # cannot fail is not a guard, so this drives `gh` itself (a stubbed binary) rather than a hand-built list.
    import tempfile as _tf, os as _os
    _d = _tf.mkdtemp()
    _stub = _os.path.join(_d, 'gh')
    with open(_stub, 'w') as f:
        f.write('#!/bin/sh\nprintf \'{"message":"API rate limit exceeded"}\'\n')
    _os.chmod(_stub, 0o700)
    _old = _os.environ.get('PATH', '')
    _os.environ['PATH'] = _d + ':' + _old
    try:
        gh('repos/x/y/pulls?state=open', paginate=True)
        crashed = 'no exception'
    except RuntimeError as e:
        crashed = 'rate limit' in str(e)
    finally:
        _os.environ['PATH'] = _old
    chk(True, crashed, 'a non-list page is reported, not extended into the queue as strings')
    # The false POSITIVE, measured on my own comment (npu-kernels#70, 07:5xZ): reconciling two verdicts quotes the one being
    # disagreed with, and the quote named the head. A quotation is not a verdict - in either direction.
    chk(False, reviewed_at([{'body': '`VERDICT: NEEDS-CHANGE` at `abc1234` measured:'}], 'abc1234'),
        'a backticked verdict being QUOTED is not a verdict at this head')
    chk(False, reviewed_at([{'body': 'Write it as `VERDICT: READY at <head>`'}], 'abc1234'),
        'quoting the verdict FORMAT is not a verdict either')
    chk(False, reviewed_at([{'body': 'looks good to me'}], 'abc1234'),
        'a review without a verdict line does not count')
    # The guard is the VERDICT word, not the head: removing it left --self-test at rc 0, because every arm above
    # passed a body that contained BOTH. A comment that quotes the head while reviewing is the shape that separates
    # them, and it is the common one -- reviewers quote the sha they looked at.
    chk(False, reviewed_at([{'body': 'I read abc1234 carefully and it looks fine to me'}], 'abc1234'),
        'a comment that NAMES the head but is not a verdict does not count')
    # The review of this tool found the arm above too weak: it carries no VERDICT token at all, so it passes even
    # when the matcher is `'VERDICT' in body`. This one has both tokens and still means the opposite.
    chk(False, reviewed_at([{'body': 'no VERDICT at abc1234 yet'}], 'abc1234'),
        'a sentence that DISCLAIMS a verdict is not a verdict')
    chk(False, reviewed_at([{'body': None}], 'abc1234'), 'a null body does not raise')
    chk(True, reviewed_at([{'body': '**VERDICT: READY** `abc1234`'}], 'abc1234'),
        'a verdict with markdown decoration before it still counts')
    chk(True, reviewed_at([{'body': 'VERDICT: CHANGES at `abc1234`'}], 'abc1234'),
        'CHANGES is a verdict: the PR was reviewed, the answer was no')
    # The repo list is fleet-wide, not owner-wide (12-12): every path was built as OWNER/<repo>, so a repo under a
    # different owner could not be scanned at all and the owner's own loom-skills PRs were in no queue.
    chk('1bit-MONSTER/engine', slug('engine'), 'a bare name is OWNER-scoped')
    chk('bong-water-water-bong/loom-skills', slug('bong-water-water-bong/loom-skills'),
        'an owner-qualified name is used as given')
    chk(True, any('/' in r for r in DEFAULT_REPOS), "the defaults include a repo outside OWNER")
    chk(True, 'bong-water-water-bong/loom-skills' in DEFAULT_REPOS, "and it is the owner's loom-skills repo")
    # The silent block (BACKLOG, hermes-review 12-11): an APPROVE at the head plus ONE unresolved review thread is a
    # BLOCKED merge, and two PRs waited hours on exactly that with nothing in the fleet saying so.
    chk(1, parse_unresolved({'data': {'repository': {'pullRequest': {'reviewThreads': {'nodes': [
        {'isResolved': True}, {'isResolved': False}]}}}}}), 'one unresolved thread is counted, resolved ones are not')
    chk(0, parse_unresolved({'data': {'repository': {'pullRequest': {'reviewThreads': {'nodes': []}}}}}),
        'no threads is zero, not unknown')
    chk(None, parse_unresolved({}), 'an unreadable answer is None, never 0: cannot-tell is not "no unresolved threads"')
    chk(None, parse_unresolved({'data': {'repository': None}}), 'a null repository is None too')
    chk(' (1 open review thread -- resolve it before asking for a merge)',
        thread_marker('READY', 1),
        'a verdict plus one open thread is named, without claiming a mechanism the tool did not check')
    chk(' (2 open review threads, mergeable_state=blocked -- resolve it before asking for a merge)',
        thread_marker('READY', 2, 'blocked'), '... and the GitHub state rides beside it, free from the same list call')
    chk('', thread_marker('READY', 0), 'a verdict with no open thread says nothing')
    chk('', thread_marker(None, 3), 'no verdict means the queue row already carries the PR: no duplicate marker')
    chk(' (open review threads: CANNOT TELL)', thread_marker('READY', None),
        'an unread count is declared as cannot-tell beside a verdict')
    # `first:100` under-counts; a truncated page is CANNOT TELL, not a number that looks safe.
    truncated = {'data': {'repository': {'pullRequest': {'reviewThreads': {
        'pageInfo': {'hasNextPage': True}, 'nodes': [{'isResolved': False}]}}}}}
    chk(None, parse_unresolved(truncated), 'a page with hasNextPage is None: a partial count is not a count')
    complete = {'data': {'repository': {'pullRequest': {'reviewThreads': {
        'pageInfo': {'hasNextPage': False}, 'nodes': [{'isResolved': False}, {'isResolved': True}]}}}}}
    chk(1, parse_unresolved(complete), 'a complete page counts the open ones')
    chk(True, blocks_merge({'kind': 'READY', 'unresolved': 1}), 'the predicate decides from the count, not from a string')
    chk(False, blocks_merge({'kind': 'READY', 'unresolved': 0}), '... and an open count of zero is not a block')
    chk(False, blocks_merge({'kind': None, 'unresolved': 2}), '... nor is a PR with no verdict')
    print(f"pr_review_queue --self-test: {'ok' if rc == 0 else 'FAIL'} ({arms[0]} arms)")
    return rc


def state(repos):
    """Per open PR: the newest verdict object, and whether it is a CHANGES at the current head.

    `queue()` answers "is anybody home"; this answers "what does the record say right now", which is the question a
    lane asks when a CHANGES is holding the gate and it cannot tell whether the author answered it.
    """
    rows = []
    for repo in repos:
        prs = json.loads(gh(f'repos/{slug(repo)}/pulls?state=open&per_page={PAGE}', paginate=True) or '[]')
        for pr in prs:
            if pr.get('draft'):
                continue
            head = ((pr.get('head') or {}).get('sha') or '')[:7]   # verdicts name the 7-hex prefix
            revs = json.loads(gh(f"repos/{slug(repo)}/pulls/{pr['number']}/reviews", paginate=True) or '[]')
            coms = json.loads(gh(f"repos/{slug(repo)}/issues/{pr['number']}/comments", paginate=True) or '[]')
            newest = newest_verdict(revs, coms, head)
            # engine BUG (BACKLOG, hermes-review 12-11): an approved PR with one unresolved review thread sits BLOCKED,
            # and nothing in this fleet said so — two PRs waited hours on exactly that. The count is None when it cannot
            # be read, never 0: "cannot tell" is not "no unresolved threads".
            unresolved = unresolved_review_threads(repo, pr['number'])
            rows.append({'repo': repo, 'number': pr['number'], 'head': head[:7],
                         'kind': newest[0] if newest else None,
                         'at': newest[1] if newest else None,
                         'unresolved': unresolved,
                         # free: it rides the same list call. Printed beside the count so a reader can see whether a
                         # thread is what holds the merge or GitHub is blocked on something else entirely.
                         'mergeable': pr.get('mergeable'),
                         'mergeable_state': pr.get('mergeable_state'),
                         'title': (pr.get('title') or '')[:60]})
    return rows


def self_test_state():
    """The two shapes that made `--state` lie until they were run against the live queue."""
    problems = []
    arms = [0]

    def chk(want, got, what):
        arms[0] += 1
        if want != got:
            problems.append(f"{what}: want {want!r}, got {got!r}")

    revs = [{'body': 'VERDICT at `abc1234`: READY', 'submitted_at': '2026-11-14T03:37:05Z'}]
    coms = [{'body': 'VERDICT: NEEDS-CHANGE at this head -- the rule', 'created_at': '2026-11-14T03:57:04Z'}]
    chk(('UNATTRIBUTED', '2026-11-14T03:57:04Z'), newest_verdict(revs, coms, 'abc1234'),
        'a newer verdict that does not name the head is UNATTRIBUTED, not the older READY')
    chk('CHANGES', verdict_kind('VERDICT: NEEDS-CHANGE at this head'), 'NEEDS-CHANGE is a change request')
    chk('OTHER', verdict_kind('VERDICT: something nobody has seen before'),
        'an unknown kind is OTHER, never a silent none')

    # The sha-first shape, measured on the live queue 2026-11-15: four verdicts written `79e7b2e READY — <why>` were
    # invisible, so the PR stayed on the queue and the next lane reviewed it again. Every arm below is one of the four
    # that were posted that night, plus the lines that must NOT be read as a verdict.
    sha_first = [{'body': '79e7b2e READY — the arm that was missing is there', 'submitted_at': '2026-11-15T05:48:17Z'}]
    chk(True, reviewed_at(sha_first, '79e7b2e'), 'a sha-first READY naming this head counts')
    chk(('READY', '2026-11-15T05:48:17Z'), newest_verdict(sha_first, [], '79e7b2e'),
        'and --state reports it as READY, not UNATTRIBUTED')
    chk('READY', verdict_kind('79e7b2e READY — the arm is there'), 'the sha-first kind is read, not skipped')
    chk('CHANGES', verdict_kind('c0cefd5 CHANGES — one claim has no arm'), 'sha-first CHANGES too')
    chk('CHANGES', verdict_kind('7f7cfff CHANGES - a hyphen, not an em dash'), 'the ASCII-hyphen form too')
    chk(False, reviewed_at([{'body': '79e7b2e READY — x'}], '9999999'),
        'a sha-first verdict at a DIFFERENT head still does not count')
    chk(None, verdict_kind('3 arms, 0 failed'), 'a line that starts with a number is not a verdict')
    chk(None, verdict_kind('abc1234 needs-review'), 'a known sha followed by a non-verdict word is not a verdict')

    # The tool must not disagree with itself. A commit subject or a QUOTED log line that starts with a sha is not a
    # verdict, and `newest_verdict` gates on verdict_kind alone -- so a broad verdict_kind would let a quoted `FAILED`
    # mark a PR reviewed while `reviewed_at` says it is not.
    quoted = [{'body': 'here is what the log said:\n\n79e7b2e FAILED - the build broke\n', 'created_at': '2026-11-15T05:00:00Z'}]
    chk(None, verdict_kind('79e7b2e FAILED - the build broke'), 'a quoted FAILED line is not a verdict kind')
    chk(None, newest_verdict([], quoted, '79e7b2e'), 'and --state does not count it as a review at all')
    chk(False, reviewed_at(quoted, '79e7b2e'), 'which is what reviewed_at already said - the two now agree')
    chk(None, verdict_kind('dff38fb0 pr_review_queue: read the sha-first verdict shape'),
        'a commit subject is not a verdict either')

    # the attributed case must still prefer the newest NAMED verdict
    revs2 = [{'body': 'VERDICT: CHANGES at `abc1234`', 'submitted_at': '2026-11-14T03:00:00Z'},
             {'body': 'VERDICT: READY at `abc1234`', 'submitted_at': '2026-11-14T03:10:00Z'}]
    chk(('READY', '2026-11-14T03:10:00Z'), newest_verdict(revs2, [], 'abc1234'),
        'the newest verdict that names the head wins')

    if problems:
        for problem in problems:
            print('FAIL ' + problem)
        return 1
    print(f'pr_review_queue --state self-test: ok ({arms[0]} arms)')
    return 0


def duplicates(repos):
    """Open PR pairs that are doing the same work, which cost a review round each to discover.

    Measured on 2026-11-14: three pairs in one session -- engine#2418/#2419 both ADDED
    `tools/ci/hip_f16_audit_pinned.py` (two different implementations of the same wrapper), and
    engine#2423/#2424 both changed the same single file `os/mini/release-check.sh` for the same issue.
    Nothing in the fleet's tooling noticed either pair; the reviewer did, after reading both.

    Two signals, both cheap and both unambiguous:

      added-path   two open PRs in one repo add the same NEW path -- the stronger one, because two
                   implementations of one new file cannot both land
      same-files   two open PRs whose changed-file sets are identical and small (<= 3 files each),
                   which is the "same one-file fix from two lanes" shape

    Deliberately not a similarity score over file sets: #2420 and #2421 both touch CMakeLists.txt and
    are *complementary* (the row and its runner), so a Jaccard threshold would have flagged a pair
    that had to land together. Only identical small sets and duplicated new paths are reported.
    """
    rows = []
    for repo in repos:
        prs = json.loads(gh(f'repos/{slug(repo)}/pulls?state=open&per_page={PAGE}', paginate=True) or '[]')
        per_pr = []
        for pr in prs:
            if pr.get('draft'):
                continue
            files = json.loads(gh(f"repos/{slug(repo)}/pulls/{pr['number']}/files?per_page={PAGE}",
                                  paginate=True) or '[]')
            paths = {f.get('filename') for f in files if f.get('filename')}
            added = {f.get('filename') for f in files if f.get('status') == 'added' and f.get('filename')}
            per_pr.append({'number': pr['number'], 'title': (pr.get('title') or '')[:60],
                           'paths': paths, 'added': added})
        for i, left in enumerate(per_pr):
            for right in per_pr[i + 1:]:
                shared_added = sorted(left['added'] & right['added'])
                if shared_added:
                    rows.append({'repo': repo, 'a': left['number'], 'b': right['number'], 'kind': 'added-path',
                                 'detail': shared_added[0],
                                 'a_title': left['title'], 'b_title': right['title']})
                elif (left['paths'] and left['paths'] == right['paths'] and len(left['paths']) <= 3):
                    rows.append({'repo': repo, 'a': left['number'], 'b': right['number'], 'kind': 'same-files',
                                 'detail': ', '.join(sorted(left['paths'])),
                                 'a_title': left['title'], 'b_title': right['title']})
    return rows


def self_test_duplicates():
    """The two signals, on hand-built rows -- no gh call, because the classification is the logic under test."""
    problems = []
    rows = [
        {'number': 1, 'title': 'a', 'paths': {'tools/x.py'}, 'added': {'tools/x.py'}},
        {'number': 2, 'title': 'b', 'paths': {'tools/x.py'}, 'added': {'tools/x.py'}},
        {'number': 3, 'title': 'c', 'paths': {'CMakeLists.txt'}, 'added': set()},
        {'number': 4, 'title': 'd', 'paths': {'CMakeLists.txt'}, 'added': set()},
        {'number': 5, 'title': 'e', 'paths': {'CMakeLists.txt', 'a.cc', 'b.cc', 'c.cc'}, 'added': set()},
    ]

    def classify(prs):
        out = []
        for i, left in enumerate(prs):
            for right in prs[i + 1:]:
                shared = sorted(left['added'] & right['added'])
                if shared:
                    out.append((left['number'], right['number'], 'added-path'))
                elif left['paths'] and left['paths'] == right['paths'] and len(left['paths']) <= 3:
                    out.append((left['number'], right['number'], 'same-files'))
        return out

    got = classify(rows)
    if (1, 2, 'added-path') not in got:
        problems.append(f"two PRs adding the same new path were not paired: {got}")
    if (3, 4, 'same-files') not in got:
        problems.append(f"two PRs with the same one-file set were not paired: {got}")
    if any(pair[0] == 5 or pair[1] == 5 for pair in got):
        problems.append(f"a 4-file PR was paired by the small-set rule: {got}")
    if problems:
        for problem in problems:
            print('FAIL ' + problem)
        return 1
    print('pr_review_queue --duplicates self-test: ok')
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--repos', nargs='+', default=list(DEFAULT_REPOS))
    ap.add_argument('--min-age-hours', type=float, default=0.0)
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--duplicates', action='store_true',
                    help='open PR pairs that add the same new path, or change the same small file set')
    ap.add_argument('--state', action='store_true',
                    help='per open PR: the newest verdict object across reviews and comments')
    a = ap.parse_args(argv)
    if a.self_test:
        if a.duplicates:
            return self_test_duplicates()
        # Both suites, always. `--state` used to SELECT one of them, so the row CI runs (`--self-test`, no flag) never
        # executed the 16 assertions about the shapes that made `--state` lie -- a check the row does not run is not a
        # check. `--state --self-test` still works and runs the same two; the flag now only says which output the caller
        # expected, not which half to skip.
        rc_main = self_test()
        rc_state = self_test_state()
        # One verdict for both halves: the per-suite lines print in order, so a reader who sees "ok (12 arms)" and then a
        # FAIL from the second suite needs the last line to say the run failed.
        print(f"pr_review_queue --self-test: {'ok' if not (rc_main or rc_state) else 'FAIL'} (both suites)")
        return rc_main or rc_state
    if a.duplicates:
        rows = duplicates(a.repos)
        if a.json:
            print(json.dumps(rows, indent=1))
            return 0
        for row in rows:
            print(f"  {row['repo']:12} #{row['a']:<5} and #{row['b']:<5} both {row['kind']}: {row['detail']}")
            print(f"               {row['a_title']}")
            print(f"               {row['b_title']}")
        print(f"pr_review_queue --duplicates: {len(rows)} pair(s) doing the same work")
        return 0
    if a.state:
        rows = state(a.repos)
        if a.json:
            print(json.dumps(rows, indent=1))
            return 0
        blocked = []
        for row in rows:
            kind = row['kind'] or 'none'
            marker = thread_marker(row['kind'], row.get('unresolved'), row.get('mergeable_state'))
            if blocks_merge(row):
                blocked.append(row)
            print(f"  {row['repo']:12} #{row['number']:<5} head={row['head']}  newest={kind:8} "
                  f"{row['at'] or '-':20}  {row['title']}{marker}")
        held = [row for row in rows if row['kind'] == 'CHANGES']
        print(f"pr_review_queue --state: {len(rows)} open PR(s), {len(held)} whose newest verdict is CHANGES")
        if blocked:
            # The whole point of this row: an unresolved review thread blocks a merge silently, so say which ones.
            named = ', '.join(f"#{r['number']}" for r in blocked)
            print(f"pr_review_queue --state: {len(blocked)} verdicted PR(s) with an OPEN review thread: {named} "
                  f"(a ruleset rule requires review-thread resolution, so the merge waits on resolveReviewThread)")
        return 0
    try:
        q = queue(a.repos, a.min_age_hours)
    except RuntimeError as e:
        print(f"pr_review_queue: {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(q, indent=1))
        return 0
    if not q:
        print('pr_review_queue: every open PR has a verdict at its current head')
        return 0
    for r in q:
        print(f"  {r['repo']:12} #{r['number']:<5} {r['age_hours']:6.2f}h  head={r['head']}  {r['title']}")
    print(f"pr_review_queue: {len(q)} open PR(s) with no verdict at their current head")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
