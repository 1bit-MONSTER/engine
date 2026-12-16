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
"""day0_file_job_test.py -- the day-0 filing job must not re-file a repo whose earlier day-0 issue is closed.

The hourly window re-lists the same release every hour and relies on the issue list to dedupe. The filing step
consulted `--state open` only, so once a day-0 issue was closed the repo was invisible and the create branch ran
again: unsloth/DeepSeek-V4.1-Flash-1214 was filed as #4502, closed, and #4561 was filed for the same release.

This runs the job's own `run:` block (extracted from the workflow, not a copy) with a stub `gh` on PATH, and
asserts what it does in each state:

    nothing exists                          -> one `issue create`
    a CLOSED day-0 issue with the same title -> nothing (any state reason: completed / not planned / duplicate)
    a closed issue with ANOTHER title       -> still creates (the skip must not be a blanket one)
    an open issue carrying the marker       -> nothing
    an open issue without the marker        -> one `issue comment`, no create

Hermetic: no network, no token, no jq assumptions beyond the runner's own.
"""
import base64
import json
import os
import pathlib
import subprocess
import sys
import tempfile

WORKFLOW = pathlib.Path(".github/workflows/day0-watch.yml")
TITLE = "day0: acme/Foo-1B"
MARKER = "<!-- day0: acme/Foo-1B new-arch -->"
BODY = "# day0: acme/Foo-1B\n\ntriage body\n"

GH_STUB = r"""#!/bin/bash
# Log every call, then answer the shapes the step uses. `gh --jq` applies a filter itself, so this stub does too
# (with the runner's jq) -- otherwise the workflow's `select(.title == ...)` would not be exercised at all.
echo "$@" >> "$GH_CALLS"
jq_of() {  # prints the value after --jq, or nothing
  local prev="" a
  for a in "$@"; do [ "$prev" = "--jq" ] && { printf '%s' "$a"; return; }; prev="$a"; done
}
case "$*" in
  "label create"*) exit 0 ;;
  *"issue list"*)
    json="${GH_OPEN:-[]}"
    case "$*" in *"--state closed"*) json="${GH_CLOSED:-[]}" ;; esac
    expr=$(jq_of "$@")
    if [ -n "$expr" ]; then printf '%s' "$json" | jq -r "$expr"; else printf '%s' "$json"; fi
    exit 0 ;;
  "issue view"*)
    json=$(python3 -c 'import json,os;print(json.dumps({"body": os.environ.get("GH_VIEW",""), "comments": []}))')
    expr=$(jq_of "$@")
    if [ -n "$expr" ]; then printf '%s' "$json" | jq -r "$expr"; else printf '%s' "$json"; fi
    exit 0 ;;
  "issue create"*)  echo "https://example/issue/1"; exit 0 ;;
  "issue comment"*) echo "commented"; exit 0 ;;
esac
exit 0
"""


def block():
    text = WORKFLOW.read_text()
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip().startswith("- name: Open or comment")), None)
    if start is None:
        return None
    run = next((i for i in range(start, len(lines)) if lines[i].strip().startswith("run:")), None)
    if run is None:
        return None
    indent = len(lines[run]) - len(lines[run].lstrip())
    out = []
    for ln in lines[run + 1:]:
        if ln.strip():
            if len(ln) - len(ln.lstrip()) <= indent:
                break
            out.append(ln[indent + 2:] if len(ln) > indent + 2 else "")
        else:
            out.append("")
    return "\n".join(out)


def run_case(open_issues="[]", closed_issues="[]", view=""):
    payload = [{"title": TITLE, "marker": MARKER,
                "body_b64": base64.b64encode(BODY.encode()).decode(), "repos": ["acme/Foo-1B"]}]
    with tempfile.TemporaryDirectory() as d:
        stub = pathlib.Path(d) / "gh"
        stub.write_text(GH_STUB)
        stub.chmod(0o755)
        calls = pathlib.Path(d) / "calls"
        calls.write_text("")
        env = dict(os.environ, PATH=f"{d}:{os.environ['PATH']}", GH_CALLS=str(calls),
                   GH_TOKEN="x", GH_REPO="o/r", RUN_URL="https://example/run",
                   INDEX=base64.b64encode(json.dumps(payload).encode()).decode(),
                   GH_OPEN=open_issues, GH_CLOSED=closed_issues, GH_VIEW=view)
        script = pathlib.Path(d) / "step.sh"
        script.write_text(block())
        p = subprocess.run(["bash", str(script)], capture_output=True, text=True, env=env)
        return calls.read_text(), p


def main():
    if not WORKFLOW.is_file():
        print(f"day0_file_job: skip: no {WORKFLOW}", file=sys.stderr)
        return 77
    if block() is None:
        print("day0_file_job: cannot find the filing job's `run:` block: the step moved, so this arm is looking at "
              "nothing", file=sys.stderr)
        return 77
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"{'PASS' if ok else 'FAIL'}  {what}" + (f"  [{detail}]" if detail and not ok else ""))
        fails += 0 if ok else 1

    # 1. nothing exists -> one issue
    calls, p = run_case()
    check(p.returncode == 0, "nothing exists: step exits 0", p.stderr[-200:])
    check(calls.count("issue create") == 1 and "issue comment" not in calls,
          "nothing exists: files exactly one issue", calls[-200:])

    # 2. a closed day-0 issue for the same repo -> skipped, for every state reason
    for reason in ("completed", "not_planned", "duplicate"):
        closed = json.dumps([{"number": 4502, "title": TITLE, "stateReason": reason}])
        calls, p = run_case(closed_issues=closed)
        check(p.returncode == 0, f"closed ({reason}): step exits 0", p.stderr[-200:])
        check("issue create" not in calls and "issue comment" not in calls,
              f"a closed ({reason}) day-0 issue for this repo is NOT re-filed (#4561 after #4502)", calls[-200:])

    # 3. a closed issue for a DIFFERENT repo must not suppress this one
    other = json.dumps([{"number": 4503, "title": "day0: acme/Other-1B", "stateReason": "not_planned"}])
    calls, p = run_case(closed_issues=other)
    check(calls.count("issue create") == 1,
          "a closed issue for another repo does not block this repo", calls[-200:])

    # 4. the existing open-issue arms still hold
    opened = json.dumps([{"number": 7, "title": TITLE}])
    calls, p = run_case(open_issues=opened, view="body " + MARKER)
    check("issue create" not in calls and "issue comment" not in calls,
          "an open issue already carrying the marker: nothing to do", calls[-200:])
    calls, p = run_case(open_issues=opened, view="body without the marker")
    check(calls.count("issue comment") == 1 and "issue create" not in calls,
          "an open issue without the marker: one comment, no create", calls[-200:])

    print(f"day0_file_job: {'ok' if not fails else f'{fails} failure(s)'}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
