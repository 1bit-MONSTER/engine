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
"""hw-gate names the commit and base it tests, and warns when its gate script is not origin/main's.

BACKLOG 12-15 (pi-npuload): a re-run or label run checks out GitHub's cached `refs/pull/N/merge` from the PR's last
push. Once main has moved, that merge ref keeps a STALE base: #4452 run 49355433418 (18:03Z) tested e9e67374, whose
first parent was 381b5c3d (main before #4478/#4484/#4490/#4476) -- five gate fixes already on main were missing and
the 27B cold-publication rc=124 recurred on a row already fixed, 2.5 h/ticket (evidence on #4452).

The hw_gate job now prints the commit and (for a merge ref) base commit it tests, and compares the checkout's
scripts/hw-gate.sh with origin/main's, warning when they differ (or when that could not be checked).

  * lint: the step exists in hw_gate, after the runner is prepared (gh installed) and before "HRX hardware gate",
    carries GH_TOKEN, parses under bash -n, and emits a `::warning file=scripts/hw-gate.sh::`;
  * driven in a temp git repo against a stubbed `gh`: a merge commit prints head + base; a single commit prints
    "no base parent"; a differing script warns; an identical script does not; a failing gh warns (not silent) and
    the step never fails the gate (rc 0).
"""
import base64
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WF = os.path.join(ROOT, ".github", "workflows", "hw-gate.yml")
STEP = "Which commit this gate tests, and whether its gate script is main's (BACKLOG line 191)"

failures = []


def check(what, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + what + (f": {detail}" if detail and not cond else ""))
    if not cond:
        failures.append(what)


def blocks(text):
    """[(line number, shell)] for every `run: |` block (no PyYAML in CI)."""
    lines = text.splitlines()
    out, i = [], 0
    while i < len(lines):
        m = re.match(r"^(\s*)(?:- )?run: (\||>[-+]?|)\s*$", lines[i])
        if m:
            indent, body, j = len(m.group(1)), [], i + 1
            while j < len(lines) and (not lines[j].strip() or len(lines[j]) - len(lines[j].lstrip()) > indent):
                body.append(lines[j])
                j += 1
            while body and not body[-1].strip():
                body.pop()
            cut = min((len(b) - len(b.lstrip()) for b in body if b.strip()), default=0)
            out.append((i + 1, "\n".join(b[cut:] for b in body) + "\n"))
            i = j
        else:
            i += 1
    return out


def step_script(text, name):
    lines = text.splitlines()
    at = next((i for i, l in enumerate(lines) if f"- name: {name}" in l), None)
    if at is None:
        return None
    found = blocks("\n".join(lines[at:]))
    return found[0][1] if found else None


with open(WF) as _f:
    text = _f.read()
job = text[text.index("  hw_gate:"):]
script = step_script(job, STEP)
check("hw-gate: the identity/staleness step is in the hw_gate job", script is not None)
if script:
    s = job
    at_step = s.find(f"- name: {STEP}")
    at_prep = s.find("- name: Prepare the appliance runner")
    at_gate = s.find("- name: HRX hardware gate")
    check("hw-gate: the step runs AFTER the runner is prepared (gh installed)",
          0 <= at_prep < at_step, f"prep={at_prep} step={at_step}")
    check("hw-gate: the step runs BEFORE the gate itself", 0 <= at_step < at_gate, f"step={at_step} gate={at_gate}")
    check("hw-gate: the step carries GH_TOKEN for the gh api calls",
          re.search(r"- name: " + re.escape(STEP) + r"\n(?:.*\n)*?\s+GH_TOKEN: \$\{\{ github\.token \}\}", s[:at_gate]) is not None)
    check("hw-gate: warns on the checkout's stale scripts/hw-gate.sh",
          "::warning file=scripts/hw-gate.sh::" in script and "contents/scripts/hw-gate.sh" in script)
    check("hw-gate: resolves origin/main (commits/main) to name the main sha",
          "/commits/main" in script)
    check("hw-gate: prints the commit and its base parent",
          "testing commit" in script and "base commit" in script and "rev-parse HEAD^1" in script)
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
        f.write(script)
        p = f.name
    r = subprocess.run(["bash", "-n", p], capture_output=True, text=True)
    os.unlink(p)
    check("hw-gate: the step parses under bash -n", r.returncode == 0, r.stderr[:160])


def git(cwd, *args):
    subprocess.run(["git", "-C", cwd] + list(args), check=True, capture_output=True)


def drive(tmp, script, head_kind, main_content, gh_fail=None):
    """Run the extracted step in a temp repo; returns (rc, out, head, base)."""
    repo = os.path.join(tmp, "repo")
    os.makedirs(os.path.join(repo, "scripts"), exist_ok=True)
    git(repo, "init", "-q", "-b", "main")
    for k, v in (("user.email", "t@example.com"), ("user.name", "t")):
        git(repo, "config", k, v)
    with open(os.path.join(repo, "scripts", "hw-gate.sh"), "w") as f:
        f.write("#!/bin/sh\necho checkout\n")
    with open(os.path.join(repo, "f"), "w") as f:
        f.write("one\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base commit")
    base = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head_kind == "merge":
        git(repo, "checkout", "-q", "-b", "feature")
        with open(os.path.join(repo, "g"), "w") as f:
            f.write("two\n")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "feature commit")
        git(repo, "checkout", "-q", "main")
        with open(os.path.join(repo, "h"), "w") as f:
            f.write("three\n")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "main moved")
        git(repo, "merge", "-q", "--no-ff", "-m", "PR merge ref nope", "feature")
    if head_kind == "merge":   # the merge ref's base parent is main's tip at merge time, not the first commit
        base = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD^1"], capture_output=True, text=True).stdout.strip()
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    main_sha = "c0ffee" + "0" * 34
    bindir = os.path.join(tmp, "bin")
    os.makedirs(bindir, exist_ok=True)
    b64 = base64.b64encode(main_content.encode()).decode()
    with open(os.path.join(bindir, "gh"), "w") as f:
        f.write("""#!/bin/sh
# gh api <url> --jq <.sha|.content>
url="$2"
case "$url" in
  */commits/main)
    [ -n "$GH_FAIL_MAIN" ] && exit 1
    echo "%s" ;;
  */contents/scripts/hw-gate.sh*)
    [ -n "$GH_FAIL_CONTENTS" ] && exit 1
    echo "%s" ;;
  *) exit 1 ;;
esac
""" % (main_sha, b64))
    os.chmod(os.path.join(bindir, "gh"), 0o700)
    snip = os.path.join(tmp, "step.sh")
    with open(snip, "w") as f:
        f.write(script)
    env = {"PATH": bindir + ":/usr/bin:/bin", "GITHUB_REPOSITORY": "o/r", "RUNNER_TEMP": tmp, "HOME": tmp}
    for k in ("GH_FAIL_MAIN", "GH_FAIL_CONTENTS"):
        if gh_fail == k:
            env[k] = "1"
    r = subprocess.run(["bash", snip], cwd=repo, env=env, capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout + r.stderr, head, base, main_sha


if script:
    with tempfile.TemporaryDirectory() as tmp:
        rc, out, head, base, main_sha = drive(tmp, script, "merge", "#!/bin/sh\necho main\n")
        check("driven: a merge ref prints the commit it tests and its base parent",
              rc == 0 and f"testing commit {head}" in out and f"base commit {base}" in out, out[-300:])
        check("driven: a differing scripts/hw-gate.sh raises the warning annotation",
              rc == 0 and "::warning file=scripts/hw-gate.sh::" in out and main_sha[:12] in out, out[-300:])
    with tempfile.TemporaryDirectory() as tmp:
        rc, out, head, base, main_sha = drive(tmp, script, "merge", "#!/bin/sh\necho checkout\n")
        check("driven: an identical scripts/hw-gate.sh is named and NOT warned about",
              rc == 0 and "::warning file=scripts/hw-gate.sh::" not in out and "is origin/main's" in out, out[-300:])
    with tempfile.TemporaryDirectory() as tmp:
        rc, out, head, base, main_sha = drive(tmp, script, "single", "#!/bin/sh\necho main\n")
        check("driven: a non-merge HEAD prints 'no base parent'",
              rc == 0 and "no base parent" in out, out[-300:])
    with tempfile.TemporaryDirectory() as tmp:
        rc, out, head, base, main_sha = drive(tmp, script, "single", "x", gh_fail="GH_FAIL_MAIN")
        check("driven: an unresolvable origin/main warns rather than staying silent, and never fails the gate",
              rc == 0 and "::warning::" in out and "could not resolve origin/main" in out, out[-300:])
    with tempfile.TemporaryDirectory() as tmp:
        rc, out, head, base, main_sha = drive(tmp, script, "single", "x", gh_fail="GH_FAIL_CONTENTS")
        check("driven: an unreadable main gate script warns that the check did not run",
              rc == 0 and "::warning::" in out and "staleness check did not run" in out, out[-300:])

print()
if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)
print("all checks passed")
