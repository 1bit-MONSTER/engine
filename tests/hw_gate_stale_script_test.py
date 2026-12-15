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

The hw_gate job prints the commit and base commit it tests and compares the checkout's scripts/hw-gate.sh with
origin/main's, warning when they differ (or when that could not be checked).

  * the base parent is read from the API (`gh api repos/.../commits/$HEAD`), NOT from git: actions/checkout is a
    depth-1 shallow clone, where `git rev-list --parents -n 1 HEAD` is one word and HEAD^1 does not exist -- the
    "--depth 1 arm" below clones the way the action does and proves the base still prints;
  * base == origin/main with a differing script is this PR's own change (info line, no stale wording): the warning
    would otherwise fire on every PR that edits the gate script;
  * a differing script with base != origin/main is the stale-merge-ref warning;
  * a failing `git log` on `$base` cannot end the step: the runner runs it under `bash -e`, and a shallow checkout has
    no `$base` object (`git log` exits 128) -- measured at 5b2a52aa, hw_gate died in 7 s on every PR merge ref
    (BACKLOG line 222). Every `subj=` assignment is `|| subj=""`-guarded, and the driven arms run under `bash -e`
    like the runner;
  * lint: step order, GH_TOKEN, bash -n, mktemp for the temp file (no predictable fixed path).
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
FAKE_MAIN = "c0ffee" + "0" * 34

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
    check("hw-gate: resolves origin/main (commits/main) to name the main sha", "/commits/main" in script)
    code = "\n".join(l for l in script.splitlines() if not l.lstrip().startswith("#"))
    check("hw-gate: reads the base parent from the API (a shallow checkout has no HEAD^1)",
          "/commits/$head" in code and ".parents" in code and "HEAD^1" not in code)
    check("hw-gate: the temp file is mktemp's, not a predictable fixed path",
          "mktemp" in script and 'hw-gate.main.sh"' not in script)
    # the runner runs the step under `bash -e`: a bare `subj=$(git log ... "$base")` exiting 128 in a shallow
    # checkout killed the job at 5b2a52aa (BACKLOG line 222); both subject assignments carry `|| subj=""`
    check("hw-gate: the base-subject assignments are guarded so a failing git log cannot end the step under bash -e",
          re.search(r'subj=\$\(git log[^\n]*\|\| subj=""', script) is not None
          and re.search(r'subj=\$\(gh api[^\n]*\|\| subj=""', script) is not None)
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
        f.write(script)
        p = f.name
    r = subprocess.run(["bash", "-n", p], capture_output=True, text=True)
    os.unlink(p)
    check("hw-gate: the step parses under bash -n", r.returncode == 0, r.stderr[:160])


def git(cwd, *args):
    r = subprocess.run(["git", "-C", cwd] + list(args), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr}")
    return r.stdout.strip()


def build_repo(repo, main_script, pr_script):
    """main = one commit with main_script; a `feature` branch (changing the script to pr_script) merged --no-ff when
    pr_script is not None, else a plain single-parent main commit. Returns (head, base-or-None, API parents string)."""
    os.makedirs(os.path.join(repo, "scripts"), exist_ok=True)
    git(repo, "init", "-q", "-b", "main")
    for k, v in (("user.email", "t@example.com"), ("user.name", "t")):
        git(repo, "config", k, v)
    with open(os.path.join(repo, "scripts", "hw-gate.sh"), "w") as f:
        f.write(main_script)
    with open(os.path.join(repo, "f"), "w") as f:
        f.write("one\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "main commit")
    if pr_script is None:
        with open(os.path.join(repo, "h"), "w") as f:
            f.write("plain\n")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "second commit")
        return git(repo, "rev-parse", "HEAD"), None, git(repo, "rev-parse", "HEAD^1")
    git(repo, "checkout", "-q", "-b", "feature")
    with open(os.path.join(repo, "scripts", "hw-gate.sh"), "w") as f:
        f.write(pr_script)
    with open(os.path.join(repo, "g"), "w") as f:
        f.write("two\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "pr commit")
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--no-ff", "-m", "Merge feature into main", "feature")
    return (git(repo, "rev-parse", "HEAD"), git(repo, "rev-parse", "HEAD^1"),
            git(repo, "rev-parse", "HEAD^1") + " " + git(repo, "rev-parse", "HEAD^2"))


def run_step(tmp, script, cwd, head, parents, main_sha, main_content, gh_fail=None, git_fail=False):
    bindir = os.path.join(tmp, "bin")
    os.makedirs(bindir, exist_ok=True)
    b64 = base64.b64encode(main_content.encode()).decode()
    base = parents.split()[0] if parents else ""
    with open(os.path.join(bindir, "gh"), "w") as f:
        f.write("""#!/bin/sh
# gh api <url> --jq <expr> -- the stub prints the raw value the jq expression would select
url="$2"
case "$url" in
  */commits/main) [ -n "$GH_FAIL_MAIN" ] && exit 1; echo "%s" ;;
  */contents/scripts/hw-gate.sh*) [ -n "$GH_FAIL_CONTENTS" ] && exit 1; echo "%s" ;;
  */commits/%s) [ -n "$GH_FAIL_BASE" ] && exit 1; echo "base commit subject" ;;
  */commits/*) [ -n "$GH_FAIL_PARENTS" ] && exit 1; echo "%s" ;;
  *) exit 1 ;;
esac
""" % (main_sha, b64, base, parents))
    os.chmod(os.path.join(bindir, "gh"), 0o700)
    if git_fail:
        # a `git log <base>` that fails the way a shallow checkout's does (128: the object is not in the clone)
        with open(os.path.join(bindir, "git"), "w") as f:
            f.write("""#!/bin/sh
for a in "$@"; do
  if [ "$a" = "%s" ]; then exit 128; fi
done
exec /usr/bin/git "$@"
""" % base)
        os.chmod(os.path.join(bindir, "git"), 0o700)
    if gh_fail and "FAIL_MKTEMP" in gh_fail:
        with open(os.path.join(bindir, "mktemp"), "w") as f:
            f.write("#!/bin/sh\nexit 1\n")
        os.chmod(os.path.join(bindir, "mktemp"), 0o700)
    snip = os.path.join(tmp, "step.sh")
    with open(snip, "w") as f:
        f.write(script)
    env = {"PATH": bindir + ":/usr/bin:/bin", "GITHUB_REPOSITORY": "o/r", "RUNNER_TEMP": tmp, "HOME": tmp}
    if gh_fail:
        for k in gh_fail:
            env[k] = "1"
    # `bash -e`, like the runner's default shell for a `run:` step with no `shell:` (the bug was invisible under a
    # plain `bash`: the failing `subj=$(git log ...)` was only an exit status there, and killed the job on the runner)
    r = subprocess.run(["bash", "-e", snip], cwd=cwd, env=env, capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout + r.stderr


if script:
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "repo")
        head, base, parents = build_repo(repo, "#!/bin/sh\necho old\n", "#!/bin/sh\necho new\n")
        rc, out = run_step(tmp, script, repo, head, parents, FAKE_MAIN, "#!/bin/sh\necho old\n")
        check("driven: a merge ref prints the commit it tests and its base parent",
              rc == 0 and f"testing commit {head}" in out and f"base commit {base}" in out, out[-300:])
        check("driven: base != main and a differing script -> the stale-merge-ref warning",
              rc == 0 and "::warning file=scripts/hw-gate.sh::" in out, out[-300:])
    with tempfile.TemporaryDirectory() as tmp:
        # base == origin/main: the diff is the PR's own change, so no stale wording and no warning
        repo = os.path.join(tmp, "repo")
        head, base, parents = build_repo(repo, "#!/bin/sh\necho old\n", "#!/bin/sh\necho new\n")
        rc, out = run_step(tmp, script, repo, head, parents, base, "#!/bin/sh\necho old\n")
        check("driven: base == main and a differing script -> info only, no warning, no stale wording",
              rc == 0 and "::warning" not in out and "because this PR changes it" in out, out[-300:])
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "repo")
        head, base, parents = build_repo(repo, "#!/bin/sh\necho old\n", None)
        rc, out = run_step(tmp, script, repo, head, parents, FAKE_MAIN, "#!/bin/sh\necho old\n")
        check("driven: an identical scripts/hw-gate.sh is named as main's, no script warning",
              rc == 0 and "::warning file=scripts/hw-gate.sh::" not in out and "is origin/main's" in out, out[-300:])
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "repo")
        head, base, parents = build_repo(repo, "#!/bin/sh\necho old\n", None)
        rc, out = run_step(tmp, script, repo, head, parents, FAKE_MAIN, "#!/bin/sh\necho main\n")
        check("driven: a non-merge HEAD prints 'no base parent'",
              rc == 0 and "no base parent" in out, out[-300:])

    # the --depth 1 arm: what actions/checkout gives the hw_gate job (shallow: no parent objects in the clone)
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "repo")
        head, base, parents = build_repo(repo, "#!/bin/sh\necho old\n", "#!/bin/sh\necho new\n")
        git(repo, "branch", "merge-ref", head)
        shallow = os.path.join(tmp, "shallow")
        r = subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", "merge-ref",
                            "file://" + repo, shallow], capture_output=True, text=True)
        check("driven: (precondition) the depth-1 clone is shallow and has no parents in git",
              r.returncode == 0
              and git(shallow, "rev-parse", "--is-shallow-repository") == "true"
              and len(git(shallow, "rev-list", "--parents", "-n", "1", "HEAD").split()) == 1,
              f"clone rc={r.returncode} err={r.stderr[:120]} shallow={git(shallow, 'rev-parse', '--is-shallow-repository') if r.returncode == 0 else '?'}")
        rc, out = run_step(tmp, script, shallow, head, parents, FAKE_MAIN, "#!/bin/sh\necho old\n")
        check("driven: in a depth-1 shallow clone the base commit still prints (from the API)",
              rc == 0 and f"base commit {base}" in out and "no base parent" not in out, out[-300:])

    # BACKLOG 12-15 line 222: hw_gate at 5b2a52aa died in 7 s with exit 128 on every PR-event merge ref -- the
    # runner runs the step under `bash -e`, and `subj=$(git log -1 --format=%s "$base")` exits 128 in a shallow
    # checkout that holds no $base object. The failing git log must not end the step; the API names the base.
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "repo")
        head, base, parents = build_repo(repo, "#!/bin/sh\necho old\n", "#!/bin/sh\necho new\n")
        rc, out = run_step(tmp, script, repo, head, parents, FAKE_MAIN, "#!/bin/sh\necho old\n", git_fail=True)
        check("driven: a git log that exits 128 on the shallow base does not kill the step (API fallback names it)",
              rc == 0 and f"base commit {base} (base commit subject)" in out, f"rc={rc} out={out[-300:]!r}")
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "repo")
        head, base, parents = build_repo(repo, "#!/bin/sh\necho old\n", "#!/bin/sh\necho new\n")
        rc, out = run_step(tmp, script, repo, head, parents, FAKE_MAIN, "#!/bin/sh\necho old\n",
                           gh_fail=["GH_FAIL_BASE"], git_fail=True)
        check("driven: git log and the API fallback both failing prints the base sha with no subject and exits 0",
              rc == 0 and f"base commit {base} ()" in out, f"rc={rc} out={out[-300:]!r}")

    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "repo")
        head, base, parents = build_repo(repo, "#!/bin/sh\necho old\n", None)
        rc, out = run_step(tmp, script, repo, head, parents, FAKE_MAIN, "x", gh_fail=["GH_FAIL_MAIN"])
        check("driven: an unresolvable origin/main warns rather than staying silent, and never fails the gate",
              rc == 0 and "::warning::" in out and "could not resolve origin/main" in out, out[-300:])
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "repo")
        head, base, parents = build_repo(repo, "#!/bin/sh\necho old\n", None)
        rc, out = run_step(tmp, script, repo, head, parents, FAKE_MAIN, "x", gh_fail=["GH_FAIL_CONTENTS"])
        check("driven: an unreadable main gate script warns that the check did not run",
              rc == 0 and "::warning::" in out and "staleness check did not run" in out, out[-300:])
    with tempfile.TemporaryDirectory() as tmp:
        repo = os.path.join(tmp, "repo")
        head, base, parents = build_repo(repo, "#!/bin/sh\necho old\n", None)
        rc, out = run_step(tmp, script, repo, head, parents, FAKE_MAIN, "#!/bin/sh\necho old\n", gh_fail=["GH_FAIL_PARENTS"])
        check("driven: a failed parents query says so and never fails the gate",
              rc == 0 and "could not read the parents" in out, out[-300:])
    with tempfile.TemporaryDirectory() as tmp:
        # review (cl-review): the trailing `[ -n "$tmp" ] && rm` left rc 1 as the step's status when mktemp failed,
        # failing the hw_gate job before the gate ran, against the step's "never fails the gate" invariant
        repo = os.path.join(tmp, "repo")
        head, base, parents = build_repo(repo, "#!/bin/sh\necho old\n", None)
        rc, out = run_step(tmp, script, repo, head, parents, FAKE_MAIN, "#!/bin/sh\necho old\n", gh_fail=["FAIL_MKTEMP"])
        check("driven: mktemp failing warns that the check did not run and the step still exits 0",
              rc == 0 and "::warning::" in out and "staleness check did not run" in out, f"rc={rc} out={out[-200:]!r}")

print()
if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)
print("all checks passed")
