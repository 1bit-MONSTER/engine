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
"""hrx-build.yml orders its device rows after this PR's own hw-gate run.

BACKLOG 12-15 (pi-recut, measured in #4452 head 2dc414e0): on a pin-move PR, hw-gate.yml and hrx-build.yml both start
and both want the one box-hold gpu ticket. The gate takes it in 2700 s tickets, and hrx_build's device rows waited at
BOX_HOLD_WAIT=5400 and gave up at 01:30:43 with "gpu held by: hw-gate run 49424921787 ... timeout -k 5 2700" -- the PR's
own gate -- so the red said nothing about the pin (runs 49382828928 and two more, 2.5 h of box time).

The fix is an ordering wait in the ctest step: before the ticket is taken, wait until no hw-gate run for this PR's head
sha is still live. This file checks it as a lint and by driving the extracted snippet against a stubbed `gh`:
  * the wait sits BEFORE the box-hold ticket line, queries hw-gate.yml for the PR head sha, and is bounded;
  * GATE_WAIT_S does not outlast hw-gate's own job timeout (150 min), and the step/job timeout-minutes hold the wait
    plus the build (a wait that outlives its job is the same silent death in a new place);
  * `actions: read` is granted, because `gh run list` with the job token needs it;
  * driven: live runs -> it waits and says so; none live -> no sleep; gh missing or failing -> fail-open to the ticket.
"""
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HRX = os.path.join(ROOT, ".github", "workflows", "hrx-build.yml")
GATE = os.path.join(ROOT, ".github", "workflows", "hw-gate.yml")

failures = []


def check(what, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + what + (f": {detail}" if detail and not cond else ""))
    if not cond:
        failures.append(what)


def blocks(text):
    """[(line number, shell)] for every `run: |` block and every inline `run:` scalar (no PyYAML in CI)."""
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


with open(HRX) as _f:
    text = _f.read()
with open(GATE) as _f:
    gate_text = _f.read()
script = step_script(text, "Run the fork's own ctest rows")
check("hrx-build: has the fork ctest step", script is not None)
if script:
    m = re.search(r'(?ms)^if \[ "\$\{GITHUB_ACTIONS:-\}" = true \].*?^fi$', script)
    check("hrx-build: the hw-gate ordering wait is in the ctest step", m is not None)
    wait = m.group(0) if m else ""
    ticket_at = script.find("ticket=(")
    wait_at = script.find('if [ "${GITHUB_ACTIONS:-}" = true ]')
    check("hrx-build: the wait runs BEFORE the box-hold ticket is taken",
          0 <= wait_at < ticket_at, f"wait_at={wait_at} ticket_at={ticket_at}")
    check("hrx-build: the wait lists hw-gate runs for this PR's head sha",
          "--workflow hw-gate.yml" in wait and "--commit \"$PR_HEAD_SHA\"" in wait and "status != \"completed\"" in wait)
    check("hrx-build: the wait is bounded by GATE_WAIT_S and sleeps between polls",
          "GATE_WAIT_S" in wait and "sleep 60" in wait and "wait_deadline" in wait)
    check("hrx-build: a missing gh or a failed query does not block the rows (fail-open)",
          "command -v gh" in wait and "|| echo 0" in wait)
    # syntax: the wait block must parse under bash -n
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
        f.write(wait or "true\n")
        p = f.name
    r = subprocess.run(["bash", "-n", p], capture_output=True, text=True)
    os.unlink(p)
    check("hrx-build: the wait block parses under bash -n", r.returncode == 0, r.stderr[:120])

# the budgets must hold the wait: GATE_WAIT_S <= hw-gate's job timeout, step > wait + rows, job > step
g = re.search(r"timeout-minutes:\s*(\d+)", gate_text.split("hw_gate:")[-1])
gate_job_min = int(g.group(1)) if g else 0
gw = re.search(r"GATE_WAIT_S:\s*(\d+)", text)
gate_wait_s = int(gw.group(1)) if gw else 0
check("hrx-build: GATE_WAIT_S is set and does not outlast hw-gate's own job timeout",
      0 < gate_wait_s <= gate_job_min * 60, f"GATE_WAIT_S={gate_wait_s} gate job timeout={gate_job_min} min")
# the ctest step's timeout: the block containing 'Run the fork's own ctest rows' ... find the next timeout-minutes
tail = text[text.index("- name: Run the fork's own ctest rows"):]
st = re.search(r"(?m)^        timeout-minutes:\s*(\d+)\s*$", tail)   # the step's own key, not 'timeout-minutes: 150' in a comment
step_min = int(st.group(1)) if st else 0
job = re.search(r"timeout-minutes:\s*(\d+)", text[:text.index("steps:")])
job_min = int(job.group(1)) if job else 0
check("hrx-build: the ctest step's timeout holds the wait plus the rows",
      step_min * 60 > gate_wait_s + 40 * 60, f"step={step_min} min, GATE_WAIT_S={gate_wait_s} s")
check("hrx-build: the job timeout is larger than the ctest step's", job_min > step_min, f"job={job_min} step={step_min}")
check("hrx-build: permissions carry actions: read for gh run list", re.search(r"^\s*actions:\s*read", text, re.M) is not None)
# review (pi-npuload): actions: read was granted but the job token was never passed to gh -- on a runner without a
# logged-in gh, `gh run list` answered "not logged in" -> `|| echo 0` -> live=0 -> NO WAIT AT ALL, silently. The step's
# env must hand gh the job token (the way hw-gate.yml:238,278 does before its gh api calls).
step_head = text[text.index("- name: Run the fork's own ctest rows"):]
env_block = step_head[:step_head.index("run:")]
check("hrx-build: the ctest step passes GH_TOKEN: ${{ github.token }} to the gh wait",
      "GH_TOKEN: ${{ github.token }}" in env_block, env_block[-220:])

# ---- driven: the extracted wait against a stubbed gh
def drive(env_extra, gh_body, gh_exists=True):
    with tempfile.TemporaryDirectory() as d:
        bindir = os.path.join(d, "bin")
        os.makedirs(bindir)
        log = os.path.join(d, "log")
        if gh_exists:
            gh = os.path.join(bindir, "gh")
            with open(gh, "w") as f:
                f.write("#!/bin/sh\n" + gh_body.replace("@LOG@", log) + "\n")
            os.chmod(gh, 0o700)
        sl = os.path.join(bindir, "sleep")
        with open(sl, "w") as f:
            # logs the call and really sleeps 1 s (bounded by GATE_WAIT_S=2 in the driven arms), so the wait's
            # SECONDS deadline is exercised instead of spinning
            f.write('#!/bin/sh\necho "sleep $1" >> "' + log + '"\n/usr/bin/sleep 1\n')
        os.chmod(sl, 0o700)
        snip = os.path.join(d, "wait.sh")
        with open(snip, "w") as f:
            f.write(wait + "\n")
        env = {"PATH": bindir + ":/usr/bin:/bin", "GITHUB_ACTIONS": "true",
               "PR_HEAD_SHA": "deadbeef" * 5, "GATE_WAIT_S": "2", "GITHUB_REPOSITORY": "o/r"}
        env.update(env_extra)
        r = subprocess.run(["bash", snip], env=env, capture_output=True, text=True, timeout=30)
        sleeps = 0
        if os.path.exists(log):
            with open(log) as _f:
                sleeps = len(re.findall("sleep", _f.read()))
        return r.returncode, r.stdout, sleeps


TWO_THEN_ZERO = ('n=$(cat "@LOG@.n" 2>/dev/null || echo 0); '
                 'if [ "$n" -lt 2 ]; then echo $((2 - n)); echo $((n + 1)) > "@LOG@.n"; else echo 0; fi')
rc, out, sleeps = drive({}, TWO_THEN_ZERO)
check("driven: two live hw-gate runs -> prints and sleeps, then proceeds", rc == 0 and sleeps >= 1 and "still live" in out,
      f"rc={rc} sleeps={sleeps} out={out[:80]!r}")
rc, out, sleeps = drive({}, 'printf "0\\n"')
check("driven: no live hw-gate run -> no sleep, straight to the ticket", rc == 0 and sleeps == 0, f"rc={rc} sleeps={sleeps}")
rc, out, sleeps = drive({}, '', gh_exists=False)
check("driven: gh missing -> fail-open (no sleep, no error)", rc == 0 and sleeps == 0, f"rc={rc} sleeps={sleeps}")
rc, out, sleeps = drive({}, 'exit 1              # a failed query')
check("driven: gh query fails -> fail-open (treated as 0 live)", rc == 0 and sleeps == 0, f"rc={rc} sleeps={sleeps}")
# the same stub `gh`, but one that refuses to answer without the job token (what gh does on a runner with no login)
TOKENCHECK = 'test -n "$GH_TOKEN" || exit 1; ' + TWO_THEN_ZERO
rc, out, sleeps = drive({"GH_TOKEN": "job-token"}, TOKENCHECK)
check("driven: with GH_TOKEN the token-requiring gh answers and the wait runs",
      rc == 0 and sleeps >= 1 and "still live" in out, f"rc={rc} sleeps={sleeps} out={out[:80]!r}")
rc, out, sleeps = drive({}, TOKENCHECK)
check("driven: without GH_TOKEN that gh fails -> fail-open, no wait (why the step env must pass the token)",
      rc == 0 and sleeps == 0, f"rc={rc} sleeps={sleeps}")
rc, out, sleeps = drive({"PR_HEAD_SHA": ""}, 'printf "2\\n0\\n"')
check("driven: no PR head sha (workflow_dispatch) -> no wait", rc == 0 and sleeps == 0, f"rc={rc} sleeps={sleeps}")

print()
if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)
print("all checks passed")
