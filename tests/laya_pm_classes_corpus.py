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
"""The `laya_pm_classes` ctest row: generate the roster corpus, then measure on it.

`tests/data/laya_pm_classes/cases.json` is 1.2 MB of JSON for 1,250 cases and is NOT tracked
(engine#3720: a 2 MB data blob cannot be reviewed and cannot be screened by `pr_agent` inside its
timeout). It is a pure function of this checkout -- git objects, docs, config, a second repo's
history, real `ctest -N` output and an issue cache -- so the row builds it into a scratch directory
and measures there, which is the same corpus at the same tree state without the diff.

What it runs, in order:

  1. tools/laya_pm_classes.py --out <scratch>/cases.json      the harvest (deterministic: crc32 picks)
  2. tools/laya_pm_classes.py --self-test --cases <scratch>/cases.json
        every class is a roster class, `expect` a verbatim substring, ids unique, dev/test disjoint by
        source, >=100 cases per class and >=20 per split -- the invariants the measurement needs
  3. tools/laya_pm_classes_report.py --cases <scratch>/cases.json --json-summary
        the rule layer (docs/laya-pm-classes.md option (a)) scored over all five classes. The
        checkpoint's own two passes are NOT re-run here: they need the 808 MiB typed-decisions
        checkpoint and are a number in a doc, not a regression floor.

SKIPS LOUDLY, with rc 77, when an input the harvest cannot synthesise is absent. The one that
matters is the issue cache: `plan` cases are cut from closed tracker issues, and issue bodies live
in the tracker, not in git, so a fresh clone cannot rebuild them. The dump used to be tracked
(780 KB); it is now written by `tools/laya_pm_classes.py --fetch-issues` into a gitignored path.
Without it the harvest would silently produce four of five classes -- so this row refuses instead:

    SKIPPED: plan cases need a full history or the cached issue list

    LAYA_PM_CLASSES_FETCH=1 ctest -R laya_pm_classes     # with `gh` authenticated: fetch, then run

usage: tests/laya_pm_classes_corpus.py [--root DIR] [--fetch-issues] [--keep]
Exit: 0 measured, 1 a defect, 77 skipped with a reason (ctest SKIP_RETURN_CODE).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

SKIP = 77
FULL_FLOOR_CLASS = 100
FULL_FLOOR_SPLIT = 20


def skip(reason):
    print("SKIPPED: " + reason)
    return SKIP


def run(argv, what):
    p = subprocess.run(argv, capture_output=True, text=True)
    if p.returncode != 0:
        print("FAIL %s (exit %d)" % (what, p.returncode))
        for stream in (p.stdout, p.stderr):
            tail = [l for l in (stream or "").splitlines() if l.strip()][-20:]
            for line in tail:
                print("    " + line)
    return p


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="the source tree (default: this script's parent's parent)")
    ap.add_argument("--fetch-issues", action="store_true",
                    help="run `gh issue list` to write the cached issue dump when it is missing")
    ap.add_argument("--keep", action="store_true", help="keep the scratch corpus and print its path")
    ap.add_argument("--llama", default="", help="llama.cpp checkout (default: <root>/third_party/llama.cpp)")
    a = ap.parse_args(argv)

    root = os.path.abspath(a.root)
    harvester = os.path.join(root, "tools", "laya_pm_classes.py")
    report = os.path.join(root, "tools", "laya_pm_classes_report.py")
    issues = os.path.join(root, "tests/data/laya_pm_classes/issues.json")
    llama = os.path.abspath(a.llama) if a.llama else os.path.join(root, "third_party", "llama.cpp")
    for path, what in ((harvester, "tools/laya_pm_classes.py"),
                       (report, "tools/laya_pm_classes_report.py")):
        if not os.path.exists(path):
            print("FAIL %s is missing from %s -- this row cannot measure anything" % (what, root))
            return 1

    # 1. the inputs. git history is the harvest's spine; without it there is no corpus at all.
    git_dir = subprocess.run(["git", "-C", root, "rev-parse", "--git-dir"],
                             capture_output=True, text=True)
    if git_dir.returncode != 0:
        return skip("the harvest reads this tree's git history and %s is not a git checkout" % root)

    # 2. the one input git cannot hold. `plan` is cut from issue bodies; a shallow clone or an
    #    export has none, and four classes silently standing in for five is the defect this guards.
    if not os.path.exists(issues):
        if a.fetch_issues or os.environ.get("LAYA_PM_CLASSES_FETCH") == "1":
            p = subprocess.run([sys.executable, harvester, "--engine", root,
                                "--issues", issues, "--fetch-issues"],
                               capture_output=True, text=True)
            if p.returncode != 0:
                err = (p.stderr or "").strip().splitlines()
                print("note: --fetch-issues did not produce the cache (exit %d): %s"
                      % (p.returncode, err[-1] if err else ""))
        if not os.path.exists(issues):
            return skip("plan cases need a full history or the cached issue list")

    llama_note = ""
    top = subprocess.run(["git", "-C", llama, "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    # `rev-parse --git-dir` alone is not enough: pointed at an uninitialised submodule directory, git
    # walks up and answers for the PARENT repo, so a missing llama.cpp checkout silently harvests
    # engine's history twice (and dedupe hides it). Compare the toplevel instead.
    if top.returncode != 0 or os.path.realpath(top.stdout.strip()) != os.path.realpath(llama):
        # Not a skip: engine history alone still fills `code` past the floor. Say which half is thin.
        llama_note = (" (no llama.cpp checkout at %s: code-llama's 75 cases are missing, code is thinner)"
                      % os.path.relpath(llama, root))

    scratch = tempfile.mkdtemp(prefix="laya_pm_classes.")
    cases = os.path.join(scratch, "cases.json")
    try:
        # 3. the harvest: deterministic, so a second run at the same tree state writes the same bytes.
        p = run([sys.executable, harvester, "--engine", root, "--llama", llama,
                 "--issues", issues, "--out", cases], "the corpus harvest (tools/laya_pm_classes.py)")
        if p.returncode != 0:
            return 1
        with open(cases, "rb") as f:
            blob = f.read()
        digest = hashlib.sha256(blob).hexdigest()
        doc = json.loads(blob.decode("utf-8"))
        n = len(doc["cases"])

        # 4. the invariants the measurement rests on, at the full floors (the sample row is the
        #    10-per-class one; these are the numbers docs/laya-pm-classes.md was measured with).
        p = run([sys.executable, harvester, "--engine", root, "--self-test", "--cases", cases,
                 "--min-per-class", str(FULL_FLOOR_CLASS), "--min-per-split", str(FULL_FLOOR_SPLIT)],
                "the corpus self-test")
        if p.returncode != 0:
            return 1

        # 5. the router evaluation: option (a), the rule layer, over whatever the harvest produced.
        p = run([sys.executable, report, "--cases", cases, "--json-summary"], "the rule-layer report")
        if p.returncode != 0:
            return 1
        summary = None
        start = p.stdout.rfind("\n{\n")
        if start >= 0:
            try:
                summary = json.loads(p.stdout[start:])
            except ValueError:
                summary = None
        if not summary or "rule_acc" not in summary:
            print("FAIL the report printed no --json-summary object")
            print(p.stdout[-2000:])
            return 1
        missing = [c for c in doc["classes"] if "rule_" + c not in summary]
        if missing:
            print("FAIL the rule layer reported nothing for %s -- fewer than five classes measured"
                  % ", ".join(missing))
            return 1
        if summary.get("n") not in (0, n):
            print("FAIL the report scored %s cases, the corpus has %d" % (summary.get("n"), n))
            return 1

        counts = doc["counts"]
        # The retrieve-logs family quotes `ctest -N` of this checkout's build tree. No build tree, no
        # needles: the corpus is still five classes and still passes the floors, but it is thinner
        # than the 1,250 the doc was measured on, and the row says which half shrank rather than
        # leaving a reader to wonder why the count moved.
        ctest_note = ""
        if not os.path.isdir(os.path.join(root, "build")):
            ctest_note = (" (no %s: `ctest -N` has no test list to harvest, so retrieve-logs is "
                          "thinner than docs/laya-pm-classes.md's 250, which was cut with one)"
                          % os.path.relpath(os.path.join(root, "build"), root))
        print("corpus: %d cases (%s)%s%s"
              % (n, ", ".join("%s %d" % (k, v) for k, v in counts.items()), llama_note, ctest_note))
        print("sha256: %s" % digest)
        print("rule layer (option (a), no model): %d/%d = %.1f%%, bare-payload probe %.1f%%"
              % (n - summary.get("rule_misses", 0), n, summary["rule_acc"],
                 summary.get("rule_bare", 0.0)))
        print("per class: " + ", ".join("%s %.1f%%" % (c, summary["rule_" + c])
                                        for c in doc["classes"]))
        print("plan source: %s" % doc.get("plan_source", "(none recorded)"))
        print("The checkpoint's two passes and the option table are in docs/laya-pm-classes.md; this "
              "row is the corpus and the rule layer, not the 0.8 s-a-decision measurement.")
        if a.keep:
            print("kept: %s" % cases)
        return 0
    finally:
        if not a.keep:
            subprocess.run(["rm", "-rf", scratch])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
