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
"""doc_milestone_check.py -- docs/milestones.md stays dated, newest last, and sourced.

The milestones table is the one place a week's merged work is written down for a reader who was not in the tree.
Three things can rot there without anyone seeing: a row whose date is not a date, rows out of order (the file says
"newest last"), and a row that asserts something with no link behind it (a pull request, an issue, or the document
it was measured in). This checks those three things offline; it does not judge whether the prose is true.

Usage:
    doc_milestone_check.py            check docs/milestones.md (the file must exist)
    doc_milestone_check.py --self-test
"""
import argparse
import os
import re
import sys

ROW = re.compile(r"^\|\s*(\d{4}-\d{2}-\d{2})\s*\|\s*(.*?)\s*\|\s*$")
SOURCE = re.compile(r"\[[^\]]+\]\((?:https://github\.com/1bit-MONSTER/[^)]+|(?:\.\./)*[A-Za-z0-9_./-]+\.md(?:#[^)]*)?)\)")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def rows(text):
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        m = ROW.match(line)
        if m:
            out.append((n, m.group(1), m.group(2)))
    return out


def check(text):
    """Problems in a milestones table, as strings; empty means ok."""
    problems = []
    seen = rows(text)
    if not seen:
        return ["no dated milestone row found"]
    prev = ""
    for n, date, body in seen:
        if not DATE.match(date):
            problems.append("line %d: date %r is not YYYY-MM-DD" % (n, date))
        elif date < prev:
            problems.append("line %d: %s is out of order after %s (the file is newest last)" % (n, date, prev))
        if DATE.match(date):
            prev = date
        if not body:
            problems.append("line %d: %s has no text" % (n, date))
        elif not SOURCE.search(body):
            problems.append("line %d: %s cites no link (pull, issue or document)" % (n, date))
    return problems


HEAD = """# Milestones

| when | what |
|---|---|
"""
GOOD = HEAD + "| 2026-12-01 | first **thing** ([#1](https://github.com/1bit-MONSTER/engine/pull/1)) |\n" \
            + "| 2026-12-02 | second ([#2](https://github.com/1bit-MONSTER/engine/pull/2)) |\n"


def self_test():
    fails = 0

    def arm(name, text, want_ok):
        nonlocal fails
        got = check(text)
        if (not got) != want_ok:
            print("FAIL %s (got: %s)" % (name, got or "ok"))
            fails += 1
        else:
            print("ok   %s" % name)

    arm("a dated, sourced table passes", GOOD, True)
    arm("a row without a source link fails", HEAD + "| 2026-12-01 | prose only |\n", False)
    arm("a row out of date order fails",
        HEAD + "| 2026-12-02 | a ([#1](https://github.com/1bit-MONSTER/engine/pull/1)) |\n"
             + "| 2026-12-01 | b ([#2](https://github.com/1bit-MONSTER/engine/pull/2)) |\n", False)
    arm("a non-ISO date fails",
        HEAD + "| 2026-12-1 | a ([#1](https://github.com/1bit-MONSTER/engine/pull/1)) |\n", False)
    arm("an empty body fails",
        HEAD + "| 2026-12-01 |  |\n", False)
    arm("a table with no rows fails", HEAD, False)
    print("self-test: %s" % ("PASS" if not fails else "FAIL (%d arm(s))" % fails))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--file", default=None)
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = a.file or os.path.join(root, "docs", "milestones.md")
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        print("doc_milestone_check: cannot read %s: %s" % (path, e))
        return 2
    problems = check(text)
    for p in problems:
        print("doc_milestone_check: %s" % p)
    if problems:
        return 1
    print("doc_milestone_check: %d milestone row(s), all dated, ordered, sourced" % len(rows(text)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
