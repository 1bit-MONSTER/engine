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
"""doc_pin_citation_check.py -- a doc that cites `third_party/<x>/<file>:<line>` must be right at the pin.

Why this exists: `docs/one-binary.md` cited `tests/CMakeLists.txt:650`, then `:668` at `1e86b512`, then `:656` at
`8589cc95` -- three PRs each corrected one sentence, and each correction was right when it was written. Nothing was
wrong with the sentence except that it names a **pin** and a **line**, and a pin bump moves both. The failure is
quiet: the doc keeps saying "at the pin this page is written against" while the pin it names is two bumps old, or
the line number now points at an unrelated statement, and a reader who checks it finds the page disagreeing with the
tree.

What it checks, for every `third_party/<sub>/<path>:<N>` in docs/ and README.md:

  * the line exists at the submodule's **pinned** commit (`git ls-tree HEAD third_party/<sub>`), and
  * if the citation names a commit on the same line or the line before (`deadbeef`, 7-40 hex chars), that commit is
    a prefix of the pin -- a citation pinned to a superseded commit is a red, and
  * if a backticked snippet sits on the same line as the citation, that snippet appears on line N -- so a line that
    moved is caught by the sentence it was meant to support.

Exit: 0 every citation is right, 1 a citation is stale (each one is named), 2 cannot tell (no pin for that
submodule in this tree, or the citation's file cannot be read at the pin).
"""
import argparse
import os
import re
import subprocess
import sys

CITATION = re.compile(r"third_party/([A-Za-z0-9_.-]+)/([A-Za-z0-9_./-]+):(\d+)")
SHA = re.compile(r"\b([0-9a-f]{7,40})\b")
SNIPPET = re.compile(r"`([^`\n]{3,160})`")
EXIT_OK, EXIT_STALE, EXIT_CANNOT_TELL = 0, 1, 2


def run_git(root, *args):
    r = subprocess.run(["git", "-C", str(root)] + list(args), capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def pin_of(root, sub):
    """The gitlink commit this tree pins for `third_party/<sub>`, or None."""
    rc, out, _ = run_git(root, "ls-tree", "HEAD", "third_party/{}".format(sub))
    if rc != 0 or not out.strip():
        return None
    fields = out.split()
    return fields[2] if len(fields) >= 3 and fields[0] == "160000" else None


def line_at(root, sub, pin, path, n):
    """Line `n` of `third_party/<sub>/<path>` at `pin`, or None when it cannot be read."""
    rc, out, _ = run_git(root, "-c", "safe.directory=*", "-C", os.path.join("third_party", sub),
                         "show", "{}:{}".format(pin, path))
    if rc != 0:
        return None
    lines = out.splitlines()
    return lines[n - 1] if 0 < n <= len(lines) else None


def scan(root):
    """-> (findings, cannot_tell); each finding is a sentence naming the doc, the line and what is there."""
    findings, cannot = [], []
    for base, dirs, files in os.walk(str(root)):
        rel = os.path.relpath(base, str(root))
        if rel.startswith(".git") or rel.startswith("third_party") or rel.startswith("build"):
            dirs[:] = []
            continue
        for name in sorted(files):
            if not name.endswith(".md"):
                continue
            path = os.path.join(base, name)
            if rel == "." and name.lower() != "readme.md":
                continue                      # only README.md at the top level, every .md under docs/
            if rel != "." and not rel.startswith("docs"):
                continue
            with open(path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            lines = text.splitlines()
            for lineno, line in enumerate(lines, 1):
                # the pin a sentence names is often on the NEXT line (the sentence wraps); only follow it when the
                # continuation talks about a pin, so an unrelated sha in the next paragraph is not attributed here
                near = line
                if re.search(r"\bpin\b|written against", line, re.I) and lineno < len(lines):
                    near = line + " " + lines[lineno]
                elif re.search(r"\bpin\b|written against", lines[lineno - 2], re.I) and lineno > 1:
                    near = lines[lineno - 2] + " " + line
                for m in CITATION.finditer(line):
                    sub, cited, n = m.group(1), m.group(2), int(m.group(3))
                    where = "{}:{}".format(os.path.relpath(path, str(root)), lineno)
                    pin = pin_of(root, sub)
                    if pin is None:
                        cannot.append("{}: no pin for third_party/{} in this tree".format(where, sub))
                        continue
                    named = [s for s in SHA.findall(near) if not cited.endswith(s)]
                    for s in named:
                        if not pin.startswith(s):
                            findings.append(
                                "{}: cites {}/{} at `{}`, but this tree pins {} -- the citation names a "
                                "superseded commit".format(where, sub, cited, s, pin[:12]))
                    body = line_at(root, sub, pin, cited, n)
                    if body is None:
                        cannot.append("{}: cannot read {}:{} at pin {}".format(where, sub, cited, pin[:12]))
                        continue
                    for snippet in SNIPPET.findall(line):
                        # the citation itself is usually in backticks too; that is the address, not the content
                        if not snippet.strip() or "third_party/" in snippet:
                            continue
                        if snippet.strip() not in body:
                            findings.append(
                                "{}: says `{}` is at {}:{} at pin {}, but that line is `{}`".format(
                                    where, snippet.strip(), sub, n, pin[:12], body.strip()[:80]))
    return findings, cannot


def self_test():
    """Hermetic: a fake submodule with two pins, and the four citations that matter."""
    import tempfile
    fails = 0

    def arm(name, ok, detail=""):
        nonlocal fails
        print("{} {}".format("ok  " if ok else "FAIL", name) + ("  [{}]".format(detail) if detail and not ok else ""))
        if not ok:
            fails += 1

    with tempfile.TemporaryDirectory() as d:
        def git(*a, cwd=None):
            return subprocess.run(["git", "-C", cwd or d] + list(a), capture_output=True, text=True)

        git("init", "-q")
        git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "--allow-empty", "-m", "base")
        sub = os.path.join(d, "third_party", "x")
        os.makedirs(sub)
        git("init", "-q", cwd=sub)
        f = os.path.join(sub, "t.txt")
        with open(f, "w") as fh:
            fh.write("alpha\nplain line\nthe guard\n")
        git("add", "t.txt", cwd=sub)
        git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "p1", cwd=sub)
        pin1 = git("rev-parse", "HEAD", cwd=sub).stdout.strip()
        # pin2 moves the guard down a line
        with open(os.path.join(sub, "w.txt"), "w") as fh:
            fh.write("x\n")
        git("add", "w.txt", cwd=sub)
        git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "p2", cwd=sub)
        with open(os.path.join(sub, "t.txt"), "w") as fh:
            fh.write("alpha\nplain line\ninserted\nthe guard\n")
        git("add", "t.txt", cwd=sub)
        git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "p3", cwd=sub)
        pin3 = git("rev-parse", "HEAD", cwd=sub).stdout.strip()

        # the tree pins pin3 (guard at line 4)
        git("add", "third_party/x")
        git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "pin")

        os.makedirs(os.path.join(d, "docs"), exist_ok=True)
        doc = os.path.join(d, "docs", "p.md")

        def judge(text):
            with open(doc, "w") as fh:
                fh.write(text + "\n")
            return scan(d)

        f1, _ = judge("see `the guard` at `third_party/x/t.txt:4` at the pin this page names")
        arm("a citation that is right at the pin is clean", f1 == [], str(f1))

        f2, _ = judge("see `the guard` at `third_party/x/t.txt:3`")
        arm("a line that moved is a finding", len(f2) == 1 and ":3" in f2[0], str(f2))

        f3, _ = judge("see `the guard` at `third_party/x/t.txt:4` (pin " + pin1 + ")")
        arm("a citation naming a superseded pin is a finding",
            len(f3) == 1 and "superseded" in f3[0], str(f3))

        f4, _ = judge("see `the guard` at `third_party/x/t.txt:4` (pin " + pin3 + ")")
        arm("naming the pin this tree carries is clean", f4 == [], str(f4))

        # the pin a sentence names is usually on the NEXT line, because the sentence wraps: this is the shape that
        # made the real `docs/one-binary.md:57` invisible to the first version of this check
        f6, _ = judge("see `the guard` at `third_party/x/t.txt:4` at the pin this page\nis written against, " + pin1)
        arm("a pin named on the wrapped next line is still attributed to the citation",
            len(f6) == 1 and "superseded" in f6[0], str(f6))

        f5, cannot5 = judge("see `nope` at `third_party/missing/t.txt:1`")
        arm("an unpinned submodule is cannot-tell, not a pass",
            f5 == [] and len(cannot5) == 1 and "no pin" in cannot5[0], str(cannot5))

    print("self-test: {}".format("PASS" if not fails else "FAIL ({} arm(s))".format(fails)))
    return EXIT_OK if not fails else EXIT_STALE


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    findings, cannot = scan(a.root)
    for f in findings:
        print("STALE  " + f)
    for c in cannot:
        print("cannot tell: " + c)
    if findings:
        print("doc_pin_citation_check: {} stale citation(s)".format(len(findings)))
        return EXIT_STALE
    if cannot:
        print("doc_pin_citation_check: no stale citations; {} citation(s) could not be checked".format(len(cannot)))
        return EXIT_CANNOT_TELL if len(cannot) else EXIT_OK
    print("doc_pin_citation_check: every third_party citation is right at the pin")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
