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
"""Refuse a new fopen(..., "w"/"a") or std::ofstream in the tree's C and C++ sources (CodeQL
cpp/world-writable-file-creation).

fopen() creates with 0666 & ~umask -- world-writable under a permissive umask -- and follows a symlink planted at the
name. CodeQL reports each such site, and a PR that only touches nearby code inherits the alert as new: #1830 sat on a
CHANGES verdict for two dump sites it did not write. #2057 moved every write site onto npu/forward/include/file_create.h
(0600 dumps, at most 0644 for the head-image cache, O_NOFOLLOW), and this check keeps it that way: the next dump someone
adds will not know about the header, and CodeQL would otherwise find it a week later.

The same rule covers `std::ofstream`: it creates with 0666 & ~umask and follows a symlink exactly like fopen, and it is
how most dumps in `app/` were written before #2057 (the audio mel/xa dumps were the ones CodeQL kept reporting). That
half is a ratchet, not a wall: the tree still has sites from before the header, so `tools/ci/file_create_baseline.txt`
records them and only a site that is not in it fails -- migrate one, run `--baseline`, and the file shrinks. The `fopen`
half stays zero-tolerance, because #2057 migrated every one of them.

Both halves walk **tracked** files (`git ls-files`), which is what CI sees: a site in a file that is not yet `git add`ed reads
as clean, so run this after staging rather than before.

A line may keep the call when it says why, on the same line: `// file-create-ok: <reason>` (a /proc
pseudo-file, the Windows fallback, a test fixture). An empty reason does not count. Matches inside a // comment are
ignored, so prose that quotes the call is fine.

usage:
  tools/ci/file_create_check.py --check [--root DIR]
  tools/ci/file_create_check.py --baseline [--root DIR]   # after migrating sites
  tools/ci/file_create_check.py --self-test
"""
import argparse
import collections
import hashlib
import os
import re
import subprocess
import sys
import tempfile

PATTERN = re.compile(r'\bfopen\s*\([^;]*?,\s*"(?:w|a)[^"]*"')
MARKER = re.compile(r"file-create-ok:\s*\S")
EXTS = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp")
# std::ofstream f(path, ...) -- an open in the declaration. `std::ios::app` is still a create when the file is absent,
# so it is not exempt; only a declaration with no arguments (opened later) is left to OPENING below.
OFSTREAM_DECL = re.compile(r"\b(?:std::)?ofstream\s+[A-Za-z_]\w*\s*\(([^;]*)\)")
OPENING = re.compile(r"\b[A-Za-z_]\w*\.open\s*\(")
BASELINE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "file_create_baseline.txt")


def offending(text):
    """[(line_no, line)] of the write-mode fopen calls in `text` that carry no reason."""
    out = []
    for no, line in enumerate(text.splitlines(), 1):
        m = PATTERN.search(line)
        if not m:
            continue
        comment = line.find("//")
        if comment != -1 and comment < m.start():
            continue   # prose that quotes the call
        if line.lstrip().startswith(("*", "/*")):
            continue
        if MARKER.search(line):
            continue
        out.append((no, line.strip()))
    return out


def offending_ofstream(text):
    """[(line_no, line)] of the std::ofstream writes in `text` that carry no reason."""
    out = []
    for no, line in enumerate(text.splitlines(), 1):
        comment = line.find("//")
        code = line if comment == -1 else line[:comment]
        if line.lstrip().startswith(("*", "/*")) or MARKER.search(line):
            continue
        m = OFSTREAM_DECL.search(code)
        hit = bool(m and m.group(1).strip()) or bool(OPENING.search(code))
        if hit:
            out.append((no, line.strip()))
    return out


def site_id(rel, line):
    """A path plus a fingerprint of the line, so a re-indent or a move does not read as a new site."""
    return f"{rel} {hashlib.sha1(line.encode('utf-8', 'replace')).hexdigest()[:12]}"


def tracked_sources(root):
    r = subprocess.run(["git", "-C", root, "ls-files", "-z"], capture_output=True, check=True)
    return [p for p in r.stdout.decode().split("\0") if p.endswith(EXTS)]


def ofstream_sites(root):
    """Sorted [(site_id)] of every unreasoned std::ofstream write in the tree."""
    sites = []
    for rel in tracked_sources(root):
        try:
            with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        sites += [site_id(rel, line) for _, line in offending_ofstream(text)]
    return sorted(sites)


def read_baseline(path=None):
    try:
        with open(path or BASELINE_PATH, encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    except OSError:
        return []


def write_baseline(root, path=None):
    """Rewrite the ratchet, keeping whatever comment block already heads the file (the licence notice does)."""
    path = path or BASELINE_PATH
    header = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.startswith("#"):
                    break
                header.append(line)
    except OSError:
        pass   # no file yet, or nothing readable: a fresh baseline gets only the default header below
    if not header:
        header = ["# std::ofstream writes that predate the ratchet: migrate one, then rerun --baseline so this shrinks.\n"]
    sites = ofstream_sites(root)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(header)
        for site in sites:
            f.write(site + "\n")
    print(f"file_create_check: baseline now lists {len(sites)} std::ofstream site(s)")
    return 0


def check(root):
    bad = []
    for rel in tracked_sources(root):
        try:
            with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        bad += [(rel, no, line) for no, line in offending(text)]
    for rel, no, line in bad:
        print(f"{rel}:{no}: fopen for writing creates 0666 and follows a symlink: {line}")

    known = collections.Counter(read_baseline())
    now = collections.Counter(ofstream_sites(root))
    new = now - known
    for site in sorted(new.elements()):
        path, fingerprint = site.rsplit(" ", 1)
        print(f"{path}: std::ofstream #{fingerprint} writes 0666 and follows a symlink, and it is not in "
              f"tools/ci/file_create_baseline.txt")
    gone = known - now
    if gone:
        print(f"file_create_check: {sum(gone.values())} baselined std::ofstream site(s) are gone -- "
              "run --baseline to shrink the ratchet")

    if bad or new:
        if bad:
            print(f"file_create_check: {len(bad)} fopen site(s). Use onebit_fopen_private_wb / "
                  "onebit_fopen_shared_wb (npu/forward/include/file_create.h), or say why on the line: "
                  "// file-create-ok: <reason>")
        if new:
            print(f"file_create_check: {sum(new.values())} new std::ofstream site(s). Same two ways out: the openers "
                  "above, or // file-create-ok: <reason>")
        return 1
    print("file_create_check: no unreasoned fopen or std::ofstream write site")
    return 0


def self_test():
    fails = 0

    def t(ok, what):
        nonlocal fails
        print(("ok   " if ok else "FAIL ") + what)
        fails += 0 if ok else 1

    t(len(offending('FILE* f = fopen(path, "wb");')) == 1, "a plain write-mode fopen is refused")
    t(len(offending('if (std::FILE* f = std::fopen(path, "wb")) {')) == 1, "std::fopen inside an if is refused")
    t(len(offending('FILE* f = fopen(p, "a");')) == 1, "append mode is refused (it creates too)")
    t(len(offending('FILE* f = fopen(p, "w+");')) == 1, "w+ is refused")
    t(offending('FILE* f = fopen(p, "rb");') == [], "a read is fine")
    t(offending('FILE* f = fopen(p, "r+");') == [], "r+ does not create, so it is fine")
    t(offending('f = fopen("/proc/self/clear_refs", "w");  // file-create-ok: a /proc pseudo-file') == [],
      "a stated reason is accepted")
    t(len(offending('f = fopen(p, "w");  // file-create-ok:')) == 1, "an empty reason is not")
    t(offending('// fopen(path, "w") creates with 0666') == [], "prose in a // comment is ignored")
    t(offending(' * fopen(path, "w") in a block comment') == [], "prose in a block comment is ignored")
    t(offending('FILE* f = onebit_fopen_private_wb(path);') == [], "the openers themselves are fine")
    t(len(offending_ofstream('std::ofstream f(pre + "-mel.bin", std::ios::binary);')) == 1,
      "a std::ofstream declared with a path is refused")
    t(len(offending_ofstream('std::ofstream d(pre + "-mel.dims");')) == 1,
      "a std::ofstream in text mode is refused too (0666 is the create, not the mode)")
    t(len(offending_ofstream('std::ofstream f; f.open(path, std::ios::app);')) == 1,
      "an open() on a declared stream is refused, append included")
    t(offending_ofstream('std::ofstream f;') == [], "a declaration with no path is left to the open()")
    t(offending_ofstream('std::ifstream in(path, std::ios::binary);') == [], "reading is fine")
    t(offending_ofstream('std::ofstream f(p);  // file-create-ok: a test fixture') == [],
      "a stated reason is accepted on a stream")
    t(offending_ofstream('// std::ofstream f(pre + "-mel.bin");') == [], "prose about a stream is ignored")
    t(site_id("a.cpp", "  std::ofstream f(p);") == site_id("a.cpp", "  std::ofstream f(p);"),
      "the same line fingerprints the same way")
    t(site_id("a.cpp", "x") != site_id("a.cpp", "y"), "a different line does not")
    # End to end on a throwaway repository: one bad file fails the check, the fixed file passes it.
    with tempfile.TemporaryDirectory() as d:
        def git(*a):
            subprocess.run(["git", "-C", d, *a], check=True, capture_output=True)
        git("init", "-q")
        with open(os.path.join(d, "x.c"), "w") as f:
            f.write('void f(const char* p) { FILE* o = fopen(p, "wb"); }\n')
        git("add", "x.c")
        t(check(d) == 1, "--check fails on a tracked file with the pattern")
        with open(os.path.join(d, "x.c"), "w") as f:
            f.write('void f(const char* p) { FILE* o = onebit_fopen_private_wb(p); }\n')
        t(check(d) == 0, "--check passes once it uses the opener")
    with tempfile.TemporaryDirectory() as d:
        repo = os.path.join(d, "r")
        os.makedirs(repo)
        subprocess.run(["git", "-C", repo, "init", "-q"], check=True, capture_output=True)
        with open(os.path.join(repo, "y.c"), "w") as f:
            f.write('void g(const char* p) { std::ofstream o(p); }\n')   # a ratcheted site
        subprocess.run(["git", "-C", repo, "add", "y.c"], check=True, capture_output=True)
        base = os.path.join(d, "base.txt")
        with open(base, "w") as f:
            f.write("# Copyright 2099 someone\n# SPDX-License-Identifier: Apache-2.0\n")
        write_baseline(repo, base)
        with open(base, encoding="utf-8") as f:
            kept = f.read()
        t("# Copyright 2099 someone" in kept and "y.c " in kept,
          "--baseline keeps the notice already at the top and re-adds every site")
        t(len(read_baseline(base)) == 1, "the reader skips the comment block and sees one site")
    print("file_create_check self-test:", "ok" if fails == 0 else f"{fails} failed")
    return 0 if fails == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.baseline:
        return write_baseline(os.path.abspath(a.root))
    if a.check:
        return check(os.path.abspath(a.root))
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
