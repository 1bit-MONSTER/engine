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
"""Harvests the roster-class corpus `tests/data/laya_pm_classes/cases.json`.

The point of this file is that no model labels anything. Every case's `class` is fixed by the
artifact it was cut from, and `why` names that artifact: a commit sha whose diff *is* source code,
a ctest row that exists, a doc section that contains the answer verbatim, an issue number whose
body enumerates more than one step. A synthetic set labelled by an LLM measures agreement with that
LLM; this one measures the router against facts the tree already holds.

    python3 tools/laya_pm_classes.py --fetch-issues      # once: writes the --issues cache (gitignored)
    python3 tools/laya_pm_classes.py --llama ../llama.cpp --out <dir>/cases.json
    python3 tools/laya_pm_classes.py --self-test --cases <dir>/cases.json

The corpus is NOT in git. It is 1.2 MB of JSON for 1,250 cases -- not reviewable by a person, and not
needed in the diff, because it is a pure function of this tree's git objects, its docs/config, a
second repo's history and the issue cache. `tests/data/laya_pm_classes/cases.json` is gitignored and
`tests/laya_pm_classes_corpus.py` (the `laya_pm_classes` ctest row) regenerates it into a scratch dir
at test time, then runs this file's `--self-test` and the rule layer over the result. What IS
committed is `tests/data/laya_pm_classes/sample.json`: ten cases per class (50), cut from the same
harvest by `--sample-per-class 10` with the ids, `why` evidence and dev/test split intact, so a
reviewer can read the shape of the data and the sample row has something real to check.

Inputs, all local: this checkout's git history, a second repo's history (--llama, the llama.cpp
fork), `docs/*.md` and `config/*.json` at HEAD, real build/ctest output (--ctest-log, --build-log),
and `--issues`, a `gh issue list --json` dump. The dump is the one input a checkout cannot rebuild:
issue bodies live in the tracker, not in git, so `plan` needs either the cache or `--fetch-issues`.
Without it the harvest produces the other four classes and says so -- it does not silently ship a
smaller corpus (`tests/laya_pm_classes_corpus.py` turns that into a loud SKIP).

Deterministic: the same commits, docs, logs and issue dump produce byte-identical output (every
variant choice is a crc32 of the item's source key, never `random`).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

CLASSES = ["code", "plan", "tool", "answer", "retrieve"]

# The roster's executor per class (config/laya-models-pm.json, docs/laya-models-pm.md). `tool` is
# `none`: deterministic work, no model is called.
EXECUTOR = {
    "code": "Qwen3-Coder-30B-A3B-HRX",
    "plan": "ZAYA1-8B-PM",
    "tool": "none",
    "answer": "ZAYA1-8B-PM",
    "retrieve": "Qwen3.8-27B-NVFP4-HRX",
}

KEYWORDS = {"return", "static", "struct", "define", "inline", "sizeof", "switch", "extern",
            "typedef", "operator", "constexpr", "namespace", "template", "typename", "virtual",
            "public", "private", "protected", "default", "override", "unsigned", "volatile",
            "explicit", "friend", "mutable", "decltype", "noexcept", "const_cast"}

PLACEHOLDERS = {"n", "x", "y", "m", "k", "t", "s", "true", "false", "none", "null", "empty", "todo",
                "foo", "bar", "baz", "...", "file", "dir", "path", "port", "url", "value", "name",
                "model", "class", "text", "num", "count", "secs", "ms"}


def load_json(path):
    """`json.load` with the handle closed on every path (a config read must not leak a descriptor)."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def crc(s):
    return zlib.crc32(s.encode("utf-8"))


def pick(key, options):
    return options[crc(key) % len(options)]


def git(repo, *args, check=True):
    p = subprocess.run(["git", "-C", repo] + list(args), capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError("git %s: %s" % (" ".join(args), p.stderr.strip()[:300]))
    return p.stdout


def clean(text, limit):
    text = re.sub(r"\r", "", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    nl = cut.rfind("\n")
    return (cut[:nl] if nl > 40 else cut).rstrip()


# ───────────────────────────────── code ─────────────────────────────────
# The payload is real source: a commit's diff, a commit's added lines, or a test's own assertion.
# The class is fixed by the payload being source text, not by what any model thinks of the request.

CODE_PATHS = ["*.cpp", "*.h", "*.hpp", "*.c", "*.py", "*.sh", ":(exclude)third_party",
              ":(exclude)tests/data", ":(exclude)docs"]
LICENSE_MARK = ("SPDX-License-Identifier", "Copyright 2026 bong", "Licensed under the Apache")


def commit_files(repo, sha):
    """(path, added, removed) for source files, largest diff first."""
    out = git(repo, "show", "--numstat", "--format=", sha)
    rows = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        a, d, path = parts
        if a == "-" or d == "-":
            continue
        if not re.search(r"\.(c|cc|cpp|h|hpp|cxx|py|sh|js|ts|go|rs)$", path):
            continue
        if path.startswith("third_party/"):
            continue
        rows.append((path, int(a), int(d)))
    rows.sort(key=lambda r: -(r[1] + r[2]))
    return rows


def boilerplate(lines):
    """True when a block is mostly the licence header rather than code."""
    if not lines:
        return True
    hits = sum(1 for l in lines if any(m in l for m in LICENSE_MARK))
    return hits * 3 >= len(lines)


def commit_diff(repo, sha, path, limit):
    out = git(repo, "show", "--format=", "--unified=2", sha, "--", path, check=False)
    head = []
    budget = 0
    for l in out.splitlines():
        if l.startswith("index "):
            continue
        if budget + len(l) + 1 > limit and head:
            break
        head.append(l)
        budget += len(l) + 1
    return "\n".join(head)


def harvest_code(repo, label, rev, quota):
    shas = git(repo, "log", "--no-merges", "-1500", "--format=%H", rev, "--", *CODE_PATHS).split()
    items = []
    fam_cycle = ["diff", "diff", "diff", "hunk", "change"]
    for sha in shas:
        if len(items) >= quota:
            break
        subject = git(repo, "show", "-s", "--format=%s", sha).strip()
        if not subject or subject.startswith("Merge "):
            continue
        files = commit_files(repo, sha)
        if not files:
            continue
        path = files[0][0]
        short = sha[:10]
        fam = fam_cycle[crc(sha) % len(fam_cycle)]
        if fam == "diff":
            payload = commit_diff(repo, sha, path, 420 + (crc(sha + "n") % 1200))
            if payload.count("\n") < 4 or boilerplate(payload.splitlines()[:12]):
                continue
            lead = pick(sha, [
                # explicit `+`: the sentence is one string wrapped over two lines, not two entries
                # that lost a comma (github-code-quality reads same-indent continuation as that).
                "Read this patch and tell me what it changes, and whether anything that calls into "
                + "it would break.",
                "Explain this diff: what does it do, and is any of it a bug?",
                "This is commit %s (%s). What does it change, and what breaks if I revert it?"
                % (short, subject),
                "Here is a patch I do not trust. Tell me what it actually touches and what it might "
                + "break.",
                "Walk me through this patch — what moved, and what still calls the old shape?",
            ])
            items.append({"text": lead + "\n\n" + payload,
                          "why": "%s commit %s (%s) changes %s; the payload is that commit's own diff, "
                                 "so the request carries source text" % (label, short, subject, path),
                          "split_key": "commit:" + sha})
        elif fam == "hunk":
            out = git(repo, "show", "--format=", "--unified=0", sha, "--", path, check=False)
            added = [l[1:] for l in out.splitlines() if l.startswith("+") and not l.startswith("+++")]
            body = "\n".join(added).strip()
            if len(body) < 200 or boilerplate(added[:10]):
                continue
            body = clean(body, 1200)
            lead = pick(sha, [
                "Review the new code in %s and tell me what you would change:" % path,
                "Is this safe to land? It is the new half of %s:" % path,
                "Look at what this adds to %s — correctness first, then style:" % path,
                "Check the added block in %s for a leak, an off-by-one or a missing error path:" % path,
            ])
            items.append({"text": lead + "\n\n" + body,
                          "why": "%s commit %s (%s) adds exactly these lines to %s"
                                 % (label, short, subject, path),
                          "split_key": "commit:" + sha})
        else:
            out = git(repo, "show", "--format=", "--unified=2", sha, "--", path, check=False)
            removed = [l[1:] for l in out.splitlines() if l.startswith("-") and not l.startswith("---")]
            old = clean("\n".join(removed), 900)
            if len(old) < 140 or boilerplate(removed[:10]):
                continue
            lead = pick(sha, [
                "%s needs this change in %s: %s. The code there today is:" % (label, path, subject),
                "Make this change in %s — %s. What is there now:" % (path, subject),
                "In %s, do what this commit does: %s. Current text:" % (path, subject),
            ])
            items.append({"text": lead + "\n\n" + old + "\n\nMake the change and keep the build green.",
                          "why": "%s commit %s (%s) deletes those lines from %s; the request quotes the "
                                 "code it replaces" % (label, short, subject, path),
                          "split_key": "commit:" + sha})
    return items


def harvest_code_tests(engine, quota):
    """`code` items from real ctest rows whose assertion text is in the tree."""
    out = git(engine, "show", "HEAD:CMakeLists.txt")
    rows = []
    for i, line in enumerate(out.splitlines(), 1):
        m = re.search(r"add_test\(NAME (\w+)\s+COMMAND\s+(\S+)", line)
        if not m:
            continue
        name, cmd = m.group(1), m.group(2)
        src = None
        for cand in ("tests/%s.cpp" % name, "tests/%s_test.cpp" % name,
                     cmd if cmd.endswith(".cpp") else ""):
            if cand and os.path.exists(os.path.join(engine, cand)):
                src = cand
                break
        if not src:
            continue
        rows.append((name, src, i))
    items = []
    for name, path, line_no in rows:
        if len(items) >= quota:
            break
        try:
            with open(os.path.join(engine, path), encoding="utf-8", errors="replace") as f:
                src = f.read().splitlines()
        except OSError:
            continue
        hit = None
        for j, l in enumerate(src, 1):
            if re.search(r"\b(check|CHECK|assert|REQUIRE|expect)\s*\(", l) and len(l.strip()) > 40:
                hit = j
                break
        if not hit:
            continue
        ctx = clean("\n".join(src[hit - 1:hit + 2]), 700)
        if len(ctx) < 80:
            continue
        lead = pick(name, [
            "The `%s` ctest row is failing on my branch. It dies here:" % name,
            "`%s` went red. The check it dies on:" % name,
            "Fix the failing test `%s` — this is the assertion that trips:" % name,
            "`%s` fails on this machine and the assertion below is where it stops. Find the cause:"
            % name,
        ])
        items.append({"text": lead + "\n\n" + ctx + "\n\nFind the cause in %s and fix it." % path,
                      "why": "ctest row `%s` is registered at CMakeLists.txt:%d with source %s:%d, and the "
                             "payload is that file's own assertion" % (name, line_no, path, hit),
                      "split_key": "test:" + name})
    return items


# ───────────────────────────────── tool ─────────────────────────────────
# A deterministic action whose exact command exists: a registered ctest row, a grep, a git query,
# a build target, a count, a checksum. `expect` is the command; no model is called for any of them.

def ctest_rows(engine, ctest_log=""):
    if ctest_log and os.path.exists(ctest_log):
        with open(ctest_log, encoding="utf-8", errors="replace") as f:
            out = f.read()
    else:
        out = subprocess.run(["ctest", "--test-dir", os.path.join(engine, "build"), "-N"],
                             capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        m = re.search(r"Test #\d+: (\S+)", line)
        if m:
            rows.append(m.group(1))
    return rows


def source_symbols(engine, want):
    """Identifiers that really occur in >=3 source files (verified), taken from the headers."""
    cands = []
    for base in ("laya", "app", "include", "moe", "npu", "src"):
        d = os.path.join(engine, base)
        if not os.path.isdir(d):
            continue
        for dirpath, _dirs, files in os.walk(d):
            for f in sorted(files):
                if not f.endswith((".h", ".hpp")):
                    continue
                try:
                    with open(os.path.join(dirpath, f), encoding="utf-8", errors="replace") as fh:
                        text = fh.read()
                except OSError:
                    continue
                for l in text.splitlines():
                    m = re.match(r"^(?:[A-Za-z_][\w:<>,&*\s]{0,40}?\s)?([a-z][a-z0-9_]{5,30})\s*\(",
                                 l)
                    if m and m.group(1) not in KEYWORDS:
                        cands.append(m.group(1))
    out = []
    for sym in sorted(set(cands)):
        if len(out) >= want:
            break
        res = subprocess.run(["git", "-C", engine, "grep", "-l", "-w", sym, "--", "*.cpp", "*.h"],
                             capture_output=True, text=True).stdout.strip().splitlines()
        if len(res) >= 3:
            out.append((sym, len(res)))
    return out


def churn_paths(engine, want):
    out = git(engine, "log", "--since=120 days ago", "--name-only", "--format=", "HEAD").splitlines()
    counts = {}
    for p in out:
        p = p.strip()
        if not p or p.count("/") > 4:
            continue
        counts[p] = counts.get(p, 0) + 1
    keep = []
    for p, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        if len(keep) >= want:
            break
        if n < 3 or not os.path.exists(os.path.join(engine, p)):
            continue
        keep.append((p, n))
    return keep


def harvest_tool(engine, quota, ctest_log=""):
    cmake = git(engine, "show", "HEAD:CMakeLists.txt").splitlines()
    where = {}
    for i, line in enumerate(cmake, 1):
        m = re.search(r"add_test\(NAME (\w+)", line)
        if m and m.group(1) not in where:
            where[m.group(1)] = i
    targets = sorted(set(re.findall(r"add_executable\((\w+)", "\n".join(cmake))))
    items = []

    def add(text, why, expect, key):
        items.append({"text": text, "why": why, "expect": expect, "split_key": key})

    # 1. run a registered row: the most common deterministic step in this tree
    for name in ctest_rows(engine, ctest_log):
        if len(items) >= int(quota * 0.40):
            break
        add(pick(name, [
            "Run the `%s` ctest row and tell me whether it passed." % name,
            "`%s` — is it green right now? Run it and give me the last line." % name,
            "Run only `%s` and report the exit code." % name,
            "Kick off `%s` and paste what it prints on failure." % name,
            "Does `%s` pass on this box? Run it, do not guess." % name,
            ]),
            "ctest row `%s` is registered%s; `ctest -N` lists it, so the action is one command"
            % (name, (" at CMakeLists.txt:%d" % where[name]) if name in where else " in this build"),
            "ctest --test-dir build -R '^%s$' --output-on-failure" % name, "ctest:" + name)
    # 2. grep for a symbol that exists (count verified now)
    for sym, nfiles in source_symbols(engine, int(quota * 0.18)):
        add(pick(sym, [
            "List every file under the tree that mentions `%s`, with line numbers." % sym,
            "Where is `%s` used? Give me file and line for each hit." % sym,
            "Grep the tree for `%s` and count how many files match." % sym,
            "Which translation units include `%s`? Show me the hits." % sym,
            ]),
            "`git grep -w %s` matches %d files at this commit, so the answer is a deterministic "
            "search, not a judgement" % (sym, nfiles),
            "git grep -n -w %s -- '*.cpp' '*.h'" % sym, "grep:" + sym)
    # 3. count occurrences in one real file
    files = [p for p in ("laya/route.cpp", "laya/models.cpp", "laya/scorer.cpp", "app/pm.cpp",
                         "app/serve.cpp", "app/route_eval.cpp", "docs/laya.md", "docs/pm.md",
                         "config/laya-models-pm.json", "tests/laya_models_test.cpp")
             if os.path.exists(os.path.join(engine, p))]
    syms = [s for s, _n in source_symbols(engine, 60)]
    made = 0
    for i, sym in enumerate(syms):
        if made >= int(quota * 0.16):
            break
        path = files[i % len(files)]
        cnt = git(engine, "grep", "-c", "-w", sym, "--", path, check=False).strip()
        n = cnt.split(":")[-1] if cnt else "0"
        if not n.isdigit() or int(n) < 2:
            continue
        add(pick(sym, [
            "How many times does `%s` occur in %s?" % (sym, path),
            "Count the occurrences of `%s` in %s." % (sym, path),
            ]),
            "`git grep -c -w %s -- %s` = %s at this commit" % (sym, path, n),
            "git grep -c -w %s -- %s" % (sym, path), "count:%s:%s" % (sym, path))
        made += 1
    # 4. git history questions about real, churning paths
    for path, n in churn_paths(engine, int(quota * 0.12)):
        add(pick(path, [
            "How many commits touched %s in the last 90 days?" % path,
            "Give me the commit count for %s since 90 days ago." % path,
            "Is %s churning? Count its commits over the last three months." % path,
            "Which change has %s seen most recently? Start from a commit count." % path,
            ]),
            "`git log --since=120.days --name-only` counts %d commits touching %s at this commit; the "
            "exact window is one command" % (n, path),
            "git rev-list --count --since='90 days ago' HEAD -- %s" % path, "gitlog:" + path)
    # 5. build targets that exist
    for t in targets:
        if len(items) >= int(quota * 0.94):
            break
        add(pick(t, [
            "Configure a Release build and build only the `%s` target." % t,
            "Build `%s` on its own and tell me if it links." % t,
            ]),
            "`%s` is an executable target in CMakeLists.txt; the build is one command" % t,
            "cmake --build build -j 8 --target %s" % t, "target:" + t)
    # 6. tree / count / checksum: one command, no judgement
    misc = [
        ("Is the working tree clean, and if not, which files are modified?",
         "git status --porcelain", "the answer is the command's output, not a judgement"),
        ("How many ctest rows does this build register?",
         "ctest --test-dir build -N | tail -1", "`ctest -N` prints the total on its last line"),
        ("Count the lines in docs/npu.md and tell me the number.",
         "wc -l docs/npu.md", "the file is in the tree; `wc -l` answers it"),
        ("What is the sha256 of the built `build/1bit` binary?",
         "sha256sum build/1bit", "the binary is in the tree; `sha256sum` answers it"),
        ("How many `add_test` rows does the top-level CMakeLists register?",
         "grep -c 'add_test(' CMakeLists.txt", "the count is a grep, not an answer"),
        ("Which files under `laya/` are newer than `config/laya.json`?",
         "find laya -newer config/laya.json -type f", "a timestamp comparison over the tree"),
        ("Apply `npu-profile-gate-pr2108.patch` to the tree and tell me whether it applied.",
         "git apply --check npu-profile-gate-pr2108.patch",
         "the patch file is tracked; `git apply` decides"),
        ("What does `git diff --stat` report for the current tree?",
         "git diff --stat", "the diff stat is the answer"),
        ("List the five largest files tracked in the tree.",
         "git ls-files -z | xargs -0 du -k | sort -rn | head -5", "a size sort over `git ls-files`"),
        ("Which branch am I on and what is its upstream?",
         "git status -sb | head -1", "git answers it directly"),
        ("Show the last three commits with their file counts.",
         "git log -3 --stat --format='%h %s'", "the log is the answer"),
        ("Does `build/1bit route --help` list `--eval`?",
         "build/1bit route --help | grep -- --eval", "the binary's own help text decides"),
        ("How many tracked files under `tests/` are executable shell scripts?",
         "git ls-files -s tests | awk '$1==\"100755\" && /\\.sh$/'" ,
         "the mode bits in the index decide, not a reading of the files"),
        ("Which files under `docs/` are larger than 50 KiB?",
         "find docs -size +50k -type f", "a size query over the tree"),
        ("Show the five most recent tags.",
         "git tag --sort=-creatordate | head -5", "git lists them"),
        ("What is the byte size of `config/laya-models-pm.json`?",
         "wc -c config/laya-models-pm.json", "`wc -c` answers it"),
    ]
    for text, cmd, why in misc:
        add(text, cmd + ": " + why, cmd, "cmd:" + cmd)
    return items


# ─────────────────────────────── retrieve ───────────────────────────────
# A long excerpt from a real document or a real log, and a question whose answer is a literal
# substring of that excerpt. The validator refuses a case whose `expect` is not in its `text`.

FACT_PATTERNS = [
    (re.compile(r"`([^`\n]{2,48})`\s*\((\d+(?:\.\d+)?)\)"),
     "what value does the passage give for `{k}`?", 1, 2),
    (re.compile(r"`(--[a-z0-9][a-z0-9-]+)\s+([^`\n]{2,24})`"),
     "what value does the passage give for `{k}`?", 1, 2),
    (re.compile(r"^\|\s*`([^`|\n]{2,32})`\s*\|\s*([^|\n]{2,64}?)\s*\|", re.M),
     "which entry does the `{k}` row of the table name?", 1, 2),
    (re.compile(r"`([^`\n]{3,40})`\s+is\s+`([^`\n]{3,60})`"),
     "what does the passage say `{k}` is?", 1, 2),
    (re.compile(r"(\d+)\s+(cases|requests|rows|tests|classes|items|subtasks|rounds)\b"),
     "how many {k} does the passage report?", 2, 1),
    (re.compile(r"\b([0-9a-f]{12,40})\b"), "which commit hash does the passage name?", 1, 1),
]

LEADS = [
    "From the passage below, {q} Quote it word for word.",
    "Read the text below and answer from it only: {q}",
    "In the passage below, {q} Answer with the passage's own words.",
    "Using only the text below, {q}",
]


def sections(text):
    lines = text.splitlines()
    out, head, start, buf = [], None, 0, []
    for i, l in enumerate(lines, 1):
        if re.match(r"^#{1,4} ", l):
            if buf and head is not None:
                out.append((head, "\n".join(buf), start))
            head, buf, start = l.lstrip("# ").strip(), [], i
        else:
            buf.append(l)
    if buf and head is not None:
        out.append((head, "\n".join(buf), start))
    return out


def weak(val):
    v = val.strip()
    if not re.search(r"[A-Za-z0-9]", v):
        return True
    if v.lower() in PLACEHOLDERS:
        return True
    if re.match(r"^[<\[].*[>\]]$", v) or "..." in v or "\u2026" in v:  # <mmproj.gguf>, <dir>
        return True
    if v.isdigit():
        return len(v) < 2 or v in ("0", "1", "2", "3", "10")
    if v.isupper() and len(v) <= 4:  # FILE, DIR, PATH: metavariables, not values
        return v not in ("CPU", "NPU", "GPU", "HRX", "GGUF", "NPU2", "XDNA", "API", "URL")
    if re.match(r"^(0x\d+|v?\d+\.\d+)", v):  # 0x38, v7.4-rc1, 1.2.3
        return True
    return len(v) < 3


def doc_retrieve(engine, quota):
    docs = ["docs/" + n for n in sorted(os.listdir(os.path.join(engine, "docs"))) if n.endswith(".md")]
    docs += [n for n in ("KNOWN-ISSUES.md", "README.md", "ROADMAP.md")
             if os.path.exists(os.path.join(engine, n))]
    items = []
    for path in docs:
        if len(items) >= quota:
            break
        with open(os.path.join(engine, path), encoding="utf-8", errors="replace") as f:
            full = f.read()
        for head, body, start in sections(full):
            if len(items) >= quota:
                break
            body = body.strip()
            if len(body) < 240:
                continue
            excerpt = clean(body, 1600)
            if len(excerpt) < 240:
                continue
            used = set()
            for pat, tmpl, gk, gv in FACT_PATTERNS:
                if len(items) >= quota:
                    break
                for m in pat.finditer(excerpt):
                    key = m.group(gk).strip()
                    # the quote has to be a verbatim substring of the payload: keep the raw capture
                    # unless the de-backticked form also occurs
                    raw = m.group(gv).strip()
                    val = raw
                    for cand in (raw.replace("`", ""), raw.replace("`", "").strip(" ,")):
                        if cand and cand in excerpt:
                            val = cand
                            break
                    if weak(key) or weak(val) or len(val) > 64 or val in used:
                        continue
                    # the quote must name this passage's answer
                    if excerpt.count(val) > (2 if val.isdigit() else 1):
                        continue
                    q = tmpl.replace("{k}", key)
                    items.append({
                        "text": pick(path + head + val, LEADS).replace("{q}", q) + "\n\n" + excerpt,
                        "why": "%s:%d (section `%s`) states `%s` in the pattern this question quotes, "
                               "so the answer is a quote from the payload" % (path, start, head, val),
                        "expect": val,
                        "split_key": "doc:" + path,
                    })
                    used.add(val)
                    break
                if len(used) >= 3:
                    break
    return items


def log_retrieve(log_text, why, needles, quota):
    """Window excerpts around lines of one real log; the answer is the line itself."""
    lines = log_text.splitlines()
    items = []
    for needle, question in needles:
        if len(items) >= quota:
            break
        idx = next((i for i, l in enumerate(lines) if needle in l), None)
        if idx is None:
            continue
        a, b = max(0, idx - 14), min(len(lines), idx + 15)
        excerpt = clean("\n".join(lines[a:b]), 1500)
        if needle not in excerpt:
            continue
        items.append({
            "text": question.replace("{n}", needle) + "\n\n" + excerpt,
            "why": "%s contains `%s` verbatim at its line %d" % (why, needle, idx + 1),
            "expect": needle,
            "split_key": "log:" + why,
        })
    return items


# ──────────────────────────────── plan ─────────────────────────────────
# Real tracker issues that enumerate more than one step and have an outcome (closed).

PLAN_LEADS = [
    "Plan this for me — the steps in order, and what each one delivers: %s\n\nWhere it stands: %s",
    "I do not want the patch yet, I want the order of work: %s\n\n%s",
    "Break this into steps with one deliverable each: %s\n\n%s",
    "What is the sequence to close this out? %s\n\n%s",
    "Work out how to land this, step by step: %s\n\n%s",
]


def harvest_plan(issues, quota, min_steps=2):
    items = []
    for it in issues["issues"]:
        if len(items) >= quota:
            break
        if it.get("state") != "CLOSED":
            continue
        body = (it.get("body") or "").replace("\r", "")
        if len(body) < 220:
            continue
        # `steps` was counted on the untruncated body when the dump was taken
        steps = it.get("steps") or len(re.findall(r"(?m)^\s*(?:- \[[ xX]\]|\d+\.\s|[-*]\s+\S)", body))
        if steps < min_steps:
            continue
        head = []
        for para in body.split("\n\n"):
            p = para.strip()
            if not p or p.startswith(("```", "|", "    ", "#")):
                continue
            head.append(re.sub(r"\s+", " ", p))
            if sum(len(h) for h in head) > 380:
                break
        ctx = clean(" ".join(head), 430)
        if len(ctx) < 60:
            continue
        title = re.sub(r"\s+", " ", it["title"]).strip().rstrip(".")
        items.append({
            "text": pick(str(it["number"]), PLAN_LEADS) % (title, ctx),
            "why": "engine#%d (%s, closed %s) enumerates %d steps in its body; the issue is the "
                   "artifact that needs sequencing, and its closed state is the outcome"
                   % (it["number"], it.get("state"), (it.get("closedAt") or "")[:10], steps),
            "split_key": "issue:%d" % it["number"],
        })
    return items


# ─────────────────────────────── answer ────────────────────────────────
# One paragraph answers each: a config row's fields, or a definition sentence in a doc.

def harvest_answer_config(engine, quota):
    items = []

    def add(text, why, expect, key):
        items.append({"text": text, "why": why, "expect": expect, "split_key": key})

    table = load_json(os.path.join(engine, "config/laya-models-pm.json"))
    for cls, row in table["classes"].items():
        add("Which device does the `%s` class of the PM roster run on, and what context size does it "
            "set?" % cls,
            "config/laya-models-pm.json: classes.%s.device = %s, args = %s"
            % (cls, row["device"], row.get("args")),
            "%s, %s" % (row["device"], ", ".join(row.get("args", []))), "cfg:laya-models-pm")
        add("Which model file does the `%s` class name, and under what alias?" % cls,
            "config/laya-models-pm.json: classes.%s.model = %s, alias = %s"
            % (cls, row["model"], row["alias"]),
            "%s (%s)" % (os.path.basename(row["model"]), row["alias"]), "cfg:laya-models-pm")
        add("In one paragraph: what kind of work is the `%s` class for?" % cls,
            "config/laya-models-pm.json: question.classes.%s is the roster's own one-line definition"
            % cls, table["question"]["classes"][cls], "cfg:laya-models-pm")
    add("What does the roster say is the class a low-confidence step takes, and to what floor?",
        "config/laya-models-pm.json: default = %s, min_confidence = %s"
        % (table["default"], table["min_confidence"]),
        "`%s`, min_confidence %s" % (table["default"], table["min_confidence"]), "cfg:laya-models-pm")

    experts = load_json(os.path.join(engine, "config/pm-experts.json"))
    for label, name in sorted(experts["pm"]["routes"].items()):
        if not name:
            add("With `--pm-router laya`, what happens to a request the router calls `%s`?" % label,
                "config/pm-experts.json: pm.routes.%s = \"\" (no expert)" % label,
                "it is left to the PM, which answers it itself", "cfg:pm-routes")
            continue
        item = next((e for e in experts["experts"] if e["expert"] == name), None)
        if not item:
            continue
        add("With `--pm-router laya`, which expert does the router's `%s` class delegate to, and what "
            "is that expert for?" % label,
            "config/pm-experts.json: pm.routes.%s = %s, experts[%s].use_when" % (label, name, name),
            "%s — %s" % (name, item["use_when"]), "cfg:pm-routes")
    for e in experts["experts"]:
        add("What is the `%s` expert for, in one paragraph?" % e["expert"],
            "config/pm-experts.json: experts[%s].use_when" % e["expert"], e["use_when"],
            "cfg:pm-routes")
    add("What is `pm.routes_min_confidence` set to, and what does a class below it do?",
        "config/pm-experts.json: pm.routes_min_confidence = %s" % experts["pm"]["routes_min_confidence"],
        "%s; the request is left to the PM" % experts["pm"]["routes_min_confidence"], "cfg:pm-routes")

    policy = load_json(os.path.join(engine, "config/route-policy.json"))
    for cls, row in sorted(policy.get("classes", {}).items()):
        add("Which device does the route policy pick for the `%s` class, and why?" % cls,
            "config/route-policy.json: classes.%s" % cls,
            json.dumps(row, ensure_ascii=False), "cfg:route-policy")
    add("What is the route policy's confidence floor, and what happens to a class below it?",
        "config/route-policy.json: min_confidence = %s, default = %s"
        % (policy.get("min_confidence"), policy.get("default")),
        "min_confidence %s, and the class takes the default device (%s)"
        % (policy.get("min_confidence"), policy.get("default")), "cfg:route-policy")

    schema_path = os.path.join(engine, "config/zaya-plan.schema.json")
    if os.path.exists(schema_path):
        flat = json.dumps(load_json(schema_path))
        m = re.search(r'"kind":\s*\{[^}]*?"enum":\s*\[([^\]]*)\]', flat)
        if m:
            kinds = re.findall(r'"(\w+)"', m.group(1))
            add("Which `kind` values may a ZAYA plan subtask carry?",
                "config/zaya-plan.schema.json: properties.kind.enum = %s" % kinds,
                ", ".join(kinds), "cfg:zaya-schema")
        m = re.search(r'"maxItems":\s*(\d+)', flat)
        if m:
            add("How many subtasks may one ZAYA plan hold at most?",
                "config/zaya-plan.schema.json: maxItems = %s" % m.group(1),
                m.group(1), "cfg:zaya-schema")

    game_path = os.path.join(engine, "config/laya-models-game.json")
    if os.path.exists(game_path):
        game = load_json(game_path)
        for cls, row in game["classes"].items():
            add("In the game agent's model table, which model and device does the `%s` class use?" % cls,
                "config/laya-models-game.json: classes.%s.model = %s, device = %s"
                % (cls, row.get("model"), row.get("device")),
                "%s on %s" % (row.get("model"), row.get("device")), "cfg:laya-models-game")
            if game.get("question", {}).get("classes", {}).get(cls):
                add("What does the game agent's table say the `%s` class is for?" % cls,
                    "config/laya-models-game.json: question.classes.%s" % cls,
                    game["question"]["classes"][cls], "cfg:laya-models-game")

    first_path = os.path.join(engine, "config/laya-first.json")
    if os.path.exists(first_path):
        first = load_json(first_path)
        add("What is `laya-first`'s default model, and what does its pull budget control?",
            "config/laya-first.json: default_model = %s, pull_budget_s = %s"
            % (first.get("default_model"), first.get("pull_budget_s")),
            "%s, with a pull budget of %s seconds"
            % (first.get("default_model"), first.get("pull_budget_s")), "cfg:laya-first")

    laya = load_json(os.path.join(engine, "config/laya.json"))
    add("Which Hugging Face repo and revision does the Laya checkpoint pin?",
        "config/laya.json: repo = %s, revision = %s" % (laya["repo"], laya["revision"]),
        "%s at %s" % (laya["repo"], laya["revision"]), "cfg:laya")
    add("Which GGUF does the router's fast path run, and from which repo?",
        "config/laya.json: gguf.repo = %s, gguf.files = %s"
        % (laya["gguf"]["repo"], laya["gguf"]["files"]),
        "%s from %s" % (laya["gguf"]["files"][0], laya["gguf"]["repo"]), "cfg:laya")
    return items[:quota]


def harvest_answer_docs(engine, quota):
    """A definition sentence about a backticked term: one paragraph, prose out."""
    items = []
    docs = ["docs/" + n for n in sorted(os.listdir(os.path.join(engine, "docs"))) if n.endswith(".md")]
    for path in docs:
        if len(items) >= quota:
            break
        with open(os.path.join(engine, path), encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f, 1):
                if len(items) >= quota:
                    break
                l = line.strip()
                if not l or l.startswith(("|", "#", "```", "<!--", "//", "* ", "-", ">")):
                    continue
                m = re.match(r"^([^`\n]{6,90})`([^`\n]{2,42})`([^`\n]{12,170})$", l)
                if not m:
                    continue
                pre, term, post = m.groups()
                if not re.search(r"\b(is|are|means|defaults to|returns|takes|runs|names|costs)\b",
                                 pre + post):
                    continue
                if len(pre + term + post) > 280 or weak(term):
                    continue
                items.append({
                    "text": pick(term + path, [
                        "What does `%s` mean here, in one short paragraph?" % term,
                        "Explain `%s` in a sentence or two — what is it for?" % term,
                        "Briefly: what is `%s`?" % term,
                        "In a paragraph, what is `%s` and when would I use it?" % term,
                    ]),
                    "why": "%s:%d states it in one sentence, so a paragraph answers it with no command and "
                           "no patch" % (path, i),
                    "expect": (pre + "`" + term + "`" + post).strip(),
                    "split_key": "doc:" + path,
                })
    return items


CURATED_ANSWER = [
    ("Why does the PM roster keep `plan` and `answer` on the same model?",
     "docs/laya-models-pm.md:42",
     "they are the same model doing two different jobs: the contract differs (a grammar-constrained "
     "plan vs free prose), not the weights"),
    ("Why does the `tool` class have a row at all if no model is called?",
     "docs/laya-models-pm.md:48",
     "the format has no null row, so `tool` shares the PM's row; nothing in the PM path sends a tool "
     "subtask there — the executor runs it"),
    ("What decides the class when the router is unsure, and why that one?",
     "docs/laya-models-pm.md:54",
     "`answer`, because a step Laya is unsure about is one the PM answers itself, the only choice that "
     "cannot send work to the wrong specialist"),
    ("What does the router see of a request before it decides?",
     "docs/laya.md:249",
     "the request text; a state of 1024 characters or more is long_doc without a model call"),
    ("Why is the Laya decision paid once per conversation rather than per turn?",
     "docs/laya.md:102",
     "serve caches the class by the conversation's opening, so later turns skip the decision"),
    ("What does a routed reply carry so a caller can tell what happened?",
     "docs/laya.md:96",
     "an X-1bit-Route header with the class, the confidence and the device"),
    ("Why does the router ask about the request instead of the device?",
     "docs/laya.md:80",
     "asked directly which device should run a request, Laya picked the same one whatever the request, "
     "so it answers a question about the request instead"),
    ("What makes a class unreachable in production even when the router names it?",
     "docs/pm.md:158",
     "a confidence below pm.routes_min_confidence leaves the request to the PM, so the class's expert "
     "is never called"),
    ("What enforces the plan contract while the plan is decoded?",
     "docs/zaya-plan.md",
     "a JSON Schema for the validator and a GBNF grammar that makes anything else unrepresentable "
     "while it is decoded"),
    ("How does the roster stay in step with the plan schema?",
     "docs/laya-models-pm.md:145",
     "a test asserts the table's classes are exactly the schema's kind enum, so the roster and the "
     "plan contract cannot drift"),
]


# ─────────────────────────────── assembly ──────────────────────────────

def assign_splits(items):
    """dev/test disjoint by split key and balanced inside each class."""
    by_class = {}
    for it in items:
        by_class.setdefault(it["class"], []).append(it)
    for cls, group in by_class.items():
        keys = sorted({it["split_key"] for it in group})
        split = {k: ("dev" if i % 2 == 0 else "test") for i, k in enumerate(keys)}
        for it in group:
            it["split"] = split[it["split_key"]]


def build(args):
    engine = args.engine
    # The issue dump is the one input git cannot reproduce (#3700 review): a checkout has no issue
    # bodies. Absent, the `plan` family is empty and the document records why -- the ctest row reads
    # that and skips with a reason instead of measuring four classes and calling it five.
    issues = None
    if args.issues and os.path.exists(args.issues):
        issues = load_json(args.issues)
    q = args.quota
    fam = {}
    fam["code-engine"] = harvest_code(engine, "engine", "HEAD", int(q * 0.62))
    fam["code-llama"] = harvest_code(args.llama, "llama.cpp", "HEAD", int(q * 0.30))
    fam["code-tests"] = harvest_code_tests(engine, int(q * 0.16))
    fam["tool"] = harvest_tool(engine, q, args.ctest_log)
    fam["retrieve-docs"] = doc_retrieve(engine, int(q * 0.66))
    if args.ctest_log and os.path.exists(args.ctest_log):
        with open(args.ctest_log, encoding="utf-8", errors="replace") as f:
            ctest_log = f.read()
    else:
        ctest_log = subprocess.run(["ctest", "--test-dir", os.path.join(engine, "build"), "-N"],
                                   capture_output=True, text=True).stdout
    needles = []
    for line in ctest_log.splitlines():
        m = re.search(r"Test #(\d+): (\S+)", line)
        if m:
            needles.append(("Test #%s: %s" % (m.group(1), m.group(2)),
                            "In the test list below, quote the row for `%s` — number included."
                            % m.group(2)))
    log_r = log_retrieve(ctest_log, "the `ctest -N` output of this build", needles, int(q * 0.34))
    if args.build_log and os.path.exists(args.build_log):
        with open(args.build_log, encoding="utf-8", errors="replace") as f:
            blog = f.read()
        bn = [(l.strip(), "In the build log below, quote the line `{n}`.")
              for l in blog.splitlines() if "Linking CXX executable" in l]
        log_r += log_retrieve(blog, "the `cmake --build` log of this checkout", bn[:3], 3)
        last = [l for l in blog.splitlines() if l.strip()][-1:]
        if last:
            log_r += log_retrieve(blog, "the `cmake --build` log of this checkout",
                                  [(last[0].strip(), "In the build log below, quote its last line.")], 1)
    if args.build_log and os.path.exists(args.build_log):
        with open(args.build_log, encoding="utf-8", errors="replace") as f:
            blog = f.read()
        nn = []
        for l in blog.splitlines():
            m = re.match(r"^\[(\d+)/(\d+)\] (.+)$", l)
            if m and len(nn) < 12:
                nn.append((l.strip(), "In the build log below, quote the step line `{n}`."))
        log_r += log_retrieve(blog, "the `cmake --build` log of this checkout", nn, 12)
    glog = git(engine, "log", "-25", "--format=%h %s", "HEAD")
    gn = [(l, "In the history below, quote the line for commit `%s`." % l.split(" ")[0])
          for l in glog.splitlines() if len(l) > 12]
    log_r += log_retrieve(glog, "`git log` of this checkout", gn[:14], 14)
    stat_needles = []
    for sha in git(engine, "log", "-30", "--format=%H", "HEAD").split()[:24]:
        st = git(engine, "show", "--stat", "--format=%h %s", sha)
        for l in st.splitlines():
            if re.match(r"^ \S+\s+\|\s", l) or re.match(r"^\s*\S+\.(cpp|h|py|sh|md|json)\s+\|", l):
                stat_needles.append((l.rstrip(), "In the change summary below, quote the line for "
                                                 "`{n}`."))
    log_r += log_retrieve("\n".join(git(engine, "show", "--stat", "--format=%h %s", s)
                                    for s in git(engine, "log", "-10", "--format=%H", "HEAD").split()),
                          "the `git show --stat` output of this checkout", stat_needles[:80],
                          int(q * 0.55) - len(log_r))
    fam["retrieve-logs"] = log_r
    fam["plan"] = harvest_plan(issues, q) if issues else []
    fam["answer-config"] = harvest_answer_config(engine, int(q * 0.52))
    fam["answer-docs"] = harvest_answer_docs(engine, int(q * 0.86))
    fam["answer-curated"] = [{"text": t, "why": "one paragraph at %s answers it" % ref, "expect": a,
                              "split_key": "doc:" + ref.split(":")[0]}
                             for t, ref, a in CURATED_ANSWER]

    pools = {
        "code": fam["code-engine"] + fam["code-llama"] + fam["code-tests"],
        "plan": fam["plan"],
        "tool": fam["tool"],
        "answer": fam["answer-config"] + fam["answer-docs"] + fam["answer-curated"],
        "retrieve": fam["retrieve-docs"] + fam["retrieve-logs"],
    }
    items = []
    seen_text = set()
    for cls in CLASSES:
        uniq = []
        for it in pools[cls]:
            if it["text"].strip() in seen_text:
                continue
            seen_text.add(it["text"].strip())
            uniq.append(it)
        pools[cls] = uniq
    for cls in CLASSES:
        for i, it in enumerate(pools[cls][:q]):
            items.append({
                "id": "%s-%03d" % (cls, i + 1),
                "text": it["text"].strip(),
                "class": cls,
                "why": it["why"],
                "expected_executor": EXECUTOR[cls],
                "expect": it.get("expect", ""),
                "split": None,
                "split_key": it["split_key"],
            })
    assign_splits(items)
    for it in items:
        del it["split_key"]

    doc = {
        "about": "Roster-class corpus for the PM's router (docs/laya-models-pm.md): %d cases, %s, "
                 "harvested by construction from this tree's git history, its docs and config, a second "
                 "repo's history, and a tracked issue dump. No model labelled anything: each case's "
                 "class is fixed by the artifact named in `why` (a commit whose diff is source, a ctest "
                 "row that exists, a log line quoted verbatim, an issue that enumerates steps, a doc "
                 "sentence that answers the question). `expect` is what the artifact fixes (a quote, a "
                 "command, a fact), so a checker re-derives the label without a model. `split` is "
                 "dev/test, disjoint by source (commit sha, issue number, test name, doc file), so no "
                 "source leaks across the two halves. docs/laya-pm-classes.md measures the router on it."
                 % (len(items), ", ".join("%s %d" % (c, len(pools[c][:q])) for c in CLASSES)),
        "classes": CLASSES,
        "executors": EXECUTOR,
        "counts": {c: len(pools[c][:q]) for c in CLASSES},
        "families": {k: len(v) for k, v in sorted(fam.items())},
        # what the `plan` half was cut from, or that it could not be: a reader (and the ctest row)
        # must be able to tell "four classes measured" from "five".
        "plan_source": (args.issues if issues else
                        "ABSENT: no issue cache, so `plan` has no artifact to be cut from "
                        "(`tools/laya_pm_classes.py --fetch-issues` writes one)"),
        "cases": items,
    }
    return doc


def sample_doc(doc, per_class):
    """A stratified cut of `doc`: `per_class` cases per class, half dev and half test.

    The committed fixture (tests/data/laya_pm_classes/sample.json). Ids are the full corpus's, so a
    sample case and its full-corpus sibling share an id and a reviewer can find the rest; `why` and
    `expect` are untouched, which is the point -- the sample has to show the evidence, not a summary
    of it. Selection is by id order inside each (class, split), so it is reproducible and has no
    randomness to argue about.
    """
    keep = []
    for cls in CLASSES:
        xs = [c for c in doc["cases"] if c["class"] == cls]
        want_dev = per_class // 2
        for split, n in (("dev", want_dev), ("test", per_class - want_dev)):
            xs_split = [c for c in xs if c["split"] == split]
            if not xs_split or not n:
                continue
            # Systematic, not "the first n": the families are harvested in id order and the early ids
            # are the easy ones -- the first ten per class scored the rule layer 100%, against 95.8%
            # on the full set. Evenly spaced indices span the whole class, so the sample carries the
            # misses it should (tool 52/250, plan 1/250) and its accuracy is not flattering.
            idx = []
            for i in range(n):
                j = int((i + 0.5) * len(xs_split) / n)
                if j not in idx and j < len(xs_split):
                    idx.append(j)
            keep.extend([xs_split[j] for j in idx])
    out = {k: v for k, v in doc.items() if k not in ("cases", "families", "plan_source")}
    out["counts"] = {c: sum(1 for k in keep if k["class"] == c) for c in CLASSES}
    out["about"] = ("A %d-case sample of the roster corpus (docs/laya-pm-classes.md): %d cases per "
                    "class, half dev and half test, cut from the same structurally-labelled harvest "
                    "the full set comes from. Cases are taken at even strides through each "
                    "(class, split), not as the first N: the families are harvested in id order and "
                    "the early ids are the easy ones, so a prefix sample reads flattering. The full "
                    "set is generated, not committed "
                    "(tests/data/laya_pm_classes/cases.json is gitignored; regenerate it with "
                    "tools/laya_pm_classes.py), because 1,250 cases is 1.2 MB and not reviewable in a "
                    "diff. This file is the reviewable part: ids are the full corpus's, and `why` and "
                    "`expect` are verbatim, so the shape of the evidence is visible and the "
                    "`laya_pm_classes_sample` row has real data to check. `families` is omitted on "
                    "purpose -- the harvest counts those per run, and the full set prints them."
                    % (len(keep), per_class))
    out["sample_of"] = {"per_class": per_class, "total": sum(doc["counts"].values()),
                        "full_counts": doc["counts"], "families": doc.get("families", {})}
    out["cases"] = keep
    return out


def self_test(path, engine, min_per_class=100, min_per_split=20):
    if not os.path.exists(path):
        # A missing corpus is a fact to report, not a traceback: the full set is generated, so a
        # checkout without a harvest has no cases.json and the committed fixture is sample.json.
        print("laya_pm_classes: no corpus at %s (the full set is generated, not committed; "
              "--out writes one, tests/data/laya_pm_classes/sample.json is the committed "
              "fixture)" % path, file=sys.stderr)
        return 2
    cases = load_json(path)
    errs = []
    roster = list(load_json(os.path.join(engine, "config/laya-models-pm.json"))["classes"])
    if cases["classes"] != roster:
        errs.append("classes %s != roster %s" % (cases["classes"], roster))
    seen, per = set(), {}
    for c in cases["cases"]:
        for k in ("id", "text", "class", "why", "expected_executor", "split"):
            if k not in c or c[k] in ("", None):
                errs.append("%s: missing %s" % (c.get("id", "?"), k))
        if c["id"] in seen:
            errs.append("duplicate id %s" % c["id"])
        seen.add(c["id"])
        if c["class"] not in roster:
            errs.append("%s: class %s not in roster" % (c["id"], c["class"]))
        if c["split"] not in ("dev", "test"):
            errs.append("%s: split %r" % (c["id"], c["split"]))
        if c["expected_executor"] != EXECUTOR[c["class"]]:
            errs.append("%s: executor %s" % (c["id"], c["expected_executor"]))
        per.setdefault(c["class"], {}).setdefault(c["split"], 0)
        per[c["class"]][c["split"]] += 1
        if c["class"] in ("retrieve", "answer", "tool") and not c.get("expect"):
            errs.append("%s: no expect" % c["id"])
        if c["class"] == "retrieve" and c.get("expect") and c["expect"] not in c["text"]:
            errs.append("%s: expect %r not in text" % (c["id"], c["expect"][:40]))
    for cls in roster:
        n = sum(per.get(cls, {}).values())
        if n < min_per_class:
            errs.append("%s: only %d cases (floor %d)" % (cls, n, min_per_class))
        for s in ("dev", "test"):
            if per.get(cls, {}).get(s, 0) < min_per_split:
                errs.append("%s: %s split has %d (floor %d)"
                            % (cls, s, per.get(cls, {}).get(s, 0), min_per_split))
    texts = [c["text"] for c in cases["cases"]]
    if len(texts) != len(set(texts)):
        errs.append("duplicate text")
    for e in errs:
        print("laya_pm_classes: " + e, file=sys.stderr)
    if errs:
        print("laya_pm_classes: FAIL (%d)" % len(errs))
        return 1
    print("laya_pm_classes: %d cases, %s; OK" %
          (len(cases["cases"]),
           ", ".join("%s %d" % (c, sum(v.values())) for c, v in sorted(per.items()))))
    return 0


ISSUE_REPO = "1bit-MONSTER/engine"
ISSUE_ABOUT = (
    "The `plan` family's candidate set: `gh issue list -R 1bit-MONSTER/engine --state all --limit "
    "2000 --json number,title,state,body,closedAt`, filtered to CLOSED issues whose body enumerates "
    "at least two steps, bodies cut at 1500 characters. Cached so tools/laya_pm_classes.py reproduces "
    "the plan cases without network; `steps` is the count on the untruncated body. The cache is NOT "
    "tracked (`tests/data/laya_pm_classes/issues.json` is gitignored, 780 KB of tracker text): "
    "`tools/laya_pm_classes.py --fetch-issues` writes it, and without it `plan` cannot be harvested "
    "at all -- issue bodies are not in git.")
STEP_RE = re.compile(r"(?m)^\s*(?:- \[[ xX]\]|\d+\.\s|[-*]\s+\S)")


def fetch_issues(path):
    """Reconstitute the `--issues` cache from the tracker. Network, once, by hand -- not in ctest."""
    p = subprocess.run(["gh", "issue", "list", "-R", ISSUE_REPO, "--state", "all", "--limit", "2000",
                        "--json", "number,title,state,body,closedAt"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        print("laya_pm_classes: --fetch-issues: `gh issue list` failed (rc %d): %s"
              % (p.returncode, p.stderr.strip()[:300]), file=sys.stderr)
        return 1
    rows = []
    for it in json.loads(p.stdout or "[]"):
        if it.get("state") != "CLOSED":
            continue
        body = (it.get("body") or "").replace("\r", "")
        steps = len(STEP_RE.findall(body))
        if steps < 2:
            continue
        rows.append({"number": it["number"], "title": it["title"], "state": it["state"],
                     "closedAt": it.get("closedAt") or "", "steps": steps, "body": body[:1500]})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"about": ISSUE_ABOUT, "repo": ISSUE_REPO, "issues": rows}, f, indent=1)
        f.write("\n")
    print("wrote %s: %d closed issues with >=2 steps (the `plan` family's candidates)" % (path, len(rows)))
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", default=ROOT)
    ap.add_argument("--llama", default=os.path.join(os.path.dirname(ROOT), "llama.cpp"))
    ap.add_argument("--issues", default=os.path.join(ROOT, "tests/data/laya_pm_classes/issues.json"))
    ap.add_argument("--ctest-log", default="")
    ap.add_argument("--build-log", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "tests/data/laya_pm_classes/cases.json"))
    ap.add_argument("--quota", type=int, default=250, help="cases per class")
    ap.add_argument("--sample-per-class", type=int, default=0,
                    help="write N per class instead of the full set (what sample.json is)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--cases", default="")
    ap.add_argument("--min-per-class", type=int, default=100,
                    help="self-test floor per class (the sample row passes 10)")
    ap.add_argument("--min-per-split", type=int, default=20,
                    help="self-test floor per split per class (the sample row passes 5)")
    ap.add_argument("--fetch-issues", action="store_true",
                    help="write the --issues cache from `gh issue list`, then exit")
    a = ap.parse_args(argv)
    if a.fetch_issues:
        return fetch_issues(a.issues)
    if a.self_test:
        return self_test(a.cases or a.out, a.engine, a.min_per_class, a.min_per_split)
    doc = None
    if a.sample_per_class and a.cases:
        # Cut the fixture from an existing harvest rather than re-running it: the sample is then
        # provably a subset of the corpus the numbers were measured on, and cutting it needs none
        # of the harvest's inputs (no issue cache, no llama.cpp, no ctest log).
        doc = load_json(a.cases)
    if doc is None:
        doc = build(a)
    if a.sample_per_class:
        doc = sample_doc(doc, a.sample_per_class)
    if os.path.dirname(a.out):
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
    # one case per line: the header stays readable, and a diff names the case that moved
    head = {k: v for k, v in doc.items() if k != "cases"}
    text = json.dumps(head, indent=1, ensure_ascii=False)[:-2].rstrip()
    text += ',\n "cases": [\n'
    text += ",\n".join(json.dumps(c, ensure_ascii=False) for c in doc["cases"])
    text += "\n ]\n}\n"
    with open(a.out, "w") as f:
        f.write(text)
    print("wrote %s: %d cases (%s)" % (a.out, len(doc["cases"]),
          ", ".join("%s %d" % (k, v) for k, v in doc["counts"].items())))
    print("families: " + ", ".join("%s %d" % (k, v) for k, v in doc["families"].items())
          if doc.get("families") else "families: (a sample carries none -- the full set prints them)")
    if str(doc.get("plan_source", "")).startswith("ABSENT"):
        # Loud: four classes is not five, and a caller that cannot tell will measure the wrong thing.
        print("laya_pm_classes: plan 0 -- %s" % doc["plan_source"], file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
