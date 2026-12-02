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
"""The deterministic pre-classifier of docs/laya-pm-classes.md §4(a): roster class from syntax.

No model, no weights, no scoring: the facts used here are shapes of the request, not meanings.
A message that carries a patch carries `diff --git`; one that names a ctest row carries the row's
name; one that asks for a quote carries the passage. Those are lexical facts about the text, and
they are what makes a rule layer legitimate here while a rule layer for `answer` vs `plan` would
not be.

`rules()` is the whole policy, in order, and the C++ port must reproduce exactly this order:

    laya::roster_class(state)            # laya/preclass.cpp
      → the same six arms, first match wins, else kAnswer

    python3 tools/laya_pm_preclass.py --classify < messages.txt     # one class per line
    python3 tools/laya_pm_preclass.py --self-test                   # the arm table

The self-test's cases are the roster's own class descriptions (config/laya-models-pm.json
`question.classes`) turned into one request each: a rule that cannot place its own definition is
wrong before any measurement.
"""
import argparse
import json
import os
import re
import sys

CLASSES = ["code", "plan", "tool", "answer", "retrieve"]

# A patch, a unified diff, or a hunk header. Nothing else in a request prints these.
RE_PATCH = re.compile(r"(?m)^(diff --git |@@ -\d+(,\d+)? \+\d+|\+\+\+ b/|-{3} a/)")
# A crash report: a backtrace frame, a sanitizer banner, an assertion that fired.
RE_CRASH = re.compile(
    r"(?m)^#\d+ 0x[0-9a-f]+|Segmentation fault|AddressSanitizer|runtime error:|"
    r"Assertion `[^`]+` failed|core dumped")
# `Fix the failing test X`: a test named *and* a failure named *and* the file it lives in.
RE_TESTFIX = re.compile(r"\btests?/[\w./-]+\.(cpp|py|sh)\b")
RE_FAILVERB = re.compile(r"\b(fix|failing|failed|went red|is red|segfaults?)\b", re.I)
# A quote out of a payload that is already in the message.
RE_QUOTE = re.compile(
    r"\b(from the passage|in the passage|the passage below|text below|only the text|"
    r"quote (it|the|that)|answer with the passage|in the test list below|from the list below|"
    r"in the history below|in the change summary below|in the build log below|in the log below)\b",
    re.I)
# Deciding the work: sequence, decomposition, order, a trade-off.
RE_PLAN = re.compile(
    r"\b(plan this|plan out|the order of work|break this into steps|steps in order|"
    r"sequence to close|step by step|split this into|in what order|what are the steps|"
    r"one deliverable each|how should we)\b", re.I)
# A command, named as the thing to run.
RE_COMMAND = re.compile(
    r"(?m)^\s*(ctest|git|grep|rg|sha256sum|wc|find|cmake|ninja|make|nm|objdump|readelf|"
    r"du|df|head|tail|sed|awk)\b"
    r"|\b(run the|run only|run it|kick off|is the working tree clean|how many times does|"
    r"count the (lines|occurrences)|configure a \w* ?build|build only|which files are modified|"
    r"what is the sha256|give me the last line|report the exit code|pass on this box|"
    r"list every file|where is \w+ used|grep the tree|show me the hits|which files does)\b", re.I)
# Code work named as code work: a source path plus a verb that only applies to source.
RE_CODETASK = re.compile(
    r"\b(rename \w+ to \w+|refactor \w+|implement \w+|port \w+ to \w+|"
    r"write a (function|script|patch|program))\b", re.I)
# A request that opens with an imperative verb is asking for an action, and these verbs only name
# actions a shell performs. (No "fix": `fix the failing test` is code, and the testfix arm has it.)
RE_IMPERATIVE = re.compile(
    r"^\s*(run|list|count|show|find|grep|build|apply|compute|print|measure|check|kick|rename|"
    r"configure|compile|install|diff|compare)\b", re.I)
RE_SOURCE = re.compile(r"\.(cpp|cc|cxx|h|hpp|c|py|sh|rs|go|ts|js)\b")
RE_CODEVERB = re.compile(
    r"\b(refactor|rename|implement|port|patch|review|explain this (diff|patch)|"
    r"what does this patch|walk me through this patch|the code there today|current text|"
    r"make the change|new code|added block|make this change|safe to land|new half|"
    r"look at what this adds|do what this commit does)\b", re.I)


def rules():
    """The policy, in order. Each arm is (name, predicate, class); first match wins."""
    return [
        ("quote", lambda s: bool(RE_QUOTE.search(s)), "retrieve"),
        ("patch", lambda s: bool(RE_PATCH.search(s)), "code"),
        ("plan", lambda s: bool(RE_PLAN.search(s)), "plan"),
        ("testfix", lambda s: bool(RE_TESTFIX.search(s)) and bool(RE_FAILVERB.search(s)), "code"),
        ("codetask", lambda s: bool(RE_CODETASK.search(s)), "code"),
        ("source", lambda s: bool(RE_SOURCE.search(s)) and bool(RE_CODEVERB.search(s)), "code"),
        ("imperative", lambda s: bool(RE_IMPERATIVE.search(s)), "tool"),
        ("command", lambda s: bool(RE_COMMAND.search(s)), "tool"),
    ]


def classify(text, default="answer"):
    for _name, pred, cls in rules():
        if pred(text):
            return cls
    return default


def fired(text):
    """The arm that decided `text` ("default" when none did) — for the report's per-arm table."""
    for name, pred, _cls in rules():
        if pred(text):
            return name
    return "default"


SELF_TEST = [
    ("code", "Rename parse_header to parse_gguf_header across the moe reader and update every call "
             "site in the tree."),
    ("code", "diff --git a/laya/route.cpp b/laya/route.cpp\n@@ -55,7 +55,7 @@\n-    k = {\"code\"};\n"
             "+    k = {\"code\", \"prose\"};"),
    ("code", "gguf_meta_test segfaults on a file with an external-data initializer; find the bug and "
             "fix it in tests/gguf_meta_test.cpp."),
    ("code", "Review the new code in app/pm.cpp and tell me what you would change."),
    ("tool", "Run the `laya_models_pm` ctest row and tell me whether it passed."),
    ("tool", "Is the working tree clean, and if not, which files are modified?"),
    ("tool", "How many times does `classify_request` occur in app/pm.cpp?"),
    ("tool", "ctest --test-dir build -R '^laya_models$' --output-on-failure"),
    ("plan", "Plan this for me — the steps in order, and what each one delivers: hrx: rmsnorm lost its "
             "dynamic specialization."),
    ("plan", "I do not want the patch yet, I want the order of work on the pin bump."),
    ("retrieve", "From the passage below, what value does the passage give for `min_confidence`? "
                 "Quote it word for word.\n\n`min_confidence` (0.16) is the floor."),
    ("retrieve", "In the test list below, quote the row for `laya_models_pm` — number included."),
    ("answer", "Which device does the `code` class of the PM roster run on?"),
    ("answer", "Why does the PM roster keep `plan` and `answer` on the same model?"),
]


def self_test():
    bad = 0
    for want, text in SELF_TEST:
        got = classify(text)
        if got != want:
            bad += 1
            print("laya_pm_preclass: %r -> %s, want %s (arm %s)" % (text[:60], got, want, fired(text)),
                  file=sys.stderr)
    print("laya_pm_preclass: %d/%d arms correct" % (len(SELF_TEST) - bad, len(SELF_TEST)))
    return 1 if bad else 0


def classify_stream(src, as_json):
    """Classify every non-blank line of `src`; returns the rows, printing them unless `as_json`."""
    out = []
    for line in src:
        line = line.rstrip("\n")
        if not line.strip():
            continue
        cls = classify(line)
        out.append({"class": cls, "arm": fired(line)})
        if not as_json:
            print(cls)
    return out


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--classify", nargs="?", const="-", help="file of messages, one per line ('-' stdin)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if not a.classify:
        ap.error("one of --classify and --self-test")
    if a.classify == "-":
        out = classify_stream(sys.stdin, a.json)
    else:
        with open(a.classify, encoding="utf-8") as f:
            out = classify_stream(f, a.json)
    if a.json:
        print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
