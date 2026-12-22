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
"""doc_h1_check.py -- every docs/*.md page renders with exactly one <h1>.

BACKLOG 12-16 (pi-notes): `docs/quant-ladder.md:287` is a 4-space code block after a bullet list
whose first line is `# one arm, ...`. python-markdown attaches an indented block that follows a
list item to that item, so the line becomes an ATX heading, the page renders a second <h1>, and
the public site's build (1bit-MONSTER/site `tools/site.py`, which counts `<h1[\\s>]` per page and
exits 1 unless it is 1) broke on every push from 2026-12-15 ~04:00Z until engine PR #4596 fixed
the file. Nothing on the engine side rendered the docs, so a red site was the first reader.

This runs the site's own pipeline over `docs/*.md`: `nest_lists` (2-space list nesting becomes 4,
as GitHub writes it) and `escape_issue_numbers` (`#572 reads ...` at line start is prose, not a
heading) before `markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists",
"footnotes"])`, i.e. the same transformations `site.py` applies in `render()`.

`markdown` is pinned in `.github/workflows/ci.yml` beside the other build-job packages; the site
builds with the same library.

  tools/ci/doc_h1_check.py --check [--root .]   # rc 1 on any page with h1 != 1, 0 when clean
  tools/ci/doc_h1_check.py --self-test          # rc 1 unless the arms below behave
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

H1 = re.compile(r"<h1[\s>]", re.I)


def _markdown():
    try:
        import markdown
    except ImportError:
        print("doc_h1_check: SKIP: the `markdown` module is missing (pip install markdown==3.10.3); "
              "a check that could not render is not a clean check")
        sys.exit(77)
    return markdown


def nest_lists(text: str) -> str:
    """GitHub nests a list under 2 spaces, python-markdown needs 4: double list-marker indents."""
    out, fenced = [], False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        m = None if fenced else re.match(r"^( +)([-*+]|\d+\.) ", line)
        out.append(" " * (2 * len(m.group(1))) + line[len(m.group(1)):] if m else line)
    return "\n".join(out)


def escape_issue_numbers(text: str) -> str:
    """python-markdown makes any line that starts with "#" a heading, even "#572 reads ..." in prose."""
    out, fenced = [], False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        out.append(re.sub(r"^#(?=\d)", r"\\#", line) if not fenced else line)
    return "\n".join(out)


def render(text: str) -> str:
    markdown = _markdown()
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists", "footnotes"],
                           extension_configs={"toc": {"permalink": "#", "permalink_class": "anchor"}})
    return md.convert(escape_issue_numbers(nest_lists(text)))


def h1_count(text: str) -> int:
    return len(H1.findall(render(text)))


def check(root: pathlib.Path) -> int:
    docs = sorted((root / "docs").glob("*.md"))
    if not docs:
        print(f"FAIL no docs/*.md under {root}")
        return 1
    bad = 0
    for path in docs:
        n = h1_count(path.read_text(encoding="utf-8"))
        if n != 1:
            print(f"FAIL {path.relative_to(root)}: renders {n} <h1> elements, want 1 "
                  f"(a 4-space-indented `# ` line after a list item is a heading, not code)")
            bad += 1
    if bad:
        print(f"{bad} of {len(docs)} docs pages do not render with one <h1>")
        return 1
    print(f"ok   {len(docs)} docs pages, one <h1> each")
    return 0


def self_test() -> int:
    fails = 0

    def check_arm(label, text, want):
        nonlocal fails
        got = h1_count(text)
        if got == want:
            print(f"ok   {label}")
        else:
            print(f"FAIL {label}: renders {got} <h1>, want {want}")
            fails += 1

    check_arm("a plain page with one # Title", "# Title\n\nbody text\n", 1)
    check_arm("a 4-space code line after a list item is a heading (docs/quant-ladder.md:287)",
              "# Title\n\n- a bullet\n\n    # one arm, runs something\n    echo hi\n", 2)
    check_arm("a fenced code block's # comment is not a heading",
              "# Title\n\n```bash\n# a comment\necho hi\n```\n", 1)
    check_arm("a line starting with an issue number in prose is escaped, not a heading",
              "# Title\n\n#572 reads ... in the middle of a paragraph\n", 1)
    check_arm("a top-level indented code block's # comment is not a heading",
              "# Title\n\n    # a comment\n    echo hi\n", 1)
    check_arm("no heading at all is a failure", "body only, no title\n", 0)

    if fails:
        print(f"doc_h1_check self-test: {fails} arm(s) failed")
        return 1
    print("doc_h1_check self-test: all 6 arms ok")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.check:
        return check(pathlib.Path(a.root))
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
