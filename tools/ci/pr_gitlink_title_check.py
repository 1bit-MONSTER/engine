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
"""pr_gitlink_title_check: a diff that moves a submodule gitlink must SAY so in the PR title.

Exit: 0 no gitlink moved, or the title declares it; 1 a gitlink moved under a title that does not; 2 cannot tell -- no
merge base, or no title to judge (pass --title, or open the PR first).

Why a title rule and not a diff rule: a gitlink bump is legitimate and frequent (a pin, a fork bump), and the two ways it
goes wrong are indistinguishable in the diff itself -- an accidental `git submodule update` in an unrelated tree shows up as
exactly the same `160000 -> 160000` line as a deliberate pin, and both are one line. What tells them apart is whether the
author meant it, and the cheap recorded form of that intent is the title: `pins:`, `deps:` or `Bump`. Two PRs that merged
with an undeclared gitlink change are the evidence (pi-npusweep, 12-11: #4283 and #4285 each carried an accidental
`third_party/*` move inside a change about something else, and the reviewers read the diff as the change it claimed to be).

`git diff --raw` is what this reads, not the text `Subproject commit`: the text depends on `--submodule=` and on the diff
format, while the raw line carries both file modes, so `:160000 160000` (moved), `:000000 160000` (added) and
`:160000 000000` (removed) are the three cases and a mode-only change (`100644 100755`) is not one of them.
"""
import argparse
import os
import re
import subprocess
import sys

EXIT_CLEAN, EXIT_FINDING, EXIT_CANNOT_TELL = 0, 1, 2

GITLINK_MODE = "160000"

# A title declares a gitlink move by opening with one of these PREFIXES. Case-insensitive, because `Bump`/`BUMP`/`bump`
# are all in the fleet's history and the point is what the author meant, not how they capitalised it. Both keep their
# colon: a title beginning "pins and needles" is not a pin bump, and the colon is what makes the rule a prefix rather
# than a word.
ALLOWED_PREFIXES = ("pins:", "deps:")

# `bump` is a WORD, not a prefix, and the word has to END at a space, a colon or the title's end. `startswith("bump")`
# also accepted `bump-hrx: ...` (engine#4434: the title named the scheduled script, the `third_party/llama.cpp` move
# was silent) and would accept `bumping ...`. A regex `\b` is not the fix: the hyphen in `bump-hrx` IS a word boundary,
# which is why this is an explicit end-of-word test. Kept next to the prefixes so the two halves of the rule cannot
# drift apart again (the constant listed `bump` as a prefix for a while after the function stopped treating it as one).
BUMP_STARTS = ("bump:", "bump ")


def title_allows(title):
    """Does TITLE declare a submodule move?

    `bump` has to be a WORD: `bump-hrx: a behaviour arm …` starts with the four letters and declares nothing, and the
    check passed it while the PR moved `third_party/llama.cpp` (measured on engine#4434, 12-13 — the title names a
    script, the move was silent). `pins:`/`deps:` keep their colon for the same reason from the other side: a title
    beginning "pins and needles" is not a pin bump.
    """
    low = title.lstrip().lower()
    # `\b` is not enough: `bump-hrx` has a boundary at the hyphen, and that is the exact title that got through.
    # The word has to END there — a space, a colon or the end of the title.
    return low.startswith(ALLOWED_PREFIXES) or low == "bump" or low.startswith(BUMP_STARTS)


def gitlink_changes(diff_text):
    """The paths whose file mode is a gitlink on either side of a diff, in RAW or in TEXT form.

    RAW (`git diff --raw`): `:<src_mode> <dst_mode> <src_sha> <dst_sha> <status>\\t<path>`. A rename carries two
    paths and both are reported, because either name is one a reader will look at.

    TEXT (`git diff`, the form a reviewer actually pastes, and the form the orchestrator's row names -- "a
    'Subproject commit' change"): a gitlink shows up as `index <sha>..<sha> 160000` and as a `-/+Subproject commit`
    pair under a `diff --git a/X b/X` header. Recognising only the raw form would answer CLEAN on a text diff that
    carries exactly the change this check is for, which is the worst answer a check can give -- so both are read, and
    the path comes from the `diff --git` header (git writes it whenever it writes those lines).
    """
    changed = []
    text_path = None
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            # `diff --git a/<path> b/<path>`: the two halves are equal unless the file was renamed, in which case a
            # later `rename from/to` carries the truth; either half is a path a reader recognises.
            parts = line[len("diff --git "):].split(" b/", 1)
            text_path = parts[0].removeprefix("a/") if parts else None
            continue
        if line.startswith(":"):
            head, _, paths = line.partition("\t")
            fields = head[1:].split()
            if len(fields) < 5:
                continue
            src_mode, dst_mode = fields[0], fields[1]
            if src_mode != GITLINK_MODE and dst_mode != GITLINK_MODE:
                continue
            for path in paths.split("\t"):
                if path and path not in changed:
                    changed.append(path)
            continue
        # The text forms, which only mean "gitlink" next to the header that named the path.
        gitlink_line = (line[:1] in ("-", "+") and line[1:].startswith("Subproject commit ")) or \
                       re.fullmatch(r"index [0-9a-f]+\.\.[0-9a-f]+ " + GITLINK_MODE, line) is not None
        if gitlink_line and text_path and text_path not in changed:
            changed.append(text_path)
    return changed


def read_title(explicit):
    """The title to judge: `--title`, else $PR_TITLE (CI passes the event's title), else the open PR's title for this
    branch, else None (cannot tell)."""
    if explicit is not None:
        return explicit
    env_title = os.environ.get("PR_TITLE", "").strip()
    if env_title:
        return env_title
    try:
        out = subprocess.run(["gh", "pr", "view", "--json", "title", "--jq", ".title"],
                             capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return out or None


def diff_text_from(base):
    """`git diff --raw --no-abbrev base...HEAD`, or None when the refs cannot be read (no merge base, no base ref)."""
    for spec in (f"{base}...HEAD", f"{base}..HEAD"):
        try:
            out = subprocess.run(["git", "diff", "--raw", "--no-abbrev", spec],
                                 capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            continue
        return out
    return None


def check(base, title, diff_text):
    """(exit code, message) for one diff and one title."""
    moved = gitlink_changes(diff_text)
    if not moved:
        return EXIT_CLEAN, "no submodule gitlink moved"
    if title is None:
        return (EXIT_CANNOT_TELL,
                "a submodule gitlink moved (%s) and there is no title to judge it by: pass --title, or open the PR "
                "first -- a gitlink move is allowed when the title declares it" % ", ".join(moved))
    if title_allows(title):
        return EXIT_CLEAN, "the title declares the gitlink move: %s" % title
    return (EXIT_FINDING,
            "a submodule gitlink moved but the title does not declare it: %s (title: %r). A pin or fork bump belongs "
            "in a PR of its own, titled `pins: …`, `deps: …` or `Bump …`; an accidental `git submodule update` does "
            "not -- `git submodule update --checkout <path>` puts it back." % (", ".join(moved), title))


def mode_arms():
    """Arms that need no repository: raw diff text in, verdict out."""
    h = "a" * 40
    b = "b" * 40
    moved = ":%s %s %s %s M\tthird_party/llama.cpp\n" % (GITLINK_MODE, GITLINK_MODE, h, b)
    added = ":000000 %s %s %s A\tthird_party/new\n" % (GITLINK_MODE, "0" * 40, b)
    removed = ":%s 000000 %s %s D\tthird_party/gone\n" % (GITLINK_MODE, h, "0" * 40)
    regular = ":100644 100644 %s %s M\ttools/x.py\n" % (h, b)
    mode_only = ":100644 100755 %s %s M\tscripts/y.sh\n" % (h, b)

    arms = []
    arms.append(("a moved gitlink under an unrelated title is refused",
                 check("origin/main", "tools: teach the audio executor a fixpoint", moved)[0] == EXIT_FINDING))
    arms.append(("an added submodule counts", check("origin/main", "tools: x", added)[0] == EXIT_FINDING))
    arms.append(("a removed submodule counts", check("origin/main", "tools: x", removed)[0] == EXIT_FINDING))
    for title in ("pins: llama.cpp 570795543e", "deps: hrx-system", "Bump Lemonade: cacc2bbed", "BUMP x", "  deps: y"):
        arms.append((f"{title!r} declares it", check("origin/main", title, moved)[0] == EXIT_CLEAN))
    arms.append(("a regular file change needs no title",
                 check("origin/main", "tools: x", regular)[0] == EXIT_CLEAN))
    arms.append(("a mode-only change is not a gitlink move",
                 check("origin/main", "tools: x", mode_only)[0] == EXIT_CLEAN))
    arms.append(("no gitlink and no title is still clean",
                 check("origin/main", None, regular)[0] == EXIT_CLEAN))
    arms.append(("a gitlink and no title is cannot-tell, never a pass",
                 check("origin/main", None, moved)[0] == EXIT_CANNOT_TELL))
    arms.append(("the refusal names the path and the title",
                 "third_party/llama.cpp" in check("origin/main", "tools: x", moved)[1]
                 and "pins:" in check("origin/main", "tools: x", moved)[1]))
    # BACKLOG (pi-recut 12-11, CI gap): CI checks out a DETACHED merge commit and sets no token on the ctest step, so
    # `gh pr view` finds no PR there even with credentials -- measured rc 2 ("no title to judge it by") both ways on
    # #4293's head. The workflow hands the event's title over as PR_TITLE; --title still wins over it.
    saved = os.environ.get("PR_TITLE")
    try:
        os.environ["PR_TITLE"] = "pins: llama.cpp 24bdbcd86"
        arms.append(("PR_TITLE is the title when --title is absent", read_title(None) == "pins: llama.cpp 24bdbcd86"))
        arms.append(("--title wins over PR_TITLE", read_title("tools: x") == "tools: x"))
        os.environ["PR_TITLE"] = "   "
        arms.append(("a blank PR_TITLE is not a title", (read_title(None) or "").strip() != ""
                     or read_title(None) is None))
    finally:
        if saved is None:
            os.environ.pop("PR_TITLE", None)
        else:
            os.environ["PR_TITLE"] = saved
    # `pins and needles` must not pass as a declaration: the colon is the prefix rule.
    arms.append(("a title that merely starts with the word is not a declaration",
                 check("origin/main", "pins and needles: a fix", moved)[0] == EXIT_FINDING))
    # The constant has to agree with the rule below: `bump` is a WORD handled by its own test, and a prefix tuple
    # that still lists it is the exact rule that let `bump-hrx:` through (#4435 fixed the function, not the
    # constant — pi-tfold spotted it on main, 12-13). A future "simplify to startswith(ALLOWED_PREFIXES)" would
    # otherwise reintroduce the bug and every arm here would stay green.
    arms.append(("the declaration prefixes are the colon ones only", ALLOWED_PREFIXES == ("pins:", "deps:")))
    arms.append(("`bumping ...` is a different word, not a declaration",
                 check("origin/main", "bumping llama.cpp to 1c2629f", moved)[0] == EXIT_FINDING))
    arms.append(("a bare `bump` at the title's end still declares it",
                 check("origin/main", "bump", moved)[0] == EXIT_CLEAN))
    # ... and `bump` must be a word: `bump-hrx:` names a SCRIPT, and a PR titled after it once moved a gitlink in
    # silence while this check passed it (engine#4434, 12-13). Both directions are pinned.
    arms.append(("`bump-hrx: …` is a script name, not a declaration",
                 check("origin/main", "bump-hrx: a behaviour arm proves the mirror pushes", moved)[0] == EXIT_FINDING))
    arms.append(("`bump:` and `bump <x>` still declare it",
                 check("origin/main", "bump: llama.cpp 1c2629f23", moved)[0] == EXIT_CLEAN
                 and check("origin/main", "Bump hrx-system to aa5d8466", moved)[0] == EXIT_CLEAN))
    # A rename carries two paths on one line; both are named.
    rename = ":%s %s %s %s R100\tthird_party/a\tthird_party/b\n" % (GITLINK_MODE, GITLINK_MODE, h, b)
    code, msg = check("origin/main", "tools: x", rename)
    # The TEXT form is what a reviewer pastes and what the orchestrator's row names; recognising only the raw form
    # would answer CLEAN on exactly the change this check exists for. Real `git diff` output, verbatim shape.
    text_moved = (
        "diff --git a/third_party/llama.cpp b/third_party/llama.cpp\n"
        "index 1111111..2222222 160000\n"
        "--- a/third_party/llama.cpp\n"
        "+++ b/third_party/llama.cpp\n"
        "@@ -1 +1 @@\n"
        "-Subproject commit 1111111111111111111111111111111111111111\n"
        "+Subproject commit 2222222222222222222222222222222222222222\n")
    text_regular = (
        "diff --git a/tools/x.py b/tools/x.py\n"
        "index 3333333..4444444 100644\n"
        "--- a/tools/x.py\n"
        "+++ b/tools/x.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new\n")
    arms.append(("a TEXT diff that moves a submodule is refused under a plain title",
                 check("origin/main", "tools: x", text_moved)[0] == EXIT_FINDING))
    arms.append(("... and it names the path from the diff header",
                 "third_party/llama.cpp" in check("origin/main", "tools: x", text_moved)[1]))
    arms.append(("... and a declaring title passes it",
                 check("origin/main", "pins: llama.cpp 2222222", text_moved)[0] == EXIT_CLEAN))
    arms.append(("a TEXT diff of regular files only needs no title",
                 check("origin/main", "tools: x", text_regular)[0] == EXIT_CLEAN))
    arms.append(("the raw and text forms of one move name the same path",
                 gitlink_changes(moved) == gitlink_changes(text_moved)))
    arms.append(("a rename names both paths", code == EXIT_FINDING and "third_party/a" in msg and "third_party/b" in msg))
    return arms


def self_test():
    failures = 0
    for what, ok in mode_arms():
        print(("ok   " if ok else "FAIL ") + what)
        failures += 0 if ok else 1
    # The real tree, read-only: whatever this tree currently carries, the two halves must agree with the function.
    base = os.environ.get("PR_GITLINK_BASE", "origin/main")
    text = diff_text_from(base)
    if text is None:
        print("skip the real tree: no merge base with %s here" % base)
    else:
        code, msg = check(base, "pins: self-test", text)
        print(("ok   " if code in (EXIT_CLEAN,) else "FAIL ") + "the real tree judged with a declaring title: " + msg)
        failures += 0 if code == EXIT_CLEAN else 1
    print("pr_gitlink_title_check self-test: %d checks, %d failed" % (len(mode_arms()) + 1, failures))
    return 1 if failures else 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="judge this branch's diff (the default)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--base", default="origin/main", help="the ref to diff against (default origin/main)")
    ap.add_argument("--title", default=None, help="the PR title; default: the open PR's title for this branch")
    ap.add_argument("--diff-file", default=None,
                    help="read a `git diff --raw` text from this file instead of the repository (self-tests, review)")
    a = ap.parse_args(argv[1:])
    if a.self_test:
        return self_test()
    if a.diff_file:
        with open(a.diff_file, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    else:
        text = diff_text_from(a.base)
        if text is None:
            print("pr_gitlink_title_check: cannot read a diff against %r (no merge base, or no such ref) -- cannot "
                  "tell, not a pass" % a.base, file=sys.stderr)
            return EXIT_CANNOT_TELL
    code, msg = check(a.base, read_title(a.title), text)
    print("pr_gitlink_title_check: " + msg, file=sys.stderr if code else sys.stdout)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
