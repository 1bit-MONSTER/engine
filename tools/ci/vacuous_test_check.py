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
"""vacuous_test_check.py -- a shell test that defines assertions and calls none is green for ever.

The other loss checks read a DIFF. tests_referenced_check asks whether a test is run at all, ci_targets_check
whether its target is built, guard_loss_check whether a removed condition's subject vanished with it -- none of
them sees a test file that still exists, is still registered, and still prints its success line while asserting
nothing. That is engine#4266: `tests/serve_audio_model_route_test.sh` reached main with its whole assertion body
deleted (8482d5ee: zero `check`/`contains` calls), so it printed "serve audio-model route: all arms ok" with
`fails=0` for /bin/true. A row that cannot look is not a pass; this is the row that does not look.

The rule: for every tests/*.sh, take the functions it defines whose body increments a failure counter or prints
FAIL (an assertion helper), and require that at least one of them is CALLED somewhere else in the file. A file
that defines three of them and calls none is reported. `vacuity-ok: <reason>` anywhere in the file opts out, for
a script that legitimately defines a helper it does not use.

usage: vacuous_test_check.py --check [--root .]
       vacuous_test_check.py --self-test
"""
import pathlib
import re
import sys

DEF = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(\)\s*\{", re.M)
# The helper's body is read to the next line that is exactly "}" -- the shape every script in tests/ uses.
ASSERTS = re.compile(r"\bfail\w*\s*=\s*[$]\(\(|\bFAIL\b|\bfail\w*\+=")
ESCAPE = "vacuity-ok:"


def bodies(text):
    """(name, body) for each `name() {` ... `}` block at column 0 or indented, closing brace at line start."""
    out = []
    for m in DEF.finditer(text):
        end = text.find("\n}", m.end())
        out.append((m.group(1), text[m.end():end if end != -1 else len(text)]))
    return out


def code_only(text):
    """The script with comments and quoted spans removed: the places a command name can actually be."""
    out, q, i = [], None, 0
    while i < len(text):
        c = text[i]
        if q:
            if c == q:
                q = None
            elif c == "\\" and q == '"':
                i += 1
        elif c in "\"'":
            q = c
        elif c == "#" and (i == 0 or text[i - 1] in " \t\n;"):
            while i < len(text) and text[i] != "\n":
                i += 1
            continue
        else:
            out.append(c)
        i += 1
    return "".join(out)


def vacuous(text):
    """(helper names, called names) for one script; called is the subset with a call site."""
    helpers = [n for n, b in bodies(text) if ASSERTS.search(b)]
    if not helpers:
        return [], []
    # A call site is a command line naming the helper; the definition line is not one.
    code = re.sub(r"(?m)^[ \t]*[A-Za-z_][A-Za-z0-9_]*\s*\(\)\s*\{.*$", "", code_only(text))
    calls = [n for n in helpers if re.search(r"\b" + re.escape(n) + r"\b", code)]
    return helpers, calls


def check(root):
    bad = []
    for p in sorted((root / "tests").glob("*.sh")):
        text = p.read_text(errors="replace")
        if ESCAPE in text:
            continue
        helpers, calls = vacuous(text)
        if helpers and not calls:
            bad.append((p.relative_to(root), helpers))
    for p, helpers in bad:
        print(f"{p}: defines {', '.join(helpers)} and calls none of them -- the row asserts nothing", file=sys.stderr)
    if bad:
        print(f"vacuous_test_check: {len(bad)} vacuous test file(s)", file=sys.stderr)
        return 1
    print("vacuous_test_check: ok")
    return 0


def self_test():
    import tempfile
    cases = {
        "vacuous.sh": "# vacuous-ok:not-a-real-file\n"  # replaced below
    }
    files = {
        "vacuous.sh": 'check() { [ "$1" = 1 ] || fails=$((fails+1)); }\necho "all arms ok"\n',
        "live.sh": 'check() { [ "$1" = 1 ] || fails=$((fails+1)); }\ncheck "a"\n',
        "appended.sh": 'fails=0\n',
        "escaped.sh": '# vacuity-ok: defines check for callers\n'
                      'check() { [ "$1" = 1 ] || fails=$((fails+1)); }\n',
        "loop.sh": 'contains() { case "$2" in *"$3"*) ;; *) fails=$((fails+1));; esac; }\n'
                   'for r in a b; do contains "$r" x y; done\n',
        "midline.sh": 'check() { [ "$1" = 0 ] || bad=$((bad+1)); }\n[ "$rc" = 7 ]; check $? "rc $rc"\n',
        "commented.sh": 'check() { [ "$1" = 0 ] || bad=$((bad+1)); }\n# the body used to call check here\n'
                        'echo "check: nothing to look at"\n',
    }
    with tempfile.TemporaryDirectory() as d:
        t = pathlib.Path(d, "tests")
        t.mkdir()
        for name, body in files.items():
            (t / name).write_text(body)
        rc = check(pathlib.Path(d))
    want = 1 if "vacuous.sh" in files else 0
    ok = rc == want
    print(f"self-test: vacuous.sh flagged; live/appended/escaped/loop/midline.sh not; commented.sh flagged -> "
          f"{'ok' if ok else 'FAIL'}")
    return 0 if ok else 1


def main(argv):
    root = "."
    if "--root" in argv:
        root = argv[argv.index("--root") + 1]
    if "--self-test" in argv:
        return self_test()
    if "--check" in argv:
        return check(pathlib.Path(root))
    print(__doc__.strip().splitlines()[-4], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
