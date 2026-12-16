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
"""Fail a pull request that moves a submodule pin backwards or sideways.

usage: tools/check_pins.py <base-commit>

For every submodule whose gitlink differs between the PR's own diff (merge-base(<base-commit>, HEAD)) and
HEAD -- i.e. the pins the PR actually moves, so a branch that simply predates a pin bump on <base-commit>
is not read as a rollback -- GitHub's compare API must say the new commit is ahead of the old one. A pin that
is behind or has diverged drops
commits the engine already shipped, as #154 did to third_party/llama.cpp (it lost ZAYA1-VL);
a deliberate rollback is merged with the "pin rollback" label, which skips this check.
An hrx-system pin must also match the commit recorded as passing the long-prompt
HRX check in config/hrx-long-prompt-validated-pin.config. Repositories the token cannot
read (private ones) are reported and skipped.
"""
import json
import os
import pathlib
import re
import subprocess
import sys
import urllib.error
import urllib.request

HRX_PATH = "third_party/hrx-system"

# Every file whose last non-comment line names a commit the bump and the guard must read. Both readers grep
# forty hex, so a short or malformed line reads as "no hold": the guard passes vacuously and the bump moves
# the pin (engine#4067).
HOLD_FILES = ("config/hrx-system-hold.config", "config/llama-mirror-hold.config")

# Pins that are NOT gitlinks, so the submodule walk above cannot see them and a stale branch can revert one of
# these invisibly (BACKLOG 12-12, from the #4345 review): the private kernels the release compiles in, and the
# Lemonade fork commit the README badge reports. Both are 40-hex values in a file the bump edits by hand, which is
# exactly the shape `git diff` shows and nothing checks. Each entry is (path, repo, regex whose group 1 is the pin).
# A pin's REPOSITORY is part of the pin: `config/gpu-kernels.config` has moved between `gpu-kernels-private`
# and `gpu-kernels` twice, and a hard-coded name would turn the row into a permanent skip at the next rename (the
# commit a stale branch reverts to may not even be *in* the repo we assumed). So the file names its own repo where
# it can (`repo=`), and only the file that cannot carries a constant. Entries are
# (path, repo pattern or None, default repo, sha pattern); group 1 of each pattern is the value.
FILE_PINS = (
    ("config/gpu-kernels.config", r"^repo=(\S+)\s*$", None, r"^sha=([0-9a-f]{40})\s*$"),
    ("config/lemonade-pin.json", None, "1bit-MONSTER/lemonade", r'"fork"\s*:\s*"([0-9a-f]{40})"'),
)


def file_pin(text, pattern):
    """The pinned 40-hex value in a config file's text, or None when the file does not name one.

    A file that names nothing is a lifted pin, like a hold file; a malformed one is left to the checker that owns
    the file's shape (`config_pin_check.py`, `lemonade_pin_check.py`), so this does not duplicate their rules.
    """
    m = re.search(pattern, text or "", re.MULTILINE)
    return m.group(1) if m else None


def file_repo(text, pattern, default=None):
    """The repository a config file names (`repo=owner/name`), else `default`, else None."""
    if pattern:
        m = re.search(pattern, text or "", re.MULTILINE)
        if m:
            return m.group(1).strip().removesuffix(".git")
    return default


def file_pin_outcome(path, old, new, repo, status=None, http=None):
    """(kind, sentence) for a moved file pin: ok / fail / cannot-tell.

    A moved pin that **cannot be compared** is a cannot-tell, not a pass. Before this, an unresolvable compare
    (HTTP 404 because the sha is not in the repo the file now names) printed `skip` and left the step green -- the
    same "answers OK over a question it did not ask" shape #4345 closed for gitlinks.
    """
    if status is None:
        return ("cannot-tell", f"{path}: {old[:9]} -> {new[:9]} could not be compared in {repo} "
                               f"({http}): a moved pin that cannot be compared is not a pass")
    error = pin_move_error(path, old, new, status)
    if error:
        return ("fail", error)
    return ("ok", f"{path}: {old[:9]} -> {new[:9]} is {status}")


def pin_move_error(path, old, new, status):
    """None when a non-gitlink pin moved forward, else the sentence to print.

    Same rule as the gitlinks: forward is allowed, backwards or sideways drops commits the engine already shipped.
    """
    if status in ("ahead", "identical"):
        return None
    return (f"{path}: {old[:9]} -> {new[:9]} is {status}: a config pin moved backwards or sideways, which reverts "
            f"work the base already has")


def hold_shape_error(path):
    """None when the hold file is readable by the readers, else what is wrong with it.

    A file that names nothing is a lifted hold, which is how it is meant to be lifted. A sha line may carry
    a trailing note and prose lines are ignored, because that is the shape the readers implement.
    """
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    named = [l.strip() for l in lines if l.strip() and not l.lstrip().startswith("#")]
    if not named or any(re.match(r"^[0-9a-f]{40}", l) for l in named):
        return None
    return (f"{path} names {named[0]!r} but no line starts with a 40-character hex sha: the readers would "
            f"see no hold at all, and the bump would move the pin. Write the full commit sha, or delete the "
            f"line to lift the hold.")

HRX_VALIDATED_PIN = "config/hrx-long-prompt-validated-pin.config"


def git_show(ref_path):
    """"<ref>:<path>" as text, or None when either side of that is missing (a file the base does not have)."""
    r = subprocess.run(["git", "show", ref_path], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    if r.returncode != 0:
        # check=True turned a typo in the base ref into an uncaught CalledProcessError traceback.
        # A one-line message and a non-zero exit is what a command-line check should do.
        raise SystemExit(f"check_pins: `git {' '.join(args)}` failed: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode}")
    return r.stdout


def hrx_validation_error(path, new, validated):
    if path == HRX_PATH and new != validated:
        return (f"hrx-system pin {new[:12]} has not passed the long-prompt check; "
                f"run tests/hrx_long_prompt.py on Strix Halo and update {HRX_VALIDATED_PIN}")
    return None


def on_branch_error(path, branch, new, behind_by, moved=True):
    """None when `new` is on the trunk `.gitmodules` names, else why the pin is not a pin.

    "Ahead of the old commit" is satisfied by any descendant, including the head of an unmerged PR branch: a
    CI-tooling PR once moved `third_party/llama.cpp` to a fork PR's branch tip, four commits of somebody else's
    feature, and this check said `ok` because the tip really was ahead (#4283). A pin has to be a commit the
    trunk contains, so the pin bump cannot smuggle a branch that is still under review.

    An UNCHANGED pin gets the same test (BACKLOG line 395): a fork force-push rewrites the trunk, and a pin to a
    commit the rewrite orphaned is no longer contained in the advertised branch even though no PR moved it.
    """
    if behind_by == 0:
        return None
    # `behind_by` is from compare(new, branch): GitHub counts the commits in the base (`new`) that the head
    # (`branch`) does not contain -- commits only on the pin's line, not commits only on the branch.
    if not moved:
        return (f"{path}: pinned {new[:9]} is not contained in `{branch}` ({behind_by} commit(s) not on the branch): "
                f"the pin is off the advertised line (a fork rewrite orphans it) -- re-pin to `{branch}`")
    # Saying "behind main" pointed the reader the wrong way (engine#4464).
    return (f"{path}: {new[:9]} is ahead of the old pin but not on `{branch}` yet "
            f"({behind_by} commit(s) not on `{branch}`): it is a branch tip rather than a pin, so land "
            f"the fork PR that carries it first")


def gitlink(commit, path):
    out = git("ls-tree", commit, "--", path).split()
    return out[2] if len(out) >= 3 and out[1] == "commit" else None


def diff_base(base):
    """The commit the PR's own diff is measured against: merge-base(base, HEAD), or `base` when there is none.

    CI runs `check_pins.py origin/main` on a PR branch, and a branch that predates a pin bump on main carries the
    OLDER pin: comparing `base`'s gitlink directly against HEAD's read that as the PR rolling the pin back
    ("b0c51303e -> 060a1c645 is behind", #4540 and #4542, neither touching a pin: main had moved under them).
    What a PR can roll back is what its own diff moves -- merge-base(base, HEAD)..HEAD. On a branch that is up to
    date (or on main itself) the merge-base is `base`, so nothing else changes.

    A depth-1 checkout has no ancestry to merge-base: HEAD (GitHub's merge ref) and a --depth=1 base ref are two
    shallow roots and `git merge-base` answers nothing (review on engine#4544). The caller that needs this (ci.yml's
    pins step) therefore deepens both refs before calling -- `--deepen` here or the red comes back.
    """
    r = subprocess.run(["git", "merge-base", base, "HEAD"], capture_output=True, text=True)
    mb = r.stdout.strip()
    return mb if r.returncode == 0 and mb else base


def compare(repo, old, new):
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/compare/{old}...{new}",
                                 headers={"Accept": "application/vnd.github+json"})
    if os.environ.get("GITHUB_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["GITHUB_TOKEN"])
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def main():
    # `--help` used to pass `len(sys.argv) == 2`, so it became a base ref, `git diff` returned nothing
    # and the tool exited 0 having printed nothing: a check that answered a request for help with a
    # silent success. It is the worst shape of the three found in this family -- a crash at least says
    # it broke, and this says "all fine".
    if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        return self_test()
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    base = sys.argv[1]
    # the pins to compare are the ones THIS PR's diff moves: merge-base(base, HEAD), not `base` itself (a stale
    # branch whose main moved a pin ahead of it is not a PR that rolls the pin back -- see diff_base)
    against = diff_base(base)
    cfg = git("config", "-f", ".gitmodules", "--get-regexp", r"submodule\..*\.(path|url|branch)")
    subs = {}
    for line in cfg.splitlines():
        key, value = line.split(" ", 1)
        name, field = key[len("submodule."):].rsplit(".", 1)
        subs.setdefault(name, {})[field] = value
    with open(HRX_VALIDATED_PIN, encoding="utf-8") as f:
        validated_hrx_pin = next(
            (line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")),
            "",
        )
    bad = 0
    cannot = 0
    for hold in HOLD_FILES:
        shape_error = hold_shape_error(hold)
        if shape_error:
            print(f"FAIL {shape_error}")
            bad += 1
    for sub in subs.values():
        path, url = sub.get("path"), sub.get("url", "")
        old, new = gitlink(against, path), gitlink("HEAD", path)
        if not old or not new:
            continue
        moved = old != new
        if moved:
            validation_error = hrx_validation_error(path, new, validated_hrx_pin)
            if validation_error:
                print(f"FAIL {validation_error}")
                bad += 1
                continue
        m = re.match(r"https://github\.com/([^/]+/[^/]+?)(?:\.git)?/?$", url)
        if not m:
            if moved:
                print(f"skip {path}: {url} is not on GitHub")
            continue
        if moved:
            try:
                status = compare(m.group(1), old, new)["status"]
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
                print(f"cannot tell {path}: cannot compare in {m.group(1)} ({getattr(e, 'code', type(e).__name__)})")
                cannot += 1
                continue
            ok = status in ("ahead", "identical")
            print(f"{'ok  ' if ok else 'FAIL'} {path}: {old[:9]} -> {new[:9]} is {status}")
            bad += not ok
            if not ok:
                continue
        # Forward is necessary, not sufficient: the new commit also has to be one the trunk CONTAINS, or a
        # branch tip passes as a pin (#4283 moved the llama.cpp gitlink to an unmerged PR's head, 4 commits of
        # another lane's feature, and the only question asked was whether it was ahead). Unchanged pins get the
        # same test: a fork rewrite can orphan a pin without any PR moving it (BACKLOG line 395).
        branch = sub.get("branch")
        if not branch:
            if moved:
                print(f"skip {path}: .gitmodules names no branch for it, so a trunk commit cannot be told from a tip")
            continue
        try:
            behind = compare(m.group(1), new, branch)["behind_by"]
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            print(f"cannot tell {path}: cannot compare {new[:9]} against `{branch}` "
                  f"({getattr(e, 'code', type(e).__name__)})")
            cannot += 1
            continue
        branch_error = on_branch_error(path, branch, new, behind, moved=moved)
        if branch_error:
            print(f"FAIL {branch_error}")
            bad += 1
        elif not moved:
            print(f"ok   {path}: pinned {new[:9]} is contained in `{branch}`")
    for path, repo_pattern, default_repo, pattern in FILE_PINS:
        before, after = git_show(f"{against}:{path}"), git_show(f"HEAD:{path}")
        if before is None or after is None:
            print(f"skip {path}: not in both the base and HEAD")
            continue
        old, new = file_pin(before, pattern), file_pin(after, pattern)
        if not old or not new or old == new:
            continue
        repo = file_repo(after, repo_pattern, default_repo) or file_repo(before, repo_pattern, default_repo)
        if not repo:
            print(f"cannot tell {path}: the file names no repository and none is known for it")
            cannot += 1
            continue
        try:
            kind, sentence = file_pin_outcome(path, old, new, repo, status=compare(repo, old, new)["status"])
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            kind, sentence = file_pin_outcome(path, old, new, repo,
                                              http=getattr(e, "code", type(e).__name__))
        print(f"{'FAIL' if kind == 'fail' else 'cannot tell' if kind == 'cannot-tell' else 'ok  '} {sentence}")
        bad += kind == "fail"
        cannot += kind == "cannot-tell"
    if bad:
        print("a pin moved backwards or sideways: point it at a commit that contains the old one "
              "(git submodule update --remote), or label the PR \"pin rollback\" if that is intended")
    if bad:
        return 1
    if cannot:
        # `scripts/pre-pr-checks.sh` prints rc 2 as "could not be told" and apart from a pass; the CI step runs
        # this tool directly, so there rc 2 is a red step like rc 1 -- failing closed either way, and the step
        # annotates the distinct state itself (see the `::warning::` in .github/workflows/ci.yml).
        print("a pin moved and could not be compared: cannot-tell, not a pass (rc 2)")
        return 2
    return 0


def self_test():
    """The file-pin rules, on strings: what the parse accepts and what a move is allowed to be.

    The network half (the compare API) is exercised by the required step on every pin bump; what can be wrong
    silently is the parsing and the verdict, and both are pure functions.
    """
    fails = 0

    def chk(what, got, want):
        nonlocal fails
        if got == want:
            print(f"  ok    {what}")
        else:
            print(f"  FAIL  {what}: got {got!r}, want {want!r}")
            fails += 1

    # Fixture strings, not the repository's own files: an arm over current content fails on a tree where the pin is
    # legitimately lifted, and at that point it tests the file rather than `file_pin` (review on #4348; the same
    # shape took a required build down this morning when a live ledger entry was used as an example).
    kpat = next(p for f, _, _, p in FILE_PINS if f == "config/gpu-kernels.config")
    lpat = next(p for f, _, _, p in FILE_PINS if f == "config/lemonade-pin.json")
    kernels = "repo=1bit-MONSTER/gpu-kernels\nsha=" + "a" * 40 + "\n"
    lemonade = '{\n "fork": "' + "b" * 40 + '"\n}\n'
    chk("the kernels pin is read out of its config", file_pin(kernels, kpat), "a" * 40)
    chk("the lemonade fork pin is read out of its json", file_pin(lemonade, lpat), "b" * 40)
    # ... and the live files are covered by a question that cannot go stale: whatever they hold is either no pin or
    # a 40-hex one, which is the shape the readers need.
    for path, _, _, pat in FILE_PINS:
        live = pathlib.Path(path).read_text(encoding="utf-8") if pathlib.Path(path).is_file() else ""
        pin = file_pin(live, pat)
        chk(f"{path} is a pin or a lifted pin, never a malformed one", pin is None or len(pin) == 40, True)
    chk("a file that names no pin reads as none", file_pin("# only comments\n", kpat), None)
    chk("a short sha is not read as a pin", file_pin("sha=abc1234\n", kpat), None)
    # A pin's repository is part of the pin: the kernels config has named two different repos, and resolving it from
    # the file is what keeps a rename from turning the row into a permanent skip.
    old, new = "a" * 40, "b" * 40
    krep = next(p for f, p, _, _ in FILE_PINS if f == "config/gpu-kernels.config")
    ldef = next(d for f, _, d, _ in FILE_PINS if f == "config/lemonade-pin.json")
    chk("the repository comes from the file", file_repo("repo=1bit-MONSTER/gpu-kernels\nsha=" + "a" * 40, krep),
        "1bit-MONSTER/gpu-kernels")
    chk("  ... and a .git suffix is not part of the name", file_repo("repo=1bit-MONSTER/x.git\n", krep), "1bit-MONSTER/x")
    chk("a file with no repo line falls back to the constant", file_repo("sha=" + "a" * 40, krep, "fallback/repo"),
        "fallback/repo")
    chk("the lemonade file uses its constant", file_repo('{"fork": "x"}', None, ldef), ldef)
    # The three outcomes of a moved pin, including the one that used to print `skip` and leave the step green.
    chk("a moved pin that compares forward is ok",
        file_pin_outcome("p", old, new, "o/r", status="ahead")[0], "ok")
    chk("a moved pin that compares behind fails",
        file_pin_outcome("p", old, new, "o/r", status="behind")[0], "fail")
    kind, sentence = file_pin_outcome("config/gpu-kernels.config", old, new, "1bit-MONSTER/gpu-kernels", http=404)
    chk("a moved pin it cannot compare is cannot-tell, not a pass", kind, "cannot-tell")
    chk("  ... and the sentence says why", "404" in sentence and "not a pass" in sentence, True)
    chk("a forward move is allowed", pin_move_error("config/x", old, new, "ahead"), None)
    # BACKLOG line 395: containment is checked for a pin that did not move too, and the reason differs.
    chk("a moved pin contained in the branch passes", on_branch_error("p", "main", new, 0, moved=True), None)
    chk("an unchanged pin contained in the branch passes", on_branch_error("p", "main", new, 0, moved=False), None)
    moved_err = on_branch_error("p", "main", new, 4, moved=True) or ""
    chk("a moved branch tip is refused as a tip", "branch tip rather than a pin" in moved_err, True)
    chk("a moved branch tip counts commits not on the branch, not the reverse",
        "4 commit(s) not on `main`" in moved_err and "only on the branch" not in moved_err, True)
    orphan_err = on_branch_error("p", "main", new, 42, moved=False) or ""
    chk("an unchanged orphan pin is refused as off the advertised line",
        "not contained in `main`" in orphan_err and "re-pin" in orphan_err, True)
    chk("an unchanged pin is not a move", pin_move_error("config/x", old, new, "identical"), None)
    for status in ("behind", "diverged"):
        got = pin_move_error("config/gpu-kernels.config", old, new, status) or ""
        chk(f"a {status} move is refused, naming the file", "config/gpu-kernels.config" in got and status in got, True)
    print(f"check_pins self-test: {'ok' if not fails else str(fails) + ' failure(s)'}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
