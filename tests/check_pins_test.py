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
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import check_pins


class HrxValidationTest(unittest.TestCase):
    def test_changed_hrx_pin_requires_matching_validated_pin(self):
        error = check_pins.hrx_validation_error(
            check_pins.HRX_PATH, "a" * 40, "b" * 40
        )
        self.assertIn("long-prompt check", error)

    def test_validated_hrx_pin_is_allowed(self):
        self.assertIsNone(check_pins.hrx_validation_error(
            check_pins.HRX_PATH, "a" * 40, "a" * 40
        ))

    def test_other_submodule_does_not_require_hrx_validation(self):
        self.assertIsNone(check_pins.hrx_validation_error(
            "third_party/llama.cpp", "a" * 40, "b" * 40
        ))


class HoldShapeTest(unittest.TestCase):
    """A hold line the readers cannot read must be an error, not an empty hold (engine#4067)."""

    def hold(self, text):
        path = os.path.join(self._dir.name, "hold.config")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return check_pins.hold_shape_error(path)

    def setUp(self):
        import tempfile
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)

    def test_a_short_sha_is_an_error(self):
        error = self.hold("# held\n" + "a" * 10 + "\n")
        self.assertIn("40-character hex sha", error)

    def test_prose_with_no_sha_is_an_error(self):
        self.assertIn("40-character hex sha", self.hold("not-a-sha\n"))

    def test_a_full_sha_is_fine(self):
        self.assertIsNone(self.hold("# held\n" + "a" * 40 + "\n"))

    def test_a_trailing_note_after_the_sha_is_fine(self):
        self.assertIsNone(self.hold("a" * 40 + " 2026-12-09, the move that carried #19\n"))

    def test_comments_only_or_empty_is_a_lifted_hold(self):
        self.assertIsNone(self.hold("# nothing named here\n\n"))
        self.assertIsNone(self.hold(""))

    def test_the_shipped_files_are_readable(self):
        root = os.path.join(os.path.dirname(__file__), "..")
        for name in check_pins.HOLD_FILES:
            self.assertIsNone(check_pins.hold_shape_error(os.path.join(root, name)), name)


class OnBranchTest(unittest.TestCase):
    """Forward is not enough: the new pin has to be a commit the trunk `.gitmodules` names contains.

    #4283 moved `third_party/llama.cpp` to a fork PR's branch tip — 4 commits of another lane's feature — and
    the only question this tool asked was whether it was ahead, which a branch tip always is.
    """

    BRANCH = "1bit/hrx-vulkan-patched"

    def test_a_commit_the_trunk_contains_passes(self):
        self.assertIsNone(check_pins.on_branch_error("third_party/llama.cpp", self.BRANCH, "a" * 40, 0))

    def test_a_branch_tip_is_refused(self):
        error = check_pins.on_branch_error("third_party/llama.cpp", self.BRANCH, "b" * 40, 4)
        self.assertIn("branch tip rather than a pin", error)
        self.assertIn("not on", error)
        self.assertNotIn("behind", error)

    def test_the_message_names_the_branch_the_commit_and_the_count(self):
        error = check_pins.on_branch_error("third_party/llama.cpp", self.BRANCH, "b" * 40, 4)
        self.assertIn(self.BRANCH, error)
        self.assertIn("b" * 9, error)
        self.assertIn("4 commit(s)", error)

    def test_the_count_is_commits_not_on_the_branch(self):
        # compare(new, branch) puts `new` in GitHub's base and `branch` in its head: behind_by counts the
        # commits the base (`new`, the pin) has that the head (`branch`, the trunk) lacks. Saying "only on
        # the branch" inverted the direction and described a branch-ahead tip as trunk-only commits.
        error = check_pins.on_branch_error("third_party/llama.cpp", self.BRANCH, "b" * 40, 4)
        self.assertIn("4 commit(s) not on `1bit/hrx-vulkan-patched`", error)
        self.assertNotIn("only on the branch", error)

    def test_one_commit_behind_is_refused_too(self):
        self.assertIsNotNone(check_pins.on_branch_error("third_party/hrx-system", "1bit/main", "c" * 40, 1))

    def test_the_branch_comes_from_gitmodules_for_the_shipped_submodules(self):
        # The branch the check uses is the one the repo declares, not a guess: a default_branch lookup would
        # answer `master` for the llama.cpp fork and refuse every legitimate pin.
        import subprocess
        out = subprocess.run(["git", "config", "-f", os.path.join(os.path.dirname(__file__), "..", ".gitmodules"),
                              "--get-regexp", r"submodule\..*\.branch"],
                             capture_output=True, text=True).stdout
        self.assertIn("1bit/hrx-vulkan-patched", out)
        self.assertIn("1bit/main", out)


class StaleBranchTest(unittest.TestCase):
    """A PR that does not touch a pin must not go red because main moved a pin ahead of its branch.

    #4540 (parity-row) and #4542 (hf_release_check) were both reported as
    "third_party/llama.cpp: b0c51303e -> 060a1c645 is behind" -- neither touched a pin: main had bumped
    llama.cpp (#4537) and lemonade (#4539) under a branch cut before those bumps. What a PR can roll back
    is what its own diff moves, merge-base(base, HEAD)..HEAD, not `base`'s value against HEAD's.
    """

    OLD = "1" * 40
    NEW = "2" * 40

    def sh(self, *args, cwd=None):
        import subprocess
        return subprocess.run(["git", "-C", cwd or self.repo, *args], check=True,
                              capture_output=True, text=True, env=self.env).stdout.strip()

    def write(self, name, text):
        path = os.path.join(self.repo, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def commit(self, msg, add_all=True):
        # no `add -A` after a --cacheinfo gitlink: the submodule has no work-tree directory here and add -A would
        # stage its removal, leaving the commit without the pin the test is about
        if add_all:
            self.sh("add", "-A")
        self.sh("commit", "-q", "-m", msg)
        return self.sh("rev-parse", "HEAD")

    def setUp(self):
        import contextlib, io, shutil, subprocess, tempfile
        self._ctx = (contextlib, io, subprocess)
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.repo = self._dir.name
        self.env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid",
                        GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid")
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.cwd = os.getcwd()
        os.chdir(self.repo)
        self.addCleanup(os.chdir, self.cwd)
        self.sh("init", "-q", "-b", "main")
        for rel in (*check_pins.HOLD_FILES, check_pins.HRX_VALIDATED_PIN, *(p for p, *_ in check_pins.FILE_PINS)):
            os.makedirs(os.path.dirname(os.path.join(self.repo, rel)), exist_ok=True)
            shutil.copy(os.path.join(root, rel), os.path.join(self.repo, rel))
        self.write(".gitmodules",
                   '[submodule "llama.cpp"]\n\tpath = third_party/llama.cpp\n'
                   '\turl = https://github.com/1bit-MONSTER/llama.cpp\n'
                   '\tbranch = 1bit/hrx-vulkan-patched\n')
        self.write("README.md", "repo\n")
        # commit A: the pin the branch will be cut at
        self.sh("update-index", "--add", "--cacheinfo", f"160000,{self.OLD},third_party/llama.cpp")
        self.write("config/lemonade-pin.json", '{\n "fork": "' + "a" * 40 + '"\n}\n')
        self.sh("add", ".gitmodules", "README.md", "config")
        self.a = self.commit("A: pin " + self.OLD[:9], add_all=False)
        # C: an unrelated commit on main after A -- the base a PR cut at A is later merged into (the merge base)
        self.write("c.txt", "main moved, no pin\n")
        self.sh("add", "c.txt")
        self.c = self.commit("C: main moves, no pin", add_all=False)
        # main moves both pins (gitlink + the lemonade FILE_PINS entry) -- what #4537/#4539 did under #4540
        self.sh("update-index", "--add", "--cacheinfo", f"160000,{self.NEW},third_party/llama.cpp")
        self.write("config/lemonade-pin.json", '{\n "fork": "' + "b" * 40 + '"\n}\n')
        self.sh("add", "config/lemonade-pin.json")
        self.b = self.commit("B: main moves both pins", add_all=False)
        # a PR branch cut BEFORE B, touching no pin at all
        self.sh("checkout", "-q", "-b", "pr", self.a)
        self.write("notes.txt", "unrelated change\n")
        self.sh("add", "notes.txt")
        self.commit("pr: unrelated", add_all=False)
        self.pr_head = self.sh("rev-parse", "HEAD")

    def run_check(self, base, status="behind", behind_by=0):
        """main() with compare() stubbed: `status` is what a MOVED pin's compare answers, calls are recorded."""
        contextlib, io, subprocess = self._ctx
        calls = []

        def fake_compare(repo, old, new):
            calls.append((repo, old, new))
            if old == new:
                return {"status": "identical", "behind_by": behind_by}
            return {"status": status, "behind_by": behind_by}

        real_compare, real_argv = check_pins.compare, sys.argv
        check_pins.compare, sys.argv = fake_compare, ["check_pins.py", base]
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                rc = check_pins.main()
        finally:
            check_pins.compare, sys.argv = real_compare, real_argv
        return rc, out.getvalue(), calls

    def test_the_merge_base_is_what_a_pr_s_diffs_against(self):
        self.assertEqual(check_pins.diff_base(self.b), self.a)
        self.assertEqual(check_pins.diff_base("HEAD"), self.pr_head)

    def ci_clone(self, deepen=False):
        """A depth-1 clone shaped like CI's build job: the PR's merge ref (merged into C, the main it was pushed
        against, so its tree still carries the OLD pin) as a shallow root, and origin/main (B, the NEW pin) fetched
        --depth=1 as another. `git merge-base origin/main HEAD` answers nothing there. `deepen=True` runs the two
        fetches ci.yml's pins step now does and makes the merge base reachable."""
        import subprocess, tempfile
        self.sh("checkout", "-q", "-b", "mr", self.c)
        self.sh("merge", "-q", "--no-ff", "-m", "mr: merge pr into C", "pr")
        self.sh("checkout", "-q", "pr")
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        clone = os.path.join(d.name, "repo")
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", "mr",
                        "file://" + self.repo, clone], check=True, capture_output=True, text=True)
        subprocess.run(["git", "-C", clone, "fetch", "-q", "--depth", "1", "origin",
                        "main:refs/remotes/origin/main"], check=True, capture_output=True, text=True)
        if deepen:
            for refspec in ("+refs/heads/main:refs/remotes/origin/main", "+refs/heads/mr:refs/remotes/origin/mr"):
                subprocess.run(["git", "-C", clone, "fetch", "-q", "--deepen=10", "origin", refspec],
                               check=True, capture_output=True, text=True)
        return clone

    def test_a_depth_one_clone_has_no_merge_base_in_git(self):
        import subprocess
        clone = self.ci_clone()
        r = subprocess.run(["git", "-C", clone, "rev-list", "--parents", "-n", "1", "HEAD"],
                           capture_output=True, text=True)
        self.assertEqual(len(r.stdout.split()), 1, r.stdout)        # one word: a shallow root
        r = subprocess.run(["git", "-C", clone, "merge-base", "origin/main", "HEAD"],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0, r.stdout)              # git has nothing to answer with

    def test_the_depth_one_clone_reproduces_the_reported_red(self):
        # control: without the history ci.yml's pins step now fetches, the depth-1 clone falls back to base
        # (origin/main, the newer pin) against the stale merge ref's older one -> the FAIL from #4540/#4542
        clone = self.ci_clone()
        os.chdir(clone)
        try:
            rc, out, _ = self.run_check("origin/main", status="behind")
        finally:
            os.chdir(self.repo)
        self.assertEqual(rc, 1, out)
        self.assertIn("is behind", out)

    def test_deepening_both_sides_finds_the_merge_base_and_clears_the_red(self):
        # the ci.yml pins step's two --deepen fetches on the same depth-1 clone: merge-base is now C (the main
        # the merge ref was built on), the pins are unchanged against it, and the run is clean
        import subprocess
        clone = self.ci_clone(deepen=True)
        os.chdir(clone)
        try:
            mb = subprocess.run(["git", "merge-base", "origin/main", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
            self.assertEqual(mb, self.c)
            self.assertEqual(check_pins.diff_base("origin/main"), self.c)
            rc, out, _ = self.run_check("origin/main", status="behind")
        finally:
            os.chdir(self.repo)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("FAIL", out)

    def test_the_ci_pins_step_deepens_both_sides(self):
        # the workflow must keep the two fetches that make the merge base reachable (the arm above runs the same)
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        with open(os.path.join(root, ".github", "workflows", "ci.yml"), encoding="utf-8") as f:
            wf = f.read()
        at = wf.index("Submodule pins only move forward")
        step = wf[at:at + 4000]
        self.assertIn("--deepen=", step)
        self.assertIn("refs/pull/", step)
        self.assertNotIn("--depth=1 origin \"${{ github.base_ref }}\"", step)

    def test_a_stale_branch_that_touches_no_pin_is_not_a_rollback(self):
        # sanity: the commits carry the pins the fixture talks about (a --cacheinfo gitlink an `add -A` dropped
        # would make this test vacuous)
        self.assertEqual(self.sh("ls-tree", self.a, "--", "third_party/llama.cpp").split()[2], self.OLD)
        self.assertEqual(self.sh("ls-tree", self.b, "--", "third_party/llama.cpp").split()[2], self.NEW)
        self.assertEqual(self.sh("ls-tree", "HEAD", "--", "third_party/llama.cpp").split()[2], self.OLD)
        rc, out, calls = self.run_check(self.b, status="behind")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("is behind", out)
        self.assertNotIn("FAIL", out)
        # the gitlink was never compared OLD->NEW as a move (only the branch containment asked about NEW)
        self.assertFalse(any(old == self.NEW and new == self.OLD for _, old, new in calls), calls)

    def test_a_branch_that_really_moves_a_pin_backwards_still_fails(self):
        # the control: a PR cut at A that DOES move the gitlink, to a commit compare() calls "behind"
        self.sh("checkout", "-q", "-b", "back", self.a)
        self.sh("update-index", "--add", "--cacheinfo", f"160000,{'3' * 40},third_party/llama.cpp")
        self.commit("back: moves the pin", add_all=False)
        rc, out, _calls = self.run_check(self.b, status="behind")
        self.assertEqual(rc, 1, out)
        self.assertIn("is behind", out)

    def test_no_merge_base_falls_back_to_the_base_ref(self):
        self.assertEqual(check_pins.diff_base("no-such-ref-xyz"), "no-such-ref-xyz")


if __name__ == "__main__":
    unittest.main()
