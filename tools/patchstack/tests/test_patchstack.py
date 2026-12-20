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
"""Unit tests for tools/patchstack/patchstack.py (no network, tiny temp repos)."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
SCRIPT = HERE.parent / "patchstack.py"


def git(repo: pathlib.Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )


def write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class PatchstackTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="patchstack-test-")
        self.root = pathlib.Path(self.tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        git(self.repo, "init", "-q")
        git(self.repo, "config", "user.name", "test")
        git(self.repo, "config", "user.email", "test@example.invalid")
        write(self.repo / "a.txt", "alpha\n")
        write(self.repo / "b.txt", "beta\n")
        write(self.repo / "d.txt", "delta\n")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-q", "-m", "base")
        self.base = git(self.repo, "rev-parse", "HEAD").stdout.strip()
        write(self.repo / "a.txt", "alpha\nALPHA\n")
        write(self.repo / "b.txt", "beta\nBETA\n")
        (self.repo / "d.txt").unlink()
        write(self.repo / "c.txt", "charlie\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "fork")
        self.fork = git(self.repo, "rev-parse", "HEAD").stdout.strip()
        self.manifest = {
            "schema": "patchstack/v1",
            "name": "toy",
            "upstream": "example/toy",
            "fork": "example/toy-fork",
            "base": self.base,
            "fork_ref": self.fork,
            "ignore_whitespace": True,
            "topics": [
                {"id": "01-a", "order": 1, "classification": "generic", "files": ["a.txt"]},
                {"id": "02-b", "order": 2, "classification": "generic", "files": ["b.txt"]},
                {"id": "03-rest", "order": 3, "classification": "backend-only", "files": ["c.txt", "d.txt"]},
            ],
        }
        self.manifest_path = self.root / "toy.json"
        self.manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            text=True,
            capture_output=True,
        )

    def test_validate_and_export_and_verify(self) -> None:
        p = self.run_cli("validate", "--manifest", str(self.manifest_path), "--repo", str(self.repo))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("OK toy", p.stdout)
        out = self.root / "patches"
        p = self.run_cli(
            "export", "--manifest", str(self.manifest_path), "--repo", str(self.repo), "--out", str(out)
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(len(list(out.glob("*.patch"))), 3)
        p = self.run_cli(
            "verify",
            "--manifest",
            str(self.manifest_path),
            "--repo",
            str(self.repo),
            "--work-dir",
            str(self.root / "verify-work"),
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        proof = json.loads(p.stdout)
        self.assertTrue(proof["tree_equal"])
        self.assertEqual(proof["index_tree"], proof["fork_tree"])

    def test_validate_detects_missing_and_duplicate(self) -> None:
        broken = json.loads(self.manifest_path.read_text())
        broken["topics"][0]["files"].append("a.txt")
        path = self.root / "duplicate.json"
        path.write_text(json.dumps(broken))
        p = self.run_cli("validate", "--manifest", str(path), "--repo", str(self.repo))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("duplicate file assignment", p.stdout + p.stderr)
        missing = json.loads(self.manifest_path.read_text())
        missing["topics"][2]["files"].remove("d.txt")
        path = self.root / "missing.json"
        path.write_text(json.dumps(missing))
        p = self.run_cli("validate", "--manifest", str(path), "--repo", str(self.repo))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("coverage failed", p.stdout + p.stderr)

    def test_validate_rejects_dangling_or_future_deps(self) -> None:
        broken = json.loads(self.manifest_path.read_text())
        broken["topics"][0]["deps"] = ["03-rest"]  # later topic
        path = self.root / "future-dep.json"
        path.write_text(json.dumps(broken))
        p = self.run_cli("validate", "--manifest", str(path), "--repo", str(self.repo))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("not earlier in order", p.stdout + p.stderr)
        broken = json.loads(self.manifest_path.read_text())
        broken["topics"][0]["deps"] = ["99-missing"]
        path = self.root / "missing-dep.json"
        path.write_text(json.dumps(broken))
        p = self.run_cli("validate", "--manifest", str(path), "--repo", str(self.repo))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("unknown 99-missing", p.stdout + p.stderr)

    def test_replay_dropped_topic_still_verifies(self) -> None:
        # A topic marked replay=false stays in the manifest/tree proof but is
        # not applied during replay and does not count as a conflict.
        dropped = json.loads(self.manifest_path.read_text())
        dropped["topics"][0]["replay"] = False
        dropped["topics"][0]["notes"] = "stale upstream snapshot"
        path = self.root / "dropped.json"
        path.write_text(json.dumps(dropped))
        p = self.run_cli(
            "verify", "--manifest", str(path), "--repo", str(self.repo),
            "--work-dir", str(self.root / "verify-dropped"),
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue(json.loads(p.stdout)["tree_equal"])
        git(self.repo, "checkout", "-q", "-b", "upstream-dropped", self.base)
        upstream = git(self.repo, "rev-parse", "HEAD").stdout.strip()
        report_json = self.root / "dropped-report.json"
        p = self.run_cli(
            "replay", "--manifest", str(path), "--repo", str(self.repo),
            "--upstream-ref", upstream, "--work-dir", str(self.root / "replay-dropped"),
            "--report-json", str(report_json), "--fail-on-conflict",
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        report = json.loads(report_json.read_text())
        statuses = {t["id"]: t["status"] for t in report["topics"]}
        self.assertEqual(statuses["01-a"], "dropped")
        self.assertEqual(statuses["02-b"], "clean")
        self.assertEqual(statuses["03-rest"], "clean")
        self.assertEqual(report["summary"]["dropped"], 1)
        self.assertEqual(report["topics"][0]["note"], "stale upstream snapshot")
        # Non-boolean replay is rejected by load_manifest.
        bad = json.loads(self.manifest_path.read_text())
        bad["topics"][0]["replay"] = "no"
        path = self.root / "bad-replay.json"
        path.write_text(json.dumps(bad))
        p = self.run_cli("validate", "--manifest", str(path), "--repo", str(self.repo))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("replay must be true or false", p.stdout + p.stderr)

    def test_replay_clean_landed_conflict(self) -> None:
        # Build an independent upstream branch from the base: leaves a.txt
        # untouched (clean), already has b.txt's change (landed), and changed
        # d.txt differently (conflict for topic 03).
        git(self.repo, "checkout", "-q", "-b", "upstream", self.base)
        write(self.repo / "b.txt", "beta\nBETA\n")
        write(self.repo / "d.txt", "delta\nUPSTREAM\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "upstream")
        upstream = git(self.repo, "rev-parse", "HEAD").stdout.strip()
        report_json = self.root / "report.json"
        report_md = self.root / "report.md"
        p = self.run_cli(
            "replay",
            "--manifest",
            str(self.manifest_path),
            "--repo",
            str(self.repo),
            "--upstream-ref",
            upstream,
            "--work-dir",
            str(self.root / "replay-work"),
            "--report-json",
            str(report_json),
            "--report-md",
            str(report_md),
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        report = json.loads(report_json.read_text())
        statuses = {t["id"]: t["status"] for t in report["topics"]}
        self.assertEqual(statuses["01-a"], "clean")
        self.assertEqual(statuses["02-b"], "landed-upstream")
        self.assertEqual(statuses["03-rest"], "conflict")
        self.assertIn("d.txt", report["topics"][2]["conflict_files"])
        # Replay continued past the earlier topics and reported the conflict.
        self.assertIn("**conflict**", report_md.read_text())
        # --fail-on-conflict turns a conflict report into a non-zero exit.
        p = self.run_cli(
            "replay",
            "--manifest",
            str(self.manifest_path),
            "--repo",
            str(self.repo),
            "--upstream-ref",
            upstream,
            "--work-dir",
            str(self.root / "replay-work-strict"),
            "--fail-on-conflict",
        )
        self.assertEqual(p.returncode, 1, p.stderr)


if __name__ == "__main__":
    unittest.main()
