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
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import release_review as gate
import release_sign as signing


class ReviewTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.review = self.root / "review.json"
        self.evidence = self.root / "evidence.md"
        self.evidence.write_bytes(b"fixture disposition")
        self.seed = os.urandom(32)
        key = patch.object(gate, "RELEASE_V3_PUB", signing._ed.public_key(self.seed).hex())
        key.start()
        self.addCleanup(key.stop)
        self.record = dict(schema="1bit-daybreak-v1", repository=gate.REPO, tag="v2026.53-rc3",
                           target_commit_sha="a"*40, status="completed", decision="approved",
                           run_id="fixture", reviewer="tester", unresolved_blockers=0,
                           evidence_sha256=hashlib.sha256(self.evidence.read_bytes()).hexdigest())

    def write(self, domain="security-review", **changes):
        self.review.write_text(json.dumps(dict(self.record, **changes)))
        sig = signing.sign(str(self.review), self.seed, gate.DEFAULT_KEY_ID, signing.DOMAINS[domain])
        (self.root / "review.json.sig").write_text(sig)

    def verify(self):
        return gate.check(self.root, gate.REPO, self.record["tag"], self.record["target_commit_sha"])

    def test_approved(self):
        self.write()
        self.assertEqual(self.verify(), hashlib.sha256(self.review.read_bytes()).hexdigest())

    def test_refuse(self):
        for fields in [dict(status="running"), dict(status="failed"), dict(decision="pending"),
                       dict(unresolved_blockers=1), dict(unresolved_blockers=False),
                       dict(unresolved_blockers=0.0), dict(unresolved_blockers="0"),
                       dict(unresolved_blockers=None),
                       dict(tag="v2026.53"), dict(target_commit_sha="b"*40), dict(repository="other"),
                       dict(run_id=""), dict(reviewer=" "), dict(domain="release"), dict(extra=1)]:
            with self.subTest(fields=fields):
                self.write(**fields)
                with self.assertRaises(ValueError):
                    self.verify()

    def test_changed(self):
        self.write()
        self.review.write_bytes(self.review.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            self.verify()
        self.write()
        self.evidence.write_bytes(b"different")
        with self.assertRaises(ValueError):
            self.verify()

    def test_untrusted_key(self):
        self.seed = os.urandom(32)
        self.write()
        with self.assertRaises(ValueError):
            self.verify()


if __name__ == "__main__":
    unittest.main()
