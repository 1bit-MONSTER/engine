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


if __name__ == "__main__":
    unittest.main()
