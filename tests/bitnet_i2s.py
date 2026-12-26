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
"""Run with python3 tests/bitnet_i2s.py from the engine checkout."""
import io
from pathlib import Path
import struct
import sys
import unittest

import importlib.util

if importlib.util.find_spec("numpy") is None:
    print("SKIP bitnet_i2s requires NumPy")
    sys.exit(77)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.bitnet_i2s import convert, tq2


class ImportTest(unittest.TestCase):
    def test_lanes_and_scales(self):
        codes = [(i*i + i//5) % 3 for i in range(512)]
        packed = bytes(sum(codes[b+i+32*j] << (6-2*j) for j in range(4))
                       for b in range(0, 512, 128) for i in range(32))
        blocks = tq2(packed, 1.23456)
        decoded = []
        for block in blocks:
            self.assertEqual(bytes(block[64:]), struct.pack("<e", 1.23456))
            decoded.extend((int(block[b+i]) >> (2*j)) & 3
                           for b in (0, 32) for j in range(4) for i in range(32))
        self.assertEqual(decoded, codes)

    def test_invalid(self):
        for shift in range(0, 8, 2):
            with self.assertRaises(ValueError):
                tq2(bytes([3 << shift])*64, 1)
        for scale in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                tq2(bytes(64), scale)
        out = io.BytesIO()
        with self.assertRaisesRegex(ValueError, "SHA256"):
            convert(b"GGUF", out)
        self.assertEqual(out.getvalue(), b"")


if __name__ == "__main__":
    unittest.main()
