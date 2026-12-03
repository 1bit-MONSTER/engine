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
"""scripts/build-amdxdna.sh stages a tree that can actually build.

The failure this guards against is mundane and cost real time: the driver's Makefile generates config_kernel.h through
drivers/accel/tools/configure_kernel.sh, which sits *beside* drivers/accel/amdxdna rather than inside it, so a plain
`cp -a drivers/accel/amdxdna` stages a tree whose first build says "config_kernel.h missing and configure_kernel.sh not
found" -- an error that reads like a missing kernel header. Staging here copies the tool, and these tests hold it there.

--dry-run does the staging and the whole patch series without a kernel tree, so this runs anywhere the submodule is
checked out; the compile itself needs a headers package and is out of scope for CI.
"""
import os
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPT = os.path.join(ROOT, "scripts", "build-amdxdna.sh")
XDNA = os.path.join(ROOT, "third_party", "xdna-driver", "drivers", "accel", "amdxdna")


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def run(*args, out):
    return subprocess.run(["bash", SCRIPT, *args, "--out", out, "--dry-run"],
                          capture_output=True, text=True, timeout=180)


@unittest.skipUnless(os.path.isdir(XDNA), "third_party/xdna-driver submodule not checked out")
class BuildAmdxdnaStages(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp(prefix="amdxdna-test-")

    def tearDown(self):
        shutil.rmtree(self.out, ignore_errors=True)

    def test_the_build_tool_is_staged_beside_the_driver(self):
        r = run("--kver", "7.4.0-rc4-1bit", out=self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        tool = os.path.join(self.out, "xdna", "drivers", "accel", "tools", "configure_kernel.sh")
        self.assertTrue(os.path.isfile(tool),
                        "configure_kernel.sh must be staged or the Makefile cannot generate config_kernel.h")
        self.assertTrue(os.path.isfile(os.path.join(self.out, "xdna", "drivers", "accel", "amdxdna", "Makefile")))

    def test_the_box_series_applies_in_order(self):
        r = run("--kver", "7.4.0-rc4-1bit", out=self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        d = os.path.join(self.out, "xdna", "drivers", "accel", "amdxdna")
        # the pin's own source already mentions AIE2_TEMPORAL_ONLY (the firmware flag), so the marker for 0014 is the
        # parameter declaration, not the word
        self.assertNotIn("module_param(temporal_only", read(os.path.join(d, "aie2_ctx.c")),
                         "0014 is opt-in and must not be in the plain series")
        self.assertIn("owner", read(os.path.join(d, "aie2_solver.c")),
                      "0003 (never share a partition between clients) is part of the series")

    def test_temporal_only_is_opt_in(self):
        r = run("--kver", "7.4.0-rc4-1bit", "--temporal-only", out=self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        ctx = read(os.path.join(self.out, "xdna", "drivers", "accel", "amdxdna", "aie2_ctx.c"))
        self.assertIn("module_param(temporal_only", ctx)
        self.assertIn("0: spatial column partitions", ctx)

    def test_kver_is_required(self):
        r = run(out=self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--kver is required", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
