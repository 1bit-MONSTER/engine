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
"""Exercise the production KAT report format with CPU-only synthetic replies."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import cuda_smoke_proof as gate
import kat


LOG = """print_info: file type   = Q6_K
load_tensors: offloaded 29/29 layers to GPU
load_tensors:        CUDA0 model buffer size =  4045.20 MiB
load_tensors:    CUDA_Host model buffer size =   100.50 MiB"""


class Proof(unittest.TestCase):
    def setUp(self):
        args = argparse.Namespace(url="http://localhost", needle_words=3600, repeat=3, prime=True,
                                  no_cache_check=False, no_logprobs=True, known_fresh_nondet="",
                                  min_divergence=8, max_lp_delta=0.5, cache_margin=1.0, model="kat", timeout=10)
        answers = {case["prompt"]: case["expect"][0] for case in kat.cases(args.needle_words)}

        # Exercise kat.ask and the OpenAI wire format, including the CUDA
        # endpoint's absence of token logprobs. Only mock the network.
        def respond(request, timeout):
            if isinstance(request, str):
                self.assertEqual(request, args.url + "/health")
                return io.BytesIO(b'{"status":"ok"}')
            self.assertEqual(request.full_url, args.url + "/v1/chat/completions")
            body = json.loads(request.data)
            self.assertNotIn("logprobs", body)
            self.assertEqual(body["temperature"], 0)
            text = answers[body["messages"][0]["content"]]
            response = {"choices": [{"message": {"role": "assistant", "content": text}}],
                        "usage": {"prompt_tokens": 99, "completion_tokens": 2}}
            return io.BytesIO(json.dumps(response).encode())

        with patch("urllib.request.urlopen", respond), contextlib.redirect_stdout(io.StringIO()):
            self.cpu = kat.run(args)
            self.cuda = kat.run(args, {row["name"]: row for row in self.cpu["cases"]})

    def test_all_buffers_checked(self):
        prefix = LOG + "\nload_tensors: CUDA1 model buffer size = "
        row = gate.proof(self.cpu, self.cuda, prefix + "3.14 MiB", "Q6_K", "")
        self.assertEqual(row["cuda_model_mib"], [("CUDA0", "4045.20"), ("CUDA1", "3.14")])
        for value in ("1..22 MiB", "inf MiB", "NaN MiB", "-1.00 MiB", "3.14 KiB",
                      "17592186044417.00 MiB", "9" * 400 + ".00 MiB"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "invalid CUDA"):
                gate.proof(self.cpu, self.cuda, prefix + value, "Q6_K", "")

    def test_native(self):
        proof = gate.proof(self.cpu, self.cuda, LOG, "Q6_K", "offloaded 0/29 layers to GPU")
        self.assertEqual(proof["gpu_layers"], "29/29")
        self.assertEqual(len(proof["cases"]), 9)
        self.assertEqual(proof["cases"][3]["case"], "needle")
        self.assertNotIn("text", proof["cases"][0])

    def test_no_device_placement_or_wrong_quant(self):
        for invalid in (LOG.replace("CUDA0", "CPU"), LOG.replace("CUDA0", "CUDA_Host"),
                        LOG.replace("4045.20", "0.00"), LOG.replace("29/29", "0/29"),
                        LOG.replace("Q6_K", "Q4_K_M"), LOG + "\n" + LOG, ""):
            with self.subTest(log=invalid), self.assertRaises(ValueError):
                gate.proof(self.cpu, self.cuda, invalid, "Q6_K", "offloaded 0/29 layers to GPU")

    def test_not_native(self):
        for cpu, cuda in ((dict(self.cpu, served_through={}), self.cuda),
                          (self.cpu, dict(self.cuda, served_through={}))):
            with self.assertRaises(ValueError):
                gate.proof(cpu, cuda, LOG, "Q6_K", "offloaded 0/29 layers to GPU")

    def test_empty_token_lists_cannot_mask_text_drift(self):
        row = self.cuda["cases"][0]
        row["text"] = row["prime"]["text"] = "Paris, France"
        row["drift"] = kat.compare(self.cpu["cases"][0], row)
        self.assertIsNone(row["drift"]["first_divergence"])
        with self.assertRaisesRegex(ValueError, "answers differ"):
            gate.proof(self.cpu, self.cuda, LOG, "Q6_K", "offloaded 0/29 layers to GPU")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cpu-golden.json").write_text(json.dumps(self.cpu))
            (root / "cuda-kat.json").write_text(json.dumps(self.cuda))
            (root / "cuda.log").write_text(LOG)
            (root / "cpu.log").write_text("offloaded 0/29 layers to GPU")
            names = ("model", "binary", "module")
            for name in names:
                (root / name).write_text(name)
            cmd = [sys.executable, "-B", gate.__file__, tmp, "Q6_K", *(str(root / n) for n in names)]
            text = subprocess.check_output(cmd, text=True)
            self.assertTrue(text.startswith("cuda-evidence "))
            self.assertNotIn("Paris", text)
            self.assertEqual(json.loads(text.split(" ", 1)[1])["sha256"],
                             {n: hashlib.sha256(n.encode()).hexdigest() for n in names})
            (root / "cpu.log").write_text(LOG)
            bad = subprocess.run(cmd, text=True, capture_output=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("CPU reference reports GPU layers", bad.stderr)

    def test_missing_case_or_bad_timing(self):
        self.cuda["cases"][-1]["secs"][1] = float("nan")
        with self.assertRaises(ValueError):
            gate.proof(self.cpu, self.cuda, LOG, "Q6_K", "offloaded 0/29 layers to GPU")
        self.cuda["cases"].pop()
        with self.assertRaises(ValueError):
            gate.proof(self.cpu, self.cuda, LOG, "Q6_K", "offloaded 0/29 layers to GPU")


if __name__ == "__main__":
    unittest.main()
