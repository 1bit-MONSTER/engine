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
"""Exercise merged GDN bindings without Loom or a GPU."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.loom_qwen35 import bind, plan


def fixture():
    return dict(arch="qwen35", layers=2, hidden=1024, recurrent_layers=[0],
                gdn=dict(v_heads=16, k_heads=16, inner=2048, head_k=128, head_v=128),
                tensors={"blk.0.attn_qkv_gate.weight": dict(type="q8_0", shape=[1024, 8192]),
                         "blk.0.ssm_beta_alpha.weight": dict(type="q8_0", shape=[1024, 32]),
                         "blk.1.attn_q.weight": dict(type="q8_0", shape=[1024, 4096])})


# The generator emits alpha first even though beta occupies the first rows.
IR = """  %qkv = command.parameter %weights, "blk.0.attn_qkv.weight" : view<6684672xi8>
  %gate = command.parameter %weights, "blk.0.attn_gate.weight" : view<2228224xi8>
  %alpha = command.parameter %weights, "blk.0.ssm_alpha.weight" : view<17408xi8>
  %beta = command.parameter %weights, "blk.0.ssm_beta.weight" : view<17408xi8>
  %q = command.parameter %weights, "blk.1.attn_q.weight" : view<4456448xi8>
"""


class BindTest(unittest.TestCase):
    def test_q8_aliases(self):
        source = fixture()
        cfg, views = plan(source)
        self.assertEqual(len(source["tensors"]), 3)
        self.assertEqual(cfg["tensors"]["blk.0.attn_qkv.weight"]["shape"], [1024, 6144])
        text = bind(IR, views)
        self.assertEqual(text.count("view.subview"), 4)
        self.assertEqual(text.count("command.parameter"), 3)
        self.assertIn("%gate = view.subview %merged_blk_0_attn_qkv_gate_weight[6684672]", text)
        self.assertIn("%alpha = view.subview %merged_blk_0_ssm_beta_alpha_weight[17408]", text)
        self.assertIn("%beta = view.subview %merged_blk_0_ssm_beta_alpha_weight[0]", text)
        self.assertIn(IR.splitlines()[-1], text)

    def test_grouped_heads_multiple_layers(self):
        cfg = fixture()
        cfg.update(hidden=4096, layers=4, recurrent_layers=[0, 2])
        cfg["gdn"].update(v_heads=32, k_heads=16, inner=4096)
        cfg["tensors"] = {}
        for layer in (0, 2):
            for name, rows in (("attn_qkv_gate", 12288), ("ssm_beta_alpha", 64)):
                cfg["tensors"][f"blk.{layer}.{name}.weight"] = dict(type="q8_0", shape=[4096, rows])
        logical, views = plan(cfg)
        self.assertEqual(len(views), 4)
        self.assertEqual(logical["tensors"]["blk.2.attn_qkv.weight"]["shape"], [4096, 8192])
        self.assertEqual(views["blk.2.attn_qkv_gate.weight"][1][1:], (8192 * 4352, 4096 * 4352))
        self.assertEqual(views["blk.0.ssm_beta_alpha.weight"][1][1:], (32 * 4352, 32 * 4352))

    def test_invalid_dimensions(self):
        for dim in fixture()["gdn"]:
            cfg = fixture()
            cfg["gdn"][dim] = 0
            with self.assertRaises(ValueError):
                plan(cfg)

    def test_mixed_formats(self):
        cfg = fixture()
        cfg["tensors"]["blk.0.attn_qkv_gate.weight"]["type"] = "q6_k"
        cfg["tensors"]["blk.0.ssm_beta_alpha.weight"]["type"] = "q4_k"
        _, views = plan(cfg)
        self.assertEqual(views["blk.0.attn_qkv_gate.weight"][1][1:], (6144 * 840, 2048 * 840))
        self.assertEqual(views["blk.0.ssm_beta_alpha.weight"][1][1:], (9216, 9216))

    def test_domainmix_padded_projections(self):
        # The published 24in1 and 32in1 GGUFs retain two singleton axes
        # and keep the small beta/alpha projection in BF16.
        cfg = fixture()
        cfg["tensors"]["blk.0.attn_qkv_gate.weight"]["shape"] = [1024, 8192, 1, 1]
        cfg["tensors"]["blk.0.ssm_beta_alpha.weight"] = dict(type="bf16", shape=[1024, 32, 1, 1])
        logical, views = plan(cfg)
        self.assertEqual(logical["tensors"]["blk.0.ssm_alpha.weight"], dict(type="bf16", shape=[1024, 16]))
        text = bind(IR.replace("17408", "32768"), views)
        self.assertIn('"blk.0.ssm_beta_alpha.weight" : view<65536xi8>', text)
        self.assertIn("%alpha = view.subview %merged_blk_0_ssm_beta_alpha_weight[32768]", text)
        self.assertIn("%beta = view.subview %merged_blk_0_ssm_beta_alpha_weight[0]", text)

    def test_refuse_non_matrix_and_unsupported_precision(self):
        for shape in ([1024, 32, 1, 2], [1024, 32, 2, 1], [1024, 32, 1, 1, 1], [32, 1024, 1, 1]):
            cfg = fixture()
            cfg["tensors"]["blk.0.ssm_beta_alpha.weight"]["shape"] = shape
            with self.assertRaises(ValueError):
                plan(cfg)
        cfg = fixture()
        cfg["tensors"]["blk.0.attn_qkv_gate.weight"]["type"] = "bf16"
        with self.assertRaises(ValueError):
            plan(cfg)

    def test_refuse_ambiguous_or_invalid_layout(self):
        for entry in (dict(type="f32", shape=[1024, 32]), dict(type="q8_0", shape=[1024, 31])):
            cfg = fixture()
            cfg["tensors"]["blk.0.ssm_beta_alpha.weight"] = entry
            with self.assertRaises(ValueError):
                plan(cfg)
        cfg = fixture()
        cfg["tensors"]["blk.0.ssm_beta.weight"] = {}
        with self.assertRaises(ValueError):
            plan(cfg)

    def test_refuse_drift(self):
        _, views = plan(fixture())
        for code in (IR + IR, IR.replace("17408", "17407"), IR.replace("ssm_alpha", "other")):
            with self.assertRaises(ValueError):
                bind(code, views)


if __name__ == "__main__":
    unittest.main()
