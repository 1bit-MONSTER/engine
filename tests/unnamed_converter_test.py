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
"""`registry_build.unnamed_converters` reports a converter whose arch gguf-py cannot name (engine#3817).

The case that prompted it, on the pin: `conversion/k2_horizon.py` registers `K2HorizonForCausalLM` with
`model_arch = gguf.MODEL_ARCH.K2HORIZON`, the runtime builds `k2-horizon`, and `MODEL_ARCH_NAMES` in
`gguf-py/gguf/constants.py` has no `K2HORIZON` entry -- so `conversion/base.py`'s
`gguf.MODEL_ARCH_NAMES[self.model_arch]` raises KeyError at conversion time, and `hf_to_gguf()` drops the class
with the vision projectors. The census then reads the class as "unmapped" with nothing to explain why.

Every arm here builds a synthetic tree, so it passes whether or not the pin carries the real bug.
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import registry_build  # noqa: E402

CONSTANTS = '''
MODEL_ARCH_NAMES = {
    MODEL_ARCH.LLAMA: "llama",
    MODEL_ARCH.MMPROJ: "clip",
}
'''

REGISTERED_BUT_UNNAMED = '''
from .base import ModelBase, TextModel, gguf

@ModelBase.register("K2HorizonForCausalLM")
class K2HorizonModel(TextModel):
    model_arch = gguf.MODEL_ARCH.K2HORIZON
'''

NAMED = '''
from .base import ModelBase, TextModel, gguf

@ModelBase.register("LlamaForCausalLM")
class LlamaModel(TextModel):
    model_arch = gguf.MODEL_ARCH.LLAMA
'''

PROJECTOR = '''
from .base import MmprojModel, gguf

@MmprojModel.register("LlavaForConditionalGeneration")
class LlavaMmproj(MmprojModel):
    model_arch = gguf.MODEL_ARCH.MMPROJ
'''


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def tree(files):
    root = tempfile.mkdtemp()
    os.makedirs(os.path.join(root, "conversion"))
    os.makedirs(os.path.join(root, "gguf-py", "gguf"))
    write(os.path.join(root, "convert_hf_to_gguf.py"), "")
    write(os.path.join(root, "gguf-py", "gguf", "constants.py"), CONSTANTS)
    for name, body in files.items():
        write(os.path.join(root, "conversion", name), body)
    return root


class UnnamedConverter(unittest.TestCase):
    def test_a_registered_class_whose_arch_has_no_name_is_reported(self):
        r = registry_build.unnamed_converters(tree({"k2_horizon.py": REGISTERED_BUT_UNNAMED}))
        self.assertEqual(len(r), 1, r)
        self.assertEqual(r[0][0], "K2HorizonModel")
        self.assertEqual(r[0][1], "K2HORIZON")
        self.assertEqual(r[0][2], ["K2HorizonForCausalLM"])
        self.assertEqual(r[0][3], "k2_horizon.py")

    def test_a_named_class_is_not_reported(self):
        self.assertEqual(registry_build.unnamed_converters(tree({"llama.py": NAMED})), [])

    def test_a_projector_is_not_reported(self):
        # MMPROJ is the one arch that is legitimately absent: it carries no text architecture.
        self.assertEqual(registry_build.unnamed_converters(tree({"llava.py": PROJECTOR})), [])

    def test_the_two_are_distinguished_by_the_map_not_by_the_class(self):
        t = tree({"k2_horizon.py": REGISTERED_BUT_UNNAMED, "llama.py": NAMED})
        self.assertEqual([x[0] for x in registry_build.unnamed_converters(t)], ["K2HorizonModel"])
        # ...and hf_to_gguf() is what silently drops it, which is why the report exists.
        self.assertNotIn("K2HorizonForCausalLM", registry_build.hf_to_gguf(t))
        self.assertIn("LlamaForCausalLM", registry_build.hf_to_gguf(t))


if __name__ == "__main__":
    unittest.main(verbosity=2)
