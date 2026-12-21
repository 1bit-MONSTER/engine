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
"""`registry/architectures.json` optional `gguf_also` field: generated from the converter's class body, and the
consumers of the registry still parse the file (engine#3849 item 4 / Cascade-3 S5).

NemotronHModel's `model_arch` is config-dependent (conversion/nemotron.py: NEMOTRON_H_MOE when
num_experts_per_tok is present, beside the class-level NEMOTRON_H), so `NemotronHForCausalLM`'s registry entry
keeps `"gguf": "nemotron_h"` (a string, what consumers read) and gains `"gguf_also": ["nemotron_h_moe"]`.

Arms, offline:
- the generator emits gguf_also from a class body (synthetic converter tree), a same-primary direct subclass
  inherits it, a class without a body assignment gets none, and an HF-name-guarded switch is not claimed;
- `build()` writes the field beside the string gguf and nothing else changes shape;
- the committed registry still parses in both consumers: `tools/census_watch.py`'s `load_registry()` /
  `model_type_family()` and CMake's `string(JSON ...)` over `gguf_architectures.hrx` and the entry.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import registry_build  # noqa: E402

CONSTANTS = '''
MODEL_ARCH_NAMES = {
    MODEL_ARCH.LLAMA: "llama",
    MODEL_ARCH.NEMOTRON_H: "nemotron_h",
    MODEL_ARCH.NEMOTRON_H_MOE: "nemotron_h_moe",
    MODEL_ARCH.DEEPSEEK2: "deepseek2",
    MODEL_ARCH.DEEPSEEK2OCR: "deepseek2-ocr",
    MODEL_ARCH.BERT: "bert",
    MODEL_ARCH.NOMIC_BERT: "nomic-bert",
    MODEL_ARCH.NOMIC_BERT_MOE: "nomic-bert-moe",
    MODEL_ARCH.GRANITE: "granite",
    MODEL_ARCH.GRANITE_MOE: "granitemoe",
    MODEL_ARCH.GRANITEHYBRID: "granitehybrid",
    MODEL_ARCH.MMPROJ: "clip",
}
'''

NEMOTRON = '''
from .base import ModelBase, TextModel, gguf

@ModelBase.register("NemotronHForCausalLM")
class NemotronHModel(TextModel):
    model_arch = gguf.MODEL_ARCH.NEMOTRON_H

    def __init__(self, *args, **kwargs):
        hparams = kwargs.pop("hparams", None) or {}
        if "num_experts_per_tok" in hparams:
            self.model_arch = gguf.MODEL_ARCH.NEMOTRON_H_MOE
        super().__init__(*args, **kwargs)
'''

SUB = '''
from .base import ModelBase, gguf
from .nemotron import NemotronHModel

@ModelBase.register("Nemotron3_5TranscribeForConditionalGeneration")
class NemotronTranscribeModel(NemotronHModel):
    model_arch = gguf.MODEL_ARCH.NEMOTRON_H
'''

LLAMA = '''
from .base import ModelBase, TextModel, gguf

@ModelBase.register("LlamaForCausalLM")
class LlamaModel(TextModel):
    model_arch = gguf.MODEL_ARCH.LLAMA
'''

HF_NAME_GUARD = '''
from .base import ModelBase, TextModel, gguf

@ModelBase.register("DeepseekOCRForCausalLM")
class DeepseekOCRModel(TextModel):
    model_arch = gguf.MODEL_ARCH.DEEPSEEK2

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.origin_hf_arch in ("DeepseekOCRForCausalLM",):
            self.model_arch = gguf.MODEL_ARCH.DEEPSEEK2OCR
'''

IFEXP = '''
from .base import ModelBase, TextModel, gguf

@ModelBase.register("NomicBertModel")
class NomicBertModel(TextModel):
    model_arch = gguf.MODEL_ARCH.BERT

    def __init__(self, *args, **kwargs):
        self.is_moe = bool(kwargs.get("moe_every_n_layers"))
        self.model_arch = (gguf.MODEL_ARCH.NOMIC_BERT_MOE if self.is_moe
                           else gguf.MODEL_ARCH.NOMIC_BERT)
        super().__init__(*args, **kwargs)
'''

LOCALVAR = '''
from .base import ModelBase, TextModel, gguf

@ModelBase.register("BambaForCausalLM")
class GraniteHybridModel(TextModel):
    model_arch = gguf.MODEL_ARCH.GRANITEHYBRID

    def __init__(self, *args, **kwargs):
        has_experts = kwargs.get("num_experts_per_tok")
        new_arch = (gguf.MODEL_ARCH.GRANITE_MOE if has_experts else gguf.MODEL_ARCH.GRANITE)
        self.model_arch = new_arch
        super().__init__(*args, **kwargs)
'''

ARCH_CPP = '''static const std::map<llm_arch, const char *> LLM_ARCH_NAMES = {
    { LLM_ARCH_LLAMA, "llama" },
    { LLM_ARCH_NEMOTRON_H, "nemotron_h" },
    { LLM_ARCH_NEMOTRON_H_MOE, "nemotron_h_moe" },
    { LLM_ARCH_DEEPSEEK2, "deepseek2" },
    { LLM_ARCH_DEEPSEEK2OCR, "deepseek2-ocr" },
};
'''

MODEL_CPP = '''llama_model * llama_model_mapping(llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK2OCR:
            break;
    }
}
'''


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def tree():
    root = tempfile.mkdtemp()
    write(os.path.join(root, "convert_hf_to_gguf.py"), "")
    write(os.path.join(root, "gguf-py", "gguf", "constants.py"), CONSTANTS)
    write(os.path.join(root, "conversion", "nemotron.py"), NEMOTRON)
    write(os.path.join(root, "conversion", "nemotron_transcribe.py"), SUB)
    write(os.path.join(root, "conversion", "llama.py"), LLAMA)
    write(os.path.join(root, "conversion", "deepseek.py"), HF_NAME_GUARD)
    write(os.path.join(root, "conversion", "nomic_bert.py"), IFEXP)
    write(os.path.join(root, "conversion", "granite.py"), LOCALVAR)
    write(os.path.join(root, "src", "llama-arch.cpp"), ARCH_CPP)
    write(os.path.join(root, "src", "llama-model.cpp"), MODEL_CPP)
    return root


def main():
    bad = []

    def check(cond, what):
        print(("ok   " if cond else "FAIL ") + what)
        if not cond:
            bad.append(what)

    t = tree()
    try:
        mapping = registry_build.hf_to_gguf(t)
        also = registry_build.hf_to_gguf_also(t)
        check(mapping.get("NemotronHForCausalLM") == "nemotron_h",
              "the class-level arch stays a string gguf: NemotronHForCausalLM -> nemotron_h")
        check(also.get("NemotronHForCausalLM") == ["nemotron_h_moe"],
              "the class-body model_arch assignment emits gguf_also: ['nemotron_h_moe']")
        check(also.get("Nemotron3_5TranscribeForConditionalGeneration") == ["nemotron_h_moe"],
              "a direct subclass with the same primary arch inherits the base's body alternates")
        check(also.get("NomicBertModel") == ["nomic-bert", "nomic-bert-moe"],
              "an IfExp (ternary) assignment yields both branches: nomic-bert + nomic-bert-moe")
        check(also.get("BambaForCausalLM") == ["granite", "granitemoe"],
              "a local variable bound to a ternary yields both branches: granite + granitemoe")
        check("LlamaForCausalLM" not in also, "a class with no body model_arch assignment gets no gguf_also")
        check("DeepseekOCRForCausalLM" not in also,
              "an origin_hf_arch-guarded switch is not claimed for the class's registered names")
        check(all(isinstance(v, str) for v in mapping.values()), "hf_to_gguf() still returns string values only")

        built = registry_build.build(tree=t)["architectures"]
        e = built["NemotronHForCausalLM"]
        check(isinstance(e["gguf"], str) and e["gguf"] == "nemotron_h" and e.get("gguf_also") == ["nemotron_h_moe"],
              "build() writes optional gguf_also beside the string gguf")
        check("gguf_also" not in built["LlamaForCausalLM"], "build() omits gguf_also when the class has none")
    finally:
        shutil.rmtree(t, ignore_errors=True)

    # the committed registry: every entry keeps a string gguf, gguf_also is a list of names, both nemotron archs
    with open(os.path.join(ROOT, "registry", "architectures.json")) as f:
        registry = json.load(f)
    archs = registry["architectures"]
    check(all(isinstance(v.get("gguf"), str) for v in archs.values()),
          "committed registry: every architecture's gguf is still a string")
    check(all(isinstance(v["gguf_also"], list) and v["gguf_also"]
              and all(isinstance(x, str) for x in v["gguf_also"]) for v in archs.values() if "gguf_also" in v),
          "committed registry: gguf_also is a non-empty list of strings wherever present")
    nm = archs.get("NemotronHForCausalLM", {})
    check(nm.get("gguf") == "nemotron_h" and nm.get("gguf_also") == ["nemotron_h_moe"],
          "committed registry: NemotronHForCausalLM -> nemotron_h, gguf_also [nemotron_h_moe]")
    nb = archs.get("NomicBertModel", {})
    check(nb.get("gguf") == "bert" and nb.get("gguf_also") == ["nomic-bert", "nomic-bert-moe"],
          "committed registry: NomicBertModel -> bert (string), gguf_also both ternary branches")
    for cls in ("GraniteMoeHybridForCausalLM", "BambaForCausalLM"):
        ge = archs.get(cls, {})
        check(ge.get("gguf") == "granitehybrid" and ge.get("gguf_also") == ["granite", "granitemoe"],
              f"committed registry: {cls} -> granitehybrid, gguf_also [granite, granitemoe] (local var)")
    hrx = set(registry["gguf_architectures"]["hrx"])
    check({"nemotron_h", "nemotron_h_moe"} <= hrx,
          "both nemotron_h and nemotron_h_moe are in gguf_architectures.hrx")

    # consumer 1: tools/census_watch.py parses the registry and still resolves a model_type to the class
    import census_watch  # noqa: E402
    cw_archs, _ = census_watch.load_registry()
    check(cw_archs.get("NemotronHForCausalLM", {}).get("gguf") == "nemotron_h",
          "census_watch.load_registry() parses the entry with gguf_also present")
    fam = census_watch.model_type_family({"config": {"model_type": "nemotron_h"}}, cw_archs)
    check(bool(fam) and cw_archs[fam].get("gguf") == "nemotron_h",
          f"census_watch.model_type_family resolves nemotron_h to a nemotron_h class: {fam}")

    # consumer 2: CMake's string(JSON) over the file CMakeLists.txt compiles hrx_archs.h from (gguf_architectures.hrx)
    cmake = shutil.which("cmake")
    if cmake:
        with tempfile.TemporaryDirectory() as d:
            script = os.path.join(d, "read.cmake")
            write(script, f'''file(READ "{os.path.join(ROOT, "registry", "architectures.json")}" _r)
string(JSON _n LENGTH "${{_r}}" gguf_architectures hrx)
string(JSON _g GET "${{_r}}" architectures NemotronHForCausalLM gguf)
string(JSON _a GET "${{_r}}" architectures NemotronHForCausalLM gguf_also 0)
message("n=${{_n}} g=${{_g}} a=${{_a}}")
''')
            p = subprocess.run([cmake, "-P", script], capture_output=True, text=True)
            out = p.stdout + p.stderr  # cmake message() prints on stderr
            check(p.returncode == 0 and f"n={len(hrx)} g=nemotron_h a=nemotron_h_moe" in out,
                  "CMake string(JSON) parses gguf_architectures.hrx and the entry's string gguf + gguf_also "
                  f"(rc {p.returncode}): {out.strip()[-120:]}")
    else:
        print("skip cmake string(JSON) arm: cmake not on PATH")

    if bad:
        print(f"registry_gguf_also_test: {len(bad)} FAIL")
        return 1
    print("registry_gguf_also_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
