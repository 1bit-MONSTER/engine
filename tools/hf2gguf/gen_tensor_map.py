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

"""Emit the HF -> GGUF tensor-name table for the architectures the converter knows.

The table is not ours: it is the pinned llama.cpp fork's own `TensorNameMap`
(`third_party/llama.cpp/gguf-py/gguf/tensor_mapping.py`), read at build time and
written out as C++. Nothing here is loaded at run time (engine#3857: the
converter is built into `1bit`, and Python is a build dependency only).

  gen_tensor_map.py --gguf-py DIR --out FILE [--check]

`--check` renders the same text and compares it with FILE, so CI can prove the
committed/built header is the map the pinned fork carries.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

# The fork's converter permutes q_proj/k_proj into GGUF layout for these arches
# (conversion/llama.py:43 `undo_permute = True`, applied at :269). qwen3 goes
# through Qwen2Model (conversion/qwen.py:166 -> :110), which does not.
ARCHES = {
    # arch string (general.architecture) -> (HF architectures[0] it answers to, permute q/k)
    "bitnet": (("BitnetForCausalLM", "BitNetForCausalLM"), False),
    "llama": (("LlamaForCausalLM", "MistralForCausalLM"), True),
    "qwen3": (("Qwen3ForCausalLM",), False),
    # engine#3857 phase 2: the dense qwen2 family (Qwen2.5 and the Qwen2-derived cards). Same tensors as qwen3
    # without the per-head q/k norms, and qwen2 never permutes q/k (conversion/qwen.py:58 Qwen2Model, no
    # undo_permute), so it is a map entry and nothing else.
    # Qwen2Model is deliberately NOT accepted, as LlamaModel is not for llama: the inner text model ships without
    # lm_head, and llama.cpp would silently tie output to token_embd and answer garbage instead of refusing.
    "qwen2": (("Qwen2ForCausalLM",), False),
    # engine#3857 slice 15: Qwen3.5-MoE. The ConditionalGeneration wrapper carries a vision tower; it is dropped
    # by PREFIX and counted (app/hf2gguf.cpp: ArchTraits::drop_vision), so a multimodal checkpoint converts to its
    # text model instead of being refused -- the wrapper's text half is the same model, which is why the class is
    # accepted here at all (BACKLOG, hermes-3858: "multimodal checkpoints of both families do not convert even
    # though their text models do").
    "qwen35moe": (("Qwen3_5MoeForCausalLM", "Qwen3_5MoEForCausalLM",
                   "Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoEForConditionalGeneration"), False),
    # engine#3857 slice 14: gpt-oss. The table covers every name except the three stacked-expert ones,
    # which no table can name -- the converter splits those (traits.stack_split) before it asks the map.
    # NOT accepted yet: `GptOssForConditionalGeneration`. gpt-oss publishes text checkpoints and no wrapper whose
    # tower naming has been seen here, so accepting the class would claim a DROP the prefix list has no evidence for
    # (review of #4380: better "unsupported architecture" than "unrecognised tensor" a layer later).
    "gpt_oss": (("GptOssForCausalLM",), False),
    # engine#3857: OPT. No permute and no transpose (its projections are ordinary [out, in] Linears); the
    # traits_for("opt") row carries the LayerNorm key, the gpt2 pre-tokenizer and the no-rope fact, and the
    # writer drops the learned positions' two padding rows.
    "opt": (("OPTForCausalLM",), False),
    # engine#3857 step 2: gpt2. The map covers the bare `h.{bid}.…` spelling openai-community/gpt2 ships
    # (no `transformer.` prefix), and its Conv1D transposes / mask buffers / LayerNorm-vs-RMS keys are
    # layout and header facts, so they live in app/hf2gguf.cpp's traits_for() beside the row, not here.
    "gpt2": (("GPT2LMHeadModel",), False),
    # qwen3moe: qwen3's block layout with the routed experts added. No permute (Qwen3MoeModel derives from
    # Qwen2MoeModel, which has none), and per-expert tensors are stacked by the converter, not by this table.
    "qwen3moe": (("Qwen3MoeForCausalLM",), False),
    # engine#3857 slice 11: GLM-4.6 (`glm4_moe`). Plain GQA + MoE in Neox ordering, so no q/k permute, and
    # its experts are ordinary per-expert tensors the converter stacks like qwen3moe's. What it adds is the
    # NextN/MTP block written as layers `num_hidden_layers` and up -- those have no name in either table and
    # are dropped deliberately (app/hf2gguf.cpp: ArchTraits::drop_mtp).
    "glm4moe": (("Glm4MoeForCausalLM",), False),
    # engine#3857 slice 12: Deepseek V2/V3 (MLA). No q/k permute, and its routed experts are per-expert
    # tensors the converter stacks like qwen3moe's. What it adds: K and V arrive FUSED in `kv_b_proj` and
    # llama.cpp wants them apart with k transposed (app/hf2gguf.cpp: ArchTraits::split_kv_b), and the
    # NextN/MTP block past `num_hidden_layers` is dropped (drop_mtp).
    "deepseek2": (("DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM"), False),
    # engine#3857 slice 13: V3.2 is a SEPARATE GGUF architecture in the pin ("deepseek32", arch.module
    # DEEPSEEK32), not a variant name: it carries four DSA indexer tensors per block that deepseek2's table
    # does not name, plus the indexer's own head count / key length / top-k keys.
    "deepseek32": (("DeepseekV32ForCausalLM",), False),
}

# arch string -> the fork's MODEL_ARCH member name, where the two differ (the member is GLM4_MOE).
ENUM_NAME = {"glm4moe": "GLM4_MOE"}


def table_for(gguf, arch_name: str):
    # The dict key is the GGUF `general.architecture` string -- what llama.cpp reads. A few of the fork's
    # enum members spell the same arch with an underscore (GLM4_MOE), so the lookup name is separable.
    arch = getattr(gguf.MODEL_ARCH, ENUM_NAME.get(arch_name, arch_name).upper())
    tensors = gguf.MODEL_TENSORS[arch]
    pairs = []
    for tensor, keys in gguf.TensorNameMap.mappings_cfg.items():
        if tensor not in tensors:
            continue
        gguf_name = gguf.TENSOR_NAMES[tensor]
        for key in keys:
            pairs.append((key, gguf_name))
    block_cfg = dict(gguf.TensorNameMap.block_mappings_cfg)
    block_cfg.update(gguf.TensorNameMap.arch_block_mappings_cfg.get(arch, {}))
    for tensor, keys in block_cfg.items():
        if tensor not in tensors:
            continue
        gguf_name = gguf.TENSOR_NAMES[tensor].format(bid="{bid}")
        for key in keys:
            pairs.append((key.replace("{bid}", "{bid}"), gguf_name))
    # dedupe, keep order
    seen = set()
    uniq = []
    for hf, gguf_name in pairs:
        if (hf, gguf_name) in seen:
            continue
        seen.add((hf, gguf_name))
        uniq.append((hf, gguf_name))
    return uniq


def submodule_pin(gguf_py: str) -> str:
    """The llama.cpp commit this table was read from, for the refusal message.

    Best effort by design: a tarball build has no .git, and provenance must never be the reason a build
    stops. "unknown" is honest and still better than nothing.
    """
    import subprocess
    try:
        # dirname(gguf-py) IS the llama.cpp checkout; one level further up is the parent repo, whose HEAD is
        # not the pin (the first version of this walked up and printed the engine's own HEAD, which is worse
        # than useless in a message about the pinned table).
        sha = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(gguf_py)), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return sha.stdout.strip()[:8] if sha.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def render(gguf, pin: str = "unknown") -> str:
    out = ["// generated by tools/hf2gguf/gen_tensor_map.py from",
           "// third_party/llama.cpp/gguf-py/gguf/tensor_mapping.py -- do not edit.",
           # engine#3857 slice 12 review: a refusal that says "no GGUF name for X" is only actionable with
           # the provenance of the table that was searched. A map generated against a different llama.cpp
           # carries different rows, and the reviewer who reported the e_score_correction_bias arms red had
           # exactly that -- the row is in the pin's tensor_mapping.py:609 and absent from theirs, so the
           # suite went red for a build mismatch, not for a code defect. Both facts are constants here.
           f'static const char kHf2GgufMapPin[] = "{pin}";',
           ""]
    for arch, (hf_archs, permute) in sorted(ARCHES.items()):
        pairs = table_for(gguf, arch)
        out.append(f"static const Hf2GgufPair kMap_{arch}[] = {{")
        for hf, gguf_name in pairs:
            out.append(f'    {{"{hf}", "{gguf_name}"}},')
        out.append("};")
        out.append(f"static const Hf2GgufArch kArch_{arch} = {{")
        out.append(f'    "{arch}",')
        out.append("    {" + ", ".join(f'"{a}"' for a in hf_archs) + "},")
        out.append(f"    {len(pairs)}, kMap_{arch}, {'true' if permute else 'false'},")
        out.append("};")
        out.append("")
    out.append("static const Hf2GgufArch* const kHf2GgufArches[] = {")
    for arch in sorted(ARCHES):
        out.append(f"    &kArch_{arch},")
    out.append("};")
    out.append("static const size_t kHf2GgufArchCount = sizeof(kHf2GgufArches) / sizeof(kHf2GgufArches[0]);")
    out.append("")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-py", required=True, help="the pinned fork's gguf-py directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="compare with --out instead of writing it")
    args = ap.parse_args()

    gguf_py = Path(args.gguf_py)
    # Never fall back to an installed wheel: the map is the PINNED fork's, and a wheel old enough to lack
    # MODEL_ARCH.OPT used to surface as `AttributeError: OPT` deep in render() (engine#3857, backlog 12-11).
    # A missing checkout is a setup error, and it says which command fixes it.
    if not (gguf_py / "gguf" / "__init__.py").is_file():
        raise SystemExit(
            f"gen_tensor_map: {args.gguf_py} has no gguf/ package; the map is the pinned fork's schema and an "
            "installed wheel can be older, so point --gguf-py at third_party/llama.cpp/gguf-py "
            "(git submodule update --init --depth 1 third_party/llama.cpp)"
        )
    sys.path.insert(0, str(gguf_py))
    # gguf/metadata.py imports yaml at module level and nothing on this path calls it,
    # so a build machine without PyYAML is fine: hand it an empty module. `find_spec` checks availability
    # without an unused import.
    if importlib.util.find_spec("yaml") is None:
        import types
        sys.modules["yaml"] = types.ModuleType("yaml")
    import gguf  # noqa: E402

    imported = Path(gguf.__file__).resolve()
    if gguf_py.resolve() not in imported.parents:
        raise SystemExit(
            f"gen_tensor_map: imported gguf from {imported}, not {gguf_py}; the map must come from the pinned "
            "fork (unset PYTHONPATH or remove the installed gguf, or point --gguf-py at that checkout)"
        )

    text = render(gguf, pin=submodule_pin(args.gguf_py))
    if args.check:
        with open(args.out) as fh:
            have = fh.read()
        if have != text:
            print(f"gen_tensor_map: {args.out} is not the map the pinned fork carries", file=sys.stderr)
            return 1
        print(f"gen_tensor_map: {args.out} matches the pinned fork ({len(text)} B)")
        return 0
    with open(args.out, "w") as fh:
        fh.write(text)
    print(f"gen_tensor_map: wrote {args.out} ({len(text)} B, {len(ARCHES)} architectures)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
