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
"""Build an undrafted Loom card against a merged qwen35 GGUF using the installed Loom starter."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def plan(config):
    """Expose logical split shapes to the generator. Return the physical byte views to bind."""
    if config.get("arch") != "qwen35" or not config.get("recurrent_layers"):
        raise ValueError("expected a recurrent qwen35 model")
    gdn = config["gdn"]
    hidden = config["hidden"]
    heads = gdn["v_heads"]
    inner = gdn["inner"]
    dimensions = (hidden, heads, inner, gdn["k_heads"], gdn["head_k"], gdn["head_v"])
    if any(type(d) is not int or d <= 0 for d in dimensions):
        raise ValueError("invalid recurrent dimensions")
    qkv = 2 * gdn["k_heads"] * gdn["head_k"] + inner
    if inner != heads * gdn["head_v"]:
        raise ValueError("invalid recurrent geometry")
    tensors = dict(config["tensors"])
    views = {}
    for layer in config["recurrent_layers"]:
        if type(layer) is not int or not 0 <= layer < config["layers"]:
            raise ValueError("invalid recurrent layer")
        for fused, parts in (
            ("attn_qkv_gate", (("attn_qkv", qkv), ("attn_gate", inner))),
            ("ssm_beta_alpha", (("ssm_beta", heads), ("ssm_alpha", heads))),
        ):
            name = f"blk.{layer}.{fused}.weight"
            tensor = tensors.pop(name, None)
            # Some GGUF writers pad matrices to four dimensions.
            matrix = [hidden, sum(rows for _, rows in parts)]
            if not tensor or tensor["shape"] not in (matrix, matrix + [1, 1]):
                raise ValueError(f"missing or incorrect merged shape for {name}")
            fmt = tensor["type"]
            layout = {"q8_0": (32, 34), "q4_k": (256, 144), "q6_k": (256, 210)}.get(fmt)
            if fused == "ssm_beta_alpha" and fmt == "bf16":
                layout = (1, 2)
            if not layout or hidden % layout[0]:
                raise ValueError(f"unsupported format or row alignment for {name}: {fmt}")
            stride = hidden // layout[0] * layout[1]
            offset = 0
            spans = []
            for part, rows in parts:
                key = f"blk.{layer}.{part}.weight"
                if key in tensors:
                    raise ValueError(f"ambiguous split and merged tensor {key}")
                tensors[key] = {"type": fmt, "shape": [hidden, rows]}
                spans.append((key, offset, rows * stride))
                offset += rows * stride
            views[name] = spans
    return dict(config, tensors=tensors), views


def bind(program, views):
    """Bind each merged parameter once, before either use, even when alpha precedes beta."""
    by_key = {key: (name, start, size) for name, spans in views.items() for key, start, size in spans}
    pending = set(by_key)
    emitted = set()
    pattern = re.compile(r'^( +)(%\w+) = command\.parameter %weights, "([^"]+)" : view<(\d+)xi8>$', re.M)

    def replace(match):
        indent, var, key, length = match.groups()
        if key not in by_key:
            return match.group()
        name, start, size = by_key[key]
        if key not in pending or size != int(length):
            raise ValueError(f"unexpected parameter binding for {key}")
        pending.remove(key)
        merged = "%merged_" + name.replace(".", "_")
        total = sum(n for _, _, n in views[name])
        prefix = ""
        if name not in emitted:
            emitted.add(name)
            prefix = f'{indent}{merged} = command.parameter %weights, "{name}" : view<{total}xi8>\n'
        return prefix + f"{indent}{var} = view.subview {merged}[{start}] : view<{total}xi8> -> view<{size}xi8>"

    result = pattern.sub(replace, program)
    if pending:
        raise ValueError(f"starter did not emit expected bindings: {sorted(pending)[:3]}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starter", type=Path, required=True, help="trusted loom-port-llm/starter directory")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("use a new output directory")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp)
        card = work / "card"
        cfg = work / "cfg.json"
        subprocess.run([sys.executable, "-I", args.starter / "inspect_gguf.py",
                        args.gguf.resolve(strict=True), cfg], check=True)
        config, views = plan(json.loads(cfg.read_text()))
        cfg.write_text(json.dumps(config))
        # Keep floating activations for small matvecs. Weights stay in their original GGUF format.
        subprocess.run([sys.executable, args.starter / "build.py", cfg, card,
                        "--tokenizer", args.tokenizer.resolve(strict=True), "--model-id", args.model_id,
                        "--draft", "none"], env=dict(os.environ, ACT_Q8="0"), check=True)
        program = card / "program/llm.loom"
        program.write_text(bind(program.read_text(), views))
        card.rename(args.output)
    print(f"Bound {len(views)} merged parameters in {args.output}")


if __name__ == "__main__":
    main()
