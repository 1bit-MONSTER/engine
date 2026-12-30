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
"""Offline CPU reference for the Qwen4 BF16 safetensors snapshot.

python3 tools/qwen4_hf_reference.py SNAPSHOT NEW_OUTPUT --tokens 1,2,3,4 --steps 64

Requires a local Transformers installation with Qwen4MoeForCausalLM, torch,
safetensors with mmap support and NumPy. No tokenizer, custom model code, remote
downloads or snapshot-wide dtype conversion. Only the text trunk is evaluated.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open
import transformers
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig


class ShardedEmbedding(torch.nn.Module):
    """Read requested PLE rows as if the numbered shards were concatenated on axis 0."""
    def __init__(self, shards, shape):
        super().__init__()
        if not shards or any(t.shape != shards[0].shape or t.dtype != torch.bfloat16 for t in shards):
            raise ValueError("expected equal BF16 PLE shards")
        rows, width = shards[0].shape
        if rows == 0 or (rows * len(shards), width) != tuple(shape):
            raise ValueError("PLE shard dimensions disagree with config")
        self.shards = shards
        # Transformers queries ngram_embedding.weight.device before the lookup.
        self.weight = shards[0]

    def forward(self, ids):
        rows, width = self.weight.shape
        values = []
        for i in ids.flatten().tolist():
            if not 0 <= i < len(self.shards) * rows:
                raise IndexError(f"PLE row {i} is out of range")
            shard, row = divmod(i, rows)
            values.append(self.shards[shard][row])
        return torch.stack(values).view(*ids.shape, width)


def load_text(snapshot, files):
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    cfg = Qwen4MoeTextConfig.from_dict(config["text_config"])
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(cfg)

    index = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    opened = {}

    def tensor(name):
        key = name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name
        file = index[key]
        if Path(file).name != file or not file.endswith(".safetensors"):
            raise ValueError("expected local safetensors basenames")
        if file not in opened:
            opened[file] = files.enter_context(safe_open(snapshot / file, framework="pt", device="cpu", backend="mmap"))
        return opened[file].get_tensor(key)

    for name, param in list(model.named_parameters()):
        prefix, _, attr = name.rpartition(".")
        if name.endswith(".ngram_embedding.weight"):
            shards = [tensor(f"{prefix}.shard_{i}.weight") for i in range(cfg.split_ngram_parts)]
            parent, _, leaf = prefix.rpartition(".")
            setattr(model.get_submodule(parent), leaf, ShardedEmbedding(shards, param.shape))
            continue
        value = tensor(name)
        if value.shape != param.shape or value.dtype != torch.bfloat16:
            raise ValueError(f"{name}: expected BF16 {tuple(param.shape)}")
        setattr(model.get_submodule(prefix), attr, torch.nn.Parameter(value, requires_grad=False))

    # Rotary frequencies are derived from config. Persistent PLE hash constants
    # must come from the checkpoint and retain every bit of their int64 values.
    model.model.rotary_emb = type(model.model.rotary_emb)(cfg)
    for name, buf in list(model.named_buffers()):
        if buf.device.type == "meta":
            prefix, _, attr = name.rpartition(".")
            value = tensor(name)
            if value.shape != buf.shape or value.dtype != torch.int64:
                raise ValueError(f"{name}: expected I64 {tuple(buf.shape)}")
            setattr(model.get_submodule(prefix), attr, value)
    return model.eval()


def bound_extra_memory():
    # Apply the limit after mapping the read-only weights. Limit only this CLI
    # process and never relax a lower limit imposed by the calling environment.
    if sys.platform.startswith("linux"):
        import resource
        status = Path("/proc/self/status").read_text().splitlines()
        kib = int(next(s for s in status if s.startswith("VmSize:")).split()[1])
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = kib * 1024 + 3 * 1024**3
        if soft == resource.RLIM_INFINITY or limit < soft:
            resource.setrlimit(resource.RLIMIT_AS, (limit, hard))


@torch.inference_mode()
def run(args):
    with ExitStack() as files:
        model = load_text(args.snapshot, files)
        bound_extra_memory()
        ids = torch.tensor([args.tokens], dtype=torch.int64)
        cache = None
        args.out.mkdir()
        metadata = {"tokens": args.tokens, "steps": args.steps, "dtype": "bfloat16",
                    "snapshot": args.snapshot.name, "torch": torch.__version__,
                    "transformers": transformers.__version__}
        (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        with (args.out / "tokens.jsonl").open("x", encoding="utf-8") as log:
            for i in range(args.steps):
                if sys.platform.startswith("linux"):
                    info = Path("/proc/meminfo").read_text().splitlines()
                    if int(next(s for s in info if s.startswith("MemAvailable:")).split()[1]) < 6 * 1024**2:
                        raise RuntimeError("less than 6 GiB available, stopping before next decode")
                result = model(input_ids=ids, use_cache=True, cache=cache)
                scores = result.logits[0].float()
                if not torch.isfinite(scores).all() or result.cache is None:
                    raise RuntimeError(f"invalid logits or missing cache at step {i}")
                if i == 0:
                    np.save(args.out / "prefix.npy", scores.numpy())
                top = scores.argmax(-1).tolist()
                record = json.dumps({"index": i, "top1": top, "argmax": top[-1]})
                print(record, file=log, flush=True)
                print(record, flush=True)
                cache = result.cache
                ids = torch.tensor([[top[-1]]], dtype=torch.int64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tokens", type=lambda s: [int(x) for x in s.split(",")], default="1,2,3,4")
    parser.add_argument("--steps", type=int, default=64, help="generated tokens including the last prefix prediction")
    options = parser.parse_args()
    if not 1 <= options.steps <= 4096 or not 1 <= len(options.tokens) <= 64:
        parser.error("provide 1 to 64 prefix tokens and 1 to 4096 steps")
    run(options)
