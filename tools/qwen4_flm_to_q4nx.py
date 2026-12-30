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
"""Adapt a local FastFlowLM Qwen4 NPU2 text trunk and its Q8_0 GGUF sidecar.

    python3 tools/qwen4_flm_to_q4nx.py SOURCE_DIR PLE_FILE NEW_DIR

SOURCE_DIR contains model.q4nx, config.json and optionally tokenizer files. The
adapter streams payloads and requires enough free space for a second complete
pack. No network or model code is used. Vision and MTP are outside this tool.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import struct

import numpy as np

if __package__:
    from .qwen4exp_to_q4nx import Gguf, bf16_bits
else:
    from qwen4exp_to_q4nx import Gguf, bf16_bits


HC_FIELDS = {
    "norm": "hc_norm", "up": "input_mix_weight_up", "down": "input_mix_weight_down",
    "inject": "block_inject_weight",
}
INDEX_FIELDS = {
    "q_proj": "index_q_proj", "k_proj": "index_k_proj",
    "q_norm": "q_layernorm", "k_norm": "k_layernorm",
}
TABLE = "model.per_layer_token_embd.weight"


def mapped_name(name):
    if name.startswith("model.hc_head."):
        return "hyper_connection_mixer." + HC_FIELDS[name.split(".")[2]] + ".weight"
    if not name.startswith("model.layer."):
        return name
    _, _, layer, suffix = name.split(".", 3)
    family, _, part = suffix.partition(".")
    if family in ("hc_attn", "hc_ffn"):
        family = "attn" if family == "hc_attn" else "mlp"
        suffix = family + "_hyper_connection." + HC_FIELDS[part.removesuffix(".weight")] + ".weight"
    if suffix.startswith("self_attn.indexer."):
        suffix = "self_attn.indexer." + INDEX_FIELDS[suffix.split(".")[2]] + ".weight"
    return f"model.layers.{layer}.{suffix}"


def read_header(stream):
    n = struct.unpack("<Q", stream.read(8))[0]
    if not 0 < n <= 16 * 1024 * 1024:
        raise ValueError("unexpected Q4NX header size")
    return json.loads(stream.read(n))


def layout(source, model_size, config, ple, ple_size):
    """Compute the output layout without reading the two large payloads."""
    header = read_header(source)
    base = source.tell()
    meta = header.pop("__metadata__")
    if meta["architecture"] != "qwen4exp" or config["model_type"] != "qwen4_moe":
        raise ValueError("expected a Qwen4 NPU2 text pack")
    cfg = dict(config["text_config"])
    layer = int(meta["ple.layers"])
    if not 0 <= layer < cfg["num_hidden_layers"] or f"model.layer.{layer}.ple.key_proj.weight" not in header:
        raise ValueError("PLE layer does not match the stored weights")
    dims, tt, offset = ple.tensors["per_layer_token_embd.weight"]
    ple_start = ple.base + offset
    rows = int(meta["ple.table_rows"])
    if (tt != 8 or dims != (128, rows) or meta["ple.table_type"] != "Q8_0"
            or int(meta["ple.table_offset"]) != ple_start or int(meta["ple.table_row_bytes"]) != 136
            or ple_start + rows * 136 != ple_size or int(meta["ple.table_file_size"]) != ple_size):
        raise ValueError("incompatible or truncated PLE sidecar")
    cfg.update(model_type="qwen4_moe", architectures=config["architectures"],
               intermediate_size=cfg["moe_intermediate_size"], n_expert=cfg["num_experts"],
               top_k=cfg["num_experts_per_tok"], attn_output_gate=1, ple_layer_ids=[layer],
               ple_eos_token_id=int(meta["ple.eos_token_id"]), rope_theta=cfg["rope_parameters"]["rope_theta"],
               q4nx_weight_layout="rm", mtp_num_hidden_layers=0)
    cfg.pop("mtp", None)
    mapped, patches = {}, []
    end = 0
    for name, desc in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
        a, b = desc["data_offsets"]
        dtype, shape = desc["dtype"], desc["shape"]
        width = {"F32": 4, "BF16": 2, "I8": 1, "I64": 8}[dtype]
        if not end <= a < b <= model_size - base or min(shape) <= 0 or math.prod(shape) * width != b - a:
            raise ValueError(f"{name}: incompatible tensor extent")
        end = b
        dst = mapped_name(name)
        if dst in mapped or dst == TABLE:
            raise ValueError(f"duplicate output tensor {dst}")
        mapped[dst] = dict(desc)
        # The host's regular attention norm reader expects BF16. HC and QSA accept F32.
        if name.endswith((".self_attn.q_norm.weight", ".self_attn.k_norm.weight")):
            if dtype != "F32" or shape != [cfg["head_dim"]] or b - a > 65536:
                raise ValueError(f"{name}: unexpected norm")
            source.seek(base + a)
            norm = np.frombuffer(source.read(b - a), "<f4")
            raw = bf16_bits(norm).astype("<u2").tobytes()
            patches.append((a, raw.ljust(b - a, bytes(1))))
            mapped[dst].update(dtype="BF16", data_offsets=[a, a + len(raw)])
        if name.endswith(".ple.conv1d.weight"):
            # NPU2 stores [kernel, channels]. ple_step reads a contiguous kernel per channel.
            if (dtype != "F32" or shape != [cfg["ple_conv_kernel_size"], cfg["hc_count"] * cfg["hidden_size"]]
                    or b - a > 16 * 1024 * 1024):
                raise ValueError(f"{name}: unexpected PLE convolution")
            source.seek(base + a)
            conv = np.frombuffer(source.read(b - a), "<f4").reshape(shape)
            patches.append((a, conv.T.tobytes()))
            mapped[dst]["shape"] = shape[::-1]
        if name.startswith("model.ple."):
            key = name.removeprefix("model.ple.")
            if key not in ("layer_multipliers", "head_offsets", "head_vocab_sizes") or dtype != "I64" or b - a > 512:
                raise ValueError(f"{name}: unexpected PLE constants")
            source.seek(base + a)
            cfg["ple_" + key] = [v for v, in struct.iter_unpack("<q", source.read(b - a))]
    if f"model.layers.{layer}.ple.conv1d.weight" not in mapped:
        raise ValueError("missing PLE convolution")
    offsets, sizes = cfg["ple_head_offsets"], cfg["ple_head_vocab_sizes"]
    if (len(offsets) != len(sizes) or len(offsets) != (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
            or len(cfg["ple_layer_multipliers"]) != cfg["ngram_size"]
            or any(o < 0 or n <= 0 or o + n > rows for o, n in zip(offsets, sizes))):
        raise ValueError("invalid PLE constants")
    if end != model_size - base:
        raise ValueError("unexpected Q4NX body length")
    start = (end + 63) // 64 * 64
    mapped[TABLE] = {"dtype": "I8", "shape": [rows * 136], "data_offsets": [start, start + rows * 136]}
    mapped["__metadata__"] = {"architecture": "qwen4exp", "converter": "qwen4_flm_to_q4nx.py"}
    return mapped, cfg, patches, base, ple_start


def copy_bytes(src, out, left):
    if left < 0:
        raise ValueError("overlapping Q4NX edits")
    while left:
        block = src.read(min(8 * 1024 * 1024, left))
        if not block:
            raise ValueError("short read while copying model")
        out.write(block)
        left -= len(block)


def convert(directory, sidecar, out):
    model = directory / "model.q4nx"
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    ple = Gguf(sidecar)
    size = model.stat().st_size
    with model.open("rb") as source, sidecar.open("rb") as table:
        header, cfg, patches, base, pos = layout(source, size, config, ple, sidecar.stat().st_size)
        blob = json.dumps(header, separators=(",", ":")).encode()
        blob += b" " * (-len(blob) % 64)
        start, end = header[TABLE]["data_offsets"]
        out.mkdir()
        if shutil.disk_usage(out).free < 8 + len(blob) + end:
            raise ValueError("not enough space for the complete Q4NX output")
        tmp = out / "model.q4nx.tmp"
        with tmp.open("xb") as target:
            target.write(struct.pack("<Q", len(blob)))
            target.write(blob)
            source.seek(base)
            for off, replacement in patches:
                copy_bytes(source, target, base + off - source.tell())
                target.write(replacement)
                source.seek(len(replacement), 1)
            copy_bytes(source, target, size - source.tell())
            target.write(bytes(start - (size - base)))
            table.seek(pos)
            copy_bytes(table, target, end - start)
            if target.tell() != len(blob) + 8 + end:
                raise ValueError("output extent mismatch")
        (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            if (directory / name).is_file():
                shutil.copyfile(directory / name, out / name)
        tmp.rename(out / "model.q4nx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("sidecar", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    convert(args.source, args.sidecar, args.out)
