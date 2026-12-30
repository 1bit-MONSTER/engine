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
"""Qwen4 split GGUF to Q4NX smoke test. Requires NumPy and gguf."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import gguf
import numpy as np

TOOL = Path(__file__).resolve().parents[1] / "tools" / "qwen4exp_to_q4nx.py"
Q = gguf.GGMLQuantizationType


def write_shard(path, number):
    writer = gguf.GGUFWriter(path, "qwen4exp")
    writer.add_uint16("split.no", number)
    writer.add_uint16("split.count", 2)
    writer.add_int32("split.tensors.count", 7)
    rng = np.random.default_rng(8)

    def q8(name, shape):
        w = rng.normal(size=shape).astype(np.float32)
        writer.add_tensor(name, gguf.quants.quantize(w, Q.Q8_0), raw_dtype=Q.Q8_0)

    if number == 0:
        for key, val in {"block_count": 2, "nextn_predict_layers": 1, "embedding_length": 256,
                         "ssm.state_size": 32, "ssm.inner_size": 64, "ssm.group_count": 1,
                         "hyper_connection.count": 4, "hyper_connection.low_rank": 4, "attention.key_length": 32}.items():
            writer.add_uint32("qwen4exp." + key, val)
        writer.add_float32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
        writer.add_float32("qwen4exp.rope.freq_base", 10000)
        writer.add_array("qwen4exp.ple.head_offsets", [0])
        writer.add_array("qwen4exp.ple.head_vocab_sizes", [64])
        q8("token_embd.weight", (32, 256))
        q8("blk.0.ffn_up_exps.weight", (2, 32, 256))
        q8("blk.0.hc_ffn_down_inject.weight", (8, 256))
        q8("blk.0.ssm_beta_alpha.weight", (4, 256))
        q8("blk.0.attn_qkv_gate.weight", (192, 256))
        q8("blk.1.nextn.eh_proj.weight", (32, 256))
    else:
        q8("per_layer_token_embd.weight", (64, 128))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main():
    with tempfile.TemporaryDirectory() as root:
        first, last = [Path(root) / f"model-{i:05d}-of-00002.gguf" for i in (1, 2)]
        out = Path(root) / "out"

        def run(command):
            return subprocess.run([sys.executable, TOOL, command, first, out],
                                  text=True, capture_output=True)

        write_shard(first, 0)
        missing = run("pack")
        assert missing.returncode and "missing PLE shard" in missing.stderr and not out.exists()
        write_shard(last, 1)
        for cmd in ("pack", "verify"):
            result = run(cmd)
            assert result.returncode == 0, (result.stdout, result.stderr)
        assert json.loads((out / "config.json").read_text())["num_hidden_layers"] == 1
        with (out / "model.q4nx").open("r+b") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            assert header["model.per_layer_token_embd.weight"]["shape"] == [64 * 136]
            assert header["model.layers.0.mlp.experts.up_proj.weight"]["shape"] == [2, 1, 5120]
            assert header["model.layers.0.mlp_hyper_connection.block_inject_weight.weight"]["shape"] == [1024]
            assert not any(k.startswith("model.layers.1.") for k in header)
            f.seek(-1, 2)
            bad = f.read(1)[0] ^ 1
            f.seek(-1, 2)
            f.write(bytes([bad]))
        corrupt = run("verify")
        assert corrupt.returncode == 1 and "BAD model.per_layer_token_embd.weight" in corrupt.stdout
        print("PASS Qwen4 split pack, verify, missing shard, PLE corruption")


if __name__ == "__main__":
    main()
