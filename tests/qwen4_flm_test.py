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
"""Bounded FastFlowLM text pack adapter fixture, including a separate Q8_0 table."""
import json
from pathlib import Path
import struct
import sys
import tempfile

import gguf
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import qwen4_flm_to_q4nx as adapter  # noqa: E402


def fixture(root):
    config = {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"],
              "text_config": {"num_hidden_layers": 2, "moe_intermediate_size": 32,
                              "num_experts": 2, "num_experts_per_tok": 1,
                              "head_dim": 2, "hidden_size": 4, "hc_count": 2,
                              "ple_conv_kernel_size": 2, "ple_layer_ids": [2],
                              "ngram_size": 2, "heads_per_ngram": 1,
                              "rope_parameters": {"rope_theta": 10000}}}
    (root / "config.json").write_text(json.dumps(config))
    path = root / "ple.gguf"
    table = gguf.quants.quantize(np.ones((4, 128), np.float32), gguf.GGMLQuantizationType.Q8_0)
    writer = gguf.GGUFWriter(path, "qwen4exp")
    writer.add_tensor("per_layer_token_embd.weight", table, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    hdr = {"__metadata__": {"architecture": "qwen4exp", "ple.layers": "1", "ple.table_type": "Q8_0",
                            "ple.table_rows": "4", "ple.table_row_bytes": "136", "ple.eos_token_id": "1",
                            "ple.table_offset": str(path.stat().st_size - table.nbytes),
                            "ple.table_file_size": str(path.stat().st_size)}}
    body = bytearray()

    def add(name, array):
        a = len(body)
        body.extend(array.tobytes())
        hdr[name] = {"dtype": "I64" if array.dtype == np.int64 else "F32",
                     "shape": list(array.shape), "data_offsets": [a, len(body)]}

    add("model.ple.head_offsets", np.array([0], "<i8"))
    add("model.ple.head_vocab_sizes", np.array([4], "<i8"))
    add("model.ple.layer_multipliers", np.array([2 ** 45 + 3, 43], "<i8"))
    conv = np.arange(16, dtype="<f4").reshape(2, 8)
    add("model.layer.1.ple.conv1d.weight", conv)
    add("model.layer.1.ple.key_proj.weight", conv)
    add("model.layer.0.hc_attn.inject.weight", conv)
    add("model.layer.0.self_attn.q_norm.weight", np.array([1, -2], "<f4"))
    add("model.layer.0.self_attn.indexer.k_norm.weight", conv[0])
    add("model.hc_head.norm.weight", conv[1])
    raw = json.dumps(hdr).encode()
    (root / "model.q4nx").write_bytes(struct.pack("<Q", len(raw)) + raw + body)
    return path, table, conv


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path, table, conv = fixture(root)
        out = root / "adapted"
        adapter.convert(root, path, out)
        cfg = json.loads((out / "config.json").read_text())
        assert cfg["ple_layer_ids"] == [1] and cfg["ple_layer_multipliers"] == [2 ** 45 + 3, 43]
        with (out / "model.q4nx").open("rb") as stream:
            hdr = adapter.read_header(stream)
            data = stream.read()

        def raw(name):
            a, b = hdr[name]["data_offsets"]
            return data[a:b]

        assert raw(adapter.TABLE) == table.tobytes()
        assert raw("model.layers.1.ple.conv1d.weight") == conv.T.tobytes()
        assert raw("model.layers.0.attn_hyper_connection.block_inject_weight.weight") == conv.tobytes()
        assert raw("model.layers.0.self_attn.indexer.k_layernorm.weight") == conv[0].tobytes()
        assert raw("hyper_connection_mixer.hc_norm.weight") == conv[1].tobytes()
        assert raw("model.layers.0.self_attn.q_norm.weight") == struct.pack("<HH", 0x3f80, 0xc000)
        truncated = root / "truncated.gguf"
        truncated.write_bytes(path.read_bytes()[:-1])
        try:
            adapter.convert(root, truncated, root / "bad")
        except ValueError as e:
            assert "truncated PLE" in str(e)
        else:
            raise AssertionError("truncated PLE accepted")
        print("PASS Qwen4 FastFlowLM conversion, names, norms, layout, sidecar validation")


if __name__ == "__main__":
    main()
