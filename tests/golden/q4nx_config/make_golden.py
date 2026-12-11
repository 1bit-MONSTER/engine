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
"""Regenerates config.json from the metadata npu/q4nx_config.cpp is gated on.

engine#3848 item 3: the C++ repack has to produce the same config.json `tools/gguf_to_q4nx.py`
writes, and the only honest oracle for that is the converter itself -- so this script calls
`config()` and reproduces the two keys `pack()` adds around it, rather than restating the shape.

It does NOT read a .gguf: it builds the record the test builds, as a dict of the same fields, so
the golden and the C++ arm describe one model. The GGUF itself is written by the C++ test through
the gguf write API (a 2 KB binary in git would be a fixture nobody can read).

    python3 tests/golden/q4nx_config/make_golden.py   # rewrites config.json next to this file
"""
import json
import os
import sys


class Reader:
    """The two attributes `config()` touches: `fields` (with `.contents()`) and `tensors`."""

    class F:
        def __init__(self, v):
            self.v = v

        def contents(self):
            return self.v

    class T:
        def __init__(self, name):
            self.name = name

    def __init__(self, fields, tensors):
        self.fields = {k: Reader.F(v) for k, v in fields.items()}
        self.tensors = [Reader.T(t) for t in tensors]


# The metadata the C++ test writes, and the tensors it adds. Keep the two in step: token_embd is
# 16x8, so vocab_size is 8, and the absence of output.weight is what makes tie_word_embeddings true.
FIELDS = {
    "general.architecture": "qwen3",
    "qwen3.embedding_length": 16,
    "qwen3.block_count": 2,
    "qwen3.attention.head_count": 4,
    "qwen3.attention.head_count_kv": 2,
    "qwen3.attention.key_length": 4,
    "qwen3.context_length": 64,
    "qwen3.attention.layer_norm_rms_epsilon": 1e-06,
    "qwen3.rope.freq_base": 1000000.0,
    "qwen3.feed_forward_length": 32,
    "tokenizer.ggml.bos_token_id": 1,
    "tokenizer.ggml.eos_token_id": 2,
    "tokenizer.ggml.add_bos_token": True,
    "tokenizer.ggml.add_eos_token": False,
}
TENSORS = ["token_embd.weight", "blk.0.attn_q.weight", "blk.1.attn_q.weight"]
VOCAB = 8  # token_embd.weight's ne1


def main():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tools"))
    import gguf_to_q4nx

    cfg = gguf_to_q4nx.config(Reader(FIELDS, TENSORS), VOCAB)
    # The two keys pack() adds after config(): the source file's name and the device-side layout.
    cfg["q4nx_source"]["gguf"] = "tiny-qwen3.gguf"
    cfg["q4nx_weight_layout"] = "rm"
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    with open(out, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
