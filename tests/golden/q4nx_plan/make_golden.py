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
"""Regenerates plan.tsv and blob.tsv: the converter's own plan for whole models, and its blob shapes.

engine#3848 item 3, step 3b. `npu/q4nx_plan.cpp` decides what a container holds and how big each tensor
is, and the only oracle worth gating on is `tools/gguf_to_q4nx.py` itself: `planned()` for the tensor
list, `blob_shape()`/`blob_bytes()` for what each tensor records. A planner that is off by one in the
tile grid writes a container of the right length with the wrong rows -- it loads only as a shape error
on device, or not at all.

Shapes are written in the GGUF's own order (ne0 first). That is also what gguf-py hands back, measured
on Qwen3-0.6B's header, so nothing here is reversed; the RECORDED shape is (tile_rows, tile_cols, chunk)
with the rows counted from ne1, which is exactly why it is pinned instead of derived.

    python3 tests/golden/q4nx_plan/make_golden.py     # rewrites plan.tsv and blob.tsv here
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TILE, Q8 = 5120, 8704

# Qwen3-0.6B geometry: 1024 wide, 16 heads of 128, 3072 feed-forward. The names are the GGUF's own.
E, Q_OUT, KV_OUT, FF, VOCAB, HEAD_DIM = 1024, 2048, 1024, 3072, 151936, 128


class T:
    """The three attributes `planned()`/`blob_shape()` touch."""

    def __init__(self, name, shape):
        self.name = name
        self.shape = shape
        self.tensor_type = None


class R:
    def __init__(self, tensors):
        self.tensors = tensors


def dense_layers(n_layers, prefix="blk"):
    out = []
    for i in range(n_layers):
        out += [
            T(f"{prefix}.{i}.attn_norm.weight", (E,)),
            T(f"{prefix}.{i}.attn_q.weight", (E, Q_OUT)),
            T(f"{prefix}.{i}.attn_k.weight", (E, KV_OUT)),
            T(f"{prefix}.{i}.attn_v.weight", (E, KV_OUT)),
            T(f"{prefix}.{i}.attn_output.weight", (Q_OUT, E)),
            T(f"{prefix}.{i}.attn_q_norm.weight", (HEAD_DIM,)),
            T(f"{prefix}.{i}.attn_k_norm.weight", (HEAD_DIM,)),
            T(f"{prefix}.{i}.ffn_norm.weight", (E,)),
            T(f"{prefix}.{i}.ffn_gate.weight", (E, FF)),
            T(f"{prefix}.{i}.ffn_up.weight", (E, FF)),
            T(f"{prefix}.{i}.ffn_down.weight", (FF, E)),
        ]
    return out


def moe_layers(n_layers, experts=128, ff_exp=768):
    out = []
    for i in range(n_layers):
        out += [
            T(f"blk.{i}.attn_norm.weight", (E,)),
            T(f"blk.{i}.attn_q.weight", (E, Q_OUT)),
            T(f"blk.{i}.attn_output.weight", (Q_OUT, E)),
            T(f"blk.{i}.ffn_norm.weight", (E,)),
            # the router: bf16, it runs on the host and its top-k must be the GGUF's own
            T(f"blk.{i}.ffn_gate_inp.weight", (E, experts)),
            T(f"blk.{i}.ffn_gate_inp_shexp.weight", (E, 1)),
            # routed expert stacks: ne0 x ne1 x experts
            T(f"blk.{i}.ffn_gate_exps.weight", (E, ff_exp, experts)),
            T(f"blk.{i}.ffn_up_exps.weight", (E, ff_exp, experts)),
            T(f"blk.{i}.ffn_down_exps.weight", (ff_exp, E, experts)),
            # the shared expert
            T(f"blk.{i}.ffn_gate_shexp.weight", (E, ff_exp)),
            T(f"blk.{i}.ffn_up_shexp.weight", (E, ff_exp)),
            T(f"blk.{i}.ffn_down_shexp.weight", (ff_exp, E)),
        ]
    return out


def models():
    """(model name, tensors, the expected plan, or None when the plan must be refused)."""
    out = []

    tied = [T("token_embd.weight", (E, VOCAB)), T("output_norm.weight", (E,))] + dense_layers(2)
    out.append(("tied", tied))                     # no output.weight -> lm_head is the embedding, tiled

    untied = tied + [T("output.weight", (E, VOCAB))]
    out.append(("untied", untied))

    moe = [T("token_embd.weight", (E, VOCAB)), T("output_norm.weight", (E,))] + moe_layers(2)
    moe += [T("output.weight", (E, VOCAB))]
    out.append(("moe", moe))

    # A dense 3-D weight: a conv kernel the container has no way to record.
    out.append(("dense3d", [T("token_embd.weight", (E, VOCAB)),
                           T("blk.0.attn_q.weight", (E, Q_OUT, 8))]))

    # A tensor with no Q4NX spelling: the name is refused before any kind is decided.
    out.append(("badname", [T("token_embd.weight", (E, VOCAB)),
                            T("blk.0.ssm_a.weight", (E, E))]))

    # A 1-D output_norm is bf16 even though its part is not in any table: len(shape) == 1 wins.
    return out


BLOBS = [
    # (name, dims, kind, chunk) -- every kind, and the two chunks a repack can write
    ("token_embd.weight", (E, VOCAB), "bf16", TILE),
    ("output_norm.weight", (E,), "bf16", TILE),
    ("blk.0.attn_q.weight", (E, Q_OUT), "tiles", TILE),
    ("blk.0.ffn_down.weight", (FF, E), "tiles", TILE),
    ("blk.0.attn_q.weight", (E, Q_OUT), "tiles", Q8),
    ("blk.0.ffn_gate_exps.weight", (E, 768, 128), "expert-tiles", TILE),
    ("blk.0.ffn_gate_exps.weight", (E, 768, 128), "expert-tiles", Q8),
    ("blk.0.ffn_gate_inp.weight", (E, 128), "bf16", TILE),
    # not a whole number of tiles, both ways: a column count and a row count
    ("blk.0.attn_k.weight", (1000, KV_OUT), "tiles", TILE),
    ("blk.0.attn_k.weight", (E, 1000), "tiles", TILE),
    ("blk.0.ffn_gate_exps.weight", (E, 768, 129), "expert-tiles", TILE),
]


def main():
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
    import gguf_to_q4nx

    plan_rows = []
    for name, tensors in models():
        plan_rows.append(("M", name))
        for t in tensors:
            plan_rows.append(("I", t.name, ",".join(str(d) for d in t.shape)))
        try:
            entries = gguf_to_q4nx.planned(R(tensors))
        except SystemExit as e:
            plan_rows.append(("E", str(e)))
            continue
        for q4nx_name, t, kind in entries:
            plan_rows.append(("O", q4nx_name, t.name, kind))

    with open(os.path.join(HERE, "plan.tsv"), "w") as f:
        f.write("# engine#3848 item 3, step 3b: tools/gguf_to_q4nx.py planned() on whole models.\n")
        f.write("# M model | I gguf name, dims (ne0,ne1[,ne2]) | O q4nx name, gguf name, kind | E refusal\n")
        for row in plan_rows:
            f.write("\t".join(row) + "\n")

    blob_rows = []
    for name, dims, kind, chunk in BLOBS:
        t = T(name, dims)
        try:
            shape = gguf_to_q4nx.blob_shape(t, kind, chunk)
            nbytes = gguf_to_q4nx.blob_bytes(t, kind, chunk)
            result = [",".join(str(int(d)) for d in shape), str(int(nbytes))]
        except SystemExit as e:
            result = ["!" + str(e), "!"]
        blob_rows.append([name, ",".join(str(d) for d in dims), kind, str(chunk)] + result)

    with open(os.path.join(HERE, "blob.tsv"), "w") as f:
        f.write("# engine#3848 item 3, step 3b: tools/gguf_to_q4nx.py blob_shape()/blob_bytes().\n")
        f.write("# gguf name\tdims\tkind\tchunk\trecorded shape or !refusal\tbytes or !\n")
        for row in blob_rows:
            f.write("\t".join(row) + "\n")

    print(f"wrote plan.tsv ({len(plan_rows)} rows) and blob.tsv ({len(blob_rows)} rows)")


if __name__ == "__main__":
    main()
