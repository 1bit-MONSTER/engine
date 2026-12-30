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
"""Regenerates names.tsv: the converter's own GGUF -> Q4NX name answers.

engine#3848 item 3, step 3a. `npu/q4nx_names.cpp` is a port of `tools/gguf_to_q4nx.py`'s
`hf_name()`, and the only oracle worth gating on is that function -- so this script calls it for
every case and writes down what it said, refusals included. A C++ map that "looks right" and
disagrees on one name repacks a tensor under the wrong name, which loads.

The case list is deliberately wider than a Qwen3 file: every LAYER/TOP/MOE key, four layer indices,
two suffixes, and the names that must be REFUSED (an ssm_a with no suffix, a part that is not in the
table, a name that is not a block tensor, an empty name, a suffix-only name, an extra dot).

    python3 tests/golden/q4nx_names/make_golden.py     # rewrites names.tsv next to this file
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

LAYER = [
    "attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm", "attn_q", "attn_k", "attn_v",
    "attn_output", "ffn_gate", "ffn_up", "ffn_down",
    "ffn_gate_inp", "ffn_gate_inp_shexp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
    "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
    # qwen4exp (2026-12-29): HC mixers, merged GDN families, QSA indexer, PLE, the MTP block's
    # nextn.* parts. `ssm_a` and `ssm_dt` are NOT here: their base carries a dot (two parts) and
    # the converter refuses them (see REFUSED below).
    "hc_attn_norm", "hc_attn_up", "hc_attn_down_inject",
    "hc_ffn_norm", "hc_ffn_up", "hc_ffn_down_inject",
    "attn_qkv_gate", "ssm_conv1d", "ssm_out", "ssm_beta_alpha", "ssm_norm",
    "indexer.q_proj", "indexer.k_proj", "indexer.q_norm", "indexer.k_norm",
    "ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d",
    "nextn.eh_proj", "nextn.enorm", "nextn.hnorm",
    "nextn.hc_head_norm", "nextn.hc_head_down", "nextn.hc_head_up",
]
TOP = ["token_embd", "output_norm", "output", "output_hc_norm", "output_hc_down", "output_hc_up",
       "per_layer_token_embd"]
LAYERS = [0, 1, 12, 27]
SUFFIXES = ["weight", "bias"]

# Names the converter must refuse, each for a different reason, and each a shape that has been seen in
# a real file or is one typo away from one.
REFUSED = [
    "blk.0.ssm_a.weight",        # base `blk.0.ssm_a` is two parts -> unnamed (llama.cpp's ssm_a has no suffix)
    "blk.0.ssm_dt.bias",         # base `blk.0.ssm_dt` is two parts -> unnamed, as in the converter
    "blk.0.ssm_a",               # the no-suffix quirk: base "blk.0" is two parts, so this is UNNAMED
    "blk.0.unk.weight",          # a part that is not in the table
    "blk.0.attn_q.weight.extra",  # the LAST dot is the suffix, so the part is "attn_q.weight"
    "blk.0.attn_q",              # suffix "attn_q", base "blk.0" -> two parts
    "blk.0",                     # base "blk": not a block name, not a top-level name
    "blk.",                      # base "", suffix "blk"
    "mystery.weight",            # not a block name, not a top-level name
    "token_embd",                # no dot: base "" (this is the quirk, and it is refused)
    "output_norm",               # same
    "",                          # empty name
    ".weight",                   # base ""
    "blk..weight",               # base "blk.": two parts, the second empty
    "blk.0..weight",             # part "" is not in the table
]


def main():
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
    import gguf_to_q4nx

    names = []
    for part in LAYER:
        for i in LAYERS:
            for suffix in SUFFIXES:
                names.append(f"blk.{i}.{part}.{suffix}")
    for base in TOP:
        for suffix in SUFFIXES:
            names.append(f"{base}.{suffix}")
    names += REFUSED
    # Two shapes the map accepts even though they are not models: the map names tensors, the loader
    # refuses a layer that is not a number.
    names += ["blk..attn_q.weight", "blk.x.attn_q.weight", "blk.0.attn_q."]

    rows = []
    for name in names:
        try:
            rows.append((name, gguf_to_q4nx.hf_name(name)))
        except SystemExit as e:
            rows.append((name, "!" + str(e)))

    out = os.path.join(HERE, "names.tsv")
    with open(out, "w") as f:
        f.write("# gguf name\tQ4NX name, or `!` + the converter's refusal message\n")
        f.write("# made by tests/golden/q4nx_names/make_golden.py from tools/gguf_to_q4nx.py hf_name()\n")
        for name, result in rows:
            f.write(f"{name}\t{result}\n")
    print(f"wrote {out}: {len(rows)} rows, {sum(1 for _, r in rows if r.startswith('!'))} refusals")


if __name__ == "__main__":
    main()
