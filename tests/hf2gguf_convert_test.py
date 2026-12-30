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

"""tests/hf2gguf_convert_test.py — `1bit convert-hf` against a checkpoint written here.

engine#3857. The checkpoint is built in the test (no download, no torch): a two-layer qwen3
shape with F16 weights, tokenizer.json and config.json, then the GGUF the binary writes is
read back with the pinned fork's own gguf-py. That reader is the reference, so this row
checks the container, the metadata, the name map and the dtype rules rather than our own
idea of them. CPU only.

  hf2gguf_convert_test.py <path to 1bit>
"""

import glob
import json
import re
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "third_party", "llama.cpp", "gguf-py"))
try:
    import yaml  # noqa: F401  (gguf.metadata imports it at module level; nothing on this path uses it)
except ImportError:  # pragma: no cover
    import types
    sys.modules["yaml"] = types.ModuleType("yaml")   # same stub as tools/hf2gguf/gen_tensor_map.py
try:
    import gguf  # noqa: E402
except ImportError as e:  # pragma: no cover - the submodule is always there in CI
    print(f"SKIP hf2gguf_convert: no gguf-py ({e})")
    sys.exit(77)

H, L, HEADS, KV, HD, FFN, V, CTX = 8, 2, 4, 2, 2, 16, 12, 64

try:                                 # only for the Q4_1 cross-check against gguf-py's own dequantiser
    import numpy as np               # noqa: F401
except ImportError:                  # pragma: no cover - CI has no numpy; the check then skips
    np = None

failures = []


def check(ok, what, detail=""):
    if ok:
        print(f"ok   {what}")
    else:
        print(f"FAIL {what}{': ' + detail if detail else ''}")
        failures.append(what)


def same(got, want, what):
    check(got == want, what, f"got {got!r}, want {want!r}")


def f16(v):
    return struct.pack("<e", v)


def bf16(v):
    """f32 -> bf16 bytes, round to nearest even (ggml_fp32_to_bf16)."""
    u = struct.unpack("<I", struct.pack("<f", v))[0]
    u += 0x7FFF + ((u >> 16) & 1)
    return struct.pack("<H", (u >> 16) & 0xFFFF)


def value(name, index):
    """Small exact values, so a dtype change cannot hide behind rounding."""
    return float((index % 7) + 1) * (0.5 if "norm" in name else 1.0)


def write_safetensors(path, tensors):
    """tensors: list of (name, shape, dtype, bytes)"""
    header, blobs, offset = {}, [], 0
    for name, shape, dtype, data in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * ((8 - len(head) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for b in blobs:
            f.write(b)


def checkpoint(dirpath, arch="Qwen3ForCausalLM", extra=None, two_d_dtype="F16", experts=0, moe_ffn=None,
               with_tokenizer_config=True):
    tensors = []

    def add(name, shape, dtype="F16"):
        n = 1
        for d in shape:
            n *= d
        pack = f16 if dtype == "F16" else (bf16 if dtype == "BF16" else (lambda v: struct.pack("<f", v)))
        data = b"".join(pack(value(name, i)) for i in range(n))
        tensors.append((name, shape, dtype, data))

    add("model.embed_tokens.weight", [V, H], two_d_dtype)
    for b in range(L):
        p = f"model.layers.{b}."
        add(p + "input_layernorm.weight", [H])
        add(p + "post_attention_layernorm.weight", [H])
        add(p + "self_attn.q_proj.weight", [HEADS * HD, H], two_d_dtype)
        add(p + "self_attn.k_proj.weight", [KV * HD, H], two_d_dtype)
        add(p + "self_attn.v_proj.weight", [KV * HD, H], two_d_dtype)
        add(p + "self_attn.o_proj.weight", [H, HEADS * HD], two_d_dtype)
        if arch.startswith("Qwen2"):   # qwen2/qwen2.5 carry q/k/v attention biases; qwen3 and llama do not
            for proj, rows in (("q_proj", HEADS * HD), ("k_proj", KV * HD), ("v_proj", KV * HD)):
                add(p + f"self_attn.{proj}.bias", [rows])
        if arch == "BitNetForCausalLM":
            add(p + "self_attn.attn_sub_norm.weight", [H])
            add(p + "mlp.ffn_sub_norm.weight", [FFN])
        if arch.startswith("Qwen3"):   # qwen3 carries per-head q/k norms; llama does not
            add(p + "self_attn.q_norm.weight", [HD])
            add(p + "self_attn.k_norm.weight", [HD])
        if experts:   # a MoE layer: one router, then one tensor per expert (what GGUF stacks)
            add(p + "mlp.gate.weight", [experts, H], two_d_dtype)
            mff = moe_ffn or FFN
            for e in range(experts):
                ep = p + f"mlp.experts.{e}."
                add(ep + "gate_proj.weight", [mff, H], two_d_dtype)
                add(ep + "up_proj.weight", [mff, H], two_d_dtype)
                add(ep + "down_proj.weight", [H, mff], two_d_dtype)
        else:
            add(p + "mlp.gate_proj.weight", [FFN, H], two_d_dtype)
            add(p + "mlp.up_proj.weight", [FFN, H], two_d_dtype)
            add(p + "mlp.down_proj.weight", [H, FFN], two_d_dtype)
    add("model.norm.weight", [H])
    add("lm_head.weight", [V, H], two_d_dtype)
    if extra:
        add(*extra)
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    vocab = {f"t{i}": i for i in range(V - 3)}
    vocab.update({"<|endoftext|>": V - 3, "<|im_start|>": V - 2, "<|im_end|>": V - 1})
    with open(os.path.join(dirpath, "tokenizer.json"), "w") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab,
                             "merges": ["t0 t1", "t2 t3"]},
                   "added_tokens": [{"id": V - 3, "content": "<|endoftext|>", "special": True},
                                    {"id": V - 2, "content": "<|im_start|>", "special": False},
                                    {"id": V - 1, "content": "<|im_end|>", "special": False}]}, f)
    if with_tokenizer_config:
        with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
            json.dump({"bos_token": "<|endoftext|>", "eos_token": "<|im_end|>",
                       "add_bos_token": False, "chat_template": "{{ messages }}"}, f)
    config = {"architectures": [arch], "num_hidden_layers": L, "hidden_size": H,
              "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": HD,
              "intermediate_size": FFN, "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
              "max_position_embeddings": CTX, "vocab_size": V}
    if experts:
        config.update({"num_experts": experts, "num_experts_per_tok": 2, "moe_intermediate_size": moe_ffn or FFN})
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump(config, f)
    return tensors


# engine#3858 slice 1: a quantised checkpoint. The FP8 codes are written as bytes, so the
# expected decode does not depend on a float -> FP8 rounding this test did not implement.
FP8_CODES = [0x38, 0x3C, 0xB8, 0x40, 0x30, 0x01, 0x7E, 0x00]  # 1.0, 1.5, -1.0, 2.0, 0.5, 2^-9, 448, 0
FH, FL, FHEADS, FKV, FHD, FFFN, FV = 32, 1, 2, 2, 16, 64, 32


def fp8_e4m3(b):
    """The decode app/hf2gguf.cpp:fp8_e4m3_to_f32 implements (OCP E4M3, bias 7, no infinity)."""
    e, m = (b >> 3) & 0xF, b & 0x7
    if e == 0:
        v = 0.0 if m == 0 else (m / 8.0) * 2.0 ** -6
    elif e == 15 and m == 7:
        v = float("nan")
    else:
        v = (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return -v if b & 0x80 else v


def fp8_e5m2(b):
    """The decode app/hf2gguf.cpp:fp8_e5m2_to_f32 implements (OCP E5M2, bias 15, with inf and NaN)."""
    e, m = (b >> 2) & 0x1F, b & 0x3
    if e == 0:
        v = 0.0 if m == 0 else (m / 4.0) * 2.0 ** -14        # == m * 2^-16
    elif e == 31:
        v = float("inf") if m == 0 else float("nan")
    else:
        v = (1.0 + m / 4.0) * 2.0 ** (e - 15)
    return -v if b & 0x80 else v


def same_float(got, want):
    """Bit-exact float comparison, except that NaN equals NaN: the E5M2 table has six NaNs and two
    signed zeros, so plain `==` would fail on the former and hide a sign error on the latter."""
    if math.isnan(got) or math.isnan(want):
        return math.isnan(got) and math.isnan(want)
    return struct.pack("<f", got) == struct.pack("<f", want)


def fp8_checkpoint(dirpath, extra=None, odd_row=False, dtype="F8_E4M3", codes=None):
    """A qwen3 shape whose 2-D weights are FP8 (E4M3 by default) with a scale beside each one.

    Every row is a multiple of 32 so Q8_0 has whole blocks; `odd_row` breaks that on one
    tensor so the refusal can be checked. `dtype`/`codes` select the OCP storage type and the
    byte codes to write. Returns {hf name: [scale per row]}.
    """
    tensors, scales = [], {}
    codes = codes if codes is not None else FP8_CODES

    def add(name, shape, dtype, data):
        tensors.append((name, shape, dtype, data))

    def add_f16(name, shape, fn):
        n = 1
        for d in shape:
            n *= d
        add(name, shape, "F16", b"".join(f16(fn(i)) for i in range(n)))

    def add_fp8(name, shape, per_tensor=False, row_delta=0):
        rows, cols = shape
        add(name, shape, dtype,
            b"".join(bytes([codes[(r * cols + c) % len(codes)]]) for r in range(rows) for c in range(cols)))
        if per_tensor:
            add(name + "_scale", [1], "F32", struct.pack("<f", 0.75))
            scales[name] = [0.75]
        else:
            s = [0.5 + 0.25 * r for r in range(rows)]
            add(name + "_scale", [rows], "F32", b"".join(struct.pack("<f", x) for x in s))
            scales[name] = s
        # an activation scale: nothing a static weight decode needs, and it has no GGUF name
        add(name[: -len(".weight")] + ".input_scale", [1], "F32", struct.pack("<f", 3.0))

    add_fp8("model.embed_tokens.weight", [FV, FH], per_tensor=True)
    for b in range(FL):
        pre = f"model.layers.{b}."
        add_f16(pre + "input_layernorm.weight", [FH], lambda i: 0.5 + i * 0.125)
        add_f16(pre + "post_attention_layernorm.weight", [FH], lambda i: 0.25 + i * 0.125)
        add_fp8(pre + "self_attn.q_proj.weight", [FHEADS * FHD, FH])
        add_fp8(pre + "self_attn.k_proj.weight", [FKV * FHD, FH])
        add_fp8(pre + "self_attn.v_proj.weight", [FKV * FHD, FH])
        add_fp8(pre + "self_attn.o_proj.weight", [FH, FHEADS * FHD])
        add_f16(pre + "self_attn.q_norm.weight", [FHD], lambda i: 1.0)
        add_f16(pre + "self_attn.k_norm.weight", [FHD], lambda i: 1.0)
        add_fp8(pre + "mlp.gate_proj.weight", [FFFN, FH])
        add_fp8(pre + "mlp.up_proj.weight", [FFFN, FH])
        add_fp8(pre + "mlp.down_proj.weight", [FH, FFFN - (16 if odd_row else 0)])   # 48-wide when odd_row
    add_f16("model.norm.weight", [FH], lambda i: 0.75)
    add_fp8("lm_head.weight", [FV, FH])
    if extra:
        add(*extra)
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    vocab = {f"t{i}": i for i in range(FV - 3)}
    vocab.update({"<|endoftext|>": FV - 3, "<|im_start|>": FV - 2, "<|im_end|>": FV - 1})
    with open(os.path.join(dirpath, "tokenizer.json"), "w") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1"]},
                   "added_tokens": [{"id": FV - 3, "content": "<|endoftext|>", "special": True},
                                    {"id": FV - 2, "content": "<|im_start|>", "special": False},
                                    {"id": FV - 1, "content": "<|im_end|>", "special": False}]}, f)
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": "<|endoftext|>", "eos_token": "<|im_end|>", "add_bos_token": False,
                   "chat_template": "{{ messages }}"}, f)
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump({"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": FL, "hidden_size": FH,
                   "num_attention_heads": FHEADS, "num_key_value_heads": FKV, "head_dim": FHD,
                   "intermediate_size": FFFN, "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
                   "max_position_embeddings": 64, "vocab_size": FV,
                   "quantization_config": {"quant_method": "quark",
                                           "format": "fp8_e5m2" if dtype == "F8_E5M2" else "fp8_e4m3"}}, f)
    return scales


# engine#3858 review: the subnormal block, on its own. A decode that reuses the normal path's
# implicit leading 1 turns (m/8)*2^-6 into (1+m/8)*2^-6 -- 2x..9x too large, and 0x07 collides
# with 0x0f. With a scale of 1.0 the expected value is exactly m * 2^-9, so these rows compare
# exactly instead of inside a bound whose amax is 448.
FP8_SUBNORMAL = [0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
                 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87]

# One tensor past 2^24 elements: the row index k/in_features does not fit a float mantissa, and
# 48 is not a power of two, so the two edges of a row are where a float quotient rounds across.
WIDE_V, WIDE_H = 442368, 48                       # 21,233,664 elements
WIDE_SCALE = [1000.0 if (r % 2) else 1.0 for r in range(WIDE_V)]


def _write_min_checkpoint(dirpath, tensors, hidden, vocab, layers=1):
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)
    vocab_map = {f"t{i}": i for i in range(min(vocab, 8))}
    with open(os.path.join(dirpath, "tokenizer.json"), "w") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab_map, "merges": ["t0 t1"]},
                   "added_tokens": [{"id": 0, "content": "<|endoftext|>", "special": True}]}, f)
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>",
                   "add_bos_token": False, "chat_template": "{{ messages }}"}, f)
    # num_hidden_layers must be >= 1: the converter refuses a zero shape, and these fixtures simply
    # carry no blk.* tensors (the map writes what is present, it does not require a complete model).
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump({"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": layers, "hidden_size": hidden,
                   "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": hidden,
                   "intermediate_size": hidden, "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
                   "max_position_embeddings": 64, "vocab_size": vocab}, f)


def fp8_subnormal_checkpoint(dirpath):
    """Every 2-D weight is built only of E4M3 subnormal codes, with a per-tensor scale of 1.0."""
    H2, V2 = 32, 32
    names = [("model.embed_tokens.weight", [V2, H2]), ("lm_head.weight", [V2, H2])]
    tensors = []
    for name, (rows, cols) in names:
        data = bytes(FP8_SUBNORMAL[(r * cols + c) % len(FP8_SUBNORMAL)] for r in range(rows) for c in range(cols))
        tensors.append((name, [rows, cols], "F8_E4M3", data))
        tensors.append((name + "_scale", [1], "F32", struct.pack("<f", 1.0)))
    tensors.append(("model.norm.weight", [H2], "F16", b"".join(f16(1.0) for _ in range(H2))))
    _write_min_checkpoint(dirpath, tensors, H2, V2)


def fp8_wide_checkpoint(dirpath):
    """One 2-D weight past 2^24 elements, scale alternating 1.0 / 1000.0 per output channel.

    The code is 0x38 (1.0) everywhere, so the written value IS the row's scale: a wrong row index
    is a 1000x error rather than the 3e-6 relative one bf16 would swallow.
    """
    tensors = [("model.embed_tokens.weight", [WIDE_V, WIDE_H], "F8_E4M3", bytes([0x38]) * (WIDE_V * WIDE_H)),
               ("model.embed_tokens.weight_scale", [WIDE_V], "F32", struct.pack("<%df" % WIDE_V, *WIDE_SCALE)),
               ("model.norm.weight", [WIDE_H], "F16", b"".join(f16(1.0) for _ in range(WIDE_H)))]
    _write_min_checkpoint(dirpath, tensors, WIDE_H, WIDE_V)


# engine#3857 (found by the accuracy gate's first run on a real OPT checkpoint): an fp16 subnormal
# is mant * 2^-24 -- exponent field 0, no implicit leading 1 -- and the f32 upcast wrote every one of
# them at HALF that value, silently: halving a 3.9e-05 LayerNorm bias is not a load failure, it is 64
# of 197 tensors differing from convert_hf_to_gguf.py by exactly 2x on opt-125m. The mantissas are
# spread so no single one can be right by accident, 2^-14 (the smallest NORMAL, exponent field 1) is
# the control that must not move, and one value is negative so a sign bug cannot hide either.
F16_SUB_MANTISSAS = [1, 2, 3, 7, 255, 511, 512, 513, 1022, 1023]


def f16_sub(mant, negative=False):
    """The fp16 bit pattern of mant * 2^-24: exponent field 0, so the value is subnormal."""
    return struct.pack("<H", (0x8000 if negative else 0) | mant)


def f16_subnormal_checkpoint(dirpath):
    """A checkpoint built of fp16 subnormals, with the smallest normal and a negative as controls."""
    bits = [f16_sub(m) for m in F16_SUB_MANTISSAS]
    want = [float(m) * 2.0 ** -24 for m in F16_SUB_MANTISSAS]
    bits.append(f16(2.0 ** -14))
    want.append(2.0 ** -14)
    bits.append(f16_sub(513, negative=True))
    want.append(-513.0 * 2.0 ** -24)
    h = len(bits)
    rows = 2
    tensors = [("model.embed_tokens.weight", [rows, h], "F16",
                b"".join(bits[(r * h + c) % h] for r in range(rows) for c in range(h))),
               ("model.norm.weight", [h], "F16", b"".join(bits))]
    _write_min_checkpoint(dirpath, tensors, h, h)
    return want
# engine#3857 slice 11: GLM-4.6 (`glm4_moe`). A plain GQA + MoE block: routed experts are ordinary
# per-expert tensors (the converter stacks them, as it does for qwen3moe), the shared expert is one more set
# of projections, the router carries GLM's `e_score_correction` bias, and -- the thing that made the whole
# checkpoint unconvertible -- the NextN/draft head is written as a LAYER PAST `num_hidden_layers`
# (`model.layers.92.*` on a 92-layer card). The vocab is 8 tokens because GLM's special tokens are chosen by
# NAME, and a fixture that only carried "<|endoftext|>" could not tell the two mechanisms apart.
G4H, G4HEADS, G4KD, G4KV, G4MFF, G4FFN, G4EXP, G4V = 16, 2, 8, 1, 4, 32, 2, 9

# (name, id): [gMASK] is the bos, <|user|> the eot, <|observation|> the eom (conversion/base.py:2640-2643).
G_SPECIAL = [("<|endoftext|>", 5), ("[gMASK]", 6), ("<|user|>", 7), ("<|observation|>", 8)]


def glm4moe_checkpoint(dirpath, drop_gmask=False, mtp_block=True):
    """One live block plus (by default) the NextN/MTP block at index 1 = num_hidden_layers."""
    tensors = []

    def add(name, shape):
        n = 1
        for d in shape:
            n *= d
        tensors.append((name, shape, "F16", b"".join(f16(value(name, i)) for i in range(n))))

    blocks = [0, 1] if mtp_block else [0]
    for b in blocks:
        p = f"model.layers.{b}."
        add(p + "input_layernorm.weight", [G4H])
        add(p + "post_attention_layernorm.weight", [G4H])
        add(p + "self_attn.q_proj.weight", [G4H, G4H])
        add(p + "self_attn.q_proj.bias", [G4H])
        add(p + "self_attn.k_proj.weight", [G4KV * G4KD, G4H])
        add(p + "self_attn.k_proj.bias", [G4KV * G4KD])
        add(p + "self_attn.v_proj.weight", [G4KV * G4KD, G4H])
        add(p + "self_attn.v_proj.bias", [G4KV * G4KD])
        add(p + "self_attn.o_proj.weight", [G4H, G4HEADS * G4KD])
        add(p + "self_attn.o_proj.bias", [G4H])
        add(p + "self_attn.q_norm.weight", [G4KD])
        add(p + "self_attn.k_norm.weight", [G4KD])
        add(p + "mlp.gate.weight", [G4EXP, G4H])
        add(p + "mlp.gate.e_score_correction_bias", [G4EXP])
        for e in range(G4EXP):
            ep = p + f"mlp.experts.{e}."
            add(ep + "gate_proj.weight", [G4MFF, G4H])
            add(ep + "up_proj.weight", [G4MFF, G4H])
            add(ep + "down_proj.weight", [G4H, G4MFF])
        add(p + "mlp.shared_experts.gate_proj.weight", [G4MFF, G4H])
        add(p + "mlp.shared_experts.up_proj.weight", [G4MFF, G4H])
        add(p + "mlp.shared_experts.down_proj.weight", [G4H, G4MFF])
    add("model.embed_tokens.weight", [G4V, G4H])
    add("model.norm.weight", [G4H])
    add("lm_head.weight", [G4V, G4H])
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    vocab = {f"t{i}": i for i in range(5)}          # t0..t4, ids 0-4
    added = []
    for name, i in G_SPECIAL:
        if drop_gmask and name == "[gMASK]":
            continue                                 # the refusal arm: the name traits asks for is absent
        vocab[name] = i
        added.append({"id": i, "content": name, "special": True})
    with open(os.path.join(dirpath, "tokenizer.json"), "w") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1", "t1 t2"]},
                   "added_tokens": added}, f)
    # GLM-4.6's own tokenizer_config.json: no bos, eos <|endoftext|>, and no add_bos_token key.
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": None, "eos_token": "<|endoftext|>",
                   "additional_special_tokens": ["[gMASK]", "<|user|>", "<|observation|>"]}, f)
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump({"architectures": ["Glm4MoeForCausalLM"], "model_type": "glm4_moe",
                   "num_hidden_layers": 1, "hidden_size": G4H, "num_attention_heads": G4HEADS,
                   "num_key_value_heads": G4KV, "head_dim": G4KD, "intermediate_size": G4FFN,
                   "moe_intermediate_size": G4MFF, "n_routed_experts": G4EXP, "n_shared_experts": 1,
                   "num_experts_per_tok": 1, "first_k_dense_replace": 0, "routed_scaling_factor": 2.5,
                   "norm_topk_prob": True, "partial_rotary_factor": 0.5, "rope_theta": 1000000,
                   "rms_norm_eps": 1e-5, "max_position_embeddings": 128, "vocab_size": G4V,
                   "eos_token_id": [5, 7, 8], "tie_word_embeddings": False}, f)
    return dict(((n, d) for n, _s, _d, d in tensors))


# engine#3857 slice 12: Deepseek V2/V3 (`deepseek2`) -- MLA. K and V do not exist as separate projections in
# the checkpoint: they arrive FUSED in one `kv_b_proj` [n_kv*(v_head + qk_nope), kv_lora], and the reference
# splits that axis and transposes K (conversion/deepseek.py:424-443). The router carries an
# e_score_correction bias, and the draft/NextN head is a layer past num_hidden_layers, like GLM's.
D4H, D4HEADS, D4KV, D4MFF, D4EXP, D4V = 16, 2, 1, 4, 2, 9
D4KV_LORA, D4Q_LORA, D4NOPE, D4ROPE, D4VHEAD = 4, 8, 4, 2, 4


def deepseek_checkpoint(dirpath, mtp_block=True, pre_kind: "str | None" = "v3", v32=False):
    """One MLA/MoE block (plus the NextN block at index 1 = num_hidden_layers by default).

    `pre_kind` writes the checkpoint's pre-tokenizer recipe, which the converter reads to name
    `tokenizer.ggml.pre`: "v3" is the 4-part recipe the published V3/V3.2 tokenizers carry, "v2" the 7-part
    one V2 and Coder-V2 carry, and None leaves the block out entirely.

    `v32` turns it into a DeepseekV32ForCausalLM checkpoint: a different HF architecture and, in the pin, a
    different GGUF architecture ("deepseek32") that also names four sparse-attention indexer tensors per
    block (conversion/deepseek.py:506-522).
    """
    tensors = []

    def add(name, shape):
        n = 1
        for d in shape:
            n *= d
        tensors.append((name, shape, "F16", b"".join(f16(value(name, i)) for i in range(n))))

    IDX_HEADS, IDX_KEY, IDX_TOPK = 2, 8, 4
    for b in ([0, 1] if mtp_block else [0]):
        p = f"model.layers.{b}."
        add(p + "input_layernorm.weight", [D4H])
        add(p + "post_attention_layernorm.weight", [D4H])
        # MLA: q through a (q_a -> norm -> q_b) pair, kv through kv_a_with_mqa -> norm -> fused kv_b
        add(p + "self_attn.q_a_proj.weight", [D4Q_LORA, D4H])
        add(p + "self_attn.q_a_layernorm.weight", [D4Q_LORA])
        add(p + "self_attn.q_b_proj.weight", [D4HEADS * (D4NOPE + D4ROPE), D4Q_LORA])
        add(p + "self_attn.kv_a_proj_with_mqa.weight", [D4KV_LORA + D4ROPE, D4H])
        add(p + "self_attn.kv_a_layernorm.weight", [D4KV_LORA])
        add(p + "self_attn.kv_b_proj.weight", [D4KV * (D4VHEAD + D4NOPE), D4KV_LORA])
        add(p + "self_attn.o_proj.weight", [D4H, D4HEADS * D4VHEAD])
        if v32:
            # the sparse-attention indexer: only "deepseek32"'s table names these
            add(p + "self_attn.indexer.wk.weight", [IDX_KEY, D4H])
            add(p + "self_attn.indexer.wq_b.weight", [IDX_HEADS * IDX_KEY, D4Q_LORA])
            add(p + "self_attn.indexer.k_norm.weight", [IDX_KEY])
            add(p + "self_attn.indexer.weights_proj.weight", [IDX_HEADS, D4H])
        add(p + "mlp.gate.weight", [D4EXP, D4H])
        add(p + "mlp.gate.e_score_correction_bias", [D4EXP])
        for e in range(D4EXP):
            ep = p + f"mlp.experts.{e}."
            add(ep + "gate_proj.weight", [D4MFF, D4H])
            add(ep + "up_proj.weight", [D4MFF, D4H])
            add(ep + "down_proj.weight", [D4H, D4MFF])
        add(p + "mlp.shared_experts.gate_proj.weight", [D4MFF, D4H])
        add(p + "mlp.shared_experts.up_proj.weight", [D4MFF, D4H])
        add(p + "mlp.shared_experts.down_proj.weight", [D4H, D4MFF])
    add("model.embed_tokens.weight", [D4V, D4H])
    add("model.norm.weight", [D4H])
    add("lm_head.weight", [D4V, D4H])
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    vocab = {f"t{i}": i for i in range(5)}
    vocab["<|endoftext|>"] = 5
    # The two recipes as the published files carry them, trimmed to the parts the converter discriminates on:
    # V3's first Split is "\p{N}{1,3}", V2's are "[\r\n]" and "\s+$" (measured against DeepSeek-V3,
    # DeepSeek-V2-Lite and DeepSeek-Coder-V2-Lite-Instruct).
    def pre_block(kind):
        if kind == "v3":
            return {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "\\p{N}{1,3}"}, "behavior": "Isolated", "invert": False},
                {"type": "Split", "pattern": {"Regex": "[一-龥぀-ゟ゠-ヿ]+"}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]}
        if kind == "v2":
            return {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "[\\r\\n]"}, "behavior": "Isolated", "invert": False},
                {"type": "Split", "pattern": {"Regex": "\\s+$"}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]}
        return None

    tj = {"model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1", "t1 t2"]},
          "added_tokens": [{"id": 5, "content": "<|endoftext|>", "special": True}]}
    if pre_kind is not None:
        tj["pre_tokenizer"] = pre_block(pre_kind)
    with open(os.path.join(dirpath, "tokenizer.json"), "w") as f:
        json.dump(tj, f)
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": None, "eos_token": "<|endoftext|>", "add_bos_token": False,
                   "chat_template": "{{ messages }}"}, f)
    cfg = {"architectures": ["DeepseekV32ForCausalLM" if v32 else "DeepseekV3ForCausalLM"],
           "model_type": "deepseek_v32" if v32 else "deepseek_v3",
           "num_hidden_layers": 1, "hidden_size": D4H, "num_attention_heads": D4HEADS,
           "num_key_value_heads": D4KV, "head_dim": D4H // D4HEADS, "intermediate_size": 32,
           "moe_intermediate_size": D4MFF, "n_routed_experts": D4EXP, "n_shared_experts": 1,
           "num_experts_per_tok": 1, "first_k_dense_replace": 0, "routed_scaling_factor": 1.5,
           "norm_topk_prob": True, "kv_lora_rank": D4KV_LORA, "q_lora_rank": D4Q_LORA,
           "qk_nope_head_dim": D4NOPE, "qk_rope_head_dim": D4ROPE, "v_head_dim": D4VHEAD,
           "rope_theta": 10000.0, "rope_scaling": {"type": "yarn", "factor": 40,
                                                   "mscale_all_dim": 2.0, "mscale": 1.0},
           "rms_norm_eps": 1e-6, "max_position_embeddings": 128, "vocab_size": D4V,
           "eos_token_id": 5, "tie_word_embeddings": False}
    if v32:
        cfg.update({"num_nextn_predict_layers": 1, "index_n_heads": IDX_HEADS,
                    "index_head_dim": IDX_KEY, "index_topk": IDX_TOPK})
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump(cfg, f)
    return dict(((n, d) for n, _s, _d, d in tensors))


# engine#3858 slice 2: AWQ and GPTQ store a Linear as a packed int4 `qweight` plus `scales` and
# `qzeros` instead of a `weight`. The two differ only in the packing axis (AWQ packs eight output
# channels per int32 at one input index, GPTQ eight input indices at one output channel), so one
# builder covers both and the test can tell a wrong orientation from a wrong dequantise.
I4H, I4FFN, I4HEADS, I4KV, I4HD, I4V = 128, 128, 2, 1, 64, 128


def _codes(i, j):
    return (i * 7 + j * 3) % 16


def _zeros(g, j):
    # 1..15, not 0..15: a GPTQ file stores (z - 1) in its nibble, so z = 0 has no representation
    return 1 + (g * 5 + j * 3) % 15


def _scale(g, j):
    return f16(0.01 * (1 + (g * 7 + j) % 5))


def _awq_slot(k):
    """autoawq's packing order inside one int32: outputs (0,2,4,6) in nibbles 0..3, (1,3,5,7) in 4..7."""
    return (k >> 1) + 4 * (k & 1)


def _pack_i4(values, rows, cols, slot=None):
    """rows x cols 4-bit values -> int32 bytes, eight cols per int32, in `slot(c)`'s nibble.

    `slot` is how the test stops copying the reader: the fixture writes what the EXPORTER writes
    (autoawq's even/odd interleave), and the reference stays the arithmetic (q - z) * s.
    """
    out = []
    for r in range(rows):
        for c in range(0, cols, 8):
            word = 0
            for k in range(8):
                pos = k if slot is None else slot(k)
                word |= (values[r * cols + c + k] & 0xF) << (4 * pos)
            out.append(struct.pack("<i", word - (1 << 32) if word >= (1 << 31) else word))
    return b"".join(out)


def int4_checkpoint(dirpath, family="awq", group=64, g_idx=None, drop=None, extra=None, zeros_fn=None,
                    serving=False, formats=None):
    """Qwen3 AWQ, GPTQ or dense control. Serving adds a final norm and distinct embeddings."""
    quantization = {}
    if family != "dense":
        quantization["quantization_config"] = {"quant_method": family, "bits": 4, "group_size": group,
                                               "zero_point": True, **(formats or {})}
    tensors = []

    def add(name, shape, dtype, data):
        tensors.append((name, shape, dtype, data))

    def add_f16(name, shape, fn):
        n = 1
        for d in shape:
            n *= d
        add(name, shape, "F16", b"".join(f16(fn(i)) for i in range(n)))

    def add_packed(name, rows, cols):
        in_n, out_n = rows, cols            # HF order is [out, in]; this fixture takes [in, out]
        if family == "dense":
            values = int4_reference("awq", in_n, out_n, group)
            add(name, [out_n, in_n], "F32", struct.pack(f"<{len(values)}f", *values))
            return
        codes = [_codes(i, j) for i in range(in_n) for j in range(out_n)]
        groups = in_n // group
        zfn = zeros_fn if zeros_fn is not None else _zeros
        zeros = [zfn(g, j) for g in range(groups) for j in range(out_n)]
        if family == "awq":
            qw = _pack_i4(codes, in_n, out_n, slot=_awq_slot)       # [in, out/8], even/odd nibbles
            qw_shape = [in_n, out_n // 8]
        else:
            qw = _pack_gptq(codes, in_n, out_n)                     # [in/8, out], straight nibbles
            qw_shape = [in_n // 8, out_n]
        # GPTQ v2 keeps GPTQ's straight nibble order but stores the zero point itself.
        v2 = "gptq_v2" in (formats or {}).values()
        zeros_packed = zeros if family == "awq" or v2 else [z - 1 for z in zeros]
        add(name + ".qweight", qw_shape, "I32", qw)
        if drop != "qzeros":
            add(name + ".qzeros", [groups, out_n // 8], "I32",
                _pack_i4(zeros_packed, groups, out_n, slot=_awq_slot if family == "awq" else None))
        if drop != "scales":
            add(name + ".scales", [groups, out_n], "F16",
                b"".join(_scale(g, j) for g in range(groups) for j in range(out_n)))
        if g_idx is not None:
            add(name + ".g_idx", [in_n], "I32", b"".join(struct.pack("<i", g_idx(i, group)) for i in range(in_n)))

    if serving:
        import random
        rng = random.Random(42)
        add_f16("model.embed_tokens.weight", [I4V, I4H], lambda i: rng.uniform(-0.1, 0.1))
        add_f16("model.norm.weight", [I4H], lambda i: 1.0)
    else:
        add_f16("model.embed_tokens.weight", [I4V, I4H], lambda i: 0.5)
    for b in range(1):
        pre = f"model.layers.{b}."
        add_f16(pre + "input_layernorm.weight", [I4H], lambda i: 0.25)
        add_f16(pre + "post_attention_layernorm.weight", [I4H], lambda i: 0.5)
        add_packed(pre + "self_attn.q_proj.weight", I4H, I4HEADS * I4HD)
        add_packed(pre + "self_attn.k_proj.weight", I4H, I4KV * I4HD)
        add_packed(pre + "self_attn.v_proj.weight", I4H, I4KV * I4HD)
        add_packed(pre + "self_attn.o_proj.weight", I4HEADS * I4HD, I4H)
        add_f16(pre + "self_attn.q_norm.weight", [I4HD], lambda i: 1.0)
        add_f16(pre + "self_attn.k_norm.weight", [I4HD], lambda i: 1.0)
        add_packed(pre + "mlp.gate_proj.weight", I4H, I4FFN)
        add_packed(pre + "mlp.up_proj.weight", I4H, I4FFN)
        add_packed(pre + "mlp.down_proj.weight", I4FFN, I4H)
    if extra:
        add(*extra)
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    vocab = {f"t{i}": i for i in range(8)}
    with open(os.path.join(dirpath, "tokenizer.json"), "w") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1"]},
                   "added_tokens": [{"id": 0, "content": "<|endoftext|>", "special": True}]}, f)
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>",
                   "add_bos_token": False, "chat_template": "{{ messages }}"}, f)
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump({"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 1, "hidden_size": I4H,
                   "num_attention_heads": I4HEADS, "num_key_value_heads": I4KV, "head_dim": I4HD,
                   "intermediate_size": I4FFN, "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
                   "max_position_embeddings": 64, "vocab_size": I4V, **quantization}, f)


def _pack_gptq(codes, in_n, out_n):
    """GPTQ packs eight consecutive INPUT indices into one int32 at a fixed output channel, and the
    tensor is [in/8, out] row-major -- so the int32 index is (i/8)*out + j, i-groups outermost."""
    out = []
    for i in range(0, in_n, 8):
        for j in range(out_n):
            word = 0
            for k in range(8):
                word |= (codes[(i + k) * out_n + j] & 0xF) << (4 * k)
            out.append(struct.pack("<i", word - (1 << 32) if word >= (1 << 31) else word))
    return b"".join(out)


def dequantise_q4_1(raw, rows, cols):
    """ggml Q4_1: blocks of 20 bytes -- f16 d, f16 m, 16 bytes of nibbles -- as x = q*d + m.

    The nibble map is ggml's, not the writer's: element t is the LOW nibble of byte t and element
    t + 16 is the HIGH one (dequantize_row_q4_1). Emitting them as consecutive elements would make
    this helper agree with a writer that has the layout wrong, which is exactly what happened once.
    """
    out = []
    blocks = rows * cols // 32
    for b in range(blocks):
        blk = raw[b * 20:(b + 1) * 20]
        d = struct.unpack("<e", blk[0:2])[0]
        m = struct.unpack("<e", blk[2:4])[0]
        out.extend((blk[4 + t] & 0xF) * d + m for t in range(16))
        out.extend(((blk[4 + t] >> 4) & 0xF) * d + m for t in range(16))
    return out


# engine#3858 slice 3: compressed-tensors `pack-quantized` int4, the W4A16 layout. The codes are
# stored OFFSET by 2^(bits-1) (helpers.py: `value = value.to(torch.int32) + offset`), so a stored
# nibble of 8 is zero, and the packed axis is the INPUT one: `weight_packed` is [out, in/8], the
# transpose of auto-gptq's [in/8, out], while `weight_scale` is [out, in/group].
def _ct_codes(i, j):
    return (i * 5 + j * 11) % 16


def _ct_zp(g, j):
    """The stored zero-point nibble. Both codes and the zero point carry the packer's +8 offset, so the
    decode is (code - zp) * s with no further correction; a symmetric export stores nothing and means 8."""
    return (g * 5 + j * 7 + 3) % 16


def _ct_scale(j, g):
    return f16(0.01 * (1 + (j * 3 + g) % 5))


def _ct_pack_weights(out_n, in_n):
    """pack_to_int32(q, 4, packed_dim=1) writes a dense bit-stream along the last dim: element i is
    nibble i%8 of word i/8, and the word index runs along `in` inside each output row."""
    words = []
    for j in range(out_n):
        for i in range(0, in_n, 8):
            word = 0
            for k in range(8):
                word |= (_ct_codes(i + k, j) & 0xF) << (4 * k)
            words.append(word)
    return b"".join(struct.pack("<i", w - (1 << 32) if w >= (1 << 31) else w) for w in words)


I8H, I8HEADS, I8KV, I8HD, I8FFN, I8V = 128, 2, 1, 64, 128, 32

# engine#3858 slice 6: Quark's int8 weight-only export. Measured on
# fxmarty/llama-tiny-w-int8-per-tensor: `weight` I8 [out, in] (one signed byte per value, NOT packed),
# `weight_scale` F16 with an EMPTY shape (a scalar, per_tensor), and `weight_zero_point` I8 scalar.
def i8_codes(i, j):
    return (i * 7 + j * 11) % 251 - 125


def i8_checkpoint(dirpath, per_channel=False, zp=None, drop_scale=False, zp_shape=None):
    """A qwen3 shape whose 2-D weights are I8 with a scalar or per-row F16 scale."""
    tensors = []

    def add(name, shape, dtype, data):
        tensors.append((name, shape, dtype, data))

    def add_f16(name, shape, fn):
        n = 1
        for d in shape:
            n *= d
        add(name, shape, "F16", b"".join(f16(fn(i)) for i in range(n)))

    def add_i8(name, rows, cols):
        add(name, [rows, cols], "I8",
            bytes((i8_codes(r, c)) & 0xFF for r in range(rows) for c in range(cols)))
        if not drop_scale:
            if per_channel:
                add(name + "_scale", [rows], "F16", b"".join(f16(0.0025 * (1 + r % 7)) for r in range(rows)))
            else:
                add(name + "_scale", [], "F16", f16(0.0075))       # a 0-dim scalar, as Quark writes it
        if zp is not None:
            add(name + "_zero_point", zp_shape if zp_shape is not None else [], "I8",
                bytes([zp & 0xFF]))

    add_f16("model.embed_tokens.weight", [I8V, I8H], lambda i: 0.5)
    for b in range(1):
        pre = f"model.layers.{b}."
        add_f16(pre + "input_layernorm.weight", [I8H], lambda i: 0.25)
        add_f16(pre + "post_attention_layernorm.weight", [I8H], lambda i: 0.5)
        for nm, rows, cols in (("self_attn.q_proj", I8HEADS * I8HD, I8H),
                               ("self_attn.k_proj", I8KV * I8HD, I8H),
                               ("self_attn.v_proj", I8KV * I8HD, I8H),
                               ("self_attn.o_proj", I8H, I8HEADS * I8HD),
                               ("mlp.gate_proj", I8H, I8FFN),
                               ("mlp.up_proj", I8H, I8FFN),
                               ("mlp.down_proj", I8FFN, I8H)):
            add_i8(pre + nm + ".weight", rows, cols)
        add_f16(pre + "self_attn.q_norm.weight", [I8HD], lambda i: 1.0)
        add_f16(pre + "self_attn.k_norm.weight", [I8HD], lambda i: 1.0)
    add_f16("model.norm.weight", [I8H], lambda i: 0.75)
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    vocab = {f"t{i}": i for i in range(8)}
    with open(os.path.join(dirpath, "tokenizer.json"), "w") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1"]},
                   "added_tokens": [{"id": 0, "content": "<|endoftext|>", "special": True}]}, f)
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>",
                   "add_bos_token": False, "chat_template": "{{ messages }}"}, f)
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump({"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 1, "hidden_size": I8H,
                   "num_attention_heads": I8HEADS, "num_key_value_heads": I8KV, "head_dim": I8HD,
                   "intermediate_size": I8FFN, "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
                   "max_position_embeddings": 64, "vocab_size": I8V,
                   "quantization_config": {"quant_method": "quark",
                                           "global_quant_config": {"weight": {
                                               "dtype": "int8",
                                               "qscheme": "per_channel" if per_channel else "per_tensor"}}}}, f)


def i8_reference(rows, cols, per_channel=False, zp=0):
    vals = []
    for r in range(rows):
        s = struct.unpack("<e", f16(0.0025 * (1 + r % 7)))[0] if per_channel else struct.unpack("<e", f16(0.0075))[0]
        for c in range(cols):
            vals.append((i8_codes(r, c) - zp) * s)
    return vals


def ct_int4_checkpoint(dirpath, group=32, drop=None, num_bits=4, fmt="pack-quantized",
                       symmetric=True, actorder=None, zero_point=False, bad_shape=False, extra=None,
                       zp_bad_shape=False):
    """A qwen3 shape whose 2-D weights are compressed-tensors pack-quantized int4."""
    tensors = []

    def add(name, shape, dtype, data):
        tensors.append((name, shape, dtype, data))

    def add_f16(name, shape, fn):
        n = 1
        for d in shape:
            n *= d
        add(name, shape, "F16", b"".join(fn(i) for i in range(n)))

    def add_packed(name, in_n, out_n):
        groups = in_n // group
        if drop != "weight_packed":
            add(name + ".weight_packed", [out_n, in_n // 8], "I32", _ct_pack_weights(out_n, in_n))
        if drop != "weight_scale":
            add(name + ".weight_scale", [out_n, groups], "F16",
                b"".join(_ct_scale(j, g) for j in range(out_n) for g in range(groups)))
        if zero_point:
            # base.py: pack_to_int32(zero_point, num_bits, packed_dim=0) -- transpose, pack along the
            # last dim, transpose back -- so the stored shape is [ceil(out/8), groups] with output j in
            # nibble j & 7 of word (j >> 3) * groups + g.
            words = []
            for jw in range((out_n + 7) // 8):
                for g in range(groups):
                    word = 0
                    for k in range(8):
                        j = jw * 8 + k
                        if j >= out_n:
                            continue
                        word |= (_ct_zp(g, j) & 0xF) << (4 * k)
                    words.append(word)
            add(name + ".weight_zero_point", [(out_n + 7) // 8 + (1 if zp_bad_shape else 0), groups], "I32",
                b"".join(struct.pack("<i", w - (1 << 32) if w >= (1 << 31) else w) for w in words)
                + (b"\x00\x00\x00\x00" * groups if zp_bad_shape else b""))
        # (out, in) is what the exporter records; `bad_shape` writes a record the packed weight and its
        # scale disagree with, so the value check (not just the length check) is exercised.
        add(name + ".weight_shape", [2], "I64",
            struct.pack("<qq", out_n + (1 if bad_shape else 0), in_n))

    add_f16("model.embed_tokens.weight", [I4V, I4H], lambda i: f16(0.5))
    for b in range(1):
        pre = f"model.layers.{b}."
        add_f16(pre + "input_layernorm.weight", [I4H], lambda i: f16(0.25))
        add_f16(pre + "post_attention_layernorm.weight", [I4H], lambda i: f16(0.5))
        add_packed(pre + "self_attn.q_proj.weight", I4H, I4HEADS * I4HD)
        add_packed(pre + "self_attn.k_proj.weight", I4H, I4KV * I4HD)
        add_packed(pre + "self_attn.v_proj.weight", I4H, I4KV * I4HD)
        add_packed(pre + "self_attn.o_proj.weight", I4HEADS * I4HD, I4H)
        add_f16(pre + "self_attn.q_norm.weight", [I4HD], lambda i: f16(1.0))
        add_f16(pre + "self_attn.k_norm.weight", [I4HD], lambda i: f16(1.0))
        add_packed(pre + "mlp.gate_proj.weight", I4H, I4FFN)
        add_packed(pre + "mlp.up_proj.weight", I4H, I4FFN)
        add_packed(pre + "mlp.down_proj.weight", I4FFN, I4H)
    if extra:
        add(*extra)
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    vocab = {f"t{i}": i for i in range(8)}
    with open(os.path.join(dirpath, "tokenizer.json"), "w") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1"]},
                   "added_tokens": [{"id": 0, "content": "<|endoftext|>", "special": True}]}, f)
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>",
                   "add_bos_token": False, "chat_template": "{{ messages }}"}, f)
    weights = {"num_bits": num_bits, "type": "int", "symmetric": symmetric, "strategy": "group",
               "group_size": group, "dynamic": False, "actorder": actorder}
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump({"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 1, "hidden_size": I4H,
                   "num_attention_heads": I4HEADS, "num_key_value_heads": I4KV, "head_dim": I4HD,
                   "intermediate_size": I4FFN, "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
                   "max_position_embeddings": 64, "vocab_size": I4V,
                   "quantization_config": {"quant_method": "compressed-tensors", "format": fmt,
                                           "config_groups": {"group_0": {"targets": ["Linear"],
                                                                         "weights": weights}},
                                           "quantization_status": "compressed"}}, f)


def ct_reference_asym(in_n, out_n, group):
    """(code - zp) * s for an ASYMMETRIC pack-quantized export, in ggml order (row per output)."""
    vals = []
    for j in range(out_n):
        for i in range(in_n):
            g = i // group
            sc = struct.unpack("<e", _ct_scale(j, g))[0]
            vals.append((_ct_codes(i, j) - _ct_zp(g, j)) * sc)
    return vals


def ct_reference(in_n, out_n, group):
    """(code - 8) * s in HF row-major order with `in` contiguous -- the symmetric zero point is the
    packer's own offset, so the value is (stored nibble - 8) * scale."""
    vals = []
    for j in range(out_n):
        for i in range(in_n):
            g = i // group
            vals.append((_ct_codes(i, j) - 8) * struct.unpack("<e", _ct_scale(j, g))[0])
    return vals


# engine#3858 slice 7: Quark's `real_quantized` int4/uint4 export. Measured on
# amd/DeepSeek-R1-Distill-Llama-8B-awq-asym-uint4-g128-lmhead: the weight is a packed I32 named plain
# `weight` [in, out/8], `weight_scale` BF16 [groups, out], `weight_zero_point` I32 [groups, out/8], and
# quantization_config says pack_method "reorder". Quark's Pack_4_bits.pack puts logical element
# order_map[i] (order_map [0,2,4,6,1,3,5,7]) into nibble i of each group of eight along the packed axis.
QUARK_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]

QH, QHEADS, QKV, QHD, QFFN, QV = 128, 2, 1, 64, 128, 32


def quark_codes(i, j):
    return (i * 5 + j * 11 + 3) % 16


def quark_zero(g, j):
    return (g * 3 + j * 2 + 1) % 16


def quark_pack(words_rows):
    """Pack one group of eight logical codes per int32 word with Quark's order_map."""
    out = []
    for row in words_rows:
        for w in range(len(row) // 8):
            word = 0
            for k in range(8):
                word |= (row[8 * w + QUARK_ORDER[k]] & 0xF) << (4 * k)
            out.append(struct.pack("<i", word - (1 << 32) if word >= (1 << 31) else word))
    return b"".join(out)


def quark_int4_checkpoint(dirpath, group=32, symmetric=False, dtype="uint4"):
    """A qwen3 shape whose 2-D weights are Quark-packed uint4 with names weight/weight_scale/weight_zero_point."""
    tensors = []

    def add(name, shape, dtype, data):
        tensors.append((name, shape, dtype, data))

    def add_f16(name, shape, fn):
        n = 1
        for d in shape:
            n *= d
        add(name, shape, "F16", b"".join(f16(fn(i)) for i in range(n)))

    def qscale(g, j):
        return f16(0.0025 * (1 + (g * 2 + j) % 5))

    def add_int4(name, rows, cols):          # `name` ends in ".weight"; Quark writes base.weight_scale etc.
        base = name[: -len(".weight")]
        groups = rows // group
        add(name, [rows, cols // 8], "I32",
            quark_pack([[quark_codes(r, c) for c in range(cols)] for r in range(rows)]))
        add(base + ".weight_scale", [groups, cols], "F16",
            b"".join(qscale(g, j) for g in range(groups) for j in range(cols)))
        if not symmetric:
            add(base + ".weight_zero_point", [groups, cols // 8], "I32",
                quark_pack([[quark_zero(g, c) for c in range(cols)] for g in range(groups)]))

    add_f16("model.embed_tokens.weight", [QV, QH], lambda i: 0.5)
    pre = "model.layers.0."
    add_f16(pre + "input_layernorm.weight", [QH], lambda i: 0.25)
    add_f16(pre + "post_attention_layernorm.weight", [QH], lambda i: 0.5)
    for nm, rows, cols in (("self_attn.q_proj", QH, QHEADS * QHD), ("self_attn.k_proj", QH, QKV * QHD),
                           ("self_attn.v_proj", QH, QKV * QHD), ("self_attn.o_proj", QHEADS * QHD, QH),
                           ("mlp.gate_proj", QH, QFFN), ("mlp.up_proj", QH, QFFN),
                           ("mlp.down_proj", QFFN, QH)):
        add_int4(pre + nm + ".weight", rows, cols)
    add_f16(pre + "self_attn.q_norm.weight", [QHD], lambda i: 1.0)
    add_f16(pre + "self_attn.k_norm.weight", [QHD], lambda i: 1.0)
    add_f16("model.norm.weight", [QH], lambda i: 0.75)
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    vocab = {f"t{i}": i for i in range(8)}
    with open(os.path.join(dirpath, "tokenizer.json"), "w") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1"]},
                   "added_tokens": [{"id": 0, "content": "<|endoftext|>", "special": True}]}, f)
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>",
                   "add_bos_token": False, "chat_template": "{{ messages }}"}, f)
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump({"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 1, "hidden_size": QH,
                   "num_attention_heads": QHEADS, "num_key_value_heads": QKV, "head_dim": QHD,
                   "intermediate_size": QFFN, "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
                   "max_position_embeddings": 64, "vocab_size": QV,
                   "quantization_config": {
                       "quant_method": "quark",
                       "global_quant_config": {"weight": {
                           "dtype": dtype, "group_size": group, "qscheme": "per_group",
                           "symmetric": symmetric, "ch_axis": 1}},
                       "export": {"pack_method": "reorder", "weight_format": "real_quantized"}}}, f)


def quark_reference(in_n, out_n, group, symmetric=False):
    groups = in_n // group
    s = {g: {j: struct.unpack("<e", f16(0.0025 * (1 + (g * 2 + j) % 5)))[0] for j in range(out_n)}
         for g in range(groups)}
    # ggml order: row per OUTPUT feature, `in` contiguous -- so j is the outer loop, not i. (The source
    # tensor is [in, out/8] because Quark packs along the output axis; that is what the transpose means.)
    vals = []
    for j in range(out_n):
        for i in range(in_n):
            g = i // group
            z = 0 if symmetric else quark_zero(g, j)
            vals.append((quark_codes(i, j) - z) * s[g][j])
    return vals


def int4_reference(family, in_n, out_n, group):
    """(q - z) * s in HF row-major order with `in` contiguous, which is the ggml layout too."""
    vals = []
    for j in range(out_n):
        for i in range(in_n):
            g = i // group
            q = _codes(i, j)
            z = _zeros(g, j)
            s = struct.unpack("<e", _scale(g, j))[0]
            vals.append((q - z) * s)
    return vals


def int4_reference_gidx(family, in_n, out_n, group, gidx):
    """(q - z) * s with the group of input i taken from g_idx (engine#3858 slice 8, act-order)."""
    vals = []
    for j in range(out_n):
        for i in range(in_n):
            g = gidx(i, group)
            q = _codes(i, j)
            z = _zeros(g, j)
            sc = struct.unpack("<e", _scale(g, j))[0]
            vals.append((q - z) * sc)
    return vals


# engine#3858 slice 4: Quark's MXFP4. The weight is U8 with two E2M1 codes per byte along the input
# (byte k = element 2k in the low nibble, 2k+1 in the high) and a U8 E8M0 scale per 32 inputs. ggml's
# block is the same 32 values, but its bytes pair element t with element t+16 -- so the conversion is
# a repack, and a reader that copies bytes through is wrong on every value after the first 16.
MX_H, MX_FFN, MX_HEADS, MX_KV, MX_HD, MX_V = 128, 96, 2, 1, 64, 128
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _mx_code(i, j):
    # The term (i // 16) * 7 is what makes element t and element t+16 inside a block carry DIFFERENT
    # codes: with plain (i * 5 + j * 7) % 16 the period 16 in i (5 * 16 = 80 == 0 mod 16) makes both
    # halves of every block identical, and a reader that swaps the halves -- or swaps which Quark byte
    # feeds the low nibble -- then produces the same bytes and the test cannot see it.
    return (i * 5 + (i // 16) * 7 + j * 7) % 16


def _mx_e(j, b):
    # Block 0 of every row takes the two ends of E8M0, which the decoder special-cases in ggml: e = 0 is
    # the denormal 2^-128 and e = 0xFF is 2^127 (ggml_e8m0_to_fp32_half, no NaN arm). The rest are
    # 119..122 -> 2^-8 .. 2^-5, small enough that a decoded value stays exact in f32.
    if b == 0:
        return 0 if j % 2 == 0 else 255
    return 119 + ((j + b) % 4)


def mxfp4_checkpoint(dirpath, hidden=None, ffn=None, bad_scale=None, declare=None):
    """A qwen3 shape whose 2-D weights are Quark MXFP4 (U8 codes + U8 E8M0 scales).

    hidden/ffn let a caller build a shape whose input width is not a whole number of MXFP4 blocks;
    varying the OUTPUT width would only exercise a different row count. bad_scale=<weight suffix>
    gives that one tensor a scale one block column too wide, so the shape refusal can be driven.
    declare=<quantization_config> writes the declaration a real Quark export carries, so the
    detection-ambiguity refusals can be driven too.
    """
    H = hidden or MX_H
    F = ffn or MX_FFN
    tensors = []

    def add(name, shape, dtype, data):
        tensors.append((name, shape, dtype, data))

    def add_f16(name, shape, fn):
        n = 1
        for d in shape:
            n *= d
        add(name, shape, "F16", b"".join(f16(fn(i)) for i in range(n)))

    def add_mx(name, in_n, out_n):
        codes = [_mx_code(i, j) for j in range(out_n) for i in range(in_n)]      # [out][in]
        packed = bytearray()
        for j in range(out_n):
            for i in range(0, in_n, 2):
                packed.append((codes[j * in_n + i] & 0xF) | ((codes[j * in_n + i + 1] & 0xF) << 4))
        add(name, [out_n, in_n // 2], "U8", bytes(packed))
        blocks = in_n // 32
        # engine#3858 slice 4 review: the refusal for "the weight is XxY (packed) but its scale is not
        # XxZ" is a real guard, and a guard with no case that trips it is an untested branch. One extra
        # block column is the smallest shape error it has to name.
        if bad_scale and name.endswith(bad_scale):
            blocks += 1
        scales = bytes(_mx_e(j, b) for j in range(out_n) for b in range(blocks))
        add(name + "_scale", [out_n, blocks], "U8", scales)

    add_f16("model.embed_tokens.weight", [MX_V, MX_H], lambda i: 0.5)
    pre = "model.layers.0."
    add_f16(pre + "input_layernorm.weight", [H], lambda i: 0.25)
    add_f16(pre + "post_attention_layernorm.weight", [H], lambda i: 0.5)
    add_mx(pre + "self_attn.q_proj.weight", H, H)
    add_mx(pre + "self_attn.k_proj.weight", H, H)
    add_mx(pre + "self_attn.v_proj.weight", H, H)
    add_mx(pre + "self_attn.o_proj.weight", H, H)
    add_f16(pre + "self_attn.q_norm.weight", [H], lambda i: 1.0)
    add_f16(pre + "self_attn.k_norm.weight", [H], lambda i: 1.0)
    add_mx(pre + "mlp.gate_proj.weight", H, F)
    add_mx(pre + "mlp.up_proj.weight", H, F)
    add_mx(pre + "mlp.down_proj.weight", F, H)
    add_f16("model.norm.weight", [H], lambda i: 0.75)
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    vocab = {f"t{i}": i for i in range(8)}
    with open(os.path.join(dirpath, "tokenizer.json"), "w") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1"]},
                   "added_tokens": [{"id": 0, "content": "<|endoftext|>", "special": True}]}, f)
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>",
                   "add_bos_token": False, "chat_template": "{{ messages }}"}, f)
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        conf = {"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 1, "hidden_size": H,
                "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": H,
                "intermediate_size": F, "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
                "max_position_embeddings": 64, "vocab_size": MX_V}
        if declare is not None:
            # engine#3858 slice 4 review: the declaration a Quark export carries about its weight tensors.
            # MXFP4 is detected by shape, and a packed int4 at the same block width has the same shape, so
            # this is the only evidence that separates them.
            conf["quantization_config"] = declare
        json.dump(conf, f)


E2M1_DOUBLED = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
                -0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0]


def e8m0_half(e):
    """ggml_e8m0_to_fp32_half, bit for bit (ggml/src/ggml-impl.h)."""
    bits = (0x00200000 << e) if e < 2 else ((e - 1) << 23)
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def mxfp4_expected_bytes(in_n, out_n):
    """The GGUF tensor bytes, built straight from the Quark layout without decoding anything.

    Block: one E8M0 byte, then 16 bytes where byte t carries element t in its low nibble and element
    t+16 in its high nibble. This is the assertion that can fail: a reader that copies Quark's bytes
    through, or swaps the halves, or takes the high nibble first, produces different bytes here.
    """
    out = bytearray()
    for j in range(out_n):
        for b in range(in_n // 32):
            out.append(_mx_e(j, b))
            for t in range(16):
                lo = _mx_code(b * 32 + t, j) & 0xF
                hi = _mx_code(b * 32 + t + 16, j) & 0xF
                out.append(lo | (hi << 4))
    return bytes(out)


def mxfp4_reference(in_n, out_n):
    """Decoded values in ggml order ([out][in]): doubled E2M1 code times the halved E8M0 scale.

    Doubled/halved is ggml's own convention, which is why -0.0 and 0.0 are distinct bit patterns and
    why e = 0 / e = 0xFF decode to 2^-128 / 2^127 rather than 0 / NaN.
    """
    vals = []
    for j in range(out_n):
        for i in range(in_n):
            vals.append(E2M1_DOUBLED[_mx_code(i, j)] * e8m0_half(_mx_e(j, i // 32)))
    return vals


def f32_bytes(values):
    """Pack with float32 semantics, including overflow to inf.

    The fixture's block 0 carries E8M0 = 0xFF (2^127), so a doubled code of 6 or 12 overflows f32:
    C++ produces inf there, and Python would raise OverflowError instead of producing the same bytes.
    """
    out = bytearray()
    for v in values:
        try:
            out += struct.pack("<f", v)
        except OverflowError:
            out += struct.pack("<f", math.inf if v > 0 else -math.inf)
    return bytes(out)


def bf16_value(raw, index):
    u = struct.unpack("<H", raw[index * 2:index * 2 + 2])[0] << 16
    return struct.unpack("<f", struct.pack("<I", u))[0]


def dequantise_q8_0(raw, n):
    """ggml Q8_0: blocks of 34 bytes -- f16 d, then 32 int8 -- as x = q * d."""
    out = []
    for blk in range(n // 32):
        b = raw[blk * 34:(blk + 1) * 34]
        d = struct.unpack("<e", b[:2])[0]
        out.extend(q * d for q in struct.unpack("<32b", b[2:]))
    return out


# engine#3857 step 2: gpt2 writes nothing the way the other families do. The block stack is h.N, every
# linear is a Conv1D whose weight is [in, out] (so it needs a transpose), the position embedding is a
# tensor of its own, the causal mask is a buffer inside the bias tensor's file, and the tokenizer ships
# as vocab.json + merges.txt with no tokenizer.json at all.
GH, GHEADS, GHD, GL, GFFN, GV, GCTX = 8, 2, 4, 2, 32, 64, 16


def gpt2_checkpoint(dirpath):
    tensors = []

    def add(name, shape, dtype="F16"):
        n = 1
        for d in shape:
            n *= d
        pack = f16 if dtype == "F16" else (lambda v: struct.pack("<f", v))
        tensors.append((name, shape, dtype, b"".join(pack(value(name, i)) for i in range(n))))

    add("wte.weight", [GV, GH])
    add("wpe.weight", [GCTX, GH])
    for b in range(GL):
        p = f"h.{b}."
        add(p + "ln_1.weight", [GH])
        add(p + "ln_1.bias", [GH])
        add(p + "ln_2.weight", [GH])
        add(p + "ln_2.bias", [GH])
        add(p + "attn.c_attn.weight", [GH, 3 * GH])       # Conv1D: [in, out]
        add(p + "attn.c_attn.bias", [3 * GH])
        add(p + "attn.c_proj.weight", [GH, GH])
        add(p + "attn.c_proj.bias", [GH])
        add(p + "mlp.c_fc.weight", [GH, GFFN])
        add(p + "mlp.c_fc.bias", [GFFN])
        add(p + "mlp.c_proj.weight", [GFFN, GH])
        add(p + "mlp.c_proj.bias", [GH])
        # the causal mask: a buffer the reference converter skips by name, with a shape no weight has
        add(p + "attn.bias", [1, 1, GCTX, GCTX])
    add("ln_f.weight", [GH])
    add("ln_f.bias", [GH])
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    # no tokenizer.json: the vocab.json + merges.txt path, which is where gpt2 lives
    vocab = {f"t{i}": i for i in range(GV - 1)}
    vocab["<|endoftext|>"] = GV - 1
    with open(os.path.join(dirpath, "vocab.json"), "w") as f:
        json.dump(vocab, f)
    # only the FIRST line is a comment: the second '#' line is a merge, and dropping it would lose a token
    # pair the reference converter keeps (gpt2's own file has nine '#' lines, eight of them merges).
    with open(os.path.join(dirpath, "merges.txt"), "w") as f:
        f.write("#version: 0.2\na b\n#c d\ne f\n")
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump({"architectures": ["GPT2LMHeadModel"], "n_ctx": GCTX, "n_positions": GCTX,
                   "n_embd": GH, "n_head": GHEADS, "n_layer": GL,
                   "layer_norm_epsilon": 1e-05, "vocab_size": GV,
                   "activation_function": "gelu_new"}, f)
    return tensors


# engine#3857: OPT (facebook/opt-125m's naming). A plain dense transformer -- ordinary [out, in] Linears, a
# LayerNorm (not RMS), learned positions and no rope -- so it is a map entry plus the traits row and ONE
# transform: the reference drops the first two rows of the learned position embedding (conversion/opt.py:44),
# which is written max_position_embeddings + 2 rows to make the offset real.
OH, OHEADS, OL, OFFN, OV, OPOS = 64, 4, 1, 32, 32, 16


def opt_value(name, i):
    """Distinct, exact-in-f16 per tensor, so a wrong row or a wrong width shows in a value check."""
    if "embed_positions" in name:
        return float(i) / 64.0          # row-major over (n_pos + 2) rows: row r is r/64 .. r/64 + 63/64
    if "bias" in name:
        return 0.0
    if "norm" in name:
        return 1.0
    return 0.0625


# engine#3857 slice 14: gpt-oss. Experts are STACKED on disk ([E, ...]) and gate/up are fused into one
# interleaved tensor, so this is the first family whose tensors the map cannot name on its own.
OSH, OSHEADS, OSKV, OSHD = 16, 2, 1, 8
OSFF, OSE, OSV = 8, 2, 6


# engine#3857 slice 15: Qwen3.5-MoE. A hybrid -- one linear-attention layer, one full-attention layer -- whose
# linear layers carry a V-head order ggml does not use (grouped -> tiled), and whose experts are stacked with
# gate/up fused into one tensor split into CONTIGUOUS halves on dim -2.
Q5H, Q5HEADS, Q5KV, Q5HD = 16, 2, 1, 8
Q5FF, Q5E, Q5V = 8, 2, 6
# K=2, V=4 -- deliberately NOT 1:2. With one K head the grouped->tiled permutation is the IDENTITY
# (0,1,2,...), so the V-head arms below would compare a reorder against itself and pass whether the
# converter permuted or not. 2:4 gives [0,2,1,3], a permutation no no-op can imitate.
Q5KHEADS, Q5VHEADS, Q5KDIM, Q5VDIM = 2, 4, 4, 4
Q5KS = 4                               # the depthwise conv's kernel width (HF nn.Conv1d [conv_dim, 1, k])


def qwen35moe_checkpoint(dirpath, equal_heads=False, wrapper=False, tower=0, vheads_override=None):
    tensors = []
    vheads = Q5KHEADS if equal_heads else (Q5VHEADS if vheads_override is None else vheads_override)

    def add(name, shape):
        n = 1
        for d in shape:
            n *= d
        tensors.append((name, shape, "F32", b"".join(struct.pack("<f", value(name, i)) for i in range(n))))

    for b in range(2):
        p = f"model.layers.{b}."
        add(p + "input_layernorm.weight", [Q5H])
        add(p + "post_attention_layernorm.weight", [Q5H])
        if b == 0:                       # the linear-attention layer
            qkv = 2 * Q5KHEADS * Q5KDIM + vheads * Q5VDIM
            add(p + "linear_attn.in_proj_qkv.weight", [qkv, Q5H])
            add(p + "linear_attn.in_proj_z.weight", [vheads * Q5VDIM, Q5H])
            add(p + "linear_attn.in_proj_a.weight", [vheads, Q5H])
            add(p + "linear_attn.in_proj_b.weight", [vheads, Q5H])
            add(p + "linear_attn.out_proj.weight", [Q5H, vheads * Q5VDIM])
            add(p + "linear_attn.A_log", [vheads])
            # NB: the pin spells that projection `linear_attn.dt_proj` (`tensor_mapping.py:1108`, "qwen3next"),
            # so a fixture that invented `dt_bias` was refused BY NAME -- the refusal working. Both are present
            # here so the dt_proj and conv1d reorder branches are actually reached and asserted, rather than
            # merely described. `conv1d` is HF nn.Conv1d: [conv_dim, 1, kernel], conv_dim = 2*n_k*k_dim + n_v*v_dim.
            add(p + "linear_attn.dt_proj.weight", [vheads, Q5H])
            add(p + "linear_attn.dt_proj.bias", [vheads])
            add(p + "linear_attn.conv1d.weight", [2 * Q5KHEADS * Q5KDIM + vheads * Q5VDIM, 1, Q5KS])
        else:                            # the full-attention layer
            for proj, width in (("q_proj", Q5HEADS * Q5HD), ("k_proj", Q5KV * Q5HD),
                                ("v_proj", Q5KV * Q5HD), ("o_proj", Q5H)):
                add(p + f"self_attn.{proj}.weight", [width, Q5H])
        add(p + "mlp.router.weight", [Q5E, Q5H])
        add(p + "mlp.experts.gate_up_proj", [Q5E, 2 * Q5FF, Q5H])   # [E, 2*ff, n_embd]
        add(p + "mlp.experts.down_proj", [Q5E, Q5H, Q5FF])          # [E, n_embd, ff]
    add("model.embed_tokens.weight", [Q5V, Q5H])
    add("model.norm.weight", [Q5H])
    add("lm_head.weight", [Q5V, Q5H])
    # BACKLOG 12-12 (hermes-3858): a `…ForConditionalGeneration` wrapper bolts a vision tower onto the same text
    # model. `tower` adds that many `model.visual.*` tensors; the converter must drop them by prefix and count them,
    # not refuse the checkpoint (or, worse, shuffle them into the text map).
    for i in range(tower):
        add(f"model.visual.blocks.{i}.attn.qkv.weight", [4, 1])
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    vocab = {f"t{i}": i for i in range(Q5V - 1)}
    vocab["<|endoftext|>"] = Q5V - 1
    with open(os.path.join(dirpath, "tokenizer.json"), "w") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1", "t1 t2"]},
                   "added_tokens": [{"id": Q5V - 1, "content": "<|endoftext|>", "special": True}]}, f)
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": None, "eos_token": "<|endoftext|>", "add_bos_token": False}, f)
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump({"architectures": ["Qwen3_5MoeForConditionalGeneration" if wrapper else "Qwen3_5MoeForCausalLM"],
                   "model_type": "qwen3_5_moe",
                   "num_hidden_layers": 2, "hidden_size": Q5H, "num_attention_heads": Q5HEADS,
                   "num_key_value_heads": Q5KV, "head_dim": Q5HD, "intermediate_size": Q5FF,
                   "moe_intermediate_size": Q5FF, "num_experts": Q5E, "num_experts_per_tok": 1,
                   "linear_num_key_heads": Q5KHEADS, "linear_num_value_heads": vheads,
                   "linear_key_head_dim": Q5KDIM, "linear_value_head_dim": Q5VDIM,
                   "rms_norm_eps": 1e-6, "max_position_embeddings": 64, "vocab_size": Q5V,
                   "eos_token_id": Q5V - 1, "tie_word_embeddings": False,
                   "layer_types": ["linear_attention", "full_attention"],
                   "rope_parameters": {"rope_theta": 10000000.0, "mrope_section": [2, 2, 2, 2]}}, f)


def qwen35moe_packed_checkpoint(dirpath):
    """The same architecture with `linear_attn.in_proj_qkv` packed MXFP4-style: `...weight` U8
    [out, in/2] plus `...weight_scale` U8 [out, in/32]. Hidden is 32 so the 32-wide blocks are whole.

    This exists because the packed branches recognise themselves from the TENSOR, not from the map
    (`app/hf2gguf.cpp:1710`, `:2289`), and the MXFP4 branch `continue`s at `:2313` -- BEFORE the
    V-head permutation at `:2373`. The reference handles that case with a second implementation that
    permutes codes AND scales on the 16-column grid (`conversion/qwen.py:520-560`). Until that is
    ported the converter must refuse it: the shape is valid, so a silently un-reordered tensor is a
    wrong model that loads.
    """
    H, KH, VH, KD, VD = 32, 2, 4, 4, 4
    FF, NE, V = 16, 2, 6
    qkv_rows = 2 * KH * KD + VH * VD
    tensors = []

    def f32(name, shape):
        n = 1
        for d in shape:
            n *= d
        tensors.append((name, shape, "F32", b"".join(struct.pack("<f", 0.5) for _ in range(n))))

    def u8(name, shape):
        n = 1
        for d in shape:
            n *= d
        tensors.append((name, shape, "U8", bytes((i * 37 + 11) & 0xFF for i in range(n))))

    p = "model.layers.0."
    f32(p + "input_layernorm.weight", [H])
    f32(p + "post_attention_layernorm.weight", [H])
    u8(p + "linear_attn.in_proj_qkv.weight", [qkv_rows, H // 2])
    u8(p + "linear_attn.in_proj_qkv.weight_scale", [qkv_rows, H // 32])
    f32(p + "linear_attn.in_proj_z.weight", [VH * VD, H])
    f32(p + "linear_attn.in_proj_a.weight", [VH, H])
    f32(p + "linear_attn.in_proj_b.weight", [VH, H])
    f32(p + "linear_attn.out_proj.weight", [H, VH * VD])
    f32(p + "linear_attn.A_log", [VH])
    f32(p + "linear_attn.dt_proj.weight", [VH, H])
    f32(p + "linear_attn.dt_proj.bias", [VH])
    f32(p + "linear_attn.conv1d.weight", [2 * KH * KD + VH * VD, 1, 4])
    p2 = "model.layers.1."
    f32(p2 + "input_layernorm.weight", [H])
    f32(p2 + "post_attention_layernorm.weight", [H])
    for proj, w in (("q_proj", 2 * 8), ("k_proj", 8), ("v_proj", 8), ("o_proj", H)):
        f32(p2 + f"self_attn.{proj}.weight", [w, H])
    for b in range(2):
        q = f"model.layers.{b}."
        f32(q + "mlp.router.weight", [NE, H])
        f32(q + "mlp.experts.gate_up_proj", [NE, 2 * FF, H])
        f32(q + "mlp.experts.down_proj", [NE, H, FF])
    f32("model.embed_tokens.weight", [V, H])
    f32("model.norm.weight", [H])
    f32("lm_head.weight", [V, H])
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    vocab = {f"t{i}": i for i in range(V - 1)}
    vocab["<|endoftext|>"] = V - 1
    with open(os.path.join(dirpath, "tokenizer.json"), "w") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1"]},
                   "added_tokens": [{"id": V - 1, "content": "<|endoftext|>", "special": True}]}, f)
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": None, "eos_token": "<|endoftext|>", "add_bos_token": False}, f)
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump({"architectures": ["Qwen3_5MoeForCausalLM"], "model_type": "qwen3_5_moe",
                   "num_hidden_layers": 2, "hidden_size": H, "num_attention_heads": 2,
                   "num_key_value_heads": 1, "head_dim": 8, "intermediate_size": FF,
                   "moe_intermediate_size": FF, "num_experts": NE, "num_experts_per_tok": 1,
                   "linear_num_key_heads": KH, "linear_num_value_heads": VH,
                   "linear_key_head_dim": KD, "linear_value_head_dim": VD,
                   "rms_norm_eps": 1e-6, "max_position_embeddings": 64, "vocab_size": V,
                   "eos_token_id": V - 1, "tie_word_embeddings": False,
                   "layer_types": ["linear_attention", "full_attention"],
                   "rope_parameters": {"rope_theta": 10000000.0, "mrope_section": [2, 2, 2, 2]}}, f)


def gptoss_mxfp4_checkpoint(dirpath, hidden=64, ff=32, ne=2):
    """The PUBLISHED layout: experts as MXFP4 `*_blocks` (uint8, [E, n, m/32, 16]) + `*_scales`
    (uint8, [E, n, m/32]), one E8M0 scale per 32 values -- what gpt-oss-20b/120b actually ship, as
    opposed to the exact-dtype tensors the other gptoss fixture uses. Biases stay exact-dtype.
    """
    groups = hidden // 32
    tensors = []

    def f32(name, shape):
        n = 1
        for d in shape:
            n *= d
        tensors.append((name, shape, "F32", b"".join(struct.pack("<f", value(name, i)) for i in range(n))))

    def u8(name, shape):
        n = 1
        for d in shape:
            n *= d
        # distinct bytes, and every nibble position different, so a transposed or double-interleaved
        # write cannot pass by coincidence
        tensors.append((name, shape, "U8", bytes((i * 37 + 11) & 0xFF for i in range(n))))

    p = "model.layers.0."
    f32(p + "input_layernorm.weight", [hidden])
    f32(p + "post_attention_layernorm.weight", [hidden])
    for proj, width in (("q_proj", 2 * 8), ("k_proj", 8), ("v_proj", 8), ("o_proj", hidden)):
        f32(p + f"self_attn.{proj}.weight", [width, 2 * 8 if proj == "o_proj" else hidden])
        f32(p + f"self_attn.{proj}.bias", [width])
    f32(p + "self_attn.sinks", [2])
    f32(p + "mlp.router.weight", [ne, hidden])
    f32(p + "mlp.router.bias", [ne])
    u8(p + "mlp.experts.gate_up_proj_blocks", [ne, 2 * ff, groups, 16])
    u8(p + "mlp.experts.gate_up_proj_scales", [ne, 2 * ff, groups])
    f32(p + "mlp.experts.gate_up_proj_bias", [ne, 2 * ff])
    u8(p + "mlp.experts.down_proj_blocks", [ne, hidden, ff // 32, 16])
    u8(p + "mlp.experts.down_proj_scales", [ne, hidden, ff // 32])
    f32(p + "mlp.experts.down_proj_bias", [ne, hidden])
    f32("model.embed_tokens.weight", [6, hidden])
    f32("model.norm.weight", [hidden])
    f32("lm_head.weight", [6, hidden])
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    vocab = {f"t{i}": i for i in range(5)}
    vocab["<|endoftext|>"] = 5
    with open(os.path.join(dirpath, "tokenizer.json"), "w") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1", "t1 t2"]},
                   "added_tokens": [{"id": 5, "content": "<|endoftext|>", "special": True}]}, f)
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": None, "eos_token": "<|endoftext|>", "add_bos_token": False}, f)
    yarn = {"beta_fast": 32.0, "beta_slow": 1.0, "factor": 32.0,
            "original_max_position_embeddings": 64, "rope_type": "yarn", "truncate": False}
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump({"architectures": ["GptOssForCausalLM"], "model_type": "gpt_oss",
                   "num_hidden_layers": 1, "hidden_size": hidden, "num_attention_heads": 2,
                   "num_key_value_heads": 1, "head_dim": 8, "intermediate_size": ff,
                   "num_local_experts": ne, "num_experts_per_tok": 1, "attention_bias": True,
                   "sliding_window": 4, "layer_types": ["sliding_attention"], "rms_norm_eps": 1e-5,
                   "max_position_embeddings": 64, "vocab_size": 6, "eos_token_id": 5,
                   "tie_word_embeddings": False, "rope_theta": 150000.0, "rope_scaling": yarn,
                   "rope_parameters": None,
                   "quantization_config": {"quant_method": "mxfp4"}}, f)


def raw_safetensors_bytes(path, name):
    """One tensor's raw bytes out of a .safetensors file, whatever its dtype."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        start, end = head[name]["data_offsets"]
        f.seek(8 + n + start)
        return f.read(end - start)


def mx_block_file_bytes(codes16, scale):
    """The 17 bytes this converter's writer emits for one 32-value block.

    Mirrors hf2gguf.cpp:2594-2601 -- and that transform was measured byte-identical to the reference's
    `transform_nibble_layout`, which is why gpt-oss's codes can go in untouched.
    """
    out = [scale]
    for t in range(16):
        q1, q2 = codes16[t // 2], codes16[t // 2 + 8]
        shift = 4 * (t & 1)
        out.append(((q1 >> shift) & 0xF) | (((q2 >> shift) & 0xF) << 4))
    return bytes(out)


def gptoss_checkpoint(dirpath, drop_sinks=False, twice_ff=False, hidden=OSH, ff=OSFF, resaved=False):
    tensors = []
    OSH, OSFF = hidden, ff   # local shadow: the 32-wide variant needs a Q8_0-legal input width

    def add(name, shape):
        n = 1
        for d in shape:
            n *= d
        tensors.append((name, shape, "F32", b"".join(struct.pack("<f", value(name, i)) for i in range(n))))

    p = "model.layers.0."
    add(p + "input_layernorm.weight", [OSH])
    add(p + "post_attention_layernorm.weight", [OSH])
    for proj, width in (("q_proj", OSHEADS * OSHD), ("k_proj", OSKV * OSHD),
                        ("v_proj", OSKV * OSHD), ("o_proj", OSH)):
        add(p + f"self_attn.{proj}.weight", [width, OSH])
        add(p + f"self_attn.{proj}.bias", [width])
    if not drop_sinks:
        add(p + "self_attn.sinks", [OSHEADS])
    add(p + "mlp.router.weight", [OSE, OSH])
    add(p + "mlp.router.bias", [OSE])
    # the interleave: [E, hidden, 2*ff] with gate at the even slots and up at the odd ones
    add(p + "mlp.experts.gate_up_proj", [OSE, OSH, (2 if not twice_ff else 4) * OSFF])
    add(p + "mlp.experts.gate_up_proj_bias", [OSE, (2 if not twice_ff else 4) * OSFF])
    add(p + "mlp.experts.down_proj", [OSE, OSFF, OSH])
    add(p + "mlp.experts.down_proj_bias", [OSE, OSH])
    add("model.embed_tokens.weight", [OSV, OSH])
    add("model.norm.weight", [OSH])
    add("lm_head.weight", [OSV, OSH])
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    vocab = {f"t{i}": i for i in range(OSV - 1)}
    vocab["<|endoftext|>"] = OSV - 1
    with open(os.path.join(dirpath, "tokenizer.json"), "w") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1", "t1 t2"]},
                   "added_tokens": [{"id": OSV - 1, "content": "<|endoftext|>", "special": True}]}, f)
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": None, "eos_token": "<|endoftext|>", "add_bos_token": False}, f)
    # The PUBLISHED shape (measured on openai/gpt-oss-20b/config.json, shrunk): experts-only MLP, a
    # TOP-LEVEL rope_theta and a `rope_scaling` object, with `rope_parameters` absent. `resaved=True` writes
    # the transformers-5.x re-save instead, which nests the same fields under `rope_parameters` and drops
    # the top-level theta -- that is the shape hf-internal-testing's tiny checkpoint carries, and the
    # converter has to read both, but the published one is the one a user's file has.
    yarn = {"beta_fast": 32.0, "beta_slow": 1.0, "factor": 32.0,
            "original_max_position_embeddings": 64, "rope_type": "yarn", "truncate": False}
    cfg = {"architectures": ["GptOssForCausalLM"], "model_type": "gpt_oss",
           "num_hidden_layers": 1, "hidden_size": OSH, "num_attention_heads": OSHEADS,
           "num_key_value_heads": OSKV, "head_dim": OSHD, "intermediate_size": OSFF,
           "num_local_experts": OSE, "num_experts_per_tok": 1, "attention_bias": True,
           "sliding_window": 4, "layer_types": ["sliding_attention"],
           "rms_norm_eps": 1e-5, "max_position_embeddings": 64, "vocab_size": OSV,
           "eos_token_id": OSV - 1, "tie_word_embeddings": False}
    if resaved:
        cfg["rope_parameters"] = dict(yarn, rope_theta=150000.0)
    else:
        cfg["rope_theta"] = 150000.0
        cfg["rope_scaling"] = yarn
        cfg["rope_parameters"] = None
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump(cfg, f)


def opt_checkpoint(dirpath, drop_eps=False):
    tensors = []

    def add(name, shape, dtype="F16"):
        n = 1
        for d in shape:
            n *= d
        pack = f16 if dtype == "F16" else (lambda v: struct.pack("<f", v))
        tensors.append((name, shape, dtype, b"".join(pack(opt_value(name, i)) for i in range(n))))

    add("model.decoder.embed_tokens.weight", [OV, OH])
    add("model.decoder.embed_positions.weight", [OPOS + 2, OH])      # two padding rows, as OPT ships them
    add("model.decoder.final_layer_norm.weight", [OH])
    add("model.decoder.final_layer_norm.bias", [OH])
    for b in range(OL):
        pp = f"model.decoder.layers.{b}."
        for proj, rows in (("q_proj", OH), ("k_proj", OH), ("v_proj", OH), ("out_proj", OH)):
            add(pp + f"self_attn.{proj}.weight", [rows, OH])
            add(pp + f"self_attn.{proj}.bias", [rows])
        add(pp + "self_attn_layer_norm.weight", [OH])
        add(pp + "self_attn_layer_norm.bias", [OH])
        add(pp + "fc1.weight", [OFFN, OH])
        add(pp + "fc1.bias", [OFFN])
        add(pp + "fc2.weight", [OH, OFFN])
        add(pp + "fc2.bias", [OH])
        add(pp + "final_layer_norm.weight", [OH])
        add(pp + "final_layer_norm.bias", [OH])
    write_safetensors(os.path.join(dirpath, "model.safetensors"), tensors)

    vocab = {f"t{i}": i for i in range(OV - 1)}
    vocab["<|endoftext|>"] = OV - 1
    with open(os.path.join(dirpath, "vocab.json"), "w") as f:
        json.dump(vocab, f)
    with open(os.path.join(dirpath, "merges.txt"), "w") as f:
        f.write("#version: 0.2\nt0 t1\n")
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump({"architectures": ["OPTForCausalLM"], "hidden_size": OH, "ffn_dim": OFFN,
                   "layer_norm_eps" if not drop_eps else "_unused_eps": 1e-05,
                   "num_hidden_layers": OL, "num_attention_heads": OHEADS,
                   "max_position_embeddings": OPOS, "vocab_size": OV,
                   "word_embed_proj_dim": OH, "layer_norm_eps": 1e-05,
                   "activation_function": "relu", "tie_word_embeddings": True}, f)


def run(binary, args):
    return subprocess.run([binary, "convert-hf", *args], capture_output=True, text=True)


def check_alias(binary, checkpoint_dir, reference, alias, gguf_arch, *, model_type=None, args=()):
    """An alias of the same tiny checkpoint must preserve GGUF metadata and every tensor byte."""
    with tempfile.TemporaryDirectory() as tmp:
        # Preserve the basename because it becomes general.name. The source fixture stays unchanged.
        clone = os.path.join(tmp, os.path.basename(checkpoint_dir))
        shutil.copytree(checkpoint_dir, clone)
        config = os.path.join(clone, "config.json")
        with open(config) as f:
            cfg = json.load(f)
        cfg["architectures"] = [alias]
        if model_type is not None:
            cfg["model_type"] = model_type
        with open(config, "w") as f:
            json.dump(cfg, f)
        out = os.path.join(tmp, "alias.gguf")
        result = run(binary, [clone, "--out", out, *args])
        check(result.returncode == 0, f"{alias} converts", result.stderr.strip())
        if result.returncode == 0:
            fields = read(out)[0]
            same(fields.get("general.architecture"), gguf_arch, f"{alias} selects {gguf_arch}")
            with open(reference, "rb") as expected, open(out, "rb") as actual:
                check(actual.read() == expected.read(), f"{alias} preserves the complete GGUF")


def read(path):
    r = gguf.GGUFReader(path)
    fields = {}
    for key, f in r.fields.items():
        try:
            v = f.contents()
            fields[key] = [x if isinstance(x, str) else x.decode("utf-8", "replace") if isinstance(x, bytes)
                           else int(x) for x in v] if isinstance(v, (list, tuple)) else v
        except Exception:
            fields[key] = None
    tensors = {t.name: t for t in r.tensors}
    return fields, tensors


def kv_types(path):
    """{key: [GGUFValueType]} for every metadata key in a file.

    The type is the loader's business, not gguf-py's: llama.cpp refuses u64 hparams (`key qwen3.context_length
    has wrong type u64 but expected type u32`) and a U32 token_type array (`invalid gguf type for
    tokenizer.ggml.token_type`). Both were written that way once, and comparing tensor bytes against
    convert_hf_to_gguf.py did not catch either -- the container is what failed to load.
    """
    return {key: [int(t) for t in f.types] for key, f in gguf.GGUFReader(path).fields.items()}


# engine#3858 review: an oracle row that does not share the reader's assumptions at all. It decodes
# two PUBLISHED checkpoints (AutoAWQ's and AutoGPTQ's own Qwen2.5-0.5B exports) and compares each
# dequantised tensor with the model's fp16 parent by cosine -- a wrong nibble order or a wrong zero
# point lands at 0.2-0.9, an honest int4 file at 0.98-0.99.
#
# It needs ~1.9 GB of checkpoints, so it runs only when they are there:
#   HF2GGUF_ORACLE=/path/with/{awq,gptq,parent}/
ORACLE_STRIDE = 37          # a correlation does not need every element; a wrong map shows on a sample


ORACLE_FLOOR = 0.95


def safetensors_names(path):
    """The tensor names in a safetensors header, without touching the data (headers are metadata only)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return set(json.loads(f.read(n)).keys())


def read_safetensors_tensor(path, name):
    """One tensor out of a .safetensors file as f32 (F16/BF16/F32 only), by header offset."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        meta = head.get(name)
        if meta is None:
            return None
        start, end = meta["data_offsets"]
        f.seek(8 + n + start)
        raw = f.read(end - start)
    dt = meta["dtype"]
    if dt == "F32":
        return [struct.unpack("<f", raw[i:i + 4])[0] for i in range(0, len(raw), 4)]
    if dt == "F16":
        return [struct.unpack("<e", raw[i:i + 2])[0] for i in range(0, len(raw), 2)]
    if dt == "BF16":
        return [struct.unpack("<f", struct.pack("<I", struct.unpack("<H", raw[i:i + 2])[0] << 16))[0]
                for i in range(0, len(raw), 2)]
    return None


def cosine(a, b):
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    return dot / (na ** 0.5 * nb ** 0.5) if na > 0 and nb > 0 else 0.0


def oracle_rows(binary, tmp):
    root = os.environ.get("HF2GGUF_ORACLE")
    if not root:
        print("SKIP hf2gguf oracle: set HF2GGUF_ORACLE=<dir with awq/ gptq/ parent/> to decode the "
              "published Qwen2.5-0.5B AWQ and GPTQ checkpoints against their fp16 parent")
        return
    parent_dir = os.path.join(root, "parent")
    parent_file = os.path.join(parent_dir, "model.safetensors")
    # The MLP and o_proj are the tensors an int4 file tracks faithfully (0.985-0.994 measured on both
    # families). q/k/v sit lower (0.886-0.930 measured) because AWQ's smoothing factor is folded into
    # the neighbouring op and never appears in the checkpoint's own weights, so a floor on them would
    # be measuring the exporter's choice, not this reader. A packing bug lands at 0.2-0.5 on ALL of
    # these, which is what the row is for.
    probes = [("blk.0.ffn_down.weight", "model.layers.0.mlp.down_proj.weight"),
              ("blk.0.ffn_gate.weight", "model.layers.0.mlp.gate_proj.weight"),
              ("blk.0.attn_output.weight", "model.layers.0.self_attn.o_proj.weight")]
    for family in ("awq", "gptq"):
        src = os.path.join(root, family)
        if not os.path.isdir(src):
            print(f"SKIP hf2gguf oracle {family}: no {src}")
            continue
        out = os.path.join(tmp, f"oracle-{family}.gguf")
        res = run(binary, [src, "--out", out, "--dtype", "f32"])
        check(res.returncode == 0, f"oracle: the published {family} checkpoint converts (rc 0)", res.stderr.strip())
        if res.returncode != 0:
            continue
        _f, tt = read(out)
        for gname, hfname in probes:
            if gname not in tt:
                continue
            got = [struct.unpack("<f", bytes(memoryview(tt[gname].data))[k * 4:k * 4 + 4])[0]
                   for k in range(0, min(len(tt[gname].data) // 4, 4_000_000), ORACLE_STRIDE)]
            want = read_safetensors_tensor(parent_file, hfname)
            if want is None:
                print(f"SKIP hf2gguf oracle {family}: {hfname} not in the parent")
                continue
            want = want[::ORACLE_STRIDE][:len(got)]
            c = cosine(got, want)
            # print the number whether it passes or not: a green line alone cannot show whether the row
            # is measuring the packing or agreeing with the reader.
            print(f"     {family} {gname:24s} cosine {c:.4f} against the fp16 parent")
            check(c >= ORACLE_FLOOR,
                  f"oracle: {family} {gname} tracks its fp16 parent (cosine >= {ORACLE_FLOOR})", f"cosine {c:.3f}")


def check_llama_qk(binary):
    # conversion/llama.py LlamaModel.permute reshapes [heads, 2, d/2, ...] then swaps axes 1 and 2.
    # d=2 is identity and d=4 is self-inverse. Use d=8 with a rectangular GQA key and distinct rows.
    order = [0, 4, 1, 5, 2, 6, 3, 7]
    tensors, expected = [], {}
    for block, suffix in [(0, ""), (1, "_no_perm")]:
        for proj, heads in [("q", 4), ("k", 2), ("v", 2)]:
            if suffix and proj == "v":
                continue
            src = f"model.layers.{block}.self_attn.{proj}_proj{suffix}"
            dst = f"blk.{block}.attn_{proj}"
            rows = heads * 8
            perm = list(range(rows)) if suffix or proj == "v" else [8 * h + j for h in range(heads) for j in order]
            for kind, shape, width in [("weight", [rows, 32], 32), ("bias", [rows], 1)]:
                data = [b"".join(f16(r * width + c) for c in range(width)) for r in range(rows)]
                tensors.append((src + "." + kind, shape, "F16", b"".join(data)))
                expected[dst + "." + kind] = b"".join(data[r] for r in perm)

    # Unit FP8 codes make the row scale directly observable in the decoded key.
    k = "model.layers.2.self_attn.k_proj"
    tensors.append((k + ".weight", [16, 32], "F8_E4M3", bytes([0x38]) * 512))
    tensors.append((k + ".weight_scale", [16], "F32", struct.pack("<16f", *range(1, 17))))
    expected["blk.2.attn_k.weight"] = b"".join(bf16(8 * h + j + 1) * 32 for h in range(2) for j in order)

    # One MXFP4 block per row. Both its scale and repeated nibble change with the source row.
    q = "model.layers.2.self_attn.q_proj"
    codes = [bytes([0x11 * (1 + r % 6)]) * 16 for r in range(32)]
    scales = [123 + r % 8 for r in range(32)]
    tensors.append((q + ".weight", [32, 16], "U8", b"".join(codes)))
    tensors.append((q + ".weight_scale", [32, 1], "U8", bytes(scales)))
    indices = [8 * h + j for h in range(4) for j in order]
    packed = b"".join(bytes([scales[r]]) + codes[r] for r in indices)
    expected["blk.2.attn_q.weight"] = b"".join(
        bf16(E2M1[1 + r % 6] * 2.0 ** (scales[r] - 127)) * 32 for r in indices)

    for arch in ("LlamaForCausalLM", "MistralForCausalLM"):
        with tempfile.TemporaryDirectory() as ck:
            _write_min_checkpoint(ck, tensors, 32, 8, layers=3)
            config_path = os.path.join(ck, "config.json")
            with open(config_path) as f:
                cfg = json.load(f)
            cfg.update(architectures=[arch], num_attention_heads=4, num_key_value_heads=2, head_dim=8)
            with open(config_path, "w") as f:
                json.dump(cfg, f)
            out = os.path.join(ck, "qk.gguf")
            result = run(binary, [ck, "--out", out, "--dtype", "same"])
            check(result.returncode == 0, f"{arch} Q/K conversion", result.stderr)
            if result.returncode == 0:
                _, written = read(out)
                for name, want in expected.items():
                    check(name in written and written[name].data.tobytes() == want, f"{arch} row order {name}")
            packed_out = os.path.join(ck, "packed.gguf")
            result = run(binary, [ck, "--out", packed_out, "--quant", "mxfp4"])
            check(result.returncode == 0, f"{arch} packed Q/K conversion", result.stderr)
            if result.returncode == 0:
                _, written = read(packed_out)
                check(written["blk.2.attn_q.weight"].data.tobytes() == packed, f"{arch} packed Q codes and scales")


def main():
    if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help"):
        # tools/ci/tool_help_check.py asks every CLI for --help; a flag that lands in argv[1] must not
        # become a filename (that is exactly the FileNotFoundError: '--help' it exists to catch).
        print("usage: hf2gguf_convert_test.py <path to 1bit>")
        print("  converts a tiny checkpoint with `1bit convert-hf` and compares the result with gguf-py")
        return 0
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <path to 1bit>", file=sys.stderr)
        return 2
    binary = sys.argv[1]
    check_llama_qk(binary)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "tiny-qwen3")
        os.makedirs(ckpt)
        written = checkpoint(ckpt)
        out = os.path.join(tmp, "tiny.gguf")
        res = run(binary, [ckpt, "--out", out])
        check(res.returncode == 0, "a qwen3 checkpoint converts (rc 0)", res.stderr.strip())
        if res.returncode != 0:
            return 1
        # engine#3857: the write lands in <out>.tmp and is renamed only when the whole file is on disk, so a
        # conversion that dies half way cannot leave a plausible-looking GGUF behind; and --quant auto keeps the
        # exact dtype when the directory has room for it.
        same(glob.glob(glob.escape(out) + ".tmp*"), [], "no .tmp is left beside a finished conversion")
        auto_out = os.path.join(tmp, "tiny-auto.gguf")
        res_auto = run(binary, [ckpt, "--out", auto_out, "--quant", "auto"])
        check(res_auto.returncode == 0, "--quant auto converts (rc 0)", res_auto.stderr.strip())
        if res_auto.returncode == 0:
            same(read(auto_out)[0].get("general.file_type"), 32,
                 "--quant auto keeps the exact dtype when the directory has room")

        fields, tensors = read(out)

        # types, not just values: the two defects a byte-for-byte tensor compare could not see
        types = kv_types(out)
        u32 = [int(gguf.GGUFValueType.UINT32)]
        for key in ("block_count", "context_length", "embedding_length", "feed_forward_length", "vocab_size"):
            same(types.get(f"qwen3.{key}"), u32, f"qwen3.{key} is u32 (u64 is refused by the loader)")
        same(types.get("tokenizer.ggml.token_type"),
             [int(gguf.GGUFValueType.ARRAY), int(gguf.GGUFValueType.INT32)],
             "tokenizer.ggml.token_type is i32[] (u32[] is refused by the loader)")

        # metadata: the container, the shape and the tokenizer
        same(fields.get("general.architecture"), "qwen3", "general.architecture is qwen3")
        same(fields.get("general.file_type"), 32, "general.file_type is bf16")
        for key, want in (("block_count", L), ("embedding_length", H), ("feed_forward_length", FFN),
                          ("attention.head_count", HEADS), ("attention.head_count_kv", KV),
                          ("attention.key_length", HD), ("attention.value_length", HD),
                          ("context_length", CTX), ("vocab_size", V)):
            same(fields.get(f"qwen3.{key}"), want, f"qwen3.{key} is {want}")
        same(fields.get("qwen3.rope.freq_base"), 10000.0, "qwen3.rope.freq_base is 10000")
        same(fields.get("tokenizer.ggml.model"), "gpt2", "tokenizer.ggml.model is gpt2")
        same(fields.get("tokenizer.ggml.pre"), "qwen2", "tokenizer.ggml.pre is qwen2")
        same(len(fields.get("tokenizer.ggml.tokens") or []), V, "the token table has every id")
        same(fields.get("tokenizer.ggml.bos_token_id"), V - 3, "bos id from config/tokenizer_config")
        same(fields.get("tokenizer.ggml.eos_token_id"), V - 1, "eos id from config/tokenizer_config")
        same(fields.get("tokenizer.ggml.add_bos_token"), False, "add_bos_token follows tokenizer_config")
        same(fields.get("tokenizer.chat_template"), "{{ messages }}", "the chat template travels")
        types = fields.get("tokenizer.ggml.token_type") or []
        same(types[V - 3], 3, "a special added token is CONTROL")
        same(types[V - 2], 3, "an <|...|> added token is CONTROL even when marked not special")
        same(fields.get("tokenizer.ggml.merges"), ["t0 t1", "t2 t3"], "merges travel")

        # engine#3857 phase 3: a MoE checkpoint ships one tensor per expert; the converter stacks them into the one
        # 3-D tensor per projection GGUF stores, and writes the three expert hparams.
        mo = os.path.join(tmp, "tiny-qwen3moe")
        os.makedirs(mo)
        moe_ff = FFN * 2   # deliberately != intermediate_size, so ff and moe_ff cannot be confused
        written_moe = checkpoint(mo, arch="Qwen3MoeForCausalLM", experts=2, moe_ffn=moe_ff)
        moout = os.path.join(tmp, "tiny-moe.gguf")
        rm = run(binary, [mo, "--out", moout])
        check(rm.returncode == 0, "a qwen3moe checkpoint converts (rc 0)", rm.stderr.strip())
        if rm.returncode == 0:
            fm, tm = read(moout)
            same(fm.get("general.architecture"), "qwen3moe", "general.architecture is qwen3moe")
            same(fm.get("qwen3moe.expert_count"), 2, "qwen3moe.expert_count is the checkpoint's 2")
            same(fm.get("qwen3moe.expert_used_count"), 2, "qwen3moe.expert_used_count travels")
            same(fm.get("qwen3moe.expert_feed_forward_length"), moe_ff, "qwen3moe.expert_feed_forward_length travels")
            check("blk.0.ffn_gate_exps.weight" in tm, "the experts are stacked into blk.0.ffn_gate_exps (the name the fork's table uses)")
            same(tuple(int(x) for x in tm["blk.0.ffn_down_exps.weight"].shape), (moe_ff, H, 2),
                 "ffn_down_exps is (ff, hidden, n_expert) in ggml's order")
            check("blk.0.ffn_gate_inp.weight" in tm, "the router keeps its own name")
            same(len([n for n in tm if "experts." in n]), 0, "no per-expert name survives into the GGUF")
            # order, not just shape: the first expert's bytes come first and the last expert's last
            src_moe = dict(((n, d) for n, _s, _d, d in written_moe))
            import numpy as np
            # experts are the slowest axis, so plane `e` of the stacked payload is expert e
            stack = np.asarray(tm["blk.0.ffn_down_exps.weight"].data)
            if stack.dtype == np.uint8:   # bf16 arrives as raw bytes
                vals = (np.frombuffer(stack.tobytes(), dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                vals = np.frombuffer(stack.tobytes(), dtype=np.float16).astype(np.float32)
            vals = vals.reshape(2, moe_ff, H)
            for e in (0, 1):
                want = np.frombuffer(src_moe[f"model.layers.0.mlp.experts.{e}.down_proj.weight"],
                                     dtype=np.float16).astype(np.float32).reshape(moe_ff, H)
                same((np.array_equal(vals[e], want)), True,
                     f"expert {e}'s values are in plane {e} of the stacked tensor, in ggml's order")
        else:
            check(False, "qwen3moe conversion", "see the rc above")

        # a header that disagrees with the disk is refused, not written
        bad = os.path.join(tmp, "moe-bad")
        os.makedirs(bad)
        checkpoint(bad, arch="Qwen3MoeForCausalLM", experts=2, moe_ffn=moe_ff)
        cfgp = os.path.join(bad, "config.json")
        with open(cfgp) as f:
            cfg = json.load(f)
        cfg["num_experts"] = 3
        with open(cfgp, "w") as f:
            json.dump(cfg, f)
        agg = os.path.join(tmp, "moe-aggregated")
        os.makedirs(agg)
        mff = moe_ff
        tens = []
        def ag(name, shape, dt="F16"):
            import numpy as np
            a = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape).astype(np.float16)
            tens.append((name, list(shape), dt, a.tobytes()))
        for b in range(2):
            p_ = f"model.layers.{b}."
            ag(p_ + "input_layernorm.weight", [H]); ag(p_ + "post_attention_layernorm.weight", [H])
            ag(p_ + "self_attn.q_proj.weight", [H, H]); ag(p_ + "self_attn.k_proj.weight", [H, H])
            ag(p_ + "self_attn.v_proj.weight", [H, H]); ag(p_ + "self_attn.o_proj.weight", [H, H])
            ag(p_ + "self_attn.q_norm.weight", [H]); ag(p_ + "self_attn.k_norm.weight", [H])
            ag(p_ + "mlp.gate.weight", [2, H])
            # the pre-stacked spelling: one tensor per projection, experts already the slowest axis
            ag(p_ + "mlp.experts.gate_proj.weight", [mff, H]); ag(p_ + "mlp.experts.up_proj.weight", [mff, H])
            ag(p_ + "mlp.experts.down_proj.weight", [H, mff])
        ag("model.embed_tokens.weight", [V, H]); ag("lm_head.weight", [V, H]); ag("model.norm.weight", [H])
        write_safetensors(os.path.join(agg, "model.safetensors"), tens)
        vocab = {f"t{i}": i for i in range(V - 3)}
        vocab.update({"<|endoftext|>": V - 3, "<|im_start|>": V - 2, "<|im_end|>": V - 1})
        with open(os.path.join(agg, "tokenizer.json"), "w") as f:
            json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1"]},
                       "added_tokens": [{"id": V - 3, "content": "<|endoftext|>", "special": True}]}, f)
        with open(os.path.join(agg, "tokenizer_config.json"), "w") as f:
            json.dump({"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>",
                       "add_bos_token": False, "chat_template": "{{ messages }}"}, f)
        with open(os.path.join(agg, "config.json"), "w") as f:
            json.dump({"architectures": ["Qwen3MoeForCausalLM"], "hidden_size": H, "intermediate_size": FFN,
                       "moe_intermediate_size": mff, "num_hidden_layers": 2, "num_attention_heads": HEADS,
                       "num_key_value_heads": KV, "vocab_size": V, "rms_norm_eps": 1e-6,
                       "rope_theta": 10000.0, "tie_word_embeddings": False, "max_position_embeddings": 128,
                       "num_experts": 2, "num_experts_per_tok": 2}, f)
        rap = os.path.join(tmp, "moe-aggregated-partial")
        os.makedirs(rap)
        import shutil
        shutil.copy(os.path.join(agg, "config.json"), rap)
        shutil.copy(os.path.join(agg, "tokenizer.json"), rap)
        shutil.copy(os.path.join(agg, "tokenizer_config.json"), rap)
        write_safetensors(os.path.join(rap, "model.safetensors"),
                          [t for t in tens if not t[0].endswith("mlp.experts.up_proj.weight")])
        rp = run(binary, [rap, "--out", os.path.join(tmp, "moe-partial.gguf")])
        same(rp.returncode != 0, True, "a pre-stacked checkpoint missing one projection is refused")
        same(("ffn_up_exps" in (rp.stdout + rp.stderr)), True, "and the refusal names the projection")

        ra = run(binary, [agg, "--out", os.path.join(tmp, "moe-agg.gguf")])
        same(ra.returncode, 0, "a pre-stacked checkpoint (mlp.experts.gate_proj) converts too")
        if ra.returncode != 0:
            print("    refusal:", (ra.stdout + ra.stderr).strip()[-200:])

        r = run(binary, [bad, "--out", os.path.join(tmp, "moe-bad.gguf")])
        same(r.returncode != 0, True, "a header claiming more experts than the disk has is refused")
        same("but config.json says 3" in (r.stdout + r.stderr), True, "and the refusal names both numbers")

        # engine#3857 phase 2: the dense qwen2 family -- same tensors as qwen3 without the per-head q/k norms, and
        # no q/k permute. Converted from its own checkpoint so a wrong map entry cannot hide behind qwen3's.
        q2dir = os.path.join(tmp, "tiny-qwen2")
        os.makedirs(q2dir)
        checkpoint(q2dir, arch="Qwen2ForCausalLM")
        q2out = os.path.join(tmp, "tiny-qwen2.gguf")
        r2 = run(binary, [q2dir, "--out", q2out])
        check(r2.returncode == 0, "a qwen2 checkpoint converts (rc 0)", r2.stderr.strip())
        if r2.returncode == 0:
            f2, t2 = read(q2out)
            same(f2.get("general.architecture"), "qwen2", "general.architecture is qwen2")
            same(f2.get("qwen2.attention.head_count"), HEADS, "qwen2.attention.head_count from config")
            same(f2.get("tokenizer.ggml.pre"), "qwen2", "qwen2 pretokenizes as qwen2")
            check("blk.0.attn_q.weight" in t2, "qwen2 names blk.0.attn_q.weight")
            for b in ("q", "k", "v"):
                check(f"blk.0.attn_{b}.bias" in t2, f"qwen2 carries its attention bias blk.0.attn_{b}.bias")
            check("blk.0.attn_q_norm.weight" not in t2,
                  "qwen2 writes no q/k norm (its checkpoint has none, and a map that invented one would show here)")
        else:
            check(False, "qwen2 conversion", "see the rc above")

        # engine#3857 slice 11: GLM-4.6. Three things at once, because they are the three that made this
        # checkpoint unconvertible or silently wrong: the NextN/MTP block past num_hidden_layers, the MoE keys
        # llama.cpp needs for sigmoid gating with a shared expert, and special tokens selected by name.
        gdir = os.path.join(tmp, "glm4moe")
        os.makedirs(gdir)
        gsrc = glm4moe_checkpoint(gdir)
        gout = os.path.join(tmp, "glm4moe.gguf")
        gr = run(binary, [gdir, "--out", gout])
        check(gr.returncode == 0, "a glm4moe checkpoint converts (rc 0)", gr.stderr.strip())
        if gr.returncode == 0:
            gf, gt = read(gout)
            same(gf.get("general.architecture"), "glm4moe", "general.architecture is glm4moe")
            # the MTP block: dropped, counted, and not claimed by the header
            same(gf.get("glm4moe.block_count"), 1,
                 "block_count is num_hidden_layers (1), not the 2 blocks on disk")
            same([n for n in gt if n.startswith("blk.1.")], [],
                 "the NextN/MTP block (model.layers.1.*) is not in the GGUF")
            check("glm4moe.nextn_predict_layers" not in gf,
                  "no nextn_predict_layers key: the draft block was dropped, not exported")
            check("NextN/MTP block dropped" in gr.stdout,
                  "the conversion line says the MTP block was dropped", gr.stdout.strip()[-80:])
            # ... and HOW MANY, not just that it happened: a count on the line is what tells an operator that
            # the draft head went and a layer did not. The fixture's MTP block is every `model.layers.1.` tensor.
            _mtp_n = sum(1 for n in gsrc if n.startswith("model.layers.1."))
            check(f"NextN/MTP block dropped ({_mtp_n} tensors)" in gr.stdout,
                  f"the conversion line carries the count ({_mtp_n} tensors)", gr.stdout.strip()[-80:])
            # the MoE keys conversion/glm.py:157-190 writes
            same(gf.get("glm4moe.expert_count"), G4EXP, "expert_count is n_routed_experts (not experts + shared)")
            same(gf.get("glm4moe.expert_used_count"), 1, "expert_used_count travels")
            same(gf.get("glm4moe.expert_feed_forward_length"), G4MFF, "expert_feed_forward_length is moe_intermediate_size")
            same(gf.get("glm4moe.expert_shared_count"), 1, "expert_shared_count is n_shared_experts")
            same(gf.get("glm4moe.leading_dense_block_count"), 0, "leading_dense_block_count is first_k_dense_replace")
            same(gf.get("glm4moe.expert_gating_func"), 2, "expert_gating_func is SIGMOID (2), not softmax")
            check(abs(gf.get("glm4moe.expert_weights_scale", 0) - 2.5) < 1e-6,
                  "expert_weights_scale is routed_scaling_factor", repr(gf.get("glm4moe.expert_weights_scale")))
            same(gf.get("glm4moe.expert_weights_norm"), True, "expert_weights_norm is norm_topk_prob")
            # partial rope: 0.5 x head_dim, which llama.cpp would otherwise read as the whole head
            same(gf.get("glm4moe.rope.dimension_count"), G4KD // 2,
                 "rope.dimension_count is head_dim x partial_rotary_factor (8 x 0.5 = 4)")
            check(abs(gf.get("glm4moe.rope.freq_base", 0) - 1000000) < 1.0, "rope.freq_base is rope_theta")
            # tokens: experts stacked in plane order, shared expert and router bias under the names the map uses
            import numpy as np
            same(tuple(int(x) for x in gt["blk.0.ffn_down_exps.weight"].shape), (G4MFF, G4H, G4EXP),
                 "routed experts stack into ffn_down_exps (ff, hidden, n_expert)")
            stack = np.asarray(gt["blk.0.ffn_down_exps.weight"].data)
            vals = (np.frombuffer(stack.tobytes(), dtype=np.uint16).astype(np.uint32) << 16).view(np.float32) \
                if stack.dtype == np.uint8 else np.frombuffer(stack.tobytes(), dtype=np.float16).astype(np.float32)
            vals = vals.reshape(G4EXP, G4H, G4MFF)
            for e in range(G4EXP):
                want = np.frombuffer(gsrc[f"model.layers.0.mlp.experts.{e}.down_proj.weight"],
                                     dtype=np.float16).astype(np.float32).reshape(G4H, G4MFF)
                same(np.array_equal(vals[e], want), True,
                     f"expert {e} of the routed stack is plane {e}, in ggml's order")
            check("blk.0.ffn_gate_shexp.weight" in gt, "the shared expert keeps its own name (ffn_gate_shexp)")
            # `…gate.e_score_correction_bias` ends in "_bias", not ".bias", so the fork's own map keeps the
            # bare name -- the same name its Python converter writes.
            check("blk.0.exp_probs_b" in gt, "the router's e_score_correction bias lands on exp_probs_b")
            raw = bytes(memoryview(gt["blk.0.exp_probs_b"].data))
            got = [struct.unpack("<f", raw[k * 4:k * 4 + 4])[0] for k in range(G4EXP)]
            want = [struct.unpack("<e", gsrc["model.layers.0.mlp.gate.e_score_correction_bias"][k * 2:k * 2 + 2])[0]
                    for k in range(G4EXP)]
            same(got, want, "the router bias keeps its values, in order")
            check("blk.0.attn_q.bias" in gt, "GLM's attention biases travel (attention_bias is true)")
            check("blk.0.attn_q_norm.weight" in gt and "blk.0.attn_k_norm.weight" in gt,
                  "use_qk_norm's q/k norms travel")
            # tokens by name: bos [gMASK], eot <|user|>, eom <|observation|>, and the eos ARRAY's first id
            same(gf.get("tokenizer.ggml.pre"), "glm4", "tokenizer.ggml.pre is glm4 (measured hash, not guessed)")
            same(gf.get("tokenizer.ggml.bos_token_id"), 6, "bos is [gMASK], resolved by name")
            same(gf.get("tokenizer.ggml.eos_token_id"), 5, "eos is the first id of config.json's eos ARRAY")
            same(gf.get("tokenizer.ggml.eot_token_id"), 7, "eot is <|user|>")
            same(gf.get("tokenizer.ggml.eom_token_id"), 8, "eom is <|observation|>")
            same(gf.get("tokenizer.ggml.add_bos_token"), False, "bos_token: null in tokenizer_config means no BOS is added")

        # the same checkpoint with no MTP block on disk converts identically: the drop is a rule, not a count
        g2 = os.path.join(tmp, "glm4moe-nomtp")
        os.makedirs(g2)
        glm4moe_checkpoint(g2, mtp_block=False)
        g2out = os.path.join(tmp, "glm4moe-nomtp.gguf")
        g2r = run(binary, [g2, "--out", g2out])
        check(g2r.returncode == 0, "a glm4moe checkpoint with no MTP block converts (rc 0)", g2r.stderr.strip())
        if g2r.returncode == 0:
            check("NextN/MTP block dropped" not in g2r.stdout,
                  "nothing is reported dropped when nothing was dropped", g2r.stdout.strip()[-80:])

        # a missing special token is a refusal that names it, not a silent bos=0
        g3 = os.path.join(tmp, "glm4moe-nogmask")
        os.makedirs(g3)
        glm4moe_checkpoint(g3, drop_gmask=True)
        g3r = run(binary, [g3, "--out", os.path.join(tmp, "glm4moe-nogmask.gguf")])
        check(g3r.returncode == 1 and "[gMASK]" in g3r.stderr,
              "a glm4moe checkpoint without [gMASK] is refused, naming the token", g3r.stderr.strip())

        # A real-file arm, opt-in like the other oracles. The fixture above proves the rules on a 9-token
        # vocab; this proves them on GLM-4.6's own tokenizer.json -- 151,329 base tokens and 36 added ones,
        # whose bos exists only under the name [gMASK] and whose eos is an array of three ids.
        import shutil as _sh
        glm_tok = os.environ.get("HF2GGUF_GLM_ORACLE", "")
        if glm_tok and os.path.isdir(glm_tok):
            gro = os.path.join(tmp, "glm4moe-realvocab")
            os.makedirs(gro)
            glm4moe_checkpoint(gro)
            for fn in ("tokenizer.json", "tokenizer_config.json"):
                _sh.copy(os.path.join(glm_tok, fn), os.path.join(gro, fn))
            # The real card's config states vocab_size 151,552 for a tokenizer that names ids up to
            # 151,364 (151,329 base + 36 added), i.e. 188 ids reserved and unnamed. The fixture's own
            # config says 9, which the converter must now refuse rather than write past the end.
            with open(os.path.join(gro, "config.json")) as f:
                gc = json.load(f)
            gc["vocab_size"] = 151552
            with open(os.path.join(gro, "config.json"), "w") as f:
                json.dump(gc, f)
            groout = os.path.join(tmp, "glm4moe-realvocab.gguf")
            grr = run(binary, [gro, "--out", groout])
            check(grr.returncode == 0, "glm4moe converts with GLM-4.6's real tokenizer.json (rc 0)",
                  grr.stderr.strip())
            if grr.returncode == 0:
                rf, _rt = read(groout)
                same(rf.get("tokenizer.ggml.pre"), "glm4", "real vocab: tokenizer.ggml.pre is glm4")
                same(rf.get("tokenizer.ggml.bos_token_id"), 151331, "real vocab: bos is [gMASK] = 151331")
                same(rf.get("tokenizer.ggml.eot_token_id"), 151336, "real vocab: eot is <|user|> = 151336")
                same(rf.get("tokenizer.ggml.eom_token_id"), 151338, "real vocab: eom is <|observation|> = 151338")
                same(rf.get("glm4moe.vocab_size"), 151552, "real vocab: vocab_size is GLM-4.6's 151,552")
            # and the mismatched pair (real tokenizer, the fixture's vocab_size 9) is a refusal, not a crash
            gbad = os.path.join(tmp, "glm4moe-realvocab-badcfg")
            os.makedirs(gbad)
            glm4moe_checkpoint(gbad)
            for fn in ("tokenizer.json", "tokenizer_config.json"):
                _sh.copy(os.path.join(glm_tok, fn), os.path.join(gbad, fn))
            gbadr = run(binary, [gbad, "--out", os.path.join(tmp, "grb.gguf")])
            check(gbadr.returncode == 1 and "vocab_size 9" in gbadr.stderr,
                  "a config.json whose vocab_size is below the tokenizer's ids is refused, not a crash",
                  f"rc {gbadr.returncode}: {gbadr.stderr.strip()}")
        else:
            print("SKIP glm4moe oracle: set HF2GGUF_GLM_ORACLE=<dir with GLM-4.6's tokenizer.json> to convert "
                  "with the real 151k-token vocab")

        # engine#3857 slice 12: Deepseek V2/V3 (MLA). The load-bearing part is the SPLIT: the checkpoint has
        # one `kv_b_proj` where llama.cpp wants `attn_k_b` (transposed) and `attn_v_b` apart.
        ddir = os.path.join(tmp, "deepseek2")
        os.makedirs(ddir)
        dsrc = deepseek_checkpoint(ddir)
        dout = os.path.join(tmp, "deepseek2.gguf")
        # --dtype f32 so the split can be compared EXACTLY: an f16 source brought through bf16 would round,
        # and a rounding would hide a wrong element index behind a tolerance.
        dr = run(binary, [ddir, "--out", dout, "--dtype", "f32"])
        check(dr.returncode == 0, "a deepseek2 checkpoint converts (rc 0)", dr.stderr.strip())
        if dr.returncode == 0:
            df, dt = read(dout)
            same(df.get("general.architecture"), "deepseek2", "general.architecture is deepseek2")
            same(df.get("deepseek2.block_count"), 1, "block_count is num_hidden_layers (1), not the 2 blocks on disk")
            same([n for n in dt if n.startswith("blk.1.")], [], "the NextN/MTP block is not in the GGUF")
            check("NextN/MTP block dropped" in dr.stdout, "the conversion line says the MTP block was dropped",
                  dr.stdout.strip()[-80:])
            # MLA geometry: one KV head, latent lengths instead of head_dim, plus the decompressed lengths
            same(df.get("deepseek2.attention.head_count_kv"), 1,
                 "head_count_kv is 1: MLA decompresses in llama.cpp, whatever the checkpoint's KV heads are")
            same(df.get("deepseek2.attention.key_length"), D4KV_LORA + D4ROPE,
                 "key_length is kv_lora_rank + qk_rope_head_dim")
            same(df.get("deepseek2.attention.value_length"), D4KV_LORA, "value_length is kv_lora_rank")
            same(df.get("deepseek2.attention.key_length_mla"), D4NOPE + D4ROPE,
                 "key_length_mla is qk_nope_head_dim + qk_rope_head_dim")
            same(df.get("deepseek2.attention.value_length_mla"), D4VHEAD, "value_length_mla is v_head_dim")
            same(df.get("deepseek2.attention.kv_lora_rank"), D4KV_LORA, "kv_lora_rank travels")
            same(df.get("deepseek2.attention.q_lora_rank"), D4Q_LORA, "q_lora_rank travels")
            same(df.get("deepseek2.rope.dimension_count"), D4ROPE, "rope.dimension_count is qk_rope_head_dim")
            check(abs(df.get("deepseek2.rope.scaling.yarn_log_multiplier", 0) - 0.2) < 1e-6,
                  "yarn_log_multiplier is 0.1 x mscale_all_dim (0.1 x 2.0)",
                  repr(df.get("deepseek2.rope.scaling.yarn_log_multiplier")))
            # the split itself
            check("blk.0.attn_kv_b.weight" not in dt, "the fused kv_b_proj is not written")
            same(tuple(int(x) for x in dt["blk.0.attn_k_b.weight"].shape), (D4NOPE, D4KV_LORA, D4KV),
                 "attn_k_b is (qk_nope, kv_lora, n_kv)")
            same(tuple(int(x) for x in dt["blk.0.attn_v_b.weight"].shape), (D4KV_LORA, D4VHEAD, D4KV),
                 "attn_v_b is (kv_lora, v_head, n_kv)")
            import numpy as np
            src_kb = np.frombuffer(dsrc["model.layers.0.self_attn.kv_b_proj.weight"], dtype=np.float16).astype(np.float32)
            per = D4VHEAD + D4NOPE
            got_k = np.frombuffer(bytes(memoryview(dt["blk.0.attn_k_b.weight"].data)), dtype=np.float32)
            got_v = np.frombuffer(bytes(memoryview(dt["blk.0.attn_v_b.weight"].data)), dtype=np.float32)
            want_k = np.array([src_kb[(h * per + d) * D4KV_LORA + i]
                               for h in range(D4KV) for i in range(D4KV_LORA) for d in range(D4NOPE)], dtype=np.float32)
            want_v = np.array([src_kb[(h * per + D4NOPE + v) * D4KV_LORA + i]
                               for h in range(D4KV) for v in range(D4VHEAD) for i in range(D4KV_LORA)], dtype=np.float32)
            same(bool(np.array_equal(got_k, want_k)), True,
                 "attn_k_b holds kv_b_proj's K half TRANSPOSED, element for element")
            same(bool(np.array_equal(got_v, want_v)), True, "attn_v_b holds kv_b_proj's V half, element for element")
            # the MoE keys, and the one Deepseek's converter does NOT write
            same(df.get("deepseek2.expert_count"), D4EXP, "expert_count is n_routed_experts")
            same(df.get("deepseek2.expert_shared_count"), 1, "expert_shared_count travels")
            same(df.get("deepseek2.leading_dense_block_count"), 0, "leading_dense_block_count travels")
            check(abs(df.get("deepseek2.expert_weights_scale", 0) - 1.5) < 1e-6,
                  "expert_weights_scale is routed_scaling_factor")
            same(df.get("deepseek2.expert_weights_norm"), True, "expert_weights_norm is norm_topk_prob")
            check("deepseek2.expert_gating_func" not in df,
                  "no expert_gating_func: Deepseek's converter writes none, so the default stands")
            # engine#3857 slice 12 review: the pre-tokenizer is NAMED from the recipe, never omitted. A missing
            # key makes llama.cpp fall back to "default", whose BPE case has no regexes, so merges then cross
            # whitespace (src/llama-vocab.cpp:2273). The V3 recipe is the DEEPSEEK3_LLM table.
            same(df.get("tokenizer.ggml.pre"), "deepseek-v3",
                 "the V3 pre-tokenizer recipe is named deepseek-v3")
        else:
            check(False, "deepseek2 conversion", "see the rc above")

        # the V2 recipe is a different table, and the converter names it as such
        dv2 = os.path.join(tmp, "deepseek2-v2pre")
        os.makedirs(dv2)
        deepseek_checkpoint(dv2, mtp_block=False, pre_kind="v2")
        dv2out = os.path.join(tmp, "deepseek2-v2pre.gguf")
        dr2 = run(binary, [dv2, "--out", dv2out])
        check(dr2.returncode == 0, "a deepseek2 checkpoint with the V2 pre-tokenizer converts (rc 0)",
              dr2.stderr.strip())
        if dr2.returncode == 0:
            check_alias(binary, dv2, dv2out, "DeepseekV2ForCausalLM", "deepseek2", model_type="deepseek_v2")
            f2, _t2 = read(dv2out)
            same(f2.get("tokenizer.ggml.pre"), "deepseek-llm",
                 "the V2 recipe is named deepseek-llm (a Coder-V2 base is structurally identical and needs "
                 "--tokenizer-pre to say so)")

        # ... and --tokenizer-pre is that way out: the recipe cannot tell V2 from Coder-V2 (byte-identical
        # pre_tokenizer blocks), and the two llama.cpp tables split '_', \p{P} runs and digits differently.
        dv2c = os.path.join(tmp, "deepseek2-coderpre")
        os.makedirs(dv2c)
        deepseek_checkpoint(dv2c, mtp_block=False, pre_kind="v2")
        dv2cout = os.path.join(tmp, "deepseek2-coderpre.gguf")
        dcr = run(binary, [dv2c, "--out", dv2cout, "--tokenizer-pre", "deepseek-coder"])
        check(dcr.returncode == 0, "a deepseek2 checkpoint with --tokenizer-pre converts (rc 0)", dcr.stderr.strip())
        if dcr.returncode == 0:
            fc, _tc = read(dv2cout)
            same(fc.get("tokenizer.ggml.pre"), "deepseek-coder",
                 "--tokenizer-pre names the pre-tokenizer, overriding what the recipe inferred")

        # the flag wins over the recipe even when the recipe is confident (V3 -> deepseek-v3 is only a default)
        dv3o = os.path.join(tmp, "deepseek2-preoverride")
        os.makedirs(dv3o)
        deepseek_checkpoint(dv3o, mtp_block=False, pre_kind="v3")
        dv3oout = os.path.join(tmp, "deepseek2-preoverride.gguf")
        dor = run(binary, [dv3o, "--out", dv3oout, "--tokenizer-pre", "llama-bpe"])
        check(dor.returncode == 0, "the flag converts a V3-recipe checkpoint too (rc 0)", dor.stderr.strip())
        if dor.returncode == 0:
            fo, _to = read(dv3oout)
            same(fo.get("tokenizer.ggml.pre"), "llama-bpe",
                 "the flag overrides even a confident recipe -- it is an operator's statement, not a hint")

        # and a tokenizer with NO recognisable recipe writes no key -- but says so on the conversion line
        dpre = os.path.join(tmp, "deepseek2-nopre")
        os.makedirs(dpre)
        deepseek_checkpoint(dpre, mtp_block=False, pre_kind=None)
        dpreout = os.path.join(tmp, "deepseek2-nopre.gguf")
        dpr = run(binary, [dpre, "--out", dpreout])
        check(dpr.returncode == 0, "a deepseek2 checkpoint with no pre_tokenizer block still converts (rc 0)",
              dpr.stderr.strip())
        if dpr.returncode == 0:
            fp, _tp = read(dpreout)
            check("tokenizer.ggml.pre" not in fp, "no pre key is written when no recipe matches")
            check("pre-tokenizer UNRECOGNISED" in dpr.stdout,
                  "the conversion line says the pre-tokenizer was unrecognised", dpr.stdout.strip()[-100:])

        # a checkpoint whose kv_b_proj does not match the MLA dims is refused, not sliced out of bounds
        dbad = os.path.join(tmp, "deepseek2-badkv")
        os.makedirs(dbad)
        deepseek_checkpoint(dbad, mtp_block=False)
        with open(os.path.join(dbad, "config.json")) as f:
            dc = json.load(f)
        dc["qk_nope_head_dim"] = D4NOPE + 1        # 5+4 = 9 per head, so [9, 4] != the tensor's [8, 4]
        with open(os.path.join(dbad, "config.json"), "w") as f:
            json.dump(dc, f)
        dbadr = run(binary, [dbad, "--out", os.path.join(tmp, "dbad.gguf")])
        check(dbadr.returncode == 1 and "kv_b_proj" in dbadr.stderr,
              "a kv_b_proj that does not match n_kv*(v_head+qk_nope) is refused, naming the tensor",
              dbadr.stderr.strip())

        # opt-in: the tiny real Deepseek V3 checkpoint (27 tensors, MLA [512,512] kv_b_proj, 2 dense layers)
        ds_oracle = os.environ.get("HF2GGUF_DS_ORACLE", "")
        if ds_oracle and os.path.isdir(ds_oracle):
            dso = os.path.join(tmp, "deepseek2-real.gguf")
            dsr = run(binary, [ds_oracle, "--out", dso])
            check(dsr.returncode == 0, "the tiny real DeepseekV3 checkpoint converts (rc 0)", dsr.stderr.strip())
            if dsr.returncode == 0:
                rdf, rdt = read(dso)
                same(rdf.get("deepseek2.attention.head_count_kv"), 1, "real checkpoint: head_count_kv is 1")
                same(tuple(int(x) for x in rdt["blk.0.attn_k_b.weight"].shape), (128, 512, 2),
                     "real checkpoint: attn_k_b is (qk_nope 128, kv_lora 512, n_kv 2) from one [512,512] kv_b_proj")
                same(tuple(int(x) for x in rdt["blk.0.attn_v_b.weight"].shape), (512, 128, 2),
                     "real checkpoint: attn_v_b is (kv_lora 512, v_head 128, n_kv 2)")
                same(rdf.get("deepseek2.attention.key_length"), 512 + 64, "real checkpoint: key_length is 512+64")
        else:
            print("SKIP deepseek2 oracle: set HF2GGUF_DS_ORACLE=<dir with tiny-random-DeepseekV3ForCausalLM> "
                  "to convert a real MLA checkpoint")

        # engine#3857 slice 13: V3.2 is its own GGUF architecture ("deepseek32") because it carries the
        # sparse-attention indexer: four tensors per block that only that table names, plus three keys.
        v32dir = os.path.join(tmp, "deepseek32")
        os.makedirs(v32dir)
        deepseek_checkpoint(v32dir, v32=True)
        v32out = os.path.join(tmp, "deepseek32.gguf")
        v32r = run(binary, [v32dir, "--out", v32out, "--dtype", "f32"])
        check(v32r.returncode == 0, "a deepseek32 (V3.2) checkpoint converts (rc 0)", v32r.stderr.strip())
        if v32r.returncode == 0:
            vf, vt = read(v32out)
            same(vf.get("general.architecture"), "deepseek32",
                 "general.architecture is deepseek32, not deepseek2 (the pin keeps them apart)")
            same(vf.get("deepseek32.block_count"), 1, "block_count is num_hidden_layers, not the 2 blocks on disk")
            same([n for n in vt if n.startswith("blk.1.")], [], "the NextN/MTP block is not in the GGUF")
            check("deepseek32.nextn_predict_layers" not in vf,
                  "no nextn_predict_layers key: the draft block was dropped, not exported")
            same(vf.get("deepseek32.attention.indexer.head_count"), 2, "indexer.head_count is index_n_heads")
            same(vf.get("deepseek32.attention.indexer.key_length"), 8, "indexer.key_length is index_head_dim")
            same(vf.get("deepseek32.attention.indexer.top_k"), 4, "indexer.top_k is index_topk")
            # ggml order: dims[0] is the contiguous input feature, i.e. the checkpoint's LAST dim. Every
            # indexer tensor here is deliberately non-square (two of them only by width), so an arm that
            # passed on a square shape could not hide a transpose.
            for gguf_name, shape in (("blk.0.indexer.attn_k.weight", (D4H, 8)),
                                     ("blk.0.indexer.attn_q_b.weight", (D4Q_LORA, 16)),
                                     ("blk.0.indexer.k_norm.weight", (8,)),
                                     ("blk.0.indexer.proj.weight", (D4H, 2))):
                check(gguf_name in vt, f"the indexer tensor {gguf_name} is written")
                if gguf_name in vt:
                    same(tuple(int(x) for x in vt[gguf_name].shape), shape,
                         f"{gguf_name} is written in ggml's order")
            # the MLA half is inherited, not re-derived: the same keys deepseek2 writes must be here
            same(vf.get("deepseek32.attention.head_count_kv"), 1, "MLA's one KV head still applies")
            same(vf.get("deepseek32.attention.kv_lora_rank"), D4KV_LORA, "kv_lora_rank travels")
            check("blk.0.attn_k_b.weight" in vt and "blk.0.attn_v_b.weight" in vt,
                  "the fused kv_b_proj is split here too")
            check("deepseek32.expert_gating_func" not in vf, "still no expert_gating_func")
            # the pre-tokenizer rule is inherited with the traits, and V3.2 ships the same 4-part recipe
            same(vf.get("tokenizer.ggml.pre"), "deepseek-v3",
                 "V3.2's 4-part recipe is named deepseek-v3, not omitted")
        else:
            check(False, "deepseek32 conversion", "see the rc above")

        # a V3.2 checkpoint with no indexer geometry is refused by name, not converted with zeroed keys
        v32bad = os.path.join(tmp, "deepseek32-noindex")
        os.makedirs(v32bad)
        deepseek_checkpoint(v32bad, mtp_block=False, v32=True)
        with open(os.path.join(v32bad, "config.json")) as f:
            vc = json.load(f)
        del vc["index_topk"]
        with open(os.path.join(v32bad, "config.json"), "w") as f:
            json.dump(vc, f)
        vbr = run(binary, [v32bad, "--out", os.path.join(tmp, "v32bad.gguf")])
        check(vbr.returncode == 1 and "index_topk" in vbr.stderr,
              "a deepseek32 checkpoint without index_topk is refused, naming the key", vbr.stderr.strip())

        # names: the fork's map, not ours
        want_names = {
            "token_embd.weight", "output_norm.weight", "output.weight",
        }
        for b in range(L):
            want_names |= {f"blk.{b}.attn_norm.weight", f"blk.{b}.attn_q_norm.weight", f"blk.{b}.attn_k_norm.weight",
                           f"blk.{b}.attn_q.weight", f"blk.{b}.attn_k.weight", f"blk.{b}.attn_v.weight",
                           f"blk.{b}.attn_output.weight", f"blk.{b}.ffn_norm.weight", f"blk.{b}.ffn_gate.weight",
                           f"blk.{b}.ffn_up.weight", f"blk.{b}.ffn_down.weight"}
        same(set(tensors), want_names, "every tensor is named as the fork's map names it")

        # dtypes: 2-D bf16, 1-D (a norm) kept F32, and the bytes are the values written
        check(tensors["blk.0.attn_q.weight"].tensor_type == gguf.GGMLQuantizationType.BF16,
              "a 2-D weight is BF16", str(tensors["blk.0.attn_q.weight"].tensor_type))
        check(tensors["blk.0.attn_norm.weight"].tensor_type == gguf.GGMLQuantizationType.F32,
              "a 1-D norm stays F32", str(tensors["blk.0.attn_norm.weight"].tensor_type))
        same(tuple(int(x) for x in tensors["blk.0.attn_q.weight"].shape), (H, HEADS * HD),
             "dims are stored in ggml's order (input, output)")
        src = dict(((n, d) for n, _s, _d, d in written))
        hf_q = "model.layers.0.self_attn.q_proj.weight"   # the checkpoint's own name; the gguf side is blk.0.attn_q
        want_bf16 = b"".join(bf16(struct.unpack("<e", src[hf_q][i:i + 2])[0])
                             for i in range(0, len(src[hf_q]), 2))
        same(bytes(memoryview(tensors["blk.0.attn_q.weight"].data)), want_bf16,
             "the q_proj bytes are the checkpoint's values, re-encoded as bf16")

        # Check the name map here. check_llama_qk covers the projection bytes separately.
        with tempfile.TemporaryDirectory() as tmp2:
            ck = os.path.join(tmp2, "tiny-llama")
            os.makedirs(ck)
            checkpoint(ck, arch="LlamaForCausalLM")
            res = run(binary, [ck, "--out", os.path.join(tmp2, "l.gguf")])
            check(res.returncode == 0, "a llama checkpoint converts (rc 0)", res.stderr.strip())
            if res.returncode == 0:
                check_alias(binary, ck, os.path.join(tmp2, "l.gguf"), "MistralForCausalLM", "llama",
                            model_type="mistral")
                f2, t2 = read(os.path.join(tmp2, "l.gguf"))
                same(f2.get("general.architecture"), "llama", "the llama checkpoint is arch llama")
                check("blk.1.attn_q.weight" in t2, "llama q_proj is attn_q")

        # --dtype f32 asks for everything wide
        out32 = os.path.join(tmp, "f32.gguf")
        res = run(binary, [ckpt, "--out", out32, "--dtype", "f32"])
        check(res.returncode == 0, "--dtype f32 converts (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _f, t32 = read(out32)
            same({t.tensor_type for t in t32.values()}, {gguf.GGMLQuantizationType.F32}, "every tensor is F32")

        # engine#3858 slice 1: a quantised (Quark-style FP8 E4M3) checkpoint, decoded exactly on the
        # way out. The scale is checked as well as the bytes: a decoder that dropped it, or applied
        # the wrong row's, would still produce plausible Q8_0 and still be wrong by a constant.
        fpdir = os.path.join(tmp, "tiny-qwen3-fp8")
        os.makedirs(fpdir)
        fp_scales = fp8_checkpoint(fpdir)
        fpout = os.path.join(tmp, "tiny-fp8-q8.gguf")
        res = run(binary, [fpdir, "--out", fpout, "--quant", "q8_0"])
        check(res.returncode == 0, "an FP8 (Quark) checkpoint converts with --quant q8_0 (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            fp_fields, fp_tensors = read(fpout)
            same(fp_fields.get("general.file_type"), 7, "general.file_type is Q8_0")
            same(fp_fields.get("general.architecture"), "qwen3", "the FP8 checkpoint keeps its architecture")
            q8 = gguf.GGMLQuantizationType.Q8_0
            n_fp8 = sum(1 for k in fp_tensors if fp_tensors[k].tensor_type == q8)
            same(n_fp8, 9, "every 2-D weight is Q8_0 (9 of them)")
            check("model.embed_tokens.weight" not in fp_tensors,
                  "the scale tensors are folded in, not written as tensors of their own")
            check(fp_tensors["blk.0.attn_norm.weight"].tensor_type == gguf.GGMLQuantizationType.F32,
                  "a 1-D norm stays F32 in a Q8_0 file",
                  str(fp_tensors["blk.0.attn_norm.weight"].tensor_type))

            def fp8_reference(hf_name, rows, cols):
                s_list = fp_scales[hf_name]
                return [fp8_e4m3(FP8_CODES[(r * cols + c) % len(FP8_CODES)]) *
                        (s_list[0] if len(s_list) == 1 else s_list[r]) for r in range(rows) for c in range(cols)]

            # q_proj: [HEADS*HD, H] in HF order -> dims reversed in ggml, values row-major either way
            for gguf_name, hf_name, rows, cols in (
                    ("token_embd.weight", "model.embed_tokens.weight", FV, FH),
                    ("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight", FHEADS * FHD, FH),
                    ("blk.0.ffn_gate.weight", "model.layers.0.mlp.gate_proj.weight", FFFN, FH),
                    ("blk.0.ffn_down.weight", "model.layers.0.mlp.down_proj.weight", FH, FFFN),
                    ("output.weight", "lm_head.weight", FV, FH)):
                got = dequantise_q8_0(bytes(memoryview(fp_tensors[gguf_name].data)), rows * cols)
                want = fp8_reference(hf_name, rows, cols)
                amax = max(abs(v) for v in want)
                bound = amax / 127.0 / 2.0 * 1.002 + 1e-6
                err = max(abs(a - b) for a, b in zip(got, want))
                check(err <= bound, f"{gguf_name}: Q8_0 dequantises to the FP8 x scale reference",
                      f"max err {err:.6g} > bound {bound:.6g}")

            # the same decode without --quant: exact dtype, so a scale bug cannot hide in Q8_0's rounding
            fp_bf = os.path.join(tmp, "tiny-fp8-bf16.gguf")
            res = run(binary, [fpdir, "--out", fp_bf, "--dtype", "bf16"])
            check(res.returncode == 0, "the same checkpoint converts to BF16 with --quant none (rc 0)", res.stderr.strip())
            if res.returncode == 0:
                _f, bt = read(fp_bf)
                same(_f.get("general.file_type"), 32, "an unquantised FP8 checkpoint is file_type bf16")
                raw = bytes(memoryview(bt["blk.0.attn_v.weight"].data))
                # the file is BF16, so each element is the top half of an f32 (not an f16 -- reading it as
                # <e would produce a large error that looks like a missing scale)
                got = [struct.unpack("<f", struct.pack("<I", struct.unpack("<H", raw[i:i + 2])[0] << 16))[0]
                       for i in range(0, len(raw), 2)]
                want = fp8_reference("model.layers.0.self_attn.v_proj.weight", FKV * FHD, FH)
                err = max(abs(a - b) for a, b in zip(got, want))
                check(err <= 0.004 * max(abs(v) for v in want) + 1e-6,
                      "BF16 output is the FP8 value times its row's scale",
                      f"max err {err:.6g} (bf16 relative 2^-9)")

        # engine#3858 review finding 1: the subnormal block. Compared exactly (the scale is 1.0
        # and m*2^-9 is exactly representable), so a decode that keeps the implicit leading 1 --
        # 2x..9x too large, and 0x07 == 0x0f -- cannot pass.
        subdir = os.path.join(tmp, "fp8-subnormal")
        os.makedirs(subdir)
        fp8_subnormal_checkpoint(subdir)
        subout = os.path.join(tmp, "fp8-subnormal.gguf")
        res = run(binary, [subdir, "--out", subout, "--dtype", "f32"])
        check(res.returncode == 0, "a subnormal-only FP8 checkpoint converts (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _sf, subst = read(subout)
            bad = []
            for gname, rows, cols in (("token_embd.weight", 32, 32), ("output.weight", 32, 32)):
                raw = bytes(memoryview(subst[gname].data))
                for k in range(rows * cols):
                    code = FP8_SUBNORMAL[((k // cols) * cols + (k % cols)) % len(FP8_SUBNORMAL)]
                    got = struct.unpack("<f", raw[k * 4:k * 4 + 4])[0]
                    want = fp8_e4m3(code)
                    if got != want:
                        bad.append((hex(code), got, want))
            check(not bad, "every E4M3 subnormal decodes exactly to m * 2^-9", str(bad[:4]))
            same(round(fp8_e4m3(0x07), 12), 0.013671875, "0x07 is 7 * 2^-9")
            check(fp8_e4m3(0x07) != fp8_e4m3(0x0F), "0x07 and 0x0F are different values (not 0.029296875 for both)")

        # engine#3858 review finding 2: the row index past 2^24 elements. Scales alternate 1.0 /
        # 1000.0, so a quotient that rounds into the neighbouring row is a 1000x error here.
        wdir = os.path.join(tmp, "fp8-wide")
        os.makedirs(wdir)
        fp8_wide_checkpoint(wdir)
        wout = os.path.join(tmp, "fp8-wide.gguf")
        res = run(binary, [wdir, "--out", wout, "--dtype", "bf16"])
        check(res.returncode == 0, "a 21,233,664-element weight converts (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _wf, wt = read(wout)
            raw = bytes(memoryview(wt["token_embd.weight"].data))
            total = WIDE_V * WIDE_H
            first_row = 2 ** 24 // WIDE_H - 2
            probes = [k for r in range(first_row, first_row + 64)
                      for k in (r * WIDE_H - 1, r * WIDE_H, r * WIDE_H + 1) if 0 < k < total]
            probes += list(range(0, total, 100003))
            bad = [(k, bf16_value(raw, k), WIDE_SCALE[k // WIDE_H])
                   for k in probes if bf16_value(raw, k) != WIDE_SCALE[k // WIDE_H]]
            check(not bad, "every probed element uses its own row's scale past 2^24 elements", str(bad[:4]))
            check(any(k > 2 ** 24 for k in probes),
                  "the probe set really is past 2^24 elements (the float bug needs that size)")

        # engine#3858 slice 5: OCP FP8 E5M2, the wider-range storage type Quark declares as
        # "fp8_e5m2". The code list is every one of the 256 byte values, so the embedding walks the
        # whole table (32x32 elements); the expected value is decode(code) * 0.75, and both factors are
        # exact in f32, so the comparison is bit-exact rather than inside a bound.
        e5dir = os.path.join(tmp, "fp8-e5m2")
        os.makedirs(e5dir)
        e5scales = fp8_checkpoint(e5dir, dtype="F8_E5M2", codes=list(range(256)))
        e5out = os.path.join(tmp, "fp8-e5m2.gguf")
        res = run(binary, [e5dir, "--out", e5out, "--dtype", "f32"])
        check(res.returncode == 0, "an F8_E5M2 checkpoint converts to f32 (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _ef, et = read(e5out)
            raw = bytes(memoryview(et["token_embd.weight"].data))
            bad, seen = [], set()
            for k in range(FV * FH):
                code = k % 256
                seen.add(code)
                got = struct.unpack("<f", raw[k * 4:k * 4 + 4])[0]
                want = fp8_e5m2(code) * 0.75
                if not same_float(got, want):
                    bad.append((hex(code), got, want))
            check(len(seen) == 256, "the E5M2 fixture really covers all 256 byte values", str(len(seen)))
            check(not bad, "every E5M2 code decodes bit-exactly (inf and NaN included)", str(bad[:4]))
            # An independent second instrument: a standalone g++ build of the same function, run over all
            # 256 codes against this reference, is what pinned these four numbers down -- the first draft
            # of this row asserted E4M3's limits (1.0 = 0x04, 65504 = 0x7C) and was wrong for E5M2.
            same(fp8_e5m2(0x3C), 1.0, "0x3C is 1.0 (e=15, m=0, bias 15)")
            same(fp8_e5m2(0x7B), 57344.0, "0x7B is the largest finite value, 57344 = 1.75 * 2^15")
            same(fp8_e5m2(0x01), 2.0 ** -16, "0x01 is the smallest subnormal, 2^-16 (not 2^-14)")
            check(math.isinf(fp8_e5m2(0x7C)) and fp8_e5m2(0x7C) > 0 and math.isnan(fp8_e5m2(0x7F)),
                  "0x7C is +inf and 0x7F is NaN, not more finite values (E4M3 has neither)")

        # `--dtype same` must widen E5M2 to BF16, and BF16 holds every finite E5M2 value exactly.
        e5b = os.path.join(tmp, "fp8-e5m2-same.gguf")
        res = run(binary, [e5dir, "--out", e5b])
        check(res.returncode == 0, "F8_E5M2 with no --dtype converts (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _bf, bt = read(e5b)
            same(bt["blk.0.attn_q.weight"].tensor_type, gguf.GGMLQuantizationType.BF16,
                 "F8_E5M2 widens to BF16 (the same rule E4M3 uses)")
            raw = bytes(memoryview(bt["blk.0.attn_q.weight"].data))
            rows, cols = FHEADS * FHD, FH
            bad = []
            for k in range(min(rows * cols, 4096)):
                r, c = divmod(k, cols)
                code = (r * cols + c) % 256
                got = bf16_value(raw, k)
                want = fp8_e5m2(code) * e5scales["model.layers.0.self_attn.q_proj.weight"][r]
                if not same_float(got, want):
                    bad.append((hex(code), got, want))
            check(not bad, "the BF16 arm is exact: every finite E5M2 value fits BF16", str(bad[:4]))

        # And the Q8_0 plan, which for FP8 is a real re-quantisation: within the f16 scale bound.
        e5q = os.path.join(tmp, "fp8-e5m2-q8.gguf")
        res = run(binary, [e5dir, "--out", e5q, "--quant", "q8_0"])
        check(res.returncode == 0, "an F8_E5M2 checkpoint converts with --quant q8_0 (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _qf, qt = read(e5q)
            same(qt["blk.0.attn_q.weight"].tensor_type, gguf.GGMLQuantizationType.Q8_0,
                 "F8_E5M2 with --quant q8_0 is stored as Q8_0")
            raw = bytes(memoryview(qt["blk.0.attn_q.weight"].data))
            rows, cols = FHEADS * FHD, FH
            got = dequantise_q8_0(raw, rows * cols)
            want = [fp8_e5m2((r * cols + c) % 256) * e5scales["model.layers.0.self_attn.q_proj.weight"][r]
                    for r in range(rows) for c in range(cols)]
            finite = [(g, w) for g, w in zip(got, want) if not math.isnan(w)]
            bound = max(abs(w) for _g, w in finite) * 2 ** -8 + 1e-9
            err = max(abs(g - w) for g, w in finite)
            check(err <= bound, "F8_E5M2 -> Q8_0 is within the f16 scale/127 bound",
                  f"max err {err:.6g} > bound {bound:.6g}")

        # engine#3857: the fp16 subnormal upcast, found by the accuracy gate's first run on a real
        # checkpoint. Compared EXACTLY -- mant * 2^-24 is exact in f32, 2^-14 is exact, and the
        # negative is exact -- so a branch that keeps one exponent too few (every value 2x small)
        # cannot pass on any element, and the 2^-14 control fails if the normal path is disturbed
        # instead. Both a 1-D tensor (the norm/attention biases that exposed it) and a 2-D one are
        # checked, because they reach the upcast by different write paths.
        sdir = os.path.join(tmp, "f16-subnormal")
        os.makedirs(sdir)
        swant = f16_subnormal_checkpoint(sdir)
        sout = os.path.join(tmp, "f16-subnormal.gguf")
        res = run(binary, [sdir, "--out", sout, "--dtype", "f32"])
        check(res.returncode == 0, "a subnormal-only fp16 checkpoint converts (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _sf, st = read(sout)
            bad = []
            for gname in ("output_norm.weight", "token_embd.weight"):
                raw = bytes(memoryview(st[gname].data))
                for k in range(len(raw) // 4):
                    got = struct.unpack("<f", raw[k * 4:k * 4 + 4])[0]
                    want = swant[k % len(swant)]
                    if got != want:
                        bad.append((gname, k, got, want))
            check(not bad, "every fp16 subnormal upcasts exactly to mant * 2^-24", str(bad[:4]))
            raw = bytes(memoryview(st["output_norm.weight"].data))
            same(struct.unpack("<f", raw[:4])[0], 2.0 ** -24,
                 "1 * 2^-24 is the smallest subnormal, 5.96e-08 (not half of it)")
            same(struct.unpack("<f", raw[40:44])[0], 2.0 ** -14,
                 "the smallest NORMAL, 2^-14, is unchanged by the subnormal branch")
            same(struct.unpack("<f", raw[44:48])[0], -513.0 * 2.0 ** -24,
                 "a negative subnormal keeps its sign and its value")

        # engine#3858 slice 6: Quark int8 weight-only. The layout is measured, not guessed: an I8 weight,
        # a 0-dim F16 `weight_scale` (per_tensor) or one per row (per_channel), and a scalar I8
        # `weight_zero_point`. x = (q - zp) * s, so the f32 arm is exact and says so.
        for label, kw in (("per_tensor", dict()),
                          ("per_channel", dict(per_channel=True)),
                          ("per_tensor with a zero point", dict(zp=3))):
            q8 = os.path.join(tmp, "int8-" + label.split()[0].replace("_", "-") + ("-zp" if "zero" in label else ""))
            os.makedirs(q8)
            i8_checkpoint(q8, **kw)
            q8out = os.path.join(tmp, os.path.basename(q8) + ".gguf")
            res = run(binary, [q8, "--out", q8out, "--dtype", "f32"])
            check(res.returncode == 0, f"a quark int8 checkpoint ({label}) converts to f32 (rc 0)",
                  res.stderr.strip())
            if res.returncode != 0:
                continue
            _q8f, q8t = read(q8out)
            zp = kw.get("zp", 0)
            # review ask (pi-npuload): every arm asserted on a SQUARE tensor, so a `dims_rev` slip that wrote
            # [out, in] would have left them byte-identical. attn_k/attn_v are the only non-square weights
            # (out 64, in 128), so they carry both the shape and the value check now.
            for gname, rows, cols in (("blk.0.attn_q.weight", I8HEADS * I8HD, I8H),
                                      ("blk.0.ffn_down.weight", I8FFN, I8H),
                                      ("blk.0.attn_k.weight", I8KV * I8HD, I8H),
                                      ("blk.0.attn_v.weight", I8KV * I8HD, I8H)):
                same([int(x) for x in q8t[gname].shape], [cols, rows], f"quark int8 ({label}): {gname} keeps [in, out]")
                raw = bytes(memoryview(q8t[gname].data))
                got = [struct.unpack("<f", raw[k * 4:k * 4 + 4])[0] for k in range(rows * cols)]
                want = i8_reference(rows, cols, per_channel=kw.get("per_channel", False), zp=zp)
                check(got == want, f"quark int8 ({label}): {gname} is exactly (q - zp) * s",
                      f"first diff {next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)}")

        # `--dtype same` on I8 has no I8 to keep, so it widens to BF16 (the FP8 rule), inside bf16's 2^-9.
        i8b = os.path.join(tmp, "int8-same.gguf")
        res = run(binary, [q8, "--out", i8b])
        check(res.returncode == 0, "quark int8 with no --dtype converts (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _bf, bt = read(i8b)
            same(bt["blk.0.attn_q.weight"].tensor_type, gguf.GGMLQuantizationType.BF16,
                 "quark int8 widens to BF16")
            raw = bytes(memoryview(bt["blk.0.attn_q.weight"].data))
            rows, cols = I8HEADS * I8HD, I8H
            got = [bf16_value(raw, k) for k in range(rows * cols)]
            want = i8_reference(rows, cols, zp=3)
            # BF16 keeps 7 explicit mantissa bits, so one rounding step is 2^-8 relative (half an ulp of
            # the binade) -- 2^-9 was the E4M3 row's figure and is one step too tight here.
            bound = max(abs(w) for w in want) * 2 ** -8 + 1e-9
            err = max(abs(a - b) for a, b in zip(got, want))
            check(err <= bound, "quark int8 -> BF16 is inside the bf16 half-ulp bound",
                  f"max err {err:.6g} > {bound:.6g}")

        # --quant q8_0 re-quantises int8 (the codes cannot be kept: Q8_0 has no zero point and a scalar
        # scale is not a per-32-block one), so it is checked inside its own bound rather than exactly.
        i8q = os.path.join(tmp, "int8-q8.gguf")
        res = run(binary, [q8, "--out", i8q, "--quant", "q8_0"])
        check(res.returncode == 0, "a quark int8 checkpoint converts with --quant q8_0 (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _qf, qt = read(i8q)
            same(qt["blk.0.attn_q.weight"].tensor_type, gguf.GGMLQuantizationType.Q8_0,
                 "quark int8 with --quant q8_0 is stored as Q8_0")
            raw = bytes(memoryview(qt["blk.0.attn_q.weight"].data))
            got = dequantise_q8_0(raw, rows * cols)
            want = i8_reference(rows, cols, zp=3)
            bound = max(abs(w) for w in want) * 2 ** -7 + 1e-9
            err = max(abs(a - b) for a, b in zip(got, want))
            check(err <= bound, "quark int8 -> Q8_0 stays inside the amax/127 + f16 bound",
                  f"max err {err:.6g} > {bound:.6g}")

        # refusals by name: no scale (the raw integers are not the weight), and a zero point that is not
        # the scalar int8 one (that is the packed W4A16 case, still refused).
        for label, kw, expect in (
                ("an int8 weight with no weight_scale", dict(drop_scale=True), "needs its weight_scale"),
                ("a 2-element zero point", dict(zp=1, zp_shape=[2]), "W4A16 zero point")):
            bd = os.path.join(tmp, "int8-bad-" + str(len(label)))
            os.makedirs(bd)
            i8_checkpoint(bd, **kw)
            res = run(binary, [bd, "--out", os.path.join(tmp, "int8-bad.gguf"), "--dtype", "f32"])
            check(res.returncode == 1 and expect in (res.stdout + res.stderr),
                  f"quark int8: {label} is refused, naming the reason",
                  (res.stdout + res.stderr).strip()[-200:])

        # engine#3858 slice 7: Quark's real_quantized uint4 export -- the same layout autoawq writes, under
        # Quark's names and packed with Quark's order_map. The f32 arm is what proves the nibble order: a
        # reader that assumed ascending nibbles would still produce a plausible Q4_1 file.
        qk = os.path.join(tmp, "quark-uint4")
        os.makedirs(qk)
        quark_int4_checkpoint(qk, group=32)
        qkout = os.path.join(tmp, "quark-uint4.gguf")
        res = run(binary, [qk, "--out", qkout, "--dtype", "f32"])
        check(res.returncode == 0, "a quark uint4 (pack_method reorder) checkpoint converts to f32 (rc 0)",
              res.stderr.strip())
        if res.returncode == 0:
            _kf, kt = read(qkout)
            for gname, rows, cols in (("blk.0.attn_q.weight", QH, QHEADS * QHD),
                                      ("blk.0.attn_k.weight", QH, QKV * QHD),
                                      ("blk.0.ffn_down.weight", QFFN, QH)):
                raw = bytes(memoryview(kt[gname].data))
                got = [struct.unpack("<f", raw[k * 4:k * 4 + 4])[0] for k in range(rows * cols)]
                want = quark_reference(rows, cols, 32)
                check(got == want, f"quark uint4: {gname} is exactly (q - z) * s in Quark's nibble order",
                      f"first diff {next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)}")

        qkq = os.path.join(tmp, "quark-uint4-q4.gguf")
        res = run(binary, [qk, "--out", qkq, "--quant", "q4_1"])
        check(res.returncode == 0, "a quark uint4 checkpoint converts with --quant q4_1 (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _qf, qt = read(qkq)
            same(qt["blk.0.attn_q.weight"].tensor_type, gguf.GGMLQuantizationType.Q4_1,
                 "quark uint4 with --quant q4_1 is stored as Q4_1 (codes kept)")
            raw = bytes(memoryview(qt["blk.0.attn_q.weight"].data))
            rows, cols = QH, QHEADS * QHD
            got = dequantise_q4_1(raw, rows, cols)
            want = quark_reference(rows, cols, 32)
            bound = max(abs(w) for w in want) * 2 ** -10 + 1e-9
            err = max(abs(a - b) for a, b in zip(got, want))
            check(err <= bound, "quark uint4 -> Q4_1 dequantises to (q - z) * s", f"max err {err:.6g} > {bound:.6g}")

        # engine#3858 slice 7 review: `dtype: int4` is signed (Quark's unpack sign-extends), so an int4 export
        # that DOES carry a zero point would decode 16 too high on every negative code. Refused by name.
        qint4 = os.path.join(tmp, "quark-int4-signed")
        os.makedirs(qint4)
        quark_int4_checkpoint(qint4, group=32, dtype="int4")
        res = run(binary, [qint4, "--out", os.path.join(tmp, "qint4.gguf"), "--dtype", "f32"])
        check(res.returncode == 1 and "two's complement" in (res.stdout + res.stderr),
              "a signed int4 quark export with a zero point is refused, naming the sign",
              (res.stdout + res.stderr).strip()[-200:])

        # a symmetric Quark int4 export stores two's complement codes and no zero point: refused by name
        qsym = os.path.join(tmp, "quark-uint4-sym")
        os.makedirs(qsym)
        quark_int4_checkpoint(qsym, group=32, symmetric=True)
        res = run(binary, [qsym, "--out", os.path.join(tmp, "qsym.gguf"), "--dtype", "f32"])
        check(res.returncode == 1 and "SYMMETRIC" in (res.stdout + res.stderr),
              "quark: a symmetric int4 export is refused, naming why",
              (res.stdout + res.stderr).strip()[-200:])

        # engine#3858 slice 2: a packed int4 checkpoint (AWQ, then GPTQ) kept as Q4_1, and the same
        # checkpoint dequantised to f32 -- the second is what proves the packing AXIS, because a
        # reader that has the two orientations swapped still produces a plausible Q4_1 file.
        for family, formats in (("awq", {}), ("gptq", {}),
                                ("gptq_v2", {"checkpoint_format": "gptq_v2"}),
                                ("gptq_v2_format", {"format": "gptq_v2"}),
                                ("gptq_v2_sidecar", {"checkpoint_format": "gptq_v2"}),
                                ("gptq_v2_compat", {"format": "gptq_v2"}),
                                ("gptq_v2_both", {"format": "gptq_v2", "checkpoint_format": "gptq_v2"})):
            idir = os.path.join(tmp, "int4-" + family)
            os.makedirs(idir)
            int4_checkpoint(idir, family="awq" if family == "awq" else "gptq", group=64, formats=formats)
            if family in ("gptq_v2_sidecar", "gptq_v2_compat"):
                config_path = os.path.join(idir, "config.json")
                with open(config_path) as f:
                    config = json.load(f)
                if family == "gptq_v2_sidecar":
                    sidecar = "quantize_config.json"
                    payload = config.pop("quantization_config")
                else:
                    sidecar = "quant_config.json"
                    payload = {"format": config["quantization_config"].pop("format")}
                with open(config_path, "w") as f:
                    json.dump(config, f)
                with open(os.path.join(idir, sidecar), "w") as f:
                    json.dump(payload, f)
            iout = os.path.join(tmp, f"int4-{family}.gguf")
            res = run(binary, [idir, "--out", iout, "--quant", "q4_1"])
            check(res.returncode == 0, f"a {family} int4 checkpoint converts with --quant q4_1 (rc 0)",
                  res.stderr.strip())
            if res.returncode == 0:
                ifields, itens = read(iout)
                same(ifields.get("general.file_type"), 3, f"{family}: general.file_type is Q4_1")
                same(sum(1 for k in itens if itens[k].tensor_type == gguf.GGMLQuantizationType.Q4_1), 7,
                     f"{family}: all seven 2-D Linears are Q4_1")
                for gname, in_n, out_n in (("blk.0.attn_q.weight", I4H, I4HEADS * I4HD),
                                           ("blk.0.ffn_down.weight", I4FFN, I4H)):
                    raw = bytes(memoryview(itens[gname].data))
                    got = dequantise_q4_1(raw, out_n, in_n)
                    want = int4_reference(family, in_n, out_n, 64)
                    bound = max(abs(w) for w in want) * 2 ** -10 + 1e-9
                    err = max(abs(a - b) for a, b in zip(got, want))
                    check(err <= bound, f"{family}: {gname} Q4_1 dequantises to (q - z) * s",
                          f"max err {err:.6g} > {bound:.6g}")
                    # independent layout check: gguf-py's dequantiser implements ggml's nibble map,
                    # so it disagrees with a writer that packs two consecutive elements per byte.
                    if np is not None:
                        import gguf.quants as _q
                        theirs = _q.dequantize(np.frombuffer(raw, dtype=np.uint8),
                                               gguf.GGMLQuantizationType.Q4_1)
                        check(len(theirs) == len(got) and
                              max(abs(float(a) - float(b)) for a, b in zip(theirs, got)) <= 1e-6,
                              f"{family}: {gname} matches gguf-py's own Q4_1 dequantiser",
                              "the block layout disagrees with ggml's")

            fout = os.path.join(tmp, f"int4-{family}-f32.gguf")
            res = run(binary, [idir, "--out", fout, "--dtype", "f32"])
            check(res.returncode == 0, f"{family}: the same int4 checkpoint dequantises to f32 (rc 0)",
                  res.stderr.strip())
            if res.returncode == 0:
                _df, dt = read(fout)
                for gname, in_n, out_n in (("blk.0.attn_q.weight", I4H, I4HEADS * I4HD),
                                           ("blk.0.attn_v.weight", I4H, I4KV * I4HD),
                                           ("blk.0.ffn_gate.weight", I4H, I4FFN),
                                           ("blk.0.ffn_down.weight", I4FFN, I4H)):
                    raw = bytes(memoryview(dt[gname].data))
                    got = [struct.unpack("<f", raw[k * 4:k * 4 + 4])[0] for k in range(in_n * out_n)]
                    want = int4_reference(family, in_n, out_n, 64)
                    check(got == want, f"{family}: {gname} is exactly (q - z) * s",
                          f"first diff {next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)}")

        # Both keys describe the same packing. Refuse conflicting or unknown layouts
        # before a plausible-looking file with incorrect zero points can be written.
        for label, formats, reason in (
                ("conflict", {"format": "gptq", "checkpoint_format": "gptq_v2"}, "conflicting"),
                ("bits", {"checkpoint_format": "gptq_v2", "bits": 8}, "4-bit packed weights"),
                ("unknown", {"checkpoint_format": "unknown"}, "unsupported GPTQ")):
            idir = os.path.join(tmp, "gptq-" + label)
            os.makedirs(idir)
            int4_checkpoint(idir, family="gptq", formats=formats)
            iout = idir + ".gguf"
            res = run(binary, [idir, "--out", iout])
            check(res.returncode == 1 and reason in res.stderr and not os.path.exists(iout),
                  f"GPTQ: refuse {label} format metadata", res.stderr.strip())

        for label, payload, reason in (
                ("layout", '{"format":"gptq"}', "conflicting"),
                ("method", '{"quant_method":"awq"}', "conflicting"),
                ("bits", '{"bits":8}', "4-bit packed weights"),
                ("malformed", "{", "invalid quantization metadata")):
            idir = os.path.join(tmp, "gptq-sidecar-" + label)
            os.makedirs(idir)
            int4_checkpoint(idir, family="gptq", formats={"checkpoint_format": "gptq_v2"})
            with open(os.path.join(idir, "quantize_config.json"), "w") as f:
                f.write(payload)
            iout = idir + ".gguf"
            res = run(binary, [idir, "--out", iout])
            check(res.returncode == 1 and reason in res.stderr and not os.path.exists(iout),
                  f"GPTQ: refuse {label} sidecar", res.stderr.strip())

        # engine#3858 slice 3: a compressed-tensors W4A16 (pack-quantized) checkpoint kept as Q4_1,
        # then dequantised to f32. The f32 arm is what proves the packing AXIS: [out, in/8] and
        # [in/8, out] swapped still yield a plausible Q4_1 block, only the f32 values disagree.
        ctdir = os.path.join(tmp, "ct-int4")
        os.makedirs(ctdir)
        ct_int4_checkpoint(ctdir, group=32)
        ctout = os.path.join(tmp, "ct-int4.gguf")
        res = run(binary, [ctdir, "--out", ctout, "--quant", "q4_1"])
        check(res.returncode == 0, "a compressed-tensors W4A16 checkpoint converts with --quant q4_1 (rc 0)",
              res.stderr.strip())
        if res.returncode == 0:
            cfields, ctens = read(ctout)
            same(cfields.get("general.file_type"), 3, "ct: general.file_type is Q4_1")
            same(sum(1 for k in ctens if ctens[k].tensor_type == gguf.GGMLQuantizationType.Q4_1), 7,
                 "ct: all seven 2-D Linears are Q4_1")
            for gname, in_n, out_n in (("blk.0.attn_q.weight", I4H, I4HEADS * I4HD),
                                       ("blk.0.ffn_down.weight", I4FFN, I4H)):
                raw = bytes(memoryview(ctens[gname].data))
                got = dequantise_q4_1(raw, out_n, in_n)
                want = ct_reference(in_n, out_n, 32)
                bound = max(abs(w) for w in want) * 2 ** -10 + 1e-9
                err = max(abs(a - b) for a, b in zip(got, want))
                check(err <= bound, f"ct: {gname} Q4_1 dequantises to (code - 8) * s",
                      f"max err {err:.6g} > {bound:.6g}")

        cfout = os.path.join(tmp, "ct-int4-f32.gguf")
        res = run(binary, [ctdir, "--out", cfout, "--dtype", "f32"])
        check(res.returncode == 0, "ct: the same checkpoint dequantises to f32 (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _cf, cft = read(cfout)
            for gname, in_n, out_n in (("blk.0.attn_q.weight", I4H, I4HEADS * I4HD),
                                       ("blk.0.attn_v.weight", I4H, I4KV * I4HD),
                                       ("blk.0.ffn_gate.weight", I4H, I4FFN),
                                       ("blk.0.ffn_down.weight", I4FFN, I4H)):
                raw = bytes(memoryview(cft[gname].data))
                got = [struct.unpack("<f", raw[k * 4:k * 4 + 4])[0] for k in range(in_n * out_n)]
                want = ct_reference(in_n, out_n, 32)
                check(got == want, f"ct: {gname} is exactly (code - 8) * s",
                      f"first diff {next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)}")

        # engine#3858 slice 10: ASYMMETRIC pack-quantized. The layout is measured on
        # cyankiwi/gemma-4-31B-it-AWQ-4bit (weight [out, in/8], scale [out, groups], weight_zero_point
        # [ceil(out/8), groups]) and the arithmetic on the writer: base.py packs the zero point through the
        # same pack_to_int32, so codes and zero points both carry the +8 offset and it cancels --
        # x = (code - zp) * s. The f32 arm is exact; a decode that reused the symmetric implicit 8 would be
        # off by (8 - zp) * s on every element.
        adir = os.path.join(tmp, "ct-asym")
        os.makedirs(adir)
        ct_int4_checkpoint(adir, group=32, symmetric=False, zero_point=True)
        aout = os.path.join(tmp, "ct-asym.gguf")
        res = run(binary, [adir, "--out", aout, "--dtype", "f32"])
        check(res.returncode == 0, "an asymmetric compressed-tensors checkpoint converts to f32 (rc 0)",
              res.stderr.strip())
        if res.returncode == 0:
            _af, at = read(aout)
            for gname, in_n, out_n in (("blk.0.attn_q.weight", I4H, I4HEADS * I4HD),
                                       ("blk.0.ffn_down.weight", I4FFN, I4H)):
                raw = bytes(memoryview(at[gname].data))
                got = [struct.unpack("<f", raw[k * 4:k * 4 + 4])[0] for k in range(in_n * out_n)]
                want = ct_reference_asym(in_n, out_n, 32)
                check(got == want, f"ct asymmetric: {gname} is exactly (code - zp) * s",
                      f"first diff {next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)}")

        aq = os.path.join(tmp, "ct-asym-q4.gguf")
        res = run(binary, [adir, "--out", aq, "--quant", "q4_1"])
        check(res.returncode == 0, "the asymmetric checkpoint converts with --quant q4_1 (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _aqf, aqt = read(aq)
            same(aqt["blk.0.attn_q.weight"].tensor_type, gguf.GGMLQuantizationType.Q4_1,
                 "ct asymmetric: attn_q is Q4_1 (codes kept, z in m)")
            raw = bytes(memoryview(aqt["blk.0.attn_q.weight"].data))
            got = dequantise_q4_1(raw, I4HEADS * I4HD, I4H)
            want = ct_reference_asym(I4H, I4HEADS * I4HD, 32)
            bound = max(abs(w) for w in want) * 2 ** -10 + 1e-9
            err = max(abs(a - b) for a, b in zip(got, want))
            check(err <= bound, "ct asymmetric -> Q4_1 dequantises to (code - zp) * s",
                  f"max err {err:.6g} > {bound:.6g}")
        # engine#3857: OPT. Three things a map entry cannot get right on its own -- the MLP width is ffn_dim,
        # the norm is a LayerNorm with layer_norm_epsilon (no rope keys at all), and the learned position
        # embedding ships two padding rows that the reference drops.
        odir = os.path.join(tmp, "opt")
        os.makedirs(odir)
        opt_checkpoint(odir)
        oout = os.path.join(tmp, "opt.gguf")
        res = run(binary, [odir, "--out", oout, "--dtype", "f32"])
        check(res.returncode == 0, "an OPT checkpoint converts (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            ofields, ot = read(oout)
            same(ofields.get("general.architecture"), "opt", "opt: general.architecture is opt")
            # stored as f32, so 1e-5 reads back as the nearest f32 rather than as the JSON literal
            eps = ofields.get("opt.attention.layer_norm_epsilon")
            check(isinstance(eps, float) and abs(eps - 1e-05) < 1e-12,
                  "opt: the norm is layer_norm_epsilon, not an rms epsilon", repr(eps))
            check("opt.rope.freq_base" not in ofields, "opt: no rope key is written (OPT has learned positions)")
            # the MLP width is ffn_dim; intermediate_size is absent from OPT's config.json
            same(tuple(int(x) for x in ot["blk.0.ffn_up.weight"].shape), (OH, OFFN), "opt: ffn_up is [hidden, ffn_dim]")
            same(tuple(int(x) for x in ot["blk.0.ffn_down.weight"].shape), (OFFN, OH), "opt: ffn_down is [ffn_dim, hidden]")
            # the two padding rows are dropped: OPOS rows survive, and row 0 is the source's row 2 (= 2/64)
            same(tuple(int(x) for x in ot["position_embd.weight"].shape), (OH, OPOS),
                 "opt: position_embd keeps max_position_embeddings rows, not two more")
            praw = bytes(memoryview(ot["position_embd.weight"].data))
            first = struct.unpack("<f", praw[0:4])[0]
            second_row = struct.unpack("<f", praw[OH * 4:OH * 4 + 4])[0]
            # each source row is 64 values of (row + col/64), so the slice shows up as 2.0 then 3.0
            same(round(first, 6), 2.0, "opt: position 0 is the source's third row (the +2 offset was dropped)")
            same(round(second_row, 6), 3.0, "opt: position 1 is the source's fourth row")
            same(ofields.get("tokenizer.ggml.model"), "gpt2", "opt: vocab.json + merges.txt gives a gpt2 BPE")

        # a real OPT config may omit layer_norm_eps (hf-internal-testing/tiny-random-OPTForCausalLM does):
        # the reference falls back to 1e-5, so a 0.0 default would silently change the numerics.
        onoeps = os.path.join(tmp, "opt-noeps")
        os.makedirs(onoeps)
        opt_checkpoint(onoeps, drop_eps=True)
        oeo = os.path.join(tmp, "opt-noeps.gguf")
        res = run(binary, [onoeps, "--out", oeo, "--dtype", "f32"])
        check(res.returncode == 0, "an OPT checkpoint without layer_norm_eps converts (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            oef, _oet = read(oeo)
            eps = oef.get("opt.attention.layer_norm_epsilon")
            check(isinstance(eps, float) and abs(eps - 1e-05) < 1e-12,
                  "opt: a missing layer_norm_eps falls back to 1e-5, not 0", repr(eps))

        # refusals, by name -- each one is a checkpoint shape a real export can produce
        for ci, (what, kw, expect) in enumerate((
                ("a zero point whose shape disagrees", dict(zero_point=True, zp_bad_shape=True), "ceil(out/8) x groups"),
                ("num_bits 3", dict(num_bits=3), "num_bits 3"),
                ("format gptq", dict(fmt="gptq"), "pack-quantized"),
                ("actorder set", dict(actorder="weight"), "actorder"),
                ("group 16", dict(group=16), "multiple"),
                ("no weight_scale", dict(drop="weight_scale"), "weight_scale"),
                ("a weight_shape the packed weight disagrees with", dict(bad_shape=True), "pre-pack shape is"))):
            rdir = os.path.join(tmp, f"ct-refuse-{ci}")   # the label's first word collides, the index does not
            os.makedirs(rdir)
            ct_int4_checkpoint(rdir, **kw)
            res = run(binary, [rdir, "--out", os.path.join(tmp, "ct-refuse.gguf"), "--quant", "q4_1"])
            check(res.returncode == 1 and expect in (res.stdout + res.stderr),
                  f"ct: {what} is refused, naming the reason",
                  (res.stdout + res.stderr).strip()[-220:])

        # the same checkpoint with no --quant still decodes (the families are independent of the plan)
        cnq = os.path.join(tmp, "ct-int4-bf16.gguf")
        res = run(binary, [ctdir, "--out", cnq])
        check(res.returncode == 0, "ct: a W4A16 checkpoint converts to bf16 without --quant (rc 0)",
              res.stderr.strip())

        # engine#3858 slice 4: Quark MXFP4 -> ggml MXFP4. The block shape is the same 32, so with
        # --quant mxfp4 the conversion is a repack and must be EXACT -- not "within E2M1 resolution",
        # which would also accept a reader that reordered the nibbles and changed nothing else.
        mxdir = os.path.join(tmp, "mxfp4")
        os.makedirs(mxdir)
        mxfp4_checkpoint(mxdir)
        mxout = os.path.join(tmp, "mxfp4.gguf")
        res = run(binary, [mxdir, "--out", mxout, "--quant", "mxfp4"])
        check(res.returncode == 0, "a Quark MXFP4 checkpoint converts with --quant mxfp4 (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            mfields, mtens = read(mxout)
            same(mfields.get("general.file_type"), 38, "general.file_type is MXFP4 (the only one llama.h defines)")
            same(sum(1 for k in mtens if mtens[k].tensor_type == gguf.GGMLQuantizationType.MXFP4), 7,
                 "all seven 2-D Linears are MXFP4")
            check(mtens["blk.0.attn_norm.weight"].tensor_type == gguf.GGMLQuantizationType.F32,
                  "a 1-D norm stays F32 in an MXFP4 file")
            for gname, in_n, out_n in (("blk.0.attn_q.weight", MX_H, MX_H),
                                       ("blk.0.ffn_down.weight", MX_FFN, MX_H),
                                       ("blk.0.ffn_gate.weight", MX_H, MX_FFN)):
                raw = bytes(memoryview(mtens[gname].data))
                want = mxfp4_expected_bytes(in_n, out_n)
                # the DECLARED shape, not just the bytes: the weights are non-square both ways, so a
                # transposed dims vector writes a well-formed file whose data still matches and would
                # otherwise pass every row here (engine#3858 review, the residual after the approve).
                same([int(x) for x in mtens[gname].shape], [in_n, out_n],
                     f"{gname}: MXFP4 is declared [in, out], not transposed")
                # BYTES, not decoded values: the halves of a block differ in every block here, so a
                # copy-through, a half swap or a high-nibble-first read all change this comparison.
                check(raw == want, f"{gname}: MXFP4 blocks are the Quark codes repacked, byte for byte",
                      f"len {len(raw)} vs {len(want)}, first diff "
                      f"{next((i for i, (a, b) in enumerate(zip(raw, want)) if a != b), None)}")

        # the dequantise path, which is what an oracle can compare against a parent
        mx32 = os.path.join(tmp, "mxfp4-f32.gguf")
        res = run(binary, [mxdir, "--out", mx32, "--dtype", "f32"])
        check(res.returncode == 0, "the same MXFP4 checkpoint dequantises to f32 (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _mf, mt2 = read(mx32)
            for gname, in_n, out_n in (("blk.0.attn_v.weight", MX_H, MX_H),
                                       ("blk.0.ffn_up.weight", MX_H, MX_FFN),
                                       ("blk.0.ffn_down.weight", MX_FFN, MX_H)):
                raw = bytes(memoryview(mt2[gname].data))
                want = f32_bytes(mxfp4_reference(in_n, out_n))
                same([int(x) for x in mt2[gname].shape], [in_n, out_n],
                     f"{gname}: the f32 file is still declared [in, out]")
                # float BYTES again: Python says -0.0 == 0.0, so a decode that loses the sign of code 8
                # would pass a value comparison and must not pass this one. The fixture's block 0 carries
                # e = 0 and e = 0xFF, so the 2^-128 and 2^127 arms are exercised here too.
                check(raw == want, f"{gname}: f32 is exactly ggml's E2M1-doubled x E8M0-half decode",
                      f"len {len(raw)} vs {len(want)}, first diff "
                      f"{next((i for i, (a, b) in enumerate(zip(raw, want)) if a != b), None)}")

        # refusals
        badmx = os.path.join(tmp, "mxfp4-badin")
        os.makedirs(badmx)
        mxfp4_checkpoint(badmx, hidden=112)
        res = run(binary, [badmx, "--out", os.path.join(tmp, "badmx.gguf"), "--quant", "mxfp4"])
        check(res.returncode == 1 and "block" in res.stderr,
              "an input that is not a whole number of MXFP4 blocks is refused", res.stderr.strip())

        badsc = os.path.join(tmp, "mxfp4-badscale")
        os.makedirs(badsc)
        mxfp4_checkpoint(badsc, bad_scale="self_attn.q_proj.weight")
        res = run(binary, [badsc, "--out", os.path.join(tmp, "badsc.gguf"), "--quant", "mxfp4"])
        check(res.returncode == 1 and "but its scale is not" in res.stderr,
              "an MXFP4 scale whose width is not out x in/32 is refused, naming both shapes",
              res.stderr.strip())

        # engine#3858 slice 4 review: the shape is not the whole story. A packed int4 at the same block width
        # is shape-identical, so a checkpoint that DECLARES what its weights are must be held to it.
        decl = os.path.join(tmp, "mxfp4-int4decl")
        os.makedirs(decl)
        mxfp4_checkpoint(decl, declare={"quant_method": "quark",
                                        "global_quant_config": {"weight": {"dtype": "int4", "group_size": 32}}})
        res = run(binary, [decl, "--out", os.path.join(tmp, "int4decl.gguf"), "--quant", "mxfp4"])
        check(res.returncode == 1 and "declares weight dtype" in res.stderr,
              "MXFP4's shape with a config that declares int4 weights is refused, not repacked as E2M1",
              res.stderr.strip())

        grp = os.path.join(tmp, "mxfp4-group16")
        os.makedirs(grp)
        mxfp4_checkpoint(grp, declare={"quant_method": "quark",
                                       "global_quant_config": {"weight": {"dtype": "fp4", "group_size": 16}}})
        res = run(binary, [grp, "--out", os.path.join(tmp, "group16.gguf"), "--quant", "mxfp4"])
        check(res.returncode == 1 and "group_size 16" in res.stderr,
              "a declared group_size other than the file's 32 is refused, naming both", res.stderr.strip())

        # ... and a declaration that agrees still converts: the guard must not block a real Quark export.
        fp4decl = os.path.join(tmp, "mxfp4-fp4decl")
        os.makedirs(fp4decl)
        mxfp4_checkpoint(fp4decl, declare={"quant_method": "quark",
                                           "global_quant_config": {"weight": {"dtype": "fp4", "group_size": 32}}})
        res = run(binary, [fp4decl, "--out", os.path.join(tmp, "fp4decl.gguf"), "--quant", "mxfp4"])
        check(res.returncode == 0,
              "a checkpoint that declares fp4 / group 32 still converts (the guard is not a wall)",
              res.stderr.strip())

        res = run(binary, [ckpt, "--out", os.path.join(tmp, "dense-mxfp4.gguf"), "--quant", "mxfp4"])
        check(res.returncode == 1 and "not MXFP4" in res.stderr,
              "--quant mxfp4 on a checkpoint with no U8 weight pair is refused", res.stderr.strip())

        # engine#3858 slice 9: an export carrying `input_rotation` matrices is refused by name. Found by
        # pointing the oracle below at amd-quark/internal-testing-qwen3_0.6b-mxfp4-hadamard, which carries 140
        # I8 `input_rotation` matrices and used to fail with the generic "no GGUF name" error. The rotation is
        # what is fatal, not the storage format -- this fixture is an AWQ-family int4 checkpoint.
        rotdir = os.path.join(tmp, "rotated")
        os.makedirs(rotdir)
        int4_checkpoint(rotdir, group=64,
                        extra=("model.layers.0.mlp.gate_proj.input_rotation", [64, 64], "I8", b"\x01" * (64 * 64)))
        res = run(binary, [rotdir, "--out", os.path.join(tmp, "rot.gguf"), "--quant", "q4_1"])
        check(res.returncode == 1 and "input_rotation matrices" in (res.stdout + res.stderr),
              "an export with input_rotation matrices is refused by name, naming the rotation", (res.stdout + res.stderr).strip()[-200:])

        # engine#3858 review pattern: an oracle against the model's own fp16 parent, opt-in because the
        # pair is ~2 GB. HF2GGUF_MXFP4_ORACLE=<dir with mxfp4/ parent/>
        mxroot = os.environ.get("HF2GGUF_MXFP4_ORACLE")
        if not mxroot:
            print("SKIP hf2gguf mxfp4 oracle: set HF2GGUF_MXFP4_ORACLE=<dir with mxfp4/ parent/> to decode "
                  "amd-quark/internal-testing-qwen3_0.6b-mxfp4-hadamard against Qwen/Qwen3-0.6B")
        else:
            # the parent is sharded (Qwen3-1.7B is 2 files), so resolve the tensor's shard from the index
            mxparent_dir = os.path.join(mxroot, "parent")
            mx_index = os.path.join(mxparent_dir, "model.safetensors.index.json")
            mxsrc = os.path.join(mxroot, "mxfp4")
            oout = os.path.join(tmp, "oracle-mxfp4.gguf")
            res = run(binary, [mxsrc, "--out", oout, "--dtype", "f32"])
            # engine#3858 slice 9: amd-quark's published MXFP4 "hadamard" checkpoint carries 140 I8
            # `input_rotation` matrices -- the rotation its quantiser applied to the activations before
            # quantising. GGUF has no op to re-apply it, so the only honest outcome for that file is a named
            # refusal; for a non-rotated export the decode is checked against the fp16 parent as before.
            rotated = sorted(k for k in safetensors_names(os.path.join(mxsrc, "model.safetensors"))
                             if k.endswith(".input_rotation"))
            if rotated:
                check(res.returncode == 1 and "input_rotation matrices" in (res.stdout + res.stderr),
                      "oracle: an export with input_rotation matrices is refused by name, never silently decoded",
                      (res.stdout + res.stderr).strip()[-240:])
                print(f"     oracle: {len(rotated)} input_rotation tensors -> refused "
                      f"(correct: GGUF/llama.cpp has no rotation op)")
            else:
                check(res.returncode == 0, "oracle: the published Quark MXFP4 checkpoint converts (rc 0)",
                      res.stderr.strip())
            if not rotated and res.returncode == 0:
                _of, ot = read(oout)
                for gname, hfname in (("blk.0.ffn_down.weight", "model.layers.0.mlp.down_proj.weight"),
                                      ("blk.0.ffn_gate.weight", "model.layers.0.mlp.gate_proj.weight"),
                                      ("blk.0.attn_output.weight", "model.layers.0.self_attn.o_proj.weight")):
                    if gname not in ot:
                        continue
                    raw = bytes(memoryview(ot[gname].data))
                    got = [struct.unpack("<f", raw[k * 4:k * 4 + 4])[0]
                           for k in range(0, len(raw) // 4, ORACLE_STRIDE)]
                    if os.path.exists(mx_index):
                        with open(mx_index) as mxf:
                            shard = json.load(mxf)["weight_map"][hfname]
                        want = read_safetensors_tensor(os.path.join(mxparent_dir, shard), hfname)
                    else:
                        want = read_safetensors_tensor(os.path.join(mxparent_dir, "model.safetensors"), hfname)
                    want = want[::ORACLE_STRIDE][:len(got)]
                    c = cosine(got, want)
                    print(f"     mxfp4 {gname:28s} cosine {c:.4f} against the fp16 parent")
                    check(c >= ORACLE_FLOOR, f"oracle: mxfp4 {gname} tracks its fp16 parent", f"cosine {c:.3f}")

        # engine#3858 slice 8: act-order (GPTQ desc_act). g_idx sends each INPUT to its own group, so the
        # per-column decode is exact but a 32-wide quantised block cannot hold it.
        act = os.path.join(tmp, "int4-actorder")
        os.makedirs(act)
        act_gidx = lambda i, g: ((i // g) + (i // 32) % 2) % 2      # two groups over 128 inputs, not i // g
        int4_checkpoint(act, group=64, g_idx=act_gidx)
        res = run(binary, [act, "--out", os.path.join(tmp, "act.gguf"), "--quant", "q4_1"])
        check(res.returncode == 1 and "act-order" in res.stderr and "llama-quantize" in res.stderr,
              "act-order with --quant q4_1 is refused, naming the reason and the two-pass route",
              res.stderr.strip())
        # the refusal says WHERE the reordering lives -- g_idx picks the group per input, the columns stay in
        # model order. That is the sentence the old "g_idx is not the identity" refusal carried, and it is the
        # one a reader needs to trust the exact-decode arm below.
        check("reorders which group each input reads" in res.stderr,
              "the refusal says the reordering is in the group each input reads, not the column order",
              res.stderr.strip())

        actout = os.path.join(tmp, "int4-actorder-f32.gguf")
        res = run(binary, [act, "--out", actout, "--dtype", "f32"])
        check(res.returncode == 0, "the same act-order checkpoint decodes with --dtype f32 (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _af, at = read(actout)
            for gname, rows, cols in (("blk.0.attn_q.weight", I4H, I4HEADS * I4HD),
                                      ("blk.0.ffn_down.weight", I4FFN, I4H)):
                raw = bytes(memoryview(at[gname].data))
                got = [struct.unpack("<f", raw[k * 4:k * 4 + 4])[0] for k in range(rows * cols)]
                want = int4_reference_gidx("awq", rows, cols, 64, act_gidx)
                check(got == want, f"act-order: {gname} is exactly (q - g_idx[i]'s z) * s",
                      f"first diff {next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)}")

        narrow = os.path.join(tmp, "int4-group16")
        os.makedirs(narrow)
        int4_checkpoint(narrow, group=16)
        res = run(binary, [narrow, "--out", os.path.join(tmp, "g16.gguf"), "--quant", "q4_1"])
        check(res.returncode == 1 and "multiples of 32" in res.stderr,
              "a group smaller than a Q4_1 block is refused", res.stderr.strip())

        # engine#3858 hardening: the 32-alignment rule is a Q4_1-block rule. The exact decode reads one
        # group per column and needs no 32-wide block, so the same group-16 checkpoint must decode with
        # --dtype f32 (it was refused with the Q4_1 message instead) and be exact.
        g16out = os.path.join(tmp, "int4-group16-f32.gguf")
        res = run(binary, [narrow, "--out", g16out, "--dtype", "f32"])
        check(res.returncode == 0,
              "a group-16 packed int4 checkpoint decodes exactly with --dtype f32 (rc 0)", res.stderr.strip())
        if res.returncode == 0:
            _gf, gt = read(g16out)
            for gname, in_n, out_n in (("blk.0.attn_q.weight", I4H, I4HEADS * I4HD),
                                       ("blk.0.ffn_down.weight", I4FFN, I4H)):
                raw = bytes(memoryview(gt[gname].data))
                got = [struct.unpack("<f", raw[k * 4:k * 4 + 4])[0] for k in range(in_n * out_n)]
                want = int4_reference("awq", in_n, out_n, 16)
                check(got == want, f"group-16: {gname} is exactly (q - z) * s with g = i // 16",
                      f"first diff {next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)}")

        # engine#3858 hardening: --quant q8_0 over a packed-int4 checkpoint re-quantises the decoded
        # weight into Q8_0 blocks. Before the fix all four families took the element loop with
        # out_elem == 0 (Q8_0 carries blocks) and died with SIGSEGV (rc -11), no file written.
        def q8_0_packed(slug, dirpath, ref_fn):
            out = os.path.join(tmp, f"int4q8-{slug}.gguf")
            res = run(binary, [dirpath, "--out", out, "--quant", "q8_0"])
            check(res.returncode == 0, f"{slug}: packed int4 converts with --quant q8_0 (rc 0)", res.stderr.strip())
            if res.returncode != 0:
                return
            qf, qt = read(out)
            same(qf.get("general.file_type"), 7, f"{slug}: general.file_type is Q8_0")
            for n in ("blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
                      "blk.0.attn_output.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
                      "blk.0.ffn_down.weight"):
                check(qt[n].tensor_type == gguf.GGMLQuantizationType.Q8_0,
                      f"{slug}: {n} is Q8_0", str(qt[n].tensor_type))
            for gname, in_n, out_n in (("blk.0.attn_q.weight", I4H, I4HEADS * I4HD),
                                       ("blk.0.ffn_down.weight", I4FFN, I4H)):
                raw = bytes(memoryview(qt[gname].data))
                got = dequantise_q8_0(raw, in_n * out_n)
                want = ref_fn(in_n, out_n)
                amax = max(abs(w) for w in want)
                bound = amax / 127.0 / 2.0 * 1.002 + amax * 2 ** -10 + 1e-6
                err = max(abs(a - b) for a, b in zip(got, want))
                check(err <= bound, f"{slug}: {gname} Q8_0 re-quantises the decoded (q - z) * s",
                      f"max err {err:.6g} > bound {bound:.6g}")

        for fam in ("awq", "gptq"):
            q8dir = os.path.join(tmp, "int4q8-" + fam)
            os.makedirs(q8dir)
            int4_checkpoint(q8dir, family=fam, group=64)
            q8_0_packed(fam, q8dir, lambda i, o, f=fam: int4_reference(f, i, o, 64))
        q8ct = os.path.join(tmp, "int4q8-ct")
        os.makedirs(q8ct)
        ct_int4_checkpoint(q8ct, group=32)
        q8_0_packed("ct", q8ct, lambda i, o: ct_reference(i, o, 32))
        q8cta = os.path.join(tmp, "int4q8-ct-asym")
        os.makedirs(q8cta)
        ct_int4_checkpoint(q8cta, group=32, symmetric=False, zero_point=True)
        q8_0_packed("ct-asym", q8cta, lambda i, o: ct_reference_asym(i, o, 32))
        q8qk = os.path.join(tmp, "int4q8-quark")
        os.makedirs(q8qk)
        quark_int4_checkpoint(q8qk, group=32)
        q8_0_packed("quark", q8qk, lambda i, o: quark_reference(i, o, 32))

        # engine#3858 hardening: auto-gptq packs (z - 1) for z in 1..15, so a GPTQ zero-point nibble of 15
        # (z = 16) is not a value the packer writes. A corrupt/foreign file carrying it used to decode
        # (code - 16) * s with no refusal; the converter now says so by name.
        znib = os.path.join(tmp, "int4-gptq-zn15")
        os.makedirs(znib)
        int4_checkpoint(znib, family="gptq", group=64, zeros_fn=lambda g, j: 16)
        res = run(binary, [znib, "--out", os.path.join(tmp, "zn15.gguf"), "--dtype", "f32"])
        check(res.returncode == 1 and "zero-point nibble 15" in res.stderr and "z = 16" in res.stderr,
              "a GPTQ zero-point nibble of 15 (z = 16) is refused, naming the value", res.stderr.strip())

        v2nib = os.path.join(tmp, "int4-gptq-v2-zn15")
        os.makedirs(v2nib)
        int4_checkpoint(v2nib, family="gptq", group=64, zeros_fn=lambda g, j: 15,
                        formats={"checkpoint_format": "gptq_v2"})
        res = run(binary, [v2nib, "--out", os.path.join(tmp, "v2zn15.gguf"), "--dtype", "f32"])
        check(res.returncode == 0, "GPTQ v2 stores zero point 15 directly", res.stderr.strip())

        noscales = os.path.join(tmp, "int4-noscales")
        os.makedirs(noscales)
        int4_checkpoint(noscales, drop="scales")
        res = run(binary, [noscales, "--out", os.path.join(tmp, "ns.gguf"), "--quant", "q4_1"])
        check(res.returncode == 1 and ".scales" in res.stderr,
              "a packed weight with no scales is refused, naming the missing tensor", res.stderr.strip())

        # A checkpoint that declares compressed-tensors but carries AWQ's tensors (qweight/qzeros/
        # scales, no weight_packed) is not the pack-quantized layout: slice 3 refuses it on the missing
        # config_groups rather than reading it with AWQ's rules.
        ct = os.path.join(tmp, "int4-ct")
        os.makedirs(ct)
        int4_checkpoint(ct, family="compressed-tensors")
        res = run(binary, [ct, "--out", os.path.join(tmp, "ct.gguf"), "--quant", "q4_1"])
        check(res.returncode == 1 and "pack-quantized" in res.stderr,
              "compressed-tensors with AWQ's tensor names is refused, naming the format it would need",
              res.stderr.strip())

        res = run(binary, [ckpt, "--out", os.path.join(tmp, "dense-q4.gguf"), "--quant", "q4_1"])
        check(res.returncode == 1 and "not AWQ, GPTQ or compressed-tensors" in res.stderr,
              "--quant q4_1 on a checkpoint with no packed weight is refused", res.stderr.strip())

        # refusals of the earlier slices still hold

        odd = os.path.join(tmp, "fp8-oddrow")
        os.makedirs(odd)
        fp8_checkpoint(odd, odd_row=True)
        res = run(binary, [odd, "--out", os.path.join(tmp, "odd.gguf"), "--quant", "q8_0"])
        check(res.returncode == 1 and "32" in res.stderr and "down_proj" in res.stderr,
              "a row that is not a multiple of 32 is refused, naming the tensor", res.stderr.strip())

        zp = os.path.join(tmp, "fp8-zeropoint")
        os.makedirs(zp)
        fp8_checkpoint(zp, extra=("model.layers.0.self_attn.q_proj.weight_zero_point", [FHEADS * FHD], "U8",
                                  b"\x00" * (FHEADS * FHD)))
        res = run(binary, [zp, "--out", os.path.join(tmp, "zp.gguf")])
        check(res.returncode == 1 and "AWQ" in res.stderr,
              "a zero point is refused as the int4 family it belongs to", res.stderr.strip())

        orphan = os.path.join(tmp, "fp8-orphan")
        os.makedirs(orphan)
        fp8_checkpoint(orphan, extra=("model.layers.0.mlp.nothing_scale", [1], "F32", struct.pack("<f", 1.0)))
        res = run(binary, [orphan, "--out", os.path.join(tmp, "orphan.gguf")])
        check(res.returncode == 1 and "nothing_scale" in res.stderr,
              "a scale whose weight is missing is refused, not dropped", res.stderr.strip())

        # refusals: nothing written, and the reason names the thing
        bad_arch = os.path.join(tmp, "bad-arch")
        os.makedirs(bad_arch)
        checkpoint(bad_arch, arch="BogusForCausalLM")
        out_bad = os.path.join(tmp, "bad-arch.gguf")
        res = run(binary, [bad_arch, "--out", out_bad])
        check(res.returncode == 1, "an architecture with no map is refused (rc 1)", str(res.returncode))
        check("BogusForCausalLM" in res.stderr and "qwen3" in res.stderr, "the refusal names the arch and what it knows",
              res.stderr.strip())
        check(not os.path.exists(out_bad), "an unknown architecture writes no file")

        unmapped = os.path.join(tmp, "unmapped")
        os.makedirs(unmapped)
        checkpoint(unmapped, extra=("model.layers.0.mystery.weight", [H], "F16"))
        out_unmapped = os.path.join(tmp, "unmapped.gguf")
        res = run(binary, [unmapped, "--out", out_unmapped])
        check(res.returncode == 1, "an unmapped tensor is refused, not dropped (rc 1)", str(res.returncode))
        check("model.layers.0.mystery.weight" in res.stderr, "the refusal names the tensor", res.stderr.strip())
        # engine#3857 slice 12 review: the refusal also names the TABLE and its provenance. A reviewer hit
        # seven red arms from a build whose generated map lacked a row the pin carries; if the message had
        # said "N rows from llama.cpp <sha>" the mismatch would have been visible in one line.
        check(re.search(r"map: \d+ rows from llama\.cpp [0-9a-f]{8}\b", res.stderr),
              "the refusal names the map's size and the llama.cpp commit it came from", res.stderr.strip())
        check(not os.path.exists(out_unmapped), "a refusal writes no file")

        res = run(binary, [ckpt, "--out", os.path.join(tmp, "x.gguf"), "--dtype", "q4_k"])
        check(res.returncode == 1 and "q4_k" in res.stderr, "an unsupported dtype is refused by name", res.stderr.strip())

        # engine#3857 step 2: the gpt2 family. Every name is different, the weights are Conv1D, the mask
        # has to be skipped, and the tokenizer is the vocab.json path with gpt-2's own pre.
        g2 = os.path.join(tmp, "tiny-gpt2")
        os.makedirs(g2)
        gpt2_checkpoint(g2)
        g2out = os.path.join(tmp, "tiny-gpt2.gguf")
        g2res = run(binary, [g2, "--out", g2out, "--dtype", "f16"])
        check(g2res.returncode == 0, "a gpt2 checkpoint converts (rc 0)", g2res.stderr.strip())
        if g2res.returncode == 0:
            check("dropped" in g2res.stdout, "the skipped causal mask is reported, not silent", g2res.stdout.strip())
            f2, t2 = read(g2out)
            same(f2.get("general.architecture"), "gpt2", "general.architecture is gpt2")
            for key, want in (("block_count", GL), ("context_length", GCTX), ("embedding_length", GH),
                              ("feed_forward_length", 4 * GH), ("vocab_size", GV)):
                same(f2.get(f"gpt2.{key}"), want, f"gpt2.{key} is {want}")
            eps = f2.get("gpt2.attention.layer_norm_epsilon")
            check(abs(float(eps) - 1e-05) < 1e-12, "gpt2.attention.layer_norm_epsilon travels", str(eps))
            same(f2.get("tokenizer.ggml.pre"), "gpt-2", "tokenizer.ggml.pre is gpt-2")
            same(f2.get("tokenizer.ggml.add_bos_token"), False,
                 "no tokenizer_config.json means no BOS, like the reference writer")
            same(f2.get("tokenizer.ggml.merges"), ["a b", "#c d", "e f"],
                 "only the first merges.txt line is a comment")

            # the map: every block tensor, and no mask
            same(tuple(int(x) for x in t2["blk.0.attn_qkv.weight"].shape), (GH, 3 * GH),
                 "c_attn [in, out] becomes attn_qkv, ne0 = in")
            same(tuple(int(x) for x in t2["blk.0.ffn_up.weight"].shape), (GH, 4 * GH), "c_fc is ffn_up")
            same(tuple(int(x) for x in t2["blk.0.ffn_down.weight"].shape), (4 * GH, GH), "mlp c_proj is ffn_down")
            same(tuple(int(x) for x in t2["blk.0.attn_output.weight"].shape), (GH, GH), "attn c_proj is attn_output")
            same(tuple(int(x) for x in t2["blk.0.attn_norm.weight"].shape), (GH,), "ln_1 is attn_norm")
            same(tuple(int(x) for x in t2["blk.0.ffn_norm.weight"].shape), (GH,), "ln_2 is ffn_norm")
            same(tuple(int(x) for x in t2["token_embd.weight"].shape), (GH, GV), "wte is token_embd")
            same(tuple(int(x) for x in t2["position_embd.weight"].shape), (GH, GCTX), "wpe is position_embd")
            same(tuple(int(x) for x in t2["output_norm.weight"].shape), (GH,), "ln_f is output_norm")
            check("output.weight" not in t2, "a tied head writes no output.weight")
            same([n for n in t2 if "masked_bias" in n or "attn_bias" in n], [],
                 "the causal mask buffer never becomes a tensor")
            same([n for n in t2 if len(t2[n].shape) > 3], [], "no 4-D tensor reaches the file")
            same(int(t2["position_embd.weight"].tensor_type), 0,
                 "position_embd stays F32 (llama.cpp never narrows it)")

            # the transpose itself, on values, not only on shapes
            ck = os.path.join(g2, "model.safetensors")
            src = read_safetensors_tensor(ck, "h.0.attn.c_attn.weight")   # [GH, 3*GH], row major
            if np is None:
                print("SKIP hf2gguf convert: no numpy, the transpose is unchecked by value")
            else:
                got = np.asarray(t2["blk.0.attn_qkv.weight"].data, dtype=np.float32)
                want = np.asarray(src, dtype=np.float32).reshape(GH, 3 * GH).T
                if want.shape != got.shape:      # gguf-py presents [ne1, ne0], torch order
                    want = want.T
                same(got.shape, want.shape, "attn_qkv has c_attn's transposed shape")
                same(bool(np.allclose(got, want, atol=1e-3)), True,
                     "attn_qkv holds c_attn transposed, element for element")

        # engine#3857 slice 14: gpt-oss -- stacked experts, fused gate/up, sinks, sliding window, and rope
        # under the newer `rope_parameters` nesting. Every transform is a pure permutation, so the arms below
        # compare ELEMENTS, not shapes: a split that walked the wrong axis would still have the right shape.
        osdir = os.path.join(tmp, "gptoss")
        os.makedirs(osdir)
        gptoss_checkpoint(osdir)
        badwin = os.path.join(tmp, "gptoss-window")
        os.makedirs(badwin)
        gptoss_checkpoint(badwin)
        config_path = os.path.join(badwin, "config.json")
        with open(config_path) as fh:
            cfg_window = json.load(fh)
        for window in (None, 0, -1, 1.5, True, 2**32):
            if window is None:
                del cfg_window["sliding_window"]
            else:
                cfg_window["sliding_window"] = window
            with open(config_path, "w") as fh:
                json.dump(cfg_window, fh)
            out_window = os.path.join(tmp, f"window-{window}.gguf")
            wr = run(binary, [badwin, "--out", out_window])
            check(wr.returncode == 1 and "sliding_window" in wr.stderr and not os.path.exists(out_window),
                  f"GPT-OSS rejects invalid sliding_window {window!r} before export", wr.stderr.strip())
        fp_only = os.path.join(tmp, "float-as-mx.gguf")
        fr = run(binary, [osdir, "--out", fp_only, "--quant", "mxfp4"])
        check(fr.returncode == 1 and "not MXFP4" in fr.stderr and not os.path.exists(fp_only),
              "GPT-OSS float weights cannot claim MXFP4", fr.stderr.strip())
        osout = os.path.join(tmp, "gptoss.gguf")
        osr = run(binary, [osdir, "--out", osout, "--dtype", "f32"])
        check(osr.returncode == 0, "a gpt-oss checkpoint converts (rc 0)", osr.stderr.strip())
        if osr.returncode == 0:
            of, ot = read(osout)
            same(of.get("general.file_type"), 0, "float GPT-OSS remains F32")
            same(of.get("general.architecture"), gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.GPT_OSS],
                 "GPT-OSS architecture matches the pinned GGUF schema")
            check(not any(key.startswith("gpt_oss.") for key in of), "no HF-only metadata prefix")
            check("blk.0.attn_sinks.weight" in ot and "blk.0.attn_sinks" not in ot,
                  "GPT-OSS sinks match the loader's weight name")
            # the keys the reference writes (conversion/gpt_oss.py:128-131 + TextModel.set_gguf_parameters)
            same(of.get("gpt-oss.block_count"), 1, "block_count")
            same(of.get("gpt-oss.embedding_length"), OSH, "embedding_length is hidden_size")
            same(of.get("gpt-oss.feed_forward_length"), OSFF, "feed_forward_length is intermediate_size")
            same(of.get("gpt-oss.expert_count"), OSE, "expert_count is num_local_experts")
            same(of.get("gpt-oss.expert_used_count"), 1, "expert_used_count is num_experts_per_tok")
            same(of.get("gpt-oss.expert_feed_forward_length"), OSFF,
                 "expert_feed_forward_length comes from intermediate_size: gpt-oss has no dense MLP and "
                 "states no moe_intermediate_size, so the generic MoE block would otherwise refuse")
            same(of.get("gpt-oss.attention.head_count"), OSHEADS, "head_count")
            same(of.get("gpt-oss.attention.head_count_kv"), OSKV, "head_count_kv")
            same(of.get("gpt-oss.attention.key_length"), OSHD, "key_length is the config's head_dim")
            same(of.get("gpt-oss.attention.value_length"), OSHD, "value_length is head_dim")
            same(of.get("gpt-oss.attention.sliding_window"), 4, "attention.sliding_window travels")
            # f32 cannot hold 1e-5 exactly (9.9999997e-06), so this one compares with a tolerance
            check(abs(of.get("gpt-oss.attention.layer_norm_rms_epsilon", 0.0) - 1e-5) < 1e-12,
                  "rms eps", repr(of.get("gpt-oss.attention.layer_norm_rms_epsilon")))
            # the nesting that would otherwise convert a wrong model: no top-level rope_theta exists, so a
            # reader that only knows `rope_scaling` would silently write 10000 instead of 150000
            # the published card's shape: top-level rope_theta plus a rope_scaling object
            same(of.get("gpt-oss.rope.freq_base"), 150000.0, "rope.freq_base is the card's top-level rope_theta")
            # ... and the scaling itself, which the loader needs or it quietly uses factor 1.0
            same(of.get("gpt-oss.rope.scaling.type"), "yarn", "rope.scaling.type is yarn")
            same(of.get("gpt-oss.rope.scaling.factor"), 32.0, "rope.scaling.factor is the card's 32")
            same(of.get("gpt-oss.rope.scaling.original_context_length"), 64,
                 "rope.scaling.original_context_length is original_max_position_embeddings")
            same(of.get("gpt-oss.rope.scaling.yarn_beta_fast"), 32.0, "yarn_beta_fast")
            same(of.get("gpt-oss.rope.scaling.yarn_beta_slow"), 1.0, "yarn_beta_slow")
            same(of.get("gpt-oss.rope.scaling.yarn_truncate"), False, "yarn_truncate")

            # the transformers-5.x re-save nests the same fields under rope_parameters and drops the
            # top-level theta; it must reach the same header
            osre = os.path.join(tmp, "gptoss-resaved")
            os.makedirs(osre)
            gptoss_checkpoint(osre, resaved=True)
            osreout = os.path.join(tmp, "gptoss-resaved.gguf")
            osr2 = run(binary, [osre, "--out", osreout, "--dtype", "f32"])
            check(osr2.returncode == 0, "the re-saved (rope_parameters) config converts (rc 0)", osr2.stderr.strip())
            if osr2.returncode == 0:
                rf2, _rt2 = read(osreout)
                same(rf2.get("gpt-oss.rope.freq_base"), 150000.0,
                     "the re-save's nested rope_theta is read too")
                same(rf2.get("gpt-oss.rope.scaling.factor"), 32.0, "and its nested factor")

            # shapes, in ggml's order
            for name, shape in (("blk.0.ffn_gate_exps.weight", (OSH, OSFF, OSE)),
                                ("blk.0.ffn_up_exps.weight", (OSH, OSFF, OSE)),
                                ("blk.0.ffn_down_exps.weight", (OSFF, OSH, OSE)),
                                ("blk.0.ffn_gate_exps.bias", (OSFF, OSE)),
                                ("blk.0.ffn_up_exps.bias", (OSFF, OSE)),
                                ("blk.0.ffn_down_exps.bias", (OSH, OSE)),
                                ("blk.0.attn_sinks.weight", (OSHEADS,))):
                check(name in ot, f"{name} is written")
                if name in ot:
                    same(tuple(int(x) for x in ot[name].shape), shape, f"{name} dims")

            src = os.path.join(osdir, "model.safetensors")
            gu = read_safetensors_tensor(src, "model.layers.0.mlp.experts.gate_up_proj")
            dp = read_safetensors_tensor(src, "model.layers.0.mlp.experts.down_proj")
            gub = read_safetensors_tensor(src, "model.layers.0.mlp.experts.gate_up_proj_bias")
            dpb = read_safetensors_tensor(src, "model.layers.0.mlp.experts.down_proj_bias")

            def gvals(nm):
                return list(np.frombuffer(bytes(memoryview(ot[nm].data)), dtype=np.float32))

            gate, up = gvals("blk.0.ffn_gate_exps.weight"), gvals("blk.0.ffn_up_exps.weight")
            down = gvals("blk.0.ffn_down_exps.weight")
            gb, ub = gvals("blk.0.ffn_gate_exps.bias"), gvals("blk.0.ffn_up_exps.bias")
            db = gvals("blk.0.ffn_down_exps.bias")
            bad = 0
            for e in range(OSE):
                for h in range(OSH):
                    for f in range(OSFF):
                        s_idx = (e * OSH + h) * (2 * OSFF) + 2 * f
                        d_idx = (e * OSFF + f) * OSH + h          # ggml (hidden, ff, E): h fastest
                        if gate[d_idx] != gu[s_idx]:
                            bad += 1
                        if up[d_idx] != gu[s_idx + 1]:
                            bad += 1
                        d_dst = (e * OSH + h) * OSFF + f          # ggml (ff, hidden, E): f fastest
                        if down[d_dst] != dp[(e * OSFF + f) * OSH + h]:
                            bad += 1
            for e in range(OSE):
                for f in range(OSFF):
                    if gb[e * OSFF + f] != gub[e * (2 * OSFF) + 2 * f]:
                        bad += 1
                    if ub[e * OSFF + f] != gub[e * (2 * OSFF) + 2 * f + 1]:
                        bad += 1
                for h in range(OSH):
                    if db[e * OSH + h] != dpb[e * OSH + h]:
                        bad += 1
            check(bad == 0,
                  f"all {OSE * OSH * OSFF * 3 + OSE * OSFF * 2 + OSE * OSH} split elements are the source "
                  "elements the reference picks (gate even, up odd, down transposed)", f"{bad} differ")



        # BACKLOG 12-12 (hermes-3858): a `…ForConditionalGeneration` wrapper carries a vision tower. It converts to
        # the TEXT model it contains, with the tower dropped by prefix and counted on the conversion line -- before
        # this the wrapper was refused outright even though its text half is the same model.
        wdir = os.path.join(tmp, "qwen35moe-wrapper")
        os.makedirs(wdir)
        qwen35moe_checkpoint(wdir, wrapper=True, tower=2)
        wout = os.path.join(tmp, "qwen35moe-wrapper.gguf")
        wr = run(binary, [wdir, "--out", wout, "--dtype", "f32"])
        check(wr.returncode == 0, "a ConditionalGeneration wrapper with a vision tower converts (rc 0)",
              wr.stderr.strip())
        if wr.returncode == 0:
            both = (wr.stdout + wr.stderr)
            check("vision tower dropped (2 tensors)" in both,
                  "the conversion line says how many tower tensors were dropped",
                  [ln for ln in both.splitlines() if "convert-hf:" in ln][:1])
            wf, wt = read(wout)
            same(wf.get("general.architecture"), "qwen35moe", "the wrapper converts to the text arch")
            check(not any("visual" in n.lower() for n in wt),
                  "no tower tensor reaches the GGUF", [n for n in wt if "visual" in n.lower()][:3])
            # Not "a text model": the SAME one. A name-set comparison turns the PR body's claim into a measurement -- a
            # prefix list that also swallowed a text tensor would show up here as a missing name. The plain-class
            # conversion is done here, not borrowed from the block below, so this arm cannot pass by ordering.
            plaindir = os.path.join(tmp, "qwen35moe-plain-for-wrapper")
            os.makedirs(plaindir)
            qwen35moe_checkpoint(plaindir)
            plainout = os.path.join(tmp, "qwen35moe-plain-for-wrapper.gguf")
            plr = run(binary, [plaindir, "--out", plainout, "--dtype", "f32"])
            check(plr.returncode == 0, "the plain class converts for the comparison (rc 0)", plr.stderr.strip())
            if plr.returncode == 0:
                _pf, plain_t = read(plainout)
                same(sorted(wt), sorted(plain_t),
                     "the wrapper converts to exactly the plain class's tensor set (no text tensor dropped, no tower "
                     "tensor kept)")
            # ... and the same fixture WITHOUT a tower reports no drop, so the line is a measurement, not decoration
            pdir = os.path.join(tmp, "qwen35moe-wrapper-notower")
            os.makedirs(pdir)
            qwen35moe_checkpoint(pdir, wrapper=True, tower=0)
            pout = os.path.join(tmp, "qwen35moe-wrapper-notower.gguf")
            pr = run(binary, [pdir, "--out", pout, "--dtype", "f32"])
            check(pr.returncode == 0, "a wrapper with no tower still converts (rc 0)", pr.stderr.strip())
            check("vision tower dropped" not in (pr.stdout + pr.stderr),
                  "and its line claims no drop it did not do")

        # engine#3857 slice 15: Qwen3.5-MoE -- hybrid attention, MRoPE sections, the linear-attention V-head
        # reorder, and a stacked-expert split into CONTIGUOUS halves on dim -2 (not gpt-oss's interleave).
        q5dir = os.path.join(tmp, "qwen35moe")
        os.makedirs(q5dir)
        qwen35moe_checkpoint(q5dir)
        q5out = os.path.join(tmp, "qwen35moe.gguf")
        q5r = run(binary, [q5dir, "--out", q5out, "--dtype", "f32"])
        check(q5r.returncode == 0, "a qwen35moe checkpoint converts (rc 0)", q5r.stderr.strip())
        if q5r.returncode == 0:
            check_alias(binary, q5dir, q5out, "Qwen3_5MoEForCausalLM", "qwen35moe", args=("--dtype", "f32"))
            q5f, q5t = read(q5out)
            same(q5f.get("general.architecture"), "qwen35moe", "general.architecture is qwen35moe")
            same(q5f.get("qwen35moe.rope.dimension_sections"), [2, 2, 2, 2],
                 "rope.dimension_sections is written from the checkpoint's mrope_section")
            src5 = os.path.join(q5dir, "model.safetensors")
            # the expert split: gate is the FIRST contiguous half of dim -2, up the second
            gu = read_safetensors_tensor(src5, "model.layers.0.mlp.experts.gate_up_proj")
            got_g = list(np.frombuffer(bytes(memoryview(q5t["blk.0.ffn_gate_exps.weight"].data)), dtype=np.float32))
            got_u = list(np.frombuffer(bytes(memoryview(q5t["blk.0.ffn_up_exps.weight"].data)), dtype=np.float32))
            same(tuple(int(x) for x in q5t["blk.0.ffn_gate_exps.weight"].shape), (Q5H, Q5FF, Q5E),
                 "gate is (n_embd, ff, E) in ggml order")
            bad = 0
            for e in range(Q5E):
                for r in range(2 * Q5FF):
                    src_row = gu[(e * 2 * Q5FF + r) * Q5H:(e * 2 * Q5FF + r) * Q5H + Q5H]
                    dst = got_g if r < Q5FF else got_u
                    off = (e * Q5FF + (r % Q5FF)) * Q5H
                    for h in range(Q5H):
                        if dst[off + h] != src_row[h]:
                            bad += 1
            check(bad == 0, "gate/up are the two CONTIGUOUS halves of dim -2, element-exact", f"{bad} differ")

            # the V-head reorder: grouped [n_k, n_v_per_k] -> tiled [n_v_per_k, n_k]
            def perm_rows(n_v_per_k, hd):
                out = []
                for i in range(n_v_per_k):
                    for kk in range(Q5KHEADS):
                        out += [(kk * n_v_per_k + i) * hd + d for d in range(hd)]
                return out

            qkv_src = read_safetensors_tensor(src5, "model.layers.0.linear_attn.in_proj_qkv.weight")
            qkv_got = list(np.frombuffer(bytes(memoryview(q5t["blk.0.attn_qkv.weight"].data)), dtype=np.float32))
            qkrows = 2 * Q5KHEADS * Q5KDIM
            perm = perm_rows(Q5VHEADS // Q5KHEADS, Q5VDIM)
            badq = 0
            for r in range(qkrows):
                for h in range(Q5H):
                    if qkv_got[r * Q5H + h] != qkv_src[r * Q5H + h]:
                        badq += 1
            for r in range(len(perm)):
                for h in range(Q5H):
                    if qkv_got[(qkrows + r) * Q5H + h] != qkv_src[(qkrows + perm[r]) * Q5H + h]:
                        badq += 1
            check(badq == 0,
                  "in_proj_qkv: the Q/K rows are untouched and only the V rows are reordered (grouped->tiled)",
                  f"{badq} differ")

            # out_proj is reordered by COLUMNS, not rows
            op_src = read_safetensors_tensor(src5, "model.layers.0.linear_attn.out_proj.weight")
            # the map names this one `ssm_out` (tensor_mapping.py), not `linear_attn_out_proj`: the first
            # version of this arm looked for a name that never exists and skipped silently, so the COLUMN
            # reorder went unasserted while the suite stayed green. Assert the name first.
            check("blk.0.ssm_out.weight" in q5t, "out_proj lands as blk.0.ssm_out.weight")
            op_got = list(np.frombuffer(bytes(memoryview(q5t["blk.0.ssm_out.weight"].data)), dtype=np.float32)) \
                if "blk.0.ssm_out.weight" in q5t else None
            if op_got is not None:
                badc = 0
                for r in range(Q5H):
                    for j in range(Q5VHEADS * Q5VDIM):
                        if op_got[r * (Q5VHEADS * Q5VDIM) + j] != op_src[r * (Q5VHEADS * Q5VDIM) + perm[j]]:
                            badc += 1
                check(badc == 0, "out_proj is reordered by columns, element-exact", f"{badc} differ")

            # dt_proj: [n_v, hidden] plus a [n_v] bias, reordered along the ROW axis only. This branch was
            # implemented but never reached -- the fixture omitted the tensor, so the arm could not exist.
            perm1 = perm_rows(Q5VHEADS // Q5KHEADS, 1)
            check("blk.0.ssm_dt.weight" in q5t and "blk.0.ssm_dt.bias" in q5t,
                  "dt_proj lands as blk.0.ssm_dt.weight/.bias (the pin's SSM_DT row)")
            baddt = 0
            dtw_src = read_safetensors_tensor(src5, "model.layers.0.linear_attn.dt_proj.weight")
            dtw_got = list(np.frombuffer(bytes(memoryview(q5t["blk.0.ssm_dt.weight"].data)), dtype=np.float32))
            for r in range(Q5VHEADS):
                for h in range(Q5H):
                    if dtw_got[r * Q5H + h] != dtw_src[perm1[r] * Q5H + h]:
                        baddt += 1
            dtb_src = read_safetensors_tensor(src5, "model.layers.0.linear_attn.dt_proj.bias")
            dtb_got = list(np.frombuffer(bytes(memoryview(q5t["blk.0.ssm_dt.bias"].data)), dtype=np.float32))
            for r in range(Q5VHEADS):
                if dtb_got[r] != dtb_src[perm1[r]]:
                    baddt += 1
            check(baddt == 0, "dt_proj weight and bias are reordered along n_v, element-exact", f"{baddt} differ")

            # conv1d: HF nn.Conv1d [conv_dim, 1, k]. The Q/K channels (2*n_k*k_dim) stay where they are and
            # only the V channels move -- the same split the qkv arm asserts, on a 3-D tensor.
            check("blk.0.ssm_conv1d.weight" in q5t, "conv1d lands as blk.0.ssm_conv1d.weight")
            cv_src = read_safetensors_tensor(src5, "model.layers.0.linear_attn.conv1d.weight")
            cv_got = list(np.frombuffer(bytes(memoryview(q5t["blk.0.ssm_conv1d.weight"].data)), dtype=np.float32))
            cvqk = 2 * Q5KHEADS * Q5KDIM
            cvperm = perm_rows(Q5VHEADS // Q5KHEADS, Q5VDIM)
            badcv = 0
            for c in range(cvqk):
                for k in range(Q5KS):
                    if cv_got[c * Q5KS + k] != cv_src[c * Q5KS + k]:
                        badcv += 1
            for c in range(len(cvperm)):
                for k in range(Q5KS):
                    if cv_got[(cvqk + c) * Q5KS + k] != cv_src[(cvqk + cvperm[c]) * Q5KS + k]:
                        badcv += 1
            check(badcv == 0,
                  "conv1d: Q/K channels untouched and V channels reordered (grouped->tiled), element-exact",
                  f"{badcv} differ")

            # The invariant the fixture lacked (engine#4241 review, `~/fleet/BACKLOG.md`): the V permutation is a
            # bijection onto the V block and nothing else, for any (n_v, n_k, hd) the converter can meet.  The bug
            # that reached main was a perm built `n_k` times too long, which indexes past the block; asserting the
            # length and the sorted range catches it in one line, without a checkpoint and without a fixture.
            def v_perm(n_v, n_k, hd):
                n_v_per_k = n_v // n_k
                return [(kk * n_v_per_k + i) * hd + d
                        for i in range(n_v_per_k) for kk in range(n_k) for d in range(hd)]

            for n_v, n_k, hd in ((2, 2, 8), (4, 2, 2), (8, 4, 2), (4, 1, 2), (Q5VHEADS, Q5KHEADS, Q5VDIM)):
                perm_c = v_perm(n_v, n_k, hd)
                check(len(perm_c) == n_v * hd and sorted(perm_c) == list(range(n_v * hd)),
                      f"the V permutation is a bijection onto the {n_v * hd} V rows at "
                      f"n_v={n_v}, n_k={n_k}, hd={hd}", f"len {len(perm_c)}")
                if n_k > 1:                                # with one K head the two formulas coincide, which is
                    bad_perm = v_perm(n_v * n_k, n_k, hd)  # exactly why a single-head fixture never caught it
                    check(sorted(bad_perm) != list(range(n_v * hd)),
                          f"a perm built with n_v*n_k instead of n_v is caught at "
                          f"n_v={n_v}, n_k={n_k}, hd={hd}", "")

        # A PACKED linear_attn must be REFUSED, not written in the checkpoint's grouped order. The packed
        # branches recognise themselves from the tensor (`:1710`, `:2289`) and the MXFP4 one `continue`s at
        # `:2313`, before the permutation at `:2373` -- so this converted with rc 0 and a shape-correct,
        # silently un-reordered `attn_qkv`. The reference permutes codes AND scales on the 16-column grid
        # (`conversion/qwen.py:520-560`); until that is ported, refusing is the honest answer.
        q5pdir = os.path.join(tmp, "qwen35moe-packed")
        os.makedirs(q5pdir)
        qwen35moe_packed_checkpoint(q5pdir)
        q5pout = os.path.join(tmp, "qwen35moe-packed.gguf")
        q5pr = run(binary, [q5pdir, "--out", q5pout, "--dtype", "f32"])
        check(q5pr.returncode != 0,
              "a PACKED linear_attn checkpoint is refused rather than converted in the checkpoint's order",
              f"rc {q5pr.returncode}: it converted, so the V heads were never permuted")
        err5p = (q5pr.stderr or "")
        check("linear_attn" in err5p and ("packed" in err5p.lower() or "V head" in err5p),
              "the packed refusal names the linear_attn V-head reorder",
              err5p.strip()[:200])

        # The grid has to exist: the permutation is "every K head owns a whole number of V heads", so a checkpoint
        # whose value heads do not divide by its key heads has no tiling to convert to. Until this gate the converter
        # truncated the quotient (`vperk = n_v / n_k`), so `order(count/hd/n_k, hd)` came back shorter than `count`
        # and `perm[r]` was indexed for `r` up to `n_v`: a read past the end of the vector, whose value is then used
        # as an element offset. Measured on the base commit, this exact fixture **SIGSEGVs** -- rc -11, gdb frame
        # `#1 permute_rows' memcpy` under `#2 onebit::hf2gguf::convert` -- so the failure a user sees today is a
        # crash in the middle of a conversion, not a diagnostic and not a good GGUF. 5 over 2 is the smallest shape
        # that hits it (2:4 and 2:2 both have a grid), and the head widths here are >= 2, so the crash is not a
        # narrow-vector special case.
        q5ndir = os.path.join(tmp, "qwen35moe-nondivisible")
        os.makedirs(q5ndir)
        qwen35moe_checkpoint(q5ndir, vheads_override=5)
        q5nout = os.path.join(tmp, "qwen35moe-nondivisible.gguf")
        q5nr = run(binary, [q5ndir, "--out", q5nout, "--dtype", "f32"])
        check(q5nr.returncode != 0,
              "a linear_attn whose value heads do not divide by its key heads is refused, not converted blind",
              f"rc {q5nr.returncode}: it converted, so the V permutation was built for a grid that does not exist")
        err5n = (q5nr.stderr or "") + (q5nr.stdout or "")
        check("5 value heads" in err5n and "2 key heads" in err5n,
              "the refusal names both head counts (so the reader knows which two numbers disagree)",
              err5n.strip()[-220:])

        # the guard: equal head counts mean NO reorder at all -- the arm that proves the condition, not the
        # happy path. Same bytes in, same bytes out.
        q5edir = os.path.join(tmp, "qwen35moe-equal")
        os.makedirs(q5edir)
        qwen35moe_checkpoint(q5edir, equal_heads=True)
        q5eout = os.path.join(tmp, "qwen35moe-equal.gguf")
        q5er = run(binary, [q5edir, "--out", q5eout, "--dtype", "f32"])
        check(q5er.returncode == 0, "a qwen35moe checkpoint with equal head counts converts (rc 0)",
              q5er.stderr.strip())
        if q5er.returncode == 0:
            _e5f, e5t = read(q5eout)
            src5e = os.path.join(q5edir, "model.safetensors")
            qkv_src_e = read_safetensors_tensor(src5e, "model.layers.0.linear_attn.in_proj_qkv.weight")
            qkv_got_e = list(np.frombuffer(bytes(memoryview(e5t["blk.0.attn_qkv.weight"].data)), dtype=np.float32))
            check(qkv_got_e == qkv_src_e,
                  "equal head counts leave the V rows in the checkpoint's order (no reorder)")

        # engine#3857 slice 14, the MXFP4 half: the PUBLISHED gpt-oss layout (blocks + scales, one E8M0
        # scale per 32). The arms below are byte-exact, because the repack is a permutation per block and a
        # shape assertion cannot see a transposed or double-interleaved write.
        mxdir = os.path.join(tmp, "gptoss-mxfp4")
        os.makedirs(mxdir)
        gptoss_mxfp4_checkpoint(mxdir)
        mxout = os.path.join(tmp, "gptoss-mxfp4.gguf")
        mxr = run(binary, [mxdir, "--out", mxout, "--dtype", "f32"])
        check(mxr.returncode == 0, "a published-layout (MXFP4 blocks + scales) gpt-oss converts (rc 0)",
              mxr.stderr.strip())
        if mxr.returncode == 0:
            mf, mt = read(mxout)
            same(mf.get("general.file_type"), 38, "GPT-OSS retained MXFP4 experts override F32 metadata")
            for mix_dtype, extra in (("bf16", []), ("f16", []), ("f32", ["--quant", "mxfp4"])):
                mixed = os.path.join(tmp, f"mixed-{mix_dtype}.gguf")
                mr = run(binary, [mxdir, "--out", mixed, "--dtype", mix_dtype] + extra)
                check(mr.returncode == 0, f"GPT-OSS MXFP4 converts with {mix_dtype} {extra}", mr.stderr.strip())
                if mr.returncode == 0:
                    same(read(mixed)[0].get("general.file_type"), 38, f"MXFP4 metadata with {mix_dtype} {extra}")
                    if extra:
                        with open(mxout, "rb") as auto_file, open(mixed, "rb") as explicit_file:
                            same(auto_file.read() == explicit_file.read(), True, "explicit MXFP4 preserves every byte")
            same(mf.get("general.architecture"), gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.GPT_OSS],
                 "GPT-OSS architecture matches the pinned GGUF schema")
            check(not any(key.startswith("gpt_oss.") for key in mf), "no HF-only metadata prefix")
            check("blk.0.attn_sinks.weight" in mt and "blk.0.attn_sinks" not in mt,
                  "GPT-OSS sinks match the loader's weight name")
            src_mx = os.path.join(mxdir, "model.safetensors")
            MXH, MXFF, MXNE, MXG = 64, 32, 2, 2
            for nm, shape in (("blk.0.ffn_gate_exps.weight", (MXH, MXFF, MXNE)),
                              ("blk.0.ffn_up_exps.weight", (MXH, MXFF, MXNE)),
                              ("blk.0.ffn_down_exps.weight", (MXFF, MXH, MXNE)),
                              ("blk.0.attn_output.weight", (16, MXH))):
                check(nm in mt, f"{nm} is written")
                if nm in mt:
                    same(tuple(int(x) for x in mt[nm].shape), shape, f"{nm} dims")
            # the experts stay MXFP4 even though the rest of the file is f32 -- that is what the reference
            # writes (modify_tensors returns early for _blocks/_scales), and it is bit-exact
            # the tensor TYPE is what a loader branches on: MXFP4 is ggml type 39, and the experts must be
            # MXFP4 even though the rest of this file is f32 (the reference writes them raw and skips them)
            _grd = gguf.GGUFReader(mxout)
            _ttypes = {t.name: int(t.tensor_type) for t in _grd.tensors}
            same(_ttypes.get("blk.0.ffn_down_exps.weight"), 39, "the experts are MXFP4 (ggml type 39)")
            same(_ttypes.get("blk.0.ffn_gate_exps.weight"), 39, "gate is MXFP4 too")
            same(_ttypes.get("blk.0.attn_q.weight"), 0, "...while the dense weights are f32 as asked (type 0)")

            gu_b = raw_safetensors_bytes(src_mx, "model.layers.0.mlp.experts.gate_up_proj_blocks")
            gu_s = raw_safetensors_bytes(src_mx, "model.layers.0.mlp.experts.gate_up_proj_scales")
            dn_b = raw_safetensors_bytes(src_mx, "model.layers.0.mlp.experts.down_proj_blocks")
            dn_s = raw_safetensors_bytes(src_mx, "model.layers.0.mlp.experts.down_proj_scales")

            def stack_bytes(blocks, scales, n_rows, groups, want_parity=None):
                """Per expert, the rows of the (E, n, G, 16) block tensor, contiguous, as file bytes."""
                out = b""
                for e in range(MXNE):
                    for r in range(n_rows):
                        row = r if want_parity is None else 2 * r + want_parity
                        for g in range(groups):
                            b_off = ((e * (n_rows if want_parity is None else 2 * n_rows)) + row) * groups * 16 + g * 16
                            s_off = ((e * (n_rows if want_parity is None else 2 * n_rows)) + row) * groups + g
                            out += mx_block_file_bytes(blocks[b_off:b_off + 16], scales[s_off])
                return out

            def got_bytes(nm):
                return bytes(memoryview(mt[nm].data))

            check(got_bytes("blk.0.ffn_gate_exps.weight") == stack_bytes(gu_b, gu_s, MXFF, MXG, 0),
                  "gate is the even rows of the stacked blocks, block-exact")
            check(got_bytes("blk.0.ffn_up_exps.weight") == stack_bytes(gu_b, gu_s, MXFF, MXG, 1),
                  "up is the odd rows, block-exact")
            check(got_bytes("blk.0.ffn_down_exps.weight") == stack_bytes(dn_b, dn_s, MXH, MXFF // 32),
                  "down passes through, block-exact")
            # and the whole tensor is 17 bytes per 32 values, which is what llama.cpp reads
            same(len(got_bytes("blk.0.ffn_down_exps.weight")), MXNE * MXH * (MXFF // 32) * 17,
                 "the down tensor is exactly 17 bytes per 32-value block")

        # the scales cannot arrive before their blocks, and a mismatched pair is refused by shape
        mxbad = os.path.join(tmp, "gptoss-mxfp4-bad")
        os.makedirs(mxbad)
        gptoss_mxfp4_checkpoint(mxbad)
        st_bad = os.path.join(mxbad, "model.safetensors")
        with open(st_bad, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
            body = fh.read()
        rebuilt = []
        for nm, meta in hdr.items():
            off = meta["data_offsets"]
            blob = body[off[0]:off[1]]
            if nm.endswith("down_proj_scales"):
                experts, rows, groups = meta["shape"]
                blob = blob[:experts * (rows - 1) * groups]
                meta = dict(meta, shape=[experts, rows - 1, groups])
            rebuilt.append((nm, meta["shape"], meta["dtype"], blob))
        write_safetensors(st_bad, rebuilt)
        mxbr = run(binary, [mxbad, "--out", os.path.join(tmp, "mxfp4-bad.gguf"), "--dtype", "f32"])
        check(mxbr.returncode == 1 and "scales" in mxbr.stderr,
              "scales that do not match their blocks are refused, naming them", mxbr.stderr.strip())

        # a stacked expert tensor has no byte-shuffling equivalent after a re-lay: a quantised target is refused
        osq = os.path.join(tmp, "gptoss-wide")
        os.makedirs(osq)
        gptoss_checkpoint(osq, hidden=32, ff=32)   # 32 inputs: Q8_0 legal, so the refusal under test is mine
        osqr = run(binary, [osq, "--out", os.path.join(tmp, "gptoss-q.gguf"), "--quant", "q8_0"])
        check(osqr.returncode == 1 and "re-laid" in osqr.stderr,
              "a stacked expert split with --quant q8_0 is refused, naming why", osqr.stderr.strip())

        # an odd fused axis cannot be split into gate/up
        osodd = os.path.join(tmp, "gptoss-odd")
        os.makedirs(osodd)
        gptoss_checkpoint(osodd)
        with open(os.path.join(osodd, "config.json")) as f:
            oc = json.load(f)
        oc["intermediate_size"] = OSFF
        with open(os.path.join(osodd, "config.json"), "w") as f:
            json.dump(oc, f)
        st_path = os.path.join(osodd, "model.safetensors")
        # rewrite gate_up_proj with an odd last axis (2*ff+1), which no gate/up split can halve
        head_tensors = []
        with open(st_path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
            body = fh.read()
        for nm, meta in hdr.items():
            off = meta["data_offsets"]
            blob = body[off[0]:off[1]]
            if nm.endswith("mlp.experts.gate_up_proj"):
                cnt = meta["shape"][0] * meta["shape"][1] * (meta["shape"][2] - 1)
                blob = b"".join(struct.pack("<f", value(nm, i)) for i in range(cnt))
                meta = dict(meta, shape=[meta["shape"][0], meta["shape"][1], meta["shape"][2] - 1])
            head_tensors.append((nm, meta["shape"], "F32", blob))
        write_safetensors(st_path, head_tensors)
        osor = run(binary, [osodd, "--out", os.path.join(tmp, "gptoss-odd.gguf"), "--dtype", "f32"])
        check(osor.returncode == 1 and "not even" in osor.stderr,
              "a fused gate_up axis that is not even is refused, naming the axis", osor.stderr.strip())


        # review item 1 (second half): openai-community/gpt2 really does ship a tokenizer.json, so the same
        # no-BOS rule has to hold on the tokenizer.json path too -- and the two keys the reference does not
        # write (clean_spaces, normalizer.nfc) must stay out of a gpt2 file.
        g2t = os.path.join(tmp, "tiny-gpt2-tj")
        os.makedirs(g2t)
        gpt2_checkpoint(g2t)
        with open(os.path.join(g2t, "tokenizer.json"), "w") as f:
            json.dump({"model": {"type": "BPE", "vocab": {f"t{i}": i for i in range(GV - 1)}, "merges": ["t0 t1"]},
                       "added_tokens": []}, f)
        g2tout = os.path.join(tmp, "tiny-gpt2-tj.gguf")
        g2tres = run(binary, [g2t, "--out", g2tout, "--dtype", "f16"])
        check(g2tres.returncode == 0, "a gpt2 checkpoint with tokenizer.json converts (rc 0)", g2tres.stderr.strip())
        if g2tres.returncode == 0:
            f2t, _ = read(g2tout)
            same(f2t.get("tokenizer.ggml.add_bos_token"), False,
                 "a gpt2 file has no BOS on the tokenizer.json path either")
            same([k for k in f2t if k in ("tokenizer.ggml.clean_spaces", "tokenizer.ggml.normalizer.nfc")], [],
                 "gpt2 writes neither clean_spaces nor normalizer.nfc (the reference writes neither)")

        # review 09:29Z: the real openai-community/gpt2 DOES ship a tokenizer_config.json, and it has no
        # add_bos_token key -- so the arch default has to win on that branch too, not only when the file is absent.
        g2c = os.path.join(tmp, "tiny-gpt2-tc")
        os.makedirs(g2c)
        gpt2_checkpoint(g2c)
        with open(os.path.join(g2c, "tokenizer_config.json"), "w") as f:
            json.dump({"activation_function": "gelu_new", "add_prefix_space": False,
                       "bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>"}, f)
        g2cout = os.path.join(tmp, "tiny-gpt2-tc.gguf")
        g2cres = run(binary, [g2c, "--out", g2cout, "--dtype", "f16"])
        check(g2cres.returncode == 0, "a gpt2 checkpoint with a keyless tokenizer_config converts (rc 0)",
              g2cres.stderr.strip())
        if g2cres.returncode == 0:
            f2c, _ = read(g2cout)
            same(f2c.get("tokenizer.ggml.add_bos_token"), False,
                 "a keyless tokenizer_config.json still means no BOS for gpt2")

        # review item 1: the no-BOS rule belongs to the vocab.json path, not to "any checkpoint without a
        # tokenizer_config.json". A llama directory that merely omits that file must still say add_bos_token = 1,
        # which is the reference's behaviour (it writes no key, and the loader's SPM default is true).
        nb = os.path.join(tmp, "tiny-llama-nobo")
        os.makedirs(nb)
        checkpoint(nb, arch="LlamaForCausalLM", with_tokenizer_config=False)
        nbout = os.path.join(tmp, "nobo.gguf")
        rnb = run(binary, [nb, "--out", nbout])
        check(rnb.returncode == 0, "a llama checkpoint without tokenizer_config converts (rc 0)", rnb.stderr.strip())
        if rnb.returncode == 0:
            fnb, _ = read(nbout)
            same(fnb.get("tokenizer.ggml.add_bos_token"), True,
                 "no tokenizer_config.json still means BOS for a non-gpt2 family")

        bitnet = os.path.join(tmp, "bitnet")
        os.mkdir(bitnet)
        weights = checkpoint(bitnet, arch="BitNetForCausalLM", two_d_dtype="F32")
        # Mean magnitude 1. Both half-way cases must round to zero.
        pattern = struct.pack("<4f", -2, -0.5, 0.5, 1)
        weights = [(name, shape, dtype, pattern * (len(raw) // 16) if "q_proj" in name else raw)
                   for name, shape, dtype, raw in weights if name != "lm_head.weight"]
        # BF16 embeddings can land between half a subnormal and the smallest F16.
        name, shape, dtype, raw = weights[0]
        weights[0] = (name, shape, dtype, struct.pack("<2f", 2**-25, 1.5 * 2**-25) + raw[8:])
        write_safetensors(os.path.join(bitnet, "model.safetensors"), weights)
        cfg = os.path.join(bitnet, "config.json")
        with open(cfg) as f:
            config = json.load(f)
        config["eos_token_id"] = V - 3
        for act in (None, "relu2", "silu", "unknown"):
            if act:
                with open(cfg, "w") as f:
                    json.dump(dict(config, hidden_act=act), f)
            dst = os.path.join(tmp, f"bitnet-{act}.gguf")
            res = run(binary, [bitnet, "--out", dst, "--dtype", "f32"])
            if act == "unknown":
                check(res.returncode != 0 and "unsupported BitNet hidden activation" in res.stderr,
                      "unknown BitNet activation refused")
                continue
            check(res.returncode == 0, f"BitNet {act} converts", res.stderr)
            if res.returncode == 0:
                fields, tensors = read(dst)
                same(fields.get("bitnet.hidden_activation"), act, "explicit BitNet activation only")
                same(tensors["blk.0.attn_q.weight"].data.tobytes(),
                     struct.pack("<4f", -1, -0.0, 0, 1) * (H * H // 4), "BitNet ternary projection")
                same(tensors["token_embd.weight"].data.tobytes(), weights[0][3], "unchanged embeddings")
                same(fields.get("tokenizer.ggml.eos_token_id"), V - 1, "BitNet uses the tokenizer end of turn")
        with open(cfg, "w") as f:
            json.dump(dict(config, hidden_act="relu2"), f)
        dst = os.path.join(tmp, "bitnet-f16.gguf")
        res = run(binary, [bitnet, "--out", dst, "--dtype", "f16"])
        check(res.returncode == 0, "BitNet F16 conversion", res.stderr)
        if res.returncode == 0:
            _, tensors = read(dst)
            same(tensors["token_embd.weight"].data.tobytes()[:4], struct.pack("<2H", 0, 1),
                 "round F16 subnormals at the half-way boundary")

        oracle_rows(binary, tmp)

    if failures:
        print(f"\nhf2gguf_convert: {len(failures)} FAIL")
        return 1
    print("\nhf2gguf_convert: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
