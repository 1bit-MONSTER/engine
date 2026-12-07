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

import json
import os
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


def checkpoint(dirpath, arch="Qwen3ForCausalLM", extra=None, two_d_dtype="F16"):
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
        if arch.startswith("Qwen3"):   # qwen3 carries per-head q/k norms; llama does not
            add(p + "self_attn.q_norm.weight", [HD])
            add(p + "self_attn.k_norm.weight", [HD])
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
    with open(os.path.join(dirpath, "tokenizer_config.json"), "w") as f:
        json.dump({"bos_token": "<|endoftext|>", "eos_token": "<|im_end|>",
                   "add_bos_token": False, "chat_template": "{{ messages }}"}, f)
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump({"architectures": [arch], "num_hidden_layers": L, "hidden_size": H,
                   "num_attention_heads": HEADS, "num_key_value_heads": KV, "head_dim": HD,
                   "intermediate_size": FFN, "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
                   "max_position_embeddings": CTX, "vocab_size": V}, f)
    return tensors


def run(binary, args):
    return subprocess.run([binary, "convert-hf", *args], capture_output=True, text=True)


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
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "tiny-qwen3")
        os.makedirs(ckpt)
        written = checkpoint(ckpt)
        out = os.path.join(tmp, "tiny.gguf")
        res = run(binary, [ckpt, "--out", out])
        check(res.returncode == 0, "a qwen3 checkpoint converts (rc 0)", res.stderr.strip())
        if res.returncode != 0:
            return 1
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

        # a llama-mapped checkpoint gets its q/k permuted; the same bytes here would not be
        # qwen3's, so only the name map is asserted for llama (the permute is covered by the
        # top-1 check against convert_hf_to_gguf.py in engine#3857's evidence).
        with tempfile.TemporaryDirectory() as tmp2:
            ck = os.path.join(tmp2, "tiny-llama")
            os.makedirs(ck)
            checkpoint(ck, arch="LlamaForCausalLM")
            res = run(binary, [ck, "--out", os.path.join(tmp2, "l.gguf")])
            check(res.returncode == 0, "a llama checkpoint converts (rc 0)", res.stderr.strip())
            if res.returncode == 0:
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
        check(not os.path.exists(out_unmapped), "a refusal writes no file")

        res = run(binary, [ckpt, "--out", os.path.join(tmp, "x.gguf"), "--dtype", "q4_k"])
        check(res.returncode == 1 and "q4_k" in res.stderr, "an unsupported dtype is refused by name", res.stderr.strip())

    if failures:
        print(f"\nhf2gguf_convert: {len(failures)} FAIL")
        return 1
    print("\nhf2gguf_convert: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
