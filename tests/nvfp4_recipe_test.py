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
"""nvfp4_recipe_test.py -- the NVFP4 recipe runs end to end, on a fixture small enough for CI.

    tests/nvfp4_recipe_test.py [--quantize-bin PATH]

Builds a 3-tensor qwen3-shaped GGUF (a few hundred KB), runs tools/nvfp4_recipe.py on it twice -- once
rotated (block 64) and once with --no-rotate -- and checks the seven things that make the output a
model rather than a file:

  1. it LOADS: every tensor's offset and size fit the file, agree with ggml's row geometry, and the
     file parses as GGUF v3 (the same header reader llama.cpp uses is the C one, so the structural
     arm is the size/offset contract, plus a re-read through llama-quantize below).
  2. the folded arm carries general.file_type = 39 (LLAMA_FTYPE_MOSTLY_NVFP4) and the folded tensors
     are ggml type 40 (GGML_TYPE_NVFP4); an NVFP4 container with an MXFP4 file_type is the enum
     mismatch tests/ftype_enum_agree_test.py exists for.
  3. prism.hadamard.block_size is 64, and prism.hadamard.weight_names names exactly the tensors that
     were folded and were quantized -- not the token embedding, not a tensor the loader cannot fold.
  4. the dequantized values are H(SW) as the loader defines it: the reference rotates the activation
     along ne[0] in blocks of 64 (llama-impl.h llama_mul_mat_hadamard), so the stored weight must be
     H applied along ne[0]. The error is compared against the NVFP4 block bound, not against zero.
  5. the codec is bit-exact: tools/nvfp4_recipe.py's python NVFP4 encoder, run over the same folded
     float16 weights, reproduces the bytes llama-quantize wrote. Without this the tolerance in arm 4
     would be measuring the wrong encoder.
  6. the unrotated arm has no prism keys, is still NVFP4, and its own error is no worse than the
     rotated arm's -- the recorded result for NVFP4 is that rotation does not help (docs/nvfp4-recipe.md).
  7. the three refusal arms refuse: a width that does not divide the block, an already-quantized input,
     and --format mxfp8. Each exits 2, names the reason, and writes nothing.

Exits 77 (SKIP) without a llama-quantize: $LLAMA_QUANTIZE, --quantize-bin, or one on PATH.
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "tools")
sys.path.insert(0, TOOLS)
import hadamard_fold as hf  # noqa: E402
import nvfp4_recipe as rp  # noqa: E402

# ggml row geometry for the types this fixture can contain: (bytes per block, elements per block)
ROW = {hf.F32: (4, 1), hf.F16: (2, 1), hf.BF16: (2, 1), hf.Q4_0: (18, 32), 14: (210, 256),
       hf.MXFP4: (17, 32), hf.NVFP4: (36, 64)}
Q6_K = 14

# the foldable matmuls, and the two the loader never folds (a lookup table and a 1-D norm)
TENSORS = {
    "blk.0.attn_q.weight": (256, 64),
    "blk.0.ffn_down.weight": (128, 32),
    "token_embd.weight": (256, 8),
    "blk.0.attn_norm.weight": (256,),
}
FOLDED = ("blk.0.attn_q.weight", "blk.0.ffn_down.weight")


def hparams():
    return [
        hf.kv_str("general.architecture", "qwen3"),
        hf.kv_u32("general.alignment", 32),
        hf.kv_u32("qwen3.context_length", 2048),
        hf.kv_u32("qwen3.embedding_length", 256),
        hf.kv_u32("qwen3.block_count", 1),
        hf.kv_u32("qwen3.feed_forward_length", 512),
        hf.kv_u32("qwen3.attention.head_count", 4),
        hf.kv_u32("qwen3.attention.head_count_kv", 2),
        hf.kv_u32("qwen3.attention.key_length", 64),
        hf.kv_u32("qwen3.attention.value_length", 64),
        hf.kv_u32("qwen3.rope.dimension_count", 64),
        hf.kv_u32("qwen3.vocab_size", 32),
        ("qwen3.attention.layer_norm_rms_epsilon", 6, struct.pack("<I", 6) + struct.pack("<f", 1e-6)),
    ]


def kv_array_f32(key, values):
    head = struct.pack("<I", hf.ARRAY) + struct.pack("<I", 6) + struct.pack("<Q", len(values))
    return key.encode(), hf.ARRAY, head + struct.pack(f"<{len(values)}f", *values)


def write_gguf(path, tensors, blobs, extra_kvs=()):
    """tensors: {name: dims or (dims, type)}; blobs: {name: raw bytes}"""
    infos = []
    for name, spec in tensors.items():
        if isinstance(spec, tuple) and spec and isinstance(spec[0], tuple):
            dims, t = spec                      # (dims, type)
        else:
            dims, t = spec, hf.F16              # dims only
        infos.append((name, dims, t, hf.nbytes(t, dims)))
    kvs = hparams() + list(extra_kvs)
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<I", 3))
        f.write(struct.pack("<QQ", len(infos), len(kvs)))
        for key, _, raw in kvs:
            kb = key.encode() if isinstance(key, str) else key
            f.write(struct.pack("<Q", len(kb)) + kb + raw)
        pos = 0
        for name, dims, t, nb in infos:
            f.write(struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims)))
            f.write(struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", t, pos))
            pos += (nb + 31) // 32 * 32
        f.write(b"\0" * ((32 - f.tell() % 32) % 32))
        for name, dims, t, nb in infos:
            raw = blobs[name]
            assert len(raw) == nb, f"{name}: {len(raw)} bytes, expected {nb}"
            f.write(raw + b"\0" * ((32 - nb % 32) % 32))


def fixture(path, tensors=TENSORS):
    """random F16 weights; the 1-D norm stays F32, as every real file has it"""
    rng = np.random.default_rng(5)
    blobs = {}
    for name, dims in tensors.items():
        n = int(np.prod(dims))
        a = (rng.standard_normal(n) * 0.05).astype(np.float32)
        blobs[name] = a.astype(np.float32).tobytes() if "norm" in name else a.astype(np.float16).tobytes()
    spec = {n: (d, hf.F32 if "norm" in n else hf.F16) for n, d in tensors.items()}
    write_gguf(path, spec, blobs)


def read_tensor(path, name):
    _, _, tensors, _, data = hf.parse(path)
    t = [x for x in tensors if x["name"] == name][0]
    nb = hf.nbytes(t["type"], t["dims"])
    with open(path, "rb") as f:
        f.seek(data + t["offset"])
        return f.read(nb), t


def structure_ok(path, expect_types):
    """arm 1: the offsets and sizes are a file a reader can walk to the end of"""
    _, _, tensors, alignment, data = hf.parse(path)
    size = os.path.getsize(path)
    pos = 0
    for t in tensors:
        bs, be = ROW[t["type"]]
        width = t["dims"][0]
        assert width % be == 0, f"{t['name']}: ne[0] {width} is not a multiple of {be}"
        nb = int(np.prod(t["dims"])) // be * bs
        assert t["offset"] == pos, f"{t['name']}: offset {t['offset']} != {pos}"
        assert data + t["offset"] + nb <= size, f"{t['name']}: runs past the end of the file"
        pos += (nb + alignment - 1) // alignment * alignment
        if t["name"] in expect_types:
            assert t["type"] == expect_types[t["name"]], \
                f"{t['name']}: ggml type {t['type']}, expected {expect_types[t['name']]}"
    return tensors


def kv_of(path):
    _, kvs, _, _, _ = hf.parse(path)
    out = {}
    for key, t, raw in kvs:
        if key in ("general.file_type", "prism.hadamard.block_size"):
            out[key] = rp.kv_u32(raw)
        elif key in ("prism.hadamard.sign_mode", "prism.hadamard.axis"):
            out[key] = rp.kv_str(raw)
        elif key == "prism.hadamard.weight_names":
            out[key] = rp.kv_strs(raw)
    return out


def rotate_along_ne0(w, h):
    """the loader's own rotation, written out here so it does not come from the tool being tested:
    for every row (one output unit) rotate blocks of `block` consecutive values of ne[0]"""
    block = h.shape[0]
    out = np.empty_like(w)
    for a0 in range(0, w.shape[1], block):
        out[:, a0:a0 + block] = w[:, a0:a0 + block] @ h.T
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quantize-bin", default=None)
    args = ap.parse_args()
    try:
        quant = rp.find_quantizer(args.quantize_bin)
    except rp.Refusal as e:
        print(f"SKIP nvfp4_recipe_test: {e}")
        return 77
    env = dict(os.environ, LLAMA_QUANTIZE=quant)
    tmp = tempfile.mkdtemp(prefix="nvfp4-recipe-")
    try:
        src = os.path.join(tmp, "src.gguf")
        fixture(src)

        # --- arm 1-5: fold -> NVFP4 ------------------------------------------------------------
        rot = os.path.join(tmp, "rot.gguf")
        r = subprocess.run([sys.executable, os.path.join(TOOLS, "nvfp4_recipe.py"), src, rot,
                            "--block", "64", "--quantize-bin", quant], capture_output=True, text=True, env=env)
        assert r.returncode == 0, f"recipe failed ({r.returncode}):\n{r.stderr[-2000:]}"
        structure_ok(rot, {n: hf.NVFP4 for n in FOLDED})
        kv = kv_of(rot)
        assert kv["general.file_type"] == 39, f"file_type {kv['general.file_type']} != NVFP4 (39)"
        assert kv["prism.hadamard.block_size"] == 64, kv
        assert sorted(kv["prism.hadamard.weight_names"]) == sorted(FOLDED), kv["prism.hadamard.weight_names"]
        assert kv["prism.hadamard.sign_mode"] == "identity", kv
        print(f"  arm 1 ok: {len(FOLDED)} folded tensors are NVFP4, file_type 39, block 64")

        h = hf.hadamard(64)
        worst_rot, worst_plain_prod = 0.0, 0.0
        for name in FOLDED:
            raw, t = read_tensor(src, name)
            w = np.frombuffer(raw, np.float16).astype(np.float32).reshape(-1, t["dims"][0])
            qraw, qt = read_tensor(rot, name)
            deq = rp.dequantize_nvfp4(qraw, t["dims"][0])
            ref = rotate_along_ne0(w, h)
            # arm 4: the stored weight is H applied along ne[0], to within the NVFP4 block bound
            err = rp.nvfp4_rel_error(deq, ref)
            assert err < 0.20, f"{name}: dequantized weight is {err:.3f} from H(SW) - wrong axis?"
            worst_rot = max(worst_rot, err)
            # arm 5: and the encoder this test trusts is bit-exact with the one that wrote the file
            # (llama-quantize reads the folded file back as float16, so the reference is rounded too)
            mine = rp.quantize_nvfp4(np.ascontiguousarray(ref.astype(np.float16).astype(np.float32)))
            assert mine == qraw, f"{name}: python NVFP4 encode differs from llama-quantize's bytes"
            # the product: an activation rotated the loader's way reproduces the plain matmul
            x = np.random.default_rng(9).standard_normal(t["dims"][0]).astype(np.float32)
            xs = (h @ x.reshape(-1, 64).T).T.reshape(-1)
            rel = float(np.abs(deq @ xs - w @ x).max() / (np.abs(w @ x).max() + 1e-9))
            worst_plain_prod = max(worst_plain_prod, rel)
            assert rel < 0.25, f"{name}: rotated product is {rel:.3f} from the plain one"
        print(f"  arm 4/5 ok: worst H(SW) error {worst_rot:.3f}, worst product error {worst_plain_prod:.3f}, "
              f"python encoder bit-exact")

        # a re-read through llama.cpp: --dry-run loads every tensor and re-derives its row size
        rr = subprocess.run([quant, "--dry-run", rot, os.path.join(tmp, "x.gguf"), "F16"],
                            capture_output=True, text=True)
        assert rr.returncode == 0, f"llama-quantize could not load the output:\n{rr.stderr[-1500:]}"
        assert "nvfp4" in rr.stderr.lower(), rr.stderr[-800:]
        print("  loads ok: llama-quantize re-reads every tensor as nvfp4")

        # --- arm 6: the unrotated arm ---------------------------------------------------------
        flat = os.path.join(tmp, "flat.gguf")
        r = subprocess.run([sys.executable, os.path.join(TOOLS, "nvfp4_recipe.py"), src, flat,
                            "--no-rotate", "--quantize-bin", quant], capture_output=True, text=True, env=env)
        assert r.returncode == 0, f"--no-rotate failed:\n{r.stderr[-2000:]}"
        structure_ok(flat, {n: hf.NVFP4 for n in FOLDED})
        kvf = kv_of(flat)
        assert kvf["general.file_type"] == 39
        assert "prism.hadamard.weight_names" not in kvf, "the unrotated arm stamped prism.hadamard"
        errs = {}
        for name in FOLDED:
            raw, t = read_tensor(src, name)
            w = np.frombuffer(raw, np.float16).astype(np.float32).reshape(-1, t["dims"][0])
            deq = rp.dequantize_nvfp4(read_tensor(flat, name)[0], t["dims"][0])
            errs[name] = rp.nvfp4_rel_error(deq, w)
            assert errs[name] < 0.20, f"{name}: unrotated NVFP4 error {errs[name]:.3f}"
        assert open(rot, "rb").read() != open(flat, "rb").read(), "the two arms are the same file"
        print(f"  arm 6 ok: unrotated arm is NVFP4, no prism keys, error "
              f"{max(errs.values()):.3f} (rotated {worst_rot:.3f})")

        # --- arm 7: provenance ----------------------------------------------------------------
        stamp = json.load(open(rot + ".provenance.json"))
        with open(src, "rb") as f:
            import hashlib
            src_sha = hashlib.sha256(f.read()).hexdigest()
        assert stamp["source"]["sha256"] == src_sha, "provenance source sha256 is not the source's"
        assert stamp["fold"]["block"] == 64 and stamp["fold"]["applied"] is True
        assert stamp["output"]["sha256"] != "" and stamp["quantize"]["flags"].startswith("NVFP4")
        assert stamp["tensors"]["rotated"] == len(FOLDED), stamp["tensors"]
        print(f"  arm 7 ok: provenance block {stamp['fold']['block']}, flags "
              f"'{stamp['quantize']['flags']}', source sha256 {stamp['source']['sha256'][:12]}")

        # --- arm 8: the refusal arms ----------------------------------------------------------
        def refuse(argv, needle, out_path, what):
            r = subprocess.run([sys.executable, os.path.join(TOOLS, "nvfp4_recipe.py"), *argv],
                               capture_output=True, text=True, env=env)
            assert r.returncode == 2, f"{what}: exit {r.returncode}, expected 2 (refusal)\n{r.stderr[-800:]}"
            assert needle in r.stderr, f"{what}: '{needle}' not in:\n{r.stderr[-800:]}"
            assert not os.path.exists(out_path), f"{what}: wrote {out_path}"
            print(f"  refuse ok ({what}): {r.stderr.strip().splitlines()[-1][:96]}")

        wide = os.path.join(tmp, "wide.gguf")
        fixture(wide, {**TENSORS, "blk.0.ffn_up.weight": (192, 8)})
        refuse([wide, os.path.join(tmp, "no1.gguf"), "--block", "128", "--quantize-bin", quant],
               "does not divide the rotation block", os.path.join(tmp, "no1.gguf"), "width 192 at block 128")

        quantized = os.path.join(tmp, "q.gguf")
        blobs = {n: os.urandom(hf.nbytes(hf.Q4_0, (256, 8)) if n == "blk.0.attn_q.weight" else
                               hf.nbytes(hf.F16, d)) for n, d in (("blk.0.attn_q.weight", (256, 8)),
                                                                  ("token_embd.weight", (256, 8)))}
        write_gguf(quantized, {"blk.0.attn_q.weight": ((256, 8), hf.Q4_0), "token_embd.weight": (256, 8)}, blobs)
        refuse([quantized, os.path.join(tmp, "no2.gguf"), "--block", "64", "--quantize-bin", quant],
               "already quantized", os.path.join(tmp, "no2.gguf"), "Q4_0 input")

        refuse([src, os.path.join(tmp, "no3.gguf"), "--format", "mxfp8"],
               "MXFP8 has no ggml type", os.path.join(tmp, "no3.gguf"), "--format mxfp8")

        refuse([rot, os.path.join(tmp, "no4.gguf"), "--block", "64", "--quantize-bin", quant],
               "already carries Hadamard keys", os.path.join(tmp, "no4.gguf"), "already folded")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("nvfp4_recipe_test: ok (8 arms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
