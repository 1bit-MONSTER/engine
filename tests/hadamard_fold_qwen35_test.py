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
"""hadamard_fold_qwen35_test.py — a rotated NVFP4 arm of a model with an MTP layer loads.

qwen35 (Qwen3.8-27B and the ZAYA-class 27B builds) declares `block_count 65` and
`nextn_predict_layers 1`: the trunk is blk.0..63 and blk.64 is the NextN/MTP block, which a
llama-model without `--mtp` never loads. Three loader-side facts the fold and the recipe have to
agree with, and only a run can show:

  1. a folded blk.64 tensor is refused at load ("prism.hadamard weight not found:
     blk.64.ffn_up.weight"): the fold must stamp the trunk only;
  2. llama-model.cpp's prism foldable list has no ssm_alpha/ssm_beta/ssm_ba (they are applied by
     their own op, not build_lora_mm), so the fold must leave a gated-delta-net layer's alpha/beta
     in the plain basis even though llama-hadamard.cpp's own list names them;
  3. output.weight stays Q6_K for qwen35 in the plain arm too, and the inverse transform is only
     wired for token_embd, so the head must stay in the plain basis.

This builds a synthetic qwen35-shaped GGUF (block_count 65, nextn_predict_layers 1, an ssm/attn/ffn
trunk layer, a full blk.64 MTP block, the head and the embedding), folds it, and asserts the stamped
name list, the byte-identity of everything that must not move, and that the recipe's own preflight
(`nvfp4_recipe.plan`) picks exactly the same tensor set — a preflight that disagrees with the fold is
the "96 tensors are not on a verified Hadamard-aware matmul path" refusal in a new place.
"""
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import hadamard_fold as hf  # noqa: E402
import nvfp4_recipe  # noqa: E402

TRUNK = {
    "blk.0.attn_q.weight":      (64, 8),
    "blk.0.ssm_alpha.weight":   (64,),      # gated delta net: NOT on the prism list
    "blk.0.ssm_beta.weight":    (64,),      # ditto
    "blk.0.ssm_out.weight":     (64, 8),
    "blk.0.ffn_up.weight":      (64, 8),
    "blk.0.ffn_gate.weight":    (64, 8),
}
MTP = {                                     # blk.64: the NextN block, block_count - nextn
    "blk.64.attn_q.weight":     (64, 8),
    "blk.64.ssm_alpha.weight":  (64,),
    "blk.64.ffn_up.weight":     (64, 8),
}
HEAD = {
    "output.weight":            (64, 8),     # Q6_K in the real arm: the head is not rotated
    "token_embd.weight":        (64, 8),
}
FOLDED_PRISM = ("blk.0.attn_q.weight", "blk.0.ssm_out.weight", "blk.0.ffn_up.weight",
                "blk.0.ffn_gate.weight")


def write_gguf(path, tensors, kvs):
    infos = [(n, d) for n, d in tensors.items()]
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<I", 3))
        f.write(struct.pack("<QQ", len(infos), len(kvs)))
        for key, _, raw in kvs:
            f.write(struct.pack("<Q", len(key)) + key + raw)
        pos = 0
        for n, dims in infos:
            nb = int(np.prod(dims)) * 2
            f.write(struct.pack("<Q", len(n)) + n.encode() + struct.pack("<I", len(dims)))
            f.write(struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", hf.F16, pos))
            pos += (nb + 31) // 32 * 32
        f.write(b"\0" * ((32 - f.tell() % 32) % 32))
        rng = np.random.default_rng(7)
        for n, dims in infos:
            a = rng.standard_normal(int(np.prod(dims))).astype(np.float32) * 0.05
            raw = a.astype(np.float16).tobytes()
            f.write(raw + b"\0" * ((32 - len(raw) % 32) % 32))


def qwen35_kvs(block_count, nextn):
    kvs = [hf.kv_str("general.architecture", "qwen35"), hf.kv_u32("general.alignment", 32),
           hf.kv_u32("qwen35.block_count", block_count)]
    if nextn is not None:
        kvs.append(hf.kv_u32("qwen35.nextn_predict_layers", nextn))
    return kvs


def read_tensor(path, name):
    _, _, tensors, _, data = hf.parse(path)
    t = [x for x in tensors if x["name"] == name][0]
    nb = hf.nbytes(t["type"], t["dims"])
    with open(path, "rb") as f:
        f.seek(data + t["offset"])
        return f.read(nb)


def stamped(path):
    """the names in prism.hadamard.weight_names, in file order"""
    _, kvs, _, _, _ = hf.parse(path)
    for k, t, raw in kvs:
        if k != "prism.hadamard.weight_names":
            continue
        (et,) = struct.unpack("<I", raw[4:8])
        (n,) = struct.unpack("<Q", raw[8:16])
        assert et == hf.STRING and t == hf.ARRAY
        off, vals = 16, []
        for _ in range(n):
            (ln,) = struct.unpack("<Q", raw[off:off + 8])
            vals.append(raw[off + 8:off + 8 + ln].decode())
            off += 8 + ln
        return vals
    return []


def fold(src, dst, *extra):
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "tools", "hadamard_fold.py"),
                        src, dst, "--block", "64", "--check", "4", *extra],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"fold failed (exit {r.returncode}):\n{r.stdout}\n{r.stderr}")
    return r


def main():
    tmp = tempfile.mkdtemp(prefix="hfold-qwen35-")
    failures = []

    def check(name, cond, detail=None):
        if cond:
            print(f"ok: {name}")
        else:
            failures.append(name)
            print(f"FAIL: {name}" + ("" if detail is None else f" {detail}"))

    # --- the qwen35 file: block_count 65, nextn_predict_layers 1, so blk.64 is the MTP block
    src = os.path.join(tmp, "qwen35.gguf")
    allt = {**TRUNK, **MTP, **HEAD}
    write_gguf(src, allt, qwen35_kvs(65, 1))
    _, kvs, _, _, _ = hf.parse(src)
    check("trunk_layers(65, 1) == 64", hf.trunk_layers(kvs) == 64, hf.trunk_layers(kvs))

    # --- arm 1: the prism fold stamps the trunk only
    dst = os.path.join(tmp, "rot.gguf")
    r = fold(src, dst, "--prism")
    names = stamped(dst)
    check("no blk.64 tensor is stamped", not [n for n in names if n.startswith("blk.64.")], names)
    check("ssm_alpha/ssm_beta are not rotated",
          not [n for n in names if n.split(".", 2)[-1] in ("ssm_alpha.weight", "ssm_beta.weight")], names)
    check("the head stays in the plain basis", "output.weight" not in names, names)
    check("the trunk's matmuls are stamped", sorted(names) == sorted(FOLDED_PRISM), names)

    # --- arm 2: everything left out is byte-identical, so nothing moved by accident
    same = [n for n in ("blk.64.attn_q.weight", "blk.64.ffn_up.weight", "blk.64.ssm_alpha.weight",
                        "blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight",
                        "output.weight", "token_embd.weight")]
    check("unrotated tensors are byte-identical",
          all(read_tensor(src, n) == read_tensor(dst, n) for n in same),
          [n for n in same if read_tensor(src, n) != read_tensor(dst, n)])
    check("rotated tensors did change",
          all(read_tensor(src, n) != read_tensor(dst, n) for n in FOLDED_PRISM))
    check("the tool says why blk.64 was left out",
          "the MTP block" in r.stderr and "blk.64.ffn_up.weight" in r.stderr, r.stderr[-800:])
    check("the tool's own check ran", "check ok" in r.stderr, r.stderr[-400:])

    # --- arm 3: the recipe's preflight picks exactly the fold's set on the same file
    planned, every, _ = nvfp4_recipe.plan(src, 64, "nvfp4")
    check("recipe preflight == fold set", sorted(t["name"] for t in planned) == sorted(FOLDED_PRISM),
          sorted(t["name"] for t in planned))
    check("recipe preflight sees no blk.64",
          not [t for t in planned if t["name"].startswith("blk.64.")])
    check("recipe preflight has every tensor for the check", len(every) == len(allt), len(every))

    # --- arm 4: asking for a blk.64 tensor by name is still refused (the loader cannot bind it)
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "tools", "hadamard_fold.py"),
                        src, os.path.join(tmp, "only-mtp.gguf"), "--block", "64",
                        "--tensors", "blk.64.ffn_up.weight"],
                       capture_output=True, text=True)
    check("explicit blk.64 request refuses instead of writing an unloadable file",
          r.returncode != 0 and "nothing to fold" in r.stderr, (r.returncode, r.stderr))

    # --- arm 5: the plain (non-prism) fold is the llama-hadamard.cpp list, and still trunk-only
    dst2 = os.path.join(tmp, "rot-plain.gguf")
    fold(src, dst2)
    names2 = stamped(dst2)
    check("plain fold keeps ssm_alpha/beta (llama-hadamard.cpp's list)", 
          "blk.0.ssm_alpha.weight" in names2 and "blk.0.ssm_beta.weight" in names2, names2)
    check("plain fold also leaves the MTP block alone",
          not [n for n in names2 if n.startswith("blk.64.")], names2)

    # --- arm 6: a model with no nextn layer folds its last block (block_count alone is not a trunk)
    src2 = os.path.join(tmp, "qwen35-64.gguf")
    dense = {k: v for k, v in allt.items() if not k.startswith("blk.64.")}
    write_gguf(src2, dense, qwen35_kvs(64, None))
    dst3 = os.path.join(tmp, "rot-64.gguf")
    fold(src2, dst3, "--prism")
    check("without nextn_predict_layers every block is trunk",
          sorted(stamped(dst3)) == sorted(FOLDED_PRISM), stamped(dst3))

    # --- arm 7: rebuild-style sanity: the same file folds no tensor twice and refuses a second fold
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "tools", "hadamard_fold.py"),
                        dst, os.path.join(tmp, "twice.gguf"), "--block", "64", "--prism"],
                       capture_output=True, text=True)
    check("folding a folded file is refused", r.returncode != 0 and "already carries" in r.stderr,
          (r.returncode, r.stderr))

    if failures:
        sys.exit(f"hadamard_fold_qwen35_test: {len(failures)} failed arm(s): " + ", ".join(failures))
    print("hadamard_fold_qwen35_test: ok")


if __name__ == "__main__":
    main()
