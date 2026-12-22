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
"""Real-checkpoint test for the EXL3 S4 loader (app/exl3_loader.*), CPU only.

Runs exl3_loader_test --inspect MODEL --json, independently reads the safetensors tables to verify every mapped
offset/dtype/shape, then decodes two mapped real tensors with tools/exl3_oracle.py and checks the rotated-fp16
digests pinned by the S0 real-check. Model directory comes from ONEBIT_EXL3_TEST_MODEL; without it the row skips 77
(CI has no EXL3 checkpoint)."""

import hashlib
import json
import os
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))


def skip(why):
    print("SKIP:", why)
    sys.exit(77)


def fail(why):
    print("FAIL:", why)
    sys.exit(1)


CHECKS = 0


def check(ok, what):
    global CHECKS
    if not ok:
        fail(what)
    CHECKS += 1


def raw_headers(model_dir, plan):
    """Independent safetensors header parser: name -> {dtype, shape, offset, bytes, file}."""
    out = {}
    if os.path.exists(os.path.join(model_dir, "model.safetensors.index.json")):
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            idx = json.load(f)
        shards = sorted(set(idx["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    for shard in shards:
        path = os.path.join(model_dir, shard)
        with open(path, "rb") as f:
            hlen, = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen))
        at = 8 + hlen
        for name, e in hdr.items():
            if name == "__metadata__":
                continue
            a, b = e["data_offsets"]
            out[name] = {"dtype": e["dtype"], "shape": e["shape"], "offset": at + a,
                         "bytes": b - a, "file": shard}
    return out


def part_equal(raw, part, what):
    check(part is not None, what + " present in plan")
    check(part["tensor"] in raw, what + " tensor exists in raw header: " + part["tensor"])
    r = raw[part["tensor"]]
    for k, pk in (("dtype", "dtype"), ("shape", "shape"), ("offset", "offset"), ("bytes", "bytes"), ("file", "file")):
        check(part[pk] == r[k], f"{what}.{pk} matches raw header ({part[pk]!r})")


def main():
    if len(sys.argv) != 2:
        print("usage: exl3_loader_oracle_test.py <exl3_loader_test binary>", file=sys.stderr)
        return 2
    probe = sys.argv[1]
    model = os.environ.get("ONEBIT_EXL3_TEST_MODEL", "")
    if not model:
        skip("ONEBIT_EXL3_TEST_MODEL is unset (no EXL3 checkpoint in CI)")
    if not os.path.isdir(model):
        skip("ONEBIT_EXL3_TEST_MODEL is not a directory: " + model)
    try:
        import numpy as np
        import exl3_oracle as O
    except Exception as e:
        skip("numpy/exl3_oracle unavailable: " + str(e))

    with open(os.path.join(model, "config.json")) as f:
        cfg = json.load(f)
    cls = cfg.get("architectures", [""])[0]
    r = subprocess.run([probe, "--inspect", model, "--json"], capture_output=True, text=True)
    if r.returncode != 0:
        fail("exl3_loader_test --inspect failed rc=%d: %s" % (r.returncode, r.stderr[-400:]))
    plan = json.loads(r.stdout)
    check(plan["hf_class"] == cls, "plan class matches config.json architectures[0]")
    expected_graph = {"Qwen2ForCausalLM": "qwen2", "Qwen3_5ForConditionalGeneration": "qwen35"}.get(cls)
    if expected_graph:
        check(plan["graph"] == expected_graph, f"plan graph is {expected_graph}")
    check(plan["shard_bytes"] > 0 and plan["payload_bytes"] > 0, "shard/payload byte counts present")
    check(bool(plan["content_sha256"]) and len(plan["content_sha256"]) == 64, "content digest present")

    raw = raw_headers(model, plan)
    # 1. every plan part matches the raw safetensors header, and every raw tensor is covered exactly once
    covered = set()
    slots = set()
    for l in plan["linears"]:
        for key in ("trellis", "suh", "svh", "su", "sv", "mcg", "mul1", "bias"):
            if key in l:
                part_equal(raw, l[key], f"linear {l['key']}.{key}")
                covered.add(l[key]["tensor"])
        check(l["slot"] not in slots, "slot unique: " + l["slot"])
        slots.add(l["slot"])
        if l["key"] == "lm_head":
            check(l["slot"] == "lm_head", "lm_head maps to lm_head slot")
        if cls == "Qwen3_5ForConditionalGeneration" and l["key"].endswith("layers.11.self_attn.k_proj"):
            check(l["slot"] == "layers.11.self_attn.k", "layers.11.self_attn.k_proj maps to graph slot")
    for t in plan["tensors"]:
        part_equal(raw, t["part"], f"tensor {t['key']}")
        covered.add(t["part"]["tensor"])
        check(t["slot"] not in slots, "slot unique: " + t["slot"])
        slots.add(t["slot"])
    check(covered == set(raw), f"every raw tensor mapped exactly once ({len(covered)}/{len(raw)})")

    # 2. class-specific shape of the mapping
    if cls == "Qwen3_5ForConditionalGeneration":
        lin = {l["key"]: l for l in plan["linears"]}
        check(len(plan["linears"]) == 409, "Qwen3.8-27B has 409 EXL3 linears")
        check(sum(1 for l in plan["linears"] if l["K"] == 4) == 408, "408 linears are K=4")
        k6 = [l for l in plan["linears"] if l["K"] == 6]
        check(len(k6) == 1 and k6[0]["key"] == "lm_head", "exactly 1 K=6 linear: lm_head")
        check(all(l["codebook"] == "mul1" for l in plan["linears"]), "all linears are MUL1")
        check(lin["lm_head"]["in_features"] == 5120 and lin["lm_head"]["out_features"] == 248320,
              "lm_head geometry (in=5120, out=248320)")
        check("mtp" in plan["features"] and "vision" in plan["features"],
              "MTP + vision tensors mapped and tagged")
        check("mtp" in plan["unsupported_features"] and "vision" in plan["unsupported_features"],
              "MTP + vision recorded unsupported for now")
        emb = [t for t in plan["tensors"] if t["key"] == "model.language_model.embed_tokens.weight"]
        check(len(emb) == 1 and emb[0]["slot"] == "embed_tokens", "embed_tokens mapped")
    elif cls == "Qwen2ForCausalLM":
        check(len(plan["linears"]) == 197, "ZR1 has 197 EXL3 linears")
        check(sum(1 for l in plan["linears"] if l["K"] == 4) == 196, "196 linears are K=4")
        k6 = [l for l in plan["linears"] if l["K"] == 6]
        check(len(k6) == 1 and k6[0]["key"] == "lm_head", "exactly 1 K=6 linear: lm_head")
        check(all(l["codebook"] == "mul1" for l in plan["linears"]), "all linears are MUL1")

    # 3. oracle decode of mapped real tensors using the offsets the loader reported
    def load_part(part):
        with open(os.path.join(model, part["file"]), "rb") as f:
            f.seek(part["offset"])
            return f.read(part["bytes"])

    lin = {l["key"]: l for l in plan["linears"]}
    if cls == "Qwen3_5ForConditionalGeneration":
        kp = lin["model.language_model.layers.11.self_attn.k_proj"]
        tr = np.frombuffer(load_part(kp["trellis"]), dtype="<i2").reshape(kp["trellis"]["shape"])
        suh = np.frombuffer(load_part(kp["suh"]), dtype="<f2")
        svh = np.frombuffer(load_part(kp["svh"]), dtype="<f2")
        rot = O.dequant_rotated(tr, 4, "mul1")
        digest = hashlib.sha256(np.ascontiguousarray(rot).view(np.uint8).tobytes()).hexdigest()
        check(digest == "5c7c62a0d74e24c0ce025c031bc322b60a689620583726519086dd93caabbdc8",
              "oracle rotated k_proj digest matches S0 real-check")
        W = O.dequant(tr, suh, svh, 4, "mul1")
        check(W.shape == (5120, 1024) and np.isfinite(W).all(), "oracle dense k_proj shape/finite")

        lh = lin["lm_head"]
        # first two output 128-blocks (256 cols) via memmap from the loader-reported trellis offset
        path = os.path.join(model, lh["trellis"]["file"])
        mm = np.memmap(path, dtype="<i2", mode="r", offset=lh["trellis"]["offset"], shape=tuple(lh["trellis"]["shape"]))
        trs = np.array(mm[:, :16, :], copy=True)
        suh_h = np.frombuffer(load_part(lh["suh"]), dtype="<f2")
        svh_h = np.frombuffer(load_part(lh["svh"]), dtype="<f2")[:256]
        rots = O.dequant_rotated(trs, 6, "mul1")
        ds = hashlib.sha256(np.ascontiguousarray(rots).view(np.uint8).tobytes()).hexdigest()
        check(ds == "f8396da175667764d913634662b9fca6b61117da71aeaa9bb480acb598cb45e5",
              "oracle rotated lm_head K=6 slice digest matches S0 real-check")
        Wh = O.dequant(trs, suh_h, svh_h, 6, "mul1")
        check(Wh.shape == (5120, 256) and np.isfinite(Wh).all(), "oracle dense lm_head slice shape/finite")
    else:
        # Other real checkpoints: decode the first K<=4 linear that is small enough; check shape/finite.
        cand = [l for l in plan["linears"] if l["K"] <= 4 and l["trellis"]["bytes"] <= 8 << 20]
        if cand:
            l = cand[0]
            tr = np.frombuffer(load_part(l["trellis"]), dtype="<i2").reshape(l["trellis"]["shape"])
            rot = O.dequant_rotated(tr, l["K"], l["codebook"])
            check(rot.shape == (l["in_features"], l["out_features"]) and np.isfinite(rot).all(),
                  "oracle rotated real linear shape/finite: " + l["key"])
    print(f"exl3_loader_oracle_test: ok ({CHECKS} checks; {len(plan['linears'])} linears, {len(plan['tensors'])} plain tensors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
