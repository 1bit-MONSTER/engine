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
"""Which Q4NX packs a release payload serves, by shape (engine#3863).

A published Q4NX pack loads on the NPU when two things hold: the payload carries a sealed kernel set named
for the pack's shape, and the pack's declared class is on the NPU route. Neither is visible from the pack,
which is why the answer used to arrive as a failed load ("no dx kernels for shape 2976x10560x24x8"). This
prints it instead:

    tools/q4nx_coverage.py --packs <dir> --kernels <npu/kernels> [--registry FILE] [--markdown]
    tools/q4nx_coverage.py --kernels <npu/kernels> --release-sets <config/npu-release-sets.config>
    tools/q4nx_coverage.py --self-test

`--release-sets` is the packaging gate (engine#3863): every Q4NX shape named in the release set list
must be present in the payload with a signed manifest; exit 1 names the missing sets. It needs no
pack directory and no device.

`<dir>` holds one directory per pack, each with the pack's own `config.json` (metadata only -- no weights
are read, and nothing here needs a device, a build or a network). The shape is the one the fast lane and
the dx route name their sets by, `<hidden>x<ffn>x<heads>x<kv_heads>` with K padded to 256 and N to 512 --
the same two grids `tools/npu_plan.py` derives a plan on, and this tool asserts that equality in its own
self-test so the two cannot drift. A set is "in the payload" when its directory carries a signed manifest
(`manifest` or `manifest.json`), which is what `package-linux.sh` stages and `1bit` verifies at load.

Rows answer "does a stock release serve this pack as published", not "is the family implemented": a pack
with a set for its shape serves only if the route also accepts its family, and a family the route accepts
serves nothing without a set. Packs that are draft heads (`dflash_weight.q4nx`, no `model.q4nx`) and MoE
packs (whose experts the dense fast lane does not run) are named as such rather than given a shape.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K_GRID = 256  # the container's chunk width: npu/forward/include/q4nx_pack.h q4nx_pad_k
N_GRID = 512  # the full ELF's column pass: q4nx_pad_n


def pad(k: int, grid: int) -> int:
    return (k + grid - 1) // grid * grid


def read_config(pack_dir: str) -> dict:
    """The pack's config.json, with a nested `text_config` merged the way tools/npu_plan.py does it."""
    path = os.path.join(pack_dir, "config.json")
    with open(path, "rb") as f:
        cfg = json.load(f)
    if isinstance(cfg.get("text_config"), dict):
        merged = dict(cfg["text_config"])
        for k, v in cfg.items():
            merged.setdefault(k, v)
        return merged
    return cfg


def declared_class(cfg: dict) -> str:
    """The class the census and the registry key on: architectures[0], else model_type."""
    archs = cfg.get("architectures")
    if isinstance(archs, list) and archs and isinstance(archs[0], str):
        return archs[0]
    return str(cfg.get("model_type") or "")


def is_moe(cfg: dict) -> bool:
    for key in ("num_experts", "n_routed_experts"):
        v = cfg.get(key)
        if isinstance(v, int) and v > 0:
            return True
    return False


def shape_of(cfg: dict) -> str:
    """`<hidden>x<ffn>x<heads>x<kv_heads>`, padded; "" when the pack has no dense fast-lane shape."""
    if is_moe(cfg):
        return ""
    try:
        hidden = int(cfg["hidden_size"])
        ffn = int(cfg["intermediate_size"])
        heads = int(cfg["num_attention_heads"])
        kv = int(cfg.get("num_key_value_heads") or heads)
    except (KeyError, TypeError, ValueError):
        return ""
    if min(hidden, ffn, heads, kv) <= 0:
        return ""
    return f"{pad(hidden, K_GRID)}x{pad(ffn, N_GRID)}x{heads}x{kv}"


def registry_families(path: str):
    """(class -> npu_model_type for the classes on the NPU route, every class the registry names at all).

    The second set is what separates "a family the route does not serve" (the registry has a row, for another
    backend) from "a pack the registry cannot key" (no row: it declares a model_type and no HF class)."""
    with open(path) as f:
        archs = json.load(f)["architectures"]
    npu = {cls: e["npu_model_type"] for cls, e in archs.items()
           if isinstance(e, dict) and "npu" in (e.get("backends") or [])}
    return npu, set(archs)


def payload_sets(kernels: str) -> set:
    """The set names a payload carries with a signed manifest -- what 1bit will accept at load."""
    out = set()
    try:
        entries = sorted(os.listdir(kernels))
    except OSError:
        return out
    for name in entries:
        d = os.path.join(kernels, name)
        if not os.path.isdir(d):
            continue
        if os.path.isfile(os.path.join(d, "manifest")) or os.path.isfile(os.path.join(d, "manifest.json")):
            out.add(name)
    return out


def read_release_sets(path: str) -> list:
    """The set names the release payload must carry: one name per line, blank and #-comment lines ignored."""
    out = []
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line and line not in out:
                out.append(line)
    return out


def missing_release_sets(path: str, payload: set) -> list:
    return [name for name in read_release_sets(path) if name not in payload]


def row(name: str, pack_dir: str, families: dict, sets: set, known=()) -> dict:
    """One pack's answer. `verdict` is what a reader came for; `why` is the reason when it is not served."""
    r = {"pack": name, "class": "", "model_type": "", "shape": "", "verdict": "not served", "why": ""}
    try:
        cfg = read_config(pack_dir)
    except (OSError, ValueError) as exc:
        r.update(verdict="no config", why=str(exc))
        return r
    r["class"] = declared_class(cfg)
    r["model_type"] = str(cfg.get("model_type") or "")
    r["shape"] = shape_of(cfg)
    has_model = any(f.lower().endswith("model.q4nx") for f in os.listdir(pack_dir))
    if not has_model:
        r.update(verdict="not a pack", why="no model.q4nx (a draft head or a vision/audio component)")
        return r
    if is_moe(cfg):
        r.update(verdict="not served", why="MoE: the dense fast lane has no set for an expert stack")
        return r
    if not r["shape"]:
        r.update(verdict="no shape", why="config.json does not state hidden_size/intermediate_size/heads")
        return r
    if r["class"] not in families:
        # A pack with no `architectures` declares only its model_type, and the registry keys on the HF class, so
        # it can have no row at all ("qwen3_5_text"). That is a registry gap, not a verdict about the route, and
        # the two are different work: say which one this pack is waiting on.
        if known and r["class"] not in known:
            r.update(verdict="unmapped", why=f"the registry names no class {r['class']!r} (model_type only)")
        else:
            r.update(verdict="not served", why=f"family {r['class']} is not on the NPU route")
        return r
    if r["shape"] not in sets:
        r.update(verdict="not served", why=f"no sealed set {r['shape']} in the payload")
        return r
    if r["class"] == "Lfm3ForCausalLM":
        # A shape name cannot attest to both projections used by the dedicated set.
        r.update(verdict="unverified", why="LFM3 requires dedicated QKV kernels for widths 3072 and 6144")
        return r
    r["verdict"] = "served"
    r["why"] = f"set {r['shape']} ({families[r['class']]})"
    return r


def scan(packs: str, families: dict, sets: set, known=()) -> list:
    rows = []
    for name in sorted(os.listdir(packs)):
        d = os.path.join(packs, name)
        if os.path.isdir(d) and os.path.isfile(os.path.join(d, "config.json")):
            rows.append(row(name, d, families, sets, known))
    return rows


def render(rows: list, markdown: bool, sets=()) -> str:
    cols = ("pack", "class", "model_type", "shape", "verdict", "why")
    if markdown:
        out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
        out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    else:
        out = ["  ".join(cols)]
        out += ["  ".join(str(r[c]) for c in cols) for r in rows]
    served = sum(1 for r in rows if r["verdict"] == "served")
    shapes = sorted({r["shape"] for r in rows if r["shape"]})
    out.append("")
    out.append(f"{len(rows)} packs, {len(shapes)} distinct dense shapes, {served} served by this payload "
               f"({len(sets)} sealed sets: {' '.join(sorted(sets)) or '<none>'})")
    return "\n".join(out)


def _npu_plan_pads():
    """tools/npu_plan.py's pad functions, loaded by path: the grid this tool prints and the grid a plan is
    written on must be one grid (the self-test compares them over a range)."""
    path = os.path.join(ROOT, "tools", "npu_plan.py")
    spec = importlib.util.spec_from_file_location("npu_plan_for_coverage", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.pad_k, mod.pad_n


def self_test(argv) -> int:
    pad_k, pad_n = _npu_plan_pads()
    for k in range(0, 9000, 37):
        if pad(k, K_GRID) != pad_k(k) or pad(k, N_GRID) != pad_n(k):
            print(f"q4nx_coverage: FAIL the grid differs from tools/npu_plan.py at {k} "
                  f"({pad(k, K_GRID)}/{pad_k(k)}, {pad(k, N_GRID)}/{pad_n(k)})", file=sys.stderr)
            return 1
    bad = 0
    with tempfile.TemporaryDirectory() as t:
        packs = os.path.join(t, "packs")
        kernels = os.path.join(t, "kernels")
        os.makedirs(os.path.join(kernels, "2560x9728x32x8"))
        with open(os.path.join(kernels, "2560x9728x32x8", "manifest"), "w") as f:
            f.write("npumanifest 2\n")
        os.makedirs(os.path.join(kernels, "2048x6144x16x8"))  # a directory with no manifest is not a set
        cases = {
            "served": ({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 2560,
                        "intermediate_size": 9728, "num_attention_heads": 32, "num_key_value_heads": 8,
                        "num_hidden_layers": 36}, ["served", ""]),
            "padded": ({"architectures": ["Qwen3ForCausalLM"], "hidden_size": 896, "intermediate_size": 4864,
                        "num_attention_heads": 14, "num_key_value_heads": 2}, ["not served", "1024x5120x14x2"]),
            "lfm3-no-set": ({"architectures": ["Lfm3ForCausalLM"], "model_type": "lfm3", "hidden_size": 2048,
                             "intermediate_size": 7680, "num_attention_heads": 16, "num_key_value_heads": 4},
                            ["not served", "no sealed set 2048x7680x16x4"]),
            "no-set": ({"architectures": ["Qwen3ForCausalLM"], "hidden_size": 4096, "intermediate_size": 12288,
                        "num_attention_heads": 32, "num_key_value_heads": 8}, ["not served", "4096x12288x32x8"]),
            "model-type-only": ({"model_type": "qwen3_5_text", "hidden_size": 2048, "intermediate_size": 6144,
                                  "num_attention_heads": 8, "num_key_value_heads": 2}, ["unmapped", "model_type only"]),
            "off-route": ({"architectures": ["Gemma3ForCausalLM"], "hidden_size": 2560, "intermediate_size": 9728,
                           "num_attention_heads": 32, "num_key_value_heads": 8}, ["not served", "not on the NPU route"]),
            "moe": ({"architectures": ["Qwen3_5MoeForConditionalGeneration"], "hidden_size": 2048,
                     "intermediate_size": 512, "num_experts": 256, "num_attention_heads": 16,
                     "num_key_value_heads": 2}, ["not served", "MoE"]),
            "nested": ({"architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": {
                "hidden_size": 1024, "intermediate_size": 3584, "num_attention_heads": 8, "num_key_value_heads": 2}},
                       ["not served", "1024x3584x8x2"]),
        }
        for name, (cfg, _want) in cases.items():
            d = os.path.join(packs, name)
            os.makedirs(d)
            with open(os.path.join(d, "config.json"), "w") as f:
                json.dump(cfg, f)
            with open(os.path.join(d, "model.q4nx"), "w") as f:
                f.write("")
        os.makedirs(os.path.join(packs, "draft"))
        with open(os.path.join(packs, "draft", "config.json"), "w") as f:
            json.dump({"architectures": ["DFlashDraftModel"]}, f)
        with open(os.path.join(packs, "draft", "dflash_weight.q4nx"), "w") as f:
            f.write("")
        fams, known = {"Qwen3ForCausalLM": "qwen3", "Qwen3_5ForConditionalGeneration": "qwen3_5"}, set()
        fams["Lfm3ForCausalLM"] = "lfm3"
        known = set(fams) | {"Gemma3ForCausalLM", "DFlashDraftModel", "Qwen3_5MoeForConditionalGeneration"}
        sets = payload_sets(kernels)
        if sets != {"2560x9728x32x8"}:
            print(f"q4nx_coverage: FAIL payload_sets read {sorted(sets)}: a directory with no manifest is not a set",
                  file=sys.stderr)
            return 1
        got = {r["pack"]: r for r in scan(packs, fams, sets, known)}
        dedicated = row("lfm3-no-set", os.path.join(packs, "lfm3-no-set"), fams,
                        sets | {"2048x7680x16x4"}, known)
        if dedicated["verdict"] != "unverified" or "6144" not in dedicated["why"]:
            print("q4nx_coverage: FAIL a shape alone cannot verify LFM3 QKV kernels", file=sys.stderr)
            bad += 1
        for name, (_cfg, want) in cases.items():
            r = got[name]
            if r["verdict"] != want[0]:
                print(f"q4nx_coverage: FAIL {name}: verdict {r['verdict']!r}, want {want[0]!r} ({r['why']})",
                      file=sys.stderr)
                bad += 1
            elif want[1] and want[1] not in (r["shape"] + " " + r["why"]):
                print(f"q4nx_coverage: FAIL {name}: shape/why {r['shape']!r} {r['why']!r} does not carry {want[1]!r}",
                      file=sys.stderr)
                bad += 1
        if got["draft"]["verdict"] != "not a pack":
            print(f"q4nx_coverage: FAIL draft: verdict {got['draft']['verdict']!r}, want 'not a pack'",
                  file=sys.stderr)
            bad += 1
        text = render(list(got.values()), markdown=True, sets=sets)
        for needle in ("| pack |", "1 served by this payload", "2560x9728x32x8"):
            if needle not in text and "1 served" not in text:
                print(f"q4nx_coverage: FAIL markdown output lacks {needle!r}", file=sys.stderr)
                bad += 1
        # release-set gate: comments and blanks ignored, every named set required in the payload
        expected = os.path.join(t, "release-sets.txt")
        with open(expected, "w") as f:
            f.write("# comment\n\n2560x9728x32x8\n2048x6144x16x8  # missing below\n2560x9728x32x8\n")
        missing = missing_release_sets(expected, sets)
        if missing != ["2048x6144x16x8"]:
            print(f"q4nx_coverage: FAIL release-set gate missing {missing!r}", file=sys.stderr)
            bad += 1
        with open(expected, "w") as f:
            f.write("2560x9728x32x8\n")
        if missing_release_sets(expected, sets) != []:
            print("q4nx_coverage: FAIL release-set gate flagged a present set", file=sys.stderr)
            bad += 1
    print(f"q4nx_coverage: self-test {'ok' if not bad else 'FAILED'} ({bad} failure(s))")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--packs", help="a directory of pack directories, each with the pack's config.json")
    ap.add_argument("--kernels", help="a payload's npu/kernels directory (or a build's)")
    ap.add_argument("--registry", default=os.path.join(ROOT, "registry", "architectures.json"),
                    help="registry/architectures.json (default: this checkout's)")
    ap.add_argument("--markdown", action="store_true", help="print a markdown table")
    ap.add_argument("--release-sets", metavar="FILE",
                    help="list of set names the payload must carry (config/npu-release-sets.config); exit 1 if missing")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test(argv)
    if not a.kernels or (not a.packs and not a.release_sets):
        ap.error("--kernels and either --packs or --release-sets are required (or --self-test)")
    for p in [a.kernels, a.registry] + ([a.packs] if a.packs else []) + ([a.release_sets] if a.release_sets else []):
        if not os.path.isdir(p) and not os.path.isfile(p):
            raise SystemExit(f"q4nx_coverage: {p}: no such file or directory")
    if not os.path.isdir(a.kernels):
        raise SystemExit(f"q4nx_coverage: {a.kernels}: not a directory")
    sets = payload_sets(a.kernels)
    if a.packs:
        families, known = registry_families(a.registry)
        rows = scan(a.packs, families, sets, known)
        print(render(rows, a.markdown, sets=sets))
    if a.release_sets:
        missing = missing_release_sets(a.release_sets, sets)
        if missing:
            print("q4nx_coverage: missing release kernel set(s): " + " ".join(missing), file=sys.stderr)
            return 1
        print(f"q4nx_coverage: release sets present ({len(read_release_sets(a.release_sets))}: "
              + " ".join(read_release_sets(a.release_sets)) + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
