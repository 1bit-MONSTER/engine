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
"""Pin the firing of `tools/lemonade_coverage.py --check`: the row that makes a bad catalogue entry red.

The tool answers "of Lemonade's advertised models, which does this engine load?" from the GGUF header the
entry resolves to, and `--check` compares that answer with `registry/lemonade-coverage.json`. The row is
only worth having if it fires, so this drives it the way a reviewer would want it driven:

  1. the committed snapshot and baseline agree (rc 0) -- main's state;
  2. ONE supported entry turning unsupported is rc 1 and is NAMED -- the regression;
  3. a NEW catalogue entry that does not arrive `supported` is rc 1 -- the Discord complaint, pre-empted -- except
     a `non-text` row on a recipe that does not serve a GGUF at all (strata, thenoise, sd-cpp, vllm, ...): that is
     `new-non-text`, not red (BACKLOG 12-14 pi-lemsync: the v2026.51.4 catalogue's 27 strata + 4 thenoise = 31
     `new-unloadable` reds on a catalogue that is entirely fine). `onebit` and `ryzenai-llm` are `non-text` as well
     but are text engines (q4nx packs / AMD's NPU runtime): a NEW row on either stays red;
  4. a status this tool never writes (a typo, a hand edit) is rc 2, cannot tell, not a pass;
  5. a missing baseline is rc 2 -- a gate that cannot look must not look green;
  6. `--check` does not touch the network (it runs behind a dead proxy and still answers);
  7. the 160 `loom` + `llamacpp-hrx` entries are all resolved to a file, and the per-recipe counts are the
     catalogue's -- a claim about Lemonade that would otherwise drift silently;
  8. every measured below-bar catalogue row (Qwen3-1.7B-NPU, Qwen4-35B, Qwen3.8-Flash-Next-Halogen,
     Qwen3.6-35B-A3B-Strata, ZAYA1-8B, nomic-embed-text-v1, jina-reranker-v1-tiny-en, and the
     ryzenai-llm NPU rows from the #3860 sweep) keeps its warning note, and removing one note
     makes the same predicate fail (engine#3847); AT-THE-BAR rows stay separate;
  9. Flint-Loom keeps its model labels without `dflash`: the official RecursiveSI/flint release has no
     drafter/DFlash companion, and the row file is main-only.
 10. A local server_models.json must participate in baseline checks.
 11. Quality caveats stay visible beside the architecture status and filename.

The tool's own arms (`--self-test`) are arm 0: GGUF parsing, file picking, card resolution and the diff are
ours to get wrong, and they are unit-testable without the network.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOL = os.path.join(ROOT, "tools", "lemonade_coverage.py")
SNAPSHOT = os.path.join(ROOT, "registry", "lemonade-catalogue.json")
BASELINE = os.path.join(ROOT, "registry", "lemonade-coverage.json")
STATUSES = ("supported", "arch-not-accepted", "no-gguf", "non-text", "fetch-failed")
GGUF_RECIPES = ("llamacpp", "llamacpp-hrx", "loom")

checks, fails = [], []


def check_that(cond, what):
    checks.append(what)
    if not cond:
        fails.append(what)


def run(args, env=None):
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run([sys.executable, TOOL] + args, capture_output=True, text=True, env=e, timeout=120)


def with_copy(tmp, mutate):
    """A copy of the two committed files, mutated, and the argv that points the tool at it."""
    snap = os.path.join(tmp, "catalogue.json")
    base = os.path.join(tmp, "coverage.json")
    shutil.copy(SNAPSHOT, snap)
    shutil.copy(BASELINE, base)
    mutate(snap, base)
    return ["--check", "--snapshot", snap, "--baseline", base]


def edit(path, fn):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    fn(d)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)


def main():
    # arm 0: the tool's own arms
    st = run(["--self-test"])
    check_that(st.returncode == 0 and "arms passed" in st.stdout,
               f"arm 0: the tool's --self-test passes (rc {st.returncode})")

    # arm 1: main's committed state is clean
    clean = run(["--check"])
    check_that(clean.returncode == 0, f"arm 1: the committed snapshot agrees with its baseline (rc {clean.returncode})")
    check_that("no regressions" in clean.stdout, "arm 1: the clean answer says so")

    with open(SNAPSHOT, encoding="utf-8") as f:
        snap = json.load(f)
    with open(BASELINE, encoding="utf-8") as f:
        base = json.load(f)
    entries = snap.get("entries") or {}
    models = snap.get("models") or {}
    check_that(len(snap.get("pin", "")) == 40 and all(c in "0123456789abcdef" for c in snap["pin"]),
               "arm 1: the snapshot pins a 40-hex catalogue commit")
    check_that(all(v.get("status") in STATUSES for v in entries.values()),
               "arm 1: every recorded entry has one of the five statuses")
    check_that(set(entries) <= set(base.get("entries") or {}),
               "arm 1: the baseline covers every recorded entry")

    # resolve_entry copies the source recipe. A partial refresh can otherwise leave
    # two different routes for the same model even when the baseline is green.
    drift = sorted(k for k in entries.keys() | models.keys()
                   if k not in entries or k not in models
                   or entries[k].get("recipe") != (models[k].get("recipe") or ""))
    check_that(not drift, f"arm 1: source models and resolved recipes agree (drift: {drift[:5]})")

    # An internally consistent snapshot can still promote a parked model. Check
    # the parked set independently of the HRX count, which misses swaps.
    parked = {k for k, v in models.items() if v.get("hrx_status") == "refused (parked)"}
    check_that(parked == {"Gemma-4-31B-it-MTP-GGUF", "gpt-oss-120b-mxfp-GGUF"},
               f"arm 1: both refusals at cd4ff3f9 are recorded (found {sorted(parked)})")
    check_that(all(models[k].get("hrx_reason") and models[k]["recipe"] == "llamacpp" for k in parked),
               "arm 1: parked models retain their reason and stay off HRX")
    for k in ("Cogito-v2-llama-109B-MoE-GGUF", "Cogito-v2-llama-109B-MoE-1bit"):
        row = models.get(k, {})
        check_that(row.get("labels") == ["chat"] and not row.get("mmproj"),
                   f"arm 1: {k} is text-only without a projector")

    # arm 7: every supported Loom or HRX entry resolves to a file
    loom = [k for k, v in entries.items() if v.get("recipe") == "loom"]
    hrx = [k for k, v in entries.items() if v.get("recipe") == "llamacpp-hrx"]
    # 52 -> 53 at the ddd944da refresh (engine#3811): + Qwen4-35B-A3B-Loom, nothing removed
    # 53 -> 56 at the 9b220f6313 refresh (upstream v2026.50.10): the three Qwen4 UD rows, nothing removed
    check_that(len(loom) == 56, f"arm 7: the snapshot holds 56 loom entries (found {len(loom)})")
    # 29 -> 102 at the aeeea1fc47c7 refresh (fork v2026.51.5): the fork catalogue now carries 102 llamacpp-hrx rows
    # 102 -> 103 at the 861b88bf750c refresh (#4617): Qwen2.5-VL-7B-Instruct-GGUF returned to llamacpp-hrx
    # cd4ff3f9 adds three Qwen HRX routes and parks two refused models.
    check_that(len(hrx) == 104, f"arm 7: the snapshot holds 104 llamacpp-hrx entries (found {len(hrx)})")
    unresolved = [k for k in loom + hrx if not entries[k].get("file") and entries[k].get("status") == "supported"]
    check_that(not unresolved, f"arm 7: every supported loom/hrx entry names the file it was read from "
                               f"(unresolved: {unresolved[:3]})")
    check_that(all(entries[k].get("arch") for k in loom + hrx if entries[k].get("status") == "supported"),
               "arm 7: every supported loom/hrx entry carries the arch the header declared")

    # arm 8: measured below-bar rows keep their warning note (engine#3847); a note-loss mutation fails
    below_bar = {
        "Qwen4-35B-A3B-Halogen": ("88.0 %", "0.086"),
        "Qwen4-35B-A3B-GGUF": ("91.8 %", "0.0407"),
        "Qwen4-35B-A3B-Gufo": ("91.8 %", "0.0407"),
        "Qwen4-35B-A3B-UD-Q4_K_XL-Loom": ("91.8 %", "0.0407"),
        "Qwen4-35B-A3B-Loom": ("87.9 %", "0.0856"),
        "Qwen4-35B-A3B-UD-Q6_K_XL-Loom": ("93.4 %", "0.0292"),
        "Qwen4-35B-A3B-UD-Q8_K_XL-Loom": ("93.7 %", "0.0180"),
        "Qwen3-1.7B-NPU": ("92.485 %", "same top-1", "teacher-forced, 1,344 positions",
                            "AMD's own 1.9 runtime", "engine#3847"),
        "Qwen3.8-Flash-Next-Halogen": ("89.9 %", "0.1844"),
        "Qwen3.8-Flash-Next-Gufo": ("92.8 %", "0.0772", "BF16-default control", "96.7 %", "engine#3847"),
        "Qwen3.6-35B-A3B-Strata": ("94.8 %", "0.0146"),
        "Qwen3.6-35B-A3B-ROCmFP4-MTP": ("89.9 %", "0.0585"),
        "Qwen3.6-35B-A3B-GGUF": ("94.951 %", "0.0126", "BF16-default control", "98.2 %", "engine#3847"),
        "Qwen3.6-35B-A3B-MTP-GGUF": ("95.000 %", "0.0128", "BF16-default control", "98.2 %", "engine#3847"),
        "Qwen3.8-27B-ROCmFP4-STRIX-MTP": ("89.7 %", "0.0491", "build-mb-parse",
                                              "eaa35a3bc + parse_special", "engine#3847"),
        "Gemma-4-26B-A4B-it-ROCmFP4": ("86.3 %", "0.1870", "build-mb-parse",
                                                "eaa35a3bc + parse_special", "engine#3847"),
        "Qwen3-0.6B-GGUF": ("79.3 %", "0.140", "BF16-default control", "99.7 %", "engine#3847"),
        "Qwen3-0.6B-HRX": ("79.3 %", "0.140", "BF16-default control", "99.7 %", "engine#3847"),
        "K2-Horizon-0.9B-GGUF": ("82.5 %", "0.1069", "BF16-default control", "99.5 %", "engine#3847"),
        "K2-Horizon-0.9B-HRX": ("82.5 %", "0.1069", "BF16-default control", "99.5 %", "engine#3847"),
        "MiniCPM5-1B-GGUF": ("80.4 %", "0.1067", "BF16-default control", "99.6 %", "engine#3847"),
        "MiniCPM5-1B-HRX": ("80.4 %", "0.1067", "BF16-default control", "99.6 %", "engine#3847"),
        "LFM2-1.2B-GGUF": ("88.7 %", "0.0397", "BF16-default control", "99.6 %", "engine#3847"),
        "LFM2-1.2B-HRX": ("88.7 %", "0.0397", "BF16-default control", "99.6 %", "engine#3847"),
        "LFM2.5-1.2B-Instruct-GGUF": ("83.2 %", "0.1040", "BF16-default control", "99.5 %", "engine#3847"),
        "LFM2.5-1.2B-Instruct-HRX": ("83.2 %", "0.1040", "BF16-default control", "99.5 %", "engine#3847"),
        "Llama-3.2-1B-Instruct-GGUF": ("91.4 %", "0.0283", "BF16-default control", "99.8 %", "engine#3847"),
        "Llama-3.2-1B-Instruct-HRX": ("91.4 %", "0.0283", "BF16-default control", "99.8 %", "engine#3847"),
        "Llama-3.2-3B-Instruct-GGUF": ("93.3 %", "0.0168", "BF16-default control", "99.8 %", "engine#3847"),
        "Llama-3.2-3B-Instruct-HRX": ("93.3 %", "0.0168", "BF16-default control", "99.8 %", "engine#3847"),
        "Jan-v1-4B-GGUF": ("89.9 %", "0.0461", "BF16-default control", "99.6 %", "engine#3847"),
        "Jan-v1-4B-HRX": ("89.9 %", "0.0461", "BF16-default control", "99.6 %", "engine#3847"),
        "Playable1-GGUF": ("88.6 %", "0.0614", "BF16-default control", "99.8 %", "engine#3847"),
        "Playable1-HRX": ("88.6 %", "0.0614", "BF16-default control", "99.8 %", "engine#3847"),
        "Ministral-3-3B-Instruct-2512-GGUF": ("92.1 %", "0.0251", "BF16-default control", "99.8 %", "engine#3847"),
        "Ministral-3-3B-Instruct-2512-HRX": ("92.1 %", "0.0251", "BF16-default control", "99.8 %", "engine#3847"),
        "Devstral-Small-2507-GGUF": ("92.5 %", "0.0281", "BF16-default control", "99.8 %", "engine#3847"),
        "Devstral-Small-2507-HRX": ("92.5 %", "0.0281", "BF16-default control", "99.8 %", "engine#3847"),
        "Qwen3-14B-GGUF": ("90.1 %", "0.0524", "BF16-default control", "99.8 %", "engine#3847"),
        "Qwen3-14B-HRX": ("90.1 %", "0.0524", "BF16-default control", "99.8 %", "engine#3847"),
        "MiniCPM-V-4.6-GGUF": ("85.9 %", "0.0777", "BF16-default control", "99.7 %", "engine#3847"),
        "MiniCPM-V-4.6-HRX": ("85.9 %", "0.0777", "BF16-default control", "99.7 %", "engine#3847"),
        "MiniCPM-V-4.6-Thinking-GGUF": ("86.1 %", "0.0709", "BF16-default control", "99.7 %", "engine#3847"),
        "MiniCPM-V-4.6-Thinking-HRX": ("86.1 %", "0.0709", "BF16-default control", "99.7 %", "engine#3847"),
        "LFM3-1.7B-GGUF": ("82.7 %", "0.1174", "BF16-default control", "99.4 %", "engine#3847"),
        "LFM3-1.7B-HRX": ("82.7 %", "0.1174", "BF16-default control", "99.4 %", "engine#3847"),
        "Qwen3-8B-GGUF": ("92.3 %", "0.0327", "BF16-default control", "99.7 %", "engine#3847"),
        "Qwen2.5-VL-3B-Instruct-GGUF": ("87.2 %", "0.0794", "BF16-default control", "99.8 %", "engine#3847"),
        "Qwen2.5-VL-3B-Instruct-HRX": ("87.2 %", "0.0794", "BF16-default control", "99.8 %", "engine#3847"),
        "Qwen3.5-2B-GGUF": ("92.3 %", "0.0170", "BF16-default control", "99.6 %", "engine#3847"),
        "Qwen3.5-2B-HRX": ("92.3 %", "0.0170", "BF16-default control", "99.6 %", "engine#3847"),
        "gpt-oss-20b-GGUF": ("54.7 %", "0.2794", "F16", "100.0 % F16 self-control", "engine#3847"),
        "gpt-oss-20b-HRX": ("54.7 %", "0.2794", "F16", "100.0 % F16 self-control", "engine#3847"),
        "gpt-oss-20b-Loom": ("54.7 %", "0.2794", "F16", "100.0 % F16 self-control", "engine#3847"),
        "gpt-oss-120b-GGUF": ("66.2 %", "0.1405", "F16", "100.0 % F16 self-control", "engine#3847"),
        "Qwen3-1.7B-GGUF": ("85.0 %", "0.1169", "BF16-default control", "99.7 %", "engine#3847"),
        "Qwen3-1.7B-HRX": ("85.0 %", "0.1169", "BF16-default control", "99.7 %", "engine#3847"),
        "Qwen3.5-0.8B-GGUF": ("91.7 %", "0.0241", "BF16-default control", "99.6 %", "engine#3847"),
        "Qwen3.5-0.8B-HRX": ("91.7 %", "0.0241", "BF16-default control", "99.6 %", "engine#3847"),
        "LFM3-VL-2B-GGUF": ("78.8 %", "0.1504", "BF16-default control", "99.3 %", "engine#3847"),
        "LFM3-VL-2B-HRX": ("78.8 %", "0.1504", "BF16-default control", "99.3 %", "engine#3847"),
        "Phi-4-mini-instruct-GGUF": ("84.6 %", "0.0695", "BF16-default control", "99.6 %", "engine#3847"),
        "Phi-4-mini-instruct-HRX": ("84.6 %", "0.0695", "BF16-default control", "99.6 %", "engine#3847"),
        "DeepSeek-Qwen3-8B-GGUF": ("87.8 %", "0.0783", "BF16-default control", "99.5 %", "engine#3847"),
        "DeepSeek-Qwen3-8B-HRX": ("87.8 %", "0.0783", "BF16-default control", "99.5 %", "engine#3847"),
        "LFM2.5-8B-A1B": ("73.5 %", "0.2545", "92.7 %", "BF16-default control", "also below bar", "engine#3847"),
        "LFM2.5-8B-A1B-HRX": ("73.5 %", "0.2545", "92.7 %", "BF16-default control", "also below bar", "engine#3847"),
        "Qwen3.5-4B-GGUF": ("93.2 %", "0.0169", "BF16-default control", "99.9 %", "engine#3847"),
        "Qwen3-4B-GGUF": ("88.1 %", "0.0783", "BF16-default control", "99.6 %", "engine#3847"),
        "Qwen3-4B-HRX": ("88.1 %", "0.0783", "BF16-default control", "99.6 %", "engine#3847"),
        "Qwen3.5-9B-GGUF": ("94.6 %", "0.0166", "BF16-default control", "99.7 %", "engine#3847"),
        "Qwen3.5-4B-MTP-GGUF": ("92.8 %", "0.0178", "BF16-default control", "99.9 %", "engine#3847"),
        "SmolLM3-3B-GGUF": ("90.3 %", "0.0318", "BF16-default control", "99.5 %", "engine#3847"),
        "SmolLM3-3B-128K-HRX": ("90.3 %", "0.0318", "BF16-default control", "99.5 %", "engine#3847"),
        "Gemma-3-4b-it-GGUF": ("87.7 %", "0.1243", "F16 self-control", "100.0 %", "engine#3847"),
        "Gemma-3-4b-it-HRX": ("87.7 %", "0.1243", "F16 self-control", "100.0 %", "engine#3847"),
        "Jan-nano-128k-GGUF": ("89.8 %", "0.0506", "BF16-default control", "99.9 %", "engine#3847"),
        "Jan-nano-128k-HRX": ("89.8 %", "0.0506", "BF16-default control", "99.9 %", "engine#3847"),
        "Qwen3-VL-4B-Instruct-GGUF": ("91.1 %", "0.0588", "BF16-default control", "99.7 %", "engine#3847"),
        "Qwen3-VL-4B-Instruct-HRX": ("91.1 %", "0.0588", "BF16-default control", "99.7 %", "engine#3847"),
        "MiniCPM4-8B-GGUF": ("92.9 %", "0.0232", "BF16-default control", "99.7 %", "engine#3847"),
        "MiniCPM4-8B-HRX": ("92.9 %", "0.0232", "BF16-default control", "99.7 %", "engine#3847"),
        "MiniCPM3-4B-GGUF": ("85.4 %", "0.1104", "BF16-default control", "99.7 %", "engine#3847"),
        "MiniCPM3-4B-HRX": ("85.4 %", "0.1104", "BF16-default control", "99.7 %", "engine#3847"),
        "MiniCPM-V-4-GGUF": ("90.0 %", "0.0472", "BF16-default control", "99.7 %", "engine#3847"),
        "MiniCPM-V-4-HRX": ("90.0 %", "0.0472", "BF16-default control", "99.7 %", "engine#3847"),
        "Qwen3-VL-8B-Instruct-GGUF": ("90.6 %", "0.0407", "BF16-default control", "99.7 %", "engine#3847"),
        "ZAYA1-8B-1bit": ("69.3 %", "0.5722"),
        "ZAYA1-8B-PM-1bit": ("69.3 %", "0.5722"),
        "nomic-embed-text-v1-GGUF": ("0.837", "0.864", "sentence-transformers", "Q8_0 control 0.998"),
        "nomic-embed-text-v1-HRX": ("0.932", "0.942", "sentence-transformers", "Q8_0 control 0.998"),
        "jina-reranker-v1-tiny-en-GGUF": ("0.818", "2.729", "Q8_0", "bert.pooler.dense", "PR #778"),
        "jina-reranker-v1-tiny-en-HRX": ("0.818", "2.726", "Q4_K_M", "bert.pooler.dense", "PR #778"),
        # engine#3847 #3860 sweep: ryzenai-llm NPU rows measured against AMD's own Ryzen AI 1.9 runtime
        # (teacher-forced, same 14 wikitext-2 prompts x 96 greedy tokens; see #3847 table 7991167990 + our rows).
        "SmolLM2-135M-Instruct-NPU": ("94.196 %", "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Qwen2.5-0.5B-Instruct-NPU": ("89.970 %", "teacher-forced, 1,326 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Qwen-2.5-1.5B-Instruct-NPU": ("87.351 %", "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Qwen2.5-Coder-1.5B-Instruct-NPU": ("94.345 %", "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Qwen2-1.5B-NPU": ("93.288 %", "teacher-forced, 1,326 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Qwen3-VL-4B-Instruct-NPU": ("89.286 %", "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Qwen2.5-3B-Instruct-NPU": ("90.551 %", "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Phi-3-mini-128k-instruct-NPU": ("84.673 %", "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Phi-3.5-mini-instruct-NPU": ("87.649 %", "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Qwen3-4B-NPU": ("93.080 %", "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Qwen3-4B-Instruct-2507-NPU": ("90.402 %", "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Qwen2.5-7B-Instruct-NPU": ("88.244 %", "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Qwen2-7B-NPU": ("86.310 %", "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Meta-Llama-3-8B-NPU": ("93.750 %", "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Llama-3.1-8B-NPU": ("94.299 %", "teacher-forced, 1,298 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Qwen3-8B-NPU": ("92.485 %", "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "Qwen3-8B-HRX": ("91.7 %", "0.0421", "BF16-default control", "99.7 %", "engine#3847"),
        "granite-4.0-h-tiny-GGUF": ("89.9 %", "0.0451", "BF16-default control", "98.8 %", "engine#3847"),
        "granite-4.0-h-tiny-HRX": ("89.9 %", "0.0451", "BF16-default control", "98.8 %", "engine#3847"),
        "Ornith-1.5-35B-A3B-GGUF": ("88.4 %", "0.0698", "BF16-default control", "95.7 %", "engine#3847"),
        "Qwen3-4B-Instruct-2507-GGUF": ("92.5 %", "0.0304", "BF16-default control", "99.7 %", "engine#3847"),
        "Qwen3-4B-Instruct-2507-HRX": ("92.5 %", "0.0304", "BF16-default control", "99.7 %", "engine#3847"),
        "Qwen3-4B-Instruct-2507-Loom": ("92.5 %", "0.0304", "BF16-default control", "99.7 %", "engine#3847"),
        "VideoChat-Flash-Qwen2.5-7B-NPU": ("88.641 %", "teacher-forced, 1,074 positions", "AMD's own 1.9 runtime", "engine#3847"),
        "gpt-oss-20b-mxfp4-GGUF": ("84.8 %", "0.0593", "F16", "100.0 % F16 self-control", "engine#3847"),
        "gpt-oss-20b-mxfp4-HRX": ("84.8 %", "0.0593", "F16", "100.0 % F16 self-control", "engine#3847"),
        "LFM2-8B-A1B-GGUF": ("75.6 %", "0.2343", "93.2 %", "BF16-default control", "also below bar", "engine#3847"),
        "LFM2-8B-A1B-HRX": ("75.6 %", "0.2343", "93.2 %", "BF16-default control", "also below bar", "engine#3847"),
        "K2-Horizon-7B-GGUF": ("85.5 %", "0.0731", "BF16-default control", "99.5 %", "engine#3847"),
        "K2-Horizon-7B-HRX": ("85.5 %", "0.0731", "BF16-default control", "99.5 %", "engine#3847"),
        "Ornith-1.5-9B-GGUF": ("91.3 %", "0.0470", "BF16-default control", "99.7 %", "engine#3847"),
        "Ornith-1.5-9B-HRX": ("91.3 %", "0.0470", "BF16-default control", "99.7 %", "engine#3847"),
        "LFM2-24B-A2B-GGUF": ("70.4 %", "0.5484", "BF16-default control", "88.4 %", "also below bar", "engine#3847"),
        "LFM2-24B-A2B-HRX": ("70.4 %", "0.5484", "BF16-default control", "88.4 %", "also below bar", "engine#3847"),
        "K2-Horizon-3.7B-GGUF": ("83.7 %", "0.1012", "BF16-default control", "99.5 %", "engine#3847"),
        "K2-Horizon-3.7B-HRX": ("83.7 %", "0.1012", "BF16-default control", "99.5 %", "engine#3847"),
        "Qwen2.5-Omni-3B-GGUF": ("82.8 %", "0.2061", "BF16-default control", "99.7 %", "engine#3847"),
        "Qwen2.5-Omni-3B-HRX": ("82.8 %", "0.2061", "BF16-default control", "99.7 %", "engine#3847"),
        "Qwen2.5-VL-7B-Instruct-GGUF": ("91.7 %", "0.0253", "BF16-default control", "99.9 %", "engine#3847"),
        "Qwen2.5-VL-7B-Instruct-Loom": ("91.7 %", "0.0253", "BF16-default control", "99.9 %", "engine#3847"),
        "MiniCPM4.1-8B-GGUF": ("91.1 %", "0.0330", "BF16-default control", "99.6 %", "engine#3847"),
        "MiniCPM4.1-8B-HRX": ("91.1 %", "0.0330", "BF16-default control", "99.6 %", "engine#3847"),
        "Qwen2.5-Omni-7B-GGUF": ("92.7 %", "0.0221", "BF16-default control", "99.8 %", "engine#3847"),
        "Qwen2.5-Omni-7B-HRX": ("92.7 %", "0.0221", "BF16-default control", "99.8 %", "engine#3847"),
        "Gemma-4-E4B-it-GGUF": ("91.4 %", "0.0460", "BF16-default control", "99.7 %", "engine#3847"),
        "Gemma-4-E4B-it-HRX": ("91.4 %", "0.0460", "BF16-default control", "99.7 %", "engine#3847"),
        "gemma-4-E4B-it-Loom": ("91.4 %", "0.0460", "BF16-default control", "99.7 %", "engine#3847"),
        "Qwen3-Embedding-4B-GGUF": ("95.0 %", "0.0456", "BF16-default control", "99.4 %", "engine#3847"),
        "MiniCPM-V-4.5-GGUF": ("90.0 %", "0.0333", "BF16-default control", "99.7 %", "engine#3847"),
        "MiniCPM-V-4.5-HRX": ("90.0 %", "0.0333", "BF16-default control", "99.7 %", "engine#3847"),
        "MiniCPM-o-2.6-Vision-GGUF": ("91.3 %", "0.0267", "BF16-default control", "99.8 %", "engine#3847"),
        "MiniCPM-o-2.6-HRX": ("91.3 %", "0.0267", "BF16-default control", "99.8 %", "engine#3847"),
        "Qwen3-Embedding-8B-GGUF": ("92.1 %", "0.0403", "BF16-default control", "98.6 %", "engine#3847"),
        "MiniCPM-o-4.5-Vision-GGUF": ("83.2 %", "0.3949", "BF16-default control", "99.7 %", "engine#3847"),
        "MiniCPM-o-4.5-HRX": ("83.2 %", "0.3949", "BF16-default control", "99.7 %", "engine#3847"),
        "Gemma-4-12B-it-GGUF": ("91.9 %", "0.0816", "BF16-default control", "99.8 %", "engine#3847"),
        "Gemma-4-12B-it-MTP-GGUF": ("91.9 %", "0.0816", "BF16-default control", "99.8 %", "engine#3847"),
        "gemma-4-12B-it-Loom": ("91.9 %", "0.0816", "BF16-default control", "99.8 %", "engine#3847"),
        "Gemma-4-E2B-it-GGUF": ("89.6 %", "0.1072", "BF16-default control", "99.8 %", "engine#3847"),
        "Gemma-4-E2B-it-HRX": ("89.6 %", "0.1072", "BF16-default control", "99.8 %", "engine#3847"),
        "gemma-4-E2B-it-Loom": ("89.6 %", "0.1072", "BF16-default control", "99.8 %", "engine#3847"),
        "LFM2.5-24B-A2B-GGUF": ("81.0 %", "0.1506", "BF16-default control", "90.1 %", "also below bar", "engine#3847"),
        "LFM2.5-24B-A2B-HRX": ("81.0 %", "0.1506", "BF16-default control", "90.1 %", "also below bar", "engine#3847"),
        "K2-Horizon-MoVA-36B-A4B-GGUF": ("89.8 %", "0.0694", "BF16-default control", "95.8 %", "engine#3847"),
        "Gemma-4-26B-A4B-it-GGUF": ("95.6 %", "0.0322", "BF16-default control", "98.4 %", "engine#3847"),
        "Gemma-4-26B-A4B-it-MTP-GGUF": ("95.6 %", "0.0322", "BF16-default control", "98.4 %", "engine#3847"),
        "Flint-GGUF": ("87.6 %", "0.1230", "BF16-default control", "95.0 %", "at the bar", "engine#3847"),
        "Qwen3.6-27B-GGUF": ("95.0 %", "0.0133", "BF16-default control", "99.9 %", "engine#3847"),
        "Qwen3.6-27B-MTP-GGUF": ("95.1 %", "0.0132", "BF16-default control", "99.9 %", "engine#3847"),
        "Muse-Glimmer-30B-GGUF": ("93.5 %", "0.0250", "BF16-default control", "99.8 %", "engine#3847"),
        "Qwen3-30B-A3B-GGUF": ("90.9 %", "0.0467", "BF16-default control", "98.8 %", "engine#3847"),
        "Qwen3-30B-A3B-Instruct-2507-GGUF": ("91.2 %", "0.0352", "BF16-default control", "99.1 %", "engine#3847"),
        "GLM-4.7-Flash-GGUF": ("86.9 %", "0.5226", "BF16-default control", "97.7 %", "engine#3847"),
        "GLM-4.7-Flash-HRX": ("86.9 %", "0.5226", "BF16-default control", "97.7 %", "engine#3847"),
        "gpt-oss-120b-mxfp-GGUF": ("83.9 %", "0.0454", "F16", "100.0 % F16 self-control", "engine#3847"),
        "Nemotron-3-Nano-30B-A3B-GGUF": ("93.2 %", "0.0214", "BF16-default control", "98.4 %", "engine#3847"),
        "Qwen3-Coder-30B-A3B-Instruct-GGUF": ("93.4 %", "0.0230", "BF16-default control", "99.0 %", "engine#3847"),
        "Gemma-4-31B-it-GGUF": ("95.2 %", "0.0517", "BF16-default control", "99.9 %", "engine#3847"),
        "Gemma-4-31B-it-MTP-GGUF": ("95.2 %", "0.0517", "BF16-default control", "99.9 %", "engine#3847"),
        "gemma-4-31B-it-Loom": ("95.2 %", "0.0517", "BF16-default control", "99.9 %", "engine#3847"),
        "K2-Horizon-32B-GGUF": ("92.5 %", "0.0285", "BF16-default control", "99.8 %", "engine#3847"),
        "K2-Horizon-32B-HRX": ("92.5 %", "0.0285", "BF16-default control", "99.8 %", "engine#3847"),
        "Qwen3-Coder-Next-GGUF": ("86.7 %", "0.1523", "BF16-default control", "96.0 %", "engine#3847"),
        "Qwen3-Next-80B-A3B-Instruct-GGUF": ("93.2 %", "0.0334", "BF16-default control", "98.8 %", "engine#3847"),
        "Qwen2.5-Coder-32B-Instruct-GGUF": ("93.8 %", "0.0181", "BF16-default control", "99.8 %", "engine#3847"),
    }
    # AT THE BAR (within 1 SE) under cl-closer's interim rule: listed separately, not labelled below-bar
    # until the owner's bar ruling; they are absent from ENTRY_QUALITY_NOTES and the catalogue detail.
    at_the_bar = {
        "Mistral-7B-Instruct-v0.2-NPU": ("95.164 %", "0.585 pp", "94.017-96.311"),
        "Mistral-7B-Instruct-v0.3-NPU": ("95.015 %", "0.594 pp", "93.851-96.178"),
        "Llama-3.2-3B-Instruct-NPU": ("95.312 %", "0.577 pp", "94.182-96.443"),
        "Llama-3.2-3B-NPU": ("95.164 %", "0.585 pp", "94.017-96.311"),
    }
    embedding_rows = {"nomic-embed-text-v1-GGUF", "nomic-embed-text-v1-HRX"}
    jina_rows = {"jina-reranker-v1-tiny-en-GGUF", "jina-reranker-v1-tiny-en-HRX"}
    def keeps_note(detail, figures, bar):
        return bar in (detail or "") and all(f in detail for f in figures)
    for mid, figures in below_bar.items():
        bar = ("below the 0.999 embedding cosine bar" if mid in embedding_rows else
               "rank scores differ from the authors' model" if mid in jina_rows else
               "below the 95 % same-top-1 bar")
        row = entries.get(mid) or {}
        check_that(keeps_note(row.get("detail"), figures, bar),
                   f"arm 8: {mid} keeps its measured below-bar note")
        mutated = (row.get("detail") or "").replace(bar, "")
        check_that(not keeps_note(mutated, figures, bar), f"arm 8: {mid} note-loss mutation is caught")
    for mid in at_the_bar:
        row = entries.get(mid) or {}
        check_that("below the 95 % same-top-1 bar" not in (row.get("detail") or ""),
                   f"arm 8: AT-THE-BAR row {mid} is not labelled below-bar before the ruling")

    # arm 9: Flint-Loom must not claim dflash -- official RecursiveSI/flint ships no drafter (no DFlash
    # companion, no draft tensors in the row file), and its labels should remain the other three.
    flint_loom_labels = (models.get("Flint-Loom") or {}).get("labels") or []
    check_that("dflash" not in flint_loom_labels, "arm 9: Flint-Loom is not labelled dflash")
    check_that(flint_loom_labels == ["chat", "tool-calling", "reasoning"],
               f"arm 9: Flint-Loom keeps its non-draft labels (got {flint_loom_labels})")
    flint_gguf_labels = (models.get("Flint-GGUF") or {}).get("labels") or []
    check_that("dflash" not in flint_gguf_labels, "arm 9: Flint-GGUF is not labelled dflash")

    # A local server_models.json comes from the pinned fork during release qualification.
    # It must be checked against the baseline even when the committed snapshot is green.
    with tempfile.TemporaryDirectory() as tmp:
        local = os.path.join(tmp, "server_models.json")
        with open(local, "w", encoding="utf-8") as f:
            json.dump({"Missing-GGUF": {"recipe": "llamacpp"}}, f)
        args = ["--offline", "--models-file", local, "--check-against-baseline"]
        r = run(args)
        check_that(r.returncode == 1 and "new-unloadable" in r.stdout and "Missing-GGUF" in r.stdout,
                   "arm 10: a local catalogue regression fails the baseline check by name")
        r = run(args + ["--baseline", os.path.join(tmp, "absent.json")])
        check_that(r.returncode == 2, "arm 10: a local check without a baseline cannot pass")
        r = run(["--offline", "--models-file", local, "--check"])
        check_that(r.returncode == 2, "arm 10: --check cannot silently ignore a local catalogue")
        with open(local, "w", encoding="utf-8") as f:
            json.dump({"New-Image": {"recipe": "sd-cpp"}}, f)
        r = run(args)
        check_that(r.returncode == 0 and "no regressions" in r.stdout,
                   "arm 10: a local catalogue uses the same non-text exemption as --refresh")
        with open(local, "w", encoding="utf-8") as f:
            json.dump({}, f)
        check_that(run(args).returncode == 2, "arm 10: an empty local catalogue cannot pass")

    # The FILE column takes precedence over detail. A warning still needs to be visible.
    r = run(["--offline", "--only", "Qwen4-35B-A3B-Gufo", "--only", "Llama-3.2-3B-NPU"])
    check_that(r.returncode == 0 and any(line.startswith("Qwen4-35B-A3B-Gufo") and "warning" in line
                                         and "UD-Q4_K_XL" in line for line in r.stdout.splitlines()),
               "arm 11: architecture support and a measured quality warning can coexist")
    check_that(any(line.startswith("Llama-3.2-3B-NPU ") and "pending" in line and "warning" not in line
                   for line in r.stdout.splitlines()), "arm 11: at-the-bar rows remain distinct")

    # arm 2: one regression is rc 1 and is named
    with tempfile.TemporaryDirectory() as tmp:
        def flip(s, b):
            with open(s, encoding="utf-8") as f:
                ents = json.load(f)["entries"]
            victim = next(k for k, v in ents.items() if v["status"] == "supported")
            edit(s, lambda d: d["entries"][victim].update(status="arch-not-accepted", arch="qwen4exp"))
        victim = next(k for k, v in entries.items() if v["status"] == "supported")
        args = with_copy(tmp, flip)
        r = run(args)
        check_that(r.returncode == 1, f"arm 2: a supported entry turning unsupported is rc 1 (got {r.returncode})")
        check_that(victim in r.stdout and "regressed" in r.stdout,
                   f"arm 2: the failing entry is named ({victim})")

    # arm 3: a NEW entry that does not load is red -- the defect this row exists for
    with tempfile.TemporaryDirectory() as tmp:
        def add(s, b):
            edit(s, lambda d: d["entries"].update(
                {"A-New-Lemonade-Model-Loom": {"recipe": "loom", "status": "no-gguf", "arch": "",
                                               "file": "", "detail": "card names no GGUF"}}))
        args = with_copy(tmp, add)
        r = run(args)
        check_that(r.returncode == 1, f"arm 3: a new unloadable entry is rc 1 (got {r.returncode})")
        check_that("A-New-Lemonade-Model-Loom" in r.stdout and "new-unloadable" in r.stdout,
                   "arm 3: the new entry is named as new-unloadable")

    # arm 3b: a NEW entry on a recipe that does not serve a GGUF at all is NOT red (BACKLOG 12-14 pi-lemsync)
    with tempfile.TemporaryDirectory() as tmp:
        def add_nontext(s, b):
            edit(s, lambda d: d["entries"].update(
                {"A-New-Strata-Model-Not-In-Catalogue": {"recipe": "strata", "status": "non-text", "arch": "",
                                                      "file": "", "detail": "recipe strata does not serve a GGUF"}}))
        args = with_copy(tmp, add_nontext)
        r = run(args)
        check_that(r.returncode == 0,
                   f"arm 3b: a new non-text entry is not red (got {r.returncode}: {r.stdout[-160:]!r})")
        check_that("new-unloadable" not in r.stdout, "arm 3b: it is not reported as new-unloadable")
        rv = run(args + ["--verbose"])
        check_that("A-New-Strata-Model-Not-In-Catalogue" in rv.stdout and "new-non-text" in rv.stdout,
                   "arm 3b: --verbose names the new non-text entry as new-non-text")

    # arm 3c: the exemption is scoped to recipes that serve no TEXT model at all -- a NEW row on our own engine's
    # recipe (`onebit`, q4nx packs) or on `ryzenai-llm` (AMD's NPU runtime) stays red (review on engine#4522)
    for recipe in ("onebit", "ryzenai-llm"):
        with tempfile.TemporaryDirectory() as tmp:
            def add_tracked(s, b, recipe=recipe):
                edit(s, lambda d: d["entries"].update(
                    {"A-New-Model-1bit": {"recipe": recipe, "status": "non-text", "arch": "",
                                          "file": "", "detail": f"recipe {recipe} does not serve a GGUF"}}))
            args = with_copy(tmp, add_tracked)
            r = run(args)
            check_that(r.returncode == 1, f"arm 3c: a new {recipe} non-text row is rc 1 (got {r.returncode})")
            check_that("A-New-Model-1bit" in r.stdout and "new-unloadable" in r.stdout,
                       f"arm 3c: the new {recipe} row is named new-unloadable")

    # arm 4: a status the tool never writes is cannot-tell, not a pass
    with tempfile.TemporaryDirectory() as tmp:
        def typo(s, b):
            with open(s, encoding="utf-8") as f:
                ents = json.load(f)["entries"]
            victim = next(iter(ents))
            edit(s, lambda d: d["entries"][victim].update(status="mostly-fine"))
        args = with_copy(tmp, typo)
        r = run(args)
        check_that(r.returncode == 2, f"arm 4: an unknown status is rc 2, cannot tell (got {r.returncode})")

    # arm 5: no baseline, no green
    with tempfile.TemporaryDirectory() as tmp:
        snap2 = os.path.join(tmp, "catalogue.json")
        shutil.copy(SNAPSHOT, snap2)
        r = run(["--check", "--snapshot", snap2, "--baseline", os.path.join(tmp, "absent.json")])
        check_that(r.returncode == 2, f"arm 5: a missing baseline is rc 2 (got {r.returncode})")

    # arm 6: --check reads two files and nothing else. A dead proxy is how that is measurable here.
    dead = {"http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9",
            "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9"}
    r = run(["--check"], env=dead)
    check_that(r.returncode == 0, f"arm 6: --check answers behind a dead proxy, so it uses no network (rc {r.returncode})")

    for c in checks:
        print(f"ok   {c}")
    for f in fails:
        print(f"FAIL {f}", file=sys.stderr)
    print(f"lemonade_coverage_test: {len(checks) - len(fails)}/{len(checks)} "
          f"{'passed' if not fails else 'FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
