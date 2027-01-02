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
"""lemonade_coverage.py -- which Lemonade catalogue entries our engine can actually load.

Lemonade's catalogue (`lemonade-sdk/lemonade`, `src/cpp/resources/server_models.json`) advertises
models on our stack: `loom` (a Loom card), `llamacpp-hrx` (a GGUF we serve) and `llamacpp` (a GGUF
Lemonade serves itself). Whether one of those loads is decided by ONE fact in the file's header,
`general.architecture`: `app/serve.cpp` refuses an architecture outside
`registry/architectures.json` (`gguf_architectures.hrx`) with

    <file>: architecture <arch> is not in the engine's llama.cpp (registry/architectures.json)

so the only honest coverage answer is read from the GGUF the entry resolves to, not from its name.

How an entry resolves to a file:

  llamacpp-hrx / llamacpp   `checkpoint` is `repo:file.gguf` (or `repo:QUANT`, a quant tag). The repo
                            is listed and the named file (or the first/sole .gguf) is used.
  loom                      `checkpoint` is a Loom CARD (`loom-fun/<owner>-<model>-loom`), which carries
                            no GGUF of its own: `model.json` names `parameter/<file>.gguf` with
                            `origin: @checkpoint/<file>.gguf`, and `origins.checkpoint` names the HF
                            repository and revision. That file is the one the card binds. The drafter
                            (`@drafter/...`, an MTP/DFlash head) and `mmproj-*.gguf` are never picked:
                            they are not the text model.

The header is read with an HTTP Range GET -- the key/value block, which starts at byte 24 and holds
`general.architecture` as (almost always) the first key. No model is downloaded; the request starts at
64 KiB and grows only if the KV block is larger. A `--tensors` pass (implied for a 1/2-bit file name)
reads far enough to count tensor types, because a Q1_0 checkpoint on a Q1_0 engine fails on the QUANT,
not the architecture, and that difference decides whose bug it is.

Classification (one of five, never a guess):

  supported           general.architecture is in registry/architectures.json gguf_architectures.hrx
  arch-not-accepted   it is not -- the arch is named
  no-gguf             the repo contains no file the entry can use; the report says what it DOES hold
  non-text            the recipe does not serve a GGUF at all (whispercpp, sd-cpp, kokoro, ...), or serves one
                      this engine cannot open -- the detail says which, and what to serve instead
  fetch-failed        the listing/header could not be read -- the HTTP code is named

Usage:

  lemonade_coverage.py --refresh [--write-snapshot] [--write-baseline]
                                                      # network: pin the catalogue, resolve every entry;
                                                      # --write-snapshot writes registry/lemonade-catalogue.json,
                                                      # --write-baseline the baseline (without them, --refresh writes nothing)
  lemonade_coverage.py --check [--offline]            # offline against the committed snapshot: rc 1 on a
                                                      # regression or a NEW entry we cannot load, 0 clean,
                                                      # 2 cannot tell (a file is missing/unreadable)
  lemonade_coverage.py [--models-file F] [--json] [--recipe R ...] [--only SUBSTR ...]
  lemonade_coverage.py --self-test                    # hermetic arms; no network, no repository reads

`--check` reads two committed files and nothing else, which is why it is a pre-PR row: a catalogue
refresh that lands an entry we cannot load is a red line in the PR that lands it, not a Discord message
three weeks later. `--refresh` is the scheduled job (`.github/workflows/lemonade-coverage.yml`) and the
documented command; it is the only mode that needs the network.

Cached under `.cache/lemonade-coverage/` in the repository (never /tmp): API bodies, parsed headers and
the catalogue. Nothing binary-sized is kept -- a header is stored as {arch, file_type, tensor_types}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / "registry" / "lemonade-catalogue.json"
BASELINE = ROOT / "registry" / "lemonade-coverage.json"
REGISTRY = ROOT / "registry" / "architectures.json"
LOOM_REGISTRY = ROOT / "registry" / "loom-community.json"
CACHE = ROOT / ".cache" / "lemonade-coverage"

GH_API = "https://api.github.com"
HF_API = "https://huggingface.co/api/models"
HF_RESOLVE = "https://huggingface.co"
CATALOGUE_REPO = "lemonade-sdk/lemonade"
CATALOGUE_PATH = "src/cpp/resources/server_models.json"

# Recipes whose serving path hands a GGUF to llama.cpp. Everything else (whispercpp, sd-cpp, kokoro,
# ryzenai-llm, vllm, ...) is a different loader and is reported non-text rather than guessed at.
GGUF_RECIPES = ("llamacpp", "llamacpp-hrx", "loom", "gufo", "ds4", "rocmfpx")  # gufo (another engine, v0.37+) serves plain GGUF
#   checkpoints: Qwen4-35B-A3B-Gufo = unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL, the same file as Qwen4-35B-A3B-GGUF.
#   ds4 (engine#3849) is antirez's llama.cpp container: its ten rows name a GGUF trunk as `repo:file` or as
#   {main, draft}, and both shapes already resolve here -- `main` is the text model and the DSpark head in
#   `draft` is never read, which is right: it drafts for its trunk and cannot generate (engine#3850).
#   rocmfpx (engine#3849) is a llama.cpp fork for 4-bit-float Strix Halo weights: its GGUFs carry ggml types 100/101
#   (Q4_0_ROCMFP4 / _FAST, 32 weights per block, unsigned E4M3 scales). `1bit serve` detects those tensors in the
#   header and passes --dequant-rocmfp4 f16, materialising them as F16 while loading, so the arch is an ordinary one
#   (gemma4, qwen35, qwen35moe) and the file loads -- with a warning, because the types are well below its own quality
#   bar (87.4 % / 72.3 % same-top-1; docs/serve.md "ROCmFP4", engine#3851).

# A recipe that serves files of its own, where "does not serve a GGUF" would be false: what the file is, and the
# GGUF a user can serve instead (engine#3849). Recipes not named here keep the plain sentence.
NON_TEXT_NOTES = {
    # magic HGN1, version 2: a container of its own with its own runtime; the pack repo holds no .gguf at all.
    # TWO catalogue rows are on this recipe, not one -- Qwen3.8-Flash-Next-Halogen and Qwen4-35B-A3B-Halogen -- and
    # both base models are already `supported` on a route we own (`Qwen3.8-Flash-Next-Loom`, `Qwen4-35B-A3B-Loom`,
    # arch qwen4exp), which is what keeps them out of #3741's "text models we serve not at all" list honestly: the
    # artifact is a foreign runtime, the MODEL is served. Both entries carry a vision tower, so the row is
    # vision-capable and `non-text` describes the artifact rather than the model. Saying it here rather than in the
    # issue, because the next reader of this table is the one who has to decide whether a foreign-runtime artifact
    # counts against catalogue coverage.
    "halogen": "serves .hgn packs (HGN1 container, its own runtime; the repo holds no .gguf) -- the same base "
               "model is served as a GGUF, unsloth/Qwen3.8-Flash-Next-GGUF, and BOTH catalogue rows on this recipe "
               "(Qwen3.8-Flash-Next-Halogen, Qwen4-35B-A3B-Halogen) have their base model supported on loom, so a "
               "count of text models we do not serve has to say which of the two it means",
    # engine#3864: whispercpp serves an ONNX encoder/decoder pair, not a GGUF, and some repos ship the encoder's
    # VitisAI cache instead (`ggml-*-encoder-vitisai.rai`), which the engine refuses by name (npu/audio_pack.cpp).
    # The way out is the pair, so the row says so rather than leaving an operator to discover it.
    "whispercpp": "serves Whisper's ONNX encoder/decoder pair, not a GGUF (some repos ship only the encoder's "
                  "VitisAI cache, *.rai, which this engine does not execute) -- point tools/whisper_transcribe at "
                  "the same model's encoder_model.onnx + decoder_model.onnx, e.g. onnx-community/whisper-small",
}

# A row whose file loads but measures below the 95 % same-top-1 bar says so, with the figure and the reference it
# was measured against, wherever the row is offered (engine#4170 ruling 3). Keyed by catalogue id, not recipe: the
# two halogen rows are different packs and each carries its own measurement (Qwen4-35B-A3B-Halogen 88.0 %,
# Qwen3.8-Flash-Next-Halogen 89.9 %, engine#3847).
ENTRY_QUALITY_NOTES = {
    # engine#4170: the pack converted by tools/hgn_to_gguf.py at #4668 (8fc3f968), CPU, 16 x 512 wikitext-2:
    # same top-1 88.015 % +- 0.509 (clustered SE 0.612), mean KLD 0.0863, PPL 7.938 vs 7.858, against unsloth's
    # Qwen4-35B-A3B UD-Q4_K_M. The writer is exact (881/881 tensors); the gap is the ~4.1-bpw pack's own
    # quantization (the 6-bpw file scored 89.85 % against the same reference, engine#3852).
    "Qwen4-35B-A3B-Halogen": "below the 95 % same-top-1 bar: 88.0 % (16 x 512 wikitext-2, KLD 0.086, PPL 7.94 vs "
                             "7.86) against unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M, converted with tools/hgn_to_gguf.py "
                             "(engine#4170)",
    # engine#3847 row measured 2026-12-23 on peonist-ai/halogen-qwen3.8-flash-next@353dc686 main
    # qwen38-flash-next-v2.hgn (66,687,678,432 B) + PLE qwen38-flash-next-ngram.hgn (51,200,246,144 B),
    # converted with tools/hgn_to_gguf.py (188,111,038,112 B, 1056/1056 tensors): cl-closer's build-mb
    # instrument, 16 x 512 wikitext-2, CPU; same top-1 89.926 % +- 0.471, mean KLD 0.184432 +- 0.007327,
    # PPL(Q) 2.184420 vs base 2.069775 (ratio 1.055390), against saved logits of the same-base
    # unsloth/Qwen3.8-Flash-Next-GGUF UD-IQ4_XS (93,672,359,738 B).
    "Qwen3.8-Flash-Next-Halogen": "below the 95 % same-top-1 bar: 89.9 % (16 x 512 wikitext-2, mean KLD 0.1844) "
                                  "against unsloth/Qwen3.8-Flash-Next-GGUF UD-IQ4_XS, converted with "
                                  "tools/hgn_to_gguf.py (engine#3847)",
    # engine#3847 row measured 2026-12-25 on unsloth/Qwen3.8-Flash-Next-GGUF@f5d175de
    # UD-Q4_K_XL 4 shards (111,334,654,778 B) + shared MTP Q8_0 2,786,568,256 B + mmproj-BF16
    # 907,542,944 B: cl-closer's build-mb instrument (llama.cpp fork eaa35a3bc, CPU -t 4), 16 x 512
    # wikitext-2; same top-1 92.770 % +- 0.406, mean KLD 0.077217 +- 0.004135, PPL(Q) 2.139550
    # vs base 2.126151 (ratio 1.006302) against the F32-activation reference built from the BF16
    # unsloth/Qwen3.8-Flash-Next-GGUF@f5d175de (354,029,930,496 B); BF16-default control
    # 96.716 % +- 0.279 (KLD 0.016938). Row arm (a) #3723 92.641 % +- 0.204 vs Q8_0 (below bar).
    "Qwen3.8-Flash-Next-Gufo": "below the 95 % same-top-1 bar: 92.8 % (16 x 512 wikitext-2, mean KLD 0.0772) "
                                "against the F32-activation reference built from the BF16 "
                                "unsloth/Qwen3.8-Flash-Next-GGUF; 96.7 % BF16-default control (engine#3847)",
    # engine#3847 owner decision (22 Dec 2026): Qwen4-35B-A3B and ZAYA rows below the 95 % bar carry the
    # measured same-top-1 and the warning wherever the row is offered. Only rows measured on the file they
    # resolve to are listed.
    "Qwen4-35B-A3B-GGUF": "below the 95 % same-top-1 bar: 91.8 % (16 x 512 wikitext-2, mean KLD 0.0407) "
                           "against the F32-activation reference built from the BF16 unsloth/Qwen4-35B-A3B-GGUF; "
                           "93.9 % against upstream llama.cpp (engine#3847)",
    "Qwen4-35B-A3B-Gufo": "below the 95 % same-top-1 bar: 91.8 % (16 x 512 wikitext-2, mean KLD 0.0407) "
                           "against the F32-activation reference built from the BF16 unsloth/Qwen4-35B-A3B-GGUF; "
                           "93.9 % against gufo's own llama.cpp reference (engine#3847)",
    "Qwen4-35B-A3B-UD-Q4_K_XL-Loom": "below the 95 % same-top-1 bar: 91.8 % (16 x 512 wikitext-2, mean KLD 0.0407) "
                                      "against the F32-activation reference built from the BF16 "
                                      "unsloth/Qwen4-35B-A3B-GGUF; 93.9 % against upstream llama.cpp (engine#3847)",
    # engine#3847 row measured 2026-12-23 on loom-fun/Qwen4-35B-A3B-GGUF@900d7047 Q4_K_M (36,007,915,136 B,
    # sha256 064e8f1c...): cl-closer's build-mb instrument, 16 x 512 wikitext-2, CPU; same top-1 87.941 % +- 0.510,
    # mean KLD 0.085586 +- 0.002793, PPL(Q)/PPL(base) 1.022311 +- 0.007919 vs the 95.588 % control.
    "Qwen4-35B-A3B-Loom": "below the 95 % same-top-1 bar: 87.9 % (16 x 512 wikitext-2, mean KLD 0.0856) "
                          "against the F32-activation reference built from the BF16 unsloth/Qwen4-35B-A3B-GGUF "
                          "(engine#3847)",
    # engine#3847 row measured 2026-12-23 on unsloth/Qwen4-35B-A3B-GGUF@85a51187 UD-Q6_K_XL
    # (52,211,487,008 B, shards 078773c0.../537fac73...): cl-closer's build-mb instrument, 16 x 512
    # wikitext-2, CPU; same top-1 93.431 % +- 0.388, mean KLD 0.029196 +- 0.001435, PPL(Q)/PPL(base)
    # 0.996121 +- 0.004522 vs the 95.588 % control.
    "Qwen4-35B-A3B-UD-Q6_K_XL-Loom": "below the 95 % same-top-1 bar: 93.4 % (16 x 512 wikitext-2, mean KLD 0.0292) "
                                      "against the F32-activation reference built from the BF16 "
                                      "unsloth/Qwen4-35B-A3B-GGUF (engine#3847)",
    # engine#3847 row measured 2026-12-23 on unsloth/Qwen4-35B-A3B-GGUF@85a51187 UD-Q8_K_XL
    # (62,290,657,568 B, shards fd55f4db.../537fac73...): same instrument; same top-1 93.701 % +- 0.380,
    # mean KLD 0.017976 +- 0.000729, PPL(Q)/PPL(base) 1.001629 +- 0.003494 vs the 95.588 % control.
    "Qwen4-35B-A3B-UD-Q8_K_XL-Loom": "below the 95 % same-top-1 bar: 93.7 % (16 x 512 wikitext-2, mean KLD 0.0180) "
                                      "against the F32-activation reference built from the BF16 "
                                      "unsloth/Qwen4-35B-A3B-GGUF (engine#3847)",
    # engine#3847 row measured 2026-12-23 on amd/Qwen3-1.7B_rai_1.9.0_npu@a8f5e614defa (42 files,
    # 2,660,243,236 B; LFS sha256 verified): no-root AMD Ryzen AI 1.9 runtime with
    # fusion_opt_io_bind_kv_cache=0 vs our NPU route, teacher-forced on 14 wikitext-2 prose prompts x
    # 96 greedy tokens = 1,344 positions; same top-1 92.485 % (1243/1344; binomial SE 0.719 pp,
    # prompt-level SE 0.861 pp, 95 % CI 91.076-93.895 %). Row proof engine#3847 comment 7988301357;
    # #3861's redirect serves the same imported container.
    "Qwen3-1.7B-NPU": "below the 95 % same-top-1 bar: 92.485 % same top-1 (teacher-forced, 1,344 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    # engine#3847 row measured 2026-12-23 on unsloth/Qwen3.6-35B-A3B-MTP-GGUF@5bc3e238
    # Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf (22,853,663,008 B, sha256 55983c5a...): frozen lp345 345dbad3c
    # instrument, 8 x 512 wikitext-2, CPU; same top-1 94.804 % (1934/2040; binomial SE 0.491, clustered
    # SE 0.831), mean KLD 0.014584, PPL 6.2222 vs 6.1918 against the full-precision BF16 base from
    # unsloth/Qwen3.6-35B-A3B-GGUF@a483e9e6.
    # engine#3847 row measured 2026-12-23 on plunderstruck/Qwen3.6-35B-A3B-MTP-ROCmFP4-GGUF@fe537448
    # Qwen3.6-35B-A3B-MTP-ROCmFP4-STRIX-embF16-headQ6.gguf (19,861,420,064 B, sha256 a6775c0f...):
    # cl-closer's build-mb instrument, 16 x 512 wikitext-2, CPU; same top-1 89.853 % +- 0.473, mean KLD
    # 0.058513 +- 0.002034, PPL(Q)/PPL(base) 1.035876 +- 0.006852 vs the 98.235 % control.
    "Qwen3.6-35B-A3B-ROCmFP4-MTP": "below the 95 % same-top-1 bar: 89.9 % (16 x 512 wikitext-2, mean KLD 0.0585) "
                                    "against the F32-activation reference built from the BF16 "
                                    "unsloth/Qwen3.6-35B-A3B-GGUF (engine#3847)",
    # engine#3847 row measured 2026-12-23 on kingjones777/Gemma-4-26B-A4B-it-ROCmFP4-GGUF@48f2f3b2
    # gemma-4-26B-A4B-it-Q4_0_ROCMFP4_FAST_COHERENT.gguf (13,674,256,864 B, sha256 df4ae1be...):
    # build-mb-parse (llama.cpp fork eaa35a3bc + tokenization-only parse_special/add_bos=false patch),
    # template-aware 4 x 512 rendered chat corpus (1,020 positions), CPU; same top-1 86.275 % +- 1.078,
    # mean KLD 0.186969, target PPL 30.6695 vs 28.1287 (ratio 1.090328) vs the 99.020 % BF16-default control.
    "Gemma-4-26B-A4B-it-ROCmFP4": "below the 95 % same-top-1 bar: 86.3 % (4 x 512 rendered chat corpus, "
                                  "mean KLD 0.1870) against the method-B F32-activation reference built from "
                                  "the BF16 unsloth/gemma-4-26B-A4B-it-GGUF with build-mb-parse (eaa35a3bc + "
                                  "parse_special) (engine#3847)",
    "Qwen3.6-35B-A3B-Strata": "below the 95 % same-top-1 bar: 94.8 % (8 x 512 wikitext-2, mean KLD 0.0146) "
                               "against the full-precision BF16 base from unsloth/Qwen3.6-35B-A3B-GGUF@a483e9e6 "
                               "(engine#3847)",
    # engine#3847 #3741 arm (b) slice XL row #92 measured 2026-12-25 on
    # unsloth/Qwen3.6-35B-A3B-GGUF@a483e9e6 : Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
    # (22,360,456,160 B, sha256 707a55a8...): official Qwen/Qwen3.6-35B-A3B@345d467b
    # checked (apache-2.0; qwen3_5_moe 40 layers + 1 MTP, hidden 2048, 256 experts top-8,
    # vocab 248320, ctx 262144, add_bos false); build-mb instrument fork eaa35a3bc,
    # 16 x 512 wikitext-2, CPU -t 4, raw wikitext (GGUF template 8057 B differs official
    # 7816 B; no chat template); same top-1 94.951 % +- 0.343 (4,096 scored positions;
    # 95 % Wilson 94.237-95.580), mean KLD 0.012607 +- 0.000659, max 1.666064, RMS dp
    # 3.185 +- 0.186 %, PPL(Q) 7.112467 vs base 7.096984 (ratio 1.002182 +- 0.002844);
    # BF16-default control 98.235 % +- 0.206 (KLD 0.002458). Same file serves
    # Qwen3.6-35B-A3B-GGUF (llamacpp-hrx) only; MTP/Loom/Strata/vLLM use different files/recipes.
    "Qwen3.6-35B-A3B-GGUF": "below the 95 % same-top-1 bar: 94.951 % (16 x 512 wikitext-2, mean KLD 0.0126) "
                             "against the F32-activation reference built from the BF16 "
                             "unsloth/Qwen3.6-35B-A3B-GGUF; 98.2 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice XL row #93 measured 2026-12-25 on
    # unsloth/Qwen3.6-35B-A3B-MTP-GGUF@5bc3e238d916f48a861bac2f8a1990a0e9b7e98d :
    # Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf (22,853,663,008 B, sha256 55983c5a...): official
    # Qwen/Qwen3.6-35B-A3B@345d467b checked (apache-2.0; qwen3_5_moe 40 layers + 1 MTP,
    # hidden 2048, 256 experts top-8, vocab 248320, ctx 262144, add_bos false); BF16 source
    # same unsloth repo/rev : BF16/Qwen3.6-35B-A3B-BF16-00001-of-00002.gguf
    # 49,913,715,456 B sha256 a172dfea... + ...-00002 21,152,227,104 B sha256 b90b4d07...;
    # build-mb instrument fork eaa35a3bc, 16 x 512 wikitext-2, CPU -t 4, raw wikitext (GGUF
    # template 8057 B differs official 7816 B; no chat template); row and BF16 MTP blk.40
    # tensors ignored by llama-perplexity (no drafting/MTP in arm (b)); same top-1
    # 95.000 % +- 0.341 (4,096 scored positions; 95 % Wilson 94.289-95.626), mean KLD
    # 0.012842 +- 0.000687, max 1.579501, RMS dp 3.164 +- 0.190 %, PPL(Q) 7.089867 vs base
    # 7.096984 (ratio 0.998997 +- 0.002985), value-SE 94.659 < 95 -> below bar; BF16-default
    # control 98.235 % +- 0.206 (KLD 0.002458) PASS. Catalogue row Qwen3.6-35B-A3B-MTP-GGUF
    # only resolves to this UD-Q4_K_XL file; Loom/Strata/ROCmFP4/vLLM use different files/recipes.
    "Qwen3.6-35B-A3B-MTP-GGUF": "below the 95 % same-top-1 bar: 95.000 % (16 x 512 wikitext-2, "
                                 "mean KLD 0.0128) against the F32-activation reference built from the BF16 "
                                 "unsloth/Qwen3.6-35B-A3B-MTP-GGUF; 98.2 % BF16-default control (engine#3847)",
    # engine#3847 row measured 2026-12-23 on kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF@e3a9e48d
    # Qwen3.8-27B-Q4_0_ROCMFP4_STRIX.gguf (14,760,069,472 B, sha256 675010e9...):
    # build-mb-parse (llama.cpp fork eaa35a3bc + parse_special=true), template-aware 4 x 512 rendered
    # chat corpus (1,020 positions), CPU; same top-1 89.706 % +- 0.952, mean KLD 0.049091 +- 0.003253,
    # PPL(Q)/PPL(base) 1.040809 +- 0.013233 vs the 99.902 % BF16-default-activations control.
    "Qwen3.8-27B-ROCmFP4-STRIX-MTP": "below the 95 % same-top-1 bar: 89.7 % (4 x 512 rendered chat corpus, "
                                     "mean KLD 0.0491) against the method-B F32-activation reference built from "
                                     "the BF16 unsloth/Qwen3.8-27B-GGUF with build-mb-parse (eaa35a3bc + "
                                     "parse_special) (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row measured 2026-12-25 on
    # unsloth/Qwen3-0.6B-GGUF@50968a44 : Qwen3-0.6B-Q4_0.gguf (382,156,480 B, sha256 33bcc570...):
    # cl-closer's build-mb instrument (llama.cpp fork eaa35a3bc, CPU -t 4), 16 x 512 wikitext-2;
    # same top-1 79.314 % +- 0.634 (4,096 scored positions; binomial SE 0.633; 95 % Wilson
    # 78.046-80.527), mean KLD 0.140305 +- 0.002821, PPL(Q) 27.223877 vs base 25.206426
    # (ratio 1.080037 +- 0.010716) against the F32-activation reference built from the BF16
    # unsloth/Qwen3-0.6B-GGUF; BF16-default control 99.706 % +- 0.085 (KLD 0.000045). The same file is
    # served as Qwen3-0.6B-GGUF (llamacpp) and Qwen3-0.6B-HRX (llamacpp-hrx); both rows carry it.
    "Qwen3-0.6B-GGUF": "below the 95 % same-top-1 bar: 79.3 % (16 x 512 wikitext-2, mean KLD 0.140) "
                        "against the F32-activation reference built from the BF16 unsloth/Qwen3-0.6B-GGUF; "
                        "99.7 % BF16-default control (engine#3847)",
    "Qwen3-0.6B-HRX": "below the 95 % same-top-1 bar: 79.3 % (16 x 512 wikitext-2, mean KLD 0.140) "
                       "against the F32-activation reference built from the BF16 unsloth/Qwen3-0.6B-GGUF; "
                       "99.7 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #12 measured 2026-12-25 on
    # IFM/K2-Horizon-0.9B-GGUF@8935f25e : K2-Horizon-1B-Q4_K_M.gguf (666,184,064 B, sha256 78bff592...):
    # build-mb instrument (fork eaa35a3bc, CPU -t 4), 16 x 512 wikitext-2; same top-1 82.475 % +- 0.595
    # (4,096 scored positions; binomial SE 0.594; 95 % Wilson 81.280-83.609), mean KLD 0.106858 +- 0.002104,
    # max 2.496626, RMS dp 8.166 +- 0.239 %, PPL(Q) 17.267651 vs base 15.390819 (ratio 1.121945 +- 0.008505)
    # against the F32-activation reference built from the BF16 IFM/K2-Horizon-0.9B-GGUF; BF16-default
    # control 99.534 % +- 0.107 (KLD 0.000049). The same file is served as K2-Horizon-0.9B-GGUF (llamacpp)
    # and K2-Horizon-0.9B-HRX (llamacpp-hrx); both rows carry it.
    "K2-Horizon-0.9B-GGUF": "below the 95 % same-top-1 bar: 82.5 % (16 x 512 wikitext-2, mean KLD 0.1069) "
                             "against the F32-activation reference built from the BF16 IFM/K2-Horizon-0.9B-GGUF; "
                             "99.5 % BF16-default control (engine#3847)",
    "K2-Horizon-0.9B-HRX": "below the 95 % same-top-1 bar: 82.5 % (16 x 512 wikitext-2, mean KLD 0.1069) "
                            "against the F32-activation reference built from the BF16 IFM/K2-Horizon-0.9B-GGUF; "
                            "99.5 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #13 measured 2026-12-25 on
    # OpenBMB/MiniCPM5-1B-GGUF@5385560d : MiniCPM5-1B-Q4_K_M.gguf (688,065,920 B, sha256 81b64d05...):
    # official openbmb/MiniCPM5-1B@ac83f813 BF16 safetensors converted to BF16 GGUF with fork eaa35a3bc;
    # build-mb instrument, 16 x 512 wikitext-2, CPU -t 4, tokenizer.ggml.add_bos_token=false override to
    # match official tokenizer_config/row (converter had written true from the tokenizer post_processor); same
    # top-1 80.368 % +- 0.622 (4,096 scored positions; 95 % Wilson 79.123-81.556), mean KLD 0.106700 +- 0.003105,
    # max 10.087490, RMS dp 6.641 +- 0.212 %, PPL(Q) 31.680205 vs base 29.078699 (ratio 1.089464 +- 0.009485);
    # BF16-default control 99.632 % +- 0.095 (KLD 0.000064). Same file served as MiniCPM5-1B-GGUF (llamacpp)
    # and MiniCPM5-1B-HRX (llamacpp-hrx); both rows carry it.
    "MiniCPM5-1B-GGUF": "below the 95 % same-top-1 bar: 80.4 % (16 x 512 wikitext-2, mean KLD 0.1067) "
                         "against the F32-activation reference built from the official BF16 openbmb/MiniCPM5-1B "
                         "converted to GGUF; 99.6 % BF16-default control (engine#3847)",
    "MiniCPM5-1B-HRX": "below the 95 % same-top-1 bar: 80.4 % (16 x 512 wikitext-2, mean KLD 0.1067) "
                        "against the F32-activation reference built from the official BF16 openbmb/MiniCPM5-1B "
                        "converted to GGUF; 99.6 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #14 measured 2026-12-25 on
    # LiquidAI/LFM2-1.2B-GGUF@5399e76c : LFM2-1.2B-Q4_K_M.gguf (730,893,248 B, sha256 55175400...):
    # official LiquidAI/LFM2-1.2B@40f3da0d BF16 safetensors (148/148 BF16) converted to BF16 GGUF with
    # fork eaa35a3bc; build-mb instrument, 16 x 512 wikitext-2, CPU -t 4; same top-1 88.701 % +- 0.496
    # (4,096 scored positions; 95 % Wilson 87.695-89.634), mean KLD 0.039714 +- 0.000877, max 1.487391,
    # RMS dp 4.740 +- 0.209 %, PPL(Q) 16.721911 vs base 16.384596 (ratio 1.020587 +- 0.005081);
    # BF16-default control 99.632 % +- 0.095 (KLD 0.000031). Same file served as LFM2-1.2B-GGUF (llamacpp)
    # and LFM2-1.2B-HRX (llamacpp-hrx); both rows carry it.
    "LFM2-1.2B-GGUF": "below the 95 % same-top-1 bar: 88.7 % (16 x 512 wikitext-2, mean KLD 0.0397) "
                       "against the F32-activation reference built from the official BF16 LiquidAI/LFM2-1.2B "
                       "converted to GGUF; 99.6 % BF16-default control (engine#3847)",
    "LFM2-1.2B-HRX": "below the 95 % same-top-1 bar: 88.7 % (16 x 512 wikitext-2, mean KLD 0.0397) "
                      "against the F32-activation reference built from the official BF16 LiquidAI/LFM2-1.2B "
                      "converted to GGUF; 99.6 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #15 measured 2026-12-25 on
    # LiquidAI/LFM2.5-1.2B-Instruct-GGUF@8ed28802 : LFM2.5-1.2B-Instruct-Q4_K_M.gguf (730,895,168 B, sha256 b1b3de11...):
    # official BF16 GGUF LiquidAI/LFM2.5-1.2B-Instruct-GGUF@8ed28802 (LFM2.5-1.2B-Instruct-BF16.gguf
    # 2,343,326,528 B, sha256 3d80914b...); build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4;
    # same top-1 83.162 % +- 0.586 (4,096 scored positions; 95 % Wilson 81.985-84.277), mean KLD 0.103993 +- 0.002444,
    # max 3.204681, RMS dp 6.996 +- 0.204 %, PPL(Q) 22.442102 vs base 20.174972 (ratio 1.112373 +- 0.009733);
    # BF16-default control 99.461 % +- 0.115 (KLD 0.000064). Same file served as LFM2.5-1.2B-Instruct-GGUF
    # (llamacpp) and LFM2.5-1.2B-Instruct-HRX (llamacpp-hrx); both rows carry it.
    "LFM2.5-1.2B-Instruct-GGUF": "below the 95 % same-top-1 bar: 83.2 % (16 x 512 wikitext-2, mean KLD 0.1040) "
                                  "against the F32-activation reference built from the official BF16 "
                                  "LiquidAI/LFM2.5-1.2B-Instruct-GGUF; 99.5 % BF16-default control (engine#3847)",
    "LFM2.5-1.2B-Instruct-HRX": "below the 95 % same-top-1 bar: 83.2 % (16 x 512 wikitext-2, mean KLD 0.1040) "
                                 "against the F32-activation reference built from the official BF16 "
                                 "LiquidAI/LFM2.5-1.2B-Instruct-GGUF; 99.5 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #16 measured 2026-12-25 on
    # unsloth/Llama-3.2-1B-Instruct-GGUF@b69aef11 : Llama-3.2-1B-Instruct-UD-Q4_K_XL.gguf (834,203,680 B, sha256 bb1e3013...):
    # official meta-llama/Llama-3.2-1B-Instruct@92131767 is gated manual (raw config/README/tokenizer HTTP 401); worklist
    # BF16 source unsloth/Llama-3.2-1B-Instruct-BF16.gguf 2,479,595,264 B sha256 f5d05e90...; build-mb instrument
    # (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 91.397 % +- 0.439 (4,096 scored positions; 95 %
    # Wilson 90.499-92.217), mean KLD 0.028303 +- 0.000727, max 1.424737, RMS dp 4.230 +- 0.162 %, PPL(Q)
    # 16.361198 vs base 15.874637 (ratio 1.030650 +- 0.004333); BF16-default control 99.779 % +- 0.073 (KLD
    # 0.000024). Same file served as Llama-3.2-1B-Instruct-GGUF (llamacpp) and Llama-3.2-1B-Instruct-HRX (llamacpp-hrx).
    "Llama-3.2-1B-Instruct-GGUF": "below the 95 % same-top-1 bar: 91.4 % (16 x 512 wikitext-2, mean KLD 0.0283) "
                                   "against the F32-activation reference built from the BF16 "
                                   "unsloth/Llama-3.2-1B-Instruct-GGUF; 99.8 % BF16-default control (engine#3847)",
    "Llama-3.2-1B-Instruct-HRX": "below the 95 % same-top-1 bar: 91.4 % (16 x 512 wikitext-2, mean KLD 0.0283) "
                                  "against the F32-activation reference built from the BF16 "
                                  "unsloth/Llama-3.2-1B-Instruct-GGUF; 99.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #25 measured 2026-12-25 on
    # unsloth/Llama-3.2-3B-Instruct-GGUF@e7d0997e49c9 : Llama-3.2-3B-Instruct-UD-Q4_K_XL.gguf (2,060,886,464 B, sha256 2ca38452...):
    # official meta-llama/Llama-3.2-3B-Instruct@0cb88a4f is gated manual (README/LICENSE 200; config/generation/
    # tokenizer_config/tokenizer HTTP 401); unsloth wrapper config/README checked (LlamaForCausalLM 28 layers/3072
    # hidden/24:8 heads/vocab 128256/ctx 131072/rope llama3 x32, bf16); BF16 source
    # unsloth/Llama-3.2-3B-Instruct-GGUF@e7d0997e : Llama-3.2-3B-Instruct-BF16.gguf 6,433,687,744 B sha256 9b8dce13...;
    # row==BF16 chat template sha256 d82792f9..., wiki ids 289,077 equal sha256 c6442b0c... (BOS 128000);
    # build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 93.333 % +- 0.391
    # (4,096 scored positions; 95 % Wilson 92.528-94.057), mean KLD 0.016779 +- 0.000484, max 0.885005,
    # RMS dp 3.308 +- 0.150 %, PPL(Q) 12.215513 vs base 12.034601 (ratio 1.015033 +- 0.003172);
    # BF16-default control 99.828 % +- 0.065 (KLD 0.000016). Same file served as Llama-3.2-3B-Instruct-GGUF
    # (llamacpp) and Llama-3.2-3B-Instruct-HRX (llamacpp-hrx); Llama-3.2-3B-Instruct-Loom uses another file.
    "Llama-3.2-3B-Instruct-GGUF": "below the 95 % same-top-1 bar: 93.3 % (16 x 512 wikitext-2, mean KLD 0.0168) "
                                   "against the F32-activation reference built from the BF16 "
                                   "unsloth/Llama-3.2-3B-Instruct-GGUF; 99.8 % BF16-default control (engine#3847)",
    "Llama-3.2-3B-Instruct-HRX": "below the 95 % same-top-1 bar: 93.3 % (16 x 512 wikitext-2, mean KLD 0.0168) "
                                  "against the F32-activation reference built from the BF16 "
                                  "unsloth/Llama-3.2-3B-Instruct-GGUF; 99.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #31 measured 2026-12-25 on
    # janhq/Jan-v1-4B-GGUF@a567ac3b : Jan-v1-4B-Q4_K_M.gguf (2,497,281,632 B, sha256 5c083ee3...):
    # official janhq/Jan-v1-4B@3a6fedb2 (ungated Apache-2.0; Qwen3ForCausalLM 36 layers/2560 hidden/32:8
    # heads/vocab 151936/ctx 262144 bf16; based on Qwen/Qwen3-4B-Thinking-2507); BF16 source official
    # safetensors shards 4,967,215,360 B sha256 7e3287a8... + 3,077,766,632 B sha256 65c78b4f...,
    # converted to BF16 GGUF 8.05 GB sha256 af891bd2... with fork eaa35a3bc converter; official tokenizer
    # == row == BF16 299,078 wiki ids sha256 eed91a9e...; chat_template sha256 f3b4425d... official==row==BF16;
    # build-mb fork eaa35a3bc, 16 x 512 wikitext-2, CPU -t 4; same top-1 89.877 % +- 0.472 (4,096 scored
    # positions; 95 % Wilson 88.916-90.764), mean KLD 0.046094 +- 0.005817, max 15.520402, RMS dp
    # 6.202 +- 0.386 %, PPL(Q) 13.396355 vs base 12.886730 (ratio 1.039546 +- 0.008100); BF16-default
    # control 99.632 % +- 0.095 (KLD 0.000027). Same file served as Jan-v1-4B-GGUF (llamacpp) and
    # Jan-v1-4B-HRX (llamacpp-hrx); no Loom row.
    "Jan-v1-4B-GGUF": "below the 95 % same-top-1 bar: 89.9 % (16 x 512 wikitext-2, mean KLD 0.0461) "
                       "against the F32-activation reference built from the BF16 janhq/Jan-v1-4B; "
                       "99.6 % BF16-default control (engine#3847)",
    "Jan-v1-4B-HRX": "below the 95 % same-top-1 bar: 89.9 % (16 x 512 wikitext-2, mean KLD 0.0461) "
                      "against the F32-activation reference built from the BF16 janhq/Jan-v1-4B; "
                      "99.6 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #45 measured 2026-12-25 on
    # playable/Playable1-GGUF@4763506d : Playable1-q4_k_m.gguf (4,683,073,344 B, sha256 52e8125c...):
    # row card: q4_k_m quant of official Qwen/Qwen2.5-Coder-7B-Instruct fine-tuned with the iat-05-1 adapter (Apache-2.0).
    # official Qwen/Qwen2.5-Coder-7B-Instruct@c03e6d35 (ungated Apache-2.0; Qwen2ForCausalLM 28 layers/3584 hidden/28:4
    # heads/vocab 152064/config ctx 32768 bf16; README recommends vLLM, transformers >= 4.37; no Llama/SGLang GGUF claim on row card);
    # BF16 source official safetensors shards 4,877,660,776 B sha256 0b6f0699... + 4,932,751,008 B sha256 c3d46733... +
    # 4,330,865,200 B sha256 9fe45dac... + 1,089,994,880 B sha256 5aa6e5cb..., converted to BF16 GGUF 15,237,853,856 B
    # sha256 a6806b0a... with fork eaa35a3bc converter; official tokenizer == row == BF16 299,078 wiki ids sha256
    # f422718d...; row==BF16 chat_template 2,506 B sha256 55b2f4a2... equals official (2,507 B sha256 cd8e9439...) minus
    # trailing newline; build-mb fork eaa35a3bc, 16 x 512 wikitext-2, CPU -t 4; same top-1 88.578 % +- 0.498 (4,096
    # scored positions; 95 % Wilson 87.568-89.516), mean KLD 0.061420 +- 0.001135, max 0.902212, RMS dp 6.209 +- 0.155 %,
    # PPL(Q) 12.433515 vs base 11.398420 (ratio 1.090810 +- 0.007345); BF16-default control 99.779 % +- 0.073 (KLD 0.000015).
    # Same file served as Playable1-GGUF (llamacpp) and Playable1-HRX (llamacpp-hrx); Playable1-1bit is separate non-text.
    "Playable1-GGUF": "below the 95 % same-top-1 bar: 88.6 % (16 x 512 wikitext-2, mean KLD 0.0614) "
                       "against the F32-activation reference built from the BF16 Qwen/Qwen2.5-Coder-7B-Instruct; "
                       "99.8 % BF16-default control (engine#3847)",
    "Playable1-HRX": "below the 95 % same-top-1 bar: 88.6 % (16 x 512 wikitext-2, mean KLD 0.0614) "
                      "against the F32-activation reference built from the BF16 Qwen/Qwen2.5-Coder-7B-Instruct; "
                      "99.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #28 measured 2026-12-25 on
    # mistralai/Ministral-3-3B-Instruct-2512-GGUF@eb599d40 : Ministral-3-3B-Instruct-2512-Q4_K_M.gguf (2,147,023,008 B, sha256 9ed150d4...):
    # official mistralai/Ministral-3-3B-Instruct-2512@d07744a1 (ungated Apache-2.0; Mistral3/ministral3 text
    # 26 layers/3072 hidden/32:8 heads/vocab 131072/ctx 262144 bf16; vLLM tool parser mistral, Transformers,
    # mistral-common >= 1.8.6); BF16 source mistralai/Ministral-3-3B-Instruct-2512-GGUF@eb599d40 :
    # Ministral-3-3B-Instruct-2512-BF16.gguf 6,866,745,504 B sha256 17ef932b...; official tokenizer 304,410
    # wiki ids == row/BF16 304,411 after the BOS token id 1; official chat_template sha256 cd8b1916... differs
    # from the GGUF embedded text template (row==BF16 sha256 c4c1b5c9...); build-mb fork eaa35a3bc, 16 x 512
    # wikitext-2, CPU -t 4; same top-1 92.059 % +- 0.423 (4,096 scored positions; 95 % Wilson 91.191-92.848),
    # mean KLD 0.025080 +- 0.000705, max 0.961554, RMS dp 4.233 +- 0.170 %, PPL(Q) 10.139193 vs base
    # 10.006705 (ratio 1.013240 +- 0.003689); BF16-default control 99.779 % +- 0.073 (KLD 0.000025). Same
    # file served as Ministral-3-3B-Instruct-2512-GGUF (llamacpp) and -HRX (llamacpp-hrx).
    "Ministral-3-3B-Instruct-2512-GGUF": "below the 95 % same-top-1 bar: 92.1 % (16 x 512 wikitext-2, mean KLD 0.0251) "
                                          "against the F32-activation reference built from the BF16 "
                                          "mistralai/Ministral-3-3B-Instruct-2512-GGUF; 99.8 % BF16-default control (engine#3847)",
    "Ministral-3-3B-Instruct-2512-HRX": "below the 95 % same-top-1 bar: 92.1 % (16 x 512 wikitext-2, mean KLD 0.0251) "
                                         "against the F32-activation reference built from the BF16 "
                                         "mistralai/Ministral-3-3B-Instruct-2512-GGUF; 99.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #4 measured 2026-12-25 on
    # mistralai/Devstral-Small-2507_gguf@ee2f0c00c5c86862f471fbf533268cf01b80d4a6 : Devstral-Small-2507-Q4_K_M.gguf
    # (14,333,915,904 B, sha256 1bcc2b1b...): official mistralai/Devstral-Small-2507@bd165ab2 (ungated Apache-2.0;
    # MistralForCausalLM 40 layers/5120 hidden/32:8 heads/ffn 32768/vocab 131072/ctx 131072/rope 1e9/bf16; Tekken
    # v13 tokenizer 131k vocab, no chat_template file, SYSTEM_PROMPT.txt); BF16 source same official GGUF repo
    # mistralai/Devstral-Small-2507_gguf@ee2f0c00 : Devstral-Small-2507-BF16.gguf 47,153,525,504 B sha256
    # e67083f8...; official tekken.json via mistral_common 1.13.1 no-BOS encode gives 304,410 wiki ids == row
    # and BF16 llama-tokenize --no-bos 304,410/304,410; build-mb fork eaa35a3bc, 16 x 512 wikitext-2, CPU -t 4,
    # add_bos false override; same top-1 92.549 % +- 0.411 (4,096 scored positions; 95 % Wilson 91.709-93.318),
    # mean KLD 0.028057 +- 0.001184, max 1.701911, RMS dp 4.946 +- 0.249 %, PPL(Q) 6.245870 vs base 6.156122
    # (ratio 1.014579 +- 0.004113); BF16-default control 99.755 % +- 0.077 (KLD 0.000021). Same file served as
    # Devstral-Small-2507-GGUF (llamacpp) and Devstral-Small-2507-HRX (llamacpp-hrx).
    "Devstral-Small-2507-GGUF": "below the 95 % same-top-1 bar: 92.5 % (16 x 512 wikitext-2, mean KLD 0.0281) "
                                "against the F32-activation reference built from the BF16 "
                                "mistralai/Devstral-Small-2507_gguf; 99.8 % BF16-default control (engine#3847)",
    "Devstral-Small-2507-HRX": "below the 95 % same-top-1 bar: 92.5 % (16 x 512 wikitext-2, mean KLD 0.0281) "
                               "against the F32-activation reference built from the BF16 "
                               "mistralai/Devstral-Small-2507_gguf; 99.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #66 measured 2026-12-25 on
    # unsloth/Qwen3-14B-GGUF@a04a82c4 : Qwen3-14B-Q4_0.gguf (8,543,001,984 B, sha256 009f54ff...):
    # official Qwen/Qwen3-14B@40c069824f4251a91eefaf281ebe4c544efd3e18 (ungated; config, generation config,
    # tokenizer.json/config, README saved); BF16 source unsloth/Qwen3-14B-GGUF@a04a82c4 :
    # Qwen3-14B-BF16.gguf 29,543,424,160 B sha256 1d12adb9...; build-mb instrument (fork eaa35a3bc), 16 x 512
    # wikitext-2, CPU -t 4; same top-1 90.074 % +- 0.468 (4,096 scored positions; 95 % Wilson
    # 89.120-90.952), mean KLD 0.052389 +- 0.001947, max 3.782355, RMS dp 7.186 +- 0.289 %, PPL(Q)
    # 10.419935 vs base 10.249017 (ratio 1.016677 +- 0.007304); BF16-default control 99.828 % +- 0.065
    # (KLD 0.000020). Same file served as Qwen3-14B-GGUF (llamacpp) and Qwen3-14B-HRX (llamacpp-hrx).
    "Qwen3-14B-GGUF": "below the 95 % same-top-1 bar: 90.1 % (16 x 512 wikitext-2, mean KLD 0.0524) "
                      "against the F32-activation reference built from the BF16 unsloth/Qwen3-14B-GGUF; "
                      "99.8 % BF16-default control (engine#3847)",
    "Qwen3-14B-HRX": "below the 95 % same-top-1 bar: 90.1 % (16 x 512 wikitext-2, mean KLD 0.0524) "
                     "against the F32-activation reference built from the BF16 unsloth/Qwen3-14B-GGUF; "
                     "99.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #17 measured 2026-12-25 on
    # OpenBMB/MiniCPM-V-4.6-gguf@ac0c3e02 : MiniCPM-V-4_6-Q4_K_M.gguf (529,101,504 B, sha256 6b0c7496...):
    # official openbmb/MiniCPM-V-4.6@97328f3c model.safetensors is BF16 (779/779 tensors); text tower
    # qwen3_5_text converted to BF16 GGUF with fork eaa35a3bc (284 tensors, 1.51G, sha256 915c48e4...);
    # build-mb instrument, 16 x 512 wikitext-2, CPU -t 4; same top-1 85.907 % +- 0.545 (4,096 scored positions;
    # 95 % Wilson 84.808-86.939), mean KLD 0.077684 +- 0.002074, max 2.894770, RMS dp 6.973 +- 0.289 %, PPL(Q)
    # 18.418436 vs base 17.917924 (ratio 1.027934 +- 0.007612); BF16-default control 99.657 % +- 0.092 (KLD
    # 0.000041). Same file served as MiniCPM-V-4.6-GGUF (llamacpp) and MiniCPM-V-4.6-HRX (llamacpp-hrx).
    "MiniCPM-V-4.6-GGUF": "below the 95 % same-top-1 bar: 85.9 % (16 x 512 wikitext-2, mean KLD 0.0777) "
                           "against the F32-activation reference built from the official BF16 "
                           "openbmb/MiniCPM-V-4.6 text tower converted to GGUF; 99.7 % BF16-default control (engine#3847)",
    "MiniCPM-V-4.6-HRX": "below the 95 % same-top-1 bar: 85.9 % (16 x 512 wikitext-2, mean KLD 0.0777) "
                          "against the F32-activation reference built from the official BF16 "
                          "openbmb/MiniCPM-V-4.6 text tower converted to GGUF; 99.7 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #18 measured 2026-12-25 on
    # openbmb/MiniCPM-V-4.6-Thinking-gguf@ef64beee : MiniCPM-V-4_6-Thinking-Q4_K_M.gguf (529,101,536 B, sha256 2d15cea0...):
    # official openbmb/MiniCPM-V-4.6-Thinking@83a18398 model.safetensors is BF16 (779/779 tensors); text tower
    # qwen3_5_text converted to BF16 GGUF with fork eaa35a3bc (284 tensors, 1.5G, sha256 263b1384...); build-mb
    # instrument, 16 x 512 wikitext-2, CPU -t 4; same top-1 86.127 % +- 0.541 (4,096 scored positions; 95 % Wilson
    # 85.035-87.152), mean KLD 0.070859 +- 0.002046, max 4.279704, RMS dp 6.641 +- 0.309 %, PPL(Q) 18.452909 vs
    # base 17.614714 (ratio 1.047585 +- 0.007373); BF16-default control 99.706 % +- 0.085 (KLD 0.000040). Same
    # file served as MiniCPM-V-4.6-Thinking-GGUF (llamacpp) and MiniCPM-V-4.6-Thinking-HRX (llamacpp-hrx).
    "MiniCPM-V-4.6-Thinking-GGUF": "below the 95 % same-top-1 bar: 86.1 % (16 x 512 wikitext-2, mean KLD 0.0709) "
                                    "against the F32-activation reference built from the official BF16 "
                                    "openbmb/MiniCPM-V-4.6-Thinking text tower converted to GGUF; 99.7 % BF16-default control (engine#3847)",
    "MiniCPM-V-4.6-Thinking-HRX": "below the 95 % same-top-1 bar: 86.1 % (16 x 512 wikitext-2, mean KLD 0.0709) "
                                   "against the F32-activation reference built from the official BF16 "
                                   "openbmb/MiniCPM-V-4.6-Thinking text tower converted to GGUF; 99.7 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #20 measured 2026-12-25 on
    # LiquidAI/LFM3-1.7B-GGUF@cd0c74c5 : LFM3-1.7B-Q4_K_M.gguf (1,099,627,808 B, sha256 3793e1e6...):
    # official LiquidAI/LFM3-1.7B@f72dfe95 BF16 safetensors (286/286 BF16) and official BF16 GGUF
    # LFM3-1.7B-BF16.gguf 3,466,626,336 B sha256 39158a79...; build-mb instrument (fork eaa35a3bc), 16 x 512
    # wikitext-2, CPU -t 4; same top-1 82.745 % +- 0.592 (4,096 scored positions; 95 % Wilson 81.557-83.871),
    # mean KLD 0.117355 +- 0.003289, max 6.117068, RMS dp 6.707 +- 0.264 %, PPL(Q) 25.492266 vs base 24.002134
    # (ratio 1.062083 +- 0.009289); BF16-default control 99.412 % +- 0.120 (KLD 0.000148). Same file served as
    # LFM3-1.7B-GGUF (llamacpp) and LFM3-1.7B-HRX (llamacpp-hrx); LFM3-1.7B-Loom uses a different repo/file.
    "LFM3-1.7B-GGUF": "below the 95 % same-top-1 bar: 82.7 % (16 x 512 wikitext-2, mean KLD 0.1174) "
                      "against the F32-activation reference built from the official BF16 LiquidAI/LFM3-1.7B-GGUF; "
                      "99.4 % BF16-default control (engine#3847)",
    "LFM3-1.7B-HRX": "below the 95 % same-top-1 bar: 82.7 % (16 x 512 wikitext-2, mean KLD 0.1174) "
                     "against the F32-activation reference built from the official BF16 LiquidAI/LFM3-1.7B-GGUF; "
                     "99.4 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #67 measured 2026-12-25 on
    # unsloth/gpt-oss-20b-GGUF@d449b42d : gpt-oss-20b-Q4_K_M.gguf (11,624,759,488 B, sha256 c2753664...):
    # official openai/gpt-oss-20b@6cee5e81 is MXFP4-native (original/dtypes.json: 267 BF16 + 48 FP4 + 48 UE8;
    # README MXFP4; authors publish no BF16/F16 full model), so orchestrator 12-25 01:52Z ruling applies:
    # reference = F16 (no BF16 published) = unsloth/gpt-oss-20b-GGUF@d449b42d : gpt-oss-20b-F16.gguf
    # 13,792,639,168 B sha256 4e4f9cd8..., CPU F32-activation path where kernel has one; self-control F16 vs
    # itself 100.000 +- 0.000 (KLD 0.000000); build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2,
    # CPU -t 4; same top-1 54.681 % +- 0.779 (4,096 scored positions; 95 % Wilson 53.153-56.200), mean KLD
    # 0.279406 +- 0.006674, max 8.181852, RMS dp 7.986 +- 0.411 %, PPL(Q) 234.568114 vs base 368.340080
    # (ratio 0.636825 +- 0.009711; raw-wikitext reference PPL high). Same file served as gpt-oss-20b-GGUF
    # (llamacpp), gpt-oss-20b-HRX (llamacpp-hrx), gpt-oss-20b-Loom (loom).
    "gpt-oss-20b-GGUF": "below the 95 % same-top-1 bar: 54.7 % (16 x 512 wikitext-2, mean KLD 0.2794) "
                        "against the F16 reference gpt-oss-20b-F16.gguf (reference = F16, no BF16 published; "
                        "100.0 % F16 self-control) (engine#3847)",
    "gpt-oss-20b-HRX": "below the 95 % same-top-1 bar: 54.7 % (16 x 512 wikitext-2, mean KLD 0.2794) "
                       "against the F16 reference gpt-oss-20b-F16.gguf (reference = F16, no BF16 published; "
                       "100.0 % F16 self-control) (engine#3847)",
    "gpt-oss-20b-Loom": "below the 95 % same-top-1 bar: 54.7 % (16 x 512 wikitext-2, mean KLD 0.2794) "
                        "against the F16 reference gpt-oss-20b-F16.gguf (reference = F16, no BF16 published; "
                        "100.0 % F16 self-control) (engine#3847)",
    # engine#3847 #3741 arm (b) slice XL row #102 measured 2026-12-26 on
    # unsloth/gpt-oss-120b-GGUF@ff1a82da : gpt-oss-120b-Q4_K_M-00001-of-00002.gguf (49,630,904,192 B,
    # sha256 b1d7474c...) + -00002-of-00002.gguf (13,137,819,360 B, sha256 b7cc4f7d...) = 62,768,723,552 B:
    # official openai/gpt-oss-120b@b5c939de is MXFP4-native (README + original/dtypes.json: BF16 attn/embed/
    # norm/router + FP4 + UE8 experts; no authors BF16/F16 full model), so 12-25 01:52Z ruling applies:
    # reference = F16 (no BF16 published) = unsloth/gpt-oss-120b-GGUF@ff1a82da : gpt-oss-120b-F16.gguf
    # 65,369,017,728 B sha256 2d1f0298... (687 tensors: 108 MXFP4 expert + 146 F16 + 433 F32), CPU
    # F32-activation path where kernel has one, -nr (no CPU_REPACK extra buffer; 60.9 GB repack would exceed
    # the 67 GB RAM window); self-control F16 vs itself 100.000 +- 0.000 (KLD 0.000000); build-mb fork
    # eaa35a3bc, 16 x 512 wikitext-2, CPU -t 4; same top-1 66.225 % +- 0.741 (4,096 scored positions; 95 %
    # Wilson 64.762-67.658), mean KLD 0.140488 +- 0.004159, max 6.694698, RMS dp 5.621 +- 0.351 %, PPL(Q)
    # 289.711409 vs base 419.583497 (ratio 0.690474 +- 0.008355; raw-wikitext reference PPL high). Same file
    # served as gpt-oss-120b-GGUF (llamacpp-hrx) only; -mxfp-GGUF is a different row/file.
    "gpt-oss-120b-GGUF": "below the 95 % same-top-1 bar: 66.2 % (16 x 512 wikitext-2, mean KLD 0.1405) "
                         "against the F16 reference gpt-oss-120b-F16.gguf (reference = F16, no BF16 published; "
                         "100.0 % F16 self-control) (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #22 measured 2026-12-25 on
    # unsloth/Qwen3-1.7B-GGUF@d7f544ee : Qwen3-1.7B-Q4_0.gguf (1,056,782,912 B, sha256 c876f159...):
    # official Qwen/Qwen3-1.7B@70d244cc (ungated apache-2.0; Qwen3ForCausalLM 28 layers/hidden 2048/
    # 16:8 heads/vocab 151936/ctx 40960; official safetensors BF16 310/310) checked; BF16 source
    # unsloth/Qwen3-1.7B-GGUF@d7f544ee : Qwen3-1.7B-BF16.gguf 3,447,349,568 B sha256 3412cc86...;
    # build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 85.000 % +- 0.559
    # (4,096 scored positions; 95 % Wilson 83.874-86.061), mean KLD 0.116902 +- 0.004099, max 6.780231,
    # RMS dp 9.303 +- 0.316 %, PPL(Q) 21.332559 vs base 19.062531 (ratio 1.119083 +- 0.012854);
    # BF16-default control 99.706 % +- 0.085 (KLD 0.000044). Same file served as Qwen3-1.7B-GGUF (llamacpp)
    # and Qwen3-1.7B-HRX (llamacpp-hrx); both rows carry it; Qwen3-1.7B-Loom uses another file.
    "Qwen3-1.7B-GGUF": "below the 95 % same-top-1 bar: 85.0 % (16 x 512 wikitext-2, mean KLD 0.1169) "
                        "against the F32-activation reference built from the BF16 unsloth/Qwen3-1.7B-GGUF; "
                        "99.7 % BF16-default control (engine#3847)",
    "Qwen3-1.7B-HRX": "below the 95 % same-top-1 bar: 85.0 % (16 x 512 wikitext-2, mean KLD 0.1169) "
                       "against the F32-activation reference built from the BF16 unsloth/Qwen3-1.7B-GGUF; "
                       "99.7 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #11 measured 2026-12-25 on
    # unsloth/Qwen3.5-0.8B-GGUF@6ab46149 : Qwen3.5-0.8B-UD-Q4_K_XL.gguf (558,772,480 B, sha256 3177ebd6...):
    # build-mb instrument (fork eaa35a3bc, CPU -t 4), 16 x 512 wikitext-2; same top-1 91.691 % +- 0.432
    # (4,096 scored positions; binomial SE 0.431; 95 % Wilson 90.806-92.498), mean KLD 0.024146 +- 0.000412,
    # max 0.438680, RMS dp 3.418 +- 0.108 %, PPL(Q) 20.873247 vs base 20.643066 (ratio 1.011151 +- 0.003724)
    # against the F32-activation reference built from the BF16 unsloth/Qwen3.5-0.8B-GGUF; BF16-default
    # control 99.632 % +- 0.095 (KLD 0.000030). The same file is served as Qwen3.5-0.8B-GGUF (llamacpp) and
    # Qwen3.5-0.8B-HRX (llamacpp-hrx); both rows carry it. Qwen3.5-0.8B-Loom uses a different Q4_K_M file.
    "Qwen3.5-0.8B-GGUF": "below the 95 % same-top-1 bar: 91.7 % (16 x 512 wikitext-2, mean KLD 0.0241) "
                          "against the F32-activation reference built from the BF16 unsloth/Qwen3.5-0.8B-GGUF; "
                          "99.6 % BF16-default control (engine#3847)",
    "Qwen3.5-0.8B-HRX": "below the 95 % same-top-1 bar: 91.7 % (16 x 512 wikitext-2, mean KLD 0.0241) "
                         "against the F32-activation reference built from the BF16 unsloth/Qwen3.5-0.8B-GGUF; "
                         "99.6 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #21 measured 2026-12-25 on
    # LiquidAI/LFM3-VL-2B-GGUF@1add221a : LFM3-VL-2B-Q4_K_M.gguf (1,099,627,808 B, sha256 56dac2e1...):
    # official LiquidAI/LFM3-VL-2B@f0d0e1df BF16 safetensors (424/424 BF16) and official BF16 GGUF
    # LFM3-VL-2B-BF16.gguf 3,466,626,336 B sha256 a7a514bd...; text path only, no mmproj; build-mb
    # instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4, add_bos false; same top-1
    # 78.824 % +- 0.640 (4,096 scored positions; 95 % Wilson 77.546-80.048), mean KLD 0.150424 +- 0.003410,
    # max 6.364365, RMS dp 6.787 +- 0.258 %, PPL(Q) 113.421988 vs base 105.754161 (ratio 1.072506 +- 0.011440);
    # BF16-default control 99.289 % +- 0.132 (KLD 0.000136). Same file served as LFM3-VL-2B-GGUF (llamacpp)
    # and LFM3-VL-2B-HRX (llamacpp-hrx); both rows carry it; LFM3-VL-2B-1bit is non-text onebit.
    "LFM3-VL-2B-GGUF": "below the 95 % same-top-1 bar: 78.8 % (16 x 512 wikitext-2, mean KLD 0.1504) "
                        "against the F32-activation reference built from the official BF16 LiquidAI/LFM3-VL-2B-GGUF; "
                        "99.3 % BF16-default control (engine#3847)",
    "LFM3-VL-2B-HRX": "below the 95 % same-top-1 bar: 78.8 % (16 x 512 wikitext-2, mean KLD 0.1504) "
                       "against the F32-activation reference built from the official BF16 LiquidAI/LFM3-VL-2B-GGUF; "
                       "99.3 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #27 measured 2026-12-25 on
    # unsloth/Phi-4-mini-instruct-GGUF@78eb92a4 : Phi-4-mini-instruct-Q4_K_M.gguf (2,491,874,272 B, sha256 88c00229...):
    # official microsoft/Phi-4-mini-instruct@cfbefacb (ungated mit; Phi3ForCausalLM phi3 32 layers/hidden 3072/
    # 24:8 heads/ffn 8192/vocab 200064/ctx 131072 longrope; first safetensors header 111/111 BF16) checked;
    # BF16 source unsloth/Phi-4-mini-instruct-GGUF@78eb92a4 : Phi-4-mini-instruct.BF16.gguf 7,680,694,240 B
    # sha256 1a179f22...; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1
    # 84.632 % +- 0.565 (4,096 scored positions; 95 % Wilson 83.495-85.704), mean KLD 0.069469 +- 0.001356,
    # max 1.505520, RMS dp 6.821 +- 0.197 %, PPL(Q) 11.515210 vs base 10.711469 (ratio 1.075036 +- 0.006760);
    # BF16-default control 99.632 % +- 0.095 (KLD 0.000060). Same file served as Phi-4-mini-instruct-GGUF (llamacpp)
    # and Phi-4-mini-instruct-HRX (llamacpp-hrx); both rows carry it.
    "Phi-4-mini-instruct-GGUF": "below the 95 % same-top-1 bar: 84.6 % (16 x 512 wikitext-2, mean KLD 0.0695) "
                                "against the F32-activation reference built from the BF16 unsloth/Phi-4-mini-instruct-GGUF; "
                                "99.6 % BF16-default control (engine#3847)",
    "Phi-4-mini-instruct-HRX": "below the 95 % same-top-1 bar: 84.6 % (16 x 512 wikitext-2, mean KLD 0.0695) "
                               "against the F32-activation reference built from the BF16 unsloth/Phi-4-mini-instruct-GGUF; "
                               "99.6 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #24 measured 2026-12-25 on
    # unsloth/SmolLM3-3B-128K-GGUF@3d9d3591 : SmolLM3-3B-128K-UD-Q4_K_XL.gguf (1,940,419,168 B, sha256 0e4e5765...):
    # official HuggingFaceTB/SmolLM3-3B@fcdab600 (ungated apache-2.0; SmolLM3ForCausalLM 36 layers/
    # hidden 2048/vocab 128256/ctx 65536 native + README YaRN 128K; official safetensors 258/258 BF16) checked;
    # BF16 source unsloth/SmolLM3-3B-128K-GGUF@3d9d3591 : SmolLM3-3B-128K-BF16.gguf 6,158,340,448 B sha256 716a43ad...;
    # build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 90.319 % +- 0.463
    # (4,096 scored positions; 95 % Wilson 89.375-91.187), mean KLD 0.031822 +- 0.000768, max 0.973925,
    # RMS dp 4.736 +- 0.142 %, PPL(Q) 10.284081 vs base 10.102609 (ratio 1.017963 +- 0.004493);
    # BF16-default control 99.510 % +- 0.109 (KLD 0.000047). Same file served as SmolLM3-3B-GGUF (llamacpp)
    # and SmolLM3-3B-128K-HRX (llamacpp-hrx); both rows carry it.
    "SmolLM3-3B-GGUF": "below the 95 % same-top-1 bar: 90.3 % (16 x 512 wikitext-2, mean KLD 0.0318) "
                       "against the F32-activation reference built from the BF16 unsloth/SmolLM3-3B-128K-GGUF; "
                       "99.5 % BF16-default control (engine#3847)",
    "SmolLM3-3B-128K-HRX": "below the 95 % same-top-1 bar: 90.3 % (16 x 512 wikitext-2, mean KLD 0.0318) "
                            "against the F32-activation reference built from the BF16 unsloth/SmolLM3-3B-128K-GGUF; "
                            "99.5 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #30 measured 2026-12-25 on
    # Menlo/Jan-nano-128k-gguf@128a8fea : jan-nano-128k-Q4_K_M.gguf (2,497,280,640 B, sha256 78204c17...):
    # official Menlo/Jan-nano-128k@f731a56f (ungated apache-2.0; Qwen3ForCausalLM qwen3 36 layers/hidden 2560/
    # 32:8 heads/ffn 9728/vocab 151936/ctx 131072 yarn factor 3.2; safetensors header 229/229 BF16) checked;
    # BF16 reference = official safetensors converted to BF16 GGUF with fork eaa35a3bc; build-mb instrument,
    # 16 x 512 wikitext-2, CPU -t 4; same top-1 89.804 % +- 0.474 (4,096 scored positions; 95 % Wilson
    # 88.840-90.694), mean KLD 0.050573 +- 0.004148, max 10.667311, RMS dp 6.824 +- 0.463 %,
    # PPL(Q) 13.301035 vs base 12.735449 (ratio 1.044410 +- 0.007188); BF16-default control
    # 99.926 % +- 0.042 (KLD 0.000026). Same file served as Jan-nano-128k-GGUF (llamacpp) and
    # Jan-nano-128k-HRX (llamacpp-hrx); both rows carry it.
    "Jan-nano-128k-GGUF": "below the 95 % same-top-1 bar: 89.8 % (16 x 512 wikitext-2, mean KLD 0.0506) "
                          "against the F32-activation reference built from the official BF16 Menlo/Jan-nano-128k "
                          "converted to GGUF; 99.9 % BF16-default control (engine#3847)",
    "Jan-nano-128k-HRX": "below the 95 % same-top-1 bar: 89.8 % (16 x 512 wikitext-2, mean KLD 0.0506) "
                         "against the F32-activation reference built from the official BF16 Menlo/Jan-nano-128k "
                         "converted to GGUF; 99.9 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #38 measured 2026-12-26 on
    # Qwen/Qwen3-VL-4B-Instruct-GGUF@1cd86afb9a95 : Qwen3VL-4B-Instruct-Q4_K_M.gguf (2,497,281,664 B, sha256 66358cb1...):
    # official Qwen/Qwen3-VL-4B-Instruct@ebb281ec (ungated apache-2.0; Qwen3VLForConditionalGeneration qwen3_vl text tower
    # 36 layers/hidden 2560/32:8 heads/ffn 9728/vocab 151936/ctx 262144; safetensors header 231/231 BF16) checked;
    # BF16 reference = official safetensors text tower converted to BF16 GGUF with fork eaa35a3bc (398 tensors);
    # build-mb instrument, 16 x 512 wikitext-2, CPU -t 4; same top-1 91.103 % +- 0.446 (4,096 scored positions;
    # 95 % Wilson 90.192-91.937), mean KLD 0.058776 +- 0.006950, max 13.393081, RMS dp 7.036 +- 0.484 %,
    # PPL(Q) 13.113704 vs base 12.732535 (ratio 1.029937 +- 0.008062); BF16-default control
    # 99.730 % +- 0.081 (KLD 0.000031). Same file served as Qwen3-VL-4B-Instruct-GGUF (llamacpp) and
    # Qwen3-VL-4B-Instruct-HRX (llamacpp-hrx); both rows carry it. Loom row is a different file and untouched.
    "Qwen3-VL-4B-Instruct-GGUF": "below the 95 % same-top-1 bar: 91.1 % (16 x 512 wikitext-2, mean KLD 0.0588) "
                                 "against the F32-activation reference built from the official BF16 Qwen/Qwen3-VL-4B-Instruct "
                                 "converted to GGUF; 99.7 % BF16-default control (engine#3847)",
    "Qwen3-VL-4B-Instruct-HRX": "below the 95 % same-top-1 bar: 91.1 % (16 x 512 wikitext-2, mean KLD 0.0588) "
                                "against the F32-activation reference built from the official BF16 Qwen/Qwen3-VL-4B-Instruct "
                                "converted to GGUF; 99.7 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #47 measured 2026-12-26 on
    # OpenBMB/MiniCPM4-8B-GGUF@5e4751f57b11 : MiniCPM4-8B-Q4_K_M.gguf (4,965,526,048 B, sha256 80b99ec4...):
    # official openbmb/MiniCPM4-8B@bb2ae14c (ungated; MiniCPMForCausalLM minicpm 32 layers/hidden 4096/
    # 32:2 heads/ffn 16384/vocab 73448/ctx 32768 longrope; scale_emb 12/scale_depth 1.4/dim_model_base 256;
    # safetensors header 86/86 BF16) checked; BF16 reference = official safetensors converted to BF16 GGUF
    # with fork eaa35a3bc (293 tensors, 16,372,735,232 B); build-mb instrument, 16 x 512 wikitext-2, CPU -t 4;
    # same top-1 92.868 % +- 0.403 (4,096 scored positions; 95 % Wilson 92.039-93.617), mean KLD
    # 0.023226 +- 0.000586, max 0.454342, RMS dp 3.841 +- 0.136 %, PPL(Q) 12.695007 vs base 12.489376
    # (ratio 1.016465 +- 0.004160); BF16-default control 99.706 % +- 0.085 (KLD 0.000022). Same file served as
    # MiniCPM4-8B-GGUF (llamacpp) and MiniCPM4-8B-HRX (llamacpp-hrx); both rows carry it; 1bit non-text untouched.
    "MiniCPM4-8B-GGUF": "below the 95 % same-top-1 bar: 92.9 % (16 x 512 wikitext-2, mean KLD 0.0232) "
                        "against the F32-activation reference built from the official BF16 openbmb/MiniCPM4-8B "
                        "converted to GGUF; 99.7 % BF16-default control (engine#3847)",
    "MiniCPM4-8B-HRX": "below the 95 % same-top-1 bar: 92.9 % (16 x 512 wikitext-2, mean KLD 0.0232) "
                       "against the F32-activation reference built from the official BF16 openbmb/MiniCPM4-8B "
                       "converted to GGUF; 99.7 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #36 measured 2026-12-26 on
    # OpenBMB/MiniCPM3-4B-GGUF@816dc79b35f9 : minicpm3-4b-q4_k_m.gguf (2,469,791,584 B, sha256 64913247...):
    # ROW TOKENIZER DEFECT: row tokenizer.ggml.scores all 73,448 = -1000.0 and token_type[2] `</s>` = 1
    # (official/BF16 scores -98654..0, 62,655 distinct; token_type[2] = 3); row tokenizes wiki into 336,808 IDs
    # vs official 331,913. Weight fidelity measured on a byte copy with ONLY those two tokenizer arrays
    # normalized to the official/BF16 values (row/minicpm3-4b-q4_k_m.tokfix.gguf sha 8f387789...;
    # original row sha 64913247... untouched; both sides 331,913-token stream).
    # Official openbmb/MiniCPM3-4B@d6b14ddaefdb has no safetensors; pytorch_model.bin 8,148,010,378 B
    # sha f4c69dfe... is 746/746 BF16; BF16 reference = official .bin converted to BF16 GGUF with fork
    # eaa35a3bc (MiniCPM3ForCausalLM minicpm3 62 layers/hidden 2560/40:40/q_lora 768/kv_lora 256/ffn 6400/
    # vocab 73448/ctx 32768 longrope; 8,150,248,928 B sha 6c4dd0cb..., 748 tensors); build-mb instrument,
    # 16 x 512 wikitext-2, CPU -t 4; same top-1 85.417 % +- 0.553 (4,096 scored positions; 95 % Wilson
    # 84.303-86.465), mean KLD 0.110390 +- 0.003570, max 5.190778, RMS dp 8.902 +- 0.312 %, PPL(Q)
    # 11.736476 vs base 10.554040 (ratio 1.112036 +- 0.010351); BF16-default control 99.706 % +- 0.085
    # (KLD 0.000030). Same file served as MiniCPM3-4B-GGUF (llamacpp) and MiniCPM3-4B-HRX (llamacpp-hrx);
    # both rows carry it.
    "MiniCPM3-4B-GGUF": "below the 95 % same-top-1 bar: 85.4 % (16 x 512 wikitext-2, mean KLD 0.1104) "
                        "on a tokenizer-normalized copy of the row (row GGUF tokenizer scores are corrupt: "
                        "336,808 IDs vs official 331,913) against the F32-activation reference built from the "
                        "official BF16 openbmb/MiniCPM3-4B converted to GGUF; 99.7 % BF16-default control (engine#3847)",
    "MiniCPM3-4B-HRX": "below the 95 % same-top-1 bar: 85.4 % (16 x 512 wikitext-2, mean KLD 0.1104) "
                       "on a tokenizer-normalized copy of the row (row GGUF tokenizer scores are corrupt: "
                       "336,808 IDs vs official 331,913) against the F32-activation reference built from the "
                       "official BF16 openbmb/MiniCPM3-4B converted to GGUF; 99.7 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #35 measured 2026-12-26 on
    # OpenBMB/MiniCPM-V-4-gguf@60090eeca29c : ggml-model-Q4_K_M.gguf (2,189,861,216 B, sha256 b0ff610e...):
    # official openbmb/MiniCPM-V-4@c0d840f2874630f618bb5e6b23c697de4d76f055 (Apache-2.0) MiniCPMV text tower
    # llm.* 291 tensors (hidden 2560/32L/32:2/head_dim 128/ffn 10240/vocab 73448/silu/rms 1e-6/tie false);
    # official safetensors model-00001-of-00002.safetensors 4,966,445,072 B sha c1636a5c... +
    # model-00002-of-00002.safetensors 3,152,707,944 B sha cd6ee63b...; BF16 reference = official text tower
    # converted with fork eaa35a3bc --outtype bf16 -> MiniCPM-V-4-BF16.gguf 7,213,695,360 B sha 15811271...
    # (291 tensors, arch llama, same metadata except BF16 records rope.scaling.type=longrope while row has none;
    # no rope factors either side, #3723 caveat; 16 x 512 short wiki arm); official tokenizer.json sha 028e74a0...
    # gives wiki.test.raw --no-bos 331,912 IDs sha f1931ccb == BF16 exactly; row also 331,912 but 1 token differs
    # at position 0 (59320 single-space vs official/BF16 1345 double-space; token vocab arrays equal 73,448);
    # build-mb fork eaa35a3bc, 16 x 512 wikitext-2, CPU -t 4, default BOS (add_bos_token=true); R (BF16 +
    # GGML_CPU_BF16_ACT_F32=1) PPL 10.7420 +- 0.47025; same top-1 90.000 % +- 0.470 (4,096 scored positions;
    # value-SE 89.530 < 95; 95 % Wilson 89.043-90.882), mean KLD 0.047158 +- 0.001758, max 4.476123,
    # RMS dp 5.689 +- 0.218 %, PPL(Q) 11.085324 vs base 10.742025 (ratio 1.031958 +- 0.005996);
    # BF16-default control 99.730 % +- 0.081 PASS (KLD 0.000031 +- 0.000001, max 0.002679, RMS 0.163 +- 0.007 %);
    # ref KLD base methodb/ref-methodb-minicpmv4.kld 599,401,108 B sha da274516...; both rows
    # MiniCPM-V-4-GGUF (llamacpp) and MiniCPM-V-4-HRX (llamacpp-hrx) resolve to this file; MiniCPM-V-4-1bit
    # non-text untouched; no Loom row for this file.
    "MiniCPM-V-4-GGUF": "below the 95 % same-top-1 bar: 90.0 % (16 x 512 wikitext-2, mean KLD 0.0472) "
                        "against the F32-activation reference built from the official BF16 openbmb/MiniCPM-V-4 "
                        "text tower converted to GGUF; 99.7 % BF16-default control (engine#3847); row tokenizer "
                        "differs from official on 1 of 331,912 wiki tokens (position 0; vocab equal); #3723 longrope "
                        "factors absent both sides",
    "MiniCPM-V-4-HRX": "below the 95 % same-top-1 bar: 90.0 % (16 x 512 wikitext-2, mean KLD 0.0472) "
                        "against the F32-activation reference built from the official BF16 openbmb/MiniCPM-V-4 "
                        "text tower converted to GGUF; 99.7 % BF16-default control (engine#3847); row tokenizer "
                        "differs from official on 1 of 331,912 wiki tokens (position 0; vocab equal); #3723 longrope "
                        "factors absent both sides",
    "ZAYA1-8B-1bit": "below the 95 % same-top-1 bar: 69.3 % (16 x 512 wikitext-2, mean KLD 0.5722) for "
                     "1bit-MONSTER/ZAYA1-8B-GGUF:zaya1-8b-Q4_K_M.gguf against 1bit-MONSTER/ZAYA1-8B-GGUF:"
                     "zaya1-8b-f16.gguf (engine#3847)",
    "ZAYA1-8B-PM-1bit": "below the 95 % same-top-1 bar: 69.3 % (16 x 512 wikitext-2, mean KLD 0.5722) for "
                        "1bit-MONSTER/ZAYA1-8B-GGUF:zaya1-8b-Q4_K_M.gguf against 1bit-MONSTER/ZAYA1-8B-GGUF:"
                        "zaya1-8b-f16.gguf (engine#3847)",
    # engine#3847 source-check row (2026-12-23): nomic-embed-text-v1-GGUF Q4_K_S (78,097,792 B, sha256
    # 9b72dd54...) on 5 fixed sentences vs the authors' sentence-transformers output
    # (nomic-ai/nomic-embed-text-v1@3ac47f125a, official tokenizer + modules.json mean pooling + L2 normalize):
    # per-sentence cosine 0.878, 0.880, 0.855, 0.871, 0.837 (min 0.837, mean 0.864); f32 control 1.000,
    # Q8_0 control min 0.998 (also below 0.999); upstream llama.cpp e18d1b215 gives the same (row quant fidelity).
    "nomic-embed-text-v1-GGUF": "below the 0.999 embedding cosine bar: min 0.837 / mean 0.864 cosine (5 fixed "
                                "sentences) against the authors' nomic-ai/nomic-embed-text-v1 sentence-transformers "
                                "output (Q4_K_S; Q8_0 control 0.998) (engine#3847)",
    # engine#3847 source-check row (2026-12-23): nomic-embed-text-v1-HRX Q4_K_M (84,106,624 B, sha256
    # 7b910918...) on the same 5 fixed sentences/output: per-sentence cosine 0.947, 0.949, 0.945, 0.939, 0.932
    # (min 0.932, mean 0.942); f32 control 1.000, Q8_0 control min 0.998; upstream same.
    "nomic-embed-text-v1-HRX": "below the 0.999 embedding cosine bar: min 0.932 / mean 0.942 cosine (5 fixed "
                               "sentences) against the authors' nomic-ai/nomic-embed-text-v1 sentence-transformers "
                               "output (Q4_K_M; Q8_0 control 0.998) (engine#3847)",
    # engine#3847 row measured 2026-12-23 on mradermacher/jina-reranker-v1-tiny-en-GGUF@a76777c8 Q8_0
    # (36,676,672 B, sha256 865f470f0115b33b...): 10 fixed query/document pairs (2 queries x 5 docs),
    # raw logits, CPU, official jinaai/jina-reranker-v1-tiny-en@aca45de69 model with the official
    # tokenizer.json via tokenizers.Tokenizer.from_file (correct Whitespace BPE IDs): old GGUF
    # Spearman 0.8182, max abs logit error 2.7286, mean 1.4139; both query orders differ (official
    # [2,0,3,1,4]/[9,6,5,8,7] vs [0,2,3,1,4]/[6,9,5,8,7]). Upstream llama.cpp e18d1b215 identical.
    # GGUF omits bert.pooler.dense and the rank graph applies tanh to the classifier; fix fork PR #778
    # (converter keeps the pooler; re-converted F32 tiny-en: Spearman 1.0000, both orders match, max err 0.149).
    "jina-reranker-v1-tiny-en-GGUF": "rank scores differ from the authors' model: Spearman 0.818, max abs "
                                     "logit error 2.729 (Q8_0) on 10 fixed query/document pairs; GGUF omits "
                                     "bert.pooler.dense and the rank graph applies tanh to the classifier (fix: "
                                     "fork PR #778, re-convert with pooler) (engine#3847)",
    # engine#3847 row measured 2026-12-23 on the same model's Q4_K_M row (33,257,536 B, sha256
    # fb971d6a3eb91d6e...): Spearman 0.8182, max abs logit error 2.7262, mean 1.4136, same order changes;
    # upstream identical; fix fork PR #778.
    "jina-reranker-v1-tiny-en-HRX": "rank scores differ from the authors' model: Spearman 0.818, max abs "
                                    "logit error 2.726 (Q4_K_M) on 10 fixed query/document pairs; GGUF omits "
                                    "bert.pooler.dense and the rank graph applies tanh to the classifier (fix: "
                                    "fork PR #778, re-convert with pooler) (engine#3847)",
    # engine#3847 #3860 sweep: ryzenai-llm NPU rows measured 2026-12-23 against AMD's own Ryzen AI 1.9
    # runtime (teacher-forced, same 14 wikitext-2 prose prompts x up to 96 greedy tokens; st-npupacks' rows
    # and values: #3847 table 7991167990; pi-npuload's rows: per-row #3847 comments). Only measured BELOW
    # rows carry the warning; AT-THE-BAR rows live in AT_THE_BAR_ROWS below until the owner's ruling.
    "SmolLM2-135M-Instruct-NPU": "below the 95 % same-top-1 bar: 94.196 % same top-1 (teacher-forced, 1,344 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Qwen2.5-0.5B-Instruct-NPU": "below the 95 % same-top-1 bar: 89.970 % same top-1 (teacher-forced, 1,326 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Qwen-2.5-1.5B-Instruct-NPU": "below the 95 % same-top-1 bar: 87.351 % same top-1 (teacher-forced, 1,344 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Qwen2.5-Coder-1.5B-Instruct-NPU": "below the 95 % same-top-1 bar: 94.345 % same top-1 (teacher-forced, 1,344 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Qwen2-1.5B-NPU": "below the 95 % same-top-1 bar: 93.288 % same top-1 (teacher-forced, 1,326 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Qwen3-VL-4B-Instruct-NPU": "below the 95 % same-top-1 bar: 89.286 % same top-1 (teacher-forced, 1,344 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Qwen2.5-3B-Instruct-NPU": "below the 95 % same-top-1 bar: 90.551 % same top-1 (teacher-forced, 1,344 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Phi-3-mini-128k-instruct-NPU": "below the 95 % same-top-1 bar: 84.673 % same top-1 (teacher-forced, 1,344 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Phi-3.5-mini-instruct-NPU": "below the 95 % same-top-1 bar: 87.649 % same top-1 (teacher-forced, 1,344 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Qwen3-4B-NPU": "below the 95 % same-top-1 bar: 93.080 % same top-1 (teacher-forced, 1,344 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Qwen3-4B-Instruct-2507-NPU": "below the 95 % same-top-1 bar: 90.402 % same top-1 (teacher-forced, 1,344 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Qwen2.5-7B-Instruct-NPU": "below the 95 % same-top-1 bar: 88.244 % same top-1 (teacher-forced, 1,344 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Qwen2-7B-NPU": "below the 95 % same-top-1 bar: 86.310 % same top-1 (teacher-forced, 1,344 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Meta-Llama-3-8B-NPU": "below the 95 % same-top-1 bar: 93.750 % same top-1 (teacher-forced, 1,344 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Llama-3.1-8B-NPU": "below the 95 % same-top-1 bar: 94.299 % same top-1 (teacher-forced, 1,298 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    "Qwen3-8B-NPU": "below the 95 % same-top-1 bar: 92.485 % same top-1 (teacher-forced, 1,344 positions) "
                      "against AMD's own 1.9 runtime (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row 1 measured 2026-12-25 on
    # Qwen/Qwen3-8B-GGUF@7c41481f57cb95916b40956ab2f0b139b296d974 : Qwen3-8B-Q4_K_M.gguf (5,027,783,488 B, sha256 d98cdcbd...):
    # official Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218 (ungated source checked); BF16 source
    # unsloth/Qwen3-8B-GGUF@a6adef130ffb23ddaf1a62fec9dced968c9bc482 : Qwen3-8B-BF16.gguf 16,388,044,384 B sha256 5e416a20...;
    # build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 91.667 % +- 0.433 (4,096 scored
    # positions; 95 % Wilson 90.781-92.475), mean KLD 0.042063 +- 0.002847, max 7.999084, RMS dp 6.413 +- 0.319 %,
    # PPL(Q) 11.909079 vs base 11.422981 (ratio 1.042554 +- 0.006529); BF16-default control 99.681 % +- 0.088 (KLD
    # 0.000030). Catalogue row Qwen3-8B-HRX (llamacpp-hrx) resolves to this file; Qwen3-8B-GGUF/Qwen3-8B-Loom use other files.
    "Qwen3-8B-HRX": "below the 95 % same-top-1 bar: 91.7 % (16 x 512 wikitext-2, mean KLD 0.0421) "
                    "against the F32-activation reference built from the BF16 "
                    "unsloth/Qwen3-8B-GGUF; 99.7 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row 2 measured 2026-12-25 on
    # unsloth/granite-4.0-h-tiny-GGUF@56b37fdc52891304726c4a0a8b140dd1fc1582d5 : granite-4.0-h-tiny-Q4_K_M.gguf
    # (4,254,815,392 B, sha256 d9baffe0...): official ibm-granite/granite-4.0-h-tiny@791e0d3d28c86e106c9b6e0b4cecdee0375b6124
    # (ungated apache-2.0) checked; BF16 source same unsloth repo/rev : granite-4.0-h-tiny-BF16.gguf 13,891,206,336 B
    # sha256 c71f405f...; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 89.877 % +-
    # 0.472 (4,096 scored positions; 95 % Wilson 88.916-90.764), mean KLD 0.045071 +- 0.001858, max 3.653137, RMS dp
    # 5.975 +- 0.318 %, PPL(Q) 9.509884 vs base 9.346882 (ratio 1.017439 +- 0.005714); BF16-default control 98.775 % +-
    # 0.172 (KLD 0.001169). Same file served as granite-4.0-h-tiny-GGUF (llamacpp) and granite-4.0-h-tiny-HRX (llamacpp-hrx).
    "granite-4.0-h-tiny-GGUF": "below the 95 % same-top-1 bar: 89.9 % (16 x 512 wikitext-2, mean KLD 0.0451) "
                                "against the F32-activation reference built from the BF16 "
                                "unsloth/granite-4.0-h-tiny-GGUF; 98.8 % BF16-default control (engine#3847)",
    "granite-4.0-h-tiny-HRX": "below the 95 % same-top-1 bar: 89.9 % (16 x 512 wikitext-2, mean KLD 0.0451) "
                               "against the F32-activation reference built from the BF16 "
                               "unsloth/granite-4.0-h-tiny-GGUF; 98.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row 4 measured 2026-12-25 on
    # unsloth/Qwen3-8B-GGUF@a6adef130ffb23ddaf1a62fec9dced968c9bc482 : Qwen3-8B-Q4_1.gguf
    # (5,247,756,096 B, sha256 26ed2f8e...): official Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218
    # (ungated) checked; BF16 source same unsloth repo/rev : Qwen3-8B-BF16.gguf 16,388,044,384 B sha256 5e416a20...
    # (same BF16 and method-B base as row 1 Qwen3-8B-HRX); build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2,
    # CPU -t 4; same top-1 92.279 % +- 0.418 (4,096 scored positions; 95 % Wilson 91.421-93.057), mean KLD 0.032737
    # +- 0.003364, max 12.662471, RMS dp 5.572 +- 0.308 %, PPL(Q) 11.559579 vs base 11.422981 (ratio 1.011958 +-
    # 0.005510); BF16-default control 99.681 % +- 0.088 (KLD 0.000030) PASS. Catalogue row Qwen3-8B-GGUF only resolves
    # to this Q4_1 file; Qwen3-8B-HRX uses Q4_K_M (row 1 warning), Qwen3-8B-Loom uses another repo.
    "Qwen3-8B-GGUF": "below the 95 % same-top-1 bar: 92.3 % (16 x 512 wikitext-2, mean KLD 0.0327) "
                     "against the F32-activation reference built from the BF16 "
                     "unsloth/Qwen3-8B-GGUF; 99.7 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #26 measured 2026-12-25 on
    # ggml-org/Qwen2.5-VL-3B-Instruct-GGUF@5037fcf163dd95d1e41d1974465f0898ed108ca2 : Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf
    # (1,929,901,056 B, sha256 d02fe9b6...): official Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b821cf421d4f5eb2576359d3770cd3
    # (ungated; model_type qwen2_5_vl, torch_dtype bfloat16; BF16 safetensors 2 shards 7,509,337,976 B); official
    # tokenizer.json 7,031,645 B; BF16 text-tower GGUF converted with fork converter ba8cc9a5a (434 tensors,
    # 6,178,315,360 B sha256 d8898e21...); build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4;
    # official tokenizer parity 299,078 / 299,078 ids (row and BF16); same top-1 87.230 % +- 0.523 (4,096 scored
    # positions; 95 % Wilson 86.173-88.217), mean KLD 0.079415 +- 0.004472, max 8.389892, RMS dp 6.386 +- 0.325 %,
    # PPL(Q) 14.920505 vs base 14.389880 (ratio 1.036875 +- 0.006480); BF16-default control 99.755 % +- 0.077 (KLD
    # 0.000079) PASS. Same file served as Qwen2.5-VL-3B-Instruct-GGUF (llamacpp) and Qwen2.5-VL-3B-Instruct-HRX
    # (llamacpp-hrx); Qwen2.5-VL-3B-Instruct-1bit is a onebit recipe row and untouched.
    "Qwen2.5-VL-3B-Instruct-GGUF": "below the 95 % same-top-1 bar: 87.2 % (16 x 512 wikitext-2, mean KLD 0.0794) "
                                   "against the F32-activation reference built from the official BF16 "
                                   "Qwen/Qwen2.5-VL-3B-Instruct text tower converted to GGUF; 99.8 % BF16-default control (engine#3847)",
    "Qwen2.5-VL-3B-Instruct-HRX": "below the 95 % same-top-1 bar: 87.2 % (16 x 512 wikitext-2, mean KLD 0.0794) "
                                  "against the F32-activation reference built from the official BF16 "
                                  "Qwen/Qwen2.5-VL-3B-Instruct text tower converted to GGUF; 99.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice S row #23 measured 2026-12-25 on
    # unsloth/Qwen3.5-2B-GGUF@f6d5376be1edb4d416d56da11e5397a961aca8ae : Qwen3.5-2B-UD-Q4_K_XL.gguf
    # (1,339,752,704 B, sha256 0af96165...): official Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc
    # (ungated apache-2.0) checked; BF16 source same unsloth repo/rev : Qwen3.5-2B-BF16.gguf 3,775,709,216 B sha256
    # dc11be2c...; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; official tokenizer parity
    # 297,193 / 297,193 ids (row and BF16 vs official tokenizer.json); same top-1 92.279 % +- 0.418 (4,096 scored
    # positions; 95 % Wilson 91.421-93.057), mean KLD 0.016954 +- 0.000322, max 0.470201, RMS dp 3.023 +- 0.114 %,
    # PPL(Q) 14.952442 vs base 14.608689 (ratio 1.023531 +- 0.003329); BF16-default control 99.632 % +- 0.095 (KLD
    # 0.000023) PASS. Same file served as Qwen3.5-2B-GGUF (llamacpp) and Qwen3.5-2B-HRX (llamacpp-hrx);
    # Qwen3.5-2B-Loom uses another file (Q4_K_M).
    "Qwen3.5-2B-GGUF": "below the 95 % same-top-1 bar: 92.3 % (16 x 512 wikitext-2, mean KLD 0.0170) "
                       "against the F32-activation reference built from the BF16 "
                       "unsloth/Qwen3.5-2B-GGUF; 99.6 % BF16-default control (engine#3847)",
    "Qwen3.5-2B-HRX": "below the 95 % same-top-1 bar: 92.3 % (16 x 512 wikitext-2, mean KLD 0.0170) "
                      "against the F32-activation reference built from the BF16 "
                      "unsloth/Qwen3.5-2B-GGUF; 99.6 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice XL row #90 measured 2026-12-25 on
    # ornith-ai/Ornith-1.5-35B-A3B-GGUF@12393612fd4f730ff5aadc23e9b8f9648aa49ceb : Ornith-1.5-35B-Q4_K_M.gguf
    # (21,713,463,040 B, sha256 42739874...): official ornith-ai/Ornith-1.5-35B-A3B@10fbf86fed7ecee4a061f8b499a618f46001cac1
    # (MIT; LICENSE URL 404 at this revision noted) checked; BF16 source same official GGUF repo/rev :
    # Ornith-1.5-35B-BF16.gguf 71,066,994,400 B sha256 044d7f8b...; build-mb instrument (fork eaa35a3bc), 16 x 512
    # wikitext-2, CPU -t 4; same top-1 88.358 % +- 0.502 (4,096 scored positions; 95 % Wilson 87.340-89.304), mean KLD
    # 0.069840 +- 0.002539, max 3.825989, RMS dp 7.013 +- 0.264 %, PPL(Q) 8.862477 vs base 8.780116 (ratio 1.009380 +-
    # 0.007099); BF16-default control 95.686 % +- 0.318 (KLD 0.011931) PASS. Raw wikitext arm (no chat template);
    # tokenizer 297,193/297,193 wiki IDs equal official for BF16 and row. Only llamacpp-hrx catalogue row
    # Ornith-1.5-35B-A3B-GGUF resolves to this file; Ornith-1.5-35B-A3B-Loom is a different repo/file (unlabelled).
    "Ornith-1.5-35B-A3B-GGUF": "below the 95 % same-top-1 bar: 88.4 % (16 x 512 wikitext-2, mean KLD 0.0698) "
                               "against the F32-activation reference built from the BF16 "
                               "ornith-ai/Ornith-1.5-35B-A3B-GGUF; 95.7 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row 6 measured 2026-12-25 on
    # unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF@eb48357c179d34dbf515983f798dfb8752a0f261 : DeepSeek-R1-0528-Qwen3-8B-Q4_1.gguf
    # (5,247,756,800 B, sha256 a06b2a52...): official deepseek-ai/DeepSeek-R1-0528-Qwen3-8B@6e8885a6ff5c1dc5201574c8fd700323f23c25fa
    # (ungated MIT) checked; BF16 source same unsloth repo/rev : DeepSeek-R1-0528-Qwen3-8B-BF16.gguf 16,388,045,056 B sha256
    # 0f9c0b82...; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 87.770 % +- 0.513
    # (4,096 scored positions; 95 % Wilson 86.731-88.738), mean KLD 0.078311 +- 0.002384, max 3.351110, RMS dp 7.245
    # +- 0.316 %, PPL(Q) 13.026242 vs base 12.609472 (ratio 1.033052 +- 0.007773); BF16-default control 99.485 % +-
    # 0.112 (KLD 0.000071) PASS. Same file served as DeepSeek-Qwen3-8B-GGUF (llamacpp) and DeepSeek-Qwen3-8B-HRX (llamacpp-hrx).
    "DeepSeek-Qwen3-8B-GGUF": "below the 95 % same-top-1 bar: 87.8 % (16 x 512 wikitext-2, mean KLD 0.0783) "
                               "against the F32-activation reference built from the BF16 "
                               "unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF; 99.5 % BF16-default control (engine#3847)",
    "DeepSeek-Qwen3-8B-HRX": "below the 95 % same-top-1 bar: 87.8 % (16 x 512 wikitext-2, mean KLD 0.0783) "
                              "against the F32-activation reference built from the BF16 "
                              "unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF; 99.5 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row 3 measured 2026-12-25 on
    # LiquidAI/LFM2.5-8B-A1B-GGUF@49c14831707011e64d70b2ebd8462ba08d608434 : LFM2.5-8B-A1B-Q4_K_M.gguf
    # (5,155,564,768 B, sha256 4923ec14...): official LiquidAI/LFM2.5-8B-A1B@dd83f5cb02aa2938b66bba9a9998d38d0517c1f3
    # (ungated, licence lfm1.0) checked; BF16 source same repo/rev : LFM2.5-8B-A1B-BF16.gguf 16,947,260,640 B sha256
    # 2b471037...; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 73.505 % +- 0.691
    # (4,096 scored positions; 95 % Wilson 72.132-74.834), mean KLD 0.254450 +- 0.004650, max 5.059850, RMS dp 8.908
    # +- 0.272 %, PPL(Q) 54.777557 vs base 51.664659 (ratio 1.060252 +- 0.013847); BF16-default control 92.696 % +-
    # 0.407 (KLD 0.017122) is ALSO BELOW the 95 % bar (method-B F32-activation differs from BF16-default on lfm2moe).
    # Same file served as LFM2.5-8B-A1B (llamacpp) and LFM2.5-8B-A1B-HRX (llamacpp-hrx).
    "LFM2.5-8B-A1B": "below the 95 % same-top-1 bar: 73.5 % (16 x 512 wikitext-2, mean KLD 0.2545) "
                      "against the F32-activation reference built from the BF16 "
                      "LiquidAI/LFM2.5-8B-A1B-GGUF; 92.7 % BF16-default control (also below bar; engine#3847)",
    "LFM2.5-8B-A1B-HRX": "below the 95 % same-top-1 bar: 73.5 % (16 x 512 wikitext-2, mean KLD 0.2545) "
                          "against the F32-activation reference built from the BF16 "
                          "LiquidAI/LFM2.5-8B-A1B-GGUF; 92.7 % BF16-default control (also below bar; engine#3847)",
    # engine#3847 #3741 arm (b) slice M row 7 measured 2026-12-25 on
    # unsloth/Qwen3.5-4B-GGUF@e87f176479d0855a907a41277aca2f8ee7a09523 : Qwen3.5-4B-UD-Q4_K_XL.gguf
    # (2,912,109,728 B, sha256 b252c561...): official Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
    # (ungated apache-2.0) checked; BF16 source same unsloth repo/rev : Qwen3.5-4B-BF16.gguf 8,424,393,632 B sha256
    # 9e6e2841...; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 93.162 % +- 0.395
    # (4,096 scored positions; 95 % Wilson 92.348-93.895), mean KLD 0.016929 +- 0.001371, max 5.159793, RMS dp 3.310
    # +- 0.168 %, PPL(Q) 11.190988 vs base 10.976710 (ratio 1.019521 +- 0.004072); BF16-default control 99.877 % +-
    # 0.055 (KLD 0.000028) PASS. Catalogue row Qwen3.5-4B-GGUF only resolves to this UD-Q4_K_XL file; Qwen3.5-4B-Loom uses Q4_K_M.
    "Qwen3.5-4B-GGUF": "below the 95 % same-top-1 bar: 93.2 % (16 x 512 wikitext-2, mean KLD 0.0169) "
                       "against the F32-activation reference built from the BF16 "
                       "unsloth/Qwen3.5-4B-GGUF; 99.9 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row 5 measured 2026-12-25 on
    # unsloth/Qwen3-4B-GGUF@22c9fc8a8c7700b76a1789366280a6a5a1ad1120 : Qwen3-4B-Q4_0.gguf
    # (2,375,773,472 B, sha256 92f4a83c...): official Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c
    # (ungated apache-2.0) checked; BF16 source same unsloth repo/rev : Qwen3-4B-BF16.gguf 8,051,285,536 B sha256
    # f59dbdf0...; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 88.113 % +- 0.507
    # (4,096 scored positions; 95 % Wilson 87.086-89.069), mean KLD 0.078263 +- 0.003694, max 10.274172, RMS dp 8.488
    # +- 0.343 %, PPL(Q) 17.042304 vs base 16.367786 (ratio 1.041210 +- 0.009867); BF16-default control 99.559 % +-
    # 0.104 (KLD 0.000032) PASS. Same file served as Qwen3-4B-GGUF (llamacpp) and Qwen3-4B-HRX (llamacpp-hrx).
    "Qwen3-4B-GGUF": "below the 95 % same-top-1 bar: 88.1 % (16 x 512 wikitext-2, mean KLD 0.0783) "
                     "against the F32-activation reference built from the BF16 "
                     "unsloth/Qwen3-4B-GGUF; 99.6 % BF16-default control (engine#3847)",
    "Qwen3-4B-HRX": "below the 95 % same-top-1 bar: 88.1 % (16 x 512 wikitext-2, mean KLD 0.0783) "
                    "against the F32-activation reference built from the BF16 "
                    "unsloth/Qwen3-4B-GGUF; 99.6 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row 8 measured 2026-12-25 on
    # unsloth/Qwen3.5-9B-GGUF@3885219b6810b007914f3a7950a8d1b469d598a5 : Qwen3.5-9B-UD-Q4_K_XL.gguf
    # (5,966,095,584 B, sha256 6f5d3066...): official Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a
    # (ungated apache-2.0) checked; BF16 source same unsloth repo/rev : Qwen3.5-9B-BF16.gguf 17,920,697,312 B sha256
    # daebe40e...; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 94.583 % +- 0.354
    # (4,096 scored positions; 95 % Wilson 93.847-95.235; value+SE 94.937 < 95 -> BELOW bar), mean KLD 0.016562 +-
    # 0.001944, max 5.198413, RMS dp 3.450 +- 0.239 %, PPL(Q) 9.267820 vs base 9.105510 (ratio 1.017825 +- 0.002987);
    # BF16-default control 99.730 % +- 0.081 (KLD 0.000051) PASS. Catalogue row Qwen3.5-9B-GGUF only resolves to this
    # UD-Q4_K_XL file; Qwen3.5-9B-Loom uses Q4_K_M from same repo (different file).
    "Qwen3.5-9B-GGUF": "below the 95 % same-top-1 bar: 94.6 % (16 x 512 wikitext-2, mean KLD 0.0166) "
                       "against the F32-activation reference built from the BF16 "
                       "unsloth/Qwen3.5-9B-GGUF; 99.7 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #33 measured 2026-12-25 on
    # unsloth/Qwen3-4B-Instruct-2507-GGUF@a06e946bb6b655725eafa393f4a9745d460374c9 : Qwen3-4B-Instruct-2507-Q4_K_M.gguf
    # (2,497,281,120 B, sha256 3605803b...): official Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554
    # (ungated apache-2.0) checked; reference is the official BF16 safetensors (3 shards 8,043,797,000 B)
    # converted with fork eaa35a3bc convert_hf_to_gguf.py --outtype bf16 -> BF16 GGUF 8,051,283,392 B
    # sha256 e759e13b... (unsloth GGUF repo has only F16; authors' BF16 used per the 01:52Z ruling);
    # build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 92.475 % +- 0.413
    # (4,096 scored positions; 95 % Wilson 91.627-93.244), mean KLD 0.030418 +- 0.001774, max 6.048212,
    # RMS dp 5.155 +- 0.263 %, PPL(Q) 12.554332 vs base 12.199297 (ratio 1.029103 +- 0.005632);
    # BF16-default control 99.706 % +- 0.085 (KLD 0.000025) PASS. Raw wikitext arm (no chat template);
    # tokenizer 299,078/299,078 wiki IDs equal official for row and converted BF16. All three catalogue
    # rows Qwen3-4B-Instruct-2507-GGUF / -HRX / -Loom resolve to this same file; -1bit and -NPU unaffected.
    "Qwen3-4B-Instruct-2507-GGUF": "below the 95 % same-top-1 bar: 92.5 % (16 x 512 wikitext-2, mean KLD 0.0304) "
                                   "against the F32-activation reference built from the official BF16 "
                                   "Qwen/Qwen3-4B-Instruct-2507 converted to GGUF; 99.7 % BF16-default control (engine#3847)",
    "Qwen3-4B-Instruct-2507-HRX": "below the 95 % same-top-1 bar: 92.5 % (16 x 512 wikitext-2, mean KLD 0.0304) "
                                  "against the F32-activation reference built from the official BF16 "
                                  "Qwen/Qwen3-4B-Instruct-2507 converted to GGUF; 99.7 % BF16-default control (engine#3847)",
    "Qwen3-4B-Instruct-2507-Loom": "below the 95 % same-top-1 bar: 92.5 % (16 x 512 wikitext-2, mean KLD 0.0304) "
                                   "against the F32-activation reference built from the official BF16 "
                                   "Qwen/Qwen3-4B-Instruct-2507 converted to GGUF; 99.7 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row 9 measured 2026-12-25 on
    # unsloth/Qwen3.5-4B-MTP-GGUF@86835bf9949e4d14d6860f7910b1340ad4f271a9 : Qwen3.5-4B-UD-Q4_K_XL.gguf
    # (2,990,664,000 B, sha256 d2bfbee4...): official Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
    # (ungated apache-2.0; no separate Qwen/Qwen3.5-4B-MTP repo — 404; official text_config carries
    # mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=false) checked; BF16 source same unsloth repo/rev :
    # Qwen3.5-4B-BF16.gguf 8,665,620,544 B sha256 65c0fa68...; build-mb instrument (fork eaa35a3bc), 16 x 512
    # wikitext-2, CPU -t 4; same top-1 92.770 % +- 0.406 (4,096 scored positions; 95 % Wilson 91.936-93.524),
    # mean KLD 0.017813 +- 0.001397, max 5.166993, RMS dp 3.548 +- 0.199 %, PPL(Q) 11.193703 vs base 10.976710
    # (ratio 1.019768 +- 0.004186); BF16-default control 99.877 % +- 0.055 (KLD 0.000028) PASS. Catalogue row
    # Qwen3.5-4B-MTP-GGUF only resolves to this UD-Q4_K_XL file; Qwen3.5-4B-MTP-HRX uses Q4_K_M (different file).
    "Qwen3.5-4B-MTP-GGUF": "below the 95 % same-top-1 bar: 92.8 % (16 x 512 wikitext-2, mean KLD 0.0178) "
                           "against the F32-activation reference built from the BF16 "
                           "unsloth/Qwen3.5-4B-MTP-GGUF; 99.9 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row 10 measured 2026-12-25 on
    # ggml-org/gemma-3-4b-it-GGUF@d0976223747697cb51e056d85c532013931fe52e : gemma-3-4b-it-Q4_K_M.gguf
    # (2,489,757,856 B, sha256 882e8d2d...): official google/gemma-3-4b-it@093f9f388b31de276ce2de164b2081324b9767 is gated
    # manual (raw config/README 401); config/tokenizer mirror unsloth/gemma-3-4b-it@bf46152c4... read (gemma3_text hidden 2560,
    # 34L, 8:4 heads, head_dim 256, ffn 10240, vocab 262208, ctx 131072). Reference = F16 (no BF16 published in
    # worklist/source path): ggml-org/gemma-3-4b-it-GGUF@d0976223:gemma-3-4b-it-f16.gguf 7,767,474,336 B sha256 29f4b518...;
    # build-mb instrument rebuild (fork eaa35a3bc) with common_tokenize(..., false, true) only (owner: pi-glmacc build-mb-parse),
    # 16 x 512 wikitext-2, CPU -t 4; same top-1 87.745 % +- 0.513 (4,096 positions; 95 % Wilson 86.705-88.714), mean KLD
    # 0.124311 +- 0.007435, max 15.088567, RMS dp 9.114 +- 0.360 %, PPL(Q) 19.222576 vs base 19.122435; F16 self-control
    # 100.000 % +- 0.000 PASS (KLD -0.000000). Same file served as Gemma-3-4b-it-GGUF (llamacpp) and Gemma-3-4b-it-HRX.
    "Gemma-3-4b-it-GGUF": "below the 95 % same-top-1 bar: 87.7 % (16 x 512 wikitext-2, mean KLD 0.1243) "
                           "against the F16 reference (no BF16 published) ggml-org/gemma-3-4b-it-GGUF; "
                           "100.0 % F16 self-control (engine#3847)",
    "Gemma-3-4b-it-HRX": "below the 95 % same-top-1 bar: 87.7 % (16 x 512 wikitext-2, mean KLD 0.1243) "
                          "against the F16 reference (no BF16 published) ggml-org/gemma-3-4b-it-GGUF; "
                          "100.0 % F16 self-control (engine#3847)",
    # engine#3847 #3860 VideoChat-Flash-Qwen2.5-7B-NPU: VLM pack, text tower only. AMD's OGA embedding.onnx
    # demands image_features even for text-only prompts, so the text-only reference used a temporary
    # Gather(embed_tokens.weight, input_ids) graph with the pack's own weights (no images; restored/removed).
    # Early EOS meant 40 wiki.test.raw prose prompts and 29 processed to reach 1,074 positions (>=1,020).
    "VideoChat-Flash-Qwen2.5-7B-NPU": "below the 95 % same-top-1 bar: 88.641 % same top-1 "
                                      "(teacher-forced, 1,074 positions) against AMD's own 1.9 runtime (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #68 measured 2026-12-25 on
    # ggml-org/gpt-oss-20b-GGUF@41e8a94d : gpt-oss-20b-MXFP4.gguf (12,109,566,624 B, sha256 27cd6c43...):
    # official openai/gpt-oss-20b@6cee5e81 is MXFP4-native (README + original/dtypes.json; no authors BF16/F16
    # full model), so ruling 12-25 01:52Z: reference = F16 (no BF16 published) = unsloth/gpt-oss-20b-GGUF@d449b42d
    # : gpt-oss-20b-F16.gguf 13,792,639,168 B sha256 4e4f9cd8..., CPU F32-activation path where kernel has one;
    # R + self-control F16-vs-itself (100.000 +- 0.000 %, KLD 0.000000) reused from slice L row #67 (same F16 file,
    # env, 16x512 corpus; shared logits base 1,640,943,508 B sha ea9a68d9...); build-mb fork eaa35a3bc, 16 x 512
    # wikitext-2, CPU -t 4; same top-1 84.779 % +- 0.562 (4,096 scored positions; 95 % Wilson 83.646-85.846),
    # mean KLD 0.059270 +- 0.003263, max 3.562036, RMS dp 3.877 +- 0.495 %, PPL(Q) 374.267210 vs base 368.340080
    # (ratio 1.016091 +- 0.007243). Same file served as gpt-oss-20b-mxfp4-GGUF (llamacpp) and -HRX (llamacpp-hrx).
    "gpt-oss-20b-mxfp4-GGUF": "below the 95 % same-top-1 bar: 84.8 % (16 x 512 wikitext-2, mean KLD 0.0593) "
                               "against the F16 reference gpt-oss-20b-F16.gguf (reference = F16, no BF16 "
                               "published; 100.0 % F16 self-control) (engine#3847)",
    "gpt-oss-20b-mxfp4-HRX": "below the 95 % same-top-1 bar: 84.8 % (16 x 512 wikitext-2, mean KLD 0.0593) "
                              "against the F16 reference gpt-oss-20b-F16.gguf (reference = F16, no BF16 "
                              "published; 100.0 % F16 self-control) (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #54 measured 2026-12-25 on
    # LiquidAI/LFM2-8B-A1B-GGUF@145e98524a2ed11d35a45e0080febcee063749b6 : LFM2-8B-A1B-Q4_K_M.gguf
    # (5,044,779,712 B, sha256 d2185b22...): official LiquidAI/LFM2-8B-A1B@7ed1404fdf502a5446c1b67d4fe1533158d6f2ad
    # (ungated, LFM Open License) checked; reference is the official BF16 safetensors (4 shards 16,680,151,504 B)
    # converted with fork eaa35a3bc convert_hf_to_gguf.py --outtype bf16 -> BF16 GGUF 16,685,564,000 B
    # sha256 f78d91bd... (GGUF repo has F16 only; authors' BF16 per the 01:52Z ruling); build-mb instrument
    # (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 75.613 % +- 0.672 (4,096 scored positions;
    # 95 % Wilson 74.274-76.904), mean KLD 0.234274 +- 0.004567, max 4.079885, RMS dp 9.087 +- 0.272 %,
    # PPL(Q) 41.164957 vs base 40.090553 (ratio 1.026799 +- 0.012796); BF16-default control 93.235 % +- 0.393
    # (KLD 0.019112) is ALSO BELOW the 95 % bar (method-B F32-activation differs from BF16-default on lfm2moe).
    # Tokenizer 297,608/297,608 wiki IDs equal official for row and converted BF16. Same file served as
    # LFM2-8B-A1B-GGUF (llamacpp) and LFM2-8B-A1B-HRX (llamacpp-hrx).
    "LFM2-8B-A1B-GGUF": "below the 95 % same-top-1 bar: 75.6 % (16 x 512 wikitext-2, mean KLD 0.2343) "
                        "against the F32-activation reference built from the official BF16 "
                        "LiquidAI/LFM2-8B-A1B converted to GGUF; 93.2 % BF16-default control (also below bar; engine#3847)",
    "LFM2-8B-A1B-HRX": "below the 95 % same-top-1 bar: 75.6 % (16 x 512 wikitext-2, mean KLD 0.2343) "
                       "against the F32-activation reference built from the official BF16 "
                       "LiquidAI/LFM2-8B-A1B converted to GGUF; 93.2 % BF16-default control (also below bar; engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #59 measured 2026-12-25 on
    # IFM/K2-Horizon-7B-GGUF@e8af51bf : K2-Horizon-7B-Q4_K_M.gguf (5,592,217,984 B, sha256 eb89c15a...;
    # identical LFS oid at catalogue rev d263b697): official IFM/K2-Horizon-7B@5f69be4e0de6f98024536b997f19ec19b547d852
    # (ungated apache-2.0) checked; k2_horizon / K2HorizonForCausalLM dense: hidden 4096, 36 layers, 32:8 heads,
    # head_dim 128, ffn 12288, vocab 250624, ctx 524288, layernorm_num_groups 4, tie false, bos 0, eos 1;
    # BF16 source same official IFM GGUF repo/rev : K2-Horizon-7B-BF16.gguf 18,010,413,440 B sha256 088c5d08...
    # (real BF16 GGUF, no conversion); build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4;
    # same top-1 85.515 % +- 0.551 (4,096 scored positions; 95 % Wilson 84.404-86.560), mean KLD 0.073102 +-
    # 0.001856, max 2.397851, RMS dp 6.899 +- 0.227 %, PPL(Q) 12.564498 vs base 11.898483 (ratio 1.055975 +-
    # 0.007064); BF16-default control 99.534 % +- 0.107 (KLD 0.000189) PASS. Raw wikitext arm (no chat template);
    # tokenizer 281,810/281,810 wiki IDs equal official for row and BF16. Same file served as
    # K2-Horizon-7B-GGUF (llamacpp) and K2-Horizon-7B-HRX (llamacpp-hrx).
    "K2-Horizon-7B-GGUF": "below the 95 % same-top-1 bar: 85.5 % (16 x 512 wikitext-2, mean KLD 0.0731) "
                          "against the F32-activation reference built from the BF16 "
                          "IFM/K2-Horizon-7B-GGUF; 99.5 % BF16-default control (engine#3847)",
    "K2-Horizon-7B-HRX": "below the 95 % same-top-1 bar: 85.5 % (16 x 512 wikitext-2, mean KLD 0.0731) "
                         "against the F32-activation reference built from the BF16 "
                         "IFM/K2-Horizon-7B-GGUF; 99.5 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #60 measured 2026-12-25 on
    # ornith-ai/Ornith-1.5-9B-GGUF@abdd624b12ebf020b767fff532ff44fe552b28c3 : Ornith-1.5-9B-Q4_K_M.gguf
    # (5,780,090,816 B, sha256 70c11219...): official ornith-ai/Ornith-1.5-9B@489cb97981b8654bcfcf30ce1f94ed1b62e07b53
    # (MIT per card; LICENSE 404 at this rev; no generation_config.json at rev) checked; text tower qwen35 only
    # (hidden 4096, 32 layers, 8 full_attention every 4th, 16:4 heads, head_dim 256, ffn 12288, partial_rotary 0.25,
    # mrope [11,11,10], rope 1e7, ctx 262144, vocab 248320; vision_config ignored, no mmproj); BF16 source same official
    # GGUF repo/rev : Ornith-1.5-9B-BF16.gguf 18,407,321,184 B sha256 a72af9b7... (real BF16 GGUF, no conversion);
    # build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 91.275 % +- 0.442 (4,096 scored
    # positions; 95 % Wilson 90.372-92.101), mean KLD 0.047008 +- 0.005341, max 11.920183, RMS dp 5.587 +- 0.381 %,
    # PPL(Q) 10.392558 vs base 10.332970 (ratio 1.005767 +- 0.005976); BF16-default control 99.657 % +- 0.092
    # (KLD 0.000262) PASS. Tokenizer 297,193/297,193 wiki IDs equal official for row and BF16. Same file served as
    # Ornith-1.5-9B-GGUF (llamacpp) and Ornith-1.5-9B-HRX (llamacpp-hrx); Ornith-1.5-9B-Loom is a bartowski repo
    # /other file (unlabelled).
    "Ornith-1.5-9B-GGUF": "below the 95 % same-top-1 bar: 91.3 % (16 x 512 wikitext-2, mean KLD 0.0470) "
                          "against the F32-activation reference built from the BF16 "
                          "ornith-ai/Ornith-1.5-9B-GGUF; 99.7 % BF16-default control (engine#3847)",
    "Ornith-1.5-9B-HRX": "below the 95 % same-top-1 bar: 91.3 % (16 x 512 wikitext-2, mean KLD 0.0470) "
                         "against the F32-activation reference built from the BF16 "
                         "ornith-ai/Ornith-1.5-9B-GGUF; 99.7 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #70 measured 2026-12-25 on
    # LiquidAI/LFM2-24B-A2B-GGUF@6247d03b87c27c05a258feb5acdfb4d5efbf0bd8 : LFM2-24B-A2B-Q4_K_M.gguf
    # (14,415,473,952 B, sha256 eb4d2d4d...): official LiquidAI/LFM2-24B-A2B@20052c41d2a7ccca3d5325331dd54de0c4d9021e
    # (ungated) Lfm2MoeForCausalLM 23,843,659,008 BF16 params checked; BF16 source same repo/rev :
    # LFM2-24B-A2B-BF16.gguf 47,700,397,344 B sha256 111d7812...; build-mb instrument (fork eaa35a3bc), 16 x 512
    # wikitext-2, CPU -t 4; same top-1 70.392 % +- 0.715 (4,096 scored positions; 95 % Wilson 68.975-71.770),
    # mean KLD 0.548365 +- 0.014560, max 14.108685, RMS dp 14.134 +- 0.416 %, PPL(Q) 155.512261 vs base
    # 147.421909 (ratio 1.054879 +- 0.023245); **BF16-default control 88.431 % +- 0.501 (KLD 0.094121) ALSO
    # BELOW the 95 % bar** (lfm2moe method-B vs BF16-default caveat, same class as LFM2.5-8B). Same file served as
    # LFM2-24B-A2B-GGUF (llamacpp) and LFM2-24B-A2B-HRX (llamacpp-hrx).
    "LFM2-24B-A2B-GGUF": "below the 95 % same-top-1 bar: 70.4 % (16 x 512 wikitext-2, mean KLD 0.5484) "
                         "against the F32-activation reference built from the BF16 LiquidAI/LFM2-24B-A2B-GGUF; "
                         "88.4 % BF16-default control (also below bar; engine#3847)",
    "LFM2-24B-A2B-HRX": "below the 95 % same-top-1 bar: 70.4 % (16 x 512 wikitext-2, mean KLD 0.5484) "
                        "against the F32-activation reference built from the BF16 LiquidAI/LFM2-24B-A2B-GGUF; "
                        "88.4 % BF16-default control (also below bar; engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #41 measured 2026-12-25 on
    # IFM/K2-Horizon-3.7B-GGUF@839b82cd : K2-Horizon-4B-Q4_K_M.gguf (3,156,598,144 B, sha256 07773aed...):
    # official IFM/K2-Horizon-3.7B@be17816c7c029f94a87ffd45602019cc1dfc750c (ungated apache-2.0) checked;
    # k2_horizon / K2HorizonForCausalLM dense: hidden 2560, 36 layers, 32:8 heads, head_dim 128, ffn 10240,
    # vocab 250624, ctx 524288, tie false, bos 0 <|ifm|begin_of_text|>, eos 1 <|ifm|endoftext|>;
    # BF16 source same official GGUF repo/rev : K2-Horizon-4B-BF16.gguf 10,128,343,424 B sha256 372ecf99...
    # (real BF16 GGUF, no conversion); build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4;
    # same top-1 83.725 % +- 0.578 (4,096 scored positions; 95 % Wilson 82.563-84.824), mean KLD 0.101245 +-
    # 0.002095, max 1.878719, RMS dp 7.695 +- 0.247 %, PPL(Q) 14.863014 vs base 13.341679 (ratio 1.114029 +-
    # 0.008883); BF16-default control 99.534 % +- 0.107 (KLD 0.000047) PASS. Raw wikitext arm (no chat template);
    # tokenizer 281,810/281,810 wiki IDs equal official for row and BF16. Same file served as
    # K2-Horizon-3.7B-GGUF (llamacpp) and K2-Horizon-3.7B-HRX (llamacpp-hrx).
    "K2-Horizon-3.7B-GGUF": "below the 95 % same-top-1 bar: 83.7 % (16 x 512 wikitext-2, mean KLD 0.1012) "
                            "against the F32-activation reference built from the BF16 "
                            "IFM/K2-Horizon-3.7B-GGUF; 99.5 % BF16-default control (engine#3847)",
    "K2-Horizon-3.7B-HRX": "below the 95 % same-top-1 bar: 83.7 % (16 x 512 wikitext-2, mean KLD 0.1012) "
                           "against the F32-activation reference built from the BF16 "
                           "IFM/K2-Horizon-3.7B-GGUF; 99.5 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #43 measured 2026-12-26 on
    # ggml-org/Qwen2.5-Omni-3B-GGUF@75f1b73b : Qwen2.5-Omni-3B-Q4_K_M.gguf (2,104,931,648 B, sha256 4b0bd358...):
    # official Qwen/Qwen2.5-Omni-3B@f75b40e3 (ungated; license "other" per card) checked; qwen2_5_omni /
    # Qwen2_5OmniModel (text tower: hidden 2048, 36 layers, 16:2 heads, ffn 11008, vocab 151936, ctx 32768,
    # bf16). Reference = BF16 GGUF converted from the official BF16 safetensors (3 shards 11,972,663,208 B;
    # fork-llama ba8cc9a5a convert_hf_to_gguf.py --outtype bf16, 6,800,645,376 B), run with
    # GGML_CPU_BF16_ACT_F32=1; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same
    # top-1 82.770 % +- 0.591 (4,096 scored positions; 95 % Wilson 81.583-83.896), mean KLD 0.206106 +-
    # 0.010681, max 12.768660, RMS dp 13.347 +- 0.548 %, PPL(Q) 14.470919 vs base 11.683583 (ratio 1.238569
    # +- 0.016465); BF16-default control 99.657 % +- 0.092 (KLD 0.000029) PASS. Raw wikitext arm (no chat
    # template); tokenizer 299,078/299,078 wiki IDs equal official for row and BF16. Same file served as
    # Qwen2.5-Omni-3B-GGUF (llamacpp) and Qwen2.5-Omni-3B-HRX (llamacpp-hrx).
    "Qwen2.5-Omni-3B-GGUF": "below the 95 % same-top-1 bar: 82.8 % (16 x 512 wikitext-2, mean KLD 0.2061) "
                            "against the BF16 reference built from Qwen/Qwen2.5-Omni-3B; 99.7 % BF16-default "
                            "control (engine#3847)",
    "Qwen2.5-Omni-3B-HRX": "below the 95 % same-top-1 bar: 82.8 % (16 x 512 wikitext-2, mean KLD 0.2061) "
                           "against the BF16 reference built from Qwen/Qwen2.5-Omni-3B; 99.7 % BF16-default "
                           "control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #53 measured 2026-12-26 on
    # ggml-org/Qwen2.5-VL-7B-Instruct-GGUF@508edd0a : Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf (4,683,072,032 B,
    # sha256 9258bf05...): official Qwen/Qwen2.5-VL-7B-Instruct@cc594898 (ungated apache-2.0) checked;
    # qwen2_5_vl / Qwen2_5_VLForConditionalGeneration (text tower: hidden 3584, 28 layers, 28:4 heads, ffn
    # 18944, vocab 152064, ctx 128000, bf16). Reference = BF16 GGUF converted from the official BF16
    # safetensors (5 shards 16,584,414,560 B; fork-llama ba8cc9a5a convert_hf_to_gguf.py --outtype bf16,
    # 15,237,851,808 B), run with GGML_CPU_BF16_ACT_F32=1; build-mb instrument (fork eaa35a3bc), 16 x 512
    # wikitext-2, CPU -t 4; same top-1 91.691 % +- 0.432 (4,096 scored positions; 95 % Wilson 90.806-92.498),
    # mean KLD 0.025253 +- 0.000642, max 1.476897, RMS dp 4.012 +- 0.176 %, PPL(Q) 11.681847 vs base
    # 11.502037 (ratio 1.015633 +- 0.004233); BF16-default control 99.877 % +- 0.055 (KLD 0.000026) PASS.
    # Raw wikitext arm (no chat template); tokenizer 299,078/299,078 wiki IDs equal official for row and
    # BF16. Same file served as Qwen2.5-VL-7B-Instruct-GGUF (llamacpp-hrx) and Qwen2.5-VL-7B-Instruct-Loom
    # (loom).
    "Qwen2.5-VL-7B-Instruct-GGUF": "below the 95 % same-top-1 bar: 91.7 % (16 x 512 wikitext-2, mean KLD "
                                    "0.0253) against the BF16 reference built from Qwen/Qwen2.5-VL-7B-Instruct; "
                                    "99.9 % BF16-default control (engine#3847)",
    "Qwen2.5-VL-7B-Instruct-Loom": "below the 95 % same-top-1 bar: 91.7 % (16 x 512 wikitext-2, mean KLD "
                                    "0.0253) against the BF16 reference built from Qwen/Qwen2.5-VL-7B-Instruct; "
                                    "99.9 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #48 measured 2026-12-26 on
    # openbmb/MiniCPM4.1-8B-GGUF@ebb834d0 : MiniCPM4.1-8B-Q4_K_M.gguf (4,965,526,048 B, sha256 9d2ffb91...):
    # official openbmb/MiniCPM4.1-8B@3a8dfed9 (ungated apache-2.0) checked; minicpm / MiniCPMForCausalLM
    # dense: hidden 4096, 32 layers, 32:2 heads, ffn 16384, vocab 73448, rope_theta 10000, ctx 65536, bf16.
    # Reference = BF16 GGUF converted from the official BF16 safetensors (4 shards 16,370,541,568 B;
    # fork-llama ba8cc9a5a convert_hf_to_gguf.py --outtype bf16, 16,372,735,520 B), run with
    # GGML_CPU_BF16_ACT_F32=1; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same
    # top-1 91.078 % +- 0.446 (4,096 scored positions; 95 % Wilson 90.166-91.913), mean KLD 0.033033 +-
    # 0.000889, max 1.136203, RMS dp 4.491 +- 0.180 %, PPL(Q) 12.776166 vs base 12.515566 (ratio 1.020822
    # +- 0.005190); BF16-default control 99.583 % +- 0.101 (KLD 0.000031) PASS. Raw wikitext arm (no chat
    # template; official add_bos_token true, no-BOS stream compared per protocol); tokenizer 331,912/331,912
    # wiki IDs equal official for row and BF16. Same file served as MiniCPM4.1-8B-GGUF (llamacpp) and
    # MiniCPM4.1-8B-HRX (llamacpp-hrx).
    "MiniCPM4.1-8B-GGUF": "below the 95 % same-top-1 bar: 91.1 % (16 x 512 wikitext-2, mean KLD 0.0330) "
                          "against the BF16 reference built from openbmb/MiniCPM4.1-8B; 99.6 % BF16-default "
                          "control (engine#3847)",
    "MiniCPM4.1-8B-HRX": "below the 95 % same-top-1 bar: 91.1 % (16 x 512 wikitext-2, mean KLD 0.0330) "
                         "against the BF16 reference built from openbmb/MiniCPM4.1-8B; 99.6 % BF16-default "
                         "control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #63 measured 2026-12-26 on
    # ggml-org/Qwen2.5-Omni-7B-GGUF@89b78543 : Qwen2.5-Omni-7B-Q4_K_M.gguf (4,683,072,384 B, sha256 09883dff...):
    # official Qwen/Qwen2.5-Omni-7B@ae9e1690 (ungated; license "other" per card: README metadata license_name
    # apache-2.0, ggml-org card says qwen-research) checked; qwen2_5_omni / Qwen2_5OmniModel (thinker text tower:
    # hidden 3584, 28 layers, 28:4 heads, ffn 18944, vocab 152064, ctx 32768, rope_theta 1e6, bf16; vision hidden
    # 1280, audio 32 layers). Official README: Transformers (Qwen2_5OmniForConditionalGeneration preview branch);
    # ggml-org card cites llama.cpp PR 13784, text/audio/image input, no video/audio generation. Reference = BF16 GGUF
    # converted from official BF16 safetensors (5 shards 22,362,861,192 B; fork-llama ba8cc9a5a convert_hf_to_gguf.py
    # --outtype bf16, 15,237,852,224 B sha256 6e70d45a...), run with GGML_CPU_BF16_ACT_F32=1; build-mb instrument
    # (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 92.721 % +- 0.407 (4,096 scored positions; 95 %
    # Wilson 91.885-93.477), mean KLD 0.022126 +- 0.000656, max 2.047888, RMS dp 3.962 +- 0.217 %, PPL(Q) 10.511314
    # vs base 10.103891 (ratio 1.040323 +- 0.004133); BF16-default control 99.755 % +- 0.077 (KLD 0.000024) PASS.
    # Raw wikitext arm (no chat template/audio/vision/tools); 3-way tokenizer exact 299,078 wiki ids sha256 f422718d...
    # official==row==BF16, chat_template 1,281 B sha256 d027e14d... official==row==BF16; all runs
    # --override-kv tokenizer.ggml.add_bos_token=bool:false. Same file served as Qwen2.5-Omni-7B-GGUF (llamacpp) and
    # Qwen2.5-Omni-7B-HRX (llamacpp-hrx).
    "Qwen2.5-Omni-7B-GGUF": "below the 95 % same-top-1 bar: 92.7 % (16 x 512 wikitext-2, mean KLD 0.0221) "
                            "against the BF16 reference built from Qwen/Qwen2.5-Omni-7B; 99.8 % BF16-default "
                            "control (engine#3847)",
    "Qwen2.5-Omni-7B-HRX": "below the 95 % same-top-1 bar: 92.7 % (16 x 512 wikitext-2, mean KLD 0.0221) "
                           "against the BF16 reference built from Qwen/Qwen2.5-Omni-7B; 99.8 % BF16-default "
                           "control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #46 measured 2026-12-25 on
    # unsloth/gemma-4-E4B-it-GGUF@bfc15c38 : gemma-4-E4B-it-Q4_K_M.gguf (4,977,171,584 B, sha256 85a896a0...):
    # official google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c (ungated, apache-2.0 card) checked;
    # text tower gemma4 only (hidden 2560, 42 layers, 7 full + 35 sliding_attention window 512, 8:2 heads,
    # head_dim 256, global_head_dim 512, ffn 10240, vocab 262144, per-layer input 256, final_logit_softcapping 30,
    # tie true; vision+audio configs ignored, no mmproj); BF16 source same unsloth repo/rev :
    # gemma-4-E4B-it-BF16.gguf 15,053,097,856 B sha256 38e0dba6... (real BF16 GGUF, no conversion); build-mb
    # instrument (fork eaa35a3bc, no-BOS build-mb-parse add_special=false tokenize; re-measured 12-26 01:22-01:34Z,
    # superseding the BOS-prepended 86.299 % run), 16 x 512 wikitext-2, CPU -t 4; same top-1 86.201 % +- 0.540
    # (4,096 scored positions; 95 % Wilson 85.111-87.223), mean KLD 0.096174 +- 0.002850, max 4.378666,
    # RMS dp 7.785 +- 0.331 %, PPL(Q) 84.286884 vs base 79.263894 (ratio 1.063370 +- 0.012740); BF16-default
    # control 99.510 % +- 0.109 (KLD 0.000065) PASS. Raw wikitext arm (no chat template); tokenizer
    # 295,215/295,215 wiki IDs equal official
    # for row and BF16. Same file served by Gemma-4-E4B-it-GGUF (llamacpp), Gemma-4-E4B-it-HRX (llamacpp-hrx)
    # and gemma-4-E4B-it-Loom (loom).
    # Re-measured 2026-12-27 under the valid Gemma-4 protocol (template-aware rendered chat 4x512;
    # raw WikiText invalid for the family, BACKLOG 369 / proofs 8076322646 + 8092429532; finding 8106586121):
    # corpus re-rendered with the E4B row template (sha 241c50d8...), 2048 ids sha c3f5c0ba..., instrument
    # pi-glmacc build-mb-parse (eaa35a3bc false,true), CPU -t 4; R PPL 22.4473 +- 3.19473; same top-1
    # 91.373 % +- 0.880 (1,020 scored positions; 95 % Wilson 89.491-92.944; value+SE 92.253 < 95), mean KLD
    # 0.045950 +- 0.002818, max 0.971879, RMS dp 6.285 +- 0.431 %, PPL(Q) 22.745675 vs base 22.447248
    # (ratio 1.013295); BF16-default control 99.706 % +- 0.170 (KLD 0.000030) PASS. Proof 8108522216.
    # Supersedes the raw-wikitext 86.2 % / 0.0962 / 99.5 % numbers.
    "Gemma-4-E4B-it-GGUF": "below the 95 % same-top-1 bar: 91.4 % (4 x 512 rendered chat corpus, mean KLD 0.0460) "
                            "against the F32-activation reference built from the BF16 "
                            "unsloth/gemma-4-E4B-it-GGUF; 99.7 % BF16-default control (engine#3847)",
    "Gemma-4-E4B-it-HRX": "below the 95 % same-top-1 bar: 91.4 % (4 x 512 rendered chat corpus, mean KLD 0.0460) "
                           "against the F32-activation reference built from the BF16 "
                           "unsloth/gemma-4-E4B-it-GGUF; 99.7 % BF16-default control (engine#3847)",
    "gemma-4-E4B-it-Loom": "below the 95 % same-top-1 bar: 91.4 % (4 x 512 rendered chat corpus, mean KLD 0.0460) "
                            "against the F32-activation reference built from the BF16 "
                            "unsloth/gemma-4-E4B-it-GGUF; 99.7 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #34 measured 2026-12-26 on
    # Qwen/Qwen3-Embedding-4B-GGUF@f4602530 : Qwen3-Embedding-4B-Q8_0.gguf (4,279,660,224 B, sha256 b60ae5ce...):
    # official Qwen/Qwen3-Embedding-4B@5cf2132abc99cad020ac570b19d031efec650f2b (ungated, apache-2.0) checked;
    # Qwen3ForCausalLM / qwen3, hidden 2560, 36 layers, 32:8 heads, head_dim 128, intermediate 9728, vocab 151665,
    # tie_word_embeddings true; Qwen2Tokenizer add_bos false; tokenizer.json sha 83cdf8c3...; official wiki ids
    # 299,078 sha 08798958... == row == BF16. Reference = BF16 GGUF converted from the official BF16 safetensors
    # (2 shards 8,043,592,088 B; fork eaa35a3bc convert_hf_to_gguf.py --outtype bf16, 8,049,889,344 B sha
    # 19a7f1e6...), run with GGML_CPU_BF16_ACT_F32=1; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2,
    # CPU -t 4, --override-kv tokenizer.ggml.add_eos_token=bool:false (the GGUFs declare add_eos_token=true;
    # perplexity asserts !add_eos); R PPL 1168.1694 +- 117.02384 (embedding model, causal-PPL scale is high, same
    # for R and control); row Q8_0 vs R same top-1 94.975 % +- 0.342 (4,096 scored positions; 95 % Wilson
    # 94.263-95.603; value-SE 94.633 < 95), mean KLD 0.045575 +- 0.010986, max 22.610615, RMS dp 2.174 +- 0.463 %,
    # PPL(Q) 1136.456609 vs base 1168.168525 (ratio 0.972853 +- 0.006227); BF16-default control 99.363 % +- 0.125
    # (KLD 0.001032) PASS. Same file served only by Qwen3-Embedding-4B-GGUF (llamacpp); Qwen3-Embedding-4B-HRX is
    # another file (Q4_K_M 2,496,703,776 B sha 2b0cf8f1...) unlabelled.
    "Qwen3-Embedding-4B-GGUF": "below the 95 % same-top-1 bar: 95.0 % (16 x 512 wikitext-2, mean KLD 0.0456, "
                               "value-SE 94.6 < 95) against the method-B F32-activation reference built from "
                               "the BF16 conversion of official Qwen/Qwen3-Embedding-4B; 99.4 % BF16-default "
                               "control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #57 measured 2026-12-26 on
    # OpenBMB/MiniCPM-V-4_5-gguf@6c477db4 : MiniCPM-V-4_5-Q4_K_M.gguf (5,026,714,304 B, sha256 c1c3c331...):
    # official openbmb/MiniCPM-V-4_5@14a2004908140699317e2109e90573c1e6323c36 (ungated, apache-2.0) checked;
    # MiniCPMV / minicpmv, text tower qwen3-like (hidden 4096, 36 layers, 32:8 heads, head_dim 128, ffn 12288,
    # vocab 151748, tie false, rope_theta 1e6, max_pos 40960); vision siglip tower unused, no mmproj.
    # Reference = BF16 GGUF of the text tower: fork converters have no MiniCPMV 4.5 class, so the 399 llm.*
    # tensors were stripped from the official BF16 safetensors (4 shards 17,391,890,184 B) into a qwen3 HF dir
    # and converted with fork-llama ba8cc9a5a convert_hf_to_gguf.py --outtype bf16 -> 16,384,959,552 B sha
    # 11999fc4... (header arch qwen3, 36/4096/32:8/ffn 12288/ctx 40960/rope 1e6), run with
    # GGML_CPU_BF16_ACT_F32=1; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4, add_bos/
    # add_eos false; R PPL 8.4370 +- 0.33234; row vs R same top-1 89.951 % +- 0.471 (4,096 scored positions;
    # 95 % Wilson 88.993-90.835), mean KLD 0.033311 +- 0.000941, max 1.290200, RMS dp 5.011 +- 0.182 %,
    # PPL(Q) 8.661247 vs base 8.436969 (ratio 1.026583 +- 0.004438); BF16-default control 99.681 % +- 0.088
    # (KLD 0.000027) PASS. Official tokenizer 299,078 wiki ids sha 08798958... == row == BF16 (3-way exact).
    # Same file served as MiniCPM-V-4.5-GGUF (llamacpp) and MiniCPM-V-4.5-HRX (llamacpp-hrx); 1bit unaffected.
    "MiniCPM-V-4.5-GGUF": "below the 95 % same-top-1 bar: 90.0 % (16 x 512 wikitext-2, mean KLD 0.0333) "
                           "against the method-B F32-activation reference built from the BF16 text-tower "
                           "conversion of official OpenBMB/MiniCPM-V-4_5; 99.7 % BF16-default control "
                           "(engine#3847)",
    "MiniCPM-V-4.5-HRX": "below the 95 % same-top-1 bar: 90.0 % (16 x 512 wikitext-2, mean KLD 0.0333) "
                          "against the method-B F32-activation reference built from the BF16 text-tower "
                          "conversion of official OpenBMB/MiniCPM-V-4_5; 99.7 % BF16-default control "
                          "(engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #56 measured 2026-12-26 on
    # OpenBMB/MiniCPM-o-2_6-gguf@4659f577 : Model-7.6B-Q4_K_M.gguf (4,681,260,960 B, sha256 4f635fc0...):
    # official openbmb/MiniCPM-o-2_6@cf0b69a6118cd3b2c90bb37f3f4366e2fba802ab (ungated, apache-2.0) checked;
    # MiniCPMO / minicpmo, text tower qwen2-style (hidden 3584, 28 layers, 28:4 heads, ffn 18944, vocab
    # 151700, tie false, rope 1e6, max_pos 32768, q/k/v biases); vision/audio/tts towers unused, no mmproj.
    # Reference = BF16 GGUF of the text tower: fork converters have no MiniCPMO (2.6) class, so the 339 llm.*
    # tensors were stripped from the official BF16 safetensors (4 shards 17,350,177,600 B) into a
    # Qwen2ForCausalLM HF dir and converted with fork-llama ba8cc9a5a convert_hf_to_gguf.py --outtype bf16 ->
    # 15,232,626,400 B sha cb29006c... (header arch qwen2, 28/3584/28:4/ffn 18944/ctx 32768/rope 1e6), run
    # with GGML_CPU_BF16_ACT_F32=1; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4,
    # add_bos/add_eos false; R PPL 9.4902 +- 0.39288; row vs R same top-1 91.348 % +- 0.440 (4,096 scored
    # positions; 95 % Wilson 90.448-92.171), mean KLD 0.026671 +- 0.000877, max 1.952229, RMS dp 4.829
    # +- 0.254 %, PPL(Q) 9.605944 vs base 9.490237 (ratio 1.012192 +- 0.004376); BF16-default control
    # 99.755 % +- 0.077 (KLD 0.000027) PASS. Official tokenizer 299,078 wiki ids sha 08798958... == row ==
    # BF16 (3-way exact). Same file served as MiniCPM-o-2.6-Vision-GGUF (llamacpp) and MiniCPM-o-2.6-HRX
    # (llamacpp-hrx).
    "MiniCPM-o-2.6-Vision-GGUF": "below the 95 % same-top-1 bar: 91.3 % (16 x 512 wikitext-2, mean KLD 0.0267) "
                                 "against the method-B F32-activation reference built from the BF16 text-tower "
                                 "conversion of official OpenBMB/MiniCPM-o-2_6; 99.8 % BF16-default control "
                                 "(engine#3847)",
    "MiniCPM-o-2.6-HRX": "below the 95 % same-top-1 bar: 91.3 % (16 x 512 wikitext-2, mean KLD 0.0267) "
                         "against the method-B F32-activation reference built from the BF16 text-tower "
                         "conversion of official OpenBMB/MiniCPM-o-2_6; 99.8 % BF16-default control "
                         "(engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #52 measured 2026-12-26 on
    # Qwen/Qwen3-Embedding-8B-GGUF@69d0e58a : Qwen3-Embedding-8B-Q8_0.gguf (8,047,105,824 B, sha256 d20ddc71...):
    # official Qwen/Qwen3-Embedding-8B@1d8ad4ca9b3dd8059ad90a75d4983776a23d44af (ungated, apache-2.0) checked;
    # Qwen3ForCausalLM / qwen3, hidden 4096, 36 layers, 32:8 heads, head_dim 128, intermediate 12288, vocab 151665,
    # tie_word_embeddings false (authors publish 398 tensors, NO lm_head: an embedding-only repo, so llama.cpp
    # scores with token_embd as the head and the absolute causal PPL is ~4.2e9 - same for R and control);
    # Qwen2Tokenizer add_bos false, tokenizer.json sha 83cdf8c3... (same as the 4B), official wiki ids 299,078 sha
    # 08798958... == row == BF16. Reference = BF16 GGUF converted from official BF16 safetensors (4 shards
    # 15,134,634,568 B; fork eaa35a3bc convert_hf_to_gguf.py --outtype bf16, 15,141,155,904 B sha b02fa8f4...),
    # run with GGML_CPU_BF16_ACT_F32=1; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4,
    # --override-kv tokenizer.ggml.add_eos_token=bool:false (GGUFs declare add_eos_token=true); R PPL
    # 4213642239 +- 591367512; row Q8_0 vs R same top-1 92.083 % +- 0.423 (4,096 scored positions; 95 % Wilson
    # 91.216-92.871), mean KLD 0.040342 +- 0.005661, max 17.802622, RMS dp 0.150 +- 0.040 %, PPL(Q) 4235837793 vs
    # base 4213643151 (ratio 1.005267 +- 0.007088); BF16-default control 98.603 % +- 0.184 (KLD 0.001099) PASS.
    # Same file served only by Qwen3-Embedding-8B-GGUF (llamacpp); Qwen3-Embedding-8B-HRX is another file
    # (Q4_K_M 4,676,804,928 B sha 3fcd3feb...) unlabelled.
    "Qwen3-Embedding-8B-GGUF": "below the 95 % same-top-1 bar: 92.1 % (16 x 512 wikitext-2, mean KLD 0.0403) "
                               "against the method-B F32-activation reference built from the BF16 conversion "
                               "of official Qwen/Qwen3-Embedding-8B; 98.6 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #61 measured 2026-12-26 on
    # OpenBMB/MiniCPM-o-4_5-gguf@47eeee5b : MiniCPM-o-4_5-Q4_K_M.gguf (5,026,714,400 B, sha256 1237a97e...):
    # official openbmb/MiniCPM-o-4_5@fb09628e98b1f55d8d5b863e0eccfcdd11bff499 (ungated, apache-2.0) checked;
    # MiniCPMO / minicpmo, text tower qwen3-like (hidden 4096, 36 layers, 32:8 heads, head_dim 128, ffn 12288,
    # vocab 151748, tie false, rope 1e6, max_pos 40960); vision/audio/tts towers unused, no mmproj.
    # Reference = BF16 GGUF of the text tower: fork converters have no MiniCPMO class, so the 399 llm.* tensors
    # were stripped from the official BF16 safetensors (4 shards 18,743,739,228 B) into a qwen3 HF dir and
    # converted with fork-llama ba8cc9a5a convert_hf_to_gguf.py --outtype bf16 -> 16,384,959,392 B sha
    # 57baf555... (header arch qwen3, 36/4096/32:8/ffn 12288/ctx 40960/rope 1e6), run with
    # GGML_CPU_BF16_ACT_F32=1; build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4, add_bos/
    # add_eos false; R PPL 15.8197 +- 0.82511; row vs R same top-1 83.186 % +- 0.586 (4,096 scored positions;
    # 95 % Wilson 82.010-84.300), mean KLD 0.394887 +- 0.018934, max 10.816965, RMS dp 12.281 +- 0.485 %,
    # PPL(Q) 11.061056 vs base 15.819665 (ratio 0.699197 +- 0.017464); BF16-default control 99.730 % +- 0.081
    # (KLD 0.000072) PASS. Official tokenizer 299,078 wiki ids sha 08798958... == row == BF16 (3-way exact).
    # Same file served as MiniCPM-o-4.5-Vision-GGUF (llamacpp) and MiniCPM-o-4.5-HRX (llamacpp-hrx).
    "MiniCPM-o-4.5-Vision-GGUF": "below the 95 % same-top-1 bar: 83.2 % (16 x 512 wikitext-2, mean KLD 0.3949) "
                                 "against the method-B F32-activation reference built from the BF16 text-tower "
                                 "conversion of official OpenBMB/MiniCPM-o-4_5; 99.7 % BF16-default control "
                                 "(engine#3847)",
    "MiniCPM-o-4.5-HRX": "below the 95 % same-top-1 bar: 83.2 % (16 x 512 wikitext-2, mean KLD 0.3949) "
                         "against the method-B F32-activation reference built from the BF16 text-tower "
                         "conversion of official OpenBMB/MiniCPM-o-4_5; 99.7 % BF16-default control "
                         "(engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #64 measured 2026-12-25 on
    # unsloth/gemma-4-12b-it-GGUF@fc034cff : gemma-4-12b-it-Q4_K_M.gguf (7,121,861,440 B, sha256 0a270ec9...):
    # official google/gemma-4-12B-it@43c9d014b231474fa7212dbb48a762566c2b255d (ungated, apache-2.0 card) checked;
    # HF model_type gemma4_unified, GGUF header arch gemma4; text tower hidden 3840, 48 layers (8 full + 40
    # sliding_attention window 1024), 16:8 heads, head_dim 256, global_head_dim 512, ffn 15360, vocab 262144,
    # final_logit_softcapping 30, tie true; bos 2, eos [1, 106]; vision/audio unused (text-only, no mmproj);
    # BF16 source same unsloth repo/rev : gemma-4-12b-it-BF16.gguf 23,832,066,656 B sha256 5a5eefea... (real BF16
    # GGUF, no conversion); build-mb instrument (fork eaa35a3bc, no-BOS build-mb-parse add_special=false tokenize;
    # re-measured 12-26 04:07-04:49Z, superseding the BOS-prepended 69.093 % run), 16 x 512 wikitext-2, CPU -t 4;
    # same top-1 64.853 % +- 0.748 (4,096 scored positions; 95 % Wilson 63.378-66.301), mean KLD 0.989617
    # +- 0.029032, max 23.958841, RMS dp 16.765 +- 0.545 %, PPL(Q) 633.257752 vs base 731.181391 (ratio 0.866075
    # +- 0.027265); BF16-default control 95.588 % +- 0.322 (KLD 0.069020, value-SE 95.266 >= 95 -> PASS at the
    # edge). FLAG: reference absolute PPL ~731 is anomalous vs gemma-4-E2B 220.9 / E4B 79.3 / gemma-3-4B 19.1
    # (gemma4_unified GGUF: shared_kv_layers=0, per_layer_input 0, per-layer head_count_kv array) — llama.cpp
    # gemma4 handling of this variant to be sanity-checked (proof 12-26). Same file served by
    # Gemma-4-12B-it-GGUF (llamacpp-hrx),
    # Gemma-4-12B-it-MTP-GGUF (llamacpp-hrx) and gemma-4-12B-it-Loom (loom).
    # Re-measured 2026-12-27 under the valid Gemma-4 protocol (template-aware rendered chat 4x512;
    # raw WikiText invalid for the family, BACKLOG 369 / proofs 8076322646 + 8092429532; finding 8106586121;
    # the ~731 raw-wiki PPL flag from 12-26 is explained by this family regime): 12B row template sha 845f1ee4
    # == the 26B/31B corpus template -> corpus-template-4x512 reused verbatim (sha 86cc360b, 2048 ids sha
    # 72ea8d2b), instrument pi-glmacc build-mb-parse (eaa35a3bc false,true), CPU -t 4; R PPL 18.2915 +- 2.45179;
    # same top-1 91.863 % +- 0.856 (937/1,020; 95 % Wilson 90.024-93.388; value+SE 92.719 < 95), mean KLD
    # 0.081593 +- 0.009265, max 5.802460, RMS dp 8.769 +- 0.834 %, PPL(Q) 18.086389 vs base 18.291492
    # (ratio 0.988787); BF16-default control 99.804 % +- 0.139 (KLD 0.000081) PASS. Proof 8108522216.
    # Supersedes the raw-wikitext 64.9 % / 0.9896 / 95.6 % numbers.
    "Gemma-4-12B-it-GGUF": "below the 95 % same-top-1 bar: 91.9 % (4 x 512 rendered chat corpus, mean KLD 0.0816) "
                            "against the F32-activation reference built from the BF16 "
                            "unsloth/gemma-4-12b-it-GGUF; 99.8 % BF16-default control (engine#3847)",
    "Gemma-4-12B-it-MTP-GGUF": "below the 95 % same-top-1 bar: 91.9 % (4 x 512 rendered chat corpus, mean KLD 0.0816) "
                                "against the F32-activation reference built from the BF16 "
                                "unsloth/gemma-4-12b-it-GGUF; 99.8 % BF16-default control (engine#3847)",
    "gemma-4-12B-it-Loom": "below the 95 % same-top-1 bar: 91.9 % (4 x 512 rendered chat corpus, mean KLD 0.0816) "
                            "against the F32-activation reference built from the BF16 "
                            "unsloth/gemma-4-12b-it-GGUF; 99.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #42 measured 2026-12-25 on
    # unsloth/gemma-4-E2B-it-GGUF@0314792d : gemma-4-E2B-it-Q4_K_M.gguf (3,106,738,272 B, sha256 740185b2...):
    # official google/gemma-4-E2B-it@4adf15748de9e1a0097b6274cee9c15836c41c37 (ungated; Gemma 4 licence URL in
    # README, no LICENSE file at rev) checked; text tower gemma4 only (hidden 1536, 35 layers, 6 full + 29
    # sliding_attention window 512, 8:1 heads, head_dim 256, global_head_dim 512, ffn 6144, vocab 262144,
    # per-layer input 256, final_logit_softcapping 30, tie true; vision+audio configs ignored, no mmproj);
    # BF16 source same unsloth repo/rev : gemma-4-E2B-it-BF16.gguf 9,311,305,568 B sha256 1eafd61d... (real BF16
    # GGUF, no conversion); build-mb instrument (fork eaa35a3bc, no-BOS build-mb-parse add_special=false
    # tokenize; re-measured 12-25 23:45-23:50Z, superseding the BOS-prepended 83.088 % run), 16 x 512
    # wikitext-2, CPU -t 4; same top-1 82.525 % +- 0.595 (4,096 scored positions; 95 % Wilson 81.332-83.657),
    # mean KLD 0.182773 +- 0.005962, max 8.774368, RMS dp 10.023 +- 0.348 %, PPL(Q) 218.114949 vs base
    # 220.870474 (ratio 0.987524 +- 0.016825); BF16-default control 99.632 % +- 0.095 (KLD 0.000134) PASS.
    # Raw wikitext arm (no chat template);
    # tokenizer 295,215/295,215 wiki IDs equal official for row and BF16. Same file served by
    # Gemma-4-E2B-it-GGUF (llamacpp), Gemma-4-E2B-it-HRX (llamacpp-hrx) and gemma-4-E2B-it-Loom (loom).
    # Re-measured 2026-12-27 under the valid Gemma-4 protocol (template-aware rendered chat 4x512;
    # raw WikiText invalid for the family, BACKLOG 369 / proofs 8076322646 + 8092429532; finding 8106586121):
    # corpus re-rendered with the E2B row template (sha 241c50d8...), 2048 ids sha c3f5c0ba..., instrument
    # pi-glmacc build-mb-parse (eaa35a3bc false,true), CPU -t 4; R PPL 61.4630 +- 10.22730; same top-1
    # 89.608 % +- 0.956 (914/1,020; 95 % Wilson 87.584-91.334; value+SE 90.564 < 95), mean KLD 0.107159
    # +- 0.007326, max 2.032295, RMS dp 8.688 +- 0.620 %, PPL(Q) 64.267785 vs base 61.463008 (ratio 1.045634);
    # BF16-default control 99.804 % +- 0.139 (KLD 0.000071) PASS. Proof 8108522216.
    # Supersedes the raw-wikitext 82.5 % / 0.1828 / 99.6 % numbers.
    "Gemma-4-E2B-it-GGUF": "below the 95 % same-top-1 bar: 89.6 % (4 x 512 rendered chat corpus, mean KLD 0.1072) "
                            "against the F32-activation reference built from the BF16 "
                            "unsloth/gemma-4-E2B-it-GGUF; 99.8 % BF16-default control (engine#3847)",
    "Gemma-4-E2B-it-HRX": "below the 95 % same-top-1 bar: 89.6 % (4 x 512 rendered chat corpus, mean KLD 0.1072) "
                           "against the F32-activation reference built from the BF16 "
                           "unsloth/gemma-4-E2B-it-GGUF; 99.8 % BF16-default control (engine#3847)",
    "gemma-4-E2B-it-Loom": "below the 95 % same-top-1 bar: 89.6 % (4 x 512 rendered chat corpus, mean KLD 0.1072) "
                            "against the F32-activation reference built from the BF16 "
                            "unsloth/gemma-4-E2B-it-GGUF; 99.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #6 measured 2026-12-25 on
    # unsloth/LFM2.5-24B-A2B-GGUF@aacc77834f6aa568c93b4dbd6d295059736be98c : LFM2.5-24B-A2B-UD-Q4_K_XL.gguf
    # (14,876,901,632 B, sha256 a235d236...): official LiquidAI/LFM2.5-24B-A2B@4d5edc994e9146ba9c02985c126b1c5c10be758e
    # (ungated, license lfm1.0) Lfm2MoeForCausalLM 40 layers/2048 hidden/32:8 heads/64 experts top4/vocab 128000/
    # ctx 131072/rope 1e7 checked; BF16 source same repo/rev BF16/LFM2.5-24B-A2B-BF16.gguf 47,962,095,584 B sha256
    # ed16dcf9...; official tokenizer 0.23.3 wiki.test.raw = 294,644 ids == row and BF16 294,644/294,644 (no-BOS);
    # build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4, add_bos false override; same top-1
    # 81.029 % +- 0.614 (4,096 scored positions; 95 % Wilson 79.801-82.202), mean KLD 0.150564 +- 0.004349, max
    # 6.737550, RMS dp 8.321 +- 0.291 %, PPL(Q) 24.510862 vs base 23.633744 (ratio 1.037113 +- 0.010939);
    # **BF16-default control 90.147 % +- 0.467 (KLD 0.042656) ALSO BELOW the 95 % bar** (lfm2moe method-B vs
    # BF16-default caveat, same class as LFM2-24B-A2B/LFM2.5-8B). Same file served as LFM2.5-24B-A2B-GGUF
    # (llamacpp) and LFM2.5-24B-A2B-HRX (llamacpp-hrx); LFM2.5-24B-A2B-Loom is another file (ggml-org/
    # LFM2.5-24B-A2B-GGUF@93d50569 Q4_K_M, unlabelled).
    "LFM2.5-24B-A2B-GGUF": "below the 95 % same-top-1 bar: 81.0 % (16 x 512 wikitext-2, mean KLD 0.1506) "
                            "against the F32-activation reference built from the BF16 unsloth/LFM2.5-24B-A2B-GGUF; "
                            "90.1 % BF16-default control (also below bar; engine#3847)",
    "LFM2.5-24B-A2B-HRX": "below the 95 % same-top-1 bar: 81.0 % (16 x 512 wikitext-2, mean KLD 0.1506) "
                           "against the F32-activation reference built from the BF16 unsloth/LFM2.5-24B-A2B-GGUF; "
                           "90.1 % BF16-default control (also below bar; engine#3847)",

    # engine#3847 #3741 arm (b) slice XL row #94 measured 2026-12-25 on
    # IFM/K2-Horizon-MoVA-36B-A4B-GGUF@0dcdc277c72c7e6d9c8fae582c63d658f030f2d1 : K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf
    # (22,368,011,616 B, sha256 513dd785...; identical file at catalogue-pinned rev ee39be74): official
    # IFM/K2-Horizon-MoVA-36B-A4B@920c221b923a368a4d293c4652f6686b4c7fdb13 (Apache-2.0) checked; MoVA 64 value
    # experts top-4, 100 routed experts top-8 + 1 shared, 48 layers, hidden 2560, vocab 250624, ctx 524288; BF16
    # source same official GGUF repo/rev : K2-Horizon-36B-BF16.gguf 74,924,627,296 B sha256 6289baf9...; build-mb
    # instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4; same top-1 89.828 % +- 0.473 (4,096 scored
    # positions; 95 % Wilson 88.865-90.717), mean KLD 0.069364 +- 0.003933, max 5.580252, RMS dp 6.154 +- 0.334 %,
    # PPL(Q) 10.031564 vs base 10.034966 (ratio 0.999661 +- 0.006988); BF16-default control 95.809 % +- 0.314 (KLD
    # 0.024381) PASS. Raw wikitext arm (no chat template); tokenizer 281,810/281,810 wiki IDs equal official for BF16
    # and row. Only catalogue row K2-Horizon-MoVA-36B-A4B-GGUF (llamacpp-hrx) resolves to this file; -1bit is
    # non-text onebit untouched.
    "K2-Horizon-MoVA-36B-A4B-GGUF": "below the 95 % same-top-1 bar: 89.8 % (16 x 512 wikitext-2, mean KLD 0.0694) "
                                     "against the F32-activation reference built from the BF16 "
                                     "IFM/K2-Horizon-MoVA-36B-A4B-GGUF; 95.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #7 (+ row #8 same file) measured 2026-12-25 on
    # unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48e663fd284577b04978a94ffccb261841 :
    # gemma-4-26B-A4B-it-UD-Q4_K_M.gguf (16,947,541,728 B, sha256 f2c28b3d...): official
    # google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52 (ungated) checked:
    # Gemma4ForConditionalGeneration / gemma4 25,805,936,206 BF16 params, 30 text layers, hidden 2816,
    # 16 heads / 8 KV, key/value 512 (SWA 256), 128 experts top-8, expert ffn 704, ffn 2112, vocab+ctx
    # 262144, sliding 1024, softcap 30, tie true; BF16 source same repo/rev shards
    # BF16/gemma-4-26B-A4B-it-BF16-00001-of-00002.gguf 49,923,215,552 B sha256 56fb42ad... +
    # -00002-of-00002.gguf 581,922,272 B sha256 c79ca03d... (BF16 total 50,505,137,824 B); official
    # tokenizer 0.23.3 wiki.test.raw (sha 173c87a5...) = 295,215 ids == row and BF16 llama-tokenize --no-bos
    # 295,215/295,215. Raw WikiText is invalid for Gemma-4 (family-wide near-uniform PPL; raw R 26,216
    # discarded): arm (b) uses template-aware rendered chat 4x512 corpus (row template 845f1ee4...,
    # tokenizer cc8d3a0c..., corpus.txt sha256 86cc360b..., expected token stream sha256 c1f67e19...,
    # 1,020 scored positions). Instrument: build-mb fork eaa35a3bc rebuilt with only
    # common_tokenize(..., false, true) tokenization patch (parse_special=true, add_special=false; Gemma4
    # loader forces add_bos, add_special=true gives duplicate BOS and was discarded), CPU -t4; R =
    # BF16 + GGML_CPU_BF16_ACT_F32=1 PPL 24.4358 +- 3.66625; BF16-default control same top-1
    # 98.431 % +- 0.389 (mean KLD 0.002040 +- 0.000366) PASS; row vs R same top-1 95.588 % +- 0.643
    # (975/1020; 95 % Wilson 94.148-96.687; value-SE 94.945 < 95), mean KLD 0.032220 +- 0.004964,
    # max 3.347582, RMS dp 5.460 +- 0.718 %, PPL(Q) 24.505106 vs base 24.435828 (ratio 1.002835 +-
    # 0.014014). Same file serves Gemma-4-26B-A4B-it-GGUF (llamacpp) and Gemma-4-26B-A4B-it-MTP-GGUF
    # (llamacpp); gemma-4-26B-A4B-it-Loom is another file (lmstudio Q4_K_M) unlabelled; ROCmFP4 separately
    # warned (#4830).
    "Gemma-4-26B-A4B-it-GGUF": "below the 95 % same-top-1 bar: 95.6 % (4 x 512 rendered chat corpus, "
                                "mean KLD 0.0322, value-SE 94.9 < 95) against the method-B F32-activation "
                                "reference built from the BF16 unsloth/gemma-4-26B-A4B-it-GGUF with "
                                "build-mb-parse (eaa35a3bc + parse_special, add_special=false); "
                                "98.4 % BF16-default control (engine#3847)",
    "Gemma-4-26B-A4B-it-MTP-GGUF": "below the 95 % same-top-1 bar: 95.6 % (4 x 512 rendered chat corpus, "
                                    "mean KLD 0.0322, value-SE 94.9 < 95) against the method-B F32-activation "
                                    "reference built from the BF16 unsloth/gemma-4-26B-A4B-it-GGUF with "
                                    "build-mb-parse (eaa35a3bc + parse_special, add_special=false); "
                                    "98.4 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice XL row #95 measured 2026-12-25 on
    # unsloth/flint-GGUF@20468edfc38ab43d6914cc88b08cbecb05d0fc62 : flint-UD-Q4_K_XL.gguf
    # (25,054,688,704 B, sha256 63c2ecc4...): official RecursiveSI/flint@2a247be0c0aec895ccb0ac7ca92229ec6df37288
    # (Apache-2.0 card/README; GGUF metadata general.license other/flint-preview noted) checked: FlintForCausalLM /
    # flint, 49 layers (2 dense + 47 MoE), hidden 2048, 32:4 heads, head_dim 128, 256 routed experts top-6 + shared
    # expert 1024, sigmoid gating, 256K ctx, sliding window 513 (35 sliding + 14 full-attention no-RoPE layers),
    # per-head QK RMSNorm + attention sinks, vocab 150,144, bos 150000/eos [150001,150003,150005,150018], add_bos
    # false; BF16 source same repo/rev BF16/flint-BF16-00001..00003-of-00003.gguf 79,576,479,200 B (shards
    # 5,421,216 B sha256 90aca088... + 49,945,779,296 B sha256 7d306a4a... + 29,625,278,688 B sha256 af963bc8...);
    # official tokenizer 0.23.3 wiki.test.raw == row and BF16 llama-tokenize --no-bos 281,932/281,932 ids (sha
    # f813f484...); GGUF chat_template 2,328 B sha256 7940f4ff... byte-identical to official chat_template.jinja;
    # build-mb instrument (fork eaa35a3bc, flint.cpp supported), 16 x 512 wikitext-2, CPU -t 4, R = BF16 3-shard
    # GGUF with GGML_CPU_BF16_ACT_F32=1 PPL 24.4743 +- 1.55978; same top-1 87.647 % +- 0.515 (4,096 scored
    # positions; 95 % Wilson 86.603-88.619; value+SE 88.161 < 95), mean KLD 0.122960 +- 0.007590, max 10.298779,
    # RMS dp 7.363 +- 0.311 %, PPL(Q) 24.226876 vs base 24.474271 (ratio 0.989892 +- 0.011263); **BF16-default
    # control 95.000 % +- 0.341 (k=3891/4096; 95 % Wilson 94.284-95.622; value-SE 94.659 < 95) AT THE BAR / not a
    # clean PASS** (KLD 0.032842 +- 0.004015) -- control caveat recorded, row still unambiguously BELOW. Raw
    # wikitext arm (no chat template). Only catalogue row Flint-GGUF (llamacpp-hrx) resolves to this file;
    # Flint-Loom is another file (ggml-org/Flint-GGUF@468307a1:Flint-Q4_K_M.gguf, unlabelled) and
    # flint-40b-a2.5b is non-text onebit untouched.
    "Flint-GGUF": "below the 95 % same-top-1 bar: 87.6 % (16 x 512 wikitext-2, mean KLD 0.1230) "
                  "against the F32-activation reference built from the BF16 unsloth/flint-GGUF; "
                  "95.0 % BF16-default control (at the bar; engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #11 measured 2026-12-26 on
    # unsloth/Qwen3.6-27B-GGUF@82d411acf4a06cfb8d9b073a5211bf410bfc29bf : Qwen3.6-27B-UD-Q4_K_XL.gguf
    # (17,612,564,704 B, sha256 ff6941de...): official Qwen/Qwen3.6-27B@1cda14dd71a3f47115850eb790f416f165da1cb5
    # checked (Qwen3_5ForConditionalGeneration/qwen3_5, BF16 27,781,427,712 params, 64 layers, hidden 5120,
    # 24 heads / 4 KV, head_dim 256, full_attention_interval 4, GDN linear 16/48x128, vocab 248320, ctx
    # 262144, rope 1e7, rms 1e-6, tie false); BF16 source same repo/rev shards 50,004,497,824 B sha256
    # 897fb005... + 3,803,783,936 B sha256 75fd5ed6... (total 53,808,281,760 B); official tokenizer 0.23.3
    # wiki.test.raw (sha 173c87a5...) = 297,193 ids == row and BF16 llama-tokenize --no-bos 297,193/297,193;
    # build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4, add_bos false override; R PPL
    # 7.3303 +- 0.29244 (KLD base 2,026,356,628 B sha256 5703169f..., tokens equal
    # official first 8192); BF16-default control 99.877 % +- 0.055 (mean KLD 0.000036 +- 0.000005, max 0.012695,
    # RMS dp 0.190 +- 0.038 %, PPL ratio 0.999883 +- 0.000183) PASS; row vs R same top-1 95.000 % +- 0.341
    # (n=4096; 95 % Wilson 94.289-95.626; value-SE 94.659 < 95), mean KLD 0.013330 +- 0.001309, max 4.367463,
    # RMS dp 3.072 +- 0.160 %, PPL(Q) 7.382634 vs base 7.330263 (ratio 1.007144 +- 0.002954). Only catalogue row
    # Qwen3.6-27B-GGUF (llamacpp) resolves to this file; Qwen3.6-27B-Loom is another file (ggml-org Q4_K_M) and
    # Qwen3.6-27B-MTP-GGUF is a separate row/file measurement.
    "Qwen3.6-27B-GGUF": "below the 95 % same-top-1 bar: 95.0 % (16 x 512 wikitext-2, mean KLD 0.0133, "
                        "value-SE 94.7 < 95) against the method-B F32-activation reference built from the BF16 "
                        "unsloth/Qwen3.6-27B-GGUF; 99.9 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #12 measured 2026-12-26 on
    # unsloth/Qwen3.6-27B-MTP-GGUF@5cb35eb3dcbf52dbce5f87dbc64df6aaffadcace : Qwen3.6-27B-UD-Q4_K_XL.gguf
    # (17,909,097,600 B, sha256 4085665e...): official Qwen/Qwen3.6-27B@1cda14dd71a3f47115850eb790f416f165da1cb5
    # checked (Qwen3_5ForConditionalGeneration/qwen3_5 base, 64 text layers + 1 MTP nextn, hidden 5120,
    # 24 heads / 4 KV, head_dim 256, full_attention_interval 4, vocab 248320, ctx 262144); BF16 source same
    # repo/rev shards 49,878,668,448 B sha256 6a7509cf... + 4,779,065,280 B sha256 88908d2f... (total
    # 54,657,733,728 B); row header qwen35 65 blocks (64 + MTP), nextn_predict_layers=1, 866 tensors F32 456/
    # Q4_K 225/Q5_K 70/Q6_K 66/Q8_0 49 with 4 blk.64.nextn.* MTP tensors ignored by llama-perplexity (plain
    # text arm, no drafting/MTP either side; same handling as XL#93 8072908938); official tokenizer 0.23.3
    # wiki.test.raw (sha 173c87a5...) = 297,193 ids == row and BF16 llama-tokenize --no-bos 297,193/297,193;
    # build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4, add_bos false override; R PPL
    # 7.3303 +- 0.29244 (KLD base 2,026,356,628 B sha256 5703169f..., byte-identical to row 11 R and hardlinked,
    # tokens equal official first 8192); BF16-default control 99.877 % +- 0.055 (mean KLD 0.000036 +- 0.000005,
    # max 0.012695, RMS dp 0.190 +- 0.038 %, PPL ratio 0.999883 +- 0.000183) PASS; row vs R same top-1
    # 95.147 % +- 0.336 (3,882/4,080 scored positions; 95 % Wilson 94.444-95.765; value-SE 94.811 < 95), mean
    # KLD 0.013236 +- 0.001303, max 4.482993, RMS dp 3.083 +- 0.191 %, PPL(Q) 7.393276 vs base 7.330263
    # (ratio 1.008596 +- 0.002939). Only catalogue row Qwen3.6-27B-MTP-GGUF (llamacpp-hrx) resolves to this
    # file; plain Qwen3.6-27B-GGUF row 11 is a separate file/measurement.
    "Qwen3.6-27B-MTP-GGUF": "below the 95 % same-top-1 bar: 95.1 % (16 x 512 wikitext-2, mean KLD 0.0132, "
                             "value-SE 94.8 < 95) against the method-B F32-activation reference built from the "
                             "BF16 unsloth/Qwen3.6-27B-MTP-GGUF; 99.9 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #14 measured 2026-12-26 on
    # unsloth/Muse-Glimmer-30B-GGUF@faa5b025c584459c13febfa5c59883516710ae39 : Muse-Glimmer-30B-UD-Q4_K_XL.gguf
    # (15,878,222,368 B, sha256 82bece30...): official meta-models/Muse-Glimmer-30B@1b461a261934254dc8f8a1cdce71687c72498b50
    # checked (MuseGlimmerForConditionalGeneration/muse_glimmer, 52 text layers 13 full + 39 sliding 2048 pattern 4,
    # hidden 6656, 32 heads / 2 KV, head_dim 128, ffn 19968, vocab 202048, ctx 131072, rope 5e5, rms 1e-5,
    # softcap 20, logit_scale 0.196116; vision ignored text-only); BF16 source same repo/rev shards
    # 29,805,191,936 B sha256 9ed3c904... + 25,920,319,232 B sha256 bbec2aef... (total 55,725,511,168 B); row GGUF
    # arch muse-glimmer 52 blocks, 731 tensors Q4_K 410/F32 313/Q5_K 8; BF16 shard1 394 tensors BF16 225/F32 169;
    # official tokenizer 0.23.3 wiki.test.raw (sha 173c87a5...) = 288,379 ids == row and BF16 llama-tokenize
    # --no-bos 288,379/288,379; build-mb instrument (fork eaa35a3bc carries muse-glimmer), 16 x 512 wikitext-2,
    # CPU -t 4, add_bos false override; R PPL 7.3045 +- 0.29987 (KLD base 1,648,777,108 B sha256 64a71c06...,
    # tokens equal official 8192); BF16-default control 99.779 % +- 0.073 (mean KLD 0.000017 +- 0.000001, max
    # 0.001492, RMS dp 0.124 +- 0.007 %, PPL ratio 0.999982 +- 0.000111) PASS; row vs R same top-1 93.505 % +-
    # 0.386 (3,815/4,080; 95 % Wilson 92.707-94.221; value+SE 93.891 < 95), mean KLD 0.025029 +- 0.001512, max
    # 3.784714, RMS dp 4.566 +- 0.247 %, PPL(Q) 7.453524 vs base 7.304527 (ratio 1.020398 +- 0.004614). Only
    # catalogue row Muse-Glimmer-30B-GGUF (llamacpp-hrx) resolves to this file; Muse-Glimmer-30B-Loom is another
    # file (ggml-org Q4_K_M) untouched.
    "Muse-Glimmer-30B-GGUF": "below the 95 % same-top-1 bar: 93.5 % (16 x 512 wikitext-2, mean KLD 0.0250) "
                             "against the method-B F32-activation reference built from the BF16 "
                             "unsloth/Muse-Glimmer-30B-GGUF; 99.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #15 measured 2026-12-26 on
    # unsloth/Qwen3-30B-A3B-GGUF@d5b1d57bd0b504ac62ae6c725904e96ef228dc74 : Qwen3-30B-A3B-Q4_0.gguf
    # (17,379,988,032 B, sha256 8b8e9feb...): official Qwen/Qwen3-30B-A3B@ad44e777bcd18fa416d9da3bd8f70d33ebb85d39
    # checked (Qwen3MoeForCausalLM/qwen3_moe, 48 layers, hidden 2048, ffn 6144, 128 experts top-8, expert ffn 768,
    # 32 heads / 4 KV, head_dim 128, vocab 151936, ctx 40960, rope 1e6, silu); BF16 source same repo/rev shards
    # 49,693,950,144 B sha256 db696cd9... + 11,401,853,280 B sha256 fc9e03dd... (total 61,095,803,424 B); row GGUF
    # qwen3moe 48 blocks, 579 tensors Q4_0 331/F32 241/Q4_1 6/Q6_K 1; BF16 shard1 478 tensors BF16 279/F32 199;
    # official tokenizer 0.23.3 wiki.test.raw (sha 173c87a5...) = 299,078 ids == row and BF16 llama-tokenize
    # --no-bos 299,078/299,078; official chat_template.jinja 404 at repo; raw wikitext arm no template; build-mb
    # instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4, add_bos false override; R PPL 9.9097 +- 0.47798
    # (KLD base 1,239,863,188 B sha256 86307f78..., tokens equal official 8192); BF16-default control 98.848 % +-
    # 0.167 (mean KLD 0.001054 +- 0.000061, max 0.113849, RMS dp 1.075 +- 0.075 %, PPL ratio 1.000089 +- 0.001130)
    # PASS; row vs R same top-1 90.858 % +- 0.451 (3,707/4,080; 95 % Wilson 89.935-91.704; value+SE 91.309 < 95),
    # mean KLD 0.046733 +- 0.001785, max 2.581828, RMS dp 6.979 +- 0.324 %, PPL(Q) 9.995929 vs base 9.909676
    # (ratio 1.008704 +- 0.006620). Only catalogue row Qwen3-30B-A3B-GGUF (llamacpp) resolves to this file;
    # Qwen3-30B-A3B-HRX is Qwen/Qwen3-30B-A3B-GGUF Q4_K_M another file untouched; Instruct-2507 rows are row 16.
    "Qwen3-30B-A3B-GGUF": "below the 95 % same-top-1 bar: 90.9 % (16 x 512 wikitext-2, mean KLD 0.0467) "
                          "against the method-B F32-activation reference built from the BF16 "
                          "unsloth/Qwen3-30B-A3B-GGUF; 98.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #16 measured 2026-12-26 on
    # unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF@eea7b2be5805a5f151f8847ede8e5f9a9284bf77 :
    # Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf (17,379,987,872 B, sha256 8d57f634...): official
    # Qwen/Qwen3-30B-A3B-Instruct-2507@0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe checked
    # (Qwen3MoeForCausalLM/qwen3_moe, 48 layers, hidden 2048, ffn 6144, 128 experts top-8, expert ffn 768,
    # 32 heads / 4 KV, head_dim 128, vocab 151936, ctx 262144, rope 1e7, silu); BF16 source same repo/rev shards
    # 49,655,151,200 B sha256 c5f34080... + 11,440,652,032 B sha256 8ed5fbc7... (total 61,095,803,232 B); row GGUF
    # qwen3moe 48 blocks, 579 tensors Q4_0 331/F32 241/Q4_1 6/Q6_K 1; BF16 shard1 471 tensors BF16 275/F32 196;
    # official tokenizer 0.23.3 wiki.test.raw (sha 173c87a5...) = 299,078 ids == row and BF16 llama-tokenize
    # --no-bos 299,078/299,078; official chat_template.jinja 404 at repo; raw wikitext arm no template; build-mb
    # instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4, add_bos false override; R PPL 7.6698 +- 0.31998
    # (KLD base 1,239,863,188 B sha256 ff52e65d..., tokens equal official 8192); BF16-default control 99.118 % +-
    # 0.146 (mean KLD 0.000570 +- 0.000051, max 0.132213, RMS dp 0.757 +- 0.061 %, PPL ratio 1.000726 +- 0.000834)
    # PASS; row vs R same top-1 91.201 % +- 0.444 (3,721/4,080; 95 % Wilson 90.293-92.032; value+SE 91.645 < 95),
    # mean KLD 0.035176 +- 0.001410, max 3.564014, RMS dp 5.691 +- 0.276 %, PPL(Q) 7.948944 vs base 7.669815
    # (ratio 1.036393 +- 0.005411). Only catalogue row Qwen3-30B-A3B-Instruct-2507-GGUF (llamacpp) resolves to this
    # file; -HRX and -Loom resolve to Q4_K_M another file (unsloth Q4_K_M) untouched.
    "Qwen3-30B-A3B-Instruct-2507-GGUF": "below the 95 % same-top-1 bar: 91.2 % (16 x 512 wikitext-2, "
                                        "mean KLD 0.0352) against the method-B F32-activation reference built "
                                        "from the BF16 unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF; "
                                        "99.1 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice M row #58 measured 2026-12-26 on
    # Qwen/Qwen3-VL-8B-Instruct-GGUF@f982a07559d4a2f6c8744d840bf6fccab30eea96 : Qwen3VL-8B-Instruct-Q4_K_M.gguf
    # (5,027,784,800 B, sha256 67d1659b...): official Qwen/Qwen3-VL-8B-Instruct@0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
    # (ungated apache-2.0) checked; Qwen3VLForConditionalGeneration/qwen3_vl, text tower qwen3_vl_text hidden 4096,
    # 36 layers, 32:8 heads, head_dim 128, ffn 12288, vocab 151936, ctx 262144; vision_config present, text-only arm
    # (mmproj not pulled); official BF16 safetensors 4 shards 17,534,339,512 B converted with fork eaa35a3bc
    # convert_hf_to_gguf.py --outtype bf16 -> BF16 GGUF 16,388,045,184 B sha256 26f3c227... (399 tensors, qwen3vl);
    # build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4, add_bos false; R PPL 9.7725 +- 0.43203
    # (KLD base 1,239,863,188 B sha256 834dbd46...); BF16-default control 99.730 % +- 0.081 (KLD 0.000022 +- 0.000003)
    # PASS; row vs R same top-1 90.613 % +- 0.457 (4,096 scored positions; 95 % Wilson 89.681-91.468; value+SE 91.070
    # < 95), mean KLD 0.040658 +- 0.002670, max 8.390930, RMS dp 6.136 +- 0.334 %, PPL(Q) 10.098282 vs base
    # 9.772507 (ratio 1.033336 +- 0.005941). Raw wikitext arm (no chat template); tokenizer 299,078/299,078 wiki IDs
    # sha 08798958 equal official for row and converted BF16. Only catalogue row Qwen3-VL-8B-Instruct-GGUF (llamacpp)
    # resolves to this file; Qwen3-VL-8B-Instruct-Loom uses unsloth@b93a7ee7 Q4_K_M (different file), untouched.
    "Qwen3-VL-8B-Instruct-GGUF": "below the 95 % same-top-1 bar: 90.6 % (16 x 512 wikitext-2, mean KLD 0.0407) "
                                 "against the BF16 reference built from Qwen/Qwen3-VL-8B-Instruct; 99.7 % "
                                 "BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #18 measured 2026-12-26 on
    # unsloth/GLM-4.7-Flash-GGUF@0d32489e : GLM-4.7-Flash-UD-Q4_K_XL.gguf (17,520,169,312 B, sha256 b0d4fbc1...):
    # official zai-org/GLM-4.7-Flash@7dd20894 (ungated; README license: mit, no LICENSE file at rev 404 noted;
    # Glm4MoeLiteForCausalLM/glm4_moe_lite 47 layers + nextn 1, hidden 2048, 20:20 heads, MLA q_lora 768/kv_lora 512/
    # qk_nope 192/qk_rope 64/v 256, ffn 10240, 64 routed experts top4 + 1 shared, leading dense 1, moe_ffn 1536,
    # vocab 154880, ctx 202752, rope 1e6, BF16; official safetensors 48 shards 62,444,175,504 B); BF16 source same
    # unsloth repo/rev shards GLM-4.7-Flash-BF16-00001-of-00002.gguf 49,912,579,232 B sha256 67ff61e4... +
    # -00002-of-00002.gguf 9,996,258,464 B sha256 fc3b83f6...; official tokenizer 0.23.3 wiki.test.raw = 289,709 ids
    # == row and BF16 289,709/289,709 (no-BOS); GGUF header general.architecture=deepseek2 (converter arch name;
    # MLA key/value_length 256, 64 experts top4 + shared1, leading dense 1, vocab 154880, ctx 202752, 844 tensors);
    # build-mb fork eaa35a3bc, 16 x 512 wikitext-2, CPU -t 4, add_bos false; same top-1 86.863 % +- 0.529 (4,096 scored
    # positions; 95 % Wilson 85.796-87.865), mean KLD 0.522641 +- 0.038879, max 26.956446, RMS dp 12.098 +- 0.573 %,
    # PPL(Q) 9.158837 vs base 12.154467 (ratio 0.753537 +- 0.022121); BF16-default control 97.696 % +- 0.235 PASS
    # (KLD 0.033745 +- 0.009001, max 17.151157). Same file served as GLM-4.7-Flash-GGUF (llamacpp) and -HRX
    # (llamacpp-hrx); GLM-4.7-Flash-1bit onebit/non-text and -FP16-vLLM vllm/non-text untouched; no Loom row for file.
    "GLM-4.7-Flash-GGUF": "below the 95 % same-top-1 bar: 86.9 % (16 x 512 wikitext-2, mean KLD 0.5226) "
                           "against the F32-activation reference built from the BF16 "
                           "unsloth/GLM-4.7-Flash-GGUF; 97.7 % BF16-default control (engine#3847)",
    "GLM-4.7-Flash-HRX": "below the 95 % same-top-1 bar: 86.9 % (16 x 512 wikitext-2, mean KLD 0.5226) "
                          "against the F32-activation reference built from the BF16 "
                          "unsloth/GLM-4.7-Flash-GGUF; 97.7 % BF16-default control (engine#3847)",

    # engine#3847 #3741 arm (b) slice XL row #103 measured 2026-12-26 on
    # ggml-org/gpt-oss-120b-GGUF@f59990363fbbb67f01bce03e5e7bf0929e3e320b : gpt-oss-120b-MXFP4.gguf
    # (63,387,346,208 B, sha256 582bd40f...): official openai/gpt-oss-120b@b5c939de8f754692c1647ca79fbf85e8c1e70f8a
    # (Apache-2.0, ungated, MXFP4-native: config.quantization_config.quant_method=mxfp4; original/dtypes.json BF16
    # attn/embed/norm/router + FP4/UE8 experts; no authors BF16/F16 full model) checked: GptOssForCausalLM/gpt_oss,
    # 36 layers (18 sliding window 128 + 18 full alternating), hidden 2880, ffn 2880, 64:8 heads, head_dim 64,
    # 128 routed experts top-4, rms 1e-5, rope theta 150000 + YaRN factor 32, swiglu_limit 7.0, vocab 201,088,
    # bos 199998, eos [200002,199999,200012], pad 199999; head_tensors: 687 tensors (MXFP4 type 39: 108, Q8_0
    # type 8: 146, F32 type 0: 433), context 131072; GGUF template 16,738 B sha256 a4c9919c... byte-identical to
    # official chat_template.jinja; tokenizer 0.23.3 wiki.test.raw == row llama-tokenize --no-bos 287,210/287,210
    # IDs (sha256 ebd24a5c...); add_bos/add_eos keys absent in GGUF (override add_bos=false). Reference = F16
    # (no BF16 published; 12-25 01:52Z ruling) : unsloth/gpt-oss-120b-GGUF@ff1a82da : gpt-oss-120b-F16.gguf
    # 65,369,017,728 B sha256 2d1f0298..., same reference file as st-bpw's #102 row; build-mb fork eaa35a3bc,
    # 16 x 512 wikitext-2, CPU -t 4, `-nr`/--no-repack (default CPU_REPACK 60.9 GB buffer exceeds the 67 GB RAM
    # window); R = F16 with GGML_CPU_BF16_ACT_F32=1 PPL 419.5826 +- 19.01144 (KLD base 1,640,943,508 B sha256
    # 43a99984...); F16-default self-control 100.000 % +- 0.000 (PASS, bit-identical class; KLD -0.000000, max
    # 0.000035); row MXFP4 vs R same top-1 83.897 % +- 0.576 (4,096 scored positions; 95 % Wilson 82.740-84.991;
    # value+SE 84.473 < 95), mean KLD 0.045374 +- 0.002158, max 2.083788, RMS dp 3.215 +- 0.337 %, PPL(Q)
    # 424.143801 vs base 419.583497 (ratio 1.010869 +- 0.007522). Raw wikitext arm (no chat template). Only
    # catalogue row gpt-oss-120b-mxfp-GGUF (llamacpp-hrx) resolves to this file; gpt-oss-120b-GGUF is unsloth
    # Q4_K_M (separately warned #4943) and gpt-oss-120b-mxfp4-1bit is non-text onebit untouched. Historical:
    # row was PARKED 12-19 under arm (a) golden 1/20 + 435 GiB exact-F32; this is the arm (b) measurement.
    "gpt-oss-120b-mxfp-GGUF": "below the 95 % same-top-1 bar: 83.9 % (16 x 512 wikitext-2, mean KLD 0.0454) "
                               "against the F16 reference gpt-oss-120b-F16.gguf (reference = F16, no BF16 published; "
                               "100.0 % F16 self-control) (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #21 measured 2026-12-26 on
    # unsloth/Nemotron-3-Nano-30B-A3B-GGUF@9ad8b366 : Nemotron-3-Nano-30B-A3B-UD-Q4_K_XL.gguf (22,833,947,424 B, sha256 627f5b04...):
    # official nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16@bf77c317 (ungated; no LICENSE file at rev 404 noted;
    # NemotronHForCausalLM/nemotron_h hybrid Mamba/attention MoE, 52 layers, hidden 2688, 32:2 heads head_dim 128,
    # 128 routed experts top6 + 1 shared, mamba heads 64/head_dim 64, ssm state 128, ffn 1856, moe_ffn 1856, shared 3712,
    # routed_scaling 2.5, vocab 131072, max_position 262144, rope_theta 10000, rms 1e-5, pad0/bos1/eos2, BF16; official
    # safetensors 13 shards 63,156,694,272 B); BF16 source same unsloth repo/rev shards Nemotron-3-Nano-30B-A3B-BF16-00001-of-00002.gguf
    # 49,921,121,952 B sha256 4d32424f... + -00002-of-00002.gguf 13,260,382,784 B sha256 1ef794f3...; official tokenizer
    # 0.23.3 wiki.test.raw = 304,410 ids == row and BF16 304,410/304,410 (no-BOS; add_bos false); GGUF header
    # nemotron_h_moe 52 blocks/401 tensors (32:2 attention, 128 experts top6 + shared1, mamba heads 64, vocab 131072,
    # context_length 1,048,576 in GGUF vs official max_position 262,144 noted); build-mb fork eaa35a3bc, 16 x 512
    # wikitext-2, CPU -t 4, add_bos false; same top-1 93.162 % +- 0.395 (4,096 scored positions; 95 % Wilson
    # 92.350-93.897), mean KLD 0.021363 +- 0.000679, max 1.185205, RMS dp 3.861 +- 0.155 %, PPL(Q) 8.828466 vs base
    # 8.844388 (ratio 0.998200 +- 0.003807); BF16-default control 98.431 % +- 0.195 PASS (KLD 0.001718 +- 0.000094,
    # max 0.178348). Same file served by catalogue row Nemotron-3-Nano-30B-A3B-GGUF (recipe llamacpp-hrx);
    # Nemotron-3-Nano-30B-A3B-1bit is onebit/non-text (untouched); no separate HRX/Loom row for this file.
    "Nemotron-3-Nano-30B-A3B-GGUF": "below the 95 % same-top-1 bar: 93.2 % (16 x 512 wikitext-2, mean KLD 0.0214) "
                                    "against the F32-activation reference built from the BF16 "
                                    "unsloth/Nemotron-3-Nano-30B-A3B-GGUF; 98.4 % BF16-default control (engine#3847)",

    # engine#3847 #3741 arm (b) slice L row #17 measured 2026-12-26 on
    # unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF@b17cb02dd882d5b6ab62fc777ad2995f19668350 :
    # Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf (18,556,689,568 B, sha256 fadc3e5f...): official
    # Qwen/Qwen3-Coder-30B-A3B-Instruct@b2cff646eb4bb1d68355c01b18ae02e7cf42d120 checked (Qwen3MoeForCausalLM/
    # qwen3_moe coder, 48 layers, hidden 2048, ffn 5472, MoE ffn 768, 128 experts top-8, 32 heads / 4 KV,
    # head_dim 128, vocab 151936, ctx 262144, rope 1e7); BF16 source same repo/rev shards 49,655,154,016 B
    # sha256 c432d5b6... + 11,440,652,032 B sha256 cd36c4d1... (total 61,095,806,048 B); row GGUF qwen3moe
    # 579 tensors Q4_K 289/F32 241/Q6_K 49; BF16 shard1 471 tensors BF16 275/F32 196; official tokenizer 0.23.3
    # wiki.test.raw (sha 173c87a5...) = 299,078 ids == row and BF16 llama-tokenize --no-bos 299,078/299,078;
    # build-mb instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4, add_bos false override; R PPL
    # 10.8077 +- 0.52341 (KLD base 1,239,863,188 B sha256 2a387edd..., tokens equal official 8192); BF16-default
    # control 99.020 % +- 0.154 (mean KLD 0.000806 +- 0.000047, max 0.078793, RMS dp 0.783 +- 0.055 %, PPL
    # ratio 0.997914 +- 0.000885) PASS; row vs R same top-1 93.358 % +- 0.390 (3,809/4,080; 95 % Wilson
    # 92.552-94.082; value+SE 93.748 < 95), mean KLD 0.023043 +- 0.000820, max 1.382275, RMS dp 4.273 +- 0.158 %,
    # PPL(Q) 11.014022 vs base 10.807656 (ratio 1.019094 +- 0.004742). Only catalogue row
    # Qwen3-Coder-30B-A3B-Instruct-GGUF (llamacpp) resolves to this file; -Loom is ggml-org Q4_K_M another file
    # untouched; -1bit non-text untouched.
    "Qwen3-Coder-30B-A3B-Instruct-GGUF": "below the 95 % same-top-1 bar: 93.4 % (16 x 512 wikitext-2, "
                                        "mean KLD 0.0230) against the method-B F32-activation reference built "
                                        "from the BF16 unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF; "
                                        "99.0 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice L rows #19+#20 measured 2026-12-26 on
    # unsloth/gemma-4-31B-it-GGUF@c1ac76e99d5513b141e8adde7288b85c3f9c32ec : gemma-4-31B-it-Q4_K_M.gguf
    # (18,323,733,440 B, sha256 38bd64c8...): official google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475
    # checked (Gemma4ForConditionalGeneration/gemma4, 60 text layers, hidden 5376, ffn 21504, 32 heads / KV list
    # 60, key/value 512 (SWA 256), vocab 262144, ctx 262144, softcap 30, rope 1e6); BF16 source same repo/rev
    # shards 49,950,156,960 B sha256 9aa27a4f... + 11,463,033,568 B sha256 eca90838... (total 61,413,190,528 B);
    # row GGUF gemma4 60 blocks, 833 tensors F32 422/Q4_K 356/Q6_K 55; BF16 shard1 673 tensors BF16 349/F32 324;
    # official tokenizer 0.23.3 wiki.test.raw (sha 173c87a5...) = 295,215 ids == row and BF16 llama-tokenize
    # --no-bos 295,215/295,215; raw WikiText invalid for Gemma-4 family (row 7 proof 8076322646) -> template-aware
    # rendered chat 4x512 corpus (row template 845f1ee4... identical row 7, corpus sha 86cc360b..., meta
    # d4e00547..., expected tokens sha c1f67e19..., 1,020 scored positions) with own build-mb-parse fork eaa35a3bc
    # + common_tokenize(false,true) patch; R PPL 28.5203 +- 4.81019 (KLD base 534,790,132 B sha256 33ad0560...,
    # tokens 2048/2048 equal expected); BF16-default control 99.902 % +- 0.098 (mean KLD 0.000107 +- 0.000036,
    # max 0.034245, RMS dp 0.479 +- 0.138 %, PPL ratio 1.000564 +- 0.001127) PASS; row vs R same top-1
    # 95.196 % +- 0.670 (971/1,020; 95 % Wilson 93.706-96.347; value-SE 94.526 < 95 under slice 1-SE rule as
    # XL#93/row 7; value+SE 95.866 > 95 noted transparently), mean KLD 0.051716 +- 0.007554, max 5.387892,
    # RMS dp 6.643 +- 0.856 %, PPL(Q) 27.928824 vs base 28.520357 (ratio 0.979259 +- 0.021312). Rows
    # Gemma-4-31B-it-GGUF, Gemma-4-31B-it-MTP-GGUF and gemma-4-31B-it-Loom all resolve to this file
    # (one measurement covers all three).
    "Gemma-4-31B-it-GGUF": "below the 95 % same-top-1 bar: 95.2 % (4 x 512 rendered chat corpus, mean KLD "
                            "0.0517, value-SE 94.5 < 95) against the method-B F32-activation reference built "
                            "from the BF16 unsloth/gemma-4-31B-it-GGUF with build-mb-parse (eaa35a3bc + "
                            "parse_special, add_special=false); 99.9 % BF16-default control (engine#3847)",
    "Gemma-4-31B-it-MTP-GGUF": "below the 95 % same-top-1 bar: 95.2 % (4 x 512 rendered chat corpus, mean KLD "
                                "0.0517, value-SE 94.5 < 95) against the method-B F32-activation reference built "
                                "from the BF16 unsloth/gemma-4-31B-it-GGUF with build-mb-parse (eaa35a3bc + "
                                "parse_special, add_special=false); 99.9 % BF16-default control (engine#3847)",
    "gemma-4-31B-it-Loom": "below the 95 % same-top-1 bar: 95.2 % (4 x 512 rendered chat corpus, mean KLD "
                           "0.0517, value-SE 94.5 < 95) against the method-B F32-activation reference built "
                           "from the BF16 unsloth/gemma-4-31B-it-GGUF with build-mb-parse (eaa35a3bc + "
                           "parse_special, add_special=false); 99.9 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #24 measured 2026-12-26 on
    # IFM/K2-Horizon-32B-GGUF@8e8e7665875e07e2b6bc059b042c701ecac94a59 : K2-Horizon-32B-Q4_K_M.gguf
    # (21,075,778,656 B, sha256 a7736a63...): official IFM/K2-Horizon-32B@9ab212bfa8bb1861198e3085637dd166e614a538
    # (ungated apache-2.0, LICENSE 11,395 B sha 64523301...) K2HorizonForCausalLM/k2_horizon dense 64 layers, hidden 5120,
    # 64 attention / 8 KV heads, head_dim 128, intermediate 26624, vocab 250624, max_position 524288, rope_theta 1e7,
    # rms_norm_eps 1e-6, bos 0/eos 1, BF16; official safetensors 64 shards checked; README/chat_template/tokenizer.json
    # 29,197,477 B sha 2fa69519...; BF16 source same GGUF repo/rev K2-Horizon-32B-BF16.gguf 69,571,404,896 B sha256
    # 25ae8265...; official tokenizer 0.23.3 wiki.test.raw = 281,810 ids == row and BF16 281,810/281,810 (no-BOS);
    # build-mb fork eaa35a3bc, 16 x 512 wikitext-2, CPU -t 4, add_bos false override; same top-1 92.525 % +- 0.412
    # (4,096 scored positions; 95 % Wilson 91.684-93.295), mean KLD 0.028508 +- 0.000909, max 1.617157, RMS dp
    # 4.824 +- 0.198 %, PPL(Q) 7.785955 vs base 7.638495 (ratio 1.019305 +- 0.004445); BF16-default control 99.828 %
    # +- 0.065 PASS (KLD 0.000040 +- 0.000003, max 0.008371). Same file served by K2-Horizon-32B-GGUF (llamacpp) and
    # K2-Horizon-32B-HRX (llamacpp-hrx); K2-Horizon-32B-1bit onebit/non-text untouched; no Loom row for file.
    "K2-Horizon-32B-GGUF": "below the 95 % same-top-1 bar: 92.5 % (16 x 512 wikitext-2, mean KLD 0.0285) "
                            "against the F32-activation reference built from the BF16 IFM/K2-Horizon-32B-GGUF; "
                            "99.8 % BF16-default control (engine#3847)",
    "K2-Horizon-32B-HRX": "below the 95 % same-top-1 bar: 92.5 % (16 x 512 wikitext-2, mean KLD 0.0285) "
                           "against the F32-activation reference built from the BF16 IFM/K2-Horizon-32B-GGUF; "
                           "99.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice XL row #97 measured 2026-12-26 on
    # unsloth/Qwen3-Coder-Next-GGUF@ce09c67b53bc8739eef83fe67b2f5d293c270632 : Qwen3-Coder-Next-MXFP4_MOE.gguf
    # (48,033,779,712 B, sha256 bf0d98f2...): official Qwen/Qwen3-Coder-Next@a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb
    # checked (apache-2.0; Qwen3NextForCausalLM/qwen3next, 48 layers, hidden 2048, 16 Q / 2 KV, head_dim 256,
    # 512 experts top-10, moe/shared intermediate 512, ffn 5120, vocab 151936, ctx 262144, non-thinking, no MTP or
    # vision config); BF16 reference 4 shards 159,458,415,168 B (sha256 4bc6d059.../f3258410.../83b2f953.../
    # 89280f8d...); official tokenizer raw wiki.test.raw = 299,078 ids (comma sha eed91a9e...) == BF16 and row
    # llama-tokenize --ids --no-bos 299,078/299,078; raw wikitext arm (no chat template); embedded template 6055 B
    # sha 7fe13683... differs official 6068 B sha c79a8330... (recorded, not used). Reference = method-B BF16 + F32
    # activation on fork ecca4a7ff CPU MoE streamer, 16 x 512 wikitext-2, CPU -t 4, add_bos false, -b 8 -ub 8
    # (streamer max batch 8) with local LD_PRELOAD no_prefetch shim disclosed (as-shipped --load-mode mmap
    # MAP_POPULATE prefetches all 159 GB on this non-lazy arch; no numeric/fork change): R PPL 5.8952 +- 0.25783,
    # KLD base 1,239,863,188 B sha256 2ca883f0..., 2403 s, peak RSS 26.98 GiB; BF16-default control (GGML_CPU_BF16_ACT_F32
    # unset) same top-1 95.980 % +- 0.308 PASS by 1 SE (mean KLD 0.012625 +- 0.000565, max 0.723221, RMS dp
    # 3.888 +- 0.164 %, PPL ratio 1.000673 +- 0.003502, 2276 s, peak RSS 26.87 GiB); row vs R streamed CPU b8
    # F32-activation same top-1 86.667 % +- 0.532 (4,096 positions; 95 % Wilson 85.6-87.7 %; value-SE 86.135 < 95;
    # value+SE 87.199 < 95), mean KLD 0.152294 +- 0.005525, max 5.259359, RMS dp 12.892 +- 0.390 %, PPL(Q)
    # 6.146798 +- 0.272454 vs base 5.895191 +- 0.257827 (ratio 1.042680 +- 0.012576), 1105 s, peak RSS 9.29 GiB;
    # proof engine#3847 comment 8102760127. Only catalogue row Qwen3-Coder-Next-GGUF (llamacpp-hrx, MXFP4_MOE row)
    # resolves to this file; Qwen3-Coder-Next-1bit is non-text untouched; no separate HRX row.
    "Qwen3-Coder-Next-GGUF": "below the 95 % same-top-1 bar: 86.7 % (16 x 512 wikitext-2, mean KLD 0.1523) "
                              "against the BF16 reference built from Qwen/Qwen3-Coder-Next via CPU streaming; "
                              "96.0 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice XL row #98 measured 2026-12-26 on
    # unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF@6688872b7a4e5eb8a121ceea08009530a024ba1d :
    # Qwen3-Next-80B-A3B-Instruct-UD-Q4_K_XL.gguf (46,067,137,312 B, sha256 49e554f9...): official
    # Qwen/Qwen3-Next-80B-A3B-Instruct@9c7f2fbe84465e40164a94cc16cd30b6999b0cc7 checked (apache-2.0;
    # Qwen3NextForCausalLM/qwen3_next, 48L, hidden 2048, 16 Q / 2 KV, head_dim 256, GDN 16 QK / 32 V,
    # 512 experts top-10 + shared1, moe/shared intermediate 512, ffn 5120, vocab 151936, ctx 262144,
    # rope_theta 1e7, non-thinking, no nextn/MTP key, no custom modeling .py); BF16 reference 4 shards
    # 159,458,215,232 B (22e94460.../ef9b9061.../f22722d3.../8ccd8d66...); official tokenizer raw
    # wiki.test.raw = 299,078 ids (comma sha eed91a9e...) == BF16 and row llama-tokenize --ids --no-bos
    # 299,078/299,078; raw wikitext arm; embedded chat_template 2630 B sha 64f85b19... exact match official.
    # Reference = method-B BF16 + F32 activation on exact fork ecca4a7ff CPU MoE streamer, 16 x 512
    # wikitext-2, CPU -t 4, add_bos false, -b 8 -ub 8 (streamer max batch 8) with local LD_PRELOAD
    # no_prefetch shim disclosed (as-shipped --load-mode mmap MAP_POPULATE prefetches all 159 GB on this
    # non-lazy arch; no numeric/fork change): R PPL 4.0539 +- 0.14399, KLD base 1,239,863,188 B sha256
    # d6b3ed48..., 2451 s / 40.85 min, peak RSS 27.02 GiB; BF16-default control (GGML_CPU_BF16_ACT_F32
    # unset) same top-1 98.750 % +- 0.174 PASS (mean KLD 0.001633 +- 0.000144, max 0.389892, RMS dp
    # 1.529 +- 0.084 %, PPL ratio 0.998891 +- 0.000904, 3017 s / 50.28 min, peak RSS 26.87 GiB); row vs R
    # streamed CPU b8 F32-activation same top-1 93.235 % +- 0.393 (4,096 positions; 95 % Wilson
    # 92.4-94.0 %; value-SE 92.842 < 95; value+SE 93.628 < 95), mean KLD 0.033365 +- 0.001368, max
    # 1.374894, RMS dp 7.397 +- 0.264 %, PPL(Q) 4.258594 +- 0.152584 vs base 4.053861 +- 0.143992
    # (ratio 1.050503 +- 0.004891), 706 s / 11.77 min, peak RSS 8.31 GiB, slots 6620.0 MiB; proof
    # engine#3847 comment 8108126376. Only catalogue row Qwen3-Next-80B-A3B-Instruct-GGUF
    # (llamacpp-hrx, UD-Q4_K_XL row) resolves to this file.
    "Qwen3-Next-80B-A3B-Instruct-GGUF": "below the 95 % same-top-1 bar: 93.2 % (16 x 512 wikitext-2, "
                                        "mean KLD 0.0334) against the BF16 reference built from "
                                        "Qwen/Qwen3-Next-80B-A3B-Instruct via CPU streaming; "
                                        "98.8 % BF16-default control (engine#3847)",
    # engine#3847 #3741 arm (b) slice L row #23 measured 2026-12-26 on
    # Qwen/Qwen2.5-Coder-32B-Instruct-GGUF@9d3053fce650 : qwen2.5-coder-32b-instruct-q4_k_m-00001..00003-of-00003.gguf
    # (3 shards 7,990,120,512 + 7,943,826,304 + 3,917,389,312 = 19,851,336,128 B; sha256 0a9145d2... /
    # de1e27aa... / 4d893bec...): official Qwen/Qwen2.5-Coder-32B-Instruct@381fc969f78efac66bc87ff7ddeadb7e73c218a7
    # (ungated apache-2.0) checked; Qwen2ForCausalLM/qwen2 64L, hidden 5120, 40 heads / 8 KV, ffn 27648,
    # vocab 152064, ctx 32768, rope 1e7, bf16; official BF16 safetensors 14 shards 65,527,841,688 B checked
    # (771/771 tensors BF16; index metadata total_size 65,527,752,704 differs by 88,984 B, recorded; worklist
    # prior 65,527,904,936 differs by 63,248 B). Reference = BF16 GGUF converted with fork eaa35a3bc
    # convert_hf_to_gguf.py --outtype bf16: 65,535,970,144 B sha256 eee892dd... (771 tensors, arch qwen2, 64
    # blocks, hidden 5120, 40:8, ffn 27648, ctx 32768, add_bos false, add_eos false). Official tokenizer 0.23.3
    # wiki.test.raw = 299,078 ids == row and BF16 llama-tokenize 299,078/299,078 (sha 08798958...). build-mb
    # instrument (fork eaa35a3bc), 16 x 512 wikitext-2, CPU -t 4, add_bos false override; R PPL 7.4234 +- 0.30811
    # (KLD base 1,240,907,668 B sha256 5b008087...); BF16-default control 99.804 % +- 0.069 PASS (mean KLD
    # 0.000019 +- 0.000001, max 0.001132, RMS dp 0.132 +- 0.007 %, PPL ratio 0.999971 +- 0.000112); row vs R
    # same top-1 93.775 % +- 0.378 (4,096 scored positions; 95 % Wilson 92.993-94.475; value+SE 94.153 < 95),
    # mean KLD 0.018138 +- 0.000541, max 0.648452, RMS dp 3.916 +- 0.150 %, PPL(Q) 7.670621 vs base 7.423401
    # (ratio 1.033303 +- 0.003789). Raw wikitext arm (no chat template). Only catalogue row
    # Qwen2.5-Coder-32B-Instruct-GGUF (llamacpp, 3-shard q4_k_m) resolves to this file set; the HRX row uses the
    # separate single-file qwen2.5-coder-32b-instruct-q4_k_m.gguf 19,851,335,872 B sha256 4d64b316... (untouched)
    # and the 1bit row is non-text untouched.
    "Qwen2.5-Coder-32B-Instruct-GGUF": "below the 95 % same-top-1 bar: 93.8 % (16 x 512 wikitext-2, mean KLD 0.0181) "
                                       "against the BF16 reference built from Qwen/Qwen2.5-Coder-32B-Instruct; "
                                       "99.8 % BF16-default control (engine#3847)",
}

def apply_quality_note(entry, model_id):
    """Append a catalogue row's below-bar warning once, on every recipe (not only non-text rows)."""
    note = ENTRY_QUALITY_NOTES.get(model_id)
    if note and note not in (entry.get("detail") or ""):
        entry["detail"] = f"{entry['detail']}; {note}" if entry.get("detail") else note
    return entry


# Rows whose same-top-1 met the 95 % bar within 1 SE under cl-closer's interim rule
# (value-1SE < 95 <= value+1SE). Kept separate from ENTRY_QUALITY_NOTES so the owner's bar ruling can move
# them in one edit; they are NOT appended to catalogue details until that ruling. Values are teacher-forced
# against AMD's own Ryzen AI 1.9 runtime (engine#3847; table 7991167990 + pi-npuload row comments).
AT_THE_BAR_ROWS = {
    "Mistral-7B-Instruct-v0.2-NPU": "95.164 ± 0.585 pp, 1,279/1,344, 95 % CI 94.017-96.311 %; teacher-forced against AMD's own 1.9 runtime (engine#3847)",
    "Mistral-7B-Instruct-v0.3-NPU": "95.015 ± 0.594 pp, 1,277/1,344, 95 % CI 93.851-96.178 %; teacher-forced against AMD's own 1.9 runtime (engine#3847)",
    "Llama-3.2-3B-Instruct-NPU": "95.312 ± 0.577 pp, 1,281/1,344, 95 % CI 94.182-96.443 %; teacher-forced against AMD's own 1.9 runtime (engine#3847)",
    "Llama-3.2-3B-NPU": "95.164 ± 0.585 pp, 1,279/1,344, 95 % CI 94.017-96.311 %; teacher-forced against AMD's own 1.9 runtime (engine#3847)",
}

STATUSES = ("supported", "arch-not-accepted", "no-gguf", "non-text", "fetch-failed")

# A 1/2-bit checkpoint's failure mode is the quant, not the arch (issue: Bonsai Q1_0). The tensor pass
# is implied by these names so the report cannot say `supported` for a file whose tensors we cannot read.
LOW_BIT = re.compile(r"(?<![A-Za-z0-9])(Q1|Q2|IQ1|TQ1|TQ2|PTQ1|PQ2|MXFP4|NVFP4)(?![A-Za-z0-9])", re.I)

# GGUF value types: everything but string (8) and array (9) is a fixed width.
_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
# Header windows tried in order. `general.architecture` is the first key in practice, so 64 KiB answers
# the classification; the larger windows exist for the KV block of a file that carries a tokenizer's
# metadata (Bonsai 8B: 5.9 MB) and for the tensor-type scan.
WINDOWS = (1 << 16, 1 << 20, 8 << 20, 32 << 20)


class FetchError(Exception):
    def __init__(self, url, code, detail):
        super().__init__(f"{code}: {detail}" if code else detail)
        self.url = url
        self.code = code
        self.detail = detail

    def why(self):
        return f"HTTP {self.code}" if self.code else self.detail


class Truncated(Exception):
    """The buffer ends inside the structure being parsed: ask for a bigger window."""


# ---------------------------------------------------------------------------------------------------
# GGUF header (v2/v3, little endian; v1 for old files)

def _u32(b, o):
    if o + 4 > len(b):
        raise Truncated(o)
    return struct.unpack_from("<I", b, o)[0], o + 4


def _u64(b, o):
    if o + 8 > len(b):
        raise Truncated(o)
    return struct.unpack_from("<Q", b, o)[0], o + 8


def _bytes(b, o, n):
    if o + n > len(b):
        raise Truncated(o)
    return b[o:o + n], o + n


def _string(b, o):
    n, o = _u64(b, o)
    if n > (1 << 24):
        raise ValueError(f"string length {n} is not a GGUF key")
    raw, o = _bytes(b, o, n)
    return raw.decode("utf-8", "replace"), o


def _skip(b, o, t):
    if t == 8:                      # string
        return _string(b, o)[1]
    if t == 9:                      # array: element type, count, elements
        at, o = _u32(b, o)
        n, o = _u64(b, o)
        if n > (1 << 26):
            raise ValueError(f"array of {n} is not a GGUF value")
        if at not in _SCALAR and at != 8:
            raise ValueError(f"array element type {at}")
        for _ in range(n):
            o = _skip(b, o, at)
        return o
    if t not in _SCALAR:
        raise ValueError(f"value type {t}")
    return _bytes(b, o, _SCALAR[t])[1]


def gguf_kv(buf):
    """(kv, offset after the KV block) for a GGUF header window `buf`.

    Only scalars and strings are materialised; arrays are walked and dropped. Raises Truncated when
    the window ends inside the block, which is the caller's cue to fetch more.
    """
    if len(buf) < 8 or buf[:4] != b"GGUF":
        raise ValueError("not a GGUF (magic %r)" % (buf[:4],))
    version = struct.unpack_from("<I", buf, 4)[0]
    if version == 1:
        nt, o = _u32(buf, 8)
        nkv, o = _u32(buf, o)
    elif version in (2, 3):
        nt, o = _u64(buf, 8)
        nkv, o = _u64(buf, o)
    else:
        raise ValueError(f"GGUF version {version}")
    if nkv > (1 << 20):
        raise ValueError(f"{nkv} metadata keys")
    kv = {}
    truncated = False
    for _ in range(nkv):
        try:
            k, o = _string(buf, o)
            t, o = _u32(buf, o)
            if t == 8:
                v, o = _string(buf, o)
            elif t == 9:
                o = _skip(buf, o, t)
                v = "<array>"
            elif t == 4:
                v, o = _u32(buf, o)
            elif t == 5:
                v, o = struct.unpack_from("<i", buf, o)[0], o + 4
            elif t == 10:
                v, o = _u64(buf, o)
            elif t == 11:
                v, o = struct.unpack_from("<q", buf, o)[0], o + 8
            elif t in _SCALAR:
                raw, o = _bytes(buf, o, _SCALAR[t])
                v = raw[0] if len(raw) == 1 else raw.hex()
            else:
                raise ValueError(f"value type {t}")
        except (Truncated, struct.error):
            # The window ends inside the block. What was parsed before it is still true -- and
            # `general.architecture` is the first key in every GGUF this tool reads.
            truncated = True
            o = None
            break
        kv[k] = v
    return {"version": version, "tensors": nt, "kv_count": nkv, "kv": kv, "truncated": truncated}, o


def gguf_tensor_types(buf, o, nt):
    """Counter of tensor type ids, or None when the window does not reach the tensor table."""
    if nt > (1 << 22):
        raise ValueError(f"{nt} tensors")
    types = {}
    try:
        for _ in range(nt):
            _, o = _string(buf, o)
            nd, o = _u32(buf, o)
            if nd > 8:
                raise ValueError(f"{nd} dimensions")
            _, o = _bytes(buf, o, 8 * nd)
            t, o = _u32(buf, o)
            _, o = _bytes(buf, o, 8)
            types[t] = types.get(t, 0) + 1
    except Truncated:
        return None
    return {str(k): v for k, v in sorted(types.items())}


# ---------------------------------------------------------------------------------------------------
# The registry: which GGUF architectures our llama.cpp builds a model for

def accepted_archs(path=REGISTRY):
    d = json.loads(pathlib.Path(path).read_text())
    hrx = set(d["gguf_architectures"]["hrx"])
    gguf_of = {}
    for cls, v in d["architectures"].items():
        if "hrx" in (v.get("backends") or []):
            gguf_of.setdefault(v["gguf"], []).append(cls)
    return hrx, gguf_of


# ---------------------------------------------------------------------------------------------------
# Network with a cache under the repository

class Fetcher:
    """GET with an on-disk cache, a minimum interval between requests and no secret in any message.

    Bodies go through `_store`; every request is recorded in `index.json` so `--check`/`--offline` can
    report the HTTP code a failed entry got instead of an empty answer.
    """

    def __init__(self, cache=CACHE, offline=False, min_interval=0.25, timeout=45, verbose=False):
        self.cache = pathlib.Path(cache)
        self.offline = offline
        self.min_interval = max(0.0, min_interval)
        self.timeout = timeout
        self.verbose = verbose
        self._last = 0.0
        self.hits = 0
        self.misses = 0
        self.index_path = self.cache / "index.json"
        self.index = self._load_index()

    def _load_index(self):
        try:
            return json.loads(self.index_path.read_text())
        except (OSError, ValueError):
            return {}

    def _save_index(self):
        self.cache.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.index, indent=1, sort_keys=True))
        tmp.replace(self.index_path)

    def _key(self, url):
        return hashlib.sha1(url.encode()).hexdigest()

    def _path(self, url):
        return self.cache / "http" / (self._key(url) + ".body")

    @staticmethod
    def _ckey(url, headers):
        """The cache key: the URL AND the Range. Keying on the URL alone made a 64 KiB probe stand in
        for every larger window of the same file -- the header then read as truncated while the bytes
        said otherwise (found on Bonsai-8B, whose KV block is 5.9 MB)."""
        rng = (headers or {}).get("Range") or ""
        return url + ("#range=" + rng if rng else "")

    def _throttle(self):
        if self.offline:
            return
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def _request(self, url, headers):
        h = {"User-Agent": "engine-lemonade-coverage/1 (1bit-MONSTER/engine)"}
        h.update(headers or {})
        token = os.environ.get("HF_TOKEN")
        if token and "huggingface.co" in url and "Authorization" not in h:
            h["Authorization"] = "Bearer " + token  # never printed, never cached
        req = urllib.request.Request(url, headers=h)
        last = None
        for attempt in range(3):
            self._throttle()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as f:
                    return f.status, f.read()
            except urllib.error.HTTPError as e:
                body = b""
                try:
                    body = e.read()[:400]
                except Exception:
                    # the body is only the message's tail: a truncated or reset error stream leaves
                    # it empty and the HTTP code (below) still decides the verdict
                    pass
                if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    last = FetchError(url, e.code, body.decode("utf-8", "replace").strip()[:200])
                    continue
                raise FetchError(url, e.code, body.decode("utf-8", "replace").strip()[:200] or e.reason)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last = FetchError(url, None, f"{type(e).__name__}: {getattr(e, 'reason', e)}")
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise last
        raise last

    def get(self, url, headers=None, refresh=False):
        """(status, bytes). On a cache hit neither the network nor the throttle is touched."""
        ck = self._ckey(url, headers)
        p = self._path(ck)
        meta = self.index.get(ck)
        if p.exists() and meta and not refresh:
            self.hits += 1
            return meta.get("status", 200), p.read_bytes()
        if self.offline:
            self.misses += 1
            raise FetchError(url, None, "not in the cache (--offline)")
        status, body = self._request(url, headers)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
        self.index[ck] = {"status": status, "bytes": len(body), "at": int(time.time()),
                          "url": url, "range": (headers or {}).get("Range") or "",
                          "path": str(p.relative_to(self.cache))}
        self._save_index()
        self.misses += 1
        if self.verbose:
            print(f"  fetched {url} ({status}, {len(body)} B)", file=sys.stderr)
        return status, body

    def get_json(self, url, refresh=False):
        _, body = self.get(url, headers={"Accept": "application/json"}, refresh=refresh)
        try:
            return json.loads(body)
        except ValueError:
            raise FetchError(url, None, "not JSON")


def github_catalogue_pin(fetcher, refresh=False):
    url = f"{GH_API}/repos/{CATALOGUE_REPO}/commits?path={CATALOGUE_PATH}&per_page=1"
    d = fetcher.get_json(url, refresh=refresh)
    if not d:
        raise FetchError(url, None, "no commits for the catalogue path")
    return d[0]["sha"]


def catalogue_at(fetcher, sha, refresh=False):
    url = f"https://raw.githubusercontent.com/{CATALOGUE_REPO}/{sha}/{CATALOGUE_PATH}"
    _, body = fetcher.get(url, refresh=refresh)
    try:
        return json.loads(body)
    except ValueError:
        raise FetchError(url, None, "catalogue is not JSON")


def hf_listing(fetcher, repo, revision=None, refresh=False):
    """(sha, [rfilename]) for an HF repo, at `revision` (a sha) or its HEAD."""
    url = f"{HF_API}/{repo}"
    if revision:
        url += f"/revision/{revision}"
    url += "?blobs=true"
    d = fetcher.get_json(url, refresh=refresh)
    return d.get("sha") or revision, [s["rfilename"] for s in d.get("siblings", [])]


def hf_file(fetcher, repo, revision, path, refresh=False):
    url = f"{HF_RESOLVE}/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"
    _, body = fetcher.get(url, refresh=refresh)
    return body


def hf_range(fetcher, repo, revision, path, n, refresh=False):
    """First `n` bytes of a file. A 206 or 200 both answer; a 416 (a tiny file) is re-asked whole."""
    url = f"{HF_RESOLVE}/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"
    try:
        _, body = fetcher.get(url, headers={"Range": f"bytes=0-{n - 1}"}, refresh=refresh)
    except FetchError as e:
        if e.code != 416:
            raise
        _, body = fetcher.get(url, refresh=refresh)
    return body


def read_header(fetcher, repo, revision, path, tensors=False, refresh=False):
    """Parse as much of a GGUF header as needed, growing the window only when the KV block demands it.

    Returns {arch, name, file_type, tensors, bytes, truncated}. Never raises for a file that is not a
    GGUF: the caller classifies that as fetch-failed with the reason.
    """
    key = f"{repo}@{revision}:{path}"
    cachep = fetcher.cache / "headers.json"
    try:
        cache = json.loads(cachep.read_text())
    except (OSError, ValueError):
        cache = {}
    if not refresh and key in cache and (not tensors or cache[key].get("tensors")):
        fetcher.hits += 1
        return cache[key]
    out = {"repo": repo, "revision": revision, "path": path, "arch": "", "name": "", "file_type": None,
           "tensors": None, "bytes": 0, "truncated": False, "error": ""}
    last = None
    for n in WINDOWS:
        try:
            buf = hf_range(fetcher, repo, revision, path, n, refresh=refresh)
        except FetchError as e:
            out["error"] = e.why()
            last = e
            break
        out["bytes"] = len(buf)
        try:
            head, off = gguf_kv(buf)
        except (Truncated, struct.error):
            if len(buf) < n:
                out["error"] = f"header truncated at {len(buf)} bytes"
                out["truncated"] = True
                break
            continue
        except ValueError as e:
            out["error"] = f"header unreadable: {e}"
            break
        kv = head["kv"]
        # A truncated window is enough for the arch (the first key) and not for the tensor table.
        if head["truncated"] and ((not kv.get("general.architecture")) or tensors) and len(buf) == n:
            if n != WINDOWS[-1] and len(buf) >= n:
                continue
            out["truncated"] = True
        out["arch"] = str(kv.get("general.architecture", "") or "")
        out["name"] = str(kv.get("general.name", "") or "")
        ft = kv.get("general.file_type")
        out["file_type"] = ft if isinstance(ft, int) else None
        if tensors and off is not None:
            out["tensors"] = gguf_tensor_types(buf, off, head["tensors"])
            if out["tensors"] is None:
                out["truncated"] = True
        break
    if out["error"] and last is None and not out["truncated"]:
        out["error"] = "header unreadable"
    try:
        fetcher.cache.mkdir(parents=True, exist_ok=True)
        cache[key] = out
        cachep.write_text(json.dumps(cache, indent=1, sort_keys=True))
    except OSError:
        # the cache is an optimisation, never the answer: a read-only tree or a full disk leaves this
        # run uncached and the caller still gets the resolved entry
        pass
    return out


# ---------------------------------------------------------------------------------------------------
# Entry -> file

def split_checkpoint(spec):
    """`repo:file.gguf` / `repo:QUANT` / `repo` -> (repo, wanted-or-None)."""
    spec = (spec or "").strip()
    if ":" in spec:
        repo, wanted = spec.split(":", 1)
        return repo.strip(), (wanted.strip() or None)
    return spec, None


def pick_gguf(names, wanted=None):
    """The file an entry means, from a repo's listing.

    `wanted` is a path or a quant tag. Exact path, then basename, then a stem carrying the quant, then
    the root, then `parameter/`, then `program/`, then anything -- and `mmproj-*` is never a candidate
    for the text model. Returns None when the repo holds no .gguf at all.
    """
    ggufs = [n for n in names if n.lower().endswith(".gguf")]
    if not ggufs:
        return None
    if wanted and wanted.lower().endswith(".gguf"):
        for n in ggufs:
            if n == wanted or n.split("/")[-1] == wanted.split("/")[-1]:
                return n
        if wants_quant(wanted):
            return next((n for n in ggufs if _stem_has_quant(n, _quant_of(wanted))), None)
        return None
    if wanted:
        q = _quant_of(wanted)
        hit = next((n for n in ggufs if _stem_has_quant(n, q)), None)
        if hit:
            return hit
        # A named file/quant that the repo does not carry is NOT a licence to serve a different quant:
        # `Muse-Glimmer-30B:UD-Q4_K_XL` silently became the Q8_0 file before this returned None.
        return None
    text = [n for n in ggufs if not n.split("/")[-1].lower().startswith("mmproj")]
    pool = text or ggufs
    for prefix in ("", "parameter/", "program/"):
        root = [n for n in pool if "/" not in n[len(prefix):] and n.startswith(prefix)]
        if root:
            return sorted(root)[0]
    return sorted(pool)[0]


def wants_quant(name):
    return bool(_quant_of(name))


def _quant_of(name):
    m = re.search(r"(UD[-_]?)?(IQ\d+_[A-Z]+|Q\d+_K_[A-Z]+|Q\d+_\d|Q\d+_K|BF16|F16|F32|MXFP4|NVFP4|PTQ1_0)", name, re.I)
    return m.group(0).upper() if m else ""


def _stem_has_quant(name, quant):
    if not quant:
        return False
    stem = name.split("/")[-1]
    if stem.endswith(".gguf"):
        stem = stem[:-5]
    up = re.sub(r"[-_.]", "_", stem.upper())
    q = re.sub(r"[-_.]", "_", quant.upper()).strip("_")
    # `UD-Q4_K_XL` and `Q4_K_XL` name the same quant; the unpacked-dynamic prefix is a packaging tag.
    for cand in (q, q[3:] if q.startswith("UD_") else ""):
        if cand and (cand in up or up.endswith(cand)):
            return True
    return False


def resolve_loom(fetcher, card, refresh=False):
    """(repo, revision, path, wanted) for the text checkpoint a Loom card binds, or a reason string.

    The card's `model.json` is the contract: `variants.<v>.services.<s>.parameters.model.files[]` names
    `parameter/<file>.gguf` with `origin: @checkpoint/<file>.gguf`, and `origins.checkpoint` names the
    HF repository + revision. A card that carries its own GGUF (some do) is served from the card itself:
    its own file is the answer when model.json is absent or names no `@checkpoint` file.
    """
    try:
        sha, names = hf_listing(fetcher, card, refresh=refresh)
    except FetchError as e:
        return None, f"{card} listing: {e.why()}"
    # 1. a GGUF the card itself carries: served from the card, and then model.json is not the contract
    own = pick_gguf([n for n in names if n.startswith("parameter/") or n.startswith("program/") or "/" not in n])
    if "model.json" not in names:
        if own:
            return (card, sha, own.rsplit("/", 1)[-1], own), None
        return None, f"{card} has {len(names)} files and no model.json ({_summarise(names)})"
    try:
        mj = json.loads(hf_file(fetcher, card, sha, "model.json", refresh=refresh))
    except (FetchError, ValueError) as e:
        return None, f"{card} model.json: {getattr(e, 'why', lambda: str(e))()}"
    origins = mj.get("origins") or {}
    files = []
    for variant in (mj.get("variants") or {}).values():
        for svc in (variant.get("services") or {}).values():
            for grp in (svc.get("parameters") or {}).values():
                files.extend(grp.get("files") or [])
    ck = None
    fallback = None
    for f in files:
        origin = str(f.get("origin") or "")
        path = str(f.get("path") or "")
        ref = re.match(r"@([A-Za-z0-9_.-]+)/", origin)
        if not ref or not path.lower().endswith(".gguf") or "mmproj" in path.lower():
            continue
        ns = ref.group(1)
        if ns in ("drafter", "draft", "mmproj"):
            continue          # an MTP/DFlash head or a projector: never the text model
        if not (origins.get(ns) or {}).get("repository"):
            continue
        if ns == "checkpoint":
            ck = f
            break
        if fallback is None:
            fallback = f
    ck = ck or fallback
    if ck is None and own:
        # the card carries the model: serve it from the card, at the revision listed
        return (card, sha, own.rsplit("/", 1)[-1], own), None
    if ck is None:
        what = _summarise(names)
        if any(n.lower().endswith(".gguf") for n in names):
            return None, f"{card} names no @checkpoint model file; it holds {what}"
        return None, f"{card} names no @checkpoint model file in model.json; the card holds {what}"
    ref = re.match(r"@([A-Za-z0-9_.-]+)/(.+)", str(ck["origin"]))
    if not ref:
        return None, f"{card}: origin {ck.get('origin')!r} is not @<namespace>/<path>"
    ns, origin = ref.group(1), ref.group(2)
    src = origins.get(ns) or {}
    repo, rev = src.get("repository"), src.get("revision")
    if not repo:
        return None, f"{card} model.json names {origin} but origins.{ns} has no repository"
    rev = rev or sha
    return (repo, rev, origin.split("/")[-1] if origin.startswith("@") else origin, origin), None


def _summarise(names):
    """What a repo actually holds, for a `no-gguf` detail: a compact shape, not a file dump."""
    if not names:
        return "no files"
    groups = {}
    for n in names:
        d = n.split("/")[0] if "/" in n else "(root)"
        groups[d] = groups.get(d, 0) + 1
    top = ", ".join(f"{k}: {v}" for k, v in sorted(groups.items())[:6])
    kinds = sorted({n.rsplit(".", 1)[-1].lower() for n in names if "." in n})
    return f"{len(names)} files [{top}] types: {', '.join(kinds[:8])}"


def resolve_entry(model_id, spec, fetcher, refresh=False):
    """{status, arch, file, repo, revision, file_type, detail} for one catalogue entry."""
    entry = {"id": model_id, "recipe": spec.get("recipe") or "", "status": "", "arch": "", "file": "",
             "repo": "", "revision": "", "file_type": None, "detail": ""}
    recipe = entry["recipe"]
    if recipe not in GGUF_RECIPES:
        entry["status"] = "non-text"
        note = NON_TEXT_NOTES.get(recipe)
        entry["detail"] = f"recipe {recipe} {note}" if note else f"recipe {recipe} does not serve a GGUF"
        return apply_quality_note(entry, model_id)
    checkpoint = spec.get("checkpoint") or ""
    if recipe == "loom" and checkpoint:
        # the catalogue's `checkpoint` for a Loom entry IS the card (`loom-fun/<owner>-<model>-loom`), and the
        # card is what registry/loom-community.json keys its #3158 gate verdict on. Keep it: the checkpoint
        # repo the row resolves to is a different id and cannot be joined to the registry.
        entry["card"] = checkpoint
    if not checkpoint and isinstance(spec.get("checkpoints"), dict):
        cps = spec["checkpoints"]
        # lemonade's other shape: {main, draft, mmproj}. `main` is the text model; the other two are a
        # drafter head and an image projector, and neither is what the entry serves.
        checkpoint = cps.get("main") or next(
            (v for k, v in sorted(cps.items()) if k not in ("draft", "drafter", "mmproj") and isinstance(v, str)), "")
        if checkpoint:
            return resolve_gguf(entry, checkpoint, fetcher, refresh)
    if not checkpoint:
        entry["status"] = "no-gguf"
        entry["detail"] = "no checkpoint field and no checkpoints.main"
        return entry
    return resolve_gguf(entry, checkpoint, fetcher, refresh)


def resolve_gguf(entry, checkpoint, fetcher, refresh=False):
    """Resolve one GGUF-naming checkpoint (a Loom card, or `repo:file`) to an arch verdict."""
    if entry["recipe"] == "loom":
        got, why = resolve_loom(fetcher, checkpoint, refresh=refresh)
        if got is None:
            entry["status"] = "fetch-failed" if str(why).startswith("HTTP") else "no-gguf"
            entry["detail"] = why
            return entry
        repo, revision, _, wanted = got
    else:
        repo, wanted = split_checkpoint(checkpoint)
        revision = None
    try:
        head_sha, names = hf_listing(fetcher, repo, revision, refresh=refresh)
    except FetchError as e:
        entry["status"] = "fetch-failed"
        entry["detail"] = f"{repo} listing: {e.why()}"
        entry["repo"] = repo
        return entry
    revision = revision or head_sha
    entry["repo"], entry["revision"] = repo, revision
    path = pick_gguf(names, wanted)
    if path is None:
        entry["status"] = "no-gguf"
        if wanted:
            entry["detail"] = (f"{repo}@{revision[:8]} holds no .gguf matching {wanted!r}; "
                               f"it holds {_summarise(names)}")
        else:
            entry["detail"] = f"{repo}@{revision[:8]} holds no .gguf; it holds {_summarise(names)}"
        return entry
    entry["file"] = f"{repo}@{revision[:8]}:{path}"
    try:
        hdr = read_header(fetcher, repo, revision, path, tensors=bool(LOW_BIT.search(path)), refresh=refresh)
    except FetchError as e:
        entry["status"] = "fetch-failed"
        entry["detail"] = f"{path}: {e.why()}"
        return entry
    if hdr.get("error") and not hdr.get("arch"):
        entry["status"] = "fetch-failed"
        entry["detail"] = f"{path}: {hdr['error']}"
        return entry
    entry["arch"], entry["file_type"] = hdr["arch"], hdr["file_type"]
    if hdr.get("tensors"):
        entry["tensors"] = hdr["tensors"]
    return entry


def classify(entry, accepted, gguf_of):
    """Fill status/arch on an entry that has an arch. Split out so the arms can drive it without I/O."""
    arch = entry.get("arch") or ""
    if not arch:
        entry["status"] = "fetch-failed"
        entry["detail"] = entry.get("detail") or "header carries no general.architecture"
        return entry
    if arch in accepted:
        entry["status"] = "supported"
        classes = sorted(gguf_of.get(arch) or [])
        if classes:
            more = f", +{len(classes) - 1}" if len(classes) > 1 else ""
            entry["detail"] = f"{arch} ({classes[0]}{more})"
        else:
            entry["detail"] = arch
    else:
        entry["status"] = "arch-not-accepted"
        entry["detail"] = f"arch {arch!r} is not in registry/architectures.json gguf_architectures.hrx"
    return entry


# ---------------------------------------------------------------------------------------------------
# Run over a catalogue

def run(models, fetcher, accepted, gguf_of, only=None, recipes=None, refresh=False):
    out = []
    for model_id in sorted(models):
        spec = models[model_id]
        if recipes and spec.get("recipe") not in recipes:
            continue
        if only and not any(s.lower() in model_id.lower() for s in only):
            continue
        entry = resolve_entry(model_id, spec, fetcher, refresh=refresh)
        if entry["status"] == "":
            entry = classify(entry, accepted, gguf_of)
        entry = apply_quality_note(entry, model_id)
        out.append(entry)
    return out


def loom_gates(path=None):
    """{card repo id: "gate-pass" | "gate-fail" | "untested"} from registry/loom-community.json.

    The owner's ruling (12-10) is that a Loom card counts as supported on the catalogue only when it has
    passed the engine#3158 gate, and is "loom card, ungated" otherwise. That verdict lives in the registry,
    not in the GGUF, so it is read here and never inferred from `sdk` (which says what a package was BUILT
    for: `"loads": ["0.2.0", "0.3.0"]` is what decides loadability, and a 0.2.0 package does load on 0.3.0).
    """
    try:
        data = json.loads(pathlib.Path(path or LOOM_REGISTRY).read_text())
    except (OSError, ValueError):
        return {}
    out = {}
    for e in data.get("entries") or []:
        if isinstance(e, dict) and e.get("id"):
            out[e["id"]] = (e.get("gate") or {}).get("status") or "untested"
    return out


def status_label(entry, gates=None):
    """The status a report PRINTS. A Loom row is `supported` on its architecture alone, so it is labelled
    by the gate too: `supported (gated)` only on a pass, `loom card, gate-fail` on a known failure, and
    `loom card, ungated` when there is no verdict -- the ruling's default.

    The row carries its own `card` (the catalogue's `checkpoint` for a Loom entry), which is the id the
    registry keys on. The checkpoint repo a row resolves to is a DIFFERENT id and joins to the registry in
    0 of 56 rows, so it cannot stand in for the card.
    """
    status = entry.get("status") or ""
    if entry.get("recipe") != "loom" or status != "supported":
        return status
    gates = loom_gates() if gates is None else gates
    card = entry.get("card") or ""
    gate = gates.get(card) or "untested"
    if gate == "gate-pass":
        return "supported (gated)"
    if gate == "gate-fail":
        return "loom card, gate-fail"
    return "loom card, ungated"


def summarise(entries, gates=None):
    gates = loom_gates() if gates is None else gates
    s = {}
    for e in entries:
        label = status_label(e, gates)
        s.setdefault(e["recipe"], {})
        s[e["recipe"]][label] = s[e["recipe"]].get(label, 0) + 1
    return s


def summary_lines(entries, gates=None):
    gates = loom_gates() if gates is None else gates
    counted = summarise(entries, gates)
    lines = []
    for recipe in sorted(counted):
        s = counted[recipe]
        total = sum(s.values())
        parts = ", ".join(f"{n} {k}" for k, n in s.items() if n)
        lines.append(f"{recipe}: {total} entries -- {parts}")
    return lines


def quality_label(model_id):
    """Show existing row caveats even when the table displays a filename instead of detail."""
    if model_id in ENTRY_QUALITY_NOTES:
        return "warning"
    if model_id in AT_THE_BAR_ROWS:
        return "pending"
    return "-"


def table(entries, gates=None):
    gates = loom_gates() if gates is None else gates
    head = ("ENTRY", "RECIPE", "STATUS", "QUALITY", "ARCH", "FILE")
    rows = [head] + [(e["id"][:38], e["recipe"], status_label(e, gates), quality_label(e["id"]), e["arch"] or "-",
                      (e["file"] or e.get("detail") or "")[:70]) for e in entries]
    widths = tuple(max(len(str(r[i])) for r in rows) for i in range(len(head)))
    out = []
    for i, r in enumerate(rows):
        out.append("  ".join(str(v).ljust(widths[j]) for j, v in enumerate(r)))
        if i == 0:
            out.append("  ".join("-" * w for w in widths))
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------
# Snapshot + baseline

def snapshot_of(models, pin, entries):
    return {
        "about": ("Lemonade's server_models.json at the pin below, resolved to the GGUF each entry "
                  "actually serves and the general.architecture that file declares. Written by "
                  "tools/lemonade_coverage.py --refresh; read offline by --check."),
        "source": f"{CATALOGUE_REPO}:{CATALOGUE_PATH}",
        "pin": pin,
        "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": models,
        "entries": {e["id"]: {k: e[k] for k in ("recipe", "status", "arch", "file", "file_type", "tensors", "detail", "card")
                              if k in e}
                    for e in entries},
    }


def baseline_of(pin, entries, accepted=None, prev_entries=None):
    # An accepted breakage keeps its LAST MEASURED-GOOD baseline record: writing its current (broken) status into the
    # baseline would make a later re-pin that is still broken look unchanged, defeating the self-expiry in diff().
    keep = {k: v for k, v in (prev_entries or {}).items() if k in (accepted or {})}
    out = {
        "about": ("The Lemonade catalogue entries this engine was last measured to load. A status that "
                  "leaves `supported`, or a new entry that does not arrive `supported`, fails "
                  "tools/lemonade_coverage.py --check. Rewrite deliberately with --write-baseline. "
                  "`accepted` holds known upstream breakages, each keyed on the snapshot's exact "
                  "`file` (repo@revision:path) and status: it stops being accepted the moment Lemonade "
                  "re-pins that entry (see diff())."),
        "pin": pin,
        "entries": {e["id"]: keep.get(e["id"], {"recipe": e["recipe"], "status": e["status"], "arch": e["arch"]})
                    for e in entries},
    }
    if accepted:
        out["accepted"] = accepted
    return out


def diff(snapshot, baseline):
    """[(id, kind, was, now, detail)]: kind is regressed | new-unloadable | new-non-text | recovered | gone |
    arch-changed | accepted (a red row matching a baseline `accepted` entry) | accepted-stale (an acceptance that no
    longer matches).
    A NEW row on a recipe that does not serve a GGUF at all (status `non-text`: strata, thenoise, sd-cpp, vllm, ...)
    is `new-non-text`, NOT red: "recipe strata does not serve a GGUF" is not a claim that the engine cannot load a
    text model Lemonade advertises (BACKLOG 12-14 pi-lemsync: the v2026.51.4 catalogue's 27 strata + 4 thenoise
    rows = 31 `new-unloadable` reds on a catalogue that is entirely fine; the run's 33 reds include 2 others).
    `onebit` and `ryzenai-llm` (text engines whose models are not GGUF: `TRACKED_NON_TEXT_RECIPES`) are excluded
    from the exemption. A new `no-gguf` row on a GGUF recipe (e.g. a loom card that names nothing resolvable) stays
    `new-unloadable`, red."""
    now = snapshot.get("entries") or {}
    was = baseline.get("entries") or {}
    rows = []
    for model_id in sorted(now):
        n, b = now[model_id], was.get(model_id)
        if b is None:
            if n["status"] == "supported":
                rows.append((model_id, "new", "", "supported", ""))
            elif n["status"] == "non-text" and n.get("recipe") not in TRACKED_NON_TEXT_RECIPES:
                # a recipe that does not serve a GGUF at all: not a claim about what our engine can load (BACKLOG
                # 12-14 pi-lemsync -- new strata/thenoise rows were red `new-unloadable` on a fine catalogue). A new
                # row on `onebit`/`ryzenai-llm` (text engines, non-GGUF format) is NOT exempt: it stays red below.
                rows.append((model_id, "new-non-text", "", "non-text", n.get("detail", "")))
            else:
                rows.append((model_id, "new-unloadable", "", n["status"], n.get("detail", "")))
            continue
        if b["status"] == "supported" and n["status"] != "supported":
            rows.append((model_id, "regressed", "supported", n["status"], n.get("detail", "")))
        elif b["status"] != "supported" and n["status"] == "supported":
            rows.append((model_id, "recovered", b["status"], "supported", ""))
        elif n["status"] == "supported" and b.get("arch") and n.get("arch") and b["arch"] != n["arch"]:
            rows.append((model_id, "arch-changed", b["arch"], n["arch"], ""))
    for model_id in sorted(set(was) - set(now)):
        rows.append((model_id, "gone", was[model_id].get("status", ""), "", ""))
    # Known upstream breakages (baseline `accepted`), self-expiring: a red row is accepted only while the snapshot
    # still shows the SAME file (repo@revision:path) and status the acceptance was recorded for. A re-pin changes
    # `file`, so the entry is checked again (red if still broken, nothing to report if it loads).
    accepted = baseline.get("accepted") or {}
    out = []
    for model_id, kind, a, b, detail in rows:
        acc = accepted.get(model_id)
        n = now.get(model_id) or {}
        if kind in RED and acc and acc.get("file") == n.get("file") and acc.get("status") == n.get("status"):
            out.append((model_id, "accepted", a, b, f"{detail} [accepted: {acc.get('reason', '')}]".strip()))
        else:
            out.append((model_id, kind, a, b, detail))
    for model_id, acc in sorted(accepted.items()):
        n = now.get(model_id) or {}
        if n.get("file") != acc.get("file") or n.get("status") != acc.get("status"):
            out.append((model_id, "accepted-stale", acc.get("file", ""), n.get("file", ""),
                        "the acceptance no longer matches the snapshot (re-pinned or recovered): remove it from the baseline"))
    return out


RED = ("regressed", "new-unloadable")

# `non-text` covers 173 baseline rows across 15 recipes, and two of them are text engines whose models are simply
# not GGUF: `onebit` runs THIS engine (q4nx packs, 58 rows) and `ryzenai-llm` is AMD's NPU LLM runtime (42 rows).
# A NEW catalogue row on either is a real change to track, so they stay out of the new-non-text exemption and
# still come out red `new-unloadable`; only recipes that serve no text model at all (strata, thenoise, sd-cpp,
# vllm, whispercpp, kokoro, ...) are exempt. Review on engine#4522: keying the exemption on status alone turned
# a new `onebit` row green.
TRACKED_NON_TEXT_RECIPES = ("onebit", "ryzenai-llm")


def load_json(path):
    try:
        return json.loads(pathlib.Path(path).read_text()), None
    except OSError as e:
        return None, f"{path}: {e}"
    except ValueError as e:
        return None, f"{path}: not JSON ({e})"


# ---------------------------------------------------------------------------------------------------
# Modes

def cmd_refresh(args, fetcher):
    pin = args.pin or github_catalogue_pin(fetcher)
    models = catalogue_at(fetcher, pin)
    if (args.only or args.recipe) and (args.write_snapshot or args.write_baseline):
        print("lemonade_coverage: --only/--recipe is a view, not the catalogue: refusing to write a partial "
              "snapshot/baseline", file=sys.stderr)
        return 2
    accepted, gguf_of = accepted_archs(args.registry)
    print(f"lemonade catalogue {pin[:12]}: {len(models)} entries", file=sys.stderr)
    entries = run(models, fetcher, accepted, gguf_of, only=args.only, recipes=args.recipe)
    print(table(entries))
    print()
    for line in summary_lines(entries):
        print(line)
    if args.json:
        print(json.dumps({"pin": pin, "summary": summarise(entries), "entries": entries}, indent=1))
    if args.write_snapshot:
        snap = snapshot_of(models, pin, entries)
        pathlib.Path(args.snapshot).write_text(json.dumps(snap, indent=1, sort_keys=True) + "\n")
        print(f"\nwrote {args.snapshot} ({len(entries)} entries)", file=sys.stderr)
    if args.write_baseline:
        prev, _ = load_json(args.baseline)          # carry the accepted block: a rewrite must not drop it silently
        acc = (prev or {}).get("accepted") if isinstance(prev, dict) else None
        prev_entries = (prev or {}).get("entries") if isinstance(prev, dict) else None
        pathlib.Path(args.baseline).write_text(
            json.dumps(baseline_of(pin, entries, acc, prev_entries), indent=1, sort_keys=True) + "\n")
        print(f"wrote {args.baseline} ({len(entries)} entries)", file=sys.stderr)
    if args.check_against_baseline:
        return check_resolved(models, pin, entries, args)
    return 0


def check_resolved(models, pin, entries, args):
    base, err = load_json(args.baseline)
    if err or not isinstance(base, dict) or not isinstance(base.get("entries"), dict):
        print(f"lemonade_coverage: {err or 'baseline has no entries object'}", file=sys.stderr)
        return 2
    return report_diff(diff(snapshot_of(models, pin, entries), base), args)


def report_diff(rows, args):
    red = [r for r in rows if r[1] in RED]
    for model_id, kind, a, b, detail in rows:
        if kind in ("new", "recovered"):
            continue
        if kind in RED or kind in ("accepted", "accepted-stale") or args.verbose:
            print(f"{kind:14} {model_id}: {a} -> {b} {detail}".rstrip())
    if red:
        print(f"lemonade_coverage: {len(red)} red row(s) -- entries Lemonade advertises that this engine cannot load")
        return 1
    print("lemonade_coverage: no regressions against the baseline")
    return 0


def cmd_check(args):
    snap, err = load_json(args.snapshot)
    if err:
        print(f"lemonade_coverage: cannot tell: {err}", file=sys.stderr)
        return 2
    base, err = load_json(args.baseline)
    if err:
        print(f"lemonade_coverage: cannot tell: {err}", file=sys.stderr)
        return 2
    if not isinstance(snap.get("entries"), dict) or not isinstance(base.get("entries"), dict):
        print("lemonade_coverage: cannot tell: a file has no entries object", file=sys.stderr)
        return 2
    bad = [(k, v) for k, v in snap["entries"].items() if v.get("status") not in STATUSES]
    if bad:
        print(f"lemonade_coverage: {bad[0][0]} has status {bad[0][1].get('status')!r}; not a status this tool writes",
              file=sys.stderr)
        return 2
    rows = diff(snap, base)
    if args.json:
        print(json.dumps({"pin": snap.get("pin"), "baseline_pin": base.get("pin"),
                          "rows": [{"entry": r[0], "kind": r[1], "was": r[2], "now": r[3], "detail": r[4]}
                                   for r in rows]}, indent=1))
        return 1 if any(r[1] in RED for r in rows) else 0
    print(f"lemonade catalogue {str(snap.get('pin'))[:12]} vs baseline {str(base.get('pin'))[:12]}: "
          f"{len(snap['entries'])} entries, {sum(1 for v in snap['entries'].values() if v['status'] == 'supported')} supported")
    return report_diff(rows, args)


# ---------------------------------------------------------------------------------------------------
# Self-test: hermetic arms, no network, no repository

def _gguf_bytes(kv_pairs, tensor_types=(), version=3):
    """A minimal GGUF: magic, version, counts, the KVs given, then tensor infos with the types given."""
    b = bytearray(b"GGUF" + struct.pack("<I", version))
    if version == 1:
        b += struct.pack("<II", len(tensor_types), len(kv_pairs))
    else:
        b += struct.pack("<QQ", len(tensor_types), len(kv_pairs))
    for k, v in kv_pairs:
        kb = k.encode()
        b += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, str):
            vb = v.encode()
            b += struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb
        elif isinstance(v, list):       # array of strings: the shape a tokenizer's metadata takes
            b += struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(v))
            for s in v:
                sb = s.encode()
                b += struct.pack("<Q", len(sb)) + sb
        else:
            b += struct.pack("<II", 4, int(v))
    for t in tensor_types:
        nb = b"blk.0.attn_q.weight"
        b += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", 2) + struct.pack("<QQ", 4096, 4096)
        b += struct.pack("<IQ", t, 0)
    return bytes(b)


def self_test():
    fails = 0
    n = 0

    def arm(name, fn):
        nonlocal fails, n
        n += 1
        try:
            fn()
            print(f"ok   {name}")
        except Exception as e:            # noqa: BLE001 - an arm reports its own failure
            fails += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")

    def eq(a, b, what=""):
        if a != b:
            raise AssertionError(f"{what}: {a!r} != {b!r}")

    def arm_arch():
        buf = _gguf_bytes([("general.architecture", "qwen3"), ("general.name", "Qwen3-8B"),
                           ("general.file_type", 40), ("tokenizer.ggml.tokens", ["a", "b"])], tensor_types=(41,))
        head, off = gguf_kv(buf)
        eq(head["kv"]["general.architecture"], "qwen3", "arch")
        eq(head["kv"]["general.file_type"], 40, "file_type")
        eq(head["tensors"], 1, "tensor count")
        eq(gguf_tensor_types(buf, off, 1), {"41": 1}, "tensor types")

    def arm_truncated():
        buf = _gguf_bytes([("general.architecture", "llama")])[:30]
        head, _ = gguf_kv(buf)
        if not head["truncated"] or head["kv"]:
            raise AssertionError("a window ending inside the KV block must be marked truncated and carry no key")
        try:
            gguf_kv(b"GGUF" + struct.pack("<I", 3))
        except Truncated:
            return
        raise AssertionError("a window ending in the header must raise Truncated")

    def arm_not_gguf():
        try:
            gguf_kv(b"1BP\0" + b"\0" * 40)
        except ValueError as e:
            if "not a GGUF" not in str(e):
                raise
            return
        raise AssertionError("a 1BP file must be reported, not parsed")

    def arm_pick():
        names = ["model.json", "program/llm.loom", "parameters.gguf", "mmproj-F16.gguf"]
        eq(pick_gguf(names), "parameters.gguf", "root before mmproj")
        eq(pick_gguf(["x/mmproj-F16.gguf"]), "x/mmproj-F16.gguf", "mmproj is a last resort, not a refusal")
        eq(pick_gguf(["a/b/Qwen3-4B-Q4_K_M.gguf", "a/b/Qwen3-4B-Q8_0.gguf"], "Qwen3-4B-Q8_0.gguf"),
           "a/b/Qwen3-4B-Q8_0.gguf", "exact basename")
        eq(pick_gguf(["a/b/Qwen3-4B-Q4_K_M.gguf", "a/b/Qwen3-4B-Q8_0.gguf"], "Q8_0"),
           "a/b/Qwen3-4B-Q8_0.gguf", "quant tag")
        eq(pick_gguf(["README.md", "info.json"]), None, "no gguf")
        eq(pick_gguf(["s/a-00001-of-00002.gguf", "s/a-00002-of-00002.gguf"]), "s/a-00001-of-00002.gguf",
           "a shard set starts at 00001")

    def arm_split():
        eq(split_checkpoint("u/R-GGUF:Q4_K_M.gguf"), ("u/R-GGUF", "Q4_K_M.gguf"), "file")
        eq(split_checkpoint("u/R-GGUF:Q4_K_M"), ("u/R-GGUF", "Q4_K_M"), "quant")
        eq(split_checkpoint("u/R-GGUF"), ("u/R-GGUF", None), "repo only")

    def arm_classify():
        accepted, gguf_of = {"qwen3"}, {"qwen3": ["Qwen3ForCausalLM"]}
        e = classify({"arch": "qwen3"}, accepted, gguf_of)
        eq(e["status"], "supported", "accepted arch")
        e = classify({"arch": "qwen4exp"}, accepted, gguf_of)
        eq(e["status"], "arch-not-accepted", "unaccepted arch")
        if "qwen4exp" not in e["detail"]:
            raise AssertionError("the arch must be named")
        e = classify({"arch": ""}, accepted, gguf_of)
        eq(e["status"], "fetch-failed", "empty arch is not a pass")

    def arm_loom_model_json():
        # the card names a drafter and an mmproj BEFORE the model file: neither may be picked
        mj = {"origins": {"checkpoint": {"repository": "unsloth/Qwen3-8B-GGUF", "revision": "a" * 40},
                          "drafter": {"repository": "x/DFlash", "revision": "b" * 40}},
              "variants": {"gguf": {"services": {"chat": {"parameters": {
                  "draft": {"files": [{"path": "parameter/Q8.gguf", "origin": "@drafter/Q8.gguf"}]},
                  "model": {"files": [{"path": "parameter/mmproj-F16.gguf", "origin": "@checkpoint/mmproj-F16.gguf"},
                                      {"path": "parameter/m-Q4_K_M.gguf", "origin": "@checkpoint/m-Q4_K_M.gguf"}]}}}}}}}
        class F(Fetcher):
            """A Fetcher with the two methods resolve_loom calls replaced: no socket, no cache write."""

            def __init__(self, mj):
                super().__init__(offline=True)     # the state Fetcher's own methods read
                self.mj = mj

            def get_json(self, url, refresh=False):
                return {"sha": "c" * 40, "siblings": [{"rfilename": "model.json"},
                                                      {"rfilename": "program/llm.loom"}]}

            def get(self, url, headers=None, refresh=False):
                return 200, json.dumps(self.mj).encode()
        got, why = resolve_loom(F(mj), "loom-fun/some-card")
        eq(why, None, "resolve")
        eq(got[0], "unsloth/Qwen3-8B-GGUF", "checkpoint repo")
        eq(got[2], "m-Q4_K_M.gguf", "the model file, not the mmproj or the drafter")

    def arm_diff():
        snap = {"entries": {"A": {"status": "supported", "arch": "qwen3", "recipe": "llamacpp-hrx"},
                            "B": {"status": "arch-not-accepted", "arch": "qwen4exp", "recipe": "loom", "detail": "x"},
                            "C": {"status": "supported", "arch": "llama", "recipe": "llamacpp"}}}
        base = {"entries": {"A": {"status": "supported", "arch": "qwen3", "recipe": "llamacpp-hrx"},
                            "B": {"status": "supported", "arch": "qwen3", "recipe": "loom"},
                            "C": {"status": "supported", "arch": "llama", "recipe": "llamacpp"}}}
        rows = diff(snap, base)
        kinds = {r[0]: r[1] for r in rows}
        eq(kinds, {"B": "regressed"}, "one regression, nothing else")
        snap2 = {"entries": dict(snap["entries"], D={"status": "no-gguf", "arch": "", "recipe": "loom"})}
        kinds = {r[0]: r[1] for r in diff(snap2, base)}
        eq(kinds, {"B": "regressed", "D": "new-unloadable"}, "a new unloadable entry is red")
        snap3 = {"entries": dict(snap["entries"], E={"status": "supported", "arch": "qwen3", "recipe": "loom"})}
        kinds = {r[0]: r[1] for r in diff(snap3, base)}
        eq(kinds, {"B": "regressed", "E": "new"}, "a new supported entry is not red")
        if report_diff(diff(snap3, base), type("A", (), {"verbose": False})()) != 1:
            raise AssertionError("a regression must return rc 1")
        # BACKLOG 12-14 (pi-lemsync): a NEW row on a recipe that does not serve a GGUF at all (strata, thenoise,
        # sd-cpp, vllm, ...) is new-non-text, not a red new-unloadable -- the v2026.51.4 catalogue's 27 strata + 4
        # thenoise rows = 31 reds on a fine catalogue, while a new `no-gguf` loom row stays red (snap2 above).
        snap4 = {"entries": {"A": snap["entries"]["A"], "B": base["entries"]["B"], "C": snap["entries"]["C"],
                             "F": {"status": "non-text", "arch": "", "recipe": "strata",
                                   "detail": "recipe strata does not serve a GGUF"}}}
        kinds = {r[0]: r[1] for r in diff(snap4, base)}
        eq(kinds, {"F": "new-non-text"}, "a new non-text entry is not red")
        if report_diff(diff(snap4, base), type("A", (), {"verbose": False})()) != 0:
            raise AssertionError("a new non-text entry alone must be rc 0")
        # review on #4522: `onebit` (our engine, q4nx) and `ryzenai-llm` (AMD's NPU runtime) are `non-text` too --
        # a NEW row on either is a real change to track and must stay red `new-unloadable`, not green.
        for recipe in ("onebit", "ryzenai-llm"):
            snap5 = {"entries": {"A": snap["entries"]["A"], "B": base["entries"]["B"], "C": snap["entries"]["C"],
                                 "G": {"status": "non-text", "arch": "", "recipe": recipe,
                                       "detail": f"recipe {recipe} does not serve a GGUF"}}}
            kinds = {r[0]: r[1] for r in diff(snap5, base)}
            eq(kinds, {"G": "new-unloadable"}, f"a new {recipe} non-text entry stays red")
            if report_diff(diff(snap5, base), type("A", (), {"verbose": False})()) != 1:
                raise AssertionError(f"a new {recipe} entry alone must be rc 1")

    def arm_non_text_note():
        # non-text resolves before any fetch, so the note is checkable hermetically
        e = resolve_entry("Qwen3.8-Flash-Next-Halogen", {"recipe": "halogen"}, None)
        eq(e["status"], "non-text", "halogen stays non-text")
        if ".hgn" not in e["detail"] or "Qwen3.8-Flash-Next-GGUF" not in e["detail"]:
            raise AssertionError(f"the note must name the container and the way out: {e['detail']}")
        # #3741: TWO rows are on this recipe and both base models are served on our own route, which is the fact that
        # keeps them out of the "text models we serve not at all" count - a note that only named one row would let a
        # reader conclude the family is unserved. The check is a named predicate plus a mutation arm, because a list of
        # substrings is not a test of "names both rows": review measured that dropping one row name still passed when
        # the list held only the other name and "loom".
        def names_both_rows(detail):
            return all(needed in detail for needed in ("Qwen3.8-Flash-Next-Halogen", "Qwen4-35B-A3B-Halogen", "loom"))

        if not names_both_rows(e["detail"]):
            raise AssertionError(f"the note must name both rows and where they are served: {e['detail']}")
        # ... and the predicate has to fail on the mutation the review made: one row name removed, "loom" kept
        mutated = e["detail"].replace("Qwen3.8-Flash-Next-Halogen", "")
        if names_both_rows(mutated):
            raise AssertionError(f"the note check accepts a note that names one row: {mutated}")
        # engine#4170 ruling 3: the measured Halogen row carries its below-bar label, with the figure and the
        # reference; the other halogen row has no such measurement and must not inherit it.
        def says_below_bar(detail):
            return "below the 95 % same-top-1 bar" in detail and "88.0 %" in detail and "UD-Q4_K_M" in detail

        q = resolve_entry("Qwen4-35B-A3B-Halogen", {"recipe": "halogen"}, None)
        if not (says_below_bar(q["detail"]) and names_both_rows(q["detail"])):
            raise AssertionError(f"the Qwen4 Halogen row must keep the recipe note and add the label: {q['detail']}")
        if says_below_bar(e["detail"]):
            raise AssertionError(f"the label belongs to the measured row only: {e['detail']}")
        if says_below_bar(q["detail"].replace("88.0 %", "")):
            raise AssertionError("the label check accepts a label without its figure")
        e = resolve_entry("Kokoro-82M", {"recipe": "kokoro"}, None)
        eq(e["status"], "non-text", "an unlisted recipe stays non-text")
        eq(e["detail"], "recipe kokoro does not serve a GGUF", "an unlisted recipe keeps the plain sentence")
        # engine#3864: a whispercpp row has to name the pair, and the .rai that some repos ship instead
        e = resolve_entry("Whisper-Large-v3", {"recipe": "whispercpp"}, None)
        eq(e["status"], "non-text", "whispercpp stays non-text")
        if "encoder_model.onnx" not in e["detail"] or ".rai" not in e["detail"]:
            raise AssertionError(f"the whispercpp note must name the pair and the vendor blob: {e['detail']}")
        if "whisper_transcribe" not in e["detail"]:
            raise AssertionError(f"the whispercpp note must name the tool that runs the pair: {e['detail']}")

    def arm_quality_notes():
        # Every measured below-bar catalogue row keeps its warning through apply_quality_note, including
        # supported GGUF rows (engine#3847). The mutation arm proves the predicate fails if a note is lost.
        required = {
            "Qwen4-35B-A3B-Halogen": ("below the 95 % same-top-1 bar", "88.0 %"),
            "Qwen4-35B-A3B-GGUF": ("below the 95 % same-top-1 bar", "91.8 %", "0.0407"),
            "Qwen4-35B-A3B-Gufo": ("below the 95 % same-top-1 bar", "91.8 %", "0.0407"),
            "Qwen4-35B-A3B-UD-Q4_K_XL-Loom": ("below the 95 % same-top-1 bar", "91.8 %", "0.0407"),
            "Qwen3-1.7B-NPU": ("below the 95 % same-top-1 bar", "92.485 %", "same top-1",
                               "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Qwen3.8-Flash-Next-Halogen": ("below the 95 % same-top-1 bar", "89.9 %", "0.1844"),
            "Qwen3.8-Flash-Next-Gufo": ("below the 95 % same-top-1 bar", "92.8 %", "0.0772",
                                         "96.7 %", "BF16-default control", "engine#3847"),
            "Qwen3.6-35B-A3B-Strata": ("below the 95 % same-top-1 bar", "94.8 %", "0.0146"),
            "Qwen3.6-35B-A3B-GGUF": ("below the 95 % same-top-1 bar", "94.951 %", "0.0126", "98.2 %",
                                      "BF16-default control", "engine#3847"),
            "Qwen3.6-35B-A3B-MTP-GGUF": ("below the 95 % same-top-1 bar", "95.000 %", "0.0128", "98.2 %",
                                          "BF16-default control", "engine#3847"),
            "Qwen3-0.6B-GGUF": ("below the 95 % same-top-1 bar", "79.3 %", "0.140", "99.7 %",
                                 "BF16-default control", "engine#3847"),
            "Qwen3-0.6B-HRX": ("below the 95 % same-top-1 bar", "79.3 %", "0.140", "99.7 %",
                                "BF16-default control", "engine#3847"),
            "K2-Horizon-0.9B-GGUF": ("below the 95 % same-top-1 bar", "82.5 %", "0.1069", "99.5 %",
                                      "BF16-default control", "engine#3847"),
            "K2-Horizon-0.9B-HRX": ("below the 95 % same-top-1 bar", "82.5 %", "0.1069", "99.5 %",
                                     "BF16-default control", "engine#3847"),
            "MiniCPM5-1B-GGUF": ("below the 95 % same-top-1 bar", "80.4 %", "0.1067", "99.6 %",
                                  "BF16-default control", "engine#3847"),
            "MiniCPM5-1B-HRX": ("below the 95 % same-top-1 bar", "80.4 %", "0.1067", "99.6 %",
                                 "BF16-default control", "engine#3847"),
            "LFM2-1.2B-GGUF": ("below the 95 % same-top-1 bar", "88.7 %", "0.0397", "99.6 %",
                               "BF16-default control", "engine#3847"),
            "LFM2-1.2B-HRX": ("below the 95 % same-top-1 bar", "88.7 %", "0.0397", "99.6 %",
                              "BF16-default control", "engine#3847"),
            "LFM2.5-1.2B-Instruct-GGUF": ("below the 95 % same-top-1 bar", "83.2 %", "0.1040", "99.5 %",
                                           "BF16-default control", "engine#3847"),
            "LFM2.5-1.2B-Instruct-HRX": ("below the 95 % same-top-1 bar", "83.2 %", "0.1040", "99.5 %",
                                          "BF16-default control", "engine#3847"),
            "Llama-3.2-1B-Instruct-GGUF": ("below the 95 % same-top-1 bar", "91.4 %", "0.0283", "99.8 %",
                                            "BF16-default control", "engine#3847"),
            "Llama-3.2-1B-Instruct-HRX": ("below the 95 % same-top-1 bar", "91.4 %", "0.0283", "99.8 %",
                                           "BF16-default control", "engine#3847"),
            "Llama-3.2-3B-Instruct-GGUF": ("below the 95 % same-top-1 bar", "93.3 %", "0.0168", "99.8 %",
                                            "BF16-default control", "engine#3847"),
            "Llama-3.2-3B-Instruct-HRX": ("below the 95 % same-top-1 bar", "93.3 %", "0.0168", "99.8 %",
                                           "BF16-default control", "engine#3847"),
            "Jan-v1-4B-GGUF": ("below the 95 % same-top-1 bar", "89.9 %", "0.0461", "99.6 %",
                               "BF16-default control", "engine#3847"),
            "Jan-v1-4B-HRX": ("below the 95 % same-top-1 bar", "89.9 %", "0.0461", "99.6 %",
                              "BF16-default control", "engine#3847"),
            "Ministral-3-3B-Instruct-2512-GGUF": ("below the 95 % same-top-1 bar", "92.1 %", "0.0251", "99.8 %",
                                                   "BF16-default control", "engine#3847"),
            "Ministral-3-3B-Instruct-2512-HRX": ("below the 95 % same-top-1 bar", "92.1 %", "0.0251", "99.8 %",
                                                  "BF16-default control", "engine#3847"),
            "Devstral-Small-2507-GGUF": ("below the 95 % same-top-1 bar", "92.5 %", "0.0281", "99.8 %",
                                         "BF16-default control", "engine#3847"),
            "Devstral-Small-2507-HRX": ("below the 95 % same-top-1 bar", "92.5 %", "0.0281", "99.8 %",
                                        "BF16-default control", "engine#3847"),
            "Qwen3-14B-GGUF": ("below the 95 % same-top-1 bar", "90.1 %", "0.0524", "99.8 %",
                               "BF16-default control", "engine#3847"),
            "Qwen3-14B-HRX": ("below the 95 % same-top-1 bar", "90.1 %", "0.0524", "99.8 %",
                              "BF16-default control", "engine#3847"),
            "MiniCPM-V-4.6-GGUF": ("below the 95 % same-top-1 bar", "85.9 %", "0.0777", "99.7 %",
                                    "BF16-default control", "engine#3847"),
            "MiniCPM-V-4.6-HRX": ("below the 95 % same-top-1 bar", "85.9 %", "0.0777", "99.7 %",
                                   "BF16-default control", "engine#3847"),
            "MiniCPM-V-4.6-Thinking-GGUF": ("below the 95 % same-top-1 bar", "86.1 %", "0.0709", "99.7 %",
                                             "BF16-default control", "engine#3847"),
            "MiniCPM-V-4.6-Thinking-HRX": ("below the 95 % same-top-1 bar", "86.1 %", "0.0709", "99.7 %",
                                            "BF16-default control", "engine#3847"),
            "Qwen3-8B-HRX": ("below the 95 % same-top-1 bar", "91.7 %", "0.0421", "99.7 %",
                              "BF16-default control", "engine#3847"),
            "granite-4.0-h-tiny-GGUF": ("below the 95 % same-top-1 bar", "89.9 %", "0.0451", "98.8 %",
                                         "BF16-default control", "engine#3847"),
            "granite-4.0-h-tiny-HRX": ("below the 95 % same-top-1 bar", "89.9 %", "0.0451", "98.8 %",
                                        "BF16-default control", "engine#3847"),
            "Ornith-1.5-35B-A3B-GGUF": ("below the 95 % same-top-1 bar", "88.4 %", "0.0698", "95.7 %",
                                         "BF16-default control", "engine#3847"),
            "LFM3-1.7B-GGUF": ("below the 95 % same-top-1 bar", "82.7 %", "0.1174", "99.4 %",
                               "BF16-default control", "engine#3847"),
            "LFM3-1.7B-HRX": ("below the 95 % same-top-1 bar", "82.7 %", "0.1174", "99.4 %",
                              "BF16-default control", "engine#3847"),
            "Qwen3-8B-GGUF": ("below the 95 % same-top-1 bar", "92.3 %", "0.0327", "99.7 %",
                              "BF16-default control", "engine#3847"),
            "Qwen2.5-VL-3B-Instruct-GGUF": ("below the 95 % same-top-1 bar", "87.2 %", "0.0794", "99.8 %",
                                            "BF16-default control", "engine#3847"),
            "Qwen2.5-VL-3B-Instruct-HRX": ("below the 95 % same-top-1 bar", "87.2 %", "0.0794", "99.8 %",
                                           "BF16-default control", "engine#3847"),
            "Qwen3.5-2B-GGUF": ("below the 95 % same-top-1 bar", "92.3 %", "0.0170", "99.6 %",
                                "BF16-default control", "engine#3847"),
            "Qwen3.5-2B-HRX": ("below the 95 % same-top-1 bar", "92.3 %", "0.0170", "99.6 %",
                               "BF16-default control", "engine#3847"),
            "Qwen3-4B-Instruct-2507-GGUF": ("below the 95 % same-top-1 bar", "92.5 %", "0.0304", "99.7 %",
                                            "BF16-default control", "engine#3847"),
            "Qwen3-4B-Instruct-2507-HRX": ("below the 95 % same-top-1 bar", "92.5 %", "0.0304", "99.7 %",
                                           "BF16-default control", "engine#3847"),
            "Qwen3-4B-Instruct-2507-Loom": ("below the 95 % same-top-1 bar", "92.5 %", "0.0304", "99.7 %",
                                            "BF16-default control", "engine#3847"),
            "gpt-oss-20b-GGUF": ("below the 95 % same-top-1 bar", "54.7 %", "0.2794", "F16",
                                   "100.0 % F16 self-control", "engine#3847"),
            "gpt-oss-20b-HRX": ("below the 95 % same-top-1 bar", "54.7 %", "0.2794", "F16",
                                  "100.0 % F16 self-control", "engine#3847"),
            "gpt-oss-20b-Loom": ("below the 95 % same-top-1 bar", "54.7 %", "0.2794", "F16",
                                   "100.0 % F16 self-control", "engine#3847"),
            "gpt-oss-120b-GGUF": ("below the 95 % same-top-1 bar", "66.2 %", "0.1405", "F16",
                                   "100.0 % F16 self-control", "engine#3847"),
            "Qwen3-1.7B-GGUF": ("below the 95 % same-top-1 bar", "85.0 %", "0.1169", "99.7 %",
                                "BF16-default control", "engine#3847"),
            "Qwen3-1.7B-HRX": ("below the 95 % same-top-1 bar", "85.0 %", "0.1169", "99.7 %",
                               "BF16-default control", "engine#3847"),
            "Qwen3.5-0.8B-GGUF": ("below the 95 % same-top-1 bar", "91.7 %", "0.0241", "99.6 %",
                                   "BF16-default control", "engine#3847"),
            "Qwen3.5-0.8B-HRX": ("below the 95 % same-top-1 bar", "91.7 %", "0.0241", "99.6 %",
                                  "BF16-default control", "engine#3847"),
            "LFM3-VL-2B-GGUF": ("below the 95 % same-top-1 bar", "78.8 %", "0.1504", "99.3 %",
                                "BF16-default control", "engine#3847"),
            "LFM3-VL-2B-HRX": ("below the 95 % same-top-1 bar", "78.8 %", "0.1504", "99.3 %",
                               "BF16-default control", "engine#3847"),
            "Phi-4-mini-instruct-GGUF": ("below the 95 % same-top-1 bar", "84.6 %", "0.0695", "99.6 %",
                                         "BF16-default control", "engine#3847"),
            "Phi-4-mini-instruct-HRX": ("below the 95 % same-top-1 bar", "84.6 %", "0.0695", "99.6 %",
                                        "BF16-default control", "engine#3847"),
            "DeepSeek-Qwen3-8B-GGUF": ("below the 95 % same-top-1 bar", "87.8 %", "0.0783", "99.5 %",
                                        "BF16-default control", "engine#3847"),
            "DeepSeek-Qwen3-8B-HRX": ("below the 95 % same-top-1 bar", "87.8 %", "0.0783", "99.5 %",
                                       "BF16-default control", "engine#3847"),
            "LFM2.5-8B-A1B": ("below the 95 % same-top-1 bar", "73.5 %", "0.2545", "92.7 %",
                               "BF16-default control", "also below bar", "engine#3847"),
            "LFM2.5-8B-A1B-HRX": ("below the 95 % same-top-1 bar", "73.5 %", "0.2545", "92.7 %",
                                   "BF16-default control", "also below bar", "engine#3847"),
            "Qwen3.5-4B-GGUF": ("below the 95 % same-top-1 bar", "93.2 %", "0.0169", "99.9 %",
                                "BF16-default control", "engine#3847"),
            "Qwen3-4B-GGUF": ("below the 95 % same-top-1 bar", "88.1 %", "0.0783", "99.6 %",
                              "BF16-default control", "engine#3847"),
            "Qwen3-4B-HRX": ("below the 95 % same-top-1 bar", "88.1 %", "0.0783", "99.6 %",
                             "BF16-default control", "engine#3847"),
            "Qwen3.5-9B-GGUF": ("below the 95 % same-top-1 bar", "94.6 %", "0.0166", "99.7 %",
                                "BF16-default control", "engine#3847"),
            "Qwen3.5-4B-MTP-GGUF": ("below the 95 % same-top-1 bar", "92.8 %", "0.0178", "99.9 %",
                                    "BF16-default control", "engine#3847"),
            "SmolLM3-3B-GGUF": ("below the 95 % same-top-1 bar", "90.3 %", "0.0318", "99.5 %",
                                "BF16-default control", "engine#3847"),
            "SmolLM3-3B-128K-HRX": ("below the 95 % same-top-1 bar", "90.3 %", "0.0318", "99.5 %",
                                    "BF16-default control", "engine#3847"),
            "Gemma-3-4b-it-GGUF": ("below the 95 % same-top-1 bar", "87.7 %", "0.1243", "100.0 %",
                                    "F16 self-control", "engine#3847"),
            "Gemma-3-4b-it-HRX": ("below the 95 % same-top-1 bar", "87.7 %", "0.1243", "100.0 %",
                                   "F16 self-control", "engine#3847"),
            "Jan-nano-128k-GGUF": ("below the 95 % same-top-1 bar", "89.8 %", "0.0506", "99.9 %",
                                   "BF16-default control", "engine#3847"),
            "Jan-nano-128k-HRX": ("below the 95 % same-top-1 bar", "89.8 %", "0.0506", "99.9 %",
                                  "BF16-default control", "engine#3847"),
            "Qwen3-VL-4B-Instruct-GGUF": ("below the 95 % same-top-1 bar", "91.1 %", "0.0588", "99.7 %",
                                          "BF16-default control", "engine#3847"),
            "Qwen3-VL-4B-Instruct-HRX": ("below the 95 % same-top-1 bar", "91.1 %", "0.0588", "99.7 %",
                                         "BF16-default control", "engine#3847"),
            "MiniCPM4-8B-GGUF": ("below the 95 % same-top-1 bar", "92.9 %", "0.0232", "99.7 %",
                                 "BF16-default control", "engine#3847"),
            "MiniCPM4-8B-HRX": ("below the 95 % same-top-1 bar", "92.9 %", "0.0232", "99.7 %",
                                "BF16-default control", "engine#3847"),
            "MiniCPM3-4B-GGUF": ("below the 95 % same-top-1 bar", "85.4 %", "0.1104", "99.7 %",
                                 "BF16-default control", "engine#3847"),
            "MiniCPM3-4B-HRX": ("below the 95 % same-top-1 bar", "85.4 %", "0.1104", "99.7 %",
                                "BF16-default control", "engine#3847"),
            "MiniCPM-V-4-GGUF": ("below the 95 % same-top-1 bar", "90.0 %", "0.0472", "99.7 %",
                                 "BF16-default control", "engine#3847"),
            "MiniCPM-V-4-HRX": ("below the 95 % same-top-1 bar", "90.0 %", "0.0472", "99.7 %",
                                "BF16-default control", "engine#3847"),
            "Qwen3-VL-8B-Instruct-GGUF": ("below the 95 % same-top-1 bar", "90.6 %", "0.0407", "99.7 %",
                                          "BF16-default control", "engine#3847"),
            "ZAYA1-8B-1bit": ("below the 95 % same-top-1 bar", "69.3 %", "0.5722"),
            "ZAYA1-8B-PM-1bit": ("below the 95 % same-top-1 bar", "69.3 %", "0.5722"),
            "nomic-embed-text-v1-GGUF": ("below the 0.999 embedding cosine bar", "0.837", "0.864",
                                          "sentence-transformers", "Q8_0 control 0.998"),
            "nomic-embed-text-v1-HRX": ("below the 0.999 embedding cosine bar", "0.932", "0.942",
                                         "sentence-transformers", "Q8_0 control 0.998"),
            "jina-reranker-v1-tiny-en-GGUF": ("rank scores differ from the authors' model", "0.818", "2.729",
                                              "Q8_0", "bert.pooler.dense", "PR #778"),
            "jina-reranker-v1-tiny-en-HRX": ("rank scores differ from the authors' model", "0.818", "2.726",
                                             "Q4_K_M", "bert.pooler.dense", "PR #778"),
            "SmolLM2-135M-Instruct-NPU": ("below the 95 % same-top-1 bar", "94.196 %",
                               "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Qwen2.5-0.5B-Instruct-NPU": ("below the 95 % same-top-1 bar", "89.970 %",
                               "teacher-forced, 1,326 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Qwen-2.5-1.5B-Instruct-NPU": ("below the 95 % same-top-1 bar", "87.351 %",
                               "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Qwen2.5-Coder-1.5B-Instruct-NPU": ("below the 95 % same-top-1 bar", "94.345 %",
                               "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Qwen2-1.5B-NPU": ("below the 95 % same-top-1 bar", "93.288 %",
                               "teacher-forced, 1,326 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Qwen3-VL-4B-Instruct-NPU": ("below the 95 % same-top-1 bar", "89.286 %",
                               "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Qwen2.5-3B-Instruct-NPU": ("below the 95 % same-top-1 bar", "90.551 %",
                               "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Phi-3-mini-128k-instruct-NPU": ("below the 95 % same-top-1 bar", "84.673 %",
                               "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Phi-3.5-mini-instruct-NPU": ("below the 95 % same-top-1 bar", "87.649 %",
                               "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Qwen3-4B-NPU": ("below the 95 % same-top-1 bar", "93.080 %",
                               "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Qwen3-4B-Instruct-2507-NPU": ("below the 95 % same-top-1 bar", "90.402 %",
                               "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Qwen2.5-7B-Instruct-NPU": ("below the 95 % same-top-1 bar", "88.244 %",
                               "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Qwen2-7B-NPU": ("below the 95 % same-top-1 bar", "86.310 %",
                               "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Meta-Llama-3-8B-NPU": ("below the 95 % same-top-1 bar", "93.750 %",
                               "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Llama-3.1-8B-NPU": ("below the 95 % same-top-1 bar", "94.299 %",
                               "teacher-forced, 1,298 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "Qwen3-8B-NPU": ("below the 95 % same-top-1 bar", "92.485 %",
                               "teacher-forced, 1,344 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "VideoChat-Flash-Qwen2.5-7B-NPU": ("below the 95 % same-top-1 bar", "88.641 %",
                               "teacher-forced, 1,074 positions", "AMD's own 1.9 runtime", "engine#3847"),
            "gpt-oss-20b-mxfp4-GGUF": ("below the 95 % same-top-1 bar", "84.8 %", "0.0593", "F16",
                                        "100.0 % F16 self-control", "engine#3847"),
            "gpt-oss-20b-mxfp4-HRX": ("below the 95 % same-top-1 bar", "84.8 %", "0.0593", "F16",
                                       "100.0 % F16 self-control", "engine#3847"),
            "LFM2-8B-A1B-GGUF": ("below the 95 % same-top-1 bar", "75.6 %", "0.2343", "93.2 %",
                                 "BF16-default control", "also below bar", "engine#3847"),
            "LFM2-8B-A1B-HRX": ("below the 95 % same-top-1 bar", "75.6 %", "0.2343", "93.2 %",
                                "BF16-default control", "also below bar", "engine#3847"),
            "K2-Horizon-7B-GGUF": ("below the 95 % same-top-1 bar", "85.5 %", "0.0731", "99.5 %",
                                   "BF16-default control", "engine#3847"),
            "K2-Horizon-7B-HRX": ("below the 95 % same-top-1 bar", "85.5 %", "0.0731", "99.5 %",
                                  "BF16-default control", "engine#3847"),
            "Ornith-1.5-9B-GGUF": ("below the 95 % same-top-1 bar", "91.3 %", "0.0470", "99.7 %",
                                   "BF16-default control", "engine#3847"),
            "Ornith-1.5-9B-HRX": ("below the 95 % same-top-1 bar", "91.3 %", "0.0470", "99.7 %",
                                  "BF16-default control", "engine#3847"),
            "LFM2-24B-A2B-GGUF": ("below the 95 % same-top-1 bar", "70.4 %", "0.5484", "88.4 %",
                                   "BF16-default control", "also below bar", "engine#3847"),
            "LFM2-24B-A2B-HRX": ("below the 95 % same-top-1 bar", "70.4 %", "0.5484", "88.4 %",
                                  "BF16-default control", "also below bar", "engine#3847"),
            "K2-Horizon-3.7B-GGUF": ("below the 95 % same-top-1 bar", "83.7 %", "0.1012", "99.5 %",
                                     "BF16-default control", "engine#3847"),
            "K2-Horizon-3.7B-HRX": ("below the 95 % same-top-1 bar", "83.7 %", "0.1012", "99.5 %",
                                    "BF16-default control", "engine#3847"),
            "Qwen2.5-Omni-3B-GGUF": ("below the 95 % same-top-1 bar", "82.8 %", "0.2061", "99.7 %",
                                      "BF16-default control", "engine#3847"),
            "Qwen2.5-Omni-3B-HRX": ("below the 95 % same-top-1 bar", "82.8 %", "0.2061", "99.7 %",
                                     "BF16-default control", "engine#3847"),
            "Qwen2.5-VL-7B-Instruct-GGUF": ("below the 95 % same-top-1 bar", "91.7 %", "0.0253", "99.9 %",
                                             "BF16-default control", "engine#3847"),
            "Qwen2.5-VL-7B-Instruct-Loom": ("below the 95 % same-top-1 bar", "91.7 %", "0.0253", "99.9 %",
                                             "BF16-default control", "engine#3847"),
            "MiniCPM4.1-8B-GGUF": ("below the 95 % same-top-1 bar", "91.1 %", "0.0330", "99.6 %",
                                   "BF16-default control", "engine#3847"),
            "MiniCPM4.1-8B-HRX": ("below the 95 % same-top-1 bar", "91.1 %", "0.0330", "99.6 %",
                                  "BF16-default control", "engine#3847"),
            "Qwen2.5-Omni-7B-GGUF": ("below the 95 % same-top-1 bar", "92.7 %", "0.0221", "99.8 %",
                                      "BF16-default control", "engine#3847"),
            "Qwen2.5-Omni-7B-HRX": ("below the 95 % same-top-1 bar", "92.7 %", "0.0221", "99.8 %",
                                     "BF16-default control", "engine#3847"),
            "Gemma-4-E4B-it-GGUF": ("below the 95 % same-top-1 bar", "91.4 %", "0.0460", "99.7 %",
                                     "BF16-default control", "engine#3847"),
            "Gemma-4-E4B-it-HRX": ("below the 95 % same-top-1 bar", "91.4 %", "0.0460", "99.7 %",
                                    "BF16-default control", "engine#3847"),
            "gemma-4-E4B-it-Loom": ("below the 95 % same-top-1 bar", "91.4 %", "0.0460", "99.7 %",
                                     "BF16-default control", "engine#3847"),
            "Qwen3-Embedding-4B-GGUF": ("below the 95 % same-top-1 bar", "95.0 %", "0.0456",
                                        "value-SE 94.6 < 95", "BF16-default control", "99.4 %", "engine#3847"),
            "MiniCPM-V-4.5-GGUF": ("below the 95 % same-top-1 bar", "90.0 %", "0.0333", "99.7 %",
                                    "BF16-default control", "engine#3847"),
            "MiniCPM-V-4.5-HRX": ("below the 95 % same-top-1 bar", "90.0 %", "0.0333", "99.7 %",
                                   "BF16-default control", "engine#3847"),
            "MiniCPM-o-2.6-Vision-GGUF": ("below the 95 % same-top-1 bar", "91.3 %", "0.0267", "99.8 %",
                                          "BF16-default control", "engine#3847"),
            "MiniCPM-o-2.6-HRX": ("below the 95 % same-top-1 bar", "91.3 %", "0.0267", "99.8 %",
                                   "BF16-default control", "engine#3847"),
            "Qwen3-Embedding-8B-GGUF": ("below the 95 % same-top-1 bar", "92.1 %", "0.0403", "98.6 %",
                                        "BF16-default control", "engine#3847"),
            "MiniCPM-o-4.5-Vision-GGUF": ("below the 95 % same-top-1 bar", "83.2 %", "0.3949", "99.7 %",
                                          "BF16-default control", "engine#3847"),
            "MiniCPM-o-4.5-HRX": ("below the 95 % same-top-1 bar", "83.2 %", "0.3949", "99.7 %",
                                   "BF16-default control", "engine#3847"),
            "Gemma-4-12B-it-GGUF": ("below the 95 % same-top-1 bar", "91.9 %", "0.0816", "99.8 %",
                                     "BF16-default control", "engine#3847"),
            "Gemma-4-12B-it-MTP-GGUF": ("below the 95 % same-top-1 bar", "91.9 %", "0.0816", "99.8 %",
                                         "BF16-default control", "engine#3847"),
            "gemma-4-12B-it-Loom": ("below the 95 % same-top-1 bar", "91.9 %", "0.0816", "99.8 %",
                                     "BF16-default control", "engine#3847"),
            "Gemma-4-E2B-it-GGUF": ("below the 95 % same-top-1 bar", "89.6 %", "0.1072", "99.8 %",
                                     "BF16-default control", "engine#3847"),
            "Gemma-4-E2B-it-HRX": ("below the 95 % same-top-1 bar", "89.6 %", "0.1072", "99.8 %",
                                    "BF16-default control", "engine#3847"),
            "gemma-4-E2B-it-Loom": ("below the 95 % same-top-1 bar", "89.6 %", "0.1072", "99.8 %",
                                     "BF16-default control", "engine#3847"),
            "LFM2.5-24B-A2B-GGUF": ("below the 95 % same-top-1 bar", "81.0 %", "0.1506", "90.1 %",
                                     "BF16-default control", "also below bar", "engine#3847"),
            "LFM2.5-24B-A2B-HRX": ("below the 95 % same-top-1 bar", "81.0 %", "0.1506", "90.1 %",
                                    "BF16-default control", "also below bar", "engine#3847"),
            "K2-Horizon-MoVA-36B-A4B-GGUF": ("below the 95 % same-top-1 bar", "89.8 %", "0.0694", "95.8 %",
                                               "BF16-default control", "engine#3847"),
            "Gemma-4-26B-A4B-it-GGUF": ("below the 95 % same-top-1 bar", "95.6 %", "0.0322",
                                         "BF16-default control", "98.4 %", "engine#3847"),
            "Gemma-4-26B-A4B-it-MTP-GGUF": ("below the 95 % same-top-1 bar", "95.6 %", "0.0322",
                                             "BF16-default control", "98.4 %", "engine#3847"),
            "Playable1-GGUF": ("below the 95 % same-top-1 bar", "88.6 %", "0.0614",
                               "BF16-default control", "99.8 %", "engine#3847"),
            "Playable1-HRX": ("below the 95 % same-top-1 bar", "88.6 %", "0.0614",
                              "BF16-default control", "99.8 %", "engine#3847"),
            "Flint-GGUF": ("below the 95 % same-top-1 bar", "87.6 %", "0.1230",
                           "BF16-default control", "95.0 %", "at the bar", "engine#3847"),
            "Qwen3.6-27B-GGUF": ("below the 95 % same-top-1 bar", "95.0 %", "0.0133",
                                  "BF16-default control", "99.9 %", "engine#3847"),
            "Qwen3.6-27B-MTP-GGUF": ("below the 95 % same-top-1 bar", "95.1 %", "0.0132",
                                      "BF16-default control", "99.9 %", "engine#3847"),
            "Muse-Glimmer-30B-GGUF": ("below the 95 % same-top-1 bar", "93.5 %", "0.0250",
                                       "BF16-default control", "99.8 %", "engine#3847"),
            "Qwen3-30B-A3B-GGUF": ("below the 95 % same-top-1 bar", "90.9 %", "0.0467",
                                    "BF16-default control", "98.8 %", "engine#3847"),
            "Qwen3-30B-A3B-Instruct-2507-GGUF": ("below the 95 % same-top-1 bar", "91.2 %", "0.0352",
                                                  "BF16-default control", "99.1 %", "engine#3847"),
            "GLM-4.7-Flash-GGUF": ("below the 95 % same-top-1 bar", "86.9 %", "0.5226", "97.7 %",
                                    "BF16-default control", "engine#3847"),
            "GLM-4.7-Flash-HRX": ("below the 95 % same-top-1 bar", "86.9 %", "0.5226", "97.7 %",
                                   "BF16-default control", "engine#3847"),
            "gpt-oss-120b-mxfp-GGUF": ("below the 95 % same-top-1 bar", "83.9 %", "0.0454", "F16",
                                       "100.0 % F16 self-control", "engine#3847"),
            "Nemotron-3-Nano-30B-A3B-GGUF": ("below the 95 % same-top-1 bar", "93.2 %", "0.0214", "98.4 %",
                                              "BF16-default control", "engine#3847"),
            "Qwen3-Coder-30B-A3B-Instruct-GGUF": ("below the 95 % same-top-1 bar", "93.4 %", "0.0230",
                                                   "BF16-default control", "99.0 %", "engine#3847"),
            "Gemma-4-31B-it-GGUF": ("below the 95 % same-top-1 bar", "95.2 %", "0.0517",
                                    "BF16-default control", "99.9 %", "engine#3847"),
            "Gemma-4-31B-it-MTP-GGUF": ("below the 95 % same-top-1 bar", "95.2 %", "0.0517",
                                        "BF16-default control", "99.9 %", "engine#3847"),
            "gemma-4-31B-it-Loom": ("below the 95 % same-top-1 bar", "95.2 %", "0.0517",
                                    "BF16-default control", "99.9 %", "engine#3847"),
            "K2-Horizon-32B-GGUF": ("below the 95 % same-top-1 bar", "92.5 %", "0.0285", "99.8 %",
                                     "BF16-default control", "engine#3847"),
            "K2-Horizon-32B-HRX": ("below the 95 % same-top-1 bar", "92.5 %", "0.0285", "99.8 %",
                                    "BF16-default control", "engine#3847"),
            "Qwen3-Coder-Next-GGUF": ("below the 95 % same-top-1 bar", "86.7 %", "0.1523", "BF16-default control",
                                      "96.0 %", "engine#3847"),
            "Qwen3-Next-80B-A3B-Instruct-GGUF": ("below the 95 % same-top-1 bar", "93.2 %", "0.0334",
                                                  "BF16-default control", "98.8 %", "engine#3847"),
            "Qwen2.5-Coder-32B-Instruct-GGUF": ("below the 95 % same-top-1 bar", "93.8 %", "0.0181", "99.8 %",
                                                "BF16-default control", "engine#3847"),
        }
        def has_note(detail, needles):
            return all(n in (detail or "") for n in needles)
        for mid, needles in required.items():
            note = ENTRY_QUALITY_NOTES.get(mid)
            if not note or not has_note(note, needles):
                raise AssertionError(f"{mid}: ENTRY_QUALITY_NOTES lost its warning: {note!r}")
            entry = apply_quality_note({"detail": "base detail"}, mid)
            if not has_note(entry["detail"], needles):
                raise AssertionError(f"{mid}: apply_quality_note dropped the warning: {entry['detail']!r}")
            again = apply_quality_note({"detail": entry["detail"]}, mid)
            if again["detail"] != entry["detail"]:
                raise AssertionError(f"{mid}: apply_quality_note duplicated the warning: {again['detail']!r}")
            if has_note(entry["detail"].replace(note, ""), needles):
                raise AssertionError(f"{mid}: the note predicate accepts a row with its warning removed")
        e = resolve_entry("ZAYA1-8B-1bit", {"recipe": "onebit"}, None)
        eq(e["detail"].count(ENTRY_QUALITY_NOTES["ZAYA1-8B-1bit"]), 1, "non-text note is applied once")
        e19 = resolve_entry("Qwen3-1.7B-NPU", {"recipe": "ryzenai-llm"}, None)
        eq(e19["detail"].count(ENTRY_QUALITY_NOTES["Qwen3-1.7B-NPU"]), 1,
           "ryzenai-llm non-text note is applied once")
        eq(e19["detail"].split("; ", 1)[0], "recipe ryzenai-llm does not serve a GGUF",
           "ryzenai-llm base detail is kept")
        # A catalogue row can carry only one below-bar clause: editing ENTRY_QUALITY_NOTES must not leave the
        # superseded note appended beside the new one (apply_quality_note only appends; the detail is regenerated).
        snap = load_json(SNAPSHOT)[0] or {}
        for mid, entry in (snap.get("entries") or {}).items():
            n = (entry.get("detail") or "").count("below the 95 % same-top-1 bar")
            if n > 1:
                raise AssertionError(f"{mid}: catalogue detail carries {n} below-bar clauses: {entry['detail']!r}")
        at_bar_required = {
            "Mistral-7B-Instruct-v0.2-NPU": ("95.164 ± 0.585 pp", "1,279/1,344", "95 % CI 94.017-96.311 %", "engine#3847"),
            "Mistral-7B-Instruct-v0.3-NPU": ("95.015 ± 0.594 pp", "1,277/1,344", "95 % CI 93.851-96.178 %", "engine#3847"),
            "Llama-3.2-3B-Instruct-NPU": ("95.312 ± 0.577 pp", "1,281/1,344", "95 % CI 94.182-96.443 %", "engine#3847"),
            "Llama-3.2-3B-NPU": ("95.164 ± 0.585 pp", "1,279/1,344", "95 % CI 94.017-96.311 %", "engine#3847"),
        }
        for mid, needles in at_bar_required.items():
            note = AT_THE_BAR_ROWS.get(mid)
            if not note or not has_note(note, needles):
                raise AssertionError(f"{mid}: AT_THE_BAR_ROWS lost its measurement: {note!r}")
            if mid in ENTRY_QUALITY_NOTES:
                raise AssertionError(f"{mid}: AT-THE-BAR row must stay out of ENTRY_QUALITY_NOTES until ruling")

    def arm_supported_rows_are_resolvable():
        # the committed snapshot is what the report claims: a row cannot stand as `supported` through a recipe the
        # resolver refuses by name (rocmfpx sat there until it was measured and added, engine#3849)
        snap = load_json(SNAPSHOT)[0] or {}
        rows = (snap.get("entries") or {}).values()
        supported = {e.get("recipe") for e in rows if e.get("status") == "supported"}
        eq(sorted(supported - set(GGUF_RECIPES)), [], "a supported row's recipe is one the tool resolves")

    def arm_accepted_self_expiring():
        f1 = "nvidia/N@1db54d5b:n-Q4_K_M.gguf"
        base = {"entries": {"N": {"status": "supported", "arch": "nemotron", "recipe": "loom"}},
                "accepted": {"N": {"file": f1, "status": "fetch-failed", "reason": "upstream revision removed"}}}
        quiet = type("A", (), {"verbose": False})()
        # 1. the accepted breakage, same file + status: not red
        snap = {"entries": {"N": {"status": "fetch-failed", "arch": "", "recipe": "loom", "file": f1, "detail": "403"}}}
        eq({r[0]: r[1] for r in diff(snap, base)}, {"N": "accepted"}, "a matching acceptance is not red")
        eq(report_diff(diff(snap, base), quiet), 0, "an accepted row returns rc 0")
        # 2. Lemonade re-pins and it is STILL broken: the acceptance does not carry over, the row is red again
        snap2 = {"entries": {"N": {"status": "fetch-failed", "arch": "", "recipe": "loom",
                                   "file": "nvidia/N@f42033d1:n-Q4_K_M.gguf", "detail": "403"}}}
        eq(sorted(r[1] for r in diff(snap2, base)), ["accepted-stale", "regressed"], "a re-pin re-arms the check")
        eq(report_diff(diff(snap2, base), quiet), 1, "a re-pinned breakage returns rc 1")
        # 3. Lemonade re-pins and it loads: no red row, only the stale acceptance reported for removal
        snap3 = {"entries": {"N": {"status": "supported", "arch": "nemotron", "recipe": "loom",
                                   "file": "nvidia/N@f42033d1:n-Q4_K_M.gguf"}}}
        eq([r[1] for r in diff(snap3, base)], ["accepted-stale"], "a fixed re-pin is green, acceptance flagged stale")
        eq(report_diff(diff(snap3, base), quiet), 0, "a fixed re-pin returns rc 0")
        # 4. the same file but another failure mode is not what was accepted: red
        snap4 = {"entries": {"N": {"status": "no-gguf", "arch": "", "recipe": "loom", "file": f1}}}
        eq(report_diff(diff(snap4, base), quiet), 1, "a different status on the accepted file is red")
        # 5. --write-baseline keeps an accepted entry's last measured-good record (not its broken status), and the block
        b2 = baseline_of("p", [{"id": "N", "recipe": "loom", "status": "fetch-failed", "arch": ""},
                               {"id": "M", "recipe": "loom", "status": "supported", "arch": "qwen3"}],
                         base["accepted"], base["entries"])
        eq(b2["entries"]["N"]["status"], "supported", "an accepted entry keeps its measured-good baseline")
        eq(b2["entries"]["M"]["status"], "supported", "other entries take the refresh")
        eq(b2["accepted"], base["accepted"], "the accepted block is carried")

    def arm_cache_roundtrip():
        import tempfile
        d = tempfile.mkdtemp(prefix="lemonade-cov-")
        for name in (".cache",):
            pass
        f = Fetcher(cache=pathlib.Path(d), offline=False, min_interval=0)
        url = "https://example.invalid/x"
        p = f._path(url)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"cached")
        f.index[url] = {"status": 200, "bytes": 6, "at": 0, "path": str(p.relative_to(f.cache))}
        f.offline = True
        eq(f.get(url), (200, b"cached"), "a cache hit works offline")
        try:
            f.get("https://example.invalid/miss")
        except FetchError as e:
            if "--offline" not in e.why():
                raise
            return
        raise AssertionError("a cache miss offline must say so")

    def arm_status_label():
        gates = {"loom-fun/x-loom": "gate-pass", "loom-fun/y-loom": "gate-fail"}
        eq(status_label({"recipe": "loom", "status": "supported", "card": "loom-fun/x-loom"}, gates),
           "supported (gated)", "a passed gate says so")
        eq(status_label({"recipe": "loom", "status": "supported", "card": "loom-fun/y-loom"}, gates),
           "loom card, gate-fail", "a failed gate says so")
        eq(status_label({"recipe": "loom", "status": "supported", "card": "loom-fun/z-loom"}, gates),
           "loom card, ungated", "no verdict is the ruling's default")
        eq(status_label({"recipe": "loom", "status": "supported"}, gates),
           "loom card, ungated", "a row with no card id cannot be called gated")
        eq(status_label({"recipe": "llamacpp", "status": "supported", "card": "loom-fun/x-loom"}, gates),
           "supported", "the gate is a Loom-only question")
        eq(status_label({"recipe": "loom", "status": "arch-not-accepted", "card": "loom-fun/x-loom"}, gates),
           "arch-not-accepted", "a gate cannot promote a row the architecture already refused")
        eq(loom_gates("/nonexistent/loom.json"), {}, "a missing registry labels nothing gated")

    arm_scratch = [arm_arch, arm_truncated, arm_not_gguf, arm_pick, arm_split, arm_classify,
                   arm_loom_model_json, arm_non_text_note, arm_quality_notes, arm_supported_rows_are_resolvable, arm_diff,
                   arm_accepted_self_expiring, arm_cache_roundtrip, arm_status_label]
    for fn in arm_scratch:
        arm(fn.__name__.replace("arm_", ""), fn)
    print(f"lemonade_coverage self-test: {n - fails}/{n} arms passed")
    return 0 if fails == 0 else 1


# ---------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    ap.add_argument("--refresh", action="store_true", help="network: re-resolve every entry")
    ap.add_argument("--check", action="store_true", help="offline: regressions against the committed baseline")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--models-file", help="a server_models.json to read instead of the pinned catalogue")
    ap.add_argument("--pin", help="catalogue commit (default: the newest commit touching it)")
    ap.add_argument("--snapshot", default=str(SNAPSHOT))
    ap.add_argument("--baseline", default=str(BASELINE))
    ap.add_argument("--registry", default=str(REGISTRY))
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--recipe", action="append", default=None, help="restrict to a recipe (repeatable)")
    ap.add_argument("--only", action="append", default=None, help="restrict to entries whose id contains this")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--offline", action="store_true", help="never touch the network")
    ap.add_argument("--write-snapshot", action="store_true")
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--check-against-baseline", action="store_true")
    ap.add_argument("--refresh-http", action="store_true", help="ignore the HTTP cache")
    ap.add_argument("--min-interval", type=float, default=0.25)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    if args.check:
        if args.models_file:
            ap.error("--check reads the snapshot. Use --models-file with --check-against-baseline.")
        return cmd_check(args)
    if args.check_against_baseline and not (args.models_file or args.refresh):
        ap.error("--check-against-baseline requires --models-file or --refresh")

    fetcher = Fetcher(cache=pathlib.Path(args.cache), offline=args.offline, min_interval=args.min_interval,
                      verbose=args.verbose)
    try:
        if args.models_file:
            models, err = load_json(args.models_file)
            if err or not isinstance(models, dict) or not models or not all(isinstance(v, dict) for v in models.values()):
                print(f"lemonade_coverage: {err or 'expected a nonempty catalogue of model objects'}", file=sys.stderr)
                return 2
            pin = args.pin or "local"
            accepted, gguf_of = accepted_archs(args.registry)
            entries = run(models, fetcher, accepted, gguf_of, only=args.only, recipes=args.recipe)
        elif args.refresh:
            return cmd_refresh(args, fetcher)
        else:
            snap, err = load_json(args.snapshot)
            if err:
                print(f"lemonade_coverage: {err} (run --refresh to fetch, or --models-file for an offline copy)",
                      file=sys.stderr)
                return 2
            recorded = snap.get("entries")
            if not isinstance(recorded, dict):
                print("lemonade_coverage: the snapshot carries no entries object", file=sys.stderr)
                return 2
            pin = snap.get("pin", "")
            entries = [dict(id=k, **v) for k, v in sorted(recorded.items())
                       if (not args.recipe or v.get("recipe") in args.recipe)
                       and (not args.only or any(s.lower() in k.lower() for s in args.only))]
            entries = [{"id": e["id"], "recipe": e.get("recipe", ""), "status": e.get("status", ""),
                        "arch": e.get("arch", ""), "file": e.get("file", ""), "detail": e.get("detail", ""),
                        **({"tensors": e["tensors"]} if "tensors" in e else {}),
                        **({"card": e["card"]} if "card" in e else {})} for e in entries]
        print(table(entries))
        print()
        for line in summary_lines(entries):
            print(line)
        if args.json:
            print(json.dumps({"pin": pin, "summary": summarise(entries), "entries": entries}, indent=1))
        if args.check_against_baseline:
            return check_resolved(models, pin, entries, args)
        return 0
    except FetchError as e:
        print(f"lemonade_coverage: {e.why()} ({e.url})", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
