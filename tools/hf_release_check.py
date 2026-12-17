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
"""hf_release_check.py -- does a published Hugging Face repo meet the publishing gate (docs/publishing-gate.md)?

The gate is six boxes, each one an artefact rather than a promise:

  1. licence      the base model's licence tag says what is required; the repo must declare the same licence and
                  carry the licence file Apache-2.0 4(a) (or the Qwen Community License notice) obliges it to ship.
                  The file's TEXT is judged, not just its name (owner ruling, 2026-12-11): each family in LICENCES
                  carries `marks`, the phrases that identify its text, so a repo declaring `mit` over an Apache
                  text is a positive mismatch (fail) rather than a pass a file name bought. Text whose marks no
                  family carries is cannot-tell -- never a pass, never a fail -- and a custom licence is made
                  judgeable by registering its family (`license: other` + `license_name: <key>`, required file
                  name, marks); unregistered, it stays red. Where the upstream ships NO licence text, the
                  owner's waiver (2026-12-15) is the card line `licence-file-waived: <repo>@<40-hex> -- why`:
                  `waived` only if that repo is in the chain and ships no non-empty licence file at that rev.
  2. base_model   metadata chain present and terminating at a source repo outside our org -- a quant of an
                  unknown parent is not a release.
  3. gguf         GGUF bytes in the repo, or a Loom card that pins a GGUF by repo + revision + sha256; and a
                  recorded recipe (quantizer command, tensor overrides, source sha256) in the README.
                   Two tiers of provenance for box 3 (owner ruling, 2026-12-11):
                     * a MIRROR is held to bytes -- every .gguf must match upstream at the pinned revision by
                       sha256, because a mirror that does not match is not a mirror;
                     * OUR OWN CONVERSION is held to the card's recipe: quantizer command + source sha256 in the
                       README, or a `model.json.lock` pin naming repo + revision + sha256. Where the recipe cannot
                       name the bytes, behaviour evidence stands in -- and it must be OURS, not the card's: a logged
                       run of our own same-top-1 >= 95 % against full precision, recorded in
                       `registry/quality-runs.json` as {repo: {top1, run, at}} with `run` naming a log a reader can
                       open (owner ruling, 2026-12-11 22:00 AST: "a self-reported same-top-1 does not stand in for
                       provenance; behaviour evidence counts only when WE measured it"). A number typed on the
                       card is informational and is reported as such, never as evidence. An unmeasured row, or a
                       run under the bar (ZAYA1 Q8_0 at 91.6 % is the worked case), is held back and never
                       published. The card's number itself is box 5's, NOT this box's: a conversion whose card carries
                       no measured row is red on `measured`, and that is
                       deliberately not turned into a demand to re-quantise -- re-deriving our own bytes means a
                       GPU re-quantisation and a new set of published digests, a publishing decision, not a
                       checker one. Do not "fix" this back into a single byte rule: the tiers exist because we
                       can re-derive a mirror's bytes but not our own history.

  3b. format      what a repo ships instead of GGUF. `model.q4nx` is a container, so a manifest must record which
                  bytes it is -- `model.json`, `model.json.lock` or `plan.json` (the NPU bundle's format), and that
                  manifest must carry a sha256 for the container. A plan.json that says how to shape the bytes but
                  not which bytes they are is the failure this box exists for: its presence alone is not
                  provenance. Waived, not failed, on a repo whose bytes are GGUF (`applies=False`), so it never
                  prints a box it does not have.

  4. loom         a PUBLIC Loom card in the same model family (a repo carrying model.json + model.json.lock; a
                  private card is visible only to an authenticated reader, so it counts for none), or one of
                  the two documented hatches: `no-loom-yet: <arch> -- #issue` (no Loom path exists for this
                  architecture yet) or `declined: <reason>` (not a release: an input to a card, an experiment, a
                  superseded quant). A hatch is recorded on the card with its reason, or it does not exist.
  4b. mirror      a repo we only re-host: `mirror: <owner>/<repo>@<40-hex revision> -- what we did NOT do`.
                  A mirror is a declaration about provenance, not a pass: it reports `mirrored`, never `ok`,
                  and the upstream repo, the full revision and a reason are all required. If the card also
                  carries our own quantisation recipe, the declaration still stands but is warned as a
                  contradiction (a recipe says we made the bytes, a mirror says we did not).
  5. measured     quality (KLD / same-top-1 against a reference named by path or sha, instrument and ISA stated;
                  the same-top-1 must be a NUMBER >= 95 %, the owner's bar: a stated number below it fails with
                  `held`, because a conversion under the bar is held back rather than published;
                  a sha only counts on a line that names the reference, so a build id is not a reference)
                  and speed (decode and prefill in tok/s) rows in the README -- NUMERIC rows, not rows that say
                  `unmeasured`; loom-skills#1724: `loom-card/3` has no `quality` block, so the README table is
                  where the evidence lives until it does, and a card that admits it has no number has not
                  measured anything.
  6. sweet spot   the candidate shown against at least one higher-quality and one faster/smaller rung on the
                  same reference and instrument, with the selection rule and its arithmetic named -- or a
                  one-line declaration that the pick is deliberately quality-first or speed-first. The pick
                  row the ladder advertises must itself measure >= 95 % same-top-1 in the ladder's top-1
                  column: a bold pick under the bar is held (`sweet-spot-pick-under-bar`, `held`), because
                  the bar was otherwise read only from box 5's summary row while the card pointed at a
                  worse rung. Under `--card-dir`, a `model.json.lock` staged beside the draft README is the
                  lock boxes 3 and 6 read (as the draft's licence files are), so a re-quant card whose new
                  quant is not live yet is judged on the package it will publish (measured 2026-12-17,
                  engine#3723: O8 qwen2.5-vl-3b Q8_0 read `pick-not-published` while the live lock still
                  pinned Q4_K_M).

This tool reads; it never writes a repo, a card or a file. Every request is a GET on the public HF API (plus
`/raw/main/README.md`), the token comes from HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) and is never printed -- not in
the report, not in an error. A repo it cannot judge exits 2, not 0: "could not look" is never a pass.

    tools/hf_release_check.py 1bit-MONSTER/A 1bit-MONSTER/B [--org 1bit-MONSTER] [--json] [--verbose]
    tools/hf_release_check.py 1bit-MONSTER/A --card-dir ~/hf-card-drafts   # judge a local draft, prove before upload
    tools/hf_release_check.py --check-registry   # no network: every quality-runs row's `run` must resolve
    tools/hf_release_check.py --self-test

Exit: 0 every repo passes, 1 a repo fails the gate (named, with the box), 2 cannot tell (no token, no network,
a listing that did not load), 3 cannot tell about the drafts (`--card-dir` is one draft's directory, or resolved no
draft at all, so every box would have been judged against the live cards).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

API = "https://huggingface.co/api/models"
RAW = "https://huggingface.co/%s/raw/main/%s"
USER_AGENT = "1bit-engine-hf-release-check/1 (+https://github.com/1bit-MONSTER/engine)"
ENGINE_REPO = "1bit-MONSTER/engine"
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
DEPTH_LIMIT = 6

# A licence tag names an obligation, not a string: Apache-2.0 4(a) says ship a copy of the License, the Qwen
# Community License 1.0 says ship the agreement and keep the notice. `family` is what a derived quant must
# declare; `files` is what must exist in the repo for that family.
LICENCES = {
    # `marks` are the phrases that identify a licence's TEXT (all must appear, case-folded). They are what
    # turns "a file named LICENSE exists" into "the file is the licence the card declares": a declared
    # `mit` next to an Apache text is a positive mismatch and fails, while text this gate cannot name is
    # cannot-tell -- never a pass, never a fail (owner ruling, 2026-12-11, engine#3723).
    "apache-2.0": {"family": "apache-2.0", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENSE-APACHE", "COPYING"),
                   "marks": ("apache license", "version 2.0")},
    "mit": {"family": "mit", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING"),
            "marks": ("permission is hereby granted, free of charge",)},
    "bsd-3-clause": {"family": "bsd-3-clause", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING"),
                     "marks": ("redistribution and use in source and binary forms", "neither the name")},
    "bsd-2-clause": {"family": "bsd-2-clause", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING"),
                     "marks": ("redistribution and use in source and binary forms",)},
    "cc-by-4.0": {"family": "cc-by-4.0", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt"),
                  "marks": ("creative commons attribution 4.0",)},
    "gemma": {"family": "gemma", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt", "USE_POLICY.md"),
              "marks": ("gemma terms of use",)},
    "llama3.1": {"family": "llama3.1", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt"),
                 "marks": ("llama 3.1 community license",)},
    "llama3.2": {"family": "llama3.2", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt"),
                 "marks": ("llama 3.2 community license",)},
    "llama3.3": {"family": "llama3.3", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt"),
                 "marks": ("llama 3.3 community license",)},
    "llama4": {"family": "llama4", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt"),
               "marks": ("llama 4 community license",)},
    "qwen-community-1.0": {"family": "qwen-community-1.0", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt"),
                           "marks": ("qwen community license",)},
    "qwen-research": {"family": "qwen-research", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt"),
                      "marks": ("qwen research",)},
    # The marks are a PHRASE of the text, not the company name: `("deepseek", "license")` matched DeepSeek-R1's own
    # MIT LICENSE (1064 B, "MIT License / Copyright (c) 2023 DeepSeek / Permission is hereby granted ...") and failed a
    # repo that correctly declares `mit` (review 2026-12-12). `DEEPSEEK LICENSE AGREEMENT` is the text's own heading.
    "deepseek": {"family": "deepseek", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt"),
                 "marks": ("deepseek license agreement",)},
    # -- registered custom families: a card declaring `license: other` + `license_name: <key>` lands on one of
    # -- these, and passes box 1 only when its licence file is present AND its text is that licence. Until a
    # -- family is registered here it stays red, so a new one is a one-line registration, not a special case.
    "lfm1.0": {"family": "lfm1.0", "label": "LFM Open License v1.0",
               "files": ("LICENSE", "LICENSE.md", "LICENSE.txt"),
               "marks": ("lfm open license",)},
    "nvidia-nemotron-open-model-license": {"family": "nvidia-open-model-license",
                                           "label": "NVIDIA Open Model License (Nemotron naming)",
                                           "files": ("LICENSE", "LICENSE.md", "LICENSE.txt"),
                                           "marks": ("nvidia open model license",)},
    "nvidia-open-model-license": {"family": "nvidia-open-model-license",
                                  "label": "NVIDIA Open Model License",
                                  "files": ("LICENSE", "LICENSE.md", "LICENSE.txt"),
                                  "marks": ("nvidia open model license",)},
    # DeepSeek-Coder-V2's own card key for the DEEPSEEK LICENSE AGREEMENT: an alias of `deepseek` (no marks of its
    # own, so the text still fingerprints as `deepseek`). Unregistered, the chain reached no family -> cannot-tell.
    "deepseek-license": {"family": "deepseek", "label": "DeepSeek License Agreement",
                         "files": ("LICENSE", "LICENSE.md", "LICENSE.txt")},
    "tongyi-qianwen": {"family": "tongyi-qianwen", "label": "Tongyi Qianwen License Agreement",
                       "files": ("LICENSE", "LICENSE.md", "LICENSE.txt"),
                       "marks": ("tongyi qianwen license agreement",)},
    "apple-amlr": {"family": "apple-amlr", "label": "Apple Machine Learning Research licence",
                   "files": ("LICENSE", "LICENSE.md", "LICENSE.txt"),
                   "marks": ("apple machine learning research",)},
    "other": {"family": None, "files": ("LICENSE", "LICENSE.md", "LICENSE.txt")},
}
LICENCE_FILE_RE = re.compile(r"^(LICEN[CS]E|COPYING|NOTICE|USE_POLICY)([-_.0-9A-Za-z]*)?(\.(md|txt|rst))?$", re.I)
# A licence for a COMPONENT is not the model's licence: our Loom repos ship `LICENSE-programs.md` (MIT, for the
# .loom programs) beside Apache-2.0 weights, and reading that as the model licence turned a true "no model
# licence here" into a false "the file is the mit text, not apache-2.0" (measured 2026-12-11 over 109 repos).
COMPONENT_LICENCE_RE = re.compile(r"^(LICEN[CS]E|COPYING)[-_.](programs?|code|software|tools?|scripts?|examples?|docs?)",
                                  re.I)
QUANT_TAGS = ("q4_k_m", "q4_k_xl", "q4_k_s", "q5_k_m", "q5_k", "q6_k", "q8_0", "q4_0", "iq4_xs", "iq3", "f16", "bf16",
              "mxfp4", "nvfp4", "mxfp8", "awq", "gptq")


def norm_licence(card):
    """(declared string, family) from cardData: `other` is only meaningful with its license_name."""
    if not card:
        return None, None
    lic = (card.get("license") or "").strip().lower() or None
    name = (card.get("license_name") or "").strip().lower() or None
    # a front matter that names its licence only by `license_name:` (Qwen/Qwen2.5-VL-3B-Instruct: no `license:` key)
    # declares a custom licence all the same; reading it as no licence left the chain with nothing to reach (#3723)
    if lic is None and name:
        lic = "other"
    if lic == "other":
        key = name or "other"
        return ("other:" + name if name else "other"), (LICENCES.get(key) or {}).get("family")
    return lic, (LICENCES.get(lic) or {}).get("family", lic)


def required_files(family):
    return (LICENCES.get(family) or {}).get("files") or ()


def fingerprints():
    """[(family, marks)] most specific first: bsd-3-clause carries bsd-2-clause's phrase as well."""
    return sorted(((k, v["marks"]) for k, v in LICENCES.items() if v.get("marks")),
                  key=lambda kv: -len(kv[1]))


def fingerprint(text):
    """the licence family TEXT is, or None when this gate cannot name it.

    Markers, not a diff: a licence file is reformatted and re-wrapped by every vendor, but the phrases that
    make it that licence survive. None is the honest answer for a text we have no marks for, and it is what
    makes a custom licence cannot-tell instead of a false fail. The most specific family wins, so a 3-clause
    BSD text is not read as 2-clause."""
    low = (text or "").lower()
    if len(low) < 200:
        return None
    hits = []
    for fam, marks in fingerprints():
        if all(m in low for m in marks):
            # more marks = more specific; on a tie the family whose own phrase starts earliest wins, because a
            # derivative licence carries the original's grant sentence further down: Qwen Community License 1.0
            # repeats MIT's "permission is hereby granted" and was being read as MIT, failing a correct card.
            hits.append((-len(marks), min(low.index(m) for m in marks), fam))
    return min(hits)[2] if hits else None


def licence_texts(hf, repo, files, card_dir):
    """[(name, text)] for the licence files of REPO, read from the draft directory when they are drafts."""
    out = []
    for f in files:
        name = f[8:] if f.startswith("(draft) ") else f
        try:
            if f.startswith("(draft) ") and card_dir and os.path.exists(os.path.join(card_dir, name)):
                with open(os.path.join(card_dir, name), encoding="utf-8", errors="replace") as fh:
                    out.append((f, fh.read()))
            elif not f.startswith("(draft) "):
                out.append((f, hf.text(repo, name)))
        except Exception:  # a licence file that will not load is cannot-tell, not a fail
            continue
    return out


def licence_files(siblings):
    """the repo's MODEL licence files -- a component's licence (`LICENSE-programs.md`) is not one of them."""
    return [s for s in siblings if LICENCE_FILE_RE.match(os.path.basename(s))
            and not COMPONENT_LICENCE_RE.match(os.path.basename(s))]


def is_gguf(path):
    return path.lower().endswith(".gguf")


def is_card(siblings):
    """A Loom card carries model.json and its lock; a README with the word Loom is not a card."""
    names = set(siblings)
    return "model.json" in names and "model.json.lock" in names


FAMILY_STOP = set(QUANT_TAGS) | {"gguf", "loom", "quants", "quant", "mtp", "ud", "1bit", "monster", "model",
                                 "instruct", "chat", "the", "and", "for"}

# Marketing and shape words: sharing one of these says nothing about kinship. `Qwen3.8-Flash-Next` and
# `GLM-4.7-Flash-GGUF-loom` share exactly `flash`, and they are two vendors' models -- the 2026-12-01 audit
# read that shared word as "Qwen3.8 has a Loom card" and reported a green Loom box for a GLM card. A size
# (`27b`) is the same trap, and `sizes()` already guards it; this is the same guard for the words.
FAMILY_GENERIC = {"flash", "mini", "small", "large", "medium", "tiny", "nano", "micro", "pro", "max", "plus",
                  "ultra", "lite", "turbo", "base", "next", "preview", "exp", "experimental", "thinking",
                  "reasoning", "reasoner", "coder", "math", "vision", "vl", "omni", "audio", "speech",
                  "embedding", "rerank", "reranker", "guard", "draft", "drafter", "eagle", "distill",
                  "distilled", "spec", "speculative", "text", "hf", "latest", "stable", "release"}
FAMILY_STOP |= FAMILY_GENERIC
SIZE_TOKEN = re.compile(r"^\d+(?:\.\d+)?b$")


def family_tokens(repo):
    """'1bit-MONSTER/Qwen3.8-27B-Q4_K_M-MTP-Q6K-GGUF' -> {'qwen3.8', '27b'}; enough to say 'same family'.

    Words, not a model registry: a token is a real word of the name with the quant/format noise, the marketing
    words (`flash`, `mini`, `next`, `instruct`) and the bare vendor prefix removed. What is left is the family.
    The size guard in `same_family` is what keeps Qwen2.5-Coder-7B from matching Qwen2.5-Coder-1.5B."""
    name = repo.split("/")[-1].lower()
    return {t for t in re.split(r"[^a-z0-9.]+", name) if len(t) >= 2 and t not in FAMILY_STOP}


def sizes(repo):
    return set(re.findall(r"\d+(?:\.\d+)?b(?![a-z])", repo.split("/")[-1].lower()))


def same_family(a, b):
    """Shared non-generic, non-size word (the vendor/family name) AND, when both carry a size, a shared size.

    One shared generic word is not a family, and neither is one shared size: the match must contain a token
    that survives `FAMILY_STOP`, i.e. the name the two repos actually have in common (`qwen3.8`, `inkling`).
    """
    shared = family_tokens(a) & family_tokens(b)
    if not shared:
        return []
    named = {t for t in shared if len(t) >= 3 and re.search(r"[a-z]", t) and not SIZE_TOKEN.match(t)}
    if not named:
        return []
    sa, sb = sizes(a), sizes(b)
    if sa and sb and not (sa & sb):
        return []
    # A size on ONE side only is the same trap in the other direction. `Qwen3.8-Flash-Next-UD-Q4_K_XL` shares
    # `qwen3.8` with every other Qwen3.8 repo, and it is a different MODEL from `Qwen3.8-27B`, not a container
    # of it: a name token cannot bridge a size, so a 27B Loom card must not answer this repo's box 4. Cards and
    # quants of one model (both carry the size, or neither does) still match.
    if bool(sa) != bool(sb):
        return []
    return sorted(named)


NAV_BLOCK = re.compile(r"<!--\s*([a-z0-9-]+):start\s*-->.*?<!--\s*\1:end\s*-->", re.S | re.I)


def evidence_text(text):
    """The repo's own body: the shared family/nav blocks (a sibling's description, the family table) are not
    evidence about THIS artifact -- an Inkling sub-artifact was matching the flagship card's 'speed variant' line."""
    return NAV_BLOCK.sub("\n", text)


REFERENCE_PATH = re.compile(r"[\w./-]+\.(?:kld|npy|npz|pt|pth|bin|safetensors|jsonl|log|txt)\b")
REFERENCE_SHA = re.compile(r"\b(?=[0-9a-f]*[a-f])[0-9a-f]{8,64}\b")
# A hash counts only where the card is talking about the reference: `vs`, `against`, `compared to`, or the word
# “reference” itself. Any hex token was enough before, so a llama.cpp build id or a quantised file's sha256
# satisfied the test and a card whose reference nobody recorded went green (engine#4117).
REFERENCE_CUE = re.compile(r"\breference\b|\bvs\.?\b|\bversus\b|\bagainst\b|\bcompared (?:with|to)\b", re.I)

# `engine build `7c4f4885`` next to `against the BF16 of Qwen/Qwen3-4B` is the instrument, not the reference —
# and every Loom card names its engine pin in the same sentence as its quality row, so without this the
# sentence rule still credits the build (engine#4117).
REFERENCE_NOT_A_REF = re.compile(r"(?:\bbuild|\bpin|\bengine|\bfork|llama\.cpp)\W*$", re.I)


def reference_named(text):
    """`ref-mini-f32factors-512x16.kld`, `base-bf16.kld`, `22ab9aac...` -- a reference has a name or a hash.

    The word "reference" is not a name: `| Same top-1 | reference-unrecorded |` used to satisfy the reference
    test, i.e. the card scored against a file nobody recorded and the box went green on the admission.

    A hash is only a reference's hash where the card says so on that line: `build `5776842df`` is a llama.cpp
    build and `Zamba2-7B-Instruct-Q8_0.gguf` sha256 `5f3c...` is a file this repo publishes, and either of them
    used to name the reference (engine#4117).
    """
    body = evidence_text(text)
    m = REFERENCE_PATH.search(body)
    if m:
        return m.group(0)
    for line in body.splitlines():
        if not REFERENCE_CUE.search(line):
            continue
        # A cue and a hash on one line is not enough: our cards are hard-wrapped-free paragraphs, so a whole
        # paragraph is one line and a `vs` in one sentence would license a build id in the next. Scope to the
        # sentence, and leave table rows alone (no sentence punctuation to split on).
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            if not REFERENCE_CUE.search(sentence):
                continue
            for m in REFERENCE_SHA.finditer(sentence):
                if REFERENCE_NOT_A_REF.search(sentence[:m.start()]):
                    continue
                return m.group(0)
    return None


TOPP1_BAR = 95.0  # the owner's quality bar (2026-12-11): same-top-1 vs full precision, or held back
# Our own measured runs, keyed by bare repo name: {repo: {top1, run, at}}. A card's typed number is not evidence
# (owner ruling 2026-12-11 22:00 AST); only a run we logged is. Absent or unreadable file = no runs = no evidence,
# which fails closed rather than silently promoting every card that types a number.
QUALITY_RUNS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                                 "registry", "quality-runs.json")
_quality_runs: dict[str, dict] | None = None


def quality_runs() -> dict[str, dict]:
    global _quality_runs
    if _quality_runs is None:
        try:
            with open(QUALITY_RUNS_PATH, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            data = {}
        _quality_runs = {k: v for k, v in data.items()
                         if isinstance(v, dict) and not k.startswith("_")}
    return _quality_runs


def set_quality_runs(runs: dict[str, dict] | None) -> None:
    """Replace the loaded runs (the self-test's fixtures); None re-reads the file on next use."""
    global _quality_runs
    _quality_runs = runs


def our_run(repo: str) -> dict | None:
    """The recorded run for this repo, matched on the bare name or the full `org/name`."""
    runs = quality_runs()
    return runs.get(repo.split("/")[-1]) or runs.get(repo)


REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)


def _git_ignored(path: str, root: str = REPO_ROOT) -> bool:
    """True when git ignores `path` under `root` (`git check-ignore`), so `git add -A` would skip it.

    `.gitignore:19` is `*.log`, and a file that exists on the author's disk while git ignores it never reaches
    the commit: the JSON stays, the evidence does not (BACKLOG 12-14 pi-gufo, the #4473 review). Such a path is
    no more openable to a reader than a missing one. A box without git, or a root that is not a work tree,
    cannot tell: returns False and exists() alone decides.
    """
    try:
        r = subprocess.run(["git", "-C", root, "check-ignore", "-q", "--", path],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def run_resolves(run: dict | None, root: str = REPO_ROOT) -> bool:
    """Does the run's `run` point at something a reader can actually open (engine#3723 review)?

    The registry's own `_doc` defines `run` as "a log a reader can open", and until #4473's review nothing
    checked it: five rows pointed at `registry/quality-runs/<repo>/quant-Q8_0.log` while the branch carried
    only `run.md`, so the pointer 404'd and the gate still read the row as evidence. A `.gitignore`d `*.log`
    is the everyday way this happens -- `git add` skips it silently, the JSON stays, the evidence does not --
    so an ignored path is refused even when the file is on this disk (BACKLOG 12-14 pi-gufo).
    A repo-relative path must exist in the tree; an http(s) URL is taken at its word, because the reader can
    open that too and this tool does not fetch.
    """
    if not run:
        return False
    where = str(run.get("run") or "").strip()
    if not where:
        return False
    if re.match(r"^[a-z][a-z0-9+.-]*://", where, re.I):
        return True
    if _git_ignored(where, root):
        return False
    return os.path.exists(os.path.join(root, where))


def quality_run_problems(registry_path: str = QUALITY_RUNS_PATH, root: str = REPO_ROOT) -> list[str]:
    """Every registry row whose `run` a reader cannot open -- missing or git-ignored (BACKLOG line 416).

    `run_resolves` already refuses such a row when the gate checks that repo's card, but nothing failed the commit
    that added the row: `.gitignore:19` is `*.log`, `git add -A` skips it silently, the JSON is committed with its
    evidence absent. This is the registry's own check -- the gate predicate applied to every row of the file.
    """
    try:
        with open(registry_path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        return ["registry %s unreadable: %s" % (registry_path, exc)]
    if not isinstance(data, dict):
        return ["registry %s: top level is not an object" % registry_path]
    problems = []
    for repo, run in sorted(data.items()):
        if repo.startswith("_"):
            continue
        if not isinstance(run, dict):
            problems.append("%s: row is not an object" % repo)
            continue
        if not run_resolves(run, root=root):
            problems.append("%s: run %r does not resolve to a file a reader can open (missing or git-ignored)"
                            % (repo, str(run.get("run") or "")))
    return problems
# `93.627 ± 0.382 %` is a mean and its uncertainty: the MEAN is the number followed by `±`, so a cell is read
# left to right for the first number followed by `±` or `%` -- reading `0.382 %` instead cost a 93.6 % card a
# 0.4 % verdict (measured 2026-12-11).
TOPP1_PCT = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:±|%)")
TOPP1_FRACTION = re.compile(r"(?<![\d.])(0\.\d+)(?![\d.])")


def same_top1_pct(text):
    """the percentage a card's own same-top-1 row states, or None when it states no number.

    A number is what makes it behaviour evidence: `97.8 %` passes the bar, `91.6 %` is held back, and a row
    that says `same top-1 | unmeasured` has not measured anything (box 5 catches that as a missing row).
    Only a number next to a `%` counts -- a row like `KLD 0.00672, same top-1 92.641 %` must read 92.641, and
    a KLD is not a top-1 just because it sits in the same cell. A bare fraction (0.978) is read as a
    percentage only when the row has no `%` at all."""
    for line in (text or "").splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 3 or not re.search(r"top[- ]?1|same top", cells[1], re.I):
            continue
        body = cells[2:]
        for cell in body:
            if UNMEASURED_CELL.search(cell):
                continue
            m = TOPP1_PCT.search(cell)
            if m:
                return float(m.group(1))
        for cell in body:
            if UNMEASURED_CELL.search(cell) or "%" in cell:
                continue
            m = TOPP1_FRACTION.search(cell)
            if m:
                return float(m.group(1)) * 100.0
    return None


def top1_cell_pct(cell):
    """the same-top-1 percentage a single table cell states, or None when it states no percentage.

    Only a stated percentage counts: `77.6 %` is one, `0.776` is the fraction form of the same number, and an
    admission (`unmeasured`) is no number at all. A bare integer in a test ladder (`| 9 |`) is not a percentage
    and is not read as one -- the ladder examples in the self-test use small integers as stand-ins, and reading
    `9` as 9 % would fail ladders that never claimed a same-top-1 at all."""
    if not cell or UNMEASURED_CELL.search(cell):
        return None
    m = TOPP1_PCT.search(cell)
    if m:
        return float(m.group(1))
    if "%" in cell:
        return None
    m = TOPP1_FRACTION.search(cell)
    return float(m.group(1)) * 100.0 if m else None


def readme_evidence(text):
    """What the README actually shows: a quality row, a speed row, and how complete the sweep is.

    Deliberately shallow: this tool can see a KLD number and a tok/s number, it cannot re-run the instrument.
    So every finding names the string it matched, and the gate's own escape hatches stay available when the
    evidence is in a linked issue instead of on the card."""
    low = evidence_text(text).lower()
    ev = {
        "kld": bool(re.search(r"\bkld\b|kl[- ]divergence", low)),
        "top1": bool(re.search(r"top[- ]?1|same top[- ]?p|top token", low)),
        "reference": bool(reference_named(text)),
        "quality_instrument": bool(re.search(r"llama-perplexity|kl-divergence|perplexity", low)),
        "decode": bool(re.search(r"\bdecod(e|es|ed|ing)\b", low)),
        "prefill": bool(re.search(r"prefill|pp512|prompt processing", low)),
        "tok_s": bool(re.search(r"tok/s|tokens/s", low)),
        "speed_instrument": bool(re.search(r"llama-bench|llama-cli|llama-server|1bit serve|loom-serve", low)),
        "device": bool(re.search(r"gfx\d{3,4}|strix halo|radeon 8060s|vulkan|rocm|amdgpu|cpu only|\bcpu\b", low)),
        "ctx_2k": bool(re.search(r"\b2k\b|2,?048|2048", low)),
        "ctx_32k": bool(re.search(r"\b32k\b|32,?768|32768", low)),
        "four_stream": bool(re.search(r"4[- ]stream|four streams|4 rows|--parallel 4|-np 4", low)),
        "mtp_state": bool(re.search(r"\bmtp\b|draft depth|draft-mtp|--spec-type|drafter", low)),
    }
    ev["quality"] = ev["kld"] and ev["top1"] and ev["reference"] and ev["quality_instrument"]
    ev["speed"] = ev["tok_s"] and ev["decode"] and ev["prefill"] and ev["speed_instrument"] and ev["device"]
    ev["sweep"] = ev["ctx_2k"] and ev["ctx_32k"] and ev["four_stream"] and ev["mtp_state"]
    return ev


UNMEASURED_CELL = re.compile(r"\bunmeasured\b|\bunrecorded\b|reference-unrecorded|provenance-unrecorded|"
                             r"not measured|not recorded|\bn/?a\b|\bno data\b|\btbd\b", re.I)
# A cell that is ONLY the admission token (not a sentence explaining it). The explanation is the reason, and
# "not measured for these files" must not be mistaken for a second admission cell and discarded.
ADMISSION_ONLY = re.compile(r"^[*_`\s]*(?:unmeasured|unrecorded|reference-unrecorded|provenance-unrecorded|"
                            r"not measured|not recorded|n/?a|no data|tbd)[*_`\s.]*$", re.I)
NUMBER_CELL = re.compile(r"-?\d+(?:\.\d+)?")
QUALITY_METRIC = re.compile(r"\bkld\b|kl[- ]divergence|top[- ]?1|same top", re.I)
SPEED_METRIC = re.compile(r"tok/s|tokens/s", re.I)


def measured_rows(text):
    """Table rows that carry a metric AND a number, and the rows that admit theirs has none.

    The 2026-12-01 audit found this box satisfied by rows that say the opposite: `| prefill | unmeasured |`
    passed `prefill` and `| Same top-1 | reference-unrecorded |` passed `reference`, so a card that confesses
    it measured nothing scored the same as one that measured. A row is evidence only when a value cell carries
    a number; a row whose value says unmeasured/unrecorded is an admission and counts for nothing.

    An admission that also says WHY (`| prefill | unmeasured | not measured for these files |`) is honest about
    the gap, not a lie, so it is tracked per category in `admitted`. The gate can then stop demanding an
    instrument the row explicitly says it does not have, while a card with no measurement at all still fails.
    """
    quality = decode = prefill = 0
    admits = []
    admitted = {}
    admission_rows = []
    for head, rows in markdown_tables(evidence_text(text)):
        h = " ".join(head)
        for r in rows:
            line = " | ".join(r)
            q = bool(QUALITY_METRIC.search(h) or QUALITY_METRIC.search(line))
            d = bool(re.search(r"decode", h + " " + line, re.I))
            p = bool(re.search(r"prefill|pp512|prompt processing", h + " " + line, re.I))
            if not (q or d or p or SPEED_METRIC.search(h + " " + line)):
                continue
            if UNMEASURED_CELL.search(line):
                # a value cell that says unmeasured/unrecorded is an admission, unless another value cell in the
                # same row carries the number (`| pp512 (prefill) | 560.3 tok/s | n/a - no drafter |` is measured:
                # the n/a is the MTP state, not the result)
                value_cells = r[1:] or r
                if not any(NUMBER_CELL.search(c) and not UNMEASURED_CELL.search(c) for c in value_cells):
                    kind = "quality" if q else ("prefill" if p else ("decode" if d else None))
                    # a reason is a real sentence in a cell, not the metric label and not a bare admission token
                    reason = next((c for c in value_cells
                                   if len(c) >= 12 and len(c.split()) >= 3
                                   and not ADMISSION_ONLY.match(c) and c.strip() != r[0].strip()), "")
                    admits.append(line.strip())
                    admission_rows.append({"line": line.strip(), "kind": kind, "reason": reason})
                    if kind and reason:
                        admitted[kind] = True
                    continue
            # a value column, not the label column: `| prefill pp512 | -- |` has a number in the label, not a result
            if not any(NUMBER_CELL.search(c) for c in (r[1:] or r)):
                continue
            quality += 1 if q else 0
            decode += 1 if d else 0
            prefill += 1 if p else 0
    return {"quality": quality, "decode": decode, "prefill": prefill, "admissions": admits,
            "admitted": admitted, "admission_rows": admission_rows}


def markdown_tables(text):
    """[[header cells, [row cells, ...]], ...] -- separator row dropped."""
    tables, block = [], []
    for line in text.splitlines() + [""]:
        if line.strip().startswith("|") and line.count("|") >= 2:
            block.append(line)
            continue
        if len(block) >= 3:
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in block]
            head, rows = cells[0], [c for c in cells[1:] if not all(re.fullmatch(r":?-{2,}:?", x) for x in c)]
            if rows:
                tables.append([head, rows])
        block = []
    return tables


SWEET_PICK = re.compile(r"sweet spot|best overall|\*\*|this file|the default|start here", re.I)
SWEET_CRITERION = re.compile(r"sweet spot|best overall|best kld per|kld per gib|highest decode|quality/size|"
                             r"accuracy/speed|best accuracy", re.I)
SWEET_QUALIFIER = re.compile(r"not a quality pick|speed experiment|speed[- ]first|quality[- ]first|"
                             r"speed variant|deliberately|below our quality bar", re.I)
LADDER_METRIC = re.compile(r"\bkld\b", re.I)
LADDER_COST = re.compile(r"\bsize\b|\bgib\b|\bgb\b|tok/s|decode|bytes", re.I)


def sweet_spot(text, siblings=()):
    """Box 6, as far as a README can be read: a ladder table, both neighbours, and a named rule or a qualifier.

    A prose sentence that names two other quants is NOT enough: the gate asks for the candidate listed
    against its neighbours, scored on the same reference with the same instrument, and a prose sentence
    carries neither the row nor the instrument per row. That case reports `prose-only` so the author knows
    what is missing rather than being told there is nothing."""
    low = evidence_text(text).lower()
    crit = SWEET_CRITERION.search(low)
    qual = SWEET_QUALIFIER.search(low)
    ladders = []
    for head, rows in markdown_tables(evidence_text(text)):
        h = " ".join(head).lower()
        # a rung whose METRIC cell admits it is unmeasured (`| Q8_0 | 1 | unmeasured | 9 |`) is not a rung:
        # reading it as one let a 2-rung ladder (`rung | size | KLD` over the candidate plus one other arm) into
        # `3 >= 3`. The size cell is a number, so the test is on the metric column, not on the row.
        if LADDER_METRIC.search(h) and LADDER_COST.search(h):
            metric = next((i for i, c in enumerate(head) if LADDER_METRIC.search(c)), None)
            rows = [r for r in rows if metric is None or metric >= len(r)
                    or (NUMBER_CELL.search(r[metric]) and not UNMEASURED_CELL.search(r[metric]))]
        if LADDER_METRIC.search(h) and LADDER_COST.search(h) and len(rows) >= 3:
            # FIRST match wins: SWEET_PICK also matches a bolded model-name HEADER row (`| **Qwen3.8-27B** | ...`),
            # which made a ladder with both neighbours and the rule fail as `ladder-no-both-sides` (27B Q4_0 card,
            # 2026-12-04). Pick still has to be an interior row whose quant token is a published file.
            # An admission is never a pick: `**unmeasured**` carries the bold SWEET_PICK also matches, and picking
            # the apology row moved `both_sides` (cl-inkling, 2026-12-04), so cells that admit are dropped first.
            pick = next((i for i, r in enumerate(rows)
                         if SWEET_PICK.search(" ".join(c for c in r if not UNMEASURED_CELL.search(c)))), None)
            published = None
            if pick is not None:
                toks = set(re.findall(r"ud[-_]Q\d+_K(?:_[A-Z]+)?|Q\d+_K(?:_[A-Z]+)?|Q\d+_\d|IQ\d+_[A-Z]+|NVFP4|MXFP8|BF16",
                                      " ".join(rows[pick]), re.I))
                if toks:
                    published = any(any(t.lower().replace("-", "_") in sib.lower().replace("-", "_") for t in toks)
                                    for sib in siblings)
                else:
                    published = True  # "this file": no quant token to look for, so the row is the artifact
            # The pick row's OWN same-top-1, read from the ladder's top-1 column when the ladder has one: a card
            # that advertises a rung under the owner's bar as its pick is held back (fleet BACKLOG line 245,
            # measured 2026-12-15: the Mamba-370M-GGUF card bolded its 77.6 % Q6_K rung as the pick and box 6 read
            # it as a pass because the bar was only checked against the single summary row box 5 reads).
            top1_col = next((i for i, c in enumerate(head) if re.search(r"top[- ]?1|same top", c, re.I)), None)
            pick_top1 = None
            if pick is not None and top1_col is not None and top1_col < len(rows[pick]):
                pick_top1 = top1_cell_pct(rows[pick][top1_col])
            ladders.append({"rows": len(rows), "pick": pick, "both_sides": pick is not None and 0 < pick < len(rows) - 1,
                            "published": published, "header": head, "pick_top1": pick_top1})
    out = {"ladders": ladders, "criterion": crit.group(0) if crit else None, "qualifier": qual.group(0) if qual else None}
    # A qualifier is a one-line claim ABOUT a pick, so it needs a pick to qualify: a ladder with both neighbours, or a
    # named selection rule. Without either it is prose that no row backs -- "This repo publishes quality-first." on a
    # card with 0 ladder rows took box 6 to pass, because the qualifier branch was tested before the ladder and
    # prose-only branches (fleet BACKLOG 12-11, measured: declared-quality-first -> pass).
    backed = bool(crit) or any(l["both_sides"] for l in ladders)
    if ladders and crit and any(l["both_sides"] for l in ladders):
        out["verdict"] = "measured"
        if not all(l["published"] is not False for l in ladders):
            out["verdict"] = "pick-not-published"
        # The advertised pick is itself under the owner's bar: the ladder brackets one candidate, but that
        # candidate is a rung the gate holds back, so the card cannot present it as the sweet spot (fleet BACKLOG
        # line 245). This runs only when the card names a quality selection rule, so a qualifying sentence does not
        # override it (the Mamba-370M card that raised line 245 says "Below our quality bar" while bolding a 77.6 %
        # pick); the declared speed-first / quality-first qualifier branch below is for a card with no such rule,
        # and a recorded `gate-waived: sweet_spot` decision waives this box like any other fail.
        under = [l for l in ladders if l["both_sides"] and l.get("pick_top1") is not None
                 and l["pick_top1"] < TOPP1_BAR]
        if under:
            out["verdict"] = "pick-under-bar"
            out["pick_top1"] = under[0]["pick_top1"]
    elif qual and backed:
        out["verdict"] = "declared-speed-first" if re.search(r"speed[- ]first|speed experiment|speed variant|not a quality pick|below our quality bar", low) else "declared-quality-first"
    elif qual:
        out["verdict"] = "qualifier-unbacked"
    elif ladders:
        out["verdict"] = "ladder-no-both-sides" if not any(l["both_sides"] for l in ladders) else "ladder-no-criterion"
    elif re.search(r"\b(iq4_xs|q5_k_m|q6_k|q8_0|nvfp4)\b", low) and re.search(r"\blkld\b|\bkld\b", low):
        out["verdict"] = "prose-only"
    else:
        out["verdict"] = "unmeasured"
    return out


def stored_token():
    """`hf auth login` writes the token here; read it only when the environment has none, never print it."""
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    for p in (os.path.join(home, "token"), os.path.join(home, "huggingface", "token")):
        try:
            with open(p) as f:
                t = f.read().strip()
            if t:
                return t
        except OSError:
            continue
    return None


class HF:
    """GET-only client. The token is read once and never interpolated into a message."""

    def __init__(self, token=None, timeout=60):
        self.token = token or next((os.environ[v] for v in TOKEN_VARS if os.environ.get(v)), None) or stored_token()
        self.timeout = timeout
        self.cache = {}

    def _headers(self):
        h = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        if self.token:
            h["Authorization"] = "Bearer " + self.token
        return h

    def json(self, path):
        if path in self.cache:
            return self.cache[path]
        req = urllib.request.Request(API + path, headers=self._headers())
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            self.cache[path] = json.load(r)
        return self.cache[path]

    def text(self, repo, path="README.md"):
        key = "txt:" + repo + "/" + path
        if key in self.cache:
            return self.cache[key]
        req = urllib.request.Request(RAW % (repo, path), headers=self._headers())
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            self.cache[key] = r.read().decode("utf-8", "replace")
        return self.cache[key]

    def github_issue_exists(self, issue):
        """Whether `#issue` exists in the engine repository (BACKLOG line 232: the hatch's issue must be real)."""
        key = "ghissue:%d" % issue
        if key in self.cache:
            return self.cache[key]
        headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            headers["Authorization"] = "Bearer " + token
        url = "https://api.github.com/repos/%s/issues/%d" % (ENGINE_REPO, issue)
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.load(r)
        found = isinstance(data, dict) and data.get("number") == issue
        self.cache[key] = found
        return found


def repo_detail(hf, repo, revision=None):
    q = "/" + urllib.parse.quote(repo, safe="/") + "?blobs=true"
    return hf.json(q + ("&revision=" + urllib.parse.quote(revision, safe="") if revision else ""))


def reportable(box):
    """Does BOX get a line in the per-repo report? Not if it passed, and not if it never applied here
    (`applies=False` is the format box on a GGUF release): a waiver on every repo would hide the real one."""
    return box.get("verdict") != "pass" and box.get("applies", True)


def mirror_file_match(hf, files, upstream, revision):
    """([{'file','sha256','upstream_sha256'}], problems) for FILES' sha256 against UPSTREAM@REVISION.

    A declared mirror owes no quantizer command: what it owes is *the same bytes*. So box 3 compares hashes
    instead of asking how the file was made -- we did not make it. FILES is [(name, sha256)] from the repo's
    own listing. PROBLEMS separates the three facts a mismatch can actually be, because they need different
    verdicts: `differ` (both digests present, and different -- a fail), `absent` (upstream does not carry that
    name at the revision -- a fail), and `nodigest` (one side has no sha256 at all, so nothing was compared --
    cannot-tell; a git `blobId` is not a sha256 and never will match one). None means upstream would not load.
    """
    try:
        up = repo_detail(hf, upstream, revision)
    except urllib.error.HTTPError:
        return None, {"load": "upstream %s@%s would not load, so the bytes cannot be compared" % (upstream, revision)}
    theirs = {}
    for s in up.get("siblings") or []:
        # a `blobId` is a git object id, not a sha256, and never matches one -- keeping it here made the
        # comparison below report `differ` (a fail) for a comparison that never happened; `None` lands in
        # `nodigest` (cannot-tell), which is what the docstring above promises.
        theirs[s.get("rfilename")] = (s.get("lfs") or {}).get("sha256")
    rows = []
    problems = {"differ": [], "absent": [], "nodigest": []}
    for name, sha in files:
        other = theirs.get(name)
        rows.append({"file": name, "sha256": sha, "upstream_sha256": other})
        if name not in theirs:
            problems["absent"].append(name)
        elif not sha or not other:
            problems["nodigest"].append(name)
        elif sha != other:
            problems["differ"].append(name)
    return rows, problems


def base_names(detail):
    card = detail.get("cardData") or {}
    bm = card.get("base_model")
    names = [bm] if isinstance(bm, str) else list(bm or [])
    for t in detail.get("tags") or []:
        # relation tags (`base_model:finetune:<repo>`, and HF's `base_model:drafter:<repo>` on DFlash cards)
        # name a relationship, not another base-model link; taking split(":", 1)[1] would make `drafter:owner/repo`
        # a repo id, which HF answers HTTP 401 (measured 2026-12-17 on qwen3.5-35b-a3b-loom live tags).
        if t.startswith("base_model:") and not t.startswith(("base_model:quantized:", "base_model:finetune:",
                                                           "base_model:adapter:", "base_model:merge:",
                                                           "base_model:drafter:")):
            names.append(t.split(":", 1)[1])
    return sorted({n.strip() for n in names if n and "/" in n})


def walk_chain(hf, repo, org, bases=None):
    """[{'repo','licence','family','parent'}] from `repo` outward, and the terminals it reached.

    BASES overrides the repo's own base list, so a draft's front matter is what the chain is walked from."""
    chain, terminals, seen = [], [], set()
    queue = [(b, repo) for b in (base_names(repo_detail(hf, repo)) if bases is None else bases)]
    while queue and len(chain) < 24:
        name, parent = queue.pop(0)
        if name in seen:
            continue
        seen.add(name)
        try:
            d = repo_detail(hf, name)
        except urllib.error.HTTPError as e:
            chain.append({"repo": name, "parent": parent, "error": "HTTP %d" % e.code})
            continue
        lic, fam = norm_licence(d.get("cardData") or {})
        node = {"repo": name, "parent": parent, "licence": lic, "family": fam,
                "ours": name.split("/")[0] == org, "mirror": bool(re.search(r"-gguf$|-quants?$", name, re.I)),
                # whether the node's OWN claim has a file behind it: a `license:` field with no licence file is
                # a claim, not a licence, and box 1 must not fail our cited text against a claim (ruling 12-12)
                "licence_files": licence_files([s.get("rfilename", "") for s in (d.get("siblings") or [])])}
        chain.append(node)
        parents = base_names(d)
        if not parents:
            terminals.append(node)
        elif len(seen) < DEPTH_LIMIT * 4:
            queue += [(p, name) for p in parents if p not in seen]
    return chain, terminals


ISSUE_REF = re.compile(r"(?:#|issues/)(\d{2,6})\b")
# the declaration, plus up to three indented continuation lines (the gate block wraps)
NOLOOM_LINE = re.compile(r"no-loom-yet\s*[:：]\s*(.+(?:\n[ \t]+\S.*){0,3})", re.I)
# the architecture string: an explicit `arch:` / `model_type:` label, a backticked identifier, a class name, or
# the identifier the declaration leads with (`no-loom-yet: qwen4exp -- ...`)
ARCH_TOKEN = re.compile(r"(?:arch(?:itecture)?|model_type)\s*[:=]\s*[`\"']?([A-Za-z][\w.-]+)|"
                        r"`([A-Za-z][\w.-]{2,})`|"
                        r"\b([A-Z][A-Za-z0-9]*(?:ForCausalLM|ForConditionalGeneration|ForSeq2SeqLM))\b")
ARCH_LEAD = re.compile(r"^[`\"']?([A-Za-z][A-Za-z0-9_.-]{2,})")
# The documented form is `no-loom-yet: <arch> -- why -- #issue`, and the declaration usually sits inside a code
# span (`no-loom-yet: qwen35`), so the text after the colon opens MID-span and its next backtick CLOSES it. The
# architecture is the token the declaration leads with, and it is only accepted when what follows it is a
# separator -- a backtick, an em/en dash, `--`, a comma, `;`, `(`, `)` or end of line -- so prose that starts
# with a word (`see `qwen4exp``) still falls through to the labelled/backticked search below. Measured
# 2026-12-02: searching the tail for `\`token\`` first reported `base-bf16.kld` and `llama-bench` as the
# architecture for two cards that declare `qwen35`.
ARCH_LEAD_SHAPE = re.compile(r"^([A-Za-z][A-Za-z0-9_.-]{2,})(?=`|\s+--|\s*[\u2014\u2013]|,|;|\)|\s*\(|$)")
ARCH_NOT_A_NAME = {"this", "the", "none", "not", "model", "checkpoint", "n/a", "no", "arch", "architecture"}


def no_loom_yet(text):
    """The `no-loom-yet` hatch: (arch, issue, why) when the card declares it properly, else None/malformed.

    The docs ask the line for three things -- the architecture, why no Loom path exists, and the issue that
    tracks the port -- and until 2026-12-01 `check()` had no branch for it at all, so a repo for an unported
    architecture failed the Loom box forever with no path to green. A hatch that accepts `no-loom-yet: later`
    is a free pass out of the box, so a line missing its issue or its reason fails and says which is missing.
    """
    body = evidence_text(text)
    m = NOLOOM_LINE.search(body)
    if not m:
        return None
    tail = " ".join(m.group(1).split()).strip().rstrip("`\\*_ ")
    issue_m = ISSUE_REF.search(tail) or ISSUE_REF.search(body)   # `#3723` on the line, or the issue it links
    issue = int(issue_m.group(1)) if issue_m else None
    lead = ARCH_LEAD_SHAPE.match(tail)
    arch = lead.group(1) if lead and lead.group(1).lower() not in ARCH_NOT_A_NAME else None
    if not arch:
        arch_m = ARCH_TOKEN.search(tail)
        arch = next((g for g in arch_m.groups() if g), None) if arch_m else None
    words = [w for w in re.split(r"\W+", tail) if len(w) > 1]
    missing = []
    if not arch:
        missing.append("the architecture string")
    if not issue:
        missing.append("the tracking issue (`#NNNN`)")
    if len(words) < 6:
        missing.append("the reason (one sentence: why no Loom path exists)")
    if missing:
        return {"ok": False, "arch": arch, "issue": issue, "declared": tail,
                "why": "`no-loom-yet` is declared but missing " + ", ".join(missing)}
    return {"ok": True, "arch": arch, "issue": issue, "declared": tail}


_ARCH_NOISE = re.compile(r"[^a-z0-9]+")
_ARCH_CLASS = re.compile(r"(forcausallm|forconditionalgeneration|forseq2seqlm|forseq2clm)$")


def _arch_key(name):
    return _ARCH_CLASS.sub("", _ARCH_NOISE.sub("", str(name).lower()))


def hatch_arch_known(hf, repo, arch):
    """Is the architecture a `no-loom-yet` line declares the one the repository is actually built of?

    The hatch used to be shape only (engine#3724): `no-loom-yet: foobar-exp -- ... -- #1` waived the Loom box for
    an architecture that does not exist, so the one line that says "wait for the port" could be written by anyone
    about anything. The repository's own `config.json` names its architecture (`architectures` / `model_type`), so
    the declaration is checked against that -- True, False, or **None when config.json cannot be read**, because a
    GGUF-only repo often has none and a hatch must not fail for a file the repo does not ship.

    The comparison is a prefix match, not equality: a card declares the family it publishes (`qwen4exp`) while the
    config names the architecture (`qwen4`), and requiring equality would refuse the cards that are right today.
    """
    try:
        cfg = json.loads(hf.text(repo, "config.json"))
    except (urllib.error.URLError, OSError, ValueError):   # URLError covers HTTPError: a timeout is cannot-tell too
        return None
    if not isinstance(cfg, dict):
        return None
    names = [_arch_key(a) for a in (cfg.get("architectures") or []) if a]
    if cfg.get("model_type"):
        names.append(_arch_key(cfg["model_type"]))
    names = [n for n in names if n]
    if not names:
        return None
    want = _arch_key(arch)
    return any(want == n or want.startswith(n) or n.startswith(want) for n in names)


DECLINED_LINE = re.compile(r"\bdeclined\b", re.I)


def hatch_issue_known(hf, issue):
    """Whether the tracking issue a `no-loom-yet` hatch names exists on the engine repository.

    True / False, or None when the probe cannot tell (no client method, GitHub unreachable, rate limit): the hatch
    still waives in that case but records `issue_checked: false`, because an unreadable GitHub is not a missing issue.
    """
    probe = getattr(hf, "github_issue_exists", None)
    if probe is None:
        return None
    try:
        return bool(probe(issue))
    except urllib.error.HTTPError as e:
        return False if e.code == 404 else None
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return None


GATE_WAIVED_LINE = re.compile(r"(?:^|\n)[ \t>*-]*`?gate-waived\s*[:：][ \t]*(.+(?:\n[ \t]+\S.*){0,3})", re.I)
# The boxes a recorded decision may waive. `loom` has its own hatch (no-loom-yet), `format` is the bytes' own manifest
# and `base_model` is the provenance chain: none of those is a decision, so none is waivable by this line.
WAIVABLE_BOXES = ("licence", "gguf", "measured", "sweet_spot")


def gate_waivers(text):
    """[{boxes, issue, reason, ok, why}] for each `gate-waived:` line on the card.

    Form: `gate-waived: <box>[, <box>] -- <reason, one sentence> -- #<engine issue>`. The orchestrator's decisions under
    the owner's 2026-12-15 delegation (engine#3723) waive named boxes for named reasons; the line is the record. Like
    `no-loom-yet`, it needs a real reason and an issue that exists, and it only ever turns a box into `waived`."""
    out = []
    for m in GATE_WAIVED_LINE.finditer(text or ""):
        tail = " ".join(m.group(1).split()).strip().rstrip("`\\*_ ")
        head = re.match(r"([a-z_ ,]+?)\s*(?:--|[—–]|:)\s*(.*)$", tail, re.I)
        names = [b.strip().lower().replace(" ", "_") for b in (head.group(1) if head else "").split(",") if b.strip()]
        rest = head.group(2) if head else ""
        issue_m = ISSUE_REF.search(rest)
        reason = re.sub(r"(?:--|[—–])?\s*(?:#|issues/)\d{2,6}\b.*$", "", rest).strip(" -—–`*_")
        bad = [b for b in names if b not in WAIVABLE_BOXES]
        missing = []
        if not names:
            missing.append("the box(es) it waives")
        if bad:
            missing.append("only %s can be waived (not %s)" % ("/".join(WAIVABLE_BOXES), ", ".join(bad)))
        if not issue_m:
            missing.append("the decision's issue (`#NNNN`)")
        if len([w for w in re.split(r"\W+", reason) if len(w) > 1]) < 6:
            missing.append("the reason (one sentence)")
        w = {"boxes": [b for b in names if b in WAIVABLE_BOXES], "issue": int(issue_m.group(1)) if issue_m else None,
             "reason": reason, "ok": not missing, "declared": tail}
        if missing:
            w["why"] = "`gate-waived` is declared but missing " + "; ".join(missing)
        out.append(w)
    return out


def apply_gate_waivers(hf, r, readme):
    """Turn the boxes a well-formed, issue-backed `gate-waived` line names into `waived`; note every refusal."""
    for w in gate_waivers(readme):
        if not w["ok"]:
            r["notes"].append(w["why"])
            continue
        known = hatch_issue_known(hf, w["issue"])
        if known is False:
            r["notes"].append("`gate-waived` cites #%d, which does not exist on %s: nothing waived" % (w["issue"], ENGINE_REPO))
            continue
        for name in w["boxes"]:
            box = r["boxes"].get(name)
            if not box or box.get("verdict") in ("pass", "waived"):
                continue
            if name == "licence" and box.get("verdict") == "fail":
                # a positive mismatch is a wrong licence on the card, not an open question a decision can settle
                r["notes"].append("`gate-waived: licence` cannot waive a positive licence mismatch: %s" % box.get("why"))
                continue
            box.update(waived_from=box.get("verdict"), waived_why=box.get("why"), verdict="waived",
                       why="decision recorded on the card (#%d): %s" % (w["issue"], w["reason"]),
                       issue_checked=known is True)


def declined_hatch(text):
    """The `declined` hatch: the reason, when the card says it declined to publish this as a release.

    Same shape as `no-loom-yet` -- declared on the card, with the reason -- and it must be a statement about
    the repo, not the word "declined" used for a kernel or a shape: the word has to be followed by a colon or
    a dash and then a sentence. `declined: later` (no reason) and `declined to measure` are not declarations.
    The reason runs to the end of the paragraph, because the cards wrap at 100 columns.
    """
    lines = evidence_text(text).splitlines()
    for i, line in enumerate(lines):
        low = line.lower()
        m = DECLINED_LINE.search(low)
        if not m or re.search(r"\bnot\s+declined\b|\bdeclined\s+to\b", low):
            continue
        if m.start() > 80:            # the word must introduce the sentence, not trail a paragraph
            continue
        tail = re.sub(r"[`*_]|\*\*", "", line[m.end():])
        mm = re.search(r"[:—–-]\s*(.+)$", tail)
        if not mm:
            continue
        para = [mm.group(1)]
        for nxt in lines[i + 1:i + 6]:              # the rest of the paragraph: the cards wrap at 100 columns
            nxt = nxt.strip().lstrip(">").strip()
            if not nxt or nxt.startswith(("|", "#", "gate:", "```")):
                break
            para.append(nxt)
        reason = " ".join(" ".join(para).split()).strip(" .;")
        reason = re.sub(r"^[a-z-]{3,}:\s*", "", reason) or reason    # "speed-first: the boxes ..." reads as one sentence
        if len(reason) >= 25 and len(reason.split()) >= 6:
            return reason
    return None


# `mirror:` is a declaration line, so it is anchored: the word "mirror" is ordinary prose and must not turn a
# sentence into a provenance claim. Same shape as NOLOOM_LINE -- the declaration plus up to three wrapped lines.
MIRROR_LINE = re.compile(r"(?:^|\n)[ \t>*-]*mirror\s*[:：][ \t]*(.+(?:\n[ \t]+\S.*){0,3})", re.I)
MIRROR_TARGET = re.compile(r"([A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*)(?:@([^\s—–:;,`*]+))?")
MIRROR_HEX = re.compile(r"[0-9a-fA-F]{40}")


def mirror_hatch(text, org="1bit-MONSTER"):
    """The `mirror` hatch: (upstream, 40-hex revision, reason) when the card declares a pure re-host.

    A mirror is not a pass: it is a statement that these bytes are upstream's, unchanged, and that we did not
    quantise, convert or re-card them. The declaration is therefore held to the same evidence standard as a
    measurement: a bare `mirror: yes`, a short revision, or a missing reason is malformed and fails. The
    reason must say what we did NOT do -- that is the part a reviewer checks against the bytes.
    """
    body = evidence_text(text)
    m = MIRROR_LINE.search(body)
    if not m:
        return None
    tail = " ".join(m.group(1).split()).strip().rstrip("`\\*_ ")
    t = MIRROR_TARGET.match(tail)
    upstream = t.group(1) if t else None
    rev = (t.group(2) or "") if t else ""
    rest = tail[t.end():] if t else tail
    rm = re.match(r"\s*(?:[—–]|\s-{1,2}\s|:)\s*(.*)$", rest)
    reason = rm.group(1).strip(" `*_") if rm else ""
    missing = []
    if not upstream:
        missing.append("the upstream `<owner>/<repo>@<40-hex revision>`")
    if not MIRROR_HEX.fullmatch(rev or ""):
        missing.append("a full 40-hex revision")
    if upstream and upstream.split("/")[0] == org:
        missing.append("an upstream outside our own org (a repo cannot mirror itself)")
    if len(reason) < 20 or len(reason.split()) < 5:
        missing.append("the reason (one sentence: what we did NOT do)")
    declared = {"ok": not missing, "upstream": upstream, "revision": rev.lower() or None,
                "reason": reason, "declared": tail}
    if missing:
        declared["why"] = "`mirror` is declared but missing " + ", ".join(missing)
    return declared


LICWAIVE_LINE = re.compile(r"(?:^|\n)[ \t>*-]*`?licen[cs]e-file-waived\s*[:：][ \t]*(.+(?:\n[ \t]+\S.*){0,3})", re.I)


def licence_file_waiver(text):
    """The licence-file hatch: (upstream, 40-hex revision, reason) when the card records the owner's waiver.

    Owner ruling 2026-12-15 (engine#3723), "declare license and publish": where the upstream ships NO licence text
    (no licence file, or an empty one), the repo stays published, declares the licence the upstream card states and
    names the upstream repo@revision; we never invent a text. The hatch waives only the "file present" part of box
    1 and only when that is checkably true -- the declared licence must still match the chain, and the named
    upstream at that revision must ship no non-empty licence file. Same shape as `mirror:`.
    """
    m = LICWAIVE_LINE.search(text or "")
    if not m:
        return None
    tail = " ".join(m.group(1).split()).strip().rstrip("`\\*_ ")
    t = MIRROR_TARGET.match(tail)
    upstream = t.group(1) if t else None
    rev = (t.group(2) or "") if t else ""
    rest = tail[t.end():] if t else tail
    rm = re.match(r"\s*(?:[—–]|\s-{1,2}\s|:)\s*(.*)$", rest)
    reason = rm.group(1).strip(" `*_") if rm else ""
    missing = []
    if not upstream:
        missing.append("the upstream `<owner>/<repo>@<40-hex revision>`")
    if not MIRROR_HEX.fullmatch(rev or ""):
        missing.append("a full 40-hex revision")
    if len(reason) < 20 or len(reason.split()) < 5:
        missing.append("the reason (one sentence)")
    out = {"ok": not missing, "upstream": upstream, "revision": rev.lower() or None, "reason": reason}
    if missing:
        out["why"] = "`licence-file-waived` is declared but missing " + ", ".join(missing)
    return out


def licence_waiver_box(hf, wv, chain, mirror, declared_fam):
    """box-1 fields for a repo with no licence file that carries the `licence-file-waived` hatch.

    Reached only once the declared family already equals the chain's, so the hatch never excuses a wrong licence.
    `waived` (counted as satisfied, printed apart from `ok`), `fail` for a hatch that is malformed, names a repo
    outside the chain, or names an upstream that DOES ship a text (copy it instead), `cannot-tell` when the
    upstream cannot be read at the pinned revision."""
    if not wv["ok"]:
        return {"verdict": "fail", "why": wv["why"], "waiver": wv}
    up = wv["upstream"]
    linked = {n.get("repo") for n in chain} | ({mirror.get("upstream")} if mirror and mirror.get("ok") else set())
    if up not in linked:
        return {"verdict": "fail", "waiver": wv,
                "why": "`licence-file-waived` names %s, which is not in this repo's base chain or its mirror source"
                       % up}
    try:
        d = repo_detail(hf, up, wv["revision"])
    except (urllib.error.HTTPError, urllib.error.URLError) as e:
        return {"verdict": "cannot-tell", "waiver": wv,
                "why": "`licence-file-waived`: %s@%s could not be read (%s)" % (up, wv["revision"][:10], e)}
    sibs = d.get("siblings") or []
    shipped = [s["rfilename"] for s in sibs if s.get("rfilename") in licence_files([s.get("rfilename", "")])
               and s.get("size") != 0]
    if shipped:
        return {"verdict": "fail", "waiver": wv,
                "why": "`licence-file-waived`, but %s@%s ships %s: copy that text instead of waiving the file"
                       % (up, wv["revision"][:10], ", ".join(shipped))}
    up_fam = norm_licence(d.get("cardData") or {})[1]
    if up_fam and up_fam != declared_fam:
        return {"verdict": "fail", "waiver": wv,
                "why": "`licence-file-waived`: %s declares family %r, this card %r" % (up, up_fam, declared_fam)}
    return {"verdict": "waived", "waiver": wv,
            "why": "owner waiver (2026-12-15, engine#3723): %s@%s ships no licence text; the card declares its "
                   "licence and invents none" % (up, wv["revision"][:10])}


def draft_card(card_dir, repo):
    """(path, text) of a local README for REPO under CARD_DIR, or (None, ""). `<root>/<org>/<name>/` or `<root>/<name>/`."""
    if not card_dir:
        return None, ""
    for d in (os.path.join(card_dir, repo), os.path.join(card_dir, repo.split("/")[-1])):
        p = os.path.join(d, "README.md")
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as f:
                return p, f.read()
    return None, ""


# short enough to survive a long path on line 1: the path is unbounded, the indented lines are not
_DRAFT_HINT = ("      pass the drafts root (<root>/<name>/README.md), not one draft's directory\n"
               "      a draft is the directory holding its README.md; a bare LICENSE is not a draft\n"
               "      (the files beside that README -- LICENSE, ... -- are judged with it)")


# a card opens with the front matter HF reads its cardData from; a drafts root's own index README does not
_CARD_KEYS = ("license", "licence", "base_model", "model", "tags", "pipeline_tag", "library_name")


def draft_leaf(card_dir):
    """the message for a CARD_DIR that is itself one draft (its README is a card), or "".

    Caught before HF is asked anything: it costs no request and cannot be confused with a repo's own verdict. The test
    is "the README is a card", not "there is a README": a drafts root that keeps its own notes or index README beside
    the draft directories is a normal layout, and refusing it would be a false alarm (engine#4193 review). A README with
    no front matter is not refused here -- if the directory is one draft, `unmatched_card_dir()` still refuses it, so
    nothing falls through silently.
    """
    if not card_dir:
        return ""
    p = os.path.join(card_dir, "README.md")
    if not os.path.isfile(p):
        return ""
    with open(p, encoding="utf-8", errors="replace") as f:
        if not any(k in front_matter(f.read()) for k in _CARD_KEYS):
            return ""
    return ("--card-dir %s\n      is one draft's directory (its README is a card) -- cannot tell, not a pass\n%s"
            % (card_dir, _DRAFT_HINT))


def unmatched_card_dir(card_dir, results):
    """the message for a CARD_DIR that resolved no draft for ANY repo, or "".

    An unmatched repo falling back to its live card is deliberate: a sweep names many repos and the flag must not fail
    one it has nothing for. But when NO repo resolves, the flag pointed somewhere useless -- typically at one draft's
    directory instead of the root -- and every box was judged against the live cards while the output still looks like a
    draft sweep. Measured 2026-12-10: a 74-repo sweep pointed at a draft dir reported 27 licence failures that the
    drafts, each shipping LICENSE.txt, could not have had.
    """
    if not card_dir or not results or any(r.get("card") for r in results):
        return ""
    if any(r.get("unreachable") for r in results):
        # a repo that was never read may be the one holding the draft, so "no draft for ANY repo" is cannot-tell here,
        # not the exit-3 verdict; the caller's unreachable line already names those repos and says they were not read.
        return ""
    return ("--card-dir %s\n      matched no draft for any repo (%d) -- every card was read from HF, so cannot tell\n%s"
            % (card_dir, len(results), _DRAFT_HINT))


def missing_drafts(card_dir, results):
    """the repos that fell back to their live card while other repos in the same sweep found a draft.

    A warning, never a failure: falling back is deliberate for a repo the caller has no draft for. But if the same flag
    found drafts for other repos the caller plainly expected drafts, and a repo silently read live is a blind spot in
    the before/after pair this flag exists to produce.
    """
    if not card_dir or not any(r.get("card") for r in results):
        return []
    return [r["repo"] for r in results if not r.get("card")]


def draft_files(path):
    """the file names a draft directory would ship beside its README (a licence file proves box 1 before an upload)"""
    if not path:
        return []
    d = os.path.dirname(path)
    return sorted(n for n in os.listdir(d) if os.path.isfile(os.path.join(d, n)))


def front_matter(text):
    """the YAML keys a card opens with (`---` ... `---`), for the keys the gate judges: HF's cardData comes from there.

    Hand-parsed on purpose: this tool is stdlib-only, and the alternative -- requiring PyYAML -- would make the
    draft path silently read no metadata on a host without it, which is the one failure mode worse than a parse error.
    Reads `key: value`, `key: [a, b]` and block lists; anything it does not understand is left out, never guessed.
    """
    m = re.match(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n", text or "", re.S)
    if not m:
        return {}
    out, key = {}, None
    for line in m.group(1).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        item = re.match(r"[ \t]*-[ \t]*(.+?)[ \t]*$", line)
        if item and key:
            cur = out.get(key)
            out[key] = (cur if isinstance(cur, list) else ([] if cur in (None, "") else [cur])) + [_scalar(item.group(1))]
            continue
        kv = re.match(r"([A-Za-z_][\w.\-]*)[ \t]*:[ \t]*(.*?)[ \t]*$", line)
        if kv:
            key = kv.group(1)
            out[key] = _scalar(kv.group(2)) if kv.group(2) else []
        else:
            key = None     # a value continued over lines, which the gate never reads
    return {k: v for k, v in out.items() if v not in (None, "", [])}


def _scalar(v):
    """a front-matter value: unquoted, and an inline `[a, b]` list becomes a list"""
    v = (v or "").strip().strip("'\"")
    if v.startswith("[") and v.endswith("]"):
        return [_scalar(x) for x in v[1:-1].split(",") if x.strip()]
    return v


def check(hf, repo, org, card_dir=None):
    # sibs_meta is the file listing with sizes/hashes: the mirror box compares sha256, not names.
    """{'repo','boxes':{...},'ok','status'} -- one dict per gate box, each with a verdict and its evidence.

    CARD_DIR reads the card text from a local draft instead of `/raw/main/README.md`, so a fix can be proven to flip
    its boxes before it is uploaded; a `model.json.lock` staged in that draft directory is read from the draft too
    (the lock that will ship), while the repo metadata, the file listing and the base chain still come from HF."""
    r = {"repo": repo, "boxes": {}, "notes": [], "revision": None}
    d = repo_detail(hf, repo)
    r["revision"] = d.get("sha")
    card = d.get("cardData") or {}
    sibs_meta = d.get("siblings") or []
    sibs = [s["rfilename"] for s in sibs_meta]
    q4nx = [n for n in sibs if n.lower().endswith(".q4nx")]
    r["card"], readme = draft_card(card_dir, repo)
    if not readme:
        try:
            readme = hf.text(repo)
        except urllib.error.HTTPError:
            readme = ""
    if r["card"]:
        # HF derives cardData from the card's YAML front matter, so a draft's front matter is the metadata a fix
        # would publish. Overlaying it is what makes a `base_model` or licence-tag fix provable before an upload.
        overlay = front_matter(readme)
        if overlay:
            card = dict(card, **overlay)
            r["draft_metadata"] = sorted(overlay)
    declared, declared_fam = norm_licence(card)
    r["licence_declared"] = declared
    chain, terminals = walk_chain(hf, repo, org, base_names({"cardData": card}) if r["card"] else None)
    r["chain"] = chain
    # the repo-level hatches, read before the boxes: a repo we did not publish, or only re-host, is not a
    # publishing failure -- and neither is a pass, so the status is reported apart from `ok`.
    r["declined"] = declined_hatch(readme)
    r["mirror"] = mirror_hatch(readme, org)
    r["no_loom_yet"] = no_loom_yet(readme)

    # -- 1 licence -------------------------------------------------------------------------------------
    sources = [t for t in terminals if not t.get("ours") and t.get("family")]
    loose = [t for t in chain if not t.get("ours") and t.get("family")]
    required = sources[0] if sources else (loose[-1] if loose else None)
    files = licence_files(sibs)
    drafted = licence_files(draft_files(r["card"]))
    if drafted and not files:
        files = ["(draft) " + n for n in drafted]
    box: dict[str, object] = {"required": (required or {}).get("licence"), "family": (required or {}).get("family"),
           "declared": declared, "files": files}
    # licence_texts() joins a `(draft) <name>` against the DRAFT DIRECTORY, not the draft's README path: passing
    # r["card"] here meant the text of every draft's licence was never read (measured 2026-12-12, engine#3723)
    card_root = os.path.dirname(r["card"]) if r["card"] else None
    want = (required or {}).get("family")
    if not required:
        box.update(verdict="cannot-tell", why="no base licence reached through the chain")
    elif want == "other" and not required.get("licence", "").startswith("other:"):
        box.update(verdict="cannot-tell", why="base declares a bare `other` licence with no license_name")
    elif declared_fam != want:
        # name BOTH families: `declares 'other:lfm1.0'; the base requires 'other:lfm1.0'` was unreadable when a
        # card wrote the combined `license: other:lfm1.0` instead of `other` + `license_name`, because the two
        # strings matched while the families did not (measured 2026-12-11)
        # Our declaration is byte-cited (the repo's own licence file has a text this gate names, and it is the
        # family we declare) and the base's conflicting `license:` has NO file behind it. Then the conflict is
        # between our cited text and a bare claim, and the gate cannot say which text the files actually carry --
        # cannot-tell, not fail (orchestrator ruling 2026-12-12, engine#3723). Fail stays for a known text that
        # mismatches a BACKED requirement. Measured case: `qwen2.5-vl-3b-instruct-loom` declares the upstream's real
        # `qwen-research` LICENSE while `ggml-org/...-GGUF` claims apache-2.0 and ships no file.
        cited = sorted({fam for fam in ((fingerprint(t) for _, t in licence_texts(hf, r["repo"], files, card_root)))
                        if fam})
        if cited == [declared_fam] and required.get("licence_files") == []:
            box.update(verdict="cannot-tell",
                       why="declares %r and this repo's licence text names %s, while the base requires %r "
                           "(family %r) with no licence file behind that claim, so the gate cannot say which text "
                           "is right" % (declared, declared_fam, required.get("licence"), want))
        else:
            box.update(verdict="fail", why="declares %r (family %r); the base requires %r (family %r)"
                                       % (declared, declared_fam, required.get("licence"), want))
    elif not files and licence_file_waiver(readme):
        box.update(licence_waiver_box(hf, licence_file_waiver(readme), chain, r.get("mirror"), declared_fam))
    elif not files:
        box.update(verdict="fail", why="%s requires a licence file (%s); none is present" %
                                     (required.get("licence"), ", ".join(required_files(want)) or "LICENSE"))
    else:
        # the file's TEXT, not just its name: a repo declaring `mit` over an Apache text is the failure this
        # box exists for. A positive mismatch fails; text the gate cannot name is cannot-tell, never a pass.
        texts = licence_texts(hf, r["repo"], files, card_root)
        named = [(n, fam) for n, fam in ((n, fingerprint(t)) for n, t in texts) if fam]
        named_fams = {fam for _, fam in named}
        if named:
            box["licence_text"] = sorted(named_fams)[0]
        if want in LICENCES and LICENCES[want].get("marks") and texts and not named:
            box.update(verdict="cannot-tell",
                       why="the licence file's text is not one this gate names (%s); register its marks in "
                           "LICENCES to judge it" % ", ".join(n for n, _ in texts))
        elif named_fams and want not in named_fams:
            box.update(verdict="fail",
                       why="the licence file is the %s text, not %s: a different known licence is a mismatch, "
                           "not an unnamed one" % (sorted(named_fams)[0], required.get("licence")))
        elif want == "qwen-community-1.0" and not re.search(r"qwen community|qwen-community", readme, re.I):
            box.update(verdict="fail", why="Qwen Community License 1.0 requires the notice on the card; the README never names it")
        else:
            box.update(verdict="pass")
    r["boxes"]["licence"] = box

    # -- 2 base_model chain ----------------------------------------------------------------------------
    terminals_out = [t for t in terminals if not t.get("ours")]
    src = [t for t in terminals_out if not t.get("mirror")] or terminals_out
    box: dict[str, object] = {"chain": [c["repo"] for c in chain], "terminals": [t["repo"] for t in terminals]}
    if not chain:
        box.update(verdict="fail", why="no base_model in cardData or tags")
    elif any(c.get("error") for c in chain):
        box.update(verdict="cannot-tell", why="a link in the chain would not load")
    elif not terminals:
        box.update(verdict="fail", why="chain does not terminate (cycle or deeper than the walk)")
    elif not terminals_out:
        box.update(verdict="fail", why="every terminal is inside our own org: no source repo")
    else:
        box.update(verdict="pass", source=src[0]["repo"])
    r["boxes"]["base_model"] = box

    # -- 3 gguf + recipe --------------------------------------------------------------------------------
    ggufs = [s for s in sibs if is_gguf(s)]
    pinned, pinned_provenance = [], []
    # a lock staged beside the draft README is the lock that will ship, so it is the one read (as the draft's licence
    # files are): a re-quant card whose new quant is not live yet read `pick-not-published` in box 6 while the live
    # lock still pinned the previous quant (measured 2026-12-17, engine#3723: O8 qwen2.5-vl-3b Q8_0, live lock Q4_K_M)
    draft_dir   = os.path.dirname(r["card"]) if r["card"] else None
    staged_lock = os.path.join(draft_dir, "model.json.lock") if draft_dir else None
    lock_text, lock_from = None, None
    if staged_lock and os.path.isfile(staged_lock):
        lock_from = "draft"
        try:
            with open(staged_lock, encoding="utf-8", errors="replace") as fh:
                lock_text = fh.read()
        except OSError:
            r["notes"].append("draft model.json.lock present but unreadable")
    elif "model.json.lock" in sibs:
        lock_from = "live"
        try:
            lock_text = hf.text(repo, "model.json.lock")
        except urllib.error.HTTPError:
            r["notes"].append("model.json.lock present but unreadable")
    if lock_text is not None:
        try:
            lock = json.loads(lock_text)
            origins = lock.get("origins") or {}
            for f in lock.get("files") or []:
                origin = str(f.get("origin", ""))
                if not origin.lower().endswith(".gguf"):
                    continue
                name = origin[1:].split("/", 1)[0] if origin.startswith("@") else ""
                o = origins.get(name) or {}
                req = o.get("requested") or {}
                pinned.append({"origin": origin, "sha256": f.get("sha256"),
                               "repo": req.get("repository"), "revision": req.get("revision")})
                if req.get("repository") and req.get("revision") and f.get("sha256"):
                    pinned_provenance.append(origin)
        except ValueError:
            r["notes"].append("model.json.lock present but unreadable" if lock_from == "live"
                              else "draft model.json.lock present but unreadable")
    recipe = bool(re.search(r"llama-quantize|quantize(?:_gguf)?\.py|convert_hf_to_gguf|tensor-type", readme, re.I))
    source_sha = bool(re.search(r"source sha256|sha256[^\n]{0,40}source", readme, re.I))

    card_top1 = same_top1_pct(readme)      # what the card says: informational, never evidence
    run = our_run(r["repo"])               # what WE measured: the only thing that counts as evidence

    def why_no_evidence() -> str:
        """What the fail says about behaviour evidence: a run under the bar, a card's number, or neither."""
        if run is None:
            if card_top1 is not None:
                return ("the card's same-top-1 %.2f %% is informational: no run of ours records one"
                        % card_top1)
            return "no run of ours records a same-top-1 at or above the %.0f %% bar" % TOPP1_BAR
        if not run_resolves(run):
            return ("our run %s does not resolve to a file a reader can open: an unopenable pointer is "
                    "no evidence" % run.get("run"))
        return ("our run %s measured same-top-1 %.2f %%, under the %.0f %% bar"
                % (run.get("run"), float(run["top1"]), TOPP1_BAR))

    def behaviour_evidence():
        """Tier 2 provenance: a run of our own at or above the bar witnesses the bytes. A card's number does not."""
        return (run is not None and run_resolves(run)
                and float(run.get("top1", -1)) >= TOPP1_BAR)
    box: dict[str, object] = {"gguf_files": ggufs, "pinned": pinned, "lock": lock_from, "recipe": recipe,
                              "source_sha256": source_sha, "card_top1": card_top1,
                              "our_run": run.get("run") if run else None}
    mirror = r.get("mirror") or {}
    if ggufs and mirror.get("ok"):
        # A declared mirror's obligation is that the bytes are upstream's, unchanged (owner decision 2026-12-11).
        # Bar is the same as a recipe's: name the exact bytes -- here by sha256 against the pinned revision.
        rows, problems = mirror_file_match(hf, [(s.get("rfilename"), (s.get("lfs") or {}).get("sha256"))
                                                for s in sibs_meta if is_gguf(s.get("rfilename") or "")],
                                           mirror["upstream"], mirror["revision"])
        box["mirror_files"] = rows
        box["mirror_problems"] = problems
        if rows is None:
            box.update(verdict="cannot-tell", why=problems["load"])
        elif problems["absent"]:
            box.update(verdict="fail", why="%d file(s) are not in %s@%s at all: %s" %
                                           (len(problems["absent"]), mirror["upstream"],
                                            mirror["revision"][:10], ", ".join(problems["absent"][:3])))
        elif problems["differ"]:
            box.update(verdict="fail", why="%d of %d file(s) do not match %s@%s by sha256: %s" %
                                           (len(problems["differ"]), len(rows), mirror["upstream"],
                                            mirror["revision"][:10], ", ".join(problems["differ"][:3])))
        elif problems["nodigest"]:
            box.update(verdict="cannot-tell", why="%d file(s) have no sha256 to compare on one side "
                                                  "(%s): nothing was compared" %
                                                  (len(problems["nodigest"]), ", ".join(problems["nodigest"][:3])))
        elif not rows:
            box.update(verdict="cannot-tell", why="the file listing carries no sha256 for %s, so the mirror "
                                                 "comparison has nothing to compare" % ", ".join(ggufs[:3]))
        else:
            box.update(verdict="pass", why="mirror: all %d GGUF file(s) match %s@%s by sha256" %
                                           (len(rows), mirror["upstream"], mirror["revision"][:10]))
    elif ggufs and recipe and source_sha:
        box.update(verdict="pass", why="GGUF bytes + quantizer command + source sha256")
    elif ggufs and behaviour_evidence():
        # Tier 2: where the recipe cannot name the bytes, OUR OWN logged run carries it. The card's typed number is
        # informational (owner ruling 2026-12-11 22:00 AST) and is kept below for display only.
        box.update(verdict="pass", behaviour_evidence=True,
                   why="%s; behaviour evidence: our run %s measured same-top-1 %.2f %% against full precision" %
                       ("the recipe does not name the bytes it quantised" if recipe
                        else "no recipe is recorded for these bytes", run.get("run"), float(run["top1"])))
    elif ggufs and recipe:
        box.update(verdict="fail", why="GGUF bytes + quantizer command, but no source sha256: the recipe does not say "
                                       "which bytes it quantised; " + why_no_evidence())
    elif pinned:
        # A Loom package does not quantise; it must name the exact bytes it reads. model.json.lock records
        # repo + revision + sha256, which is the same chain a recipe gives, one hop out.
        if len(pinned_provenance) == len(pinned) and pinned:
            box.update(verdict="pass", why="GGUF pinned by repo + revision + sha256 in model.json.lock")
        else:
            box.update(verdict="fail", why="model.json.lock pins a GGUF without repo + revision + sha256")
    elif ggufs:
        box.update(verdict="fail", why="GGUF bytes but no recorded recipe (no quantizer command, no source sha256) "
                                       "and no behaviour evidence: " + why_no_evidence())
    elif q4nx:
        # A release that ships no GGUF is not a failed GGUF release (owner decision 2026-12-11): the gguf box does
        # not apply, and the format box is what checks the bytes it does ship.
        box.update(verdict="waived", why="no .gguf ships; this repo releases %s and the format box checks it" % q4nx[0])
    else:
        box.update(verdict="fail", why="no .gguf in the repo and no GGUF pinned in model.json.lock")
    r["boxes"]["gguf"] = box

    # -- 3b the format box: the manifest that says what the non-GGUF bytes are ---------------------------
    # The manifest names differ by producer: a Loom package writes model.json/model.json.lock, an NPU bundle
    # writes plan.json (format `1bit-npu-plan/1`, from tools/npu_plan.py). Any of them is a manifest; what has to
    # be there is a sha256 for the container, because the plan alone only says how to shape the bytes, not which.
    names = ("model.json.lock", "model.json", "plan.json")
    here = (q4nx[0].rsplit("/", 1)[0] + "/") if (q4nx and "/" in q4nx[0]) else ""
    manifests = [here + n for n in names if here + n in sibs] or [n for n in names if n in sibs]
    box = {"q4nx": q4nx, "manifests": manifests}
    if not q4nx:
        box.update(verdict="waived", applies=False, why="no .q4nx ships; the gguf box checks this repo's bytes")
    elif not manifests:
        box.update(verdict="fail", why="%s ships with no manifest (model.json, model.json.lock or plan.json): "
                                        "nothing records which bytes these are" % q4nx[0])
    else:
        digested = []
        for name in manifests:
            try:
                text = hf.text(repo, name)
            except urllib.error.HTTPError:
                continue
            if re.search(r"\b[0-9a-fA-F]{64}\b", text):
                digested.append(name)
        if digested:
            box.update(verdict="pass", why="the container is pinned by a sha256 in %s" % digested[0])
        else:
            box.update(verdict="fail", why="%s carries %s, but it records no sha256 for the container: the plan "
                                            "says how to shape the bytes, not which bytes" %
                                            (" ".join(manifests), "a manifest" if len(manifests) == 1 else "manifests"))
    r["boxes"]["format"] = box

    # -- 4 loom card in the family, or one of the two documented hatches --------------------------------
    cards = []
    try:
        listing = hf.json("/?author=" + urllib.parse.quote(org) + "&limit=200")
    except urllib.error.HTTPError as e:
        listing = []
        r["notes"].append("org listing failed: HTTP %d" % e.code)
    for m in listing:
        if m["id"] == repo:
            continue
        shared = same_family(repo, m["id"])
        if not shared:
            continue
        if m.get("private"):
            # The org listing is per-token: a private card appears only for an authenticated reader (measured
            # 2026-12-15, fleet BACKLOG line 242: 1bit-MONSTER/GLM-4.7-Flash-GGUF-loom answered 401 anonymous,
            # so the loom box passed on ryzen's token and failed on strixhalo's). A card a reader cannot open
            # is no evidence for that reader -- count public cards only, so the verdict is the same for every
            # reader. Not `gated`: a gated repo's listing/metadata is public, only its files need acceptance.
            r["notes"].append("loom card %s is private: not counted, so the verdict does not depend on the "
                              "reader's token" % m["id"])
            continue
        try:
            md = repo_detail(hf, m["id"])
        except urllib.error.HTTPError:
            continue
        ms = [s["rfilename"] for s in md.get("siblings") or []]
        if is_card(ms):
            cards.append({"repo": m["id"], "matched": sorted(shared),
                          "measured": bool(readme_evidence(hf.text(m["id"])).get("quality"))})
    cards.sort(key=lambda c: c["repo"])
    nl = r["no_loom_yet"]
    box: dict[str, object] = {"cards": cards, "self_is_card": is_card(sibs), "no_loom_yet": nl,
                              "family_tokens": sorted(family_tokens(repo))}
    if is_card(sibs):
        box.update(verdict="pass", why="this repo is the card")
    elif cards:
        box.update(verdict="pass", nearest=cards[0]["repo"])
    elif nl and nl["ok"]:
        # the documented hatch: a pass, because the docs make it one ("the line moves to a pass the day the
        # card exists"), with the architecture and the issue that will move it -- but only for the architecture
        # the repo is actually built of: an invented one waived the box for anything (BACKLOG 12-11)
        known = hatch_arch_known(hf, repo, nl["arch"])
        issue_known = hatch_issue_known(hf, nl["issue"])
        if known is False:
            box.update(verdict="fail", arch=nl["arch"], issue=nl["issue"], arch_checked=True,
                       issue_checked=issue_known is True,
                       refusal="no-loom-yet-arch-mismatch",
                       why="`no-loom-yet: %s` does not match this repo's own config.json architecture, so the "
                           "hatch would waive the Loom box for an architecture the repo is not built of" % nl["arch"])
        elif issue_known is False:
            box.update(verdict="fail", arch=nl["arch"], issue=nl["issue"], arch_checked=known is True,
                       issue_checked=True,
                       refusal="no-loom-yet-issue-missing",
                       why="`no-loom-yet: %s` tracks #%d, which does not exist on %s -- the hatch needs a real "
                           "tracking issue" % (nl["arch"], nl["issue"], ENGINE_REPO))
        else:
            box.update(verdict="waived", arch=nl["arch"], issue=nl["issue"],
                       arch_checked=known is True, issue_checked=issue_known is True,
                       why="no-loom-yet: %s; tracks #%d" % (nl["arch"], nl["issue"])
                           + ("" if known else " (config.json unreadable: the declared architecture was not "
                                              "checked against it)")
                           + ("" if issue_known else " (issue existence not checked: GitHub probe unavailable)"))
    elif nl:
        box.update(verdict="fail", why=nl["why"])
    else:
        box.update(verdict="fail", why="no Loom card in the family (model.json + model.json.lock, matched on "
                                       "the family name: %s) and no `no-loom-yet` with an architecture, a reason "
                                       "and a tracking issue" % (", ".join(sorted(family_tokens(repo))) or "none"))
    r["boxes"]["loom"] = box

    # -- 5 measured rows ---------------------------------------------------------------------------------
    ev = readme_evidence(readme)
    rows = measured_rows(readme)
    box: dict[str, object] = dict(ev)
    box["numeric_rows"] = rows
    box["reference_name"] = reference_named(readme)
    box["evidence"] = "README table: loom-card/3 has no `quality` block yet (loom-skills#1724), so the measured row lives on the card"
    quality_ok = ev["quality"] and rows["quality"] > 0
    # a numeric decode row still needs its instrument and device; a numeric prefill row stands on its own,
    # unless the card explicitly says prefill was not measured (an admission, handled below)
    decode_ok = (rows["decode"] > 0 and ev["tok_s"] and ev["decode"]
                 and ev["speed_instrument"] and ev["device"])
    prefill_ok = rows["prefill"] > 0 or bool(rows["admitted"].get("prefill"))
    missing = [k for k, ok in (("quality", quality_ok), ("decode", decode_ok), ("prefill", prefill_ok)) if not ok]
    top1 = same_top1_pct(readme)
    box["same_top1_pct"] = top1
    if not readme:
        box.update(verdict="cannot-tell", why="README did not load")
    elif top1 is not None and top1 < TOPP1_BAR:
        box.update(verdict="fail", held=True,
                   why="the card's same-top-1 is %.1f %%, under the %.0f %% bar (owner ruling 2026-12-11): a "
                       "conversion under the bar is held back, not published" % (top1, TOPP1_BAR))
    elif not missing:
        box.update(verdict="pass")
    else:
        # an honest `unmeasured` row is not a missing instrument: if every part that is absent is declared
        # absent with a reason, the box reports `unmeasured` -- still not a pass, so the repo stays red, but
        # the cause is the card's own declaration rather than an instrument the row never claimed to have.
        unmet = [k for k in missing if not rows["admitted"].get(k)]
        if not unmet:
            declared = [k for k in missing]
            box.update(verdict="unmeasured", declared=True,
                       why="the card declares " + ", ".join(declared) + " unmeasured with a reason: "
                           + "; ".join(a["line"] for a in rows["admission_rows"] if a["kind"] in declared)[:500])
        else:
            miss = []
            if "quality" in unmet:
                if not ev["quality"]:
                    miss.append("quality(" + ",".join(k for k in ("kld", "top1", "reference", "quality_instrument") if not ev[k]) + ")")
                else:
                    miss.append("quality(numeric-row)")
            if "decode" in unmet:
                if not ev["speed"]:
                    miss.append("speed(" + ",".join(k for k in ("tok_s", "decode", "prefill", "speed_instrument", "device") if not ev[k]) + ")")
                else:
                    miss.append("speed(numeric-row:decode)")
            if "prefill" in unmet:
                miss.append("speed(numeric-row:prefill)")
            why = "README does not carry the measured row: missing " + " ".join(miss)
            if rows["admissions"]:
                # a card that says it has no number has not measured: name the rows that say so, so the author sees
                # that the box was refused on the admission and not on a missing sentence
                why += " -- the row(s) that admit it: " + "; ".join(rows["admissions"][:3])
            box.update(verdict="fail", why=why)
    r["boxes"]["measured"] = box

    # -- 6 sweet spot ------------------------------------------------------------------------------------
    # a Loom card's pick is the GGUF its lock pins with repo + revision + sha256 (the same pins box 3 accepts), not
    # a file the repo hosts; only fully pinned files count (engine#3723, O8)
    ss = sweet_spot(readme, sibs + [o.rsplit("/", 1)[-1] for o in pinned_provenance])
    box: dict[str, object] = dict(ss)
    box["verdict"] = {"measured": "pass", "declared-speed-first": "pass", "declared-quality-first": "pass"}.get(
        ss["verdict"], "fail")
    if box["verdict"] == "fail":
        box["why"] = {"unmeasured": "no neighbour ladder on one reference",
                      "ladder-no-criterion": "a ladder with no named selection rule",
                      "ladder-no-both-sides": "the pick is at an end of the ladder, so one neighbour is missing",
                      "prose-only": "neighbours named in prose, not a table row with its own instrument",
                      "qualifier-unbacked": "a qualifier with no ladder and no named selection rule, so no row backs it",
                      "pick-not-published": "the ladder's pick is not a file this repo publishes",
                      "pick-under-bar": "the ladder's pick measures %.2f %% same top-1, under the %.0f %% bar "
                                        "(owner ruling 2026-12-11): the rung the card advertises is held back, not "
                                        "published" % (ss.get("pick_top1", -1.0), TOPP1_BAR)}.get(
                          ss["verdict"], "sweet spot not shown")
        box["refusal"] = "sweet-spot-pick-under-bar" if ss["verdict"] == "pick-under-bar" else "sweet-spot-unmeasured"
        if ss["verdict"] == "pick-under-bar":
            box["held"] = True
    r["boxes"]["sweet_spot"] = box
    apply_gate_waivers(hf, r, readme)

    # `waived` is the loom box's hatch verdict (no-loom-yet recorded with arch + reason + issue): the docs make it
    # a pass -- "the line moves to a pass the day the card exists" -- so it satisfies the repo, and the report
    # still shows `waiv` rather than `ok` so nobody reads it as a card existing.
    r["ok"] = all(b.get("verdict") in ("pass", "waived") for b in r["boxes"].values())
    r["untold"] = any(b.get("verdict") == "cannot-tell" for b in r["boxes"].values())
    mir = r.get("mirror")
    if mir and mir["ok"] and r["boxes"]["gguf"].get("recipe"):
        # a recipe is our own work by definition; the declaration still stands (the bytes may be the mirror)
        # but the contradiction must be visible, not silently averaged away
        mir["warning"] = "a quantisation recipe on the card contradicts the mirror claim: a recipe says we made these bytes"
    if r["declined"]:
        # `declined` is a recorded decision, not a failure: the repo is not a release, so no box is an obligation.
        # It is NOT retroactive and it does not touch r["boxes"], which stay readable for the audit.
        r["status"] = "declined"
        r["ok"] = True
    elif mir and not mir["ok"]:
        # a malformed mirror is a failed declaration, never a quiet fall-through to the ordinary boxes
        r["status"] = "fail"
        r["ok"] = False
    elif mir:
        # a mirror is a declaration about provenance, not a pass: it is reported apart, and `ok` stays False
        # so nothing downstream counts the row as green.
        r["status"] = "mirrored"
        r["ok"] = False
    elif r["ok"]:
        # a box a recorded decision waived (`gate-waived`, which keeps `waived_from`) is satisfied but not passed:
        # the repo row reads `waived` so the org table never counts a decision as a pass (engine#3723)
        r["status"] = "waived" if any(b.get("waived_from") for b in r["boxes"].values()) else "pass"
    else:
        r["status"] = "cannot-tell" if r["untold"] else "fail"
    return r


def fetch_failed(repo, why):
    """a row for a repo HF would not answer for: every box `cannot-tell`, the reason kept, nothing invented.

    A sweep names many repos, so one unreadable one (a 404 on a non-model dir like `1bit-MONSTER/_tools`, a timeout)
    must not abort the other 29 verdicts -- it used to, because the batch loop sat inside one try (fleet BACKLOG 12-11).
    The row is `cannot-tell`, never a pass, so exit_code still reports 2 and the reason is printed beside it.
    """
    return {"repo": repo, "ok": False, "status": "cannot-tell", "unreachable": why,
            "boxes": {name: {"verdict": "cannot-tell"} for name in BOX_NAMES}}


def check_all(hf, repos, org, card_dir=None):
    """check every repo, giving an unreadable one a row instead of throwing the sweep away."""
    results = []
    for repo in repos:
        try:
            results.append(check(hf, repo, org, card_dir))
        except urllib.error.HTTPError as e:
            results.append(fetch_failed(repo, "HF answered HTTP %d" % e.code))
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            # the message, not only the type: a ValueError raised inside check() (a parse, an int() on an unexpected
            # page) is not "cannot reach HF", and the type alone hid the text that says which it was.
            results.append(fetch_failed(repo, "cannot reach HF (%s: %s)"
                                        % (type(e).__name__, str(e)[:80])))
    return results


def exit_code(results):
    bad = [r for r in results if r.get("status") in ("fail", "cannot-tell")]
    if not bad:
        return 0
    return 2 if all(r.get("status") == "cannot-tell" for r in bad) else 1


# The box list, once. It was in three places (this one, `check()`'s dict, `report()`'s printer) and #4251 adds a
# `format` box, so whichever side is edited second is a KeyError on a row the sweep already produced -- exactly the
# failure the new `cannot-tell` row exists to avoid. One tuple, and the self-test asserts a real row's boxes match it.
BOX_NAMES = ("licence", "base_model", "gguf", "format", "loom", "measured", "sweet_spot")

# ...and the table's columns are a deliberate SUBSET of it, with their short labels: a box added to BOX_NAMES gets its
# detail line for free (the printer walks BOX_NAMES) and simply has no column until someone decides it deserves one.
BOX_COLUMNS = (("licence", "lic"), ("base_model", "base"), ("gguf", "gguf"), ("format", "fmt"),
               ("loom", "loom"), ("measured", "rows"), ("sweet_spot", "sweet"))


def report(results, out=sys.stdout):
    w = max([len(r["repo"]) for r in results] + [4])
    print("%-*s  %s %-9s" % (w, "repo", " ".join("%-6s" % lab for _, lab in BOX_COLUMNS), "mirror"), file=out)
    tag = {"pass": "ok", "fail": "FAIL", "cannot-tell": "?", "waived": "waiv", "unmeasured": "unm"}
    for r in results:
        b = r["boxes"]
        mir = "mirrored" if (r.get("mirror") or {}).get("ok") else "-"
        print("%-*s  %s %-9s" % (
            w, r["repo"], " ".join("%-6s" % tag[b.get(n, {}).get("verdict", "cannot-tell")] for n, _ in BOX_COLUMNS),
            mir), file=out)
    print("", file=out)
    for r in results:
        rev = (r.get("revision") or "")[:12]
        status = r.get("status") or ("pass" if r["ok"] else "fail")
        label = {"pass": "PASS  ", "fail": "FAIL  ", "declined": "DECLINED  ", "mirrored": "MIRRORED  ",
                 "waived": "WAIVED  ", "cannot-tell": "?     "}[status]
        print(label + r["repo"] + ("  @ " + rev if rev else "") + ("  card " + r["card"] if r.get("card") else ""),
              file=out)
        if r.get("declined"):
            print("      %-10s %-11s %s" % ("declined", "not-a-release", r["declined"]), file=out)
            continue
        mir = r.get("mirror")
        if mir and mir.get("ok"):
            # a mirror is provenance, not a pass: the boxes are not obligations here, so only the declaration
            # (and any contradiction) is printed. The JSON keeps every box for the audit.
            print("      %-10s %-11s %s @ %s" % ("mirror", "mirrored", mir.get("upstream"),
                                                 (mir.get("revision") or "")[:12]), file=out)
            print("      %-10s %-11s %s" % ("", "", mir.get("reason")), file=out)
            if mir.get("warning"):
                print("      %-10s %-11s %s" % ("warning", "contradiction", mir["warning"]), file=out)
            continue
        if mir and not mir.get("ok"):
            print("      %-10s %-11s %s" % ("mirror", "malformed", mir.get("why", "")), file=out)
        if r.get("unreachable"):
            # six blank rows said nothing an author could act on: the reason lives on the row, not on a box
            print("      %-10s %-11s %s" % ("unreachable", "cannot-tell", r["unreachable"]), file=out)
            continue
        for name in BOX_NAMES:
            b = r["boxes"][name]
            if b.get("verdict") == "pass" or not reportable(b):
                continue
            print("      %-10s %-11s %s" % (name, b.get("verdict"), b.get("why", "")), file=out)
        if r.get("notes"):
            for n in r["notes"]:
                print("      note       " + n, file=out)
    counts = {k: sum(1 for r in results if r.get("status") == k)
              for k in ("pass", "waived", "mirrored", "declined", "fail", "cannot-tell")}
    # `waived` is appended only when non-zero, like cannot-tell, so the line other tools parse keeps its shape
    print("%d repo(s), %d pass, %d mirrored, %d declined, %d fail%s%s" % (
        len(results), counts["pass"], counts["mirrored"], counts["declined"], counts["fail"],
        ", %d waived" % counts["waived"] if counts["waived"] else "",
        ", %d cannot-tell" % counts["cannot-tell"] if counts["cannot-tell"] else ""), file=out)
    return exit_code(results)


def self_test():
    """Offline: a fake HF with one repo per box, then each box flipped and caught."""
    fails = []
    arms = []

    def ok(cond, what):
        arms.append(what)
        if not cond:
            fails.append(what)

    def card(lic=None, name=None, base=None):
        c = {}
        if lic:
            c["license"] = lic
        if name:
            c["license_name"] = name
        if base:
            c["base_model"] = base
        return c

    GGUF_README = """# M
Base: Qwen/Qwen3.8-27B (Apache-2.0).
## Quality
| metric | value |
|---|---|
| Mean KLD | 0.020 |
| Same top-1 | 97.4 % |
llama-perplexity --kl-divergence against ref-base-bf16.kld (sha256 22ab9aac), gfx1151, CPU only.
## Speed
| test | result |
|---|---|
| prefill pp512 | 560 tok/s |
| decode 2k | 18.9 tok/s |
| decode 32k | 15.1 tok/s |
4-stream, MTP state: --spec-type draft-mtp.
llama-bench and llama-server on Strix Halo.
## Ladder
| quant | size GiB | mean KLD | decode tok/s |
|---|---|---|---|
| Q4_K_M | 15.0 | 0.020 | 18.9 |
| **Q4_K_M+MTP** | **15.7** | **0.020** | **18.9** |
| Q5_K_M | 17.0 | 0.014 | 17.0 |
Selection: best KLD per GiB at held decode.
## How
llama-quantize, source sha256 abc, tensor overrides blk.64.
"""

    class FakeHF:
        def __init__(self, models, missing_issues=(), issue_probe_down=False):
            self.models = models
            self.missing_issues = set(missing_issues)
            self.issue_probe_down = issue_probe_down

        def github_issue_exists(self, issue):
            if self.issue_probe_down:
                raise urllib.error.URLError("probe down")
            if issue in self.missing_issues:
                raise urllib.error.HTTPError("gh", 404, "not found", {}, None)
            return True

        def json(self, path):
            if path.startswith("/?"):
                return [dict({"id": k}, **{f: self.models[k][f] for f in ("private", "gated")
                                            if f in self.models[k]}) for k in self.models]
            repo = urllib.parse.unquote(path.split("?")[0].lstrip("/"))
            if repo not in self.models:
                raise urllib.error.HTTPError(repo, 404, "not found", {}, None)
            return self.models[repo]

        def text(self, repo, path="README.md"):
            if repo not in self.models:
                raise urllib.error.HTTPError(repo, 404, "not found", {}, None)
            files = self.models[repo].get("__files") or {}
            if path in files:
                return files[path]
            if path != "README.md":
                raise urllib.error.HTTPError(repo, 404, "not found", {}, None)
            return self.models[repo].get("__readme", GGUF_README)

    def model(lic, base, sibs, readme=GGUF_README, name=None, hashes=None, files=None):
        hashes = hashes or {}
        sib = []
        for n in sibs:
            e = {"rfilename": n}
            if n in hashes:
                e["lfs"] = {"sha256": hashes[n]}
            sib.append(e)
        m = {"id": "x", "cardData": card(lic, name, base), "siblings": sib}
        m["__readme"] = readme
        m["__files"] = files or {}
        return m

    base = {"1bit-MONSTER/Qwen3.8-27B-Q4_K_M-MTP-GGUF": model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"]),
            "Qwen/Qwen3.8-27B": {"id": "Qwen/Qwen3.8-27B", "cardData": card("apache-2.0"), "siblings": [{"rfilename": "README.md"}]},
            "1bit-MONSTER/Qwen3.8-27B-NOLIC": model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "M-Q4_K_M.gguf"]),
            "1bit-MONSTER/Qwen3.8-27B-NORECIPE": model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                                                        readme="# M\nA model, no recipe.\n"),
            "1bit-MONSTER/Qwen3.8-27B-loom": model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "model.json",
                                                                            "model.json.lock"]),
            "1bit-MONSTER/Qwen3.8-27B-MISLIC": model("mit", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"]),
            "Qwen/Qwen3.8-27B-XX": {"id": "Qwen/Qwen3.8-27B-XX", "cardData": card("apache-2.0")}}
    hf = FakeHF(base)
    good = check(hf, "1bit-MONSTER/Qwen3.8-27B-Q4_K_M-MTP-GGUF", "1bit-MONSTER")
    ok(good["boxes"]["licence"]["verdict"] == "pass", "apache base + LICENSE passes licence: %s" % good["boxes"]["licence"])
    ok(good["boxes"]["base_model"]["source"] == "Qwen/Qwen3.8-27B", "chain terminates at the upsthat source")
    # HF emits `base_model:drafter:<repo>` as a relation tag on DFlash cards; treating the text after the first
    # colon as a repo id asks HF for `drafter:owner/repo` and gets HTTP 401, making base_model cannot-tell
    # (measured 2026-12-17: qwen3.5-35b-a3b-loom and qwen3.6-27b-mtp-loom)
    bn = {"cardData": {}, "tags": ["base_model:Qwen/Qwen3.8-27B", "base_model:drafter:unsloth/Qwen3.5-35B-A3B-GGUF"]}
    ok(base_names(bn) == ["Qwen/Qwen3.8-27B"],
       "base_names ignores the base_model:drafter: relation tag: %s" % base_names(bn))
    ok(good["boxes"]["gguf"]["verdict"] == "pass", "gguf + recipe passes: %s" % good["boxes"]["gguf"])
    ok(good["boxes"]["loom"]["verdict"] == "pass" and good["boxes"]["loom"]["nearest"] == "1bit-MONSTER/Qwen3.8-27B-loom",
       "card in the family is found: %s" % good["boxes"]["loom"])
    # a batch naming one unreadable repo (a non-model dir in a drafts root answers 404) keeps the other verdicts
    # (fleet BACKLOG 12-11: one HTTP error aborted the whole sweep, so an org audit returned nothing)
    sweep = check_all(hf, ["1bit-MONSTER/Qwen3.8-27B-Q4_K_M-MTP-GGUF", "1bit-MONSTER/_tools"], "1bit-MONSTER")
    first, last = (sweep + [{}, {}])[:2]
    ok(len(sweep) == 2, "an unreadable repo in a batch still yields one row per repo: %d" % len(sweep))
    ok(first.get("status") == "pass", "the readable repo is still judged: %s" % first.get("status"))
    ok(last.get("status") == "cannot-tell" and "404" in (last.get("unreachable") or ""),
       "the unreadable one says why: %s" % last.get("unreachable"))
    ok(exit_code(sweep) == 2, "a sweep with one unreadable repo exits cannot-tell, not pass")
    # the box list exists once: a box added to a row without being added to BOX_NAMES is a KeyError at print time
    # (#4251 adds `format`), so both a real row and the unreachable row must carry exactly BOX_NAMES
    ok(set(good["boxes"]) == set(BOX_NAMES), "a judged row carries exactly BOX_NAMES: %s" % sorted(set(good["boxes"]) ^ set(BOX_NAMES)))
    # and the header tells the operator what those boxes are. `format` shipped for an hour as a box the docstring
    # never mentioned, while the docstring promised a "HELD BACK" verdict no code path produced -- both are the same
    # drift, so assert the list and the prose against each other rather than trusting a reviewer to notice.
    header = __doc__ or ""
    for name in BOX_NAMES:
        ok(re.search(r"\b%s\b" % name.replace("_", "[ _]"), header) is not None,
           "the docstring names the %s box" % name)
    ok("HELD BACK" not in header,
       "the docstring does not promise a verdict the code has no branch for")
    # ...but the held-back RULE is now a branch (owner ruling 2026-12-11: under the 95 % bar is not published), so
    # the prose and the branch are asserted against each other the same way
    with open(__file__, encoding="utf-8") as fh:
        source = fh.read()
    ok("held back" in header and "held=True" in source,
       "the docstring's held-back rule has a branch in box 5 that sets held")
    ok(set(last["boxes"]) == set(BOX_NAMES), "an unreachable row carries exactly BOX_NAMES: %s" % sorted(set(last["boxes"]) ^ set(BOX_NAMES)))
    ok(exit_code(sweep[:1]) == 0, "and a sweep of readable repos alone still exits 0")
    buf = io.StringIO()
    report(sweep, out=buf)
    ok("unreachable cannot-tell" in buf.getvalue() and "licence    cannot-tell" not in buf.getvalue(),
       "the unreadable row prints its reason once, not six blank boxes: %s" % buf.getvalue()[-120:].strip())
    ok("1bit-MONSTER/_tools" in buf.getvalue() and "1 pass" in buf.getvalue()
       and "1 cannot-tell" in buf.getvalue(), "the report prints both rows and the count: %s" % buf.getvalue()[-90:].strip())
    ok(good["boxes"]["measured"]["verdict"] == "pass", "quality + speed rows pass: %s" % good["boxes"]["measured"])
    ok(good["boxes"]["measured"]["sweep"], "2k/32k/4-stream/MTP sweep seen")
    ok(good["boxes"]["sweet_spot"]["verdict"] == "pass", "ladder + criterion passes: %s" % good["boxes"]["sweet_spot"])
    ok(good["ok"], "the good repo passes every box")

    nolic = check(hf, "1bit-MONSTER/Qwen3.8-27B-NOLIC", "1bit-MONSTER")
    ok(nolic["boxes"]["licence"]["verdict"] == "fail", "apache base with no LICENSE fails licence")
    ok("requires a licence file" in nolic["boxes"]["licence"]["why"], "the reason names the file")
    mis = check(hf, "1bit-MONSTER/Qwen3.8-27B-MISLIC", "1bit-MONSTER")
    ok(mis["boxes"]["licence"]["verdict"] == "fail", "declaring mit for an apache base fails")

    # A shared family name is not a shared model: `Qwen3.8-Flash-Next` and a `Qwen3.8-27B` card agree on
    # `qwen3.8` and on nothing that identifies the model. Box 4 asks whether a Loom path exists for THIS
    # architecture, so a same-name, different-size card must not answer it -- the 2026-12-01 audit's false green
    # on the `flash` token was the same defect, and this arm covers the size form of it.
    ok(same_family("1bit-MONSTER/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP", "1bit-MONSTER/Qwen3.8-27B-loom") == [],
       "a same-name, different-size card is not the same family")
    ok(same_family("1bit-MONSTER/Inkling-2-Mini-GGUF-quants", "1bit-MONSTER/Inkling-2-Mini-NVFP4-MXFP8-loom") == ["inkling"],
       "a card and the quants of its own model are still the same family")
    ok(same_family("1bit-MONSTER/Qwen3.8-27B-UD-Q4_K_XL-MTP", "1bit-MONSTER/Qwen3.8-27B-loom") == ["qwen3.8"],
       "...and so are two 27B repos")

    card_repo = check(hf, "1bit-MONSTER/Qwen3.8-27B-loom", "1bit-MONSTER")
    ok(card_repo["boxes"]["loom"]["verdict"] == "pass" and card_repo["boxes"]["loom"].get("why") == "this repo is the card",
       "a card repo is its own Loom evidence")
    ok(card_repo["boxes"]["gguf"]["verdict"] == "fail", "a card repo with no gguf and no lock does not pass gguf")

    # The org listing is per-token: a private card shows up only for an authenticated reader (fleet BACKLOG
    # line 242, measured 2026-12-15: 1bit-MONSTER/GLM-4.7-Flash-GGUF-loom -> 401 anonymous, so the loom box
    # passed on an authenticated run and failed on an anonymous one). Only public cards count, so the verdict
    # is the same for every reader.
    base["1bit-MONSTER/Inkling-2-Mini-Q4_K_M-GGUF"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                            ["README.md", "LICENSE", "M-Q4_K_M.gguf"])
    base["1bit-MONSTER/Inkling-2-Mini-GGUF-loom"] = dict(
        model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "model.json", "model.json.lock"]),
        private=True)
    auth = check(FakeHF(dict(base)), "1bit-MONSTER/Inkling-2-Mini-Q4_K_M-GGUF", "1bit-MONSTER")
    anon = check(FakeHF({k: v for k, v in base.items() if not v.get("private")}),
                 "1bit-MONSTER/Inkling-2-Mini-Q4_K_M-GGUF", "1bit-MONSTER")
    ok(auth["boxes"]["loom"]["verdict"] == anon["boxes"]["loom"]["verdict"] == "fail"
       and not auth["boxes"]["loom"].get("cards"),
       "a private family card does not satisfy the Loom box for an authenticated reader: %s" % auth["boxes"]["loom"])
    ok(any("private" in n for n in auth["notes"]), "the private-card skip is noted, not silent: %s" % auth["notes"])
    base["1bit-MONSTER/Inkling-2-Mini-Q4_K_M-GGUF-pub"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                               ["README.md", "LICENSE", "M-Q4_K_M.gguf"])
    base["1bit-MONSTER/Inkling-2-Mini-GGUF-loom-pub"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                             ["README.md", "LICENSE", "model.json", "model.json.lock"])
    pub = check(FakeHF(dict(base)), "1bit-MONSTER/Inkling-2-Mini-Q4_K_M-GGUF-pub", "1bit-MONSTER")
    ok(pub["boxes"]["loom"]["verdict"] == "pass" and pub["boxes"]["loom"].get("nearest") == "1bit-MONSTER/Inkling-2-Mini-GGUF-loom-pub",
       "a public card in the family still satisfies the Loom box, the private one beside it is skipped: %s" % pub["boxes"]["loom"])

    noc = check(hf, "1bit-MONSTER/Qwen3.8-27B-NORECIPE", "1bit-MONSTER")
    ok(noc["boxes"]["gguf"]["verdict"] == "fail", "bytes with no recipe fail gguf")

    # -- box 3 tier 2: behaviour evidence where the recipe cannot name its bytes (owner decision 2026-12-11) -------
    nosrc = "\n".join(l for l in GGUF_README.replace("source sha256 abc", "an imatrix and a 1024-token "
                                                                    "calibration set").splitlines()
                      if "same top-1" not in l.lower())
    ok("source sha256" not in nosrc.lower(), "the fixture recipe really drops the source sha256")
    tier = "\n\n| metric | value |\n|---|---|\n| same top-1 | %s |\n"
    base["1bit-MONSTER/TOP1HIGH"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                          readme=nosrc + tier % "97.99 %")
    base["1bit-MONSTER/TOP1LOW"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                         readme=nosrc + tier % "90.50 %")
    base["1bit-MONSTER/TOP1NONE"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                          readme=nosrc)
    # no run of ours, but the card types the winning number: the case the ruling is about
    base["1bit-MONSTER/TOPT1CARDONLY"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                               ["README.md", "LICENSE", "M-Q4_K_M.gguf"], readme=nosrc + tier % "97.99 %")
    # Behaviour evidence is OUR run, not the card's number (owner ruling 2026-12-11 22:00 AST): a typed 97.99 %
    # stands for nothing until we have measured it, so the fixture records runs for two repos and none for the others.
    # `run` must name a file a reader can open (#4473 review): the fixtures point at a file this tree really
    # carries, because before that check these two named `runs/...log` paths that existed nowhere and the arms
    # still passed -- the same hole the PR's own rows fell through when `.gitignore` swallowed the logs.
    set_quality_runs({"TOP1HIGH": {"top1": 97.99, "run": "registry/quality-runs.json", "at": "2026-12-12"},
                      "TOP1LOW": {"top1": 90.50, "run": "registry/quality-runs.json", "at": "2026-12-12"}})
    hi = check(hf, "1bit-MONSTER/TOP1HIGH", "1bit-MONSTER")["boxes"]["gguf"]
    ok(hi["verdict"] == "pass" and hi.get("behaviour_evidence") is True,
       "a recipe with no source sha256 passes on OUR logged same-top-1 at the bar: %s" % hi)
    ok("our run registry/quality-runs.json" in hi["why"] and "97.99" in hi["why"],
       "...and the pass names the run and the number it measured: %s" % hi["why"])
    lo = check(hf, "1bit-MONSTER/TOP1LOW", "1bit-MONSTER")["boxes"]["gguf"]
    ok(lo["verdict"] == "fail", "...a run under the bar does not: %s" % lo)
    ok("90.50" in lo["why"] and "95 %" in lo["why"], "...and the fail names the number and the bar: %s" % lo["why"])
    none = check(hf, "1bit-MONSTER/TOP1NONE", "1bit-MONSTER")["boxes"]["gguf"]
    ok(none["verdict"] == "fail", "a card that states no number is held back: %s" % none)
    ok("no run of ours records a same-top-1" in none["why"],
       "...and says it is a missing run, not a bad card: %s"
       % none["why"])
    # the card's own number must never stand in for provenance, however high it is
    cardonly = check(hf, "1bit-MONSTER/TOPT1CARDONLY", "1bit-MONSTER")["boxes"]["gguf"]
    ok(cardonly["verdict"] == "fail", "a typed 97.99 %% on the card, with no run of ours, does not pass: %s" % cardonly)
    ok("informational" in cardonly["why"] and "97.99" in cardonly["why"],
       "...and the box says the card's number is informational: %s" % cardonly["why"])
    ok(cardonly.get("card_top1") == 97.99 and cardonly.get("our_run") is None,
       "...while still carrying the card's number for display: %s" % cardonly)
    # the tier must not rescue a repo whose bytes are unexplained without a recipe either
    base["1bit-MONSTER/NORECIPE-TOP1"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                               ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                               readme="# M\nA model, no recipe.\n" + tier % "97.99 %")
    nrt = check(hf, "1bit-MONSTER/NORECIPE-TOP1", "1bit-MONSTER")["boxes"]["gguf"]
    ok(nrt["verdict"] == "fail", "tier 2 does not witness bytes with no recipe and only a typed number: %s" % nrt)
    ok("no recorded recipe" in nrt["why"] and "informational" in nrt["why"],
       "...and the fail names both what is missing and that the card's number is informational: %s" % nrt["why"])
    # a pointer that does not resolve is no evidence, however good the number (#4473 review: five rows in
    # `registry/quality-runs.json` named `quant-Q8_0.log` files that `.gitignore` had kept out of the commit)
    set_quality_runs({"TOP1GHOST": {"top1": 99.50, "run": "registry/quality-runs/NOT-IN-THIS-TREE.md",
                                    "at": "2026-12-12"},
                      "TOP1URL": {"top1": 97.00, "run": "https://example.invalid/run.log", "at": "2026-12-12"}})
    base["1bit-MONSTER/TOP1GHOST"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                           ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                           readme="# M\nA model, no recipe.\n" + tier % "99.50 %")
    ghost = check(hf, "1bit-MONSTER/TOP1GHOST", "1bit-MONSTER")["boxes"]["gguf"]
    ok(ghost["verdict"] == "fail", "a 99.50 %% row whose run file does not exist is not evidence: %s" % ghost)
    ok("does not resolve" in ghost["why"] and "NOT-IN-THIS-TREE.md" in ghost["why"],
       "...and the fail names the pointer that 404s: %s" % ghost["why"])
    base["1bit-MONSTER/TOP1URL"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                         ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                         readme="# M\nA model, no recipe.\n" + tier % "97.00 %")
    url = check(hf, "1bit-MONSTER/TOP1URL", "1bit-MONSTER")["boxes"]["gguf"]
    ok(url["verdict"] == "pass",
       "an http(s) run is taken at its word -- this tool does not fetch, and a reader can open it: %s" % url)
    set_quality_runs(None)

    # -- the `no-loom-yet` hatch: documented since the gate landed, implemented 2026-12-01 (engine#3724) --------
    nolo = GGUF_README + ("\ngate:\n  loom: no-loom-yet: qwen4exp (the checkpoint registers a block type the Loom\n"
                          "        programs do not implement yet); port tracked by #3491\n")
    base["1bit-MONSTER/Qwen3.8-27B-NOLOOM"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                                     readme=nolo)
    # its only neighbour is a card of another vendor, which is exactly the token trap below
    base.pop("1bit-MONSTER/Qwen3.8-27B-loom")
    nl_ = check(hf, "1bit-MONSTER/Qwen3.8-27B-NOLOOM", "1bit-MONSTER")
    ok(nl_["boxes"]["loom"]["verdict"] == "waived", "no-loom-yet with arch, reason and issue passes the Loom box: %s"
       % nl_["boxes"]["loom"])
    ok(nl_["boxes"]["loom"].get("arch") == "qwen4exp" and nl_["boxes"]["loom"].get("issue") == 3491,
       "the hatch records the architecture and the issue it tracks")
    ok(nl_["ok"], "a legitimately Loom-less model reaches green instead of failing forever")
    base["1bit-MONSTER/Qwen3.8-27B-NOLOOM-THIN"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                          ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                                          readme=GGUF_README + "\ngate:\n  loom: no-loom-yet: qwen4exp\n")
    nthin = check(hf, "1bit-MONSTER/Qwen3.8-27B-NOLOOM-THIN", "1bit-MONSTER")
    ok(nthin["boxes"]["loom"]["verdict"] == "fail", "a bare `no-loom-yet: <arch>` with no issue and no reason fails")
    ok("tracking issue" in nthin["boxes"]["loom"]["why"] and "reason" in nthin["boxes"]["loom"]["why"],
       "the refusal names the issue and the reason it is missing: %s" % nthin["boxes"]["loom"]["why"])
    # The declared architecture is checked against the repository's OWN config.json (BACKLOG 12-11: the hatch
    # validated shape only, so an invented architecture waived the Loom box). A mismatch refuses; an unreadable
    # config.json still waives, but says the architecture was not checked -- a GGUF-only repo ships no config.json.
    base["1bit-MONSTER/Qwen3.8-27B-NOLOOM-NOCFG"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                           ["README.md", "LICENSE", "M-Q4_K_M.gguf"], readme=nolo)
    ncfg = check(hf, "1bit-MONSTER/Qwen3.8-27B-NOLOOM-NOCFG", "1bit-MONSTER")
    ok(ncfg["boxes"]["loom"]["verdict"] == "waived" and ncfg["boxes"]["loom"].get("arch_checked") is False
       and "config.json unreadable" in ncfg["boxes"]["loom"]["why"],
       "no config.json: the hatch waives and says the architecture was not checked: %s" % ncfg["boxes"]["loom"]["why"])
    cfg_real = json.dumps({"architectures": ["Qwen4ForCausalLM"], "model_type": "qwen4"})
    base["1bit-MONSTER/Qwen3.8-27B-NOLOOM-CFG"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                         ["README.md", "LICENSE", "M-Q4_K_M.gguf"], readme=nolo)
    base["1bit-MONSTER/Qwen3.8-27B-NOLOOM-CFG"]["__files"] = {"config.json": cfg_real}
    ycfg = check(hf, "1bit-MONSTER/Qwen3.8-27B-NOLOOM-CFG", "1bit-MONSTER")
    ok(ycfg["boxes"]["loom"]["verdict"] == "waived" and ycfg["boxes"]["loom"].get("arch_checked") is True,
       "an architecture the config.json names (family prefix) waives: %s" % ycfg["boxes"]["loom"]["why"])
    base["1bit-MONSTER/Qwen3.8-27B-NOLOOM-INVENT"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                            ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                                            readme=nolo.replace("qwen4exp", "foobar7exp"))
    base["1bit-MONSTER/Qwen3.8-27B-NOLOOM-INVENT"]["__files"] = {"config.json": cfg_real}
    ninv = check(hf, "1bit-MONSTER/Qwen3.8-27B-NOLOOM-INVENT", "1bit-MONSTER")
    ok(ninv["boxes"]["loom"]["verdict"] == "fail"
       and ninv["boxes"]["loom"].get("refusal") == "no-loom-yet-arch-mismatch",
       "an invented architecture no longer waives the Loom box: %s" % ninv["boxes"]["loom"])
    ok(not ninv["ok"], "...and the repo is red, not green on a hatch about nothing")
    ok(hatch_arch_known(hf, "1bit-MONSTER/Qwen3.8-27B-NOLOOM-CFG", "qwen4") is True
       and hatch_arch_known(hf, "1bit-MONSTER/Qwen3.8-27B-NOLOOM-CFG", "Qwen4ForCausalLM") is True
       and hatch_arch_known(hf, "1bit-MONSTER/Qwen3.8-27B-NOLOOM-CFG", "glm5") is False,
       "the architecture key ignores case, separators and the ForCausalLM suffix")
    ok(hatch_arch_known(hf, "1bit-MONSTER/Qwen3.8-27B-NOLOOM-NOCFG", "qwen4exp") is None,
       "an unreadable config is cannot-tell, never a refusal")
    # The tracking issue must exist on the engine repo (BACKLOG line 232): 404 fails the hatch, an unreachable GitHub
    # cannot tell and keeps the waiver with issue_checked false.
    base["1bit-MONSTER/Qwen3.8-27B-NOLOOM-GHOST"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                           ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                                           readme=nolo.replace("#3491", "#987654"))
    hf.missing_issues.add(987654)
    nghost = check(hf, "1bit-MONSTER/Qwen3.8-27B-NOLOOM-GHOST", "1bit-MONSTER")
    hf.missing_issues.discard(987654)
    ok(nghost["boxes"]["loom"]["verdict"] == "fail"
       and nghost["boxes"]["loom"].get("refusal") == "no-loom-yet-issue-missing",
       "a no-loom-yet issue that does not exist fails the Loom box: %s" % nghost["boxes"]["loom"])
    hf_down = FakeHF(base, issue_probe_down=True)
    ndown = check(hf_down, "1bit-MONSTER/Qwen3.8-27B-NOLOOM", "1bit-MONSTER")
    ok(ndown["boxes"]["loom"]["verdict"] == "waived"
       and ndown["boxes"]["loom"].get("issue_checked") is False
       and "issue existence not checked" in ndown["boxes"]["loom"]["why"],
       "an unreachable GitHub issue probe cannot tell and keeps the waiver: %s" % ndown["boxes"]["loom"])
    # The architecture is the token the declaration LEADS with, not the first backticked thing in the rest of
    # the paragraph. Measured 2026-12-02: on cards whose `gate:` line also cites a reference path and an
    # instrument (`base-bf16.kld`, `llama-bench`), the old search reported one of those as the architecture.
    for label, text, arch in (
            ("inline in a gate line, with a backticked path after it",
             "- **Loom card** waived (`no-loom-yet: qwen35` \u2014 no Loom card exists for this family at our pin; "
             "the port is tracked in engine#3730) - **measured** fail (no KLD on `base-bf16.kld`)\n", "qwen35"),
            ("the bracketed form the Qwen3.8 cards use",
             "- **Loom card** waived (`no-loom-yet: qwen35`, tracked in engine#3730) - **measured** pass on "
             "`llama-bench`\n", "qwen35"),
            ("prose that starts with a word",
             "no-loom-yet: see `qwen4exp` in the table, because the builder does not exist yet -- #3401\n", "qwen4exp"),
            ("the documented dash form",
             "no-loom-yet: deepseek2 -- no builder in the pin -- #3512\n", "deepseek2")):
        got = (no_loom_yet(text) or {}).get("arch")
        ok(got == arch, "the hatch reads the architecture from %s (%s, not a later token)" % (label, got))

    # -- the `declined` hatch: a sub-artifact is not a release -----------------------------------------------
    dec = GGUF_README + ("\n> classified **`declined`**: an input container for the NVFP4/MXFP8 card, not a "
                         "standalone release and not servable on its own.\n")
    base["1bit-MONSTER/Qwen3.8-27B-DECLINED"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                      ["README.md", "traits.jsonl"], readme=dec)
    dc = check(hf, "1bit-MONSTER/Qwen3.8-27B-DECLINED", "1bit-MONSTER")
    ok(dc["status"] == "declined", "a card that declares `declined` with its reason reports declined, not fail: %s" % dc)
    ok(dc["boxes"]["gguf"]["verdict"] == "fail", "the boxes stay readable under a declined repo (the audit needs them)")
    base["1bit-MONSTER/Qwen3.8-27B-DECLARED-NOTHING"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                              ["README.md", "traits.jsonl"],
                                                              readme=GGUF_README + "\nThis sub-artifact is declined.\n")
    dn = check(hf, "1bit-MONSTER/Qwen3.8-27B-DECLARED-NOTHING", "1bit-MONSTER")
    ok(dn["status"] != "declined", "the bare word `declined` with no reason is not a hatch")
    ok(declined_hatch("we declined to measure prefill on this box") is None, "`declined to measure` is not a hatch")
    buf_dec = io.StringIO()
    report([dc], out=buf_dec)
    ok("DECLINED" in buf_dec.getvalue() and "1 repo(s), 0 pass, 0 mirrored, 1 declined, 0 fail" in buf_dec.getvalue(),
       "the report prints DECLINED and counts it apart from pass/fail: %s" % buf_dec.getvalue().splitlines()[-1])
    ok(report([dc], out=io.StringIO()) == 0, "a declined repo alone exits 0")

    # -- the `mirror` hatch: provenance, not a pass ---------------------------------------------------------
    rev = "5a454d977c64a5f6a4d1c3f4e0b2a8916f4b7d02"
    mir_line = ("mirror: TheBloke/phi-2-GGUF@%s — re-hosted TheBloke's Q4_K_M bytes unchanged; "
                "we did not quantise, convert or re-card them." % rev)
    base["1bit-MONSTER/phi-2-MIRROR"] = model("mit", ["microsoft/phi-2"], ["README.md", "LICENSE", "phi-2.Q4_K_M.gguf"],
                                              readme="# phi-2\n\n" + mir_line + "\n")
    mr = check(hf, "1bit-MONSTER/phi-2-MIRROR", "1bit-MONSTER")
    ok(mr["status"] == "mirrored", "a well-formed `mirror:` reports mirrored: %s" % mr.get("mirror"))
    ok(mr["ok"] is False, "a mirror is never counted as ok, even when its declaration is valid")
    ok(mr["mirror"]["upstream"] == "TheBloke/phi-2-GGUF" and mr["mirror"]["revision"] == rev,
       "the declaration keeps the upstream repo and the full 40-hex revision")
    buf_m = io.StringIO()
    report([mr], out=buf_m)
    table_rows = [l for l in buf_m.getvalue().splitlines() if l.startswith("1bit-MONSTER/phi-2-MIRROR")]
    ok("MIRRORED" in buf_m.getvalue() and table_rows and table_rows[0].rstrip().endswith("mirrored")
       and "1 repo(s), 0 pass, 1 mirrored, 0 declined, 0 fail" in buf_m.getvalue(),
       "the report prints MIRRORED in its own column and counts it in the tally: %s" % buf_m.getvalue().splitlines()[-1])
    ok(report([mr], out=io.StringIO()) == 0, "a well-formed mirror alone exits 0 (it is not a failure)")

    missing_rev = mir_line.replace("@" + rev, "@5a454d977c64")
    base["1bit-MONSTER/phi-2-MIRROR-SHORTREV"] = model("mit", ["microsoft/phi-2"], ["README.md", "LICENSE", "phi-2.Q4_K_M.gguf"],
                                                       readme="# phi-2\n\n" + missing_rev + "\n")
    ms = check(hf, "1bit-MONSTER/phi-2-MIRROR-SHORTREV", "1bit-MONSTER")
    ok(ms["mirror"]["ok"] is False and ms["status"] == "fail", "a short revision is malformed and fails")
    ok("40-hex revision" in ms["mirror"]["why"], "the malformed revision is named: %s" % ms["mirror"].get("why"))

    missing_reason = "mirror: TheBloke/phi-2-GGUF@" + rev
    base["1bit-MONSTER/phi-2-MIRROR-NOREASON"] = model("mit", ["microsoft/phi-2"], ["README.md", "LICENSE", "phi-2.Q4_K_M.gguf"],
                                                       readme="# phi-2\n\n" + missing_reason + "\n")
    mn = check(hf, "1bit-MONSTER/phi-2-MIRROR-NOREASON", "1bit-MONSTER")
    ok(mn["mirror"]["ok"] is False and mn["status"] == "fail", "a mirror with no reason fails")
    ok("the reason" in mn["mirror"]["why"], "the missing reason is named: %s" % mn["mirror"].get("why"))

    base["1bit-MONSTER/phi-2-MIRROR-BARE"] = model("mit", ["microsoft/phi-2"], ["README.md", "LICENSE", "phi-2.Q4_K_M.gguf"],
                                                   readme="# phi-2\n\nmirror: yes\n")
    mb = check(hf, "1bit-MONSTER/phi-2-MIRROR-BARE", "1bit-MONSTER")
    ok(mb["mirror"]["ok"] is False and mb["status"] == "fail", "a bare `mirror: yes` is malformed and fails")

    # the contradiction arm: a recipe on the card says we made the bytes, the declaration says we did not.
    # The declaration still stands (the bytes may still be upstream's) but the warning must be visible.
    base["1bit-MONSTER/phi-2-MIRROR-RECIPE"] = model("mit", ["microsoft/phi-2"], ["README.md", "LICENSE", "phi-2.Q4_K_M.gguf"],
                                                     readme=GGUF_README.replace("# M", "# M\n\n" + mir_line))
    mrec = check(hf, "1bit-MONSTER/phi-2-MIRROR-RECIPE", "1bit-MONSTER")
    ok(mrec["status"] == "mirrored", "a mirror with a recipe is still reported mirrored, not silently reclassified")
    ok(mrec["mirror"].get("warning") and "recipe" in mrec["mirror"]["warning"],
       "the recipe contradiction is warned: %s" % mrec["mirror"].get("warning"))

    # -- a mirror owes bytes, not a recipe (owner decision 2026-12-11, engine#3723) --------------------------
    # The bar is the same as a recipe's -- name the exact bytes -- but a re-host cannot name a quantizer command,
    # so box 3 compares sha256 against upstream at the pinned revision instead.
    sha = "9b6f7ce1b0a2d3e4f506172839405a6b7c8d9e0f1a2b3c4d5e6f708192a3b4c5"
    mirsha = ("mirror: TheBloke/phi-2-GGUF@%s — re-hosted TheBloke's Q4_K_M bytes unchanged; "
              "we did not quantise, convert or re-card them." % rev)
    base["TheBloke/phi-2-GGUF"] = model("mit", ["microsoft/phi-2"], ["README.md", "phi-2.Q4_K_M.gguf"],
                                        readme="# phi-2\n", hashes={"phi-2.Q4_K_M.gguf": sha})
    base["1bit-MONSTER/phi-2-MIRROR-SHA"] = model("mit", ["microsoft/phi-2"],
                                                 ["README.md", "LICENSE", "phi-2.Q4_K_M.gguf"],
                                                 readme="# phi-2\n\n" + mirsha + "\n",
                                                 hashes={"phi-2.Q4_K_M.gguf": sha})
    msha = check(hf, "1bit-MONSTER/phi-2-MIRROR-SHA", "1bit-MONSTER")
    ok(msha["boxes"]["gguf"]["verdict"] == "pass",
       "a mirror whose file sha256 matches upstream at the pinned revision passes box 3: %s" % msha["boxes"]["gguf"])
    ok("match" in msha["boxes"]["gguf"]["why"] and "by sha256" in msha["boxes"]["gguf"]["why"],
       "the pass says what it compared: %s" % msha["boxes"]["gguf"]["why"])
    ok((msha["boxes"]["gguf"].get("mirror_files") or [{}])[0].get("sha256") == sha,
       "the row keeps the repo's own hash")
    ok(msha["status"] == "mirrored", "a hash-matched mirror is still reported mirrored, never ok")

    base["1bit-MONSTER/phi-2-MIRROR-DRIFT"] = model("mit", ["microsoft/phi-2"],
                                                   ["README.md", "LICENSE", "phi-2.Q4_K_M.gguf"],
                                                   readme="# phi-2\n\n" + mirsha + "\n",
                                                   hashes={"phi-2.Q4_K_M.gguf": sha[:-1] + "0"})
    mdrift = check(hf, "1bit-MONSTER/phi-2-MIRROR-DRIFT", "1bit-MONSTER")
    ok(mdrift["boxes"]["gguf"]["verdict"] == "fail",
       "a mirror whose bytes differ from upstream fails box 3: %s" % mdrift["boxes"]["gguf"])
    ok("phi-2.Q4_K_M.gguf" in mdrift["boxes"]["gguf"]["why"], "the mismatching file is named")

    base["1bit-MONSTER/phi-2-MIRROR-GONE"] = model("mit", ["microsoft/phi-2"],
                                                  ["README.md", "LICENSE", "phi-2.Q4_K_M.gguf"],
                                                  readme="# phi-2\n\nmirror: TheBloke/gone-GGUF@%s — re-hosted bytes "
                                                         "unchanged; we did not quantise or re-card them.\n" % rev,
                                                  hashes={"phi-2.Q4_K_M.gguf": sha})
    mgone = check(hf, "1bit-MONSTER/phi-2-MIRROR-GONE", "1bit-MONSTER")
    ok(mgone["boxes"]["gguf"]["verdict"] == "cannot-tell",
       "an upstream that will not load is cannot-tell, not a pass and not a fail: %s" % mgone["boxes"]["gguf"])

    # -- a release that ships no GGUF is checked by its own format box (owner decision 2026-12-11) ------------
    lock = '{"format": "1bit-model-lock/1", "files": [{"origin": "model.q4nx", "sha256": "%s"}]}' % sha
    base["1bit-MONSTER/q4nx-NPU"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                          ["README.md", "LICENSE", "model.q4nx", "config.json", "model.json.lock"],
                                          hashes={"model.q4nx": sha}, files={"model.json.lock": lock})
    q4 = check(hf, "1bit-MONSTER/q4nx-NPU", "1bit-MONSTER")
    ok(q4["boxes"]["gguf"]["verdict"] == "waived",
       "a Q4NX release's gguf box is waived, not failed: %s" % q4["boxes"]["gguf"])
    ok(q4["boxes"]["format"]["verdict"] == "pass",
       "the format box passes when the manifest ships: %s" % q4["boxes"]["format"])

    base["1bit-MONSTER/q4nx-NOMANIFEST"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                ["README.md", "LICENSE", "model.q4nx"],
                                                hashes={"model.q4nx": sha})
    q4n = check(hf, "1bit-MONSTER/q4nx-NOMANIFEST", "1bit-MONSTER")
    ok(q4n["boxes"]["format"]["verdict"] == "fail",
       "a Q4NX release with no manifest fails the format box: %s" % q4n["boxes"]["format"])
    ok(q4n["status"] == "fail", "and the repo fails, so the waiver cannot hide a missing manifest")

    # ZR1-1.5B-GGUF's bundle, live: an NPU plan.json that describes the shapes and records no sha256 (2026-12-11)
    base["1bit-MONSTER/q4nx-PLANONLY"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                               ["README.md", "LICENSE", "npu-container-q8/model.q4nx",
                                                "npu-container-q8/plan.json"],
                                               hashes={"npu-container-q8/model.q4nx": sha},
                                               files={"npu-container-q8/plan.json":
                                                      '{"format": "1bit-npu-plan/1", "model": {"hidden": 1536}}'})
    q4p = check(hf, "1bit-MONSTER/q4nx-PLANONLY", "1bit-MONSTER")
    ok(q4p["boxes"]["format"]["verdict"] == "fail",
       "a plan.json that records no sha256 does not pin the container: %s" % q4p["boxes"]["format"])
    ok("shape the bytes, not which bytes" in q4p["boxes"]["format"]["why"],
       "and the reason says the plan names shapes, not bytes: %s" % q4p["boxes"]["format"].get("why"))
    ok(q4p["boxes"]["format"]["manifests"] == ["npu-container-q8/plan.json"],
       "the plan is still reported as the manifest that exists")

    # a box that fails a repo must be able to print why (review, 2026-12-11): `format` was invisible
    # main had already pulled the box list into BOX_NAMES/BOX_COLUMNS by the time this rebased (#4251): the box
    # must be in the list the printer walks AND have a column of its own, or a failing format box prints a row of
    # green boxes with no cause -- the exact failure this fix was written for.
    ok("format" in BOX_NAMES, "the report printer walks the format box")
    ok(any(name == "format" for name, _ in BOX_COLUMNS), "and the format box has its own column")
    ok(reportable(q4n["boxes"]["format"]),
       "a failing format box is printed: %s" % q4n["boxes"]["format"])
    ok(not reportable({"verdict": "waived", "applies": False}),
       "a box that does not apply is not printed on every GGUF repo")
    ok(reportable({"verdict": "waived", "why": "no Loom card in the family"}),
       "a meaningful waiver still prints")

    # the operator must be able to see, in the report, which box failed -- the table and the detail lines
    buf_n = io.StringIO()
    report([q4n], out=buf_n)
    text_n = buf_n.getvalue()
    ok("fmt" in text_n.splitlines()[0], "the table carries the format column: %s" % text_n.splitlines()[0].strip())
    row_n = [l for l in text_n.splitlines() if l.startswith("1bit-MONSTER/q4nx-NOMANIFEST")][0]
    ok(row_n.split()[4] == "FAIL", "and a failing format box shows FAIL in it: %s" % row_n.strip())
    ok(any(l.strip().startswith("format") for l in text_n.splitlines()),
       "and the detail lines name the box: %s" % text_n)
    buf_g = io.StringIO()
    report([q4], out=buf_g)
    ok(not any("no .q4nx ships" in l for l in buf_g.getvalue().splitlines()),
       "a GGUF repo does not print the not-applicable format waiver")
    buf_p = io.StringIO()
    report([q4], out=buf_p)
    row_p = [l for l in buf_p.getvalue().splitlines() if l.startswith("1bit-MONSTER/q4nx-NPU")][0].split()
    ok(row_p[4] == "ok" and row_p[5] == "FAIL",
       "the fmt column is the format box, not a repeat of loom: %s" % " ".join(row_p))

    # `nodigest` and `absent` are different facts from `differ`, and need different verdicts
    base["1bit-MONSTER/phi-2-MIRROR-NOHASH"] = model("mit", ["microsoft/phi-2"], ["README.md", "LICENSE"],
                                                     readme="# phi-2\n\n" + mir_line + "\n")
    base["1bit-MONSTER/phi-2-MIRROR-NOHASH"]["siblings"].append({"rfilename": "phi-2.Q4_K_M.gguf", "blobId": "a" * 40})
    mnh = check(hf, "1bit-MONSTER/phi-2-MIRROR-NOHASH", "1bit-MONSTER")
    ok(mnh["boxes"]["gguf"]["verdict"] == "cannot-tell",
       "a listing with no sha256 is cannot-tell, not a mismatch: %s" % mnh["boxes"]["gguf"])
    ok("nothing was compared" in mnh["boxes"]["gguf"]["why"],
       "and it says nothing was compared: %s" % mnh["boxes"]["gguf"].get("why"))

    # The mixed case the arm above does not reach: WE carry a sha256 and upstream carries the file as a plain
    # git blob (no LFS). A `blobId` is not a sha256, so there is nothing to compare -- cannot-tell, not a mismatch.
    upblob = mir_line.replace("TheBloke/phi-2-GGUF@", "TheBloke/phi-2-GGUF-BLOBONLY@")
    base["TheBloke/phi-2-GGUF-BLOBONLY"] = model("mit", ["microsoft/phi-2"], ["README.md", "phi-2.Q4_K_M.gguf"],
                                                 readme="# phi-2\n")
    base["TheBloke/phi-2-GGUF-BLOBONLY"]["siblings"][-1]["blobId"] = "b" * 40
    base["1bit-MONSTER/phi-2-MIRROR-UPBLOB"] = model("mit", ["microsoft/phi-2"],
                                                     ["README.md", "LICENSE", "phi-2.Q4_K_M.gguf"],
                                                     readme="# phi-2\n\n" + upblob + "\n",
                                                     hashes={"phi-2.Q4_K_M.gguf": sha})
    mub = check(hf, "1bit-MONSTER/phi-2-MIRROR-UPBLOB", "1bit-MONSTER")
    ok(mub["boxes"]["gguf"]["verdict"] == "cannot-tell",
       "an upstream git blobId is not a digest: cannot-tell, not a mismatch: %s" % mub["boxes"]["gguf"])
    ok("nothing was compared" in (mub["boxes"]["gguf"].get("why") or ""),
       "and it says nothing was compared: %s" % mub["boxes"]["gguf"].get("why"))

    base["1bit-MONSTER/phi-2-MIRROR-ABSENT"] = model("mit", ["microsoft/phi-2"], ["README.md", "LICENSE", "gone.gguf"],
                                                     readme="# phi-2\n\n" + mir_line + "\n",
                                                     hashes={"gone.gguf": sha})
    mab = check(hf, "1bit-MONSTER/phi-2-MIRROR-ABSENT", "1bit-MONSTER")
    ok(mab["boxes"]["gguf"]["verdict"] == "fail",
       "a file upstream does not carry is a fail: %s" % mab["boxes"]["gguf"])
    ok("are not in" in mab["boxes"]["gguf"]["why"] or "is not in" in mab["boxes"]["gguf"]["why"],
       "and it says the file is absent, not that it differs: %s" % mab["boxes"]["gguf"].get("why"))

    # -- `same_family` on a generic token: `flash` is not a family (engine#3724) ------------------------------
    ok(same_family("1bit-MONSTER/GLM-4.7-Flash-GGUF", "1bit-MONSTER/GLM-4.7-Flash-GGUF-loom") == ["glm"],
       "GLM-4.7-Flash still finds its own family card")
    ok(same_family("1bit-MONSTER/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP", "1bit-MONSTER/GLM-4.7-Flash-GGUF-loom") == [],
       "Qwen3.8-Flash-Next and GLM-4.7-Flash-loom are not one family (`flash` is a marketing word)")
    ok(same_family("1bit-MONSTER/Qwen2.5-Coder-7B-GGUF", "1bit-MONSTER/Qwen2.5-Coder-1.5B-loom") == [],
       "the size guard still separates two sizes of one family")
    base["1bit-MONSTER/GLM-4.7-Flash-GGUF-loom"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                          ["README.md", "LICENSE", "model.json", "model.json.lock"])
    base["1bit-MONSTER/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                                    ["README.md", "LICENSE", "M.gguf"])
    fn = check(hf, "1bit-MONSTER/Qwen3.8-Flash-Next-UD-Q4_K_XL-MTP", "1bit-MONSTER")
    ok(fn["boxes"]["loom"]["verdict"] == "fail",
       "a GLM-...-Flash-loom neighbour does not satisfy a Qwen3.8-Flash-Next repo's Loom box: %s" % fn["boxes"]["loom"])
    ok(fn["boxes"]["loom"]["cards"] == [], "the false-positive neighbour is not listed as a card at all")

    # -- rows that say the opposite are not evidence (engine#3723, defect 4) ---------------------------------
    no_ladder = GGUF_README.split("## Ladder")[0] + "## How\nllama-quantize, source sha256 abc.\n"
    adm = no_ladder.replace("| Mean KLD | 0.020 |", "| Mean KLD | unmeasured |") \
                   .replace("| Same top-1 | 97.4 % |", "| Same top-1 | reference-unrecorded |") \
                   .replace("| prefill pp512 | 560 tok/s |", "| prefill pp512 | unmeasured |")
    base["1bit-MONSTER/Qwen3.8-27B-ADMITS"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                    ["README.md", "LICENSE", "M-Q4_K_M.gguf"], adm)
    ad = check(hf, "1bit-MONSTER/Qwen3.8-27B-ADMITS", "1bit-MONSTER")
    ok(ad["boxes"]["measured"]["verdict"] == "fail",
       "a card whose only quality/prefill rows say unmeasured fails the measured box: %s" % ad["boxes"]["measured"]["why"])
    ok(ad["boxes"]["measured"]["numeric_rows"]["quality"] == 0 and ad["boxes"]["measured"]["numeric_rows"]["prefill"] == 0,
       "the admitting rows are not counted as numeric rows")
    ok(len(ad["boxes"]["measured"]["numeric_rows"]["admissions"]) == 3,
       "the admissions are listed, so the refusal is legible")
    # the owner's bar (2026-12-11): behaviour evidence is a NUMBER >= 95 %, so a sub-bar card is held back
    ok(same_top1_pct("| Same top-1 | 97.4 % |") == 97.4, "same_top1_pct reads a percentage row")
    ok(same_top1_pct("| Same top-1 | 0.978 |") == 97.8, "same_top1_pct reads a fraction as a percentage")
    ok(same_top1_pct("| Same top-1 token | **93.627 ± 0.382 %** |") == 93.627,
       "same_top1_pct reads the mean of a `±` pair, not the uncertainty")
    ok(same_top1_pct("| same top-1 | **96.740 ± 0.278 %** (KLD 0.007205) |") == 96.74,
       "same_top1_pct ignores a KLD sitting beside the top-1 in the same cell")
    ok(same_top1_pct("| Same top-1 | unmeasured |") is None, "same_top1_pct reads no number from an admission")
    ok(same_top1_pct("| Mean KLD | 0.041 |") is None, "same_top1_pct ignores a row that is not the top-1 row")
    # end to end: the fixture card's own row moved under the bar is a fail with `held`
    hf.models["1bit-MONSTER/Qwen3.8-27B-BELOWBAR"] = model(
        "apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
        readme=GGUF_README.replace("| Same top-1 | 97.4 % |", "| Same top-1 | 91.6 % |"))
    sub = check(hf, "1bit-MONSTER/Qwen3.8-27B-BELOWBAR", "1bit-MONSTER")
    ok(sub["boxes"]["measured"]["verdict"] == "fail" and sub["boxes"]["measured"].get("held"),
       "a card under the 95 % same-top-1 bar is held back: " + str(sub["boxes"]["measured"]))
    ok("91.6" in sub["boxes"]["measured"]["why"], "the held reason names the measured number")

    # the licence TEXT decides box 1 (owner ruling 2026-12-11): a positive mismatch fails, unnamed text is
    # cannot-tell, and a custom family registered in LICENCES can pass
    PAD = "  " + "the remainder of this licence, in prose, at uninteresting length. " * 6
    apache_txt = "Apache License\nVersion 2.0, January 2004\n" + PAD
    mit_txt = "Permission is hereby granted, free of charge, to any person obtaining a copy\n" + PAD
    bsd3_txt = "Redistribution and use in source and binary forms, with or without modification\n" + PAD + \
               "\nNeither the name of the copyright holder nor the names of its contributors\n"
    lfm_txt = "LFM Open License v1.0\n" + PAD
    ok(fingerprint(apache_txt) == "apache-2.0", "an Apache text fingerprints as apache-2.0")
    ok(fingerprint(mit_txt) == "mit", "an MIT text fingerprints as mit")
    ok(fingerprint(bsd3_txt) == "bsd-3-clause", "a 3-clause BSD text is not read as 2-clause")
    ok(fingerprint("proprietary terms we have no marks for\n" + PAD) is None, "an unregistered text fingerprints as None")
    hf.models["LFM/LFM2-1.2B"] = {"id": "LFM/LFM2-1.2B", "cardData": card("other", "lfm1.0"),
                                  "siblings": [{"rfilename": "README.md"}]}
    # a base whose `license:` field has no file behind it cannot beat our cited text (ruling 2026-12-12): the
    # conflict is between a claim and a text, so the gate says cannot-tell instead of failing the correct card
    qwen_research_txt = "Qwen RESEARCH LICENSE AGREEMENT\n" + PAD
    ok(fingerprint(qwen_research_txt) == "qwen-research", "a Qwen research text fingerprints as qwen-research")
    hf.models["ggml-org/Qwen3.8-27B-GGUF"] = {"id": "ggml-org/Qwen3.8-27B-GGUF", "cardData": card("apache-2.0"),
                                             "siblings": [{"rfilename": "README.md"}]}
    hf.models["1bit-MONSTER/Qwen3.8-27B-UNBACKED"] = model(
        "other", ["ggml-org/Qwen3.8-27B-GGUF"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
        name="qwen-research", files={"LICENSE": qwen_research_txt})
    unbacked = check(hf, "1bit-MONSTER/Qwen3.8-27B-UNBACKED", "1bit-MONSTER")
    ok(unbacked["boxes"]["licence"]["verdict"] == "cannot-tell",
       "a cited text against an unbacked base claim is cannot-tell: " + str(unbacked["boxes"]["licence"]))
    ok("no licence file behind that claim" in (unbacked["boxes"]["licence"].get("why") or ""),
       "the reason says the base claim has no file: " + str(unbacked["boxes"]["licence"].get("why")))
    # ...but a BACKED base claim still fails our different known text, or the branch above would be a free pass
    hf.models["Qwen/Qwen3.8-27B-BACKED"] = {"id": "Qwen/Qwen3.8-27B-BACKED", "cardData": card("apache-2.0"),
                                            "siblings": [{"rfilename": "README.md"}, {"rfilename": "LICENSE"}],
                                            "__files": {"LICENSE": apache_txt}}
    hf.models["1bit-MONSTER/Qwen3.8-27B-BACKEDCARD"] = model(
        "other", ["Qwen/Qwen3.8-27B-BACKED"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
        name="qwen-research", files={"LICENSE": qwen_research_txt})
    backed = check(hf, "1bit-MONSTER/Qwen3.8-27B-BACKEDCARD", "1bit-MONSTER")
    ok(backed["boxes"]["licence"]["verdict"] == "fail",
       "a backed base claim still fails a different cited text: " + str(backed["boxes"]["licence"]))

    # a base whose front matter names its licence only by `license_name:` (no `license:` key, as
    # Qwen/Qwen2.5-VL-3B-Instruct does) still declares a custom licence: read it as `other:<name>`, or the chain
    # reaches no licence and a correct card reads cannot-tell (engine#3723, 1bit-MONSTER/Qwen2.5-VL-3B-Instruct-GGUF)
    hf.models["Qwen/Qwen2.5-VL-3B-NAMEONLY"] = {"id": "Qwen/Qwen2.5-VL-3B-NAMEONLY", "cardData": {"license_name": "qwen-research"},
                                                "siblings": [{"rfilename": "README.md"}, {"rfilename": "LICENSE"}],
                                                "__files": {"LICENSE": qwen_research_txt}}
    ok(norm_licence({"license_name": "qwen-research"}) == ("other:qwen-research", "qwen-research"),
       "a card with only license_name reads as other:<name>: " + str(norm_licence({"license_name": "qwen-research"})))
    hf.models["1bit-MONSTER/Qwen2.5-VL-3B-NAMEONLY-GGUF"] = model(
        "other", ["Qwen/Qwen2.5-VL-3B-NAMEONLY"], ["README.md", "LICENSE", "M-Q8_0.gguf"],
        name="qwen-research", files={"LICENSE": qwen_research_txt})
    nameonly = check(hf, "1bit-MONSTER/Qwen2.5-VL-3B-NAMEONLY-GGUF", "1bit-MONSTER")
    ok(nameonly["boxes"]["licence"]["verdict"] == "pass",
       "a base declaring only license_name reaches its licence through the chain: " + str(nameonly["boxes"]["licence"]))
    ok(norm_licence({}) == (None, None) and norm_licence({"license": "mit"}) == ("mit", "mit"),
       "no licence keys still reads as none, and a plain licence is unchanged")

    hf.models["1bit-MONSTER/Qwen3.8-27B-MIXLIC"] = model(
        "apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
        files={"LICENSE": mit_txt})
    mix = check(hf, "1bit-MONSTER/Qwen3.8-27B-MIXLIC", "1bit-MONSTER")
    ok(mix["boxes"]["licence"]["verdict"] == "fail",
       "an Apache requirement met by a different known licence fails: " + str(mix["boxes"]["licence"]))
    hf.models["1bit-MONSTER/Qwen3.8-27B-PROGRAMS"] = model(
        "apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE-programs.md", "M-Q4_K_M.gguf"],
        files={"LICENSE-programs.md": mit_txt})
    prog = check(hf, "1bit-MONSTER/Qwen3.8-27B-PROGRAMS", "1bit-MONSTER")
    ok(prog["boxes"]["licence"]["verdict"] == "fail" and "none is present" in prog["boxes"]["licence"]["why"],
       "a component licence is not read as the model licence: " + str(prog["boxes"]["licence"]))
    hf.models["1bit-MONSTER/Qwen3.8-27B-LFMLIC"] = model(
        "other", ["LFM/LFM2-1.2B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
        name="lfm1.0", files={"LICENSE": lfm_txt})
    lfml = check(hf, "1bit-MONSTER/Qwen3.8-27B-LFMLIC", "1bit-MONSTER")
    ok(lfml["boxes"]["licence"]["verdict"] == "pass",
       "a registered custom family with its own text passes: " + str(lfml["boxes"]["licence"]))
    hf.models["1bit-MONSTER/Qwen3.8-27B-LFMLIC2"] = model(
        "other", ["LFM/LFM2-1.2B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
        name="lfm1.0", files={"LICENSE": apache_txt})
    lfml2 = check(hf, "1bit-MONSTER/Qwen3.8-27B-LFMLIC2", "1bit-MONSTER")
    ok(lfml2["boxes"]["licence"]["verdict"] == "fail",
       "an LFM card shipping Apache text fails: " + str(lfml2["boxes"]["licence"]))
    hf.models["1bit-MONSTER/Qwen3.8-27B-UNKLIC"] = model(
        "other", ["LFM/LFM2-1.2B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
        name="lfm1.0", files={"LICENSE": "proprietary terms we have no marks for\n" + PAD})
    unk = check(hf, "1bit-MONSTER/Qwen3.8-27B-UNKLIC", "1bit-MONSTER")
    ok(unk["boxes"]["licence"]["verdict"] == "cannot-tell",
       "text with no registered marks is cannot-tell, not a fail: " + str(unk["boxes"]["licence"]))
    ok(reference_named("| Same top-1 | reference-unrecorded |") is None,
       "the word `reference` alone is not a named reference")
    ok(reference_named("against ref-mini-f32factors-512x16.kld") == "ref-mini-f32factors-512x16.kld",
       "a reference path is a named reference")
    # a hash has to be the reference's hash, on the line that talks about the reference (engine#4117) --------
    ok(reference_named("Measured on Strix Halo with the payload's llama.cpp (build `5776842df`, -ngl 99),") is None,
       "a llama.cpp build id is not a named reference")
    ok(reference_named("| `Zamba2-7B-Instruct-Q8_0.gguf` | 5f3c1d9e0a2b4801 | 9.2 GiB |") is None,
       "a published file's sha256 is not a named reference")
    ok(reference_named("| mean KLD vs the BF16 reference, sha256 `8130331f0af1` |") == "8130331f0af1",
       "the reference's own sha256, named as the reference, is a named reference")
    ok(reference_named("it measures 90.5 % same top-1 against the BF16 of Qwen/Qwen3-4B, engine build `7c4f4885`.")
       is None, "an engine build next to the quality number is not the reference")
    ok(reference_named("it measures 90.5 % same top-1 against the BF16 of Qwen/Qwen3-4B @ `67d34da5`, build `7c4f4885`.")
       == "67d34da5", "the source revision is the reference even when the engine pin follows it")
    ok(reference_named("KLD against the BF16, instrument `llama-perplexity --kl-divergence`, fork 7c4f4885, CPU.") is None,
       "a converter fork id is not the reference")
    ok(measured_rows("| metric | value |\n|---|---|\n| Mean KLD | 0.020 |\n| prefill | unmeasured |") ==
       {"quality": 1, "decode": 0, "prefill": 0, "admissions": ["prefill | unmeasured"], "admitted": {},
        "admission_rows": [{"line": "prefill | unmeasured", "kind": "prefill", "reason": ""}]},
       "one real row counts, the admitting row does not")

    # -- an honest `unmeasured` row: why it is absent is part of the evidence ---------------------------------
    honest = GGUF_README.replace("| prefill pp512 | 560 tok/s |",
                                 "| prefill pp512 | unmeasured | not measured for these files |")
    # same repo object, a README that admits one gap: the box passes on the measured parts, not on the gap
    base["1bit-MONSTER/Qwen3.8-27B-HONEST"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                    ["README.md", "LICENSE", "M-Q4_K_M.gguf"], honest)
    hb = check(hf, "1bit-MONSTER/Qwen3.8-27B-HONEST", "1bit-MONSTER")
    ok(hb["boxes"]["measured"]["verdict"] == "pass",
       "quality + decode measured and prefill declared unmeasured with a reason passes the measured box: %s"
       % hb["boxes"]["measured"].get("why"))
    ok(hb["boxes"]["measured"]["numeric_rows"]["admitted"].get("prefill") is True,
       "the declared prefill gap is recorded as an admission with a reason")
    allgap = "# M\n| metric | value |\n|---|---|\n| quality (KLD) | unmeasured | the drafter is verified by the target's output |\n| decode | unmeasured | not measured for these files |\n| prefill | unmeasured | not measured for these files |\n"
    base["1bit-MONSTER/Qwen3.8-27B-ALLGAP"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                     ["README.md", "LICENSE", "M-Q4_K_M.gguf"], allgap)
    ag = check(hf, "1bit-MONSTER/Qwen3.8-27B-ALLGAP", "1bit-MONSTER")
    ok(ag["boxes"]["measured"]["verdict"] == "unmeasured" and ag["status"] == "fail",
       "a card with no measurement at all is `unmeasured`, and stays red: %s" % ag["boxes"]["measured"].get("why"))
    ok("unmeasured with a reason" in ag["boxes"]["measured"]["why"],
       "the unmeasured verdict names the declaration rather than a missing instrument")

    # a sweet-spot miss and the two honest declarations
    prose = GGUF_README.replace("## Ladder\n| quant | size GiB | mean KLD | decode tok/s |\n|---|---|---|---|\n"
                                "| Q4_K_M | 15.0 | 0.020 | 18.9 |\n| **Q4_K_M+MTP** | **15.7** | **0.020** | **18.9** |\n"
                                "| Q5_K_M | 17.0 | 0.014 | 17.0 |\nSelection: best KLD per GiB at held decode.\n", "")
    base["1bit-MONSTER/Qwen3.8-27B-PROSE"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"], prose)
    pr = check(hf, "1bit-MONSTER/Qwen3.8-27B-PROSE", "1bit-MONSTER")
    ok(pr["boxes"]["sweet_spot"]["verdict"] == "fail", "a pick with no ladder fails box 6")
    ok(pr["boxes"]["sweet_spot"]["refusal"] == "sweet-spot-unmeasured", "the refusal is named sweet-spot-unmeasured")

    unpub = GGUF_README.replace("| **Q4_K_M+MTP** | **15.7** | **0.020** | **18.9** |",
                                "| **Q6_K** | **19.0** | **0.014** | **17.0** |")
    base["1bit-MONSTER/Qwen3.8-27B-UNPUB"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"], unpub)
    up = check(hf, "1bit-MONSTER/Qwen3.8-27B-UNPUB", "1bit-MONSTER")
    ok(up["boxes"]["sweet_spot"]["verdict"] == "fail", "a ladder whose pick is not published fails box 6")
    ok(sweet_spot("| q | size | KLD |\n|---|---|---|\n| a | 1 | 2 |\n| **x-Q8_0, best overall** | 2 | 1 |\n| c | 3 | 0 |",
                  ["x-Q4_K_M.gguf"])["verdict"] == "pick-not-published", "pick-not-published is detected directly")
    # The advertised pick's OWN same-top-1 is checked against the bar (fleet BACKLOG line 245): the bar used to be
    # read only from box 5's single summary row, so a card could bold a 77.6 % rung as its pick and still pass
    # box 6. A ladder whose pick row states a same-top-1 under the bar is `pick-under-bar` (held).
    _ladder_top1 = ("| **Qwen3.8-27B** | size | Mean KLD | Same top-1 |\n|---|---|---|---|\n"
                    "| Q8_0 | 1 | 0.0186 | 92.16 % |\n"
                    "| **Q6_K, sweet spot** | 2 | 0.1320 | 78.78 % |\n"
                    "| Q4_K_M | 3 | 0.2546 | 72.21 % |\n"
                    "\nSelection: best KLD per GiB at held decode.\n")
    _st = sweet_spot(_ladder_top1, ["Q8_0.gguf", "M-Q6_K.gguf"])
    ok(_st["verdict"] == "pick-under-bar" and abs(_st.get("pick_top1", -1.0) - 78.78) < 1e-9,
       "a ladder whose pick row measures under the 95 %% bar is pick-under-bar: %s" % _st)
    ok(sweet_spot(_ladder_top1.replace("| 78.78 % |", "| 96.2 % |"),
                  ["Q8_0.gguf", "M-Q6_K.gguf"])["verdict"] == "measured",
       "a pick row at or above the bar stays measured")
    ok(sweet_spot(_ladder_top1.replace("| 78.78 % |", "| unmeasured |"),
                  ["Q8_0.gguf", "M-Q6_K.gguf"])["verdict"] == "measured",
       "an admitted pick top-1 is not read as a number")
    ok(sweet_spot(_ladder_top1.replace("Same top-1", "Notes"),
                  ["Q8_0.gguf", "M-Q6_K.gguf"])["verdict"] == "measured",
       "a ladder with no top-1 column does not invent a pick percentage")
    # The qualifier branch and the pick-under-bar rule: a card that names a quality selection rule is judged on
    # its pick row, so a qualifying sentence does not override the bar (the Mamba-370M card that raised fleet
    # BACKLOG line 245 says "Below our quality bar" and still advertised a 77.6 % pick); without a named rule the
    # declared speed-first/quality-first sentence is the pass path.
    ok(sweet_spot(_ladder_top1 + "\nThis is a speed experiment, not a quality pick.\n",
                  ["Q8_0.gguf", "M-Q6_K.gguf"])["verdict"] == "pick-under-bar",
       "a qualifier does not override a named quality rule whose pick is under the bar")
    ok(sweet_spot(_ladder_top1 + "\n> **Below our quality bar.**\n\nThis is a speed experiment, not a quality pick.\n",
                  ["Q8_0.gguf", "M-Q6_K.gguf"])["verdict"] == "pick-under-bar",
       "the Mamba-370M warning sentence does not turn an under-bar bold pick into a pass")
    ok(sweet_spot(_ladder_top1.replace("Q6_K, sweet spot", "Q6_K")
                  .replace("Selection: best KLD per GiB at held decode.\n", "")
                  + "\nThis is a speed experiment, not a quality pick.\n",
                  ["Q8_0.gguf", "M-Q6_K.gguf"])["verdict"] == "declared-speed-first",
       "a declared speed-first card with no named quality rule still takes the qualifier branch")
    _under = GGUF_README.replace(
        "## Ladder\n| quant | size GiB | mean KLD | decode tok/s |\n|---|---|---|---|\n"
        "| Q4_K_M | 15.0 | 0.020 | 18.9 |\n"
        "| **Q4_K_M+MTP** | **15.7** | **0.020** | **18.9** |\n"
        "| Q5_K_M | 17.0 | 0.014 | 17.0 |\n",
        "## Ladder\n| quant | size GiB | mean KLD | same top-1 | decode tok/s |\n|---|---|---|---|---|\n"
        "| Q4_K_M | 15.0 | 0.020 | 96.1 % | 18.9 |\n"
        "| **Q4_K_M+MTP** | **15.7** | **0.020** | **77.6 %** | **18.9** |\n"
        "| Q5_K_M | 17.0 | 0.014 | 95.8 % | 17.0 |\n")
    base["1bit-MONSTER/Qwen3.8-27B-UNDERPICK"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                      ["README.md", "LICENSE", "M-Q4_K_M.gguf"], _under)
    upk = check(hf, "1bit-MONSTER/Qwen3.8-27B-UNDERPICK", "1bit-MONSTER")
    ok(upk["boxes"]["sweet_spot"]["verdict"] == "fail" and upk["boxes"]["sweet_spot"].get("held") is True,
       "box 6 holds a card whose bold pick is under the bar: %s" % upk["boxes"]["sweet_spot"])
    ok(upk["boxes"]["sweet_spot"].get("refusal") == "sweet-spot-pick-under-bar",
       "the held refusal is named sweet-spot-pick-under-bar")
    ok("77.60" in upk["boxes"]["sweet_spot"]["why"], "the refusal names the pick's measured number")
    ok(upk["boxes"]["measured"]["verdict"] == "pass", "the summary row box 5 reads is untouched")
    base["1bit-MONSTER/Qwen3.8-27B-UNDERPICKW"] = model(
        "apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
        _under + "\ngate-waived: sweet_spot -- the pick is under the 95 % bar and every rung above it was "
                 "measured and also misses -- #3723\n")
    upw = check(hf, "1bit-MONSTER/Qwen3.8-27B-UNDERPICKW", "1bit-MONSTER")
    ok(upw["boxes"]["sweet_spot"]["verdict"] == "waived"
       and upw["boxes"]["sweet_spot"].get("waived_from") == "fail",
       "a recorded gate-waived: sweet_spot decision still waives the held pick: %s" % upw["boxes"]["sweet_spot"])

    speed = GGUF_README + "\nThis is a speed experiment, not a quality pick.\n"
    base["1bit-MONSTER/Qwen3.8-27B-SPEED"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"], speed)
    sp = check(hf, "1bit-MONSTER/Qwen3.8-27B-SPEED", "1bit-MONSTER")
    ok(sp["boxes"]["sweet_spot"]["verdict"] == "pass", "a declared speed-first pick passes box 6")
    # a qualifier qualifies a PICK, so prose alone cannot stand in for one (fleet BACKLOG 12-11): appending
    # "This repo publishes quality-first." to a card with no ladder took box 6 to pass with 0 ladder rows, because the
    # qualifier branch came before the ladder and prose-only branches.
    ok(sweet_spot("This repo publishes quality-first.")["verdict"] == "qualifier-unbacked",
       "a qualifier with no ladder and no rule is not a declaration")
    qual_only = model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                      prose + "\nThis repo publishes quality-first.\n")
    base["1bit-MONSTER/Qwen3.8-27B-QUALONLY"] = qual_only
    qo = check(hf, "1bit-MONSTER/Qwen3.8-27B-QUALONLY", "1bit-MONSTER")
    ok(qo["boxes"]["sweet_spot"]["verdict"] == "fail", "a prose qualifier on a card with no ladder still fails box 6: %s" % qo["boxes"]["sweet_spot"])
    ok(qo["boxes"]["sweet_spot"].get("refusal") == "sweet-spot-unmeasured", "and the refusal names the sweet spot, not the qualifier")
    ok(qo["ok"] is False, "so the repo is not ok on a bare qualifier")
    # the ladder also needs a cost column, not only `\bkld\b` (LADDER_METRIC + LADDER_COST)
    _ladder_bold_header = ("| **Qwen3.8-27B** | size | Mean KLD | Same top-1 |\n|---|---|---|---|\n"
                           "| Q8_0 | 1 | 3 | 9 |\n| **this file, Q4_0** | 4 | 6 | 9 |\n| Q4_0 W4A4 | 7 | 9 | 9 |\n"
                           "\nSweet spot: best KLD per GiB.\n")
    ok(sweet_spot(_ladder_bold_header, ["Q8_0.gguf", "M-Q4_0.gguf"])["verdict"] == "measured",
       "a bolded model-name header does not shadow the pick row")
    # a rung whose METRIC cell admits it is unmeasured is not a rung: two measured arms plus a third row whose KLD
    # says `unmeasured` was the audit's "no neighbours" case passing as a 3-rung ladder. The size cell is a number,
    # so the row test has to look at the KLD column -- `| Q4_0 W4A4 | 7 | unmeasured | 9 |` must not be a rung.
    for _adm in ("| Q4_0 W4A4 | 7 | unmeasured | 9 |", "| Q4_0 W4A4 | 7 | **unmeasured** | 9 |",
                 "| Q4_0 W4A4 | unmeasured | unmeasured | unmeasured |"):
        ok(sweet_spot(_ladder_bold_header.replace("| Q4_0 W4A4 | 7 | 9 | 9 |", _adm),
                      ["Q8_0.gguf", "M-Q4_0.gguf"])["verdict"] == "prose-only",
           "an unmeasured metric cell is not a rung (%s)" % _adm)
    # and the row below the pick only matters when it is the last rung: the pass path is what the skip has to stop
    ok(sweet_spot(_ladder_bold_header.replace("| Q4_0 W4A4 | 7 | 9 | 9 |\n",
                                              "| Q4_0 W4A4 | 7 | unmeasured | 9 |\n| IQ4_XS | 2 | 5 | 9 |\n"),
                  ["Q8_0.gguf", "M-Q4_0.gguf"])["verdict"] == "measured",
       "two measured neighbours still pass after an admission below them")
    _no_pick = _ladder_bold_header.replace("| **this file, Q4_0** | 4 | 6 | 9 |", "| Q4_0 | 4 | 6 | 9 |")
    ok(sweet_spot(_no_pick, ["Q8_0.gguf", "M-Q4_0.gguf"])["verdict"] == "ladder-no-both-sides",
       "first-match pick never invents a pick that is not marked")
    ok(sweet_spot("nothing here")["verdict"] == "unmeasured", "an empty README is unmeasured")
    ok(sweet_spot("KLD 0.02 for IQ4_XS, Q5_K_M and Q8_0")["verdict"] == "prose-only",
       "neighbours in prose are not a ladder")

    # licence: the Qwen Community License needs the notice, not just the file
    hf.models["Qwen/Qwen3.8-Flash-Next"] = {"id": "Qwen/Qwen3.8-Flash-Next",
                                            "cardData": card("other", "qwen-community-1.0"), "siblings": [{"rfilename": "README.md"}]}
    hf.models["1bit-MONSTER/Qwen3.8-Flash-Next-GGUF"] = model("other", ["Qwen/Qwen3.8-Flash-Next"], ["README.md", "LICENSE", "F.gguf"],
                                             readme=GGUF_README + "License: Qwen Community License 1.0.", name="qwen-community-1.0")
    qw = check(hf, "1bit-MONSTER/Qwen3.8-Flash-Next-GGUF", "1bit-MONSTER")
    ok(qw["boxes"]["licence"]["verdict"] == "pass", "qwen-community base + LICENSE + notice passes: %s" % qw["boxes"]["licence"])
    hf.models["1bit-MONSTER/Qwen3.8-Flash-Next-GGUF"]["__readme"] = GGUF_README
    qw2 = check(hf, "1bit-MONSTER/Qwen3.8-Flash-Next-GGUF", "1bit-MONSTER")
    ok(qw2["boxes"]["licence"]["verdict"] == "fail", "qwen-community without the named notice fails")

    # the token must never reach stdout or an exception message (the report is what a lane pastes into an issue)
    tok = "not-a-real-token-" + "0123456789abcdef"
    t = HF(token=tok)
    ok(t.token == tok, "the token is read into the client")
    ok(t._headers().get("Authorization") == "Bearer " + tok, "the token goes to HF as a bearer header")

    class TokHF(HF):
        def json(self, path):
            raise urllib.error.HTTPError(API + path, 401, "unauthorized", {}, None)

    tt = TokHF(token=tok)
    try:
        check(tt, "1bit-MONSTER/Qwen3.8-27B-Q4_K_M-MTP-GGUF", "1bit-MONSTER")
    except urllib.error.HTTPError as e:
        ok(tok not in str(e), "an HF error message does not carry the token")
    buf = io.StringIO()
    report([good], out=buf)
    ok(tok not in buf.getvalue(), "the printed report does not carry the token")

    # -- `--card-dir`: a local draft is what gets judged, so a fix is proven to flip its boxes before it uploads --
    # The draft is the only input that changes: the repo metadata, the file listing and the base chain still come
    # from HF, which is what makes `before -> after` an honest pair rather than a different repo being read.
    import shutil
    import tempfile
    td = tempfile.mkdtemp(prefix="hfcheck-draft-")
    try:
        dcd = os.path.join(td, "1bit-MONSTER", "Qwen3.8-27B-NOLIC")
        os.makedirs(dcd)
        with open(os.path.join(dcd, "README.md"), "w", encoding="utf-8") as f:
            f.write(GGUF_README + "\ngate:\n  loom: no-loom-yet: qwen4exp -- no Loom path for this block type -- #3491\n")
        # the draft's licence TEXT is read now (it was not until 2026-12-12), so the fixture has to be a real
        # licence text: a one-line "Apache License 2.0" is not one this gate names, and correctly reads cannot-tell
        with open(os.path.join(dcd, "LICENSE"), "w", encoding="utf-8") as f:
            f.write(apache_txt)
        live_nolic = check(hf, "1bit-MONSTER/Qwen3.8-27B-NOLIC", "1bit-MONSTER")
        drafted = check(hf, "1bit-MONSTER/Qwen3.8-27B-NOLIC", "1bit-MONSTER", card_dir=td)
        ok(live_nolic["boxes"]["licence"]["verdict"] == "fail" and drafted["boxes"]["licence"]["verdict"] == "pass",
           "--card-dir: a drafted LICENSE proves box 1 (live %s -> draft %s)" % (
               live_nolic["boxes"]["licence"]["verdict"], drafted["boxes"]["licence"]["verdict"]))
        ok(any(f.startswith("(draft)") for f in drafted["boxes"]["licence"]["files"] or []),
           "--card-dir: the licence evidence is marked as the draft's, not HF's")
        ok(live_nolic["boxes"]["loom"]["verdict"] == "fail" and drafted["boxes"]["loom"]["verdict"] == "waived",
           "--card-dir: a drafted hatch proves box 4 (live %s -> draft %s)" % (
               live_nolic["boxes"]["loom"]["verdict"], drafted["boxes"]["loom"]["verdict"]))
        ok((drafted.get("card") or "").endswith(os.path.join("Qwen3.8-27B-NOLIC", "README.md")),
           "--card-dir: the report names the draft it read (%s)" % drafted.get("card"))
        ok(live_nolic.get("card") is None, "--card-dir: without the flag the live README is read")
        # a draft in `<root>/<name>/` (no org level) is found too, which is how the drafts are laid out
        flat = tempfile.mkdtemp(prefix="hfcheck-flat-")
        try:
            os.makedirs(os.path.join(flat, "Qwen3.8-27B-NOLIC"))
            shutil.copy(os.path.join(dcd, "README.md"), os.path.join(flat, "Qwen3.8-27B-NOLIC", "README.md"))
            ok((check(hf, "1bit-MONSTER/Qwen3.8-27B-NOLIC", "1bit-MONSTER", card_dir=flat).get("card") or "")
               .endswith(os.path.join("Qwen3.8-27B-NOLIC", "README.md")),
               "--card-dir: a draft under <root>/<name>/ is found as well as <root>/<org>/<name>/")
            # a repo with no draft keeps the live card: the flag must not fail a repo it has nothing for
            ok(check(hf, "1bit-MONSTER/Qwen3.8-27B-NOLIC", "1bit-MONSTER", card_dir=flat).get("card") is not None,
               "--card-dir: an unmatched repo falls back to the live README")
            ok(check(hf, "1bit-MONSTER/Qwen3.8-27B-MISLIC", "1bit-MONSTER", card_dir=flat).get("card") is None,
               "--card-dir: a repo without a draft is still read from HF")
            # ...but a flag that resolves NOTHING is a misdirected flag, not a fallback: every box would be judged
            # against the live cards while the output still reads like a draft sweep (cost a 74-repo sweep on
            # 2026-12-10). Say so and refuse to report, rather than answer confidently about the wrong files.
            ok(unmatched_card_dir(flat, [check(hf, "1bit-MONSTER/Qwen3.8-27B-NOLIC", "1bit-MONSTER", card_dir=flat),
                                         check(hf, "1bit-MONSTER/Qwen3.8-27B-MISLIC", "1bit-MONSTER", card_dir=flat)])
               == "", "--card-dir: no warning while at least one repo matched a draft")
            leaf = os.path.join(flat, "Qwen3.8-27B-NOLIC")
            unmatched = unmatched_card_dir(
                leaf, [check(hf, "1bit-MONSTER/Qwen3.8-27B-MISLIC", "1bit-MONSTER", card_dir=leaf)])
            ok("matched no draft" in unmatched,
               "--card-dir: a directory holding no draft for any repo is reported, not silently judged from HF")
            ok("holding its README.md" in unmatched,
               "--card-dir: the refusal says a draft is the directory holding its README.md")
            ok(unmatched_card_dir(flat, []) == "", "--card-dir: no repos, no warning")
            onecard = os.path.join(flat, "onecard")
            os.makedirs(onecard)
            with open(os.path.join(onecard, "README.md"), "w", encoding="utf-8") as f:
                f.write("---\nlicense: apache-2.0\n---\n# one\n")
            notes = os.path.join(flat, "notesroot")
            os.makedirs(notes)
            with open(os.path.join(notes, "README.md"), "w", encoding="utf-8") as f:
                f.write("# Drafts\n\nWorking notes about the drafts; no card in here.\n")
            ok(draft_leaf(flat) == "" and "is one draft's directory" in draft_leaf(onecard),
               "--card-dir: a directory whose README is a card is refused before HF is asked")
            ok(draft_leaf(notes) == "" and "is one draft's directory" not in draft_leaf(notes),
               "--card-dir: a drafts root carrying its own index README is not mistaken for one draft")
            ok(missing_drafts(flat, [check(hf, "1bit-MONSTER/Qwen3.8-27B-NOLIC", "1bit-MONSTER", card_dir=flat),
                                          check(hf, "1bit-MONSTER/Qwen3.8-27B-MISLIC", "1bit-MONSTER",
                                                card_dir=flat)]) == ["1bit-MONSTER/Qwen3.8-27B-MISLIC"],
               "--card-dir: a repo read live beside a repo read from its draft is named, not silently accepted")
            ok(missing_drafts(flat, [check(hf, "1bit-MONSTER/Qwen3.8-27B-MISLIC", "1bit-MONSTER", card_dir=flat)])
               == [], "--card-dir: no blind-spot warning when no repo found a draft (that is the exit-3 case)")
            # the path on line 1 is as long as the caller's directory; every line after it must fit a terminal
            long = unmatched_card_dir(leaf, [{"repo": "1bit-MONSTER/A", "card": None}])
            tail = long.splitlines()[1:]
            ok(tail and max(len(x) for x in tail) <= 100,
               "--card-dir: the refusal's explanation stays inside a terminal line (%d chars)"
               % (max(len(x) for x in tail) if tail else 0))
        finally:
            shutil.rmtree(flat, ignore_errors=True)
    finally:
        shutil.rmtree(td, ignore_errors=True)

    # a `base_model` fix is a front-matter fix: HF reads cardData from the card's YAML, so the draft's `base_model:`
    # is what the chain has to be walked from -- otherwise the one batch-1 fix that is pure metadata could not be
    # proven before an upload (the live cardData has no base, so the live chain is empty and box 2 fails).
    base["1bit-MONSTER/Qwen3.8-27B-NOBASE"] = model("apache-2.0", None, ["README.md", "LICENSE", "M-Q4_K_M.gguf"])
    nb_live = check(hf, "1bit-MONSTER/Qwen3.8-27B-NOBASE", "1bit-MONSTER")
    fm = tempfile.mkdtemp(prefix="hfcheck-fm-")
    try:
        os.makedirs(os.path.join(fm, "Qwen3.8-27B-NOBASE"))
        with open(os.path.join(fm, "Qwen3.8-27B-NOBASE", "README.md"), "w", encoding="utf-8") as f:
            f.write("---\nlicense: apache-2.0\nbase_model: Qwen/Qwen3.8-27B\ntags:\n  - gguf\n---\n" + GGUF_README)
        nb_draft = check(hf, "1bit-MONSTER/Qwen3.8-27B-NOBASE", "1bit-MONSTER", card_dir=fm)
        ok(nb_live["boxes"]["base_model"]["verdict"] == "fail" and nb_draft["boxes"]["base_model"]["verdict"] == "pass",
           "--card-dir: a drafted `base_model:` proves box 2 (live %s -> draft %s)" % (
               nb_live["boxes"]["base_model"]["verdict"], nb_draft["boxes"]["base_model"]["verdict"]))
        ok(nb_draft["boxes"]["base_model"].get("source") == "Qwen/Qwen3.8-27B",
           "--card-dir: the drafted chain terminates at the drafted source")
        ok(nb_draft.get("draft_metadata") == ["base_model", "license", "tags"],
           "--card-dir: the overlay names the metadata it took from the draft (%s)" % nb_draft.get("draft_metadata"))
        ok(front_matter("---\nbase_model:\n  - Qwen/A\n  - Qwen/B\n---\n# x") == {"base_model": ["Qwen/A", "Qwen/B"]},
           "front_matter reads a block list")
        ok(front_matter("---\nbase_model: [Qwen/A, 'Qwen/B']\n---\nx") == {"base_model": ["Qwen/A", "Qwen/B"]},
           "front_matter reads an inline list")
        ok(front_matter("# no front matter\nbase_model: Qwen/A") == {}, "front_matter is only front matter")
    finally:
        shutil.rmtree(fm, ignore_errors=True)

    # An unreadable repo must not downgrade a real fail to cannot-tell (pi-npusweep's find on #4272): the default path
    # returned 2 before ever asking exit_code, so a sweep with one licence failure and one 404 read as "cannot tell".
    mixed = [{"repo": "a/b", "status": "fail"}, fetch_failed("c/d", "HF answered HTTP 404")]
    ok(exit_code(mixed) == 1, "fail + unreadable repo exits 1 (fail), the graded answer: %r" % exit_code(mixed))
    ok(exit_code([fetch_failed("c/d", "HF answered HTTP 404")]) == 2,
       "every bad row unreachable is still cannot-tell (2)")

    # --card-dir plus an unreadable repo: the draft may be behind the row that was never read, so the exit-3 verdict
    # ("matched no draft for ANY repo") is not known there; a readable sweep that resolved no draft keeps it.
    ok(unmatched_card_dir("root", [fetch_failed("c/d", "HF answered HTTP 404")]) == "",
       "--card-dir with only an unreadable repo is cannot-tell, not the card-dir exit 3")
    ok(unmatched_card_dir("root", [{"repo": "a/b", "status": "pass", "boxes": {}}]) != "",
       "...and a readable sweep that resolved no draft still gets the exit-3 message")

    # The row keeps the exception's own text, truncated: "cannot reach HF (ValueError)" diagnoses nothing.
    class _Raises:
        def json(self, *a, **k):
            raise ValueError("could not parse " + "x" * 200)

        def text(self, *a, **k):
            raise ValueError("could not parse " + "x" * 200)

    rows = check_all(_Raises(), ["a/b"], None)
    ok(len(rows) == 1 and rows[0]["status"] == "cannot-tell" and "could not parse" in rows[0]["unreachable"],
       "an exception's message reaches the row: %r" % (rows[0].get("unreachable") if rows else None))
    ok(bool(rows) and len(rows[0]["unreachable"]) < 140,
       "and is truncated, not a wall: %d chars" % (len(rows[0]["unreachable"]) if rows else -1))

    # The default path end-to-end, because the arms above call exit_code() directly: the defect a reviewer found in
    # this PR lived in main()'s early `return 2`, which no exit_code() arm can see. One real fail plus one unreadable
    # repo must exit 1 -- fail outranks cannot-tell -- on the path a lane actually runs.
    mixed = [{"repo": "a/b", "status": "fail", "boxes": {n: {"verdict": "fail", "why": "x"} for n in BOX_NAMES}},
             {"repo": "c/d", "status": "cannot-tell", "unreachable": "HTTP 404",
              "boxes": {n: {"verdict": "cannot-tell", "why": "HTTP 404"} for n in BOX_NAMES}}]
    real = {name: globals()[name] for name in ("HF", "check_all")}

    class _HF:
        token = "stub"

    globals()["HF"] = _HF
    globals()["check_all"] = lambda hf, repos, org, card_dir=None: [dict(r) for r in mixed]
    argv, out, err = sys.argv, io.StringIO(), io.StringIO()
    sys.argv = ["hf_release_check.py", "a/b", "c/d"]
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = main()
    finally:
        globals().update(real)
        sys.argv = argv
    ok(rc == 1, "main(): fail + unreadable repo exits 1 on the default path (got %r)" % rc)
    ok("could not be read for 1 of 2 repo(s)" in err.getvalue(),
       "and the run says which repo was unreadable: %r" % err.getvalue()[:120])

    # The other path has its own tail (`--json` prints and falls through), and that is where the reviewer's early
    # `return 2` sat: an arm on the default path alone would pin half the inversion.
    hf_stub, check_stub = globals()["HF"], globals()["check_all"]
    globals()["HF"] = _HF
    globals()["check_all"] = lambda hf, repos, org, card_dir=None: [dict(r) for r in mixed]
    sys.argv = ["hf_release_check.py", "--json", "a/b", "c/d"]
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc_json = main()
    finally:
        globals()["HF"], globals()["check_all"] = hf_stub, check_stub
        sys.argv = argv
    ok(rc_json == 1, "main(): the same sweep exits 1 under --json (got %r)" % rc_json)

    # BACKLOG 12-14 (pi-gufo): `.gitignore:19` is `*.log`, so a `run` pointer can exist on the author's disk and
    # never reach the commit (`git add -A` skips it). `run_resolves` must treat a git-IGNORED path as openable by
    # nobody, whatever the extension. Hermetic: a temp git repo with `*.log` ignored; the real tree untouched.
    with tempfile.TemporaryDirectory() as _t:
        subprocess.run(["git", "-C", _t, "init", "-q"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(os.path.join(_t, ".gitignore"), "w") as _f:
            _f.write("*.log\n")
        for _name in ("run.md", "quant-Q8_0.log"):
            with open(os.path.join(_t, _name), "w") as _f:
                _f.write("x\n")
        ok(run_resolves({"run": "run.md"}, root=_t) is True,
           "run_resolves: a tracked evidence file resolves")
        ok(run_resolves({"run": "quant-Q8_0.log"}, root=_t) is False,
           "run_resolves: a git-IGNORED *.log is no evidence, even when it exists on disk")
        ok(run_resolves({"run": "not-there.md"}, root=_t) is False,
           "run_resolves: a missing evidence file still does not resolve")
        ok(run_resolves({"run": "https://example.invalid/run.log"}, root=_t) is True,
           "run_resolves: an http(s) pointer is still taken at its word")
        with tempfile.TemporaryDirectory() as _ng:      # no git work tree: cannot tell, exists() decides
            with open(os.path.join(_ng, "run.md"), "w") as _f:
                _f.write("x\n")
            ok(run_resolves({"run": "run.md"}, root=_ng) is True,
               "run_resolves: a root that is not a git work tree falls back to exists()")
        # BACKLOG line 416: the registry FILE is checked too, not only the row a gate lookup happens to reach.
        _reg = os.path.join(_t, "quality-runs.json")
        with open(_reg, "w") as _f:
            json.dump({"_doc": {"run": "ignored: a comment"}, "A/tracked": {"top1": 97.0, "run": "run.md"},
                       "B/ghost": {"top1": 97.0, "run": "quant-Q8_0.log"},
                       "C/missing": {"top1": 97.0, "run": "gone.md"},
                       "D/url": {"top1": 97.0, "run": "https://example.invalid/run.log"}}, _f)
        _probs = quality_run_problems(_reg, root=_t)
        ok(len(_probs) == 2 and any("B/ghost" in p for p in _probs) and any("C/missing" in p for p in _probs),
           "quality_run_problems: an ignored or missing run pointer fails; tracked and URL rows do not")
        with open(_reg, "w") as _f:
            json.dump({"A/tracked": {"top1": 97.0, "run": "run.md"}}, _f)
        ok(quality_run_problems(_reg, root=_t) == [],
           "quality_run_problems: a registry whose runs resolve is clean")
        ok(quality_run_problems(os.path.join(_t, "no-such-registry.json"), root=_t) != [],
           "quality_run_problems: an unreadable registry fails, never passes")

    # -- licence: the owner's waiver for an upstream that ships no licence text (owner ruling 2026-12-15, engine#3723)
    # "declare license and publish": the card declares the upstream's licence and names the upstream repo@revision
    # that ships no licence file; the box reads `waived`, never `pass`, and only when that is checkably true.
    UP_REV = "0d32489ecb9db6d2a4fc93bd27ef01519f95474d"
    MIT_TEXT = "MIT License\n\nCopyright (c) 2025 Z\n\nPermission is hereby granted, free of charge, to any person " + "x " * 120

    def lw_readme(line):
        return GGUF_README + "\n## License\n\n" + line + "\n"

    def lw_up(sibs):
        return {"id": "zai-org/GLM-4.7-Flash", "cardData": card("mit"), "siblings": sibs}

    def lw(line, up_sibs, lic="mit", name=None):
        return FakeHF({"1bit-MONSTER/GLM-4.7-Flash-GGUF": model(lic, ["zai-org/GLM-4.7-Flash"], ["README.md", "M-Q4_K_M.gguf"],
                                                               readme=lw_readme(line), name=name),
                       "zai-org/GLM-4.7-Flash": lw_up(up_sibs)})

    HATCH = ("licence-file-waived: zai-org/GLM-4.7-Flash@%s -- upstream ships no licence file; we declare the "
             "licence its card states and invent no text" % UP_REV)
    w = check(lw(HATCH, [{"rfilename": "README.md", "size": 10}]), "1bit-MONSTER/GLM-4.7-Flash-GGUF", "1bit-MONSTER")
    ok(w["boxes"]["licence"]["verdict"] == "waived" and w["boxes"]["licence"].get("waiver", {}).get("upstream")
       == "zai-org/GLM-4.7-Flash", "licence-file-waived over an upstream with no licence file is waived: %s"
       % w["boxes"]["licence"])
    w0 = check(lw("no hatch here", [{"rfilename": "README.md", "size": 10}]), "1bit-MONSTER/GLM-4.7-Flash-GGUF",
               "1bit-MONSTER")
    ok(w0["boxes"]["licence"]["verdict"] == "fail", "without the hatch a missing licence file still fails: %s"
       % w0["boxes"]["licence"])
    wz = check(lw(HATCH, [{"rfilename": "README.md", "size": 10}, {"rfilename": "LICENSE", "size": 0}]),
               "1bit-MONSTER/GLM-4.7-Flash-GGUF", "1bit-MONSTER")
    ok(wz["boxes"]["licence"]["verdict"] == "waived",
       "an upstream whose LICENSE is an EMPTY file ships no text (Nemotron), so the hatch waives: %s"
       % wz["boxes"]["licence"])
    wf = check(lw(HATCH, [{"rfilename": "README.md", "size": 10}, {"rfilename": "LICENSE", "size": 1070}]),
               "1bit-MONSTER/GLM-4.7-Flash-GGUF", "1bit-MONSTER")
    ok(wf["boxes"]["licence"]["verdict"] == "fail" and "LICENSE" in wf["boxes"]["licence"]["why"],
       "the hatch cannot waive a text upstream DOES ship (copy it instead): %s" % wf["boxes"]["licence"])
    wo = check(lw(HATCH.replace("zai-org/GLM-4.7-Flash", "someone/Else"), [{"rfilename": "README.md", "size": 10}]),
               "1bit-MONSTER/GLM-4.7-Flash-GGUF", "1bit-MONSTER")
    ok(wo["boxes"]["licence"]["verdict"] == "fail" and "chain" in wo["boxes"]["licence"]["why"],
       "the hatch must name a repo in the base chain (or the mirror source): %s" % wo["boxes"]["licence"])
    ws = check(lw(HATCH.replace(UP_REV, UP_REV[:8]), [{"rfilename": "README.md", "size": 10}]),
               "1bit-MONSTER/GLM-4.7-Flash-GGUF", "1bit-MONSTER")
    ok(ws["boxes"]["licence"]["verdict"] == "fail" and "40-hex" in ws["boxes"]["licence"]["why"],
       "a short revision is a malformed hatch and fails: %s" % ws["boxes"]["licence"])
    wa = check(lw(HATCH, [{"rfilename": "README.md", "size": 10}], lic="apache-2.0"), "1bit-MONSTER/GLM-4.7-Flash-GGUF",
               "1bit-MONSTER")
    ok(wa["boxes"]["licence"]["verdict"] == "fail",
       "the hatch never excuses a declared licence that differs from the chain's: %s" % wa["boxes"]["licence"])
    wt = check(FakeHF({"1bit-MONSTER/GLM-4.7-Flash-GGUF": model("mit", ["zai-org/GLM-4.7-Flash"],
                                                                ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                                                readme=lw_readme(HATCH), files={"LICENSE": MIT_TEXT}),
                       "zai-org/GLM-4.7-Flash": lw_up([{"rfilename": "README.md", "size": 10}])}),
               "1bit-MONSTER/GLM-4.7-Flash-GGUF", "1bit-MONSTER")
    ok(wt["boxes"]["licence"]["verdict"] == "pass",
       "a repo that ships the real text passes on the text; the hatch is not needed: %s" % wt["boxes"]["licence"])

    # -- two custom families the org's cards already declare, registered so their real texts are judged ----------
    DS_TEXT = "DEEPSEEK LICENSE AGREEMENT\n\nVersion 1.0, 23 October 2023\n\nCopyright (c) 2023 DeepSeek\n" + "y " * 150
    TQ_TEXT = "Tongyi Qianwen LICENSE AGREEMENT\n\nTongyi Qianwen Release Date: August 3, 2023\n" + "z " * 150

    def cf(lic_name, text):
        return FakeHF({"1bit-MONSTER/X-GGUF": model("other", ["up/X"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                                    name=lic_name, files={"LICENSE": text}),
                       "up/X": {"id": "up/X", "cardData": card("other", lic_name), "siblings": [{"rfilename": "README.md"}]}})
    ds = check(cf("deepseek-license", DS_TEXT), "1bit-MONSTER/X-GGUF", "1bit-MONSTER")
    ok(ds["boxes"]["licence"]["verdict"] == "pass",
       "`license_name: deepseek-license` (DeepSeek-Coder-V2's own key) is the deepseek family: %s" % ds["boxes"]["licence"])
    tq = check(cf("tongyi-qianwen", TQ_TEXT), "1bit-MONSTER/X-GGUF", "1bit-MONSTER")
    ok(tq["boxes"]["licence"]["verdict"] == "pass",
       "`license_name: tongyi-qianwen` with the Tongyi Qianwen agreement passes: %s" % tq["boxes"]["licence"])
    tqm = check(cf("tongyi-qianwen", MIT_TEXT), "1bit-MONSTER/X-GGUF", "1bit-MONSTER")
    ok(tqm["boxes"]["licence"]["verdict"] == "fail",
       "`tongyi-qianwen` over an MIT text is a known mismatch: %s" % tqm["boxes"]["licence"])
    ok(fingerprint(DS_TEXT) == "deepseek", "the deepseek-license alias does not change what the text fingerprints as")

    # -- `gate-waived`: a recorded decision waives named boxes (orchestrator decision under the owner's 12-15
    # delegation, engine#3723). The box reads `waived` with the verdict it replaced; it never reads `pass`.
    HELD_README = "# M\nBase: Qwen/Qwen3.8-27B.\n\n| metric | value |\n|---|---|\n| Same top-1 | 90.5 % |\n"
    WV = ("gate-waived: measured, sweet_spot -- the pick is under the 95 % bar and the larger rung was measured "
          "and also misses, so the below-bar warning stays on the card -- #3723")

    def gw(readme, missing=()):
        return FakeHF({"1bit-MONSTER/W-GGUF": model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                                    readme=readme, files={"LICENSE": "Apache License\nVersion 2.0\n" + "a " * 150}),
                       "Qwen/Qwen3.8-27B": base["Qwen/Qwen3.8-27B"]}, missing_issues=missing)
    g0 = check(gw(HELD_README), "1bit-MONSTER/W-GGUF", "1bit-MONSTER")
    ok(g0["boxes"]["measured"]["verdict"] == "fail", "precondition: the held card fails measured: %s" % g0["boxes"]["measured"])
    g1 = check(gw(HELD_README + "\n" + WV + "\n"), "1bit-MONSTER/W-GGUF", "1bit-MONSTER")
    ok(g1["boxes"]["measured"]["verdict"] == "waived" and g1["boxes"]["measured"].get("waived_from") == "fail"
       and g1["boxes"]["sweet_spot"]["verdict"] == "waived",
       "gate-waived turns the named failing boxes into `waived`, keeping what they were: %s / %s"
       % (g1["boxes"]["measured"], g1["boxes"]["sweet_spot"]))
    ok(g1["boxes"]["gguf"]["verdict"] == g0["boxes"]["gguf"]["verdict"],
       "a box the line does not name is untouched: %s" % g1["boxes"]["gguf"])
    g2 = check(gw(HELD_README + "\n" + WV.replace(" -- #3723", "") + "\n"), "1bit-MONSTER/W-GGUF", "1bit-MONSTER")
    ok(g2["boxes"]["measured"]["verdict"] == "fail" and any("gate-waived" in n for n in g2["notes"]),
       "a waiver with no decision issue waives nothing and says why: %s" % g2["notes"])
    g3 = check(gw(HELD_README + "\ngate-waived: measured -- later -- #3723\n"), "1bit-MONSTER/W-GGUF", "1bit-MONSTER")
    ok(g3["boxes"]["measured"]["verdict"] == "fail", "a waiver with no real reason waives nothing")
    g4 = check(gw(HELD_README + "\n" + WV.replace("measured, sweet_spot", "format") + "\n"), "1bit-MONSTER/W-GGUF",
               "1bit-MONSTER")
    ok(any("format" in n for n in g4["notes"]) and g4["boxes"]["format"]["verdict"] == g0["boxes"]["format"]["verdict"],
       "format (and base_model, loom) cannot be waived by this line: %s" % g4["notes"])
    g5 = check(gw(HELD_README + "\n" + WV + "\n", missing=(3723,)), "1bit-MONSTER/W-GGUF", "1bit-MONSTER")
    ok(g5["boxes"]["measured"]["verdict"] == "fail", "a waiver citing an issue that does not exist waives nothing")
    g6 = check(gw(GGUF_README + "\n" + WV + "\n"), "1bit-MONSTER/W-GGUF", "1bit-MONSTER")
    ok(g6["boxes"]["measured"]["verdict"] == "pass", "a box that passes stays `pass`; the waiver is not needed")
    ok(g0["status"] != "waived", "precondition: no waiver, no `waived` status: %s" % g0["status"])
    gall = check(gw(HELD_README + "\ngate-waived: measured, sweet_spot, gguf -- the pick is under the 95 % bar and "
                    "every larger rung was measured and also misses it -- #3723\n"
                    "\nno-loom-yet: qwen3 -- no Loom path exists for this architecture at our pin yet -- #3741\n"),
                 "1bit-MONSTER/W-GGUF", "1bit-MONSTER")
    if gall["ok"]:
        ok(gall["status"] == "waived", "a repo cleared only by a recorded decision reports status `waived`, never `pass`: %s"
           % gall["status"])
        buf = io.StringIO()
        rc_w = report([gall], out=buf)
        ok("WAIVED" in buf.getvalue() and "1 waived" in buf.getvalue() and rc_w == 0,
           "the report prints a waived row, counts it apart from pass, and exits 0: %r" % buf.getvalue()[-160:])
    else:
        ok(False, "fixture: the fully waived repo should clear its boxes: %s"
           % {k: v["verdict"] for k, v in gall["boxes"].items()})
    # licence: a waiver may settle a cannot-tell, never a positive mismatch
    MISLIC = check(gw(HELD_README + "\ngate-waived: licence -- the base licence cannot be told from our cited text "
                                    "and the decision accepts it -- #3723\n"), "1bit-MONSTER/W-GGUF", "1bit-MONSTER")
    ok(MISLIC["boxes"]["licence"]["verdict"] == "pass", "precondition: that repo's licence already passes")
    lf = FakeHF({"1bit-MONSTER/L-GGUF": model("mit", ["Qwen/Backed"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"],
                                              readme=GGUF_README + "\ngate-waived: licence -- we declare mit over an "
                                              "apache chain and the decision accepts it -- #3723\n",
                                              files={"LICENSE": MIT_TEXT}),
                 "Qwen/Backed": {"id": "Qwen/Backed", "cardData": card("apache-2.0"),
                                 "siblings": [{"rfilename": "README.md"}, {"rfilename": "LICENSE"}]}})
    lfr = check(lf, "1bit-MONSTER/L-GGUF", "1bit-MONSTER")
    ok(lfr["boxes"]["licence"]["verdict"] == "fail", "a waiver never excuses a positive licence mismatch: %s"
       % lfr["boxes"]["licence"])

    # -- a Loom card's pick is the GGUF its lock pins, not a file it hosts (engine#3723, O8) -----------------------
    # A loom-card/3 repo hosts model.json + model.json.lock and fetches the GGUF from its own repo; the gguf box
    # already accepts that pin as the bytes. The sweet-spot box looked only at hosted files, so every Loom card's
    # ladder read pick-not-published (measured 2026-12-16 on Qwen3.8-27B-GGUF-loom).
    def loom_lock(fname, rev="4af51b3542f775b0a8e4b310bfb3f17e01c306c9"):
        req = {"repository": "unsloth/Qwen3.8-27B-GGUF"}
        if rev:
            req["revision"] = rev
        return json.dumps({"files": [{"origin": "@ckpt/" + fname, "sha256": "2a" * 32}],
                           "origins": {"ckpt": {"requested": req}}})

    def loom_card(lock):
        return FakeHF({"1bit-MONSTER/Q-GGUF-loom": model("apache-2.0", ["Qwen/Qwen3.8-27B"],
                                                         ["README.md", "LICENSE", "model.json", "model.json.lock"],
                                                         readme=GGUF_README,
                                                         files={"model.json.lock": lock,
                                                                "LICENSE": "Apache License\nVersion 2.0\n" + "a " * 150}),
                       "Qwen/Qwen3.8-27B": base["Qwen/Qwen3.8-27B"]})
    lp = check(loom_card(loom_lock("M-Q4_K_M.gguf")), "1bit-MONSTER/Q-GGUF-loom", "1bit-MONSTER")
    ok(lp["boxes"]["sweet_spot"]["verdict"] == "pass",
       "a Loom card whose ladder pick is the GGUF its lock pins passes sweet_spot: %s" % lp["boxes"]["sweet_spot"])
    lo = check(loom_card(loom_lock("M-Q8_0.gguf")), "1bit-MONSTER/Q-GGUF-loom", "1bit-MONSTER")
    ok(lo["boxes"]["sweet_spot"]["verdict"] == "fail",
       "a lock pinning a different quant than the ladder's pick still fails: %s" % lo["boxes"]["sweet_spot"])
    lr = check(loom_card(loom_lock("M-Q4_K_M.gguf", rev=None)), "1bit-MONSTER/Q-GGUF-loom", "1bit-MONSTER")
    ok(lr["boxes"]["sweet_spot"]["verdict"] == "fail",
       "a pin without a revision is not the card's bytes, so it does not count as published: %s"
       % lr["boxes"]["sweet_spot"])

    # -- --card-dir reads a STAGED model.json.lock beside the draft README (engine#3723, O8, 2026-12-17) ---------
    # A staged re-quant card whose new quant is not live yet: the live lock pins the previous quant, so box 6 read
    # `pick-not-published` until README and lock were both uploaded (O8 qwen2.5-vl-3b Q8_0: live lock pinned Q4_K_M).
    DRAFT_Q8_README = GGUF_README.replace("| **Q4_K_M+MTP** | **15.7** | **0.020** | **18.9** |",
                                          "| **Q8_0** | **15.7** | **0.020** | **18.9** |")
    ok(DRAFT_Q8_README != GGUF_README, "precondition: the draft ladder's bold pick is Q8_0, not live's Q4_K_M")
    dlroot = tempfile.mkdtemp(prefix="hfcheck-draft-lock-")
    try:
        ddraft = os.path.join(dlroot, "Q-GGUF-loom")
        os.makedirs(ddraft)
        dREADME = os.path.join(ddraft, "README.md")
        dLOCK = os.path.join(ddraft, "model.json.lock")
        live_q4 = loom_card(loom_lock("M-Q4_K_M.gguf"))
        with open(dREADME, "w", encoding="utf-8") as f:
            f.write(DRAFT_Q8_README)
        # precondition: no staged lock -> the live lock (Q4_K_M) is still read, so the Q8_0 pick is not published
        nolock = check(live_q4, "1bit-MONSTER/Q-GGUF-loom", "1bit-MONSTER", card_dir=dlroot)
        ok(nolock["boxes"]["sweet_spot"]["verdict"] == "fail"
           and (nolock["boxes"]["sweet_spot"].get("ladders") or [{}])[0].get("published") is False,
           "--card-dir without a staged lock keeps the live lock, so the new quant reads pick-not-published: %s"
           % nolock["boxes"]["sweet_spot"])
        # a draft README whose pick the live lock pins still passes with no staged lock
        with open(dREADME, "w", encoding="utf-8") as f:
            f.write(GGUF_README)
        fallback = check(live_q4, "1bit-MONSTER/Q-GGUF-loom", "1bit-MONSTER", card_dir=dlroot)
        ok(fallback["boxes"]["sweet_spot"]["verdict"] == "pass"
           and fallback["boxes"]["gguf"].get("lock") == "live",
           "--card-dir with no staged lock falls back to the live lock: %s / %s"
           % (fallback["boxes"]["gguf"].get("lock"), fallback["boxes"]["sweet_spot"]["verdict"]))
        # stage the lock that will ship: the Q8_0 pin now backs both box 3 and the Q8_0 pick in box 6
        with open(dREADME, "w", encoding="utf-8") as f:
            f.write(DRAFT_Q8_README)
        with open(dLOCK, "w", encoding="utf-8") as f:
            f.write(loom_lock("M-Q8_0.gguf"))
        staged = check(live_q4, "1bit-MONSTER/Q-GGUF-loom", "1bit-MONSTER", card_dir=dlroot)
        ok(staged["boxes"]["sweet_spot"]["verdict"] == "pass",
           "--card-dir reads the staged lock, so the staged Q8_0 pick passes box 6 before upload: %s"
           % staged["boxes"]["sweet_spot"])
        ok(staged["boxes"]["gguf"]["verdict"] == "pass" and staged["boxes"]["gguf"].get("lock") == "draft"
           and any(p.get("origin") == "@ckpt/M-Q8_0.gguf" for p in staged["boxes"]["gguf"].get("pinned") or []),
           "--card-dir box 3 reads the staged lock's pins, not the live ones, and says the lock is the draft's: %s"
           % staged["boxes"]["gguf"])
        ok(check(live_q4, "1bit-MONSTER/Q-GGUF-loom", "1bit-MONSTER")["boxes"]["sweet_spot"]["verdict"] == "pass",
           "without --card-dir the live README and live lock are still what is judged")
        # a malformed staged lock is the draft's problem, not hidden by a fall-back to the live lock
        with open(dLOCK, "w", encoding="utf-8") as f:
            f.write("{not json")
        badlock = check(live_q4, "1bit-MONSTER/Q-GGUF-loom", "1bit-MONSTER", card_dir=dlroot)
        ok(badlock["boxes"]["gguf"]["verdict"] == "fail" and badlock["boxes"]["sweet_spot"]["verdict"] == "fail",
           "a staged lock that does not parse is not replaced by the live lock: %s / %s"
           % (badlock["boxes"]["gguf"].get("verdict"), badlock["boxes"]["sweet_spot"].get("verdict")))
        ok(any("draft" in n and "unreadable" in n for n in badlock.get("notes") or []),
           "the note names the staged lock as unreadable: %s" % badlock.get("notes"))
    finally:
        shutil.rmtree(dlroot, ignore_errors=True)

    for f in fails:
        print("FAIL:", f)
    print("hf_release_check self-test: %d checks, %d failed" % (len(arms), len(fails)))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repos", nargs="*", help="HF repo ids, e.g. 1bit-MONSTER/Qwen3.8-27B-UD-Q4_K_XL-MTP")
    ap.add_argument("--check", action="store_true", help="run the gate (the default when repos are given)")
    ap.add_argument("--org", default="1bit-MONSTER",
                    help="our org; a card is looked for here (default 1bit-MONSTER). It does NOT enumerate:"
                         " name the repo ids yourself, e.g. from the HF models API")
    ap.add_argument("--json", action="store_true", help="machine-readable report")
    ap.add_argument("--verbose", action="store_true", help="print every box, not just the failures")
    ap.add_argument("--card-dir", help="root of local card drafts: <root>/<repo>/README.md is checked instead of the "
                                        "live README, and a model.json.lock staged beside it is read from the "
                                        "draft (metadata and the file listing still come from HF). Point it at "
                                        "the root, not one draft's directory: a flag that matches no draft at all is "
                                        "refused (exit 3) rather than judged against the live cards")
    ap.add_argument("--check-registry", action="store_true",
                    help="no network: fail when any registry/quality-runs.json row's `run` is missing or git-ignored")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.check_registry:
        problems = quality_run_problems()
        for p in problems:
            print("hf_release_check --check-registry: " + p, file=sys.stderr)
        if problems:
            return 1
        print("hf_release_check --check-registry: %d run(s) resolve" % len(quality_runs()))
        return 0
    if not a.repos:
        ap.error("name at least one repo id (or --self-test); --org names our org for card lookup, it does "
                 "not enumerate one")
    hf = HF()
    if not hf.token:
        print("hf_release_check: no HF_TOKEN/HUGGING_FACE_HUB_TOKEN and no `hf auth login` token; reads would be "
              "anonymous and rate-limited, so this is cannot-tell rather than a pass", file=sys.stderr)
        return 2
    leaf = draft_leaf(a.card_dir)
    if leaf:
        print("hf_release_check: " + leaf, file=sys.stderr)
        return 3
    results = check_all(hf, a.repos, a.org, a.card_dir)
    unreachable = [r for r in results if r.get("unreachable")]
    if unreachable:
        print("hf_release_check: HF could not be read for %d of %d repo(s) -- those rows are cannot-tell, not a pass: %s"
              % (len(unreachable), len(results),
                 ", ".join("%s (%s)" % (r["repo"], r["unreachable"]) for r in unreachable)), file=sys.stderr)
    unmatched = unmatched_card_dir(a.card_dir, results)
    if unmatched:
        print("hf_release_check: " + unmatched, file=sys.stderr)
        return 3
    blind = missing_drafts(a.card_dir, results)
    if blind:
        # a warning, and no exit-code change: falling back is deliberate for a repo with no draft, but a repo read live
        # beside repos read from drafts is a blind spot in the pair the caller is trying to produce
        print("hf_release_check: --card-dir %s has no draft for %d of %d repo(s), read from HF: %s"
              % (a.card_dir, len(blind), len(results), ", ".join(blind)), file=sys.stderr)
    if a.json:
        print(json.dumps({"repos": results}, indent=1, ensure_ascii=False))
    else:
        rc = report(results)
        if a.verbose:
            for r in results:
                print("\n" + r["repo"])
                print(json.dumps({k: v for k, v in r["boxes"].items()}, indent=1, ensure_ascii=False))
        return rc                      # exit_code already answers for an unreachable row (cannot-tell -> 2)
    # No early `return 2` for an unreadable repo: exit_code is graded (1 when any row is a REAL fail, 2 only when every
    # bad row is cannot-tell), so an early return reported "cannot tell" for a sweep that also found a licence or gguf
    # failure -- the inversion of what this row exists for (pi-npusweep's find on #4272).
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())