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
"""day0_watch.py -- hourly Hugging Face release watch + automatic day-0 triage (docs/day0-support.md).

The daily census (tools/census_watch.py) asks "is every class the registry maps still mapped". This
asks the day-0 question instead: "something significant was published in the last hours -- will our
engine run it, is it a known family under a new class name, or is it a new architecture nobody has
ported". The answer decides who works on it, so it is produced without a human in the loop:

  runs-as-is  the class (or the nested text class of a VLM/MoE wrapper) is mapped in
              registry/architectures.json against a backend we ship -- the pin loads it.
  alias       the class is not mapped, but an architecture of the SAME family and version is
              (Qwen4MoeForConditionalGeneration -> qwen4exp). One converter entry closes it, which
              is what makes day-0 support a one-file change.
  new-arch    nothing in our registry is that family: a real port, not an alias.

Tables, all read not written: registry/architectures.json (generated from the pinned fork -- it is
both the converter and the runtime table, so no network fetch of llama.cpp is needed), its
"gguf_architectures.hrx" list (what the HRX backend serves), registry/checked.json (an arch that ran
serve_e2e here, i.e. proven rather than mapped), and the loom-fun HF org (a card for the family --
a Loom route exists). A family with no Loom card and no checked arch is reported as such: "not
measured" is a fact worth writing down, not a hole to hide.

Significance -- the clock only matters for models people will ask for, and a brand-new repo has 0
downloads, so the gate is the org, not the metric: every repo from a watched weight org or quant shop
is significant UNLESS it is a derivative re-uploader name (gguf/awq/gptq/fp8/abliterated/...) of a
weight org, where the T0 model is the base repo that already fired. downloads/likes are reported as
context for the priority of the issue, never used as the gate.

    tools/day0_watch.py                       # last 24 h, human rows
    tools/day0_watch.py --json                # machine rows for the workflow
    tools/day0_watch.py --since-days 7 --json # what the hourly window would have caught this week
    tools/day0_watch.py --self-test           # offline replay of tests/fixtures/day0/ (7 days)

Exit: 0 nothing significant, 1 at least one model needs triage, 2 the watch did not run (a listing
failed) -- the census-watch contract, so a network hiccup is never reported as "no new models".
"""
from __future__ import annotations

import argparse
import base64
import datetime
import json
import os
import re
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REG = os.path.join(ROOT, "registry")
FIXTURES = os.path.join(ROOT, "tests", "fixtures", "day0", "replay-7d.json")
UA = "1bit-engine-day0-watch"

# The orgs that ship models people want, plus the quant shops whose GGUF is what we actually load
# and the engines that ship their own ports. Order is the brief's, and is only cosmetic.
WEIGHT_ORGS = (
    "Qwen", "google", "meta-llama", "mistralai", "deepseek-ai", "thinkingmachines", "nvidia",
    "ibm-granite", "LiquidAI", "Zyphra", "openai", "microsoft", "moonshotai", "zai-org",
    "MiniMaxAI", "tencent", "baidu", "stepfun-ai", "inclusionAI", "allenai",
)
SHOP_ORGS = ("unsloth", "ggml-org", "bartowski", "loom-fun", "strata-engine", "gufo-org")
ORGS = WEIGHT_ORGS + SHOP_ORGS

# A repo whose name says it is a re-upload of someone else's weights is not a T0 event when it comes
# from a weight org: the base repo already fired (or will), and the quant is an S4 artefact.
DERIVATIVE = re.compile(
    r"(gguf|awq|gptq|int4|int8|fp8|fp4|bnb|nf4|4bit|8bit|abliterat|heretic|uncensored|"
    r"distill|tinytool|dspark|mtp|speculat|quantiz|-loom)", re.I)

# Day-0 support is about generative models. A reranker, an embedder, an ASR model or a VLA from a
# watched org is not a day-0 port, and letting them in buries the row that matters. A tag we have
# never seen is NOT denied -- an unknown pipeline is a fact we want to see, not one to filter.
NOT_GENERATIVE = {
    "text-classification", "token-classification", "feature-extraction", "sentence-similarity",
    "automatic-speech-recognition", "audio-classification", "text-to-speech", "text-to-audio",
    "text-to-image", "image-to-image", "image-segmentation", "object-detection",
    "mask-generation", "keypoint-detection", "video-classification", "depth-estimation",
    "zero-shot-image-classification", "robotics", "reinforcement-learning", "tabular-classification",
    "tabular-regression", "time-series-forecasting", "graph-ml", "audio-to-audio",
}

# The family a class or arch name belongs to: ("Qwen4MoeForConditionalGeneration") -> ("qwen", "4"),
# "qwen4exp" -> ("qwen", "4"), "LlamaForCausalLM" -> ("llama", ""). The version is part of the
# identity -- a Qwen3 class is not an alias of qwen4exp and a Llama4 class is not an alias of the
# versionless llama arch -- and the version is compared as digits only, so "3_5" and "3.5" and "35"
# are the same version (llama.cpp names that arch qwen35, transformers names the class Qwen3_5...).
LEAD = re.compile(r"^([A-Za-z]+)(.*)$")
CAMEL = re.compile(r"[A-Z][a-z]+|[A-Z]+")
VERSION = re.compile(r"[._]?(\d+(?:[._]\d+)*)")

# A class whose name says it is a speculative-decoding drafter (DFlashDraftModel, DSparkDraftModel,
# Qwen4DSpine2DraftModel, Eagle3Speculator, ...). A drafter has its own converter model_arch and its
# own tensors, and is not the family's serve model: a same-family same-version match says nothing about
# its keys (Qwen4DSpine2DraftModel was filed ALIAS -> qwen4exp on the family prefix, engine#4633).
DRAFTER = re.compile(r"(DraftModel|DSpark|Speculator)")


def fetch(url, tries=3):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return None


def listing(org, limit=100):
    """The org's newest repos, config inlined (one request, no per-model fetch)."""
    return fetch("https://huggingface.co/api/models?author=%s&sort=createdAt&direction=-1"
                 "&limit=%d&config=true" % (org, limit)) or []


def loom_families():
    """Family tokens with a Loom card: loom-fun/<org>-<Model>-loom. One request; on failure, None
    ('we could not look') rather than an empty set ('no card exists'), because those differ."""
    try:
        repos = fetch("https://huggingface.co/api/models?author=loom-fun&limit=200&full=false")
    except Exception:
        return None
    if repos is None:
        return None
    return {r["id"].split("/", 1)[-1].lower() for r in repos}


def tables():
    with open(os.path.join(REG, "architectures.json"), encoding="utf-8") as f:
        reg = json.load(f)
    classes = {}
    for cls, info in reg["architectures"].items():
        classes[cls] = (info.get("gguf", ""), tuple(info.get("backends") or ()))
    arches = set(reg.get("gguf_architectures", {}).get("hrx", ()))
    arches |= {a for a, _ in classes.values() if a}
    checked = set()
    try:
        with open(os.path.join(REG, "checked.json"), encoding="utf-8") as f:
            checked_rows = json.load(f)["results"]
        for row in checked_rows:
            if row.get("passed"):
                checked.add(row.get("arch", ""))
    except (OSError, KeyError, ValueError):
        # A missing (or reshaped) checked.json is not an error: `checked` is evidence, and an empty set
        # means "not measured yet", which is exactly what the issue body then reports.
        checked = set()
    return {"classes": classes, "arches": arches, "checked": checked,
            "pin": (reg.get("sources") or {}).get("llama.cpp (hrx)", ""), "loom": loom_families()}


def family(name):
    m = LEAD.match(name or "")
    if not m:
        return ("", "")
    word, rest = m.group(1), m.group(2)
    if word != word.lower() and word != word.upper():  # LlamaForCausalLM -> Llama
        word = (CAMEL.match(word) or re.match(r".*", word)).group(0)
    v = VERSION.match(rest)
    return (word.lower(), re.sub(r"\D", "", v.group(1)) if v else "")


def is_drafter(cls):
    return bool(DRAFTER.search(cls or ""))


def family_match(cls, tab):
    """The arches this class is plausibly an alias of: same family word AND same version, nothing
    looser. A word-only match would make Qwen9 an alias of the original qwen arch, which is exactly
    the mistake that would route a new architecture to a lane that has nothing to do."""
    fam = family(cls)
    if not fam[0]:
        return []
    return sorted(a for a in tab["arches"] if family(a) == fam)


def classes_of(cfg):
    """Every architecture class the config names: the outer one, and the nested text one a VLM or an
    MoE wrapper puts the real decoder behind (Qwen4's config has the text class under text_config)."""
    if not isinstance(cfg, dict):
        return []
    out = [a for a in (cfg.get("architectures") or []) if isinstance(a, str) and a]
    text = cfg.get("text_config")
    if isinstance(text, dict):
        out += [a for a in (text.get("architectures") or []) if isinstance(a, str) and a]
    if not out:
        mt = cfg.get("model_type") or (text.get("model_type") if isinstance(text, dict) else "")
        if isinstance(mt, str) and mt:
            out.append(mt + "ForCausalLM")  # no architectures: the conventional class name
    seen, uniq = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def significant(org, repo):
    if org in SHOP_ORGS:
        return True, "watched shop org"
    if DERIVATIVE.search(repo):
        return False, "derivative re-upload name (%s)" % DERIVATIVE.search(repo).group(1)
    return True, "watched weight org"


def quant_of(model):
    """Re-uploaded bytes rather than a new model: a `base_model:quantized:` tag, a quantized/gguf tag,
    or a -GGUF/-loom name. Those are the S4 artefact of a base that already fired, so they are
    triaged as the base and never file an issue. A plain `base_model:` tag is NOT this case -- a
    finetune of a known family is a real release whose architecture is the base's, and saying
    runs-as-is about it is the useful answer."""
    tags = model.get("tags") or []
    for t in tags:
        if isinstance(t, str) and t.startswith("base_model:quantized:"):
            return t.split(":", 3)[-1]
    org, _, name = model.get("id", "").rpartition("/")
    if "quantized" in tags or re.search(r"(-GGUF|-loom)$", name, re.I):
        return ""
    if "gguf" in tags:
        # The Hub also tags an original merge that adds GGUF downloads to its source repo
        # (#5025, #4959). Keep explicit re-uploads and quant shops quiet.
        source = (org in WEIGHT_ORGS and not DERIVATIVE.search(name)
                  and "transformers" in tags and "safetensors" in tags
                  and any(isinstance(t, str) and t.startswith(("base_model:merge:", "base_model:finetune:"))
                          for t in tags))
        if not source:
            return ""
    return None


def loom_card_pattern(cls):
    """Match a family token and its adjacent version, never a model size elsewhere."""
    word, version = family(cls)
    if not word:
        return None
    if version:
        # Retain the full name before the version (LLaDA3, not LL).
        lead, rest = LEAD.match(cls).groups()
        word = lead.removesuffix("V") or lead
        parts = re.split(r"[._]", VERSION.match(rest).group(1))
        suffix = r"[-_.]?v?" + r"[._]?".join(parts)
        # LLaDA3.0 is LLaDA3, but Qwen4.5 is a different version from Qwen4.
        suffix += r"(?:[._]0)?(?![._][0-9])"
    else:
        # Preserve acronym families like GPTJ and GPTNeoX. A bare GPT match
        # could otherwise give GPT-OSS credit for an unrelated GPT-J card.
        stem = re.split(r"For[A-Z]|LMHeadModel$|Model$", cls, maxsplit=1)[0]
        if stem and stem.isalpha():
            word = stem
        suffix = ""
    # Allow a separator at name boundaries, e.g. GPT-NeoX, Gpt-Oss and GPT-J.
    if word.isupper() and len(word) >= 4:
        tokens = [word[:-1], word[-1]]
    else:
        tokens = re.split(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", word)
    name = r"[-_.]?".join(map(re.escape, tokens))
    return re.compile(r"(?<![a-z0-9])" + name + suffix + r"(?![a-z0-9])", re.I)


def triage(model, tab):
    """The verdict for one HF listing row. Never guesses: every verdict carries the table row that
    decided it, so a wrong verdict is a readable disagreement, not a mystery."""
    repo = model.get("id", "")
    org, _, name = repo.partition("/")
    cfg = model.get("config") or {}
    classes = classes_of(cfg)
    ok, why = significant(org, name)
    loom = None
    if tab["loom"] is not None:
        patterns = filter(None, map(loom_card_pattern, classes))
        loom = any(pattern.search(repo_name) for pattern in patterns for repo_name in tab["loom"])
    row = {"repo": repo, "created": model.get("createdAt", ""), "significant": ok, "why": why,
           "pipeline": model.get("pipeline_tag") or "", "downloads": model.get("downloads", 0),
           "likes": model.get("likes", 0), "classes": classes, "loom": loom,
           "verdict": "", "target": "", "backends": [], "checked": False, "evidence": []}

    # Not a model this engine would serve at all: a reranker/embedder/VLA from a watched org.
    if row["pipeline"] in NOT_GENERATIVE:
        row.update(verdict="not-generative", significant=False,
                   evidence=["pipeline_tag %s is not a generative route" % row["pipeline"]])
        return row

    # Someone else's weights re-uploaded. The base repo is the T0 event; this is the S4 artefact.
    base = quant_of(model)
    if base is not None:
        row.update(verdict="quant", significant=False,
                   evidence=["base model: %s" % (base or "(not named in the tags)"),
                             "triaged as the base; this repo is a quant/port of it"])
        if base and family(base.split("/", 1)[-1])[0]:
            cands = family_match(base.split("/", 1)[-1], tab)
            row["target"] = cands[0] if cands else ""
            if cands:
                row["evidence"].append("base family maps to %s" % cands[0])
        return row

    if not classes:
        row.update(verdict="no-config", significant=False,
                   evidence=["config.json carries no architectures and no model_type (yet)"])
        return row

    for cls in classes:
        if cls in tab["classes"]:
            arch, backends = tab["classes"][cls]
            row.update(verdict="runs-as-is", target=arch, backends=list(backends),
                       checked=arch in tab["checked"],
                       evidence=["registry/architectures.json: %s -> %s (%s)"
                                 % (cls, arch, ", ".join(backends) or "no backend")])
            return row

    for cls in classes:
        if is_drafter(cls):
            row.update(
                verdict="draft",
                evidence=["registry/architectures.json has no class %s" % cls,
                          "the class names a speculative drafter (*DraftModel / DSpark* / *Speculator), "
                          + "not the family's serve model",
                          "a drafter carries its own converter model_arch (dflash, or llama for Eagle3) "
                          + "and its own tensors; a family match is not an alias"])
            return row

    best = None
    for cls in classes:
        cands = family_match(cls, tab)
        if cands and best is None:
            best = (cls, cands[0], [a for a in cands[1:]])
    if best:
        cls, arch, others = best
        row.update(
            verdict="alias", target=arch,
            backends=list(tab["classes"].get(
                next((c for c, (a, _) in tab["classes"].items() if a == arch), ""), ("", ()))[1]),
            checked=arch in tab["checked"],
            evidence=["registry/architectures.json has no class %s" % cls,
                      "same family and version: %s -> %s" % (cls, arch),
                      "→ a converter entry (conversion/) closes this; no new kernel"])
        if others:
            row["evidence"].append("also candidate: " + ", ".join(others))
        return row

    row.update(verdict="new-arch",
               evidence=["no class in registry/architectures.json: " + ", ".join(classes),
                         "no architecture of the same family in the registry or the HRX arch list"])
    return row


def rows_for(orgs, tab, since, limit=100):
    horizon = datetime.datetime.now(datetime.timezone.utc) - since
    rows, blind = [], []
    for org in orgs:
        try:
            models = listing(org, limit)
        except Exception as e:
            blind.append("%s: %s" % (org, e))
            continue
        for m in models:
            ts = m.get("createdAt") or ""
            try:
                when = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))
            except ValueError:
                continue
            if when < horizon:
                continue
            rows.append(triage(m, tab))
    rows.sort(key=lambda r: (r["created"], r["repo"]))
    return rows, blind


VERDICT_WORD = {"runs-as-is": "RUNS-AS-IS", "alias": "ALIAS", "new-arch": "NEW-ARCH",
                "draft": "DRAFT", "quant": "QUANT", "no-config": "NO-CONFIG",
                "not-generative": "NOT-GEN", "watch-failed": "WATCH-FAILED"}
ALERTS = ("runs-as-is", "alias", "new-arch", "draft")


def row_line(r):
    tail = ""
    if r["verdict"] in ("runs-as-is", "alias"):
        tail = " -> %s%s%s" % (r["target"], " [hrx]" if "hrx" in r["backends"] else "",
                               " [checked]" if r["checked"] else "")
    loom = "" if r["loom"] is None else (" [loom]" if r["loom"] else " [no-loom]")
    return "%-9s %-52s %s%s%s" % (VERDICT_WORD[r["verdict"]], r["repo"],
                                  ", ".join(r["classes"]) or "-", tail, loom)


def self_test(path=FIXTURES):
    """Replay the recorded 7 days offline against the tables AS THEY STOOD THEN (the fixture carries
    them), because the point is the verdict the watch would have produced at T0 -- today's registry
    legitimately answers runs-as-is for a class that has since been aliased."""
    with open(path, encoding="utf-8") as f:
        fx = json.load(f)
    tab = {"classes": {c: (a, ("hrx",)) for c, a in fx["tables"]["classes"].items()},
           "arches": set(fx["tables"]["arches"]), "checked": set(fx["tables"].get("checked", ())),
           "pin": fx["tables"].get("pin", ""), "loom": {x.lower() for x in fx["tables"].get("loom", ())}}
    got = {row["repo"]: row for row in (triage(r, tab) for r in fx["listing"])}
    fails = []
    for want in fx["expect"]:
        row = got.get(want["repo"])
        if row is None:
            fails.append("%s: not in the replay" % want["repo"])
            continue
        for key in ("verdict", "target"):
            if want.get(key) and row[key] != want[key]:
                fails.append("%s: %s = %r, want %r" % (want["repo"], key, row[key], want[key]))
        if want.get("significant") is not None and row["significant"] != want["significant"]:
            fails.append("%s: significant = %r, want %r"
                         % (want["repo"], row["significant"], want["significant"]))
    for r in sorted(got.values(), key=lambda r: r["created"]):
        print("  %s  %s" % (r["created"][:10], row_line(r)))
    printed = {r["repo"] for r in got.values() if r["verdict"] in ALERTS}
    for want in fx["expect"]:
        if want.get("verdict") in ALERTS and want["repo"] not in printed:
            fails.append("%s: never printed as an alert row" % want["repo"])
    print("day0_watch: %d model(s) replayed, %d alert row(s), %d fail(s)"
          % (len(got), len(printed), len(fails)))
    for f in fails:
        print("  FAIL " + f, file=sys.stderr)
    return 0 if not fails else 1


def capture_fixture(path, limit=100):
    """Record a live 7-day listing as the self-test fixture: the rows HF returns, with each config cut
    to the keys triage reads, plus the tables at THIS pin. The `expect` block is not rewritten -- the
    assertions are a human reading of the replay, and regenerating them would make the test tautological."""
    tab = tables()
    horizon = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=7)
    rows = []
    for org in ORGS:
        try:
            models = listing(org, limit)
        except Exception as e:
            print("day0-watch: !! WATCH FAILED: %s: %s" % (org, e), file=sys.stderr)
            continue
        for m in models:
            try:
                when = datetime.datetime.fromisoformat((m.get("createdAt") or "").replace("Z", "+00:00"))
            except ValueError:
                continue
            if when < horizon:
                continue
            rows.append({"id": m.get("id", ""), "createdAt": m.get("createdAt", ""),
                            "config": slim_config(m.get("config") or {}),
                            "tags": m.get("tags") or [], "pipeline_tag": m.get("pipeline_tag") or "",
                            "downloads": m.get("downloads", 0), "likes": m.get("likes", 0)})
    try:
        with open(path, encoding="utf-8") as f:
            fx = json.load(f)
    except (OSError, ValueError):
        fx = {"expect": []}
    fx.update({
        "_how": ("Captured by tools/day0_watch.py --capture-fixture, from the listing HF returned for the "
                 "watched orgs, with each config reduced to architectures/model_type (outer and nested "
                 "text_config) -- the only keys triage reads. The tables are the registry at that pin, so "
                 "the replay answers what the watch would have said at T0 rather than what today's registry "
                 "says (a class aliased since then answers runs-as-is today, correctly)."),
        "tables": {"pin": tab["pin"], "classes": {c: a for c, (a, _) in tab["classes"].items()},
                   "arches": sorted(tab["arches"]), "checked": sorted(tab["checked"]),
                   "loom": sorted(tab["loom"] or ())},
        "listing": rows,
    })
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fx, f, indent=1, sort_keys=True)
    print("day0_watch: wrote %d row(s) to %s (tables pinned at %s)" % (len(rows), path, tab["pin"][:9]))
    return 0


def slim_config(cfg):
    """Only the keys triage reads, so the fixture stays reviewable."""
    if not isinstance(cfg, dict):
        return {}
    out = {k: cfg[k] for k in ("architectures", "model_type") if k in cfg}
    text = cfg.get("text_config")
    if isinstance(text, dict):
        out["text_config"] = {k: text[k] for k in ("architectures", "model_type") if k in text}
    return out


def filing_plan(index, issues):
    """Decide what the filing job does for each release in `index`, given the repo's day-0 issues.

    `issues` is the `gh issue list --label day0 --state all --json number,title,state,body,comments` array: every
    day-0 issue in ANY state. Matching is on the exact issue title.

    A CLOSED issue with the same title means that release is already handed off and its issue closed (triaged, or
    the row landed). The hourly window still lists the release for a day, so the filing job re-filed the same
    model every hour (#4561 re-filed unsloth/DeepSeek-V4.1-Flash-1214 after #4502 was closed). That case is a
    skip, never a new issue. An open issue with the marker is a skip, an open issue without it is a comment (the
    verdict changed), and no issue at all is a create.

    Returns [(action, number, why, row)] in index order with action `create` | `comment` | `skip`.
    """
    by_title = {}
    for it in issues or []:
        if isinstance(it, dict):
            by_title.setdefault(it.get("title") or "", []).append(it)
    plan = []
    for row in index or []:
        title = row.get("title") or ""
        marker = row.get("marker") or ""
        matches = by_title.get(title, [])
        closed = [it for it in matches if str(it.get("state") or "").lower() == "closed"]
        if closed:
            num = closed[0].get("number")
            plan.append(("skip", num, "closed #%s already settles %s: not re-filed" % (num, title), row))
            continue
        opened = [it for it in matches if str(it.get("state") or "").lower() != "closed"]
        if not opened:
            plan.append(("create", None, "", row))
            continue
        it = opened[0]
        num = it.get("number")
        text = "\n".join([str(it.get("body") or "")] +
                         [str(c.get("body") or "") for c in (it.get("comments") or []) if isinstance(c, dict)])
        if marker and marker in text:
            plan.append(("skip", num, "#%s already carries %s" % (num, marker), row))
        else:
            plan.append(("comment", num, "", row))
    return plan


def plan_tsv(index, issues):
    """The plan as the filing job reads it: one tab-separated row per release, in index order.

    Columns: action, issue number (or -), title, marker, body_b64, repos (comma), why. Every field is a single
    line with no tab (the body is base64), so the shell reads it with `IFS=$'\t' read`.
    """
    def clean(v):
        return " ".join(str(v if v is not None else "").split())
    out = []
    for action, number, why, row in filing_plan(index, issues):
        out.append("\t".join([action, str(number if number is not None else "-"), clean(row.get("title")),
                              clean(row.get("marker")), str(row.get("body_b64") or ""),
                              clean(",".join(row.get("repos") or [])), clean(why)]))
    return "\n".join(out) + ("\n" if out else "")


def main():
    ap = argparse.ArgumentParser(description="Hourly HF release watch with automatic day-0 triage.")
    ap.add_argument("--since-days", type=float, default=1.0, help="window to re-check (default 24 h)")
    ap.add_argument("--limit", type=int, default=100, help="repos per org to consider (default 100)")
    ap.add_argument("--orgs", default="", help="comma-separated override of the watched orgs")
    ap.add_argument("--json", action="store_true", help="machine-readable rows")
    ap.add_argument("--markdown", action="store_true", help="print the day-0 issue bodies")
    ap.add_argument("--issue-bodies", metavar="DIR",
                    help="write one issue body per release to DIR plus index.json")
    ap.add_argument("--self-test", action="store_true", help="offline 7-day replay from tests/fixtures/day0")
    ap.add_argument("--capture-fixture", metavar="PATH",
                    help="rewrite the self-test fixture from a live 7-day listing (needs network)")
    ap.add_argument("--filing-plan", metavar="ISSUES.json",
                    help="TSV filing plan for --index against the repo's day-0 issues in any state (gh issue list json)")
    ap.add_argument("--index", metavar="INDEX.json", help="the --issue-bodies index the filing job files from")
    ap.add_argument("--fixture", default=FIXTURES, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.capture_fixture:
        return capture_fixture(args.capture_fixture, args.limit)
    if args.self_test:
        return self_test(args.fixture)
    if args.filing_plan:
        if not args.index:
            ap.error("--filing-plan needs --index")
        try:
            with open(args.filing_plan, encoding="utf-8") as f:
                issues = json.load(f)
            with open(args.index, encoding="utf-8") as f:
                index = json.load(f)
        except (OSError, ValueError) as e:
            print("day0-watch: cannot read the filing plan inputs: %s" % e, file=sys.stderr)
            return 2
        sys.stdout.write(plan_tsv(index, issues))
        return 0

    orgs = [o.strip() for o in args.orgs.split(",") if o.strip()] or list(ORGS)
    try:
        tab = tables()
    except (OSError, KeyError, ValueError) as e:
        print("day0-watch: !! WATCH FAILED: registry unreadable (%s)" % e, file=sys.stderr)
        return 2
    rows, blind = rows_for(orgs, tab, datetime.timedelta(days=args.since_days), args.limit)
    for b in blind:
        print("day0-watch: !! WATCH FAILED: %s" % b, file=sys.stderr)
    if blind and len(blind) == len(orgs):
        return 2
    hot = [r for r in rows if r["significant"] and r["verdict"] in ALERTS]

    if args.json:
        print(json.dumps({"pin": tab["pin"], "rows": rows, "blind": blind,
                          "hot": [r["repo"] for r in hot]}, indent=1))
    else:
        for r in rows:
            if r["significant"]:
                print(row_line(r))
                for e in r["evidence"]:
                    print("  -> " + e)
        if not rows:
            print("day0-watch: quiet (no model published in the last %g day(s))" % args.since_days)
    if args.markdown:
        for r in hot:
            print(body(r, tab))
    if args.issue_bodies:
        index = write_bodies(hot, tab, args.issue_bodies)
        print("day0-watch: %d issue body/bodies in %s" % (len(index), args.issue_bodies),
              file=sys.stderr if not args.json else sys.stdout)
    return 0 if not hot else (2 if blind else 1)


def group(hot):
    """One issue per RELEASE, not per checkpoint: qwen4 published at four sizes is one day-0
    event with four downloads, and four tickets would be four times the work for one port."""
    out = {}
    for r in sorted(hot, key=lambda r: (r["created"], r["repo"])):
        org, _, name = r["repo"].partition("/")
        out.setdefault("%s/%s" % (org, family(name)[0] or name.lower()), []).append(r)
    return out


def write_bodies(hot, tab, outdir):
    os.makedirs(outdir, exist_ok=True)
    index = []
    for key, rows in sorted(group(hot).items()):
        head = rows[0]
        title = "day0: %s%s" % (head["repo"], "" if len(rows) == 1 else " (+%d more)" % (len(rows) - 1))
        text = body(head, tab)
        if len(rows) > 1:
            text += "\n\nAlso published in this release: " + ", ".join(
                "`%s`" % safe(r["repo"]) for r in rows[1:])
        marker = "<!-- day0: %s %s%s -->" % (safe(head["repo"]), head["verdict"],
                                             " " + head["target"] if head["target"] else "")
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", title) + ".md"
        full = text + "\n\n" + marker + "\n"
        with open(os.path.join(outdir, name), "w", encoding="utf-8") as f:
            f.write(full)
        # The body TRAVELS in the index, base64'd: the workflow's filing job runs on another runner, so
        # a path in this index points at a file it cannot see (engine review of #3785, 12-04). The base64
        # keeps a body with newlines, tabs, backticks and quotes on one TSV field.
        index.append({"title": title.replace("`", "'"), "file": name, "marker": marker,
                      "body_b64": base64.b64encode(full.encode()).decode(),
                      "repos": [r["repo"] for r in rows], "verdict": head["verdict"]})
    with open(os.path.join(outdir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    return index


def safe(text):
    """Untrusted text (a repo id, a class name, an HF error) goes into an issue body: no backticks,
    no '@' (a mention), no newlines that could slip past a line-oriented decision."""
    return (text or "").replace("`", "'").replace("@", "(at)").replace("\r", " ").replace("\n", " ")


def body(r, tab):
    """The day-0 issue body for one model. Untrusted text (repo id, class names, evidence) stays
    inside a code fence with backticks and '@' stripped, so it cannot mention anyone or add links."""
    clock = datetime.datetime.now(datetime.timezone.utc)
    fence = "\n".join([safe(row_line(r))] + ["  -> " + safe(e) for e in r["evidence"]])
    rows = ["## Day-0: `%s`" % safe(r["repo"]), "",
            "Published `%s` · **%s**%s" % (r["created"][:19].replace("T", " ") + "Z",
                                           VERDICT_WORD[r["verdict"]],
                                           (" → `%s`" % r["target"]) if r["target"] else ""), "",
            "```", fence, "```", ""]
    if r["verdict"] == "runs-as-is":
        rows.append("The pin already maps this class, so S2 is a load + probe, not a port: run "
                    "`serve_e2e` on the released checkpoint and record it in `registry/checked.json`.")
    elif r["verdict"] == "alias":
        rows.append("A known family under a new class name: one converter entry (`conversion/`) closes "
                    "S2 and it is a one-file PR with a test (docs/day0-support.md item 3). No new kernel.")
    elif r["verdict"] == "new-arch":
        rows.append("Not the same family as anything we map: this is a real port (S2/S3), so it needs an "
                    "arch ticket, not an alias.")
    elif r["verdict"] == "draft":
        rows.append("A speculative-decoding drafter, not an alias of the family's serve model: its tensors "
                    "and model_arch belong to the drafter route (dflash, or llama for Eagle3), so it needs "
                    "its own converter/model_arch, not a one-file family alias.")
    want = {"runs-as-is": "none -- S2 is a load + probe for the lane that owns the family",
            "alias": "assign the one-file converter PR to whoever holds S2 today",
            "new-arch": "assign a port lane and a box-hold `day0` slot for S2",
            "draft": "assign a drafter check (its own converter/model_arch), not a one-file family alias"
            }.get(r["verdict"], "")
    # One sentence, one line: the clock reads as a single paragraph in the issue, so it is built here
    # rather than as adjacent literals inside the list below (where a missing comma would silently
    # split it in two, and a reader cannot tell the difference from the source).
    clock_line = ("Clock (docs/day0-support.md): S1 this issue · S2 runs in `1bit serve` T0+6 h · "
                  "S3 Loom route T0+24 h · S4 sweet-spot quant + drafter T0+48 h · S5 registry + catalogue + "
                  "card in the next RC T0+72 h.")
    rows += ["", "**Needs orchestrator:** " + want, "", "Context: %d download(s), %d like(s), pipeline `%s`, hourly window." % (
                 r["downloads"], r["likes"], r["pipeline"] or "unknown"),
             "Loom family lookup: %s. Architecture has a passing serve_e2e row: %s. "
             "Verify the exact checkpoint separately." % (
                 "name matched" if r["loom"] else ("no name matched" if r["loom"] is False else "could not look"),
                 "yes" if r["checked"] else "no"), "",
             clock_line, "",
             "Filed by `tools/day0_watch.py` at %s; tables are `registry/architectures.json` at pin `%s`."
             % (clock.strftime("%Y-%m-%d %H:%MZ"), tab.get("pin", "?")[:9])]
    return "\n".join(rows)


if __name__ == "__main__":
    sys.exit(main())
