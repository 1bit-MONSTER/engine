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

The gate is five boxes, each one an artefact rather than a promise:

  1. licence      the base model's licence tag says what is required; the repo must declare the same licence and
                  carry the licence file Apache-2.0 4(a) (or the Qwen Community License notice) obliges it to ship.
  2. base_model   metadata chain present and terminating at a source repo outside our org -- a quant of an
                  unknown parent is not a release.
  3. gguf         GGUF bytes in the repo, or a Loom card that pins a GGUF by repo + revision + sha256; and a
                  recorded recipe (quantizer command, tensor overrides, source sha256) in the README.
  4. loom         a Loom card in the same model family (a repo carrying model.json + model.json.lock), or the
                  `no-loom-yet` escape hatch recorded with a reason and a tracking issue.
  5. measured     quality (KLD / same-top-1 against a named reference, instrument and ISA stated) and speed
                  (decode and prefill in tok/s) rows in the README -- loom-skills#1724: `loom-card/3` has no
                  `quality` block, so the README table is where the evidence lives until it does.
  6. sweet spot   the candidate shown against at least one higher-quality and one faster/smaller rung on the
                  same reference and instrument, with the selection rule and its arithmetic named -- or a
                  one-line declaration that the pick is deliberately quality-first or speed-first.

This tool reads; it never writes a repo, a card or a file. Every request is a GET on the public HF API (plus
`/raw/main/README.md`), the token comes from HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) and is never printed -- not in
the report, not in an error. A repo it cannot judge exits 2, not 0: "could not look" is never a pass.

    tools/hf_release_check.py 1bit-MONSTER/A 1bit-MONSTER/B [--org 1bit-MONSTER] [--json] [--verbose]
    tools/hf_release_check.py --self-test

Exit: 0 every repo passes, 1 a repo fails the gate (named, with the box), 2 cannot tell (no token, no network,
a listing that did not load).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

API = "https://huggingface.co/api/models"
RAW = "https://huggingface.co/%s/raw/main/%s"
USER_AGENT = "1bit-engine-hf-release-check/1 (+https://github.com/1bit-MONSTER/engine)"
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
DEPTH_LIMIT = 6

# A licence tag names an obligation, not a string: Apache-2.0 4(a) says ship a copy of the License, the Qwen
# Community License 1.0 says ship the agreement and keep the notice. `family` is what a derived quant must
# declare; `files` is what must exist in the repo for that family.
LICENCES = {
    "apache-2.0": {"family": "apache-2.0", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt", "LICENSE-APACHE", "COPYING")},
    "mit": {"family": "mit", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING")},
    "bsd-3-clause": {"family": "bsd-3-clause", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING")},
    "bsd-2-clause": {"family": "bsd-2-clause", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING")},
    "cc-by-4.0": {"family": "cc-by-4.0", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt")},
    "gemma": {"family": "gemma", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt", "USE_POLICY.md")},
    "llama3.1": {"family": "llama3.1", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt")},
    "llama3.2": {"family": "llama3.2", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt")},
    "llama3.3": {"family": "llama3.3", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt")},
    "llama4": {"family": "llama4", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt")},
    "qwen-community-1.0": {"family": "qwen-community-1.0", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt")},
    "qwen-research": {"family": "qwen-research", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt")},
    "deepseek": {"family": "deepseek", "files": ("LICENSE", "LICENSE.md", "LICENSE.txt")},
    "other": {"family": None, "files": ("LICENSE", "LICENSE.md", "LICENSE.txt")},
}
LICENCE_FILE_RE = re.compile(r"^(LICEN[CS]E|COPYING|NOTICE|USE_POLICY)([-_.0-9A-Za-z]*)?(\.(md|txt|rst))?$", re.I)
QUANT_TAGS = ("q4_k_m", "q4_k_xl", "q4_k_s", "q5_k_m", "q5_k", "q6_k", "q8_0", "q4_0", "iq4_xs", "iq3", "f16", "bf16",
              "mxfp4", "nvfp4", "mxfp8", "awq", "gptq")


def norm_licence(card):
    """(declared string, family) from cardData: `other` is only meaningful with its license_name."""
    if not card:
        return None, None
    lic = (card.get("license") or "").strip().lower() or None
    name = (card.get("license_name") or "").strip().lower() or None
    if lic == "other":
        key = name or "other"
        return ("other:" + name if name else "other"), (LICENCES.get(key) or {}).get("family")
    return lic, (LICENCES.get(lic) or {}).get("family", lic)


def required_files(family):
    return (LICENCES.get(family) or {}).get("files") or ()


def licence_files(siblings):
    return [s for s in siblings if LICENCE_FILE_RE.match(os.path.basename(s))]


def is_gguf(path):
    return path.lower().endswith(".gguf")


def is_card(siblings):
    """A Loom card carries model.json and its lock; a README with the word Loom is not a card."""
    names = set(siblings)
    return "model.json" in names and "model.json.lock" in names


FAMILY_STOP = set(QUANT_TAGS) | {"gguf", "loom", "quants", "quant", "mtp", "ud", "1bit", "monster", "model",
                                 "instruct", "chat", "the", "and", "for"}


def family_tokens(repo):
    """'1bit-MONSTER/Qwen3.8-27B-Q4_K_M-MTP-Q6K-GGUF' -> {'qwen3.8', '27b'}; enough to say 'same family'.

    Words, not a model registry: a token is a real word of the name with the quant/format noise removed. The size
    guard in `same_family` is what keeps Qwen2.5-Coder-7B from matching Qwen2.5-Coder-1.5B."""
    name = repo.split("/")[-1].lower()
    return {t for t in re.split(r"[^a-z0-9.]+", name) if len(t) >= 2 and t not in FAMILY_STOP}


def sizes(repo):
    return set(re.findall(r"\d+(?:\.\d+)?b(?![a-z])", repo.split("/")[-1].lower()))


def same_family(a, b):
    """Shared non-generic word AND, when both names carry a size, a shared size."""
    shared = family_tokens(a) & family_tokens(b)
    if not shared:
        return []
    sa, sb = sizes(a), sizes(b)
    if sa and sb and not (sa & sb):
        return []
    return sorted(shared)


NAV_BLOCK = re.compile(r"<!--\s*([a-z0-9-]+):start\s*-->.*?<!--\s*\1:end\s*-->", re.S | re.I)


def evidence_text(text):
    """The repo's own body: the shared family/nav blocks (a sibling's description, the family table) are not
    evidence about THIS artifact -- an Inkling sub-artifact was matching the flagship card's 'speed variant' line."""
    return NAV_BLOCK.sub("\n", text)


def readme_evidence(text):
    """What the README actually shows: a quality row, a speed row, and how complete the sweep is.

    Deliberately shallow: this tool can see a KLD number and a tok/s number, it cannot re-run the instrument.
    So every finding names the string it matched, and the gate's own escape hatches stay available when the
    evidence is in a linked issue instead of on the card."""
    low = evidence_text(text).lower()
    ev = {
        "kld": bool(re.search(r"\bkld\b|kl[- ]divergence", low)),
        "top1": bool(re.search(r"top[- ]?1|same top[- ]?p|top token", low)),
        "reference": bool(re.search(r"bf16|f16 reference|reference", low)),
        "quality_instrument": bool(re.search(r"llama-perplexity|kl-divergence|perplexity", low)),
        "decode": bool(re.search(r"\bdecod(e|es|ed|ing)\b", low)),
        "prefill": bool(re.search(r"prefill|pp512|prompt processing", low)),
        "tok_s": bool(re.search(r"tok/s|tokens/s", low)),
        "speed_instrument": bool(re.search(r"llama-bench|llama-server|1bit serve|loom-serve", low)),
        "device": bool(re.search(r"gfx\d{3,4}|strix halo|radeon 8060s|vulkan|rocm|amdgpu|cpu only", low)),
        "ctx_2k": bool(re.search(r"\b2k\b|2,?048|2048", low)),
        "ctx_32k": bool(re.search(r"\b32k\b|32,?768|32768", low)),
        "four_stream": bool(re.search(r"4[- ]stream|four streams|4 rows|--parallel 4|-np 4", low)),
        "mtp_state": bool(re.search(r"\bmtp\b|draft depth|draft-mtp|--spec-type|drafter", low)),
    }
    ev["quality"] = ev["kld"] and ev["top1"] and ev["reference"] and ev["quality_instrument"]
    ev["speed"] = ev["tok_s"] and ev["decode"] and ev["prefill"] and ev["speed_instrument"] and ev["device"]
    ev["sweep"] = ev["ctx_2k"] and ev["ctx_32k"] and ev["four_stream"] and ev["mtp_state"]
    return ev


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
        if LADDER_METRIC.search(h) and LADDER_COST.search(h) and len(rows) >= 3:
            pick = next((i for i, r in enumerate(rows) if SWEET_PICK.search(" ".join(r))), None)
            published = None
            if pick is not None:
                toks = set(re.findall(r"ud[-_]Q\d+_K(?:_[A-Z]+)?|Q\d+_K(?:_[A-Z]+)?|Q\d+_\d|IQ\d+_[A-Z]+|NVFP4|MXFP8|BF16",
                                      " ".join(rows[pick]), re.I))
                if toks:
                    published = any(any(t.lower().replace("-", "_") in sib.lower().replace("-", "_") for t in toks)
                                    for sib in siblings)
                else:
                    published = True  # "this file": no quant token to look for, so the row is the artifact
            ladders.append({"rows": len(rows), "pick": pick, "both_sides": pick is not None and 0 < pick < len(rows) - 1,
                            "published": published, "header": head})
    out = {"ladders": ladders, "criterion": crit.group(0) if crit else None, "qualifier": qual.group(0) if qual else None}
    if ladders and crit and any(l["both_sides"] for l in ladders):
        out["verdict"] = "measured"
        if not all(l["published"] is not False for l in ladders):
            out["verdict"] = "pick-not-published"
    elif qual:
        out["verdict"] = "declared-speed-first" if re.search(r"speed[- ]first|speed experiment|speed variant|not a quality pick|below our quality bar", low) else "declared-quality-first"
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


def repo_detail(hf, repo):
    return hf.json("/" + urllib.parse.quote(repo, safe="/") + "?blobs=true")


def base_names(detail):
    card = detail.get("cardData") or {}
    bm = card.get("base_model")
    names = [bm] if isinstance(bm, str) else list(bm or [])
    for t in detail.get("tags") or []:
        if t.startswith("base_model:") and not t.startswith(("base_model:quantized:", "base_model:finetune:",
                                                           "base_model:adapter:", "base_model:merge:")):
            names.append(t.split(":", 1)[1])
    return sorted({n.strip() for n in names if n and "/" in n})


def walk_chain(hf, repo, org):
    """[{'repo','licence','family','parent'}] from `repo` outward, and the terminals it reached."""
    chain, terminals, seen = [], [], set()
    queue = [(b, repo) for b in base_names(repo_detail(hf, repo))]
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
                "ours": name.split("/")[0] == org, "mirror": bool(re.search(r"-gguf$|-quants?$", name, re.I))}
        chain.append(node)
        parents = base_names(d)
        if not parents:
            terminals.append(node)
        elif len(seen) < DEPTH_LIMIT * 4:
            queue += [(p, name) for p in parents if p not in seen]
    return chain, terminals


def check(hf, repo, org):
    """{'repo','boxes':{...},'ok'} -- one dict per gate box, each with a verdict and its evidence."""
    r = {"repo": repo, "boxes": {}, "notes": [], "revision": None}
    d = repo_detail(hf, repo)
    r["revision"] = d.get("sha")
    card = d.get("cardData") or {}
    sibs = [s["rfilename"] for s in d.get("siblings") or []]
    declared, declared_fam = norm_licence(card)
    r["licence_declared"] = declared
    try:
        readme = hf.text(repo)
    except urllib.error.HTTPError:
        readme = ""
    chain, terminals = walk_chain(hf, repo, org)
    r["chain"] = chain

    # -- 1 licence -------------------------------------------------------------------------------------
    sources = [t for t in terminals if not t.get("ours") and t.get("family")]
    loose = [t for t in chain if not t.get("ours") and t.get("family")]
    required = sources[0] if sources else (loose[-1] if loose else None)
    files = licence_files(sibs)
    box: dict[str, object] = {"required": (required or {}).get("licence"), "family": (required or {}).get("family"),
           "declared": declared, "files": files}
    if not required:
        box.update(verdict="cannot-tell", why="no base licence reached through the chain")
    elif required.get("family") == "other" and not required.get("licence", "").startswith("other:"):
        box.update(verdict="cannot-tell", why="base declares a bare `other` licence with no license_name")
    elif declared_fam != required.get("family"):
        box.update(verdict="fail", why="declares %r; the base requires %r" % (declared, required.get("licence")))
    elif not files:
        box.update(verdict="fail", why="%s requires a licence file (%s); none is present" %
                                     (required.get("licence"), ", ".join(required_files(required.get("family"))) or "LICENSE"))
    elif required.get("family") == "qwen-community-1.0" and not re.search(r"qwen community|qwen-community", readme, re.I):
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
    if "model.json.lock" in sibs:
        try:
            lock = json.loads(hf.text(repo, "model.json.lock"))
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
        except (urllib.error.HTTPError, ValueError):
            r["notes"].append("model.json.lock present but unreadable")
    recipe = bool(re.search(r"llama-quantize|quantize(?:_gguf)?\.py|convert_hf_to_gguf|tensor-type", readme, re.I))
    source_sha = bool(re.search(r"source sha256|sha256[^\n]{0,40}source", readme, re.I))
    box: dict[str, object] = {"gguf_files": ggufs, "pinned": pinned, "recipe": recipe, "source_sha256": source_sha}
    if ggufs and recipe and source_sha:
        box.update(verdict="pass", why="GGUF bytes + quantizer command + source sha256")
    elif ggufs and recipe:
        box.update(verdict="fail", why="GGUF bytes + quantizer command, but no source sha256: the recipe does not say "
                                       "which bytes it quantised")
    elif pinned:
        # A Loom package does not quantise; it must name the exact bytes it reads. model.json.lock records
        # repo + revision + sha256, which is the same chain a recipe gives, one hop out.
        if len(pinned_provenance) == len(pinned) and pinned:
            box.update(verdict="pass", why="GGUF pinned by repo + revision + sha256 in model.json.lock")
        else:
            box.update(verdict="fail", why="model.json.lock pins a GGUF without repo + revision + sha256")
    elif ggufs:
        box.update(verdict="fail", why="GGUF bytes but no recorded recipe (no quantizer command, no source sha256)")
    else:
        box.update(verdict="fail", why="no .gguf in the repo and no GGUF pinned in model.json.lock")
    r["boxes"]["gguf"] = box

    # -- 4 loom card in the family ----------------------------------------------------------------------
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
        try:
            md = repo_detail(hf, m["id"])
        except urllib.error.HTTPError:
            continue
        ms = [s["rfilename"] for s in md.get("siblings") or []]
        if is_card(ms):
            cards.append({"repo": m["id"], "matched": sorted(shared),
                          "measured": bool(readme_evidence(hf.text(m["id"])).get("quality"))})
    box: dict[str, object] = {"cards": cards, "self_is_card": is_card(sibs)}
    if is_card(sibs):
        box.update(verdict="pass", why="this repo is the card")
    elif cards:
        box.update(verdict="pass", nearest=cards[0]["repo"])
    else:
        box.update(verdict="fail", why="no Loom card in the family (model.json + model.json.lock); needs `no-loom-yet`"
                                       " with a reason and a tracking issue")
    r["boxes"]["loom"] = box

    # -- 5 measured rows ---------------------------------------------------------------------------------
    ev = readme_evidence(readme)
    box: dict[str, object] = dict(ev)
    box["evidence"] = "README table: loom-card/3 has no `quality` block yet (loom-skills#1724), so the measured row lives on the card"
    if not readme:
        box.update(verdict="cannot-tell", why="README did not load")
    elif ev["quality"] and ev["speed"]:
        box.update(verdict="pass")
    else:
        miss = []
        if not ev["quality"]:
            miss.append("quality(" + ",".join(k for k in ("kld", "top1", "reference", "quality_instrument") if not ev[k]) + ")")
        if not ev["speed"]:
            miss.append("speed(" + ",".join(k for k in ("tok_s", "decode", "prefill", "speed_instrument", "device") if not ev[k]) + ")")
        box.update(verdict="fail", why="README does not carry the measured row: missing " + " ".join(miss))
    r["boxes"]["measured"] = box

    # -- 6 sweet spot ------------------------------------------------------------------------------------
    ss = sweet_spot(readme, sibs)
    box: dict[str, object] = dict(ss)
    box["verdict"] = {"measured": "pass", "declared-speed-first": "pass", "declared-quality-first": "pass"}.get(
        ss["verdict"], "fail")
    if box["verdict"] == "fail":
        box["why"] = {"unmeasured": "no neighbour ladder on one reference",
                      "ladder-no-criterion": "a ladder with no named selection rule",
                      "ladder-no-both-sides": "the pick is at an end of the ladder, so one neighbour is missing",
                      "prose-only": "neighbours named in prose, not a table row with its own instrument",
                      "pick-not-published": "the ladder's pick is not a file this repo publishes"}.get(
                          ss["verdict"], "sweet spot not shown")
        box["refusal"] = "sweet-spot-unmeasured"
    r["boxes"]["sweet_spot"] = box

    r["ok"] = all(b.get("verdict") == "pass" for b in r["boxes"].values())
    r["untold"] = any(b.get("verdict") == "cannot-tell" for b in r["boxes"].values())
    return r


def report(results, out=sys.stdout):
    w = max([len(r["repo"]) for r in results] + [4])
    print("%-*s  %-6s %-6s %-6s %-6s %-6s %-6s" % (w, "repo", "lic", "base", "gguf", "loom", "rows", "sweet"), file=out)
    tag = {"pass": "ok", "fail": "FAIL", "cannot-tell": "?"}
    for r in results:
        b = r["boxes"]
        print("%-*s  %-6s %-6s %-6s %-6s %-6s %-6s" % (
            w, r["repo"], tag[b["licence"]["verdict"]], tag[b["base_model"]["verdict"]], tag[b["gguf"]["verdict"]],
            tag[b["loom"]["verdict"]], tag[b["measured"]["verdict"]], tag[b["sweet_spot"]["verdict"]]), file=out)
    print("", file=out)
    for r in results:
        rev = (r.get("revision") or "")[:12]
        print(("PASS  " if r["ok"] else "FAIL  ") + r["repo"] + ("  @ " + rev if rev else ""), file=out)
        for name in ("licence", "base_model", "gguf", "loom", "measured", "sweet_spot"):
            b = r["boxes"][name]
            if b.get("verdict") == "pass":
                continue
            print("      %-10s %-11s %s" % (name, b.get("verdict"), b.get("why", "")), file=out)
        if r.get("notes"):
            for n in r["notes"]:
                print("      note       " + n, file=out)
    bad = [r for r in results if not r["ok"]]
    print("%d repo(s), %d pass, %d fail" % (len(results), len(results) - len(bad), len(bad)), file=out)
    return 0 if not bad else (2 if all(r.get("untold") for r in bad) else 1)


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
| Same top-1 | 93.6 % |
llama-perplexity --kl-divergence against a BF16 reference, gfx1151, CPU only.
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
        def __init__(self, models):
            self.models = models

        def json(self, path):
            if path.startswith("/?"):
                return [{"id": k} for k in self.models]
            repo = urllib.parse.unquote(path.split("?")[0].lstrip("/"))
            if repo not in self.models:
                raise urllib.error.HTTPError(repo, 404, "not found", {}, None)
            return self.models[repo]

        def text(self, repo, path="README.md"):
            if repo not in self.models:
                raise urllib.error.HTTPError(repo, 404, "not found", {}, None)
            return self.models[repo].get("__readme", GGUF_README)

    def model(lic, base, sibs, readme=GGUF_README, name=None):
        m = {"id": "x", "cardData": card(lic, name, base), "siblings": [{"rfilename": s} for s in sibs]}
        m["__readme"] = readme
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
    ok(good["boxes"]["gguf"]["verdict"] == "pass", "gguf + recipe passes: %s" % good["boxes"]["gguf"])
    ok(good["boxes"]["loom"]["verdict"] == "pass" and good["boxes"]["loom"]["nearest"] == "1bit-MONSTER/Qwen3.8-27B-loom",
       "card in the family is found: %s" % good["boxes"]["loom"])
    ok(good["boxes"]["measured"]["verdict"] == "pass", "quality + speed rows pass: %s" % good["boxes"]["measured"])
    ok(good["boxes"]["measured"]["sweep"], "2k/32k/4-stream/MTP sweep seen")
    ok(good["boxes"]["sweet_spot"]["verdict"] == "pass", "ladder + criterion passes: %s" % good["boxes"]["sweet_spot"])
    ok(good["ok"], "the good repo passes every box")

    nolic = check(hf, "1bit-MONSTER/Qwen3.8-27B-NOLIC", "1bit-MONSTER")
    ok(nolic["boxes"]["licence"]["verdict"] == "fail", "apache base with no LICENSE fails licence")
    ok("requires a licence file" in nolic["boxes"]["licence"]["why"], "the reason names the file")
    mis = check(hf, "1bit-MONSTER/Qwen3.8-27B-MISLIC", "1bit-MONSTER")
    ok(mis["boxes"]["licence"]["verdict"] == "fail", "declaring mit for an apache base fails")

    card_repo = check(hf, "1bit-MONSTER/Qwen3.8-27B-loom", "1bit-MONSTER")
    ok(card_repo["boxes"]["loom"]["verdict"] == "pass" and card_repo["boxes"]["loom"].get("why") == "this repo is the card",
       "a card repo is its own Loom evidence")
    ok(card_repo["boxes"]["gguf"]["verdict"] == "fail", "a card repo with no gguf and no lock does not pass gguf")

    noc = check(hf, "1bit-MONSTER/Qwen3.8-27B-NORECIPE", "1bit-MONSTER")
    ok(noc["boxes"]["gguf"]["verdict"] == "fail", "bytes with no recipe fail gguf")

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

    speed = GGUF_README + "\nThis is a speed experiment, not a quality pick.\n"
    base["1bit-MONSTER/Qwen3.8-27B-SPEED"] = model("apache-2.0", ["Qwen/Qwen3.8-27B"], ["README.md", "LICENSE", "M-Q4_K_M.gguf"], speed)
    sp = check(hf, "1bit-MONSTER/Qwen3.8-27B-SPEED", "1bit-MONSTER")
    ok(sp["boxes"]["sweet_spot"]["verdict"] == "pass", "a declared speed-first pick passes box 6")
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

    for f in fails:
        print("FAIL:", f)
    print("hf_release_check self-test: %d checks, %d failed" % (len(arms), len(fails)))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repos", nargs="*", help="HF repo ids, e.g. 1bit-MONSTER/Qwen3.8-27B-UD-Q4_K_XL-MTP")
    ap.add_argument("--check", action="store_true", help="run the gate (the default when repos are given)")
    ap.add_argument("--org", default="1bit-MONSTER", help="our org; a card is looked for here (default 1bit-MONSTER)")
    ap.add_argument("--json", action="store_true", help="machine-readable report")
    ap.add_argument("--verbose", action="store_true", help="print every box, not just the failures")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.repos:
        ap.error("name at least one repo id (or --self-test)")
    hf = HF()
    if not hf.token:
        print("hf_release_check: no HF_TOKEN/HUGGING_FACE_HUB_TOKEN and no `hf auth login` token; reads would be "
              "anonymous and rate-limited, so this is cannot-tell rather than a pass", file=sys.stderr)
        return 2
    results = []
    try:
        for repo in a.repos:
            results.append(check(hf, repo, a.org))
    except urllib.error.HTTPError as e:
        print("hf_release_check: HF answered HTTP %d for %s -- cannot tell, not a pass" %
              (e.code, e.filename or "a repo"), file=sys.stderr)
        return 2
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        print("hf_release_check: cannot reach HF (%s) -- cannot tell, not a pass" % type(e).__name__, file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps({"repos": results}, indent=1, ensure_ascii=False))
    else:
        rc = report(results)
        if a.verbose:
            for r in results:
                print("\n" + r["repo"])
                print(json.dumps({k: v for k, v in r["boxes"].items()}, indent=1, ensure_ascii=False))
        return rc
    return 0 if all(r["ok"] for r in results) else (2 if all(r.get("untold") for r in results) else 1)


if __name__ == "__main__":
    sys.exit(main())