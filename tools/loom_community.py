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
"""registry/loom-community.json: every Loom package published on Hugging Face that our pinned hrx-loom can load.

Loom packages (`model.json` + `program/*.loom` + `model.json.lock`, built by AMD's loom-skills kit) are published by
loom-fun, its staging and draft orgs, its contributors, and anyone else who tags a repo `loom-serve`/`hrx-loom`. This
tool turns that set into registry entries without hand-editing hundreds of rows:

  1. --fetch DIR      list the repos (HF API, public data, no token) and fetch ONLY the four small metadata files of
                      each package at its current commit: model.json, model.json.lock, llm_config.json, info.json;
                      then hash every repo file model.json names (programs, their data, tokenizers), streamed, unless
                      the lock or the previous registry at the same commit already pins it. No weights. Writes
                      DIR/listing.json and DIR/meta/<owner>__<repo>.json.
  2. --build DIR      offline: filter to packages our engine can load (below), and write one entry per package with
                      `source: community`, the repo pinned at its commit, the checkpoint pinned by sha256 + size (from
                      the package's own lock), the card and weights licences, the card's recorded numbers, and a gate
                      status. Everything else is listed under `excluded` with the reason.
  3. --check          offline: shape, pins and gate rules of the committed file (ctest).

An entry is DATA, not a route. config/loom-routes.json still decides what `1bit serve` sends to loom-serve, and a
community entry reaches it only through the gate in batches (engine#3741, the engine#3158 A/B). Gate status:
  untested    imported, never gated here (the default; also after the package moved to a new commit)
  gate-pass   a config/loom-routes.json entry serves this card's checkpoint (sha256 + size), and the card's repo AND
              commit are the ones os/v3/puppy/loom-cards.pin pins for the route's card (the gated revision), or a batch
              recorded a pass for this exact repo commit (kept across rebuilds while the commit is unchanged)
  gate-fail   a batch recorded a fail for this exact repo commit; `gate.link` says where
A rebuild keeps `gate` from the previous file only while repo AND revision are unchanged, the recorded measurements of
a routed entry included (engine#3890). A route's card is gated at ONE revision, its pin: when upstream republishes it,
the entry stays pinned at the gated revision (fetched and built from that commit), keeps its gate record, and names the
new commit as `current` ("routed at <rev>; current <rev> untested"). The new commit is never gate-pass until it is
gated and the pin moves to it. Same-named copies elsewhere (a staging mirror) are `also_routed_as`, never gate-pass.

Loadable (`--build` keeps it) when all hold:
  - it is a Loom package (model.json + at least one program/*.loom + model.json.lock with a sha256 for every file);
  - its llm_config.json pins an hrx-loom version the config/loom.config pin loads (LOADS), or, unpinned, the card
    records a measurement on one;
  - it targets gfx1151 (Strix Halo): `strix-halo` in the card's devices, or the repo is tagged `strix-halo`;
  - its checkpoint origin is a Hugging Face repo pinned at a 40-hex revision, and so is its drafter, if it has one;
  - every repo file it installs is pinned (`card_files`: path, sha256, size), with `card_json`, the canonical sha256
    of model.json and model.json.lock as loom-fetch installs them for the preset. Serve verifies the whole installed
    card directory against these on fetch and on every start, and refuses a changed, extra or missing file
    (engine#3843 review: the package lock alone leaves model.json and the programs, what loom-serve runs, unpinned).
Licences: `licence.card` is the package repo's licence (the Loom programs), `licence.weights` the model's (from the
card's info.json, else the checkpoint repo is unknown). A licence outside PERMISSIVE marks the entry `licence.flag`;
flagged entries are never a default route: --check refuses a flagged entry at gate-pass, and a route to a flagged
card, without `licence.owner_ack`. Owner 12-05: every entry, flagged or not, is servable behind the user's explicit
opt-in (`1bit serve --allow-untested`), after the user accepts each distinct non-permissive licence once
(`1bit models accept-licence`). `licence.link` is where the weights licence is stated, `licence.noncommercial` marks
non-commercial terms, and a missing weights licence is shown as "licence not stated by the publisher".

Usage:
  loom_community.py --fetch DIR [--owners a,b] [--tags loom-serve,hrx-loom] [--cards-pin os/v3/puppy/loom-cards.pin]
  loom_community.py --build DIR [-o registry/loom-community.json] [--summary] [--cards-pin ...]
  loom_community.py --check [--registry registry/loom-community.json] [--routes config/loom-routes.json] [--cards-pin ...]
  loom_community.py --self-test
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SHA40 = re.compile(r"^[0-9a-f]{40}$")
SHA64 = re.compile(r"^[0-9a-f]{64}$")
GATES = ("untested", "gate-pass", "gate-fail")
# Orgs that publish Loom packages (loom-fun and its staging/draft orgs), ours, and loom-fun's public members.
OWNERS = ("loom-fun", "loom-fun-staging", "loom-draft", "1bit-MONSTER",
          "sawansri", "dhndhn", "ilintar", "jeremyfowers", "ramkrishna2910", "bconsolvo", "benvanik")
TAGS = ("loom-serve", "hrx-loom")
GROUPS = {"loom-fun": "loom-fun", "loom-fun-staging": "loom-fun-staging", "loom-draft": "loom-draft",
          "1bit-MONSTER": "ours"}
# Licences a user may run and redistribute without terms beyond attribution. Anything else is flagged, not dropped.
PERMISSIVE = ("apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0", "cc0-1.0", "unlicense", "isc")
# Card SDKs (a package's llm_config.json `sdk.hrx_loom`, the SDK it was built and gated with) that each engine pin of
# hrx-loom is recorded to load. 0.3.0 -> 0.2.0: config/loom.config records the 0.2.0-built cards re-checked on 0.3.0
# (Qwen2.5-Coder-1.5B/-7B through `1bit serve --loom-routes`, engine#3158; the Inkling-2-Mini card, issuecomment-7216723223),
# and those routes' cards still pin 0.2.0. Loading is not the gate: every imported entry is still `untested` until gated.
LOADS = {"0.3.0": ("0.2.0", "0.3.0")}
META_FILES = ("model.json", "model.json.lock", "llm_config.json", "info.json")
API = "https://huggingface.co/api/models"
UA = {"User-Agent": "1bit-engine-loom-community/1"}
# The route cards' gated revisions: `card <directory name> <hf repo> <40-hex revision>` (what the image installs and
# what a route's card is gated at, engine#3890).
CARDS_PIN = os.path.join(ROOT, "os", "v3", "puppy", "loom-cards.pin")


def read_cards_pin(path):
    """{card directory name: (hf repo, revision)} from loom-cards.pin; {} when there is no file."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path) as fh:
        for line in fh:
            f = line.split()
            if len(f) == 4 and f[0] == "card" and SHA40.match(f[3]):
                out[f[1]] = (f[2], f[3])
    return out


def moved_note(rev, cur):
    return f"routed at {rev[:8]}; current {cur[:8]} untested"


# ---------------------------------------------------------------- fetch (network, metadata only)

def _get(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                return None
            time.sleep((20 if e.code == 429 else 2) * (i + 1))
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(2 * (i + 1))
    return None


def _list(query):
    b = _get(f"{API}?{query}&limit=1000&full=true&cardData=true")
    if b is None:  # a partial listing would silently drop entries: fail the import instead
        raise SystemExit(f"HF listing failed: {query}")
    out = json.loads(b)
    if len(out) >= 1000:  # the API pages past 1000; this tool does not, so say so rather than truncate
        raise SystemExit(f"HF listing hit the 1000-row page limit: {query} (add paging)")
    return out


def _sha_url(url, tries=6):
    """(sha256, size) of one file, streamed; None when it cannot be read."""
    for i in range(tries):
        try:
            h, n = hashlib.sha256(), 0
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    h.update(b)
                    n += len(b)
            return h.hexdigest(), n
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                return None
            time.sleep((20 if e.code == 429 else 2) * (i + 1))
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(2 * (i + 1))
    return None


def card_file_paths(mj, tree):
    """Every repo file the card's model.json names (programs, their data, tokenizers): the files loom-fetch installs
    from the package repo itself. `tree` = the repo's file paths at the pinned commit."""
    out = set()

    def walk(x):
        if isinstance(x, str):
            if x in tree:
                out.add(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk({k: v for k, v in (mj or {}).items() if k != "origins"})
    return sorted(out)


def fetch_card_files(repo, rev, mj, lock, known=None):
    """{path: [sha256, size]} for every repo file the card's model.json names, at the pinned commit. Sizes come from the
    tree; the sha256 from the lock when it pins the file, from `known` (the previous registry at the same commit), else
    by streaming the file once. None when the tree cannot be read or a file cannot be hashed."""
    b = _get(f"{API}/{repo}/tree/{rev}?recursive=true")
    try:
        tree = {f["path"]: f.get("size") for f in json.loads(b) if f.get("type") == "file"} if b else None
    except ValueError:
        tree = None
    if tree is None:
        return None
    locked = {f.get("origin"): (f.get("sha256"), f.get("size")) for f in (lock or {}).get("files") or []}
    out = {}
    for path in card_file_paths(mj, tree):
        if path in locked and SHA64.match(str(locked[path][0])):
            out[path] = [locked[path][0], locked[path][1]]
        elif known and path in known and known[path][1] == tree[path]:
            out[path] = list(known[path])
        else:
            got = _sha_url(f"https://huggingface.co/{repo}/resolve/{rev}/{path}")
            if not got or got[1] != tree[path]:
                return None
            out[path] = [got[0], got[1]]
    return out


def gated_refresh(cks, want):
    """The checkpoint keys to (re)query: new ones, and cached ones that never recorded `gated` (an older census)."""
    return sorted(k for k in want if k not in cks or "gated" not in cks[k] or not cks[k].get("found"))


def fetch(outdir, owners=OWNERS, tags=TAGS, workers=6, previous=None, pins=None):
    prev = {(e["id"], e["revision"]): {p: [h, n] for p, h, n in e.get("card_files") or []}
            for e in (previous or {}).get("entries") or []}
    listing = {}
    for o in owners:
        for m in _list(f"author={o}"):
            listing.setdefault(m["id"], m)
    for t in tags:
        for m in _list(f"filter={t}"):
            listing.setdefault(m["id"], m)
    os.makedirs(os.path.join(outdir, "meta"), exist_ok=True)
    keep = ("id", "sha", "lastModified", "tags", "cardData", "siblings", "private", "gated")
    slim = [{k: m.get(k) for k in keep} for m in sorted(listing.values(), key=lambda m: m["id"])]
    for m in slim:
        m["siblings"] = [s["rfilename"] for s in m.get("siblings") or []]
    with open(os.path.join(outdir, "listing.json"), "w") as fh:
        json.dump(slim, fh, indent=0)

    def one(m, at=None):
        if not is_package_files(m["siblings"]) or not m.get("sha"):
            return
        path = os.path.join(outdir, "meta", m["id"].replace("/", "__") + (f"@{m['sha']}" if at else "") + ".json")
        if os.path.exists(path):
            with open(path) as fh:
                old = json.load(fh)
                if old.get("_sha") == m["sha"] and old.get("_files") is not None:
                    return
        data = {"_sha": m["sha"]}
        if at:
            data["_listing"] = at  # the repo's tags, card data and file list at that commit
        for f in META_FILES:
            b = _get(f"https://huggingface.co/{m['id']}/resolve/{m['sha']}/{f}")
            try:
                data[f] = json.loads(b) if b else None
            except ValueError:
                data[f] = None
        # every repo file the card installs, pinned by sha256 + size (engine#3843 review: model.json and the programs
        # are what loom-serve executes, and the package lock does not cover them)
        data["_files"] = fetch_card_files(m["id"], m["sha"], data.get("model.json"), data.get("model.json.lock"),
                                          prev.get((m["id"], m["sha"])))
        with open(path, "w") as fh:
            json.dump(data, fh)

    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, slim))

    # engine#3890: a route card upstream republished is still served (and gated) at its pinned commit, so its entry is
    # built from that commit: fetch the same metadata there, as meta/<owner>__<repo>@<rev>.json
    by_id = {m["id"]: m for m in slim}
    for repo, rev in sorted(set((pins or {}).values())):
        m = by_id.get(repo)
        if not m or m.get("sha") == rev:
            continue
        b = _get(f"{API}/{repo}/revision/{rev}")
        try:
            d = json.loads(b) if b else None
        except ValueError:
            d = None
        if not d:
            continue  # --build then leaves the route without a gate-pass entry, and --check says so
        at = {k: d.get(k) for k in ("tags", "cardData", "private", "gated")}
        at["siblings"] = [s["rfilename"] for s in d.get("siblings") or []]
        one(dict(m, sha=rev, siblings=at["siblings"]), at)

    # The weights licence: the checkpoint repo's card at the commit the package pins (one small API call per repo@rev).
    ck_path = os.path.join(outdir, "checkpoints.json")
    cks = {}
    if os.path.exists(ck_path):
        with open(ck_path) as fh:
            cks = json.load(fh)
    want = set()
    for mp in [os.path.join(outdir, "meta", m["id"].replace("/", "__") + ".json") for m in slim] + \
            [os.path.join(outdir, "meta", r.replace("/", "__") + f"@{v}.json") for r, v in set((pins or {}).values())]:
        if os.path.exists(mp):
            with open(mp) as fh:
                meta = json.load(fh)
            ck = checkpoint_of(meta.get("model.json"), meta.get("model.json.lock"))
            if ck and ck["repo"] and ck["revision"]:
                want.add(f"{ck['repo']}@{ck['revision']}")

    def card(key):
        repo, _, rev = key.partition("@")
        b = _get(f"{API}/{repo}/revision/{rev}")
        try:
            d = json.loads(b) if b else {}
        except ValueError:
            d = {}
        return key, {"licence": norm_licence(d.get("cardData")), "gated": d.get("gated"), "found": bool(b)}

    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for k, v in ex.map(card, gated_refresh(cks, want)):
            cks[k] = v
    with open(ck_path, "w") as fh:
        json.dump(cks, fh, indent=0, sort_keys=True)
    return len(slim)


# ---------------------------------------------------------------- build (offline)

def is_package_files(sibs):
    return "model.json" in sibs and any(s.startswith("program/") and s.endswith(".loom") for s in sibs)


def pinned_sdk(config_path):
    with open(config_path) as fh:
        for line in fh:
            if line.startswith("version="):
                return line.split("=", 1)[1].strip()
    raise SystemExit(f"{config_path}: no version= line")


def norm_licence(cd):
    if not isinstance(cd, dict):
        return None
    lic = cd.get("license")
    if isinstance(lic, list):
        lic = lic[0] if lic else None
    if lic == "other" and cd.get("license_name"):
        return "other:" + cd["license_name"]
    return lic or None


def checkpoint_of(mj, lock):
    """The main text checkpoint: (repo, revision, file, sha256, size) from model.json + model.json.lock."""
    origins = (lock or {}).get("origins") or {}
    model_files = []
    for v in ((mj or {}).get("variants") or {}).values():
        for s in (v.get("services") or {}).values():
            for f in ((s.get("parameters") or {}).get("model") or {}).get("files") or []:
                if f.get("origin"):
                    model_files.append(f["origin"])
    by_origin = {f.get("origin"): f for f in (lock or {}).get("files") or []}
    for o in model_files:
        if not o.startswith("@") or o not in by_origin:
            continue
        name, _, path = o[1:].partition("/")
        org = origins.get(name) or {}
        req = org.get("requested") or {}
        rev = (org.get("resolved") or {}).get("revision") or req.get("revision")
        if req.get("kind", "hf") != "hf":
            continue
        f = by_origin[o]
        return {"origin": name, "repo": req.get("repository"), "revision": rev, "file": path,
                "sha256": f.get("sha256"), "size": f.get("size")}
    return None


def origin_pin(lock, name):
    """Every lock file of origin `name` pinned: {repo, revision, file, sha256, size}, or None when the lock does not pin it."""
    org = ((lock or {}).get("origins") or {}).get(name) or {}
    req = org.get("requested") or {}
    rev = (org.get("resolved") or {}).get("revision") or req.get("revision")
    files = [f for f in (lock or {}).get("files") or [] if str(f.get("origin", "")).startswith("@" + name + "/")]
    if req.get("kind", "hf") != "hf" or not files or not SHA40.match(str(rev or "")):
        return None
    f = files[0]
    return {"repo": req.get("repository"), "revision": rev, "file": f["origin"].split("/", 1)[1],
            "sha256": f.get("sha256"), "size": f.get("size")}


def safe_rel(path):
    """A relative path that stays inside its directory: no absolute path, backslash, empty, '.' or '..' component."""
    return (isinstance(path, str) and bool(path) and not path.startswith("/") and "\\" not in path
            and all(c not in ("", ".", "..") for c in path.split("/")))


def canonical_sha(doc):
    """sha256 of a JSON document in canonical form (sorted keys, no whitespace, UTF-8): what serve recomputes from the
    installed card (app/loom_community.h `canonical_sha`), so the two must serialise alike."""
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def _strings(x, out):
    if isinstance(x, str):
        out.add(x)
    elif isinstance(x, dict):
        for v in x.values():
            _strings(v, out)
    elif isinstance(x, list):
        for v in x:
            _strings(v, out)
    return out


def installed_model_json(mj, preset):
    """model.json as loom-fetch 0.3.0 installs it for `preset` (measured on strixhalo, engine#3843 review), its document
    origins undone: only that preset, its program set, its service, and its variant with only that service (whose
    program list keeps only that set)."""
    m = json.loads(json.dumps(mj))
    p = m["presets"][preset]
    m["presets"] = {preset: p}
    ps, svc, var = p.get("programs"), p.get("service"), p.get("variant")
    if isinstance(m.get("programs"), dict) and ps in m["programs"]:
        m["programs"] = {ps: m["programs"][ps]}
    if isinstance(m.get("services"), dict) and svc in m["services"]:
        m["services"] = {svc: m["services"][svc]}
    if isinstance(m.get("variants"), dict) and var in m["variants"]:
        v = m["variants"][var]
        if isinstance(v.get("services"), dict) and svc in v["services"]:
            v["services"] = {svc: v["services"][svc]}
            s = v["services"][svc]
            if isinstance(s, dict) and isinstance(s.get("programs"), list):
                s["programs"] = [x for x in s["programs"] if x == ps]
        m["variants"] = {var: v}
    return m


def installed_card_json(mj, lock, preset):
    """{"model.json": sha, "model.json.lock": sha}: the canonical sha256 of the two documents as loom-fetch installs
    them for `preset`, with its document-origin rewrite undone (serve undoes it the same way before comparing): the
    pruned model.json (installed_model_json), and the lock keeping only the files that model.json still names, sorted
    by origin."""
    m = installed_model_json(mj, preset)
    used = _strings(m, set())
    lk = json.loads(json.dumps(lock))
    lk["files"] = sorted((f for f in lk.get("files") or [] if f.get("origin") in used), key=lambda f: str(f.get("origin")))
    return {"model.json": canonical_sha(m), "model.json.lock": canonical_sha(lk)}


NONCOMMERCIAL = re.compile(r"(-nc\b|-nc-|noncommercial|non-commercial|research|polyform-strict|polyform-noncommercial|"
                           r"\bmrl\b|creativeml)", re.I)


def noncommercial(lic):
    """Terms that forbid commercial use: CC-BY-NC*, research-only licences, PolyForm Strict/Noncommercial, Mistral MRL."""
    return bool(lic) and bool(NONCOMMERCIAL.search(lic))


def quant_of(name):
    m = re.search(r"(UD-)?(IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_K(?:_XL|_L|_M|_S)?|Q[2-8]_[01]|TQ[12]_0|MXFP4(?:_MOE)?|"
                  r"NVFP4|BF16|F16|F32)", name or "", re.I)
    return m.group(0).upper() if m else None


def card_evidence(info):
    devs = (info or {}).get("devices") or {}
    sh = devs.get("strix-halo") or {}
    gates = sh.get("gates") or {}
    st = [v.get("status") for v in gates.values() if isinstance(v, dict)]
    ev = {"gates_pass": st.count("pass"), "gates_fail": st.count("fail")} if st else {}
    sess = (sh.get("performance") or {}).get("sessions") or []
    if sess:
        dec = (sess[-1].get("metrics") or {}).get("decode") or {}
        if isinstance(dec.get("loom"), (int, float)):
            ev["decode_tok_s"] = dec["loom"]
        if isinstance(dec.get("baseline"), (int, float)):
            ev["llamacpp_decode_tok_s"] = dec["baseline"]
        ev["date"] = sess[-1].get("date")
    return ev


def card_sdks(info):
    out = set()
    for s in ((info or {}).get("sources") or {}).values():
        h = s.get("hrx_loom") if isinstance(s, dict) else None
        if isinstance(h, dict):
            h = h.get("hrx_loom")
        if isinstance(h, str) and h:
            out.add(h)
    return sorted(out)


def classify(m, meta, sdk, checkpoints=None):
    """-> (entry, None) or (None, reason)."""
    if not is_package_files(m.get("siblings") or []):
        return None, "not a Loom package"
    if not meta:
        return None, "metadata not fetched"
    mj, lock, lc, info = (meta.get(f) for f in META_FILES)
    if not mj or not lock:
        return None, "no model.json/model.json.lock"
    files = lock.get("files") or []
    if not files or any(not SHA64.match(str(f.get("sha256") or "")) for f in files):
        return None, "lock without a sha256 for every file"
    rev = m.get("sha") or ""
    if not SHA40.match(rev):
        return None, "repo revision not a commit"
    pin = ((lc or {}).get("sdk") or {}).get("hrx_loom") if isinstance((lc or {}).get("sdk"), dict) else None
    loads = LOADS.get(sdk, (sdk,))
    if pin and pin not in loads:
        return None, f"sdk {pin} (engine pins {sdk}, loads {'/'.join(loads)})"
    if not pin:
        ok = [v for v in card_sdks(info) if v in loads]
        if not ok:
            return None, f"no sdk pin and no measurement on {'/'.join(loads)}"
        pin = ok[-1]
    devs = (info or {}).get("devices") or {}
    tags = m.get("tags") or []
    sh = devs.get("strix-halo")
    if isinstance(sh, dict) and (sh.get("gates") or sh.get("performance")):
        gfx = "measured"
    elif "strix-halo" in devs or "strix-halo" in tags:
        gfx = "listed"
    else:
        return None, "not built for gfx1151 (strix-halo)"
    ck = checkpoint_of(mj, lock)
    if not ck or not ck["repo"] or not SHA40.match(str(ck["revision"] or "")) or not isinstance(ck["size"], int):
        return None, "checkpoint not pinned (hf repo + commit + size)"
    drafter = None
    if "drafter" in (mj.get("origins") or {}):
        drafter = origin_pin(lock, "drafter")
        if not drafter or not drafter["repo"]:
            return None, "drafter not pinned (hf repo + commit + sha256 in the lock)"
    presets = sorted((mj.get("presets") or {}).keys())
    if not safe_rel(ck["file"]) or (drafter and not safe_rel(drafter["file"])):
        return None, "checkpoint or drafter file name is not a plain relative path"
    preset = "chat" if "chat" in presets else (presets[0] if presets else None)
    if not preset:
        return None, "no preset"
    cf = meta.get("_files")
    if cf is None:
        return None, "card files not pinned (tree or a file could not be read at the commit)"
    if any(p.endswith(".xz") for p in cf):
        return None, "compressed programs: loom-fetch unpacks them, so the installed bytes are not the repo's"
    # what loom-fetch installs for the preset: the files its pruned model.json names (_files pins every file any
    # preset names)
    cf = {p: cf[p] for p in card_file_paths(installed_model_json(mj, preset), set(cf))}
    if not any(p.startswith("program/") and p.endswith(".loom") for p in cf):
        return None, "card names no program/*.loom file"
    if any(not safe_rel(p) for p in cf):
        return None, "card file path is not a plain relative path"
    card_lic = norm_licence(m.get("cardData"))
    w_lic = ((info or {}).get("card") or {}).get("license")
    if not w_lic:
        w_lic = ((checkpoints or {}).get(f"{ck['repo']}@{ck['revision']}") or {}).get("licence")
    flag = [x for x in (("card", card_lic), ("weights", w_lic)) if (x[1] or "").lower() not in PERMISSIVE]
    owner = m["id"].split("/")[0]
    e = {
        "id": m["id"],
        "source": "community",
        "group": GROUPS.get(owner, "contributor" if owner in OWNERS else "community"),
        "revision": rev,
        "sdk": pin,
        "arch": (lc or {}).get("arch"),
        "model": (mj.get("model") or {}).get("id"),
        "checkpoint": ck,
        "quant": quant_of(ck["file"]),
        "drafter": drafter,
        # every file the package's lock pins, [origin, sha256, size]: serve verifies a fetched card against these
        "lock": [[f.get("origin"), f.get("sha256"), f.get("size")] for f in files],
        "bytes": sum(int(f.get("size") or 0) for f in files),
        # every repo file the installed card holds, [path, sha256, size], and the canonical sha256 of model.json and
        # model.json.lock as installed for `preset`: serve refuses an installed card with any other, extra or missing file
        "card_files": [[p, h, n] for p, (h, n) in sorted(cf.items())],
        "card_json": installed_card_json(mj, lock, preset),
        "preset": preset,
        "presets": presets,
        "gfx1151": gfx,
        "licence": {"card": card_lic, "weights": w_lic},
        "evidence": card_evidence(info),
        "gate": {"status": "untested", "link": None},
    }
    e["licence"]["link"] = f"https://huggingface.co/{ck['repo']}/blob/{ck['revision']}/README.md"
    e["licence"]["noncommercial"] = noncommercial(w_lic) or noncommercial(card_lic)
    if not w_lic:
        e["licence"]["weights_note"] = "licence not stated by the publisher"
    gated = ((checkpoints or {}).get(f"{ck['repo']}@{ck['revision']}") or {}).get("gated")
    if gated:
        ck["gated"] = gated  # the weights need the user's own HF login; 1bit never proxies or mirrors them
    if flag:
        e["licence"]["flag"] = "; ".join(f"{k} licence {v or 'missing'} is not in PERMISSIVE" for k, v in flag)
    return e, None


def routed(routes_doc):
    """(sha256, size) -> list of (route id, card name, gate) from config/loom-routes.json."""
    out = {}
    for r in (routes_doc or {}).get("routes") or []:
        mt = r.get("match") or {}
        out.setdefault((mt.get("gguf_sha256"), mt.get("gguf_size")), []).append(
            (r.get("id"), os.path.basename(str(r.get("card") or "").rstrip("/")), r.get("gate")))
    return out


def first_link(text):
    m = re.search(r"https?://\S+", text or "")
    return m.group(0).rstrip(")(,;") if m else (text or None)


def build(listing, metas, sdk, routes_doc, previous, checkpoints=None, pins=None):
    """`pins` = read_cards_pin(): {route card name: (repo, gated revision)}. A route makes an entry gate-pass only when
    the entry IS that repo at that revision (engine#3890); a route card with no pin makes nothing gate-pass."""
    prev = {(e["id"], e["revision"]): e for e in (previous or {}).get("entries") or []}
    pins = pins or {}
    pinned = {repo: rev for repo, rev in pins.values()}
    by_ck = routed(routes_doc)
    entries, excluded = [], []
    for m in sorted(listing, key=lambda m: m["id"]):
        e, why = classify(m, metas.get(m["id"]), sdk, checkpoints)
        cur = m.get("sha") or ""
        rev = pinned.get(m["id"])
        if rev and rev != cur:
            # upstream moved a route's card: the entry stays at the gated revision, built from that commit's metadata
            at = metas.get(f"{m['id']}@{rev}")
            if at:
                pe, pwhy = classify(dict(m, **(at.get("_listing") or {}), id=m["id"], sha=rev), at, sdk, checkpoints)
            else:
                pe, pwhy = None, "metadata of the routed revision was not fetched"
            if pe:
                pe["current"] = {"revision": cur, "gate": "untested", "note": moved_note(rev, cur)}
                if not e:
                    pe["current"]["excluded"] = why
                e, why = pe, None
            elif e:
                e["routed"] = {"revision": rev, "note": moved_note(rev, cur) + f" ({pwhy})"}
        if not e:
            if m["id"].split("/")[0] in OWNERS or why != "not a Loom package":
                excluded.append([m["id"], why])
            continue
        ck = e["checkpoint"]
        old = prev.get((e["id"], e["revision"]))
        og = (old or {}).get("gate") or {}
        for rid, card, gate in by_ck.get((ck["sha256"], ck["size"]), []):
            # Route cards are named, not owned, and are gated at ONE repo commit: the card's pin. Only the entry that is
            # that repo at that commit is gate-pass, keeping the gate record (measurements, reference, notes) the
            # previous file holds for it; a same-named copy elsewhere (a staging mirror), or the card at another
            # commit, is only `also_routed_as`.
            if card == e["id"].split("/")[1] and pins.get(card) == (e["id"], e["revision"]):
                kept = {k: v for k, v in og.items() if k not in ("status", "link", "route")} if og.get("route") == rid else {}
                e["gate"] = {"status": "gate-pass", "link": first_link(gate), "route": rid, **kept}
            else:
                e.setdefault("also_routed_as", []).append(rid)
        # a batch's own result (pass or fail) is kept while the commit is unchanged; a route's pass is not memory, it is
        # re-derived above from the route and the pin each build
        if e["gate"]["status"] == "untested" and og and not og.get("route"):
            e["gate"] = og
        entries.append(e)
    entries.sort(key=lambda e: e["id"])
    excluded.sort()
    return {
        "about": "Loom packages published on Hugging Face (loom-fun, loom-fun-staging, loom-draft, their contributors, "
                 "and repos tagged loom-serve/hrx-loom) that the pinned hrx-loom can load on gfx1151, one entry each, "
                 "pinned at the package commit and the checkpoint's sha256 + size. DATA, not a route: "
                 "config/loom-routes.json decides serving, after the gate in batches (engine#3741, engine#3158). "
                 "Built and checked by tools/loom_community.py; docs/loom-route.md \"Community packages\".",
        "sdk": sdk,
        "loads": list(LOADS.get(sdk, (sdk,))),
        "entries": entries,
        "excluded": excluded,
    }


def dumps(doc):
    """One entry per line: a census diff shows exactly the packages that moved."""
    head = {k: v for k, v in doc.items() if k not in ("entries", "excluded")}
    out = json.dumps(head, indent=1)[:-2] + ',\n "entries": [\n'
    out += ",\n".join("  " + json.dumps(e, separators=(",", ":")) for e in doc["entries"])
    out += '\n ],\n "excluded": [\n'
    out += ",\n".join("  " + json.dumps(x) for x in doc["excluded"])
    return out + "\n ]\n}\n"


def load_dir(d):
    with open(os.path.join(d, "listing.json")) as fh:
        listing = json.load(fh)
    metas = {}
    md = os.path.join(d, "meta")
    if os.path.isdir(md):
        for f in os.listdir(md):
            if f.endswith(".json"):
                with open(os.path.join(md, f)) as fh:
                    metas[f[:-5].replace("__", "/", 1)] = json.load(fh)
    cks = {}
    if os.path.exists(os.path.join(d, "checkpoints.json")):
        with open(os.path.join(d, "checkpoints.json")) as fh:
            cks = json.load(fh)
    return listing, metas, cks


def summary(doc):
    from collections import Counter
    es = doc["entries"]
    lines = [f"entries {len(es)} (sdk {doc['sdk']}), excluded {len(doc['excluded'])}"]
    for k, f in (("group", lambda e: e["group"]), ("gate", lambda e: e["gate"]["status"]),
                 ("gfx1151", lambda e: e["gfx1151"]), ("licence", lambda e: "flag" if e["licence"].get("flag") else "permissive"),
                 ("evidence", lambda e: "decode measured" if "decode_tok_s" in e["evidence"] else "none"),
                 ("quant", lambda e: e["quant"]), ("arch", lambda e: e["arch"])):
        lines.append(f"{k}: " + ", ".join(f"{a} {b}" for a, b in Counter(map(f, es)).most_common(12)))
    lines.append("excluded: " + ", ".join(f"{a} {b}" for a, b in
                                          Counter(re.sub(r"\d+\.\d+\.\d+", "X", r) for _, r in doc["excluded"]).most_common()))
    return "\n".join(lines)


# ---------------------------------------------------------------- check (offline)

def check(doc, routes_doc, pins=None):
    """`pins` (read_cards_pin) given: a route's gate-pass entry must be the repo AND revision its card is pinned at."""
    errs = []
    if not isinstance(doc.get("sdk"), str):
        errs.append("sdk missing")
    seen = set()
    for e in doc.get("entries") or []:
        w = e.get("id", "?")
        if w in seen:
            errs.append(w + ": duplicate")
        seen.add(w)
        if e.get("source") != "community":
            errs.append(w + ": source must be community")
        if not SHA40.match(str(e.get("revision"))):
            errs.append(w + ": revision is not a 40-hex commit")
        ck = e.get("checkpoint") or {}
        if not SHA64.match(str(ck.get("sha256"))) or not isinstance(ck.get("size"), int) or ck.get("size", 0) <= 0:
            errs.append(w + ": checkpoint sha256/size not pinned")
        if not SHA40.match(str(ck.get("revision"))):
            errs.append(w + ": checkpoint revision is not a 40-hex commit")
        dr = e.get("drafter")
        if dr is not None and (not SHA40.match(str(dr.get("revision"))) or not SHA64.match(str(dr.get("sha256")))
                               or not isinstance(dr.get("size"), int) or not dr.get("repo")):
            errs.append(w + ": drafter not pinned by commit + sha256 + size")
        lk = e.get("lock")
        if not isinstance(lk, list) or not lk or any(
                not (isinstance(x, list) and len(x) == 3 and isinstance(x[0], str) and SHA64.match(str(x[1]))
                     and isinstance(x[2], int)) for x in lk):
            errs.append(w + ": lock must list [origin, sha256, size] for every file")
        elif ck.get("origin") and ["@%s/%s" % (ck["origin"], ck.get("file")), ck.get("sha256"), ck.get("size")] not in lk:
            errs.append(w + ": the checkpoint is not in its own lock")
        if not safe_rel(ck.get("file")):
            errs.append(w + ": checkpoint file is not a plain relative path")
        cf = e.get("card_files")
        if not isinstance(cf, list) or not cf or any(
                not (isinstance(x, list) and len(x) == 3 and safe_rel(x[0]) and SHA64.match(str(x[1]))
                     and isinstance(x[2], int)) for x in cf):
            errs.append(w + ": card_files must list [path, sha256, size] for every file the card installs")
        cj = e.get("card_json") or {}
        if not all(SHA64.match(str(cj.get(k))) for k in ("model.json", "model.json.lock")):
            errs.append(w + ": card_json must pin model.json and model.json.lock")
        if e.get("sdk") not in (doc.get("loads") or [doc.get("sdk")]):
            errs.append(w + f": card sdk {e.get('sdk')} is not one the pinned {doc.get('sdk')} loads")
        if not e.get("preset"):
            errs.append(w + ": no preset")
        g = e.get("gate") or {}
        if g.get("status") not in GATES:
            errs.append(w + f": gate status {g.get('status')!r} not in {GATES}")
        elif g["status"] != "untested" and not g.get("link"):
            errs.append(w + ": a gate result needs its link")
        lic = e.get("licence") or {}
        bad = [v for v in (lic.get("card"), lic.get("weights")) if (v or "").lower() not in PERMISSIVE]
        if bad and not lic.get("flag"):
            errs.append(w + f": licence {bad} not permissive and not flagged")
        if lic.get("flag") and g.get("status") == "gate-pass" and not lic.get("owner_ack"):
            errs.append(w + ": a flagged licence needs licence.owner_ack before it is gate-pass")
        cur = e.get("current")
        if cur is not None and (not isinstance(cur, dict) or not SHA40.match(str(cur.get("revision")))
                                or cur.get("revision") == e.get("revision") or cur.get("gate") != "untested"):
            errs.append(w + ": `current` must name upstream's newer 40-hex commit, untested")
    # A route whose card is a community package must point at THE entry that passed the gate for it (#3874 review): that
    # entry is gate-pass, names this route (gate.route), pins the checkpoint the route matches (sha256 + size), and the
    # route's gate text links the same record (its first URL == gate.link). An untested or gate-fail card, a borrowed
    # link, or another upload of the model never takes a route. Same-named copies (a staging mirror) are looked at
    # together: one of them must be the gated one.
    by_name = {}
    for e in doc.get("entries") or []:
        by_name.setdefault(e["id"].split("/")[1], []).append(e)
    for r in (routes_doc or {}).get("routes") or []:
        rid = r.get("id")
        cands = by_name.get(os.path.basename(str(r.get("card") or "").rstrip("/")))
        if not cands:
            continue
        m = r.get("match") or {}
        gated = [e for e in cands if (e.get("gate") or {}).get("status") == "gate-pass"
                 and (e.get("gate") or {}).get("route") == rid]
        if not gated:
            states = ", ".join("%s is %s" % (e["id"], (e.get("gate") or {}).get("status")) for e in cands)
            errs.append(f"route {rid}: its card is a community package with no gate-pass entry for this route ({states})")
            continue
        e = gated[0]
        card = os.path.basename(str(r.get("card") or "").rstrip("/"))
        if pins is not None:
            pin = pins.get(card)
            if not pin:
                errs.append(f"route {rid}: card {card} has no revision pin in loom-cards.pin, so its gated revision is unknown")
            elif (e["id"], e.get("revision")) != pin:
                errs.append(f"route {rid}: {e['id']}@{str(e.get('revision'))[:8]} is gate-pass, but the card is gated at "
                            f"{pin[0]}@{pin[1][:8]} (loom-cards.pin)")
        ck = e.get("checkpoint") or {}
        if (ck.get("sha256"), ck.get("size")) != (m.get("gguf_sha256"), m.get("gguf_size")):
            errs.append(f"route {rid}: match {m.get('gguf_sha256')}/{m.get('gguf_size')} is not the checkpoint "
                        f"{e['id']} was gated on ({ck.get('sha256')}/{ck.get('size')})")
        if not e["gate"].get("link") or first_link(r.get("gate")) != e["gate"]["link"]:
            errs.append(f"route {rid}: its gate record {first_link(r.get('gate'))!r} is not {e['id']}'s gate.link "
                        f"{e['gate'].get('link')!r}")
        if (e.get("licence") or {}).get("flag") and not e["licence"].get("owner_ack"):
            errs.append(f"route {rid}: card {e['id']} has a flagged licence and no licence.owner_ack")
    return errs


# ---------------------------------------------------------------- self-test

def self_test():
    sdk = "0.3.0"
    ck_sha, ck_size = "a" * 64, 123

    def pkg(i, licence="mit", wlic="apache-2.0", pin=sdk, dev="strix-halo", sha="b" * 40, lock_ok=True):
        m = {"id": f"loom-fun/x{i}-loom", "sha": sha, "tags": ["loom", dev], "cardData": {"license": licence},
             "siblings": ["model.json", "model.json.lock", "program/llm.loom", "info.json", "llm_config.json"]}
        meta = {
            "model.json": {"model": {"id": f"o/x{i}"}, "presets": {"chat": {}, "chat-16gb": {}},
                           "programs": {"source": {"inputs": [{"path": "program/prepare.loom", "data": ["weights.loom"]}],
                                                   "libraries": ["program/llm.loom"]}},
                           "origins": {"checkpoint": {"kind": "hf", "repository": f"o/x{i}-GGUF", "revision": "c" * 40}},
                           "variants": {"gguf": {"services": {"chat": {"parameters": {"model": {"files": [
                               {"origin": f"@checkpoint/x{i}-Q4_K_M.gguf"}]}}}}}}},
            "model.json.lock": {"files": [{"origin": f"@checkpoint/x{i}-Q4_K_M.gguf",
                                           "sha256": ck_sha if lock_ok else "", "size": ck_size}],
                                "origins": {"checkpoint": {"requested": {"kind": "hf", "repository": f"o/x{i}-GGUF",
                                                                         "revision": "c" * 40}}}},
            "llm_config.json": {"arch": "qwen3", "sdk": {"hrx_loom": pin} if pin else None},
            "info.json": {"card": {"license": wlic}, "devices": {dev: {"gates": {"golden": {"status": "pass"}},
                                                                       "performance": {"sessions": [
                                                                           {"date": "2026-12-01", "metrics": {"decode": {"loom": 50.0, "baseline": 40.0}}}]}}}},
            "_files": {"program/llm.loom": ["1" * 64, 10], "program/prepare.loom": ["2" * 64, 20],
                       "weights.loom": ["3" * 64, 30]},
        }
        return m, meta

    fails = []

    def ok(cond, what):
        print(("ok   " if cond else "FAIL ") + what)
        if not cond:
            fails.append(what)

    rows = [pkg(1), pkg(2, pin="0.1.0"), pkg(3, dev="radeon-r9700"), pkg(4, lock_ok=False), pkg(5, wlic="llama3.2"),
            pkg(6, pin=None)]
    listing = [m for m, _ in rows] + [{"id": "loom-fun/readme-only", "sha": "d" * 40, "siblings": ["README.md"]}]
    metas = {m["id"]: meta for m, meta in rows}
    metas["loom-fun/x6-loom"]["info.json"]["sources"] = {"s": {"hrx_loom": {"hrx_loom": sdk}}}
    routes = {"routes": [{"id": "r1", "card": "x1-loom", "gate": "see https://example/1 (A/B)",
                          "match": {"gguf_sha256": ck_sha, "gguf_size": ck_size}}]}
    pins = {"x1-loom": ("loom-fun/x1-loom", "b" * 40)}  # the route card's gated repo + revision (loom-cards.pin)
    doc = build(listing, metas, sdk, routes, None, pins=pins)
    ids = {e["id"]: e for e in doc["entries"]}
    why = dict(doc["excluded"])
    ok(set(ids) == {"loom-fun/x1-loom", "loom-fun/x5-loom", "loom-fun/x6-loom"}, "loadable set = pinned sdk + gfx1151 + full lock")
    ok(why["loom-fun/x2-loom"].startswith("sdk 0.1.0"), "sdk the pin does not load excluded with reason")
    ok("gfx1151" in why["loom-fun/x3-loom"], "other device excluded")
    ok("sha256" in why["loom-fun/x4-loom"], "incomplete lock excluded")
    ok(why["loom-fun/readme-only"] == "not a Loom package", "non-package listed as excluded")
    ok(ids["loom-fun/x1-loom"]["gate"] == {"status": "gate-pass", "link": "https://example/1", "route": "r1"},
       "routed card = gate-pass with link")
    ok(ids["loom-fun/x5-loom"]["licence"].get("flag", "").startswith("weights licence llama3.2"), "non-permissive flagged")
    ok(ids["loom-fun/x1-loom"]["evidence"]["decode_tok_s"] == 50.0, "card numbers recorded")
    ok(ids["loom-fun/x1-loom"]["checkpoint"]["sha256"] == ck_sha, "checkpoint pinned by sha256")
    ok(check(doc, routes) == [] and check(doc, routes, pins) == [], "built doc passes --check")
    # a 0.2.0-built card loads on the 0.3.0 pin (LOADS); a staging copy of a routed card is not the gated one;
    # the weights licence falls back to the checkpoint repo's card
    m7, meta7 = pkg(7, pin="0.2.0", wlic=None)
    stg = dict(listing[0], id="loom-fun-staging/x1-loom")
    doc2 = build(listing + [m7, stg], dict(metas, **{m7["id"]: meta7, stg["id"]: metas["loom-fun/x1-loom"]}), sdk,
                 routes, None, {"o/x7-GGUF@" + "c" * 40: {"licence": "apache-2.0"}}, pins=pins)
    i2 = {e["id"]: e for e in doc2["entries"]}
    ok(i2.get("loom-fun/x7-loom", {}).get("sdk") == "0.2.0", "0.2.0 card admitted on the 0.3.0 pin")
    ok(i2["loom-fun-staging/x1-loom"]["gate"]["status"] == "untested"
       and i2["loom-fun-staging/x1-loom"].get("also_routed_as") == ["r1"]
       and i2["loom-fun/x1-loom"]["gate"]["status"] == "gate-pass", "only loom-fun's copy of a routed card is gate-pass")
    ok(i2["loom-fun/x7-loom"]["licence"]["weights"] == "apache-2.0", "weights licence from the checkpoint repo")
    ok(check(doc2, routes) == [], "mixed doc passes --check")
    ok(json.loads(dumps(doc2)) == doc2, "one-entry-per-line writer round-trips")
    # drafters are pinned by commit + sha256 from the lock; a drafter the lock does not pin excludes the package
    m8, meta8 = pkg(8)
    meta8["model.json"]["origins"]["drafter"] = {"kind": "hf", "repository": "d/D-GGUF", "revision": "f" * 40}
    meta8["model.json.lock"]["files"].append({"origin": "@drafter/D-Q8_0.gguf", "sha256": "e" * 64, "size": 9})
    meta8["model.json.lock"]["origins"]["drafter"] = {"requested": {"kind": "hf", "repository": "d/D-GGUF",
                                                                    "revision": "f" * 40}}
    m9, meta9 = pkg(9)
    meta9["model.json"]["origins"]["drafter"] = {"kind": "hf", "repository": "d/D-GGUF", "revision": "f" * 40}
    doc3 = build([m8, m9], {m8["id"]: meta8, m9["id"]: meta9}, sdk, routes, None)
    i3 = {e["id"]: e for e in doc3["entries"]}
    ok(i3.get("loom-fun/x8-loom", {}).get("drafter") == {"repo": "d/D-GGUF", "revision": "f" * 40, "file": "D-Q8_0.gguf",
                                                       "sha256": "e" * 64, "size": 9}, "drafter pinned by commit + sha256")
    ok(dict(doc3["excluded"]).get("loom-fun/x9-loom", "").startswith("drafter not pinned"), "unpinned drafter excluded")
    ok(len(i3["loom-fun/x8-loom"]["lock"]) == 2 and check(doc3, routes) == [], "every lock file recorded, doc checks")
    bad = json.loads(json.dumps(doc3))
    bad["entries"][0]["drafter"]["revision"] = "main"
    ok(any("drafter not pinned" in x for x in check(bad, routes)), "--check refuses an unpinned drafter")
    # gate memory: kept at the same revision, reset on a new one
    ids["loom-fun/x5-loom"]["gate"] = {"status": "gate-fail", "link": "https://example/2"}
    again = build(listing, metas, sdk, routes, doc, pins=pins)
    ok([e for e in again["entries"] if e["id"] == "loom-fun/x5-loom"][0]["gate"]["status"] == "gate-fail",
       "gate result kept at the same commit")
    listing2 = [dict(m, sha="e" * 40) if m["id"] == "loom-fun/x5-loom" else m for m in listing]
    moved = build(listing2, metas, sdk, routes, doc, pins=pins)
    ok([e for e in moved["entries"] if e["id"] == "loom-fun/x5-loom"][0]["gate"]["status"] == "untested",
       "new commit resets the gate to untested")
    bad = json.loads(json.dumps(doc))
    bad["entries"][0]["gate"] = {"status": "gate-pass", "link": None}
    ok(any("needs its link" in x for x in check(bad, routes)), "gate result without link refused")
    bad = json.loads(json.dumps(doc))
    [e for e in bad["entries"] if e["id"] == "loom-fun/x5-loom"][0]["gate"] = {"status": "gate-pass", "link": "u"}
    ok(any("owner_ack" in x for x in check(bad, routes)), "a flagged licence cannot be gate-pass without owner_ack")
    bad = json.loads(json.dumps(doc))
    [e for e in bad["entries"] if e["id"] == "loom-fun/x1-loom"][0]["licence"]["flag"] = "weights licence x"
    ok(any("route r1" in x and "flagged" in x for x in check(bad, routes)), "a route to a flagged card is refused")
    [e for e in bad["entries"] if e["id"] == "loom-fun/x1-loom"][0]["licence"]["owner_ack"] = "owner 12-05, engine#3840"
    ok(not any("route r1" in x for x in check(bad, routes)), "owner_ack lets a flagged card route")
    nc = [e for e in doc["entries"] if e["id"] == "loom-fun/x5-loom"][0]["licence"]
    ok(nc["link"] == "https://huggingface.co/o/x5-GGUF/blob/" + "c" * 40 + "/README.md" and nc["noncommercial"] is False,
       "licence link at the pinned checkpoint commit")
    ok(noncommercial("cc-by-nc-4.0") and noncommercial("other:qwen-research") and noncommercial("other:polyform-strict-1-0-0")
       and not noncommercial("apache-2.0") and not noncommercial("other:lfm1.0"), "non-commercial licences recognised")
    bad = json.loads(json.dumps(doc))
    bad["entries"][0]["gate"] = {"status": "gate-fail", "link": "u"}
    ok(any("route r1" in x and "is gate-fail" in x for x in check(bad, routes)), "route to a gate-fail card refused")
    # #3874 review: a route to an UNTESTED card (any link) is refused, as are a borrowed link, another upload, and a
    # gate-pass recorded for a different route id
    bad = json.loads(json.dumps(doc))
    bad["entries"][0]["gate"] = {"status": "untested", "link": None}
    ok(any("route r1" in x and "no gate-pass entry" in x for x in check(bad, routes)), "route to an untested card refused")
    bad["entries"][0]["gate"] = {"status": "untested", "link": "https://example/1", "note": "x"}
    ok(any("route r1" in x and "no gate-pass entry" in x for x in check(bad, routes)),
       "route to an untested card refused even with the route's own link")
    fake = json.loads(json.dumps(routes))
    fake["routes"][0]["gate"] = "https://example/999 (not this card's record)"
    ok(any("route r1" in x and "gate record" in x for x in check(doc, fake)), "a route whose gate link is not the entry's refused")
    fake = json.loads(json.dumps(routes))
    fake["routes"][0]["match"] = dict(fake["routes"][0]["match"], gguf_sha256="d" * 64)
    ok(any("route r1" in x and "not the checkpoint" in x for x in check(doc, fake)), "a route matching another upload refused")
    fake = json.loads(json.dumps(routes))
    fake["routes"].append(dict(fake["routes"][0], id="r9"))
    ok(any("route r9" in x and "no gate-pass entry" in x for x in check(doc, fake)),
       "a second route borrowing a card gated for another route refused")
    # engine#3843 review: every file the installed card holds is pinned (model.json and the programs included)
    e1 = ids["loom-fun/x1-loom"]
    ok(e1["card_files"] == [["program/llm.loom", "1" * 64, 10], ["program/prepare.loom", "2" * 64, 20],
                            ["weights.loom", "3" * 64, 30]], "card files pinned by sha256 + size")
    mj1 = metas["loom-fun/x1-loom"]["model.json"]
    ok(card_file_paths(dict(mj1, tokenizers={"text": "tokenizer.json"}),
                       {"program/llm.loom", "program/prepare.loom", "weights.loom", "tokenizer.json", "README.md"})
       == ["program/llm.loom", "program/prepare.loom", "tokenizer.json", "weights.loom"],
       "card files = what model.json names (programs, their data, tokenizers), not the parameters or the README")
    one = json.loads(json.dumps(mj1))
    one["presets"] = {"chat": {}}
    ok(e1["card_json"]["model.json"] == canonical_sha(one), "model.json pinned as installed for the preset (one preset)")
    ok(canonical_sha({"b": [1, 1.5, "\u00e9\n"], "a": None}) ==
       hashlib.sha256('{"a":null,"b":[1,1.5,"\u00e9\\n"]}'.encode()).hexdigest(), "canonical form: sorted, compact, UTF-8")
    # loom-fetch installs one preset: its program set, service and variant (measured, engine#3843 review)
    m14, meta14 = pkg(14)
    mj14 = meta14["model.json"]
    mj14["presets"] = {"chat": {"programs": "source", "service": "chat", "variant": "gguf"},
                       "chat-r9700": {"programs": "rdna4", "service": "chat", "variant": "q8"}}
    mj14["programs"]["rdna4"] = {"libraries": ["program/rdna4/llm.loom"]}
    mj14["variants"]["gguf"]["services"]["chat"]["programs"] = ["source", "rdna4"]
    mj14["variants"]["q8"] = {"services": {"chat": {"parameters": {"model": {"files": [
        {"path": "parameter/x14-Q8_0.gguf", "origin": "@checkpoint/x14-Q8_0.gguf"}]}}}}}
    meta14["model.json.lock"]["files"].append({"origin": "@checkpoint/x14-Q8_0.gguf", "sha256": "9" * 64, "size": 9})
    meta14["_files"]["program/rdna4/llm.loom"] = ["5" * 64, 50]
    e14 = build([m14], {m14["id"]: meta14}, sdk, routes, None)["entries"][0]
    inst = installed_model_json(mj14, "chat")
    ok(list(inst["presets"]) == ["chat"] and list(inst["programs"]) == ["source"] and list(inst["variants"]) == ["gguf"]
       and inst["variants"]["gguf"]["services"]["chat"]["programs"] == ["source"],
       "installed model.json keeps the preset's program set, service and variant only")
    ok([f[0] for f in e14["card_files"]] == ["program/llm.loom", "program/prepare.loom", "weights.loom"],
       "card files are the preset's (another program set's files are not installed)")
    lk14 = json.loads(json.dumps(meta14["model.json.lock"]))
    lk14["files"] = lk14["files"][:1]
    ok(e14["card_json"]["model.json.lock"] == canonical_sha(lk14), "the installed lock keeps the files the preset names")
    m10, meta10 = pkg(10)
    meta10["_files"] = None
    m11, meta11 = pkg(11)
    meta11["model.json.lock"]["files"][0]["origin"] = "@checkpoint/../../x11.gguf"
    meta11["model.json"]["variants"]["gguf"]["services"]["chat"]["parameters"]["model"]["files"][0]["origin"] = \
        "@checkpoint/../../x11.gguf"
    m12, meta12 = pkg(12)
    meta12["_files"]["program/llm.loom.xz"] = ["4" * 64, 5]
    d4 = build([m10, m11, m12], {m10["id"]: meta10, m11["id"]: meta11, m12["id"]: meta12}, sdk, routes, None)
    why4 = dict(d4["excluded"])
    ok(why4.get("loom-fun/x10-loom", "").startswith("card files not pinned"), "a card whose files cannot be pinned is excluded")
    ok("plain relative path" in why4.get("loom-fun/x11-loom", ""), "a checkpoint name with '..' is excluded")
    ok(why4.get("loom-fun/x12-loom", "").startswith("compressed programs"), "compressed programs excluded")
    bad = json.loads(json.dumps(doc))
    del bad["entries"][0]["card_files"]
    ok(any("card_files" in x for x in check(bad, routes)), "--check refuses an entry without card_files")
    bad = json.loads(json.dumps(doc))
    bad["entries"][0]["card_files"][0][0] = "../program/llm.loom"
    ok(any("card_files" in x for x in check(bad, routes)), "--check refuses a card file path with '..'")
    bad = json.loads(json.dumps(doc))
    bad["entries"][0]["checkpoint"]["file"] = "/etc/x.gguf"
    ok(any("checkpoint file" in x for x in check(bad, routes)), "--check refuses an absolute checkpoint file")
    # the gated flag: an older census's cache entry without it is queried again, and a gated repo is recorded
    ok(gated_refresh({"a@1": {"licence": "mit", "found": True}, "b@2": {"gated": False, "found": True},
                      "c@3": {"gated": None, "found": False}}, {"a@1", "b@2", "c@3", "d@4"}) == ["a@1", "c@3", "d@4"],
       "gated refreshed where the cache never recorded it")
    m13, meta13 = pkg(13)
    d5 = build([m13], {m13["id"]: meta13}, sdk, routes, None, {"o/x13-GGUF@" + "c" * 40: {"gated": "manual"}})
    ok(d5["entries"][0]["checkpoint"].get("gated") == "manual", "a gated checkpoint repo is recorded")
    bad = json.loads(json.dumps(doc))
    bad["entries"][0]["revision"] = "main"
    ok(any("40-hex" in x for x in check(bad, routes)), "unpinned revision refused")
    # engine#3890: gate-pass follows the gated revision (the card's pin), not the card's name
    measured = {"decode_tok_s": 87.7, "llamacpp_decode_tok_s": 44.8, "top1_pct": 91.201, "mean_kld": 0.047572}
    gated = json.loads(json.dumps(doc))
    [e for e in gated["entries"] if e["id"] == "loom-fun/x1-loom"][0]["gate"].update(measured=measured, note="re-gate")
    same = {e["id"]: e for e in build(listing, metas, sdk, routes, gated, pins=pins)["entries"]}["loom-fun/x1-loom"]
    ok(same["gate"] == {"status": "gate-pass", "link": "https://example/1", "route": "r1", "measured": measured,
                        "note": "re-gate"} and "current" not in same,
       "a routed entry keeps its measured block across a rebuild at the gated revision")
    up = [dict(m, sha="e" * 40) if m["id"] == "loom-fun/x1-loom" else m for m in listing]
    cur1 = json.loads(json.dumps(metas["loom-fun/x1-loom"]))
    cur1["info.json"]["devices"]["strix-halo"]["performance"]["sessions"][0]["metrics"]["decode"]["loom"] = 99.0
    cur1["_files"]["program/llm.loom"] = ["6" * 64, 11]
    at_pin = dict(metas["loom-fun/x1-loom"], _listing={"tags": ["loom", "strix-halo"], "cardData": {"license": "mit"},
                                                      "siblings": listing[0]["siblings"]})
    m_up = dict(metas, **{"loom-fun/x1-loom": cur1, "loom-fun/x1-loom@" + "b" * 40: at_pin})
    d6 = build(up, m_up, sdk, routes, gated, pins=pins)
    e6 = {e["id"]: e for e in d6["entries"]}["loom-fun/x1-loom"]
    ok(e6["revision"] == "b" * 40 and e6["gate"]["status"] == "gate-pass" and e6["gate"].get("measured") == measured
       and e6["evidence"]["decode_tok_s"] == 50.0 and e6["card_files"][0] == ["program/llm.loom", "1" * 64, 10],
       "upstream moved the card: the entry stays at the gated revision, its files, numbers and measured block")
    ok(e6.get("current") == {"revision": "e" * 40, "gate": "untested", "note": "routed at bbbbbbbb; current eeeeeeee untested"},
       "the new upstream commit is named as current, untested")
    ok(check(d6, routes, pins) == [], "a moved card pinned at its gated revision passes --check")
    d7 = build(up, dict(metas, **{"loom-fun/x1-loom": cur1}), sdk, routes, d6, pins=pins)
    e7 = {e["id"]: e for e in d7["entries"]}["loom-fun/x1-loom"]
    ok(e7["revision"] == "e" * 40 and e7["gate"]["status"] == "untested" and e7.get("also_routed_as") == ["r1"]
       and e7["routed"]["note"].startswith("routed at bbbbbbbb; current eeeeeeee untested"),
       "routed revision not fetched: the new commit is untested, never gate-pass")
    ok(any("route r1" in x and "no gate-pass entry" in x for x in check(d7, routes, pins)),
       "--check refuses the route until its gated revision is in the registry")
    buggy = json.loads(json.dumps(d7))  # what the census wrote before engine#3890: the new commit labelled gate-pass
    [e for e in buggy["entries"] if e["id"] == "loom-fun/x1-loom"][0]["gate"] = {"status": "gate-pass",
                                                                                "link": "https://example/1", "route": "r1"}
    ok(any("route r1" in x and "gated at loom-fun/x1-loom@bbbbbbbb" in x for x in check(buggy, routes, pins)),
       "--check refuses a gate-pass entry at a revision other than the pin")
    e8 = {e["id"]: e for e in build(up, dict(metas, **{"loom-fun/x1-loom": cur1}), sdk, routes, buggy,
                                    pins=pins)["entries"]}["loom-fun/x1-loom"]
    ok(e8["gate"]["status"] == "untested", "a route's gate-pass is not carried by memory to an ungated commit")
    ok({e["id"]: e for e in build(listing, metas, sdk, routes, None,
                                  pins={"x1-loom": ("loom-fun-staging/x1-loom", "b" * 40)})["entries"]}
       ["loom-fun/x1-loom"]["gate"]["status"] == "untested", "a card pinned to another repo is not gate-pass here")
    ok(any("no revision pin" in x for x in check(doc, routes, {})), "--check refuses a routed community card with no pin")
    bad = json.loads(json.dumps(d6))
    [e for e in bad["entries"] if e["id"] == "loom-fun/x1-loom"][0]["current"]["revision"] = "b" * 40
    ok(any("`current`" in x for x in check(bad, routes, pins)), "--check refuses a `current` that is not a newer commit")
    pinf = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"loom-community-pin-{os.getpid()}")
    with open(pinf, "w") as fh:
        fh.write("# c\ncard x1-loom loom-fun/x1-loom " + "b" * 40 + "\n" + "1" * 64 + " 10 model.json\ncard bad o/r main\n")
    try:
        ok(read_cards_pin(pinf) == pins and read_cards_pin(pinf + ".none") == {}, "loom-cards.pin read: card -> repo, revision")
    finally:
        os.remove(pinf)
    print("self-test:", "FAIL" if fails else "PASS")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", metavar="DIR")
    ap.add_argument("--build", metavar="DIR")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--summary", action="store_true", help="with --build/--check: print counts")
    ap.add_argument("--owners", default=",".join(OWNERS))
    ap.add_argument("--tags", default=",".join(TAGS))
    ap.add_argument("--sdk", help="default: version= in config/loom.config")
    ap.add_argument("--loom-config", default=os.path.join(ROOT, "config", "loom.config"))
    ap.add_argument("--routes", default=os.path.join(ROOT, "config", "loom-routes.json"))
    ap.add_argument("--registry", default=os.path.join(ROOT, "registry", "loom-community.json"))
    ap.add_argument("--cards-pin", default=CARDS_PIN, help="the route cards' gated revisions (engine#3890)")
    ap.add_argument("-o", "--output", help="with --build: write here (default: --registry); '-' = stdout")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    pins = read_cards_pin(a.cards_pin)
    if a.fetch:
        prev = None
        if os.path.exists(a.registry):  # card files already hashed at an unchanged commit are not downloaded again
            with open(a.registry) as fh:
                prev = json.load(fh)
        n = fetch(a.fetch, [o for o in a.owners.split(",") if o], [t for t in a.tags.split(",") if t], previous=prev,
                  pins=pins)
        print(f"listed {n} repos into {a.fetch}")
        if not a.build:
            return 0
    with open(a.routes) as fh:
        routes_doc = json.load(fh)
    if a.build:
        sdk = a.sdk or pinned_sdk(a.loom_config)
        prev = None
        if os.path.exists(a.registry):
            with open(a.registry) as fh:
                prev = json.load(fh)
        listing, metas, cks = load_dir(a.build)
        if not listing:
            raise SystemExit(f"{a.build}/listing.json is empty: refusing to write an empty registry")
        doc = build(listing, metas, sdk, routes_doc, prev, cks, pins=pins)
        errs = check(doc, routes_doc, pins)
        out = a.output or a.registry
        text = dumps(doc)
        if out == "-":
            sys.stdout.write(text)
        else:
            with open(out, "w") as fh:
                fh.write(text)
        if a.summary or out != "-":
            print(summary(doc), file=sys.stderr if out == "-" else sys.stdout)
        for x in errs:
            print("ERROR", x, file=sys.stderr)
        return 1 if errs else 0
    if a.check:
        with open(a.registry) as fh:
            doc = json.load(fh)
        errs = check(doc, routes_doc, pins)
        sdk = a.sdk or pinned_sdk(a.loom_config)
        if doc.get("sdk") != sdk or doc.get("loads") != list(LOADS.get(sdk, (sdk,))):
            errs.append(f"registry sdk {doc.get('sdk')} != config/loom.config version {sdk}: rebuild after the pin bump")
        for x in errs:
            print("ERROR", x, file=sys.stderr)
        if a.summary:
            print(summary(doc))
        print(f"loom-community: {len(doc.get('entries') or [])} entries, {len(errs)} errors")
        return 1 if errs else 0
    return ap.error("one of --fetch, --build, --check, --self-test")


if __name__ == "__main__":
    sys.exit(main())
