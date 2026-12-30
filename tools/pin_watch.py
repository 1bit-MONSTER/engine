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
"""Which revision of each upstream model this engine runs, ships or was built from.

usage: tools/pin_watch.py [--check] [--pr-body REPO | --pin REPO... | --bump REPO]
                          [--pins FILE] [--out FILE] [--self-test]

models/pins.json records, per upstream Hugging Face repo, the commit we pinned and the files we take
from it: the sha256 identity Hugging Face reports (`lfs.oid`, or the git blob id for a small text
file), the size, and the sha256 of the chat template that file carries. Nothing in the engine says
which revision of an upstream quant we hold, so a vendor re-quantization is invisible: unsloth
re-published Qwen3.8-Flash-Next-GGUF's UD quants on 2026-11-04 (UD-IQ4_XS went from 3 shards to 4)
and the files we re-hosted are the old ones. This tool closes that gap (docs/model-pins.md).

  --check      compare every pin with the repo's current main; write a Markdown report and exit 1 when
               a pin's bytes moved, 0 when nothing did (a HEAD move that leaves every tracked file
               unchanged is reported under "Head moved, no tracked file changed" and is not a bump). For a moved pin it re-reads the chat template of
               every changed `.gguf` (the metadata header only, over an HTTP range request) and says
               whether the template changed, because a new revision may not be adopted before that is
               known. --no-template skips that read (the report then says it was not checked).
  --pr-body R  print the bump PR's body for repo R and exit 0. With --from, it comes from the sweep
               a --check wrote (`--json`); without it the sweep is repeated, one full Hub read per
               repo. A repo that did not move exits 1 with that message: no body exists for it.
  --pin R...   print the pin entry for each repo at its current main (adding a pin, or re-deriving one).
  --bump R     rewrite repo R's entry in --pins to the current main, for the tracked files only; a
               tracked file that vanished upstream is refused rather than dropped silently.
  --orgs A,B   with --check: also census our own Hugging Face orgs, and report a repo there that ships a
               model or a chat template and is not in the table. A pin watches a repo we depend on; nothing
               watched the repos we publish, which is the audit's own subject.
  --out FILE   where --check writes its report (default pin-report.md).
  --json FILE  with --check: also write the sweep as JSON, which is what --pr-body --from reads.
               The sweep is everything the run found, so with --orgs it carries the census rows
               too (`published_not_pinned`), not only the pins that moved.
  --from FILE  with --pr-body: read the sweep from that JSON instead of re-checking every pin.
  --self-test  run against fixtures, no network.

Exit codes: 0 nothing moved (or the requested output was printed), 1 a pin moved or the requested
--pr-body repo did not move, 2 usage or --check could read no pin at all, 3 --self-test failed,
4 --bump needs review (missing repo or file, or a shipped Loom route loses its pin).

The workflow reads 4 as "skip this repo and say so", and any other non-zero as an unread upstream:
a bump that did not happen because the Hub was down is not a clean day either.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.request

API = "https://huggingface.co/api"
RESOLVE = "https://huggingface.co/{repo}/resolve/{rev}/{path}"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PINS = os.path.join(ROOT, "models", "pins.json")
UA = "1bit-engine-pin-watch"


def token() -> str | None:
    t = os.environ.get("HF_TOKEN")
    if t:
        return t.strip()
    p = os.path.expanduser("~/.cache/huggingface/token")
    return open(p).read().strip() if os.path.exists(p) else None


def api(path: str):
    """One Hugging Face API read, with the backoff the census already uses for rate limits."""
    last = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(API + path, headers={"User-Agent": UA,
                                                              **({"Authorization": f"Bearer {token()}"} if token() else {})})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception as e:  # 429s and transient failures: back off, then give up
            last = e
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise last  # unreachable


def head(repo: str) -> str:
    return api(f"/models/{repo}").get("sha") or ""


def tree(repo: str, rev: str = "main") -> list[dict]:
    return api(f"/models/{repo}/tree/{rev}?recursive=true&blobs=true")


def identity(entry: dict) -> dict:
    """The file's content identity as Hugging Face reports it: `lfs.oid` is the sha256 of the bytes,
    a plain `oid` is the git blob id (a small text file is not stored in LFS)."""
    lfs = entry.get("lfs") or {}
    if lfs.get("oid"):
        return {"oid": lfs["oid"], "size": entry.get("size") or lfs.get("size") or 0, "lfs": True}
    return {"oid": entry.get("oid") or "", "size": entry.get("size") or 0, "lfs": False}


def commits_since(repo: str, old: str, new: str, limit: int = 100) -> list[dict]:
    """Commit titles from OLD (exclusive) to NEW, newest first; [] when the history is unreadable."""
    try:
        log = api(f"/models/{repo}/commits/{new}?limit={limit}")
    except Exception:
        return []
    out = []
    for c in log:
        if c.get("id") == old:
            break
        out.append({"id": c.get("id", "")[:8], "title": (c.get("title") or "").strip(), "date": (c.get("date") or "")[:10]})
    return out


# --- the chat template of a remote file, from its metadata header only ---------------------------------
class _Truncated(Exception):
    """The metadata prefix was too short: fetch more."""


class _Reader:
    def __init__(self, buf: bytes):
        self.b, self.o = buf, 0

    def take(self, n: int) -> bytes:
        if self.o + n > len(self.b):
            raise _Truncated
        v = self.b[self.o:self.o + n]
        self.o += n
        return v

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def skip(self, n: int) -> None:
        if self.o + n > len(self.b):
            raise _Truncated
        self.o += n

    def string(self) -> bytes:
        return self.take(self.u64())


_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _skip_value(r: _Reader, t: int) -> None:
    if t in _SCALAR:
        r.skip(_SCALAR[t])
    elif t == 8:
        r.skip(r.u64())
    elif t == 9:
        et, n = r.u32(), r.u64()
        for _ in range(n):
            _skip_value(r, et)
    else:
        raise ValueError(f"bad GGUF metadata type {t}")


def gguf_template(blob: bytes) -> bytes | None:
    """`tokenizer.chat_template` from a GGUF metadata prefix, or None when the file carries none."""
    r = _Reader(blob)
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF")
    r.u32()
    r.u64()
    for _ in range(r.u64()):
        key = r.string().decode("utf-8", "replace")
        t = r.u32()
        if key == "tokenizer.chat_template":
            return r.string()
        _skip_value(r, t)
    return None


def remote_bytes(repo: str, rev: str, path: str, start: int, end: int) -> bytes:
    headers = {"User-Agent": UA, "Range": f"bytes={start}-{end}"}
    if token():
        headers["Authorization"] = f"Bearer {token()}"
    req = urllib.request.Request(RESOLVE.format(repo=repo, rev=rev, path=path), headers=headers)
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def container_template(blob: bytes) -> bytes | None:
    """The chat template a container's `tokenizer_config.json` carries, as the engine's NPU / model-directory
    route reads it (docs/npu-chat-template.md): the `chat_template` **string**, whose bytes are what the
    serve line names. Hashing the JSON file itself would be a second number for one template — the
    disagreement #1131 was about."""
    try:
        doc = json.loads(blob.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise ValueError(f"tokenizer_config.json is not UTF-8 JSON ({e})")
    t = doc.get("chat_template")
    if t is None:
        return None
    if not isinstance(t, str):
        # shortcut: a named-template list is not pinned; the engine's directory route reads one named
        # template, so such a pack needs its served name decided first. Upgrade when one appears in a row.
        raise ValueError(f"chat_template is a {type(t).__name__}, not the string the serve line reads")
    return t.encode("utf-8")


def remote_template(repo: str, rev: str, path: str, cap: int = 192 << 20) -> str | None:
    """sha256 of the chat template PATH carries at REV: a GGUF's metadata key, a container's
    `chat_template` string, or a text file (e.g. `chat_template.jinja`) verbatim.

    A GGUF's tokenizer arrays sit in the metadata, so the prefix starts at 4 MiB and doubles until the
    block parses; only the metadata is ever fetched, never a tensor."""
    if path.endswith(".gguf"):
        size = 4 << 20
        while True:
            blob = remote_bytes(repo, rev, path, 0, size - 1)
            try:
                tpl = gguf_template(blob)
                return hashlib.sha256(tpl).hexdigest() if tpl is not None else None
            except _Truncated:
                if len(blob) < size:  # the file ends before its metadata does: not a readable GGUF
                    raise ValueError(f"{path}: {len(blob)} B read, no complete GGUF metadata")
                if size >= cap:
                    raise
                size = min(size * 2, cap)
    if path.endswith(".json"):
        tpl = container_template(remote_bytes(repo, rev, path, 0, (1 << 20) - 1))
        return hashlib.sha256(tpl).hexdigest() if tpl is not None else None
    return hashlib.sha256(remote_bytes(repo, rev, path, 0, 1 << 20)).hexdigest()


# --- pins -------------------------------------------------------------------------------------------
def entry(repo: str, paths: list[str], used_for: list[str], templates: dict[str, str | None] | None = None,
          commit: str | None = None) -> dict:
    """A pin for REPO at COMMIT (default: its current main) over PATHS, with what we use it for."""
    commit = commit or head(repo)
    files = {}
    by_path = {e["path"]: e for e in tree(repo, commit)}
    for p in paths:
        e = by_path.get(p)
        if e is None:
            raise SystemExit(f"pin_watch: {repo}: {p} is not in the repo at {commit[:8]}")
        rec = identity(e)
        if templates is not None and p in templates:
            rec["template_sha256"] = templates[p]
        files[p] = rec
    return {"commit": commit, "pinned": datetime.date.today().isoformat(), "used_for": used_for, "files": files}


# What a repo in our own orgs can ship that this table is about: a model artifact, or a chat template. A
# repo of `.1bp` packs (the retired 1BP model format, 29 Nov 2026) is not pinned here, and a bare adapter is
# only interesting when it carries a template file.
SHIPPED = (".gguf", ".q4nx", "chat_template.jinja", "tokenizer_config.json")


def shipped(paths: list[str]) -> list[str]:
    return sorted(p for p in paths if p.endswith(SHIPPED))


def census(orgs: list[str], pins: dict) -> tuple[list[dict], list[str]]:
    """Repos in our own orgs that ship a model or a template and are not in the table.

    `--check` iterates over pins, so a repo that was never pinned is invisible to it: a model published
    tomorrow would be watched by nobody, and the 2026-11-05 template audit was done by hand for exactly
    that reason. One listing per org (`full=true` carries the siblings) keeps this two API calls.

    Private repos are left out on purpose: this file is public (docs/model-pins.md), so a private model
    is recorded in the lane state that owns it, not here."""
    fresh, notes = [], []
    for org in orgs:
        try:
            listed = api(f"/models?author={org}&limit=1000&full=true")
        except Exception as e:
            notes.append(f"{org}: could not be listed ({e}) — published repos were not checked")
            continue
        for m in listed:
            if m.get("private") or m["id"] in pins["pins"]:
                continue
            files = shipped([s["rfilename"] for s in m.get("siblings", [])])
            if files:
                fresh.append({"repo": m["id"], "files": files[:12], "more": max(0, len(files) - 12)})
    return fresh, notes


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(path: str, doc: dict) -> None:
    doc["pins"] = {k: doc["pins"][k] for k in sorted(doc["pins"])}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")


def check(pins: dict, want_template: bool) -> tuple[list[dict], list[str]]:
    """Every pin that no longer matches the repo it points at, with what differs.

    Each pinned file records the identity of the bytes we HOLD, compared here with what the repo serves at
    its current main — not only with the commit, because a pin taken after a vendor re-push would
    otherwise record our older copy under a new commit and look clean."""
    changes, notes = [], []
    for repo, pin in sorted(pins["pins"].items()):
        try:
            now = head(repo)
            at = {e["path"]: e for e in tree(repo, now) if e.get("type") == "file"}
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                # not transient and not "gone": the token cannot see it, so nobody checks this pin until a
                # token that can read the repo is in place (a private or gated repo).
                notes.append(f"{repo}: the token cannot see this repo ({e.code}) — a private or gated repo "
                             f"needs a token with access; the pin was not checked")
                continue
            if e.code == 404:
                # "the upstream is gone" is the answer, not a failed read: a delete, a rename and a
                # privatisation all look like this, and none of them may pass as a clean day.
                changes.append({"repo": repo, "old": pin["commit"], "new": None, "pinned": pin["pinned"],
                                "files": [], "added": [], "commits": [], "gone": True})
            else:
                notes.append(f"{repo}: could not be read ({e}) — the pin was not checked")
            continue
        except Exception as e:
            notes.append(f"{repo}: could not be read ({e}) — the pin was not checked")
            continue
        rows = []
        for path, held in pin["files"].items():
            e = at.get(path)
            if e is None:
                rows.append({"path": path, "state": "gone upstream", "held": held})
                continue
            cur = identity(e)
            if cur["oid"] == held["oid"] and cur["size"] == held.get("size"):
                continue
            row = {"path": path, "state": "upstream serves a different file", "held": held, "now": cur}
            if want_template:
                try:
                    tpl = remote_template(repo, now, path)
                except Exception as e:
                    row["template"] = f"could not be read ({e})"
                else:
                    old = held.get("template_sha256")
                    if tpl is None and old is None:
                        row["template"] = "no template, as before"
                    elif tpl is None:
                        row["template"] = f"TEMPLATE REMOVED (we hold {old[:16]}…)"
                    elif old is None:
                        row["template"] = f"template ADDED ({tpl[:16]}…)"
                    elif tpl == old:
                        row["template"] = f"unchanged ({tpl[:16]}…)"
                    else:
                        row["template"] = f"TEMPLATE CHANGED {old[:16]}… -> {tpl[:16]}… — re-audit before adopting"
            else:
                row["template"] = "not checked (--no-template)"
            rows.append(row)
        added = []
        if now != pin["commit"]:
            added = sorted(p for p in at if p not in pin["files"]
                           and (p.endswith(".gguf") or p.endswith(".q4nx")))[:40]
        if not rows and now == pin["commit"]:
            continue
        entry = {"repo": repo, "old": pin["commit"], "new": now, "pinned": pin["pinned"], "files": rows,
                 "added": added,
                 "commits": commits_since(repo, pin["commit"], now) if now != pin["commit"] else []}
        if not rows:
            # HEAD moved and every file we track still has the oid we hold: a README edit, or a new upstream
            # quant under a name this pin does not take. Reported (the commit titles and the new files are
            # how a re-quant shows up first) but not a *bump*: a PR per README commit is a queue item a
            # human has to approve, and approving pin PRs reflexively is how a TEMPLATE CHANGED row would
            # get waved through. Measured 2026-11-07: unsloth/Qwen3.8-Flash-Next-GGUF, three "Update
            # README.md" commits and 40 new BF16 shards, and all five pinned files unchanged.
            entry["head_only"] = True
        changes.append(entry)
    return changes, notes


def report(changes: list[dict], notes: list[str], total: int, want_template: bool,
           fresh: list[dict] | None = None) -> str:
    day = datetime.date.today().isoformat()
    checked = total - len(notes)
    fresh = fresh or []
    # The first line counts what was read. "Every pin is at the revision" must never be printed over a
    # repo that could not be read — a watcher whose "clean" and "could not check" are the same outcome
    # is blind exactly when it matters.
    real = [c for c in changes if not c.get("head_only")]
    head_only = [c for c in changes if c.get("head_only")]
    tail = f", {len(fresh)} published but not pinned" if fresh else ""
    if head_only:
        tail += f", {len(head_only)} head moved without a file change"
    if notes:
        out = [f"# Model pins: {checked} of {total} checked, {len(notes)} not checked, "
               f"{len(real)} moved{tail} ({day})", ""]
    else:
        out = [f"# Model pins: {len(real)} of {total} moved{tail} ({day})", ""]
    if not real and not notes and not fresh and not head_only:
        out += ["Every pinned upstream repo is at the revision `models/pins.json` records.", ""]
    elif not real:
        if notes:
            out += [f"No pin moved among the {checked} repo(s) that could be read; {len(notes)} could not be "
                    f"checked and are listed under **Not checked** — an unread repo is not a clean one.", ""]
        else:
            # Nothing was left unread, so the "not a clean one" sentence above would be false: the only
            # thing to say is the head move, if there is one.
            extra = (f"; {len(head_only)} moved its HEAD without touching a tracked file (below)"
                     if head_only else "")
            out += [f"No pin's bytes moved among the {checked} repo(s) that could be read{extra}.", ""]
    for c in real:
        out += [f"## `{c['repo']}`", ""]
        if c.get("gone"):
            out += ["**Gone upstream** — the Hub answers `404` for this repository, so every pin on it is "
                    "unverified: a delete, a rename and a privatisation look exactly like this. Nothing "
                    "here can be bumped automatically; decide, then edit or drop the pin "
                    "(`docs/model-pins.md`).", ""]
            continue
        if c["old"] == c["new"]:
            out += [f"Head is still `{c['new'][:8]}`, but the bytes it serves are not the ones we hold at "
                    f"`models/pins.json`'s `{c['pinned']}` pin.", ""]
        else:
            out += [f"{c['old'][:8]} -> {c['new'][:8]} (`{c['new']}`)", ""]
        if c["commits"]:
            out += ["| commit | when | title |", "|---|---|---|"]
            out += [f"| `{x['id']}` | {x['date']} | {x['title'][:110]} |" for x in c["commits"][:20]]
            out.append("")
        moves = [f for f in c["files"] if f["state"] != "size changed"]
        if moves:
            out += ["| file we hold | what upstream main has now | chat template |", "|---|---|---|"]
            for f in moves:
                if f["state"] == "gone upstream":
                    what = "**gone upstream**"
                else:
                    what = (f"different bytes: we hold {f['held']['size']:,} B `{f['held']['oid'][:12]}…`, "
                            f"upstream {f['now']['size']:,} B `{f['now']['oid'][:12]}…`")
                out.append(f"| `{f['path']}` | {what} | {f.get('template') or ''} |")
            out.append("")
        if c["added"]:
            out += [f"{len(c['added'])} new `.gguf`/`.q4nx` file(s) upstream, not tracked by the pin: "
                    + ", ".join(f"`{p}`" for p in c["added"][:8]) + (" …" if len(c["added"]) > 8 else ""), ""]
    if head_only:
        out += ["## Head moved, no tracked file changed", "",
                "The repository's `main` moved, but every file this pin tracks still has the oid we hold, so "
                "there is nothing to adopt and no bump PR to open. Listed because the commit titles and the new "
                "upstream files are how a re-quant or a rewrite shows up first (`docs/model-pins.md`).", "",
                "| repo | head | commits | new untracked files |", "|---|---|---|---|"]
        for c in head_only:
            titles = "; ".join(f"`{x['id'][:8]}` {x['title'][:60]}" for x in c["commits"][:4]) or "—"
            out.append(f"| `{c['repo']}` | `{c['old'][:8]}` -> `{c['new'][:8]}` | {titles} | "
                       f"{len(c['added'])} |")
        out.append("")
    if fresh:
        out += ["## Published, not pinned", "",
                "A repo in our own orgs ships a model or a chat template and is not in this table, so nothing "
                "checks its bytes or its template from one day to the next. A pin is what makes it checkable: "
                "`tools/pin_watch.py --pin REPO`, then a `used_for` that says what published it "
                "(`docs/model-pins.md`).", "",
                "| repo | ships |", "|---|---|"]
        for f in fresh:
            ships = ", ".join(f"`{p}`" for p in f["files"]) + (f" … (+{f['more']})" if f["more"] else "")
            out.append(f"| `{f['repo']}` | {ships} |")
        out.append("")
    if notes:
        out += ["## Not checked", ""] + [f"- {n}" for n in notes] + [""]
    if any(not c.get("gone") for c in real):
        out += ["## Adopting a new revision", "",
                "Never automatic. A new revision is adopted by merging that repo's pin bump, and only after:",
                "1. the template row above is not `TEMPLATE CHANGED` (or the change has been audited —",
                "   `docs/template-publishing.md`, `~/tmplsec/AUDIT-1.md`),",
                "2. the row that uses it is re-measured (`tools/bench.py`, or the scoreboard row), because a",
                "   re-quantization is a different file even when its name is the same.", ""]
    return "\n".join(out)


def census_refusal(repo: str, where: str) -> str:
    """Why a repo the census found is not a bump PR, in the same words from both --pr-body paths."""
    return (f"pin_watch: {repo} is published but not pinned (see {where}) — a pin is what makes it "
            "checkable, so it needs `--pin`, not a bump PR")


def head_only_refusal(repo: str) -> str:
    """Why a repo whose HEAD moved but whose tracked files did not is not a bump PR, in one wording for
    both --pr-body paths."""
    return (f"pin_watch: {repo} moved its HEAD but no file we track changed, so there is nothing to adopt "
            f"and no bump PR to open")


def pr_body(c: dict) -> str:
    """The body of one bump PR: the report's section for that repo, plus what the bump changes."""
    if c.get("gone"):
        return "\n".join([f"`{c['repo']}` answers `404` on the Hub, so its pin cannot be bumped: a delete, a",
                           "rename and a privatisation are indistinguishable from here. Decide whether the pin moves to",
                           "the new name or is dropped, then edit `models/pins.json` (`docs/model-pins.md`)."])
    if c["old"] == c["new"]:
        out = [f"The bytes we hold from `{c['repo']}` are not what it serves at `{c['new'][:8]}` — our copies "
               f"predate the head. Merging this re-pins the tracked files to the bytes upstream serves now, "
               f"which is a re-host, not a commit bump.", ""]
    else:
        out = [f"Bumps the pin of `{c['repo']}` from `{c['old'][:8]}` to `{c['new'][:8]}` (`{c['new']}`).", ""]
    if c["commits"]:
        out += ["Upstream commits since the pin:", ""]
        out += [f"- `{x['id']}` {x['date']} {x['title']}" for x in c["commits"][:20]]
        out.append("")
    rows = [f for f in c["files"] if f["state"] != "size changed"]
    if rows:
        out += ["| file we hold | what upstream main has now | chat template |", "|---|---|---|"]
        for f in rows:
            what = "**gone upstream** — the bump stops until this is decided" if f["state"] == "gone upstream" \
                else (f"different bytes: we hold {f['held']['size']:,} B `{f['held']['oid'][:12]}…`, "
                      f"upstream {f['now']['size']:,} B `{f['now']['oid'][:12]}…`")
            out.append(f"| `{f['path']}` | {what} | {f.get('template') or ''} |")
        out.append("")
    if c["added"]:
        out += [f"{len(c['added'])} new file(s) appeared upstream: " + ", ".join(f"`{p}`" for p in c["added"][:8]), ""]
    dangers = [f for f in c["files"] if f["state"] == "gone upstream" or "TEMPLATE CHANGED" in str(f.get("template"))
               or "TEMPLATE REMOVED" in str(f.get("template"))]
    if dangers:
        out += ["**This is not a routine bump:** " + "; ".join(
            f"`{f['path']}` {f['state']}" for f in dangers) + ".", ""]
    out += ["Merging the pin does not adopt the new revision anywhere: the catalog entry, the stick image and",
            "the scoreboard each move on their own reviewed change. Merging says *this is the revision we",
            "point at* — so the template column above has to be clean first (docs/model-pins.md).", ""]
    out.append("Report: `tools/pin_watch.py --check` (the daily `pin-watch` workflow).")
    return "\n".join(out)


def self_test() -> int:
    global api, head, tree, remote_template, remote_bytes, commits_since
    real_api = api
    failures = 0

    def expect(what, got, want):
        nonlocal failures
        ok = got == want
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {got!r}")
        failures += 0 if ok else 1

    tpl = b"{% for m in messages %}<s>{{ m['role'] }}{% endfor %}"

    def kv(key: str, value: bytes) -> bytes:
        return struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", 8) + struct.pack("<Q", len(value)) + value

    gguf = b"GGUF" + struct.pack("<IQQ", 3, 0, 2)
    gguf += kv("general.architecture", b"zamba2")
    gguf += kv("tokenizer.chat_template", tpl)
    expect("gguf template read", hashlib.sha256(gguf_template(gguf)).hexdigest(), hashlib.sha256(tpl).hexdigest())
    bare = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv("general.architecture", b"zamba2")
    expect("gguf without a template", gguf_template(bare), None)

    # a container's template is the `chat_template` string inside tokenizer_config.json, the bytes the
    # engine's serve line names — not the JSON file's own digest, which would be a second number for it
    cfg = json.dumps({"model_type": "qwen3", "chat_template": tpl.decode()}).encode()
    cfg_sha = hashlib.sha256(container_template(cfg)).hexdigest()
    expect("a container's template is its chat_template string", cfg_sha, hashlib.sha256(tpl).hexdigest())
    expect("...and not the file's own digest", cfg_sha == hashlib.sha256(cfg).hexdigest(), False)
    expect("a container with no template", container_template(b'{"model_type": "qwen3"}'), None)
    named = "not refused"
    try:
        container_template(json.dumps({"chat_template": [{"name": "default", "template": "x"}]}).encode())
    except ValueError:
        named = "refused"
    expect("a named-template list is refused, not guessed", named, "refused")

    def fake_remote_bytes(repo, rev, path, start, end):
        return cfg if path.endswith(".json") else tpl

    remote_bytes = fake_remote_bytes
    expect("a .json path is read as a container template", remote_template("r", "v", "tokenizer_config.json"), cfg_sha)
    expect("a .jinja path is hashed verbatim", remote_template("r", "v", "chat_template.jinja"),
           hashlib.sha256(tpl).hexdigest())

    # a two-revision fake upstream: `old` holds the file, `new` replaces it and its template
    trees = {
        "old": {"tpl.gguf": {"path": "tpl.gguf", "type": "file", "size": len(gguf),
                             "lfs": {"oid": "a" * 64}, "x": gguf}},
        "new": {"tpl.gguf": {"path": "tpl.gguf", "type": "file", "size": len(gguf) + 4,
                             "lfs": {"oid": "b" * 64}, "x": gguf + b"\x00" * 4},
                "extra-Q8_0.gguf": {"path": "extra-Q8_0.gguf", "type": "file", "size": 9, "lfs": {"oid": "c" * 64}}},
    }
    new_tpl = [tpl.replace(b"<s>", b"<|im_start|>")]

    def fake_head(repo):
        return "new" if repo == "fake/moved" else "old"

    def fake_tree(repo, rev="main"):
        return [v for k, v in trees["new" if rev == "new" else "old"].items()]

    def fake_commits(repo, old, new, limit=100):
        return [{"id": "deadbeef", "title": "Better UD 3.1 quants", "date": "2026-11-04"}]

    def fake_template(repo, rev, path, cap=0):
        return hashlib.sha256(new_tpl[0]).hexdigest() if rev == "new" else hashlib.sha256(tpl).hexdigest()

    base = {"commit": "old", "pinned": "2026-11-05", "used_for": ["test"],
            "files": {"tpl.gguf": {"oid": "a" * 64, "size": len(gguf), "lfs": True,
                                   "template_sha256": hashlib.sha256(tpl).hexdigest()}},
            "x": None}
    pins = {"pins": {"fake/moved": base, "fake/still": dict(base)}}
    head, tree, remote_template, commits_since = fake_head, fake_tree, fake_template, fake_commits
    changes, notes = check(pins, want_template=True)
    expect("one repo moved", [c["repo"] for c in changes], ["fake/moved"])
    expect("the replacement is seen", changes[0]["files"][0]["state"], "upstream serves a different file")
    expect("the template change is named", "TEMPLATE CHANGED" in changes[0]["files"][0]["template"], True)
    expect("the new upstream file is listed", changes[0]["added"], ["extra-Q8_0.gguf"])
    expect("no notes for a readable repo", notes, [])
    expect("the upstream commit title is carried", changes[0]["commits"][0]["title"], "Better UD 3.1 quants")
    md = report(changes, notes, 2, True)
    expect("report names the repo", "fake/moved" in md and "TEMPLATE CHANGED" in md, True)
    expect("report carries the commit title", "Better UD 3.1 quants" in md, True)
    expect("pr body refuses a routine merge", "not a routine bump" in pr_body(changes[0]).lower(), True)

    # the repos we PUBLISH: `--check` iterates over pins, so a repo that was never pinned is invisible to
    # it. Census one listing per org and report only what this table is for — a model artifact or a chat
    # template, not an `.1bp` pack (a retired format), and never a private repo (this file is public).
    def fake_api(path):
        if "author=our-org" in path:
            return [
                {"id": "our-org/new-container", "siblings": [{"rfilename": "model.q4nx"},
                                                             {"rfilename": "chat_template.jinja"},
                                                             {"rfilename": "README.md"}]},
                {"id": "our-org/packs-only", "siblings": [{"rfilename": "Qwen3-4B.1bp"}]},
                {"id": "our-org/private-weights", "private": True, "siblings": [{"rfilename": "w.gguf"}]},
                {"id": "fake/moved", "siblings": [{"rfilename": "tpl.gguf"}]},
            ]
        if "author=unreadable-org" in path:
            raise RuntimeError("HTTP Error 429: Too Many Requests")
        return []

    api = fake_api
    fresh, org_notes = census(["our-org"], pins)
    expect("a published repo that ships a template is not pinned", [f["repo"] for f in fresh],
           ["our-org/new-container"])
    expect("...with the files it ships", fresh[0]["files"], ["chat_template.jinja", "model.q4nx"])
    expect("an `.1bp`-only repo is not this table's business", "our-org/packs-only" in str(fresh), False)
    expect("a private repo stays out of a public pins file", "our-org/private-weights" in str(fresh), False)
    expect("an already-pinned repo is not reported again", "fake/moved" in str(fresh), False)
    fresh_md = report([], [], 2, False, fresh)
    expect("the report names it", "Published, not pinned" in fresh_md and "our-org/new-container" in fresh_md, True)
    expect("...and counts it in the first line",
           "1 published but not pinned" in fresh_md.splitlines()[0], True)
    _, unread_org = census(["unreadable-org"], pins)
    expect("an org that cannot be listed is a note, not a clean day",
           "could not be listed" in unread_org[0], True)
    api = real_api

    # a repo that did not move is silent, and an unreadable repo is a note, not a change
    # the same commit, but the bytes we hold are not upstream's: a pin taken after a vendor re-push
    stale = {"commit": "new", "pinned": "2026-11-05", "used_for": ["test"],
             "files": {"tpl.gguf": {"oid": "a" * 64, "size": len(gguf), "lfs": True,
                                    "template_sha256": hashlib.sha256(tpl).hexdigest()}}}

    def fake_head_new(repo):
        return "new"

    head, tree, remote_template, commits_since = fake_head_new, fake_tree, fake_template, fake_commits
    changes, _ = check({"pins": {"fake/moved": stale}}, want_template=False)
    expect("a stale copy is caught at the same commit", len(changes), 1)
    expect("held oid is reported", changes[0]["files"][0]["held"]["oid"][:4], "aaaa")

    def fake_head_none(repo):
        if repo == "fake/still":
            raise RuntimeError("404")
        return "new"

    head = fake_head_none
    changes, notes = check(pins, want_template=False)
    expect("unreadable repo is a note", (len(changes), "fake/still" in notes[0]), (1, True))
    expect("--no-template says so", changes[0]["files"][0]["template"], "not checked (--no-template)")

    # --bump refuses a pin whose tracked file vanished upstream, rather than dropping it silently
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "pins.json")
        save(path, {"pins": {"fake/moved": dict(stale), "fake/gone": dict(stale)}})

        def fake_tree_missing(repo, rev="main"):
            return [v for k, v in trees["new"].items() if k != "tpl.gguf"]

        head, tree, commits_since = fake_head_new, fake_tree_missing, fake_commits
        expect("--bump refuses a vanished file (a human decides, not an error)",
               main(["--bump", "fake/moved", "--pins", path]), 4)
        expect("--bump left the pin alone", load(path)["pins"]["fake/moved"]["commit"], "new")

        tree = fake_tree

        # one sweep, N PR bodies: the daily step must not re-read 147 repos per repo it opens a PR for
        import contextlib
        import io as _io
        sweep = os.path.join(d, "sweep.json")
        head, tree, commits_since = fake_head_new, fake_tree, fake_commits
        expect("--check --json writes the sweep",
               main(["--check", "--pins", path, "--out", os.path.join(d, "r.md"), "--json", sweep]), 1)

        def no_read(*a, **k):
            raise AssertionError("--pr-body --from must not read the Hub")

        head, tree = no_read, no_read
        body = _io.StringIO()
        with contextlib.redirect_stdout(body):
            body_rc = main(["--pr-body", "fake/moved", "--from", sweep])
        expect("--pr-body --from needs no read, and succeeds", body_rc, 0)
        expect("...and prints that repo's body", "fake/moved" in body.getvalue(), True)
        head, tree = fake_head_new, fake_tree
        expect("--bump takes an intact pin", main(["--bump", "fake/moved", "--pins", path]), 0)

        # --orgs and --json are two changes to the same sweep, and only together do they break it: the
        # JSON is what the workflow's PR step reads, so if it carries the moved pins but not the census
        # rows, "the sweep" describes half of what the run actually looked at (#1181 + #1193)
        def union_api(path):
            return ([{"id": "our-org/unpinned", "siblings": [{"rfilename": "model.gguf"}]}]
                    if "author=our-org" in path else [])

        upath = os.path.join(d, "union-pins.json")
        with open(upath, "w", encoding="utf-8") as f:
            json.dump({"pins": {"fake/moved": base}}, f, indent=1)
        usweep = os.path.join(d, "union-sweep.json")
        head, tree = fake_head, fake_tree
        api = union_api
        expect("--check --orgs --json runs one sweep with both halves",
               main(["--check", "--orgs", "our-org", "--pins", upath,
                     "--out", os.path.join(d, "union.md"), "--json", usweep]), 1)
        api = real_api
        with open(usweep, encoding="utf-8") as f:
            sweep_doc = json.load(f)
        expect("the JSON carries the census rows, not just the moved pins",
               [x["repo"] for x in sweep_doc.get("published_not_pinned", [])], ["our-org/unpinned"])
        expect("...and the pin that moved", [c["repo"] for c in sweep_doc["changes"]], ["fake/moved"])

        def body_of(repo):
            try:
                with contextlib.redirect_stdout(_io.StringIO()):
                    return main(["--pr-body", repo, "--from", usweep]), ""
            except SystemExit as e:
                return (e.code if isinstance(e.code, int) else 1), str(e.code)

        rc_unpinned, msg_unpinned = body_of("our-org/unpinned")
        expect("a census row is refused as a bump, in those words",
               (rc_unpinned != 0 and "published but not pinned" in msg_unpinned), True)
        expect("a pin that moved still prints its body", body_of("fake/moved"), (0, ""))

        # A HEAD move that leaves every tracked file alone is not a bump: the repo is alive (README edits,
        # a new upstream quant we do not take) but the bytes we hold are the bytes it serves. Reported in
        # its own section and in the JSON, exit 0, and `--pr-body` refuses it in one wording -- measured
        # 2026-11-07 on unsloth/Qwen3.8-Flash-Next-GGUF, where a whole day of pin PRs would have been
        # "Update README.md" (3 commits, 40 untracked BF16 shards, all 5 pinned files unchanged).
        def fake_tree_mixed(repo, rev="main"):
            # fake/still: the bytes we hold, plus a new upstream file we do not track.
            # anything else: the replacement tree.
            if repo == "fake/still":
                return list(trees["old"].values()) + [trees["new"]["extra-Q8_0.gguf"]]
            return list(trees["new"].values())

        head, tree, commits_since = fake_head_new, fake_tree_mixed, fake_commits
        hopath = os.path.join(d, "head-only-pins.json")
        save(hopath, {"pins": {"fake/still": dict(base)}})
        ho_changes, ho_notes = check({"pins": {"fake/still": dict(base)}}, want_template=False)
        expect("a HEAD move with no file change is carried as head_only",
               [(c["repo"], c.get("head_only", False)) for c in ho_changes], [("fake/still", True)])
        expect("...and its files list is empty", ho_changes[0]["files"], [])
        expect("...while the new upstream file is still reported", ho_changes[0]["added"], ["extra-Q8_0.gguf"])
        ho_md = report(ho_changes, ho_notes, 1, False)
        expect("the first line counts 0 moved", ho_md.splitlines()[0].startswith("# Model pins: 0 of 1 moved"),
               True)
        expect("...and names the head move separately",
               "1 head moved without a file change" in ho_md.splitlines()[0], True)
        expect("the report has its own section", "## Head moved, no tracked file changed" in ho_md, True)
        expect("...and no bump heading the workflow would count", "## `fake/still`" in ho_md, False)
        expect("...and does not offer to adopt anything", "Adopting a new revision" in ho_md, False)
        expect("...and does not claim an unread repo it never had",
               "0 could not be checked" in ho_md, False)
        expect("...stating the head move instead",
               "1 moved its HEAD without touching a tracked file (below)" in ho_md, True)
        hosweep = os.path.join(d, "head-only-sweep.json")
        expect("a head-only day exits 0, not 1",
               main(["--check", "--pins", hopath, "--out", os.path.join(d, "ho.md"), "--json", hosweep]), 0)
        with open(hosweep, encoding="utf-8") as f:
            ho_doc = json.load(f)
        expect("the JSON names it too", ho_doc.get("head_moved_no_file_change"), ["fake/still"])
        expect("the JSON keeps it out of the moved list",
               [c["repo"] for c in ho_doc["changes"] if not c.get("head_only")], [])
        def body_from(repo, sweep):
            try:
                with contextlib.redirect_stdout(_io.StringIO()):
                    return main(["--pr-body", repo, "--from", sweep]), ""
            except SystemExit as e:
                return (e.code if isinstance(e.code, int) else 1), str(e.code)

        expect("--pr-body refuses a head-only repo",
               body_from("fake/still", hosweep),
               (1, "pin_watch: fake/still moved its HEAD but no file we track changed, "
                   "so there is nothing to adopt and no bump PR to open"))
        # The guard against "ignore head moves": the same fake repo, with one tracked file's bytes changed,
        # is still a real bump in the same run.
        head, tree = fake_head_new, fake_tree_mixed
        both_changes, _ = check({"pins": {"fake/moved": dict(base), "fake/still": dict(base)}},
                                want_template=False)
        expect("a byte change is still a bump while a head-only move is not",
               [(c["repo"], bool(c.get("head_only"))) for c in both_changes],
               [("fake/moved", False), ("fake/still", True)])

        # the header's exit codes are the ones the tool returns at the process level, not only in
        # main(): a repo that did not move is 1 (the `sys.exit("…")` string branch), not the 3 this
        # line used to claim, and a bare run is usage (2)
        import subprocess
        nomove = os.path.join(d, "sweep-nomove.json")
        with open(nomove, "w", encoding="utf-8") as f:
            json.dump({"date": "2026-11-05", "pins": 1, "changes": [], "notes": [],
                       "published_not_pinned": []}, f)
        ran = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "pin_watch.py"),
                              "--pr-body", "fake/still", "--from", nomove],
                             capture_output=True, text=True)
        expect("a --pr-body repo that did not move exits 1", ran.returncode, 1)
        expect("...and says no body exists for it", "did not move" in ran.stderr, True)
        with contextlib.redirect_stdout(_io.StringIO()):
            usage_rc = main([])
        expect("a bare invocation is usage, exit 2", usage_rc, 2)
        head, tree = fake_head_new, fake_tree

        # a container/LoRA repo has no `.gguf`: pinning it must still be possible, or the published
        # repos that carry a template could never be covered
        container_tree = [{"path": p, "type": "file", "size": 1, "lfs": {"oid": "d" * 64}}
                          for p in ("model.q4nx", "chat_template.jinja", "tokenizer_config.json", "README.md")]
        tree = lambda repo, rev="main": list(container_tree)
        remote_template = lambda repo, rev, path, cap=0: "e" * 64
        import contextlib as _ctx
        import io as _io2
        pinned = _io2.StringIO()
        with _ctx.redirect_stdout(pinned):
            rc_pin = main(["--pin", "fake/container"])
        made = json.loads(pinned.getvalue())
        expect("--pin on a container repo succeeds", rc_pin, 0)
        expect("--pin pins the model and both template files, not just a .gguf",
               sorted(made["fake/container"]["files"]),
               ["chat_template.jinja", "model.q4nx", "tokenizer_config.json"])
        tree, remote_template = fake_tree, fake_template
        expect("--bump moved the commit", load(path)["pins"]["fake/moved"]["commit"], "new")
        expect("--bump took upstream's oid", load(path)["pins"]["fake/moved"]["files"]["tpl.gguf"]["oid"][:4] is not None, True)

        # A changed GGUF can invalidate the exact bytes a shipped route was tested on.
        fixture = os.path.join(d, "route-pins.json")
        routes = os.path.join(d, "routes.json")
        with open(routes, "w", encoding="utf-8") as fp:
            json.dump({"routes": [{"id": "fixture", "match": {
                "gguf_sha256": "a" * 64, "gguf_size": len(gguf)}}]}, fp)
        before = {"pins": {"fake/moved": stale}}
        save(fixture, before)
        args = ["--bump", "fake/moved", "--pins", fixture]
        expect("changing a routed GGUF requires review", main(args, routes_path=routes), 4)
        expect("a refused bump leaves pins intact", load(fixture), before)
        before["pins"]["fake/mirror"] = stale
        save(fixture, before)
        expect("identical bytes still pinned by a mirror", main(args, routes_path=routes), 0)

        # a repository the Hub answers 404 for is the answer, not a failed read: a delete, a rename and a
        # privatisation must not pass as a quiet day
        def fake_head_404(repo):
            raise urllib.error.HTTPError("https://huggingface.co/api/models/" + repo, 404, "Not Found", {}, None)

        head, tree = fake_head_404, fake_tree
        gone_changes, gone_notes = check({"pins": {"fake/gone": dict(stale)}}, want_template=False)
        expect("a 404 is a finding, not a note", (len(gone_changes), len(gone_notes)), (1, 0))
        expect("it is carried as gone", gone_changes[0].get("gone"), True)
        gone_md = report(gone_changes, gone_notes, 1, False)
        expect("the report says gone upstream", "Gone upstream" in gone_md, True)
        expect("no all-clear over a 404", "Every pinned upstream repo is at" in gone_md, False)
        expect("--bump refuses a gone repo (a human decides, not an error)",
               main(["--bump", "fake/gone", "--pins", path]), 4)
        expect("the gone pin is untouched", load(path)["pins"]["fake/gone"]["commit"], "new")

        # a run that could read nothing is exit 2 (the workflow fails on anything outside 0/1) and its
        # first line counts what it read
        def fake_head_one_401(repo):
            if repo == "fake/gone":
                raise urllib.error.HTTPError("https://huggingface.co/api/models/" + repo, 401, "Unauthorized", {}, None)
            return "new"

        path401 = os.path.join(d, "pins401.json")
        save(path401, {"pins": {"fake/moved": dict(stale), "fake/gone": dict(stale)}})
        head = fake_head_one_401
        report_401 = os.path.join(d, "unauthorised.md")
        expect("a 401 on one repo does not hide the other's move",
               main(["--check", "--pins", path401, "--out", report_401]), 1)
        unread = open(report_401, encoding="utf-8").read()
        expect("...it is a permission note, not a clean pin", "the token cannot see this repo (401)" in unread, True)
        expect("...and the first line counts it", "1 of 2 checked, 1 not checked" in unread.splitlines()[0], True)
        head = fake_head_new

        def fake_head_flaky(repo):
            raise RuntimeError("HTTP Error 429: Too Many Requests")

        head = fake_head_flaky
        report_path = os.path.join(d, "unread.md")
        expect("nothing checked -> exit 2", main(["--check", "--pins", path, "--out", report_path]), 2)
        unread_md = open(report_path, encoding="utf-8").read()
        expect("the count is in the first line", "0 of 2 checked, 2 not checked" in unread_md.splitlines()[0], True)
        expect("and still no all-clear", "Every pinned upstream repo is at" in unread_md, False)
    # the exit-code list in this file's header and the table in docs/model-pins.md are read by the same
    # people in two places, and they disagreed once: the header called a repo that did not move a usage
    # error (3) where the tool exits 1, and the table stopped at 2. Compared, not proofread.
    header = " ".join((__doc__ or "").split("Exit codes:", 1)[1].split("\n\n", 1)[0].split())
    listed = re.findall(r"(?<![-\w.])(\d)(?= )", header)
    with open(os.path.join(ROOT, "docs", "model-pins.md"), encoding="utf-8") as f:
        documented = re.findall(r"(?m)^\| (\d) \|", f.read())
    expect("the header and docs/model-pins.md list the same exit codes", documented, listed)
    return 3 if failures else 0


def main(argv: list[str], *, routes_path: str | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--pr-body", metavar="REPO")
    ap.add_argument("--pin", nargs="+", metavar="REPO")
    ap.add_argument("--bump", metavar="REPO")
    ap.add_argument("--pins", default=PINS)
    ap.add_argument("--orgs", metavar="A,B")
    ap.add_argument("--out", default="pin-report.md")
    ap.add_argument("--json", metavar="FILE")
    ap.add_argument("--from", dest="src", metavar="FILE")
    ap.add_argument("--no-template", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()

    if a.pin:
        made = {}
        for repo in a.pin:
            now = head(repo)
            paths = sorted(e["path"] for e in tree(repo, now)
                           if e.get("type") == "file" and e["path"].endswith(SHIPPED))
            made[repo] = entry(repo, paths, [f"pin: {repo}"], commit=now,
                               templates={p: remote_template(repo, now, p) for p in paths})
        print(json.dumps(made, indent=1, sort_keys=True))
        return 0

    if not a.check and not a.bump and not a.pr_body:
        ap.print_help()
        return 2

    if a.pr_body and a.src:
        # The body for one repo out of a sweep that already happened: the daily step opens N PRs for one
        # check, and re-checking 147 repos per PR was 78 s of Hub reads each time.
        try:
            with open(a.src, encoding="utf-8") as f:
                sweep = json.load(f)
            swept = sweep["changes"]
        except (OSError, KeyError, ValueError) as e:
            sys.exit(f"pin_watch: could not read {a.src}: {e}")
        hit = next((c for c in swept if c["repo"] == a.pr_body), None)
        if hit is not None and hit.get("head_only"):
            sys.exit(head_only_refusal(a.pr_body))
        if hit is None:
            # a sweep from a run without --orgs carries no census rows, so it cannot answer this
            if any(f["repo"] == a.pr_body for f in sweep.get("published_not_pinned", [])):
                sys.exit(census_refusal(a.pr_body, a.src))
            sys.exit(f"pin_watch: {a.pr_body} did not move (see {a.src})")
        print(pr_body(hit))
        return 0

    doc = load(a.pins)
    if a.bump:
        pin = doc["pins"].get(a.bump) or sys.exit(f"pin_watch: {a.bump} is not pinned")
        try:
            now = head(a.bump)
            at_new = {e["path"]: e for e in tree(a.bump, now)}
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print(f"pin_watch: {a.bump}: gone upstream (404) — a delete, a rename or a privatisation; "
                      f"decide, then edit or drop the pin", file=sys.stderr)
                return 4
            raise
        missing = [p for p in pin["files"] if p not in at_new]
        if missing:
            print(f"pin_watch: {a.bump}: {len(missing)} tracked file(s) are gone upstream: "
                  + ", ".join(missing) + " — decide, then edit the pin", file=sys.stderr)
            return 4
        tpls = {p: remote_template(a.bump, now, p) for p in pin["files"]}
        from loom_cards import check_routes
        routes = load(routes_path or os.path.join(ROOT, "config", "loom-routes.json"))
        # Custom --pins files may contain only a subset of the catalogue.
        existing = set(check_routes(routes, doc["pins"]))
        doc["pins"][a.bump] = entry(a.bump, sorted(pin["files"]), pin["used_for"],
                                    templates=tpls, commit=now)
        broken = set(check_routes(routes, doc["pins"])) - existing
        if broken:
            for error in sorted(broken):
                print(f"pin_watch: {a.bump}: {error}. Requalify the route before updating.", file=sys.stderr)
            return 4
        save(a.pins, doc)
        print(f"pin_watch: {a.bump} pinned at {doc['pins'][a.bump]['commit'][:8]}")
        return 0

    changes, notes = check(doc, want_template=not a.no_template)
    fresh = []
    if a.orgs:
        fresh, org_notes = census([o.strip() for o in a.orgs.split(",") if o.strip()], doc)
        notes += org_notes
    md = report(changes, notes, len(doc["pins"]), not a.no_template, fresh)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(md)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"date": datetime.date.today().isoformat(), "pins": len(doc["pins"]),
                       "changes": changes, "notes": notes,
                       "published_not_pinned": fresh,
                       "head_moved_no_file_change": [c["repo"] for c in changes if c.get("head_only")]},
                      f, indent=1)
            f.write("\n")
    if a.pr_body:
        hit = next((c for c in changes if c["repo"] == a.pr_body), None)
        if hit is not None and hit.get("head_only"):
            sys.exit(head_only_refusal(a.pr_body))
        if hit is None:
            if any(f["repo"] == a.pr_body for f in fresh):
                sys.exit(census_refusal(a.pr_body, a.out))
            sys.exit(f"pin_watch: {a.pr_body} did not move (see {a.out})")
        print(pr_body(hit))
        return 0
    print(md)
    if notes and len(notes) == len(doc["pins"]):
        # nothing was read: a failed run, not a clean one. The workflow fails on any code outside 0/1.
        print(f"pin_watch: no pin could be checked ({len(notes)} unreadable) — this is not a clean run",
              file=sys.stderr)
        return 2
    # A head-only move is not a "moved": nothing we hold changed, and a nonzero exit with nothing to open
    # would fail the workflow over a README commit (docs/model-pins.md).
    return 1 if (fresh or any(not c.get("head_only") for c in changes)) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
