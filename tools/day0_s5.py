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
"""day0_s5.py: day-0 stage S5 as one command (~/briefs/DAY0-SUPPORT.md; design ~/briefs/DAY0-S5-DESIGN.md).

S5 is bookkeeping over measurements the earlier stages made: it writes no number of its own and refuses when an input
is missing. It prepares, in the working trees, what "in the next RC" needs for a new model:
  1. models/pins.json: the HF repo pinned at a commit, with ONLY the files we take (tools/pin_watch.py's entry)
  2. the Lemonade fork's catalogue entry (src/cpp/resources/server_models.json): <Name> -> {checkpoint repo:file,
     recipe onebit, labels, size in decimal GB from the pinned file, suggested}
  3. `suggested`: false until S4 measured the sweet spot (orchestrator 2026-12-04): with a ladder board, the pick of
     tools/model_sweet_spots.py --build (into a temporary file - registry/model-sweet-spots.json holds ONE model and
     is not overwritten here) must match the entry's variant at >= 95 % same-top-1; a re-run with the board flips an
     existing -1bit entry. Names are <Model>-1bit, and Lemonade's own entries are never touched (Lemonade leads).
  4. the Loom route is NOT written here: it lands after the model passed the gate (engine#3158); with a gate log that
     says PASS, the route PR is printed as the next step
  5. checks: its own invariants + tools/loom_cards.py --check + tools/model_sweet_spots.py --check
Nothing is pushed or opened. Without --write it only prints what it would change.

  day0_s5.py REPO (--gguf FILE | --variant TAG) --name NAME --labels chat[,..] --fork LEMONADE_CHECKOUT
             [--mmproj FILE] [--extra FILE ...] [--used-for TEXT] [--board BOARD.json] [--route-gate LOG] [--pin-json F] [--write]
  day0_s5.py --self-test
"""
import argparse
import contextlib
import datetime
import io
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PINS = os.path.join(ROOT, "models", "pins.json")
CATALOGUE = os.path.join("src", "cpp", "resources", "server_models.json")
LABELS = {"chat", "reasoning", "tool-calling", "coding", "vision", "embeddings", "reranking", "mtp", "hot"}


class Refuse(Exception):
    pass


def read_text(path):
    with open(path) as fh:
        return fh.read()


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def write_text(path, text):
    with open(path, "w") as fh:
        fh.write(text)


def gb(size_bytes):
    """The catalogue's `size`: decimal GB (lemon/model_size.h), three significant figures like the existing entries."""
    return float("%.3g" % (size_bytes / 1e9))


def fetch_pin(repo, pin_json=None):
    if pin_json:
        doc = read_json(pin_json)
        if repo not in doc:
            raise Refuse("%s has no entry for %s (a saved pin_watch --pin output for another repo?)" % (pin_json, repo))
        return doc[repo]
    out = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "tools", "pin_watch.py"), "--pin", repo],
                         capture_output=True, text=True, timeout=600)
    if out.returncode != 0:
        raise Refuse("pin_watch --pin %s failed: %s" % (repo, out.stderr.strip()[-300:]))
    return json.loads(out.stdout)[repo]


def plan_pin(pins_doc, repo, entry, take, used_for, today):
    files = entry.get("files", {})
    missing = [f for f in take if f not in files]
    if missing:
        raise Refuse("not in %s at %s: %s" % (repo, entry.get("commit", "?")[:12], ", ".join(missing)))
    have = pins_doc["pins"].get(repo)
    if have and have["commit"] != entry["commit"]:
        raise Refuse("%s is pinned at %s, upstream is at %s: moving a pin is a decision (docs/model-pins.md), not S5"
                     % (repo, have["commit"][:12], entry["commit"][:12]))
    new = {"commit": entry["commit"], "pinned": today, "used_for": list(have["used_for"]) if have else [],
           "files": dict(have["files"]) if have else {}}
    for f in take:
        new["files"][f] = files[f]
    if used_for not in new["used_for"]:
        new["used_for"].append(used_for)
    return new


def resolve(entry, gguf=None, variant=None):
    """-> (checkpoint suffix, [files]). A split GGUF is all its shards; a variant (Lemonade's repo:TAG form, e.g.
    UD-Q4_K_XL) is every model file whose path carries the tag as a path part or a -TAG/.TAG name part."""
    files = entry.get("files", {})
    if gguf:
        import re
        m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", gguf)
        if m:
            shards = ["%s-%05d-of-%s.gguf" % (m.group(1), i, m.group(2)) for i in range(1, int(m.group(2)) + 1)]
            return gguf, shards
        return gguf, [gguf]
    import re
    pat = re.compile(r"(^|/|-|\.)" + re.escape(variant) + r"(/|-|\.|$)")
    hit = sorted(f for f in files if f.endswith(".gguf") and pat.search(f) and "mmproj" not in f and "/mtp-" not in f
                 and not os.path.basename(f).startswith("mtp-"))
    if not hit:
        raise Refuse("no file of variant %r in the repo" % variant)
    return variant, hit


def measured_ok(sweet, variant):
    """-> (ok, why): a family of the built sweet-spot document picked EXACTLY this variant at or above its bar.

    Exact, never a substring (review cl-pragent #3787): Q4_K_M must not ride on UD-Q4_K_M's measurement, nor Q2_K on
    UD-Q2_K_XL's - the 95 % bar is the owner's rule for anything we advertise. A --gguf entry (a file path) has no
    variant tag to compare, and a path rule would read UD-Q4_K_XL as Q4_K_XL, so only a --variant entry can flip."""
    if not variant or variant.endswith(".gguf"):
        return False, "a --gguf entry is not matched to a ladder rung; give --variant <tag> to flip `suggested`"
    for fam in sweet.get("families", []):
        p = fam.get("pick") or {}
        if fam.get("status") == "picked" and p.get("label", "") == variant \
                and p.get("top1", 0) >= max(95.0, sweet.get("bar", 95.0)):
            return True, "%s picked %s at %.3f %% same-top-1" % (fam["family"], p["label"], p["top1"])
    picks = ", ".join("%s=%s" % (f["family"], (f.get("pick") or f.get("best") or {}).get("label")) for f in sweet.get("families", []))
    return False, "no picked family matches %r at the bar (%s)" % (variant, picks or "no families")


def plan_catalogue(cat, name, repo, gguf, labels, size_bytes, mmproj=None):
    if not name.endswith("-1bit"):
        raise Refuse("a day-0 catalogue name is <Model>-1bit (orchestrator 2026-12-04): %r; Lemonade's own entries are "
                     "never written by S5" % name)
    if name in cat:
        raise Refuse("the fork catalogue already has %r" % name)
    bad = [l for l in labels if l not in LABELS]
    if bad:
        raise Refuse("unknown label(s) %s (known: %s)" % (", ".join(bad), ", ".join(sorted(LABELS))))
    if "chat" not in labels and "embeddings" not in labels and "reranking" not in labels:
        raise Refuse("a catalogue entry needs a kind: chat, embeddings or reranking")
    e = {"checkpoint": "%s:%s" % (repo, gguf)}
    if mmproj:
        e["mmproj"] = mmproj
    e.update({"recipe": "onebit", "labels": labels, "size": gb(size_bytes), "suggested": False})
    return e


def dump(doc, indent):
    return json.dumps(doc, indent=indent, ensure_ascii=False) + "\n"


def run(a):
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    labels = [l.strip() for l in a.labels.split(",") if l.strip()]
    if bool(a.gguf) == bool(a.variant):
        raise Refuse("give exactly one of --gguf FILE or --variant TAG")
    pins_path = a.pins or PINS
    pins_doc = read_json(pins_path)
    if dump(pins_doc, 1) != read_text(pins_path):
        raise Refuse("%s does not re-dump byte for byte (indent 1): refusing to rewrite it" % pins_path)
    cat_path = os.path.join(a.fork, CATALOGUE)
    cat = read_json(cat_path)
    original = read_text(cat_path)
    indent = next((n for n in (2, 4) if dump(cat, n) == original), None)
    if indent is None:
        raise Refuse("%s does not re-dump byte for byte (indent 2 or 4): refusing to rewrite it" % cat_path)
    entry = fetch_pin(a.repo, a.pin_json)
    ck, model_files = resolve(entry, a.gguf, a.variant)
    take = model_files + ([a.mmproj] if a.mmproj else []) + list(a.extra or [])
    used_for = a.used_for or "day0: Lemonade catalogue %s (onebit)" % a.name
    new_pin = plan_pin(pins_doc, a.repo, entry, take, used_for, today)
    # `size` counts the projector too: upstream's own Qwen4-35B-A3B-GGUF entry (UD-Q4_K_XL + mmproj-F16) says 37.1 =
    # its two shards (36.2) + mmproj-F16 (0.90)
    sized = model_files + ([a.mmproj] if a.mmproj else [])
    sweet = None
    if a.sweet_json:
        sweet = read_json(a.sweet_json)
    elif a.board:
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False).name
        r = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "tools", "model_sweet_spots.py"), "--build", a.board,
                            "--model", a.repo, "--out", tmp], capture_output=True, text=True)
        if r.returncode != 0:
            raise Refuse("model_sweet_spots --build %s failed: %s" % (a.board, (r.stderr or r.stdout).strip()[-300:]))
        sweet = read_json(tmp)
    flip, why = measured_ok(sweet, ck) if sweet else (False, "no ladder board (S4 pending)")
    existing = cat.get(a.name)
    if existing is not None:
        if not (a.name.endswith("-1bit") and existing.get("recipe") == "onebit"
                and existing.get("checkpoint") == "%s:%s" % (a.repo, ck)):
            raise Refuse("the fork catalogue already has %r, and it is not this -1bit entry" % a.name)
        if not sweet:
            raise Refuse("%r exists; a re-run only flips `suggested` and needs a ladder board" % a.name)
        new_cat = dict(existing, suggested=flip)
    else:
        new_cat = plan_catalogue(cat, a.name, a.repo, ck, labels, sum(entry["files"][f]["size"] for f in sized), a.mmproj)
        new_cat["suggested"] = flip
    print("1 pin      %s @ %s: %s" % (a.repo, new_pin["commit"][:12], ", ".join(take)))
    print("2 catalogue %s = %s" % (a.name, json.dumps(new_cat)))
    print("3 suggested=%s: %s" % ("true" if flip else "false", why))
    if a.route_gate:
        txt = read_text(a.route_gate)
        if "PASS" in txt and "FAIL" not in txt:
            print("4 route: gate PASS in %s - next: the loom-routes PR (cl-hyperloom), not written by S5" % a.route_gate)
        else:
            print("4 route: gate log %s is not a clean PASS - no route" % a.route_gate)
    else:
        print("4 route: no gate log (S3 pending) - no route")
    if not a.write:
        print("dry run: nothing written (--write to apply)")
        return 0
    before = {pins_path: read_text(pins_path), cat_path: read_text(cat_path)}
    pins_doc["pins"][a.repo] = new_pin
    pins_doc["pins"] = dict(sorted(pins_doc["pins"].items()))
    write_text(pins_path, dump(pins_doc, 1))
    cat[a.name] = new_cat
    write_text(cat_path, dump(cat, indent))
    print("wrote %s and %s" % (pins_path, cat_path))
    rc = 0
    checks = [[sys.executable, "-I", os.path.join(ROOT, "tools", "loom_cards.py"), "--check"],
              [sys.executable, "-I", os.path.join(ROOT, "tools", "model_sweet_spots.py"), "--check"]]
    checks += [c.split() for c in (a.extra_check or [])]
    for c in checks:
        rc |= subprocess.call(c)
    if rc != 0:
        # a failed check leaves nothing half-done: both files go back to what they were (review cl-pragent, #3787)
        for path, text in before.items():
            write_text(path, text)
        raise Refuse("a check failed after the write; %s and %s restored" % (pins_path, cat_path))
    return 0


def self_test():
    fails = []
    checks_run = 0
    t = tempfile.mkdtemp()
    fork = os.path.join(t, "fork"); os.makedirs(os.path.join(fork, os.path.dirname(CATALOGUE)))
    cat = {"Old-1bit": {"checkpoint": "a/b:c.gguf", "recipe": "onebit", "labels": ["chat"], "size": 1.0, "suggested": True}}
    write_text(os.path.join(fork, CATALOGUE), dump(cat, 4))
    pins = {"about": "x", "pins": {"z/old": {"commit": "1" * 40, "pinned": "2026-01-01", "used_for": ["u"], "files": {}}}}
    pf = os.path.join(t, "pins.json"); write_text(pf, dump(pins, 1))
    fetched = {"q/Model-GGUF": {"commit": "2" * 40, "files": {
        "M-Q4.gguf": {"lfs": True, "oid": "3" * 64, "size": 21234567890, "template_sha256": "4" * 64},
        "BF16/M-BF16-00001-of-00002.gguf": {"lfs": True, "oid": "5" * 64, "size": 36e9, "template_sha256": None},
        "UD-Q4_K_XL/M-UD-Q4_K_XL-00001-of-00002.gguf": {"lfs": True, "oid": "6" * 64, "size": 24.72e9, "template_sha256": "7" * 64},
        "UD-Q4_K_XL/M-UD-Q4_K_XL-00002-of-00002.gguf": {"lfs": True, "oid": "8" * 64, "size": 12.38e9, "template_sha256": None},
        "UD-Q4_K_S/M-UD-Q4_K_S-00001-of-00001.gguf": {"lfs": True, "oid": "a" * 64, "size": 2e10, "template_sha256": None},
        "mmproj-F16.gguf": {"lfs": True, "oid": "b" * 64, "size": 9e8, "template_sha256": None},
        "MTP/mtp-M-Q8_0.gguf": {"lfs": True, "oid": "c" * 64, "size": 2e9, "template_sha256": None}}}}
    fj = os.path.join(t, "pin.json"); write_text(fj, json.dumps(fetched))

    def go(*extra):
        p = ap()
        return run(p.parse_args(["q/Model-GGUF", "--gguf", "M-Q4.gguf", "--name", "Model-1bit", "--labels", "chat,reasoning",
                                 "--fork", fork, "--pins", pf, "--pin-json", fj] + list(extra)))

    def check(name, ok):
        nonlocal checks_run
        checks_run += 1
        (None if ok else fails.append(name))

    def expect_refusal(why, args):
        """The refusal IS the behaviour under test: Refuse is the expected outcome, anything else a failure."""
        nonlocal checks_run
        checks_run += 1
        try:
            run(ap().parse_args(args))
        except Refuse:
            return
        fails.append("refuses " + why)

    with contextlib.redirect_stdout(io.StringIO()):
        check("dry run returns 0", go() == 0)
        check("dry run writes nothing", read_json(pf) == pins and read_json(os.path.join(fork, CATALOGUE)) == cat)
        try:
            go("--write")
        except Refuse as e:   # the main write path must succeed; a refusal here is a self-test failure, not ignored
            fails.append("the --write run refused: %s" % e)
        c = read_json(os.path.join(fork, CATALOGUE))
        p = read_json(pf)["pins"]
        check("catalogue entry written", c.get("Model-1bit", {}).get("checkpoint") == "q/Model-GGUF:M-Q4.gguf")
        check("size is decimal GB, 3 significant figures", c.get("Model-1bit", {}).get("size") == 21.2)
        check("recipe onebit + labels", c.get("Model-1bit", {}).get("recipe") == "onebit" and c["Model-1bit"]["labels"] == ["chat", "reasoning"])
        check("suggested is false before S4", c.get("Model-1bit", {}).get("suggested") is False)
        check("existing catalogue entries kept", "Old-1bit" in c)
        check("pin takes ONLY the named file", list(p.get("q/Model-GGUF", {}).get("files", {})) == ["M-Q4.gguf"])
        check("pin commit + used_for", p["q/Model-GGUF"]["commit"] == "2" * 40 and "Model-1bit" in p["q/Model-GGUF"]["used_for"][0])
        check("pins file still re-dumps byte for byte", dump(read_json(pf), 1) == read_text(pf))
        base = ["--fork", fork, "--pins", pf, "--pin-json", fj]
        for bad, why in ((["--labels", "chat,bogus"], "an unknown label"),
                         (["--labels", "reasoning"], "no kind label")):
            expect_refusal(why, ["q/Model-GGUF", "--gguf", "M-Q4.gguf", "--name", "Other-1bit"] + base + bad)
        expect_refusal("a re-run of an existing entry without a board",
                       ["q/Model-GGUF", "--gguf", "M-Q4.gguf", "--name", "Model-1bit", "--labels", "chat,reasoning"] + base)
        expect_refusal("a file not in the repo", ["q/Model-GGUF", "--gguf", "nope.gguf", "--name", "N2-1bit", "--labels", "chat"] + base)
        run(ap().parse_args(["q/Model-GGUF", "--variant", "UD-Q4_K_XL", "--mmproj", "mmproj-F16.gguf", "--name", "V-1bit",
                             "--labels", "chat,vision", "--fork", fork, "--pins", pf, "--pin-json", fj, "--write"]))
        c = read_json(os.path.join(fork, CATALOGUE)); p = read_json(pf)["pins"]
        v = c.get("V-1bit", {})
        check("variant: checkpoint repo:TAG", v.get("checkpoint") == "q/Model-GGUF:UD-Q4_K_XL")
        check("variant: size = all shards + the projector (38.0, not the first shard's 24.7)", v.get("size") == 38.0)
        check("variant: mmproj field", v.get("mmproj") == "mmproj-F16.gguf")
        fl = set(p["q/Model-GGUF"]["files"])
        check("variant: both shards + the projector pinned, not K_S / MTP / BF16",
              {"UD-Q4_K_XL/M-UD-Q4_K_XL-00001-of-00002.gguf", "UD-Q4_K_XL/M-UD-Q4_K_XL-00002-of-00002.gguf",
               "mmproj-F16.gguf"} <= fl and not any(("K_S" in f) or ("mtp-" in f) or ("BF16" in f) for f in fl))
        sj = os.path.join(t, "sweet.json")
        write_text(sj, json.dumps({"bar": 95.0, "families": [{"family": "unsloth:ud", "status": "picked", "pick": {"label": "UD-Q4_K_XL", "top1": 96.1}}]}))
        run(ap().parse_args(["q/Model-GGUF", "--variant", "UD-Q4_K_XL", "--name", "V-1bit", "--labels", "chat", "--fork", fork,
                             "--pins", pf, "--pin-json", fj, "--sweet-json", sj, "--write"]))
        v = read_json(os.path.join(fork, CATALOGUE))["V-1bit"]
        check("S4 pick >= 95 % flips an existing -1bit entry to suggested, keeping its fields", v["suggested"] is True and v["mmproj"] == "mmproj-F16.gguf")
        write_text(sj, json.dumps({"bar": 95.0, "families": [{"family": "unsloth:ud", "status": "picked", "pick": {"label": "UD-Q5_K_M", "top1": 97.0}}]}))
        run(ap().parse_args(["q/Model-GGUF", "--variant", "UD-Q4_K_XL", "--name", "V-1bit", "--labels", "chat", "--fork", fork,
                             "--pins", pf, "--pin-json", fj, "--sweet-json", sj, "--write"]))
        check("a pick of ANOTHER variant leaves it unsuggested", read_json(os.path.join(fork, CATALOGUE))["V-1bit"]["suggested"] is False)
        # review cl-pragent #3787: exact match only - a plain quant never rides on a UD rung's measurement
        def sw(label):
            return {"bar": 95.0, "families": [{"family": "f", "status": "picked", "pick": {"label": label, "top1": 97.0}}]}
        for ck_, pick, want in (("Q4_K_M", "UD-Q4_K_M", False), ("Q4_K", "UD-Q4_K_XL", False), ("Q2_K", "UD-Q2_K_XL", False),
                                ("UD-Q4_K_XL", "UD-Q4_K_XL", True),
                                ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "UD-Q4_K_XL", False)):
            check("measured_ok(%s, pick %s) is %s" % (ck_, pick, want), measured_ok(sw(pick), ck_)[0] is want)
        check("below the bar never flips", measured_ok({"bar": 95.0, "families": [{"family": "f", "status": "picked",
              "pick": {"label": "UD-Q4_K_XL", "top1": 94.99}}]}, "UD-Q4_K_XL")[0] is False)
        expect_refusal("a name that is not -1bit", ["q/Model-GGUF", "--gguf", "M-Q4.gguf", "--name", "Model-GGUF", "--labels", "chat"] + base)
        before_c, before_p = read_text(os.path.join(fork, CATALOGUE)), read_text(pf)
        expect_refusal("after a failing check", ["q/Model-GGUF", "--gguf", "UD-Q4_K_S/M-UD-Q4_K_S-00001-of-00001.gguf", "--name",
                                                 "F-1bit", "--labels", "chat", "--write", "--extra-check", "false"] + base)
        check("a failing check restores both files", read_text(os.path.join(fork, CATALOGUE)) == before_c and read_text(pf) == before_p)
        expect_refusal("a repo the pin json lacks", ["q/Absent", "--gguf", "x.gguf", "--name", "A-1bit", "--labels", "chat"] + base)
        # The current fork uses two spaces. Older catalogues use four.
        cat_path = os.path.join(fork, CATALOGUE)
        two = dump(read_json(cat_path), 2)
        write_text(cat_path, two)
        other = ["q/Model-GGUF", "--gguf", "M-Q4.gguf", "--name", "New-1bit", "--write"] + base
        try:
            run(ap().parse_args(other))
            updated = read_json(cat_path)
            check("new row keeps the two-space catalogue format", "New-1bit" in updated
                  and read_text(cat_path) == dump(updated, 2))
            del updated["New-1bit"]
            check("prior rows round-trip exactly", dump(updated, 2) == two)
        except Refuse as e:
            fails.append("two-space catalogue rejected: %s" % e)
        malformed = two.replace("\n  ", "\n   ", 1)
        write_text(cat_path, malformed)
        saved = read_text(pf)
        expect_refusal("mixed indentation", other)
        check("format refusal leaves both files alone", read_text(cat_path) == malformed and read_text(pf) == saved)
        write_text(cat_path, two)
        low = sw("Q8_0")
        low["bar"] = 90.0
        low["families"][0]["pick"]["top1"] = 94.0
        check("a lower input bar cannot relax the 95 percent floor", not measured_ok(low, "Q8_0")[0])
        moved = dict(fetched); moved["q/Model-GGUF"] = dict(fetched["q/Model-GGUF"], commit="9" * 40)
        write_text(fj, json.dumps(moved))
        expect_refusal("moving an existing pin", ["q/Model-GGUF", "--gguf", "M-Q4.gguf", "--name", "N3-1bit", "--labels", "chat"] + base)
    for f in fails:
        print("FAIL:", f)
    print("day0_s5 self-test: %d checks, %d failed" % (checks_run, len(fails)))
    return 1 if fails else 0


def ap():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("repo", nargs="?")
    p.add_argument("--gguf")
    p.add_argument("--variant", help="Lemonade's repo:TAG form, e.g. UD-Q4_K_XL (all shards)")
    p.add_argument("--mmproj")
    p.add_argument("--name")
    p.add_argument("--labels", default="chat")
    p.add_argument("--fork")
    p.add_argument("--extra", nargs="*")
    p.add_argument("--used-for")
    p.add_argument("--board")
    p.add_argument("--sweet-json", help=argparse.SUPPRESS)   # a built model_sweet_spots document (self-test)
    p.add_argument("--route-gate")
    p.add_argument("--pin-json", help="a saved tools/pin_watch.py --pin output (offline)")
    p.add_argument("--pins", help="models/pins.json (default: the tree's)")
    p.add_argument("--write", action="store_true")
    p.add_argument("--extra-check", action="append", help=argparse.SUPPRESS)   # the self-test forces a failing check
    p.add_argument("--self-test", action="store_true")
    return p


def main():
    a = ap().parse_args()
    if a.self_test:
        return self_test()
    for k in ("repo", "name", "fork"):
        if not getattr(a, k):
            ap().error("needs %s" % k)
    try:
        return run(a)
    except Refuse as e:
        print("day0_s5: REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
