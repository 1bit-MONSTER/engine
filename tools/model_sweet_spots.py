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
"""model_sweet_spots.py -- pick the sweet spot for every model family we have a measured ladder for.

    ./model_sweet_spots.py --build BOARD.json [...] [--out registry/model-sweet-spots.json]
    ./model_sweet_spots.py --check          # registry agrees with its own arithmetic and the rule
    ./model_sweet_spots.py --self-test      # offline, no data files needed

The rule is the fleet's, not this tool's: an advertised quant must keep **>= 95 % of the next tokens the
same as full precision** (policies/an-advertised-quant-clears-95-percent-top-1.md). So the sweet spot of a
family is **the smallest file that clears that bar, confirmed by both neighbours** -- the rung below must
fail it and the rung above must still pass it. That gives one pick per family, decided by arithmetic on
measured rows, and it is the same question the publishing gate's box 5 asks ("the published artifact is
the measured sweet spot, both neighbours on one reference").

A family that never clears the bar gets **no sweet spot**: it is recorded `below-bar` with its best
same-top and the shortfall, never a pick. A family whose rows lack a same-top number is `unmeasured`.
Nothing here interpolates or estimates a quality figure; every number comes from a row in the board.
"""
import argparse
import json
import os
import sys

BAR = 95.0          # the house quality bar, in same-top percent
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_OUT = os.path.join(ROOT, "registry", "model-sweet-spots.json")


def rows_from(board):
    """Accept the board shapes we actually have: {'rows': [...]} or a bare list."""
    if isinstance(board, dict):
        return board.get("rows") or board.get("variants") or []
    return board


def norm(row):
    """One measured rung: label, size, bpw, same-top, kld, and the speeds we happen to have."""
    return {
        "label": row.get("label") or row.get("quant") or row.get("name") or row.get("id"),
        "gib": row.get("gib") if row.get("gib") is not None else row.get("size_gib"),
        "bpw": row.get("bpw"),
        "top1": row.get("top1") if row.get("top1") is not None else row.get("top1_pct"),
        "kld": row.get("kld") if row.get("kld") is not None else row.get("kld_mean"),
        "ppl": row.get("ppl"),
        "gsm": (row.get("gsm") or {}).get("correct") if isinstance(row.get("gsm"), dict) else row.get("gsm"),
        "tg": row.get("hrx_tg"), "pp": row.get("hrx_pp"),
        "serve": row.get("srv_code"), "mtp": row.get("mtp_code"),
        "family": row.get("family"),
    }


def ladder_key(r):
    """The family a row belongs to AS A LADDER. A `UD-*` quant and a bare `Q4_0` are the same model but not the
    same ladder: sorting them together put a 14.95 GiB `Q4_0` (93.1 % same-top) directly above a 14.30 GiB
    `UD-Q4_K_S` (95.9 %), which is not a neighbour in any monotone sense -- it is a different quantisation line
    that happens to sit between two rungs. Measured on the Qwen3.8-27B board, 2026-12-02."""
    fam = r["family"] or "unfiled"
    label = (r["label"] or "").lower()
    line = "ud" if label.startswith("ud-") else ("iq" if label.startswith("iq") else "plain")
    return f"{fam}:{line}"


def families(rows):
    out = {}
    for r in rows:
        r = norm(r)
        if r["label"] is None or r["gib"] is None:
            continue
        out.setdefault(ladder_key(r), []).append(r)
    for k in out:
        out[k].sort(key=lambda r: r["gib"])
    return out


def pick(fam, rows):
    """The smallest rung that clears BAR, confirmed by both neighbours."""
    ladder = [r for r in rows if r["top1"] is not None]
    if not ladder:
        return {"family": fam, "status": "unmeasured",
                "why": "no row carries a same-top number, so the bar cannot be tested"}
    passing = [r for r in ladder if r["top1"] >= BAR]
    if not passing:
        best = max(ladder, key=lambda r: r["top1"])
        return {"family": fam, "status": "below-bar",
                "best": {"label": best["label"], "top1": best["top1"], "gib": best["gib"]},
                "shortfall": round(BAR - best["top1"], 3),
                "why": "no rung of this family keeps %s %% of the next tokens; it has no sweet spot" % BAR}
    p = passing[0]
    lower = [r for r in ladder if r["gib"] < p["gib"]]
    upper = [r for r in ladder if r["gib"] > p["gib"]]
    below = max(lower, key=lambda r: r["gib"]) if lower else None
    above = min(upper, key=lambda r: r["gib"]) if upper else None
    if below is not None and below["top1"] >= BAR:
        return {"family": fam, "status": "ambiguous",
                "why": "a smaller rung also clears the bar (%s); the sort or the data is wrong" % below["label"]}
    if above is None:
        return {"family": fam, "status": "no-upper-neighbour", "pick": p,
                "why": "the pick is the largest rung, so one neighbour is missing (box 5 wants both)"}
    if above["top1"] < p["top1"]:
        # a bigger file with worse fidelity is a different line, not a neighbour: refuse to call it a ladder
        return {"family": fam, "status": "non-monotone",
                "pick": p, "neighbour_above": above["label"], "above_top1": above["top1"],
                "why": ("%s (%.2f GiB) is larger but keeps less (%s %% against %s %%), so the rows are not one "
                        "monotone ladder" % (above["label"], above["gib"], above["top1"], p["top1"]))}
    def gain(a, b):
        if a is None or a["kld"] is None or b["kld"] is None or b["gib"] == a["gib"]:
            return None
        return (a["kld"] - b["kld"]) / (b["gib"] - a["gib"])   # KLD removed per GiB added
    # Box 5 of the gate accepts a declared quality-first or speed-first choice as well as the rule's pick, so
    # the two alternatives are recorded WITH their arithmetic rather than argued in prose: quality-first is the
    # rung that buys the most KLD reduction per GiB added (the knee), speed-first is the fastest rung that still
    # clears the bar. Each is only recorded when it exists in the measured rows.
    def kld_per_gib(lo, hi):
        if not lo or lo["kld"] is None or hi["kld"] is None or hi["gib"] == lo["gib"]:
            return None
        return (lo["kld"] - hi["kld"]) / (hi["gib"] - lo["gib"])
    knee = None
    for lo, hi in zip(ladder, ladder[1:]):
        g = kld_per_gib(lo, hi)
        if g is None or hi["top1"] is None:
            continue
        if knee is None or g > knee[0]:
            knee = (g, hi)
    fastest = max([r for r in passing if r["tg"] is not None], key=lambda r: r["tg"], default=None)
    return {
        "family": fam,
        "status": "picked",
        "bar": BAR,
        "pick": {"label": p["label"], "gib": p["gib"], "bpw": p["bpw"], "top1": p["top1"],
                 "kld": p["kld"], "ppl": p["ppl"], "gsm": p["gsm"], "hrx_tg": p["tg"],
                 "hrx_pp": p["pp"], "serve_code": p["serve"], "mtp_code": p["mtp"]},
        "quality_first": ({"label": knee[1]["label"], "gib": knee[1]["gib"], "top1": knee[1]["top1"],
                           "kld": knee[1]["kld"], "kld_gain_per_gib": round(knee[0], 6),
                           "why": "the rung that removes the most KLD per GiB added (the knee of the ladder)"}
                          if knee else None),
        "speed_first": ({"label": fastest["label"], "gib": fastest["gib"], "top1": fastest["top1"],
                         "hrx_tg": fastest["tg"],
                         "why": "the fastest rung that still clears the same-top bar"}
                        if fastest else None),
        "neighbours": {"below": {"label": below["label"], "gib": below["gib"], "top1": below["top1"]} if below else None,
                       "above": {"label": above["label"], "gib": above["gib"], "top1": above["top1"]}},
        "rule": ("smallest rung clearing %s %% same-top, confirmed by both neighbours: the rung below "
                 "(%s, %.3f %%) fails the bar, the rung above (%s, %.3f %%) still clears it"
                 % (BAR, below["label"] if below else "-", below["top1"] if below else float("nan"),
                    above["label"], above["top1"])),
        "marginal": {"kld_per_gib_up_to_pick": gain(below, p), "kld_per_gib_above_pick": gain(p, above)},
    }


def build(boards, out_path, model=None):
    rows = []
    sources = []
    for b in boards:
        with open(b, encoding="utf-8") as fh:
            data = json.load(fh)
        rows += rows_from(data)
        sources.append(os.path.basename(b))
    fams = families(rows)
    recs = [pick(f, rs) for f, rs in sorted(fams.items())]
    doc = {
        "about": ("The sweet spot per model family: the smallest quant that keeps >= %s %% of the next tokens "
                  "identical to full precision, confirmed by both neighbours on one reference. Generated by "
                  "tools/model_sweet_spots.py from measured ladders; a family without a ladder is absent here "
                  "rather than estimated." % BAR),
        "bar": BAR,
        "model": model,
        "sources": sources,
        "families": recs,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, sort_keys=False)
        f.write("\n")
    picked = [r for r in recs if r["status"] == "picked"]
    print(f"wrote {out_path}: {len(recs)} family(ies), {len(picked)} with a sweet spot, "
          f"{sum(1 for r in recs if r['status'] == 'below-bar')} below the bar, "
          f"{sum(1 for r in recs if r['status'] == 'unmeasured')} unmeasured")
    for r in picked:
        p = r["pick"]
        print(f"  {r['family']:10s} -> {p['label']:12s} {p['gib']:6.2f} GiB  {p['top1']:.3f} %% same-top  "
              f"KLD {p['kld']}")
    return 0


def check(out_path=DEFAULT_OUT):
    with open(out_path, encoding="utf-8") as fh:
        doc = json.load(fh)
    bad = []
    for r in doc["families"]:
        if r["status"] != "picked":
            if "pick" in r and r["status"] != "no-upper-neighbour":
                bad.append(f"{r['family']}: a {r['status']} family carries a pick")
            continue
        p, nb = r["pick"], r["neighbours"]
        if p["top1"] < doc["bar"]:
            bad.append(f"{r['family']}: pick {p['label']} is below the bar ({p['top1']})")
        if nb.get("below") and nb["below"]["top1"] >= doc["bar"]:
            bad.append(f"{r['family']}: a smaller rung also clears the bar ({nb['below']['label']})")
        if not nb.get("above"):
            bad.append(f"{r['family']}: no upper neighbour, so box 5 cannot be satisfied")
    if bad:
        print("sweet-spot registry FAILED:")
        for b in bad:
            print("  " + b)
        return 1
    n = sum(1 for r in doc["families"] if r["status"] == "picked")
    print(f"sweet-spot registry ok: {len(doc['families'])} family(ies), {n} pick(s), bar {doc['bar']} %")
    return 0


def self_test():
    ok = True
    def t(cond, label):
        nonlocal ok
        print(("  [PASS] " if cond else "  [FAIL] ") + label)
        ok = ok and cond
    # a ladder whose knee is the middle rung
    ladder = {"rows": [
        {"label": "Q2", "gib": 6.0, "top1": 88.0, "kld": 0.30, "family": "fam"},
        {"label": "Q4", "gib": 14.0, "top1": 95.9, "kld": 0.0097, "family": "fam"},
        {"label": "Q6", "gib": 20.0, "top1": 98.6, "kld": 0.0012, "family": "fam"}]}
    fams = families(rows_from(ladder))
    rec = pick(next(iter(fams)), next(iter(fams.values())))
    t(rec["status"] == "picked", "a ladder with a clearing rung yields a pick")
    t(rec["pick"]["label"] == "Q4", "the pick is the SMALLEST rung that clears the bar, not the best one")
    t(rec["neighbours"]["below"]["label"] == "Q2" and rec["neighbours"]["above"]["label"] == "Q6",
      "both neighbours are recorded (box 5 needs them)")
    t(rec["marginal"]["kld_per_gib_up_to_pick"] is not None, "the marginal arithmetic is computed from the rows")
    # a family that never clears the bar
    low = {"rows": [{"label": "T1", "gib": 5.5, "top1": 76.5, "kld": 0.359, "family": "tern"},
                    {"label": "T2", "gib": 14.1, "top1": 76.5, "kld": 0.359, "family": "tern"}]}
    _f2 = families(rows_from(low)); rec2 = pick(next(iter(_f2)), next(iter(_f2.values())))
    t(rec2["status"] == "below-bar" and "pick" not in rec2, "a family below the bar gets NO pick")
    t(rec2["shortfall"] > 0, "the shortfall is recorded rather than hidden")
    # rows with no same-top number
    _f3 = families(rows_from({"rows": [{"label": "a", "gib": 1.0, "family": "x"}]})); rec3 = pick(next(iter(_f3)), next(iter(_f3.values())))
    t(rec3["status"] == "unmeasured", "a family with no same-top number is unmeasured, not picked")
    # largest rung passing: one neighbour is missing
    top = {"rows": [{"label": "L1", "gib": 1.0, "top1": 90.0, "kld": 1.0, "family": "top"},
                    {"label": "L2", "gib": 2.0, "top1": 96.0, "kld": 0.5, "family": "top"}]}
    _f4 = families(rows_from(top)); rec4 = pick(next(iter(_f4)), next(iter(_f4.values())))
    t(rec4["status"] == "no-upper-neighbour", "a pick at the top of the ladder is refused (one neighbour missing)")
    # a UD- quant and a bare quant are the same model but not the same ladder
    mixed = {"rows": [{"label": "UD-Q4_K_S", "gib": 14.3, "top1": 95.9, "kld": 0.0097, "family": "m"},
                      {"label": "UD-Q4_K_M", "gib": 15.3, "top1": 96.5, "kld": 0.0069, "family": "m"},
                      {"label": "Q4_0", "gib": 14.95, "top1": 93.1, "kld": 0.0251, "family": "m"}]}
    fm = families(rows_from(mixed))
    t(len(fm) == 2, "a UD- ladder and a bare-quant line are separated (%d ladder(s))" % len(fm))
    print("model_sweet_spots self-test: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", nargs="+", metavar="BOARD")
    ap.add_argument("--model", help="the model these boards measure (recorded in the registry)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.check:
        return check(a.out)
    if not a.build:
        ap.error("nothing to do: pass --build BOARD.json (or --check / --self-test)")
    return build(a.build, a.out, a.model)


if __name__ == "__main__":
    sys.exit(main())
