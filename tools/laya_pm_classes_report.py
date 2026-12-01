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
"""Reports docs/laya-pm-classes.md: the router measured on tests/data/laya_pm_classes/cases.json.

It scores nothing itself. The numbers come from the engine's own harnesses, and this tool only
reduces their output:

  1bit route --laya-models config/laya-models-pm.json --eval cases.jsonl --per-case per5.jsonl
      the roster table's own 5-class question, the path `1bit serve --laya-models` takes
  laya_classify_eval <ckpt> cases4.json --per-case  (stderr)
      the 4-class production classifier (laya::classify_request), with its 1024-character gate

    python3 tools/laya_pm_classes_report.py --cases tests/data/laya_pm_classes/cases.json \
        --per5 per5.jsonl --per4 per4.err

Options are quantified against the same cases: the rule layer (tools/laya_pm_preclass.py), a
re-mapping of the four Laya classes (shipped and best-possible), and the headroom left for training.
"""
import argparse
import collections
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import laya_pm_preclass  # noqa: E402

CLASSES = ["code", "plan", "tool", "answer", "retrieve"]
LAYA = ["code", "prose", "short", "long_doc"]
FLOOR = 0.16
# config/pm-experts.json, pm.routes + the fact that an empty name leaves it to the PM
SHIPPED = {"code": "code", "prose": "reasoning", "long_doc": "code-heavy", "short": None}
# docs/laya-models-pm.md: what the roster's class asks for, as an executor name
ROSTER_EXEC = {"code": "Qwen3-Coder-30B-A3B-HRX", "plan": "ZAYA1-8B-PM", "tool": "none",
               "answer": "ZAYA1-8B-PM", "retrieve": "Qwen3.8-27B-NVFP4-HRX"}


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def read_per5(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_per4(path):
    """laya_classify_eval --per-case lines, in case order (it never skips a case)."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r"per-case: want=(\S+)\s+got=(\S+)\s+conf=([\d.]+)\s+code=([\d.]+)\s+"
                         r"prose=([\d.]+)\s+short=([\d.]+)", line)
            if m:
                rows.append({"want": m.group(1), "got": m.group(2), "conf": float(m.group(3)),
                             "code": float(m.group(4)), "prose": float(m.group(5)),
                             "short": float(m.group(6))})
    return rows


def matrix(truth, chosen, labels_r, labels_c):
    m = {r: {c: 0 for c in labels_c} for r in labels_r}
    for t, c in zip(truth, chosen):
        m[t][c] += 1
    return m


def show_matrix(m, labels_r, labels_c, title):
    print("\n### %s\n" % title)
    print("| true \\ chosen | %s | n | recall |" % " | ".join("`%s`" % c for c in labels_c))
    print("|---|%s---|---|" % ("---|" * len(labels_c)))
    for r in labels_r:
        n = sum(m[r].values())
        hit = m[r].get(r, 0)
        cells = []
        for c in labels_c:
            v = m[r][c]
            cells.append("**%d**" % v if c == r and v else str(v))
        print("| `%s` | %s | %d | %.0f%% |" % (r, " | ".join(cells), n, pct(hit, n)))
    # precision is only defined for a class that is both a truth and a choice (pass A); in pass B
    # the four Laya classes are choices only, so the column stays empty
    prec = []
    for c in labels_c:
        col = sum(m[x][c] for x in labels_r)
        prec.append("%.2f" % (m[c][c] / col) if col and c in m else "—")
    print("| **precision** | %s | | |" % " | ".join(prec))


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", default="tests/data/laya_pm_classes/cases.json")
    ap.add_argument("--per5", default="")
    ap.add_argument("--per4", default="")
    ap.add_argument("--floor", type=float, default=FLOOR)
    ap.add_argument("--json-summary", action="store_true",
                    help="one JSON object of the figures docs/laya-pm-classes.md quotes")
    a = ap.parse_args(argv)
    summary = {"n": 0}
    with open(a.cases) as f:
        doc = json.load(f)
    cases = {c["id"]: c for c in doc["cases"]}
    order = [c["id"] for c in doc["cases"]]
    summary["n"] = len(order)
    print("corpus: %d cases, %s" % (len(order), ", ".join(
        "%s %d" % (k, v) for k, v in doc["counts"].items())))
    fam = doc.get("families", {})
    if fam:
        print("families: " + ", ".join("%s %d" % (k, v) for k, v in fam.items()))

    # ── the corpus itself
    print("\n### Corpus\n")
    print("| class | n | dev | test | text chars p50 | >=1024 chars |")
    print("|---|---|---|---|---|---|")
    for cls in CLASSES:
        xs = [cases[i] for i in order if cases[i]["class"] == cls]
        lens = [len(x["text"]) for x in xs]
        print("| `%s` | %d | %d | %d | %d | %d |" % (
            cls, len(xs), sum(1 for x in xs if x["split"] == "dev"),
            sum(1 for x in xs if x["split"] == "test"),
            int(statistics.median(lens)), sum(1 for l in lens if l >= 1024)))

    # ── the roster table's own question
    rows = ids = truth = chosen = conf = gated = None
    rows4 = truth4 = got4 = conf4 = gated4 = None
    if a.per5:
        rows = read_per5(a.per5)
        by_id = {r["src"]: r for r in rows}
        ids = [i for i in order if i in by_id]
        truth = [cases[i]["class"] for i in ids]
        chosen = [by_id[i]["chosen"] for i in ids]
        conf = [by_id[i]["confidence"] for i in ids]
        gated = [by_id[i]["gated"] for i in ids]
        n = len(ids)
        ok = sum(1 for t, c in zip(truth, chosen) if t == c)
        summary.update(passA_acc=pct(ok, n), passA_conf=statistics.mean(conf),
                       passA_below_floor=sum(1 for c in conf if c < a.floor))
        print("\n**Pass A — `1bit route --laya-models config/laya-models-pm.json --eval`** "
              "(the roster's own 5-class question, the path `serve --laya-models` takes): "
              "**%d/%d = %.1f%%**, %d size-gated." % (ok, n, pct(ok, n), sum(1 for g in gated if g)))
        show_matrix(matrix(truth, chosen, CLASSES, CLASSES), CLASSES, CLASSES,
                    "Pass A: confusion over the five roster classes")
        print("\n### Pass A: confidence per class (the floor is %.2f)\n" % a.floor)
        print("| true class | n | mean conf | p50 | p90 | max | below floor | routed below floor "
              "among those it got right |")
        print("|---|---|---|---|---|---|---|---|")
        for cls in CLASSES:
            cs = [(conf[k], truth[k] == chosen[k]) for k in range(n) if truth[k] == cls]
            if not cs:
                continue
            vals = sorted(c for c, _ in cs)
            below = sum(1 for c, _ in cs if c < a.floor)
            right_below = sum(1 for c, h in cs if c < a.floor and h)
            print("| `%s` | %d | %.3f | %.3f | %.3f | %.3f | %d (%.0f%%) | %d |" % (
                cls, len(cs), statistics.mean(vals), vals[len(vals) // 2],
                vals[int(len(vals) * 0.9) - 1 if len(vals) > 1 else 0], vals[-1],
                below, pct(below, len(cs)), right_below))
        all_below = sum(1 for c in conf if c < a.floor)
        print("\nall cases below the %.2f floor: **%d/%d = %.0f%%**; mean confidence %.3f; "
              "mean top probability %.3f" % (
                  a.floor, all_below, n, pct(all_below, n), statistics.mean(conf),
                  statistics.mean(by_id[i]["probabilities"][chosen[k]]
                                  for k, i in enumerate(ids))))

    # ── the production 4-class classifier
    if a.per4:
        rows4 = read_per4(a.per4)
        if len(rows4) != len(order):
            print("\n!! pass B: %d per-case lines for %d cases (%s)" % (len(rows4), len(order), a.per4),
                  file=sys.stderr)
            rows4 = rows4[:len(order)]
        truth4 = [cases[i]["class"] for i in order[:len(rows4)]]
        got4 = [r["got"] for r in rows4]
        conf4 = [r["conf"] for r in rows4]
        gated4 = [cases[i]["text"].__len__() >= 1024 for i in order[:len(rows4)]]
        print("\n**Pass B — `laya_classify_eval` (laya::classify_request, the 4-class production "
              "path)** — truth is the roster class, the router may only answer one of "
              "`code|prose|short|long_doc`:")
        show_matrix(matrix(truth4, got4, CLASSES, LAYA), CLASSES, LAYA,
                    "Pass B: where the four Laya classes land, by roster class")
        print("\n### Pass B: confidence and the size gate, per roster class\n")
        print("| true class | n | mean conf | below %.2f | size-gated (>=1024 chars) |" % a.floor)
        print("|---|---|---|---|---|")
        for cls in CLASSES:
            idx = [k for k in range(len(truth4)) if truth4[k] == cls]
            if not idx:
                continue
            print("| `%s` | %d | %.3f | %d (%.0f%%) | %d (%.0f%%) |" % (
                cls, len(idx), statistics.mean(conf4[k] for k in idx),
                sum(1 for k in idx if conf4[k] < a.floor), pct(sum(1 for k in idx if conf4[k] < a.floor), len(idx)),
                sum(1 for k in idx if gated4[k]), pct(sum(1 for k in idx if gated4[k]), len(idx))))
        # the shipped pm.routes decision
        print("\n### Pass B as shipped: `pm.routes` + the %.2f floor\n" % a.floor)
        print("| true class | expert named | left to the PM | of those, below the floor | "
              "routes to the roster's executor |")
        print("|---|---|---|---|---|")
        total_ok = 0
        for cls in CLASSES:
            idx = [k for k in range(len(truth4)) if truth4[k] == cls]
            if cls == "answer":
                summary["answer_conf_b"] = statistics.mean(conf4[k] for k in idx)
            if not idx:
                continue
            expert, pm, below, ok = collections.Counter(), 0, 0, 0
            for k in idx:
                if conf4[k] < a.floor or not SHIPPED.get(got4[k]):
                    pm += 1
                    below += conf4[k] < a.floor
                    routed = "ZAYA1-8B-PM"      # the PM answers it itself
                else:
                    expert[SHIPPED[got4[k]]] += 1
                    routed = {"code": "Qwen3-Coder-30B-A3B-HRX", "reasoning": "other",
                              "code-heavy": "Qwen3-Coder-30B-A3B-HRX"}[SHIPPED[got4[k]]]
                if routed == ROSTER_EXEC[cls]:
                    ok += 1
            total_ok += ok
            print("| `%s` | %s | %d | %d | %d/%d (%.0f%%) |" % (
                cls, ", ".join("%s %d" % kv for kv in sorted(expert.items())) or "—", pm, below,
                ok, len(idx), pct(ok, len(idx))))
        summary.update(passB_shipped=total_ok, passB_pct=pct(total_ok, len(truth4)))
        print("\nshipped 4-class router routes %d/%d (%.0f%%) to the roster's executor; `tool` "
              "cannot be routed at all because no Laya class means \"no model\"." % (
            total_ok, len(truth4), pct(total_ok, len(truth4))))

    # ── options, on the same cases
    print("\n## Options on the same cases\n")
    rule_ok = sum(1 for i in order if laya_pm_preclass.classify(cases[i]["text"]) == cases[i]["class"])
    summary.update(rule_acc=pct(rule_ok, len(order)), rule_misses=len(order) - rule_ok)
    for cls in CLASSES:
        n_cls = sum(1 for i in order if cases[i]["class"] == cls)
        hit = sum(1 for i in order if cases[i]["class"] == cls
                  and laya_pm_preclass.classify(cases[i]["text"]) == cls)
        summary["rule_" + cls] = pct(hit, n_cls)
    bare = [cases[i]["text"].split("\n\n")[0] for i in order]
    ok_bare = sum(1 for i, k in enumerate(order)
                  if laya_pm_preclass.classify(bare[i]) == cases[k]["class"])
    summary["rule_bare"] = pct(ok_bare, len(order))
    fallback = None
    if a.per5:
        base = 0
        for k, i in enumerate(ids):
            arm = laya_pm_preclass.fired(cases[i]["text"])
            guess = laya_pm_preclass.classify(cases[i]["text"]) if arm != "default" else chosen[k]
            base += guess == cases[i]["class"]
        fallback = (base, len(ids))
        summary["fallback_acc"] = pct(base, len(ids))
        summary["train_headroom"] = len(ids) - base
    best = None
    if a.per4:
        best = {}
        for c in LAYA:
            tally = collections.Counter(truth4[k] for k in range(len(truth4)) if got4[k] == c)
            best[c] = tally.most_common(1)[0][0] if tally else "answer"
        ok_best = sum(1 for k in range(len(truth4)) if best[got4[k]] == truth4[k])
        ok_floor = sum(1 for k in range(len(truth4))
                       if best[got4[k]] == truth4[k]
                       and (conf4[k] >= a.floor or best[got4[k]] == "answer"))
        summary["best_map"] = pct(ok_best, len(truth4))

    print("| option | correct | of | accuracy | model calls |")
    print("|---|---|---|---|---|")
    print("| **(a)** rule layer alone, no model | %d | %d | %.1f%% | 0 |"
          % (rule_ok, len(order), pct(rule_ok, len(order))))
    print("| (a) with every payload stripped to its first line (stress probe) | %d | %d | %.1f%% | 0 |"
          % (ok_bare, len(order), pct(ok_bare, len(order))))
    for split in ("dev", "test"):
        xs = [i for i in order if cases[i]["split"] == split]
        ok = sum(1 for i in xs if laya_pm_preclass.classify(cases[i]["text"]) == cases[i]["class"])
        print("| (a) on the %s split | %d | %d | %.1f%% | 0 |"
              % (split, ok, len(xs), pct(ok, len(xs))))
    if fallback:
        print("| (a) then Laya for the residue | %d | %d | %.1f%% | the residue |"
              % (fallback[0], fallback[1], pct(*fallback)))
    if a.per4:
        print("| **(b)** the shipped 4-class bridge, `pm.routes` + the floor | %d | %d | %.1f%% | 1 |"
              % (summary["passB_shipped"], len(truth4), summary["passB_pct"]))
        print("| (b) best fitted 4->1 re-mapping (an upper bound: fitted on this set) | %d | %d | %.1f%% | 1 |"
              % (ok_best, len(truth4), pct(ok_best, len(truth4))))
        print("| (b) best re-mapping + the floor, unfired -> PM | %d | %d | %.1f%% | 1 |"
              % (ok_floor, len(truth4), pct(ok_floor, len(truth4))))
    if fallback:
        print("| **(c)** a retrained head's headroom over (a) | %d | %d | %.1f%% | 1 |"
              % (summary["rule_misses"], len(ids), pct(summary["rule_misses"], len(ids))))
    print()
    if best:
        print("best mapping per Laya class: %s\n" % ", ".join(
            "`%s`->`%s`" % (k, v) for k, v in sorted(best.items())))

    print("### (a) per class\n")
    print("| class | n | correct by the rule layer | accuracy | arm that fires most |")
    print("|---|---|---|---|---|")
    for cls in CLASSES:
        xs = [i for i in order if cases[i]["class"] == cls]
        ok = sum(1 for i in xs if laya_pm_preclass.classify(cases[i]["text"]) == cls)
        arm = collections.Counter(laya_pm_preclass.fired(cases[i]["text"]) for i in xs).most_common(1)
        print("| `%s` | %d | %d | %.1f%% | %s |" % (cls, len(xs), ok, pct(ok, len(xs)),
                                                     arm[0][0] if arm else "—"))
    show_matrix(matrix([cases[i]["class"] for i in order],
                       [laya_pm_preclass.classify(cases[i]["text"]) for i in order], CLASSES, CLASSES),
                CLASSES, CLASSES, "(a): the rule layer's own confusion")

    print("\n### Which arm of (a) fires\n")
    print("| arm | n | correct | accuracy |")
    print("|---|---|---|---|")
    arms = collections.Counter(laya_pm_preclass.fired(cases[i]["text"]) for i in order)
    for arm, n in arms.most_common():
        ok = sum(1 for i in order if laya_pm_preclass.fired(cases[i]["text"]) == arm
                 and laya_pm_preclass.classify(cases[i]["text"]) == cases[i]["class"])
        print("| %s | %d | %d | %.0f%% |" % (arm, n, ok, pct(ok, n)))

    if fallback:
        print("\n(c)'s headroom over (a) is **%d of %d cases (%.1f%%)**: a retrained head can only "
              "win what the rules still miss, and it costs a labelled corpus, a train run, a pinned "
              "checkpoint and a floor re-measured per release. Against (a)+Laya the headroom is %d, "
              "because the model's residue is worse than the roster's own default." % (
                  summary["rule_misses"], len(ids), pct(summary["rule_misses"], len(ids)),
                  summary["train_headroom"]))
    if a.json_summary:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                          for k, v in summary.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
