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
"""The HF census: how many text-generation models this engine maps, and how many it has checked.

usage: tools/census.py [--max-pages N] [--out registry/census.json]   # sweeps HF and WRITES --out
       tools/census.py --report    # recompute coverage from the saved counts, no network, PRINTS ONLY
       tools/census.py --report --write   # ... and rewrites --out with the recomputed coverage
       tools/census.py --pr-body   # print the PR-body tables from --out; never writes
       tools/census.py --pr-body   # print the census PR's markdown from the saved file

Walks every page of huggingface.co/api/models?pipeline_tag=text-generation&config=true
(the config comes inline, so there is no per-model fetch) and counts models by their
config's first `architectures` entry. Coverage is then read against
registry/architectures.json (mapped: a backend's code accepts the architecture) and
registry/checked.json (checked: a model of that architecture ran and passed serve_e2e here).
The two counts are reported separately and are never added together.

The unmapped architectures with the most models are listed, so the next mapping to add is
the one that covers the most models.
"""
import argparse
import datetime
import json
import os
import re
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = "https://huggingface.co/api/models?pipeline_tag=text-generation&config=true&limit=1000"
REG = os.path.join(ROOT, "registry")
ROUTES = os.path.join(ROOT, "config", "routes.json")
_NEXT = re.compile(r'<([^>]+)>;\s*rel="next"')


def record_config(raw, config):
    """Only slot zero contributes to model coverage. Count other classes once per repo."""
    cfg = config if isinstance(config, dict) else {}
    names = cfg.get("architectures")
    if not isinstance(names, list):
        names = []
    primary = names[0] if names and isinstance(names[0], str) and names[0].strip() else ""
    mt = cfg.get("model_type")
    if isinstance(mt, str) and mt.strip():
        for name in sorted({x for x in names if isinstance(x, str) and x.strip()}):
            types = raw.setdefault("model_types", {}).setdefault(name, {})
            types[mt] = types.get(mt, 0) + 1
    if primary:
        counts = raw["counts"]
        counts[primary] = counts.get(primary, 0) + 1
    else:
        raw["no_arch"] += 1
        if isinstance(mt, str) and mt.strip():
            missing = raw["model_type_only"]
            missing[mt] = missing.get(mt, 0) + 1
    for name in sorted({x for x in names[1:] if isinstance(x, str) and x.strip()} - {primary}):
        other = raw["secondary"]
        other[name] = other.get(name, 0) + 1


def sweep(max_pages):
    raw = {"counts": {}, "secondary": {}, "model_type_only": {}, "no_arch": 0}
    total, url, pages = 0, API, 0
    while url and (max_pages is None or pages < max_pages):
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "1bit-engine-census"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    batch = json.load(r)
                    link = r.headers.get("Link", "")
                break
            except Exception as e:  # rate limits and transient errors: back off and retry
                if attempt == 5:
                    raise
                print(f"page {pages + 1}: {e}; retrying", file=sys.stderr)
                time.sleep(30 * (attempt + 1))
        for m in batch:
            total += 1
            record_config(raw, m.get("config"))
        pages += 1
        m = _NEXT.search(link)
        url = m.group(1) if m else None
        if pages % 50 == 0:
            print(f"{pages} pages, {total} models", file=sys.stderr)
    for key in ("counts", "secondary", "model_type_only"):
        raw[key] = dict(sorted(raw[key].items(), key=lambda kv: (-kv[1], kv[0])))
    raw["model_types"] = {key: dict(sorted(types.items()))
                          for key, types in sorted(raw.get("model_types", {}).items())}
    return dict(raw, total=total, pages=pages, complete=url is None)


# Historical research leads only. Never used for routing or suppressing watcher alerts.
# docs/arch-gaps.md, 2026-12-05 sections (c) and (d).
RESEARCH = {
    name: reason for reason, names in {
        "custom modeling code": "Step1MoEForCausalLM",
        "speech synthesis": "ParlerTTSForConditionalGeneration",
        "board game head": "ChessForCausalLM",
        "multimodal wrapper": "LlavaLlamaForCausalLM LlavaQwen2ForCausalLM LISAForCausalLM NMMaskMoELLaVAQwen3ForCausalLM",
        "custom attention mask": "DynamicAlibiForCausalLM DynamicForgettingForCausalLM DynamicSlidingWindowForCausalLM",
        "training framework export": "OpenLMForCausalLM MobileLLMForCausalLM NanochatGPTForCausalLM NanoChatForCausalLM MixFormerSequentialForCausalLM TransformerForCausalLM",
        "version ambiguous": "RwkvForCausalLM",
    }.items() for name in names.split()
}


def observed(raw):
    return set(raw["counts"]).union(raw.get("secondary", {}))


def architecture_index(raw, previous=None):
    with open(os.path.join(REG, "architectures.json")) as f:
        registry = json.load(f)["architectures"]
    with open(os.path.join(REG, "significant.json")) as f:
        reviews = json.load(f)["classes"]
    rows = []
    for name in sorted(observed(raw)):
        entry = registry.get(name, {})
        review = reviews.get(name, {})
        status = "unresolved"
        if entry.get("backends"):
            status = "mapped"
        elif review.get("watch") == "report":
            status = "declined"
        elif name in RESEARCH:
            status = "documented"
        row = dict(architecture=name, primary=raw["counts"].get(name, 0),
                   secondary=raw.get("secondary", {}).get(name, 0), status=status)
        row["model_types"] = raw.get("model_types", {}).get(name, {})
        if entry:
            row["registry"] = entry
        if review:
            row["review"] = review
        if name in RESEARCH:
            row["research"] = RESEARCH[name] + " (docs/arch-gaps.md 2026-12-05)"
        rows.append(row)
    rows.sort(key=lambda r: (-r["primary"], -r["secondary"], r["architecture"]))
    result = dict(complete=raw["complete"], secondary_collected="secondary" in raw,
                  missing_primary=raw["no_arch"], model_type_only=raw.get("model_type_only", {}),
                  classes=rows)
    if previous is not None:
        # The first upgraded run cannot distinguish historical secondary strings from new ones.
        if not previous["complete"] or not raw["complete"]:
            raise ValueError("architecture diff requires two complete sweeps")
        both = "secondary" in previous and "secondary" in raw
        names = observed if both else lambda data: set(data["counts"])
        result["comparison"] = "all" if both else "primary"
        result["added"] = sorted(names(raw) - names(previous))
        result["removed"] = sorted(names(previous) - names(raw))
    return result


def coverage(raw):
    archs = json.load(open(os.path.join(REG, "architectures.json")))["architectures"]
    checked_path = os.path.join(REG, "checked.json")
    results = json.load(open(checked_path))["results"] if os.path.exists(checked_path) else []
    passed = {(r["backend"], r["arch"]) for r in results if r["passed"]}

    def checked_on(hf):
        a = archs.get(hf)
        if not a:
            return []
        out = []
        for b in a["backends"]:
            key = a.get("npu_model_type", "") if b == "npu" else a["gguf"]
            if (b, key) in passed:
                out.append(b)
        return out

    def a_get(table, key):
        a = table.get(key)
        return bool(a and a.get("backends"))

    with_arch = raw["total"] - raw["no_arch"]
    mapped = checked = 0
    per_backend = {b: {"mapped": 0, "checked": 0} for b in ("hrx", "npu")}
    unmapped = []
    for hf, n in raw["counts"].items():
        a = archs.get(hf)
        if a and a["backends"]:
            mapped += n
            for b in a["backends"]:
                per_backend[b]["mapped"] += n
        else:
            unmapped.append((hf, n))
        c = checked_on(hf)
        if c:
            checked += n
            for b in c:
                per_backend[b]["checked"] += n
    # engine#1929 review: `declined` is a THIRD state, not work remaining. registry/significant.json lists the classes a
    # human reviewed and deliberately did not map (`watch: "report"`, the same predicate tools/census_watch.py uses for
    # "reviewed"), so a census that counts their models as unmapped reports work that is actually a recorded decision --
    # and one that subtracts them silently reports a percentage over an unwritten denominator. They are counted here, and
    # kept out of `top_unmapped`, which is the list of things still to do.
    declined_archs = set()
    try:
        sig = json.load(open(os.path.join(REG, "significant.json")))["classes"]
        declined_archs = {hf for hf, e in sig.items() if e.get("watch") == "report" and not (a_get(archs, hf))}
    except (OSError, ValueError, KeyError):
        declined_archs = set()          # no registry, no declines: say zero rather than fail the census
    declined = sum(n for hf, n in raw["counts"].items() if hf in declined_archs)
    unmapped = [(hf, n) for hf, n in unmapped if hf not in declined_archs]
    pct = lambda x: round(100.0 * x / with_arch, 2) if with_arch else 0.0
    # engine#3888 step 5: the whole-box route registry is data, so the census reports each
    # route's device and state beside the backend coverage. A missing registry is data this
    # box does not have yet, not a census failure.
    routes, router = {}, {}
    try:
        with open(ROUTES) as stream:
            registry = json.load(stream)
    except FileNotFoundError:
        # A tree without the route registry still reports backend coverage; the route rows
        # are additional facts. A registry that exists but is malformed is not missing, and
        # fails below rather than silently disappearing from the report.
        registry = None
    if registry is not None:
        states = {"default", "routed", "shipped", "operator", "opt-in", "measured", "blocked"}
        for r in registry["routes"]:
            if r.get("device") not in {"gpu", "npu"}:
                raise ValueError(f"config/routes.json: {r.get('id')}: device must be gpu or npu")
            if r.get("state") not in states:
                raise ValueError(f"config/routes.json: {r.get('id')}: unknown state {r.get('state')!r}")
        routes = {r["id"]: {"device": r["device"], "state": r["state"]} for r in registry["routes"]}
        router = registry.get("router", {})
    return {
        "definitions": {
            "mapped": "the pinned backend's code accepts this HF architecture class (registry/architectures.json "
                      "names a backend for it); it is a property of the ARCHITECTURE, so every model of a mapped "
                      "class counts as mapped whether or not that model was ever run",
            "checked": "the architecture has a PASSING serve_e2e at the pin -- not that this model was run. It is "
                       "the same per-architecture property, which is why the npu figure is essentially one "
                       "architecture's model population rather than a count of models anyone exercised",
            "declined": "a human reviewed the class and deliberately did not map it (registry/significant.json, "
                        "`watch: \"report\"`). Counted separately and excluded from top_unmapped: it is a recorded "
                        "decision, not work remaining. The denominator is unchanged -- declined models are still "
                        "`with_architecture`",
            "with_architecture": "models whose HF card names an architecture this census can look up; models with no "
                                 "architecture are excluded from every percentage above",
            "routes": "the whole-box route registry (config/routes.json, engine#3888 step 5): one entry per route with "
                      "its device and state. `state` is default/routed/shipped/operator/opt-in/measured/blocked, not a model "
                      "count; the model counts above stay per backend",
        },
        "declined_models": declined, "declined_architectures": len(declined_archs),
        "models": raw["total"], "with_architecture": with_arch,
        "architectures_seen": len(raw["counts"]),
        "mapped_models": mapped, "mapped_pct": pct(mapped),
        "checked_models": checked, "checked_pct": pct(checked),
        "per_backend": {b: v | {"mapped_pct": pct(v["mapped"]), "checked_pct": pct(v["checked"])}
                        for b, v in per_backend.items()},
        "routes": routes,
        "router": router,
        "top_unmapped": [{"architecture": h, "models": n} for h, n in unmapped[:25]],
    }


def self_test():
    """Hermetic: the report modes must not write their input, and --write must.

    BACKLOG 12-13 (pi-tfold): `--report` rewrote registry/census.json because it shared the sweep's tail, so a reader
    who ran it to LOOK changed the tree a gate was checking. The fixture is the committed file's own `raw` block with a
    placeholder coverage, so the arm exercises the real shape without a network call.
    """
    import subprocess
    fails = 0

    def arm(name, ok, detail=""):
        nonlocal fails
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail and not ok else ""))
        if not ok:
            fails += 1

    with open(os.path.join(REG, "census.json")) as f:
        raw = json.load(f)["raw"]
    fixture = dict(counts={}, secondary={}, model_type_only={}, no_arch=0, complete=True)
    for cfg in [None, {"architectures": "Bad"}, {"architectures": ["A", "A", "B", "B", None]},
                {"architectures": [None, "B"], "model_type": "hint"}]:
        record_config(fixture, cfg)
    arm("deduplicate secondary without promoting it", fixture["counts"] == {"A": 1}
        and fixture["secondary"] == {"B": 2} and fixture["no_arch"] == 3
        and fixture["model_type_only"] == {"hint": 1}
        and fixture["model_types"] == {"B": {"hint": 1}})
    prior = {"counts": {"A": 1}, "complete": True}
    arm("legacy comparison", architecture_index(fixture, prior)["added"] == [])
    try:
        architecture_index(fixture, dict(prior, complete=False))
    except ValueError:
        arm("reject partial comparison", True)
    else:
        arm("reject partial comparison", False)
    prior["secondary"] = {"C": 1}
    delta = architecture_index(fixture, prior)
    arm("secondary changes", delta["added"] == ["B"] and delta["removed"] == ["C"])
    answered = len(raw["counts"])     # architectures seen: the shape the sweep saves
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "census.json")
        with open(out, "w") as f:
            json.dump({"date": "2026-01-01", "raw": raw, "coverage": {"models": -1}}, f, indent=1)
            f.write("\n")
        def read() -> bytes:
            # one helper rather than seven bare open() calls: the file IS the thing each arm measures, so every read
            # has to happen at the moment of the assertion, and a reader has to be closed to say so on Windows too.
            with open(out, "rb") as f:
                return f.read()

        before = read()

        def run(*args):
            return subprocess.run([sys.executable, os.path.abspath(__file__), *args],
                                  capture_output=True, text=True, timeout=300)

        report = run("--report", "--out", out)
        arm("--report prints and exits 0", report.returncode == 0 and "models," in report.stdout,
            (report.stdout + report.stderr)[:160])
        arm("--report does NOT rewrite the file it read", read() == before)
        arm("--report printed the recomputed coverage, not the placeholder",
            f"{answered} architectures" in report.stdout, report.stdout[:120])

        body = run("--pr-body", "--out", out)
        arm("--pr-body does not rewrite the file it read", read() == before, body.stdout[:120])

        written = run("--report", "--write", "--out", out)
        after = read()
        arm("--report --write rewrites it", written.returncode == 0 and after != before,
            (written.stdout + written.stderr)[:160])
        coverage_now = json.loads(after)["coverage"]
        arm("--report --write leaves a recomputed coverage, not the placeholder",
            coverage_now.get("models") != -1, coverage_now.get("models"))

        again = run("--report", "--write", "--out", out)
        arm("a second --report --write is idempotent", again.returncode == 0 and read() == after,
            (again.stdout + again.stderr)[:160])

    print("self-test ok" if not fails else f"self-test FAILED ({fails})")
    return 0 if not fails else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch-index", action="store_true", help="print all saved HF classes and research as JSON")
    ap.add_argument("--previous", help="prior complete census for --arch-index changes")
    ap.add_argument("--max-pages", type=int)
    ap.add_argument("--report", action="store_true")
    # BACKLOG 12-13 (pi-tfold): --report used to rewrite registry/census.json because it fell into the same tail
    # as the sweep. It is documented as "recompute coverage from the saved counts, no network", so a reader runs it
    # to LOOK, the committed summary is rewritten under them, and a gate that was red for a real reason goes green
    # five reruns later -- which reads as a flaky gate and cost a wrong review verdict. Print-only unless asked.
    ap.add_argument("--write", action="store_true", help="with --report, rewrite --out instead of printing only")
    ap.add_argument("--self-test", action="store_true", help="hermetic: the report modes do not write what they read")
    ap.add_argument("--pr-body", action="store_true")
    ap.add_argument("--out", default=os.path.join(REG, "census.json"))
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.arch_index:
        with open(a.out) as f:
            data = json.load(f)
        previous = None
        if a.previous:
            with open(a.previous) as f:
                previous = json.load(f)["raw"]
        print(json.dumps(dict(date=data["date"], **architecture_index(data["raw"], previous)), indent=1))
        return 0
    if a.previous and not a.pr_body:
        ap.error("--previous requires --arch-index or --pr-body")
    if a.pr_body:
        with open(a.out) as f:
            snapshot = json.load(f)
        c = snapshot["coverage"]
        print(f"{c['models']} text-generation models on HF, {c['with_architecture']} with an architecture "
              f"({c['architectures_seen']} architectures).\n")
        print("| | models | share |\n|---|---|---|")
        print(f"| mapped (a backend's code accepts the architecture) | {c['mapped_models']} | {c['mapped_pct']}% |")
        print(f"| checked (passed serve_e2e on Strix Halo) | {c['checked_models']} | {c['checked_pct']}% |")
        print("\n| backend | mapped | checked |\n|---|---|---|")
        for b, v in c["per_backend"].items():
            print(f"| {b} | {v['mapped_pct']}% | {v['checked_pct']}% |")
        if c.get("routes"):
            print("\n| route | device | state |\n|---|---|---|")
            for rid, v in c["routes"].items():
                print(f"| `{rid}` | {v['device']} | {v['state']} |")
        if a.previous:
            with open(a.previous) as f:
                index = architecture_index(snapshot["raw"], json.load(f)["raw"])
            print(f"\n### Architecture changes ({index['comparison']})")
            for key in ("added", "removed"):
                names = index[key]
                # HF metadata is untrusted. Keep unusual names in the JSON output only.
                shown = [n for n in names if re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", n)][:20]
                print(f"- {key}: {len(names)} (up to 20 shown) " + ", ".join(f"`{n}`" for n in shown))
            unresolved = [r for r in index["classes"] if r["status"] == "unresolved"]
            print(f"- {len(unresolved)} unresolved strings across {sum(r['primary'] for r in unresolved)} primary listings")
        print("\nUnmapped architectures with the most models:\n")
        for u in c["top_unmapped"][:10]:
            name = u["architecture"]
            if re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name):
                print(f"- `{name}`: {u['models']}")
        return 0
    if a.report:
        data = json.load(open(a.out))
        raw = data["raw"]
    else:
        raw = sweep(a.max_pages)
        data = {"date": datetime.date.today().isoformat()}
    data["coverage"] = coverage(raw)
    data["raw"] = raw
    if a.report and not a.write:
        pass                      # --report is a report: the file is not this mode's to rewrite (see --write)
    else:
        with open(a.out, "w") as f:
            json.dump(data, f, indent=1)
            f.write("\n")
    c = data["coverage"]
    print(f"{c['models']} models, {c['with_architecture']} with an architecture "
          f"({c['architectures_seen']} architectures): mapped {c['mapped_models']} ({c['mapped_pct']}%), "
          f"checked {c['checked_models']} ({c['checked_pct']}%)"
          + ("" if raw["complete"] else f" [partial: {raw['pages']} pages]"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
