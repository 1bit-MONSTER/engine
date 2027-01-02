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
"""Pin the day-0 watcher's verdict contract (tools/day0_watch.py, ctest day0_watch).

A day-0 verdict routes work: `alias` is a one-file converter PR, `new-arch` is a port. If the
triage started answering `runs-as-is` for a class the pin does not map, the lane that should be
porting would read "nothing to do" instead — the failure this tool exists to prevent, and the one a
rule change is most likely to introduce (a family match that gets one character too loose quietly
turns every new architecture into an alias of its neighbour).

Three things are pinned here:
  1. the recorded 7-day replay (tests/fixtures/day0/replay-7d.json) still calls
     Qwen/Qwen4-35B-A3B `alias` -> qwen4exp, which is the case the watch was built for;
  2. the family rule keeps a version apart (a Qwen3 class is not an alias of qwen4exp, a Llama4
     class is not an alias of the versionless llama arch);
  3. the significance gate keeps a finetune (a real release) and drops a quant (bytes we already
     count) from the issue stream, and the exit code contract stays 0 quiet / 1 found / 2 blind.

No network: the live listing walk is exercised by the hourly workflow; the replay fixture was
captured from the live listing on 2026-12-04 with only the config keys triage reads kept
(`tools/day0_watch.py --capture-fixture`).
"""
import base64
import contextlib
import io
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import day0_watch as dw  # noqa: E402

FIXTURE = os.path.join(ROOT, "tests", "fixtures", "day0", "replay-7d.json")
failures = []


def check(name, cond, detail=""):
    print(("  [PASS] " if cond else "  [FAIL] ") + name + ("" if cond or not detail else " -- " + detail))
    if not cond:
        failures.append(name)


def quiet(fn, *a, **kw):
    """Run fn with stdout swallowed; return (returncode, stdout)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(*a, **kw)
    return rc, buf.getvalue()


# --- 1. the recorded 7-day replay -------------------------------------------------------------
with open(FIXTURE, encoding="utf-8") as f:
    fx = json.load(f)
tab = {"classes": {c: (a, ("hrx",)) for c, a in fx["tables"]["classes"].items()},
       "arches": set(fx["tables"]["arches"]), "checked": set(fx["tables"].get("checked", ())),
       "pin": fx["tables"].get("pin", ""), "loom": {x.lower() for x in fx["tables"].get("loom", ())}}
triage = {m["id"]: dw.triage(m, tab) for m in fx["listing"]}

row = triage.get("Qwen/Qwen4-35B-A3B", {})
check("replay: Qwen4-35B-A3B is alias -> qwen4exp (the case the watch was built for)",
      row.get("verdict") == "alias" and row.get("target") == "qwen4exp", json.dumps(row)[:300])
check("replay: Qwen4-35B-A3B is significant and alerts",
      row.get("significant") is True and "Qwen4MoeForConditionalGeneration" in (row.get("classes") or []))
check("replay: the alias row says why (no class, same family and version)",
      any("same family and version" in e for e in row.get("evidence") or []))

rc, out = quiet(dw.self_test, FIXTURE)
check("replay: the self-test passes offline (rc 0)", rc == 0, out[-400:])
check("replay: the self-test prints the Qwen4 alias row as an alert line",
      "ALIAS" in out and "Qwen4-35B-A3B" in out and "qwen4exp" in out)
for want in [w for w in fx["expect"] if w.get("verdict") in ("alias", "new-arch")]:
    got = triage.get(want["repo"], {})
    check("replay: %s is %s" % (want["repo"], want["verdict"]), got.get("verdict") == want["verdict"],
          json.dumps(got)[:200])

# --- 2. the family rule ----------------------------------------------------------------------
check("family: Qwen4MoeForConditionalGeneration -> (qwen, 4)",
      dw.family("Qwen4MoeForConditionalGeneration") == ("qwen", "4"))
check("family: no version means no version", dw.family("LlamaForCausalLM") == ("llama", ""))
check("family: a versionless class still has a family word", dw.family("DgModel") == ("dg", ""))
check("family_match: a versionless class matches nothing when no arch is that word",
      dw.family_match("DgModel", tab) == [])
check("family: 3_5 and 35 are the same version (transformers vs llama.cpp naming)",
      dw.family("Qwen3_5ForConditionalGeneration") == dw.family("qwen35") == ("qwen", "35"))
check("family_match: Qwen3 ranks the qwen3 arch, never qwen4exp",
      dw.family_match("Qwen3ForCausalLM", tab)[:1] == ["qwen3"],
      str(dw.family_match("Qwen3ForCausalLM", tab)[:3]))
check("family_match: a new version with no mapped arch matches nothing (Qwen9)",
      dw.family_match("Qwen9ForCausalLM", tab) == [])
check("family_match: Llama4 is not an alias of the versionless llama arch",
      dw.family_match("Llama4ForCausalLM", tab) == [] or "llama" not in dw.family_match("Llama4ForCausalLM", tab))
tab_min = {"classes": {"LlamaForCausalLM": ("llama", ("hrx",))}, "arches": {"llama"}, "checked": set(),
           "pin": "", "loom": set()}


def card(cls, repos):
    model = {"id": "inclusionAI/test", "config": {"architectures": [cls]}}
    return dw.triage(model, dict(tab_min, loom=repos))["loom"]


check("LLaDA3 does not match a Llama card", not card("LLaDA3MoeVLModelLM", {"unsloth-llama-3.2-3b-loom"}))
check("LLaDA3 matches its own card", card("LLaDA3MoeVLModelLM", {"inclusionai-llada3.0-air-loom"}))
check("Qwen4 is not Qwen3 at 4B", not card("Qwen4MoeForConditionalGeneration", {"qwen3-4b-loom"}))
check("Qwen3.5 is not Qwen4 at 35B", not card("Qwen3_5ForConditionalGeneration", {"qwen4-35b-loom"}))
check("Qwen3.5 accepts a dotted version", card("Qwen3_5ForConditionalGeneration", {"unsloth-qwen3.5-4b-loom"}))
check("Qwen3.5 accepts a compact version", card("Qwen3_5ForConditionalGeneration", {"qwen35-9b-loom"}))
check("Qwen3 does not match Qwen35", not card("Qwen3ForCausalLM", {"qwen35-4b-loom"}))
check("Gemma4 accepts a separated version", card("Gemma4ForCausalLM", {"unsloth-gemma-4-e4b-it-loom"}))
check("A failed lookup remains unknown", card("LLaDA3MoeVLModelLM", None) is None)

check("Qwen4 accepts model sizes after the version", card("Qwen4MoeForConditionalGeneration", {"qwen4-35b-a3b-loom"}))
check("Qwen4.5 accepts its dotted version", card("Qwen4_5ForCausalLM", {"qwen4.5-35b-loom"}))
check("Qwen4 and Qwen4.5 are distinct", not card("Qwen4ForCausalLM", {"qwen4.5-35b-loom"}))
check("GPT2 accepts a separated version", card("GPT2LMHeadModel", {"openai-gpt-2-loom"}))
check("GPT-J acronym survives suffix removal", card("GPTJForCausalLM", {"gpt-j-6b-loom"}))
check("GPT-NeoX keeps its full family name", card("GPTNeoXForCausalLM", {"gpt-neox-20b-loom"}))
check("GPT-OSS cannot claim GPT-J", not card("GptOssForCausalLM", {"gpt-j-6b-loom"}))
check("GPT-OSS accepts its own family", card("GptOssForCausalLM", {"openai-gpt-oss-20b-loom"}))
check("Versionless families match", card("MistralForCausalLM", {"mistral-7b-loom"}))
check("Versionless families respect boundaries", not card("LlamaForCausalLM", {"tinyllama-1b-loom"}))
check("A model type without a family word cannot match", not card("123", {"123-loom"}))
check("DeepSeek V3 accepts its dashed version", card("DeepseekV3ForCausalLM", {"deepseek-v3-loom"}))

lm = dw.triage({"id": "meta-llama/Llama4-8B", "config": {"architectures": ["Llama4ForCausalLM"]}}, tab_min)
check("an architecture-level check does not certify a new checkpoint",
      "Verify the exact checkpoint separately." in dw.body(dict(lm, checked=True, loom=True), tab_min))
check("version gap: Llama4 is new-arch, not an alias of llama", lm["verdict"] == "new-arch", lm["verdict"])
lm3 = dw.triage({"id": "acme/Llama3-8B-Instruct", "config": {"architectures": ["Llama3ForCausalLM"]}}, tab_min)
check("no word-only fallback: Llama3 does NOT alias the versionless llama arch",
      lm3["verdict"] == "new-arch", lm3["verdict"])
lmn = dw.triage({"id": "acme/Llama-8B-Wrapper", "config": {"architectures": ["LlamaTextModel"]}}, tab_min)
check("a versionless wrapper class aliases the versionless arch of the same word",
      lmn["verdict"] == "alias" and lmn["target"] == "llama", lmn["verdict"])

# --- 2b. a draft model is not an alias of the family's serve model (engine#4633) ---------------
# tencent/Qwen4-35B-A3B-DSpine2-b8 was filed ALIAS -> qwen4exp on the family prefix; it is a
# 5-layer DSpine2 speculative drafter (has_embed_tokens false, no output head, 244 qsa_*/gdn_*/
# clsm_*/bridge.*/tail_corrector.* tensors). engine#4636 recorded it not-an-alias; this rule makes
# the watch say so at T0 instead of waiting for the review.
with open(os.path.join(ROOT, "tests", "fixtures", "day0", "qwen4-dspine2-draft.json"), encoding="utf-8") as f:
    dsp = json.load(f)
check("fixture: the DSpine2 checkpoint is 244 tensors and names the drafter class",
      len(dsp["tensors"]) == 244 and dsp["config"]["architectures"] == ["Qwen4DSpine2DraftModel"],
      str(len(dsp["tensors"])))
check("fixture: the checkpoint has no embed_tokens and no output head",
      dsp["config"].get("has_embed_tokens") is False and
      not any(("embed_tokens" in t or "lm_head" in t or "output" in t) for t in dsp["tensors"]))
check("fixture: the tensors are the drafter's own (qsa_*/gdn_*/clsm_*/bridge.*)",
      any(t.startswith("layers.0.qsa_reader.") for t in dsp["tensors"])
      and any(t.startswith("bridge.") for t in dsp["tensors"])
      and any("clsm_gate" in t for t in dsp["tensors"])
      and any("gdn_reader" in t for t in dsp["tensors"]))
dr = dw.triage({"id": dsp["model"], "config": dsp["config"]}, tab)
check("draft: Qwen4DSpine2DraftModel is draft, not alias -> qwen4exp",
      dr["verdict"] == "draft" and dr["target"] == "", json.dumps(dr)[:300])
check("draft: the row says why (a speculative drafter, not the family's serve model)",
      any("speculative drafter" in e for e in dr.get("evidence") or []))
check("draft: the issue body carries the drafter text, not the one-file alias text",
      "speculative-decoding drafter" in dw.body(dr, tab) and "one converter entry" not in dw.body(dr, tab))
q4 = dw.triage({"id": "Qwen/Qwen4-35B-A3B", "config": {"architectures": ["Qwen4MoeForConditionalGeneration"]}}, tab)
check("draft: the family's serve class in the same table still aliases qwen4exp",
      q4["verdict"] == "alias" and q4["target"] == "qwen4exp", q4["verdict"])
check("draft: DraftModel, DSpark and Speculator names are drafters",
      dw.is_drafter("Qwen4DSpine2DraftModel") and dw.is_drafter("Qwen3DSparkModel")
      and dw.is_drafter("Eagle3Speculator") and not dw.is_drafter("Qwen4MoeForConditionalGeneration"))
for cls in ("Qwen4DSparkModel", "Qwen4Speculator"):
    d2 = dw.triage({"id": "Qwen/Qwen4-drafter", "config": {"architectures": [cls]}}, tab)
    check("draft: %s of qwen4 is draft, not an alias of qwen4exp" % cls, d2["verdict"] == "draft", d2["verdict"])
tab_dflash = {"classes": {"Qwen3DSparkModel": ("dflash", ("hrx",))}, "arches": {"dflash"},
              "checked": set(), "pin": "", "loom": set()}
mapped = dw.triage({"id": "Qwen/Qwen3DSpark", "config": {"architectures": ["Qwen3DSparkModel"]}}, tab_dflash)
check("draft: a mapped drafter class is runs-as-is (the pin loads it), not draft",
      mapped["verdict"] == "runs-as-is", mapped["verdict"])
check("draft: a draft verdict alerts (it is in ALERTS, so it files an issue)", "draft" in dw.ALERTS)

# --- 3. config reading -----------------------------------------------------------------------
check("classes_of: the nested text_config class is read (a VLM/MoE wrapper)",
      dw.classes_of({"architectures": ["Qwen4ExpForConditionalGeneration"],
                     "text_config": {"architectures": ["Qwen4ExpTextModel"]}})
      == ["Qwen4ExpForConditionalGeneration", "Qwen4ExpTextModel"])
check("classes_of: model_type is the fallback when architectures is missing",
      dw.classes_of({"model_type": "qwen4_moe"}) == ["qwen4_moeForCausalLM"])
check("classes_of: an empty config names nothing", dw.classes_of({}) == [])
check("classes_of: duplicates collapse",
      dw.classes_of({"architectures": ["A"], "text_config": {"architectures": ["A"]}}) == ["A"])

# --- 4. significance and the issue stream ----------------------------------------------------
q = dw.quant_of({"id": "bartowski/Foo-GGUF", "tags": ["gguf"]})
check("quant_of: a gguf tag is a quant", q == "", repr(q))
q = dw.quant_of({"id": "x/y", "tags": ["base_model:quantized:Qwen/Qwen4-35B-A3B"]})
check("quant_of: base_model:quantized names the base", q == "Qwen/Qwen4-35B-A3B", repr(q))
check("quant_of: a plain base_model (finetune) is NOT a quant",
      dw.quant_of({"id": "microsoft/Sico-GUI-0.8B", "tags": ["base_model:microsoft/Qwen3.8-0.8B"]}) is None)
fin = dw.triage({"id": "microsoft/Sico-GUI-0.8B", "tags": ["base_model:microsoft/Qwen3.8-0.8B"],
                 "config": {"architectures": ["Qwen3_5ForConditionalGeneration"]}}, tab)
check("a finetune is triaged and alerts", fin["verdict"] == "runs-as-is" and fin["significant"] is True,
      fin["verdict"])
# The original merge repository also publishes GGUFs alongside the source weights (#5025, #4959).
mixed = {"id": "inclusionAI/Uni-Merge-Qwen3.8-27B-General-10in1",
         "tags": ["transformers", "safetensors", "gguf", "base_model:merge:Qwen/Qwen3.8-27B"],
         "config": {"architectures": ["Qwen3_5ForConditionalGeneration"]}}
merge = dw.triage(mixed, tab)
check("a merge with bundled GGUFs retains its source release verdict",
      merge["verdict"] == "runs-as-is" and merge["significant"] and merge["target"] == "qwen35")
fine_tags = ["transformers", "safetensors", "gguf", "base_model:finetune:inclusionAI/Ling-3.2-air"]
fine = dw.triage(dict(mixed, id="inclusionAI/LLaDA3.0-Air-Preview", tags=fine_tags,
                      config={"architectures": ["LLaDA3MoeVLModelLM"]}), tab_min)
check("a new architecture with bundled GGUFs still goes to a port lane",
      fine["verdict"] == "new-arch" and fine["significant"])
check("a quant shop stays quiet even with the source tags",
      dw.quant_of(dict(mixed, id="unsloth/Uni-Merge-Qwen3.8-27B")) == "")
check("a derivative repo name still wins over source tags",
      dw.quant_of(dict(mixed, id=mixed["id"] + "-GGUF")) == "")
check("explicit quantization tags take precedence",
      dw.quant_of(dict(mixed, tags=mixed["tags"] + ["quantized"])) == "" and
      dw.quant_of(dict(mixed, tags=mixed["tags"] + ["base_model:quantized:o/base"])) == "o/base")
check("a GGUF export without source weights stays quiet",
      dw.quant_of(dict(mixed, tags=["gguf", "transformers", "base_model:merge:o/base"])) == "")
check("file format tags alone cannot establish a mixed source release",
      dw.quant_of(dict(mixed, tags=["gguf", "transformers", "safetensors"])) == "")
qn = dw.triage({"id": "bartowski/Hy4-flash-GGUF", "tags": ["gguf", "base_model:quantized:acme/Hy4"]}, tab)
check("a quant is quiet and names its base", qn["verdict"] == "quant" and qn["significant"] is False)
rm = dw.triage({"id": "Qwen/Qwen4-35B-A3B-FP8", "tags": ["base_model:quantized:Qwen/Qwen4-35B-A3B"],
                "config": {"architectures": ["Qwen4MoeForConditionalGeneration"]}}, tab)
check("an FP8 re-upload of a T0 model is a quant, not a second issue", rm["verdict"] == "quant")
ng = dw.triage({"id": "nvidia/Alpamayo2-Edge-Robotics", "pipeline_tag": "robotics",
                "config": {"architectures": ["Alpamayo2EdgeRobotics"]}}, tab)
check("a non-generative pipeline from a watched org does not alert",
      ng["verdict"] == "not-generative" and ng["significant"] is False)
nc = dw.triage({"id": "microsoft/vermeer-L-CA", "config": {}}, tab)
check("a config that is not up yet is quiet (the next hour re-checks it)",
      nc["verdict"] == "no-config" and nc["significant"] is False)
ok, why = dw.significant("Qwen", "Qwen4-35B-A3B-GGUF")
check("a derivative name from a weight org is not significant", ok is False and "derivative" in why)
ok, _ = dw.significant("unsloth", "Anything-at-all")
check("a shop org is significant", ok is True)

# --- 5. exit codes, and the fence ------------------------------------------------------------
rc, out = quiet(dw.self_test, FIXTURE)
check("self-test exit code is 0 on a clean replay", rc == 0)


class _Blind:
    def __init__(self, *a, **kw):
        raise OSError("no route to host")


real_listing, real_tables, real_argv = dw.listing, dw.tables, sys.argv
try:
    dw.listing, dw.tables = _Blind, lambda: tab
    sys.argv = ["day0_watch.py"]
    with contextlib.redirect_stderr(io.StringIO()):
        rc, _ = quiet(dw.main)
finally:
    dw.listing, dw.tables, sys.argv = real_listing, real_tables, real_argv
check("a blind watch does not look like a quiet one (rc != 0)", rc != 0, repr(rc))

b = dw.body({"repo": "evil`\n```@here", "created": "2026-12-04T00:00:00Z", "verdict": "new-arch",
             "target": "", "classes": ["X"], "evidence": ["```` @channel"], "downloads": 0, "likes": 0,
             "loom": None, "checked": False, "pipeline": "text-generation", "backends": [],
             "significant": True, "why": ""}, tab)
fences = b.count("```")
check("the issue body cannot be closed by untrusted text (balanced fence, no @)",
      fences == 2 and "@" not in b, "fences=%d" % fences)

# --- 5. the hand-off to the filing job: the body must TRAVEL, not be a path ---------------------
# The filing job runs on another runner, so an absolute path in index.json points at a file it
# cannot see (engine review of #3785: `cat` of that path failed and the job filed nothing).
with tempfile.TemporaryDirectory() as outdir:
    row = {"repo": "Acme/Widget-4B", "created": "2026-12-04T00:00:00Z", "verdict": "new-arch",
           "target": "", "classes": ["WidgetForCausalLM"], "evidence": ["no arch widget in the registry"],
           "downloads": 0, "likes": 0, "loom": None, "checked": False,
           "pipeline": "text-generation", "backends": [], "significant": True, "why": ""}
    index = dw.write_bodies([row], tab, outdir)
    check("index: one row per release", len(index) == 1, repr(index))
    name = index[0]["file"]
    check("index: the file is a bare name, not a path (a path here was the #3785 blocker)",
          os.path.basename(name) == name and not os.path.isabs(name), repr(name))
    with open(os.path.join(outdir, name), encoding="utf-8") as f:
        on_disk = f.read()
    travelled = base64.b64decode(index[0]["body_b64"]).decode()
    check("index: body_b64 carries the body itself (what the filing job decodes)",
          travelled == on_disk and "<!-- day0: Acme/Widget-4B new-arch -->" in travelled,
          "%d vs %d bytes" % (len(travelled), len(on_disk)))

with open(os.path.join(ROOT, ".github", "workflows", "day0-watch.yml"), encoding="utf-8") as f:
    wt = f.read()
check("workflow: the filing job decodes body_b64 instead of reading a path",
      "body_b64" in wt and "base64 -d > /tmp/bodies/body.md" in wt, "")
check("workflow: no step reads the watch runner's path", '"$file"' not in wt and "cat $file" not in wt, "")
check("workflow: a dispatch is a dry run unless asked to file",
      "dry_run" in wt and "inputs.dry_run" in wt, "")

# --- 6. the filing plan: a CLOSED day-0 issue settles its release, so the hourly window does not re-file it --
# #4561 re-filed unsloth/DeepSeek-V4.1-Flash-1214 at 02:17Z after #4502 was closed: the old dedupe looked at
# OPEN issues only, so once the issue closed the next hourly window filed the same release again.
def _row(repo="Acme/Widget-4B", verdict="new-arch", marker="<!-- day0: Acme/Widget-4B new-arch -->"):
    return {"title": "day0: " + repo, "marker": marker, "body_b64": "", "repos": [repo], "verdict": verdict}

idx = [_row()]
closed_issue = {"number": 4502, "title": "day0: Acme/Widget-4B", "state": "CLOSED", "body": "x", "comments": []}
p = dw.filing_plan(idx, [closed_issue])
check("plan: a closed day-0 issue for the title is a skip, not a re-file (#4561 after #4502)",
      len(p) == 1 and p[0][0] == "skip" and p[0][1] == 4502 and "closed #4502" in p[0][2], repr(p))
check("plan: no day-0 issue at all is a create", dw.filing_plan(idx, [])[0][0] == "create")
open_issue = {"number": 77, "title": "day0: Acme/Widget-4B", "state": "OPEN", "body": "", "comments": []}
check("plan: an open issue without the marker is a comment",
      dw.filing_plan(idx, [open_issue])[0][0:2] == ("comment", 77))
marked = dict(open_issue, body="text\n<!-- day0: Acme/Widget-4B new-arch -->\n")
check("plan: an open issue carrying the marker is a skip", dw.filing_plan(idx, [marked])[0][0] == "skip")
commented = dict(open_issue, comments=[{"body": "<!-- day0: Acme/Widget-4B new-arch -->"}])
check("plan: the marker in a comment also dedupes", dw.filing_plan(idx, [commented])[0][0] == "skip")
other_closed = {"number": 12, "title": "day0: Other/Thing-1B", "state": "CLOSED", "body": "", "comments": []}
check("plan: a closed issue for a DIFFERENT release does not skip this one",
      dw.filing_plan(idx, [other_closed])[0][0] == "create")
p2 = dw.filing_plan(idx, [dict(closed_issue, number=4561), closed_issue])
check("plan: two closed issues for the title -> one skip naming a closed one",
      len(p2) == 1 and p2[0][0] == "skip" and p2[0][1] in (4502, 4561), repr(p2))
tsv = dw.plan_tsv(idx, [closed_issue])
check("plan_tsv: one tab-separated line, action first, why last, title intact",
      tsv.count("\n") == 1 and tsv.split("\t")[0] == "skip" and tsv.split("\t")[1] == "4502"
      and tsv.split("\t")[2] == "day0: Acme/Widget-4B" and "closed #4502" in tsv, repr(tsv))
with tempfile.TemporaryDirectory() as td:
    ij = os.path.join(td, "issues.json")
    xj = os.path.join(td, "index.json")
    with open(ij, "w", encoding="utf-8") as f:
        json.dump([closed_issue], f)
    with open(xj, "w", encoding="utf-8") as f:
        json.dump(idx, f)
    saved = sys.argv
    try:
        sys.argv = ["day0_watch.py", "--filing-plan", ij, "--index", xj]
        rc_p, out_p = quiet(dw.main)
    finally:
        sys.argv = saved
    check("--filing-plan CLI: prints the TSV plan for a closed issue and exits 0",
          rc_p == 0 and out_p.startswith("skip\t4502\t"), repr((rc_p, out_p[:80])))
check("workflow: the watch job lists day-0 issues in ANY state and plans via --filing-plan",
      "--state all" in wt and "issues: read" in wt and "--filing-plan" in wt, "")
check("workflow: the file job executes the plan and no longer looks up open issues itself",
      "--state open" not in wt and "plan.tsv" in wt, "")

print()
if failures:
    print("%d check(s) failed" % len(failures))
    sys.exit(1)
print("all checks passed")
