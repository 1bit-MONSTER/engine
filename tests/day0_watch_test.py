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
lm = dw.triage({"id": "meta-llama/Llama4-8B", "config": {"architectures": ["Llama4ForCausalLM"]}}, tab_min)
check("version gap: Llama4 is new-arch, not an alias of llama", lm["verdict"] == "new-arch", lm["verdict"])
lm3 = dw.triage({"id": "acme/Llama3-8B-Instruct", "config": {"architectures": ["Llama3ForCausalLM"]}}, tab_min)
check("no word-only fallback: Llama3 does NOT alias the versionless llama arch",
      lm3["verdict"] == "new-arch", lm3["verdict"])
lmn = dw.triage({"id": "acme/Llama-8B-Wrapper", "config": {"architectures": ["LlamaTextModel"]}}, tab_min)
check("a versionless wrapper class aliases the versionless arch of the same word",
      lmn["verdict"] == "alias" and lmn["target"] == "llama", lmn["verdict"])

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

print()
if failures:
    print("%d check(s) failed" % len(failures))
    sys.exit(1)
print("all checks passed")
