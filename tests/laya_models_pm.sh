#!/usr/bin/env bash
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
#
# laya_models_pm.sh: the project manager's roster measured, not described (docs/laya-models-pm.md).
# `1bit route --laya-models config/laya-models-pm.json --eval <jsonl> --json` is the same path serve
# --laya-models takes for `model: auto`: the size gate (none here), then Laya's question over the last user
# message. The corpus is tests/laya_pm_route_cases.json, a JSON document like the tree's other labelled
# corpora (tests/laya_route_cases.json): a TRACKED `*.jsonl` is run output to this tree and tools/copyright.py
# refuses one by name, so the one-object-per-line form `--eval` reads is written into the scratch dir below.
# Checks:
#   - the report covers all 20 cases, none size-gated, and every class has its 4 cases;
#   - the classes in the report are the table's 5, in the table's order;
#   - accuracy is at or above the floor. Measured 0.80 on the pinned typed-decisions checkpoint
#     (2026-11-30, the C++ scorer on the CPU, 783 ms a decision p50); the floor is 0.70, so a wording
#     change that costs one case still passes and one that costs three does not. It is a regression
#     floor, not a claim that a zero-shot base checkpoint is a good router: see the docs.
#   - a case labelled with a class the table does not have is REFUSED, so a typo in the cases file
#     cannot quietly measure a smaller thing.
# usage: tests/laya_models_pm.sh path/to/1bit path/to/laya-checkpoint-dir
set -uo pipefail

bin=${1:?usage: laya_models_pm.sh path/to/1bit path/to/laya-checkpoint-dir}
laya=${2:?usage: laya_models_pm.sh path/to/1bit path/to/laya-checkpoint-dir}
root=$(cd "$(dirname "$0")/.." && pwd)
table=$root/config/laya-models-pm.json
corpus=$root/tests/laya_pm_route_cases.json
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
val() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))" "$1" "$2"; }

# The corpus is the JSON document a reader can annotate; `--eval` reads one object per line. Written here so the
# tracked file keeps the shape the tree's other labelled corpora have and the scratch copy is throwaway.
cases=$scratch/cases.jsonl
python3 - "$corpus" "$cases" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1], encoding="utf-8"))
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for c in doc["cases"]:
        f.write(json.dumps({"src": c["src"], "state": c["state"], "label": c["label"]}) + "\n")
PY

"$bin" route --laya-models "$table" --laya-model "$laya" --eval "$cases" --json \
    >"$scratch/report.json" 2>"$scratch/report.err"
rc=$?
if [ $rc -ne 0 ]; then
    echo "FAIL the eval ran (exit $rc)"
    cat "$scratch/report.err"
    exit 1
fi
check "the report is one JSON line" '[[ $(wc -l <"$scratch/report.json") = 1 ]]'
check "20 cases, none size-gated" '[[ $(val "$scratch/report.json" "d[\"n\"]") = 20 && $(val "$scratch/report.json" "d[\"gated\"]") = 0 ]]'
check "the 5 classes, in the table's order" \
    '[[ $(val "$scratch/report.json" "\",\".join(d[\"classes\"])") = code,plan,tool,answer,retrieve ]]'
check "4 cases support every class" \
    '[[ $(val "$scratch/report.json" "\",\".join(str(v[\"support\"]) for v in d[\"classes\"].values())") = 4,4,4,4,4 ]]'
acc=$(val "$scratch/report.json" "d[\"accuracy\"]")
check "accuracy $acc is at or above the 0.70 floor" 'python3 -c "import sys; sys.exit(0 if $acc >= 0.70 else 1)"'
echo "accuracy $acc ($(val "$scratch/report.json" "d[\"correct\"]")/$(val "$scratch/report.json" "d[\"n\"]"))"

# A label the table does not have must be refused by name: an eval that skips it would report a
# number over fewer cases and still read green.
cp "$cases" "$scratch/typo.jsonl"
printf '%s\n' '{"state": "Something nobody labelled.", "label": "edit"}' >>"$scratch/typo.jsonl"
"$bin" route --laya-models "$table" --laya-model "$laya" --eval "$scratch/typo.jsonl" --json \
    >"$scratch/typo.json" 2>"$scratch/typo.err"
typo_rc=$?
check "an unknown label is refused (exit $typo_rc, naming the class)" \
    '[[ $typo_rc -ne 0 ]] && grep -q edit "$scratch/typo.err"'

[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
