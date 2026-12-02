<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# Can Laya route the roster's five classes?

[laya-models-pm.md](laya-models-pm.md) gives the project manager five classes — `code`, `plan`,
`tool`, `answer`, `retrieve` — and those five are the `kind` values of a ZAYA plan
([zaya-plan.md](zaya-plan.md)), so the planner, the router and the executor read one table. Laya
([laya.md](laya.md)) answers four *different* questions: `code`, `prose`, `short`, `long_doc`. The
`pm.routes` table ([pm.md](pm.md)) bridges them — `code`→`code`, `prose`→`reasoning`,
`long_doc`→`code-heavy`, `short`→*none* — and a confidence floor of `pm.routes_min_confidence`
(0.16) sends anything it is unsure about back to the PM.

The bridge has holes that no test could see, because nothing measured the router on the roster's own
classes or on the way a *subtask* is phrased:

- **`code-heavy` is only reachable by pretending a long document is involved.** The 30B coder sits
  behind `long_doc`, which `laya::classify_request` assigns by *size* (1,024 characters,
  `laya/route.h:kLongDocChars`), not by "this is a big code change".
- **`tool` has no Laya class at all.** Deterministic work — run the tests, read the file, count the
  rows — is the one class where no model should be called, and the four-class router cannot say it.
- **`plan` has no Laya class either.** A request to decide the order of work has to be expressed as
  `prose` (long reasoning) or `code` (if it mentions a file).

`tests/laya_pm_route_cases.json` (20 cases, four per class) measures the roster's *table*, not this
bridge, and twenty hand-written sentences cannot show where a bridge leaks. This document is the
measurement that can: **1,250 cases, 250 per roster class, labelled by construction out of this
repository's own history, logs, docs and tracker**, so "can Laya route roster classes at all?" is a
confusion matrix instead of an opinion.

## 1. Why the labels are built, not asked for

A synthetic set labelled by a language model measures agreement with that model. If a frontier model
reads "rename `parse_header` across the reader" and calls it `code`, a router that agrees is not
*right* — it is *similar*, and the measurement inherits every blind spot of the labeller.

So every case here is cut from a real artifact, and the artifact fixes the class:

| class | artifact the case is cut from | the label follows because |
|---|---|---|
| `code` | a commit's own diff or added hunk (engine, llama.cpp); a ctest row's own assertion | the payload *is* source text; no judgement about the request is involved |
| `tool` | a registered ctest row, a `git grep` that matches N files, a real file's line count | the request names an action whose exact command exists, and `expect` is that command |
| `retrieve` | a section of `docs/*.md` or a real log (`ctest -N`, a `cmake --build` log, `git log --stat`) | the answer is a literal substring of the payload, asserted by `--self-test` |
| `plan` | a closed tracker issue whose body enumerates ≥2 steps | the artifact is a multi-step problem whose outcome is known (it is closed) |
| `answer` | one config row, or one doc sentence that states the fact | the single paragraph that answers it is named in `why` |

Every case carries its evidence in `why` — a commit sha, a `CMakeLists.txt` line, a `docs/…md:line`,
an issue number — and `expect` holds what the artifact fixes (the quote, the command, the fact), so a
checker re-derives the label with no model in the loop:

```sh
# the committed fixture: 50 cases, 10 a class, ids and `why` from the full harvest (the
# `laya_pm_classes_sample` row runs exactly this)
python3 tools/laya_pm_classes.py --self-test --cases tests/data/laya_pm_classes/sample.json \
    --min-per-class 10 --min-per-split 5
# laya_pm_classes: 50 cases, answer 10, code 10, plan 10, retrieve 10, tool 10; OK
```

Three examples, one per kind of evidence:

```
code-001  why: engine commit 3f31e49e04 (…) changes tools/census_watch.py; the payload is that
               commit's own diff, so the request carries source text
tool-001  why: ctest row `update_check` is registered at CMakeLists.txt:663; `ctest -N` lists it,
               so the action is one command
plan-001  why: engine#3697 (CLOSED, closed 2026-11-30) enumerates 3 steps in its body; the issue is
               the artifact that needs sequencing, and its closed state is the outcome
```

### Where the cases come from

`tools/laya_pm_classes.py` harvests them and is deterministic — byte-identical output for the same
inputs, because every variant choice is a crc32 of the case's source key and never `random`:

| family | n | source |
|---|---|---|
| `code-engine` | 155 | `1bit-MONSTER/engine` history: diffs, added hunks, the code a commit replaced |
| `code-llama` | 75 | `1bit-MONSTER/llama.cpp` history, the same way |
| `code-tests` | 40 | a ctest row whose source is in the tree, with its own failing assertion quoted |
| `plan` | 250 | the cached `gh issue list` dump (gitignored; `--fetch-issues` writes it): closed engine issues that enumerate ≥2 steps |
| `tool` | 250 | registered ctest rows, verified `git grep` symbols, churning paths, build targets, 12 one-command asks |
| `retrieve-docs` | 133 | sections of `docs/*.md`, `KNOWN-ISSUES.md`, `README.md` |
| `retrieve-logs` | 137 | `ctest -N`, the `cmake --build` log of this checkout, `git log`, `git show --stat` |
| `answer-config` | 39 | `config/laya-models-pm.json`, `pm-experts.json`, `route-policy.json`, `laya.json`, `zaya-plan.schema.json` |
| `answer-docs` | 215 | definition sentences in `docs/*.md` |
| `answer-curated` | 10 | ten questions the roster docs answer in one paragraph, each with the line |

### The corpus is generated, not committed

`tests/data/laya_pm_classes/cases.json` is **not in git**, and neither is the issue dump. 1,250 cases
is 1.2 MB of JSON; with its 780 KB issue cache it is a 2 MB data blob that no reviewer can read and
that `pr_agent` cannot screen inside its timeout (engine#3720). Nothing is lost by leaving it out,
because the harvest is deterministic — byte-identical for the same inputs — so the ctest row
(`laya_pm_classes`, `tests/laya_pm_classes_corpus.py`) builds the full set into a scratch directory at
test time, runs `--self-test` over it at the full floors (≥100 a class, ≥20 a split) and scores the
rule layer across all five classes.

Two things are committed instead:

- `tests/data/laya_pm_classes/sample.json` — **50 cases, 10 per class**, cut from the same harvest by
  `--sample-per-class 10`, half `dev` and half `test`. Ids are the full corpus's and `why`/`expect`
  are verbatim, so the file shows the shape of the evidence, and the `laya_pm_classes_sample` row
  checks it at the floors 50 cases can meet (≥10 a class, ≥5 a split). The cut is systematic (even
  strides through each class and split), not a prefix: the families are harvested in id order and the
  early ids are the easy ones, so a prefix sample reads flattering — it scored the rule layer 100%
  against 95.8% on the full set, while the stride sample scores 94.0% and `tool` 70% against 79.2%.
  The sample is a reviewable excerpt, never the measurement.
- the harvester and the rule layer (`tools/laya_pm_classes.py`, `tools/laya_pm_preclass.py`), which is
  what actually reproduces the numbers:

```sh
python3 tools/laya_pm_classes.py --llama ../llama.cpp --out build/laya_pm_classes/cases.json
python3 tools/laya_pm_classes.py --self-test --cases build/laya_pm_classes/cases.json
# laya_pm_classes: 1250 cases, answer 250, code 250, plan 250, retrieve 250, tool 250; OK
```

The one input a fresh clone cannot rebuild is the issue dump: `plan` cases are cut from closed tracker
issues, and issue bodies live in the tracker, not in git. `tools/laya_pm_classes.py --fetch-issues`
writes it (network, once, by hand). Without it the ctest row **skips** with
`SKIPPED: plan cases need a full history or the cached issue list` rather than measuring four classes
and calling it five; `LAYA_PM_CLASSES_FETCH=1` lets the row fetch it first. The numbers in §3 are from
the full generated set at the tree state this document describes; a rerun at a later `HEAD` harvests
later commits and will move them, which is why the corpus is generated from the tree rather than
frozen with it.

`--self-test` asserts the invariants a reviewer would otherwise have to hold in their head: every class
is a roster class, every `retrieve` answer is a verbatim substring of its own text, no duplicate ids or
texts, ≥100 cases per class, ≥20 per split (the floors are options, so the 50-case fixture runs the
same code path at 10/5).

### Splits

`dev`/`test` are disjoint **by source**, not by case: a commit's sha, an issue's number, a test's
name, or a doc *file* belongs to exactly one half, so no paragraph, patch or issue is measured twice
and a rule tuned on `dev` has not seen a `test` sibling.

## 2. What was measured

Two passes, on this box (`ryzen`), with the pinned `typed-decisions` checkpoint
(`scripts/fetch-laya.sh`) and the **C++ scorer on the CPU** (`-DONEBIT_LAYA_GGML=OFF`, ~0.8 s per
decision). The ggml-on-HRX path is ~25 ms a decision ([laya.md](laya.md)) and was **not** the path
measured here.

| pass | harness | question | what it is the path for |
|---|---|---|---|
| A | `1bit route --laya-models config/laya-models-pm.json --eval` | the roster's own five-class question | `serve --laya-models` (the table names the executor directly) |
| B | `laya_classify_eval` | `laya::classify_request`: four classes plus the 1,024-character gate | `--pm-router laya` (the shipped bridge, `pm.routes`) |

Both harnesses already existed; neither was re-implemented. `tools/laya_pm_classes_report.py` only
reduces their per-case output, and every table below is printed by it — no number here was typed by
hand:

```sh
# the corpus is generated, not committed (SS1): build/ is gitignored, so this is the natural home
mkdir -p build/laya_pm_classes && d=$PWD/build/laya_pm_classes
python3 tools/laya_pm_classes.py --llama ../llama.cpp --out $d/cases.json
python3 -c 'import json,sys; [print(json.dumps({"state":c["text"],"label":c["class"],"src":c["id"]}))
            for c in json.load(open(sys.argv[1]))["cases"]]' \
    $d/cases.json > $d/cases.jsonl
build/1bit route --laya-models config/laya-models-pm.json --eval $d/cases.jsonl \
    --per-case $d/per5.jsonl --json
python3 tools/laya_pm_classes_report.py --cases $d/cases.json \
    --per5 $d/per5.jsonl --per4 $d/per4.err
```

## 3. The measurement, printed

corpus: 1250 cases, code 250, plan 250, tool 250, answer 250, retrieve 250
families: answer-config 39, answer-curated 10, answer-docs 215, code-engine 155, code-llama 75, code-tests 40, plan 250, retrieve-docs 133, retrieve-logs 137, tool 251

### Corpus

| class | n | dev | test | text chars p50 | >=1024 chars |
|---|---|---|---|---|---|
| `code` | 250 | 125 | 125 | 992 | 118 |
| `plan` | 250 | 125 | 125 | 600 | 0 |
| `tool` | 250 | 125 | 125 | 68 | 0 |
| `answer` | 250 | 109 | 141 | 60 | 0 |
| `retrieve` | 250 | 99 | 151 | 1478 | 220 |

**Pass A — `1bit route --laya-models config/laya-models-pm.json --eval`** (the roster's own 5-class question, the path `serve --laya-models` takes): **595/1250 = 47.6%**, 0 size-gated.

### Pass A: confusion over the five roster classes

| true \ chosen | `code` | `plan` | `tool` | `answer` | `retrieve` | n | recall |
|---|---|---|---|---|---|---|---|
| `code` | **135** | 70 | 32 | 13 | 0 | 250 | 54% |
| `plan` | 77 | **140** | 24 | 7 | 2 | 250 | 56% |
| `tool` | 21 | 51 | **87** | 83 | 8 | 250 | 35% |
| `answer` | 7 | 12 | 4 | **222** | 5 | 250 | 89% |
| `retrieve` | 47 | 106 | 75 | 11 | **11** | 250 | 4% |
| **precision** | 0.47 | 0.37 | 0.39 | 0.66 | 0.42 | | |

### Pass A: confidence per class (the floor is 0.16)

| true class | n | mean conf | p50 | p90 | max | below floor | routed below floor among those it got right |
|---|---|---|---|---|---|---|---|
| `code` | 250 | 0.020 | 0.011 | 0.047 | 0.135 | 250 (100%) | 135 |
| `plan` | 250 | 0.022 | 0.020 | 0.040 | 0.075 | 250 (100%) | 140 |
| `tool` | 250 | 0.015 | 0.013 | 0.029 | 0.057 | 250 (100%) | 87 |
| `answer` | 250 | 0.043 | 0.039 | 0.080 | 0.121 | 250 (100%) | 222 |
| `retrieve` | 250 | 0.008 | 0.005 | 0.018 | 0.073 | 250 (100%) | 11 |

all cases below the 0.16 floor: **1250/1250 = 100%**; mean confidence 0.022; mean top probability 0.277

**Pass B — `laya_classify_eval` (laya::classify_request, the 4-class production path)** — truth is the roster class, the router may only answer one of `code|prose|short|long_doc`:

### Pass B: where the four Laya classes land, by roster class

| true \ chosen | `code` | `prose` | `short` | `long_doc` | n | recall |
|---|---|---|---|---|---|---|
| `code` | **132** | 0 | 0 | 118 | 250 | 53% |
| `plan` | 250 | 0 | 0 | 0 | 250 | 0% |
| `tool` | 230 | 2 | 18 | 0 | 250 | 0% |
| `answer` | 73 | 114 | 63 | 0 | 250 | 0% |
| `retrieve` | 29 | 0 | 1 | 220 | 250 | 0% |
| **precision** | 0.18 | — | — | — | | |

### Pass B: confidence and the size gate, per roster class

| true class | n | mean conf | below 0.16 | size-gated (>=1024 chars) |
|---|---|---|---|---|
| `code` | 250 | 0.645 | 12 (5%) | 118 (47%) |
| `plan` | 250 | 0.391 | 9 (4%) | 0 (0%) |
| `tool` | 250 | 0.301 | 61 (24%) | 0 (0%) |
| `answer` | 250 | 0.101 | 203 (81%) | 0 (0%) |
| `retrieve` | 250 | 0.899 | 15 (6%) | 220 (88%) |

### Pass B as shipped: `pm.routes` + the 0.16 floor

| true class | expert named | left to the PM | of those, below the floor | routes to the roster's executor |
|---|---|---|---|---|
| `code` | code 120, code-heavy 118 | 12 | 12 | 238/250 (95%) |
| `plan` | code 241 | 9 | 9 | 9/250 (4%) |
| `tool` | code 188 | 62 | 61 | 0/250 (0%) |
| `answer` | code 16, reasoning 21 | 213 | 203 | 213/250 (85%) |
| `retrieve` | code 15, code-heavy 220 | 15 | 15 | 0/250 (0%) |

shipped 4-class router routes 460/1250 (37%) to the roster's executor; `tool` cannot be routed at all because no Laya class means "no model".

## Options on the same cases

| option | correct | of | accuracy | model calls |
|---|---|---|---|---|
| **(a)** rule layer alone, no model | 1197 | 1250 | 95.8% | 0 |
| (a) with every payload stripped to its first line (stress probe) | 1021 | 1250 | 81.7% | 0 |
| (a) on the dev split | 558 | 583 | 95.7% | 0 |
| (a) on the test split | 639 | 667 | 95.8% | 0 |
| (a) then Laya for the residue | 1171 | 1250 | 93.7% | the residue |
| **(b)** the shipped 4-class bridge, `pm.routes` + the floor | 460 | 1250 | 36.8% | 1 |
| (b) best fitted 4->1 re-mapping (an upper bound: fitted on this set) | 647 | 1250 | 51.8% | 1 |
| (b) best re-mapping + the floor, unfired -> PM | 638 | 1250 | 51.0% | 1 |
| **(c)** a retrained head's headroom over (a) | 53 | 1250 | 4.2% | 1 |

best mapping per Laya class: `code`->`plan`, `long_doc`->`retrieve`, `prose`->`answer`, `short`->`answer`

### (a) per class

| class | n | correct by the rule layer | accuracy | arm that fires most |
|---|---|---|---|---|
| `code` | 250 | 250 | 100.0% | patch |
| `plan` | 250 | 249 | 99.6% | plan |
| `tool` | 250 | 198 | 79.2% | imperative |
| `answer` | 250 | 250 | 100.0% | default |
| `retrieve` | 250 | 250 | 100.0% | quote |

### (a): the rule layer's own confusion

| true \ chosen | `code` | `plan` | `tool` | `answer` | `retrieve` | n | recall |
|---|---|---|---|---|---|---|---|
| `code` | **250** | 0 | 0 | 0 | 0 | 250 | 100% |
| `plan` | 0 | **249** | 0 | 0 | 1 | 250 | 100% |
| `tool` | 0 | 0 | **198** | 52 | 0 | 250 | 79% |
| `answer` | 0 | 0 | 0 | **250** | 0 | 250 | 100% |
| `retrieve` | 0 | 0 | 0 | 0 | **250** | 250 | 100% |
| **precision** | 1.00 | 1.00 | 1.00 | 0.83 | 1.00 | | |

### Which arm of (a) fires

| arm | n | correct | accuracy |
|---|---|---|---|
| default | 302 | 250 | 83% |
| quote | 251 | 250 | 100% |
| plan | 249 | 249 | 100% |
| patch | 157 | 157 | 100% |
| imperative | 148 | 148 | 100% |
| source | 70 | 70 | 100% |
| command | 50 | 50 | 100% |
| testfix | 22 | 22 | 100% |
| codetask | 1 | 1 | 100% |

(c)'s headroom over (a) is **53 of 1250 cases (4.2%)**: a retrained head can only win what the rules still miss, and it costs a labelled corpus, a train run, a pinned checkpoint and a floor re-measured per release. Against (a)+Laya the headroom is 79, because the model's residue is worse than the roster's own default.


## 4. What the numbers say

**Pass A answers the question in the title: yes, partly, and not at a usable confidence.** The
roster's own five-class question scores 595/1250 = 47.6% zero-shot — real signal over the 20% chance
line, but the per-class rows are the story:

- `answer` is the one class it reads properly (89%).
- `retrieve` is the one it cannot see at all (4%): those excerpts are read as `plan` 106 times and
  `tool` 75 times, because a log with a question about one of its rows looks like work to do.
- `code` (54%), `plan` (56%) and `tool` (35%) sit between "half right" and "coin flip": `plan` leaks
  to `code` 77 times, `tool` to `answer` 83 times and to `plan` 51 times.

And **every single case is below the 0.16 floor**: mean confidence 0.022, max 0.135, and the
second table counts 1,250 of 1,250 under 0.16 — including the 595 it got right. A class the router is
never confident about is effectively unreachable in production, which is exactly what the shipped
`min_confidence: 0.0` in `config/laya-models-pm.json` papers over, and why [pm.md](pm.md) says a floor
"picked before a fine-tune is a guess". Here is the guess, measured: at 0.16 the five-class table
would route **nothing**; at 0.0 it routes on a score it does not believe.

**Pass B answers the second half: the shipped four-class bridge does not carry the roster.** Two rows
are the whole problem:

- **`plan` → `code`, 250 of 250.** Not one planning request was read as `prose` or anything else; the
  nearest of the four classes is always `code`. Through `pm.routes` that means the 30B coder is asked
  to decide the plan — and only the 9 requests that fell under the floor reached the PM at all.
- **`tool` → `code` 230, `short` 18, `prose` 2.** A `tool` step must call no model; every one of
  these calls one, so the class is 0% routable by construction. There is no Laya class whose row is
  "none".
- `answer` looks healthy (85% reach the PM) but **by fall-through, not by classification**: 203 of
  250 are under the floor, and the mean confidence for a question the router should be good at is
  0.101. The floor is doing the work the classifier does not.
- `code` and `retrieve` are the two classes the bridge *does* carry — but half of `code` (118/250)
  gets there through the **size gate**, i.e. as `long_doc` at confidence 1.0, which is the only way
  `code-heavy` is ever reached. That is the "pretending a long document is involved" hole, counted.

Shipped end to end, the four-class bridge routes 460/1250 (36.8%) cases to the executor the
roster names — and the routes it gets right are the two whose executor happens to be a coder.

## 5. The cheapest fix, with its number

Ordered by cost, all three measured on the same 1,250 cases (the tables in §3):

**(a) A deterministic pre-classifier in front of Laya — 95.8% (1197 of 1250), no model, 16 µs a decision.**
`tools/laya_pm_preclass.py` is eight ordered arms over syntactic facts: a patch (`diff --git`, `@@`), a
crash report, a test named with a failure verb and the file it lives in, a plan/sequence phrase, a
leading imperative verb or a named command, and a source path with a code verb. First match wins, else
`answer`. It is legitimate here in a way a rule layer for `answer` vs `plan` would not be, because
these are *shapes*: a message that carries a diff carries `diff --git`, and a name in backticks that
is a registered ctest row is a thing to run. Per class (same block): `code` 100%, `plan`
99.6%, `tool` 79%, `answer` 100% (which is the default arm, so its recall
is arithmetic — read its precision), `retrieve` 100%. With every payload stripped to its
first line the rules still reach 81.7%, which is the honest estimate for a request that
arrives without its evidence. The rule layer costs nothing to run, is auditable line by line, and
cannot drift between releases (16 µs a decision in the Python prototype — eight regexes; a C++
port of the same eight arms is a microsecond). One more number decides the design: **letting Laya answer the residue
the rules leave (`arm == "default"`) scores 93.7% — worse than the rules alone**, because
on the items no arm recognises the router's five-class answer is less often right than the roster's own
default. The model is not a fallback here; it is a regression.

**(b) Re-mapping Laya's four classes — a ceiling of 51.8%, and that number is fitted on the
set it is measured on.** The shipped mapping scores 460/1250 (36.8%). Even the *best* assignment of
each Laya class to one roster class (fitted, so optimistic) tops out at 51.8%: four clusters
cannot separate five classes, and the confusion in §3 shows why — `code` absorbs 100% of `plan` and
92% of `tool`, so whatever `code` is mapped to, two roster classes lose. Re-mapping is free to try and
provably insufficient; it also cannot fix `tool`, which needs *no* class rather than a better one.

**(c) Extending/retraining the classifier — its headroom over (a) is 53 cases (4.2%).** A retrained
head can only win the cases (a) still misses: on this set that is 53 items, and it needs
a labelled corpus (this one), a train run, a checkpoint to pin, a floor per release, and a
re-measurement after every bump. The measured gap between "a fine-tune would help" and "the rules
already answer" is the number a training PR has to beat — before this set existed, that number was
unknown and the fine-tune was the default plan.

**Recommendation: (a), then stop.** Put the rule layer in the engine *before* Laya
(`laya::roster_class(state)` at the top of `classify_with_table`/`classify_request`), let it answer
the classes whose shape decides them, and keep the four-class router for the residual — the same
division `laya::classify_request` already makes for the size gate, which is itself a rule of this
kind and already ships. `tool` short-circuits to the executor with no model in the path, which is the
one row of the roster that cannot be honoured any other way. Re-mapping stays as the fallback for a
deployment that will not take a code change (it is free, and it is worth 460/1250 (36.8%) → its best
51.8%). Retraining waits for a corpus of *real* subtask goals from `/v1/route/decisions`
([laya-models.md](laya-models.md)), where the labels come from what the executor did — this set says
what the ceiling of a cheap fix is, not what a fine-tune would score.

None of this weakens the roster: the five classes stay the plan's `kind` values, and `zaya_plan`'s
schema/grammar/roster test is untouched. The change is on the router's side of the seam, where the
mismatch is.

## 6. What this does not show

- **The corpus carries its evidence, and the rule layer capitalises on that.** A `code` case's label
  is structural *because* the diff is in the text; a request like "the build is broken, can you look"
  has no artifact to be labelled from and is not in the set. So 95.8% (1197 of 1250) is an upper bound for (a)
  on requests that arrive without their payload; the payload-stripped probe (81.7%) is the
  closest honest estimate of the lower one.
- **`answer` is the rule layer's default**, so its recall is arithmetic, not discrimination:
  everything no arm recognised lands in `answer`. Its precision is the number worth reading.
- **One box, one checkpoint.** The confidences belong to the pinned `typed-decisions` safetensors read
  by the C++ scorer; the ggml-on-HRX path scores the same ([laya.md](laya.md)) but was not re-measured
  here, and a different checkpoint would move every confidence in §3.
- **`retrieve` and `code` are long by construction** (1,478 and 992 median characters), so Pass B's
  size gate fires on most of them. That is the finding, not an artifact: the four-class router can
  separate those two from the rest only by length.
- **No training.** Nothing here fine-tunes anything; `--dump-encoder` ([laya-models.md](laya-models.md))
  is what a follow-up would use, and §5 says what it would have to beat.

## 7. Tests

| row | what it proves |
|---|---|
| `laya_pm_classes` (`tests/laya_pm_classes_corpus.py`) | the corpus regenerates from this checkout into a scratch dir and is well-formed at the full floors (five roster classes only, `expect` a verbatim substring, ids unique, splits disjoint by source and non-empty, ≥100 cases per class, ≥20 per split), and the rule layer scores it across all five classes. Skips with `SKIPPED: plan cases need a full history or the cached issue list` when the issue cache is absent |
| `laya_pm_classes_sample` (`tools/laya_pm_classes.py --self-test` on `tests/data/laya_pm_classes/sample.json`) | the committed 50-case fixture holds the same invariants at the floors 50 cases can meet (≥10 a class, ≥5 a split): the reviewable half of the corpus cannot rot silently |
| `laya_pm_preclass` (`tools/laya_pm_preclass.py --self-test`) | the rule layer's arm table: each of the roster's own class descriptions lands in its own class, and the neighbouring classes' probes do not move |
