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
# The project manager's roster: `config/laya-models-pm.json`

[pm.md](pm.md) makes one model the Project Manager and gives it `delegate(expert, task, context)`.
[laya-models.md](laya-models.md) puts several models behind one port and lets Laya pick the model and
the device for each request. This table joins them: **Laya decides which kind of work a step is, and
the class decides who executes it.** The classes are not invented here — they are the `kind` values of a
ZAYA plan ([zaya-plan.md](zaya-plan.md)), so the router, the planner and the executor read one roster.

```sh
1bit serve --laya-models config/laya-models-pm.json --laya --port 8000
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"ctest -R laya_models is red; what does the log say?"}]}'
# X-1bit-Route: tool <confidence> hrx     (a tool step: deterministic work, no model needed)
```

## The table

| class | model | device | alias | why this class exists |
|---|---|---|---|---|
| `code` | `Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf` | `hrx` | `Qwen3-Coder-30B-A3B-HRX` | implementation, refactor, debug, a patch. The coder is the reviewer's specialist (`config/pm-experts.json`, `code-heavy`) and the only class that should write source. |
| `plan` | `ZAYA1-8B` | `hrx` | `ZAYA1-8B-PM` | decomposition, design, a trade-off, an order of work. This is the PM itself ([pm.md](pm.md)): the one model allowed to decide what the steps are, and the one the plan grammar constrains ([zaya-plan.md](zaya-plan.md)). |
| `tool` | *(the PM's row — no model is called)* | `hrx` | `ZAYA1-8B-PM` | run the tests, read a file, count something, apply a patch. Deterministic work: the executor runs it and nothing is generated. |
| `answer` | `ZAYA1-8B` | `hrx` | `ZAYA1-8B-PM` | prose from what is already known: a short explanation, a summary, a recommendation. The PM answers itself, as `--pm` already does for general conversation. |
| `retrieve` | `Qwen3.8-27B-NVFP4` (`qwen38-27b-nvfp4-rot128.gguf`) | `hrx` | `Qwen3.8-27B-NVFP4-HRX` | find and quote something inside a long text that is already at hand: a log, a diff, a transcript, a document. `--ctx-size 65536`, because that is what the class is for. |

Three backends for five classes, which the format allows on purpose ("two classes may name the same
model, device and args: they share one backend"). `plan` and `answer` share the PM's backend because
they are the same model doing two different jobs: the *contract* differs (a grammar-constrained plan vs
free prose), not the weights, and the caller can tell them apart from `X-1bit-Route`. `tool` shares it
for a different reason — see below.

Every class needs a `model`, so the table cannot say "no model at all"; `tool` is the class whose work
needs none, and its row names the PM's own model so that a client that pins the alias gets an answer
instead of an error. Nothing in the PM path sends a `tool` subtask there: the executor runs it
(`acceptance.check` is its verdict, [zaya-plan.md](zaya-plan.md)). Laya's own `noul` question type — a
yes/no with no criteria — is a *question* shape, not a route class, so it cannot express this row either.

The plan executor ([zaya-plan.md](zaya-plan.md) "Running a plan") resolves a subtask's `kind` through
this table, which is what keeps one roster: the row's `alias` is the model id the delegate request names
and the subtask's `budget.tokens` is its `max_tokens`, so a class's model is a property of the class and
not of the plan. A deployment whose Lemonade catalog uses other ids points `--pm-plan-roster FILE` at its
own copy of this file (or edits `alias`), rather than teaching the plan a model name.

`default` is `answer`: a step Laya is unsure about is one the PM answers itself, which is the only
choice that cannot send work to the wrong specialist. `min_confidence` stays `0.0` for the same reason
the game table's does — the confidence measured below is far too low to threshold on, and a threshold
picked before a fine-tune is a guess. There is no `size_gate`: a long pasted document is `retrieve`'s
job, and Laya found it without a gate in the cases below.

## What a deployment must set

The shipped paths are one box's (`strixhalo`, 2026-11-30) and `1bit serve` refuses a path it cannot
find, naming the class and the file. Four things move per deployment:

| what | this box | a deployment sets |
|---|---|---|
| the coder | `/data/models/qwen3-coder-30b-a3b/Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf` (16.5 GiB) | any `Qwen3-Coder-30B-A3B` Q4-family GGUF; nothing in the table depends on the quant |
| the PM | `/data/dev/cl-hf/z3660/ZAYA1-8B-ZQ8L0b.gguf` (10.9 GiB) | `ZAYA1-8B` in whatever quant the box ships ([pm.md](pm.md) names `zaya1-8b-Q4_K_M.gguf` in the Lemonade catalog) |
| the reader | `/data/dev/cl-loom/q27out/qwen38-27b-nvfp4-rot128.gguf` (14.6 GiB) | any 27B-class long-context model, or drop the `retrieve` class and its case file rows |
| the devices | `hrx` everywhere | `npu` for a class that fits the NPU, `cpu` when there is no GPU; every row is validated against `npu`/`hrx`/`cpu`/`hybrid` at start |

`1bit serve --laya-models` starts **one child per distinct backend and loads all of them at start**, so
this table is about 42 GiB of weights resident before the first request. On a smaller box, drop
`retrieve` (the 27B) first: `code`, `plan`, `answer` and `tool` still cover the roster, and the plan's
`kind` enum in [zaya-plan.md](zaya-plan.md) is the one line to edit with it.

## Measuring it

The measurement is the path serve takes: the table's question over the last user message, one Laya
`choice` among the five classes.

```sh
scripts/fetch-laya.sh                      # once: the pinned typed-decisions checkpoint, ~808 MiB
tests/laya_models_pm.sh build/1bit ~/.local/share/1bit/laya/typed-decisions   # the ctest row: 20 cases, the 0.70 floor
```

`tests/laya_pm_route_cases.json` holds 20 cases, four per class, each `{"src", "state", "label"}` — a
one-sentence step phrased the way a subtask's `goal` is phrased, so one corpus measures both places the
table is used (triaging an inbox message, and picking an executor for a planned subtask). It is a JSON
*document*, not a `.jsonl`, for the reason the tree's other labelled corpora are (`tests/laya_route_cases.json`,
`tests/laya_class_boundary_cases.json`): `*.jsonl` is where this tree puts run output, and `tools/copyright.py`
refuses to pass a *tracked* one — one object per line has no comment syntax, so the file cannot carry the
notice every tracked file carries. `1bit route --eval` reads one object per line, so the script above writes
that form into its scratch directory; for a `--per-case` run, write it yourself:

```sh
python3 -c 'import json,sys; [print(json.dumps(c)) for c in json.load(open(sys.argv[1]))["cases"]]' \
    tests/laya_pm_route_cases.json > /tmp/pm-cases.jsonl
1bit route --laya-models config/laya-models-pm.json --eval /tmp/pm-cases.jsonl --per-case out.jsonl --json
```

The cases were
written before the first run, with one edit after it: `pm-retrieve-03` said "the decision about the plan
grammar", which carries `plan`'s own word, and was reworded to "what we settled about the plan grammar".
Both versions score 16/20; the reworded one misses to `answer` instead of `plan`.

**Measured, 2026-11-30**: this branch's `1bit` (engine `74849f9d` plus the files of this PR; no commit since
`0a7ee4d1` touches `laya/models.*`, `laya/eval.*`, `app/route_eval.cpp` or `app/main.cpp`, so the first
run, done with that binary, is the same measurement), the pinned `typed-decisions` checkpoint, the C++
scorer on the CPU, 20 cases.

| | result |
|---|---|
| accuracy | **16/20 = 0.80** |
| per class (support 4 each) | `code` recall 0.75 / precision 1.00 · `plan` 1.00 / 0.80 · `tool` 0.75 / 0.75 · `answer` 1.00 / 0.67 · `retrieve` 0.50 / 1.00 |
| confusion (rows true, columns chosen) | `code` 3,0,**1**,0,0 · `plan` 0,4,0,0,0 · `tool` 0,**1**,3,0,0 · `answer` 0,0,0,4,0 · `retrieve` 0,0,0,**2**,2 |
| confident? | no: mean confidence 0.027, mean top probability 0.293, ECE 0.507, log loss 1.278 |
| decision time | p50 824 ms, p90 982 ms (783/845 on the same box an hour earlier; the CPU scorer. ggmlc's `laya` on HRX is the 25 ms path, [laya.md](laya.md)) |

The misses are the boundary this roster actually has, and they are worth reading instead of the average:

- **`retrieve` → `answer` (2 of 4).** "Read the 30-page driver notes and say which kernel parameter the
  hang is blamed on" reads like a question, and `answer` is the class that answers questions. If the
  executor needs those two separated, the wording to tighten is `retrieve`'s ("find and *quote*"), not
  the schema: `answer` is the safe wrong answer — the PM answers, nothing is lost but the long reader.
- **`code` → `tool` (1 of 4).** "gguf_meta_test segfaults … find the bug and fix it" names a test, and
  `tool` starts with "run the tests". The class that changes code has to be picked on "fix", not on the
  test's name.
- **`tool` → `plan` (1 of 4).** "Compute the median … and print it" is one command, and the model read
  it as deciding something.

So: a zero-shot base checkpoint is a starting point, not a measured router (Laya's own README says as
much, and [laya-models.md](laya-models.md) says it for the game table too). The path that changes the
number is the one that exists: log decisions with `/v1/route/decisions` (each carries the `state` and
Laya's `laya_class`), attach the true label from what the executor did with the step, and fine-tune the
head with `tools/laya_finetune/train_head.py`. `laya_models_pm` (`tests/laya_models_pm.sh`) holds the
floor at 0.70, so a wording change that costs the table three cases is red and one that costs a case is
not.

Twenty cases say whether the table's wording survives a change; they cannot say whether the *router*
carries the five classes, because four cases per class is not a measurement. [laya-pm-classes.md](laya-pm-classes.md)
does that with 1,250 cases cut from this tree's history, logs, docs and tracker: the roster's five-class
question scores 47.6% with **every** case under the 0.16 floor, the shipped four-class bridge routes
36.8% to the roster's executor (`plan` is read as `code` 250 times of 250, and `tool` has no class at
all), and a deterministic rule layer in front of Laya scores 95.8% with no model. Read that before
choosing between a re-mapping, a rule layer and a fine-tune: it measures all three on one set.

## Tests

| row | what it proves |
|---|---|
| `laya_models` (`tests/laya_models_test.cpp`, no checkpoint) | the table parses, the 5-class roster is in order, every class has a row, three backends, `default` is `answer`, the coder is not the PM's model, `tool` shares the PM's row — and the 20 cases are labelled, use only the table's classes and give each class 3-5 of them |
| `zaya_plan` (`tests/zaya_plan_test.cpp`, no checkpoint) | the table's classes are exactly the schema's `kind` enum, so the roster and the plan contract cannot drift |
| `laya_models_pm` (`tests/laya_models_pm.sh`, checkpoint, 77 without) | `1bit route --eval` on the cases: 20 cases, none gated, 4 per class, accuracy ≥ 0.70, and an unknown label refused by name |
