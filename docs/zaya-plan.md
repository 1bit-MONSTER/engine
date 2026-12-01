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
# The ZAYA plan: a decomposition the engine can execute

A ZAYA planner is a good decomposer and an 8B model, which means its JSON is usually right and
occasionally not. This page is the contract that removes "usually": **one object, a fixed set of keys,
a bounded number of subtasks, and an acceptance predicate drawn from a fixed list of checks** — written
as a JSON Schema a validator can enforce ([`config/zaya-plan.schema.json`](../config/zaya-plan.schema.json))
*and* as a GBNF grammar that makes anything else unrepresentable while the model is decoding
([`config/zaya-plan.gbnf`](../config/zaya-plan.gbnf)). The plan's `kind` values are the roster classes of
[`config/laya-models-pm.json`](laya-models-pm.md), so a subtask can only name a class the router can also
route to, and one test holds the two files to each other.

The engine executes the plan ([`app/pm_plan.cpp`](../app/pm_plan.cpp), [pm.md](pm.md) "Running a plan"):
a request carrying a `plan` field runs the subtasks in order, hands each one to the door its `kind`
names, and checks each one's `acceptance` itself. The contract says what and in what order; the
executor is who runs it and who decides whether it worked.

```json
{"plan":[
 {"id":"s1","kind":"retrieve","goal":"Find every call site of parse_header in moe/ and list them with file and line.",
  "inputs":["moe/"],"deliverable":"build/call-sites.txt",
  "acceptance":{"check":"file_parses","arg":"build/call-sites.txt"},
  "budget":{"tokens":2000,"seconds":120}},
 {"id":"s2","kind":"code","goal":"Rename parse_header to parse_gguf_header and update every call site listed in build/call-sites.txt.",
  "inputs":["build/call-sites.txt"],"deliverable":"build/rename.patch",
  "acceptance":{"check":"diff_applies","arg":"build/rename.patch"},
  "budget":{"tokens":8000,"seconds":900}},
 {"id":"s3","kind":"tool","goal":"ctest --test-dir build -R 'gguf|moe' --output-on-failure",
  "inputs":[],"deliverable":"build/ctest.log",
  "acceptance":{"check":"file_exists","arg":"build/ctest.log"},
  "budget":{"tokens":1,"seconds":600}}
]}
```

## The fields

| field | type | what the executor does with it |
|---|---|---|
| `plan` | 1-8 subtasks, in execution order | the whole decomposition; there is nothing else in the object |
| `id` | `s1`..`s8` | the subtask's name. A later subtask names an earlier one by this id in `inputs`. Unique within a plan |
| `kind` | `code` \| `plan` \| `tool` \| `answer` \| `retrieve` | the roster class, i.e. who runs it: the coder model, the PM, the deterministic executor, the PM in prose, the long-text reader ([laya-models-pm.md](laya-models-pm.md)) |
| `goal` | string, 1 unit | one instruction to the executor. It must stand alone: the executor gets nothing else — not the conversation, not the plan. For a `tool` subtask it **is the command line** (an argv, not a shell line) |
| `inputs` | 0-4 strings | paths, or the ids of earlier subtasks whose deliverable it needs. Empty when the goal is self-contained |
| `deliverable` | string | what the subtask leaves behind, as a path or a named artefact, so the next step and the check can find it |
| `acceptance.check` | `test` \| `file_exists` \| `file_parses` \| `diff_applies` \| `json_schema` | the kind of verdict |
| `acceptance.arg` | string | the check's argument: a command, a path, a patch, or `path::schema` for `json_schema` |
| `budget.tokens` | integer 1..999999 | the output-token cap for the model that runs the subtask (`tool`: nominal, 1) |
| `budget.seconds` | integer 1..999999 | the wall-clock cap |

Both budget caps are required and the executor stops at whichever binds first. A subtask that hits a
cap is **failed**, not partially done: a plan whose step "mostly" finished cannot be composed into an
answer that says so without lying.

### The five checks

The enum is closed because a check the executor cannot run is not an acceptance predicate — it is a
sentence. `test` is the general one (an exit status is the verdict), and the other four are the shapes
that otherwise get written as `test` with a hand-rolled command:

| check | `arg` is | passes when |
|---|---|---|
| `test` | a command | it exits 0. The command goes through the plan allowlist like a `tool` subtask's, because it is written by the planner too |
| `file_exists` | a path | the path exists |
| `file_parses` | a path | it parses as the format its extension names: `json`/`jsonl`, `gguf` (magic and version), `toml`, `patch`/`diff` (the unified-diff shape), `md`/`txt`/`log` (non-empty UTF-8). An extension with no parser is a failure |
| `diff_applies` | a patch file | `git apply --check` accepts it against the workdir |
| `json_schema` | `path::schema` | the file validates against that schema, with the same validator the plan itself was checked by |

## The bounds, all of them

| bound | value | why |
|---|---|---|
| subtasks | 1-8 | past eight a decomposition is a transcript; the count is the one thing a weak planner inflates |
| inputs | 0-4 per subtask | a subtask with nine inputs is not self-contained, it is a search |
| strings | 1-400 units per string | a unit is one character or one JSON escape. No key, no value, no free text outside a string |
| budget | 1-999999, six digits, no leading zero | a zero cap is a subtask that can never finish |
| kinds | 5, the roster | the router and the planner read one class list |
| checks | 5 | every one is runnable by the executor |
| whitespace | 16 bytes between tokens | a plan is not a place to lay out a poem; two-space indentation still fits |
| keys | the contract's seven, no others | every object is closed, so an executor that reads `owner` and one that ignores it cannot disagree about the same plan |

The key order is fixed (`id`, `kind`, `goal`, `inputs`, `deliverable`, `acceptance`, `budget`) although
the format does not require it: a small model follows a fixed order far more often than it picks one,
and a fixed order keeps the grammar linear instead of a permutation. The `id` slots are `s1`..`s8` for
the same reason — an id is a name for a reference, not a place to be creative.

## Running a plan

The executor is the engine, not the model ([`app/pm_plan.cpp`](../app/pm_plan.cpp); the serving side is
[pm.md](pm.md) "Running a plan"). A `POST /v1/chat/completions` whose body carries a `plan` field —
the subtask array, or the plan document, or the string holding that JSON — runs it instead of a PM round:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d "{\"plan_run\": \"rename-parse-header\", \"plan\": $(cat plan.json | jq -c .plan)}"
```

`plan_run` names the run (the engine makes one when it is absent). The plan is validated first, by the
same validator `tests/zaya_plan_test.cpp` uses, against the compiled-in
[`config/zaya-plan.schema.json`](../config/zaya-plan.schema.json): a plan that does not validate is
refused with the validator's own message (`$.plan[1].kind: …`) and nothing runs.

### Who runs a subtask

| `kind` | the door | what the executor does |
|---|---|---|
| `code` `plan` `answer` `retrieve` | `delegate` ([pm.md](pm.md)) | the roster row for the class names the model (`config/laya-models-pm.json`, built in; `--pm-plan-roster FILE`); the brief is `goal` + the deliverable + the `inputs` *resolved* (an earlier `id` becomes that subtask's deliverable's text, a path becomes the file's text — a chat model cannot open a file); `budget.tokens` is its `max_tokens`; the answer is written to `deliverable` |
| `tool` | the allowlisted runner | `goal` is split into argv with **no shell** (`;`, `\|`, `&`, `$`, backticks, `<>`, globs are refused by name), `argv[0]` must be on the allowlist (`true`, `false`, `ctest`, `git`, `cmake`, `ninja`, `python3`, `pytest`, `cat`, `grep`, `wc`, `ls`; `--pm-plan-allow` replaces it; a path is never a name), and stdout/stderr/exit become the deliverable. A non-zero exit is a failure of the subtask |
| `tool` whose `goal` starts `spawn_worker` | `spawn_worker` ([pm.md](pm.md)) | `spawn_worker worker=… box=… class=… task=…` posts the same versioned proposal as the tool; with no `--pm-spawn-url` the subtask is refused with that reason. The verdict is the executor's (its `acceptance.checked` is false: the worker delivers later) |

The contract has no field for a worker, so the instruction is where a plan names one — with the tool's
own name, parsed strictly (`worker=`, `box=`, `class=`, `task=`; an unknown key or a missing one is a
refusal with the reason). A field in the schema would be the tidier home for it, and that is an open
question for the contract, not something the executor should invent.

Both caps bind. `budget.seconds` is the command's timeout (killed) and the expert's read timeout;
`budget.tokens` is `max_tokens`, and a reply whose `finish_reason` is `length` (or whose
`usage.completion_tokens` reaches the cap) fails the subtask rather than counting as partly done.

### The verdict is the engine's

`acceptance` is run by the engine after the subtask, never by the model that produced the output, and it
is the only thing that makes a subtask `passed`. Its `diagnostic` is the text a repair step needs (the
exit and the tail of the output, the parser's message and offset, `git apply`'s own complaint).

A failed acceptance stops the run: the schema has no `on_failure` field, so there is nothing that could
say "continue anyway", and the subtasks after the failure are reported `not_run` with that reason. The
repair/escalation loop (feed the diagnostic back to the same class, one bounded retry, then escalate
`code` to the roster's heavier arm, then re-plan) is a deliberate follow-up; the diagnostic is already
the shape it needs.

### State, and running a plan again

A run writes an append-only JSONL file, one line per subtask start and end
(`--pm-plan-log DIR`, default `$XDG_STATE_HOME/1bit/plan-runs`; the shape is `app/route_log.h`'s flat
record). `(run_id, subtask_id)` is the idempotency key: re-posting a plan with a run id whose log already
has a subtask **passed** reports that subtask `skipped` (`resumed: true`) and does not run it again — the
command is not re-run, the expert is not called again, the worker proposal is not re-sent. That is what
makes a resume safe: applying the same patch twice is a failure at best.

The reply carries `pm.run` (run id, per-subtask status `passed`/`failed`/`skipped`/`not_run`, the
acceptance verdict and its diagnostic, tokens, milliseconds, deliverables, and the log's path) beside the
`pm.delegations`/`pm.spawns` the tool loop already reports.

## Why a grammar and not "answer in JSON, please"

Asking for JSON gets JSON most of the time, and the failure mode is the expensive one: a plan that
parses into something *slightly* different (a `kind` that is not a class, a missing `acceptance`, nine
subtasks) and then fails deep in the executor, after the first two steps have already run and spent
their budget. A GBNF grammar turns that class of failure into an impossibility: the sampler cannot emit a
token that leaves the grammar, so the worst a weak planner can do is a *bad plan*, never an unparseable
or out-of-contract one.

Measured on this box, 2026-11-30, `llama-cli` from `third_party/llama.cpp`'s build:

| | result |
|---|---|
| `--grammar-file config/zaya-plan.gbnf` | accepted, then generated under it: `Qwen3-4B-Instruct-2507-Q4_K_M`, temp 0, a 700-token cap, prompt "Split this job into subtasks … add a JSON Schema for the ZAYA plan and a test that proves bad plans are rejected" -> one grammar-conformant subtask, pretty-printed with two-space indentation, **and it validates against the schema** |
| `-j "$(cat config/zaya-plan.schema.json)"` (llama.cpp's own schema-to-grammar) | **refused** in this build: `Failed to initialize samplers`. Not a verdict on the schema — `-j '{"type":"object"}'` fails the same way, so the converter's output does not compile here at all (`b3-53e83e1bc`, 2026-11-30) |

That second row is why both artefacts ship, and why the grammar is the one a runtime installs. The schema
is the contract — the thing a client, a validator and a reviewer read, and the thing a test can check
after the fact. The grammar is the generator constraint, and it is the one that works today. They are not
equals: the grammar is **stricter** (fixed key order, 400 units per string, 16 bytes of whitespace), so
everything the grammar accepts validates against the schema. One case in the corpus exists to keep that
direction honest (`grammar-overlong-goal.json`: 401 characters pass the schema's 2400 and fail the
grammar's 400).

How a row is constrained depends on the route that serves it:

- **NPU route**: the request's `grammar` field is a GBNF string (`docs/npu.md`), compiled by
  `app/npu_grammar.h` — the same parser `tests/zaya_plan_test.cpp` uses to prove the shipped file.
- **llama-server (HRX)**: `--grammar-file config/zaya-plan.gbnf`, or the file's text as the request's
  grammar, as measured above.
- **Anywhere else**: validate with the schema before executing. `config/zaya-plan.schema.json` is
  draft 2020-12 and uses only `type`, `enum`, `minLength`, `maxLength`, `minimum`, `maximum`,
  `minItems`, `maxItems`, `items`, `properties`, `required` and `additionalProperties`.

## What the plan is not

- **It is not the executor, and the executor is not the model.** The plan is the contract; the thing that
  runs it is the engine (`app/pm_plan.cpp`, [pm.md](pm.md) "Running a plan"), which dispatches each
  subtask through the two doors `docs/pm.md` carries — `delegate(expert, task, context)` for a model,
  `spawn_worker(worker, box, class, task)` for an executor — and runs each `acceptance` itself. `kind` is
  the roster class, so a `tool` subtask is the one that goes to neither.
- **It carries no dependency graph.** `inputs` naming an earlier `id` is the whole of the ordering: a
  plan is executed top to bottom, and a step that needs another one's output names it.
- **It cannot express unique ids.** JSON Schema has no `uniqueItems` for a field of objects and a
  grammar has no memory, so `tests/zaya_plan_test.cpp` *asserts* that a repeated id passes both
  checkers — the uniqueness rule is the executor's, and it has a test saying so.

## Tests

`ctest -R zaya_plan` (`tests/zaya_plan_test.cpp`, no checkpoint, no device, no tokenizer):

- the schema uses only keywords the validator implements — a keyword it does not know is a FAIL,
  so a schema edit is honoured or red, never silently ignored (the rule `app/npu_json_schema.h` follows).
  The validator itself is `app/zaya_plan.cpp` now, shared with the executor, so this test and a refused
  plan cannot disagree about what the contract is;
- the grammar compiles on the engine's own GBNF parser and accepts the text a model emits: compact, one
  space after each separator, and pretty-printed at indent 2; and refuses text before or after the object;
- **every case in `tests/data/zaya_plans/` gets the answer its `expect` field names**: three good plans
  (a three-step decomposition, a one-subtask `tool` plan, and an eight-subtask plan that reaches the
  ceiling) pass both, eight bad plans are refused by both — unknown `kind`, missing `acceptance`, nine
  subtasks, unknown `acceptance.check`, an extra key, an empty plan, a zero budget, an id outside
  `s1`..`s8` — and the overlong-goal case is refused by the grammar alone;
- the bounds are the bounds: 8 subtasks pass and 9 do not, all five kinds and all five checks pass and a
  sixth of either does not, 400 characters of `goal` pass and 401 do not, 4 inputs pass and 5 do not,
  999999 passes and 0 does not, a raw control byte inside a string is refused;
- the loader (`onebit::plan::load`, the function the executor calls) refuses the two rules neither
  checker can express — a repeated id, and an `inputs` entry naming a subtask that runs later — and reads
  a good plan into its subtasks; the schema compiled into the binary is the file this row was given;
- the roster cannot drift: the model table's classes are exactly the schema's `kind` enum, and the
  backend sharing is the sharing the roster means.

`ctest -R pm_plan_route` (`tests/pm_plan_route.sh`, no GPU: a mock llama-server, a mock Lemonade and a
mock worker executor) runs a plan through the executor: the order, the roster's model per class with
`budget.tokens`, every acceptance check, the append-only run log, a resume that repeats no side effect,
a failing acceptance that stops the run with its diagnostic, an invalid plan refused by the validator,
the allowlist (a command off it, and a shell metacharacter), and a `spawn_worker` subtask with and
without an executor. [pm.md](pm.md) has the row by row.

A new case is one file: `{"why": "...", "expect": "accept" | "reject" | "reject-grammar-only", "plan":
{...}}`. `why` is what the reader sees when it fails, so a case that is not obvious is not allowed to be
silent. The same corpus is validated against the shipped schema with `jsonschema` 4.26 out of tree
(2026-11-30: all 12 cases agree with their `expect`); CI does not install `jsonschema`, which is why the
in-tree validator reads the same schema file with exactly those keywords.
