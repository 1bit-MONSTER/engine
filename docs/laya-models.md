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
# Several models behind one port: `1bit serve --laya-models`

`--laya` ([laya.md](laya.md)) picks a *device* for the one model a `serve` runs. `--laya-models FILE`
picks the *model and its device* for every request: a model table names its own classes, the Laya
question that tells them apart, and for each class the model that answers it and where it runs.
A client sends `"model": "auto"` and Laya decides each request.

The first table is the game agent's (engine #1313): quick reflex steps go to a small model on the
NPU, and planning goes to a bigger model on HRX. The second is the project manager's roster
([laya-models-pm.md](laya-models-pm.md)): its classes are the `kind` values of a ZAYA plan
([zaya-plan.md](zaya-plan.md)), so one file is both the router's table and the roster the planner may
name, and one test holds the two together.

```sh
1bit serve --laya-models config/laya-models-game.json --laya --port 8000
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"A zombie is 2 blocks to the left. Next action?"}]}'
```

## The table

```json
{
 "question": {
  "instructions": "What does the game agent need to answer this step?",
  "classes": {
   "reflex": "one quick action from what is in view right now: ...",
   "plan": "planning: a crafting tree, a build plan, choosing the next goals, ..."
  }
 },
 "default": "plan",
 "min_confidence": 0.0,
 "size_gate": {"chars": 1024, "class": "plan"},
 "classes": {
  "reflex": {"model": "~/models/npu/Qwen3-0.6B", "device": "npu", "alias": "Qwen3-0.6B-NPU"},
  "plan": {"model": "~/models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf", "device": "hrx",
           "alias": "Qwen3-Coder-30B-A3B-HRX", "args": ["--ctx-size", "16384"]}
 }
}
```

| field | meaning |
|---|---|
| `question.instructions`, `question.classes` | one Laya `choice` question; the classes are its options, in the file's order |
| `default` | the class a request takes when Laya's confidence is below `min_confidence` (default: the first class) |
| `size_gate` | optional: a request this long or longer is that class, with no model call and no `min_confidence` |
| `classes.<c>.model` | a `.gguf` file or an NPU model directory; `~` and paths relative to the table's directory resolve |
| `classes.<c>.device` | `npu`, `hrx`, `cpu` or `hybrid`, passed to the row's `1bit serve --device` |
| `classes.<c>.alias` | the name replies carry (default: the file name); a request naming it skips Laya |
| `classes.<c>.args` | extra `1bit serve` arguments for that row |
| `classes.<c>.bin` | optional: the `1bit` binary that serves that row (default: this one), e.g. a release build that carries the sealed NPU kernels while this one is a source build |

Every class needs a row, and every row a class; an unknown device, a missing model file, or one alias for
two different backends is refused by name at start. Two classes may name the same model, device and args:
they share one backend.

## What a request does

1. Each row runs as its own `1bit serve -m <model> --device <device>` child on a loopback port, started
   when serve starts. The NPU row is exactly the NPU route, the HRX row exactly the HRX route. `/health`
   answers 200 once every row is ready.
2. A request whose `model` is a row's alias goes to that row (`pinned`). Any other name (`auto` by
   convention) is decided by Laya: the table's size gate, then the table's question about the **last user
   message** (each step of an agent is its own decision; the system prompt is the same on every one).
   A state asked before is answered from a cache (4,096 states), at 0 ms.
3. The class's row answers. Below `min_confidence` the `default` class's row answers.

The scorer is the one `--laya` uses: ggmlc's GGUF daemon on HRX0 when the build has it, else the C++
scorer (`ONEBIT_LAYA_DEVICE=npu` with the NPU add-on puts its encoder on the NPU).

## What a reply says

| where | what |
|---|---|
| `X-1bit-Route` | `<class> <confidence> <device>`, the `--laya` format (`pinned 0.00 npu` for a pinned request) |
| `X-1bit-Route-Model` | the alias of the row that answered |
| `X-1bit-Route-Ms` | the Laya decision in milliseconds (0.0 when pinned or cached) |
| `X-1bit-Route-Id` | the decision's id in `/v1/route/decisions` |
| body `route` (non-streamed) | `id`, `class`, `laya_class`, `confidence`, `model`, `device`, `router_ms`, `cached`, `request_ms` |
| body `model` | the row's alias |

`GET /v1/route/decisions?since=ID&limit=N` returns the last decisions (up to 512 kept) after `since`,
oldest first: the fields above plus the reply's `prompt_tokens`, `completion_tokens`, `prompt_tok_s` and
`decode_tok_s` from its `usage` and `timings` (llama-server and the NPU routes both send them; a streamed
reply has none of them, and no status). A **classified** decision also carries `state` — the text Laya was
asked about, i.e. the last user message — and `state_len`, its full length in bytes. `state` is bounded to
4 KiB: `state_len > len(state)` means what is in the log is a prefix, so a long prompt cannot grow the log
without bound and a reader cannot mistake a truncated state for the whole one. A `pinned` request has no
`state` at all: it was never a decision, and `state_len` is `-1` rather than `0` so that "classified an empty
state" and "not classified" cannot be read as the same thing. `GET /v1/route/table` returns the table's question and each class's
model and device. `GET /v1/models` lists `auto` and every alias. `GET /metrics` adds, by class, model and
device: `onebit_route_decisions_total`, `onebit_route_router_ms_sum` / `_count` (Laya decisions only),
`onebit_route_request_ms_sum` / `_count`, `onebit_route_completion_tokens_total`,
`onebit_route_prompt_tokens_total`, and `onebit_route_last_decode_tok_s` by model and device. These are the
numbers a demo HUD reads; every one was measured by serve or reported by the backend. After them come the
`loom_serve_*` series of every backend on the Loom route, as its loom-serve reports them, with a
`backend="<alias>"` label added (engine#3743). That includes the speculative-decoding counters
`loom_serve_model_observation_total{…,field="draft_proposed_tokens"}` and `{…,field="draft_accepted_inputs"}`, which
loom-benchmark's `perf.py` reads acceptance from. A llama.cpp backend adds nothing there.

## Limits

- `--laya-models` takes no `-m`, `--device`, `--pm`, `--embed`/`--rerank` or a role; per-row options go in
  `args`. Linux only.
- Laya's zero-shot answer to a new question is a starting point, not a measured router: the base
  checkpoints are near chance on decision types they were not tuned for (Laya's own README). The game
  table's accuracy is measured below, and a head-only fine-tune on the game's own logged decisions
  (`tools/laya_finetune/`, below) raises its confidence on them (engine #1313).

## Measuring and fine-tuning the router

```sh
# accuracy of the table's question over labelled states, by the path serve takes (size gate, then Laya)
1bit route --laya-models table.json --laya-model DIR --eval cases.jsonl [--json] [--per-case per.jsonl]
# the decision head's input for each state, for a head-only fine-tune
1bit route --laya-models table.json --laya-model DIR --dump-encoder cases.jsonl --out dump/ [--rotate]
```

A case is one JSON line, `{"state": TEXT, "label": CLASS, "src": optional id}`, where `state` is exactly what
serve classified (the last user message). A line without a `label` is skipped by `--eval`.

**From a decision log to cases.** `/v1/route/decisions` carries the `state` for every classified request, so a
demo's log is data. It does *not* carry the true label — the engine knows what it asked, only the game knows
whether the step worked — so the join is explicit:

```sh
curl -s 'localhost:8000/v1/route/decisions?limit=512' | jq '.data' > decisions.json
# keep the states and the router's own answer (self-agreement, NOT accuracy -- `--eval` skips these)
jq -c '.[] | select(.state) | {state, label: .laya_class, src: .id}' decisions.json > self.jsonl
# or attach the outcome: labels.json is {"<id>": "reflex"|"plan", ...} written by the demo
jq -c --slurpfile L labels.json '.[] | select(.state) | select($L[0][(.id|tostring)])
       | {state, label: $L[0][(.id|tostring)], src: .id}' decisions.json > cases.jsonl
```

A line whose decision was cached still carries the state it was cached under, so replaying a log measures the
same decisions serve made. A decision whose `state_len` exceeds `len(state)` must be dropped or re-sent with a
shorter prompt: `--eval` would otherwise classify a prefix the demo never sent.

**The head itself: `tools/laya_head_finetune.py` (engine#1313 item 3).** `--dump-encoder` writes the encoder state and
`--eval` scores a classifier; this takes the dump and fits the classifier, so "before/after routing accuracy" has both
halves on the same cases, encoder and class order:

```sh
1bit route --laya-models table.json --laya-model DIR --dump-encoder cases.jsonl --out dump/
tools/laya_head_finetune.py dump/ --holdout 0.5     # before (the table's logits) vs after (a ridge head), held out
```

The split is by **case and stratified by label**, not by index: a decision log is written in arrival order and a demo's
arrival order is class-contiguous, so an index split holds out a class rather than a sample of each. `--holdout 0` fits
and scores on everything and reports `in-sample`, because a number is not a gate until you know which it is.

`--eval` prints accuracy, per-class support, recall and precision, the confusion matrix (rows true, columns
chosen), serve's mean confidence, the mean top probability, ECE (10 equal bins over the top probability), log
loss and the decision time p50 and p90. Size-gated cases are counted (`gated`), since serve would gate them too.

`--dump-encoder` writes three files to `--out`:

| file | content |
|---|---|
| `h.f32` | every sequence's encoder output after the final norm, float32 little-endian rows of `d`, back to back |
| `cases.jsonl` | per sequence: `src`, `rotation`, `label` (an index into `options`, -1 unlabelled), `options` (the order the sequence carried them), `qtype`, `offset` and `len` (rows in `h.f32`), `markers`, and the engine's own `logits` and `probabilities` |
| `dump.json` | `d`, `rows`, `cases`, `skipped_size_gated`, `rotate`, the question and the checkpoint |

The head (`type_emb`, the two head layers and `scorer`) maps these rows to the option logits, so a trainer
needs neither the encoder nor a second tokenizer. The engine's logits in each line let it check first that its
head reproduces the engine. Size-gated cases are skipped because serve never asks Laya about them. `--rotate`
writes every rotation of the options with the label moved along, so a fine-tune cannot learn "the first option
wins".

Measured on this box (`typed-decisions/`, the 20 game steps of the measurement below, the CPU scorer under
`thermal-run`, 4 cores at nice 19):

| | result |
|---|---|
| `--eval` | 19/20, the same single miss as serve's run below; reflex recall 0.917, plan recall 1.000; mean confidence 0.154, ECE 0.248, log loss 0.373; decision p50 1159 ms on 4 cores at nice 19 |
| `--dump-encoder --rotate` | 40 sequences, 4,404 rows (18 MB) |
| a torch copy of the head over the dump | reproduces the engine's probabilities within 2.4e-7 (logits 1.3e-6) on all 40 |
| option order | mean \|p(reflex) in one order - the other\| 0.065 (max 0.171); 1 of 20 decisions flips with the order |

### Fine-tuning the head (`tools/laya_finetune/`)

```sh
# 1. labelled cases -> the head's input, every option order (see the join above for labels)
1bit route --laya-models table.json --laya-model DIR --dump-encoder train.jsonl --out dump-train/ --rotate
1bit route --laya-models table.json --laya-model DIR --dump-encoder dev.jsonl   --out dump-dev/   --rotate
# 2. head-only fine-tune on the CPU (torch + numpy): the encoder is frozen, its output is in the dump
tools/laya_finetune/train_head.py --model DIR --train dump-train --dev dump-dev --out NEW_DIR [--epochs 4] [--lr 2e-5]
# 3. before / after on held-out cases, by the path serve takes, and the same numbers from the per-case files
1bit route --laya-models table.json --laya-model DIR     --eval test.jsonl --per-case before.jsonl
1bit route --laya-models table.json --laya-model NEW_DIR --eval test.jsonl --per-case after.jsonl
tools/laya_finetune/metrics.py before.jsonl after.jsonl
```

`train_head.py` trains `type_emb`, the two head layers and `scorer` (`head.py` is the head of `laya/scorer.cpp` in
torch) on Laya's proper reward (log score + 0.5 spherical score), class-weighted, with early stopping on dev log loss.
It then refits the `choice:k` temperature on dev, and keeps the checkpoint's own temperature when the refit lands on
the grid's edge: a separable dev set says nothing about how sure to be. `NEW_DIR` is a copy of `DIR` with only the head
tensors' bytes replaced (same names, dtypes, shapes and offsets), the temperature in `rl_agent_config.json`, and
`finetune.json` (data, seed, epochs, dev before and after, command line). It refuses to overwrite an existing `NEW_DIR`.
Serve takes it unchanged: `--laya-model NEW_DIR`.

Measured on the game (engine #1313, the private `laya-plays` harness): labels are the step kind each logged decision
was made for. Episodes were held out whole: `test` = the hand-labelled steps, `test2` and `test3` = later episodes
the fine-tune never saw.

| set | rows | correct, base / fine-tuned | log loss, base / fine-tuned |
|---|---|---|---|
| test | 39 | 33 / 33 | 0.543 / 1.395 |
| test2 | 110 | 107 / 106 | 0.478 / 0.294 |
| test3 | 56 | 55 / 55 | 0.475 / 0.188 |

The fine-tune keeps accuracy and makes the router much surer on the game's own steps (log loss 0.48 -> 0.19-0.29). On the
hand-written `test` set it is overconfident on its misses, so read the table row by row, not as one number. A
second label tried in the harness, "plan" for a reflex step whose game action failed, taught the head nothing: 0 of 10
held-out failed-reflex rows moved to plan, because those failures come from the plan and are not visible in the
reflex step's own state. That label needs a planner's view of the same state, not the reflex prompt.

## Tests

`tests/laya_finetune_test.py` (ctest `laya_finetune`, no checkpoint; skips without torch): `train_head.py` on a
synthetic checkpoint (the head's real tensor names at d 32) and a dump whose label sits on the right option's marker
row. Dev log loss must fall and accuracy must not; every non-head byte of the new `model.safetensors` must be
identical, the head must change, the temperature must land in its bucket, an existing `--out` must be refused; and
`metrics.py` must agree with a hand-computed `--per-case` file.
`tests/laya_models_test.cpp` (ctest `laya_models`, no checkpoint): parsing, the question, the pick and
its fallback, aliases, shared backends, the size gate, the refusals, and the shipped game table.
`tests/laya_eval_test.cpp` (ctest `laya_eval`, no checkpoint): the eval's arithmetic on hand-computed cases.
The five rows below are registered in **every** configure now; `tests/laya_e2e_guard.sh` turns "no checkpoint" into a
**77 skip** naming `ONEBIT_LAYA_ROUTE_MODEL` and `scripts/fetch-laya.sh`, and a *configured but wrong* path into a
failure (engine#3161). They genuinely run where a checkpoint exists — measured on this box with
`~/.local/share/1bit/laya`: `laya_checkpoint` PASS.

`tests/laya_eval_e2e.sh` (ctest `laya_eval_e2e`): `--eval` and `--dump-encoder`
on the real scorer, the report's counts, the dump's files against each other, the refusals.
`tests/laya_models_e2e.sh` (ctest `laya_models_e2e`): two rows on fake
llama-servers behind real `1bit serve` children; the reply comes from the row the headers name, pinned and
cached requests, the decisions log, the table, `/v1/models` and `/metrics`, and the refusals.

## Measured

Strix Halo, 2026-11-07, `config/laya-models-game.json` with this box's paths: Qwen3-0.6B (Q4NX) on the NPU and
Qwen3-Coder-30B-A3B Q4_K_M on HRX, the C++ scorer on the `typed-decisions/` checkpoint (CPU), and 20
hand-labelled game steps (12 reflex, 8 plan) sent as `model: auto`, `max_tokens 48`, temperature 0.
The NPU row ran from a release build (`bin`), because the source build had no NPU add-on.

| | result |
|---|---|
| ready, both rows (the 30B from the page cache) | 16 s |
| class right, zero-shot | **19/20**: reflex 11/12, plan 8/8. The one miss, "place a wall block here", went to plan at confidence 0.01 |
| confidence | low throughout: 0.01-0.57, median 0.13. `min_confidence` stays 0 until the fine-tune |
| Laya decision (`router_ms`) | p50 **302 ms** (259-358): the CPU scorer on a shared box. ggmlc's GGUF scorer on HRX (25 ms p50 in [laya.md](laya.md)) is the fast path |
| decode, from the replies' `timings` | NPU p50 85.2 tok/s, HRX p50 86.8 tok/s |
| headers, `route` object, `/v1/route/decisions` and `/metrics` | agree on all 20 (11 decisions npu, 9 hrx) |

Qwen3-0.6B thinks by default, so a 48-token budget can end inside the thinking: every NPU reply above had an empty
`content` with all 48 tokens in `reasoning_content`. A request with `"chat_template_kwargs":{"enable_thinking":false}`
gets the answer in `content` (checked on the same row). Routing does not depend on it.
