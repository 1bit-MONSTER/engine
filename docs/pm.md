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
# The Project Manager (`1bit serve --pm`)

ZAYA1-8B is made for reasoning and calls tools reliably. `1bit serve --pm` makes the served
model the Project Manager of the engine: it keeps every conversation, answers what it can
itself, and hands a task that fits an expert's domain to that expert model, then relays the
expert's answer to the user. The experts are ordinary Lemonade models: the PM asks Lemonade to
run one, Lemonade loads it (it keeps two LLMs at once, so one expert runs beside the PM), and
the expert's answer comes back as a tool result.

This is different from Laya ([laya.md](laya.md)), which sorts requests among *devices* for one
model. The PM routes among *models*, and the model itself decides.

```
client ──POST /v1/chat/completions──▶ 1bit serve --pm ──▶ ZAYA (llama-server, resident)
                                          │   ◀── delegate(expert="code", task=...)
                                          └──POST ${lemonade-url}/api/v1/chat/completions, model = expert id──▶ Lemonade ──▶ expert
                                              ◀── the expert's answer (tool result) ──▶ ZAYA composes the final answer ──▶ client
```

## Running it

**From Lemonade** (the normal way; the engine is embedded in Lemonade, which owns model loading,
bind address, port and auth):

- Pick the catalog entry `ZAYA1-8B-PM-1bit` in Lemonade's model browser (our fork's
  `server_models.json`). Its `recipe_options` carry `"onebit_pm": true`, and the `onebit` recipe
  then starts `1bit serve --pm --lemonade-url http://<its own host>:<port>`. Nothing else to set.
- Or add ZAYA as a custom recipe: Lemonade's `POST /v1/pull` registers user models (the `user.*`
  namespace), and the `onebit` recipe reads `recipe_options.onebit_pm` from a user registration
  exactly as from the built-in catalog:

  ```sh
  curl -X POST http://127.0.0.1:13305/api/v1/pull -H 'Content-Type: application/json' -d '{
    "model_name": "user.ZAYA1-8B-PM-1bit",
    "recipe": "onebit",
    "checkpoint": "1bit-MONSTER/ZAYA1-8B-GGUF:zaya1-8b-Q4_K_M.gguf",
    "recipe_options": {"onebit_pm": true},
    "labels": ["chat", "tool-calling"]
  }'
  ```

  `recipe_options.onebit_pm_experts` may name an experts file (below); without it the engine's
  built-in experts apply. Remove the registration with `POST /v1/delete` (`{"model_name":
  "user.ZAYA1-8B-PM-1bit"}`).

The experts' catalog ids (`Qwen2.5-Coder-7B-Instruct-1bit`, `Qwen3-Coder-30B-A3B-Instruct-1bit`,
`Qwen3.8-27B-1bit`, `gpt-oss-20b-mxfp4-1bit`) are ordinary `-1bit` entries in the same catalog:
each can be pulled and chatted with on its own. Lemonade downloads an expert's GGUF the first time
the PM asks for it, so pull the experts you want ahead of time.

**Standalone**, against a running Lemonade:

```sh
1bit serve -m zaya1-8b-Q4_K_M.gguf --alias ZAYA1-8B-PM --pm --lemonade-url http://127.0.0.1:13305
# optional: --pm-experts my-experts.json, --pm-spawn-url http://127.0.0.1:8791 (agent workers, below)
# optional: --pm-router laya   (the engine asks the Laya router which expert first; below)
```

The other `1bit serve` options apply unchanged (device, `--ctx-size`, recipes). `--pm` does not
combine with `--laya` or with `--embedding`/`--reranking`.

## What a request does

1. The PM's system prompt (who it is, when to answer and when to delegate, the experts with their
   `use_when` text) goes first; a system message of the client's follows it.
2. The PM gets two tools: `experts()` lists the experts; `delegate(expert, task, context)` hands
   a self-contained brief to one of them. With `--pm-spawn-url` it gets a third, `spawn_worker`
   (below). The round runs greedy (temperature 0 unless the request
   sets one) with `chat_template_kwargs.enable_thinking` false (`pm.thinking` or the request's own
   value changes that), and stops at the end of a tool call.
3. A `delegate` call becomes one non-streaming chat request to
   `${lemonade-url}/api/v1/chat/completions` with `model` = the expert's catalog id (and the
   expert's `max_tokens`). Lemonade loads the model if it is not loaded. The expert's full answer
   is the tool result, cut at `pm.max_result_bytes` (UTF-8 safe, with a note when cut). One line
   is logged per delegation: expert, task length, milliseconds, ok or why not.
4. The loop runs at most `pm.max_rounds` rounds (default 4); the last round offers no tools, so
   the PM must answer. A round without a tool call is the final answer.
5. Tool calls are read from llama-server's parsed `tool_calls`, or from the text of the answer in
   ZAYA's own form (`<zyphra_tool_call><function=delegate><parameter=expert>code</parameter>…`)
   or Qwen's `<tool_call>{"name": …, "arguments": {…}}</tool_call>`.
6. The reply is a normal chat completion under the served model's name, plus a `pm` object
   (`rounds`, `delegations` with `expert`, `id`, `ms`, `ok`, and `spawns` with `worker`, `box`,
   `class`, `model`, `ms`, `ok`, `reason`) and an `X-1bit-PM` header. With
   `"stream": true` the final answer arrives as SSE chunks (a role chunk, `reasoning_content` and
   `content` pieces, a finish chunk, `[DONE]`).

When Lemonade is not reachable, answers an error, or the expert returns nothing, the tool result
says so ("delegation to … failed: …") and the PM answers alone, saying the expert was not
available. It never fails silently, and never pretends an expert answered.

## The experts file

`config/pm-experts.json` is built into the binary; `--pm-experts FILE` (or Lemonade's
`onebit_pm_experts`) replaces it.

```json
{
  "pm": {"max_rounds": 4, "max_result_bytes": 32768, "delegate_timeout_s": 1800, "thinking": false},
  "experts": [
    {"expert": "code", "id": "Qwen2.5-Coder-7B-Instruct-1bit", "domain": "programming",
     "use_when": "Writing, fixing, explaining or reviewing code…", "max_tokens": 4096}
  ]
}
```

| Field | |
|---|---|
| `expert` | the name the PM uses in `delegate(expert=…)` |
| `id` | the model's Lemonade catalog id: what the PM asks Lemonade to run |
| `domain`, `use_when` | shown to the PM; this text is the routing |
| `max_tokens` | the expert's answer budget (0: Lemonade's default) |
| `pm.max_rounds` | PM rounds per request, tool rounds included (default 4) |
| `pm.max_result_bytes` | an expert's answer is cut here before the PM sees it (default 32768) |
| `pm.delegate_timeout_s` | read timeout for one expert answer (default 1800) |
| `pm.thinking` | `enable_thinking` for the PM's rounds (default false) |
| `pm.system_prompt` | replaces the built-in prompt (the experts list is still appended) |
| `pm.chat_path` | Lemonade's chat path (default `/api/v1/chat/completions`) |

The defaults: `code` → Qwen2.5-Coder-7B-Instruct (Q4_K_M, 4.7 GB, Apache-2.0: light and quick
to load, the default for code), `code-heavy` → Qwen3-Coder-30B-A3B-Instruct (large refactors and
long repositories; an 18 GB load), `reasoning` → Qwen3.8-27B (long reasoning, mathematics,
analysis), `agentic` → gpt-oss-20b (tool-heavy agentic tasks). General conversation is the PM's
own; there is no expert for it.

## Routing with Laya (`--pm-router laya`)

`--pm` alone leaves the choice of expert to the model: it reads the experts' `domain` and
`use_when` text and decides for each request. `--pm-router laya` moves that decision into the
engine first. Before the PM's first round, the engine asks its Laya router (the same scorer and
the same `classify_request` as `--laya`, [laya.md](laya.md)) which class the request is — Laya
answers `code`, `prose`, `short` or `long_doc`, with a calibrated confidence — and looks the
class up in the `pm.routes` table of the experts file:

| class | expert by default | the class means |
|---|---|---|
| `code` | `code` | source code, a script, a fix to a program, or an explanation of code |
| `prose` | `reasoning` | an explanation, plan or advice that needs a longer written answer |
| `long_doc` | `code-heavy` | work over a long pasted document, log, table, transcript or file |
| `short` | *(none)* | a greeting, a quick fact, a calculation, a one-line answer |

A class with no expert (an empty name in the table), an expert the file does not list, or a class
the router is less sure of than `pm.routes_min_confidence` (default 0.16, the route policy's
floor) leaves the request to the PM, which answers it itself exactly as with the default router.
Otherwise the engine makes the `delegate` call itself, as one normal tool round, and the PM
composes the final answer from the expert's answer, as it does for its own delegation. The reply's
`pm.routing` object carries what the router said: `class`, `score`, `ms`, and `expert` when one
was chosen.

Laya has no class for a *heavy* code task, so `code-heavy` is reached through `long_doc`: a long
pasted document goes to the larger coder. A decision costs about 0.4-0.6 s with the C++ scorer on
the CPU and about 25 ms with ggmlc's `laya` on HRX (`-DONEBIT_LAYA_GGML=ON`, [laya.md](laya.md)).
The checkpoint is the one `--laya` uses: `--laya-model DIR`, else `$ONEBIT_LAYA_MODEL`, else
`~/.local/share/1bit/laya` (`scripts/fetch-laya.sh`); without one, serve refuses to start rather
than route by guess.

```sh
1bit serve -m zaya1-8b-Q4_K_M.gguf --alias ZAYA1-8B-PM --pm --pm-router laya \
  --laya-model ~/.local/share/1bit/laya --lemonade-url http://127.0.0.1:13305
```

### What this router scores on our own corpus, and why it is not our default

Measured 2026-12-01/02 on 1,250 structurally-labelled cases with the pinned `typed-decisions` checkpoint
(`docs/laya-pm-classes.md`, engine#3720):

| path | correct | accuracy | model calls |
|---|---|---|---|
| the deterministic rule layer alone | 1197 / 1250 | **95.8 %** | 0 |
| the roster's own five-class question (`--laya-models --eval`) | 595 / 1250 | 47.6 % | 1 |
| **this section's bridge (`pm.routes` + the 0.16 floor)** | 460 / 1250 | **36.8 %** | 1 |

Two facts decide the default. `retrieve` is read correctly 4 % of the time, `plan` is read as `code` on all 250
of its cases, and `tool` has no Laya class at all, so it cannot be routed in principle. And on the five-class
question **every one of the 1,250 cases lands below the 0.16 floor** (mean confidence 0.022), which means the
floor — not the model — is already deciding every request: the bridge falls through to "the PM answers itself"
100 % of the time.

So the router stays available (`--pm-router laya`, and the `pm.routes` table above is still the contract) but it
is **not the configuration we ship or run**: the deterministic rule layer in front of it is 59 points better on
the same cases for no call, and a router that never clears its own floor is a cost with no routing. The bar for
returning a model to this slot is the rule layer's residue, not the 47.6 % — and a candidate that answers below
`pm.routes_min_confidence` is not in the loop at all, however good its answers would have been. engine#3718
carries the pre-registered comparison (Nemotron 3.5 Decision, mid-December) against exactly this table.

## Planning, not one delegation: `docs/zaya-plan.md`

A request that needs several steps is not one `delegate` call. `docs/zaya-plan.md` is the object ZAYA
writes when it decomposes work: 1-8 subtasks, each with a roster class, a goal, its inputs, a
deliverable, one machine-checkable `acceptance` predicate and a budget — a JSON Schema for the
validator and a GBNF grammar that makes anything else unrepresentable while it is decoded. The roster
those classes name is `config/laya-models-pm.json` (`docs/laya-models-pm.md`), so the class a subtask
names is the class the router can route to. The plan decides *what* and *in what order*; the executor
below decides *who runs it* and *whether it worked*.

## Running a plan (`plan` in the request)

A request with a `plan` field runs the plan in the engine (`app/pm_plan.cpp`) instead of the tool loop:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "plan": [
    {"id":"s1","kind":"retrieve","goal":"List every call site of parse_header in moe/ with file and line.",
     "inputs":["moe/"],"deliverable":"build/call-sites.txt",
     "acceptance":{"check":"file_exists","arg":"build/call-sites.txt"},"budget":{"tokens":2000,"seconds":120}}
  ],
  "plan_run": "rename-parse-header"
}'
```

The field is the contract's subtask array; the plan document itself (`{"plan":[...]}`) and the string
holding that JSON — what the model answered — are accepted too. `plan_run` names the run; without it the
engine makes one. The request needs no `messages`, and no PM round runs: nothing has to be remembered
between subtasks because the plan already says the order, and the engine holds it. A plan that does not
validate is refused with HTTP 400 and the validator's own message, before anything runs:

```json
{"error":{"message":"plan: $.plan[1].kind: \"edit\" is not one of [\"code\",\"plan\",\"tool\",\"answer\",\"retrieve\"]"}}
```

What each subtask goes through:

| `kind` | who runs it | what the engine does |
|---|---|---|
| `code`, `plan`, `answer`, `retrieve` | the **delegate** door | the roster row for the class (`config/laya-models-pm.json`, built in; `--pm-plan-roster FILE`) names the model; the brief is the goal, the deliverable path and the inputs *resolved* — an input naming an earlier subtask becomes that subtask's deliverable's text, a path becomes the file's text (a chat model cannot open a file, so handing it a path hands it a guess); `budget.tokens` is its `max_tokens`, and the answer is written to the deliverable |
| `tool` | the **allowlisted runner** | the goal *is* the command line: split into argv (**no shell** — `;`, `\|`, `&`, `$`, backticks, `<>`, globs are refused by name), `argv[0]` must be on the allowlist (`true`, `false`, `ctest`, `git`, `cmake`, `ninja`, `python3`, `pytest`, `cat`, `grep`, `wc`, `ls`; `--pm-plan-allow a,b,c` replaces it; a path is never a name), and stdout/stderr/exit are written to the deliverable |
| `tool` whose goal starts `spawn_worker` | the **spawn_worker** door | `spawn_worker worker=NAME box=BOX class=CLASS task=TEXT` posts the same versioned proposal as the tool does; with no `--pm-spawn-url` the subtask is refused with that reason instead of waiting |

A `tool` subtask whose `goal` is prose is not a command: the allowlist refuses its first word and the
subtask fails with that word in the diagnostic. That is the rule — the deterministic executor runs
deterministic work, and `acceptance` is where the plan says what the result must look like.

Then the acceptance predicate, and **the engine runs it, never the model that produced the output**
([zaya-plan.md](zaya-plan.md#the-five-checks) has the table). Nothing is graded by the party being
graded: an `acceptance.ok` in the report is a check this process executed, and its `diagnostic` is the
text a repair step would need.

A failed acceptance stops the run. The contract has no `on_failure` field, so there is no "continue
anyway" to honour: the subtask is `failed` with its diagnostic, the ones after it are `not_run`, and
`pm.run.stopped` says where. The repair/escalation loop is the next PR (see "Next" below).

### State: `--pm-plan-log`, and running a plan again

A run's state is an append-only JSONL file, one directory (`--pm-plan-log DIR`; default
`$XDG_STATE_HOME/1bit/plan-runs`, else `~/.local/state/1bit/plan-runs`), one file per run id. A line is a
subtask start or end (`t`, `run`, `sub`, `phase`, `kind`, `model`, `exit`, `acceptance`, `tokens`, `ms`,
`deliverable`, `diagnostic`), and one whole line is one `write(2)` to an `O_APPEND` descriptor. The shape
is `app/route_log.h`'s: flat, and the keys that exist are the ones that were measured.

The directory is created if it is not there and resolved once (`weakly_canonical`), and it has to be an
absolute path: a relative `--pm-plan-log` — or a relative `$XDG_STATE_HOME` — refuses the run with
`plan: the run log is not writable: the run log directory "<dir>" is not an absolute path` instead of
guessing a working directory. The file is `DIR/<run_id>.jsonl`, `run_id` held to `[A-Za-z0-9._-]{1,64}`,
the join checked to still be inside the resolved directory (and refused, naming both paths, if it is not),
and the file opened `O_NOFOLLOW`: a symlink standing where a run's log belongs refuses the run rather
than being written through. `pm.run.log` quotes the resolved path, which is the file a resume reads.

`(run_id, subtask_id)` is the idempotency key. Re-posting a plan with a run id the log already has
resumes it: every subtask whose last recorded end **passed** is reported `skipped` (`resumed: true`) and
is not run again. That is the destructive case this exists for — `git apply` of the same patch twice is a
failure at best — so a tool subtask's command, an expert call and a worker proposal are each made once
per `(run id, subtask)`.

### Reading the report: `pm.run`

The reply is an ordinary OpenAI body (its `choices[0].message.content` is a one-paragraph summary, so a
plain client sees something) plus a `pm` object in the style the tool loop already uses:

```json
"pm": {"rounds": 0, "delegations": [...], "spawns": [...],
       "run": {"id": "rename-parse-header", "status": "passed",
               "log": "/home/me/.local/state/1bit/plan-runs/rename-parse-header.jsonl",
               "workdir": ".", "tokens": 4210, "tokens_reported": 2, "ms": 1832,
               "subtasks": [{"id": "s1", "kind": "retrieve", "status": "passed",
                             "model": "Qwen3.8-27B-NVFP4-HRX", "ms": 1210, "tokens": 1900,
                             "deliverable": "build/call-sites.txt",
                             "acceptance": {"check": "file_exists", "arg": "build/call-sites.txt",
                                            "ok": true, "checked": true, "detail": "stat build/call-sites.txt",
                                            "diagnostic": ""}}],
               "deliverables": ["build/call-sites.txt"]}}
```

`status` is `passed`/`failed`/`skipped`/`not_run` per subtask, and the run is `failed` if any subtask is.
`tokens` is the sum of the backends' `usage.completion_tokens`; `tokens_reported` says how many subtasks
reported one, so a `0` is never mistaken for "no usage". A `spawn_worker` subtask's verdict is the
executor's acceptance, and its `acceptance.checked` is `false`: the worker delivers later, and the report
does not claim a file was verified.

### The plan options

| option | default | what it does |
|---|---|---|
| `--pm-plan-roster FILE` | `config/laya-models-pm.json`, built in | the table `kind` resolves through. A deployment whose Lemonade catalog ids differ from the roster's `alias` values edits this, not the plan |
| `--pm-plan-log DIR` | `$XDG_STATE_HOME/1bit/plan-runs` | where a run's JSONL goes. Must be an absolute path: it is created and resolved once, and a relative one refuses the run (500) rather than landing somewhere the working directory decides |
| `--pm-plan-workdir DIR` | serve's own directory | where a plan's commands run and its deliverables land. A plan is not sandboxed: it writes here, so point it at the tree the plan is about |
| `--pm-plan-allow a,b,c` | the twelve in the table above | the commands a `tool` subtask and a `test` acceptance may run |

All four need `--pm`. A serve that cannot write its run log, or whose roster does not parse, refuses the
run with 500 and the reason rather than running unlogged.

### Next: the repair loop (not in this PR)

A failed subtask stops the run with its diagnostic, which is the input a repair step needs and this PR
deliberately does not build. The shape it should take: feed the diagnostic and the deliverable back to
the **same** class for one bounded retry, then escalate `code` to the roster's heavier arm
(`code-heavy` in `config/pm-experts.json`), then re-plan with the failure as context — every step
recorded in the same JSONL with the attempt number, so a run's history stays one file.

## Starting an agent worker (`--pm-spawn-url`)

Some work is not one expert answer: it edits files, builds, measures, or runs for hours. For that
the PM gets a third tool, `spawn_worker(worker, box, class, task)`, but only when `--pm-spawn-url
URL` names an executor. The option is off by default; without it the tool is not offered at all.

ZAYA only *proposes*. The engine POSTs a versioned proposal to the executor's `/propose` path:

```json
{"schema_version": 1, "worker": "build-1", "box": "ryzen", "class": "code", "task": "..."}
```

The executor either accepts it or refuses it with a reason, and either answer comes back as the
tool result: on a refusal the PM says the worker was not started and answers the request anyway.
The engine starts nothing itself — no shell, no tmux, no model choice of its own.

The executor owns the guards, so they cannot drift with the model: the worker name must match
`[a-z0-9-]{1,24}`, the class picks a model from a local table (a remote or public provider is
refused), the endpoint is health-checked before launch, a name that already exists or a box at its
worker cap is refused, `class: hardware` is pinned to the machine that has the hardware, and the
project's local safety rules are appended to every brief before the worker starts. The task text is
written to a brief file, never interpolated into a command line.

`--pm-spawn-url` is plain `http://` (the engine's client has no TLS). The executor binds loopback on
its own machine, so a PM on another machine reaches it over an ssh tunnel and no port is exposed.
`pm.spawn_timeout_s` in the experts file (default 180) is the read timeout for one proposal.
## Limits

- One expert at a time: Lemonade keeps two LLMs loaded (the PM and one expert), so a second
  expert in the same request means Lemonade swaps models, which costs a load each time. The
  prompt tells the PM to delegate once with a complete brief.
- Round cap: `pm.max_rounds` (default 4); the last round has no tools.
- No persistence: the PM has nothing but the conversation the client sends; delegations are not
  remembered across requests. The log (one line per delegation) is the only record.
- The final answer is streamed once the PM has composed it: the SSE chunks arrive together at the
  end, not token by token.
- `--lemonade-url` is plain `http://` (the engine's HTTP client has no TLS). When Lemonade requires
  an API key (`LEMONADE_API_KEY`), delegation requests carry none and fail with HTTP 401: the
  engine has no API key of its own (Lemonade leads on auth), so run the PM against a Lemonade
  without one, or on its loopback address where none is required.
- No persistence between requests: the PM has nothing but the conversation the client sends, and the
  delegation log (one line per delegation) is the only record. A **plan run** is the exception, because
  it is a run: its JSONL (`--pm-plan-log`) is what a resumed run reads.
- The routing is the model's decision; an expert's `use_when` text is the lever.

## Tests

`ctest -R pm_route` ([tests/pm_route.sh](../tests/pm_route.sh), no GPU): a mock llama-server plays
the PM (a `delegate(code)` call on the first round, the final answer on the second, in both the
parsed and ZAYA's text form) and a mock Lemonade records the expert id it is asked for. It checks
the delegation hits the default code expert's id with its `max_tokens`, the expert's answer
reaches the client under the served name, a general question is answered without a delegation,
streaming, a Lemonade that is down (the PM still answers, HTTP 200, the reply says so), an expert
that errors, the round cap, `/v1/completions` untouched, and the refusals. With a mock executor
(tests/fake_spawn_exec.py) it checks that `spawn_worker` posts the proposal and records it in
`pm.spawns`, that a refusal and an unreachable executor are relayed with the PM still answering, and
that the tool is not offered without `--pm-spawn-url`.

`ctest -R pm_plan_route` ([tests/pm_plan_route.sh](../tests/pm_plan_route.sh), no GPU): the plan
executor, same mocks plus a scratch workdir. A good plan runs five subtasks in order and all five
acceptance checks pass; each model-backed subtask went to the roster's model for its class at
`budget.tokens`, and s2's brief carried s1's deliverable's text; `pm.run` reports the statuses, the
tokens, the milliseconds and the deliverables, and the run log has a header, one start and one end per
subtask. Re-posting the same `plan_run` calls no expert and sends no worker proposal again (every
subtask is `skipped`, `resumed: true`). A failing acceptance stops the run with its diagnostic and the
next subtask is `not_run`. An invalid plan is refused with the validator's own message and writes no
log. A `tool` command that is not allowlisted, and a command carrying a shell metacharacter, are refused
by name. A `spawn_worker` subtask with no executor is refused in under ten seconds, and with one it is
passed on the executor's verdict with `acceptance.checked` false.

