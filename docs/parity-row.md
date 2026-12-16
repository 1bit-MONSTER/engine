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

# Parity rows: THEIR engine vs OURS on the same file

Owner principle, 2026-12-15 ~10:50 AST: *"A lot of these engines are model specific so if we can use
their model cards and not need them and also meet parity in performance and quality."* For every
model-specific card (ds4, strata, gufo, halogen, thenoise, flm, ...) the catalogue keeps the model
rows and re-points them to our engine; **their** engine is dropped from the default install once,
per row, ours reaches parity measured on this box against theirs on the same file.

`scripts/parity-row.sh <row.json>` is the one command that produces that row.

```sh
# the dry run (fake engines, no device, no ticket) — the shipped example descriptor
scripts/parity-row.sh docs/parity-rows/example.json --no-ticket --no-keepalive

# a real row
scripts/parity-row.sh my-row.json --md rows.md --tsv rows.tsv --json row.json
```

`docs/parity-rows/example.json` is a runnable CPU example: its arms are `tests/fake_parity_engine.py`
(no model, no device), so the command above prints a PASS row on any machine (it writes its
working files under `./parity-example-dry-run/`, gitignored, unless `--out` says otherwise). A real row replaces
`file`, `ours`, `theirs` and `reference` with the box's model and the two engines' start commands.

## What the row measures

- **one box-hold ticket** for the whole row (`box-hold both`, CI class, `PARITY_ROW_BOX_WAIT` 5400 s,
  ticket 3600 s — `PARITY_ROW_TICKET_DEV` / `PARITY_ROW_TICKET_S` override), with **`hrx-keepalive`**
  beside it (engine#4452: the 120 s publication stall hits any HRX program, not only a server; #4528).
- **3 alternating warm rounds**: theirs,ours / ours,theirs / theirs,ours. Each arm is started fresh
  per round, given a warm-up request and then one timed request, and stopped (its own session /
  process group, killed on the way out; the run's tag is checked afterwards and a leftover reported
  and killed).
- **prefill + decode tok/s**, median over the rounds with each arm's measured spread printed as
  `±(max-min)/2` and the **pass band** (half of the larger arm's spread — the same `±`) in its own
  column, from the engine's `timings` (`prompt_per_second`, `predicted_per_second`), with a
  streamed-timing fallback for an engine that reports no timings.
- **same-top-1 + KLD vs the named reference** with `tools/logprob_agree.py`: the reference, theirs and
  ours are each run alone and combined from their JSON reports, so three big models are never up at
  once; `same_top_token_pct` and `mean_kld` (KL(arm || reference)) are reported for both arms.
- **peak GTT and RAM** while each arm runs: `mem_info_gtt_used` from the DRM card that reports VRAM
  (sysfs, no device open) and `MemTotal - MemAvailable` from `/proc/meminfo`.
- **one markdown row and one TSV row** (`--md` / `--tsv` append with a header on a new file),
  and the full result JSON with `--json`.

## The verdict

**PASS** only when both hold:

- **speed**: ours >= theirs **within the measured spread** — `ours_decode >= theirs_decode - band`
  and `ours_prefill >= theirs_prefill - band`, where `band` is **half** the larger spread
  (`max-min / 2`) of the two arms in that metric — exactly the `±` the row prints beside a median
  and the `pass band` column (a full `max-min` band passed a 10 % slower engine: theirs 95/100/105,
  ours 90, passed at band 10; at band 5 it fails) — so a finding inside the noise is not a
  regression and a gap bigger than the noise is;
- **quality**: `same-top-1(ours vs reference) >= min_top1` (default 95 %) **and** not below theirs; both
  arms' same-top-1 must be measured (an arm with no log-probs — or a `report` that cannot be loaded — is
  INCOMPLETE, never PASS).

Anything else is FAIL with the reason named on the row. A half that could not be measured — quality
with no log-probs on a route or a missing logprob_agree report, an arm that failed to start or
answer (no traceback: the row still prints, marked INCOMPLETE), or **fewer than `rounds` measured
samples for either arm** (one surviving round with spread 0 must not carry a row) — is **INCOMPLETE
(exit 2)**, never PASS. `wait_ready` reports a process that exited during load at once (its rc and
log tail) rather than holding `--load-timeout`.
Exit 0 PASS, 1 FAIL, 2 INCOMPLETE / usage.

## The row descriptor

```json
{
  "id": "llamacpp-hrx-b148-qwen2.5-omni",
  "file": "/data/models/Qwen2.5-Omni-3B-Q4_K_M.gguf",
  "ours":      {"name": "1bit (hrx)", "bin": "build/bin",
                "start": ["{bin}/1bit", "serve", "-m", "{file}", "--device", "hrx", "--port", "{port}"]},
  "theirs":    {"name": "llamacpp-hrx b148", "bin": "/opt/1bit-llama",
                "start": ["{bin}/llama-server", "-m", "{file}", "--device", "HRX0", "--port", "{port}"]},
  "reference": {"name": "CPU (llama.cpp fork at the pin)", "bin": "/opt/1bit-llama",
                "start": ["{bin}/llama-server", "-m", "{file}", "--device", "cpu", "--port", "{port}"]},
  "rounds": 3,
  "decode_tokens": 128,
  "min_top1": 95.0,
  "quality": {"max_tokens": 16, "repeat": 1}
}
```

Placeholders in `start`: `{bin}` (the arm's own `bin`, else the row's top-level `bin`), `{file}`,
`{port}`, `{dir}` (the output directory), `{tag}`, `{root}` (the engine checkout; the example uses it for
`tests/fake_parity_engine.py`). A `reference` may instead be an already-served
`{"name": "...", "url": "http://127.0.0.1:18110"}`. `prompt` overrides the fixed speed prompt;
`quality` overrides `max_tokens`/`repeat` of the accuracy arms.

An arm may carry two optional engine-quirk fields:

- `"ready_regex": "<regex>"` — an engine that has no `/v1/models` answer to poll (DwarfStar `ds4-server` prints
  `ds4-server: listening on http://127.0.0.1:{port}` on stdout): once that line appears **in this start's** log
  and the port accepts a TCP connection, the arm is ready. `/v1/models` is still polled as the usual path.
- `"chat_extra": { ... }` — extra JSON merged into the chat request body of the speed prompts **instead of** the
  default `chat_template_kwargs: {"enable_thinking": false}` (DwarfStar needs top-level `{"think": false}` and
  refuses `chat_template_kwargs`). The quality half is unaffected; an arm with no HTTP log-probs uses `report`
  together with it.

```json
"theirs": {"name": "DwarfStar ds4-server", "bin": "/path/ds4-src",
           "ready_regex": "listening on http://", "chat_extra": {"think": false},
           "report": "/path/ds4-route-report.json",
           "start": ["{bin}/ds4-server", "--rocm", "-m", "{file}", "--host", "127.0.0.1", "--port", "{port}", "-c", "4096"]}
```

An arm may instead carry `"report": "<path>"` when that engine has no log-probs over HTTP but can dump them from
a CLI (the first user's DwarfStar `ds4-server` answers chat only and `ds4 --dump-logprobs` writes the steps): the
quality half copies the pre-made `logprob_agree` route report to the output directory and **does not start the
arm** for quality, while its speed rounds still start it from `start`/`url` as usual (see "An arm with no
log-probs over HTTP" below).

## An arm with no log-probs over HTTP

A `report` on an arm is a `tools/logprob_agree.py --route LABEL=URL --json` report (or one built to that
shape) for that arm's label:

```json
{"model": "<id>", "max_tokens": 16, "top_logprobs": 5, "thinking": "off", "with_reasoning": false,
 "routes_body": {"theirs": "full"},
 "routes": {"theirs": [
   {"prompt": "What is the capital of France? Answer in one word.",
    "runs": [{"text": "Paris", "tokens": [
      {"id": 123, "token": "Paris", "lp": -0.05,
       "top": [{"id": 123, "token": "Paris", "lp": -0.05}, {"id": 456, "token": "The", "lp": -3.2}]}]}]},
   "… one entry per prompt, in logprob_agree's own PROMPTS order …"]}}
```

- The report must answer **`logprob_agree`'s PROMPTS** (the eight prompts in its `PROMPTS` list, in order) with
  `max_tokens`, `top_logprobs` (5), `thinking` (`off`) and `with_reasoning` (`false`) equal to the row's
  `quality`/defaults. `logprob_agree --load-route` refuses a report made with other prompts or settings
  (engine#3482); `quality_combine` then reports cannot-tell and the row is **INCOMPLETE**, never PASS.
- `tokens` uses `lp` and `top[].lp` (log-probs), `id` for `--match-by id`; `text` is the reply text.
- A `"report"` path may use `{root}`, `{dir}`, `{file}`, `{tag}`. A report that is missing, unreadable, or lacks
  the arm's label fails that half → **INCOMPLETE** (exit 2) with the reason.
- Both arms' same-top-1 must be measured (ours >= `min_top1` and >= theirs): a missing or unmeasured `theirs`
  report is INCOMPLETE, not a pass.

## Dry run on CPU

`--no-ticket --no-keepalive` with fake engines exercises every branch without a device or a ticket;
`tests/parity_row_test.sh` does exactly that (PASS faster, PASS equal, FAIL slower, FAIL below the
95 % same-top-1 bar, the alternating order in the call log, the TSV/markdown rows, box-hold taken
once and never with `--no-ticket`, no leftover process, the shipped `docs/parity-rows/example.json`
running and PASSing, an arm that cannot start giving INCOMPLETE with a row and no traceback, a round
whose arm fails to start giving INCOMPLETE (never PASS), theirs 95/100/105 against ours 90 giving
FAIL on decode with a 5-point band, an arm with `chat_extra` PASSing against an engine that
requires `think:false` and the same arm without it INCOMPLETE, and an arm whose readiness is its
stdout line PASSing with `ready_regex` and INCOMPLETE without it).
