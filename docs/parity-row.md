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
- **quality**: `same-top-1(ours vs reference) >= min_top1` (default 95 %) **and** not below theirs.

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

## Dry run on CPU

`--no-ticket --no-keepalive` with fake engines exercises every branch without a device or a ticket;
`tests/parity_row_test.sh` does exactly that (PASS faster, PASS equal, FAIL slower, FAIL below the
95 % same-top-1 bar, the alternating order in the call log, the TSV/markdown rows, box-hold taken
once and never with `--no-ticket`, no leftover process, the shipped `docs/parity-rows/example.json`
running and PASSing, an arm that cannot start giving INCOMPLETE with a row and no traceback, a round
whose arm fails to start giving INCOMPLETE (never PASS), and theirs 95/100/105 against ours 90 giving
FAIL on decode with a 5-point band).
