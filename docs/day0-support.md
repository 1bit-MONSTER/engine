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
# Day-0 model support

When a significant model is published, the engine runs it the same day, correctly and fast, on our own
kernels, with a measured sweet-spot quant, registered in 1bit and our Lemonade fork, shipped in the next RC.
We do not wait for another project's release schedule.

T0 is the first public weights on Hugging Face. Each stage has an owner and a clock:

| Stage | What it means | Target | Owner |
| --- | --- | --- | --- |
| S1 | detect + triage: architecture known / alias / new | T0 + 1 h | `pi-census` (`tools/day0_watch.py`, `.github/workflows/day0-watch.yml`) |
| S2 | runs correctly in `1bit serve` on the HRX llama.cpp path (known-answer probe + same-top-1 vs BF16) | T0 + 6 h | architecture lane |
| S3 | Loom route on our kernels (`loom-port-llm`), gated against llama.cpp | T0 + 24 h | Loom lane |
| S4 | sweet-spot quant (ladder vs BF16, >= 95 % same-top-1) + drafter (MTP / DFlash2) | T0 + 48 h | quant lane |
| S5 | registry + Lemonade-fork catalogue + card, in the next RC | T0 + 72 h | release lane |

## S1: the hourly watch

`tools/day0_watch.py` runs every hour over the orgs that ship models people want (plus the quant shops whose
GGUF is what we actually load) and answers one question per new repo: **which lane does this belong to**.

| Verdict | Meaning | Next step |
| --- | --- | --- |
| `runs-as-is` | the class (or the nested `text_config` class of a VLM/MoE wrapper) is mapped in `registry/architectures.json` against a backend we ship | S2 is a load + probe, not a port |
| `alias` | the class is unmapped, but an architecture of the **same family and version** is (Qwen4MoeForConditionalGeneration -> `qwen4exp`) | one converter entry in `conversion/`, a one-file PR with a test |
| `new-arch` | no architecture of that family is in the registry | a real port, not an alias |
| `draft` | the class names a speculative-decoding drafter (`*DraftModel`, `DSpark*`, `*Speculator`) that is not mapped | its own converter/`model_arch` (dflash, or llama for Eagle3), not a family alias |
| `quant` | a re-upload of someone else's bytes (`base_model:quantized:`, a `gguf` tag, a `-GGUF`/`-loom` name) | quiet: the base repo is the T0 event |
| `no-config` | `config.json` carries no architecture yet | quiet: the next hourly run re-checks |
| `not-generative` | a reranker/embedder/VLA pipeline from a watched org | not a day-0 port |

The tables are read, never written: `registry/architectures.json` (generated from the pinned fork, so it is
both the converter and the runtime table — no per-run fetch of llama.cpp), its `gguf_architectures.hrx` list
(what the HRX backend serves), `registry/checked.json` (an arch that ran `serve_e2e` here, i.e. proven rather
than mapped), and the `loom-fun` org (a card for the family, i.e. a Loom route exists).

A finetune is **not** a quant: a plain `base_model:` tag means a real release whose architecture is its
base's, so it is triaged and asks for an issue. Only re-uploaded bytes are quiet — otherwise every GGUF of
every T0 model would be a second issue.

A watched weight publisher may add GGUF downloads to the original model repository. The watch
keeps the source verdict when the listing carries both `transformers` and `safetensors` plus a
`base_model:merge:` or `base_model:finetune:` tag. Explicit quantization tags, derivative names
and GGUF listings from quant shops stay quiet. This covers the mixed releases in #5025 and #4959.

Each hourly run that has something to say writes one issue per **release** (`day0: <repo>`), not per
checkpoint: a family published at four sizes is one day-0 event with four downloads. The issue carries the
verdict, the table row that decided it, the Loom/checked state, and the clock above. Re-filing is deduped by
an HTML marker per (repo, verdict, target), so the same model never comments twice and a changed verdict
still lands. The plan is made against **every** day-0 issue in any state: a closed issue for the same release
means the hand-off is done, so the next hourly window that still lists the release skips it instead of filing
it again (engine#4561 re-filed `unsloth/DeepSeek-V4.1-Flash-1214` after #4502 was closed).

```bash
tools/day0_watch.py                    # last 24 h, human rows
tools/day0_watch.py --json             # machine rows (the workflow's input)
tools/day0_watch.py --since-days 7     # what an hourly window would have caught this week
tools/day0_watch.py --issue-bodies DIR # one body per release + index.json (the bodies also travel in it)
tools/day0_watch.py --filing-plan ISSUES.json --index INDEX.json   # the plan: create / comment / skip per release
tools/day0_watch.py --self-test        # offline replay of tests/fixtures/day0/replay-7d.json
tools/day0_watch.py --capture-fixture tests/fixtures/day0/replay-7d.json   # re-record the replay (network)
```

Exit codes are the census-watch contract, because the workflow branches on them: **0** nothing significant,
**1** at least one model needs triage, **2** the watch did not run (a listing failed). A network hiccup is
never "no new models". The workflow gates on `rc`: `1` keeps the run green (a finding is not a failure) and
files the issues, `2` turns the run red and files nothing but the failure.

The filing job runs on a different runner than the watch, so `index.json` carries each body base64'd rather
than a path into `/tmp`: a path there names a file the filing job cannot open. A `workflow_dispatch` is a
**dry run** by default (`dry_run: true`) — the run lists what a live run would file and opens nothing, which
is how the first run by hand is read before the hourly schedule is allowed to file.

## What this does not do

S2-S5 are the other lanes' work: this tool stops at "which lane, and why". It does not download weights, run a
probe, port, quantise, or write a card, and it never opens a PR — an `alias` verdict is the input to that
one-file converter PR, not the PR itself.
