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
# Publishing gate: GGUF and Loom-optimised before anything goes out

Owner rule (2026-12-01): **all models are GGUF and Loom-optimised before publishing.** This page is
the gate, not the argument for it: five boxes, each one an artefact a reviewer can open, and two
honest ways to record that a box does not apply. A release with a box neither met nor recorded is
not published.

## The five boxes

### 1. GGUF, with a recipe

- [ ] The repo carries the `.gguf` bytes, **or** a Loom card whose `model.json.lock` pins a GGUF by
      repo + revision + sha256 (a card does not quantise; it must name the exact bytes it reads).
- [ ] The README records the recipe: the quantizer command (`llama-quantize --tensor-type-file …`
      or `convert_hf_to_gguf`), any tensor overrides, and the **source sha256** of the file that was
      quantised — or, for a bundle/re-card, the pinned repo + revision + sha256 above.

Evidence: the file in `siblings`, the command line in the README, the 64-hex source sha256 (or the
`model.json.lock` entry). A bundle that only says "from unsloth" has not recorded what it shipped.

### 2. A Loom package, or `no-loom-yet`

- [ ] A **public** Loom card in the model's family: a repo carrying `model.json` **and**
      `model.json.lock` (generated through loom-skills, `loom-card/3`), whose checkpoint is the same
      model — byte-exact or same-model-other-quant — and whose gate row was measured on the device. A
      README that says the word "Loom" is not a card. A private card is visible only to an
      authenticated reader (the org listing is per-token), so it counts for no reader — the checker
      skips `private: true` cards and notes it, and the verdict is the same for every reader.
- [ ] Or the `no-loom-yet` hatch below, recorded with a reason and a tracking issue.

Evidence: the card repo id, its revision, and the `model.json.lock` checkpoint sha256; or the
`no-loom-yet:` line naming the unported architecture and the issue that tracks the port. The neighbour is
matched on the **family name** (`qwen3.8`, `inkling`), not on a marketing word: `Qwen3.8-Flash-Next` is
not served by `GLM-4.7-Flash-GGUF-loom` just because the two share the word `flash`, and a bare size
(`27b`) is not a family either.

### 3. Measured rows, quality and speed, on the published bytes

- [ ] **Quality**: KLD and/or same-top-1 against a **named** reference, with the instrument
      (`llama-perplexity --kl-divergence`, build/commit) and the ISA family / device (CPU-only,
      gfx1151, …) stated.
- [ ] **Speed**: decode at short / 2k / 32k, prefill 1k→32k, 4-stream, and the MTP state (on/off,
      draft depth) **per row**, with the instrument (`llama-bench`, `llama-server`, `loom-serve`) and
      the device stated.
- [ ] The rows are the uploaded file's **own** measurement, not a row carried over from the
      experiment that chose the recipe. Say which it is.

Evidence: the table in the README (loom-skills#1724: `loom-card/3` has no `quality` block yet, so the
README table **is** the evidence), plus the reference dump's sha256 where one exists. The checker wants a
row that carries a **number** — `| Mean KLD | 0.020 |`, not `| Mean KLD | unmeasured |` — with the
reference named by path (`ref-mini-f32factors-512x16.kld`) or sha256, the instrument, and the
device/ISA. A row whose value says `unmeasured`, `unrecorded` or `n/a` is an **admission**, not
evidence: it is reported as such and cannot satisfy the box. A card that says it has no number fails
the box; that is the point.

### 4. Licence obligations actually met

- [ ] The licence declared in `cardData` is the licence of the **source** at the end of the
      `base_model` chain — not of the immediate GGUF mirror.
- [ ] The licence file is in the repo when the source requires one:
      **Apache-2.0 §4(a)** → a copy of the License (`LICENSE`); **Qwen Community License 1.0** → the
      agreement text, the licence named on the card, and the commercial clause recorded as moot for
      our non-profit open-source use (recorded, not omitted).
- [ ] Where the source ships a NOTICE, a NOTICE travels with the derivative.
- [ ] Where the upstream ships **no licence text at all** (no licence file, or an empty one), the repo stays
      published under the owner's waiver (2026-12-15, engine#3723, "declare license and publish"): the card
      declares the licence the upstream card states, says in a `## License` section that upstream ships no
      text, and carries one line
      `licence-file-waived: <owner>/<repo>@<40-hex revision> -- <one sentence>`. We never invent a text.
      The checker reports the box `waived` (never `ok`) only when the declared licence matches the chain, the
      named repo is in the base chain or is the mirror source, and that repo at that revision ships no
      non-empty licence file; a hatch over an upstream that does ship a text fails (copy the text instead).

Evidence: the base repo id and its `license` / `license_name` tag; the licence filename in `siblings`;
the one line on the card that names the licence and its obligations.

### 5. The published artifact is the measured sweet spot

- [ ] The candidate is listed **against its neighbours on both sides**: at least one higher-quality
      rung and one faster/smaller rung, scored on the **same reference** with the **same instrument
      and flags**.
- [ ] The **selection rule is named**, with the arithmetic that picks it ("best KLD per GiB at held
      decode", "highest decode at KLD ≤ X"). A ladder whose pick sits at one end has no neighbour on
      that side and does not pass.
- [ ] The pick is a file this repo publishes. For a Loom card that is the GGUF its `model.json.lock`
      pins with repo + revision + sha256 (the same pin box 3 accepts), not a file the repo hosts.
- [ ] If the pick is deliberately **not** the middle — quality-first or speed-first — the card says
      so in one line, and does not imply it is the optimum.
- [ ] The pick row itself measures **at or above the 95 % same-top-1 bar** in the ladder's top-1
      column. A card that bolds a rung under the bar as its pick is held: `sweet-spot-pick-under-bar`
      with `held`, naming the pick's number. The bar is not read only from the card's single summary
      row (box 5) — the rung the card advertises as its pick is what a reader downloads. This applies
      when the card names a quality selection rule, so a qualifying sentence does not override it (the
      Mamba-370M card that raised the finding says "Below our quality bar" while bolding a 77.6 % pick);
      a card with no named rule takes the declared speed-first / quality-first qualifier branch, and a
      recorded `gate-waived: sweet_spot` decision waives box 6.

Evidence: the ladder table (rows = arms, one column = the cost, one = the quality), the pick row, and
the sentence naming the rule. A comparison against arms of a different family (e.g. NVFP4 arms when
the candidate is a k-quant, with Q4_K_XL / Q5_K_M / Q6_K unmeasured) is **not** a ladder on the same
reference and is refused as `sweet-spot-unmeasured`. A ladder whose bold pick states a same-top-1 below
the bar is refused as `sweet-spot-pick-under-bar` (`held`); a ladder with no top-1 column is judged as
before.

## The escape hatches

The first two are recorded on the card **and** in the repo's tracking issue; a box with neither a pass nor one
of these is a missing box. The checker reads them off the card, so they are written as a line — a
sentence that mentions the hatch in passing is not a declaration, and `declined to measure` is not one
either. `mirror` is the provenance hatch: it is recorded on the card only, and it is a declaration about
provenance, not a pass.

```
gate:
  loom: no-loom-yet: qwen4exp — the checkpoint registers a block type the Loom programs do not
        implement yet; port tracked by #3491
```

```
> classified `declined`: an input container for the NVFP4/MXFP8 card, not a standalone release.
```

```
mirror: TheBloke/phi-2-GGUF@5a454d977c64a5f6a4d1c3f4e0b2a8916f4b7d02 — re-hosted TheBloke's
        Q4_K_M bytes unchanged; we did not quantise, convert or re-card them.
```

| hatch | when | what must be recorded |
|---|---|---|
| `no-loom-yet` | no Loom path exists for this architecture today (unported arch, no card programs, an upstream that does not register) | the architecture string, why no path exists, and the **issue number** that tracks the port (checked to exist on the engine repository when GitHub is reachable; 404 fails, an unreachable GitHub cannot tell). The line moves to a pass the day the card exists, and the checker reports the box `waived` until then — never `ok`, so nobody reads it as a card existing. A line with an architecture but no issue or no reason **fails** and names what is missing. |
| `declined` | we decided not to publish this as a model release (an experiment, a data sub-artifact that only feeds a card, a superseded quant) | one sentence of why, and what supersedes it if anything. Nothing is retro-published under this hatch; it records a decision, it does not make one. A repo that declares it is reported `DECLINED`, counted apart from pass and fail, and exits 0 — its boxes stay in the JSON for the audit. A bare "declined" with no reason is not a declaration. |
| `mirror` | we host bytes we did not make: an upstream GGUF re-uploaded unchanged, with no local quantisation, conversion or Loom card | `mirror: <upstream-owner>/<repo>@<full 40-hex revision>` followed by a dash and **what we did not do**. The upstream repo, the full revision and the reason are all required; `mirror: yes`, a short revision, or a missing reason is malformed and fails. A repo whose bytes differ from upstream, or that carries our own quantisation recipe, is not a mirror: the first stays red, the second is reported `mirrored` **with a warning that a recipe contradicts the claim**. A proper declaration is reported `mirrored` in its own column and the summary tally, is **never** counted as `ok`, and exits 0. |
| `gate-waived` | a recorded decision waives named boxes (orchestrator decisions under the owner's 2026-12-15 delegation, engine#3723): a pick held under the bar with its ladder measured, a reference that cannot exist, a licence the gate cannot tell | `gate-waived: <box>[, <box>] -- <one-sentence reason> -- #<issue>`. Only `licence`, `gguf`, `measured` and `sweet_spot` can be named; `loom` has its own hatch, and `format` / `base_model` cannot be waived. The issue must exist (404 waives nothing). The box reads `waived` with the verdict it replaced (`waived_from`), never `ok`; a licence waiver settles only a cannot-tell, never a positive mismatch. A box that already passes is left `pass`. A repo whose boxes are all satisfied and at least one of them by this line reports status **`waived`** (counted apart from `pass`; exit 0). |

`sweet-spot-unmeasured` is **not** an escape hatch: box 5 has no self-service waiver, only a measurement or a
declared quality-first / speed-first choice. The one exception is a recorded decision (`gate-waived`, above),
which names the box, the reason and the issue the decision was taken in.

An honest `unmeasured` row is not a missing instrument: `| prefill | unmeasured | not measured for these
files |` says why there is no number, so the checker does not demand `speed_instrument`/`device` for that
row. If every part the card does not measure is declared that way, the measured box reports `unmeasured`
— still red, because the repo did not measure — and names the declaration, not a missing instrument. A
card with no measurement at all stays red.

## How it is checked

    python3 tools/hf_release_check.py 1bit-MONSTER/<repo> [more repos …] [--json] [--verbose]
    python3 tools/hf_release_check.py --self-test      # offline; the self-test is a pre-PR row

Read-only: GET requests only, the token from `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` (or `hf auth
login`), never printed. Exit `0` every repo passes or declares `declined`/`mirrored`, `1` a repo fails (box named),
`2` cannot tell (no token, no network, a listing that did not load). A `declined` or `mirrored` repo is counted apart
from pass and fail in the summary and printed as `DECLINED`/`MIRRORED`, never as a failure. It reads what the card
**shows**; it cannot re-run the instrument, so a pass means the evidence is present and self-consistent,
not that the numbers were reproduced.

## What a release records

Paste this block into the model card, filled in; the tool checks for exactly these artefacts:

```
gate:
  gguf:        <file.gguf>, recipe <command>, source sha256 <64-hex>
  loom:        <card repo> @ <revision>          # or no-loom-yet: <arch> — <issue #>
  quality:     KLD <x> / top-1 <y> vs <reference>, <instrument> on <isa/device>
  speed:       decode <short>/<2k>/<32k>, prefill <1k→32k>, 4-stream <x>, mtp <state>
  licence:     <name>, <file in repo>, obligations <note>   # or declined: <reason>
  sweet spot:  <pick> vs <higher-quality rung> / <faster rung>, rule <criterion + arithmetic>
  mirror:      <upstream-owner>/<repo>@<40-hex revision> — what we did NOT do   # only for a pure re-host
```
