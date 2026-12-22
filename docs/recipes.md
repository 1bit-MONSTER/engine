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

# Recipes: tuned backend settings, as data

A setting that makes one model faster on one route can make another slower. For example, on the
removed lean ROCm route 1024-token micro-batches sped up one MoE model's prompts by 3-8% and slowed
the dense Qwen3.8-27B's by 4%. `1bit serve` keeps such settings in
`config/recipes.json`, not in code. Each recipe says what it matches, what it adds, why, and the
measurement behind it:

```json
{
  "id": "example",
  "match": {"device": ["hrx"], "drafter": ["dflash"]},
  "args": ["--spec-draft-p-min", "0.4"],
  "why": "what the setting does for this match",
  "measured": "the model, file, settings and numbers, measured with tools/bench.py",
  "source": "the PR that added it"
}
```

## How serve applies them

For each llama-server backend (`hrx`, `cpu`) serving a `.gguf`, serve checks every
recipe against the launch:

| `match` key | Matches when |
|---|---|
| `device` | the backend's device is in the list |
| `architecture` | the file's `general.architecture` is in the list |
| `moe` | the file has (`true`) or lacks (`false`) an `<architecture>.expert_count` above 0 |
| `drafter` | the drafter is in the list: `none`, `mtp` (explicit `--mtp`, or own head with `ONEBIT_DEFAULT_DRAFT=1`) or `dflash` (`--dflash`) |
| `file_type` | the file's `general.file_type` is in the list of integers (quantisation: 143 = `PTQ1_0`, 142 = `PQ2_0`, 40 = `NVFP4`, 39 = `MXFP4`, 2 = mostly `Q4_0`) |
| `gguf_keys` | every listed GGUF metadata key is present in the `-m` file (for example `prism.hadamard.version`, which PrismML's Hadamard-folded files carry and Qwen3.8 files do not) |

`file_type` exists because a quantisation is a **value**, and `gguf_keys` can only see that a key is
there. Where `gguf_keys` is the right test (a format's metadata says what it is), use it; where the
recipe turns on what the weights ARE, `file_type` is the statement. Serve reads `general.file_type`
from the model's header only when a recipe names one.

A key that is left out matches anything. A matching recipe adds each flag in `args`, with the
values after it, unless the backend's command line already has that flag. For `-ub` and `-b` it also
skips the long form (`--ubatch-size`, `--batch-size`) and the environment variable llama-server reads
for it (`LLAMA_ARG_UBATCH`, `LLAMA_ARG_BATCH`), because llama-server applies its environment first and
its command line after: a recipe's `-ub` would otherwise replace the micro-batch a user set in the
environment. Flags are compared the way llama-server's parser reads them, with `_` read as `-` in a
`--` option, so `--ubatch_size` counts as `--ubatch-size`. So whatever serve
sets itself, including from the command line (`--mtp-p-min`, `--mmproj`'s micro-batch), wins.
It adds each variable in `env` unless it is already set. Serve prints what it added:

```
1bit serve: recipe example: --spec-draft-p-min 0.4
```

- `--recipes FILE` replaces the built-in set with the recipes in FILE.
- `--no-recipes` turns recipes off.
- A malformed file (an unknown key, a recipe without `measured`) stops serve and names the problem.

`tests/recipes_route.sh` (ctest `recipes_route`) checks all of this without a GPU, and
`tests/recipes_test.cpp` (ctest `recipes_match`) checks the decisions of the shipped set itself against the
compiled default, so the match each recipe makes is asserted and not only the mechanism.

## The built-in recipes

Five. Three are on `hrx` for the `qwen35` architecture, from the 2026-10-24/25 HRX drafter measurements
(the Bonsai one is narrowed to PrismML's ternary **quantisation types**, `general.file_type`, below). Two
are on `hrx` for `qwen4exp` (Qwen3.8-Flash-Next): an environment setting, the only recipe that is not a
llama-server flag, and the prefill micro-batch:

| id | matches | adds | measured |
|---|---|---|---|
| `qwen35-dflash-p-min-0` | `hrx`, `qwen35`, drafter `dflash` | `--spec-draft-p-min 0` | with `--dflash`: 56.6 / 30.8 / 20.6 tok/s code / prose / short with the Q8_0 drafter; a non-zero threshold cut prose to 22.5-23.3 |
| `bonsai-ternary-mtp-n2` | `hrx`, `qwen35`, drafter `mtp`, `file_type` 128 / 129 / 141 / 142 / 143 (PrismML's ternary types) | `--spec-draft-n-max 2` | with `--mtp MTP/mtp-Qwen3.8-27B-Q4_0.gguf`: 40.4 / 38.3 / 30.4 / 34.7 tok/s (code / prose / short / translation) against 41.7 / 36.8 / 27.2 / 33.2 at 3 drafts: the ternary files accept 0.76 of 2-token drafts, so short answers and translation win at 2 and only code wants 3-4. Narrowed by `file_type`, not by `prism.hadamard.version`: `tools/hadamard_fold.py` stamps that key on any rotated file, so key matching also caught the rotated NVFP4 arms and cost them 10-15% of decode (n2 9.25 / 10.78 / 10.84 against n3 10.67 / 12.12 / 12.03 tok/s on the 27B rotated arm with own-MTP drafting on, HRX0, 461-token prompt, 128 greedy tokens). The file type also covers Ternary-Bonsai-1.7B, which ships without the `prism.hadamard` keys |
| `qwen35-mtp-max-3` | `hrx`, `qwen35`, drafter `mtp` | `--spec-draft-n-max 3` (what serve's `--mtp-max 3` passes) | with own-MTP drafting enabled (`ONEBIT_DEFAULT_DRAFT=1` or explicit `--mtp`): 32.6 / 26.9 / 28.0 tok/s (12.1 / 12.1 / 12.5 without); acceptance falls to 0.17-0.60 past 7 drafts, so do not raise it |
| `hrx-graph-program-cache-128` | `hrx`, `qwen4exp` | `GGML_HRX_GRAPH_PROGRAM_CACHE=128` | Flash-Next's decode graph needs 66 programs against a default limit of 64 (933 and 779 trims in two 40-minute 18.8k runs), and one program that is not resident costs 41 ms (44-1584 nodes, warm, flat in graph size): ~4 ms/step at the observed ~1 trim per 10 steps, ~41 ms/step if it were 1 per step. The tok/s row itself is not measured - the 76.33 GiB file needs the whole box |
| `qwen4exp-hrx-ub2048` | `hrx`, `qwen4exp` | `-ub 2048` | product path pp4096 205.05 vs 101.05 tok/s at `-ub 512` (2.03x; UD-IQ4_XS, ctx 16384, one library), pp512 183.76 vs 133.38; `llama-bench` on UD-IQ3_XXS pp4096 548.94 vs 343.71 (1.60x), pp512 tied (703 vs 710). The routed expert GEMMs are 34 % of prefill device time and see about 10 rows per expert at 512 (10 of 512 experts per token). Scoped to `qwen4exp`: Qwen3-Coder-30B-A3B loses 12 % at pp512 with 2048, and dense models are fastest at 512 |

llama.cpp caps the micro-batch at the batch (`n_ubatch = min(n_batch, n_ubatch)`), so
`qwen4exp-hrx-ub2048` takes effect only at a batch of 2048 or more. That is llama-server's default,
and serve sets no `-b` for a chat model; a `LLAMA_ARG_BATCH` below 2048 in the environment lowers it
without a message.

A recipe's `-ub 2048` can make a large-context launch too big for the host score buffers (see
"Pre-flight reprice of the final launch" in `docs/serve.md`): serve drops it back to 512 for that
launch, with one `1bit serve: memory: preflight: ...` line, and `ONEBIT_NO_PREFLIGHT_REPRICE=1` keeps
the recipe's value.

Both carry their full `measured` line in `config/recipes.json`. Older recipes were measured on build
RFC #213 stage 3 removed: `rotated-moe-ub1024` and `rocm-dflash-p-min-0.4` (the lean ROCm build). New
ones come with HRX measurements.

Recipes apply in file order. The first recipe to add a flag wins, so a narrower recipe goes before
a broader one for the same flag.

Settings that follow from the files themselves stay in serve's code. Examples: the 2-bit decode
copy a ternary Q4_0 file gets on HRX0, and the DFlash draft length, which is the drafter's
`dflash.block_size` minus one.

## Adding or changing a recipe

Measure first, with [`tools/bench.py`](bench.md): the configuration with the setting against
the one without it, in the same run. Put the numbers in `measured` and the PR in `source`. A
recipe without a measurement does not load.
