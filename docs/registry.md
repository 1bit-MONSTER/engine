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
# Model registry and HF census

Step 5 of the port ([PORTING.md](PORTING.md)): which Hugging Face models this engine can
run, kept current every day. Two numbers are reported, and they are never added together:

- **Mapped:** a backend's own code accepts the model's architecture.
- **Checked:** a model of that architecture loaded, answered and streamed through
  `1bit serve` on Strix Halo (`tests/serve_e2e.sh`).

What "mapped" is worth, where the closed set lives, and how it tracks upstream llama.cpp as upstream grows
it is [model-coverage.md](model-coverage.md): the loader is the bottleneck, and a guard fails when its
vocabulary drifts from upstream's in either direction.

## The registry

`registry/architectures.json` maps each HF architecture (a config's `architectures[0]`,
such as `Qwen3ForCausalLM`) to its GGUF architecture and the backends that accept it.
`tools/registry_build.py` generates it from the pinned sources. None of it is typed in by
hand. `gguf` is always a string (the converter class's class-level `model_arch`, read by
census and tooling); when a converter class's `model_arch` is config-dependent (a method sets
`self.model_arch = gguf.MODEL_ARCH.X`, picks it with a ternary, or via a local variable bound
in the method), the other named architectures it can emit are listed beside it in the optional
`gguf_also` array — e.g. `NemotronHForCausalLM` has
`"gguf": "nemotron_h"` and `"gguf_also": ["nemotron_h_moe"]` (`conversion/nemotron.py`
switches on `num_experts_per_tok`), and `LlamaForCausalLM` lists `eagle3` for a draft
checkpoint.

| Backend | Accepts the architecture when |
|---|---|
| HF -> GGUF | a `@ModelBase.register(...)` class in our HRX fork's llama.cpp converter names it |
| `hrx` | the GGUF architecture is in our HRX fork's `src/llama-arch.cpp`; the same llama-server runs it on the CPU (`--device cpu`), so `hrx` also means the CPU route |
| `npu` | an NPU engine model type: the Q4NX directory route (`qwen3`, and `qwen3_5` for the dense Qwen3.8-27B-NPU2 family) and the GGUF-on-NPU route's types. `tools/registry_build.py`'s `NPU_ARCHS` is where the list comes from; a family is claimed only once it has a measured run |

The `vulkan` column (the upstream llama.cpp release the engine built for Vulkan) left with that
build in RFC #213 stage 3. With it went the HF class names only the upstream
converter registers: 33 classes, 23 of them for architectures the HRX fork does not run (among
them `zamba`, `zamba2`, `blackmamba`; `qwen4exp` is back since pin `e57beb97`) and 10 aliases of architectures it does run
(DFlash drafters, `exaone-moe`, `nemotron_h_moe`), which a GGUF converted elsewhere still runs on.
The `zinc` column (ZINC's `parseArchitecture`; 63 HF architectures on 2026-10-03) left with ZINC in
the core strip (2026-10-04).

At the current pins (llama.cpp `83d469e21f5e`, 2026-12-01 -- the 2026-11-30 pin plus the `domynedge` backport):
356 HF architectures mapped, hrx 356, npu 9, and 174 GGUF
architectures in `gguf_architectures.hrx` (upstream's table has 185; the 18 it has that this pin does not, and the
7 this pin has that upstream dropped, are [model-coverage.md](model-coverage.md)). On 2026-10-04 (core strip):
290 HF architectures mapped, hrx 290, npu 7. The file
also lists `gguf_architectures.hrx`, every GGUF architecture the pinned fork's runtime builds (141
then): CMakeLists.txt compiles that list into `1bit serve`, which refuses any other architecture on
hrx and cpu with a pointer to Lemonade's llamacpp backend. Mapped means a backend's code accepts the architecture; the census below reports how many were checked. `registry/architectures.json` always holds the current counts and the pins they come from: every pin bump regenerates it (`scripts/registry-regen.sh`, run by the bump workflows), and CI's `registry_pins` test fails a pin that moved without it. Two rows, because there are two axes: `registry_pins`
compares the recorded pin and never reads the fork, so `registry_content` (`--check`) is the one that regenerates the
file from the pinned fork and fails a hand-edited CONTENT — the architecture list is compiled into `1bit serve`, and a
one-line edit to it passed every other row (engine#2698). It skips (rc 77) where `third_party/llama.cpp` is not
checked out, so a lane sees a skip with the checkout it needs rather than a pass it did not earn.

**Reviewed gaps.** Some unmapped architectures only look like a supported family. [Architecture gaps](arch-gaps.md) records why each of them is not an alias. `registry/significant.json` lists those classes, and `tools/registry_build.py --check-gaps` (ctest `registry_gaps`) fails if one becomes mapped without a recorded reason.

## Checked models

`tools/registry_check.py <1bit> --models <dir>` runs `tests/serve_e2e.sh` for every row of
`registry/check_models.tsv` and records the result in `registry/checked.json`, failures
included. The architecture recorded is the one the backend loads: the GGUF
`general.architecture`, or the NPU directory's `model_type`. Checked on Strix Halo
2026-09-25, engine `8c2805d` (hrx rows at the llama.cpp pin `96f6b89`):

| GGUF architecture | Model | hrx | npu |
|---|---|---|---|
| `qwen3` | Qwen3-0.6B | pass | pass |
| `qwen2` | Qwen2.5-7B-Instruct | pass | |
| `qwen3moe` | Qwen3-Coder-30B-A3B | pass | |
| `qwen35moe` | Qwen3.6-35B-A3B Q8_0 | pass | |
| `deepseek2` | GLM-4.7-Flash | pass | |
| `minicpm` | MiniCPM4-8B | pass | |
| `llama` | MiniCPM5-1B | pass | |

(The vulkan rows, which passed on the same date, were dropped from `registry/check_models.tsv` and
`registry/checked.json` with the Vulkan build, as were the Zyphra Zamba rows, which ran on Vulkan
only. The zinc rows went with ZINC in the core strip.)

**Task and locale fine-tunes: opt-in reference parity.** The default `serve_e2e` probe asks an English
capital question and expects `Paris`, then a streamed reply longer than three chunks. A task or locale
fine-tune can run correctly while answering that question in its own language or with a short reply.
`tests/serve_e2e.sh` therefore accepts an opt-in `--reference-parity FILE` flag (consumed by the test,
not by `serve`; the remaining extra args still go to `1bit serve`). A relative `FILE` resolves from the
repository root, so `registry/serve_e2e_reference.json` works from any directory. The JSON maps the
model's basename to the expected answers recorded from the official transformers run and its stream bar:

```json
{
  "models": {
    "MODEL.gguf": {
      "reference": "repo@revision (transformers X, dtype, device)",
      "answers": { "prompt": "expected answer", "another prompt": ["accepted", "alternates"] },
      "stream_prompt": "Count to five.",
      "stream_min_chunks": 4,
      "max_tokens": 48,
      "stream_max_tokens": 32
    }
  }
}
```

In that mode each reply must equal one of the expected strings after trimming surrounding whitespace,
the reply must name `e2e-model`, and the streamed reply must reach `stream_min_chunks` (default 4;
`stream_prompt`, `max_tokens` and `stream_max_tokens` have the old defaults). A missing entry,
malformed file, mismatched answer or short stream fails closed; without `--reference-parity` the
default probe is unchanged. `tests/serve_e2e_reference_test.sh` (ctest `serve_e2e_reference`) pins
those arms with a device-free fake server.

**What a pass does and does not clear.** A `passed` row records that `tests/serve_e2e.sh` answered
one fixed question under temperature 0 and streamed; a route can answer it while its decode is wrong
(engine#3340: hrx's MiniCPM4-8B said "Paris" on an engine whose `common.get_rows_scale.f32` compiled
MiniCPM's `residual_scale` 0.2475 to 0 and dropped the last layer's attention term, while agreeing with
the CPU on 2 of 8 prompts). A row may therefore also carry a `decode` object: the CPU-arbiter agreement
measurement for that model, recorded in `registry/decode_agreement.json` from one `tools/logprob_agree.py`
run (the Loom and llama.cpp arms against the CPU arbiter on the same GGUF, greedy, thinking off) with
its engine, llama.cpp commit, date and source link. `tools/registry_check.py --annotate-decode` copies
the record onto the row and runs no model; `--check-decode` (ctest `registry_decode`) fails when a
checked row loses its measurement or states one nothing recorded, and its `--self-test` (ctest
`registry_check_self`) drives a scratch registry through the stale-row, annotation and refusal arms.
The numbers are reviewed data, not re-measured by CI: CI has no device and no GGUF. MiniCPM4-8B's row
states 79.2 % greedy agreement / 0.646 token-id match / 0.0876 nats mean KLD on the 24-prompt set
(engine#3321), on which the shipped route still leaves no counted split against the CPU under the gate's
near-tie rule (24/24) while the Loom arm of the same run has one (23/24); the row is the decode half of
that gate row, not a routing claim (25 % / 0.252 / 0.305 before the fix, llama.cpp#493, carried on main by
pin `0dcf0647`, on the 8-prompt run the row was created from).

GLM-4.7-Flash and Qwen3-Coder-30B-A3B failed on HRX until the llama.cpp pin `96f6b89` (#95).
The pin fixes four things:
- HRX0 now claims flash attention for MLA heads (576) and at full context (262144).
- The path without flash attention now compiles.
- HRX0 no longer claims a sigmoid MoE router.
- HRX0's expert matmul (MUL_MAT_ID) now reads each token's expert ids at their real row
  stride. It used to read them packed, so every token of a batched prompt after the first
  went to the wrong experts. Qwen MoE models were immune, because their router dispatch
  supplies the stride.

## The census

`tools/census.py` walks every page of the HF API's text-generation listing (with each
model's config inline) and counts models by architecture. `registry/census.json` keeps the
counts and the coverage read against the registry and the checked results. The
`census.yml` workflow runs daily at 05:17 UTC. It rebuilds the registry from the pins,
sweeps HF, and opens a PR when anything changed.

The census counts what the engine *can* run; which revision of each upstream model we actually run,
ship or were built from is `models/pins.json`, checked daily by `tools/pin_watch.py`
([model-pins.md](model-pins.md)).

The census of 2026-10-17 (the first full sweep ran 2026-09-25), with `registry/census.json` holding the latest:

| | models | share of those with an architecture |
|---|---|---|
| Text-generation models on HF | 425,483 | |
| With an architecture in their config | 338,650 (2,822 architectures) | |
| Mapped | 320,418 | 94.62% |
| Checked | 216,406 | 63.9% |

| Backend | Mapped | Checked |
|---|---|---|
| hrx | 94.62% | 63.9% |
| npu | 53.77% | 9.37% |

"Checked" counts every model whose architecture has a passing model. It does not mean each
of those models was run. The unmapped architectures with the most models are
`Step1MoEForCausalLM` (2,882), `ParlerTTSForConditionalGeneration` (1,585),
`ChessForCausalLM` (970) and `LlavaLlamaForCausalLM` (453); `OPTForCausalLM` and
`GPTNeoForCausalLM`, which led this list in September, are mapped now.
`tools/census.py --pr-body` lists the top ten.

### Architecture strings

Run `python3 tools/census.py --arch-index` for an offline JSON index of every
observed text-generation class. Supply `--previous path/to/older-census.json`
to list arrivals and disappearances between complete sweeps. The daily PR
summarizes those changes. Comparisons with older primary-only snapshots use
slot zero on both sides. A disappearance can reflect a change of listing tag.

Only slot zero affects coverage. Each distinct additional class counts once
per listing in `raw.secondary`, excluding repeats of the primary. For listings
missing a usable primary, `raw.model_type_only` records available model type
hints separately. The index also shows observed model type counts per class
when HF supplies them. These hints never authorize a backend. Older snapshots lack
these fields and report `secondary_collected: false`.

Exact backend mappings take priority over recorded declines. The index labels
selected historical findings from [the December review](arch-gaps.md) as
`documented` and leaves other unmatched classes `unresolved`, ordered by primary
listing count. Check the current converter and tensor layout before adding a
mapping. Historical notes never suppress watcher alerts.

## The watch

The sweep is a snapshot, so a class that appears *tomorrow* moves the mapped share
quietly. `tools/census_watch.py` polls the newest text-generation models (createdAt
descending), reads each one's architecture class from the config inline in the listing,
and compares it against `registry/architectures.json` — the same read `census.py`'s
coverage() makes, so "uncovered" here means "not in the number the census reports". No
per-model fetch and no compiled probe: the registry is generated data, keyed by the HF
architecture class the census counts.

Exit 0 means every newest model is mapped; **exit 1 is the alert** — a class arrived that
no backend accepts. One kind of unmapped class is reported without the alert: a class whose
models all load through custom modeling code and that fewer than 3 uploaders publish. Custom
code is any of three things, and in each Transformers has no implementation of the class
either: `auto_map` in the config; a runtime library that is not Transformers; or a repo with
no library at all that ships its own top-level `modeling_<name>.py` and is not tagged
`transformers` (`Climb-Ai/Climb-1-Toki`: `MicroLlamaForCausalLM` is a bare `torch.nn.Module`
in `modeling_micro_llama.py`, with `model_type: llama` and no `auto_map`, engine#1922). The
third rule reads the repo's file names, which is why the listing is asked for `full=true`.
The Hub marks a repo it can load with the library as a Transformers model, so a new class
Transformers really has still alerts. Research one-offs like that arrive every day (`Ihatetomatoes/nanoBeard-sloop-14M`
is a raw `pytorch` nanoGPT checkpoint whose config says `architectures: ["GPT"]` and
`model_type: nanobeard-gpt`, engine#296). It alerts once 3 uploaders use it, and a reviewed
class (`registry/significant.json`) always alerts, unless its entry says `"watch": "report"`:
a research architecture reviewed as not an alias that nothing upstream implements
(`GrugMoeForCausalLM`, engine#381). The watcher lists those as `. REVIEWED` without the alert.

The watch runs daily at 04:30 UTC (ahead of the 05:17 sweep) in two places:
- GitHub Actions (`.github/workflows/census-watch.yml`, [RFC #246](https://github.com/1bit-MONSTER/engine/discussions/246)), which files one deduped
  `census-watch` issue. Only its alert job holds `issues: write`, and that job runs no
  repository code.
- the systemd timer on the development box (`scripts/1bit-census-watch.{service,timer}`, from
  the `~/census-main` worktree that tracks `origin/main`), which marks its unit failed and
  logs every run to `~/.1bit/logs/census-watch-*.log`.

Two properties of the issue the Actions run files are worth knowing before reading one, both
learned by getting them wrong in 2026-11. **It leads with what is broken**: the tool's own
`census-watch: !! … WATCH FAILED` and `SUPPORT PINS MISSING` lines first, then its `->`
conclusions, then the per-row stream, capped at 40 lines — a row is an alert only if it *starts*
as one, so an informational row cannot displace the alert that matters (engine#2677, #2710,
#2783). And **the `api.github.com` sweeps are authenticated with the workflow's own read-only
token**: unauthenticated is 60 requests an hour per IP and a hosted runner shares its egress with
every other job, which had the FastFlowLM and support-pins sweeps answering 403 on a normal run
while the issue still looked like a quiet night (engine#2812). A watch that cannot read a source
now says so on the first line of the issue instead of in the job log alone.

A class the watcher flags is one of two things, and the run says which:

- **new class** — map it in `registry/architectures.json`, but only when a pinned
  backend's code really accepts the architecture (rule 3 in CONTRIBUTING.md: recognized
  is not verified).
- **reviewed, not an alias** — already in `registry/significant.json`
  ([arch-gaps.md](arch-gaps.md)); it needs real engine support, and if a backend starts
  accepting it, the reason is recorded as `mapped_ok`.

Gated repos (no config without a token) are reported as unverifiable and never fail the
run; derivatives (a quantized GGUF, a LoRA adapter) have no config by design and are
skipped, because the release they derive from carries the config and is what gets checked.

The same run also watches FastFlowLM (engine#588), because that is where a family arrives
that the engine may have to serve itself: their HF org
(`api/models?author=FastFlowLM&sort=lastModified`, one listing request whose `expand[]`
brings `lastModified`, the tags and the config back inline — no per-model fetch) and their
runtime releases (`FastFlowLM/FastFlowLM`). A repo prints one line with its `*.q4nx` files
and sizes (`?blobs=true`, fetched only for a repo that is new or changed), its license and
base model, its architecture, whether `architectures.json` maps that architecture, and
whether the npu route already serves the family. A family the registry does not map prints
`!! NEW FLM` and is the alert, exactly like an uncovered class: exit 1 either way, so
neither watch can turn the other's alert green. The NPU-route answer for an org family the
registry maps only for hrx, or for a pack whose class no backend accepts, is recorded in
[npu.md](npu.md#fastflowlms-npu2-drops-the-families-the-route-does-not-serve) rather than mapped
as a GGUF alias. A repo with no config is one of the org's
quantized `.gguf` drops — a derivative, reported but not an alert. A release whose notes or
asset names mention `q4nx`, `chunk` or `layout` is marked `kernel-format` for a human to
read before the pinned Q4NX decoder moves; that line alone does not alert ("chunk" also
matches streamed-SSE prose, so the flag means "read the notes").

The repo ids and their `lastModified`, plus the release tags, are kept in the same state
file, so a daily run prints only what is new or changed; `--full` lists every repo and
release on demand. A FastFlowLM fetch that fails is a runtime failure (exit 2) — never a
quiet day — but an alert from the other watch still wins the exit code.

## Commands

```
tools/registry_build.py            # rebuild registry/architectures.json from the pins
tools/registry_build.py --check    # exit 1 if it is stale; rc 77 (a skip) without the llama.cpp submodule
tools/registry_check.py build/1bit --models ~/models   # run the checks on Strix Halo
tools/registry_check.py --annotate-decode   # copy registry/decode_agreement.json onto the checked rows
tools/registry_check.py --check-decode      # exit 1 unless every row states exactly what is recorded
tools/census.py                    # full HF sweep (about 420 pages)
tools/census.py --report           # recompute coverage from the saved counts
tools/census_watch.py              # newest models vs the registry, plus FastFlowLM's org and
                                   # releases (--full to list all); exit 1 on an uncovered class
                                   # or an unmapped FastFlowLM family
tools/pin_watch.py --check         # every pinned upstream revision vs its current main; exit 1 when
                                   # one moved, with the chat template of anything that moved re-read
scripts/census-watch.sh            # the same, with the log file and the origin/main refresh
```
