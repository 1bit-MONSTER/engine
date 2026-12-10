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
# Model coverage: what "model agnostic" means here

"Model agnostic" is a claim about the **runtime**, not about every layer of the stack. The runtime
executes the graph it is handed. The thing that decides whether a downloaded checkpoint can be handed a
graph at all is the **loader**: the GGUF `general.architecture` must be one the pinned llama.cpp builds a
model for. That list is finite, upstream grows it, and this engine's coverage is exactly as current as the
pin's upstream base. This page states the boundary, the current numbers, and the guard that keeps them from
drifting silently.

## The three layers, and which one is generic

| layer | what it does | is it model agnostic? |
|---|---|---|
| runtime (`libhrx`, HRX0, CPU llama-server) | executes the graph llama.cpp builds for the model | **Yes.** It has no per-family dispatch of its own; a new architecture that the loader builds runs without a runtime change. |
| loader (`third_party/llama.cpp`, `registry/architectures.json`) | parses `general.architecture`, hparams and tensors, and builds the graph | **No, and it must not pretend to be.** It accepts a closed set. The set tracks upstream, and `tools/ci/arch_drift_check.py` is the gate that makes a lag visible. |
| Loom cards (compiled programs) | a GPU program for one model at one quant | **No, by construction.** A card is compiled per model, so acceleration is opportunistic. Loading and serving must never require one: every model whose architecture the loader accepts runs on the llama.cpp/HRX route without a card. |

So: *serving* is generic over the architectures the loader accepts; *acceleration* is per model. A model
with no Loom card is not unsupported — it is unaccelerated. A model whose architecture the loader does not
accept is unsupported, and `1bit serve` says so with the architecture name, how many architectures it does
accept, and where the gap is tracked ([`app/serve.cpp`](../app/serve.cpp), `refuse_missing_arch`).

## The current numbers

At the pin these numbers were measured on — `third_party/llama.cpp` at `ce1250c617d3` (2026-11-30), whose
upstream merge base is `11924d4c` (2026-08-02) — against upstream `ggml-org/llama.cpp` at `94be107ac2f2`
(2026-12-01). The pin the tree carries now is the one `git ls-tree HEAD third_party/llama.cpp` prints, and the
list of architectures `1bit serve` accepts is generated into `registry/architectures.json`
(`tools/registry_build.py`), so a pin bump moves that list without moving the counts below, which are
re-measured only by running this audit:

| measure | count |
|---|---|
| GGUF architectures `1bit serve` accepts (`gguf_architectures.hrx`) | **176** |
| GGUF architecture names in upstream's `LLM_ARCH_NAMES` | **186** |
| upstream architectures we do not accept | **17** (16 model families + `(unknown)`) |
| accepted architectures upstream no longer lists | **7** |
| of the 17, text decoders that would run once the loader has them | **10** (11 counting `zaya1`) |
| of the 17, non-text (vision/audio/TTS) | **5** (`clip`, `moshi`, `kokoro`, `zonos3`, `tiny-voca` — one more than the vision/audio/TTS four usually named, because upstream's own enum calls `tiny-voca` "audio generation") |
| of the 17, the `(unknown)` placeholder | **1** |
| backported into the pinned fork by hand (see below) | **3** (`domynedge`, llama.cpp `83d469e2`; `minicpm5_moe`, `a6ff6c1243`; `raon1`, `53783308`) |
| Lemonade catalogue entries | 315 total, 202 LLM recipes, **81 advertised on this stack** (`loom` 52 + `llamacpp-hrx` 29) |

The 81 Lemonade rows are the concrete test: they are entries another project already advertises as
running here. Architecture coverage is what decides how many of them the loader can even open.

## The 17 upstream architectures we do not accept

`class` is the reviewed resolution; the same record lives in
[`registry/arch-drift-ack.json`](../registry/arch-drift-ack.json), which the guard requires before it will
pass.

| architecture | class | upstream introduced | what it takes |
|---|---|---|---|
| `clef-omni` | needs-pin-bump | `94be107`, 2026-12-01 | text LM with a vision tower; the fork has `clef`, not `clef-omni` |
| `clover_moe` | needs-pin-bump | `e4b6c8ca6`, 2026-11-03 | text MoE decoder |
| `ergo` | needs-pin-bump | `9b4a75c47`, 2026-12-02 | text MoE decoder (Amazon-FMR/Ergo), with a shared expert and sigmoid gating |
| `hy_v4_flash` | needs-pin-bump | `c94333133`, 2026-11-25 | text decoder on the DSA iSWA cache |
| `kimi-k31` | needs-pin-bump | `bcb015287`, 2026-11-06 | text decoder |
| `limite` | needs-pin-bump | `abb76ab38`, 2026-10-29 | text decoder |
| `metis16` | needs-pin-bump | `9309bf1bc`, 2026-11-03 | text decoder |
| `mistral-large4` | needs-pin-bump | `78feec062`, 2026-10-29 | text decoder |
| `ricursive` | needs-pin-bump | `fecdc81ee`, 2026-11-05 | text decoder |
| `xing4_0` | needs-pin-bump | `45b6604b2`, 2026-11-06 | text decoder |
| `zaya1` | needs-pin-bump | `98d67c8d5`, 2026-11-18 | text decoder, but **not an alias** of our `zaya`: upstream re-implemented the family with a disjoint tensor vocabulary (`res_scale_in`, `cca_temp`, `router_eda`/`router_fc1`/`router_fc2`/`router_out`, `attn_res_scale_hs`, `attn_resid_scale`, `ffn_res_scale_hs`, `ffn_resid_scale`, plus `router_hidden_size`), while our `zaya` reads `zaya_router_mlp2`/`mlp4`/`biases`, `res_scale_hs`/`res` and `input_hidden_states_scale`. Neither checkpoint loads the other's builder, so an alias would accept the string and fail on the first tensor |
| `clip` | non-text | `3e3cb19f6`, 2025-10-15 | vision/projector graph only; the runtime list excludes it deliberately |
| `moshi` | non-text | `c622f623f`, 2026-11-21 | full-duplex audio (Kyutai Hibiki), mtmd |
| `kokoro` | non-text | `307e3f155`, 2026-11-17 | TTS model, mtmd |
| `zonos3` | non-text | `7ae3c6b23`, 2026-11-15 | TTS model, mtmd |
| `tiny-voca` | non-text | `3574df84b`, 2026-11-18 | audio generation / TTS vocoder, no KV cache |
| `(unknown)` | placeholder | — | the table's placeholder entry, which names no model and has no `llama_model_mapping` case |

**Why the rest do not arrive with a pin bump.** Two did arrive that way, by backport rather than by merge:
`minicpm5_moe` (fork #577, engine#3938) and `raon1` (fork #580, this pin). Each left this table when a real
checkpoint of it loaded and generated. Every one of the 17 real entries left here was added upstream between
2026-10-29 and 2026-12-02, while the pin's upstream merge base is 2026-08-02. The fork is 2697
upstream commits behind; merging upstream head into the HRX line was measured at **1450 conflicted files**,
including `src/llama-arch.cpp`, `src/llama-model.cpp`, `common/arg.cpp` and every parser, so it is a work
item of its own, not a bump ([`docs/hrx.md`](hrx.md) describes the pinned pair and why the line moves by
merge). No separate converter work is implied: upstream registers a converter class for each of these
except `clip`, so a fork merge brings the HF-class mapping with the runtime entry.

The `loom`/`llamacpp-hrx` Lemonade rows that name these families cannot load here until that merge lands.
They fail through the loader with the message below, not with a wrong graph.

## What is backported by hand, and what that has to mean

A backport is a *port*, not an alias: the builder goes into the pinned fork, the registry is regenerated
from that pin, and the architecture is only counted as accepted once a real checkpoint of it **loads and
generates**. An entry that accepted the string and then aborted on a missing tensor would be worse than the
refusal it replaced, so the evidence is part of the change:

| architecture | ported from | evidence |
|---|---|---|
| `domynedge` | upstream `55d323507` (PR #32559, 2026-11-20) | `83d469e2` in the fork (`a918b34` is the port, plus the `test-llama-archs` fixture entry the port needed to load its own generated model); `prithivMLmods/Domyn-Edge-Teacher-IF-GGUF`, `Domyn-Edge-Teacher-IF.Q3_K_M.gguf` (arch `domynedge`, 36 layers, 2560 embd, 434 tensors) loads and generates on the CPU build. `tests/device_route.sh` pins the serve side (the arch routes like a plain file) and ctest `arch_drift_backported` pins that it stays in the registry |
| `minicpm5_moe` | upstream `e18d1b215d` (ggml-org#32644, 2026-11-30) | `a6ff6c1243` in the fork (fork #577); `openbmb/MiniCPM5-15B-A2.5B-GGUF`, `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (8.49 GiB) loads and generates, and its greedy top-1 matches upstream at `e18d1b215d` for 32 of 32 steps |
| `raon1` | upstream `5a09582d8` (ggml-org#32176, 2026-11-26) | `53783308` in the fork (fork #580); KRAFTON's `raon-1-mini-IQ4_XS.gguf` (15.1 GiB) loads with its 5 `ffn_effort_steer` tensors ignored and generates, and its top-1 matches upstream at `5a09582d8` for 95 of 96 teacher-forced steps with flash attention on |

`zaya1` is the case this rule exists for. It looks like a rename and is not: upstream's `zaya1` builder and
our `zaya` builder read different tensors for the same family, so the "cheap alias" would have been a string
that loads nothing. It stays in the ledger until someone ports the builder, with a checkpoint to prove it.

Reading the headers of the published ZAYA1-8B GGUFs (Abiray, JusteLeo; 4.5 GiB, over this lane's 2 GiB cap, so
these are range-GETs of the header, not loads) shows both declare `general.architecture = "zaya"` with
`zaya_router_mlp2`/`mlp4`/`biases`, `res_scale_hs`/`res` and `cca_val_proj1`/`2`: the converter in the wild is
**this pin's**, and no published checkpoint is spelled `zaya1` at all. So the answer to "does an
old-tokenizer checkpoint of the other spelling still load" is: the old spelling is the only one that exists,
it loads on the pin unchanged, and a `zaya1` alias today would only create a second name for a vocabulary
nothing writes.

The remaining text decoders are new graphs, not config variants: `clover_moe` (mamba2 layers interleaved with
full attention) and `hy_v4_flash` (iHC + engram tables), `kimi-k31` (KDA + DSA indexer), `limite` (value
embeddings, XSA, MUDD taps), `metis16` (30 new tensor types), `mistral-large4` (MLA + kv-source map),
`ricursive` (vres lambda + swiglu clamp), `xing4_0` (MLA + hyper-connections +
sinkhorn router), `clef-omni` (text LM behind a deepstack vision tower), `ergo` (shared expert behind a dense
lead block). The two that *were* config variants left this table the same way: `minicpm5_moe` (221 lines, no
new tensors, no new KV keys, the MoE sibling of the dense family) and `raon1` (RDA layers alternating with
absorbed-MLA layers).

## The 7 we accept that upstream no longer lists

| architecture | class | why |
|---|---|---|
| `blackmamba` | fork-only | Zyphra BlackMamba on the HRX line; upstream has no such entry |
| `codegen` | fork-only | legacy decoder the fork kept; upstream dropped it (2026-04-07, #21531) |
| `gptneo` | fork-only | legacy decoder the fork kept; upstream dropped it |
| `opt` | fork-only | legacy decoder the fork kept; upstream dropped it |
| `zamba` | fork-only | Zyphra Zamba on the HRX line; upstream has no such entry |
| `zamba2` | fork-only | Zyphra Zamba2 on the HRX line (added by the 2026-11-05 pin bump) |
| `zaya` | renamed | pre-rename spelling of Zyphra Zaya; upstream renamed it to `zaya1` (2026-11-18) |

This direction may be deliberate — the HRX line carries families upstream removed — but a rename is exactly
how a checkpoint stops loading, so each entry is reviewed rather than assumed.

## The guardrail

```sh
tools/ci/arch_drift_check.py --check        # offline, against the committed snapshot (the pre-PR row)
tools/ci/arch_drift_check.py --strict       # also fails the acknowledged debt (the scheduled job)
tools/ci/arch_drift_check.py --refresh-upstream   # sample ggml-org/llama.cpp master, rewrite the snapshot
tools/ci/arch_drift_check.py --self-test    # the firing arms, hermetic
```

It compares `registry/architectures.json`'s `gguf_architectures.hrx` with
[`registry/upstream-architectures.json`](../registry/upstream-architectures.json) — a committed snapshot of
upstream's `LLM_ARCH_NAMES` table that records the upstream commit and sample date — and fails when either
direction has an architecture that [`registry/arch-drift-ack.json`](../registry/arch-drift-ack.json) does not
explain. It also fails when a ledger entry no longer drifts, so the ledger cannot become a place debt goes
to be forgotten. It is a row of `scripts/pre-pr-checks.sh` and a ctest row (`arch_drift`), and
`--refresh-upstream` is what a pin bump or the scheduled workflow runs to move the comparison forward.

The check does not replace `tools/registry_build.py --check` (ctest `registry_content`): that row regenerates
the registry from the pinned fork and catches a hand-edited content list. This one asks the different
question — is the pinned fork's vocabulary still upstream's?

## Full accepted list (174)

<details>
<summary>Every GGUF architecture <code>1bit serve</code> accepted at the measured pin <code>ce1250c617d3</code></summary>

`afmoe`, `apertus`, `arcee`, `arctic`, `arwkv7`, `baichuan`, `bailingmoe`, `bailingmoe2`, `bailingmoe3`,
`beam`, `bert`, `bitnet`, `blackmamba`, `bloom`, `chameleon`, `chatglm`, `clef`, `codegen`, `codeshell`,
`cogvlm`, `cohere2`, `cohere2moe`, `command-r`, `dbrx`, `deci`, `deepseek`, `deepseek2`, `deepseek2-ocr`,
`deepseek32`, `deepseek4`, `deepseek41`, `dflash`, `domynedge`, `dots1`, `dots3note`, `dream`, `eagle3`, `ernie4_5`,
`ernie4_5-moe`, `eurobert`, `exaone`, `exaone-moe`, `exaone4`, `falcon`, `falcon-h1`, `flint`, `gemma`,
`gemma-embedding`, `gemma-embedding2`, `gemma2`, `gemma3`, `gemma3n`, `gemma4`, `gemma4-assistant`, `glm-dsa`,
`glm4`, `glm4moe`, `glm5-next`, `gpt-oss`, `gpt2`, `gptj`, `gptneo`, `gptneox`, `granite`, `granite_swa`,
`granitehybrid`, `granitemoe`, `graniteswitch`, `grok`, `grovemoe`, `hrm_text`, `hunyuan-dense`, `hunyuan-moe`,
`hunyuan_vl`, `hy_v3`, `hy_v4`, `inkling2`, `inkling2_loop`, `internlm2`, `jais`, `jais2`, `jamba`,
`jina-bert-v2`, `jina-bert-v3`, `k2-horizon`, `kimi-k3`, `kimi-linear`, `kolibri1`, `laguna`, `lfm2`, `lfm2moe`,
`lfm3`, `llada`, `llada-moe`, `llama`, `llama-embed`, `llama4`, `maincoder`, `maion-coder`, `mamba`, `mamba2`,
`maple`, `mellum`, `mimo2`, `minicpm`, `minicpm3`, `minimax-01`, `minimax-m2`, `minimax-m3`, `mistral3`,
`mistral4`, `modern-bert`, `mpt`, `muse-glimmer`, `muse-spark`, `nanbeige`, `nemotron`, `nemotron_h`,
`nemotron_h_moe`, `neo-bert`, `nomic-bert`, `nomic-bert-moe`, `olmo`, `olmo2`, `olmoe`, `openelm`, `opt`,
`orion`, `paddleocr`, `pangu-embedded`, `phi2`, `phi3`, `phimoe`, `plamo`, `plamo2`, `plamo3`, `plm`,
`pockettts`, `qwen`, `qwen2`, `qwen2moe`, `qwen2vl`, `qwen3`, `qwen35`, `qwen35moe`, `qwen3moe`, `qwen3next`,
`qwen3tts`, `qwen3vl`, `qwen3vlmoe`, `qwen4exp`, `refact`, `rnd1`, `rwkv6`, `rwkv6qwen2`, `rwkv7`, `seed_oss`,
`sensenova_u1`, `smallthinker`, `smollm3`, `spark2_5`, `stablelm`, `starcoder`, `starcoder2`, `step35`, `t5`,
`t5encoder`, `talkie`, `vllm-decision2`, `wavtokenizer-dec`, `xverse`, `zamba`, `zamba2`, `zaya`

</details>

## The failure a user sees

An unknown `general.architecture` is refused by name, on every device, before any graph is built:

```
1bit serve: model.gguf: architecture "clover_moe" is not one the pinned llama.cpp builds a model for
    (174 accepted, registry/architectures.json)
    The runtime is not the limit: this engine runs the graphs its llama.cpp builds, and the loader is the
    part that tracks upstream. tools/ci/arch_drift_check.py names the architectures upstream has that the
    pin does not carry; docs/model-coverage.md states what is served. Until the pin carries it, Lemonade's
    llamacpp backend serves this file.
```

A rename also gets the accepted spelling when one exists (`did you mean "zaya"?`). An empty architecture —
a file `serve` cannot read — is still left to llama-server.

## Reproducing the numbers

```sh
python3 tools/registry_build.py --check                 # the registry matches the pinned fork
python3 tools/ci/arch_drift_check.py                    # 174 accepted / 185 upstream, both directions
python3 tools/ci/arch_drift_check.py --require domynedge # the backports must stay accepted
python3 tools/ci/arch_drift_check.py --refresh-upstream # move the upstream sample to master
```

`--refresh-upstream` is the only network mode. The pre-PR row and ctest `arch_drift` read the committed
snapshot, so a lane without a network still gets the same answer.
