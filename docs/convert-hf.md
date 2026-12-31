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
# `1bit convert-hf`: safetensors → GGUF, and the gate that proves it

`1bit convert-hf IN.safetensors OUT.gguf [--quant q8_0|q4_1|mxfp4|none]` writes a GGUF from a
Hugging Face checkpoint without the tensors ever all being resident. This page covers how to run it
and how to show the result is right; the tensor-map rules behind it are in `docs/arch-gaps.md`.

Configuring the tree needs `third_party/llama.cpp`: `cmake` generates the HF -> GGUF tensor-name map
from that checkout's pinned `gguf-py`, and an installed `gguf` wheel is never used. A bare clone must
run `git submodule update --init --depth 1 third_party/llama.cpp` before `cmake -S . -B build`; the
configure error names the command when it is missing.

## Writing

The writer streams one tensor at a time from a mapped source file, and it writes `<out>.tmp.<pid>`,
fsyncs it, and renames it into place, so an interrupted run never leaves something that looks
loadable. It refuses up front when the destination cannot hold the plan:

    convert-hf model.safetensors out.gguf --plan        # the plan, no writes, no refusal
    df -h .                                             # the destination needs that much free

A refused run names the numbers and the smaller plan that would fit. Bytes sitting in
`<out>.tmp.*` from killed runs are counted in the refusal but never deleted for you: unlinking a
live conversion's temp file would break its rename, so removing them stays your call.

`--resume` continues a run that was interrupted after its first tensor. A partial file is not
loadable, which is the point — the header is only as wide as the tensors written so far, and a
reader stops at the short final payload instead of reading garbage.

## Serving without the manual step

`1bit serve -m <checkpoint dir>` accepts a Hugging Face safetensors checkpoint directory directly
(`config.json` + `*.safetensors`, `app/hf_pack.h`): it runs this converter once (BF16 GGUF) into the model
cache under the checkpoint's content hash (`<model cache>/hf-checkpoints/<sha>/model.gguf`) and serves
that GGUF — no `1bit convert-hf` run first. The printed line says which happened:
`1bit serve: converting the Hugging Face checkpoint <name> once (sha <12>) -> <path>` or
`... is already converted (sha <12>): serving <path>`; the same LRU bound (`ONEBIT_Q4NX_CACHE_MAX_GIB`)
covers the entry. `--device npu` refuses a checkpoint directory by name (the conversion is a GGUF; serve
it on `--device hrx` or `cpu`), and an architecture with no tensor-name map is refused with the same
`no tensor-name map for architecture ...` message `convert-hf` prints, with nothing cached.

For a 4-bit GPTQ checkpoint, keep `quantize_config.json` or `quant_config.json`
beside the weights if the publisher supplied one. The converter checks both files
and the `quantization_config` object in `config.json`. The fields `checkpoint_format`
and `format` must agree wherever declared. Legacy `gptq` stores the zero point
minus one. `gptq_v2` stores the zero point directly. A GPTQ checkpoint without a
format declaration uses legacy packing. Conflicting declarations stop the load
before a cached conversion can be reused.

Serve converts a previously cached GPTQ v2 model again under a new cache key.
It prints the quantization warning on the first load and on cache hits, including
when only the sidecar declares GPTQ.

## The accuracy gate

Conversion correctness is not "it loads". It is the same top-1 as the same checkpoint converted by a
path that is not ours. The measurement exists in this tree (llama.cpp's perplexity tool scores a
candidate against a baseline model), and `tools/hf2gguf/top1_agree.py` runs it and decides:

    tools/hf2gguf/top1_agree.py --candidate out.gguf --reference ref.gguf --corpus texts.txt

It runs two passes: the reference is scored once with `--save-all-logits`, then the candidate is
scored with `--kl-divergence --kl-divergence-base <that file>`, which is what makes llama.cpp print
`Same top p`. The tool reads that line and prints
`same top 1: NN.NNN % ± s (bar 99.5 %, PASS|FAIL)`, exiting 0 on pass, 1 on a miss, and 2 when it
could not measure at all — a failed load must not read as 0 %. The reference must come from another
tool (`third_party/llama.cpp`'s `convert_hf_to_gguf.py`, or someone else's GGUF of the same
checkpoint); two files from this converter agreeing with each other would prove nothing about
accuracy.

`--perplexity` points at the binary when it is not in `build/bin` or on `PATH`. `--context` is the
tokens per chunk and `--chunks` how many, and the verdict states what that length can actually
resolve: `worst of 4 chunks 100.000 %; 1020 tokens, one token is 0.098 %, so the bar tolerates 5
disagreements`. At a small `--chunks` the tolerance reaches zero and the line says so — *every token
must agree at this length* — because 100.000 % over a few hundred tokens is not evidence of a 99.5 %
bar, it is evidence of no disagreement yet. The token count is `--chunks x (--context - 1 -
--context/2)`, not `--chunks x (--context - 1)`: llama.cpp compares only the second half of each
chunk (`third_party/llama.cpp/tools/perplexity/perplexity.cpp:546`, `const int first = n_ctx/2;` -- and the
count it feeds is `:628`, `count += n_ctx - first - 1;`), so one 512-token chunk scores 255 tokens, not 511.

That comparison is also why a run can print no verdict at all: below 100 compared tokens
`perplexity.cpp:1889` returns before the statistics block, so `--context 64 --chunks 1` (31 tokens)
would have nothing to report. The tool refuses such a run up front and says how many tokens it would
score, instead of blaming the binary afterwards.

When more than one chunk is scored the tool reports the worst chunk beside the mean, so a good mean
cannot hide one bad chunk. The base logits are one row per scored token (155 MB for two 512-token
chunks of a 151k vocabulary), so they are written beside the corpus and removed with the run unless
`--logits-base` names a file to keep and reuse. A kept base is only comparable to the tokens it was
built from, so the tool records the corpus hash, its size, the context and the chunk count in
`<base>.meta` and refuses a base whose record does not match — a comparison against other tokens
would still print a percentage, and it would mean nothing.

For existing llama-perplexity `_logits_` files the script has a report-only offline mode:
`top1_agree.py --logits-pair REF CAND [--floor-pair FREF FCAND]` prints the overall same-top-1,
agreement where the reference top-1 probability is at least 0.5, mean KLD, and a `floor` column
from a supplied same-file control pair. This mode only reports: the 99.5 % gate bar, `decide()`
verdicts and exit codes above are unchanged, and the 95 % quality bar in `hf_release_check.py` is
untouched.

## Families

The generated conversion table covers the following GGUF architectures.

| arch | family | what it cost beyond a name table |
|---|---|---|
| `bitnet` | BitNet | see the BitNet conversion notes below |
| `llama`, `qwen3`, `qwen2` | dense transformers | q/k permutation for `llama` |
| `qwen3moe` | Qwen MoE | experts stacked into `ffn_*_exps` |
| `opt` | OPT | gpt2 tokenizer, no rope, padded positions dropped |
| `gpt2` | gpt2 | Conv1D projections, causal-mask buffers dropped |
| `glm4moe` | GLM-4.6 | MTP block dropped **and counted**, sigmoid gate, special tokens by name |
| `deepseek2` | Deepseek V2/V3 | MLA: the fused `kv_b_proj` split, `head_count_kv` 1 |
| `deepseek32` | Deepseek V3.2 | its own arch: four sparse-attention indexer tensors + keys |
| `gpt-oss` | GPT-OSS | stacked experts split (transpose **before** the split), and the published MXFP4 `*_blocks`/`*_scales` repack |
| `qwen35moe` | Qwen3.5-MoE | hybrid attention: linear-attention V heads reordered grouped→tiled, required MRoPE sections |

For Llama and Mistral, conversion reorders the rows of Q and K weights and biases
within each head. Keys use the KV head count. Per-row scales follow their weights,
and projections explicitly marked `_no_perm` keep their original order.

Reconvert standalone Llama, Mistral and GPT-OSS GGUF files produced by older versions
of this converter from their source checkpoints. The server automatically uses a new
conversion cache key for these three primary classes.

`known_architectures()` in `app/hf2gguf.cpp` prints the live list, and it is what the CLI names when a
checkpoint's architecture has no table — so this section is a map of the work, not the source of truth.
Two families are deliberately **not** accepted: the `ConditionalGeneration` wrappers of `gpt_oss` and
`qwen35moe` carry a vision tower this converter has no DROP primitive for, so admitting them would only
refuse their tensors later.

`gpt2` is the family whose checkpoint shares almost nothing with the others, so its rules are worth
naming. The stack is `h.N`, not `model.layers.N`; every linear is a `Conv1D` whose weight is
`[in, out]`, so each one is transposed on the way out (GGUF stores `ne0 = in`); `wte` and `wpe` are
two separate embeddings; the causal mask rides in the same safetensors file as `h.N.attn.bias` and is
skipped by name, and the run says how many tensors it dropped; `position_embd` stays F32 because
llama.cpp never narrows it; a checkpoint that ships no `tokenizer.json` is read from
`vocab.json` + `merges.txt` instead, and only the *first* line of `merges.txt` is a comment (`gpt2`'s
file has nine `#` lines and eight of them are real merges — 50000 merges, not 49992). gpt2 takes no BOS token: llama.cpp's loader gives a BPE model none
(`llama-vocab.cpp:2144`), the reference writer emits no such key, and gpt2's own
`tokenizer_config.json` does not ask for one — so the architecture decides, not the presence of a
file. It also writes neither `clean_spaces` nor `normalizer.nfc`, because the reference writes
neither. `tokenizer.ggml.pre` is
`gpt-2`.

Measured on `openai-community/gpt2` (F16 both sides): 148 of 148 tensors with identical names, shapes
and dtypes, every metadata key equal except three this writer adds
(`gpt2.vocab_size`, `tokenizer.ggml.add_bos_token`, `tokenizer.ggml.add_eos_token`) and two the
reference adds (`general.type`, `general.size_label`), and the gate at 512 tokens over four chunks
reports `same top 1: 99.902 % ± 0.098 (bar 99.5 %, PASS)`.

Building the reference for the comparison above needs one patch at the current pin:
`third_party/llama.cpp/conversion/gpt2.py` yields the mask tensors and then `return`s, so
`convert_hf_to_gguf.py` dies with `ValueError: Can not map tensor 'h.0.attn.bias'`. Upstream returns
before yielding; patching a copy of the tree (or fixing the submodule) is what makes the F16 reference
file buildable.

### gpt-oss: what converts today, and what does not

`gpt_oss` is the first family whose tensors the pinned fork's name table cannot answer on its own: its
experts are stored **stacked** (`mlp.experts.down_proj` is `[E, ff, hidden]`, `gate_up_proj` is
`[E, hidden, 2*ff]`) and gate/up are fused with the two interleaved on the last axis. The converter
splits them itself — transposing before the split, because `ffn_gate_exps`/`ffn_up_exps` read `dims[0]`
as the *input* feature — and writes `attention.sliding_window`, which `src/models/openai-moe.cpp`
requires. Supply a positive integer `sliding_window` in `config.json` within the uint32
range. The converter writes each bare attention sink as `blk.N.attn_sinks.weight` and
uses `gpt-oss` for the GGUF architecture and metadata prefix.

The runtime does load it: the fork spells the architecture `LLM_ARCH_OPENAI_MOE` with the arch string
`"gpt-oss"` (`src/llama-arch.cpp:147`), and `src/CMakeLists.txt` compiles `models/*.cpp`, so
`llama_model_openai_moe` is in the binary. A `grep gpt_oss` over `src/` finds nothing and is misleading.

**Both export shapes convert.** The published `gpt-oss-20b`/`120b` checkpoints store their experts as
**MXFP4 blocks plus scales** (`*_blocks` uint8 `[E, n, m/32, 16]`, `*_scales` uint8 `[E, n, m/32]`, one
E8M0 scale per 32) rather than as exact-dtype tensors, and both are handled: the blocks are paired with
their scales and repacked through the same writer path the Quark MXFP4 export uses, with gate and up
split on the axis their interleave lives on. The experts stay MXFP4 in the output even under
`--dtype f32`, which is what the reference converter does — it returns early for `_blocks`/`_scales`
and writes them raw. For packed experts, the default and explicit `--quant mxfp4`
paths both report GGUF file type 38 (MXFP4 MoE).

The repack needed no new nibble code because this converter's MXFP4 writer transform and the
reference's `transform_nibble_layout` are **byte-identical** (`app/hf2gguf.cpp`, the `q[t/2]` /
`q[t/2+8]` → `lo | hi<<4` step): gpt-oss's codes go through untouched, and double-applying the layout
is not a hazard.

## Microsoft BitNet b1.58 2B4T

For a floating checkpoint directory containing config.json, tokenizer.json and safetensors, run

```sh
1bit convert-hf ./bitnet-b1.58-2B-4T-bf16 --dtype f16 --out bitnet-f16.gguf
```

The converter accepts both `BitNetForCausalLM` and `BitnetForCausalLM`.
It ternarizes the seven linear projections per block using each matrix's
mean absolute weight, with a floor of 1e-5. Embeddings and norms keep their
ordinary floating values subject to the output precision. F16 stores the
resulting values as floats. The runtime reads `bitnet.hidden_activation`
to select gated squared ReLU for `relu2`. Legacy files without that field
use SiLU. An unknown activation is rejected.

Microsoft's original `ggml-model-i2_s.gguf` is already packed. The
[installed Loom worker](lemonade.md#installed-loom-chat-workers) reads it
directly on supported GPUs. For a CPU server, convert it once to TQ2_0
with Python 3 and NumPy, then use a server built from this engine's pin.

```sh
python3 tools/bitnet_i2s.py ggml-model-i2_s.gguf bitnet-chat.gguf
1bit serve -m "$PWD/bitnet-chat.gguf" --device cpu --ctx-size 512 --llama-server "$PWD/build/bin/llama-server"
```

The importer accepts only the original SHA-256 identified in the worker
example because GGUF type 36 has incompatible layouts. It requires a new
destination and about 1.21 GB free. It preserves ternary codes, rounds
each FP32 scale to FP16 and repeats it per 256 weights. It also sets the
BPE pre-tokenizer, chat template and end-of-turn ID 128009 for 2B4T.

### Reproducing the 2B4T CPU check

We compared the native F16 output against the fork's Python converter on
Microsoft's BF16 revision `276681394656abdadb8e80e5b2c3db5e5d7fcaff`.
All 332 tensors matched element for element, including the tied embedding.
The tokenizer fields matched, including end-of-turn ID 128009.

For a short accuracy check we used the WikiText-2 test file with SHA-256
`173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`.
Run the following with a gated ReLU² build of llama-perplexity.

```sh
for model in bitnet-f16.gguf bitnet-chat.gguf; do
    llama-perplexity -t 4 -ngl 0 -c 512 --chunks 17 -f wiki.test.raw -m "$model"
done
```

The F16 result was 16.7317 ± 0.7565 and the imported TQ2_0 result was
16.7173 ± 0.7552. This short CPU test does not establish a quality
difference between the formats or measure GPU worker accuracy.
