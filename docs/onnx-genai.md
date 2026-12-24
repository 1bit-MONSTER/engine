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
# ORT GenAI packages: repack int4/int8 ONNX models into our GGUF (engine#3859)

Hugging Face carries a second text-generation layout beside safetensors: an **ORT GenAI package** —
`genai_config.json` naming a decoder graph, `model.onnx` (+ `model.onnx.data` when the weights are
external), tokenizer files, and quantised projections as `MatMulNBits` nodes whose weight, scales
and zero points are plain initializers. `onnx-community/*-ONNX` and `amd/*-onnx-*` are this shape
(2,884 repos, 281 tagged `onnxruntime-genai`).

> **Below this engine's 95 % same-top-1 bar against F32 (engine#3859, measured 2026-12-19).** On the
> recorded `Qwen3-0.6B-ONNX` package the repack scores **67.941 % ± 0.731 %** against the model's F32
> reference with its config `rope_theta = 1000000`, and **85.588 % ± 0.550 %** against the same F32
> with the package graph's baked `rope.freq_base = 10000` (registry-standard 16 × 512 CPU window,
> 4,080 scored positions, `wiki.test.raw` sha256 `173c87a5…`; both more than 1.5 points below 95, so no
> 80-chunk escalation). The 95.196 % ± 0.670 % ORT-CPU-EP row below is the repack's own error against
> the same package weights, not the route's accuracy against F32.

`1bit onnx-info <dir>` reads one and prints the plan for turning it into our GGUF route: every
quantised weight with the tensor it becomes, every tensor copied unchanged, and every weight it
cannot express **refused by name**. Nothing is written and no device is opened — and, unlike
[onnx.md](onnx.md), nothing here links ONNX Runtime: the graph is read by the engine's own protobuf
reader.

## Running it

    $ 1bit onnx-info onnxruntime/cpu_and_mobile/cpu-int4-kld-block-128
    onebit onnx-info
      dir      : onnxruntime/cpu_and_mobile/cpu-int4-kld-block-128
      arch     : qwen3 (Qwen3ForCausalLM)
      graph    : model.onnx (500.3 MB), 707 initializers, 197 quantised weights
      shape    : 28 layers, hidden 1024, 16 heads (8 kv), head_dim 128, vocab 151936
      quant    : 4-bit block 128, 8-bit block 128
      plan     : 310 tensors, FLOAT 113 (0.2 MB), Q4_1 92 (137.5 MB), Q8_0 105 (370.1 MB) -> 507.9 MB
      on disk  : 479.7 MB of quantised weights today
      tied     : output.weight <- model.embed_tokens.qweight (no second copy is written)
      ignored  : 4 initializers nothing needs (--verbose lists them)
      refusals : none

That is `onnx-community/Qwen3-0.6B-ONNX`, measured 2026-12-10. The exit code is 0 when nothing was
refused and 1 when the listing carries a refusal, so a script can gate on it. `--verbose` lists every
weight, every tensor copied unchanged and every ignored initializer.

## Where each number comes from

- **The graph** — `parse_onnx_graph()` (`npu/onnx_graph.h`, engine#1931), the same reader the audio
  path uses. Nodes in graph order, initializers with dtype/dims and either inline `raw_data` or
  `external_data` (`location`, `offset`, `length`).
- **The decode plan** — `decode_matmulnbits()` (`npu/pack_import.h`, engine#1503) already turns a
  `MatMulNBits` weight into `(codes, scale, zero)` per 32-column group for `1bit npu-pack`, and it is
  parameterised by the block. Int4 asym blocks of 32 or more go to **Q4_1** exactly — one `(d, m)`
  pair per 32 values, the ONNX code kept as the byte it is (engine#3858's rule). An int8 weight has
  no exact ggml twin in this writer, so it plans for **Q8_0**, which is a requantisation the write
  will have to measure and report rather than claim.
- **The names** — the ONNX export does not spell a tensor the way the checkpoint does, and the
  HF→GGUF table (engine#3857, `app/hf2gguf.cpp`) keys on the checkpoint's spelling. The rewrites are
  mechanical and few:

  | in the graph | the checkpoint's name | GGUF |
  |---|---|---|
  | `model.layers.0.attn.q_proj.MatMulNBits.qweight` | `model.layers.0.self_attn.q_proj.weight` | `blk.0.attn_q.weight` |
  | `model.layers.0.attn.q_norm.layernorm.weight` | `model.layers.0.self_attn.q_norm.weight` | `blk.0.attn_q_norm.weight` |
  | `model.layers.28.final_norm_layernorm.weight` | `model.norm.weight` | `output_norm.weight` |
  | `model.embed_tokens.qweight` | `model.embed_tokens.weight` | `token_embd.weight` |

  The last row of the block stack is numbered as one more block (`28` of 28), which is why the count
  from `genai_config.json` is what resolves it. A name the table cannot reach is a refusal naming
  both spellings, never a tensor written under a guessed name.

- **Higher-precision packages (engine#3859, Starling fp32 / xiaoyao fp16)** — an ORT GenAI export
  built with `MatMul` instead of `MatMulNBits` carries plain `FLOAT`/`FLOAT16` initializers named
  `<proj>.MatMul.weight`: the `.MatMul.weight` suffix is stripped and the tensors are passed through
  as `F32`/`F16` (no quantisation). The graph stores `[K, N]` row-major while ggml stores
  `[ne0=K, ne1=N]` with N rows of K, so the repack transposes; a fused `attn.qkv_proj` is split into
  `blk.<n>.attn_q/k/v.weight` by the package geometry (`q = heads*head_dim`, `k/v = kv_heads*head_dim`);
  and a `lm_head.MatMul.weight` used by `Transpose->Gather` for the embedding is written once as
  `token_embd.weight` (tied output, no second copy). These packages often omit `config.json`: the
  GGUF metadata is synthesized from `genai_config.json` and the graph weights (including
  `intermediate_size` from the gate/up shape and the token ids from `genai_config.json`), and the
  external `model.onnx.data` is read for `cos_cache` to fit the RoPE theta.

## What is refused, and why

Refusals are per weight and by name; the rest of the listing still resolves, because one bad
projection must not hide the other 196.

| refused | because |
|---|---|
| a weight that is the output of a node (`Mul`, `DequantizeLinear`, …) | the repack copies initializers. The one exception is a `Reshape` of an initializer, which is how a **tied head** is expressed: `lm_head` reads `Reshape(embed_tokens.qweight)`, so the output weight is the embedding's bytes. llama.cpp ties output to `token_embd` the same way, and the listing says so instead of planning a second copy |
| `bits` other than 4 or 8 | this layout's block quants are those two |
| `block_size` other than 16/32/64/128/256 | not a MatMulNBits block |
| a code blob whose bytes disagree with N × K, or scales/qzeros that disagree with it | the arithmetic is stated twice (dims and node attributes) and a disagreement is a padded or truncated blob, not a weight |
| K not a whole number of 32-wide ggml blocks, or a 4-bit block that does not divide 32 | no ggml type holds it without re-rounding two groups into one |

A tensor that is neither consumed by a quantised weight nor mappable is listed as **ignored** — the
export's `cos_cache`/`sin_cache` rope tables, the tied head's shape constant — so a constant that
mattered is never silently dropped.

## Repacking it

    $ 1bit onnx2gguf onnxruntime/cpu_and_mobile/cpu-int4-kld-block-128 --out qwen3-0.6b-int4.gguf
    1bit onnx2gguf: ... -> qwen3-0.6b-int4.gguf (310 tensors, 507.9 MB, qwen3)
      Q4_1 92 weight(s), codes kept (the only rounding is the f16 (d, m) pair)
      Q8_0 105 weight(s): 7963104 of 11415552 blocks keep every code (d = s), 3452448 re-quantised
                         (d = amax/127), worst |dn| / max|w| 3.94e-03

A 4-bit weight goes to **Q4_1** and keeps its codes. `MatMulNBits` stores `w = (code - zp) * s` for a
block of `block_size` columns; ggml's Q4_1 stores `w = d * q + m` for 32 at a time. With `d = s` and
`m = -zp * s`, `q` is the ONNX code — the decode is exact and the only rounding is storing the pair
as f16. The nibble order matters and is a fact about each format, not a choice: ONNX writes column
`2i` in the low nibble of byte `i`, and ggml's Q4_1 writes element `t` in the low nibble of byte `t`
and element `t + 16` in the high one (`dequantize_row_q4_1`). Writing two consecutive elements per
byte — the Q4_0 order — loads and produces a plausible, wrong model.

An 8-bit weight goes to **Q8_0** at block 32. Q8_0 is `w = d * q` with an int8 `q` and no zero
point, so a block keeps every ONNX code (`d = s`, `q = code - zp`) exactly while those offsets fit an
int8. In this export they often do not: the int8 blocks carry `zp` from 0 to 255, so `code - zp`
reaches ±255. Those blocks are re-quantised to the block's own `amax / 127` — what llama.cpp's
quantizer would do to the same values — and the count above says how much of the file that is
(69.7 % of blocks are a pure code copy).

The whole file is then checked against the package's own numbers, tensor by tensor, by decoding it
back (`gguf` blocks → f32) and comparing with `(code - zp) * s` from the `.onnx`:

```
  blk.0.attn_q.weight    Q4_1 2048x1024  max|d| 2.441e-04  rel 3.71e-04  cos 1.000025630
  blk.0.attn_v.weight    Q8_0 1024x1024  max|d| 6.332e-04  rel 3.66e-03  cos 0.999997318
  blk.7.ffn_gate.weight  Q8_0 3072x1024  max|d| 1.274e-03  rel 3.85e-03  cos 0.999987841
  blk.20.ffn_down.weight Q8_0 1024x3072  max|d| 1.961e-03  rel 3.67e-03  cos 0.999983251
```

The Q4_1 rows deviate by the f16 storage of `(d, m)` alone; the Q8_0 rows by that export's own
`zp`-does-not-fit blocks.

### The rotary base: config.json is right, this export's cache is wrong

The export bakes its RoPE tables as `cos_cache`/`sin_cache` initializers built at theta **10000**,
while its `config.json` declares `rope_theta: 1000000`. For Qwen3-0.6B **the config is the model**:
`Qwen/Qwen3-0.6B`'s `config.json` declares `rope_theta: 1000000`, and the official
`Qwen/Qwen3-0.6B-GGUF` Q8_0 file carries `qwen3.rope.freq_base = 1000000`
(`9465e63a…`, revision `23749fefcc72…`). The graph's cache fits 10000 (Pearson r = 1.000000 against
cos(p * 1e4^(-2i/d)); the same fit at 1e6 gives r = 0.17), so the **ONNX export baked the wrong rotary
base**; attention on the package differs from the checkpoint from the first long position. `1bit
npu-pack`'s cache-wins rule (engine#2561, `rope_cache_best_theta`) keeps the repack faithful to what
the package actually computes (the same thing the ORT CPU EP computes), and `onnx-info` says which
source won:

```
  rope     : theta 10000 from the graph's cos_cache (config.json disagrees: attention depends on this)
```

That keeps the repack internally consistent; it does not make the export right. This is an upstream
package defect recorded on engine#3859, not one the engine repairs (and the reason the package is not
the same model as `Qwen/Qwen3-0.6B`).

### Accuracy, measured

Two questions, two measurements (`llama-perplexity`, CPU, no device):

| compared with | same top 1 | what it measures |
|---|---|---|
| the **ORT CPU EP on the same package** | **95.196 % ± 0.670** | the repack itself: same weights, same numbers. 1020 scored tokens, KLD 1e-6 |
| **F32 reference, model config `rope_theta = 1000000`** (`Qwen/Qwen3-0.6B` → F32) | **67.941 % ± 0.731** | **the route vs the model; below the 95 % bar** — registry-standard 16 × 512 CPU window, 4,080 positions, KLD 0.408024; includes the package's int4/int8 loss and its wrong baked rope base |
| **the same F32 with `qwen3.rope.freq_base = 10000`** (the graph's baked base) | **85.588 % ± 0.550** | **below the 95 % bar** — same window, KLD 0.073774; isolates the package's quantisation loss with the graph's rope base |
| `Qwen/Qwen3-0.6B-GGUF` Q8_0 (the checkpoint) | 72.647 % ± 1.396 | earlier 1020-token row: checkpoint mismatch incl. rope |
| the same reference with `qwen3.rope.freq_base` set to 10000 | 85.882 % ± 1.091 | earlier row, rotary base isolated |

The ORT-CPU-EP row is the one this repack owns: it is the repack's own error against the package, not
the route's accuracy against F32. **The route as shipped is below this engine's 95 % same-top-1 bar
against F32** on the recorded package: **67.941 %** against the model's F32 (config rope base) and
**85.588 %** against F32 with the graph's baked rope base; both are >1.5 points below 95, so no
80-chunk extension was needed. The two F32 rows are the registry-standard 16 × 512 CPU measurement
posted on engine#3859 (same token stream, `tokens_equal=True`); the remaining gap is the int4/int8
quantisation the package already carried plus the export's wrong rope base.

The int8 half has a choice. `--int8 q8_0` (the default) writes Q8_0 at block 32: exact wherever
`code - zero` fits an int8, re-quantised to the block's own amax/127 elsewhere — in this export most
blocks do not fit (its `zp` runs 20..243), which costs that Q8_0 step. `--int8 f16` stores those tensors
as f16 instead: exact to the half-precision bound, and 88 % bigger (881 MB against 538 MB). The 95.196 %
above is the default; the accuracy difference between the two, measured over 48 greedy positions against
the ORT CPU EP, was inside the noise of near-ties (75.0 % vs 77.1 % on that small sample).

## Cost, stated plainly

Q4_1 stores 32 values in 20 bytes (0.625 B/value) against the package's 0.5, and Q8_0 stores 32 in
34; on the package above that is 507.9 MB planned against 479.7 MB of quantised weights on disk. The
25 % on the int4 half is what "keep the codes, do not re-round" costs. The exact alternatives —
Q4_0 for a zero-point-less weight, a K-quant for a 256-block one — are the write's decision to make,
with the same numbers printed here.

## `serve` picks it up

    $ 1bit serve -m onnxruntime/cpu_and_mobile/cpu-int4-kld-block-128
    1bit serve: template sha256=... (cpu-int4-kld-block-128)
      Q4_1 92 weight(s), codes kept (the only rounding is the f16 (d, m) pair)
      Q8_0 105 weight(s): 7963104 of 11415552 blocks keep every code ...
    1bit serve: repacking the ORT GenAI package cpu-int4-kld-block-128 once (sha b1c37fe59ef4)
                -> ~/.cache/1bit/q4nx/genai-packs/b1c37fe.../model.gguf (on the next start it is reused)
    1bit serve: memory: need 1.44 GiB ... model on cpu (/opt/1bit-llama/llama-server)

A package directory is a GGUF waiting to be made, so `serve` runs `onnx2gguf` itself, **once**: the entry
lands in the same model cache as everything else, keyed by the package's content hash
(`~/.cache/1bit/q4nx/genai-packs/<sha>/model.gguf`), a second start prints `is already repacked (sha …)` and
reuses it, and the cache's own bound and LRU sweep cover it like any other entry. A repack that throws caches
nothing — the write goes to `<sha>.tmp.<pid>` and is renamed into place — and the directory route that follows
is the ordinary GGUF one (`--device hrx` or `cpu`; `--device npu` is not a GGUF route), which is why the
package cannot be served by pointing the NPU loader at it.

The detection is deliberately exclusive of the OGA packs (#3860): a directory carrying compiled
`dd_metastate_*` programs at its root or one directory down (the 1.8 layouts keep them in `decoder/`), or a
1.8 hybrid pack's `model.bin` with no Token `.fconst` (`app/oga_pack.h`), is `1bit npu-pack`'s, and those are
what `serve` must not repack (engine#3861). `--device npu` with a package is refused before anything is read,
because the repack would make a GGUF only to be thrown away by the route check — and it would sweep the model
cache doing it.

The whole route is inside `-DONEBIT_NPU_HOST`: a build without it has neither `1bit onnx-info` nor this repack, so
`serve -m <package>` there is a directory it does not recognise rather than a feature that is broken.

## Status

Both halves are in and covered on any runner: `tests/onnx_genai_test.cpp` (the read: names, plan types
and byte counts, the tied head, each refusal, and the rotary base taken from the cache) and
`tests/onnx_repack_test.cpp` (the write: the fixture package repacked into a GGUF, read back out of that
GGUF and checked against the package's own arithmetic — Q4_1's `(d, m)`, Q8_0's code offsets, the
re-quantised arm, and a computed weight writing nothing at all). A real package can be added to the read
arm with `-DONEBIT_ONNX_GENAI=<dir>`.

Nothing on this path links ONNX Runtime, opens a device, or runs on one. `1bit ort-run` (docs/onnx.md)
still exists for running a graph *on* ONNX Runtime; this path only ever reads one.
