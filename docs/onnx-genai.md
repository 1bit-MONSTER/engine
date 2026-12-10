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
# ORT GenAI packages: read the graph, plan the repack (engine#3859)

Hugging Face carries a second text-generation layout beside safetensors: an **ORT GenAI package** —
`genai_config.json` naming a decoder graph, `model.onnx` (+ `model.onnx.data` when the weights are
external), tokenizer files, and quantised projections as `MatMulNBits` nodes whose weight, scales
and zero points are plain initializers. `onnx-community/*-ONNX` and `amd/*-onnx-*` are this shape
(2,884 repos, 281 tagged `onnxruntime-genai`).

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

## Cost, stated plainly

Q4_1 stores 32 values in 20 bytes (0.625 B/value) against the package's 0.5, and Q8_0 stores 32 in
34; on the package above that is 507.9 MB planned against 479.7 MB of quantised weights on disk. The
25 % on the int4 half is what "keep the codes, do not re-round" costs. The exact alternatives —
Q4_0 for a zero-point-less weight, a K-quant for a 256-block one — are the write's decision to make,
with the same numbers printed here.

## Status

The read is done and covered by `tests/onnx_genai_test.cpp` (a hand-built package in a temp
directory, on any runner: names, plan types and byte counts, the tied head, and each refusal) plus an
optional arm over a real package (`ONEBIT_ONNX_GENAI`). What is not written yet is the GGUF itself:
the writer lives in `app/hf2gguf.cpp` behind `1bit convert-hf`, whose source is a safetensors
checkpoint, so `onnx2gguf` is the next slice — the plan this command prints is exactly what it will
stream. Nothing on this path links ONNX Runtime, opens a device, or claims a top-1 agreement yet: the
same-top-1 check against the ORT CPU EP is part of that next slice, not of this one.
