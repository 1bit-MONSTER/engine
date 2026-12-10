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
chunk (`third_party/llama.cpp/tools/perplexity/perplexity.cpp:1739`), so one 512-token chunk scores
255 tokens, not 511.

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
