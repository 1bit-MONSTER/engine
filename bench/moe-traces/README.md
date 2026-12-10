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
# MoE expert-route traces

Two decode traces for the expert-cache bench (`1bit moe-cache`, `moe/cache_bench.cpp`, and
[tools/moe_grid.sh](../../tools/moe_grid.sh), engine#4103). Each line is one layer's routing for one step:

    step <TAB> layer <TAB> kind <TAB> e1,e2,… [<TAB> p1,… [<TAB> q1,…]]

`kind` is `P` for a prompt token (a whole prompt batch is one step) or `D` for a decoded token (one step each), in
execution order. `p…` is the gate-ahead prediction for that layer (2 × top-k, best first) from layer *l+1*'s router
applied to layer *l*'s output, and `q…` the same from two layers back — what an engine can compute while the next layer's
attention runs. Recorded by `tools/moe_trace.cpp`; replayed by `1bit moe-cache --trace`.

## What these are

| | |
|---|---|
| model | `Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf` — a *different* 30B-A3B checkpoint from the published traces |
| geometry | `qwen3moe`, 48 layers × 128 experts, 8 active (the geometry `#4103`'s published table uses) |
| prompt | `trace-code`: "Write a Python function that merges two sorted lists…"; `trace-chat`: a two-person weekend-trip question |
| length | 19 / 26 prompt tokens, then 192 decoded tokens each |
| recorded | 2026-12-10 on strixhalo, `MOE_NGL=0 MOE_CPU_EXPS=1 MOE_CTX=2048 MOE_BATCH=512`, 11.5 tok/s |

They exist because the traces the analysis issues cite (`briefs/depsec-artifacts/trace-{code,chat}-192.tsv`) were on one
machine only, so no other box could reproduce a cache measurement. These are a **second checkpoint**, not those bytes:
absolute tok/s and hit rates are not comparable with the published table, the *paired* ratios (an arm against another arm
on the same trace, same session) are what they are for.

## Reproduce a recording

```
g++ -std=c++17 -O2 -DMOE_HAVE_LAZY -I<llama.cpp>/include -I<llama.cpp>/ggml/include tools/moe_trace.cpp \
    -L<llama.cpp>/build/bin -lllama -lggml -lggml-base -Wl,-rpath,<llama.cpp>/build/bin -o moe_trace
MOE_CPU_EXPS=1 MOE_NGL=0 ./moe_trace <model.gguf> prompt.txt 192 trace.tsv
```
