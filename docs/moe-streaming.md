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

# MoE streaming from NVMe

The goal: run mixture-of-experts models larger than Strix Halo's 128 GB. Only the experts a
token routes to are needed. The hot ones stay in RAM, and the rest come from the NVMe drive
as the router asks for them. The work splits three ways:
- the dense layers (attention, shared experts, embeddings) on the GPU (HRX; Vulkan in the
  measurements below);
- the routed experts wherever they run fastest: NPU (native int8 x int4) or GPU;
- the NVMe feeding the cache.

This page holds the measurements, the expert cache (`moe/`, `1bit moe-cache`), streaming in
decode (`1bit serve --moe-slots`) and the
tools that produced them (`tools/moe_trace.cpp`, `moe_policy.cpp`, `moe_expert_bench.cpp`).

**Status (v2026.52).** `--moe-slots` is kept: the option, its
`--moe-subst` / `--moe-prefetch` / `--moe-predict` companions and serve's code for them stay. The
streamer now lives in the HRX llama.cpp fork (fork #764, ported together with Qwen3.8-Flash-Next
(`qwen4exp`); the DL build fix is fork #767), and HRX source builds define
`ONEBIT_MOE_STREAMING_HRX` and run it in the embedded server and the child on HRX0. Builds without
it (binary drop, non-HRX) refuse `--moe-slots` with "not available in this build". `--moe-slots`
works only with `--device hrx` and is **opt-in** for v2026.52: default off, no recipe or `auto`
route enables it, and only an explicit `--moe-slots` activates streaming.

**Why opt-in (HRX fused-kernel cost).** The streamed HRX graph loses two fused kernels (`o_proj`
and `routed_ffn`): `llama-bench -p1 -n128 -r3` on HRX0 measures default **80.28 ± 0.31 tok/s** vs
both fused kernels off **60.51 ± 0.69 tok/s** = **-24.6 %** (non-overlapping samples; `o_proj` alone
~-1.2 %, samples overlap). Under 512-slot NVMe streaming (~2.4 tok/s, disk-bound) the loss is hidden;
it matters at large slots or fast storage. Keeping the fused kernels on the streamed path is a
follow-up row after v2026.52. The streamer's expert pin/prefetch control ops are CPU
`GGML_OP_CUSTOM` nodes, so an explicit `--moe-slots` runs with HRX strict placement off by default
(`--strict-device` still asks for strict and refuses those nodes). The `moe/` library and
`1bit moe-cache` are unaffected. The measurements below were taken on Vulkan0 before the removal
and are kept as the record.

## What one token needs

Qwen3.8-Flash-Next (`qwen4exp`) UD-Q4_K_XL, from its GGUF metadata:

| | |
|---|---|
| layers | 48 |
| experts per layer / routed per token | 512 / 10 (+ 1 shared) |
| routed expert weights | 71.7 GiB, 3.06 MiB per expert per layer |
| per-layer token embeddings | 26.8 GiB (llama.cpp's `--lazy-mode` already reads their rows on demand) |
| everything else | 4.9 GiB |

A token reads 48 × 10 × 3.06 MiB = 1.47 GB of routed experts. The shared weights stay
resident.

## The drive

Strix Halo's NVMe (YMTC PC41Q 2 TB), `O_DIRECT` reads from a model file:

| read | throughput |
|---|---|
| sequential, 16 MiB | 4.91 GB/s |
| random, 3 MiB (one expert), one at a time | 3.62 GB/s (0.87 ms each) |
| random, 3 MiB, 8 in flight | 3.87 GB/s |

With nothing cached, 1.47 GB per token at about 3.7 GB/s caps decode at about 2.5 tok/s. So
the cache decides the speed.

On 2026-09-26, with other tenants active (load average 6-9), the same drive gave 1.2-4.2
GB/s for random 1-3 MiB reads, 8 in flight, depending on the moment. Every measurement below
that reads the drive carries that spread.

## How often experts repeat

`tools/moe_trace.cpp` records each token's routed experts per layer, then replays them
through an LRU cache per layer. The cache is warmed by the prompt, and the hit rate counts
decode tokens only. Greedy decode, 300 tokens (Qwen3.6: 400), on Vulkan:

| experts cached per layer | Flash-Next, prose | Flash-Next, code | Qwen3.6-35B-A3B, code (of 256) |
|---|---|---|---|
| 64 | 68.1% | 69.6% | 82.5% |
| 128 | 85.7% | 84.5% | 93.8% |
| 192 | 92.2% | 91.4% | 97.4% |
| 256 | 94.5% | 94.5% | all |
| 384 | 96.5% | 97.7% | |

For Flash-Next, the per-token read from the drive and the ceiling that sets are:

| cache | RAM for experts | misses | read per token | NVMe ceiling |
|---|---|---|---|---|
| 128 / layer | 18.4 GiB | ~15% | ~0.22 GB | ~17 tok/s |
| 192 / layer | 27.5 GiB | ~8% | ~0.12 GB | ~31 tok/s |
| 256 / layer | 36.7 GiB | ~5.5% | ~0.08 GB | ~46 tok/s |

These are ceilings from the drive alone, before compute, and from two prompts. The next
sections add traces, compare policies and measure the real cache.

## More traces: three families, three kinds of use

`tools/moe_trace.cpp --chat` runs a conversation through the model's chat template and
records every token's routed experts per layer. Prompt and decoded tokens are marked
separately. All traces use greedy decoding on Vulkan with the engine's llama.cpp pin
(2026-09-25), in three shapes:
- **code:** one coding request, then 400 tokens;
- **chat:** six user turns on unrelated topics, up to 256 reply tokens each;
- **long:** about 30,000 tokens of the engine's own docs, a question, then 400 tokens.

| model | family | layers | experts / routed |
|---|---|---|---|
| Qwen3-Coder-30B-A3B Q4_K_M | qwen3moe | 48 | 128 / 8 |
| Qwen3.6-35B-A3B UD-Q5_K_XL | qwen35moe (DeltaNet hybrid) | 40 | 256 / 8 |
| GLM-4.7-Flash Q4_K_M | deepseek2 (MLA, sigmoid router) | 47 (46 MoE) | 64 / 4 + shared |

`tools/moe_policy.cpp` replays a trace through several cache policies. Prompt tokens warm
the cache, and only decode tokens count.
- **lru, lfu, slru:** one cache per layer (slru is segmented: 20% probation).
- **g-lru, g-lfu:** one budget shared by all layers (g-lfu halves its counts every 64 tokens).
- **opt:** Belady's policy, which evicts the expert used furthest in the future. It needs
  the future, so it is the bound.

Decode hit rate with a cache of a quarter and of half of each layer's experts:

| trace | cache / layer | lru | lfu | slru | g-lru | g-lfu | opt |
|---|---|---|---|---|---|---|---|
| Coder-30B code | 32 of 128 | 68.4 | 65.6 | 66.9 | 68.2 | 68.1 | 83.5 |
| | 64 | 87.8 | 88.5 | 88.1 | 89.3 | 90.4 | 94.9 |
| Coder-30B chat | 32 | 85.2 | 73.3 | 85.7 | 86.2 | 83.9 | 93.0 |
| | 64 | 95.8 | 92.8 | 96.2 | 96.5 | 96.2 | 98.6 |
| Coder-30B long | 32 | 80.3 | 81.4 | 81.1 | 81.3 | 82.0 | 90.8 |
| | 64 | 95.0 | 95.6 | 95.3 | 96.3 | 96.5 | 98.3 |
| Qwen3.6-35B code | 64 of 256 | 80.5 | 78.7 | 80.8 | 82.0 | 81.1 | 91.0 |
| | 128 | 92.6 | 92.2 | 91.3 | 94.0 | 94.1 | 97.1 |
| Qwen3.6-35B chat | 64 | 79.9 | 66.1 | 80.3 | 80.5 | 78.1 | 90.8 |
| | 128 | 91.7 | 88.5 | 92.2 | 93.1 | 93.6 | 97.7 |
| Qwen3.6-35B long | 64 | 79.0 | 77.4 | 80.5 | 79.2 | 79.1 | 89.5 |
| | 128 | 92.4 | 92.6 | 92.8 | 94.2 | 93.8 | 96.8 |
| GLM-4.7-Flash code | 16 of 64 | 63.7 | 62.3 | 63.1 | 64.0 | 65.2 | 80.1 |
| | 32 | 83.7 | 84.1 | 83.2 | 85.1 | 86.5 | 92.9 |
| GLM-4.7-Flash chat | 16 | 65.0 | 52.6 | 65.0 | 65.8 | 63.5 | 81.6 |
| | 32 | 85.2 | 80.0 | 85.6 | 87.1 | 86.6 | 94.1 |
| GLM-4.7-Flash long | 16 | 59.7 | 61.0 | 60.2 | 60.2 | 63.0 | 78.2 |
| | 32 | 81.2 | 83.9 | 83.4 | 82.5 | 85.1 | 92.5 |

What the traces show:
- **One budget shared across layers** (g-lru) is the best simple policy, or within a point
  of it, on every trace. Some layers need more slots than others, and a shared budget gives
  them those slots.
- **LFU fails on chat.** A new topic makes last topic's counts stale: Coder chat at 32 per
  layer is 73.3% against 85.2% for LRU, and Qwen3.6 chat at 64 is 66.1% against 79.9%.
  Frequency with decay (g-lfu) recovers most of it, and is marginally the best on long
  context and at half-size caches.
- **Chat and long context repeat experts more than a single request.** Coder at 32 per
  layer: code 68%, long 80%, chat 85%.
- **The bound is 5-16 points higher** at quarter-size caches, so a smarter policy still has
  room. The traces are kept, so any policy can be tried on the same data.

### Classic policies don't close the gap

Three scan- and frequency-aware policies from storage caching, each over the shared budget
(`tools/moe_policy.cpp`): ARC (adapts between a recency and a frequency list, with ghost
lists), LRU-2 (evicts the expert whose second-to-last use is oldest), and W-TinyLFU as in
Caffeine (a 1% or 10% LRU window; an expert leaving it enters the main cache only if it was
used more often than the main cache's victim). Decode hit rate:

| trace | cache / layer | g-lru | g-arc | g-lru2 | g-tlfu 1% | g-tlfu 10% | opt |
|---|---|---|---|---|---|---|---|
| Coder-30B code | 16 | 48.8 | 49.2 | 47.9 | 46.6 | 44.6 | 68.8 |
| | 32 | 68.2 | 67.2 | 66.6 | 65.8 | 65.8 | 83.5 |
| Coder-30B long | 16 | 56.9 | 57.8 | 59.0 | 58.0 | 55.1 | 76.5 |
| Flash-Next chat | 32 | 55.4 | 55.0 | 51.9 | 44.4 | 42.6 | 72.8 |
| Flash-Next code | 16 | 39.6 | 41.3 | 42.0 | 39.1 | 37.5 | 61.0 |
| Qwen3.6-35B chat | 64 | 80.5 | 80.8 | 80.2 | 67.6 | 75.0 | 90.8 |
| GLM-4.7-Flash long | 32 | 82.5 | 82.5 | 83.8 | 82.6 | 84.5 | 92.5 |

Across all 12 traces at 16, 32 and 64 per layer, none is more than 2.4 points above the
shared LRU, and W-TinyLFU is up to 13 points below it (Qwen3.6 chat at 64). Routing has little
popularity beyond recency for a frequency filter to use; the missing 7-22 points are in the
future routes, which only a predictor can see.

### Predicting the next layer's experts

A trace also records a gate-ahead prediction for every decoded token. It applies layer l's
router (with layer l's FFN norm, and GLM's selection bias) to the output of layer l-1: the
engine has that vector while layer l's attention runs. The two-ahead prediction does the
same from layer l-2's output, one layer earlier.

| trace | routing predicted (top-k) | misses covered, top-k | two-ahead: predicted | two-ahead: misses covered |
|---|---|---|---|---|
| Coder-30B code / chat / long (32) | 87.3 / 89.9 / 89.1% | 84.0 / 84.1 / 83.0% | 79.8 / 83.9 / 83.4% | 71.4 / 70.3 / 70.0% |
| Qwen3.6-35B code / chat / long (64) | 83.6 / 83.5 / 82.5% | 74.1 / 76.5 / 75.2% | 75.7 / 75.6 / 74.3% | 57.4 / 60.5 / 59.3% |
| GLM-4.7-Flash code / chat / long (16) | 86.2 / 87.5 / 83.1% | 82.2 / 85.2 / 81.1% | 74.2 / 77.1 / 71.2% | 63.1 / 69.0 / 65.1% |

Predicting 2 x top-k covers 93-98% of misses, but reads 5-10 times as many experts that are
never used. Predictors that need only the trace (the previous token's experts,
co-occurrence with the previous layer) cover under 30%.

### The next layer's own block (Flash-Next; untested on device)

The gate-ahead predictor above does not fit Qwen3.8-Flash-Next: its layers keep four 2560-wide
residual streams (hyper-connections), so layer l+1's router input is l+1's own mixer applied to
the residual *after* layer l's MoE, and applying l+1's router to layer l's FFN input mixes
through the wrong weights. The measured result is in "Flash-Next, streamed" below: right about
two times in three, and a loss on a drive that is already the limit.

The predictor that does fit runs layer l+1's own token-mixer block on the current residual,
before layer l's MoE output exists: l+1's PLE injection, its attention or DeltaNet block, its
combine, then its FFN mixer and its router. Only the ranking of the router logits is used, and
more candidates than the layer routes to are kept so the near misses are read too. The output of
the model does not change: the block only decides which experts a prefetch reads, and whatever a
token really routes to is still waited for.

State writes of that speculative pass are suppressed where the exact pass would read them: the
DeltaNet recurrent state and the conv histories are written into scratch tensors, and an
attention successor needs nothing, because the exact block rewrites the same cache cell before
anything reads it. The speculative nodes are also left out of the fused-op manifest, so they
cannot make a fused dispatch claim the wrong tensor.

`--moe-predict off|router|block` (env `ONEBIT_MOE_PREDICT`) selects it, and takes effect with
`--moe-prefetch 1` once the HRX llama.cpp runs the streamer; `router` keeps the cheap
residual-only form for comparison. `ONEBIT_MOE_PREDICT_DEPTH`, `_MARGIN` (read a deeper candidate
only while its logit is within the given distance of the best one), `_MIN`, `_LAYERS` and
`_OUT` (a trace of predictions and the routing that was really used) tune and measure it, and
`ONEBIT_MOE_PREDICT_STATS=1` prints the hit rate per layer when the process exits.

The graph side is `src/onebit-moe-predict.*` plus one hook in the `qwen4exp` graph in the
llama.cpp pin, and it is **untested on device**: the predictor, its readback and the hit-rate
table are built and unit-tested host-side (`tests/test-onebit-moe-predict.cpp`), and the
prefetch consumer (the streamer's in-graph op) is the step that needs the GPU lane.

## The expert cache in the engine

`moe/` holds the cache (Linux only, built into `1bit` as `ONEBIT_MOE`):
- **`gguf_index`** reads a GGUF header, including every shard of a split file, and finds each
  routed expert's bytes: `blk.N.ffn_{gate,up,down}_exps.weight`, one slice per expert.
- **`expert_cache`** keeps experts in pinned slots. One `mmap` region is locked with `mlock`.
  Each list of slots (one per layer, or one per size class) keeps one packed array per part:
  part k of slot i is at `part_off[k] + i * part_bytes[k]`. That is the layout of a ggml expert
  tensor with as many experts as slots, so a GPU can compute on the slots directly.
  `O_DIRECT` reads land in each reader thread's aligned bounce buffer and are copied into place.
  - Misses are read with `O_DIRECT`, straight from the drive into the slot, by a pool of
    reader threads, so several reads are in flight. Demand reads go ahead of prefetches.
  - `acquire(layer, experts)` blocks until the experts are resident and pins them until
    `release`. `prefetch(layer, experts)` only queues reads.
  - Eviction is LRU, over one budget shared by all layers (the replays favour it) or per layer.
  - Slots come in size classes. Unsloth's UD quants use bigger types for some layers' experts,
    so layers are grouped by the byte sizes of their experts' parts, and each group gets its
    own slots (same share of experts per layer). Flash-Next's 9,216 slots pinned 34.4 GiB with
    one slot size and 27.0 GiB with size classes. Packing the parts brings Coder-30B's 1,536
    slots from 4.4 to 4.1 GiB.
- **`1bit moe-cache`** replays a trace through the cache against the real model file, with
  real reads. Compute is simulated per layer:
  1. at the layer's start, the prefetch is issued (lookahead 1: this layer's gate-ahead
     prediction; lookahead 2: the next layer's two-ahead prediction);
  2. attention runs (`--attn-frac` of the layer's compute time);
  3. `acquire` loads the routed experts, stalling on any read still in flight;
  4. the experts compute (the rest of the layer's time).

  It prints the decode rate the drive and cache allow, the stall per token, hits, prefetch
  hits, demand misses, wasted prefetches and bytes read.

  **The placement probe (engine#4000)** runs before that report by default. It times two
  placements of the same slot budget on the trace's own prompt and `--probe-tokens` decode
  steps (default 16, each placement capped at `--probe-budget` ms of timed steps, default 400):
  the plan the command line asked for, and that plan with `--per-layer` flipped. It prints both
  rates and the slot count each placement actually got, then runs the full replay under the
  winner. Because a replay leaves the drive's cache holding the bytes the next one reads, the
  probe first pays one untimed warm-up replay of the same window, then measures each placement
  in both orders (plan then inverse, inverse then plan), totalling steps and seconds: every
  measured run starts from the same one-replay-old cache. The static plan (the command line) is
  the default and the fallback: it is what runs when a placement cannot finish its steps inside
  the budget, when the second order does not fit and the comparison is therefore unpaired, when
  the other placement wins by less than 5 %, or when the probe is off. Five percent is the
  resolution a probe this short has
  (engine#4000's measurements, 2026-12-10: a 16-step probe's own spread is 4 %, and it gets
  every decision under 5 % wrong in at least one trace). The probe replays the warm window
  for each measured run, so a full probe costs one untimed warm-up plus two orders of timed
  steps; raise `--probe-budget` past twice the window's own time to keep a slow model paired,
  pass `--probe-windows N` to cap the paired windows (default 5; below three the probe reports
  one run per arm, unpaired, and keeps the static plan), and pass `--no-placement-probe` when a
  run has to be repeatable.

  `--window N` measures a **prefill** instead of decode: the trace's prompt tokens are replayed
  in windows of `N`, each window demanding its layers' expert union once (the layer-major pass),
  and `--window 1` is the per-token demand the decode path issues. It says whether a layer's
  union fits the cache's slots and the bytes read per prompt token.

### What the cache delivers

`1bit moe-cache` sweep, 2026-09-25/26:
- **Traces:** all nine, 120 decode tokens each, the cache warmed by the last 64 prompt tokens.
- **Compute per token:** the model's Vulkan0 decode rate with every expert resident. That is
  12.1 ms for Coder-30B, 21 ms for Qwen3.6-35B and 14.1 ms for GLM, split half before and half
  after the experts are needed.
- **Box:** Strix Halo was shared, with a load average of 6-9, other tenants' GPU servers, and
  18 GB of their memory swapped out. A run can only be slowed by that, so the table takes the
  better of two runs.
- **Noise:** small caches still vary by up to about 30% between runs, so the table shows the
  operating point that matters, 75% of the experts in RAM.
- **Drive ceiling:** `moe_policy` computes it from the trace alone, with the shared LRU's
  misses at 3.7 GB/s. It is free of noise, and it covers the whole trace, so the cache is
  warmer than in the sweep's 120 tokens.

| decode tok/s, 75% of experts in RAM | trace | no prefetch | gate-ahead | two-ahead | drive ceiling, serial | drive ceiling, overlapped | all resident |
|---|---|---|---|---|---|---|---|
| Coder-30B, 4,608 slots (13.2 GiB) | code | 28.8 | 32.1 | **33.9** | 53.3 | 82.6 | 82.6 |
| | chat | 45.3 | 46.6 | **48.4** | 58.1 | 82.6 | |
| | long | 24.6 | 28.2 | **31.6** | 61.4 | 82.6 | |
| Qwen3.6-35B UD-Q5, 7,680 slots (≈16.5 GiB) | code | 30.3 | **33.2** | 31.8 | 37.4 | 47.6 | 47.6 |
| | chat | 35.3 | 37.4 | **39.3** | 36.5 | 47.6 | |
| | long | 33.4 | 35.8 | **37.6** | 40.0 | 47.6 | |
| GLM-4.7-Flash, 2,208 slots (≈12.6 GiB) | code | 25.6 | 30.2 | **38.3** | 37.9 | 70.9 | 70.9 |
| | chat | 38.6 | 39.6 | **39.6** | 39.3 | 70.9 | |
| | long | 28.7 | 26.8 | **32.9** | 37.3 | 70.9 | |

What the sweep shows:
- **Prefetch pays at a large cache.** Two layers ahead is the best mode, or ties it, on 8 of
  9 traces: 5-50% over no prefetch. It turns demand misses (2.6-6.2%) into prefetch hits
  and leaves 0.7-2.5% of reads on the critical path. It reads 10-50% more bytes, so it only
  pays when the drive has slack.
- **Prefetch hurts at small caches.** At 25-50% of experts in RAM, the drive is the limit.
  Prefetch adds bytes (10-30% of its reads are wasted) and pushes out experts that were still
  needed. Two layers ahead predicts worse but gives a whole layer of lead, while one ahead
  gives only half of a layer's compute, about 0.1 ms: less than one 3 MiB read (0.9 ms).
- **The cache decides the speed.** Coder-30B chat goes from 15-18 tok/s with 25% of experts
  (4.4 GiB) to 45-48 with 75% (13.2 GiB). The all-resident rate (93 tok/s) needs all
  17.3 GiB.
- **Reads come in 3-6 MiB units at 3-3.9 GB/s.** Four to sixteen reads in flight make no
  measurable difference on this drive.

## The three-way split, measured

Each MoE layer runs its attention and shared part (dense), then its routed experts. Batch-1
decode is serial across layers, so a split only pays if the experts' device is faster than
the dense device would be. On Strix Halo every device reads the same LPDDR5X, so the
question is which one reads weights fastest.

**The expert block alone.** `tools/moe_expert_bench.cpp` times one layer's routed experts for
one decode token: gate and up MUL_MAT_ID, SwiGLU, then down. It uses the model's real layer-10
weights and fresh random top-k experts every run (median of 40). The NPU row comes from the
closed-source Qwen3.6-35B NPU route's on-device stage profile (2026-09-24). That route
requantizes to q4_1, and its block includes the shared expert.

| expert block per layer | Vulkan0 | HRX0 | CPU (32 threads) | NPU |
|---|---|---|---|---|
| Coder-30B Q4_K, top-8 (21.2 MB) | 0.137 ms, 155 GB/s | 0.511 ms, 42 GB/s | 0.337 ms, 63 GB/s | |
| Qwen3.6-35B UD-Q5_K_XL, top-8 (18.4 MB) | 0.136 ms, 135 GB/s | 0.432 ms, 43 GB/s | 0.287 ms, 64 GB/s | |
| Qwen3.6-35B Q8_0, top-8 (26.7 MB) | 0.156 ms, 171 GB/s | 0.366 ms, 73 GB/s | 0.322 ms, 83 GB/s | 0.459 ms, 39 GB/s (q4_1 + shared, 17.9 MB) |
| GLM-4.7-Flash Q4_K/Q6_K, top-4 (24.5 MB) | 0.155 ms, 158 GB/s | 0.540 ms, 45 GB/s | 0.369 ms, 66 GB/s | |

HRX0 runs Qwen MoE layers through fused router and FFN dispatches in a real model, so its
standalone number understates it for Qwen. In whole models, HRX0 decodes Coder-30B at 90.5
tok/s against Vulkan0's 92.4.

**Whole models, split both ways.** `llama-bench -fa 1 -n 64 -r 3`, pin 96f6b89. The routed
expert tensors go to a second device with `-ot exps=<device>`, and everything else stays on
the first (`-ts 1/0`):

| decode tok/s | all Vulkan0 | all HRX0 | dense HRX0, experts Vulkan0 | dense Vulkan0, experts HRX0 | dense Vulkan0, experts CPU |
|---|---|---|---|---|---|
| Qwen3-Coder-30B Q4_K_M | **92.4** | 90.5 | fails (#108) | 27.0 | 43.5 |
| Qwen3.6-35B UD-Q5_K_XL | **52.9** | 31.5 | fails (#108) | 25.5 | 30.2 |
| GLM-4.7-Flash Q4_K_M | **71.1** | 22.1 | 25.2 | 25.9 | 36.0 |

Every split loses to one GPU device. Each layer hands its activations to the other device and
back, and the other device reads experts no faster than Vulkan0. The NPU reads experts at
39-45 GB/s (the 35B route's MoE waves run at 80-84% of its ~53-56 GB/s streaming peak).
Vulkan0 reads them at 135-171 GB/s. So for batch-1 decode:
- the experts belong on Vulkan0;
- HRX0 is an alternative for the whole model, not for half of it;
- the NPU is worth using for a second model running at the same time, not for half of this
  one. On 2026-09-24, once both were loaded, the 35B NPU route decoded at 11.0 tok/s (11.1
  solo) while a Vulkan decode ran at about 50. That is roughly 61 tok/s across two
  independent streams, with no visible interference.

Dense on HRX0 with the experts elsewhere fails for Qwen MoE models: HRX's fused Qwen router
assumes the experts are on HRX0 too (#108). GLM, whose sigmoid router is not fused, runs.

## The sweet spot per model

Four axes: quantization (quality against speed), split, cache size (the RAM given to
experts; the rest streams from the drive) and MTP.
- **Quality:** KL divergence of each quant's token distribution from Q8_0's, and how often
  its top token matches, over 40 chunks of 512 tokens (Unsloth's UD quants, measured
  2026-09-24).
- **Speed:** Vulkan0 decode (tg64) and prompt (pp512), `llama-bench -fa 1 -r 3`.
- Quants that are not on the box (the drive has 18 GB free) show sizes and quality only.
  Decode speed does not follow file size closely enough to estimate it: Qwen3.6-35B's Q8_0 is
  39% larger than its UD-Q5_K_XL, yet only 5-10% slower.

**Qwen3-Coder-30B-A3B** (48 layers, 128 experts, top-8)

| quant | GiB | KLD vs Q8_0 | same top token | decode tok/s | prompt tok/s |
|---|---|---|---|---|---|
| UD-Q2_K_XL | 10.98 | 0.113 | 87.1% | not on disk | |
| UD-Q3_K_XL | 12.86 | 0.058 | 90.4% | not on disk | |
| UD-Q4_K_XL | 16.45 | 0.027 | 93.4% | not on disk | |
| Q4_K_M | 17.28 | not measured | | **92.4-93.1** | 1290 |
| UD-Q5_K_XL | 20.25 | 0.012 | 95.6% | 75.3 | 1052 |
| TQ2_0 (ternary) | 7.6 | not measured | | 29.5 (no fast ternary path on Vulkan) | 129 |

**Qwen3.6-35B-A3B** (40 layers, 30 DeltaNet + 10 attention, 256 experts, top-8)

| quant | GiB | KLD vs Q8_0 | same top token | decode tok/s | prompt tok/s |
|---|---|---|---|---|---|
| UD-Q2_K_XL | 11.45 | 0.113 | 85.8% | not on disk | |
| UD-Q3_K_XL | 15.69 | 0.045 | 90.8% | not on disk | |
| UD-Q4_K_XL | 20.82 | 0.014 | 94.6% | not on disk | |
| UD-Q5_K_XL | 24.77 | 0.009 | 95.8% | **52.3-52.9** | 889 |
| Q8_0 | 34.37 | reference | | 47.9-49.8 | 1269 (2026-09-24) |
| NPU route (closed source, q4_1) | | parity vs fp64 | | 16.3-16.5 | ~21 |

**GLM-4.7-Flash** (47 layers, MLA, 64 experts, top-4 + shared): Q4_K_M only, 71.0-71.1 tok/s decode
on Vulkan0 and 22.1-22.4 on HRX0. No other quant is on the box, so there is no quality axis.

**Split:** all on Vulkan0 for every model (see the three-way split). HRX0 is the whole-model
alternative for Coder-30B (90.5 tok/s).

**MTP:** Unsloth ships no MTP head for these three models. Qwen3.8-Flash-Next has one. With
its UD-Q4_K_XL fully resident and the MTP head drafting 3 tokens, Vulkan decodes at 40-49 tok/s
against 25-26 without (2026-09-24, on Unsloth's `qwen4exp/mtp` branch; engine #110 carries the
upstream MTP fix). With MTP, each verification step routes several tokens at once, so a layer
needs the union of their experts. The Flash-Next section below measures what that costs a
streamed cache.

### The picks

On Strix Halo with the whole box, every model here fits in RAM, so the pick is the fastest
quant whose quality is acceptable, all on Vulkan0. When the RAM must be shared (other models
resident, as in a fleet), the cache sets the speed:

| model | whole box | decode tok/s | quality (KLD vs Q8_0) | experts in RAM (75%) + two-ahead prefetch | decode tok/s, measured |
|---|---|---|---|---|---|
| Qwen3-Coder-30B-A3B | Q4_K_M, all on Vulkan0 | 92-93 | UD-Q4_K_XL: 0.027 at a similar size | 13.2 GiB of 17.5 GiB | 32-48 (code 34, chat 48, long 32) |
| Qwen3.6-35B-A3B | **UD-Q5_K_XL**, all on Vulkan0 (faster than Q8_0 at nearly its quality) | 52-53 | 0.009 | ≈16.5 GiB of ≈21.9 GiB | 32-39 |
| GLM-4.7-Flash | Q4_K_M, all on Vulkan0 | 71 | no other quant measured | ≈12.6 GiB of ≈16.8 GiB | 33-40 |
| Qwen3.8-Flash-Next | UD-Q4_K_XL + MTP n = 3, resident on Vulkan (about 77 GiB) | 40-49 | | 27.5 GiB of 71.7 GiB (27.0 GiB pinned) | 7-12 on this drive (ceiling 24-34 at 3.7 GB/s) |

MTP is available only for Flash-Next, and it is worth it both ways: 1.6-1.9 times resident,
and it leaves the drive's reads per token unchanged when streamed.

## Qwen3.8-Flash-Next: the model that needs streaming

Flash-Next UD-Q4_K_XL is 111 GB: 71.7 GiB of routed experts, 26.8 GiB of per-layer token
embeddings and 4.9 GiB of everything else. It has 48 layers of 512 experts, 10 routed per
token, at 3.06 MiB each. With the whole box to itself it fits (about 77 GiB resident, with the
embeddings read lazily). On a box shared with other models it does not.

Traces: `MOE_CPU_EXPS=1` keeps the experts in the memory-mapped file on the CPU, so tracing needs no
free memory for them, with the dense part on Vulkan0 (llama.cpp with `qwen4exp`, e71b805).
Its layers mix four 2560-wide residual streams (hyper-connections), so the gate-ahead
predictor does not apply yet, and these traces carry routes only.

| decode hit rate | cache / layer (GiB) | lru | g-lru | g-lfu | slru | opt |
|---|---|---|---|---|---|---|
| code | 128 (18.4) | 85.9 | 87.5 | 87.1 | 84.2 | 93.3 |
| | 192 (27.5) | 91.7 | 92.8 | 92.5 | 89.4 | 96.9 |
| | 256 (36.7) | 94.5 | 95.1 | 94.3 | 91.4 | 98.9 |
| | 384 (55.1) | 97.5 | 97.6 | 96.9 | 92.6 | 99.8 |
| chat (6 turns) | 128 | 82.6 | 84.1 | 84.0 | 83.8 | 93.2 |
| | 192 | 88.7 | 89.9 | 92.1 | 90.9 | 96.4 |
| | 256 | 91.9 | 92.3 | 94.9 | 94.3 | 97.4 |
| | 384 | 96.8 | 97.2 | 97.5 | 96.8 | 98.4 |

**MTP costs the drive nothing extra.** A verification step routes the draft window, n + 1 = 4
tokens, and advances by the accepted ones (2.2 assumed, from the measured 40-49 against 25-26
tok/s). Replayed through the shared LRU, the reads per generated token are the same with and
without MTP, within 0.5%, at every cache size, because each token's experts are read once
either way. MTP groups them into steps of 2.2 times as many reads, which keeps more reads in
flight. So MTP lowers the compute per token and leaves the drive term unchanged.

Drive ceilings (shared LRU, 3.7 GB/s), compute 38.5 ms per token without MTP (26 tok/s
resident) and 22 ms with it (45.5 tok/s):

| cache / layer | reads per token, code / chat | no MTP, overlapped | MTP, serial | MTP, overlapped |
|---|---|---|---|---|
| 128 (18.4 GiB) | 193 / 244 MB | 19.2 / 15.2 | 13.5 / 11.4 | 19.2 / 15.2 |
| 192 (27.5 GiB) | 110 / 156 MB | 26.0 / 23.7 | 19.3 / 15.6 | 33.5 / 23.7 |
| 256 (36.7 GiB) | 76 / 119 MB | 26.0 / 26.0 | 23.6 / 18.5 | 45.5 / 31.2 |
| 384 (55.1 GiB) | 37 / 43 MB | 26.0 / 26.0 | 31.3 / 29.8 | 45.5 / 45.5 |

**Measured on the drive** (`1bit moe-cache`, chat and long traces, 192 per layer = 9,216
slots: 27.5 GiB of experts in 34.4 GiB of pinned slots. At the time, every slot was sized for
the largest layer's expert. Size classes (below) now pin 27.0 GiB for the same slots):

| mode | compute per token | decode tok/s | stall per token |
|---|---|---|---|
| no prefetch (reads on demand) | 38.5 ms / 22 ms (MTP) | 7.3-7.7 / 8.3-8.8 (2.4 in one later run) | 91-99 ms (412 ms in that run) |
| oracle: every layer's experts queued when a token starts | 38.5 ms / 22 ms | 10.2-11.2 / 10.7-11.5 | 51-71 ms |
| oracle, compute ~0 (the cache's read path alone) | | 8.9-9.8 | 102-112 ms |

This is far below the ceilings above, for two reasons:
- **The drive was slower than its fresh-box figure.** Random 1 MiB reads, 8 in flight, gave
  3.5 GB/s at one point in the session and 1.2-3.2 GB/s later, with the drive at 53 °C (limit 82)
  and the box's load average at 6-9 from other tenants. Paired runs (raw reads, the cache, raw
  reads again) put the cache's read path at the drive's rate of the moment. The cache is not
  the bottleneck.
- **Reads on demand are latency-bound.** A layer misses 1-2 of its 10 experts (3 reads of
  about 1 MiB each: gate, up, down). They go in flight together, then compute waits. At that
  depth each read pays the drive's latency under load. With the oracle, all of a token's reads
  are in flight together: 1.4-4.8 times faster, from the same bytes.

So the design point for Flash-Next is **queue many layers' reads at once**. That needs
predictions several layers ahead: its gate-ahead predictor, then two- and three-ahead. MTP's
bigger steps help the same way, and a quieter drive helps most.

## Running these measurements safely

A model larger than free memory must never be loaded blind. llama.cpp's CPU backend copies
quantized weights into anonymous memory (repacking), so `n_gpu_layers=0` doesn't stream from
the file. On 2026-09-25 that OOM-killed other services on the box. On Strix Halo, GPU
allocations also escape cgroup memory limits. So every big run goes through
`scripts/mem-guard.sh <floor GB> <cmd>`, which kills the run itself when `MemAvailable` falls
below the floor.

## Streaming in the inference path

`1bit serve --moe-slots N` (docs/serve.md) streams the routed experts of each MoE layer from
the model file while it decodes. The llama.cpp fork's streamer (fork PR #764, `1bit/moe-stream`
originally on Vulkan) does the work, driven by environment variables that `serve` sets (`ONEBIT_MOE_FILE`,
`ONEBIT_MOE_SLOTS`; `src/llama-moe-stream.h` lists the rest). The expert tensors load on the
CPU memory-mapped (`-ot exps=CPU --no-host --no-repack --load-mode mmap`), so their pages are
read only when a prompt batch touches them. Batches of up to 8 tokens (decode) use the slots;
prompts keep the mapped path.

All three flags are needed. With `-ot exps=CPU` alone, llama.cpp puts the experts in a pinned
Vulkan host buffer (Coder-30B: 16.9 GiB of RAM); `--no-host` alone gets a CPU repack (12.7
GiB); and this build's default load mode reads the file into memory. With all three, the
experts are a `CPU_Mapped` buffer and the process holds 259 MiB of anonymous memory. `1bit
serve --moe-slots` passes all three. Before 2026-09-26 it passed only `-ot exps=CPU`, so the
streamed runs below also held a full RAM copy of the experts. Decode never used that copy, so
the speeds hold, but the memory saving did not.

- **GPU mode** (the default): each layer's slots live in a Vulkan device buffer the host
  maps, packed as expert tensors. A CPU op pins the batch's experts, reads the misses with
  `O_DIRECT`, and turns their ids into slot indices; the regular MUL_MAT_ID then runs on the
  GPU over the slots. A first version imported pinned host memory instead
  (`buffer_from_host_ptr`); the GPU reads that at about 1 GB/s, and it decoded 0.1-0.3 tok/s.
- **CPU mode** (`ONEBIT_MOE_DEVICE=cpu`): three custom ops (pin, gate/up/SwiGLU, down) on the
  CPU's dot kernels.
- **Correctness** (Qwen3-Coder-30B Q4_K_M, perplexity over 2 x 512 tokens): GPU mode gives
  exactly the all-Vulkan numbers, 21.1029 with 1-token batches and 20.9475 with 4-token
  batches.

Decode speed, Qwen3-Coder-30B-A3B Q4_K_M (48 layers x 128 experts = 6,144; `llama-bench`
`-n 64`, 5 repetitions, warm ones; the first repetition starts from empty slots):

| Setup | tok/s |
|---|---|
| all on Vulkan0 (resident) | 79-91 |
| experts on the CPU (a pinned host copy, see above) | 25-43 |
| streamed, 4,608 slots (75%) | 28-38 (12 cold) |
| streamed, 3,072 slots (50%) | 17-22 |
| streamed, 1,536 slots (25%) | 8-10 |

Through `1bit serve` (a 128-token chat answer, three requests): 18.9, then 28.3 and 27.1 tok/s
at 4,608 slots; 7.1, 6.6 and 6.0 at 1,536. The answers match the resident model's. With the
prefetch moved off the decode path (below), 4,608 slots gives 17.1, then 38.9 and 39.0.

A model that fits in memory decodes fastest resident. Streaming is for the ones that don't:
at a quarter of the experts in memory, Coder-30B still decodes 8-10 tok/s.

### Where streamed decode spends its time

`ONEBIT_MOE_STATS=1` prints, at exit, the time spent in the remap op, the part of it spent
waiting for reads, and the time between one layer's remap and the next (the GPU's work plus
the round trip to the host). Coder-30B, `-n 64 -r 4`, per MoE layer (the numbers include the
cold first repetition):

| Slots, prefetch depth | Warm tok/s | In remap (waiting) | Between remaps | Demand misses |
|---|---|---|---|---|
| 6,144, off | 48-53 | 0.36 ms (0.36) | 0.37 ms | 4.8% (the cold fill) |
| 4,608, off | 42 | 0.41 (0.40) | 0.37 | 5.4% |
| 4,608, 1 | 43.5-43.8 | 0.34 (0.34) | 0.37 | 1.3% (+4.4% prefetched) |
| 4,608, 2 | 43.0-44.8 | 0.30 (0.30) | 0.38 | 1.1% |
| 1,536, off | 9.6-10.5 | 1.59 (1.58) | 0.59 | 22.9% |
| 1,536, 1 | 9.2-10.2 | 1.68 (1.67) | 0.61 | 7.0% (+18.7%) |

- **The round trip caps streamed decode.** 0.37 ms between remaps x 48 layers is 17.6 ms per
  token, about 57 tok/s, against 12.5 ms (80 tok/s) resident. Each layer's routed ids go to the
  host and its slot indices come back before the expert matmuls can run.
- **Prefetch now pays a little.** Its router scoring first ran inside the remap op, scalar, at
  about 0.15 ms per layer: prefetch cost 4,608 slots a third of its speed (28 against 42
  tok/s). A worker thread now scores the next `ONEBIT_MOE_PREFETCH` layers (default 1) off the
  decode path.
- **At 1,536 slots the drive is the limit.** About 88 misses x 2.1 MB per token is 185 MB, and
  at 10 tok/s that is about 2 GB/s through `O_DIRECT` on a drive shared with other tenants. More
  reads in flight (`ONEBIT_MOE_IO` 4 to 32) didn't help, and prefetch trades demand misses for
  wasted reads (80 against 61 GiB over the run). What helps here is reading fewer bytes: a
  better hit rate (item 2 below) or smaller experts.

### Routing that prefers resident experts

Since no eviction policy recovers the misses, the other lever is the router itself. With
`ONEBIT_MOE_SUBST=r` (`1bit serve --moe-subst r`), a streamed layer picks its experts with a CPU
op in place of the top-k: when a chosen expert is not resident, the best resident expert among
the router's next k choices takes its place, if it scores at least r times as high. The
routing weights are then the substitute's own. The op also pins the chosen experts and writes
their slot indices, in place of the remap op, so a layer still syncs with the host once (98
graph splits for Coder-30B with or without it; a first version with separate ops had 194).

Qwen3-Coder-30B Q4_K_M, KL divergence against the all-Vulkan logits (`llama-perplexity
--kl-divergence`, 2 x 512 tokens, batch 1, prefetch on):

| Slots | r | Experts replaced | Drive reads | KLD | Same top token |
|---|---|---|---|---|---|
| 1,536 | off | | 290 GiB | 0 | 100% |
| 1,536 | 0.5 | 5.7% | 232 GiB | 0.012 | 96.7% |
| 1,536 | 0.25 | 6.3% | 227 GiB | 0.031 | 94.7% |
| 1,536 | 0.1 | 6.5% | 226 GiB | 0.060 | 91.4% |
| 3,072 | off | | 79 GiB | 0 | 100% |
| 3,072 | 0.5 | 2.2% | 58 GiB | 0.0076 | 97.3% |
| 3,072 | 0.25 | 2.6% | 55 GiB | 0.016 | 96.1% |
| 3,072 | 0.1 | 2.6% | 55 GiB | 0.028 | 94.7% |

- **r = 0.5 is the setting.** Below it, reads hardly fall further while the divergence doubles
  at each step.
- **What's left is prefetch.** At 1,536 slots, demand misses fall from 6.8% to 1.5% of the
  routed experts. Most of the remaining reads are the gate-ahead prefetch's, and a prefetched
  expert counts as resident.
- **Decode** (`llama-bench -n 64`, warm repetitions, off and 0.5 interleaved over two rounds):
  1,536 slots 8.7-11.9 tok/s against 7.9-10.1, and 3,072 slots 18.9-26.0 against 16.1-21.4.
  On a slower moment of the shared drive, 1,536 slots gave 8.0-12.4 against 6.0-8.7: the
  slower the drive, the more it gains (10-35%). At 4,608 slots, it makes no difference.

### Flash-Next, streamed

Qwen3.8-Flash-Next UD-Q4_K_XL (111 GB: 71.7 GiB of routed experts, 24,576 of them; 26.8 GiB of
per-layer token embeddings) runs with 4.6 GiB on the GPU plus the expert slots. The experts and
the per-layer embedding table stay file-backed (`-ot exps=CPU,per_layer_token_embd=CPU --no-host
--no-repack --load-mode mmap`, which `1bit serve --moe-slots` passes). The gate-ahead prefetch
is off: its predictor does not fit this model's hyper-connections (Next, item 3).

Decode is timed as a batch-1 `llama-perplexity` pass over 512 tokens (every step a decode step).
KL divergence is against the exact streamed run, which equals the model, since streaming is
bit-exact. Exact and substituted runs were interleaved on the shared box:

| Slots (share) | Routing | tok/s | Misses | Read / 512 tokens | KLD | Same top token |
|---|---|---|---|---|---|---|
| 4,608 (19%) | exact | 3.5-3.7 | 22.0% | 157 GiB | 0 | 100% |
| 4,608 | r 0.9 | 4.1 | 18.8% | 134 GiB | 0.028 | 94.5% |
| 4,608 | r 0.5 | 6.8 | 9.0% | 64 GiB | 0.075 | 90.2% |
| 9,216 (38%) | exact | 5.4-6.2 | 9.5% | 68 GiB | 0 | 100% |
| 9,216 | r 0.9 | 6.3-6.5 | 7.9% | 57 GiB | 0.015 | 95.7% |
| 9,216 | r 0.5 | 6.9 | 4.5% | 32 GiB | 0.072 | 86.7% |

(Reads include filling the slots from cold: about 13 GiB at 4,608 slots, 27 GiB at 9,216.)
Perplexity of the exact runs: 11.32.

- **A model larger than the box's free memory decodes at 3.5-6 tok/s exactly**, from 18-32
  GiB of GPU memory in all, instead of the 77 GiB it needs resident (40-49 tok/s with MTP).
- **Substitution costs far more here than on Coder-30B.** At r 0.5 the KL divergence is 0.07
  (Coder: 0.008-0.012): a token spreads over 10 of 512 experts, and a stand-in differs more
  from the expert it replaces. r 0.9 keeps it at 0.015-0.028 for a 5-15% gain. Use r 0.9 or
  none on this model.
- **The drive is the limit.** At 4,608 slots, 4.0 ms per layer goes to waiting for reads
  against 1.7 ms of everything else.

**Prefetch makes it worse.** On Flash-Next, the gate-ahead predictor (router l+1 applied to
layer l's 2560-wide FFN input) is right about two times in three, but every wrong guess costs a
read from a drive that is already the limit. At 4,608 slots, depth 1 took 247 s per pass
against 133 s without (240 against 157 GiB read), and depth 2 took 253 s. Keep
`ONEBIT_MOE_PREFETCH=0` on this model.

**Reads in flight matter more than prefetch.** `ONEBIT_MOE_STATS` times every read. With whole
expert parts (about 1 MiB) and 8 reader threads, a layer's misses make only 6-7 reads, and each
1 MiB `pread` took 4.5-4.8 ms: about 1.8 GB/s, from a drive that gives 3.4 GB/s at that depth
when the box is idle (`rdtest`: 3.2-4.1 GB/s idle, 1.3-2.9 under the other tenants' load).
Reading parts in 256 KiB chunks with 16 threads keeps the queue deep (the streamer's default
since fork PR #23; `ONEBIT_MOE_CHUNK_KB`, `ONEBIT_MOE_IO`):

| Flash-Next, 4,608 slots | s / pass (two rounds) | pread per read |
|---|---|---|
| 8 threads, whole parts | 174, 177 | 4.5-4.8 ms (1 MiB) |
| 16 threads, 256 KiB | 143, 151 | 2.0 ms |
| 16 threads, 512 KiB | 152, 149 | 3.2 ms |
| 32 threads, 256 KiB | 157, 205 | 3.4-4.9 ms |

That is 14-18% faster, with perplexity unchanged in all 8 runs. The rounds ran at load 7-22,
which is why the baseline here is slower than the 133-145 s above. On Coder-30B at 1,536 slots
the change is within the noise (four rounds, 6.7 against 7.0 tok/s).

## Next

0. **Prompts through the slots.** A batch above `ONEBIT_MOE_MAX_BATCH` (8) runs its experts on the
   CPU from the mapped file: Flash-Next prompts went at 0.4-0.8 tok/s through `serve`. Candidates:
   cap llama-server's ubatch at the streamed batch size, or stream larger batches when the
   layer's slots hold all their experts. (Measuring it was interrupted: the Flash-Next files were
   removed from the box on 2026-09-26.)
1. **Fewer host round trips.** The remap per layer caps streamed decode at about 57 tok/s on
   Coder-30B ("Where streamed decode spends its time"). 6,144 slots (every expert) runs
   erratically on the shared box.
2. **A better stand-in than the router's next choice.** On Flash-Next, r 0.5 costs a KL divergence
   of 0.07 ("Flash-Next, streamed"). Candidates: weighing a stand-in by how often it co-occurs
   with the missing expert, or reading only the missing expert's most-weighted rows.
3. **Flash-Next's prediction.** Its layers keep four 2560-wide residual streams
   (hyper-connections), so the predictor needs that model's mixing step before the router. Built
   as the next layer's own block ("The next layer's own block", above); it needs a device run to
   rate it and the streamer to consume it.
4. **The quants not on the box** (UD-Q2/Q3/Q4_K_XL): their decode speed, once there is room
   on the drive.

## The placement table: `tools/moe_placement.py` (engine#1702)

Co-activating experts cluster hard enough that a **per-layer** placement is worth real numbers on this box, measured on
2026-11-09 (engine#1702, routes replayed, no model math changed):

| placement | Qwen3.6 chat | Qwen3.6 code | Flash-Next |
|---|---|---|---|
| co-activation, **per layer** | **46.2 %** | **60.0 %** | **44.0 %** |
| co-activation, one global plan | 4.2 % | 6.9 % | 2.7 % |
| contiguous id split (control) | 0.6 % | 0.5 % | 0.2 % |

(share of decoded tokens whose experts all land on ONE device, i.e. how often a token can skip the wire entirely). The
middle row is why this is per layer and not one permutation for the model.

**Those shares are in-sample, and a consumer will not see them.** Each was scored on the same decode steps the plan was
built from. A placement is fixed in a model while prompts change, so the number that matters is the share on steps the
plan never saw. Measured with `tools/moe_placement.py` on the same traces (G=2, 2026-11-10):

| table built from | scored on | Qwen3.6 chat | Qwen3.6 code | Flash-Next |
|---|---|---|---|---|
| the whole trace | the same trace (in-sample) | 51.1 % | 55.6 % | 52.3 % |
| the first half of each layer's steps | the second half (held out) | **22.5 %** | **26.3 %** | **18.9 %** |
| the other prompt's trace | this trace | **7.0 %** (built from code) | **13.5 %** (built from chat) | not measured |
| contiguous id split (control) | this trace | 0.6 % | 0.5 % | 0.2 % |

So a per-layer placement is still 15 to 50 times the contiguous control on unseen steps, but it is a 7-26 % lever, not a
44-60 % one, and it is weakest across prompts. With a few hundred decode steps and 256 or 512 experts per layer, a
partition can keep many of exactly the steps it was fitted to: a table built from chat and code together scores 50 % on
both, in-sample. The Flash-Next cross-prompt cell is empty on purpose: the only other Flash-Next decode trace on the box
shares 18 % of its rows with the fitting trace, so it is not an independent sample. Any gate for a consumer of this
table (engine#1702) should be stated on a held-out or cross-prompt share, or on an end-to-end rate.

`tools/moe_placement.py` builds that table from a `tools/moe_trace.cpp` trace:

```
tools/moe_trace … trace.tsv                    # the per-step, per-layer expert ids
tools/moe_placement.py trace.tsv -g 2 -e 256 -o placement.json
```

**The partition is Kernighan-Lin, not just a chain.** The first version of the tool cut a greedy max-affinity chain into
G runs and said that was close enough to the report's balanced Kernighan-Lin plan. Measured on the report's traces it was
not: 34.8 % / 34.8 % / 24.7 % in-sample (chat, code, Flash-Next) against 51.1 % / 55.6 % / 52.3 % once the chain's cut is
refined by Kernighan-Lin swaps (the report measured 46.2 % / 60.0 % / 44.0 % with its own implementation). A chain follows
one neighbour at a time, so it strings clusters together and the cut lands wherever the count says. The refinement swaps
equal numbers of experts between groups, so a balanced split stays balanced; inside each group the order is still a
max-affinity chain. The whole run takes under 2 s per trace.

**`-e` is the model's expert count, and it matters.** A decode sample does not fire every expert in every layer, and the
default derives the layer's size from the highest id the trace happens to visit — so without `-e` the table is a placement
of the *sample*. With `-e` the table covers `0..N-1`, every expert appears exactly once, and each layer records `unseen`:
the experts with no co-activation evidence, which are placed by balance alone (round-robin onto the smallest group, ties to
the earlier group) rather than left out. A layer where `unseen` is most of the plan is a layer whose ordering is a default,
and it should read that way. If the trace visits an id the model does not have, the tool refuses and names both numbers —
the trace and the model disagreeing is not a placement to publish.

**Decode rows only.** Placement adds 5.4-6.9 % on batched prefill while deduplication gives 90-94 % (engine#1702 §3), so a
prefill run is refused by name rather than quietly scored: placement is a decode lever, and a tool that counted prefill
steps would inflate its own case.

**The file is a proposal, not a placement.** Nothing in the graph changes and no tensor moves: the table is a JSON a
splitter or the streamer may consume, and an unused table changes nothing. Its shape:

```json
{ "schema": "1bit/moe-placement/1", "groups": 2,
  "share_in_sample": 0.5113, "share_held_out": 0.2252, "held_out_steps": 14400,
  "layers": { "0": { "decode_steps": 720, "experts": 256, "experts_seen": 243, "unseen": 13,
                     "groups": [[…ids…], […ids…]] } } }
```

keyed by (layer, global expert id) — the same key `tools/build_expert_placement.py` uses upstream of us, which is why the
schema carries its own name: a consumer can check `schema` rather than assume this tool's version.

The two shares travel in the file, so a table found later says which number it was built on. `share_held_out` is the
table built from the first half of each layer's steps scored on the second half; the run prints both. To score a table on
a different trace (another prompt, another session), which is the closest thing to what a consumer gets:

```
tools/moe_placement.py other-prompt.tsv --score placement.json
```

It refuses a file whose `schema` is not this one, and a table that lacks a layer the trace has.

**Reading the table in the engine: `app/moe_placement.h`.** A consumer (a splitter that puts each layer's experts on two
devices) loads the file with `onebit::moe::load_placement(path, {routed_layers, n_experts, groups})` and gets
`group_of(layer, expert)`, or an error that names the check it failed. The checks are against what the caller is about to
run, because a stale table is plausible: a table built for another model still places every expert of *its* model exactly
once. So it refuses another `schema`; a `groups` that is not the run's device count; a routed layer that is missing, or a
layer key the model does not route; a layer recorded for another `experts` count; an expert id outside `0..n_experts-1`,
placed twice, or not placed at all; and a table whose `share_held_out` is absent or under the floor (15 % by default,
`min_held_out` to change it). The gate is the held-out share, as the #1702 decision states it, so a file carrying only
`share_in_sample` is refused rather than gated on the in-sample number. `ctest -R moe_placement_reader` runs one adopted
table and one arm per refusal; nothing in the engine consumes the table yet, so an unused reader changes nothing either.

`--self-test` pins the property that matters on synthetic traces with a known answer: a bridge pair that fires more often
than any pair inside two clusters must not pull the clusters apart (the chain alone scores 37.5 % there, the refined plan
62.5 % with the group sizes unchanged), a table built from the first half of a layer whose clusters then change must score
0 % held out, and otherwise: two **interleaved** clusters (ids
`0,2,4,6` / `1,3,5,7`, so a contiguous split cannot be right by accident) must reach a 100 % one-device share under `-g 2`
while the contiguous control reaches 0 %, four clusters must do it under `-g 4`, a token spanning every group must never
count as one device, `G=1` / `G=n_experts` must be exact, and a **partial** sample must still place every expert in range
exactly once with the evidence-less ones counted and balanced. It runs in CI (`ctest moe_placement`), needs no model and no
device.
