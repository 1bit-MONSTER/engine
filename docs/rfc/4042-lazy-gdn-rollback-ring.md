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

# RFC: lazy GDN state rollback (slot ring instead of whole-plane snapshots)

- Issue: [engine#4042](https://github.com/1bit-MONSTER/engine/issues/4042)
- Status: draft, for discussion. No implementation in this pull request.
- Scope: the recurrent-state rollback used by speculative decoding on the GDN hybrid caches
  (`qwen4exp`, `qwen35`/Qwen3.8, `bailingmoe3`). KV rollback is not in scope: the attention cache
  already keeps every token's K/V and rewinds by moving `n_used`.
- Code references: engine base `efb48e432`, whose `third_party/llama.cpp` pin is
  `1bit-MONSTER/llama.cpp` **`dd8c4f88d4`**. Every `src/…`, `common/…` and `tools/server/…` path
  below is relative to that pin, and these numbers will rot on the next bump.

## What the engine does today: checkpoints, not the ring

The engine does not rewind GDN state through `n_rs_seq`, and it does not disable speculation for
these models. It takes a **checkpoint of the target context's state before every draft and restores
it on a partial accept**:

- `common_context_can_seq_rm()` (`common/common.cpp:1598-1641`) classifies the target. With
  `n_rs_seq = 0` it decodes two zero-state tokens and tries `llama_memory_seq_rm(mem, 0, 1, -1)`;
  a GDN hybrid hits the `rollback <= n_rs_seq` guard in `seq_rm`
  (`src/llama-memory-recurrent.cpp:211-229`) and returns false, so the type is
  `COMMON_CONTEXT_SEQ_RM_TYPE_FULL`.
- `tools/server/server-context.cpp:1521-1528` then logs "speculative decoding will use checkpoints",
  and `:4049` turns that into `use_ckpt_tgt`.
- Per draft round `slot.spec_ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)`
  (`:4134-4146`) writes the slot's state payload out; on a partial accept `ckpt.load_tgt(...)`
  (`:5174`) reads it back, removes the rejected cells and re-processes the accepted tokens
  (`slot.spec_is_replay = true`, `:5169`). The draft context takes the same treatment when it is
  `FULL` (`:4113-4128`), and `common_speculative` builds the draft context with `cparams.n_rs_seq = 0`
  (`common/speculative.cpp:2835`).
- The cheaper shape already exists: `create_inplace_checkpoint()` (`:2845-2870`, "no data") is
  bookkeeping only, used where the cells were handed off rather than copied. It refuses
  sliding-window models by design (`llama_model_n_swa() > 0`) and is a different mechanism from the
  speculative one, but it shows the server can checkpoint without a payload copy when the
  bookkeeping is enough — worth knowing whether MTP on a GDN model could take that route instead of
  a state copy per cycle.

The cost is one state-payload write per verify cycle plus a read and a re-prefill whenever drafts are
rejected. `PARTIAL_ONLY` slices the KV range but a GDN state has no per-position slice, so the
recurrent part of that payload is the whole plane. The size is logged — `SLT_DBG` prints
`created speculative checkpoint (… size = %.3f MiB …)` (`:4142-4146`), and the timer around the copy
is even left commented out at `:4139-4140` — so the figure below is checkable at run time before any
profiler.

## Problem

Speculative decoding needs to rewind recurrent state when drafted tokens are rejected. The delta net
state is not per-token, so rewinding it means going back to a stored earlier state. There are three
ways to do that, and the numbers decide:

| arm | per verify cycle (`S+1 = 4`) | per token at 2.6 accepted | memory per sequence |
|---|---|---|---|
| **checkpoint (today)** | 63.09 MiB write + 63.09 MiB read on a partial accept, plus re-prefill of the accepted tokens | ~48 MiB + re-prefill | 1 plane-set = 63.09 MiB |
| **`n_rs_seq` plane ring, `K = 25`** | `(S+1) × 63.09` ≈ 251 MiB of writes | ~97 MiB | 25 plane-sets = 1.54 GiB |
| **slot ring (this RFC)** | `(S+1) × 0.94` ≈ 3.8 MiB of rows | ~3.6 MiB | 24 slots ≈ 23 MiB |

Qwen4-35B-A3B, 30 of 40 layers recurrent, f32 state (`mamba_ssm_dtype: float32`). Qwen3.8-27B, 48 of
64 layers: 149.63 MiB per plane-set, ~299 MiB per cycle checkpointing, ~599 MiB for the plane ring
at `K = 25`, ~8.1 MiB per token for the slot ring, ~45 MiB of slots.

Two consequences, both worth saying plainly:

- **The existing plane ring, as shaped today, is not the thing to turn on.** At `S+1 = 4` it writes
  251 MiB per cycle where the checkpoint path writes 63 and reads 63: it is a regression in bytes
  against what the engine already does, and it costs 1.54 GiB to hold. It only breaks even with the
  checkpoint path when a cycle proposes a single token (63.09 against 63.09, or 126 if the accept is
  always partial) — i.e. never, for a draft width worth having.
- **What the ring buys is the re-prefill, not the copy.** The checkpoint path re-runs the accepted
  tokens' forward pass; the slot ring replays only the recurrent layers. On a 3B-active MoE the
  re-prefill of ~2.6 tokens is a full model forward of those tokens, and that — not the state copy —
  is the term a trace should be expected to show.

Where the plane figures come from. Per recurrent layer `s = linear_value_head_dim² ×
linear_num_value_heads` and `conv = (linear_conv_kernel_dim - 1) × (2 × key_heads × key_head_dim +
value_heads × value_head_dim)`; Qwen4 additionally carries a PLE conv row (`src/llama-hparams.cpp`,
`ple_conv_state()`). `30 × (524288 + 24576) × 4 B` plus `73 728 × 4 B` is 66 158 592 B = **63.09 MiB**,
which is exactly the `llama_memory_recurrent: CPU RS buffer size = 63.09 MiB` the CPU loader prints
for that file at `n_rs_seq = 0`, `n_seq_max = 1` — so the arithmetic is anchored, not estimated.
Qwen3.8-27B is derived from its `config.json` with the same formula and has not been loaded here.

And the slot ring's per-token rows: `q, k` at 16 heads × 128, `v` at 32 heads × 128, `g` and `b` one
per value head — `30 × (2048 + 2048 + 4096 + 32 + 32) × 4 B` = 990 720 B = **0.94 MiB per token**
(Qwen3.8: `48 × (2048 + 2048 + 6144 + 48 + 48) × 4 B` = 1.89 MiB), plus the amortised commit below.

**The plane ring is also not wired up.** `n_rs_seq` defaults to 0 (`include/llama.h:391`,
`common/common.cpp:1278`), has no CLI flag, is clamped to 0 unless `llm_arch_supports_rs_rollback()`
(`src/llama-context.cpp:199-203`), the draft context is pinned to 0 (`common/speculative.cpp:2835`),
and the engine tree has no `rs_seq` reference at all. Its shape, for the record, is the allocation
`mem_size * (1 + n_rs_seq)` rows inside the same tensor as the live plane
(`src/llama-memory-recurrent.cpp:103-105`, PLE row at `:112-116`), with the delta-net op emitting
`K = n_rs_seq + 1` states (`src/models/delta-net-base.cpp:559-600`, `n_written =
min(n_seq_tokens, K)`) that one `ggml_cpy` writes back whole; the conv tail is snapshotted per slot
too (`src/models/qwen4exp.cpp:1570-1578`, `src/models/bailingmoe3.cpp:194-195`), which is cheap.

## Design

Replace the payload copy with a ring of slots, keeping the checkpoint's bookkeeping shape. The slot
geometry (`24` slots, `16` rows per slot) is taken from the Loom route's GDN chain as quoted in
engine#4042 (`src/models/qwen38_flash_next/kernels/rocm/kernels.hpp`, `kGdnChainSlots = 24`,
`rows = 16`, replay at `kernels.hip.cpp:2155`) — that tree is in neither this repo nor the pinned
fork and is not on this host, so **the choice of 24 is borrowed, not verified here**; the profile in
"How it will be checked" should show whether 24 is the right depth for a 2.6-accept ratio.

1. **The op stops emitting snapshots.** `ggml_gated_delta_net` keeps its current `K = 1` behaviour
   (`src/models/delta-net-base.cpp:398-400`): it writes the committed plane and nothing else. No new
   op, no changed op signature.
2. **A slot ring records inputs, not state.** 24 slots, each `(slot, rows, first_row)` holding the
   rows of `q, k, v, g, b` the recurrence consumed: 0.94 MiB per token (Qwen4) and 1.89 MiB
   (Qwen3.8) across all recurrent layers, against 60.00 / 144.00 MiB of `s` plane.
3. **Commit when the ring fills.** Replaying the oldest slot's rows into the live plane frees it, so
   the O(state) write happens once per 24 slots: `63.09 / 24 ≈ 2.6 MiB` per token of amortised
   commit, which is why the arm above reads 3.6 MiB/token and not 0.94. Steady-state win over the
   checkpoint path is ~13× in bytes, over the plane ring ~27×.
4. **Rewind needs two graphs, not a view.** `s_copy()` (`src/llama-memory-recurrent.cpp:1489`) and
   the `rs_idx` bookkeeping in `seq_rm` (`:211-229`) already express "this sequence continues from a
   saved point", but a partial accept still needs (a) a graph that re-runs `ggml_gated_delta_net`
   with `K = 1` over the accepted rows against the committed plane — an extra dispatch per verify
   cycle — and (b) a commit graph every 24 slots. Both need an entry point in the recurrent memory
   module next to `s_copy`. "No new op" is true; "no new graph" is not, and this is the bulk of the
   work the effort estimate should cover.
5. **Batching.** `src/llama-memory-hybrid.cpp:86` already keeps the trailing `1 + n_rs_seq` tokens of
   a sequence in one ubatch (same constraint in `src/llama-memory-recurrent.cpp:561`), which is the
   granularity a slot needs; the constraint carries over with rows per slot instead of planes per
   token.

What it does not remove is the replay read: recomputing a slot's rows still reads the pre-state, and
60-144 MiB does not fit in L2. That is the honest limit on the engine's graph-per-op path: the Loom
kernels keep the state resident in registers and LDS inside one persistent whole-model program, and
the engine cannot. Replay arithmetic itself is small — ~15.7 M MAC/token across Qwen4's recurrent
layers, ~0.5 % of a 3B-active forward — so if the trace says the replay read dominates, the design
collapses toward "keep the checkpoint, shrink the re-prefill", which is a different RFC.

## Alternatives

- **Keep the checkpoint path and attack the re-prefill** (`TAG_SPEC_AVOID_DRAFT_REEVAL`, `:4113`).
  No new memory mechanism, and the accepted tokens' forward pass is the term that remains after the
  copy is removed — plausibly the larger win for less code, which is why the trace must separate them.
- **Narrow the plane ring.** `n_rs_seq = 2` costs 3 × 63.09 ≈ 189 MiB of allocation (Qwen4) and
  bounds the rewind distance; the per-cycle write cost is unchanged, so this is a memory fix, not a
  bandwidth one.
- **Geometric / every-Nth snapshot.** Snapshot every `N` tokens and replay up to `N` to recover.
  Bounds the worst case, keeps most cycles cheap, needs no ring at all; the rewind distance becomes
  a batch-size constraint.
- **Half-precision ring.** Store the `s` plane as bf16/f16 to halve the traffic. `mamba_ssm_dtype`
  is f32 in both configs, so this needs an accuracy argument, not just a size one.
- **Row-granular chain in the kernel** (the Loom design proper). Best numbers, but needs persistent
  kernels and a state that stays resident, which is a different execution model than the engine has.

## How it will be checked

Two measurements before any code, in this order:

1. **Read the existing log.** `SLT_DBG` already prints `created speculative checkpoint (… size = X
   MiB …)` per cycle and a commented-out timer sits around the copy (`:4139-4140`). Enable the
   timer and run Qwen4-35B-A3B-UD-Q4_K_XL on Strix Halo: `X` should be ≈ 63.09 MiB plus the KV
   range, and the copy time per cycle is the baseline the ring must beat. This can be done on the
   CPU build, no profiler needed.
2. **Trace the step** with `rocprofv3`, speculation on, and split the cycle into: checkpoint write,
   checkpoint restore (on partial accept), re-prefill of the accepted tokens, and the rest. If the
   copy is under a few percent of the step — the issue's own gate — this RFC is shelved; if the copy
   is small but the re-prefill is large, the first alternative is the one to write.

If it goes ahead:

- an arm in the recurrent-state tests in the shape of `tests/llama-context/cases-rs.cpp` (`n_rs_seq`
  arms, 8 slots) for the slot ring, including the ring-full commit path and the replay graph;
- an equivalence test: logits and recurrent state after a partial accept must match a no-rollback
  reference run that prefill-evaluates only the accepted tokens, over 200 random accept patterns;
- a serve arm comparing the checkpoint path and the ring on the same trace, and a non-speculative
  run to show the ring costs nothing when idle.

Hardware: Strix Halo for the trace (it holds the LPDDR5x bandwidth the claim is about); CI's CPU
runners for the equivalence tests.

## Dependencies, licences and security

None. No new dependency, no pin change, no change to network exposure, secrets or workflow
permissions.

## Open questions

1. **Reuse `n_rs_seq`, add a parameter, or fix the slot count?** Reusing it changes its meaning from
   "snapshots per sequence" to "slots", and `common_context_can_seq_rm()` keys `RS` support off
   `llama_n_rs_seq(ctx) > 0` (`common/common.cpp:1604`), so the semantic change is observable to the
   server. Fixing the count as a constant instead means `can_seq_rm` needs a different probe.
2. Can MTP on a GDN model take the `create_inplace_checkpoint()` route (`:2845`) — bookkeeping with
   no payload — instead of a state copy per cycle? If yes, the checkpoint path gets cheaper and the
   case for the ring weakens further.
3. Is f32 state required for the ring (`mamba_ssm_dtype: float32` suggests yes), and does replay
   accumulated error differently from a restored plane?
4. Does the replay read fit anywhere useful? 60-144 MiB per rewind will miss L2; the trace should
   say whether it is bounded by write bandwidth or by the read.
5. `rows = 16` per slot: does the engine's `1 + n_rs_seq` ubatch map onto that granularity, or does
   the ring need a different slot size per architecture?
