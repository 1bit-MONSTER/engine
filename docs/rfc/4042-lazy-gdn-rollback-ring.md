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

## Problem

Speculative decoding needs to rewind recurrent state when drafted tokens are rejected. The delta
net state is not per-token, so rewinding it means going back to a stored earlier state.

Today that is the experimental `n_rs_seq` snapshot ring. Its shape is the problem, not its presence:

- **Allocation.** `src/llama-memory-recurrent.cpp:103-105` allocates
  `n_rows = mem_size * (1 + n_rs_seq)` rows in the *same tensor* as the live plane, so the ring is
  `1 + n_rs_seq` full copies of every recurrent layer's state, per sequence (the PLE history gets its
  own extra row at `:111-113`).
- **Writes.** With the ring on, the delta-net op itself emits `K = n_rs_seq + 1` states
  (`src/models/delta-net-base.cpp:560-564`) and a single `ggml_cpy` (`:580-594`, `n_written =
  min(n_seq_tokens, K)` at `:580`) writes that many **whole state planes** into the ring, every
  verify cycle. The conv tail is snapshotted per slot too (`src/models/qwen4exp.cpp:1536-1580`, the
  `n_slots` loop at `:1569`; `src/models/bailingmoe3.cpp:194-195`), which is cheap; the `s` plane is
  not.
- **Cost is charged on proposals, not on accepts.** A verify cycle of `S` drafts plus one bonus
  token pays for all `S + 1` snapshots, however many of them survive. Accept one of four and you
  still wrote four planes.

The `s` plane for the two models this matters for, f32 (`mamba_ssm_dtype: float32`), one sequence:

| | recurrent layers | `s` plane | conv tails | plane-set | verify cycle, `S+1 = 4` | ring at `K = 25` |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B | 30 of 40 | 60.00 MiB | 3.09 MiB | **63.09 MiB** (measured) | **≈ 251 MiB** | **1.54 GiB** |
| Qwen3.8-27B | 48 of 64 | 144.00 MiB | 5.63 MiB | 149.63 MiB (derived) | ≈ 599 MiB | 3.65 GiB |

Derivation and its check. Per recurrent layer `s = linear_value_head_dim² × linear_num_value_heads`
and `conv = (linear_conv_kernel_dim - 1) × (2 × key_heads × key_head_dim + value_heads ×
value_head_dim)`; Qwen4 additionally carries the PLE conv tail (`src/llama-hparams.cpp`,
`ple_conv_state()`). For Qwen4-35B-A3B that is `30 × (524 288 + 24 576) × 4 B` = 65 863 680 B plus
`73 728 × 4 B` = 294 912 B → 66 158 592 B = **63.09 MiB**, which is exactly the
`llama_memory_recurrent: CPU RS buffer size = 63.09 MiB` the CPU loader prints at `n_rs_seq = 0`,
`n_seq_max = 1`. Qwen3.8-27B is derived from its `config.json` with the same formula and has not
been loaded here.

For scale: one token of draft costs about 60 MiB (Qwen4) or 144 MiB (Qwen3.8) of state writes, where
the same token writes ~10 KiB of q8 KV in the ten full-attention layers. The ring is the only
structure in a verify cycle whose traffic scales with *state size* rather than with tokens.

How big is that in wall clock? The issue's row is 51.74 → 122.00 tok/s. At 122 tok/s and ~2.6
accepted per cycle a cycle is ~21 ms, so 251 MiB/cycle is ~12 GB/s — roughly 5 % of Strix Halo's
~256 GB/s and ~16 % of a realistic ~76 GB/s streaming rate. Real, not dominant: which is exactly why
the issue gates on a profiler trace before any code.

**The ring is also not wired up.** `n_rs_seq` defaults to 0 (`include/llama.h:391`,
`common/common.cpp:1278`), has no CLI flag, is clamped to 0 unless
`llm_arch_supports_rs_rollback()` (`src/llama-context.cpp:199-203`), and the engine tree contains no
`rs_seq` reference at all. So the engine currently pays neither the allocation nor the writes — it
must be getting rewind some other way, and that cost is unmeasured. Establishing that is part of the
measurement gate below, and it decides whether this RFC replaces something or adds something.

## Design

Replace whole-plane snapshots with a ring of slots, mirroring the Loom route
(`src/models/qwen38_flash_next/kernels/rocm/kernels.hpp:40-50`: `kGdnChainSlots = 24`, `rows = 16`;
replay in `kernels.hip.cpp:2155`).

1. **The op stops emitting snapshots.** `ggml_gated_delta_net` keeps its current `K = 1` behaviour
   (`src/models/delta-net-base.cpp:399`, `n_rs_seq = 0`): it writes the committed plane and nothing
   else. No new op, no changed op signature — the ring lives beside the cache as it does now.
2. **A slot ring records inputs, not state.** 24 slots, each `(slot, rows, first_row)` holding the
   rows of `q, k, v, g, b` the GDN recurrence consumed: ~0.97 MiB per token (Qwen4) and ~1.89 MiB
   (Qwen3.8) across all recurrent layers, against 60 / 144 MiB for a plane.
3. **Commit when the ring fills.** Replaying the oldest slot's rows into the live plane frees it, so
   the O(state) write happens once per 24 slots instead of once per cycle.
4. **Rewind stays a view.** `llama_memory_recurrent_context::s_copy()`
   (`src/llama-memory-recurrent.cpp:1489-1515`) and the `rs_idx` bookkeeping in `seq_rm`
   (`:211-229`) already express "this sequence continues from a saved point". Point them at slot
   boundaries; on a partial accept, replay the accepted prefix from the last committed plane.
5. **Batching.** `llama-memory-hybrid.cpp:86` already keeps the trailing `1 + n_rs_seq` tokens of a
   sequence in one ubatch (same constraint in `src/llama-memory-recurrent.cpp:561`), which is the
   granularity a slot needs; the constraint carries over with rows per slot instead of planes per
   token.

What the cost becomes: writes drop to ~1 MiB/token (Qwen4) instead of ~60 MiB per cycle, and the
ring's allocation drops from `1 + n_rs_seq` planes to 24 slots of rows. What it does not remove is
the replay read: recomputing a slot's rows still reads the pre-state, and 60-144 MiB does not fit in
L2. That is the honest limit of this design on the engine's graph-per-op path: the Loom kernels keep
the state resident in registers and LDS inside one persistent whole-model program, and the engine
cannot. The win is therefore bounded by the write share plus the allocation, not by "O(tokens)
instead of O(state)". Replay arithmetic itself is small: ~15.7 M MAC/token across Qwen4's recurrent
layers, ~0.5 % of a 3B-active forward.

Alternatives that shrink the same cost with less machinery are listed below and should be weighed
against it once the profile is in hand.

## Alternatives

- **Do nothing.** Keep the ring out of the hot path — which is the state today — and settle the
  separate question of how the engine rewinds GDN state at all.
- **Narrow the ring.** `n_rs_seq = 2` costs 3 × 63.09 ≈ 189 MiB of allocation (Qwen4) and bounds the
  rewind distance; the per-cycle write cost is unchanged, so this is a memory fix, not a bandwidth one.
- **Geometric / every-Nth snapshot.** Snapshot every `N` tokens and replay up to `N` to recover.
  Bounds the worst case, keeps most cycles cheap, needs no ring at all; the rewind distance becomes
  a batch-size constraint.
- **Half-precision ring.** Store the `s` plane as bf16/f16 to halve the traffic. `mamba_ssm_dtype`
  is f32 in both configs, so this needs an accuracy argument, not just a size one.
- **Row-granular chain in the kernel** (the Loom design proper). Best numbers, but needs persistent
  kernels and a state that stays resident, which is a different execution model than the engine has.

## How it will be checked

The gate comes first and is the issue's own: a `rocprofv3` trace of a decode step with speculation
enabled on Strix Halo, `Qwen4-35B-A3B-UD-Q4_K_XL`, reporting the snapshot/restore share of the step.
If that share is under a few percent, this RFC is shelved rather than implemented. Before the trace,
confirm what the engine does today for a rejected draft on a GDN model (see open questions).

If it goes ahead:

- an arm in the recurrent-state tests in the shape of `tests/llama-context/cases-rs.cpp` (`n_rs_seq`
  arms, 8 slots) for the slot ring, including the ring-full commit path;
- an equivalence test: logits and recurrent state after a partial accept must match a no-rollback
  reference run that prefill-evaluates only the accepted tokens, over 200 random accept patterns;
- the `serve` route must show no tok/s regression on a non-speculative run, where the ring is idle.

Hardware: Strix Halo for the trace (it holds the LPDDR5x bandwidth the claim is about); CI's CPU
runners for the equivalence tests.

## Dependencies, licences and security

None. No new dependency, no pin change, no change to network exposure, secrets or workflow
permissions.

## Open questions

1. How does the engine rewind GDN state today, given that `n_rs_seq` is 0 everywhere? Full re-prefill
   of the accepted prefix, speculation disabled for these architectures, or something else. This
   changes whether the RFC replaces a mechanism or introduces one.
2. Where is the snapshot/restore share really spent — the `s` plane write, the per-slot conv copies,
   or the commit? The trace should split the three, not report one number.
3. Is f32 state required for the ring (`mamba_ssm_dtype: float32` suggests yes), and does replay
   accumulated error differently from a restored plane?
4. Does replay need the pre-state resident to be worth it? If the engine must re-read 60-144 MiB per
   rewind, the gain is the write share only — measure that before building the ring.
5. `rows = 16` in the Loom kernels: does the engine's `1 + n_rs_seq` ubatch map onto the same
   granularity, or does the ring need a different slot size per architecture?
