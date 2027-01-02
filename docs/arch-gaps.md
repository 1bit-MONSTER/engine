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
# Architecture gaps: significant arrivals the registry does not map

The registry ([registry.md](registry.md)) maps an HF architecture only when a pinned backend's own code accepts it. It is generated from the pinned sources; nothing in it is typed in by hand. So "support" cannot be faked with an alias, and the census counts every other architecture as unmapped.

**Alias or real work?** Some unmapped arrivals are renamed or same-shape siblings of a supported family, and are fixed where the backend is (upstream, or our fork) by mapping the name. Others only look like a supported family. For those, mapping the name would advertise support that cannot be served, or silently compute something else.

This page is the reviewed evidence for the second kind: what each family is, what it adds over the closest supported architecture, and what real support requires. It exists so that:
- nobody later "fixes" one of them with an alias;
- whoever implements one starts from these measurements.

`registry/significant.json` lists the reviewed classes. `tools/registry_build.py --check-gaps` (ctest `registry_gaps`) fails if one of them becomes mapped without a recorded reason (`mapped_ok` must be a non-empty string; a missing, empty or vacuous value is still a violation), and the build prints the same warning. The census and pin-bump workflows run `--check-gaps` right after regenerating the registry, so a mapping lands nowhere without failing. ctest `registry_gaps_fire` (`tests/registry_gaps_test.py`) pins the guard's firing behavior against synthetic registries — `registry_gaps` on its own only ever sees a clean registry, so that test is what catches a regression that makes the guard stop firing. A pin bump that brings real upstream support then gets a person's look before the class counts as supported.

**Provenance.** The review was written for 1bit-MONSTER's own engine, before this repository (the 1bit-MONSTER census, 2026-09-12/13), and is kept as written below. The `RCPP_ARCH_*` names, `rcpp_arch_from_string`, `registry/arch.h`, `src/*.cpp` and `census/*` it cites are that engine's, not this one's. Where it says "the engine", read the old engine: `englishbase`, for example, was implemented there, not here. The configs, checkpoints and reasons are the models' own, so the conclusions hold here too: none of these is an alias of a family this engine's backends run.

---

## `deepseekv41` — DeepSeek V4.1

* **Class / model_type**: `DeepseekV41ForCausalLM` / `deepseek_v41` (text tower
  `deepseek_v41_text`); example `deepseek-ai/DeepSeek-V4.1-Flash`,
  `Solstice-AI/DeepSeek-V4.1-Flash-UNCENSORED-FP8`.
* **Shape**: **40 layers, H=5120, 64 heads, 1 kv head, 384 experts, vocab
  129280** — versus V4 Flash's 43 layers / H=4096 / 256 experts. It is a
  different model, not a revision label.
* **Keys V4 does not have**: `engram_*` (8: `engram_layer_ids`,
  `engram_num_embeddings`, `engram_vocab_size`, `engram_compressed_vocab_size`,
  `engram_max_ngram_size`, `engram_n_heads`, `engram_head_dim`,
  `engram_pad_token_id`), `candidate_block_size`, `candidate_source_layer_id`,
  `candidate_topk_blocks`, `index_source_layer_ids`, `kv_source_layer_ids`.
  (`dspark_*` is *not* V4.1-exclusive — `DeepSeek-V4-Flash-DSpark` carries it
  under `model_type: deepseek_v4`.) It is also a multimodal wrapper
  (`vision_config: deepseek_v41_vision`, `image_token_id`).
* **Why an alias is wrong**: `src/deepseek_v4.cpp` reads only
  hidden/layer/head/expert/`hc_*` scalars, so a V4.1 checkpoint would load
  through the V4 path and produce tokens while **silently ignoring the engram
  and candidate-block machinery** — the silent-substitution failure this repo
  bans, not a crash.
* **Why it is not mapped** (rechecked 2026-10-23 on the pin `main` carries,
  `third_party/llama.cpp` af04c9f2, and again 2026-10-25 at `6b397ee9`): the fork
  registers no `DeepseekV41ForCausalLM` converter class — `conversion/deepseek.py`
  has `DeepseekV4ForCausalLM` only — and `src/llama-arch.cpp` has
  `LLM_ARCH_DEEPSEEK4` with the `hc_*` tensors but no `deepseek_v41`/`deepseek41`
  architecture and no `engram_*` / `candidate_block_*` parameter. `conversion/`
  reads neither key family at all. So `tools/registry_build.py` finds nothing to
  read the class from, and a mapping would load a V4.1 checkpoint through the V4
  path and silently ignore the machinery above.
* **Watcher** (engine #522): `registry/significant.json` carries
  `"watch": "report"` for this class, so the census prints it as
  `REVIEWED` and does not alert on every new upload of the family. That is a
  statement about the *review*, not about support: the class stays out of
  `registry/architectures.json`, `tools/registry_build.py --check-gaps` still
  fails if anyone maps it without a `mapped_ok` reason, and real support (engram
  embedding path + candidate-block sparse attention, plus a scope decision for
  the vision tower) needs the logits validation listed above.
* **Real support needs**: shape-agnostic config + the engram embedding path +
  candidate-block sparse attention (and a scope decision for the vision tower),
  validated against reference logits from the HF implementation.

* **Mapped since `5e6388a5a`** (2026-10-30, the pin engine PR "Bump HRX: llama.cpp 5e6388a5a" carries): the fork
  now registers the class itself — `conversion/__init__.py` maps `DeepseekV41ForCausalLM` to `deepseek41`,
  `src/llama-arch.cpp` registers `LLM_ARCH_DEEPSEEK41`, and `src/models/deepseek41.cpp` implements the hparams,
  the tensor set, the graph and the engram/indexer machinery (fork #156, the port of upstream #31086 + #31300).
  That is not an alias of `deepseek4`: it is a second architecture, which is what the reasoning above asked for,
  and the recheck it quotes was against `6b397ee9`, before the port existed.
  `registry/significant.json` records the same fact as a `mapped_ok` reason, so `--check-gaps` stays quiet.

## `qwen3mamba3` — Qwen3 + Mamba-3 hybrid

* **Class / model_type**: `Qwen3Mamba3ForCausalLM` / `qwen3_mamba3`; example
  `arianraje/qwen3-4b-mamba3-hybrid-stage2b-kd-bias1`.
* **Keys**: `layer_types` (attention/SSM mix) plus Mamba-**3** knobs —
  `mamba_mimo_rank`, `mamba_bc_norm_eps`, `mamba_bc_bias_init`,
  `mamba_rope_fraction`, `mamba_a_floor`, `mamba_chunk_size`, `mamba_d_head`,
  `mamba_d_state`, `mamba_expand`, `mamba_n_groups`, `mamba_n_heads`.
* **Why an alias is wrong**: the engine has Mamba-1 (`RCPP_ARCH_MAMBA`) and
  Mamba-2 hybrids (`FALCONH1`, `NEMOTRONH`, `GRANITEMOEHYBRID`). MIMO rank, BC
  normalisation, an `a_floor`, and a rope fraction inside the SSM are Mamba-3
  parameters with no Mamba-2 equivalent — mapping to a Mamba-2 path would
  compute a different recurrence.
* **Real support needs**: a Mamba-3 SSM kernel + the hybrid layer loop, gated
  on decode validation against the reference.

## `molmoact2` — MolmoAct2 (vision-language-action)

* **Class / model_type**: `MolmoAct2ForConditionalGeneration` / `molmoact2`;
  example `NUSMAGIC/MolmoAct2-MolmoAct2-SO100_101`.
* **Text tower**: `text_config: molmoact2_text` — 36 layers, H=2560, 32 heads,
  8 kv, vocab 154624 (`qk_norm_type`, `rope_scaling_layers`, `norm_after`).
* **Not a text-only decoder**: `action_expert_config`, `flow_matching_*` (6
  keys), `max_action_dim`, `max_action_horizon`, action/state/depth token
  ranges — the model's contract is action generation, with depth reasoning.
* **Why an alias is wrong**: the existing `molmo` → `RCPP_ARCH_OLMO` mapping is
  right for a Molmo *VLM*; here it would drop the entire action expert.
* **Real support needs**: a scope decision first (text tower only, or the action
  path), then the action-expert/flow-matching head if in scope.

## `cosmos3edge` — Cosmos3-Edge (video world model)

* **Class / model_type**: `Cosmos3EdgeForConditionalGeneration` /
  `cosmos3_edge`; example `ubr-physical-ai/Cosmos3-Edge-NF4-bnb`.
* **Text tower**: `cosmos3_edge_text` — 28 layers, H=2048, 16 heads, 8 kv,
  vocab 131072, `mlp_bias`, `pretraining_tp` (llama-shaped). Alongside
  `vision_config` (`cosmos3_edge_vision`, `num_channels` → video patch embed),
  `projector_config`, `video_token_id`.
* **Why an alias is wrong**: the text tower *looks* llama-shaped, but the model
  is a video world model; the engine has no video/image pipeline for it, so a
  mapping would advertise support for something that cannot be served.
* **Real support needs**: scope decision (is video in scope at all?) before any
  mapping.

## `qwendriveforplanning` — Qwen-Drive (driving planner)

* **Class / model_type**: `QwenDriveForPlanning` / `qwen_drive`; example
  `Yuro1991/Qwen-Drive-1.0-4B`.
* **Not a text decoder**: the top-level config nests a `vlm_config`
  (`Qwen3_5ForConditionalGeneration` — the Qwen3.5 text tower plus vision) and an
  `expert_config`, and its own keys are trajectory planning: `trajectory_hz`,
  `trajectory_point_dim`, `num_future_points`, `num_history_points`,
  `trajectory_scale`, `num_inference_steps`, `noise_init_std`, `min_one_minus_t`,
  `max_reasoning_tokens`, plus `id2label`/`label2id` for two labels. Image
  geometry (`image_patch_size`, `image_spatial_merge_size`,
  `image_temporal_patch_size`, `current_image_pixels`, `history_image_pixels`)
  confirms a video/image input path.
* **Why an alias is wrong**: the familiar part is the Qwen3.5 tower; the model's
  contract is a **driving trajectory** — a sampled (denoising) plan over
  `num_inference_steps` with a noise seed and `min_one_minus_t`, not tokens. The
  engine has no head or pipeline for that, so a mapping would serve the tower and
  silently drop the planner, exactly as with `molmoact2` and `cosmos3edge` above.
* **Real support needs**: a scope decision first (is trajectory planning in scope
  at all?), then the expert/trajectory head.

## `qwen3_5_mla` — Qwen3.5 MLA attention variant

* **Class / model_type**: `Qwen3_5MLAForConditionalGeneration` / `qwen3_5_mla`;
  example `TelperionAI/Qwen3.8-27B-GLA-g2-EXL3-4.0bpw`.
* **Why an alias is wrong**: the supported `qwen35` path handles Qwen3.5's hybrid
  gated-delta-net/full-attention architecture; this class declares an MLA
  attention variant. The shared Qwen3.5 name does not establish compatible
  attention configuration or tensor layout, and mapping it to `qwen35` would
  advertise unverified support.
* **Real support needs**: verify the model config and tensor layout, then add
  and validate an MLA conversion/runtime path before mapping the class.

---

## Uncovered classes reviewed later — same standard, and still not aliases

The lane split above is the *watcher's*: a class is printed `!! SIGNIFICANT` when
`_is_significant()` calls it a major-family/vision arrival, and `!! UNCOVERED`
otherwise — and the alert's instruction for that second lane is "add the mapping
… alias if it is a known family". The three below arrived in the `!! UNCOVERED`
lane on 2026-09-13 and are **not** aliases either, for the same reason the
sections above exist: a mapping would claim support the engine has not
validated, and for `englishbase` it would be silently wrong rather than merely
unsupported.

Evidence below is from the official HF configs **and the models' own modeling
code**, fetched 2026-09-13.

### `englishbase` — `SlayerLab/fabryka-english-250m-e01-sft-v1`

**Implemented 2026-09-13 — no longer an uncovered class** (`RCPP_ARCH_ENGLISHBASE`
= 1006, generic backend): the two-matrix relu2 MLP rides the non-gated FFN branch
and the parameter-free QK-norm is the existing per-head path driven by an all-ones
`[head_dim]` weight. Validated token-for-token against the model's own code — 68/68
greedy tokens over three prompts — with `census/englishbase_parity_check.cpp`. The
review below is kept as the record of *why it was not an alias*, which is what
decided the shape of the implementation.

* **Class / model_type**: `EnglishBaseForCausalLM` / `fabryka_english_base`.
* **Shape**: 36 layers, H=768, 6 heads / 2 kv, head_dim 128, intermediate 3040,
  vocab 32768, tied embeddings, rope theta 10000, `rms_norm_eps` 1e-6,
  `qk_norm: true` — llama-shaped on the surface, which is why the watcher filed
  it as a family variant rather than a significant arrival.
* **Decisive evidence — the model's own `model.py`**: when
  `recipe.activation == "relu2"` (this config's `recipe` says exactly that) the
  block's MLP is replaced by `ReluSquaredMLP`, which computes
  `down_proj(relu(up_proj(x)).square())` — **one up matrix, no gate, ReLU²** —
  and the same file describes its QK normalization as *parameter-free*.
  `hidden_act: "silu"` is only the default the Llama config class fills in; the
  recipe overrides the MLP at construction, so the two keys disagree and the
  code is what settles it.
* **Why an alias is wrong**: Llama's and Qwen3's MLP is gated SwiGLU
  (`gate_proj` + `up_proj` + `down_proj`, SiLU), and Qwen3's qk-norm carries
  learned `q_norm`/`k_norm` weights. A mapping would load and then compute a
  different function — silent substitution, not a crash.
* **Real support needs**: a two-matrix ReLU² MLP and a parameter-free QK-norm, or
  a loud refusal.

### `gdn2` — `Berlm/hyb16-gdn2-s1`

* **Class / model_type**: `GDN2ForCausalLM` / `gdn2`.
* **Shape**: 24 layers, H=1024, 6 heads, head_dim 128, `conv_size` 4, hybrid —
  full attention on layers 3/7/11/15/19/23 — dense SwiGLU (2816), vocab 32000,
  tied embeddings.
* **The config schema is `fla`'s** (flash-linear-attention), not HF's:
  `attn_mode: chunk`, `fuse_cross_entropy` / `fuse_norm` / `fuse_swiglu`,
  `expand_v`, `use_short_conv`, `allow_neg_eigval`, and an `ra_*` block
  (`ra_project`, `ra_gate_b`, `ra_theta_init`, `ra_lambda_max`, `ra_feedback`)
  that no engine path reads.
* **Nearest implemented family, and why that is still not a mapping**: the
  registry does have Gated-Delta paths — `gateddeltanet` / `deltanet` /
  `tinygdn` → `RCPP_ARCH_QWEN3NEXT`, and `RCPP_ARCH_QWEN35` is Qwen3.5's *dense*
  GDN — but the engine's reader (`src/qwen3_5.cpp`) keys on Qwen3.5's own field
  names (`linear_conv_kernel_dim`, `linear_num_key_heads`,
  `linear_value_head_dim`) and on tensor names with expected sizes
  (`linear_attn.conv1d.weight`). This config supplies neither. A matching
  mechanism is not a matching checkpoint; an alias here would be a guess about
  weight layout.
* **Real support needs**: an `fla` → engine config adapter, a tensor-layout check
  against one real checkpoint, and a decision on `ra_*`.

### `haiku` — `kerzgrr/Haiku-base`

* **Class / model_type**: `HaikuForCausalLM` / `haiku`.
* **Shape**: 36 layers, H=1024, 8 heads / 8 kv, `layer_types` = `kda` ×3 then
  `gated_mla` (`full_attention_interval: 4`), `mlp_activation: "situ_glu"`
  (`situ_gate_cap`, `situ_up_cap`), MLA ranks (`mla_q_lora_rank` 512,
  `mla_kv_lora_rank` 256, `mla_qk_nope_head_dim` / `mla_v_head_dim` 128),
  `partial_rotary_factor` 0.5, rope 1e6, and MTP heads (`mtp_num_heads`,
  `mtp_adapter_rank`, `mtp_loss_weight`).
* **Why an alias is wrong**: KDA and gated MLA *are* named in the registry —
  `RCPP_ARCH_KIMI_K3` is "Moonshot Kimi K3 — 2.8T MoE with KDA + Gated MLA +
  LatentMoE" — but that token is **routed, not implemented**: `include/kimi_k3.h`
  is included by nothing in the tree and its `load_from_gguf` prints
  `[KimiK3] Loading not yet implemented for Strix Halo targets.` and returns
  false; `src/model_router.cpp` has no branch for the arch, so it falls through
  to the generic `hip_gpu` → `cpu_generic` default; and `situ_glu` appears in no
  engine source — the only SITU in the tree is upstream llama.cpp's
  `kimi_k3_situ`. (That routing/validation split is deliberate and documented:
  issue #1635, closed as "not fixable on this box".) Mapping Haiku onto KIMI_K3
  would chain one unvalidated class onto another.
* **Real support needs**: a SITU-GLU MLP plus a real KDA / gated-MLA
  implementation — the K3 work itself, which `research/TRACKING.md` still
  carries as not started ("QK-Normed MLA absorption on Kimi K3 gated-MLA
  decode").

### `vapor` — `Neeze/Vapor-2B-V1.2`

* **Class / model_type**: `VaporForCausalLM` / `vapor`.
* **It looks like the cleanest alias of the five.** The config carries the LFM2
  schema *verbatim*: every `block_*` and `conv_*` key identical to LFM2-2.6B,
  **all 30 `layer_types` identical**, hidden 2048, 30 layers, 32 heads / 8 kv,
  intermediate 10752, `conv_L_cache` 3. What is left over is packaging (`dtype`,
  `auto_map`, the `tie_*` pair), config-driven (vocab 128000, rope theta 1e7) —
  and one thing that is neither: an explicit `rank_config`.
* **The checkpoint is what disqualifies it** (weights index read 2026-09-13):
  layer 0 stores the dense SwiGLU form — `feed_forward.w1/w2/w3` — and
  **layers 1–28 do not**. They store `feed_forward.A2`, `A_shared`, `B1`, `B2`,
  `B3` plus `side_A2`, `side_A_shared`, `side_B1..B3`: the `rank_config`'s
  `SharedSwiGLULinear` (r_shared 1396, r2 1116, side_rank 8) realised in the
  tensors rather than a training-time detail that materialises on export.
* **Why an alias is wrong**: the dense names the readers know (`w1`/`w3`, ~18
  hits each in this repo) describe layer 0 only; `A_shared`, `side_B1` and
  `feed_forward.A2` have **0 hits** anywhere in the tree. An LFM2 mapping would
  read the two dense layers it recognises and have nothing for the 28 factorized
  ones.
* **Real support needs**: a materialisation (or runtime) path for
  `SharedSwiGLULinear`, alongside the plain dense block, then decode validation.

### `fidel` — `4E-AI/Fidel1.1-1B`

* **Class / model_type**: `FidelForCausalLM` / `fidel`.
* **Not a text transformer at all.** Its 359 tensors live entirely under a
  `policy.` prefix and the stack is bespoke (from the safetensors header, read
  by range request — the file is 5.6 GB and was never downloaded):
  * `policy.model.layers.N.mixer.mamba.*` — 88 tensors: the per-layer mixer is
    **Mamba**, not attention;
  * `policy.model.layers.N.moe.shared_fc1_gate` / `moe.w_gate` — a MoE with
    shared experts;
  * `policy.model.layer_adapters.N.base.{up,down}` and `.delta.{up,down}` — the
    per-layer rank adapters the config's `ranks` block describes (base 512,
    delta 256);
  * `policy.model.prompt_hyper_conditioner.*` (78 tensors) and
    `policy.model.prompt_cross_conditioner.*`;
  * `policy.model.contextual_prompt_v7/v8/v9.*` and `policy.chat_prompt.*` —
    four separate prompt-attention blocks;
  * `policy.model.lm_head.base.weight` + `lm_head.lora_a` — the head itself is
    base plus LoRA.
  The header's own metadata agrees with the config:
  `execution_contract: fidel_step9051_legacy_reference_fp32`.
* **Why an alias is wrong**: no engine family has mamba mixers + MoE + rank
  adapters + prompt conditioners, and `layer_adapters`,
  `prompt_hyper_conditioner` and `mixer.mamba` each have **0 hits** in this repo.
  There is no partial match to argue about.
* **Real support needs**: a scope decision first — this is a policy model, not a
  chat LM — and then the adapter/conditioner machinery.

### `zarya` — `ai-forever/Zarya-4B` (also -1.7B, -0.6B)

* **Class / model_type**: `Zarya` / `zarya`.
* **Shape**: 36 layers, H=2560, 32 heads / 8 kv, head_dim 128, intermediate 9728,
  vocab 151936, tied embeddings, rope 1e6 — llama-shaped on the surface, which
  is why the watcher's edit-distance guess proposed `zarya` → `RCPP_ARCH_ZAYA`.
* **Decisive evidence — the config is a diffusion LLM, not a Zaya MoE**: the
  official `config.json` carries `diffusion_attn_mode: causal`,
  `diffusion_loss_proportion: 0.5`, `diffusion_shuffle`, `noise_eps`,
  `noise_sorting`, `ordered_sampling`, `sample_t_override` / `sample_t_upper`,
  `grouped_noise` — a full-sequence diffusion/masking sampler. `RCPP_ARCH_ZAYA`
  is "Zaya MoE (Zyphra — MoE FFN with CCA attention)"; the Zaya configs carry
  `num_experts`/CCA keys, none of which appear here, and Zarya has no expert
  tensors to route. The two differ in the one thing a `rcpp_arch_from_string`
  mapping cannot express: the computation itself.
* **Why an alias is wrong**: mapping `zarya` onto ZAYA would route a diffusion
  sampler into the CCA-attention + MoE-FFN decode path — silent substitution,
  not a crash, exactly the `englishbase` / `vapor` failure mode above.
* **Real support needs**: a diffusion-LM sampler (or a loud refusal), not a
  one-line registry alias.

The common thread: each of these is *shaped* like a family the engine already
routes (`llama`, `gdn`, `kimi`, `lfm2`) — `fidel` only in the loosest sense, as a
Mamba/MoE hybrid — and each differs in a mechanism that changes the computation,
which is the one thing a `rcpp_arch_from_string` mapping cannot express. `vapor`
is the case worth remembering: from the config alone it looked like a one-line
alias, and only the tensors said otherwise.

**Reading a checkpoint without downloading it.** For a multi-GB
`model.safetensors`, the header is enough to settle this class of question and
costs one range request (follow redirects — `-L` — or you get the 302 body):

```sh
U=https://huggingface.co/<repo>/resolve/main/model.safetensors
H=$(curl -sSL -r 0-7 "$U" | python3 -c 'import sys,struct; print(struct.unpack("<Q", sys.stdin.buffer.read(8))[0])')
curl -sSL -r 8-$((8+H-1)) "$U" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(len(d), list(d)[:20])'
```

`<repo>/raw/main/model.safetensors.index.json` answers the same question in one
request when the model is sharded.

---

### `needle3` - `webmp3/Sakura-Needle3-ONNX`

Architecture class `Needle3ForCausalLM`, `model_type: needle3`, no `auto_map` - so the
census classes it as native, not custom code. It is a small research model shipped as an
ONNX export; no pinned backend (`hrx`, `npu`) implements the class, and an ONNX graph is
not a GGUF architecture any backend could claim. Reviewed 2026-10-06: **not an alias**.

### `sepia-char-mlp` - `LUSCAINK/SEPIA-0`

Architecture class `SepiaCharMLP`, `model_type: sepia-char-mlp`, no `auto_map`. Its
`config.json` is not a transformer configuration at all (`forward`, `vocab`, `embedding`,
`hidden` - a character-level MLP), so it cannot be an alias of any supported family.
Reviewed 2026-10-06: **not an alias**.

### `kairo` - `kairo-crypto-model/kairo-v1.5`

Architecture class `KairoForCausalLM`, `model_type: kairo`, no `auto_map` - so the census
classes it as native rather than custom code. Nothing in the pinned llama.cpp tree
mentions `kairo`, and no pinned backend (`hrx`, `npu`) implements the class. Reviewed
2026-10-06: **not an alias**.

### `grug_moe` - `open-athena/Grug-67B-A2B-Merge-Campaign2-DARE-TIES-02-2026.10.10`

Architecture class `GrugMoeForCausalLM`, `model_type: grug_moe`, no `auto_map`, so the
census classes it as native. It is the marin-community research MoE (`marin-community/marin`,
`experiments/grug/moe`; `lib/levanter/src/levanter/models/snowball.py`): 67B total, about 2B
active, 26 layers, hidden 2560, 20 heads with 5 KV heads, 256 routed experts (4 per token) plus
one shared expert, a 2048-token sliding window with a global layer every 4 (`global_every`),
and its own attention knobs (`qk_mult`, `sconv`, `grugmoe_attention_mode`). Transformers,
upstream llama.cpp and upstream vLLM have no implementation; it is served through marin's own
vLLM fork and loaded in training through `marin-community/MarinSkyRL`, which registers the class
itself. The checkpoint flagged (engine#381) is a DARE-TIES merge-campaign upload with almost no
downloads; the other uploads are the same group's training snapshots (`open-athena/Snowball-67B-A2B-*`,
`penfever/grug-67b-a2b-*`). No pinned backend (`hrx`, `npu`) implements the class, and the
`qk_mult` / `sconv` / local-global layout rules out treating it as a Mixtral- or Qwen-MoE
alias. Reviewed 2026-10-12: **not an alias**. Its `registry/significant.json` entry carries
`"watch": "report"`, so the census watcher lists new uploads of it as `. REVIEWED` and does
not alert; remove that field if an upstream backend gains the architecture.

### `hrm_text` - `zyr-AGENT/ZY-S1`

Architecture class `HrmTextForCausalLM`, `model_type: hrm_text`, no `auto_map` and
`library_name: transformers`, so the census classes it as native, not custom code. It is
Sapient's HRM-Text hierarchical-reasoning LM, in-tree in upstream Transformers
(`src/transformers/models/hrm_text/{configuration,modeling,modular}_hrm_text.py`, "The Sapient
AI Authors and the HuggingFace Inc. team"). The base `sapientinc/HRM-Text-1B` config (read
2026-10-15) is 128 layers of hidden 1536, 12 heads / 12 kv, head_dim 128, intermediate 4096,
vocab 65536, rope 10000, `num_layers_per_stack: 16`, `H_cycles: 2`, `L_cycles: 3`,
`L_bp_cycles: [0, 3]`, `embedding_scale` 39.19, `prefix_lm: true`; the flagged upload
`zyr-AGENT/ZY-S1` (created 2026-10-12, last modified 2026-10-14) is a 16-layer finetune of it
with the same `H_cycles` / `L_cycles` / `L_bp_cycles`.

**Why an alias is wrong**: `H_cycles` / `L_cycles` run a stack of layers
(`num_layers_per_stack`) several times per token and `L_bp_cycles` feeds the low-level stack
back through the high-level one, on a prefix-LM (`prefix_lm`, `embedding_scale`) schedule. No
supported family does that: the closest decoder stack would read the same tensor names and
silently compute a different function (each stack run once, no cycle), the silent-substitution
failure this page exists to prevent.

**Why it is not mapped**: no pinned backend accepts `hrm_text`. Checked 2026-10-15 on the
pinned submodule `third_party/llama.cpp` 0e255d77: no `hrm` in `src/llama-arch.cpp`,
`gguf-py/gguf/constants.py` or `convert_hf_to_gguf.py`, and no `conversion/hrm_text.py`, so
`tools/registry_build.py` finds neither a converter class nor a runnable GGUF architecture.
The HRX fork's patched tip `ad18320a` is also free of `hrm`. Upstream `ggml-org/llama.cpp`
master does have `LLM_ARCH_HRM_TEXT` ("hrm_text") and `conversion/hrm_text.py`, so a later pin
bump that reaches it maps the class automatically - at that point
`tools/registry_build.py --check-gaps` fails until this entry records why (`mapped_ok`).

**Not a one-off.** The HF `hrm_text` tag lists 60 models from 34 uploaders and the 2026-10-11
census snapshot counts 41 `HrmTextForCausalLM` models, including `sapientinc/HRM-Text-1B`
(14,437 downloads, 834 likes) and `danish-foundation-models/DFM-Mimir{,-v1.5}` (2,175 / 2,824
downloads). Reviewed 2026-10-15: **not an alias**. Its `registry/significant.json` entry
carries `"watch": "report"`, so the census watcher lists new uploads of it as `. REVIEWED` and
does not alert while no pinned backend can serve the class; remove that field (and record
`mapped_ok`) when the llama.cpp pin gains `hrm_text`.

* **Mapped since `2c178f44b`** (2026-11-13, the llama.cpp #327 pin engine#2138 moves to): `conversion/hrm_text.py` registers `HrmTextForCausalLM` as `hrm_text`, `src/llama-arch.cpp` registers `LLM_ARCH_HRM_TEXT`, and `src/models/hrm-text.cpp` builds its own graph: a second architecture, not an alias of a supported one.
  `registry/significant.json` records the same fact as a `mapped_ok` reason, so `--check-gaps` stays quiet.

### `dflash2` - `nchapman/Qwen3.5-4B-DFlash2` (also `arc-kumbhar/incoai-Qwen3.8-27B-DFlash2`)

Architecture class `DFlash2DraftModel`, no `auto_map` and `library_name: speculators` on the
nchapman upload, so the census classes it as native and it alerts. Both flagged checkpoints are
**speculative-decoding drafters, not standalone LMs** (nchapman's card: "DFlash2 speculative
drafter for Qwen/Qwen3.5-4B"). The 2026-10-16 tensor headers (81 tensors each, read by range
request) carry machinery no pinned backend runs:

* `candidate_selector.hidden_projection.weight`, `candidate_selector.predecessor_codebook`,
  `candidate_selector.successor_codebook` - the candidate selector (`selector_rank: 256`,
  `selector_top_k: 16`);
* `layers.N.attention_conv.{base_kernel,kernel_projection.weight}` and
  `layers.N.mlp_conv.{base_kernel,kernel_projection.weight}` - the short convolutions
  (`conv_group_size: 16`, `conv_kernel_size: 2`);
* `fc.weight`, `hidden_norm.weight`, `norm.weight` and the per-layer attention/MLP tensors.

The pinned `third_party/llama.cpp` 1a5dcba2 **does** have a DFlash draft architecture
(`@ModelBase.register("DFlashDraftModel")` in `conversion/qwen.py`, `model_arch =
MODEL_ARCH.DFLASH`, runtime `src/models/dflash.cpp`), but that is DFlash-1. Its converter reads
`dflash_config.{target_layer_ids,mask_token_id}` and the runtime requires `target_layers`
metadata; it has no `candidate_selector` or `*_conv` tensors and no handling for
`selector_rank`, `selector_top_k`, `conv_group_size`, `conv_kernel_size`,
`aux_hidden_state_layer_ids`, `sliding_window_non_causal` or the `speculators_config` block.
Registering DFlash2 under `DFlashDraftModel` therefore loads a draft that silently drops the
selector and convolution heads - the silent-substitution failure this page exists to prevent -
and the `nchapman` config does not even carry `target_layer_ids` under `dflash_config`, so the
pinned converter could not build a GGUF for it at all. Reviewed 2026-10-16: **not an alias**.
Its `registry/significant.json` entry carries `"watch": "report"`, so the census watcher lists
new uploads of it as `. REVIEWED` and does not alert; remove that field (and record `mapped_ok`)
when a pin bump reaches DFlash2 support (selector + conv heads, per-layer window) and its
converter class registers `DFlash2DraftModel`.

* **Mapped since `2c178f44b`** (2026-11-13, the llama.cpp #327 pin engine#2138 moves to): the condition above is met. `conversion/qwen.py` registers `DFlash2DraftModel` with `DFlashDraftModel` and writes `conv_kernel_size`, `conv_group_size`, `selector_rank`, `selector_top_k` and the `candidate_selector` codebooks; `src/models/dflash.cpp` loads the selector tensors and builds the conv and selector heads (`build_dflash2_conv`, `build_dflash2_selector`). The draft no longer drops them.
  `registry/significant.json` records the same fact as a `mapped_ok` reason, so `--check-gaps` stays quiet.

### `tashkeel_nano` - `ahmadsy/tashkeel-nano-1p1m`

Architecture class `DiacritizerModel`, `model_type: tashkeel_nano`, no `library_name` and no
`auto_map`, so the census classes it as native. It is **not a causal LM**: its `config.json`
carries `causal: false`, `num_classes: 15` (the diacritic labels), `vocab_size: 171`,
`hidden_size: 64`, 18 layers, 2 KV heads, and a windows/decoding block (`window: 256`,
`stride: 128`, `arm: centered`). The repo ships its own `tashkeel_nano/` package
(`model.py`, `inference.py`, `labels.py`), so the class is served by that code, not by any
backend. No pinned backend registers `tashkeel_nano` and no supported family is a
fixed-window, 15-class tagger. Reviewed 2026-10-16: **not an alias**. Its
`registry/significant.json` entry carries `"watch": "report"`.

### `mbart` - `nhatho1999/orthomni-codeco`

Architecture class `MBartForConditionalGeneration`, `model_type: mbart`, `library_name:
ctranslate2`. It is an **encoder-decoder seq2seq** model - `is_encoder_decoder: true`, 12
encoder + 12 decoder layers, `d_model: 1024`, 16 heads per side, `BartphoTokenizer` - and the
upload is a CTranslate2/ONNX export with no PyTorch weights (`ct2/model.bin`,
`onnx/encoder_model.onnx`, `onnx/decoder_model_merged.onnx`). The engine's backends are
decoder-only text decoders (the HRX llama.cpp route and the NPU lanes), and the pinned
`third_party/llama.cpp` 1a5dcba2 registers no `mbart`/`bart` converter class or GGUF
architecture, so no pinned backend accepts the class. It is not an alias of any supported
family either - nothing the engine runs is an encoder-decoder. Serving it would need a
translation/seq2seq route the engine does not have, not a mapping. Reviewed 2026-10-16:
**not an alias**. Its `registry/significant.json` entry carries `"watch": "report"`, so the
census watcher lists new uploads as `. REVIEWED` and does not alert; remove that field (and
record `mapped_ok`) if a pinned backend ever grows an encoder-decoder route that accepts
`mbart`.

### `blind_decoder` - `Vi-LAB/KenT_0.5B_Base`

Architecture class `BlindForCausalLM`, `model_type: blind_decoder`, no `auto_map`,
`library_name: transformers`, so the census classes it as native. It is the only upload (0
downloads, 0 likes, created 2026-10-16) and the repo is internally inconsistent: `config.json`
declares `architectures: ["BlindForCausalLM"]` and `model_type: "blind_decoder"`, but the
shipped `configuration_kent.py` sets `model_type = "kent"` and `modeling_kent.py` defines
`KenTForCausalLM`; `BlindForCausalLM` is defined nowhere in the repo and there is no
`auto_map`, so stock Transformers sees an unknown model type with no remote code and cannot
load it (upstream Transformers has no `blind_decoder` module). The architecture itself is
bespoke, not a rename: 31 layers, `embed_dim: 1024`, 8 heads, vocab 50257, with
**Compressed-QK attention** (q/k head_dim 64 against a 128-dim value head) and **gated key
refinement** - `k = softmax(G G^T / sqrt(d)) K_raw` over a separate gate projection, before
RoPE - plus RMSNorm and a SwiGLU MLP (intermediate 2816). No supported family computes that
refinement; the closest decoder stack would read the same tensor names and silently compute a
different function. Reviewed 2026-10-16: **not an alias**. Its `registry/significant.json`
entry carries `"watch": "report"`; remove that field (and record `mapped_ok`) if a backend
implements the class.

### `sn38-nanochrono` - `tensin320/round14_5_114_fitleech_sn38-2023-01`

Architecture class `NanochronoForCausalLM`, `model_type: sn38-nanochrono`, no `auto_map` and
`library_name: transformers`, so the census classes it as native. The repo carries **no modeling
code at all** (only `config.json`, `generation_config.json`, `model.safetensors`, the tokenizer
and a README), and upstream Transformers has no `nanochrono`/`chrono` module, so nothing can
load it as published. Its config (read 2026-10-16) is 28 layers, hidden 1792, 14 heads / 14 kv,
vocab 32768, `layer_types` of 3 sliding + 1 full attention per group, `sliding_window: 512`,
`max_position_embeddings: 2048`, `final_logit_softcapping: 15.0`, `attention_multiplier: 1.2`,
`use_cache: false`, `tie_word_embeddings: false` - plus machinery no supported family has:
`tap_layer: 14`, `aux_layers` (every other layer), `aux_gate_dim: 12` and `mix_gate_dim: 24`,
the ChronoLLM/year-cutoff tap-and-gate stack the tags (`chronollm`, `year-cutoff`) name. There
is no pinned-backend mapping and no alias to claim: the tap/aux-gate path changes the
computation, so a plain decoder stack would be silent substitution. Reviewed 2026-10-16:
**not an alias**. Its `registry/significant.json` entry carries `"watch": "report"`; remove
that field (and record `mapped_ok`) if a backend implements the class.

### `muse_spark` - `Interchained/Muse-Spark-Open-816B-A42B-GGUF`

Architecture class `MuseSparkForConditionalGeneration`, `model_type: muse_spark`: Meta's
Muse Spark Open (`meta-models/Muse-Spark-Open-816B-A42B`, created 2026-09-15, gated by
manual approval), a 62-layer text model with vision and audio towers. The flagged upload is
a GGUF conversion (F16, Q4_0, Q4_K_M, Q5_K_M) whose header (read 2026-10-17 by range request)
declares `general.architecture = muse-spark`: 256 experts, 8 used, `moe_latent_size: 4096`
(experts run in a 4096-wide latent, like Nemotron 3 Super's `ffn_latent_down`/`ffn_latent_up`),
`expert_gating_func: 2`, hidden 8192, 128 heads / 16 kv, head_dim 64, sliding window 2048 with
one full-attention layer in four (`sliding_window_pattern`), `final_logit_softcapping: 20.0`,
`logit_scale` 0.177, context 1,048,576, `gpt-4o` pre-tokenizer.

**Why an alias is wrong**: the latent-space experts, the per-layer rope schedule
(`layer_rope_theta` 0 on the full-attention layers) and the softcapped logits change the
computation; no supported family has that combination, so mapping it to a Llama 4 or
Nemotron-H shape would be silent substitution.

**Why it is not mapped**: the pinned `third_party/llama.cpp` 1a5dcba2 has no `muse-spark`
architecture (it has the `moe_latent_size` key and the latent tensors only for Nemotron 3
Super). Upstream `ggml-org/llama.cpp` added it on 2026-10-15 in ba3c05f71 ("model: add Muse
Spark Open (text, vision and audio)", #30616: `LLM_ARCH_MUSE_SPARK`, `src/models/muse-spark.cpp`,
`conversion/muse_spark.py`), after the fork's last upstream sync, so a later fork sync that
reaches it maps the class automatically - at that point `tools/registry_build.py --check-gaps`
fails until this entry records why (`mapped_ok`).

**Not a one-off, but not servable here.** The HF `muse_spark` tag lists 23 models (Meta's
base and NVFP4, unsloth, mlx-community, intel-ai INT4, amd Quark-MXFP4). Even its smallest
GGUF (Q4_K_M, ~500 GB) is about four times the 128 GB Strix Halo, so the gap costs nothing on
the target box today. Reviewed 2026-10-17: **not an alias**. Its `registry/significant.json`
entry carries `"watch": "report"`, so the census watcher lists new uploads as `. REVIEWED` and
does not alert; remove that field (and record `mapped_ok`) when the pin gains `muse-spark`.

* **Mapped since `2c178f44b`** (2026-11-13, the llama.cpp #327 pin engine#2138 moves to): `conversion/muse_spark.py` registers `MuseSparkForConditionalGeneration` as `muse_spark`, `src/llama-arch.cpp` registers `LLM_ARCH_MUSE_SPARK`, and `src/models/muse-spark.cpp` builds its own graph.
  `registry/significant.json` records the same fact as a `mapped_ok` reason, so `--check-gaps` stays quiet.

### `glm5_next` - `azampatti/GLM-5.3-Flash-AZ` (also `zai-org/GLM-5.3-Flash`)

Architecture class `Glm5NextForConditionalGeneration`, `model_type: glm5_next`, no `auto_map` and
`library_name: transformers`, so the census classes it as native and it alerts. The flagged upload
is a 4-bit auto-round derivative of `Intel/GLM-5.3-Flash-W4A16-AutoRound`; the release itself is
zai-org's GLM-5.3-Flash.

**Shape** (configs read 2026-10-23, `text_config`): 45 layers, hidden 4096, 64 heads, vocab
154880, 288 routed experts with 4 used plus 1 shared (`moe_intermediate_size` 2048,
`first_k_dense_replace` 3), DeepSeek-style MLA (`kv_lora_rank` 512, `qk_nope_head_dim` /
`qk_rope_head_dim`, `mla_use_nope`), `index_topk` 2048 with 32 index heads, and
`num_nextn_predict_layers: 1` (MTP). The top level wraps a `text_config` plus a `vision_config`
and image/video token ids, so the class is a VLM wrapper, not a bare decoder.

**Machinery no pinned family runs**:

* `layer_types` is a **34 + 11 hybrid** - 34 `linear_attention` layers (KDA:
  `linear_attn_config.kda_layers`, `gate_lower_bound` -5.0, `short_conv_kernel_size` 4, head_dim
  128) and 11 `deepseek_sparse_attention` layers (`full_attn_layers` 3/7/11/.../43, all with
  `indexer_types: full`).
* `hc_mult` 4, `hc_sinkhorn_iters` 20, `hc_eps` 1e-6 - hyper-connections, i.e. the residual stream
  is a 4-wide Sinkhorn-normalised expansion rather than one residual per layer.
* `index_kpool` 4 with `index_kpool_compress` and `index_kpool_always_select_tail` - the sparse
  attention's key pool is compressed and a tail is always selected, which the fork's GLM-5.2
  indexer does not implement.

**Why an alias is wrong**: the pinned fork's GLM-5.2 path (`GlmMoeDsaForCausalLM` ->
`LLM_ARCH_GLM_DSA`, `src/models/glm-dsa.cpp`) is an MLA + DeepSeek-sparse-attention stack on
**every** layer: it reads the MLA, `indexer_top_k` and `indexer_types` keys and assumes each layer
runs that attention. The fork's KDA support is Kimi's (`LLM_ARCH_KIMI_LINEAR`, `LLM_KV_KDA_HEAD_DIM`,
the Kimi converter), and nothing in the tree reads `hc_mult` / `hc_sinkhorn_iters` for a GLM model
(only `dsv4_hc_mult` on DeepSeek V4 / qwen4exp). Mapping `glm5_next` onto `glm-dsa` would run 34
KDA layers as full sparse attention, drop the hyper-connection expansion and ignore the compressed
k-pool - tokens out, a different function in: the silent-substitution failure this page exists to
prevent. Mapping it onto `kimi-linear` would drop the DSA layers and the indexer instead.

**Why it is not mapped**: the pinned `third_party/llama.cpp` af04c9f2 has no `glm5-next` at all -
no `@ModelBase.register("Glm5NextForConditionalGeneration")` in `conversion/glm.py` (it registers
`Glm4ForCausalLM`, `Glm4vForConditionalGeneration`, `GlmOcrForConditionalGeneration`,
`Glm4MoeForCausalLM`, `Glm4vMoeForConditionalGeneration`, `Glm4MoeLiteForCausalLM`,
`GlmMoeDsaForCausalLM`, `SolarOpenForCausalLM`), no `glm5-next` in `src/llama-arch.cpp`'s
`LLM_ARCH_NAMES` (`glm4`, `glm4moe`, `glm-dsa` only) and no `src/models/glm5-next.cpp`. Upstream
`ggml-org/llama.cpp` added it in #27773 (`649dcb10`, 2026-09-30, `LLM_ARCH_GLM5_NEXT`,
`src/models/glm5-next.cpp`, `MODEL_ARCH.GLM5_NEXT` in the GLM converter) and the MTP follow-up
PR #29928 (`b9acf138`, 2026-10-07) - both after the fork's last upstream sync, so a later fork sync
that reaches them maps the class automatically. At that point `tools/registry_build.py
--check-gaps` fails until this entry records why (`mapped_ok`), which is the intended prompt for a
person to confirm the sync really brought the KDA + DSA + hyper-connection layers before the class
counts as supported. Reviewed 2026-10-23: **not an alias**. Its `registry/significant.json` entry
carries `"watch": "report"`, so the census watcher lists new uploads as `. REVIEWED` and does not
alert; remove that field (and record `mapped_ok`) when the pin gains `glm5-next`.

* **Mapped since `2c178f44b`** (2026-11-13, the llama.cpp #327 pin engine#2138 moves to): `conversion/glm.py` (text) and `conversion/qwen3vl.py` (the vision tower) register `Glm5NextForConditionalGeneration`, `src/llama-arch.cpp` registers `LLM_ARCH_GLM5_NEXT` with its KDA + MLA cache layout in `src/llama-model.cpp`, and `src/models/glm5-next.cpp` builds its own graph.
  `registry/significant.json` records the same fact as a `mapped_ok` reason, so `--check-gaps` stays quiet.

### 2026-10-27 batch (engine#619)

All four classes in that census run are reviewed below. The mirror the run named for
`GraniteSwitchForCausalLM` (`cestaristudio/granite-switch-4.1-3b-preview`) is gated, so that one
listing stays unclassifiable and is listed under *Unverifiable: gated configs*; the class itself
is IBM's own and its configs are public, so it is reviewed here from
`ibm-granite/granite-switch-4.1-*`. None of the four is registered by the pin: `git grep` over
`third_party/llama.cpp` `e7e5cd08` for `LiveMemForCausalLM`/`livemem`,
`CDMMoELMPoincare`/`cdm_moe_poincare` and `Senryu2ForCausalLM`/`senryu2` returns nothing, and the
same grep over the pin `main` carries now (`40c4ccb7`, re-checked 2026-10-29) returns nothing for
those three or for `GraniteSwitchForCausalLM`/`granite_switch` either, so no pinned backend reads
them and a mapping would be a claim the engine cannot honour.

The same run also printed the REMOTE-CODE families `KeuralMoECausalLM`,
`LNewqForConditionalGeneration`, `Newq1ForConditionalGeneration` and
`NewqForConditionalGeneration`. Those are not significant gaps and are not in
`registry/significant.json`: they are recorded under *If a family is a variant* instead, because
what they need is a converter registration (a renamed class), not a review of a new architecture.

### `livemem` - `Popbones/LiveMem-RL-mlx-q4-backbone`

Architecture class `LiveMemForCausalLM`, `model_type: livemem`, `library_name: livemem-mlx`, no
`auto_map` (the censused upload is MLX-format weights: `model.safetensors` + `manifest.json`,
vendored `livemem-mlx` runtime). The config is a plain dense decoder - `hidden_size` 2560,
`intermediate_size` 9728, `head_dim` 128, every entry of `layer_types` is `full_attention`, Qwen2.5
vocab ids (151643/151645) - so the machinery is unremarkable; what is missing is the format and
the registration, not the layers. Serving it needs an MLX dequant and a converter, and the pin has
neither. Reviewed 2026-10-27: **not an alias**. Its `registry/significant.json` entry carries
`"watch": "report"`.

### `cdm_moe_poincare` - `DuoNeural/Lattice-7-Hermes-CDM-Poincare-Instruct`

Architecture class `CDMMoELMPoincare`, `model_type: cdm_moe_poincare`, no `auto_map`,
`library_name: transformers`. Not an alias for a structural reason: attention runs in a Poincare
ball (`geometry: poincare`, learnable `curvature: 1.4427`) and a `telepathy` gate
(`beta_tele: 0.5`) mixes it, neither of which any pinned family implements; the rest is small
(`d_model` 768, 8 layers, 12 heads, 4 experts, `teacher: Qwen/Qwen3.5-4B`, 629M params). The repo
ships `lattice7_hermes-q8-attn-q6-rest-text.gguf`, but a GGUF of an architecture no converter
knows is not loadable by the pinned runtime - the metadata would name an arch
`src/llama-arch.cpp`'s `LLM_ARCH_NAMES` does not have. Reviewed 2026-10-27: **not an alias**. Its
`registry/significant.json` entry carries `"watch": "report"`.

### `senryu2` - `KerzgrAI/Senryu-2.2-1B`

Architecture class `Senryu2ForCausalLM`, `model_type: senryu2`, `library_name: tiny_gdn`, no
`auto_map`, and the weights come with the repo's own `inference.py` plus
`ngram_tables.safetensors` - the class is served by that code, not by any backend. Its
`layer_types` are a 3+1 hybrid of `gdn2` and `parallax` (`full_attention_interval` 4,
`attention_layer_type: parallax`, `kda_lower_bound` -5.0, `linear_conv_kernel_dim` 4,
`allow_negative_eigenvalues: false`): the GDN2 half is the class this page reviews elsewhere, but
`parallax` attention and the n-gram tables are not in the pin, so `gdn2` would be a partial
substitution, not an alias. Reviewed 2026-10-27: **not an alias**. Its `registry/significant.json`
entry carries `"watch": "report"`.

### `granite_switch` - `ibm-granite/granite-switch-4.1-3b-preview` (also -8b, -30b)

Architecture class `GraniteSwitchForCausalLM`, `model_type: granite_switch`, no `auto_map`,
`library_name: transformers`. `registry/census.json` (2026-10-29) counts **17** models of this
class, so it is not a one-off: `ibm-granite/granite-switch-4.1-{3b,8b,30b}` are public and the
family already ships GGUFs (`ibm-granite/granite-switch-4.1-8b-GGUF`, whose
`general.architecture` is `graniteswitch`).

* **Shape**: 42 layers (30b: 66), hidden 2560 (8b/30b: 4096), 40 heads / 8 kv (8b/30b: 32/8),
  vocab 100365 (8b/30b: 100355), every entry of `layer_types` `full_attention`,
  `num_local_experts: 0` with a leftover `num_experts_per_tok: 2` - i.e. dense, all-attention
  Granite.
* **What it adds**: the model is a *stack of LoRA adapters switched per token*, not one set of
  weights. The config carries `num_adapters`, `adapter_names`, `adapter_ranks`,
  `max_lora_rank`, `lora_target_modules`, `switch_head_dim`, `control_token_gain`,
  `dual_stream`, `cross_stream_rank`, `ms_code_*`/`ms_memory_gain`, `asr_*` and
  `adapter_token_ids`/`adapter_substitute_token_ids`. Upstream's converter puts that in one
  sentence (`conversion/granite.py`: "Dense, all-attention Granite with N per-token embedded
  LoRA adapters, stacked over the adapter dim with a zero adapter at slot 0 (N = num_adapters +
  1)") and additionally writes `adapter_count`, `adapter_lora_rank`, `adapter_token_ids_*`,
  `adapter_router_gain` and, for `ibm-granite`'s `decision` adapter, a `granite_switch` decision
  type; `num_hidden_layers` also counts *weightless switch layers* that carry no tensors, and
  the converter has to derive the real block count from the tensor names.
* **Why an alias is wrong**: the nearest supported families are `granitehybrid`
  (`GraniteMoeHybridForCausalLM`), `granitemoe` and `granite`, and none of their loaders has an
  adapter stack, a router gain or a switch layer: loading a checkpoint through them would keep
  one adapter's weights and silently drop the rest, which is the silent-substitution failure
  this page exists to prevent. Renaming it to `granitehybrid` would also lose the ASR path.
* **Why it is not mapped**: the pinned backend has nothing to map to. At `40c4ccb7`
  `conversion/granite.py:17-379` makes six `@ModelBase.register` calls covering eight class
  names (`GraniteForCausalLM`, `GraniteMoeForCausalLM`, `GraniteMoeSharedForCausalLM`,
  `GraniteMoeHybridForCausalLM`/`BambaForCausalLM`,
  `GraniteSpeechForConditionalGeneration`, `GraniteSpeechPlusForConditionalGeneration`,
  `Granite4VisionForConditionalGeneration`), `src/llama-arch.cpp` has `granite`, `granitemoe`
  and `granitehybrid` but no `graniteswitch` (nor `granite_swa`), `src/models/` has
  `granite.cpp`, `granite-moe.cpp` and `granite-hybrid.cpp` and no `granite-switch.cpp`, and
  `gguf-py` has no `GRANITE_SWITCH` at all - as expected, since `registry/architectures.json`
  is generated from that tree.
* **Where the support is**: upstream `ggml-org/llama.cpp` `157b81fe` ("model : Granite-Switch
  Architecture", #25107, 2026-08-10) registers the class, adds `LLM_ARCH_GRANITE_SWITCH` /
  `"graniteswitch"` and the mapping case. That is *older* than the pin's tip (2026-10-25), so a
  fork sync is what brings it, and `tools/registry_build.py --check-gaps` then fails until this
  entry records why (`mapped_ok`) and someone confirms the loaded adapters really switch before
  the class counts as supported. Reviewed 2026-10-29: **not an alias**. Its
  `registry/significant.json` entry carries `"watch": "report"`, so the census watcher lists new
  uploads as `. REVIEWED` instead of filing an issue; remove that field (and record `mapped_ok`)
  when the pin gains `graniteswitch`.

* **Mapped since `2c178f44b`** (2026-11-13, the llama.cpp #327 pin engine#2138 moves to): `conversion/granite.py` registers `GraniteSwitchForCausalLM` as `graniteswitch`, `src/llama-arch.cpp` registers `LLM_ARCH_GRANITE_SWITCH`, and `src/models/granite-switch.cpp` builds its own graph.
  `registry/significant.json` records the same fact as a `mapped_ok` reason, so `--check-gaps` stays quiet.

### 2026-11-05 batch (engine#619)

Two classes were reported `UNCOVERED` on 2026-11-05: `Ernie5_5_MoeForCausalLM` (3 models in
`registry/census.json`, e.g. `ml-resources/ERNIE-5.5-Flash-Base`) and `Factorial` (2 models, e.g.
`bull220202/Factorial_Base_Tiny_300M_Ver_LM`). Neither is registered by the pin the registry was
generated from, `third_party/llama.cpp 4a375bf2d` (2026-11-05): `git grep` over that tree for
`Ernie5_5` / `ernie5_5` returns nothing, and `Factorial` matches neither a converter class nor a
`MODEL_ARCH` constant. `registry/architectures.json`, generated from that pin, therefore has no
entry to map (`tools/registry_build.py --check` is clean on it), and a mapping added by hand would
claim a model no backend loads. Both are reviewed below as **not aliases**. Their
`registry/significant.json` entries carry `"watch": "report"`, so the watcher prints new uploads
as `. REVIEWED` instead of alerting; remove that field and record `mapped_ok` when a pin learns the
class.

The configs were read on 2026-11-06 through the same HF routes the watcher uses (the listing's
inline `config` and the repo's own `config.json`; metadata only, no weights).

#### `ernie5_5_moe` - `ml-resources/ERNIE-5.5-Flash-Base`

* **Class / model_type**: `Ernie5_5_MoeForCausalLM` / `ernie5_5_moe`, `library_name:
  transformers`, no `auto_map`. Shape: 43 layers, hidden 4096, 64 heads / 1 kv, `head_dim` 512,
  vocab 201216.
* **What it adds**: hybrid MLA + sparse attention (`hybrid_mla_attention: mqa_dsa`,
  `q_lora_rank` 1024, `kv_lora_rank` 512, an `index_topk` 2048 indexer with 64 heads at
  `index_head_dim` 128, `experimental_attention_variant: dsv4_hybrid`), hyper-connections
  (`enable_hyper_connections`, `hc_mult` 4, `hc_sinkhorn_iters` 20), latent MoE (512 routed
  experts, top-10, one 2048-wide shared expert, `moe_latent_size` 2048,
  `moe_split_feature_routing`), `situ` activation, a per-layer `compress_ratios` list (128,
  with -2 marking the layers that compress none), `o_groups` 8 with `o_lora_rank` 1024, one
  NextN/MTP layer, 1048576-position YaRN (`factor` 16) and fp8 weights.
* **Why an alias is wrong**: the only mapped ERNIE family is `Ernie4_5_MoeForCausalLM` ->
  `ernie4_5-moe` (`conversion/ernie.py:75`, `src/llama-arch.cpp:122`), a plain transformer: its
  converter reads `moe_num_experts` / `moe_k` / `moe_layer_interval` and splits `qkv_proj`, and
  it has no DSA indexer, no hyper-connection residuals, no latent MoE and no `situ`. Loading an
  ERNIE 5.5 checkpoint through it would keep the dense/MoE skeleton, silently drop all of that,
  and produce tokens - the silent substitution this page exists to prevent.
* **Why it is not mapped**: the pin has no `ernie5_5` anywhere - `conversion/ernie.py` registers
  `Ernie4_5_*` and the OCR classes only, `gguf-py` has `ERNIE4_5` / `ERNIE4_5_MOE`, and
  `src/llama-arch.cpp` has `ernie4_5` / `ernie4_5-moe` - so the generated registry has nothing
  to read the class from.
* **Real support needs**: a new architecture (hybrid MLA + DSA indexer, hyper-connections, latent
  MoE, `situ`) validated against reference logits; the text tower is what a decoder route would
  take.

#### `factorial` - `bull220202/Factorial_Base_*`

* **Class / model_type**: `Factorial` / `Factorial` (the config's own spelling), no
  `library_name` and no `auto_map`. `registry/census.json` counts 2 models:
  `bull220202/Factorial_Base_Tiny_300M_Ver_LM` (302,239,232 params) and
  `bull220202/Factorial_Base_1.8B_Semi_Tiny` (1,889,656,832).
* **Not a decoder at all**: the config carries no attention, head or embedding wiring. It has
  `TotalParam`, `input_dim` / `hidden_dim` 256, `num_hidden_layers` 384, `block_size` 16,
  `weight_dim` (32768 / 4166668), `selection_size` 1024 and a `factorial_config`
  (`selection_method: factorial`, `weight_storage: memmap`, `memmap_enabled`). The weights are
  `Factorial_Pretrain.pt` plus a `factorial_weights.dat` memmap segment, the repo carries its own
  `factorial_train.py` / `chat.py`, and the tokenizer is SentencePiece (`spm.model`,
  `spm.vocab`). No Transformers implementation exists or is implied: the repo's code is what
  runs it.
* **Why an alias is wrong**: there is no attention stack to map to. The nearest thing the
  registry can name is some other decoder, and a checkpoint with none of that decoder's tensors
  loaded through it is not a quantisation or a rename, it is a different computation.
* **Why it is not mapped**: no pinned converter or runtime reads `Factorial` (the grep above
  returns nothing), so the generated registry has no entry.
* **Watcher note**: the class alerts as `!! UNCOVERED (new class)` rather than `. REMOTE-CODE`
  because the config omits `library_name`: the watcher's custom-code rule needs either
  `auto_map` or a non-Transformers `library_name` to classify it as repo code. It is recorded
  here as reviewed, report-only, so a re-upload of the family does not file a new issue.
* **Real support needs**: none planned. Serving it means implementing the repo's own memmap
  selection scheme, which the GGUF and Q4NX routes have no slot for.

### 2026-11-06 batch (engine#1253)

Two classes were reported `UNCOVERED` on 2026-11-06: `Lfm3ForCausalLM` (3 newest models, e.g.
`D0zy/essay-model-merged`; `registry/census.json` counts 96 in the full sweep) and
`NeedleForToolCalling` (1 newest, e.g. `Amdkn7/needle3`; 14 in the census). Neither is registered
by the pin the registry was generated from, `third_party/llama.cpp 710c7c23` (2026-11-05):
`git grep` over that tree for `Lfm3` / `lfm3` and for `Needle` returns nothing: `gguf-py` has
`LFM2` / `LFM2MOE` but no `LFM3`, and no `NEEDLE` `MODEL_ARCH` at all, while `src/llama-arch.cpp`
names `lfm2` / `lfm2moe` and neither new architecture.
`registry/architectures.json`, generated from that pin, therefore has no entry to map
(`tools/registry_build.py --check` is clean on it), and a hand-written mapping would claim a model
no backend loads. Both are reviewed below as **not aliases** and their
`registry/significant.json` entries carry `"watch": "report"`, so the watcher lists new uploads
as `. REVIEWED` instead of alerting; remove that field and record `mapped_ok` when a pin learns the
class.

The configs were read on 2026-11-06 through the same HF routes the watcher uses (the listing's
inline `config` and the repo's own `config.json`; metadata only, no weights).

#### `lfm3` - `LiquidAI/LFM3-1.7B`, `D0zy/essay-model-merged`

* **Class / model_type**: `Lfm3ForCausalLM` / `lfm3`, `library_name: transformers`, `auto_map` to
  `configuration_lfm3` / `modeling_lfm3` (custom code). The 2026-11-06 walk counted 3 uploaders,
  which is the threshold at which a custom-code class starts alerting, and LiquidAI's own
  checkpoint is public, so the class was reviewable.
* **Shape** (`LiquidAI/LFM3-1.7B`): 24 layers, hidden 2048, 16 heads / 4 kv, `head_dim` 128,
  vocab 128000, tied embeddings, 262144 positions. `layer_types` is a 2-conv + one-attention
  repeating schedule with both `full_attention` and `sliding_attention` (`sliding_window` 256),
  `conv_L_cache` 7, `use_sandwich_norm` on, and per-attention-type `rope_parameters`
  (`partial_rotary_factor` 0.5 with `rope_theta` 10^6 on full attention; 10^4 on sliding layers).
* **Why an alias is wrong**: the mapped LFM family is LFM2 (`Lfm2ForCausalLM` -> `lfm2`,
  `Lfm2MoEForCausalLM` -> `lfm2moe`) with `conv_L_cache` 3, no `sliding_attention` layers, no
  partial rotary, no sandwich norm and untied embeddings. Loading an LFM3 checkpoint through the
  LFM2 path would keep the conv/attention skeleton, normalise at the wrong points and drop the
  sliding/partial-rotary attention, and still produce tokens - the silent substitution this page
  exists to prevent.
* **Why it is not mapped**: the pin has no `lfm3` (no converter class, no `MODEL_ARCH`, no
  `LLM_ARCH_*`), so the generated registry has nothing to read the class from.
* **Real support needs**: a new GGUF architecture (sandwich norm, sliding attention with partial
  rotary, 7-tap conv) in the pinned backend, validated against HF reference logits. The family is
  already 96 models in the census, so this is worth its own issue rather than an alias.

* **Mapped since `2c178f44b`** (2026-11-13, the llama.cpp #327 pin engine#2138 moves to): `conversion/lfm3.py` registers `Lfm3ForCausalLM` as `lfm3`, `src/llama-arch.cpp` registers `LLM_ARCH_LFM3`, and `src/models/lfm3.cpp` builds its own graph: not an alias of `lfm2`/`lfm2moe`.
  `registry/significant.json` records the same fact as a `mapped_ok` reason, so `--check-gaps` stays quiet.

#### `needle` - `Amdkn7/needle3`

* **Class / model_type**: `NeedleForToolCalling` / `needle`, `library_name: cactus-compute`,
  no `auto_map`, `name_or_path: Cactus-Compute/needle3`, `engine_version` 3.1.0. The library is
  Cactus's own on-device runtime, which the watcher's non-Transformers list does not name, so the
  census counts the class as native.
* **Not a Transformer**: 20 layers, hidden 768, 12 heads / 2 kv with separate `qk_head_dim` 48 and
  `value_head_dim` 64, vocab 8192, 121M params, GQA with a 1024-token sliding window and a
  256-token KV window, `mlp: hadamard`, an `extras` block (`engram` sites/orders/slots 18432,
  `global_attention_layers`, `qkv_conv_taps`, `mhc_lanes`, a `confidence` head), and a
  `quantization` block (`cactus-quants`, `embedding=4,mhc=4,default=2`, 8-bit KV and activations).
  It ships `needle3.cact` plus `checkpoints/needle3.safetensors`, and its deployment is a
  "self-contained C++ / WebAssembly" runtime - the `.cact` container is the deployed format.
* **Why an alias is wrong**: nothing in the pinned stack reads the `.cact` container or the cactus
  quantisation, and the MLP is a Hadamard transform with engram lookups, not the gated MLP any
  supported family has. Mapping it to another decoder would advertise a model whose weights this
  engine cannot even dequantise.
* **Why it is not mapped**: no pinned converter or runtime reads `needle` (the grep above), so the
  generated registry has no entry.
* **Not the `needle3` class reviewed above**: `Needle3ForCausalLM` (`model_type: needle3`) is a
  different class from a different publisher, reviewed in its own section; this one declares
  `model_type: needle` and is served by the Cactus runtime.
* **Real support needs**: none planned for this engine - it would take the Cactus container format,
  its quantisation and that runtime. Recorded as a reviewed gap, not an alias, so the family does
  not file a daily issue.

## Unverifiable: gated configs

A gated repository cannot be classified at all: the watcher's listing carries no config for it, so
the class is unknown and the census counts it as **unverifiable** rather than guessing it. The
watcher sends a token when one is in the environment. `tools/census_watch.py`'s `hf_token()` reads
`HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN` (the name `huggingface_hub` writes), and
`request_headers()` adds `Authorization: Bearer <token>` when either is set and non-empty. No token
*file* is read: the standard `~/.cache/huggingface/token` is never consulted, so a token that only
lives in that file changes nothing - export one of the two variables for the process that runs the
watch (`scripts/census-watch.sh` passes its environment through to `tools/census_watch.py`). With
neither set, the request is the user agent alone (`1bit-census-watch`), byte-identical to what the
watcher always sent, and a gated row stays unverifiable: reported the first time it is seen,
remembered in the state file, and never an alert, so it does not move the exit code. The header
goes on the architecture walk's listing pages (`hf_get_page`) only; the FastFlowLM org listing,
repo details and release pages (`get_json`) still send the user agent alone. A rejected token is not
fatal: a `401` in `hf_get_page` sets `_AUTH_REJECTED`, warns `the token was rejected (401);
continuing without it` on stderr, and retries that page anonymously, and the rest of the run stays
unauthenticated rather than dying - a stale token costs a line of stderr, not the sweep. HF answers
the listing `200` even with an invalid Bearer (measured 2026-10-29: `GET /api/models` returns `200`
with a bad token, only `GET /api/whoami-v2` returns `401`), so that fallback is defensive: the
watcher calls no endpoint that distinguishes a valid token from a bad one.

Long-standing: `WaveMatrix/Qwen3-VL-8B-Instruct-GPTQ-Int4` is unverifiable on every run.

From the 2026-10-27 census (engine#619): `cestaristudio/granite-switch-4.1-3b-preview` - the
repo listing is gated (`Access to model ... is restricted`), so with no token in the environment
the listing carries no config and the row stays **unverifiable** (reported once, remembered, no
alert), not counted as an uncovered class. The *class* it would have named is no longer unknown: it
is IBM's `GraniteSwitchForCausalLM`, reviewed from `ibm-granite`'s public repos under
`granite_switch` above, which is what the census now reports for that family. A token the repo has
been granted access to puts the config in the listing and the row is classified like any other -
`!! UNCOVERED` only if the pin does not map it; that has not been observed with a working token.

The 2026-10-22/23 watcher run behind engine#447 listed twelve, all unverifiable for the same
reason - the watcher sent no token on that run:

`Chandangepala/spendai-gemma3-1b`,
`DrJohnCode/NebulaText`,
`Elevatormusic/DeepSeek-V4.1-Flash-1017-2x-DGX-Spark-TensorFold-2x-Faster`,
`ModaLeap/qwen3-4b-instruct-2507-onnx`,
`ReadyArt/Wicked-Tutu-31B`,
`dimitarpg13/semsimula-ladder-live-owt-d384-l2-attention-potential-rfqk-norc`,
`executorch-community/Gemma-3-1B-IT-ExecuTorch-WebGPU`,
`gostar77/qwen3.8-flash-next-radiance-q5-w5dn64-bf16ple`,
`japanese-data-analyze/JMicro-10M-chat-research-20261018`,
`seoan1024/Hanok-LLM`,
`tasmaikeni13/algebraic-transformer`,
`zendevvv/odoko-gemma3-1b`.

None of them is evidence of an unmapped class: until a token is available they stay in the
unverifiable count, which `docs/registry.md` reports separately from mapped and checked.

## If a family *is* a variant

An unmapped class that is a renamed or same-shape sibling is fixed where the backend is: upstream llama.cpp's converter and `llama-arch.cpp`, or our HRX fork. The registry picks the mapping up at the next pin bump. Verify shape equality before proposing such a mapping: layers, hidden size, heads, experts, and any added config keys. That check is exactly what moved the families above into this file.

Two classes flagged on 2026-10-14/15 are **variants**, not significant gaps, so they are
deliberately *not* in `registry/significant.json` and keep alerting until a backend registers
them:

* `GLMForCausalLM` (`JUROCLINIC/seguridad`) is the all-caps spelling of the Transformers class
  `GlmForCausalLM` (`model_type: glm`), which the pinned fork already maps to `chatglm`
  (`conversion/chatglm.py`: `@ModelBase.register("GlmForCausalLM", "ChatGLMModel",
  "ChatGLMForConditionalGeneration")`). The registry lookup is exact, so only the CamelCase
  string is mapped; the flagged upload is a config-only repo (no weights) that also mis-cases
  the `model_type`. The fix is registering the alias in the fork's converter, not an
  architecture review - and it is only reachable via a pin bump, so it is not silenced here.
* `MinistralForCausalLM` (`saidutta69/Ministral-8B-Instruct-heretic`) is a Mistral-shaped
  sibling: `model_type: ministral`, `sliding_window` 32768 == `max_position_embeddings`, and
  the same `layer_types` and 36-layer / H=4096 / 32-head / 8-kv shape as its base
  `mistralai/Ministral-8B-Instruct-2410`, which publishes `MistralForCausalLM`/`mistral`. The
  pinned fork maps `MistralForCausalLM` -> `llama` and `Ministral3ForCausalLM` -> `mistral3`
  but does not register this name (upstream llama.cpp does not either). Same treatment: a
  converter registration picked up at the next pin bump, so it also keeps alerting rather than
  being recorded as significant.

From the 2026-10-27 census (engine#619), plus its 2026-10-29 rerun, four REMOTE-CODE families are
recorded the same way - read and dispositioned here, deliberately *not* in
`registry/significant.json`, and still what the census will alert on if a native (no `auto_map`)
upload of the class appears:

* `LNewqForConditionalGeneration` (`crussella0129/LNewq`) and `Newq1ForConditionalGeneration`
  (`crussella0129/Newq1`) are **one rename each of the same Qwen3.5-VL wrapper**: `model_type:
  qwen3_5`, `text_config.model_type` `qwen3_5_text` (32 layers, H 2560, `head_dim` 256,
  `full_attention_interval` 4, vocab 248320) over a `vision_config` with
  `deepstack_visual_indexes`, `image_token_id` 248056 - the shape the pin already converts under
  the name `Qwen3_5ForConditionalGeneration` (`conversion/qwen3vl.py:16` registers that class and
  its MoE sibling; `registry/architectures.json` maps it to `qwen35`). The only unusual keys are
  `lnewq_steer` /
  `newq1_steer`, and both repos carry `auto_map` (`AutoModelForImageTextToText` and
  `AutoModelForCausalLM` -> `modeling_lnewq.LNewqForConditionalGeneration` /
  `modeling_newq1.Newq1ForConditionalGeneration`), i.e. they run their own modelling code. The
  pinned fork registers neither name, so the class - not the architecture - is what is
  unmapped, and the fix is one converter registration in the fork (a pin bump), exactly like the
  two classes above. The census counts one model each. The third name in that batch,
  `NewqForConditionalGeneration` (1 model, `crussella0129/Newq`), is now a gated repo, so its
  config could not be read on 2026-10-29; it is recorded as the same family name pattern,
  unverified.
* `KeuralMoECausalLM` (`hossain0909/keural-dpo2-final`, 24 models from one uploader in
  `registry/census.json`) is **not** a rename of anything mapped: `model_type: keural`,
  `auto_map` to `configuration_keural.KeuralConfig` /
  `modeling_keural.KeuralMoECausalLM`, and the config is an MoE decoder the pin has no arch for
  (24 layers, H 4096, 32 heads / 8 kv, `head_dim` 128, 8 experts, top-2, `sliding_window` 512,
  vocab 131074, plus a `keural_step` key). No pinned converter or runtime reads that name, so
  mapping it would be a claim the engine cannot honour. It is left out of significant.json on
  purpose: it is a remote-code one-off until a second uploader uses it, which is why the census
  reports it as `. REMOTE-CODE` and starts alerting at `REMOTE_CODE_SPREAD` (3) uploaders - that
  alert is the prompt to review it for a variant shape, not to silence it now.

## Reviewed 2026-11-07 — the #1328 census sweep: nine classes, and why only one is a decline

The watcher's 2026-11-07 run named nine architecture classes it could not map. Each is recorded below with the
evidence that decided it, because "decline" and "leave alone" are different answers and only one of them belongs
in `registry/significant.json`.

| class | models (`registry/census.json`) | disposition |
|---|---|---|
| `GRTForCausalLM` | 8 | **declined** — research decoder, nothing at the pin registers it |
| `GravityMoEForCausalLM` | 12 | left as `. REMOTE-CODE` — one uploader, review at `REMOTE_CODE_SPREAD` |
| `RicursiveForCausalLM` | 17 | left as `. REMOTE-CODE` — same |
| `K2HorizonForCausalLM` | 150 | left as `. REMOTE-CODE` — same, but the count is the one worth watching |
| `Lfm3OmniForConditionalGeneration` | 5 | left as `. REMOTE-CODE`; the LFM3 family is already declined by name |
| `MiniCPMV4_7ForConditionalGeneration` | 4 | **not declined** — same family as a mapped class, one converter registration away |
| `MiniCPMOcrForConditionalGeneration` | FastFlowLM pack only | **declined for now** — custom `minicpm-ocr` library, nothing at the pin reads it |
| `DFlash2DraftModel` | — | already declined (`significant.json`, `watch: report`) |
| `Lfm3ForCausalLM` | — | already declined (`significant.json`, `watch: report`) |
| `Inkling2LoopForConditionalGeneration` | 5 | **mapped since the Inkling pin (engine#3332)** — was declined: relative-position attention + looped blocks; the port implements both (`significant.json` `mapped_ok`, below) |
| `SageLmForCausalLM` | 1 | **declined** — Qwen2.5-7B geometry but the config omits rope_theta/activation (`significant.json`, `watch: report`) |
| `VantageTitanForCausalLM` | 1 | **declined** — the declared dims contradict each other; no graph to map (`significant.json`, `watch: report`) |
| `Edge0ForCausalLM` | 1 | **not declined** — `model_type: qwen4_exp_text`, i.e. the mapped `qwen4exp` family under a private class name, one converter registration away |

* `GRTForCausalLM` (`MatterWaveAI/grt-30m-code` and 7 others) is **not an alias**. Its config was read on
  2026-11-07: `model_type: grt`, `n_qkv_rotations: 11`, `n_mixer_rotations: 1`, `mor_router_mode: rotational`,
  `mor_delta_scale: 0.5`, `coupling_init_mode: diagonal`, `learnable_rope: true` with `rope_placement: stream`,
  `residual_gate_mode: bounded_depth`, no residual norm, and `transformers_version: 5.23.0.dev0`. That is a
  rotational coupling mixer, not a llama/qwen shape with extra keys, and neither `conversion/` nor
  `src/llama-arch.cpp` at the pin has a `grt` name. It carries `"watch": "report"` in
  `registry/significant.json`, so the census prints `. REVIEWED` instead of `!! UNCOVERED`; mapping it would claim
  a graph the engine cannot run.
* The four `. REMOTE-CODE` classes are **deliberately not** in `significant.json`. They run their own modelling
  code, each was seen from a single uploader in this run, and the policy above (`KeuralMoECausalLM`) is that the
  `. REMOTE-CODE` line plus the alert at `REMOTE_CODE_SPREAD` uploaders *is* the review trigger — silencing it
  now would remove the prompt. `K2HorizonForCausalLM` is the exception worth a look on count alone (150 models);
  if it reaches three uploaders it will alert and get its own review, and its config should be read before
  anyone maps it.
* `MiniCPMV4_7ForConditionalGeneration` is the LNewq pattern, not a decline: its `text_config.model_type` is
  **`qwen3_5_moe_text`** (read 2026-11-07), i.e. the same text tower that makes `MiniCPMV4_6ForConditionalGeneration`
  map to `qwen35`. `conversion/minicpm.py` registers only the `V4_6` class, so what is missing is **one converter
  registration in the fork**, not an architecture. It is left unmapped on purpose: a registry entry without a
  converter class would claim the engine can convert a file it cannot.
* `MiniCPMOcrForConditionalGeneration` (`openbmb/MiniCPM-OCR-1.0`, base `MiniCPM-V-4.6`) declined for now: its
  `library_name` is `minicpm-ocr`, a custom library — the GGUF conversions that exist upstream come from that
  project's own pipeline, and nothing at the pin registers the class. The V4.6 text tower is supported, so this
  is a converter-and-proof job rather than an architecture gap, but it is not one registration: the head and the
  vision side would both have to be verified.

## Census run 2026-11-08 (`engine #1451`)

* `RMSN` (`DuoNeural/RMSN-193M-Soliton-Reasoning-SFT`) — **declined, added to `registry/significant.json` with
  `"watch": "report"`** so the census prints `. REVIEWED` instead of `!! UNCOVERED`. Read from the model's own
  `config.json` and card, not inferred from the class name: `architectures: ["RMSN"]`, `model_type: rmsn`,
  `dim 1024`, `depth 16`, `slots 64`, `seq_len 512`, `vocab_size 49152` on `HuggingFaceTB/cosmo2-tokenizer`,
  243.7 M parameters — and **no attention or FFN keys at all**. The card names it *Resonant Metriplectic Sheaf
  Network*, tagged port-Hamiltonian / metriplectic / Lyapunov / sheaf, with its own GitHub runtime, and the config
  carries a Lyapunov diagnostic (`val_lyap`) next to perplexity. That is a continuous-time dynamical system, not a
  Transformer with a few extra keys, and nothing at the pin registers the class or an `rmsn` gguf architecture
  (`conversion/` has no module for it, `src/llama-arch.cpp` has no arch), so a registry entry would claim a graph
  the engine cannot run.
* The two `. REMOTE-CODE` classes in the same run (`Lfm3V9ForCausalLM` from `LTM-Lab/LFM3-1.7B-v9`,
  `PhobosScratchLM` from `marsnext/Phobos-1`) are **deliberately not** added, per the policy recorded above: each
  was seen from a single uploader, and the `. REMOTE-CODE` line plus the `REMOTE_CODE_SPREAD` alert is the review
  trigger — silencing it now would remove the prompt. Both would need their config read the same way before anyone
  maps them.
* The 14 `UNVERIFIABLE` rows are **not** a registry problem and get no entries: they are gated repos with no
  readable `config.json`, so the watcher retries them. Adding "unknown" dispositions would create rows that can
  never resolve and would hide the day one of them becomes readable.

* **The converter bump is not a formality for this route.** `d1d5232` → `93b8398` fixes the Qwen3.5 family converters:
  full-attention layers are now detected from `attn_q.weight` instead of "every Nth layer" (the commit names full
  attention at **2, 5, 8, 9, 10, 11** for `d3:edge` — the same irregularity our own `safetensors_to_q4nx.py` takes from
  `layer_types`), an MTP block (`nextn_predict_layers > 0`, counted in `block_count`) no longer leaks out as a bogus
  decoder layer, and the Qwen35 value-head reorder is decided from the v/qk head ratio. Stock Qwen3.5 0.8B/2B/4B
  (Q4_K, Q4_1) are tested 124/124 in that PR and the output is byte-identical for GGUFs without an MTP block, so
  `scripts/repack_gguf.py`'s declared-scale guard is unaffected.
* **The router bump is 152 commits and none of them is the contract**: `d3_format.py`, `d3_server.py` and
  `d3_runtime.py` do not appear in the diff at all, and the only System One files touched are dashboard frontend pages.
  What moved is router-side decision config (`vela{2,3}-labels-spans.yaml`, a `decision-balance` recipe) and a
  `canonical_decision_model` CRD — upstream's own newer packs, not something `/v1/systemone` must mirror.
* **`d3-ultra-INT4` (17.6 GB), `-FP8` (31.9 GB), `-NVFP4` (51.6 GB)** are quantization variants of `d3-ultra`, each
  carrying its own `config.json` **and** `decision_config.json`, so they are d3 packs the pack-list should know about
  rather than a new family.

### One tool fix in the same pass: a reviewed class is listed, not alerted, in the FLM half too

The model census already printed a reviewed-not-an-alias class as `. REVIEWED`, but the **FLM** half ignored
`registry/significant.json` and printed `!! NEW FLM ... registry: none` for the same class — so `Lfm3ForCausalLM` and
`DFlash2DraftModel`, both declined in 2026-11-07, kept the daily issue open on an answered question. `flm_line()` now
takes the reviewed set: such a pack prints `. FLM ... registry: none (reviewed, not an alias)` and is not counted in the
"publish a family this engine does not serve" total. `tests/census_watch_test.py` pins both halves of that.

Still open, and alerting on purpose: `MiniCPMV4_7ForConditionalGeneration` (needs one converter registration, not an
architecture), `MiniCPMOcrForConditionalGeneration` (own `minicpm-ocr` library), `smolvla-NPU2` (no config at all), and
the `!! NPU FLM` families whose registry mapping is HRX-only (`hy_v3`, `dflash`, `gemma4`, `hunyuan-dense`, `gemma3`) —
that last group is **not a registry edit**: the family has to be served on the NPU route. It used to be recorded here as
engine #588, which is **closed** (2026-10-27) and was about *watching FLM's releases*, not about serving a family on the
route. The issue that does own this class is engine#1786 (every `FastFlowLM/*-NPU2` source serves on `--device npu`,
opened 2026-11-10). See the last section of this page for the arrivals that are sitting in it.

## Census run 2026-11-09 (`engine #1667`)

Checked with `tools/census_watch.py --full` on the day, not only from the issue text. The live run has the same two
`!! UNCOVERED` classes, plus one moved pin that the issue does not list.

* `IndonesianChatLM` (`fadhilahkhairogi/Liwet-400M-A188M-id-chat`, 3 models from one uploader) is **declined**, with
  `"watch": "report"`. The repo has no modeling code and no `auto_map`, which is why the watcher printed it as
  UNCOVERED and not REMOTE-CODE. The tensors were read from the `model.safetensors` header, not guessed from the
  class name: q/k/v/o attention (16Q/4KV, `head_dim` 64, no q/k norm), a fused `gate_up_proj [8, 1024, 720]` and
  `down_proj [8, 360, 1024]` over 8 experts with top-2 routing, a `router.weight`, and two buffers no supported
  family has (`expert_bias [8]`, `load_ema [8]`). The config's `router_bias_update_speed` / `router_load_decay` /
  `moe_capacity_factor` describe a balancing rule that is published nowhere. So the routing function (softmax or
  sigmoid, and whether the bias reaches the weights or only the selection) cannot be read from anything the engine
  has. `intermediate_size: 2880` has no tensor behind it. The card describes it as university coursework. Mapping it
  to a Mixtral/Qwen-MoE family would claim a router the uploader never specified.
* `GPT` (`learner-subodh/Delivery-Rider-Assistant-SLM`, `model_type: nanogpt-custom`) is **declined**, with
  `"watch": "report"`. `GPT` is the class nanoGPT's `model.py` exports, so the entry covers nanoGPT state-dict
  uploads in general. It is not GPT-2 under another name: the config uses nanoGPT's keys (`n_embd`, `block_size`,
  `bias`, `dropout`), the repo ships only a pickled `pytorch_model.bin` and no tokenizer, and nanoGPT's `nn.Linear`
  weights are the transpose of GPT-2's `Conv1D`, so the gpt2 converter would read every projection the wrong way round.
* `vllm-project/semantic-router` moved `b7adcfa` → `a921924` (9 commits). The **pin is bumped** and the d3 contract is
  unchanged (reasons in `registry/support_pins.json`). No `d3_*` file is in the delta. The one System One file is the
  router's own client, which now refuses a `trusted_gateway` backend before dispatch, and the protocol string is still
  `vllm-sr/systemone@1`.

Left as they are, on purpose, under the policy above: the six `. REMOTE-CODE` classes, each from a single uploader
(`HajeriOperatorForCausalLM`, `MM200ForCausalLM`, `K2HorizonForCausalLM`, `KLMForCausalLM`,
`KimiK31SuperExpertForCausalLM`, `ThalamusReasoningQwen3_5ForConditionalGeneration`); the `? UNVERIFIABLE` gated repos,
which are retried on every run; and the `!! FLM` lines. Those keep the 2026-11-08 reasons: `MiniCPMV4_7`, `MiniCPMOcr`
and `smolvla` as above, and `!! NPU FLM` was recorded as engine #588 — which is **closed** (2026-10-27) and was
about watching FLM's releases, not about serving a family on the NPU route; the class is owned by engine#1786
(corrected 2026-11-11; see the section at the end of this page). This run's issue window also includes the `gpt-oss`
(`GPT-OSS-20B`, `GPT-OSS-Safeguard-20b`) and `lfm2` (`LFM2-1.2B`, `LFM2-2.6B`) Q4NX packs. Their mapping is HRX-only
too, so they are the same class — a route to serve, not a registry edit.

## 2026-11-10: `DeepseekV4FlashSuperExpertForCausalLM` — reviewed, and recorded here

Found by the check this page's contract implies and `tests/census_watch_test.py` now enforces: every class in
`registry/significant.json` has to be cited here, and this one was added there (engine#1922) without a row, so it was
the single undocumented entry out of 37.

* `DeepseekV4FlashSuperExpertForCausalLM` (`model_type` `deepseek_v4_flash_superexpert`) — DeepSeek V4.1 Flash
  SuperExpert, **published as remote code and with AW-SECD-compressed weights** (8.5 GB, claimed 0.962 retention);
  MLA-style geometry (`kv_lora_rank` 512, `q_lora_rank` 1536, `qk_rope_head_dim` 64, `v_head_dim` 128, 32 heads /
  16 KV, IM 4096). **Not an alias of `deepseek_v41`**: nothing at the pin decodes AW-SECD weights, so mapping it to
  that architecture would name a backend that cannot read the file. Reported, not alerted (`"watch": "report"`).

## 2026-11-11: `OpensciForCausalLM` — reviewed remote code (engine#2171)

* `OpensciForCausalLM` (`model_type` `opensci`, 121 models in the 2026-11-11 census) — the open-sci reference models
  (for example `open-sci/open-sci-1.7b-nemotron-cc-1T-oh-dcft`: hidden 2048, 24 layers, 32 heads / 32 KV,
  `qk_layernorm`, vocab 50304). **Published as remote code**: `config.json` carries an `auto_map` to its own
  `configuration_opensci.OpensciConfig` and `modeling_opensci.OpensciForCausalLM`, so no pinned backend accepts the
  class without that code. **Not an alias** of any supported family. Reported, not alerted (`"watch": "report"`).
  The other spelling, `OpenSciForCausalLM` (7 models, same `model_type` and the same `auto_map`), is a separate exact
  key: `census_watch.py` matches architecture classes exactly, so that spelling needs its own entry and is not covered
  by this one.

## 2026-11-12: `BagelForConditionalGeneration` and `OleanderForCausalLM` — reviewed, not aliases (engine#2280)

The two `!! UNCOVERED` lines of the 2026-11-12 watcher run. Both were read from the repos' own `config.json` and
safetensors headers, not from the class names. The run's `REMOTE-CODE MiamnusForCausalLM` line is informational (the
watcher already classes it as remote code) and needs no entry.

* `BagelForConditionalGeneration` (`model_type` `bagel`, 4 models, e.g. `benson123dc/tmp-4461ae1a1900`) — a
  BAGEL-style unified understand-and-generate model. The config is composite: `llm_config` is Qwen2 (hidden 3584,
  28 layers, 28 heads / 4 KV) **with `qk_norm`**, `vit_config` is SigLIP (27 layers, patch 14), and `visual_gen` adds
  a VAE latent path. Every LLM layer carries a second Mixture-of-Transformers copy of its weights
  (`self_attn.*_moe_gen`, `mlp_moe_gen`, `*_layernorm_moe_gen`) for the image-generation tokens. **Not an alias of
  `Qwen2ForCausalLM`**: the `qwen2` graph has no `q_norm`/`k_norm`, so even an understanding-only text path needs its
  own converter, and image generation is outside what any backend serves. Reported, not alerted (`"watch": "report"`).
  The unrelated `jondurbin/bagel-*` fine-tunes are Mistral/Yi checkpoints under their base classes and are not this
  class.
* `OleanderForCausalLM` (`model_type` `oleander`, 1 model, `CyanMonkey/Test-Subject-3`) — "Oleander-150M", a
  from-scratch training export (its config: step 2000 of 28820, 6.94 %), F32, with no modelling code and no
  `auto_map`. It is a 28-layer hybrid in a `gdn2, gdn2, gdn2, gqa` pattern (hidden 576, vocab 32770) and writes the
  same `layer_types` strings as Qwen3.5. **It is not an alias of Qwen3.5 / Qwen3-Next**, though: its `gdn2` layers
  carry per-q/k/v `conv1d` and low-rank `f_proj`/`g_proj` gates, every sublayer has attention-residual mixers
  (`attn_res_mixer`, `attn_res_mlp`, `res_out`), and the GQA layers have a fused `qg_proj` and a value-residual
  `v_mix`. No pinned graph has those tensors. Reported, not alerted (`"watch": "report"`).

## 2026-11-13: `Skylar2ForCausalLM` — reviewed, not an alias (engine#2367)

The one `!! UNCOVERED` line of the 2026-11-13 watcher run. It was read from the repo's own `config.json` and the
safetensors header (`model.safetensors`, tensor names and shapes), not from the class name. The run's two
`REMOTE-CODE` lines (`ParenthesesForCausalLM`, `Spark2_5ForCausalLM`) are informational, and the `UNVERIFIABLE` lines
are retried by the watcher, so neither needs an entry.

* `Skylar2ForCausalLM` (`model_type` `skylar2`, 1 model, `Skyl4r-Ai/Skylar2-1B-Instruct`) is "Skylar 2". It is a
  from-scratch 1B model that transformers loads only after `import skylar` from its own pip package: the repo has no
  `auto_map` and no modelling code. It has 36 layers, hidden 1536 and vocab 64000, in a 3:1 hybrid:
  * 27 KDA linear-attention layers, with `A_log`, `dt_bias`, per-q/k/v short convs (`q_conv`, `k_conv`, `v_conv`)
    and low-rank gates (`f_a`/`f_b`, `g_a`/`g_b`);
  * 9 GQA layers (12 heads / 4 KV, `qk_norm`), each with a per-head output gate (`W_gate`, 12 x 1536).

  Every norm is a gated RMSNorm with a rank-16 `gate_up`/`gate_down`. Every attention and FFN sublayer has an
  attention-residual mixer (`res_attn`/`res_ffn`, a `query` and a `key_weight`), and so does the output
  (`res_final`). The FFN uses a `situ_glu` activation (`situ_beta1` 4, `situ_beta2` 25).

  **It is not an alias of `KimiLinearForCausalLM`**: that class has a different KDA gate, no gated norms and no
  residual mixers. Nor is it Kimi K3, which llama.cpp #327 adds: K3 shares the situ activation and attention residuals,
  but has MLA attention, a full-rank KDA gate and a latent MoE where Skylar 2 has GQA, a low-rank gate and a dense
  FFN. No pinned graph has these tensors. Reported, not alerted (`"watch": "report"`).

## FLM 1.0.12's build on the box: one family root with nothing, three that are already somewhere (engine#1787)

F9 of `TNPU-ALL` §9 asks for a row for *every family FastFlowLM's build serves and we do not*. The build is on the box,
so the checklist was enumerated from it rather than from the release notes:

```
$ ls ~/flm-f9/xclbins | wc -l      -> 54     (per-family xclbin directories)
$ ls ~/flm-f9/lib/*.so | wc -l     -> 34     (per-family shared objects)
```

A word on the name: #1787 calls this "FLM 1.0.12's HRX build", and the section used to. What is counted here is a
directory of **xclbins, every one named `*-NPU2`**: they are NPU artifacts. A reader looking for GPU families will not
find them in this list.

Mapping each of the 54 by **family root** (not by model name: `Gemma3-1B` normalises to `gemma31b`, which appears nowhere,
and matching that way reported 53 of 54 as unknown) against `registry/*.json`, `docs/registry.md` and this page gave 48
with a trace and 6 xclbins over 4 roots without one. **That second number was wrong** (review of engine#2065): the root
was compared as a literal against class names and `model_type`s that do not contain it (`nanbeige4.1` against
`NanbeigeForCausalLM`, `medgemma` against `gemma3`). Each of the four, searched on `main` case-insensitively and
restated 2026-11-11:

| xclbin directory | family root | what `main` has | what is actually owed |
|---|---|---|---|
| `Translategemma-4B-Instruct-NPU2` | `translategemma` | nothing: `git grep -il translategemma` finds 0 files | everything. This is the one root with no trace. By its name it would be a `gemma3` arrival like `medgemma`; nobody has opened its config, so that is a guess and not a mapping |
| `LFM2.5-1.2B-NPU2`, `LFM2.5-1.2B-Thinking-NPU2` | `lfm2.5` | the packs' own `config.json` says `Lfm2ForCausalLM` / `model_type: lfm2`, which the registry maps, so there is no "2.5 class" to add; `models/pins.json` pins the `LFM2.5-2.6B` and `LFM2.5-8B-A1B` GGUFs; and since engine#2170 both packs **serve on the NPU route** with measured rows in [npu.md](npu.md) ("FastFlowLM's own containers") | nothing in the registry. On the route: speed (per-op, about 4 tok/s against their 48 to 83), not coverage |
| `Medgemma-4B-NPU2`, `Medgemma-1.5-4B-NPU2` | `medgemma` | a `gemma3` arrival, already routed: [npu.md](npu.md) has the row `gemma3` / `medgemma-1.5-4b-it-NPU2` / hrx / not served, and `tests/census_watch_test.py` pins that pack to `Gemma3ForCausalLM` | an NPU row. `Medgemma-4B-NPU2` is on the box. From its `config.json` (H 2560, 8 heads, 4 KV heads, head_dim 256, IM 10240) its four shapes are `QKV K2560 N4096`, `O K2048 N2560`, `GU K2560 N20480` and `D K10240 N2560`. In the unblocked kernel family the last three are built (for example `~/models/npu/qwen3-coder-kernels/`); in the blocked (`_b8`) family only `O` is. `QKV K2560 N4096` is built in neither, so it is one kernel shape away, not a model-type item (counted 2026-11-11 with `find ~ -name 'full_i8_<shape>*.elf'`, FastFlowLM's own files excluded) |
| `Nanbeige4.1-3B-NPU2` | `nanbeige4.1` | mapped: `registry/architectures.json` has `NanbeigeForCausalLM` (gguf `nanbeige`), `registry/census.json` counts it, `registry/support_pins.json` lists its converter config, and `q4nx_semantics.h` and [tokenizers.md](tokenizers.md) name `Nanbeige4.1-3B` itself (11 files) | an NPU row. Nothing on [npu.md](npu.md) says whether it serves there, and it has not been tried |

So: **one** family root with nothing (`translategemma`), and three that are mapped or served and owe a measured NPU row
or nothing at all. The count of 48 "with a trace" was spot-checked, not re-derived, and after this correction it should
be read as "at least 51".

**The rows that are still owed are un-inspected, and say so on purpose.** Nothing above describes what `translategemma`
or `nanbeige4.1` computes: an xclbin name is evidence that *their* build carries a compiled family for it, and that is
all. §1's five conditions are what converts an entry from *listed* to *settled* — imports with zero gaps and serving on
the device, a known-answer prompt under the model's own template with three identical answers, decode tok/s and TTFT
under a ticket, and the kernel set and engine commit named. The two `lfm2.5` packs are the example of an entry that
went from listed to settled that way.

The `!! NPU FLM` class above is where the owed rows belong. Its owning issue is engine#1786 (every `*-NPU2` source
serves), which is open.

## 2026-11-14: `SegaForCausalLM` — reviewed, not an alias (engine#2427)

The one `!! UNCOVERED` line of the 2026-11-14 watcher run. Read from the repo's own `config.json`
(`the123manaic/Sega-7.0-Singularity-Infinity`), not from the class name.

* `SegaForCausalLM` (`model_type` `sega_tot_moe`, 4 models in the 2026-11-14 census) is "Sega 7.0
  Singularity-Infinity". The config is **plain and non-standard at once**: 40 layers, hidden 4096, 64 heads,
  alongside keys no supported family has (`reasoning_passes`, `reasoning_speed_*`). There is **no `auto_map`**
  and no modelling code in the repo, so it is **not** the remote-code case that `OpensciForCausalLM` covers —
  it is a custom architecture whose weights we do not have a backend for.
* **Not an alias** of any family the registry maps, and no pinned backend accepts `sega_tot_moe`. Reported,
  not alerted (`"watch": "report"`), so the daily watcher prints `. REVIEWED` instead of `!! UNCOVERED` and
  does not exit 1 on it. If a backend starts accepting the class, record why as `mapped_ok` in
  `registry/significant.json` rather than deleting this entry.

## `megatron_gpt_moe` — Megatron-LM GPT-MoE checkpoints

* **Class / model_type**: `MegatronGPTMoeForCausalLM` / `megatron_gpt_moe`; example
  `nagohachi/tiny-lm-v3-japanese-1.5b-a500m-sft`.
* **Evidence**: the repo's HF tags carry `megatron_gpt_moe` and `custom_code`
  (checked 2026-11-17) — the modeling code ships in the repository rather than in
  transformers, which is what the census calls `REMOTE-CODE`.
* **Why an alias is wrong**: this is a **training-framework checkpoint format**,
  not a serving topology. A gguf conversion of one lands on whichever
  architecture its exporter targets, so there is no single engine arch to map it
  to, and treating it as an alias of `qwen*moe` / `llama` / `deepseek2` would
  serve the model with the wrong tensor names — the failure mode that produces a
  load error at best and wrong numbers at worst.
* **Real support needs**: an exporter (Megatron → gguf) and then whichever arch
  it emits; the engine side would be that arch's path, not this class.

## `rusmind_ai` — RusMind AI (from-scratch)

* **Class / model_type**: `RusMindAIForCausalLM` / `rusmind_ai`; example
  `DICPlay/RusMind-Zernyshko-2.0.1`.
* **Evidence**: the repo's HF tags carry `rusmind_ai`, `from-scratch` and
  `custom_code` (checked 2026-11-17). The `from-scratch` tag is the load-bearing
  one: it says this is not a finetune of a known family under a new name, which
  is the case where a mapping would otherwise be plausible.
* **Why an alias is wrong**: the class string of a renamed finetune is not
  evidence of the underlying architecture, and here the repository says it is a
  new architecture. Mapping on the name would be guessing at the tensor layout.
* **Real support needs**: the architecture itself (attention/FFN/embedding
  layout) plus a converter; nothing to map until that exists.

## 2026-11-17: `SimulatedForTestingClass` — reviewed, not a family (engine#2814)

**Withdrawn: both the class and the model id are this repository's own fixtures.** `SimulatedForTestingClass` and
`example/simulated` are the literals `census-watch.yml` appends when it is dispatched with `simulate_alert` to
exercise the alert path — no model has that class. #2816 reviewed it into `registry/significant.json` as
`watch: "report"` before that was known, which recorded a decision about a class nobody has; the entry is removed
(engine#2830), and the workflow now puts a banner at the top of every simulated issue saying the row is a fixture
that needs no mapping and no review.

The heading is kept rather than deleted because a section heading is what `tools/ci/doc_section_loss_check.py`
tracks, and the useful part of this row is the general lesson, not the class:

* **A test path whose output looks exactly like a finding will eventually be answered as one.** The fix belongs in
  the test path — a banner in the issue — not in the registry, and not in this document.
\n
## 2026-11-18: `HaruForConditionalGeneration` — reviewed, not an alias (engine#2867)

The `!! UNCOVERED ... (new class)` line of the 2026-11-18 watcher run the issue asked about
(`tvt76697/Haru-4B-codex`). Read from the model's own `config.json`, its `model.safetensors` tensor
names and shapes, and the GGUF a third party published of it — not from the class name. The same run's
other uncovered classes (`HYV4FlashForConditionalGeneration`, `DSpineDraftModel`,
`MeronNanoMoEForCausalLM`) are not reviewed here.

* `HaruForConditionalGeneration` (`model_type` `haru`, 4 models from 4 uploaders: `higurashi-ai/Haru-4B`,
  `tvt76697/Haru-4B-codex`, `botp/Haru-4B`, `nano16/Haru-4B-mlx-8bit`) is Haru-4B, a full-duplex
  speech-to-speech model: every 133 ms frame sums the user's speech latent, the model's previous text
  token and its previous speech latent into one LM position. The config is composite — `lm` is
  `qwen3_5_text` (hidden 2560, 32 layers, 16 heads / 4 KV, head_dim 256, `layer_types` 3x
  `linear_attention` + 1x `full_attention`, `attn_output_gate` true) — and the weights carry what that
  graph does not: 1022 tensors in all, 424 `lm.*`, 276 `codec.encoder.*` + 276 `codec.decoder.*`
  (ConvNeXt blocks with `ffn_gamma`), ~30 `head.*` (`head.layers.0.ada.weight [7680, 2560]`,
  `cond_proj [2560, 2560]`, rank-256 `dt_embed` / `h_embed` / `omega_embed` / `t_embed`) and
  `user_audio_proj.fc1/fc2` + `model_audio_proj.fc1/fc2` into 2560.
* **Not an alias of `Qwen3_5ForCausalLM`**: the `qwen35` graph has no audio projections, no MeanFlow head
  and no codec, so the text trunk alone is not the model — the class predicts audio as well as text.
* **Not mappable by a pin bump** either: no `haru` in the fork's `conversion/*.py` or
  `src/llama-arch.cpp` (pin `8d26add2cf9a`), none in `npu/`, and the published GGUF
  (`sakasegawa/Haru-4B-GGUF`) declares `general.architecture = haru` with 1035 tensors and
  `speech.layout` / `speech.requires` beside it, i.e. its own GGUF architecture rather than `qwen35`.
* **Upstream has no implementation**: no `haru` package in transformers main (554 model dirs, `qwen3_5`
  and `qwen3_5_moe` present), and the publisher's own card sends you to
  `github.com/higurashi-ai/Haru` (`pip install -e ./haru`, `HaruModel.from_pretrained`, an MLX
  implementation and a vLLM-Omni plugin). The repos ship no `auto_map` and no `modeling_*.py`, which is
  why the watcher read the class as native and alerted instead of printing `. REMOTE-CODE`.

Reported, not alerted (`"watch": "report"`). The one model of the family the watcher calls covered —
`Jayanth-MKV/Haru-4B-GGUF`, whose `config.json` declares `Qwen3_5ForCausalLM` — is a qwen-trunk re-wrap
that ships `meanflow-head-f16.safetensors` and `vibevoice-codec-f16.safetensors` beside its GGUF: covered
for text, not for this class.

## 2026-11-19: `HYV4FlashForConditionalGeneration` — reviewed, not an alias (engine#2875)

The 2026-11-19 watcher run alerted `!! UNCOVERED HYV4FlashForConditionalGeneration (new class)`, one model
from one uploader: `autotrust/hy4-flash-concise` (created 2026-11-19, a re-wrap of `atakans/Hy4-flash-NVFP4`,
itself a quantisation of `tencent/Hy4-flash`).

* **What it is**: Hy v4 Flash, a vision+text model. `config.json` declares
  `architectures: ["HYV4FlashForConditionalGeneration"]`, `model_type: hy_v4_flash`, a vision side
  (`processor_class: HYV4FlashProcessor`, `image_token_id` 120120, `image_start`/`image_end`/`image_newline`
  120118–120121, `spatial_merge_size` 2), and a `text_config` declaring `HYV4FlashForCausalLM`: hidden 3072,
  42 layers, 32 heads / 32 KV, **head_dim 64**, vocab 120832, `max_position_embeddings` 1048576,
  `num_experts_per_tok` 16, `moe_intermediate_size` 1536, `intermediate_size` 13824.
* **What the trunk adds over anything we run**: `layer_types` alternate `deepseek_sparse_attention` with
  `sliding_attention` under a compressed indexer (`compressed_indexer_compress_ratio` 4,
  `compressed_indexer_head_dim` 128, `compressed_indexer_key_pooling: "gated"`,
  `compressed_indexer_stage2_query_block_size` 8192, `compressed_indexer_use_triton_pooling` true), plus
  `engram_*` embedding fields (`engram_fp8_embedding`, `engram_layer_head_vocab_sizes`, seed 1234) and
  `dsa_skip_attn_post_norm` / `enable_ihc` switches. That is a sparse-attention graph, not the dense
  transformer our `deepseek2`/`qwen3` graphs implement.
* **Not mappable by name, and not a pin gap**: the pinned backend (pinned fork commit `8d26add2cf9a`) registers exactly one
  hy class, `HYV4ForCausalLM -> hy_v4` (`conversion/__init__.py:145`, `conversion/hy_v4.py:24`
  `class HYV4Model(DeepseekV2Model)`, `src/llama-arch.cpp:140`), which is the text-only Deepseek-v2-shaped
  model. There is no `hy_v4_vl` anywhere in it (`ggml-org/llama.cpp` code search: 0 hits), and the Flash
  trunk name `HYV4FlashForCausalLM` is unknown to it, so neither the wrapper class nor this trunk converts.
  Upstream transformers main does ship `hy_v4` and `hy_v4_vl` (557 model dirs), which is why the watcher read
  the class as native rather than `. REMOTE-CODE` — support in the reference implementation is not support in
  a backend this engine can call.
* **What real support requires**: an `hy_v4_vl` multimodal path (vision tower + projector) in the pinned
  backend, an encoder path in `mtmd`, and a sparse-attention (compressed indexer) attention kernel. None of
  that is a mapping edit, so mapping the name would advertise a family the engine cannot serve.

Reported, not alerted (`"watch": "report"`). The single model of the family is also an NVFP4/8-bit re-wrap,
so there is no bf16 checkpoint of it here to measure even if the graph existed.

## 2026-11-20: `HYV4DFlyModel` — reviewed, not an alias (engine#2966)

The 2026-11-20 watcher run alerted `!! UNCOVERED HYV4DFlyModel (new class)`, one model from one uploader:
`voodooquant/Hy4-flash-DFly2-PTQR-INT8-W8A8-GS128` (created 2026-11-20, 0 downloads). It is the second half
of the `HYV4Flash` family above, and it is **not a generative architecture at all**.

* **What it is**: the five-layer **DFly2 speculative drafter** for a Hy4-flash target. Its own card says so in
  one sentence: *"This is the five-layer DFly2 speculative drafter for the matching Hy4-flash NeUQI target. It
  requires the target's token embedding, vocabulary head, hidden state, sparse indices and five MLA caches.
  Start it through the target recipe."* `library_name: vllm`, tags `draft-model`, `speculative-decoding`.
* **Shape**: `architectures: ["HYV4DFlyModel"]`, `model_type: hy_v4_dfly`, 5 layers, hidden 3072, 32 heads /
  32 KV, head_dim 64, intermediate 9216, vocab 120832 — the target's vocabulary, not its own. The weights are
  `dfly-0..4.safetensors` plus `dfly-confidence_head.safetensors`; the repo ships no `modeling_*.py` and no
  `auto_map`, so the class comes from the reference implementation (`transformers_version: 5.9.0`), which is
  why the watcher read it as native instead of printing `. REMOTE-CODE`.
* **Why an alias is wrong, and why no mapping can work**: the drafter has **no embedding head and no output
  layer of its own** — it runs on the target's embeddings and vocabulary head and holds the target's five MLA
  caches. A mapping would claim the engine can load a checkpoint that cannot produce a single token without a
  Hy4-flash target beside it, and nothing in the engine has a drafter/target pairing.
* **Not a pin gap either**: the pinned converter's `configs/*.json` (18 arch configs, gemma3 … qwen3vl) has no
  `hy_v4_dfly`, and the pinned backend's one hy class is `HYV4ForCausalLM -> hy_v4`. The draft class the pinned
  backend *does* run is `DFlash2DraftModel` (recorded in `registry/significant.json` with its `mapped_ok`), which
  is the sibling drafter family, not this trunk.
* **What real support requires**: speculative decoding wired to a Hy4-flash target — the target's graph first
  (the section above: an `hy_v4_vl` trunk with a sparse compressed-indexer attention kernel), then a drafter
  path that accepts these five layers and the confidence head. That is an engine feature, not a registry edit.

Reported, not alerted (`"watch": "report"`, `registry/significant.json`). The checkpoint is an INT8 W8A8/GS128
re-wrap of a draft that needs a target we do not serve, so there is nothing here to measure even if the graph
existed.

## 2026-11-21: `Inkling2LoopForConditionalGeneration`, `SageLmForCausalLM`, `VantageTitanForCausalLM` declined, `Edge0ForCausalLM` is a renamed `qwen4exp` (engine#3181)

The 2026-11-21 watcher run alerted four `!! UNCOVERED` classes — `Inkling2LoopForConditionalGeneration` (5
models from 4 uploaders), `Edge0ForCausalLM`, `SageLmForCausalLM` and `VantageTitanForCausalLM` (one each) —
with the same note on all four: *could not tell whether upstream has it (converter unavailable)*. The pinned
backend was `third_party/llama.cpp 3514f3a840` when the classes were reviewed and is `a87cc5a74` after #3169
merged; `git grep` over **both** for `inkling`, `edge0`, `sagelm` and `vantage` returns **nothing** in either
`src/llama-arch.cpp` or the converter, so the bump did not change the answer, so the generated registry has
no entry for any of these names and a mapping would have to be typed in by hand — the one thing the registry
forbids. Each config was read through the HF API on 2026-11-21 (metadata only, no weights).

Three are **declined** and carry `"watch": "report"` in `registry/significant.json` (the census prints
`. REVIEWED` instead of alerting). One is **not a gap at all** and is recorded here rather than in
`significant.json`, because it belongs to a family we already serve.

### `inkling2_loop` — `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB`

* **Class / model_type**: `Inkling2LoopForConditionalGeneration` / `inkling2_loop` (its `text_config`:
  `inkling2_loop_text`). No `auto_map`, no modelling code shipped.
* **Shape**: hidden 2304, 24 layers, 24 heads / 8 KV, `head_dim` 128, vocab 201024, **`d_rel` 16 and
  `rel_extent` 1024** — i.e. attention over learned **relative** position offsets, not RoPE — with
  `model_max_length` 1048576. The "Loop" in the name is a looped/recurrent block schedule.
* **Why an alias is wrong**: every mapped family uses RoPE (or a mapped variant of it). Loading this through
  llama/qwen would apply rotary embeddings where the model applies relative offsets, and the loop schedule has
  no equivalent in a mapped graph: it would produce tokens from the wrong attention entirely. That is the
  silent-substitution case this page exists for.
* **Real support needs**: an architecture with relative-position attention and a looped block graph in the
  pinned backend, validated against HF logits. 5 models from 4 uploaders already, so it is worth watching.
* **Mapped since the Inkling pin (2026-11-22, engine#3332, fork 1bit-MONSTER/llama.cpp#489)**: the pinned
  backend implements the architecture, ported from upstream ggml-org (#32217, #32429, #32694, #32704):
  `LLM_ARCH_INKLING2_LOOP` with the relative-position bias gathered by query-to-cell distance (no RoPE), the
  looped core with its own KV/conv slots per pass, and `conversion/inkling2.py` registering the class.
  Checked so far: `test-llama-archs` NMSE 0 (CPU), CPU perplexity within the fork-vs-upstream drift of a
  Qwen3-0.6B control, and the known-answer probe on strixhalo through `1bit serve --device cpu`. The
  llama.cpp HRX route is refused by strict placement (the bias takes the non-flash-attention path), so on the
  GPU the model is served by its Loom card. The HF-logits check this section asked for is engine#3328's
  next measurement. Only the root unsloth GGUFs use a different (unmerged) layout; ggml-org's and unsloth's
  `Mainline_Support/` files load.

### `Edge0ForCausalLM` — `andynoodles/Edge0-145B-NVFP4-vLLM` (not declined: same family as a mapped class)

* **What it is**: the architecture string is a private rename, but its `config.json` says
  **`model_type: qwen4_exp_text`**, and its `layer_types` are the qwen4exp hybrid — three
  `linear_attention` layers per `indexed_attention` one — with `vocab_size` 248320, hidden 2560, 48 layers.
  The registry **already serves that family**: `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration` ->
  `qwen4exp`, and the pinned backend registers `LLM_ARCH_QWEN4EXP` (`src/llama-arch.cpp`), which is the
  Qwen3.8-Flash-Next route.
* **So this is a naming gap, not an architecture gap**: nothing at the pin maps `Edge0ForCausalLM`, because
  the converter has no `@ModelBase.register` for that class name. It is one converter registration away —
  the same disposition as `MiniCPMV4_7ForConditionalGeneration` in the table below.
* **Left alerting on purpose** (not in `significant.json`): it is a real, cheap fix for whoever touches the
  fork's converter next, and silencing it with a `watch: report` entry would be the review saying "nothing to
  do" about a class we could serve tomorrow.
* **One caveat for that someone**: the repo is an **NVFP4** quant (`-NVFP4-vLLM`). Mapping the class makes the
  *architecture* known; whether the quant format loads is a separate question the mapping does not answer.

### `sagelm` — `SOTAagi2030/SageLM-Support-7B-v2`

* **Class / model_type**: `SageLmForCausalLM` / `sagelm`. No `auto_map`, no modelling code.
* **Shape**: hidden 4096, intermediate 11008, 32 heads / 8 KV, vocab 152064, `tie_word_embeddings: false`,
  4096 positions — the **Qwen2.5-7B geometry exactly** (`_name_or_path: sagelm-support-7b/step_1800`,
  `release_channel: candidate`).
* **Why an alias is still wrong**: the config states neither `rope_theta`, `rms_norm_eps` nor the activation.
  Qwen2.5 is `rope_theta` 1e6; the llama-family default is 1e4, so an alias would compute attention at a
  different frequency and serve a different model while reporting the same name. "Same shape" is not "same
  model", and the fields that would settle it are absent.
* **What would unblock it**: the uploader publishing those three fields (or a config naming the family it was
  fine-tuned from). Then it is a one-line converter registration, like `Edge0ForCausalLM`.

### `vantage-titan` — `Anh1hoa/VANTAGE-TITAN-1`

* **Class / model_type**: `VantageTitanForCausalLM` / `vantage-titan`. No `auto_map`, no modelling code.
* **Why there is nothing to map**: the config contradicts itself — `hidden_size` 4096 with
  `num_attention_heads` 64 x `head_dim` 128 = 8192 — and declares fields no mapped backend has:
  `latent_dim` 512 (an MLA-style latent), `holographic_state_dim` 1024, `kv_cache_quantization`
  `2-bit-ternary-tla`, `zero_multiply_gemm` true, dynamic `rope_scaling` factor 32, 2097152 positions.
  `version` is `1.0.0-SINGULARITY`.
* **Why an alias would be a fabrication**: with no tensor shapes that agree with each other and no code
  anywhere that defines the extra state, a mapping would have to invent the graph. If the uploader later ships
  weights whose shapes agree with a real family, this entry is the place to say so.

## 2026-11-26: `LlamaForCausalLMEagle4` — reviewed, not an alias (engine#3513)

The 2026-11-26 watcher run alerted `!! UNCOVERED LlamaForCausalLMEagle4 (new class)`, one model from one
uploader: `ZachWangAMD/Muse-EAGLE4-FP8` (created 2026-11-26, 0 downloads, tags `eagle4`, `draft-model`,
`sglang`, `quark`, `base_model:quantized:amd/Muse-Spark-Open-EAGLE4`). It is the **EAGLE-4 speculative
drafter** for `amd/Muse-Spark-Open`, the Muse Spark target whose trunk our fork serves as `LLM_ARCH_MUSE_SPARK`.

* **What it is**: `architectures: ["LlamaForCausalLM"]`'s sibling draft — `model_type: llama`,
  `num_hidden_layers` 1, hidden 8192, 64 heads / 64 KV, head_dim 128, intermediate 16384, vocab and
  `draft_vocab_size` 202048, `target_hidden_size` 8192, `sliding_attention` with window 4096, rope_theta
  500000, `fc_norm: true`, `norm_output: true`. The EAGLE-4 machinery is in the config itself:
  `eagle_config.{[use_aux_hidden_state: true, eagle_aux_hidden_state_layer_ids: [1, 29, 57]]}`,
  `num_aux_hidden_states: 3`, and `efficient_lm_head_config.{type: "low_rank", rank: 128,
  num_candidates: 128}`. The weights are an FP8 e4m3 per-tensor Quark quant (`quant_method: "quark"`,
  `weight_format: "real_quantized"`) of the gated `amd/Muse-Spark-Open-EAGLE4`.
* **Why an alias is wrong, and why the name is a trap**: `LlamaForCausalLM` + `model_type: llama` + one layer
  is exactly the shape `conversion/llama.py` reads as an **EAGLE-3** draft (its `draft_vocab_size` and
  `num_hidden_layers == 1` branch), so a converter registration is *not* the one-line edit
  `Edge0ForCausalLM` was. The pinned `src/models/eagle3.cpp` fuses the three target layers with
  `LLM_TENSOR_FC` sized `{n_embd_inp = 3 x n_embd_tgt, n_embd}` — 24576 x 8192 here, **4x the 3 x 8192** a
  three-layer EAGLE-3 of this width would need (three 8192 ids are three times 8192, not twelve) — and has no
  low-rank candidate head at all: there is no `efficient_lm_head` in the converter, the runtime, or
  `gguf-py`. Loading this checkpoint through the eagle3 path would either fail on the FC shape or build a
  draft that drops the 128-candidate head, which is the silent-substitution failure this page exists for.
* **Not a pin gap**: checked 2026-11-26 on the pinned `third_party/llama.cpp` `851fa6c8d` — `git grep` over
  `src/` and `conversion/` for `agle4` returns nothing, the converter's registered draft classes are
  `Eagle3DraftModel` / `Eagle3LlamaForCausalLM` / `Eagle3Speculator` / `LlamaForCausalLMEagle3` (all ->
  `EAGLE3`), and `src/llama-arch.cpp` has `LLM_ARCH_EAGLE3` only. Upstream `ggml-org/llama.cpp` master is the
  same (0 hits for `agle4` in `convert_hf_to_gguf.py`, `conversion/llama.py` and `llama-arch.cpp`; its one
  eagle line is `LLM_ARCH_EAGLE3`), so bumping the pin changes nothing. Neither tree reads any EAGLE-4 key
  (`efficient_lm_head_config`, `num_aux_hidden_states`, `fc_norm`, `norm_output`), so
  `tools/registry_build.py` has nothing to map from and the generated registry has no entry.
* **What real support requires**: an EAGLE-4 draft path in a pinned backend — the FC-4x feature fusion of the
  three auxiliary states, the optional `fc_norm` / output norm, the low-rank candidate head (rank 128,
  `num_candidates` 128) and its token-selection bookkeeping — plus the Muse Spark target beside it (which the
  fork already has) and reference logits from the HF/AMD harness the repo ships under `repro/`. That is an
  engine feature, not a registry edit.
* **Not measurable here as published**: the only upload is an FP8 Quark quant whose 4 GB-scale weights no
  GGUF/NPU path reads, and its base (`amd/Muse-Spark-Open-EAGLE4`) is gated (the config above was read from
  the requant, which is public).

Reported, not alerted (`"watch": "report"` in `registry/significant.json`): one uploader, zero downloads,
and nothing in a pinned backend for it to be mapped to. Remove the `watch` field once a pin bump adds an
EAGLE-4 draft architecture, and record `mapped_ok` there then; the HF-tag counts are worth watching, because
`eagle4` is the kind of tag a family standardises on.

## 2026-11-26: the census reported `? UNVERIFIABLE` for repos that were never gated (engine#3513)

Seven rows of the same report filed real repos with the gated ones ("gated repos need a token"). Nothing about
them was gated: all seven were checked with the read token on 2026-11-26 and every one answered with
`gated: false, private: false`. What they have in common is a Hub listing whose `config` object — the
model-card metadata subset, not the file — carries no `architectures`, which is the only key the census read.

* **What each one is**: `Eureka-COM/QwenMosaic-0.8B` is a real Qwen3.5-0.8B derivative whose listing
  `config` is only `{model_type: qwen3_5_text, tokenizer_config, chat_template_jinja}` while its
  `config.json` is a full Qwen3.5 config with no `architectures` key; it replaces all six softmax attention
  layers with Memory Mosaics blocks and ships no q/k/v/o weights, so the family's code would not run it even
  though the class is mapped. `Eureka-COM/QwenMosaic-27B-delta` is a delta drop (no `config.json`).
  `Psalms23Wave/alkebulan-luganda-small-v0.1` publishes a config of its own
  (`{architecture: PieceTransformer, n_layers: 4, d_model: 128, ...}`) next to `model.py` and
  `generate.py`, so no Transformers key describes it. `Dankpaws/Hy4-flash-DankAttn-v4-h128-w6` is a
  `.bin`/manifest pack, `prabanta-dev/Inkling-2-Mini-JNS` a single `.jns`, `zjwan461/bonsai2.5-27b-ninfer` a
  `.ninfer`, `acoyfellow/cf4b-qwen3.5-4b-mlx-4bit` a README.
* **Not a mapping decision**: none of the seven asks for a registry entry. The class that is mapped
  (`Qwen3_5ForCausalLM` via `qwen3_5_text`) is reported as `MODEL_TYPE` — mapped in the registry, not counted
  covered, because a variant can keep the title and drop the tensors (QwenMosaic is exactly that). The rest
  are not Transformers models at all, and stay unverifiable with a reason that names what the config carried.
* **What changed**: the row now says what was missing instead of assuming a token
  (`its config carries no architectures key (keys: ...)`, `the listing carries no config for it`, plus
  `ships its own model code` for a repo with `model.py` / `generate.py`), and says whether *this* run sent a
  token. A config whose `model_type` names a mapped family is `MODEL_TYPE`, reported and never an alert.

Nothing here needs a pin bump or an engine change, and no `registry/significant.json` entry was added: the
report was wrong about the repos, not the engine about the architectures.

## 2026-11-27: `DeymeForCausalLM`, `ADOMForRibbonRetrieval`, `PITForCausalLM`, `SDLLMForMaskedDiffusion` — reviewed, none is an alias (engine#3522)

The 2026-11-27 watcher run alerted four new classes, each from one uploader; the alerted repos have 0 downloads. All four were read
from the public repos (config, file list, and for PIT its shipped `model_code/pit_hf/modeling_pit.py`; for SDLLM the
`model.safetensors` header), and checked against the pinned `third_party/llama.cpp` `02992d76f` (`git grep -i` over
`src/`, `conversion/`, `convert_hf_to_gguf.py`, `gguf-py` for `sdllm`, `pit_hf`, `PITForCausalLM`, `deyme`, `adom`,
`MaskedDiffusion`: 0 hits) and upstream `ggml-org/llama.cpp` (GitHub code search for each class name: 0 hits). So no
pin bump would map any of them, and each is recorded as `"watch": "report"` in `registry/significant.json`.

### `deyme` — `Mon-Deyme/DEYME-Instruct`

A from-scratch French toy decoder: `d_model` 512, 8 layers, 8 heads, vocab 16000, `max_seq_len` 512, fp32, with its
own `configuration_deyme.py` / `modeling_deyme.py` behind `auto_map`. Remote code with its own config keys and no
family to map to. Nothing to do unless it grows a family.

### `adom` — `SiaoShiihte/ADOM-4-Beiduofen-2611`

**Not a language model.** The config declares 0 layers, 0 heads and hidden size 0; the artifact is 360,607 one-bit
parameters "trained" by Gaussian elimination into a hashed ribbon (fnv1a64+splitmix64) over a 322-symbol Huffman
vocabulary, answered by the repo's own `adom.js`. There is no tensor graph for any backend to run, so there is
nothing to map now or later; recorded only so the class stops alerting.

### `pit_hf` — `codesj/PIT-4B-2024-YaRN-16K-Replay-20261127`

A modded-nanoGPT-style decoder: 20 layers, `n_embd` 4096, 32 heads, GPT-2 token ids (50256), YaRN RoPE, no biases.
Its `model.safetensors` holds 121 tensors: `transformer.wte` plus six matrices per layer — no norm weights and no
`lm_head` tensor. What rules out an alias, read from its `modeling_pit.py`:

* **Weightless norms**: every norm is `F.rms_norm(x, shape)` with no learned gamma — before attention, before the MLP,
  and on q and k (QK-norm). A llama-family graph would need synthesized all-ones norm weights to load it, and the
  QK-norm has no slot in the GPT-2 / NeoX graphs that share its naming.
* **relu²** MLP (`F.relu(c_fc(x)).square()`, 4x, no gate): not GELU (gpt2), not SwiGLU (llama).
* Tensor names `transformer.h.N.attn.c_q/c_k/c_v/c_proj`, `mlp.c_fc/c_proj`: GPT-2 names with separate q/k/v, which
  no pinned converter reads.

Supporting it would be a small new graph (weightless-RMS + QK-norm + relu² + YaRN), not a mapping. It is one
uploader's series (codesj: 14 public `PIT-*` repos on 2026-11-27, the most-downloaded at 37; the full census in
`registry/census.json` counts 48 models of this class) with no licence on the card, so not worth one today.

### `sdllm` — `vllm-denoisers/SDLLM-MDLM-1.7B-Base`

A vLLM-denoisers conversion of `nvidia/SDLLM-MDLM-1.7B-Base` (CC BY-NC 4.0, non-commercial): a **masked-diffusion**
LM, 28 layers, hidden 2176, 17 heads, mask id 3, a LLaDA-style decode policy over a 256-token canvas. The repo
folds the time-conditioning adaLN into its norms and output projections. Its safetensors header (285 tensors) has
`input_layernorm`/`post_attention_layernorm` **with bias**, a fused `self_attn.qkv_proj`, `mlp.fc1`/`mlp.fc2` with
bias and no gate, and an `lm_head` with bias.

* **Why not `LLaDAModelLM`**: the pinned `src/models/llada.cpp` builds RMS norms (`LLM_NORM_RMS`) and creates
  `ffn_gate` as a required tensor (SwiGLU). SDLLM has LayerNorm with bias and a two-matrix MLP, so the graph cannot
  load it, and `conversion/llada.py` / `conversion/dream.py` read neither its tensor names nor its config.
* **What real support requires**: a diffusion graph with LayerNorm+bias, a non-gated MLP and a biased head, plus
  the canvas / sub-block decode loop the llada path already has. That is an engine feature for the day a
  commercially usable SDLLM checkpoint exists.

Remove a class's `watch` field (so the next upload alerts) if a pinned backend gains a graph for it, and record
`mapped_ok` then.

## 2026-11-28: `Kolibri1_1ForCausalLM` — reviewed, not an alias of `Kolibri1ForCausalLM` (engine#3598)

The 2026-11-28 watcher run alerted one new class, from one uploader: `pdchristian/Kolibri-1.1-NVFP4` (created 2026-11-27,
0 downloads, Apache-2.0), an NVFP4 requant of **`Aleph-Alpha/Kolibri-1.1`**, whose own config also declares
`Kolibri1_1ForCausalLM`. The pinned fork (`6a9d7e59`, since #3599) registers only `Kolibri1ForCausalLM` (`conversion/kolibri1.py`,
an `AfmoeModel` subclass); upstream `ggml-org/llama.cpp` has no `Kolibri1_1` (code search: 0 hits).

Why a mapping to `kolibri1` would be wrong, read from the 1.1 config against Kolibri-1's:

* **Indexed (sparse) attention.** Of the 50 layers, every fifth (4, 9, …, 49) is `indexed_attention`, the rest
  `sliding_attention`; the indexer itself is computed at `index_layers` 4, 14, 19, 29, configured by `index_topk` 2048, `index_pool_size` 16384, `index_num_heads` 12,
  `index_compression` 16 and local/sink token counts: a learned indexer picks which past tokens each query attends to.
  No pinned graph builds that for this family.
* **Cross-layer KV sharing.** `kv_source_layers` maps many layers to another layer's KV (e.g. layers 9, 14, 49 read
  layer 4's; 34, 39, 44 read layer 29's), so those layers have no KV projection of their own.
* `kv_cache_qat: true` (a KV cache trained for quantization).

`Aleph-Alpha/Kolibri-1`'s config has none of these keys, so the 1.1 checkpoint is not a weight-compatible drop-in for the
`kolibri1` graph. Reported, not alerted (`"watch": "report"`); remove the watch field once a pinned backend gains the
indexer + KV-sharing graph.

**Related, found while checking:** `Kolibri1ForCausalLM` itself (58 models in the census) is **not** in
`registry/architectures.json`, although the runtime names `kolibri1`: at the pin, `gguf-py/gguf/constants.py` defines
`MODEL_ARCH.KOLIBRI1` but has no `MODEL_ARCH_NAMES` and no `MODEL_TENSORS` entry for it, so `tools/registry_build.py`
(which reads the converter's tables) correctly finds no HF mapping, and converting a Kolibri-1 checkpoint at the pin would
fail on the name lookup. Filed separately (see the PR); not part of this review.

## 2026-11-29: `MateriaV2Fast` — reviewed, a from-scratch one-off with its own runtime (engine#3665)

The 2026-11-29 watcher run alerted one new class, from one uploader: `MethodWhite/materia-v2-1b` (created 2026-11-29,
0 downloads, Apache-2.0). It is not a variant of a known family:

* **Its own runtime.** The card declares `library_name: materia`; the repo ships `modeling_materia.py` and
  `load_model.py` and has no `auto_map` and no Transformers class. That is the same kind of unmappable one-off as a
  remote-code class; it alerted as a new class (not REMOTE-CODE) only because `materia` is not in the watcher's
  `NON_TRANSFORMERS_LIBRARIES` list.
  *(engine#3711, 2026-12-01: that list is a rule now — an unknown `library_name` is remote-code-like, and
  `TRANSFORMERS_COMPATIBLE_LIBRARIES` is the only quieting set. This class reports `. REMOTE-CODE` and no longer
  alerts; the registry row below is kept as the review, not as the fix.)*
* **A non-standard graph.** A 1.03B decoder trained from scratch (344M tokens) with a parallel spiking (SNN) branch
  (`snn_dim` 448, quantile-calibrated firing rate), a diagonal SSM branch, and HSAQ, an adaptive activation-sparsity
  transform; `dim` 2560, 28 blocks, 16 heads, GPT-2 vocabulary (50257).
* **No upstream support.** GitHub code search for `MateriaV2Fast` finds 0 hits in `ggml-org/llama.cpp` and in
  `huggingface/transformers`.

Recorded in `registry/significant.json` as `watch: "report"`: reported by later runs, no alert. Real support would be
an SNN + SSM graph in a pinned backend, not a mapping; revisit if upstream gains it or more uploaders publish it.

## 2026-12-01: `LoopedQwen3_5MoeForConditionalGeneration` — a trained loop adapter on a family we already serve (engine#3701)

The 2026-12-01 watcher run alerted one new class from one uploader: `ramachandrajoshi/LoopedPhai-A1-35B`
(created 2026-12-01, 0 downloads, Apache-2.0), with the usual *could not tell whether upstream has it (converter
unavailable)* note. It is the first looped class on a family this engine serves, so the question was whether it maps
onto the loop machinery `LLM_ARCH_INKLING2_LOOP` already provides. It does not, and the reason is not "we have no loop
graph": this loop is a **trained adapter over an unmodified base**, while Inkling's loop is a property of the
architecture.

* **Class / model_type**: `LoopedQwen3_5MoeForConditionalGeneration` / `qwen3_5_moe` (text tower `qwen3_5_moe_text`).
  The base is `ramachandrajoshi/Phai-A1-35B-1M-FP8`, a Qwen3.6-35B-A3B post-train whose own config names
  `Qwen3_5MoeForConditionalGeneration` — **mapped** as `qwen35moe` (`conversion/qwen.py:795`). This repo re-uses those
  FP8 weights unchanged and adds `"looped": {"adapter": "./adapter", "num_passes": 3}`.
* **Why it alerted as a new class, not REMOTE-CODE**: `library_name: vllm` is a serving engine, not a loader, so it is
  not in the watcher's `NON_TRANSFORMERS_LIBRARIES`, and the plugin lives in `looped_qwen_moe/vllm_plugin/modeling.py`
  rather than a top-level `modeling_*.py`, so neither custom-code signal fires. That is left as it is: adding `vllm`
  to that list would silence every genuine new class uploaded through vLLM (a vLLM tag on a plain Transformers
  checkpoint is the common case), and the class name is the signal that matters.
  *(engine#3711, 2026-12-01: `vllm` is now an explicit non-remote alias for exactly that reason; this class still
  reports `!! UNCOVERED (new class)` and still alerts.)*
* **The base needs no review**: 40 layers as 10 x [3 `linear_attention` (GDN) + 1 gated `full_attention`]
  (`full_attention_interval` 4), hidden 2048, 16 heads / 2 KV, `head_dim` 256, partial rotary 0.25 under yarn mrope,
  262144 positions, 256 experts top-8 + one shared, vocab 248320; a 27-layer vision tower is kept in the checkpoint
  and the MTP layer ships separately as `mtp.*`, which `src/models/qwen35moe.cpp` already loads as an extra,
  unexecuted decoder block.
* **What the loop adds**: core layers 16..27 (12 layers, three of the family's 4-layer macro-blocks) run
  `num_passes` times — prelude once, pass 0 = the unmodified base core, then T-1 more passes, **each with its own KV
  cache and its own GDN recurrent state**, re-grounded on the prelude output, then the coda. The pass behaviour is 262
  adapter tensors (26 MB), read from the checkpoint's safetensors header on 2026-12-01: `entry.*` (rank 64, `g_state`
  / `g_mix` gates), per-core-layer `mixer.*` (rank 64 `a`/`b` + `dkappa`/`gamma`), `block.*` (rank-32 down/up +
  `scale`), `router.*` (rank-16 LoRA on the MoE router logits) and `coda.*`, every gate written as
  `base + pass_table[p-1] + rem_table[T-1-p]`; `LoopCD` (`omega` on the last two pass outputs) is inference-only.
  `docs/DESIGN.md` and `adapter/adapter_config.json` in the repo say the same in prose.
* **Why a mapping is wrong**: `qwen35moe` would run all 40 layers once — the 12 core layers execute once instead of
  three times — with none of the adapter applied, and emit fluent tokens from the *base* model. The `num_passes: 3`
  default makes that the likely outcome, not a corner case, and it is exactly the silent substitution this page exists
  for. A converter run today fails earlier anyway: `architectures[0]` is not registered, and the registry is generated
  from the fork's tables, so there is no entry to add by hand.
* **Why `inkling2_loop` does not just take it**: at pin `ce1250c617`, `src/models/inkling2-loop.cpp` already does the
  reusable part — `hparams.n_layer_all = n_phys + (n_passes-1)*(core_end-core_start)` with `layer_phys()` aliasing
  executed slots onto shared weight sets, so each pass owns its cache slots. What it does not have: (1) its loop
  controllers are Inkling's four learned message tensors per loop layer (`loop_msg_query`, `_ctrl_{down,gain,forget}`),
  not an adapter with entry/mixer/block/router deltas — nothing reads a `looped` block or an adapter directory; (2)
  its per-pass state is KV and conv, while 9 of these 12 core layers are GDN, whose recurrent state must be per-pass
  too; (3) the MoE router is adapted per pass, which no pinned graph does.
* **Minimal path, if it is done**: a `conversion/` module registering `LoopedQwen3_5Moe{ForCausalLM,
  ForConditionalGeneration}` that reads `looped` plus the adapter and writes `loop.start/end/count` and the adapter
  tensors in their own namespace; a qwen35moe loop graph that reuses `layer_phys()`/`n_layer_all` for per-pass KV
  *and* GDN state and applies the mixer/block/router deltas between layers; and the acceptance test the design hands
  over for free — **T=1 must reproduce the base model's logits exactly** (every gate is zero-initialised), then T=3
  against `looped_qwen_moe`'s vLLM path. The FP8 weights are not the blocker: `conversion/base.py` dequantises
  compressed-tensors `float-quantized` W8A8 with 128x128 blocks (`dequant_simple`).

Reported, not alerted (`"watch": "report"`, `registry/significant.json`). One uploader, one model, and the loop is
load-bearing: a base-model substitution would read as success. The census counts 30 looped classes (220 models) in the
2026-11-30 snapshot, none on a served family until this one; the dense reference it was ported from
(`sliderforthewin/Looped-Qwen3.8-27B`) will arrive as its own class. Remove the watch field once a pinned backend gains
the loop graph, and record `mapped_ok` then.

## 2026-12-01: the watcher keys on a rule, not a library list (engine#3711)

`tools/census_watch.py` decided whether an uncovered class was `. REMOTE-CODE` (reported, quiet below three uploaders) or
`!! UNCOVERED (new class)` (the alert) by asking whether the repo's `library_name` was a member of a fixed frozenset. A
frozenset can only recognise names somebody has already met, so every new runtime's first upload alerted as a coverage
breach: `MethodWhite/materia-v2-1b` (2026-11-29, `library_name: materia`, its own `modeling_materia.py` and `load_model.py`,
no `auto_map`, 0 downloads, one uploader) alerted as a new class purely because `materia` was missing from the list, while
the same shape under a listed library reported quietly. The `watch: "report"` row the review added (engine#3668) fixed the
symptom for one class and left the rule.

The rule now: **a `library_name` that is set and is not Transformers is remote-code-like** — the class is whatever that
library's code defines, the same verdict an `auto_map` model gets. An unknown name is remote code, not silence, because the
opposite direction is the one a list got wrong. Kept explicit as exceptions are the libraries that publish a `library_name`
and still hand the model to Transformers, so each one's behaviour survives the change:

| `library_name` | why it is not remote code |
|---|---|
| `transformers` | the library itself; the Hub's default, and the shape a class Transformers really has arrives in |
| `sentence-transformers` | a pooling head over a Transformers model's own config and classes |
| `text-embeddings-inference` | a serving wrapper; the repo it points at is a Transformers model |
| `peft` | a LoRA/adapter over a Transformers base (already a `DERIVATIVE_TAGS` member) |
| `adapter-transformers` | the Transformers fork: same config, same classes |
| `diffusers` | a pipeline config has no `architectures`, so this only keeps an architectures-bearing one as loud as it was |
| `vllm` | a serving engine, not a loader: a plain Transformers checkpoint uploaded through vLLM is the common case, and treating it as remote code would silence every new class uploaded that way (the `LoopedQwen3_5Moe` review above) |

The fifteen names the old list carried — `pytorch`, `onnx`, `onnxruntime-genai`, `mlx`, `mlx-serve`, `litert-lm`,
`llama.cpp`, `mlc-llm`, `tensorflow`, `tf-keras`, `keras`, `jax`, `flax`, `openvino`, `coreml` — keep their behaviour by
the rule (every one is a non-Transformers loader) and stay enumerated in `KNOWN_NON_TRANSFORMERS_LIBRARIES` as evidence
rather than as a decision input; `tests/census_watch_test.py` pins that each one is still a one-off and that the two sets
are disjoint.

What must stay loud, and does: a class Transformers really has arrives as `library_name: transformers` with the
`transformers` tag and still prints `!! UNCOVERED (new class)` and exits 1 (that arm is asserted by name), a reviewed class
in `registry/significant.json` still alerts, and three uploaders still turn an unknown library's class into the alert.

`MateriaV2Fast`'s `"watch": "report"` row is now redundant for the alert it was added for: measured against the committed
registry, the same listing row reports `. REMOTE-CODE MateriaV2Fast … alerts once 3 uploaders use it` and exits 0 without
it. It is kept on purpose — the review is the verdict that outranks the heuristic if three uploaders ever publish the class,
this page and `docs/registry.md` cite it, and `tools/ci/registry_loss_check.py` treats a dropped reviewed class as a loss.

## 2026-12-04: three of the ten classes behind #3742 are pin-behind, seven are neither aliases nor ours to map (engine#3742)

The 2026-12-03 and 2026-12-04 watcher runs alerted ten distinct classes between them — `ErgoForCausalLM`,
`HyperNix0xV3ForCausalLM`, `HyperNix0xV32ForCausalLM`, `HyperNix0xV33ForCausalLM`, `MinistralForCausalLM`,
`Qwen4MoeForConditionalGeneration`, `LoopedBailingMoeV3ForCausalLM`, `MiniCPM5MoEForCausalLM`, `NovaLMForCausalLM`,
`DgModel` — and every uncovered line carried the same *could not tell whether upstream has it (converter unavailable);
check before mapping* note. The check was done here instead, against the pinned fork and against upstream's converter.

**No `registry/architectures.json` entry is available for any of the ten**, and for none of them because of an
unreviewed alias. Three arrive free with a pin bump; the other seven need a graph that does not exist yet, here or
upstream. Two facts settle the whole set, and the issue's *Fix* line ("map the class in `registry/architectures.json`")
is only reachable through them:

1. That file is **generated** — `tools/registry_build.py` says so in the `about` field and reads every entry from the
   pinned fork's converter (`@ModelBase.register` classes) and runtime (`src/llama-arch.cpp`). An entry typed in by hand
   is deleted by the next daily census and fails `registry_build.py --check` (ctest `registry_content`) until then, so
   "not in the registry" never means "add it to the registry"; it means no pinned source names the class. A pin bump
   regenerates the file for free, which is why the three below need no review at all.
2. Upstream's converter is **modular** now: `convert_hf_to_gguf.py` at ggml-org master holds no `@Model.register(...)`
   at all (15,178 bytes, zero matches, fetched 2026-12-04) and the class → arch table moved to
   `conversion/__init__.py` as `TEXT_MODEL_MAP` (343 entries). That is what produced the *converter unavailable* note on
   every line; the digest's own classifier is fixed in the next section.

Read against our pin `83d469e21f5e7e70a2f5c33005fbea9c345cac62` with `tools/registry_build.py`'s own parser, the fork
registers 356 classes and **not one of the ten is among them**; its `LLM_ARCH_NAMES` has `bailingmoe3`, `qwen4exp`,
`minicpm` and `mistral3`, and no `ergo`, `minicpm5_moe` or `qwen4_moe`. Upstream's table, read the same day, maps
`ErgoForCausalLM -> ergo`, `MiniCPM5MoEForCausalLM -> minicpm` and `Qwen4MoeForConditionalGeneration -> qwen4exp`, and
names none of the other seven.

### pin-behind — a pin bump maps them, nothing to decide here

* **`ErgoForCausalLM`** (`model_type: ergo`) — `davislm/Ergo-Uncensored`, 4 models from 4 uploaders by 2026-12-04 (the
  2026-12-03 example was `inferencerlabs/Ergo-MLX-Q4i`, an MLX pack): 64 layers, hidden 8192, 64 heads / 8 KV, 256
  experts with `moe_intermediate_size` 4096, vocab 262144, 1048576 positions. Upstream maps it to `ergo`, which our
  fork already carries as `needs-pin-bump` in `registry/arch-drift-ack.json` ("added to master after our fork's upstream
  base", upstream #33485).
* **`MiniCPM5MoEForCausalLM`** (`model_type: minicpm5_moe`) — `johnlockejrr/MiniCPM5-15B-A2.5B-loom`: 28 layers, hidden
  2048, 32 heads / 2 KV, 160 routed experts, `moe_intermediate_size` 512, vocab 130560. Upstream maps it to `minicpm`;
  the fork's ack has `minicpm5_moe` as `needs-pin-bump` ("221-line MoE sibling of MiniCPM5 dense: 0 new tensors, 0 new
  KV keys, and the graph is qwen-like with a dense lead"). The repo itself is not a Transformers checkpoint —
  `library_name: loom`, no weights, only `gen/*.loom` and `program/*.loom` — which is why the watcher filed it
  `. REMOTE-CODE` (an unknown library is remote code, engine#3711) rather than as an alert. Both readings are right:
  the class is real and pin-behind, and this upload is a Loom runtime package.
* **`Qwen4MoeForConditionalGeneration`** (`model_type: qwen4_moe`) — `mlx-community/Qwen4-35B-A3B-6bit-text` and three
  more, 2 uploaders, every one of them an MLX quantization of `Qwen/Qwen4-35B-A3B` (`library_name: mlx`, nine shards; the
  config carries only `architectures` and `model_type`). Upstream maps the class to **`qwen4exp`**, and this engine
  already converts and runs `qwen4exp` (`Qwen4ExpForCausalLM` and `Qwen4ExpForConditionalGeneration -> qwen4exp`, hrx).
  This is the one of the ten with immediate value: the line our fork lacks is one upstream already wrote, the target
  arch is served today, and it is the only entry that would also make the family's MLX packs recognisable as a served
  architecture instead of a runtime's own format.

### reviewed, not aliases — a mapping would run the wrong graph, and upstream has no class either

* **`MinistralForCausalLM`** — a second uploader since the 2026-10-15 review above
  (`ray0rf1re/HyperNix.3-mini-ministral`: 8 layers, hidden 512, `sliding_window` 512 = `max_position_embeddings`, vocab
  32000). Upstream's table still names only `Ministral3ForCausalLM -> mistral3`, so the recorded verdict stands
  unchanged: same shape and same `model_type` as `MistralForCausalLM`, the fork's converter does not register the name,
  and the fix is a registration in the fork — which is why it is not silenced here.
* **`HyperNix0xV3ForCausalLM`, `HyperNix0xV32ForCausalLM`, `HyperNix0xV33ForCausalLM`** — `ray0rf1re`, one uploader,
  three sibling classes with their own `model_type`s (`hypernix0x_v3`, `hypernix0x_v3_2`, `hypernix0x_v3_3`) and one
  shape: 4 layers, hidden 192, 4 heads / 2 KV, no experts, vocab 8192, 1664 positions. `library_name: transformers`,
  no `auto_map`, no `modeling_*.py`, tags `from-scratch` / `experimental`, so they arrive as the alert rather than as
  remote code — correctly, since nothing but the class name distinguishes them. Upstream has none of the three, and
  H=192 / 4 layers matches no mapped architecture, so there is no graph to point a mapping at: these need a converter
  class and a graph of their own, in the fork, or nothing.
* **`LoopedBailingMoeV3ForCausalLM`** — `jstarks/WebBrain-LingLoop-8B-A1.3B-WSP`, base `inclusionAI/Ling-3.0-tiny`:
  `model_type: bailing_hybrid`, `auto_map` to its own `configuration_bailing_moe_v3.BailingMoeV3Config` and
  `looped_ling3.LoopedBailingMoeV3ForCausalLM`, shipped with `lingloop_cuda/modeling_lingloop_cuda.py`,
  `lingloop_cuda/cuda_gguf_kernels.py` and a Q6_K GGUF. 24 layers, hidden 1536, 16 heads / 16 KV, 128 experts,
  `moe_intermediate_size` 512, vocab 157184. The base family **is** mapped (`BailingMoeV3ForCausalLM -> bailingmoe3`,
  hrx), which is exactly why a mapping is wrong: `bailingmoe3` runs the 24 layers once and the loop is the point of the
  model (weight-space programming / Woodbury projection). Same shape as the `LoopedQwen3_5Moe` review above, one family
  over, and `inkling2_loop` does not take it for the same three reasons (its controllers are Inkling's learned message
  tensors, not an adapter; its per-pass state is KV and conv, not the loop's own; nothing reads a `looped` block).
* **`NovaLMForCausalLM`** — `PreTrainBench/gemini-4-neon-seed3-*`, one uploader, `401` to anonymous reads; the sibling
  `...-seed1-...` repo the same run called `? UNVERIFIABLE` carries `auto_map` plus its own `model.py`, so the family is
  its own code from a synthetic pretraining bench, not a converter class. Upstream does not name it.
* **`DgModel`** — `tonybbcoy/dgx3`: `model_type: dg`, `auto_map` to `configuration_dg.DgConfig` and
  `modeling_dg.DgModelForCausalLM`, `vocab_size` 256, tagged `custom_code`. Tidy remote code, one uploader, upstream
  does not name it.

**Recorded, not declined.** None of the ten gets a `registry/significant.json` row. The three pin-behind classes must
not: a row would silence a gap the fork closes by moving, and `watch: "report"` is for classes that need *real engine
support*. The other seven are already quiet where they should be (three are `. REMOTE-CODE`: `LoopedBailingMoeV3`,
`NovaLM`, `DgModel`), or are one experimental uploader whose only honest state is "upstream has no converter class
yet" — `MinistralForCausalLM` and the three `HyperNix0x*` classes keep alerting, which is the reminder that a converter
registration, not a registry entry, is what is missing.

## 2026-12-04: the watcher read the file upstream moved its classes out of (engine#3742)

`tools/census_watch.py` asks upstream whether it registers an uncovered class, so a digest line can say *pin-behind*
(bump the pin, the registry regenerates) or *upstream does not have it* (do nothing here) instead of leaving a lane to
find out by hand (engine#1922). It did that by fetching one URL — `master/convert_hf_to_gguf.py` — and collecting the
names in `@Model.register(...)` decorators. Upstream then made the converter modular: that file is now a 15 KB loader
with **zero** `@Model.register` calls, and the classes live in `conversion/__init__.py`'s `TEXT_MODEL_MAP` (343 entries
at master on 2026-12-04). The classifier therefore had two live failure modes and both were wrong:

* the fetch fails, and every class reads *could not tell whether upstream has it (converter unavailable)* — what the
  2026-12-03 and 2026-12-04 comments on #3742 show;
* the fetch succeeds against the new layout, and every class reads *UPSTREAM DOES NOT HAVE IT: there is nothing to map
  here until one does* — the label that tells a lane to ignore exactly the gaps a pin bump closes. This batch alone has
  three of them (`ErgoForCausalLM`, `MiniCPM5MoEForCausalLM`, `Qwen4MoeForConditionalGeneration`), all mapped upstream.

`upstream_classes()` now reads both shapes: the decorator scan it had, plus `converter_table()`, which `ast`-parses the
text and returns only the keys of the `TEXT_MODEL_MAP` assignment. Only that one table, deliberately: the same file
holds model_type and quant tables, and a name collected from those would report a class *pin-behind* that a bump cannot
fix — the mirror of the bug, sending a lane to bump a pin for nothing. Empty text, `None` or a textual fetch that names
no class returns nothing, as before.

The digest fetches `UPSTREAM_CONVERTER_URLS` (both files) and unions what they name; a source that raises, or answers
with no class at all, does not become an answer, so an unreachable or re-shaped converter still reads *unknown* rather
than being read as "upstream has nothing" — the arm engine#1922 exists for. `tests/census_watch_test.py` gains three
arms beside the four existing ones: a modular `TEXT_MODEL_MAP` is read, another table in the same file is not, and a
file needs no decorators to answer.

## 2026-12-05: the census's top 30 unmapped classes, each with one verdict (engine census 2026-12-05)

The 2026-12-05 census (`registry/census.json`, merged in #3817) carries **2,948 classes it does not map**, 19,320
models between them. `coverage.top_unmapped` lists the first 25; the ranks below come from `raw.counts` over all
2,948, so `Step1MoEForCausalLM` is rank 1 and `ErgoForCausalLM` rank 30. Every verdict below was read off the pinned
sources rather than inferred from the class name:

* the fork at **`101722c8fa681a056017d55a8575a5bcaf7feb39`** (the pin `registry/architectures.json` records): 322
  `TEXT_MODEL_MAP` entries, 924 `@ModelBase.register` names;
* upstream **`7258196bf3df9cd7d78e8a00111f5412cf8c55da`** (master, the same day): 341 entries;
* `registry/arch-drift-ack.json` for what the pin-bump ledger already carries;
* the live catalogue, for demand: 40,000 top-download `text-generation` repos walked through the HF API's `Link`
  cursor (the `skip` parameter stops at 4,000), reading `config.architectures[0]`.

A class name is not evidence. `K2HorizonForCausalLM` reads like a pin-behind because the tagline on every IFM repo
says "K2-Horizon", and the fork *does* register it — but the mapping is dead for a different reason (below).
Conversely `ErgoForCausalLM` reads like a normal arrival and is the one real pin-behind of the thirty; the 2026-12-04
review two sections up had it wrong for a day, saying upstream maps it to a served arch. It maps to `ergo`, which
this pin does not have — `arch-drift-ack.json` carries `ergo` as `needs-pin-bump` and the registry section above was
corrected the same day.

### (a) mappable now — a pinned converter already declares it, and this is a mapping bug

**None of the thirty is mappable in the registry today**, but one is a live defect rather than a gap:
`K2HorizonForCausalLM` is converted and served by this pin and blocked by a missing constant (below). The other
declared one, `ErgoForCausalLM`, the pin simply does not carry yet.

### (b) pin-behind and source-side — named by upstream or by the pin, blocked in the fork

* **`ErgoForCausalLM`** — rank 30, **77,816 downloads over 26 repos**, top `Amazon-FMR/Ergo`. Upstream
  `TEXT_MODEL_MAP` has `"ErgoForCausalLM": "ergo"`; `conversion/ergo.py` at upstream carries `ErgoModel` with
  `model_arch = gguf.MODEL_ARCH.ERGO` and 13 tensor names. Our pin has **neither** the converter class nor
  `ergo` in `registry/architectures.json`'s GGUF list. `arch-drift-ack.json` already records it as
  `needs-pin-bump` (upstream #33485, "MoE text decoder with a leading dense block run, a shared expert and sigmoid
  gating… 0 new tensors, 0 new KV keys"). A pin bump maps it and needs no review.
* **`K2HorizonForCausalLM`** — rank 11, **69,537 downloads over 8 repos**, top `IFM/K2-Horizon-7B` (plus the
  36B-A4B and 375B-A23B variants). **The pin converts it and the pin serves it; the converter cannot emit the file.**
  `conversion/__init__.py:157` maps `"K2HorizonForCausalLM": "k2_horizon"`, `conversion/k2_horizon.py:16` registers it
  with `model_arch = gguf.MODEL_ARCH.K2HORIZON`, and the runtime is complete: `src/llama-arch.cpp:182` names
  `LLM_ARCH_K2_HORIZON` as `"k2-horizon"`, `src/llama-model.cpp:390` builds `llama_model_k2_horizon`, and
  `k2-horizon` is already in `gguf_architectures.hrx` and in the tokenizer pre-rule table
  (`conversion/base.py`, `k2-horizon`). What is missing is one line in `gguf-py/gguf/constants.py`:
  **`MODEL_ARCH_NAMES` has 172 entries and no `K2HORIZON`**, while the `MODEL_ARCH` enum has it at
  `constants.py:762` (and its tensors `ATTN_V_GATE`/`ATTN_V_EXP` at `:1126-1127`, named at `:2403-2404`).
  `conversion/base.py:206` builds the writer with `arch=gguf.MODEL_ARCH_NAMES[self.model_arch]`, so converting any
  K2-Horizon checkpoint raises `KeyError` before a byte is written. **Upstream already fixed this**: its
  `MODEL_ARCH_NAMES` carries `MODEL_ARCH.K2HORIZON: "k2-horizon"` at `constants.py:1829`, with the tensor map at
  `:7297`. Our pin declares the enum and the tensors but never entered the name, so the fix arrives with the next
  pin bump — and the `registry_build.py` arm below is what stops the next missing entry from reading as a census gap
  in the meantime. The consequence for this page: the class is
  *unmapped for a converter defect, not for want of a graph*, and `tools/registry_build.py`'s `hf_to_gguf()` hides it
  by dropping any converter class whose arch is not in `MODEL_ARCH_NAMES` (`if not arch or arch == "MMPROJ" or arch not
  in names: continue`) — the same filter that keeps vision projectors out also swallows a missing-constant bug. This is
  a **fix in the fork and a regression test in `registry_build.py`**, not a registry edit, and it is the one item in
  this batch that changes behaviour today rather than after a pin bump.

### (c) non-LLM — text is not the whole model, or not the modality at all

* **`ParlerTTSForConditionalGeneration`** — rank 2, 1,573 models. Text-to-speech: `model_type: parler_tts`, a DAC
  codec decoder plus a text encoder. The LLM side of a TTS stack is upstream's `mtmd` path, tracked by #3847's
  speech child, not by a text architecture of its own. Out of scope for a decoder-only route.
* **`LlavaLlamaForCausalLM`** (rank 4, 453 models, top `liuhaotian/LLaVA-Lightning-7B-delta-v1-1`) and
  **`LlavaQwen2ForCausalLM`** (rank 18, 97 models, top `apple/FastVLM-0.5B`) — a **`llama` / `qwen2` text tower** with
  a SigLIP vision tower and a projector. Both trunks are mapped and served here; what is unmapped is the multimodal
  wrapper, which is the vision child of #3847 (#3864/#3865), not a new text graph. Recording the distinction matters:
  the trunk would convert today with the text converter alone, and an alias to `llama`/`qwen2` would load a
  text-only model and silently drop the projector.
* **`LISAForCausalLM`** (rank 26, 74 models, `xinlai/LISA-7B-v1`, `model_type: llava`) — a llava-format
  segmentation model: the trunk plus a SAM-style mask head. Same class of answer as the two above.
* **`NMMaskMoELLaVAQwen3ForCausalLM`** (rank 27, 73 models) — a Qwen3 MoE trunk inside a LLaVA wrapper with a
  masked-MoE router. Trunk path `qwen3`/`qwen3moe` is served; the wrapper is #3847.
* **`BertLMHeadModel`** (rank 8, 211 models) and **`RobertaForCausalLM`** (rank 13, 139 models) — encoder-only graphs
  with a **softmax over the vocabulary per position** (masked LM), not a KV-cached decoder. `bert` and
  `jina-bert-v3` *are* served, for their embeddings, and `conversion/bert.py:87` drops `cls.predictions.*` on purpose
  ("we are only using BERT for embeddings"). A causal alias would point an autoregressive route at a bidirectional
  graph, which computes a different function.
* **`BartForConditionalGeneration`** (rank 9, 178 models), **`BartForCausalLM`** (rank 17, 100),
  **`MBartForConditionalGeneration`** (rank 16, 112), **`MarianForCausalLM`** (rank 24, 76) — encoder-decoder
  seq2seq. There is a `t5`/`t5encoder` graph in the runtime and **no `bart`, `mbart` or `marian` architecture at all**,
  and no decoder-only route that a seq2seq checkpoint could be bent onto. `MBartForConditionalGeneration` already has
  a `registry/significant.json` row; the other three are the same answer and are recorded here rather than in the
  registry, because none of them can become mapped by accident.
* **`XGLMForCausalLM`** (rank 23, 78 models, 18,030 downloads, `KoboldAI/fairseq-dense-1.3B`) — a fairseq DENSE
  checkpoint (learned absolute positions, tie_word_embeddings) in xglm's own layout. No converter in either tree, no
  runtime arch, and its GGUF would be a new graph: this is the "unserved, but plausibly winnable" case in the whole
  batch, and it is not a pin bump.
* **`BioGptForCausalLM`** (rank 20, 86 models, 17,382 downloads, `microsoft/biogpt`) — a GPT-2-shaped decoder with its
  own class. `gpt2` *is* served and the tokenizer pre-rule is GPT-2's, so this is the one candidate for a converter
  registration in the fork — **not** a registry edit. Nothing upstream names it, so it is a converter line, not a
  mapping line.

### (d) remote code, custom, or toy — a documented won't-map

* **`Step1MoEForCausalLM`** — rank 1, **2,882 models**. Not a Transformers architecture: every one of those repos
  carries the class through `auto_map` to the uploader's own `modeling_*.py`. A registry entry would advertise a graph
  that does not exist anywhere. (An HF search for the class name returns nothing at all, which is its own signal: the
  census sees it in configs, the Hub's own search does not index it.)
* **`OpensciForCausalLM`** — rank 15, 123 models; already a `significant.json` row as a **remote-code** class.
* **`GrugMoeForCausalLM`** — rank 28, 72 models, already a `significant.json` row (marin-community research MoE).
* **`ChessForCausalLM`** — rank 3, 970 models: a board-game toy output head, not a language model.
* **`DynamicAlibiForCausalLM`** (rank 6, 245), **`DynamicForgettingForCausalLM`** (rank 7, 240),
  **`DynamicSlidingWindowForCausalLM`** (rank 22, 79) — research variants that rewrite attention masks at runtime
  from their own `modeling_*.py`; the representative config carries `auto_map` for both `AutoConfig` and
  `AutoModelForCausalLM`. Their whole point is a mask the graph does not have.
* **`OpenLMForCausalLM`** (rank 5, 266), **`MobileLLMForCausalLM`** (rank 10, 176), **`NanochatGPTForCausalLM`**
  (rank 14, 126), **`NanoChatForCausalLM`** (rank 25, 75), **`MixFormerSequentialForCausalLM`** (rank 12, 155),
  **`TransformerForCausalLM`** (rank 29, 68) — training-framework and nanogpt-style classes: single-uploader research
  exports, none named by upstream's converter, none with a published GGUF. Same standing as the `HyperNix0x*` classes
  in the 2026-12-04 section: the missing thing is a converter class in the fork, and nothing about the demand says it
  is worth writing.
* **`GPT2LMHeadCustomModel`** (rank 21, 84 models, 12,415 downloads, `bigcode/santacoder` and 69 others) — the
  `gpt2` graph under a "custom" class name, which is exactly what `gpt2` (served) already covers. Upstream registers
  only `GPT2LMHeadModel`/`GPT2Model`/`GPT2`, so the honest answer is a converter registration, not a graph.
* **`RwkvForCausalLM`** (rank 19, 90 models, `RWKV/RWKV7-G1m-*`) — an **unversioned** RWKV class. The pin serves
  `rwkv6`, `rwkv6qwen2`, `rwkv7` and `arwkv7`, and upstream registers the versioned names only
  (`Rwkv7ForCausalLM`/`RWKV7ForCausalLM`). Which graph an unversioned `RwkvForCausalLM` checkpoint needs is a
  question its own `config.json` answers per repo; a blanket alias would guess, and RWKV6 and RWKV7 are not the same
  graph.

**What this batch changes.** The registry still needs no hand edit — it is generated, and `k2-horizon` is already in
it. Two follow-ups, both waiting on the same pin bump: the `MODEL_ARCH_NAMES` line for `K2HORIZON` (already upstream,
see above) and `ergo`. In the engine, `tools/registry_build.py` gains `unnamed_converters()` with `tests/unnamed_converter_test.py`
wired into ctest, so a converter whose arch gguf-py cannot name is reported by `--check` instead of being swallowed by
the projector filter. The `(b)` list, ranked by downloads, is on #3866. The `(c)` and `(d)` classes get no `significant.json` row: a row is for classes
that look like a supported family and must not be aliased, and none of these was ever close.

## 2026-12-09: `Qwen4DMTPT1DraftModel` — reviewed, not an alias (engine#4074)

The 2026-12-09 census reported exactly one `!! UNCOVERED` class: **`Qwen4DMTPT1DraftModel`**, three models from
one uploader, all uploaded the same day — `karwin7664/Qwen4-35B-A3B-KO-DMTP-v4` (apache-2.0, 78 downloads),
`karwin7664/Qwen4-35B-A3B-KO-DMTP-v3` (apache-2.0, 75) and `karwin7664/vx-p6-ko-dmtp` (other, **415 downloads**,
the most-downloaded of the three: the same 84-tensor layout with the same three `mtp_prefix_conditioner` tensors,
at hidden 2560 instead of 2048, although its `model_type` is `qwen4_dmtp_draft` and its config declares neither
`has_mtp_prefix_conditioner` nor `dmtp_base`). It is a
T1-conditioned DMTP drafter — an **MTP-prefix conditioner in front of a DFlash2 tail**. Reviewed read-only from
`config.json`, the safetensors header (range request), the README and `metrics_dmtp.json`, plus a CPU conversion
attempt of the v4 checkpoint; nothing was copied and no other repo's weights were fetched.

**What it is.** `model_type: qwen3`, `architectures: ["Qwen4DMTPT1DraftModel"]`, no `auto_map`, bf16. Five layers,
hidden 2048, intermediate 6144, 16 heads / 2 KV, head_dim 128, `sliding_window` 2048 on all five, `block_size` 8,
`selector_rank` 256 / `selector_top_k` 16, `conv_kernel_size` 2 / `conv_group_size` 16, `has_mtp_prefix_conditioner:
true`, `has_embed_tokens: false`, `dmtp_base: RadixArk/Qwen4-35B-A3B-Dflash2`. `model.safetensors` is
**807,112,064 B / 84 tensors**: 75 layer tensors (15 per layer — q/k/v/o, q_norm/k_norm, gate/up/down, two
layernorms, `attention_conv.{base_kernel,kernel_projection}`, `mlp_conv.{base_kernel,kernel_projection}`), 3
`candidate_selector.*`, `fc`, `hidden_norm`, `norm`, and **3 `mtp_prefix_conditioner.{linear_fc,norm1,norm2}`**. The
side file `qwen4_ko_vocab64k_ids.txt` is their 64K draft vocabulary list, not a tensor. (The README and the config
disagree on `target_layer_ids` — `[19,23,27,31,35]` vs `[20,24,28,32,36]`; the config is the one that runs.)

**Why it is not an alias.** The DFlash2 tail *is* the skeleton we serve — `DFlash2DraftModel` is mapped and
`src/models/dflash.cpp` builds the conv and selector heads — so the class name alone reads as a rename. It is not:
the file carries three tensors and two config keys (`has_mtp_prefix_conditioner`, `dmtp_base`) that the tail has no
place for. Two runs of the pinned converter (`dd8c4f88d`, the `llama.cpp (hrx)` source in
`registry/architectures.json`) on CPU (torch 2.15.0+cpu, transformers 5.3.0):

* **as-is** — `ERROR:hf-to-gguf:Model Qwen4DMTPT1DraftModel is not supported`. `conversion/__init__.py:67` maps
  `DFlashDraftModel`/`DFlash2DraftModel` and `conversion/qwen.py:819` registers those two names, nothing else.
* **forced alias** (scratch copy, extra map entry) — conversion reaches **81 of 84 tensors** and then dies at
  `ValueError: Can not map tensor 'model.mtp_prefix_conditioner.linear_fc.weight'` (`conversion/base.py:632`). It
  fails loudly, so an alias would not silently compute the wrong thing — it would simply refuse the file, which is
  the honest outcome: the conditioner has no GGUF name and the graph that would consume it does not exist in the pin.

**Nothing upstream has it either.** `git grep -il dmtp` at the pin over `conversion/ src/ gguf-py/` is empty: no
llama.cpp converter registers the class, and there is no MTP-prefix-conditioner concept anywhere in the converter,
the arch enum or the kv table. There is nothing to map today, and no pin bump to wait for.

**What real support requires** (all four, else the drafter is only half-loaded):
1. converter tensors + names for `mtp_prefix_conditioner.{linear_fc,norm1,norm2}`, and the kv keys
   `has_mtp_prefix_conditioner` / `dmtp_base` (and the selector/conv keys the DFlash2 writer already emits);
2. a loader group in `src/models/dflash.cpp` that reads the conditioner and skips embedding lookup
   (`has_embed_tokens: false` — the drafter consumes the target's hidden states);
3. a graph tap of the **target's post-norm `h_MTP`** at the configured `target_layer_ids` — the same tap engine#4037
   needs for the `dflash`-format DMTP head, so the two issues should land together;
4. an **acceptance-rate** gate, not same-top-1: a draft's output legitimately differs from the target's greedy token,
   so equality tests are the wrong instrument here.

**Demand.** One uploader, one repo, no GGUF repack, and the base DFlash2 drafter is already servable, so the row is
`watch: report` and nothing is scheduled. The claim worth checking later is the one in their README: acceptance length
1.261 and `tau` 2.977 (V100, sglang) — unverified here. Tracked as a demand-gated item on engine#3866, deliberately
*not* one of its 18.

## 2026-12-10: `ErgoGTLLMForCausalLM` — not a new architecture, but not a file any converter reads (engine#4074)

The 2026-12-10 census run alerted on one `!! UNCOVERED` class, `ErgoGTLLMForCausalLM`, from
`GrandTensor/Ergo-gTLLM-MXFP4-FP8Dense` (uploaded 2026-12-10T02:54Z, apache-2.0, 1 uploader, 4
downloads, 129 shards plus a `salience.safetensors`, index `total_size` **607,920,454,656 B**).
Read from `config.json`, `gtllm_config.json` and the safetensors index/headers only — no weight bytes
were fetched, so the "cannot convert" half below is a reading of the file layout rather than a run.

**The graph is one we already have a row for.** `model_type` is `ergo` and the shape is the
`ErgoForCausalLM` shape: `model_flavor: 55b`, 64 layers, hidden 8192, 64 heads / 8 KV, `head_dim` 128,
256 experts top-8, `moe_intermediate_size` 4096, `first_dense_intermediate_size` 32768 with
`num_dense_blocks: 1`, `global_attention_every_n_layers: 4`, `local_attention_window: 512`,
`rope_theta: 1e6`, vocab 262144. `gtllm_config.json` names `base_model: Amazon-FMR/Ergo` at
`6c3135eb42` with `base_quantization_config: mxfp4`, so the class name carries the publisher's engine
("gTLLM") rather than a distinct graph.

**Two things still block it, and neither is a mapping.**

1. **The pin does not map `ergo` at all.** `ErgoForCausalLM -> ergo` is upstream's row; our `ergo` is
   pin-behind, which the 2026-12-04 review above already recorded. There is no backend to accept
   either class name until that bump lands.
2. **The files are a publisher-specific re-quantization no converter reads.** `gtllm_config.json`
   declares `format_version: gtllm.checkpoint.v1`, `track: track_a_mxfp4_fp8dense`,
   `dense_quant: fp8_e4m3_marlin_w8a16` at `group_128` with a separate float32 `*_scale` per linear
   (`shared_proj_canonical_nk`), `routed_experts: mxfp4` over 63 MoE layers × 256 experts,
   `router_bias_baked: true` (`step_topk_k48_d0p0200_zm`), `tok_embeddings: float32` and
   `lm_head: bfloat16`. The tensor names say the same from the file side (`model.safetensors.index.json`,
   1531 tensors): every layer carries `attention.wqkv.weight` + `.weight_scale` and
   `attention.wo.weight` + `.weight_scale`; the dense block 0 has `feed_forward.{up,down}.weight` +
   `.weight_scale`; the 63 MoE layers have `feed_forward.{up_proj,down_proj}` + `_scale` with **no**
   `.weight` (stacked experts) plus `gate_kernel`, `router_bias`, `shared_{up,down}_proj.weight` +
   `_scale`, `expert_output_norm.scale` and `shared_expert_output_norm.scale`; the top level is
   `tok_embeddings.weight` (F32), `norm.weight` (F32) and `output.weight` (BF16 262144×8192).

So even after the pin bump, a class→`ergo` mapping would hand the loader scale tensors and stacked
mxfp4 slots it cannot decode. **What real support requires:** the `ergo` pin bump (already tracked),
then a dequant repack of the `gtllm.checkpoint.v1` container — fp8 marlin group-128 and mxfp4 expert
slots back to BF16/GGUF — which is converter work for this publisher's format and has no upstream
equivalent to wait for.

**Demand.** One uploader, one repo, hours old at review time: the row is `watch: report` with nothing
scheduled, and the dequant path is a demand-gated item, deliberately not one of engine#3866's 18.

## 2026-12-12: `DSpineDraftModel` — a Qwen3 block drafter with a selected-prefix code bridge, not a DFlash2 tail (engine#4323)

`urakozz/Qwen3.8-27B-DSpine-b16-W4A16-g64-AutoRound` (repo created 2026-12-12, 0 downloads, apache-2.0,
AutoRound W4A16 g64, base `tencent/Qwen3.8-27B-DSpine-b16`). Its `config.json` says `architectures:
["DSpineDraftModel"]` with `model_type: qwen3`, five layers, `block_size: 16`, `hidden_size` 5120, 32 heads
over 8 KV, `head_dim` 128, `intermediate_size` 17408, `draft_vocab_size` 248320 (the target's vocabulary) and
`num_target_layers: 64` — and then a bridge the drafter family we serve does not have:

```
dflash_config.selected_prefix_code_bridge      {code_size 1024, rank 512, kappa 10}
dflash_config.selected_prefix_decode_mode      serial
dflash_config.selected_prefix_feature_layers   [1, 2, 3, 4, 5]
dflash_config.selected_prefix_feature_teacher_layers [1, 2, 3]
dflash_config.selected_prefix_last_write_refine {kind exact_sender, head_topk 16}
dflash_config.target_layer_ids                 [1, 16, 31, 46, 61]
code_bridge_second_pass                        {mode serial_table, first_exact 4, head_topk 16}
```

The 137-tensor `model.safetensors` is five plain Qwen3 blocks in AutoRound W4A16 (`qweight` / `qzeros` /
`scales`, with `q_norm` and `k_norm` per layer), an `fc`, `hidden_norm`, `norm`, **no token embedding and no
output head** — and six bridge tensors no writer names:

```
selected_prefix_bridge.early_read_weights      selected_prefix_bridge.gate.{weight,bias}
selected_prefix_bridge.feature_write_weights   selected_prefix_bridge.predecessor_gate.weight
selected_prefix_bridge.prev.weight             selected_prefix_bridge.read_weight
```

`serial_tables.safetensors` is the second-pass table, a second file in the repo.

**Why it is not an alias.** The pinned converter registers exactly two drafters — `@ModelBase.register(
"DFlashDraftModel", "DFlash2DraftModel")` at `conversion/qwen.py:819` — and `selected_prefix` appears nowhere
in `conversion/` or `src/` at the pin. It is also not the DFlash2 skeleton: that class has
`candidate_selector.*` and `attention_conv.*` and its config carries `conv_kernel_size` and `selector_rank`,
none of which this checkpoint or its `dflash_config` has. The quantization is not the obstacle:
`conversion/base.py:374` already dequantizes `qweight`/`qzeros`/`scales` from `quantization_config`.

**What real support requires:** GGUF keys and writers for the six bridge tensors and the second-pass table, a
loader group that reads them, a graph tap of the target's post-norm hidden at the named `target_layer_ids`,
and an acceptance-rate gate rather than same-top-1.

**Demand.** One uploader, one repo, created the day it was reviewed, no GGUF repack: the row is
`watch: report` with nothing scheduled, and the converter work is a demand-gated item, deliberately not one of
engine#3866's 18.

### `nanbeige_mla` — `VladHong/Nanbeige4.3-3B-MLA`

* **Class / model_type**: `NanbeigeMLAForCausalLM` / `nanbeige_mla`; example
  `VladHong/Nanbeige4.3-3B-MLA` (2026-12-13 census, 1 uploader, custom `auto_map`
  modelling code `modeling_nanbeigemla.py`).
* **Why an alias is wrong**: `model_type` is `nanbeige_mla`, a **distinct** type, not
  `nanbeige` — and the difference is real MLA, not a rename. The config carries
  `kv_lora_rank 448` with `qk_nope_head_dim` / `qk_rope_head_dim` / `v_head_dim`
  `128/128/128` (latent KV and the split-qk layout) and `num_loops: 2` (the model loops
  its layers twice). The pinned fork has `MODEL_ARCH.NANBEIGE`, whose model already reads
  `LLM_KV_NUM_LOOPS`, but there is no `nanbeige_mla` arch anywhere in the pin — no
  `MODEL_ARCH`, no converter branch (`grep -i nanbeige_mla` over `constants.py`,
  `llama-arch.cpp` and `convert_hf_to_gguf.py` returns nothing). Mapping the class to
  `nanbeige` would advertise a runtime capability that does not exist: the load would
  fail, or a converter would refuse the MLA tensors by name.
* **Real support needs**: an upstream `nanbeige_mla` arch with an MLA attention branch
  (the tensors are `deepseek2`-shaped, so `ArchTraits::split_kv_b` + `head_count_kv` is
  most of it) **and** `num_loops` carried through the MLA model, plus a fixture before any
  converter row is written. That is submodule-level work in the fork, not a registry edit.
* **Demand.** One uploader, one repo, no GGUF repack: `watch: report`, nothing scheduled;
  revisit if the class reaches the watcher's three-uploader alert or the pin gains the arch.

### `keural` — `mkd-ai/Keural-Lab-1214`

* **Class / model_type**: `KeuralForConditionalGeneration` / `keural` (text `keural_text`, vision
  `keural_vision`); example `mkd-ai/Keural-Lab-1214` (2026-12-15 census, 1 uploader, 0 downloads, apache-2.0,
  created the day of the census, one safetensors shard, no `auto_map`).
* **What it is**: a multimodal hybrid decoder — 60 text layers, **45 `linear_attention` + 15 `full_attention`**
  (`full_attention_interval 4`), `attn_output_gate true`, `linear_conv_kernel_dim 4`, `linear_key/value_head_dim 128`,
  `linear_num_key/value_heads 32`, `mamba_ssm_dtype float32`, `hidden_size 4096`, `intermediate_size 12288`, 32 heads
  / 8 KV, `head_dim 128`, `vocab_size 216064`, `max_position_embeddings 262144`; plus a vision tower
  (`vision_config`: depth 4, hidden 384, 6 heads, patch 16, `num_position_embeddings 2304`, `out_hidden_size 4096`;
  `image_token_id 13`, `video_token_id 14`). Tensors: `model.language_model.layers.N.{linear_attn.*, self_attn.*}`,
  `model.visual.blocks.N.*`, `lm_head.weight` (855 in total).
* **Why an alias is wrong**: the pinned llama.cpp (110e8b55) has no `keural` anywhere — `grep -i keural` over
  `convert_hf_to_gguf.py`, `src/` and the converter finds nothing, there is no `MODEL_ARCH`, and no converter
  branch reads `model_type: keural`. The text keys are the `qwen35` hybrid schema (`full_attention_interval`,
  `layer_types`, `attn_output_gate`, `linear_*`), which makes a `qwen35` mapping tempting — but the converter
  dispatches on `model_type` and nothing accepts `keural`, and the multimodal wrapper (`model.visual.blocks.*`,
  vocab 216064) is not what the `qwen35` writer reads. Mapping it would advertise a runtime capability that does not
  exist.
* **Real support needs**: an upstream `keural` arch with a converter (hybrid text tower + vision tower), then a
  fixture. Submodule-level work in the fork, not a registry edit.
* **Demand.** One uploader, one repo, created the day it was reviewed, no GGUF repack: `watch: report`, nothing
  scheduled; revisit if the class reaches the watcher's three-uploader alert or the pin gains the arch. (The earlier
  `KeuralMoECausalLM`, `hossain0909/keural-dpo2-final`, is a different family that shares the name.)

## 2026-12-17: `SDARDLoopForCausalLM` and `JanusQwen35ForConditionalGeneration` — no upstream converter yet (engine#4612)

The 2026-12-17 census run alerted on two `!! UNCOVERED` classes, both from one-uploader repos created the
day they were reviewed and both read from `config.json` alone (no weight bytes fetched).

**`SDARDLoopForCausalLM`** (`ameyades/sdar-dloop-b32-gsm8k-unlooped-tuned-step50`, 6 models from 1 uploader;
`model_type: sdar_dloop`). The config is a block-diffusion looped decoder: hidden 2048, 28 layers, 16 heads /
8 KV, head_dim 128, vocab 151936, 32768 positions, `block_length 32`, `loop_start 14`, `loop_end 20`,
`loop_lora_rank 32` / `loop_lora_alpha 32`, `apply_lora_on_pass0: true`, `default_extra_loops 0`,
`max_extra_loops 0`, `mask_token_id 151669`, base `JetLM/SDAR-1.7B-Chat-b32`. Card tags: `sdar_dloop`,
`dllm`, `block-diffusion`, `grpo`; the repo ships config, safetensors and `training_log.json`, no modeling code.
No upstream converter registers the class — `conversion/` has no sdar module and `src/llama-arch.cpp` has no
`sdar_dloop` arch — so the row is `watch: report`: not mappable yet. It is not an alias of a llama/qwen stack
because the looped LoRA passes and mask-token block diffusion are a graph the engine does not have, not extra
config keys around attention.

**`JanusQwen35ForConditionalGeneration`** (`Sehong/nirnav-v1-weights`, 1 model, `model_type: qwen3_5`). A
vision-language wrapper over a Qwen3.5 dense text tower (hidden 2560, head_dim 256, mixed linear/full_attention
`layer_types`), `janus_base_model Qwen/Qwen3.5-4B`, `janus_lora {alpha 128, r 64, merged true, layers 248}`,
`image_token_id 248056`, `janus_max_pixels 200000` / `janus_min_pixels 196608`, `lam 0.2`,
`reference_frame first`. No upstream converter registers the class, and the composite wrapper (Qwen3.5 tower
plus Janus image/embedding path and merged LoRA) is not an alias of `Qwen3.5ForCausalLM`. Recorded as
`watch: report`, not mappable yet; revisit if a backend ports Janus.


## 2026-12-18: `BartLSForConditionalGeneration` — no upstream converter yet (engine#4628)

The 2026-12-18 census run alerted on one `!! UNCOVERED` class from a one-uploader repo created the day it was
reviewed (`joshuaxia/bart-ls`, 0 downloads, apache/unknown license, config read from `config.json` alone; no
weight bytes fetched).

**`BartLSForConditionalGeneration`** (`model_type: bart_ls`, 1 model). An encoder-decoder BART variant —
`is_encoder_decoder: true`, `d_model 1024`, 12 encoder + 12 decoder layers, 16 heads, ffn 4096, vocab 50606,
`block_size 1024`, `pooling_layers 4`, `max_position_embeddings 16384`, `max_decoder_position_embeddings 1024`,
`tie_word_embeddings: true`, float32 weights. No upstream converter registers the class (`conversion/` has no
`bart_ls` module, `src/llama-arch.cpp` has no `bart_ls` arch), and the graph is a BART encoder-decoder, not a
decoder-only llama/qwen stack, so it is not an alias of any mapped class. Recorded as `watch: report`, not
mappable yet; revisit if a backend ports the converter.

## 2026-12-18: `Qwen4DSpine2DraftModel` — a Qwen4 DSpine2 speculative drafter, not a `Qwen4ExpTextModel` alias (engine#4633)

`tencent/Qwen4-35B-A3B-DSpine2-b8` (published 2026-12-17, 0 downloads, 4 likes, base
`Qwen/Qwen4-35B-A3B-FP8`). Its `config.json` says `architectures: ["Qwen4DSpine2DraftModel"]` with
`model_type: qwen3`, five layers, `hidden_size` 2048, 16 heads over 2 KV, `head_dim` 256,
`intermediate_size` 6144, `draft_vocab_size` 248320, `block_size: 8`, `num_proposals: 7`,
`has_embed_tokens: false`, `tie_word_embeddings: false`, **no token embedding and no output head** — and two
config blocks the mapped family does not have:

```
dflash_config   target_layer_ids [19, 23, 27, 31, 35] of 40, attention_mode gqa, conv_kernel_size 2,
                conv_group_size 16, mask_token_id 248077
dspine2_config  version 2, qsa_target_layers [23, 27, 31, 35, 39], qsa_head_dim 256, qsa_rotary_dim 64,
                qsa_num_heads 16 / 2 KV, qsa_use_qo_adapter true, aux_fusion_rank 512, ctx_slot_rank 512,
                enable_clsm_gdn true (gdn_layer_map [null, null, 34, 34, 38], gdn_modes
                ["none", "none", "readonly", "inblock_wy", "inblock_wy"]), enable_qsp_bridge true
                (qsp_core_k 8192, qsp_num_clusters 1024, qsp_cluster_cap 256, qsp_top_clusters 2,
                qsp_translator_rank 384, qsp_spine_dim 512, qsp_num_heads 8), tail_mode causal_dual,
                tail_intermediate_size 2048, tail_num_heads 16, k_sel 2048, w_loc 512,
                pass1_topk_cand 1024, use_fp8_weights true
```

The 244-tensor `model.safetensors` is its own architecture: `layers.*` 147 (`qsa_reader.*`, `gdn_reader.*`,
`clsm_gate.*`, `attn_conv.*`, `mlp_conv.*`, `ctx_inject_*`), `bridge.*` 66 (`core_ids`, `cluster_token_ids`
[1024, 256], `centroids_raw/unit`, `cluster_routers.*`, `gate/write/read/steer_*`, `spine_norm`, ...),
`tail_corrector.*` 11, `aux_fusion.*` 7, `slot_init.*` 5, `mtp_slot0.*` 4, plus `context_proj`/`context_norm`
and `layer_fusion_weights`.

**Why it is not an alias.** The day-0 watch called `Qwen4DSpine2DraftModel -> qwen4exp` an ALIAS on the family
prefix, but none of those tensor names exist in `conversion/qwen4exp.py`; `TEXT_MODEL_MAP` only routes to the
module, and the fork's drafter convention is its own architecture (`DFlashDraftModel`/`DFlash2DraftModel` at
`conversion/qwen.py:819` with `MODEL_ARCH.DFLASH`, `Eagle3DraftModel` -> `llama.py`, `DSparkDraftModel` ->
`qwen.py`). Registering the name on `Qwen4ExpTextModel` would let `convert_hf_to_gguf.py` accept the checkpoint
and write a GGUF with none of these tensors mapped and no embeddings — worse than refusing. The 2026-12-12
`DSpineDraftModel` review above reached the same conclusion for the first DSpine generation.

**What real support requires:** its own `MODEL_ARCH` and GGUF keys/writers for the qsa/gdn/clsm/bridge/tail
tensors, a loader group for them, a graph tap of the target's post-norm hidden at `target_layer_ids`
[19, 23, 27, 31, 35], and an acceptance-rate gate rather than same-top-1.

**Demand.** One uploader, one repo, published the day before review, no GGUF repack: `watch: report`, nothing
scheduled, a demand-gated item on engine#3866 and deliberately not one of its 18.

## 2026-12-21: `DoryForCausalLM` — reviewed, not an alias (engine#4705)

The 2026-12-21 watcher run alerted one `!! UNCOVERED` class: `DoryForCausalLM`, on
`alea-institute/alea-dory-107m-phase0-sw64k` (created 2026-12-21T03:51Z, 0 downloads, 0 likes, a from-scratch
107M research preview of ALEA's Dory-family model). The class is the NVIDIA Nemotron-Labs Dory 1.0 architecture
(`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`, 2026-10-16, and its NVFP4 copy); the 2026-12-20 census counts 33
models of the class. Transformers main carries `DoryConfig` / `DoryForCausalLM`; the alea repo ships config.json +
model.safetensors + tokenizer and no modeling code.

Config and tensor census (`alea-dory-107m-phase0-sw64k`, revision `bb4a27fe8295`):

* `architectures: ["DoryForCausalLM"]`, `model_type: dory`, dtype float32, 426,248,216 B model.safetensors.
* 24 layers = `n_input_layers` 6 + `n_recurrent_layers` 12 + `n_output_layers` 6, run as `n_recurrent_loops` 3
  passes over the recurrent section (`recurrent_kv_cache_mode: per_loop`); `layer_types` has 9
  `sliding_attention` (`sliding_window` 1024) + 3 `full_attention` + 12 `mlp`; `ngpt_alpha_init` 0.05.
* hidden 512, intermediate 1536, 8 heads / 2 KV, head_dim 64, vocab 65536, 65536, max_position_embeddings 8192,
  `use_cache: false`, `tie_word_embeddings: false`.
* 171 tensors: `backbone.embeddings.weight`, `backbone.layers.N.lambda_1` / `lambda_2`, `self_attn.{q,k,v,o,g}_proj.weight`,
  `self_attn.s_gate`, `self_attn.sqk`, `mlp.{gate,up,down}_proj.weight`, `mlp.suv_gate`, `mlp.suv_up`, `lm_head.weight`,
  `lm_head.logit_scale`.

**Why it is not an alias.** No mapped family has the looped structure or these tensors: `lambda_1`/`lambda_2` are
nGPT per-channel residual interpolation rates, `suv_gate`/`suv_up` scale the MLP, `s_gate`/`sqk`/`g_proj` gate the
attention, and the recurrent section runs three times. No upstream converter registers the class: `grep -i dory`
over the pinned fork `21d201d75` (`conversion/`, `src/`) and over upstream `convert_hf_to_gguf.py` is empty; there
is no `dory` MODEL_ARCH and no `dory` GGUF arch. Mapping the name to any existing class would let conversion
accept a checkpoint whose looped graph the engine cannot run.

**What real support requires:** its own `MODEL_ARCH` and converter (looped forward over the recurrent section,
per-loop KV cache or `last_loop`), a loader group for the lambda/suv/s_gate tensors, a graph path, and a fixture.
No GGUF repack of Dory 1.0 exists on HF today; fix/gguf repacks only exist for the unrelated 2024
`mistral-dory-12b` models. Recorded as reviewed, `watch: "report"`; revisit if a backend ports the converter or a
repack appears.

## 2026-12-24: `GlmLoopForConditionalGeneration` and `Dory2ForCausalLM` — two looped decoders (engine#4847)

The 2026-12-24 census left two `!! UNCOVERED` classes (engine#4847). Neither is an alias of a mapped family, and neither is in the
pinned backend (`registry/sources`: fork `21d201d75`), so both are recorded as reviewed, `watch: "report"`.

**`GlmLoopForConditionalGeneration` (GLM-5.4; 11 models in the 2026-12-24 census; watcher alert
`0xSero/GLM-5.4-EXL3-3.05bpw`).** Official `zai-org/GLM-5.4` (2026-12-01, transformers 5.28.0, mxfp8 e4m3):
`model_type: glm_loop`, text config hidden 6144 / intermediate 12288 / moe_intermediate 2048, vocab 154880, 78
layers = 26 prelude + 28 recurrent x 2 loop cycles + 24 coda, 64 heads / 64 KV, 256 routed experts / 8 per token,
layer_types all `indexed_attention` (DSA indexer topk 2048, full+shared pattern), `loop_swa_window` 128, 1 nextn
predict layer, plus a `glm_loop_vision` tower (depth 24, hidden 1024, image_size 448). GGUF repacks exist with
`general.architecture` `glm-loop` (`AtomicChat/GLM-5.4-GSQ-RCO-GGUF`, `ahnafnafee/GLM-5.4-Uncensored-GGUF`), built
against the unmerged Atomic Bot fork. Upstream merged GLM-5.4 text support on 2026-12-24 in
`ggml-org/llama.cpp#35707` (`29bf7a1b2`). The 2026-12-25 upstream snapshot includes `glm-loop`.
The pinned fork at `377669031` still lacks this decoder. Text support requires a pin update.
Vision support also requires a route for the vision tower.

**`Dory2ForCausalLM` (NVIDIA Nemotron-Labs Dory 2.0 4B; 25 models in the 2026-12-24 census; watcher alert
`javiermtinez/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-abliterated`).** Official
`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (2026-12-20, bfloat16, 2 shards): `model_type: dory2`, hidden 3072,
intermediate 12288, 52 layers = 14 input + 24 recurrent x 4 loops + 14 output, relu2, 24 heads / 8 KV, head_dim
128, vocab 131072, max_position 262144, Gated DeltaProduct linear attention plus full attention (householder 3,
key/value dims 64/32), loop conditioning 256 / adapter rank 256, layer_types a linear_attention/full_attention/mlp
mix. NVIDIA's own GGUF repack (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`) declares `dory2` and says llama.cpp
support is only in PR `ggml-org/llama.cpp#32766` (draft pending rectangular GDN #32765). The pinned fork
`21d201d75`, fork main and upstream master have no `dory`/`dory2`; Transformers main has Dory 1.0 only. Dory 1.0
(`DoryForCausalLM`) was already declined in engine#4705. Real support = the #32766 port once it merges and the pin
carries it.

Recorded as reviewed, `watch: "report"`; revisit when a pin includes either upstream PR or a backend ports the
converter.

## Rootformer v26 for Qwen4 (engine#4985, 2026-12-30)

The [published config](https://huggingface.co/enver/rootformer-qwen4-35b-a3b/blob/d56b431652a0ca00223002660695dc8e7add36cd/config.json)
declares `Qwen4RootformerAdapterV3` with model type `rootformer_qwen4_adapter`. The
114,912,176 adapter parameters load alongside a separate frozen `Qwen/Qwen4-35B-A3B`
checkpoint at revision `c93e56b88723`. Mapping the adapter to the base model would
skip the learned Arabic behavior.

The [model card](https://huggingface.co/enver/rootformer-qwen4-35b-a3b/blob/d56b431652a0ca00223002660695dc8e7add36cd/README.md)
describes a causal session mask that activates on the first Arabic script and stays
active for subsequent tokens, including English. Support requires loading the adapter,
applying its attention, Gated DeltaNet and MoE changes, and preserving that mask
across prefill and decode. Verify a mixed-language continuation and a fresh session
with the mask reset before enabling a route. The census keeps this class visible
with `watch: "report"`.

## 2026-12-31: `HankyuForCausalLM` — reviewed, not an alias (engine#5022)

The 2026-12-31 census watch raised one `!! UNCOVERED` class (engine#5022). Its single model is
`HankyuAI/Hankyu-0.1` ([repository revision `0381e9e8b98a6294f55e5d056e83e9a7f9fca97c`](https://huggingface.co/HankyuAI/Hankyu-0.1),
created 2026-12-31T01:53Z, 0 downloads, the author's only repo; there is no second model of the
class and no GGUF repack on the Hub). The model card says it is a byte-level transformer trained
from scratch in tinygrad for NodeDOS, the author's browser mini OS, and the repo ships only
`config.json`, `model.safetensors` (29 F32 tensors, 600 KB), `checkpoint.npz`, `README.md` and
`banner.png` — no modeling code, no `auto_map`, no tokenizer file. So its graph is read from the
safetensors header and the author's own reference code, not from a Transformers class.

**Config and tensors.** `config.json`: `architectures [HankyuForCausalLM]`, `model_type hankyu`,
`vocab_size 256` (`"tokenizer": "byte-level"`, one byte per token), `hidden_size 56`,
`num_hidden_layers 3`, `num_attention_heads 4`, `max_position_embeddings 128`. The safetensors
header names the graph: `tok.weight [256, 56]`, `pos.weight [128, 56]` (learned absolute
positions), per layer `blocks.N.{ln1.weight, ln1.bias, qkv.weight [168, 56], proj.weight [56, 56],
ln2.weight, ln2.bias, fc.weight [224, 56], fc2.weight [56, 224]}` for `N` = 0..2, `lnf.weight` /
`lnf.bias [56]`, and `head.weight [256, 56]` (separate from `tok.weight`, so untied). The 29
tensors and their shapes sum to 149,520 parameters, the count the model card quotes.

**Exact math** (the author's NodeDOS repo, `belugaRtx5080/NodeDOS`, commit `d5335ba632`:
[`ai/train.py`](https://github.com/belugaRtx5080/NodeDOS/blob/main/ai/train.py) and
`kernel/kernel.c`, `#define AI_D 56`, `AI_HEADS 4`, `AI_CTX 128`): `tok` plus `pos` at the input;
pre-norm LayerNorm with eps 1e-5; a fused bias-free QKV projection `56 -> 168`; 4 heads of
`head_dim` 14 (56 / 4); score scale 1/sqrt(14); causal softmax; output projection 56 -> 56 and a
residual; a LayerNorm, `fc` 56 -> 224, tanh-approximation GELU, `fc2` 224 -> 56 and a residual;
then a final LayerNorm and `head` 56 -> 256.

**Why an alias is wrong.** The checkpoint is GPT-2-shaped (learned absolute positions, pre-norm
LayerNorm, tanh GELU, fused QKV, 4x MLP), but no pinned converter accepts it. The pinned fork
`260742e4` (1bit-MONSTER/llama.cpp) has no `hankyu` in `conversion/__init__.py` (0 hits), no
`conversion/hankyu.py` in its tree, and no `hankyu` arch in `src/llama-arch.cpp` (0 hits);
upstream master `conversion/__init__.py` has 0 hits and GitHub code search for `hankyu` in
`ggml-org/llama.cpp` returns 0, as does a `HankyuForCausalLM` search in
`huggingface/transformers`; no llama.cpp issue or PR mentions it. The fork's `conversion/gpt2.py`
at the pin registers `GPT2LMHeadModel`, `GPT2Model` and `GPT2` only, and it reads
`transformer.h.N.attn.c_attn` / `c_proj` / `c_fc`, `wte`, `wpe`, `ln_1`, `ln_f` names this
checkpoint does not carry; llama.cpp GGUF also needs an explicit vocabulary/merges list, while the
repo ships a 256-byte vocabulary and no tokenizer file at all. Mapping `HankyuForCausalLM` to
`gpt2` or `llama` in `registry/architectures.json` would advertise support no pinned graph has.

**What real support requires:** an upstream llama.cpp converter (its own `HankyuForCausalLM`, or a
GPT-2 subclass that renames `tok/pos/blocks/lnf/head` to the GPT-2 GGUF tensors and emits a
byte-level 256-token vocabulary), plus a `MODEL_ARCH` if the graph differs. Recorded as reviewed,
`watch: "report"`; revisit if a pin ports a converter or a GGUF repack appears.

## 2027-01-02 · `DumontForCausalLM` (engine#5029)

[Pororoca 0.1.0 1B](https://huggingface.co/joaovjo/Pororoca-0.1.0-1B/tree/3e0346f93ab1050e18ae6399f8c548102c42ba65)
declares `model_type=dumont`, hidden size 2048 and six cycles. Its
[`DumontModel`](https://huggingface.co/joaovjo/Pororoca-0.1.0-1B/blob/3e0346f93ab1050e18ae6399f8c548102c42ba65/modeling_dumont.py#L521)
has an entry SSM, six cycles of trapezoidal SSM, associative delta, sparse graph
attention and SwiGLU, then an exit SSM and delta. The generic `linear_attention`
label in the config covers two distinct recurrent operations. Substituting a
single linear-attention graph would discard that distinction.

The HRX llama.cpp pin `6654fad85d7d` contains no Dumont converter or runtime
architecture. The NPU forward has no Dumont route. On 2027-01-02 the maintainer
declined a port for now. The census counts Dumont as declined and the watcher
reports future sightings without raising an alert. Revisit support when a
converter and the recurrent and attention state handling have been tested
against the author's reference for prefill and decode.
