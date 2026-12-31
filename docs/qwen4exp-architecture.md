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
# qwen4exp — the Qwen4 / Qwen3.8-Flash-Next architecture, as this tree implements it

Status: notes taken 2026-12-29 from the code in this tree (everything below is read from
`third_party/llama.cpp/src/models/qwen4exp*.cpp`, `llama-arch.cpp`, `llama-memory-hybrid-idx.*`,
`third_party/llama.cpp/conversion/qwen4exp.py` and the real `qwen4exp` GGUFs in
`/home/bcloud/models/ciru-iu4/` and `/home/bcloud/models/hf/models--Qwen--Qwen4-35B-A3B/`).
It is a map for anyone porting qwen4exp to another runtime (Q4NX/NPU, etc.).

## 1. What kind of model it is

A **hybrid attention MoE decoder** with four non-standard blocks stacked together:

1. **Hyper-connections (HC)** replace every layer norm: the residual stream is `hc` parallel
   streams `[n_embd, hc, T]` (qwen4exp: hc = 4) instead of one vector, and each sub-layer
   reads a mixed view of them and scatters its output back with per-stream gates.
2. **Gated-delta-net linear attention** (from Qwen3.5) on 3 of every 4 layers
   (`full_attention_interval = 4`), with a sigmoid output gate.
3. **QSA (Query-Sparse Attention) block-sparse full attention** on every 4th layer: a small
   *indexer* scores blocks of `compress_ratio` (4) KV cells, the top `indexer_top_k / ratio`
   blocks plus the incomplete tail are kept, and GQA attends only to those cells. There is no
   dense softmax over the full context.
4. **PLE n-gram hash embeddings** on one layer (`ple_layer_ids = [2]`, 0-based): token n-grams
   are hashed into a large shared table to produce a per-position embedding injected at that
   layer.

MoE FFN: 256 routed experts (top-8) + one shared expert with a sigmoid gate, all with
`n_ff_exp = 512`. Plus an **MTP head** (one extra full-attention QSA block) and an optional
**looped-depth adapter** (re-run a core of layers T times) and an optional **PLE sidecar**
(CIRUPLE1 paged table) so the model can ship without the giant n-gram table in the GGUF.

Reference model: `Qwen/Qwen4-35B-A3B` (HF class `Qwen4MoeForConditionalGeneration`,
`model_type qwen4_moe` → GGUF arch `qwen4exp`). Also `Qwen/Qwen3.8-Flash-Next` (48 layers).

## 2. Hyper-connections (HC)

Hparams: `qwen4exp.hyper_connection.count` (hc, 4), `qwen4exp.hyper_connection.low_rank`
(hc_low_rank, 256; DeepSeek-V4 leaves it absent = full rank).

The residual is `res_hc: [n_embd, hc, T]`. Output width of the trunk: `n_embd_out = hc * n_embd`.

Each of the two sub-layers per block (attn, FFN) has its own mixer:

- `hc_attn_norm` / `hc_ffn_norm`: **grouped RMSNorm** — RMS over *one stream* (n_embd), then
  multiplied by a `[n_embd, hc]` gamma (`hc_norm`), loaded with `TENSOR_ALLOW_RESHAPE`. In HF
  checkpoints the gamma is stored zero-centred; the converter folds it to `(1 + w)`.
- `hc_attn_up` (`[hc_lr, hc_dim]`), and the down/inject pair `hc_attn_down` (`[hc_dim, hc_lr]`)
  + `hc_attn_inject` (`[hc_dim, hc]`) — the converter merges those two into
  **`hc_attn_down_inject`** (`[hc_dim, hc_lr + hc]`) so one matmul produces both; the loader
  also accepts the separate pair.
- Math (`build_hc_mix` in `qwen4exp.cpp`):
  ```
  xn     = rms_norm(res_hc, eps) * w_norm              # per stream, gamma [n_embd, hc]
  lo     = silu(down(xn) / hc)                          # [hc_lr, T]
  gate   = up(lo)                                       # [hc_dim, T] -> [n_embd, hc, T]
  mixed  = mean_s(res_hc * sigmoid(gate))               # [n_embd, T]
  inject = down_part_of_merged(xn) / hc  (or inject(xn)/hc)  # [hc, T]
  ```
  and the scatter (`build_hc_combine`):
  ```
  w      = 2 * sigmoid(inject)                          # [hc, T], centred on 1
  res_hc = res_hc + w[:, :, None] * block_out[:, None, :]
  ```
  So each stream gets an additive share, `w_s * out`, with its own gate.

Final head: there is **no `output_norm`** — the last HC mixer `hc_head_norm/down/up` is the
output norm: `mean_s(res_hc * sigmoid(up(silu(down(norm(res_hc))/hc))))` → `[n_embd, T]` →
`output.weight`. The MTP draft reads the flattened `[hc*n_embd, T]` trunk residual *before*
the final mixer (`res->t_h_nextn`).

## 3. Linear attention (GDN, 30 of 40 layers)

Hparams: `ssm.conv_kernel` (4), `ssm.state_size` (128 = head_k_dim = head_v_dim),
`ssm.group_count` (16 = n_k_heads), `ssm.time_step_rank` (32 = n_v_heads),
`ssm.inner_size` (4096). `attention.recurrent_layers` (array of 40 bools) or
`full_attention_interval` (default 4) decides which layers are linear.

Per layer:
- `attn_qkv` (`[n_embd, key_dim*2 + value_dim]`, key_dim = 128*16 = 2048, value_dim = 128*32 =
  4096 → 8192 wide), `attn_gate` (`[n_embd, value_dim]`) — the converter merges into
  **`attn_qkv_gate`** `[n_embd, 2*key_dim + 2*value_dim]` (= 12288).
  Note: the layer loader computes `conv_dim = key_dim*2 + value_dim` and the qkv width as
  `key_dim*2 + value_dim`, with a separate z/gate of `value_dim`.
- `ssm_conv1d` `[conv_kernel, conv_dim]`; `ssm_dt` bias `[n_v_heads]`; `ssm_a` `[n_v_heads]`
  (no `.weight` suffix; `-exp(A_log)` folded into the sign of the stored value);
  `ssm_beta`/`ssm_alpha` (`[n_embd, 32]` each) merged into **`ssm_beta_alpha`**
  `[n_embd, 64]` — beta rows first then alpha.
- `ssm_norm` `[128]` (per value head), `ssm_out` `[value_dim, n_embd]`.
- Math (`build_layer_attn_linear`):
  `qkvz` → split q/k/v (conv channels = 2*2048 + 4096 = 8192) → depthwise `ssm_conv` + SiLU →
  q,k L2-normalised, k heads repeated to v heads → `gated delta net` with
  `gate = ssm_a * softplus(alpha + ssm_dt)`, `beta = sigmoid(beta)` → output normalised with
  **`rms_norm * sigmoid(z)`** (`build_norm_gated`: the one numeric difference from Qwen3.5's
  GDN, which uses SiLU) → `ssm_out`.
- Conv/SSM states live in the recurrent cache rows `get_r_l(il)` / `get_s_l(il)`.

## 4. Full attention + QSA (10 of 40 layers, plus the MTP block)

Full-attention layers: `layer_types[i] == "full_attention"` (every 4th: 3,7,11,…).
Hparams: `attention.head_count` 16, `attention.head_count_kv` 2, `attention.key_length` =
`value_length` 256, `rope.dimension_count` 64 with **interleaved M-RoPE**
(`rope.dimension_sections` [11,11,10,0] default, `rope.freq_base` 10^7, partial rotary 0.25).

- `attn_q` is `[n_embd, head_dim * n_head * 2]`: **query and gate interleaved per head**
  (`Qcur_full` is viewed with stride 2*head_dim, taking even halves as Q and odd halves as
  gate). `attn_k`, `attn_v` with 2 KV heads; `attn_output` `[head_dim*n_head, n_embd]`.
  `attn_q_norm` / `attn_k_norm` `[head_dim]` (RMS). `gate = sigmoid(Qcur_full_gate)` multiplies
  the attention output before the output projection.
- Indexer (only on full-attn layers): `indexer.q_proj` `[n_embd, indexer_n_head * indexer_head_dim]`
  (4×128 = 512), `indexer.k_proj` `[n_embd, 128]`, `indexer.q_norm` / `indexer.k_norm` `[128]`.
  HF has one fused `indexer.index_qk_proj` that the converter splits.
- QSA algorithm (`build_qsa_sel`):
  1. Raw indexer key for each token: `k_raw = indexer.k_proj(cur)`, stored in the **indexer
     KV cache** (one key per token, a third cache beside attn KV and recurrent state —
     `llama_memory_hybrid_idx`). Cache rows store `raw key | pooled key`.
  2. Pooled key per block of `compress_ratio` (4) cells, **in cache (sequence) order**,
     mean over the block's raw keys → RMSNorm by `indexer.k_norm` → M-RoPE at the block's
     first member's position. Blocks are recomputed only when an ubatch completes them;
     the pooled key is scattered into its cache cell.
  3. Query `q = reshape(indexer.q_proj(cur), 128, 4, T)` → `q_norm` → M-RoPE.
  4. Score every pooled key with the "lightning indexer" (unweighted, scale 1/sqrt(128)):
     `score = sum_h relu(q_h · k_pool) / sqrt(128)`.
  5. `top_k` the `indexer_top_k / kpool` (= 512) best pools; the mask keeps the cells of those
     pools plus the `kpool-1 = 3` tail cells of the current block. The mask is `[n_kv, T]`,
     `-inf` elsewhere (fused `top_k_mask` or a scatter path).
  6. Dense GQA over the kept cells (`build_attn_qsa` → `build_attn_mha` with the QSA mask
     instead of the causal mask). `n_sel = kpool * n_top_pool + kpool - 1`.
  Indexer heads (4) are too few for the CUDA lightning-indexer kernel; it uses plain ops.
- Related hparams: `attention.indexer.head_count` 4, `key_length` 128, `top_k` 2048,
  `attention.compress_ratios` — per layer, 0 for linear layers and `indexer_compress_ratio`
  (4) for full-attn layers *and the MTP block*. All QSA layers must share one ratio, and
  `top_k % ratio == 0`.

## 5. MoE FFN

`expert_count` 256, `expert_used_count` 8, `expert_feed_forward_length` 512,
`expert_shared_feed_forward_length` 512.
- Router `ffn_gate_inp` `[n_embd, 256]` (bf16, host top-k softmax).
- Routed `ffn_gate_exps` / `ffn_up_exps` `[n_embd, 512, 256]`, `ffn_down_exps` `[512, n_embd, 256]`
  (GGUF ggml order: ne0 = in). The C1_G16 (types 45/46) CIRU checkpoints quantise exactly
  these three.
- Shared expert: `ffn_gate_shexp`, `ffn_up_shexp` `[n_embd, 512]`, `ffn_down_shexp`
  `[512, n_embd]`, plus a per-token gate `ffn_gate_inp_shexp` `[n_embd]` → `sigmoid` → the
  shared expert output is added to the routed output.
- Dense variant (n_expert == 0): plain `ffn_gate/up/down`.

## 6. PLE n-gram hash embedding (layer 2 only)

Hparams: `ple.layers` [2], `ple.ngram_size` 3, `ple.heads_per_ngram` 8,
`ple.conv_kernel` 4, `ple.eos_token_id`, `ple.image_token_id`,
`embedding_length_per_layer_input` 128 (ple_head_dim), `ple.layer_multipliers[3]`,
`ple.head_offsets[n_heads]`, `ple.head_vocab_sizes[n_heads]` where
`n_heads = (ngram_size-1) * heads_per_ngram = 16`.
- Table: `per_layer_token_embd` (`token_embd`-like, `[ple_head_dim, rows]`); the table is
  **huge** (~95 GiB of rows for the full model) and is normally a **CIRUPLE1 sidecar** file
  (`qwen4exp-ple-sidecar.cpp`: paged, Q8_0 rows, checksummed), or appended natively.
  `per_layer_token_embd` may be absent when a sidecar is given.
- Hash (`llm_graph_input_ple::set_input`, host-side, int64): for token n at position t, for
  each n-gram length n=2..ngram_size:
  `mixed = XOR_{j<n} (ctx[j] * layer_multipliers[j])`, `ctx[0]` = current token, older
  positions from the KV cell's `ext.tok` prev-token list, any EOS / missing predecessor → EOS
  (window reset). Then per head `h_i` in that n-gram's group:
  `row = mixed % vocab[h_i] + offset[h_i]`. Image positions hash the image token id.
- Injected before the attn mixer of the PLE layer (`build_ple`):
  `key = ple_key(emb)` `[hc_dim]`, `value = ple_value(emb)` `[n_embd]`;
  `query = norm_query(res_hc)` grouped RMS `[n_embd, hc]`; `key` grouped RMS `[n_embd, hc]`;
  `s = sum_rows(key * query) / sqrt(n_embd)`; `gate = sigmoid(sign(s) * sqrt(|s|))`;
  `gated = value * gate` broadcast over hc; `norm_conv` grouped RMS; depthwise causal conv
  with dilation = ngram_size, kernel `ple_conv1d` `[kern, hc_dim]` (state in its own recurrent
  row `get_p_l(il)`), SiLU; `res_hc = res_hc + gated + conv_out`.

## 7. MTP head (`blk.<n_layer>.*`, n_layer_nextn = 1)

Extra block at index `n_layer` (40) with all trunk layer tensors (HC mixers, full-attn QSA
attention with indexer, MoE FFN) plus:
- `nextn.eh_proj` `[2*n_embd, n_embd]` (HF: `mtp.fc_embedding` and `mtp.fc_hidden`
  concatenated → `eh_proj([e; h_s])`), `nextn.enorm` `[n_embd]` (token embedding RMS),
  `nextn.hnorm` `[hc*n_embd]` (RMS over the whole flattened `[hc*n_embd]` trunk residual, not
  per stream), `nextn.hc_head_norm/down/up`.
- Graph (`graph_mtp`): `e = token_embd(token)`, `h = trunk h_nextn` (flattened hc*n_embd);
  `enorm(e)` repeated over hc, `hnorm(h)` reshaped `[n_embd, hc, T]`; concat → `eh_proj` →
  `res_hc` `[n_embd, hc, T]`; one full QSA attention block + MoE; the draft's next input is
  `res->t_h_nextn`; final `hc_head` mixer → `output`.
- Draft vocab: an optional `d2t` I64 tensor scatters draft logits back to the full vocab
  (`qwen4exp_draft-vocab.cpp`).
- The MTP block's `compress_ratios` = indexer_compress_ratio too, so it is a QSA layer.

## 8. Looped depth (optional, `--loop-adapter`)

Looped-Qwen4 (Jason Titus, MIT) adapter GGUF: `adapter.type = "loop"`,
`loop.num_passes` T, `loop.core_start`, `loop.core_end`, `loop.hc_count`, `loop.hidden_size`,
`loop.cd_omega`, `loop.mixer_layers[]`; tensors `entry_a/entry_b`, `norm_s/norm_a`, `gs/gm`
per extra pass, per-mixer `a/b/norm/gamma/kappa`. The core layers `[core_start, core_end)`
are re-run T-1 extra times: each pass starts again from the anchor `res_hc` entering the core
and combines with the looped state (LoopCD); `mixer_layers` get their per-pass
`1+tanh(dkappa)` / `tanh(gamma)` modulation. Memory allocates virtual layer ids
(`n_layer_loop = (T-1)*(core_len)`).

## 9. Tensor list (GGUF → HF)

GGUF (qwen4exp) ↔ HF (`model.language_model.*`):

| GGUF | HF | shape (35B-A3B) |
|---|---|---|
| `token_embd.weight` | `embed_tokens.weight` | [248320, 2048] |
| `output.weight` | `lm_head.weight` | [248320, 2048] |
| `output_hc_norm/down/up` | `hyper_connection_mixer.hc_norm/input_mix_weight_down/up` | [2048,4]/[256,8192]/[8192,256] |
| `blk.N.hc_attn_norm` | `layers.N.attn_hyper_connection.hc_norm.weight` | [2048,4] |
| `blk.N.hc_attn_up` / `hc_attn_down`+`hc_attn_inject` | `input_mix_weight_up` / `input_mix_weight_down` + `block_inject_weight` | [8192,256] / [256,8192]+[4,8192] → merged |
| `blk.N.hc_ffn_*` | `mlp_hyper_connection.*` | same |
| `blk.N.attn_qkv` + `attn_gate` | `linear_attn.in_proj_qkv` + `in_proj_z` | [8192,2048] + [4096,2048] → merged 12288 |
| `blk.N.ssm_conv1d` | `linear_attn.conv1d.weight` | [4, 8192] |
| `blk.N.ssm_dt` (bias) | `linear_attn.dt_bias` | [32] |
| `blk.N.ssm_a` | `linear_attn.A_log` | [32] |
| `blk.N.ssm_beta`+`ssm_alpha` | `linear_attn.in_proj_b` + `in_proj_a` | [32,2048] each → merged `ssm_beta_alpha` |
| `blk.N.ssm_norm` / `ssm_out` | `linear_attn.norm.weight` / `out_proj.weight` | [128] / [2048,4096] |
| `blk.N.attn_q` | `self_attn.q_proj` | [8192,2048] (q+gate interleaved) |
| `blk.N.attn_k` / `attn_v` | `k_proj` / `v_proj` | [512,2048] each (2 KV heads) |
| `blk.N.attn_output` | `self_attn.o_proj` | [2048,4096] |
| `blk.N.attn_q_norm` / `attn_k_norm` | `q_norm` / `k_norm` | [256] |
| `blk.N.indexer.q_proj` / `k_proj` | split from `indexer.index_qk_proj` | [512,2048] / [128,2048] |
| `blk.N.indexer.q_norm` / `k_norm` | `indexer.q_layernorm` / `k_layernorm` (+1 folded) | [128] |
| `blk.N.ffn_gate_inp` | `mlp.gate.weight` | [256, 2048] |
| `blk.N.ffn_{gate,up}_exps` / `ffn_down_exps` | `mlp.experts.gate_up_proj` / `down_proj` | [512,2048,256] / [2048,512,256] |
| `blk.N.ffn_gate_inp_shexp` | `mlp.shared_expert_gate.weight` | [2048] |
| `blk.N.ffn_{gate,up,down}_shexp` | `mlp.shared_expert.*` | [512,2048]/[512,2048]/[2048,512] |
| `blk.N.ple_key` / `ple_value` | `ple.key_proj` / `value_proj` | [8192,2048] / [2048,2048] |
| `blk.N.ple_norm_key/query/conv` | `ple.norm_key/query/conv` (+1 folded) | [2048,4] |
| `blk.N.ple_conv1d` | `ple.conv1d.weight` | [4, 8192] |
| `per_layer_token_embd.weight` | `ple.ple_embedding.ngram_embedding.shard_*` (128 shards → native) | rows×128 |
| `blk.40.nextn.eh_proj` | `mtp.fc_embedding`+`mtp.fc_hidden` concat | [4096,2048] |
| `blk.40.nextn.enorm` / `hnorm` | `mtp.pre_fc_norm_embedding` / `_hidden` | [2048] / [8192] |
| `blk.40.nextn.hc_head_norm/down/up` | `mtp.hyper_connection_mixer.*` | [2048,4]/[256,8192]/[8192,256] |

## 10. KV / memory layout

`llama_memory_hybrid_idx` = hybrid (recurrent state rows + KV cells) **plus** a third KV
cache `mem_idx` holding one indexer key row per token (raw key | pooled key), one cell per
attention cell. QSA's pooled-key blocks follow the cells' **cache order** (per sequence),
blocks are `compress_ratio` consecutive cells; the last (incomplete) block's cells are the
tail of the selection. Sequence edits invalidate the indexer cache (`mem_idx_stale`).
Recurrent layers keep several rows per sequence (`n_rs_seq` rollback slots) for the conv and
SSM state, the PLE conv history being yet another row (`get_p_l(il)`).

## 11. Real checkpoint (CIRU IU4, 2026-12)

- `general.architecture = qwen4exp`, 40 layers (30 GDN + 10 QSA), hc 4, hc_low_rank 256,
  n_embd 2048, head_count 16, head_count_kv 2, head_dim 256, rope 64/10^7, ssm conv 4 /
  state 128 / groups 16 / rank 32 / inner 4096, experts 256/8, ff 512, shared 512,
  indexer 4 heads × 128, top_k 2048, compress 4, PLE ngram 3 heads/ngram 8 conv 4,
  ple_head_dim 128, 1 PLE layer (index 2), context 1048576, vocab 248320.
  `attention.recurrent_layers` and `compress_ratios` arrays are present (run-length-encoded
  arrays in this file are empty when uniform: the loader falls back to the interval/ratio rules
  — actually here `recurrent_layers` came from the file; the dumper printed `[]` because the
  array reader in my quick dump skipped ints).
- C1_G16 quantised routed experts: types 45 (K=2048: gate/up) and 46 (K=512: down), each row
  with an F16 scale (`*.c1_rows`) and a 256-entry (d,m) codebook per expert (`*.c1_table`)
  (see `tools/ciru_c1.py`).
- Q4NX/NPU supports host GEMM and hybrid device execution. The qwen4exp name map is in
  `npu/q4nx_names.cpp`. The forward path uses `is_qwen4` in
  `npu/forward/src/q4nx_semantics.c` and implements the HC, QSA and PLE blocks.
  Section 12 covers `tools/qwen4exp_to_q4nx.py`. Section 13 reports host GEMM
  (`NPU_INFER_HOST_GEMM=1`). Section 17 covers Strix device prefill with the output
  head on the host.

## 12. Porting it to the NPU route (Q4NX) — plan, measured 2026-12-29

**Status 2026-12-29 (after the first cut):**

- `q4nx_semantics.c`: a `qwen4_moe` config is now read — the nested `text_config` is extracted and
  its keys read (`qwen4` flag, `hc_count/hc_lowrank`, `indexer_{budget,compress_ratio,head_dim,
  n_heads,kv_heads}`, `ple_{ngram_size,heads_per_ngram,conv_kernel,embed_dim,layer}`, `mtp_layers`,
  `attn_gate_sigmoid`; `qk_norm` set; `rmsnorm_offset_probe` like qwen3_5). Checked on the real
  snapshot config: hc=4/256, indexer 2048/4/128/4/1, PLE 3/8/4/2048 layer 2, mtp 1, layer_types
  30 linear + 10 full (before this, every text-tower key read 0 and layer_types was empty — a
  qwen4 container would have loaded as a plain decoder with dense attention).
- `q4nx_forward.cpp`: a qwen4 container runs the HC lane **by default** (HC residual + QSA
  indexer + PLE n-gram hash + GDN/MoE/dense attention); `Q4NX_QWEN4_HC=0` is the kill-switch that
  refuses it **by name** at load ("config.json is Qwen4 (qwen4_moe): the HC lane is off
  (Q4NX_QWEN4_HC=0) …"), and `Q4NX_QWEN4_EXPERIMENT=1` (with the lane off) runs the GDN+MoE-only
  experiment lane.  Batched prefill falls back to per-token `step()` for qwen4 (the QSA indexer
  requires a sequential single-sequence cache).  tests/q4nx_qwen4_semantics_test.c: 17 checks.
- `tools/qwen4exp_to_q4nx.py`: cloned from `qwen35_to_q4nx.py`; on the real CIRU IU4 GGUF it plans
  1021 of 1261 tensors with 1021 distinct Q4NX names (the plan in §9: HC mixers, merged
  attn_qkv_gate / ssm_beta_alpha, indexer.*, ple_*, MoE experts/router) and reports the 240
  unpacks (the 40 experts' C1 types 45/46 + their `c1_rows`/`c1_table` companions), selftest
  passes.  **Run over the 20+ GB CIRU IU4 weights on 2026-12-30**: the C1_G16 experts are
  decoded with `tools/qwen4_c1_dequant.py` and requantised to Q4_1 tiles (tools/qwen4_c1_format.md),
  so the packed container carries all 256 experts. Section 13 reports the CIRU host-GEMM
  step and batch tests. Section 15 records a separate converter check that verified
  all 1,022 trunk tensors from the UD-Q4_K_XL split GGUF.

What the forward already has, from reading `npu/forward/src/q4nx_forward.cpp` (7601 lines) and
`npu/forward/src/q4nx_semantics.c`:

- **GDN linear attention exists** (qwen3_5): `lin_kd_/lin_vd_` from `linear_num_*_heads` /
  `linear_*_head_dim` (`q4nx_forward.cpp:1275-1296`), scratch + per-layer recurrence state
  (`:1549-1577`), `load_gdn_layer` (`:2714-`), fused q|k|v + z projections (`dims.lin_kd`,
  `dims.lin_vd`). The qwen4exp GDN is the same math except the output gate is `sigmoid(z)`
  (qwen4exp) vs `silu(z)` (qwen3_5); Qwen4's shapes fit: key_dim 2048, value_dim 4096.
- **MoE exists** with 256 experts top-8, `n_expert_`/`top_k_`/`expert_im_` from `num_experts` /
  `num_experts_per_tok` / `moe_intermediate_size` (`:1354-1409`), a router that runs on the host
  (`ffn_gate_inp` -> `mlp.gate`), stacked expert tensors, and a shared expert with a sigmoid gate
  (`:2696`, `:6129`). Both container conventions are already handled (engine-converter `[N][K]`
  tiles vs FLM-style `*_exps_proj`).
- `layer_types` is read by `q4nx_semantics.c` (`Q4NX_LAYER_LINEAR`/`FULL`, `hybrid_layers`), and
  the forward refuses unknown kinds by name — the QSA/`indexer` layer types do not exist there.
- No **HC** (residual is one `[H]` vector), no **QSA** (attention is dense causal with GQA), no
  **MTP** head, no **loop** adapter, no `qwen4exp`/`qwen4_moe` model_type row in
  `q4nx_semantics.c` (so `is_qwen35` = 0, `qk_norm` = 0, `attn_output_gate` = 0). None of the
  qwen4 config keys is read anywhere in `npu/` or the packers: `hc_count`, `hc_lowrank`,
  `indexer_budget`, `indexer_compress_ratio`, `ngram_size`, `ple_layer_ids`, `ple_conv_kernel_size`
  are absent from `npu/forward/src/q4nx_semantics.c` and `npu/forward/src/q4nx_forward.cpp`.
- **PLE is only half-there.** `model.per_layer_token_embd.weight` is read
  (`q4nx_forward.cpp:3740-3810`) but that is Gemma4's PLE: one row per token, per-layer
  projections. Qwen4's PLE is a *different* thing (hash n-grams into a 95 GiB table, on one
  layer), so the table reader is reusable and the injection math is new.

**The gap is therefore four blocks, not a whole engine.** Order of work, each step falsifiable
against the reference (`third_party/llama.cpp` `qwen4exp.cpp` on CPU, or the HF model):

1. **Name map + config** (mechanical, ~1 day). `npu/q4nx_names.cpp` gets the qwen4exp parts
   from §9 (HG `attn_hyper_connection.*`, `mlp_hyper_connection.*`, `block_inject_weight`,
   the merged `attn_qkv_gate` / `ssm_beta_alpha` shapes, `indexer.*`, `ple_*`, `nextn.*`); the
   Python twin `tools/gguf_to_q4nx.py` must stay byte-for-byte with it (`tests/golden/q4nx_names/`).
   `q4nx_semantics.c` gets a `qwen4_moe` / `Qwen4MoeForConditionalGeneration` row: `qk_norm` 1
   (q/k_norm), `attn_output_gate` 1, `mrope` + sections [11,11,10], linear dims from
   `linear_num_key_heads` 16 / `value_heads` 32 / 128, `hc_count` 4, `indexer_*`.
   A small packer `tools/qwen4exp_to_q4nx.py` (clone of `qwen35_to_q4nx.py`, which already
   handles GQA + the `[q|gate]` per-head interleave + v-head reorder) for the shapes the generic
   converter refuses (3-D expert stacks, 45/46 C1 types, 4-D HC tensors).
2. **HC residual** (the biggest new math, ~2-3 days). `res_hc` is `[hc][H][T]`; every layer's
   norms become grouped RMS over one stream with an `[H][hc]` gain, and each sub-layer is wrapped
   in `build_hc_mix`/`build_hc_combine` (matmuls `[hc_dim][hc_lr]` and `[hc_lr][hc_dim]`, both
   small: 8192×256 and 256×8192, bf16 on the host or a q4 tile). Start with host-side float
   math for correctness (HC is O(hc·H) per token, 4×2048 — nothing for the NPU), then move the
   `up/down` matmuls to the existing GEMM path.
3. **QSA** (~2 days). Needs: an indexer key cache (`mem_idx` equivalent: one row per token,
   raw key + pooled key per `compress_ratio` cells, recomputed when a cell completes — this is
   the one piece of new **state**, and the model is append-only so it can be a plain ring per
   sequence), the pooled-key RMSNorm+RoPE, the ReLU-dot score over pools, top-k 512, and a mask
   `[n_kv][T]` fed to the existing attention with GQA(16/2×256). The existing dense attention
   already takes a mask for sliding windows; reuse it with a QSA mask instead of the causal one.
   NOTE (2026-12-29, measured): the dense GQA is **correct on the NPU at M >= 2**, but the default
   prefill M=128 takes the paged/packed head-major layout (`M` tiling over 8 heads, tile_m_head 8)
   which for head_dim 256 only produces 1 row per tile and is unchecked against the sliding-window
   dense reference for M > 1 (dense GQA covers 32-hex at M=128 only; at M>=2 a check fails at M=16).
   So QSA's prefill path must pin the same tiling (or carry the dense layout used at M=16) or the
   mask goes to the wrong rows. Cost: verify against `QSA` at kv=0 and kv=1 first (prompt of 1 and
   2 tokens), which is the only M that is known-correct on the NPU today.
4. **PLE** (~1 day for the PLE layer only). The hash is int64 host arithmetic
   (`ple.layer_multipliers`, `ple.head_vocab_sizes`, `ple.head_offsets`); the table is
   `per_layer_token_embd` — either the full ~95 GiB table in the container (fits the box's
   RAM but not a Q4NX dir nicely: ~95 GiB of Q8_0 rows) or the **CIRUPLE1 sidecar** file the
   tree already has a reader for on the GGUF side (`qwen4exp-ple-sidecar.cpp`); the NPU needs
   the same paged reader in `model_load` — read only the 16 rows a token hashes to. The
   `ple_key/ple_value/norm_* · conv1d` block is a small grouped-RMS + 4-tap conv on 8192 dims.

**Not in this port** (state it): the MTP head (`blk.40.nextn`), the loop adapter, and the
vision tower. None is needed to serve text; MTP and loop are pure speedups, the vision tower
is a separate 27-block ViT (and the route's vision path is `q4nx_head_image.c` with
Qwen3-VL-style deepstack, which Qwen4's `deepstack_visual_indexes: []` does not use).

The text checks cover CIRU IU4 with a CIRUPLE1 sidecar, the HF BF16
snapshot, unsloth UD-Q4_K_XL and the FastFlowLM NPU2 pack. See sections
15–17 for the tested configurations and limitations.

**Risk**: the 35B model in Q4NX is ~20 GB of tiles + (if the full PLE table is in the
container) ~95 GiB of Q8_0 rows; the root filesystem has 223 G free, so the first packed
container should go on another disk. Correctness gate: token-for-token against the hrx
`qwen4exp` path (or the HF model) on a known-answer prompt, per-block: greedy match over 64
tokens, then the `1bit serve --device npu` route on the same prompt.

## 13. Capability matrix — measured 2026-12-30 (CIRU IU4 q4nx_hc8, host GEMM)

The HC8 fixture uses the CIRU IU4 trunk with host GEMM. Qwen4 has HC mixers in place
of the input layer norm used to detect the Qwen3.5 gain convention. The packed Q/K
weights already contain the offset. Probing the unused zero buffer used to add one
again. On a 16-token UD control, using the stored gains improved the mean logit
cosine against HF from 0.9580 to 0.9777. The two final predictions changed from
17 and 19 to 18 and 19, matching HF.

| HC8 measurement | Engine | GGUF float reference |
|---|---|---|
| Top IDs for inputs 1, 2, 3, 4 | 198, 220, 4, 5 | 198, 16, 4, 5 |
| Logit cosine at each position | 0.99234, 0.98357, 0.96078, 0.95816 | Reference |
| Minimum layer cosine for token 0, 40 layers | 0.99456 | Reference |

The second position changed from 965 to 220 on HC8. Its leading logits are
11.7131 for 220, 11.6857 for 965 and 11.6255 for 16. Two independent HC8
runs produced identical logit files. The regression checks this quantized output
and preserves the separate GGUF reference, layer thresholds and gate tolerances.

Run `tools/qwen4_ref_dump.py` with `--tokens 1,2,3,4` on the CIRU GGUF.
Set `ONEBIT_TEST_Q4NX` to the HC8 directory, `ONEBIT_TEST_QWEN4_HC_REF_DIR` to the
reference dump and `ONEBIT_TEST_QWEN4_HC_REF_LOGITS` to its `logits.npy` file.
With these inputs `qwen4_hc_regression` passed all 56 checks. The four-input
test does not establish greedy 64-token equivalence. The device and HF sequences
differ on the fourth generated token.

## 14. Layer-major text prefill

The M=16 result in §13 measured the original serial fallback. The HC lane now groups
GDN QKV, Z and output projections and QSA QKV and output projections across prompt
rows. Each group uses the existing row launcher and its device-specific capacity
limits. HC streams live in chunks of at most 128 rows. PLE histories, GDN recurrence,
and QSA key pooling and selection advance in causal order. MoE routing and expert
evaluation still run per token. Ordinary prefill evaluates the LM head for the final
position only. The all-row API requests logits for every position.

The path accepts one sequence of token IDs. Single tokens, open speculative verification
sessions, an installed activation sink, and runs with `NPU_NO_BATCH`, `NPU_INFER_NANCHECK`, or
`Q4NX_QWEN4_TRACE` use serial stepping. Multi-user and precomputed embedding calls
retain the existing refusal. Set `NPU_BATCH_DBG=1` to see which path ran.

With a Qwen4 HC model directory in `ONEBIT_TEST_Q4NX`, run the host test with
`ctest --test-dir build -R '^qwen4_batch$' --output-on-failure`. It compares
16 hidden rows, final logits, PLE gates, both logits rows of a continuation,
and a subsequent decode against a fresh serial pass. A serial fallback cannot
pass because it produces no batched hidden rows.

For device qualification, compare a fixed token sequence with and without
`NPU_NO_BATCH=1` in separate processes. Check both the output and the launch
profile. The profiler counts one-row launches as decode and multi-row launches
as prefill. Its token counter counts decode steps. The separate Qwen4 prefill
line gives the number of prompt rows. An M=16 batch can use the narrow decode design. Use more than 16
tokens and `NPU_PREFILL_SPLIT=0` to exercise an available wide design.

The host regression executable installs an activation sink when `NPU_INFER_DUMP_DIR` is set.
The Qwen4 forward passes each named array to that sink synchronously.

## 15. Checkpoint compatibility checks (2026-12-30)

- **UD-Q4_K_XL.** Pass the first of the two GGUF shards to
  `python3 tools/qwen4exp_to_q4nx.py pack FIRST OUT --tokenizer TOKENIZER_DIR`,
  then run `python3 tools/qwen4exp_to_q4nx.py verify FIRST OUT`. The converter
  splits the fused projections, streams expert tiles and converts the IQ4_NL
  PLE table to Q8_0 rows. The source has 40 trunk layers and one separate MTP
  block. The 44,162,898,056-byte trunk passed verification on all 1,022
  tensors, including the complete 21,760,487,424-byte PLE payload.
  On the first 16 teacher-forced HF inputs the float host matched 15 top
  choices. Mean logit cosine against HF was 0.97767.
  CI runs `python3 tests/qwen4_split_test.py` on a small synthetic split.
- **HF reference.** The [BF16 snapshot](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920)
  has 1,466 indexed tensors across 33 files. Index mappings and tensor extents
  matched. Sampled UD source rows were compared to HF for the embedding,
  output, first-layer HC down/inject, GDN QKV value and
  gate, beta/alpha, expert 0 gate/up/down and PLE shard 0. Samples used up to
  32 initial rows, or the first row of each value head for QKV and gate after
  reordering. The offline reference below records a separate 64-token HF run.
- **FastFlowLM.** The [NPU2 revision](https://huggingface.co/FastFlowLM/Qwen4-35B-A3B-NPU2/tree/24b073067e9e55ba0d4a67106319ca390c7c089a)
  has 1,084 tensor entries with extents matching the published file size.
  The external PLE header describes 160,003,584 Q8_0 rows of 136 bytes.
  Its constants match CIRU. The header and tensor names use layer 1 while
  the config declares `ple_layer_ids: [2]`. Use
  `python3 tools/qwen4_flm_to_q4nx.py SOURCE_DIR PLE_FILE NEW_DIR` to adapt
  the local text trunk and its Q8_0 sidecar. Allow 44 GB for the new copy plus
  tokenizer files. The adapter uses the layer recorded by the tensors, maps
  HC and indexer names, converts attention Q/K gains to BF16 and transposes
  the PLE convolution. CI runs `python3 tests/qwen4_flm_test.py` on a synthetic
  pair. The adapted 43,932,365,384-byte text pack contained 1,085 tensors.
  An independent readback recovered both published SHA-256 hashes.
  The adapted SHA-256 was
  `a503efe04a4ac09bb07748881d7d65788851899ff563f0eda94d92deaf48ecb2`.

## 16. Offline HF text reference

Use the BF16 snapshot pinned in section 15. The CPU run used torch 2.15.0+cpu,
transformers 5.27.0.dev0 and safetensors 0.8.0 on Linux. The runner maps the
text weights in HF row order. It uses the PLE shard number and local row to
fetch individual rows without joining the 128 shards in RAM. The three hash
buffers stay I64. Logits are saved as float32 for comparison.

```sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python3 tests/qwen4_hf_reference_test.py
python3 tools/qwen4_hf_reference.py "$SNAPSHOT" hf-out --tokens 1,2,3,4 --steps 64
python3 tests/qwen4_hf_reference_test.py --results hf-out
# Optional comparison against existing four-position float32 dumps
python3 tests/qwen4_hf_reference_test.py --results hf-out --compare "$HOST_DUMP" "$NPU_DUMP"
```

The prefix has no implicit BOS. Step zero uses the last prefix prediction.
The run generates exactly 64 IDs, including any special IDs. The fixture
`tests/fixtures/qwen4_hf_reference.json` pins the full sequence and prefix
argmax. It does not establish a 64-token match for a quantized engine.

The CIRU pack used for hardware testing has SHA-256
`67c6b2db456a5935d45f330fe1d3097124e0543951e53237a8dca41f5de44000`.
The older HC8 pack in section 13 is a different artifact.

| Four-token prefix | Top IDs | Cosines against HF |
|---|---|---|
| HF BF16 | 198, 16, 4, 5 | Reference |
| CIRU, Strix hybrid and integer host | 198, 220, 4, 5 | 0.98800, 0.98699, 0.96707, 0.96425 |
| UD-Q4_K_XL, float host | 198, 220, 4, 5 | 0.99217, 0.98037, 0.97949, 0.98285 |
| FastFlowLM, integer host | 198, 16, 4, 5 | 0.99680, 0.99460, 0.98491, 0.97943 |

The integer host matched the first 25 generated HF tokens for FastFlowLM
and the first 23 for UD-Q4_K_XL. CIRU matched the first three. The CIRU
integer host and hybrid device runs agreed on all 64 generated IDs.
None of the three packs reproduced the full BF16 sequence.

On Strix Halo, every logit of the four prefix rows matched the integer host.
Autoregressive generation diverged from HF at generated position four
(3 instead of 2). Later positions use different contexts. Test teacher-forced
logits to compare the models on identical inputs.

## 17. Native prefill and MTP checks

Build `qwen4_device_batch_test` with `ONEBIT_NPU=ON`. Set `ONEBIT_TEST_Q4NX` to
the CIRU directory with the matching `kernels` subdirectory. Leave
`NPU_INFER_HOST_GEMM` unset. With `NPU_PROFILE=1` check the dispatch counts
for the 16-token prompt separately from the continuation. The test checks
that the batch returned all hidden rows, then compares with serial decode
after reset.

The host and Strix tests each matched 248,320 final logits, 32,768 hidden
values, 8,192 pre-head HC values, four PLE gates, 496,640 continuation
logits and the next decode row bit for bit. On the device the 16-row
prompt used 110 multi-row projection launches. Per-token MoE still accounts
for most dispatches. See [MTP replay and loop tests](qwen4-mtp.md).

Four fresh Strix Halo processes ran the same 16-token prompt with four
OpenMP threads and prefill splitting disabled. Native, serial, serial and
native step times were 54.40, 64.82, 67.14 and 55.85 seconds. Serial used
`NPU_NO_BATCH=1`. The native mean was 16.5% lower for this prompt. All four
final logit buffers had the same SHA-256. This measures a hybrid path with
the output head on the host.
