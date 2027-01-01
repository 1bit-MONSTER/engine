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
# `1bit serve`: the engine behind one OpenAI-compatible API

The engine runs inside Lemonade ([lemonade.md](lemonade.md)) as a backend, the way Lemonade runs
`llama-server`. Lemonade normally runs `1bit serve` for GGUF models too. Operators can
[opt into direct launch](#one-hop-from-lemonade---print-backend) for eligible HRX plans.

> **Since 12-13 a GGUF on `hrx`/`cpu` is served in this process** (engine#3847, one binary): the
> model is loaded here and `/v1/chat/completions`, `/v1/completions` and `/completion` are answered by
> the same handlers `1bit llama-serve` registers, so the two entry points cannot answer differently.
> `--llama-child` restores the llama-server child for one release, and the features only the child
> implements select it on their own, printing why:
> a GGUF's own MTP head (opt-in with `ONEBIT_DEFAULT_DRAFT=1`; off by default until the GPU verify batch is batch-invariant), `--systemone`,
> MoE streaming (`--moe-slots`/`--moe-prefetch`/`--moe-predict`).
> PLE (`--ple`/`--ple-sidecar`) runs in the embedded
> server: its extra GGUF shards and the CIRUPLE1 sidecar directory reach the server on the same argv
> the child gets. **Measured: below the 95 % bar** (engine#3852, engine#3853, engine#3847): a Q4 PLE split
> (PLE table in a separate GGUF, `--ple`) scores **90.662 %** same top-1 against the F32 PLE table, and a
> CIRU IU4 model (C1 tensor types, CIRUPLE1 `--ple-sidecar`) **88 %** against the full-precision reference;
> `1bit serve` prints the number on load. LoRA adapters (`--lora`/`--lora-scaled`) also run in the embedded server: serve validates
> each adapter GGUF against the base model before launch (`check_lora_adapters`) and passes the same
> `--lora`/`--lora-scaled` argv the child gets. On a build without the embedded server (`ONEBIT_LLAMA_EMBED`,
> Linux), the older in-process route has no adapter support and keeps sending `--lora`/`--lora-scaled` to the
> child. The single-model RAG roles (`--embedding`/`--reranking`) run in the embedded server too: the role
> flag reaches the server on the same argv the child gets; RAG beside a chat model (`--embed`/`--rerank`)
> runs up to three servers in one process on `ONEBIT_LLAMA_EMBED` builds (the fork reference-counts the
> backend and stream-session manager, llama.cpp #757): the chat server, the embedding server and the
> reranking server each get the same argv the child gets and stop/join independently. The RAG
> server follows the chat device, so `--device cpu` keeps all three on the CPU in this process.
> `--parallel N` above 1 also runs in the embedded server: the fork's llama-server allocates the N slots
> in this one process (`-np N`); the older in-process route on a build without `ONEBIT_LLAMA_EMBED`
> carries one slot and keeps sending `--parallel` to the child. A vision/audio projector (`--mmproj`)
> runs in the embedded server too: the projected model gets the same `--mmproj FILE -b 4096 -ub 4096`
> argv the child gets; the non-embed in-process route carries no projector and keeps the child fallback.
> An explicit MTP drafter (`--mtp HEAD.gguf`) runs in the embedded server on `ONEBIT_LLAMA_EMBED` builds
> with the same `--spec-type draft-mtp -md HEAD.gguf -ngld 99` argv the child gets; a GGUF carrying its own
> MTP head with `ONEBIT_DEFAULT_DRAFT=1` keeps the child fallback above, and the non-embed in-process route carries no drafter and keeps
> sending `--mtp` to the child. A DFlash drafter (`--dflash DRAFT.gguf`) runs in the embedded server on
> `ONEBIT_LLAMA_EMBED` builds with the same `--spec-type draft-dflash -md DRAFT.gguf -ngld 99` argv the
> child gets; the non-embed in-process route carries no drafter and keeps sending `--dflash` to the child.
> The measured basis: on
> Qwen3-0.6B both routes answer the **same 135 characters of reasoning and the same content, field for
> field**, with the child's only edge being its prompt-prefix cache (warm 0.094 s vs 0.107 s).
> Child-only still, therefore `--llama-child`: `GET /slots`, `GET /props`, the backend half of
> `GET /metrics`, and `/tokenize`-family routes where they are proxy-only.
>
> **Since 12-20 (engine#3848 PR 0) the Linux default in-process route embeds the fork's own
> `llama-server` in `1bit`** (`llama_server_run_with_handle`, reached over loopback from serve, so
> the answering code is the child's code and a `--llama-child` request reaches the child process).
> Several embedded instances can run per process (chat plus `--embed` and `--rerank`); the fork
> reference-counts the process-global backend and stream-session manager so stopping one server keeps
> the others serving.
> If the embedded instance dies, **serve exits non-zero** and Lemonade or systemd restarts it (the
> child route's mid-run restart does not apply in-process); `--llama-child` still selects the child
> process for one release. The embedded server uses the fork's vendored cpp-httplib 0.69 while 1bit's
> own HTTP layer uses 0.47; nothing crosses the boundary (loopback HTTP only), and moving 1bit to 0.69
> is a follow-up.
On HRX the whole graph runs on the GPU or the model does not load: 43 of 43 configurations in the
2026-10-20 census had 0 nodes off HRX. `1bit serve` exposes nothing but an OpenAI-compatible API,
so it also works on its own with any OpenAI client.

> **GPU direction (2026-11-21).** The GPU route is moving to Loom: AMD's Loom model programs on
> HRX, served by `loom-serve` behind `1bit serve`, one model at a time once it passes an A/B and
> accuracy gate ([#3158](https://github.com/1bit-MONSTER/engine/issues/3158),
> [hrx.md](hrx.md#direction-loom-on-the-gpu)). That integration is in progress and no model has
> moved yet, so every GPU row on this page is still the llama.cpp route, which stays as the
> fallback for models without a Loom program.

```sh
1bit serve -m <model> [--port 8000] [--host 127.0.0.1]
           [--device auto|npu|hrx|vulkan|cuda|hybrid|cpu] [--route-order loom,hip,vulkan,cuda,cpu] [--ctx-size N] [--alias NAME]
           [--llama-server PATH] [--hrx-libhsa PATH]
           [--prefill-provider PATH]      --device hybrid: NPU prefill, HRX decode (docs/hybrid.md)
           [--hrx-cwsr-placement=auto|on|off]
           [--mtp HEAD.gguf | --dflash DRAFT.gguf | --no-mtp] [--mtp-max N] [--mtp-p-min P] [--mmproj MMPROJ.gguf]
           [--laya | --laya-model DIR] [--route-policy FILE]
           [--laya-models FILE --laya]                       # no -m: model auto per request (docs/laya-models.md)
           [--pm [--pm-experts FILE] [--lemonade-url URL]]
           [--pm-plan-roster FILE] [--pm-plan-log DIR] [--pm-plan-workdir DIR] [--pm-plan-allow a,b,c]
                                                              # with --pm: the plan executor (docs/pm.md)
           [--moe-slots N|auto] [--moe-subst R] [--moe-prefetch N] [--moe-predict off|router|block]
                                                              # refused in this build, below
           [--parallel N]
           [--embed MODEL.gguf] [--rerank MODEL.gguf]
           [--npu-opt KEY=VALUE ...]
           [--no-mem-check | --mem-check]
           [--watchdog SECS] [--watchdog-prompt-tps N]
           [--strict-device | --no-strict-device] [--placement-report]
           [--print-backend | --print-backend-env]
```

> **`--device ds4` was removed** (owner decision 2026-11-01, DwarfStar out of the tree 2026-11-02). It ran
> DwarfStar, whose ds4-server was antirez's CUDA kernels through a HIP shim plus hipBLAS, not our HIP kernels.
> `--device ds4`, `--ds4` and `--ssd-streaming` now fail with a message that says so; DeepSeek V4.x, GLM 5.x
> and Qwen3.8-Flash-Next run on `--device hrx`.
>
> **`--device cuda` and `--device metal` are route slots, not removals** (engine#3883). Each runs a GGUF through
> this binary's own in-process llama-serve with the ggml module beside `1bit`: `libggml-cuda.so` from a Linux build
> with `-DONEBIT_LLAMA_CUDA_DL=ON` (P4), `libggml-metal.so` from a macOS build with `-DONEBIT_LLAMA_METAL_DL=ON` (P5;
> ggml's backend modules keep the `.so` name on macOS). Without the module, or with a module that registered no
> device, the flag fails with the missing fact rather than a usage line. No shipped binary carries either module
> yet. A route is ranked for default traffic (`--device auto`) only where its measured row clears the >= 95 %
> same-top-1 bar ([loom-route.md](loom-route.md)): Metal is, for Apple M-series GPUs (95.44 % on Qwen3-8B Q4_K_M,
> Apple M4), and CUDA is, for NVIDIA GPUs (95.96 % on the same file, RTX PRO 6000 Blackwell). `--device apple` and `--device mps` are refused with the spelling. On Apple silicon without a Metal
> build, Lemonade's MLX backend is the path that exists ([lemonade.md](lemonade.md)).
>
> **1BP was retired 29 Nov 2026; models are GGUF or Loom packages.** A `.1bp` file is refused by name, so
> llama.cpp never sees its magic. `1BPKCRYP` is not that format: it is the magic of a sealed NPU kernel set
> ([npu.md](npu.md)), and the engine's sealing and release checks still use it.
>
> **A halogen model file (`.hgn` on a GPU, `.hnpw` on an NPU) is refused by name too** (engine#3856).
> peonist-ai publishes those weights under Apache-2.0, but the runtime that reads them is closed and the
> *payload* codecs (`docs/QUANT.md`: "The per-tensor quantization map is not published") have no
> description, so no route here can open one. The container itself is readable — an `HGN1` version 2 file
> keeps a 160-byte entry per tensor (name, dtype code, dims, offset, bytes) at the front, which is what
> `tools/hgn_inventory.py` prints (`--range` reads the table over HTTP without the 66 GB payload), and its
> `--types` mode fits each dtype code's payload model from its sizes: the trunk's 4-bit code spends 0.5 B per
> element with no inline scale, because every one of its 313 tensors carries `.suh` (one f16 per column,
> exactly +-1) and `.svh` (one f16 per row) as siblings; one code prints two ratios instead of one because its
> bit width varies with the column group. Sizes cannot show a block size, so the tool names the fraction and
> says so. That inventory is what a decoder would have to be
> written against. `tools/hgn_to_gguf.py` converts the whole container. The three codes whose ggml twin stores
> the same bytes (bf16 to `GGML_TYPE_BF16`, f16 to `GGML_TYPE_F16`, i64 to `GGML_TYPE_I64`) are copied without
> touching a payload. A container halogen wrote from a GGUF (`flash_serve --repack`, since 0.17.4 has no
> `convert` verb) is a case with no dtype code of its own: it keeps a Q8_0 tensor's blocks but lays each row
> out as the row's codes then its f16 scales, so the tool re-interleaves them and reproduces that tensor's
> GGUF payload byte for byte (measured on 1,740,800 B of a real Q8_0 tensor). Every code that has to be
> turned into values -- q4c, q8g64, q6g64, i4r and ht -- is
> un-rotated out of its basis and written as `GGML_TYPE_Q8_0`, because 8-bit blocks sit far below a 4-bit
> source's own error and are half the size of bf16, so the block quantisation adds no error the source did not
> already have. Payloads are fetched by range request and written as they are decoded -- a band of whole rows,
> which is a payload of its own for every code whose scales sit inside the row, sixteen bands to a range read
> for the rotated codes because a read costs one round trip whatever its length (a 327 KB band of a 5120-wide
> tensor and sixteen of them differ by 0.75 s against 0.9 s, and a dense 17408x5120 matrix is 136 bands), and
> two slices a band for q4c, whose codebook is one 64-byte prefix at byte 0 and whose scales follow the whole
> code plane -- so a 66.7 GB container converts with no copy of itself on disk and a few
> hundred MB resident. `--resume` finishes a file a killed run left behind: the head is written before the
> first payload, so it still says where every tensor goes, and a 136 GB conversion killed at 133 GB (this
> host's oomd kills a scope when swap runs out) continues instead of re-reading 66 GB. The head also records the
> source container's byte length and a digest of everything it says about itself, so resuming refuses a file
> written from a different container even when that container carries the same tag. `--plan` answers "will this fit" from the header alone: 1510 tensors in, 1197 out,
> 66,682,288,312 bytes in, 136,466,099,896 out. Every decoder reproduces the format's own golden vectors:
> whole-tensor sha256s for q4c, q8g64 and q6g64 (`--decode-check`) and their f32 words (`--self-test`), the
> published slab hash and sum for i4r (`--i4r-check`), and for ht the payload, both rotation vectors, the stored
> matrix's sha256 and `W[0, 0:32]` bit for bit (`--ht-golden`). Converting i4r and ht is a streaming job -- 127
> GiB out -- not a refusal. `--convert` still exits 3 rather than write a GGUF that looks whole when a code is
> neither copied nor decoded, and `--plan` names each such code with the reason it cannot be read.
>
> **Measured: below the 95 % bar** (engine#4170). `peonist-ai/halogen-qwen4-35b-a3b-ht4` (`qwen4-35b-a3b-ht4.hgn`,
> sha256 `77fe2562…`), converted by this tool at #4668 with `--for-llamacpp` and loaded with its PLE table as a
> `--ple` sidecar, scores **88.0 % same top-1** (88.015 ± 0.509, chunk-clustered SE 0.612), mean KLD 0.086 and PPL
> 7.94 against 7.86 on 16 × 512 wikitext-2 on the CPU, against unsloth's `Qwen4-35B-A3B-GGUF` UD-Q4_K_M. That is
> below the bar this engine holds a format to, and the catalogue row `Qwen4-35B-A3B-Halogen` says so. The writer is
> exact (881 of 881 tensors against the container's own decode), so the shortfall is the ~4.1-bpw pack's own
> quantization: the 6-bpw file scored 89.85 % against the same reference (engine#3852).
>
> **Said at load** (owner 12-24: accepted with warning, engine#3847). A file this tool writes for llama.cpp carries
> the container's tag as `halogen.source.tag`, and `1bit serve` prints one warning line when it loads such a file,
> naming the measured range: 88.0 % here, and 89.9 % for `Qwen3.8-Flash-Next-Halogen` (89.926 ± 0.471 against
> unsloth's UD-IQ4_XS). A file converted before the tag was written carries no tag and prints nothing.
>
> **Head order.** llama.cpp's converter lays the 48 linear-attention value heads out as `16v + k` where the
> container uses `3k + v`, so a file written in the container's own order is permuted relative to one built by
> that converter; `linear_attn_head_order()` in `tools/hgn_to_gguf.py` returns the map and its inverse, and
> `--for-llamacpp` applies it on the way out (`head_fix_values`): the 48 value heads of `attn_qkv` -- which sit
> at block 32 of 80, behind 16 q and 16 k blocks that do not move -- plus the whole of `attn_gate`, `ssm_out`,
> `ssm_alpha`, `ssm_beta`, and the 48-long `ssm_dt`/`ssm_a`. `ssm_a` is also stored as `-exp(A_log)`, which is
> what llama.cpp holds there. Without `--for-llamacpp` nothing is reordered: there the container's own order is
> the reference.
>
> The map is measured, not assumed: `--head-order-check=GGUF_URL [--layer=N|all]` reads the
> reference tensor out of the GGUF by range request, cuts both sides into 128-wide blocks and correlates every
> block against every block per axis, and on the real container all 36 `linear_attn` layers hold it
> (`qkv@32 z@0 out_proj@0 a@0 b@0`, 48/48, best corr 0.9954-0.9966). Measured against unsloth's BF16 GGUF block by block: `out_proj` columns and `in_proj_z` rows match
> under the permutation at corr 0.993-0.997 -- the 4-bit source's own error -- and at about 0.00 without it,
> `in_proj_qkv` is the same for its last 48 of 80 blocks (q and k are 16 heads each and are untouched, v is the
> 48 that move), and the 48-long side tensors agree too (`in_proj_a`/`in_proj_b` at 0.996 under the inverse,
> `dt_bias` exactly).
>
> Two f32 tensors then settle it without a correlation at all, because there is nothing to quantise: against
> unsloth's Q8_0 release `dt_bias` is **bit-identical** under the inverse map and off by 7.66 without it, and
> `conv1d` is bit-identical too -- and needs no transpose, because the reference presents it as `(10240, 4)`
> row-major, which is what the container's `[10240, 1, 4]` rows already carry. The q4c- and ht-coded linears
> agree to within an 8-bit re-quantisation of both sides: `attn_qkv` 0.059, `attn_gate` 0.041, `ssm_out` 0.018,
> `in_proj_a` 0.014, `in_proj_b` 0.008 -- against 0.21-0.88 un-reordered.
>
> Reproduce that with `--head-order-check=GGUF_URL[,URL...] [--layer=N|all]`: it reads the container's
> head-carrying projections and the shape-matched tensors out of the reference GGUF by range request, then prints,
> per tensor and per axis, how many blocks match themselves and where the 48-head map sits — 128-wide blocks for
> the big linears, one row per head for `in_proj_a`/`in_proj_b`. One layer, say `--layer=0`, gives the detail:
> `in_proj_z` rows and `out_proj` columns at block 0 of 48 (48/48, corr 0.996), `in_proj_qkv` at block 32 of 80
> (48/48), and both per-head vectors at block 0 of 48 (48/48), with q and k never moving. An axis that 48 does not
> divide is skipped as carrying no heads.
>
> `--layer=all` is the check that matters for a whole file: the map is written once and applied to every layer,
> so one layer proving the order does not prove the other thirty-five, and a per-layer order would pass a
> one-layer check and shuffle the rest. The sweep prints one line per layer and a tally, and — like the
> single-layer form — **exits non-zero unless every head axis of every layer shows the container's exact
> permutation**, so a container that does not permute, or permutes differently in some layer, fails it. Name
> every shard (`--head-order-check=URL1,URL2,...`): a split set keeps consecutive layers in whichever shard it
> reached, and the pairing is left to the values, so a wrong pairing shows up as a low correlation rather than as
> a name.
> **Writing a llama.cpp GGUF.** `--for-llamacpp --ref=URL --ple=URL` writes the container under the names
> llama.cpp's own converter would give it, lends the 54 metadata keys from a reference GGUF of the same model
> (the container carries no configuration at all, only names, dtypes, dims and offsets), and appends the PLE
> table as one 160x320001536 tensor. 37 layer suffixes and 5 root tensors are renamed
> (`linear_attn.in_proj_qkv` to `attn_qkv`, `A_log` to `ssm_a`, `experts.down_proj` to `ffn_down_exps`), the
> dense branch too (`input_layernorm` to `attn_norm`, `mlp.up_proj` to `ffn_up`, `norm` to `output_norm`: the
> 27B is dense, and without those names the map refused 321 of its 851 tensors), the
> `.suh`/`.svh`/`.su` rotation vectors are dropped (a GGUF holds values, not the basis they were rotated into),
> the three `ple_embedding` index arrays become metadata, the draft head is left out (it ships as its own file),
> and the two fused payloads
> llama.cpp wants split — `mlp.experts.gate_up_proj` into `ffn_gate_exps`+`ffn_up_exps`, the indexer's `index_qk_proj`
> into `indexer.q_proj`+`indexer.k_proj` — are cut on the 128-row grid the codecs tile, so each half reads only
> its own codes and scales. A unit axis is padding and is dropped (a container's `4x1x10240` convolutions are
> ggml's `4x10240`). Measured on the real 66.7 GB container: 2015 rows become **1223 named tensors, 0 refused,
> 124.5 GiB**, and with the 51.2 GB PLE table at Q8_0 the file is **175.2 GiB** — 1224 tensors, exactly the
> count of unsloth's own Q8_0 release. `--shape-check=REF` then compares the written table against the
> reference's, key by key and name by name: against unsloth's 1224-tensor inventory it reports **no missing,
> no extra, no shape that differs** (`shape matches the reference`). It takes either a single GGUF or that
> inventory as a JSON list of `[name, dims, type]`, because a split set's first shard declares `n_tensors = 0`
> and its metadata-only table would agree with anything. The declared types are this tool's choice — Q8_0 for
> every 2-D tensor, F32 for 1-D and for `ssm_conv1d` (f32 in the reference, so the tensor that gets
> reordered matches it bit for bit) — not the reference's BF16/F32 mix; the names, the shapes and the
> value-head order are the loader's.
>
> The refusal message names
> the same model in the forms this engine does read: GGUF on `--device hrx` or `cpu`, or a Q4NX model directory
> (`model.q4nx` plus `npu/`) on `--device npu` ([npu.md](npu.md)).
>
> **An EXL3 model is a directory of safetensors, and its format is published** (engine#4166). ExLlamaV3
> (`turboderp-org/exllamav3`, MIT) stores each quantised linear as a 16-bit trellis plus f16 side scales and an
> optional one-int32 codebook marker, and the bitrate is not written down at all: `K = trellis.shape[-1] / 16`
> bits per weight, integer 1..8 or the half steps 1.5/2.5/3.5 that only the `mul1` codebook carries. So the
> whole inventory is readable from the safetensors tables, which is what `tools/exl3_inventory.py` prints —
> header only, by HTTP range request, no payload downloaded — and the model's own
> `model.safetensors.index.json` is enough to name every shard, so one URL reads a split model (16.5 s for the
> nine shards below; the index's `total_size` is reported and compared with the shards' own sizes rather than
> trusted, because on this model it is 25,507,605 B larger than they sum to). On `doth4580/Qwen3.8-Flash-Next-EXL3-4.05bpw` that is
> **9 shards, 75,587 quantised linears, 126,947,164,160 weights at 4.057 bpw, every one `mul1`** — a number the
> repository's own name agrees with, derived here from the header alone (its README's "4.05 bpw average,
> 4-bit experts, 6-bit head" is the same arithmetic: a weights-weighted mix of K=4 and K=6). The bitrate counts
> **trellis bytes over weights**, which is the format's own K; the f16 side scales are a separate cost and the
> tool prints both (486,182,912 B here, **4.087 bpw of file** in all) rather than folding them into a number a
> reader would compare against K. The per-linear check is the format's
> own arithmetic: a half-integer bitrate on a codebook that has no half steps, two markers at once, a trellis
> that is not whole 16x16 tiles, or a marker that is not one int32 are each refused with the reason. Its PLE
> table is a separate `ngram_embedding.safetensors` with its own ring codec (`1 + dim*K/16` int16 words a row,
> 160-wide rows): the tool derives the ring from the word count, and on that model prints
> **320,001,536 rows x 160 at K=6, 61 words a row, 39,040,187,392 B** — arithmetic from the header, and the same
> 320,001,536-row table the `.hgn` container carries at 8 bits. No converter is wired into `1bit serve` yet — a `.hgn` refusal
> above and a GGUF are still the routes — and this note is what a converter would be written against. The one
> piece this engine already implements is the `mul1` codebook, which it decodes for halogen's `ht`:
> `--codebook-check` reproduces it over all 65,536 trellis states, bit for bit, from the two independent
> transcriptions.
>
> **A Strata pack (`.strata`, or one part of a split pack, `<pack>.strata.part-aa`) is refused by name, and a
> pack under any other name by its `STRATA\0\1` magic** (engine#3854). strata-engine's packs are MIT, but a pack
> keeps its expert weights in Strata's S_K codecs and its geometry is compiled into Strata's own engine rather
> than described in the file, so no route here reads the container. The message names the way out: the same base
> model as GGUF on `--device hrx` or `cpu` (Qwen4-35B-A3B, Inkling-2-Mini, Hy4-Flash and Ling-3.2-Air each have
> one). Qwen4-35B-A3B's `-PLE-*.gguf` beside the pack is only its PLE table -- attach it with `--ple` beside the
> GGUF, it is not a model. Only Qwen4-35B-A3B-Strata ships one; the other three publishers ship no `.gguf` at all.
> Only the first part of a split pack carries the header; that is what the magic check reads.
>
> **A libosmos pack (a folder holding `osmos.json`, or its `osmos.json` path) loads natively** (engine#3855).
> serve reads the manifest, resolves `model`/`shards` (split shards by name), maps the external Engram/`table`
> to `--ple`, and hands the GGUF to the ordinary `--device hrx`/`cpu` route. A `delta`/`patch` pack is assembled
> once into the model cache under the pack content hash (bit-exact tensor bytes, metadata merge and layout rules
> from libosmos' public MIT tools) and reused on the next start. A GGUF drafter maps to `--mtp`/`--dflash`;
> libosmos-only sidecars (`picks`, `lsa`, an `npu` kernel set, a DSpark/dfly drafter) are validated and named
> rather than silently ignored. An abliteration `overlay` is applied only with the explicit opt-in
> `ONEBIT_OSMOS_OVERLAY=1` (otherwise serve names it and serves the base weights). `--device npu` refuses the
> pack by name because its model is a GGUF and runs on the llama.cpp devices.
> **Measured: below the 95 % bar** (engine#3855, engine#3847): a libosmos pack scores **91.667 %** same top-1
> against F32; `1bit serve` prints the warning on load.
>
> **A vendor-compiled image pack is refused by structure** (engine#3864). AMD publishes 26 Hugging Face repos
> ending in `-amdnpu` (`amd/sd-turbo-amdnpu`, `stabilityai/sdxl-base-amdnpu`, `amd/FLUX.2-klein-4B-amdnpu`, five
> `realesrgan-*`/`sesr-m7-*` upscalers, and so on). They are diffusers trees whose components are not graphs this
> engine can read: `unet/` and `vae_decoder/` hold a stub `replaced.onnx` plus the weights inside `dd/` programs
> (`dd_metastate_*.fconst` with `.ctrlpkt`/`.state`/`.super` beside them) that only AMD's own runtime executes,
> while `text_encoder/` is an ordinary ONNX graph with its safetensors. `-medusa` packs are the same story in one
> file (`.xar` with a `.meta`). Both are refused by name before any route decides, and the message names the
> components it found and the way out: the upstream diffusers model the pack was converted from, on
> `--device hrx` or `cpu`. Structure is the whole test and no file is read, so a clone whose LFS payloads were
> never fetched is refused identically. A `*.rai` (Vitis AI's Whisper encoder cache) is **not** refused when a
> GGUF sits beside it -- that GGUF is the route and the `.rai` is ignored. When it sits beside the ONNX
> encoder/decoder pair AMD's Whisper repos ship, the message names that pair: it is what runs
> (`npu/audio_pack.h` finds the graphs, `tools/whisper_transcribe.cpp` transcribes with them), because the `.rai`
> itself needs AMD's Windows-only runtime. It is refused only when nothing else in the directory could serve the
> model (engine#3864).
>
> **A DSpark draft head (`general.architecture = deepseek4-dspark`) is refused as a drafter** (engine#3850).
> `antirez/deepseek-v4-gguf` ships `DeepSeek-V4-Flash-DSpark-support-0731.gguf` beside its DeepSeek-V4-Flash
> trunks: 81 tensors, all `mtp.0|1|2.*`, `dspark.block_size 5`, `dspark.markov_rank 256`,
> `dspark.stage_count 3`, `dspark.target_layer_ids 40-42`. It drafts for its trunk and cannot generate on its own,
> and no flag here takes this kind of drafter yet -- `--mtp` is the trunk's own MTP head, `--dflash` a DFlash
> draft model. Serve the trunk (`deepseek4`, GGUF): it runs without drafting. The header is the only thing that
> says this, so a file name or a GGUF magic alone is not enough.

One model per process:

| Endpoint | |
|---|---|
| `GET /health`, `GET /v1/health` | 503 while the model loads, then 200 while every backend is up and answers its own health route; 503 again if one has exited, does not answer within 1.5 s, or the watchdog found it hung ([below](#when-a-backend-hangs)) |
| `GET /v1/models` | the one model (`--alias`, else the file or directory name) |
| `POST /v1/chat/completions` | streamed (SSE) or not; a thinking model's `<think>` block comes back as `reasoning_content` (`"reasoning_format": "none"` keeps it in `content`) |
| `POST /v1/completions` | |
| `POST /v1/embeddings` | with `--embed` (RAG) |
| `POST /v1/rerank` | with `--rerank` (RAG) |
| `POST /v1/embeddings` or `/v1/rerank` | with `--embedding` or `--reranking`: the model itself is an embedding or reranking model |
| `POST /v1/responses` | OpenAI Responses API, streamed or not (llama-server devices) |
| `POST /tokenize`, `/detokenize`, `/apply-template` | llama-server devices |
| `GET /slots`, `POST /slots/<id>?action=…`, `GET /props` | llama-server devices; slot save and restore answer 501 (llama-server runs without `--slot-save-path`). On the Loom route, `/slots` answers 501 and `/props` answers from the card loom-serve was started with: `loom.{card,preset,model,execution,draft_depth}` and `speculative.n_max` (the preset's `draft_depth`, 0 when it does not draft), engine#3743 |
| `GET /metrics` | Prometheus text: the engine's own series (GTT, Tctl, CPU fallbacks, program-cache flushes, starts, watchdog kills) on every child-process device, then the backend's own ([below](#metrics)) |

"llama-server devices" means `hrx` and `cpu`. These routes go to the llama-server behind the model
when that child is running (`--llama-child`, or a feature from the list above); with the in-process
default the completion routes are answered here and `/slots`, `/props`, `/tokenize` and
`/v1/responses` answer **501 naming `--llama-child`** rather than forwarding to a child that is not
running. This is how Lemonade's llamacpp backend reaches them (the `onebit` recipe inherits it). On
`npu` they answer 501.

The chat route refuses a control token typed into a message, on a non-Loom backend (engine#3997). A control
token is any string the model's tokenizer turns into one, `<|im_end|>` for ChatML: one inside the text of a
message is refused with 400 naming the message's role. Every string key and string value in the message is
checked, at any depth — `content` and its parts, `reasoning_content`, `name`, a tool call's `name` and its whole
`arguments` tree — except the value of a known `role` and the payload keys below, which are decided by the key
whatever the part's `type` says, while a part's own `text` is still checked. The prompt is tokenized with the
template's markers, so a marker typed as text would otherwise close its own turn and forge another.

Which keys those are, and what skipping one means: `payload_key` in `app/serve_hybrid.h` names the eight —
`image_url`, `video_url`, `audio_url`, `input_image`, `input_audio`, `file`, `input_file`, `file_data` — and
the walk skips the key together with everything under it, so nothing below them is ever tokenized, whether the
value is a string or a nested object — for `file` and `input_file` that is the whole subtree. That is safe only
because such a value does not reach the prompt as text — the templates this engine tokenizes with paste the
buffer, or a placeholder for it, instead of printing it — so a custom template that printed `image_url.url`
would put the payload back, marker and all (engine#3997).

The Loom route renders and tokenizes the chat in loom-serve, so it has no prompt of ours to inspect and is not
covered.

`1bit serve` has no authentication (SECURITY.md), so it refuses two kinds of request a web
page could make with 403: on a loopback `--host`, any whose `Host` header is not a loopback
name (`localhost`, `127.x.x.x`, `[::1]`), and on any host, a POST whose `Origin` is neither a
loopback origin nor the server's own. API clients send no `Origin`. A reverse proxy in front
of a loopback serve must pass the upstream host (nginx's default `proxy_set_header Host
$proxy_host`), not the public one.

## Will it fit?

Before any llama-server starts (`hrx`, `cpu`, and the `--embed` / `--rerank` servers), serve
estimates what the model will hold and refuses a load the box has no room for, in one line and
in milliseconds, so Lemonade shows the reason instead of an allocation failure or an OOM minutes
into the load. ggml-hrx reports free memory equal to total, so llama.cpp's own `--fit` cannot do
this on HRX0.

```
$ 1bit serve -m Qwen3.8-27B-UD-Q4_K_XL.gguf --device hrx --mem-check     # strixhalo, 2026-10-12
Qwen3.8-27B-UD-Q4_K_XL: fits: need 33.00 GiB (Qwen3.8-27B-UD-Q4_K_XL.gguf: weights 16.35 + KV/state 16.15 + compute 0.50) at the model's own ctx 262144 (no --ctx-size), free 57.71 GiB (GTT 73.3 of 120.0 GiB free, MemAvailable 57.7 GiB)
```

A load that does not fit prints the same line as `1bit serve: <model> does not fit: need …;
free memory, lower --ctx-size, or pass --no-mem-check` and exits 3 before any backend starts.
Lemonade's loader logs that line with the exit code and fails the load ("1bit serve failed to
start").

The estimate (`app/mem_admit.h`) reads only the GGUF header, the way `tools/mem-budget`'s
`mem_budget.py model` does:

- **weights:** the GGUF's size, every shard;
- **KV:** per attention layer, KV heads x (key + value length) x context x the cache type's
  bytes (`-ctk` / `-ctv`, f16 by default). MLA models (`kv_lora_rank`) cache the latent and the
  rope dimensions once. Qwen3.5 / 3.8 / Next attend in one layer of `full_attention_interval`.
  Per-layer `head_count_kv` arrays count only the layers with heads. Sliding-window layers count
  the window per sequence plus a ubatch, with llama.cpp's per-architecture pattern for which
  layers are windowed (gpt-oss and Gemma 2: every other layer; Gemma 3: 5 of 6). A
  `sliding_window_pattern` array in the GGUF (integers or bools) wins over that list; flint
  always carries one (35 windowed and 14 full layers of 49).
- **state:** the gated delta-net recurrent state, per sequence;
- **compute:** 512 MiB per `llama_context`, plus the non-flash-attention score buffer when the graph has no FA
  node (`-fa off` or an architecture such as Inkling-2); on HRX above 262,144 tokens the flash-attention matcher
  declines (`is_supported_key_value_token_count <= 262144`) even for `-fa auto`, so a context above that ceiling
  also pays 1.11 x heads x ubatch x ctx x 4 B of host scores. An own-MTP head (`--spec-type draft-mtp` with no
  `-md`) is a second context and pays a second 512 MiB + host-score buffer;
- **extras:** a draft or MTP head (`-md`, with its KV and its own context's compute/host scores), `--mmproj`.

The context is `--ctx-size` (or a recipe's `-c`). Without one, llama-server takes the model's own,
and serve judges that — on HRX0 because HRX reports its whole pool free so `--fit` shrinks nothing,
and on the CPU too: measured 12-13 against the installed child (build 11291, 21d201d75),
`llama-server -m Qwen3-0.6B-Q4_K_M.gguf -ngl 0 --jinja` with no `-c` loads `n_slots = 4,
n_ctx_slot = 40960`. `--fit`'s 4096 is `--fit-ctx`, "minimum ctx size that can be set by --fit" —
the floor it can shrink *to* when a real device is short of memory, not the value an unset context
takes. The estimate prices the model's own context on every route (engine#4423), and it follows the
slot count where the pools are not shared: llama-server shares one KV pool when `-kvu` is given or
`-np` is not, and an explicit `-np N` with no `-kvu` gives each of the N slots its own context.

**A default context for the machine (engine#2986).** On HRX with no `--ctx-size`, serve keeps the
model's own context when its plan fits *with room* - the need plus the 1 GiB reserve plus 4 GiB for
the graph-program cache. When it does not (LFM3-1.7B's 262,144 tokens on a 16 GB machine), serve
passes the largest context, in 256-token steps, that does; if none does, the 4096 floor, and the
usual refusal speaks if even that does not fit. It says so in one line, and an explicit
`--ctx-size` is never changed (it is judged, and refused, as given). The Vulkan and CUDA arms
launch `1bit llama-serve` with the same `admit::default_ctx` rule (engine#4980 follow-up): no
`--ctx-size` means the model's own context or the same cap, priced against the registered card's own
free memory (`ggml_backend_dev_memory`) where the host has no amdgpu GTT (e.g. NVIDIA CUDA or Intel
Arc). If the device reports no memory figure, the conservative 4096 default is used and the model's
own context is logged; an explicit `--ctx-size` still wins:

```
1bit serve: memory: no --ctx-size: the model's own ctx 262144 needs 5.88 GiB, more than this machine has
  room for; serving ctx 58112 (2.50 GiB) - pass --ctx-size to choose
```

That is LFM3-1.7B-Q4_K_M on GTT 8 GiB with 0.5 GiB in use and 11 GiB available, as
`tests/mem_admit_test.cpp` computes it; the same box with `--ctx-size 262144` is refused (6.38 GiB
would land past its 6.00 GiB ceiling). With GTT 16 GiB and 26 GiB available the model's own context
is roomy and stands; on this box nothing changes.

**The compute term, and models with a huge context (engine#3905).** The compute buffer is not a constant. Without
flash attention llama.cpp materialises every attention layer's scores, heads x ubatch x context in f32, and reserves
the worst case, where the context is all of it. serve now prices that: 512 MiB plus, when the graph has no flash
attention (`-fa off`, or an architecture with no FA node such as Inkling-2), 2 x heads x ubatch x ctx x 4 B (3.25x
for Inkling-2, whose bias and relative attention keep a third copy; 3.13x measured). Before this, Inkling-2-Mini at
its own 1,048,576 tokens was judged at 33.27 GiB with a 0.50 GiB compute term, and llama.cpp then asked for a
150.1 GiB buffer. And a model whose own context is above 262,144 tokens and whose graph has no flash attention is
served at **65,536 by default** (or the largest roomy context below it), said in one line. A model with flash attention
keeps the rule above, with the host score buffers priced above the HRX FA ceiling: the `mem_admit` fixture's
Qwen4-35B-A3B on a 120 GiB box picks 330,240 with no drafter, and stops at the 262,144 FA ceiling when its own MTP
head needs a second context.

```
1bit serve: memory: no --ctx-size: the model's own ctx 1048576 (189.27 GiB) is above 262144 with no flash attention,
  so serving ctx 65536 (28.02 GiB) by default - pass --ctx-size to choose
```

**Nemotron-H on HRX.** A `nemotron_h` / `nemotron_h_moe` model served on an HRX vehicle (`--device hrx`,
`--device hybrid`, or the in-process HRX route) defaults `-fa` to `off` — its FLASH_ATTN node is not
supported there and llama.cpp disables it — so the rule above applies to it: its own 1,048,576-token
context is priced with the non-flash-attention score term (measured 68.6 GiB of compute buffer at
1,048,576, 0.0654 MiB/token) and it is served at **65,536 by default**, printed in one line
(`no --ctx-size: the model's own ctx 1048576 (…) is above 262144 with no flash attention, so serving ctx
65536 (…) by default - pass --ctx-size to choose`). `--ctx-size` overrides as usual; on the CPU the
architecture keeps llama-server's own `-fa auto` and its own context.

**Pre-flight reprice of the final launch (BACKLOG line 508).** The default context is chosen before recipes rewrite
argv (`-ub 2048` for `qwen4exp-hrx-ub2048`), and before the MTP/DFlash drafter context is known. After recipes and
drafter flags are composed, serve re-prices the launch it will actually run — ctx x ubatch x number of contexts
(`llama-server` creates a second context for an own MTP head with drafting enabled — `ONEBIT_DEFAULT_DRAFT=1` or explicit `--mtp` — or `-md`) — and if it no longer fits with room,
demotes ONE notch in this order:

1. lower a recipe-set `-ub` above 512 back to 512 (the recipe's measured prefill gain gives way to a launch that
   fits). A functional one-pass ubatch is never lowered: `--mmproj` (`-b 4096 -ub 4096`, an image is one ubatch),
   pooled roles (`--embedding`/`--reranking`/`--systemone`, batch = ubatch), and an explicit user `-ub` keep
   their value. `1bit serve` has no `--ubatch-size` flag; a ubatch set in the environment
   (`LLAMA_ARG_UBATCH`) is priced too, and keeps the value;
2. drop the drafter context (`--spec-type draft-*` / `-md`; the main model is served without drafting);
3. lower ctx one 256-token step below a context chosen by `default_ctx` (an explicit `--ctx-size` is never
   changed here; it is judged, and refused, as given).

One line names the final launch, the numbers and the action; `ONEBIT_NO_PREFLIGHT_REPRICE=1` keeps the original
launch for an operator who measured their own box:

```
1bit serve: memory: preflight: priced for the final launch (ctx 270336, -ub 2048, 2 context(s), host score buffers 73.26 GiB): needs 128.42 GiB > 103.50 GiB free; lowered -ub 2048 -> 512 - set LLAMA_ARG_UBATCH=2048 to keep it, or set ONEBIT_NO_PREFLIGHT_REPRICE=1
```

That is the #3824 failure shape on strixhalo (Qwen4-35B-A3B UD-Q4_K_XL at `--ctx-size 270336`, recipe `-ub 2048`,
own MTP head with drafting enabled (`ONEBIT_DEFAULT_DRAFT=1`), 103.5 GiB free): the second `HRX0_HOST` reserve had failed at 38,855,878,400 B. With `-ub 512` the
two contexts need 73.47 GiB and fit. The re-price runs in the admission path (`--mem-check` included) before any
backend starts; `--no-mem-check` / `ONEBIT_MEM_CHECK=0` still skips admission entirely.

**No blanket default cap.** A default cap for every model was considered and rejected: the
engine#2986 and engine#3905 rules above are the whole policy. Admission prices the launch and
refuses with the number when it does not fit, and a model whose default context cannot be admitted
gets its cap from admission, logged in that one line, never silently; an explicit `--ctx-size`
always wins.

If a backend still dies at load because llama.cpp could not allocate, serve says so instead of only "did not become
ready": `backend 0 did not become ready: out of memory loading the model at ctx N (llama.cpp: <its line>); try a
smaller context, e.g. --ctx-size M`.

Free is `min(GTT total - GTT used, MemAvailable)` when a backend runs on HRX0, since the GTT pool
is the same DRAM, and MemAvailable on the CPU. A load is refused only when the need plus 1 GiB is
more than that. Two things grow after load, so they only warn:
- the HRX graph-program cache (2-9 GiB as prompt shapes vary);
- landing at or above 95 GiB of GTT, where engine #315's faults were seen.

### The GTT ceiling: refused, not faulted (engine #680)

Free memory is not the only wall. On this box the device page-faulted and reset (a gfxhub fault
plus a MODE2 reset) twice at **GTT 106.5 GiB of 120**, i.e. 13.5 GiB of headroom was not enough
once the runtime's own allocations landed. So serve refuses a load whose *landing* would be above a
ceiling, even when the free-memory test above would admit it:

```
ceiling = GTT total - reserve          reserve = min(16 GiB, GTT total / 4)          -> 104 GiB of 120
                                       (GGML_HRX_GTT_RESERVE_MB wins; an unreadable total keeps 16 GiB)
refuse  when GTT used now + the estimate > ceiling
```

The same reserve knob is what ggml-hrx charges its own allocations against (fork PR #166), so the
pre-launch refusal and the allocation-time backstop cannot disagree about where the wall is. A
refused load prints the numbers and exits 3, exactly like the free-memory refusal:

```
1bit serve: Qwen3.8-27B-UD-Q4_K_XL does not fit: need 96.00 GiB (...) at ctx 262144, free 60.1 GiB
  (GTT 60.1 of 120.0 GiB free, MemAvailable 57.7 GiB); GTT after this load would reach 116.0 GiB of
  the 104.0 GiB ceiling (120.0 GiB total, 16.0 GiB reserve, GGML_HRX_GTT_RESERVE_MB), where engine
  #680 faulted; free GTT or raise the reserve; free memory, lower --ctx-size, or pass --no-mem-check
```

Consequences worth knowing:
- with a 120 GiB pool and the default reserve, **at most 104 GiB of GTT is ever planned**, so the
  >= 95 GiB warning now only fires in the 95-104 GiB band (and the graph-program-cache warning only
  when MemAvailable is the binding limit, which under the ceiling it usually is not);
- a box already holding more than the ceiling of GTT (another serve, another agent) refuses even a
  small load - that is the intended behaviour: the wall is the wall, and `GGML_HRX_GTT_RESERVE_MB`
  or freeing the other process is the way out;
- `GGML_HRX_GTT_RESERVE_MB` must be a whole, non-negative number of MiB (whitespace around it is fine); any
  other value - empty, `16GiB`, `-1` - is ignored and the default reserve applies, in serve and in ggml-hrx
  alike. Until engine#2986 an empty or mistyped value silently set the reserve to 0.
- `--no-mem-check` (or `ONEBIT_MEM_CHECK=0`) still skips all of it, ceiling included.

- `--no-mem-check` (or `ONEBIT_MEM_CHECK=0`) skips the check.
- `--mem-check` prints the estimate and exits: 0 when it fits, 3 when it does not.
- A refused load exits with status 3 too.

ctest `mem_admit` checks the KV and state sizes against HRX0 server logs, and the ceiling arithmetic
(120 GiB total - 16 GiB reserve = 104 GiB; a load landing at 105 GiB is refused while 60 GiB is still
free; since engine#2986 the reserve is a quarter of a pool below 64 GiB, so an 8 GiB pool keeps a 6 GiB
ceiling instead of none), and the default context above:

| model | ctx | KV/state |
|---|---|---|
| Qwen3-0.6B | 4096 | 448 MiB |
| GLM-4.7-Flash (MLA) | 2048 | 105.75 MiB |
| ZAYA1-8B | 2048 | 80 MiB |
| Qwen3.6-35B-A3B | 2048 | 40 + 62.8 MiB |

ctest `mem_admit_route` checks that a sparse 4 TiB GGUF is refused in milliseconds, before any
backend starts. On strixhalo (2026-10-12), estimates for 15 model and context pairs agree with
`mem_budget.py model` (KV from llama-fit-params) within 1.1%. The pairs cover Qwen3 0.6B/8B,
GLM-4.7-Flash, ZAYA1-8B, Qwen3.6-35B-A3B, Qwen3.8-27B, Qwen3-Coder-30B-A3B, gpt-oss-20b and
MiniCPM4-8B, at 2K-262K context.
## When a backend hangs

A hung GPU dispatch (a wedged HRX queue, a #315 fault) stops llama-server's main loop, while its
HTTP thread keeps answering `/health` with 200. So `1bit serve` checks two things itself, for the
backends it runs as child processes (`hrx`, `cpu` when they run as children --
i.e. under `--llama-child` or for a feature that selects the child; the default
in-process GGUF route and the in-process NPU route are not covered by this, and
`/health` answers from the model being loaded instead):

- **`/health` follows the backend.** Once the model is loaded, serve asks each backend's own
  health route (`/health`, or `/v1/models` for a backend without `/slots`) and answers 503 with the reason when
  one has exited, does not answer within 1.5 s (Lemonade's probe gives up at 2 s), or the watchdog below has fired. Lemonade's
  BackendWatchdog probes this route.
- **A progress watchdog.** Every chat, completion and Responses request serve forwards is
  tracked. Progress is a byte from the backend on that request, or the backend's main loop
  answering `GET /slots`, which serve asks every few seconds while requests are in flight
  (llama-server answers it only between decode steps). A request with no progress for
  `--watchdog` seconds (default 120; `$ONEBIT_WATCHDOG_SECS` sets the default; 0 turns it off)
  means the backend is hung. Before a request's first byte it gets prompt tokens /
  `--watchdog-prompt-tps` seconds more (default 50 tok/s; tokens are estimated as request bytes
  / 4), so a long prompt is not taken for a hang.

When the watchdog fires, serve logs the request, how long it waited, the CPU's Tctl and the
backend's last stderr lines (serve passes the backend's stderr through and keeps its tail, which
is where an HSA status shows up), SIGKILLs the backend and exits with status 1. Lemonade then
sees the backend process gone and loads the model again. A process that does not die after
SIGKILL (stuck in the kernel) is reported as such; serve exits anyway.

**A lost GPU.** After a GPU reset (an MES hang, a MODE2 reset), a backend keeps running but
cannot use the device again: ggml-hrx logs `AMDGPU hardware exception` and llama-server answers
every request with HTTP 500 "Compute error". Serve watches the backend's stderr for that line
(and Vulkan's device-lost error) and treats it like the watchdog firing, whatever `--watchdog`
is set to: it logs the line, kills the backend and exits with status 1, so systemd
(`Restart=always`) or Lemonade starts it again on the reset device.

```
1bit serve: watchdog: POST /v1/chat/completions (streamed) on the hrx backend (port 34901, pid 3672241) made no progress for 121 s (limit 120 s; 211 bytes received in 125 s); killing it and exiting so Lemonade reloads it
1bit serve: watchdog: Tctl 71.5 C
1bit serve: watchdog: the backend's last lines:
1bit serve: watchdog: | ...
```

How this meets Lemonade's BackendWatchdog (`wrapped_server.cpp` in our Lemonade fork, which owns
the restart policy; serve builds none):
- Every 5 s Lemonade checks that the backend process is running. Exiting is serve's signal: Lemonade
  marks the backend reset and reloads the model on the next request. That request is answered
  with `backend_watchdog_reset` ("reloaded automatically on retry").
- During an active request, after 90 s with no activity, Lemonade also probes `/health` (2 s,
  status 200 required). After 3 failed probes it stops the backend itself. A wedged llama-server
  still answers its own `/health`, so this probe alone does not catch a hung GPU. serve's
  watchdog exit is what does, within `--watchdog` seconds plus Lemonade's 5 s poll.
- `LEMONADE_BACKEND_WATCHDOG_*` tune Lemonade's side. `onebit_args` in a recipe passes
  `--watchdog` to serve.

A backend with no `/slots` (a llama-server started with `--no-slots`)
shows progress only by sending bytes, so on those only streamed requests are judged: a long
non-streamed answer and a hang look the same from outside. `tests/watchdog_serve.sh` (ctest
`watchdog_serve`, CI included) checks all of this against `tests/fake_backend.py`, whose
`"fake_hang"` request stops its stream and its `/slots` while `/health` stays 200.

## Metrics

Lemonade's own `/metrics` already reports, per model:
- requests, tokens, time to first token and tok/s (`lemonade_model_*`);
- CPU and memory use;
- GTT plus VRAM, as `lemonade_vram_used_gb`.

So `GET /metrics` on serve adds only what the engine sees and Lemonade cannot, in Prometheus
text (format 0.0.4), on every device serve runs as a child process (`hrx`, `cpu` under
`--llama-child` or a child-selecting feature). The in-process GGUF route and the in-process NPU
route have the engine's own series and **no backend half yet**: nothing listens on their port, so
the backend section is empty and the answer is still 200. serve's own series come first. The backend's own
`/metrics` follows when it answers one: llama-server is started with `--metrics`, so its
`llamacpp:*` series follow.

| Series | What |
|---|---|
| `onebit_up{device}` | 1; `device` names the route |
| `onebit_serve_starts_total` | loads of this model by serve, kept across restarts |
| `onebit_watchdog_kills_total` | backends the [progress watchdog](#when-a-backend-hangs) killed, kept across restarts |
| `onebit_backend_exits_total` | backends that exited on their own, kept across restarts |
| `onebit_program_cache_flushes_total` | ggml-hrx's "HRX graph program cache over its limit" WARN lines |
| `onebit_cpu_fallback_ops{op}` | engine #390's load report of ops placed off HRX, per op and `op="all"` |
| `onebit_gtt_bytes{kind="total"\|"used"}` | the amdgpu GTT pool HRX allocates from (`mem_info_gtt_*`) |
| `onebit_gtt_fault_zone` | 1 when GTT use is at or above 95 GiB, where engine #315's faults were seen |
| `onebit_tctl_celsius` | CPU Tctl (k10temp) |

The log-derived series come from the backend's stderr, which serve passes through unchanged and
reads line by line (Linux). A series whose line never came is left out, not reported as 0.
The #390 report is read from a line that names "CPU fallback" (or "off HRX"), followed by `OP=count`,
`OP xcount` or `OP: count` pairs, or by a total alone. llama-server drops the library's INFO lines
at its default verbosity, because they map to its trace level. So the report reaches serve only
when it is logged as a WARN or above, as the program-cache flush line is.

Starts, watchdog kills and exits outlive one serve process, because Lemonade restarts a backend
by starting `1bit serve` again. They are kept per model id in
`~/.local/state/1bit/serve/<hash of the id>.json` (the file names the model inside; the home
directory comes from the user database, not `$HOME`).

**How Lemonade picks them up.** Lemonade appends a backend's `/metrics` to its own when the
backend's recipe descriptor sets `exposes_prometheus_metrics`. Each line is renamed
`lemonade_llamacpp_<name>` and labelled with the model. Our fork's `onebit` descriptor has it
`false` today, so turning it on is a one-line change in the fork, and it is Lemonade's call.
Until then, scrape serve's port directly.

`tests/metrics_serve.sh` (ctest `metrics_serve`, CI included) checks every series against
`tests/fake_backend.py`.

## One hop from Lemonade (`--print-backend`)

With `LEMONADE_ONEBIT_ONE_HOP=1` in the daemon environment, the `onebit` recipe
can launch an eligible HRX worker directly. It requests a plan from the engine first.

```
$ 1bit serve -m Qwen3-4B-Q4_K_M.gguf --port 8001 --device hrx --alias Qwen3-4B-1bit --print-backend
{"argv":[".../llama-server","-m","Qwen3-4B-Q4_K_M.gguf","--host","127.0.0.1","--port","8001","--metrics","--device","HRX0","-ngl","99","--jinja","--alias","Qwen3-4B-1bit","--cache-reuse","256"],"device":"hrx","env":{"GGML_HRX_REPORT":"1","GGML_HRX_STRICT":"1",...},"port":8001}
```

serve makes every check it makes before a load (the architecture, [memory](#will-it-fit), the
placement flags, [recipes](#recipes---recipes---no-recipes)) and prints the llama-server it would
start, on the port Lemonade chose, as one JSON line on stdout, then exits. Lemonade starts that
llama-server itself and forwards to it as it does for its own `llamacpp` recipe: one HTTP hop and
two processes (lemond, llama-server) instead of two hops and three.

| Exit | Meaning | Lemonade |
|---|---|---|
| 0 | the plan is on stdout | starts an eligible worker only with explicit opt-in. CPU and Loom stay under `1bit serve` |
| 3 | the model does not fit ([above](#will-it-fit)) | fails the load with serve's line in its log |
| 5 | the route needs serve in the request path: an NPU model directory, `--device npu`, `hybrid`, `--pm`, `--laya`, `--laya-models`, `--embed` or `--rerank` | runs `1bit serve` as before |

Any other exit (an older engine without the flag) also falls back to `1bit serve`, and
any setting other than the exact value `1` keeps the engine in the request path. `env` lists only variables
the caller's environment does not set already, so a value the user set still wins, as under serve.

`--print-backend-env` prints only `env`, one `NAME=VALUE` line each, for a caller that builds the
argv itself: `lemonade-hrx`, the stock Lemonade PPA's HRX recipe on Ubuntu 26.04
([lemonade.md, "Ubuntu 26.04: the PPA's lemond"](lemonade.md#ubuntu-2604-the-ppas-lemond)).

What serve did on the request path is the backend's own on this route:

- **Health.** llama-server's `/health` answers 503 while its main loop has work queued and has
  made no progress for `LLAMA_SERVER_HEALTH_STALL_SECS` (30 s; llama.cpp fork #111), so Lemonade's
  BackendWatchdog probe (above, [When a backend hangs](#when-a-backend-hangs)) now catches a hung
  GPU: three failed probes, and Lemonade stops the backend and reloads the model on the next request.
- **A lost GPU.** llama-server exits with status 1 when ggml-hrx logs `AMDGPU hardware exception`
  (llama.cpp fork, `tools/server/server-device-lost.cpp`; `LLAMA_SERVER_EXIT_ON_DEVICE_LOST=0` keeps
  it up), the same signal serve's #466 exit gave Lemonade.
- **Placement.** Strict placement, the default on `hrx` ([below](#off-hrx-placement-strict-by-default)),
  is `GGML_HRX_STRICT=1` in the plan's `env`, so the llama-server Lemonade starts aborts on the
  first node off HRX, naming it, and Lemonade fails the load with that line in its log.
  `--no-strict-device` (or `ONEBIT_STRICT_DEVICE=0`, or `GGML_HRX_STRICT=0` in lemond's
  environment) leaves it out. serve's own summary line and `onebit_*` [metrics](#metrics) are not
  printed on this route; llama-server's `--metrics` still are.
- **Names.** `--alias` gives replies Lemonade's model name; `reasoning_content` is llama-server's
  own (`--jinja`).
- **Prefix reuse.** `--cache-reuse 256` lets llama-server shift a cached prefix into place when the
  middle of a conversation changes. A recipe's own `--cache-reuse` wins.
- **Warm-up.** serve sends a backend two synthetic requests once it is ready (HRX only): a chat
  request (a 360-token prompt, 8 tokens, temperature 0, `cache_prompt` off), so the first client
  request does not pay HRX's one-time per-shape program build (#492), and a 16-token `/completion`
  prompt (`" a"` x 16, `n_predict` 0), below. A backend that speculates (`--mtp`, a model's own MTP head with `ONEBIT_DEFAULT_DRAFT=1`,
  `--dflash`) gets a third: the same 16-token prompt with `n_predict` 2 (**Why the 2-token request**, below). On this route the plan carries them as
  `"warmups": [{"path", "body"}, ...]` (and `"warmup"`, the first one, for an older lemond), on `hrx`
  chat plans only; Lemonade's onebit recipe sends them in order after `/health` answers and before it
  marks the model loaded. `ONEBIT_NO_WARMUP=1` in lemond's environment leaves them out of the plan, as
  it turns serve's own warm-up off. `ONEBIT_WARMUP=long|short|spec|none` selects *which* of them, in
  serve's own environment and in the plan alike (`long` = the chat request, `short` = the 16-token
  completion, `spec` = the 2-token completion, sent only when the backend speculates, `none` = none
  of them; unset or `both` is the shipped set, and an unrecognised value keeps it). The two are not interchangeable — the first samples, the second does not — so when a model
  cannot survive one of them, this is the difference between one load per hypothesis and a rebuild
  (engine#1539).

  **Why the 2-token request.** A speculating llama-server decodes the last token of a request without a
  draft (`get_n_draft_max()` is `n_remaining - 1` = 0 there), so that one step runs the plain one-token
  decode program. The first time that program runs, ggml-hrx builds the host layout it reads for any
  weight the verify pass reads in another layout. On Qwen3.8-27B Q4_K_M with its own MTP head and `ONEBIT_DEFAULT_DRAFT=1` (or explicit `--mtp`) that is the
  mixed layers' Q6_K ffn weights: 76 `HRX weight residency` lines, ~5.6 GB, **10.4 s**. Without this
  request the cost lands in whichever client request first ends on such a step, and whether a request
  does depends on its acceptance pattern. With `n_predict` 2 the second token is that step, so the
  build happens at load. Measured (DECODE-BW, 2026-11-15): the duplicates appeared during this request,
  and the next `perf.py` pass decoded 23.55 tok/s instead of absorbing the 10 s. The plain pair is
  unchanged: the second request still does not sample (engine#1539).

  **Why the 16-token request.** The first batch of 13 to 20 tokens after a load takes ggml-hrx's
  small-batch matmul kernels, which read the weights in a layout ggml-hrx builds on the host the first
  time it is needed: it re-quantizes the affected tensors (Qwen3.8-27B UD-Q4_K_XL: 6.1 s of CPU time,
  +1.0 GiB of GTT, held for the life of the server). A chat request is split into batches at the last
  user message and before its last 4 tokens, so short chats land in that range: Lemonade's chat-short
  prompt (67 tokens) runs as 50 + 13 + 4. First-request prompt time per length on a fresh server
  (Qwen3.8-27B, JIT cache warm, 4 cores): 1-12 tokens 0.1-0.5 s, **13-20 tokens 2.03-2.07 s**, 21-512
  tokens 0.45-1.23 s, rising with the length. The extra request moves
  that build to load time: +2.1 s per load on the 27B, +0.2 s on Qwen3.5-4B. Outputs are unchanged
  (greedy chats with and without it are identical; it changes when the layout is built, not which
  kernels run).

  Lemonade's standard benchmark (`lemonade bench --scenarios chat-short code-short --runs 5
  --warmup 1`, a reload before every run, one hop, lemond on cores 0-3), 2026-10-21, TTFT ms:

  | model | chat-short before -> after | code-short before -> after |
  |---|---|---|
  | Qwen3.8-27B UD-Q4_K_XL (own MTP on, `ONEBIT_DEFAULT_DRAFT=1`) | 2,643 -> **796** | 824 -> 818 |
  | Qwen3.5-4B UD-Q4_K_XL | 263 -> **138** | 268 -> 142 |

  Decode is unchanged (27B 25.6 / 29.3 -> 26.2 / 29.6 tok/s, 4B 61.3 / 61.0 -> 61.5 / 60.9).
  The 27B row and decode figures used own-MTP drafting on (`ONEBIT_DEFAULT_DRAFT=1`); under the v2026.52
  default (trunk only) the 27B without drafting decodes at 12.15 tok/s (docs/hrx.md).
  The host build runs one thread per hardware thread, limited by the cores the backend may run on;
  these numbers are with 4 (not measured unpinned).
- **Residency.** Keeping the model loaded, and so its HRX graph-program cache warm, is Lemonade's:
  `lemonade load --pinned` (or `"pinned": true`), `max_loaded_models`, and the `evict_idle_timeout`
  recipe option when `auto_evict` is on. A reload starts a new llama-server, whose program cache
  starts cold.

Measured on Strix Halo, 2026-10-20 (performance mode), with `tools/onehop_bench.py`: Lemonade fork
`23972095` (lemond), engine `1e9de48` (`1bit`), the llama-server of package `1bit-hrx-3092596`
(llama.cpp `00f2a68de`, sha256 `5c3669cdf3c4104e...`) for both arms,
Qwen3-4B-Instruct-2507 Q4_K_M (`unsloth/Qwen3-4B-Instruct-2507-GGUF`, sha256 `3605803b982cb64a...`)
on `hrx`, ctx 8192, with `HSA_USERPTR_FOR_PAGED_MEM=0` as the services run. Six rounds per arm
(three for `/tokenize`, 200 requests each), alternating arms; each cell is the range of the rounds'
medians. Every request opens a new connection, as Lemonade's client does.

```sh
tools/onehop_bench.py --arm two --out out --lemond lemond --onebit build/1bit --llama-server <llama-server>
tools/onehop_bench.py --arm one --out out --lemond lemond --onebit build/1bit --llama-server <llama-server>
```

| | two hops (`LEMONADE_ONEBIT_ONE_HOP=0`) | one hop | llama-server direct |
|---|---|---|---|
| processes for the model | 1bit serve + llama-server | llama-server | |
| load, `/api/v1/load` to ready | 1.62 s (2.33 s on the first, cold page cache) | 1.35-1.56 s | |
| `/tokenize` (no GPU work: the hops alone) | 0.53-0.64 ms | 0.36-0.39 ms | 0.11-0.15 ms |
| 1-token chat | 19.9-21.5 ms | 19.3-21.0 ms | 17.5-19.4 ms |
| time to first token, repeated prompt (prompt cache hit) | 19.9-21.1 ms | 19.3-21.4 ms | |
| time to first token, fresh 333-word prompt, seen length | 116.7-125.3 ms | 115.1-119.8 ms | |

The serve hop cost about 0.2 ms a request, under the run-to-run noise of a GPU request: one hop
removes a process and a quarter second of load, not latency anyone sees. The time to first token
is the GPU's.

Reload, one hop (three rounds): a prompt length the server had seen answered its first token in
105.6-118.5 ms after Lemonade was asked to load the model again (pinned) and loaded a second model
(Qwen3-0.6B Q4_0) beside it: the same llama-server, its program cache warm. After an unload and a
load, a new llama-server answered the same length in 227.5-235.7 ms, then about 150 ms and 120 ms
as its program cache filled.

`tests/print_backend.sh` (ctest `print_backend`, CI included) checks the plan and the exit codes
without a GPU.

## Where the model runs

| Model | `--device` | Runs on |
|---|---|---|
| NPU model directory (`model.q4nx` + `npu/`, docs/npu.md) | `auto`, `npu` | the NPU engine, in process (in progress) |
| Qwen3.6-35B-A3B Q4NX directory (`model_type` `qwen3_5_moe`) | `auto`, `npu` | a closed NPU add-on route, in process, in builds with `-DONEBIT_NPU_PRIVATE` ([npu.md](npu.md#add-on-routes)) |
| `.gguf` | `auto`, `hrx` | the HRX build's llama-server on `HRX0` with our HIP kernels (docs/hrx.md; the fallback route once a model moves to Loom), `--mtp` included; every node on HRX in all 43 configurations of the 2026-10-20 census (#476, #480, #481). `auto` exceptions: below |
| `.gguf` | `cpu` | The native server uses zero GPU layers. An explicit `--device cpu` also disables GPU operation offload and keeps the HRX runtime closed (`GGML_HRX_DISABLE=1`) so it never opens `/dev/kfd` (engine #3590). Vulkan discovery can still enumerate devices. In a build without HRX, `auto` can choose the CPU without setting that variable. |
| `.gguf` | `hybrid` | the HRX llama-server decodes, one slot, from a KV cache a prefill provider computed for the prompt (the NPU engine, named by `--prefill-provider` / `ONEBIT_HYBRID_PREFILL`) and serve restored into the slot; without a provider, HRX prefills too ([hybrid.md](hybrid.md)) |
| Hugging Face safetensors checkpoint directory (`config.json` + `*.safetensors`; quantised families included) | `auto`, `cpu`, `hrx` | converted at load to a GGUF in the model cache (`<model cache>/hf-checkpoints/<sha>/model.gguf`, `$ONEBIT_Q4NX_CACHE`/`~/.cache/1bit/q4nx` by default) by `app/hf2gguf` — the code `1bit convert-hf` runs, which decodes the quantised families on the way — then the `.gguf` row above for the device asked for; the conversion notice, the cache and the `--device npu` refusal are in [convert-hf.md](convert-hf.md); a quantised checkpoint (`quantization_config` or a GPTQ sidecar) prints **Measured: below the 95 % bar** (engine#3858, engine#3847): 69.4-84.8 % same top-1 for the 4-bit families, 93.824 % for Quark FP8 against the F32 parent (arm (a) vs vLLM-ROCm 98.0-99.5 %); the dense bf16 conversion measured 99.020 % |

What `--device auto` does with a `.gguf` that HRX has no route for. Until RFC #213 stage 3 these
fell back to Vulkan (engine #271); with no Vulkan or ROCm build left:

| Case | `auto` |
|---|---|
| an architecture our llama.cpp does not build: anything outside `gguf_architectures.hrx` in registry/architectures.json, which `tools/registry_build.py` reads from the pinned fork and the build compiles in (among them Zyphra Zamba, Zamba2, BlackMamba; Spark2.5, BailingMoeV3, HRM text, MuseGlimmer, Kimi K3, Maple, GraniteSwitch, Granite SWA, HY v4, MiniMax, Dots3 Note, PocketTTS, Qwen3-TTS) | refused on hrx and cpu, pointing at Lemonade's llamacpp backend; Zyphra is to be ported to HRX (Flash-Next's `qwen4exp` was, at pin `e57beb97`) |
| `--moe-slots` | HRX source builds: opt-in HRX0 streaming of routed experts (loses fused `o_proj`/`routed_ffn`; [below](#moe-models-larger-than-memory-expert-streaming-on-hrx)); other builds refuse it as not in this build |
| `--parallel N` > 1 on a gated delta-net model (Qwen3.5, Qwen3.8, Qwen3-Next) | HRX0 with one slot, and a warning on stderr: HRX runs one such sequence at a time (no multi-sequence delta-net yet). `--device cpu` keeps `--parallel N` |
| `--mmproj` | HRX0. **Unverified:** vision on HRX is an open RFC #213 gate, to be checked on ZAYA1-VL; if it fails there, `auto` goes back to the CPU for `--mmproj` |
| `--mtp` | HRX0: Qwen3.8-27B decodes at 36.0 / 26.8 / 29.9 tok/s on code / prose / short with the default draft length (#487; [below](#multi-token-prediction---mtp)) |
| an H32 file (a Hadamard-rotated Q4_0 stamped `onebit.hadamard_q4_0`) | refused on every device: the format is dropped; use the model's UD-Q4_K_XL or another standard GGUF. PrismML's own rotation (`prism.hadamard`, Ternary Bonsai) is a different thing and still runs on HRX ([hrx.md](hrx.md#ternary-bonsai-prismmls-hadamard-folded-ggufs)) |

### Off-HRX placement: strict by default

Engine #390. HRX could leave part of a graph on the CPU - an op its kernels did not serve, a
`GET_ROWS` outside the supported range - and the model still answered, slower, with nothing said
so. The HRX census of 2026-10-20 closed with every runnable cell (43 of 43) all on HRX in every
graph, so a node off HRX is now a bug to report, not a fallback to take: on `hrx` serve refuses it.

**The default.** Every `hrx` backend serve starts (the model's own, an `--embedding` or
`--reranking` model, and the `--embed` / `--rerank` servers beside it) gets `GGML_HRX_STRICT=1`.
ggml-hrx checks each graph the scheduler places and aborts on the first node off HRX, naming it,
and serve exits non-zero with its own line:

```
.../ggml-hrx.cpp:447: placement_observer: GGML_HRX_STRICT=1: "kq-0" is MUL_MAT f32 ne=[2,2,12,1] and is not placed on HRX; 12 of 152 nodes off HRX (MUL_MAT x 8, SOFT_MAX x 4), 9 splits
1bit serve: HRX strict placement refused the model: "kq-0" is MUL_MAT f32 ne=[2,2,12,1] and is not placed on HRX; 12 of 152 nodes off HRX (MUL_MAT x 8, SOFT_MAX x 4), 9 splits. Pass --no-strict-device (or set ONEBIT_STRICT_DEVICE=0) to run those nodes on the CPU instead
```

(jina-reranker-v1-tiny-en Q8_0 with `--reranking`, on a llama-server built before the jina-bert
attention kernels, census gap G10; Strix Halo, 2026-10-20. With `--no-strict-device` the same
load serves `/v1/rerank`.)

The load, the warmup graph and every later graph are checked. A graph that only a request
schedules (a `--parallel N` multi-sequence batch, a long prompt) therefore aborts at that request,
and serve exits with the same line, so Lemonade sees the backend go. The same holds on the
[one-hop route](#one-hop-from-lemonade---print-backend): the plan's `env` carries
`GGML_HRX_STRICT=1`. The default needs no extra log volume: the abort is an error line, and the
backend keeps its default verbosity. `--device cpu` and the other devices are not affected.

**The opt-out.** `--no-strict-device`, or `ONEBIT_STRICT_DEVICE=0` in serve's environment, leaves
`GGML_HRX_STRICT` unset, and HRX runs any node it declines on the CPU, as before. A
`GGML_HRX_STRICT` you set yourself wins over either (`0` off, `1` on), under serve and in the
one-hop plan.

**`--placement-report`** passes `GGML_HRX_REPORT=2`, so the backend reports **every** graph, and
serve prints its own line whenever a graph has more nodes off HRX than every graph before it:

```
placement_observer: placement: 512 nodes, 34 off HRX (MUL_MAT x 30, GET_ROWS x 4), 7 graph splits
1bit serve: HRX placement: 34 of 512 nodes off HRX (GET_ROWS x 4, MUL_MAT x 30), 7 graph splits
```

A graph that is all on HRX prints `1bit serve: HRX placement: all 512 nodes on HRX, 1 graph
splits`; with `, worst of N graphs` when more than one reported. The same numbers are
`onebit_cpu_fallback_ops{op}` in [Metrics](#metrics) (`op="all"` is the total). The warmup graph
alone is not the model: the census found LFM2 `--parallel 4` (20 nodes, 5 splits) and ZAYA1-8B
(1-3 nodes) clean in the warmup report and split in prompt and multi-sequence graphs. To see the
counts for a model that strict mode refuses, pass `--no-strict-device --placement-report`.
Without `--placement-report` serve keeps `GGML_HRX_REPORT=1` (the first graph only), which costs
no log volume.

llama-server drops the library's INFO lines below `-lv 4` (an INFO line is a trace line there,
`common/log.cpp`), so at its default verbosity the report never reaches serve. `--placement-report`
passes `-lv 4` to the backend for that load, which prints the report along with the rest of
llama.cpp's INFO lines.

**`--strict-device`** is the default plus the report: `GGML_HRX_REPORT=2` and `-lv 4`, and if a
report arrives and names off-HRX nodes, serve refuses with the same numbers (a backend that
reached ready despite `GGML_HRX_STRICT`). It needs `--device hrx` or `auto`; `ONEBIT_STRICT_DEVICE=1`
is the same. It and `--no-strict-device` do not combine.

Every flag only sets what the backend already reads (llama.cpp fork #102), and a `GGML_HRX_REPORT`
or `GGML_HRX_STRICT` in the environment wins over what serve passes. `tests/hrx_placement_test.cpp`
(ctest `hrx_placement`, CI included) covers the report line, the summary, the strict abort line and
the default and opt-out environments with no GPU, and `tests/print_backend.sh` (ctest
`print_backend`) the plan's `env`. The [hardware gate](hw-gate.md) fails any gate model with a node
off HRX.

### The route order: `--route-order`

The one binary tries every route this box can run in one priority order -- Loom, our HIP kernels through HRX,
Vulkan, CUDA, Metal, the CPU -- and `--route-order` restates it so a route can be measured against another from
the same binary (`loom, hip, vulkan, cuda, metal, cpu`; `auto` is the built-in order; the flag requires `--device auto`, because
`--device` already names a route). Serve prints the winner and every route it skipped, with the reason, on one
line, and `GET /v1/route` returns the same decision as data: the winner (`kind`), the order asked for, each
skipped route with its own reason, and what the box can actually run. Without the flag, `kind` is `null` -- no
route was ranked, so none is named.

Runnable is not ranked: a `ggml-vulkan` (route 3) or `ggml-cuda` (route 4) module beside the binary means the
route *can* run, and the default order still sends either no traffic until its measured tok/s and same-top-1 row
lands ("each route is earned"). The CUDA slot refuses by name unless a module beside the binary registered an
NVIDIA device, so a box with no driver reads "registered no device", not "no CUDA in this build". The full
rule, the gate and the current rows are in [loom-route.md](loom-route.md); which routes are on by default today,
and every measured row so far, are in [one-binary.md](one-binary.md).

### Removed devices and flags

On the GPU the engine's default route is HRX. Vulkan is back as an explicit route (P3) and CUDA has a ranked
slot that refuses without an NVIDIA device (P4); there is no ROCm backend, Metal or ZINC (RFC #213 stage 3,
2026-10-01: HRX + NPU, zero Vulkan, zero ROCm; the core strip, 2026-10-04: no ZINC; 2026-10-12: no MLX/Metal route). Lemonade ships its own backends for those
([lemonade.md](lemonade.md#vulkan-rocm-metal-and-cuda-are-lemonades)). `serve` exits at once, with the reason,
when asked for any of these:

| Asked for | What it was |
|---|---|
| ~~`--device vulkan`~~ | **back since P3** (owner ruling 12-15 on RFC #213): upstream llama.cpp's release on `Vulkan0`, as a run-time `libggml-vulkan.so` module beside the binary (`-DONEBIT_LLAMA_VULKAN_DL=ON`). Explicit selection only; the default route order leaves it unranked until its measured row lands -- see [loom-route.md](loom-route.md) |
| `--device cuda` / `nvidia` | **route 4 since P4** (engine#3883): upstream llama.cpp on `CUDA0` as a run-time `libggml-cuda.so` module beside the binary (`-DONEBIT_LLAMA_CUDA_DL=ON`). Allowed only when the module registered an NVIDIA device; explicit selection only, the default order leaves it unranked until its measured row lands -- see [loom-route.md](loom-route.md) |
| `--device rocm` | the ROCmFPX tree's ROCm build on `ROCm0` |
| `--lean` | ROCmFPX's ROCmFP4 / ROCmI4 formats |
| `--prefill-device hrx`, `--prefill-min-tokens` | Vulkan decode with the prompt prefilled on HRX0 over one shared KV cache |
| `--adaptive`, `--adaptive-at` | Vulkan for the first requests, ROCm batching the overflow |
| `--long-model`, `--long-from` | long conversations to a Hadamard-rotated Q4_0 on the ROCm W4A4 route |
| `--device zinc`, `--zinc PATH` | ZINC (zolotukhin/zinc), a Zig GGUF engine on Vulkan, ROCm or CUDA |
| `--device mlx`, `--mlx-server PATH` | lemon-mlx-engine's server (MLX on Metal, Apple Silicon); Lemonade has its own MLX backend |

The DFlash2 one-server route (a Hadamard-rotated file with W4A4 prompts and DFlash2 decode on ROCm)
went with them, and so did its recipes (`rotated-moe-ub1024`, `rocm-dflash-p-min-0.4`), and so did
the H32 format it served (`tools/hadamard_q4_0.py` is removed; serve refuses those files). `--dflash`
itself stays, on HRX and the CPU.

A build without the add-on answers a Qwen3.6-35B-A3B directory saying that its NPU route is not
part of this build. `--npu-opt KEY=VALUE` passes an option through to an add-on route. On a route that keeps its cache between requests,
`usage.prompt_tokens_details.cached_tokens` counts the reused prompt tokens and
`timings.cache` says where they came from. On the NPU a streamed request with
`stream_options.include_usage` gets a last chunk with `usage` and `timings`, as OpenAI's
API sends it.

A chat reply on the NPU also says how many of its `completion_tokens` were reasoning, in OpenAI's
field `usage.completion_tokens_details.reasoning_tokens` (engine#2111). `"content": ""` with
`"finish_reason": "length"` and `reasoning_tokens` equal to `completion_tokens` means the budget ran out
inside the thinking block, not that the model said nothing: the text is in `reasoning_content`; raise
`max_tokens` or send `enable_thinking: false`. Both tags of the block count as reasoning;
the answer and tool-call markup do not. A `/v1/completions` reply is raw text and carries no details.

`chat_template_kwargs.enable_thinking: false` works on every device. The GPU
backends apply the model's own chat template. The NPU route emits what Qwen3's
template does: an empty think block after the assistant prefix. For Qwen3.6-35B-A3B it
also opens `<think>\n` when thinking is on, as that model's template does.

**Thinking budget (`reasoning_budget_tokens`).** A request field that closes the think block after N
tokens (`0` = close at once, `N` > 0 = after N tokens, `-1`, `null` or absent = unrestricted; alias
`thinking_budget_tokens`; optional `reasoning_budget_message`) is honoured on the llama.cpp/HRX route (the
embedded llama-server), the NPU routes on `/v1/chat/completions`, and the in-process `1bit llama-serve`
chat route: the closing tag is forced into the context and never returned as text. On the routes with no
reasoning-budget sampler — Loom, `--pm`, raw `/v1/completions` and the private NPU route — a request that
asks for a budget is refused with HTTP 400 naming the field and the route instead of being silently
ignored; `-1`, `null` and an absent field are accepted everywhere. To switch thinking off instead, send
`chat_template_kwargs.enable_thinking: false`. Measured detail: `clients.md` section 8.

The default for chat requests that carry no field is `1bit serve --reasoning-budget N` (or
`1bit llama-serve --reasoning-budget N` on the in-process route; `-1` = no default/unrestricted, `0` = close
at once, `N > 0` tokens). On the llama.cpp routes it is passed to llama-server as `--reasoning-budget N`
(environment variable `LLAMA_ARG_THINK_BUDGET` still works there too); the NPU unified and `1bit
forward-serve` routes take the same option. A request field `0`/`N` overrides the default; a request `-1`
means "use the server default" (the vendored llama-server's rule), so it is unlimited only when no CLI default
is set — a request `-1` cannot cancel a CLI default. Routes that cannot honour a default refuse the flag at
startup by name (`--through llamacpp`, the Loom route, a RAG role, the private NPU route). A budget on a raw
`/v1/completions` or `/completion` request (field or CLI default) is refused with 400 on every route using
one sentence: `<key> is only supported on /v1/chat/completions on this route (a raw completion has no chat
template or think block to budget)`.

On the fused NPU route that empty block is only sent when the pack's own `chat_template` has the
switch (engine#2135). The route reads the template at load and says what it decided:
a template that opens `<think>` itself and has no switch (FastFlowLM's
`Qwen3-4B-Thinking-2507`) cannot turn thinking off, so the request is served as thinking on and
the reasoning comes back as `reasoning_content`; a template with neither a switch nor a think
block (`Qwen3-VL-4B-Instruct`) gets nothing added. The reply is split into `reasoning_content`
whenever `reasoning_format` is not `none`, whatever `enable_thinking` says.

For a `.gguf` the engine starts that server as a private child on a loopback
port and forwards the OpenAI routes to it, streaming included. Replies carry
the served model name. `auto` means HRX for GGUF: it met RFC #213's decode gates (docs/hrx.md), and
it is the engine's only GPU route. With `--laya` (or
`--laya-model DIR`), Laya classifies each conversation and the route policy picks the device:
the built-in policy sends every class to HRX, long documents included, since HRX prefills
Qwen3.8-27B at 335 tok/s pp512 (docs/laya.md). The first turn of
a conversation pays about 0.5 s for the decision. With `--laya-models FILE` (and no `-m`), one
`serve` runs several models, each row of the table as its own child, and Laya picks the model and its
device for every request with `"model": "auto"` ([laya-models.md](laya-models.md)).

HRX needs TheRock's HSA runtime: the distro `libhsa` rejects gfx1151's
PM4-emulation probe, and then HRX registers no device. `serve` sets
`IREE_HAL_AMDGPU_LIBHSA_PATH` itself unless you did. It uses `--hrx-libhsa`,
else your `IREE_HAL_AMDGPU_LIBHSA_PATH`, else the build's copy, else the image's pinned
`/opt/1bit/libhsa/libhsa-runtime64.so.1`, else `/opt/rocm-therock`'s flat `lib/`, else the
first one found under `/opt/rocm-therock`. Your variable counts only when it is the absolute
path (no `..`) of an existing `libhsa-runtime64.so*` file; otherwise serve says
it is not used. The log names the one it chose, with its sha256, and when serve
chose it, which of the two copies it is (engine#3919: the image's pinned runtime,
or a fallback because the pinned one is missing).

The child binaries default to this build's (`-DONEBIT_HRX`), then `$ONEBIT_LLAMA_SERVER`,
then `llama-server` on PATH.

Stopping `serve` (SIGTERM, SIGINT) sends each backend SIGTERM and waits
`ONEBIT_BACKEND_STOP_GRACE_S` seconds (default 30) before SIGKILL, with a warning line
first; a backend that already exited is reaped where `serve` noticed, so its stop
is free. A backend that exits on its own ends `serve` with exit code 1 and the way it
ended on stderr (`a cpu backend exited: signal 6`). The grace matters for a backend that
holds an NPU hardware context: it must get to close it itself.

## The Project Manager (`--pm`)

`--pm` makes the served model the Project Manager ([pm.md](pm.md)): on `/v1/chat/completions`
it runs a tool loop instead of a plain forward. The model answers general conversation itself and
delegates a task that fits an expert's domain with `delegate(expert, task, context)`; the engine
turns that into one chat request to Lemonade (`--lemonade-url`; the `onebit` recipe passes Lemonade's own
address, and by hand the default is `http://127.0.0.1:8000`, not Lemonade's default port 13305, so pass it)
for the expert's catalog id, Lemonade loads the expert beside the PM, and the expert's answer
comes back as the tool result. The experts are listed in `config/pm-experts.json` (built in;
`--pm-experts FILE` replaces it). At most `pm.max_rounds` (4) rounds; a Lemonade that is down
becomes a tool result that says so, and the PM answers alone. Every other route forwards
unchanged. Lemonade's catalog entry `ZAYA1-8B-PM-1bit` runs this (recipe option `onebit_pm`).

A `/v1/chat/completions` request that carries a **`plan` field** runs a ZAYA plan instead of the tool
loop ([pm.md](pm.md) "Running a plan", the contract in [zaya-plan.md](zaya-plan.md)): the subtasks run in
order, each through the door its `kind` names, and the engine runs each one's `acceptance` itself. The
reply's `pm.run` carries the per-subtask verdicts, tokens and milliseconds, and the run log's path. Four
options configure it, all requiring `--pm`:

| option | default | what it does |
|---|---|---|
| `--pm-plan-roster FILE` | `config/laya-models-pm.json`, built in | the model table a subtask's `kind` resolves through |
| `--pm-plan-log DIR` | `$XDG_STATE_HOME/1bit/plan-runs` | where a run's append-only JSONL goes (what a resume reads) |
| `--pm-plan-workdir DIR` | serve's own directory | where a plan's commands run and its deliverables land |
| `--pm-plan-allow a,b,c` | `true,false,ctest,git,cmake,ninja,python3,pytest,cat,grep,wc,ls` | the commands a `tool` subtask and a `test` acceptance may run |

## Images (`--mmproj`)

`--mmproj <mmproj.gguf>` hands llama-server a vision projector on the llama.cpp routes
(hrx, cpu; `auto` picks the CPU until HRX vision is checked). Chat messages may then carry `image_url` parts (a `data:` URL or a file
URL), which llama.cpp's mtmd encodes and places in the prompt. The mmproj comes from
`convert_hf_to_gguf.py --mmproj` on the same checkpoint as the model. With it, llama-server runs
with `-b 4096 -ub 4096`: an image is decoded as one ubatch, which models that attend to an image
bidirectionally (ZAYA1-VL, Gemma 3) need. Zyphra's Zamba2-VL and ZAYA1-VL-8B were checked on the
removed Vulkan build ([vulkan.md at 0baf286](https://github.com/1bit-MONSTER/engine/blob/0baf286/docs/vulkan.md)). The NPU route takes no `--mmproj`.

Image *generation* and AMD's image packs (`*-amdnpu`, `*_m1.0_npu`) are separate: what a pack carries,
what `1bit image-info` reports, and why the vendor `dd/` weights are not executed are in
[image.md](image.md).

## Greedy requests (`temperature 0`)

A request with `temperature: 0` (or any negative temperature) leaves nothing to sample: serve forwards
it with `top_k: 1`, so llama-server takes the argmax and skips the top-p / min-p passes over the whole
vocabulary. On a 262147-entry vocabulary those passes cost about **2.1 ms per token**, which is most of
the decode step on a small model: ZAYA1-8B Q4_K_M goes from 118 to 153 tok/s at temperature 0, and
Qwen3.8-27B gains in proportion to its own vocabulary (248320 entries).

A request that names its own `top_k` keeps it — only the absent case is filled in — and a request with
any other temperature is forwarded untouched, so sampling behaviour is unchanged everywhere it matters.
`tests/greedy_shortcut.sh` (ctest `greedy_shortcut`) pins all four cases against `tests/fake_backend.py`
without a GPU.

## Sampling defaults

`registry/sampling-defaults.json` carries the authors' recommended sampling defaults per model family and mode,
each entry citing the authors' own `generation_config.json` or model card lines. serve compiles that file in
(like `config/template-pins.json`) and fills in **only fields the request omits** before forwarding:
`temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty` and `repeat_penalty`.

- Qwen3 thinking families: `temperature 0.6`, `top_p 0.95`, `top_k 20`; non-thinking
  (`chat_template_kwargs.enable_thinking: false`): `0.7 / 0.8 / 20`; `min_p 0`, penalties `0/0/1.0`.
  Qwen3-*-Instruct-2507 is non-thinking only: `0.7 / 0.8 / 20`.
- Qwen3.6: thinking general `1.0 / 0.95 / 20` (`presence_penalty 0.0` for 27B, `1.5` for 35B-A3B);
  non-thinking `0.7 / 0.8 / 20` with `presence_penalty 1.5`; `min_p 0`, `frequency_penalty 0`,
  `repeat_penalty 1.0`. The task-specific "precise coding" recommendation (`temperature 0.6`) is not a
  request mode and is not auto-selected.
- Qwen3.8 and Qwen4: thinking `1.0 / 0.95 / 20`, `presence_penalty 0.0`; non-thinking
  (`enable_thinking: false`, or `reasoning_effort: "off"` for Qwen4) `0.7 / 0.8 / 20`,
  `presence_penalty 1.5`; `min_p 0`, `frequency_penalty 0`, `repeat_penalty 1.0`.
- Gemma 3 and Gemma 4: `temperature 1.0`, `top_p 0.95`, `top_k 64`; `min_p 0`, penalties `0/0/1.0`.
- GLM-5.3: `temperature 1.0`, `top_p 0.95`, `top_k 0`; `min_p 0`, penalties `0/0/1.0`.
- DeepSeek-V4/V4.1: `temperature 1.0`, `top_p 1.0`, `top_k 0`; `min_p 0`, penalties `0/0/1.0`.
- Flint: `temperature 1.0`, `top_p 0.95`, `top_k 20`; `min_p 0`, penalties `0/0/1.0`.
- Inkling-2-Mini (`inkling2_loop`): `temperature 1.0`, `top_p 1.0`, `top_k 0`; `min_p 0`,
  penalties `0/0/1.0` (the authors' generation_config sets temperature 1.0; the other fields are neutral).
- Laguna-XS-2.1: `temperature 1.0`, `top_p 1.0`, `top_k 20`, `min_p 0`; penalties `0/0/1.0`.
- Mellum2.1: `temperature 0.6`, `top_p 0.95`, `top_k 20`; `min_p 0`, penalties `0/0/1.0` (authors' README
  serving recommendation; generation_config carries no sampling fields — this registry entry supplies the
  fallback for GGUFs without `general.sampling.*`).
- Muse-Glimmer: `temperature 1.0`, `top_p 0.95`, `top_k 64`; `min_p 0`, penalties `0/0/1.0` (supplies the
  fallback for GGUFs without `general.sampling.*`).
- Spark-X2.5 / Spark-X2.6: `temperature 1.0`, `top_p 0.95`, `top_k 0`; `min_p 0`, penalties `0/0/1.0`
  (the authors' generation_config says `top_k -1`, disabled, recorded as 0/off).

A field the request sends always wins, including an explicit `top_p: 1`, `top_k: 0` or penalty value. A
request naming `temperature <= 0` is left greedy (the `temperature 0` `top_k: 1` short-circuit above) and
never receives a default `top_p`, `min_p` or penalty. Models with no matching registry entry keep the
engine's previous untouched forwarding. The route logs one `1bit serve: sampling defaults <family>: ...`
line at load (both default and non-thinking blocks). `tests/sampling_defaults.sh` checks the defaults,
per-field overrides, greedy requests, mode selection and an unregistered model end-to-end against
`tests/data/source_vectors/sampling-defaults/families.json` (authors' generation_config/README values);
ctest `sampling_source_vectors` checks the same fixture through the production resolver, renders the official
Qwen3-8B template thinking and non-thinking prompts through `app/npu_template.h`, tokenizes both through
`npu::Tokenizer` against the official tokenizers ids, and checks that omitted-field filling preserves the
caller's JSON key order.

## Multi-token prediction (`--mtp`)

`--mtp <head.gguf>` turns on llama-server's `draft-mtp` speculative decoding: the model's
own MTP head (Unsloth ships it as `MTP/mtp-<model>-*.gguf`) drafts tokens on the same
device, and the model checks them in one batch. `--mtp-max N` caps the draft length;
`--mtp-p-min P` drafts a token only when the head is at least that sure of it.
It works on the llama.cpp devices (`hrx`, `cpu`), and `--device auto` keeps it on HRX0.
A drafted token is kept only when the model agrees, so the output is the model's own.

**A GGUF's own MTP head is opt-in on `hrx` (`ONEBIT_DEFAULT_DRAFT=1`).** When the `-m` file carries its
MTP layer (`<architecture>.nextn_predict_layers` > 0, e.g. Unsloth's Qwen3.8-27B UD-Q4_K_XL,
`blk.64.nextn.*`), no other drafter is asked for, and `ONEBIT_DEFAULT_DRAFT=1` is set, serve adds
`--spec-type draft-mtp` with no `-md`: llama-server loads the head from the model file. That is what
Lemonade's own llamacpp recipe does for a model with the `mtp` label, which Lemonade sets from the
same key; both `1bit serve` and the [one-hop plan](#one-hop-from-lemonade---print-backend) do it.
`--mtp-max` and `--mtp-p-min` apply. **Release switch (v2026.52): without `ONEBIT_DEFAULT_DRAFT=1` the
trunk is served alone.** Own-head drafting changed greedy output on the GPU route (the HRX verify
batch is not batch-invariant yet: single-token vs multi-token target logits differ, and pre-registered
prompts diverge with drafting on), so the speed feature returns as the default when the route is
batch-invariant; `ONEBIT_DEFAULT_DRAFT=1` restores the old default now. `ONEBIT_DEFAULT_DRAFT=0` (or
any value other than `1`) keeps it off.
Not on `cpu`, not with `--parallel` > 1, not for `--embedding` / `--reranking`, and `--no-mtp` (or
`ONEBIT_NO_MTP=1`; Lemonade: `onebit.args=--no-mtp`) turns it off. A file without the key is
unchanged. With the switch on, the in-process default route does not draft, so a model with its own
MTP head is handed to the llama-server child and the fallback line says why (`a model with its own
MTP head is the child's`); it is never served in-process with the head silently unused. Where the
head is present but this route does not draft (on `cpu`, `--device hybrid`, or `--parallel` > 1 on
`hrx`), serve prints why it is serving without drafting instead of ignoring the head silently.

The key is a claim and the tensors are the evidence: serve drafts only when the file also carries
the block the MTP graph reads (`nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm`). A checkpoint can
declare `text_config.mtp_num_hidden_layers` with no MTP weights behind it, and a conversion that
mirrors the config writes the key anyway (engine#3792, `microsoft/Sico-GUI`); drafting then hit a
`GGML_ASSERT` inside the graph, a second into the load and before the port bound, which read from
outside as "serve never reported a port". Such a file now serves without a drafter and serve says
so on stderr.

Two limits on that check, both deliberate. A **split** GGUF is searched shard by shard — the block
can live in the last shard (GLM-4.5-Air's UD splits keep every `nextn.*` tensor in shard 2), so
shard 1 alone proves nothing. And a shard that is missing, or a header that cannot be walked, is
"cannot confirm" rather than "no tensors": serve keeps the head the key declares, exactly as it did
before this check, and says that too.

Lemonade's standard benchmark (`lemonade bench --scenarios chat-short code-short --runs 5
--warmup 1`, the pinned CI's protocol, a reload before every run), onebit recipe on the one-hop
route, Qwen3.8-27B UD-Q4_K_XL, Strix Halo, 2026-10-21 (decode tok/s, chat-short / code-short):

| | tok/s | TTFT ms |
|---|---|---|
| no drafter (before) | 11.1 / 11.9 | 2298 / 724 |
| own MTP head (now, `ONEBIT_DEFAULT_DRAFT=1`) | **24.9 / 29.1** | 2424 / 807 |
| own MTP head + one-hop warm-up (`ONEBIT_DEFAULT_DRAFT=1`) | **26.2 / 29.5** | 2446 / 824 |

The own-MTP rows were measured when own-head drafting was the default; in v2026.52 the unset default is
the trunk-only first row (11.1 / 11.9 tok/s), and the two own-MTP rows need `ONEBIT_DEFAULT_DRAFT=1`
(or an explicit `--mtp`).
| Lemonade's llamacpp Vulkan, same file, `--spec-type draft-mtp` (README of the 2026-10-21 run) | 24.2 / 28.0 | 1882 / 1882 |

Greedy outputs with and without the head (three 128-token chats): two identical, one diverges at a
near-tie (" Earth" -0.684 against " the" -0.705 without MTP), where the verify batch's numerics
pick the other token; a drafted token is still only kept when the model's verify pass agrees.

On HRX, Qwen3.8-27B UD-Q4_K_XL with its MTP head and `ONEBIT_DEFAULT_DRAFT=1` (or explicit `--mtp`; default draft length 3, greedy 256-token chats,
medians of 3 fresh servers) decodes at **36.0 / 26.8 / 29.9 tok/s** on code / prose / short, up
from 25.9 / 20.5 / 21.9, since our HIP kernels check 2 to 8 drafted tokens in one pass: the 4-token
verify step went from 121.5 to 88.0 ms ([#487](https://github.com/1bit-MONSTER/engine/pull/487)).
Without MTP it decodes at 12.15 tok/s (tg128, [hrx.md](hrx.md#not-yet)); in v2026.52 that is the unset
default, and the drafted figure requires `ONEBIT_DEFAULT_DRAFT=1` (or explicit `--mtp`).

**On a 27B we ship as NVFP4** (`qwen38-27b-nvfp4-plain.gguf`, 15,715,867,168 B, arch `qwen35`,
`block_count` 65 / `nextn_predict_layers` 1, so `blk.64` is the head — 8 NVFP4 linears and 7 F32
norms: the same quantisation and block as the trunk, no separate `-md` file, and its `nextn.eh_proj`
is NVFP4 like every other linear in that block). One `llama-server` on HRX0 (build `8a263c4fa`),
461-token prompt, 128 greedy tokens, three fresh servers per arm, only the flags differing:

| arm | decode tok/s | mean | drafts accepted |
|---|---|---|---|
| no drafter | 7.78 / 7.81 / 7.85 | 7.81 | — |
| `--spec-type draft-mtp --spec-draft-n-max 3` | 10.20 / 12.55 / 12.51 | **11.75 (+50 %)** | 80/139 = **57.6 %** |

Both rotated arms of the same model carry their `blk.64` in the plain basis once the fold leaves the
MTP block alone, and they draft from it: `--block 64`, same flags, gives 10.67 / 12.12 / 12.03 tok/s
with 80/139 accepted, so the fold rule costs nothing here (see
[nvfp4-recipe.md](nvfp4-recipe.md#measured-on-the-27b-zaya-class-qwen35-2026-12-01)).

What this does to the outputs, measured on the same four prompts (128 greedy tokens each, token ids
and every emitted token's logprob compared between the two arms):

- **three of four completions are token for token identical** (prose, code, long), and on those the
  per-token logprob moves by at most **0.023 nats** (mean 0.0019);
- the fourth diverges at one position in 512 where the model is at a near-tie: the two continuations
  are `-0.9297` and `-0.9280` nats in the two arms, i.e. about 0.39 each. A verify batch of 3+1 rows
  does not reduce in the same order as a single row, so at a gap that small the argmax can flip. That
  is the same effect the Qwen3.8 rows above record, not a change in the distribution: every drafted
  token is still kept only when the target's own verify pass agrees.
- Consequence for gates: the absolute ZQ8L0b gates run through `llama-perplexity`, which takes no
  drafter, so MTP cannot move them and they reproduce exactly on this build — decode walk md5
  `6b9c5dd61412abf8b378528eae7bdff8` (133,699,588 B), KLD 16x512 0.007205 / same-top-p 96.740 %,
  64x512 0.007825 / 96.826 %. What a *server* comparison of greedy tokens can and cannot hold is the
  near-tie above: exact wherever the top-2 gap exceeds the verify batch's noise.

`1bit serve` on `qwen35` imposes `-np 4 -kvu`, and that combination had not been measured with a
drafter. Measured here: a single greedy request through `-np 4 -kvu --spec-type draft-mtp
--spec-draft-n-max 3` returns the same ids as one slot, on all four prompts, with the same draft
acceptance. The `--parallel > 1` opt-out below therefore covers a user-asked slot count, not the
default this architecture gets.


The sweep below was taken on the removed Vulkan build (2026-09-24) and is kept for the settings it
found; it has not been repeated on HRX. The sweep (draft length x
`--mtp-p-min`, code / prose / short; 12.2 / 12.3 / 12.3 without MTP):

| Setting | tok/s | Drafts accepted |
|---|---|---|
| `--mtp` (draft length 3, the default) | 35.9 / 28.2 / 28.8 | 94% / 68% / 75% |
| `--mtp-max 4 --mtp-p-min 0.5` | 38.1 / 28.0 / 26.9 | 93% / 71% / 76% |
| **`--mtp-max 6 --mtp-p-min 0.5`** | **42.0** / 27.3 / 25.2 | 84% / 60% / 72% |
| `--mtp-max 8` | 21-25 / 13-20 / 10-20 | 76-88% / 39-65% / 33-78% |

Use the default for chat and `--mtp-max 6 --mtp-p-min 0.5` for code (3.4x): code is
predictable enough to keep long drafts, prose is not. Draft length 8 collapses on every
prompt. Adding n-gram drafting to MTP gains nothing.

**Cap the draft on HRX** (with own-MTP drafting enabled: `ONEBIT_DEFAULT_DRAFT=1` or explicit `--mtp`):
`config/recipes.json` pins `--mtp-max 3` for `qwen35` on `hrx`, which is also llama-server's default —
32.6 / 26.9 / 28.0 tok/s on the 27B on 2026-10-24 (12.1 / 12.1 / 12.5 without drafting). Do not raise it
past 7: from 8 drafts on, acceptance falls to 0.17-0.60 and the longer verify batch costs more than
the drafts return (`--mtp-max 7 --mtp-p-min 0`: 37.9 / 22.4 / 22.4; `--mtp-max 15`: 33.6 / 14.9 /
13.5, even with 16-token verify kernels). Code is the one case where a longer draft still pays, and
only up to 7. Small-active MoE models are the
opposite case: on Qwen3-Coder-30B-A3B (3B active, 88 tok/s then) every draft model
tried (Qwen3 0.6B / 1.7B / 4B) was slower than no drafting, even at 82-87% acceptance.

### Ternary-Bonsai-2-27B: the Qwen3.8 head, and two drafts when drafting is enabled

PrismML's Ternary-Bonsai-2-27B is a `qwen35` model with ternary weights, and its three published files
(PTQ1_0, PQ2_0, the packed Q4_0) hold **the same weights**: the 4096 blocks we compared decode
identically, so picking a file is picking a size, not a model. **PQ2_0 is the pick** — 9.8 GiB against
17.2 for the packed Q4_0, and the fastest of the three at both ends (pp512 553, tg128 21.4 tok/s,
against 237/19.0 and 176/16.1).

Because the geometry is Qwen3.8's, **Qwen3.8-27B's own MTP head attaches** to it: `--mtp
MTP/mtp-Qwen3.8-27B-Q4_0.gguf` drafts and the ternary model verifies. That head is the recommendation —
PQ2_0 with explicit `--mtp` decodes at **43 / 37 / 27 tok/s** on code / prose / short (39/40 on GSM8K, against 20-21
tok/s without drafting), and a DFlash2 drafter works on it too since llama.cpp fork #143 but trails the
MTP head (0.37 against 0.67 acceptance), so it is not the pick here.

The ternary files accept 0.76 of **two**-token drafts against 0.67 at three, so the draft length is 2 for
prose, short answers and translation and 4 when the traffic is code (40.4 / 38.3 / 30.4 / 34.7 tok/s at
two drafts over code / prose / short / translation, 43.7 / 36.0 / 24.6 / 30.1 at four; measured with
`--mtp MTP/mtp-Qwen3.8-27B-Q4_0.gguf`).
`config/recipes.json` pins the 2-draft default for these files only: the recipe matches on the
quantisation their weights are in (`general.file_type`, PrismML's ternary types 142 and 143), so it cannot
catch a plain Qwen3.8-27B, which has the same architecture. It is not the `prism.hadamard.*` metadata key:
`tools/hadamard_fold.py` stamps that on any rotated file, so matching it also caught our rotated NVFP4
27B arm and held it at 2 drafts (n2 9.25 against n3 10.67 tok/s with own-MTP drafting on). Raising the draft length is `--mtp-max 4`.

Both the PQ2_0 dense prefill kernels and the ternary verify kernels come with the next private-add-on
pin; on the current one, PQ2_0 prefill runs at 188 tok/s instead of 553.

### Qwen3.8-Flash-Next: drafting from part of the vocabulary

Flash-Next's MTP head computes logits over all 248,320 tokens for every drafted token. That
is the model's 644 MiB Q8_0 output matrix, read three times per decode step at draft length 3.
A draft only proposes; the model checks every token, so the head can be cut down to the
tokens it is likely to propose. `tools/mtp_draft_vocab.py` writes such a head from Unsloth's
*shared* head file and the model's own output rows. Our llama.cpp fork (`qwen4exp`,
`src/models/qwen4exp-draft-vocab.cpp`) runs it on HRX since pin `e57beb97`:

```sh
python3 tools/mtp_draft_vocab.py \
  --mtp MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf --target UD-Q4_K_XL/ \
  --ids config/draft-vocab/qwen38-en-code-65536.txt --out mtp-Qwen3.8-Flash-Next-dv65k.gguf
```

`config/draft-vocab/qwen38-en-code-65536.txt` is dime-online's 65,536-id list, picked from
English prose and source code
([qwen3.8-Flash-DGX-UltraFast](https://github.com/dime-online/qwen3.8-Flash-DGX-UltraFast),
Apache-2.0, see NOTICE). It makes the head 170 MiB.

Measured with the fork's Vulkan `llama-server` on Strix Halo, 2026-10-01. Settings:
- UD-Q4_K_XL, greedy, draft length 3, `-lm mmap -lzm on`
- decode tok/s, median of rounds 2-3 of 3

| Prompt | Full head | 65,536-id head |
|---|---|---|
| code, 256 tokens | 47.8 | **52.1** |
| prose, 256 tokens | 38.6 | **42.2** |
| code, 768 tokens | 45.8 | **48.3** |
| French, 26 tokens | **46.4** | 39.6 |

- **English and code:** 8-9% faster, the same acceptance, and about 6 ms less per decode step (76 -> 70 ms).
- **Other languages:** text outside the list loses, as the French row shows. Use the full head for such text.
- **Output text:** decoding with a draft is not token-identical to decoding without one, even with the full head. Batched verification flips near-ties (one flip each in prose and long code here). The cut head gives the full head's text in rounds 2-3, with two other flips in round 1.
- **Q4_K_M:** Unsloth's shared Q4_K_M head was no faster and flipped more often.
- **`-lm mmap`:** Flash-Next needs it on this llama.cpp. Without it, the 27.5 GiB per-layer embedding table is copied into RAM next to the ~82 GB the GPU holds, which does not fit in 128 GB.

## DFlash draft models (`--dflash`)

> **Inkling-2-Mini's DFlash2 drafter** (`incoai/Inkling-2-Mini-DFlash2`; the published Q8_0 is `ethanwtodd`'s) loads and drafts
> on this pin. Its last capture id is the post-final-norm state (id = the target's `n_layer`, 48), which the drafter reads
> from `h_nextn`, as EAGLE3 does (fork #549, engine#3764). Measured on strixhalo, CPU, greedy, 3 prompts x 128 tokens:
> acceptance 36-57 %, mean accepted run 2.1-2.7. On the CPU that roughly breaks even with no drafter. (The older note here,
> "expected 81, got 58", was fixed by fork #139 + #140 long ago.)

`--dflash <draft.gguf>` uses a DFlash block-diffusion draft model instead of the MTP head: the
draft emits a whole block of tokens in one pass, reading the model's hidden states, and the
model checks the block in one batch. It turns on llama-server's `draft-dflash` (DFlash2's
candidate selector included). A drafter is trained for one target model; z-lab publishes them
on Hugging Face (for example
[z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2), 2B, Apache-2.0).
`--dflash` and `--mtp` are exclusive. `--mtp-max` and `--mtp-p-min` set the draft length and
threshold for either; without `--mtp-max`, `--dflash` drafts full blocks (llama-server's own
default of 3 throws most of the gain away).

AMD's own drafter families are a separate decision: PARD/PARD-2 are token-level drafts that run here
and are break-even on the device (1.01× for the pair measured, not the 1.50× published once), while
Gumiho needs a tree verifier this engine does not have — what each needs is in
[amd-drafters.md](amd-drafters.md).

Convert the drafter with upstream llama.cpp's converter. It needs only the target's
`config.json` and tokenizer files, not its weights:

```sh
hf download Qwen/Qwen3.8-27B --include "*.json" "*.jinja" "merges.txt" "vocab.json" --local-dir Qwen3.8-27B-hf
hf download z-lab/Qwen3.8-27B-DFlash2 --local-dir DFlash2
python convert_hf_to_gguf.py DFlash2 --target-model-dir Qwen3.8-27B-hf --outtype bf16 --outfile dflash2-bf16.gguf
llama-quantize dflash2-bf16.gguf dflash2-q8_0.gguf Q8_0
1bit serve -m Qwen3.8-27B-Q4_0.gguf --dflash dflash2-q8_0.gguf
```

Measured through `1bit serve` on Strix Halo on 2026-10-24: Qwen3.8-27B UD-Q4_K_XL, the same three
chat prompts as above (code / prose / short, decode tok/s), greedy 256-token answers, medians of
three fresh servers, performance mode, **strict placement on** — the drafter's candidate selector
(its top-k, fill and row-gather nodes) runs on HRX, so the whole drafter graph is on the GPU in one
graph split:

| Drafter | code | prose | short |
|---|---|---|---|
| none | 12.1 | 12.1 | 12.5 |
| `--mtp` (the file's own head, draft length 3) | 32.6 | 26.9 | 28.0 |
| `--dflash` (DFlash2 Q8_0, whole blocks) | **56.6** | **30.8** | 20.6 |
| `--dflash` (DFlash2 Q4_K, whole blocks) | **58.8** | — | — |

DFlash2 is the pick for code (+73% over MTP, 4.7x without drafting) and about level on prose, but a
short answer stops before a block is worth filling, so it loses a third there. **With drafting enabled
(`ONEBIT_DEFAULT_DRAFT=1` or explicit `--mtp`), MTP stays the choice for chat; `--dflash` is for
code-heavy serving.** Under the v2026.52 default (trunk only unless the switch is set) the table's `none`
row is what an unset serve gives. Acceptance on the three prompts is 0.88 / 0.42
/ 0.23, and a drafted token is kept only when the model's verify pass agrees, so the output is the
model's own. The Q8_0 drafter is what the numbers above use; a Q8_0 file is also what the drafter's
own README recommends over BF16.

Without `--mtp-max`, `--dflash` drafts the drafter's block minus one (its `dflash.block_size`; 16
when the file does not say). **DFlash2's block is 8 tokens**, not 16: the seven drafts per verify
step are what `1bit serve --dflash` asks for, and they fit the 2-8-token verify kernels.

A non-zero draft threshold throws whole blocks away: on the 27B, `--spec-draft-p-min` 0.2 / 0.4 /
0.6 cut prose from 30.8 to 22.5-23.3 tok/s, so `config/recipes.json` pins `--spec-draft-p-min 0`
for `qwen35` on `hrx` (docs/recipes.md). `--mtp-p-min` sets the same threshold. (The DFlash2
one-server route on the lean ROCm build is gone, above.)

## Recipes (`--recipes`, `--no-recipes`)

Tuned llama-server settings that depend on the model and route go in `config/recipes.json` as
recipes, each with the measurement behind it. The built-in set has five entries today on `hrx`: three for Qwen3.8-27B
(`--spec-draft-p-min 0` with a DFlash2 drafter, `--spec-draft-n-max 2` for PrismML's ternary types, and
`--mtp-max 3` with the file's own MTP head) and two for Qwen4-Exp
(`GGML_HRX_GRAPH_PROGRAM_CACHE=128` and `-ub 2048`; [recipes.md](recipes.md#the-built-in-recipes)).
Serve prints each recipe it applies. Anything serve sets
itself wins over a recipe. `--recipes FILE` replaces the built-in set and `--no-recipes` turns
recipes off ([recipes.md](recipes.md)). To measure a setting before making it a recipe, use
[`tools/bench.py`](bench.md).

## Chat template (`--template-pin`, `--no-template-pin`, `--template-pin-strict`)

A GGUF's `tokenizer.chat_template` is a Jinja2 program that the llama.cpp-family servers run on
**every** request, and on our route that means the `llama-server` serve starts (the native `1bit`
forward never reads a template at all). A template that is not the source model's can therefore
rewrite the system context, add an instruction or point an agent at a URL with no weight change —
which is why a template is part of the model as far as this engine is concerned, and why the load
says what it is running.

Every load of a `.gguf` prints one line, the sha256 of the exact template bytes:

```
1bit serve: template sha256=bc20c7bec8…
```

A **Q4NX / NPU model directory** has no GGUF: its template is the `chat_template` string in the
container's `tokenizer_config.json` (or a `chat_template.jinja` beside it), and the same line names it,
pinned the same way by the directory's name or its model id.

A model with no template prints `template sha256=none` only when it has a pin (below); otherwise it
says nothing, because nothing runs (this keeps the header-only route fixtures on their line counts).

`config/template-pins.json` is compiled in as the expected template per model:

```json
{"pins": {"zaya1-8b-q4_k_m.gguf": {"sha256": "b55ecfbbbcbb238a…", "source": "Zyphra/ZAYA1-8B"}}}
```

The table carries the rows the appliance itself ships — the stick's `Qwen3-4B-Instruct-2507-1bit` GGUF and
its `Qwen3-0.6B-NPU-1bit` container, whose digest is the `chat_template` string from
`tokenizer_config.json` ([npu-chat-template.md](npu-chat-template.md)) — plus the demo and scoreboard rows and all four `laya-first` routing rows.
A model with no row is logged, not checked, which is why a row is added with its measured digest rather
than guessed (`models/pins.json` records that digest for every file we serve and publish).

A pin is matched against the model id serve serves (`--alias`, i.e. Lemonade's catalog entry) first,
then the file's own name, case-insensitively; `"none"` pins a model that must carry no template. A
model whose pin does not match prints a second line and **still serves**:

```
1bit serve: warning: template pin: zaya1-8b-q4_k_m (zaya1-8b-q4_k_m.gguf) expects b55ecfbbbcbb238a…, the model carries 4f2a… in tokenizer.chat_template
```

`--template-pin-strict` (or `ONEBIT_TEMPLATE_PIN_STRICT=1`) makes that a refusal, exit 1 — use it
where a model must be exactly the one that was validated. `--template-pin FILE` replaces the built-in
table (a wrong sha256, or a file that is not a pin file, is refused by name) and `--no-template-pin`
names the sha without comparing anything.

A pin is keyed on the model id or the file name (a container: its directory name), so it catches
exactly one thing — **the same name, a different template** — which is the re-pull and supply-chain
case. Two consequences a reader should not have to infer: a model with **no pin is logged, not
checked** (the line is all it gets), and a model that arrives under a **new name** bypasses the table
by definition; pin what you can name. For a model directory the `.jinja` fallback is usually the live
branch: the OGA packs we import carry no `chat_template` key in `tokenizer_config.json` at all, and the
template sits only in `chat_template.jinja` beside it.

The line and the pin are the engine half of a publishing rule: every model card lists its template's
sha256 and where it came from, `SHA256SUMS` covers it, and the pull path checks it before a model is
served ([template-publishing.md](template-publishing.md)). `tests/template_pin.sh` covers all of the
above without a GPU.

### GLM-5.3 and GLM-5.3-Flash: authors' templates shipped verbatim

`1bit serve` ships the authors' own `chat_template.jinja` for both GLM architectures in
`config/templates/` and passes it to `llama-server` (`--chat-template`, after `--jinja`) whenever the
GGUF's embedded template differs from the authors' digest. The third-party GLM-5.3-Flash GGUF we serve
embeds an older revision (it drops prior assistant reasoning by default where the authors keep it, and
has no media tokens), so without this the prompt is not the one the authors' model was trained on.

| architecture | authors' file (shipped byte-identical) | sha256 | licence |
|---|---|---|---|
| `glm5-next` (GLM-5.3-Flash) | `config/templates/glm-5.3-flash.chat_template.jinja` — `zai-org/GLM-5.3-Flash` @ `83c03d31…` `chat_template.jinja` | `2614a3c8…` | **MIT**, Copyright (c) 2026 Z.AI Co., Ltd (`GLM-5.3-Flash.LICENSE`) |
| `glm-dsa` (GLM-5.3) | `config/templates/glm-5.3.chat_template.jinja` — `zai-org/GLM-5.3` @ `ba32f8c1…` `chat_template.jinja` | `0e2b6268…` | **GLM-5.3 License**, Copyright (c) 2026 Z.AI (`GLM-5.3.LICENSE`; copy/distribute with the notice, security review only for a >US$10B-revenue Model-as-a-Service) |

The override follows the authors' file line for line (`clear_thinking` default `false` at line 4 of
both files, the `<|assistant|><think>` generation prompt, `reasoning_effort` `low`/`high`/`max` default
`max`, the tool-call XML and Flash media tokens). A GGUF already carrying the authors' exact bytes is
left alone; other architectures are untouched. The load names the served digest and the override:

```
1bit serve: chat template override: glm5-next -> authors' zai-org/GLM-5.3-Flash @ 83c03d31… chat_template.jinja sha256=2614a3c8… (embedded sha256=41cff9af…)
1bit serve: template sha256=2614a3c8… (GLM-5.3-Flash-Q2)
```

The template-pin line and `--template-pin-strict` compare the served digest (the authors' one). Explicit
request fields in `chat_template_kwargs` (`clear_thinking`, `reasoning_effort`) are handed to the
template unchanged and win over its defaults; the engine injects no template variables of its own.
The override applies to the native HRX/CPU `llama-server` child and embedded routes (the routes
`1bit serve` uses for these architectures); `--through` hands the file to Lemonade's own child, which
does not receive this flag and keeps the file's embedded template.
Tests: `glm_template` (`tests/glm_template.sh`, also checks the licences and sha256s) and
`glm_template_render` (`tests/data/source_vectors/glm/glm-5.3-flash.json`, `glm-5.3.json` + the official
`tokenizer.json.gz`: prompt bytes, prompt sha256 and exact official token ids through
`unified::build_chat_prompt` + `npu::Tokenizer`, including explicit `clear_thinking=true/false` and
`reasoning_effort=low`/`high`/`max`/invalid); the `npu_template` row also renders
`tests/data/templates/glm53_flash.json`.

### The authors' encoding in place of a GGUF's (DeepSeek-V4, Muse-Glimmer)

Where the authors of a model define its prompt encoding and the published GGUFs embed a template that does not
produce it, serve hands the `llama-server` child the authors' encoding instead (`--chat-template`;
[app/chat_template_override.h](../app/chat_template_override.h)). Two architectures have rows today:

| `general.architecture` | template serve uses | what it follows | why |
|---|---|---|---|
| `deepseek4` | [config/templates/deepseek4.jinja](../config/templates/deepseek4.jinja) (our own Jinja, compiled in) | deepseek-ai/DeepSeek-V4-Flash-0731@7872f01b `encoding/encoding_dsv4.py` (MIT) and its test vectors | antirez/deepseek-v4-gguf's files (both catalogue rows, template sha256 `872492071c22c8d2…`) fail two of the four vectors: a request with tools reads "help answer the user question" (the encoder: "the user's question"), and a multi-turn request keeps the reasoning of earlier turns, which the encoder drops |
| `muse-glimmer` (only the two stale 30B row digests `114f55eb…`, `cfc67e5f…`) | [config/templates/muse-glimmer.jinja](../config/templates/muse-glimmer.jinja) (the authors' 10,621 B `chat_template.jinja`, Apache-2.0, verbatim) | `meta-models/Muse-Glimmer-30B@1b461a26` `chat_template.jinja` (sha256 `a76e1758…`) | both published 30B catalogue GGUFs embed stale templates: unsloth's 7,167 B `114f55eb…` lacks `response_format` and the `Reasoning effort` → `Reasoning strength` normalization; ggml-org's 9,992 B `cfc67e5f…` lacks `response_format`. Muse-Glimmer-1.5-30B shares the architecture with its own 17,034 B template (`ea996e9c…`) and is left alone |

The load says so in one line after the template's sha256:

```
1bit serve: chat template: deepseek4 uses config/templates/deepseek4.jinja (sha256=…, follows deepseek-ai/DeepSeek-V4-Flash-0731@7872f01b encoding/encoding_dsv4.py) in place of the GGUF's
```

The `template sha256=` line still names the GGUF's own template, so a pin keeps checking the file it was written
for. What a user sets wins over the row: `LLAMA_ARG_CHAT_TEMPLATE` or `LLAMA_ARG_CHAT_TEMPLATE_FILE` in serve's
environment reach the child unchanged and serve adds nothing. A request's own fields are template variables and
win over its defaults the same way: `chat_template_kwargs` `enable_thinking` (or `thinking`, default off),
`drop_thinking` (default on, as in the encoder) and `reasoning_effort` (`"high"` and `"max"` add the
encoder's two prefixes; `"low"`, its default, adds none). For Muse-Glimmer the request's `tools`,
`response_format` (a `json_schema` emits the authors' JSON-schema instruction) and `reasoning_strength`
(default `high`) are template variables; the system directive normalizes the four realistic `Reasoning effort`
casings to `Reasoning strength` and does not append a second line when the prompt already carries one. The
Muse-Glimmer override only applies when the GGUF's embedded template digest is one of the two stale 30B row
digests (`114f55eb…`, `cfc67e5f…`); `Muse-Glimmer-1.5-30B` (same architecture, its own 17,034 B template
`ea996e9c…`) and any future official re-upload keep their own template. The
DeepSeek-V4 encoder is the 0731 release's, the one the published `...-0731.gguf` files are built from; it differs
from the preview's only in those effort levels. The Muse-Glimmer template is the authors' file verbatim
(`config/templates/muse-glimmer.jinja`, Apache-2.0, `Muse-Glimmer.LICENSE`, NOTICE).

Reach: the hrx and cpu routes, child and embedded alike. Not covered: a plan taken with `--print-backend-env`
(Lemonade's own HRX recipe starts the backend from its own command line), the served-through route (Lemonade's
backend, [Served through Lemonade](#served-through-lemonade---native-only---through)), and the in-process route
of a non-Linux build, which reads the GGUF's template itself. DeepSeek-V4.1's GGUFs carry no template at all and
are not in the table. `tests/deepseek4_template_test.cpp` renders the compiled-in template against deepseek-ai's
vectors 1 and 2 and goldens their own encoder wrote ([tests/data/deepseek4](../tests/data/deepseek4)), checks
each render's token ids against the ids deepseek-ai's own `tokenizer.json` gives the golden (exact, BOS
included), and checks the template's sha256 against `provenance.json`. Vectors 3 and 4 are not asserted: they use
DeepSeek's internal roles (`latest_reminder`, a developer turn with tools, a user turn's `task`);
`tests/deepseek4_template_route.sh` renders the template serve's plan really hands the child.
`tests/muse_glimmer_template_test.cpp` renders the compiled-in Muse-Glimmer template against Jinja2 3.1.6
renders of the authors' file for eight vectors (simple, system, `Reasoning effort` normalization,
`response_format`, tools, tool history, assistant reasoning, image; [tests/data/muse-glimmer](../tests/data/muse-glimmer)),
and `tests/muse_glimmer_template_route.sh` renders the template serve's plan hands the child for both catalogue
rows' actual stale templates and checks the authors' sha256; the same renderer fails on the stale unsloth
(`system_effort_directive`, `response_format`) and ggml-org (`response_format`) templates. It also embeds the
Muse-Glimmer-1.5-30B template (`ea996e9c…`) and asserts serve adds no `--chat-template` for it.

### Llama 4's end tokens (`<|eom|>` as well as `<|eot|>` and `<|end_of_text|>`)

The Llama 4 authors' tokenizer (`meta-llama/llama-models` `models/llama4/tokenizer.py`) ends generation on
`<|end_of_text|>` (200001), `<|eom|>` (200007) and `<|eot|>` (200008). llama.cpp's EOG auto-detect already
covers `<|eot|>` and `<|end_of_text|>`, but it looks for `<|eom_id|>` rather than Llama 4's `<|eom|>`, and the
published Scout GGUFs carry only `eos_token_id=200008` with no eom key. serve therefore scans the GGUF's
`tokenizer.ggml.tokens` for the exact `<|eom|>` spelling and, when the vocabulary has it, passes llama.cpp's
own `tokenizer.ggml.eom_token_id` override with the id it found (never a hard-coded id): `--override-kv
tokenizer.ggml.eom_token_id=int:<id>` on the `llama-server` route (embedded or child), and the same key as a
`llama_model_kv_override` on the `1bit llama-serve` in-process route. A vocabulary without `<|eom|>` gets no
override. Test: `tests/llama4_eom_test.py` (fixture `tests/data/source_vectors/llama4/stop_tokens.json`, the
official ids).

## Served through Lemonade (`--native-only`, `--through`)

Owner decision 12-20 (engine#3849): a format `1bit serve` cannot yet load natively is handed to Lemonade's own
backend for that recipe instead of being refused. The full bar applies to native loads. A served-through model is
**never counted as native**: it says so on its load line, in `/health` and in the `--print-backend` plan.

| recipe | what serves it | when | status |
|---|---|---|---|
| `llamacpp` | Lemonade's installed Vulkan `llama-server` (`<lemond cache>/bin/llamacpp/vulkan/`, its `version.txt`), started as serve's child | a GGUF whose `general.architecture` the pinned llama.cpp does not build (the refusal "is not one the pinned llama.cpp builds a model for") | covered |
| `gufo`, `ds4`, `rocmfpx`, `halogen`, `llamacpp` · `nathanw` / `halobox` | Lemonade runs these in a container (podman/docker) | — | not covered: the appliance ships no container runtime (`os/mini/release-check.sh`, owner 5 Dec); #3849 design comment |
| `strata`, `flm`, `ryzenai-llm` | Python backend / NPU binary / Windows only | — | not covered yet |

- **Native stays the default.** The fallback runs only after the native route refuses a file by architecture.
- **The label**:
  - The load line reads `1bit serve: <model> served through Lemonade llamacpp (vulkan <version>, <binary>): not native (<reason>)`.
  - `/health` answers `{"status": "ok", "served_through": {"recipe", "backend", "version", "binary", "native": false, "reason"}}`.
    `tools/kat.py --out` and `tools/bench.py --json` record that object (`null` for a native load), so a
    fallback row cannot be read as a native measurement.
  - The `--print-backend` JSON carries the same `served_through` object. Lemonade's one hop then starts Lemonade's own binary, without serve's HRX warm-up.
- **The operator's choice wins**:
  - `--native-only` keeps the refusal and looks for nothing.
  - `--through llamacpp` serves through Lemonade even where native works, for an A/B. It applies to one plain GGUF chat model on `--device auto`, `hrx` or `cpu`. Anywhere else it is refused by name, never ignored: a model directory, another device, `--pm`, `--laya`, `--laya-models`, a RAG role or `--embed/--rerank`. It also skips the Loom route. `--through` with `--native-only` is refused: the two contradict.
  - What the fallback passes to Lemonade's `llama-server`: `-c`, `--alias`, `--parallel`, `-fa`, `-ctk`/`-ctv`, `--mmproj` and `--lora`/`--lora-scaled` (adapters are checked against the base first, as on the native route). It refuses by name what that binary cannot honour, never drops it: `--mtp`, `--dflash`, `--ple`/`--ple-sidecar`, `--moe-*`, `--prefix-*`, `--llama-server`, `--hrx-libhsa`, `--precise`.
  - Every reply of a served-through serve carries `X-1bit-Served-Through: llamacpp/vulkan/<version>`, streamed replies included. `/metrics` carries `onebit_up{device=...,served_through="llamacpp/vulkan/<version>"}` and `onebit_served_through_info{recipe,backend,version} 1`.
  - The child is Lemonade's Vulkan binary, not an HRX process. On `--device hrx` or `auto`, serve starts no `hrx-keepalive` for it, applies no HRX context cap, and prices it in memory admission as a plain `llama-server` (MemAvailable, not the GTT pool).
  - `--lemonade-cache DIR` names lemond's cache directory.
- **Where it looks**: `--lemonade-cache`, `$LEMONADE_CACHE_DIR`, `$CACHE_DIRECTORY`, `$XDG_CACHE_HOME/lemonade`, `~/.cache/lemonade`, `/var/cache/lemonade` (lemond's own order). With nothing installed, the refusal names every path it tried and `lemonade backends install llamacpp:vulkan`.
- **Not through lemond's HTTP API.** Under lemond's `onebit` recipe, asking the same lemond to load a second LLM would evict this serve (one LLM at a time). So serve starts the binary lemond installed and pinned.

`tests/serve_through.sh` (ctest `serve_through`) covers each of these rules without a GPU.

## ROCmFP4 tensors (ggml types 100/101)

Types 100 and 101 store 32 weights in 18 and 17 bytes respectively. When either type
appears in the GGUF tensor directory, serve passes `--dequant-rocmfp4 f16` to llama-server.
Each converted weight then takes two bytes. The warning shows the planned counts and the
additional memory for conversion and tied weights. The same budget applies to default context
selection, preflight retries and final admission. Other buffers and peak usage remain estimates.

- **Full conversion is the default.** On HRX, a Gemma 4 model with tied embeddings can
  need a second copy of the input table for its output layer. Admission counts that copy once.
- **Packed experts are experimental.** With `LLAMA_HRX_PACKED_EXPERTS=1`, a compatible
  embedded ELF loader can retain supported indexed experts. The discount requires the
  loader's `llama_hrx_packed_experts_v1` capability, strict HRX placement and full offload
  on HRX0. Other weights keep the F16 fallback. External servers and older loaders receive
  the full conversion budget. A loader can still reject unsupported scales or placement.
- **Resident weights.** For each 32-weight block, F16 uses 64 bytes in place of 18
  (type 100) or 17 (type 101). On a 35B-A3B checkpoint, that means 62.7 GiB of F16
  against 17.7 GiB of codes. The default context and `--mem-check` estimates include
  the difference across all shards of the target and any separately loaded draft.
  An MTP head in the target shares its weights. The engine accounts for KV separately.
- **Loading a split.** The pinned loader checks host and cgroup headroom for the first
  shard only when that shard contains ROCmFP4. When ROCmFP4 first appears in a later
  shard, `serve` sets `--load-mode none` for the launch, overriding mmap requests so the
  loader has writable storage for conversion. Peak memory can exceed the resident estimate
  while the loader holds packed and F16 buffers for the tensor being converted.
- **The quality bar is not met, and that is the format's fault, not the conversion's.** 87.4 %
  (type 100) and 72.3 % (type 101) of the Q8_0 top-1 tokens survive on qwen2.5-0.5b over 32,768
  wikitext-2 positions, mean KLD 0.059 / 0.218, PPL 16.02 / 18.93 against 15.27 (fork #581); a
  ROCmFPX build of the same files gives 87.3 % / 72.2 %, and the dequantiser is bit-identical to the
  reference on real tensors. A Q4_0 or Q4_K_M file of the same checkpoint keeps ~99 %.
- **F16 is the only supported conversion target.** Keeping eligible expert weights packed
  leaves their original representation intact.

`--lean` (Lemonade's ROCmFPX rows) is a separate thing: it names the format in Lemonade's own
recipe table, not a lever `serve` pulls.

## EXL3 checkpoints (`--exl3`, off by default)

An EXL3 checkpoint directory (`config.json` with `quantization_config.quant_method == "exl3"`, safetensors
shards, `tokenizer.json`/`tokenizer_config.json`) is a Loom-native format: the weights are 16×16 trellis tiles
(`.trellis`) plus fp16 side scales (`.suh`/`.svh`) and an optional codebook marker (`.mcg`/`.mul1`); `hf2gguf`
must never convert it. The S4 loader slice is behind the default-off `--exl3` flag (or `ONEBIT_EXL3=1`):

- `1bit serve -m <dir> --exl3 --print-backend` parses `config.json`, the safetensors index/headers and every
  linear's EXL3 inventory (K from the trellis width, codebook from the marker, scales, biases, 128 alignment),
  maps every tensor to graph slots through `config/exl3-graphs.json` (compiled in; `Qwen2ForCausalLM` -> `qwen2`,
  `Qwen3_5ForConditionalGeneration` -> `qwen35` today), and prints the plan JSON (`schema` `exl3-loader-plan/1`).
  Nothing is decoded and no device is opened; the plan records `vision`/`mtp` tensors as unsupported features.
- Without the flag the directory is refused by name (`EXL3 loading is off by default`) and is never handed to
  `hf_pack`/`hf2gguf`. With the flag but before native EXL3 Loom kernels are wired in this build, a plain serve
  maps the inventory and stops with a named refusal (`native EXL3 Loom kernels are not wired`), never converting.
- `--device cpu`/`vulkan`/`cuda`/`npu`/`--no-loom`/`--through` are refused by name: EXL3 requires the Loom route
  and there is no CPU/llama.cpp decoder.
- Tests: `tests/exl3_loader_test.cpp` (synthetic safetensors fixtures + named refusals) and
  `tests/exl3_loader_oracle_test.py` (a real checkpoint from `ONEBIT_EXL3_TEST_MODEL`: independently re-reads
  every mapped header offset and decodes two mapped tensors with `tools/exl3_oracle.py`; skips 77 when unset).

## MoE models larger than memory: expert streaming on HRX

`--moe-slots` is kept (the option, `--moe-subst`, `--moe-prefetch` and
serve's code for them). The expert streamer now lives in the HRX llama.cpp fork (fork #764, merged
into the engine pin; the DL build fix #767): HRX source builds define `ONEBIT_MOE_STREAMING_HRX`
and run the streamer both in the embedded server and as the `--llama-child`; binary-drop and non-HRX
builds refuse `--moe-slots` with "not available in this build". `--moe-slots` works only with
`--device hrx` and is **opt-in** for v2026.52: nothing sets it by default, no recipe or `auto` route
enables it, and only an explicit `--moe-slots` activates streaming. What follows describes the
Vulkan0 measurements (docs/moe-streaming.md); the HRX streamer keeps the same `ONEBIT_MOE_*`
contract.

**HRX cost of the streamed path (measured):** the streamed graph loses two HRX fused kernels
(`o_proj` and `routed_ffn`), so on a model that fits in memory it is slower than not streaming.
`llama-bench -p1 -n128 -r3` on HRX0: default **80.28 ± 0.31 tok/s** vs both fused kernels off
**60.51 ± 0.69 tok/s** (**-24.6 %**, non-overlapping samples; `o_proj` alone ~-1.2 %, samples
overlap). Under 512-slot NVMe streaming (~2.4 tok/s, disk-bound) the loss is hidden; it matters at
large slots or on fast storage. Keeping the fused kernels on the streamed path is a follow-up row.
The streamer also runs its expert pin/prefetch control ops on the CPU (`GGML_OP_CUSTOM` per layer),
so an explicit `--moe-slots` runs with HRX strict placement off by default (and prints that notice);
`--strict-device` / `ONEBIT_STRICT_DEVICE=1` still asks for strict and will refuse those CPU nodes.

`--moe-slots N` keeps a MoE model's routed experts in the file and
holds N of them, across all layers, in GPU memory. Decode reads the missing ones from the drive
as the router picks them. The rest of the model loads on the GPU as usual.

```sh
1bit serve -m Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf --moe-slots 4608 --ctx-size 8192
```

Qwen3-Coder-30B has 6,144 experts; at 4,608 slots it decodes 39 tok/s warm, at 1,536 about
6-7 (docs/moe-streaming.md, "Streaming in the inference path"). A model that fits in memory is
faster without it (79-91 tok/s resident).

`--moe-subst R` trades a little accuracy for fewer reads: when the router picks an expert that
is not in memory, a resident one among its next choices takes its place if it scores at least
R times as high. `0.5` cut Coder-30B's drive reads by 20-27% and sped decode up 10-35% at 1,536
and 3,072 slots, for a KL divergence of 0.008-0.012 against the exact model (docs/moe-streaming.md,
"Routing that prefers resident experts"). Without it, routing is exact.

Qwen3.8-Flash-Next UD-Q4_K_XL (111 GB) runs this way from 18-32 GiB of GPU memory: 3.5-6 tok/s
exact at 4,608-9,216 slots. On that model use `--moe-subst 0.9` or none: 0.5 costs a KL
divergence of 0.07 there.

`--moe-slots auto` sizes the cache from free memory: `MemAvailable`, less the other tensors the
GPU holds and a reserve (8 GiB or 15%), divided by the model's mean expert size. On a box with
40 GiB free it gave Flash-Next 9,331 of 24,576 experts (27.2 GiB) beside 5.1 GiB of other
tensors, and `serve` held 145 MiB of anonymous memory. Other processes can take that memory
back later; on a shared box, give a number instead. The gate-ahead prefetch is off unless
`--moe-prefetch N` asks for it (it doubled Flash-Next's decode time).

Prompts are slow when streaming: a batch larger than 8 tokens runs the experts on the CPU
from the mapped file (Flash-Next: 0.4-0.8 tok/s of prompt). Keep prompts short, or see
docs/moe-streaming.md, Next.

`--moe-predict off|router|block` (default off; only with `--moe-slots`, and a prefetch to predict
for means `--moe-prefetch 1`) chooses what the prefetch predicts the next layer's experts with. `block` runs the next layer's own mixer block
on the current residual, which is what makes the prediction fit Flash-Next's hyper-connections;
`router` keeps the cheap residual-only form. The predictor changes only which experts are read
early, never the output (`docs/moe-streaming.md`, "The next layer's own block"). **Untested on
device**: the predictor and its hit-rate table are built and unit-tested host-side; the HRX
streamer consumes `ONEBIT_MOE_PREDICT` (fork #764), default off.

## Many requests at once (`--parallel`)

`--parallel N` gives llama-server N slots (`-np N`): requests that arrive together decode
together, one read of the weights per step for all of them (continuous batching, what
vLLM is built on). `--ctx-size` is split across the slots, so size it for all of them.

On HRX, `--parallel N` shares one KV cache across the slots (`-kvu`) so attention stays on the
GPU, and turns off AMD's Qwen attention path, which ignores the other sequences. HRX does not yet
run a gated delta-net model (Qwen3.5, Qwen3.8, Qwen3-Next) with more than one sequence: `serve`
refuses `--parallel` > 1 there, and without `--parallel` gives those models one slot.

The earlier measurements here (Vulkan and ROCm batching, and `--adaptive`, which ran both) went
with those builds (RFC #213 stage 3); see this page at
[0baf286](https://github.com/1bit-MONSTER/engine/blob/0baf286/docs/serve.md#many-requests-at-once---parallel).
`--adaptive` and `--long-model` are refused now ([above](#removed-devices-and-flags)).

## Audio (`--audio-model`)

`--audio-model DIR` serves `POST /v1/audio/transcriptions` — speech to text — on the same process that serves
the chat model. `DIR` holds a Whisper ONNX pair and the vocabulary the repo ships:

```
DIR/onnx/encoder_model.onnx      (or DIR/encoder_model.onnx)
DIR/onnx/decoder_model.onnx      (or DIR/decoder_model.onnx)
DIR/vocab.json                    added_tokens.json beside it is read too, for the special ids
```

which is exactly what `onnx-community/whisper-*` publishes. The pair is opened **once**, when serve starts
("1bit serve: audio: Whisper from … (vocab 51864, token window 128 positions, 80 mel bins, 50256 text tokens)"),
not per request — the difference between this and `tools/whisper_transcribe`.

```sh
1bit serve -m Qwen3.8-27B-UD-Q4_K_XL.gguf --audio-model onnx-community/whisper-tiny.en
curl -s -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@jfk.wav -F language=en -F response_format=text
```

OpenAI's shape: a multipart `file` (WAV, 16 kHz mono PCM 16/24/32-bit or float32; anything else is refused
with the `ffmpeg` line to convert it), optional `language` (default `en`; a code the vocabulary does not carry
is refused by name, and an English-only `.en` model refuses anything but `en`), and `response_format`
`json` (default, `{"text": …}`), `text` or `verbose_json`. `srt` and `vtt` are refused **by name**: the decode
runs with `<|notimestamps|>`, so there are no segment times to report, and inventing one per window would be a
lie a caller could ship.

Two boundaries worth knowing:

- it is the **llama-server route's** verb, so `--device npu`, `--pm`, `--laya`, `--embed` and `--rerank` refuse
  it by name — those start their own server, and a route registered nowhere would 404 on a flag that was
  accepted;
- a build with `-DONEBIT_NPU_HOST=OFF` has no audio route and does not recognise the flag's model at all
  (`1bit onnx-info`, the ONNX reader and this verb are all in that lane).

A published `onnx-community` export works. Its graphs are written differently from a pack's — the LayerNorm is
spelled out as `ReduceMean/Sub/Pow/Sqrt/Div`, the `Reshape` targets are computed from `Shape`, and the attention
mask is `ConstantOfShape(-FLT_MAX)` compared with `Less` — and the executor grew those ops for them (engine#3864).
Measured on `whisper-tiny.en`, CPU route: the 11 s reference recording transcribes exactly, and on the LibriSpeech
test-clean subset (305 utterances, 37.7 min, 6 227 words) the transcripts are **identical to onnxruntime's on 305 of
305**, at **5.641 % WER** — the same word errors either way. What that costs is speed: roughly 45 min for that corpus
against onnxruntime's ~7 min, because this route is the host executor (an NPU path for it is not in this build).

An op the executor does not have is a `500` naming the node that stopped it; a request this build cannot honour — a
non-WAV upload, a `-ar` it cannot use, a `language` code the model does not carry, `srt`/`vtt` — is a `400` saying
which.

## RAG (`--embed`, `--rerank`)

`--embed MODEL.gguf` serves `/v1/embeddings` and `--rerank MODEL.gguf` serves `/v1/rerank`,
each from its own llama-server beside the chat model (`--embedding`, `--reranking`, the whole input
in one batch). On Linux builds with the embedded server (`ONEBIT_LLAMA_EMBED`) all three servers run
inside `1bit serve` (one process, no child). The RAG server follows `--device`: on an HRX build
`hrx`/`auto` runs it on `HRX0` with one slot and inputs of up to 2048 tokens (HRX runs one sequence
per batch), while `--device cpu` (and a build without HRX) runs it on the CPU, 4 slots and 8192 tokens. `/v1/models` lists them with their
role. A RAG client embeds its documents, retrieves by cosine similarity, reranks the best
few and asks the chat model with them as context, all against the one server:

`--embedding` and `--reranking` serve the model itself in that role, as Lemonade loads
embedding and reranking models: `1bit serve -m nomic-embed-text-v2-moe.Q8_0.gguf --embedding`.
They run on `hrx` or `cpu` (`auto`: HRX where the build has it). On Strix Halo (2026-10-02, two
repeats each): Qwen3-Embedding-0.6B Q8_0 embeddings repeat bit for bit on HRX; bge-reranker-v2-m3
Q8_0 scores repeat exactly (8.609 / -6.756 / -0.401 / -11.020). jina-reranker-v1-tiny still
fails on HRX: its JIT can't link the fp32 matmul-with-bias kernel it needs.

**One role per process.** A serve process fills one role: `--embedding`, `--reranking` or `--systemone`.
Passing a second role flag is refused instead of quietly keeping the last one: serve exits with
`--<flag>: only one role per process (already --<role>)`, naming the flag just given and the role already
set. `--embed`/`--rerank` beside a chat model are the RAG servers of that one process (above), not a role
flag.

```sh
1bit serve -m Qwen3.8-27B-UD-Q4_K_XL.gguf --mtp mtp-Qwen3.8-27B-Q4_0.gguf \
  --embed Qwen3-Embedding-0.6B-Q8_0.gguf --rerank qwen3-reranker-0.6b-q8_0.gguf
```

Measured end to end on Strix Halo (2026-09-24): the engine's own docs and README as the
corpus (93 passages of about 120 words), four questions with known answers, Qwen3.8-27B
UD-Q4_K_XL with `--mtp` answering, Qwen3-Embedding-0.6B Q8_0 embedding (queries prefixed
with its `Instruct: ... Query: ` line):

| Stage | Time |
|---|---|
| Embed the 93 passages | 3.4-5.6 s |
| Embed a question | 17-32 ms |
| Cosine search | 4-11 ms |
| Rerank 8 passages | 0.4-0.6 s |
| Answer (700-1,560-token prompt) | 4-5.6 s at 27-33 tok/s |

| Retrieval | Right |
|---|---|
| **Top 8 by embedding, all 8 as context** | **3/4** (the fourth answered 11.0 ms/token, the same fact as 91 tok/s) |
| Top 3 by embedding | 1/4 |
| Top 8, reranked to 3 by Qwen3-Reranker-0.6B | 1/4: it scores every passage 0.96-1.0 through llama.cpp (two conversions tried) |
| Top 8, reranked to 3 by bge-reranker-v2-m3 | 0/4: it discriminates, but keeps the wrong passages |

So use embeddings with a wide context and no reranker: retrieval is about 25 ms, and a
few thousand extra prompt tokens cost little at 270-320 tok/s prefill. `--rerank` stays
for larger corpora, where cutting 50 candidates to 8 matters more.

## Verified (Strix Halo, 2026-09-23)

`tests/serve_e2e.sh` with Qwen3-0.6B: the Q4_K_M GGUF for the GPU devices and the Q4NX model directory for the NPU. The test checks `/health` 200,
`/v1/models`, a chat that answers "Paris." under the served name, and
streaming. Task/locale fine-tunes can opt into per-model reference answers and a
stream bar with `--reference-parity FILE` (`docs/registry.md`):

| Device | Result |
|---|---|
| `npu` | PASS (33 SSE chunks): Qwen3-0.6B NPU model directory |
| `hrx` | PASS (32 SSE chunks), with no environment set up |

Qwen3.6-35B-A3B on the NPU is tested by its add-on ([npu.md](npu.md#add-on-routes)).
Without it, `serve` on that directory exits with the message above.

(The `vulkan` row, PASS with 32 SSE chunks, went with the Vulkan build, and the `zinc` row, PASS
with 6, with ZINC.) With `-DONEBIT_HRX=ON`,
ctest runs `serve_e2e_hrx` and `serve_e2e_cpu`, and in general `serve_e2e_<device>`, when configured with
`-DONEBIT_SERVE_TEST_GGUF=<gguf>`. `smoke_serve` runs everywhere, CI included:
`tests/fake_backend.py` stands in for llama-server. It checks the proxy (`/health`,
`/v1/models`, the reply rename, SSE relay), that no backend outlives a
SIGKILLed `serve`, and that a backend that exits on its own ends `serve` at once.
`watchdog_serve` runs everywhere too (see "When a backend hangs").

A **CPU-only** configure (`-DONEBIT_HRX=OFF`) registers no `serve_e2e_<device>` row at all: the rows are
created inside `if(ONEBIT_HRX)` (`CMakeLists.txt:1724`) and only when `ONEBIT_SERVE_TEST_GGUF` names a GGUF
(`:1745`), `hrx` and `cpu` alike (`:1747-1750`) — and CI configures without `ONEBIT_HRX`
(`.github/workflows/ci.yml:181`), so CI is in that same case. A CPU-only build does not lose that coverage; it
never has it. What such a configure does run is everything that needs no device: `smoke_serve`
(`tests/fake_backend.py` standing in), `watchdog_serve`, and the three `cpu` rows registered outside both
guards — `serve_client_hangup_cpu`, `serve_context_limit_cpu`, `serve_embed_vectors_cpu` (`:1780`, `:1787`,
`:1796`, `SKIP_RETURN_CODE 77` until their model path is set), which is the shape engine#1779 asks for: a
visible skip, not an absent row.

With `-DONEBIT_HRX=ON` and a GGUF configured but nothing spawnable, `serve_e2e_cpu` does fail, before `/health`,
and the child is what says so:

```
1bit serve: lt on cpu (/nonexistent/llama-server)
1bit serve: backend 0 did not become ready
1bit serve:   its child printed nothing that reached serve's log (it exited with status 127); run that backend directly to see why
```

`ONEBIT_LLAMA_SERVER` (or `ONEBIT_HRX_LLAMA_SERVER`, the name `scripts/lemonade-hrx` uses for the same thing)
pointed at a `llama-server` built from `third_party/llama.cpp` makes the row pass on `cpu`; with neither set
serve takes the server beside its own executable, then `/opt/1bit-llama/llama-server`, then plain
`llama-server` on `PATH` (`app/serve.cpp:444`).

## CPU prompt reuse and attention defaults

LFM2 CPU generation evaluates the full prompt by default. Restoring a partial prefix
changed greedy replies in the concurrent streaming test. This costs prefill time on
long conversations. To request prompt reuse, send `"cache_prompt": true` on the
request or start the server with `LLAMA_ARG_CACHE_PROMPT=1`. The CPU backend also
evaluates independent LFM2 streams in separate microbatches when no recurrent
rollback or custom tensor placement is in use.

With automatic context and slot settings, CPU LFM2 uses four slots with separate
KV caches to keep concurrent replies consistent. This reserves up to four times
the KV memory of a shared pool. Memory admission includes all four contexts.
Set `--parallel 1` to run with one slot. Explicit context, slot and KV pool
settings retain their previous behavior.

Qwen3 0.6B Q4_K_M CPU generation uses standard attention with the default KV
formats. On Strix Halo this kept the greedy answer consistent when 20 of 21
prompt tokens were reused. This is a token-level check on that fixture. Floating
point scores can still vary. An explicit `--flash-attn`, `LLAMA_ARG_FLASH_ATTN`
or KV format selection takes precedence. Longer prompts can require more memory
with standard attention.

## `--precise`: a follow-up turn is bitwise identical to a cold run

A follow-up turn in the same conversation is not bit-identical to a cold run of that conversation. The
follow-up continues from the KV cache and prefills only its new user message (28 tokens in the test below),
where a cold run prefills the conversation in 512-token ubatches - and HRX serves a different token count with a
different plan, so the last bits of the logits differ and a near-tie can flip. Measured on
2026-10-22, 10 greedy two-turn chats per model, follow-up against a cold run of the same conversation.

`--precise` (or `ONEBIT_PRECISE=1`) makes every request re-prefill its whole conversation, which is exactly the
path a cold run takes: with it, 10/10 chats came out identical on Qwen3.8-27B and 9/10 on Qwen3-4B (the
remaining 4B difference is at a 0.0385-nat tie with both arms prefilling the same tokens, i.e. a question about
that path's determinism rather than about batch size). The cost is the full time-to-first-token of the
conversation on every turn instead of only the new tokens: on the 27B a follow-up goes from 672 ms to 4785 ms
after a ~1.6k-token conversation and from 676 ms to 12348 ms after ~5.4k tokens. It is off by default, and the
token stream of a single turn is unchanged either way.

This section covers the prefill half. The **decode** half — two requests decoding in the same step — is not
repaired by `--precise` and has no switch: see "Can a *batched* cell be repeated?" in
[determinism.md](determinism.md) for the measurements and the configuration that does reproduce
(`--parallel 1`).

