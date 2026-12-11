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
<!--
-->
# AMD Ryzen AI ONNX packs — image + Whisper sweep

Tools for the image-generation and Whisper half of `~/briefs/TAMDCOL.md`: AMD's public Hugging Face
collections ship four kinds of artifact, and only two of them can run on Linux at all. This directory is
how the rows were measured, with the traps that produced false results written next to the code that
avoids them.

| tool | what it does |
|---|---|
| `run_onnx_image.py` | runs one pack's `*.onnx` on the CPU EP with the repo's own preprocessing; prints load/infer, shapes and the box's load average |
| `run_whisper_onnx.py` | runs a Whisper pack's ONNX encoder+decoder pair, greedy decode, transcript, `RTF(compute)` vs `RTF(incl load)` |
| `sweep_family.py` | per-repo loop: free-space floor → minimal download (with `.onnx.data` sidecars) → run → write the `result:<repo>` row → delete |
| `check_packed_blob_layout.py` | where a 1.5-era pack's `*MatMulNBits_packed` blob keeps its scales: the subvolume reading (32 bf16 at +2,112 of each 2,176 B) against the per-68-byte-row reading, on the same bytes (engine#3862) |
| `sweep_oga_packs.py` | the OGA NPU (LLM) half: classify every pack from its **file list** (which file holds the weights), then `1bit npu-pack info`/`import` one downloaded pack at a time and record what the importer says |

## What AMD's packs contain (measured, 2026-11-08)

| family | contents | runs on Linux? |
|---|---|---|
| NPU SD 1.8.0 (`*-amdnpu`, 15) | diffusers layout + `replaced.onnx` **stubs**: the UNet is one `com.ryzenai::DynamicDispatch` node (13 nodes total), the VAE 5 nodes; `dd/*.fconst|.ctrlpkt|.super` | **no** — a plain ORT session refuses with `com.ryzenai:CastAvx(-1) is not a registered function/op`, and AMD's RyzenAI EP is Windows-only |
| NPU creativity 1.7 (`ryzenai-*`, 9) | **plain `ai.onnx`** (realesrgan 482 nodes/156 Conv/0 MatMul, sesr, psfrgan, hrnet-bg-seg); tiles variants add an ORT-VitisAI cache (`context.json` + `*.xmodel`) that is inert without that EP | **yes** (CPU EP) |
| Whisper NPU (7) | `ggml-<size>-encoder-vitisai.rai` + `*_encoder.onnx`/`encoder_model.onnx` + decoder ONNX | **yes** for the ONNX pair; the `.rai` needs the Windows-only runtime |
| NPU M1.0 SD (`*-medusa`, 9) | `.xar` + one `.meta` per static shape | untested — **HF-gated (manual)**, the box token has access to none |

Measured with these tools: `ryzenai-realesrgan` 5.03 s fp32 per 512²→2048² tile (round-trip PSNR 32.6 dB,
shuffled control 8.1); `realesrgan-512x512-tiles-amdnpu` via **AMD's own** `onnx_inference.py` 4.45 s/tile and
**PSNR 33.22 dB / corr 0.9922 against the repo's own reference pair**; `ryzenai-hrnet-bg-seg` mean IoU@0.5
0.669 on DUT-OMRON (40 images, GT from the repo's own downloader); `whisper-tiny`/`base`/`small`/`small-en`
exact transcripts on whisper.cpp's `jfk.wav` (dec 0.16 / 0.16 / 0.28 / 0.37 s per token).

## The four traps, each of which looked like a broken model

1. **Preprocessing is not uniform.** `realesrgan`/`sesr` take **0..255 fp32 with no `/255`**; `hrnet-bg-seg`
   takes `/255` + ImageNet mean/std; `psfrgan` takes `(x/255-0.5)/0.5`. Take it from the repo's own
   `onnx_runner.py:preprocess`. A `/255` on a 0..255 graph scored 18.6 dB for a model that is correct.
2. **Layouts differ.** Packs named `nhwc` (e.g. `sesr-m7`, `psfrgan` int8) declare `[1,H,W,3]` on both input
   and output. Detect from the graph; do not assume NCHW.
3. **A missing `.onnx.data` sidecar is a silent wrong answer.** `whisper-small.en`'s graphs are ~5 MB and
   ~3 MB stubs whose weights live in `<name>.onnx.data`; ORT opens the stub with zero weights and the decoder
   emits `endoftext` at step 1. `sweep_family.py` fetches the sidecar whenever the repo has one.
4. **The mel-bin count differs by export.** `whisper-large-v3`/`large-turbo` are exported with **128** mel bins,
   tiny/base/small/medium with **80**. A `whisper-tiny` feature extractor against a large-v3 graph is rejected by the
   graph — and in a sweep driver that surfaces as "no output line", not as a shape error. The runner reads the bin
   count from the encoder's declared input and picks the matching reference model.
5. **The tokenizer is not shipped, and `.en` vocabularies shift every style id by one**
   (`<|startoftranscript|>` 50257 vs 50258, `<|transcribe|>` 50358 vs 50359, `<|notimestamps|>` 50362 vs
   50363). Ids are derived from the chosen tokenizer's own vocab, never hard-coded.

And one about the *box*: a timing without the load average beside it is not evidence. The same 128² graph
timed 0.5 s, 1.6 s and 4.3 s at `load_avg` 81 on 32 cores, and one Whisper load took 236 s at `load_avg` ≈60.
Both runners print `load_avg` and mark a contended result.

## The OGA NPU (LLM) packs — the genre decides the row, and the file list decides the genre

`1bit npu-pack` reads an ONNX graph and the external data it points at. Which file holds the weights therefore decides
whether a pack is even a candidate, and the split is visible in the repo's file list, so most of the coverage question
costs no download at all (`--pattern`):

| genre | file list | what the importer does |
|---|---|---|
| `graph` | some `.onnx` + some `.onnx.data` | the genre measured to import |
| `graph-embedded` | `.onnx` with no external data | weights inside the graph, so there is nothing to fetch beside it |
| `bin-only` | no `.onnx`; `model.bin` / `<name>.pb.bin` | refused before a weight is read — "this importer does not read `model.bin`" (engine#1503) |
| `no-graph` | neither | not an LLM pack by this reader |

Two traps, both measured:

1. **A partial download is a false negative, at two levels.** Without the external data the planner refuses with "these
   weights are genuinely absent from the pack's external data"; without the pack's own `dd_metastate_*` files — its
   weights and programs, several GB for the 1.9 genre — the refusal is the *same* `lm_head.MatMulNBits.qweight.empty`,
   which then reads like a missing engine feature (the full pack imports fine: measured on
   `amd/Qwen3-1.7B_rai_1.9.0_npu`, `info` and `import` both rc=0). `--run` therefore downloads the whole repo and deletes
   it as soon as the row is read; `--pattern` never claims a verdict.
2. **The external data is not always `model.onnx.data`.** `model.onnx` beside `full.onnx.data` (1.7.1) and
   `eager-mm.onnx` beside `eager-mm.onnx.data` (1.9 phi-4) both occur, and ORT resolves the pair from the graph's own
   `location`, so the unit is "some `.onnx.data` exists", never "`model.onnx.data` exists". A `model.bin` beside the graph
   is the compiled program set, not evidence about the graph's weights either way.

```sh
# what every pack of a fleet is, from file lists only (no weights downloaded)
tools/amd-rai-sweep/sweep_oga_packs.py --pattern 'amd/*_rai_1.9.0_npu' --rows ~/.cache/oga/rows.tsv

# the same, ordered by whether this box can serve the pack at all: servable shapes first, the rest marked
# `no kernel set on this box` -- one `config.json` per pack (1 KiB), no weights (engine#3860)
tools/amd-rai-sweep/sweep_oga_packs.py --pattern 'amd/*_rai_1.9.0_npu' \
    --kernels /opt/1bit-package/1bit/npu/kernels --rows ~/.cache/oga/rows.tsv

# one pack, for real: info + an import into a scratch dir from the whole pack (~/.cache/oga-packs, then deleted)
tools/amd-rai-sweep/sweep_oga_packs.py --binary build/1bit \
    --run amd/Qwen3-1.7B_rai_1.9.0_npu --rows ~/.cache/oga/rows.tsv
```

**`--run` imports on the CPU and says nothing about serving.** Serving a pack needs an unlimited `RLIMIT_MEMLOCK`
(the runtime maps its device heap `MAP_LOCKED`); from a session without it, every start fails at context open with
`npu runtime: memory error (code 204)` — a known-good container included. See
[docs/npu.md](../../docs/npu.md), "Serving a pack directly".
### Serve-ability is a geometry question, so it comes before the download

A pack imports into a model-generic container; the forward then opens one kernel set per design, and a box ships
only the shapes it was built for. Ordered by size, the 1.9 sweep of engine#3860 walked the six **smallest** packs
first and every one of them was a shape the build had no set for — 19 of its 22 refusals were exactly that, each
one paid for with a multi-GiB download whose importer had already succeeded.

`--kernels <dir>` reads the kernel-set directory names (`<hidden>x<intermediate>x<heads>x<kv_heads>`, a `-<variant>`
suffix is the same geometry) and each pack's `config.json` — or its `genai_config.json` when `config.json` is the
2-byte `{}` a 1.7.1 pack ships — alone, fills the `shape` and `kernel` columns, and puts the packs whose geometry has
a set first — `yes`, then `unknown` (a config it could not read, or one that names a set but not the MLP width), then
`no`. The whole 154-pack 1.9 + 1.8 + 1.7.1 set costs one metadata request and one or two ~1 KiB files per pack:
measured at 13 s for the 42-pack 1.9 fleet, against ~2-5 GiB per pack for the same answer the slow way.

When `genai_config.json` is all a pack has, three of the four numbers are there and `intermediate_size` is not. That is
still enough for a sound verdict: a set needs the exact hidden/heads/kv triple, so three numbers that name no set are a
`no` (this is every one of the 62 1.7.1 packs), and three that do name one are an honest `unknown`.

**It filters, it does not promise.** A `kernel=yes` row still has to be imported before anything is claimed: the
1.9 `Qwen3-VL-4B-Instruct` pack has a text-tower geometry this box has a set for and no `dd_metastate_*` at all
(an ONNX VLM bundle, not a pack by the importer's definition), so the row carries `token_fconst=no` beside `yes`.

**And `kernel=no` is not a verdict either, for one genre.** Measured on the 1.8 packs: the importer writes a
**q4nx-1 device form** for the Qwen3 packs (`Qwen3-1.7B_rai_1.8.0_npu_4K`, `Qwen3-4B_..._4K`) and says so itself —
*"serves it as it is, with no kernel set and no `<container>/npu` directory"* — while the non-Qwen3 packs
(`Qwen2.5-0.5B-Instruct_rai_1.8.0_npu_4K`, `Llama-3.2-1B-Instruct_rai_1.8.0_npu_4K`) land in the q4nx-2 model-generic
container. But the container is not the whole story: serving those same device-form packs, the log still says
*"on the private route dx: dense Qwen3 on the dx kernels … (`/opt/1bit-package/1bit/npu/kernels/2048x6144x16x8`)"*,
so a set for the geometry is still what the route selects. `kernel` stays a gate until a device-form pack whose
shape has **no** set is measured; what a `yes` does mean is that the geometry is one this build can open.

## Usage

```sh
# one repo, writing into the board's cache (tools/amd-rai-board.py renders it)
tools/amd-rai-sweep/sweep_family.py whisper amd/whisper-small-en-onnx-npu \
    --cache ~/briefs/.amd-rai-cache.json --rows ~/briefs/pi-demo-amdcol-rows.json

# the image family needs a test image of the pack's own static size
tools/amd-rai-sweep/sweep_family.py image amd/sesr-m7-512x512-tiles-amdnpu --src=512.png \
    --cache ~/briefs/.amd-rai-cache.json
```

Requires `onnxruntime` (CPU), `numpy`, `pillow` and, for Whisper, `transformers` (its feature extractor and
tokenizer only — no torch), plus `huggingface_hub` for `sweep_oga_packs.py` (it reads file lists and downloads the
packs). One download at a time; the driver refuses to start below 150 GB free.

A `--run` row records the pack's `rev`: the commit is resolved and pinned before the download, because a row that
cannot name its revision stops meaning anything when the pack is re-uploaded under the same name.
