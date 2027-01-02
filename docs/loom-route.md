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

# The Loom GPU route

`1bit serve` can serve a `.gguf` on the GPU through **loom-serve** (AMD's Loom programs on the HRX
runtime, the `hrx-loom` package) instead of the llama.cpp fork's `llama-server`. Which one serves a
model is decided per model by a route table, `config/loom-routes.json`:

- a model with an entry is served by `loom-serve`, with the entry's Loom card;
- every other model takes the llama.cpp route exactly as before (the fallback).

### The route order, and `--route-order`

The one binary tries every route on the box in one priority order (owner 12-12, `briefs/ONE-BINARY-WHOLE-BOX.md`):
**Loom, then HIP through HRX, Vulkan, CUDA, Metal and CPU**. With `--route-order`,
a Linux package that ships `libggml-hrx.so` beside the executable ranks HIP only when
the module registers an HRX device. A build with a separate HRX server and no local
module keeps the server check. Include CPU as the fallback in every explicit order.

Explicit selection and automatic selection have separate requirements. To request Vulkan
with `--device vulkan`, install the matching module and Vulkan driver. CUDA needs the CUDA
module and an NVIDIA device. The diagnostic distinguishes a missing module from one that
registered no device. The default order also checks for a measured device family on that
platform. The Linux measurements below cover Intel Arc through Vulkan and NVIDIA through CUDA.

**Windows x64.** The RC2 ZIP includes the engine and Vulkan DLLs. Keep the extracted files
together. With a working driver, request `--device vulkan` explicitly. Automatic selection
uses the CPU until Windows has its own qualifying result.

Metal (P5, route 5) is the same shape on macOS: a build with `-DONEBIT_LLAMA_METAL_DL=ON` puts `libggml-metal.so`
beside `1bit`, and `--device metal` (or `--route-order metal,cpu`) starts this binary as an in-process `llama-serve`
child with every layer on the GPU (`_NSGetExecutablePath` finds the binary; macOS has no `/proc/self/exe`). **Apple
M-series GPUs take the Metal route by default** (engine#3883): the route is earned per device family like Vulkan's,
and the row is an Apple M4 (macOS 27.3.1, fork 16f800115, llama-perplexity 16 x 512-token chunks of the engine docs,
same top-1 vs the CPU reference) on the same Qwen3-8B Q4_K_M file as the Intel Arc row: **95.44 +/- 0.33 %** (mean
KLD 0.0079, PPL ratio 0.9956), with llama-bench tg128 20.82 tok/s against 14.90 on the CPU (pp512 228.67 vs 58.73).
Qwen3-0.6B Q8_0 measured 97.53 % (KLD 0.0017); a Q4_K_M requantized from that 0.6B Q8_0 measured 93.55 %, so the
small model is the weaker case. When the module registers a device whose description starts `Apple M`, `--device
auto` serves a GGUF on it and says so:

```
1bit serve: device auto -> metal (Apple M4: the Metal route is earned for Apple M-series, engine#3883)
```

Only the M4 was on the measuring box; other M generations match the same family string.

**NVIDIA GPUs take the CUDA route by default** (engine#3883 P4) in a Linux build with `-DONEBIT_LLAMA_CUDA_DL=ON`
(`libggml-cuda.so` beside `1bit`; the release drop does not carry it). The row is an RTX PRO 6000 Blackwell (sm_120,
CUDA 13.2, fork 16f800115) on the same Qwen3-8B Q4_K_M file and docs text: **95.96 +/- 0.31 %** same top-1 against
the CPU reference (mean KLD 0.0045, PPL ratio 0.9952), llama-bench tg128 232.3 tok/s against 50.9 on the CPU (pp512
12,565 vs 300); Qwen3-1.7B Q8_0 measured 97.43 %. When the module registers a device whose description contains
`NVIDIA` and HRX registers none, `--device auto` serves a GGUF on it, after an earned Vulkan device:

```
1bit serve: device auto -> cuda (NVIDIA RTX PRO 6000 Blackwell Server Edition: the CUDA route is earned for NVIDIA,
            engine#3883; this build has no HRX server)
```

Only the Blackwell card was on the measuring box; every NVIDIA device matches the family string.

The Vulkan, CUDA and Metal routes all serve through the in-process `llama-serve`, which takes `--model`, `--ctx-size`,
`--alias` and `--reasoning-budget` only. A request that needs more -- `--mmproj`, `--mtp`, `--dflash`, `--parallel`
above 1, a role (`--embedding`/`--reranking`), `--ple`/`--ple-sidecar`, `--lora`, the MoE streaming flags,
`--flash-attn`, `--ctk`/`--ctv` or `--recipes` -- is refused by name on an explicit `--device vulkan|cuda|metal` (or an
explicit `--route-order` that picks one), and the earned `auto` switches keep the previous device and say why:

```
1bit serve: device auto stays cpu: --mmproj is not served by the metal arm yet
```

`--route-order loom,hip,vulkan,cuda,cpu` restates the order (with `--device auto`), so one binary can measure one
route against another; the order before it is unchanged when the flag is absent. Serve prints the winner and
every route it skipped, with the reason, on one line:

```
1bit serve: route order loom,hip,vulkan,cuda,cpu -> loom
1bit serve: route order loom,hip,vulkan,cuda,cpu -> cpu (skipped loom: no usable Loom route matches this model,
             hip: no HRX server or registered HRX device (ONEBIT_HRX, P2),
             vulkan: the Vulkan route is not earned for default traffic on this device (the measured row
             covers Intel Arc only, engine#4980; name it explicitly with --device vulkan to select it),
             cuda: no ggml-cuda module beside the binary (build with -DONEBIT_LLAMA_CUDA_DL=ON, P4))
```

**On Linux, Intel Arc GPUs can take the Vulkan route by default** (engine#4980). The Vulkan route is earned per device family by
a measured row, and the one row so far is an Intel Arc B580 on Mesa's ANV driver: Qwen3-8B Q4_K_M decodes at 67.0
tok/s (CPU 6.3, OpenVINO GPU 39.4) with 96.40 % same top-1 against the CPU reference. So when the `libggml-vulkan.so`
module beside `1bit` registers a device whose description contains `Intel(R) Arc`, `--device auto` serves a GGUF on
it -- unless HRX registered a device, since HIP ranks above Vulkan -- and serve says so on one line:

```
1bit serve: device auto -> vulkan (Intel(R) Arc(tm) B580 Graphics (BMG G21): the Vulkan route is earned for Intel
            Arc, engine#4980; this build has no HRX server)
```

Other Vulkan devices, including Radeon, NVIDIA and llvmpipe, require explicit selection.
The Linux RC2 package includes `libggml-vulkan.so` beside `1bit`. The host supplies the Vulkan
loader and driver. For a source build, use `-DONEBIT_LLAMA_VULKAN_DL=ON`.

On an Intel Arc host using RC2, use `--device auto` or `--device vulkan`. In that package
`--route-order auto` can select the bundled HRX server even when it has no AMD device.
A ranked order of `vulkan,cpu` avoids that path.

`GET /v1/route` reports the same decision as data, so a client does not read stderr to find out which route served
a model — the winner, the order asked for, every route skipped before it with its reason, and what the box can run:

```json
{"kind":"cpu","requested":"loom,cpu","order":["loom","cpu"],
 "skipped":[{"kind":"loom","why":"no usable Loom route matches this model"}],
 "why":"cpu (skipped loom: no usable Loom route matches this model)",
 "available":{"cpu":true,"hip":false,"loom":false,"vulkan":false}}
```

`requested` is `default` and `kind` is `null` when `--route-order` was not given: serve then chose a device
without ranking it (`--device`/`--laya`), and there is no decision to report as data. `available` is still
answered (it is computed either way); `order` and `skipped` are empty, and `note` names the switch that would rank it.

Measured on strixhalo (12-12, Qwen3-0.6B-Q4_K_M, 200 tokens at temperature 0, three runs each, the median):

| `--route-order` | route | seconds | tok/s |
| --- | --- | --- | --- |
| `loom,hip,vulkan,cpu` | loom | 1.26 | 159 |
| `cpu` | cpu (llama-server) | 1.88 | 106 |

The shipped table holds only models that passed the gate below (each entry's `gate` links its rows):

| entry | card (published) | gate |
|---|---|---|
| `qwen2.5-coder-1.5b-instruct-q4_k_m` | [1bit-MONSTER/Qwen2.5-Coder-1.5B-Instruct-GGUF-loom](https://huggingface.co/1bit-MONSTER/Qwen2.5-Coder-1.5B-Instruct-GGUF-loom) | engine#3158 |
| `qwen2.5-coder-7b-instruct-q4_k_m` | [1bit-MONSTER/Qwen2.5-Coder-7B-Instruct-GGUF-loom](https://huggingface.co/1bit-MONSTER/Qwen2.5-Coder-7B-Instruct-GGUF-loom) | engine#3158 |
| `qwen38-27b-ud-q4-k-xl` | [loom-fun/unsloth-Qwen3.8-27B-UD-Q4_K_XL](https://huggingface.co/loom-fun/unsloth-Qwen3.8-27B-UD-Q4_K_XL) @ `3e43d41d` | engine#3158 |
| `qwen3-0.6b-q4_k_m` | [loom-fun/unsloth-Qwen3-0.6B-loom](https://huggingface.co/loom-fun/unsloth-Qwen3-0.6B-loom) @ `564d578f` | engine#3158 |
| `qwen3-4b-q4_k_m` | [1bit-MONSTER/Qwen3-4B-GGUF-loom](https://huggingface.co/1bit-MONSTER/Qwen3-4B-GGUF-loom) @ `c6e13152` | engine#3158 |
| `qwen3-4b-instruct-2507-q4_k_m` | [loom-fun/unsloth-Qwen3-4B-Instruct-2507-loom](https://huggingface.co/loom-fun/unsloth-Qwen3-4B-Instruct-2507-loom) @ `d0df214d` | engine#3158 |
| `qwen3.5-4b-ud-q4_k_xl` | [1bit-MONSTER/Qwen3.5-4B-GGUF-loom](https://huggingface.co/1bit-MONSTER/Qwen3.5-4B-GGUF-loom) @ `96c2f2f7` | engine#3158 |
| `qwen3-8b-q4_k_m` | [loom-fun/unsloth-Qwen3-8B-loom](https://huggingface.co/loom-fun/unsloth-Qwen3-8B-loom) @ `35d393f3` | engine#3158 |
| `inkling-2-mini-ud-q4_k_xl` | [1bit-MONSTER/Inkling-2-Mini-NVFP4-MXFP8-loom](https://huggingface.co/1bit-MONSTER/Inkling-2-Mini-NVFP4-MXFP8-loom) @ `d5c97f95` | engine#3158 (issuecomment-7216723223; no fallback arm: Loom vs the CPU arbiter). Our re-card of loom-fun's r8 `4e018e88` for unsloth's mainline GGUF, with layers 20-23's routed experts read as published (MXFP8) on native NVFP4/MXFP8 kernels (engine#3333); Apache-2.0 |
| `qwen3-vl-8b-instruct-q4_k_m` | [1bit-MONSTER/qwen3-vl-8b-instruct-loom](https://huggingface.co/1bit-MONSTER/qwen3-vl-8b-instruct-loom) @ `47792776` | engine#3158 (issuecomment-7447072878; port gate engine#3741 batch 1) |
| `qwen3.5-9b-ud-q4_k_xl` | [1bit-MONSTER/qwen3.5-9b-loom](https://huggingface.co/1bit-MONSTER/qwen3.5-9b-loom) @ `485a89df` | engine#3158 (issuecomment-7448524743; port gate engine#3741 batch 1) |
| `xhtoken-spark-x2.5-4b` | [loom-draft/XHToken-Spark-X2.5-4B-loom](https://huggingface.co/loom-draft/XHToken-Spark-X2.5-4B-loom) @ `80c55f6b` | engine#3840 batch 1 (community card) |
| `bartowski-mellum2.1-12b-a2.5b-thinking` | [loom-draft/bartowski-Mellum2.1-12B-A2.5B-Thinking-loom](https://huggingface.co/loom-draft/bartowski-Mellum2.1-12B-A2.5B-Thinking-loom) @ `bf03e35d` | engine#3840 batch 1 (community card) |
| `bartowski-phi-3.5-mini-instruct` | [loom-draft/bartowski-Phi-3.5-mini-instruct-loom](https://huggingface.co/loom-draft/bartowski-Phi-3.5-mini-instruct-loom) @ `e539ce6a` | engine#3840 batch 1 (community card) |
| `bartowski-qwen2.5-0.5b-instruct` | [loom-draft/bartowski-Qwen2.5-0.5B-Instruct-loom](https://huggingface.co/loom-draft/bartowski-Qwen2.5-0.5B-Instruct-loom) @ `e1cefa48` | engine#3840 batch 1 (community card) |
| `bartowski-granite-3.1-1b-a400m-instruct` | [loom-draft/bartowski-granite-3.1-1b-a400m-instruct-loom](https://huggingface.co/loom-draft/bartowski-granite-3.1-1b-a400m-instruct-loom) @ `d14333dd` | engine#3840 batch 1 (community card) |
| `ggml-org-qwen3-1.7b` | [loom-draft/ggml-org-Qwen3-1.7B-loom](https://huggingface.co/loom-draft/ggml-org-Qwen3-1.7B-loom) @ `2fec5040` | engine#3840 batch 1 (community card) |
| `ggml-org-smollm3-3b` | [loom-draft/ggml-org-SmolLM3-3B-loom](https://huggingface.co/loom-draft/ggml-org-SmolLM3-3B-loom) @ `8a8fe469` | engine#3840 batch 1 (community card) |
| `unsloth-qwen3-vl-4b-instruct` | [loom-draft/unsloth-Qwen3-VL-4B-Instruct-loom](https://huggingface.co/loom-draft/unsloth-Qwen3-VL-4B-Instruct-loom) @ `a2515a25` | engine#3840 batch 1 (community card) |
| `unsloth-qwen3.5-0.8b` | [loom-draft/unsloth-Qwen3.5-0.8B-loom](https://huggingface.co/loom-draft/unsloth-Qwen3.5-0.8B-loom) @ `cdf4d8f1` | engine#3840 batch 1 (community card) |
| `loom-fun-qwen4-35b-a3b-ud-q4_k_xl` | [1bit-MONSTER/Qwen4-35B-A3B-UD-Q4_K_XL-loom](https://huggingface.co/1bit-MONSTER/Qwen4-35B-A3B-UD-Q4_K_XL-loom) @ `f47a7999` (re-host of loom-fun @ `facdd82c`, checkpoint moved to unsloth @ `252c8a4e`) | engine#4018 (re-gate on the new MTP head: gates.sh quick 8/8, decode 79.2 vs llama.cpp 41.1 tok/s; earlier gate engine#3840 on the 85a51187 bytes, confident-token top-1 99.04 % vs F32) |

An entry takes effect only where its card is installed (below) and `loom-serve` is available. Every engine package
ships it: the release tarball and the .deb/.rpm/pacman packages carry `loom/` beside `1bit` (`loom-serve` with its two
libraries, and `loom-fetch` with its pinned Python stack in `loom/python/`, run on the system `python3` >= 3.12 with
no system Python package; `scripts/stage-loom-tools.sh`, pins in `config/loom.config` and `config/loom-tools.config`),
and 1bit OS carries the same set at `/opt/1bit-package/loom`. serve takes `--loom-serve PATH` / `ONEBIT_LOOM_SERVE`,
else `<dir of 1bit>/loom/loom-serve`, else `<dir of 1bit>/../loom/loom-serve`, else PATH, and the `loom-fetch`
beside that `loom-serve` unless `ONEBIT_LOOM_FETCH` names one. Without the card the entry is skipped, with one line naming why, and
the model keeps the llama.cpp route. Exception (engine#3877): when the card is not installed under `<cards>/<card>`
and it is a community package whose registry entry passed the gate for this route (`gate-pass`, `gate.route` = the
route id, the route's checkpoint bytes, an unflagged licence; "Community packages" below), serve installs it on first
use into `<cards>/community/<owner>__<name>@<rev12>`, at the entry's pinned (gated) commit, with the same loom-fetch
call and whole-card verification as the opt-in path, and labels it `"route": "gated"` with `"source": "community"`.
No weights are downloaded: the checkpoint is the user's file, companions come with the user's own HF login. A failed
fetch or verification is one line and the llama.cpp route; `--no-fetch` or `HF_HUB_OFFLINE=1` never fetches (the
route is skipped with one line until the card is installed); a flagged licence is never installed without the opt-in.
So the packages (.deb/.rpm/pacman/tar), which carry no cards, serve these routes too. To install a card where serve
looks for it:

```sh
loom-fetch huggingface:1bit-MONSTER/Qwen2.5-Coder-7B-Instruct-GGUF-loom:chat --materialize=copy \
  --output ~/.cache/1bit/loom-cards/Qwen2.5-Coder-7B-Instruct-GGUF-loom
```

loom-fetch caches under `HF_HOME`. When neither `HF_HOME` nor `HF_HUB_CACHE` is set and the default cache
(`$XDG_CACHE_HOME/huggingface`, else `~/.cache/huggingface`, or its `hub/`) is not writable by the user, as with one left
root-owned by a `sudo` run, serve says so in one line and gives loom-fetch `HF_HOME=<cards>/community/.hf-home`
(mode 0700) instead. If the user's login token is in that default cache (`hf auth login`) and `HF_TOKEN_PATH` is unset,
serve also passes `HF_TOKEN_PATH=<default cache>/token`, so the fetch keeps the login; the token is not copied. An
`HF_HOME`, `HF_HUB_CACHE` or `HF_TOKEN_PATH` the user set is always kept.

`tools/loom_cards.py --check` (CI) refuses an entry whose `gguf_sha256` + `gguf_size` is not a file
`models/pins.json` pins, and `loom_route_test` checks the compiled-in table parses with every entry pinned and gated.

## The table

```json
{
 "routes": [
  {
   "id": "qwen3-0.6b-q4_k_m",
   "match": {"gguf_sha256": "<64 hex>", "gguf_size": 396705472, "model": ["Qwen3-0.6B-Q4_K_M"]},
   "card": "unsloth-Qwen3-0.6B-loom",
   "preset": "chat",
   "device": "amdgpu://",
   "args": ["--memory_bytes=8000000000"],
   "env": {},
   "gate": "<link to the issue that holds the gate table>"
  }
 ]
}
```

- `match`: every key given must hold. `model` compares with serve's model id (`--alias`) and the file
  name; `gguf_sha256` + `gguf_size` name the exact checkpoint the gate measured. The size is compared
  first, so a file of another size is never hashed; an empty table never reads the model.
  `model` must list the names the checkpoint is really served under: the file's stem (a split GGUF is served by its
  first shard, so `<name>-00001-of-0000N`) and Lemonade's catalogue name (passed as the alias). `loom_route_test`
  runs every shipped entry through serve's matcher with those names and no `--alias` (engine#3881 review).
  A file of an entry's size served under another name with no `--alias` (a renamed download) misses that entry, and
  serve says which entry and which `--alias` takes it, in one line, instead of falling back in silence (engine#3905).
  A verified sha256 is cached (engine#3619), so a second load of the same unchanged file does not hash it
  again (a 17.66 GB GGUF took 124-170 s per load). The key is the file's device, inode, size, `mtime_ns` and
  `ctime_ns`, and any change to one of them means a new hash: a rewrite, a `touch`, a file renamed over it, a copy.
  `ctime` is the field that makes it safe. A same-size rewrite in place with its mtime put back (`rsync -t
  --inplace`, `cp -p` onto the file, `touch -d`) keeps the other four, but the kernel moves `ctime` on every change and
  userspace cannot set it back. A `chmod` or `chown` of the file costs one re-hash. On vfat/exfat (coarse timestamps)
  nothing is cached. The cache lives in
  `ONEBIT_LOOM_SHA_CACHE` (set but empty turns it off, so every load is hashed), else `$XDG_STATE_HOME/1bit/loom-route-sha`, else
  `~/.local/state/1bit/loom-route-sha`. It is one 0600 record per file in a 0700 directory, written atomically. A
  record or directory that is not this user's, is group/other-writable or is a symlink is ignored, so the file is
  hashed as before. A hit logs `sha256 of ... (cached, verified <UTC time>)`.
- `card`: a fetched Loom package (`loom-fetch`), as a `model.json` or the directory that holds it. A
  relative path resolves under `--loom-cards DIR`, `ONEBIT_LOOM_CARDS`, else `~/.cache/1bit/loom-cards`. Where the
  card came from is not part of the entry: see [Card sources](#card-sources).
- `preset`: required. Passed as `--preset=`. `loom-serve` refuses a card with several presets unless one
  is named ("select a preset explicitly (N choices)"), and most cards have several (55 of the 59 loom-fun
  cards on 21 Nov); the gate measured one preset, so the entry names it.
- `device`, `args`, `env`: passed to `loom-serve` (`--device=`, as written, and its environment; a
  variable the user set wins). One exception: an `amdgpu://` device gets `code_publication_timeout_ms=600000`
  added unless its URI already sets a deadline (`loom_device_uri`, engine#3746). The device's default is 60 s,
  loom-serve 0.3.0 publishes cold on every start, and a cold vision publish past 60 s fails the device: a 503, or
  loom-serve exits. A second one, on a host whose amdgpu runs with `cwsr_enable=0` (the shipped default,
  KNOWN-ISSUES #315): the device also gets `queue_count=1` unless its URI names its own. With CWSR off and the
  default four queues, a cold publish (the vision program, on the first image) never retires once another process
  has run GPU work while loom-serve was up, even after that process exits: every image request then answers 503
  "image component is unavailable" (engine#3746: 0 of 6 images at the default, 6 of 6 at `queue_count=1`;
  single-stream decode and prefill unchanged).
- `gate`: required. Where the result that admitted the model is recorded.

`--loom-routes FILE` replaces the built-in table, `--loom-serve PATH` (or `ONEBIT_LOOM_SERVE`) names the
server binary, and `--no-loom` (or `ONEBIT_NO_LOOM=1`) keeps every model on the llama.cpp route.

The table is consulted only for the GPU route (`--device auto` or `hrx`). An entry is skipped, with one
line naming why, when the load asks for something only the llama.cpp route has (`--mtp`, `--dflash`,
`--mmproj`, `--moe-slots`, a role, `--embed`/`--rerank`, `--pm`, `--laya`) or when its card cannot be
read. `--ctx-size`, `-fa`, `--parallel` and the draft-length options are not applied on the Loom route:
the card sets context, rows and drafting.

### Inkling-2-Mini off the Loom route

The Loom card above is the Inkling-2-Mini route: DSpark drafting (`draft_depth` 3, the knee: depths 4-5 lose
15-25 % on short and code, engine#3728) and native NVFP4/MXFP8 expert prefill (~2,000 tok/s at 19k tokens). It is
**text only**: the pinned card (`os/v3/puppy/loom-cards.pin`) has no image component, and `1bit serve` sends a load
with a projector (`--mmproj`, which Lemonade passes for a vision entry) to the llama.cpp route (`loom_blocker` in
`app/serve.cpp`), which cannot encode `inkling2v` either (below). So **Inkling-2-Mini has no image input on either
path today**; it needs a vision Loom card and a `loom_blocker` that lets a card with an image component take the
projector itself. On the llama.cpp path - `--device cpu`, or a box without the card - the same GGUF serves with these limits,
by decision rather than as open bugs (the fallback is frozen, GPU direction 2026-11-21):

- **No image input** (engine#3726): `clip.cpp` has no `inkling2v` projector. A request with an image gets an error
  ("image input is not supported"), never a silent text-only answer; an `inkling2v` mmproj is refused at load.
- **Drafting is DFlash2, not DSpark** (engine#3725): the published Inkling DSpark drafters use a joint-projection
  layout the llama.cpp DSpark graph does not implement. `incoai/Inkling-2-Mini-DFlash2` drafts there instead
  (`--dflash`; acceptance 36-57 % greedy, engine#3764).
- **Routed experts prefill on the CPU** (engine#3710): there is no HRX NVFP4 `MUL_MAT_ID` for them on this path.
  Prefill runs at tens of tok/s (44 tok/s at 1.9k tokens), so use the Loom route for long prompts.
- **Attention is on HRX at `-fa 0` only** (engine#3709): under `GGML_HRX_STRICT=1` the decode graph's MUL_MAT and SOFT_MAX
  are claimed at `-fa 0` (242 of 12,370 nodes off HRX, all of them MUL_MAT_ID/FILL/CPY/GET_ROWS). Inkling cannot use flash
  attention (its per-head `kq_b` bias), so `-fa 1` still runs the non-FA path, with an f16 mask the sink softmax does not
  take and a transposed-V CONT: 48 SOFT_MAX + 48 CONT stay on the CPU there (338 off). llama-server's own default,
  `-fa auto`, resolves to **on** for Inkling (its graph has no FA node for the auto probe to reject), so `1bit serve`
  passes `-fa off` itself for an `inkling2`/`inkling2_loop` model when you give no `-fa` (`app/fa_default.h`); a
  `-fa` you pass wins.

## Card map

`config/loom-cards.json` lists every onebit model in the shipped Lemonade catalogue with its
[loom-fun](https://huggingface.co/loom-fun) Loom card (by Jeremy Fowers and Daniel Holanda), pinned at
the card repository's commit, or `none`. It is data, not routing: a model enters the route table above
only after it passed the gate. `match` says how close the card is:

- `exact`: the card's checkpoint (its `model.json.lock`: repository, revision, sha256) is byte-identical
  to the file our catalogue serves (`models/pins.json`), so the card runs our weights unchanged;
- `same-model`: same upstream model from another GGUF (other packager or quant). Not gateable as it
  stands: a gate row is valid only on the bytes we ship (engine#3158), so the card is first rebuilt or
  pointed at our pinned checkpoint, and the gate row is run on that card;
- `none`: no card; `arch`, `nearest` and `gap` say what a port needs (engine#3156) — and, for an
  architecture the public port starter cannot express (deepseek2/MLA today), that the port path is the
  Loom kernel kit ([1bit-MONSTER/loom-kernels](https://github.com/1bit-MONSTER/loom-kernels); [KNOWN-ISSUES.md](../KNOWN-ISSUES.md), engine#3221);
- `npu`: NPU entries, which never take the GPU route.

Each entry keeps the card's licence (the Loom programs) and the weights' licence apart; the weights
licence is read from the weights repository at our pinned commit, never taken from a sibling model.
Rebuild with `tools/loom_cards.py --build` from freshly fetched card locks; CI runs `--check`
(offline: every `exact` claim against `models/pins.json`) and `--self-test`.

## Community packages

`registry/loom-community.json` is every Loom package published on Hugging Face that the pinned `hrx-loom`
(`config/loom.config` `version=`) can load on gfx1151, imported by `tools/loom_community.py` instead of by hand.
The card map above starts from our catalogue and looks for a card; this file starts from the cards. Sources:
[loom-fun](https://huggingface.co/loom-fun), its `loom-fun-staging` and `loom-draft` orgs, loom-fun's public
members' own repos, and any repo tagged `loom-serve` or `hrx-loom`.

- **Import.** `--fetch DIR` lists the repos (public HF API, no token) and fetches only each package's
  `model.json`, `model.json.lock`, `llm_config.json` and `info.json` at its current commit (no weights), then hashes
  every repo file `model.json` names (programs, their data, tokenizers), streamed, unless the lock or the previous
  registry at the same commit already pins it, and asks the HF API whether each checkpoint repo is gated;
  `--build DIR` keeps a package only when it is a full Loom package whose lock has a sha256 for every file, its
  `llm_config.json` pins an SDK the pinned hrx-loom is recorded to load (`LOADS` in the tool: 0.3.0 loads 0.2.0-built
  cards, as the shipped Qwen2.5-Coder, Qwen3-4B, Qwen3.5-4B and Inkling-2-Mini routes do; or, unpinned, the card
  measured on one), it targets `strix-halo`, and
  its checkpoint (and drafter, if any) is an HF repo pinned at a commit. Each entry is `source: community`, pinned at
  the package commit, at the checkpoint's sha256 + size, at its drafter's commit + sha256 + size, with every file of
  the package's lock (`lock`: origin, sha256, size), every repo file the installed card holds (`card_files`: path,
  sha256, size), the canonical sha256 of `model.json` and `model.json.lock` as loom-fetch installs them for the preset
  (`card_json`), and the card's recorded numbers (`evidence`, as the card states them, not
  measured here). Everything else is listed under `excluded` with its reason. The daily census workflow runs it.
- **Gate status.** `untested` on import; `gate-pass` when a route in the table above serves the card's checkpoint
  and the entry is the repo and commit `os/v3/puppy/loom-cards.pin` pins for the route's card (the gated revision),
  or a batch recorded a pass for that exact commit; `gate-fail` when a batch recorded a
  fail. When upstream republishes a routed card, the entry stays pinned at the gated commit (built from that commit's
  metadata, with its gate record and measurements) and names the new commit as `current`: "routed at <rev>; current
  <rev> untested" (engine#3890). The new commit is never `gate-pass` until it is gated and the pin moves; `--check`
  refuses a route whose gate-pass entry is not the pinned repo and commit. A flagged-licence package that passed stays `untested` with the batch `link` and a `note` ("passed the gate; flagged licence, opt-in only by owner rule"): servable only behind the opt-in below, never a default route. A rebuild keeps a result only while the package commit is unchanged, so a republished card is `untested`
  again. Entries are gated in batches as engine#3741 does: one box-hold ticket per model, `gates.sh` against the
  llama.cpp reference, then one PR that adds the passing models to `config/loom-routes.json` (the route stays the
  only thing that changes serving) and writes each result into this file.
- **Licences.** `licence.card` is the package repo's licence (the Loom programs), `licence.weights` the model's
  (the card's `info.json`, else the checkpoint repo's card at the pinned commit), `licence.link` where it is stated,
  `licence.noncommercial` for non-commercial terms (CC-BY-NC, research-only, PolyForm Strict, Mistral MRL). A licence
  outside the permissive list, or none stated, is flagged in `licence.flag`. A flagged entry is never a default
  route: `--check` refuses it at `gate-pass`, and a route to it, without `licence.owner_ack`. Packages that ship in a
  payload are attributed in NOTICE like the loom-fun cards.
- **Untested cards, behind the user's opt-in** (owner, 12-05). `1bit serve --allow-untested` (every entry), or
  `--allow-untested=ID[,ID]` (named entries, checkpoint files or served model names: a per-model setting), or
  `ONEBIT_LOOM_ALLOW_UNTESTED`, lets serve take an `untested` entry whose checkpoint is the loaded `.gguf` (size, then
  sha256). Without it nothing changes: the llama.cpp route, and one line when an entry has the file's size (no hash).
  The rules, in order:
  1. A flagged licence is shown by name and link (an unstated one as "licence not stated by the publisher"; a
     non-commercial one with its own "NON-COMMERCIAL USE ONLY" line), and the user accepts each distinct licence
     once on the machine: `1bit models accept-licence <licence | OWNER/REPO>`, stored in `ONEBIT_LICENCE_STORE`, else
     `$XDG_CONFIG_HOME/1bit/accepted-licences.json`, else `~/.config/1bit/accepted-licences.json`. Until then the card
     is neither fetched nor served. A licence with no name of its own (none stated, a bare `other`) is accepted per
     checkpoint repository (`unstated:<repo>`, `other:<repo>`): one acceptance never covers another publisher's terms.
  2. First use fetches the card into `<cards>/community/<owner>__<name>@<rev12>` with
     `loom-fetch huggingface:REPO:PRESET@REVISION` (`ONEBIT_LOOM_FETCH`, else beside loom-serve, else on PATH). The
     checkpoint origin points at the user's own file (a link in `<cards>/community/.origin/`; a registry file name
     with `..` or an absolute path is refused before anything is written), so its weights are never downloaded; companions (a drafter, a
     projector) come through loom-fetch with the user's own Hugging Face login. A gated repository needs that login
     (`hf auth login`); 1bit never proxies or mirrors weights.
  3. The whole card directory is checked against the registry's pin of that commit, after the fetch and on every
     start (hashes cached by file identity, engine#3619): `model.json` and `model.json.lock` with loom-fetch's
     `document` origin undone (it must name this repo at this commit) have the pinned canonical sha256; every program,
     data file and tokenizer is a pinned card file, every parameter a locked origin the verified `model.json` places
     (the checkpoint included), each at its sha256 + size; none is missing and nothing else is there (loom-fetch's
     empty `.loom-fetch.lock` excepted; no link to a directory). The package lock alone does not cover `model.json` or
     the programs, which are what loom-serve runs (engine#3843 review). A mismatch is one line and the llama.cpp route;
     a fetch that does not verify is not installed.
  4. The served model is labelled: the log says `UNTESTED`, `/v1/models` carries `"loom": {"route": "untested",
     "card", "revision", "licence": {...}}`, and `/props` the same under `loom.route` (a gated route says
     `"route": "gated"`).

  `1bit models list [--json]` shows every entry's label (`gated`, `UNTESTED`), size and weights licence, and whether
  it is accepted here; `1bit models licences` lists the accepted ones.

  `1bit models plan [--select id[,id]] [--allow-untested] [--json] [--models-dir DIR] [--data-mb N] [--used-mb N]
  [--room-mb]` is the same facts as a decision (engine#3868, part 2: `app/models_plan.h`): it keeps a reserve for
  KV/cache/logs - the larger of 16 GiB and a quarter of the data partition (owner's call on #3868, 2026-12-05) -
  computes the room as data minus what is already on the machine minus that reserve, and selects the default set: the
  `gate-pass` entries whose licence is accepted, in registry order, while they fit. Anything it does not select says
  why (`does not fit`, `UNTESTED: opt in with --allow-untested`, `licence not accepted: 1bit models accept-licence X`,
  `not in this release's model list`), and a plan that cannot be produced exits 1 instead of printing a shorter one.
  `fits` means the plan puts something on the stick: a partition the reserve swallows whole selects nothing and exits
  1 with `the reserve alone is N MB of a M MB partition`, and so does a registry with no gated entry. The partition is
  measured with `statvfs` on `--models-dir` (`ONEBIT_MODELS_DIR`, default `/data/models`, its parent when the directory
  does not exist yet) unless `--data-mb`/`--used-mb` pass the numbers an image build is about to create - both must be
  digits only, anything else is a usage error (exit 2), and `--used-mb 0` is the empty-stick override: a *measured*
  `used` counts the filesystem's root-reserved blocks, so a fresh ext4 partition reports about 5 % before anything is
  written. Row sizes print decimal GB (`bytes/1e9`); every number the plan adds up is MiB. `--room-mb` prints just the
  room and exits 0 without consulting refusals, for a shell that has no JSON parser. `models_plan_unit` covers the
  arithmetic, the argument guard and every refusal without a machine.
- **Fallback.** Nothing here changes a model without a route: any `.gguf`, from any repository, still loads
  through the llama.cpp/HRX route exactly as before.

CI runs `tools/loom_community.py --check` (shape, pins, sdk = the pin, drafter, lock and card-file pins, plain
relative file names, gate links, licence rule; a route whose card is a registry package needs that package's `gate-pass` entry for this route: `gate.route` = the route id, the same checkpoint sha256 + size, and the route's gate record = `gate.link`, so an untested or `gate-fail` card never takes a route) and `--self-test`; `loom_route_unit` and `tests/loom_route.sh` (with
`tests/fake_loom_fetch.py`) cover the opt-in, the licence acceptance, the fetch and its verification. After an hrx-loom pin bump the check fails until the file is rebuilt for the
new version.

## Card sources

**Open (owner, 2026-11-27): the "cards are public" line recorded here on 2026-11-24 was not an owner decision and is
withdrawn.** The standing rule holds for cards: Loom kernels and programs we write ourselves are public since 2026-11-29 in
[1bit-MONSTER/loom-kernels](https://github.com/1bit-MONSTER/loom-kernels) (Apache-2.0) and are not published as cards. Where a card's source comes from stays an open question for the owner; the options and costs below
are the record of what is being weighed.

A route entry names a card by **name**; the entry says nothing about where the card came from, and no route entry,
parser, tool or config names a source kind — `card_source` was a name in this note only when it landed (measured
2026-11-24: `git grep card_source` matched nothing outside `third_party`). A card reaches the directory serve
reads — `--loom-cards DIR`, `ONEBIT_LOOM_CARDS`, else `~/.cache/1bit/loom-cards` (`app/serve.cpp:1616-1622`) — one
of two ways today:

- `loom-fetch` on a published Hugging Face repo: every shipped entry's card is one (the table above),
  pinned at the card repository's revision.
- The 1bit OS payload: `os/v3/puppy/stage-loom.sh:96-111` downloads each file from
  `https://huggingface.co/<repo>/resolve/<rev>/<path>` and refuses one that is not its pinned sha256 and size
  (`os/v3/puppy/loom-cards.pin:21-101`); at boot `1bit-loom-cards` assembles it into `/data/loom-cards`, the
  `ONEBIT_LOOM_CARDS` 10lemonade exports (`os/v3/puppy/embed/etc/init.d/10lemonade:170-172`). The download has no
  credential path, so only public repositories are reachable through it.

serve resolves the name and checks no provenance: a card in the directory routes, and one that is not there is skipped
with one line while the model keeps the llama.cpp route (`app/serve.cpp:1662-1688`, `:1708-1712`). Two consequences
bound the design: a private card is servable today on a box where it is installed, with no route-table change, so the
decision is which installer may install it and which build or image may carry it; and a missing card is a skip, never
a failure, so a build that is supposed to carry one has to assert that itself.

### Why a private card is not the published case

A card is `model.json`, its metadata and its `program/*.loom` sources (`os/v3/puppy/loom-cards.pin:21-101` lists one
card's files). `loom-serve` registers it from those sources at load, and at the pin a deployment that is missing a leaf
registers as `failed` with the missing-file diagnostic rather than being satisfied from anywhere else: "no alternate
source directory or precompiled artifact can satisfy a missing leaf" (hrx-system `e2c41a72`, the
`config/loom.config:61` pin, `loom/src/loom/serve/fixture/README.md:206-210`). So a package
that carries a card carries our programs in readable form, the opposite of the house rule for our closed-source
kernels: those ship only as compiled code objects and their source stays private (`docs/hrx.md:1794-1803`,
`docs/releases.md:472-503`, `config/gpu-kernels.config:16-21`). The issue records the stronger claim for hrx-loom
0.2.0 (no precompiled-artifact input at all); this note did not re-measure it beyond the reading above, and the pin has
since moved to 0.3.0, so the option that waits for one starts by confirming it there.

ZAYA1-8B (engine#3322) is the model that motivates this, and it is measured-only on two independent grounds: its card
is the private one, and its row did not clear the decode bar the gate applies (the gate's speed rule below names
Qwen3.8-27B UD-Q4_K_XL and ZAYA1-8B). A private source removes the distribution blocker only; the entry still needs a
gate row. Its weights are public and pinned (`1bit-MONSTER/ZAYA1-8B-GGUF` in `models/pins.json`, apache-2.0), so only
the card's programs are private.

### Where a private card could be carried

1. **Private builds only.** A build made for us fetches the card into the cards directory of the box it is installed
   on; the public release and the 1bit OS payload omit it, so their copy of the entry is skipped with the existing one
   line, and nothing distributed carries the card. Cost: no engine build is "not distributed" today — the release
   machine's products are the release packages and the 1bit OS image (`docs/releases.md:472-503`), the packages carry
   no card, and the image's payload carries the public Inkling card (`os/v3/puppy/loom-cards.pin`) — so this option
   needs a build or install channel defined by its non-distribution, which is the owner's call rather than code.
   Verification: the pin is checked by us, on the machine with the credentials; nobody outside can check it.
2. **A compiled card.** A card that `loom-serve` accepts as compiled code objects, the shape the engine already
   uses for the private HIP kernels, shipped under `LICENSE-BINARY`/`NOTICE-BINARY` with the source in the private
   repository. This is the only option that puts ZAYA on Loom for a public-release user while the source stays private,
   and it needs the vendor path the pin does not have today (see above); the gate would then measure the compiled
   artifact. Verification: the pin identifies a binary, and a user's trust is the release chain, not this pin.
3. **Server-side only.** The card lives on a box we run and never in a distributed package or image. The cheapest of
   the three — no artifact, no build class — and a public-release user gets nothing from it.

None of the three changes serve's lookup; they differ in where the pin lives, who can verify it, and what a leak looks
like. In all three, a card inside a package or image that leaves us is a publication, which is why only (2) can ship
one on purpose.

### Naming the source in the table

The proposed shape is a per-entry `card_source` (`kind`, `repo`, `path`, `commit`, `tree_sha256`) beside `card`.
Three shapes, ordered by how much of the source they put in the public tree:

1. **No field.** The installer owns provenance and the entry keeps naming a card, as today; a box whose table the
   public tree must not carry runs `--loom-routes FILE` (`app/serve.cpp:1624-1634`). Zero schema change, nothing about
   the private repository in the public tree, and the private table is checked by the same
   `tools/loom_cards.py --check --routes FILE` wherever it is run. Cost: the skip line cannot name the source that is
   missing, and the public check tools see a plain entry.
2. **`card_source` per entry**, as proposed. It puts the private repository's name and the pinned commit in a public
   file, which is a disclosure decision of its own: the tree already keeps private repositories out of the public pins
   file for that reason (`tools/pin_watch.py:285-296`, `docs/model-pins.md:200-202`). It also needs both gates
   changed in one commit: `app/loom_route.h:161` refuses a route key it does not know (`:164-171`, held by
   `tests/loom_route_test.cpp:89-91`), so a table carrying `card_source` makes serve refuse the whole table at startup
   while `tools/loom_cards.py --check` passes it today (measured 2026-11-24: a copy of `config/loom-routes.json` with
   `card_source` added answers `loom-cards check: 0 errors`).
3. **A source map** beside `config/loom-cards.json` (card name -> kind + pin). Same publication question as (2),
   routing and provenance stay apart, and one file is validated instead of every entry.

### How a pin is verified

The published case pins two things: the card repository's revision (`config/loom-cards.json`, `revision`) and, at OS
staging, every file's sha256 and size (`os/v3/puppy/loom-cards.pin:21-101`, refused file by file at
`os/v3/puppy/stage-loom.sh:106-107`). A private card's pins are the same two ideas with a path:

- **`commit` + `path` already fixes the content in git's object model**: the tree at `path` in `commit` names every
  entry by mode, name and blob hash, and `scripts/fetch-private.sh:52-56` refuses a checkout whose HEAD is not the
  pinned commit. For a fetch that goes through git, that is the whole pin.
- **`tree_sha256`** as proposed is a second identifier over the installed files, and it is not git's tree hash (that
  also covers modes and object names), so its definition has to be written down exactly: sha256 over the sorted
  `<path> <sha256>` lines of the regular files under `path`, symlinks refused. The existing shape is the OS payload's
  per-file `<sha256> <size> <path>` (`loom-cards.pin:21-101`), which names the file that mismatched where a single
  digest names nothing, and `stage-loom.sh` already verifies it. A single digest earns its keep only where the files
  are copied rather than checked out (`stage-loom.sh --cards-from DIR`, `:102-103`).

What a pin of either shape does not establish, and this design must not present as established:

- that anyone reviewed the content — only that it is the content that was pinned;
- the weights: the card's own `model.json.lock` and the entry's `match.gguf_sha256` do that, and the lock binds the
  weights' repositories and revisions, not the card's own programs (`tools/ci/loom_coverage_check.py:132`);
- that a build carries the card: a missing card is a skip (`app/serve.cpp:1680-1684`), so a build that is supposed to
  carry one needs its own assertion, the shape `scripts/fetch-private.sh:56-57` already performs with `require=`;
- anything to a user of a distributed build. Only we hold the private repository, so a private pin is a
  reproducibility device for us; a user's trust in a shipped card is the release chain, which is the (2) argument.

### What the code would need

If the answer is "introduce it", the work is small and the first item is the one that fails closed:

1. `app/loom_route.h:161`: the source key in `kKeys` and its fields in `LoomRoute`, in the same change that adds the
   key to the table — otherwise serve refuses every table that carries it. The parse also has to refuse a source kind
   the build cannot use, not fall back to the published path.
2. `config/loom-routes.json` (or the private table) and this doc: the schema, with the source present only where the
   build that ships the table may carry the card.
3. `app/serve.cpp:1616-1622`, `:1708-1712`: unchanged lookup. The source drives the skip line and the fetch, not the
   load; a card installed in the directory routes exactly as it does now.
4. The installer. `scripts/fetch-private.sh:40-56` is the only fetch with credentials and a fail-closed checkout, and
   its pin shape (`repo=`, `sha=`, `path=`, `require=`) is `config/gpu-kernels.config:24-27`; it prints
   `<dest>/<path>` for a build to consume and does not install a card, so a card install adds the copy step plus the
   no-link-out property serve enforces on a card (`app/loom_route.h:368-379`). The card's own files are small — the
   one the OS payload carries is 79 files, 13,147,388 bytes (`os/v3/puppy/loom-cards.pin:22-101`), 12.2 MB of it one
   `tokenizer.json`, so ~0.9 MB of programs and metadata — and the weights stay the public GGUF.
5. `tools/loom_cards.py`: `--check` lets a route key the runtime refuses pass CI (measured above), so it gains the
   arm that refuses it, plus a shape-only or refused private source in a public tree; `--self-test` grows the arm. The
   card map cannot describe a private card as it stands either — a card's `repo` must be `loom-fun/`
   (`tools/loom_cards.py:214`) — so the `none`/`gap` row for ZAYA1-8B (`config/loom-cards.json`) needs a fifth kind or
   the card stays out of the map. `tools/ci/loom_coverage_check.py` reads card trees and stays advisory.
6. Distribution. Under (1) and (3) nothing ships: `NOTICE` is unchanged, and the new row is the negative one — a
   release/OS check that a public package or image does not carry the private card, which no row asserts today. Under
   (2) the compiled card is a private component: `NOTICE-BINARY` and `LICENSE-BINARY` beside the existing two
   (`docs/releases.md:472-503`), and `os/v3/puppy/stage-loom.sh:102-105`, which can stage only from a public URL or a
   local directory today.
7. Gate. The rule is unchanged; a row can only be produced on a machine that holds the card, and the entry's `gate`
   link is public.

### The open decision

**Which builds may carry a private Loom card.** That is the owner's, and it is RFC-gated before code: CONTRIBUTING puts
"a change to how pins move" in Discussions, with a maintainer recording accept or decline in the thread
(`CONTRIBUTING.md:51-70`). The three options are above; (2) is the only one that reaches a public-release user with the
source still private, and its first step is confirming the premise at the pinned 0.3.0. Until the owner answers,
nothing in this section is implemented: no `card_source` key, no parser change, no pin moved. If the answer is
"declined", the reason is recorded here; if "accepted", the chosen option and the list above are the implementation and
the RFC is its link.

## Lifecycle

Written against hrx-loom 0.2.0 and checked on 0.3.0, the version `config/loom.config` pins; the CLI and HTTP surface
serve uses is the same in 0.1.0, except that 0.3.0 removed `--parameter_mode=preload` (it takes `file` or `direct`),
so no route entry carries it.
`loom-serve` is a child of serve like `llama-server`: a free loopback port (`--listen=127.0.0.1:PORT`),
`--heartbeat_ms=0`, the same stop rules (SIGTERM, then SIGKILL after `ONEBIT_BACKEND_STOP_GRACE_S`; it
dies with serve), the same refusal of a port answered by a process serve did not start, and the same
relaunch on a fresh port when the first one was taken before the child bound it.

Readiness differs: `loom-serve` answers as soon as it listens and prepares the card in the background,
so serve reads `GET /v1/status` and waits for the card's registration to be `ready`. A card that
`failed` (the server keeps running) ends serve at once with `loom-serve`'s message. Once ready, serve's
`/health` probes `loom-serve`'s `/readyz`.

### A request the client gives up on (engine#3875)

`loom-serve` notices that a client has hung up only when the prefill chunk or graph it is running ends. On a
full-context prompt that can take minutes, and the GPU slot stays busy for nobody. Nine community cards did not cancel
within 60 s, six of them default routes. Serve therefore enforces its own cancel:

1. A Loom request can be given up before `loom-serve` sends its first byte. The client hangs up, or serve's own 60 s
   first-byte bound on a stream runs out. Serve sees this within 100 ms and closes its connection to `loom-serve`.
2. Serve then sends `loom-serve` a one-token probe (`max_tokens` 1). An answer within `ONEBIT_LOOM_CANCEL_SECS`
   (default 10 s), counted from the moment the request was given up, means the slot is free, and serve logs that.
3. With no answer by then, serve kills the `loom-serve` child (SIGKILL) and starts it again on the same port. While
   it restarts, the route answers 503 with `Retry-After: 10`. A request queued behind the abandoned prompt gets a 502
   from the kill and can retry. Without the kill, it would have waited for the whole prefill. If the child does not
   become ready again, serve exits non-zero, the same as for a wedged backend, so Lemonade loads the model again.
4. Serve kills only when `loom-serve` can be shown to still be on the abandoned request X. Right before the kill, under
   the lock that starts children, serve reads `loom-serve`'s own inventory: `GET /v1/requests` with header
   `X-Loom-Model`, which hrx-loom 0.3.0 serves. It lists each held request with its phase and age. Serve finds X by
   its arrival: it knows when X and every other request it sent (the probes included) started. It restarts only when X
   is the one request `loom-serve` is serving. If X is queued, or another request is served beside it, serve looks
   again every second. If X is gone, `loom-serve` has moved on and nothing restarts. A request that started before
   X (another client's long prompt, served ahead of it) also holds the restart until it ends.
   A request that started after X and is being served is therefore never killed. Only requests queued behind X are
   cut off, as in step 3.

`ONEBIT_LOOM_CANCEL_SECS=0` turns the restart off. A client that hangs up after the first byte is not covered: by then
`loom-serve` writes each token and sees the closed connection.

**Known limit.** Sometimes serve cannot tell whether `loom-serve` is still on X. The inventory may be missing (a
`loom-serve` older than 0.3.0), unreadable, or longer than one page. Another request serve sent may have arrived
within the same few milliseconds. In each case serve does not restart. It logs `cannot tell whether it is still on
that request (...): not restarting it (engine#3875 known limit)`, and the slot then frees only when `loom-serve` reaches
the end of the abandoned prefill. The same applies when a client hangs up after X is merely queued and `loom-serve`
later serves X beside other work.

`tests/loom_cancel.sh` (ctest `loom_cancel`) proves this with a fake `loom-serve` that holds its one slot for 300 s
and lists what it holds:
- the next request is answered about 4 s after the hang-up;
- a slot that frees by itself is not restarted;
- another client's long prompt that started first gets its answer;
- a long prompt that started after the hang-up and is being served gets its answer;
- without the inventory nothing restarts;
- with the restart off, the slot stays taken.

## Requests and replies

`loom-serve` serves `POST /v1/chat/completions`. hrx-loom 0.1.0 rejects any field outside its set
(HTTP 400); hrx-loom 0.2.0 accepts every field and passes it to the model program, which ignores what it
does not consume (`stop`, penalties and `response_format` among them). serve therefore, on this route,
under either release:

- sends the card's model id as `model`, and renames it back to the served id in every reply and chunk;
- drops llama-server's serving hints (`cache_prompt`, `id_slot`, `speculative.*`, `timings_per_token`,
  `return_progress`) and renames `n_predict` to `max_tokens`;
- drops an OpenAI field `loom-serve` lacks when it holds the value that means "off" (`n: 1`, zero
  penalties, empty `stop`, ...), and answers 400 naming the field when it does not;
- adds a `timings` object (`prompt_n`, `cache_n`, `predicted_n`; on a stream also `prompt_ms`,
  `predicted_ms`, `predicted_per_second`), from the reply's usage and serve's own clock, marked
  `measured_by`. On a stream, serve asks `loom-serve` for usage and returns it in the final chunk with
  `finish_reason`, as llama-server does (a client that asked for `include_usage` gets OpenAI's separate
  usage chunk);
- answers 501 for `/v1/completions`, `/completion`, `/tokenize`, `/slots` and the other llama-server
  routes.

**A control token typed into a message is not refused on this route** (engine#4167). Every other route
answers 400 when a message's text would tokenise into one — `<|im_end|>` for ChatML, any string the model's
tokenizer turns into a control token, in any string key or value, at any depth (`docs/serve.md`, "The chat
route refuses a control token typed into a message", engine#3997). The Loom route does not, because the guard
lives where the prompt is tokenised and here that is `loom-serve`: serve hands it the message tree and gets a
reply, so there is no prompt of ours to inspect and no tokenisation of ours to refuse at. The hole is the
runtime's to close; this engine cannot close it from the outside. What it must not do is inherit it silently:
this paragraph is the row's statement of the gap, and it goes away when a Loom release exposes the rendered
prompt or its token ids (or refuses the marker itself), which is what engine#4167 tracks. The structural fix,
if we ever render-then-tokenise this route ourselves, is to build token ids per field and never re-tokenise
formatted text with specials on — the answer ExLlamaV3 reached for the same bug in Qwen4's chat format
(`turboderp-org/exllamav3`, `f7e6a55c`).

## Gate

A model gets an entry only after a gate row on strixhalo (engine#3158) on **the bytes we ship**: the
card's `model.json.lock` checkpoint is the file `models/pins.json` pins (`config/loom-cards.json`
`exact`). A row run on another upload measures a model we do not serve and does not count.

**Accuracy.** Three arms on the same GGUF and prompts, greedy, thinking off, `tools/logprob_agree.py`:
Loom, the llama.cpp route (the fallback), and the CPU route as the arbiter. Loom routes only when

- **agree(Loom, CPU) >= agree(fallback, CPU)** in greedy text agreement over the fixed prompts
  (owner-approved 2026-11-23; it replaces "Loom vs fallback >= 95 %", which fails Loom whenever the
  fallback itself is the arm that is wrong, as on MiniCPM4, engine#3340), **counting only splits that are
  not near-ties**: at the first token where a route's text leaves the CPU's, the split is a near-tie only
  when the **route's own token** is within **1.0 nat** of the CPU arm's top token there (the CPU's log-prob gap
  from its top choice to the token the route emitted). A route token further down, or not among the CPU's
  top-N at all, counts as a disagreement, however small the CPU's own top-2 margin is: a drifting kernel that
  picks the CPU's Nth choice at a small-margin split must not pass (orchestrator, 23 Nov ~20:2xZ, tightened
  ~21:1xZ after the #3420 reviews). The row reports the near-tie count beside the score, per arm, and
  `tools/logprob_agree.py` prints both (its `near-tie rule` line). The route's token is read from its text as the longest of the CPU's top-N candidates that the text continues with: the most favourable reading, so a route token outside the top-N that begins with a shorter candidate's text scores as that candidate (rare under longest-match). A prompt where one reply is a prefix of
  the other and the shorter one stopped on its token budget (`finish_reason: "length"`) is **truncated**,
  reported beside the score and not counted: neither route chose another token, one ran out of tokens.
  With 8 prompts one near-tie flip, such as an end-of-turn decision, moved the plain score by 12.5 points
  (ZAYA1-8B, engine#3158), **and**
- accuracy holds: every prompt answered (no empty-vs-empty rows), and each Loom/CPU divergence a
  near-tie on the CPU arm (the first differing token's top-2 margin is reported, so a near-tie is told
  from a confident error). Loom returns no logprobs, so KLD on the Loom arm is reported as "cannot
  tell", never filled in.

A row is valid only when Loom's prompt token count (`/v1/chat/completions/input_tokens`) equals ours
(`/apply-template` + `/tokenize` with `add_special`), with thinking on and off where the template
toggles: a card whose chat block drops BOS or misrenders thinking answers a different prompt.

**Both halves must come from a server that can answer them.** `/tokenize` and `/detokenize` are forwarded to loom-serve
on a Loom route (it serves both), but `/apply-template` is refused there by name (`not available on --device loom`)
because loom-serve does not implement it. So the comparison is executable **when both routes are up** — the CPU or
llama.cpp route renders and tokenizes, the Loom route reports its own count — and *not* from a Loom-only deployment.
Measured on Qwen3-0.6B-Q4_K_M, 12-13: 24/24 prompts token-identical across the two routes, compared by **ids** rather
than counts (two tokenizers can agree on a length and disagree on every id). This is the **tokenizer** check — it asks whether
the two routes see the same input ids — not the accuracy bar further down (which compares generated first tokens on 124
prompts); the two "24"s are unrelated.

**One explained difference** (orchestrator for the owner, 23 Nov): with thinking **on**, a card may pre-fill
the model's opening `think_open` (e.g. Qwen3's `<think>\n`) after the generation prompt, while the model's
own template leaves it for the model to emit. That is a pass, not a mismatch, **iff** (a) the token **ids**
match exactly apart from it: Loom's prompt ids equal ours followed by the ids of the card's `chat.think_open`,
and thinking off the ids are equal (a count that merely comes out right is not enough; loom-serve's
`input_tokens` returns a count only, so Loom's ids are the card's chat block rendered by loom-port-llm's
`chat_probe.py` and encoded with the card's `tokenizer.json`, and that many ids must equal the server's count),
**and** (b) the
greedy continuation after the prefill matches: on the gate's prompts with thinking on, the fallback's (or CPU
arbiter's) reply begins with `think_open` and Loom's reply equals the rest of it, held to the same agreement
rule as above. A prompt where the fallback's reply does **not** begin with `think_open` (the model chose not to
think) voids the row, because the forced prefill answered a different turn. Anything else is a mismatch and
voids the row. A thinking-off difference is never explained this way (the card renders a different prompt).

**Speed.** Interleaved on strixhalo, at least four rounds, each round running every arm once, one
server at a time: the fallback, raw loom-serve, and Loom through `1bit serve --loom-routes` (the route
users get), with the same prompts, a discarded warm-up per arm, and load, memory and Tctl recorded per
round. **Decode is timed on a streamed request**, (completion tokens - 1) / (last token - first token), the way
`loom-benchmark` measures every engine, so prefill and any prompt cache stay out of it; for the llama.cpp arm the
server's own `print_timing` eval rate is recorded beside it. Never take decode as the difference of two
requests: llama.cpp reuses cached prompt chunks even behind a leading nonce, and that overstated its decode by up
to 2x (engine#3158, 23 Nov). Loom routes only when it is faster through `1bit serve` (or equal on speed and better on
accuracy). **Decode counts on its own:** a Loom route that wins prefill and time to first token but
decodes slower than the fallback is not routed, because chat users feel decode (orchestrator ruling,
2026-11-23: Qwen3.8-27B UD-Q4_K_XL and ZAYA1-8B; the 27B row was later re-measured with streamed decode, passed with decode 1.10-1.4x the fallback and is routed, engine#3158). Such a model is re-gated when a Loom card decodes at
least as fast as the fallback.

**No fallback.** When the llama.cpp route cannot serve the model at all (Inkling-2-Mini on rc1, orchestrator
option A, 23 Nov ~19:3xZ, engine#3412), there is nothing to compare against: the row is accuracy only, against
the CPU arbiter. It passes when every prompt is answered, every Loom/CPU divergence is a near-tie (the CPU's
top-2 margin at the first differing token is reported), the known-answer checks pass (17 x 23, the long-context
needle), and the prompt-count precondition holds. The speed row is measured and recorded but not compared.
The table says which text was compared (answer only, or reasoning + answer with thinking on).

The CPU arbiter (llama.cpp at the engine pin, CPU only) runs on the box's CPU inside the same `box-hold`
ticket as the device arms (orchestrator 23 Nov, after ryzen's lock-up: no model loads on ryzen that the box
can do); the comparison itself runs on another machine over ssh tunnels. Each ticket (at most 45 minutes)
states its RAM need, arbiter included, and leaves at least 16 GB free. The result
tables go on the model's issue, and the entry's `gate` links them.

### What is measured today, and how the bar is applied

Speed — three arms from **one build** (`build-hip`, `ONEBIT_HRX=ON`), greedy, thinking off, 200 tokens, 3 interleaved
rounds with the order flipped (so a sequential run's load is not mistaken for a route difference). Same-build matters here
too: the CPU baseline moved ~20% between builds on 0.6B (134 -> 161 tok/s), so rows from different builds are not comparable.

All three routes run from **one server session** (cpu + hrx + loom from the same binary, 3 interleaved rounds with the
order rotated), so each class has **one CPU baseline** and every ratio divides from the printed numbers:

| model | CPU | HIP | Loom | HIP/CPU | Loom/CPU | **Loom/HIP** |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B-Q4_K_M | 170.9 tok/s | 333.9 tok/s | 304.2 tok/s | 333.9/170.9 = 1.95x | 304.2/170.9 = 1.78x | **0.91x** (HIP faster) |
| Qwen3-1.7B-Q4_K_M | 69.2 tok/s | 142.7 tok/s | 151.7 tok/s | 142.7/69.2 = 2.06x | 151.7/69.2 = 2.19x | **1.06x** (Loom faster) |
| granite-3.1-1b-a400m (MoE) | 192.1 tok/s | 236.8 tok/s | 340.8 tok/s | 236.8/192.1 = 1.23x | 340.8/192.1 = 1.77x | **1.44x** (Loom faster) |

Both GPU routes beat the CPU (1.2-2.2x); between themselves the edge is **class-specific** — Loom is faster on 2 of 3
classes (up to 1.44x on the MoE) and HIP on 0.6B (1.10x). "Loom first" is a routing priority and an accuracy bar, not a
uniform speed win. (An earlier 12-13 table here had Loom vs CPU only, from another build, and a two-run version of this
table needed two CPU values per class; both are superseded by this single-session set.)


Accuracy — the bar needs the **HIP route** (`--device hrx`) as well as Loom, and both arms must come from **one build**
with the CPU reference collected **in the same session**. Measured 12-14 from a single `1bit` built with `ONEBIT_HRX=ON`,
124 deduplicated prompts, thinking off, position 0 (the same-top-1 question asked where no prefix is needed):

| model | HIP vs CPU (raw) | Loom vs CPU (raw) | HIP at ref conf >= 0.5 | Loom at ref conf >= 0.5 |
| --- | --- | --- | --- | --- |
| Qwen3-0.6B-Q4_K_M | 124/124 = 100 % | 123/124 = 99.2 % | 120/120 = 100 % | 120/120 = 100 % |
| Qwen3-1.7B-Q4_K_M | 120/124 = 96.8 % | 119/124 = 96.0 % | 116/120 = 96.7 % | 115/120 = 95.8 % |
| granite-3.1-1b-a400m (MoE) | 116/124 = 93.5 % | 116/124 = 93.5 % | 112/120 = 93.3 % | 112/120 = 93.3 % |

What the table says, and three things that make a bar verdict mean something:

- **conditioned on the reference's confidence (p >= 0.5), Loom equals HIP on 0.6B and granite and is one prompt behind on
  1.7B**; the raw column is -1/-1/equal. Loom and HIP agree with each other on 98.4-99.2 % of prompts.
- **the CPU reference is deterministic within a build but not across builds**: the same prompts flipped 1/24 between a
  plain and an HRX build (`def add(a, b): return` -> `The` vs `Here`). One prompt is 0.8 points here and 4.2 at 24
  prompts, so a cross-build comparison is not a comparison.
- **on granite the reference is the outlier**: HIP (same engine as the CPU, other backend) is only 93.5 % against it and
  Loom equals HIP; the CPU route was also seen to pick `¡` / `You` as first tokens on plain prompts.
- **the HIP arm needs no new capability** — it is llama.cpp on two backends, so its first tokens are readable as text and
  it has its own validity check: its prompt tokenizer agrees with the CPU route **24/24 by token ids**.

The Loom **accuracy gate as written still cannot be scored beyond position 0**, for two reasons that live in loom-serve:

- **no logprob channel** — the route correctly refuses a client that asks (`logprobs` answers 400 with the field named),
  because loom-serve's reply carries a literal `"logprobs": null`;
- **no continuation channel** — teacher forcing (prompt + reference tokens `[0..i)`, `max_tokens=1` per position) is how
  per-position agreement would be obtained without logprobs, and six request shapes that should continue an answer (a final
  assistant message, `add_generation_prompt: false`, `continue_final_message`, prefix-as-text, assistant-only) all
  **restart** it instead; `prefill_tokens` is loom-serve's telemetry counter, not a request field. `POST /v1/sequences`
  exists but is admitted only when the service kind is `sequence` (an encoder), so a chat card cannot reach it.

So the speed half is earned and the accuracy half is measurable to **position 0** today; going further needs one of those
two upstream capabilities.

## The NPU route (xdna)

The route table above is the GPU route. The same `loom-serve` runs a model on the NPU when a machine-local
`devices.json` names the GPU and xdna in one group, or when `1bit serve` is given the card through the opt-in
below. The first measured model is **Qwen3-Embedding-0.6B** on the Loom SDK 0.3.0 model library
(`loom-serve 0.3.0`, commit `e2c41a72`).

`devices.json` keeps the two devices and their pools separate. The GPU pool is declared so the same server can
hold a GPU model later; the embedding deployment selects the NPU and its fixed pool:

```json
{
  "devices": {
    "gpu": {"uri": "amdgpu://0"},
    "npu": {"uri": "xdna://0?columns=8"}
  },
  "pools": {
    "interactive": {
      "devices": ["gpu"],
      "pool_backing": "elastic",
      "memory_bytes": "32gib",
      "workspace_idle_ms": 30000,
      "parameter_idle_ms": 300000
    },
    "embeddings": {
      "devices": ["npu"],
      "pool_backing": "fixed"
    }
  }
}
```

`embed-serve.json` sits beside the fetched `model.json` and names the deployment. The card's `embedding`
preset supplies the programs, the BF16 checkpoint and the 128-slot cohort; the deployment only chooses where
it runs:

```json
{
  "name": "embed",
  "device": "npu",
  "pool": "embeddings",
  "model": {"path": "model.json", "preset": "embedding"},
  "definition": {"kind": "embedding"}
}
```

```sh
loom-fetch --model=Qwen/Qwen3-Embedding-0.6B --preset=embedding --output=./qwen3-embedding
# write devices.json and ./qwen3-embedding/embed-serve.json as above
loom-serve --devices=./devices.json --model=./qwen3-embedding/embed-serve.json \
  --listen=127.0.0.1:8080
curl --fail --silent --show-error http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"embed","input":["The library is open on Saturday."],"dimensions":1024}'
```

`--device='xdna://0?columns=8' --pool_backing=fixed` is the single-device shortcut for the same NPU deployment.
The `columns=8` qualifier is the card's required 8-column context, not a tunable.

**Measured** on strixhalo (Ryzen AI MAX+ 395: Radeon 8060S + XDNA 2), 2026-12-10, one `box-hold both` ticket so
the GPU and NPU locks were held together. The server listed `gpu` = `rdna` / `amdgpu://0`,
`npu` = `xdna` / `xdna://0?columns=8`, pool `embeddings` on the NPU, and the `embed` deployment ready after
15 s. Three publisher reference texts, 1024 dimensions:

| case | cosine vs publisher F32 | norm |
|---|---:|---:|
| "A small embedding model for document retrieval." | 0.999280673 | 1.000000039 |
| "The library is open on Saturday." | 0.999263627 | 1.000000045 |
| "Bonjour, le monde." | 0.998272268 | 1.000000002 |

HTTP 200 in 0.62 s for the three inputs, 23 prompt tokens. The card's own checker (`test/embedding_check.py`)
run on the same box and SDK also reproduced the three exact native digests, replayed a 16-sequence cohort and
concurrent requests, returned a 64-dimension prefix, rejected six invalid requests by name, and joined the
server with rc 0. The card's acceptance floors are cosine >= 0.995 and unit-norm/prefix error <= 2e-6.

The GPU pool is idle in this row; the embedding route itself uses only the NPU.

### Serving it from `1bit serve`

`1bit serve` serves the same card as an opt-in, disabled by default. With `ONEBIT_LOOM_EMBED=1` and a card
directory, `--embedding -m <card>` is the card's own embedding service on `xdna` (the path is a Loom card, not
an NPU model directory); without the variable the path takes the existing embedding route. In a build without
the NPU lane, use `--device auto`; a build with the lane also accepts `--device npu`. `ONEBIT_LOOM_SERVE` names
`loom-serve` when it is not the package's `loom/loom-serve`.

```sh
loom-fetch --model=Qwen/Qwen3-Embedding-0.6B --preset=embedding --output=./qwen3-embedding
ONEBIT_LOOM_EMBED=1 ONEBIT_LOOM_SERVE=/path/to/loom-serve   1bit serve --device auto --embedding -m ./qwen3-embedding --port 8080
curl --fail --silent --show-error http://127.0.0.1:8080/v1/embeddings   -H 'Content-Type: application/json'   -d '{"model":"qwen3-embedding","input":["The library is open on Saturday."],"dimensions":1024}'
```

Measured on strixhalo, 2026-12-10, one `box-hold npu` ticket, with a CPU-only `1bit` build (`ONEBIT_HRX=OFF`)
and the card above:

- `/v1/models` reported `device: npu embedding`, `id: qwen3-embedding`.
- The three publisher texts (1024 dimensions) gave the same cosines as the operator row:
  0.999280673 / 0.999263627 / 0.998272268, norms 1.000000039 / 1.000000045 / 1.000000002.
- Cold first request 2.647 s; then **5 warm runs, 115 prompt tokens in 0.483 s = 238.06 tok/s**
  (23 tokens per three-input request).

The GPU pool is idle in both rows; the embedding route uses only the NPU.

## Route selection today

The router has one shipped default: for a `.gguf` on the GPU (`--device auto` or `hrx`), a matching
`config/loom-routes.json` entry whose card is usable takes the Loom GPU route; every other model takes the
llama.cpp fork on HRX. The table is not consulted for `--mtp`, `--dflash`, `--mmproj`, `--moe-slots`, a role,
`--embed`/`--rerank`, `--pm` or `--laya`, which only the llama.cpp route serves today.

The other measured routes are not default `1bit serve` choices:

- **HRX HIP drop-in** — a ROCm-built llama.cpp with `libamdhip64` supplied by HRX's shim. It was numerically
  identical to ROCm and slower than the fork on prefill (engine#3888 step 3), and the release carries the fork
  on libamdf, not AMD's ROCm bundle. It remains a measured fallback, not a shipped route.
- **Loom on xdna** — the opt-in `1bit serve --embedding -m <Loom card>` route above (`ONEBIT_LOOM_EMBED=1`),
  and the operator `devices.json` deployment. It is not a `loom-routes.json` entry: the NPU card consumes the
  original HF safetensors, while that table matches a `.gguf` checkpoint. Disabled by default.
- **Vulkan via HRX** — built and routed, blocked at a SPIR-V lowering for the Q4_K matvec (`TARGET/058`).
  Parked last (engine#3888 step 4).

The census reports coverage per backend, `registry/census.json` `per_backend.hrx` and `.npu`; the Loom GPU
card coverage is `tools/ci/loom_coverage_check.py`. The machine-readable form of this table is
`config/routes.json`; `tools/census.py --report` copies each entry's device and state into
`registry/census.json` `routes`, so the census PR lists the routes beside the backend coverage. The NPU Loom
route has one measured model and is counted as `opt-in` (no model census count: it is a card, not a `.gguf`).
`config/routes.json` `router.opt_in` records the switch: `ONEBIT_LOOM_EMBED=1` with `--embedding -m <Loom card>`.

## Local Qwen3.5 cards with merged recurrent projections

For [#4905](https://github.com/1bit-MONSTER/engine/issues/4905), use the
[DomainMix Q8_0 GGUF](https://huggingface.co/1bit-MONSTER/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1-GGUF/tree/08cecf3dcc8ec638c22282c8be6f63aa4496e6bc)
and the [matching tokenizer](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1/blob/84cb468ffbc4b56b883f104847d26b6cfde0b67f/tokenizer.json).
The local builder uses the installed AMD Loom starter and its tools environment.
Keep the GGUF in place since the card references it by symlink.

```sh
model=Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1
file="$PWD/$model-Q8_0.gguf"
echo "1b2f4582b29d443d02b82147ef39d431630125a5dd1aa44adda313ebb9fa891f  $file" | sha256sum -c - || exit 1
export LOOM_SKILL_DIR="$HOME/.agents/skills/loom-port-llm"
"$HOME/loom/.tools/bin/python" tools/loom_qwen35.py \
  --starter "$LOOM_SKILL_DIR/starter" --tokenizer "$PWD/tokenizer.json" \
  --model-id "inclusionAI/$model" "$file" "$PWD/domainmix-card"
```

The builder gives the generator the logical tensor shapes it expects, then
binds two byte views per physical tensor in the generated Loom program.
QKV precedes gate, and beta precedes alpha even when the generator reads
alpha first. This avoids a split checkpoint and preserves the original GGUF
hash. The builder refuses missing projections, format or size mismatches
and unexpected generated bindings. It targets dense qwen35 with quantized
GDN projections (Q8_0, Q4_K or Q6_K) and disables speculative decoding.
The merged beta/alpha projection may also use BF16. The builder accepts
both matrix shapes and matrices padded with two trailing singleton axes.

On Strix Halo, switching the small matrix-vector operations from int8
activations to floating activations (`ACT_Q8=0`) changed Q8_0 agreement
against HRX from 351/393 to 393/393 positions on the same 24 greedy
continuations, with thinking off. This compares independently generated
answers by position. It does not establish logit equality. The corresponding
Q4_K_M run reached 380/407 positions, below 95%. Use Q8_0 for this model.

The local experiment used engine `418490a38076`, Loom 0.3.0 and the
original 833,594,240-byte Q8_0 checkpoint. Across four interleaved rounds,
the median of round medians was 211.02 decode tokens/s through the engine
Loom route and 198.77 through HRX. Each arm streamed four 128-token
continuations per round after warmup. Prompt tokens divided by time to
first token for two 2,188-token prompts per round gave 13,136 and 4,202
tokens/s respectively. This builder does not change the default route.

### DomainMix 24in1 and 32in1

For [#5047](https://github.com/1bit-MONSTER/engine/issues/5047), use the
publisher's `gguf/*-Q8_0.gguf` and root `tokenizer.json` from the same
revision. Set `model` in the example above to the repository name and
use a separate output directory for each card. Verify the file against
that revision's `gguf/SHA256SUMS`. Both files are 834,148,576 bytes, so
size alone cannot select the card.

| Checkpoint | Q8_0 SHA-256 |
|---|---|
| [24in1](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-24in1/tree/ce608518d0558a5ae0ebeb9db0aaa99c79a2bfcb) | `d31a6b0b569c54f59b0cef7452c6b1c1b70e2890132bf07904a9cc0bb4618a19` |
| [32in1](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-32in1/tree/5ee9c89e9ae7d7b7d0a4349b384797c20e265552) | `bceb40fef922f523c085258244ce51f226ad415985ba4b28a8cea06c2d1f7680` |

For the HRX text check, use the v2026.53-rc2 Linux binary
(`a2330baa44f4`) on Strix Halo and run the following for each file.
The BF16 rows in `registry/checked.json` use a conversion of the corresponding
source revision with the pinned llama.cpp converter (`6654fad85`).

```sh
python3 third_party/llama.cpp/convert_hf_to_gguf.py "$source_dir" \
  --outtype bf16 --outfile "$PWD/$model-BF16.gguf"
for quant in BF16 Q8_0; do
  GGML_HRX_STRICT=1 bash tests/serve_e2e.sh "$binary" \
    "$PWD/$model-$quant.gguf" hrx --no-loom --ctx-size 4096 || exit 1
done
```
