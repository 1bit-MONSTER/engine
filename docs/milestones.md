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
# Milestones

Dated, newest last. The short list is in the [README](../README.md#milestones); every release and what it carried is in
[releases.md](releases.md).

| when | what |
|---|---|
| 2026-10-04 | The engine becomes HRX + our HIP kernels + the NPU engine, embedded in Lemonade; Vulkan, ROCm and CUDA builds removed ([RFC #213](https://github.com/1bit-MONSTER/engine/discussions/213), [#306](https://github.com/1bit-MONSTER/engine/pull/306)) |
| 2026-10-20 | One HTTP hop from Lemonade to the engine's server; the stock Ubuntu `lemond` runs the engine with no patch ([#475](https://github.com/1bit-MONSTER/engine/pull/475), [#483](https://github.com/1bit-MONSTER/engine/pull/483)) |
| 2026-10-21 | Every HRX pin change passes a hardware gate on Strix Halo before merge; Qwen3.8-27B decodes at 36 tok/s with MTP on our kernels ([#478](https://github.com/1bit-MONSTER/engine/pull/478), [hw-gate.md](hw-gate.md)) |
| 2026-10-23 | First release candidate built, booted from USB on the hardware with Secure Boot on ([releases.md](releases.md)) |
| 2026-10-25 | Microsoft BitNet b1.58 (TQ1_0 / TQ2_0) runs fully on HRX ([models.md](models.md)) |
| 2026-10-30 | The HRX pin carries the DeepSeek-V4.1 port; ONNX Runtime runs in-process with our own execution provider on the NPU; the NPU and the GPU are measured running at the same time ([#672](https://github.com/1bit-MONSTER/engine/pull/672), [#647](https://github.com/1bit-MONSTER/engine/pull/647), [hybrid.md](hybrid.md)) |
| 2026-11-01 | **v2026.44 is a draft**: candidate 19 is gated in software (1959/1959 kernel ops, NPU 82.03 tok/s, `VMTEST` pass through install and installed-disk boot, `VMTEST-RELEASE` 10 pass / 9 skip / 0 fail) but has **not** been booted or installed on hardware; candidate 20 takes the full gate, hardware boot and install included, before it is published ([releases.md](releases.md)) |
| 2026-11-02 | **1bit OS becomes a Puppy Linux appliance**: `ResolutePup64` (woof-CE, Ubuntu 26.04 base) with our MOK-signed kernel, Lemonade and the engine embedded, headless by default with a `desktop` boot entry, `apt` and a persistent `1BIT-DATA`; it boots on the board with Secure Boot on ([os-v3.md](os-v3.md), [os/README.md](../os/README.md)) |
| 2026-11-06 | The installed appliance is a persistent system on the disk, not the live RAM image; it gets a normal account with `sudo` and takes the next appliance without losing its state ([#1291](https://github.com/1bit-MONSTER/engine/pull/1291), [#1302](https://github.com/1bit-MONSTER/engine/pull/1302), [#1334](https://github.com/1bit-MONSTER/engine/pull/1334)) |
| 2026-11-08 | A release installs every package it publishes before it is released ([#1368](https://github.com/1bit-MONSTER/engine/pull/1368)) |
| 2026-11-14 | The Bosgame BeyondMax's rear USB-A and Type-C ports work under Linux: a plug test on every external port passed once the keep-awake rule holds the xHCI controllers awake (USB4 devices still untested). The MTP drafter no longer crashes on a model's first request, and the HIP kernel and HRX pins moved forward through the hardware gate ([axb35-usb-ports.md](axb35-usb-ports.md), [#2431](https://github.com/1bit-MONSTER/engine/pull/2431), [#2453](https://github.com/1bit-MONSTER/engine/pull/2453), [#2461](https://github.com/1bit-MONSTER/engine/pull/2461)) |
| 2026-11-20 | Liquid AI LFM3-1.7B on HRX for smaller machines: prefill 7,925 tok/s, decode 153.7 tok/s, 2.05 GiB of GTT at 8k context; its NPU pack passes the registry check on the NPU ([models.md](models.md), [#2956](https://github.com/1bit-MONSTER/engine/pull/2956), [#3016](https://github.com/1bit-MONSTER/engine/pull/3016)) |
| 2026-11-21 | The GPU route starts moving to Loom: AMD's Loom model programs on HRX, served by `loom-serve` behind `1bit serve`, one model at a time once each passes an A/B and accuracy gate. The route is in `1bit serve`, chosen per model by `config/loom-routes.json`; a model gets an entry only after it passes, and Qwen3.8-27B UD-Q4_K_XL is the first ([#3261](https://github.com/1bit-MONSTER/engine/pull/3261)). The llama.cpp fork with our HIP kernels stays as the fallback; the NPU engine does not change ([#3166](https://github.com/1bit-MONSTER/engine/pull/3166), [loom-route.md](loom-route.md), [#3156](https://github.com/1bit-MONSTER/engine/issues/3156), [#3157](https://github.com/1bit-MONSTER/engine/issues/3157), [#3158](https://github.com/1bit-MONSTER/engine/issues/3158)) |
| 2026-11-22 | **[v2026.47](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.47) is the first published release** ([release post](https://1bit.gg/blog-v2026.47-release.html)). The release build, c34, boots from the stick and installs to the internal NVMe on the board with Secure Boot on (33 of 38 release-check rows on each, the five open rows named for the next release); Qwen3-0.6B decodes at 91.7 tok/s on the NPU and Qwen3-4B ships on the NPU; the NPU and the GPU serve at the same time ([releases.md](releases.md#v202647-22-nov-2026--the-first-published-release)) |

| 2026-11-23 | [v2026.48](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.48): the stick boots its own system by data-partition UUID, a USB device that does not answer no longer holds the boot (about 40 s faster), the NPU route answers chats that offer tools; release check 39 rows, 33 pass, 6 skip, 0 fail on the stick and on the installed disk ([releases.md](releases.md#v202648-23-nov-2026)) |
| 2026-11-24 | v2026.49-rc1, a test build: Inkling-2-Mini on the GPU through the Loom route ([releases.md](releases.md#v202649-rc1-24-nov-2026--a-test-build-inkling-2-mini-on-the-loom-route)) |

## The GPU route moves to Loom (2026-11-21)

This was the README's direction note from v2026.47; the current state of the route is [loom-route.md](loom-route.md) and
[hrx.md](hrx.md#direction-loom-on-the-gpu).

**GPU direction (2026-11-21): the GPU route is moving to Loom.** That is AMD's Loom model programs
on the HRX runtime, served by `loom-serve` behind `1bit serve`. On our Strix Halo box, straight Loom
beat our llama.cpp fork with its HIP kernels on every model we compared. A model moves only once it
passes the Loom gate: an interleaved A/B and an accuracy check against the current route
([#3158](https://github.com/1bit-MONSTER/engine/issues/3158)). The Loom route is in `1bit serve`
([#3166](https://github.com/1bit-MONSTER/engine/pull/3166), [loom-route.md](loom-route.md)):
a model listed in `config/loom-routes.json` is served by `loom-serve`. v2026.47 carries the Loom route in `1bit serve` and its first gated entry (Qwen3.8-27B UD-Q4_K_XL, [#3261](https://github.com/1bit-MONSTER/engine/pull/3261)). It activates only when that model's Loom card and `loom-serve` are installed, which this release does not ship, so every GPU model runs on HRX (with AMD's Loom kernels in ggml-hrx) by default; whole-model Loom programs arrive model by model. Which models have a Loom program is tracked in [#3156](https://github.com/1bit-MONSTER/engine/issues/3156). Until a
model moves, and for models with no Loom program, the llama.cpp fork with ggml-hrx (its Loom kernels)
and our HIP kernels serves it as the fallback. The NPU engine does not change ([hrx.md](hrx.md#direction-loom-on-the-gpu)).
