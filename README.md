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
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/1bit-logo-dark.svg">
    <img alt="1bit engine" src="assets/logo/1bit-logo.svg" width="290" height="60">
  </picture>
</p>

# 1bit engine: local LLM inference on AMD Strix Halo (Ryzen AI MAX+ 395)

<p align="center">
  <a href="https://github.com/1bit-MONSTER/engine/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/1bit-MONSTER/engine?label=release&labelColor=0e1217&color=1779e1"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-1779e1?labelColor=0e1217"></a>
  <a href="docs/architecture.md"><img alt="Platform: Strix Halo, gfx1151 + XDNA 2" src="https://img.shields.io/badge/Strix_Halo-gfx1151_%2B_XDNA_2-1779e1?labelColor=0e1217"></a>
  <a href="https://1bit.gg/"><img alt="Docs: 1bit.gg" src="https://img.shields.io/badge/docs-1bit.gg-1779e1?labelColor=0e1217"></a>
  <a href="https://huggingface.co/1bit-MONSTER"><img alt="Models on Hugging Face" src="https://img.shields.io/badge/models-Hugging_Face-1779e1?labelColor=0e1217"></a>
  <a href="https://github.com/lemonade-sdk/lemonade"><img alt="Lemonade embedded" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2F1bit-MONSTER%2Fengine%2Fmain%2Fconfig%2Flemonade-pin.json&query=%24.lemonade&label=Lemonade%20embedded&labelColor=0e1217&color=1779e1"></a>
  <a href="https://discord.gg/fa5m4Vawpa"><img alt="Discord" src="https://img.shields.io/badge/chat-Discord-1779e1?labelColor=0e1217"></a>
</p>

One binary to rule them all. The 1bit engine is a model-agnostic local LLM inference engine for the AMD Ryzen AI
MAX+ 395 (Strix Halo) on Linux. It serves models on the Radeon 8060S iGPU through AMD's HRX runtime and Loom model
programs, and on the XDNA 2 NPU through our own NPU runtime, as a backend of AMD's
[Lemonade Server](https://github.com/lemonade-sdk/lemonade) and its OpenAI-compatible API. Boot a USB stick, and the
machine serves local LLMs on its GPU and NPU.

## Get started

1. Download `1bit-os-<version>.img.zst` and `SHA256SUMS` from the
   [latest release](https://github.com/1bit-MONSTER/engine/releases/latest).
2. Verify it, unpack it, and write it to the whole USB disk (16 GB or more; `/dev/sdX` is the stick, not a partition):

   ```sh
   sha256sum -c SHA256SUMS --ignore-missing
   zstd -d 1bit-os-<version>.img.zst
   sudo dd if=1bit-os-<version>.img of=/dev/sdX bs=4M conv=fsync status=progress
   ```

3. Boot from the stick. Secure Boot can stay on once our key is enrolled ([docs/install.md](docs/install.md)).
4. Lemonade comes up with its catalog and web UI. To keep the system, run `1bit-install <disk> --yes` from the live
   session. Clients: [docs/clients.md](docs/clients.md). Updates: `sudo 1bit-update --latest` ([docs/os-v3.md](docs/os-v3.md)).

Already running Lemonade on Ubuntu? The `lemonade-onebit` package from the release adds the engine as a Lemonade
backend ([docs/lemonade.md](docs/lemonade.md)).

## What runs where

| device | route | details |
|---|---|---|
| Radeon 8060S iGPU (`gfx1151`) | Loom model programs on HRX, through `loom-serve` behind `1bit serve`, for each model that passed the Loom gate | [docs/loom-route.md](docs/loom-route.md) |
| Radeon 8060S iGPU (`gfx1151`) | every other GGUF: our llama.cpp fork on HRX (ggml-hrx), the fallback | [docs/hrx.md](docs/hrx.md) |
| XDNA 2 NPU | our own NPU runtime: Q4NX packs and Ryzen AI NPU packs | [docs/npu.md](docs/npu.md) |

The models we measured on the hardware, with their numbers, are in [docs/models.md](docs/models.md).

## Milestones

| when | what |
|---|---|
| 2026-10-04 | The engine becomes HRX + the NPU engine, embedded in Lemonade |
| 2026-11-02 | 1bit OS becomes a Puppy Linux appliance that boots from a stick with Secure Boot on |
| 2026-11-21 | The GPU route starts moving to Loom, one gated model at a time |
| 2026-11-22 | [v2026.47](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.47), the first published release |
| 2026-11-23 | [v2026.48](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.48): the stick boots itself, and the NPU chats from the Lemonade page |

Every milestone, with its pull requests: [docs/milestones.md](docs/milestones.md).

## Links

[Docs](https://1bit.gg/) · [Models](https://huggingface.co/1bit-MONSTER) · [Benchmarks](https://1bit.gg/models.html) ·
[Blog](https://1bit.gg/blog.html) · [Discord](https://discord.gg/fa5m4Vawpa) · [Releases](https://github.com/1bit-MONSTER/engine/releases) ·
[Contributing](CONTRIBUTING.md)

Before a model goes to Hugging Face: [docs/publishing-gate.md](docs/publishing-gate.md) — GGUF + recipe, a Loom card
or a recorded `no-loom-yet`, measured quality/speed rows, the licence obligations, and the measured sweet spot
(`tools/hf_release_check.py` audits a published repo against it; [the audit of what we shipped](https://github.com/1bit-MONSTER/engine/issues/3723)).

## License

The source code in this repository is Apache-2.0 ([LICENSE](LICENSE)). The release binaries also carry compiled
components built outside this repository; which ones, and under which licence, is listed in [NOTICE-BINARY](NOTICE-BINARY)
([1bit Binary License](LICENSE-BINARY), [docs/releases.md](docs/releases.md#private-components)).
How to credit the engine: [docs/credits.md](docs/credits.md).

## Thank you

**[Osmantic / ODS](https://github.com/Osmantic/ODS) comes first.** ODS introduced me to vibecoding, and that is where all
of this started. **The Lemonade team and AMD's developers:** [Lemonade](https://github.com/lemonade-sdk/lemonade) is where
this engine runs, and AMD's XDNA driver and XRT, IRON and Peano, HRX and Loom, and their llama.cpp integration are what it is
built on, with the Loom model programs [loom-fun](https://github.com/loom-fun) publishes for Strix Halo. Every project, in order
of importance: [docs/credits.md](docs/credits.md); every license: [NOTICE](NOTICE).
