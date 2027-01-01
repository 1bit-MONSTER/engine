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

# 1bit engine

Run local GGUF models on Linux and Windows x64 with `1bit serve`. On Linux, [Lemonade](docs/lemonade.md) embeds 1bit for supported models. Connect an [OpenAI-compatible client](docs/clients.md) or try 1bit OS on AMD Strix Halo.

**[Stable downloads](https://github.com/1bit-MONSTER/engine/releases/latest)** · **[Try v2026.53-rc2](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.53-rc2)** · [Documentation](https://1bit.gg/) · [Models](https://huggingface.co/1bit-MONSTER) · [Benchmarks](https://huggingface.co/spaces/1bit-MONSTER/weekly-milestones) · [Wiki](https://github.com/1bit-MONSTER/engine/wiki)

## What runs where

| Your setup | Start here |
| --- | --- |
| Windows x64 | Extract the whole RC2 ZIP. Keep `1bit.exe` beside its DLLs. |
| Linux x86-64 | Choose DEB, RPM or the portable archive. RC2 also includes an Arch package. |
| Lemonade on Linux | Use the OneBit archive with the engine and service bundled together. |
| AMD Strix Halo | [Boot 1bit OS from USB](docs/install.md) to try the Puppy Linux appliance with Radeon 8060S and XDNA 2 support. |

## Get started

With the engine installed, replace the example path with a compatible GGUF file you already have. Start on CPU.

```sh
1bit serve -m /path/to/model.gguf --device cpu --ctx-size 4096 --port 8080
```

On Windows, open PowerShell in the extracted engine directory.

```powershell
.\1bit.exe serve -m "C:\Models\model.gguf" --device cpu --ctx-size 4096 --port 8080
```

Open `http://127.0.0.1:8080/v1/models` to check the server. [Compare measured results](docs/models.md) before choosing a hardware backend.

> **Qwen4 on Loom** — Keep the bundled card on checkpoint `252c8a4e`. The newer `e1bd2361` layout can cause GPU faults. See the [RC2 notes](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.53-rc2) for verification and setup.

## Links

[Join Discord](https://discord.gg/fa5m4Vawpa) or [open an issue](https://github.com/1bit-MONSTER/engine/issues/new). Include your OS, hardware, engine version, model filename and the first error. Remove private prompts and keys.

[Contribute](CONTRIBUTING.md) · [Model publishing guide](docs/publishing-gate.md) · [Credits](docs/credits.md)

## Milestones

[RC1](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.53-rc1) shipped the Strix Halo image. [RC2](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.53-rc2) adds the full Linux distribution and native Windows x64. See the [timeline](docs/milestones.md).

## License

Source code uses [Apache-2.0](LICENSE). Distributed binaries include [additional components](NOTICE-BINARY) covered by the [1bit Binary License](LICENSE-BINARY). See the [release details](docs/releases.md#private-components) and [notices](NOTICE).

## Thank you

[Osmantic / ODS](https://github.com/Osmantic/ODS) introduced me to vibecoding and got this project started. Thanks to the [Lemonade team](https://github.com/lemonade-sdk/lemonade), AMD’s developers and [loom-fun](https://github.com/loom-fun). See the [full credits](docs/credits.md).
