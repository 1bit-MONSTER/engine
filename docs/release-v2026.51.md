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
# v2026.51 release notes: llama-server in 1bit

Technical notes for the v2026.51 release on the Ryzen AI MAX+ 395 (Strix Halo): what changed, measured results, known limits, update steps and assets.

The detail behind the [v2026.51 release](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.51)
(engine `79315fb64965`, tagged 21 Dec 2026) and its [announcement](https://1bit.gg/blog-v2026.51-release.html):
what changed, how it was tested on a Ryzen AI MAX+ 395 (Strix Halo, 128 GB), the known limits with their
workarounds, and the release assets. The release history is in [releases.md](releases.md); the previous release is
[v2026.50](release-v2026.50.md), the serving flags are in [serve.md](serve.md) and the signing and update checks
in [update-trust.md](update-trust.md).

Cut from main at `79315fb64965` (610 commits since v2026.50). Signed with `release-v3` — the same key
v2026.50 introduced, so no key step on update.

## What changed in 1bit v2026.51

- **The GGUF server runs inside `1bit`.** `1bit serve` embeds our llama.cpp server on the default in-process GGUF
  route: one process, built from the same tree and flags as the HRX child ([#4687](https://github.com/1bit-MONSTER/engine/pull/4687), [#4694](https://github.com/1bit-MONSTER/engine/pull/4694)). PLE runs there too ([#4693](https://github.com/1bit-MONSTER/engine/pull/4693)).
- **A Hugging Face safetensors directory is a served model kind.** Point `1bit serve` at the checkpoint directory;
  it converts once into the model cache, then serves ([#4683](https://github.com/1bit-MONSTER/engine/pull/4683), [#4690](https://github.com/1bit-MONSTER/engine/pull/4690)).
- **Whisper transcription**: `POST /v1/audio/transcriptions` ([#4158](https://github.com/1bit-MONSTER/engine/pull/4158)).
- **onnx2gguf** writes higher-precision ORT GenAI packages ([#4686](https://github.com/1bit-MONSTER/engine/pull/4686)).
- **`/v1/route`** reports whether the Vulkan route has earned its place, and `--route-order` is documented ([#4391](https://github.com/1bit-MONSTER/engine/pull/4391)).
- **Lemonade 2026.51.5** shipped in-system (pin `bd89208b5ce9`); the catalogue now sends Qwen2.5-VL to our HRX
  recipe ([#4621](https://github.com/1bit-MONSTER/engine/pull/4621)).
- **The distro packages carry the embedded server's libraries.** The first cut of this release did not: five of the
  six packages could not start `1bit`. The package proof caught it before release; the fix copies everything staged
  beside `1bit`, and a new test (`pack_needed_closure`) fails the build if a package ever lacks a library its
  binaries need ([#4696](https://github.com/1bit-MONSTER/engine/pull/4696)). The re-cut passes the proof 6 of 6.
- **Rollback after an update made by an older updater** restores a shadow directory that has no manifest ([#3960](https://github.com/1bit-MONSTER/engine/pull/3960)),
  which closes the v2026.50 known limit.
- **llama.cpp** pinned at `cfb4600b72da`, **hrx-system** at `aa5d8466f50f`.
- **21 Loom routes**, as in v2026.50. Nine of the cards ship as copies taken from the v2026.50 payload, each checked
  against its pinned sha256 and size, because their pinned revisions are no longer published.

## The NPU engine on XDNA 2: closed source

The NPU engine and its models are closed source. The catalogue ships three NPU entries: `Qwen3-0.6B-NPU-1bit`,
`Qwen3-1.7B-NPU-1bit` and `Qwen3-4B-NPU-1bit`. They are served through the same OpenAI-compatible API as every
other model, and each leaves the NPU after 600 s idle. In the release check, `Qwen3-0.6B-NPU-1bit` answered at
99.9 tok/s.

## How we tested it on the Ryzen AI MAX+ 395

Runs on this exact build (Ryzen AI MAX+ 395, Strix Halo, 128 GB) on 20 December 2026.

**Hardware gate** at the cut: every row passes, none skipped. Against full precision, Qwen3-0.6B measures a mean KL
divergence of 0.000003 with 99.95 % same top-1; ZAYA1-8B 0.001379 with 99.56 %.

**Lemonade LLM suite**: 32 tests pass, 3 skipped.

**Booted-image check.** The signed image was installed onto a development box with the shipped `1bit-update`, booted
under Secure Boot, and checked with `1bit-release-check` (`rows=73 pass=66 skip=4 fail=3`):

| row | result |
|---|---|
| secureboot, kernel | enabled; `7.4.0-rc4-1bit` |
| identity, payload-identity, sha256sums | pass (engine `a5fe4b72b1ed98b4`, lemond `2026.51.5`) |
| update-tools | release key `release-v3` |
| chat (LFM2-1.2B) | **116.8 tok/s** |
| chat-hrx (MiniCPM-V-4.6) | **240.9 tok/s** |
| chat-loom | pass (Inkling-2-Mini on loom-serve) |
| loom-routes | 21 routes, every card present |
| chat-npu (Qwen3-0.6B) | **99.9 tok/s** |
| bench (LFM2-1.2B, chat-short) | TTFT 35.8 ms, prefill 781.3 tok/s, decode 226.2 tok/s |
| hrx-placement | 2969 MiB default vs 4397 MiB on the upload arm |
| vulkan | RADV, ran a token |
| kernel CVE rows (7) | pass |

The three failing rows are that development box's own state, not the image: `privileged-groups` (a `sudo` grant on
the box), `base-modes` (the row scans the live filesystem, including the box's long-lived save layer) and
`hrx-recipe` (the row read a local proxy that listens on the Lemonade port there; Lemonade itself carries the
setting). On the clean v2026.50 release stick all three pass. Of the four skipped rows, three skip by design on that
box (`gguf`, `laya-auto`, `sealed-sig`); the fourth, `shadow`, we skipped by hand: see Known limits.

`1bit-update --rollback` then returned the box to its previous slot (exit 0, 85 files put back, GRUB default
restored).

## How to update to v2026.51

No key step this time: v2026.50 already carries `release-v3`, and this release is signed with the same key.

```sh
sudo 1bit-update --latest
```

## Known limits in v2026.51

- **An in-place update is slow on a system with a large save layer, and silent while it scans.** On the development
  box above (several hundred release files changed in the save layer, plus many local additions) the update took
  about 24 minutes on an idle machine and printed nothing during the scan. Let it finish. The listing mode
  `1bit-update --shadowed`, which the release check's `shadow` row calls, did not finish in 65 minutes there, so that
  row was not run to a verdict. A faster scan is in work.
- **Three release-check rows can fail because of the machine rather than the release**: `hrx-recipe`, `base-modes`
  and `privileged-groups`, as above.
- **Nine Loom cards are copies** of the v2026.50 payload's files (verified against the pins), because their pinned
  revisions are no longer published. A clean rebuild of the image needs those pins moved.
- **Five issues stay open:**
  - [#3723](https://github.com/1bit-MONSTER/engine/issues/3723) — publishing-gate audit: some published quantised files measure below the 95 % same-top-1 bar; their cards
    say so. Prefer the file a card names as its pick.
  - [#3741](https://github.com/1bit-MONSTER/engine/issues/3741) — not every catalogued model is proven on our routes yet.
  - [#3847](https://github.com/1bit-MONSTER/engine/issues/3847) — one binary, every format: most third-party formats are not yet load-proven to our bar. Use GGUF, or a
    native safetensors or ONNX checkpoint, when fidelity matters.
  - [#3849](https://github.com/1bit-MONSTER/engine/issues/3849) — Lemonade's container-only recipes are only partly proven natively.
  - [#3883](https://github.com/1bit-MONSTER/engine/issues/3883) — CUDA and Metal: planned, not shipped.
- [#4644](https://github.com/1bit-MONSTER/engine/issues/4644) (Nemotron-Labs-Cascade-3-30B-A3B on day 0) was closed on 21 December after a passing retest on main.
- **Landed after the cut, not in this release:** LoRA adapters in the embedded server ([#4697](https://github.com/1bit-MONSTER/engine/pull/4697)); single-role embedding and reranking, with a guard, in the embedded server ([#4698](https://github.com/1bit-MONSTER/engine/pull/4698), [#4701](https://github.com/1bit-MONSTER/engine/pull/4701)); the llama.cpp pin `004fa33c4` ([#4688](https://github.com/1bit-MONSTER/engine/pull/4688)); an admission fix for Nemotron-Labs-Cascade-3-30B-A3B ([#4692](https://github.com/1bit-MONSTER/engine/pull/4692)).
- **Secure Boot** needs a one-time key enrolment, as before. The full list is `KNOWN-ISSUES.md` on the image.

## Release assets for v2026.51

| file | sha256 |
|---|---|
| `1bit-os-v2026.51.img.zst` | `31a8cbb08703030c1d28257a26c154127b2289af862adb91d2f9a354d6411e2a` |
| `1bit-engine_2026.51_amd64.deb` | `6f6800e26d084edc08255d4bb71945c70672c258ab7ad383a43f25222c078275` |
| `1bit-engine-2026.51-1.x86_64.rpm` | `5a753d9022d4e8ea1975ffefb6a6d160b806da06f18fa01a82fbb531ec53ad51` |
| `1bit-engine-2026.51-1-x86_64.pkg.tar.zst` | `19a94814e862df01dc659d5ed67f60df292e41d91a1fa0e93852d748b94349f5` |
| `1bit-engine-2026.51-linux-x86_64.tar.zst` | `bf494aa5de0a77fd691205c456058cdb9e2b67e0ada8e84055232b2c69f6e4c7` |
| `lemonade-onebit-v2026.51-linux-x86_64.tar.zst` | `794b2946ee720e09a11915a9559cb566e533d0d786a4f40961e4d398db5bac55` |
| `SHA256SUMS` (signed: `SHA256SUMS.sig`, key release-v3) | `8f36c5c3471c57b641eb02d37c6fe5c520f08b9ebce48e4350c8dc3e640cc9f9` |

Unpacked, the image is exactly the `454700e2…` sha256, 9,128,902,656 bytes (`zstd -d` round-tripped).

## v2026.51 links

- Release: https://github.com/1bit-MONSTER/engine/releases/tag/v2026.51
- Announcement: https://1bit.gg/blog-v2026.51-release.html
- Previous release: [release-v2026.50.md](release-v2026.50.md)

## Frequently asked questions

### What is new in 1bit v2026.51?

The GGUF server runs inside `1bit serve` on the default in-process route, a Hugging Face safetensors directory is a served model kind, `POST /v1/audio/transcriptions` (Whisper) joins the OpenAI-compatible API, and the distro packages carry the embedded server's libraries.

### How do I update to v2026.51?

Run `sudo 1bit-update --latest` on an installed system. No key step is needed: v2026.50 already carries `release-v3` and this release is signed with the same key.

### Is v2026.51 signed?

The OS image is a signed image (booted under Secure Boot in the release check), and `SHA256SUMS` ships with a detached signature `SHA256SUMS.sig` made with the `release-v3` key. Check downloads with `sha256sum -c SHA256SUMS`.

### Is the NPU engine on Linux open source?

No. The NPU engine and its models are closed source; the NPU packs for Qwen3-0.6B, Qwen3-1.7B and Qwen3-4B are served through the same OpenAI-compatible API as every other model.

### What is NOT in v2026.51?

LoRA adapters ([#4697](https://github.com/1bit-MONSTER/engine/pull/4697)); single-role embedding and reranking, with a guard ([#4698](https://github.com/1bit-MONSTER/engine/pull/4698), [#4701](https://github.com/1bit-MONSTER/engine/pull/4701)); the llama.cpp pin `004fa33c4` ([#4688](https://github.com/1bit-MONSTER/engine/pull/4688)); and a Nemotron-Labs-Cascade-3-30B-A3B admission fix ([#4692](https://github.com/1bit-MONSTER/engine/pull/4692)) landed after the cut and ship next. CUDA and Metal are planned, not shipped.

## See also

- [v2026.51 release post](https://1bit.gg/blog-v2026.51-release.html)
- [v2026.50 release post](https://1bit.gg/blog-v2026.50-release.html) and [blog index](https://1bit.gg/blog.html)
- [Weekly milestones, 20 December](https://1bit-monster-weekly-milestones.static.hf.space/2026-12-20-v2026-51.html)
- [serve](serve.md) and [update trust](update-trust.md)
