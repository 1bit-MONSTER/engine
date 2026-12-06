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
# Licences: third-party software on the images

Two images come out of `os/`, and both carry other projects' programs next to the engine. **1bit OS**
is the Puppy appliance (`os/v3/puppy/`): next to the engine it carries Puppy's own tree
(GPL-2.0-or-later) and the packages its recipe builds, and each recipe's licences are carried into the
built image ([os/v3/puppy/README.md](v3/puppy/README.md)). The **`os/mini`** image
(`os/mini/mkimage.sh`, the CI/VM target, not 1bit OS) carries
Lemonade and its backends, Mesa's Radeon Vulkan driver, LLVM, BusyBox, Dropbear, the Linux kernel
and firmware, and the Ubuntu system libraries those programs link. Each keeps its own license.
This file lists them, with the release on the image, the license and where its source is. It was
written from the licenses inside each release archive, or the upstream repository at that tag
where the archive has none (reviewed 2026-10-03, Lemonade fork pin b333eb0, its
`backend_versions.json` sha256 13bab8dbf87b12e2...).

On the image:

| Where | What |
|---|---|
| `/usr/share/licenses/1bit-os/` | this file, the engine's `LICENSE` and `NOTICE`, the closed binaries' `LICENSE-BINARY` and `NOTICE-BINARY`, Lemonade's license (`lemonade-LICENSE`), the ROCr HSA runtime license, and `packages.txt`: every Ubuntu package the image takes files from, with its exact version |
| `/usr/share/doc/<package>/copyright` | the Ubuntu copyright file of each of those packages |
| `/usr/share/common-licenses/` | the GPL, LGPL, Apache, MPL and other texts those copyright files refer to |
| `/data/lemonade/licenses/<recipe>/` | per Lemonade backend: `SOURCE` (project, release, licenses, source) and the license texts its release archive leaves out (from `os/licenses/<recipe>/`) |
| `/data/lemonade/cache/bin/<recipe>/<backend>/` | the backends themselves, with the license files their archives hold |
| `/opt/lemonade/bin/resources/web-app/renderer.bundle.js.LICENSE.txt` | the licenses of the JavaScript bundled into Lemonade's web app |

A backend ships only when `os/licenses/<recipe>/SOURCE` says `Ship: yes`; mkimage.sh stops on
any other backend in `LEMONADE_BACKENDS`.

**1bit OS also carries Mesa's Radeon Vulkan driver (RADV)**, so Lemonade's Vulkan backends run on the GPU: Ubuntu
resolute-updates' `mesa-vulkan-drivers` 26.0.8-1ubuntu0.3 (the base's own Mesa build), pinned by sha256 in
`os/v3/puppy/radv.pin` and taken by `stage-radv.sh`: `libvulkan_radeon.so`, its ICD file
`/usr/share/vulkan/icd.d/radeon_icd.json` and the package's copyright at `/usr/share/doc/mesa-vulkan-drivers/copyright`.
License MIT (some files BSD, Khronos, SGI). Not lavapipe or the other vendors' drivers. The Vulkan loader
(`libvulkan1` 1.4.341, Apache-2.0) and `libllvm21` were in the base already.

**1bit OS also carries what `python3 -m venv` needs to install pip**, so users can install Python wheels (AMD's IRON /
mlir-air) into a venv: from Ubuntu resolute, pinned by sha256 in `os/v3/puppy/python-venv.pin` and taken by
`stage-debs.sh`: `ensurepip` from `python3.14-venv` 3.14.4-1ubuntu0.2 (PSF-2.0, the Python stdlib the base already
carries), the pip 25.1.1 wheel from `python3-pip-whl` (MIT) and the setuptools 78.1.1 wheel from
`python3-setuptools-whl` (MIT), in `/usr/share/python-wheels/`, with those packages' copyright files.

## Lemonade's backends

Installed ahead of time by Lemonade's own installer (lemond `/api/v1/install`), from the release
assets its `backend_versions.json` pins. None of these archives holds model weights except
moonshine (its English tiny model, MIT); the others download models when used, under each
model's own license.

| Recipe:backend | Project (release asset source) | Release | License | Status |
|---|---|---|---|---|
| llamacpp:vulkan, llamacpp:cpu | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | b10825 | MIT (the ggml authors); vendored nlohmann/json and cpp-httplib MIT | ships: license notice |
| llamacpp-hrx:hrx | [ROCm/ggml-staging-automation](https://github.com/ROCm/ggml-staging-automation) | hrx-b69 | MIT (AMD); llama.cpp MIT; hrx-system Apache-2.0; ROCr NCSA; aqlprofile MIT; TheRock sysdeps: elfutils LGPL-3.0+/GPL-2.0+, libnl LGPL-2.1, numactl LGPL-2.1, libmnl LGPL-2.1+, libcap BSD-3-Clause/GPL-2.0, libdrm MIT, bzip2, xz 0BSD, SQLite public domain | ships: notices, LGPL source |
| whispercpp:vulkan, whispercpp:cpu | [lemonade-sdk/whisper.cpp-rocm](https://github.com/lemonade-sdk/whisper.cpp-rocm) (whisper.cpp) | v1.8.4 | MIT (the ggml authors) | ships: license notice |
| sd-cpp:vulkan, sd-cpp:cpu | [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) | master-843-462d675 | MIT (leejet; ggml); bundled libwebp and libwebm BSD-3-Clause (Google) | ships: license notices |
| kokoro:cpu | [lemonade-sdk/Kokoros](https://github.com/lemonade-sdk/Kokoros) (fork of lucasjinreal/Kokoros) | b17 | Apache-2.0 by README statement (no LICENSE file); statically links eSpeak NG, GPL-3.0-or-later, so the binary as a whole is GPL-3.0-or-later; espeak-ng-data GPL-3.0-or-later; ONNX Runtime MIT | ships: GPL-3.0 source |
| moonshine:cpu | [lemonade-sdk/moonshine-server-rocm](https://github.com/lemonade-sdk/moonshine-server-rocm) (moonshine-voice 0.0.62 + Lemonade's main.py, PyInstaller) | moonshine0.0.62 | moonshine-voice MIT (code and English tiny model); Lemonade Apache-2.0; Python PSF; numpy BSD-3-Clause with OpenBLAS BSD, libgfortran GPL-3.0+ with the GCC runtime exception, libquadmath LGPL-2.1+; websockets BSD-3-Clause; tqdm MPL-2.0 and MIT; certifi MPL-2.0; charset_normalizer MIT | ships: notices, LGPL/MPL source |
| onnxruntime:cpu | [lemonade-sdk/ort-server](https://github.com/lemonade-sdk/ort-server) | 0.3.7 | Apache-2.0, with ONNX Runtime MIT and the third-party licenses in its archive | ships: license notices |
| acestep:vulkan | [pwilkin/acestep.cpp](https://github.com/pwilkin/acestep.cpp) | v0.1.1 | MIT (the acestep.cpp authors); ggml MIT | ships: license notice |
| trellis:vulkan | [pwilkin/trellis.cpp](https://github.com/pwilkin/trellis.cpp) | v0.4.3 | MIT (Piotr Wilkin), added after the tag "as intended" (commit 6409621c); ggml MIT | ships: license notice |
| openmoss:vulkan | [pwilkin/openmoss](https://github.com/pwilkin/openmoss) | v0.3.0 | Apache-2.0; ggml and llama.cpp MIT | ships: license notice |
| thinksound:vulkan | [pwilkin/thinksound.cpp](https://github.com/pwilkin/thinksound.cpp) | v0.1.2 | none: no LICENSE in the repository at the tag or on main | **not shipped** |
| flm:npu | [ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM) | v1.0.6 | CLI MIT (AMD); NPU binaries closed, see below; bundled FFTW 3.3.10 GPL-2.0-or-later, XRT 2.25 Apache-2.0, Boost 1.83 BSL-1.0, zlib | **not shipped** |

Not shipped, and why:

- **thinksound** has no license. Without one, copying its binary is not permitted. It can ship
  once the author adds a license.
- **flm** (FastFlowLM's runtime) ships 26 prebuilt NPU libraries (`lib/lib*_npu.so`,
  `libq4_npu_eXpress.so`, ...) and 231 xclbins that have no source in the repository. At the
  v1.0.6 tag its README says these binaries are "completely free for any use, including commercial
  use", while `TERMS.md` at the same tag still calls them proprietary, patent-pending and free only
  below USD 10M annual revenue, and neither text grants redistribution in so many words. Its
  `flm-real` links those closed libraries and FFTW (GPL-2.0-or-later) into one program, which the
  GPL does not allow to be distributed. The engine's NOTICE also says the engine does not ship
  FastFlowLM's kernel binaries. Lemonade still downloads flm on the stick when a user asks for it.

`LEMONADE_BACKENDS` can still name them, but mkimage.sh refuses them until their `SOURCE` file
says `Ship: yes`.

## Lemonade and the engine

| Component | Release | License | Source |
|---|---|---|---|
| 1bit engine (`1bit`, its HRX llama-server) | this repository | Apache-2.0; third-party parts in [NOTICE](../NOTICE) | https://github.com/1bit-MONSTER/engine |
| 1bit NPU runtime (compiled into `1bit`) | `config/npu-runtime.config` pin | proprietary, Copyright 2026 bong-water-water-bong; see [NOTICE](../NOTICE) | not published |
| 1bit HIP kernels for HRX (code objects in the HRX llama.cpp, the fallback GPU route) | `config/gpu-kernels.config` pin | proprietary, Copyright 2026 bong-water-water-bong; see [NOTICE](../NOTICE) | not published |
| Lemonade (lemond, the lemonade CLI, the web app) | third_party/lemonade pin | Apache-2.0, Advanced Micro Devices, Inc.; web app bundle licenses in `renderer.bundle.js.LICENSE.txt` | https://github.com/1bit-MONSTER/lemonade |
| ROCr HSA runtime (TheRock, for HRX) | the build's ONEBIT_HRX_LIBHSA | University of Illinois/NCSA | https://github.com/ROCm/ROCR-Runtime, https://github.com/ROCm/TheRock |

## The board driver and the SMU tool

The appliance controls its fans and its power profile on the boards it knows: an out-of-tree driver for
the board's embedded controller, and (when the build machine has it) the tool that sets the SMU power
limits. Both are shipped with their licences, and the driver also with its source.

| Component | Release | License | Source |
|---|---|---|---|
| `ec_su_axb35` (fan curve, EC temperature, EC power mode on the AXB35-02 board) | commit `f62c2c228959a08683273a26ef3afd8991e69f6d`, built for the image kernel by `os/mini/mkimage.sh` | GPL-2.0-only | `os/licenses/ec_su_axb35/` in this repository; the same source is installed in the image at `/usr/share/licenses/1bit-os/ec_su_axb35/src`; upstream https://github.com/cmetz/ec-su_axb35-linux |
| `ryzenadj` (sets the SMU power limits; `/opt/1bit/ryzenadj` in the image) | **pinned v0.19.0**, commit `ea71739b4a3e1a0a624dfd1c9c268a31cb2a4182`, built by `os/mini/mkimage.sh` from the source in `os/licenses/ryzenadj` | LGPL-3.0, Copyright Jiaxun Yang and the RyzenAdj contributors | `os/licenses/ryzenadj/` in this repository (LICENSE, SOURCE, and the tag's source verbatim); the same source is installed in the image at `/usr/share/licenses/1bit-os/ryzenadj/src`; upstream https://github.com/FlyGoat/RyzenAdj |

## Node.js (1bit OS only)

1bit OS carries Node.js and npm so that `lemonade launch <agent>` can follow the install hint it prints
(`npm i -g <agent>`) for the agents that are distributed through npm (engine#3310). The release is the
official build, unmodified apart from npm's global config; the agents themselves are not in the image (a
user downloads them from the npm registry, with network, under their own licences).

| Component | Release | License | Source |
|---|---|---|---|
| Node.js with npm (`/usr/local/lib/nodejs`, wrappers `node`, `npm`, `npx`, `corepack` in `/usr/local/bin`) | **pinned v24.22.3** LTS, `node-v24.22.3-linux-x64.tar.xz` sha256 `4f2b175a6d53a5c6...` (`os/v3/puppy/pin.txt`), staged by `os/v3/puppy/stage-node.sh` | MIT (Node.js contributors); the bundled dependencies' licences (V8, libuv, OpenSSL, ICU, npm Artistic-2.0, and the rest) are in the release's LICENSE | `os/licenses/nodejs/` (LICENSE, SOURCE); the same LICENSE is in the image at `/usr/local/lib/nodejs/LICENSE`; https://nodejs.org/dist/v24.22.3/node-v24.22.3.tar.gz |

## The Loom route (1bit OS; the Loom tools also in every engine package)

1bit OS carries the Loom route's server and the Loom cards for the models whose route is gated
(`config/loom-routes.json`, engine#3350). The weights are not in the image: a card names them, and the catalogue
pull downloads them on the user's request.

| Component | Release | License | Source |
|---|---|---|---|
| hrx-loom: `loom-serve`, `libiree.so`, `libloomc.so` (`/opt/1bit-package/loom`) | the wheel `config/loom.config` pins (hrx_loom 0.3.0 for rc1, sha256 `6252bb0df2623511...`), staged by `os/v3/puppy/stage-loom.sh` | Apache-2.0 WITH LLVM-exception (AMD ROCm hrx-system) | `os/licenses/hrx-loom/` (LICENSE, SOURCE); https://github.com/ROCm/hrx-system at v0.3.0 |
| hrx-loom: `loom-fetch` (hrx-loom's own fetcher, `loom.model.fetch_main`) and the Python package `loom` (`/opt/1bit-package/loom/loom-fetch`, `loom/python/`; also every release tarball and .deb/.rpm/pacman package as `loom/`) | the same pinned wheel, staged by `scripts/stage-loom-tools.sh`; runs on the system Python 3.14 with `-I -S` (no system package) | Apache-2.0 WITH LLVM-exception | as above; `os/licenses/loom-tools/SOURCE` |
| loom-fetch's dependencies, hrx-loom's `hf` extra (`loom/python/`): anyio 4.16.0, click 8.5.1, filelock 4.3.3, fsspec 2026.9.0, h11 0.16.0, hf_xet 1.8.0 (native, abi3), httpcore2 2.18.0, httpx2 2.18.0, huggingface_hub 2.6.0, idna 3.21, packaging 26.4, PyYAML 6.0.4 (cp314), tqdm 4.70.1, truststore 0.10.5, typing_extensions 4.16.0 | the PyPI wheels `config/loom-tools.config` pins by sha256 and size (resolved 2026-12-06 for cp314), unpacked unmodified | MIT (anyio, filelock, h11, PyYAML, truststore); BSD-3-Clause (click, fsspec, httpcore2, httpx2, idna); Apache-2.0 (hf_xet, huggingface_hub); Apache-2.0 OR BSD-2-Clause (packaging); PSF-2.0 (typing_extensions); **MPL-2.0 AND MIT (tqdm)**: file-level copyleft, shipped unmodified as source, the same terms as moonshine's tqdm above | each wheel's own licence files in `loom/licenses/<name>/`, the set in `loom/licenses/WHEELS`; `os/licenses/loom-tools/SOURCE`; https://pypi.org/ |
| Loom card Inkling-2-Mini-NVFP4-MXFP8-loom (/opt/1bit-package/loom-cards) | 1bit-MONSTER's card at d5c97f95 (public HF repo; the payload carries it), 17 files pinned in os/v3/puppy/loom-cards.pin; = the mainline re-card afcb64b0 (base loom-fun r8 4e018e88) + native NVFP4/MXFP8 kernels (generated by 1bit-MONSTER loom-kernels) reading layers 20-23's published MXFP8 experts | Apache-2.0, every file (the card's LICENSE and NOTICE ship with it; base card by Geramy Loveless, programs derive from Loom / hrx-loom-library, MIT); the weights, the DSpark drafter and the MXFP8 expert subset it names (Apache-2.0) are downloaded, not shipped |
| Loom cards Qwen3-4B-GGUF-loom, Qwen3.5-4B-GGUF-loom (/opt/1bit-package/loom-cards) | 1bit-MONSTER's cards at cbcad87c / 31e3982a (public HF repos; stock loom-skills kit, hrx-loom 0.3.0), every file pinned in os/v3/puppy/loom-cards.pin | Apache-2.0 (cards), MIT (programs, Loom Fun contributors) | os/licenses/loom-cards/SOURCE |
| Loom cards loom-fun/unsloth-Qwen3.8-27B-UD-Q4_K_XL, unsloth-Qwen3-0.6B-loom, unsloth-Qwen3-8B-loom, unsloth-Qwen3-4B-Instruct-2507-loom; 1bit-MONSTER Qwen2.5-Coder-1.5B/7B-Instruct-GGUF-loom (/opt/1bit-package/loom-cards) | public HF cards (stock loom-skills kit, built for hrx-loom 0.2.0, tested on the image's 0.3.0), every file pinned in os/v3/puppy/loom-cards.pin | MIT (loom-fun cards; Coder programs), Apache-2.0 (Coder cards) | os/licenses/loom-cards/SOURCE |
| Loom cards loom-draft/bartowski-Qwen2.5-0.5B-Instruct-loom, unsloth-Qwen3.5-0.8B-loom, ggml-org-Qwen3-1.7B-loom, XHToken-Spark-X2.5-4B-loom, unsloth-Qwen3-VL-4B-Instruct-loom, bartowski-Mellum2.1-12B-A2.5B-Thinking-loom, bartowski-granite-3.1-1b-a400m-instruct-loom, ggml-org-SmolLM3-3B-loom, bartowski-Phi-3.5-mini-instruct-loom (/opt/1bit-package/loom-cards) | public HF community cards (stock loom-skills kit, built for hrx-loom 0.2.0), gated in engine#3840 batch 1, every file pinned in os/v3/puppy/loom-cards.pin | MIT (loom-draft cards) | os/licenses/loom-cards/SOURCE |
| Loom card loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom (/opt/1bit-package/loom-cards) | public HF community card (loom-skills workflow, built for hrx-loom 0.3.0), gated in engine#3840, every file pinned in os/v3/puppy/loom-cards.pin | Apache-2.0 (the card's licence field) | os/licenses/loom-cards/SOURCE |

## System software from Ubuntu

mkimage.sh copies these from the build machine (Ubuntu 26.04), unmodified, and records the exact
package versions in `/usr/share/licenses/1bit-os/packages.txt`. The versions below are the ones on
the machine this list was made on.

| Component | Ubuntu package | Version | License |
|---|---|---|---|
| Mesa Radeon Vulkan driver (RADV) | mesa-vulkan-drivers | 26.0.8-1ubuntu0.3 | MIT (some files BSD, Khronos, SGI) |
| LLVM (libLLVM, used by RADV) | libllvm21 | 21.1.8-6ubuntu1 | Apache-2.0 WITH LLVM-exception |
| Vulkan loader | libvulkan1 | 1.4.341.0-1 | Apache-2.0 |
| BusyBox | busybox-static | 1.37.0-7ubuntu1 | GPL-2.0-only |
| Dropbear SSH, libtomcrypt, libtommath | dropbear-bin, libtomcrypt1, libtommath1 | the Ubuntu archive's | MIT; public domain / WTFPL; Unlicense |
| QR code generator, for the console menu's "Open on your phone" (`/bin/qrencode`) | qrencode, libqrencode4 | 4.1.1-2build1 | LGPL-2.1-or-later (LICENSE and SOURCE in `os/licenses/qrencode/`; the Debian packaging is public domain) |
| GNU C library | libc6 | 2.43-2ubuntu2.4 | LGPL-2.1-or-later |
| GCC runtime (libstdc++, libgcc_s, libgomp) | libstdc++6, libgcc-s1, libgomp1 | 16-20260322-1ubuntu1 | GPL-3.0-or-later WITH GCC-exception-3.1 |
| libquadmath | libquadmath0 | 16-20260322-1ubuntu1 | LGPL-2.1-or-later |
| GNU Readline (pulled in for moonshine's Python) | libreadline8t64 | 8.3-4 | GPL-3.0-or-later |
| GnuTLS, Nettle, GMP, libidn2, libunistring, libtasn1 (curl's TLS stack) | libgnutls30t64, libnettle8t64, libhogweed6t64, libgmp10, libidn2-0, libunistring5, libtasn1-6 | as in packages.txt | LGPL-2.1+ / LGPL-3.0+ or GPL-2.0+ |
| elfutils libelf | libelf1t64 | 0.194-4 | LGPL-3.0-or-later or GPL-2.0-or-later |
| librtmp, keyutils, libsystemd, libcrypt | librtmp1, libkeyutils1, libsystemd0, libcrypt1 | as in packages.txt | LGPL-2.1-or-later |
| everything else (OpenSSL, zlib, zstd, xz, bzip2, curl, Kerberos, OpenLDAP, Cyrus SASL, libdrm, expat, libxml2, libffi, PCRE2, protobuf, SQLite, libwebsockets, ncurses, libedit, libbsd, libmd, brotli, nghttp2, libssh2, libpsl, p11-kit, util-linux libuuid, libcap, Wayland, X11 xcb libraries, libdisplay-info) | as in packages.txt | as in packages.txt | permissive (Apache-2.0, MIT, BSD, zlib, public domain and similar); each package's copyright file is on the image |
| Linux kernel and modules | the build's linux-image (scripts/build-kernel.sh) | third_party/linux pin | GPL-2.0-only WITH Linux-syscall-note |
| Firmware: gfx1151 MES (`amdgpu/gc_11_5_1_mes_2.bin.zst`, `gc_11_5_1_mes1.bin.zst`; replaces the package's two files, engine#3773) | linux-firmware, staged by `os/v3/puppy/stage-mesfw.sh` | **pinned** linux-firmware `7a4a30b05a99` (`os/v3/puppy/pin.txt`, `mesfw_*`) | LICENSE.amdgpu (pinned sha256 `57287259...`) with WHENCE's entries for the two files, on the image at `/usr/share/licenses/linux-firmware/LICENSE.amdgpu` and `WHENCE.amdgpu-mes` in the layer that carries the firmware; `cut.sh` refuses an image without them. Every other firmware file the layers ship gets its own notice the same way, below (engine#3901) |
| Firmware: amdgpu, amdnpu, MediaTek MT7925, Realtek RTL8125, and every other blob the layers carry from linux-firmware | linux-firmware-amd-graphics, linux-firmware-amd-misc, linux-firmware-mediatek, linux-firmware-realtek | **pinned** linux-firmware `7a4a30b05a99` for the notices (`os/v3/puppy/pin.txt`, `fwlic_*`); the blobs themselves are the base's | redistributable binary-only licences (LICENSE.amdgpu, LICENSE.amdnpu, LICENCE.mediatek, the r8169 notice). `os/v3/puppy/fw-licences.sh` maps every firmware file in a layer to its WHENCE entry, installs that entry and the LICENSES/ files it names in `/usr/share/licenses/linux-firmware/`, and `cut.sh` refuses an image that ships a blob whose licence is not there. The v2026.49 image carried none of these: the package copyright files were stripped (engine#3901) |
| Firmware: wireless-regdb `regulatory.db`, Intel SOF topologies, ea/ueagle-atm, brcm and other blobs linux-firmware's WHENCE does not cover | wireless-regdb, linux-firmware's Intel/other packages | as in packages.txt | the package's own copyright file, which the image still does not carry: `fw-licences.sh` counts these files and names them in `/usr/share/licenses/linux-firmware/WHENCE.uncovered` (fdrv: 674 of 4,092 firmware files at v2026.49), and `cut.sh` refuses an image where one is missing from that list (engine#3901 part 2) |
| AMD CPU microcode, family 1Ah (1bit OS only; early-loaded from a cpio in front of the initrd) | linux-firmware `amd-ucode/microcode_amd_fam1ah.bin`, staged by `os/v3/puppy/amd-ucode.py` | **pinned** linux-firmware `de45f8be`, sha256 `a6b22566f5aac770...` (`os/v3/puppy/pin.txt`) | AMD's redistributable binary licence (LICENSE.amd-ucode), in `os/licenses/amd-ucode/` and in the cpio beside the file |
| Mozilla CA certificates | ca-certificates | as in packages.txt | MPL-2.0 |

## Source for the GPL, LGPL and MPL components

The GPL and LGPL require that whoever distributes these binaries also makes their corresponding
source available; the MPL requires the same for its covered files. For each:

| Component | Corresponding source |
|---|---|
| Linux kernel | https://github.com/torvalds/linux at the commit third_party/linux pins, built with scripts/build-kernel.sh |
| BusyBox, glibc, GCC runtime, Readline, GnuTLS, Nettle, GMP, libidn2, libunistring, libtasn1, elfutils, librtmp, keyutils, systemd, libxcrypt, ca-certificates | the Ubuntu source packages at the versions in packages.txt (`apt-get source <package>=<version>`, https://launchpad.net/ubuntu/+source/<package>) |
| eSpeak NG in kokoro's `koko`, and Kokoros | https://crates.io/api/v1/crates/espeak-rs-sys/0.1.9/download (eSpeak NG as built into koko); https://github.com/lemonade-sdk/Kokoros/tree/b17 |
| TheRock sysdeps in llamacpp-hrx (elfutils, libnl, numactl, libmnl) | the upstream tarballs TheRock builds, https://github.com/ROCm/TheRock/tree/main/third-party/sysdeps/linux (elfutils 0.195, libnl 3.12.0, numactl 2.0.19, libmnl 1.0.5 at the time of this review) |
| libquadmath, libgfortran in moonshine | GCC, https://gcc.gnu.org |
| `ec_su_axb35` (the board driver in the image) | the source as shipped in `os/licenses/ec_su_axb35/src`, upstream https://github.com/cmetz/ec-su_axb35-linux at commit `f62c2c228959a08683273a26ef3afd8991e69f6d` |
| `ryzenadj` | the source as shipped in `os/licenses/ryzenadj/src`, upstream https://github.com/FlyGoat/RyzenAdj at tag v0.19.0 (commit `ea71739b4a3e1a0a624dfd1c9c268a31cb2a4182`), built by `os/mini/mkimage.sh` |
| certifi, tqdm in moonshine (MPL-2.0) | the covered files are on the image as shipped (Python source and cacert.pem); https://pypi.org/project/certifi/, https://pypi.org/project/tqdm/ |
