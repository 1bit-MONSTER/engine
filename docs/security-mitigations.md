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
# Security: public attacks on this stack, and what we do about each

This page lists published attacks that touch what a 1bit box runs, and what we do about each one: the Linux kernel and
its AMD drivers, AMD firmware, llama.cpp, Lemonade, the models you download, the tools a model can call, the boot chain
and the update channel. Every row links its public advisory and the change, check or setting in this repository that
answers it. **Open** means we have no fix of our own yet. Last reviewed **2026-12-05**, against release v2026.50.

To report a problem, see [SECURITY.md](../SECURITY.md): use private reporting, not a public issue.

## The table

| attack (public reference) | what we do | evidence | status |
|---|---|---|---|
| A USB storage device attacks the kernel during the automatic scan ("usb2shell", [CVE-2026-98232](https://www.cve.org/CVERecord?id=CVE-2026-98232)) | The shipped kernel (`v7.4-rc4` plus our patches) contains the upstream fix `3d676e458fe0`. The release check reads it from a pinned CVE table and fails closed on a pre-release kernel | [config/kernel.config](../config/kernel.config), `os/mini/release-check.sh` (`kernel_cve_row`), engine [#3727](https://github.com/1bit-MONSTER/engine/issues/3727), [#3771](https://github.com/1bit-MONSTER/engine/pull/3771), [#3781](https://github.com/1bit-MONSTER/engine/pull/3781), [#3790](https://github.com/1bit-MONSTER/engine/pull/3790) | fixed |
| IPv4 option use-after-free, remote ([CVE-2026-98432](https://www.cve.org/CVERecord?id=CVE-2026-98432)) | Fix `e3f33b0a1d89` is in `v7.4-rc4`; the release check pins a row for it | same CVE table | fixed |
| GPU compute driver (amdkfd) leaks memory or other processes' details ([CVE-2026-97496](https://www.cve.org/CVERecord?id=CVE-2026-97496), [CVE-2026-97422](https://www.cve.org/CVERecord?id=CVE-2026-97422), [CVE-2026-99867](https://www.cve.org/CVERecord?id=CVE-2026-99867)); oversized amdgpu submissions ([CVE-2026-99869](https://www.cve.org/CVERecord?id=CVE-2026-99869)) | Each fix commit (`7ef144458f48`, `92a8dba246d3`, `2e0f334f5c71`, `ba4c3c202919`) is an ancestor of `v7.4-rc4`, the base of the shipped kernel | [config/kernel.config](../config/kernel.config) | fixed |
| AMD IOMMU reads past its device table ([CVE-2026-99591](https://www.cve.org/CVERecord?id=CVE-2026-99591), kernel side of [AMD-SB-3060](https://www.amd.com/en/resources/product-security/bulletin/amd-sb-3060.html) / CVE-2024-21963) | Fix `6e2213dae78b` is an ancestor of `v7.4-rc4`. The firmware side is in the BIOS row below | [config/kernel.config](../config/kernel.config) | fixed in the kernel |
| NPU driver (amdxdna) use-after-free bugs ([CVE-2026-68380](https://www.cve.org/CVERecord?id=CVE-2026-68380), [CVE-2026-139774](https://www.cve.org/CVERecord?id=CVE-2026-139774)) | We build amdxdna from our amd/xdna-driver pin `5b5686e1` (the driver lives under `drivers/accel/amdxdna`), and that pin carries both fixes (`9b744f8d`, `3251565f`) | engine [#3796](https://github.com/1bit-MONSTER/engine/pull/3796) | fixed |
| NPU driver (amdxdna): use-after-free through flink import of a buffer object ([CVE-2026-139702](https://www.cve.org/CVERecord?id=CVE-2026-139702)) | Our pin of amd/xdna-driver (`5b5686e1`) refuses a flink import from another client with `-EPERM` before the buffer object is used | `drivers/accel/amdxdna/amdxdna_gem.c:938-943` at `5b5686e1` (from `f457da17`) | not affected |
| NPU driver (amdxdna): an unprivileged mmap and `MADV_DONTNEED` reach a kernel `BUG_ON` ([CVE-2026-74716](https://www.cve.org/CVERecord?id=CVE-2026-74716)) | The driver's own fault handler for these mappings inserts pages with `vmf_insert_page()`, not `vmf_insert_pfn()`, so the `BUG_ON` path can't be reached | `drivers/accel/amdxdna/amdxdna_gem.c:690-736` at `5b5686e1` (from `72e64a6b`) | not affected |
| AMD CPU and platform firmware: transient execution, IOMMU, RDSEED, microcode signature checks ([AMD-SB-4018](https://www.amd.com/en/resources/product-security/bulletin/amd-sb-4018.html), [AMD-SB-7073](https://www.amd.com/en/resources/product-security/bulletin/amd-sb-7073.html), [AMD-SB-7055](https://www.amd.com/en/resources/product-security/bulletin/amd-sb-7055.html), [AMD-SB-7033](https://www.amd.com/en/resources/product-security/bulletin/amd-sb-7033.html)) | These fixes ship in the board vendor's BIOS. AMD lists StrixHalo PI-FP11 **1.0.0.2d** as the fixed level for the newest of them. 1bit OS doesn't load CPU microcode itself | engine [#3831](https://github.com/1bit-MONSTER/engine/issues/3831) | **open**: update your BIOS |
| Crafted GGUF files overflow llama.cpp's parser or tokenizer ([GHSA-3p4r-fq3f-q74v](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-3p4r-fq3f-q74v), [GHSA-96jg-mvhq-q7q7](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-96jg-mvhq-q7q7), [GHSA-vgg9-87g3-85w8](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-vgg9-87g3-85w8), [GHSA-7rxv-5jhh-j6xx](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-7rxv-5jhh-j6xx), [GHSA-8wwf-w4qm-gpqr](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-8wwf-w4qm-gpqr)) | Our llama.cpp fork pin contains every fix (`b8146`, `b7824`, `26a48ad`, `b5721`, `b5662`): GitHub's compare shows the release pin `8128e5ce8404` ahead of each | `third_party/llama.cpp` gitlink | fixed |
| llama-server: out-of-bounds write through `n_discard` ([GHSA-8947-pfff-2f3c](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-8947-pfff-2f3c)); RPC backend remote code execution ([GHSA-j8rj-fmpv-wcxw](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-j8rj-fmpv-wcxw)) | Both fixes (`c78fb90`, `b8492`) are in the pin. `1bit serve` binds `127.0.0.1` unless told otherwise | `app/serve.cpp` (`host = "127.0.0.1"`), [SECURITY.md](../SECURITY.md) | fixed |
| A web page drives a local model server through your browser (DNS rebinding, cross-site POST) | `1bit serve` checks the Host header for loopback names and refuses cross-origin writes | `app/http_guard.h`, engine [#322](https://github.com/1bit-MONSTER/engine/pull/322) | fixed |
| Anyone on your network uses the model API | Lemonade on 1bit OS listens on the LAN and needs no key by default, so its web UI and mobile app work out of the box. Console menu item 1 turns on an API key. Every other inbound port is dropped. Since v2026.49.0, Lemonade needs its admin key for REST calls that set backend arguments | [Install 1bit OS](install.md), `os/v3/puppy/embed/etc/init.d/zz-onboard-ports`, [Lemonade v2026.49.0](https://github.com/lemonade-sdk/lemonade/releases/tag/v2026.49.0) | your choice: turn the key on |
| Lemonade Server advisories | None published as of 2026-12-05 ([lemonade-sdk/lemonade advisories](https://github.com/lemonade-sdk/lemonade/security/advisories)). We track the weekly Lemonade release | `config/lemonade-pin.json` | none known |
| Malicious model files that run code when loaded (pickle: [CVE-2025-32434](https://www.cve.org/CVERecord?id=CVE-2025-32434), [CVE-2025-1716](https://www.cve.org/CVERecord?id=CVE-2025-1716)) | `1bit serve` loads GGUF files and model packs, never pickle: there is no `torch.load` or `pickle.load` anywhere in the repository | `app/`, `npu/`, `tools/` | not exposed |
| A model pack names a file outside itself and the importer reads it | Refused by name: a pack path must be relative and stay inside the pack, with a test that fails if the guard is removed | `npu/path_guard.h`, `tests/pack_path_guard_test.cpp`, engine [#3699](https://github.com/1bit-MONSTER/engine/pull/3699) | fixed |
| A chat template in the model file rewrites the conversation or runs code (template injection, [CVE-2024-34359](https://www.cve.org/CVERecord?id=CVE-2024-34359) in llama-cpp-python) | Every load prints the template's sha256 and compares it with a compiled-in pin. A mismatch is a warning by default and a refusal with `--template-pin-strict`. llama.cpp renders templates with its own engine, not Python's Jinja2 | [Serve: chat template](serve.md), engine [#1089](https://github.com/1bit-MONSTER/engine/pull/1089) | mitigated |
| Prompt injection makes an agent run commands (examples: [CVE-2025-54135](https://www.cve.org/CVERecord?id=CVE-2025-54135), [CVE-2025-68144](https://www.cve.org/CVERecord?id=CVE-2025-68144)) | `1bit serve` runs no tools by default. The project manager (`--pm`, opt-in) runs only allowlisted commands, splits them into argv without a shell and refuses shell syntax by name. A plan is not sandboxed: it writes to its work directory | [Project manager](pm.md), engine [#3719](https://github.com/1bit-MONSTER/engine/pull/3719), [#3721](https://github.com/1bit-MONSTER/engine/pull/3721) | partial |
| Secure Boot bypass through shim ([CVE-2023-40547](https://www.cve.org/CVERecord?id=CVE-2023-40547)) | 1bit OS boots shim 15.8 (SBAT `shim,4`), which carries the fix. The kernel and our out-of-tree modules are signed, and the release check records whether Secure Boot was on at boot | `os/v3/puppy/sign-vmlinuz.sh`, `os/mini/release-check.sh` (`secureboot` row) | fixed |
| A release host serves an old, genuinely signed image (rollback) | `1bit-update --latest` reads the tag inside the verified image and installs only that release, and only if it is newer than the running one | `os/v3/puppy/embed/usr/local/bin/1bit-update`, engine [#3454](https://github.com/1bit-MONSTER/engine/pull/3454), [Update trust](update-trust.md) | fixed |
| A tampered or substituted image | `SHA256SUMS` is signed with Ed25519, and the image is checked against the same bytes the signature covers. From v2026.50 the key is `release-v3` (`47258f67b0b850cf6efe331957a6cdbac32a1212f04e290c95dfbaba69fb582b`), and the release check fails a box that still carries the retired key | `tools/release_sign.py`, engine [#3442](https://github.com/1bit-MONSTER/engine/pull/3442), [#3827](https://github.com/1bit-MONSTER/engine/pull/3827) | fixed |
| A release host hides newer releases (freeze) | Not prevented: the release list itself isn't signed. `1bit-update --check` says so on every run | [Update trust](update-trust.md), engine [#3448](https://github.com/1bit-MONSTER/engine/issues/3448) | **open** (RFC) |
| A default root password from the base distribution | The image ships root with no usable password, and the release check has a row for it | `os/v3/puppy/lock-root-password.sh`, engine [#3552](https://github.com/1bit-MONSTER/engine/pull/3552) | fixed |
| Code-scanning findings in our own code | All 85 CodeQL alerts triaged and each disposition recorded. The real ones are fixed: a pack path traversal, integer overflows, run-log path handling | engine [#3699](https://github.com/1bit-MONSTER/engine/pull/3699), [#3721](https://github.com/1bit-MONSTER/engine/pull/3721) | fixed |

## What you can do

- Keep your BIOS current. The AMD CPU and platform fixes above reach the machine only that way.
- Leave Secure Boot on.
- Turn on the Lemonade API key (console, menu item 1) if your network isn't yours alone.
- Update with `1bit-update --latest`. On v2026.49, do the one-time re-key step in the
  [v2026.50 release notes](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.50) first.
- Download models from sources you trust, and use `--template-pin-strict` where a model must be exactly the one that was
  validated.
