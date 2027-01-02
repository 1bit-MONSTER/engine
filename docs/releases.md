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
# Releases

[Latest stable](https://github.com/1bit-MONSTER/engine/releases/latest) · [All downloads](https://github.com/1bit-MONSTER/engine/releases)

The [v2026.53-rc2 prerelease](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.53-rc2) adds native Windows x64 and Arch packages. RC1 was image-only. The owner approved a candidate-specific scope with unrelated Day-0 work deferred. Stable release policy is unchanged. Check the release notes for the signed distribution manifest and known limitations.

**1bit OS is the Puppy Linux appliance** (`ResolutePup64`, woof-CE on the Ubuntu 26.04 base, with
Lemonade and the engine embedded, our MOK-signed kernel, headless by default and a `desktop` boot
entry): [os/README.md](../os/README.md), [docs/os-v3.md](os-v3.md). The candidates below shipped the
BusyBox `os/mini` image under the name `1bit-os-<tag>.img.zst`; that image is the CI/VM target now, not
1bit OS. **[v2026.47](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.47) (22 Nov 2026) is the first published release**, and it carries the
Puppy appliance ([v2026.47](#v202647-22-nov-2026--the-first-published-release)); v2026.44 stays a draft.
The November 11, 2026 policy **held releases until every open engine issue was fixed**. The RC exception above applies only to the approved candidate. A model
release that ships inside one of those images is held by its own gate: [docs/publishing-gate.md](publishing-gate.md)
— GGUF + recipe, a Loom card or a recorded `no-loom-yet`, measured quality/speed rows, the licence
obligations, and the measured sweet spot; `tools/hf_release_check.py` audits a published repo against it.

The first release, **v2026.44**, is a **draft**: it is not published, and nothing is tagged — see
[v2026.44](#v202644-1-nov-2026--the-first-release-a-draft) for why, and for the candidate that replaces the one it was
built from.

1bit engine is pinned upstream: every backend it builds is a submodule at a fixed commit
(`third_party/`), and the `bump-*` workflows open a PR whenever an upstream moves. The engine
runs inside Lemonade, which releases on Fridays. The release run (`scripts/weekly.sh`) rebuilds
everything from scratch at the current pins, so each release carries that week's upstreams.

Releases are tagged `v<ISO year>.<ISO week>` (`v2026.40`), like Lemonade's `2026.39.1`; a second
release in the same week gets `.1`. A test build is a GitHub **pre-release** tagged `v<year>.<week>-rc<N>` (`v2026.49-rc1`); it is never
marked latest, and `1bit-update --check --channel test` finds it.

## v2026.52 (unreleased)

- **Own-MTP drafting is opt-in (`ONEBIT_DEFAULT_DRAFT=1`).** `1bit serve` no longer adds
  `--spec-type draft-mtp` for a GGUF's own MTP head on `hrx` unless the switch (or the build
  constant `ONEBIT_DEFAULT_DRAFT_ON=1`) is set. Drafting changed greedy output on the GPU route:
  the HRX verify batch is not batch-invariant yet (single-token vs multi-token target logits
  differ, maxabs 0.65 at k=3, and 3 of 6 pre-registered prompts diverged with drafting on). Speed
  drafting returns as the default when the route is batch-invariant; `--mtp` and `--dflash`
  explicit drafters are unchanged. See [serve.md](serve.md#multi-token-prediction---mtp).
- **CPU batch-invariance fix (fork #769; in the v2026.52 pin).** Fork #769 gates batches below
  64 tokens onto the batch-invariant vec_dot / one-chunk paths (`llamafile` tinyBLAS, CPU
  FLASH_ATTN_EXT split-KV, and K-quant tiled MUL_MAT/MUL_MAT_ID are off for small batches). It
  landed in the pin as engine #4789 (`130f70a0`, llama.cpp `6af31423e9ef`) and is carried through
  #4795 (`cc8964dc`) and fix pin 3 #4836 (`14ca4fa6`, llama.cpp `37766903189e`). The measured cost
  on Qwen4-35B-A3B CPU is pp56 small-batch prefill **67.9 → 43.0 tok/s (−36.7%)**, decode
  unchanged within noise, accepted for greedy-identical CPU verification. Prompt-processing
  batches >=64 keep the fast paths.

## v2026.51 (21 Dec 2026) — cut from main

**Published 21 Dec 2026**, tag `v2026.51` on `79315fb64965`, 610 commits since v2026.50. What changed, the NPU
section, the hardware test, the known limits and the release assets: [release-v2026.51.md](release-v2026.51.md).

## v2026.50 (6 Dec 2026) — cut from main, not from `release/v2026.50`

**Published 7 Dec 2026**, tag `v2026.50` on `a4d4c5bba940`. What it loads, what changed, the security table, the known
limits (with the manual restore for the v2026.49-updater rollback) and the hardware test: [release-v2026.50.md](release-v2026.50.md).

v2026.50 is cut from a frozen **main** commit, like v2026.49 (tagged on main at `18f37c32bf`). It is **not** cut from the
branch `release/v2026.50`: that branch holds the test-run cut `dd1167c74`, and it is a side branch of main, not an
ancestor of the release.

- **Branch point:** `5e3465217a` ([#3813](https://github.com/1bit-MONSTER/engine/pull/3813)). On 6 Dec main carries 41
  commits the branch lacks; the branch carries 6 that main lacks.
- **Nothing on the branch is lost.** Each of its 6 commits was re-applied to main as its own PR, under a different hash:

| `release/v2026.50` | what it does | main |
|---|---|---|
| `b5b5402aa` | a hard lockup reboots the box (`kernel.panic = 10`) | `b6eced916` ([#3830](https://github.com/1bit-MONSTER/engine/pull/3830)) |
| `d1a7264cc` | Lemonade's port to the private ranges only | `957b1be0c` ([#3834](https://github.com/1bit-MONSTER/engine/pull/3834)) |
| `a2860a947` | Lemonade's port also from link-local 169.254/16 | `957b1be0c` ([#3834](https://github.com/1bit-MONSTER/engine/pull/3834)) |
| `0d5bcf5ff` | mksquashfs on 4 processors with a 2 GB cache | `e361de8be` ([#3846](https://github.com/1bit-MONSTER/engine/pull/3846)) |
| `dd1167c74` | release-check row `no-container-runtime`; lemond reports the Lemonade release it carries | `e361de8be` ([#3846](https://github.com/1bit-MONSTER/engine/pull/3846)) |
| `33633bf75` | the release key is `release-v3` from v2026.50 | `d909935fd` ([#3827](https://github.com/1bit-MONSTER/engine/pull/3827)) |

- **Never merge `release/v2026.50` into main:** all 6 would come back as conflicts with their own equivalents.
- **Build the changelog from main only:** `git log v2026.49..v2026.50`. A range that runs through the branch, or a
  `git describe` on it, misleads.
- **Test-run results do not carry over.** Main moves all three native pins against `dd1167c74`:

| pin | `dd1167c74` (test run) | v2026.50 (main) |
|---|---|---|
| llama.cpp (our fork) | `8128e5ce84` | `f745a860a3` |
| hrx-system | `7f4236924a` | `74e4fa859e` (upstream ROCm main `5fbb30ba84` + our two ELF bounds checks) |
| Lemonade (our fork) | `8457854c` | `bbf8b7a7ef` (v2026.50.5) |

  Every hardware row for v2026.50 is measured on the image cut from main.
- Known issues that ship with it: [KNOWN-ISSUES.md](../KNOWN-ISSUES.md), including engine#3773, #3755, #3875 and #3879. The distro packages fetch a gated community route's card on first use
  ([#3897](https://github.com/1bit-MONSTER/engine/pull/3897), engine#3877), so the 10 new community routes work there too
  (with network access on first use; `--no-fetch` or `HF_HUB_OFFLINE=1` keeps the llama.cpp route). Every package
  ships the Loom tools for that as `loom/` beside `1bit`: `loom-serve` (hrx-loom 0.3.0, `config/loom.config`) and
  `loom-fetch` with its pinned Python stack (`hrx-loom[hf]==0.3.0`, 16 wheels sha256-pinned in
  `config/loom-tools.config`). `loom-fetch` needs the system `python3` >= 3.12 (1bit OS has 3.14; the distro packages
  recommend it); without one, Loom routes whose card is not installed stay on the llama.cpp route.

## v2026.49-rc1 (24 Nov 2026) — a test build: Inkling-2-Mini on the Loom route

[v2026.49-rc1](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.49-rc1) is a **GitHub pre-release**, not the
latest release: v2026.48 stays the recommended image. It is tagged at engine `0a0e550a`, image only (no distro packages),
and carries Inkling-2-Mini on the GPU through the Loom route (loom-serve on hrx-loom 0.3.0 and the
`unsloth-Inkling-2-Mini-loom-r9700` card ship in the image, [#3412](https://github.com/1bit-MONSTER/engine/pull/3412)),
Lemonade `aa6c7520` with the hold endpoint for `1bit-heavy`, and the NPU kernel sets re-signed at npu-kernels `0e3017a8`.

| what | result (Ryzen AI MAX+ 395, Secure Boot on, image sha256 `4b7c2aa6…`) |
|---|---|
| live USB stick | `1bit-release-check`: 42 rows, 30 pass, 12 skip, 0 fail |
| installed (`1bit-update` from v2026.48) | 36 pass, 4 skip, 2 fail; both fails are the test machine's own save-layer state, not the image |
| Inkling-2-Mini on the Loom route | loaded in 93 s (stick) / 154 s (disk, first load); `17 * 23` -> 391 in 2 s |
| GPU (HRX) Qwen3-0.6B / NPU Qwen3-0.6B | 309 / 99 tok/s |
| reboots with the shutdown watcher + heartbeat | 4, none stalled |

Its assets carry the first **signed** checksums: `SHA256SUMS.sig` signs `SHA256SUMS` with the release key
(`tools/release_sign.py`, [#3442](https://github.com/1bit-MONSTER/engine/pull/3442)), which the in-system updater checks
before it installs an image. The verification steps for a download, with the key and the command line, are in
[install.md](install.md#verify-your-download). Known limit: Inkling runs undrafted on this card, about half the speed of the full card.

## v2026.48 (23 Nov 2026)

[v2026.48](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.48) is tagged at engine `e697c40a` (release branch
`1bit/release-v2026.48`), Lemonade `4bd453a0`: the follow-up to v2026.47, with every problem found taking v2026.47 through a
live boot, an install and a week of use fixed and measured on the AI MAX+ 395. The stick boots its own system by data-partition
UUID, a USB device that does not answer no longer holds the boot (about 40 s faster), the NPU route answers chats that
offer tools, and Node.js ships for `lemonade launch <agent>`. Release check on the stick and on the installed disk:
39 rows, 33 pass, 6 skip, 0 fail. The release page lists every change.

## v2026.47 (22 Nov 2026) — the first published release

[v2026.47](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.47) is tagged at engine `31a7a523be0c`. It is candidate c34, built from engine `7b534949`
and measured on the Ryzen AI MAX+ 395 box on 2026-11-22 with Secure Boot on. The stick image is
assembled from the exact files that passed on the hardware: the kernel, the initrd and the OS
filesystems are verified by checksum against the tested candidate, and the image is boot-checked with
Secure Boot on. v2026.47 carries the Loom route in `1bit serve` and its first gated entry (Qwen3.8-27B UD-Q4_K_XL, [#3261](https://github.com/1bit-MONSTER/engine/pull/3261)). It activates only when that model's Loom card and `loom-serve` are installed, which this release does not ship, so every GPU model runs on HRX (with AMD's Loom kernels in ggml-hrx) by default; whole-model Loom programs arrive model by model. Release post: [https://1bit.gg/blog-v2026.47-release.html](https://1bit.gg/blog-v2026.47-release.html).

| what | result |
|---|---|
| live USB boot | Lemonade serving about 74 s after power-on (fresh boot); `1bit-release-check` 33 of 38 rows pass |
| install to the internal NVMe | `1bit-install` to the internal NVMe, then the disk boots on its own with the stick out; `1bit-release-check` 33 of 38 rows pass |
| NPU, Qwen3-0.6B | chat 96.6-98.2 tok/s; bench time to first token 315 ms, prefill 85.7 tok/s, decode 91.7 tok/s; long turns to 1,000 tokens, streaming, reload and queued chats with zero NPU timeouts |
| NPU, Qwen3-4B | ships; 5 of 5 on the known-answer gate |
| NPU, Qwen3-1.7B | not in this release; it follows in the next one |
| GPU (HRX), Qwen3-4B-Instruct-2507 | 46.5-50.0 tok/s |
| image generation | SD-Turbo, 512x512, 17 s on the iGPU |
| GPU and NPU together | both serve at the same time |
| offline | models and backends live on the data partition; no network is needed after the first download |

The five rows that do not pass are the same on the stick and on the installed disk, and each one is
named for the next release: two stale NPU-set checks, a library RUNPATH cleanup, a USB-capture tool,
and a queued non-streamed NPU chat case.

## v2026.44 (1 Nov 2026) — the first release, a draft

> **2026-11-21: the GPU route is moving to Loom.** The owner moved the engine's GPU route to Loom: AMD's
> Loom model programs on the HRX runtime, served by `loom-serve` behind `1bit serve`. Each model moves only
> after an interleaved A/B and accuracy check against the current route
> ([#3158](https://github.com/1bit-MONSTER/engine/issues/3158)); coverage is
> [#3156](https://github.com/1bit-MONSTER/engine/issues/3156) and the hybrid KV handover
> [#3157](https://github.com/1bit-MONSTER/engine/issues/3157). 19 models had moved by 2026-12-05, each
> through its own gate ([loom-route.md](loom-route.md)); every other GPU model still runs on the llama.cpp fork
> with ggml-hrx and the private HIP kernels, and that route stays as
> the fallback with no new kernel work ([#679](https://github.com/1bit-MONSTER/engine/issues/679) and
> [#3103](https://github.com/1bit-MONSTER/engine/issues/3103) are parked). The NPU engine and the 1bit OS image
> do not change. The records below describe the builds as they were made.

> **The candidate has moved on since this section was written.** Everything below to the end of this section is the
> **1 Nov 2026 record** of c19 (software-gated, never booted on hardware) and c20, and stays as that record. What
> has happened since, as of 2026-11-05 23:1x:
>
> - **c26** (`rc-2026-11-05-c26`) was written to a stick at 14:37 with every software gate green on its frozen
>   bytes: `vm-check` **75 PASS / 0 FAIL / 3 SKIP** (UEFI + Secure Boot), the artifact's own
>   `1bit-puppy-stick.sh --check` **31 rows, 0 failed**, and `READBACK: MATCH` for all 9,128,902,656 bytes.
> - **Its board boot failed** at ~15:0x, before userspace: `Waiting for partition [1BIT-DATA]... failed`. The stick
>   had enumerated at 3.8 s, but its SCSI probe did not finish until **45.7 s** — it sat behind two USB
>   mass-storage reset cycles of the KVM's emulated drive — and Puppy's `wait_for_blkid()` polls for only **15 s**
>   ([#1159](https://github.com/1bit-MONSTER/engine/issues/1159)). Not a c26 regression: c26's `vmlinuz` and
>   `initrd.gz` are byte-identical to c25's, and c23-c25 won the same race.
> - **c27** re-cuts the appliance with one file changed, `/1bit/initrd.gz`: the wait is **120 s**, the console says
>   `*** 1bit: still waiting for [1BIT-DATA] - a slow medium is not a failure` where it used to give up, and the
>   PR that carries the change makes the image build refuse any initrd whose wait is under 90 s
>   ([#1160](https://github.com/1bit-MONSTER/engine/pull/1160), which closes #1159). On c27's bytes `vm-check` is
>   the same **75 / 0 / 3**, the new `usbgate` (a USB-mass-storage boot with its budget asserted from the shipped
>   image) passes, and `prepare-stick --check` passes.
> - **c27's board boot ran on 2026-11-05 and the c26 failure is gone**: `sda1 sda2` at 3.86 s, behind the same
>   two USB reset cycles that killed c26, and the 120 s wait carried it; boot to Lemonade serving took **50 s**.
>   `puppy-check` **51 rows: 43 PASS, 1 FAIL, 7 SKIP**. The one FAIL is `u4-release-check : no RESULT line; rc=1`
>   — the appliance's own release check dying at line 1244 on `PPID=$!`, a readonly bash builtin — which left a
>   1000-token chat in the NPU driver, so the next backend's requests came back `code 102` behind 33
>   `aie2_hwctx_init … ret -19` lines, and one TDR followed at kernel 319.2 s
>   ([#1177](https://github.com/1bit-MONSTER/engine/pull/1177) carries the fix). Every row that run reached before
>   the death was green — chat 94.26 tok/s on the NPU, the 400/600/1000 ladder answered, `TDRs 0 → 0 → 0 → 0` on
>   the follow-up — and the five `u9-*` SKIPs were the checker's own log-path bug, fixed the same night.
> - **c28** (`rc-2026-11-05-c28`) is c27's bytes with that one fix, and **c29** composes c28 with the console and
>   installer fixes. **c28 booted the board on 2026-11-05 at 19:42**: `puppy-check` **52 rows: 47 PASS, 3 FAIL,
>   2 SKIP**, boot to Lemonade serving in **51.5 s**, NPU 94.9–98.0 tok/s, HRX 85.4–87.1 tok/s. None of the three reds
>   is the `PPID=$!` death: one is the appliance's release check reporting a non-streamed NPU chat that got no HTTP
>   status at all, the second is that check's own follow-up run wedged on the same request (`code 102`, one TDR), and
>   the third is `u9-degraded` firing for the first time, on a failed backend load. **c29** was written to a stick and
>   booted on 2026-11-05 at 22:13 for the demo take — one `code 614` NPU turn, recovered to the fallback — which is
>   not a `puppy-check` run. v2026.44 remains a draft under the owner's order: the demo video on the live USB first,
>   then the install test, then publish.
>
> The newest full row set *measured on the board* is c28's 52 rows above (2026-11-05 19:42); before it, c27's 51, and
> before that cycle 24's `puppy-check` **42 rows, 1 FAIL — the checker's own `u7-mdns` row — and 2 SKIP**.

**Not published.** Candidate **c19** (`rc-2026-11-01a`, engine `bcb28cc8f573`) passed every software gate below and
was written to a 64 GB stick — and that is where it stopped: it was **never booted on hardware and never installed on
hardware**, so the owner pulled v2026.44 back to a draft. Nothing here is a hardware result for c19.

c19 is replaced by **candidate 20** (`rc-2026-11-01b`): built from `main` by `scripts/weekly.sh` once the issue board is
clear, and gated with the whole checklist — the same software gates as below **plus the two that decide a release**: a
live boot from the USB stick with Secure Boot on, and a full install to an internal disk, each with
`1bit-release-check` **18 checks / 0 failures**. c20 is what becomes v2026.44 when the owner publishes.

c19's raw image (what the `.img.zst` decompresses to): **2,395,996,160 B**, sha256
`3c3c08c28072c534071bf87de141cf85f1f9e2b3d306c236153dcf80b3a4b588` — the value a stick write and its readback are
verified against.

**HIP kernels only:** this image has no DwarfStar backend — `--device ds4` was removed (owner 2026-11-01, out of
the tree 2026-11-02), because that route is antirez's CUDA kernels through a HIP shim plus hipBLAS, not our kernels.
DeepSeek V4.x, GLM 5.x and Qwen3.8-Flash-Next run on **HRX** here, and the catalogue carries no `ds4` recipe.

| component | pin |
|---|---|
| engine | `bcb28cc8f57387865ecdbe744a7e3cdcf65eb7ad` |
| HRX (llama.cpp fork, ggml-hrx) | `4a58da9b087d` |
| hrx-system | `82804197bcbe` |
| HRX toolchain (ROCm/TheRock SDK) | `10.3.0a20261031`, `gfx1151` (`config/hrx-toolchain.config`), HSA runtime `21a6682452e159cf…` |
| Loom toolchain (GPU cards) | `hrx_loom 0.3.0` (PyPI, 2026-11-21, wheel sha256 `6252bb0df262…`) from **upstream** `ROCm/hrx-system` `e2c41a720363` (its `v0.3.0` tag) + catalog `hrx-loom-library v0.3.0` @ `279afe368b82`, and the launched `loom-serve` binary `1db8c4d0cdf4…` (`config/loom.config`; the binary cannot report its own toolchain, so the pin records the file). Was 0.2.0 (`0cd370f2baaa`, catalog `1fd6bd23279e`) until 23 Nov |
| Lemonade Server | `2026.46.0~1.ef0f3b49` (our fork, the `onebit` recipe) |
| kernel in the image | `7.4.0-rc4-1bit` (Linux `v7.4-rc4` + the YMTC PC41Q quirk, IOMMU PerfOpt upstream, MOK-signed) |
| NPU kernel sets | 3 sealed sets, 30 kernels, every manifest signed |

The pinned toolchain's HSA runtime, so a bump is a diff here and a wrong runtime is visible
without a GPU (`scripts/fetch-rocm-sdk.sh --check` prints the tree; the engine's first HRX backend
logs this same file and digest — `docs/hrx.md`, "The HSA runtime"):

| what | value |
|---|---|
| `libhsa-runtime64.so.1` in `rocm-sdk-10.3.0a20261031-gfx1151` (the pin a dev tree uses) | 5,141,585 B, sha256 `21a6682452e159cfcdc6bdc84676f6b7f9c1236f3a2957a97a2e7170889cdfa3`, ROCr build id `1.22.0-local-build-430d3d8f`, clang 24 |
| the runtime the image ships, `/opt/rocm-therock/lib/libhsa-runtime64.so.1` (`/opt/1bit/libhsa` → that dir) | 4,957,049 B, sha256 `f6ef689d163b42ded68cb99ffa4f9103251f05ba91fc3ca70f4a1d1909d9c34a`, ROCr build id `1.21.0-local-build-d134b782`, clang 23 — a different compilation, so this is the digest a release check's `identity` row prints |
| measured capabilities, Strix Halo `gfx1151` (rocminfo from the pinned tree, 2026-11-03) | `XNACK enabled: NO`, `Coherent Host Access: FALSE`, `Memory Properties: APU`, Runtime Version 1.22, System Timestamp Freq. 1000 MHz |

Match each digest to its own row: a dev build logs the **pin** (`21a66824…`), while `1bit-release-check`'s
`identity` line reports the **image copy** (`f6ef689d…`, unchanged on the c17, c19 and c20 board boots). The
image's ROCr 1.21.0 exports every one of the 121 HSA entry points the pinned HAL resolves by name, so the two
are interchangeable by symbol set (1.22 adds five the driver never resolves). Two things the digest alone does
not tell you, both measured:

* **Every binary in the set must be there.** `dlopen` of a single-file copy of those same bytes in a directory
  without its eight `librocm_sysdeps_*.so*` siblings fails (`librocm_sysdeps_elf.so.1: cannot open shared object
  file`) — the same digest, in a directory that cannot load it. The image installs the full 10-file flat set, and
  that one loads. Digest **plus closure** identifies a usable runtime, so check both (`sha256sum`, `ldd`).
* **A distro `libhsa-runtime64` cannot work.** ROCr `1.18.0` (`5b11324814140eb5…`, 3,902,416 B) lacks
  `hsa_amd_queue_create`, one of the 121, so an HRX process that resolves the bare soname from the system path gets
  no device (engine#713's acceptance table). A payload dir may also carry the pin **relocated** (`f5462dc3…`: the
  same 5,141,585 B with 185 bytes changed, `DT_RPATH`→`DT_RUNPATH $ORIGIN`).

The Lemonade pin is the sha (`ef0f3b49` at c19), not the string around it: `tools/version.py` derives the dev version as
`<week>.0~<commit count>.<sha>`, and that count is the number of commits in the **checkout it was built in** —
`third_party/lemonade` is a `shallow = true` submodule, so a depth-1 clone reports `~1` for the same commit while a
full clone reports `~1752` (both measured on 2026-11-02; c18 printed `~5`, i.e. built from a deeper clone). The `~N` is
reproducible from the build tree, not from the release: it can differ between two candidates carrying the same code.

The same is true of 146 strings in the Lemonade payload, and this one is not by design — measured 2026-11-08 on the
shipped c32 payload: `bin/lemond` carries 126, `bin/lemonade` 13, `1bit/hrx/llama/bin/libloomc.so.0` 7 (`1bit` itself
is 0 since engine#1460), every one of them naming the rolling machine's home directory, e.g.
`…/wt/release-rc/work/src/third_party/lemonade/src/cpp/server/server.cpp`. They are `__FILE__` values: the engine's
`-ffile-prefix-map` (`cmake/hrx.cmake`) rewrites its own objects but does not reach the nested
`ggml-hrx-deps-build` that compiles Loom, and `scripts/build-lemonade.sh` set no prefix map at all — so **two rolls of
the same commit produced different payload hashes**, and a sha you are given could not be reproduced from the source
alone.

The three mechanisms are fixed (engine#1461), and the payload is now **checked** rather than described:
`scripts/build-lemonade.sh` maps its source tree and its build directory (engine#1464); `cmake/hrx.cmake` also maps
the build tree, which is where Loom's sources are fetched; llama.cpp passes the same flags into its nested
`GGML_HRX_CMAKE_ARGS` (llama.cpp#243), which is where the 7 Loom strings came from; and `scripts/weekly.sh`
(`build_path_strings`) walks **every** packed ELF of both packages — not just the engine binary — counting occurrences
rather than lines, so a roll that leaks one fails instead of shipping. What stays irreproducible from the tree is the
Lemonade dev version's `~N` above, which is a count of commits in the checkout that built it.

Artifacts of the gated c19 candidate — sizes and sha256 exactly as its own `SHA256SUMS` records them:

| file | size | sha256 |
|---|---|---|
| `1bit-os-v2026.44.img.zst` | 395,224,089 B | `c3a132e2a4d13fbdfac5350fedd63b59232e334a25d656e960fbba3ea64572dc` |
| `1bit-os-v2026.44.efi` | 105,110,144 B | `57023fb8143184db9840b7bdfd25f5134f846e516dd86ffbf6260f0697b66b7a` |
| `lemonade-onebit-v2026.44-linux-x86_64.tar.zst` | 25,061,222 B | `c6f55c73fd34406f92dcbbf2347b545686bd99dfdc52204953296fabb1c87e31` |

What ran on **c19** (Strix Halo and QEMU, 1 November) — every gate except the two hardware rows:

| check | result |
|---|---|
| build, `ctest`, package | PASS, **54/54** tests |
| hardware gate at the candidate's pins, on the box's GPU | **1959/1959** kernel ops (76 s, 0 ring timeouts), fa-decode 6/6, KLD 5 models (6 PASS rows), needles 5 PASS rows, placement all-on-HRX |
| NPU unit, on the box | **82.03 tok/s** (`oracle`, `greedy64`, `prefill`, `reproducible` all PASS) |
| QEMU `vmtest` (live boot → install → boot the installed disk) | **PASS**, including `MODE: INSTALLED on nvme0n1` and the engine's llama-server running from that disk |
| QEMU `vmtest-release` (`/bin/1bit-release-check` over SSH) | **PASS** (10 PASS, 9 SKIP, 0 FAIL — the SKIPs are the rows that need hardware a VM does not have) |
| `sha256sum -c SHA256SUMS`, `sbverify`, module/kernel identity | 3/3 OK, signature OK, one module tree for the shipped kernel |
| stick write | device readback `3c3c08c2…` **= the image**, `prepare-stick` 11/11 and `--check` exit 0, `/data` grown to the whole device |
| no DwarfStar | **0** `ds4/` files and **0** `hipblaslt` references; the image's catalogue has no `ds4` recipe |
| AXB35-02 rear USB-A and Type-C ports ([#823](https://github.com/1bit-MONSTER/engine/issues/823)) | on this board three of the four xHCI functions autosuspend to `D3cold`, so only the controller behind the front USB-A enumerates; the image ships `91-1bit-xhci-keepawake.rules` to keep the four awake, and with the four kept awake **every external port enumerated in a plug test on hardware on 2026-11-14** (BIOS 1.10, on a host with the rule installed). **The same test on a 1bit-OS boot, and a USB4/Thunderbolt device, are still to be done**. Check with `tools/xhci_keepawake_check.sh --require-awake` (read-only; verdict `all awake` is the only one a plug test is valid under), mechanism and per-boot captures in `docs/axb35-usb-ports.md` |

**What did not run on c19: the hardware boot and the hardware install.** The only hardware evidence in this document is
candidate **c18**'s — a different, earlier candidate (`rc-2026-10-31c`): live USB boot with Secure Boot on,
`1bit-release-check` **18 checks / 0 failures** (HRX chat 299.5 tok/s, CPU chat 178.6 tok/s, TTFT 21.8 ms), then a full
install to the internal NVMe and a boot from it, **18/0 again** (HRX 301.8 tok/s, decode bench 178.3 tok/s). Those
numbers are c18's and must not be read as a hardware result for c19 or c20.

What c20 has to show before v2026.44 is published (the runbook is `C20-HARDWARE-TEST.md` in the release lane): the same
software gates above, then a **live USB boot on the board** with Secure Boot on — `1bit-release-check` 18 checks, 0
failures, with the nine hardware rows **PASS rather than SKIP** — and a **full install** with `1bit-install` (sha256
readbacks at step 6, the expected `#709` partial SKIP at step 9), a boot from the installed disk with the stick out
(`INSTALLED on nvme0n1`), and the same 18/0 check again.

What the os/v2 pass fixed in this image, against the c18 live-USB dry run: the boot screen is quiet while the serial
transcript keeps the kernel log (#703); the banner and `/etc/1bit/release-identity` carry the version from the shipped
package, not a constant (#704); one boot flow with a visible timer and live network/Lemonade progress (#705); a 16x32
console font and a full-width selection bar (#707); the sound modules are out and `mkimage` refuses unsigned modules
(#708); `prepare-stick` grows `/data` to the stick (#706); the installer shows every step with progress, sha256
readbacks and a `/data/install.log` (#710); the boot chain names its own data partition, so the banner says
`LIVE from USB /dev/sda` or `INSTALLED on nvme0n1` (#711).

Known issues in this image:

- **#709 is partial**: the shipped kernel has no `efivarfs` module, so the installer cannot register a firmware boot
  entry. It ships `efibootmgr`, does everything else, and says on screen that the disk boots as
  `\EFI\BOOT\BOOTX64.EFI` — pick the disk in the firmware menu once, or let the firmware fall back to it. The
  complete fix lands with the Puppy appliance, which writes the entry with `efibootmgr` (#712).
- the installed appliance was still the live image on disk in these candidates; the next release carries the
  Puppy appliance instead: headless by default, a `desktop` boot entry, `apt`, and `/data` as Puppy's save
  layer on `1BIT-DATA` (#712).

## v2026.43 (candidate, 23 Oct)

Built from `main` by the release run; **nothing is tagged or published yet** — the owner publishes.
The run records the artifacts, their checksums and every check's log beside the candidate build, and
the package rows below are filled from that record and are marked *pending* until it exists.

Release sha and pins (the submodules this candidate is built from):

| component | pin |
|---|---|
| engine | `7871c71d` (main when the last release-blocking PR merged; a later merge today re-runs only the stages it touches, and the run's record carries the final sha) |
| llama.cpp (HRX fork) | `851fa6c8d8f2` |
| hrx-system | `82804197bcbe` |
| Lemonade (fork) | `f44ff953` (the fork's `main` tip, and the sha `bump-lemonade`'s PR #1126 pinned; re-read this row from `git ls-tree third_party/lemonade` at cut time, because the workflow follows the tip) |
| private kernel add-on (HIP) | `744bd713d968` |
| private NPU kernel set | `17ed5be7a28a` |
| private NPU runtime | `ce9fa59adf95` |
| Laya | source `6f0496f797dc`, model `7b928d828b7b` |
| amdxdna (out-of-tree NPU driver) | `526c608197` |
| tokenizers | `3012770722` |

| artifact | status |
|---|---|
| `lemonade-onebit-v2026.43-linux-x86_64.tar.zst` | pending |
| `1bit-os-v2026.43.img.zst`, `1bit-os-v2026.43.efi` | pending |
| `binary-drop-v2026.43.tar.zst` | pending |
| `changes.json`, `SHA256SUMS` | pending |

| check | status |
|---|---|
| `weekly.sh build test package` at the pins above | pending |
| `package_checks` (the packaging's own leak scan: no plaintext NPU artifacts, no private symbols) | pending |
| `1bit check` from the packed tarball on a clean prefix | pending |
| hardware gate, all phases (ops, fa-decode-q8, kat, kld, needle, placement, **npu**) | pending |
| OS image VMTEST (`os/mini/vmtest.sh`) | pending |
| binary drop built from a clean tree with no private parts | pending |

### What moved since the last rehearsal (18 Oct)

Every line is a merged PR; the numbers are measured, and the ones measured on Strix Halo carry the
power state they were taken in. **lemonade bench standard** = Lemonade's own CI benchmark (reload
before every run); **ours** = our sampler/batched standard (see the table legend in
the auto-opt database).

**HRX speed (ours; historical — own-MTP drafting was the default then, but is opt-in with `ONEBIT_DEFAULT_DRAFT=1` since v2026.52).** Qwen3.8-27B UD-Q4_K_XL with MTP, greedy 256-token chats: **36.0 / 26.8 / 29.9
tok/s** on code / prose / short, from 25.9 / 20.5 / 21.9 before the speculative verify pass was
reworked — the step it took is 121 ms to 88 ms per step (`#487`). Decode without MTP stays 12.2 tok/s.

| change | PR | measured |
|---|---|---|
| speculative verify pass rework | `#487` | 27B `--mtp` **+31–39 %** |
| batched MoE decode | `#521`, `#526` | pin `744bd713d968`: batching pays from five tokens per window; the batched cells below were measured one pin earlier (90 W cap, PCM pad (23 Oct)) |
| decode attention for gated attention at long context | `#500` | Qwen3.5-4B 32K decode **23.7 → 47.1 tok/s**; 27B **7.5 → 11.0** |
| MoE formats for Qwen3.8-Flash-Next | `#494` | **5.1 → 26 tok/s**, 50 with MTP |
| HIP prompt flash attention, causal block skipping | `#491` | Qwen3-4B pp4096 **+45 %** |
| m128 prefill tiles + raster groups | `#490` | 27B prefill **+1.6…2.5 %** |
| query-chunk prompt FA, ROPE token chunks, int4 SwiGLU opt-in | `#493` | 27B KLD base re-recorded; 27B runs `-ub 4096` |
| a second warm-up at load builds the small-batch weight layout | `#498` | 27B chat-short TTFT **2.64 → 0.80 s** |
| warm the backend before the first client request | `#492` | removes the 5–23 % slower first request |
| MTP drafts with the model's own head on HRX by default | `#495` | `--print-backend` carries the warm-up |
| `--precise`: a follow-up turn bitwise identical to a cold run | `#504` | identity, not speed |

**Batched, ours standard** (N concurrent 256-token chat requests, `-c 8192` per slot, median of 3,
**90 W cap, PCM pad (23 Oct)**), aggregate tok/s at N=8: Qwen3.8-27B **50.7** (2.08x N=1, with the
model's own MTP draft), Qwen3-Coder-30B-A3B **138.1** (1.64x), Qwen3.5-4B **194.3** (3.39x). Single
stream in the same cells: Coder-30B 84.2, 27B 24.3 (MTP on; 12.2 without), Qwen3.5-4B 57.3. Lemonade's
Vulkan build reaches 245.7 on Coder-30B at N=8 in the same run — that gap is batching headroom, not a
model result, and it is the next speed row.

**Correctness and placement.** Strict device placement is the default: a graph with any node off HRX
refuses to load, and the hardware gate fails the same condition (`#482`, `#473`, `#442`). The census
closes **43 of 43** configurations with 0 nodes off the GPU and one graph split (`#476`, `#480`,
`#481`), the gate now covers q8_0 KV rows, a mixed K/V flash-attention case, an MoE model, an IQ
quant and a second needle (`#474`, `#477`, `#484`), and the KLD bases were re-recorded at the release
pin (`#456`). `#315` is **resolved**: the CWSR-on soak passed 37 arms over 9 h 03 min with 0 faults
(`#518`), after the CWSR save area moved into GTT (`#454`) and `hrx-system` gained its
`HRX_ALLOW_NO_SVM` gate (`#455`). A lost GPU now exits the server instead of serving from a broken
context (`#466`), allocation safety bounds the program cache and poisons a device after a fault
(`#486`), and the ZAYA1-8B NaN re-check closed on **120 fresh loads, 0 NaN** at the current pins
(`#433`).

**NPU (sealed).** The gate gained an NPU phase and the packages carry **only the sealed kernel
sets** — a plaintext artifact fails the packaging check, and the launcher refuses an unsealed one
(`#503`, `#505`, `#509`, `#512`). The 0.6B gate phase measures **90.33 tok/s**; the OS image proves
`amd_pmf` sensors and the NPU from the booted image (`#517`, `#523`). The runtime's public header and
prebuilt-library build are in the tree (`#467`, `#479`, `#469`).

**Lemonade.** One hop for GGUFs: Lemonade starts the engine's `llama-server` directly, no shim
(`#475`, fork `#15`), the engine's own warm-ups are sent in order (`#492`, fork `#16`, `#17`), and
the Ubuntu 26.04 PPA's `lemond` runs our HRX server unchanged (`#483`). Synced to upstream `#3771`
(fork `#21`, `#520`), and now to the GA release itself (`v2026.45.3`, fork `#29`) — the port carries our
onebit backend, catalog and FLM context clamp into upstream's rebuilt server, so the suite evidence for
this pin is a run against the **ported** `lemond`, not against a package built before it.

The catalog has **23 HRX entries**: **22 with a proven row on the box** (strict placement, one request in
role, `lemonade bench ... chat-short`, fork `#23`) and `flint-40b-a2.5b` from fork `#24`, which is
**added and not proven yet** — its proof run on 2026-11-08 never reached the model, because the engine's
own planner refused the load on a full box (`need 24.07 GiB … free 6.03 GiB`, four foreign HRX clients
resident), so flint needs an idle box rather than a different build — and a re-run at
`--ctx-size 8192`, because that 24.07 GiB is the planner's lower bound for an arch it prices as
fully windowed (lemonade `#45` carries the refusal and that condition on the fork's catalog page).
It also has **4 NPU entries** — `Qwen3-0.6B`, `Qwen3-1.7B` and
`Qwen3-4B` (fork `#19`, `#20`, `#23`) and `Qwen3.6-35B-A3B` (`#8`). Chat-short spans 43.4 (Qwen3-8B) to
330.7 tok/s (Qwen3-0.6B) over the 22 proven rows, 0 faults in 16 holds.

Two behaviours are new on this pin, both from the fleet's NPU-exclusivity decision (2026-11-05): **an
NPU model switch evicts the previous NPU model before the new one starts**, because the array runs one
hardware context at a time (fork `#34`), and a *refused* context is queued on a budget instead of being
called a dead array (engine `#1100`, `1bit serve --load-queue-ms`). The 31-test suite through the
onebit recipe on HRX passes against the ported `lemond` (`Ran 31 tests in 110.6s`, `OK (skipped=2)`,
measured at load 28.5 with two foreign HRX clients resident), and the catalogue covers 27 onebit rows
in total (23 + 4).

**1bit OS.** In these candidates the image is `os/mini`, the BusyBox one; it carries the sealed NPU sets and the new Lemonade (`#512`, `#523`), the UKI is
signed with the enrolled MOK so a stick boots with Secure Boot on (`#513`), the USB4 v2 / Thunderbolt
stack is loaded (`#514`), and `amd_pmf` sensors come up from the booted image (`#517`). The install
step is not in this candidate (branch `1bit/os-install`).

**Tooling.** `scripts/gpu-hold`: a fair FIFO GPU queue, used by the hardware gate and the release
runs, which honours the box's thermal brake and cools down after a hot hold (`#501`, `#502`). Census
and pins kept current daily (`#506`, `#524`), and the kernel is now a written runbook with a
rehearsal at `v7.3` and linux-next `next-20261022` (`#525`).

## What a release carries

| file | what |
|---|---|
| `lemonade-onebit-<tag>-linux-x86_64.tar.zst` | Lemonade (`lemond`, `lemonade`, its web app) from our fork with the onebit recipe, and the engine in `1bit/`: `1bit` and every backend it ships: **HRX** (and the CPU, from the same llama-server) and the NPU engine's runtime, plus the ggml-vulkan module beside `1bit` for an Intel Arc GPU (engine#4980; it loads through the distribution's Vulkan loader and Mesa driver). DwarfStar is out of the tree since 2026-11-02 (HIP kernels only, owner decision 2026-11-01); no separate Vulkan or ROCm llama-server since RFC #213 stage 3 |
| `1bit-os-puppy.img.xz`, `SHA256SUMS` | **1bit OS image: [Hugging Face](https://huggingface.co/1bit-MONSTER/1bit-OS), not a GitHub release asset** — `1bit-os-puppy.img.xz` (about 2.2 GB compressed, 9,128,902,656 B written) with its `SHA256SUMS`, because a GitHub release asset is capped at 2 GiB. This GitHub release carries the notes, `changes.json` and the asset `SHA256SUMS`, and links there for the image; the Hugging Face repository is private until v2026.44 is published. 1bit OS is a Lemonade appliance with the engine inside as a bootable USB image ([os/README.md](../os/README.md)); the recipe builds a disk image containing an ESP plus the frugal-install files, so there is no standalone `.efi` for it. The `.efi`/`.img.zst` names belong to the earlier BusyBox `os/mini` candidates (c18-c20, see the gated-candidate table above), which is the CI/VM target now, not 1bit OS |
| `changes.json`, `SHA256SUMS` | what moved upstream since the last release, as data; checksums |
| `1bit-engine_<version>_amd64.deb` | **the engine on its own, as a native package**: `1bit`, its HRX llama.cpp build, the sealed NPU kernel sets, the HSA runtime it dlopens, the Loom tools in `loom/` (`loom-serve`, and `loom-fetch`, which runs on the system `python3` >= 3.12), and `lemonade-hrx`, the shim a stock Lemonade starts. Debian and Ubuntu (`apt-get install ./…deb`) |
| `1bit-engine-<version>-1.x86_64.rpm` | the same payload for Fedora and openSUSE Tumbleweed (`dnf install ./…rpm`, `zypper install ./…rpm`) |
| `1bit-engine-<version>-1-x86_64.pkg.tar.zst` | the same payload for Arch Linux (`pacman -U ./…pkg.tar.zst`), from `packaging/arch/PKGBUILD` |
| `1bit-engine-<version>-linux-x86_64.tar.zst` | the same payload for every other distribution, unpacked at `/opt/1bit/engine` |

The engine is embedded in Lemonade, so it ships inside `lemonade-onebit-…` as `1bit/`; the three
native packages and the tarball are the same tree for a machine that installs Lemonade its own way
([install-any-distro.md](install-any-distro.md)), and they install identical files at identical paths
(`scripts/pack-distro.sh` wraps one payload; only the packaging differs). The engine's build-tree
tarball (`1bit-<tag>-linux-x86_64.tar.zst`) is still not published on its own. There is no Windows
package (Lemonade has its own Windows build). On the GPU the engine
is HRX on an AMD GPU (the llama.cpp route with HIP kernels today, moving to Loom per model): no ROCm backend, Metal, ZINC or CUDA. Lemonade serves those
with its own backends. The one other GPU route the package carries is the **ggml-vulkan module** beside `1bit`
(`libggml-vulkan.so`, built with `-DONEBIT_LLAMA_VULKAN_DL=ON`, engine#4980): `--device auto` takes it on an Intel Arc GPU,
the one Vulkan family with a measured row (#4991, `vulkan_earned_for_device`). On an AMD box the module registers the
Radeon, which stays unearned, so Loom/HRX keep the GPU exactly as before. The package carries no Vulkan loader or
driver: the .deb depends on `libvulkan1` and recommends `mesa-vulkan-drivers` (the .rpm's `libvulkan.so.1` comes from
rpm's own dependency generator and it recommends `mesa-vulkan-drivers`; the Arch package depends on `vulkan-icd-loader`
and lists `vulkan-intel` as optional). `scripts/package-linux.sh` refuses a build configured for the module that does
not ship it, and any bundled loader or ICD (`pack_vulkan_module`); `scripts/weekly.sh`'s package checks load it from the
unpacked tarball (`tests/vulkan_module_smoke_test.sh`).

The image is hosted on **[Hugging Face](https://huggingface.co/1bit-MONSTER/1bit-OS)**, not among the
release assets: GitHub caps one asset at 2 GiB, and the Puppy image is 9,128,902,656 B written,
about 2.2 GB as `1bit-os-puppy.img.xz`. `SHA256SUMS` travels with it, so the write path is
`sha256sum -c SHA256SUMS --ignore-missing` then
`xz -dc 1bit-os-puppy.img.xz | sudo dd of=/dev/sdX bs=4M conv=fsync status=progress` (balenaEtcher and
Rufus DD-mode take the `.img.xz` directly; stick 16 GB or more). The repository is private until
v2026.44 is published.

The engine in `1bit/` keeps the build tree's layout (`scripts/package-linux.sh`): `1bit` finds each
backend at the same path relative to itself as in the build (`app/built_path.h`), and every program
finds its libraries beside itself. File modes in the package are the **packer's** decision, not the build tree's:
the packer normalises every staged file to `0755` (if it was executable) or `0644`, clears setgid/sticky, and refuses
to write a tarball in which anything is group- or other-writable (`pack_normalise_modes` / `pack_writable_files`,
`scripts/pack-elf.sh`, engine#1352). The symlink sets (`lib*.so.0` -> `lib*.so.0.x.y`) are preserved as symlinks. Unpack the package anywhere and start Lemonade through
`lemond-onebit`, which points Lemonade's onebit backend at the packaged `1bit`
(`LEMONADE_ONEBIT_BIN`):

```sh
tar --zstd -xf lemonade-onebit-v2026.40-linux-x86_64.tar.zst
lemonade-onebit-v2026.40/lemond-onebit           # lemond with the onebit recipe on the packaged engine
```

The builds target Strix Halo: the llama.cpp backends are built with `GGML_NATIVE` on its Zen 5. HRX builds with the
pinned toolchain (`config/hrx-toolchain.config`, `scripts/fetch-rocm-sdk.sh`), or TheRock in `/opt/rocm-therock` when
that is what the box has; the NPU needs the `amdxdna` kernel driver. The closed NPU add-ons
([npu.md](npu.md#add-on-routes)) are never in a release.

### The NPU engine

The release is the HRX runtime with our HIP kernels and the NPU engine, all inside Lemonade; on the GPU,
Loom programs take over model by model once each passes the gate ([hrx.md](hrx.md#direction-loom-on-the-gpu)),
and the HIP-kernel route stays as the fallback. The
release carries the NPU runtime, compiled into `1bit`, and the `onebit` recipe's `npu` backend.
The NPU kernels are closed too: they ship as sealed artifacts that `1bit` verifies and opens in
memory at load, failing cleanly on a
wrong key with no network callback of any kind; a lifted kernel file is ciphertext and does not run
([npu.md](npu.md)). The release package carries them. The catalogue serves Qwen3-0.6B and Qwen3-4B on
the NPU; the next release (rc2) also carries the Qwen3-1.7B Q4_K set, measured at 8/8 on AMD's
verify-model top-5 gate with our imatrix pack (npu-kernels#132), whose catalogue entry switches to
that pack in a separate, pending change
([npu.md](npu.md#q4_k-dx4k6-packs-qwen3-17b-and-4b-in-rc2-npu-kernels132)).

`scripts/weekly.sh` packs them by default (`WEEKLY_NPU_KERNELS=0` builds without): the sealed
kernel sets go beside `1bit` in `npu/kernels`, the build loads sealed kernels only
(`ONEBIT_NPU_RELEASE`), the `lemond-onebit` launcher sets `ONEBIT_KCRYPT_REQUIRE_SEALED=1`, and the package checks refuse a plaintext kernel,
an ELF for anything but the host, a symbol table in `1bit`, or a private source name in it. The
release machine holds the kernel key in `ONEBIT_NPU_KEY_DIR` (default `~/.config/1bit-npu-key`).

Sealing is confidentiality; each set is signed too (#574). Before a set is packed it gets
`manifest.json` - every file the set ships, with the sha256 of its ciphertext - and `manifest.sig`,
Ed25519 over that manifest by the release signing key (`tools/seal_manifest.py write <set> --key
<release key>`, `ONEBIT_SEAL_KEY`). Packaging requires both: `scripts/package-linux.sh` and the
weekly `package_checks` refuse a set without them or a manifest that does not match the files
packed, and verify the signatures when `ONEBIT_SEAL_PUB` names the release public key.
`1bit-release-check` proves the same on a written stick, so a set that was re-sealed or swapped
fails the checks even though it still opens.

### Private components

Two components of the release binaries are proprietary and compiled in; their source is not in
this repository or in any release. They ship under the [1bit Binary License](../LICENSE-BINARY):
anyone may use them for any purpose, including commercial use, and pass on exact unmodified
copies with the license and notices; modifying them, reverse engineering them (except where the law
expressly allows it) and removing notices are not allowed. The third-party code inside them is listed
with its licenses in [NOTICE-BINARY](../NOTICE-BINARY). Every release package and the 1bit OS image
carry both files beside the engine's `LICENSE` and `NOTICE`:

| Component | Compiled into | Pin | Build option |
|---|---|---|---|
| The 1bit NPU runtime ([npu.md](npu.md#the-runtime)) | `1bit` (static) | `config/npu-runtime.config` | `ONEBIT_NPU_RT_DIR` (or a prebuilt `ONEBIT_NPU_RT_LIB`) |
| The private HIP kernels for HRX ([hrx.md](hrx.md), "Private HIP kernels") | `hrx/llama/bin/libggml-hrx.so` (code objects) | `config/gpu-kernels.config` | `ONEBIT_GPU_PRIVATE` |

The build stage fetches each with `scripts/fetch-private.sh <pin> <dir>`: the pinned path at the
pinned commit only, with the release machine's `gh` login (read access to the private
repositories). The run stops if either cannot be fetched or is not at its pinned sha. Move a pin
by hand, after the NPU check or the HRX checks on Strix Halo.

### The public binary drop

A source build outside the org has no private HIP kernels and no private NPU runtime, so it cannot
compile those parts itself. `scripts/make-binary-drop.sh <engine checkout> <out dir>` packs them
already compiled, for one engine pin, as `binary-drop-<version>.tar.zst` + `SHA256SUMS`:

```
binary-drop-<version>/
  hrx/llama/bin/        llama-server, llama-bench and the libraries beside them, libggml-hrx.so
                        with the private HIP kernels compiled in
  npu/libnpu_rt_api.a   the NPU runtime behind the engine's public npu/npu_rt_api.h
  npu/include/          npu_rt_api.h (the engine's own public header)
  LICENSE-BINARY NOTICE-BINARY LICENSE NOTICE
  MANIFEST              the pins below, the build host, the compilers, sha256 of every file
```

It takes the HRX tree from a release build (`--build <dir>`, packed the way `package-linux.sh`
packs it: the same `scripts/pack-elf.sh` steps copy the libraries it loads beside it, set RUNPATH
to `$ORIGIN` and strip it) or from an already packed release (`--from-package <tar.zst>`), and the NPU library either prebuilt (`--npu-lib`) or built from the
pinned private sources (`--npu-rt <dir>`, its `build-api-lib.sh`). It then runs the same class of
checks the release package runs: the NPU runtime compiled in, the kernels really are compiled in, no source files,
nothing named like the private sources, both binary licenses present, every library found. It publishes nothing; the
orchestrator publishes the tarball and adds its line to `config/binary-drop.config`.

Its file modes are its **own** decision, not its inputs': the drop stages with `cp -a`, so built with `--build` it would
carry that build tree's `0775` (measured: 13 of 13 files in a real `hrx/llama/bin` are `-rwxrwxr-x`), and built
`--from-package` from an older tarball it would carry whatever that one had. It therefore runs the same
`pack_normalise_modes` / `pack_writable_files` pair as the engine package before writing its archive, and
`tests/pack_modes_test.sh` asserts that **every** script which stages with `scripts/pack-elf.sh` and writes an archive
does the same.

To build against a drop, point CMake at it — a directory or the tarball's URL:

```
cmake -B build -DONEBIT_HRX=ON -DONEBIT_NPU=ON -DONEBIT_BINARY_DROP=/path/to/binary-drop-<version>
# or -DONEBIT_BINARY_DROP=https://…/binary-drop-<version>.tar.zst
```

A URL is only accepted when `config/binary-drop.config` pins its sha256 for the engine commit being
built (`drop=<engine sha> <version> <sha256>`); `file(DOWNLOAD)` refuses a body that does not match.
A directory is verified against its `MANIFEST` — every file's sha256, and the engine commit it was
built from — and a mismatch, or a drop built for another commit, stops the configure. With a drop in
place, `ONEBIT_GPU_PRIVATE` and `ONEBIT_NPU_RT_DIR` are not needed and not used: the build links
`hrx/llama/bin/llama-server` and `npu/libnpu_rt_api.a` from the drop, and does not build llama.cpp,
so the `llama.cpp` and `hrx-system` submodules are not required either. HRX still needs TheRock's
HSA runtime on the machine that runs it.

The NPU engine's runtime is compiled into `1bit`; no packed program needs a separate NPU runtime
library. `scripts/package-linux.sh` strips every packed program and library (`strip
--strip-unneeded`) and makes each find its libraries beside itself (`$ORIGIN`, `scripts/pack-elf.sh`),
with LLVM's OpenMP runtime (`libomp.so`, which the HRX llama.cpp libraries link when TheRock's
amdclang builds them; credited in `NOTICE-BINARY`) packed in `hrx/llama/bin`. After packing the engine tarball the package stage checks
(`logs/package-checks.log`; a failure stops the release):

- **Self-contained NPU runtime:** for the build's `1bit` and every program and library in the
  tarball, no separate NPU runtime library is needed or packed.
- **Kernels in:** the packed `libggml-hrx.so` exports the add-on's `ggml_hrx_hip_addon_register`.
- **No source:** no source file (`.hip`, `.c`, `.cc`, `.cpp`, `.cxx`, `.h`, `.hpp`, `.inc`, `.cu`,
  `.cmake`) and no file named like one of the private checkouts' files. The three public GGUF-on-NPU
  helper scripts are the stated exception: `scripts/repack_gguf.py`, its declared-scale guard
  `scripts/check_repack_config.py` and the lane packer `tools/gguf_to_q4nx.py` are the engine's own
  Apache-2.0 source, published in this repository, and a packed install cannot serve a GGUF on the
  NPU without them ([npu.md](npu.md#from-a-gguf)). The check fails if a tarball carrying the NPU
  kernels is missing any of the three.
- **Licensed:** `LICENSE`, `NOTICE`, `LICENSE-BINARY` and `NOTICE-BINARY` are in the tarball.
- **Libraries found:** `ldd` (with `ROCR_VISIBLE_DEVICES=-1`) finds every library each packed
  program and library needs, except the TheRock runtime the package documents (HIP, hipBLAS(Lt),
  rocBLAS, HSA - the same libraries the reference DwarfStar build linked).
- **Links inside:** every symlink in the engine tarball and in the Lemonade + onebit tarball is
  relative and resolves inside the package (`pack_outside_links`); the `libggml*.so` ->
  `.so.0` links stay links. Lemonade's build links its web app's KaTeX fonts to the build
  machine's `/usr/share/fonts/truetype/katex`; the package stage and `os/mini/mkimage.sh` copy
  every link that points out of the tree as a file (`pack_localize_links`, `scripts/pack-elf.sh`).
- **Web app:** the Lemonade + onebit tarball carries Lemonade's web app
  (`bin/resources/web-app/index.html`), the UI `lemond` serves at `/`, as `os/mini` does.

`SHA256SUMS` is written again by the release stage, after `changes.json`, so it covers every file.

To exercise only the private builds and the packaging without releasing, on Strix Halo:

```sh
WEEKLY_DRY_RUN=1 WEEKLY_TAG=rehearsal-private scripts/weekly.sh ~/.cache/1bit-weekly build package
```

That example runs `build` before `package` for a reason, and it is not only the build: **a `package`-only run
needs a workdir that has already built.** `stage_package` starts by signing the sealed NPU sets, and it signs
them with `<workdir>/src/tools/seal_manifest.py` — the source checkout that the `build` stage's `checkout()`
creates. On a workdir that has never built, `weekly.sh <workdir> package` therefore stops on its first line
with `can't open file '…/src/tools/seal_manifest.py'`, and on one whose `src` is older than `main` it packs
with that older packer (measured 2026-11-08: three attempts, each stopped by one of those two, plus a `src`
whose pre-#1361 `package-linux.sh` refused the build tree's tools). What a re-pack does *not* need a build
for is the HSA runtime: `stage_package` resolves the pinned toolchain itself with
`scripts/fetch-rocm-sdk.sh` (`config/hrx-toolchain.config`), which reuses the tree when its `.pin` matches.

## The release run

`scripts/weekly.sh <workdir>` on Strix Halo, in stages:

1. **bumps**: each open `bump-*` PR is merged onto `main` locally, built with every backend, and
   tested: `ctest` (with the `serve` end-to-end tests on Qwen3-0.6B) plus the check that bump needs,
   below. A PR that passes is brought up to date, waits for CI, and is merged. One that fails stays
   open, and the release lists it as held back.
2. **build** and **test**: `main` at the merged pins, the same way.
3. **package**: the two packages above, plus the engine's own packages for every family
   (`scripts/mk-plugin-package.sh`: the `.deb`, `.rpm`, Arch package and tarball, all built from one
   payload tree by `scripts/pack-distro.sh`), and then the proof of them:
   `scripts/pack-proof.sh` installs each one in a throwaway container of its distribution
   (`ubuntu:26.04`, `fedora:latest`, `opensuse/tumbleweed`, `archlinux:latest`), asks the engine its
   version, runs the shim, removes it and checks nothing is left; unpacks the tarball as root the way
   the guide says; and compares the four as root so a package carrying a different payload fails the
   release instead of a user. A failing row stops the release. `scripts/package-linux.sh` packs the
   engine first; its tarball goes into the Lemonade + onebit package as `1bit/`, not into the release
   on its own. A candidate cut's tag is not a version, so it is mapped to one by
   `scripts/pack-version.sh`: `rc-2026-11-07-c32` becomes `2026.45~c32` in the `.deb`, `.rpm` and
   tarball names and `2026.45c32` in the Arch one, which is the week of the release it is a candidate
   for and sorts after the previous release and before that one, so installing a candidate is an
   upgrade (the property `tests/pack_version_test.sh` pins). A test build's tag is mapped the same way:
   `v2026.53-rc1` becomes `2026.53~rc1` (`2026.53rc1` for Arch), below `2026.53`, so the week's release
   installs over its own test build.
4. **release**: `tools/weekly_changes.py` lists, for every pin that moved since the last release,
   the upstream commits (authors, PRs) and releases in between; that becomes the release notes and
   `changes.json`, and `gh release create` publishes it all **only after a signed [security review](#security-review-before-publication) and explicit opt-in with `WEEKLY_PUBLISH=1`**: naming the
   `release` stage writes the notes and `SHA256SUMS` and then refuses, because a bare `weekly.sh` runs every
   stage and nothing about typing `release` says "and put it on the internet".
   Tags ending in `-rc<N>` publish as GitHub pre-releases and leave the latest stable release in place.

`WEEKLY_DRY_RUN=1` merges and publishes nothing; stages can be run one at a time
(`scripts/weekly.sh ~/.cache/1bit-weekly build test`). Publishing takes both: `WEEKLY_PUBLISH=1`. The two
switches are separate on purpose — `DRY` defaults to 0, so before this it was the *lack* of a variable that
published, and the safe habit (name your stages) was the only thing standing between a typo and a release.

Before the first stage runs, `weekly.sh` checks what the machine must have (the 2026-10-19
rehearsal found these only after the build) and stops with a message naming what is missing:

- **bumps, build:** the pinned HRX toolchain, which `preflight` itself fetches with
  `scripts/fetch-rocm-sdk.sh` at the pin in `config/hrx-toolchain.config` (`-DONEBIT_HRX_TOOLCHAIN=<dir>` in
  `WEEKLY_CMAKE_ARGS` uses another, e.g. TheRock in `/opt/rocm-therock`); `hipcc` from that toolchain or `/opt/rocm`,
  or `ROCM_PATH`. (The optional DwarfStar build that also wanted it is gone since 2026-11-02.)
- **package:** `patchelf` (`scripts/package-linux.sh`); `dpkg-deb` and `docker`
  (`scripts/pack-distro.sh` builds the `.rpm` with rpmbuild in a `fedora` container and the Arch
  package with makepkg in an `archlinux` one, since the release box has neither toolchain, and
  `scripts/pack-proof.sh` installs all four in `ubuntu:26.04`, `fedora:latest`,
  `opensuse/tumbleweed` and `archlinux:latest`, so the network has to reach those four images); `node`
  and `npm` for Lemonade's web app
  (`LEMONADE_WEB_APP=1 scripts/build-lemonade.sh`; its `npm ci` needs the network); a readable kernel image for the `os/mini` image,
  `/boot/vmlinuz-$(uname -r)` or `VMLINUZ=<copy>` (Ubuntu's `/boot/vmlinuz-*` is root-only).
  Which kernel that image should carry, and how a new one is built, signed and gated before it is
  allowed on the box, is [kernel.md](kernel.md).
  The image's licences step copies from the submodules of the run's own checkout (`<workdir>/src`,
  checked out by the build stage), so run `os/mini/mkimage.sh` from there, not from a plain
  worktree without submodules. That is the `os/mini` image, which `preflight` builds as its QEMU target;
  1bit OS itself is the Puppy appliance (`os/v3/puppy/build.sh`, [os/README.md](../os/README.md)), built
  from the same engine package.

### The release check on the board

Run `1bit-release-check --fetch` on the live stick, and again on the installed disk. `--fetch` pulls what a row needs
and cannot find: today the `hrx-placement` row's named 4B GGUF. Without it that row skips on every release, as on
v2026.48. The release note takes its numbers from the check's `SUMMARY:` line
(`SUMMARY: rows=39 pass=33 skip=6 fail=0 skipped=…`). It names every skipped row with the reason its `SKIP` line gives.
A SKIP is not a pass: v2026.48's notes said "39 of 39" over 33 PASS and 6 SKIP, and were corrected on 23 Nov (engine#3353).

### Bumps

| PR | check beyond build + ctest |
|---|---|
| `bump-lemonade/*` | Lemonade's LLM suite through the onebit recipe on HRX ([lemonade.md](lemonade.md)) |
| `bump-laya/*` | `tests/laya_route_e2e.sh` and `tests/laya_route_serve.sh` on the pinned checkpoint |
| `bump-hrx/*` | every `hrx` row of `registry/check_models.tsv` through `tools/registry_check.py` (serve end to end per architecture, ZAYA1 and the Qwen MoE models included); any FAIL holds the bump |
| `bump-xdna/*`, `bump-tokenizers/*` | covered by build + ctest (serve end to end on each device); the xdna-driver pin is the `amdxdna` kernel driver, which the release does not build: check it on Strix Halo with the module loaded ([npu.md](npu.md), "The XDNA driver") |

A pin bump raised **by hand** (rather than by one of those workflows) has to do what the workflow does, or the
gates above silently do not apply to it (engine#672):

- **branch it `bump-<name>/<sha>`** or add the `hw-gate` label - `hw-gate.yml` runs on `bump-hrx/*` or on that label
  (it reads `hw_gate: skipping` otherwise, which looks like a pass), and `scripts/weekly.sh`'s `bumps` stage only picks
  up `bump-*` heads, so a differently named branch is invisible to the Sunday run as well;
- **carry the data derived from the pinned backends**: `registry/architectures.json` is generated
  (`tools/registry_build.py` with the submodules at their pins), and a class that starts being mapped needs its reviewed
  entry in `registry/significant.json` (`mapped_ok`, or `--check-gaps` refuses it) plus its expectation in
  `tests/census_watch_test.py` updated - otherwise `registry_pins` and `census_watch` fail at the new pin (engine#672:
  DeepSeek-V4.1-Flash went from "reviewed report-only" to mapped);
- run the checks in the table above, plus `hw-gate` (see [hw-gate.md](hw-gate.md), "When it runs").

Before the build, every bump also checks that each pin it moves is on the branch `.gitmodules`
names for that submodule (GitHub's compare API: the branch equals or contains the pin). A pin off
its branch is held: the shallow clones follow the branch and cannot fetch it, and GitHub may drop
an unreferenced commit.

## Security review before publication

Both stable and prerelease tags require a completed Daybreak review. Dry runs still work while a review is pending. The weekly publisher verifies a private, signed owner decision offline. It does not contact Daybreak. For a manual release, run the verifier below before uploading anything. The check covers source review. Artifact signatures, build provenance, tests and other release approvals remain separate requirements.

1. Freeze the tag and full engine commit. Confirm the completed Daybreak repository run covers that exact revision and the intended scope. Check dependency and submodule changes separately. A running, failed, cancelled or partial run cannot establish clearance.
2. In a private directory at `$W/security-review` beside the weekly output directory, keep `evidence.md` with the run reference, scope, dependency review, dispositions, fix commits, regression results and owner decisions on deferred items. Follow [SECURITY.md](../SECURITY.md) for private reporting. Never put this directory inside the checkout or upload directory.
3. Resolve release blockers and repeat the review on any new commit. The release owner creates `review.json` only after approval. Fill in every field with the actual values. Use the SHA-256 of the exact evidence file (up to 1 MiB). Keep review files private.

```json
{
  "schema": "1bit-daybreak-v1",
  "repository": "1bit-MONSTER/engine",
  "tag": "<exact tag>",
  "target_commit_sha": "<40 lowercase hex characters>",
  "status": "completed",
  "run_id": "<Daybreak run ID>",
  "reviewer": "<maintainer>",
  "decision": "approved",
  "unresolved_blockers": 0,
  "evidence_sha256": "<64 lowercase hex characters>"
}
```

Sign in the trusted release environment with the existing release-v3 key. Keep the key out of CI. Verify against the intended tag and checkout commit. Archive the review, signature, evidence and verifier output privately with the release ledger.

```sh
review="$W/security-review"
python3 -IB tools/release_sign.py sign "$review/review.json" --domain security-review --key-id release-v3 --key "$KEY_FILE"
python3 -IB tools/release_review.py "$review" 1bit-MONSTER/engine "$TAG" "$(git rev-parse HEAD)"
```

## The announcement

After the release, the 1bit engine Discord gets a new post in #announcements, written from
`changes.json` in the layout of Lemonade's release posts: what the week brings, the notable upstream
changes with credit to their authors, the rest as a list, and the downloads (the two packages
above). Then two lists written
straight from the data: **New models** (repos published under our Hugging Face org, models added to
Lemonade's catalog, architectures the registry gained or that gained a backend) and **Updates** (every
upstream as pinned in the release, with its latest release and changelog). Each release gets its own post, and earlier ones stay.
