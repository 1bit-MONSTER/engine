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
# v2026.50: technical notes

The detail behind the [v2026.50 release](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.50)
(engine `a4d4c5bba940`, tagged 7 Dec 2026) and its [announcement](https://1bit.gg/blog-v2026.50-release.html):
what the release loads, what changed, the security table, the known limits with their workarounds, and how it was
tested on a Ryzen AI MAX+ 395 (Strix Halo, 128 GB). The release history is in [releases.md](releases.md).

## Model agnostic: any GGUF model on our engine

We are not competing with other engines. The goal is compatibility: a model published for another engine should load on
ours, through one `1bit serve` command, with no containers. When another project publishes a faster package for a model,
we pin it, gate it and serve it; its speed becomes ours.

| models | in v2026.50 |
|---|---|
| GGUF: 174 llama.cpp architectures accepted by `1bit serve`, plus split files, mmproj, MTP and DFlash drafters | load |
| Every ggml weight type on the GPU, including NVFP4, MXFP4, Q2_0 and the ternary types | load |
| Loom packages: 569 Loom packages from Hugging Face registered; 19 pass our gates, 5 fail, 545 are untested and serve only with `--allow-untested` ([engine#3841](https://github.com/1bit-MONSTER/engine/pull/3841), [engine#3843](https://github.com/1bit-MONSTER/engine/pull/3843)) | registered |
| NPU packs: ours, FastFlowLM's Q4NX packs and Ryzen AI NPU packs | load |
| safetensors, ONNX and other engines' own formats | in progress ([engine#3847](https://github.com/1bit-MONSTER/engine/issues/3847)) |

GGUF and Loom models still run in a helper process the binary starts. Moving every loader into the single `1bit` binary
is in progress ([engine#3848](https://github.com/1bit-MONSTER/engine/issues/3848)).

The models we publish ourselves are meant to be accuracy-first: an advertised quant should pick the same next token as
full precision at least 95 % of the time. Our [publishing gate](publishing-gate.md)
asks five things of every model: the GGUF with its recorded recipe, a Loom package (or a recorded reason there isn't one
yet), measured quality and speed rows on the published files, the source licence's obligations, and a measured sweet
spot. Audited against it ([engine#3723](https://github.com/1bit-MONSTER/engine/issues/3723)), four of the nine models
on our Hugging Face page pass every box; four are declined on their own cards (a superseded bundle, a drafter, two
partial exports); one, Qwen3.8-Flash-Next UD-Q4_K_XL, fails: it picks the same next token as unsloth's Q8_0 (not full
precision) 92.64 % of the time, below our 95 % bar, and its card says so.
Where precision and speed pull apart, we choose precision.

## Updating from v2026.49: the one-time release-key step

v2026.50 is signed with a new release key, `release-v3`; the old key is retired
([engine#3827](https://github.com/1bit-MONSTER/engine/pull/3827)). A v2026.49 box therefore refuses a plain update with "signed by key release-v3 ..., not by this
release key". Run this once, as root, from the console or over ssh:

```
printf '%s\n' 47258f67b0b850cf6efe331957a6cdbac32a1212f04e290c95dfbaba69fb582b > /root/release-v3.pub
ONEBIT_UPDATE_PUB=/root/release-v3.pub 1bit-update --latest
```

With `sudo`, the second line is `sudo env ONEBIT_UPDATE_PUB=/root/release-v3.pub 1bit-update --latest`.

The key is also in the [release notes](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.50). Compare the two before you run the command: if one character is wrong, the update is refused and nothing is
installed. After this one update, `sudo 1bit-update --latest` works as usual. Rollback to v2026.49 is not unconditional
in this release: see the rollback limit in [Known limits](#known-limits) — it applies to an update made by v2026.49's
own updater, and an update made from the v2026.50 stick rolls back cleanly.

## What's new in v2026.50

**Qwen4-35B-A3B on the Loom route.** `1bit serve` routes Qwen4-35B-A3B UD-Q4_K_XL to the
Loom package published by loom-fun, pinned file by file. It passes all 8 of our gates. On the confident tokens (positions
where full precision's top two choices are more than 1 nat apart) it picks the same token as F32 99.04 % of the time;
across all tokens, 91.2 %, with a mean KL divergence of 0.048 (measured 5 Dec,
[engine#3881](https://github.com/1bit-MONSTER/engine/pull/3881)); it was not re-measured on the release build.

**Qwen4 through Lemonade, too.** Lemonade v2026.50.7 is inside, and its own Qwen4-35B-A3B entries are visible, like every
other model in its catalogue.

**More models on the Loom route.** 21 Loom routes. Each one passed our gates before it was turned
on ([engine#3840](https://github.com/1bit-MONSTER/engine/issues/3840)). The 1bit OS image carries all 21 Loom packages, so
every route works from the first boot.
With the `.deb`, `.rpm`, pacman and `.tar.zst` packages, `1bit serve` fetches a route's Loom package the first time you
use it, checked file by file against the same pin ([engine#3897](https://github.com/1bit-MONSTER/engine/pull/3897)); the
packages carry `loom-serve` and `loom-fetch` for it ([engine#3906](https://github.com/1bit-MONSTER/engine/pull/3906)).
Offline, or with `--no-fetch`, that model stays on the llama.cpp route.

**Also new.** MiniCPM5 MoE (`minicpm5_moe`) loads through our llama.cpp fork ([fork #577](https://github.com/1bit-MONSTER/llama.cpp/pull/577), [engine#3938](https://github.com/1bit-MONSTER/engine/pull/3938)). AMD's Ryzen AI 1.9 NPU packs import into our NPU format ([engine#3929](https://github.com/1bit-MONSTER/engine/pull/3929)), with fixes for Llama RoPE detection ([#3932](https://github.com/1bit-MONSTER/engine/pull/3932)), list-valued `eos_token_id` ([#3941](https://github.com/1bit-MONSTER/engine/pull/3941)) and large-pack staging ([#3942](https://github.com/1bit-MONSTER/engine/pull/3942)).

**The pins underneath.** Lemonade v2026.50.7; our llama.cpp fork at `a6ff6c1243`; hrx-system at `74e4fa859e`, which is
upstream ROCm hrx-system main plus our two ELF bounds checks
([engine#3809](https://github.com/1bit-MONSTER/engine/pull/3809), [engine#3886](https://github.com/1bit-MONSTER/engine/pull/3886)).

**ZAYA1-8B clears the 95 % bar.** `ZAYA1-8B-ZQ8L0b.gguf` (10.9 GiB) picks the same next token as full precision 96.8 % of
the time on the GPU and decodes at about 46 tok/s (measured on a development build, 4 Dec;
not re-measured on the release build). That closes v2026.49's known limit
([1bit-MONSTER/ZAYA1-8B-GGUF](https://huggingface.co/1bit-MONSTER/ZAYA1-8B-GGUF)).

**A security page.**
[Security mitigations](security-mitigations.md) lists the published
attacks that touch this stack, what we do about each and where the evidence is. The short version is below.

**A GPU fault resets one queue, not the whole GPU.** The image ships AMD's newer MES firmware for this GPU
(linux-firmware, 16 Oct; [engine#3900](https://github.com/1bit-MONSTER/engine/pull/3900)). On our box, with a program
deliberately faulting while a second one decoded, the GPU reset only the faulting program's queue, and the second
program finished with a correct answer, 3 times out of 3, with no whole-GPU reset (measured 6 Dec,
[engine#3773](https://github.com/1bit-MONSTER/engine/issues/3773); not re-measured on the release build).

**A hang leaves a record, and the box comes back.** On a hard lockup the kernel log is saved to firmware storage and
collected on the next boot, and the box reboots itself after 10 seconds
([engine#3802](https://github.com/1bit-MONSTER/engine/pull/3802), [engine#3830](https://github.com/1bit-MONSTER/engine/pull/3830)).

**The release stick also updates an existing install.** Boot the stick, pick "update the installed 1bit OS on this
machine (keeps your data)", and `1bit-stick-update` finds the one installed `1BIT-DATA` with its marker (none or several
is refused), shows the disk and both releases, asks for the word "update", writes the other slot and reboots into it; it
leaves the currently booted slot untouched and records the boot entry it leaves, so `1bit-update --rollback` restores
that exact entry. The same path runs as `1bit-update --target-data <disk> /data/1bit`, and `--dry-run` mounts the target
read-only and leaves the disk byte-identical. Trust on this path is the same as a fresh install from the stick: the
stick's files are checked against their hashes ([engine#3910](https://github.com/1bit-MONSTER/engine/pull/3910)). One limit in this release: an install still on **v2026.49** trusts the retired signing key, so it refuses a v2026.50 stick signed with the new one. Update a v2026.49 machine with the two-line re-key above (`--latest`) instead; the stick path learns the re-key in a follow-up ([engine#3935](https://github.com/1bit-MONSTER/engine/issues/3935)).

**A stalled GPU start recovers by itself.** On a warm JIT cache, one code-publication wait that expires used to
close the queue and kill every later kernel on that GPU. Now the engine recognises that failure, sets the cache
aside (renamed, never deleted), restarts that backend once on a cold cache, and goes on; a second failure still
stops it instead of pretending. The guard fired on our runs: a code-publication stall of 3.07 s during the run was
caught and the cache moved aside
([engine#3915](https://github.com/1bit-MONSTER/engine/pull/3915)). On the release stick, under disk load, the cold
restart did not save that request — the placement row failed and passed on a clean re-run. The cause is still open
([engine#3916](https://github.com/1bit-MONSTER/engine/issues/3916)).

**Inkling needs no context flag.** A model without flash attention starts at a 65,536-token context, which fits the
128 GB box; every other model keeps its own context. If a load runs out of memory, the error names the memory, the
context and the `--ctx-size` that would fit ([engine#3907](https://github.com/1bit-MONSTER/engine/pull/3907)).

**The fixes v2026.49 promised are in.** The bundled release checker no longer reports false failures, and
`python3 -m venv` works after an update without the manual step.

Everything else is in the [release notes](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.50).

## Security on the 1bit OS appliance

| attack | what v2026.50 does | status |
|---|---|---|
| A USB stick attacks the kernel during the automatic scan ("usb2shell", [CVE-2026-98232](https://www.cve.org/CVERecord?id=CVE-2026-98232)) | The shipped kernel carries the fix, and the release check verifies it | fixed |
| AMD GPU, IOMMU and NPU driver CVEs listed on the security page | The kernel base (`v7.4-rc4`) and the NPU driver pin contain their fixes | fixed |
| Crafted GGUF files and llama-server requests (the llama.cpp advisories on the security page) | Our llama.cpp pin contains their fixes | fixed |
| A tampered or older image served as an update | Signed with `release-v3`; only a newer release than the running one installs | fixed |
| Lemonade's port reached from outside your network | tcp/13305 answers only on private and link-local ranges; the release check fails an image that opens it wider | fixed |
| Anyone on your network uses the model API | Lemonade has no API key by default, so its web UI and mobile app work out of the box. Console menu item 1 turns a key on | open by default: turn the key on |
| A container runtime as attack surface | The image carries no container runtime (no podman, docker or containerd), and the release check enforces it | not exposed |
| AMD CPU firmware bulletins (AMD-SB-4018, -7073, -7055, -7033) | These fixes arrive through your BIOS: look for StrixHalo PI 1.0.0.2d or later. The image also loads AMD's published CPU microcode early at boot, which takes effect only where it is newer than your BIOS's, and the release check prints your BIOS and microcode versions ([engine#3898](https://github.com/1bit-MONSTER/engine/pull/3898)) | update your BIOS |

## Known limits

- **Rollback after an update made by v2026.49's own updater.** The v2026.49 updater moves files out of the save layer
  without writing the rollback manifest v2026.50 needs, so `1bit-update --rollback` cannot put them back. The
  rolled-back v2026.49 then comes up without `/etc/udev/rules.d/99-1bit-kfd-render.rules`,
  `/etc/udev/rules.d/99-1bit-accel-render.rules` and `/etc/security/limits.d/90-1bit-npu-memlock.conf`: `/dev/kfd`
  and `/dev/accel/accel0` are `root:root 0600` and the memlock limit is 8192, so the NPU and GPU paths that need
  render access fail. Reproduced on our box on 12-07. An update made through the v2026.50 release stick rolls back
  cleanly (measured: the three files back with the same hashes, kfd and accel `root:render 0660`, memlock unlimited).
  Fixed for v2026.51 ([engine#3960](https://github.com/1bit-MONSTER/engine/issues/3960)).

  If you are on a rolled-back v2026.49 and need GPU and NPU access for your user back before v2026.51, this
  restores it. Run it as root, then reboot:

  ```sh
  # v2026.49 after a rollback that printed "some shadowed files did NOT come back": put back, by hand, what a v49
  # updater moved out of the save layer when it installed v2026.50 (its shadow dirs carry no manifest.tsv). Run as root,
  # then reboot. It never overwrites a file the save layer already has.
  U=$(readlink -f /initrd/pup_rw)                    # the overlay's upper dir = the save layer in use
  S=$(dirname "$U")/1bit-shadowed                    # the shadow dirs live beside it
  for d in $(ls -d "$S"/v2026.50-*/ 2>/dev/null | sort -r); do
    [ -f "$d/manifest.tsv" ] && continue
    ( cd "$d" && find . -mindepth 1 \( -type f -o -type l \) ! -name whiteouts ! -name opaque \
        | while read -r p; do u="$U/${p#./}"; if [ -e "$u" ] || [ -L "$u" ]; then echo "kept $p"; continue; fi; \
            mkdir -p "$(dirname "$u")" && cp -a "$p" "$u" && echo "restored $p"; done )
  done
  ```

- **Secure Boot.** The live USB boots with Secure Boot on only on a machine whose firmware trusts our kernel signing
  key. That takes a one-time key enrolment, which `1bit-install` queues; the stick has no enrolment path of its own, so
  until then boot the stick with Secure Boot off.
- Our gemma-3-4b-it Loom card fails its own nightly quality gates ([engine#3755](https://github.com/1bit-MONSTER/engine/issues/3755)).
- Two models side by side on the NPU are measured but need a driver change that isn't shipped yet.
- The JIT-cache guard above recovers the stalled start, but its root cause is open: the publication wait is
  global to the code queue ([engine#3916](https://github.com/1bit-MONSTER/engine/issues/3916)).
- On a box where an AMD ROCm SDK was installed into the save layer under `/opt/rocm-therock`, serve's scan can pick
  that `libhsa` over the one the release pins. Our test box hit this after the update; it does not affect a fresh
  install ([engine#3919](https://github.com/1bit-MONSTER/engine/issues/3919)).
- **The shipped NPU path works; one shortcut does not.** On the release stick, pulling `Qwen3-0.6B-NPU-1bit` loads
  in 612 ms and chats at 92.1 tok/s with no NPU driver errors. What still fails is asking a GGUF entry to run on the
  NPU (`onebit_backend=npu` on a GGUF, which has no converter): it retries and then reports a modprobe hint instead of
  the real reason. Not measured on an installed (disk) system in this run.
- The full list: [known issues](../KNOWN-ISSUES.md).

## How we tested it on the Ryzen AI MAX+ 395

On the box, on the signed image this release ships (`bafadc9b…36560`, 9,128,902,656 bytes): the release check
reported **69 rows: 62 pass, 3 skip, 4 fail**, and the four failures are our test box's own state, not the image
(`privileged-groups`: a `sudo` grant on that box; `base-modes`, `hrx-recipe` and `shadow`: a hand-edited
`/etc/DISTRO_SPECS`). Every engine row passed: chat (LFM2, **161 tok/s**), the HRX and Loom chat rows, the release key row, Lemonade 2026.50.7 and the update tools. A GPU serve answered `17 x 23 = 391` at
**43.2 tok/s**, and frame-cache placement measured 2782 MiB on the default arm against 4209 MiB on the upload arm.
On the stick, the extras run passed **16 of 16**, including a first-use fetch and serve of a community Loom package.

One board run on the stick under disk load is I/O bound: **55 pass, 13 skip, 1 fail**, the failure being the
placement row while model fetches wrote back to the USB stick; it passed on a clean re-run.

The stick then updated that install in place: the update verified the signature against the key passed in with
`ONEBIT_UPDATE_PUB`, wrote the slot the box was not booting, left a rollback manifest naming the 12 files it moved,
and the box came up on v2026.50 with `/data/1bit` verifying against `sha256sum -c`, the kernel parameter set intact,
`/dev/kfd` and `/dev/accel/accel0` at `root:render 0660` and memlock unlimited. Rolling back put v2026.49 up with the
three render/memlock files restored from that manifest; updating again from the stick returned the box to v2026.50.
The one rollback case this does not cover is an update made by v2026.49's own updater — see
[Known limits](#known-limits).

The key path was exercised on hardware rather than in a virtual machine: a v2026.49 box refused a set signed with
`release-v3` ("signed by key release-v3 (47258f67…), not by this release key (e8219a88…)”), the same set installed
once the key was passed with `ONEBIT_UPDATE_PUB` through the stick. From an image file, v2026.49's own
`1bit-update` checks hashes but not the signature, so it installs the set either way. v2026.50 carries `release-v3`,
so updates after this one need no override.

Not tested this round: a fresh install to disk (this run updated the existing install) and the second machine
(RX 9070 XT, no NPU).
