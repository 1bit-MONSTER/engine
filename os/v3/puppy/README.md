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
# `os/v3/puppy` — the Puppy recipe for 1bit OS v3

The owner's direction (2026-11-01) is a Puppy-based v3: the same image is the live/try stick and the
installed system (a frugal install on the NVMe with a persistent save layer), headless, with **our**
kernel, **our** drivers and **no distribution kernel anywhere in it**. The evaluation, the numbers and
the gates are in [docs/os-v3-live-puppy-eval.md](../../../docs/os-v3-live-puppy-eval.md); this page is
how to build it. **There is no Ubuntu `autoinstall` in v3** (owner, 2026-11-06: *"puppy and we will offer
install packages for distros"*): the installer puts this same Puppy appliance on the disk, and other
distributions are reached with our install packages ([install-any-distro.md](../../../docs/install-any-distro.md)),
not with this installer. The Ubuntu design in [docs/os-v3.md](../../../docs/os-v3.md) is kept as history.

| file | what it is |
|---|---|
| `kernel-puppy.fragment` | the kernel config delta: the medium/layer drivers Puppy's initrd needs **built in**. A fragment the kernel build appends, not a patch |
| `sign-vmlinuz.sh` | signs the kernel image with this machine's enrolled MOK, so Secure Boot's GRUB will load it. The key never leaves the box: a copy goes into a root-owned 0700 dir, is converted (it is an OpenSSH key) and is proved against the certificate before anything is signed. Idempotent |
| `sb-vars.sh` | OVMF's variable store with our certificate enrolled in `db`, so a QEMU boot verifies the appliance the way the board does |
| `mk-huge-kernel.sh` | our kernel as woof-CE's kernel package (`huge-<kver>.tar.*`: `vmlinuz-<kver>` + a zdrv SFS with the module tree, the firmware and a marker). **Refuses an unsigned kernel image** |
| `build.sh` | woof-CE's CI recipe in a throwaway container, with our kernel and the build root on a host filesystem. Host side only: it resolves the inputs, then runs `container-build.sh` |
| `pin.txt` | the inputs by commit or digest: the woof-CE commit, the build container (`ubuntu:24.04@sha256:…`), and `vercmp.c` by initrd_progs commit + sha256. `build.sh` **refuses a woof-CE clone at any other commit** (`WOOF_CE_UNPINNED=1` builds anyway, with a warning that the image is not reproducible from the tree); `container-build.sh` refuses a `vercmp.c` whose sha256 differs |
| `container-build.sh` | what runs **inside** the container (merge2out → kernel into `kernel-kit/output` → 0setup → 1download → 2createpackages → 3builddistro, then the embed and the artifact checks). Its own file since cycle 14: as a 300-line single-quoted `bash -c '…'` string inside `build.sh`, one apostrophe in a comment ended the quote and bash reported a syntax error a hundred lines away — five builds in this lane — and shellcheck could not check it at all |
| `g2-probe.sh` | gate G2: boot the built ISO headless in QEMU and keep the init's transcript, so "it boots on our kernel" is a measurement |
| `g3-probe.sh` | gate G3, artifact half: the ISO carries our kernel, **that kernel image is signed**, its zdrv carries the module tree, and `amdxdna`/`ec_su_axb35` are built for that kernel and signed. `--cert <mok.pem>` requires the image's signature to be the enrolled MOK's; `--require-mok` for the release gate |
| `mkimage.sh` | the shipped artifact: a GPT disk image (ESP with shim → grub, `1BIT-DATA` ext4 with the frugal install at `/1bit` and os/mini's data directories), so `os/mini/prepare-stick.sh` and the USB write work unchanged. All three grub entries **pin the boot media** (`pupsfs=1BIT-DATA`), so init never scans another drive — the board's scan had the JetKVM's USB mass storage and the internal NVMe in it — and refuses an unsigned kernel or an initrd whose init can exit. **Entry 0 is the headless console** (`pfix=copy,nox`: no X, a login on tty1 from Puppy's own `plogin` → `getty -n -l /bin/autologin` chain), entry 1 is the JWM desktop, entry 2 the serial root shell (owner, 2026-11-02: headless by default, the desktop for whoever wants it). Every entry ends with `console=ttyS0,115200 console=tty0`, because the LAST `console=` wins and `tty0` last is what makes the **screen** `/dev/console`: with the old order the owner watched a dead screen for ~90 s on the c14 board boot while Puppy's `Copying … to ram` and rc.sysinit's progress went to the serial port (item C of c15). `mkimage.sh` refuses the image unless every `linux` line carries it. `MODELS=<dir>` copies `*.gguf` and `*/model.q4nx` onto the data partition, which is how an HRX (GPU) model ships. The ISO stays a side artifact |
| `patch-init.sh` | the initrd's `/init` must never be able to exit: the 2 Nov board boot reached userspace, then panicked at 26.7 s with `Attempted to kill init! exitcode=0x00000000` because init's only failure path is `exec /bin/sh >/dev/console` and a shell whose reads fail exits 0. Installs `one_rescue`, traps `EXIT`, and replaces init's three `exec /bin/sh` failure paths, so a failed boot writes `/init-fail.log` (init log + dmesg + cmdline) onto `1BIT-DATA` and keeps a console alive for ever. `build.sh` runs it before `3builddistro` and verifies the packed initrd; `mkimage.sh` refuses an image without it |
| `panic-repro.sh` | the board's boot as a measurement: the artifact as a USB stick (`snapshot=on`), a second disk carrying an ESP and an ext4 root (the board's internal NVMe), an extra USB mass-storage device (the JetKVM), Secure Boot ON, and the stick hot-plugged after `DELAY` seconds. `--no-media` pins a label that does not exist, so the same harness shows whether an image panics (PID 1 exit) or logs and keeps its console |
| `usbgate.sh` | the USB-medium row, in the two halves that fail for different reasons. **Budget**: reads the initrd out of the shipped image and asserts its partition wait can outlast this board - the cycle-26 boot printed `Waiting for partition [1BIT-DATA]............... failed` on a healthy stick because the wait was 15 s and the kernel published `sda1 sda2` at **45.7 s**, behind two `usb 3-2: reset` cycles from the JetKVM's emulated media on the same xHCI controller (engine#1159). **Boot**: boots that image with its medium on USB mass storage on xhci and requires the appliance to come up on it |
| `vm-check.sh` | the TPUPPY-RELEASE rows that need no board, in QEMU over a serial root shell, **with Secure Boot on for the disk image** (`sb-vars.sh`'s store, `OVMF_CODE_4M.secboot.fd`, `smm=on`): bash + `sudo` + `apt install` (U1), lemond up with its key and `/api/v1/models` from inside the guest and over the forwarded port (U3), `1bit` on PATH and the EC driver in `ADDLIST` (U4). Hardware rows print as SKIP with the reason |
| `shell-login.sh` | U1: root, every uid >= 1000 and every account whose shell is a real `sh` log in to `/bin/bash` (the board's `u1-login` FAIL). One field in `/etc/passwd`, rewritten in `rootfs-skeleton` before `3builddistro`; `build.sh` asserts the packed image carries `usr/bin/bash` |
| `catalogue-manifest.py` | writes `etc/1bit/onebit-models.txt` (23 HRX + 4 NPU for the 2026-11-02 package) from the payload's `server_models.json`, the manifest `1bit-release-check`'s models row compares against the shipped catalogue |
| `1bit-install.sh` | U6: installs this booted appliance onto one disk — the same GPT shape (ESP + `1BIT-DATA`), the stick's own shim → grub chain, the frugal install and `/data` copied across, `.installed` written, and an `efibootmgr` entry first in `BootOrder`. The one value that differs from the stick is the data partition's **UUID** (`search --fs-uuid`, `pupsfs=UUID=…`, `1bit.data=UUID=…`), because two `1BIT-DATA` labels exist the moment a machine is installed (engine#539/#711). It also makes the installed machine a **persistent OS and not the live RAM image** (engine#712): a save folder `/1bit/<prefix>save` is created on the target (the stick has none on purpose — a live stick writes to RAM), and the copied `grub.cfg` gets `pfix=nocopy` instead of `pfix=copy`, so the installed system writes through to its own disk and mounts its SFS from it instead of copying ~1.4 GB into RAM every boot. `install-probe.sh` measures both on the installed disk's own boots. For engine#712 the same gate also measures the installed machine's own rows: the save layer and a write that survives a reboot, the `onebit` account with its one sudo rule and the machine's keys, and the server-shaped properties — firewall `-P INPUT DROP` on v4 **and** v6 with tcp/22 and tcp/13305 opened, a configured time source, the hostname, and `/data/logs` non-empty. |
| `stage-node.sh` | engine#3310: stages the pinned **Node.js + npm** (`pin.txt` `node_*`: official v24 LTS linux-x64, sha256-checked before it is unpacked) into `/usr/local/lib/nodejs`, with exec wrappers `node`/`npm`/`npx`/`corepack` in `/usr/local/bin`, so `lemonade launch <agent>` can follow its own `npm i -g <agent>` hint. npm's global prefix is `/data/npm-global` (the tree's `etc/npmrc`; `05onboard-data` makes it, `07onboard-user` hands it to `onebit` on an installed disk, `/etc/profile.d/91onboard-npm` puts its `bin` on PATH, `~/.npm-global` links to it for Lemonade's fallback lookup), so an agent survives a reboot on a live stick (RAM root) and on an installed disk. Installing an agent **needs the network**; offline, `lemonade launch` keeps printing its install hint. `container-build.sh` calls it; a cut that patches an SFS takes its `--manifest` lines. +39.5 MiB on the main SFS (measured: 495,226,880 → 536,666,112 B). Release-check row `node`. |
| `stage-debs.sh` + `python-venv.pin` | `python3 -m venv` with pip on the image: Ubuntu resolute's ensurepip (python3.14-venv) and the pip/setuptools wheels, sha256-pinned, files only; the base has Python 3.14 + venv but neither (measured), so a fresh install could not make a venv |
| `stage-radv.sh` + `radv.pin` | Mesa's RADV Vulkan driver for the image (Ubuntu resolute-updates mesa-vulkan-drivers 26.0.8-1ubuntu0.3, sha256-pinned): only `libvulkan_radeon.so`, its ICD file and copyright, so Lemonade's Vulkan backends run on the 8060S instead of the CPU; cut.sh maps them into the main SFS, container-build.sh into the skeleton |
| `stage-loom.sh` | engine#3350 rc1: puts the Loom route's server into the payload (`/opt/1bit-package/loom`: `loom-serve`, `libiree.so`, `libloomc.so` from the hrx-loom wheel `config/loom.config` pins, wheel and loom-serve sha256-checked; its RUNPATH is `$ORIGIN`) and the Loom cards `loom-cards.pin` lists (`/opt/1bit-package/loom-cards`, every file sha256-checked, no weights). `cut.sh` step 3 calls it. A clean online fetch runs a **card-revision preflight first** (`stage-loom.sh --check-cards`, also called by `cut.sh` before any sudo/work step): every pinned card revision must answer HTTP 200 on the Hugging Face API, or it lists the failing revisions and prints the exact `LOOM_CARDS_FROM=<dir>` line to seed the previous release's copies (`--cards-from` skips the network check); `cut.sh` accepts `LOOM_CARDS_FROM=<dir>` and refuses early if it is not a directory. `embed/usr/local/bin/1bit-loom-cards` (run by `10lemonade`) assembles each card on `/data/loom-cards` with its `parameter/` linked into Lemonade's Hugging Face cache, and `10lemonade` exports `ONEBIT_LOOM_SERVE` / `ONEBIT_LOOM_CARDS`. +53 MB (loom 33 MB, the Inkling card 20 MB) |
| `hook-rc-shutdown.sh` | engine#3287: puts one line into woof-CE's `/etc/rc.d/rc.shutdown`, after its `Executing` banner, that starts `/usr/local/bin/1bit-shutdown-watch` on rc.shutdown's pid. The watcher writes each shutdown step (`1bit-shutdown: step <pid> <command>`), and for a step still running after 10/20/40 s its state, wchan and kernel stack, to the kernel log, with the console log level raised to 7: a reboot that stalls shows where on the screen, the serial console, the next shutdown's dmesg snap and the efi-pstore record. `container-build.sh` runs it on the skeleton, `cut.sh` (BASE) on the base's copy. engine#3361: it also replaces the stray-unmount loop's `busybox fuser -k -m "$MOUNT_POINT"` with a kill of that pid list one at a time, skipping `$$`, `$PPID` and the console shell - the one-line kill SIGKILLed rc.shutdown and its caller whenever a reboot was started from a `/data` cwd, so nothing was left to call `/bin/busybox reboot`; no-reboot test `rc_shutdown_stray`. |
| `fix-init-commands.sh` + `embed/usr/bin/{systemctl,journalctl}` | engine#3848 follow-up: the image ships the Ubuntu `systemd` package (hard dep of `systemd-sysv`/`libpam-systemd`/`dbus-user-session`; removing it needs switching those and adding `systemd-standalone-sysusers`, so the package is kept) but PID 1 is BusyBox init. `/usr/bin/systemctl` and `/usr/bin/journalctl` are replaced by stubs that print `1bit OS uses BusyBox init: /etc/init.d/<service> {start\|stop\|restart}; logs in /var/log/messages and /data/logs` on stderr and exit 1. `/usr/sbin/halt` and `/usr/sbin/shutdown` were `systemd-sysv` symlinks to `../bin/systemctl` in **bdrv**, which sits above the main puppy SFS and shadowed Puppy's own halt link; the helper points both at `poweroff` and patches Puppy's `/usr/sbin/poweroff` script so its `halt`/`shutdown` basenames map to `poweroff` (`shutdown -r` still reaches `reboot`). `container-build.sh` fixes and repacks the layers after `3builddistro` and checks the effective script resolved in overlay order; `cut.sh` patches the base poweroff script, fixes the base layers and runs the same `--check-sfs` on the packed set; `tests/puppy_init_commands_test.sh` tests the helper/stubs and the SFS-precedence check on fixtures (nothing here runs halt/poweroff/reboot). |
| `embed/usr/local/bin/1bit-heavy` | engine#3350: `1bit-heavy [--reason T] [--max-seconds N] [--require] -- <command>` runs heavy work (a build, a quantization, a benchmark, a second large model) **without the loaded model next to it**: Lemonade holds (`POST /api/v1/hold`, 1bit-MONSTER/lemonade#58: in-flight answers finish, every model is unloaded, new requests wait instead of loading one), the command runs, and on any exit the hold is released and the same models come back with the same options. Exits with the command's status. On a Lemonade without the endpoint it warns and runs the command anyway (`--require`: refuses, exit 2). Release-check row `hold`. engine#3478: **a held turn waits up to 3600 s** - the default hold window (`--max-seconds`; Lemonade ends the hold at it even if the wrapper is alive) - and then for the captured models to reload; the appliance page's proxy lets a forwarded request wait **4500 s** (the window plus the 900 s socket timeout it always allowed for a load and a first token), so a default hold no longer cuts the page's turn at 15 min; a hold taken with a larger `--max-seconds` can still outlast the page's proxy. A held **streaming** turn on `/v1/chat/completions`, `/v1/completions` or `/v1/responses` starts its answer before the load and sends an SSE comment `: held <reason>` every 5 s while it waits (engine#3478, Lemonade `4cbf2f9`), so a client can tell "queued behind a hold" from "slow"; the comments stop when the hold clears. `/v1/messages` and the Ollama NDJSON routes do not (a comment is not valid NDJSON), and a non-streaming held request still waits silently up to the hold window. `tests/webapp_proxy_hold_timeout_test.sh` ties the window and the proxy's bound to one number |
| `embed/usr/local/bin/1bit-update` | the installed machine's **OS-level update** (engine#712): it writes the next appliance into the slot that is **not** running (`/1bit` and `/1bit-alt`, `psubdir=` on the boot line), checks the release first (the running set's own file names; `SHA256SUMS` verified for those files, and an unhashed release needs an explicit `--no-verify` because this path replaces the bootable appliance), verifies every byte after copying, checks the ESP has room before rewriting grub.cfg, writes that slot's GRUB entries (the headless default and the serial shell) from the NEW release's own boot line - `/1bit/cmdline` on the set, which mkimage.sh writes from the same variable as the image's grub.cfg, engine#3374 - putting back only the keys that name this machine (the `pupsfs=UUID=` / `1bit.data=UUID=` pin and `psubdir=`, and `pfix=nocopy` for an installed disk), so a release's changed kernel parameters arrive by update rather than staying at whatever the machine was installed with, and flips `set default` to it — the set that is running is never touched, so the previous appliance stays bootable and `--rollback` is one line. Both slots reach the SAME save layer through a relative `upup64rsave` symlink, so an update changes the OS and not the machine. `--status` says which slot runs, what each holds and what GRUB boots. engine#3342: a save-layer copy of a release file would keep the OLD code over the new release (v2026.48 kept c35's `05onboard-data`), so after writing the slot it moves every upper entry on a path `embed/etc/1bit/release-owned` names (1bit's code and the base boot scripts; never accounts, network, keys or other machine state) out of the overlay into `<save layer>/1bit-shadowed/<release>-<time>/`, where a hand edit can still be read; `--shadowed` lists them (exit 1 when any) and release-check's `shadow` row fails while one is there. engine#3914: the `--target-data` path (a release stick writing into another disk's install) also verifies the set's signature with the INSTALLED system's own release key before anything is written, and `--allow-unsigned` waives only a *missing* one (a dev stick). The set's `/1bit/cmdline` is listed in `SHA256SUMS` and checked against it (the parameters it writes become the installed machine's next default entry), and its keys pass through an allowlist (`slot_param_known`) - anything else is dropped and said |
| `embed/usr/local/bin/1bit-stick-update` | engine#3909 (owner, v2026.50 hardware run): the release stick updates an install on ANOTHER disk in place, from its GRUB entry **`1bit OS - update the installed 1bit OS on this machine (keeps your data) (1bit.updater=1)`** or the console installer's **`u` update the existing install** (offered first when an install is found; several installs are said plainly and only the explicit `i` reaches the erasing install). It finds exactly one `1BIT-DATA` with `.installed` on a disk other than the stick's (none or several: refused), shows the disk, the installed and the new release, the slot it writes and that the save layer is kept (`1bit-update --dry-run`: target mounted `ro,noload`, ESP read-only, nothing written), asks for the word `update`, then runs **`1bit-update --target-data <dev> /data/1bit`** - the in-system update's own code: the same verification, refusals (a target slot with its own save layer, the stick's own disk, an unknown boot disk, an older or unorderable release unless `--force`), save-layer link, the new release's boot line with the install's own keys, and the `set default` switch. The install's running slot is its GRUB **default**'s; a default that is not one of the two 1bit slots' entries, or a `grub.cfg` with a `submenu` (GRUB counts it as one entry), is refused rather than guessed. Every switch records the default it leaves (`/data/.1bit-update-prev-default`), so `1bit-update --rollback` restores that exact entry. Then BootNext goes to the install's `1bit OS` firmware entry and it reboots; no entry: "remove the stick". **Trust (v2026.50, engine#3914): the set's SIGNATURE, checked with the INSTALLED system's key** - `/1bit/SHA256SUMS.sig` is made at the cut (mkimage.sh, `tools/release_sign.py sign --domain stick-set`, the release key) and `1bit-update --target-data` verifies it against `etc/1bit/release-pub` read out of the install's own running slot, so a stick whose `/1bit` was rewritten is refused however well its `SHA256SUMS` matches; the `SHA256SUMS` check stays as the damage check. `/1bit/cmdline` is IN that `SHA256SUMS` (engine#3914 review): the updater writes those parameters into the installed machine's default entry, so the signature has to cover them, and the updater checks their hash too - a line changed after signing is refused, nothing is written. On top of that the installed entry only ever gets keys mkimage.sh's own `headless=` writes (`slot_param_known`): an `init=`, `module.sig_enforce=0` or `rd.break` in a release's line is dropped and said, never copied through. An install that predates the release key, or an image cut without `RELEASE_KEY`, is refused unless that system is given `--allow-unsigned` (which waives ABSENCE only, never a signature that does not verify). Authenticity of the image itself still comes from verifying its own signature before writing the stick, and from Secure Boot on the kernel |
| `stick-update-gate.sh` | engine#3909 in a VM (install-probe's q35 + Secure Boot): an installed older release (install-probe's `target.img` + its firmware vars) and the new stick. No install / two installs refused; the console installer's offer; a target slot with its own layer and the stick's own data partition refused; the update typed in; the reboot with the stick still in comes up on the INSTALL by BootNext, `/1bit-alt` running the new release on the same save layer; `--rollback` to the old release; then strixhalo's shape (custom entry, default on `/1bit-alt`): a default on the custom entry refused, the second update writes `/1bit`, and `--rollback` returns the default to the alt index exactly. `tests/stick_update_e2e_loop_test.sh` runs the same scripts on loop disks (ctest, root) |
| `update-gate.sh` | engine#712's update path, measured on an installed disk over FOUR boots: write a marker into the save layer, `1bit-update <release>`, come up on `psubdir=1bit-alt` with `PUPMODE=12` and the new set's own marker file + the old state, **run a second update from there** (the case that used to be refused: its target slot holds the machine's own layer) into `psubdir=1bit` with the second set's marker, the first set's gone and no nested link, then `1bit-update --rollback` and come up on the first updated set with both sets intact. `RESET=1` puts a used disk back to the post-install state so the gate can be re-run without re-installing. The "next release" is built by the gate (the installed disk's own SFS plus one file), so which set is running is a fact read off the machine |
| `packages-extra` | package rows the acceptance needs and woof-CE's set does not have (`sudo`, `apt`, `mokutil`, `openssh-server`, `fdisk` — measured: the built rootfs had `fdisk` and no `sfdisk`, so the installer could not write a GPT), with the measurement that justifies each |
| `spec-insert-rows.sh` | puts those rows inside `PKGS_SPECS_TABLE`, before its closing quote; idempotent |
| `embed/usr/local/bin/1bit-record` | screen-record the demo, on the stick, with nothing but the image: `start` = ffmpeg x11grab of `$DISPLAY` (`:0`) at 30 fps, libx264 crf 23, into `/data/recordings/1bit-demo-<date>-<time>.mp4` on `1BIT-DATA` (`-movflags +faststart`, so a recording cut short by a power-off is still playable); `stop` finalises the mp4 and prints the file, its size and its duration; `status` says what is recording or what the last recording was. `demo` = start, record while you chat, stop on one click. Proven under Xvfb: `h264 1280x800 yuv420p 30/1 fps`, 13.1 s, 101 KB |
| `embed/opt/1bit/webapp/index.html` + `etc/init.d/24onboard-webapp` + `usr/local/bin/1bit-lemonade-webapp` + `etc/xdg/autostart/1bit-lemonade-webapp.desktop` | the chat screen the desktop opens, **because Lemonade's own web UI cannot chat in this image's browser**: measured 2026-11-02 in Pale Moon 33.0.1, its UI renders but a prompt sends no request, and a capability probe in that browser names the gap (`MISSING: TextDecoderStream, AbortSignal.timeout, CSS backdrop-filter, CSS :has()`), while the same browser streams happily from `fetch` + `response.body.getReader` + `TextDecoder` — which is all this page uses (measured: `198 SSE chunks, 0.9 s, 972 chars`, twice). Served on loopback only (`python3 -m http.server` on 127.0.0.1:8080), opened by the autostart with the API key from `/etc/1bit/lemond.conf` in the URL (the page keeps it in `localStorage`), so nobody types a 48-character secret on camera; the real UI stays one link away in the page header |
| `embed/usr/local/bin/1bit-console` | **what runs on tty1, and the chain that keeps it from ever being a dead screen.** It execs `1bit-console-tui` first (built from `console-tui/` by `build-static.sh`, embedded as `CONSOLE_TUI_BIN`) and **execs the dialog menu below on any exit, zero or not** - so the menu is the fallback, not the console. The TUI's own page is `console-tui/README.md`: a full-screen ratatui dashboard (CONNECT block with the URLs, a QR, Lemonade/GPU/NPU/models/fans panels, a scrollable log, nine actions by number, `--status`/`--snapshot`/`--version` for the gates; `--selftest` is the menu's, not the TUI's) that paints its first frame **before** anything is probed (engine#1322), so a boot-time scrape of tty1 cannot read a blank screen. Cycle 31's sfs differs from cycle 30's in the console TUI and the payload directory - in the console's own words and nothing else |
| `embed/usr/local/bin/1bit-console-menu` | **the fallback console** (owner, on the cycle-14 board boot: *"no menu system"*): what tty1 gets when the TUI cannot draw a terminal or exits. A headless boot's tty1 used to be a bare root prompt; it is now a dialog menu: a 7-line status block (release tag, hostname, LAN address, Lemonade + its URL, HRX device and free VRAM, NPU/amdxdna/firmware, Secure Boot, fans + temps, `/data` free, models downloaded) over nine items — API key (behind a confirm), quick chat test per backend with tok/s, network (renew DHCP, session-only static address, hostname), models (list/pull/delete through the release CLI), the guarded installer, the desktop for this session, bash, logs, reboot/power off. It redraws every 15 s, never exits to a dead console (a terminal ncurses cannot draw on gets the same information as plain text), and `--status` / `--run N` / `--selftest` run every item without a keyboard, which is how `vm-check.sh` measures it. Two things measured rather than assumed: an 80×25 tty cannot fit a 12-line prompt and nine items (item 9 was never drawn), and `dialog` writes its result on **stderr**, where ncurses' gpm warning also lands — `choice=libgpm:…` made every item do nothing, so `--no-mouse` |
| `embed/etc/hostname`, `embed/etc/modprobe.d/1bit-quiet.conf` | the appliance is `1bit-os`, not `puppypcNNNNN` (`rc.sysinit` only invents a name while `/etc/hostname` holds the stock word), and the boot log is not asked to explain a duplicate `pcspkr` registration (`snd_pcsp` and `pcspkr` both bind the PC speaker: the ALSA one is blacklisted; the HDMI infoframe line is a real amdgpu message and stays) |
| `embed/` | the files PAYLOAD=... drops into the rootfs (into `rootfs-skeleton`, which is what `3builddistro` copies): `05onboard-data` (mounts `1BIT-DATA` at `/data`, copies the package's sealed NPU sets onto it, and registers the models with Lemonade — a `.q4nx` directory under the **catalogue's** NPU id, so an NPU model is never registered behind an HRX id), `10lemonade` (the server), `20onboard-ssh` + `root/.ssh/authorized_keys` (U7: host keys, StrictModes' two modes, sshd), `21serial-console` (a root shell on ttyS0, only on `1bit.serial=1`), `etc/1bit/libhsa.env` (the no-SVM trio, engine#715), `etc/profile.d/90onboard-limits` (memlock) |

## A kernel bump, end to end

The kernel is ours, so a kernel move is this list. Nothing in Puppy is patched for it.

```sh
# 0. what the fragment must say now: each line carries our value today, so a symbol that becomes =y
#    upstream is visible in the diff, and the comments name the failure it prevents
less os/v3/puppy/kernel-puppy.fragment

# 1. build the kernel with the fragment appended (the weekly kernel build already takes a fragment):
#    the .config gets the fragment, then `make olddefconfig`, then the usual clang/LLVM=1 build, then the
#    release kernel packages (linux-image-<kver>.deb + its headers), as docs/kernel.md describes.
#    Verify the deltas actually landed before packaging. A fragment symbol that this version's Kconfig
#    does not know is silently dropped by olddefconfig, so check every line of the fragment itself
#    (26 symbols today) rather than a hand-written list that drifts:
missing=0
for sym in $(grep -oE '^CONFIG_[A-Z0-9_]+=y' os/v3/puppy/kernel-puppy.fragment | cut -d= -f1); do
    grep -qx "$sym=y" /boot/config-<kver> || { echo "MISSING $sym"; missing=$((missing+1)); }
done
echo "$missing missing (0 is what a gate wants)"
#    One of them, CONFIG_DRM_SIMPLEDRM, is a *driver* choice: it is what gives tty1 a console on a box
#    whose GPU driver is not up yet, and in a VM. If it is ever dropped, the install screen has no screen.

# 2. build the out-of-tree modules against that kernel and sign them with the MOK (docs/kernel.md):
#    amdxdna (0.18.0, third_party/xdna-driver's pin) and ec_su_axb35. They land in
#    /lib/modules/<kver>/updates/ and mk-huge-kernel.sh refuses them otherwise.

# 3. stage the kernel tree the way os/v2/mkdebs.sh takes it:
#      <stage>/boot/{vmlinuz,config}-<kver>   and   <stage>/lib/modules/<kver>/
#    (image deb unpacked + the whole /lib/modules tree, updates/ included)

# 3b. SIGN the kernel image, before it is packaged. `make bindeb-pkg` output is unsigned, and with Secure
#    Boot on the chain stops at grub with `error: bad shim lock signature / you need to load the kernel
#    first` - which is exactly what the 2 Nov board boot did, on a stick whose modules were all signed and
#    whose every VM row passed, because a `-kernel` QEMU boot verifies nothing. Signing uses the same MOK
#    the box's own Ubuntu kernel carries, on the box the key lives on, and the key is never printed or
#    copied off it (a 0700 temp copy is converted, proved against the certificate, and wiped):
os/v3/puppy/sign-vmlinuz.sh <stage>/boot/vmlinuz-<kver>
#    prints the release string, the signer subject and the sha256 of the signed image; re-running on an
#    already-signed image is a no-op (sbsign would otherwise stack a second signature).

# 4. our kernel as woof-CE's kernel package:
os/v3/puppy/mk-huge-kernel.sh <stage> <out-dir>
#    writes <out-dir>/huge-<kver>.tar.zst  (vmlinuz + kernel-modules-zdrv-<kver>.sfs)
#    and prints the module count, the sizes and each out-of-tree module's signer. It refuses:
#      - a vmlinuz whose embedded release string is not <kver> (file(1) reads the setup header),
#      - a module built for another kernel (modinfo -F vermagic),
#      - an unsigned module (modinfo -F signer) - Secure Boot refuses those at load,
#      - an unsigned KERNEL IMAGE (sbverify) - step 3b, and grub refuses it under Secure Boot.

# 5. rebuild the Puppy with it (about 15-25 min in the container, mostly downloads the first time).
#    The build root defaults to $HOME/wt/1bit-puppy-build because it has to be on a filesystem that
#    allows device nodes: 3builddistro mounts an overlay for every petbuild chroot, and debootstrap needs
#    a usable device node in its target - /tmp on this box is tmpfs,nodev and fails both (measured, traps
#    6 and 7 in the evaluation). BUILD_ROOT=<dir> overrides it, and a nodev/noexec root is refused
#    before the downloads start.
os/v3/puppy/build.sh resolute64 <kernel-out-dir> <puppy-out-dir> [woof-CE-dir]
#    (woof-CE defaults to $HOME/wt/woof-CE - not /tmp, which a reboot empties; the 4th argument is the
#    clone, and the build copies it into the build root itself)
#    The clone must be at the woof_ce_commit in os/v3/puppy/pin.txt:
#      git clone https://github.com/puppylinux-woof-CE/woof-CE ~/wt/woof-CE-pin && git -C ~/wt/woof-CE-pin checkout <woof_ce_commit>
#    A new BUILD_ROOT downloads 2.6 GB again, and one mirror hiccup over a thousand files fails the
#    build (measured: one package, all four mirrors, and the URL was fine minutes later). If the box has
#    built before, seed the cache instead: sudo cp -a <old-build-root>/local-repositories <new-build-root>/
#    <puppy-out-dir> gets the ISO and the four SFS - the SFS files are the frugal install.
#    LIBHSA_DIR=<dir> installs the WHOLE release-gated HSA runtime set at /opt/rocm-therock/lib
#    (libhsa-runtime64.so.1 + the librocm_sysdeps_* set + librocprofiler-register.so.0) and points
#    /opt/1bit/libhsa at it. The set, not one file: the engine tries /opt/1bit/libhsa first and
#    /opt/rocm-therock/lib second, with a recursive scan of /opt/rocm-therock only as a last resort
#    (engine#3919; ONEBIT_HRX_LIBHSA is a CMake definition, not a variable, and it is tried before
#    both), and the pinned libhsa's RUNPATH is $ORIGIN, so it cannot load without its siblings -
#    measured on the cycle-13 board boot, which found no HRX device at all. The build refuses an
#    incomplete set or one `ldd` cannot resolve. The release kit's own 1bit-llama directory holds a
#    complete set.
#    PAYLOAD=<unpacked lemonade-onebit-<tag>> embeds the release package (U3/U4): copied to
#    /opt/1bit-package with /etc/init.d/10lemonade starting it at boot, and the build refuses an image
#    whose SFS set lacks the engine, the launcher, /usr/local/bin/1bit, the service, the owner's key or
#    the ADDLIST line in the packed /etc/rc.d/MODULESCONFIG. It writes into rootfs-skeleton, because
#    3builddistro deletes and rebuilds sandbox3/rootfs-complete from it (measured: writing into the
#    sandbox copy is silently discarded, image still green).
#    build.sh copies <out-dir>/huge-*.tar.* into woof-out_*/kernel-kit/output/ before 3builddistro,
#    which is what makes the image carry OUR kernel. Empty that directory and woof-CE silently
#    downloads a stock Ubuntu kernel instead - the trap the evaluation paid for.

# 6. re-gate: G2 (boots on our kernel), G3 (the kernel image is signed, amdgpu/amdxdna/ec_su_axb35
#    present and signed; devices on the board) and G4 (Secure Boot with the shim/MOK chain), then the
#    release check inside the VM.
#    g2-probe.sh <iso> <work> and g3-probe.sh <iso> <work> [--kver <kver>] [--cert <mok.pem>]
#    [--require-mok] read the image; vm-check.sh <iso|img> <work> boots it and answers the U1/U3/U4 rows
#    over a serial shell. For the .img it also builds sb-vars.sh's variable store and boots with Secure
#    Boot ON (OVMF_CODE_4M.secboot.fd, smm=on), so an unsigned kernel is caught here and not on the board;
#    the `sb state` row is the guest confirming it. A failed Secure Boot boot prints `FAIL sb chain` with
#    grub's own message. The .iso cannot carry that row: a -kernel boot verifies nothing.
#    usbgate.sh <img> <work> is the medium row: the image's own initrd must wait longer for the partition
#    than this board needed (45.7 s, engine#1159), and the image must still come up with its medium on USB
#    mass storage on xhci.
os/v3/puppy/sb-vars.sh <work>/vars.fd    # what vm-check.sh runs for itself
```

## Cutting a release image (`cut.sh`, engine#3287)

`os/v3/puppy/cut.sh <engine build dir> <tag> <out dir>`, run from the engine tree that configured the build, is the cut:
it re-packages the engine from that build (and refuses a build whose `1bit version` names another commit - reconfigure
after a checkout), rebuilds Lemonade at the tree's pin, and assembles `lemonade-onebit-<tag>/` from those two **in the
same run**, so a re-roll cannot leave a stale staged payload behind. The image is built from woof-CE
(`WOOF=<woof-CE> KERNEL_DIR=<dir>`, through `build.sh`) or, without woof-CE, by patching a released base
(`BASE=<osfiles dir>`, through `patch-sfs.sh`; `BUILT-FROM.txt` then says the base layers were not rebuilt). `ESP=`
names the signed shim chain mkimage embeds.

It refuses to start outside a memory-capped cgroup of at most half the RAM (5 Dec): run it as `flock ~/.cache/ryzen-heavy.lock
systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 bash os/v3/puppy/cut.sh ...` (`ONEBIT_CUT_UNCAPPED=1` overrides on an
otherwise idle host). Its mksquashfs runs use 4 processors and a 2 GB cache.

Before anything is kept, `image-probe.sh <img> --payload <dir> --tag <tag>` opens the image's **own** filesystem
(debugfs at the partition's byte offset and unsquashfs on the SFS file - no mount, no root, so "could not mount" is not a
way to skip), checks `/1bit` against its `SHA256SUMS`, and compares `opt/1bit-package` with the payload tree byte for
byte plus the release identity. Exit 0 pass, 1 mismatch, 2 could not look; the cut stops on anything but 0. Then
`archive-image.sh` copies that exact image to `$ONEBIT_IMAGE_ARCHIVE/<tag>/` (default `~/release-archive`) with its
sha256, the probe log and `BUILT-FROM.txt`, verifies the copy, and never overwrites a tag. Write the stick from the
archived path; `image-probe.sh <archived img> --engine-sha <sha> --tag <tag>` re-checks it at any time.

Measured 2026-11-22 on ryzen (engine main + #3313 + #3315, base v2026.47): the whole cut takes about 4 minutes from a
built engine tree, the probe passes the result (130 payload files byte for byte), and against the tested c35 image
(sha256 `562dd9b6...`) it passes c35's payload and fails (exit 1) a fresh build's.

## What runs in the image at boot

PID 1 is not systemd: `/etc/rc.d/rc.services` runs every **executable** script in `/etc/init.d` with
`start` and every script there again with `stop` at shutdown (a built resolute64 rootfs ships 295 files
under `/lib/systemd/system` and nothing reads them). So a service is executable-or-invisible, and the ones
this recipe ships are:

| service | what it does |
|---|---|
| `05onboard-data` | finds `1BIT-DATA` (`1bit.data=` on the boot line, else the label), mounts it at `/data`, creates the contract dirs, points `/etc/1bit/lemond.conf` at `/data/lemonade/lemond.conf`, copies `/data/ssh/authorized_keys` and links the host key from `/data/ssh`, and registers `/data/models` in Lemonade's `user_models.json` |
| `10lemonade` | starts `/opt/1bit-package/lemond-onebit` **under `/usr/local/bin/1bit-supervise`** (a crash supervisor: restarts it when it exits, 5 restarts in 2 minutes then gives up and logs the crash loop; the Loom companions watcher runs under the same helper), binds `0.0.0.0:13305`, logs to `/var/log/lemond-onebit.log`. **No key by default** (cycle 20, the owner's "blank key": the appliance ships like stock Lemonade). A key is opt-in and lives in `/etc/1bit/lemond.conf` (mode 600, a symlink onto `/data`) — console menu item 1 mints one, removes it, and restarts this service so lemond comes up in the other mode; nothing else in the image holds it; **Opt-in memory cap (default OFF):** `ONEBIT_LEMOND_MEMORY_MAX_MB=<1..1048576 and <= MemTotal>` in the same conf passes `/usr/local/bin/1bit-memcap --max-mib N --` as the supervisor's child command; the supervisor stays outside the cgroup, so `memory.oom.group=1` kills lemond + its model server tree and the supervisor restarts it. Invalid values or a missing helper refuse the start rather than running uncapped. |
| `embed/usr/local/bin/1bit-memcap` | engine#3848 follow-up, opt-in cgroup v2 per-service memory cap (BACKLOG init finding: none before; cgroup v2 mounted, memory available, `subtree_control` empty). Default OFF (unset/empty/0): 10lemonade launches lemond exactly as before and touches no cgroup. When `ONEBIT_LEMOND_MEMORY_MAX_MB` is set (integer MiB, 1..1048576 and not above MemTotal; junk/empty/zero/missing/over-MemTotal values are refused before anything is created or a command runs): creates `/sys/fs/cgroup/1bit-lemond` (enabling `+memory` in root `subtree_control` only if absent), writes `memory.high = memory.max = N MiB`, `memory.oom.group=1`, and **`memory.swap.max=0`**, moves itself into `cgroup.procs`, then `exec`s lemond; 10lemonade stop (`/run/lemond-onebit.memcap` marker only after a capped start) kills leftovers via `cgroup.kill`, removes the cgroup and restores the empty root `subtree_control`. **Why swap.max=0:** the image boots zram swap; measured on strixhalo a 128 MiB child under a 64 MiB memory.max/high cap survived with `memory.current=63.9 MiB` + `swap.current=67.7 MiB` (rc 0, no OOM); with `memory.swap.max=0` the same child was killed (`rc -9`, `oom_group_kill=1`). **What the cap counts:** cgroup-charged CPU memory — lemond, its model-server children, their anonymous memory (CPU weights/KV/heap), charged page cache and kernel memory. **What it does NOT count:** kernel-side GPU GTT buffers on this UMA box (amdgpu/TTM buffer objects are not charged to a user cgroup; a GTT suite ran clean under `MemoryMax=4G/2G` in the OKF measurements), nor NPU memory; an HRX/GPU/NPU model can exhaust GTT/VRAM while `memory.current` stays low, and the planner still reads host `/proc/meminfo`, not this cap. It is a CPU-memory runaway guard, not a GTT/VRAM quota. **Measured CPU rig** (`tests/lemond_memcap_test.sh`, root cgroup arm): 64 MiB cap, real `1bit-supervise` outside (`/proc/<pid>/cgroup = 0::/`), fake lemond tree (parent + 160 MiB child) killed together (`oom_kill=3`, `oom_group_kill=1`, supervisor log `child exited rc=137 ... restart 1/5`), restarted lemond rejoined `0::/1bit-lemond` and its 16 MiB allocation showed `memory.current` ≈22–23 MiB (22,683,648 B and 23,842,816 B in two runs), `memory.swap.current=0`; cleanup removed the cgroup and restored empty root `subtree_control`. **Actual engine CPU example** (strixhalo 2026-12-21, `/data/ci/hw-gate/models/Qwen3-0.6B-Q4_K_M.gguf`, `1bit serve --device cpu --ctx-size 512` under cap 1024 MiB): ready and HTTP 200 with `memory.current=786,518,016 B` (~750 MiB), `memory.peak=805,683,200 B`, `memory.swap.current=0`, `/proc/<pid>/cgroup = 0::/1bit-lemond`; at the model's default 40960 context the same 1024 MiB cap OOM-killed the loader (rc -9) before ready. **Order/rollback/edge checks (adopted from the outside T35 take):** `+memory` is written to the parent `cgroup.subtree_control` before `mkdir` or any child limit; a refused parent write leaves no group; `memory.high == memory.max` by design (`high <= max`); bad/over-MemTotal sizes are refused before any command runs (no error inside a command substitution); a failure after `mkdir` (e.g. missing `memory.swap.max`) removes the created group's known control files and restores a root controller the helper enabled; a pre-existing group is reused deliberately for supervisor restart after OOM (the standalone take refused it), and `--cleanup` kills leftover service descendants before `rmdir`. **T35 NOT PROVEN list addressed on the box:** real-kernel no-internal-process/exec: root rig on this kernel accepted parent `+memory`, leaf limits, a real PID written to `cgroup.procs` (helper writes `$$`, not `0`), `/proc/<pid>/cgroup = 0::/1bit-lemond` for restarted lemond and its child, supervisor `0::/`, and `oom_group_kill=1`; permissions: init runs root, a non-root run against real `/sys/fs/cgroup` refused naming `cgroup.subtree_control` (`osfix/nonroot-refusal.out`), fake-tree arms cover refused writes/rollback; OOM/high: real-kernel group-kill measured; shared-memory GPU: `memory.max` counts cgroup CPU memory (Qwen3 CPU 786,518,016 B), NOT kernel-side GTT buffers — OKF measured on strixhalo that a GTT suite runs clean under cgroup `MemoryMax=4G` and `2G`, and the planner reads host `/proc/meminfo`, not the cgroup. |
| `07onboard-user` | **the installed machine's normal account** (engine#712): on an installed boot only (`/data` mounted with `1bit-install`'s `.installed` on it) it creates `onebit` — home, bash, **locked password** so a key is the only way in — installs `/data/ssh/authorized_keys` as its `0600` key file (re-applied at every installed boot, exactly as `20onboard-ssh` does for root), and appends **one** sudo rule, `onebit ALL=(ALL) NOPASSWD: ALL`, backed up and proved with `sudo -n true` as that user, rolled back if it fails. A live stick exits without touching anything: a machine that forgets stays root-only |
| `zz-onboard-net` + `usr/local/bin/1bit-network` | **the persistent network identity** (engine#712): `1bit-network set-static <addr/prefix> [gateway] [dns…]` validates the answer, writes `/data/net.conf` (data partition, so it survives an appliance update) and applies it now through connman's own CLI; `zz-onboard-net` applies the same file at every boot, and does nothing at all when the file is absent or does not validate (a bad file leaves the link on DHCP rather than half-applying). `1bit-network reset` is the whole recovery path: it deletes the file and gives the interface back to DHCP. The console's own static action stays session-only on purpose |
| `20onboard-ssh` | `ssh-keygen -A`, `/root/.ssh` 700 + `authorized_keys` 600, then sshd. An image with no key provisions no listener |
| `21serial-console` | a root shell on `/dev/ttyS0`, only when the command line carries `1bit.serial=1` (that shell has no password, so it is opt-in) |
| `26onboard-board` | `os/mini/board.sh` as `/usr/sbin/1bit-board` (the path release-check's `fans` row reads): EC fan curve, power profile and the detached boost loop, on a board whose DMI it knows; on any other machine it writes nothing and says so |
| `27onboard-installer` | only on the `1bit.installer=1` boot entry: starts `1bit-console-install` on ttyS0 (when `1bit.serial=1`) or tty1; on the `1bit.updater=1` entry (engine#3909) the same with `1bit-console-install --update` (the stick updater) |

tty1's login is `/usr/local/bin/1bit-console` (inittab), not Puppy's `plogin`: on a headless boot it is
plogin's last step and nothing else (`getty -n -l /bin/autologin … tty1`), because on the 2026-11-02 board
boot plogin's chain left **no prompt on tty1** while the same image gave one in QEMU. Every other boot still
execs `plogin`, which is what lays out the first X session on the desktop entry.

Two facts about the console that cost VM runs: the boot transcript is written to ttyS0 but the console
Puppy leaves you with is **tty1**, so serial input goes nowhere without `21serial-console`; and `pfix=nox`
is what makes `rc.country` ask for a keyboard layout and timezone (`init` creates `/tmp/bootcnt.txt`), so
the appliance's normal boot asks nothing and those dialogs are a debug-mode artefact.

Two naming rules make this work, and both are silent when broken:

- **the kver comes from the tarball name.** woof-CE parses it out of `huge-<kver>.tar.*`, and `3builddistro`
  then renames `vmlinuz-<kver>` to `vmlinuz` and `kernel-modules*<kver>*` to the zdrv. `mk-huge-kernel.sh`
  writes exactly that name; renaming the file breaks the pairing with no error.
- **the zdrv is where the modules live at boot**, mounted and unioned over `/` by Puppy's initrd, which
  is why the firmware sits inside it at `/lib/firmware/...` and why `modules.dep` is generated at build
  time (`depmod -b`) instead of on the machine.

## Cycle 14: what the first board boot that reached the engine found

The 2026-11-02 cycle-13 hardware boot passed 25 of 29 rows (NPU chat through Lemonade at 93–95 tok/s) and
left six reds, each one a measurement rather than a guess. Cycle 14 closes them:

| the board said | the cause, measured | the fix |
|---|---|---|
| `hrx-device`: `no HRX0` (`Available devices: (none)`), and `chat-hrx` never answered | **nothing ever opened `libhsa-runtime64.so.1`.** `ONEBIT_HRX_LIBHSA` is a CMake **compile definition**, not a variable (`CMakeLists.txt:279`, `cmake/hrx.cmake`), so the line in `/etc/1bit/libhsa.env` was inert; the engine resolves `--hrx-libhsa` → the path **baked at build time** → a recursive scan of `/opt/rocm-therock` (`app/serve.cpp:201`). The shipped binary's baked path is the release builder's TheRock, which an appliance does not have. Second defect on the same path: the pinned libhsa has `RUNPATH=$ORIGIN` and four `librocm_sysdeps_*` + `librocprofiler-register` NEEDED entries, and the image shipped the single file (`ldd`: 4 `not found`) | `build.sh LIBHSA_DIR=<dir>` installs the **whole set** flat at `/opt/rocm-therock/lib` (the path the scan walks), makes `/opt/1bit/libhsa` a symlink to it, exports `LD_LIBRARY_PATH` from `libhsa.env` (the trio there was never exported either), and **refuses** an incomplete set or one `ldd` cannot resolve. Row `U3 hsa runtime`: the set, `not-found=0`, and a `ctypes.CDLL` by **bare soname** in the guest |
| the image booted with `amdgpu cwsr_enable=1` and no TTM parameters, unlike the install it was validated against | an APU serves models out of GTT (the ceiling is `ttm.pages_limit` in 4 KiB pages), and HRX's CWSR save area placement is the no-SVM trio's job | every grub entry now carries `ttm.pages_limit=31457280 ttm.page_pool_size=31457280 amdgpu.cwsr_enable=0`; row `boot gtt` reads them off the running boot |
| the stick boots on the DRAM-less YMTC PC41Q-2TB it ships with and `nvme` logs a stream of `IO_PAGE_FAULT`s | the driver over-reads that drive's 32-entry PRP list; `NVME_QUIRK_DMAPOOL_ALIGN_512` is the driver-side fix (engine#2478: 2–83 faults/h, then 0 over 7 h with it), and the running kernel's `nvme_id_table` does not carry PCI id `1e49:1081` yet | every grub entry carries `nvme.quirks=1e49:1081:dmapool_align_512`, `mkimage.sh` **refuses** a `grub.cfg` without it, and row `boot nvme quirk` reads it off the running boot. The kernel-table half is engine#3088 and needs the kernel tree |
| `u2-console`: no login prompt on tty1 | inittab respawns `plogin`, whose tail is `exec getty -n -l /bin/autologin … tty1`, and on that boot the chain left nothing on tty1 — while the same image gave a prompt in QEMU | inittab's tty1 entry is `/usr/local/bin/1bit-console`: that last step on a headless boot, `exec /bin/plogin` on every other (the desktop needs plogin). Row `U2 tty1 owner` says which process owns tty1 |
| `gguf` FAIL on a model that was on the partition | not a registration bug: `05onboard-data` registers a `.gguf` under the **catalogue's** lower-cased id (`qwen3-0.6b-q4_k_m-1bit`) and `os/mini/release-check.sh` compared the file's own spelling with `grep -F` (case sensitive) | the row asks the same question case-insensitively (`have_model_ci`) |
| `fans` SKIP: `no /usr/sbin/1bit-board` | the tool existed in `os/mini` and was never installed | `os/mini/board.sh` → `/usr/sbin/1bit-board`, started by `26onboard-board`. Row `U4 board tool` shows it present and silent on hardware it does not know |
| the console sat on the kernel log for a long time | `pfix=copy` copies every SFS into RAM at the medium's speed before userspace exists, and nothing said so | `patch-init.sh` writes two console lines with the guest's own `/proc/uptime`: what it is waiting for, and how long it took. Row `U8 boot progress` reads them out of the transcript |

And the owner's item: a **`1bit OS - install to a disk (1bit.installer=1)`** GRUB entry that boots the same
system and starts `1bit-console-install`, which lists the disks with model and size, refuses the disk this
system booted from (by device, and by any partition of it carrying `1BIT-DATA`), and requires the whole
device name typed twice before `1bit-install` writes. Rows `U6 install entry` (the entry is in the image's
own `grub.cfg`, read off the ESP it booted) and `U6 install guard` (`--check` on the boot disk exits 2,
and so does the interactive path with the name fed in).

## Why the fragment exists

Measured, 2026-11-01: on our kernel as it is built today, Puppy's initrd stops 2.1 s into the boot with
`*** /puppy_upup64n_24.04.sfs not found`, because the initrd mounts the medium and layers the save file
**before** any module can be loaded — and our kernel has `BLK_DEV_SR`, `ISO9660_FS`, `SQUASHFS`,
`OVERLAY_FS`, `BLK_DEV_LOOP`, `EFIVAR_FS`, `FAT_FS`/`VFAT_FS`, `EXT4_FS`, `USB_STORAGE`, `HID_GENERIC`
and friends as `=m`, the Ubuntu shape. Puppy's own stock kernel from kernel-kit has every one of them
`=y`. The fragment is that list with our current value beside each line.

## What the medium is, in one paragraph

woof-CE produces an ISO of `puppy_<prefix>_<version>.sfs` (the OS, read-only), `zdrv` (our kernel's
modules), `fdrv` (firmware) and a bootloader. Written to a stick it is the live/try medium; copied to a
partition it is the frugal install; either way a *save layer* (a file or a folder, Puppy's pupmode
5/12/13) is what persists, which is #706's answer. The ESP chain is ours — shim → our MOK-signed grub →
our MOK-signed kernel → our modules — so Secure Boot and the firmware boot entry (#709) are the same
work as in the Ubuntu plan, not new work.

## Licence

These scripts are Apache-2.0, like the rest of this repository. What they *package* is not: our kernel
and modules are signed with our MOK, the firmware belongs to its vendors under the licences
`os/LICENSES.md` records, and Puppy's own tree is GPL-2.0-or-later with each recipe's licences carried
into the built image.

## What the 2 Nov board boot changed (cycle 12)

The board ran `puppy-check.sh` over ssh and came back **20 PASS / 5 FAIL** (the log is the evidence:
`/data/puppy-check.log` on the stick). Each FAIL is one item here, and each is now a measurement on the
artifact rather than a claim:

| board row | cause (measured) | what cycle 12 does |
|---|---|---|
| `u1-login` no account has bash as its shell | `rootfs-skeleton/etc/passwd` ships `root:…:/bin/sh`, and `plogin` → `getty -n -l /bin/autologin` ends in that field | `shell-login.sh` (build), `build.sh` asserts `usr/bin/bash` in the image |
| `u3-service` "no lemond-onebit process" | the row looked for the launcher, not the server | the row (pi-release's) greps `[l]emond`; the image was right |
| `u3-cli` no `lemonade` CLI | nothing installed it | `/usr/local/bin/lemonade` → `/opt/1bit-package/bin/lemonade` |
| `u4-release-check` no `1bit-release-check` | the tool was never installed, and its catalogue/bench paths are `/opt/lemonade` (os/mini) rather than `/opt/1bit-package` | `build.sh` installs `os/mini/release-check.sh` unchanged; the script now **finds** the package directory, prefers a **downloaded** model for the chat rows, and never uses an NPU entry for `chat-hrx`. Also installed: `tools/seal_manifest.py` + the release **public** seal key, so `sealed-sig` runs instead of skipping |
| `u6-installer` no `1bit-install` | neither the tool nor `sfdisk` was in the image | `1bit-install.sh` + a `fdisk` package row (26.04 ships `sfdisk` in it) |

Two more measured facts behind item 6 and the headless default:

* **23 HRX + 4 NPU** onebit entries are what the release catalogue carries (`server_models.json`, 27 with
  `recipe: onebit`), and the build writes them into `etc/1bit/onebit-models.txt`. The board's
  "catalogue = 1 model" came from `/v1/models`, which defaults to `show_all=false` (downloaded only) —
  `/api/v1/models` lists the catalogue. The one model it did list was an **NPU** model registered under
  the catalogue's **HRX** id (`Qwen3-0.6B-1bit`), which is why the registration now uses the catalogue's
  `-NPU-1bit` id for a `.q4nx` directory.
* **Headless is Puppy's own machinery**: `/etc/inittab` has `tty1::respawn:plogin`, and `plogin` execs
  `getty -n -l /bin/autologin … tty1`. With `pfix=nox` there is no X and tty1 is a login prompt; nothing
  new had to be written for it, only the entry order and the shell in `/etc/passwd`.
