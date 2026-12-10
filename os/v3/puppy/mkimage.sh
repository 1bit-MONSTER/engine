#!/usr/bin/env bash
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# mkimage.sh <puppy-out-dir> <out-dir> [data-mb]
#
# The appliance as a **disk image**, not an ISO: a GPT with an EFI system partition carrying the shim ->
# grub chain and a `1BIT-DATA` ext4 partition holding the frugal install and everything that persists.
# That is os/mini/mkimage.sh's shape on purpose, so os/mini/prepare-stick.sh (grow 1BIT-DATA, mint the
# API key, add ssh keys, copy models) and the fleet's USB write run on it unchanged. The ISO stays a side
# artifact of build.sh: it is what boots in QEMU without a disk, and it is not what ships.
#
# <puppy-out-dir>  what build.sh wrote: the ISO plus the four SFS (puppy/zdrv/fdrv/bdrv)
# <out-dir>        where 1bit-os-puppy.img lands
# [data-mb]        the 1BIT-DATA partition's size, default 8192; prepare-stick.sh grows it to the stick
#
# psubdir=1bit is what tells Puppy's init to look for the SFS in /1bit and to keep its save file (or save
# folder) there too - measured in the initrd: PSUBDIR is both the search directory and SAVE_DIR.
#
# On the data partition, at the root:
#   1bit/            vmlinuz, initrd.gz and the four SFS - Puppy's frugal install, and the save folder
#                    Puppy creates lives here too, so U2's persistence is this same partition
#   models/ ssh/ lemonade/{cache,config}/ npu/kernels/ cache/hrx-jit/
#                    os/mini's data contract; /etc/init.d/05onboard-data wires it to /data at boot
#
# MODELS=<dir>          optional: *.gguf and */model.q4nx copied onto the data partition, so the stick boots
#                  with a model the engine can serve. Cycle 12 ships an HRX (GPU) GGUF this way: without one
#                  the artifact carries only the NPU set, and U4's chat-hrx row has nothing that runs on the
#                  8060S (measured on the 2 Nov board: /v1/models listed one entry and it was the NPU model).
# MODELS_PLAN=<file>    optional (engine#3868): the plan the console's model picker wrote (/data/1bit/model-plan.txt,
#                  a registry id and its MB per line after one '#' header). Every model it names must be staged and
#                  the plan's MB must fit data-mb, or the build REFUSES by name and by bytes.
#
# RELEASE_KEY=<seed file> RELEASE_KEY_ID=<id>
#                  the release signing key: the set's SHA256SUMS is signed with it (tools/release_sign.py sign
#                  --domain stick-set) and /1bit carries SHA256SUMS.sig beside SHA256SUMS. That signature is what an
#                  INSTALLED system checks against its own pinned key before `1bit-update --target-data` writes this
#                  set (engine#3914). Without it the image still boots and installs; updating an install from it is
#                  refused unless that system is given --allow-unsigned.
#                  The same key also signs the models record this build writes: the digest of models.json is written to
#                  models.json.sha256 and signed with --domain stick-record. That is the one statement on the stick
#                  more than one computer can check (engine#3868 signing decision): it is what lets 1bit models verify
#                  tell a model this image SHIPPED from one a fetch added after the cut. No key: the image is built anyway
#                  and says so, and every model on that stick reads `unverifiable` rather than verified or failed.
#
# OWNER (2026-11-02 17:4x): headless by DEFAULT. pfix=nox is the whole mechanism - Puppy then never runs
# xwin, /etc/inittab's tty1 entry (plogin -> getty -n -l /bin/autologin) gives a login prompt, and Lemonade,
# the engine and sshd come up exactly as before. The X packages stay in the image; the desktop is entry 1.
#
# Boot entries in grub.cfg, in this order: the DEFAULT is the headless console (pfix=nox: no X, a login on
# tty1 from Puppy's own plogin -> getty chain), then the desktop (JWM, as before), then a root shell on the
# serial port (1bit.serial=1) so a machine with no monitor is administrable.
set -euo pipefail
prog=$(basename "$0")
usage() { sed -n "/^# $prog /,/^# Boot entries/p" "$0" | sed 's/^# \{0,1\}//'; }
[ $# -ge 2 ] || { usage >&2; exit 1; }
src=$(cd "$1" && pwd)
mkdir -p "$2"; out=$(cd "$2" && pwd)
data_mb=${3:-8192}
esp_mb=${ESP_MB:-512}

# <puppy-out-dir> is what build.sh wrote, but a build whose ISO wrapper failed still has everything the
# artifact needs in its sandbox3/build, so take either: an ISO to pull vmlinuz and initrd out of, or those
# two files directly. The appliance ships the disk image; the ISO is only a source of those two files.
iso=$(ls "$src"/*.iso 2> /dev/null | head -1 || true)   # ls exits 2 with no match, and pipefail would end the script
if [ -z "$iso" ]; then
    [ -s "$src/vmlinuz" ] && [ -s "$src/initrd.gz" ] || {
        echo "$prog: $src has neither an ISO nor vmlinuz + initrd.gz (run build.sh first)" >&2; exit 1; }
fi
for f in puppy zdrv fdrv bdrv; do
    ls "$src"/${f}_*.sfs > /dev/null 2>&1 || { echo "$prog: no ${f}_*.sfs in $src" >&2; exit 1; }
done
for t in xorriso sfdisk mkfs.ext4 mkfs.vfat mcopy dd python3; do
    command -v "$t" > /dev/null || { echo "$prog: $t is missing" >&2; exit 1; }
done
# the Secure Boot chain: shim signed by a db key, then grub. Same two files os/mini hard-codes, with the
# environment overrides it accepts, because a stick that only boots with Secure Boot off is not release.
shim=${SHIM:-/usr/lib/shim/shimx64.efi.signed}
[ -f "$shim" ] || shim=/boot/efi/EFI/ubuntu/shimx64.efi
grub=${GRUB:-/usr/lib/grub/x86_64-efi-signed/grubx64.efi.signed}
[ -f "$grub" ] || grub=/boot/efi/EFI/ubuntu/grubx64.efi
[ -f "$shim" ] || { echo "$prog: no Microsoft-signed shim (set SHIM=)" >&2; exit 1; }
[ -f "$grub" ] || { echo "$prog: no signed grub (set GRUB=)" >&2; exit 1; }

work=$out/.mkimage; rm -rf "$work"; mkdir -p "$work"
if [ -n "$iso" ]; then
    echo "== kernel and initrd out of $(basename "$iso")"
    xorriso -osirrox on -indev "$iso" -extract /vmlinuz "$work/vmlinuz" -extract /initrd.gz "$work/initrd.gz" \
        > /dev/null 2>&1
    [ -s "$work/vmlinuz" ] || { echo "$prog: cannot extract /vmlinuz from $iso" >&2; exit 1; }
else
    echo "== kernel and initrd taken from the build tree itself"
    cp -L "$src/vmlinuz" "$work/vmlinuz"
    cp -L "$src/initrd.gz" "$work/initrd.gz"
fi
[ -s "$work/initrd.gz" ] || { echo "$prog: the initrd is empty - the build had no cpio" >&2; exit 1; }
# engine#3831: a base released with early microcode carries an uncompressed cpio in front of the gzip initrd. Take it
# off first, so the checks below read the initrd itself and the pinned microcode is put back fresh (never stacked).
python3 -I "$(dirname "$0")/amd-ucode.py" strip "$work/initrd.gz" > "$work/initrd.plain.gz" &&
    mv "$work/initrd.plain.gz" "$work/initrd.gz" || {
    echo "$prog: REFUSED: $work/initrd.gz is neither a gzip initrd nor one behind an early microcode cpio" >&2; exit 1; }
# The initrd's /init must carry the 1bit rescue guard (patch-init.sh): on the 2 Nov board boot PID 1 exited
# cleanly through init's `exec /bin/sh` failure path and the kernel panicked at 26.7 s. This is the artifact
# that ships, so it is checked here as well as in build.sh - an image whose init can exit is not shippable.
"$(dirname "$0")/patch-init.sh" --verify "$work/initrd.gz" > /dev/null || {
    echo "$prog: REFUSED: this initrd's /init can exit (PID 1 exit = kernel panic) - patch-init.sh" >&2
    exit 1; }
kver=$(file -b "$work/vmlinuz" | sed -n 's/.*version \([^ ]*\).*/\1/p')
# The image the stick boots has to be signed: with Secure Boot on, shim -> grub verifies it and refuses an
# unsigned one before init (board, 2 Nov: `error: bad shim lock signature`). mk-huge-kernel.sh refuses the
# same thing at packaging time; this is the artifact that actually ships and it costs one sbverify to say so.
command -v sbverify > /dev/null || { echo "$prog: sbverify is missing (apt install sbsigntool)" >&2; exit 1; }
ksig=$(sbverify --list "$work/vmlinuz" 2> /dev/null | sed -n 's/^ - //p' | head -n 1)
[ -n "$ksig" ] || {
    echo "$prog: REFUSED: the kernel image is unsigned - Secure Boot's GRUB refuses it (sign-vmlinuz.sh)" >&2
    exit 1; }
echo "   kernel $kver, signed by $ksig"
# engine#3831 (owner 2026-12-06: "load it"): AMD's CPU microcode for family 1Ah (Strix Halo is model 70h), at the
# linux-firmware commit and sha256 pin.txt names, as an early cpio in front of the initrd (amd-ucode.py). The kernel
# applies it at boot only when it is newer than what the BIOS loaded; AMD signs the patch and the CPU checks it. The
# boot chain is unchanged: grub's shim lock verifies vmlinuz (above), and the initrd was never signed.
# AMD_UCODE_FILE=<local copy> builds offline; it must still match the pinned sha256.
echo "== early microcode (linux-firmware amd-ucode, pin.txt)"
python3 -I "$(dirname "$0")/amd-ucode.py" fetch --pin "$(dirname "$0")/pin.txt" --out "$work/amd-ucode.bin" \
    ${AMD_UCODE_FILE:+--file "$AMD_UCODE_FILE"} | grep -E "model 0x70|linux-firmware" | sed 's/^/   /' || {
    echo "$prog: REFUSED: the pinned AMD microcode could not be fetched or does not match pin.txt (AMD_UCODE_FILE=)" >&2
    exit 1; }
[ -s "$work/amd-ucode.bin" ] || { echo "$prog: REFUSED: no pinned AMD microcode" >&2; exit 1; }
python3 -I "$(dirname "$0")/amd-ucode.py" prepend --pin "$(dirname "$0")/pin.txt" --ucode "$work/amd-ucode.bin" \
    "$work/initrd.gz" | sed 's/^/   /'
python3 -I "$(dirname "$0")/amd-ucode.py" show "$work/initrd.gz" > /dev/null || {
    echo "$prog: REFUSED: the initrd carries no early microcode after prepending it" >&2; exit 1; }

echo "== ESP ($esp_mb MB): shim + grub + grub.cfg"
rm -f "$work/efi.part"
mkfs.vfat -F 32 -n 1BIT-OS -C "$work/efi.part" $((esp_mb * 1024)) > /dev/null
esp=$work/esp; mkdir -p "$esp/EFI/BOOT"
cp -L "$shim" "$esp/EFI/BOOT/BOOTX64.EFI"
cp -L "$grub" "$esp/EFI/BOOT/grubx64.efi"
mm=${MOK_MANAGER:-/usr/lib/shim/mmx64.efi}
[ -f "$mm" ] && cp -L "$mm" "$esp/EFI/BOOT/mmx64.efi"
# The kernel and initrd are on the data partition, not on the ESP: grub reads ext4, and the frugal
# install has to sit next to its save folder. search --label is why the label matters.
# engine#3088: `nvme.quirks=1e49:1081:dmapool_align_512` covers the YMTC PC41Q-2TB (the DRAM-less M.2 this box ships)
# whose 32-entry PRP list the driver over-reads: on this box that was 2-83 IO_PAGE_FAULTs/h, and 0 after 7 h with the
# quirk (engine#2478). It belongs in the kernel's `nvme_id_table`; until that kernel build carries the entry, the boot
# line is what makes any machine with this SSD quiet, and an image without it faults on its own hardware.
# engine#3287: the stick finds ITS OWN data partition by UUID, never by label. A machine that already runs an installed
# 1bit OS has a second 1BIT-DATA partition (the installed disk); measured on the AI MAX+ 395 (22 Nov), `search --label` and
# pupsfs=1BIT-DATA resolved to the NVMe first, so a v2026.47-fixes stick booted the INSTALLED system's kernel, SFS and save
# layer with only /data on the stick (/etc/rc.d/PUPSTATE: PUPSFS='nvme0n1p2,...'). The UUID is chosen here, given to mkfs.ext4
# below, and pinned in grub's search and on the command line, the same form 1bit-install writes for an installed disk.
datauuid=${ONEBIT_STICK_DATA_UUID:-$(python3 -c 'import uuid; print(uuid.uuid4())')}
# engine#3286: `scsi_mod.scan=sync` - a USB mass-storage device that does not answer (a JetKVM's virtual media, measured
# on the AI MAX+ 395) kept every boot waiting about 40 s. With async SCSI scanning its stuck scan sits in the kernel's
# global async queue, and every module load waits for that queue to drain before modprobe returns (do_init_module ->
# async_synchronize_full): rc.sysinit's `udevadm settle -t 20` ran into its cap because udev's module loads were stuck,
# then `modprobe ec_su_axb35` (ADDLIST) waited another 20 s. Measured with trace points on the board: settle 5.0 -> 25.3 s,
# the EC modprobe 25.3 -> 45.4 s, both ending on the device's resets. With the scan synchronous, usb-storage scans each
# device in its own worker, nothing waits on it, and the same boot is 8.8 s (installed) / 23.5 s (live stick, which also
# copies the SFS set to RAM), down from 45.6 / 51.6 s; the stick and the NVMe are found exactly as before.
# engine#3287 (the c35 installer's reboot froze the AI MAX+ 395 and left no log): `printk.always_kmsg_dump=1` makes every
# reboot and power-off leave its kernel log tail in the board's EFI pstore, written by kernel_restart() AFTER
# "reboot: Restarting system", so the record survives a power-cycle. efi_pstore is a MODULE on the 7.4.0-rc4-1bit kernel
# (CONFIG_EFI_VARS_PSTORE=m) with no autoload this image runs, so /etc/init.d/03onboard-efivars loads it (4 Dec: the
# 19:44Z hang left no record because it was not loaded); without the parameter it records only oopses and panics, and
# the frozen boot left nothing. With it, the next
# boot's 1bit-logs files the record as pstore/ in the boot directory (and clears it, so NVRAM never fills): a record
# that ends in "Restarting system" means the kernel finished and the hang is in the firmware; no record means the
# shutdown never reached the kernel's reset.
setcmd="pmedia=usbhd pupsfs=UUID=$datauuid 1bit.data=UUID=$datauuid psubdir=1bit ttm.pages_limit=31457280 ttm.page_pool_size=31457280 amdgpu.cwsr_enable=0 log_buf_len=32M nvme.quirks=1e49:1081:dmapool_align_512 scsi_mod.scan=sync printk.always_kmsg_dump=1"
# engine#3374: the headless entry's parameters are ALSO carried on the set, in /1bit/cmdline, because an update builds
# the other slot's GRUB line from the NEW release's own line instead of copying the running slot's - a release that
# adds, drops or changes a kernel parameter then delivers it by update, without a reinstall. ONE variable builds the
# entry and the file, so the two cannot disagree; 1bit-update merges this machine's keys into it (the data partition's
# UUID pin, the slot) and writes pfix=nocopy for an installed disk, exactly as 1bit-install rewrites the image's line.
headless="$setcmd pfix=copy,nox console=ttyS0,115200 console=tty0"
cat > "$esp/EFI/BOOT/grub.cfg" <<GRUBCFG
set timeout=8
set default=0
# headless: the menu and its input on the serial port as well as the screen, so a machine in a rack can
# pick an entry and watch the boot without a monitor (and the automated VM run can select the shell entry)
serial --unit=0 --speed=115200
terminal_input serial console
terminal_output serial console
search --no-floppy --fs-uuid $datauuid --set=root
# The boot media is PINNED on the kernel command line: pupsfs=1BIT-DATA sets Puppy's PDRV, and with PDRV set
# the init does not scan any drive at all (measured in the initrd: LOOK_PUP stays empty). Before this, the
# 2 Nov board boot scanned the JetKVM's USB mass storage and the internal NVMe's ESP and could not settle on
# one, then dropped to its \`exec /bin/sh\` failure path, whose shell read EOF, exited 0 and panicked PID 1 at
# 26.7 s (panic-repro.sh reproduces the shape). PDRV also gets a 15 s blkid retry, which covers USB enumeration.
#
# The three TTM/amdgpu parameters are the working Ubuntu install's, measured on this box (2026-11-02):
#   ttm.pages_limit=31457280 ttm.page_pool_size=31457280   the GTT ceiling in 4 KiB pages = 120 GiB. An APU
#       serves models out of GTT, so the default ceiling is the difference between a model fitting and
#       Lemonade refusing to load it. The cycle-13 board image booted WITHOUT them while the Ubuntu install
#       it was validated against booted with them.
#   amdgpu.cwsr_enable=0   the reference install's value; the no-SVM trio puts HRX's CWSR save area in GTT
#       (engine#315), and the box that serves HRX today has CWSR off.
# They are on every entry, so a person who picks the desktop or the shell gets the same machine.
# The console order IS the fix for the owner's "it hangs hard here" (cycle-14 board boot, 2026-11-02 ~21:00): the
# boot line said "console=tty0 console=ttyS0,115200", so /dev/console was ttyS0 (the LAST console= wins) and
# every userspace line - Puppy's "Copying ... to ram", rc.sysinit's progress, the init patch's own two lines -
# went to the serial port while the screen showed nothing but the kernel log for ~90 s. tty0 last makes the
# screen /dev/console, and the serial port still gets the same bytes because printk and /dev/console both fan
# out to every registered console. The VM rows are unaffected: they drive the guest through
# /etc/init.d/21serial-console, which opens /dev/ttyS0 explicitly.
menuentry "1bit OS (headless console, ${kver})" {
    linux /1bit/vmlinuz $headless
    initrd /1bit/initrd.gz
}
menuentry "1bit OS (desktop, JWM)" {
    linux /1bit/vmlinuz $setcmd pfix=copy console=ttyS0,115200 console=tty0
    initrd /1bit/initrd.gz
}
menuentry "1bit OS - install to a disk (1bit.installer=1)" {
    linux /1bit/vmlinuz $setcmd pfix=copy,nox console=ttyS0,115200 console=tty0 1bit.installer=1
    initrd /1bit/initrd.gz
}
menuentry "1bit OS - update the installed 1bit OS on this machine (keeps your data) (1bit.updater=1)" {
    linux /1bit/vmlinuz $setcmd pfix=copy,nox console=ttyS0,115200 console=tty0 1bit.updater=1
    initrd /1bit/initrd.gz
}
menuentry "1bit OS - serial root shell (1bit.serial=1)" {
    linux /1bit/vmlinuz $headless 1bit.serial=1
    initrd /1bit/initrd.gz
}
GRUBCFG
# The artifact is what ships, so the menu is checked here and not in the VM only: the headless entry stays the
# default (an appliance boots to its console), the TTM/amdgpu parameters every entry needs for HRX are on the
# line, and the owner's installer entry is in the menu it was asked for.
grep -q 'ttm.pages_limit=31457280 ttm.page_pool_size=31457280 amdgpu.cwsr_enable=0' "$esp/EFI/BOOT/grub.cfg" || {
    echo "$prog: REFUSED: grub.cfg has no ttm/amdgpu parameters (HRX gets no GTT headroom)" >&2; exit 1; }
# The boot's evidence must survive a boot: c23's kernel ring wrapped and 1bit-logs could only mark the loss, so the
# ring is sized to hold a whole demo/board session (cycle 25, owner: "log verbose it all for proof"). 32 MB is ~10x
# what an hour of this boot writes; a missing parameter is refused here rather than discovered on the stick.
grep -q 'log_buf_len=32M' "$esp/EFI/BOOT/grub.cfg" || {
    echo "$prog: REFUSED: no log_buf_len=32M in grub.cfg (the kernel ring would wrap and lose the evidence)" >&2; exit 1; }
# engine#3088: the quirk is the only thing standing between this image and #2478's fault stream on the SSD it ships with.
# Same shape as the two guards above: the artifact is refused, not the stick found faulty later.
grep -q 'scsi_mod.scan=sync' "$esp/EFI/BOOT/grub.cfg" || {
    echo "$prog: REFUSED: no scsi_mod.scan=sync in grub.cfg (a stalled USB storage device then holds the boot ~40 s, engine#3286)" >&2; exit 1; }
grep -q 'printk.always_kmsg_dump=1' "$esp/EFI/BOOT/grub.cfg" || {
    echo "$prog: REFUSED: no printk.always_kmsg_dump=1 in grub.cfg (a reboot that hangs would leave no pstore record, engine#3287)" >&2; exit 1; }
grep -q 'nvme.quirks=1e49:1081:dmapool_align_512' "$esp/EFI/BOOT/grub.cfg" || {
    echo "$prog: REFUSED: no nvme.quirks=1e49:1081:dmapool_align_512 in grub.cfg (the shipped YMTC PC41Q faults without it, engine#3088)" >&2; exit 1; }
grep -q 'menuentry "1bit OS - install to a disk (1bit.installer=1)"' "$esp/EFI/BOOT/grub.cfg" || {
    echo "$prog: REFUSED: grub.cfg has no install-to-a-disk entry" >&2; exit 1; }
# engine#3909 (owner, v2026.50 hardware run): the stick updates an existing install in place from its menu
grep -q 'menuentry "1bit OS - update the installed 1bit OS on this machine (keeps your data) (1bit.updater=1)"' "$esp/EFI/BOOT/grub.cfg" &&
    grep -q '^ *linux .* 1bit.updater=1$' "$esp/EFI/BOOT/grub.cfg" || {
    echo "$prog: REFUSED: grub.cfg has no 'update the installed 1bit OS' entry (1bit.updater=1, engine#3909)" >&2; exit 1; }
grep -q 'set default=0' "$esp/EFI/BOOT/grub.cfg" || {
    echo "$prog: REFUSED: the headless entry is no longer the default" >&2; exit 1; }
# The screen has to be /dev/console: the last console= on the line wins, and every entry must put tty0 last or
# the box looks hung on a monitor for the whole SFS copy (cycle 14's owner report). Both spellings are counted
# so an entry that lost the parameter cannot pass on the others' company.
n=$(grep -c 'console=ttyS0,115200 console=tty0' "$esp/EFI/BOOT/grub.cfg")
m=$(grep -c '^ *linux ' "$esp/EFI/BOOT/grub.cfg")
[ "$n" = "$m" ] || {
    echo "$prog: REFUSED: $n of $m grub entries put tty0 last (the screen would stay blank while the SFS copy runs)" >&2
    exit 1; }
echo "   menu: headless (default), desktop, install to a disk, update the installed system, serial shell; ttm/amdgpu parameters on all," \
     "console=ttyS0,115200 console=tty0 on all $m (the screen is /dev/console)"
MTOOLS_SKIP_CHECK=1 mcopy -s -i "$work/efi.part" "$esp"/* ::/ || {
    echo "$prog: copying the ESP tree into the FAT failed" >&2; exit 1; }

echo "== 1BIT-DATA (${data_mb} MB): frugal install + the data contract"
d=$work/data; mkdir -p "$d/1bit" "$d/models" "$d/ssh" "$d/lemonade/cache" "$d/lemonade/config" \
    "$d/npu/kernels" "$d/cache/hrx-jit"
cp -L "$work/vmlinuz" "$work/initrd.gz" "$d/1bit/"
for f in puppy zdrv fdrv bdrv; do cp -L "$src"/${f}_*.sfs "$d/1bit/"; done
# engine#3374: the release's own headless boot line, beside the set an update copies (the same line as the image's
# grub.cfg entry, from $headless above). /1bit/cmdline is what 1bit-update reads to build the other slot's entry; a
# release directory made from this /1bit carries it too. It IS in SHA256SUMS (engine#3914 review): the updater writes
# these parameters into the installed machine's default entry, so a rewritten line is a rewritten boot - the set's
# signature has to cover it, or the signature proves the kernel and not how it starts.
printf '%s\n' "$headless" > "$d/1bit/cmdline" || {
    echo "$prog: REFUSED: could not write $d/1bit/cmdline (an update then keeps the installed boot parameters)" >&2; exit 1; }
# The set's own hashes, ON the set (engine#1385 review): `1bit-update <image.img>` installs from the /1bit of the
# image's data partition and verifies exactly these files, so an image that carries no SHA256SUMS could only ever be
# updated with --no-verify - every weekly image would have needed it. Written here, out of the bytes just copied, so
# it cannot disagree with them.
( cd "$d/1bit" && sha256sum vmlinuz initrd.gz ./*.sfs cmdline > SHA256SUMS ) || {
    echo "$prog: REFUSED: could not write $d/1bit/SHA256SUMS" >&2; exit 1; }
# engine#3914: the set's SIGNATURE, beside the set, made with the release key. An installed system's
# `1bit-update --target-data` checks it against the key baked into THAT system (etc/1bit/release-pub of the running
# slot), not against anything the stick carries - a key travelling with the set would prove nothing, since whoever
# rewrites the set rewrites the key too. The domain keeps a release signature (SHA256SUMS.sig of the image) from ever
# being read as a set signature: both sign a file called SHA256SUMS.
if [ -n "${RELEASE_KEY:-}" ]; then
    [ -n "${RELEASE_KEY_ID:-}" ] || {
        echo "$prog: REFUSED: RELEASE_KEY is set but RELEASE_KEY_ID is not: the .sig names the key it was made with" >&2; exit 1; }
    [ -f "$RELEASE_KEY" ] || { echo "$prog: REFUSED: RELEASE_KEY=$RELEASE_KEY is not a file" >&2; exit 1; }
    python3 -I "$(dirname "$0")/../../../tools/release_sign.py" sign "$d/1bit/SHA256SUMS" \
        --key "$RELEASE_KEY" --key-id "$RELEASE_KEY_ID" --domain stick-set --out "$d/1bit/SHA256SUMS.sig" > /dev/null || {
        echo "$prog: REFUSED: signing $d/1bit/SHA256SUMS failed: the set would not be installable into an install" >&2; exit 1; }
    echo "== set signature: $d/1bit/SHA256SUMS.sig (key $RELEASE_KEY_ID, domain stick-set)"
else
    echo "$prog: NOTE: no RELEASE_KEY: $d/1bit carries no SHA256SUMS.sig, so this image cannot update an installed 1bit OS (1bit-update --target-data refuses its set unless --allow-unsigned)"
fi
if [ -n "${MODELS:-}" ]; then
    [ -d "$MODELS" ] || { echo "$prog: MODELS=$MODELS is not a directory" >&2; exit 1; }
    n=0
    for f in "$MODELS"/*.gguf; do
        [ -f "$f" ] || continue
        cp -f "$f" "$d/models/" || { echo "$prog: copying $f onto the data partition failed" >&2; exit 1; }
        n=$((n + 1))
    done
    for m in "$MODELS"/*/model.q4nx; do
        [ -f "$m" ] || continue
        dir=$(dirname "$m")
        cp -a "$dir" "$d/models/" || { echo "$prog: copying $dir onto the data partition failed" >&2; exit 1; }
        n=$((n + 1))
    done
    [ "$n" -gt 0 ] || echo "$prog: WARNING: MODELS=$MODELS carried no *.gguf and no */model.q4nx"
    echo "== models: $n entr(y/ies) onto $d/models ($(du -sh "$d/models" | cut -f1))"
    # engine#3868 step 3, mkimage's half: the per-stick record says what this image SHIPS, not only what a fetch put
    # here - without it every model on the image reads as one the record does not name, which is exactly how a stick
    # installed before the record existed reads. Written from the bytes just copied (no digests: the release manifest
    # already states them, and this entry says what is ON the stick), before mkfs.ext4, so it travels in the image.
    record_out=$(ONEBIT_MODELS_DIR="$d/models" python3 -I "$(dirname "$0")/embed/usr/local/bin/1bit-model-get" \
        --record-staged 2>&1) || {
        echo "$prog: REFUSED: no models record for the image: $record_out" >&2; exit 1; }
    echo "== record: $record_out"
    # engine#3868 signing (owner decision 2026-12-10): the record above says `shipped`, which no fetch can write, so it
    # has to travel under the release key - otherwise a stick built here and one whose record a fetch rewrote are the
    # same file to the verifier. Signing the DIGEST (models.json.sha256) and signing that line, not the JSON, keeps the
    # shape the catalogue uses one level up: the file states bytes, the signature covers the statement.
    if [ -n "${RELEASE_KEY:-}" ]; then
        [ -n "${RELEASE_KEY_ID:-}" ] || {
            echo "$prog: REFUSED: RELEASE_KEY is set but RELEASE_KEY_ID is not: the record's .sig names the key it was made with" >&2; exit 1; }
        [ -f "$d/models/models.json" ] || { echo "$prog: REFUSED: no $d/models/models.json to sign" >&2; exit 1; }
        ( cd "$d/models" && sha256sum models.json > models.json.sha256 ) || {
            echo "$prog: REFUSED: could not write $d/models/models.json.sha256" >&2; exit 1; }
        python3 -I "$(dirname "$0")/../../../tools/release_sign.py" sign "$d/models/models.json.sha256" \
            --key "$RELEASE_KEY" --key-id "$RELEASE_KEY_ID" --domain stick-record \
            --out "$d/models/models.json.sha256.sig" > /dev/null || {
            echo "$prog: REFUSED: signing $d/models/models.json.sha256 failed: every model on the image would read unverifiable" >&2; exit 1; }
        echo "== record signature: $d/models/models.json.sha256.sig (key $RELEASE_KEY_ID, domain stick-record)"
    else
        echo "$prog: NOTE: no RELEASE_KEY: $d/models/models.json is unsigned, so '1bit models verify' reports every model on this image as unverifiable (a dev stick; release builds sign it)"
    fi
    # engine#3868: the plan the console's picker wrote is checked against what was staged and against the partition
    # (models_plan_check.sh holds the one implementation, so the build and its test cannot drift).
    if [ -n "${MODELS_PLAN:-}" ]; then
        plan_out=$(. "$(dirname "$0")/models-plan-check.sh"; models_plan_check "$MODELS_PLAN" "$d/models" "$data_mb" 2>&1) || {
            echo "$prog: REFUSED: $plan_out" >&2; exit 1; }
        echo "== plan: $plan_out"
    fi
fi
cat > "$d/models/README" <<'TXT'
Put GGUF files here, and NPU model directories (a directory with model.q4nx) beside them.
/etc/init.d/05onboard-data registers every one of them with Lemonade under /data/models, so
/api/v1/models lists them; a .q4nx directory is registered with the NPU backend. Models Lemonade
downloads itself go to lemonade/cache.
TXT
need_mb=$(du -sm "$d" | cut -f1)
[ "$need_mb" -lt "$data_mb" ] || {
    echo "$prog: REFUSED: the data partition would need ${need_mb} MB of ${data_mb} MB (raise data-mb)" >&2; exit 1; }
rm -f "$work/data.part"
mkfs.ext4 -q -F -L 1BIT-DATA -U "$datauuid" -d "$d" "$work/data.part" $((data_mb))M

img=$out/1bit-os-puppy.img
rm -f "$img"
truncate -s $(( (esp_mb + data_mb + 2) * 1048576 )) "$img"
printf 'label: gpt\nstart=2048, size=%s, type=U, name="EFI"\ntype=L, name="1BIT-DATA"\n' $((esp_mb * 2048)) \
    | sfdisk -q "$img"
dd if="$work/efi.part" of="$img" bs=1M seek=1 conv=notrunc status=none
dd if="$work/data.part" of="$img" bs=1M seek=$((esp_mb + 1)) conv=notrunc status=none
rm -rf "$work"

echo "== $img"
sfdisk -d "$img" 2> /dev/null | sed 's/^/   /'
# mkimage needs root for mkfs/sfdisk on most boxes; the image it leaves behind is read by qemu, dd and
# prepare-stick as the caller, so hand it over when we were called through sudo (measured: qemu as the
# invoking user got "Could not open ... Permission denied" on a root-owned 644 image).
if [ "$(id -u)" = "0" ] && [ -n "${SUDO_UID:-}" ]; then
    chown "$SUDO_UID:${SUDO_GID:-$SUDO_UID}" "$img" 2> /dev/null || true
fi
ls -l "$img"
echo "   kernel: ${kver:-unknown}, ESP ${esp_mb} MB, data ${data_mb} MB"
echo "   write it: sudo dd if=$img of=/dev/sdX bs=4M conv=fsync   (then os/mini/prepare-stick.sh grows"
echo "             1BIT-DATA to fill the stick, writes ssh keys, and keys Lemonade only if asked (--mint))"
