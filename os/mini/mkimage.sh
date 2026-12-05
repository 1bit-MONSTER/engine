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
# mkimage.sh <out> [engine build dir]
#
# 1bit OS, the few-minutes version (os/README.md): a bootable image assembled from what this
# machine already has, no distro and no package builds. It boots from USB into RAM and never
# touches the internal disk.
#
#   <out>/1bit-os.efi   one EFI file: the kernel, its command line and the initramfs
#   <out>/1bit-os.img   a USB image: an EFI partition with 1bit-os.efi as the default boot
#                       entry, and an ext4 data partition (label 1BIT-DATA) for models
#
# 1bit OS is a Lemonade appliance: it boots Lemonade's server (lemond), with Lemonade's defaults,
# and the engine is one of Lemonade's backends (the onebit recipe). The initramfs holds BusyBox,
# the kernel modules for the GPU (amdgpu, which also provides /dev/kfd) and the NPU (amdxdna),
# Ethernet, Wi-Fi and USB storage, the firmware those load, the NPU runtime compiled into 1bit,
# Mesa's Radeon Vulkan driver (for Lemonade's Vulkan backends), Lemonade (lemond, the lemonade CLI
# and the web app, built from the engine's pin third_party/lemonade), and the engine: 1bit and its HRX
# llama-server, with TheRock's HSA runtime that HRX loads (ONEBIT_HRX_LIBHSA from the build's
# CMake cache, kept at its path, which 1bit has compiled in), each with exactly the shared
# libraries it links. HRX compiles its Loom kernels on first use and caches them
# (GGML_HRX_JIT_CACHE_DIR); init keeps that cache on the stick's data partition, so only the first
# boot pays the compile.
#
# Lemonade's own backends (llama.cpp, whisper.cpp, stable-diffusion.cpp, Kokoro, ...) are
# downloaded by Lemonade on first use. For a stick that works with no network, this script
# installs them ahead of time with Lemonade's own installer (lemond's /api/v1/install, run on this
# machine) into Lemonade's cache directory on the data partition, at the paths and versions
# Lemonade expects: LEMONADE_BACKENDS lists them as recipe:backend (empty: none). Their system
# libraries go into the initramfs. ROCm backends are left to Lemonade's download on the stick:
# their runtime is per GPU architecture and keeps absolute paths (os/README.md).
#
# Licences (os/LICENSES.md): a backend ships only when os/licenses/<recipe>/SOURCE says
# "Ship: yes"; that directory goes onto the stick as /data/lemonade/licenses/<recipe>. The
# initramfs carries /usr/share/licenses/1bit-os (LICENSES.md, the engine's LICENSE and NOTICE, the
# closed binaries' LICENSE-BINARY and NOTICE-BINARY,
# Lemonade's LICENSE, packages.txt) and the Ubuntu copyright file of every package it takes files
# from, in /usr/share/doc/<package>/copyright, with /usr/share/common-licenses.
#
#   LEMONADE=<dir>        a build-lemonade.sh prefix with bin/lemond (default <engine build>/lemonade,
#                         built with the web app when missing)
#   LEMONADE_CONFIG=<f>   Lemonade's config.json for the stick (default: models from /data/models,
#                         downloads on /data; everything else Lemonade's defaults)
#   LEMONADE_ENV=<f>      Lemonade's environment file for the stick (LEMONADE_API_KEY, ...)
#
# Test images only (vmtest.sh on a machine without TheRock): LLAMA_SERVER=<a CPU llama-server>
# stands in for the HRX build.
#
# Needs no root: the EFI stub and mtools come from their Debian packages, unpacked locally.
set -euo pipefail
# modprobe and mkfs live in /usr/sbin, which cron and the weekly wrapper leave off PATH
export PATH="$PATH:/usr/sbin:/sbin"
out=${1:?usage: mkimage.sh <out> [engine build dir]}
build=${2:-$HOME/.cache/1bit-os/src/build}
build=$(cd "$build" && pwd)   # absolute: binaries keep their build paths inside the image
kver=${KVER:-$(uname -r)}
# the kernel image: /boot/vmlinuz-<kver>, or VMLINUZ= (e.g. unpacked from its .deb where /boot is root-only);
# the engine builds no kernel: the Strix Halo kernel packages come from our separate kernel build
vmlinuz=${VMLINUZ:-/boot/vmlinuz-$kver}
# Every module staged below is the one modprobe resolves for $kver, so the image only boots if $kver is the
# kernel inside $vmlinuz. Defaulting kver to $(uname -r) is right on a box that boots what it builds, but the
# release box can be running another kernel build: on 2026-10-30 it ran ...-perfopt+ while the image ships
# ...-perfopt, and had that build's EC/NPU modules carried the enrolled MOK the build would have staged
# modules for one kernel into an image holding another - a stick that boots and then cannot load amdgpu,
# usbhid or the EC, with nothing in the build noticing. Ask the kernel image for its release and refuse on a
# mismatch. The release string sits uncompressed in the setup header, which is what `file` reads; if that ever
# stops parsing, the check is skipped (empty) rather than guessing.
if [ -f "$vmlinuz" ]; then
    vkver=$(file -b "$vmlinuz" 2>/dev/null | sed -n 's/.*version \([^ ]*\) .*/\1/p' | head -n 1 || true)
    if [ -n "$vkver" ] && [ "$vkver" != "$kver" ]; then
        echo "   the kernel image $vmlinuz is $vkver, but the modules were selected for $kver (KVER, or uname -r)"
        echo "   set KVER=$vkver and stage the matching EC_MODULE/AMDXDNA_KO, or ship /boot/vmlinuz-$kver"
        exit 1
    fi
    if [ -n "$vkver" ]; then echo "== the image kernel ($vkver, from $vmlinuz)"; fi
fi
here=$(cd "$(dirname "$0")" && pwd)
# #704: the release name this image carries, in one place. No page or banner hard-codes a version (the
# c18 dry run read "v2026.43" on a stick shipping Lemonade 2026.46.0): IMAGE_TAG is what the candidate
# build passes (WEEKLY_TAG), and a hand-built image falls back to the engine tree's own describe.
repo=$(cd "$here/../.." && pwd)
tagv=${IMAGE_TAG:-$(git -C "$repo" describe --always --dirty 2>/dev/null || echo dev)}
tools=$HOME/.cache/1bit-os/tools/x
# Dropbear, mtools and the EFI stub come from their Debian packages, unpacked here on first use. A
# cleaned ~/.cache used to stop the weekly release at "SSH (Dropbear)" (2026-10-01 rehearsal).
tool_debs="dropbear-bin libtomcrypt1 libtommath1 mtools systemd-boot-efi qrencode libqrencode4"
if [ ! -x "$tools/usr/sbin/dropbear" ] || [ ! -x "$tools/usr/bin/mtools" ] ||
   [ ! -e "$tools/usr/lib/systemd/boot/efi/linuxx64.efi.stub" ] ||
   [ ! -x "$tools/usr/bin/qrencode" ]; then
    echo "== unpacking $tool_debs into $tools"
    mkdir -p "$tools"
    (cd "$(dirname "$tools")" && apt-get download $tool_debs)
    for d in "$(dirname "$tools")"/*.deb; do dpkg -x "$d" "$tools"; done
fi
mkdir -p "$out"; out=$(cd "$out" && pwd)
root=$out/root
rm -rf "$root"; mkdir -p "$root"/{bin,sbin,etc,proc,sys,dev,tmp,run,data,lib/firmware,root,usr/share/vulkan/icd.d}

# --- a file and every shared library it links, at the same paths -------------------------
copy_libs() {   # the shared libraries these files link, at their paths (not the files themselves)
    local f
    for f in "$@"; do
        ldd "$f" 2>/dev/null | grep -o '/[^ ]*' | while read -r lib; do
            [ -e "$root$lib" ] || { mkdir -p "$root$(dirname "$lib")"; cp -L "$lib" "$root$lib"; }
        done
    done
}
copy_elf() {
    local f
    for f in "$@"; do
        [ -e "$f" ] || { echo "missing: $f"; exit 1; }
        mkdir -p "$root$(dirname "$f")"; cp -L "$f" "$root$f"
        copy_libs "$f"
    done
}

echo "== BusyBox"
cp /usr/bin/busybox "$root/bin/busybox"
for a in $("$root/bin/busybox" --list); do [ -e "$root/bin/$a" ] || ln -s busybox "$root/bin/$a"; done

echo "== kernel modules ($kver)"
# plus virtio, so 1bit OS also runs (and is tested) in a VM; together a few hundred KB
# USB4 v2 / Thunderbolt on Strix Halo: the USB4 host router (1022:158d) is driven by thunderbolt.ko and
# its Type-C side by typec + ucsi_acpi (alt modes, display); without them the USB4 ports and any dock
# behind them do nothing, and with them a stick on a USB4 port tunnels like any other.
# nvme and ahci are for the install target, not for the live stick: 1bit-install writes an internal
# disk, and without these modules the live system cannot even see one (os/mini/install.sh). nls_cp437 and
# nls_ascii are for mounting its ESP: the image mounts no vfat until the installer does, and this kernel's
# CONFIG_NLS_DEFAULT is ascii ("codepage cp437 not found" / "IO charset ascii not found" in the VM).
# usbhid + hid_generic + evdev: the console keyboard. The first hardware boots (candidates 5 and 8, 26 Oct)
# had a running menu and shell but no USB keyboard driver in the initramfs (/dev/input held only "mice"),
# so the owner could not type at all: the KVM and every USB keyboard are HID devices.
# USB4 v2 / Thunderbolt docks and what they expose (owner, 26 Oct): the Type-C stack (typec, typec_ucsi,
# ucsi_acpi, typec_displayport, roles) for the port itself, thunderbolt_net, and the USB NIC drivers a dock
# carries (r8152, ax88179_178a, cdc_ether, cdc_ncm, usbnet). Wi-Fi: mt7925e pulls mt76/mac80211/cfg80211.
# #709: efivars, where the image kernel's module tree has it. `mount -t efivarfs` is how 1bit-install writes
# a firmware boot entry, and CONFIG_EFIVAR_FS is a module in this kernel - if the module is not staged, the
# installer can only say so. Staged conditionally and said out loud, so an image that cannot write boot
# entries is never a surprise at install time.
if [ -n "$(modprobe -S "$kver" --show-depends efivarfs 2>/dev/null)" ]; then
    echo "== efivarfs.ko for $kver: staged (the installer can write a boot entry)"
else
    echo "== efivarfs.ko for $kver: NOT in this kernel's module tree - this image cannot write firmware boot entries (os #709)"
fi
# Every module the board binds on the build machine (os/mini/hwprobe.py, 26 Oct 2026): CPU temperature
# (k10temp, what the fan logic and the checks read), SMBus and the DIMM sensors, the power controller,
# the PS/2 path and raw serio, Bluetooth (its MT7925 firmware is already shipped), the SD reader, RAPL
# power readings. BusyBox init has no udev: init.sh loads them.
# #708: no sound modules. The appliance has no audio, and on the c18 live boot snd_usbmidi_lib was refused
# (its signing key is not the kernel's) and then eleven "Unknown symbol snd_ctl_new1 (err -2)" lines
# scrolled over the screen for every user. Dropping them is the whole fix: nothing else loads them.
mods="nvme ahci amd_pmf amdgpu amdxdna r8169 realtek mt7925e xhci_pci usb_storage uas sd_mod vfat ext4 nls_iso8859_1 nls_cp437 nls_ascii virtio_net virtio_blk thunderbolt thunderbolt_net typec ucsi_acpi typec_displayport usbhid hid_generic evdev k10temp i2c_piix4 amd_pmc psmouse serio_raw btusb sdhci_pci intel_rapl_msr spd5118 typec_ucsi roles r8152 ax88179_178a cdc_ether cdc_ncm usbnet"
# a module this tree does not have would otherwise abort the build with no message at all (set -o pipefail +
# a `modprobe` that exits non-zero at the head of the pipeline): ask first, and name what is missing.
missing_mods=
for m in $mods efivarfs; do
    modprobe -S "$kver" --show-depends "$m" > /dev/null 2>&1 || missing_mods="$missing_mods $m"
done
# efivarfs is the one module the installer needs and can do without (see above): everything else is what the
# appliance boots with, so its absence is a build failure.
missing_mods=$(printf '%s' "$missing_mods" | tr ' ' '\n' | grep -v -x efivarfs | tr '\n' ' ' || true)
[ -z "${missing_mods// /}" ] || { echo "this kernel tree has no module(s): $missing_mods"; exit 1; }
for m in $mods; do
    modprobe -S "$kver" --show-depends "$m" 2>/dev/null | awk '$1 == "insmod" {print $2}'
done | sort -u | while read -r ko; do mkdir -p "$root$(dirname "$ko")"; cp "$ko" "$root$ko"; done
# efivarfs only when it exists: staged on its own (with the failure tolerated, or `set -o pipefail` would
# abort the build on the `modprobe` that answers "not found" for it) so the loop above can stay strict.
if [ -n "$(modprobe -S "$kver" --show-depends efivarfs 2>/dev/null)" ]; then
    modprobe -S "$kver" --show-depends efivarfs 2>/dev/null | awk '$1 == "insmod" {print $2}' | sort -u |
        while read -r ko; do mkdir -p "$root$(dirname "$ko")"; cp "$ko" "$root$ko"; done
fi
cp /lib/modules/"$kver"/modules.{order,builtin,builtin.modinfo} "$root/lib/modules/$kver/" 2>/dev/null || true

echo "== board driver (ec_su_axb35, GPL-2.0, source shipped in os/licenses/ec_su_axb35)"
# The fans and the EC power mode are driven by the board's embedded controller and the kernel has no
# driver for it, so it is built here, out of tree, against the image kernel - from the source this
# repository ships next to it (GPL-2.0: the binary in the image always travels with its source).
lic=$(cd "$here/.." && pwd)/licenses          # self-contained: $licenses is defined further down
ecsrc=$lic/ec_su_axb35/src
if [ "${EC_MODULE:-build}" = skip ]; then
    echo "   skipped (EC_MODULE=skip): this image will leave the fans on the firmware curve"
elif [ "${EC_MODULE:-build}" != build ]; then
    # EC_MODULE=<file>: stage a module that was already built (and signed) for this exact kernel instead of
    # building one here - the builder may have no kernel object tree (the out-of-tree build needs
    # /lib/modules/$kver/build) while the module it runs right now is the one the image should carry.
    # The vermagic has to match the image kernel exactly, or the module would not load on the stick.
    [ -f "$EC_MODULE" ] || { echo "   EC_MODULE=$EC_MODULE is not a file"; exit 1; }
    ecmagic=$(modinfo -F vermagic "$EC_MODULE" 2>/dev/null | awk '{print $1}')
    [ "$ecmagic" = "$kver" ] || { echo "   EC_MODULE vermagic '$ecmagic' is not the image kernel '$kver'"; exit 1; }
    mkdir -p "$root/lib/modules/$kver/updates"
    cp "$EC_MODULE" "$root/lib/modules/$kver/updates/ec_su_axb35.ko"
    chmod 0644 "$root/lib/modules/$kver/updates/ec_su_axb35.ko"
    ecsigner=$(modinfo -F signer "$EC_MODULE" 2>/dev/null)
    echo "   ec_su_axb35.ko for $kver staged from $EC_MODULE: $(stat -c %s "$EC_MODULE") bytes, signer: ${ecsigner:-none (unsigned)}"
elif [ ! -d "$ecsrc" ]; then
    echo "   os/licenses/ec_su_axb35/src is missing: the fans would stay on the firmware curve"; exit 1
else
    mkdir -p "$out/logs"
    ecbuild=$(mktemp -d)
    cp -a "$ecsrc"/. "$ecbuild"/
    # the image kernel is clang-built (CONFIG_CC_IS_CLANG): an out-of-tree module has to use the same
    # toolchain, or the compiler rejects the kernel's own flags (e.g. -mretpoline-external-thunk)
    kmake=""
    if grep -q "^CONFIG_CC_IS_CLANG=y" /boot/config-"$kver" 2>/dev/null; then
        # LLVM=1 wants the whole LLVM toolchain (ld.lld, llvm-ar, llvm-nm, ...), so the matching
        # /usr/lib/llvm-<major>/bin goes on PATH - a bare `clang` is not enough
        # grep -m1 stops on its own; a `| head -n 1` here would kill the writer under pipefail
        kv=$(grep -m1 '^CONFIG_CLANG_VERSION=' /boot/config-"$kver" 2>/dev/null | cut -d= -f2)
        major=$(( ${kv:-99} / 10000 ))
        for d in "/usr/lib/llvm-$major/bin" "$HOME/.cache/xdna-km/llvm$major/bin" /usr/lib/llvm-18/bin; do
            [ -x "$d/ld.lld" ] && [ -x "$d/clang" ] && { PATH="$d:$PATH"; export PATH; kmake="LLVM=1"; break; }
        done
        [ -n "$kmake" ] || echo "   no LLVM toolchain (ld.lld) on this builder: the kernel is clang-built, the module will not build"
    fi
    if make -s -C "$ecbuild" KERNEL_BUILD=/lib/modules/"$kver"/build $kmake modules > "$out/logs/ec_su_axb35-build.log" 2>&1; then
        mkdir -p "$root/lib/modules/$kver/updates"
        # Secure Boot: an out-of-tree module has to be signed by a key the kernel trusts, i.e. a MOK that is
        # enrolled. It must be the MOK - the "Secure Boot Kernel" cert carries no module-signing OID, so it
        # can sign an EFI binary but not a module (verified on the development box: amdxdna.ko and our own
        # ec_su_axb35.ko are both signed by "strixhalo Secure Boot MOK").
        # note: MODULE_SIGN_KEY/MODULE_SIGN_CERT sign the module, and they are not MOK_KEY/MOK_CERT, which sign
        # the EFI image further down: a module needs the MOK with the module-signing OID, the image needs the
        # kernel-signing key. Both certificates are enrolled on the development box.
        kdir=/lib/modules/"$kver"/build
        modkey=${MODULE_SIGN_KEY:-/var/lib/shim-signed/mok/MOK.priv}
        modcrt=${MODULE_SIGN_CERT:-/var/lib/shim-signed/mok/MOK.der}
        # sign the scratch copy, never the file inside the image: sign-file needs the root-only MOK key, so it
        # may run through sudo, and a root-written file inside the image tree breaks the later cpio/chmod
        ko=$ecbuild/ec_su_axb35.ko; kosign=$ecbuild/ec_su_axb35.signed.ko
        signed=0
        if [ -x "$kdir/scripts/sign-file" ] && [ -r "$modcrt" ]; then
            if [ -r "$modkey" ]; then
                "$kdir/scripts/sign-file" sha256 "$modkey" "$modcrt" "$ko" "$kosign" && signed=1
            elif sudo -n true 2> /dev/null; then
                sudo -n "$kdir/scripts/sign-file" sha256 "$modkey" "$modcrt" "$ko" "$kosign" && signed=1
            fi
        fi
        [ "$signed" = 1 ] && cp "$kosign" "$root/lib/modules/$kver/updates/ec_su_axb35.ko" \
                         || cp "$ko" "$root/lib/modules/$kver/updates/ec_su_axb35.ko"
        chmod 0644 "$root/lib/modules/$kver/updates/ec_su_axb35.ko"
        echo "   ec_su_axb35.ko for $kver: $(stat -c %s "$root/lib/modules/$kver/updates/ec_su_axb35.ko") bytes"
        if [ "$signed" = 1 ]; then
            echo "   signed with $(basename "$modcrt") (the module-signing MOK)"
        else
            echo "   WARNING: ec_su_axb35.ko left UNSIGNED (need $modkey, $modcrt and $kdir/scripts/sign-file)"
            echo "            it loads where module signature checking is off, which is the case for our kernel:"
            echo "            CONFIG_LOCK_DOWN_IN_EFI_SECURE_BOOT is not set, so lockdown stays 'none' even with SB on"
        fi
    else
        echo "   build FAILED (see $out/logs/ec_su_axb35-build.log); set EC_MODULE=skip to ship without it"; exit 1
    fi
    rm -rf "$ecbuild"
fi
# The NPU needs the PRIVATE XDNA driver build, not the stock module in /lib/modules: with the stock one
# the engine's NPU route resets the machine. Same vermagic, so it is a straight drop-in.
xdna=${AMDXDNA_KO:-$HOME/wt/perfopt-7.3-obj/drivers/accel/amdxdna/amdxdna.ko}
if [ -f "$xdna" ]; then
    # not `find | head -1`: under set -o pipefail head closing the pipe kills find (141) and the
    # assignment aborts the build; capture, then take the first line
    dst=$(find "$root/lib/modules" -name 'amdxdna.ko*')
    dst=${dst%%$'\n'*}
    if [ -n "$dst" ]; then
        rm -f "$dst"; mkdir -p "$(dirname "$dst")"; cp "$xdna" "$dst"
        echo "   amdxdna: private build installed over the stock module ($(stat -c %s "$dst") bytes)"
    fi
else
    echo "   amdxdna: private build not found at $xdna - the stock module ships"
fi
depmod -b "$root" "$kver"

# #708: refuse an unsigned module, the same way this script refuses a module built for another kernel.
# Secure Boot is on for the owner, so an unsigned module is not a line in a log: it is a rejection and then
# every symbol error of the module that depended on it. The signers are printed either way, because "the
# module is signed" is not the question - signed by a key this kernel trusts is.
unsigned=0
while IFS= read -r ko; do
    signer=$(modinfo -F signer "$ko" 2>/dev/null)
    if [ -z "$signer" ]; then
        echo "   UNSIGNED: ${ko#"$root"}"
        unsigned=$((unsigned + 1))
    fi
done < <(find "$root/lib/modules" -type f \( -name '*.ko' -o -name '*.ko.xz' -o -name '*.ko.zst' \))
if [ "$unsigned" != 0 ]; then
    echo "this image would ship $unsigned unsigned module(s) (named above) into a Secure Boot machine; stopping"
    exit 1
fi
while IFS= read -r ko; do modinfo -F signer "$ko" 2>/dev/null; done \
    < <(find "$root/lib/modules" -type f \( -name '*.ko' -o -name '*.ko.xz' -o -name '*.ko.zst' \)) |
    sort | uniq -c | sed 's/^/   signer: /'

echo "== firmware (only what these chips load)"
fw() {   # a pattern that matches nothing on this machine is skipped
    (cd /lib/firmware && for p in "$@"; do ls -d $p 2>/dev/null || true; done) | while read -r f; do
        mkdir -p "$root/lib/firmware/$(dirname "$f")"; cp -aL "/lib/firmware/$f" "$root/lib/firmware/$f"; done
    echo "   $(find "$root/lib/firmware" -type f | wc -l) files, $(du -sh "$root/lib/firmware" | cut -f1)"; }
# the GPU's IP blocks (ip_discovery): GC 11.5.1, SDMA 6.1.1, PSP/SMU (MP0/MP1) 14.0.1, VPE 6.1.1,
# display DCN 3.5.1; the NPU (1022:17f0 rev 11); the RTL8125 and MT7925 network chips
fw "amdgpu/gc_11_5_1_*" "amdgpu/sdma_6_1_1*" "amdgpu/psp_14_0_1*" "amdgpu/smu_14_0_1*" \
   "amdgpu/vpe_6_1_1*" "amdgpu/dcn_3_5_1*" "amdgpu/vcn_4_0_6*" "amdnpu/17f0_11" \
   "rtl_nic/rtl8125*" "mediatek/mt7925" "mediatek/WIFI_*7925*" "mediatek/BT_*7925*" "regulatory.db*"

echo "== the engine"
bin=$build/onebit; [ -x "$bin" ] || bin=$build/1bit
[ -x "$bin" ] || { echo "no engine binary in $build (build with -DONEBIT_NPU=ON -DONEBIT_HRX=ON)"; exit 1; }

# engine #1543: the engine used to be installed AT ITS BUILD PATH, with /bin/1bit a symlink into the
# builder's home and the whole /home/<user>/... tree carried in the image (a 4.7 MB binary included), so
# every mini image disclosed the builder's username, work directory and build-directory name. That is a
# fourth leak class - a path delivered as the filesystem LAYOUT, not as a string inside a file - and the
# content rows (scripts/pack-check.sh: build_path_strings) cannot see it.
#
# The engine finds its backends BESIDE ITSELF when the build tree is gone (app/built_path.h: the compiled
# path made relative to ONEBIT_BUILD_DIR, resolved against /proc/self/exe's directory), which is the layout
# scripts/package-linux.sh ships. So it is installed that way here: /opt/1bit (the path 1bit-release-check
# already probes) carrying the engine, its libraries and every backend beside it, $ORIGIN only, and
# /bin/1bit a symlink to that image path - never to a build path.
command -v patchelf >/dev/null || { echo "patchelf is needed to install the engine at \$ORIGIN instead of at its build path: apt install patchelf"; exit 1; }
# shellcheck source=scripts/pack-elf.sh
. "$here/../../scripts/pack-elf.sh"   # pack_is_elf, used below and by the Lemonade section
eng=$root/opt/1bit
install_origin() {   # install_origin <source elf> <destination dir>: the file, $ORIGIN, and its libs beside
    local src=$1 dir=$2 f missing
    [ -e "$src" ] || { echo "missing: $src"; exit 1; }
    mkdir -p "$dir"; cp -L "$src" "$dir/"
    patchelf --set-rpath '$ORIGIN' "$dir/$(basename "$src")"
    # ONLY what the image does not already carry. The image has libc, libstdc++, libgcc_s and the loader;
    # copying those beside the engine and then pointing RUNPATH at $ORIGIN makes the copy SHADOW the image's
    # own libc for every ELF in that directory - a set that works on the builder and fails at boot. A library
    # on the standard loader path is the loader's business, on the image as on any machine.
    for f in $(ldd "$src" 2>/dev/null | awk '/=> \// {print $3}'); do
        case "$f" in /lib/*|/lib64/*|/usr/lib/*|/usr/lib64/*) continue ;; esac
        [ -e "$dir/$(basename "$f")" ] || cp -L "$f" "$dir/"
    done
    # EVERY copy, not just the program: a library from the build tree carries the build tree in its own
    # RUNPATH, so patching only the program leaves libggml/libhrx/libloomc looking for each other in the
    # builder's tree at boot. They are all in $dir now, so $ORIGIN is the whole answer for each of them.
    for f in "$dir"/*; do
        pack_is_elf "$f" && patchelf --set-rpath '$ORIGIN' "$f"
    done
    missing=$(LD_LIBRARY_PATH=$dir ldd "$dir/$(basename "$src")" 2>/dev/null | awk '/not found/ {print $1}' | tr '\n' ' ')
    [ -z "${missing// /}" ] || { echo "$(basename "$src") still needs $missing beside it after relocation (engine #1543)"; exit 1; }
}
install_origin "$bin" "$eng"
# install_origin refuses to put a SYSTEM library beside the engine ($ORIGIN would make it shadow the image's
# own), but the image still has to carry them: copy_elf used to stage the engine's whole NEEDED set at its
# system paths through copy_libs, and replacing it dropped that. libgomp and libpcre2-8 in particular have no
# other ELF in the image pulling them in (engine #1543 review, fix 3's hole).
copy_libs "$bin"
ln -sfn ../opt/1bit/1bit "$root/bin/1bit"
# NO backend goes into the initramfs. init.sh points ONEBIT_{,HRX_}LLAMA_SERVER at /opt/1bit-llama, which it
# links from the stick's data partition at boot, and default_llama_server() (app/serve.cpp:292) returns those
# first - so an HRX llama-server and its ~40 MB runtime set inside the image were never executed, while the
# initramfs is already 97.9 MB compressed against the 103 MB that grub failed to load on real hardware. One
# copy, and it is the one on the stick (mkimage.sh puts it there below, engine #1543's review item 2).
for back in vulkan hrx; do
    if [ -e "$build/$back/llama/bin/llama-server" ]; then
        echo "   $back backend: left to the data partition ($(du -sm "$build/$back/llama/bin" 2>/dev/null | cut -f1) MB not in the initramfs)"
    fi
done
# The sealed NPU kernel sets travel BESIDE the engine binary (docs/releases.md, "The NPU engine"): in a
# package that is <pkg>/npu/kernels next to <pkg>/1bit. Here they live on the stick's data partition (they
# are ~124 MB and grub would not load an initrd that size) and init.sh links them to /opt/1bit/npu/kernels
# at boot. Without them the image ships the NPU route and nothing it can load - the route then refuses
# rather than falling back.


echo "== Lemonade (lemond, the lemonade CLI, the web app)"
src=$(cd "$here/../.." && pwd)
lem=${LEMONADE:-$build/lemonade}
if [ ! -x "$lem/bin/lemond" ]; then
    echo "   building it from third_party/lemonade into $lem"
    LEMONADE_WEB_APP=1 "$src/scripts/build-lemonade.sh" "$lem" > "$out/lemonade-build.log" 2>&1 ||
        { echo "build-lemonade.sh failed: $out/lemonade-build.log"; exit 1; }
fi
lem=$(cd "$lem" && pwd)
[ -d "$lem/bin/resources/web-app" ] || echo "   warning: no web app in $lem (build it with LEMONADE_WEB_APP=1 scripts/build-lemonade.sh)"
# lemond reads resources/ beside itself
mkdir -p "$root/opt/lemonade"; cp -a "$lem/bin" "$root/opt/lemonade/bin"
# Lemonade's build links the web app's KaTeX fonts to the build machine's fonts-katex
# (/usr/share/fonts/truetype/katex), which the image does not have: every link out of the tree
# becomes a copy of its target (scripts/pack-elf.sh), the links inside it stay
# shellcheck source=scripts/pack-elf.sh
. "$src/scripts/pack-elf.sh"
pack_localize_links "$root/opt/lemonade/bin"
n=$(pack_outside_links "$root/opt/lemonade/bin" | wc -l)
[ "$n" = 0 ] || { echo "symlinks out of /opt/lemonade/bin in the image:"; pack_outside_links "$root/opt/lemonade/bin"; exit 1; }
copy_libs "$lem/bin/lemond" "$lem/bin/lemonade"
# HTTPS for Lemonade's downloads (models, backends) when the stick has a network
mkdir -p "$root/etc/ssl/certs"; cp -L /etc/ssl/certs/ca-certificates.crt "$root/etc/ssl/certs/"
echo "   lemond $(git -C "$src/third_party/lemonade" rev-parse --short=12 HEAD 2>/dev/null || echo '(pin unknown)'), $(du -sh "$root/opt/lemonade" | cut -f1)"

echo "== Vulkan (Mesa RADV, for Lemonade's Vulkan backends)"
radv=/usr/lib/x86_64-linux-gnu/libvulkan_radeon.so
copy_elf /usr/lib/x86_64-linux-gnu/libvulkan.so.1 "$radv"
printf '{"file_format_version":"1.0.1","ICD":{"library_path":"%s","api_version":"1.4"}}\n' "$radv" \
    > "$root/usr/share/vulkan/icd.d/radeon_icd.json"

echo "== Lemonade's backends, installed ahead of time (offline first)"
# Lemonade's Linux x86_64 backends that run on Strix Halo without ROCm (the list lemond's
# /api/v1/system-info gives there); the onebit recipe is the engine itself, already in the image
# Not by default (os/LICENSES.md): thinksound (no licence), flm (closed NPU binaries linked with GPL FFTW)
backends=${LEMONADE_BACKENDS-llamacpp:vulkan llamacpp:cpu llamacpp-hrx:hrx whispercpp:vulkan whispercpp:cpu sd-cpp:vulkan sd-cpp:cpu kokoro:cpu moonshine:cpu onnxruntime:cpu acestep:vulkan trellis:vulkan openmoss:vulkan}
licenses=$here/../licenses
for b in $backends; do
    grep -q '^Ship: yes' "$licenses/${b%%:*}/SOURCE" 2>/dev/null ||
        { echo "   $b: not cleared to ship (os/licenses/${b%%:*}/SOURCE, os/LICENSES.md)"; exit 1; }
done
# installed once per Lemonade pin (its backend_versions.json) and reused by later builds
seed=$HOME/.cache/1bit-os/lemonade-backends/$(sha256sum "$lem/bin/resources/backend_versions.json" | cut -c1-16)
if [ -n "$backends" ]; then
    mkdir -p "$seed/cache" "$seed/config"
    port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    "$lem/bin/lemond" --port "$port" --host 127.0.0.1 --no-broadcast "$seed/cache" "$seed/config" > "$out/lemond-seed.log" 2>&1 &
    lemond_pid=$!
    for i in $(seq 60); do curl -sf "127.0.0.1:$port/api/v1/health" >/dev/null && break; sleep 1; done
    for b in $backends; do
        case $b in *:rocm*) echo "   $b: skipped (ROCm backends download on the stick, os/README.md)"; continue ;; esac
        # force: this machine's GPU may not be the one the backend is for
        r=$(curl -s --max-time 3600 "127.0.0.1:$port/api/v1/install" -H 'Content-Type: application/json' \
            -d "{\"recipe\":\"${b%%:*}\",\"backend\":\"${b#*:}\",\"force\":true}")
        case $r in *'"success"'*) echo "   $b: $(cat "$seed/cache/bin/${b%%:*}/${b#*:}/version.txt" 2>/dev/null)" ;;
                   *) kill $lemond_pid; echo "   $b: install failed: $r"; exit 1 ;; esac
    done
    kill $lemond_pid; wait $lemond_pid 2>/dev/null || true
    # the system libraries they link (everything else ships inside each backend's directory); the
    # seed may hold more backends than this list, from earlier builds, and only these ship
    for b in $backends; do echo "$seed/cache/bin/${b%%:*}/${b#*:}"; done | xargs -d '\n' -I{} find {} -type f \( -perm -u+x -o -name '*.so*' \) | while read -r f; do
        case $(head -c 4 "$f" | od -An -c | tr -d ' ') in '177ELF') ;; *) continue ;; esac
        d=$(dirname "$f")
        LD_LIBRARY_PATH="$d:$d/lib:$d/../lib" ldd "$f" 2>/dev/null | grep -o '=> /[^ ]*' | cut -c4- | grep -v "^$seed/" || true
    done | sort -u | while read -r lib; do
        [ -e "$root$lib" ] || { mkdir -p "$root$(dirname "$lib")"; cp -L "$lib" "$root$lib"; }
    done
fi

echo "== SSH (Dropbear, key logins only)"
lib=$tools/usr/lib/x86_64-linux-gnu
for f in usr/sbin/dropbear usr/bin/dropbearkey; do mkdir -p "$root/$(dirname "$f")"; cp "$tools/$f" "$root/$f"; done
LD_LIBRARY_PATH=$lib ldd "$tools/usr/sbin/dropbear" | grep -o '/[^ ]*' | while read -r l; do
    d=${l#"$tools"}; [ -e "$root$d" ] || { mkdir -p "$root$(dirname "$d")"; cp -L "$l" "$root$d"; }
done

# qrencode (os/mini/1bit-menu, "Open on your phone"): the console cannot be clicked, so the menu draws
# the web app URL as a QR code. Taken from the same unpacked .debs as Dropbear (LGPL-2.1, source and
# licence in os/licenses/qrencode), and its NEEDED entries are resolved the same way: ldd under the
# unpacked tree, then the file at the same path in the image.
echo "== QR code (qrencode, LGPL-2.1, from the Ubuntu packages unpacked in $tools)"
qren=$tools/usr/bin/qrencode
[ -x "$qren" ] || { echo "   $qren is missing from the unpacked tools"; exit 1; }
cp "$qren" "$root/bin/qrencode"; chmod 0755 "$root/bin/qrencode"
LD_LIBRARY_PATH=$tools/usr/lib/x86_64-linux-gnu ldd "$qren" | grep -o '/[^ ]*' | while read -r l; do
    d=${l#"$tools"}; [ -e "$root$d" ] || { mkdir -p "$root$(dirname "$d")"; cp -L "$l" "$root$d"; }
done
echo "   /bin/qrencode $(stat -c %s "$root/bin/qrencode") bytes, $(LD_LIBRARY_PATH=$tools/usr/lib/x86_64-linux-gnu ldd "$qren" | grep -c '=>') libs resolved"

echo "== init"
if [ -n "${BOOT_STUB:-}" ]; then
    cp "$here/stub-init.sh" "$root/init"; chmod +x "$root/init"
    echo "   init: STUB (diagnostic: proves userspace and dumps dmesg to the stick)"
else
    cp "$here/init.sh" "$root/init"; chmod +x "$root/init"
fi
# one command that proves the engine answers from this boot (console or SSH)
cp "$here/selftest.sh" "$root/bin/1bit-selftest"; chmod +x "$root/bin/1bit-selftest"
# the console menu init.sh puts on tty1 (os/mini/1bit-menu): a plain shell script, because the image
# carries no dialog, whiptail or ncurses, and terminfo is not guaranteed on a text console
cp "$here/1bit-menu" "$root/bin/1bit-menu"; chmod +x "$root/bin/1bit-menu"
# the installer (os/README.md): from a live boot onto one internal disk. It lays the target out with
# the same sfdisk script this build uses for the stick, so an installed disk and a stick are the same
# layout - so the image carries sfdisk (busybox fdisk is MBR-only and cannot make the GPT the stick has)
cp "$here/install.sh" "$root/bin/1bit-install"; chmod +x "$root/bin/1bit-install"
# #709: the boot-entry selection/rollback helper install.sh sources from its own directory
cp "$here/efi-boot.sh" "$root/bin/efi-boot.sh"; chmod 0644 "$root/bin/efi-boot.sh"
cp /usr/sbin/sfdisk "$root/bin/sfdisk"; chmod +x "$root/bin/sfdisk"
copy_libs /usr/sbin/sfdisk
# and the real mke2fs, for the same reason: busybox's is ext2-only and takes no -t, so the installer's
# data partition was never made ("1bit-install: mke2fs failed", with busybox's usage text above it, in
# the VM). /etc/mke2fs.conf comes along or mke2fs silently falls back to its built-in defaults.
# rm first: bin/mke2fs is a symlink to busybox, and cp would write the new binary THROUGH it, into busybox
rm -f "$root/bin/mke2fs"
cp /usr/sbin/mke2fs "$root/bin/mke2fs"; chmod +x "$root/bin/mke2fs"
copy_libs /usr/sbin/mke2fs
cp /etc/mke2fs.conf "$root/etc/mke2fs.conf"
# #709: efibootmgr, so the installer can register the boot entry itself. It was not in the image and neither
# was efivarfs, so the first real install could only print "if the firmware asks, point it at
# \\EFI\\BOOT\\BOOTX64.EFI" - and the firmware then tried the wiped Ubuntu's stale entry and fell through
# to the stick instead of booting the disk.
copy_elf /usr/bin/efibootmgr
cp "$here/release-check.sh" "$root/bin/1bit-release-check"; chmod +x "$root/bin/1bit-release-check"
# engine#823: the plug test's instrument has to be ON the medium. The capture answers "did a device appear on
# this port" from the booted system, which is the only place a plug can be observed - a tool that lives only in
# the source tree cannot be run by the person holding the stick, so the issue would stay open for want of a
# script rather than for want of hardware.
install -m 0755 "$src/tools/xhci_boot_capture.sh" "$root/bin/1bit-xhci-capture"
install -m 0755 "$here/board.sh" "$root/usr/sbin/1bit-board"
mkdir -p "$root/etc/1bit"
install -m 0644 "$here/power.conf.example" "$root/etc/1bit/power"
# #704: what this image is, measured at build time, written where the boot banner and 1bit-release-check
# read it (os/mini/init.sh, os/mini/release-check.sh). The Lemonade version comes from the package that
# is being shipped - `lemond --version` - never from a constant; the engine commit and the HRX pin come
# from the tree this image was built out of. The artifact's own sha256 cannot be in the image it hashes,
# so it stays in the release table beside the .img.zst and 1bit-release-check reports the tag.
lemver=$("$lem/bin/lemond" --version 2>/dev/null | sed -n 's/^lemond version \([^ ~]*\).*/\1/p' | head -n 1)
[ -n "$lemver" ] || lemver=unknown
{
    echo "tag: $tagv"
    echo "lemonade: $lemver"
    echo "engine: $(git -C "$repo" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
    # the pin the release actually ships: the gitlink recorded in this tree. `git -C third_party/hrx-system
    # rev-parse HEAD` walks UP to the parent repository when the submodule is not checked out - which is how
    # the release lane builds - and silently reported the ENGINE commit as the HRX pin (review of #720).
    hrx=$(git -C "$repo" ls-tree HEAD third_party/hrx-system 2>/dev/null | awk '{print substr($3, 1, 12)}')
    echo "hrx-system: ${hrx:-unknown}"
    echo "kernel: $kver"
    # `engine:` above is a git short sha, which is not a file hash - so a reader cannot check it against the engine the image
    # actually carries, and release-check's identity row SKIPped every mini image for that reason (engine#1481). The engine's
    # own sha256 is checkable, so it is written BESIDE the git sha rather than replacing it.
    #
    # WHICH file, though: a mini image does not carry the Lemonade package's 1bit/1bit (that layout is os/v3's) - `copy_elf`
    # puts this build's engine at "$root$bin" and /bin/1bit is a symlink to that same absolute path. So the bytes to hash are
    # the IMAGE's copy, not the build tree's and not the payload's: hashing "$root$bin" is post-`cp -L`, and nothing rewrites it
    # afterwards (the only `relocate`/patchelf calls are on the data-partition llama set). Hashing the build file would name
    # bytes the image may not carry, and hashing `$root/bin/1bit` would follow the symlink out to the host's build tree.
    # engine#1543 follow-up: the engine is installed by `install_origin "$bin" "$eng"` into $root/opt/1bit, and
    # /bin/1bit is a SYMLINK to it - nothing writes "$root$bin" any more, so hashing that path found no file and every
    # mini image built from this tree wrote `engine_sha256: none` while carrying the engine. Hash the image's copy.
    launcher=${bin:+"$eng/$(basename "$bin")"}
    if [ -n "${launcher:-}" ] && [ -f "$launcher" ]; then
        echo "engine_sha256: $(sha256sum "$launcher" | cut -c1-64)"
    else
        echo "engine_sha256: none"
    fi
    echo "built: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$root/etc/1bit/release-identity"
# The onebit entries this image ships, so 1bit-release-check can prove Lemonade registers them. The
# catalogue Lemonade reads at runtime is server_models.json; the check needs the *shipped* subset on
# paper, because on a machine without a GPU or NPU Lemonade hides those entries and their absence there
# says nothing about the image. Format, one record per line, exactly as release-check.sh parses it:
#     mode=<live|installed>
#     hrx <model id>
#     npu <model id>
# release-check.sh used to read this file without anything ever writing it, so every hardware run
# reported "models : /etc/1bit/onebit-models.txt is missing from the image" - a check that could never
# pass. Derived from the catalog rather than a hand-kept list, so it cannot drift from what Lemonade
# actually ships; a catalogue without onebit entries writes a manifest with none, which the check
# reports as such instead of failing.
# c19 ships HIP kernels only: the DwarfStar (ds4) backend is antirez's CUDA kernels through a HIP shim plus
# hipBLAS, not ours, and it is out of the tree since 2026-11-02, so its recipe cannot run. Lemonade's catalogue still
# lists one entry whose recipe is "ds4"; drop it from the copy in the image so nothing offers a backend that is
# not there (#713/#736 lineage, owner decision 2026-11-01).
cat=$root/opt/lemonade/bin/resources/server_models.json
if [ -f "$cat" ] && python3 - "$cat" <<'DROPDS4'
import json, sys
p = sys.argv[1]
try:
    d = json.load(open(p))
except Exception:
    raise SystemExit(0)
b = json.dumps(d)
if '"recipe": "ds4"' not in b and '"recipe":"ds4"' not in b:
    raise SystemExit(0)
def drop(o):
    if isinstance(o, dict):
        if o.get("recipe") == "ds4":
            return None
        return {k: drop(v) for k, v in o.items() if drop(v) is not None}
    if isinstance(o, list):
        return [x for x in (drop(v) for v in o) if x is not None]
    return o
nd = drop(d)
json.dump(nd, open(p, "w"), indent=2)
print("   catalogue: dropped the ds4 recipe entry (no DwarfStar backend in this image)")
DROPDS4
then :; fi
if [ -f "$cat" ]; then
    python3 - "$cat" "$root/etc/1bit/onebit-models.txt" <<'ONEBIT_MODELS'
import json, sys
cat, out = sys.argv[1], sys.argv[2]
try:
    data = json.load(open(cat))
except Exception as e:
    sys.stderr.write("onebit-models: %s is not readable JSON (%s)\n" % (cat, e))
    raise SystemExit(1)
# The catalogue has been both a list of model dicts and a dict of {section: [model dicts]}; walk
# whichever it is so a layout change does not silently produce an empty manifest.
def models(node):
    # The vendored catalogue is a dict KEYED BY MODEL ID ({"Qwen2.5-0.5B-Instruct-CPU": {...}}); earlier
    # shapes were a list of dicts with an "id" field. Handle both, and take the key as the id when the
    # record has none - the first version only looked for an "id" field, so it matched nothing in the
    # keyed catalogue and wrote a manifest with zero entries, which made the models row pass vacuously.
    if isinstance(node, list):
        for x in node:
            yield from models(x)
    elif isinstance(node, dict):
        if "id" in node and isinstance(node.get("id"), str):
            yield node
        else:
            for k, v in node.items():
                if isinstance(v, dict) and ("recipe" in v or "onebit_backend" in v):
                    rec = dict(v)
                    rec.setdefault("id", k)
                    if isinstance(rec.get("id"), str):
                        yield rec
                else:
                    yield from models(v)
rows, seen = [], set()
for m in models(data):
    recipe = m.get("recipe")
    # The NPU marker lives INSIDE recipe_options (recipe_options: {"onebit_backend": "npu"}), not at the
    # record's top level - reading it from the top missed all four NPU entries and would have labelled
    # them "hrx". Check both places so either shape works.
    opts = m.get("recipe_options")
    backend = m.get("onebit_backend")
    if isinstance(opts, dict) and opts.get("onebit_backend"):
        backend = opts.get("onebit_backend")
    if recipe == "onebit":
        kind = "npu" if backend == "npu" else "hrx"
    elif backend == "npu":
        kind = "npu"
    else:
        continue
    if m["id"] in seen:
        continue
    seen.add(m["id"])
    rows.append("%s %s" % (kind, m["id"]))
rows.sort(key=lambda r: (r.split()[0] != "hrx", r))
with open(out, "w") as f:
    f.write("mode=live\n")
    for r in rows:
        f.write(r + "\n")
sys.stderr.write("   onebit-models: %d hrx + %d npu\n"
                 % (sum(r.startswith("hrx ") for r in rows), sum(r.startswith("npu ") for r in rows)))
ONEBIT_MODELS
else
    echo "   warning: no $cat; /etc/1bit/onebit-models.txt is not written and the models row cannot pass"
fi
# The SMU limits (the 90 W sustained cap) are set through ryzenadj, which is LGPL-3.0: ship the tool and
# its licence. A builder without it still works - the EC power mode alone applies and the image says so.
echo "== SMU tool (ryzenadj v0.19.0, LGPL-3.0, source pinned in os/licenses/ryzenadj, userspace build)"
# Deterministic: built from the source this repository ships, never from whatever the build machine has.
rjsrc=$lic/ryzenadj/src
if [ ! -d "$rjsrc" ]; then echo "   os/licenses/ryzenadj/src is missing: the SMU cap could not be applied"; exit 1; fi
mkdir -p "$out/logs"
rjbuild=$(mktemp -d)
if cp -a "$rjsrc"/. "$rjbuild"/ && ( cd "$rjbuild" \
        && cmake -B build -DCMAKE_BUILD_TYPE=Release . > "$out/logs/ryzenadj-build.log" 2>&1 \
        && cmake --build build -j4 >> "$out/logs/ryzenadj-build.log" 2>&1 ); then
    mkdir -p "$root/opt/1bit"
    cp "$rjbuild/build/ryzenadj" "$root/opt/1bit/ryzenadj"; chmod 0755 "$root/opt/1bit/ryzenadj"
    for lib in $(ldd "$root/opt/1bit/ryzenadj" 2>/dev/null | awk '/=> \//{print $3}'); do
        case "$lib" in */libc.so*|*/libm.so*|*/ld-linux*) continue ;; esac
        if [ ! -e "$root$lib" ]; then mkdir -p "$root$(dirname "$lib")"; cp -L "$lib" "$root$lib"; fi
    done
    echo "   /opt/1bit/ryzenadj $(stat -c %s "$root/opt/1bit/ryzenadj") bytes ($(ldd "$root/opt/1bit/ryzenadj" 2>/dev/null | wc -l) libs linked)"
else
    echo "   build FAILED (see $out/logs/ryzenadj-build.log); needs cmake, a C compiler and libpci-dev"; exit 1
fi
rm -rf "$rjbuild"
cp "$here/udhcpc.sh" "$root/etc/udhcpc.script"; chmod +x "$root/etc/udhcpc.script"
echo "1bit-os" > "$root/etc/hostname"
printf 'root:x:0:0:root:/root:/bin/sh\n' > "$root/etc/passwd"
printf 'root:x:0:\n' > "$root/etc/group"
printf '/bin/sh\n' > "$root/etc/shells"
# Lemonade's default host is "localhost"
printf '127.0.0.1 localhost\n::1 localhost\n' > "$root/etc/hosts"

echo "== licences (os/LICENSES.md)"
doc=$root/usr/share/licenses/1bit-os
mkdir -p "$doc"
cp "$here/../LICENSES.md" "$src/LICENSE" "$src/NOTICE" "$src/LICENSE-BINARY" "$src/NOTICE-BINARY" "$doc/"
cp "$src/third_party/lemonade/LICENSE" "$doc/lemonade-LICENSE" ||
    { echo "no third_party/lemonade/LICENSE (git submodule update --init third_party/lemonade)"; exit 1; }
cp "$licenses/llamacpp-hrx/ROCR-Runtime-LICENSE" "$doc/ROCR-Runtime-LICENSE"   # TheRock's libhsa for HRX
# the board driver is GPL-2.0 and the SMU tool LGPL-3.0: source and licence travel in the image with them
mkdir -p "$doc/ec_su_axb35" "$doc/ryzenadj"
cp -a "$lic/ec_su_axb35/LICENSE" "$lic/ec_su_axb35/SOURCE" "$doc/ec_su_axb35/" 2>/dev/null || true
if [ -d "$lic/ec_su_axb35/src" ]; then cp -a "$lic/ec_su_axb35/src" "$doc/ec_su_axb35/src"; fi
cp -a "$lic/ryzenadj/LICENSE" "$lic/ryzenadj/SOURCE" "$doc/ryzenadj/" 2>/dev/null || true
mkdir -p "$doc/qrencode"
cp -a "$lic/qrencode/LICENSE" "$lic/qrencode/SOURCE" "$doc/qrencode/" 2>/dev/null || true
if [ -d "$lic/ryzenadj/src" ]; then cp -a "$lic/ryzenadj/src" "$doc/ryzenadj/src"; fi
cp -rL /usr/share/common-licenses "$root/usr/share/"
# the Ubuntu package behind each file in the image, found at its path or its merged-/usr alias
(cd "$root" && find . -type f | cut -c2-) > "$out/image-files.txt"
debs() { xargs -r -d '\n' dpkg -S 2>/dev/null | grep -v '^diversion' | sed 's/: \/.*//; s/, /\n/g' | sed 's/:.*//' || true; }
{ debs < "$out/image-files.txt"
  sed -n 's|^/usr/|/|p' "$out/image-files.txt" | debs
  { grep -v '^/usr/' "$out/image-files.txt" || true; } | sed 's|^|/usr|' | debs
  # the NPU firmware is not packaged on every builder; its licence is linux-firmware's amdnpu one
  if [ -d "$root/lib/firmware/amdnpu" ]; then echo linux-firmware-amd-misc; fi
  # generated by update-ca-certificates, so no package owns it: Mozilla's CA bundle, MPL-2.0
  if [ -e "$root/etc/ssl/certs/ca-certificates.crt" ]; then echo ca-certificates; fi
} | sort -u > "$out/image-debs.txt"
while read -r p; do
    [ -e "/usr/share/doc/$p/copyright" ] || { echo "   warning: no copyright file for $p"; continue; }
    mkdir -p "$root/usr/share/doc/$p"; cp -L "/usr/share/doc/$p/copyright" "$root/usr/share/doc/$p/"
done < "$out/image-debs.txt"
{ xargs -r dpkg-query -W -f='${Package} ${Version} ${Architecture}\n' < "$out/image-debs.txt" 2>/dev/null || true; } | awk '$3 == "amd64" || $3 == "all" {print $1, $2}' > "$doc/packages.txt"
# Dropbear and its libraries come from .debs unpacked into $tools, not installed
for p in dropbear-bin libtomcrypt1 libtommath1 qrencode libqrencode4; do
    [ -e "$tools/usr/share/doc/$p/copyright" ] || continue
    mkdir -p "$root/usr/share/doc/$p"; cp -L "$tools/usr/share/doc/$p/copyright" "$root/usr/share/doc/$p/"
done
echo "   $(wc -l < "$out/image-debs.txt") packages, $(du -sh "$root/usr/share/doc" "$doc" "$root/usr/share/common-licenses" | cut -f1 | tr '\n' ' ')"

# --- every ELF the image ships must be able to load -----------------------------------------------
# Candidate 12's lesson (2026-10-26): a build can exit 0 and still ship a binary that dies at dlopen.
# Shared libraries are ALLOWED to carry unresolved symbols, so plain `ldd` - which only reports the
# libraries it found - says nothing about this; `ldd -r` relocates, and is the one cheap command that
# says `undefined symbol`. The tree that exposed it had a stale object predating a header change that
# ninja never recorded (deps=gcc keeps its dependencies in .ninja_deps, so an incremental build
# reported "no work to do" and produced a load-broken lib). Nothing in the build noticed, because the
# only ldd in it checked presence, on the data partition.
# Resolved against the image's own library directories, not the build host's: the question is what the
# stick's loader will see at boot. (The host's default search paths still participate - isolating them
# would mean a private ld.so.cache - so a symbol that only the HOST happens to export can mask a miss;
# the failure direction this guards against, an unresolved symbol, cannot be masked.)
root_elfs_load() {   # <root>: name every ELF in the image root that cannot resolve, and fail the build
    local root=$1 f res ldlibs= d bad=0 n=0
    for d in lib lib64 usr/lib usr/lib64 usr/local/lib; do
        [ -d "$root/$d" ] && ldlibs="${ldlibs:+$ldlibs:}$root/$d"
    done
    # The multiarch directories are where Debian/Ubuntu actually put the libraries, and they are not
    # on the list above: without them every consumer of libtomcrypt, libzstd, libcurl and libz reports
    # its symbols as undefined and a GOOD image fails the build. Measured on the 2026-10-28 rehearsal
    # root (120 ELFs): 3 flagged without this loop (dropbear, dropbearkey, libtomcrypt.so.1 itself),
    # 0 with it. Two further built roots (120 and 39 ELFs) go 0 as well.
    for d in "$root"/lib/*-linux-gnu* "$root"/usr/lib/*-linux-gnu*; do
        [ -d "$d" ] && ldlibs="${ldlibs:+$ldlibs:}$d"
    done
    while IFS= read -r -d '' f; do
        [ -L "$f" ] && continue
        [ "$(head -c 4 "$f" 2>/dev/null)" = "$(printf '\177ELF')" ] || continue
        n=$((n + 1))
        # captured first, then grepped: `ldd | grep -q` would report a grep-killed ldd as "nothing wrong"
        # (the pipefail trap this file documents twice already)
        res=$(LD_LIBRARY_PATH=$ldlibs ldd -r "$f" 2>&1 || true)
        # no "skip statically linked binaries" shortcut here: ldd labels a .so with no NEEDED entries
        # "statically linked" AND still prints its undefined symbols, so keying on that label would
        # swallow exactly the case this gate exists for. A genuinely static binary simply produces no
        # matching line below.
        if printf '%s\n' "$res" | grep -qE "undefined symbol|not found"; then
            bad=$((bad + 1))
            echo "   ELF does not load: ${f#"$root"}"
            printf '%s\n' "$res" | grep -E "undefined symbol|not found" | sed 's/^/      /'
        fi
        # ... and a library ldd resolved from the BUILD HOST is not one the image has: ldd falls back to this
        # machine's loader cache, so a NEEDED entry the image is missing still resolves here and "loads".
        # Every path it reports has to be inside the image; the vdso and the interpreter are the exceptions,
        # and neither appears as "=> /path" (engine #1543 review).
        outside=$(printf '%s\n' "$res" | awk '/=> \// {print $3}' | while IFS= read -r p; do
                      case "$p" in "$root"/*) ;; *) printf '%s\n' "$p" ;; esac
                  done | head -3)
        if [ -n "$outside" ]; then
            bad=$((bad + 1))
            echo "   ELF would resolve outside the image: ${f#"$root"}"
            printf '%s\n' "$outside" | sed 's/^/      /'
        fi
    done < <(find "$root" -type f -print0 2>/dev/null)
    echo "   load check: $n ELF files in the image root, $bad that cannot resolve their symbols"
    if [ "$bad" != 0 ]; then
        echo "this image would ship $bad ELF file(s) that cannot load (named above); stopping before packaging"
        exit 1
    fi
}

echo "== load check: every ELF in the image root, against the image's own libraries"
root_elfs_load "$root"

# engine #1543: the layout row. A build-machine path can arrive as a directory name or as a symlink target,
# where the content rows cannot see it (they read packed ELFs), so the tree itself is checked before it is
# packed. It runs here rather than in the release gate because this is where the layout is still ours to fix.
# shellcheck source=scripts/pack-check.sh
. "$src/scripts/pack-check.sh"
layout_bad=$(layout_build_paths "$root") || { printf '%s\n' "$layout_bad"; echo "the image layout names a build machine: refusing to pack it (engine #1543)"; exit 1; }

echo "== initramfs"
# the builder's umask must not reach the image: nothing group- or world-writable, /root private
# (Dropbear, like sshd, refuses keys when the home directory is group-writable)
chmod -R go-w "$root"; chmod 1777 "$root/tmp"; chmod 700 "$root/root"
# every file owned by root (Dropbear, like sshd, refuses keys in files the user does not own)
(cd "$root" && find . -print0 | cpio --null -o -H newc -R 0:0 --quiet) | gzip -9 -c > "$out/initramfs.img"   # gzip, not zstd: the machine booted its own 37M gzip initrd through grub and never our 106M zstd one

echo "== 1bit-os.efi (unified kernel image)"
stub=$tools/usr/lib/systemd/boot/efi/linuxx64.efi.stub
# the GPU may use up to 120 GiB of RAM (the same limits as the development machine)
# #711: the boot chain says where its own data lives. A fixed label cannot: once a machine is installed
# there are two 1BIT-DATA partitions (the stick's and the disk's) and init would mount whichever the kernel
# enumerated first - on 2026-10-31, the installed NVMe's data under the stick's kernel. The UUID is made
# here (or given, for a reproducible image) and handed to init on the kernel command line, in the grub.cfg
# of this ESP and of the disk that 1bit-install writes.
datauuid=${DATA_UUID:-$(cat /proc/sys/kernel/random/uuid)}
# #703: the screen is not a kernel log. The c18 dry run scrolled every kernel message over the VT
# because the cmdline carried ignore_loglevel + loglevel=7. The serial console (ttyS0) is what the QEMU
# gates read and it keeps the verbose log - init.sh's first act raises it there, per console. Level 4
# is "warnings and errors only": a boot that goes wrong still says why on the VT.
# #707: the appliance menu was unreadable from the chair - the VT's default 8x16 font on a panel that
# is not 80x25 puts the whole menu in one corner. The image kernel is built with CONFIG_FONT_TER16x32=y,
# so the console takes a 16x32 font at boot; no font file, no setfont and nothing to keep in the image.
cmdline="console=tty0 console=ttyS0,115200 loglevel=4 panic=600 oops=panic fbcon=font:TER16x32 fbcon=nodefer vt.global_cursor_default=1 rdinit=/init 1bit.data=UUID=$datauuid"
printf '%s' "$cmdline" > "$out/cmdline.txt"
# section layout after the stub's own sections, each aligned to 64 KiB
align() { echo $(( ($1 + 65535) / 65536 * 65536 )); }
end=$(objdump -h "$stub" | python3 -c 'import sys; print(max(int(f[3], 16) + int(f[2], 16) for f in (l.split() for l in sys.stdin) if len(f) == 7 and f[0].isdigit()))')
o_cmd=$(align "$end");                 o_linux=$(align $((o_cmd + $(stat -c %s "$out/cmdline.txt"))))
o_initrd=$(align $((o_linux + $(stat -c %s "$vmlinuz"))))
objcopy --add-section .cmdline="$out/cmdline.txt" --change-section-vma .cmdline=$o_cmd \
        --add-section .linux="$vmlinuz" --change-section-vma .linux=$o_linux \
        --add-section .initrd="$out/initramfs.img" --change-section-vma .initrd=$o_initrd \
        "$stub" "$out/1bit-os.efi"

# Secure Boot: sign the unified kernel image with the machine's own enrolled MOK when its key is
# named (MOK_KEY + MOK_CERT), so a signed 1bit OS stick boots with Secure Boot left on rather than
# asking the owner to switch it off. sbsign appends a signature over the whole PE, which is what
# firmware verifies for a UKI; sbverify then proves the result against the same certificate.
if [ -n "${MOK_KEY:-}${MOK_CERT:-}" ]; then
    [ -n "${MOK_KEY:-}" ] && [ -n "${MOK_CERT:-}" ] ||
        { echo "MOK_KEY and MOK_CERT must be given together: sbsign --key <priv> --cert <pem>"; exit 1; }
    command -v sbsign > /dev/null ||
        { echo "sbsign is needed to sign the image: apt install sbsigntool"; exit 1; }
    sbsign --key "$MOK_KEY" --cert "$MOK_CERT" --output "$out/1bit-os.efi.signed" "$out/1bit-os.efi" > /dev/null ||
        { echo "sbsign failed"; exit 1; }
    mv -f "$out/1bit-os.efi.signed" "$out/1bit-os.efi"
    if command -v sbverify > /dev/null; then
        sbverify --cert "$MOK_CERT" "$out/1bit-os.efi" > /dev/null 2>&1 ||
            { echo "the signature does not verify against $MOK_CERT"; exit 1; }
    fi
    echo "   signed with $(basename "$MOK_CERT")"
else
    echo "   unsigned (set MOK_KEY and MOK_CERT to sign it for Secure Boot)"
fi

echo "== 1bit-os.img (USB: EFI partition + 1BIT-DATA)"
efi_mb=$(( $(stat -c %s "$out/1bit-os.efi") / 1048576 + 64 ))
mk() { "$tools/usr/bin/$1" "${@:2}"; }
rm -f "$out/efi.part"; mkfs.fat -F 32 -n 1BIT-OS -C "$out/efi.part" $((efi_mb * 1024)) >/dev/null
MTOOLS_SKIP_CHECK=1 mk mmd -i "$out/efi.part" ::/EFI ::/EFI/BOOT
# Secure Boot again: firmware verifies EFI/BOOT/BOOTX64.EFI against db, and a MOK-signed image is not
# in db - only shim consults MokList. So a signed image is booted the way every Secure Boot machine
# boots: a shim signed by a db key (Canonical's, Microsoft UEFI CA) as BOOTX64.EFI, which then
# verifies our MOK-signed image as its second stage, grubx64.efi. Without signing, the image is
# BOOTX64.EFI itself and only boots with Secure Boot off.
# Two boot layouts. "grub" is the one this machine is proven to boot: the shim (Microsoft-signed,
# in db) hands over to Canonical's own signed grub, which reads grub.cfg and loads a separate kernel
# and initrd. "uki" is the one-EFI-file layout we used before; it boots under QEMU but dies on this
# hardware before userspace, so it stays available behind BOOT_LAYOUT=uki.
BOOT_LAYOUT=${BOOT_LAYOUT:-grub}
if [ "$BOOT_LAYOUT" = grub ]; then
    shim=${SHIM:-/usr/lib/shim/shimx64.efi.signed}
    [ -f "$shim" ] || shim=/boot/efi/EFI/ubuntu/shimx64.efi
    [ -f "$shim" ] || { echo "grub layout needs a Microsoft-signed shim: set SHIM=<shimx64.efi.signed>"; exit 1; }
    grub=${GRUB:-/usr/lib/grub/x86_64-efi-signed/grubx64.efi.signed}
    [ -f "$grub" ] || grub=/boot/efi/EFI/ubuntu/grubx64.efi
    [ -f "$grub" ] || { echo "grub layout needs a signed grub: set GRUB=<grubx64.efi.signed>"; exit 1; }
    mkdir -p "$out/esp/EFI/BOOT" "$out/esp/1bit"
    cp -L "$shim" "$out/esp/EFI/BOOT/BOOTX64.EFI"
    cp -L "$grub" "$out/esp/EFI/BOOT/grubx64.efi"
    [ -f "${MOK_MANAGER:-/usr/lib/shim/mmx64.efi}" ] && cp -L "${MOK_MANAGER:-/usr/lib/shim/mmx64.efi}" "$out/esp/EFI/BOOT/mmx64.efi"
    # grub under Secure Boot only loads a signed kernel, so the kernel is signed with the same enrolled
    # MOK (it already is on this box, but sign our copy rather than trusting that).
    cp -L "$vmlinuz" "$out/esp/1bit/vmlinuz"
    if [ -n "${MOK_KEY:-}${MOK_CERT:-}" ] && command -v sbsign > /dev/null; then
        sbsign --key "$MOK_KEY" --cert "$MOK_CERT" --output "$out/esp/1bit/vmlinuz.signed" "$out/esp/1bit/vmlinuz" > /dev/null &&
            mv -f "$out/esp/1bit/vmlinuz.signed" "$out/esp/1bit/vmlinuz"
    fi
    cp -L "$out/initramfs.img" "$out/esp/1bit/initramfs.img"
    cat > "$out/esp/EFI/BOOT/grub.cfg" <<GRUBCFG
set timeout=12
set default=0
menuentry "1bit OS, Lemonade Server appliance ${tagv} - LIVE (runs from RAM, nothing installed)" {
    linux /1bit/vmlinuz $cmdline
    initrd /1bit/initramfs.img
}
menuentry "1bit OS - LIVE, verbose, no GPU driver" {
    linux /1bit/vmlinuz ${cmdline} 1bit.nogpu=1
    initrd /1bit/initramfs.img
}
menuentry "1bit OS - root shell only" {
    linux /1bit/vmlinuz $cmdline 1bit.shell=1
    initrd /1bit/initramfs.img
}
GRUBCFG
    # Bisect entry: the machine's own signed kernel + initrd, on the same stick, through the same
    # shim->grub chain. If this reaches userspace and ours does not, the boot path is proven and the
    # fault is in our kernel/initramfs payload.
    if [ -n "${BOOT_TEST_KERNEL:-}" ] && [ -f "${BOOT_TEST_KERNEL}" ]; then
        mkdir -p "$out/esp/test"
        cp -L "${BOOT_TEST_KERNEL}" "$out/esp/test/vmlinuz"
        [ -n "${BOOT_TEST_INITRD:-}" ] && [ -f "${BOOT_TEST_INITRD}" ] && cp -L "${BOOT_TEST_INITRD}" "$out/esp/test/initrd.img"
        cat >> "$out/esp/EFI/BOOT/grub.cfg" <<TESTCFG
menuentry "TEST: this machine's own kernel + initrd (bisect)" {
    linux /test/vmlinuz root=/dev/ram0 rw console=tty0 console=ttyS0,115200
    initrd /test/initrd.img
}
TESTCFG
        echo "   ESP: bisect entry added ($(basename "${BOOT_TEST_KERNEL}"))"
    fi
    echo "   ESP: shim + signed grub + separate vmlinuz/initramfs + grub.cfg (layout=grub)"
else
    MTOOLS_SKIP_CHECK=1 mk mcopy -i "$out/efi.part" "$out/1bit-os.efi" ::/EFI/BOOT/BOOTX64.EFI
    echo "   ESP: unified kernel image as BOOTX64.EFI (layout=uki)"
fi
if [ "$BOOT_LAYOUT" = grub ]; then
    MTOOLS_SKIP_CHECK=1 mk mcopy -s -i "$out/efi.part" "$out/esp"/* ::/ ||
        { echo "copying the ESP tree into the FAT failed"; exit 1; }
fi
rm -rf "$out/data.dir"; mkdir -p "$out/data.dir/models" "$out/data.dir/ssh" "$out/data.dir/lemonade/cache" "$out/data.dir/lemonade/config"
cat > "$out/data.dir/models/README" <<'TXT'
Put GGUF files and NPU model directories here. Lemonade lists every GGUF in this folder
(extra_models_dir in lemonade/config/config.json; its llamacpp recipe), and 1bit OS also
registers each one, and each NPU model directory, for the onebit recipe (the 1bit engine)
in lemonade/config/user_models.json, as <name>-1bit. Models Lemonade downloads go to
lemonade/huggingface.
TXT
# Lemonade's backends, installed above, in Lemonade's cache directory on the stick
for b in $backends; do
    mkdir -p "$out/data.dir/lemonade/cache/bin/${b%%:*}"
    cp -a "$seed/cache/bin/${b%%:*}/${b#*:}" "$out/data.dir/lemonade/cache/bin/${b%%:*}/"
done
# their licences (os/LICENSES.md): what the release archives leave out, beside what they hold
for r in $(for b in $backends; do echo "${b%%:*}"; done | sort -u); do
    mkdir -p "$out/data.dir/lemonade/licenses"; cp -a "$licenses/$r" "$out/data.dir/lemonade/licenses/$r"
done
if [ -d "$out/data.dir/lemonade/licenses/llamacpp-hrx" ]; then
    # the TheRock system libraries in its lib/rocm_sysdeps: the Ubuntu copyright files of the same projects
    d=$out/data.dir/lemonade/licenses/llamacpp-hrx/rocm_sysdeps; mkdir -p "$d"
    for p in libelf1t64 libdw1t64 libasm1t64 libnl-3-200 libnuma1 libmnl0 libcap2 libdrm2 libbz2-1.0 liblzma5 libsqlite3-0; do
        if [ -e "/usr/share/doc/$p/copyright" ]; then cp -L "/usr/share/doc/$p/copyright" "$d/$p.copyright"; fi
    done
fi
if [ -d "$out/data.dir/lemonade/licenses" ]; then cp "$here/../LICENSES.md" "$out/data.dir/lemonade/licenses/"; fi
# Lemonade's own config file: where the models are, and downloads kept on the stick; host, port
# and everything else are Lemonade's defaults (localhost:13305)
if [ -n "${LEMONADE_CONFIG:-}" ]; then cp "$LEMONADE_CONFIG" "$out/data.dir/lemonade/config/config.json"
else printf '{\n    "extra_models_dir": "/data/models",\n    "models_dir": "/data/lemonade/huggingface",\n    "host": "0.0.0.0",\n    "port": 13305\n}\n' > "$out/data.dir/lemonade/config/config.json"; fi
# Lemonade's environment file (its systemd unit's EnvironmentFile, /etc/default/lemond)
if [ -n "${LEMONADE_ENV:-}" ]; then cp "$LEMONADE_ENV" "$out/data.dir/lemonade/lemond.conf"
else
    { echo "# Lemonade's environment, read at boot (the file Lemonade's systemd unit loads from"
      echo "# /etc/default/lemond). LEMONADE_API_KEY makes every API request present it as a Bearer token;"
      echo "# set it before opening Lemonade to the network (\"host\" in config/config.json)."
      grep -v '^# Installed as\|^# EnvironmentFile\|^# You can also' "$src/third_party/lemonade/data/secrets.conf" 2>/dev/null ||
          printf '#HF_TOKEN=\n#LEMONADE_API_KEY=\n#LEMONADE_ADMIN_API_KEY=\n'
    } > "$out/data.dir/lemonade/lemond.conf"
fi
chmod 600 "$out/data.dir/lemonade/lemond.conf"
echo "Put your SSH public key(s) in authorized_keys here; 1bit OS takes key logins only." > "$out/data.dir/ssh/README"
# optional contents of the data partition (tests, or a ready-to-go stick)
[ -n "${AUTHORIZED_KEYS:-}" ] && cp "$AUTHORIZED_KEYS" "$out/data.dir/ssh/authorized_keys"
for m in ${MODELS:-}; do
    if [ -d "$m" ]; then cp -aL "$m" "$out/data.dir/models/"      # an NPU model set (.q4nx); -L: FLM ships symlinks
    else cp -L "$m" "$out/data.dir/models/"; fi
done
data_mb=${DATA_MB:-$(( $(du -sm "$out/data.dir" | cut -f1) + 1024 ))}   # the contents plus 1 GiB
rm -f "$out/data.part"; if [ -d "$build/npu/kernels" ]; then
    # The sealed sets go on the STICK'S DATA PARTITION, not inside the RAM image. They are ~124 MB and
    # were making the initramfs 103 MB compressed, which is what grub was failing to load on real
    # hardware (the machine's own 37 MB initrd loads fine). init.sh links them to the engine's
    # expected path at boot, so the engine still finds npu/kernels beside itself.
    # Only the artifact surface goes on the stick: <set>/layout.json, the set's signed manifest
    # (manifest.json + manifest.sig) and <set>/layer1_*/layer1.elf, the same allowlist
    # scripts/package-linux.sh packs. A set directory also holds layer1.work/ (plaintext
    # MLIR, object files, intermediate ELFs) because that is where it was built, so copying the tree
    # would put the kernel method on the stick; the guard that caught that used `find ... | head -3`,
    # which exits 141 (SIGPIPE) under `set -o pipefail` and aborted the whole image instead.
    mkdir -p "$out/data.dir/npu/kernels"
    # Two set schemes ship and tools/npu_set_scheme.py owns the difference, so the stick carries exactly what the
    # package would: a set is recognised by its SIGNED MANIFEST (the signed-manifest scheme ships no layout.json, and
    # gating on that file here put zero kernel sets on the stick while the image built successfully).
    for set in "$build"/npu/kernels/*/; do
        setname=$(basename "$set")
        if [ ! -f "$set/manifest" ] && [ ! -f "$set/manifest.json" ] && [ ! -f "$set/layout.json" ]; then continue; fi
        python3 "$src/tools/npu_set_scheme.py" stage "$set" "$out/data.dir/npu/kernels/$setname" >/dev/null || {
            echo "npu/kernels/$setname cannot be staged: it has no signed manifest, so nothing on the stick could tell it"
            echo "  from a set somebody else made"; exit 1; }
        # The same check the package runs: digests match the manifest, every kernel is sealed or covered by a signed
        # manifest, and nothing outside the artifact surface is on the stick.
        python3 "$src/tools/npu_set_scheme.py" check "$out/data.dir/npu/kernels/$setname" >/dev/null || {
            echo "npu/kernels/$setname does not pass its own manifest check on the stick"; exit 1; }
    done
    sealed=$(find "$out/data.dir/npu/kernels" -name layer1.elf -exec \
        sh -c 'head -c 8 "$1" | grep -q 1BPKCRYP' _ {} \; -print | wc -l)
    total=$(find "$out/data.dir/npu/kernels" -name layer1.elf | wc -l)
    [ "$total" -gt 0 ] || { echo "npu/kernels in $build carries no layer1.elf"; exit 1; }
    echo "   npu/kernels: $(ls "$out/data.dir/npu/kernels" | wc -l) set(s) on the data partition ($total kernels, $sealed sealed, $((total - sealed)) covered by a signed manifest)"
fi
# The engine's own llama-server goes on the DATA PARTITION, not into the RAM image. This point in the
# script is AFTER the initramfs was packed (above), so what used to happen here - copying llama-server,
# its libraries and the HSA runtime into $root and writing /etc/1bit/libhsa - never reached the stick:
# the release candidate's 1bit.check reported "CHECK llama-server: FAILED" and "CHECK HSA runtime: none"
# on an image that otherwise looked complete. It cannot move into the initramfs either: grub will not
# load an initrd over ~103 MB and this one is at 89.5. So the engine's llama-server, its libraries and a
# libhsa pointer live on /data, init.sh links /opt/1bit-llama to them and records the on-stick libhsa
# path in /etc/1bit/libhsa at boot, and the installer's wholesale copy of /data carries it to the disk.
hrx=$build/hrx/llama/bin
# the llama-server this build produced names its own build tree in RUNPATH, which dangles on a stick;
# $ORIGIN is the directory the binary is in, which is where its libraries are put
relocate() {   # <file>: make an ELF look for its libraries beside itself
    [ -f "$1" ] && [ ! -L "$1" ] || return 0
    case "$(head -c 4 "$1" 2>/dev/null)" in
        *ELF*) patchelf --set-rpath '$ORIGIN' "$1" 2>/dev/null ||
                   { echo "patchelf --set-rpath failed on $1"; exit 1; } ;;
    esac
}
llama_to_data() {   # <llama-server> <directory holding its lib*.so*>
    local srv=$1 libs=$2 f want path pkg_lib
    # the Lemonade package's own hrx libraries, already on the stick: preferred source for anything the
    # image does not carry (its license set covers those files, a build-machine path is not shippable)
    # the same shape as the `ls glob | head -1` that ended the candidate 6 build with no message
    # (#583): a loop takes the first match without giving `head` a producer to kill
    pkg_lib=
    for d in "$out/data.dir"/lemonade/cache/bin/llamacpp-hrx/*/lib; do
        [ -d "$d" ] && { pkg_lib=$d; break; }
    done
    mkdir -p "$out/data.dir/1bit-llama"
    cp -a "$srv" "$out/data.dir/1bit-llama/llama-server"
    # -a, not -L: the .so -> .so.0 -> .so.0.18.0 chain is how the loader finds the versioned file
    for f in "$libs"/lib*.so*; do if [ -e "$f" ]; then cp -a "$f" "$out/data.dir/1bit-llama/"; fi; done
    # a symlink whose target is not in this directory (the build dir keeps some chains pointing at ../lib)
    # dangles after -a and would be written THROUGH by the copies below, leaving the name a symlink
    find "$out/data.dir/1bit-llama" -xtype l -delete 2>/dev/null || true
    # The HRX runtime of THIS build - libhrx and libloomc from the pinned hrx-system that ggml-hrx built -
    # before anything is resolved from the Lemonade package: those two are not in $libs (ggml-hrx builds
    # them deeper in the tree), so the NEEDED loop below used to take Lemonade's bundle copies, an HRX
    # release without the HRX_ALLOW_NO_SVM gate. On the board (candidates 6-10, 26 Oct) the engine then
    # set HSA_USE_SVM=0 for the CWSR-on kernel and that runtime refused the GPU ("only systems with SVM
    # are supported"), so no onebit HRX model could ever load, while --list-devices without that env passed.
    local hrx_lib
    for hrx_lib in libhrx.so libloomc.so; do
        f=$(find "$build" -path '*ggml-hrx-deps-build*' -name "$hrx_lib.*" -type f 2>/dev/null)
        f=${f%%$'\n'*}
        if [ -n "$f" ]; then
            # never through an existing entry: candidate 11's first package run wrote this copy through a
            # dangling libhrx.so.0 symlink and the gate below then refused a correct build
            rm -f "$out/data.dir/1bit-llama/${hrx_lib}.0"
            cp -L "$f" "$out/data.dir/1bit-llama/${hrx_lib}.0"
            echo "   + ${hrx_lib}.0 (this build's hrx-system: ${f#"$build/"}, $(stat -c %s "$out/data.dir/1bit-llama/${hrx_lib}.0") bytes)"
        else
            echo "   this build has no $hrx_lib under ggml-hrx-deps-build: refusing to ship Lemonade's copy in its place"; exit 1
        fi
    done
    # no `strings | grep -q` here: under set -o pipefail, grep -q closing the pipe on the first match kills
    # strings with SIGPIPE (a 2 MB file) and the pipeline reports failure for a file that HAS the string -
    # candidate 11's two package runs refused a correct libhrx exactly so. grep -a reads the binary itself.
    # The marker is the owned-group entry point: the pinned hrx-system (ROCm/hrx-system 5fbb30ba84 and later)
    # creates devices through hrx_device_group_create, and ggml-hrx is built against that API (llama.cpp fork
    # #557). A libhrx without it is an older ROCr-based HRX - Lemonade's bundle or a stale build - which the
    # backend cannot load. (The previous marker, HRX_ALLOW_NO_SVM, was a ROCr-only gate that is gone with ROCr.)
    if ! grep -qa hrx_device_group_create "$out/data.dir/1bit-llama/libhrx.so.0" 2>/dev/null; then
        echo "   libhrx.so.0 has no hrx_device_group_create: it is not the owned-group HRX runtime this build's ggml-hrx needs"
        ls -l "$out/data.dir/1bit-llama/libhrx.so.0" 2>&1 | sed 's/^/   /'
        file "$out/data.dir/1bit-llama/libhrx.so.0" 2>&1 | sed 's/^/   /'
        exit 1
    fi
    # What the loader resolves from outside the image goes on the stick too - TheRock's libomp.so is the
    # one that caught this out - and libraries the image already carries at their own path are left to it.
    # The backends are dlopened by ggml at run time, so their own NEEDED entries count as much as the
    # program's: libggml-hrx needs libhsa-runtime64.so.1, and on the first hardware boot (candidate 5,
    # 26 Oct) that one was nowhere beside it - the HRX backend never loaded, llama-server listed no HRX0,
    # and the only way to make it load mixed Lemonade's bundle into the engine's process (symbol
    # mismatch in libloomc). So every lib*.so in the directory is resolved too, and the HSA runtime's
    # own ROCm sysdeps (its RUNPATH expects them beside it) come along flat, since relocate() makes every
    # file look in $ORIGIN only.
    { ldd "$srv" 2>/dev/null
      for f in "$out/data.dir/1bit-llama"/lib*.so; do ldd "$f" 2>/dev/null; done
    } | awk '$2 == "=>" && $3 ~ /^\// {print $1, $3}' | sort -u > "$out/1bit-llama-needs.txt"
    while read -r want path; do
        if [ -e "$out/data.dir/1bit-llama/$want" ]; then continue; fi
        case "$path" in "$libs"/*) continue ;; esac
        if [ -e "$root$path" ]; then continue; fi
        if [ -n "$pkg_lib" ] && [ -e "$pkg_lib/$want" ]; then
            cp -L "$pkg_lib/$want" "$out/data.dir/1bit-llama/$want"
            echo "   + $want (from the Lemonade package)"
        else
            cp -L "$path" "$out/data.dir/1bit-llama/$want"
            echo "   + $want (from this build machine: $path)"
        fi
        case "$want" in libhsa-runtime64.so*)
            for d in "$(dirname "$path")/rocm_sysdeps/lib" "$pkg_lib/rocm_sysdeps/lib"; do
                if [ -d "$d" ]; then
                    for f in "$d"/lib*.so*; do
                        [ -e "$f" ] && [ ! -e "$out/data.dir/1bit-llama/$(basename "$f")" ] && cp -a "$f" "$out/data.dir/1bit-llama/"
                    done
                    echo "   + ROCm sysdeps of $want (from $d)"
                    break
                fi
            done ;;
        esac
    done < "$out/1bit-llama-needs.txt"
    rm -f "$out/1bit-llama-needs.txt"
    # The HSA runtime is not a NEEDED entry of anything: libggml-hrx dlopens it through
    # IREE_HAL_AMDGPU_LIBHSA_PATH (which init.sh points at /etc/1bit/libhsa). So it is staged explicitly:
    # the runtime this build was configured with (ONEBIT_HRX_LIBHSA in the CMake cache) when the build
    # machine still has it, else the Lemonade package's copy already on the stick; its ROCm sysdeps come
    # along flat (relocate() makes every file look in $ORIGIN only). The candidate 6 image stage died here
    # with no message because an `ls | head` of a glob that matched nothing tripped set -e -o pipefail.
    local hsa_src="" hsa_dir
    # a `| head -n 1 || true` here hides a killed sed: the value comes back empty and the fallback
    # below silently ships the Lemonade package's runtime instead of the configured one
    hsa_src=$(sed -n 's/^ONEBIT_HRX_LIBHSA:FILEPATH=//p' "$build/CMakeCache.txt" 2>/dev/null)
    hsa_src=${hsa_src%%$'\n'*}
    if [ -z "$hsa_src" ] || [ ! -e "$hsa_src" ]; then
        hsa_src=""
        if [ -n "$pkg_lib" ] && [ -e "$pkg_lib/libhsa-runtime64.so.1" ]; then hsa_src=$pkg_lib/libhsa-runtime64.so.1; fi
    fi
    if [ -n "$hsa_src" ]; then
        cp -L "$hsa_src" "$out/data.dir/1bit-llama/libhsa-runtime64.so.1"
        # only what the runtime resolves (its RPATH names the sysdeps and sibling directories): the ROCm
        # sysdeps it names plus its own siblings such as librocprofiler-register, about 3 MB, not the
        # whole sysdeps directory (33 files, 70 MB, including a video driver and ncurses)
        local n=0
        ldd "$hsa_src" 2>/dev/null | awk '$2 == "=>" && $3 ~ /^\// {print $1, $3}' > "$out/1bit-llama-hsa-needs.txt"
        while read -r want path; do
            if [ -e "$out/data.dir/1bit-llama/$want" ]; then continue; fi
            if [ -e "$root$path" ]; then continue; fi
            case "$path" in
                */rocm_sysdeps/*|*/_rocm_sdk_core/*|"$(dirname "$hsa_src")"/*)
                    cp -L "$path" "$out/data.dir/1bit-llama/$want"; n=$((n + 1)) ;;
                *)  # a build-machine library outside the ROCm tree: the same rule as for llama-server above
                    if [ -n "$pkg_lib" ] && [ -e "$pkg_lib/$want" ]; then cp -L "$pkg_lib/$want" "$out/data.dir/1bit-llama/$want"
                    else cp -L "$path" "$out/data.dir/1bit-llama/$want"; fi
                    n=$((n + 1)) ;;
            esac
        done < "$out/1bit-llama-hsa-needs.txt"
        rm -f "$out/1bit-llama-hsa-needs.txt"
        echo "   + libhsa-runtime64.so.1 (from $hsa_src) with $n libraries it resolves"
    else
        echo "no HSA runtime to ship: neither ONEBIT_HRX_LIBHSA of this build nor Lemonade's llamacpp-hrx package has libhsa-runtime64.so.1"
        exit 1
    fi
    for f in "$out/data.dir/1bit-llama"/*; do relocate "$f"; done
    # a build that cannot resolve its own llama-server or a backend is not worth shipping: say what is missing
    # the same pipefail trap the other way round: `ldd | grep -q` can report success-of-ldd-killed-by-SIGPIPE
    # as "nothing missing"; the ldd output is captured first and grep reads it from a variable
    for f in "$out/data.dir/1bit-llama/llama-server" "$out/data.dir/1bit-llama"/lib*.so*; do
        [ -L "$f" ] && continue
        # ldd -r: data AND function relocations, so an UNRESOLVED SYMBOL fails here too. A shared library
        # links fine with one (the Hyperloom harness on 26 Oct: a stale object kept an old mangled name,
        # the .so exported the new one and carried the old as undefined, every binary died at dlopen).
        lddout=$(ldd -r "$f" 2>&1 || true)
        if printf '%s\n' "$lddout" | grep -ciE "not found|undefined symbol|symbol .* not defined" | grep -qv '^0$'; then
            echo "$(basename "$f") on the data partition does not load (missing library or unresolved symbol):"
            printf '%s\n' "$lddout" | grep -iE "not found|undefined symbol|symbol .* not defined" | head -n 10
            exit 1
        fi
    done
}
if [ -x "$hrx/llama-server" ]; then
    llama_to_data "$hrx/llama-server" "$hrx"
    # TheRock's HSA runtime: the distro's rejects gfx1151's PM4-emulation probe (docs/hrx.md). Taken from
    # the Lemonade package that is already on the stick - the build machine's /opt/rocm-therock path does
    # not exist there - and left where that package keeps it, beside the sibling libraries it needs.
    # (globs, not `ls | head`: under set -e -o pipefail an unmatched glob piped through head exits 2 silently)
    hsa_pkg=""
    for f in "$out/data.dir"/1bit-llama/libhsa-runtime64.so.1 "$out/data.dir"/lemonade/cache/bin/llamacpp-hrx/*/lib/libhsa-runtime64.so.1; do
        if [ -e "$f" ]; then hsa_pkg=$f; break; fi
    done
    [ -n "$hsa_pkg" ] ||
        { echo "no libhsa-runtime64 beside the engine's llama-server nor in Lemonade's llamacpp-hrx package"; exit 1; }
    echo "   HRX llama-server -> data partition /1bit-llama ($(du -sh "$out/data.dir/1bit-llama" | cut -f1), $(ls "$out/data.dir/1bit-llama" | wc -l) files)"
    echo "   HSA runtime (on the stick): ${hsa_pkg#"$out/data.dir"}"
elif [ -n "${LLAMA_SERVER:-}" ]; then
    # test images only: a CPU llama-server, found on PATH by a 1bit built without HRX
    ls=$(realpath "$LLAMA_SERVER")
    llama_to_data "$ls" "$(dirname "$ls")"
    echo "   CPU llama-server -> data partition /1bit-llama ($ls): a test image, no HRX"
else
    echo "no HRX llama-server in $build (build with -DONEBIT_HRX=ON; LLAMA_SERVER=<path> for a CPU-only test image)"; exit 1
fi
mkfs.ext4 -q -L 1BIT-DATA -U "$datauuid" -d "$out/data.dir" "$out/data.part" $((data_mb))M
img=$out/1bit-os.img; rm -f "$img"
truncate -s $(( (efi_mb + data_mb + 2) * 1048576 )) "$img"
printf 'label: gpt\nstart=2048, size=%s, type=U, name="EFI"\ntype=L, name="1BIT-DATA"\n' $((efi_mb * 2048)) | sfdisk -q "$img"
dd if="$out/efi.part" of="$img" bs=1M seek=1 conv=notrunc status=none
dd if="$out/data.part" of="$img" bs=1M seek=$((efi_mb + 1)) conv=notrunc status=none
rm -f "$out/efi.part" "$out/data.part"
ls -la "$out"/1bit-os.efi "$out"/1bit-os.img "$out"/initramfs.img
echo "write it:  sudo dd if=$img of=/dev/sdX bs=4M conv=fsync   (then grow 1BIT-DATA to fill the stick)"
