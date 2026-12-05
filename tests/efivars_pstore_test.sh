#!/bin/sh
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
#
# tests/efivars_pstore_test.sh - the crash store loads on every boot path (owner, 4 Dec: "the OS better get logs
# installed"). /etc/init.d/03onboard-efivars used to `exit 0` when efivarfs was already mounted; efi_pstore (a module on
# 7.4.0-rc4-1bit with no autoload this image runs) is now loaded AFTER that check, so both paths must reach it. The
# script runs as shipped except that /sys/firmware/efi points at a temp dir (a CI container may have no EFI) and grep,
# modprobe and mount are recording stubs on PATH. It runs under an absolute /bin/sh: `busybox sh` prefers its own
# applets (sh, grep, modprobe, mount) over PATH, which would bypass the stubs. Plus the lockup sysctls: a hard lockup panics, a soft lockup logs only, the NMI watchdog on, and
# kernel.panic = 10 (a panic records, then the box reboots 10 s later; owner, 5 Dec, D4).
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
S=$here/os/v3/puppy/embed/etc/init.d/03onboard-efivars
C=$here/os/v3/puppy/embed/etc/sysctl.d/61-1bit-lockup-panic.conf
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fails=0; ok() { echo "ok   $1"; }; bad() { echo "FAIL $1"; fails=$((fails + 1)); }
mkdir -p "$T/efi" "$T/bin"
sed "s#/sys/firmware/efi#$T/efi#g" "$S" > "$T/03onboard-efivars"
# stubs: record the call; grep answers the efivars-mounted question from $MOUNTED, modprobe from $MODPROBE_RC
printf '#!/bin/sh\necho "modprobe $*" >> %s/calls; exit ${MODPROBE_RC:-0}\n' "$T" > "$T/bin/modprobe"
printf '#!/bin/sh\necho "mount $*" >> %s/calls; exit 0\n' "$T" > "$T/bin/mount"
printf '#!/bin/sh\ncase "$*" in *efivars*) exit ${MOUNTED:-1} ;; esac\nexec /bin/grep "$@"\n' > "$T/bin/grep"
chmod +x "$T/bin/"*
run() { : > "$T/calls"; PATH="$T/bin:$PATH" MOUNTED=$1 MODPROBE_RC=${2:-0} /bin/sh "$T/03onboard-efivars" > "$T/out" 2> "$T/err"; echo $?; }

rc=$(run 1)   # efivarfs not mounted yet: mount it, then load the crash store
[ "$rc" = 0 ] && grep -qx 'mount -t efivarfs efivarfs '"$T"'/efi/efivars' "$T/calls" &&
    grep -qx 'modprobe efi_pstore' "$T/calls" && ok "not mounted: efivarfs mounted AND efi_pstore loaded" ||
    bad "not mounted: calls were $(tr '\n' ';' < "$T/calls")"
rc=$(run 0)   # already mounted (the old early exit): no second mount, efi_pstore still loaded
[ "$rc" = 0 ] && ! grep -q '^mount ' "$T/calls" && grep -qx 'modprobe efi_pstore' "$T/calls" &&
    ok "already mounted: no remount, efi_pstore still loaded" ||
    bad "already mounted: calls were $(tr '\n' ';' < "$T/calls")"
rc=$(run 0 1)   # the module cannot load: said on stderr, never fails the boot
[ "$rc" = 0 ] && grep -q 'could not load efi_pstore' "$T/err" && ok "efi_pstore missing: reported, boot not failed" ||
    bad "efi_pstore missing: rc=$rc err=$(cat "$T/err")"
rm -rf "$T/efi"; rc=$(run 1)   # an EFI-less boot: nothing to do
[ "$rc" = 0 ] && [ ! -s "$T/calls" ] && ok "no EFI: no mount, no module" || bad "no EFI: calls were $(tr '\n' ';' < "$T/calls")"

val() { awk -F= -v k="$1" '{ gsub(/[ \t]/, "") } $1 == k { print $2 }' "$C"; }
[ "$(val kernel.softlockup_panic)" = 0 ] && [ "$(val kernel.hardlockup_panic)" = 1 ] && [ "$(val kernel.nmi_watchdog)" = 1 ] &&
    ok "lockup sysctls: hard lockup panics, soft lockup logs only, NMI watchdog on" || bad "lockup sysctls: $(grep -v '^#' "$C" | tr '\n' ';')"
[ "$(val kernel.panic)" = 10 ] && ok "kernel.panic = 10: a panic records, then the box reboots after 10 s" ||
    bad "kernel.panic is '$(val kernel.panic)', not 10 (owner, 5 Dec: a lockup reboots the box)"

[ "$fails" = 0 ] && { echo "efivars_pstore: ok"; exit 0; }
echo "efivars_pstore: $fails FAILED"; exit 1
