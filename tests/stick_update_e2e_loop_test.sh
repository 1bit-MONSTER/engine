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
# limitations under the License.
#
# engine#3909 end to end on loop disks: the REAL 1bit-stick-update and `1bit-update --target-data`, run as the release
# stick runs them, against an installed-system disk. Two loop disks: the "stick" (1BIT-DATA without .installed, its
# /1bit set with SHA256SUMS and cmdline, mounted as /data the way the stick's 05onboard-data mounts it) and the
# "install" (ESP 1BIT-OS with the image's four-entry grub.cfg, 1BIT-DATA with .installed, /1bit = the older release and
# the save layer /1bit/upup64rsave with a marker). What is checked is the disks afterwards, not the scripts' words:
#
#   * --plan (the dry run) writes NOTHING: the install's image file is byte-identical before and after;
#   * the stick's own data partition is refused by name; two installs are refused; a submenu in grub.cfg is refused;
#   * the update: /1bit-alt holds the stick's set byte for byte, links ../1bit/upup64rsave, GRUB's default is the new
#     /1bit-alt headless entry, the default it left is recorded, /1bit and the save layer are untouched, the stick's
#     /data is untouched, and with no firmware entry it says to remove the stick;
#   * strixhalo's shape next: a custom chainloader entry appended, default on /1bit-alt: the second update writes /1bit
#     (the slot holding the save layer, left in place), the default goes to /1bit's entry, the custom entry is kept;
#   * `1bit-update --rollback` from the install (booted /1bit) puts the default back on the RECORDED /1bit-alt index.
#
# It runs in a private mount namespace (unshare -m): /data, /proc/cmdline and /var/log are its own. Root, loop devices,
# mksquashfs/unsquashfs, sfdisk, mkfs.vfat/mkfs.ext4, blkid and lsblk are needed; without them it returns 77.
#
# usage: tests/stick_update_e2e_loop_test.sh      (as root)
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
bin=$here/os/v3/puppy/embed/usr/local/bin
skip() { echo "SKIP stick_update_e2e_loop: $*"; exit 77; }
[ "$(id -u)" = 0 ] || skip "needs root (loop devices, mounts, a private mount namespace)"
for t in losetup unshare mksquashfs unsquashfs sfdisk mkfs.vfat mkfs.ext4 blkid lsblk mount sha256sum python3; do
    command -v "$t" > /dev/null 2>&1 || skip "needs $t"
done
# engine#3939: the guard reads the namespace this process is in, not an inherited ONEBIT_E2E_NS (tests/e2e_ns.sh).
. "$here/tests/e2e_ns.sh"
e2e_require_private_mntns "$@"

w=$(mktemp -d "${ONEBIT_E2E_TMP:-/var/tmp}/stick-e2e.XXXXXX") || exit 1
loops=
cleanup() {
    for m in $(awk -v w="$w" 'index($2, w) == 1 || $2 == "/data" || $2 == "/var/log" || $2 == "/proc/cmdline" { print $2 }' /proc/mounts | sort -r); do
        umount -l "$m" 2> /dev/null; done
    for m in $(awk '$2 ~ /1bit-update-target|1bit-update-tesp|1bit-stick-find/ { print $2 }' /proc/mounts); do umount -l "$m" 2> /dev/null; done
    for l in $loops; do losetup -d "$l" 2> /dev/null; done
    rm -rf "$w"
}
trap cleanup EXIT
bad=0
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; bad=$((bad + 1)); fi; }
mkdir -p /var/log && mount -t tmpfs tmpfs /var/log

# engine#3914: a throwaway release key for this run (never the real one). The installed disk's SFS carries its public
# key, the stick's set is signed with the matching seed, and the updater checks one against the other.
python3 -I -c 'import os, sys; open(sys.argv[1], "w").write(os.urandom(32).hex() + "\n")' "$w/key.seed" || exit 1
python3 -I "$here/tools/release_sign.py" pubkey "$w/key.seed" > "$w/key.pub" || exit 1
sign_set() { python3 -I "$here/tools/release_sign.py" sign "$1/SHA256SUMS" --key "$w/key.seed" --key-id test-v1 --domain stick-set --out "$1/SHA256SUMS.sig"; }
# the image ships the verifier at /usr/lib/1bit/release_sign.py; this machine has the repo
export ONEBIT_UPDATE_VERIFIER="$here/tools/release_sign.py"

# ── two releases ────────────────────────────────────────────────────────────────────────────────────────────────
rel() {  # <dir> <tag>
    mkdir -p "$1/etc/1bit" "$1/etc/init.d" && echo "payload=lemonade-onebit-$2" > "$1/etc/1bit/release-identity"
    cp "$here/os/v3/puppy/embed/etc/1bit/release-owned" "$1/etc/1bit/release-owned"
    cp "$w/key.pub" "$1/etc/1bit/release-pub"
    echo "release default of $2" > "$1/etc/init.d/05onboard-data"   # a release-owned code file (the move pass's target)
    mksquashfs "$1" "$1.sfs" -noappend -no-progress -all-root > /dev/null || exit 1
}
rel "$w/old" v2026.49
rel "$w/new" v2026.50
set_of() {  # <dir> <sfs> <tag> [unsigned]
    mkdir -p "$1"; cp "$2" "$1/puppy_test.sfs"
    echo "kernel of $3" > "$1/vmlinuz"; echo "initrd of $3" > "$1/initrd.gz"
    echo "linux /1bit/vmlinuz pmedia=usbhd pupsfs=UUID=stick 1bit.data=UUID=stick psubdir=1bit log_buf_len=32M pfix=copy,nox console=ttyS0,115200 console=tty0" > "$1/cmdline"
    ( cd "$1" && sha256sum vmlinuz initrd.gz ./puppy_test.sfs cmdline > SHA256SUMS )
    [ -n "${4:-}" ] || sign_set "$1" > /dev/null || exit 1
}

attach() {  # <img>: sets dev
    dev=$(losetup -f --show -P "$1") || exit 1
    loops="$loops $dev"
    for i in 1 2 3 4 5 6 7 8 9 10; do [ -b "${dev}p2" ] && break; sleep 0.2; done
}
gpt() { truncate -s 640M "$1"; printf 'label: gpt\nsize=32M, type=U, name="ESP"\ntype=L, name="1BIT-DATA"\n' | sfdisk -q "$1" > /dev/null || exit 1; }

# the stick: no .installed, /1bit = the new release
gpt "$w/stick.img"; attach "$w/stick.img"; stick=$dev
mkfs.vfat -n 1BIT-STICK "${stick}p1" > /dev/null; mkfs.ext4 -q -F -L 1BIT-DATA "${stick}p2" || exit 1
mkdir -p /data && mount "${stick}p2" /data || exit 1
set_of /data/1bit "$w/new.sfs" v2026.50
sync

# the install: /1bit = the older release, the save layer with a marker, the image's four-entry menu
install_disk() {  # <img>: sets dev
    gpt "$1"; attach "$1"
    mkfs.vfat -n 1BIT-OS "${dev}p1" > /dev/null; mkfs.ext4 -q -F -L 1BIT-DATA "${dev}p2" || exit 1
    mkdir -p "$w/e" "$w/d"
    mount "${dev}p1" "$w/e" && mkdir -p "$w/e/EFI/BOOT" && cat > "$w/e/EFI/BOOT/grub.cfg" <<'EOF'
set timeout=3
set default=0
menuentry "1bit OS (headless console)" {
    linux /1bit/vmlinuz pmedia=atahd pupsfs=UUID=inst 1bit.data=UUID=inst psubdir=1bit log_buf_len=32M pfix=nocopy,nox console=ttyS0,115200 console=tty0
    initrd /1bit/initrd.gz
}
menuentry "1bit OS (desktop, JWM)" {
    linux /1bit/vmlinuz pmedia=atahd pupsfs=UUID=inst 1bit.data=UUID=inst psubdir=1bit log_buf_len=32M pfix=nocopy console=ttyS0,115200 console=tty0
    initrd /1bit/initrd.gz
}
menuentry "1bit OS - install to a disk (1bit.installer=1)" {
    linux /1bit/vmlinuz pmedia=atahd pupsfs=UUID=inst 1bit.data=UUID=inst psubdir=1bit log_buf_len=32M pfix=nocopy,nox console=ttyS0,115200 console=tty0 1bit.installer=1
    initrd /1bit/initrd.gz
}
menuentry "1bit OS - serial root shell (1bit.serial=1)" {
    linux /1bit/vmlinuz pmedia=atahd pupsfs=UUID=inst 1bit.data=UUID=inst psubdir=1bit log_buf_len=32M pfix=nocopy,nox console=ttyS0,115200 console=tty0 1bit.serial=1
    initrd /1bit/initrd.gz
}
EOF
    umount "$w/e"
    mount "${dev}p2" "$w/d" || exit 1
    touch "$w/d/.installed"
    set_of "$w/d/1bit" "$w/old.sfs" v2026.49
    mkdir -p "$w/d/1bit/upup64rsave/upper/root" "$w/d/1bit/upup64rsave/work" \
             "$w/d/1bit/upup64rsave/upper/etc/init.d" "$w/d/1bit/upup64rsave/upper/etc/udev/rules.d"
    echo 3909-pre > "$w/d/1bit/upup64rsave/upper/root/marker"
    echo "hand edit of 05onboard-data" > "$w/d/1bit/upup64rsave/upper/etc/init.d/05onboard-data"
    echo "the machine's own udev rule" > "$w/d/1bit/upup64rsave/upper/etc/udev/rules.d/99-1bit-kfd-render.rules"
    umount "$w/d"; sync
}
install_disk "$w/inst.img"; inst=$dev
install_disk "$w/inst2.img"; inst2=$dev

su_run() { scan=$1; shift; ONEBIT_UPDATE_BIN="$bin/1bit-update" ONEBIT_STICK_SCAN="$scan" sh "$bin/1bit-stick-update" "$@"; }
stick_sum() { (cd /data && find . -type f | sort | xargs sha256sum) | sha256sum; }
stick0=$(stick_sum)

# ── refusals, and a plan that writes nothing ────────────────────────────────────────────────────────────────────
out=$(su_run "${stick}p2 ${inst}p2 ${inst2}p2" --plan 2>&1); rc=$?
[ "$rc" = 2 ] && printf '%s' "$out" | grep -q "2 installed 1bit OS systems"; check $? "two installs: refused, it does not pick one (rc $rc)"
out=$(su_run "${stick}p2" --plan 2>&1); rc=$?
[ "$rc" = 2 ] && printf '%s' "$out" | grep -q "no installed 1bit OS"; check $? "no install on another disk: refused (rc $rc)"
out=$(sh "$bin/1bit-update" --target-data "${stick}p2" --dry-run /data/1bit 2>&1); rc=$?
[ "$rc" = 2 ] && printf '%s' "$out" | grep -q "the disk this system booted from"; check $? "the stick's own data partition named directly: refused (rc $rc)"
sync; before=$(sha256sum < "$w/inst.img")
out=$(su_run "${stick}p2 ${inst}p2" --plan 2>&1); rc=$?
echo "$out" | sed 's/^/     /'
sync; after=$(sha256sum < "$w/inst.img")
[ "$rc" = 0 ] && printf '%s' "$out" | grep -q "GRUB boots /1bit by default, so /1bit-alt is written" &&
    printf '%s' "$out" | grep -q "release: v2026.50 over the installed v2026.49" &&
    printf '%s' "$out" | grep -q "the release key the installed system trusts"
check $? "--plan: the disk, both releases, the slot it writes and the trust line (rc $rc)"
printf '%s' "$out" | grep -q "^  save layer moves, checked against the new release's etc/1bit/release-owned" &&
    printf '%s' "$out" | grep -q "^  would move /etc/init.d/05onboard-data (file) out of the save layer" &&
    printf '%s' "$out" | grep -q "^  would leave /etc/udev/rules.d/99-1bit-kfd-render.rules in place"
check $? "--plan lists the save-layer move pass's decisions: the release copy would move, the local addition stays"
[ "$before" = "$after" ]; check $? "--plan wrote nothing: the install's disk image is byte-identical (ro,noload mounts, ESP read-only)"
# engine#3914: the set's signature, checked by the INSTALLED system's key before a byte is written. An unsigned set
# (an image cut without the release key, a hand-made stick) is refused; --allow-unsigned is the dev-stick way through.
mkdir -p "$w/unsigned" && cp -r /data/1bit/. "$w/unsigned/" && rm -f "$w/unsigned/SHA256SUMS.sig"
out=$(sh "$bin/1bit-update" --target-data "${inst}p2" --dry-run "$w/unsigned" 2>&1); rc=$?
[ "$rc" = 2 ] && printf '%s' "$out" | grep -q "carries no SHA256SUMS.sig"
check $? "an unsigned set: refused before anything is written, and says why (rc $rc)"
out=$(sh "$bin/1bit-update" --target-data "${inst}p2" --dry-run --allow-unsigned "$w/unsigned" 2>&1); rc=$?
[ "$rc" = 0 ] && printf '%s' "$out" | grep -q "^signature: unsigned - the set carries no SHA256SUMS.sig"
check $? "--allow-unsigned: the plan passes and says the set is unsigned (rc $rc)"
# and a set signed by ANOTHER key does not get through even with --allow-unsigned (only absence is waived)
cp -r "$w/unsigned" "$w/foreign" && python3 -I -c 'import os, sys; open(sys.argv[1], "w").write(os.urandom(32).hex() + "\n")' "$w/evil.seed" &&
python3 -I "$here/tools/release_sign.py" sign "$w/foreign/SHA256SUMS" --key "$w/evil.seed" --key-id evil --domain stick-set > /dev/null 2>&1
out=$(sh "$bin/1bit-update" --target-data "${inst}p2" --dry-run --allow-unsigned "$w/foreign" 2>&1); rc=$?
[ "$rc" = 2 ] && printf '%s' "$out" | grep -q "does not verify with the installed system's release key"
check $? "a set signed by another key: refused even with --allow-unsigned (rc $rc)"
# engine#3914 review: /1bit/cmdline is IN SHA256SUMS and so under the signature, because the update writes those
# parameters into the INSTALLED machine's default entry. A line changed after signing is refused - and the row runs
# WITHOUT --dry-run, so "nothing is written" is the claim about a real run, not about the dry one.
mkdir -p "$w/tampered" && cp -r /data/1bit/. "$w/tampered/" &&
    echo "pmedia=usbhd pupsfs=UUID=stick 1bit.data=UUID=stick psubdir=1bit log_buf_len=32M pfix=copy,nox console=tty0 init=/bin/sh module.sig_enforce=0" > "$w/tampered/cmdline"
out=$(sh "$bin/1bit-update" --target-data "${inst2}p2" "$w/tampered" 2>&1); rc=$?
[ "$rc" = 2 ] && printf '%s' "$out" | grep -q "cmdline does not match SHA256SUMS"
check $? "a cmdline changed after signing: refused (rc $rc)"
# the reviewer's point: a REAL refused run wrote no slot (mkdir used to run before the check). The image's bytes are not
# compared - reading the target's ESP mounts it rw, so its journal may settle; the slot is what "written" means.
mount -o ro,noload "${inst2}p2" "$w/d"; [ ! -e "$w/d/1bit-alt" ]
check $? "  ...and no /1bit-alt is created on the target: nothing was written"
umount "$w/d"
# a set cut BEFORE this carries no cmdline line and still updates (the v2026.50 stick in the field)
mkdir -p "$w/pre" && cp -r /data/1bit/. "$w/pre/" &&
    ( cd "$w/pre" && awk '$0 !~ /cmdline$/' SHA256SUMS > SHA256SUMS.new && mv SHA256SUMS.new SHA256SUMS ) && sign_set "$w/pre"
out=$(sh "$bin/1bit-update" --target-data "${inst2}p2" --dry-run "$w/pre" 2>&1); rc=$?
[ "$rc" = 0 ] && printf '%s' "$out" | grep -q "DRY RUN"
check $? "a set cut before the cmdline line: still updates, there is no hash to check (rc $rc)"
# a submenu in the install's grub.cfg
mount "${inst}p1" "$w/e" && cp "$w/e/EFI/BOOT/grub.cfg" "$w/grub.keep" &&
    printf 'submenu "more" {\n  menuentry "x" {\n    linux /x/vmlinuz psubdir=1bit\n  }\n}\n' >> "$w/e/EFI/BOOT/grub.cfg"; umount "$w/e"
out=$(su_run "${stick}p2 ${inst}p2" --plan 2>&1); rc=$?
[ "$rc" = 2 ] && printf '%s' "$out" | grep -q "submenu"; check $? "a submenu in the install's grub.cfg: refused (rc $rc)"
mount "${inst}p1" "$w/e" && cp "$w/grub.keep" "$w/e/EFI/BOOT/grub.cfg"; umount "$w/e"
# an answer that is not "update"
out=$(printf 'yes\n' | su_run "${stick}p2 ${inst}p2" --no-reboot 2>&1); rc=$?
mount -o ro,noload "${inst}p2" "$w/d"; [ "$rc" = 1 ] && [ ! -e "$w/d/1bit-alt" ]; check $? "a typed 'yes' is not 'update': nothing written (rc $rc)"; umount "$w/d"

# ── the update ──────────────────────────────────────────────────────────────────────────────────────────────────
out=$(printf 'update\n' | su_run "${stick}p2 ${inst}p2" --no-reboot 2>&1); rc=$?
echo "$out" | sed 's/^/     /' | tail -25
[ "$rc" = 0 ] && printf '%s' "$out" | grep -q "UPDATED"; check $? "typed 'update': the update ran (rc $rc)"
printf '%s' "$out" | grep -q "REMOVE THE STICK"; check $? "no firmware entry for the install: it says to remove the stick and does not reboot"
mount -o ro,noload "${inst}p2" "$w/d"; mount -o ro "${inst}p1" "$w/e"
r=0; for f in vmlinuz initrd.gz puppy_test.sfs cmdline; do cmp -s "/data/1bit/$f" "$w/d/1bit-alt/$f" || r=1; done
check $r "/1bit-alt holds the stick's set byte for byte (the boot line too)"
[ "$(readlink "$w/d/1bit-alt/upup64rsave")" = ../1bit/upup64rsave ]; check $? "/1bit-alt reaches the save layer through ../1bit/upup64rsave"
[ "$(cat "$w/d/1bit/vmlinuz")" = "kernel of v2026.49" ] && [ "$(cat "$w/d/1bit/upup64rsave/upper/root/marker")" = 3909-pre ]
check $? "/1bit (the old release, the rollback) and the save layer are untouched"
[ ! -e "$w/d/1bit/upup64rsave/upper/etc/init.d/05onboard-data" ] &&
    [ "$(cat "$w/d/1bit/upup64rsave/upper/etc/udev/rules.d/99-1bit-kfd-render.rules")" = "the machine's own udev rule" ] &&
    printf '%s' "$out" | grep -q "moved /etc/init.d/05onboard-data (file) out of the save layer"
check $? "the update moved the save layer's copy of the release file out, and left the local addition in place"
l4=$(awk 'BEGIN{n=0;i=0} /^[[:space:]]*menuentry/{i=n;n++} /^[[:space:]]*linux / && i==4' "$w/e/EFI/BOOT/grub.cfg")
echo "     entry 4: $l4"
[ "$(sed -n 's/^set default=//p' "$w/e/EFI/BOOT/grub.cfg")" = 4 ] && printf '%s' "$l4" | grep -q "psubdir=1bit-alt" &&
    printf '%s' "$l4" | grep -q "pfix=nocopy" && ! printf '%s' "$l4" | grep -q "pfix=copy"
check $? "GRUB's default is entry 4, /1bit-alt's headless entry, with the new release's line made nocopy"
awk 'BEGIN{n=0;i=0} /^[[:space:]]*menuentry/{i=n;n++} /^[[:space:]]*linux / && i==4' "$w/e/EFI/BOOT/grub.cfg" | grep -q "pupsfs=UUID=inst 1bit.data=UUID=inst"
check $? "...and keeps the INSTALL's data-partition pin, not the stick's"
[ "$(cat "$w/d/.1bit-update-prev-default")" = "1bit 0" ]; check $? "the default it left is recorded (1bit 0)"
umount "$w/d" "$w/e"
[ "$(stick_sum)" = "$stick0" ]; check $? "the stick's own /data is untouched"

# ── strixhalo's shape: a custom entry, default on /1bit-alt; the second update writes /1bit ────────────────────────
# ...and the install was left booting /1bit-alt's SERIAL entry (5), not its first headless one (4): the rollback below
# must come back to 5, which the slot rule alone would not (it gives 4)
mount "${inst}p1" "$w/e" && printf 'menuentry "custom (not 1bit)" {\n    chainloader /EFI/other/grubx64.efi\n}\n' >> "$w/e/EFI/BOOT/grub.cfg" &&
    sed -i 's/^set default=.*/set default=5/' "$w/e/EFI/BOOT/grub.cfg"; umount "$w/e"
out=$(printf 'update\n' | su_run "${stick}p2 ${inst}p2" --no-reboot 2>&1); rc=$?
echo "$out" | grep -E "GRUB boots|left in place|REFUSED|FAILED" | sed 's/^/     /'
[ "$rc" = 0 ] && printf '%s' "$out" | grep -q "GRUB boots /1bit-alt by default, so /1bit is written" &&
    printf '%s' "$out" | grep -q "left in place, no link needed"
check $? "default on /1bit-alt with a custom entry: /1bit is written around the machine's own layer (rc $rc)"
mount -o ro,noload "${inst}p2" "$w/d"; mount -o ro "${inst}p1" "$w/e"
[ "$(sed -n 's/^set default=//p' "$w/e/EFI/BOOT/grub.cfg")" = 0 ] && grep -q 'custom (not 1bit)' "$w/e/EFI/BOOT/grub.cfg" &&
    [ "$(cat "$w/d/1bit/vmlinuz")" = "kernel of v2026.50" ] && [ -d "$w/d/1bit/upup64rsave" ] && [ ! -L "$w/d/1bit/upup64rsave" ]
check $? "default now /1bit's entry 0, the custom entry kept, /1bit runs the new release, the layer still a real dir"
[ "$(cat "$w/d/.1bit-update-prev-default")" = "1bit-alt 5" ]; check $? "the default it left is recorded (1bit-alt 5, the serial entry)"
umount "$w/d" "$w/e"

# engine#3939: the fixture's /proc/cmdline must really be mounted; outside the private namespace the bind lands on the
# host's file and the updater would run against this machine's own /data. <slot>: what the fixture says it booted.
cmdline_is() {
    grep -q "^BOOT_IMAGE=$1/" /proc/cmdline 2>/dev/null && return 0
    umount /proc/cmdline 2>/dev/null
    echo "FAIL /proc/cmdline is not the fixture (BOOT_IMAGE=$1/): refusing to run the updater here" >&2
    return 1
}

# ── --rollback from the install itself (booted /1bit): the default goes back to the RECORDED index ───────────────
umount /data && mount "${inst}p2" /data || exit 1
echo "BOOT_IMAGE=/1bit/vmlinuz psubdir=1bit" > "$w/cmdline" && mount --bind "$w/cmdline" /proc/cmdline
cmdline_is /1bit || exit 1
out=$(sh "$bin/1bit-update" --rollback 2>&1); rc=$?
umount /proc/cmdline
echo "$out" | tail -1 | sed 's/^/     /'
mount -o ro "${inst}p1" "$w/e"
[ "$rc" = 0 ] && [ "$(sed -n 's/^set default=//p' "$w/e/EFI/BOOT/grub.cfg")" = 5 ]; check $? "--rollback puts the default back on the RECORDED /1bit-alt entry, 5 - not the slot rule's 4 (rc $rc)"
[ "$(cat /data/1bit/upup64rsave/upper/etc/init.d/05onboard-data 2> /dev/null)" = "hand edit of 05onboard-data" ]
check $? "--rollback put the shadowed copy of the release file back into the save layer"
umount "$w/e"
# a stale or edited record naming the stick-updater/installer entry (psubdir=1bit too) is ignored: the slot rule applies
umount /data; mount "${inst}p2" /data
echo "1bit 2" > /data/.1bit-update-prev-default
echo "BOOT_IMAGE=/1bit-alt/vmlinuz psubdir=1bit-alt" > "$w/cmdline" && mount --bind "$w/cmdline" /proc/cmdline
cmdline_is /1bit-alt || exit 1
out=$(sh "$bin/1bit-update" --rollback 2>&1); rc=$?
umount /proc/cmdline
mount -o ro "${inst}p1" "$w/e"
[ "$rc" = 0 ] && [ "$(sed -n 's/^set default=//p' "$w/e/EFI/BOOT/grub.cfg")" = 0 ] && printf '%s' "$out" | grep -q "ignored"
check $? "a record of entry 2 (install to a disk, psubdir=1bit) is ignored, said, and /1bit's headless 0 is used (rc $rc)"
umount "$w/e"

[ "$bad" = 0 ] && echo "stick_update_e2e_loop: ok" || echo "stick_update_e2e_loop: $bad FAILED"
[ "$bad" = 0 ]
