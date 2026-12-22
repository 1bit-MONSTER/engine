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
# engine#3342: a save layer's copy of a RELEASE file keeps the old code over every later release (v2026.48 kept c35's
# hand-edited 05onboard-data). 1bit-update's shadow_* functions, sourced with ONEBIT_UPDATE_LIB=1, run on a fake upper
# dir and a fake release tree laid out like the c35 -> v2026.48 machine: they must find the release code, leave the
# machine's state alone, and move the code OUT of the overlay. Also: every code file the image ships from
# os/v3/puppy/embed is on etc/1bit/release-owned, so a new script cannot be added without the list knowing it.
# No root, no overlay, no device. (A whiteout is a 0/0 character device, which only root can make; it is not built here.
# An opaque directory is a trusted.* attribute, which only root can set: the test stands in for the read and the clear.)
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
script=$here/os/v3/puppy/embed/usr/local/bin/1bit-update
owned=$here/os/v3/puppy/embed/etc/1bit/release-owned
t=$(mktemp -d) || exit 1
bad=0
trap 'rm -rf "${t:?}"' EXIT
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; bad=$((bad + 1)); fi; }
ONEBIT_UPDATE_LIB=1 . "$script"
check $? "1bit-update sources as a library (ONEBIT_UPDATE_LIB=1)"
# the file rows below run with "attribute tools present, nothing opaque", whatever this runner has installed; the opaque
# rows further down stand in for both (only root can set trusted.* attributes)
shadow_have_attr_tools() { return 0; }
shadow_is_opaque() { return 1; }

pats=$(owned_pats "$owned")
printf '%s\n' "$pats" | grep -qx 'etc/init.d/\[0-9\]\[0-9\]onboard-\*' && ! printf '%s\n' "$pats" | grep -q '#'
check $? "owned_pats reads the shipped list: patterns kept, comments dropped"

# the machine: an upper dir with release code and machine state, and the new release's tree
U=$t/save/upper B=$t/release
mk() { mkdir -p "$(dirname "$1")"; printf '%s\n' "$2" > "$1"; }
mk "$B/etc/init.d/05onboard-data" "new 05onboard-data (makes /data/npm-global)"
mk "$U/etc/init.d/05onboard-data" "c35 05onboard-data, hand-edited"
mk "$B/etc/rc.d/rc.shutdown" "rc.shutdown with the watcher hook"
mk "$U/etc/rc.d/rc.shutdown" "rc.shutdown with the watcher hook"
mk "$U/usr/local/bin/1bit-retired" "a tool the new release dropped"
mkdir -p "$B/usr/local/lib/nodejs/bin" "$U/usr/local/lib/nodejs/bin"
ln -s ../lib/node_modules/npm/bin/npm-cli.js "$B/usr/local/lib/nodejs/bin/npm"
ln -s ../lib/node_modules/npm/bin/npm-cli.js "$U/usr/local/lib/nodejs/bin/npm"
for f in etc/passwd etc/shadow etc/sudoers etc/connman/main.conf etc/hosts.allow etc/keymap etc/1bit/lemond.conf \
         etc/rc.d/rc.local etc/init.d/30herdr root/.ssh/authorized_keys etc/hostname; do
    mk "$U/$f" "machine state: $f"; mk "$B/$f" "release default: $f"
done
( cd "$U" && find . -type f -o -type l ) | sort > "$t/before"

shadow_scan "$U" "$pats" > "$t/scan"
cat "$t/scan"
[ "$(cut -f2 "$t/scan" | tr '\n' ' ')" = \
  "etc/init.d/05onboard-data etc/rc.d/rc.shutdown usr/local/bin/1bit-retired usr/local/lib/nodejs/bin/npm " ]
check $? "shadow_scan names exactly the four release-owned entries, none of the machine's state"
grep -qx "link	usr/local/lib/nodejs/bin/npm" "$t/scan" && grep -qx "file	etc/init.d/05onboard-data" "$t/scan"
check $? "a symlink is reported as a link, a regular file as a file"

[ "$(shadow_kind "$B" etc/init.d/05onboard-data "$U")" = differs ] &&
    [ "$(shadow_kind "$B" etc/rc.d/rc.shutdown "$U")" = identical ] &&
    [ "$(shadow_kind "$B" usr/local/bin/1bit-retired "$U")" = "not in the release" ] &&
    [ "$(shadow_kind "$B" usr/local/lib/nodejs/bin/npm "$U")" = identical ]
check $? "shadow_kind: the hand edit differs, the hook copy is identical, the dropped tool is not in the release"

D=$t/save/1bit-shadowed/v2026.49-test
shadow_move "$U" "$pats" "$D" > "$t/moved"; rc=$?
cat "$t/moved"
check $rc "shadow_move returns 0 when every entry moved"
[ -z "$(shadow_scan "$U" "$pats")" ]; check $? "after the move no release-owned path is left in the upper dir"
[ "$(cat "$D/etc/init.d/05onboard-data")" = "c35 05onboard-data, hand-edited" ] && [ -L "$D/usr/local/lib/nodejs/bin/npm" ]
check $? "the moved copies keep their bytes (the hand edit can still be read) and a link stays a link"
case $D in "$U"/*) inside=0 ;; *) inside=1 ;; esac
[ $inside = 1 ] && [ ! -e "$U/etc/init.d/05onboard-data" ]
check $? "they land OUTSIDE upper/, where nothing runs them (an init script left in /etc/init.d would run at boot)"
( cd "$U" && find . -type f -o -type l ) | sort > "$t/after"
grep -vxF -f "$t/after" "$t/before" | sort > "$t/gone"
[ "$(tr '\n' ' ' < "$t/gone")" = "./etc/init.d/05onboard-data ./etc/rc.d/rc.shutdown ./usr/local/bin/1bit-retired ./usr/local/lib/nodejs/bin/npm " ]
check $? "every machine-state file is still in upper/, byte for byte untouched"
[ "$(cat "$U/etc/passwd")" = "machine state: etc/passwd" ]; check $? "accounts are not touched"
shadow_move "$U" "$pats" "$D" > /dev/null; check $? "a second move finds nothing and succeeds"

# ── engine#3925: a local addition at a path the release's PATTERN matches, and the manifest a rollback needs ─────
# release-owned lists patterns (`etc/udev/rules.d/*-1bit-*`): the release ships 90-1bit-npu-power.rules, this machine
# added 99-1bit-kfd-render.rules itself. A glob match is not release code - moving the local file aside is how /dev/kfd
# lost GROUP=render. The move takes the release as a fourth argument and leaves anything the release does not ship.
tab=$(printf '\t')
U3=$t/save3/upper B3=$t/release3
mk "$B3/etc/udev/rules.d/90-1bit-npu-power.rules" "the release's NPU power rule"
mk "$B3/etc/init.d/05onboard-data" "new 05onboard-data of v2026.99"
mkdir -p "$B3/etc/1bit" && cp "$owned" "$B3/etc/1bit/release-owned"
mk "$U3/etc/udev/rules.d/90-1bit-npu-power.rules" "the release's rule, hand-edited on this machine"
mk "$U3/etc/udev/rules.d/99-1bit-kfd-render.rules" 'KERNEL=="kfd", GROUP="render", MODE="0660"'
mk "$U3/etc/init.d/05onboard-data" "c35 05onboard-data, hand-edited"
cp "$U3/etc/init.d/05onboard-data" "$t/keep-onboard"
sha_onboard=$(sha256sum "$U3/etc/init.d/05onboard-data" | cut -d' ' -f1)
D3=$t/save3/1bit-shadowed/v2026.99-20261206T000000Z
shadow_move "$U3" "$pats" "$D3" "$B3" > "$t/moved5"; rc=$?
cat "$t/moved5"
check $rc "shadow_move with the new release given returns 0"
[ -f "$U3/etc/udev/rules.d/99-1bit-kfd-render.rules" ] &&
    [ "$(cat "$U3/etc/udev/rules.d/99-1bit-kfd-render.rules")" = 'KERNEL=="kfd", GROUP="render", MODE="0660"' ]
check $? "a local addition a release PATTERN matches but the release does not ship is NOT moved (engine#3925)"
grep -q "left /etc/udev/rules.d/99-1bit-kfd-render.rules in place" "$t/moved5"
check $? "and the move names it, so it is not silent either way"
[ ! -e "$U3/etc/init.d/05onboard-data" ] && [ -f "$D3/etc/init.d/05onboard-data" ]
check $? "a path the release DOES ship is still moved out of the save layer"
grep -qx "file${tab}etc/init.d/05onboard-data${tab}$sha_onboard" "$D3/manifest.tsv"
check $? "the manifest records the moved file and its sha256 (the rollback's record)"

shadow_restore "$D3" "$U3" > "$t/restored"; rc=$?
cat "$t/restored"
check $rc "shadow_restore puts the recorded files back and verifies them"
cmp -s "$U3/etc/init.d/05onboard-data" "$t/keep-onboard"
check $? "the restored file is BYTE FOR BYTE the one the machine had (cmp against the pre-move copy)"
grep -q "restored /etc/init.d/05onboard-data" "$t/restored"
check $? "and each restored file is named"
[ -f "$D3/etc/init.d/05onboard-data" ]
check $? "the shadow directory keeps its own copy: the record of what the new release replaced stays"
[ -f "$U3/etc/udev/rules.d/99-1bit-kfd-render.rules" ]
check $? "the local addition is untouched by the restore too"

# the verification is real: a shadow copy that does not match its manifest is reported, not called restored.
# The upper path has to be absent for the copy to be attempted: an existing differing upper file is KEPT and
# reported instead (the manifest-branch pair below covers that arm).
rm -f "$U3/etc/init.d/05onboard-data"
printf 'tampered\n' > "$D3/etc/init.d/05onboard-data"
shadow_restore "$D3" "$U3" > "$t/restored2"; rc=$?
[ $rc != 0 ] && grep -q "not byte for byte" "$t/restored2"
check $? "a shadow copy that does not match its manifest is a failure that says so"

# an older shadow directory carries no manifest (#3958): the files are there at their own relative paths, so they are
# put back by walking the dir. A v2026.49 updater moved only files and symlinks and kept its whiteout/opaque lists as
# plain files named whiteouts/opaque, so those two names must never be restored as payload.
O4=$t/save4/1bit-shadowed/old-release; U4=$t/upper4
mkdir -p "$O4/etc/udev/rules.d" "$U4" "$O4/whiteouts-dir"
cp "$t/keep-onboard" "$O4/etc/udev/rules.d/99-1bit-accel.rules"
chmod 640 "$O4/etc/udev/rules.d/99-1bit-accel.rules"
ln -s ../1bit/release-identity "$O4/etc/identity-link"
printf '/dev/kfd\n' > "$O4/whiteouts"
shadow_restore "$O4" "$U4" > "$t/restored3"; rc=$?
[ $rc = 0 ] &&
    [ -f "$U4/etc/udev/rules.d/99-1bit-accel.rules" ] &&
    cmp -s "$O4/etc/udev/rules.d/99-1bit-accel.rules" "$U4/etc/udev/rules.d/99-1bit-accel.rules" &&
    [ "$(stat -c %a "$U4/etc/udev/rules.d/99-1bit-accel.rules")" = 640 ] &&
    [ "$(readlink "$U4/etc/identity-link")" = ../1bit/release-identity ] &&
    [ ! -e "$U4/whiteouts" ] &&
    grep -q "carries no manifest.tsv" "$t/restored3" &&
    grep -q "restored /etc/udev/rules.d/99-1bit-accel.rules" "$t/restored3" &&
    grep -q "put back by walking it" "$t/restored3"
check $? "a shadow dir from an update that recorded nothing is put back by walking it, the whiteouts list is not restored as a file (rc $rc)"

# ...and an existing upper file with DIFFERENT bytes is kept and reported, never clobbered (#3958)
printf 'machine local\n' > "$U4/etc/udev/rules.d/99-1bit-kfd.rules"
printf 'shadowed copy\n' > "$O4/etc/udev/rules.d/99-1bit-kfd.rules"
shadow_restore "$O4" "$U4" > "$t/restored3b"; rc=$?
[ "$(cat "$U4/etc/udev/rules.d/99-1bit-kfd.rules")" = "machine local" ] &&
    grep -q "KEPT /etc/udev/rules.d/99-1bit-kfd.rules in the save layer: it differs" "$t/restored3b" && [ $rc != 0 ]
check $? "and a differing upper file is kept and reported, not overwritten (rc $rc)"

# a manifest-less dir holding anything other than files and symlinks is still refused by name (#3958)
mkdir -p "$O4/fifo-dir" && mkfifo "$O4/fifo-dir/pipe"
shadow_restore "$O4" "$U4" > "$t/restored3c"; rc=$?
[ $rc != 0 ] && grep -q "neither a regular file nor a symlink" "$t/restored3c" && grep -q "1 skipped" "$t/restored3c"
check $? "a manifest-less shadow dir holding something that is not a file or a symlink is refused by name, not guessed at (rc $rc)"
rm -f "$O4/fifo-dir/pipe"; rmdir "$O4/fifo-dir" 2> /dev/null

# Opaque directories: an upper dir with trusted.overlay.opaque=y hides the release's WHOLE directory, so moving the files
# out of it would leave it empty and still opaque. Only root can set trusted.* attributes, so the test stands in for
# the two functions that read and clear the attribute, with a list of "opaque" dirs - the scan and the move are real.
U2=$t/save2/upper OPQ=$t/opaque-dirs
mk "$U2/opt/1bit-package/1bit/npu/kernels/old.elf" "a kernel set someone re-copied by hand"
mk "$U2/etc/passwd" "machine state under an opaque /etc"
mkdir -p "$U2/root/.cache/pip" "$U2/usr/local/lib/nodejs"
printf '%s\n' "$U2/opt/1bit-package/1bit/npu" "$U2/etc" "$U2/root/.cache/pip" > "$OPQ"
shadow_have_attr_tools() { return 0; }
shadow_is_opaque() { grep -qxF "$1" "$OPQ"; }
shadow_clear_opaque() { grep -vxF "$1" "$OPQ" > "$OPQ.n"; mv "$OPQ.n" "$OPQ"; }
shadow_scan "$U2" "$pats" > "$t/scan2"
cat "$t/scan2"
grep -qx "opaque	opt/1bit-package/1bit/npu" "$t/scan2" && grep -qx "opaque	etc" "$t/scan2"
check $? "an opaque release-owned directory, and an opaque /etc that would hide release scripts, are both reported"
! grep -q "root/.cache" "$t/scan2" && ! grep -q "opaque	usr/local/lib/nodejs" "$t/scan2"
check $? "an opaque directory no release path can sit under is not, and a transparent owned one is not"
[ "$(tail -n 2 "$t/scan2" | cut -f1 | tr '\n' ' ')" = "opaque opaque " ]
check $? "opaque directories are listed after the files, so a move empties them first"
D2=$t/save2/1bit-shadowed/v2026.49-test
shadow_move "$U2" "$pats" "$D2" > "$t/moved2"; rc=$?
cat "$t/moved2"
check $rc "shadow_move returns 0 when every opaque directory was cleared"
! grep -qxF "$U2/opt/1bit-package/1bit/npu" "$OPQ" && ! grep -qxF "$U2/etc" "$OPQ" && grep -qxF "$U2/root/.cache/pip" "$OPQ"
check $? "the two owned directories are transparent again; the unrelated opaque one is left as it was"
[ "$(cat "$U2/etc/passwd")" = "machine state under an opaque /etc" ] && [ -d "$U2/etc" ] && [ -d "$U2/opt/1bit-package/1bit/npu" ]
check $? "clearing does not move the directory: machine state inside it stays in place"
grep -qx "opt/1bit-package/1bit/npu" "$D2/opaque" && grep -qx "etc" "$D2/opaque"
check $? "the cleared directories are recorded beside the moved files"
shadow_clear_opaque() { return 1; }
printf '%s\n' "$U2/opt/1bit-package/1bit/npu" > "$OPQ"
shadow_move "$U2" "$pats" "$t/save2/again" > "$t/moved3"; rc=$?
[ $rc != 0 ] && grep -q "FAILED to clear the opaque directory /opt/1bit-package/1bit/npu" "$t/moved3"
check $? "a directory that cannot be cleared is a failure that names it, not a silent success"

# without getfattr/setfattr opacity cannot be read: that must be reported and fail the move, never pass as transparent
shadow_have_attr_tools() { return 1; }
shadow_scan "$U2" "$pats" > "$t/scan4"
[ "$(cut -f1 "$t/scan4" | grep -c unchecked)" = 1 ] && ! grep -q "^opaque" "$t/scan4"
check $? "with no attribute tools the scan reports one 'unchecked' line instead of calling every directory transparent"
shadow_move "$U2" "$pats" "$t/save2/noattr" > "$t/moved4"; rc=$?
[ $rc != 0 ] && grep -q "could NOT check for opaque directories" "$t/moved4"
check $? "and the move fails, naming why"

# the shipped list covers every code file the image takes from embed/ (machine defaults the machine may change are not code)
miss=
for f in $(cd "$here/os/v3/puppy/embed" && find . -type f | sed 's|^\./||' | sort); do
    case $f in */__pycache__/*|*.pyc) continue ;; esac   # host bytecode caches are not release code
    case $f in etc/hostname|etc/keymap|etc/localtime|etc/timezone|etc/personal_settings_popup_disabled|root/*) continue ;; esac
    hit=
    set -f
    for pat in $pats; do case $f in $pat) hit=1; break ;; esac; done
    set +f
    [ -n "$hit" ] || miss="$miss $f"
done
[ -z "$miss" ]; check $? "every embed code file is release-owned (missing:${miss:- none})"
for f in etc/passwd etc/shadow etc/group etc/sudoers etc/connman/main.conf etc/hosts.allow etc/resolv.conf etc/keymap \
         etc/clock etc/localtime etc/1bit/lemond.conf etc/rc.d/rc.local etc/ssh/ssh_host_ed25519_key root/.ssh/authorized_keys; do
    set -f; for pat in $pats; do case $f in $pat) miss="$miss $f" ;; esac; done; set +f
done
[ -z "$miss" ]; check $? "no machine-state path is on the list (owned:${miss:- none})"

# ── engine#3925 review: membership from a LISTING, so a path the image ships as a SYMLINK is release code ────────
# Production always hands shadow_* an .sfs (`nsfs=$(ls "$DATA/$target"/puppy_*.sfs)`), and every fixture above is a
# release TREE. `unsquashfs -cat` fails on a symlink, which is how `usr/local/bin/1bit` - a link in the image - read as
# "not in the release" and would have left a stale copy of the launcher in the save layer. This row builds a real
# squashfs with both kinds of entry and pins the listing behaviour.
if command -v mksquashfs > /dev/null 2>&1 && command -v unsquashfs > /dev/null 2>&1; then
    reltree=$t/rel-sfs-tree
    mkdir -p "$reltree/usr/local/bin" "$reltree/etc/init.d"
    ln -s /opt/1bit-package/1bit/1bit "$reltree/usr/local/bin/1bit"
    mk "$reltree/etc/init.d/05onboard-data" "release default of v2026.99"
    mksquashfs "$reltree" "$t/rel.sfs" -noappend -no-progress -all-root > /dev/null 2>&1
    pats5='usr/local/bin/* etc/init.d/*'
    U5=$t/save5/upper
    mk "$U5/usr/local/bin/1bit" "stale launcher: a plain file where the release has a link"
    mk "$U5/etc/init.d/05onboard-data" "hand edit on the machine"
    [ "$(shadow_kind "$t/rel.sfs" usr/local/bin/1bit "$U5")" = differs ]
    check $? "a .sfs release: a stale FILE under a path the image ships as a LINK reads as 'differs', not 'not in the release'"
    D5=$t/save5/1bit-shadowed/v2026.99-1
    shadow_move "$U5" "$pats5" "$D5" "$t/rel.sfs" > "$t/moved6"
    cat "$t/moved6"
    [ ! -e "$U5/usr/local/bin/1bit" ] && [ -f "$D5/usr/local/bin/1bit" ]
    check $? "so shadow_move moves it out of the save layer: a symlink path is release code (engine#3342)"
    ! grep -q "left /usr/local/bin/1bit in place" "$t/moved6"
    check $? "and nothing calls it a local addition"
    shadow_restore "$D5" "$U5" > "$t/restored5"
    grep -q "restored /usr/local/bin/1bit" "$t/restored5"
    check $? "the rollback puts the launcher copy back"
else
    echo "SKIP mksquashfs/unsquashfs missing: the .sfs listing rows did not run"
fi

# ── engine#3958 (hardware run): which shadow directories a rollback restores when the release identity is unreadable?
# The replay of a v2026.49 -> v50 update done by v49's own updater: neither slot's release-identity reads, the
# v2026.49-* directories hold rc2-era copies, and taking all of them puts stale files over the release being rolled
# back to. Only the newest manifest-less directory is the update being undone.
t6=$t/sr6; mkdir -p "$t6/data/1bit/layer" "$t6/ro2"; U6=$t6/data/1bit/layer/upper; S6=$t6/data/1bit/layer/1bit-shadowed
mkdir -p "$U6"
mk6() { mkdir -p "$S6/$1/etc"; printf '%s\n' "$2" > "$S6/$1/etc/rules-$2.conf"; }
mk6 "v2026.49-20261101T101010Z" "rc2-era"
mk6 "v2026.49-rc2-20261120T090909Z" "rc2-era"
mk6 "v2026.50-20261207T105158Z" "older-v50"
mk6 "v2026.50-20261207T111409Z" "the-update-being-undone"
mkdir -p "$S6/v2026.50-20261207T090000Z"
printf 'file\t/etc/m.conf\t%s\n' "$(printf old | sha256sum | cut -d' ' -f1)" > "$S6/v2026.50-20261207T090000Z/manifest.tsv"
mkdir -p "$S6/v2026.50-20261207T090000Z/etc" && printf 'old\n' > "$S6/v2026.50-20261207T090000Z/etc/m.conf"
r6() { ( set -- a b
  ONEBIT_UPDATE_LIB=1 LOG=/dev/null savename=layer save_slot=1bit ONEBIT_UPDATE_DATA="$t6/data"
  export ONEBIT_UPDATE_LIB LOG savename save_slot ONEBIT_UPDATE_DATA
  . "$script"; upper="$U6"; RSLOT=ro2 shadow_restore_for ro2 ) > "$t/out6" 2>&1; echo $? > "$t/rc6"; }
r6
[ -f "$U6/etc/rules-the-update-being-undone.conf" ] &&
    [ ! -e "$U6/etc/rules-rc2-era.conf" ] && [ ! -e "$U6/etc/rules-older-v50.conf" ] &&
    grep -q "A manifest-less directory older than a manifest-backed one is SKIPPED" "$t/out6"
check $? "an unreadable release identity restores the newest manifest-less dir and the manifest-backed ones, never the v2026.49-* ones (rc $(cat "$t/rc6"))"

r6
[ ! -e "$U6/etc/rules-older-v50.conf" ] && grep -q "/etc/rules-the-update-being-undone.conf: the save layer already holds these bytes" "$t/out6"
check $? "and running it again changes nothing: the newer directory never puts its bytes back over the restored ones"

# with the running release readable, only ITS directories are touched - the old behaviour, kept
( set -- a b
  ONEBIT_UPDATE_LIB=1 LOG=/dev/null savename=layer save_slot=1bit ONEBIT_UPDATE_DATA="$t6/data"
  export ONEBIT_UPDATE_LIB LOG savename save_slot ONEBIT_UPDATE_DATA
  . "$script"; upper="$U6"; unsquashfs() { printf 'payload=lemonade-onebit-v2026.50\n'; }; mkdir -p "$t6/data/ro2"; : > "$t6/data/ro2/puppy_x.sfs"; \
    RSLOT=ro2 shadow_restore_for ro2 ) > "$t/out6b" 2>&1
grep -q "restoring what the v2026.50 update shadowed" "$t/out6b" && ! grep -q "SKIPPED" "$t/out6b"
check $? "a readable release identity still restores exactly that release's directories"

# engine#3958 review (pi-npuload): "newest by name" is only "the update being undone" when a manifest-backed dir
# proves what came after it. On a v49 box that never ran a v50 update the only dirs are the v49-era ones, and
# v2026.49-rc2-* sorts FIRST ('r' after the digit) - so the walk restored exactly the stale copy this change exists to
# keep out while the warning said those directories were skipped.
t7=$t/sr7; mkdir -p "$t7/data/1bit/layer"; U7=$t7/data/1bit/layer/upper; S7=$t7/data/1bit/layer/1bit-shadowed
mkdir -p "$U7" "$S7/v2026.49-20261101T101010Z/etc" "$S7/v2026.49-rc2-20261120T090909Z/etc"
printf 'stale-rc2-era\n' > "$S7/v2026.49-rc2-20261120T090909Z/etc/rules.conf"
printf 'stale-v49\n' > "$S7/v2026.49-20261101T101010Z/etc/rules.conf"
r7() { ( set -- a b
  ONEBIT_UPDATE_LIB=1 LOG=/dev/null savename=layer save_slot=1bit ONEBIT_UPDATE_DATA="$t7/data"
  export ONEBIT_UPDATE_LIB LOG savename save_slot ONEBIT_UPDATE_DATA
  . "$script"; upper="$U7"; RSLOT=ro2 shadow_restore_for ro2 ) > "$t/out7" 2>&1; echo $? > "$t/rc7"; }
r7
[ ! -e "$U7/etc/rules.conf" ] && grep -q "cannot tell which shadow directory belongs to /ro2" "$t/out7" &&
    ! grep -q "restored /etc/rules.conf" "$t/out7" && [ "$(cat "$t/rc7")" != 1 ]
check $? "only v2026.49-era dirs, no manifest-backed one: nothing is restored (a stale copy is never put back), and the wording does not claim a skip it contradicts"

# a manifest-backed dir proves what came after the manifest-less ones, so the newest manifest-less one is the update
mkdir -p "$S7/v2026.50-20261207T111409Z/etc" "$S7/v2026.50-20261207T090000Z/etc"
printf 'the-update-being-undone\n' > "$S7/v2026.50-20261207T111409Z/etc/keep.conf"
printf 'file\t/etc/m.conf\t%s\n' "$(printf old | sha256sum | cut -d' ' -f1)" > "$S7/v2026.50-20261207T090000Z/manifest.tsv"
printf 'old\n' > "$S7/v2026.50-20261207T090000Z/etc/m.conf"
r7
[ -f "$U7/etc/keep.conf" ] && [ ! -e "$U7/etc/rules.conf" ] && grep -q "and .*v2026.50-20261207T111409Z, the newest manifest-less one" "$t/out7"
check $? "with a manifest-backed sibling, the newest manifest-less dir is restored and the v2026.49-era ones are still skipped"

# ── engine#3958 (T25/T36): the MANIFEST branch of shadow_restore obeys the same invariant the walk does ────────────
# Synthetic pair: a manifest-backed shadow dir vs an upper dir laid out so every "already there" arm is hit. An
# upper entry holding the same bytes (or the same link target) is left as it is and NOT counted in the put-back
# total; a differing file, a differing link target, or a file where the shadow has a link is KEPT, named, and makes
# the restore fail. Before the fix the manifest branch ran `cp -p` / `ln -sfn` over all of them.
t8=$t/sr8; S8=$t8/shadow; U8=$t8/upper
mkdir -p "$S8/etc" "$S8/usr/local/bin" "$U8/etc" "$U8/usr/local/bin"
printf 'fresh\n'  > "$S8/etc/fresh.conf"                       # not in the upper: restored, counted
printf 'same\n'   > "$S8/etc/same.conf";   printf 'same\n'   > "$U8/etc/same.conf"
printf 'shadow\n' > "$S8/etc/diff.conf";   printf 'machine\n' > "$U8/etc/diff.conf"
ln -s ../lib/release-lib.so "$S8/usr/local/bin/same-link"
ln -s ../lib/release-lib.so "$U8/usr/local/bin/same-link"
ln -s /usr/local/bin/old "$S8/usr/local/bin/diff-link"
ln -s /usr/local/bin/other "$U8/usr/local/bin/diff-link"
ln -s /usr/local/bin/1bit "$S8/usr/local/bin/file-where-link"
printf 'a plain file where the shadow has a link\n' > "$U8/usr/local/bin/file-where-link"
{
    printf 'file\tetc/fresh.conf\t%s\n' "$(sha256sum "$S8/etc/fresh.conf" | cut -d' ' -f1)"
    printf 'file\tetc/same.conf\t%s\n'  "$(sha256sum "$S8/etc/same.conf"  | cut -d' ' -f1)"
    printf 'file\tetc/diff.conf\t%s\n'  "$(sha256sum "$S8/etc/diff.conf"  | cut -d' ' -f1)"
    printf 'link\tusr/local/bin/same-link\t../lib/release-lib.so\n'
    printf 'link\tusr/local/bin/diff-link\t/usr/local/bin/old\n'
    printf 'link\tusr/local/bin/file-where-link\t/usr/local/bin/1bit\n'
} > "$S8/manifest.tsv"
shadow_restore "$S8" "$U8" > "$t/restored8"; rc=$?
cat "$t/restored8"
[ "$(cat "$U8/etc/fresh.conf")" = fresh ] &&
    cmp -s "$S8/etc/same.conf" "$U8/etc/same.conf" &&
    [ "$(cat "$U8/etc/diff.conf")" = machine ] &&
    [ "$(readlink "$U8/usr/local/bin/same-link")" = ../lib/release-lib.so ] &&
    [ "$(readlink "$U8/usr/local/bin/diff-link")" = /usr/local/bin/other ] &&
    [ -f "$U8/usr/local/bin/file-where-link" ] && [ ! -L "$U8/usr/local/bin/file-where-link" ]
check $? "the differing upper entries are kept byte for byte (and the identical file/link left alone)"
[ $rc != 0 ] &&
    grep -q "KEPT /etc/diff.conf in the save layer: it differs from the shadow copy" "$t/restored8" &&
    grep -q "KEPT /usr/local/bin/diff-link in the save layer: it holds a different entry than the shadow copy -> /usr/local/bin/old" "$t/restored8" &&
    grep -q "KEPT /usr/local/bin/file-where-link in the save layer: it holds a different entry" "$t/restored8"
check $? "a differing file, a differing link target and a file where the shadow has a link are each KEPT and named (rc $rc)"
grep -q "/etc/same.conf: the save layer already holds these bytes, left as it is" "$t/restored8" &&
    grep -q "/usr/local/bin/same-link: the save layer already holds that link, left as it is" "$t/restored8" &&
    grep -q "restored /etc/fresh.conf" "$t/restored8"
check $? "byte-identical entries are left as they are and reported; the missing one is restored"
grep -q "   1 entr(ies) of $S8 put back into the save layer" "$t/restored8"
check $? "only the missing file counts in the put-back total: the identical and differing entries are not counted"

# the same pair minus the differing entries: leaving identical entries alone is a clean restore (rc 0) and still
# counts nothing put back
t9=$t/sr9; S9=$t9/shadow; U9=$t9/upper
mkdir -p "$S9/etc" "$U9/etc"
printf 'same\n' > "$S9/etc/same.conf"; printf 'same\n' > "$U9/etc/same.conf"
ln -s ../lib/x.so "$S9/etc/l"; ln -s ../lib/x.so "$U9/etc/l"
{
    printf 'file\tetc/same.conf\t%s\n' "$(sha256sum "$S9/etc/same.conf" | cut -d' ' -f1)"
    printf 'link\tetc/l\t../lib/x.so\n'
} > "$S9/manifest.tsv"
shadow_restore "$S9" "$U9" > "$t/restored9"; rc=$?
cat "$t/restored9"
[ $rc = 0 ] && grep -q "   0 entr(ies) of $S9 put back into the save layer" "$t/restored9"
check $? "a shadow dir whose entries are all already in the save layer restores cleanly (rc 0) and counts 0 put back (rc $rc)"

# ── shadow_report (what `1bit-update --shadowed` runs): the batched scan keeps shadow_kind's per-path decisions ─────
# shadow_report is defined after the library-mode return, so it is pulled out of this script here. A synthetic
# base/upper pair hits every decision arm: identical file and link, differing file and link target, a plain file
# where the release has a link, a link where the release has a file, absent from the save layer, absent from the
# release (a local addition, not counted).
eval "$(awk '/^shadow_report\(\) \{/{p=1} p{print; if($0=="}")exit}' "$script")"
shadow_have_attr_tools() { return 0; }   # opaque/attr tools stubs again: the opaque rows above redefined them
shadow_is_opaque() { return 1; }
B8=$t/rel8; U8=$t/up8
mkdir -p "$B8/etc/rel" "$U8/etc/rel"
printf 'same\n' > "$B8/etc/rel/same";   printf 'same\n'    > "$U8/etc/rel/same"
printf 'rel\n'  > "$B8/etc/rel/diff";   printf 'machine\n' > "$U8/etc/rel/diff"
printf 'rel\n'  > "$B8/etc/rel/absent"
ln -s target1 "$B8/etc/rel/lsame";      ln -s target1 "$U8/etc/rel/lsame"
ln -s target2 "$B8/etc/rel/ldiff";      ln -s other   "$U8/etc/rel/ldiff"
ln -s target3 "$B8/etc/rel/linrel";     printf 'file where the release has a link\n' > "$U8/etc/rel/linrel"
printf 'rel\n' > "$B8/etc/rel/fileref"; ln -s whatever "$U8/etc/rel/fileref"
printf 'mine\n' > "$U8/etc/rel/local"
upper=$U8
shadow_report "$B8" 'etc/rel/*' > "$t/report8"    # not in $( ): nshadow is set in this shell
grep -q "shadowed /etc/rel/same (file; identical)" "$t/report8" &&
    grep -q "shadowed /etc/rel/diff (file; differs)" "$t/report8" &&
    grep -q "shadowed /etc/rel/lsame (link; identical)" "$t/report8" &&
    grep -q "shadowed /etc/rel/ldiff (link; differs)" "$t/report8" &&
    grep -q "shadowed /etc/rel/linrel (file; differs)" "$t/report8" &&
    grep -q "shadowed /etc/rel/fileref (link; differs)" "$t/report8" &&
    grep -q "/etc/rel/local is not a path this release ships (a local addition): it is left in place" "$t/report8" &&
    ! grep -q "rel/absent" "$t/report8" &&
    [ "${nshadow:-}" = 6 ]
check $? "shadow_report: the batched scan keeps every per-path decision (identical / differs / link target / file-link cross / absent-from-upper not listed / local addition not counted)"

# ── shadow_report output shapes: the per-entry scan's output is kept for a TAB path, an empty listing, a missing base ─
tab8=$(printf '\t')
# 1. a TAB in an upper-only path name: the whole path is reported as a local addition, never cut at the TAB
TA=$t/rel8a; UA=$t/up8a
mkdir -p "$TA/etc/rel" "$UA/etc/rel"
printf 'rel\n' > "$TA/etc/rel/f1"; printf 'rel\n' > "$UA/etc/rel/f1"
printf 'mine\n' > "$UA/etc/rel/a${tab8}b"
upper=$UA; shadow_report "$TA" 'etc/rel/*' > "$t/report8a"
grep -q "/etc/rel/a${tab8}b is not a path this release ships (a local addition): it is left in place" "$t/report8a" &&
    grep -q "shadowed /etc/rel/f1 (file; identical)" "$t/report8a" &&
    ! grep -q "rel/a (file" "$t/report8a"
check $? "shadow_report: a TAB in a path name keeps the full path (local addition line, not split at the TAB)"

# 2. the release listing exists but is EMPTY: every scanned upper entry is named as a local addition
TE=$t/rel8e; UE=$t/up8e
mkdir -p "$TE" "$UE/etc/rel"
printf 'mine\n' > "$UE/etc/rel/x"; ln -s tgt "$UE/etc/rel/l"
upper=$UE; shadow_report "$TE" 'etc/rel/*' > "$t/report8e"
grep -q "/etc/rel/x is not a path this release ships (a local addition): it is left in place" "$t/report8e" &&
    grep -q "/etc/rel/l is not a path this release ships (a local addition): it is left in place" "$t/report8e"
check $? "shadow_report: an existing but EMPTY release listing names every upper entry (as the per-entry scan did)"

# 3. a missing release base: "unknown" and counted, as shadow_kind reported it (a broken base stays loud)
UM=$t/up8m
mkdir -p "$UM/etc/rel"; printf 'mine\n' > "$UM/etc/rel/x"
upper=$UM; shadow_report "$t/no-such-release" 'etc/rel/*' > "$t/report8m"
grep -q "shadowed /etc/rel/x (file; unknown)" "$t/report8m" && [ "${nshadow:-}" = 1 ]
check $? "shadow_report: a missing release base is 'unknown' and counted (a broken base stays loud)"

# ── shadow_scan progress on stderr (a large save layer scans for minutes with no other output) ────────────────────
# stdout stays the data lines only (callers parse it: grep -c, while read); progress goes to stderr every
# ONEBIT_UPDATE_SCAN_PROGRESS upper entries (default 10000; 0 off; a non-number means the default).
tP=$t/prog; UP=$tP/upper; mkdir -p "$UP/etc/prog"
for i in 1 2 3 4 5 6 7; do printf 'x\n' > "$UP/etc/prog/f$i"; done
shadow_scan "$UP" 'etc/prog/*' > "$t/prog.out" 2> "$t/prog.err"
[ "$(grep -c . "$t/prog.out")" = 7 ] && [ ! -s "$t/prog.err" ]
check $? "shadow_scan: 7 entries under the default 10000: no progress line, stdout is the 7 data rows"
( ONEBIT_UPDATE_SCAN_PROGRESS=3 shadow_scan "$UP" 'etc/prog/*' > "$t/prog3.out" 2> "$t/prog3.err" )
[ "$(grep -c . "$t/prog3.out")" = 7 ] &&
    [ "$(grep -c '^1bit-update: save layer scan: ' "$t/prog3.err")" = 2 ] &&
    grep -q '3 entries checked, 3 on release-owned paths' "$t/prog3.err" &&
    grep -q '6 entries checked, 6 on release-owned paths' "$t/prog3.err" &&
    ! grep -q 'save layer scan' "$t/prog3.out"
check $? "shadow_scan: ONEBIT_UPDATE_SCAN_PROGRESS=3 logs progress every 3 entries on stderr only (at 3 and 6); stdout unchanged"
( ONEBIT_UPDATE_SCAN_PROGRESS=0 shadow_scan "$UP" 'etc/prog/*' > "$t/prog0.out" 2> "$t/prog0.err" )
[ "$(grep -c . "$t/prog0.out")" = 7 ] && [ ! -s "$t/prog0.err" ]
check $? "shadow_scan: ONEBIT_UPDATE_SCAN_PROGRESS=0 turns the progress lines off"
( ONEBIT_UPDATE_SCAN_PROGRESS=abc shadow_scan "$UP" 'etc/prog/*' > "$t/proga.out" 2> "$t/proga.err" )
[ "$(grep -c . "$t/proga.out")" = 7 ] && [ ! -s "$t/proga.err" ]
check $? "shadow_scan: a non-numeric ONEBIT_UPDATE_SCAN_PROGRESS falls back to the 10000 default"
UP1=$tP/upper1k; mkdir -p "$UP1/etc/prog1k"
seq -w 1 10001 | sed "s|^|$UP1/etc/prog1k/f|" | xargs touch
shadow_scan "$UP1" 'etc/prog1k/*' > "$t/progk.out" 2> "$t/progk.err"
[ "$(grep -c . "$t/progk.out")" = 10001 ] &&
    [ "$(grep -c '^1bit-update: save layer scan: ' "$t/progk.err")" = 1 ] &&
    grep -q '10000 entries checked, 10000 on release-owned paths' "$t/progk.err"
check $? "shadow_scan: the default logs a progress line at 10000 entries (10001 upper entries -> one line)"

# ── shadow_restore_for: which puppy_*.sfs of the undone slot decides the tag (was `ls | head -1`) ─────────────────
# A slot can hold more than one puppy_*.sfs (an update copies the new set's names in and leaves old names behind).
# The slot's SHA256SUMS records its set: the puppy_*.sfs it names is the one read. With more than one and no record
# naming exactly one of them the restore is REFUSED, never picked by name order.
tS=$t/sfs; mkdir -p "$tS/data/1bit/layer"
US=$tS/data/1bit/layer/upper; SS=$tS/data/1bit/layer/1bit-shadowed; RS=$tS/data/ro2
mkdir -p "$US" "$SS/v2026.49-20261201T000000Z/etc" "$SS/v2026.50-20261207T111409Z/etc" "$RS"
printf 'old\n' > "$SS/v2026.49-20261201T000000Z/etc/old.conf"
printf 'new\n' > "$SS/v2026.50-20261207T111409Z/etc/new.conf"
: > "$RS/puppy_a.sfs"; : > "$RS/puppy_b.sfs"
sfs_run() { ( set -- a b
  ONEBIT_UPDATE_LIB=1 LOG=/dev/null savename=layer save_slot=1bit ONEBIT_UPDATE_DATA="$tS/data"
  export ONEBIT_UPDATE_LIB LOG savename save_slot ONEBIT_UPDATE_DATA
  . "$script"; upper="$US"
  unsquashfs() { case "$*" in *puppy_a.sfs*) printf 'payload=lemonade-onebit-v2026.49\n';; *puppy_b.sfs*) printf 'payload=lemonade-onebit-v2026.50\n';; esac; }
  RSLOT=ro2 shadow_restore_for ro2 ) > "$t/outS" 2>&1; echo $? > "$t/rcS"; }
# (a) two SFS, the slot's SHA256SUMS names puppy_b.sfs -> b is read (v2026.50); ls | head -1 would take a (v2026.49)
printf 'aa  ./puppy_b.sfs\nbb  vmlinuz\n' > "$RS/SHA256SUMS"
sfs_run
[ "$(cat "$t/rcS")" = 0 ] && grep -q "restoring what the v2026.50 update shadowed" "$t/outS" &&
    [ -f "$US/etc/new.conf" ] && [ ! -e "$US/etc/old.conf" ]
check $? "shadow_restore_for: with two puppy_*.sfs the one the slot's SHA256SUMS records wins (b, not ls head -1's a) (rc $(cat "$t/rcS"))"
# (b) two SFS and no SHA256SUMS -> refused, nothing restored
rm -f "$RS/SHA256SUMS" "$US/etc/new.conf" "$US/etc/old.conf"
sfs_run
[ "$(cat "$t/rcS")" != 0 ] && grep -q "REFUSED" "$t/outS" && [ ! -e "$US/etc/new.conf" ] && [ ! -e "$US/etc/old.conf" ]
check $? "shadow_restore_for: two puppy_*.sfs and no SHA256SUMS -> REFUSED, nothing restored (rc $(cat "$t/rcS"))"
# (c) two SFS, SHA256SUMS names a puppy file that is not there -> refused
printf 'zz  ./puppy_gone.sfs\n' > "$RS/SHA256SUMS"
sfs_run
[ "$(cat "$t/rcS")" != 0 ] && grep -q "REFUSED" "$t/outS" && [ ! -e "$US/etc/new.conf" ]
check $? "shadow_restore_for: two puppy_*.sfs and a SHA256SUMS naming a missing one -> REFUSED (rc $(cat "$t/rcS"))"
# (d) one SFS and no SHA256SUMS -> used as before (a single match needs no record)
rm -f "$RS/SHA256SUMS" "$RS/puppy_a.sfs"
sfs_run
[ "$(cat "$t/rcS")" = 0 ] && grep -q "restoring what the v2026.50 update shadowed" "$t/outS" && [ -f "$US/etc/new.conf" ]
check $? "shadow_restore_for: one puppy_*.sfs needs no record and is used (rc $(cat "$t/rcS"))"
# (e) two SFS, SHA256SUMS names puppy_a.sfs -> a (v2026.49) is read and its dirs restored
: > "$RS/puppy_a.sfs"; rm -f "$US/etc/new.conf" "$US/etc/old.conf"
printf 'aa  ./puppy_a.sfs\n' > "$RS/SHA256SUMS"
sfs_run
[ "$(cat "$t/rcS")" = 0 ] && grep -q "restoring what the v2026.49 update shadowed" "$t/outS" &&
    [ -f "$US/etc/old.conf" ] && [ ! -e "$US/etc/new.conf" ]
check $? "shadow_restore_for: SHA256SUMS naming puppy_a.sfs restores the v2026.49 dirs instead (rc $(cat "$t/rcS"))"

# ── shadow_move ... check: the move pass's DRY RUN (a --dry-run lists its decisions; nothing is moved or written) ──
# The move pass runs as root after the slot is written, so a dry run must be able to show its decisions without
# touching the save layer: each line is the decision the move would make (would move / would leave in place / would
# drop the whiteout / would make ... transparent), DEST is never created, the upper dir and the release are untouched.
U7=$t/save7/upper B7=$t/rel7
mk "$B7/etc/init.d/05onboard-data" "release default of v2026.99"
mk "$B7/etc/udev/rules.d/90-1bit-npu-power.rules" "the release's NPU power rule"
mk "$U7/etc/init.d/05onboard-data" "hand edit on the machine"
mk "$U7/etc/udev/rules.d/90-1bit-npu-power.rules" "hand edited copy of the release rule"
mk "$U7/etc/udev/rules.d/99-1bit-kfd-render.rules" "the machine's own rule"
mk "$U7/etc/passwd" "machine state"
( cd "$U7" && find . -type f | sort | xargs sha256sum ) > "$t/before7"
D7=$t/save7/1bit-shadowed/dry
shadow_move "$U7" "$pats" "$D7" "$B7" check > "$t/check7"; rc=$?
check $rc "shadow_move ... check returns 0 on a tree with shipped paths and a local addition"
grep -q "would move /etc/init.d/05onboard-data (file) out of the save layer" "$t/check7" &&
    grep -q "would leave /etc/udev/rules.d/99-1bit-kfd-render.rules in place" "$t/check7"
check $? "the check lists what would move and what would be left in place (the local addition)"
! grep -q "   moved /\|   left /" "$t/check7" && ! grep -q "would move /etc/udev/rules.d/99-1bit-kfd-render.rules" "$t/check7" &&
    ! grep -q "would move /etc/passwd" "$t/check7"
check $? "and it does not read as a move that happened, nor name the local addition or machine state as moving"
[ ! -e "$D7" ]; check $? "check creates no DEST directory (no manifest.tsv, no shadowed copies)"
( cd "$U7" && find . -type f | sort | xargs sha256sum ) > "$t/after7"
cmp -s "$t/before7" "$t/after7"; check $? "check leaves the upper dir byte-identical"
shadow_move "$U7" "$pats" "$t/save7/1bit-shadowed/real" "$B7" > "$t/real7"; rc=$?
[ $rc = 0 ] && grep -q "   moved /etc/init.d/05onboard-data (file) out of the save layer" "$t/real7" &&
    grep -q "   left /etc/udev/rules.d/99-1bit-kfd-render.rules in place" "$t/real7" &&
    [ -f "$t/save7/1bit-shadowed/real/etc/init.d/05onboard-data" ] && [ -f "$U7/etc/udev/rules.d/99-1bit-kfd-render.rules" ]
check $? "the real move afterwards makes the same decisions the check listed"

# the opaque-directory arm of the check: says it would make the dir transparent, does not call the clear, writes nothing
U8=$t/save8/upper OPQ8=$t/opaque8
mk "$U8/opt/1bit-package/1bit/npu/kernels/old.elf" "a kernel set someone re-copied by hand"
mkdir -p "$U8/root/.cache/pip"
printf '%s\n' "$U8/opt/1bit-package/1bit/npu" > "$OPQ8"
shadow_have_attr_tools() { return 0; }
shadow_is_opaque() { grep -qxF "$1" "$OPQ8"; }
shadow_clear_opaque() { echo "CALLED" >> "$t/cleared8"; return 0; }
D8=$t/save8/dry
shadow_move "$U8" "$pats" "$D8" "" check > "$t/check8"; rc=$?
[ $rc = 0 ] && grep -q "would make /opt/1bit-package/1bit/npu transparent again" "$t/check8" &&
    [ ! -e "$D8" ] && [ ! -e "$t/cleared8" ] && grep -qxF "$U8/opt/1bit-package/1bit/npu" "$OPQ8" &&
    [ -f "$U8/opt/1bit-package/1bit/npu/kernels/old.elf" ]
check $? "check on an opaque directory: says it would make it transparent, does not clear it or create DEST (rc $rc)"
shadow_is_opaque() { return 1; }
shadow_clear_opaque() { return 0; }

# ...and on a real .sfs base (the production shape): a stale file under a path the image ships as a symlink
if command -v mksquashfs > /dev/null 2>&1 && command -v unsquashfs > /dev/null 2>&1; then
    U9=$t/save9/upper
    mk "$U9/usr/local/bin/1bit" "stale launcher: a plain file where the release has a link"
    mk "$U9/etc/init.d/05onboard-data" "hand edit on the machine"
    shadow_move "$U9" "$pats5" "$t/save9/dry" "$t/rel.sfs" check > "$t/check9"; rc=$?
    [ $rc = 0 ] && grep -q "would move /usr/local/bin/1bit (file) out of the save layer" "$t/check9" &&
        grep -q "would move /etc/init.d/05onboard-data (file) out of the save layer" "$t/check9" &&
        [ ! -e "$t/save9/dry" ] && [ -f "$U9/usr/local/bin/1bit" ] && [ -f "$U9/etc/init.d/05onboard-data" ]
    check $? "shadow_move ... check on a real .sfs base lists the same moves and moves/creates nothing (rc $rc)"

    # shadow_move_plan: the plan block --dry-run prints, from the set's own list or the running release's fallback
    P10=$t/set10; mk "$P10/etc/init.d/05onboard-data" "release default of v2026.99"
    mkdir -p "$P10/etc/1bit"; printf 'etc/init.d/05onboard-data\n' > "$P10/etc/1bit/release-owned"
    mksquashfs "$P10" "$t/set10.sfs" -noappend -no-progress -all-root > /dev/null 2>&1
    S10=$t/sets10; mkdir -p "$S10"; cp "$t/set10.sfs" "$S10/puppy_test.sfs"
    U10=$t/save10/upper; mk "$U10/etc/init.d/05onboard-data" "hand edit"
    shadow_move_plan "$U10" "$S10" /nonexistent > "$t/plan10"; rc=$?
    [ $rc = 0 ] && grep -q "^plan: save layer moves, checked against the new release's etc/1bit/release-owned" "$t/plan10" &&
        grep -q "^plan: would move /etc/init.d/05onboard-data (file) out of the save layer" "$t/plan10" &&
        [ -f "$U10/etc/init.d/05onboard-data" ]
    check $? "shadow_move_plan: reads the set's own release-owned list, prints the plan block, moves nothing (rc $rc)"
    P10b=$t/set10b; mk "$P10b/etc/init.d/05onboard-data" "release default of v2026.99"
    mksquashfs "$P10b" "$t/set10b.sfs" -noappend -no-progress -all-root > /dev/null 2>&1
    S10b=$t/sets10b; mkdir -p "$S10b"; cp "$t/set10b.sfs" "$S10b/puppy_old.sfs"
    printf 'etc/init.d/*\n' > "$t/run10.owned"
    shadow_move_plan "$U10" "$S10b" "$t/run10.owned" > "$t/plan10b"; rc=$?
    [ $rc = 0 ] && grep -q "^plan: save layer moves, checked against the RUNNING release's list" "$t/plan10b" &&
        grep -q "^plan: would move /etc/init.d/05onboard-data (file) out of the save layer" "$t/plan10b" &&
        [ -f "$U10/etc/init.d/05onboard-data" ]
    check $? "shadow_move_plan: a set without the list falls back to the running release's list (rc $rc)"
    S10c=$t/sets10c; mkdir -p "$S10c"
    shadow_move_plan "$U10" "$S10c" "" > "$t/plan10c"; rc=$?
    [ $rc = 0 ] && grep -q "^plan: WARNING: the set carries no puppy_\*\.sfs" "$t/plan10c"
    check $? "shadow_move_plan: a set dir with no puppy_*.sfs warns that nothing was checked (rc $rc)"
    shadow_move_plan "$U10" "$S10b" /nonexistent > "$t/plan10d"; rc=$?
    [ $rc = 0 ] && grep -q "^plan: WARNING: no release-owned list in either release" "$t/plan10d"
    check $? "shadow_move_plan: no list in either release warns too (rc $rc)"
fi

# ── the other puppy_*.sfs readers (set_tag, installed_pub, shadow_move_plan) use the same SHA256SUMS record ───────
# A slot or set directory holding two puppy_*.sfs: the one its SHA256SUMS names is read; with no record naming one
# the reader gets nothing (and the REFUSED line on stderr) instead of `ls | head -1`'s name order.
tT=$t/sfs2; mkdir -p "$tT/dir"
: > "$tT/dir/puppy_a.sfs"; : > "$tT/dir/puppy_b.sfs"
sf2() {  # fn args...: runs fn in a library subshell with a stub unsquashfs answering for puppy_a / puppy_b
    ( ONEBIT_UPDATE_LIB=1 LOG=/dev/null; export ONEBIT_UPDATE_LIB LOG; . "$script"
      unsquashfs() { case "$*" in
          *-ll*) printf 'drwxr-xr-x squashfs-root\n-rw-r--r-- squashfs-root/etc/init.d/05onboard-data\n' ;;
          *puppy_a.sfs*release-identity*) printf 'payload=lemonade-onebit-v2026.49\n' ;;
          *puppy_b.sfs*release-identity*) printf 'payload=lemonade-onebit-v2026.50\n' ;;
          *puppy_a.sfs*release-pub*) printf '%064d\n' 1 ;;
          *puppy_b.sfs*release-pub*) printf '%064d\n' 2 ;;
          *puppy_b.sfs*release-owned*) printf 'etc/init.d/05onboard-data\n' ;;
      esac; }
      "$@" ) ; }
printf 'aa  ./puppy_b.sfs\n' > "$tT/dir/SHA256SUMS"
[ "$(sf2 set_tag "$tT/dir" 2> "$tT/e1")" = v2026.50 ] && [ ! -s "$tT/e1" ]
check $? "set_tag: two puppy_*.sfs, SHA256SUMS names puppy_b.sfs -> b's identity (v2026.50), not ls head -1's a"
[ "$(sf2 installed_pub "$tT/dir" 2> "$tT/e2")" = "$(printf '%064d' 2)" ] && [ ! -s "$tT/e2" ]
check $? "installed_pub: the same record picks puppy_b.sfs's release key"
mkdir -p "$tT/one"; : > "$tT/one/puppy_a.sfs"
[ "$(sf2 set_tag "$tT/one" 2> "$tT/e3")" = v2026.49 ] && [ ! -s "$tT/e3" ]
check $? "set_tag: one puppy_*.sfs needs no record and is used (as before)"
rm -f "$tT/dir/SHA256SUMS"
[ -z "$(sf2 set_tag "$tT/dir" 2> "$tT/e4")" ] && grep -q "REFUSED:" "$tT/e4"
check $? "set_tag: two puppy_*.sfs and no SHA256SUMS -> no tag, REFUSED on stderr"
[ -z "$(sf2 installed_pub "$tT/dir" 2> "$tT/e5")" ] && grep -q "REFUSED:" "$tT/e5"
check $? "installed_pub: two puppy_*.sfs and no SHA256SUMS -> no key, REFUSED on stderr"
U=$tT/upper; mkdir -p "$U/etc/init.d"; printf 'hand edit\n' > "$U/etc/init.d/05onboard-data"
printf 'aa  ./puppy_b.sfs\n' > "$tT/dir/SHA256SUMS"
sf2 shadow_move_plan "$U" "$tT/dir" /nonexistent > "$tT/p1" 2> "$tT/p1.err"; rc=$?
[ $rc = 0 ] && grep -q "^plan: save layer moves, checked against the new release's etc/1bit/release-owned" "$tT/p1" &&
    grep -q "^plan: would move /etc/init.d/05onboard-data (file) out of the save layer" "$tT/p1" &&
    [ -f "$U/etc/init.d/05onboard-data" ]
check $? "shadow_move_plan: two puppy_*.sfs + SHA256SUMS naming b -> b's list is read, plan printed, nothing moved"
rm -f "$tT/dir/SHA256SUMS"
sf2 shadow_move_plan "$U" "$tT/dir" /nonexistent > "$tT/p2" 2> "$tT/p2.err"; rc=$?
[ $rc = 0 ] && grep -q "^plan: WARNING: the set's puppy_\*\.sfs cannot be told from its SHA256SUMS" "$tT/p2" &&
    grep -q "REFUSED:" "$tT/p2.err" && [ -f "$U/etc/init.d/05onboard-data" ]
check $? "shadow_move_plan: two puppy_*.sfs and no SHA256SUMS -> plan WARNING, nothing checked or moved"

echo "update_shadow_test: $([ $bad = 0 ] && echo ok || echo FAIL)"
[ $bad = 0 ]
