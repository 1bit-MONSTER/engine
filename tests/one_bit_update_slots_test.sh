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
# one_bit_update_slots_test.sh: the save-layer and target-slot decisions of os/v3/puppy/.../1bit-update, run as the
# real functions over fake /data layouts. No root, no mounts, no device, no VM: the script is sourced with
# ONEBIT_UPDATE_LIB=1, which defines its functions and returns before it touches anything.
#
# The boot-line rows at the end are engine#3374: the other slot's entry is built from the NEW release's own line
# (/1bit/cmdline, which mkimage.sh writes) with only this machine's keys from the running entry - not the running
# entry's line copied, which is what froze a release's kernel parameters at whatever the machine was installed with.
#
# The case the slots exist for is the SECOND update (engine#1334 review): after update 1 the machine runs from /1bit-alt,
# the save layer still lives in /1bit (the alt slot only links to it), so update 2 targets /1bit and must keep that
# layer as the machine's own, not refuse it as "another machine's state". update-gate.sh proves the boots on a VM;
# this proves the decision on every CI run.
#
# usage: tests/one_bit_update_slots_test.sh <repo root>
# shellcheck disable=SC2319,SC2154  # $? after a [ ] test is the point; save_slot/savename come from the sourced script
set -u
root=${1:?usage: one_bit_update_slots_test.sh <repo root>}
script=$root/os/v3/puppy/embed/usr/local/bin/1bit-update
[ -f "$script" ] || { echo "no $script"; exit 1; }

fail=0
check() { if [ "$2" = 0 ]; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
t=$(mktemp -d); trap 'rm -rf "$t"' EXIT

# one fresh data partition per case: /1bit holds the real layer (where 1bit-install put it), with a marker in it
fresh() { rm -rf "$t/data"; mkdir -p "$t/data/1bit/upup64rsave/upper/root"; echo boot1 > "$t/data/1bit/upup64rsave/upper/root/marker"; }

# shellcheck disable=SC1090
ONEBIT_UPDATE_LIB=1 . "$script"
check "the script sources as a library without running (ONEBIT_UPDATE_LIB=1)" 0
DATA=$t/data

# 1. first update: /1bit runs, the target is /1bit-alt, which gets a relative link to the shared layer
fresh; mkdir -p "$DATA/1bit-alt"
active=1bit
find_save_layer "$DATA" "$active"
[ "$save_slot" = 1bit ] && [ "$savename" = upup64rsave ]; check "update 1: the layer is found in /1bit" $?
why=$(prepare_target_layer "$DATA" 1bit-alt); check "update 1: /1bit-alt is accepted as the target" $?
link_target_layer "$DATA" 1bit-alt
[ "$(readlink "$DATA/1bit-alt/upup64rsave")" = ../1bit/upup64rsave ]; check "update 1: /1bit-alt links ../1bit/upup64rsave" $?

# 2. second update: the machine now runs /1bit-alt; the layer is still the real dir in /1bit; the target is /1bit
active=1bit-alt
find_save_layer "$DATA" "$active"
[ "$save_slot" = 1bit ]; check "update 2: the layer is still found in /1bit (a link reaches it, it does not hold it)" $?
why=$(prepare_target_layer "$DATA" 1bit); rc=$?
check "update 2: /1bit is accepted although it holds the layer - it is this machine's own (was: REFUSED) [$why]" $rc
link_target_layer "$DATA" 1bit
[ -d "$DATA/1bit/upup64rsave" ] && [ ! -L "$DATA/1bit/upup64rsave" ]; check "update 2: the layer is still a real directory" $?
[ ! -e "$DATA/1bit/upup64rsave/upup64rsave" ] && [ ! -L "$DATA/1bit/upup64rsave/upup64rsave" ]; check "update 2: no link was made inside the layer" $?
[ "$(cat "$DATA/1bit/upup64rsave/upper/root/marker")" = boot1 ]; check "update 2: the machine's state (boot-1 marker) is intact" $?
[ "$(readlink "$DATA/1bit-alt/upup64rsave")" = ../1bit/upup64rsave ]; check "update 2: the running slot's link is untouched" $?

# 3. third update: the machine runs /1bit again; back to /1bit-alt, whose link is replaced by an equal one
active=1bit
find_save_layer "$DATA" "$active"
why=$(prepare_target_layer "$DATA" 1bit-alt); check "update 3: /1bit-alt is accepted again" $?
link_target_layer "$DATA" 1bit-alt
[ "$(readlink "$DATA/1bit-alt/upup64rsave")" = ../1bit/upup64rsave ]; check "update 3: /1bit-alt links the shared layer again" $?

# 4. another machine's layer in the target is still refused - and the scan must not mistake it for ours
fresh; mkdir -p "$DATA/1bit-alt/upup64rsave2"
active=1bit
find_save_layer "$DATA" "$active"
[ "$save_slot" = 1bit ] && [ "$savename" = upup64rsave ]; check "a foreign layer in the other slot is not taken for the running one" $?
why=$(prepare_target_layer "$DATA" 1bit-alt); rc=$?
[ $rc -ne 0 ] && case $why in *"two layers cannot be merged"*) true ;; *) false ;; esac; check "a foreign real layer in the target is refused, by name [$why]" $?

# 5. a stale link in the target is replaced, not refused
fresh; mkdir -p "$DATA/1bit-alt"; ln -s ../nowhere/upup64rsave "$DATA/1bit-alt/upup64rsave"
active=1bit
find_save_layer "$DATA" "$active"
why=$(prepare_target_layer "$DATA" 1bit-alt); check "a stale link in the target is accepted" $?
[ ! -L "$DATA/1bit-alt/upup64rsave" ]; check "and removed before the new link is made" $?
link_target_layer "$DATA" 1bit-alt
[ "$(readlink "$DATA/1bit-alt/upup64rsave")" = ../1bit/upup64rsave ]; check "and the new link points at the shared layer" $?

# 6. a layer with THIS machine's NAME but a DIFFERENT directory is another machine's state, and must be refused.
# Regression guard for the identity test: `-ef` compares device+inode, so "same name" cannot pass for "same layer".
# (The older name-based form refused this too - it required the slot to match as well - so this arm guards the property,
# it does not separate the two implementations; measured by the #1385 review.)
fresh; mkdir -p "$DATA/1bit-alt/upup64rsave/upper/root"; echo other > "$DATA/1bit-alt/upup64rsave/upper/root/marker"
active=1bit
find_save_layer "$DATA" "$active"
[ "$save_slot" = 1bit ] && [ "$savename" = upup64rsave ]; check "a same-named layer in the other slot is not taken for ours" $?
why=$(prepare_target_layer "$DATA" 1bit-alt); rc=$?
[ $rc -ne 0 ] && case $why in *"two layers cannot be merged"*) true ;; *) false ;; esac
check "a same-named FOREIGN directory in the target is refused (name is not identity) [$why]" $?
[ "$(cat "$DATA/1bit-alt/upup64rsave/upper/root/marker")" = other ]; check "and its contents were not touched" $?

# 7. no layer at all leaves savename empty, which the install path refuses (pre-#1291 image)
rm -rf "$DATA"; mkdir -p "$DATA/1bit"
active=1bit
find_save_layer "$DATA" "$active"
[ -z "$savename" ]; check "a set with no real layer is found as none" $?

# 8. engine#3374: the other slot's boot line comes from the NEW release's own parameters, not from the running entry.
# The running entry is what 1bit-install wrote for the INSTALLED release: no printk.always_kmsg_dump=1, no pfix=, and
# this disk's UUID pin. The release carries the image's own line, whose UUIDs name the release stick's partition.
has() { case " $1 " in *" $2 "*) return 0 ;; esac; return 1; }
run='pmedia=usbhd pupsfs=UUID=disk 1bit.data=UUID=disk psubdir=1bit ttm.pages_limit=31457280 nvme.quirks=1e49:1081:dmapool_align_512 pfix=copy,nox console=ttyS0,115200 console=tty0'
rel='pmedia=usbhd pupsfs=UUID=stick 1bit.data=UUID=stick psubdir=1bit ttm.pages_limit=31457280 nvme.quirks=1e49:1081:dmapool_align_512 printk.always_kmsg_dump=1 pfix=copy,nox console=ttyS0,115200 console=tty0'
got=$(slot_params "$rel" "$run" 1bit-alt); rc=$?
[ "$rc" = 0 ] && has "$got" printk.always_kmsg_dump=1
check "the new release's ADDED parameter arrives on the other slot's line (printk.always_kmsg_dump=1)" $?
has "$got" pupsfs=UUID=disk && has "$got" 1bit.data=UUID=disk && ! has "$got" pupsfs=UUID=stick
check "and the machine's UUID pin replaces the release image's [$got]" $?
has "$got" psubdir=1bit-alt && ! has "$got" psubdir=1bit
check "and psubdir is the slot being written" $?
has "$got" pfix=nocopy,nox && ! has "$got" pfix=copy,nox
check "and pfix=copy (the live stick's) becomes pfix=nocopy, as 1bit-install writes for an installed disk" $?
has "$got" console=ttyS0,115200 && has "$got" console=tty0
check "the release's console order is taken as it is (the LAST console= is /dev/console)" $?

# engine#3940: a release that does not NAME a machine key keeps this machine's value for it. ttm.pages_limit is on the
# running line because a person added it; the release's line never mentions it, and it used to vanish on every update.
got=$(slot_params 'pmedia=usbhd psubdir=1bit pfix=nocopy,nox console=tty0' "$run" 1bit-alt)
has "$got" ttm.pages_limit=31457280 && has "$got" nvme.quirks=1e49:1081:dmapool_align_512
check "a machine-only parameter survives the update (ttm.pages_limit, nvme.quirks) [$got]" $?
has "$got" pupsfs=UUID=disk && has "$got" psubdir=1bit-alt
check "and it does not disturb this machine's keys" $?
[ "$(printf '%s' "$got" | tr ' ' '\n' | grep -c '^psubdir=')" = 1 ]
check "and the slot is named once" $?

# a key BOTH lines carry keeps the release's value and position (a release that changes a parameter of its own still
# arrives), and a key only the release has is appended where the release puts it
got=$(slot_params 'pmedia=usbhd psubdir=1bit ttm.pages_limit=41943040 log_buf_len=64M console=tty0' "$run" 1bit-alt)
has "$got" ttm.pages_limit=41943040 && ! has "$got" ttm.pages_limit=31457280
check "a key both lines set takes the release's value [$got]" $?
has "$got" log_buf_len=64M
check "and a release-only key arrives" $?

# a key the running line has but the updater does not know is NOT carried (it was never passed through, and an
# installed machine's default entry must not gain an unknown parameter): it is said instead. Under `sh` (dash) there is
# no $'\n': a bare `rd.break=premount` right after $_sp_run would then be glued into one token on the machine line and the
# filter would never see a whole-token match to drop - so the probe line ends at the machine line and rd.break is a
# token of its own. err goes under the test's own $t, not a fixed path in the shared /tmp.
got=$(slot_params 'pmedia=usbhd psubdir=1bit console=tty0' "$run"' rd.break=premount' 1bit-alt 2>"$t/3940-err.txt")
! has "$got" rd.break=premount
check "an unknown machine parameter is not carried into the default entry [$got]" $?
grep -q 'rd.break=premount' "$t/3940-err.txt"
check "and it is said, by name" $?




# and the arm bites: with the filter bypassed (a copy of the updater whose slot_param_known always says yes) the key IS
# carried, so the assertion above is not vacuous. A copy because the updater defines slot_param_known itself - a mutant
# injected before sourcing is overwritten, which is exactly what an earlier version of this arm silently measured.
m4="$t/mutant-filter.sh"
sed 's/^        pmedia|pfix|psubdir|pupsfs|1bit.data|/        *|&/' "$script" > "$m4" || exit 1
[ "$(sh -c 'ONEBIT_UPDATE_LIB=1 . "$1"; slot_param_known rd.break; echo $?' sh "$m4")" = 0 ] || { echo "FAIL the mutant copy does not bypass the filter"; bad=$((bad + 1)); }
sh -c 'ONEBIT_UPDATE_LIB=1 . "$1"; slot_params "$2" "$2 rd.break=premount" 1bit-alt' sh "$m4" 'pmedia=usbhd psubdir=1bit console=tty0' >/dev/null 2>&1
carried=$(sh -c 'ONEBIT_UPDATE_LIB=1 . "$1"; slot_params "$2" "$2 rd.break=premount" 1bit-alt' sh "$m4" 'pmedia=usbhd psubdir=1bit console=tty0' 2> /dev/null)
has "$carried" rd.break=premount
check "the probe above can fail: with the filter bypassed rd.break=premount reaches the entry [$carried]" $?

# pfix from the running line is never carried: the release's own pfix= case is the only writer of that key (it rewrites
# copy->nocopy for an installed disk), so a release without pfix must not inherit the running stick's pfix=copy
# the match is on the WHOLE token ($run carries `pfix=copy,nox`, so `has "$got" pfix=copy` is false either way), and a
# mutant copy of the updater with the pfix= skip removed proves it bites (review at 2eae6af7: it did not, M3).
got=$(slot_params 'pmedia=usbhd psubdir=1bit console=tty0' "$run" 1bit-alt)
! has "$got" pfix=copy,nox && ! has "$got" pfix=copy
check "a machine's pfix=copy,nox is not carried into the installed entry [$got]" $?
m5="$t/mutant-pfix.sh"
sed 's/^                psubdir=\*|pupsfs=\*|1bit.data=\*|pfix=\*) continue ;;$/                psubdir=*|pupsfs=*|1bit.data=*) continue ;;/' "$script" > "$m5" || exit 1
# the mutant must carry it and the real updater must not, from the SAME input: the release names no pfix and the running
# stick's is pfix=copy,nox (never pfix=nocopy, which the release-less path would legitimately produce)
m_rel='pmedia=usbhd psubdir=1bit console=tty0'
m_run='pmedia=usbhd pupsfs=UUID=disk 1bit.data=UUID=disk psubdir=1bit pfix=copy,nox ttm.pages_limit=31457280 console=tty0'
mut_pfix=$(sh -c 'ONEBIT_UPDATE_LIB=1 . "$1"; slot_params "$2" "$3" 1bit-alt' sh "$m5" "$m_rel" "$m_run" 2> /dev/null)
real_pfix=$(slot_params "$m_rel" "$m_run" 1bit-alt 2> /dev/null)
has "$mut_pfix" pfix=copy,nox && ! has "$real_pfix" pfix=copy,nox
check "and the arm above can fail: without the pfix= skip the running stick's pfix=copy,nox reaches the entry [${mut_pfix##*console=tty0 }]" $?
[ "$([ -n "$mut_pfix" ] && printf carried)" = carried ] && [ -n "$mut_pfix" ] || { echo "FAIL the pfix mutant produced nothing"; bad=$((bad + 1)); }

# a bare flag on the machine line is not carried into an installed entry, and is said
bl_odd="pmedia=usbhd pupsfs=UUID=disk psubdir=1bit pfix=nocopy,nox console=tty0 quiet ro"
got=$(slot_params 'pmedia=usbhd psubdir=1bit console=tty0' "$bl_odd" 1bit-alt 2>"$t/3940-flag.txt")
! has "$got" quiet && ! has "$got" ro
check "a bare flag is not carried [$got]" $?
grep -q 'quiet' "$t/3940-flag.txt"
check "and it is said" $?

# a repeatable key both lines carry keeps the release's value, and the machine's differing one is said
rep_odd='pmedia=usbhd pupsfs=UUID=disk psubdir=1bit pfix=nocopy,nox console=ttyS0,115200'
got=$(slot_params 'pmedia=usbhd psubdir=1bit console=tty0' "$rep_odd" 1bit-alt 2>"$t/3940-rep.txt")
has "$got" console=tty0 && ! has "$got" console=ttyS0,115200
check "the release's console= wins [$got]" $?
grep -q 'console=ttyS0,115200' "$t/3940-rep.txt"
check "and the value it displaced is said" $?

# duplicates ON the machine line do not reach the entry twice
dup_odd='pmedia=usbhd pupsfs=UUID=disk 1bit.data=UUID=disk psubdir=1bit pfix=nocopy,nox nvme.quirks=A nvme.quirks=B'
got=$(slot_params 'pmedia=usbhd psubdir=1bit console=tty0' "$dup_odd" 1bit-alt)
[ "$(printf '%s' "$got" | tr ' ' '\n' | grep -c '^nvme.quirks=')" = 1 ]
check "a key repeated on the machine line reaches the entry once [$got]" $?

# a release that names a parameter of its own line with a value that is gone from a later release: not our business to
# resurrect it from the running line if the running line never had it either
run_no_ttm='pmedia=usbhd pupsfs=UUID=disk psubdir=1bit pfix=nocopy,nox console=tty0'
got=$(slot_params 'pmedia=usbhd psubdir=1bit console=tty0' "$run_no_ttm" 1bit-alt)
! has "$got" ttm.pages_limit
check "nothing is invented for a key neither line carries [$got]" $?

# the release's line may be the whole grub line, which is what a person copies out of an image's grub.cfg
printf 'linux /1bit/vmlinuz pmedia=usbhd psubdir=1bit log_buf_len=64M\r\n' > "$t/cmdline-full"
[ "$(release_headless "$t/cmdline-full")" = "pmedia=usbhd psubdir=1bit log_buf_len=64M" ]
check "release_headless reads a grub 'linux <kernel> <params>' line (CRLF included)" $?
printf '# the release'"'"'s boot line\n\npmedia=usbhd psubdir=1bit log_buf_len=64M\n' > "$t/cmdline-bare"
[ "$(release_headless "$t/cmdline-bare")" = "pmedia=usbhd psubdir=1bit log_buf_len=64M" ]
check "and a bare parameters line (blank and # lines skipped)" $?
[ -z "$(release_headless "$t/no-such-file")" ] && [ -z "$(release_headless "$t")" ]
check "a release that carries no /1bit/cmdline reads as no line" $?

# no release line: the running entry's parameters are copied (the pre-#3374 behaviour), and the update warns
[ "$(slot_params '' "$run" 1bit-alt)" = "pmedia=usbhd pupsfs=UUID=disk 1bit.data=UUID=disk psubdir=1bit-alt ttm.pages_limit=31457280 nvme.quirks=1e49:1081:dmapool_align_512 pfix=nocopy,nox console=ttyS0,115200 console=tty0" ]
check "a release with no line falls back to the running entry's parameters, psubdir rewritten" $?

# a release that pins the data partition and a running line without the pin: refused, with the reason named
why=$(slot_params 'pmedia=usbhd pupsfs=UUID=stick 1bit.data=UUID=stick psubdir=1bit console=tty0' 'pmedia=usbhd psubdir=1bit' 1bit-alt); rc=$?
[ "$rc" -ne 0 ] && case $why in *pupsfs=*) true ;; *) false ;; esac
check "a release pin naming a key the running entry cannot fill in is refused, by name [$why]" $?

# a release that drops the pin still gets this machine's (an installed disk boots by it)
got=$(slot_params 'pmedia=usbhd psubdir=1bit log_buf_len=64M console=tty0' "$run" 1bit-alt)
has "$got" pupsfs=UUID=disk && has "$got" 1bit.data=UUID=disk
check "a release that drops the pin still gets this machine's (the installed disk boots by it) [$got]" $?

# ── engine#3909: an install on another disk (the release stick's updater) ──────────────────────────────────
# the slot the install boots is its GRUB default's; anything else is refused, not guessed
cfg=$t/grub.cfg
mk_cfg() {   # <default> <entries...>: one menuentry per arg, each arg the psubdir (or "custom" for a chainloader)
    d=$1; shift
    { echo "set timeout=8"; echo "set default=$d"
      for e in "$@"; do
          echo "menuentry \"$e\" {"
          case $e in custom) echo "    chainloader /EFI/other/grubx64.efi" ;;
                     *-serial) echo "    linux /${e%-serial}/vmlinuz pupsfs=UUID=x psubdir=${e%-serial} 1bit.serial=1" ;;
                     *) echo "    linux /$e/vmlinuz pupsfs=UUID=x psubdir=$e pfix=nocopy,nox" ;; esac
          echo "    initrd /x"; echo "}"
      done; } > "$cfg"
}
mk_cfg 0 1bit 1bit 1bit 1bit-serial 1bit-alt 1bit-alt-serial
[ "$(target_default_slot "$cfg")" = 1bit ]; check "3909: default 0 on a fresh install -> /1bit is running" $?
# strixhalo's ESP (the hardware proof): 7 entries, default=4 = /1bit-alt headless, one of them a custom entry
mk_cfg 4 1bit 1bit 1bit 1bit-serial 1bit-alt 1bit-alt-serial custom
[ "$(target_default_slot "$cfg")" = 1bit-alt ]; check "3909: default=4 of 7 entries with a custom one -> /1bit-alt is running" $?
mk_cfg 6 1bit 1bit 1bit 1bit-serial 1bit-alt 1bit-alt-serial custom
why=$(target_default_slot "$cfg"); rc=$?
[ "$rc" != 0 ] && case $why in *"not one of the two 1bit slots"*) true ;; *) false ;; esac
check "3909: a default on a custom (non-1bit) entry is refused, not guessed [$why]" $?
mk_cfg 9 1bit 1bit-alt
why=$(target_default_slot "$cfg"); [ $? != 0 ]; check "3909: a default past the last entry is refused [$why]" $?
mk_cfg saved 1bit 1bit-alt
why=$(target_default_slot "$cfg"); [ $? != 0 ]; check "3909: a non-numeric default (saved) is refused [$why]" $?
printf 'set default=0\nmenuentry "x" {\n    linux /x/vmlinuz psubdir=other\n}\n' > "$cfg"
why=$(target_default_slot "$cfg"); [ $? != 0 ]; check "3909: a psubdir that is neither slot is refused [$why]" $?
why=$(target_default_slot "$t/nope.cfg"); [ $? != 0 ]; check "3909: no grub.cfg is refused" $?
# #3910 review B1: a submenu makes GRUB's count and ours disagree (default=3 boots /1bit-alt, our count said /1bit): refused
{ echo "set default=3"
  echo 'menuentry "h" {'; echo "    linux /1bit/vmlinuz psubdir=1bit pfix=nocopy,nox"; echo "}"
  echo 'menuentry "d" {'; echo "    linux /1bit/vmlinuz psubdir=1bit pfix=nocopy"; echo "}"
  echo 'submenu "more" {'
  echo '  menuentry "i" {'; echo "    linux /1bit/vmlinuz psubdir=1bit 1bit.installer=1"; echo "  }"
  echo '  menuentry "s" {'; echo "    linux /1bit/vmlinuz psubdir=1bit 1bit.serial=1"; echo "  }"
  echo "}"
  echo 'menuentry "alt" {'; echo "    linux /1bit-alt/vmlinuz psubdir=1bit-alt pfix=nocopy,nox"; echo "}"; } > "$cfg"
why=$(target_default_slot "$cfg"); rc=$?
[ "$rc" != 0 ] && case $why in *submenu*) true ;; *) false ;; esac
check "3909 review B1: a grub.cfg with a submenu is refused, not mis-counted [$why]" $?
# normal mode counts the same menuentry lines, so the same cfg must be refused there rather than silently mis-indexed:
# before this arm, slot_index answered 3 on it - the NESTED serial entry, where GRUB's entry 3 is the "alt" one
[ -z "$(slot_index 1bit serial)" ] && [ -z "$(slot_index 1bit headless)" ]
check "review B1, normal mode: slot_index names no entry on a cfg with a submenu (was: 3, the nested serial entry)" $?
case $(grub_submenu_refusal "$cfg") in *submenu*) true ;; *) false ;; esac
check "review B1, normal mode: and it is the reason the --target-data path gives, from the same helper" $?
# and a cfg with no submenu still indexes exactly as GRUB counts (the helper must not refuse an ordinary install)
mk_cfg 0 1bit 1bit 1bit 1bit-serial 1bit-alt 1bit-alt-serial
[ "$(slot_index 1bit headless)" = 0 ] && [ "$(slot_index 1bit serial)" = 3 ] && [ "$(slot_index 1bit-alt headless)" = 4 ]
check "review B1, normal mode: a cfg without a submenu still indexes as GRUB counts (0 / 3 / 4)" $?
[ -z "$(grub_submenu_refusal "$cfg")" ]; check "review B1, normal mode: ...and the refusal stays out of its way" $?
# #3910 review B2: --target-data with no known boot partition fails closed, before it looks at the target at all
: > "$t/mounts"
out=$( (ONEBIT_PROC_MOUNTS=$t/mounts LOG=/dev/null; target_mount /dev/null) 2>&1 ); rc=$?
[ "$rc" = 2 ] && case $out in *"cannot tell which disk this system booted from"*) true ;; *) false ;; esac
check "3909 review B2: no /data and no dev_save mounted -> refused before any mount [$out]" $?
# #3910 review: tags that do not parse are refused unless --force (an old rc-2026-10-30b identity)
set_tag() { case $1 in *new*) echo "$NEWTAG" ;; *) echo "$OLDTAG" ;; esac; }
NEWTAG=v2026.50 OLDTAG=rc-2026-10-30b; why=$(target_version_check /new /old ''); rc=$?
[ "$rc" != 0 ] && case $why in *"release order unknown"*) true ;; *) false ;; esac
check "3909 review: an unparseable installed tag is refused loudly [$why]" $?
why=$(target_version_check /new /old 1); check "3909 review: ...and written with --force [$why]" $?
NEWTAG=v2026.50 OLDTAG=; why=$(target_version_check /new /old ''); [ $? != 0 ]; check "3909 review: no identity on the install is refused without --force" $?
# #3910 review: the default an update/rollback leaves is recorded, and --rollback restores that exact entry
fresh; mk_cfg 5 1bit 1bit 1bit 1bit-serial 1bit-alt 1bit-alt-serial
active=1bit-alt; record_default; [ "$(cat "$DATA/.1bit-update-prev-default")" = "1bit-alt 5" ]
check "3909 review: the update records the default it leaves (/1bit-alt's SERIAL entry 5)" $?
[ "$(recorded_index 1bit-alt)" = 5 ]; check "3909 review: --rollback to /1bit-alt restores entry 5 exactly, not the headless 4" $?
[ -z "$(recorded_index 1bit)" ]; check "3909 review: a record for another slot is not used (the slot rule applies)" $?
mk_cfg 5 1bit 1bit 1bit 1bit-serial 1bit-alt 1bit
[ -z "$(recorded_index 1bit-alt)" ]; check "3909 review: a recorded entry that no longer boots that slot is not used" $?
# a stale or edited record naming the install-to-a-disk (2) or stick-updater (3) entry - both carry psubdir=1bit - or the
# desktop (1) is not restored: only the slot's headless or serial entry is
{ echo "set default=0"
  for e in "h|pfix=nocopy,nox" "d|pfix=nocopy" "i|pfix=nocopy,nox 1bit.installer=1" "u|pfix=copy,nox 1bit.updater=1" "s|pfix=nocopy,nox 1bit.serial=1"; do
      echo "menuentry \"${e%%|*}\" {"; echo "    linux /1bit/vmlinuz psubdir=1bit ${e#*|}"; echo "}"; done
  echo 'menuentry "ah" {'; echo "    linux /1bit-alt/vmlinuz psubdir=1bit-alt pfix=nocopy,nox"; echo "}"
  echo 'menuentry "as" {'; echo "    linux /1bit-alt/vmlinuz psubdir=1bit-alt pfix=nocopy,nox 1bit.serial=1"; echo "}"; } > "$cfg"
for r in 1 2 3; do
    echo "1bit $r" > "$DATA/.1bit-update-prev-default"
    [ -z "$(recorded_index 1bit 2> /dev/null)" ]; check "3909 review: a record of entry $r (desktop/installer/updater, psubdir=1bit) is not restored" $?
done
echo "1bit 4" > "$DATA/.1bit-update-prev-default"; [ "$(recorded_index 1bit)" = 4 ]; check "3909 review: a record of /1bit's serial entry (4) is restored" $?
echo "1bit 0" > "$DATA/.1bit-update-prev-default"; [ "$(recorded_index 1bit)" = 0 ]; check "3909 review: a record of /1bit's headless entry (0) is restored" $?
sed -i 's/^set default=.*/set default=2/' "$cfg"; active=1bit; record_default > /dev/null
[ ! -e "$DATA/.1bit-update-prev-default" ]; check "3909 review: a default on the installer entry is not recorded" $?
sed -i 's/^set default=.*/set default=6/' "$cfg"; active=1bit-alt; record_default > /dev/null
[ "$(cat "$DATA/.1bit-update-prev-default")" = "1bit-alt 6" ]; check "3909 review: a default on /1bit-alt's serial entry (6) is recorded" $?

# release order: a downgrade is refused unless forced, equal and newer pass (set_tag stubbed: no SFS here)
set_tag() { case $1 in *new*) echo "$NEWTAG" ;; *) echo "$OLDTAG" ;; esac; }
NEWTAG=v2026.50 OLDTAG=v2026.49; why=$(target_version_check /new /old ''); check "3909: v2026.50 over v2026.49 is allowed [$why]" $?
NEWTAG=v2026.49 OLDTAG=v2026.50; why=$(target_version_check /new /old ''); rc=$?
[ "$rc" != 0 ] && case $why in *downgrade*) true ;; *) false ;; esac; check "3909: v2026.49 over v2026.50 is refused as a downgrade [$why]" $?
why=$(target_version_check /new /old 1); check "3909: ...unless --force [$why]" $?
NEWTAG=v2026.50 OLDTAG=v2026.50; target_version_check /new /old '' > /dev/null; check "3909: the same release again is allowed" $?
NEWTAG=v2026.50-rc1 OLDTAG=v2026.50; why=$(target_version_check /new /old ''); [ $? != 0 ]; check "3909: an rc of the installed release is older: refused" $?
# a --dry-run never removes a stale link in the target
fresh; mkdir -p "$DATA/1bit-alt"; ln -s ../1bit/gone "$DATA/1bit-alt/upup64rsave"
active=1bit; find_save_layer "$DATA" "$active"
prepare_target_layer "$DATA" 1bit-alt check > /dev/null; [ -L "$DATA/1bit-alt/upup64rsave" ]; check "3909: the check form (--dry-run) leaves a stale link in place" $?
# and the refusal of a target slot with its own save layer is the same in both forms
fresh; mkdir -p "$DATA/1bit-alt/upup64rsave"
active=1bit; find_save_layer "$DATA" "$active"
why=$(prepare_target_layer "$DATA" 1bit-alt check); [ $? != 0 ]; check "3909: a target slot with its own save layer is refused by the check form too [$why]" $?

[ $fail = 0 ] && echo "one_bit_update_slots: ok" || echo "one_bit_update_slots: FAILED"
exit $fail
