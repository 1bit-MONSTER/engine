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
# engine#3914: an install being updated from a release STICK must check the stick's set signature against ITS OWN
# release key before it writes a byte. #3909 was hash-only: SHA256SUMS proves the set is not damaged, not that it is
# the release's - whoever rewrites the set rewrites its SHA256SUMS. The signature is made at the cut
# (os/v3/puppy/mkimage.sh, tools/release_sign.py sign --domain stick-set) and checked here by
# 1bit-update's target_set_verify against etc/1bit/release-pub read OUT OF THE INSTALLED SLOT's puppy_*.sfs.
#
# Sourced with ONEBIT_UPDATE_LIB=1 over throwaway keys generated in this run: the real release key is never touched,
# and neither is any root-only path. No disk, no mount, no GPU.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
u=$here/os/v3/puppy/embed/usr/local/bin/1bit-update
rs=$here/tools/release_sign.py
command -v python3 > /dev/null || { echo "update_stick_sig_test: skip (no python3)"; exit 77; }
if ! command -v mksquashfs > /dev/null 2>&1 || ! command -v unsquashfs > /dev/null 2>&1; then
    echo "update_stick_sig_test: skip (needs mksquashfs/unsquashfs to make the slot's puppy SFS)"
    exit 77
fi
t=$(mktemp -d) || exit 1
bad=0
trap 'rm -rf "${t:?}"' EXIT
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; bad=$((bad + 1)); fi; }
mkdir -p "$t/work"

# ── three throwaway keys: the release key, another key (a rewritten stick), and a dev key ─────────────────────
key() {  # <name>: writes <t>/<name>.seed and <t>/<name>.pub (hex)
    python3 -I -c 'import os, sys; open(sys.argv[1], "w").write(os.urandom(32).hex() + "\n")' "$t/$1.seed"
    python3 -I "$rs" pubkey "$t/$1.seed" > "$t/$1.pub"
}
key release; key other; key dev; key old   # old = the RETIRED npu-v2 key a v2026.49 install trusts

# ── a frugal set on the stick, signed at the cut ───────────────────────────────────────────────────────────────
sfs() {  # <slot dir> <extra file under etc/1bit, or empty>: a real that slot's puppy SFS carrying that file
    mkdir -p "$1/etc/1bit"
    printf 'payload=lemonade-onebit-v2026.50\n' > "$1/etc/1bit/release-identity"
    if [ -n "$2" ]; then cp "$2" "$1/etc/1bit/release-pub"; fi
    mksquashfs "$1" "$1/puppy_test.sfs" -quiet -noappend > /dev/null 2>&1 || exit 1
    rm -rf "$1/etc"
}
set_of() {  # <dir> <sfs>: the set's files and its SHA256SUMS, as mkimage.sh writes them
    mkdir -p "$1"; cp "$2" "$1/puppy_test.sfs"
    echo "kernel" > "$1/vmlinuz"; echo "initrd" > "$1/initrd.gz"
    ( cd "$1" && sha256sum vmlinuz initrd.gz ./puppy_test.sfs > SHA256SUMS ) || exit 1
}
sign_set() {  # <set> <seed> <key-id>
    python3 -I "$rs" sign "$1/SHA256SUMS" --key "$2" --key-id "$3" --domain stick-set > /dev/null 2>&1
}

sfs "$t/slot-good" "$t/release.pub"      # an install cut with the release key (v2026.50)
sfs "$t/slot-old" ''                     # an install that predates it: no etc/1bit/release-pub
sfs "$t/slot-other" "$t/dev.pub"         # an install trusting a DIFFERENT key
sfs "$t/slot-v49" "$t/old.pub"           # a v2026.49 install: the retired npu-v2 key in etc/1bit/release-pub

set_of "$t/unsigned" "$t/slot-good/puppy_test.sfs"                    # an image cut without RELEASE_KEY
set_of "$t/signed" "$t/slot-good/puppy_test.sfs"; sign_set "$t/signed" "$t/release.seed" test-v1
set_of "$t/foreign" "$t/slot-good/puppy_test.sfs"; sign_set "$t/foreign" "$t/other.seed" evil
set_of "$t/rewritten" "$t/slot-good/puppy_test.sfs"; sign_set "$t/rewritten" "$t/dev.seed" test-v1
printf '%0128d\n' 0 >> "$t/rewritten/SHA256SUMS"           # changed AFTER signing

tsv() {  # <set> <installed slot> [allow]: target_set_verify's line in $t/why, its exit status returned
    ( ONEBIT_UPDATE_LIB=1 LOG=/dev/null WORK="$t/work" ONEBIT_UPDATE_VERIFIER="$rs"
      . "$u"; target_set_verify "$@" ) > "$t/why" 2>&1
}

tsv "$t/signed" "$t/slot-good"; check $? "a set signed with the release key, checked with the install's key: written"
grep -q '^signature: SHA256SUMS.sig verified with the installed system.s release key (test-v1)$' "$t/why"
check $? "  ...and it says so, with the key id ($(cat "$t/why"))"

tsv "$t/signed" "$t/slot-other"; r=$?
[ "$r" = 1 ] && grep -q "does not verify with the installed system's release key" "$t/why"
check $? "the install trusts another key: refused"

tsv "$t/foreign" "$t/slot-good"; r=$?
[ "$r" = 1 ] && grep -q "does not verify with the installed system's release key" "$t/why"
check $? "a set signed by ANOTHER key (a rewritten stick): refused"

tsv "$t/rewritten" "$t/slot-good"; r=$?
[ "$r" = 1 ] && grep -q "does not verify with the installed system's release key" "$t/why"
check $? "a set changed after it was signed: refused"

tsv "$t/rewritten" "$t/slot-good" 1; r=$?
[ "$r" = 1 ]; check $? "--allow-unsigned does NOT waive a BAD signature (rc $r)"

tsv "$t/unsigned" "$t/slot-good"; r=$?
[ "$r" = 1 ] && grep -q "carries no SHA256SUMS.sig" "$t/why"; check $? "a set with no signature: refused when the install has a key"

tsv "$t/unsigned" "$t/slot-good" 1; r=$?
[ "$r" = 0 ] && grep -q "^signature: unsigned - the set carries no SHA256SUMS.sig" "$t/why"
check $? "--allow-unsigned: a dev stick's unsigned set is written, and said to be unsigned (rc $r)"

tsv "$t/signed" "$t/slot-old"; r=$?
[ "$r" = 1 ] && grep -q "carries no release public key" "$t/why"
check $? "an install that predates the release key: refused, it cannot check the signature"

tsv "$t/signed" "$t/slot-old" 1; r=$?
[ "$r" = 0 ] && grep -q "^signature: unsigned - the installed system carries no" "$t/why"
check $? "--allow-unsigned: such an install takes the set, and says it could not check it (rc $r)"

# the slot read itself: the key out of a real puppy_*.sfs, the same unsquashfs line set_tag uses
pub=$( ( ONEBIT_UPDATE_LIB=1 LOG=/dev/null . "$u"; installed_pub "$t/slot-good" ) )
[ "$pub" = "$(cat "$t/release.pub")" ]; check $? "the install's key is read out of its puppy_*.sfs"
pub=$( ( ONEBIT_UPDATE_LIB=1 LOG=/dev/null . "$u"; installed_pub "$t/slot-old" ) )
[ -z "$pub" ]; check $? "an install with no release-pub in its SFS reads as no key"

# the domain: a RELEASE signature (the image's own SHA256SUMS.sig) is not a set signature, even with the right key
cp "$t/signed/SHA256SUMS" "$t/signed2" 2> /dev/null || true
( cd "$t/signed" && cp SHA256SUMS sums.copy )
python3 -I "$rs" sign "$t/signed/sums.copy" --key "$t/release.seed" --key-id test-v1 > /dev/null 2>&1   # domain release
mv -f "$t/signed/sums.copy.sig" "$t/signed/SHA256SUMS.sig"
tsv "$t/signed" "$t/slot-good"; r=$?
[ "$r" = 1 ] && grep -q "does not verify" "$t/why"
check $? "a release-domain signature beside the set is NOT accepted as the set's (rc $r)"

# ── engine#3935: a v2026.49 install and a release-v3 set, and the operator's one-time re-key ─────────────────────
# The v49 machine trusts the retired npu-v2 key, so a v2026.50 set signed with release-v3 verifies against nothing it
# has - and there is no way to re-key it in place. ONEBIT_UPDATE_PUB names the key to check THIS run against.
# Its own set: the domain row above repointed $t/signed's .sig at a release-domain signature.
set_of "$t/v3set" "$t/slot-good/puppy_test.sfs"; sign_set "$t/v3set" "$t/release.seed" release-v3

tsv "$t/v3set" "$t/slot-v49"; r=$?
[ "$r" = 1 ] && grep -q "does not verify with the installed system's release key" "$t/why"
check $? "a v2026.49 install and a release-v3 set: refused without the override (rc $r)"

tsv "$t/v3set" "$t/slot-v49" 1; r=$?
[ "$r" = 1 ]; check $? "--allow-unsigned does NOT waive it either: the signature is there and wrong (rc $r)"

( ONEBIT_UPDATE_LIB=1 LOG=/dev/null WORK="$t/work" ONEBIT_UPDATE_VERIFIER="$rs" ONEBIT_UPDATE_PUB="$t/release.pub"
  . "$u"; target_set_verify "$t/v3set" "$t/slot-v49" ) > "$t/why" 2>&1; r=$?
[ "$r" = 0 ] && grep -q '^signature: SHA256SUMS.sig verified with the key given in ONEBIT_UPDATE_PUB' "$t/why"
check $? "ONEBIT_UPDATE_PUB: the v2026.49 install takes the release-v3 set (rc $r)"

grep -q "1bit-update: OVERRIDE: checking this set against ONEBIT_UPDATE_PUB=$t/release.pub, NOT against the installed system's own key" "$t/why"
check $? "  ...and the run says which key checked it, on stderr, loudly"

# the override is not a shortcut past the signature: a set signed by another key, or changed after signing, stays out
( ONEBIT_UPDATE_LIB=1 LOG=/dev/null WORK="$t/work" ONEBIT_UPDATE_VERIFIER="$rs" ONEBIT_UPDATE_PUB="$t/release.pub"
  . "$u"; target_set_verify "$t/foreign" "$t/slot-v49" ) > "$t/why" 2>&1; r=$?
[ "$r" = 1 ] && grep -q "does not verify with the key given in ONEBIT_UPDATE_PUB" "$t/why"
check $? "a set signed by ANOTHER key is refused even with the override (rc $r)"

( ONEBIT_UPDATE_LIB=1 LOG=/dev/null WORK="$t/work" ONEBIT_UPDATE_VERIFIER="$rs" ONEBIT_UPDATE_PUB="$t/release.pub"
  . "$u"; target_set_verify "$t/rewritten" "$t/slot-v49" ) > "$t/why" 2>&1; r=$?
[ "$r" = 1 ] && grep -q "does not verify with the key given in ONEBIT_UPDATE_PUB" "$t/why"
check $? "a set changed after signing is refused even with the override (rc $r)"

# and it fails closed on a bad override rather than falling back to the installed key
( ONEBIT_UPDATE_LIB=1 LOG=/dev/null WORK="$t/work" ONEBIT_UPDATE_VERIFIER="$rs" ONEBIT_UPDATE_PUB="$t/missing.pub"
  . "$u"; target_set_verify "$t/v3set" "$t/slot-v49" ) > "$t/why" 2>&1; r=$?
[ "$r" = 1 ] && grep -q "ONEBIT_UPDATE_PUB=$t/missing.pub is not a readable public key" "$t/why"
check $? "a ONEBIT_UPDATE_PUB that is not a file is refused, not ignored (rc $r)"

printf 'not a key\n' > "$t/garbage.pub"
( ONEBIT_UPDATE_LIB=1 LOG=/dev/null WORK="$t/work" ONEBIT_UPDATE_VERIFIER="$rs" ONEBIT_UPDATE_PUB="$t/garbage.pub"
  . "$u"; target_set_verify "$t/v3set" "$t/slot-v49" ) > "$t/why" 2>&1; r=$?
[ "$r" = 1 ] && grep -q "does not hold an ed25519 public key" "$t/why"
check $? "a ONEBIT_UPDATE_PUB that is not a key is refused (rc $r)"

# unset means the installed key: the same set against the same machine still goes by what the machine trusts
tsv "$t/v3set" "$t/slot-good"; r=$?
[ "$r" = 0 ] && ! grep -q 'OVERRIDE' "$t/why"
check $? "with no override the installed key is still the one that decides, and nothing is said about a key it did not use (rc $r)"

grep -q -- '--allow-unsigned' "$u" && grep -q "target_set_verify" "$u"; check $? "the script carries the flag and the check"

# ── engine#3914 review: the parameters that land on the INSTALLED machine's default entry ────────────────────────
# slot_params builds that entry from the set's /1bit/cmdline, so only keys this image's own generator writes pass
# (slot_param_known); an `init=`, `module.sig_enforce=0` or `rd.break` in a release's line would be a root shell on
# the installed machine's next boot.
# "nothing dropped" below is asserted as "nothing DROPPED": the helper may SAY that a key both lines name takes
# the release's value (engine#3940 review, _sp_rdiffer) - that is information, not a loss, and the two messages
# are told apart by wording, so an arm still fails if the informational one ever replaces a real drop.
sp() {  # <release line> <running line>: slot_params' parameters on stdout, what it says on $t/sp.err
    ( ONEBIT_UPDATE_LIB=1 LOG=/dev/null WORK="$t/work" . "$u"; slot_params "$1" "$2" 1bit-alt ) > "$t/sp.out" 2> "$t/sp.err"
}
run_line='pmedia=atahd pupsfs=UUID=inst 1bit.data=UUID=inst psubdir=1bit log_buf_len=32M pfix=nocopy,nox console=tty0'

sp 'pmedia=usbhd pupsfs=UUID=stick 1bit.data=UUID=stick psubdir=1bit ttm.pages_limit=31457280 pfix=copy,nox' "$run_line"; r=$?
[ "$r" = 0 ] && grep -q "ttm.pages_limit=31457280" "$t/sp.out" && grep -q "psubdir=1bit-alt" "$t/sp.out" &&
    grep -q "pupsfs=UUID=inst" "$t/sp.out" && grep -q "pfix=nocopy" "$t/sp.out" &&
    ! grep -q "dropped so they never reach\|does not know and so does not carry\|not carried into" "$t/sp.err"
check $? "a release line of the image's own keys: passed through, the machine's keys substituted, nothing dropped (rc $r)"

sp 'pmedia=usbhd init=/bin/sh module.sig_enforce=0 rd.break psubdir=1bit console=tty0' "$run_line"; r=$?
[ "$r" = 0 ] && ! grep -qE "init=|sig_enforce|rd.break" "$t/sp.out" &&
    grep -q "pmedia=usbhd" "$t/sp.out" && grep -q "console=tty0" "$t/sp.out" &&
    grep -q "dropped so they never reach" "$t/sp.err"
check $? "a release line carrying init=, module.sig_enforce=0 and rd.break: dropped and said, the known keys still written (rc $r)"

# ...and the other direction: a key THIS MACHINE's line carries that the updater does not know must not be carried
# either. The run_line above holds only known keys, so without this arm the running-line half of the filter could be
# removed -- carrying an init= or an rd.break from the installed machine's own entry into its new one -- and every
# arm above would still pass (measured: mutant M2 removing that branch kept the suite green).
sp 'pmedia=usbhd psubdir=1bit console=tty0' 'pmedia=atahd init=/bin/sh rd.break psubdir=1bit console=tty0' ; r=$?
[ "$r" = 0 ] && ! grep -qE "init=/bin/sh|rd.break" "$t/sp.out" &&
    grep -q "pmedia=usbhd" "$t/sp.out" && grep -q "subdir=1bit-alt" "$t/sp.out" &&
    grep -q "not carried into" "$t/sp.err"
check $? "a machine's own line carrying init=/bin/sh and rd.break: not carried into the entry it gets (rc $r)"

# mkimage.sh's headless= line, key for key: every one of them is known, so a release line carrying ONLY them loses
# nothing - the helper may still say it kept the release's value for a key both lines name, which is not a loss
r=0
sp 'pmedia=usbhd ttm.pages_limit=31457280 ttm.page_pool_size=31457280 amdgpu.cwsr_enable=0 log_buf_len=32M scsi_mod.scan=sync printk.always_kmsg_dump=1 nvme.quirks=1e49:1081:dmapool_align_512 pfix=copy,nox console=ttyS0,115200 console=tty0' "$run_line" || r=1
if [ -s "$t/sp.err" ]; then
    grep -q "dropped so they never reach\|does not know and so does not carry\|not carried into\|pfix takes" "$t/sp.err" && r=1
fi
for k in pmedia=usbhd ttm.pages_limit=31457280 ttm.page_pool_size=31457280 amdgpu.cwsr_enable=0 log_buf_len=32M scsi_mod.scan=sync printk.always_kmsg_dump=1 'nvme.quirks=1e49:1081:dmapool_align_512'; do
    grep -q "$k" "$t/sp.out" || r=1
done
check $r "every key mkimage.sh's headless= writes is known: the image's own line drops nothing"

# -- pfix carries a value LIST, so the key being known is not enough: `rdsh` in it is a woof-CE rescue shell --
sp 'pmedia=usbhd pfix=rdsh psubdir=1bit console=tty0' "$run_line"; r=$?
[ "$r" = 0 ] && ! grep -q "pfix=" "$t/sp.out" && grep -q "pfix takes copy, nocopy, nox" "$t/sp.err" &&
    grep -q ": rdsh" "$t/sp.err" && grep -q "pmedia=usbhd" "$t/sp.out"
check $? "pfix=rdsh (a woof-CE rescue shell): dropped and said, the rest of the line still written (rc $r)"

sp 'pmedia=usbhd pfix=copy,rdsh psubdir=1bit console=tty0' "$run_line"; r=$?
[ "$r" = 0 ] && grep -q "pfix=nocopy" "$t/sp.out" && ! grep -q "rdsh" "$t/sp.out" &&
    grep -q ": rdsh" "$t/sp.err"
check $? "pfix=copy,rdsh: copy becomes nocopy, rdsh is dropped and said (rc $r)"

# ── engine#3958: a shadow directory written by a v2026.49 updater (no manifest.tsv) is restored by walking it ───────
# A v2026.49 -> v50 update done by the OLD updater moved this machine's copies of the new release's files into
# upup64rsave/1bit-shadowed/<stamp>/ but wrote no manifest, so #3927's --rollback restored nothing and a rolled-back
# v49 booted without /etc/udev/rules.d/99-1bit-accel.rules (group render on /dev/kfd) or the keep-files.
sr() {  # <shadow dir> <upper>: shadow_restore, stdout on $t/sr.out, rc in $t/sr.rc
    ( ONEBIT_UPDATE_LIB=1 LOG=/dev/null WORK="$t/work" . "$u"; shadow_restore "$1" "$2" ) > "$t/sr.out" 2>&1
    echo $? > "$t/sr.rc"
}
sd="$t/shadowed/v2026.50-20261207T090621Z"; up="$t/upper"
mkdir -p "$sd/etc/udev/rules.d" "$up/etc/udev/rules.d" "$sd/etc/1bit"
mkdir -p "$sd/etc/security/limits.d"
printf 'SUBSYSTEM=="accel", KERNEL=="accel0", MODE="0660", GROUP="render"\n' > "$sd/etc/udev/rules.d/99-1bit-accel.rules"
printf 'KERNEL=="kfd", MODE="0660", GROUP="render"\n' > "$sd/etc/udev/rules.d/99-1bit-kfd.rules"
printf '@bcloud - memlock unlimited\n' > "$sd/etc/security/limits.d/1bit-memlock.conf"
ln -s ../1bit/release-identity "$sd/etc/1bit/identity-link"
printf '/dev/kfd\n/dev/accel/accel0\n' > "$sd/whiteouts"   # the v49 shadow_move keeps its lists, it never restores them as files
chmod 640 "$sd/etc/udev/rules.d/99-1bit-accel.rules"
before=$(cd "$sd" && find . -type f | LC_ALL=C sort | xargs -r sha256sum)
sr "$sd" "$up"
r=$(cat "$t/sr.rc")
[ "$r" = 0 ] && [ -f "$up/etc/udev/rules.d/99-1bit-accel.rules" ] && [ -f "$up/etc/udev/rules.d/99-1bit-kfd.rules" ] &&
    [ -f "$up/etc/security/limits.d/1bit-memlock.conf" ] && [ -L "$up/etc/1bit/identity-link" ] &&
    [ "$(readlink "$up/etc/1bit/identity-link")" = ../1bit/release-identity ] &&
    cmp -s "$sd/etc/udev/rules.d/99-1bit-accel.rules" "$up/etc/udev/rules.d/99-1bit-accel.rules" &&
    [ "$(stat -c %a "$up/etc/udev/rules.d/99-1bit-accel.rules")" = 640 ] &&
    [ ! -e "$up/whiteouts" ] && grep -q "carries no manifest.tsv" "$t/sr.out" &&
    grep -q "put back by walking it" "$t/sr.out"
check $? "a shadow dir with no manifest: the 3 keep-files and a symlink come back to the save layer, mode kept, the whiteouts list is not restored as a file (rc $r)"
[ "$before" = "$(cd "$sd" && find . -type f | LC_ALL=C sort | xargs -r sha256sum)" ]
check $? "and the shadow directory is left exactly as it was (it is the record, not a scratch copy)"

# a differing upper file is REPORTED, never clobbered
sd2="$t/shadowed2"; up2="$t/upper2"
mkdir -p "$sd2/etc" "$up2/etc"
printf 'shadowed bytes\n' > "$sd2/etc/keep.conf"
printf 'local, different bytes\n' > "$up2/etc/keep.conf"
sr "$sd2" "$up2"
r=$(cat "$t/sr.rc")
[ "$(cat "$up2/etc/keep.conf")" = "local, different bytes" ] && grep -q "KEPT /etc/keep.conf in the save layer: it differs" "$t/sr.out" && [ "$r" != 0 ]
check $? "an existing upper file with different content is kept and reported, not overwritten (rc $r)"

printf 'same bytes\n' > "$sd2/etc/same.conf"; cp "$sd2/etc/same.conf" "$up2/etc/same.conf"
sr "$sd2" "$up2"
grep -q "/etc/same.conf: the save layer already holds these bytes" "$t/sr.out" &&
    ! grep -q "restored /etc/same.conf" "$t/sr.out"
check $? "an upper file that already holds the shadowed bytes is left alone and said, not counted as a restore"

# the manifest path is unchanged: a dir WITH a manifest still goes through shadow_restore's verified loop
sd3="$t/shadowed3"; up3="$t/upper3"
mkdir -p "$sd3/etc" "$up3"
printf 'manifested bytes\n' > "$sd3/etc/m.conf"
printf 'file\t%s\t%s\n' "etc/m.conf" "$(sha256sum "$sd3/etc/m.conf" | cut -d' ' -f1)" > "$sd3/manifest.tsv"
sr "$sd3" "$up3"
r=$(cat "$t/sr.rc")
[ "$r" = 0 ] && grep -q "restored /etc/m.conf (17 bytes, sha256" "$t/sr.out" &&
    ! grep -q "walking it instead" "$t/sr.out" && cmp -s "$sd3/etc/m.conf" "$up3/etc/m.conf"
check $? "a shadow dir WITH a manifest.tsv still uses the manifest (verified byte for byte), the walk is not reached (rc $r)"

# the upper copy is removed first: an existing differing upper file is KEPT and reported (the manifest-branch
# invariant), so the copy has to be attempted for the digest check to be reached
rm -f "$up3/etc/m.conf"
printf 'tampered\n' > "$sd3/etc/m.conf"
sr "$sd3" "$up3"
grep -q "not byte for byte" "$t/sr.out" && [ "$(cat "$t/sr.rc")" != 0 ]
check $? "and a manifest entry whose bytes changed is still reported as not byte for byte"

echo "update_stick_sig_test: $([ $bad = 0 ] && echo ok || echo "$bad FAIL")"
[ $bad = 0 ]
