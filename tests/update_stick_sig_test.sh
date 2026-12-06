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
key release; key other; key dev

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

grep -q -- '--allow-unsigned' "$u" && grep -q "target_set_verify" "$u"; check $? "the script carries the flag and the check"

echo "update_stick_sig_test: $([ $bad = 0 ] && echo ok || echo "$bad FAIL")"
[ $bad = 0 ]
