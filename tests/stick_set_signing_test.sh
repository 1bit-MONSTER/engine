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
# stick_set_signing_test.sh - mkimage.sh writes the set an installed system updates from, and that set has to be
# SIGNED (engine#3914): /1bit/SHA256SUMS.sig beside /1bit/SHA256SUMS, made with the release key in the stick-set
# domain, and /1bit/cmdline has to be one of the lines SHA256SUMS covers - the boot line an update copies into the
# machine it updates, so a signature that skipped it would prove the kernel and not how it starts.
#
# The regression this pins: #3922 added both to mkimage.sh, and #3928 (the console's Models screen), written against a
# tree from before it, silently put the file back the way it was. Both were reviewed and merged, main carried #3928's
# version, and the next keyed cut produced a stick whose set no installed 1bit OS would accept - while nothing failed.
# So this test runs the real lines out of os/v3/puppy/mkimage.sh, with a throwaway key (never the release key).
#
# Why it lifts the section out instead of running mkimage.sh: mkimage needs root, mkfs/sfdisk, a Microsoft-signed shim
# and a full build's four SFS in front of it, so the alternative was no test at all. The section is located by the two
# comments that bracket it and the extraction FAILS LOUDLY when they are gone, so moving the code breaks this test
# instead of quietly testing nothing.
set -u
root=$(cd "$(dirname "$0")/.." && pwd)
mk=$root/os/v3/puppy/mkimage.sh
rs=$root/tools/release_sign.py
command -v python3 > /dev/null || { echo "stick_set_signing_test: skip (no python3)"; exit 77; }
t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
bad=0
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; bad=$((bad + 1)); fi; }

# ── the section, lifted out of the shipped script ─────────────────────────────────────────────────────────────────
# `dirname "$0"` in mkimage is os/v3/puppy, so the section is run from a tree with the same shape and ../../../tools
# pointing at the real tool.
mkdir -p "$t/os/v3/puppy"
ln -s "$root/tools" "$t/tools"   # release_sign.py imports seal_manifest from beside itself, so the whole dir goes
{
    echo 'set -eu'
    echo 'd=$1; prog=mkimage'
    echo 'headless="psubdir=1bit pfix=nox 1bit.serial=1"'
    sed -n '/^# engine#3374: the release.s own headless boot line/,/^cat > "\$d\/models\/README"/p' "$mk" | sed '$d'
} > "$t/os/v3/puppy/section.sh"
grep -q -- '--domain stick-set' "$t/os/v3/puppy/section.sh" &&
grep -q 'sfs cmdline > SHA256SUMS' "$t/os/v3/puppy/section.sh"
check $? "the set mkimage writes is signed and covers the boot line (section found)"

# ── a throwaway key: this run's release key, and another key ─────────────────────────────────────────────────────
key() {  # <name>: writes <t>/<name>.seed (hex) and <t>/<name>.pub (hex)
    python3 -I -c 'import os, sys; open(sys.argv[1], "w").write(os.urandom(32).hex() + "\n")' "$t/$1.seed"
    python3 -I "$rs" pubkey "$t/$1.seed" > "$t/$1.pub"
}
key release; key other

set_of() {  # <dir>: the four SFS and the kernel pair mkimage copies, then the section, with the key vars of the caller
    mkdir -p "$1/1bit"
    for f in vmlinuz initrd.gz puppy_test.sfs zdrv_test.sfs fdrv_test.sfs bdrv_test.sfs; do
        printf 'x' > "$1/1bit/$f"
    done
    sh "$t/os/v3/puppy/section.sh" "$1"
}

# ── signed: the .sig exists, covers SHA256SUMS, and verifies against THIS key ─────────────────────────────────────
d=$t/signed
RELEASE_KEY=$t/release.seed RELEASE_KEY_ID=test-v1; export RELEASE_KEY RELEASE_KEY_ID
set_of "$d" > "$t/signed.log" 2>&1; rc=$?
unset RELEASE_KEY RELEASE_KEY_ID
check $rc "the set is written with a key ((exit $rc))"
[ -s "$d/1bit/SHA256SUMS.sig" ]; check $? "SHA256SUMS.sig is beside the set"
grep -q '  cmdline$' "$d/1bit/SHA256SUMS"; check $? "SHA256SUMS names the boot line (cmdline)"
! grep -q 'SHA256SUMS.sig' "$d/1bit/SHA256SUMS"; check $? "the .sig is not listed inside SHA256SUMS"
python3 -I "$rs" verify "$d/1bit/SHA256SUMS" "$d/1bit/SHA256SUMS.sig" --pub "$t/release.pub" --domain stick-set > /dev/null 2>&1
check $? "the .sig verifies with the set's key, stick-set domain"
python3 -I "$rs" verify "$d/1bit/SHA256SUMS" "$d/1bit/SHA256SUMS.sig" --pub "$t/other.pub" --domain stick-set > /dev/null 2>&1
[ $? != 0 ]; check $? "another key's .pub is refused"
python3 -I "$rs" verify "$d/1bit/SHA256SUMS" "$d/1bit/SHA256SUMS.sig" --pub "$t/release.pub" --domain release > /dev/null 2>&1
[ $? != 0 ]; check $? "the same .sig is not a release signature (domain keeps them apart)"
grep -q "set signature: $d/1bit/SHA256SUMS.sig (key test-v1, domain stick-set)" "$t/signed.log"
check $? "the cut says what it signed"

# A rewritten boot line with the set's own hashes rewritten to match - the exact rewrite SHA256SUMS alone cannot catch,
# since the hashes travel with the files they name. It is the signature that makes it visible.
cp -a "$d" "$t/tampered"
printf 'pfix=rdsh 1bit.serial=1\n' > "$t/tampered/1bit/cmdline"
h=$(cd "$t/tampered/1bit" && sha256sum cmdline | cut -d' ' -f1)
( cd "$t/tampered/1bit" && sed "s|^.*  cmdline\$|$h  cmdline|" SHA256SUMS > SHA256SUMS.new && mv SHA256SUMS.new SHA256SUMS )
python3 -I "$rs" verify "$t/tampered/1bit/SHA256SUMS" "$t/tampered/1bit/SHA256SUMS.sig" --pub "$t/release.pub" --domain stick-set > /dev/null 2>&1
[ $? != 0 ]; check $? "a boot line rewritten with the hashes re-cut to match is refused (the signature covers the line)"

# ── no key: no .sig, and the cut says the image cannot update an install ─────────────────────────────────────────
d=$t/nokey; set_of "$d" > "$t/nokey.log" 2>&1; rc=$?
check $rc "the set is still written with no key ((exit $rc))"
[ ! -e "$d/1bit/SHA256SUMS.sig" ]; check $? "no key: no SHA256SUMS.sig"
grep -q 'NOTE: no RELEASE_KEY' "$t/nokey.log" && grep -q 'cannot update an installed 1bit OS' "$t/nokey.log"
check $? "no key: the cut says the set cannot update an installed 1bit OS"

# ── half a key is refused: the .sig names the key it was made with ───────────────────────────────────────────────
d=$t/noident
RELEASE_KEY=$t/release.seed; export RELEASE_KEY; unset RELEASE_KEY_ID
set_of "$d" > "$t/noident.log" 2>&1; rc=$?
unset RELEASE_KEY
[ $rc != 0 ] && grep -q 'RELEASE_KEY is set but RELEASE_KEY_ID is not' "$t/noident.log"
check $? "RELEASE_KEY without RELEASE_KEY_ID is refused, by name ((exit $rc))"
d=$t/nofile
RELEASE_KEY=$t/missing.seed RELEASE_KEY_ID=test-v1; export RELEASE_KEY RELEASE_KEY_ID
set_of "$d" > "$t/nofile.log" 2>&1; rc=$?
unset RELEASE_KEY RELEASE_KEY_ID
[ $rc != 0 ] && grep -q 'RELEASE_KEY=.* is not a file' "$t/nofile.log"
check $? "a RELEASE_KEY that is not a file is refused ((exit $rc))"

echo
if [ "$bad" = 0 ]; then echo "stick_set_signing_test: all checks passed"; exit 0; fi
echo "stick_set_signing_test: $bad check(s) failed"; exit 1
