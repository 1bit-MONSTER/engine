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
# engine#3773: the gfx1151 MES firmware the image ships in place of the base's (os/v3/puppy/stage-mesfw.sh, used by
# cut.sh). Offline: crafted "firmware" and a pin naming their sha256 stand in for linux-firmware's files. Checks staging
# (sha256 refusal, zstd round trip), the in-place replacement in a layer tree (usr/lib and lib, .bin.zst and .bin, a
# merged-/usr lib symlink replaced once, a layer without the files untouched), --check, and the real pin's keys.
set -u
root=$(cd "$(dirname "$0")/.." && pwd)
tool=$root/os/v3/puppy/stage-mesfw.sh
# The CI image has no zstd CLI; stage-mesfw.sh then uses Python's compression.zstd, and so does this test (zst/unzst
# below), so the content checks run either way. Only a host with neither cannot run them, and says so.
command -v zstd > /dev/null || python3 -I -c 'import compression.zstd' 2> /dev/null ||
    { echo "mesfw: SKIP: needs the zstd CLI or Python 3.14's compression.zstd"; exit 77; }
if python3 -I -c 'import compression.zstd' 2> /dev/null; then
    zst() { python3 -I -c 'import sys; from compression import zstd as z; sys.stdout.buffer.write(z.compress(sys.stdin.buffer.read()))'; }
    unzst() { python3 -I -c 'import sys; from compression import zstd as z; sys.stdout.buffer.write(z.decompress(open(sys.argv[1], "rb").read()))' "$1"; }
else
    zst() { zstd -q; }
    unzst() { zstd -dc "$1"; }
fi
# the frame header's descriptor byte: bit 2 = content checksum (RFC 8878 3.1.1.1.1)
has_checksum() { python3 -I -c 'import sys; b = open(sys.argv[1], "rb").read(); sys.exit(0 if b[:4] == bytes.fromhex("28b52ffd") and b[4] & 4 else 1)' "$1"; }
w=$(mktemp -d) || exit 2
trap 'rm -rf "$w"' EXIT
rc=0
ok() { echo "ok   $*"; }
bad() { echo "FAIL $*"; rc=1; }

mkdir -p "$w/src"
printf 'new mes_2 firmware\n' > "$w/src/gc_11_5_1_mes_2.bin"
printf 'new mes1 firmware\n' > "$w/src/gc_11_5_1_mes1.bin"
printf 'AMD amdgpu licence text\n' > "$w/src/LICENSE.amdgpu"
printf '%s\n' 'Driver: amdgpu - AMD Radeon' '' 'File: amdgpu/gc_11_5_1_mec.bin' 'File: amdgpu/gc_11_5_1_mes1.bin' \
    'File: amdgpu/gc_11_5_1_mes_2.bin' '' 'Licence: Redistributable. See LICENSE.amdgpu for details.' '' '-----' '' \
    'Driver: other' 'File: amdgpu/gc_11_5_1_mes1.bin' 'Licence: Other.' > "$w/src/WHENCE"
{
    echo "mesfw_commit=0000000000000000000000000000000000000000"
    echo "mesfw_url_base=file:///nonexistent"
    echo "mesfw_mes_2_sha256=$(sha256sum < "$w/src/gc_11_5_1_mes_2.bin" | cut -d' ' -f1)"
    echo "mesfw_mes1_sha256=$(sha256sum < "$w/src/gc_11_5_1_mes1.bin" | cut -d' ' -f1)"
    echo "mesfw_license_sha256=$(sha256sum < "$w/src/LICENSE.amdgpu" | cut -d' ' -f1)"
} > "$w/pin.txt"
export ONEBIT_MESFW_PIN="$w/pin.txt"

sh "$tool" --stage "$w/st" --from "$w/src" > "$w/stage.log" 2>&1 && ok "--stage --from takes local copies that match the pin" ||
    { cat "$w/stage.log"; bad "--stage"; }
for n in gc_11_5_1_mes_2 gc_11_5_1_mes1; do
    unzst "$w/st/$n.bin.zst" | cmp -s - "$w/src/$n.bin" && ok "$n.bin.zst decompresses to the pinned bytes" || bad "$n.bin.zst"
done
has_checksum "$w/st/gc_11_5_1_mes_2.bin.zst" && has_checksum "$w/st/gc_11_5_1_mes1.bin.zst" && ok "the .zst carries a checksum, as the distribution's" ||
    bad "no checksum in the .zst"
cp "$w/src/gc_11_5_1_mes1.bin" "$w/mes1.orig"; printf 'tampered\n' > "$w/src/gc_11_5_1_mes1.bin"
sh "$tool" --stage "$w/st2" --from "$w/src" > /dev/null 2>&1 && bad "--stage accepted a file off the pin" ||
    ok "--stage refuses a file whose sha256 is not the pinned one"
cp "$w/mes1.orig" "$w/src/gc_11_5_1_mes1.bin"
cmp -s "$w/st/LICENSE.amdgpu" "$w/src/LICENSE.amdgpu" && ok "--stage stages the pinned LICENSE.amdgpu" || bad "licence not staged"
[ "$(grep -c '^File: ' "$w/st/WHENCE.amdgpu-mes")" = 2 ] && grep -qx 'Licence: Redistributable. See LICENSE.amdgpu for details.' "$w/st/WHENCE.amdgpu-mes" &&
    ! grep -q 'Other' "$w/st/WHENCE.amdgpu-mes" && ok "WHENCE is cut to the amdgpu block's two MES entries and their licence line" ||
    { cat "$w/st/WHENCE.amdgpu-mes"; bad "WHENCE excerpt"; }
cp "$w/src/LICENSE.amdgpu" "$w/lic.orig"; printf 'edited\n' >> "$w/src/LICENSE.amdgpu"
sh "$tool" --stage "$w/st3" --from "$w/src" > /dev/null 2>&1 && bad "--stage accepted a licence off the pin" ||
    ok "--stage refuses a LICENSE.amdgpu whose sha256 is not the pinned one"
cp "$w/lic.orig" "$w/src/LICENSE.amdgpu"

# fdrv-like: usr/lib/firmware/amdgpu with both .zst, plus a neighbour that must not change
f=$w/fdrv/usr/lib/firmware/amdgpu; mkdir -p "$f"
for n in gc_11_5_1_mes_2 gc_11_5_1_mes1; do printf 'old\n' | zst > "$f/$n.bin.zst"; done
printf 'other\n' > "$f/gc_11_5_1_mec.bin.zst"; ln -s usr/lib "$w/fdrv/lib"
sh "$tool" --apply "$w/st" "$w/fdrv" > "$w/apply.log" 2>&1 || bad "--apply on fdrv"
[ "$(grep -c 'amdgpu/' "$w/apply.log")" -eq 2 ] && ok "fdrv: the two files replaced once each (lib -> usr/lib not counted twice)" ||
    { cat "$w/apply.log"; bad "fdrv apply lines"; }
for n in gc_11_5_1_mes_2 gc_11_5_1_mes1; do
    cmp -s "$f/$n.bin.zst" "$w/st/$n.bin.zst" || bad "fdrv $n not replaced"
    sh "$tool" --check "$f/$n.bin.zst" || bad "--check refused the replaced $n"
done
[ "$(cat "$f/gc_11_5_1_mec.bin.zst")" = other ] && ok "fdrv: other firmware untouched" || bad "neighbour changed"
L=$w/fdrv/usr/share/licenses/linux-firmware
cmp -s "$L/LICENSE.amdgpu" "$w/src/LICENSE.amdgpu" && cmp -s "$L/WHENCE.amdgpu-mes" "$w/st/WHENCE.amdgpu-mes" &&
    sh "$tool" --check "$L/LICENSE.amdgpu" && ok "fdrv: LICENSE.amdgpu and WHENCE's entries installed beside the firmware" ||
    bad "fdrv: notice not installed"
[ "$(stat -c %a "$f/gc_11_5_1_mes1.bin.zst")" = 644 ] && ok "replaced files are 0644" || bad "mode"
# zdrv-like: lib/firmware/amdgpu, one uncompressed .bin (it would win over a .zst at load time)
z=$w/zdrv/lib/firmware/amdgpu; mkdir -p "$z"; printf 'old\n' > "$z/gc_11_5_1_mes_2.bin"
sh "$tool" --apply "$w/st" "$w/zdrv" > "$w/applyz.log" 2>&1 && grep -qx 'lib/firmware/amdgpu/gc_11_5_1_mes_2.bin' "$w/applyz.log" &&
    cmp -s "$z/gc_11_5_1_mes_2.bin" "$w/src/gc_11_5_1_mes_2.bin" && ok "zdrv: an uncompressed .bin is replaced by the pinned .bin" ||
    { cat "$w/applyz.log"; bad "zdrv apply"; }
[ ! -e "$z/gc_11_5_1_mes1.bin.zst" ] && [ ! -e "$z/gc_11_5_1_mes1.bin" ] && ok "zdrv: nothing added that the layer did not carry" ||
    bad "zdrv gained a file"
[ -f "$w/zdrv/usr/share/licenses/linux-firmware/LICENSE.amdgpu" ] && ok "zdrv: the notice is installed in that layer too" ||
    bad "zdrv: no notice"
# symlinks are refused, never followed: a firmware name that is a link, and a licence directory that goes through one
s1=$w/sym1/usr/lib/firmware/amdgpu; mkdir -p "$s1" "$w/elsewhere"; printf 'target\n' > "$w/elsewhere/t"
ln -s "$w/elsewhere/t" "$s1/gc_11_5_1_mes1.bin.zst"
sh "$tool" --apply "$w/st" "$w/sym1" > "$w/sym1.log" 2>&1 && bad "--apply followed a firmware symlink" ||
    { grep -q 'is a symlink' "$w/sym1.log" && [ "$(cat "$w/elsewhere/t")" = target ] &&
        ok "--apply refuses a firmware file that is a symlink and leaves its target alone" || { cat "$w/sym1.log"; bad "symlink refusal"; }; }
s2=$w/sym2/usr/lib/firmware/amdgpu; mkdir -p "$s2" "$w/sym2/usr/share/licenses" "$w/elsewhere2"
printf 'old\n' | zst > "$s2/gc_11_5_1_mes1.bin.zst"; ln -s "$w/elsewhere2" "$w/sym2/usr/share/licenses/linux-firmware"
sh "$tool" --apply "$w/st" "$w/sym2" > "$w/sym2.log" 2>&1 && bad "--apply wrote the notice through a symlinked directory" ||
    { grep -q 'through a symlink' "$w/sym2.log" && [ -z "$(ls "$w/elsewhere2")" ] &&
        ok "--apply refuses a licence directory that is a symlink and writes nothing through it" || { cat "$w/sym2.log"; bad "licence dir symlink"; }; }
# a layer without them
mkdir -p "$w/bdrv/etc"
sh "$tool" --apply "$w/st" "$w/bdrv" > "$w/applyb.log" 2>&1 && [ ! -s "$w/applyb.log" ] && [ ! -e "$w/bdrv/usr" ] &&
    ok "a layer without MES firmware is untouched" || bad "bdrv"
printf 'old\n' | zst > "$w/gc_11_5_1_mes1.bin.zst"
sh "$tool" --check "$w/gc_11_5_1_mes1.bin.zst" 2> /dev/null && bad "--check accepted old firmware" ||
    ok "--check refuses firmware that is not the pinned one"

unset ONEBIT_MESFW_PIN
pin=$root/os/v3/puppy/pin.txt
for k in mesfw_commit mesfw_url_base mesfw_mes_2_sha256 mesfw_mes1_sha256 mesfw_license_sha256; do
    grep -q "^$k=." "$pin" || bad "pin.txt has no $k"
done
grep -q '^mesfw_commit=7a4a30b05a998a54e98a6019b9741c7f7c0b8521$' "$pin" && ok "pin.txt pins linux-firmware 7a4a30b05a99" ||
    bad "mesfw_commit"

[ $rc -eq 0 ] && echo "mesfw: PASS" || echo "mesfw: FAIL"
exit $rc
