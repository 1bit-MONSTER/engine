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
command -v zstd > /dev/null || { echo "mesfw: SKIP (no zstd)"; exit 77; }
w=$(mktemp -d) || exit 2
trap 'rm -rf "$w"' EXIT
rc=0
ok() { echo "ok   $*"; }
bad() { echo "FAIL $*"; rc=1; }

mkdir -p "$w/src"
printf 'new mes_2 firmware\n' > "$w/src/gc_11_5_1_mes_2.bin"
printf 'new mes1 firmware\n' > "$w/src/gc_11_5_1_mes1.bin"
{
    echo "mesfw_commit=0000000000000000000000000000000000000000"
    echo "mesfw_url_base=file:///nonexistent"
    echo "mesfw_mes_2_sha256=$(sha256sum < "$w/src/gc_11_5_1_mes_2.bin" | cut -d' ' -f1)"
    echo "mesfw_mes1_sha256=$(sha256sum < "$w/src/gc_11_5_1_mes1.bin" | cut -d' ' -f1)"
} > "$w/pin.txt"
export ONEBIT_MESFW_PIN="$w/pin.txt"

sh "$tool" --stage "$w/st" --from "$w/src" > "$w/stage.log" 2>&1 && ok "--stage --from takes local copies that match the pin" ||
    { cat "$w/stage.log"; bad "--stage"; }
for n in gc_11_5_1_mes_2 gc_11_5_1_mes1; do
    zstd -dc "$w/st/$n.bin.zst" | cmp -s - "$w/src/$n.bin" && ok "$n.bin.zst decompresses to the pinned bytes" || bad "$n.bin.zst"
done
zstd -lv "$w/st/gc_11_5_1_mes_2.bin.zst" 2>&1 | grep -q 'Check: XXH64' && ok "the .zst carries a checksum, as the distribution's" ||
    bad "no checksum in the .zst"
cp "$w/src/gc_11_5_1_mes1.bin" "$w/mes1.orig"; printf 'tampered\n' > "$w/src/gc_11_5_1_mes1.bin"
sh "$tool" --stage "$w/st2" --from "$w/src" > /dev/null 2>&1 && bad "--stage accepted a file off the pin" ||
    ok "--stage refuses a file whose sha256 is not the pinned one"
cp "$w/mes1.orig" "$w/src/gc_11_5_1_mes1.bin"

# fdrv-like: usr/lib/firmware/amdgpu with both .zst, plus a neighbour that must not change
f=$w/fdrv/usr/lib/firmware/amdgpu; mkdir -p "$f"
for n in gc_11_5_1_mes_2 gc_11_5_1_mes1; do printf 'old\n' | zstd -q > "$f/$n.bin.zst"; done
printf 'other\n' > "$f/gc_11_5_1_mec.bin.zst"; ln -s usr/lib "$w/fdrv/lib"
sh "$tool" --apply "$w/st" "$w/fdrv" > "$w/apply.log" 2>&1 || bad "--apply on fdrv"
[ "$(wc -l < "$w/apply.log")" -eq 2 ] && ok "fdrv: the two files replaced once each (lib -> usr/lib not counted twice)" ||
    { cat "$w/apply.log"; bad "fdrv apply lines"; }
for n in gc_11_5_1_mes_2 gc_11_5_1_mes1; do
    cmp -s "$f/$n.bin.zst" "$w/st/$n.bin.zst" || bad "fdrv $n not replaced"
    sh "$tool" --check "$f/$n.bin.zst" || bad "--check refused the replaced $n"
done
[ "$(cat "$f/gc_11_5_1_mec.bin.zst")" = other ] && ok "fdrv: other firmware untouched" || bad "neighbour changed"
[ "$(stat -c %a "$f/gc_11_5_1_mes1.bin.zst")" = 644 ] && ok "replaced files are 0644" || bad "mode"
# zdrv-like: lib/firmware/amdgpu, one uncompressed .bin (it would win over a .zst at load time)
z=$w/zdrv/lib/firmware/amdgpu; mkdir -p "$z"; printf 'old\n' > "$z/gc_11_5_1_mes_2.bin"
sh "$tool" --apply "$w/st" "$w/zdrv" > "$w/applyz.log" 2>&1 && grep -qx 'lib/firmware/amdgpu/gc_11_5_1_mes_2.bin' "$w/applyz.log" &&
    cmp -s "$z/gc_11_5_1_mes_2.bin" "$w/src/gc_11_5_1_mes_2.bin" && ok "zdrv: an uncompressed .bin is replaced by the pinned .bin" ||
    { cat "$w/applyz.log"; bad "zdrv apply"; }
[ ! -e "$z/gc_11_5_1_mes1.bin.zst" ] && [ ! -e "$z/gc_11_5_1_mes1.bin" ] && ok "zdrv: nothing added that the layer did not carry" ||
    bad "zdrv gained a file"
# a layer without them
mkdir -p "$w/bdrv/etc"
sh "$tool" --apply "$w/st" "$w/bdrv" > "$w/applyb.log" 2>&1 && [ ! -s "$w/applyb.log" ] && [ ! -e "$w/bdrv/usr" ] &&
    ok "a layer without MES firmware is untouched" || bad "bdrv"
printf 'old\n' | zstd -q > "$w/gc_11_5_1_mes1.bin.zst"
sh "$tool" --check "$w/gc_11_5_1_mes1.bin.zst" 2> /dev/null && bad "--check accepted old firmware" ||
    ok "--check refuses firmware that is not the pinned one"

unset ONEBIT_MESFW_PIN
pin=$root/os/v3/puppy/pin.txt
for k in mesfw_commit mesfw_url_base mesfw_mes_2_sha256 mesfw_mes1_sha256; do
    grep -q "^$k=." "$pin" || bad "pin.txt has no $k"
done
grep -q '^mesfw_commit=7a4a30b05a998a54e98a6019b9741c7f7c0b8521$' "$pin" && ok "pin.txt pins linux-firmware 7a4a30b05a99" ||
    bad "mesfw_commit"

[ $rc -eq 0 ] && echo "mesfw: PASS" || echo "mesfw: FAIL"
exit $rc
