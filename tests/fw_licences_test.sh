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
# engine#3901: os/v3/puppy/fw-licences.sh over a crafted layer tree. No download, no image, no device: the WHENCE and
# the LICENSES/ files are fixtures, and the layer is a directory of empty firmware files. Each case asserts the verdict
# (0 vs 2) and what was written, so the property the issue asks for -- every blob from WHENCE is under a licence that
# travels with it, and a blob WHENCE has no entry for is refused under --strict -- has a runner.
set -u
here=$(cd "$(dirname "$0")" && pwd)
src=$here/../os/v3/puppy/fw-licences.sh
work=$(mktemp -d "${TMPDIR:-/tmp}/fwlic.XXXXXX") || exit 1
trap 'rm -rf "$work"' EXIT
fails=0
ok() { printf 'ok   %s\n' "$1"; }
no() { printf 'FAIL %s\n' "$1"; fails=$((fails + 1)); }
have() { [ -e "$1" ] && [ -s "$1" ] || { no "$2: $1 missing or empty"; return 1; }; }
lack() { [ -e "$1" ] && { no "$2: $1 exists"; return 1; }; }
rc_is() {  # <want> <label> -- <command...>
    want=$1; label=$2; shift 3
    "$@" > "$work/out" 2> "$work/err"
    got=$?
    if [ "$got" = "$want" ]; then ok "$label"; else no "$label (exit $got, wanted $want)"; sed 's/^/       /' "$work/err"; fi
}

# ---- fixtures: a WHENCE with the shapes the real one has -----------------------------------------------------------
#   block with an inline licence (Redistributable), a block with a LICENSES/ file (LICENCE.cypress), a Link: alias,
#   a block whose licence prose says which file to see (no SPDX line), and a block with no licence at all.
mkdir -p "$work/src/LICENSES" "$work/layer/usr/lib/firmware/amdgpu" "$work/layer/usr/lib/firmware/brcm" \
    "$work/layer/usr/lib/firmware/meson" "$work/layer/usr/lib/firmware/v4l" "$work/empty"
cat > "$work/src/WHENCE" <<'EOF'
             **********
             * WHENCE *
             **********

--------------------------------------------------------------------------

Driver: amdgpu - AMDGPU

File: amdgpu/gc_11_5_1_mes_2.bin
File: amdgpu/gc_11_5_1_mes1.bin

Licence: Redistributable. See LICENSE.amdgpu for details.
SPDX-License-Identifier: LicenseRef-LICENSE.amdgpu

--------------------------------------------------------------------------

Driver: brcm - Cypress

File: brcm/BCM-0bb4-0306.hcd
Link: brcm/BCM-0a5c-6410.hcd -> BCM-0bb4-0306.hcd

Licence: Redistributable. See LICENCE.cypress for details.
SPDX-License-Identifier: LicenseRef-LICENCE.cypress

--------------------------------------------------------------------------

Driver: meson - Amlogic

File: meson/bl21.bin

Licence: Redistributable. See LICENCE.meson for details.

--------------------------------------------------------------------------

Driver: v4l - ancient

File: v4l/v4l-cx23418-apu.fw

Found in hex form in kernel source.

--------------------------------------------------------------------------
EOF
printf 'The MIT License\n' > "$work/src/LICENSES/LICENCE.cypress"
printf 'AMD licence text\n' > "$work/src/LICENSES/LICENSE.amdgpu"
printf 'Amlogic licence text\n' > "$work/src/LICENSES/LICENCE.meson"
# the script checks WHENCE against the pin, so the fixture brings its own: the sha256 of the file above, and a URL that
# must never be reached (every case here runs --from a directory)
pin2() {  # <whichever> <file> -> a pin.txt on stdout
    printf 'fwlic_commit=fixture\nfwlic_url_base=http://127.0.0.1:9/never\nfwlic_whence_sha256=%s\n' \
        "$(sha256sum "$2" | cut -d' ' -f1)"
}
pin2 x "$work/src/WHENCE" > "$work/pin.1"
ONEBIT_FWLIC_PIN=$work/pin.1
export ONEBIT_FWLIC_PIN

# ---- 1. stage: the map is WHENCE read once, and a WHENCE that is not the fixture is refused -------------------------
rc_is 0 "stage from a fixture WHENCE" -- sh "$src" --stage "$work/stage" --from "$work/src"
have "$work/stage/WHENCE.map" "stage wrote WHENCE.map"
[ "$(wc -l < "$work/stage/WHENCE.map")" = 7 ] && ok "the map has one line per File:/Link: name (7)" ||
    no "the map has $(wc -l < "$work/stage/WHENCE.map") lines, wanted 7"
grep -qxF 'brcm/BCM-0a5c-6410.hcd	LICENCE.cypress' "$work/stage/WHENCE.map" && ok "a Link: alias maps to its block's licence" ||
    no "the Link: alias did not map"
grep -qxF 'meson/bl21.bin	LICENCE.meson' "$work/stage/WHENCE.map" && ok "the Licence: prose names the file when there is no SPDX line" ||
    no "the prose fallback did not map"
grep -qxF 'v4l/v4l-cx23418-apu.fw	NO-LICENCE-LINE' "$work/stage/WHENCE.map" && ok "a block with no licence says so instead of guessing" ||
    no "a block with no licence was guessed at"

# ---- 2. apply: every covered file gets WHENCE + WHENCE.map + the LICENSES/ files its entries name -------------------
: > "$work/layer/usr/lib/firmware/amdgpu/gc_11_5_1_mes_2.bin.zst"
: > "$work/layer/usr/lib/firmware/amdgpu/gc_11_5_1_mes1.bin.zst"
: > "$work/layer/usr/lib/firmware/brcm/BCM-0a5c-6410.hcd"
: > "$work/layer/usr/lib/firmware/meson/bl21.bin"
rc_is 0 "apply over a layer that carries covered firmware" -- sh "$src" --apply "$work/stage" "$work/layer"
ld=$work/layer/usr/share/licenses/linux-firmware
have "$ld/WHENCE" "apply installed WHENCE (the entry text)"
have "$ld/WHENCE.map" "apply installed WHENCE.map"
have "$ld/LICENSES/LICENSE.amdgpu" "apply installed LICENSE.amdgpu"
have "$ld/LICENSES/LICENCE.cypress" "apply installed LICENCE.cypress"
have "$ld/LICENSES/LICENCE.meson" "apply installed LICENCE.meson (named only by the prose fallback)"
have "$ld/WHENCE.uncovered" "apply writes the uncovered list even when it is empty"
grep -qxF '# 0 files' "$ld/WHENCE.uncovered" && ok "the empty list says 0 files, so the count is checkable" ||
    no "the empty list does not say 0 files"
# the per-layer WHENCE is the entries of that layer's files, not the whole file
grep -q '^Driver: amdgpu' "$ld/WHENCE" && ok "the installed WHENCE keeps the amdgpu entry" || no "the amdgpu entry is missing"
grep -q '^Driver: brcm' "$ld/WHENCE" && ok "the installed WHENCE keeps the brcm entry" || no "the brcm entry is missing"
grep -qxF 'brcm/BCM-0a5c-6410.hcd	LICENCE.cypress' "$ld/WHENCE.map" && ok "the layer's map names the file it ships" ||
    no "the layer's map does not name its file"

# ---- 3. idempotent: a second apply says the same thing and changes nothing ------------------------------------------
before=$(find "$work/layer/usr/share/licenses" -type f | sort | xargs sha256sum | sha256sum)
rc_is 0 "apply twice" -- sh "$src" --apply "$work/stage" "$work/layer"
after=$(find "$work/layer/usr/share/licenses" -type f | sort | xargs sha256sum | sha256sum)
[ "$before" = "$after" ] && ok "the second apply wrote the same bytes" || no "the second apply changed the notices"

# ---- 4. check: the layer now passes, and a missing licence is a refusal ---------------------------------------------
rc_is 0 "check a layer with its notices" -- sh "$src" --check "$work/stage" "$work/layer"
rm -f "$ld/LICENSES/LICENSE.amdgpu"
rc_is 2 "check refuses a layer missing a licence its entries name" -- sh "$src" --check "$work/stage" "$work/layer"
grep -q 'LICENSE.amdgpu' "$work/err" && ok "the refusal names the missing file" || no "the refusal does not name the file"
cp "$work/src/LICENSES/LICENSE.amdgpu" "$ld/LICENSES/LICENSE.amdgpu"
rm -f "$ld/WHENCE"
rc_is 2 "check refuses a layer with no WHENCE (no entry text for an inline licence)" -- sh "$src" --check "$work/stage" "$work/layer"
cp "$ld/WHENCE.map" "$work/map.keep"
sh "$src" --apply "$work/stage" "$work/layer" > /dev/null 2>&1
have "$ld/WHENCE" "apply restores the WHENCE it refused without"

# ---- 5. a firmware file WHENCE does not cover: declared, then refused under --strict --------------------------------
: > "$work/layer/usr/lib/firmware/regulatory.db"
rc_is 0 "apply declares a file WHENCE does not cover instead of claiming it" -- sh "$src" --apply "$work/stage" "$work/layer"
have "$ld/WHENCE.uncovered" "apply wrote WHENCE.uncovered"
grep -qxF 'regulatory.db	(no WHENCE entry)' "$ld/WHENCE.uncovered" && ok "the declaration names the file and why" ||
    no "the declaration does not name the file"
grep -q '\*\*2\*\*\|only under' "$work/out" && ok "apply says what the uncovered set means" ||
    { grep -q 'uncovered' "$work/out" && ok "apply reports the uncovered count" || no "apply did not report the uncovered count"; }
rc_is 0 "check accepts a declared uncovered file" -- sh "$src" --check "$work/stage" "$work/layer"
rc_is 2 "strict refuses an uncovered file" -- env ONEBIT_FWLIC_STRICT=1 sh "$src" --apply "$work/stage" "$work/layer"
grep -q 'regulatory.db' "$work/err" && ok "the strict refusal names the file" || no "the strict refusal does not name the file"
# ---- 5b. a file added after apply leaves the declaration stale, and --check must see it -----------------------------
: > "$work/layer/usr/lib/firmware/regulatory.db.p7s"
rc_is 2 "check refuses a layer whose firmware set changed after apply" -- sh "$src" --check "$work/stage" "$work/layer"
grep -q declares "$work/err" && ok "the refusal says the declaration is stale" || { no "the refusal does not say why"; sed "s/^/       /" "$work/err"; }
rm -f "$work/layer/usr/lib/firmware/regulatory.db.p7s"

rm -f "$work/layer/usr/lib/firmware/regulatory.db" "$ld/WHENCE.uncovered"

# ---- 6. an entry whose block states no licence is the other uncovered case -------------------------------------------
: > "$work/layer/usr/lib/firmware/v4l/v4l-cx23418-apu.fw"
rc_is 0 "apply declares a blob whose WHENCE entry states no licence" -- sh "$src" --apply "$work/stage" "$work/layer"
grep -qxF 'v4l/v4l-cx23418-apu.fw	(entry states no licence)' "$ld/WHENCE.uncovered" &&
    ok "the declaration says the entry states no licence" || no "the declaration does not say why"
rc_is 2 "strict refuses a blob whose entry states no licence" -- env ONEBIT_FWLIC_STRICT=1 sh "$src" --apply "$work/stage" "$work/layer"
rm -f "$work/layer/usr/lib/firmware/v4l/v4l-cx23418-apu.fw"

# ---- 7. an entry that names a LICENSES/ file the tree does not have cannot be installed -----------------------------
mkdir -p "$work/src2"
{ cat "$work/src/WHENCE"
  printf 'Driver: gone\n\nFile: gone/x.bin\n\nLicence: Redistributable. See LICENCE.gone for details.\nSPDX-License-Identifier: LicenseRef-LICENCE.gone\n\n------------------------\n'; } > "$work/src2/WHENCE"
pin2 x "$work/src2/WHENCE" > "$work/pin.2"
ONEBIT_FWLIC_PIN=$work/pin.2 sh "$src" --stage "$work/stage2" --from "$work/src2" > /dev/null 2>&1 ||
    no "stage of the second fixture WHENCE failed"
mkdir -p "$work/layer2/usr/lib/firmware/gone" && : > "$work/layer2/usr/lib/firmware/gone/x.bin"
rc_is 2 "apply refuses when WHENCE names a LICENSES/ file that does not exist" -- sh "$src" --apply "$work/stage2" "$work/layer2"
grep -q 'LICENCE.gone' "$work/err" && ok "the refusal names the licence" || no "the refusal does not name the licence"

# ---- 8. a layer with no firmware is untouched, and a symlinked notice dir is refused --------------------------------
rc_is 0 "apply over a tree with no firmware" -- sh "$src" --apply "$work/stage" "$work/empty"
lack "$work/empty/usr/share/licenses/linux-firmware" "no notices were written into an empty tree"
rm -rf "$work/layer3" && mkdir -p "$work/layer3/usr/lib/firmware/amdgpu" && : > "$work/layer3/usr/lib/firmware/amdgpu/gc_11_5_1_mes1.bin"
ln -s /etc "$work/layer3/usr/share"
rc_is 2 "apply refuses a notice directory that goes through a symlink" -- sh "$src" --apply "$work/stage" "$work/layer3"

# ---- 9. map: the report part, without writes ------------------------------------------------------------------------
rc_is 0 "map a layer" -- sh "$src" --map "$work/stage" "$work/layer"
grep -qxF 'brcm/BCM-0a5c-6410.hcd	LICENCE.cypress' "$work/out" && ok "map prints file and licence" || no "map did not print the row"

# ---- 10. --check on a packed LAYER.sfs, which is what cut.sh's final gate sees. A tree answers from the filesystem;
#          an image cannot be joined to a path, so the notices have to be found in the unsquashfs listing. Before this
#          case existed the .sfs branch failed every membership test and every real fdrv/zdrv was refused.
if command -v mksquashfs > /dev/null && command -v unsquashfs > /dev/null; then
    rm -f "$work/l4.sfs" "$work/l5.sfs" && rm -rf "$work/l4" "$work/l5"
    for t in l4 l5; do
        mkdir -p "$work/$t/usr/lib/firmware/amdgpu"
        : > "$work/$t/usr/lib/firmware/amdgpu/gc_11_5_1_mes1.bin"
    done
    # a firmware path that is a symlink: the image listing cannot tell it from a file, so --apply has to count it too
    ln -s amdgpu/gc_11_5_1_mes1.bin "$work/l4/usr/lib/firmware/alias.bin"
    rc_is 0 "apply the fixture layer for the image case" -- sh "$src" --apply "$work/stage" "$work/l4"
    grep -qxF 'alias.bin	(no WHENCE entry)' "$work/l4/usr/share/licenses/linux-firmware/WHENCE.uncovered" &&
        ok "apply declares a firmware symlink" || no "apply did not declare the firmware symlink"
    mksquashfs "$work/l4" "$work/l4.sfs" -noappend -quiet > /dev/null 2>&1 || no "mksquashfs of the applied layer failed"
    rc_is 0 "check accepts a packed layer that carries its notices" -- sh "$src" --check "$work/stage" "$work/l4.sfs"
    grep -q 'under a licence the layer carries' "$work/out" && ok "the image's check reports the covered count" ||
        no "the image's check did not report a covered count"
    mksquashfs "$work/l5" "$work/l5.sfs" -noappend -quiet > /dev/null 2>&1 || no "mksquashfs of the bare layer failed"
    rc_is 2 "check refuses a packed layer with no notices" -- sh "$src" --check "$work/stage" "$work/l5.sfs"
    grep -q "carries no .*LICENSES/" "$work/err" && ok "the refusal names the missing licence" ||
        no "the refusal does not name the missing licence"
else
    printf 'skip the packed-layer case (no mksquashfs/unsquashfs)\n'
fi

# ---- 11. a layer whose firmware is ALL uncovered: the base's main SFS ships regulatory.db and one ALSA topology and
#          nothing WHENCE has an entry for. entries_for then has no block to copy, and before engine#3920's follow-up
#          that "nothing matched" was read as a failed write, so every BASE-mode cut stopped on the main SFS.
rm -rf "$work/l6" && mkdir -p "$work/l6/usr/lib/firmware"
: > "$work/l6/usr/lib/firmware/regulatory.db"
: > "$work/l6/usr/lib/firmware/regulatory.db.p7s"
: > "$work/l6/usr/lib/firmware/skl_hda_dsp_generic-tplg.bin"
rc_is 0 "apply a layer whose firmware is all uncovered" -- sh "$src" --apply "$work/stage" "$work/l6"
ld6=$work/l6/usr/share/licenses/linux-firmware
have "$ld6/WHENCE" "apply wrote WHENCE for a layer with no covered firmware"
[ "$(grep -c '^Driver: ' "$ld6/WHENCE")" = 0 ] && ok "that WHENCE is the header only, with no entry copied in" ||
    no "the header-only WHENCE carries $(grep -c '^Driver: ' "$ld6/WHENCE") Driver: block(s)"
grep -q 'linux-firmware WHENCE at fixture' "$ld6/WHENCE" && ok "the header names the WHENCE it came from" ||
    no "the header does not name its WHENCE"
[ "$(grep -c '(no WHENCE entry)' "$ld6/WHENCE.uncovered")" = 3 ] &&
    grep -qxF '# 3 files' "$ld6/WHENCE.uncovered" && ok "all three files are declared and counted" ||
    { no "WHENCE.uncovered does not declare the three files"; sed 's/^/       /' "$ld6/WHENCE.uncovered"; }
rc_is 0 "check accepts a layer whose firmware is all uncovered and declared" -- sh "$src" --check "$work/stage" "$work/l6"

# ---- 12. downloads retry transient failures (BACKLOG line 515): both curls carry --retry ------------------------
mkdir -p "$work/bin"
cat > "$work/bin/curl" <<'STUB'
#!/bin/sh
out=""; url=""; has_retry=0
while [ $# -gt 0 ]; do
    case "$1" in
        --retry) has_retry=1; shift 2 ;;
        --retry-delay|--retry-max-time|-A|-H) shift 2 ;;
        --retry-connrefused|--retry-all-errors) shift ;;
        --retry-delay=*|--retry-max-time=*) shift ;;
        -o) out=$2; shift 2 ;;
        -*) shift ;;
        *) url=$1; shift ;;
    esac
done
[ "$has_retry" = 1 ] || { echo "stub curl: no --retry in invocation (url=$url)" >&2; exit 22; }
[ -n "$out" ] || { echo "stub curl: no -o argument" >&2; exit 2; }
printf '%s\n' "$url" >> "${FWLIC_STUB_LOG:?}"
case "$url" in
    */WHENCE?id=*) cp "${FWLIC_STUB_WHENCE:?}" "$out" ;;
    */LICENSES/*) printf 'Fixture downloaded licence text\n' > "$out" ;;
    *) echo "stub curl: unexpected url $url" >&2; exit 22 ;;
esac
STUB
chmod +x "$work/bin/curl"
pin2 x "$work/src/WHENCE" > "$work/pin.3"
rm -rf "$work/dl-stage" "$work/l7" && mkdir -p "$work/l7/usr/lib/firmware/amdgpu"
: > "$work/l7/usr/lib/firmware/amdgpu/gc_11_5_1_mes_2.bin"
: > "$work/curl.log"
rc_is 0 "stage downloads WHENCE through curl with retries" -- env PATH="$work/bin:$PATH" FWLIC_STUB_WHENCE="$work/src/WHENCE" FWLIC_STUB_LOG="$work/curl.log" ONEBIT_FWLIC_PIN="$work/pin.3" sh "$src" --stage "$work/dl-stage"
have "$work/dl-stage/WHENCE" "stage wrote the downloaded WHENCE"
grep -q 'WHENCE?id=fixture' "$work/curl.log" && ok "stage requested WHENCE" || no "stage did not request WHENCE"
rc_is 0 "apply downloads missing LICENSES file through curl with retries" -- env PATH="$work/bin:$PATH" FWLIC_STUB_WHENCE="$work/src/WHENCE" FWLIC_STUB_LOG="$work/curl.log" ONEBIT_FWLIC_PIN="$work/pin.3" sh "$src" --apply "$work/dl-stage" "$work/l7"
have "$work/l7/usr/share/licenses/linux-firmware/LICENSES/LICENSE.amdgpu" "apply installed the downloaded LICENSE.amdgpu"
grep -qxF 'Fixture downloaded licence text' "$work/l7/usr/share/licenses/linux-firmware/LICENSES/LICENSE.amdgpu" &&
    ok "apply installed the curl-downloaded licence text" || no "apply installed the wrong licence text"

if [ "$fails" != 0 ]; then printf '\n%d check(s) failed\n' "$fails" >&2; exit 1; fi
printf '\nall checks passed\n'
