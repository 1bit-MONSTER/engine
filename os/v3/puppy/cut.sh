#!/usr/bin/env bash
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
# cut.sh <engine build dir> <tag> <out dir>
#
# Cuts a 1bit OS release image from a FRESH engine build (engine#3287). Run it from the engine tree that
# configured <engine build dir>; it refuses a build dir whose 1bit was built from another commit.
#
#   1. the engine package, from <engine build dir>, now        -> <out>/engine-pkg/1bit-<tag>-linux-x86_64.tar.zst
#   2. Lemonade (+ web app) at this tree's gitlink, now          -> <out>/lemonade
#   3. the payload tree, assembled from 1 + 2, now               -> <out>/lemonade-onebit-<tag>/
#   4. the image: WOOF=<woof-CE> KERNEL_DIR=<dir> builds the Puppy base with build.sh (PAYLOAD embedded, the
#      reproducible path); without WOOF, BASE=<osfiles dir> takes a released base (vmlinuz, initrd.gz and the four
#      SFS) and patches the payload + this tree's OS files into its puppy SFS with patch-sfs.sh - the base layers
#      are then NOT rebuilt, and BUILT-FROM.txt says so. Either way mkimage.sh writes <out>/image/1bit-os-puppy.img
#   5. image-probe.sh opens the image's OWN filesystem and must PASS against the payload tree of step 3
#   6. archive-image.sh keeps that exact image + its sha256 + the probe log + BUILT-FROM.txt under
#      $ONEBIT_IMAGE_ARCHIVE/<tag>/ (default ~/release-archive), and prints the path to write the stick from.
#
# What this fixes, each from the c34/c35 nights: every step-1..3 directory is removed and rebuilt in this run, so a
# re-roll cannot leave a stale staged lemonade-onebit-<tag>/ behind (one c34 image carried the previous engine);
# the pre-write probe exits non-zero on a mismatch AND when it cannot look (it used to print "skipped" and let the
# write proceed); and the tested image is archived by the cut itself (the v2026.47 one was lost with its build host).
#
# Env: ESP=<dir with BOOTX64.EFI grubx64.efi mmx64.efi> (the signed shim chain mkimage.sh embeds; required),
#      BASE=<osfiles dir> | WOOF=<woof-CE dir> KERNEL_DIR=<mk-huge-kernel out> [LIBHSA_DIR=<HSA runtime set>],
#      LEMONADE=<an already-built lemonade dir> (skip step 2; its lemond must report this tree's lemonade pin),
#      NODE_TARBALL=<the pinned Node.js tarball> (BASE cut: use a local copy instead of downloading pin.txt's node_url),
#      LOOM_WHEEL=<the pinned hrx-loom wheel>, LOOM_CARDS_FROM=<dir of the pinned cards> (local copies for stage-loom.sh;
#      when unset, cut.sh first preflights every pinned card revision over the network and fails early with the exact
#      LOOM_CARDS_FROM=<dir> line if any revision is not HTTP 200),
#      MESFW_FROM=<dir with gc_11_5_1_mes_2.bin, gc_11_5_1_mes1.bin, LICENSE.amdgpu and WHENCE> (local copies of
#      pin.txt's mesfw_* at mesfw_commit, engine#3773),
#      ONEBIT_IMAGE_ARCHIVE=<archive root>, NO_ARCHIVE=1 (a dry cut: probe, no archive),
#      RELEASE_PUB=<the release public key: 32 raw bytes or 64 hex> (BASE cut: baked as /etc/1bit/release-pub, the key
#      the in-system updater verifies SHA256SUMS.sig with, tools/release_sign.py; without it the image carries no key
#      and the updater refuses every download),
#      RELEASE_KEY=<the release signing key seed> RELEASE_KEY_ID=<its id> (BASE cut: sign the stick's /1bit set with
#      it there - /1bit/SHA256SUMS.sig, the signature an INSTALLED system checks before it writes the set, engine#3914.
#      Without it the image still boots and installs, but it cannot update an install unless that system is given
#      --allow-unsigned),
#      MODELS=<dir> [MODELS_PLAN=<file>] (the models staged onto the data partition, and the plan the console's
#      model picker wrote there - every name in it must be staged and its MB must fit data-mb, engine#3868).
# Needs passwordless sudo for the root steps (patch-sfs, base-modes, mkimage), as the release host has.
# Nothing here writes a stick, tags, uploads or publishes.
set -euo pipefail
prog=$(basename "$0")
say() { echo "[$(date '+%H:%M:%S')] $*"; }
die() { echo "$prog: $*" >&2; exit 1; }
usage() { awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "$0" | sed -n '/^cut.sh /,$p'; }
[ $# -eq 3 ] || { usage >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
T=$(cd "$here/../../.." && pwd)
build=$(cd "$1" && pwd) || die "no build dir $1"
tag=$2
[[ "$tag" =~ ^[A-Za-z0-9._-]+$ ]] || die "tag '$tag' is not a plain name"
mkdir -p "$3"; out=$(cd "$3" && pwd)
logs=$out/logs; mkdir -p "$logs"
[ -n "${ESP:-}" ] && [ -f "$ESP/BOOTX64.EFI" ] && [ -f "$ESP/grubx64.efi" ] && [ -f "$ESP/mmx64.efi" ] ||
    die "ESP=<dir> must hold BOOTX64.EFI, grubx64.efi and mmx64.efi (the signed shim chain)"
if [ -n "${WOOF:-}" ]; then
    [ -n "${KERNEL_DIR:-}" ] || die "WOOF needs KERNEL_DIR=<the directory mk-huge-kernel.sh wrote>"
    mode=woof
else
    [ -n "${BASE:-}" ] || die "name the base: WOOF=<woof-CE> KERNEL_DIR=<dir> (rebuild) or BASE=<osfiles dir> (patch)"
    for f in vmlinuz initrd.gz; do [ -f "$BASE/$f" ] || die "BASE=$BASE has no $f"; done
    for l in puppy zdrv fdrv bdrv; do ls "$BASE"/${l}_*.sfs > /dev/null 2>&1 || die "BASE=$BASE has no ${l}_*.sfs"; done
    mode=base
fi
# Preflight the clean online Loom card fetch BEFORE any sudo/work step. A clean cut with unpublished card pins used to
# stop at stage-loom (step 3, after packaging and the Lemonade build); check the pinned revisions now and print the
# exact LOOM_CARDS_FROM=<dir> line to seed the previous release's copies instead.
if [ -n "${LOOM_CARDS_FROM:-}" ]; then
    [ -d "$LOOM_CARDS_FROM" ] || die "LOOM_CARDS_FROM=$LOOM_CARDS_FROM is not a directory"
else
    sh "$here/stage-loom.sh" --check-cards ||
        die "Loom card preflight failed: seed the previous release's Loom card copies with the LOOM_CARDS_FROM=<dir> line above and re-run"
fi
sudo -n true 2> /dev/null || die "needs passwordless sudo (patch-sfs, base-modes, mkimage run as root)"
# A cut unpacks and repacks gigabytes, part of it as root. Run it inside a memory-capped cgroup (5 Dec: an uncapped cut
# beside other heavy jobs hard-locked the build host). The tightest memory.max on this process's cgroup and its ancestors
# must be at most half the RAM: a desktop session's own slice can carry a cap near the whole RAM, which protects nothing.
# sudo children stay in the same cgroup. ONEBIT_CUT_UNCAPPED=1 overrides, for a host with nothing else running.
cut_mem_cap() {   # prints the tightest memory.max in bytes, "max" when none, "unknown" without cgroup v2
    _cg=$(sed -n 's/^0:://p' /proc/self/cgroup 2> /dev/null); [ -n "$_cg" ] || { echo unknown; return; }
    _best=max
    while :; do
        _m=$(cat "/sys/fs/cgroup${_cg%/}/memory.max" 2> /dev/null || echo max)
        if [ "$_m" != max ] && { [ "$_best" = max ] || [ "$_m" -lt "$_best" ]; }; then _best=$_m; fi
        [ -n "$_cg" ] && [ "$_cg" != / ] || break
        _cg=${_cg%/*}
    done
    echo "$_best"
}
if [ "${ONEBIT_CUT_UNCAPPED:-0}" != 1 ]; then
    cap=$(cut_mem_cap); half=$(( $(sed -n 's/^MemTotal: *\([0-9]*\) kB/\1/p' /proc/meminfo) * 512 ))
    case $cap in
        max|unknown|*[!0-9]*) cap_ok=0 ;;
        *) [ "$cap" -le "$half" ] && cap_ok=1 || cap_ok=0 ;;
    esac
    [ "$cap_ok" = 1 ] || die "not inside a memory-capped cgroup of at most half the RAM (tightest memory.max: $cap, half the RAM: $half). Run it as: flock ~/.cache/ryzen-heavy.lock systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 bash os/v3/puppy/cut.sh ... (or ONEBIT_CUT_UNCAPPED=1 on a host with nothing else running)"
    say "memory cap: $cap bytes (tightest memory.max of this cgroup and its ancestors; half the RAM is $half)"
fi
head=$(git -C "$T" rev-parse HEAD)
say "cut $tag from engine $head (${mode} mode), build $build, out $out"

# ── 1. the engine package, from the build, now ────────────────────────────────────────────────────────────────
[ -x "$build/1bit" ] || die "$build has no 1bit (build the engine first)"
built=$("$build/1bit" version 2> /dev/null | sed -n 's/.*(engine \([0-9a-f]*\) .*/\1/p')
[ -n "$built" ] && [ "${head:0:${#built}}" = "$built" ] ||
    die "$build/1bit was built from engine '${built:-unknown}', this tree is ${head:0:12}: rebuild before cutting"
[ -z "$(git -C "$T" status --porcelain --untracked-files=no -- . ':!third_party')" ] ||
    die "the engine tree has uncommitted changes: a cut is of a commit"
rm -rf "$out/engine-pkg"
"$T/scripts/package-linux.sh" "$build" "$out/engine-pkg" "$tag" > "$logs/package-linux.log" 2>&1 ||
    { grep -v 'PHDR segment' "$logs/package-linux.log" | tail -20; die "package-linux failed"; }
pkg=$out/engine-pkg/1bit-$tag-linux-x86_64.tar.zst
[ -f "$pkg" ] || die "package-linux wrote no $pkg"
say "  engine package $(basename "$pkg") $(stat -c %s "$pkg") B"

# ── 2. Lemonade at this tree's pin, now ─────────────────────────────────────────────────────────────────────────
lpin=$(git -C "$T" ls-tree HEAD third_party/lemonade | awk '{print $3}')
if [ -n "${LEMONADE:-}" ]; then
    lem=$(cd "$LEMONADE" && pwd)
    say "  lemonade: taking the build at $lem"
else
    lem=$out/lemonade
    [ "$(git -C "$T/third_party/lemonade" rev-parse HEAD 2> /dev/null || true)" = "$lpin" ] ||
        die "third_party/lemonade is not at the gitlink ${lpin:0:12} (git submodule update --init third_party/lemonade)"
    # lemond must not link libwebsockets dynamically (the appliance has none): hide the system .pc so its own
    # vendored copy is built static - what the tested c35 payload was built with
    pc=$out/pkgconf; mkdir -p "$pc"
    printf '#!/bin/sh\nfor a in "$@"; do case "$a" in libwebsockets*) exit 1 ;; esac; done\nexec /usr/bin/pkg-config "$@"\n' > "$pc/pkg-config"
    chmod +x "$pc/pkg-config"
    rm -rf "$lem"
    PATH=$pc:$PATH PKG_CONFIG=$pc/pkg-config LEMONADE_WEB_APP=1 nice "$T/scripts/build-lemonade.sh" "$lem" \
        > "$logs/lemonade-build.log" 2>&1 || { tail -25 "$logs/lemonade-build.log"; die "lemonade build failed"; }
fi
[ -x "$lem/bin/lemond" ] || die "$lem has no bin/lemond"
! ldd "$lem/bin/lemond" 2> /dev/null | grep -q websockets || die "$lem/bin/lemond links libwebsockets dynamically"

# ── 3. the payload tree, now ────────────────────────────────────────────────────────────────────────────────────
P=$out/lemonade-onebit-$tag
sudo -n rm -rf "$P"; mkdir -p "$P/1bit"
cp -a "$lem/bin" "$P/"
zstd -dc "$pkg" | tar -C "$P/1bit" --strip-components=1 -xf - || die "cannot unpack $pkg into the payload"
install -m 0755 "$T/scripts/lemond-onebit.sh" "$P/lemond-onebit"
plem=$("$P/lemond-onebit" --version 2> /dev/null | sed -n 's/^lemond version //p' | head -1)
[ -n "$plem" ] || die "the payload's lemond-onebit --version printed no version"
case "$plem" in *"${lpin:0:8}"*) ;; *) die "the payload's lemond is $plem, the tree pins lemonade ${lpin:0:8}" ;; esac
# engine#3350 rc1: the Loom route's server (the hrx-loom wheel config/loom.config pins) and the Loom cards
# os/v3/puppy/loom-cards.pin lists, each file sha256-checked; the cards' weights stay out (1bit-loom-cards links them on
# /data at boot). LOOM_WHEEL=<file> / LOOM_CARDS_FROM=<dir> use local copies instead of downloading.
sh "$here/stage-loom.sh" "$P" ${LOOM_WHEEL:+--wheel "$LOOM_WHEEL"} ${LOOM_CARDS_FROM:+--cards-from "$LOOM_CARDS_FROM"} \
    2> "$logs/stage-loom.log" || { cat "$logs/stage-loom.log"; die "stage-loom.sh failed"; }
say "  $(tail -1 "$logs/stage-loom.log")"
# The engine package carries the whole Loom tool set as 1bit/loom (loom-serve, loom-fetch and its pinned Python stack,
# scripts/stage-loom-tools.sh). The appliance keeps ONE copy, at loom/ beside loom-cards/ where 10lemonade and
# 92onboard-loom point ONEBIT_LOOM_SERVE, so loom-fetch sits next to that loom-serve; both stagers read the same
# config/loom.config pin, and the two loom-serve files must be the same bytes.
[ -x "$P/1bit/loom/loom-fetch" ] || die "the engine package has no loom/loom-fetch (scripts/stage-loom-tools.sh)"
cmp -s "$P/1bit/loom/loom-serve" "$P/loom/loom-serve" || die "the engine package's loom-serve is not the pinned one stage-loom.sh staged"
rm -rf "$P/loom" && mv "$P/1bit/loom" "$P/loom" || die "cannot move the engine package's loom/ into the payload"
say "  loom/: loom-serve + loom-fetch ($(du -sh "$P/loom" | cut -f1))"
# The RUNPATH gate covers the WHOLE payload, so it runs after every step that adds binaries, the Loom ones included.
# (#3377 staged them after this check: a future hrx-loom wheel or source build with a build-tree RUNPATH would ship.)
bad=$(find "$P" -type f -exec sh -c 'readelf -d "$1" 2>/dev/null | grep -E "R(UN)?PATH" | grep -v "\[\$ORIGIN\]"' _ {} \; | wc -l)
[ "$bad" = 0 ] || die "the payload has $bad RUNPATH(s) other than \$ORIGIN"
# the rest of scripts/weekly.sh stage_package's payload steps, in its order, on THIS copy (a LEMONADE= dir is never
# written): the catalogue offers only the NPU models whose kernel set the payload carries (engine#3287: v2026.47 listed
# Qwen3-1.7B-NPU-1bit with no set), links out of the tree (the web app's KaTeX fonts) become copies, then the modes
# fold. Both helpers are idempotent, so a LEMONADE= dir that already had them applied comes out the same.
python3 "$T/tools/npu_catalogue_filter.py" "$P/bin/resources/server_models.json" "$P/1bit/npu/kernels" \
    "$T/config/npu-catalogue-sets.json" > "$logs/npu-catalogue-filter.log" 2>&1 ||
    { cat "$logs/npu-catalogue-filter.log"; die "npu_catalogue_filter failed"; }
say "  $(tail -1 "$logs/npu-catalogue-filter.log")"
bash -c 'source "$1/scripts/pack-elf.sh"; pack_localize_links "$2"' _ "$T" "$P/bin" || die "pack_localize_links failed"
out_links=$(bash -c 'source "$1/scripts/pack-elf.sh"; pack_outside_links "$2"' _ "$T" "$P")
[ -z "$out_links" ] || die "the payload has links that leave it: $out_links"
bash -c 'source "$1/scripts/pack-elf.sh"; pack_normalise_modes "$2"' _ "$T" "$P"
[ "$(find "$P" \( -perm -0020 -o -perm -0002 \) ! -type l | wc -l)" = 0 ] || die "the payload has group/other-writable paths"
(cd "$P" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$out/payload.sha256"
esha=$(sha256sum "$P/1bit/1bit" | cut -c1-64)
say "  payload $P: engine $esha, lemond $plem, $(wc -l < "$out/payload.sha256") files"

# ── 4. the image ────────────────────────────────────────────────────────────────────────────────────────────────
O=$out/osfiles; sudo -n rm -rf "$O" "$out/image"; mkdir -p "$O" "$out/image"
# engine#3773: the gfx1151 MES firmware the image ships (linux-firmware 7a4a30b05a99, pin.txt mesfw_*), staged before the
# build so a bad download stops the cut first. MESFW_FROM=<dir with the two .bin> builds offline (they must match the pin).
say "== MES firmware (engine#3773)"
mesfw=$out/mesfw; rm -rf "$mesfw"
sh "$here/stage-mesfw.sh" --stage "$mesfw" ${MESFW_FROM:+--from "$MESFW_FROM"} > "$logs/mesfw.log" 2>&1 ||
    { cat "$logs/mesfw.log" >&2; die "the pinned MES firmware could not be staged (stage-mesfw.sh)"; }
# engine#3901: linux-firmware's WHENCE and the LICENSES/ files it names (pin.txt fwlic_*), staged here for the same
# reason -- a download that does not match the pin stops the cut before the build. FWLIC_FROM=<dir with WHENCE and
# LICENSES/> builds offline.
say "== firmware licence notices (engine#3901)"
fwlic=$out/fwlic; rm -rf "$fwlic"
# engine#3901: 1 refuses every firmware file WHENCE does not cover instead of declaring it in the layer's
# WHENCE.uncovered (part 2 of the issue is what makes that reachable). The script reads it from the environment and
# the layers are handled through `sudo -n`, which resets it, so every call below hands it over explicitly.
fwlic_strict=${ONEBIT_FWLIC_STRICT:-0}
fwlic_run() { sudo -n env ONEBIT_FWLIC_STRICT="$fwlic_strict" sh "$here/fw-licences.sh" "$@"; }
sh "$here/fw-licences.sh" --stage "$fwlic" ${FWLIC_FROM:+--from "$FWLIC_FROM"} > "$logs/fwlic.log" 2>&1 ||
    { cat "$logs/fwlic.log" >&2; die "the pinned linux-firmware WHENCE could not be staged (fw-licences.sh)"; }
if [ "$mode" = woof ]; then
    say "== Puppy base from woof-CE (build.sh, PAYLOAD embedded)"
    sudo -n chown -R root:root "$P"
    PAYLOAD=$P ${LIBHSA_DIR:+LIBHSA_DIR=$LIBHSA_DIR} bash "$here/build.sh" resolute64 "$KERNEL_DIR" "$O" "$WOOF" \
        > "$logs/build.log" 2>&1 || { tail -25 "$logs/build.log"; die "build.sh failed"; }
    basedesc="woof-CE $(git -C "$WOOF" rev-parse --short=12 HEAD 2> /dev/null || echo '?') (rebuilt)"
else
    say "== Puppy base from $BASE (patched; base layers not rebuilt)"
    bsfs=$(ls "$BASE"/puppy_*.sfs | head -1); sfsname=$(basename "$bsfs")
    F=$out/osfiles-src; sudo -n rm -rf "$F"; mkdir -p "$F"
    M=$out/sfs.manifest
    printf 'opt/1bit-package\t%s\n' "$P" > "$M"
    # the OS files container-build.sh installs from this tree (keep in step with its install lines)
    (cd "$here/embed" && find . -type f | sed 's|^\./||' | sort) | while read -r f; do
        printf '%s\t%s\n' "$f" "$here/embed/$f"; done > "$M.os"
    while read -r dst src; do printf '%s\t%s\n' "$dst" "$T/$src"; done >> "$M.os" <<'EOF'
usr/local/bin/1bit-release-check os/mini/release-check.sh
usr/local/bin/1bit-selftest os/mini/selftest.sh
bin/1bit-xhci-capture tools/xhci_boot_capture.sh
usr/local/bin/1bit-install os/v3/puppy/1bit-install.sh
usr/sbin/1bit-board os/mini/board.sh
etc/1bit/base-modes-keep os/v3/puppy/base-modes-keep
usr/lib/1bit/seal_manifest.py tools/seal_manifest.py
usr/lib/1bit/release_sign.py tools/release_sign.py
usr/lib/1bit/merge_accounts.py tools/merge_accounts.py
EOF
    # generated from the payload, as container-build.sh does: the catalogue list and the identity
    python3 "$here/catalogue-manifest.py" "$P/bin/resources/server_models.json" "$out/onebit-models.txt" ||
        die "could not write onebit-models.txt from the payload catalogue"
    printf 'etc/1bit/onebit-models.txt\t%s\n' "$out/onebit-models.txt" >> "$M.os"
    # OS-UPDATER item 3: the release PUBLIC key the in-system updater verifies SHA256SUMS.sig with (tools/release_sign.py),
    # as one line of hex. It is a public key: nothing secret enters the image.
    if [ -n "${RELEASE_PUB:-}" ]; then
        python3 -I - "$RELEASE_PUB" "$out/release-pub" << 'PY' || die "RELEASE_PUB=$RELEASE_PUB is not a 32-byte Ed25519 public key (raw or hex)"
import sys
d = open(sys.argv[1], "rb").read(200)
k = d if len(d) == 32 else bytes.fromhex(d.decode("ascii").strip())
if len(k) != 32:
    raise SystemExit(1)
open(sys.argv[2], "w").write(k.hex() + "\n")
PY
        printf 'etc/1bit/release-pub\t%s\n' "$out/release-pub" >> "$M.os"
        say "  release public key baked: $(cut -c1-16 "$out/release-pub")... (/etc/1bit/release-pub)"
    else
        say "  NOTE: no RELEASE_PUB: this image carries no release public key, so its updater refuses every download"
    fi
    # engine#3868 part 2 step 3: the model manifest's own signature, in the image BESIDE the manifest. The manifest says
    # which bytes each card is; whoever may rewrite it may say any card is anything, so its digest is signed with the
    # release key and 1bit-model-get verifies that BEFORE it trusts a sha256 from it. The signed document is the
    # one-line models.json.sha256 (tools/release_sign.py refuses a SHA256SUMS-shaped file over 1 MiB, and the manifest
    # is 3 MB), so verify_image's shape applies here too: the digest line is signed, the manifest is hashed against it.
    # --domain models, so this signature can never be read as a release SHA256SUMS or as a stick set.
    if [ -n "${RELEASE_KEY:-}" ]; then
        [ -n "${RELEASE_KEY_ID:-}" ] || die "RELEASE_KEY is set but RELEASE_KEY_ID is not: the model manifest's signature names its key"
        [ -f "$RELEASE_KEY" ] || die "RELEASE_KEY=$RELEASE_KEY is not a file"
        # The two variables have to name the same key: a manifest signed by a key the image does not carry is a manifest
        # nothing can verify, so 1bit-model-get would refuse every fetch on the image while the update signature, read
        # against a stale RELEASE_PUB, says the cut was fine.
        [ -f "$out/release-pub" ] || die "RELEASE_KEY is set but RELEASE_PUB is not: the image would carry a model manifest signed by a key it does not have, so every fetch on it would be refused"
        kk=$(python3 -I "$T/tools/release_sign.py" pubkey "$RELEASE_KEY") || die "RELEASE_KEY=$RELEASE_KEY is not a usable Ed25519 signing seed"
        [ "$(cut -c1-64 "$out/release-pub")" = "$kk" ] ||
            die "RELEASE_KEY and RELEASE_PUB name different keys (seed pubkey $kk..., baked $(cut -c1-16 "$out/release-pub")...): check both came from the same rotation"
        mm=$here/embed/usr/share/1bit/models.json
        [ -f "$mm" ] || die "no model manifest at $mm (tools/model_picker_tsv.py writes it)"
        printf '%s  models.json\n' "$(sha256sum "$mm" | cut -c1-64)" > "$out/models.json.sha256"
        python3 -I "$T/tools/release_sign.py" sign "$out/models.json.sha256" --key "$RELEASE_KEY" \
            --key-id "$RELEASE_KEY_ID" --domain models --out "$out/models.json.sha256.sig" > /dev/null ||
            die "signing $out/models.json.sha256 failed: 1bit-model-get would refuse every fetch on this image"
        printf 'usr/share/1bit/models.json.sha256\t%s\n' "$out/models.json.sha256" >> "$M.os"
        printf 'usr/share/1bit/models.json.sha256.sig\t%s\n' "$out/models.json.sha256.sig" >> "$M.os"
        say "  model manifest signed: sha256 $(cut -c1-16 "$out/models.json.sha256") (key $RELEASE_KEY_ID, domain models)"
    else
        say "  NOTE: no RELEASE_KEY: the image's model manifest carries no signature, so 1bit-model-get refuses every" \
            "fetch on it unless given --allow-unsigned"
    fi
    # the base's rc.shutdown with the 1bit-shutdown-watch hook, as container-build.sh does (engine#3287)
    sudo -n unsquashfs -q -cat "$bsfs" etc/rc.d/rc.shutdown > "$out/rc.shutdown" || die "the base SFS has no etc/rc.d/rc.shutdown"
    sh "$here/hook-rc-shutdown.sh" "$out/rc.shutdown" || die "could not hook 1bit-shutdown-watch into rc.shutdown"
    chmod 755 "$out/rc.shutdown"
    printf 'etc/rc.d/rc.shutdown\t%s\n' "$out/rc.shutdown" >> "$M.os"
    # the base's /etc/group without the desktop user in the root-equivalent groups (disk, kmem, ...), as container-build.sh does
    sudo -n unsquashfs -q -cat "$bsfs" etc/group > "$out/group" || die "the base SFS has no etc/group"
    sh "$here/harden-groups.sh" "$out/group" || die "could not take the non-root users out of the root-equivalent groups"
    chmod 644 "$out/group"
    printf 'etc/group\t%s\n' "$out/group" >> "$M.os"
    # the base's /etc/shadow with root's password field '*': the base ships the distribution's default root password,
    # which is public (su / sudo-with-the-root-password = root for any process). Mode 600 here; the image keeps the
    # base file's own 0600 root:root (patch-sfs.sh installs a replacement with the target's mode)
    ( umask 077; sudo -n unsquashfs -q -cat "$bsfs" etc/shadow > "$out/shadow" ) || die "the base SFS has no etc/shadow"
    sh "$here/lock-root-password.sh" "$out/shadow" || die "could not replace the default root password"
    chmod 600 "$out/shadow"
    printf 'etc/shadow\t%s\n' "$out/shadow" >> "$M.os"
    # pyxrt (engine#3594: AMD's IRON / mlir-air on our NPU runtime) is ABI-specific: a module the release host built for
    # another Python than the base's would ship and never import. Refused here, by the interpreter the base's
    # usr/bin/python3 LINKS to - the one the image (and release-check's pyxrt row) imports with (review cl-nvfp4).
    for _px in "$P"/1bit/python/pyxrt.*.so; do
        [ -e "$_px" ] || continue
        _bpy=$(sudo -n unsquashfs -q -ll "$bsfs" usr/bin/python3 2> /dev/null | sed -n 's|.* squashfs-root/usr/bin/python3 -> \(python3\.[0-9][0-9]*\)$|\1|p' | head -1)
        [ -n "$_bpy" ] || die "cannot read the base's python3 version (usr/bin/python3 -> python3.X in $bsfs): the pyxrt module cannot be checked"
        _btag=cpython-$(printf '%s' "${_bpy#python}" | tr -d .)-x86_64-linux-gnu
        case "$(basename "$_px")" in "pyxrt.$_btag.so") say "  pyxrt: $(basename "$_px") matches the base's $_bpy" ;;
            *) die "the payload's $(basename "$_px") is not for the base's $_bpy (want pyxrt.$_btag.so): build it with that Python" ;; esac
    done
    # Mesa's RADV Vulkan driver (os/v3/puppy/radv.pin): the base ships the Vulkan loader but no driver, so Lemonade's
    # Vulkan backends ran on the CPU (owner 27 Nov: make them work on the 8060S). The pinned .deb, sha256-checked; RADV
    # + its ICD file + copyright only. RADV_DEB=<local .deb> for an offline cut.
    _bm=$(awk '$1 == "base_mesa" { print $2 }' "$here/radv.pin")
    sudo -n unsquashfs -q -l "$bsfs" "usr/lib/x86_64-linux-gnu/$_bm" 2> /dev/null | grep -q "/$_bm\$" ||
        die "the base's Mesa is not $_bm (radv.pin): RADV must come from the base's own Mesa build - re-pin it"
    sh "$here/stage-radv.sh" "$out/radv" ${RADV_DEB:+--deb "$RADV_DEB"} || die "could not stage Mesa's RADV driver"
    for f in $(awk '$1 == "take" { print $2 }' "$here/radv.pin"); do printf '%s\t%s\n' "$f" "$out/radv/$f" >> "$M.os"; done
    # `python3 -m venv` with pip (os/v3/puppy/python-venv.pin): the base has Python 3.14 + venv but no ensurepip and no
    # pip/setuptools wheels, so a fresh install could not make a venv (AMD's IRON / mlir-air wheels, engine#3594).
    # The pin's `base` paths must be in the base SFS (another Python = re-pin). DEBS_DIR=<dir of the .debs> offline.
    for f in $(awk '$1 == "base" { print $2 }' "$here/python-venv.pin"); do
        sudo -n unsquashfs -q -l "$bsfs" "$f" 2> /dev/null | grep -q "/$f\$" ||
            die "the base SFS has no $f (python-venv.pin): its ensurepip/wheels would not match - re-pin"
    done
    sh "$here/stage-debs.sh" "$here/python-venv.pin" "$out/pyvenv" ${DEBS_DIR:+--deb-dir "$DEBS_DIR"} || die "could not stage python3 venv + pip"
    for f in $(awk '$1 == "take" { print $3 }' "$here/python-venv.pin"); do printf '%s\t%s\n' "$f" "$out/pyvenv/$f" >> "$M.os"; done
    # the base's /etc/login.defs with a range of its own for the BOX's system accounts (useradd -r: 800-899), so they
    # never take the ids the image's system accounts use (999 down); the range check covers bdrv's accounts as well,
    # which sit above the main SFS's. Only the main SFS carries login.defs in the base.
    mkdir -p "$out/ids/main" "$out/ids/bdrv"
    sudo -n unsquashfs -q -cat "$bsfs" etc/login.defs > "$out/ids/main/login.defs" || die "the base SFS has no etc/login.defs"
    for f in passwd group; do
        sudo -n unsquashfs -q -cat "$bsfs" "etc/$f" > "$out/ids/main/$f" 2> /dev/null || rm -f "$out/ids/main/$f"
        sudo -n unsquashfs -q -cat "$(ls "$BASE"/bdrv_*.sfs | head -1)" "etc/$f" > "$out/ids/bdrv/$f" 2> /dev/null || rm -f "$out/ids/bdrv/$f"
    done
    sh "$here/local-system-ids.sh" "$out/ids/main" "$out/ids/bdrv" || die "could not give the box's system accounts their own id range"
    chmod 644 "$out/ids/main/login.defs"
    printf 'etc/login.defs\t%s\n' "$out/ids/main/login.defs" >> "$M.os"
    baseid=$(sudo -n unsquashfs -q -cat "$bsfs" etc/1bit/release-identity) || die "the base SFS has no etc/1bit/release-identity"
    hsa=$(echo "$baseid" | grep '^libhsa_sha256=') || die "the base identity names no libhsa_sha256"
    { echo "payload=lemonade-onebit-$tag"; echo "payload_lemond=$plem"; echo "engine_sha256=$esha"
      echo "$hsa"; echo "built=$(date -u +%FT%TZ)"; } > "$out/release-identity"
    printf 'etc/1bit/release-identity\t%s\n' "$out/release-identity" >> "$M.os"
    # the base's rc.country, with the RTC read as UTC, as container-build.sh does (engine#3308). rc.country is a base
    # file, not an embed/ one: without this a BASE cut ships the base's `set_hwclock_type --hctosys` under
    # HWCLOCKTIME=localtime, every boot runs 4 h ahead on an RTC that holds UTC, and 1bit-logs prunes the real boots
    sudo -n unsquashfs -q -cat "$bsfs" etc/rc.d/rc.country > "$out/rc.country" || die "the base SFS has no etc/rc.d/rc.country"
    sed -i -e "s|/usr/sbin/set_hwclock_type -q --hctosys|/usr/sbin/set_hwclock_type -q utc --hctosys|" \
        -e "s|/usr/sbin/set_hwclock_type cli --hctosys|/usr/sbin/set_hwclock_type cli utc --hctosys|" "$out/rc.country"
    grep -q '/usr/sbin/set_hwclock_type -q utc --hctosys' "$out/rc.country" &&
        ! grep -qE 'set_hwclock_type [a-z-]* *--hctosys' "$out/rc.country" ||
        die "REFUSED: rc.country still reads the RTC as local time (engine#3308)"
    chmod 755 "$out/rc.country"
    printf 'etc/rc.d/rc.country\t%s\n' "$out/rc.country" >> "$M.os"
    # engine#3848 follow-up: the image has no systemd PID 1; halt/shutdown must reach Puppy's poweroff script.
    # Patch the base's poweroff script to map its halt/shutdown basenames to poweroff (shutdown -r stays reboot);
    # the halt/shutdown symlinks live in bdrv (fixed in the layer loop below), and the stubs come from embed/usr/bin.
    sudo -n unsquashfs -q -cat "$bsfs" usr/sbin/poweroff > "$out/poweroff" ||
        die "the base SFS has no usr/sbin/poweroff to patch for halt/shutdown"
    sh "$here/fix-init-commands.sh" --poweroff-file "$out/poweroff" ||
        die "could not patch the base's Puppy poweroff script for halt/shutdown"
    chmod 755 "$out/poweroff"
    printf 'usr/sbin/poweroff\t%s\n' "$out/poweroff" >> "$M.os"
    # stage root-owned with the install mode (755 executable, else 644)
    while IFS=$'\t' read -r dst src; do
        [ -f "$src" ] || die "manifest source $src is missing"
        if [ -x "$src" ]; then md=755; else md=644; fi
        sudo -n install -D -m $md -o root -g root "$src" "$F/$dst"
        printf '%s\t%s\n' "$dst" "$F/$dst"
    done < "$M.os" > "$M.staged"
    # Node.js + npm (engine#3310), as container-build.sh stages them: the pinned release, sha256-checked, with its exec
    # wrappers. stage-node.sh --manifest prints the patch-sfs rows (the tree, and the wrappers with their mode). A base
    # cut before #3311 has no Node.js, and without these rows the image fails release-check's `node` row.
    # NODE_TARBALL=<file> uses a local copy of the pinned tarball instead of downloading it (it must match the pin).
    N=$out/node-root; sudo -n rm -rf "$N"; mkdir -p "$N"
    sh "$here/stage-node.sh" "$N" ${NODE_TARBALL:+--tarball "$NODE_TARBALL"} --manifest > "$out/node.manifest" \
        2> "$logs/stage-node.log" || { cat "$logs/stage-node.log" >&2; die "Node.js could not be staged (stage-node.sh)"; }
    [ "$(wc -l < "$out/node.manifest")" -ge 2 ] || die "stage-node.sh printed no manifest rows"
    sudo -n chown -R root:root "$N"
    cat "$out/node.manifest" >> "$M.staged"
    # patch-sfs refuses a target whose bytes the base already has: keep only what differs (a tree is compared whole)
    X=$out/base-x; sudo -n rm -rf "$X"; cut -f1 "$M.staged" > "$out/os-paths.txt"
    sudo -n unsquashfs -q -n -d "$X" -ef "$out/os-paths.txt" "$bsfs" > /dev/null 2>&1 || true
    same=0
    while IFS=$'\t' read -r dst src md; do
        if [ -d "$src" ]; then
            sudo -n diff -r --no-dereference -q "$src" "$X/$dst" > /dev/null 2>&1 && { same=$((same + 1)); continue; }
        elif sudo -n cmp -s "$src" "$X/$dst"; then same=$((same + 1)); continue; fi
        printf '%s\t%s%s\n' "$dst" "$src" "${md:+$'\t'$md}" >> "$M"
    done < "$M.staged"
    sudo -n rm -rf "$X"; rm -f "$M.os" "$M.staged"
    say "  $same OS file(s) already identical in the base; patching $(($(wc -l < "$M") - 1)) + the payload"
    sudo -n chown -R root:root "$P"
    sudo -n bash "$here/patch-sfs.sh" --replace --keep-modes "$here/base-modes-keep" --manifest "$M" "$bsfs" "$O/$sfsname" \
        > "$logs/patch-sfs.log" 2>&1 || { tail -20 "$logs/patch-sfs.log"; die "patch-sfs failed"; }
    # the other layers get the engine#1474 normalisation (go-w only, no byte changes), each its own compression
    for l in bdrv fdrv zdrv; do
        src=$(ls "$BASE"/${l}_*.sfs | head -1); t=$out/layer-$l; sudo -n rm -rf "$t"
        sudo -n unsquashfs -q -n -d "$t" "$src"
        sudo -n bash "$T/scripts/base-modes.sh" "$t" --keep "$here/base-modes-keep" > "$logs/base-modes-$l.log" 2>&1 ||
            die "base-modes failed on $l"
        # engine#3848 follow-up: bdrv supplies /usr/sbin/{halt,shutdown} as systemd-sysctl symlinks above the main
        # puppy SFS; point them at Puppy's poweroff script (and replace any packaged systemctl/journalctl in this layer)
        sudo -n sh "$here/fix-init-commands.sh" "$t" || die "could not fix the init commands in $l"
        # engine#3773: the base's MES firmware replaced in place in this layer (the step after the build checks every layer)
        sudo -n sh "$here/stage-mesfw.sh" --apply "$mesfw" "$t" | sed "s|^|$l: |" >> "$logs/mesfw.log" ||
            die "could not replace the MES firmware in $l"
        # engine#3901: every firmware file this layer ships gets the WHENCE entry and the LICENSES/ file that covers it
        fwlic_run --apply "$fwlic" "$t" | sed "s|^|$l: |" >> "$logs/fwlic.log" ||
            die "could not install the firmware licence notices in $l"
        fwlic_run --check "$fwlic" "$t" >> "$logs/fwlic.log" 2>&1 ||
            { cat "$logs/fwlic.log" >&2; die "$l ships firmware without the licence notice for it (fw-licences.sh --check)"; }
        # a layer that carries its own account files gets the main SFS's treatment too: the overlay reads the FIRST
        # lower layer that has a file, and bdrv sits ABOVE the main SFS (lowerdir=/pup_b:/pup_ro2:/pup_f:/pup_z) with
        # its own passwd/group/shadow, so locking root only in the main SFS (#3552) left the base default in effect
        if sudo -n test -f "$t/etc/shadow"; then
            sudo -n sh "$here/lock-root-password.sh" "$t/etc/shadow" || die "could not replace the default root password in $l"
            say "  $l: root has no usable password in its own etc/shadow"
        fi
        if sudo -n test -f "$t/etc/group"; then
            sudo -n sh "$here/harden-groups.sh" "$t/etc/group" || die "could not harden $l's etc/group"
        fi
        case $l in zdrv) opts="-comp xz -b 128K" ;; *) opts="-comp zstd -Xcompression-level 19 -b 256K" ;; esac
        # shellcheck disable=SC2086
        # 4 processors, a 2 GB cache (as patch-sfs.sh; mksquashfs's default is every core + 25 % of RAM, 5 Dec 13:59Z)
        sudo -n mksquashfs "$t" "$O/$(basename "$src")" $opts -processors 4 -mem 2G -no-exports -no-xattrs -noappend -quiet > /dev/null
        sudo -n rm -rf "$t"
    done
    # every layer of the image that carries an etc/shadow must ship root with no usable password (never printed)
    for f in "$O"/*.sfs; do
        # a layer with no etc/shadow (fdrv, zdrv) makes unsquashfs -cat exit 2; under `set -euo pipefail` that failed the
        # assignment and killed the cut with no message (the rc2 cut, 29 Nov 19:20Z, rc 2): such a layer has no root line
        rf=$( { sudo -n unsquashfs -q -cat "$f" etc/shadow 2> /dev/null || true; } | awk -F: '$1 == "root" { print ($2 == "" ? "E" : substr($2, 1, 1)); exit }')   # E: empty = no password at all
        case $rf in ''|'*'|'!') ;; *) die "$(basename "$f") ships root with a usable password in etc/shadow" ;; esac
        if sudo -n unsquashfs -q -cat "$f" etc/login.defs > "$out/ids/check" 2> /dev/null; then
            grep -Eq '^SYS_UID_MIN[[:space:]]+800$' "$out/ids/check" && grep -Eq '^SYS_UID_MAX[[:space:]]+899$' "$out/ids/check" &&
                grep -Eq '^SYS_GID_MIN[[:space:]]+800$' "$out/ids/check" && grep -Eq '^SYS_GID_MAX[[:space:]]+899$' "$out/ids/check" ||
                die "$(basename "$f")'s etc/login.defs has no 800-899 range for the box's own system accounts"
        fi
    done
    cp "$BASE/vmlinuz" "$BASE/initrd.gz" "$O/"
    sudo -n chown -R "$(id -u):$(id -g)" "$O"
    # the zdrv carries the modules root loads: no group/other-writable path in it, whatever base-modes did above
    # (the rc4 base's zdrv shipped modules/<kver>/updates/ 0775 and its .ko 0664, cl-flm's rc2 dry run, 29 Nov)
    for f in "$O"/zdrv_*.sfs; do
        bash "$here/sfs-writable-check.sh" "$f" || die "$(basename "$f") has group/other-writable paths (sfs-writable-check.sh)"
    done
    basedesc="patched from $BASE ($(sha256sum "$bsfs" | cut -c1-16) $sfsname; base layers not rebuilt)"
fi
# engine#3773: every layer that carries gc_11_5_1_mes{_2,1}.bin[.zst] must carry the pinned bytes AND AMD's notice for
# them (usr/share/licenses/linux-firmware/LICENSE.amdgpu, pinned, + WHENCE's entries), and at least one layer must carry
# them: the overlay reads the first lower layer that has a file, so one stale copy above the new one would win. Every
# directory the kernel's loader searches counts: firmware/, firmware/updates/ and their <uname -r>/ subdirectories. A
# layer still on the old files in firmware/amdgpu (the woof path, or a layer the loop above did not repack) is repacked
# here; a stale copy in updates/ or a versioned directory is refused (it would shadow the shipped one at load time).
mesfw_lic=usr/share/licenses/linux-firmware
mesfw_paths() { sudo -n unsquashfs -lc -d '' "$1" 2> /dev/null | sed 's|^/||' |
    grep -E '^(usr/)?lib/firmware/(updates/)?([^/]+/)?amdgpu/gc_11_5_1_mes(_2|1)\.bin(\.zst)?$' || true; }
mesfw_bad() {  # <sfs> -> the firmware paths in it that are not the pinned bytes, and its missing or wrong notice
    _ps=$(mesfw_paths "$1")
    [ -n "$_ps" ] || return 0
    mkdir -p "$mesfw/check"
    for p in $_ps "$mesfw_lic/LICENSE.amdgpu"; do
        rm -f "$mesfw/check/$(basename "$p")"
        sudo -n unsquashfs -q -cat "$1" "$p" > "$mesfw/check/$(basename "$p")" 2> /dev/null
        sh "$here/stage-mesfw.sh" --check "$mesfw/check/$(basename "$p")" > /dev/null 2>&1 || echo "$p"
        rm -f "$mesfw/check/$(basename "$p")"
    done
    sudo -n unsquashfs -q -cat "$1" "$mesfw_lic/WHENCE.amdgpu-mes" 2> /dev/null | cmp -s - "$mesfw/WHENCE.amdgpu-mes" ||
        echo "$mesfw_lic/WHENCE.amdgpu-mes"
}
mesfw_n=0
for f in "$O"/*.sfs; do
    if [ -n "$(mesfw_bad "$f")" ]; then
        say "  $(basename "$f"): old MES firmware or no notice for it, replacing"
        t=$out/layer-mesfw; sudo -n rm -rf "$t"; sudo -n unsquashfs -q -n -d "$t" "$f"
        sudo -n sh "$here/stage-mesfw.sh" --apply "$mesfw" "$t" | sed "s|^|$(basename "$f"): |" >> "$logs/mesfw.log" ||
            die "could not replace the MES firmware in $(basename "$f")"
        case $(basename "$f") in zdrv_*) opts="-comp xz -b 128K" ;; *) opts="-comp zstd -Xcompression-level 19 -b 256K" ;; esac
        # shellcheck disable=SC2086
        sudo -n mksquashfs "$t" "$f.mesfw" $opts -processors 4 -mem 2G -no-exports -no-xattrs -noappend -quiet > /dev/null &&
            sudo -n mv -f "$f.mesfw" "$f" && sudo -n chown "$(id -u):$(id -g)" "$f" || die "could not repack $(basename "$f")"
        sudo -n rm -rf "$t"
    fi
    bad=$(mesfw_bad "$f")
    [ -z "$bad" ] || die "$(basename "$f") still carries MES firmware that is not the pinned one, or lacks its notice" \
        "(a copy in firmware/updates/ or a versioned directory is not replaced; it would shadow the shipped one): $bad"
    n=$(mesfw_paths "$f" | wc -l); mesfw_n=$((mesfw_n + n))
    [ "$n" -eq 0 ] || say "  $(basename "$f"): $n MES file(s), the pinned linux-firmware $(sed -n 's/^mesfw_commit=//p' "$here/pin.txt" | cut -c1-12), with $mesfw_lic/LICENSE.amdgpu"
done
[ "$mesfw_n" -gt 0 ] || die "no layer of the image carries gc_11_5_1_mes*.bin: amdgpu would not load on gfx1151 (engine#3773)"
# engine#3901: the same property for every firmware blob in the image, checked on the packed layers. The loop above put
# the notices in bdrv/fdrv/zdrv; the main SFS comes from woof-CE or the base, so a layer that still fails is repacked
# with them here, and an image that still fails is not written. A blob WHENCE has no entry for cannot be given a notice
# we do not have: it is counted in usr/share/licenses/linux-firmware/WHENCE.uncovered with the reason, and
# ONEBIT_FWLIC_STRICT=1 turns every such blob into a refusal (part 2 of the issue ships the package copyright files).
fwlic_n=0
for f in "$O"/*.sfs; do
    fwlic_run --check "$fwlic" "$f" > "$logs/fwlic-check.log" 2>&1 && continue
    say "  $(basename "$f"): firmware without its licence notices, repairing"
    t=$out/layer-fwlic; sudo -n rm -rf "$t"; sudo -n unsquashfs -q -n -d "$t" "$f"
    fwlic_run --apply "$fwlic" "$t" | sed "s|^|$(basename "$f"): |" >> "$logs/fwlic.log" ||
        die "could not install the firmware licence notices in $(basename "$f")"
    case $(basename "$f") in zdrv_*) opts="-comp xz -b 128K" ;; *) opts="-comp zstd -Xcompression-level 19 -b 256K" ;; esac
    # shellcheck disable=SC2086
    sudo -n mksquashfs "$t" "$f.fwlic" $opts -processors 4 -mem 2G -no-exports -no-xattrs -noappend -quiet > /dev/null &&
        sudo -n mv -f "$f.fwlic" "$f" && sudo -n chown "$(id -u):$(id -g)" "$f" || die "could not repack $(basename "$f")"
    sudo -n rm -rf "$t"
    fwlic_run --check "$fwlic" "$f" > "$logs/fwlic-check.log" 2>&1 ||
        { cat "$logs/fwlic-check.log" >&2
          die "$(basename "$f") ships firmware with no licence notice the image can carry (fw-licences.sh --check)"; }
    fwlic_n=$((fwlic_n + 1))
done
say "  layer notices: $(grep -c . "$logs/fwlic.log") step(s) logged, $fwlic_n layer(s) repacked, pin $(sed -n 's/^fwlic_commit=//p' "$here/pin.txt" | cut -c1-12)"
# engine#3848 follow-up: on the packed SFS set, resolve the effective commands in the overlay's precedence order:
# systemctl/journalctl must be the BusyBox-init stubs and halt/shutdown must reach the patched Puppy poweroff script.
if ! sh "$here/fix-init-commands.sh" --check-sfs "$O" > "$logs/init-commands.log" 2>&1; then
    cat "$logs/init-commands.log" >&2
    die "REFUSED: the packed image's effective init commands are wrong (systemctl/journalctl stubs, halt/shutdown -> poweroff)"
fi
say "  init commands: systemctl/journalctl are BusyBox-init stubs; halt/shutdown -> Puppy poweroff (shutdown -r -> reboot)"
say "== mkimage"
# engine#3914: the key is the passport of the set as well as of the image, so it is passed to mkimage, which signs
# /1bit/SHA256SUMS there (domain stick-set). Both or neither: a .sig that does not say which key made it cannot be
# checked against anything.
if [ -n "${RELEASE_KEY:-}" ] && [ -z "${RELEASE_KEY_ID:-}" ]; then
    die "RELEASE_KEY is set but RELEASE_KEY_ID is not: the set's SHA256SUMS.sig names the key it was made with"
fi
if [ -z "${RELEASE_KEY:-}" ] && [ -n "${RELEASE_PUB:-}" ]; then
    say "  NOTE: no RELEASE_KEY: this image's /1bit set carries no SHA256SUMS.sig, so a stick written from it cannot"
    say "        update an installed 1bit OS (1bit-update --target-data refuses that set unless --allow-unsigned)"
fi
# the other direction, and it is the one that leaves a signature nobody can check: a signed set and no key baked into
# the image, so the install has nothing to verify the set with (engine#3914 review)
if [ -n "${RELEASE_KEY:-}" ] && [ -z "${RELEASE_PUB:-}" ]; then
    die "RELEASE_KEY is set but RELEASE_PUB is not: the stick's set would be signed with a key no installed system carries, so its signature could never be checked"
fi
mkenv=(SHIM="$ESP/BOOTX64.EFI" GRUB="$ESP/grubx64.efi" MOK_MANAGER="$ESP/mmx64.efi")
if [ -n "${RELEASE_KEY:-}" ]; then mkenv+=(RELEASE_KEY="$RELEASE_KEY" RELEASE_KEY_ID="$RELEASE_KEY_ID"); fi
# engine#3868: the models this stick carries and the plan that says which of them a person chose. Both are passed
# on, and mkimage refuses a plan that names a model this build did not stage or one that does not fit data-mb.
if [ -n "${MODELS:-}" ]; then mkenv+=(MODELS="$MODELS"); fi
if [ -n "${MODELS_PLAN:-}" ] && [ -z "${MODELS:-}" ]; then
    die "MODELS_PLAN is set but MODELS is not: a plan checked against no models would refuse every name it holds"
fi
if [ -n "${MODELS_PLAN:-}" ]; then mkenv+=(MODELS_PLAN="$MODELS_PLAN"); fi
sudo -n env "${mkenv[@]}" bash "$here/mkimage.sh" "$O" "$out/image" > "$logs/mkimage.log" 2>&1 || { tail -20 "$logs/mkimage.log"; die "mkimage failed"; }
I=$out/image/1bit-os-puppy.img
isha=$(sha256sum "$I" | cut -c1-64)
say "  image $I $(stat -c %s "$I") B sha256 $isha"

# ── 5. the pre-write probe: the image's own filesystem, against the payload just built ──────────────────────────
say "== image-probe"
PROBE_WORK=$out/probe-work bash "$here/image-probe.sh" "$I" --payload "$P" --tag "$tag" 2>&1 | tee "$out/probe.log"
prc=${PIPESTATUS[0]}
[ "$prc" = 0 ] || die "the pre-write probe did not pass (exit $prc): this image must not be written"

{ echo "tag=$tag"; echo "engine=$head"; echo "lemonade=$lpin"; echo "lemond=$plem"
  echo "engine_sha256=$esha"; echo "image_sha256=$isha"; echo "base=$basedesc"; echo "cut=$(date -u +%FT%TZ)"; } > "$out/BUILT-FROM.txt"

# ── 6. keep the exact image ─────────────────────────────────────────────────────────────────────────────────────
if [ "${NO_ARCHIVE:-0}" = 1 ]; then
    say "NO_ARCHIVE=1: not archived. Image $I (sha256 $isha) - a dry cut; do not ship it"
    exit 0
fi
a=$(ARCHIVE_EXTRA="$out/probe.log $out/BUILT-FROM.txt $out/payload.sha256" bash "$here/archive-image.sh" "$I" "$tag") ||
    die "archiving failed: the image is not kept, so it is not a release image"
say "CUT $tag: $a (sha256 $isha). Write the stick FROM THIS PATH; re-check any time with:"
say "  os/v3/puppy/image-probe.sh $a --engine-sha $esha --tag $tag"
