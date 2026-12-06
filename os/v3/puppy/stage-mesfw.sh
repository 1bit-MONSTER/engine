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
# engine#3773: the gfx1151 MES firmware 1bit OS ships. The base's linux-firmware (dea4e8a3, Feb 2026) has MES 0x86 /
# KIQ 0x6f, and a GPU page fault there ended in a whole-GPU MODE2 reset. linux-firmware 7a4a30b05a99 (16 Oct 2026,
# "amdgpu: update GC 11.5.1 firmware") brings MES 0x96 / KIQ 0x75; on strixhalo (6 Dec, ~/briefs/FW-SWAP-3773.md) the
# same fault was recovered with a per-queue reset and no MODE2. The image REPLACES the base's two files in place,
# in every layer that carries them, so the image and a save-layer override of the same names agree.
#
# stage-mesfw.sh --stage OUTDIR [--from DIR]   the pinned files (downloaded, or from DIR), sha256-checked against
#                                              os/v3/puppy/pin.txt (mesfw_*), as OUTDIR/<name>.bin and <name>.bin.zst
#                                              (zstd -19 with a checksum, as the distribution's own; round-trip checked),
#                                              plus AMD's LICENSE.amdgpu (pinned) and WHENCE's entries for the two files
#                                              (DIR then holds LICENSE.amdgpu and WHENCE too)
# stage-mesfw.sh --apply STAGED LAYERTREE      replace each MES file a layer tree carries (usr/lib/firmware/amdgpu or
#                                              lib/firmware/amdgpu, .bin.zst or .bin) with the staged one, and install
#                                              the licence and WHENCE entries at usr/share/licenses/linux-firmware/ in
#                                              that layer; prints one line per file written and exits 0 (a layer
#                                              without them is untouched)
# stage-mesfw.sh --check FILE.bin[.zst]        0 when FILE is one of the pinned MES files (decompressed if .zst)
# Env: ONEBIT_MESFW_PIN=<pin.txt> (tests)
set -eu
prog=$(basename "$0")
here=$(cd "$(dirname "$0")" && pwd)
pin=${ONEBIT_MESFW_PIN:-$here/pin.txt}
NAMES="gc_11_5_1_mes_2 gc_11_5_1_mes1"
# The firmware's licence travels with it (LICENSE.amdgpu: "you must reproduce the above copyright notice"): the base image
# carries no linux-firmware notice at all (its doc dirs are stripped), so the files this script ships bring their own.
LICDIR=usr/share/licenses/linux-firmware
die() { echo "$prog: REFUSED: $*" >&2; exit 2; }
pinval() { v=$(sed -n "s/^$1=//p" "$pin" | head -1); [ -n "$v" ] || die "$pin has no $1"; printf '%s' "$v"; }
want() { case $1 in gc_11_5_1_mes_2) pinval mesfw_mes_2_sha256 ;; gc_11_5_1_mes1) pinval mesfw_mes1_sha256 ;; esac; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
# zstd: the zstd CLI, else Python's own (3.14+ compression.zstd); both write one frame with the content size and an XXH64
# checksum, and every use below is checked on the DECOMPRESSED bytes, so either is the same file to the kernel's loader
zc() {  # <in> <out>
    if command -v zstd > /dev/null; then zstd -q -19 --check "$1" -o "$2"; else
        python3 -I -c 'import sys; from compression import zstd as z
open(sys.argv[2], "wb").write(z.compress(open(sys.argv[1], "rb").read(), options={z.CompressionParameter.compression_level: 19, z.CompressionParameter.checksum_flag: 1}))' "$1" "$2"; fi
}
zd() {  # <in> -> stdout
    if command -v zstd > /dev/null; then zstd -dc "$1"; else
        python3 -I -c 'import sys; from compression import zstd as z; sys.stdout.buffer.write(z.decompress(open(sys.argv[1], "rb").read()))' "$1"; fi
}

case ${1:-} in
--stage)
    [ $# -eq 2 ] || [ $# -eq 4 ] && [ -n "${2:-}" ] || die "usage: $prog --stage OUTDIR [--from DIR]"
    out=$2; from=
    [ $# -eq 4 ] && { [ "$3" = --from ] || die "usage: $prog --stage OUTDIR [--from DIR]"; from=$4; }
    command -v zstd > /dev/null || python3 -I -c 'import compression.zstd' 2> /dev/null ||
        die "zstd is missing (neither the zstd CLI nor Python's compression.zstd)"
    commit=$(pinval mesfw_commit); base=$(pinval mesfw_url_base)
    mkdir -p "$out"
    for n in $NAMES; do
        if [ -n "$from" ]; then
            cp "$from/$n.bin" "$out/$n.bin" || die "no $from/$n.bin"
        else
            curl -fsSL -A 1bit-image-build "$base/amdgpu/$n.bin?id=$commit" -o "$out/$n.bin" ||
                die "could not download $base/amdgpu/$n.bin?id=$commit"
        fi
        [ "$(sha "$out/$n.bin")" = "$(want $n)" ] || die "$n.bin sha256 $(sha "$out/$n.bin") is not the pinned $(want $n)"
        rm -f "$out/$n.bin.zst"
        zc "$out/$n.bin" "$out/$n.bin.zst" || die "zstd failed on $n.bin"
        [ "$(zd "$out/$n.bin.zst" | sha256sum | cut -d' ' -f1)" = "$(want $n)" ] || die "$n.bin.zst does not round-trip"
        chmod 644 "$out/$n.bin" "$out/$n.bin.zst"
        echo "$prog: $n.bin linux-firmware $(printf '%.12s' "$commit") sha256 $(want $n | cut -c1-16)"
    done
    if [ -n "$from" ]; then
        cp "$from/LICENSE.amdgpu" "$out/LICENSE.amdgpu" && cp "$from/WHENCE" "$out/WHENCE.full" || die "no $from/LICENSE.amdgpu or WHENCE"
    else
        curl -fsSL -A 1bit-image-build "$base/LICENSES/LICENSE.amdgpu?id=$commit" -o "$out/LICENSE.amdgpu" &&
            curl -fsSL -A 1bit-image-build "$base/WHENCE?id=$commit" -o "$out/WHENCE.full" ||
            die "could not download LICENSE.amdgpu / WHENCE at $commit"
    fi
    [ "$(sha "$out/LICENSE.amdgpu")" = "$(pinval mesfw_license_sha256)" ] ||
        die "LICENSE.amdgpu sha256 $(sha "$out/LICENSE.amdgpu") is not the pinned $(pinval mesfw_license_sha256)"
    # WHENCE's amdgpu block, cut to the files shipped here and the licence line that covers them
    { echo "# linux-firmware WHENCE at $commit: the entries for the files 1bit OS ships from it (engine#3773)"
      awk '/^Driver: amdgpu /{p=1; print; next} p && /^-----/{exit}
           p && /^File: amdgpu\/gc_11_5_1_mes(_2|1)\.bin$/{print; f++} p && /^Licen[cs]e:/{l=$0} END{print l; exit (f == 2 && l != "") ? 0 : 1}' \
          "$out/WHENCE.full"; } > "$out/WHENCE.amdgpu-mes" || die "WHENCE at $commit does not list both MES files with a licence"
    grep -q 'LICENSE.amdgpu' "$out/WHENCE.amdgpu-mes" || die "WHENCE at $commit does not put the MES files under LICENSE.amdgpu"
    rm -f "$out/WHENCE.full"; chmod 644 "$out/LICENSE.amdgpu" "$out/WHENCE.amdgpu-mes"
    echo "$prog: LICENSE.amdgpu sha256 $(pinval mesfw_license_sha256 | cut -c1-16) and WHENCE's MES entries"
    ;;
--apply)
    [ $# -eq 3 ] || die "usage: $prog --apply STAGED LAYERTREE"
    st=$2; t=$3
    for n in $NAMES; do [ -s "$st/$n.bin" ] && [ -s "$st/$n.bin.zst" ] || die "$st has no staged $n (run --stage first)"; done
    [ -s "$st/LICENSE.amdgpu" ] && [ -s "$st/WHENCE.amdgpu-mes" ] || die "$st has no staged licence (run --stage first)"
    wrote=0
    for d in usr/lib/firmware/amdgpu lib/firmware/amdgpu; do
        # lib -> usr/lib in a merged-/usr layer: the same directory, replaced once (through its real path)
        case $d in lib/*) [ -L "$t/lib" ] && continue ;; esac
        [ -d "$t/$d" ] && [ ! -L "$t/$d" ] || continue
        for n in $NAMES; do
            for ext in .bin.zst .bin; do
                f=$t/$d/$n$ext
                [ -e "$f" ] || [ -L "$f" ] || continue
                [ -L "$f" ] && die "$d/$n$ext is a symlink in $t (not a file this script replaces)"
                cp "$st/$n$ext" "$f.mesfw.new" && chmod 644 "$f.mesfw.new" && mv -f "$f.mesfw.new" "$f" ||
                    die "could not replace $f"
                echo "$d/$n$ext"; wrote=1
            done
        done
    done
    if [ "$wrote" = 1 ]; then
        [ -L "$t/usr" ] || [ -L "$t/usr/share" ] || [ -L "$t/$LICDIR" ] && die "$LICDIR goes through a symlink in $t"
        mkdir -p "$t/$LICDIR" || die "could not create $t/$LICDIR"
        for l in LICENSE.amdgpu WHENCE.amdgpu-mes; do
            [ -L "$t/$LICDIR/$l" ] && die "$LICDIR/$l is a symlink in $t"
            cp "$st/$l" "$t/$LICDIR/$l" && chmod 644 "$t/$LICDIR/$l" || die "could not install $LICDIR/$l"
            echo "$LICDIR/$l"
        done
    fi
    ;;
--check)
    [ $# -eq 2 ] && [ -f "$2" ] || die "usage: $prog --check FILE"
    case $2 in *.zst) got=$(zd "$2" 2> /dev/null | sha256sum | cut -d' ' -f1) ;; *) got=$(sha "$2") ;; esac
    [ "$(basename "$2")" = LICENSE.amdgpu ] && { [ "$got" = "$(pinval mesfw_license_sha256)" ]; exit $?; }
    for n in $NAMES; do case $(basename "$2") in "$n".bin|"$n".bin.zst) [ "$got" = "$(want $n)" ]; exit $? ;; esac; done
    die "$2 is not one of the MES files ($NAMES)"
    ;;
*)
    sed -n "/^# $prog --stage/,/^# Env:/p" "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
esac
