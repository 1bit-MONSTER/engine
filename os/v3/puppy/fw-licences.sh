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
# engine#3901: every firmware file a 1bit OS layer ships must travel with the notice its licence requires. #3900 did
# that by hand for two MES files and one licence file; this does it for every file from linux-firmware's own WHENCE,
# which maps each firmware path to the licence covering it. The notices go to usr/share/licenses/linux-firmware/ in the
# layer that carries the firmware: WHENCE (the entry text of that layer's files, which is the notice for every licence
# WHENCE states inline), WHENCE.map (each of the layer's files and the licence it is under, one line per file) and the
# LICENSES/<name> files the entries name.
#
# fw-licences.sh --stage OUTDIR [--from DIR]
#     OUTDIR/WHENCE (sha256 against os/v3/puppy/pin.txt, fwlic_whence_sha256) and OUTDIR/WHENCE.map, one
#     "<firmware path><TAB><licence>[ <licence>...]" line per entry. --from DIR copies DIR/WHENCE instead of
#     downloading it.
# fw-licences.sh --apply STAGED LAYERTREE
#     Map every firmware file the layer tree carries, install the notices above into the tree, and REFUSE (2) when a
#     file WHENCE covers has no licence to carry: its entry states no licence, or the licence names a LICENSES/ file
#     that does not exist. A file WHENCE does not cover at all (firmware from another package: wireless-regdb's
#     regulatory.db, an ALSA topology) has no licence here to install; those are counted and listed in
#     WHENCE.uncovered in the same directory, so the image says which blobs it still owes a notice (engine#3901 part 2),
#     and --strict turns them into a refusal. Prints one line per file written, then "N firmware files, M licence
#     files, U uncovered". A tree with no firmware is not refused and is left untouched.
# fw-licences.sh --check STAGED LAYERTREE|LAYER.sfs
#     The same verdict without writing: 0 when every firmware file WHENCE covers has its licence on the layer and the
#     uncovered ones are declared, 2 otherwise with one line per offending file.
# fw-licences.sh --map STAGED LAYERTREE
#     The mapping alone, for a report: "<firmware path><TAB><licence>" per file, exit 0, no writes; a file WHENCE does
#     not cover prints "(no WHENCE entry)" in place of the licence.
# fw-licences.sh --map STAGED LAYERTREE
#     The mapping alone, for a report: "<firmware path><TAB><licence>" per file, exit 0, no writes.
# Env: ONEBIT_FWLIC_PIN=<pin.txt> (tests)
set -eu
prog=$(basename "$0")
here=$(cd "$(dirname "$0")" && pwd)
pin=${ONEBIT_FWLIC_PIN:-$here/pin.txt}
LICDIR=usr/share/licenses/linux-firmware
die() { echo "$prog: REFUSED: $*" >&2; exit 2; }
pinval() { v=$(sed -n "s/^$1=//p" "$pin" | head -1); [ -n "$v" ] || die "$pin has no $1"; printf '%s' "$v"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }

# A transient 429 from git.kernel.org must not abort a cut (BACKLOG line 515): retry each download.
curl_retry() {  # <url> <out>
    curl -fsSL --retry 5 --retry-delay 2 --retry-max-time 180 --retry-connrefused \
        -A 1bit-image-build "$1" -o "$2"
}

# WHENCE -> "<path>\t<licence>[ <licence>...]". A block runs from one dashed line to the next, and its File: and Link:
# names share its licence. The licence is the SPDX-License-Identifier the entry carries (LicenseRef-<token>; a token
# that names a file in LICENSES/ is that file); a block with no SPDX line falls back to the file its Licence: prose says
# to see, and a block with neither says so rather than being guessed at.
parse() {  # <WHENCE>
    awk '
    function emit() {
        for (i = 1; i <= nf; i++) if (F[i] != "")
            print F[i] "\t" (lic != "" ? lic : (seen != "" ? seen : "NO-LICENCE-LINE"))
        nf = 0; lic = ""; seen = ""
    }
    /^-{10,}[ \t]*$/ { emit(); next }
    /^Driver:/ { emit(); next }
    /^File:/ { f = $0; sub(/^File:[ \t]*/, "", f); sub(/[ \t]+$/, "", f); F[++nf] = f; next }
    /^Link:/ {
        f = $0; sub(/^Link:[ \t]*/, "", f); sub(/[ \t]+$/, "", f)
        if ((i = index(f, "->")) > 0) { a = substr(f, 1, i - 1); b = substr(f, i + 2)
            sub(/[ \t]+$/, "", a); sub(/^[ \t]+/, "", b); F[++nf] = b; F[++nf] = a }
        else F[++nf] = f
        next
    }
    /^SPDX-License-Identifier:/ {
        t = $0; sub(/^SPDX-License-Identifier:[ \t]*/, "", t); sub(/[ \t]+$/, "", t); sub(/^LicenseRef-/, "", t)
        if (t != "" && index(" " lic " ", " " t " ") == 0) lic = (lic == "" ? t : lic " " t)
        next
    }
    /^Licen[cs]e:/ {
        if (lic == "" && match($0, /See [A-Za-z0-9._-]+ for detail/)) {
            s = substr($0, RSTART + 4, RLENGTH - 4); sub(/ for detail.*/, "", s); seen = s
        }
        next
    }
    END { emit() }' "$1"
}

# A token names a licence file when it looks like one (LICENCE.cypress, LICENSE.amdgpu, LICENCE.ralink-firmware.txt).
# Anything else (Redistributable, proprietary, GPL-2.0-only) is licence text WHENCE states in the entry itself, so the
# installed WHENCE carries that notice and no separate file is needed.
licences_of() {  # <licence string>
    for t in $1; do case $t in LICEN[CS]E.*) printf '%s\n' "$t" ;; esac; done
}

# The kernel loader also reads <fw>/updates/ and <fw>/<kernel version>/, and .zst/.xz/.gz (CONFIG_FW_LOADER_COMPRESS);
# a layer may keep firmware at usr/lib/firmware or at lib/firmware (merged-/usr makes the second a link to the first).
firmware_list() {  # <layertree> -> one path per line, relative to the firmware dir
    for root in usr/lib/firmware lib/firmware; do
        [ -d "$1/$root" ] || continue
        [ -L "$1/$root" ] && continue
        # Symlinks count: they are shipped firmware paths (fdrv carries 2,592 of them) and the image listing cannot
        # tell them apart from files, so counting only regular files here made --apply's declaration and --check's
        # reading of the same layer disagree -- a packed layer then failed on the links --apply never looked at.
        ( cd "$1/$root" && find . \( -type f -o -type l \) -print ) | sed 's|^\./||'
    done | sort -u
}

# Files a layer carries from a .sfs listing (unsquashfs -lc, names without a leading slash), same relative form.
# -lc prints a directory without a trailing slash, so a long listing (unsquashfs -ll) is what tells them apart:
# fdrv's usr/lib/firmware/amd-ucode is a directory, and counting it as a firmware file refused the whole layer.
sfs_list() {  # <listing> [<long listing>]
    if [ -n "${2:-}" ]; then
        awk '$1 ~ /^d/ { print $NF }' "$2" | sort -u > "$rows.dirs"
        grep -vxF -f "$rows.dirs" "$1"
    else
        cat "$1"
    fi | grep -E '^(squashfs-root/)?(usr/)?lib/firmware/' |
        sed -E 's|^(squashfs-root/)?(usr/)?lib/firmware/||' | grep -v '/$' | grep -v '^$' | sort -u
}

# Whether the layer carries a path, and a file's text. A layer *tree* answers from the filesystem; a LAYER.sfs cannot
# be joined to a path, so it answers from the listing $rows.ls (unsquashfs -lc) and unsquashfs -cat. $t and $rows are
# the caller's; without these, --check on a packed image fails every membership test and no cut can write one.
layer_has() {  # <rel> - carried, and non-empty in a tree
    if [ -d "$t" ]; then [ -s "$t/$1" ]; else grep -qxF -e "$1" -e "squashfs-root/$1" "$rows.ls"; fi
}
layer_has_file() {  # <rel> - carried, as a file
    if [ -d "$t" ]; then [ -f "$t/$1" ]; else grep -qxF -e "$1" -e "squashfs-root/$1" "$rows.ls"; fi
}
layer_text() {  # <rel>
    if [ -d "$t" ]; then cat "$t/$1"; else unsquashfs -cat "$t" "$1" 2> /dev/null; fi
}

# <map> <list> -> "<path>\t<licence>\t<WHENCE name>" per file on stdout, one REFUSED line per file that does not map on stderr; exits 1
# when any file was refused. WHENCE names a file by the loader's path, so a layer's path is looked up as written, then
# without the compression suffix, without an updates/ prefix and without a leading <kernel version>/ directory; a file
# WHENCE names under another directory is still that file when its basename is unambiguous in WHENCE.
map_list() {
    awk -F'\t' -v prog="$prog" '
    NR == FNR { lic[$1] = $2; b = $1; sub(/.*\//, "", b); n[b]++; bv[b] = $2; bk[b] = $1; next }
    {
        rel = $0
        if (rel == "" || rel ~ /\/$/) next
        q = rel; sub(/\.zst$/, "", q); sub(/\.xz$/, "", q); sub(/\.gz$/, "", q)
        c[1] = rel
        c[2] = q
        c[3] = rel; sub(/^updates\//, "", c[3])
        c[4] = q; sub(/^updates\//, "", c[4])
        c[5] = q; sub(/^[^\/]+\//, "", c[5])
        c[6] = c[5]; sub(/^updates\//, "", c[6])
        found = ""; key = ""
        for (i = 1; i <= 6; i++) if (c[i] != "" && (c[i] in lic)) { found = lic[c[i]]; key = c[i]; break }
        if (found == "") { b = q; sub(/.*\//, "", b); if (n[b] == 1) { found = bv[b]; key = bk[b] } }
        if (found == "") { print rel "\t!\t"; next }
        if (found == "NO-LICENCE-LINE") { print rel "\t!NOLIC\t" key; next }
        print rel "\t" found "\t" key
    }
    END { exit rc ? 1 : 0 }' "$1" "$2"
}

# The blocks of WHENCE that cover a layer's files, verbatim, so the notice for an inline licence is the entry itself.
entries_for() {  # <WHENCE> <rows>
    awk -F'\t' '
    function flush() { if (keep) { printf "%s", buf; n++ } keep = 0; buf = "" }
    NR == FNR { if ($3 != "") want[$3] = 1; next }
    /^-{10,}[ \t]*$/ { flush(); buf = $0 "\n"; next }
    {
        buf = buf $0 "\n"
        t = $0
        if (t ~ /^(File|Link):/) {
            sub(/^(File|Link):[ \t]*/, "", t); sub(/[ \t]+$/, "", t)
            if (t in want) keep = 1
            else if ((i = index(t, "->")) > 0) {
                a = substr(t, 1, i - 1); b = substr(t, i + 2)
                sub(/[ \t]+$/, "", a); sub(/^[ \t]+/, "", b)
                if (a in want || b in want) keep = 1
            }
        }
    }
    END { flush(); exit (n > 0) ? 0 : 1 }' "$2" "$1"
}

case ${1:-} in
--stage)
    [ $# -eq 2 ] || { [ $# -eq 4 ] && [ "$3" = --from ]; } || die "usage: $prog --stage OUTDIR [--from DIR]"
    out=$2; from=
    [ $# -eq 4 ] && from=$4
    commit=$(pinval fwlic_commit); base=$(pinval fwlic_url_base)
    mkdir -p "$out"
    if [ -n "$from" ]; then
        cp "$from/WHENCE" "$out/WHENCE" || die "no $from/WHENCE"
        # a directory of fixtures (and a re-stage from a previous one) brings its LICENSES/ files with it
        for f in "$from"/LICENSES/*; do
            [ -f "$f" ] || continue
            mkdir -p "$out/LICENSES"
            cp "$f" "$out/LICENSES/" || die "could not copy $f"
        done
    else
        curl_retry "$base/WHENCE?id=$commit" "$out/WHENCE" ||
            die "could not download $base/WHENCE?id=$commit"
    fi
    [ "$(sha "$out/WHENCE")" = "$(pinval fwlic_whence_sha256)" ] ||
        die "WHENCE sha256 $(sha "$out/WHENCE") is not the pinned $(pinval fwlic_whence_sha256)"
    parse "$out/WHENCE" > "$out/WHENCE.map" || die "could not parse $out/WHENCE"
    [ -s "$out/WHENCE.map" ] || die "$out/WHENCE lists no firmware files"
    chmod 644 "$out/WHENCE" "$out/WHENCE.map"
    printf '%s: linux-firmware %.12s, WHENCE sha256 %s, %s entries\n' "$prog" "$commit" \
        "$(pinval fwlic_whence_sha256 | cut -c1-16)" "$(wc -l < "$out/WHENCE.map")"
    ;;
--apply | --check | --map)
    mode=$1
    [ $# -eq 3 ] || die "usage: $prog $mode STAGED LAYERTREE"
    st=$2; t=$3
    strict=0; [ "${ONEBIT_FWLIC_STRICT:-0}" = 1 ] && strict=1
    commit=$(pinval fwlic_commit); base=$(pinval fwlic_url_base)
    [ -s "$st/WHENCE.map" ] && [ -s "$st/WHENCE" ] || die "$st has no staged WHENCE (run --stage first)"
    rows=$st/rows.$$; trap 'rm -f "$rows" "$rows.map" "$rows.unc" "$rows.cov" "$rows.decl"' EXIT INT TERM
    if [ "$mode" = --check ] && [ ! -d "$t" ]; then
        [ -f "$t" ] || die "$t is neither a layer tree nor a layer image"
        unsquashfs -lc "$t" > "$rows.ls" 2> /dev/null || die "could not list $t"
        unsquashfs -ll "$t" 2> /dev/null | sfs_list "$rows.ls" - > "$rows" || true
        trap 'rm -f "$rows" "$rows.map" "$rows.unc" "$rows.cov" "$rows.decl" "$rows.ls" "$rows.dirs"' EXIT INT TERM
    else
        firmware_list "$t" > "$rows"
    fi
    map_list "$st/WHENCE.map" "$rows" > "$rows.map" || exit 2
    n=$(wc -l < "$rows.map" | tr -d ' ')
    if [ "$mode" = --map ]; then
        awk -F'\t' '{ if ($2 == "!") print $1 "\t(no WHENCE entry)"
            else if ($2 == "!NOLIC") print $1 "\t(entry states no licence)"
            else print $1 "\t" $2 }' "$rows.map"; exit 0
    fi
    [ "$n" = 0 ] && { echo "$prog: no firmware in $t, nothing to carry"; exit 0; }
    awk -F'\t' '$2 == "!" || $2 == "!NOLIC" { print $1 }' "$rows.map" > "$rows.unc"
    uncovered=$(wc -l < "$rows.unc" | tr -d ' ')
    awk -F'\t' '$2 != "!" && $2 != "!NOLIC"' "$rows.map" > "$rows.cov"
    needs=$(awk -F'\t' '{ k = split($2, tok, " ")
        for (i = 1; i <= k; i++) if (tok[i] ~ /^LICEN[CS]E\./) print tok[i] }' "$rows.cov" | sort -u | tr '\n' ' ')
    if [ "$strict" = 1 ] && [ "$uncovered" != 0 ]; then
        awk -F'\t' -v prog="$prog" '$2 == "!" { print prog ": REFUSED: " $1 " has no WHENCE entry, so no licence to carry" }' "$rows.map" >&2
        awk -F'\t' -v prog="$prog" '$2 == "!NOLIC" { print prog ": REFUSED: " $1 ": the WHENCE entry for it states no licence" }' "$rows.map" >&2
        exit 2
    fi
    if [ "$mode" = --check ]; then
        bad=0
        for l in $needs; do
            layer_has "$LICDIR/LICENSES/$l" ||
                { echo "$prog: REFUSED: $t carries no $LICDIR/LICENSES/$l, which its entries name" >&2; bad=1; }
        done
        for f in WHENCE WHENCE.map; do
            layer_has "$LICDIR/$f" || { echo "$prog: REFUSED: $t carries no $LICDIR/$f" >&2; bad=1; }
        done
        decl=$rows.decl; rm -f "$decl"
        layer_has_file "$LICDIR/WHENCE.uncovered" && layer_text "$LICDIR/WHENCE.uncovered" > "$decl"
        if [ -s "$decl" ]; then
            declared=$(sed -n 's/^# \([0-9][0-9]*\) files$/\1/p' "$decl")
            [ "$declared" = "$uncovered" ] || {
                echo "$prog: REFUSED: $decl declares $declared uncovered files, the layer ships $uncovered" >&2
                bad=1
            }
        elif [ "$uncovered" != 0 ]; then
            echo "$prog: REFUSED: $t ships $uncovered firmware files WHENCE does not cover and no $LICDIR/WHENCE.uncovered" >&2
            bad=1
        fi
        if [ "$uncovered" != 0 ]; then
            while IFS= read -r rel; do
                [ -s "$decl" ] && cut -f1 "$decl" | grep -qxF "$rel" && continue
                echo "$prog: REFUSED: $t ships $rel, which WHENCE does not cover, and does not declare it" >&2
                bad=1
            done < "$rows.unc"
        fi
        [ "$bad" = 0 ] || exit 2
        echo "$prog: $(wc -l < "$rows.cov" | tr -d ' ') firmware files under a licence the layer carries, $uncovered uncovered and declared"
        exit 0
    fi
    for p in usr usr/share usr/share/licenses "$LICDIR"; do
        [ -L "$t/$p" ] && die "$LICDIR goes through the symlink $t/$p"
    done
    mkdir -p "$t/$LICDIR/LICENSES" || die "could not create $t/$LICDIR"
    for l in $needs; do
        [ -s "$st/LICENSES/$l" ] && continue
        mkdir -p "$st/LICENSES"
        curl_retry "$base/LICENSES/$l?id=$commit" "$st/LICENSES/$l.tmp" ||
            { rm -f "$st/LICENSES/$l.tmp"; die "WHENCE names LICENSES/$l and it could not be downloaded"; }
        chmod 644 "$st/LICENSES/$l.tmp" && mv -f "$st/LICENSES/$l.tmp" "$st/LICENSES/$l"
        [ -s "$st/LICENSES/$l" ] || die "LICENSES/$l is empty at $(printf '%.12s' "$commit")"
    done
    for f in WHENCE WHENCE.map; do
        [ -L "$t/$LICDIR/$f" ] && die "$LICDIR/$f is a symlink in $t"
    done
    cut -f1,2 "$st/WHENCE.map" > "$t/$LICDIR/WHENCE.map.tmp" && cp "$t/$LICDIR/WHENCE.map.tmp" "$t/$LICDIR/WHENCE.map" && rm -f "$t/$LICDIR/WHENCE.map.tmp" && chmod 644 "$t/$LICDIR/WHENCE.map" ||
        die "could not install $LICDIR/WHENCE.map"
    echo "$LICDIR/WHENCE.map"
    { printf '# engine#3901: firmware this layer ships that linux-firmware WHENCE at %s does not cover.\n' "$commit"
      printf '# These are another package\047s files (wireless-regdb, an ALSA topology, an old firmware the tree keeps), so\n'
      printf '# the notice to carry is that package\047s copyright file, which the image does not have yet: part 2 of the\n'
      printf '# issue, with the counts below. Nothing else may appear here -- fw-licences.sh --apply fails closed.\n'
      printf '# %s files\n' "$uncovered"
      awk -F'\t' '$2 == "!" { print $1 "\t(no WHENCE entry)" }' "$rows.map"
      awk -F'\t' '$2 == "!NOLIC" { print $1 "\t(entry states no licence)" }' "$rows.map"; } > "$t/$LICDIR/WHENCE.uncovered" && chmod 644 "$t/$LICDIR/WHENCE.uncovered" ||
        die "could not install $LICDIR/WHENCE.uncovered"
    echo "$LICDIR/WHENCE.uncovered"
    { printf '# linux-firmware WHENCE at %s: the entries for the files this layer ships (engine#3901)\n' "$commit"
      # a layer whose firmware is ALL uncovered (the main SFS: regulatory.db + one ALSA topology) has no entry to copy;
      # entries_for's "nothing matched" is then the expected answer, not a failed write (engine#3920 follow-up)
      entries_for "$st/WHENCE" "$rows.map" || [ ! -s "$rows.cov" ]; } > "$t/$LICDIR/WHENCE" || die "could not write $LICDIR/WHENCE"
    chmod 644 "$t/$LICDIR/WHENCE"
    echo "$LICDIR/WHENCE"
    for l in $needs; do
        [ -L "$t/$LICDIR/LICENSES/$l" ] && die "$LICDIR/LICENSES/$l is a symlink in $t"
        cp "$st/LICENSES/$l" "$t/$LICDIR/LICENSES/$l" && chmod 644 "$t/$LICDIR/LICENSES/$l" ||
            die "could not install $LICDIR/LICENSES/$l"
        echo "$LICDIR/LICENSES/$l"
    done
    echo "$prog: $(wc -l < "$rows.cov" | tr -d ' ') firmware files, $(printf '%s\n' $needs | grep -c .) licence files, $uncovered uncovered"
    ;;
*)
    sed -n "/^# $prog --stage/,/^# Env:/p" "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
esac
