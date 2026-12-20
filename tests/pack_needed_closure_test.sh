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
# pack_needed_closure_test.sh - the engine's own packages carry every library their programs load.
#
# The v2026.51 cut built the .deb, the .rpm, the Arch package and the tarball with a `1bit` that NEEDs
# libllama-server-impl.so, libllama-common.so.1, libllama.so.1, libggml.so.1 and libggml-base.so.1 from beside itself
# and with none of the five in the payload: scripts/mk-plugin-package.sh copied a list of names kept by hand, and the
# list had not followed scripts/package-linux.sh when the server went in-process. Every check on the build machine was
# green (ldd finds the build's libraries there); a clean container answered "error while loading shared libraries".
# No CI job builds the packages, so nothing on a pull request could see it either. This test is that check, on
# compiled fixtures, with no build tree, no GPU, no network and no docker:
#   1. pack_needed_closure (scripts/pack-elf.sh) passes a closed tree and names a NEEDED library that is missing,
#      that is in the tree but not where the ELF's RUNPATH looks, that only an out-of-tree or an absolute RUNPATH
#      would find, or whose soname link points out of the tree; every entry of a RUNPATH is read; a declared system
#      library (PACK_SYSTEM_LIBS) is not asked for;
#   2. scripts/mk-plugin-package.sh, run for real on a bundle shaped like package-linux.sh's stage (PKG_STAGE_ONLY:
#      the payload tree, no package), carries EVERY path of the bundle - the libraries beside 1bit, the ggml modules
#      nothing NEEDs (1bit dlopens them), hrx-keepalive, and a file no list has ever named - and its 1bit starts with
#      nothing but the payload on the library path;
#   3. the same script refuses a bundle whose 1bit needs a library the bundle does not have, and names it; and one
#      without a backend module or hrx-keepalive, which 1bit opens by name and no NEEDED entry shows;
#   4. every soname PACK_SYSTEM_LIBS allows has its package in the .deb's Depends and in the PKGBUILD's depends
#      (PACK_SYSTEM_DEPS is the one table; the .rpm's Requires come from rpm's own ELF dependency generator).
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=../scripts/pack-elf.sh
. "$here/../scripts/pack-elf.sh"
mk=$here/../scripts/mk-plugin-package.sh
# the CI build job compiles with gcc-16 and has no bare `cc` (the same probe as pack_origin_rpath_test.sh); it installs
# binutils, so every tool this needs is in the container and a missing one is a failure, not a skip
cc=${CC:-}
if [ -z "$cc" ]; then
    for cand in cc gcc gcc-16 gcc-15 clang; do command -v "$cand" > /dev/null 2>&1 && { cc=$cand; break; }; done
fi
[ -n "$cc" ] || { echo "pack_needed_closure_test: no C compiler found (tried \$CC, cc, gcc, gcc-16, gcc-15, clang)"; exit 2; }
for t in readelf ldd; do command -v "$t" > /dev/null || { echo "pack_needed_closure_test: no $t"; exit 2; }; done
w=$(mktemp -d); trap 'rm -rf "$w"' EXIT
fails=0
ok() { echo "  ok   $*"; }
no() { echo "  FAIL $*"; fails=$((fails + 1)); }

echo 'int base(void){return 7;}' > "$w/base.c"
echo 'int base(void); int impl(void){return base();}' > "$w/impl.c"
echo 'int impl(void); int main(void){return impl() == 7 ? 0 : 1;}' > "$w/main.c"
echo 'int main(void){return 0;}' > "$w/plain.c"
origin='-Wl,--enable-new-dtags,-rpath,$ORIGIN'

# mkbundle <dir>: the shape package-linux.sh stages - 1bit, the libraries it NEEDs beside it (one behind a soname
# link, as libggml-base.so.1 -> .so.1.2.0 is), a module nothing NEEDs, hrx-keepalive, and the directories
mkbundle() {
    local b=$1
    mkdir -p "$b/hrx/llama/bin" "$b/loom" "$b/npu/kernels" "$b/scripts" "$b/tools" "$b/config" || return 1
    "$cc" -shared -fPIC -o "$b/libggml-base.so.1.2.0" "$w/base.c" -Wl,-soname,libggml-base.so.1 || return 1
    ln -s libggml-base.so.1.2.0 "$b/libggml-base.so.1"
    "$cc" -shared -fPIC -o "$b/libllama-server-impl.so" "$w/impl.c" -L"$b" -l:libggml-base.so.1 \
        -Wl,-soname,libllama-server-impl.so "$origin" || return 1
    "$cc" -shared -fPIC -o "$b/libggml-cpu-x64.so" "$w/impl.c" -L"$b" -l:libggml-base.so.1 "$origin" || return 1
    "$cc" -shared -fPIC -o "$b/libggml.so.1" "$w/impl.c" -L"$b" -l:libggml-base.so.1 -Wl,-soname,libggml.so.1 "$origin" || return 1
    "$cc" -shared -fPIC -o "$b/libggml-hrx.so" "$w/impl.c" -L"$b" -l:libggml-base.so.1 "$origin" || return 1
    # a DL-shaped 1bit: it NEEDs libggml.so.1 (--no-as-needed: the fixture calls nothing in it) and carries no backend
    "$cc" -o "$b/1bit" "$w/main.c" -L"$b" -l:libllama-server-impl.so -Wl,--no-as-needed -l:libggml.so.1 \
        -l:libggml-base.so.1 "$origin" || return 1
    "$cc" -o "$b/hrx-keepalive" "$w/plain.c" || return 1
    "$cc" -shared -fPIC -o "$b/hrx/llama/bin/libhsa-runtime64.so.1" "$w/base.c" || return 1
    "$cc" -shared -fPIC -o "$b/hrx/llama/bin/libhsa-amd-aqlprofile64.so.1" "$w/base.c" || return 1
    printf '#!/bin/sh\nexit 0\n' | tee "$b/hrx/llama/bin/llama-server" "$b/loom/loom-serve" "$b/loom/loom-fetch" \
        "$b/lemonade-hrx" > /dev/null
    chmod 0755 "$b/hrx/llama/bin/llama-server" "$b/loom/loom-serve" "$b/loom/loom-fetch" "$b/lemonade-hrx"
    for f in NOTICE NOTICE-BINARY LICENSE LICENSE-BINARY README.txt scripts/repack_gguf.py tools/gguf_to_q4nx.py \
             config/loom-routes.json a-file-no-list-names; do echo fixture > "$b/$f"; done
}

# ── 1. pack_needed_closure ───────────────────────────────────────────────────────────────────────────────────────────
t=$w/tree; mkbundle "$t" || { echo "pack_needed_closure_test: the fixture did not compile"; exit 2; }
out=$(pack_needed_closure "$t")
[ -z "$out" ] && ok "a closed tree is closed (libc is a declared system library, not asked for)" ||
    no "a closed tree reported: $out"
out=$(PACK_SYSTEM_LIBS='' pack_needed_closure "$t")
printf '%s\n' "$out" | grep -q '^1bit: libc\.so\.6$' && ok "a soname leaves the allow-list and is asked for" ||
    no "with an empty PACK_SYSTEM_LIBS, 1bit's libc.so.6 was not reported: $out"
mv "$t/libllama-server-impl.so" "$w/held.so"
out=$(pack_needed_closure "$t")
[ "$out" = "1bit: libllama-server-impl.so" ] && ok "a missing library is named with the file that needs it" ||
    no "missing libllama-server-impl.so reported as: '$out'"
# in the tree, but not where the RUNPATH ($ORIGIN) looks: the loader would not find it either
mv "$w/held.so" "$t/hrx/llama/bin/libllama-server-impl.so"
out=$(pack_needed_closure "$t" | grep -c '^1bit: libllama-server-impl\.so$')
[ "$out" = 1 ] && ok "a library elsewhere in the tree does not count" || no "a library outside the RUNPATH was accepted"
mv "$t/hrx/llama/bin/libllama-server-impl.so" "$t/libllama-server-impl.so"
rm "$t/libggml-base.so.1.2.0"
out=$(pack_needed_closure "$t" | grep -c ': libggml-base\.so\.1$')
[ "$out" -ge 2 ] && ok "a dangling soname link is a missing library (for the impl library and for the module)" ||
    no "a dangling libggml-base.so.1 was reported $out times, want one per user (at least 2)"
# the soname link resolves, but to a file outside the tree: the package would carry the link and not the library
"$cc" -shared -fPIC -o "$w/libggml-base-outside.so" "$w/base.c" -Wl,-soname,libggml-base.so.1 || exit 2
ln -sf "$w/libggml-base-outside.so" "$t/libggml-base.so.1"
out=$(pack_needed_closure "$t" | grep -c ': libggml-base\.so\.1$')
[ "$out" -ge 2 ] && ok "a soname link whose target is outside the tree is a missing library" ||
    no "a soname link pointing out of the tree was accepted ($out reports)"
# a RUNPATH that leaves the tree finds the library on this machine and on no other
mkdir -p "$w/outside" "$w/tree2"
"$cc" -shared -fPIC -o "$w/outside/libelsewhere.so" "$w/base.c" -Wl,-soname,libelsewhere.so || exit 2
"$cc" -shared -fPIC -o "$w/tree2/libuser.so" "$w/impl.c" -L"$w/outside" -l:libelsewhere.so \
    -Wl,--enable-new-dtags,-rpath,"$w/outside" || exit 2
out=$(pack_needed_closure "$w/tree2")
[ "$out" = "libuser.so: libelsewhere.so" ] && ok "a RUNPATH that leaves the tree resolves nothing" ||
    no "an out-of-tree RUNPATH was accepted: '$out'"
# an ABSOLUTE RUNPATH into the tree itself: it finds the library here, where the tree was staged, and nowhere else
mkdir -p "$w/tree3/lib"
cp "$w/outside/libelsewhere.so" "$w/tree3/lib/"
"$cc" -shared -fPIC -o "$w/tree3/libuser.so" "$w/impl.c" -L"$w/tree3/lib" -l:libelsewhere.so \
    -Wl,--enable-new-dtags,-rpath,"$w/tree3/lib" || exit 2
out=$(pack_needed_closure "$w/tree3")
[ "$out" = "libuser.so: libelsewhere.so" ] && ok "an absolute RUNPATH resolves nothing, even into the tree" ||
    no "an absolute RUNPATH into the stage was accepted: '$out'"
# every entry of the tag is read, not the first: the library is behind the second one
"$cc" -shared -fPIC -o "$w/tree3/libsecond.so" "$w/impl.c" -L"$w/tree3/lib" -l:libelsewhere.so \
    -Wl,--enable-new-dtags,-rpath,'$ORIGIN/nowhere:$ORIGIN/lib' || exit 2
out=$(pack_needed_closure "$w/tree3" | grep -c '^libsecond\.so:')
[ "$out" = 0 ] && ok "a library behind the second RUNPATH entry is found" || no "only the first RUNPATH entry was read"

# ── 2. mk-plugin-package.sh on a whole bundle ────────────────────────────────────────────────────────────────────────
b=$w/bundle; mkbundle "$b" || exit 2
log=$w/stage.log
if PKG_STAGE_ONLY="$w/stage" env -u LIBHSA -u LD_LIBRARY_PATH bash "$mk" "$b" "$w/out" 0.0.0 > "$log" 2>&1; then
    ok "mk-plugin-package.sh stages the bundle and its NEEDED closure check passes"
else
    no "mk-plugin-package.sh failed on a complete bundle"; sed 's/^/       /' "$log"
fi
p=$w/stage/root/opt/1bit/engine
missing=$(cd "$b" && find . -mindepth 1 | LC_ALL=C sort | while IFS= read -r f; do
    [ -e "$p/$f" ] || [ -L "$p/$f" ] || echo "$f"; done)
[ -d "$p" ] && [ -z "$missing" ] && ok "every path of the bundle is in the payload ($(cd "$b" && find . -mindepth 1 | wc -l) paths)" ||
    { no "the payload leaves out what package-linux.sh staged:"; printf '%s\n' "$missing" | sed 's/^/       /'; }
for f in libllama-server-impl.so libggml-base.so.1 libggml-cpu-x64.so hrx-keepalive a-file-no-list-names; do
    [ -e "$p/$f" ] && ok "the payload carries $f" || no "the payload has no $f"
done
[ -d "$p" ] && out=$(pack_needed_closure "$w/stage/root") && [ -z "$out" ] && ok "the staged payload is closed" ||
    no "the staged payload is not closed: ${out:-no payload}"
# and the loader agrees: the packaged 1bit starts with only its own RUNPATH to go by
if (cd / && env -u LD_LIBRARY_PATH -u LD_PRELOAD "$p/1bit") > "$w/run.log" 2>&1; then ok "the packaged 1bit starts"
else no "the packaged 1bit does not start: $(head -1 "$w/run.log")"; fi
[ ! -e "$w/out" ] || [ -z "$(ls -A "$w/out")" ] && ok "PKG_STAGE_ONLY built no package" || no "PKG_STAGE_ONLY left packages in the out dir"

# ── 3. a bundle that is not closed is refused ────────────────────────────────────────────────────────────────────────
rm "$b/libllama-server-impl.so"
if PKG_STAGE_ONLY="$w/stage2" env -u LIBHSA -u LD_LIBRARY_PATH bash "$mk" "$b" "$w/out2" 0.0.0 > "$log" 2>&1; then
    no "mk-plugin-package.sh packed a 1bit whose library is not in the payload"
elif grep -q 'opt/1bit/engine/1bit: libllama-server-impl\.so' "$log"; then
    ok "mk-plugin-package.sh refuses a payload whose 1bit cannot load, and names the library"
else
    no "mk-plugin-package.sh failed without naming the library:"; sed 's/^/       /' "$log"
fi

# a module 1bit opens by name: nothing NEEDs it, so only the packer's own check can miss it
for gone in libggml-cpu-x64.so libggml-hrx.so hrx-keepalive; do
    b2=$w/bundle-$gone; mkbundle "$b2" || exit 2
    rm "${b2:?}/${gone:?}"
    if PKG_STAGE_ONLY="$w/stage-$gone" env -u LIBHSA -u LD_LIBRARY_PATH bash "$mk" "$b2" "$w/out2" 0.0.0 > "$log" 2>&1; then
        no "mk-plugin-package.sh packed a dynamic-backend 1bit without $gone"
    elif grep -q "these are not there:.*${gone%%-x64.so}" "$log"; then ok "mk-plugin-package.sh refuses a payload without $gone"
    else no "mk-plugin-package.sh failed without naming $gone:"; sed 's/^/       /' "$log"; fi
done

# ── 4. what is allowed is what is declared ───────────────────────────────────────────────────────────────────────────
deb=$(sed -n "s/^export PKG_DEB_DEPENDS='\(.*\)'$/\1/p" "$mk")
arch=$(sed -n "s/^depends=(\(.*\))$/\1/p" "$here/../packaging/arch/PKGBUILD")
[ -n "$deb" ] && [ -n "$arch" ] || no "could not read PKG_DEB_DEPENDS ('$deb') or the PKGBUILD's depends ('$arch')"
deb_names=$(printf '%s\n' "$deb" | tr ',|' '\n\n' | sed 's/^ *//; s/ .*//')
arch_names=$(printf '%s\n' "$arch" | tr ' ' '\n' | tr -d "'" | sed 's/>=.*//')
undeclared=""
for so in $PACK_SYSTEM_LIBS; do
    row=$(printf '%s\n' "$PACK_SYSTEM_DEPS" | awk -v s="$so" '$1 == s')
    [ -n "$row" ] || { undeclared="$undeclared\n$so: allowed, with no row in PACK_SYSTEM_DEPS"; continue; }
    d=$(echo "$row" | awk '{print $2}'); a=$(echo "$row" | awk '{print $3}')
    printf '%s\n' "$deb_names" | grep -qxF "$d" || undeclared="$undeclared\n$so: $d is not in the .deb's Depends"
    printf '%s\n' "$arch_names" | grep -qxF "$a" || undeclared="$undeclared\n$so: $a is not in the PKGBUILD's depends"
done
[ -z "$undeclared" ] && ok "every allowed soname has its package in the .deb and the PKGBUILD ($(echo $PACK_SYSTEM_LIBS | wc -w) sonames)" ||
    { no "PACK_SYSTEM_LIBS allows what the packages do not declare:"; printf '%b\n' "$undeclared" | sed '/^$/d; s/^/       /'; }

if [ "$fails" = 0 ]; then echo "pack_needed_closure_test: PASS"; else echo "pack_needed_closure_test: $fails FAILED"; exit 1; fi
