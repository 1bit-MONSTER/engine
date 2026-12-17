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
# tests/pack_dl_shape_test.sh <repo root> -- the dynamic-backend (ONEBIT_LLAMA_HRX_DL=ON, the default) package shape.
#
# Measured 2026-12-17 on a DL=ON build at main: `1bit` NEEDs the fork's shared core libraries (libllama.so.0,
# libggml.so.0, libggml-base.so.0, in <build>/bin), the ggml backend modules sit beside it at the pack root
# (libggml-cpu-*.so, and libggml-hrx.so since the CMake copy_ggml_modules block moved after include(cmake/hrx.cmake)),
# and pack_localize walked `<stage>` with `-mindepth 2`: the 17 root modules kept the build tree's RUNPATH and
# package-linux.sh failed `pack_build_rpaths`; without libggml-hrx.so beside 1bit the in-process route saw CPU only.
#
# Arms (compiled fixtures, no build, no device):
#   1. pack_localize localizes the stage's top level: a module at the root gets $ORIGIN, its build-tree dependency is
#      copied beside it, and `1bit`'s shared library from <build>/bin lands beside it;
#   2. a file below the top level is still localized (the depth>=2 behaviour it replaced);
#   3. pack_strip + pack_build_rpaths + pack_artifact_hygiene are clean on the localized tree;
#   4. package-linux.sh keeps $ORIGIN on a DL `1bit` and drops the rpath on a non-DL one, and copies every name of the
#      module chain (libggml-*.so*), not only the *.so symlink;
#   5. CMakeLists.txt runs the copy_ggml_modules block AFTER include(cmake/hrx.cmake) (TARGET llama_hrx exists there; #4620).
set -uo pipefail
root=${1:?usage: pack_dl_shape_test.sh <repo root>}
root=$(cd "$root" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=../scripts/pack-elf.sh
. "$here/../scripts/pack-elf.sh"
cc=${CC:-}
if [ -z "$cc" ]; then
    for cand in cc gcc gcc-16 gcc-15 clang; do command -v "$cand" > /dev/null 2>&1 && { cc=$cand; break; }; done
fi
[ -n "$cc" ] || { echo "pack_dl_shape_test: no C compiler found"; exit 2; }
for t in patchelf readelf ldd strip objcopy; do command -v "$t" > /dev/null || { echo "pack_dl_shape_test: no $t"; exit 2; }; done
w=$(mktemp -d); trap 'rm -rf "$w"' EXIT
fails=0
ok() { echo "  ok   $*"; }
no() { echo "  FAIL $*"; fails=$((fails + 1)); }
rpath_of() { readelf -d "$1" 2>/dev/null | sed -n 's/.*(R\(UN\)\{0,1\}PATH).*path: \[\(.*\)\]/\2/p' | head -1; }

build=$w/build stage=$w/stage
mkdir -p "$build/bin" "$build/deps" "$stage/hrx/llama/bin"
echo 'int ll(void){return 1;}' > "$w/ll.c"
echo 'int base(void){return 2;}' > "$w/base.c"
echo 'int hrxdep(void){return 3;}' > "$w/hrx.c"
echo 'int ll(void); int base(void); int main(void){return ll() + base() - 3;}' > "$w/main.c"
echo 'int base(void); int hrxdep(void); int mod(void){return base() + hrxdep() - 5;}' > "$w/mod.c"
"$cc" -shared -fPIC -Wl,-soname,libllama.so.0 -o "$build/bin/libllama.so.0" "$w/ll.c" || exit 2
"$cc" -shared -fPIC -Wl,-soname,libggml-base.so.0 -o "$build/bin/libggml-base.so.0" "$w/base.c" || exit 2
"$cc" -shared -fPIC -Wl,-soname,libhrx.so.0 -o "$build/deps/libhrx.so.0" "$w/hrx.c" || exit 2
# 1bit's RUNPATH names <build>/bin, like the real build's -Wl,-rpath,<build>/bin
"$cc" -o "$build/1bit" "$w/main.c" -L"$build/bin" -l:libllama.so.0 -l:libggml-base.so.0 \
    -Wl,--enable-new-dtags,-rpath,"$build/bin" || exit 2
# the HRX module and a cpu-variant module at the build root, with build-tree RUNPATHs like copy_ggml_modules leaves
"$cc" -shared -fPIC -o "$build/libggml-hrx.so" "$w/mod.c" -L"$build/bin" -l:libggml-base.so.0 -L"$build/deps" -l:libhrx.so.0 \
    -Wl,--enable-new-dtags,-rpath,"$build/bin:$build/deps" || exit 2
"$cc" -shared -fPIC -o "$build/libggml-cpu-zen4.so" "$w/base.c" -Wl,--enable-new-dtags,-rpath,"$build/bin" || exit 2
# a file below the top level, like hrx/llama/bin/llama-server
"$cc" -shared -fPIC -o "$stage/hrx/llama/bin/libhrx.so.0" "$w/hrx.c" -Wl,--enable-new-dtags,-rpath,/opt/elsewhere || exit 2
cp "$build/deps/libhrx.so.0" "$stage/hrx/llama/bin/libhrx.so.0"

cp "$build/1bit" "$stage/1bit"
for m in "$build"/libggml-*.so*; do cp -a "$m" "$stage/"; done

pack_localize "$stage" "$build"

[ "$(rpath_of "$stage/1bit")" = '$ORIGIN' ] && ok "1bit at the top level is localized (\$ORIGIN)" || no "1bit rpath is '$(rpath_of "$stage/1bit")', want \$ORIGIN"
[ "$(rpath_of "$stage/libggml-hrx.so")" = '$ORIGIN' ] && ok "the HRX module at the top level is localized (\$ORIGIN)" || no "libggml-hrx.so rpath is '$(rpath_of "$stage/libggml-hrx.so")'"
[ "$(rpath_of "$stage/libggml-cpu-zen4.so")" = '$ORIGIN' ] && ok "a cpu-variant module at the top level is localized (\$ORIGIN)" || no "libggml-cpu-zen4.so rpath is '$(rpath_of "$stage/libggml-cpu-zen4.so")'"
[ -f "$stage/libllama.so.0" ] && ok "1bit's shared core library (libllama.so.0) is copied beside it" || no "libllama.so.0 not copied beside 1bit"
[ -f "$stage/libggml-base.so.0" ] && ok "libggml-base.so.0 is beside 1bit" || no "libggml-base.so.0 missing at the stage root"
[ -f "$stage/libhrx.so.0" ] && ok "the HRX module's build-tree dependency (libhrx.so.0) is copied beside it" || no "libhrx.so.0 not copied beside libggml-hrx.so"
[ "$(rpath_of "$stage/libhrx.so.0")" = '$ORIGIN' ] && ok "the copied libhrx.so.0 is localized" || no "copied libhrx.so.0 rpath is '$(rpath_of "$stage/libhrx.so.0")'"
[ "$(rpath_of "$stage/hrx/llama/bin/libhrx.so.0")" = '$ORIGIN' ] && ok "a file below the top level is still localized" || no "deep file rpath is '$(rpath_of "$stage/hrx/llama/bin/libhrx.so.0")'"

pack_strip "$stage"
bad=$(pack_build_rpaths "$stage" "$build")
[ -z "$bad" ] && ok "no build-tree RUNPATH left anywhere in the stage" || no "pack_build_rpaths: $(echo "$bad" | head -2)"
hygiene=$(pack_artifact_hygiene "$stage")
[ -z "$hygiene" ] && ok "artifact hygiene is clean on the localized DL tree" || no "pack_artifact_hygiene: $(echo "$hygiene" | head -2)"

# 4. package-linux.sh's shape decisions (text assertions on the script that makes them)
pl=$root/scripts/package-linux.sh
grep -q "GGML_BACKEND_DL:BOOL=ON" "$pl" && ok "package-linux.sh decides the 1bit rpath by GGML_BACKEND_DL in the build cache" || no "package-linux.sh has no GGML_BACKEND_DL check"
grep -q "patchelf --set-rpath '\$ORIGIN' \"\$stage/1bit\"" "$pl" && ok "package-linux.sh keeps \$ORIGIN on a DL 1bit" || no "package-linux.sh has no set-rpath \$ORIGIN for the DL 1bit"
grep -q 'patchelf --remove-rpath "$stage/1bit"' "$pl" && ok "package-linux.sh still drops the rpath of a non-DL 1bit" || no "package-linux.sh lost the non-DL --remove-rpath"
grep -q 'for so in "$build"/libggml-\*\.so\*' "$pl" && ok "package-linux.sh copies every name of the module chain (libggml-*.so*)" || no "package-linux.sh module glob is not libggml-*.so*"

# 5. CMakeLists.txt order: copy_ggml_modules must see TARGET llama_hrx
cm=$root/CMakeLists.txt
inc_line=$(grep -n 'include(cmake/hrx.cmake)' "$cm" | head -1 | cut -d: -f1)
copy_line=$(grep -n 'copy_ggml_modules.cmake' "$cm" | awk -F: -v inc="${inc_line:-0}" '$1 > inc {print $1; exit}')
[ -n "$inc_line" ] && [ -n "$copy_line" ] && [ "$copy_line" -gt "$inc_line" ] &&
    ok "copy_ggml_modules runs after include(cmake/hrx.cmake) (line $copy_line > $inc_line: TARGET llama_hrx exists)" ||
    no "copy_ggml_modules is before include(cmake/hrx.cmake) (include=$inc_line, copy=$copy_line): libggml-hrx.so would not be copied"

[ "$fails" = 0 ] && echo "PASS: pack_dl_shape_test" || echo "FAILED: pack_dl_shape_test ($fails)"
[ "$fails" = 0 ]
