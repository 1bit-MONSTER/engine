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
#
# tests/pack_vulkan_module_test.sh: scripts/pack-elf.sh's pack_vulkan_module, the packing rule for the ggml-vulkan
# module the release ships beside 1bit (engine#4980, the Intel Arc route #4991 earned). On fixtures, no GPU, no Vulkan
# SDK: a stub stands in for libvulkan.so.1 at link time only, so the module NEEDs it exactly as the real one does.
#   1. a stage with the module (NEEDED libvulkan.so.1) beside 1bit, from a build configured for it: no problem;
#   2. a build configured with ONEBIT_LLAMA_VULKAN_DL=ON whose stage has no module: refused (the route would be missing);
#   3. the same stage from a build NOT configured for it: no problem (the option's default is OFF);
#   4. a module that does not NEED libvulkan.so.1: refused (not the loadable module);
#   5. a stage that carries a Vulkan loader, a Mesa driver or an ICD file: refused, each one (those are the distro's).
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=../scripts/pack-elf.sh
. "$here/../scripts/pack-elf.sh"
cc=${CC:-}
if [ -z "$cc" ]; then
    for cand in cc gcc gcc-16 gcc-15 clang; do command -v "$cand" > /dev/null 2>&1 && { cc=$cand; break; }; done
fi
[ -n "$cc" ] || { echo "pack_vulkan_module_test: no C compiler found (tried \$CC, cc, gcc, gcc-16, gcc-15, clang)"; exit 2; }
command -v readelf > /dev/null || { echo "pack_vulkan_module_test: no readelf"; exit 2; }
w=$(mktemp -d); trap 'rm -rf "$w"' EXIT
fails=0
ok() { echo "  ok   $*"; }
no() { echo "  FAIL $*"; fails=$((fails + 1)); }

echo 'int vk(void){return 1;}' > "$w/vk.c"
echo 'int mod(void){return 2;}' > "$w/mod.c"
mkdir -p "$w/stub"
"$cc" -shared -fPIC -o "$w/stub/libvulkan.so.1" "$w/vk.c" -Wl,-soname,libvulkan.so.1 || { echo "cannot build the stub"; exit 2; }
"$cc" -shared -fPIC -o "$w/vkmod.so" "$w/mod.c" -L"$w/stub" -Wl,--no-as-needed -l:libvulkan.so.1 || exit 2
"$cc" -shared -fPIC -o "$w/plainmod.so" "$w/mod.c" || exit 2

# stage <name> <module: vk|plain|none> <configured: on|off>
stage() {
    local s=$w/$1/stage b=$w/$1/build
    mkdir -p "$s" "$b"
    : > "$s/1bit"
    case "$2" in vk) cp "$w/vkmod.so" "$s/libggml-vulkan.so" ;; plain) cp "$w/plainmod.so" "$s/libggml-vulkan.so" ;; esac
    if [ "$3" = on ]; then echo 'ONEBIT_LLAMA_VULKAN_DL:BOOL=ON' > "$b/CMakeCache.txt"
    else echo 'ONEBIT_LLAMA_VULKAN_DL:BOOL=OFF' > "$b/CMakeCache.txt"; fi
}
run() { out=$(pack_vulkan_module "$w/$1/stage" "$w/$1/build"); rc=$?; }

stage good vk on; run good
[ "$rc" = 0 ] && [ -z "$out" ] && ok "module beside 1bit, NEEDs libvulkan.so.1, configured: accepted" || no "1: rc=$rc out=$out"

stage missing none on; run missing
[ "$rc" != 0 ] && printf '%s' "$out" | grep -q 'is not beside 1bit' && ok "configured but no module: refused" || no "2: rc=$rc out=$out"

stage unconfigured none off; run unconfigured
[ "$rc" = 0 ] && [ -z "$out" ] && ok "not configured, no module: accepted" || no "3: rc=$rc out=$out"

stage notvk plain on; run notvk
[ "$rc" != 0 ] && printf '%s' "$out" | grep -q 'does not NEED libvulkan.so.1' && ok "module without libvulkan.so.1 NEEDED: refused" || no "4: rc=$rc out=$out"

for extra in libvulkan.so.1 libvulkan.so.1.4.341 hrx/llama/bin/libvulkan_intel.so share/vulkan/icd.d/intel_icd.json; do
    n=bundled-$(basename "$extra"); stage "$n" vk on
    mkdir -p "$(dirname "$w/$n/stage/$extra")"; : > "$w/$n/stage/$extra"
    run "$n"
    [ "$rc" != 0 ] && printf '%s' "$out" | grep -qF "$extra is a Vulkan loader or driver" &&
        ok "bundled $extra: refused" || no "5 ($extra): rc=$rc out=$out"
done

[ "$fails" = 0 ] && { echo "pack_vulkan_module_test: PASS"; exit 0; }
echo "pack_vulkan_module_test: $fails FAIL"; exit 1
