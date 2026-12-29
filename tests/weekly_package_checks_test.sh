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
# weekly_package_checks_test.sh - five rows of scripts/weekly.sh package_checks (engine#3287; pyxrt + no Python in the runtime path: docs/npu-iron-air.md), run on miniature
# engine tarballs. The v2026.48 cut found that each of them failed every release package, the board-tested c35
# payload included, so a release could only be packaged by hand-waiving 22 FAIL lines:
#   1. the NPU set count demanded "the 0.6B, 1.7B and 4B sets"; now: at least one signed set, and every set is a
#      geometry config/npu-catalogue-sets.json names (the catalogue filter decides which models are offered)
#   2. "every ELF is a host program" rejected the signed-manifest sets' AIE kernels (<set>/<id>/layer1.elf), which the
#      allowlist admits by design; an AIE ELF anywhere else must still fail
#   3. the packed 1bit's strings were matched against private file names as substrings, so a private basename
#      matched inside a longer PUBLIC path that ends with it; a whole private name must still fail
# Each case asserts on the row's own line, not on the overall verdict: the miniature tarball fails other rows (no
# HRX library, no helpers) by construction. No compiler, device or network; git and python3 only.
set -uo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
for t in git python3 tar strings od; do command -v "$t" > /dev/null || { echo "weekly_package_checks_test: skip (no $t)"; exit 77; }; done
w=$(mktemp -d); trap 'rm -rf "$w"' EXIT
pass=0 failn=0
ok() { echo "ok   $*"; pass=$((pass + 1)); }
no() { echo "FAIL $*"; failn=$((failn + 1)); }
has() { grep -qF -- "$2" "$1"; }

# the private pins package_checks reads names from: a checkout per pin, tracking files under the config's path=
for pin in npu-runtime npu-kernels gpu-kernels; do
    p=$(sed -n 's/^path=//p' "$root/config/$pin.config")
    g=$w/W/$pin; mkdir -p "$g/$p"
    case $pin in npu-runtime) printf 'x\n' > "$g/$p/bar.h" ;; npu-kernels) printf 'x\n' > "$g/$p/zq_secret.cpp" ;; *) printf 'x\n' > "$g/$p/k.hip" ;; esac
    git -C "$g" init -q && git -C "$g" add -A && git -C "$g" -c user.name=t -c user.email=t@t commit -q -m t
done
# package_checks unpacks with --use-compress-program=unzstd; the miniature tarballs are plain tar and the shim is cat,
# so the test needs no zstd (the CI image has none)
mkdir -p "$w/bin"; printf '#!/bin/sh\nexec cat\n' > "$w/bin/unzstd"; chmod +x "$w/bin/unzstd"
elf() {  # elf <file> <e_machine>: a 64-byte ELF64 header, enough for the magic and machine checks
    python3 - "$1" "$2" <<'PY'
import struct, sys
h = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9) + struct.pack("<HHI", 2, int(sys.argv[2]), 1) + bytes(64 - 24)
open(sys.argv[1], "wb").write(h)
PY
}
mkset() {  # mkset <top> <geometry>: a signed-manifest (kmanifest2-shaped) set with one AIE kernel
    local d=$1/npu/kernels/$2; mkdir -p "$d/38bf"
    printf 'npumanifest 2\n' > "$d/manifest"; printf 'sig\n' > "$d/manifest.sig"; elf "$d/38bf/layer1.elf" 1
}
run() {  # run <name>: package_checks on $w/<name>.tar, output in $w/<name>.out
    (cd "$w" && tar -cf "$1.tar" "$1")
    PATH=$w/bin:$PATH W=$w/W SRC=$root BUILD=$w/nobuild WEEKLY_NPU_KERNELS=1 bash -c '
        set -uo pipefail
        . "$SRC/scripts/pack-elf.sh"; . "$SRC/scripts/pack-check.sh"
        eval "$(sed -n "/^private_tracked_names() {/,/^}/p; /^package_checks() {/,/^}/p; /^links_ok() {/,/^}/p" "$SRC/scripts/weekly.sh")"
        package_checks "$1"' _ "$w/$1.tar" > "$w/$1.out" 2>&1
}

# A: what v2026.48 ships - two catalogue sets with AIE kernels, a 1bit whose only private-looking string is public
a=$w/A; mkdir -p "$a"; mkset "$a" 1024x3072x16x8; mkset "$a" 2560x9728x32x8
printf 'a public message naming a public file (npu/foo_bar.h:Thing has no hook)\n' > "$a/1bit"
mkdir -p "$a/python"; elf "$a/python/pyxrt.cpython-314-x86_64-linux-gnu.so" 62   # pyxrt for 1bit OS (docs/npu-iron-air.md)
# the Loom tools (scripts/stage-loom-tools.sh): A carries both and they run with an empty environment; B has none
mkdir -p "$a/loom"
for lt in loom-serve loom-fetch; do printf '#!/bin/sh\necho "%s 0.0.0 (miniature)"\n' "$lt" > "$a/loom/$lt"; chmod +x "$a/loom/$lt"; done
run A
! has "$w/A.out" "want the 0.6B" && has "$w/A.out" "ok   NPU kernel sets: 2 (1024x3072x16x8 2560x9728x32x8)" &&
    ok "two catalogue sets are what the row asks for (no '0.6B, 1.7B and 4B' demand)" || { no "set count row on A"; cat "$w/A.out"; }
! grep -q "layer1.elf is an ELF for machine" "$w/A.out" && ok "the signed sets' AIE kernels are not called non-host ELFs" ||
    { no "AIE kernels at <set>/<id>/layer1.elf still FAIL the host-ELF row"; grep "ELF for machine" "$w/A.out"; }
! has "$w/A.out" "names a private source file" && ok "a public path ending in a private basename (npu/foo_bar.h vs bar.h) does not match" ||
    { no "the public npu/foo_bar.h string still matches bar.h"; grep "private source" "$w/A.out"; }

# B: the same rows must still catch the real thing
b=$w/B; mkdir -p "$b/bin"; mkset "$b" 1024x3072x16x8; mkset "$b" 4096x1x1x1
elf "$b/bin/stray.so" 1
printf 'npu/zq_secret.cpp:41: assertion failed\n' > "$b/1bit"
mkdir -p "$b/python"; elf "$b/python/pyxrt.cpython-314-x86_64-linux-gnu.so" 62; elf "$b/python/pyxrt.cpython-312-x86_64-linux-gnu.so" 62
run B
has "$w/B.out" "FAIL NPU kernel set 4096x1x1x1 is not in config/npu-catalogue-sets.json" &&
    ok "a set no catalogue entry can load is refused" || { no "an unknown set geometry passed"; cat "$w/B.out"; }
# engine#3468: the two dx4k6 sets the catalogue cannot map yet are WAIVED BY NAME (owner call for v2026.50); the
# waiver must be exact, must say which issue lifts it, and must not turn the summary line into a lie.
! has "$w/B.out" "waived (engine#3468)" && ok "B's other unmapped set is not waived: the list is exact" ||
    { no "4096x1x1x1 was waived - the waiver list is not exact"; grep waived "$w/B.out"; }
# the contradiction the review caught: `n - waived` counted a FAILing set as named, so the summary read
# "ok ... 2 the catalogue names and 0 waived by name" directly under a FAIL for the very set it counted.
! has "$w/B.out" "ok   NPU kernel sets" && ok "no ok summary line on a package whose set FAILed (the contradiction)" ||
    { no "the summary printed ok beside a FAIL: n - waived counts a failing set as named"; grep -A1 "FAIL NPU kernel set" "$w/B.out"; }
grep -q "bin/stray.so is an ELF for machine 1" "$w/B.out" && ! grep -q "layer1.elf is an ELF for machine" "$w/B.out" &&
    ok "an AIE ELF outside a set still fails the host-ELF row, the set kernels do not" || { no "host-ELF row on B"; grep "ELF" "$w/B.out"; }
has "$w/B.out" "FAIL the packed 1bit names a private source file (1 strings)" &&
    ok "a whole private file name (zq_secret.cpp) in the 1bit still fails" || { no "zq_secret.cpp was not caught"; grep -i "private" "$w/B.out"; }

# C3: a waived set beside a set nobody waived - the run must fail AND stay silent about "ok"
c3=$w/C3; mkdir -p "$c3"; mkset "$c3" 1024x3072x16x8; mkset "$c3" 2048x6144x16x8-dx4k6; mkset "$c3" 4096x1x1x1
printf 'a public message\n' > "$c3/1bit"
mkdir -p "$c3/python"; elf "$c3/python/pyxrt.cpython-314-x86_64-linux-gnu.so" 62
run C3
has "$w/C3.out" "ok   NPU kernel set 2048x6144x16x8-dx4k6 is not in config/npu-catalogue-sets.json: waived (engine#3468)" &&
    has "$w/C3.out" "FAIL NPU kernel set 4096x1x1x1 is not in config/npu-catalogue-sets.json" &&
    ! has "$w/C3.out" "ok   NPU kernel sets" &&
    ok "a waived set does not excuse a stranger: the stranger FAILs and the summary stays silent" ||
    { no "a mixed package either excused the stranger or printed ok over its FAIL"; grep "NPU kernel" "$w/C3.out"; }

# C2: v2026.50's tarball - the two dx4k6 sets the catalogue cannot name yet, waived by name, beside a mapped set
c2=$w/C2; mkdir -p "$c2"; mkset "$c2" 1024x3072x16x8; mkset "$c2" 2048x6144x16x8-dx4k6; mkset "$c2" 2560x9728x32x8-dx4k6
printf 'a public message\n' > "$c2/1bit"
mkdir -p "$c2/python"; elf "$c2/python/pyxrt.cpython-314-x86_64-linux-gnu.so" 62
run C2
! has "$w/C2.out" "FAIL NPU kernel set" && ok "the two dx4k6 sets do not fail the row" ||
    { no "a waived set still failed"; grep "FAIL NPU" "$w/C2.out"; }
has "$w/C2.out" "ok   NPU kernel set 2048x6144x16x8-dx4k6 is not in config/npu-catalogue-sets.json: waived (engine#3468)" &&
    has "$w/C2.out" "ok   NPU kernel set 2560x9728x32x8-dx4k6 is not in config/npu-catalogue-sets.json: waived (engine#3468)" &&
    ok "each waived set is named with the issue that lifts the waiver" ||
    { no "the waiver line does not name the set and #3468"; grep "NPU kernel" "$w/C2.out"; }
has "$w/C2.out" "ok   NPU kernel sets: 3 (1024x3072x16x8 2048x6144x16x8-dx4k6 2560x9728x32x8-dx4k6), 1 the catalogue names and 2 waived by name" &&
    ok "the summary counts what the catalogue can use and what is waived, so it cannot read ok beside a FAIL" ||
    { no "the summary line does not separate named from waived"; grep "NPU kernel sets" "$w/C2.out"; }

has "$w/A.out" "ok   pyxrt: pyxrt.cpython-314-x86_64-linux-gnu.so" && ok "the release package's one pyxrt passes the pyxrt row" ||
    { no "pyxrt row on A"; grep pyxrt "$w/A.out"; }
has "$w/C2.out" "ok   pyxrt: pyxrt.cpython-314-x86_64-linux-gnu.so" && ok "C2's pyxrt row passes like A's (a waiver does not disturb it)" ||
    { no "pyxrt row on C2"; grep pyxrt "$w/C2.out"; }
has "$w/B.out" "FAIL 2 python/pyxrt.cpython-*.so in B.tar (want 1)" && ok "two pyxrt builds in one package fail the pyxrt row" ||
    { no "pyxrt row on B"; grep pyxrt "$w/B.out"; }

has "$w/A.out" "ok   no Python in the runtime path" && ok "a package whose 1bit names no Python passes the no-Python row" ||
    { no "no-Python row on A"; grep -i python "$w/A.out"; }

# D: Python in the runtime path - a 1bit that would dlopen pyxrt, and (with a C compiler) an ELF with libpython NEEDED
d=$w/D; mkdir -p "$d/bin"; printf 'dlopen("pyxrt.cpython-314-x86_64-linux-gnu.so") Py_InitializeEx\n' > "$d/1bit"
if command -v cc > /dev/null && printf 'int f(void){return 0;}\n' > "$w/e.c" &&
   cc -shared -fPIC -o "$w/libpython3.14.so" -Wl,-soname,libpython3.14.so.1.0 "$w/e.c" 2> /dev/null &&
   cc -shared -fPIC -o "$d/bin/embeds.so" "$w/e.c" -L"$w" -Wl,--no-as-needed -lpython3.14 2> /dev/null; then needed=1; else needed=0; fi
run D
has "$w/D.out" "FAIL 1bit names pyxrt, libpython or a CPython entry point (1 strings)" && ! has "$w/D.out" "ok   no Python in the runtime path" &&
    ok "a 1bit naming pyxrt / Py_InitializeEx fails the no-Python row" || { no "no-Python strings row on D"; grep -i python "$w/D.out"; }
if [ "$needed" = 1 ]; then
    has "$w/D.out" "FAIL D/bin/embeds.so has libpython NEEDED" && ok "an ELF with libpython NEEDED fails the no-Python row" ||
        { no "libpython NEEDED row on D"; grep -i python "$w/D.out"; }
else echo "skip  an ELF with libpython NEEDED (no C compiler to build one)"; fi

# C: no set at all, with WEEKLY_NPU_KERNELS=1
c=$w/C; mkdir -p "$c"; printf 'nothing\n' > "$c/1bit"
run C
has "$w/C.out" "FAIL WEEKLY_NPU_KERNELS=1 but C.tar carries no signed NPU kernel set" &&
    ok "a package with no set fails when the NPU kernels are on" || { no "a set-less package passed the set row"; cat "$w/C.out"; }
has "$w/C.out" "FAIL 0 python/pyxrt.cpython-*.so in C.tar (want 1)" && ok "a release package without pyxrt fails the pyxrt row" ||
    { no "pyxrt row on C"; grep pyxrt "$w/C.out"; }

has "$w/A.out" "ok   loom/loom-serve runs from the tarball with an empty environment: loom-serve 0.0.0 (miniature)" &&
    has "$w/A.out" "ok   loom/loom-fetch runs from the tarball with an empty environment: loom-fetch 0.0.0 (miniature)" &&
    ok "a package carrying loom/loom-serve and loom/loom-fetch that run passes the Loom tools rows" || { no "Loom tools rows on A"; grep loom/ "$w/A.out"; }
has "$w/B.out" "FAIL no loom/loom-serve in B.tar" && has "$w/B.out" "FAIL no loom/loom-fetch in B.tar" &&
    ok "a package without the Loom tools fails" || { no "Loom tools rows on B"; grep loom/ "$w/B.out"; }
has "$w/A.out" "ok   no bytecode under loom/" && ok "no bytecode under loom/ passes the bytecode row" || { no "bytecode row on a clean A"; grep -i bytecode "$w/A.out"; }
mkdir -p "$a/loom/python/__pycache__"; printf 'x' > "$a/loom/python/__pycache__/m.cpython-314.pyc"; run A
has "$w/A.out" "FAIL 2 .pyc/__pycache__ under loom/ in A.tar" && ok "a .pyc under loom/ fails" || { no "a shipped .pyc passed"; grep -i pyc "$w/A.out"; }
rm -rf "$a/loom/python"
printf '#!/bin/sh\nexit 1\n' > "$a/loom/loom-fetch"; run A
has "$w/A.out" "FAIL loom/loom-fetch --version from the tarball with an empty environment" &&
    ok "a loom-fetch that does not run fails" || { no "a broken loom-fetch passed"; grep loom/ "$w/A.out"; }

# engine#4980: the ggml-vulkan module row. The release ships libggml-vulkan.so beside 1bit, and package_checks loads it
# from the unpacked tarball (tests/vulkan_module_smoke_test.sh). Here 1bit is a stub whose `llama-probe` prints a roster,
# and VK_ICD_FILENAMES stands in for an installed ICD so the row does not depend on this machine's Vulkan drivers.
vkpkg() {  # vkpkg <name> <roster line or ""> <module: yes|no>
    local d=$w/$1; mkdir -p "$d"
    printf '#!/bin/sh\nprintf "ggml devices (1)\\n%s\\n"\n' "$2" > "$d/1bit"; chmod +x "$d/1bit"
    [ "$3" = yes ] && printf 'module\n' > "$d/libggml-vulkan.so"
    VK_ICD_FILENAMES=/dev/null run "$1"
}
vkpkg VR '  Vulkan0: Radeon 8060S Graphics (RADV STRIX_HALO)' yes
has "$w/VR.out" "ok   ggml-vulkan module loads from the tarball: Vulkan0: Radeon 8060S Graphics (RADV STRIX_HALO)" &&
    has "$w/VR.out" "ok   that Vulkan device is not an Intel Arc, so --device auto does not rank it (HRX/Loom first)" &&
    ok "a Radeon roster through the packed module: loads, and stays unranked" || { no "Vulkan row on a Radeon roster"; grep -i vulkan "$w/VR.out"; }
vkpkg VI '  Vulkan0: Intel(R) Arc(tm) B580 Graphics (BMG G21)' yes
has "$w/VI.out" "note this box's Vulkan device is an Intel Arc, so the Vulkan route is earned here" &&
    ok "an Intel Arc roster through the packed module is reported as earned" || { no "Vulkan row on an Arc roster"; grep -i vulkan "$w/VI.out"; }
vkpkg VN '' no
has "$w/VN.out" "FAIL VN.tar carries no libggml-vulkan.so beside 1bit" &&
    ok "a package without the module fails" || { no "a package without libggml-vulkan.so passed"; grep -i vulkan "$w/VN.out"; }
vkpkg VS '  CPU: generic' yes
has "$w/VS.out" "FAIL the ggml-vulkan module does not load from VS.tar" &&
    ok "a module beside 1bit that registers no Vulkan device fails" || { no "a silent module passed"; grep -i vulkan "$w/VS.out"; }

echo "weekly_package_checks_test: $pass passed, $failn failed"
[ "$failn" = 0 ]
