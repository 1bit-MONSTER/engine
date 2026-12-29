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
# tests/metal_smoke_test.sh -- the CPU-side contract of scripts/metal-smoke.sh (route 5, engine#3883).
# No Apple hardware here: this pins what CAN be checked off a Mac -- the script parses, the arms a
# rented Mac needs are named, a non-Darwin host is refused by arm 1 with exit 1 (not a silent pass),
# --help prints the usage, and metal-compile.yml stays disabled with its reason in the header
# (a red metal_compile that means "never started" is worse than a disabled row).
set -u
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
script="$root/scripts/metal-smoke.sh"
wf="$root/.github/workflows/metal-compile.yml"
fails=0
chk() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3: want '$1', got '$2'"; fails=$((fails + 1)); fi; }

[ -f "$script" ] || { echo "FAIL no $script"; exit 1; }
bash -n "$script" || { echo "FAIL $script does not parse"; exit 1; }

# the arms a rented Mac needs are all named
for a in "arm 1a:" "arm 1b:" "arm 2:" "arm 3a:" "arm 3b:" "arm 4:" "arm 5a:" "arm 5b:"; do
    grep -q "\"$a" "$script" && ok=1 || ok=0
    chk 1 "$ok" "the script has $a"
done

# arm 1b's fix-it names both toolchain paths: Xcode 16.3+ downloads MetalToolchain, older Xcode needs the app
grep -q 'on Xcode 16.3+' "$script" && ok=1 || ok=0
chk 1 "$ok" "arm 1b names the Xcode 16.3+ toolchain download"
grep -q 'full Xcode app' "$script" && ok=1 || ok=0
chk 1 "$ok" "and the older-Xcode path (full app + xcode-select)"

# --help prints the usage and exits 2 (usage() exits 2 everywhere)
out=$(bash "$script" --help 2>&1); rc=$?
chk 2 "$rc" "--help exits 2"
case "$out" in *"usage: scripts/metal-smoke.sh --engine DIR"*) ok=1 ;; *) ok=0 ;; esac
chk 1 "$ok" "--help prints the usage"

# no --engine is a usage error, not a silent nothing
out=$(bash "$script" 2>&1); rc=$?
chk 2 "$rc" "no --engine exits 2"
case "$out" in *"--engine is required"*) ok=1 ;; *) ok=0 ;; esac
chk 1 "$ok" "and says --engine is required"

# a directory that is not the engine checkout is refused before any build step
out=$(bash "$script" --engine "$(dirname "$script")" 2>&1); rc=$?
chk 2 "$rc" "a dir without CMakeLists.txt exits 2"

# off Darwin the smoke fails ARM 1 BY NAME (exit 1): a non-Apple host proves nothing and must not pass
if [ "$(uname -s)" != "Darwin" ]; then
    out=$(bash "$script" --engine "$root" 2>&1); rc=$?
    chk 1 "$rc" "off Darwin it exits 1"
    case "$out" in *"FAIL  arm 1: this is"*) ok=1 ;; *) ok=0 ;; esac
    chk 1 "$ok" "arm 1 fails by name on a non-Darwin host"
    case "$out" in *"refusing to run the remaining arms"*) ok=1 ;; *) ok=0 ;; esac
    chk 1 "$ok" "and refuses the remaining arms instead of running them"
fi

# Replay the full script with a fake host and local commands. A Metal decision
# can still produce a CPU plan while the P5 launch branch is missing.
fixture=$(mktemp -d) || exit 1
trap 'rm -rf "$fixture"' EXIT
mkdir -p "$fixture/bin" "$fixture/build"
touch "$fixture/CMakeLists.txt" "$fixture/model.gguf"
echo fixture >"$fixture/build/libggml-metal.dylib"
cat >"$fixture/bin/stub" <<'STUB'
#!/bin/sh
case "${0##*/}" in
    uname) echo Darwin ;;
    cmake) exit "${CMAKE_RC:-0}" ;;
    file) echo "${MODULE_TYPE:-Mach-O}" ;;
    otool) echo "${LINKED:-libSystem.B.dylib}" ;;
    curl)
        case "$*" in
            */v1/route)  echo "$ROUTE" ;;
            */v1/models) echo "$MODELS" ;;
            *) exit 1 ;;
        esac ;;
    1bit)
        [ -z "${GGML_BACKEND_PATH:-}" ] || exit 3
        case "$*" in
            # arm 5c (review on #4995): a projector is refused on --device metal and keeps auto on the CPU;
            # MMPROJ_DROP=1 is the bug the arm exists for (a metal plan that drops the projector)
            *"--device metal --mmproj"*)
                [ -n "${MMPROJ_DROP:-}" ] && { echo '{"device":"metal"}'; exit 0; }
                echo "1bit serve: --device metal does not take --mmproj yet" >&2; exit 1 ;;
            *--mmproj*--print-backend*)
                if [ -n "${MMPROJ_DROP:-}" ]; then echo '{"device":"metal"}'; exit 0; fi
                echo "1bit serve: device auto stays cpu: --mmproj is not served by the metal arm yet" >&2
                echo '{"device":"cpu"}' ;;
            *--print-backend*)
                echo "1bit serve: route order metal,cpu -> $PICK" >&2
                echo "$PLAN" ;;
            *"--route-order metal,cpu"*) exec sleep 15 ;;
            *) exit 1 ;;
        esac ;;
esac
STUB
chmod +x "$fixture/bin/stub"
for cmd in uname file curl xcrun cmake otool sysctl sw_vers; do
    ln -s stub "$fixture/bin/$cmd"
done
cp "$fixture/bin/stub" "$fixture/build/1bit"
probe_plan() {
    local route='{"available":{"metal":true},"requested":"metal,cpu","kind":"metal"}'
    local models='{"data":[{"device":"metal"}]}'
    out=$(PATH="$fixture/bin:$PATH" GGML_BACKEND_PATH=/stale PICK="$1" PLAN="$2" \
        ROUTE="${6:-$route}" MODELS="${7:-$models}" bash "$script" --engine "$fixture" --model "$fixture/model.gguf" 2>&1)
    chk "$3" "$?" "$4"
    case "$out" in *"$5"*) ok=1 ;; *) ok=0 ;; esac
    chk 1 "$ok" "smoke reports $5"
}
probe_plan metal '{"device":"cpu"}' 2 "selected Metal but planned CPU is incomplete" "REFUSE arm 5b:" "" '{"data":[{"device":"cpu"}]}'
probe_plan metal '{"device":"metal"}' 0 "Metal decision and launch plan agree" "ok    arm 5b:"
probe_plan metal '{"nested":{"device":"metal"}}' 1 "nested fields cannot prove the device" "FAIL  arm 5b:"
probe_plan metal 'not JSON' 1 "an unreadable launch plan fails" "FAIL  arm 5b:"
probe_plan cpu '{"device":"metal"}' 1 "a Metal plan cannot excuse a CPU decision" "FAIL  arm 5b:"

probe_plan metal '{"device":"metal"}' 1 "live CPU contradicts Metal plan" "reported=cpu" "" '{"data":[{"device":"cpu"}]}'
probe_plan metal '{"device":"metal"}' 1 "unknown device cannot pass" "reported=invalid" "" '{"data":[]}'
probe_plan metal '{"device":"metal"}' 1 "unranked endpoint cannot pass" "FAIL  arm 5a:" '{"available":{"metal":true}}'
probe_plan metal '{"device":"metal"}' 1 "a string is not a boolean" "FAIL  arm 5a:" '{"available":{"metal":"true"}}'
probe_plan metal '{"device":"metal"}' 1 "device absent" "FAIL  arm 5a:" '{"available":{"metal":false}}'
probe_plan metal '{"device":"metal"}' 2 "old binary cannot report metal" "REFUSE arm 5a:" '{"available":{}}'
probe_plan metal '{"device":"metal","env":{"example":"PRIVATE_FIXTURE"}}' 0 "plan is parsed" "reported=metal"
case "$out" in *PRIVATE_FIXTURE*) ok=0 ;; *) ok=1 ;; esac
chk 1 "$ok" "the evidence block omits the full plan"
probe_plan metal '{"device":"metal"}' 0 "a projector is refused on metal and keeps auto on the CPU" "ok    arm 5c: --device auto with --mmproj stays on the CPU"
MMPROJ_DROP=1 probe_plan metal '{"device":"metal"}' 1 "a metal plan that drops --mmproj fails" "FAIL  arm 5c:"
CMAKE_RC=1 probe_plan metal '{"device":"metal"}' 1 "stale build cannot pass" "FAIL  arm 2:"
LINKED=Metal.framework probe_plan metal '{"device":"metal"}' 1 "static Metal linkage fails" "FAIL  arm 4:"
MODULE_TYPE=ELF probe_plan metal '{"device":"metal"}' 1 "non-Mach-O module fails" "FAIL  arm 3b:"
out=$(PATH="$fixture/bin:$PATH" bash "$script" --engine "$fixture" 2>&1)
chk 2 "$?" "without a model the smoke stays incomplete"
mv "$fixture/build/libggml-metal.dylib" "$fixture/build/libggml-metal.so"
probe_plan metal '{"device":"metal"}' 0 "Mach-O .so bundle beside 1bit" "ok    arm 3b:"
mkdir "$fixture/build/stale"
mv "$fixture/build/libggml-metal.so" "$fixture/build/stale/"
probe_plan metal '{"device":"metal"}' 1 "unrelated dylib cannot pass" "FAIL  arm 3b:"

# the macOS compile workflow stays disabled with its reason written down (no Apple runner can start here)
grep -q 'if: \${{ false }}' "$wf" && ok=1 || ok=0
chk 1 "$ok" "metal-compile.yml keeps its if: false disable"
chk 1 "$(grep -c 'DISABLED' "$wf")" "and the header says DISABLED with the reason"
chk 1 "$(grep -c 'macos-14' "$wf")" "and it targets the arm64 macOS runner class"

if [ "$fails" != 0 ]; then echo "metal_smoke: $fails failure(s)"; exit 1; fi
echo "metal_smoke: ok"
