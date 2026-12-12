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
# ggml_vulkan_dl_smoke.sh [--build-dir DIR] [--jobs N] [--llama-src DIR] -- the Vulkan route's first step (P3).
#
# The one-binary plan asks for every GPU backend to be a run-time-loadable module beside `1bit`
# (`GGML_BACKEND_DL`), and BACKLOG (st-bpw 12-12, P3) names the Vulkan route's first step exactly: "a DL module that
# builds and loads, with a smoke row". This is that row. It builds the pinned fork's `ggml-vulkan` as a DL module in a
# scratch directory, loads it the way `1bit` will (`GGML_BACKEND_PATH`), and requires the loader to name it and the
# driver to name a device:
#
#   load_backend: loaded Vulkan backend from <dir>/libggml-vulkan.so
#   ggml_vulkan: 0 = Radeon 8060S Graphics (RADV STRIX_HALO) (radv) | uma: 1 | fp16: 1 | ...
#
# What it does NOT do: route anything. Turning `GGML_VULKAN` into the engine's own build option is P2's in-process
# work (ONEBIT_LLAMA_HRX_DL), and this row deliberately does not touch that tree or its defaults -- it proves the
# module exists, loads, and sees a device, which is the prerequisite both routes share.
#
# Exit: 0 the module built, loaded and named a device; 1 it did not; 77 cannot tell here (no Vulkan device, no
# glslc, no header) -- a skip is printed with the reason, never counted as a pass.
set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
llama_src="${LLAMA_SRC:-$root/third_party/llama.cpp}"
build_dir=""
scratch=""
# `nproc` by default, but ggml-vulkan.cpp is one very large translation unit (a cc1plus on it sits at a couple of GB),
# so a box under a RAM window wants fewer. The default is not a cap -- this is an opt-in row, and the caller knows the box.
jobs="${GGML_VULKAN_SMOKE_JOBS:-$(nproc)}"

while [ $# -gt 0 ]; do
    case "$1" in
        --build-dir) build_dir="${2:?--build-dir needs a directory}"; shift 2 ;;
        --llama-src) llama_src="${2:?--llama-src needs a directory}"; shift 2 ;;
        --jobs) jobs="${2:?--jobs needs a number}"; shift 2 ;;
        -h|--help) sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "ggml_vulkan_dl_smoke: unknown argument $1" >&2; exit 2 ;;
    esac
done

skip() { echo "ggml_vulkan_dl_smoke: SKIP  $1"; exit 77; }

# A skip says why. Each of these is a property of the box, not of the tree.
[ -f "$llama_src/CMakeLists.txt" ] || skip "no llama.cpp tree at $llama_src (git submodule update --init third_party/llama.cpp)"
[ -f /usr/include/vulkan/vulkan.h ] || skip "no Vulkan headers (install libvulkan-dev)"
command -v glslc > /dev/null 2>&1 || skip "no glslc (ggml-vulkan compiles its shaders at build time; install glslc)"
# radv/lavapipe name devices this way; without vulkaninfo there is nothing to ask, so build and let the loader report.
if command -v vulkaninfo > /dev/null 2>&1; then
    vulkaninfo --summary 2> /dev/null | grep -q "deviceName" \
        || skip "no Vulkan device (vulkaninfo reports none; a loader without a driver cannot run this row)"
fi

if [ -z "$build_dir" ]; then
    # Not /tmp: the module plus llama-bench is a few hundred MB of build products, and a box whose /tmp is a tmpfs
    # pays for that in RAM. `TMPDIR` wins if a caller set one.
    scratch=$(mktemp -d -p "${TMPDIR:-/var/tmp}")
    trap 'rm -rf "$scratch"' EXIT
    build_dir="$scratch/build"
fi

echo "ggml_vulkan_dl_smoke: building ggml-vulkan as a DL module in $build_dir"
if ! cmake -S "$llama_src" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
        -DGGML_VULKAN=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF \
        > "$build_dir.configure.log" 2>&1; then
    tail -5 "$build_dir.configure.log" >&2
    echo "ggml_vulkan_dl_smoke: FAIL  configure" >&2
    exit 1
fi
if ! cmake --build "$build_dir" -j"$jobs" --target llama-bench > "$build_dir.build.log" 2>&1; then
    tail -5 "$build_dir.build.log" >&2
    echo "ggml_vulkan_dl_smoke: FAIL  build llama-bench" >&2
    exit 1
fi

# `readlink -f`: the loader prints the path it opened, and on a box where /tmp (or the scratch root) is a symlink
# -- this one resolves to /initrd/mnt/tmpfs/tmp -- an unresolved $PWD would differ textually from the same file.
module=$(readlink -f "$build_dir/bin/libggml-vulkan.so")
[ -f "$module" ] || { echo "ggml_vulkan_dl_smoke: FAIL  no module at $module" >&2; exit 1; }

out=$(LD_LIBRARY_PATH="$build_dir/bin" GGML_BACKEND_PATH="$build_dir/bin" \
      "$build_dir/bin/llama-bench" --list-devices 2>&1)
rc=$?
printf '%s\n' "$out" | grep -E "loaded Vulkan backend from|ggml_vulkan: [0-9]+ =" | head -4

printf '%s\n' "$out" | grep -q "loaded Vulkan backend from $module" \
    || { echo "ggml_vulkan_dl_smoke: FAIL  the loader did not load $module" >&2; exit 1; }
printf '%s\n' "$out" | grep -qE "ggml_vulkan: [0-9]+ = " \
    || { echo "ggml_vulkan_dl_smoke: FAIL  the Vulkan backend registered but named no device" >&2; exit 1; }
[ "$rc" = 0 ] || { echo "ggml_vulkan_dl_smoke: FAIL  llama-bench --list-devices exited $rc" >&2; exit 1; }

echo "ggml_vulkan_dl_smoke: ok  the DL module built, loaded and named a device"
exit 0
