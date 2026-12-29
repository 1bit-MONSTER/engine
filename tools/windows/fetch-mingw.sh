#!/bin/bash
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
# engine#3883 Windows: fetch, verify and unpack the pinned MinGW-w64 GCC 16 toolchain (tools/windows/mingw-fc44.lock)
# into DIR, without root: an rpm is a header followed by a zstd-compressed cpio archive, unpacked here with zstd + cpio.
# Then build with the toolchain file beside this script:
#
#   tools/windows/fetch-mingw.sh DIR
#   ONEBIT_MINGW_ROOT=DIR/root [ONEBIT_WINE=wine] cmake -S . -B build-win -G Ninja \
#       -DCMAKE_TOOLCHAIN_FILE=tools/windows/mingw-gcc16.cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
#       -DONEBIT_SD=OFF -DONEBIT_LLAMA_VULKAN_DL=ON -DVulkan_GLSLC_EXECUTABLE=$(command -v glslc)
set -euo pipefail
dir=${1:?usage: fetch-mingw.sh DIR}
lock="$(cd "$(dirname "$0")" && pwd)/mingw-fc44.lock"
for t in curl sha256sum zstd cpio python3; do command -v "$t" >/dev/null || { echo "fetch-mingw: needs $t" >&2; exit 2; }; done
mkdir -p "$dir/rpms" "$dir/root"
grep -vE '^\s*(#|$)' "$lock" | while read -r sha url; do
    f="$dir/rpms/${url##*/}"
    if [ ! -f "$f" ] || ! echo "$sha  $f" | sha256sum -c --status; then
        curl -fsSL --retry 4 --retry-delay 5 -o "$f.part" "$url"
        mv "$f.part" "$f"
    fi
    echo "$sha  $f" | sha256sum -c --quiet || { echo "fetch-mingw: sha256 mismatch for ${url##*/}" >&2; exit 1; }
    # the payload starts at the first zstd frame magic (28 b5 2f fd) after the rpm lead and headers
    off=$(python3 -I -c 'import sys; d=open(sys.argv[1],"rb").read(); i=d.find(b"\x28\xb5\x2f\xfd"); print(i); sys.exit(i<0)' "$f")
    tail -c +$((off + 1)) "$f" | zstd -dc | (cd "$dir/root" && cpio -idm --quiet --no-absolute-filenames)
done
"$dir/root/usr/bin/x86_64-w64-mingw32-g++" --version | head -1
echo "fetch-mingw: toolchain in $dir/root (ONEBIT_MINGW_ROOT=$dir/root)"
