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
# engine#3883 Windows: the 1bit Windows x64 zip -- 1bit.exe with the ggml / llama DLLs it imports and loads (the CPU
# variants, ggml-vulkan.dll when built), the engine's LICENSE and NOTICE, and the licence of every third-party
# component the binaries carry. No vulkan-1.dll: Windows ships the Vulkan loader with the GPU driver.
#
#   tools/windows/package-zip.sh BUILD_DIR MINGW_ROOT OUT_DIR      -> OUT_DIR/1bit-windows-x64.zip (+ .sha256)
set -euo pipefail
build=$(cd "${1:?usage: package-zip.sh BUILD_DIR MINGW_ROOT OUT_DIR}" && pwd)
root=$(cd "${2:?MINGW_ROOT}" && pwd)
mkdir -p "${3:?OUT_DIR}"; out=$(cd "$3" && pwd)
src=$(cd "$(dirname "$0")/../.." && pwd)
stage=$(mktemp -d); trap 'rm -rf "$stage"' EXIT
pkg="$stage/1bit-windows-x64"; mkdir -p "$pkg/licenses"
cp "$build/bin/1bit.exe" "$pkg/"
for d in "$build"/bin/ggml*.dll "$build"/bin/libllama.dll; do cp "$d" "$pkg/"; done
[ -f "$pkg/ggml-cpu-x64.dll" ] || { echo "package-zip: no ggml-cpu-*.dll in $build/bin" >&2; exit 1; }
cp "$src/LICENSE" "$src/NOTICE" "$pkg/"
lic() { [ -f "$2" ] || { echo "package-zip: missing licence $2" >&2; exit 1; }; cp "$2" "$pkg/licenses/$1"; }
s="$root/usr/share/licenses"
# Fedora's rpms do not carry pcre2's LICENCE, SPIRV-Headers' LICENSE or winpthreads' own COPYING (theirs is the
# mingw-w64 runtime's ZPL text): tools/windows/licenses/ has each upstream file at the pinned version.
lic llama.cpp-ggml.MIT.txt               "$src/third_party/llama.cpp/LICENSE"
lic gcc-runtime-library-exception.txt    "$s/mingw64-gcc/COPYING.RUNTIME"
lic gcc-GPL-3.0.txt                      "$s/mingw64-gcc/COPYING3"
lic mingw-w64-runtime.txt                "$s/mingw64-crt/COPYING"
lic mingw-w64-runtime-DISCLAIMER.txt     "$s/mingw64-crt/DISCLAIMER"
lic mingw-w64-winpthreads.txt            "$src/tools/windows/licenses/winpthreads-v13.0.0-COPYING.txt"
lic pcre2.txt                            "$src/tools/windows/licenses/pcre2-10.49-LICENCE.md"
lic vulkan-headers.txt                   "$s/mingw64-vulkan-headers/LICENSE.md"
lic nlohmann-json.MIT.txt                "$build/_deps/json-src/LICENSE.MIT"
lic cpp-httplib.MIT.txt                  "$build/_deps/httplib-src/LICENSE"
lic stb.txt                              "$build/_deps/stb-src/LICENSE"
lic spirv-headers.txt                    "$src/tools/windows/licenses/spirv-headers-1.4.328.0-LICENSE.txt"
cat > "$pkg/README.txt" <<'TXT'
1bit engine for Windows x64 (engine#3883). Keep every file in this folder together: 1bit.exe loads the ggml DLLs
beside it. Vulkan needs a GPU driver (it provides vulkan-1.dll); without one, `--device vulkan` refuses and the CPU
serves.

  1bit.exe --version
  1bit.exe serve -m C:\models\model.gguf --port 8000                 (auto = the CPU on Windows)
  1bit.exe serve -m C:\models\model.gguf --device vulkan --port 8000 (explicit GPU)
  1bit.exe serve -m C:\models\model.gguf --print-backend             (the plan Lemonade's onebit backend runs)
  1bit.exe llama-bench -m C:\models\model.gguf

Licences: LICENSE (Apache-2.0) and NOTICE for the engine; licenses\ for the components linked into these files.
TXT
( cd "$stage" && find 1bit-windows-x64 -exec touch -h -d "@${SOURCE_DATE_EPOCH:-0}" {} + && \
  find 1bit-windows-x64 -type f | LC_ALL=C sort | zip -X -q -@ "$out/1bit-windows-x64.zip" )
( cd "$out" && sha256sum 1bit-windows-x64.zip > 1bit-windows-x64.zip.sha256 && cat 1bit-windows-x64.zip.sha256 )
( cd "$pkg" && sha256sum 1bit.exe ./*.dll ) > "$out/1bit-windows-x64.files.sha256"
