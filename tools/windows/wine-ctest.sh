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
# engine#3883 Windows: the CTests of a MinGW cross build that run under Wine -- every test whose command is a target
# .exe behind CMAKE_CROSSCOMPILING_EMULATOR (cached as ONEBIT_WINDOWS_EMULATOR), plus the `windows` label. On Windows
# itself there is no emulator and only the `windows` label is selected. The shell and Python tests drive a
# Linux `1bit` and are not part of a Windows run.
#
#   tools/windows/wine-ctest.sh BUILD_DIR [ctest args...]     e.g.  tools/windows/wine-ctest.sh build-win -j8
set -euo pipefail
build=${1:?usage: wine-ctest.sh BUILD_DIR [ctest args...]}
shift
cd "$build"
emulator=$(sed -n 's/^ONEBIT_WINDOWS_EMULATOR:INTERNAL=//p' CMakeCache.txt)
names=$(ctest --show-only=json-v1 | python3 -c '
import json, sys
emu = sys.argv[1]
for t in json.load(sys.stdin)["tests"]:
    cmd = t.get("command") or []
    labels = [p["value"] for p in t.get("properties", []) if p["name"] == "LABELS"]
    # a target .exe the emulator (Wine) runs; a shell or Python test has its own interpreter there
    emulated = bool(emu) and len(cmd) >= 2 and cmd[0] == emu
    if emulated or any("windows" in l for l in labels):
        print(t["name"])
' "$emulator")
[ -n "$names" ] || { echo "wine-ctest: no Windows tests registered" >&2; exit 2; }
echo "wine-ctest: $(echo "$names" | wc -l) tests"
# Build the executables those tests run (a disabled test's executable is not needed: it may not compile on Windows).
# WINE_CTEST_BUILD=0 skips this for a tree already built.
if [ "${WINE_CTEST_BUILD:-1}" = 1 ]; then
    targets=$( { ctest --show-only=json-v1 | python3 -c '
import json, os, sys
want = set(sys.argv[1].split())
for t in json.load(sys.stdin)["tests"]:
    if t["name"] not in want: continue
    if any(p["name"] == "DISABLED" and p["value"] for p in t.get("properties", [])): continue
    for a in (t.get("command") or [])[:2]:
        if a.lower().endswith(".exe"):
            print(os.path.basename(a)[:-4])
' "$names" | sed 's/^1bit$/onebit/'; echo onebit; } | sort -u)
    cmake --build . --target $targets
fi
# Tests outside bin/ (where 1bit.exe and the ggml / llama DLLs are) find those DLLs through WINEPATH. No GPU: an empty
# VK_ICD_FILENAMES keeps Vulkan off whatever ICD the host has.
export WINEPATH="$PWD/bin${WINEPATH:+;$WINEPATH}"
export WINEDEBUG=${WINEDEBUG:--all} VK_ICD_FILENAMES=${VK_ICD_FILENAMES-}
exec ctest -R "^($(echo "$names" | paste -sd'|'))\$" --output-on-failure "$@"
