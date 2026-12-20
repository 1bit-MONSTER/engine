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
# Copyright 2026 The 1bit Authors
#
# engine#3848 PR 0: the embedded fork server is built with its vendored cpp-httplib 0.69 while the
# engine uses FetchContent cpp-httplib 0.47. Nothing crosses the boundary (loopback HTTP only), and
# -Bsymbolic binds the fork shared libraries' symbols locally. Fail if either fork library takes an
# httplib:: symbol from outside itself (nm -D --undefined-only).
set -euo pipefail
if ! command -v nm >/dev/null 2>&1; then echo "skip: nm not installed"; exit 77; fi
[ "$#" -ge 1 ] || { echo "usage: $0 libllama-server-impl.so [...]"; exit 2; }
fail=0
for lib in "$@"; do
  [ -f "$lib" ] || { echo "FAIL missing $lib"; fail=1; continue; }
  out=$(nm -D --undefined-only "$lib" | grep -E 'httplib::' || true)
  if [ -n "$out" ]; then
    echo "FAIL $lib takes httplib:: symbols from outside itself:"
    echo "$out"
    fail=1
  else
    echo "ok   $(basename "$lib"): no undefined httplib:: symbol"
  fi
done
exit "$fail"
