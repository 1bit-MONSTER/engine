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
# Which `1bit` the suites run, and that they say so.
#
# The bug this pins (BACKLOG 12-11): the suites searched `$ONEBIT_BIN`, `<tree>/build/1bit`,
# `<tree>/build/bin/1bit` and `$(command -v 1bit)` in one loop, so a lane that built in a custom directory got the
# *installed* release binary and read its behaviour as four "regressions" in a suite that never touched the tree.
# Three cases, each built in a scratch tree so the answer comes from the filesystem and not from a mock:
#
#   1. no build in the tree, an installed one on PATH  -> nothing is run, and the reason is printed;
#   2. a build in the tree                             -> that build is used, and named as the tree's;
#   3. ONEBIT_ALLOW_INSTALLED=1 with no tree build     -> the installed one is used, and named as installed.
set -u
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fails=0
check() { if [ "$2" = "$3" ]; then printf 'ok      %s\n' "$1"; else printf 'FAIL    %s: got %s, want %s\n' "$1" "$2" "$3"; fails=$((fails+1)); fi; }

mkdir -p "$work/tests/lib" "$work/installed"
cp "$here/lib/onebit_bin.sh" "$work/tests/lib/"
printf '#!/bin/sh\nexit 0\n' > "$work/installed/1bit"
chmod +x "$work/installed/1bit"

resolve() { # env-prefix... -> "bin|origin|output"
    local out
    out=$(PATH="$work/installed:/usr/bin:/bin" "$@" bash -c '
        here='"$work"'/tests
        . "$here/lib/onebit_bin.sh"
        printf "%s|%s\n" "${bin:-}" "${bin_origin:-none}"' | tail -1)
    printf '%s\n' "$out"
}

# 1. no build in the tree: the installed binary must NOT be picked up silently
out=$(resolve env)
check "an installed binary is not used by accident" "${out%%|*}" ""
check "…and the origin says so"                   "${out#*|}"  "none"
note=$(PATH="$work/installed:/usr/bin:/bin" bash -c '
    here='"$work"'/tests; . "$here/lib/onebit_bin.sh"' 2>&1)
case $note in
    *"not testing the installed"*) check "the reason is printed" 1 1 ;;
    *)                             check "the reason is printed" 0 1 ;;
esac

# 2. a build in the tree wins, and is named as the tree's
mkdir -p "$work/build"
printf '#!/bin/sh\nexit 0\n' > "$work/build/1bit"
chmod +x "$work/build/1bit"
out=$(resolve env)
check "the tree's build is used"      "$(basename "${out%%|*}")" "1bit"
check "…from the tree"                "${out#*|}"                 "tree"
out=$(resolve env ONEBIT_BIN=/nonexistent/onebit)
check "ONEBIT_BIN wins over the search" "${out%%|*}"              "/nonexistent/onebit"
check "…and is named as given"          "${out#*|}"               "ONEBIT_BIN"

# 3. the installed one is available when it is asked for, and is named as installed
rm -f "$work/build/1bit"
out=$(resolve env ONEBIT_ALLOW_INSTALLED=1)
check "ONEBIT_ALLOW_INSTALLED=1 uses it"  "${out%%|*}" "$work/installed/1bit"
check "…and says it is installed"         "${out#*|}"  "installed"

if [ "$fails" = 0 ]; then echo "all checks passed"; exit 0; fi
echo "$fails failed"; exit 1
