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
#
#
# engine#3958: `1bit serve --device npu` on a GGUF entry must refuse by name, at once, with no repack attempt
# and no driver hint. Uses the built binary when there is one (CI and a release checkout); otherwise checks the
# guard is in the source, so the test still fails if somebody deletes it.
set -u
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# $1 is what ctest passes ($<TARGET_FILE:onebit>), then ONEBIT_BIN, then -- hand runs only -- a tree build. PATH
# is deliberately not in this list: `command -v 1bit` reached an installed release and had its behaviour reported as
# this tree's regressions (BACKLOG, pi-recut 12-11; the reviewer hit it that way on #4257). Every explicit input is
# validated, so a typo'd $1 fails here under its own name instead of as "command not found" further down.
bin=${1:-${ONEBIT_BIN:-}}
if [ -n "$bin" ] && [ ! -x "$bin" ]; then
    echo "FAIL    binary under test is not executable: $bin" >&2
    exit 1
fi
if [ -z "$bin" ]; then
    for c in "$here/../build/1bit" "$here/../build/bin/1bit"; do
        [ -x "$c" ] && { bin=$c; break; }
    done
fi
# Which binary is measured, said out loud on every run (BACKLOG 12-11, pi-recut): with ONEBIT_BIN unset and no
# <tree>/build/1bit this loop falls through to the INSTALLED 1bit, so a lane that built in build/review reads the old
# release's behaviour as a regression and debugs the tree instead of the launch line. The path is always printed; a
# binary from outside this checkout also says so, because that is the case that has cost lanes hours.
if [ -z "$bin" ]; then
    echo "no 1bit to measure: set ONEBIT_BIN=/path/to/1bit, or build $here/../build/1bit" >&2
    exit 2
fi
echo "binary: $bin"
case "$bin" in
    "$here/../"*) ;;
    *) why="ONEBIT_BIN unset and no <tree>/build/1bit"
       [ -z "${ONEBIT_BIN:-}" ] || why="ONEBIT_BIN=$ONEBIT_BIN"
       echo "binary: $bin is OUTSIDE this checkout ($why): a failure below may be that binary, not this tree" >&2 ;;
esac
fails=0
check() { # what got want
    if [ "$2" = "$3" ]; then printf 'ok      %s\n' "$1"; else printf 'FAIL    %s: got %s, want %s\n' "$1" "$2" "$3"; fails=$((fails+1)); fi
}
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
head -c 4096 /dev/zero > "$work/model.gguf"

if [ -z "$bin" ]; then
    echo "skip    no built 1bit binary; checking the guard in the source"
    check "the refusal is in serve.cpp" \
          "$(grep -c 'GGUF has no NPU converter' "$here/../app/serve.cpp")" 1
    check "the development path is behind the opt-in" \
          "$(grep -c 'ONEBIT_GGUF_NPU_REPACK' "$here/../app/serve.cpp")" 2
    [ "$fails" = 0 ] && { echo "all checks passed"; exit 0; }
    echo "$fails failed"; exit 1
fi

start=$(date +%s%N)
out=$("$bin" serve -m "$work/model.gguf" --device npu --port 0 2>&1)
rc=$?
ms=$(( ( $(date +%s%N) - start ) / 1000000 ))

check "the load is refused"   "$rc" 1
check "the refusal is by name" "$(grep -c 'GGUF has no NPU converter' <<<"$out")" 1
# count occurrences, not lines: the message names --device hrx and models list on different lines
check "it names the models command" "$(grep -o -- 'models list --device npu' <<<"$out" | wc -l)" 1
check "it names --device hrx" "$(grep -o -- '--device hrx' <<<"$out" | wc -l)" 1
check "no driver hint"         "$(grep -c 'modprobe' <<<"$out")" 0
check "no repack attempt"      "$(grep -c 'repacking' <<<"$out")" 0
[ "$fails" = 0 ] || echo "        it said: $(head -3 <<<"$out" | tr '\n' ' ')"
if [ "$ms" -lt 2000 ]; then printf 'ok      refused in %s ms (no retry loop)\n' "$ms"; else printf 'FAIL    refused in %s ms\n' "$ms"; fails=$((fails+1)); fi
[ "$fails" = 0 ] && { echo "all checks passed"; exit 0; }
echo "$fails failed"; exit 1
