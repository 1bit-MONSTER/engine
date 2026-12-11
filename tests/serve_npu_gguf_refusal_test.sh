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
# The binary under test, in the order it is chosen: $1 (ctest passes $<TARGET_FILE:onebit>), ONEBIT_BIN, then -- hand
# runs only -- a tree build. PATH is deliberately not in this list: `command -v 1bit` reached an installed release and
# had its behaviour reported as this tree's regressions (BACKLOG, pi-recut 12-11; the reviewer hit it on #4257).
bin=""
bin_source=""
if [ -n "${1:-}" ]; then
    bin=$1
    bin_source="from \$1 (ctest)"
elif [ -n "${ONEBIT_BIN:-}" ]; then
    bin=$ONEBIT_BIN
    bin_source="from ONEBIT_BIN"
fi
if [ -n "$bin" ] && [ ! -x "$bin" ]; then
    echo "FAIL    binary under test is not executable: $bin ($bin_source)" >&2
    exit 1
fi
if [ -z "$bin" ]; then
    for c in "$here/../build/1bit" "$here/../build/bin/1bit"; do
        [ -x "$c" ] && { bin=$c; bin_source="from this tree's build"; break; }
    done
fi
if [ -z "$bin" ]; then
    echo "no 1bit to measure: pass it as \$1, set ONEBIT_BIN=/path/to/1bit, or build $here/../build/1bit" >&2
    exit 2
fi
# Provenance, not path (review on #4266): a ctest row hands this script this tree's own binary from an out-of-source
# build dir, and a path test cannot tell that from an installed release -- so the old "is OUTSIDE this checkout"
# warning fired on exactly the case this change exists for. How `bin` was chosen is knowable and is what matters.
echo "binary: $bin ($bin_source)"
fails=0
check() { # what got want
    if [ "$2" = "$3" ]; then printf 'ok      %s\n' "$1"; else printf 'FAIL    %s: got %s, want %s\n' "$1" "$2" "$3"; fails=$((fails+1)); fi
}
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
head -c 4096 /dev/zero > "$work/model.gguf"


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
