#!/bin/sh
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

# tests/lib/onebit_bin.sh -- the ONE copy of "which 1bit does this test measure?" (BACKLOG 12-11 bug line).
#
# Six suites carried this as 26 identical lines. #4271 added the refusal, #4266 changed the order to trust a
# ctest-supplied path first and dropped the PATH lookup, and each rewrite had to land six times or leave a suite
# behind. Single-sourcing is what makes the next rewrite one edit -- and the drift is not hypothetical: it has
# already happened twice (#4271 vs #4273, then #4266).
#
#     here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
#     . "$here/lib/onebit_bin.sh"
#     onebit_resolve "${1:-}" "$here"      # -> $bin and $bin_source, or this test has exited
#
# Order, unchanged from the blocks this replaces:
#   1. "$1" -- the binary ctest passes as $<TARGET_FILE:onebit>, from an out-of-source build dir.
#   2. ONEBIT_BIN -- an explicit override.
#   3. <tree>/build/1bit, <tree>/build/bin/1bit -- a hand run in the source tree.
#   PATH is deliberately absent: `command -v 1bit` reached an installed release and had its behaviour reported as
#   this tree's regressions (BACKLOG, pi-recut 12-11).
#
# Provenance, not path (review on #4266): a path test cannot tell a ctest-supplied binary in a build dir from an
# installed release, so the old "is OUTSIDE this checkout" warning fired on exactly the case the change exists for.
# How `bin` was chosen is knowable, and is what the line says.
onebit_resolve() {
    _ob_arg=${1:-}
    _ob_here=${2:?onebit_resolve: pass the caller directory as the second argument}
    bin=""
    bin_source=""
    if [ -n "$_ob_arg" ]; then
        bin=$_ob_arg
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
        for _ob_c in "$_ob_here/../build/1bit" "$_ob_here/../build/bin/1bit"; do
            [ -x "$_ob_c" ] && { bin=$_ob_c; bin_source="from this tree's build"; break; }
        done
    fi
    if [ -z "$bin" ]; then
        echo "no 1bit to measure: pass it as \$1, set ONEBIT_BIN=/path/to/1bit, or build $_ob_here/../build/1bit" >&2
        exit 2
    fi
    echo "binary: $bin ($bin_source)"
}
