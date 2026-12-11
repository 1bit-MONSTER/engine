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
# Which `1bit` these suites run, stated out loud.
#
# The suites that need a binary used to search
#
#     $ONEBIT_BIN, <tree>/build/1bit, <tree>/build/bin/1bit, $(command -v 1bit)
#
# in one loop, so a lane that built somewhere else (`build/review`, a scratch tree) silently got the
# *installed* binary -- the released v2026.50 on a 1bit OS box -- and reported its behaviour as four
# "regressions" in a suite that never touched the tree (BACKLOG, 12-11: `serve_audio_model_route`,
# `serve_vendor_pack_refusal` and two more).  An installed binary is a legitimate thing to test, but not by
# accident: this resolves the tree's build first and only takes the installed one when `ONEBIT_ALLOW_INSTALLED=1`,
# and it says which one it took and where it came from.
#
# Sets `bin` (empty when there is nothing to run, which the callers already treat as skip) and `bin_origin`
# (`ONEBIT_BIN`, `tree` or `installed`).  Source it after `here` is set.

bin=${ONEBIT_BIN:-}
bin_origin=${bin:+ONEBIT_BIN}
if [ -z "$bin" ]; then
    for c in "$here/../build/1bit" "$here/../build/bin/1bit"; do
        [ -x "$c" ] && { bin=$c; bin_origin=tree; break; }
    done
fi
if [ -z "$bin" ]; then
    installed=$(command -v 1bit 2>/dev/null || true)
    if [ -n "$installed" ] && [ "${ONEBIT_ALLOW_INSTALLED:-0}" = 1 ]; then
        bin=$installed
        bin_origin=installed
    elif [ -n "$installed" ]; then
        printf 'note    not testing the installed %s: no build in this tree, and ONEBIT_ALLOW_INSTALLED is unset\n' \
            "$installed"
        printf 'note    build one (cmake --build build --target 1bit) or set ONEBIT_BIN to the tree you mean\n'
    fi
fi
if [ -n "$bin" ]; then
    case $bin_origin in
        tree)      printf 'bin     %s (this tree'"'"'s build)\n' "$bin" ;;
        installed) printf 'bin     %s (INSTALLED, not this tree: results describe that binary)\n' "$bin" ;;
        *)         printf 'bin     %s\n' "$bin" ;;
    esac
fi
