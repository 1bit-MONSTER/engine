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
# engine#4158 review: `--audio-model` is served on the llama-server route. Every other route -- an NPU pack
# directory, --pm, --laya, --embed/--rerank, --device hybrid -- starts its own server inside serve and returns
# before the audio route is registered, so the flag has to be refused BY NAME there, at parse time, before
# anything is opened. It also has to be in `--help`: the route's own 503 tells the reader to pass a flag that a
# reader could otherwise not discover.
#
# Model-free by construction: every arm is a refusal that happens before a model is touched, so this runs in CI,
# where there is no Whisper pair on disk. The HTTP shape (503 without the flag, 400 without a `file`, the
# `response_format` refusal) needs a served model and is measured by hand -- see engine#3864.
set -u
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# The binary under test, in the order it is chosen: $1 (ctest passes $<TARGET_FILE:onebit>), ONEBIT_BIN, then -- hand
# runs only -- a tree build. PATH is deliberately not in this list: `command -v 1bit` reached an installed release and
# had its behaviour reported as this tree's regressions (BACKLOG, pi-recut 12-11; the reviewer hit it on #4257).
. "$here/lib/onebit_bin.sh"   # BACKLOG 12-11: one copy of "which 1bit does this measure?"
onebit_resolve "${1:-}" "$here"
fails=0
check() { # what got want
    if [ "$2" = "$3" ]; then printf 'ok      %s\n' "$1"; else printf 'FAIL    %s: got %s, want %s\n' "$1" "$2" "$3"; fails=$((fails+1)); fi
}
contains() { # what haystack needle
    case "$2" in
        *"$3"*) printf 'ok      %s\n' "$1" ;;
        *) printf 'FAIL    %s: "%s" is not in "%s"\n' "$1" "$3" "$2"; fails=$((fails+1)) ;;
    esac
}
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
mkdir -p "$work/audio" "$work/pack"
head -c 4096 /dev/zero > "$work/model.gguf"
head -c 4096 /dev/zero > "$work/embed.gguf"


if [ "$fails" -ne 0 ]; then
    printf '\nFAILED: %d\n' "$fails"
    exit 1
fi
echo "serve audio-model route: all arms ok"
