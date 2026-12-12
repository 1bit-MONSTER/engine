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

# engine#4266 merged this row with its assertion body deleted (`8482d5ee`: zero `check`/`contains` calls in
# this file), so it printed "all arms ok" with `fails=0` for any binary it was handed. Every arm below is a
# refusal at parse time, before a model is touched: still no Whisper pair, no device.
#
# 1. The flag is discoverable.
help=$("$bin" serve --help 2>&1)
contains "--help names --audio-model" "$help" "--audio-model DIR"
contains "--help says where the graphs go" "$help" "encoder_model.onnx"

# 2. Every route that runs its own server refuses it by name, and does so before opening anything.
for route in "--device npu" "--pm" "--laya" "--embed $work/embed.gguf" "--rerank $work/embed.gguf"; do
    # shellcheck disable=SC2086
    out=$("$bin" serve -m "$work/pack" $route --audio-model "$work/audio" 2>&1)
    rc=$?
    contains "--audio-model with $route refuses by name" "$out" "runs its own server"
    check "--audio-model with $route exits non-zero" "$([ "$rc" -ne 0 ] && echo no || echo yes)" "no"
done

# 3. The same flag on the route that does serve it is not refused here (it fails later, on the model, which this
#    test does not need to reach): the guard must not fire for --device cpu.
out=$("$bin" serve -m "$work/model.gguf" --device cpu --audio-model "$work/audio" 2>&1)
check "no route refusal for --device cpu" "$(printf '%s' "$out" | grep -c 'runs its own server')" 0

if [ "$fails" -ne 0 ]; then
    printf '\nFAILED: %d\n' "$fails"
    exit 1
fi
echo "serve audio-model route: all arms ok"
