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
# engine#3864: `1bit serve -m <vendor-compiled image pack>` must refuse by name, at once, and point at the
# upstream diffusers model -- the weights are inside the vendor's own compiled programs (AMD's `-amdnpu`
# layout) or archive (`-medusa`), and until this the only sentence was "not an NPU model directory
# (model.q4nx, config.json, tokenizer.json)", which names nothing a user can act on.
#
# The fixtures are built here, from the shape alone: no weight is downloaded, and the detection reads no file.
# Uses the built binary when there is one (CI and a release checkout); otherwise checks the guard is in the
# source, the same way tests/serve_npu_gguf_refusal_test.sh does.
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

# amd/sd-turbo-amdnpu's published shape, by name: the UNet and VAE keep their weights in dd/ programs.
sd=$work/sd-turbo-amdnpu
mkdir -p "$sd/unet/dd" "$sd/vae_decoder/dd" "$sd/text_encoder"
: > "$sd/unet/dd/dd_metastate_SD15_Unet_NhwcConv_0-conv_inConv.fconst"
: > "$sd/unet/dd/dd_metastate_SD15_Unet_NhwcConv_0-conv_inConv.ctrlpkt"
: > "$sd/vae_decoder/dd/dd_metastate_Sd15_Decoder_NhwcConv_0-post_quant_convConv.fconst"
: > "$sd/unet/replaced.onnx"
: > "$sd/text_encoder/config.json"

# the gated `-medusa` family: a compiled archive beside its meta description.
medusa=$work/sd15-medusa
mkdir -p "$medusa"
: > "$medusa/sd15_medusa.xar"
: > "$medusa/sd15_medusa.meta"

if [ -z "$bin" ]; then
    echo "skip    no built 1bit binary; checking the guard in the source"
    check "the refusal is asked for in serve.cpp" \
          "$(grep -c 'oga::vendor_pack_problem(o.model)' "$here/../app/serve.cpp")" 1
    check "and the detection is host-only, like the rest of oga_pack" \
          "$(grep -c 'vendor_pack_problem' "$here/../app/oga_pack.h")" 1
    [ "$fails" = 0 ] && { echo "all checks passed"; exit 0; }
    echo "$fails failed"; exit 1
fi

run() { # dir -> sets out, rc
    out=$("$bin" serve -m "$1" --device npu --port 0 2>&1)
    rc=$?
}

start=$(date +%s%N)
run "$sd"
ms=$(( ( $(date +%s%N) - start ) / 1000000 ))
check "the -amdnpu pack is refused"          "$rc" 1
check "the refusal names the family"         "$(grep -c -- '-amdnpu' <<<"$out")" 1
check "it names the compiled components"     "$(grep -o 'unet/' <<<"$out" | wc -l)$(grep -o 'vae_decoder/' <<<"$out" | wc -l)" "11"
check "it names where the weights are"       "$(grep -c 'dd/ programs' <<<"$out")" 1
check "it names the model to serve instead"  "$(grep -c 'upstream diffusers model' <<<"$out")" 1
check "it names a route"                     "$(grep -c -- '--device hrx' <<<"$out")" 1
check "no generic NPU-directory line"        "$(grep -c 'is not an NPU model directory' <<<"$out")" 0
check "no driver hint"                       "$(grep -c 'modprobe' <<<"$out")" 0
if [ "$ms" -lt 2000 ]; then printf 'ok      refused in %s ms (no device probe)\n' "$ms"
else printf 'FAIL    refused in %s ms\n' "$ms"; fails=$((fails+1)); fi

run "$medusa"
check "the -medusa pack is refused"          "$rc" 1
check "and it names the archive"             "$(grep -c '\*.xar' <<<"$out")" 1

[ "$fails" = 0 ] || echo "        it said: $(head -3 <<<"$out" | tr '\n' ' ')"
[ "$fails" = 0 ] && { echo "all checks passed"; exit 0; }
echo "$fails failed"; exit 1
