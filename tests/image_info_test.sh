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
# engine#3864: `1bit image-info` on a directory shaped like AMD's SD-Turbo NPU pack. The built binary is
# used when there is one; otherwise the source check keeps the row meaningful. No device, no weights:
# the components are config.json plus zero-byte dd/ files, which is exactly what the reader inspects
# (name, location, size), so a 4 GB download is not part of this test.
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

if [ -z "$bin" ]; then
    echo "skip    no built 1bit binary; checking the reader is wired"
    check "the image reader is in the onebit target" "$(grep -c 'app/image_pack.cpp' "$here/../CMakeLists.txt")" 1
    check "image-info is dispatched" "$(grep -c 'cmd == "image-info"' "$here/../app/main.cpp")" 1
    [ "$fails" = 0 ] && { echo "all checks passed"; exit 0; }
    echo "$fails failed"; exit 1
fi

pack="$work/sd-turbo-amdnpu"
mkdir -p "$pack/text_encoder" "$pack/unet/dd" "$pack/vae_decoder/dd" "$pack/tokenizer" "$pack/scheduler"
printf '%s' '{"hidden_size":1024,"num_hidden_layers":23,"model_type":"clip_text_model"}' > "$pack/text_encoder/config.json"
printf '%s' '{"_class_name":"UNet2DConditionModel","cross_attention_dim":1024,"sample_size":64}' > "$pack/unet/config.json"
printf '%s' '{"_class_name":"AutoencoderKL","latent_channels":4,"scaling_factor":0.18215}' > "$pack/vae_decoder/config.json"
truncate -s 1048576 "$pack/unet/dd/dd_metastate_SD15_Unet_NhwcConv_0-conv_inConv.fconst"
truncate -s 4096 "$pack/unet/dd/dd_metastate_SD15_Unet_NhwcConv_0-conv_inConv.ctrlpkt"
truncate -s 65536 "$pack/vae_decoder/dd/dd_metastate_Sd15_Decoder_NhwcConv_0-post_quant_convConv.fconst"

start=$(date +%s%N)
out=$("$bin" image-info "$pack" 2>&1)
rc=$?
ms=$(( ( $(date +%s%N) - start ) / 1000000 ))

check "an image pack is accepted"   "$rc" 0
check "family is read from the UNet" "$(grep -c 'family: SD 2.1 / SD-Turbo' <<<"$out")" 1
check "unet is named dd-only"        "$(grep -c 'unet *dd-only' <<<"$out")" 1
check "vae is named dd-only"         "$(grep -c 'vae_decoder *dd-only' <<<"$out")" 1
check "the vendor bytes are named"   "$(grep -c 'vendor-compiled:' <<<"$out")" 1
check "it says the directory cannot generate" "$(grep -c 'can generate from this directory: no' <<<"$out")" 1
check "it names the upstream SD-Turbo" "$(grep -c 'fetch: stabilityai/sd-turbo' <<<"$out")" 1
check "it names the text encoder as the pack's contribution" "$(grep -c 'text encoder, tokenizer/ and scheduler/' <<<"$out")" 1
check "no device was needed"         "$(grep -c 'driver' <<<"$out")" 0
if [ "$ms" -lt 2000 ]; then printf 'ok      read in %s ms\n' "$ms"; else printf 'FAIL    read in %s ms\n' "$ms"; fails=$((fails+1)); fi

# A directory that is not an image model must be refused, not guessed at.
notimg="$work/llm"; mkdir -p "$notimg"; printf '%s' '{"model_type":"qwen3"}' > "$notimg/config.json"
out=$("$bin" image-info "$notimg" 2>&1); rc=$?
check "a non-image directory is refused" "$rc" 1
check "the refusal names the reason" "$(grep -c 'not an image model' <<<"$out")" 1

[ "$fails" = 0 ] || echo "        it said: $(head -4 <<<"$out" | tr '\n' ' ')"
[ "$fails" = 0 ] && { echo "all checks passed"; exit 0; }
echo "$fails failed"; exit 1
