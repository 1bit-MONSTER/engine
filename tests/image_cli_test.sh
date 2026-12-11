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
# engine#3864: `1bit image` before it loads anything. The binary is the built one; the model is a
# vendor-shaped directory, so this runs without weights and covers the two builds: ONEBIT_SD=OFF must
# name the missing lane, ONEBIT_SD=ON must reach the pack refusal and name the upstream repository.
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
    echo "skip    no built 1bit binary; checking the command is wired"
    check "image is dispatched" "$(grep -c 'cmd == "image"' "$here/../app/main.cpp")" 1
    check "the adapter is in the onebit target" "$(grep -c 'app/image_gen.cpp' "$here/../CMakeLists.txt")" 1
    [ "$fails" = 0 ] && { echo "all checks passed"; exit 0; }
    echo "$fails failed"; exit 1
fi

out=$("$bin" image --help 2>&1); rc=$?
check "image --help exits 0" "$rc" 0
check "it documents the model argument" "$(grep -c 'upstream diffusers directory' <<<"$out")" 1
check "it says the run is in-process" "$(grep -c 'Loads and runs in this process' <<<"$out")" 1
check "it points at image-info" "$(grep -c '1bit image-info <dir>' <<<"$out")" 1

pack="$work/sd-turbo-amdnpu"
mkdir -p "$pack/text_encoder" "$pack/unet/dd" "$pack/vae_decoder/dd"
printf '%s' '{"hidden_size":1024,"num_hidden_layers":23}' > "$pack/text_encoder/config.json"
printf '%s' '{"_class_name":"UNet2DConditionModel","cross_attention_dim":1024,"sample_size":64}' > "$pack/unet/config.json"
printf '%s' '{"_class_name":"AutoencoderKL","latent_channels":4}' > "$pack/vae_decoder/config.json"
truncate -s 4096 "$pack/unet/dd/dd_metastate_SD15_Unet.fconst"
out=$("$bin" image "$pack" -p "a lovely cat" -o "$work/out.png" 2>&1); rc=$?
check "a dd-only pack is refused" "$rc" 1
if grep -q 'no image lane' <<<"$out"; then
    check "the OFF build names the missing lane" "$(grep -c 'ONEBIT_SD=OFF' <<<"$out")" 1
    check "nothing was written" "$(test -e "$work/out.png" && echo yes || echo no)" no
else
    check "the ON build names the upstream repository" "$(grep -c 'stabilityai/sd-turbo' <<<"$out")" 1
    check "it names the missing components" "$(grep -c 'readable weights needed for' <<<"$out")" 1
    check "nothing was written" "$(test -e "$work/out.png" && echo yes || echo no)" no
fi

# Numeric arguments are refused before any load, not silently coerced.
for bad in '--cfg abc' '--cfg nan' '--cfg -3' '--size 999999x999999' '--size 7x7'; do
    out=$("$bin" image "$work/no-such-model" -p x $bad 2>&1); rc=$?
    check "$bad is a usage error" "$rc" 2
done
out=$("$bin" image "$work/no-such-model" -p x --cfg 0 2>&1); rc=$?
check "--cfg 0 is refused (not a silent unguided image)" "$rc" 2
check "the cfg error names the range" "$(grep -c 'finite number in (0, 100]' <<<"$out")" 1
out=$("$bin" image "$work/no-such-model" -p x --size 999999x999999 2>&1); rc=$?
check "the size error names the bound" "$(grep -c '64..4096' <<<"$out")" 1

# A pack whose text encoder is ONNX-only cannot contribute: --pack refuses it before any load.
onnxpack="$work/onnx-te-pack"
mkdir -p "$onnxpack/text_encoder" "$onnxpack/unet/dd" "$onnxpack/vae_decoder/dd"
printf '%s' '{"hidden_size":768,"num_hidden_layers":12}' > "$onnxpack/text_encoder/config.json"
: > "$onnxpack/text_encoder/text_encoder.onnx"
printf '%s' '{"cross_attention_dim":768,"sample_size":64}' > "$onnxpack/unet/config.json"
truncate -s 4096 "$onnxpack/unet/dd/x.fconst"
out=$("$bin" image "$work/no-such-upstream" --pack "$onnxpack" -p x -o "$work/out.png" 2>&1); rc=$?
check "an ONNX-only pack text encoder is refused" "$rc" 1
check "the refusal names the missing safetensors" "$(grep -c 'no readable text encoder' <<<"$out")" 1
check "nothing was written" "$(test -e "$work/out.png" && echo yes || echo no)" no

# A non-image directory is refused before the library sees it, too.
mkdir -p "$work/llm"; printf '%s' '{"model_type":"qwen3"}' > "$work/llm/config.json"
out=$("$bin" image "$work/llm" -p x -o "$work/out.png" 2>&1); rc=$?
check "a non-image directory is refused" "$rc" 1
check "the refusal names the reason" "$(grep -c 'not an image model' <<<"$out")" 1

[ "$fails" = 0 ] || echo "        it said: $(head -3 <<<"$out" | tr '\n' ' ')"
[ "$fails" = 0 ] && { echo "all checks passed"; exit 0; }
echo "$fails failed"; exit 1
