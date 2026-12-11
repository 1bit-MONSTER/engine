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
