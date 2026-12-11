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
# engine#3864: `1bit serve -m <image dir>` takes the image route instead of the LLM one. The model is a
# fixture of tiny safetensors headers (valid container, no real weights), so this runs without a download
# and in both ONEBIT_SD builds: the routes answer, a load that cannot happen is a JSON 500, and a dd-only
# pack is refused at startup with the upstream named.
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
work=$(mktemp -d); trap '[ -n "${pid:-}" ] && kill "$pid" 2>/dev/null; rm -rf "$work"' EXIT

[ -n "$bin" ] && echo "binary: $bin"

if [ -z "$bin" ]; then
    echo "skip    no built 1bit binary; checking the hook is wired"
    check "serve asks the image lane first" "$(grep -c 'maybe_serve_image' "$here/../app/main.cpp")" 1
    check "the route is in the onebit target" "$(grep -c 'app/image_serve.cpp' "$here/../CMakeLists.txt")" 1
    [ "$fails" = 0 ] && { echo "all checks passed"; exit 0; }
    echo "$fails failed"; exit 1
fi

# A tiny but valid safetensors table (one F32 tensor of four values).
tiny_weights() {
    local h='{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}'
    while [ $(( ${#h} % 8 )) -ne 0 ]; do h="$h "; done
    printf '\x00\x00\x00\x00\x00\x00\x00\x00' > "$1"
    printf '%s' "$h" >> "$1"
    head -c 16 /dev/zero >> "$1"
}

# A readable upstream-shaped tree; the weights are headers only, so a request must fail at load.
up="$work/upstream"
mkdir -p "$up/text_encoder" "$up/unet" "$up/vae"
printf '%s' '{"hidden_size":768,"num_hidden_layers":12}' > "$up/text_encoder/config.json"
printf '%s' '{"cross_attention_dim":768,"sample_size":64}' > "$up/unet/config.json"
printf '%s' '{"latent_channels":4}' > "$up/vae/config.json"
tiny_weights "$up/text_encoder/model.safetensors"
tiny_weights "$up/unet/diffusion_pytorch_model.safetensors"
tiny_weights "$up/vae/diffusion_pytorch_model.safetensors"

"$bin" serve -m "$up" --host 127.0.0.1 --port 0 > "$work/serve.log" 2>&1 &
pid=$!
port=""
for _ in $(seq 1 100); do
    port=$(sed -n 's/.*http:\/\/127\.0\.0\.1:\([0-9][0-9]*\).*/\1/p' "$work/serve.log" | head -1)
    [ -n "$port" ] && break
    sleep 0.05
done
if [ -z "$port" ]; then
    echo "FAIL    server did not report a port: $(head -3 "$work/serve.log" | tr '\n' ' ')"
    fails=$((fails+1))
else
    code=$(curl -s -o "$work/health" -w '%{http_code}' "http://127.0.0.1:$port/health")
    check "GET /health is 200" "$code" 200
    check "health says ok" "$(grep -c 'ok' "$work/health")" 1

    code=$(curl -s -o "$work/models" -w '%{http_code}' "http://127.0.0.1:$port/v1/models")
    check "GET /v1/models is 200" "$code" 200
    check "the model id is the directory" "$(grep -c 'upstream' "$work/models")" 1

    code=$(curl -s -o "$work/missing" -w '%{http_code}' -H 'content-type: application/json' \
        -d '{"model":"upstream"}' "http://127.0.0.1:$port/v1/images/generations")
    check "POST without prompt is 400" "$code" 400
    check "the error names prompt" "$(grep -c 'prompt is required' "$work/missing")" 1

    code=$(curl -s -o "$work/n2" -w '%{http_code}' -H 'content-type: application/json' \
        -d '{"prompt":"x","n":2}' "http://127.0.0.1:$port/v1/images/generations")
    check "POST n=2 is 400" "$code" 400
    check "the error names n" "$(grep -c 'one image per request' "$work/n2")" 1

    code=$(curl -s -o "$work/gen" -w '%{http_code}' -H 'content-type: application/json' \
        -d '{"prompt":"a lovely cat","size":"512x512","steps":1,"seed":42}' \
        "http://127.0.0.1:$port/v1/images/generations")
    check "a generation that cannot load is a JSON error" "$code" 500
    check "the error is JSON" "$(grep -c '"error"' "$work/gen")" 1

    code=$(curl -s -o "$work/fmt" -w '%{http_code}' -H 'content-type: application/json' \
        -d '{"prompt":"x","response_format":"url"}' "http://127.0.0.1:$port/v1/images/generations")
    check "POST response_format=url is 400" "$code" 400
    check "the error names b64_json" "$(grep -c 'b64_json' "$work/fmt")" 1

    code=$(curl -s -o "$work/huge" -w '%{http_code}' -H 'content-type: application/json' \
        -d '{"prompt":"x","size":"999999x999999"}' "http://127.0.0.1:$port/v1/images/generations")
    check "an oversized size is 400" "$code" 400
    check "the size error names the bound" "$(grep -c '64..4096' "$work/huge")" 1

    code=$(curl -s -o "$work/badtype" -w '%{http_code}' -H 'content-type: application/json' \
        -d '{"prompt":"x","steps":"many"}' "http://127.0.0.1:$port/v1/images/generations")
    check "a wrong-typed steps is 400, not 500" "$code" 400
    check "the type error has a body" "$(grep -c '"error"' "$work/badtype")" 1

    code=$(curl -s -o "$work/badsize" -w '%{http_code}' -H 'content-type: application/json' \
        -d '{"prompt":"x","size":1024}' "http://127.0.0.1:$port/v1/images/generations")
    check "a wrong-typed size is 400, not 500" "$code" 400
    check "the size type error has a body" "$(grep -c '"error"' "$work/badsize")" 1

    code=$(curl -s -o "$work/nope" -w '%{http_code}' "http://127.0.0.1:$port/v1/nope")
    check "an unknown route is 404" "$code" 404
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; pid=""
fi

# An LLM directory with --device hrx must fall through to the LLM route, not the image lane's device
# refusal (#4156 review: the parse used to run before the model was known).
llm="$work/llm"; mkdir -p "$llm"; printf '%s' '{"model_type":"qwen3"}' > "$llm/config.json"
out=$("$bin" serve -m "$llm" --device hrx --port 0 2>&1); rc=$?
check "a non-image model with --device hrx is not hijacked" "$(grep -c 'image generation takes --device' <<<"$out")" 0
check "it did not enter the image route" "$(grep -c '1bit image-serve' <<<"$out")" 0
check "it still fails (the directory is not a GGUF)" "$([ "$rc" -ne 0 ] && echo yes || echo no)" yes

out=$("$bin" serve -m "$up" --port nope 2>&1); rc=$?
check "a malformed --port on an image model is a usage error" "$rc" 2
check "the port error names the flag" "$(grep -c -- '--port needs' <<<"$out")" 1

out=$("$bin" serve -m "$up" --port -1 2>&1); rc=$?
check "a negative --port is a usage error" "$rc" 2
check "the negative port error names the flag" "$(grep -c -- '--port needs' <<<"$out")" 1

# A dd-only pack is refused before the server starts, naming the upstream.
pack="$work/sd-turbo-amdnpu"
mkdir -p "$pack/text_encoder" "$pack/unet/dd" "$pack/vae_decoder/dd"
printf '%s' '{"hidden_size":1024,"num_hidden_layers":23}' > "$pack/text_encoder/config.json"
printf '%s' '{"cross_attention_dim":1024,"sample_size":64}' > "$pack/unet/config.json"
printf '%s' '{"latent_channels":4}' > "$pack/vae_decoder/config.json"
truncate -s 4096 "$pack/unet/dd/x.fconst"
truncate -s 4096 "$pack/vae_decoder/dd/x.fconst"
out=$("$bin" serve -m "$pack" --port 0 2>&1); rc=$?
check "a dd-only pack is refused at startup" "$rc" 1
check "the refusal names the upstream" "$(grep -c 'stabilityai/sd-turbo' <<<"$out")" 1
check "no port was announced" "$(grep -c 'http://' <<<"$out")" 0

[ "$fails" = 0 ] && { echo "all checks passed"; exit 0; }
echo "$fails failed"; exit 1
