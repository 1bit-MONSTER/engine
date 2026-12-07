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
# `1bit serve` refuses a libosmos pack (engine#3855): a pack is a folder its installer writes, and its `model` is a
# stock GGUF that this engine loads. The pack is that GGUF plus side files -- picks, a drafter, lsa, an overlay, an
# external Engram table, an npu kernel set -- that libosmos' own runtime reads and this one does not, so serving the
# folder would quietly be the base model. The refusal is by STRUCTURE (a folder holding `osmos.json`), because a
# pack has no magic and its GGUF member is an ordinary GGUF: there is no byte in the folder that says "pack".
#
# The way out is in the message -- serve the GGUF that `osmos.json` names, pass the Engram table with --ple -- and
# the controls are what keep the row from passing on a serve that refuses every directory, or on one that treats
# any folder holding a JSON file as a pack. No device, no model, no port: every case ends in the route decision.
#
#   osmos_pack_refusal_test.sh <1bit binary>
set -uo pipefail

bin=${1:?usage: osmos_pack_refusal_test.sh <1bit binary>}
[ -x "$bin" ] || { echo "osmos_pack_refusal_test: $bin is not executable"; exit 1; }

fail=0
t=$(mktemp -d "${TMPDIR:-/tmp}/osmos-pack.XXXXXX") || { echo "osmos_pack_refusal_test: no temp dir"; exit 1; }
trap 'rm -rf "$t"' EXIT

# a pack folder: the manifest names a GGUF that is not there, which is enough -- the structure decides
mkdir -p "$t/pack"
printf '{"pack": "ud-iq1_m", "model": "/nowhere/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"}\n' \
    > "$t/pack/osmos.json"
printf 'not picks' > "$t/pack/osmos-picks.bin"

# the manifest on its own, outside any folder (the name decides, no read)
printf '{"pack": "minimal"}\n' > "$t/osmos.json"

# controls: a folder and a JSON file that are not packs
mkdir -p "$t/plain"; printf '{"architectures": ["qwen3"]}\n' > "$t/plain/config.json"
printf '{"pack": "not in a pack folder"}\n' > "$t/other.json"
printf 'GGUF\x03\x00\x00\x00' > "$t/model.gguf"

# refused NAME FILE [ARGS...]: serve must exit non-zero, print nothing on stdout, and name the reason.
refused() {
    local name=$1 file=$2; shift 2
    local out rc so="$t/out.$RANDOM"
    out=$(timeout 30 "$bin" serve -m "$file" "$@" 2>"$so")
    rc=$?
    if [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ] && [ -z "$out" ] && grep -qF -- "is a libosmos pack" "$so"; then
        echo "ok   $name"
        cp "$so" "$t/last.refusal"
    else
        echo "FAIL $name (rc=$rc) stdout=[$out] stderr=[$(head -c 400 "$so")]"
        fail=$(( fail + 1 ))
    fi
}

# not_refused NAME FILE: the command may fail (there is no such model), but not as an osmos pack.
not_refused() {
    local name=$1 file=$2 out rc
    out=$(timeout 30 "$bin" serve -m "$file" 2>&1)
    rc=$?
    if [ "$rc" -eq 124 ]; then
        echo "FAIL $name: timed out"; fail=$(( fail + 1 )); return
    fi
    if printf '%s' "$out" | grep -qF -- "is a libosmos pack"; then
        echo "FAIL $name: a folder that is not a pack was refused as one: $(printf '%s' "$out" | head -c 200)"
        fail=$(( fail + 1 ))
    else
        echo "ok   $name"
    fi
}

refused "a folder with osmos.json is refused by structure"          "$t/pack"
refused "the manifest on its own is refused by name"                "$t/osmos.json"
refused "a pack folder that does not exist is refused by name"      "$t/absent/osmos.json"
refused "--print-backend does not mask the refusal"                 "$t/pack" --print-backend

# the way out has to be in the message: the GGUF the manifest names, the Engram table's flag, and the docs.
for want in 'the stock GGUF' '--ple' 'docs/serve.md'; do
    if grep -qF -- "$want" "$t/last.refusal"; then
        echo "ok   the refusal names $want"
    else
        echo "FAIL the refusal does not name $want: $(head -c 300 "$t/last.refusal")"
        fail=$(( fail + 1 ))
    fi
done

# controls: a folder and a JSON file that are not packs are not refused by this rule (there is no such model, so
# serve fails -- just not as a pack). Without these a serve that refused every directory would pass every case.
not_refused "a folder without osmos.json is not refused as a pack"   "$t/plain"
not_refused "a JSON file that is not osmos.json is not"              "$t/other.json"
not_refused "a GGUF is not refused as a pack"                        "$t/model.gguf"

echo "osmos_pack_refusal_test: $([ $fail -eq 0 ] && echo ok || echo FAIL)"
[ $fail -eq 0 ]
