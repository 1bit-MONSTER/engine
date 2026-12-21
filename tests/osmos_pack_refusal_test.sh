#!/usr/bin/env bash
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
# engine#3855: a libosmos pack now loads natively (app/osmos_pack.*, tests/osmos_pack_serve_test.sh). This row keeps
# the named refusals: a pack that is malformed or incomplete must fail with the manifest's own reason, never fall
# back to the old structural "is a libosmos pack" refusal and never be treated as a plain missing GGUF. Controls
# keep the detector from finding packs in ordinary directories/JSON. No model, no device.
#
#   osmos_pack_refusal_test.sh <1bit binary>
set -uo pipefail

bin=${1:?usage: osmos_pack_refusal_test.sh <1bit binary>}
[ -x "$bin" ] || { echo "osmos_pack_refusal_test: $bin is not executable"; exit 1; }

fail=0
t=$(mktemp -d "${TMPDIR:-/tmp}/osmos-pack-refusal.XXXXXX") || { echo "osmos_pack_refusal_test: no temp dir"; exit 1; }
trap 'rm -rf "$t"' EXIT

mkdir -p "$t/nomodel"
printf '{"pack":"x"}\n' > "$t/nomodel/osmos.json"
mkdir -p "$t/missingmodel"
printf '{"pack":"x","model":"nope.gguf"}\n' > "$t/missingmodel/osmos.json"
mkdir -p "$t/plain"; printf '{"architectures": ["qwen3"]}\n' > "$t/plain/config.json"
printf '{"pack": "not in a pack folder"}\n' > "$t/other.json"
printf 'GGUF\x03\x00\x00\x00' > "$t/model.gguf"

# failed NAME PATH WANT [ARGS...]: exit non-zero, nothing on stdout, named error on stderr, no old structural refusal.
failed() {
    local name=$1 file=$2 want=$3; shift 3
    local out rc so="$t/out.$RANDOM"
    out=$(timeout 30 "$bin" serve -m "$file" "$@" 2>"$so")
    rc=$?
    if [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ] && [ -z "$out" ] && grep -qF -- "$want" "$so" \
       && ! grep -qF -- "is a libosmos pack" "$so"; then
        echo "ok   $name"
    else
        echo "FAIL $name (rc=$rc) stdout=[$out] stderr=[$(head -c 400 "$so")]"
        fail=$(( fail + 1 ))
    fi
}

not_pack() {
    local name=$1 file=$2 out rc
    out=$(timeout 30 "$bin" serve -m "$file" 2>&1)
    rc=$?
    if [ "$rc" -eq 124 ]; then
        echo "FAIL $name: timed out"; fail=$(( fail + 1 )); return
    fi
    if printf '%s' "$out" | grep -qE -- 'is a libosmos pack|osmos\.json'; then
        echo "FAIL $name: non-pack was treated as a pack: $(printf '%s' "$out" | head -c 200)"
        fail=$(( fail + 1 ))
    else
        echo "ok   $name"
    fi
}

failed "pack with no model path fails by manifest reason" "$t/nomodel" "osmos.json: no model path"
failed "missing model file fails by path, not structure"  "$t/missingmodel" "model path does not exist:"
failed "manifest on its own fails by manifest reason"    "$t/nomodel/osmos.json" "osmos.json: no model path"
failed "absent pack manifest fails as a missing pack file" "$t/absent/osmos.json" "libosmos pack: missing"
failed "--print-backend does not mask the named error"    "$t/nomodel" "osmos.json: no model path" --print-backend

not_pack "folder without osmos.json is not a pack" "$t/plain"
not_pack "a JSON file that is not osmos.json is not" "$t/other.json"
not_pack "a GGUF is not a pack" "$t/model.gguf"

echo "osmos_pack_refusal_test: $([ $fail -eq 0 ] && echo ok || echo FAIL)"
[ $fail -eq 0 ]
