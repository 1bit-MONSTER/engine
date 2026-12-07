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
# `1bit serve` refuses a DSpark draft head (engine#3850): antirez/deepseek-v4-gguf ships
# `DeepSeek-V4-Flash-DSpark-support-0731.gguf` beside DeepSeek-V4-Flash trunks, and it declares
# `general.architecture = deepseek4-dspark` (81 tensors, all `mtp.0|1|2.*`; dspark.block_size 5, markov_rank 256,
# stage_count 3, target_layer_ids 40-42 -- read 12-07). It is a drafter for its trunk, not a model: handed to
# `-m` it reaches the trunk's loader and fails there as if it were a model with a bad architecture.
#
# The header is the only thing that says this. The container is an ordinary GGUF (`GGUF` magic, version 3) and the
# name is its publisher's, so the row pins the header rule and controls for both the name and the magic: a junk
# `.gguf`, a GGUF whose architecture is the trunk's (`deepseek4`), and an absent file named like a DSpark head are
# NOT refused as one. The last of those is the point of the control -- refusing by name would look right on the real
# file and be wrong on everything else.
#
# No model, no device, no port: every case ends in the route decision.
#
#   dspark_head_refusal_test.sh <1bit binary>
set -uo pipefail

bin=${1:?usage: dspark_head_refusal_test.sh <1bit binary>}
[ -x "$bin" ] || { echo "dspark_head_refusal_test: $bin is not executable"; exit 1; }
command -v python3 >/dev/null || { echo "dspark_head_refusal_test: python3 is needed to write a GGUF header"; exit 1; }

fail=0
t=$(mktemp -d "${TMPDIR:-/tmp}/dspark-head.XXXXXX") || { echo "dspark_head_refusal_test: no temp dir"; exit 1; }
trap 'rm -rf "$t"' EXIT

# gguf FILE ARCH: a header-only GGUF (v3, no tensors) whose `general.architecture` is ARCH. Nothing else is needed:
# the rule reads the header and stops.
gguf() {
    python3 - "$1" "$2" <<'PY'
import struct, sys
path, arch = sys.argv[1], sys.argv[2]
key, val = b"general.architecture", arch.encode()
kv = struct.pack("<Q", len(key)) + key + struct.pack("<I", 8) + struct.pack("<Q", len(val)) + val
open(path, "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv)
PY
}

gguf "$t/DeepSeek-V4-Flash-DSpark-support-0731.gguf" deepseek4-dspark
gguf "$t/trunk.gguf" deepseek4
printf 'GGUF\x03\x00\x00\x00 and then junk, not a header' > "$t/junk.gguf"

# refused NAME FILE [ARGS...]: serve must exit non-zero, print nothing on stdout, and name the reason.
refused() {
    local name=$1 file=$2; shift 2
    local out rc so="$t/out.$RANDOM"
    out=$(timeout 30 "$bin" serve -m "$file" "$@" 2>"$so")
    rc=$?
    if [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ] && [ -z "$out" ] && grep -qF -- "is a DSpark draft head" "$so"; then
        echo "ok   $name"
        cp "$so" "$t/last.refusal"
    else
        echo "FAIL $name (rc=$rc) stdout=[$out] stderr=[$(head -c 400 "$so")]"
        fail=$(( fail + 1 ))
    fi
}

# not_refused NAME FILE: the command may fail (there is no such model), but not as a DSpark head.
not_refused() {
    local name=$1 file=$2 out rc
    out=$(timeout 30 "$bin" serve -m "$file" 2>&1)
    rc=$?
    if [ "$rc" -eq 124 ]; then
        echo "FAIL $name: timed out"; fail=$(( fail + 1 )); return
    fi
    if printf '%s' "$out" | grep -qF -- "is a DSpark draft head"; then
        echo "FAIL $name: something that is not a DSpark head was refused as one: $(printf '%s' "$out" | head -c 200)"
        fail=$(( fail + 1 ))
    else
        echo "ok   $name"
    fi
}

refused "a deepseek4-dspark GGUF is refused as a draft head"        "$t/DeepSeek-V4-Flash-DSpark-support-0731.gguf"
refused "--print-backend does not mask the refusal"                 "$t/DeepSeek-V4-Flash-DSpark-support-0731.gguf" --print-backend

# the way out has to be in the message: what the file is, which two drafters exist, and where the routes live
for want in "DeepSeek-V4-Flash" "--mtp" "--dflash" "docs/serve.md"; do
    if grep -qF -- "$want" "$t/last.refusal"; then
        echo "ok   the refusal names $want"
    else
        echo "FAIL the refusal does not name $want: $(head -c 300 "$t/last.refusal")"
        fail=$(( fail + 1 ))
    fi
done

# controls: the trunk's own arch, a junk .gguf, and an absent file with a DSpark name are not refused by this rule
not_refused "a GGUF whose architecture is the trunk's is not"       "$t/trunk.gguf"
not_refused "a junk .gguf is not refused as a DSpark head"          "$t/junk.gguf"
not_refused "an absent file named like a DSpark head is not"        "$t/absent-DSpark-support.gguf"

echo "dspark_head_refusal_test: $([ $fail -eq 0 ] && echo ok || echo FAIL)"
[ $fail -eq 0 ]
