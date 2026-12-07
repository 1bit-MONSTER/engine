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
# `1bit serve` refuses a Strata pack (engine#3854): a `.strata` file comes from strata-engine's own container,
# whose expert weights are its S_K codecs under a geometry its engine compiles in, and no route here reads that.
# Serve names the file, says why, and points at the same base model as GGUF.
#
# Two ways of naming it, and each has a case that the other cannot cover:
#   * the name, which must decide WITHOUT a read -- a path that does not exist is refused the same way. A `.strata`
#     file, and one part of a split pack (`<pack>.strata.part-aa`; Ling-3.2-Air-SQ-96 ships that way);
#   * the magic, `STRATA\0\1`, which names a pack under any other name -- including the first part of a split
#     pack renamed away from its own (the header is in the first part only).
# The controls are what keep this row from passing on a serve that refuses every file, or on one that treats
# every file it can open as Strata: junk bytes under `.bin`/`.part-aa` and a GGUF-magic file are not refused.
#
# No model, no device, no port: every case ends in the route decision, before a reader opens a model.
#
#   strata_refusal_test.sh <1bit binary>
set -uo pipefail

bin=${1:?usage: strata_refusal_test.sh <1bit binary>}
[ -x "$bin" ] || { echo "strata_refusal_test: $bin is not executable"; exit 1; }

fail=0
t=$(mktemp -d "${TMPDIR:-/tmp}/strata-refusal.XXXXXX") || { echo "strata_refusal_test: no temp dir"; exit 1; }
trap 'rm -rf "$t"' EXIT

# junk bytes, deliberately not a real pack: the extension case must not depend on reading them
printf 'not a strata pack' > "$t/model.strata"
# the first part of a split pack: the header, then junk
{ printf 'STRATA\x00\x01'; printf 'split part body, rest of it junk'; } > "$t/model.part-aa"
# a later part of the same split pack: no header, and the name is the only thing that says what it is
printf 'later split part, no header' > "$t/pack.strata.part-ab"
# the same magic under a name with no Strata in it at all
{ printf 'STRATA\x00\x01'; printf 'renamed pack body'; } > "$t/model.bin"
# a file that is a model format this engine does know, as far as its name and magic go
printf 'GGUF\x03\x00\x00\x00' > "$t/model.gguf"
# controls: no magic, and no .strata extension
printf 'not a strata pack and not named like one' > "$t/plain.bin"
printf 'not a strata pack under a split-part name' > "$t/split.part-aa"
# a directory named like a pack: an NPU model directory is a route, not a Strata pack
mkdir "$t/dir.strata"

# refused NAME FILE [ARGS...]: serve must exit non-zero, print nothing on stdout, and name the reason.
refused() {
    local name=$1 file=$2; shift 2
    local out rc so="$t/out.$RANDOM"
    out=$(timeout 30 "$bin" serve -m "$file" "$@" 2>"$so")
    rc=$?
    if [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ] && [ -z "$out" ] && grep -qF -- "is a Strata pack" "$so"; then
        echo "ok   $name"
        cp "$so" "$t/last.refusal"
    else
        echo "FAIL $name (rc=$rc) stdout=[$out] stderr=[$(head -c 400 "$so")]"
        fail=$(( fail + 1 ))
    fi
}

# not_refused NAME FILE: the command may fail (there is no such model), but not as a Strata pack.
not_refused() {
    local name=$1 file=$2 out rc
    out=$(timeout 30 "$bin" serve -m "$file" 2>&1)
    rc=$?
    if [ "$rc" -eq 124 ]; then
        echo "FAIL $name: timed out"; fail=$(( fail + 1 )); return
    fi
    if printf '%s' "$out" | grep -qF -- "is a Strata pack"; then
        echo "FAIL $name: a file that is not a Strata pack was refused as one: $(printf '%s' "$out" | head -c 200)"
        fail=$(( fail + 1 ))
    else
        echo "ok   $name"
    fi
}

refused "a .strata file is refused by name, without reading it"        "$t/model.strata"
refused "a .strata path that does not exist is refused as well"         "$t/absent.strata"
refused "a split pack's first part is refused by its magic"             "$t/model.part-aa"
refused "a split pack's later part is refused by its name"              "$t/pack.strata.part-ab"
refused "the same magic under a .bin name is refused by its magic"      "$t/model.bin"
refused "--print-backend does not mask the refusal"                     "$t/model.strata" --print-backend

# the way out has to be in the message: GGUF, the PLE table named as a non-model, and where the routes are
# documented. A message that only says "cannot load" leaves the user with no next step.
for want in "GGUF" "-PLE-*.gguf" "docs/serve.md"; do
    if grep -qF -- "$want" "$t/last.refusal"; then
        echo "ok   the refusal names $want"
    else
        echo "FAIL the refusal does not name $want: $(head -c 300 "$t/last.refusal")"
        fail=$(( fail + 1 ))
    fi
done

# controls: a name and a magic that are neither Strata are not refused by this rule (there is no such model, so
# serve fails -- just not as a Strata pack). Without these a serve that refused everything would pass every case.
not_refused "a .bin file without the magic is not refused as Strata"    "$t/plain.bin"
not_refused "a .part-aa without the magic is not refused as Strata"     "$t/split.part-aa"
not_refused "a path that does not exist and is not .strata"             "$t/absent.bin"
not_refused "a GGUF is not refused as Strata"                           "$t/model.gguf"
not_refused "a directory named .strata is not refused as Strata"        "$t/dir.strata"

echo "strata_refusal_test: $([ $fail -eq 0 ] && echo ok || echo FAIL)"
[ $fail -eq 0 ]
