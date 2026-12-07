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
# `1bit serve` refuses a halogen model file by name (engine#3856): a `.hgn` (GPU) or `.hnpw` (NPU) file comes from a
# closed runtime with no public format description, so serve names it, says why, and points at the same model as GGUF
# or Q4NX. The refusal has to be the *name*, not the content and not a failed open: a file whose bytes are junk and a
# path that does not exist at all are both refused with the same message, and a file that is not halogen is not.
#
# No model, no device, no port: every case ends in the route decision, before a reader opens the file or a device is
# touched.
#
#   halogen_refusal_test.sh <1bit binary>
set -uo pipefail

bin=${1:?usage: halogen_refusal_test.sh <1bit binary>}
[ -x "$bin" ] || { echo "halogen_refusal_test: $bin is not executable"; exit 1; }

fail=0
t=$(mktemp -d "${TMPDIR:-/tmp}/halogen-refusal.XXXXXX") || { echo "halogen_refusal_test: no temp dir"; exit 1; }
trap 'rm -rf "$t"' EXIT

# junk bytes, deliberately not a real halogen container: the refusal must not depend on reading them
printf 'not a halogen container' > "$t/model.hgn"
printf 'not a halogen container' > "$t/model.hnpw"
printf 'not a halogen container' > "$t/model.bin"

# refused NAME FILE PATTERN: serve must exit non-zero within the limit, print nothing on stdout, and name the reason.
refused() {
    local name=$1 file=$2 pattern=$3 out rc so
    so="$t/out.$name"; out=$(timeout 30 "$bin" serve -m "$file" 2>"$so")
    rc=$?
    if [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ] && [ -z "$out" ] && grep -qF -- "$pattern" "$so"; then
        echo "ok   $name"
    else
        echo "FAIL $name (rc=$rc) stdout=[$out] stderr=[$(head -c 400 "$so")]"
        fail=$(( fail + 1 ))
    fi
}

# not_refused_as_halogen NAME FILE: the command may fail (there is no such model), but not with the halogen message.
not_refused_as_halogen() {
    local name=$1 file=$2 out rc
    out=$(timeout 30 "$bin" serve -m "$file" 2>&1)
    rc=$?
    if [ "$rc" -eq 124 ]; then
        echo "FAIL $name: timed out"; fail=$(( fail + 1 )); return
    fi
    if printf '%s' "$out" | grep -qF -- "is a halogen model file"; then
        echo "FAIL $name: a file that is not a halogen model was refused as one: $(printf '%s' "$out" | head -c 200)"
        fail=$(( fail + 1 ))
    else
        echo "ok   $name"
    fi
}

halogen_says="is a halogen model file"
refused "a .hgn file is refused by name"                            "$t/model.hgn"  "$halogen_says"
refused "a .hnpw file is refused too"                               "$t/model.hnpw" "$halogen_says"
refused "a .hgn path that does not exist is refused as well (the name decides, not a read)" \
        "$t/absent.hgn" "$halogen_says"
refused "a .hnpw path that does not exist is refused as well"       "$t/absent.hnpw" "$halogen_says"

# the way out has to be in the message: the same model as GGUF, or as a Q4NX directory on the NPU, and where the
# routes are documented. A message that only says "cannot load" leaves the user with no next step.
for want in "GGUF" "Q4NX" "docs/serve.md"; do
    if grep -qF -- "$want" "$t/out.a .hgn file is refused by name"; then
        echo "ok   the refusal names $want"
    else
        echo "FAIL the refusal does not name $want: $(head -c 300 "$t/out.a .hgn file is refused by name")"
        fail=$(( fail + 1 ))
    fi
done

# control: the same bytes under a name that is not halogen are not refused by this rule (there is no such model, so
# serve fails -- just not as a halogen file). Without this, a serve that refused everything would pass every case above.
not_refused_as_halogen "a non-halogen name is not refused as halogen" "$t/model.bin"
not_refused_as_halogen "a non-halogen name that does not exist is not refused as halogen" "$t/absent.bin"

echo "halogen_refusal_test: $([ $fail -eq 0 ] && echo ok || echo FAIL)"
[ $fail -eq 0 ]
