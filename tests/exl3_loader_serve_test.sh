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
# engine#4166 S4: `1bit serve -m <EXL3 dir>` is behind the default-off --exl3 / ONEBIT_EXL3=1 flag. Without it the
# directory is refused by name and never reaches hf_pack's converter; with it the loader maps the synthetic Qwen2
# fixture and --print-backend emits the plan JSON; non-Loom route flags are refused by name. CPU only, no model.
#
#   exl3_loader_serve_test.sh <1bit binary> <exl3_loader_test binary>
set -uo pipefail
bin=${1:?usage: exl3_loader_serve_test.sh <1bit binary> <exl3_loader_test binary>}
fixture=${2:?usage: exl3_loader_serve_test.sh <1bit binary> <exl3_loader_test binary>}
[ -x "$bin" ] && [ -x "$fixture" ] || { echo "exl3_loader_serve_test: binary is not executable"; exit 1; }

fail=0
t=$(mktemp -d "${TMPDIR:-/tmp}/exl3-loader-serve.XXXXXX") || { echo "exl3_loader_serve_test: no temp dir"; exit 1; }
trap 'rm -rf "$t"' EXIT
"$fixture" --write-fixture "$t/model" >/dev/null || { echo "exl3_loader_serve_test: fixture failed"; exit 1; }

run() {  # name want_rc stderr_needle [args...]
    local name=$1 want=$2 needle=$3; shift 3
    local so="$t/out.$RANDOM" se="$t/err.$RANDOM" rc
    timeout 30 "$bin" "$@" >"$so" 2>"$se"; rc=$?
    if [ "$rc" -eq "$want" ] && grep -qF -- "$needle" "$se"; then
        echo "ok   $name"
    else
        echo "FAIL $name (rc=$rc want=$want) stderr=[$(head -c 300 "$se")] stdout=[$(head -c 200 "$so")]"
        fail=$((fail + 1))
    fi
}

run "EXL3 dir is off by default and refused by name" 1 "EXL3 loading is off by default" \
    serve -m "$t/model" --print-backend
run "EXL3 --exl3 --print-backend prints the mapped plan" 0 "EXL3:" \
    serve -m "$t/model" --exl3 --print-backend
so="$t/plan.json"; timeout 30 "$bin" serve -m "$t/model" --exl3 --print-backend >"$so" 2>"$t/plan.err"; rc=$?
if [ "$rc" -eq 0 ] && grep -q '"schema": "exl3-loader-plan/1"' "$so" && grep -q '"graph": "qwen2"' "$so" \
   && grep -q '"hf_class": "Qwen2ForCausalLM"' "$so" && grep -q '15 linears' "$t/plan.err"; then
    echo "ok   plan JSON and summary carry class/graph/linears"
else
    echo "FAIL plan JSON/summary (rc=$rc) stdout=[$(head -c 200 "$so")] stderr=[$(head -c 300 "$t/plan.err")]"
    fail=$((fail + 1))
fi
ONEBIT_EXL3=1 timeout 30 "$bin" serve -m "$t/model" --print-backend >"$t/env.json" 2>"$t/env.err"
if [ $? -eq 0 ] && grep -q '"graph": "qwen2"' "$t/env.json"; then
    echo "ok   ONEBIT_EXL3=1 enables the same loader"
else
    echo "FAIL ONEBIT_EXL3=1 env (stderr=[$(head -c 300 "$t/env.err")])"
    fail=$((fail + 1))
fi
run "EXL3 refuses --device cpu" 1 "EXL3 requires the Loom route" serve -m "$t/model" --exl3 --device cpu --print-backend
run "EXL3 refuses --no-loom" 1 "requires the Loom route" serve -m "$t/model" --exl3 --no-loom --print-backend
ONEBIT_NO_LOOM=1 timeout 30 "$bin" serve -m "$t/model" --exl3 --print-backend >/dev/null 2>"$t/nl.err"; rc=$?
if [ "$rc" -ne 0 ] && grep -qF "requires the Loom route" "$t/nl.err"; then
    echo "ok   EXL3 refuses ONEBIT_NO_LOOM=1"
else
    echo "FAIL ONEBIT_NO_LOOM=1 (rc=$rc) stderr=[$(head -c 300 "$t/nl.err")]"; fail=$((fail + 1))
fi
run "EXL3 refuses --through llamacpp" 1 "requires the Loom route" \
    serve -m "$t/model" --exl3 --through llamacpp --print-backend
run "flagged serve stops after mapping (no kernels yet)" 1 "native EXL3 Loom kernels are not wired" \
    serve -m "$t/model" --exl3

echo "exl3_loader_serve_test: $([ $fail -eq 0 ] && echo ok || echo FAIL)"
[ $fail -eq 0 ]
