#!/bin/sh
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
# serve_route_order_refusal_test -- a REFUSED command must not announce a route (BACKLOG 364, hermes-review 12-12).
#
# `--route-order` ranks the routes and `--device <x>` names one, so the pair is refused. The refusal used to live in
# launch_for(), which runs AFTER the caller printed its route decision: the log said
# `1bit serve: route order loom,cpu -> cpu (skipped loom: …)` and *then* refused, i.e. an audit line for a command
# that never ran. The arm is the pair: the refusal is present, and no route line precedes it.
set -uo pipefail
bin=$1
fail=0
ok()  { printf 'ok   %s\n' "$1"; }
bad() { printf 'FAIL %s\n' "$1"; fail=1; }

[ -x "$bin" ] || { echo "serve_route_order_refusal: FAIL no binary at $bin"; exit 1; }

out=$("$bin" serve --model /nonexistent.gguf --route-order loom,cpu --device cpu 2>&1); rc=$?
[ "$rc" != 0 ] && ok "the refused pair exits non-zero (rc $rc)" || bad "the refused pair exited 0"
printf '%s\n' "$out" | grep -q -- "--route-order ranks the routes" \
    && ok "the refusal names the rule" || bad "no refusal: $out"
# the arm this row exists for: nothing was announced before the refusal
if printf '%s\n' "$out" | grep -q "route order"; then
    bad "a route was announced before the refusal: $(printf '%s\n' "$out" | grep "route order" | head -1)"
else
    ok "and no route is announced for a command that never ran"
fi

# The Linux package includes the HRX server even on Intel hosts. Simulate a
# module with no device, independently of the runner's physical GPU (#3883).
if [ -f "$(dirname "$bin")/libggml-hrx.so" ]; then
    if out=$(GGML_HRX_DISABLE=1 "$bin" serve --model /nonexistent.gguf --route-order hip,cpu --print-backend 2>&1) &&
       printf '%s\n' "$out" | grep -F "route order hip,cpu -> cpu" >/dev/null; then
        ok "a packaged HRX backend without a registered device yields to the CPU"
    else
        bad "HRX without a device: $out"
    fi
fi

[ "$fail" = 0 ] && { echo "serve_route_order_refusal: ok"; exit 0; }
echo "serve_route_order_refusal: FAIL"; exit 1
