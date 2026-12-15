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
# engine#4452: tools/hrx-keepalive.c must never outlive what it keeps alive -- nothing may stay on HRX0 between tickets.
# No GPU here: a fake libggml.so answers the five ggml entry points the tool resolves, so the tool reaches its hold
# loop exactly as it does on HRX0. Arms:
#   1 its parent is SIGKILLed            -> gone within 2 s (PR_SET_PDEATHSIG)
#   2 the --watch pid ends (gate shape)  -> gone within 2 s, while its parent lives on
#   3 a lib dir without libggml          -> exit 3 at once (the caller serves without it)
#   4 no device by that name             -> exit 3 at once
# Usage: tests/hrx_keepalive_test.sh <repo root> [hrx-keepalive binary] [C compiler]
# (ctest passes the built target and CMAKE_C_COMPILER: the CI container has no `cc`)
set -u
ROOT=${1:-$(cd "$(dirname "$0")/.." && pwd)}
KA_BIN=${2:-}
CC_BIN=${3:-${CC:-cc}}
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fail=0
ok() { echo "PASS: $*"; }
bad() { echo "FAIL: $*"; fail=1; }

if [ -n "$KA_BIN" ]; then cp "$KA_BIN" "$T/hrx-keepalive" || { echo "FAIL: no $KA_BIN"; exit 1; }
else "$CC_BIN" -O2 -o "$T/hrx-keepalive" "$ROOT/tools/hrx-keepalive.c" -ldl || { echo "FAIL: build"; exit 1; }; fi
mkdir -p "$T/lib" "$T/empty"
cat > "$T/fake.c" <<'EOF'
#include <string.h>
static int dev;
void* ggml_backend_dev_by_name(const char* n) { return strcmp(n, "HRX0") ? 0 : &dev; }
void* ggml_backend_dev_init(void* d, const char* p) { (void)p; return d; }
const char* ggml_backend_dev_description(void* d) { (void)d; return "fake"; }
void* ggml_backend_load(const char* p) { (void)p; return 0; }
EOF
"$CC_BIN" -O2 -shared -fPIC -o "$T/lib/libggml.so" "$T/fake.c" || { echo "FAIL: fake lib"; exit 1; }

gone_within() {  # <pid> <seconds>: 0 when the pid is gone in time
  local i
  for i in $(seq $(( $2 * 10 ))); do kill -0 "$1" 2>/dev/null || return 0; sleep 0.1; done
  return 1
}
holding() {  # <log>: the tool printed its hold line
  for _ in $(seq 50); do grep -q "hrx-keepalive: holding HRX0" "$1" 2>/dev/null && return 0; sleep 0.1; done
  return 1
}

# arm 1: parent SIGKILLed
bash -c '"$1" --lib-dir "$2" > "$3" 2>&1 & echo $! > "$4"; wait' _ "$T/hrx-keepalive" "$T/lib" "$T/a1.log" "$T/a1.pid" &
parent=$!
for _ in $(seq 50); do [ -s "$T/a1.pid" ] && break; sleep 0.1; done
ka=$(cat "$T/a1.pid")
if holding "$T/a1.log"; then
  kill -9 "$parent"; wait "$parent" 2>/dev/null
  gone_within "$ka" 2 && ok "parent SIGKILLed: keep-alive gone within 2 s" || { bad "keep-alive $ka outlived its SIGKILLed parent"; kill -9 "$ka" 2>/dev/null; }
else bad "arm 1 never reached its hold loop: $(cat "$T/a1.log")"; kill -9 "$parent" "$ka" 2>/dev/null; fi

# arm 2: --watch pid ends, parent (this shell) lives on
sleep 300 & srv=$!
"$T/hrx-keepalive" --lib-dir "$T/lib" --watch "$srv" > "$T/a2.log" 2>&1 & ka=$!
if holding "$T/a2.log"; then
  kill -9 "$srv"; wait "$srv" 2>/dev/null
  gone_within "$ka" 2 && ok "--watch pid SIGKILLed: keep-alive gone within 2 s" || { bad "keep-alive $ka outlived its --watch pid"; kill -9 "$ka" 2>/dev/null; }
  wait "$ka"; rc=$?; [ "$rc" = 0 ] && ok "--watch end exits 0" || bad "--watch end exited $rc"
else bad "arm 2 never reached its hold loop: $(cat "$T/a2.log")"; kill -9 "$srv" "$ka" 2>/dev/null; fi

# arm 3: no libggml in the lib dir
"$T/hrx-keepalive" --lib-dir "$T/empty" > "$T/a3.log" 2>&1; rc=$?
[ "$rc" = 3 ] && ok "missing libggml exits 3" || bad "missing libggml exited $rc"

# arm 4: no such device
"$T/hrx-keepalive" --lib-dir "$T/lib" --device HRX7 > "$T/a4.log" 2>&1; rc=$?
[ "$rc" = 3 ] && ok "missing device exits 3" || bad "missing device exited $rc: $(cat "$T/a4.log")"

exit $fail
