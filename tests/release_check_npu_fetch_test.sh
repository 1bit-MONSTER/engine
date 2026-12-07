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
# engine#3959: the board run had no NPU chat row because --fetch pulled no NPU model, and the bench row passed on a
# run where an NPU load had failed. Three arms: --fetch asks for the small NPU pack, a failed pull is reported
# instead of skipped, and the bench row pins --backend hrx so a swept backend's failure cannot vanish.
# usage: release_check_npu_fetch_test.sh <path-to-release-check.sh>
set -u
RC=${1:?usage: release_check_npu_fetch_test.sh <path-to-release-check.sh>}
[ -r "$RC" ] || { echo "not readable: $RC"; exit 1; }
fail=0
expect() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: got '$2', wanted '$3'"; fail=1; fi; }

FN=$(awk '/^ *npu_fetch\(\) \{/{f=1} f{print} f&&/^ *\}$/{exit}' "$RC")
[ -n "$FN" ] || { echo "FAIL no npu_fetch() in $RC"; exit 1; }
say() { echo "say $*"; }
PORT=13305 KEY=
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
mkdir -p "$work/bin"
cat > "$work/bin/lemonade" <<'STUB'
#!/bin/bash
printf '%s\n' "$*" > "$LEMONADE_CALLS"
case "${LEMONADE_RC:-0}" in 0) exit 0 ;; *) echo "pull failed: model not found" >&2; exit 3 ;; esac
STUB
chmod +x "$work/bin/lemonade"
PATH="$work/bin:$PATH"; export PATH LEMONADE_CALLS="$work/calls"

eval "$FN"
npu_fetch >/dev/null 2>&1; rc=$?
expect "the pull is asked for the small NPU pack" "$(cat "$work/calls")" "--port 13305 pull Qwen3-0.6B-NPU-1bit"
expect "a successful pull reports success" "$rc" 0

LEMONADE_RC=3 npu_fetch >/dev/null 2>&1; rc=$?
expect "a failed pull is a failure, not a claim of success" "$rc" 1
case "$NPU_FETCH_WHY" in
    *"exited 3"*"model not found"*) echo "ok   the failure keeps the CLI's own reason" ;;
    *) echo "FAIL the failure reason is not the CLI's: $NPU_FETCH_WHY"; fail=1 ;;
esac

grep -q 'bench "$VMODEL" --backend hrx' "$RC" \
    && echo "ok   the bench row pins --backend hrx" \
    || { echo "FAIL the bench row still sweeps every backend"; fail=1; }
grep -q 'no onebit NPU entry is listed by Lemonade.*--fetch pulls Qwen3-0.6B-NPU-1bit' "$RC" \
    && echo "ok   the skip says how to get a row" \
    || { echo "FAIL the chat-npu skip does not name --fetch"; fail=1; }

[ "$fail" = 0 ] && { echo "all checks passed"; exit 0; }
echo "1 failed"; exit 1
