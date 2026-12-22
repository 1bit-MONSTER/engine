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
# Run the ASan onnx_inline_lifetime_test; on a host whose /etc/ld.so.preload puts another library before
# libasan the ASan runtime refuses to start ("ASan runtime does not come first in initial library list") --
# that is the host, not the test: SKIP with the reason instead of a red row.
bin=${1:?usage: onnx_inline_lifetime_run.sh <binary> [args...]}
shift
err=$(mktemp) || exit 1
trap 'rm -f "$err"' EXIT
"$bin" "$@" 2> "$err"
rc=$?
if [ "$rc" = 0 ]; then
    cat "$err" >&2
    exit 0
fi
cat "$err" >&2
if grep -q "ASan runtime does not come first" "$err"; then
    echo "onnx_inline_lifetime: SKIP: /etc/ld.so.preload loads a library before libasan (ASan runtime link-order refusal)"
    exit 77
fi
exit "$rc"
