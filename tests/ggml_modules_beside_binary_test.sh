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
# engine#3848 item 1, blocker 1 of 2 (the option map on #3847, comment 7650899515).
# With ONEBIT_LLAMA_HRX_DL the ggml backends are modules and ggml loads them from the executable's directory, so
# cmake/copy_ggml_modules.cmake copies them beside `1bit` at build time. Pinned here on fake directories: no HRX
# build, no toolchain, no GPU. The three answers that matter are (1) modules from every source dir land in the
# destination, version suffixes included, (2) a non-module in the same directory is not copied, (3) a build that
# produced no modules fails loudly instead of handing a CPU-only binary to a GPU ticket.
#
# BACKLOG (pi-npuload 12-13): "the ggml-module copy list is three families; the next backend family will be built and
# not placed." It was cpu, hrx and base by name, so the fourth family -- vulkan, cuda, hip, the routes the one-binary
# plan actually names -- would have repeated the very failure this file guards, one level down. (4) a module whose
# family the script has never seen must be placed too: the fixture below is `libggml-vulkan.so`, and the glob is
# `libggml-*` so the arm keeps passing for whatever family is next.
set -uo pipefail
script=$1            # cmake/copy_ggml_modules.cmake
cmake=${2:-cmake}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }

mkdir -p "$tmp/bin" "$tmp/hrx/bin" "$tmp/drop" "$tmp/dst" "$tmp/empty"
: > "$tmp/bin/libggml-cpu.so"
: > "$tmp/bin/libggml-base.so.0.18.0"
: > "$tmp/bin/libggml-vulkan.so"                    # a family the copy step has never been told about
: > "$tmp/bin/serve-helper"                       # not a module: must not travel
: > "$tmp/hrx/bin/libggml-hrx.so"
: > "$tmp/bin/libggml-vulkan.so"                  # route 3 (one-binary P3): the Vulkan backend module
: > "$tmp/bin/libggml-cuda.so"                    # route 4 (one-binary P4): the CUDA backend module
: > "$tmp/drop/libggml-hrx.so"                     # the drop case names its own dir

"$cmake" "-DSRC_DIRS=$tmp/bin;$tmp/hrx/bin;$tmp/drop;$tmp/missing" "-DDST_DIR=$tmp/dst" -P "$script" \
    > "$tmp/out" 2>&1 || fail "copy step failed: $(cat "$tmp/out")"

for m in libggml-cpu.so libggml-base.so.0.18.0 libggml-hrx.so libggml-vulkan.so libggml-cuda.so; do
    [ -f "$tmp/dst/$m" ] || fail "$m did not land beside the binary"
done
[ -e "$tmp/dst/serve-helper" ] && fail "a non-module was copied beside the binary"

if "$cmake" "-DSRC_DIRS=$tmp/empty" "-DDST_DIR=$tmp/dst" -P "$script" > "$tmp/empty.out" 2>&1; then
    fail "a build with no modules must fail, not pass silently"
fi
grep -q "no ggml backend modules" "$tmp/empty.out" || fail "the failure does not name the problem: $(cat "$tmp/empty.out")"

if "$cmake" "-DSRC_DIRS=$tmp/bin" -P "$script" > /dev/null 2>&1; then
    fail "DST_DIR is required"
fi
echo "ok: ggml modules land beside the binary (any family), non-modules stay put, an empty source fails"
