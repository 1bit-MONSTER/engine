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
# tests/vulkan_module_smoke_test.sh <onebit> [<module dir>]
#
# Route 3 of the one-binary direction (~/briefs/ONE-BINARY-WHOLE-BOX.md): "every GPU backend is a run-time-loadable
# module (GGML_BACKEND_DL) beside `1bit`". This row answers the only question that has to be answered before a
# measurement means anything -- does ggml-vulkan load as that module, or is it linked into the binary?
#
# It asserts THREE things, and the second is the one that is easy to fake:
#   1. `libggml-vulkan.so` exists beside the binary (same directory -- that is where ggml_backend_load_all() looks);
#   2. the binary does NOT link a Vulkan library itself (`ldd`), so a roster that shows Vulkan can only mean the
#      module was opened at run time, which is the whole claim of the option;
#   3. `1bit llama-probe` -- no model, roster only -- lists a Vulkan device. The module being present but the roster
#      silent is a failure, not a skip: it means the module did not load.
#
# 0 pass; 1 fail; 77 skip (this tree was not configured for it, or the box has no Vulkan ICD to load -- both are
# "not applicable here", and neither is a pass).
set -uo pipefail

onebit=${1:?usage: vulkan_module_smoke_test.sh <onebit> [<module dir>]}
bin_dir=${2:-$(dirname "$onebit")}
mod="$bin_dir/libggml-vulkan.so"

fail() { echo "FAIL: $*"; exit 1; }

[ -x "$onebit" ] || fail "no executable at $onebit"

if [ ! -e "$mod" ]; then
    # Not a failure: the option is OFF by default, and a CPU-only tree is a normal tree.
    echo "skip: no $mod -- this tree was not configured with -DONEBIT_LLAMA_VULKAN_DL=ON (route 3's module)"
    echo "  (a build that did configure it puts the module beside onebit; a loaded module also honours GGML_BACKEND_PATH)"
    exit 77
fi

# A compiled module with no ICD to talk to is a box question, not a code question.
icds=$(ls /usr/share/vulkan/icd.d/*.json 2> /dev/null | wc -l)
if [ -z "${VK_ICD_FILENAMES:-}" ] && [ "$icds" = 0 ]; then
    echo "skip: $mod is built but this box installs no Vulkan ICD (/usr/share/vulkan/icd.d/*.json is empty and"
    echo "  VK_ICD_FILENAMES is unset), so there is no driver for the module to find"
    exit 77
fi

# 2. The binary must not link Vulkan: that is the difference between "a module loaded" and "the engine links it".
if ldd "$onebit" 2> /dev/null | grep -qi 'libvulkan'; then
    fail "$onebit links libvulkan directly, so a Vulkan device in the roster would prove nothing about the module"
fi

# 3. The roster. `llama-probe` with no model loads the backends and prints what ggml sees; that is where a module's
# device shows up. Bound it: a module that hangs must fail this row rather than hold the suite.
out=$(timeout 120 "$onebit" llama-probe 2>&1)
rc=$?
[ "$rc" = 0 ] || fail "llama-probe exited $rc (a module that cannot load fails here, and its own message is above): $(printf '%s' "$out" | tail -5)"
echo "$out" | grep -qi 'vulkan' || fail "ggml did not register a Vulkan device, so the module beside the binary did not load. Roster:
$(printf '%s' "$out" | sed -n '/ggml devices/,$p' | head -12)"

# The device line, printed as it stands: the measurement that comes next needs to know WHICH Vulkan device answered.
line=$(echo "$out" | grep -i 'vulkan' | head -1)
echo "ok   module: $mod"
echo "ok   binary does not link libvulkan (ldd), so the roster below came from the module"
echo "ok   roster: $line"
exit 0
