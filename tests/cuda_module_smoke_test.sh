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
# tests/cuda_module_smoke_test.sh <onebit> [<module dir>]
#
# Route 4 of the one-binary direction (~/briefs/ONE-BINARY-WHOLE-BOX.md): "every GPU backend is a run-time-loadable
# module (GGML_BACKEND_DL) beside `1bit`". P4 step 1 answers the same question #4362 answered for Vulkan: does
# ggml-cuda load as that module, or is it linked into the binary?
#
#   1. libggml-cuda.so exists beside the binary (that is where ggml_backend_load_all() looks);
#   2. the binary does NOT link a CUDA library itself (ldd), so a roster that shows CUDA can only mean the module
#      was opened at run time;
#   3. `1bit llama-probe` lists a CUDA device. Present but not loaded is a failure, not a skip.
#
# 0 pass; 1 fail; 77 skip (not configured for it, or this box has no NVIDIA device -- step 2 turns the no-device
# case into a clean "no CUDA device" report inside the cuda_compile job, where the module is built without hardware).
set -uo pipefail

onebit=${1:?usage: cuda_module_smoke_test.sh <onebit> [<module dir>]}
bin_dir=${2:-$(dirname "$onebit")}
mod="$bin_dir/libggml-cuda.so"

fail() { echo "FAIL: $*"; exit 1; }

[ -x "$onebit" ] || fail "no executable at $onebit"

if [ ! -e "$mod" ]; then
    # Not a failure: the option is OFF by default, and a CPU-only tree is a normal tree.
    echo "skip: no $mod -- this tree was not configured with -DONEBIT_LLAMA_CUDA_DL=ON (route 4's module)"
    echo "  (a build that did configure it puts the module beside onebit; a loaded module also honours GGML_BACKEND_PATH)"
    exit 77
fi

# No NVIDIA device. Step 1 skips; step 2 (cuda_compile) sets ONEBIT_CUDA_SMOKE_EXPECT_NO_DEVICE=1 to assert
# the OTHER half: the module LOADS and the probe reports the missing device cleanly instead of crashing.
if ! ls /dev/nvidia0 > /dev/null 2>&1 && ! ls /dev/nvidiactl > /dev/null 2>&1; then
    if [ "${ONEBIT_CUDA_SMOKE_EXPECT_NO_DEVICE:-0}" = "1" ]; then
        out=$(timeout 120 "$onebit" llama-probe 2>&1)
        rc=$?
        [ "$rc" = 0 ] || fail "llama-probe exited $rc with no device present (a crash, not a clean report): $(printf '%s' "$out" | tail -8)"
        printf '%s' "$out" | grep -qiE 'failed to initialize CUDA|no CUDA-capable device|no CUDA device|CUDA driver version is insufficient' \
            || fail "the module did not initialise: no CUDA line in llama-probe's output (a module that failed to dlopen leaves it absent). Roster:
$(printf '%s' "$out" | sed -n '/ggml devices/,$p' | head -12)"
        echo "ok   module: $mod (loaded; no NVIDIA device on this runner)"
        echo "ok   llama-probe exited 0 and reported the missing CUDA device cleanly, not a crash"
        exit 0
    fi
    echo "skip: $mod is built but this box has no NVIDIA device (/dev/nvidia0 and /dev/nvidiactl absent)"
    exit 77
fi

# 2. The binary must not link CUDA: that is the difference between "a module loaded" and "the engine links it".
if ldd "$onebit" 2> /dev/null | grep -qiE 'libcuda|libcudart|libcublas'; then
    fail "$onebit links a CUDA library directly, so a CUDA device in the roster would prove nothing about the module"
fi

# 3. The roster. Bound it: a module that hangs must fail this row rather than hold the suite.
out=$(timeout 120 "$onebit" llama-probe 2>&1)
rc=$?
[ "$rc" = 0 ] || fail "llama-probe exited $rc (a module that cannot load fails here, and its own message is above): $(printf '%s' "$out" | tail -5)"
echo "$out" | grep -qi 'cuda' || fail "ggml did not register a CUDA device, so the module beside the binary did not load. Roster:
$(printf '%s' "$out" | sed -n '/ggml devices/,$p' | head -12)"

line=$(echo "$out" | grep -i 'cuda' | head -1)
echo "ok   module: $mod"
echo "ok   binary does not link a CUDA library (ldd), so the roster below came from the module"
echo "ok   roster: $line"
exit 0
