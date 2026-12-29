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
# cuda-smoke.sh -- the rented NVIDIA hour as one command: P4 of engine#3883
#
# Route 4 is wired and unexecuted on a real GPU: the module build (#4406/#4412,
# `-DONEBIT_LLAMA_CUDA_DL=ON`, OFF by default), the route slot after Vulkan (#4420:
# `available.cuda`, `available.cuda_earned`, the three-way refusal, `--device cuda`)
# and the compile-only CI row (#4328) are merged, but no NVIDIA box has ever run
# it -- so `config/routes.json` keeps `cuda-nvidia` in state `blocked` and the
# default order never sends traffic here (`cuda_earned` false).
#
#   scripts/cuda-smoke.sh --engine /path/to/engine [--model q6k.gguf] [--build build] [--arch 120]
#
# Arms, in order, each failing by name:
#   1  the host: Linux, an NVIDIA device + driver, a CUDA toolkit, and GCC >= 16
#      (CMakeLists.txt refuses anything older: C++26 std::simd -- <simd> is in
#      libstdc++ from GCC 16, so a rented image with g++ 13 dies at configure)
#   2  configure through the engine's own option, with the arch taken from the
#      card's compute capability (`12.0` -> `120`; the CI job uses 80 and a 5090 is
#      sm_120, so a default build here would produce a module for the wrong GPU)
#   3  build, then `libggml-cuda.so` sits beside `1bit` -- non-empty and an ELF
#   4  `ldd 1bit` names neither libggml-cuda nor libcudart/libcuda: the module is
#      beside the binary, not linked into it (the whole point of GGML_BACKEND_DL)
#   5  the route SEES the device: `/v1/route` reports `cuda: true` and
#      `cuda_earned: false` (runnable is not ranked until the row exists), and
#      `--route-order cuda,cpu --print-backend` picks `-> cuda`
#   6  THE MEASURED ROW -- only with --model: CPU golden via tools/kat.py, then the
#      CUDA server against it (same-top / drift / secs), plus decode tok/s from the
#      recorded secs. Q6_K or above: the BPW ladder (~/briefs/BPW-SWEETSPOT.md)
#      puts the quality knee at Q6_K (95.91 % same top-1); a Q4_K_M row would
#      measure the quant, not the route
#
# Arms 1-5 need no model. Without --model arm 6 is reported SKIP, never PASS: a
# smoke that silently omits the only arm that proves the row is worse than no smoke.
# Exit: 0 all arms passed; 1 a failure; 2 inCOMPLETE (a skip or a refusal, so the
# rented hour did not prove what this header claims).

set -euo pipefail

engine=""
model=""
build="build"
arch=""
kat_args="--repeat 3 --prime"

usage() {
    cat <<'USAGE'
usage: scripts/cuda-smoke.sh --engine DIR [--model FILE.gguf] [--build DIR] [--arch N]

  --engine DIR   the engine checkout to build (required)
  --model FILE   a Q6_K-or-better GGUF for arm 6; WITHOUT it arm 6 is reported
                 SKIP, never PASS -- it is the arm that produces the measured row
  --build DIR    build directory (default: build)
  --arch N       CMAKE_CUDA_ARCHITECTURES (default: from the card's compute_cap)

Runs the six arms a rented NVIDIA box needs for engine#3883 P4 and prints the
evidence block. Fails by name on the first thing that is wrong; the build arms do
not run if configure failed, and arm 6 does not run if the route did not see the
device.
USAGE
    exit 2
}

while [ $# -gt 0 ]; do
    case "$1" in
        --engine) engine=${2:-}; shift 2 ;;
        --engine=*) engine=${1#*=}; shift ;;
        --model) model=${2:-}; shift 2 ;;
        --model=*) model=${1#*=}; shift ;;
        --build) build=${2:-}; shift 2 ;;
        --build=*) build=${1#*=}; shift ;;
        --arch) arch=${2:-}; shift 2 ;;
        --arch=*) arch=${1#*=}; shift ;;
        -h|--help) usage ;;
        *) echo "cuda-smoke: unknown argument '$1'" >&2; usage ;;
    esac
done

[ -n "$engine" ] || { echo "cuda-smoke: --engine is required" >&2; usage; }
[ -d "$engine" ] || { echo "cuda-smoke: --engine '$engine' is not a directory" >&2; exit 2; }
[ -f "$engine/CMakeLists.txt" ] || { echo "cuda-smoke: '$engine' has no CMakeLists.txt -- is it the engine checkout?" >&2; exit 2; }
cd "$engine"

fails=0
skips=0
refuses=0
pass() { printf 'ok    %s\n' "$1"; }
fail() { printf 'FAIL  %s\n' "$1"; fails=$((fails + 1)); }
skip() { printf 'skip  %s\n' "$1"; skips=$((skips + 1)); }
refuse() { printf 'REFUSE %s\n' "$1"; refuses=$((refuses + 1)); }

# --- arm 1: Linux, an NVIDIA device, a CUDA toolkit, and GCC 16 ---
have_gpu=0
if [ "$(uname -s)" != "Linux" ]; then
    fail "arm 1: this is $(uname -s), not Linux -- the in-process CUDA route starts this binary through /proc/self/exe (app/serve.cpp), so there is nothing here to smoke"
    echo "cuda-smoke: refusing to run the remaining arms on a host that cannot take the CUDA route" >&2
    exit 1
fi
pass "arm 1a: Linux ($(uname -r))"

if command -v nvidia-smi >/dev/null 2>&1 && gpu_line=$(nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader 2>/dev/null | head -1) && [ -n "$gpu_line" ]; then
    have_gpu=1
    pass "arm 1b: an NVIDIA device is present -- $gpu_line"
    if [ -z "$arch" ]; then
        # compute_cap reads 12.0 / 8.9 / 7.5; CMAKE_CUDA_ARCHITECTURES wants 120 / 89 / 75
        cc=$(printf '%s' "$gpu_line" | awk -F', *' '{print $NF}')
        arch=$(printf '%s' "$cc" | tr -d '.')
        [ -n "$arch" ] || arch=""
    fi
else
    fail "arm 1b: no NVIDIA device from nvidia-smi -- there is no card to measure, so the rented box is not the box this script is for"
fi
[ -n "$arch" ] && pass "arm 1c: CMAKE_CUDA_ARCHITECTURES=$arch" || fail "arm 1c: could not derive the compute capability -- pass --arch N (5090 is 120)"

if command -v nvcc >/dev/null 2>&1; then
    pass "arm 1d: CUDA toolkit -- $(nvcc --version 2>/dev/null | grep -E 'release [0-9]' | head -1 | sed -E 's/^ *//')"
else
    fail "arm 1d: no nvcc -- install the CUDA toolkit (CUDA 13.2 packages on the 5090 box)"
fi

# CMakeLists.txt refuses a C++ compiler that is not GCC >= 16 (C++26 std::simd).
# Naming the version here is the difference between a one-line answer and reading a
# configure log on a rented hour.
if command -v g++ >/dev/null 2>&1; then
    gxx_ver=$(g++ -dumpfullversion -dumpversion 2>/dev/null | head -1)
    gxx_major=${gxx_ver%%.*}
    if [ "${gxx_major:-0}" -ge 16 ] 2>/dev/null; then
        pass "arm 1e: g++ $gxx_ver (>= 16, C++26 std::simd)"
    else
        fail "arm 1e: g++ $gxx_ver is older than 16 -- CMakeLists.txt:27 refuses it (C++26 <simd> is in libstdc++ from GCC 16); install g++-16 and pass -DCMAKE_CXX_COMPILER=g++-16"
    fi
else
    fail "arm 1e: no g++ -- the engine needs GCC 16 or newer"
fi

if [ "$have_gpu" != 1 ]; then
    echo "cuda-smoke: no NVIDIA device on this host -- refusing to run the build and route arms (nothing here can prove the row)" >&2
    exit 1
fi

# --- arm 2: configure through the engine's own option ---
# ONEBIT_LLAMA_CUDA_DL is the one place that decides GGML_CUDA/GGML_BACKEND_DL for
# route 4 (CMakeLists.txt:365) and it is OFF by default (P4: nothing ON until a
# measured row exists), so a configure without the flag would build a binary that
# can never see the module.
if cmake -B "$build" -DCMAKE_BUILD_TYPE=Release -DONEBIT_LLAMA_CUDA_DL=ON -DCMAKE_CUDA_ARCHITECTURES="$arch" -DONEBIT_LLAMA_INPROC=ON >"$build.configure.log" 2>&1; then
    pass "arm 2: configure accepted -DONEBIT_LLAMA_CUDA_DL=ON -DCMAKE_CUDA_ARCHITECTURES=$arch (log: $build.configure.log)"
else
    fail "arm 2: configure refused (log: $build.configure.log, tail follows)"
    tail -20 "$build.configure.log" >&2 || true
fi

# --- arm 3: build, then the module must exist ---
if cmake --build "$build" -j"$(nproc 2>/dev/null || echo 8)" >"$build.build.log" 2>&1; then
    pass "arm 3a: build completed (log: $build.build.log)"
else
    fail "arm 3a: build failed (log: $build.build.log, tail follows)"
    tail -30 "$build.build.log" >&2 || true
fi
bin=$(find "$build" -maxdepth 2 -name 1bit -type f 2>/dev/null | head -1)
bin_dir=${bin:+$(dirname "$bin")}
mod=""
# Beside the binary first: the build also leaves a copy in build/bin, and finding that one first failed 3c on
# the first real NVIDIA box (12-29) while the copy ggml actually opens sat beside 1bit.
if [ -n "$bin_dir" ] && [ -f "$bin_dir/libggml-cuda.so" ]; then mod="$bin_dir/libggml-cuda.so"
elif [ -n "$bin_dir" ]; then mod=$(find "$bin_dir" "$build" -maxdepth 3 -name 'libggml-cuda.so*' -type f 2>/dev/null | head -1); fi
if [ -n "$mod" ]; then
    mod_bytes=$(wc -c < "$mod" 2>/dev/null | tr -d " ")
    if [ "${mod_bytes:-0}" -le 0 ]; then
        fail "arm 3b: $mod exists but is empty -- an empty file satisfies 'the module is there' and nothing else"
    elif file "$mod" 2>/dev/null | grep -q 'ELF'; then
        pass "arm 3b: module $mod ($mod_bytes bytes, ELF)"
    else
        fail "arm 3b: $mod is not an ELF shared library (file: $(file -b "$mod" 2>/dev/null || echo 'file(1) missing'))"
    fi
else
    fail "arm 3b: no libggml-cuda.so under $build -- GGML_BACKEND_DL did not produce a module"
fi
if [ -n "$bin" ] && [ -n "$mod" ] && [ "$(dirname "$mod")" != "$bin_dir" ]; then
    fail "arm 3c: the module is at $mod, not beside $bin -- ggml resolves backend modules from the binary's own directory"
elif [ -n "$bin" ]; then
    pass "arm 3c: the module sits beside $bin"
fi

# --- arm 4: the binary must NOT link a CUDA library ---
if [ -z "$bin" ]; then
    fail "arm 4: no 1bit under $build -- the linkage claim cannot be checked"
elif ! ldd "$bin" > "$build.ldd.log" 2>&1; then
    fail "arm 4: ldd could not read $bin, so 'does not link CUDA' is unproven (log: $build.ldd.log)"
elif grep -qiE 'libggml-cuda|libcudart|libcublas|libcuda\.so' "$build.ldd.log"; then
    fail "arm 4: $bin links a CUDA library -- the module claim is false"
    grep -iE 'cuda|cudart|cublas' "$build.ldd.log" >&2 || true
else
    pass "arm 4: $bin does not link CUDA (it is a module beside it)"
fi

# --- arm 5: the module LOADS, then the route uses it ---
if [ -z "$model" ]; then
    skip "arm 5a: no --model given, so /v1/route was not asked -- available.cuda is the arm that proves ggml-cuda LOADS"
    skip "arm 5b: and the route decision was not observed either"
elif [ -z "$bin" ]; then
    fail "arm 5a: no 1bit binary was built, so nothing can be asked about the module"
else
    scratch=$(mktemp -d)
    port=$(( 20000 + RANDOM % 20000 ))
    "$bin" serve -m "$model" --port "$port" >"$scratch/serve.log" 2>&1 &
    spid=$!
    up=0
    for _ in $(seq 1 900); do   # 90 s: a 5090 loads a 7B in seconds, a 30B in tens of seconds
        if curl -fsS "http://127.0.0.1:$port/v1/route" >"$scratch/route.json" 2>/dev/null; then up=1; break; fi
        kill -0 "$spid" 2>/dev/null || break
        sleep 0.1
    done
    if [ "$up" = 1 ]; then
        pass "arm 5a-server: /v1/route answered on port $port"
        loaded=$(python3 - "$scratch/route.json" <<'PYEOF'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    print("unreadable"); raise SystemExit
av = d.get("available", {})
cuda = av.get("cuda")
earned = av.get("cuda_earned")
if cuda is True and earned is False:
    print("true_not_earned")
elif cuda is True:
    print("true_earned")
elif cuda is False:
    print("false")
else:
    print("absent")
PYEOF
)
        case "$loaded" in
            true_not_earned) a5_ok=1
                             pass "arm 5a: /v1/route says cuda is AVAILABLE and cuda_earned is false -- module loaded, device registered, not ranked until a row exists" ;;
            true_earned)     a5_ok=1
                             fail "arm 5a: /v1/route says cuda_earned is true -- nothing measured this route yet, so the default order must not rank it (owner ruling: nothing ON by default until a measured row)" ;;
            false)           fail "arm 5a: /v1/route says cuda is NOT available -- the module is beside the binary but registered no device (nvidia-smi sees one: check the driver/kernel module and that $mod matches arch $arch); arm 5a cannot call the load proven" ;;
            absent)          a5_refused=1
                             refuse "arm 5a: /v1/route has no 'cuda' key at all -- the route map was built without it (a stale 1bit binary, older than #4420); arm 5a cannot read" ;;
            *)               fail "arm 5a: /v1/route was unreadable -- cannot tell whether the module loaded" ;;
        esac
    else
        fail "arm 5a: /v1/route never answered (log: $scratch/serve.log, tail follows) -- the module's load was not observed"
        tail -20 "$scratch/serve.log" >&2 || true
    fi
    kill -9 "$spid" 2>/dev/null || true
    wait "$spid" 2>/dev/null || true

    # ... and only now the decision: with cuda available it must outrank cpu in the order.
    if [ "${a5_refused:-0}" = 1 ]; then
        refuse "arm 5b: not observed -- arm 5a refused (no 'cuda' key in the route map)"
    elif [ "${a5_ok:-0}" != 1 ]; then
        fail "arm 5b: not observed -- arm 5a did not answer available, so a route decision would be about a device that is not there"
    elif out=$("$bin" serve -m "$model" --route-order cuda,cpu --print-backend 2>&1); then
        printf '%s\n' "$out" | tail -3
        # Match the DECISION (`-> cuda`), not the word cuda: the skip line names the route it skipped.
        # ... and the PLAN it launched (the printed JSON's "device":"cuda"): engine#3883 ledger 5.1 -- route_device()
        # had no Cuda case, so `-> cuda` was printed while the launched device was "cpu" and this arm passed on the
        # printed line alone.
        if printf '%s' "$out" | grep -qE -- '-> cuda( |$)' && printf '%s' "$out" | grep -qE -- '"device":"cuda"'; then
            pass "arm 5b: the route took cuda and the plan launches device cuda (--route-order cuda,cpu --print-backend)"
        elif printf '%s' "$out" | grep -qE -- '-> cuda( |$)'; then
            fail "arm 5b: the route decision says cuda but the printed plan does not launch device cuda -- the decision is not wired into the child (plan: $(printf '%s' "$out" | grep -oE -- '\"device\":\"[^\"]*\"' | head -1))"
        else
            fail "arm 5b: the route did not take cuda although /v1/route claimed it available -- the two disagree (decision: $(printf '%s' "$out" | grep -- '-> ' | tail -1 | cut -c1-160))"
        fi
    else
        fail "arm 5b: 'serve --print-backend' exited non-zero"
    fi

    # --- arm 6: the measured row (CPU golden, CUDA checked against it) ---
    if [ "${a5_ok:-0}" != 1 ]; then
        fail "arm 6: not observed -- the route did not see the device, so there is no CUDA row to measure"
    else
        quant=$(basename "$model" | grep -oiE '(IQ[0-9]_[A-Z]+|Q[0-9]_[KS]|Q[0-9]_[0-9]|BF16|F16|F32)' | tail -1 || true)
        case "$quant" in
            Q6_K|Q7_K|Q8_0|Q8_K|BF16|F16|F32)
                pass "arm 6a: model quant $quant (Q6_K or above -- the BPW sweet spot: sub-4-bit loses >4 % top-1)" ;;
            *)
                fail "arm 6a: model quant ${quant:-unknown} is below Q6_K -- the BPW ladder puts the knee at Q6_K (95.91 % same top-1); a low-bit row measures the quant, not the route" ;;
        esac
        if [ ! -f "$engine/tools/kat.py" ]; then
            fail "arm 6b: tools/kat.py is not in $engine -- cannot record the CPU golden"
        else
            port_cpu=$(( 20000 + RANDOM % 10000 ))
            port_cuda=$(( 30000 + RANDOM % 10000 ))
            "$bin" serve -m "$model" --device cpu --ctx-size 8192 --port "$port_cpu" >"$scratch/cpu.log" 2>&1 &
            cpid=$!
            cup=0
            for _ in $(seq 1 900); do   # ready = answers a 1-token chat; /v1/route answers while the model still loads (503 to kat, 12-29)
                if curl -fsS -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":1}' "http://127.0.0.1:$port_cpu/v1/chat/completions" >/dev/null 2>&1; then cup=1; break; fi
                kill -0 "$cpid" 2>/dev/null || break
                sleep 0.1
            done
            if [ "$cup" != 1 ]; then
                fail "arm 6b: the CPU reference server never answered (log: $scratch/cpu.log, tail follows)"
                tail -20 "$scratch/cpu.log" >&2 || true
            elif python3 tools/kat.py record --url "http://127.0.0.1:$port_cpu" $kat_args --out "$scratch/cpu-golden.json" >"$scratch/cpu-kat.txt" 2>&1; then
                pass "arm 6b: CPU golden recorded ($(grep -c '^ok' "$scratch/cpu-kat.txt" || true) cases)"
                kill -9 "$cpid" 2>/dev/null || true
                wait "$cpid" 2>/dev/null || true
                "$bin" serve -m "$model" --device cuda --ctx-size 8192 --port "$port_cuda" >"$scratch/cuda.log" 2>&1 &
                gpid=$!
                gup=0
                for _ in $(seq 1 900); do
                    if curl -fsS -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":1}' "http://127.0.0.1:$port_cuda/v1/chat/completions" >/dev/null 2>&1; then gup=1; break; fi
                    kill -0 "$gpid" 2>/dev/null || break
                    sleep 0.1
                done
                if [ "$gup" != 1 ]; then
                    fail "arm 6c: the CUDA server never answered (log: $scratch/cuda.log, tail follows)"
                    tail -20 "$scratch/cuda.log" >&2 || true
                elif python3 tools/kat.py check --url "http://127.0.0.1:$port_cuda" $kat_args --golden "$scratch/cpu-golden.json" --out "$scratch/cuda-kat.json" >"$scratch/cuda-kat.txt" 2>&1; then
                    if grep -q "NOT MEASURED" "$scratch/cuda-kat.txt"; then
                        # 12-29: --device cuda serves through llama-serve, which returns no logprobs; kat then has
                        # answers to check but no token stream to compare, and that is not agreement.
                        skip "arm 6c: answers correct, but token agreement NOT MEASURED -- one side returned no logprobs ($(grep -c "same_text=True" "$scratch/cuda-kat.txt" || true) of $(grep -cE '^(ok|warn|FAIL) ' "$scratch/cuda-kat.txt" || true) cases have the CPU's exact text)"
                    else
                        pass "arm 6c: CUDA agreed with the CPU golden -- $(tail -1 "$scratch/cuda-kat.txt" | cut -c1-80)"
                    fi
                    # The measured row: the secs in the JSON are the tok/s evidence (prompt tokens / secs).
                    python3 - "$scratch/cuda-kat.json" <<'PYEOF'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    print("arm 6d: no readable CUDA kat json"); raise SystemExit
for c in d.get("cases", [])[:3]:
    s = c.get("secs") or []
    print(f"row  {c.get('name')}: ptok={c.get('prompt_tokens')} secs={s} drift={c.get('drift')}")
PYEOF
                else
                    fail "arm 6c: CUDA did not agree with the CPU golden (log: $scratch/cuda-kat.txt, tail follows)"
                    tail -20 "$scratch/cuda-kat.txt" >&2 || true
                fi
                kill -9 "$gpid" 2>/dev/null || true
                wait "$gpid" 2>/dev/null || true
            else
                fail "arm 6b: tools/kat.py record failed on the CPU server (log: $scratch/cpu-kat.txt, tail follows)"
                tail -20 "$scratch/cpu-kat.txt" >&2 || true
            fi
            kill -9 "$cpid" 2>/dev/null || true
            wait "$cpid" 2>/dev/null || true
        fi
    fi
    rm -rf "$scratch"
fi
echo
echo "cuda-smoke: $fails failure(s), $skips skipped, $refuses refused"
if [ "$fails" -ne 0 ]; then
    exit 1
fi
if [ "$skips" -ne 0 ] || [ "$refuses" -ne 0 ]; then
    if [ "$refuses" -ne 0 ]; then
        echo "cuda-smoke: INCOMPLETE -- $refuses arm(s) REFUSED: the route map has no 'cuda' key (a 1bit older than #4420); use a current binary before booking the GPU"
    fi
    if [ "$skips" -ne 0 ]; then
        echo "cuda-smoke: INCOMPLETE -- $skips arm(s) skipped, so the module's load and the measured row were not proven; pass --model"
    fi
    exit 2
fi
echo "cuda-smoke: ok -- quote arms 1-6 (GPU, driver, CUDA, gcc, arch, module size, the /v1/route facts, and the kat secs) on #3883; only then does config/routes.json move cuda-nvidia from blocked to measured"
