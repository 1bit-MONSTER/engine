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
# metal-smoke.sh -- the three things only Apple hardware can prove about route 5
#
# P5 of the one-binary direction (engine#3883) is wired and unexecuted: the route
# slot (#4414), the option (#4416) and a compile+linkage row (#4408, disabled)
# are merged, but no macOS runner has ever started for this repo, so nothing has
# built the module or seen a Metal device. This script is the whole task for a
# rented Mac -- it runs the arms and prints the evidence block that a row on
# #3883 would quote.
#
#   scripts/metal-smoke.sh --engine /path/to/engine [--model tiny.gguf] [--build build]
#
# Arms, in order, each failing by name:
#   1  this host is Apple and the Metal toolchain is present (the 688 MB step that
#      was missing on 2026-09-23 and costs an hour if discovered late)
#   2  the configure-through-the-option path accepts ONEBIT_LLAMA_METAL_DL=ON
#   3  build/, then libggml-metal.dylib or libggml-metal.so beside 1bit -- the module was produced
#   4  `otool -L` on the binary names NEITHER ggml-metal NOR Metal.framework:
#      a linked module and a compiled-in Metal both "work", and this route is a module
#   5  --print-backend must select metal and emit a Metal launch plan. A CPU
#      plan means P5 is incomplete (exit 2). The route must not say
#      "no Metal backend on this box" (#4414), nor "the ggml-metal module is beside
#      the binary but registered no device" (#4497) -- the skip lines the slot
#      prints when available.metal is false
#
# Compare the live winner and /v1/models device with the dry-run plan. Even
# agreement only proves what the server reports. No inference is timed here.
# Arm 5 needs a model to serve. Without --model it is reported as SKIP, never as a
# pass: a smoke that silently omits the only arm that proves loading is worse than
# no smoke.
#
# Arm 5a reads /v1/route's `available.metal`, which `facts.metal` fills since #4497:
# the module beside the binary, then whether it registered a device. `false` is a
# real answer now -- the module exists (arm 3b) but registered no Metal device --
# and is a FAIL, naming both halves so the Mac side knows which one to check.
#
# `absent` is still a REFUSE (exit 2, counted, INCOMPLETE), not a FAIL: the route map
# has no `metal` key at all, so the `1bit` is older than #4414 and no Mac can fix
# that. A refusal is counted and makes the run INCOMPLETE exactly like a skip.
# A true flag still needs a matching live route decision.

set -euo pipefail

engine=""
model=""
build="build"

usage() {
    cat <<'USAGE'
usage: scripts/metal-smoke.sh --engine DIR [--model FILE.gguf] [--build DIR]

  --engine DIR    the engine checkout to build (required)
  --model FILE    a small GGUF for the load smoke; WITHOUT it arm 5 is reported
                  SKIP, never PASS -- it is the only arm that proves the module loads
  --build DIR     build directory (default: build)

Runs the five arms a rented Mac needs for engine#3883 P5 and prints the evidence
block. Fails by name on the first thing that is wrong; arms 3-4 do not run if the
configure or the build failed.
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
        -h|--help) usage ;;
        *) echo "metal-smoke: unknown argument '$1'" >&2; usage ;;
    esac
done

[ -n "$engine" ] || { echo "metal-smoke: --engine is required" >&2; usage; }
[ -d "$engine" ] || { echo "metal-smoke: --engine '$engine' is not a directory" >&2; exit 2; }
[ -f "$engine/CMakeLists.txt" ] || { echo "metal-smoke: '$engine' has no CMakeLists.txt -- is it the engine checkout?" >&2; exit 2; }
if [ -n "$model" ] && [ -f "$model" ]; then
    case "$model" in /*) ;; *) model="$PWD/$model" ;; esac
fi
cd "$engine"
if [ -n "$model" ] && [ ! -f "$model" ]; then
    echo "metal-smoke: model file missing" >&2
    exit 2
fi
# Only the module built beside this binary can prove this checkout.
unset GGML_BACKEND_PATH

fails=0
skips=0
refuses=0
pass() { printf 'ok    %s\n' "$1"; }
fail() { printf 'FAIL  %s\n' "$1"; fails=$((fails + 1)); }
# A skip is not a pass: the whole point of this script is the arms that need Apple
# hardware, so a run that skips one of them proved less than the header claims and
# must not exit 0. Counting them is what makes that checkable (review on #4472).
skip() { printf 'skip  %s\n' "$1"; skips=$((skips + 1)); }
# A refusal is the script saying "this arm cannot prove its claim in THIS engine,
# and the gap is named" -- distinct from a failure (something is wrong here).
refuse() { printf 'REFUSE %s\n' "$1"; refuses=$((refuses + 1)); }

# --- arm 1: Apple, and the toolchain that a configure will otherwise fail on ---
if [ "$(uname -s)" != "Darwin" ]; then
    fail "arm 1: this is $(uname -s), not Darwin -- ONEBIT_LLAMA_METAL_DL refuses off Apple, so there is nothing here to smoke"
    echo "metal-smoke: refusing to run the remaining arms on a host that cannot build Metal" >&2
    exit 1
fi
pass "arm 1a: Darwin ($(sw_vers -productVersion 2>/dev/null || echo 'version unknown'))"
if xcrun -f metal >/dev/null 2>&1; then
    pass "arm 1b: the Metal toolchain is present ($(xcrun -f metal))"
else
    fail "arm 1b: no 'metal' compiler -- on Xcode 16.3+ run: xcodebuild -downloadComponent MetalToolchain (688 MB); on older Xcode install the full Xcode app and xcode-select it (the Command Line Tools alone lack the metal compiler). Without it the configure fails, which cost a rented hour on 2026-09-23)"
fi

echo "metal-smoke: revision=$(git rev-parse HEAD 2>/dev/null || echo unknown) arch=$(uname -m) chip=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
[ "$fails" -eq 0 ] || exit 1

# --- arm 2: configure through the engine's own option ---
# The option is the one place that decides GGML_METAL/GGML_BACKEND_DL/GGML_NATIVE for
# route 5, and it REFUSES on a host that cannot build Metal -- so a successful
# configure here is also the check that this host is what it claims.
if cmake -B "$build" -DCMAKE_BUILD_TYPE=Release -DONEBIT_LLAMA_METAL_DL=ON -DONEBIT_LLAMA_INPROC=ON >"$build.configure.log" 2>&1; then
    pass "arm 2: configure accepted -DONEBIT_LLAMA_METAL_DL=ON (log: $build.configure.log)"
else
    fail "arm 2: configure refused (log: $build.configure.log, tail follows)"
    tail -20 "$build.configure.log" >&2 || true
    exit 1
fi

# --- arm 3: build, then the module must exist ---
if cmake --build "$build" -j"$(sysctl -n hw.ncpu 2>/dev/null || echo 8)" >"$build.build.log" 2>&1; then
    pass "arm 3a: build completed (log: $build.build.log)"
else
    fail "arm 3a: build failed (log: $build.build.log, tail follows)"
    tail -30 "$build.build.log" >&2 || true
    exit 1
fi
bin=""
for candidate in "$build"/1bit "$build"/*/1bit; do
    if [ -f "$candidate" ] && [ -x "$candidate" ]; then bin=$candidate; break; fi
done
if [ -z "$bin" ] || [ ! -x "$bin" ]; then
    fail "arm 4: no executable 1bit under $build"
    exit 1
fi
# Match app/serve.cpp's lookup order. CMake MODULE on Darwin can be a
# Mach-O bundle named .so, even though a shared library ends in .dylib.
mod=$(dirname "$bin")/libggml-metal.dylib
if [ ! -e "$mod" ]; then mod=$(dirname "$bin")/libggml-metal.so; fi
if [ -f "$mod" ]; then
    mod_bytes=$(wc -c < "$mod" 2>/dev/null | tr -d " ")   # portable: BSD stat -f%z and GNU stat -c%s disagree
    # A 0-byte file named libggml-metal.dylib is not a module, and `find` finds it just
    # as happily as a real one. Size, then the Mach-O magic, then the name.
    if [ "${mod_bytes:-0}" -le 0 ]; then
        fail "arm 3b: $mod exists but is empty -- an empty file satisfies 'the dylib is there' and nothing else"
    elif file "$mod" 2>/dev/null | grep -qi 'Mach-O'; then
        pass "arm 3b: module $mod ($mod_bytes bytes, Mach-O)"
    else
        fail "arm 3b: $mod is not a Mach-O module (file: $(file -b "$mod" 2>/dev/null || echo 'file(1) missing'))"
    fi
else
    fail "arm 3b: missing libggml-metal.dylib or libggml-metal.so beside $bin"
fi

# --- arm 4: the binary must NOT carry Metal ---
if ! otool -L "$bin" > "$build.otool.log" 2>&1; then
    # otool failing (not a Mach-O executable, or the file is a shell script a stub
    # harness put there) used to fall through to the pass branch, because a grep that
    # matches nothing in an error message looks exactly like "no Metal linked".
    fail "arm 4: otool could not read $bin, so 'does not link Metal' is unproven (log: $build.otool.log)"
elif grep -qi 'libggml.metal\|ggml-metal\|Metal\.framework' "$build.otool.log"; then
    fail "arm 4: $bin links Metal -- the module claim is false"
    grep -i metal "$build.otool.log" >&2 || true
else
    pass "arm 4: $bin does not link Metal (it is a module beside it)"
fi

[ "$fails" -eq 0 ] || exit 1

# --- arm 5: the module LOADS, then the route uses it ---
# Two different claims, and the first is the one that matters (owner, 12-22): a route
# line is a decision, while `available.metal` in /v1/route is the module itself being
# asked -- it is computed by loading ggml-metal and counting the devices it registered
# (engine#4375's split: "file present" vs "device registered"). A build can route
# correctly and still have an unloadable module, so the load is asserted first and
# separately; only then does the route decision mean anything.
if [ -z "$model" ]; then
    skip "arm 5a: no --model given, so the module was not loaded -- /v1/route is the arm that proves ggml-metal LOADS"
    skip "arm 5b: and the route decision was not observed either"
else
    for tool in python3 curl; do
        command -v "$tool" >/dev/null || { fail "arm 5a: missing $tool"; exit 1; }
    done
    scratch=$(mktemp -d)
    stop_server() {
        if [ -n "${spid:-}" ]; then
            kill "$spid" 2>/dev/null || true
            for _ in {1..30}; do
                kill -0 "$spid" 2>/dev/null || break
                sleep 0.1
            done
            kill -KILL "$spid" 2>/dev/null || true
            wait "$spid" 2>/dev/null || true
            spid=""
        fi
    }
    trap 'stop_server; rm -rf "$scratch"' EXIT
    trap 'exit 130' INT TERM
    port=$(python3 -c 'import socket
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])')
    "$bin" serve -m "$model" --route-order metal,cpu --host 127.0.0.1 --port "$port" >"$scratch/serve.log" 2>&1 &
    spid=$!
    url="http://127.0.0.1:$port/v1"
    up=0
    a5_ok=0
    a5_refused=0
    deadline=$((SECONDS + 60))
    while [ "$SECONDS" -lt "$deadline" ] && kill -0 "$spid" 2>/dev/null; do
        if curl -q --noproxy '*' --max-time 2 -fsS "$url/route" >"$scratch/route.json" 2>/dev/null &&
           kill -0 "$spid" 2>/dev/null; then up=1; break; fi
        sleep 0.1
    done
    if [ "$up" = 1 ]; then
        pass "arm 5a-server: /v1/route answered on port $port"
        loaded=$(python3 - "$scratch/route.json" <<'PYEOF'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    av = d["available"]
    if not isinstance(av, dict):
        raise ValueError()
    if "metal" not in av:
        print("absent")
    elif av["metal"] is False:
        print("false")
    elif av["metal"] is not True:
        print("unreadable")
    elif d.get("requested") != "metal,cpu" or d.get("kind") != "metal":
        print("disagree")
    else:
        print("true")
except (ValueError, TypeError, KeyError):
    print("unreadable")
PYEOF
)
        case "$loaded" in
            true)    a5_ok=1
                     pass "arm 5a: /v1/route says metal is AVAILABLE -- ggml-metal loaded and registered a device" ;;
            disagree) fail "arm 5a: live metal,cpu order did not choose metal" ;;
            false)   fail "arm 5a: $mod exists but registered no Metal device" ;;
            absent)  a5_refused=1
                     refuse "arm 5a: /v1/route has no 'metal' key at all -- the route map was built without it (a stale 1bit binary, older than #4414); arm 5a cannot read availability here" ;;
            *)       fail "arm 5a: /v1/route was unreadable -- cannot tell whether the module loaded" ;;
        esac
    else
        fail "arm 5a: /v1/route never answered (server log tail follows)"
        tail -20 "$scratch/serve.log" >&2 || true
    fi
    live=invalid
    if [ "${a5_ok:-0}" = 1 ] &&
       curl -q --noproxy '*' --max-time 3 -fsS "$url/models" >"$scratch/models.json" &&
       kill -0 "$spid" 2>/dev/null; then
        live=$(python3 -c '
import json, sys
try:
    rows = json.load(sys.stdin)["data"]
    device = rows[0]["device"] if isinstance(rows, list) and len(rows) == 1 else None
    print(device if device in ("cpu", "metal") else "invalid")
except (ValueError, TypeError, KeyError):
    print("invalid")
' <"$scratch/models.json")
    fi
    stop_server

    # ... and only now the decision: with metal available it must outrank cpu in the order.
    if [ "${a5_refused:-0}" = 1 ]; then
        refuse "arm 5b: not observed -- arm 5a refused (no 'metal' key in the route map), so any route decision would be about a fact this binary cannot answer"
    elif [ "${a5_ok:-0}" != 1 ]; then
        # arm 5a failed or could not read available.metal: a route line here is a skip
        # decision about a device that is not there, and every such skip message names
        # "metal" -- do not let `grep -qi metal` read that as "the route took metal".
        fail "arm 5b: not observed -- arm 5a did not answer true, so a route decision would be about a device that is not there"
    elif "$bin" serve -m "$model" --route-order metal,cpu --print-backend >"$scratch/plan.json" 2>"$scratch/decision.log"; then
        # Keep argv and environment values out of the evidence block.
        # The route picker and the launch plan are separate. Until P5 has a
        # launch branch, route_device_name(Metal) is empty and serve plans CPU.
        if ! awk '/^1bit serve: route order / { n++; if ($5 == "metal,cpu" && $6 == "->" && $7 == "metal") ok++ }
                  END { exit !(n == 1 && ok == 1) }' "$scratch/decision.log"; then
            fail "arm 5b: the route did not take metal although /v1/route claimed it available"
        else
            device=$(python3 -c '
import json, sys
try:
    plan = json.load(sys.stdin)
    device = plan.get("device") if isinstance(plan, dict) else None
    print(device if device in ("metal", "cpu") else "invalid")
except ValueError:
    print("invalid")
' <"$scratch/plan.json")
            echo "metal-smoke: selected=metal planned=$device reported=$live"
            case "$device/$live" in
                metal/metal) pass "arm 5b: plan and /v1/models report metal" ;;
                cpu/cpu) refuse "arm 5b: the route selected metal but the launch plan uses cpu (engine#3883 P5)" ;;
                *)     fail "arm 5b: invalid or conflicting launch plan and /v1/models device" ;;
            esac
        fi
    else
        tail -3 "$scratch/decision.log" >&2
        fail "arm 5b: 'serve --print-backend' exited non-zero"
    fi
    # arm 5c (review on #4995): the in-process metal surface takes --model/--ctx/--alias/--reasoning-budget only.
    # An explicit --device metal must REFUSE a projector by name, and the earned `auto -> metal` switch must keep
    # such a launch on the CPU -- never a metal plan that silently serves text-only.
    if [ "${a5_ok:-0}" = 1 ]; then
        if "$bin" serve -m "$model" --device metal --mmproj "$model" --print-backend >/dev/null 2>"$scratch/5c.log"; then
            fail "arm 5c: --device metal --mmproj was accepted (the surface would drop the projector)"
        elif grep -q -- '--device metal does not take --mmproj' "$scratch/5c.log"; then
            pass "arm 5c: --device metal refuses --mmproj by name"
        else
            fail "arm 5c: --device metal --mmproj failed, but not with the refusal"
        fi
        "$bin" serve -m "$model" --mmproj "$model" --print-backend >"$scratch/5c.json" 2>"$scratch/5c.log" || true
        if grep -q '"device":"metal"' "$scratch/5c.json"; then
            fail "arm 5c: --device auto with --mmproj planned metal (the projector would be dropped)"
        elif grep -q 'device auto stays cpu: --mmproj' "$scratch/5c.log"; then
            pass "arm 5c: --device auto with --mmproj stays on the CPU and says why"
        else
            fail "arm 5c: --device auto with --mmproj planned neither metal nor the stated CPU fallback"
        fi
    fi
fi
echo
echo "metal-smoke: $fails failure(s), $skips skipped, $refuses refused"
if [ "$fails" -ne 0 ]; then
    exit 1
fi
if [ "$skips" -ne 0 ] || [ "$refuses" -ne 0 ]; then
    # Exit 2, not 0: this run did not prove what the header promises. engine#2876's
    # convention for "the check could not look" -- and the reason #4472 exists at all.
    if [ "$refuses" -ne 0 ]; then
        echo "metal-smoke: INCOMPLETE -- $refuses arm(s) REFUSED: see the arm diagnostics above"
    fi
    if [ "$skips" -ne 0 ]; then
        echo "metal-smoke: INCOMPLETE -- $skips arm(s) skipped, so the module's load was not proven; pass --model to run arms 5a/5b"
    fi
    exit 2
fi
echo "metal-smoke: ok -- quote arms 1-5 with the macOS version and the module's size on #3883; nothing here is a tok/s or agreement row, and route 5 stays OFF until those exist"
