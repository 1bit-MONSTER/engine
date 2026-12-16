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
# fork_ctest_known_fail.sh -- run the fork's own ctest suite against the known-failure baseline.
#
# engine#2761: 15 of the fork's 112 tests fail at the fork the tree pins (52dda9bc), 13 of them
# serially, and nothing in CI ran the suite -- so the fleet was green while it was red. Turning the
# suite on naively fails the job on arrival, so the failures we have are written down in
# tools/ci/ctest_known_fail.txt and a NEW one fails this row.
#
# It is OPT-IN (engine#2848 review). A row registered in CMakeLists runs inside every `ctest` on
# every box, and this one needs a fork build tree, a submodule at the pin and then 112 tests: on a
# lane box whose $HOME/.cache/hrx-build/bench exists, a plain `ctest` either went red on a stale
# submodule (the normal state of a worktree that has not run `git submodule update`) or quietly
# started a nested `ctest -j 4` over the fork's suite, which is CPU work that belongs under
# ~/lb/thermal-run.sh rather than inside someone's test run. Set ONEBIT_FORK_CTEST=1 to run it.
#
# Two things this row refuses to do:
#
#   * It does not run when the ratchet tool is absent. The tool lands separately (engine#2825); until
#     it is on the branch this row SKIPS with 77 rather than failing for a missing file. A row that
#     red-lights every PR because its own dependency has not merged yet is worse than no row.
#
#   * It does not trust the build tree it finds. "$HRX_BUILD/hrx/llama" is reused across runs, so a
#     configure done against an older llama.cpp submodule keeps its include paths -- which is exactly
#     how the first attempt died on `ggml-backend-impl.h: file not found` while that header existed at
#     the pinned sha. The pinned submodule is verified before the suite is believed.
#
#   * It does not count a row that never touched a device (engine#2912). The fork's HRX rows print
#     "test skipped: no device available" when the GPU is absent, busy or mid-reset, and ctest calls
#     most of them Failed -- so against the baseline they read as known failures (a green row over
#     nothing) or as new ones (a regression nobody made). The ratchet is handed ctest's per-row
#     outputs and reports those rows in their own column. The suite's subject is the hardware, so
#     that is a FAILURE of this row; a box that is allowed to have no device says so with
#     ONEBIT_FORK_CTEST_NO_DEVICE=skip and gets 77 instead. A new failure still exits 1 either way.
#
# Exit: 0 no new failure and every row that needs a device had one, 1 a failure the baseline does not
# name or a row that did not run on a device, 2 cannot tell, 77 not applicable (or, with
# ONEBIT_FORK_CTEST_NO_DEVICE=skip, rows that did not run on a device).
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
HRX_BUILD="${HRX_BUILD:-$HOME/.cache/hrx-build/bench}"
FORK="$HRX_BUILD/hrx/llama"

# Not applicable beats failed: say which, on stdout, so the skip is legible in the ctest log.
skip() { echo "fork_ctest_known_fail: SKIP -- $*"; exit 77; }

[ "${ONEBIT_FORK_CTEST:-0}" = 1 ] || skip "opt-in: set ONEBIT_FORK_CTEST=1 to run the fork's suite (a fork build tree plus 112 tests)"

# engine#3000, 2026-11-20: THIS SCRIPT MUST REFUSE TO RUN INSIDE ITSELF. The row it is registered as can live in a
# ctest tree that this script then ctests, so a caller that exports ONEBIT_FORK_CTEST=1 hands the opt-in to the inner
# ctest as well, and the row re-enters without end -- measured on strixhalo that evening: ~36,600 ctest/sh/tee
# processes, swap exhausted, load average 500, first OOM at 17:35:52Z, and the box was force-rebooted. A depth marker
# is the guard: the second entry refuses (rc 2, "cannot tell"), which is visible in the row's output instead of silent.
if [ -n "${ONEBIT_FORK_CTEST_DEPTH:-}" ]; then
    echo "fork_ctest_known_fail: REFUSED: already running inside itself (ONEBIT_FORK_CTEST_DEPTH=$ONEBIT_FORK_CTEST_DEPTH)." >&2
    echo "  A ctest row whose script runs ctest over a tree holding the same row re-enters without end (engine#3000: 36,600 processes, swap exhausted, force-reboot)." >&2
    exit 2
fi
export ONEBIT_FORK_CTEST_DEPTH=1

NO_DEVICE="${ONEBIT_FORK_CTEST_NO_DEVICE:-fail}"
case "$NO_DEVICE" in
    fail|skip) : ;;
    *) echo "fork_ctest_known_fail: ONEBIT_FORK_CTEST_NO_DEVICE must be 'fail' or 'skip' (got '$NO_DEVICE')" >&2; exit 2 ;;
esac

[ -f "$ROOT/tools/ci/ctest_known_fail.py" ] || skip "tools/ci/ctest_known_fail.py is not on this tree (engine#2825 lands it)"
[ -d "$FORK" ] || skip "no fork build tree at $FORK"

# Which baseline: the DYNAMIC-BACKEND tree (ONEBIT_HRX=ON + the default ONEBIT_LLAMA_HRX_DL=ON, the shipped shape
# since #4356) has its own list, tools/ci/ctest_known_fail_dl.txt, because under GGML_BACKEND_DL=ON ggml-cpu is a
# module -- the fork's tests that assume a statically linked CPU backend fail there in their own way (the four
# static-CPU rows triaged in that file, BACKLOG 12-16 / #4575 review). The static tree (GGML_BACKEND_DL=OFF) keeps
# tools/ci/ctest_known_fail.txt. The build tree's own CMakeCache says which it is.
BASELINE="tools/ci/ctest_known_fail.txt"
if grep -q '^GGML_BACKEND_DL:BOOL=ON' "$FORK/CMakeCache.txt" 2>/dev/null; then
    BASELINE="tools/ci/ctest_known_fail_dl.txt"
fi
[ -f "$ROOT/$BASELINE" ] || skip "$BASELINE is not on this tree"
echo "fork_ctest_known_fail: baseline $BASELINE"

cd "$FORK"

# WHERE THIS CTEST DIRECTORY CAME FROM (engine#3000). The depth marker below catches a nested run once it starts; this
# refuses the misconfiguration that causes it. `ctest` here runs every row the tree registers, and an ENGINE build tree
# registers this very row -- so the ctest directory has to be the FORK's build. CMakeCache.txt records the source it was
# configured from, and an engine source there is exactly the case that re-entered ~36,600 processes on 2026-11-20.
_CACHE="$FORK/CMakeCache.txt"
if [ -f "$_CACHE" ]; then
    _HOME_DIR=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$_CACHE" | head -n 1)
    case "${_HOME_DIR:-}" in
        */third_party/llama.cpp|*/third_party/llama.cpp/) : ;;   # the fork's own build: correct
        "") skip "no CMAKE_HOME_DIRECTORY in $_CACHE, so which source this ctest directory came from is unknowable" ;;
        *)
            echo "fork_ctest_known_fail: cannot tell: $FORK was configured from $_HOME_DIR, which is not a fork source." >&2
            echo "  Its ctest registers this same row, so running it nests (engine#3000). Point HRX_BUILD at the tree" >&2
            echo "  cmake/hrx.cmake builds ($HRX_BUILD/hrx/llama), not at the engine build directory." >&2
            exit 2 ;;
    esac
fi

# The submodule this tree was configured against, and the submodule that is actually checked out.
WANT=$(cd "$ROOT" && git ls-tree HEAD third_party/llama.cpp 2>/dev/null | awk '{print $3}' || true)
[ -n "$WANT" ] || skip "no git tree at $ROOT, so the pinned submodule cannot be read (an exported source tree)"
GOT=$(cd "$ROOT/third_party/llama.cpp" 2>/dev/null && git rev-parse HEAD 2>/dev/null || echo none)
if [ "$GOT" = none ]; then
    echo "fork_ctest_known_fail: cannot tell: third_party/llama.cpp is not checked out" >&2
    exit 2
fi
if [ "$WANT" != "$GOT" ]; then
    echo "fork_ctest_known_fail: cannot tell: the llama.cpp submodule is at $GOT, the tree pins $WANT" >&2
    echo "  a build tree configured against a different submodule keeps stale include paths; reconfigure" >&2
    exit 2
fi

# THE SOURCE TREE IS NOT THE TREE THAT RUNS. The guard above compares ROOT's gitlink with ROOT's submodule, and
# then this script runs `ctest` in $FORK, which is a COPY under $HRX_BUILD. A source tree aligned to the pin
# therefore satisfies that guard while the build tree stays whatever it was configured from -- and its
# failures are then reported as this pin's. Measured on 2026-11-20: with ROOT's submodule at 8d26add2c and
# $HRX_BUILD a different-pin copy, this row answered "11 NEW failure(s)" and "11 now passing", none of which
# was about the pinned source. So ask the BUILD tree where it came from, using the stamp bench_stamp.py
# writes (engine#2882), and refuse to compare when it cannot say.
STAMP="$HRX_BUILD/bench-stamp.txt"
if [ ! -f "$STAMP" ]; then
    echo "fork_ctest_known_fail: cannot tell: $STAMP is absent, so this build tree does not record which source it was built from" >&2
    echo "  a tree configured against another llama.cpp keeps stale include paths, and its failures are not this pin's" >&2
    echo "  stamp it with: tools/ci/bench_stamp.py write --tree $HRX_BUILD --root $ROOT" >&2
    exit 2
fi
STAMPED=$(sed -n 's/^llama_cpp=//p' "$STAMP" 2> /dev/null | head -1)
# The comparison below treats the stamp's value as a PREFIX of the pin, because bench_stamp.py writes a `--short=12`
# revision while the pin is a full one. That makes the length load-bearing: `llama_cpp=8` is a prefix of a pin
# beginning `8d26add2c…` and satisfied the guard on 2026-11-20 -- the row answered "18 known failure(s), no new ones"
# about a build tree nobody could identify, which is the same green tick over nothing this guard was added to stop.
# A stamp that cannot name a revision is not provenance.
if [ "${#STAMPED}" -lt 7 ]; then
    echo "fork_ctest_known_fail: cannot tell: the build tree's stamp names llama_cpp='${STAMPED}', shorter than a git short sha (7); bench_stamp.py writes 12" >&2
    exit 2
fi
case "$WANT" in
    "${STAMPED:-none}"*) : ;;          # the stamp records a short sha; the pin is a full one
    *)
        echo "fork_ctest_known_fail: cannot tell: the build tree's stamp says llama_cpp=${STAMPED:-<missing>}, the tree pins $WANT" >&2
        echo "  the suite would be run against a different fork than the one this tree pins" >&2
        exit 2 ;;
esac


# tee, because the ratchet reads a log and ctest does not write one by itself. `|| true` is
# load-bearing: under `set -e` a non-zero ctest ends the script HERE, before the ratchet runs, and
# every known failure would then fail the row -- the one thing the baseline exists to prevent.
#
# ctest keeps each row's output in Testing/Temporary/LastTest.log until the next run rewrites it, and that
# file is how the ratchet tells "did not run on a device" from "failed" (engine#2912). It is removed first:
# a ctest that dies before writing it must not be judged by the previous run's outputs.
OUTPUTS=Testing/Temporary/LastTest.log
rm -f "$OUTPUTS"
# engine#3000: test-testing-suite-skip is excluded for the same reason as the three above -- it cannot run where it
# runs in CI. It PRINTS "test skipped: no device available" (it is the arm that pins that convention), the ratchet
# reads that as "did not run on a device", and the default policy is to fail that -- correctly on a box with a GPU,
# impossible in a job that has none. The first run of this row in hrx-build surfaced it: `1 row(s) did not run on a
# device`, on a runner whose every other device row is excluded or baselined. Excluding it keeps the ratchet's real
# verdict (113 rows, 0 new) instead of converting the whole row to a 77 via ONEBIT_FORK_CTEST_NO_DEVICE=skip.
# The inner ctest runs WITHOUT the opt-in (so a tree that does contain this row skips it instead of re-entering) and
# under an outer `timeout` (a wedged suite must not outlive the row). ONEBIT_FORK_CTEST_DEPTH stays exported: if some
# other path reaches this script again, it refuses with rc 2 rather than recursing.
# engine#4083: --output-on-failure, because a ratchet that says "NEW failure" without the row's own output is a
# dead end -- the arch test failed in hrx_build run 48951932416 after 125.88 s and the log said only that it was new,
# so the honest entry in ctest_known_fail.txt had to read "the cause is not measured". ctest prints a test's output only
# when asked, and this pipe was swallowing it.
env -u ONEBIT_FORK_CTEST timeout 1500 ctest -j 4 --timeout 600 --output-on-failure \
    -E '^(hrx-ops-test|test-hrx-ops|test-hrx-ops-loom|test-testing-suite-skip)$' 2>&1 | tee ctest.log || true

# The ratchet's verdict is still its own exit code (and its own summary lines: the caller greps them). This only makes
# the evidence reachable in the job log when it is not zero, so the NEXT person to see a red row does not have to
# re-derive the failure from scratch -- which is what cost this one two wrong explanations.
rc=0
python3 "$ROOT/tools/ci/ctest_known_fail.py" --log ctest.log --root "$ROOT" \
    --outputs "$OUTPUTS" --no-device "$NO_DEVICE" --baseline "$BASELINE" || rc=$?
if [ "$rc" != 0 ]; then
    # NOT `tail`: --output-on-failure prints each failing row's block inline, at its position in the log, so an early
    # failure sits in the part a tail drops (measured on a 121-row run: marker at line 4 of 253, absent from the last
    # 200). Take the failing rows wherever they are -- 25 lines each is one row's output plus the separator.
    echo "=== the failing rows, with their own output (engine#4083) ==="
    grep -A25 -- '\*\*\*Failed' ctest.log | head -n 200
fi
exit "$rc"
