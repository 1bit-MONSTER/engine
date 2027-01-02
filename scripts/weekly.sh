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
# weekly.sh <workdir> [stage ...]
#
# The Sunday release (docs/releases.md). Every upstream the engine pins moves during the week
# through the bump-* PRs, and Lemonade ships on Fridays. On Sunday, on Strix Halo:
#   bumps    verifies each open bump-* PR here, merged onto main, and merges the ones that
#            pass; the rest stay open and the release lists them
#   build    main at the merged pins, with every backend this machine builds
#   test     ctest, including the serve end-to-end tests on a small GGUF
#   package  the engine, folded into the Lemonade + onebit package, and 1bit OS
#   release  what moved upstream since the last release (tools/weekly_changes.py); WEEKLY_PUBLISH=1 publishes it
#            as the GitHub release v<ISO year>.<ISO week> with the packages, and without that variable it does
#            the notes and checksums and then refuses to publish
# No stage: all of them, in that order. WEEKLY_DRY_RUN=1 merges and publishes nothing.
# WEEKLY_REF (default main) is what build checks out; bumps always works on main.
# WEEKLY_JOBS (default 4, what ~/lb/thermal-run.sh allows on Strix Halo) caps build parallelism; heavy steps wait for WEEKLY_MIN_FREE_GB (16).
# Needs gh (logged in, allowed to merge on the engine, and able to read the private repositories
# config/npu-runtime.config and config/gpu-kernels.config pin), the pinned HRX toolchain (preflight
# fetches it with scripts/fetch-rocm-sdk.sh at the pin in config/hrx-toolchain.config, so a build
# needs nothing outside this repository), and
# what the build scripts each list; preflight (at the end) checks the toolchain, hipcc, patchelf and the kernel image.
set -euo pipefail

# usage(): the header comment as prose, anchored on the comment block rather than a line range -- two of these ranges had
# drifted past the end of their header and printed code to whoever asked for help (engine#2129).
usage() { awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "$0"; }

[ $# -ge 1 ] || { usage; exit 2; }
W=$(mkdir -p "$1" && cd "$1" && pwd); shift
STAGES=${*:-bumps build test package release}
REPO=1bit-MONSTER/engine
SRC=$W/src BUILD=$W/build OUT=$W/out LOGS=$W/logs
GGUF=${ONEBIT_SERVE_TEST_GGUF:-$HOME/models/Qwen3-0.6B-Q4_K_M.gguf}
DRY=${WEEKLY_DRY_RUN:-0}
# the box is shared: a capped build leaves room for whatever else runs on Sunday
JOBS=${WEEKLY_JOBS:-4}
export CMAKE_BUILD_PARALLEL_LEVEL=$JOBS
# the submodules the packages are built from (laya only on its bump)
# (not xdna-driver: it pins the amdxdna kernel driver, which the release does not build)
SUBMODULES=(hrx-system llama.cpp lemonade tokenizers stable-diffusion.cpp)
# the pinned HRX toolchain preflight fetches (scripts/fetch-rocm-sdk.sh, engine#713); empty when
# the caller names its own with -DONEBIT_HRX_TOOLCHAIN in WEEKLY_CMAKE_ARGS
HRX_TOOLCHAIN=
mkdir -p "$LOGS"
# pack_missing_libs (package_checks); this script's own copy, so it works before build checks out $SRC
# shellcheck source=scripts/pack-elf.sh
. "$(cd "$(dirname "$0")" && pwd)/pack-elf.sh"
# shellcheck source=scripts/pack-check.sh
. "$(cd "$(dirname "$0")" && pwd)/pack-check.sh"   # build_path_strings, runtime_selfcontained
say() { echo "[$(date +%H:%M:%S)] $*"; }
trap 'say "FAILED at line $LINENO: $BASH_COMMAND (logs: $LOGS)"' ERR
# Heavy steps wait for room, and stop before the box runs out of memory (unified memory: GPU
# allocations count too); one the guard stopped is retried, and the builds pick up where they were.
MIN_GB=${WEEKLY_MIN_FREE_GB:-16}
room() {
    local i
    for i in $(seq 360); do
        [ "$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" -ge "$MIN_GB" ] && return 0
        [ "$i" = 1 ] && say "waiting for ${MIN_GB} GB of free memory"
        sleep 60
    done
    say "no ${MIN_GB} GB free in 6 hours"; return 1
}
guard() {
    local try
    local rc
    for try in $(seq 10); do
        room || return 1
        rc=0; "$SRC/scripts/mem-guard.sh" 4 "$@" || rc=$?
        [ "$rc" = 0 ] && return 0
        # mem-guard kills with SIGKILL (exit 137); any other status is the command's own failure,
        # which a retry cannot fix
        if [ "$rc" != 137 ]; then say "FAILED (exit $rc): $*"; return "$rc"; fi
        say "memory guard stopped it (try $try): $*"
    done
    return 1
}

# --- the tree -----------------------------------------------------------------------------
checkout() {  # checkout <ref> [pr number to merge on top]
    [ -d "$SRC/.git" ] || git clone -q "https://github.com/$REPO.git" "$SRC"
    git -C "$SRC" fetch -q origin "$1"
    git -C "$SRC" checkout -q -f --detach FETCH_HEAD   # the workspace is ours: a stray edit never blocks a run
    if [ -n "${2:-}" ]; then
        git -C "$SRC" fetch -q origin "pull/$2/head"
        git -C "$SRC" -c user.name=weekly -c user.email=weekly@1bit.gg merge -q --no-edit FETCH_HEAD
    fi
    local mods=("${SUBMODULES[@]/#/third_party/}") m
    for m in laya; do   # fetched only when that pin is what moves
        if [ -n "${2:-}" ] && ! git -C "$SRC" diff --quiet HEAD^1 HEAD -- "third_party/$m"; then
            mods+=("third_party/$m")
        fi
    done
    git -C "$SRC" submodule sync -q
    git -C "$SRC" submodule update -q --init --recursive --depth 1 -- "${mods[@]}" 2>/dev/null ||
        git -C "$SRC" submodule update -q --init --recursive -- "${mods[@]}"
}

pin() { git -C "$SRC" ls-tree HEAD "third_party/$1" | awk '{print $3}'; }

# the machine a held bump failed on, for the release notes: its name and its AMD GPU(s), from
# sysfs (scripts/gpu-targets.sh), e.g. "strixhalo (gfx1151)" or "ryzen (gfx1036, gfx1201)"
host_desc() {
    local g; g=$("$(cd "$(dirname "$0")" && pwd)/gpu-targets.sh" 2>/dev/null | paste -sd, - | sed 's/,/, /g')
    echo "$(hostname -s) (${g:-no AMD GPU})"
}

# --- build / test -------------------------------------------------------------------------
build() {
    # engine#2129: what this builds is $SRC, whose submodules `checkout` has just updated, and a build compiles whatever
    # those work trees hold. This cannot live in preflight(): preflight runs before $SRC exists, so the check would find
    # no file to run, skip, and report success -- a check that inspects nothing and says it passed. Here it is the tree
    # that is about to be compiled, and the run stops before the first compile instead of after it.
    preflight_submodules "$SRC/tools/ci/submodule_pin_check.py" "$SRC" || return 1
    # the private components compiled in (docs/releases.md, "Private components"): the NPU runtime
    # (into 1bit) and the HIP kernels (into the HRX llama.cpp), each a checkout at the commit its
    # config/*.config pins; the build stops here when one cannot be fetched at that commit
    local npurt
    npurt=$("$SRC/scripts/fetch-private.sh" "$SRC/config/npu-runtime.config" "$W/npu-runtime" 2> "$LOGS/private.log") ||
        { cat "$LOGS/private.log"; return 1; }
    "$SRC/scripts/fetch-private.sh" "$SRC/config/gpu-kernels.config" "$W/gpu-kernels" > /dev/null 2>> "$LOGS/private.log" ||
        { cat "$LOGS/private.log"; return 1; }
    say "engine $(git -C "$SRC" rev-parse --short HEAD), NPU runtime $(git -C "$W/npu-runtime" rev-parse --short HEAD), HIP kernels $(git -C "$W/gpu-kernels" rev-parse --short HEAD)"
    local extra=()
    [ -d "$HOME/models/laya-pinned" ] && extra+=(-DONEBIT_LAYA_ROOT="$HOME/models/laya-pinned")
    # shellcheck disable=SC2206
    extra+=(${WEEKLY_CMAKE_ARGS:-})
    # the pinned HRX toolchain preflight fetched (engine#713), unless the caller named another
    case " ${WEEKLY_CMAKE_ARGS:-} " in
        *ONEBIT_HRX_TOOLCHAIN=*) ;;
        *) [ -n "$HRX_TOOLCHAIN" ] && extra+=(-DONEBIT_HRX_TOOLCHAIN="$HRX_TOOLCHAIN") ;;
    esac
    # The NPU kernels (docs/releases.md, "The NPU engine"): sealed, packed beside 1bit in
    # npu/kernels. On by default (the npu gate phase passed on Strix Halo; WEEKLY_NPU_KERNELS=0
    # builds a package without them). The private checkout does the work through its one entry
    # point (key install, sealing, the per-commit kernel cache); this script names nothing in it.
    # ONEBIT_NPU_RELEASE makes the built 1bit load sealed kernels only.
    if [ "${WEEKLY_NPU_KERNELS:-1}" = 1 ]; then
        "$SRC/scripts/fetch-private.sh" "$SRC/config/npu-kernels.config" "$W/npu-kernels" > /dev/null 2>> "$LOGS/private.log" ||
            { cat "$LOGS/private.log"; return 1; }
        # The signing key must be the release key pinned in config/npu-release-key.config (release-v3 since 2026-12-06;
        # npu-v2's secret is lost and it is retired): refuse a key dir whose public key is another, before anything is
        # built or signed with it. Only the PUBLIC half is read here.
        _kd=${ONEBIT_NPU_KEY_DIR:-$HOME/.config/1bit-npu-key}
        _kid=$(sed -n 's/^key_id=//p' "$SRC/config/npu-release-key.config"); _kpub=$(sed -n 's/^pub=//p' "$SRC/config/npu-release-key.config")
        _have=$(od -An -tx1 -v "$_kd/npu.pub" 2>/dev/null | tr -d ' \n')
        [ "$_have" = "$_kpub" ] || { echo "FAIL $_kd/npu.pub is not the release key $_kid (${_kpub:0:16}...): refusing to sign NPU sets with it"; return 1; }
        export ONEBIT_NPU_KEY_ID=${ONEBIT_NPU_KEY_ID:-$_kid}
        guard "$W/npu-kernels/addons/release-kernels.sh" "$BUILD/npu/kernels" "$_kd" \
            > "$LOGS/npu-kernels.log" 2>&1 || { tail -n 5 "$LOGS/npu-kernels.log"; return 1; }
        # engine#3863: every Q4NX shape the release set list names must be in the payload with a signed
        # manifest; a local/prebuilt payload that omits one (the v2026.50 1.7B loss) stops the build here.
        python3 "$SRC/tools/q4nx_coverage.py" --kernels "$BUILD/npu/kernels" \
            --release-sets "$SRC/config/npu-release-sets.config" >> "$LOGS/npu-kernels.log" 2>&1 ||
            { tail -n 5 "$LOGS/npu-kernels.log"; return 1; }
        extra+=(-DONEBIT_NPU_PRIVATE="$W/npu-kernels" -DONEBIT_NPU_RELEASE=ON)
        say "NPU kernels $(git -C "$W/npu-kernels" rev-parse --short HEAD): $(ls "$BUILD/npu/kernels" | wc -l) sealed sets"
    fi
    # engine#4980: the release carries the ggml-vulkan MODULE beside 1bit (ONEBIT_LLAMA_VULKAN_DL), so an Intel Arc box gets
    # the Vulkan route #4991 earned with no extra install. It is a module, not a link: 1bit loads it from beside itself and
    # an AMD box keeps Loom/HRX first (a Radeon Vulkan device is not earned). Same build as the HRX DL one: both already
    # need GGML_BACKEND_DL ON and GGML_NATIVE OFF, so this adds a module and changes nothing else. The drop never carries
    # libvulkan itself: the loader and the ICD are the distribution's (libvulkan1 / mesa-vulkan-drivers, package deps).
    # DwarfStar (--device ds4) is out of the tree entirely since 2026-11-02 (owner 2026-11-01): ONEBIT_DS4 is
    # gone from CMakeLists, and passing it is a configure error rather than a silently ignored option.
    cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DONEBIT_HRX=ON -DONEBIT_GPU_PRIVATE="$W/gpu-kernels" \
        -DONEBIT_HF_TOKENIZERS=ON \
        -DONEBIT_NPU=ON -DONEBIT_NPU_RUNTIME=own -DONEBIT_NPU_RT_DIR="$npurt" -DONEBIT_PYXRT=ON \
        -DONEBIT_LLAMA_VULKAN_DL=ON \
        -DONEBIT_SERVE_TEST_GGUF="$GGUF" "${extra[@]}" > "$LOGS/configure.log" 2>&1
    guard cmake --build "$BUILD" > "$LOGS/build.log" 2>&1
}

run_tests() {
    say "ctest"
    ctest --test-dir "$BUILD" --output-on-failure > "$LOGS/ctest.log" 2>&1
}

# every pin a PR moves must be on the branch .gitmodules says that submodule tracks: a shallow
# clone of that branch cannot fetch a commit off it, and GitHub may drop an unreferenced one
pins_on_branch() {
    local path url branch sha repo status bad=0
    while read -r path; do
        branch=$(git config -f "$SRC/.gitmodules" --get "submodule.$path.branch" || true)
        [ -n "$branch" ] || continue
        url=$(git config -f "$SRC/.gitmodules" --get "submodule.$path.url")
        sha=$(git -C "$SRC" ls-tree HEAD "$path" | awk '{print $3}')
        repo=${url#https://github.com/}; repo=${repo%.git}
        status=$(gh api "repos/$repo/compare/$sha...$branch" --jq .status 2>/dev/null || echo unknown)
        case "$status" in
            identical|ahead) echo "ok   $path ${sha:0:12} is on $repo $branch" ;;
            *) echo "FAIL $path ${sha:0:12} is not on $repo $branch ($status)"; bad=1 ;;
        esac
    done < <(git -C "$SRC" diff --name-only HEAD^1 HEAD -- third_party)
    return $bad
}

# a llama.cpp bump re-runs every model row registry/check_models.tsv lists for that backend
# (the architectures only our fork has, such as zaya, and the MoE and Qwen rows among them)
model_rows() {  # model_rows <hrx|npu>
    guard python3 "$SRC/tools/registry_check.py" "$BUILD/1bit" --models "$HOME/models" --only "$1" \
        > "$LOGS/models-$1.log" 2>&1 || return 1
    ! grep -q '^FAIL' "$LOGS/models-$1.log"
}

# the extra check a bump needs beyond build + ctest (docs/releases.md, "Bumps")
bump_check() {  # bump_check <branch>
    case "$1" in
        bump-hrx/*) model_rows hrx ;;
        bump-lemonade/*) lemonade_suite ;;
        bump-laya/*)
            "$SRC/scripts/fetch-laya.sh" "$W/laya" > "$LOGS/laya.log" 2>&1
            "$SRC/tests/laya_route_e2e.sh" "$BUILD/1bit" "$W/laya" >> "$LOGS/laya.log" 2>&1 ;;
        *) : ;;  # xdna (the kernel driver pin), tokenizers: covered by build + ctest
    esac
}

# Lemonade's own LLM suite through the onebit recipe, on HRX (docs/lemonade.md); lemond keeps its
# state in the workdir, not in the user's ~/.cache/lemonade and ~/.config/lemonade
lemonade_suite() {
    guard "$SRC/scripts/build-lemonade.sh" "$W/lemonade" > "$LOGS/lemonade-build.log" 2>&1
    local venv=$W/lemonade-venv
    [ -x "$venv/bin/python" ] || python3 -m venv "$venv"
    "$venv/bin/pip" -q install -r "$SRC/third_party/lemonade/test/requirements.txt"  # the suite's own list
    # the suite talks to a running lemond: ours, on a port of its own, with this build's 1bit
    local port=13399 pid rc=0
    mkdir -p "$W/lemonade-state/cache" "$W/lemonade-state/config"
    LEMONADE_ONEBIT_BIN="$BUILD/1bit" "$W/lemonade/bin/lemond" --port "$port" \
        "$W/lemonade-state/cache" "$W/lemonade-state/config" > "$LOGS/lemond.log" 2>&1 &
    pid=$!
    ( cd "$SRC/third_party/lemonade" &&
      PATH="$W/lemonade/bin:$BUILD:$PATH" LEMONADE_ONEBIT_BIN="$BUILD/1bit" LEMONADE_TEST_PORT="$port" \
      "$venv/bin/python" test/server_llm.py --wrapped-server onebit --backend hrx ) > "$LOGS/lemonade-suite.log" 2>&1 || rc=$?
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null || true
    return $rc
}

# --- stages -------------------------------------------------------------------------------
# The CI wait for one bump PR. `gh pr checks --watch` returns only when every check has finished, and a
# check that stays queued never finishes: with coder-llm off (the owner, 2026-10-30) its pr_agent check
# can sit queued for ever, and the Sunday release would wait on a review bot instead of on CI. So poll,
# and decide per check: a failed one fails the bump as before; a queued one whose name matches
# $WEEKLY_QUEUED_OK (default pr_agent) is not waited for; the whole wait is bounded by
# $WEEKLY_CHECKS_TIMEOUT (default 2700 s), so a stuck CI holds the bump and never the release.
checks_green() {  # <pr number>
    local pr=$1 end=$((SECONDS + ${WEEKLY_CHECKS_TIMEOUT:-2700})) verdict
    local ign=${WEEKLY_QUEUED_OK:-pr_agent}
    while :; do
        # "ok", "fail <names>" or "pending <names>" from the bucket GitHub itself assigns
        verdict=$(gh pr checks "$pr" -R "$REPO" --json name,bucket 2>/dev/null | python3 -c '
import json, re, sys
ign = re.compile(sys.argv[1])
rows = json.load(sys.stdin)
fail = [r["name"] for r in rows if r.get("bucket") in ("fail", "cancel")]  # a cancelled run is not a pass
wait = [r["name"] for r in rows if r.get("bucket") == "pending" and not ign.search(r["name"])]
print("fail " + ", ".join(fail) if fail else "pending " + ", ".join(wait) if wait else "ok")' \
            "$ign" 2>/dev/null) || verdict=pending
        printf '%s %s\n' "$(date +%H:%M:%S)" "$verdict" >> "$LOGS/bump-$pr-checks.log"
        case $verdict in
            ok) return 0 ;;
            fail*) say "  checks failed: ${verdict#fail }"; return 1 ;;
        esac
        if [ "$SECONDS" -ge "$end" ]; then
            say "  checks still ${verdict#pending } after ${WEEKLY_CHECKS_TIMEOUT:-2700}s"
            return 1
        fi
        sleep 30
    done
}

stage_bumps() {
    local list=() n branch title log
    mapfile -t list < <(gh pr list -R "$REPO" --state open --limit 50 --json number,headRefName \
        --jq '.[] | select(.headRefName | startswith("bump-")) | "\(.number) \(.headRefName)"' | sort -n)
    echo "[]" > "$W/bumps.json"
    for entry in "${list[@]}"; do
        n=${entry%% *} branch=${entry#* }
        title=$(gh pr view "$n" -R "$REPO" --json title --jq .title)
        log=$LOGS/bump-$n.log
        say "bump #$n $branch"
        local result=merged why="" rc
        # a subshell outside any condition, so that set -e holds inside it
        set +e
        ( set -e
          echo checkout > "$W/.step"; checkout main "$n"
          echo "the pins' branches" > "$W/.step"; pins_on_branch > "$LOGS/pins.log" 2>&1
          echo build > "$W/.step"; build
          echo ctest > "$W/.step"; run_tests
          echo "the $branch check" > "$W/.step"; bump_check "$branch" ) > "$log" 2>&1
        rc=$?; set -e
        if [ $rc -ne 0 ]; then
            # the step that failed, and the last lines of the log it wrote (the newest besides ours)
            # `| head -1` would kill the pipeline under pipefail once there are two logs; take the
            # first line of what ls printed instead
            local last; last=$(ls -t "$LOGS"/*.log | grep -v "/bump-"); last=${last%%$'\n'*}
            result=held why="failed at $(cat "$W/.step") on $(host_desc) ($(basename "$last")): $(tail -n 2 "$last" | tr '\n' ' ' | cut -c1-240)"
        elif [ "$DRY" = 1 ]; then
            result=passed why="dry run: not merged"
        else
            gh pr update-branch "$n" -R "$REPO" > /dev/null 2>&1 || true
            sleep 20
            if ! checks_green "$n"; then
                result=held why="CI failed"
            elif ! gh pr merge "$n" -R "$REPO" --squash --delete-branch > /dev/null; then
                result=held why="merge refused"
            else
                gh pr comment "$n" -R "$REPO" --body "Verified on Strix Halo by the Sunday release (scripts/weekly.sh): build, ctest, and the check for this bump passed." > /dev/null || true
            fi
        fi
        say "  $result ${why}"
        python3 - "$W/bumps.json" "$n" "$branch" "$title" "$result" "$why" <<'PY'
import json, sys
p, n, branch, title, result, why = sys.argv[1:]
d = json.load(open(p)); d.append({"number": int(n), "branch": branch, "title": title, "result": result, "why": why})
json.dump(d, open(p, "w"), indent=1)
PY
    done
}

stage_build() { checkout "${WEEKLY_REF:-main}"; build; }
stage_test() { run_tests; }



# private_tracked_names <pin>...: the basenames of every file the named private pins track under their
# config path=, minus README.md/NOTICE/LICENSE. An empty answer is valid (no checkout at hand, or nothing
# tracked), so no stage of this pipeline may fail on it: under pipefail a selector that matches nothing
# would otherwise kill the caller, or, inside package_checks (called with ||, so set -e is off), leave
# the list empty and turn the check that reads it into a pass that examined nothing (engine#2469).
private_tracked_names() {
    local pin
    for pin in "$@"; do
        [ -d "$W/$pin" ] || continue
        git -C "$W/$pin" ls-files -- "$(sed -n 's/^path=//p' "$SRC/config/$pin.config")" 2>/dev/null || true
    done | xargs -r -n1 basename | { grep -v -x -E 'README.md|NOTICE|LICENSE' || true; } | LC_ALL=C sort -u
}

package_checks() {  # package_checks <linux tarball>
    # (no `cmd | grep -q` here: under pipefail grep's early exit fails the pipeline on a match)
    # (lists go to stderr through `tee >(cat >&2)`, not `tee /dev/stderr`: reopening the log by
    # that name truncates it, and the earlier lines of package-checks.log were lost, 2026-10-20)
    local t bad=0 f n names pin
    local ext_runtime='libxrt|libopenvino|libonnxruntime'
    t=$(mktemp -d)
    tar -C "$t" -xf "$1" --use-compress-program=unzstd
    for f in "$BUILD/1bit" $(find "$t" -type f); do
        [ "$(head -c 4 "$f" | od -An -c | tr -d ' ')" = '177ELF' ] || continue
        n=$(readelf -d "$f" 2>/dev/null | grep -Ec "NEEDED.*($ext_runtime)" || true)
        [ "$n" = 0 ] || { echo "FAIL $f needs an external accelerator runtime"; bad=1; }
        n=$(ldd "$f" 2>/dev/null | grep -Ec "$ext_runtime" || true)
        [ "$n" = 0 ] || { echo "FAIL $f: ldd resolves an external accelerator runtime"; bad=1; }
        n=$(strings -a "$f" | grep -Ec "$ext_runtime" || true)
        [ "$n" = 0 ] || { echo "FAIL $f names an external accelerator runtime"; bad=1; }
    done
    n=$(find "$t" \( -name 'libxrt*' -o -name 'libopenvino*' -o -name 'libonnxruntime*' \) | wc -l)
    [ "$n" = 0 ] || { echo "FAIL the tarball carries an external accelerator runtime"; bad=1; }
    [ $bad = 0 ] && echo "ok   runtime-deps: $(basename "$1") and $BUILD/1bit are self-contained"
    # engine#4980: the ggml-vulkan module ships beside 1bit (the Intel Arc route), and it must LOAD from the unpacked
    # tarball: tests/vulkan_module_smoke_test.sh asserts it is there, that 1bit does not link Vulkan itself, and that
    # `1bit llama-probe` registers a Vulkan device through it. On the release box (Strix Halo, RADV) that device is the
    # Radeon, which the route rule leaves unearned (app/loom_route.h vulkan_earned_for_device), so HRX stays first.
    f=$(find "$t" -mindepth 2 -maxdepth 2 -name 1bit -type f | head -1)
    local vk_out vk_rc=0
    vk_out=$(bash "$SRC/tests/vulkan_module_smoke_test.sh" "$f" 2>&1) || vk_rc=$?
    case "$vk_rc" in
        0)  echo "ok   ggml-vulkan module loads from the tarball: $(printf '%s\n' "$vk_out" | sed -n 's/^ok   roster: *//p')"
            if printf '%s\n' "$vk_out" | grep -q 'Intel(R) Arc'; then
                echo "note this box's Vulkan device is an Intel Arc, so the Vulkan route is earned here"
            else
                echo "ok   that Vulkan device is not an Intel Arc, so --device auto does not rank it (HRX/Loom first)"
            fi ;;
        77) if [ -z "$(find "$t" -mindepth 2 -maxdepth 2 -name libggml-vulkan.so -type f -print -quit)" ]; then
                echo "FAIL $(basename "$1") carries no libggml-vulkan.so beside 1bit (the release builds it: ONEBIT_LLAMA_VULKAN_DL)"; bad=1
            else
                echo "skip ggml-vulkan module load: $(printf '%s\n' "$vk_out" | head -1)"
            fi ;;
        *)  echo "FAIL the ggml-vulkan module does not load from $(basename "$1"):"; printf '%s\n' "$vk_out" | sed 's/^/     /'; bad=1 ;;
    esac
    f=$(find "$t" -path '*/hrx/llama/bin/libggml-hrx.so*' -type f)   # no `| head -1`: see mkimage
    f=${f%%$'\n'*}
    n=0; [ -n "$f" ] && n=$(nm -D --defined-only "$f" | grep -c ggml_hrx_hip_addon_register || true)
    if [ "$n" != 0 ]; then
        echo "ok   private HIP kernels compiled into $(basename "$f") ($(strings -a "$f" | grep -c amdgcn-amd-amdhsa || true) code object targets)"
    else echo "FAIL no private HIP kernels in the HRX ggml library (${f:-missing})"; bad=1; fi
    # The packed install runs the GGUF-on-NPU path with the engine's own public helper scripts
    # (scripts/package-linux.sh). They are Apache-2.0 source that is already public, so they are the
    # three exceptions to the ban below; what must never ship is a private component's source.
    local helpers='scripts/repack_gguf.py scripts/check_repack_config.py tools/gguf_to_q4nx.py' h
    n=$(find "$t" -type f \( -name '*.hip' -o -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cxx' \
            -o -name '*.h' -o -name '*.hpp' -o -name '*.inc' -o -name '*.cu' -o -name '*.py' -o -name '*.cmake' \
            -o -name '*.mlir' -o -name '*.mlirbc' \) -not -path '*/scripts/repack_gguf.py' \
            -not -path '*/scripts/check_repack_config.py' -not -path '*/tools/gguf_to_q4nx.py' \
            -not -path '*/loom/python/*' | tee >(cat >&2) | wc -l)
    [ "$n" = 0 ] || { echo "FAIL source files in the tarball"; bad=1; }
    # ... and a tarball that carries the NPU kernels must carry all three, or its GGUF-on-NPU path
    # dies at the first GGUF with "repack script not found" (the bug this list exists to prevent)
    if [ -n "$(find "$t" \( -path '*/npu/kernels/*/manifest' -o -path '*/npu/kernels/*/manifest.json' \) -type f -print -quit)" ]; then
        for h in $helpers; do
            [ "$(find "$t" -path "*/$h" -type f | wc -l)" = 1 ] || { echo "FAIL the NPU package is missing $h"; bad=1; }
        done
        if [ $bad = 0 ]; then echo "ok   GGUF-on-NPU helpers packed (3 files): the three public scripts"; fi
    fi
    # The Loom tools beside 1bit (scripts/stage-loom-tools.sh; owner 2026-12-06 "we should have all the loom tools for it
    # to work installed along side"): loom/python/ is the pinned public wheels' own Python (hrx-loom's fetcher and its
    # `hf` extra), the one place .py files ship. Both tools must RUN from the unpacked tarball with an empty
    # environment - a missing or broken one sends every Loom route to the llama.cpp route on a packaged install.
    local lt lv
    for lt in loom-serve loom-fetch; do
        f=$(find "$t" -mindepth 3 -maxdepth 3 -path "*/loom/$lt" -type f | head -1)
        if [ -z "$f" ]; then echo "FAIL no loom/$lt in $(basename "$1")"; bad=1; continue; fi
        if lv=$(env -i PATH=/usr/bin:/bin "$f" --version 2>&1); then echo "ok   loom/$lt runs from the tarball with an empty environment: ${lv%%$'\n'*}"
        else echo "FAIL loom/$lt --version from the tarball with an empty environment: ${lv%%$'\n'*}"; bad=1; fi
    done
    # ... and leave no bytecode behind: the package ships the wheels' .py files only (the launcher runs -B), so a .pyc
    # or __pycache__ under loom/ - shipped, or written by the run just above - fails
    n=$(find "$t" -path '*/loom/*' \( -name '*.pyc' -o -name __pycache__ \) | tee >(cat >&2) | wc -l)
    if [ "$n" = 0 ]; then echo "ok   no bytecode under loom/ (shipped or written by running the tools)"
    else echo "FAIL $n .pyc/__pycache__ under loom/ in $(basename "$1")"; bad=1; fi
    names=$(private_tracked_names npu-runtime gpu-kernels npu-kernels)
    if [ -z "$names" ]; then
        echo "skip file names vs the private sources: no private pin checkout under $W, nothing to compare"
    else
        # (loom/python/ is the pinned public wheels, sha256-checked by stage-loom-tools.sh: their __init__.py and friends
        # are no private source's names)
        n=$(find "$t" -type f -not -path '*/loom/python/*' -printf '%f\n' | LC_ALL=C sort -u | LC_ALL=C comm -12 - <(echo "$names") | tee >(cat >&2) | wc -l)
        [ "$n" = 0 ] || { echo "FAIL files named like the private sources in the tarball"; bad=1; }
    fi
    [ $bad = 0 ] && echo "ok   no private source in $(basename "$1")"
    # pyxrt for 1bit OS (docs/npu-iron-air.md): the release builds it (ONEBIT_PYXRT=ON), so the package carries exactly one,
    # for the Python it was built with, which is 1bit OS's
    n=$(find "$t" -path '*/python/pyxrt.cpython-*.so' -type f | wc -l)
    if [ "$n" = 1 ]; then echo "ok   pyxrt: $(find "$t" -path '*/python/pyxrt.cpython-*.so' -type f -printf '%f')"
    else echo "FAIL $n python/pyxrt.cpython-*.so in $(basename "$1") (want 1)"; bad=1; fi
    # Python stays out of the hot path (orchestrator 2026-11-28): pyxrt is an optional developer module for AMD's IRON /
    # mlir-air tools; `1bit` (with the NPU runtime compiled in) and every other ELF of the package run without Python.
    # So no ELF here has libpython NEEDED (a CPython extension never links it either), and `1bit` names no pyxrt, no
    # libpython and no CPython embedding entry point, so it cannot dlopen pyxrt or start an interpreter.
    local npy=0 spy=0
    while IFS= read -r f; do
        if [ "$(head -c 4 "$f" 2> /dev/null | od -An -tx1 | tr -d ' ')" = 7f454c46 ] &&
           readelf -d "$f" 2> /dev/null | grep -qE 'NEEDED.*\[libpython'; then
            echo "FAIL ${f#"$t"/} has libpython NEEDED: Python in the package's runtime path"; npy=$((npy + 1))
        fi
    done < <(find "$t" -type f)
    f=$(find "$t" -maxdepth 2 -name 1bit -type f | head -1)
    [ -z "$f" ] || spy=$(strings -a "$f" | grep -cE 'pyxrt|libpython|Py_Initialize|PyImport_|PyInit_' || true)
    [ "$spy" = 0 ] || echo "FAIL 1bit names pyxrt, libpython or a CPython entry point ($spy strings): Python in the NPU route"
    if [ "$npy" = 0 ] && [ "$spy" = 0 ]; then
        echo "ok   no Python in the runtime path: no libpython NEEDED in the package, 1bit names no pyxrt / CPython entry point"
    else bad=1; fi
    # The NPU kernels, when the package carries them (WEEKLY_NPU_KERNELS): every kernel file is
    # sealed (never a plaintext ELF), no ELF in the tarball is for anything but the host (an NPU
    # kernel would be), the shipped 1bit has no symbol table, and its strings name no private
    # source file and no build-machine home.
    local nk=0 m privsrc
    if [ "${WEEKLY_NPU_KERNELS:-1}" = 1 ]; then
        # one set = one signed manifest: a signed-manifest set carries no layout.json, and counting that file said
        # "0 NPU kernel sets" for a package full of them.
        # engine#3287: which sets ship is config/npu-catalogue-sets.json's business (the catalogue offers only the models
        # whose set is packed, tools/npu_catalogue_filter.py). Here: at least one set, and none the catalogue cannot use.
        # This used to demand "the 0.6B, 1.7B and 4B sets" - stale since 1.7B stopped shipping, so every release package
        # failed the row, including the c35 payload that was tested on the board.
        local sets set known waived=0 bad_set=0
        sets=$(find "$t" \( -path '*/npu/kernels/*/manifest' -o -path '*/npu/kernels/*/manifest.json' \) -type f \
            -exec dirname {} \; | xargs -r -n1 basename | LC_ALL=C sort -u)
        n=$(printf '%s' "$sets" | grep -c . || true)
        [ "$n" -ge 1 ] || { echo "FAIL WEEKLY_NPU_KERNELS=1 but $(basename "$1") carries no signed NPU kernel set"; bad=1; }
        known=$(python3 -c 'import json,sys; print("\n".join(v for v in json.load(open(sys.argv[1]))["sets"].values() if v))' \
            "$SRC/config/npu-catalogue-sets.json" 2>/dev/null || true)
        # engine#3468 (owner call, v2026.50): a set that ships but that the catalogue cannot name yet is WAIVED by
        # being listed here BY NAME with its tracking issue - mapping it needs NPU validation, not a release decision.
        # The list is exact: any other unmapped set still fails, and a waiver for a set the package does not carry is
        # reported so a stale row cannot hide. Removing a row is part of closing its issue.
        local waivers="2048x6144x16x8-dx4k6#3468 2560x9728x32x8-dx4k6#3468"
        for set in $sets; do
            printf '%s\n' "$known" | grep -qxF "$set" && continue
            w=$(for e in $waivers; do [ "${e%%\#*}" = "$set" ] && { echo "${e##*\#}"; break; }; done)
            if [ -n "$w" ]; then
                echo "ok   NPU kernel set $set is not in config/npu-catalogue-sets.json: waived (engine#$w) - shipped, no catalogue entry can load it"
                waived=$((waived + 1))
            else
                echo "FAIL NPU kernel set $set is not in config/npu-catalogue-sets.json: no catalogue entry can load it"
                bad=1
                bad_set=1
            fi
        done
        for e in $waivers; do
            printf '%s\n' "$sets" | grep -qxF "${e%%\#*}" ||
                echo "note the waiver for ${e%%\#*} (engine#${e##*\#}) names a set this package does not carry: drop it"
        done
        # the ok line counts what the catalogue can use and what is waived, and it only ever prints when nothing in
        # this block failed - `n - waived` counts a FAILed set as named, which is how the row came to read ok beside
        # its own FAILs (engine#3468 review, 6 Dec)
        [ "$n" -ge 1 ] && [ "$bad_set" = 0 ] &&
            echo "ok   NPU kernel sets: $n ($(echo $sets)), $((n - waived)) the catalogue names and $waived waived by name"
    fi
    # The shipped npu tree is an exact allowlist: the set's signed manifest, its layout.json when the scheme has one,
    # and its kernels -- sealed 1BPKCRYP at <set>/layer1_*/layer1.elf, or plain ELFs at <set>/<id>/layer1.elf described
    # by a signed manifest. Anything else is the kernel method in the clear - layer1.work/
    # carries plaintext MLIR, object files and intermediate ELFs - so a stray file is a leak, not
    # just a wrong shape.
    while IFS= read -r -d '' f; do
        rel=${f#"$t"/}
        if [ "$(basename "$f")" = layout.json ]; then continue; fi
        # The set's signed manifest and its Ed25519 signature, in the set's own directory. Two schemes ship: the older
        # sealed one (`manifest.json` + `manifest.sig`, kernels are 1BPKCRYP ciphertext under layer1_*/) and the newer
        # one (`manifest` + `manifest.sig`, plain ELFs under <id>/). tools/npu_set_scheme.py owns the difference.
        if [[ "$rel" =~ ^[^/]+/npu/kernels/[^/]+/manifest(\.(json|sig)|)$ ]] || [[ "$rel" =~ ^[^/]+/npu/kernels/[^/]+/manifest.sig$ ]]; then continue; fi
        if [[ "$rel" =~ ^[^/]+/npu/kernels/[^/]+/[0-9a-f]{2,8}/layer1\.elf$ ]]; then
            # the newer scheme: a plain ELF, covered by the set's signed manifest (checked below)
            [ "$(head -c 4 "$f")" = "$(printf '\177ELF')" ] || { echo "FAIL $rel is neither an ELF nor sealed (the manifest describes an ELF)"; nk=$((nk + 1)); }
            continue
        fi
        if [ "$(head -c 8 "$f")" != 1BPKCRYP ]; then
            echo "FAIL leaked build artifact in the package (not a sealed kernel): $rel"; nk=$((nk + 1))
        elif [[ ! "$rel" =~ ^[^/]+/npu/kernels/[^/]+/layer1_[^/]+/layer1\.elf$ ]]; then
            echo "FAIL unexpected file under npu/kernels (a set ships layout.json + its signed manifest + layer1_*/layer1.elf or <id>/layer1.elf): $rel"; nk=$((nk + 1))
        fi
    done < <(find "$t" -path '*/npu/kernels/*' -type f -print0)
    [ "$nk" = 0 ] || bad=1
    n=$(find "$t" -path '*/npu/kernels/*' -type f | wc -l)
    [ "$n" = 0 ] || [ "$nk" != 0 ] || echo "ok   NPU kernels: $n files under npu/kernels, all sealed"
    # engine #574: sealing is confidentiality, the manifest is authenticity. Every sealed set in the
    # tarball carries manifest.json - listing every file it ships, with the sha256 of its ciphertext -
    # and manifest.sig, and the manifest lists exactly the files that were packed. A set without one
    # is refused, because nothing in the package, or in the loader, could tell it from a set somebody
    # else re-sealed. Checked on the tarball's own copy: that is the surface being shipped.
    local seal=0 sd spub=${ONEBIT_SEAL_PUB:-}
    if [ -n "$spub" ] && [ ! -f "$spub" ]; then
        echo "FAIL ONEBIT_SEAL_PUB=$spub is not a file: the release public key is needed to verify the set signatures"; seal=$((seal + 1))
    fi
    if [ "${WEEKLY_NPU_KERNELS:-1}" = 1 ]; then
        while IFS= read -r -d '' sd; do
            sd=$(dirname "$sd")
            rel=${sd#"$t"/}
            if ! command -v python3 >/dev/null 2>&1; then
                echo "FAIL no python3: the manifest of $rel cannot be checked"; seal=$((seal + 1)); continue
            fi
            if [ "$(python3 "$SRC/tools/npu_set_scheme.py" detect "$sd")" = sealed1 ]; then
                [ -f "$sd/manifest.json" ] || { echo "FAIL sealed set $rel has no manifest.json (it was never signed: tools/seal_manifest.py write)"; seal=$((seal + 1)); }
                [ -f "$sd/manifest.sig" ] || { echo "FAIL sealed set $rel has no manifest.sig (its manifest is not signed)"; seal=$((seal + 1)); }
                [ -f "$sd/manifest.json" ] || continue
                if [ -n "$spub" ]; then
                    python3 "$SRC/tools/seal_manifest.py" verify "$sd" --pub "$spub" || seal=$((seal + 1))
                else
                    python3 "$SRC/tools/seal_manifest.py" check "$sd" || seal=$((seal + 1))
                fi
            else
                # npumanifest 2: the signed manifest is `manifest` (its first line names the format) and the signature is
                # over those bytes: checked here against the pinned release key, as the engine checks it at load.
                python3 "$SRC/tools/npu_set_scheme.py" check "$sd" --release-key || seal=$((seal + 1))
            fi
        done < <(find "$t" \( -path '*/npu/kernels/*/manifest' -o -path '*/npu/kernels/*/manifest.json' \) -type f -print0)
    fi
    if [ "$seal" = 0 ]; then
        n=$(find "$t" -path '*/npu/kernels/*/manifest.json' -o -path '*/npu/kernels/*/manifest' -type f | wc -l)
        if [ "$n" = 0 ]; then echo "ok   no sealed NPU set in $(basename "$1"): nothing to sign"
        elif [ -n "$spub" ]; then echo "ok   signed manifests: $n set(s), each listing exactly the files packed, signatures verified with $spub"
        else echo "ok   signed manifests: $n set(s), each listing exactly the files packed (digests only: ONEBIT_SEAL_PUB is unset, so there is no release public key here to verify the signatures with)"; fi
    else bad=1; fi
    nk=0
    while IFS= read -r -d '' f; do
        pack_is_elf "$f" || continue
        # a signed-manifest set's kernels are AIE ELFs by design (the allowlist above admits them at exactly this path and
        # the manifest check covers their digests); every OTHER ELF must be a host program or library
        [[ "${f#"$t"/}" =~ ^[^/]+/npu/kernels/[^/]+/[0-9a-f]{2,8}/layer1\.elf$ ]] && [ -f "$(dirname "$(dirname "$f")")/manifest" ] && continue
        m=$(od -An -t u2 -j 18 -N 2 "$f" | tr -d ' ')
        [ "$m" = 62 ] || { echo "FAIL $f is an ELF for machine $m, not the host (x86-64)"; nk=$((nk + 1)); }
    done < <(find "$t" -type f -print0)
    [ "$nk" = 0 ] && echo "ok   every ELF in $(basename "$1") is a host (x86-64) program or library" || bad=1
    build_path_strings "$t" || bad=1
    runtime_selfcontained "$t" || bad=1
    f=$(find "$t" -maxdepth 2 -type f -name 1bit)
    f=${f%%$'\n'*}
    if [ -n "$f" ]; then
        local b1=0
        n=$(nm --defined-only "$f" 2>/dev/null | wc -l)
        [ "$n" = 0 ] || { echo "FAIL the packed 1bit still has a symbol table ($n symbols)"; b1=1; }
        privsrc=$(private_tracked_names npu-runtime npu-kernels | { grep -E '\.(c|cc|cpp|cxx|h|hpp|py)$' || true; })
        if [ -z "$privsrc" ]; then
            # nothing to look for is not a pass: say so instead of an `ok` that reads as a search (engine#2469)
            echo "skip the packed 1bit vs private source names: the npu pins track no .c/.h/.py here, nothing to look for"
        else
            # -w: a private file NAME, not any string that contains it - a private basename matched inside a longer public
            # engine path that ends with it, in a message the public engine prints, and failed every package (v2026.48)
            n=$(strings -a "$f" | grep -c -w -F -f <(printf '%s\n' "$privsrc") || true)
            [ "$n" = 0 ] || { echo "FAIL the packed 1bit names a private source file ($n strings)"; b1=1; }
        fi
        if [ $b1 = 0 ]; then echo "ok   the packed 1bit: no symbol table${privsrc:+, no private source names}"; else bad=1; fi
    fi
    for f in LICENSE NOTICE LICENSE-BINARY NOTICE-BINARY; do
        n=$(find "$t" -maxdepth 2 -type f -name "$f" | wc -l)
        [ "$n" != 0 ] || { echo "FAIL $f is not in $(basename "$1")"; bad=1; }
    done
    # every library each program loads is packed beside it (scripts/pack-elf.sh), except the TheRock
    # runtime the package documents (HIP, hipBLAS(Lt), rocBLAS, HSA); ldd runs with
    # ROCR_VISIBLE_DEVICES=-1, so nothing touches a GPU
    links_ok "$t" "$(basename "$1")" || bad=1
    local missing; missing=$(pack_missing_libs "$t")
    if [ -z "$missing" ]; then echo "ok   every library is packed (ldd: nothing missing beyond TheRock's runtime)"
    else echo "FAIL libraries ldd cannot find in $(basename "$1"):"; echo "$missing"; bad=1; fi
    rm -rf "$t"
    return $bad
}

# every symlink in a package stays inside it (scripts/pack-elf.sh pack_outside_links): no absolute
# link and none that resolves outside the tree or dangles; the .so -> .so.0 links in
# hrx/llama/bin are relative and stay. Lemonade's web app linked its KaTeX fonts to the build
# machine's /usr/share/fonts/truetype/katex (2026-10-21 rehearsal)
links_ok() {  # links_ok <unpacked dir> <name>
    local out; out=$(pack_outside_links "$1")
    if [ -z "$out" ]; then echo "ok   every symlink in $2 resolves inside it"; return 0; fi
    echo "FAIL symlinks in $2 that are absolute, point outside it or dangle:"; echo "$out"; return 1
}
# the Lemonade + onebit tarball: its links stay inside it, and it carries Lemonade's web app (the UI
# lemond serves at /, built with LEMONADE_WEB_APP=1), as 1bit OS does
lemonade_package_checks() {  # lemonade_package_checks <tarball>
    local t rc=0 n
    t=$(mktemp -d)
    tar -C "$t" -xf "$1" --use-compress-program=unzstd
    links_ok "$t" "$(basename "$1")" || rc=1
    n=$(find "$t" -path '*/bin/resources/web-app/index.html' -type f | wc -l)
    if [ "$n" != 0 ]; then echo "ok   Lemonade's web app: bin/resources/web-app/index.html and $(find "$t" -path '*/bin/resources/web-app/*' -type f | wc -l) files in $(basename "$1")"
    else echo "FAIL no Lemonade web app (bin/resources/web-app/index.html) in $(basename "$1")"; rc=1; fi
    build_path_strings "$t" || rc=1              # engine#1461: lemond 126 and lemonade 13 shipped from here
    runtime_selfcontained "$t" || rc=1           # engine#1411: nothing resolves outside the payload
    # the engine's own binaries are checked in package_checks; this is the other half of the same payload
    n=$(find "$t" -maxdepth 2 -name lemond-onebit -type f -exec grep -c '^export ONEBIT_KCRYPT_REQUIRE_SEALED=1$' {} + 2>/dev/null)
    n=${n%%$'\n'*}
    if [ "${n:-0}" != 0 ]; then echo "ok   lemond-onebit loads sealed NPU kernels only (ONEBIT_KCRYPT_REQUIRE_SEALED=1)"
    else echo "FAIL lemond-onebit does not export ONEBIT_KCRYPT_REQUIRE_SEALED=1"; rc=1; fi
    rm -rf "$t"
    return $rc
}

TAG_FILE=$W/tag
# The sealed NPU kernel sets have to be signed between the build that produces them and the package that ships
# them: `weekly.sh build` rebuilds $BUILD/npu/kernels and wipes their manifests, the manifest is the authenticity
# half of a sealed set (engine #574: sealing is confidentiality), and package-linux.sh refuses to pack a set that
# has none. Doing it here means one `weekly.sh build test package` - what the Sunday wrapper runs - produces a
# shippable package; before this, every package stage after a build died with "sealed set … has no manifest.json",
# which is only invisible while the lanes sign by hand between two separate invocations (as the release candidates
# do). Fails loudly when the key is missing, because a box without it cannot make a shippable package at all.
sign_npu_sets() {
    local key=${ONEBIT_SEAL_KEY:-$HOME/.config/1bit-npu-key/seal.key}
    local pub=${ONEBIT_SEAL_PUB:-$HOME/.config/1bit-npu-key/seal.pub} sd
    [ -d "$BUILD/npu/kernels" ] || return 0     # a build without NPU kernel sets has nothing to sign
    [ -f "$key" ] || { say "no release seal key at $key: the sealed NPU sets cannot be signed, so no package can be built"; return 1; }
    if [ -f "$pub" ]; then
        # package-linux.sh verifies each manifest's signature as well, but only when it is handed the public key;
        # exporting it here means one weekly.sh invocation checks both halves
        export ONEBIT_SEAL_PUB="${ONEBIT_SEAL_PUB:-$pub}"
    fi
    for sd in "$BUILD/npu/kernels"/*/; do
        [ -d "$sd" ] || continue
        # the build tree also holds layer1.work/ (plaintext MLIR, .o, intermediate ELFs); the manifest describes
        # the shipped allowlist only, so the work directory goes before signing
        find "$sd" -type d -name layer1.work -exec rm -rf {} + 2>/dev/null
        rm -f "$sd/manifest.json" "$sd/manifest.sig"
        python3 "$SRC/tools/seal_manifest.py" write "$sd" --key "$key" | tail -1
        if [ -f "$pub" ]; then python3 "$SRC/tools/seal_manifest.py" verify "$sd" --pub "$pub" | tail -1; fi
    done
}

stage_package() {
    local tag=${WEEKLY_TAG:-v$(date +%G.%V)} n=0
    sign_npu_sets || return 1
    while gh release view "$tag" -R "$REPO" > /dev/null 2>&1; do n=$((n + 1)); tag=v$(date +%G.%V).$n; done
    echo "$tag" > "$TAG_FILE"
    # the image's licences step copies from the submodules of $SRC (checked out by build), not
    # from the tree this script runs from
    [ -f "$SRC/third_party/lemonade/LICENSE" ] ||
        { say "no $SRC/third_party/lemonade/LICENSE: run the build stage first (it checks out the submodules)"; return 1; }
    rm -rf "$OUT" && mkdir -p "$OUT"
    say "package $tag: the engine (into the Lemonade + onebit package)"
    # the engine tree (package-linux.sh) is not published on its own: it goes into the Lemonade
    # package below as 1bit/ (docs/releases.md), next to the lemond-onebit launcher
    rm -rf "$W/engine-pkg"
    "$SRC/scripts/package-linux.sh" "$BUILD" "$W/engine-pkg" "$tag" > "$LOGS/package-linux.log" 2>&1
    package_checks "$W/engine-pkg/1bit-$tag-linux-x86_64.tar.zst" > "$LOGS/package-checks.log" 2>&1 ||
        { cat "$LOGS/package-checks.log"; return 1; }
    say "package $tag: Lemonade + onebit, with the engine"
    # with Lemonade's web app (node and npm, preflight), the UI lemond serves at /
    LEMONADE_WEB_APP=1 guard "$SRC/scripts/build-lemonade.sh" "$W/lemonade" > "$LOGS/lemonade-build.log" 2>&1
    rm -rf "$W/lemonade/1bit" && mkdir -p "$W/lemonade/1bit"
    zstd -dc "$W/engine-pkg/1bit-$tag-linux-x86_64.tar.zst" | tar -C "$W/lemonade/1bit" --strip-components=1 -xf -
    say "package $tag: the engine's own packages (deb, rpm, Arch, tarball)"
    # One payload tree, four wrappings, so a machine that installs Lemonade its own way
    # (docs/install-any-distro.md) gets the engine from its own package manager: the files and paths are
    # the same in all four (scripts/pack-distro.sh). LIBHSA is the release's gfx1151 runtime out of the
    # pinned toolchain: the packer refuses a runtime that would register no device, and the engine
    # bundle carries none (HRX dlopens it).
    # The four packages need the release's gfx1151 HSA runtime and the engine bundle does not carry one (HRX
    # dlopens it). preflight fetches the pinned toolchain for the bumps and build stages only, so a cut that
    # runs package (and release) against an existing build - which is what re-packaging a candidate is - gets
    # here with HRX_TOOLCHAIN empty, the glob below matches nothing, and the packer aborts with "no
    # libhsa-runtime64.so.1 ... set LIBHSA=": the c32 cut of 2026-11-07 did exactly that, and the four
    # packages the docs promise were missing from the candidate. Resolve it here instead: fetch-rocm-sdk.sh
    # reuses the tree when its .pin matches (so it costs nothing in a workdir that built) and fetches the
    # pinned runtime in one that did not. LIBHSA from the environment still wins, for another runtime.
    if [ -z "${HRX_TOOLCHAIN:-}" ]; then
        HRX_TOOLCHAIN=$("$SRC/scripts/fetch-rocm-sdk.sh" "$SRC/config/hrx-toolchain.config" "$W/hrx-toolchain" 2>> "$LOGS/hrx-toolchain.log") ||
            { say "no pinned HRX toolchain for the packages' HSA runtime: see $LOGS/hrx-toolchain.log (or set LIBHSA)"; return 1; }
    fi
    if [ -z "${LIBHSA:-}" ]; then
        # `|| true`: a failing glob in a standalone assignment is fatal under this script's `set -e`, and
        # would abort the stage with rc 2 and no message at all instead of reaching the line below (checked:
        # that is what this line did before the `|| true` was added)
        LIBHSA=$(ls -d "$HRX_TOOLCHAIN"/lib/python3*/site-packages/_rocm_sdk_core/lib/libhsa-runtime64.so.1 2>/dev/null | head -1 || true)
        [ -n "$LIBHSA" ] ||
            { say "no libhsa-runtime64.so.1 under $HRX_TOOLCHAIN: set LIBHSA to the release's gfx1151 runtime"; return 1; }
    fi
    LIBHSA=$LIBHSA "$SRC/scripts/mk-plugin-package.sh" "$W/lemonade/1bit" "$OUT" "$tag" > "$LOGS/distro-packages.log" 2>&1 ||
        { cat "$LOGS/distro-packages.log"; return 1; }
    say "package $tag: proof, one clean container per family"
    # Nothing is published that nobody installed: every family is installed in a throwaway container of
    # its distribution, the engine is asked for its version and the shim is run, the removal is checked,
    # the tarball is unpacked as root the way the guide says, and the four are compared as root so a
    # package that carries a different payload fails here rather than on a user's machine
    # (scripts/pack-proof.sh). docker is already required to build the .rpm and the Arch package.
    "$SRC/scripts/pack-proof.sh" "$OUT" "$tag" > "$LOGS/pack-proof.log" 2>&1 ||
        { cat "$LOGS/pack-proof.log"; return 1; }
    install -m 755 "$SRC/scripts/lemond-onebit.sh" "$W/lemonade/lemond-onebit"
    # engine#3287: the catalogue offers only the NPU models whose kernel set this payload carries (v2026.47 listed
    # Qwen3-1.7B-NPU-1bit with no set; loading it was a 500 that blamed the NPU array)
    python3 "$SRC/tools/npu_catalogue_filter.py" "$W/lemonade/bin/resources/server_models.json" "$W/lemonade/1bit/npu/kernels" \
        "$SRC/config/npu-catalogue-sets.json" || return 1
    # links out of the tree (the web app's KaTeX fonts -> the build machine's fonts-katex) become
    # copies of their targets; the links inside it stay links
    pack_localize_links "$W/lemonade/bin"
    # engine#1352, the second packing site: package-linux.sh normalises the ENGINE tarball (#1361), but this payload is packed
    # here and carries its own modes - measured in the shipped c32 image, opt/1bit-package/bin/lemond was 0775 and bin/ itself
    # a 0775 directory, straight from the build's umask. Same rule and the same helpers as the engine tarball, so the two
    # tarballs cannot drift: pack_normalise_modes fixes, pack_writable_files reports, and the fold refuses rather than shipping.
    # It runs after pack_localize_links because that is the last step that writes into the staging tree.
    pack_normalise_modes "$W/lemonade"
    fold_bad=$(pack_writable_files "$W/lemonade")
    [ -z "$fold_bad" ] || { printf 'REFUSED: group/other-writable path(s) in the lemonade staging:\n%s\n' "$fold_bad" >&2; return 1; }
    # the S flag: member names only; GNU tar otherwise rewrites symlink targets too, and every
    # libggml*.so.0 -> libggml*.so.0.18.0 link in 1bit/hrx/llama/bin pointed into a directory that is not there
    tar -C "$W/lemonade" --transform "s,^,lemonade-onebit-$tag/,S" -cf - bin 1bit lemond-onebit | zstd -q -T4 -19 \
        -o "$OUT/lemonade-onebit-$tag-linux-x86_64.tar.zst"
    lemonade_package_checks "$OUT/lemonade-onebit-$tag-linux-x86_64.tar.zst" >> "$LOGS/package-checks.log" 2>&1 ||
        { cat "$LOGS/package-checks.log"; return 1; }
    say "package $tag: 1bit OS"
    rm -rf "$W/os"
    guard "$SRC/os/mini/mkimage.sh" "$W/os" "$BUILD" > "$LOGS/os.log" 2>&1
    zstd -q -T4 -19 "$W/os/1bit-os.img" -o "$OUT/1bit-os-$tag.img.zst"
    cp "$W/os/1bit-os.efi" "$OUT/1bit-os-$tag.efi"
    # SHA256SUMS must not list itself: it is written after the hashes are taken, so its own line can
    # never match and "sha256sum -c SHA256SUMS" would always report one failure.
    (cd "$OUT" && sha256sum $(ls | grep -vx SHA256SUMS) > SHA256SUMS)
    ls -la "$OUT"
}

stage_release() {
    local tag; tag=$(cat "$TAG_FILE")
    local prev from
    # Stable users need all changes since their last stable build, including those in the RCs.
    local -a previous_filter=(--exclude-pre-releases) channel=()
    if [[ $tag =~ -rc[0-9]+$ ]]; then
        previous_filter=()
        channel=(--prerelease --latest=false)
    fi
    prev=$(gh release list -R "$REPO" --exclude-drafts "${previous_filter[@]}" --limit 1 --json tagName --jq '.[0].tagName // ""') || return 1
    git -C "$SRC" fetch -q origin main --tags
    if [ -n "$prev" ]; then from=$(git -C "$SRC" rev-list -1 "$prev");
    else from=$(git -C "$SRC" rev-list -1 --before="7 days ago" origin/main); fi
    [ -n "$from" ] || from=$(git -C "$SRC" rev-list --max-parents=0 origin/main | tail -1)
    # stages run one at a time (docs/releases.md): without the bumps stage there is no bumps.json
    [ -f "$W/bumps.json" ] || echo "[]" > "$W/bumps.json"
    say "release $tag: changes ${from:0:12}..$(git -C "$SRC" rev-parse --short HEAD) (previous: ${prev:-none})"
    # --out-dir: the notes list every package the release carries, read off what the package stage
    # actually wrote (engine#1279 item 5), so a package that is added or missing shows up in them
    python3 "$SRC/tools/weekly_changes.py" --src "$SRC" --from "$from" --to HEAD --tag "$tag" \
        --previous "$prev" --bumps "$W/bumps.json" --json "$OUT/changes.json" --md "$W/notes.md" \
        --out-dir "$OUT"
    # the checksums cover changes.json too (package wrote them before it existed)
    (cd "$OUT" && rm -f SHA256SUMS && sha256sum -- * > SHA256SUMS)
    if [ "$DRY" = 1 ]; then say "dry run: not publishing"; return; fi
    # Publishing is OPT-IN, not the default. A bare `weekly.sh` runs every stage including this one, and DRY defaults to 0, so one
    # mistyped invocation with no stage - or a stage list that someone extends - was enough to publish a release. Nothing about
    # typing `release` says "and put it on the internet", so the switch is separate from the dry-run flag and refusing is the
    # default (owner order 2026-11-08: nothing published). The message names the way forward rather than just failing.
    if [ "${WEEKLY_PUBLISH:-0}" != 1 ]; then
        say "release $tag: NOT publishing - notes and SHA256SUMS are in $OUT; set WEEKLY_PUBLISH=1 to publish this tag"
        return 1
    fi
    local candidate
    candidate=$(git -C "$SRC" rev-parse HEAD) || return 1
    python3 -IB "$SRC/tools/release_review.py" "$W/security-review" "$REPO" "$tag" "$candidate" || return 1
    # GitHub ignores --target for a pre-existing tag. Check the tags fetched above.
    if git -C "$SRC" show-ref --verify --quiet "refs/tags/$tag"; then
        local tagged
        tagged=$(git -C "$SRC" rev-parse --verify "refs/tags/$tag^{commit}") || return 1
        if [ "$tagged" != "$candidate" ]; then
            say "release $tag refused because the existing tag targets another commit"
            return 1
        fi
    else
        [ "$?" = 1 ] || return 1
    fi
    gh release create "$tag" "${channel[@]}" -R "$REPO" --target "$candidate" \
        --title "1bit engine $tag" -F "$W/notes.md" "$OUT"/*
    say "released $tag"
}

# The systemd row of the runner preflight (engine#1504): $1 is scripts/ci-runner-health.sh. Returns 1 only when a runner
# unit is not accepting jobs NOW (its exit 1): the checks after the release would queue for ever. Its exit 3 - every
# runner up, but a restart policy that would leave one down after the next OOM kill - is a WARNING and the release goes
# on (owner 2026-11-11): the policy is a box configuration change the owner applies (docs/ci-runners.md "The two
# drop-ins"), every heavy build already runs under scripts/mem-guard.sh --term, which ends the build (exit 143) before
# the kernel's OOM killer reaches the runner, and a release that cannot start does not make the unit any safer.
# A function of its own so tests/weekly_runner_preflight_test.sh can run it against a stub.
preflight_runner_units() {
    local health=$1 health_out health_rc=0
    [ -x "$health" ] || return 0
    health_out=$("$health" 2>&1) || health_rc=$?
    case "$health_rc" in
        0) printf '%s\n' "$health_out" | grep -c '^PASS' | xargs -r -I{} echo "preflight: runner units: {} PASS in systemd's view" ;;
        2) say "preflight: no actions.runner.* units on this host: systemd has nothing to inspect" ;;
        3) printf '%s\n' "$health_out" | sed 's/^/preflight: /'
           echo "preflight: WARNING, not blocking: every runner unit is accepting jobs, but a restart policy would leave one down after the next OOM kill (scripts/ci-runner-health.sh exit 3; the WARN lines above name the unit and the setting, docs/ci-runners.md \"The two drop-ins\" has the fix)" ;;
        *) printf '%s\n' "$health_out" | sed 's/^/preflight: /'
           echo "preflight: a runner unit is not accepting jobs, so the checks after this release would queue for ever (scripts/ci-runner-health.sh exit $health_rc; the FAIL lines above say which; WEEKLY_SKIP_RUNNER_CHECK=1 to release anyway)"
           return 1 ;;
    esac
    return 0
}

# The submodule row of the build (engine#2129). It runs at the top of build(), not in preflight(): the tree to inspect is
# $SRC, which `checkout` creates, and preflight runs before that. A
# build compiles whatever the submodules' work trees hold: tools/ci/submodule_pin_check.py is the check for whether those
# checkouts ARE the commits this tree pins. It already exists as a ctest row, and a ctest row runs in CI -- nothing ran it
# before a build on the box, which is where the drift was measured (7 of 7 submodules off-pin). Exit 1 stops the run: the
# build would not be of the pinned sources. Exit 2 (nothing to compare -- no submodules initialised) only WARNS, because a
# fresh clone must still be able to build and the warning says the check inspected nothing rather than implying a pass.
# --require-clean is deliberately NOT passed here: it fails on a dirty submodule work tree, and a deliberate local patch
# is a real thing a box does; the check reports those with their counts either way.
# A function of its own so tests/weekly_submodule_preflight_test.sh can run it against a stub.
preflight_submodules() {
    local check=$1 src=$2 out rc=0
    # An older ref does not carry the tool. That is not a failure, but it is not a pass either: say that the tree was not
    # inspected, because a silent 0 here is a check that reports success for doing nothing.
    [ -f "$check" ] || { echo "preflight: WARNING, not blocking: $src has no tools/ci/submodule_pin_check.py (a ref older than engine#2129), so submodule drift is not checked for this build"; return 0; }
    out=$(python3 "$check" --check --root "$src" --require-pins 2>&1) || rc=$?
    case "$rc" in
        0) printf '%s\n' "$out" | grep -v 'at their pinned commit' | sed 's/^/preflight: /' ;;
        2) printf '%s\n' "$out" | sed 's/^/preflight: /'
           echo "preflight: WARNING, not blocking: no submodule checkout to compare against the pin, so this build follows whatever the work trees hold (tools/ci/submodule_pin_check.py exit 2; git submodule update --init fills it)" ;;
        *) printf '%s\n' "$out" | sed 's/^/preflight: /'
           echo "preflight: a submodule is not at the commit this tree pins, so the build would not be of the pinned sources (tools/ci/submodule_pin_check.py exit $rc; the line above names the submodule and what to do)"
           return 1 ;;
    esac
    return 0
}

# --- preflight ----------------------------------------------------------------------------
# What the stages need from the machine, checked before the first one runs, so that a missing
# tool stops the run at the start rather than after an hour of build (2026-10-19 rehearsal).
preflight() {
    local bad=0 s kver vmlinuz
    for s in $STAGES; do
        case "$s" in
            bumps|build)
                # the HRX build's toolchain (cmake/hrx.cmake): the pinned copy fetched into the
                # workdir, so a fresh box needs only this repository (scripts/fetch-rocm-sdk.sh,
                # engine#713), unless WEEKLY_CMAKE_ARGS names another. Fetched here so a missing
                # toolchain stops the run before stage one rather than an hour into the build.
                case " ${WEEKLY_CMAKE_ARGS:-} " in
                    *ONEBIT_HRX_TOOLCHAIN=*) ;;
                    *) if HRX_TOOLCHAIN=$("$(cd "$(dirname "$0")" && pwd)/fetch-rocm-sdk.sh" \
                             "$(cd "$(dirname "$0")" && pwd)/../config/hrx-toolchain.config" "$W/hrx-toolchain" \
                             2> "$LOGS/hrx-toolchain.log"); then :; else
                           echo "preflight: cannot fetch the pinned HRX toolchain (config/hrx-toolchain.config): see $LOGS/hrx-toolchain.log"; bad=1
                       fi ;;
                esac
                # engine#4980: the release builds the ggml-vulkan module (ONEBIT_LLAMA_VULKAN_DL=ON in build()), which
                # compiles its shaders with glslc against the Vulkan headers; without either the build fails an hour in
                command -v glslc > /dev/null ||
                    { echo "preflight: glslc is not installed (the ggml-vulkan module's shader compiler): apt install glslc"; bad=1; }
                [ -f /usr/include/vulkan/vulkan.h ] ||
                    { echo "preflight: no Vulkan headers (/usr/include/vulkan/vulkan.h) for the ggml-vulkan module: apt install libvulkan-dev"; bad=1; } ;;
            package)
                # scripts/package-linux.sh rewrites RPATHs with patchelf
                command -v patchelf > /dev/null ||
                    { echo "preflight: patchelf is not installed (scripts/package-linux.sh needs it): apt install patchelf"; bad=1; }
                # scripts/pack-distro.sh wraps the engine for every family: dpkg-deb for the .deb here,
                # rpmbuild and makepkg in containers for the .rpm and the Arch package
                for d in dpkg-deb docker; do
                    command -v "$d" > /dev/null ||
                        { echo "preflight: no $d on PATH (scripts/mk-plugin-package.sh: the .deb, the .rpm and the Arch package)"; bad=1; }
                done
                # Lemonade's web app (LEMONADE_WEB_APP=1 scripts/build-lemonade.sh): node and npm, and
                # the network for its `npm ci`
                for d in node npm; do
                    command -v "$d" > /dev/null ||
                        { echo "preflight: no $d on PATH (Lemonade's web app in the Lemonade + onebit package): install Node.js with npm"; bad=1; }
                done
                # os/mini/mkimage.sh reads the kernel image; on Ubuntu /boot/vmlinuz-* is root-only
                kver=${KVER:-$(uname -r)}
                vmlinuz=${VMLINUZ:-/boot/vmlinuz-$kver}
                [ -r "$vmlinuz" ] ||
                    { echo "preflight: cannot read the kernel image $vmlinuz (os/mini/mkimage.sh): set VMLINUZ to a readable copy"; bad=1; } ;;
        esac
    done
    # engine#1504: a self-hosted runner that is dead makes every check that needs this box read as PENDING, never
    # red (2026-11-08: both dead 3h45m behind 24 jobs), so the state that damages a release most is the one nothing
    # reports. Two rows, because each is blind to what the other sees:
    #   scripts/check-ci-runners.sh  - GitHub's view: is it REGISTERED and online. Cannot say why, and it only
    #                                  notices after the heartbeat times out. Exit 0 when none are registered.
    #   scripts/ci-runner-health.sh  - systemd's view (#1546): Result=oom-kill, a restart window, a unit that is not
    #                                  active. Says WHY, and fires the moment a unit dies. Exit 2 = no such units on
    #                                  this host, i.e. a fresh box, which is a note rather than a failure.
    #                                  Exit 3 = all up but a restart policy is short: a warning (preflight_runner_units).
    # WEEKLY_SKIP_RUNNER_CHECK=1 is the release-during-an-outage escape, and it skips BOTH: a flag that skipped only
    # one of them would be useless in exactly the outage it exists for, because both fail for the same dead runner.
    if [ "${WEEKLY_SKIP_RUNNER_CHECK:-0}" != 1 ]; then
        if runner_out=$("$(cd "$(dirname "$0")" && pwd)/check-ci-runners.sh" \
                --require strixhalo-build strixhalo-bench strixhalo-pr-agent 2>&1); then
            say "preflight: $runner_out"
        else
            printf '%s\n' "$runner_out" | sed 's/^/preflight: /'
            echo "preflight: a self-hosted runner is not online, so the checks after this release would queue for ever (WEEKLY_SKIP_RUNNER_CHECK=1 to release anyway)"
            bad=1
        fi
        preflight_runner_units "$(cd "$(dirname "$0")" && pwd)/ci-runner-health.sh" || bad=1
    else
        # a skip that says nothing is the failure mode these rows exist for: a release log where the runner checks
        # silently did not run reads exactly like one where they passed.
        say "preflight: runner checks SKIPPED (WEEKLY_SKIP_RUNNER_CHECK=1) - a dead runner will read as a pending check, never red"
    fi
    return $bad
}
preflight || { say "preflight failed: nothing was run"; exit 1; }

for s in $STAGES; do "stage_$s"; done
