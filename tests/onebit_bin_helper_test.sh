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

# tests/onebit_bin_helper_test.sh -- the contract of tests/lib/onebit_bin.sh, on a fake tree.
#
# The helper is six suites' single copy of "which 1bit does this test measure?", so its answers are contract, not
# style: a ctest-supplied path wins over ONEBIT_BIN, a non-executable path is refused rather than run, PATH is never
# consulted (that is how an installed release got measured as this tree), and nothing found exits 2 instead of
# falling through to a skip that reads as a pass. Everything here runs on a temp dir and stub binaries: no build, no
# model, no GPU.
set -u
here=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/onebit_bin_helper.XXXXXX")
trap 'rm -rf "$T"' EXIT INT TERM
mkdir -p "$T/tests/lib" "$T/build" "$T/elsewhere" "$T/binpath"
cp "$here/lib/onebit_bin.sh" "$T/tests/lib/"

cat > "$T/tests/probe.sh" <<'EOF'
here=$(cd "$(dirname "$0")" && pwd)
. "$here/lib/onebit_bin.sh"
onebit_resolve "${1:-}" "$here"
echo "resolved: $bin ($bin_source)"
EOF

stub() { printf '#!/bin/sh\nexit 0\n' > "$1"; chmod +x "$1"; }
stub "$T/elsewhere/1bit"
stub "$T/binpath/1bit"

fails=0
check() { # what, want-rc, want-out, want-err-substr
    got_rc=$(env -u ONEBIT_BIN sh "$T/run.sh" 2> "$T/err" > "$T/out"; echo $?)
    if [ "$2" = "$got_rc" ] && [ "$(cat "$T/out")" = "$3" ] \
       && { [ -z "$4" ] && [ ! -s "$T/err" ] || grep -qF "$4" "$T/err"; }; then
        printf 'ok   %s\n' "$1"
    else
        printf 'FAIL %s\n  want rc=%s out=[%s] err~[%s]\n  got  rc=%s out=[%s] err=[%s]\n' \
            "$1" "$2" "$3" "$4" "$got_rc" "$(cat "$T/out")" "$(cat "$T/err")"
        fails=$((fails + 1))
    fi
}
run_case() { # label, want-rc, want-out, want-err-substr, then env assignments, then script args
    label=$1 want_rc=$2 want_out=$3 want_err=$4; shift 4
    envs=""; args=""
    for a in "$@"; do case $a in *=*) envs="$envs $a" ;; *) args="$args \"$a\"" ;; esac; done
    # rebuild the probe with the args baked in, so `env` does not have to pass them
    cat > "$T/run.sh" <<EOF
#!/bin/sh
exec env $envs sh "$T/tests/probe.sh" $args
EOF
    chmod +x "$T/run.sh"
    check "$label" "$want_rc" "$want_out" "$want_err"
}

# 1. A ctest-supplied $1 wins over ONEBIT_BIN and is named as such.
run_case "\$1 wins over ONEBIT_BIN" 0 \
    "binary: $T/elsewhere/1bit (from \$1 (ctest))
resolved: $T/elsewhere/1bit (from \$1 (ctest))" "" \
    ONEBIT_BIN="$T/binpath/1bit" "$T/elsewhere/1bit"

# 2. ONEBIT_BIN wins over the tree build.
run_case "ONEBIT_BIN wins over the tree" 0 \
    "binary: $T/elsewhere/1bit (from ONEBIT_BIN)
resolved: $T/elsewhere/1bit (from ONEBIT_BIN)" "" \
    ONEBIT_BIN="$T/elsewhere/1bit"

# 3. A tree build is found and named.
stub "$T/build/1bit"
run_case "tree build is found" 0 \
    "binary: $T/tests/../build/1bit (from this tree's build)
resolved: $T/tests/../build/1bit (from this tree's build)" ""

# 4. A non-executable path is refused with rc=1, not run and not skipped.
printf 'not a binary\n' > "$T/nonexec"
run_case "non-executable is refused" 1 "" "binary under test is not executable" ONEBIT_BIN="$T/nonexec"

# 5. Nothing anywhere: rc=2 naming what to do, and PATH's 1bit must NOT be used for it.
rm -f "$T/build/1bit"   # case 3 created it; this case is the no-binary-anywhere one
run_case "nothing found exits 2 (PATH ignored)" 2 "" "no 1bit to measure" PATH="$T/binpath:/usr/bin:/bin"

echo "onebit_bin helper: $fails failure(s)"
[ "$fails" = 0 ]
