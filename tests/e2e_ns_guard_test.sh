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
# engine#3939: the private-mount-namespace guard the end-to-end loop tests re-enter through must not be disarmable by the
# environment. The rule they used to carry was `if [ -z "${ONEBIT_E2E_NS:-}" ]`, so a caller that already exported
# ONEBIT_E2E_NS=1 - a wrapper, a CI step, a profile, an earlier test in the same job - skipped the unshare and ran
# update_e2e_loop / stick_update_e2e_loop's destructive body (loop devices, mounts over /data, /proc/cmdline, /var/log)
# in the host's namespace while still printing `ok`.
#
# The arms, and why each one is here rather than implied by the others:
#   inherited   a caller with ONEBIT_E2E_NS=1 already in its environment still gets a re-entry, and the mount the
#               re-entered body makes cannot be seen from the caller. This is the ask on #3939; it is the one arm that
#               fails against the old rule.
#   legacy      the same child, under the old rule, DOES leave its mount in the caller's namespace. Without this the
#               first arm would only prove that "a mount happened", not that the mount was private - this is the
#               difference being measured, spelled out on the box it is measured on.
#   twice       the guard called a second time from inside the namespace it already created does nothing: the check
#               reads /proc and must not re-exec in a loop when the answer is already `private`.
#   wired       both loop tests source the shared guard and no longer branch on the variable themselves, so a future
#               edit cannot reinstate the inherited-variable rule in one file and be caught by nothing.
#
# The mount arms need root AND a kernel that lets the process unshare (a container without CAP_SYS_ADMIN does not, which
# is the CI runner). The `wired` arm runs everywhere; when the mount arms cannot run the row reports 77 (skip), and a
# failure found by the `wired` arm is still a failure - it is reported as one, never as a skip.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
guard=$here/tests/e2e_ns.sh
bad=0
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; bad=$((bad + 1)); fi; }

[ -f "$guard" ] || { echo "FAIL no $guard"; exit 1; }
. "$guard"

# ── wired: the two loop tests go through the shared guard, and carry no inherited-variable rule of their own ──────────
for t in update_e2e_loop stick_update_e2e_loop; do
    f=$here/tests/${t}_test.sh
    [ -f "$f" ] || { echo "FAIL no $f"; exit 1; }
    if grep -q 'ONEBIT_E2E_NS:-' "$f"; then
        check 1 "$t no longer decides its re-entry on \${ONEBIT_E2E_NS:-}"
    else
        check 0 "$t no longer decides its re-entry on \${ONEBIT_E2E_NS:-}"
    fi
    if grep -q '^\. "$here/tests/e2e_ns.sh"$' "$f" && grep -q '^e2e_require_private_mntns "\$@"$' "$f"; then
        check 0 "$t sources tests/e2e_ns.sh and calls the guard"
    else
        check 1 "$t sources tests/e2e_ns.sh and calls the guard"
    fi
done

if [ "$(id -u)" != 0 ]; then
    # a failure found above is a failure, not a skip: the skip only covers the arms that cannot run here
    if [ "$bad" != 0 ]; then
        echo "FAIL e2e_ns_guard: $bad arm(s) failed (the mount arms were not run: needs root)"
        exit 1
    fi
    echo "SKIP e2e_ns_guard: the mount arms need root (a private mount namespace)"
    exit 77
fi
for t in unshare mount readlink awk; do
    command -v "$t" > /dev/null 2>&1 || { echo "SKIP e2e_ns_guard: needs $t"; exit 77; }
done
# Root is not enough: a container without CAP_SYS_ADMIN cannot unshare, and that is the CI runner. The static arms
# above have already run and been counted by then, so their coverage does not depend on the box's capabilities.
if ! e2e_mntns_probe; then
    if [ "$bad" != 0 ]; then
        echo "FAIL e2e_ns_guard: $bad arm(s) failed (the mount arms were not run: $E2E_NS_WHY)"
        exit 1
    fi
    echo "SKIP e2e_ns_guard: this environment cannot create a mount namespace ($E2E_NS_WHY); the 3 mount arms were not run"
    exit 77
fi

w=$(mktemp -d "${ONEBIT_E2E_TMP:-/var/tmp}/e2e-ns-guard.XXXXXX") || exit 1
cleanup() {
    for m in "$w"/*; do
        [ -d "$m" ] && awk -v p="$m" '$2 == p { found = 1 } END { exit !found }' /proc/mounts && umount -l "$m" 2> /dev/null
    done
    rm -rf "$w"
}
trap cleanup EXIT
# mounted DIR: DIR is a mount point in THIS namespace
mounted() { awk -v p="$1" '$2 == p { found = 1 } END { exit !found }' /proc/mounts; }

# the child follows the real guard, then leaves a mount behind in whatever namespace it ended up in
cat > "$w/child.sh" <<'CHILD'
#!/bin/sh
here=$1
probe=$2
. "$here/tests/e2e_ns.sh"
e2e_require_private_mntns "$@"
mkdir -p "$probe" || exit 3
mount -t tmpfs none "$probe" || exit 3
: > "$probe/inside"
echo "child: in mount namespace $(readlink /proc/self/ns/mnt), parent is in $(readlink "/proc/${PPID}/ns/mnt")"
CHILD

# the same child under the rule #3939 removed, kept only to measure the difference
cat > "$w/legacy.sh" <<'LEGACY'
#!/bin/sh
probe=$2
if [ -z "${ONEBIT_E2E_NS:-}" ]; then
    ONEBIT_E2E_NS=1 exec unshare -m --propagation private sh "$0" "$@"
fi
mkdir -p "$probe" || exit 3
mount -t tmpfs none "$probe" || exit 3
: > "$probe/inside"
LEGACY

# ── inherited: ONEBIT_E2E_NS=1 already exported must not disarm the guard ─────────────────────────────────────────────
probe=$w/inherited
mkdir -p "$probe"
ONEBIT_E2E_NS=1 sh "$w/child.sh" "$here" "$probe"
rc=$?
check "$rc" "an inherited ONEBIT_E2E_NS=1 still re-enters the private mount namespace (child exit $rc)"
mounted "$probe"
check $((1 - $?)) "the caller's namespace does not have the re-entered body's mount"
[ -e "$probe/inside" ]
check $((1 - $?)) "the caller cannot see the file the re-entered body wrote"

# ── legacy: what the removed rule did with the same inheritance ──────────────────────────────────────────────────────
legacy=$w/legacy
mkdir -p "$legacy"
ONEBIT_E2E_NS=1 sh "$w/legacy.sh" "$here" "$legacy"
rc=$?
check "$rc" "the old rule's child exits cleanly too (exit $rc)"
if mounted "$legacy"; then
    check 0 "the old rule leaves the mount in the caller's namespace - so the arm above measures the fix"
    umount -l "$legacy" 2> /dev/null
else
    check 1 "the old rule leaves the mount in the caller's namespace - so the arm above measures the fix"
fi

# ── twice: inside its own private namespace the guard is a no-op, not another re-exec ────────────────────────────────
cat > "$w/twice.sh" <<'TWICE'
#!/bin/sh
. "$1/tests/e2e_ns.sh"
e2e_require_private_mntns "$@"
first=$(readlink /proc/self/ns/mnt)
e2e_require_private_mntns "$@"
second=$(readlink /proc/self/ns/mnt)
[ "$first" = "$second" ] || { echo "child: the second call moved us, $first -> $second"; exit 4; }
echo "child: stayed in $first across both calls"
TWICE
ONEBIT_E2E_NS=1 sh "$w/twice.sh" "$here"
check "$?" "a second call inside the private namespace does not re-enter again"

echo
if [ "$bad" = 0 ]; then
    echo "ok   e2e_ns_guard"
    exit 0
fi
echo "FAIL e2e_ns_guard: $bad arm(s) failed"
exit 1
