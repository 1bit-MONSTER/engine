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
# Copyright 2026 The 1bit Authors
#
# tests/lemond_memcap_test.sh - engine#3848 follow-up: the opt-in cgroup v2 memory cap for lemond's process
# tree (os/v3/puppy/embed/usr/local/bin/1bit-memcap and the ONEBIT_LEMOND_MEMORY_MAX_MB key in
# /etc/1bit/lemond.conf read by 10lemonade).
#
# Non-root arms: config default OFF / 0 / invalid, command wiring through the supervisor (fake memcap +
# fake lemond), fallback without a supervisor, and the cleanup marker. Root cgroup arms (run when the
# test is root on a pristine cgroup v2 root with the memory controller available; otherwise skipped):
# helper creates 1bit-lemond with memory.high=memory.max=N MiB, memory.oom.group=1, memory.swap.max=0,
# enters it and execs; cleanup kills leftovers/removes it and restores root subtree_control; a real
# 1bit-supervise stays OUTSIDE the cgroup, a fake lemond tree that balloons is killed together
# (oom_group_kill), the supervisor restarts the wrapper into the same cgroup, and a 16 MiB CPU child
# is counted in memory.current while the cap holds. No GPU/GTT/NPU allocation is used here; the cap
# counts cgroup-charged CPU memory, not kernel-side GPU GTT buffers.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
MEMCAP=$here/os/v3/puppy/embed/usr/local/bin/1bit-memcap
SUP=$here/os/v3/puppy/embed/usr/local/bin/1bit-supervise
L=$here/os/v3/puppy/embed/etc/init.d/10lemonade
T=$(mktemp -d) || exit 1
bad=0
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; bad=$((bad + 1)); fi; }
wait_for() {  # CMD...: poll ~8 s
    _n=0
    while [ "$_n" -lt 80 ]; do "$@" && return 0; sleep 0.1 2> /dev/null || sleep 1; _n=$((_n + 1)); done
    return 1
}
alive() { [ -f "$1" ] && _p=$(cat "$1" 2> /dev/null) && [ -n "$_p" ] && kill -0 "$_p" 2> /dev/null; }
dead() { ! [ -f "$1" ] || ! _p=$(cat "$1" 2> /dev/null) || [ -z "$_p" ] || ! kill -0 "$_p" 2> /dev/null; }
running() {  # <pid>: alive and not a zombie (PID 1 reaps OOM-killed orphans asynchronously)
    [ -d "/proc/$1" ] || return 1
    _st=$(sed 's/^[^)]*) //' "/proc/$1/stat" 2> /dev/null | cut -d ' ' -f 1)
    [ -n "$_st" ] && [ "$_st" != Z ]
}
cleanup() {
    if [ "$(id -u)" = 0 ] && [ -d /sys/fs/cgroup/1bit-lemond ]; then
        "$MEMCAP" --cleanup > /dev/null 2>&1 || true
        if [ -d /sys/fs/cgroup/1bit-lemond ]; then
            for p in $(cat /sys/fs/cgroup/1bit-lemond/cgroup.procs 2> /dev/null); do kill -KILL "$p" 2> /dev/null || true; done
            # event: retry rmdir while the killed processes are reaped (no fixed settle sleep)
            _i=0
            while [ -d /sys/fs/cgroup/1bit-lemond ] && [ "$_i" -lt 100 ]; do
                rmdir /sys/fs/cgroup/1bit-lemond 2> /dev/null && break
                sleep 0.05 2> /dev/null || sleep 1
                _i=$((_i + 1))
            done
            rmdir /sys/fs/cgroup/1bit-lemond 2> /dev/null || true
        fi
    fi
    rm -rf "${T:?}"
}
trap cleanup EXIT

# ── helper argument/config validation and cleanup no-op (no root needed) ────────────────────────────
"$MEMCAP" --help > /dev/null 2>&1; check $? "helper --help works"
"$MEMCAP" --max-mib abc -- /bin/true > /dev/null 2>&1; [ $? -ne 0 ]; check $? "helper refuses non-integer --max-mib"
"$MEMCAP" --max-mib 0 -- /bin/true > /dev/null 2>&1; [ $? -ne 0 ]; check $? "helper refuses --max-mib 0"
"$MEMCAP" --max-mib 1048577 -- /bin/true > /dev/null 2>&1; [ $? -ne 0 ]; check $? "helper refuses --max-mib above 1048576"
# bad/empty/missing size must not continue with an empty cap and must not exec the command
"$MEMCAP" --max-mib "" -- /usr/bin/touch "$T/badcmd-empty" > "$T/badsize.out" 2>&1; [ $? -ne 0 ] && [ ! -e "$T/badcmd-empty" ]
check $? "helper refuses empty --max-mib and does not exec the command"
"$MEMCAP" --max-mib 1X -- /usr/bin/touch "$T/badcmd-1x" > "$T/badsize.out" 2>&1; [ $? -ne 0 ] && [ ! -e "$T/badcmd-1x" ]
check $? "helper refuses junk --max-mib 1X and does not exec the command"
"$MEMCAP" --max-mib > "$T/badsize.out" 2>&1; [ $? -ne 0 ]; check $? "helper refuses missing --max-mib value"
# a cap above the box's MemTotal is refused (fake meminfo, as the outside take's arm)
echo 'MemTotal:        65536 kB' > "$T/meminfo64"
"$MEMCAP" --meminfo "$T/meminfo64" --max-mib 65 -- /usr/bin/touch "$T/badcmd-over" > "$T/over.out" 2>&1
[ $? -ne 0 ] && [ ! -e "$T/badcmd-over" ] && grep -q MemTotal "$T/over.out" && grep -q 67108864 "$T/over.out"
check $? "helper refuses --max-mib over MemTotal (names MemTotal and both byte values) and does not exec"
# write order: +memory must hit the parent BEFORE any group/limit is created. A directory at the
# parent's subtree_control path refuses the write even as root.
FC3=$T/fakecg3; mkdir -p "$FC3/cgroup.subtree_control"; printf 'memory\n' > "$FC3/cgroup.controllers"
"$MEMCAP" --cgroup-root "$FC3" --max-mib 64 -- /usr/bin/touch "$T/badcmd-parent" > "$T/parent.out" 2>&1
rc=$?
[ "$rc" != 0 ] && grep -q subtree_control "$T/parent.out" && [ ! -e "$FC3/1bit-lemond" ] && [ ! -e "$T/badcmd-parent" ]
check $? "refused parent +memory write aborts before mkdir/limits (write order) and names subtree_control"
# write failure after mkdir must roll back the created group AND the controller change; a fresh fake
# cgroup root has no memory.swap.max, so the helper dies after mkdir and must leave no group behind
FC4=$T/fakecg4; mkdir -p "$FC4"; printf 'memory\n' > "$FC4/cgroup.controllers"; : > "$FC4/cgroup.subtree_control"
"$MEMCAP" --cgroup-root "$FC4" --max-mib 64 -- /usr/bin/touch "$T/badcmd-fail" > "$T/failgroup.out" 2>&1
rc=$?
sub4=$(tr -d ' \n' < "$FC4/cgroup.subtree_control")
[ "$rc" != 0 ] && grep -q memory.swap.max "$T/failgroup.out" && [ ! -e "$FC4/1bit-lemond" ] &&
    { [ -z "$sub4" ] || [ "$sub4" = "-memory" ]; } && [ ! -e "$T/badcmd-fail" ]
check $? "failure after mkdir leaves no half-made group and restores root subtree_control"
# mkdir failure after enabling +memory also rolls the controller back (a file blocks the group dir)
FC5=$T/fakecg5; mkdir -p "$FC5"; printf 'memory\n' > "$FC5/cgroup.controllers"; : > "$FC5/cgroup.subtree_control"; : > "$FC5/1bit-lemond"
"$MEMCAP" --cgroup-root "$FC5" --max-mib 64 -- /usr/bin/touch "$T/badcmd-mk" > "$T/mkfail.out" 2>&1
rc=$?
sub5=$(tr -d ' \n' < "$FC5/cgroup.subtree_control")
[ "$rc" != 0 ] && grep -q 'cannot create cgroup' "$T/mkfail.out" && [ -f "$FC5/1bit-lemond" ] &&
    { [ -z "$sub5" ] || [ "$sub5" = "-memory" ]; } && [ ! -e "$T/badcmd-mk" ]
check $? "mkdir failure after +memory rolls the controller back and does not build a group"
mkdir -p "$T/emptycg"; echo 'cpu memory' > "$T/emptycg/cgroup.controllers"; : > "$T/emptycg/cgroup.subtree_control"
"$MEMCAP" --cleanup --cgroup-root "$T/emptycg" > /dev/null 2>&1; check $? "helper --cleanup with no cgroup is a no-op"
[ -z "$(cat "$T/emptycg/cgroup.subtree_control")" ]; check $? "cleanup no-op does not enable or alter root subtree_control"

# fake cgroup root (regular files; proves limits/oom.group/swap.max/controller/exec without the kernel)
FC=$T/fakecg; mkdir -p "$FC/1bit-lemond"
printf 'cpu memory\n' > "$FC/cgroup.controllers"; : > "$FC/cgroup.subtree_control"
for f in memory.max memory.high memory.oom.group memory.swap.max cgroup.procs; do : > "$FC/1bit-lemond/$f"; done
MEMCAP_RAN=$T/ran "$MEMCAP" --cgroup-root "$FC" --max-mib 128 -- /bin/sh -c 'echo "$MEMCAP_RAN" > "$MEMCAP_RAN"' > "$T/fake.out" 2> "$T/fake.err"
rc=$?
[ "$rc" = 0 ] && [ "$(cat "$T/ran" 2> /dev/null)" = "$T/ran" ]; check $? "helper sets the cgroup, moves its pid in and execs the command (fake cgroup root)"
[ "$(cat "$FC/1bit-lemond/memory.max")" = 134217728 ] && [ "$(cat "$FC/1bit-lemond/memory.high")" = 134217728 ] &&
    [ "$(cat "$FC/1bit-lemond/memory.oom.group")" = 1 ] && [ "$(cat "$FC/1bit-lemond/memory.swap.max")" = 0 ]
check $? "helper writes memory.max=memory.high=128 MiB, memory.oom.group=1, memory.swap.max=0"
grep -qw memory "$FC/cgroup.subtree_control"; check $? "helper enables +memory in root subtree_control when absent"
grep -q 'CPU/cgroup memory only; GPU GTT' "$T/fake.err"; check $? "helper logs the cap and the UMA/GPU-GTT limit"
# memory.swap.max absent must refuse (otherwise the image's zram swap hides an over-cap tree)
FC2=$T/fakecg2; mkdir -p "$FC2/1bit-lemond"; printf 'memory\n' > "$FC2/cgroup.controllers"; : > "$FC2/cgroup.subtree_control"
for f in memory.max memory.high memory.oom.group cgroup.procs; do : > "$FC2/1bit-lemond/$f"; done
"$MEMCAP" --cgroup-root "$FC2" --max-mib 64 -- /bin/true > /dev/null 2>&1; [ $? -ne 0 ]; check $? "helper refuses when memory.swap.max is missing"

# ── 10lemonade fixture (real script, temp paths) ────────────────────────────────────────────────────
cat > "$T/fake-memcap" <<'FM'
#!/bin/sh
printf '%s\n' "$*" >> "$MEMCAP_LOG"
case ${1:-} in --cleanup) exit 0 ;; esac
while [ $# -gt 0 ]; do
    case $1 in
        --max-mib|--cgroup-root) shift 2 ;;
        --) shift; break ;;
        *) break ;;
    esac
done
[ "${FAKE_MEMCAP_FAIL:-0}" = 1 ] && exit 42
[ $# -gt 0 ] || exit 2
exec "$@"
FM
chmod 755 "$T/fake-memcap"
make_fixture() {  # <dir>
    d=$1; mkdir -p "$d/loom-cards" "$d/lem" "$d/models"
    cat > "$d/fake-lemond" <<'FL'
#!/bin/sh
echo "lemond $$ $*" >> "$STARTS"
trap 'exit 0' TERM
while :; do sleep 1; done
FL
    chmod 755 "$d/fake-lemond"
    python3 - "$L" "$d/10lemonade" "$d" <<'PY'
import sys
src, dst, t = sys.argv[1:]
s = open(src).read()
subs = [
    ("LEMONADE_ONEBIT=/opt/1bit-package/lemond-onebit", "LEMONADE_ONEBIT=%s/fake-lemond" % t),
    ("CONF=/etc/1bit/lemond.conf", "CONF=%s/lemond.conf" % t),
    ("ENVFILE=/etc/1bit/libhsa.env", "ENVFILE=%s/none.env" % t),
    ("LOG=/var/log/lemond-onebit.log", "LOG=%s/lemond.log" % t),
    ("PIDFILE=/run/lemond-onebit.pid", "PIDFILE=%s/lemond.pid" % t),
    ("SUPPID=/run/lemond-onebit-supervisor.pid", "SUPPID=%s/lemond.sup" % t),
    ("CAPMARK=/run/lemond-onebit.memcap", "CAPMARK=%s/lemond.memcap" % t),
    ("COMPANIONS=/usr/local/bin/1bit-loom-companions", "COMPANIONS=%s/no-companions" % t),
    ("COMPANIONS_LOG=/var/log/1bit-loom-companions.log", "COMPANIONS_LOG=%s/comp.log" % t),
    ("COMPANIONS_SUPPID=/run/1bit-loom-companions-supervisor.pid", "COMPANIONS_SUPPID=%s/comp.sup" % t),
    ("COMPANIONS_PIDFILE=/run/1bit-loom-companions.pid", "COMPANIONS_PIDFILE=%s/comp.pid" % t),
    ("LEM=/data/lemonade", "LEM=%s/lem" % t),
    ("MODELS=/data/models", "MODELS=%s/models" % t),
    ("LEM=/var/lib/lemonade", "LEM=%s/lem" % t),
    ("GGML_HRX_JIT_CACHE_DIR=/data/cache/hrx-jit", "GGML_HRX_JIT_CACHE_DIR=%s/cache/hrx-jit" % t),
    ("/opt/1bit-package/bin/resources/server_models.json", "/nonexistent/server_models.json"),
    ("/usr/local/bin/1bit-npu-idle-evict", "/nonexistent/1bit-npu-idle-evict"),
    ("/usr/local/bin/1bit-loom-cards", "/nonexistent/1bit-loom-cards"),
    ("/opt/1bit-package/loom/loom-serve", "/nonexistent/loom-serve"),
    ("/opt/1bit-package/loom-cards", "%s/loom-cards" % t),
    ("/usr/local/bin/1bit-laya", "/nonexistent/1bit-laya"),
]
for a, b in subs:
    assert a in s, "missing in 10lemonade: " + a
    s = s.replace(a, b)
open(dst, "w").write(s)
PY
    chmod 755 "$d/10lemonade"
}
run10() {  # <dir> <cmd> [env...]
    d=$1 c=$2; shift 2
    env STARTS="$d/starts" MEMCAP_LOG="$d/memcap.log" HF_HOME="$d/hf" ONEBIT_MEMCAP="$T/fake-memcap" \
        ONEBIT_SUPERVISE="$SUP" "$@" sh "$d/10lemonade" "$c"
}
# default OFF: no wrapper, no marker, no cleanup call, no cgroup
TL=$T/lem-default; make_fixture "$TL"; : > "$TL/starts"; : > "$TL/memcap.log"
run10 "$TL" start > "$TL/start.out" 2>&1; rc=$?
wait_for alive "$TL/lemond.pid" && alive "$TL/lemond.sup"; r=$?
check $([ "$rc" = 0 ] && [ "$r" = 0 ] && echo 0 || echo 1) "default OFF: lemond starts under the supervisor"
[ "$(wc -l < "$TL/memcap.log")" = 0 ] && [ ! -e "$TL/lemond.memcap" ] && ! grep -q 'memory cap' "$TL/start.out"
check $? "default OFF: 1bit-memcap is not called, no marker and no cap message (no behaviour change)"
run10 "$TL" stop > /dev/null 2>&1; rc=$?
dead "$TL/lemond.pid" && dead "$TL/lemond.sup" && [ "$(wc -l < "$TL/memcap.log")" = 0 ]
check $? "default OFF stop: lemond/supervisor stopped and 1bit-memcap --cleanup is NOT called"
# key 0 / 000 -> same OFF path
for z in 0 000; do
    TL=$T/lem-zero; rm -rf "$TL"; make_fixture "$TL"; : > "$TL/starts"; : > "$TL/memcap.log"
    echo "ONEBIT_LEMOND_MEMORY_MAX_MB=$z" > "$TL/lemond.conf"
    run10 "$TL" start > "$TL/start.out" 2>&1; rc=$?
    wait_for alive "$TL/lemond.pid"; r=$?
    [ "$rc" = 0 ] && [ "$r" = 0 ] && [ "$(wc -l < "$TL/memcap.log")" = 0 ] && [ ! -e "$TL/lemond.memcap" ]
    check $? "ONEBIT_LEMOND_MEMORY_MAX_MB=$z is OFF (no wrapper marker, no cap)"
    run10 "$TL" stop > /dev/null 2>&1
done
# invalid values refused before anything starts
for badv in abc -5 1048577 12x; do
    TL=$T/lem-bad; rm -rf "$TL"; make_fixture "$TL"; : > "$TL/starts"; : > "$TL/memcap.log"
    echo "ONEBIT_LEMOND_MEMORY_MAX_MB=$badv" > "$TL/lemond.conf"
    run10 "$TL" start > "$TL/start.out" 2>&1; rc=$?
    [ "$rc" != 0 ] && [ "$(wc -l < "$TL/starts")" = 0 ] && [ "$(wc -l < "$TL/memcap.log")" = 0 ] &&
        [ ! -e "$TL/lemond.memcap" ] && grep -q 'refusing to start lemond' "$TL/start.out"
    check $? "invalid ONEBIT_LEMOND_MEMORY_MAX_MB=$badv is refused before lemond starts"
done
# key 128: wrapper is passed as the supervisor's child command, then stop runs cleanup
TL=$T/lem-cap; make_fixture "$TL"; : > "$TL/starts"; : > "$TL/memcap.log"
echo "ONEBIT_LEMOND_MEMORY_MAX_MB=128" > "$TL/lemond.conf"
run10 "$TL" start > "$TL/start.out" 2>&1; rc=$?
wait_for alive "$TL/lemond.pid" && alive "$TL/lemond.sup"; r=$?
check $([ "$rc" = 0 ] && [ "$r" = 0 ] && echo 0 || echo 1) "cap=128: lemond starts under the supervisor with 1bit-memcap as child command"
grep -q -- '--max-mib 128 --' "$TL/lemond.log" && grep -q -- '--max-mib 128 --' "$TL/memcap.log" &&
    grep -q 'started under 1bit-supervise .*memory cap 128 MiB via 1bit-memcap' "$TL/start.out" &&
    [ "$(cat "$TL/lemond.memcap" 2>/dev/null)" = 128 ]
check $? "cap=128: supervisor command carries '1bit-memcap --max-mib 128 -- lemond', marker 128, start message names the cap"
run10 "$TL" stop > /dev/null 2>&1; rc=$?
dead "$TL/lemond.pid" && dead "$TL/lemond.sup" && [ ! -e "$TL/lemond.memcap" ] && grep -q -- '--cleanup' "$TL/memcap.log"
check $? "cap stop: supervisors/lemond gone, marker removed, 1bit-memcap --cleanup called"
# leading zeros normalised, and fallback without a supervisor still wraps/handles cleanup
TL=$T/lem-fallback; make_fixture "$TL"; : > "$TL/starts"; : > "$TL/memcap.log"
echo "ONEBIT_LEMOND_MEMORY_MAX_MB=00256" > "$TL/lemond.conf"
run10 "$TL" start ONEBIT_SUPERVISE=/nonexistent > "$TL/start.out" 2>&1; rc=$?
wait_for alive "$TL/lemond.pid"
grep -q -- '--max-mib 256 --' "$TL/memcap.log" && grep -q 'started under 1bit-memcap (pid .*cap 256 MiB' "$TL/start.out"
check $? "no-supervisor fallback: 00256 normalised to 256, lemond runs under 1bit-memcap"
run10 "$TL" stop ONEBIT_SUPERVISE=/nonexistent > /dev/null 2>&1
dead "$TL/lemond.pid" && [ ! -e "$TL/lemond.memcap" ] && grep -q -- '--cleanup' "$TL/memcap.log"
check $? "no-supervisor fallback stop kills lemond and runs cleanup"
# the image build installs the wrapper and asserts it in the packed SFS
grep -q 'install -D -m 755 /recipe/embed/usr/local/bin/1bit-memcap' "$here/os/v3/puppy/container-build.sh" &&
    grep -q 'usr/local/bin/1bit-memcap' "$here/os/v3/puppy/container-build.sh"
check $? "container-build installs 1bit-memcap and lists it in the packed-image check"
# missing helper with cap configured is refused, never silently uncapped
TL=$T/lem-missing; make_fixture "$TL"; : > "$TL/starts"
echo "ONEBIT_LEMOND_MEMORY_MAX_MB=128" > "$TL/lemond.conf"
run10 "$TL" start ONEBIT_MEMCAP=/nonexistent/1bit-memcap > "$TL/start.out" 2>&1; rc=$?
[ "$rc" != 0 ] && [ "$(wc -l < "$TL/starts")" = 0 ] && grep -q 'missing or not executable' "$TL/start.out"
check $? "cap configured but helper missing: refused, not started uncapped"
# default OFF stop on a process started without cap does not call even a present helper (no marker)
TL=$T/lem-nomark; make_fixture "$TL"; : > "$TL/starts"; : > "$TL/memcap.log"
run10 "$TL" start > /dev/null 2>&1; wait_for alive "$TL/lemond.pid"
run10 "$TL" stop > /dev/null 2>&1
[ "$(wc -l < "$TL/memcap.log")" = 0 ]
check $? "no marker -> stop never calls 1bit-memcap (default OFF stop is unchanged)"

# ── real cgroup v2 rig (root, pristine root cgroup, memory controller) ──────────────────────────────
if [ "$(id -u)" != 0 ]; then
    echo "skip real cgroup rig: not root"
elif [ ! -r /sys/fs/cgroup/cgroup.controllers ] || ! grep -qw memory /sys/fs/cgroup/cgroup.controllers; then
    echo "skip real cgroup rig: no cgroup v2 memory controller at /sys/fs/cgroup"
elif [ -n "$(cat /sys/fs/cgroup/cgroup.subtree_control 2> /dev/null | tr -d ' \n')" ] ||
     [ -n "$(find /sys/fs/cgroup -mindepth 1 -maxdepth 1 -type d 2> /dev/null)" ]; then
    echo "skip real cgroup rig: root cgroup is not pristine (has controllers/children)"
elif ! ( mkdir /sys/fs/cgroup/1bit-memcap-probe-$$ 2> /dev/null &&
         rmdir /sys/fs/cgroup/1bit-memcap-probe-$$ 2> /dev/null ); then
    echo "skip real cgroup rig: /sys/fs/cgroup is not writable (e.g. read-only container cgroupfs)"
elif ! ( printf '+memory\n' > /sys/fs/cgroup/cgroup.subtree_control 2> /dev/null &&
         printf -- '-memory\n' > /sys/fs/cgroup/cgroup.subtree_control 2> /dev/null ); then
    echo "skip real cgroup rig: /sys/fs/cgroup/cgroup.subtree_control is not writable"
elif ! command -v python3 > /dev/null 2>&1; then
    echo "skip real cgroup rig: no python3"
else
    RW=$T/rig; mkdir -p "$RW"
    # 1) cleanup kills a process left in the cgroup and removes it, restoring subtree_control
    "$MEMCAP" --max-mib 64 -- /bin/sleep 100 > "$RW/first.out" 2> "$RW/first.err" &
    sp=$!
    wait_for sh -c "grep -qx '$sp' /sys/fs/cgroup/1bit-lemond/cgroup.procs 2>/dev/null"
    r=$?
    [ "$r" = 0 ] || cat "$RW/first.err" 2> /dev/null
    check $r "rig: helper moved sleep $sp into /sys/fs/cgroup/1bit-lemond"
    [ "$(cat /sys/fs/cgroup/1bit-lemond/memory.max)" = 67108864 ] &&
        [ "$(cat /sys/fs/cgroup/1bit-lemond/memory.high)" = 67108864 ] &&
        [ "$(cat /sys/fs/cgroup/1bit-lemond/memory.oom.group)" = 1 ] &&
        [ "$(cat /sys/fs/cgroup/1bit-lemond/memory.swap.max)" = 0 ]
    check $? "rig: packed cgroup has memory.high=memory.max=64 MiB, oom.group=1, swap.max=0"
    "$MEMCAP" --cleanup > "$RW/cleanup.log" 2>&1; rc=$?
    wait "$sp" 2> /dev/null || true
    dead_p=0; kill -0 "$sp" 2> /dev/null && dead_p=1
    [ "$rc" = 0 ] && [ "$dead_p" = 0 ] && [ ! -e /sys/fs/cgroup/1bit-lemond ] &&
        [ -z "$(cat /sys/fs/cgroup/cgroup.subtree_control | tr -d ' \n')" ]
    check $? "rig: cleanup killed the cgroup process, removed 1bit-lemond and restored empty subtree_control"
    # 2) supervisor OUTSIDE, lemond tree inside: first run balloons (parent+child), oom.group kills all,
    #    supervisor restarts the wrapper which rejoins the same cgroup, second run 16 MiB is counted
    cat > "$RW/fake-lemond.py" <<'PY'
#!/usr/bin/env python3
import os, signal, subprocess, sys, time
w = sys.argv[1]
starts = os.path.join(w, 'starts')
n = 0
try: n = int(open(starts).read().strip())
except Exception: pass
n += 1
open(starts, 'w').write(str(n))
open(os.path.join(w, 'run%d.pid' % n), 'w').write(str(os.getpid()))
if n == 1:
    # child inherits the cgroup; parent also holds 16 MiB; together they try 176 MiB > 64 MiB cap
    subprocess.Popen(['/usr/bin/python3', '-c',
        'import os,time; open(os.path.join(%r, "child.pid"), "w").write(str(os.getpid())); '
        'b=bytearray(160*1024*1024); [b.__setitem__(i,1) for i in range(0,len(b),4096)]; time.sleep(60)' % w])
    b = bytearray(16*1024*1024)
    for i in range(0, len(b), 4096): b[i] = 1
    time.sleep(60)
else:
    b = bytearray(16*1024*1024)
    for i in range(0, len(b), 4096): b[i] = 1
    open(os.path.join(w, 'ready'), 'w').write(str(os.getpid()))
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    while True: time.sleep(1)
PY
    chmod 755 "$RW/fake-lemond.py"
    "$SUP" --name lemond --log "$RW/sup.log" --pidfile "$RW/sup.pid" --child-pidfile "$RW/lemond.pid" \
        --delay 0 -- "$MEMCAP" --max-mib 64 -- /usr/bin/python3 "$RW/fake-lemond.py" "$RW" \
        > "$RW/sup.out" 2>&1 &
    sup_pid=$!
    wait_for sh -c "test -f '$RW/ready' && test \"\$(cat '$RW/starts' 2>/dev/null)\" = 2"; ready=$?
    check $ready "rig: ballooning lemond tree was OOM-killed and the supervisor restarted it (2 starts)"
    # event: wait until the cgroup counters and supervisor log show the OOM-group kill and the restarted 16 MiB
    # tree (no fixed settle sleep). A slow/loaded host only stretches the bounded poll.
    rig_settled() {
        _ev=$(cat /sys/fs/cgroup/1bit-lemond/memory.events 2> /dev/null | tr '\n' ' ')
        _og=$(printf '%s\n' "$_ev" | sed -n 's/.*oom_group_kill \([0-9]*\).*/\1/p')
        _okg=$(printf '%s\n' "$_ev" | sed -n 's/.*oom_kill \([0-9]*\).*/\1/p')
        _cur=$(cat /sys/fs/cgroup/1bit-lemond/memory.current 2> /dev/null)
        _swp=$(cat /sys/fs/cgroup/1bit-lemond/memory.swap.current 2> /dev/null)
        [ "${_og:-0}" -ge 1 ] && [ "${_okg:-0}" -ge 2 ] && [ -n "$_cur" ] &&
            [ "$_cur" -gt 16777216 ] && [ "$_cur" -le 67108864 ] && [ "$_swp" = 0 ] &&
            grep -q 'child exited rc=137 .*restart 1/5' "$RW/sup.log"
    }
    wait_for rig_settled
    ev=$(cat /sys/fs/cgroup/1bit-lemond/memory.events 2> /dev/null | tr '\n' ' ')
    og=$(printf '%s\n' "$ev" | sed -n 's/.*oom_group_kill \([0-9]*\).*/\1/p')
    okg=$(printf '%s\n' "$ev" | sed -n 's/.*oom_kill \([0-9]*\).*/\1/p')
    lp2=$(cat "$RW/run2.pid" 2> /dev/null); cp1=$(cat "$RW/child.pid" 2> /dev/null)
    cur=$(cat /sys/fs/cgroup/1bit-lemond/memory.current 2> /dev/null)
    swp=$(cat /sys/fs/cgroup/1bit-lemond/memory.swap.current 2> /dev/null)
    sup_cg=$(cat "/proc/$sup_pid/cgroup" 2>/dev/null | head -1)
    lp_cg=$(cat "/proc/$lp2/cgroup" 2>/dev/null | head -1)
    echo "measured CPU cap rig: memory.current=${cur} B, swap.current=${swp} B, oom_kill=${okg:-?}, oom_group_kill=${og:-?}; supervisor cgroup='$sup_cg', lemond2 cgroup='$lp_cg'"
    sup_ok=0; case $sup_cg in */1bit-lemond) sup_ok=1 ;; esac
    r=0
    if [ "${og:-0}" -lt 1 ] || [ "${okg:-0}" -lt 2 ]; then r=1; fi
    [ -n "$lp2" ] && running "$lp2" || r=1
    [ -n "$cp1" ] && ! running "$cp1" || r=1
    case $lp_cg in */1bit-lemond) ;; *) r=1 ;; esac
    [ "$sup_ok" = 0 ] || r=1
    [ -n "$cur" ] && [ "$cur" -gt 16777216 ] && [ "$cur" -le 67108864 ] || r=1
    [ "$swp" = 0 ] || r=1
    grep -q 'child exited rc=137 .*restart 1/5' "$RW/sup.log" || r=1
    check $r "rig: oom.group killed parent+child together, supervisor stayed outside and restarted; CPU 16 MiB counted, swap=0"
    "$SUP" --stop "$RW/sup.pid" > /dev/null 2>&1
    wait "$sup_pid" 2> /dev/null || true
    wait_for dead "$RW/lemond.pid"
    "$MEMCAP" --cleanup > /dev/null 2>&1; rc=$?
    [ "$rc" = 0 ] && [ ! -e /sys/fs/cgroup/1bit-lemond ] &&
        [ -z "$(cat /sys/fs/cgroup/cgroup.subtree_control | tr -d ' \n')" ] && dead "$RW/sup.pid"
    check $? "rig: stop removes 1bit-lemond and restores root subtree_control; no process left"
fi

[ "$bad" = 0 ] && { echo "lemond_memcap_test: ok"; exit 0; }
echo "lemond_memcap_test: $bad FAILED" >&2
exit 1
