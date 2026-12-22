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
# tests/lemond_memcap_refusals_test.sh - two init-script refusal paths that the existing
# lemond_memcap_test.sh does not cover, both through the real 10lemonade and the real
# 1bit-memcap against a fake cgroup root (no root, no real /sys/fs/cgroup):
#   1. a cap value inside 1..1048576 but above the box's MemTotal: 1bit-memcap refuses at
#      its MemTotal check, lemond never starts, and the supervise log names the refusal;
#   2. a cgroup root whose cgroup.controllers lacks memory: 1bit-memcap refuses before
#      creating the group, lemond never starts, and the supervise log names the refusal.
# Both arms then stop the supervisor and assert the init script leaves no marker, no
# cgroup and no processes behind. (The init script writes its cap marker before the
# helper runs, so the arms do not require no-marker before stop; stop removes it.)
# Same fixture conventions as tests/lemond_memcap_test.sh (fake-lemond, path-rewritten
# 10lemonade, fake-memcap not used by the arms: the REAL helper is injected).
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
cleanup() { [ "${KEEP:-0}" = 1 ] || rm -rf "${T:?}"; }
trap cleanup EXIT

# ── same fixture machinery as tests/lemond_memcap_test.sh ─────────────────────────────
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
[ $# -gt 0 ] || exit 2
exec "$@"
FM
chmod 755 "$T/fake-memcap"
MEMCAP_LIT='"$MEMCAP"'   # the literal two-line-invocation prefix in 10lemonade
export MEMCAP_LIT
make_fixture() {  # <dir> [extra-subst...]
    d=$1; shift; mkdir -p "$d/loom-cards" "$d/lem" "$d/models"
    cat > "$d/fake-lemond" <<'FL'
#!/bin/sh
echo "lemond $$ $*" >> "$STARTS"
trap 'exit 0' TERM
while :; do sleep 1; done
FL
    chmod 755 "$d/fake-lemond"
    python3 - "$L" "$d/10lemonade" "$d" "$@" <<'PY'
import sys
src, dst, t = sys.argv[1], sys.argv[2], sys.argv[3]
extra = sys.argv[4:]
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
import os
pairs = subs + [tuple(x.split("==", 1)) for x in extra]
RL = os.environ.get("REALMC", "")
for a, b in pairs:
    raw_a = a.replace('${MEMCAP_LIT}', '"$MEMCAP"')
    assert raw_a in s, "missing in 10lemonade: " + raw_a
    s = s.replace(raw_a, b.replace('${MEMCAP_LIT}', '"$MEMCAP"').replace('"$MEMCAP"', RL))
open(dst, "w").write(s)
PY
    chmod 755 "$d/10lemonade"
}
run10() {  # <dir> <cmd> [env...]
    d=$1 c=$2; shift 2
    env STARTS="$d/starts" MEMCAP_LOG="$d/memcap.log" HF_HOME="$d/hf" ONEBIT_MEMCAP="$T/fake-memcap" \
        ONEBIT_SUPERVISE="$SUP" "$@" sh "$d/10lemonade" "$c"
}

# ── arm 1: cap value in range but above MemTotal -> the REAL helper refuses at its
# MemTotal check, lemond never starts and no cgroup is created. MemTotal is faked to
# 64 MiB via --meminfo; 10lemonade itself only validates the number, so the refusal comes
# from 1bit-memcap. The fixture swaps the wrapped helper for the REAL one and injects
# --meminfo/--cgroup-root so no root and no real /sys/fs/cgroup are touched.
TL=$T/lem-overmt
REALMC=$here/os/v3/puppy/embed/usr/local/bin/1bit-memcap
export REALMC
FAKECG=$TL/cg; mkdir -p "$FAKECG"
printf 'memory\n' > "$FAKECG/cgroup.controllers"; : > "$FAKECG/cgroup.subtree_control"
echo 'MemTotal:        65536 kB' > "$TL/meminfo64"          # 64 MiB box
make_fixture "$TL" \
    '${MEMCAP_LIT} --max-mib==${MEMCAP_LIT} --meminfo '"$TL"'/meminfo64 --cgroup-root '"$FAKECG"' --max-mib' \
    '${MEMCAP_LIT} --cleanup==${MEMCAP_LIT} --cleanup --cgroup-root '"$FAKECG"
: > "$TL/starts"; : > "$TL/memcap.log"
echo "ONEBIT_LEMOND_MEMORY_MAX_MB=128" > "$TL/lemond.conf"  # 128 > 64 MiB MemTotal
run10 "$TL" start ONEBIT_MEMCAP=$REALMC > "$TL/start.out" 2>&1; rc=$?
# With 1bit-supervise in the loop the helper's refusal is a crash-looping child, not a
# failed `start` (10lemonade returns 0 once the supervisor is up): wait for the refusal
# in the supervise log (event, bounded), then assert lemond never ran and no cgroup was
# created at the fake root.
wait_for sh -c "grep -q 'REFUSED: --max-mib=128' '$TL/lemond.log' && grep -q 'exceeds MemTotal' '$TL/lemond.log'"
wait_rc=$?
[ "$wait_rc" = 0 ] && [ "$(wc -l < "$TL/starts")" = 0 ] && [ ! -e "$FAKECG/1bit-lemond" ]
check $? "cap=128 over a 64 MiB MemTotal: lemond NEVER runs, no cgroup, supervise log carries the MemTotal refusal"
run10 "$TL" stop ONEBIT_MEMCAP=$REALMC > "$TL/stop.out" 2>&1
dead "$TL/lemond.pid" && dead "$TL/lemond.sup" && [ ! -e "$TL/lemond.memcap" ] && [ ! -e "$FAKECG/1bit-lemond" ]
check $? "MemTotal-refused stop: lemond/supervisor stopped, marker removed, no cgroup left"

# ── arm 2: cgroup root WITHOUT the memory controller -> 1bit-memcap refuses before
# creating the group, lemond never starts and no cgroup is created. Fake cgroup root
# whose cgroup.controllers lacks 'memory'; the real helper takes --cgroup-root, so the
# fixture injects it.
TL2=$T/lem-nocg
NC=$TL2/nocg; mkdir -p "$NC"
printf 'cpuset\n' > "$NC/cgroup.controllers"                # no memory controller
: > "$NC/cgroup.subtree_control"
make_fixture "$TL2" \
    '${MEMCAP_LIT} --max-mib==${MEMCAP_LIT} --meminfo '"$TL2"'/meminfo-big --cgroup-root '"$NC"' --max-mib' \
    '${MEMCAP_LIT} --cleanup==${MEMCAP_LIT} --cleanup --cgroup-root '"$NC"
echo 'MemTotal:       67108864 kB' > "$TL2/meminfo-big"      # 64 GiB box
: > "$TL2/starts"; : > "$TL2/memcap.log"
echo "ONEBIT_LEMOND_MEMORY_MAX_MB=64" > "$TL2/lemond.conf"
run10 "$TL2" start ONEBIT_MEMCAP=$REALMC > "$TL2/start.out" 2>&1; rc=$?
# A root without the memory controller is a hard refusal (1bit-memcap checks
# cgroup.controllers before creating the group), surfacing as a crash-looping child under
# the supervisor: wait for the refusal in the log, then assert no lemond run / no cgroup.
wait_for sh -c "grep -q 'memory controller is not available' '$TL2/lemond.log'"
wait_rc=$?
[ "$wait_rc" = 0 ] && [ "$(wc -l < "$TL2/starts")" = 0 ] && [ ! -e "$NC/1bit-lemond" ]
check $? "no memory controller at the cgroup root: helper REFUSES, lemond NEVER runs, no cgroup"
run10 "$TL2" stop ONEBIT_MEMCAP=$REALMC > "$TL2/stop.out" 2>&1; rc=$?
dead "$TL2/lemond.pid" && dead "$TL2/lemond.sup" && [ ! -e "$TL2/lemond.memcap" ] && [ ! -e "$NC/1bit-lemond" ]
check $? "no-controller stop: lemond/supervisor stopped, marker removed, no cgroup left"

[ "$bad" = 0 ] && { echo "lemond_memcap_refusals_test: ok"; exit 0; }
echo "lemond_memcap_refusals_test: $bad FAILED" >&2
exit 1
