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
# tests/daemon_supervise_test.sh - the crash supervisor (os/v3/puppy/embed/usr/local/bin/1bit-supervise) and the two
# init scripts that run their daemons under it: 10lemonade (lemond + the Loom companions watcher) and 24onboard-webapp
# (the web app proxy). 1bit OS boots under BusyBox init (no systemd, no runsv): a daemon started once stayed dead
# after a crash (measured: kill -TERM lemond -> 152 s no new pid, 502 from the page until a manual init restart).
#
# No root, no device, no real daemon: the helper runs against fake scripts, and the init scripts are copied with
# their paths rewritten into a temp dir (the efivars_pstore_test.sh pattern). The 1bit-supervise helper itself is run
# from the repo (ONEBIT_SUPERVISE), so the init scripts are the ones shipped, byte for byte apart from the rewritten paths.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
SUP=$here/os/v3/puppy/embed/usr/local/bin/1bit-supervise
L=$here/os/v3/puppy/embed/etc/init.d/10lemonade
W=$here/os/v3/puppy/embed/etc/init.d/24onboard-webapp
T=$(mktemp -d) || exit 1
bad=0
cleanup() {
    for f in "$T"/h1/*.sup "$T"/lem/*.sup "$T"/web/*.sup; do
        [ -f "$f" ] && "$SUP" --stop "$f" > /dev/null 2>&1
    done
    rm -rf "${T:?}"
}
trap cleanup EXIT
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; bad=$((bad + 1)); fi; }
wait_for() {  # CMD...: poll up to 60 s (600 x 0.1) - a wait on a state/log line, not a fixed sleep; generous so a
              # loaded CI runner (ctest -j) never turns a slow scheduler into a failure
    _n=0
    while [ "$_n" -lt 600 ]; do
        "$@" && return 0
        sleep 0.1 2> /dev/null || sleep 1
        _n=$((_n + 1))
    done
    return 1
}
wait_for_slow() {  # CMD...: the same poll with a 120 s deadline, for a daemon the init script starts under
                   # `nice -n 10` on a loaded runner (ctest -j 4 on 4 vCPUs); a state poll, never a fixed sleep
    _n=0
    while [ "$_n" -lt 1200 ]; do
        "$@" && return 0
        sleep 0.1 2> /dev/null || sleep 1
        _n=$((_n + 1))
    done
    return 1
}
# /proc/<pid>/stat is "pid (comm) state ..."; comm may hold spaces or ')' - the state is the field after the last ") ".
# A zombie (unreaped dead process) is NOT alive: busybox init reaps on the image, a CI container's PID 1 may not.
pid_state() { [ -r "/proc/$1/stat" ] || return 0; sed 's/.*) //' "/proc/$1/stat" 2> /dev/null | cut -d ' ' -f 1; }
alive() {
    [ -f "$1" ] && _p=$(cat "$1" 2> /dev/null) && [ -n "$_p" ] || return 1
    _s=$(pid_state "$_p"); [ -n "$_s" ] && [ "$_s" != Z ]
}
dead() {
    if ! [ -f "$1" ]; then return 0; fi
    _p=$(cat "$1" 2> /dev/null)
    if [ -z "$_p" ]; then return 0; fi
    _s=$(pid_state "$_p"); [ -z "$_s" ] || [ "$_s" = Z ]
}
count() { grep -c . "$1" 2> /dev/null || true; }
proxy_procs() {  # live fake-proxy processes by their exact argv (interpreter + script path), never a pattern
    # match: `pgrep -f <path>` can match a shell whose command line merely mentions the path (a harness, a
    # retry wrapper), and then the check reads its own launcher as a leaked proxy.
    _n=0
    for _p in /proc/[0-9]*; do
        _id=${_p#/proc/}
        [ "$_id" = "$$" ] && continue
        _cl=$(tr '\0' '\n' < "$_p/cmdline" 2> /dev/null) || continue
        _a1=$(printf '%s\n' "$_cl" | sed -n 1p)
        _a2=$(printf '%s\n' "$_cl" | sed -n 2p)
        case $_a1 in *python3*) [ "$_a2" = "$TW/fake-proxy" ] && _n=$((_n + 1)) ;; esac
    done
    echo "$_n"
}

# helper: one script that behaves by MODE (run = stay until TERM, exit = exit at once with RC)
feed_fake_daemon() {  # <path>
    cat > "$1" <<'FAKED'
#!/bin/sh
echo "start $$ argv1=[${1:-}]" >> "$STARTS"
echo "daemon OUT $$"
echo "daemon ERR $$" >&2
case ${MODE:-run} in
    exit) exit "${RC:-1}" ;;
    ignore) trap '' TERM; while :; do sleep 1; done ;;
    *) trap 'exit 0' TERM; while :; do sleep 1; done ;;
esac
FAKED
    chmod +x "$1"
}

# ── the helper on its own: restart a daemon that exits, stop cleanly, give up on a crash loop ─────────────────────
feed_fake_daemon "$T/daemon"
T1=$T/h1; mkdir -p "$T1"
STARTS=$T1/starts MODE=run "$SUP" --name t1 --log "$T1/log" --pidfile "$T1/sup" --child-pidfile "$T1/pid" --delay 0 -- "$T/daemon" "two words" >> "$T1/std.log" 2>&1 &
sup1=$!
wait_for alive "$T1/pid"; check $? "helper: starts the daemon, writes supervisor and child pidfiles"
c1=$(cat "$T1/pid" 2> /dev/null)
[ "$(cat "$T1/sup" 2> /dev/null)" = "$sup1" ]
check $? "helper: the pidfile holds the supervisor's own pid ($sup1)"
[ "$(sed 's/.*) //' "/proc/$c1/stat" 2> /dev/null | cut -d ' ' -f 2)" = "$sup1" ]
check $? "helper: the child is a direct child of the supervisor (ppid = supervisor pid)"
grep -q "start $c1 argv1=\[two words\]" "$T1/starts"
check $? "helper: an argument with spaces reaches the child as ONE argument (no sh -c, argv kept)"
# a pidfile holding a live pid refuses the start (and the running pair is not touched)
"$SUP" --name t1b --log "$T1/live.log" --pidfile "$T1/sup" -- "$T/daemon" > /dev/null 2>&1; rc=$?
[ "$rc" = 1 ] && grep -q "refusing to start: pidfile .* holds live pid $sup1" "$T1/live.log" && alive "$T1/pid" && kill -0 "$sup1" 2> /dev/null
check $? "helper: a pidfile holding a live pid refuses the start with exit 1, first pair untouched (rc $rc)"
# a stale pidfile (pid gone) is replaced and said
echo 999999 > "$T1/stale.pid"
STARTS=$T1/starts.s MODE=run "$SUP" --name t1c --log "$T1/stale.log" --pidfile "$T1/stale.pid" --child-pidfile "$T1/stale.child" --delay 0 -- "$T/daemon" > /dev/null 2>&1 &
wait_for sh -c "test \"\$(cat '$T1/stale.pid' 2>/dev/null)\" != 999999 && grep -q . '$T1/stale.child' 2>/dev/null"
[ "$(cat "$T1/stale.pid" 2> /dev/null)" != 999999 ] && grep -q "replacing stale pidfile" "$T1/stale.log" && alive "$T1/stale.pid"
check $? "helper: a stale pidfile is replaced and the replacement logged"
"$SUP" --stop "$T1/stale.pid" > /dev/null 2>&1
wait_for grep -q "daemon ERR $c1" "$T1/std.log"
grep -q "daemon OUT $c1" "$T1/std.log" && grep -q "daemon ERR $c1" "$T1/std.log"
check $? "helper: the daemon's stdout AND stderr reach the log the init script redirected the supervisor to (fd 2 not /dev/null)"
kill -9 "$c1" 2> /dev/null
wait_for sh -c "test \"\$(cat '$T1/pid' 2>/dev/null)\" != '$c1' && kill -0 \"\$(cat '$T1/pid' 2>/dev/null)\" 2>/dev/null"
check $? "helper: a killed daemon (SIGKILL) is restarted (new child pid, alive)"
wait_for sh -c "[ \"\$(wc -l < '$T1/starts')\" -ge 2 ]"
[ "$(count "$T1/starts")" = 2 ] && grep -q "child exited rc=137 after .*s; restart 1/5 in 120s" "$T1/log"
check $? "helper: the restart is counted and logged (restart 1/5, rc 137)"
c2=$(cat "$T1/pid" 2> /dev/null)
"$SUP" --stop "$T1/sup"; rc=$?
! alive "$T1/sup" && dead "$T1/pid" && [ ! -e "$T1/sup" ] && [ ! -e "$T1/pid" ] && [ "$rc" = 0 ] &&
    grep -q "stopped (pid $c2)" "$T1/log"
check $? "helper: --stop stops the supervisor and its child, removes the pidfiles, logs the stop (rc $rc)"
sleep 1; [ "$(count "$T1/starts")" = 2 ]
check $? "helper: nothing comes back after the stop"
: > "$T1/starts"
STARTS=$T1/starts MODE=exit RC=3 ONEBIT_SUPERVISE_MAX=3 ONEBIT_SUPERVISE_WINDOW=60 ONEBIT_SUPERVISE_DELAY=0 \
    "$SUP" --name t2 --log "$T1/crash.log" --pidfile "$T1/crash.sup" -- "$T/daemon" > /dev/null 2>&1 &
sup2=$!
wait "$sup2"; rc=$?
[ "$rc" = 75 ] && [ "$(count "$T1/starts")" = 4 ] && grep -q "restart 3/3" "$T1/crash.log" &&
    grep -q "crash loop: 3 restart(s) within 60s" "$T1/crash.log" && [ ! -e "$T1/crash.sup" ]
check $? "helper: a daemon that keeps crashing gets MAX=3 restarts, then the supervisor logs the crash loop and exits 75 (rc $rc, $(count "$T1/starts") runs)"
"$SUP" --stop "$T/nonexistent.pid"; check $? "helper: --stop on a missing pidfile is not an error"

# TERM-ignoring child: TERM forwarded, then KILL after the grace (1 s here), no orphan, supervisor exits 0
T3=$T/h3; mkdir -p "$T3"
STARTS=$T3/starts MODE=ignore ONEBIT_SUPERVISE_GRACE_S=1 ONEBIT_SUPERVISE_TICK_S=0.05 \
    "$SUP" --name t3 --log "$T3/log" --pidfile "$T3/sup" --child-pidfile "$T3/pid" --delay 0 -- "$T/daemon" > /dev/null 2>&1 &
sp3=$!
wait_for alive "$T3/pid"
c3=$(cat "$T3/pid" 2> /dev/null)
t0=$(date +%s)
kill -TERM "$sp3"
wait "$sp3"; rc=$?
t1=$(date +%s)
! kill -0 "$c3" 2> /dev/null && [ "$rc" = 0 ] && ! alive "$sp3" && [ ! -e "$T3/sup" ] && [ ! -e "$T3/pid" ] &&
    grep -q "stopped (pid $c3)" "$T3/log" && [ $((t1 - t0)) -ge 1 ] && [ $((t1 - t0)) -le 8 ]
check $? "helper: a TERM-ignoring child gets TERM, then KILL after the grace (1 s): no orphan, pidfile gone, exit 0 (rc $rc, $((t1 - t0))s)"
sleep 1; [ "$(count "$T3/starts")" = 1 ]
check $? "helper: no restart after the stop of a TERM-ignoring child"

# backoff list: the 1 s first entry is honoured (restart 1 sleeps 1 s, restart 2 sleeps 0.2 s)
T4=$T/h4; mkdir -p "$T4"
t0=$(date +%s)
STARTS=$T4/starts MODE=exit RC=1 ONEBIT_SUPERVISE_DELAY= "$SUP" --name t4 --log "$T4/log" --pidfile "$T4/sup" \
    --max 2 --window 60 --backoff 1,0.2 -- "$T/daemon" > /dev/null 2>&1 &
sp4=$!
wait "$sp4"; rc=$?
t1=$(date +%s)
[ "$rc" = 75 ] && [ "$(count "$T4/starts")" = 3 ] && [ $((t1 - t0)) -ge 1 ] && grep -q "restart 2/2" "$T4/log"
check $? "helper: --backoff 1,0.2 pauses 1 s then 0.2 s (3 runs, give-up 75 in $((t1 - t0))s, rc $rc)"

# stop during the backoff pause takes effect at once (30 s list entry): exit 0, no further run
T5=$T/h5; mkdir -p "$T5"
STARTS=$T5/starts MODE=exit RC=1 "$SUP" --name t5 --log "$T5/log" --pidfile "$T5/sup" --child-pidfile "$T5/pid" \
    --max 5 --window 60 --backoff 30 -- "$T/daemon" > /dev/null 2>&1 &
sp5=$!
wait_for sh -c "grep -q . '$T5/starts' 2>/dev/null" && wait_for sh -c "grep -q 'restart 1/5' '$T5/log' 2>/dev/null"
t0=$(date +%s)
kill -TERM "$sp5"
wait "$sp5"; rc=$?
t1=$(date +%s)
[ "$rc" = 0 ] && [ $((t1 - t0)) -le 8 ] && [ "$(count "$T5/starts")" = 1 ] && [ ! -e "$T5/sup" ] && [ ! -e "$T5/pid" ] &&
    grep -q "stopped during the restart pause: no restart" "$T5/log"
check $? "helper: stop during a 30 s backoff pause exits at once (exit 0 in $((t1 - t0))s, no second run, pidfiles gone)"

# SIGHUP is a clean stop too
T6=$T/h6; mkdir -p "$T6"
STARTS=$T6/starts MODE=run "$SUP" --name t6 --log "$T6/log" --pidfile "$T6/sup" --child-pidfile "$T6/pid" --delay 0 -- "$T/daemon" > /dev/null 2>&1 &
sp6=$!
wait_for alive "$T6/pid"
c6=$(cat "$T6/pid" 2> /dev/null)
kill -HUP "$sp6"
wait "$sp6"; rc=$?
! kill -0 "$c6" 2> /dev/null && [ "$rc" = 0 ] && [ ! -e "$T6/sup" ] && [ ! -e "$T6/pid" ] && grep -q "stopped (pid $c6)" "$T6/log"
check $? "helper: SIGHUP is a clean stop too (child gone, pidfiles removed, exit 0; rc $rc)"

# ── 10lemonade: lemond and the companions watcher under the supervisor ────────────────────────────────────────────
TL=$T/lem; mkdir -p "$TL/loom-cards"
cat > "$TL/fake-lemond" <<'FAKEL'
#!/bin/sh
echo "lemond $$" >> "$STARTS"
case ${MODE:-run} in
    exit) exit "${RC:-1}" ;;
    *) trap 'exit 0' TERM; while :; do sleep 1; done ;;
esac
FAKEL
cat > "$TL/fake-companions" <<'FAKEC'
#!/bin/sh
echo "companions $$" >> "$COMP_STARTS"
trap 'exit 0' TERM
while :; do sleep 1; done
FAKEC
chmod +x "$TL/fake-lemond" "$TL/fake-companions"
python3 - "$L" "$TL/10lemonade" "$TL" <<'PY'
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
    ("COMPANIONS=/usr/local/bin/1bit-loom-companions", "COMPANIONS=%s/fake-companions" % t),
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
chmod +x "$TL/10lemonade"
STARTS=$TL/lemond.starts COMP_STARTS=$TL/comp.starts HF_HOME=$TL/hf ONEBIT_SUPERVISE=$SUP \
    sh "$TL/10lemonade" start > "$TL/start.out" 2>&1; rc=$?
wait_for alive "$TL/lemond.pid" && wait_for alive "$TL/comp.pid" && alive "$TL/lemond.sup" && alive "$TL/comp.sup"
r1=$?
check $r1 "10lemonade start: lemond and the companions watcher run under supervisors (rc $rc)"
[ "$rc" = 0 ] && [ "$(count "$TL/lemond.starts")" = 1 ] && [ "$(count "$TL/comp.starts")" = 1 ] &&
    grep -q "started under 1bit-supervise" "$TL/start.out"
check $? "10lemonade start: both started once, the message says under 1bit-supervise"
[ "$(sh "$TL/10lemonade" status 2> /dev/null)" = running ]
check $? "10lemonade status: running"
STARTS=$TL/lemond.starts COMP_STARTS=$TL/comp.starts HF_HOME=$TL/hf ONEBIT_SUPERVISE=$SUP \
    sh "$TL/10lemonade" start > "$TL/start2.out" 2>&1
[ "$(count "$TL/lemond.starts")" = 1 ] && [ "$(count "$TL/comp.starts")" = 1 ] && grep -q "already running" "$TL/start2.out"
check $? "10lemonade start again while running: refused as already running, no second lemond or watcher"
lc1=$(cat "$TL/lemond.pid" 2> /dev/null)
kill -9 "$lc1" 2> /dev/null
wait_for sh -c "test \"\$(cat '$TL/lemond.pid' 2>/dev/null)\" != '$lc1' && kill -0 \"\$(cat '$TL/lemond.pid' 2>/dev/null)\" 2>/dev/null"
wait_for sh -c "[ \"\$(wc -l < '$TL/lemond.starts')\" -ge 2 ]"
check $? "10lemonade: a crashed lemond (SIGKILL) comes back on its own (new pid, alive)"
wait_for sh -c "grep -q 'restart 1/5' '$TL/lemond.log' 2>/dev/null" && grep -q "1bit-supervise\[lemond\]: child exited rc=137 after .*s; restart 1/5 in 120s" "$TL/lemond.log"
check $? "10lemonade: the restart is in lemond's own log (/var/log/lemond-onebit.log)"
cc1=$(cat "$TL/comp.pid" 2> /dev/null)
kill -9 "$cc1" 2> /dev/null
wait_for sh -c "test \"\$(cat '$TL/comp.pid' 2>/dev/null)\" != '$cc1' && kill -0 \"\$(cat '$TL/comp.pid' 2>/dev/null)\" 2>/dev/null"
wait_for sh -c "[ \"\$(wc -l < '$TL/comp.starts')\" -ge 2 ]"
check $? "10lemonade: a crashed companions watcher comes back too"
# ONEBIT_SUPERVISE must be passed to stop as well as start: without it the script's SUPERVISE default is the image
# path (/usr/local/bin/1bit-supervise, absent here), so `--stop` - which waits for each supervisor to exit and kill
# its child - is skipped and only the unwaited fallback (kill by pidfile, rm the pidfile) runs. stop then returns
# while the supervisors are still alive for up to a second; the pidfiles are gone so the checks below pass, and the
# next arm can see the old companions supervisor in /proc (its argv contains "$COMPANIONS --watch ") and skip a launch.
ONEBIT_SUPERVISE=$SUP sh "$TL/10lemonade" stop > /dev/null 2>&1; rc=$?
dead "$TL/lemond.sup" && dead "$TL/lemond.pid" && dead "$TL/comp.sup" && dead "$TL/comp.pid" &&
    [ ! -e "$TL/lemond.sup" ] && [ ! -e "$TL/lemond.pid" ] && [ ! -e "$TL/comp.sup" ] && [ ! -e "$TL/comp.pid" ]
check $? "10lemonade stop: both supervisors and both children are gone, pidfiles removed (rc $rc)"
s1=$(count "$TL/lemond.starts"); s2=$(count "$TL/comp.starts"); sleep 1
[ "$(count "$TL/lemond.starts")" = "$s1" ] && [ "$(count "$TL/comp.starts")" = "$s2" ]
check $? "10lemonade stop: nothing restarts after the stop"
[ "$(sh "$TL/10lemonade" status 2> /dev/null)" = stopped ]
check $? "10lemonade status after stop: stopped"
# crash loop through the init script: lemond exits instantly, the supervisor gives up after the limit and says so.
# Deterministic under a loaded CI runner: each state is waited on separately by a poll with a generous deadline
# (120 s; the companions watcher is started under nice -n 10 and can be scheduled late on a busy runner), and the
# restarts are counted from the log and the daemon's start file - never from wall time.
#
# What bit CI here: the stop calls below used to run without ONEBIT_SUPERVISE=$SUP, so the script fell back to its
# image default (/usr/local/bin/1bit-supervise, absent in a checkout/container) and skipped `--stop` - the waiting path.
# The unwaited fallback (kill by pidfile, rm the pidfile) let `10lemonade stop` return while the supervisors were
# still shutting their child down (up to a second; longer on a loaded runner), the pidfiles were gone so the stop
# checks passed, and a second later the crash arm's `10lemonade start` saw the old companions supervisor in /proc
# (its argv carries "$COMPANIONS --watch ", the pattern the "one watcher" scan matches) and skipped the launch, so no
# companions watcher ever came up. The stop calls now pass ONEBIT_SUPERVISE, and this arm also runs on a FRESH
# fixture directory (TL2, its own random paths): a process that outlived the earlier arms can only match the OLD
# fixture's paths, never TL2's. The old fixture's processes are moreover waited for with a deadline (event poll, not
# a fixed sleep) and anything left over is recorded for the diagnosis.
lemonade_procs() {  # DIR: live (non-zombie) processes whose argv names this fixture, one "pid:argv" per line
    ps -ww -eo pid=,stat=,args= 2> /dev/null | while read -r _id _st _rest; do
        [ "$_id" = "$$" ] && continue
        case $_st in Z*) continue ;; esac
        case $_rest in
            *"$1/fake-"*|*"$1/1bit-supervise"*|*"$1/10lemonade"*) printf '%s:%s\n' "$_id" "$_rest" ;;
        esac
    done
}
wait_gone() {  # DIR: poll until lemonade_procs DIR is empty, 60 s deadline
    _n=0
    while [ "$_n" -lt 600 ]; do
        [ -z "$(lemonade_procs "$1")" ] && return 0
        sleep 0.1 2> /dev/null || sleep 1
        _n=$((_n + 1))
    done
    return 1
}
TL2=$T/lem2
mkdir -p "$TL2/loom-cards"
cp "$TL/fake-lemond" "$TL/fake-companions" "$TL2/"
sed "s|$TL/|$TL2/|g" "$TL/10lemonade" > "$TL2/10lemonade"
chmod +x "$TL2/10lemonade"
leftover_before=$(lemonade_procs "$TL")
wait_gone "$TL"; gone_rc=$?
leftover_after=$(lemonade_procs "$TL")
: > "$TL2/lemond.starts"; : > "$TL2/lemond.log"
t_crash_pre=$(date -u +%H:%M:%S.%N 2> /dev/null)
MODE=exit RC=1 ONEBIT_SUPERVISE_MAX=2 ONEBIT_SUPERVISE_WINDOW=60 ONEBIT_SUPERVISE_DELAY=0 \
    STARTS=$TL2/lemond.starts COMP_STARTS=$TL2/comp.starts HF_HOME=$TL2/hf ONEBIT_SUPERVISE=$SUP \
    sh "$TL2/10lemonade" start > "$TL2/crash.out" 2>&1
t_crash_done=$(date -u +%H:%M:%S.%N 2> /dev/null)
post_scan=$(lemonade_procs "$TL2")
crash_diag() {  # why a crash-loop state did not arrive; printed only when a check below fails
    echo "     diag: crash start pre=$t_crash_pre done=$t_crash_done"
    echo "     diag: old fixture leftovers before the wait: [${leftover_before:-none}] wait_gone_rc=$gone_rc after: [${leftover_after:-none}]"
    echo "     diag: fixture processes right after the crash start: [${post_scan:-none}]"
    echo "     diag: crash.out: $(sed -n '1,8p' "$TL2/crash.out" 2> /dev/null | tr '\n' '|')"
    echo "     diag: comp.pid=[$(cat "$TL2/comp.pid" 2> /dev/null)] comp.sup=[$(cat "$TL2/comp.sup" 2> /dev/null)] comp.starts=$(count "$TL2/comp.starts")"
    echo "     diag: lemond.sup=[$(cat "$TL2/lemond.sup" 2> /dev/null)] lemond.pid=[$(cat "$TL2/lemond.pid" 2> /dev/null)] lemond.starts=$(count "$TL2/lemond.starts")"
    echo "     diag: lemond.log tail: $(tail -n 3 "$TL2/lemond.log" 2> /dev/null | tr '\n' '|')"
    echo "     diag: comp.log tail: $(tail -n 5 "$TL2/comp.log" 2> /dev/null | tr '\n' '|')"
    echo "     diag: ps: $(ps -eo pid,stat,ni,args 2> /dev/null | grep -E "$T/lem" | grep -v grep | tr '\n' '|' | cut -c1-500)"
}
# 1. the companions watcher came up in this run (its start line is the state; the pidfile is alive once it wrote it)
wait_for_slow alive "$TL2/comp.pid" && [ "$(count "$TL2/comp.starts")" -ge 1 ]; r_comp=$?
# 2. the lemond supervisor logged the give-up
wait_for_slow sh -c "grep -q 'crash loop: 2 restart(s) within 60s' '$TL2/lemond.log' 2>/dev/null"; r_gave=$?
# 3. ...and exited (pidfile removed or pid gone/zombie)
wait_for_slow dead "$TL2/lemond.sup"; r_dead=$?
check $r_comp "10lemonade crash loop: the companions watcher is alive again after the crash-loop start"
[ "$r_comp" = 0 ] || crash_diag
check $r_gave "10lemonade crash loop: the supervisor logs the give-up (crash loop: 2 restart(s) within 60s)"
[ "$r_gave" = 0 ] || crash_diag
check $r_dead "10lemonade crash loop: the supervisor has exited (pidfile gone)"
[ "$r_dead" = 0 ] || crash_diag
[ "$(grep -c 'child exited rc=1 after [0-9]*s; restart [0-9]*/2 in 60s' "$TL2/lemond.log")" = 2 ] &&
    [ "$(grep -c 'crash loop: 2 restart(s) within 60s' "$TL2/lemond.log")" = 1 ] &&
    [ "$(count "$TL2/lemond.starts")" = 3 ]
check $? "10lemonade crash loop: exactly 2 restarts then the give-up, 3 runs (counted from the log and the start file)"
ONEBIT_SUPERVISE=$SUP sh "$TL2/10lemonade" stop > /dev/null 2>&1
dead "$TL2/comp.sup" && dead "$TL2/comp.pid"
check $? "10lemonade stop after the crash loop: the companions watcher is still stopped cleanly"

# ── 24onboard-webapp: the web app proxy under the supervisor; restart = what 1bit-update --web-password does ────────
TW=$T/web; mkdir -p "$TW/app"
echo '<html></html>' > "$TW/app/index.html"
cat > "$TW/fake-proxy" <<'FAKEW'
#!/usr/bin/env python3
import os, signal, sys, time
with open(os.environ["WEB_STARTS"], "a") as f:
    f.write("proxy %d\n" % os.getpid())
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
while True:
    time.sleep(1)
FAKEW
chmod +x "$TW/fake-proxy"
python3 - "$W" "$TW/24onboard-webapp" "$TW" <<'PY'
import sys
src, dst, t = sys.argv[1:]
s = open(src).read()
subs = [
    ("APP=/opt/1bit/webapp", "APP=%s/app" % t),
    ("PROXY=/usr/local/bin/1bit-webapp-proxy", "PROXY=%s/fake-proxy" % t),
    ("WEBAPP_LOG=/var/log/1bit-webapp.log", "WEBAPP_LOG=%s/web.log" % t),
    ("SUPPID=/run/1bit-webapp-supervisor.pid", "SUPPID=%s/web.sup" % t),
    ("CHILDPID=/run/1bit-webapp.pid", "CHILDPID=%s/web.pid" % t),
    ("CRED=/etc/1bit/update-web.cred CRT=/etc/1bit/update-web.crt KEY=/etc/1bit/update-web.key",
     "CRED=%s/update-web.cred CRT=%s/update-web.crt KEY=%s/update-web.key" % (t, t, t)),
]
for a, b in subs:
    assert a in s, "missing in 24onboard-webapp: " + a
    s = s.replace(a, b)
open(dst, "w").write(s)
PY
chmod +x "$TW/24onboard-webapp"
WEB_STARTS=$TW/web.starts ONEBIT_SUPERVISE=$SUP ONEBIT_WEBAPP_PORT=18099 \
    sh "$TW/24onboard-webapp" start > "$TW/start.out" 2>&1; rc=$?
wait_for alive "$TW/web.pid" && alive "$TW/web.sup"
r2=$?
check $r2 "24onboard-webapp start: the proxy runs under a supervisor (rc $rc)"
wait_for sh -c "[ \"\$(wc -l < '$TW/web.starts')\" -ge 1 ]"
[ "$(count "$TW/web.starts")" = 1 ]; check $? "24onboard-webapp start: one proxy process"
WEB_STARTS=$TW/web.starts ONEBIT_SUPERVISE=$SUP ONEBIT_WEBAPP_PORT=18099 \
    sh "$TW/24onboard-webapp" start > /dev/null 2>&1
[ "$(count "$TW/web.starts")" = 1 ]
check $? "24onboard-webapp start again while running: no second proxy"
wp1=$(cat "$TW/web.pid" 2> /dev/null)
n_disc=$(count "$TW/web.starts")
kill -9 "$wp1" 2> /dev/null
wait_for sh -c "test \"\$(cat '$TW/web.pid' 2>/dev/null)\" != '$wp1' && kill -0 \"\$(cat '$TW/web.pid' 2>/dev/null)\" 2>/dev/null"
check $? "24onboard-webapp: a crashed proxy (SIGKILL) comes back on its own (new pid, alive)"
# wait for the restarted proxy's own start line (it is written when the new process runs, a moment after its pid
# exists), so n_before counts it: otherwise the restart arms race and read one proxy too many
wait_for sh -c "[ \"\$(wc -l < '$TW/web.starts')\" -ge $((n_disc + 1)) ]"
grep -q "1bit-supervise\[webapp\]: child exited rc=137 after .*s; restart 1/5 in 120s" "$TW/web.log"
check $? "24onboard-webapp: the restart is in the webapp log"
# restart: exactly what 1bit-update --web-password / --web-password-off runs after the credential changes
old_sup=$(cat "$TW/web.sup" 2> /dev/null); n_before=$(count "$TW/web.starts")
[ "$n_before" -ge $((n_disc + 1)) ]
check $? "24onboard-webapp: the crashed proxy's start line has landed before the restart arm counts (n_before=$n_before)"
WEB_STARTS=$TW/web.starts ONEBIT_SUPERVISE=$SUP ONEBIT_WEBAPP_PORT=18099 \
    sh "$TW/24onboard-webapp" restart > /dev/null 2>&1; rc=$?
wait_for alive "$TW/web.sup" && wait_for alive "$TW/web.pid" &&
    wait_for sh -c "[ \"\$(wc -l < '$TW/web.starts')\" -ge $((n_before + 1)) ]" && sleep 0.5
new_sup=$(cat "$TW/web.sup" 2> /dev/null)
r3=1
if [ "$rc" = 0 ] && [ -n "$new_sup" ] && [ "$new_sup" != "$old_sup" ] && ! kill -0 "$old_sup" 2> /dev/null &&
   alive "$TW/web.sup" && alive "$TW/web.pid" && [ "$(count "$TW/web.starts")" = $((n_before + 1)) ]; then r3=0; fi
check $r3 "24onboard-webapp restart (1bit-update --web-password's call): the old supervisor and proxy are replaced by one new pair, no double start (rc $rc)"
sleep 1; [ "$(count "$TW/web.starts")" = $((n_before + 1)) ]
check $? "24onboard-webapp restart: still one proxy after a moment (nothing fighting the new supervisor)"
WEB_STARTS=$TW/web.starts ONEBIT_SUPERVISE=$SUP ONEBIT_WEBAPP_PORT=18099 \
    sh "$TW/24onboard-webapp" stop > /dev/null 2>&1; rc=$?
dead "$TW/web.sup" && dead "$TW/web.pid" && [ ! -e "$TW/web.sup" ] && [ ! -e "$TW/web.pid" ]
check $? "24onboard-webapp stop: supervisor and proxy gone, pidfiles removed (rc $rc)"
sleep 1; [ "$(count "$TW/web.starts")" = $((n_before + 1)) ] && [ "$(proxy_procs)" = 0 ]
check $? "24onboard-webapp stop: no proxy process left and nothing restarted ($(proxy_procs) proxy process(es))"

[ "$bad" = 0 ] && { echo "daemon_supervise_test: ok"; exit 0; }
echo "daemon_supervise_test: $bad FAILED"; exit 1
