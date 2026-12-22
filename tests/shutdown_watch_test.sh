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
# engine#3287: 1bit-shutdown-watch names the step a shutdown is in, in the kernel log, and hook-rc-shutdown.sh starts
# it from rc.shutdown. The watcher runs on a REAL process tree of this test (a script waiting on `sleep`), with the
# kernel log replaced by a file (ONEBIT_KMSG), so it needs no root and no reboot; the hook runs on a copy of the lines
# of woof-CE's rc.shutdown it anchors on.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
watch=$here/os/v3/puppy/embed/usr/local/bin/1bit-shutdown-watch
hook=$here/os/v3/puppy/hook-rc-shutdown.sh
hb=$here/os/v3/puppy/embed/usr/local/bin/1bit-shutdown-heartbeat
t=$(mktemp -d) || exit 1
bad=0
trap 'rm -rf "${t:?}"' EXIT
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; bad=$((bad + 1)); fi; }
# The watcher probes `read -t` to tell busybox ash (has it) from dash (no -t, exit 2). On a host whose /bin/sh
# is bash, `read -t 0` succeeds and selects the fifo tick, so the fake-sleep arms below would never call their
# fake sleep. Run the non-ash arms under dash when /bin/sh is bash and dash exists (CI's /bin/sh is dash).
SH=sh
if [ "$(readlink -f /bin/sh 2>/dev/null)" = /bin/bash ] && command -v dash > /dev/null 2>&1; then SH=dash; fi

# 1. the watcher on a stand-in rc.shutdown: a script that runs `sleep 4` (a step that stalls), then `sleep 1`
printf 'sleep 4\nsleep 3\n' > "$t/rc"
sh "$t/rc" & rc=$!
ONEBIT_KMSG=$t/kmsg ONEBIT_WATCH_FIRST=2 "$SH" "$watch" "$rc"
check $? "the watcher exits 0 once rc.shutdown has ended"
wait "$rc" 2> /dev/null
cat "$t/kmsg"
grep -q "^1bit-shutdown: watching rc.shutdown $rc\$" "$t/kmsg"; check $? "it says what it watches"
grep -qE '^1bit-shutdown: step [0-9]+ sleep 4$' "$t/kmsg"; check $? "the stalling step is named with its command line"
grep -qE '^1bit-shutdown: still in [0-9]+ sleep 4 after 2 s, state [A-Z], wchan [^?]' "$t/kmsg"
check $? "a step past the threshold gets its state and wchan"
grep -qE '^1bit-shutdown: step [0-9]+ sleep 3$' "$t/kmsg"; check $? "the next step is named when it starts"
grep -q "^1bit-shutdown: rc.shutdown $rc finished\$" "$t/kmsg"; check $? "the end of rc.shutdown is said"
[ "$(grep -c 'step [0-9]* sleep 4$' "$t/kmsg")" = 1 ]; check $? "a step is named once, not every second"
! grep -qv '^1bit-shutdown: ' "$t/kmsg"; check $? "every record is one whole line (one write each)"

# 1b. v2: a heartbeat while rc.shutdown waits, and a SIGTERM (rc.shutdown's kill loop) is said before the watcher exits
# rc2 sleeps long enough that a thermal freeze cannot end it before the event below; the test kills it after the
# watcher reports SIGTERM, and waits for the heartbeat line instead of a fixed 3 s (under freeze/load the heartbeat
# had not written its alive line before the SIGTERM, so the log only had the watcher line).
printf 'sleep 300\n' > "$t/rc2"
sh "$t/rc2" & rc2=$!
ONEBIT_KMSG=$t/kmsg2 ONEBIT_WATCH_FIRST=60 ONEBIT_WATCH_HEARTBEAT=2 "$SH" "$watch" "$rc2" & w2=$!
_i=0
while ! grep -qE '^1bit-shutdown: alive: rc.shutdown in [0-9]+ \[sleep\], state [A-Z], wchan ' "$t/kmsg2" 2> /dev/null && [ "$_i" -lt 400 ]; do
    sleep 0.1; _i=$((_i + 1))
done
kill -TERM "$w2"; wait "$w2" 2> /dev/null; kill "$rc2" 2> /dev/null; wait "$rc2" 2> /dev/null
cat "$t/kmsg2"
grep -qE '^1bit-shutdown: alive: rc.shutdown in [0-9]+ \[sleep\], state [A-Z], wchan ' "$t/kmsg2"
check $? "a heartbeat names where rc.shutdown is (comm, state, wchan) while nothing changes"
grep -qE '^1bit-shutdown: watcher got SIGTERM while rc.shutdown was in [0-9]+ \(sleep 300\)$' "$t/kmsg2"
check $? "a SIGTERM to the watcher is logged with the step it was watching"
if command -v busybox > /dev/null 2>&1; then
    printf 'sleep 2\n' > "$t/rc3"
    busybox ash "$t/rc3" & rc3=$!
    ONEBIT_KMSG=$t/kmsg3 busybox ash "$watch" "$rc3"; wait "$rc3" 2> /dev/null
    grep -q "^1bit-shutdown: rc.shutdown $rc3 finished\$" "$t/kmsg3" && grep -qE "step [0-9]+ sleep 2$" "$t/kmsg3"
    check $? "under busybox ash (the appliance's shell, builtin wait) the watcher still follows and ends"
fi

# 2. the hook, on the banner lines of woof-CE's rc.shutdown and the stray-unmount loop's kill line (engine#3361)
printf '#!/bin/ash\necho "${DISTRO_NAME} is now shutting down..." > /dev/console\necho "Executing /etc/rc.d/rc.shutdown..."\nsync\n  xFUSER=`busybox fuser -m "$MOUNT_POINT" 2>/dev/null`\n  [ "$xFUSER" ] && busybox fuser -k -m "$MOUNT_POINT"\n' \
    > "$t/rc.shutdown"
sh "$hook" "$t/rc.shutdown"; check $? "the hook goes in (exit 0)"
sed -n 4p "$t/rc.shutdown" | grep -q '^# 1bit engine#3287' &&
    sed -n 5p "$t/rc.shutdown" | grep -qF '[ -x /usr/local/bin/1bit-shutdown-watch ] && /usr/local/bin/1bit-shutdown-watch $$ < /dev/null > /dev/null 2>&1 &'
check $? "right after the Executing banner, backgrounded on rc.shutdown's own pid"
cp "$t/rc.shutdown" "$t/once"; sh "$hook" "$t/rc.shutdown"
cmp -s "$t/rc.shutdown" "$t/once"; check $? "a second run changes nothing"
sh -n "$t/rc.shutdown"; check $? "the hooked script still parses"
sed -n 6p "$t/rc.shutdown" | grep -q '^# 1bit engine#3361' &&
    sed -n 7p "$t/rc.shutdown" | grep -qF '[ -x /usr/local/bin/1bit-shutdown-heartbeat ] && ( /usr/local/bin/1bit-shutdown-heartbeat $$ < /dev/null > /dev/null 2>&1 & )'
check $? "the heartbeat line follows the watcher line, started detached (init's child, not a step)"
printf '#!/bin/ash\necho "Executing /etc/rc.d/rc.shutdown..."\n# 1bit engine#3287: say each shutdown step in the kernel log\n[ -x /usr/local/bin/1bit-shutdown-watch ] && /usr/local/bin/1bit-shutdown-watch $$ < /dev/null > /dev/null 2>&1 &\nsync\n  xFUSER=`busybox fuser -m "$MOUNT_POINT" 2>/dev/null`\n  [ "$xFUSER" ] && busybox fuser -k -m "$MOUNT_POINT"\n' > "$t/old"
sh "$hook" "$t/old"; [ "$(grep -c '1bit-shutdown-heartbeat \$\$' "$t/old")" = 1 ] && [ "$(grep -c '1bit-shutdown-watch \$\$' "$t/old")" = 1 ]
check $? "an rc.shutdown hooked before #3361 gets the heartbeat too, and keeps one watcher line"

# 3. engine#3361: the heartbeat on a stand-in rc.shutdown that loses its step watcher, then stalls in `sleep 9`
# arm 3 event-gated: the step watcher is killed when the test releases gate4a, then rc.shutdown blocks in `read` on
# gate4b (one stable step, no transient `sleep` children changing the leaf), and the test releases gate4b after the
# heartbeat has fired sysrq w and printed the stack dump. No fixed 1 s/2 s/9 s fences; a thermal freeze stretches
# the bounded polls, not the arm's ordering.
mkfifo "$t/gate4a"
printf '#!/bin/sh\necho $$ > "%s"\nsleep 30\n' "$t/wpid4" > "$t/1bit-shutdown-watch"; chmod +x "$t/1bit-shutdown-watch"
# rc.shutdown waits on gate4a for the test's signal, kills its step watcher, then sits in a long-lived sleep child
# (the stable step leaf the heartbeat names) until the test kills that child after sysrq w.
printf '#!/bin/sh\n"%s" & w=$!\nread _ < "%s"\nkill $w\nsleep 300 & s=$!\necho $s > "%s"\nwait $s\n' \
    "$t/1bit-shutdown-watch" "$t/gate4a" "$t/step4pid" > "$t/rc4"
sh "$t/rc4" & rc4=$!
_i=0; while [ ! -s "$t/wpid4" ] && [ "$_i" -lt 200 ]; do sleep 0.1; _i=$((_i + 1)); done
( ONEBIT_HB_SPIN_FLAG="$t/none" ONEBIT_KMSG="$t/kmsg4" ONEBIT_SYSRQ="$t/sysrq" ONEBIT_HB_DIR="$t/hbdir" ONEBIT_HB_PERIOD=2 ONEBIT_HB_W=3 ONEBIT_HB_STACKS=5 \
    "$SH" "$hb" $rc4 < /dev/null > /dev/null 2>&1 & )
hbpid=
_i=0; while [ -z "$hbpid" ] && [ "$_i" -lt 300 ]; do
    hbpid=$(sed -n 's/^1bit-shutdown-hb: watching rc.shutdown [0-9]* as \([0-9]*\) .*/\1/p' "$t/kmsg4" 2> /dev/null)
    [ -n "$hbpid" ] || sleep 0.1
    _i=$((_i + 1))
done
[ -n "$hbpid" ] && kill -TERM "$hbpid" 2> /dev/null
printf '\n' > "$t/gate4a"   # rc.shutdown kills its step watcher, then waits in a stable sleep child
# wait for both sysrq w and the later stack dump (ONEBIT_HB_STACKS=5 needs the step still sitting still), with a
# bounded deadline, before ending rc.shutdown
_i=0
while [ "$_i" -lt 1200 ]; do
    [ "$(cat "$t/sysrq" 2> /dev/null)" = w ] &&
        grep -q "stacks of its chain and of every D/R task" "$t/kmsg4" 2> /dev/null && break
    sleep 0.1; _i=$((_i + 1))
done
step4=$(cat "$t/step4pid" 2> /dev/null)
[ -n "$step4" ] && kill -TERM "$step4" 2> /dev/null   # sysrq w + stacks seen (or deadline): let rc.shutdown end
wait $rc4
_i=0; while ! grep -q "finished" "$t/kmsg4" 2> /dev/null && [ "$_i" -lt 600 ]; do sleep 0.1; _i=$((_i + 1)); done
grep -q "^1bit-shutdown-hb: step watcher [0-9]* is GONE (rc.shutdown in [0-9]* " "$t/kmsg4"
check $? "it says when the step watcher disappears, and where rc.shutdown was then"
grep -qE "^1bit-shutdown-hb: alive: rc.shutdown in [0-9]+ \[sleep\] state S" "$t/kmsg4" && ! grep -q "alive: .*\[1bit-shutdown-w\]" "$t/kmsg4"
check $? "its heartbeat names rc.shutdown's step (never the step watcher)"
[ "$(cat "$t/sysrq" 2> /dev/null)" = w ] && grep -q "for [0-9]*s: sysrq w" "$t/kmsg4" && grep -q "stacks of its chain and of every D/R task" "$t/kmsg4"
check $? "a step that sits still gets sysrq w, then the stack dump"
grep -q "got SIGTERM, ignored" "$t/kmsg4" && grep -q "^1bit-shutdown-hb: rc.shutdown $rc4 finished" "$t/kmsg4"
check $? "SIGTERM (rc.shutdown's kill passes) is ignored: it runs on to rc.shutdown's end"
[ "$(grep -c "^1bit-shutdown-hb: alive:" "$t/kmsg4")" -le 8 ]
check $? "it ticks once a second, it does not spin (a 13 s shutdown, a 2 s period: at most 8 heartbeats)"
# a tick that returns at once (here: a fake `sleep` that does not sleep) is caught and replaced
mkdir -p "$t/fastbin"; printf '#!/bin/sh\nexit 0\n' > "$t/fastbin/sleep"; chmod +x "$t/fastbin/sleep"
printf '#!/bin/sh\n/bin/sleep 3\n' > "$t/rc5"; sh "$t/rc5" & rc5=$!
( PATH="$t/fastbin:$PATH" ONEBIT_HB_MOVED=1 ONEBIT_HB_SPIN_FLAG="$t/none" ONEBIT_KMSG="$t/kmsg5" ONEBIT_SYSRQ="$t/sysrq5" ONEBIT_HB_DIR="$t/hbdir5" ONEBIT_HB_PERIOD=100 \
    "$SH" "$hb" $rc5 < /dev/null > /dev/null 2>&1 & )
wait $rc5; sleep 2
[ "$(grep -c "tick returned at once; falling back to /bin/sleep" "$t/kmsg5")" = 1 ] && grep -q "rc.shutdown $rc5 finished" "$t/kmsg5"
check $? "a tick that returns at once is caught ONCE (more than 3 in a second -> /bin/sleep) and it still ends with rc.shutdown"
# an uptime fraction of .08/.09 is a leading-zero number: $(( ... )) reads it as octal and aborts a non-interactive
# shell, which killed the heartbeat's tick guard on 2 % of ticks (review of #4757). A fake /proc with a fixed
# 4242.08 uptime requires the heartbeat to keep ticking (dash, busybox ash; here $SH).
mkdir -p "$t/proc8/4242"
printf '4242.08 4242.00\n' > "$t/proc8/uptime"
printf '4242 (rc8) S 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n' > "$t/proc8/4242/stat"
( ONEBIT_PROC="$t/proc8" ONEBIT_HB_MOVED=1 ONEBIT_HB_SPIN_FLAG="$t/none" ONEBIT_KMSG="$t/kmsg8" ONEBIT_SYSRQ="$t/sysrq8" \
    ONEBIT_HB_DIR="$t/hbdir8" ONEBIT_HB_PERIOD=1 "$SH" "$hb" 4242 < /dev/null > /dev/null 2>&1 & echo $! > "$t/hb8.pid" )
_i=0
while [ "$_i" -lt 80 ]; do
    [ "$(cat "$t/kmsg8" 2> /dev/null | grep -c "^1bit-shutdown-hb: alive:")" -ge 2 ] && break
    sleep 0.1; _i=$((_i + 1))
done
hb8=$(cat "$t/hb8.pid" 2> /dev/null)
[ "$(cat "$t/kmsg8" 2> /dev/null | grep -c "^1bit-shutdown-hb: alive:")" -ge 2 ] && [ -n "$hb8" ] && kill -0 "$hb8" 2> /dev/null
check $? "an uptime fraction of .08 is not read as octal: the heartbeat keeps ticking (>= 2 alive lines)"
kill -KILL "$hb8" 2> /dev/null; wait "$hb8" 2> /dev/null; rm -f "$t/hb8.pid"

# engine#3361: timer wakeups STOP (here: a `sleep` that never returns). The default tick then makes no progress at all
# (the control: the stall would silence it), and the timer-free spin tick keeps beating and still fires sysrq w.
mkdir -p "$t/stuckbin"; printf '#!/bin/sh\nexec /bin/sleep 100000\n' > "$t/stuckbin/sleep"; chmod +x "$t/stuckbin/sleep"
printf '#!/bin/sh\nexec /bin/sleep 30\n' > "$t/rc6"; sh "$t/rc6" & rc6=$!
( PATH="$t/stuckbin:$PATH" ONEBIT_HB_MOVED=1 ONEBIT_HB_SPIN_FLAG="$t/none" ONEBIT_KMSG="$t/kmsg6" ONEBIT_SYSRQ="$t/sysrq6" ONEBIT_HB_DIR="$t/hbdir6" \
    ONEBIT_HB_PERIOD=2 ONEBIT_HB_W=3 "$SH" "$hb" $rc6 < /dev/null > /dev/null 2>&1 & )
( PATH="$t/stuckbin:$PATH" ONEBIT_HB_MOVED=1 ONEBIT_HB_SPIN=1 ONEBIT_KMSG="$t/kmsg7" ONEBIT_SYSRQ="$t/sysrq7" ONEBIT_HB_DIR="$t/hbdir7" \
    ONEBIT_HB_PERIOD=2 ONEBIT_HB_W=3 "$SH" "$hb" $rc6 < /dev/null > /dev/null 2>&1 & )
# event wait (deadline): the spin heartbeat must beat twice and fire sysrq w while rc6 still runs
_i=0
while [ "$_i" -lt 120 ]; do
    [ "$(cat "$t/kmsg7" 2> /dev/null | grep -c "^1bit-shutdown-hb: alive:")" -ge 2 ] &&
        [ "$(cat "$t/sysrq7" 2> /dev/null)" = w ] && break
    sleep 0.25; _i=$((_i + 1))
done
! grep -q "alive:" "$t/kmsg6" && [ ! -s "$t/sysrq6" ]
check $? "the control: with timer wakeups stopped, the default tick makes no progress (no heartbeat, no sysrq)"
grep -q "timer-free tick: spinning on" "$t/kmsg7" && [ "$(grep -c "^1bit-shutdown-hb: alive:" "$t/kmsg7")" -ge 2 ] && [ "$(cat "$t/sysrq7" 2> /dev/null)" = w ]
check $? "ONEBIT_HB_SPIN=1: the timer-free tick still beats and fires sysrq w with timers stopped"
kill -KILL "$rc6" 2> /dev/null; wait "$rc6" 2> /dev/null
_i=0
while [ "$_i" -lt 40 ]; do
    grep -q "^1bit-shutdown-hb: rc.shutdown $rc6 finished" "$t/kmsg7" && break
    sleep 0.25; _i=$((_i + 1))
done
grep -q "^1bit-shutdown-hb: rc.shutdown $rc6 finished" "$t/kmsg7"
check $? "and it ends with rc.shutdown (the spin stops with it)"
# the control is stuck in its fake sleep by design: stop it by its own pid (never by a name pattern, which could match
# the shell that runs this test) and the sleep it is waiting on
cp6=$(sed -n 's/^1bit-shutdown-hb: watching rc.shutdown [0-9]* as \([0-9]*\) .*/\1/p' "$t/kmsg6")
if [ -n "$cp6" ]; then pkill -KILL -P "$cp6" 2> /dev/null; kill -KILL "$cp6" 2> /dev/null; fi
# "Detached" means the heartbeat was orphaned and adopted by whoever adopts this test's orphans: init (pid 1) on the
# appliance, but the nearest child subreaper (PR_SET_CHILD_SUBREAPER) when one sits above this test, e.g. a systemd
# --user manager under ctest or a desktop terminal. Measure that reaper with a probe orphan, read from /proc, and accept
# pid 1 or it; the reaper must also be one of this shell's ancestors (the reaper chain), never this shell itself.
ppid_of() { sed -n 's/^PPid:[[:space:]]*//p' "/proc/$1/status" 2> /dev/null; }
chain=" " p=$$
while [ -n "$p" ] && [ "$p" -gt 1 ] 2> /dev/null; do p=$(ppid_of "$p"); chain="$chain$p "; done
in_chain() { case "$chain" in *" $1 "*) return 0 ;; esac; return 1; }
( sleep 5 < /dev/null > /dev/null 2>&1 & echo $! > "$t/orphan" )
reaper=
for i in 1 2 3 4 5 6 7 8 9 10; do   # until the probe's subshell has exited and the probe is adopted
    reaper=$(ppid_of "$(cat "$t/orphan" 2> /dev/null)")
    [ -n "$reaper" ] && in_chain "$reaper" && break
    sleep 0.2
done
kill "$(cat "$t/orphan")" 2> /dev/null
hbparent=$(sed -n "s/^1bit-shutdown-hb: watching rc.shutdown [0-9]* as $hbpid (parent \([0-9]*\);.*/\1/p" "$t/kmsg4")
echo "heartbeat $hbpid parent ${hbparent:-?}; orphans of this test go to ${reaper:-?}; reaper chain:$chain"
[ -f "$t/hbdir/hb" ] && [ -n "$hbparent" ] && [ "$hbparent" != $$ ] &&
    { [ "$hbparent" = 1 ] || { [ "$hbparent" = "$reaper" ] && in_chain "$reaper"; }; }
check $? "it runs from its tmpfs copy, as init's child or the nearest subreaper's (detached)"

printf '#!/bin/ash\nsync\n' > "$t/other"
sh "$hook" "$t/other" 2> /dev/null; [ $? = 1 ]; check $? "an rc.shutdown without the banner is refused (exit 1)"

echo "shutdown_watch_test: $([ $bad = 0 ] && echo ok || echo FAIL)"
[ $bad = 0 ]
