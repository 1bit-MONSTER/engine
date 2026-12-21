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
# tests/daemon_supervise_image_test.sh - the crash supervisor on the 1bit OS IMAGE LAYOUT: the real init scripts
# (/etc/init.d/10lemonade, /etc/init.d/24onboard-webapp) and the real helper (/usr/local/bin/1bit-supervise) at the
# paths the image has them, with fake daemons (/opt/1bit-package/lemond-onebit, /usr/local/bin/1bit-loom-companions,
# /usr/local/bin/1bit-webapp-proxy). No sed rewriting of the scripts: it runs in a private mount namespace that binds
# temp dirs over /etc/init.d, /etc/1bit, /usr/local/bin, /opt/1bit-package, /opt/1bit, /var/log, /run and /data, so
# the host's own daemons, logs and data partition are not touched.
#
# Covers: a crashed lemond and companions watcher come back on the image's own init script; a crashed web app proxy
# comes back; the clean stop during `1bit-update --web-password` (the exact call the updater makes:
# `sh /etc/init.d/24onboard-webapp restart`) replaces the supervisor + proxy and leaves nothing behind; and the
# shutdown path (`rc.shutdown`'s `for s in /etc/init.d/* (reverse); do $s stop; done`) stops every daemon under the
# supervisor with nothing restarted afterwards.
#
# Root + unshare -m + a 1bit OS image layout are needed; otherwise SKIP (77).
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
. "$here/tests/e2e_ns.sh"
e2e_require_private_mntns "$@"
skip() { echo "SKIP daemon_supervise_image: $*"; exit 77; }
[ "$(id -u)" = 0 ] || skip "needs root (binds a private layout over /etc/init.d, /data, ... and signals root-started daemons)"
for d in /etc/init.d /etc/1bit /usr/local/bin /var/log /run /data; do
    [ -d "$d" ] || skip "not a 1bit OS image layout (no $d)"
done
# 10lemonade's "is a companions watcher already running" scan reads /proc, which a mount namespace does not
# isolate: on a live 1bit OS box the host's own watcher would match and the test's fake one would not start. Give the
# test its own PID namespace with a fresh /proc, where only its own processes exist.
if [ "${DAEMON_SUPERVISE_IMG_NS:-}" != 1 ]; then
    unshare -m -p -f --mount-proc env DAEMON_SUPERVISE_IMG_NS=1 sh "$0" "$@" || exit $?
    exit 0
fi
w=$(mktemp -d "${ONEBIT_E2E_TMP:-/var/tmp}/daemon-image.XXXXXX") || exit 1
bad=0
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; bad=$((bad + 1)); fi; }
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
wait_for() {  # CMD...: poll up to 60 s (600 x 0.1)
    _n=0
    while [ "$_n" -lt 600 ]; do
        "$@" && return 0
        sleep 0.1 2> /dev/null || sleep 1
        _n=$((_n + 1))
    done
    return 1
}
count() { grep -c . "$1" 2> /dev/null || true; }
mounts="/data /run /var/log /opt/1bit /opt/1bit-package /usr/local/bin /etc/1bit /etc/init.d"
cleanup() {
    for s in 10lemonade 24onboard-webapp; do
        [ -x "$w/etc/init.d/$s" ] && sh "$w/etc/init.d/$s" stop > /dev/null 2>&1
    done
    for f in "$w"/run/*.pid; do
        [ -f "$f" ] && kill "$(cat "$f" 2> /dev/null)" 2> /dev/null
    done
    for m in $mounts; do umount "$m" 2> /dev/null; done
    rm -rf "$w"
}
trap cleanup EXIT

# ── the image layout, in a temp dir bound over the real paths ─────────────────────────────────────────────────────
mkdir -p "$w/etc/init.d" "$w/etc/1bit" "$w/usr/local/bin" "$w/opt/1bit-package/loom-cards" "$w/opt/1bit/webapp" \
         "$w/var/log" "$w/run" "$w/data"
cp "$here/os/v3/puppy/embed/etc/init.d/10lemonade" "$here/os/v3/puppy/embed/etc/init.d/24onboard-webapp" "$w/etc/init.d/"
cp "$here/os/v3/puppy/embed/usr/local/bin/1bit-supervise" "$w/usr/local/bin/"
chmod 755 "$w/etc/init.d/10lemonade" "$w/etc/init.d/24onboard-webapp" "$w/usr/local/bin/1bit-supervise"
echo '<html></html>' > "$w/opt/1bit/webapp/index.html"
cat > "$w/opt/1bit-package/lemond-onebit" <<'FAKEL'
#!/bin/sh
echo "lemond $$" >> /data/started-lemond
echo "lemond-stdout-$$"
echo "lemond-stderr-$$" >&2
trap 'exit 0' TERM
while :; do sleep 1; done
FAKEL
cat > "$w/usr/local/bin/1bit-loom-companions" <<'FAKEC'
#!/bin/sh
echo "companions $$" >> /data/started-companions
trap 'exit 0' TERM
while :; do sleep 1; done
FAKEC
cat > "$w/usr/local/bin/1bit-webapp-proxy" <<'FAKEW'
#!/usr/bin/env python3
import os, signal, sys, time
with open("/data/started-proxy", "a") as f:
    f.write("proxy %d\n" % os.getpid())
print("proxy-stdout-%d" % os.getpid(), flush=True)
print("proxy-stderr-%d" % os.getpid(), file=sys.stderr, flush=True)
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
while True:
    time.sleep(1)
FAKEW
chmod 755 "$w/opt/1bit-package/lemond-onebit" "$w/usr/local/bin/1bit-loom-companions" "$w/usr/local/bin/1bit-webapp-proxy"
for m in $mounts; do
    mount --bind "$w$m" "$m" || { echo "FAIL could not bind $w$m over $m"; bad=1; }
done
[ "$bad" = 0 ]; check $? "image layout bound in a private namespace (real /etc/init.d, /usr/local/bin, /opt/..., /var/log, /run, /data)"
[ -x /etc/init.d/10lemonade ] && [ -x /usr/local/bin/1bit-supervise ] && grep -q " /data " /proc/mounts
check $? "the scripts are at the image's own absolute paths and /data is a mount"

# ── a real crash on the image layout: lemond and the companions watcher ───────────────────────────────────────────
/etc/init.d/10lemonade start > "$w/lem-start.out" 2>&1; rc=$?
wait_for alive /run/lemond-onebit-supervisor.pid && wait_for alive /run/lemond-onebit.pid &&
    wait_for alive /run/1bit-loom-companions.pid && alive /run/1bit-loom-companions-supervisor.pid &&
    wait_for grep -q "lemond-stderr-" /var/log/lemond-onebit.log 2> /dev/null
check $? "10lemonade start (image path): lemond and companions run under 1bit-supervise (rc $rc)"
[ "$rc" = 0 ] && [ "$(count /data/started-lemond)" = 1 ] && [ "$(count /data/started-companions)" = 1 ] &&
    grep -q "started under 1bit-supervise" "$w/lem-start.out"
check $? "10lemonade start: both started once on the image layout, message says under 1bit-supervise"
[ "$(/etc/init.d/10lemonade status 2> /dev/null)" = running ]; check $? "10lemonade status: running"
lp=$(cat /run/lemond-onebit.pid 2> /dev/null)
kill -9 "$lp" 2> /dev/null
wait_for sh -c "test \"\$(cat /run/lemond-onebit.pid 2> /dev/null)\" != '$lp' && kill -0 \"\$(cat /run/lemond-onebit.pid 2> /dev/null)\" 2> /dev/null" &&
    wait_for sh -c "[ \"\$(wc -l < /data/started-lemond)\" -ge 2 ]"
check $? "image layout: kill -9 lemond -> a new lemond pid is alive without anyone restarting the service (old $lp)"
[ "$(count /data/started-lemond)" = 2 ] &&
    grep -q "1bit-supervise\[lemond\]: child exited rc=137 after .*s; restart 1/5 in 120s" /var/log/lemond-onebit.log
check $? "image layout: the restart is in /var/log/lemond-onebit.log and lemond ran twice"
grep -q "lemond-stdout-$lp" /var/log/lemond-onebit.log && grep -q "lemond-stderr-$lp" /var/log/lemond-onebit.log
check $? "image layout: lemond's stdout AND stderr are in /var/log/lemond-onebit.log (the supervisor does not discard fd 2)"
cp_=$(cat /run/1bit-loom-companions.pid 2> /dev/null)
kill -9 "$cp_" 2> /dev/null
wait_for sh -c "test \"\$(cat /run/1bit-loom-companions.pid 2> /dev/null)\" != '$cp_' && kill -0 \"\$(cat /run/1bit-loom-companions.pid 2> /dev/null)\" 2> /dev/null" &&
    wait_for sh -c "[ \"\$(wc -l < /data/started-companions)\" -ge 2 ]"
check $? "image layout: kill -9 the companions watcher -> it comes back too"
grep -q "1bit-supervise\[companions\]: child exited rc=137" /var/log/1bit-loom-companions.log
check $? "image layout: the companions restart is in /var/log/1bit-loom-companions.log"

# ── clean stop during 1bit-update: the updater's web-password path + a crashed proxy on the image layout ───────────
/etc/init.d/24onboard-webapp start > "$w/web-start.out" 2>&1; rc=$?
wait_for alive /run/1bit-webapp-supervisor.pid && wait_for alive /run/1bit-webapp.pid &&
    wait_for grep -q "proxy-stderr-" /var/log/1bit-webapp.log 2> /dev/null
check $? "24onboard-webapp start (image path): the proxy runs under 1bit-supervise (rc $rc)"
[ "$rc" = 0 ] && [ "$(count /data/started-proxy)" = 1 ]; check $? "24onboard-webapp start: one proxy process"
wp=$(cat /run/1bit-webapp.pid 2> /dev/null)
kill -9 "$wp" 2> /dev/null
wait_for sh -c "test \"\$(cat /run/1bit-webapp.pid 2> /dev/null)\" != '$wp' && kill -0 \"\$(cat /run/1bit-webapp.pid 2> /dev/null)\" 2> /dev/null" &&
    wait_for sh -c "[ \"\$(wc -l < /data/started-proxy)\" -ge 2 ]"
check $? "image layout: kill -9 the web app proxy -> a new proxy pid is alive"
grep -q "1bit-supervise\[webapp\]: child exited rc=137" /var/log/1bit-webapp.log
check $? "image layout: the webapp restart is in /var/log/1bit-webapp.log"
grep -q "proxy-stdout-$wp" /var/log/1bit-webapp.log && grep -q "proxy-stderr-$wp" /var/log/1bit-webapp.log
check $? "image layout: the proxy's stdout AND stderr are in /var/log/1bit-webapp.log"
# the exact command 1bit-update --web-password / --web-password-off runs after the credential changes
old=$(cat /run/1bit-webapp-supervisor.pid 2> /dev/null); n0=$(count /data/started-proxy)
sh /etc/init.d/24onboard-webapp restart > /dev/null 2>&1; rc=$?
wait_for alive /run/1bit-webapp-supervisor.pid && wait_for alive /run/1bit-webapp.pid &&
    wait_for sh -c "[ \"\$(wc -l < /data/started-proxy)\" -ge $((n0 + 1)) ]" && sleep 0.5
new=$(cat /run/1bit-webapp-supervisor.pid 2> /dev/null)
r=1
if [ "$rc" = 0 ] && [ -n "$new" ] && [ "$new" != "$old" ] && ! kill -0 "$old" 2> /dev/null &&
   alive /run/1bit-webapp-supervisor.pid && alive /run/1bit-webapp.pid && [ "$(count /data/started-proxy)" = $((n0 + 1)) ]; then r=0; fi
check $r "clean stop during 1bit-update (sh /etc/init.d/24onboard-webapp restart): the old supervisor and proxy are gone, one new pair runs (rc $rc)"
sleep 1; [ "$(count /data/started-proxy)" = $((n0 + 1)) ] && ! grep -q "crash loop" /var/log/1bit-webapp.log
check $? "1bit-update restart: a moment later still one proxy, no crash loop logged"

# ── the shutdown path (rc.shutdown's reverse-order stop loop) ─────────────────────────────────────────────────────
n_lem=$(count /data/started-lemond); n_comp=$(count /data/started-companions); n_web=$(count /data/started-proxy)
for s in $(ls /etc/init.d/* | sort -r); do "$s" stop > /dev/null 2>&1; done; rc=$?
all_dead=0
for f in /run/lemond-onebit-supervisor.pid /run/lemond-onebit.pid /run/1bit-loom-companions-supervisor.pid \
         /run/1bit-loom-companions.pid /run/1bit-webapp-supervisor.pid /run/1bit-webapp.pid; do
    alive "$f" && all_dead=1
done
[ "$rc" = 0 ] && [ "$all_dead" = 0 ] && [ ! -e /run/1bit-webapp-supervisor.pid ] && [ ! -e /run/1bit-webapp.pid ] &&
    [ ! -e /run/lemond-onebit-supervisor.pid ] && [ ! -e /run/lemond-onebit.pid ]
check $? "shutdown stop loop (rc.shutdown order): every supervisor and child is gone, pidfiles removed"
sleep 1
[ "$(count /data/started-lemond)" = "$n_lem" ] && [ "$(count /data/started-companions)" = "$n_comp" ] &&
    [ "$(count /data/started-proxy)" = "$n_web" ]
check $? "shutdown stop loop: nothing is restarted after the stop (no crash loop while shutting down)"

[ "$bad" = 0 ] && { echo "daemon_supervise_image: ok"; exit 0; }
echo "daemon_supervise_image: $bad FAILED"; exit 1
