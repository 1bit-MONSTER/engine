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
# tests/init_nofds_test.sh <repo> -- engine#3643: a daemon started by a 1bit OS init script from inside a box-hold
# ticket must not inherit box-hold's lock descriptors (8, 9).
#   1. 1bit-nofds: a command started through it with descriptors 8 and 9 open holds neither; a missing command is
#      exit 127, no command is exit 2
#   2. every background launch line ('... &') of the init scripts that start daemons goes through $NOFDS, and the
#      su-started supervisors (51coder-llm-window, 52github-runner-pr-agent) through 1bit-nofds
set -u
root=${1:?usage: init_nofds_test.sh <repo>}
H=$root/os/v3/puppy/embed/usr/local/bin/1bit-nofds
fail=0; ok() { echo "ok   $*"; }; bad() { echo "FAIL $*"; fail=1; }
t=$(mktemp -d) || exit 1; trap 'rm -rf "$t"' EXIT

# 1. the helper
got=$(bash -c 'exec 8>"$1/l8" 9>"$1/l9"; echo "parent $(ls /proc/$$/fd | tr "\n" " ")"; "$2" sh -c "echo child \$(ls /proc/\$\$/fd | tr \"\\n\" \" \")"' x "$t" "$H")
parent=$(printf '%s\n' "$got" | sed -n 's/^parent //p'); child=$(printf '%s\n' "$got" | sed -n 's/^child //p')
case " $parent " in *" 8 "*) case " $parent " in *" 9 "*) ok "the caller holds 8 and 9 ($parent)" ;; *) bad "fixture: no 9 ($parent)" ;; esac ;; *) bad "fixture: no 8 ($parent)" ;; esac
case " $child " in *" 8 "*|*" 9 "*) bad "the daemon still holds a lock descriptor: $child" ;; *) ok "a command started through 1bit-nofds holds neither 8 nor 9 ($child)" ;; esac
"$H" /nonexistent/cmd 2> /dev/null; rc=$?; [ "$rc" = 127 ] && ok "a missing command: exit 127" || bad "missing command: rc $rc"
"$H" 2> /dev/null; rc=$?; [ "$rc" = 2 ] && ok "no command: exit 2 (usage)" || bad "no command: rc $rc"

# 2. the launch lines
for f in 06onboard-logs 10lemonade 21serial-console 24onboard-webapp; do
    p=$root/os/v3/puppy/embed/etc/init.d/$f
    # background launches: a non-comment line ending in '&' (not '&&'); every one goes through $NOFDS
    # (a command continued over several lines with a trailing backslash is judged as one line)
    joined() { awk '/^[[:space:]]*#/ && buf == "" { next } /\\$/ { buf = buf substr($0, 1, length($0) - 1); next } { print FNR ": " buf $0; buf = "" }' "$1"; }
    miss=$(joined "$p" | awk '/[^&]&[[:space:]]*$/ && !/\$NOFDS/')
    n=$(joined "$p" | awk '/[^&]&[[:space:]]*$/ && /\$NOFDS/ { n++ } END { print n + 0 }')
    [ -z "$miss" ] && [ "$n" -gt 0 ] && ok "$f: all $n background launch(es) go through \$NOFDS" || bad "$f: a launch without \$NOFDS: ${miss:-none found}"
    grep -q '^NOFDS=; \[ -x /usr/local/bin/1bit-nofds \] && NOFDS=/usr/local/bin/1bit-nofds$' "$p" && ok "$f: NOFDS is set, empty without the helper" || bad "$f: no NOFDS definition"
done
for f in 51coder-llm-window 52github-runner-pr-agent; do
    grep -q 'setsid nohup $(\[ -x /usr/local/bin/1bit-nofds \] && echo /usr/local/bin/1bit-nofds) bash -c' "$root/scripts/appliance/$f" \
        && ok "$f: the supervisor starts through 1bit-nofds (when installed)" || bad "$f: the su-started supervisor does not use 1bit-nofds"
done
[ "$fail" = 0 ] && echo "init_nofds: PASS" || echo "init_nofds: FAIL"
[ "$fail" = 0 ]
