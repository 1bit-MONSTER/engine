#!/bin/bash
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
# engine#3939 (ask 3): the two end-to-end loop tests run the REAL updater, which resolves /data and the ESP from
# /proc/cmdline. They mount a fixture over it and used to trust the mount call: outside a private mount namespace
# that bind lands on the host's file and nothing notices. Both tests must prove the override before the updater runs.
# usage: e2e_cmdline_override_test.sh <engine root>
set -u
root=${1:?usage: e2e_cmdline_override_test.sh <engine root>}
fail=0
check() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: got '$2', wanted '$3'"; fail=1; fi; }

# the stick test keeps its check in a helper; the update test inlines it. Both must exist.
fn=$(awk '/^ *cmdline_is\(\) \{/{f=1} f{print} f&&/^ *\}$/{exit}' "$root/tests/stick_update_e2e_loop_test.sh")
[ -n "$fn" ] || { echo "FAIL no cmdline_is() in tests/stick_update_e2e_loop_test.sh"; fail=1; }
if [ -n "$fn" ]; then
    umount() { :; }   # the helper tidies up on failure; here it must not touch this machine
    eval "$fn"
    # Whatever this box booted, a slot name that is not in /proc/cmdline must be refused.
    cmdline_is /definitely-not-a-booted-slot >/dev/null 2>&1
    check "a /proc/cmdline that is not the fixture is refused" "$?" 1
fi
# the guard must accept the fixture it writes: extract the pattern and the fixture line from each script and apply one
# to the other, so a pattern that cannot match (a trailing space where the line has a '/') fails here. This is the only
# place that can catch it -- neither loop row runs in CI without root.
for t in update_e2e_loop_test.sh stick_update_e2e_loop_test.sh; do
    pat=$(sed -n 's/.*grep -q "\(\^BOOT_IMAGE=[^"]*\)".*/\1/p' "$root/tests/$t" | head -1 | sed 's/\$1/\/1bit/g; s/\$_slot/\/1bit/g')
    line=$(sed -n 's/.*echo "\(BOOT_IMAGE=[^"]*\)".*/\1/p' "$root/tests/$t" | head -1 \
           | sed 's/\$_slot/1bit/g; s/\$1/1bit/g' | sed 's#^BOOT_IMAGE=/*#BOOT_IMAGE=/#')
    if [ -n "$pat" ] && [ -n "$line" ] && grep -q -- "$pat" <<<"$line"; then
        echo "ok   $t: the guard pattern accepts the fixture line it writes"
    else
        echo "FAIL $t: the guard pattern '$pat' does not match its fixture line '$line'"
        fail=1
    fi
done
check "the stick test calls the check before each --rollback" \
      "$([ "$(grep -c 'cmdline_is /1bit' "$root/tests/stick_update_e2e_loop_test.sh")" -ge 2 ] && echo yes)" yes
check "the update test checks its fixture cmdline before the updater" \
      "$(grep -c 'cmdline_is "\$_slot" || return 2' "$root/tests/update_e2e_loop_test.sh")" 1
check "the update test's check runs before run_update's updater call" \
      "$(awk '/^run_update\(\)/{f=1} f&&/cmdline_is "\$_slot" \|\| return 2/{print "c"} f&&/sh "\$1"/{exit}' "$root/tests/update_e2e_loop_test.sh" | head -1)" "c"

[ "$fail" = 0 ] && { echo "all checks passed"; exit 0; }
echo "1 failed"; exit 1
