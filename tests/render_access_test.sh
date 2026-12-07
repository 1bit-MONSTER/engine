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
# engine#3933: the image tree carries what the `render` group needs to use the GPU, the NPU and memory a mapped heap
# needs -- the udev rules that hand /dev/kfd, /dev/dri/renderD* and /dev/accel/accel* to it, and the limits drop-in that
# gives it unlimited memlock -- and `etc/1bit/release-owned` covers those paths, so a save layer's copy of one is moved
# out of the overlay by 1bit-update instead of shadowing the release's (the engine#3925 class). Coverage is asserted through
# release-owned's own matcher (one shell pattern per line, `case`, comments and blanks skipped), not by inspecting the
# text, because a pattern is what the updater acts on. Tree only: no image, no root, no device, no udev.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
rules=$here/os/v3/puppy/embed/etc/udev/rules.d
owned=$here/os/v3/puppy/embed/etc/1bit/release-owned
bad=0
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; bad=$((bad + 1)); fi; }

covers() {  # covers <path> -> the release-owned pattern that names it, empty when nothing does
    while IFS= read -r pat; do
        case $pat in ''|'#'*) continue ;; esac
        case $1 in $pat) printf '%s' "$pat"; return 0 ;; esac
    done < "$owned"
}

# only the rule lines: a comment or a blank line is not a permission, and a rule that grants nothing is the bug this
# file exists for, so every rule line has to name the group and the mode
rules_of() { grep -vE '^[[:space:]]*(#|$)' "$1"; }
grants() {  # grants <file> -> 0 when every rule line carries GROUP="render" and MODE="0660"
    [ -n "$(rules_of "$1")" ] || return 1
    ! rules_of "$1" | grep -qvE 'GROUP="render", MODE="0660"$'
}

for r in 99-1bit-kfd-render.rules 99-1bit-accel-render.rules; do
    [ -f "$rules/$r" ] && [ -s "$rules/$r" ]; check $? "the image tree carries $r"
    grep -q 'Licensed under the Apache License, Version 2.0' "$rules/$r" 2> /dev/null
    check $? "$r carries the Apache notice"
    grants "$rules/$r"; check $? "every rule in $r hands its node to the render group, 0660"
done

grep -qx 'KERNEL=="kfd", GROUP="render", MODE="0660"' "$rules/99-1bit-kfd-render.rules" 2> /dev/null
check $? "the kfd rule is KERNEL==\"kfd\", GROUP=\"render\", MODE=\"0660\""
grep -qx 'SUBSYSTEM=="drm", KERNEL=="renderD\*", GROUP="render", MODE="0660"' "$rules/99-1bit-kfd-render.rules" 2> /dev/null
check $? "and the renderD* nodes with it"
grep -qx 'SUBSYSTEM=="accel", KERNEL=="accel\*", GROUP="render", MODE="0660"' "$rules/99-1bit-accel-render.rules" 2> /dev/null
check $? "the accel rule is SUBSYSTEM==\"accel\", KERNEL==\"accel*\", GROUP=\"render\", MODE=\"0660\""

for p in etc/udev/rules.d/99-1bit-kfd-render.rules etc/udev/rules.d/99-1bit-accel-render.rules; do
    pat=$(covers "$p")
    [ -n "$pat" ]; check $? "release-owned covers $p"
    printf '%s\n' "$pat" | grep -q '1bit'; check $? "...through a pattern of the image's own ($p: ${pat:-none})"
done
# the two rules the image already shipped ride the same pattern: pinned so narrowing it cannot drop them silently
for p in etc/udev/rules.d/90-1bit-npu-power.rules etc/udev/rules.d/91-1bit-xhci-keepawake.rules; do
    [ -n "$(covers "$p")" ]; check $? "release-owned still covers $p"
done
# the negative control: a rule the BASE owns is the base's to change, and moving it out of a save layer would be the
# updater overreaching -- the matcher has to say no to it
[ -z "$(covers etc/udev/rules.d/70-uaccess.rules)" ]; check $? "a rule the base ships (70-uaccess.rules) is NOT covered"

# the NPU's memlock drop-in. pam_limits reads /etc/security/limits.d/ when a session's stack runs it: `sudo` and
# `sudo-i` do in this image, the console session does not go through PAM at all (it gets its ulimit from
# etc/profile.d/90onboard-limits instead, which the drop-in does not replace).
lim=$here/os/v3/puppy/embed/etc/security/limits.d/90-1bit-npu-memlock.conf
[ -f "$lim" ] && [ -s "$lim" ]; check $? "the image tree carries the NPU memlock drop-in"
grep -q 'Licensed under the Apache License, Version 2.0' "$lim" 2> /dev/null
check $? "the memlock drop-in carries the Apache notice"
[ "$(grep -vE '^[[:space:]]*(#|$)' "$lim")" = '@render - memlock unlimited' ]
check $? "and its only rule line is '@render - memlock unlimited'"
[ -n "$(covers etc/security/limits.d/90-1bit-npu-memlock.conf)" ]
check $? "release-owned covers the memlock drop-in"
# the base's own limits.conf is the base's: moving it out of a save layer would be the updater overreaching
[ -z "$(covers etc/security/limits.conf)" ]
check $? "the base's own limits.conf is NOT covered"

[ "$bad" = 0 ] && { echo "PASS render_access"; exit 0; }
echo "FAIL render_access ($bad check(s))"
exit 1
