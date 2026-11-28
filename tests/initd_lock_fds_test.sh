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
# Every init script (the image's os/v3/puppy/embed/etc/init.d/*, the dev box's scripts/appliance/[0-9]*) that starts a
# background process closes box-hold's lock descriptors first (`exec 8>&- 9>&-`): run inside a box-hold ticket, a daemon
# would otherwise inherit fds 8/9, hold the box after the ticket, and be killed as a leftover at its end (engine#3642).
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
bad=0 n=0
for f in "$here"/os/v3/puppy/embed/etc/init.d/* "$here"/scripts/appliance/[0-9]*; do
    [ -f "$f" ] || continue
    grep -v '^[[:space:]]*#' "$f" | grep -qE '&[[:space:]]*($|#|"|;)|setsid|nohup' || continue   # starts nothing in the background
    n=$((n + 1))
    if grep -qx 'exec 8>&- 9>&-' "$f"; then echo "ok   ${f#$here/}"; else echo "FAIL ${f#$here/} starts a background process without exec 8>&- 9>&-"; bad=1; fi
done
[ "$n" -gt 0 ] || { echo "FAIL no init script found"; bad=1; }
echo "initd_lock_fds_test: $([ $bad = 0 ] && echo ok || echo FAIL) ($n script(s))"
exit $bad
