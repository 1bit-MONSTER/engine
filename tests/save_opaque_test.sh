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
# os/v3/puppy/embed/etc/init.d/06onboard-save-opaque: clears an opaque mark over an image python directory, keeps the
# others, and is idempotent. Driven with a user.* attribute on temp dirs (no root, no overlay); SKIPs (77) where the
# filesystem has no user xattrs.
set -u
here=$(cd "$(dirname "$0")/.." && pwd); S=$here/os/v3/puppy/embed/etc/init.d/06onboard-save-opaque
for t in getfattr setfattr; do command -v $t > /dev/null 2>&1 || { echo "SKIP no $t"; exit 77; }; done
w=$(mktemp -d); trap 'rm -rf "$w"' EXIT
A=user.test.opaque; U=$w/upper; L=$w/lower
mkdir -p "$U/usr/share/python-wheels" "$U/usr/lib/python3.14/ensurepip" "$U/usr/share/doc/python3-pip-whl" "$U/usr/share/other" \
         "$L/usr/share/python-wheels" "$L/usr/lib/python3.14/ensurepip" "$L/usr/share/other"
: > "$L/usr/share/python-wheels/pip-25.1.1-py3-none-any.whl"; : > "$L/usr/lib/python3.14/ensurepip/__init__.py"; : > "$L/usr/share/other/x"
setfattr -n $A -v y "$U/usr/share/python-wheels" 2> /dev/null || { echo "SKIP no user xattrs on $(df -P "$w" | awk 'NR==2 {print $6}')"; exit 77; }
for d in usr/lib/python3.14/ensurepip usr/share/doc/python3-pip-whl usr/share/other; do setfattr -n $A -v y "$U/$d"; done
op() { getfattr -n $A "$U/$1" 2> /dev/null | grep -q '="y"'; }
run() { SAVE_UPPER=$U SAVE_LOWERS=$L SAVE_STATUS=$w/status SAVE_OPAQUE_ATTR=$A sh "$S" start; }
bad=0; ok() { echo "ok   $1"; }; no() { echo "FAIL $1"; bad=1; }
run
op usr/share/python-wheels && no "python-wheels still opaque" || ok "python-wheels cleared (the image ships it non-empty)"
op usr/lib/python3.14/ensurepip && no "ensurepip still opaque" || ok "ensurepip cleared"
op usr/share/doc/python3-pip-whl && ok "python3-pip-whl kept (the image does not ship it)" || no "python3-pip-whl cleared though not in the image"
op usr/share/other && ok "an unlisted directory is untouched" || no "an unlisted directory was cleared"
grep -q 'cleared: /usr/share/python-wheels /usr/lib/python3.14/ensurepip - takes effect at the next boot' "$w/status" && ok "status: $(cat "$w/status" | cut -c22-)" || no "status: $(cat "$w/status")"
grep -q 'python3-pip-whl(not-in-image)' "$w/status" && ok "status names the kept one" || no "status does not name the kept one"
run
grep -q ' ok: no opaque python directory over the image' "$w/status" && ok "second run: nothing to do (idempotent)" || no "second run: $(cat "$w/status")"
SAVE_UPPER=$w/none SAVE_LOWERS=$L SAVE_STATUS=$w/status2 SAVE_OPAQUE_ATTR=$A sh "$S" start; [ $? = 0 ] && [ ! -e "$w/status2" ] && ok "no save layer: exits 0, writes nothing" || no "no save layer case"
SAVE_UPPER=$U SAVE_LOWERS=$L SAVE_STATUS=$w/status3 SAVE_OPAQUE_ATTR=$A sh "$S" stop; [ ! -e "$w/status3" ] && ok "stop: does nothing" || no "stop wrote a status"
echo "save_opaque_test: $([ $bad = 0 ] && echo ok || echo FAIL)"
exit $bad
