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
# others, and is idempotent. Always runs: a stand-in xattr arm (CI); plus the real user.* xattrs where available.
set -u
here=$(cd "$(dirname "$0")/.." && pwd); S=$here/os/v3/puppy/embed/etc/init.d/06onboard-save-opaque
w=$(mktemp -d); trap 'rm -rf "$w"' EXIT
bad=0; ok() { echo "ok   $1"; }; no() { echo "FAIL $1"; bad=1; }
# ARM 1 (always runs, CI included): stand-in xattr tools that keep the marks in a side file ("<path>\t<attr>"), so the
# cleanup LOGIC is tested on a fake tree without an xattr-capable filesystem, root or overlayfs (review: a test that
# only ever SKIPs cannot fail).
mkdir -p "$w/bin"
cat > "$w/bin/fgetfattr" << 'G'
#!/bin/sh
[ "$1" = -h ] && shift   # the script reads marks with -h (a symlink is never followed)
[ "$1" = -n ] || exit 2
grep -qxF "$3	$2" "$FAKE_MARKS" 2> /dev/null && { printf '%s="y"\n' "$2"; exit 0; }
echo "$3: No data available" >&2; exit 1
G
cat > "$w/bin/fsetfattr" << 'G'
#!/bin/sh
[ "$1" = -h ] && shift
case $1 in
    -x) grep -vxF "$3	$2" "$FAKE_MARKS" > "$FAKE_MARKS.n" 2> /dev/null; mv "$FAKE_MARKS.n" "$FAKE_MARKS" ;;
    -n) printf '%s\t%s\n' "$5" "$2" >> "$FAKE_MARKS" ;;   # -n ATTR -v y FILE
    *) exit 2 ;;
esac
G
chmod 755 "$w/bin/fgetfattr" "$w/bin/fsetfattr"
cases() {   # <label> <getfattr> <setfattr> <attr>: build the tree, mark it, run, check
    lb=$1 G=$2 X=$3 A=$4 t=$w/$1; U=$t/upper; L=$t/lower
    mkdir -p "$U/usr/share/python-wheels" "$U/usr/lib/python3.14/ensurepip" "$U/usr/share/doc/python3-pip-whl" "$U/usr/share/other" \
             "$L/usr/share/python-wheels" "$L/usr/lib/python3.14/ensurepip" "$L/usr/share/other"
    : > "$L/usr/share/python-wheels/pip-25.1.1-py3-none-any.whl"; : > "$L/usr/lib/python3.14/ensurepip/__init__.py"; : > "$L/usr/share/other/x"
    for d in usr/share/python-wheels usr/lib/python3.14/ensurepip usr/share/doc/python3-pip-whl usr/share/other; do
        $X -n $A -v y "$U/$d" 2> /dev/null || return 77
    done
    op() { $G -n $A "$U/$1" 2> /dev/null | grep -q '="y"'; }
    run() { SAVE_UPPER=$U SAVE_LOWERS=$L SAVE_STATUS=$t/status SAVE_OPAQUE_ATTR=$A SAVE_GETFATTR=$G SAVE_SETFATTR=$X sh "$S" "${1:-start}"; }
    run
    op usr/share/python-wheels && no "$lb: python-wheels still opaque" || ok "$lb: python-wheels cleared (the image ships it non-empty)"
    op usr/lib/python3.14/ensurepip && no "$lb: ensurepip still opaque" || ok "$lb: ensurepip cleared"
    op usr/share/doc/python3-pip-whl && ok "$lb: python3-pip-whl kept (the image does not ship it)" || no "$lb: python3-pip-whl cleared though not in the image"
    op usr/share/other && ok "$lb: an unlisted directory is untouched" || no "$lb: an unlisted directory was cleared"
    grep -q 'cleared: /usr/share/python-wheels /usr/lib/python3.14/ensurepip - takes effect at the next boot' "$t/status" && ok "$lb: status says what was cleared" || no "$lb: status: $(cat "$t/status")"
    grep -q 'python3-pip-whl(not-in-image)' "$t/status" && ok "$lb: status names the kept one" || no "$lb: status does not name the kept one"
    run
    grep -q ' ok: no opaque python directory over the image' "$t/status" && ok "$lb: second run: nothing to do (idempotent)" || no "$lb: second run: $(cat "$t/status")"
    SAVE_UPPER=$t/none SAVE_LOWERS=$L SAVE_STATUS=$t/status2 SAVE_OPAQUE_ATTR=$A SAVE_GETFATTR=$G SAVE_SETFATTR=$X sh "$S" start
    [ $? = 0 ] && [ ! -e "$t/status2" ] && ok "$lb: no save layer: exits 0, writes nothing" || no "$lb: no save layer case"
    rm -f "$t/status"; run stop; [ ! -e "$t/status" ] && ok "$lb: stop: does nothing" || no "$lb: stop wrote a status"
    return 0
}
export FAKE_MARKS=$w/marks; : > "$FAKE_MARKS"
cases fake "$w/bin/fgetfattr" "$w/bin/fsetfattr" user.test.opaque || no "fake xattr arm could not run"
# ARM 1b: no xattr tools -> "unchecked", never the all-clear "ok: no opaque python directory" (review of #3687), and
# nothing is touched (the marks file is unchanged).
t=$w/nt; mkdir -p "$t/upper/usr/share/python-wheels" "$t/lower/usr/share/python-wheels"; : > "$t/lower/usr/share/python-wheels/p.whl"
SAVE_UPPER=$t/upper SAVE_LOWERS=$t/lower SAVE_STATUS=$t/status SAVE_OPAQUE_ATTR=user.test.opaque \
    SAVE_GETFATTR=$w/bin/no-such-getfattr SAVE_SETFATTR=$w/bin/fsetfattr sh "$S" start
grep -q ' unchecked: no getfattr/setfattr' "$t/status" 2> /dev/null && ! grep -q ' ok: ' "$t/status" &&
    ok "no getfattr: status says unchecked, not the all-clear" || no "no getfattr: status reads '$(cat "$t/status" 2> /dev/null)'"
# ARM 2 (where the filesystem allows user xattrs and the real tools exist): the same cases with real attributes.
if command -v getfattr > /dev/null 2>&1 && command -v setfattr > /dev/null 2>&1; then
    cases real getfattr setfattr user.test.opaque; [ $? = 77 ] && echo "note real-xattr arm not run: no user xattrs on this filesystem (the fake arm covers the logic)"
else
    echo "note real-xattr arm not run: no getfattr/setfattr (the fake arm covers the logic)"
fi
echo "save_opaque_test: $([ $bad = 0 ] && echo ok || echo FAIL)"
exit $bad
