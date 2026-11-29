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
# tests/sfs_writable_check_test.sh [repo-root]: os/v3/puppy/sfs-writable-check.sh on fixture SFSs, and that
# mk-huge-kernel.sh (umask 022) and cut.sh run it on the zdrvs they write (the rc4 zdrv of 28 Nov shipped
# lib/modules/<kver>/updates/ 0775 and its two .ko 0664). Exit 77 (skip) without mksquashfs/unsquashfs.
set -uo pipefail
root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
chk=$root/os/v3/puppy/sfs-writable-check.sh
for t in mksquashfs unsquashfs; do command -v "$t" > /dev/null || { echo "sfs_writable_check_test: skip (no $t)"; exit 77; }; done
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
k=7.4.0-rc4-1bit
mktree() {   # <dir>: a zdrv-shaped tree, all 0755 dirs / 0644 files, a symlink (0777, never checked)
    rm -rf "$1"; mkdir -p "$1/usr/lib/modules/$k/updates" "$1/usr/lib/firmware/amdnpu" "$1/etc/1bit"
    echo ko > "$1/usr/lib/modules/$k/updates/amdxdna.ko"; echo fw > "$1/usr/lib/firmware/amdnpu/x.bin"
    echo "kver=$k" > "$1/etc/1bit/kernel"; ln -s usr/lib "$1/lib"
    find "$1" -type d -exec chmod 0755 {} +; find "$1" -type f -exec chmod 0644 {} +
}
pack() { rm -f "$2"; mksquashfs "$1" "$2" -noappend -all-root -comp gzip -quiet -no-progress > /dev/null 2>&1; }
run() { bash "$chk" "$1" > "$t/out" 2>&1; echo $?; }

mktree "$t/a"; pack "$t/a" "$t/clean.sfs"
check "a clean zdrv passes (the lib symlink is 0777 and not counted)" '[ "$(run "$t/clean.sfs")" = 0 ]'

mktree "$t/a"; chmod 0775 "$t/a/usr/lib/modules/$k/updates"; chmod 0664 "$t/a/usr/lib/modules/$k/updates/amdxdna.ko"; pack "$t/a" "$t/rc4.sfs"
check "the rc4 shape (updates/ 0775, a .ko 0664) is refused" '[ "$(run "$t/rc4.sfs")" = 1 ]'
check "  and both paths are named" 'grep -q "^drwxrwxr-x /usr/lib/modules/$k/updates$" "$t/out" && grep -q "^-rw-rw-r-- /usr/lib/modules/$k/updates/amdxdna.ko$" "$t/out"'
check "  and the count is 2" 'grep -q "REFUSED: 2 group/other-writable" "$t/out"'

mktree "$t/a"; chmod 0646 "$t/a/usr/lib/firmware/amdnpu/x.bin"; pack "$t/a" "$t/ow.sfs"
check "an other-writable file is refused" '[ "$(run "$t/ow.sfs")" = 1 ]'

mktree "$t/a"; chmod 0775 "$t/a"; pack "$t/a" "$t/rootdir.sfs"
check "a group-writable SFS root (it becomes / in the union) is refused, named /" '[ "$(run "$t/rootdir.sfs")" = 1 ] && grep -q "^drwxrwxr-x /$" "$t/out"'

check "a missing SFS is a usage error (2), not a pass" '[ "$(run "$t/none.sfs")" = 2 ]'
echo junk > "$t/junk.sfs"
check "an unreadable SFS is 2, not a pass" '[ "$(run "$t/junk.sfs")" = 2 ]'

mh=$root/os/v3/puppy/mk-huge-kernel.sh
check "mk-huge-kernel.sh sets umask 022" 'grep -qx "umask 022" "$mh"'
check "mk-huge-kernel.sh runs the check on the zdrv it writes" 'grep -q "sfs-writable-check.sh\" \"\$out/kernel-modules-zdrv-\$kver.sfs\" ||" "$mh"'
check "cut.sh runs the check on the zdrv it ships" 'grep -q "bash \"\$here/sfs-writable-check.sh\" \"\$f\" || die" "$root/os/v3/puppy/cut.sh"'
exit $fail
