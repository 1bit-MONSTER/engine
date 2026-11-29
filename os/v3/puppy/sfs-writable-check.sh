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
# sfs-writable-check.sh <sfs>
# Refuses an SFS that carries a group- or other-writable path (a directory, file or device; symlinks are always
# 0777 and are not checked). The zdrv is unioned over / and its modules are loaded by root: a group-writable
# lib/modules/<kver>/updates/ lets that group plant or swap a .ko that root's modprobe then loads (the rc4 zdrv
# of 28 Nov shipped updates/ 0775 and amdxdna.ko + ec_su_axb35.ko 0664, built under umask 002 - cl-flm's
# release-check dry run, 29 Nov). The root directory of the SFS counts too: it becomes / in the union.
# Reads the listing only (unsquashfs -lls), so it needs no root and changes nothing.
# Exit: 0 clean, 1 writable paths (printed, the first 20), 2 usage or an unreadable SFS.
set -uo pipefail
prog=sfs-writable-check
[ $# -eq 1 ] && [ -f "$1" ] || { sed -n "/^# $prog.sh /,/^# Exit:/p" "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
command -v unsquashfs > /dev/null || { echo "$prog: unsquashfs is missing" >&2; exit 2; }
listing=$(unsquashfs -lls "$1" 2> /dev/null) || { echo "$prog: cannot list $1" >&2; exit 2; }
[ -n "$listing" ] || { echo "$prog: $1 lists no entries" >&2; exit 2; }
# the mode string is field 1: type char, then rwx for user, group, other; group-write is char 6, other-write char 9
bad=$(printf '%s\n' "$listing" | awk '$1 ~ /^[-dbcps]/ && (substr($1, 6, 1) == "w" || substr($1, 9, 1) == "w") {
    p = $NF; sub(/^squashfs-root/, "", p); print $1, (p == "" ? "/" : p) }')
if [ -n "$bad" ]; then
    printf '%s\n' "$bad" | sed -n '1,20p' >&2
    echo "$prog: REFUSED: $(printf '%s\n' "$bad" | wc -l) group/other-writable path(s) in $(basename "$1")" >&2
    exit 1
fi
echo "   no group/other-writable path in $(basename "$1")"
exit 0
