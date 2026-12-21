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
# Copyright 2026 The 1bit Authors
#
# fix-init-commands.sh [--poweroff-file FILE | --check <root-dir> | --check-sfs <dir> | <root-dir> [--stubs]]
#
# engine#3848 follow-up: the image ships the Ubuntu systemd package (a hard dependency of
# systemd-sysv/libpam-systemd/dbus-user-session) but PID 1 is /bin/busybox init.  On the box:
#   /usr/sbin/halt -> ../bin/systemctl, /usr/sbin/shutdown -> ../bin/systemctl (bdrv layer, from
#   systemd-sysv), while /usr/sbin/poweroff is Puppy's ash script and /usr/sbin/reboot -> poweroff
#   (main puppy SFS).  bdrv sits above the main SFS (lowerdir=/pup_b:/pup_ro2:...), so the Puppy
#   halt link is shadowed; with no systemd manager, halt/shutdown cannot work.
#
# The fix has three parts and is applied to the unpacked layers before they are packed:
#   1. /usr/bin/systemctl and /usr/bin/journalctl are replaced by the BusyBox-init stub scripts from
#      embed/usr/bin (print the /etc/init.d and logs hint to stderr, exit 1), wherever they exist
#      (--stubs also adds them to a tree that has none, e.g. the main puppy layer).
#   2. Puppy's /usr/sbin/poweroff script maps its own basename halt or shutdown to poweroff, so
#      halt and a default shutdown power off while shutdown -r still reaches its reboot branch.
#   3. /usr/sbin/halt and /usr/sbin/shutdown, wherever an unpacked layer has them, become symlinks
#      to poweroff (which the overlay resolves to the Puppy poweroff script).
# The package itself is kept: apt-get removing systemd would also have to replace systemd-sysv,
# libpam-systemd and dbus-user-session and add systemd-standalone-sysusers; stubs are the viable fix.
#
# --poweroff-file patches one Puppy poweroff script in place (cut.sh's main-SFS patch, where the
# SFS is not unpacked here).  --check verifies a tree carrying the effective files of the image's
# SFS union (stubs exact/executable and answering with the hint + non-zero, poweroff patched and
# parseable, both halt and shutdown symlinked to poweroff).  --check-sfs builds that effective tree
# from the bdrv/puppy/fdrv/zdrv SFS files in a directory in the overlay's precedence order (bdrv over
# puppy over fdrv over zdrv) and calls --check, so the image build checks the packed artifact, not
# the source tree.  Nothing here executes poweroff, reboot, halt or shutdown; only the known stub
# scripts are run by --check / --check-sfs.
set -eu
prog=$(basename "$0")
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
stub_systemctl=$here/embed/usr/bin/systemctl
stub_journalctl=$here/embed/usr/bin/journalctl
marker='# 1bit engine: halt and shutdown use the Puppy poweroff/reboot scripts'
hint='1bit OS uses BusyBox init: /etc/init.d/<service> {start|stop|restart}; logs in /var/log/messages and /data/logs'
[ -f "$stub_systemctl" ] && [ -f "$stub_journalctl" ] || {
    echo "$prog: REFUSED: no stub scripts under $here/embed/usr/bin" >&2; exit 1; }

die() { echo "$prog: REFUSED: $*" >&2; exit 1; }

patch_poweroff() {
    f=$1
    [ -f "$f" ] && [ ! -L "$f" ] || die "$f is not a regular Puppy poweroff script"
    if ! grep -qF "$marker" "$f"; then
        grep -qE '^[[:space:]]*script=\$\{0##\*/\}[[:space:]]*$' "$f" || die "$f has no 'script=\${0##*/}' anchor (unexpected poweroff script)"
        grep -qE '^[[:space:]]*-r\)$' "$f" || die "$f has no shutdown -r branch (unexpected poweroff script)"
        tmp="${f}.1bit-tmp.$$"
        awk -v marker="$marker" '
            { print }
            !done && /^[[:space:]]*script=\$\{0##\*\/\}[[:space:]]*$/ {
                print marker
                print "case $script in"
                print " halt|shutdown) script=poweroff ;;"
                print "esac"
                done = 1
            }
            END { exit done ? 0 : 1 }
        ' "$f" > "$tmp" || { rm -f "$tmp"; die "could not insert the halt/shutdown mapping into $f"; }
        cat "$tmp" > "$f" || { rm -f "$tmp"; die "could not write $f"; }
        rm -f "$tmp"
    fi
    [ "$(grep -cF "$marker" "$f" || true)" = 1 ] || die "$f does not carry the mapping marker exactly once"
    grep -qF 'halt|shutdown) script=poweroff ;;' "$f" || die "$f has no halt|shutdown mapping"
    sh -n "$f" || die "$f does not parse after the mapping patch"
}

install_stub() {
    root=$1 name=$2 force=$3
    src=$4
    target=$root/usr/bin/$name
    if [ -e "$target" ] || [ -L "$target" ] || [ "$force" = 1 ]; then
        [ ! -d "$target" ] || [ -L "$target" ] || die "$target is a directory"
        mkdir -p "$root/usr/bin"
        rm -f "$target"
        cp "$src" "$target"
        chmod 0755 "$target"
    fi
    if [ -e "$target" ] || [ -L "$target" ]; then
        [ -f "$target" ] && [ ! -L "$target" ] || die "$target is not a regular file"
        cmp -s "$src" "$target" || die "$target is not the BusyBox-init stub"
        [ -x "$target" ] || die "$target is not executable"
    fi
}

fix_symlink() {
    root=$1 name=$2
    p=$root/usr/sbin/$name
    if [ -e "$p" ] || [ -L "$p" ]; then
        [ ! -d "$p" ] || [ -L "$p" ] || die "$p is a directory"
        rm -f "$p"
        ln -s poweroff "$p"
    fi
}

verify_stub() {
    f=$1 src=$2
    [ -f "$f" ] && [ ! -L "$f" ] || die "$f is not a regular file"
    cmp -s "$f" "$src" || die "$f is not the BusyBox-init stub"
    [ -x "$f" ] || die "$f is not executable"
    set +e
    out=$(LC_ALL=C "$f" 2>&1)
    rc=$?
    set -e
    [ "$rc" -ne 0 ] || die "$f exited 0 (expected non-zero)"
    [ "$out" = "$hint" ] || die "$f printed '$out' (expected '$hint')"
}

check_tree() {
    root=$1
    verify_stub "$root/usr/bin/systemctl" "$stub_systemctl"
    verify_stub "$root/usr/bin/journalctl" "$stub_journalctl"
    p=$root/usr/sbin/poweroff
    [ -f "$p" ] && [ ! -L "$p" ] || die "$p is missing or not a regular file"
    [ -x "$p" ] || die "$p is not executable"
    [ "$(grep -cF "$marker" "$p" || true)" = 1 ] || die "$p is not the patched Puppy poweroff script"
    grep -qF 'halt|shutdown) script=poweroff ;;' "$p" || die "$p has no halt|shutdown mapping"
    sh -n "$p" || die "$p does not parse"
    for n in halt shutdown; do
        l=$root/usr/sbin/$n
        [ -L "$l" ] || die "$l is not a symlink"
        [ "$(readlink "$l")" = poweroff ] || die "$l points to $(readlink "$l" 2>/dev/null || echo '?') (expected poweroff)"
    done
}

fix_tree() {
    root=$1 force=$2
    [ -d "$root" ] || die "no tree at $root"
    install_stub "$root" systemctl "$force" "$stub_systemctl"
    install_stub "$root" journalctl "$force" "$stub_journalctl"
    p=$root/usr/sbin/poweroff
    if [ -f "$p" ] && [ ! -L "$p" ]; then
        patch_poweroff "$p"
    fi
    fix_symlink "$root" halt
    fix_symlink "$root" shutdown
}

check_sfs_dir() {
    dir=$1
    [ -d "$dir" ] || die "no SFS directory at $dir"
    command -v unsquashfs >/dev/null 2>&1 || die "no unsquashfs to read the packed SFS"
    work=${TMPDIR:-/tmp}/1bit-fix-init-sfs.$$
    rm -rf "$work"
    mkdir -p "$work"
    trap 'rm -rf "$work"' EXIT HUP INT TERM
    for prefix in bdrv puppy fdrv zdrv; do
        sf=''
        for f in "$dir"/${prefix}_*.sfs; do
            if [ -f "$f" ]; then sf=$f; break; fi
        done
        [ -n "$sf" ] || die "no ${prefix}_*.sfs in $dir (cannot resolve the init commands)"
        mkdir -p "$work/$prefix"
        # selective extraction returns 0 and omits paths the layer does not have
        unsquashfs -q -n -d "$work/$prefix" "$sf" \
            usr/bin/systemctl usr/bin/journalctl usr/sbin/halt usr/sbin/shutdown usr/sbin/poweroff \
            > /dev/null 2>&1 || true
    done
    mkdir -p "$work/effective/usr/bin" "$work/effective/usr/sbin"
    for p in usr/bin/systemctl usr/bin/journalctl usr/sbin/halt usr/sbin/shutdown usr/sbin/poweroff; do
        for prefix in bdrv puppy fdrv zdrv; do
            src=$work/$prefix/$p
            if [ -e "$src" ] || [ -L "$src" ]; then
                cp -a "$src" "$work/effective/$p" || die "could not copy $p out of $dir/$prefix"
                break
            fi
        done
    done
    check_tree "$work/effective"
}

mode=fix
force=0
poweroff_file=''
root=''
sfs_dir=''
while [ $# -gt 0 ]; do
    case $1 in
        --help|-h)
            sed -n '/^# fix-init-commands.sh /,/^#   only the known stub scripts/p' "$0" | sed 's/^# \{0,1\}//'
            exit 0;;
        --poweroff-file)
            [ $# -ge 2 ] || die "--poweroff-file needs a path"
            mode=file; poweroff_file=$2; shift 2;;
        --check)
            [ $# -ge 2 ] || die "--check needs a root directory"
            mode=check; root=$2; shift 2;;
        --check-sfs)
            [ $# -ge 2 ] || die "--check-sfs needs a directory of bdrv/puppy/fdrv/zdrv SFS files"
            mode=check_sfs; sfs_dir=$2; shift 2;;
        --stubs)
            force=1; shift;;
        -*) die "unknown option $1";;
        *)
            [ -z "$root" ] || die "only one root directory is accepted"
            root=$1; shift;;
    esac
done
case $mode in
    file)
        [ -n "$poweroff_file" ] || die "--poweroff-file needs a path"
        patch_poweroff "$poweroff_file"
        echo "$prog: patched $poweroff_file (halt/shutdown -> poweroff)" ;;
    check)
        [ -n "$root" ] || die "--check needs a root directory"
        check_tree "$root"
        echo "$prog: check ok: systemctl/journalctl are BusyBox-init stubs; halt/shutdown -> poweroff" ;;
    check_sfs)
        [ -n "$sfs_dir" ] || die "--check-sfs needs a directory of bdrv/puppy/fdrv/zdrv SFS files"
        check_sfs_dir "$sfs_dir"
        echo "$prog: check-sfs ok ($sfs_dir): systemctl/journalctl are BusyBox-init stubs; halt/shutdown -> poweroff" ;;
    fix)
        [ -n "$root" ] || die "usage: $prog <root-dir> [--stubs] | --poweroff-file FILE | --check <root-dir> | --check-sfs <dir>"
        fix_tree "$root" "$force"
        # after fixing a layer tree, verify what is present (not every layer has every path)
        if [ -e "$root/usr/bin/systemctl" ] || [ -L "$root/usr/bin/systemctl" ]; then
            verify_stub "$root/usr/bin/systemctl" "$stub_systemctl"
        fi
        if [ -e "$root/usr/bin/journalctl" ] || [ -L "$root/usr/bin/journalctl" ]; then
            verify_stub "$root/usr/bin/journalctl" "$stub_journalctl"
        fi
        for n in halt shutdown; do
            p=$root/usr/sbin/$n
            if [ -e "$p" ] || [ -L "$p" ]; then
                [ -L "$p" ] && [ "$(readlink "$p" 2>/dev/null || true)" = poweroff ] || die "$p is not a symlink to poweroff"
            fi
        done
        if [ "$force" = 1 ]; then extra=', added'; else extra=''; fi
        echo "$prog: fixed $root (stubs where present$extra, poweroff mapping, halt/shutdown -> poweroff)" ;;
esac
