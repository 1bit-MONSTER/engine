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
# engine#3848 follow-up: on the BusyBox-init image the systemd package's /usr/bin/{systemctl,journalctl}
# are dead and /usr/sbin/{halt,shutdown} are systemd-sysv symlinks to systemctl in the bdrv layer, which
# shadows Puppy's own poweroff/reboot scripts.  os/v3/puppy/fix-init-commands.sh replaces the two CLIs
# with the BusyBox-init stubs, points halt/shutdown at Puppy's poweroff and teaches that script to map
# its halt/shutdown basenames to poweroff (shutdown -r still reaches reboot).  This exercises the helper
# and stubs on small fixtures only: the fixture poweroff prints its chosen action and never powers off.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
helper=$here/os/v3/puppy/fix-init-commands.sh
stub_sys=$here/os/v3/puppy/embed/usr/bin/systemctl
stub_jrn=$here/os/v3/puppy/embed/usr/bin/journalctl
hint='1bit OS uses BusyBox init: /etc/init.d/<service> {start|stop|restart}; logs in /var/log/messages and /data/logs'
t=$(mktemp -d) || exit 1
trap 'rm -rf "${t:?}"' EXIT
bad=0
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; bad=$((bad + 1)); fi; }

mkdir -p "$t/fixture/usr/sbin"
cat > "$t/fixture/usr/sbin/poweroff" <<'SH'
#!/bin/ash
script=""
for i in $@ ; do
    case $i in
        -r)
            if [ "${0##*/}" == "shutdown" ] && [ "$script" == "" ]; then
                script="reboot"
            fi
            shift ;;
    esac
done
if [ "$script" == "" ]; then
    script=${0##*/}
fi
echo "action=$script"
SH
chmod 755 "$t/fixture/usr/sbin/poweroff"

# 1. the poweroff mapping: halt and shutdown -> poweroff, shutdown -r and reboot -> reboot
cp -a "$t/fixture" "$t/pf"
out=$(sh "$helper" --poweroff-file "$t/pf/usr/sbin/poweroff" 2>&1)
check $? "--poweroff-file patches the Puppy poweroff script"
sh -n "$t/pf/usr/sbin/poweroff" || check 1 "patched fixture parses"
grep -qF '# 1bit engine: halt and shutdown use the Puppy poweroff/reboot scripts' "$t/pf/usr/sbin/poweroff"
check $? "poweroff script carries the mapping marker"
sh "$helper" --poweroff-file "$t/pf/usr/sbin/poweroff" > /dev/null 2>&1
check $? "--poweroff-file is idempotent"
ln -s poweroff "$t/pf/usr/sbin/halt"
ln -s poweroff "$t/pf/usr/sbin/shutdown"
ln -s poweroff "$t/pf/usr/sbin/reboot"
for spec in "halt:poweroff" "shutdown:poweroff" "shutdown -r:reboot" "reboot:reboot" "poweroff:poweroff"; do
    name=${spec%%:*}; want=${spec#*:}
    bin=$name; args=''
    case $name in *' '*) bin=${name%% *}; args=${name#* } ;; esac
    got=$(bash "$t/pf/usr/sbin/$bin" $args)
    [ "$got" = "action=$want" ]; check $? "$bin${args:+ $args} resolves to $want (got '$got')"
done

# 2. a badge-like layer: halt/shutdown symlinks -> systemctl become poweroff, no stubs are added
mkdir -p "$t/bdrv/usr/sbin"
ln -s ../bin/systemctl "$t/bdrv/usr/sbin/halt"
ln -s ../bin/systemctl "$t/bdrv/usr/sbin/shutdown"
sh "$helper" "$t/bdrv" > /dev/null 2>&1 || check 1 "helper fixes a bdrv-like layer"
[ "$(readlink "$t/bdrv/usr/sbin/halt")" = poweroff ]; check $? "bdrv halt symlink -> poweroff"
[ "$(readlink "$t/bdrv/usr/sbin/shutdown")" = poweroff ]; check $? "bdrv shutdown symlink -> poweroff"
[ ! -e "$t/bdrv/usr/bin/systemctl" ] && [ ! -L "$t/bdrv/usr/bin/systemctl" ]; check $? "tree mode does not add stubs without --stubs"

# 3. a layer carrying the old systemd binaries and Puppy poweroff gets stubs, patched script and links
mkdir -p "$t/main/usr/bin"
printf '#!/bin/sh\necho old-systemctl\n' > "$t/main/usr/bin/systemctl"
printf '#!/bin/sh\necho old-journalctl\n' > "$t/main/usr/bin/journalctl"
chmod 755 "$t/main/usr/bin/systemctl" "$t/main/usr/bin/journalctl"
cp -a "$t/fixture/usr/sbin" "$t/main/usr/sbin"
ln -s /bin/busybox "$t/main/usr/sbin/halt"
sh "$helper" "$t/main" > /dev/null 2>&1 || check 1 "helper fixes a main-puppy-like layer"
cmp -s "$stub_sys" "$t/main/usr/bin/systemctl"; check $? "systemctl replaced with the BusyBox-init stub"
cmp -s "$stub_jrn" "$t/main/usr/bin/journalctl"; check $? "journalctl replaced with the BusyBox-init stub"
[ "$(readlink "$t/main/usr/sbin/halt")" = poweroff ]; check $? "main puppy halt symlink -> poweroff"

# 4. stubs print the exact hint on stderr and exit non-zero; --check verifies the effective tree
for n in systemctl journalctl; do
    out=$("$t/main/usr/bin/$n" 2>&1 >/dev/null); rc=$?
    [ "$rc" -ne 0 ] && [ "$out" = "$hint" ]; check $? "$n stub exits non-zero and prints the exact BusyBox-init hint"
done
mkdir -p "$t/effective/usr/bin"
cp "$stub_sys" "$t/main/usr/bin/systemctl"
cp "$stub_jrn" "$t/main/usr/bin/journalctl"
cp -a "$t/main/usr/sbin" "$t/effective/usr/sbin"
cp "$stub_sys" "$t/effective/usr/bin/systemctl"; cp "$stub_jrn" "$t/effective/usr/bin/journalctl"
ln -sfn poweroff "$t/effective/usr/sbin/halt"
ln -sfn poweroff "$t/effective/usr/sbin/shutdown"
sh "$helper" --check "$t/effective" > /dev/null 2>&1; check $? "--check passes on a fixed effective tree"
ln -sfn systemctl "$t/effective/usr/sbin/halt"
sh "$helper" --check "$t/effective" > /dev/null 2>&1; [ $? -ne 0 ]; check $? "--check refuses halt -> systemctl"
ln -sfn poweroff "$t/effective/usr/sbin/halt"
printf '#!/bin/sh\nexit 0\n' > "$t/effective/usr/bin/systemctl"; chmod 755 "$t/effective/usr/bin/systemctl"
sh "$helper" --check "$t/effective" > /dev/null 2>&1; [ $? -ne 0 ]; check $? "--check refuses a systemctl that is not the stub (and does not run it)"
cp "$stub_sys" "$t/effective/usr/bin/systemctl"
sed -i '/halt|shutdown) script=poweroff/d' "$t/effective/usr/sbin/poweroff"
sh "$helper" --check "$t/effective" > /dev/null 2>&1; [ $? -ne 0 ]; check $? "--check refuses an unpatched poweroff script"

# 5. --stubs adds the stubs to a tree that has none; an unexpected poweroff script is refused atomically
mkdir -p "$t/empty"
sh "$helper" "$t/empty" --stubs > /dev/null 2>&1; check $? "helper --stubs works on an otherwise empty tree"
[ -x "$t/empty/usr/bin/systemctl" ] && cmp -s "$stub_sys" "$t/empty/usr/bin/systemctl"; check $? "--stubs adds executable systemctl"
printf '#!/bin/sh\necho not-the-puppy-script\n' > "$t/badpower"
before=$(sha256sum "$t/badpower")
sh "$helper" --poweroff-file "$t/badpower" > /dev/null 2>&1; [ $? -ne 0 ]; check $? "--poweroff-file refuses a script without the Puppy anchors"
[ "$(sha256sum "$t/badpower")" = "$before" ]; check $? "a refused --poweroff-file leaves the file byte-identical"

# 6. --check-sfs resolves the packed layers in overlay order (bdrv above puppy above fdrv above zdrv)
if command -v mksquashfs > /dev/null && command -v unsquashfs > /dev/null; then
    mkdir -p "$t/sfs-src/bdrv/usr/sbin" "$t/sfs-src/puppy/usr/bin" "$t/sfs-src/puppy/usr/sbin" \
             "$t/sfs-src/fdrv/usr/share/fdrv" "$t/sfs-src/zdrv/usr/share/zdrv" "$t/sfs"
    ln -s poweroff "$t/sfs-src/bdrv/usr/sbin/halt"
    ln -s poweroff "$t/sfs-src/bdrv/usr/sbin/shutdown"
    echo bdrv > "$t/sfs-src/bdrv/etc-marker"
    cp "$stub_sys" "$t/sfs-src/puppy/usr/bin/systemctl"
    cp "$stub_jrn" "$t/sfs-src/puppy/usr/bin/journalctl"
    chmod 755 "$t/sfs-src/puppy/usr/bin/systemctl" "$t/sfs-src/puppy/usr/bin/journalctl"
    cp "$t/fixture/usr/sbin/poweroff" "$t/sfs-src/puppy/usr/sbin/poweroff"
    sh "$helper" --poweroff-file "$t/sfs-src/puppy/usr/sbin/poweroff" > /dev/null 2>&1
    chmod 755 "$t/sfs-src/puppy/usr/sbin/poweroff"
    ln -s /bin/busybox "$t/sfs-src/puppy/usr/sbin/halt"
    echo fdrv > "$t/sfs-src/fdrv/usr/share/fdrv/marker"
    echo zdrv > "$t/sfs-src/zdrv/usr/share/zdrv/marker"
    mk_sfs() { mksquashfs "$1" "$2" -noappend -no-xattrs -quiet > /dev/null 2>&1; }
    ok_sfs=0
    for l in bdrv puppy fdrv zdrv; do mk_sfs "$t/sfs-src/$l" "$t/sfs/${l}_test.sfs" || ok_sfs=1; done
    check $ok_sfs "synthetic bdrv/puppy/fdrv/zdrv SFS built"
    sh "$helper" --check-sfs "$t/sfs" > /dev/null 2>&1; check $? "--check-sfs passes on fixed layers (bdrv halt/shutdown win)"
    ln -sfn systemctl "$t/sfs-src/bdrv/usr/sbin/halt"
    mk_sfs "$t/sfs-src/bdrv" "$t/sfs/bdrv_test.sfs" || check 1 "repack bdrv negative fixture"
    sh "$helper" --check-sfs "$t/sfs" > /dev/null 2>&1; [ $? -ne 0 ]; check $? "--check-sfs refuses bdrv halt -> systemctl even if puppy halt is fixed"
else
    echo "note: mksquashfs/unsquashfs absent; --check-sfs synthetic SFS arms not run"
fi

# 7. the build/cut wiring is present
for f in container-build.sh cut.sh; do
    grep -q 'fix-init-commands.sh' "$here/os/v3/puppy/$f"; check $? "$f calls fix-init-commands.sh"
done
for p in usr/bin/systemctl usr/bin/journalctl usr/sbin/poweroff usr/sbin/halt usr/sbin/shutdown; do
    grep -qx "$p" "$here/os/v3/puppy/embed/etc/1bit/release-owned"; check $? "release-owned lists $p"
done
if [ "$bad" = 0 ]; then echo "puppy_init_commands_test: ok"; exit 0; fi
echo "puppy_init_commands_test: $bad FAILED" >&2
exit 1
