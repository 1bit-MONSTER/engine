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
# vm-check.sh <iso|img> <work-dir> [seconds]
#
# <iso>    booted the way g2-probe.sh does: -kernel/-initrd out of the image, entry 0
# <img>    the shipped artifact (os/v3/puppy/mkimage.sh): GPT + ESP + 1BIT-DATA, booted through UEFI
#          firmware as a USB disk - shim, grub, then the kernel and initrd off the data partition - and
#          the serial menu entry selected over the serial line, which is how a headless box is driven
#          With Secure Boot ON, from `sb-vars.sh`'s variable store (this machine's MOK in db): that is the
#          one check a `-kernel` boot can never make, and it is the defect the 2 Nov board boot found -
#          `error: bad shim lock signature` on a kernel image nothing had signed. The `sb state` row is the
#          guest saying so from inside.
#
# The TPUPPY-RELEASE rows that can be answered without the board: U1 (a real shell, sudo, apt install),
# U3 (lemond up at boot with its key, reachable over the network) and the software half of U4 (the engine
# on PATH, the EC driver in Puppy's ADDLIST). Runs inside QEMU over a serial root shell, because Puppy's
# console is tty1 and nothing reads the serial port it writes to: the image's /etc/init.d/21serial-console
# opens one when the kernel command line carries 1bit.serial=1.
#
# Secure Boot is read as userspace reads it: the `efivarfs` row is /proc/mounts BEFORE anything is touched
# (the appliance has to have mounted it), then `mokutil --sb-state`, then `efibootmgr` - U4's "Secure Boot
# state readable and ON" and the tool U6's installer runs. Rows that need the hardware (HRX chat on the 8060S,
# the NPU through Lemonade, the installer writing an entry for a second disk, boot time and idle RAM) are
# printed as SKIP with the reason.
#
# --verdict-selftest runs only the row-verdict arms (no image, no VM) and exits 0 when they hold.
#
# exit 0 = every row that can run here passed, 1 = a row failed, 2 = the VM never came up.
set -uo pipefail
prog=$(basename "$0")
dir=$(cd "$(dirname "$0")" && pwd)
# Cycle 26 (#1111): the verdict rule itself is tested before anything boots. The bug this exists for is a row that
# reported PASS without running - a skip marker (`console-heals-skip-no-tui`) containing the row's own want string - so
# the arms below are exactly the ones that would have caught it, and they cost no VM. `--verdict-selftest` alone runs
# only these and exits, which is what a CI job should call.
if [ "${1:-}" = --verdict-selftest ]; then
    python3 "$dir/vm_check_verdict.py" || exit 1
    exit 0
fi
[ $# -ge 2 ] || { sed -n "/^# $prog/,/^# exit 0/p" "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
if python3 "$dir/vm_check_verdict.py" > /dev/null 2>&1; then
    echo "PASS U0 verdict    the row-verdict rule holds: a *-skip-* marker is SKIP, not PASS"
else
    python3 "$dir/vm_check_verdict.py" 2>&1 | sed 's/^/     /'
    echo "FAIL U0 verdict    the row-verdict rule is broken - fix vm_check_verdict.py before trusting this run"
    exit 2
fi
iso=$(cd "$(dirname "$1")" 2>/dev/null && pwd)/$(basename "$1")
work=$2
secs=${3:-600}
[ -f "$iso" ] || { echo "$prog: no such image: $iso" >&2; exit 2; }
for t in qemu-system-x86_64 xorriso python3 systemd-run curl; do
    command -v "$t" > /dev/null || { echo "$prog: $t is missing" >&2; exit 2; }
done
mkdir -p "$work" || exit 2
work=$(cd "$work" && pwd)
case $iso in
*.img) : ;;   # the artifact boots itself; its kernel and initrd live on the data partition
*)
    [ -f "$work/vmlinuz" ] || xorriso -osirrox on -indev "$iso" \
        -extract /vmlinuz "$work/vmlinuz" -extract /initrd.gz "$work/initrd.gz" > /dev/null 2>&1
    [ -s "$work/vmlinuz" ] && [ -s "$work/initrd.gz" ] || { echo "$prog: cannot extract the kernel from $iso" >&2; exit 2; }
    ;;
esac

rm -f "$work/ser" "$work/serial.log" "$work/qemu.out"
# The host port is picked, not assumed: 13305 here belongs to another lane's lemond, and the previous
# run's qemu can still hold the forward for a moment after its timeout, which fails qemu outright
# ("Could not set up host forwarding rule") before firmware runs - measured on the second cycle-4 run.
hostport=21305
i=0
while [ $i -lt 60 ]; do
    ss -lnt 2> /dev/null | grep -q ":$hostport " || break
    hostport=$((hostport + 2))
    i=$((i + 1))
done
# 22 is forwarded too: U7 is "the stick authorises the owner's key", and the only honest way to check it
# is to log in with that key over the network rather than to look at the file.
sshport=2222
i=0
while [ $i -lt 60 ]; do
    ss -lnt 2> /dev/null | grep -q ":$sshport " || break
    sshport=$((sshport + 2))
    i=$((i + 1))
done
# shellcheck disable=SC2054  # qemu arguments carry commas inside a single word
net=(-netdev user,id=n0,hostfwd=tcp:127.0.0.1:"$hostport"-:13305,hostfwd=tcp:127.0.0.1:"$sshport"-:22
     -device virtio-net-pci,netdev=n0)
# engine#3868 part 2: a row that has to run code this tree ships but the image does not yet carry. The guest reaches
# this host at 10.0.2.2 (qemu's user network), so the row fetches the tree's own downloader over http and checks its
# sha256 against the value pinned below - the row then proves WHICH bytes it ran, not just that some bytes ran - and
# a fixture manifest + fixture "Hugging Face" tree, one file of which is corrupt, come the same way. No image
# rebuild: what is measured is the downloader's write discipline (part -> verify -> rename, refuse on mismatch).
getbin=$dir/embed/usr/local/bin/1bit-model-get
fixtureport=21905
i=0
while [ $i -lt 60 ]; do
    ss -lnt 2> /dev/null | grep -q ":$fixtureport " || break
    fixtureport=$((fixtureport + 2))
    i=$((i + 1))
done
vmserve=$work/vm-serve
rm -rf "$vmserve"
mkdir -p "$vmserve/serve/up/card/resolve/r1" "$vmserve/serve/up/ckpt/resolve/rc" "$vmserve/serve/up/bad/resolve/rc"
cp "$getbin" "$vmserve/1bit-model-get"
cp "$dir/embed/usr/local/bin/1bit-console-menu" "$vmserve/1bit-console-menu"
cp "$dir/embed/usr/share/1bit/models.json" "$vmserve/models-tree.json"   # the registry, NOT the fixture manifest below
python3 - "$vmserve" <<'PY'
import hashlib, json, os, sys, shutil
root = sys.argv[1]
serve = os.path.join(root, "serve")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
card = {"schema_version": 1, "origins": {"checkpoint": {"kind": "hf", "repository": "up/ckpt", "revision": "rc"}},
        "variants": {"v": {"services": {"s": {"parameters": {
            "model": {"files": [{"path": "parameter/renamed.gguf", "origin": "@checkpoint/w.gguf"}]}}}}}}}
open(os.path.join(serve, "up/card/resolve/r1/model.json"), "w").write(json.dumps(card))
open(os.path.join(serve, "up/card/resolve/r1/tokenizer.json"), "w").write("tok\n")
open(os.path.join(serve, "up/ckpt/resolve/rc/w.gguf"), "w").write("WEIGHTS-1234567890\n")
open(os.path.join(serve, "up/bad/resolve/rc/w.gguf"), "w").write("WEIGHTS-1234567891\n")   # one byte off
ck = os.path.join(serve, "up/ckpt/resolve/rc/w.gguf")
files = [{"name": "model.json", "path": "model.json", "repo": "up/card", "revision": "r1",
          "sha256": sha(os.path.join(serve, "up/card/resolve/r1/model.json")),
          "size": os.path.getsize(os.path.join(serve, "up/card/resolve/r1/model.json"))},
         {"name": "tokenizer.json", "path": "tokenizer.json", "repo": "up/card", "revision": "r1",
          "sha256": sha(os.path.join(serve, "up/card/resolve/r1/tokenizer.json")), "size": 4}]
pin = {"name": "@checkpoint/w.gguf", "path": "w.gguf", "repo": "up/ckpt", "revision": "rc",
       "sha256": sha(ck), "size": os.path.getsize(ck)}
models = {"o/good": {"name": "good", "revision": "r1", "bytes": 1, "files": files + [pin]},
          "o/bad": {"name": "bad", "revision": "r1", "bytes": 1,
                    "files": files + [dict(pin, repo="up/bad")]}}
json.dump({"format": 1, "models": models}, open(os.path.join(root, "models.json"), "w"))
PY
python3 -m http.server "$fixtureport" --bind 127.0.0.1 --directory "$vmserve" > "$work/vm-serve.log" 2>&1 &
servepid=$!
getsha=$(sha256sum "$getbin" | cut -d' ' -f1)
mensha=$(sha256sum "$dir/embed/usr/local/bin/1bit-console-menu" | cut -d' ' -f1)
# engine#3868 part 2 step 3: the fixture manifest is signed the way a release signs one (a throwaway key - the image's
# /etc/1bit/release-pub is the release's key and cannot sign a fixture), and the guest is handed the tree's own verifier
# and that public key, so the row runs the check the downloader will run on a cut image rather than a stand-in.
# seal_manifest.py is release_sign.py's Ed25519, so it is served beside it.
cp "$dir/../../../tools/release_sign.py" "$dir/../../../tools/seal_manifest.py" "$vmserve/"
python3 -c 'import os, sys; open(sys.argv[1], "wb").write(os.urandom(32))' "$work/vm-seed"   # not in the served tree
printf '%s  models.json\n' "$(sha256sum "$vmserve/models.json" | cut -c1-64)" > "$vmserve/models.json.sha256"
python3 -I "$vmserve/release_sign.py" sign "$vmserve/models.json.sha256" --key "$work/vm-seed" --key-id vmcheck-v1 \
    --domain models > /dev/null || { echo "$prog: cannot sign the fixture model manifest" >&2; exit 2; }
python3 -I "$vmserve/release_sign.py" pubkey "$work/vm-seed" > "$vmserve/pub.hex" || exit 2
case $iso in
*.img)
    # Cycle 17 (pi-release, 3 Nov 10:4x): the artifact that gets handed off must NOT be the file this harness
    # boots. A boot writes to the image (a journal, /data, the minted API key), so the sha256 published in a
    # hand-off stops being the sha256 on disk the moment a VM has touched it - measured exactly that way: an
    # image was hashed, then booted here, and the gate was right to refuse the pair. Boot a COPY, always.
    bootimg=$work/artifact-under-test.img
    if [ "$(cd "$(dirname "$iso")" && pwd -P)/$(basename "$iso")" != "$bootimg" ]; then
        cp --sparse=always "$iso" "$bootimg" || { echo "$prog: cannot copy $iso for the boot" >&2; exit 2; }
        echo "INFO artifact      booting a copy ($bootimg); the hand-off file $iso is left untouched"
    fi
    # the shipped artifact: firmware boots the ESP, grub reads the data partition. With Secure Boot on and
    # this machine's certificate enrolled, an unsigned kernel stops at grub exactly as it did on the board.
    "$(dirname "$0")/sb-vars.sh" "$work/OVMF_VARS_SB.fd" > "$work/sb-vars.txt" 2>&1 || {
        cat "$work/sb-vars.txt" >&2
        echo "$prog: cannot build the Secure Boot variable store (os/v3/puppy/sb-vars.sh) - refusing to
       run the VM without Secure Boot, which is how a signing defect reached the board" >&2
        exit 2; }
    grep -E '^   ' "$work/sb-vars.txt"
    # shellcheck disable=SC2054  # same: commas belong to the qemu arguments
    boot=(-drive file="$bootimg",format=raw,if=none,id=d0 -device qemu-xhci -device usb-storage,drive=d0
          -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.secboot.fd
          -drive if=pflash,format=raw,file="$work/OVMF_VARS_SB.fd"
          -machine q35,smm=on -global driver=cfi.pflash01,property=secure,value=on)
    export SBBOOT=1
    ;;
*)
    boot=(-machine q35 -kernel "$work/vmlinuz" -initrd "$work/initrd.gz" -append "console=ttyS0 1bit.serial=1"
          -cdrom "$iso")
    echo "SKIP sb state      -kernel boots verify nothing; the Secure Boot row needs the .img (boot the artifact)"
    ;;
esac
# systemd-run --scope runs qemu in place, so the timeout wrapper is what has to end: when the rows are done
# the VM is stopped here by name instead of being left to its timeout. Three runs once overlapped and the
# next one could not even open its image ("Failed to get write lock"), while the previous VM still held the
# port the host probe was aimed at.
# the pattern has to name the file qemu was actually given: with the .img branch booting a copy, matching on
# $iso would find nothing and leave the VM holding its image and its forwarded ports until its own timeout.
qemuimg=${bootimg:-$iso}
vmqemu() { for p in $(pgrep -f "qemu-system-x86_64 -m.*$qemuimg" 2> /dev/null); do kill "$p" 2> /dev/null; done; }
# The fixture CDN the `U2 model get` row fetches from is this harness's, so it stops with the VM instead of holding
# its port for the next run (measured: the first boot called this with no definition and left the server up).
vmserve_stop() { [ -n "${servepid:-}" ] && kill "$servepid" 2> /dev/null; servepid=; }
# A host-side row (U3 lan, U7 ssh) measures a FORWARD, and a forward exists only while qemu does. The cycle-18 run
# had both of them fail "connection refused" while every in-guest row passed: the rows run after the row driver, the
# qemu budget (${secs}s) had expired, and the table read that as an image defect. Ask whether the VM is still there
# and say so, so a budget overrun can never be mistaken for a broken image again.
vm_alive() { pgrep -f "qemu-system-x86_64 -m.*$qemuimg" > /dev/null 2>&1; }
vm_gone() { echo "the VM was no longer running when this row ran (qemu budget ${secs}s) - not an image finding"; }
( timeout "$secs" systemd-run --user --scope -q -p MemoryMax=6G -- \
    qemu-system-x86_64 -m 4096 -smp 4 "${boot[@]}" -display none -vga std -no-reboot \
    "${net[@]}" -serial unix:"$work/ser",server,nowait ) > "$work/qemu.out" 2>&1 &

VMCHECK_DIR=$(cd "$(dirname "$0")" && pwd) export VMCHECK_DIR
# What the `U2 model get` row fetches, and what it must find: the fixture's port and the digest of the script it
# runs. Exported BEFORE the rows driver, or the row is built with an empty port and pins 0 - measured on the first
# boot, which ran `p=0; s=0` and whose curl went to port 0.
export VMCHECK_FIXTURE="$fixtureport" VMCHECK_GETSHA="$getsha" VMCHECK_MENSHA="$mensha"
ARTIFACT=$iso python3 - "$work" "$iso" > "$work/rows.txt" 2>&1 <<'PY'
import socket, sys, time, os, re, subprocess, shutil
# The row verdict lives in vm_check_verdict.py so this driver and `--verdict-selftest` cannot disagree about what a skip
# is; #1111 is the bug that came from having it here alone (a `*-skip-*` marker contains the row's own want string).
sys.path.insert(0, os.environ["VMCHECK_DIR"])
import vm_check_verdict as V
# The shipping driver's srcversion for the MEDIUM this harness is checking: F87D0BDF248067862F83BA3, the amdxdna in the
# v2026.47 base's zdrv, which every release since carries unchanged (a BASE cut cannot rebuild modules) and which passed
# on the board in v2026.47 and v2026.48 (orchestrator decision, 23 Nov: releases carry F87D0BDF). It predates patch 0014
# (temporal_only), so partition mode needs a zdrv rebuild, not this constant. Builds that share vermagic, signer and
# filename are told apart only by srcversion (cycle 26's EE1F36A2B9BA294CE11AD80 = 0008+0009+0011+0011v2 without the
# 0010 debugfs hook; the 0010 hook build for testing), so the medium has to answer for the build it is meant to carry.
# Another medium: AMDXDNA_SRCVERSION=<its value> vm-check.sh <img> <work>.
WANT_SV = os.environ.get("AMDXDNA_SRCVERSION", "F87D0BDF248067862F83BA3")
# The kernel release the medium must boot and its amdxdna must be built for. v2026.49 ships 7.4.0-rc4-1bit (owner,
# 29 Nov); KERNEL_RELEASE=7.4.0-rc1-1bit checks an rc1 medium (the go/no-go fallback). Measured on strixhalo booted on
# the rc4 slot: uname -r 7.4.0-rc4-1bit, amdxdna /lib/modules/7.4.0-rc4-1bit/updates/amdxdna.ko, srcversion
# F87D0BDF248067862F83BA3 (= WANT_SV), vermagic 7.4.0-rc4-1bit, signer 'strixhalo Secure Boot Kernel'.
WANT_KREL = os.environ.get("KERNEL_RELEASE", "7.4.0-rc4-1bit")
# it goes into shell snippets run in the VM: a typo must be a clear error, not a broken quote (reviews cl-nvfp4, cl-lb)
if not re.fullmatch(r"[0-9][0-9A-Za-z.+_-]*", WANT_KREL):
    sys.exit("vm-check: KERNEL_RELEASE=%r is not a kernel release (e.g. 7.4.0-rc4-1bit)" % WANT_KREL)
work = sys.argv[1]
artifact = sys.argv[2]
log = open(os.path.join(work, "serial.log"), "ab", buffering=0)
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
stop = time.time() + 60
while True:
    try:
        s.connect(os.path.join(work, "ser")); break
    except OSError:
        if time.time() > stop:
            print("FAIL boot           qemu never opened the serial socket", flush=True); sys.exit(2)
        time.sleep(0.2)

buf = b""
def read_until(token, timeout):
    """Read the serial stream until token, keeping everything in a rolling buffer."""
    global buf
    stop = time.time() + timeout
    while time.time() < stop:
        i = buf.find(token)
        if i >= 0:
            out, buf = buf[:i + len(token)], buf[i + len(token):]
            return out.decode("utf-8", "replace")
        s.settimeout(0.5)
        try:
            d = s.recv(65536)
        except socket.timeout:
            continue
        except OSError:
            return None
        if not d:
            return None
        log.write(d); buf += d
    return None

def menu_downs(img, work):
    """How many entries precede the serial root shell one, read out of the IMAGE's own grub.cfg.

    The harness used to send two downs, because the menu was headless, desktop, serial. Cycle 14 added the
    owner's "install to a disk" entry BEFORE the serial one, and a fixed count then booted the installer:
    the run reported "no serial shell" while ssh answered, i.e. the machine was up and the harness was on the
    wrong entry. Counting from the artifact means the rows follow the menu instead of a constant.
    """
    if not shutil.which("mcopy"):
        return 2
    try:
        out = os.path.join(work, "grub.cfg.from-image")
        subprocess.run(["mcopy", "-n", "-o", "-i", img + "@@1048576", "::/EFI/BOOT/grub.cfg", out],
                       check=True, capture_output=True)
        for i, line in enumerate(l for l in open(out) if l.startswith("menuentry ")):
            if "serial root shell" in line:
                return i
    except Exception as e:                     # no mcopy, no FAT, a different layout: the old constant
        print("INFO boot           grub.cfg not readable from the image (%s); assuming 2" % e, flush=True)
    return 2

# A disk image boots through grub, whose menu is also on the serial line. The serial entry carries pfix=nox,
# so the rows below measure the headless boot the appliance defaults to.
if artifact.endswith(".img"):
    if read_until(b"serial root shell", 120) is not None:
        downs = menu_downs(artifact, work)
        s.sendall(b"\x1b[B" * downs + b"\r")
        print("INFO boot           grub menu on serial, selected the serial-shell entry after %d down(s)" % downs,
              flush=True)

def read_until_re(pattern, timeout):
    """Like read_until, but for a regex; returns the text up to and including the match."""
    global buf
    stop = time.time() + timeout
    while time.time() < stop:
        m = re.search(pattern, buf)
        if m:
            out, buf = buf[:m.end()], buf[m.end():]
            return out.decode("utf-8", "replace")
        s.settimeout(0.5)
        try:
            d = s.recv(65536)
        except socket.timeout:
            continue
        except OSError:
            return None
        if not d:
            return None
        log.write(d); buf += d
    return None

# Wait for the shell itself, not only for the service's banner: on the cycle-4 image the shell came up and
# answered (root@puppypc31992:/$) while the banner never reached ttyS0, because rc.services' stdout at that
# point is not the console. Either evidence is enough, and a bare newline coaxes a prompt out.
def wait_shell(timeout):
    global buf
    stop = time.time() + timeout
    last_nudge = 0.0
    while time.time() < stop:
        if b"21serial-console: root shell on ttyS0" in buf or \
                re.search(rb"root@[^\r\n]{0,80}[$#] ", buf):
            return True
        if time.time() - last_nudge > 10:
            s.sendall(b"\n"); last_nudge = time.time()
        s.settimeout(0.5)
        try:
            d = s.recv(65536)
        except socket.timeout:
            continue
        except OSError:
            return False
        if not d:
            return False
        log.write(d); buf += d
    return False

if not wait_shell(240):
    # name the firmware refusal instead of only "no shell": with Secure Boot on, an unsigned kernel stops at
    # GRUB before init, which is exactly the failure that shipped to the board on 2 Nov
    reason = ""
    for line in open(os.path.join(work, "serial.log"), "rb").read().decode("utf-8", "replace").splitlines():
        if "bad shim lock signature" in line or "need to load the kernel first" in line or \
                "Access Denied" in line:
            reason = line.strip()
    if reason:
        print("FAIL sb chain      firmware refused the kernel: %s" % reason, flush=True)
    else:
        print("FAIL boot           no serial shell: no 21serial-console in the image, or it never ran", flush=True)
    sys.exit(2)
buf = b""   # the menu and the boot log are not row output

# The shell has to be READY FOR INPUT, not merely started: 21serial-console spawns it and prints its banner, and
# bash's readline setup then flushes the tty's pending input (TCSAFLUSH). A row sent in that window is simply
# discarded - measured on the cycle-15 image, where the first row sat waiting its whole 180 s and every row after
# it read one exchange behind (that shift is what a silent lost line looks like in a row table). So: a handshake.
# Each attempt sends a unique token and waits for it; only a shell that answers has finished initialising.
def handshake(tries=30):
    for i in range(tries):
        token = "1BIT-READY-%d" % i
        s.sendall(("echo %s\n" % token).encode())
        if read_until(token.encode(), 12) is not None:   # the echo alone proves the shell is reading
            return True
    return False

if not handshake():
    print("FAIL boot           the serial shell never answered a handshake (the harness would lose every row)",
          flush=True)
    sys.exit(2)

rows = [
    # Secure Boot is what the board runs: the chain shim -> grub -> kernel has to verify, and the guest has to
    # agree that it did. Only present when the VM booted with sb-vars.sh's store - a -kernel boot cannot.
    # Secure Boot as USERSPACE reads it: `mokutil` and `efibootmgr` both need efivarfs, and the appliance has
    # to have mounted it itself (03onboard-efivars) - a row that mounts it first proves nothing about the
    # image, which is the mistake pi-release's board script caught on cycle 9. So: read /proc/mounts BEFORE
    # touching anything, then ask mokutil. Measured on cycle 9: unmounted at row time (0 in /proc/mounts, 0
    # SecureBoot- entries) - and the very next rows then printed `SecureBoot enabled` and OVMF's boot entries
    # anyway, because **mokutil mounts efivarfs itself** when it cannot read efivars. That is precisely why
    # the mount is its own row and runs first: a tool repairing the state must not make the image look whole.
    *([("efivarfs", "grep -c ' /sys/firmware/efi/efivars ' /proc/mounts; "
        "ls /sys/firmware/efi/efivars 2>/dev/null | grep -c '^SecureBoot-'; "
        "grep -q ' /sys/firmware/efi/efivars ' /proc/mounts && echo efivarfs-mounted",
        "efivarfs-mounted"),
       ("sb state", "mokutil --sb-state 2>&1 | head -2; dmesg | grep -i 'secure boot' | head -2; "
        "dmesg | grep -i 'integrity: Loaded X.509' | head -1", "SecureBoot enabled"),
       # U6's "a firmware boot entry written": efibootmgr is the tool the installer runs, and it needs the
       # same efivars. BootCurrent is the firmware saying which entry it booted - the appliance's own name
       # only appears once an installer writes one, so that half stays the second-disk run.
       ("U6 efibootmgr", "efibootmgr 2>&1 | head -6; "
        "efibootmgr 2>&1 | grep -c '^BootCurrent:'; efibootmgr 2>&1 | grep -c '^Boot0'",
        "BootCurrent")] if os.environ.get("SBBOOT") == "1" else []),
    # The boot path the 2 Nov board panic made into a gate. Both rows read the RUNNING boot, not the tree:
    # (1) the boot media is PINNED on the command line, so init never scans another drive - the board's scan
    #     had the JetKVM's USB mass storage and the internal NVMe's ESP in it; (2) the initrd's own /init
    #     carries the rescue guard, so a failed boot writes /init-fail.log to 1BIT-DATA and keeps a console
    #     instead of exiting PID 1 (kernel panic, "Attempted to kill init! exitcode=0x00000000"). init copies
    #     /init* into /pup_new/initrd before switch_root, so /initrd/init is the file that actually ran.
    #     Since #3295 the pin is the boot medium's OWN data partition by filesystem UUID (pupsfs=UUID=<1BIT-DATA's UUID>),
    #     so a stick never boots the installed disk's 1BIT-DATA; the row reads the UUID of the device mounted at /data (blkid),
    #     which is right with a second 1BIT-DATA disk present too
    #     (it used to expect pupsfs=1BIT-DATA, the label form #3295 replaced, and failed every image since).
    ("boot pin",     "tr ' ' '\\n' < /proc/cmdline | grep '^pupsfs='; "
                     "d=$(awk '$2==\"/data\" {print $1; exit}' /proc/mounts); "
                     "u=$(blkid \"${d:-/nonexistent}\" 2>/dev/null | sed -n 's/.* UUID=\"\\([^\"]*\\)\".*/\\1/p' | head -1); "
                     "echo data-dev=${d:-none} data-uuid=${u:-none}; "
                     "[ -n \"$u\" ] && tr ' ' '\\n' < /proc/cmdline | grep -qx \"pupsfs=UUID=$u\" && echo boot-pin-uuid",
                     "boot-pin-uuid"),
    ("init guard",   "grep -c 'one_rescue' /initrd/init 2>/dev/null; "
                     "grep -c '1bit: PID 1 must never exit' /initrd/init 2>/dev/null; "
                     "n=$(grep -c 'one_rescue 1' /initrd/init); echo paths-guarded=$n; "
                     "[ \"$n\" = 3 ] && grep -q 'trap .one_rescue' /initrd/init && echo init-guard-3-paths",
                     "init-guard-3-paths"),
    # Cycle 14, item 1 - the GPU blocker the board found: HRX registered no device because nothing ever opened
    # libhsa-runtime64.so.1. Nothing bakes an HSA path into `1bit` by default (engine#1459 / #1460), so the
    # appliance's route is the fixed one the engine tries first: /opt/1bit/libhsa, the image's symlink into this
    # set, then /opt/rocm-therock/lib, and a recursive scan of /opt/rocm-therock only as a last resort
    # (engine#3919; the build's ONEBIT_HRX_LIBHSA, when set, is tried before all three). Even handed the file,
    # the pinned libhsa cannot load without its $ORIGIN siblings. This row asserts all three halves on the
    # artifact: the set at the path the scan walks as a last resort (/opt/rocm-therock/lib, which the pinned
    # symlink resolves INTO and the fallback names), no unresolved dependency, and a dlopen by BARE soname inside
    # the guest (what libggml-hrx does when the engine has not exported IREE_HAL_AMDGPU_LIBHSA_PATH).
    ("U3 hsa runtime", "ls -l /opt/rocm-therock/lib/libhsa-runtime64.so.1; "
                     "echo not-found=$(LD_LIBRARY_PATH=/opt/rocm-therock/lib ldd "
                     "/opt/rocm-therock/lib/libhsa-runtime64.so.1 2>&1 | grep -c 'not found'); "
                     "ls -ld /opt/1bit/libhsa; ls /opt/rocm-therock/lib | wc -l; "
                     "python3 -c 'import ctypes; ctypes.CDLL(\"/opt/rocm-therock/lib/libhsa-runtime64.so.1\"); "
                     "print(\"hsa-abs-ok\")' 2>&1 | tail -1; "
                     "LD_LIBRARY_PATH=/opt/rocm-therock/lib python3 -c 'import ctypes; "
                     "ctypes.CDLL(\"libhsa-runtime64.so.1\"); print(\"hsa-soname-ok\")' 2>&1 | tail -1; "
                     # the file's lines reach a CHILD only if they are exported - the cycle-13 file assigned
                     # them as plain variables in a sourced file, which exports nothing. This is the same
                     # question 10lemonade asks of it, answered by a subshell.
                     "sh -c '. /etc/1bit/libhsa.env; echo exported LD_LIBRARY_PATH=$LD_LIBRARY_PATH "
                     "SVM=$HSA_USE_SVM HRX=$HRX_ALLOW_NO_SVM' | grep -q 'LD_LIBRARY_PATH=/opt/rocm-therock/lib' "
                     "&& echo libhsa-env-exported",
                     "libhsa-env-exported"),
    # Cycle 14, item 1 second half: the GTT ceiling and CWSR are on the boot line (the reference Ubuntu install
    # runs ttm.pages_limit=31457280 ttm.page_pool_size=31457280 amdgpu.cwsr_enable=0; the cycle-13 image had
    # none of them). Read off the RUNNING boot, so it is the cmdline the kernel got, not the tree.
    ("boot gtt",     "tr ' ' '\\n' < /proc/cmdline | grep -E '^(ttm\\.|amdgpu\\.)'; "
                     "tr ' ' '\\n' < /proc/cmdline | grep -c '^ttm.pages_limit=31457280$'",
                     "ttm.pages_limit=31457280"),
    # engine#3088: the YMTC PC41Q-2TB this box ships is DRAM-less and the driver over-reads its 32-entry PRP list; with
    # `nvme.quirks=1e49:1081:dmapool_align_512` the fault stream stops (engine#2478: 2-83 IO_PAGE_FAULTs/h -> 0 over
    # 7 h). Read off the RUNNING boot like `boot gtt`, so a stick that lost the parameter is caught after the fact and
    # not by trusting the builder that would have written it.
    ("boot nvme quirk", "tr ' ' '\\n' < /proc/cmdline | grep -E '^nvme\\.'; "
                     "tr ' ' '\\n' < /proc/cmdline | grep -c '^nvme.quirks=1e49:1081:dmapool_align_512$'",
                     "nvme.quirks=1e49:1081:dmapool_align_512"),
    # Cycle 14, item 2: who owns tty1. `U2 tty1` reads what a person sees; this says which process put it
    # there, because the board run had a prompt in QEMU and none on the hardware and only this line names the
    # difference. 1bit-console is the appliance's own entry (inittab), plogin is what it replaced.
    ("U2 tty1 owner", "own=$(for p in /proc/[0-9]*; do t=$(readlink \"$p/fd/0\" 2>/dev/null); "
                     "case \"$t\" in /dev/tty1) tr -d '\\000' < $p/cmdline | tr '\\000' ' '; echo ;; esac; done | head -4); "
                     "printf 'tty1-owners: %s\\n' \"$(printf '%s' \"$own\" | tr '\\n' '|')\"; "
                     "pgrep -af 'getty|plogin' | head -3; "
                     "i=$(grep -c '^tty1::respawn:/usr/local/bin/1bit-console$' /etc/inittab); echo \"inittab-console=$i\"; "
                     "printf '%s' \"$own\" | grep -q '1bit-console' && ! printf '%s' \"$own\" | grep -qE 'getty|plogin' "
                     "&& [ \"$i\" -eq 1 ] && echo console-owns-tty1",
                     "console-owns-tty1"),
    # Cycle 14, item 5: release-check SKIPped `fans` on the board ("no /usr/sbin/1bit-board in this image").
    # The tool is os/mini/board.sh, installed as the path that row reads. On a machine whose EC it does not
    # know it must write nothing and say so - which is what this QEMU boot is.
    ("U4 board tool", "ls -l /usr/sbin/1bit-board | tail -1; /usr/sbin/1bit-board known; echo known-rc=$?; "
                     "/usr/sbin/1bit-board status 2>&1; /usr/sbin/1bit-board power-status 2>&1; "
                     "[ -x /usr/sbin/1bit-board ] && echo board-tool-present", "board-tool-present"),
    # Cycle 14, item 7 (owner): the "Install 1bit OS to a disk" entry, in the image"'"'s own grub.cfg - read off
    # the ESP of the disk it booted, not from the tree.
    ("U6 install entry", "mkdir -p /tmp/esp1; mount -o ro /dev/sda1 /tmp/esp1 2>/dev/null && { "
                     "grep -c 'install to a disk' /tmp/esp1/EFI/BOOT/grub.cfg; "
                     "grep -q 'install to a disk' /tmp/esp1/EFI/BOOT/grub.cfg && echo install-entry-grub; "
                     "umount /tmp/esp1; }", "install-entry-grub"),
    # ... and the guard, which is the part that must not be trusted to a person"'"'s typing: the boot disk is
    # refused both ways (--check, and the interactive path with the disk name fed in), with nothing written.
    ("U6 install guard", "1bit-console-install --check /dev/sda > /tmp/ci1.txt 2>&1; echo check-rc=$?; "
                     "tail -2 /tmp/ci1.txt; "
                     "printf '%s\\n' /dev/sda | 1bit-console-install > /tmp/ci2.txt 2>&1; "
                     "echo typed-rc=$?; grep -c REFUSED /tmp/ci2.txt; "
                     "1bit-console-install --list 2>&1 | head -4", "typed-rc=2"),
    # U1 as the board asked for it (owner, cycle 12): the LOGIN shell is bash, not only the bash binary
    # being present. /etc/passwd is what plogin -> getty -n -l /bin/autologin ends in.
    ("U1 login shell", "awk -F: '{print $1, $7}' /etc/passwd | head -4; "
                     "rootsh=$(awk -F: '{if ($1 == \"root\") print $7}' /etc/passwd); echo root=$rootsh; "
                     "[ \"$rootsh\" = /bin/bash ] && echo login-shell-bash", "login-shell-bash"),
    ("U1 shell",     "echo SHELL=$SHELL; command -v bash; bash --version | head -1", "bash"),
    # Cycle 28 (@pi-tui, the class #1168 shipped for eight hours): every shell script the image ships must parse under
    # BOTH parsers it meets in the field. `1bit-console-menu` is `#!/bin/sh`, so the appliance runs it with busybox ash,
    # which reads an apostrophe inside a double-quoted ${...} as literal text. bash reads the same bytes as an opening
    # quote and refuses the file - `${d:-this machine's disk}` gave `line 680: syntax error near unexpected token '('`,
    # 620 lines below the cause - and nothing in the image runs those scripts through bash, so no other row could see it.
    # The two parsers are the real ones: /etc/init.d runs under busybox sh at boot, while a person on the console gets
    # bash, the gate rows run in bash, and dash is what a Debian-family host reads them with (== sh's behaviour here).
    # Non-shell files (the two python helpers) are skipped by their own shebang rather than by a list that would rot.
    # Red/green in one boot, ~/wt/tui-vm/rowproof-shellparse.sh: GREEN on the image (45 scripts), RED with the smallest
    # instance of the class staged in /usr/local/bin (names the file and both parsers), RED again with the REAL pre-fix
    # 1bit-console-menu from #1168 at 90c89f9 (`unparsable: /usr/local/bin/1bit-console-menu:bash`, ash alone is happy),
    # and GREEN after restoring it.
    # (`shells-skip-no-scripts` is assembled from `m`/`sk` for the U4 selftest row's reason: written whole it matches
    # `skipping()` through the ECHO of this command, and this row was measured coming back SKIP with n=0 that way.)
    ("U1 shipped shells", "m=shells; sk=skip; n=0; bad=''; for f in /usr/local/bin/1bit-* /etc/init.d/*; do "
                     "[ -f \"$f\" ] || continue; "
                     "case \"$(sed -n 1p \"$f\")\" in '#!'*sh) ;; *) continue ;; esac; "
                     "n=$((n+1)); "
                     "bash -n \"$f\" 2>/dev/null || bad=\"$bad $f:bash\"; "
                     "sh -n \"$f\" 2>/dev/null || bad=\"$bad $f:sh\"; done; "
                     "if [ \"$n\" -eq 0 ]; then echo $m-$sk-no-scripts; "
                     "elif [ -n \"$bad\" ]; then echo \"unparsable:$bad\"; "
                     "else echo \"shells-parse: $n scripts under bash and sh\"; fi", "shells-parse:"),
    # U2 headless (owner, cycle 12 item 7): the default entry boots with no X, and tty1 is a login prompt.
    # Puppy's own chain does the second half - /etc/inittab has tty1::respawn:plogin and plogin execs
    # `getty -n -l /bin/autologin ... tty1` - so the row asserts the getty, which is what a person sees.
    # Cycle 13 (pi-release, 18:39): a headless boot has to reach tty1's prompt BY ITSELF. ttyS0 is not the
    # question - it is a root shell this image opens on purpose - so this row reads tty1's OWN screen through
    # the image's own /usr/local/bin/1bit-tty1 (the kernel's VGA text buffer, /dev/vcsa1: what a person in
    # front of the box sees). rc.country's first-boot dialogs (keyboard, locale, timezone) print there, so any
    # of their words on that screen is a FAIL - nothing answers a console dialog on an appliance - and a
    # screen with nothing on it is its own verdict, because then the prompt never came either.
    ("U2 tty1",      "1bit-tty1 1 | head -10; "
                     "if 1bit-tty1 1 | grep -qiE 'keyboard|locale|timezone|quicksetup|country'; then "
                     "echo tty1-wizard-text; elif [ -n \"$(1bit-tty1 1 | tr -d ' \\n')\" ]; then "
                     "echo tty1-no-wizard; else echo tty1-screen-empty; fi", "tty1-no-wizard"),
    ("U2 headless",  "tr ' ' '\\n' < /proc/cmdline | grep '^pfix='; "
                     "pgrep -x Xorg > /dev/null && echo X-RUNNING || echo no-X-server; "
                     "pgrep -af 'getty.*tty1' | head -1; "
                     "pgrep -af 'Xorg|X ' | head -1", "no-X-server"),
    # Cycle 15, item C, read off the RUNNING boot: the LAST console= wins, and it has to be tty0 or the screen
    # shows nothing while the SFS are copied into RAM - the owner's "it hangs hard here" on the c14 board boot,
    # where /dev/console was ttyS0 and every userspace progress line went to the serial port instead.
    ("boot console", "tr ' ' '\\n' < /proc/cmdline | grep '^console='; "
                     "last=$(tr ' ' '\\n' < /proc/cmdline | sed -n 's/^console=//p' | tail -1); "
                     "[ \"$last\" = tty0 ] && echo console-is-tty0", "console-is-tty0"),
    # Cycle 15, item D: the board's only non-fault dmesg lines were a pcspkr double registration (snd_pcsp and
    # pcspkr both bind the PC speaker; the ALSA one is blacklisted in the image) and an HDMI infoframe error that
    # amdgpu prints on an unconnected output and that is left alone. This row reads the file that does it and
    # what actually bound, so a later edit that drops the file is visible here rather than in a boot log nobody reads.
    ("boot quiet",   "grep -H 'blacklist' /etc/modprobe.d/1bit-quiet.conf 2>&1 | head -2; "
                     "echo snd_pcsp-loaded=$(lsmod | grep -c '^snd_pcsp'); "
                     "dmesg | grep -ci 'pcspkr' ; echo quiet-boot-checked", "quiet-boot-checked"),
    # Cycle 15, item B: the appliance is 1bit-os. rc.sysinit only invents puppypcNNNNN while /etc/hostname still
    # holds the stock word, so this reads the running hostname AND the file that decides the next boot.
    ("U1 hostname",  "hostname; cat /etc/hostname; grep -c 1bit-os /etc/hosts; "
                     "[ \"$(hostname)\" = 1bit-os ] && [ \"$(cat /etc/hostname)\" = 1bit-os ] && echo hostname-1bit-os",
                     "hostname-1bit-os"),
    # Cycle 15, item A - the headline. Three rows, because "a menu exists" and "a person can use it" are two
    # different claims: (1) the SCREEN a person sees carries the menu (tty1's own VGA text buffer via the image's
    # own 1bit-tty1, the reader the U2 tty1 row already uses); (2) the status block behind it answers every line
    # the owner asked for, as data; (3) every item runs without a keyboard (--selftest) - an item that only works
    # when a human presses it is exactly what a later run cannot re-check.
    ("U2 menu",      "1bit-tty1 1 | head -30; "
                     "if 1bit-tty1 1 | grep -q 'Show the API key' && 1bit-tty1 1 | grep -q 'Reboot / power off'; then "
                     "echo tty1-menu; elif 1bit-tty1 1 | grep -q 'root@'; then echo tty1-bare-shell; "
                     "else echo tty1-nothing; fi", "tty1-menu"),
    # Cycle 26, item 1 (owner: "CONSOLE GARBLED ... painting over the TUI panels and the menu"): the row that would have
    # caught it, and the one that keeps it caught. The console TUI repaints only the cells whose CONTENT changed since its
    # own last frame, so before #1093 ONE line written to tty1 was a wrong screen for ever - measured on the shipped
    # 2fc6909c…: two stray lines still on screen 4.3 s later AND after a keypress sent through the keyboard. The appliance
    # keeps writers on this screen by design (`1bit-release-check` announces an NPU hold, `puppy-check.sh` does the same),
    # so the answer is not "nobody may write" but "a stray line costs one second". This row writes two of them into the
    # console the TUI owns, waits out one repaint, and asks for the same landmarks U2 menu asks for. On an image whose
    # console is the dialog menu (no `1bit-console-tui`) it SKIPs: `dialog` repaints on input by nature, so the question does
    # not apply there. Red/green proved in ~/wt/tui-vm/rowproof-console-heals.sh (one boot, both binaries): RED on
    # 2fc6909c… ("console-garbled actions=9 stray=2"), GREEN on the merged artifact.
    # (both skip markers are assembled from `m`/`sk` for the reason the U4 selftest row above spells out: written whole,
    # they match `skipping()` through the ECHO of this very command, and the row becomes a SKIP on every run.)
    ("U2 console heals", "m=console-heals; sk=skip; "
                     "if ! pgrep -f 1bit-console-tui > /dev/null 2>&1; then echo $m-$sk-no-tui; "
                     "elif [ ! -w /dev/tty1 ]; then echo $m-$sk-no-tty1; "
                     "else printf '%s\\n' \"[  999.000000] amdxdna 0000:c6:00.1: [drm] *ERROR* stray line one\" "
                     "\"[  999.100000] amdxdna 0000:c6:00.1: [drm] *ERROR* stray line two\" > /dev/tty1 2>/dev/null; "
                     "sleep 2; scr=$(1bit-tty1 1 2>/dev/null); "
                     "n=$(printf '%s\\n' \"$scr\" | grep -cE '^ ?[1-9] [A-Z]'); stray=$(printf '%s\\n' \"$scr\" | grep -c 'stray line'); "
                     "echo \"actions=$n stray=$stray\"; "
                     "if [ \"$n\" -ge 9 ] && [ \"$stray\" -eq 0 ] && printf '%s\\n' \"$scr\" | grep -q 'Reboot / power off' "
                     "&& printf '%s\\n' \"$scr\" | grep -q 'Show the API key'; then echo console-heals; "
                     "else echo console-garbled; fi; fi", "console-heals"),
    # every line the owner asked for, by name and present rather than at column 0 (two of them share a line);
    # `Secure` matches "Secure Boot", and the four-letter words are unambiguous in this block
    ("U2 menu status", "1bit-console-menu --status 2>&1 | head -10; "
                     "for w in Lemonade GPU NPU Secure Fans Data Models; do "
                     "1bit-console-menu --status 2>&1 | grep -q \"$w\" || echo missing-line-$w; done; "
                     "1bit-console-menu --status 2>&1 | grep -q 'http://' && echo menu-status-lines",
                     "menu-status-lines"),
    ("U2 menu actions", "1bit-console-menu --selftest > /tmp/menu-self.txt 2>&1; echo selftest-rc=$?; "
                     "grep -E '^(--- item|item [0-9] FAILED|api-key-shown|auth-mode|models-listed|install-guard-checked|desktop-available|shell-bash|logs-shown|power-noop)' "
                     "/tmp/menu-self.txt | tr '\\n' ' '", "selftest-rc=0"),
    # #3868 part 1: item 4 (Models) is the half the cut cannot see. `models-plan-check.sh` proves the BUILDER honours
    # a plan that already exists; nothing yet proved the appliance's own screen writes a plan at all. Part 2 keys that
    # choice by REGISTRY ID (`org/name`), not by file name, and that is what this row measures: it fetches the tree's
    # menu (sha256 pinned, like the downloader row - the image's own copy predates the change, and this row has to
    # prove the bytes it ran) and runs it inside the real VM against the list the image SHIPS.
    #   a  the menu that ran is the tree's (sha256 pinned and printed)
    #   b  the verdict row names the id
    #   c  the plan holds `<id>\t<MB>` under a header that says registry id
    #   d  a selection that cannot fit is refused with NO plan file
    #   e  the id is a key in the tree's models.json and every file it lists carries a sha256 - the resolution a
    #      fetch goes through (the image's own /usr/share/1bit/models.json arrives with the next cut; its absence
    #      is a fact about this image, not about this row, so the row prints the manifest it used)
    # The model is the shipped list's own first row, not a name in this file - the registry moves and a hardcoded name
    # would red the row for the wrong reason. The marker is assembled at run time so the wanted string never sits in
    # the row's own command text (measured: a quoted marker in the command passes even when its arm failed).
    ("U2 menu picker", "p=" + os.environ.get("VMCHECK_FIXTURE", "0") + "; s=" + os.environ.get("VMCHECK_MENSHA", "0")
                     + "; f=http://10.0.2.2:$p; "
                     "t=/usr/share/1bit/model-picker.tsv; ls -l $t | awk '{print \"shipped-list-bytes=\" $5}'; "
                     "r=$(grep -v '^#' $t | head -1); n=$(printf '%s' \"$r\" | cut -f1); b=$(printf '%s' \"$r\" | cut -f3); "
                     "mb=$(( (b + 1048575) / 1048576 )); echo \"pick=$n bytes=$b expect-mb=$mb\"; ok=; "
                     "for i in 1 2 3 4 5 6 7 8 9 10; do curl -fsS -m 5 $f/1bit-console-menu -o /tmp/pm 2>/dev/null "
                     "&& break; sleep 1; done; chmod +x /tmp/pm; "
                     "m=$(sha256sum /tmp/pm 2>/dev/null | cut -d' ' -f1); echo \"menu=$m\"; [ \"$m\" = \"$s\" ] && ok=${ok}a; "
                     "curl -fsS -m 5 $f/models-tree.json -o /tmp/pj.json; echo \"manifest=$(sha256sum /tmp/pj.json | cut -d' ' -f1)\"; "
                     "rm -f /tmp/pick-plan.txt; "
                     "ONEBIT_MODEL_PICKER=$t ONEBIT_MODEL_PLAN=/tmp/pick-plan.txt ONEBIT_PICK_AVAIL_MB=$((mb + 1024)) "
                     "ONEBIT_PICK_SELECT=\"$n\" ONEBIT_PICK_WRITE=1 sh /tmp/pm --run 4 > /tmp/pick-out.txt 2>&1; "
                     "g=$(grep -F -- \"$n|\" /tmp/pick-out.txt | head -1); printf '%s\\n' \"$g\"; "
                     "case $g in \"$n|\"*) ok=${ok}b;; esac; "
                     "sed -n 1,2p /tmp/pick-plan.txt 2>/dev/null; "
                     "l=$(sed -n 2p /tmp/pick-plan.txt); "
                     "[ \"$(printf '%s' \"$l\" | cut -f1)\" = \"$n\" ] && [ \"$(printf '%s' \"$l\" | cut -f2)\" = \"$mb\" ] "
                     "&& grep -q 'registry id' /tmp/pick-plan.txt && ok=${ok}c; "
                     "rm -f /tmp/pick-plan.txt; "
                     "ONEBIT_MODEL_PICKER=$t ONEBIT_MODEL_PLAN=/tmp/pick-plan.txt ONEBIT_PICK_AVAIL_MB=1 "
                     "ONEBIT_PICK_SELECT=\"$n\" ONEBIT_PICK_WRITE=1 sh /tmp/pm --run 4 > /tmp/pick-small.txt 2>&1; "
                     "grep -q 'does not fit: short by' /tmp/pick-small.txt && [ ! -e /tmp/pick-plan.txt ] && ok=${ok}d; "
                     "python3 -c 'import json,sys; f=((json.load(open(\"/tmp/pj.json\"))[\"models\"]).get(sys.argv[1]) or {}).get(\"files\") or []; print(\"resolved\", len(f)); sys.exit(0 if f and all(x.get(\"sha256\") for x in f) else 1)' \"$n\" "
                     "&& ok=${ok}e; "
                     "m=picker-listed-by; echo arms=$ok; [ \"$ok\" = abcde ] && echo \"$m-id\"",
                     "picker-listed-by-id"),
    # #3868 part 2: what the picker's plan is fetched WITH. The image does not ship 1bit-model-get yet (that is a
    # release cut, not this row), so the guest pulls the tree's own copy over 10.0.2.2 and the row prints the digest
    # it ran - `script=<sha>` plus arm `a` are the proof of WHICH bytes ran, so a changed script reds the row instead
    # of quietly testing something else. It then fetches twice off a fixture manifest served the same way: the good
    # card must install, and at the path the CARD links it to (`parameter/renamed.gguf`) rather than the origin's
    # name; the corrupted one must be refused by name, exit non-zero, and leave neither a destination file nor a
    # `.part`. A refusal that leaves either behind fails arm `d` - that is the whole point of the write. Arm `f` is
    # step 3: the fixture manifest's digest is signed with a throwaway key the row serves beside the tree's verifier,
    # so a manifest whose signature is missing is refused before anything is fetched - the same check a cut image runs.
    ("U2 model get", "p=" + os.environ.get("VMCHECK_FIXTURE", "0") + "; s=" + os.environ.get("VMCHECK_GETSHA", "0")
                     + "; f=http://10.0.2.2:$p; ok=; "
                     "for i in 1 2 3 4 5 6 7 8 9 10; do curl -fsS -m 5 $f/1bit-model-get -o /tmp/mg 2>/dev/null "
                     "&& break; sleep 1; done; "
                     "g=$(sha256sum /tmp/mg 2>/dev/null | cut -d' ' -f1); echo \"script=$g\"; "
                     "[ \"$g\" = \"$s\" ] && ok=${ok}a; "
                     "rm -rf /tmp/rel; mkdir -p /tmp/rel; "
                     "for x in release_sign.py seal_manifest.py pub.hex models.json models.json.sha256 "
                     "models.json.sha256.sig; do curl -fsS -m 5 $f/$x -o /tmp/rel/$x 2>/dev/null || break; done; "
                     "[ -s /tmp/rel/models.json ] && [ -s /tmp/rel/pub.hex ] && ok=${ok}b; "
                     "j=/tmp/rel/models.json; v=/tmp/rel/release_sign.py; "
                     "e=\"ONEBIT_MODELS_VERIFIER=$v ONEBIT_MODELS_PUB=/tmp/rel/pub.hex\"; "
                     "rm -rf /tmp/mg-md; "
                     "env $e ONEBIT_MODELS_JSON=$j ONEBIT_MODELS_DIR=/tmp/mg-md ONEBIT_MODEL_BASE=$f/serve "
                     "python3 /tmp/mg o/good > /tmp/mg-good.txt 2>&1 "
                     "&& [ -f /tmp/mg-md/good/tokenizer.json ] && [ -f /tmp/mg-md/good/parameter/renamed.gguf ] "
                     "&& [ ! -e /tmp/mg-md/good/parameter/w.gguf ] && ok=${ok}c; "
                     "env $e ONEBIT_MODELS_JSON=$j ONEBIT_MODELS_DIR=/tmp/mg-md ONEBIT_MODEL_BASE=$f/serve "
                     "python3 /tmp/mg o/bad > /tmp/mg-bad.txt 2>&1; rb=$?; "
                     "grep -q \"REFUSED @checkpoint/w.gguf\" /tmp/mg-bad.txt && [ $rb -ne 0 ] "
                     "&& [ ! -e /tmp/mg-md/bad/parameter/renamed.gguf ] "
                     "&& [ ! -e /tmp/mg-md/bad/parameter/renamed.gguf.part ] && ok=${ok}d; "
                     "env $e ONEBIT_MODELS_SIG=/tmp/nothing.sig ONEBIT_MODELS_JSON=$j "
                     "ONEBIT_MODELS_DIR=/tmp/mg-unsigned ONEBIT_MODEL_BASE=$f/serve "
                     "python3 /tmp/mg o/good > /tmp/mg-unsigned.txt 2>&1; ru=$?; "
                     "grep -q 'is not signed' /tmp/mg-unsigned.txt && [ $ru -eq 4 ] "
                     "&& [ ! -e /tmp/mg-unsigned/good ] && ok=${ok}f; "
                     "m=model-get-verified; echo arms=$ok; [ \"$ok\" = abcdf ] && echo \"$m-refused\"",
                     "model-get-verified-refused"),
    # Cycle 17 item 4: the menu's probes run with Lemonade's environment, and no line is cut in the middle of a
    # word (the c16 board showed "firmware prese"). Both are read off the shipped script and its own status
    # block, so an edit that drops either is a red row rather than a nicer-looking menu.
    ("U2 menu env", "grep -c 'libhsa.env' /usr/local/bin/1bit-console-menu; "
                     "1bit-console-menu --status | awk 'length($0) > 78 {print \"long-line:\" $0}'; "
                     # the c16 board's line was cut mid-word ("firmware prese"): the whole words must be there
                     "1bit-console-menu --status | grep -q 'firmware present' && echo lines-whole || echo truncated",
                     "lines-whole"),
    # Cycle 17 item 8: the key is not in the page or its URL, and the same-origin proxy still answers WITH it.
    # Cycle 20: the direct probe follows the MODE - blank (the shipped default) answers 200 without a header, keyed
    # answers 401 - so the row proves the mode is coherent rather than pinning one auth behaviour.
    # (the page's own text mentions "?key=" in a comment, so the count is of a KEY-SHAPED value, not of the word)
    ("U3 webapp key", "n=$(curl -s -m 5 http://127.0.0.1:8080/ | grep -Ec 'key=[0-9a-f]{16,}'); "
                     "a=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/api/v1/models); "
                     "b=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:13305/api/v1/models); "
                     "k=$(sed -n 's/^LEMONADE_API_KEY=//p' /etc/1bit/lemond.conf 2>/dev/null | head -1); "
                     "if [ -n \"$k\" ]; then mode=keyed want=401; else mode=blank want=200; fi; "
                     "echo \"key-in-page=$n proxy=$a direct-no-key=$b mode=$mode\"; "
                     "[ \"$n\" = 0 ] && [ \"$a\" = 200 ] && [ \"$b\" = \"$want\" ] && echo webapp-key-not-in-url",
                     "webapp-key-not-in-url"),
    # Cycle 18 items 1-2, from the c17 board demo: a thinking model (Qwen3) spent the whole token budget in
    # reasoning_content, so the page - which read only delta.content - showed a mid-sentence stop and then
    # "done: 0 chunks"; and the model could only be chosen with ?model= in the URL. The page the proxy actually
    # serves must ask for enable_thinking:false, render reasoning_content, give the answer 1024 tokens, and carry
    # the picker. It is read off the RUNNING server (8080), not off the file in the tree.
    ("U3 webapp page", "p=$(curl -s -m 5 http://127.0.0.1:8080/); "
                     "t=$(printf '%s' \"$p\" | grep -c enable_thinking); "
                     "r=$(printf '%s' \"$p\" | grep -c reasoning_content); "
                     "k=$(printf '%s' \"$p\" | grep -c 'select id=.model.'); "
                     "m=$(printf '%s' \"$p\" | grep -c 'MAXTOK = 1024'); "
                     # engine#924: Lemonade does not retry a 503 device_busy on the request path, so the page is
                     # the only layer that can - and the refusal reaches it as EITHER a 503 + Retry-After or, for a
                     # streaming request (what this page sends), one `data: {"error":...}` frame before [DONE].
                     # Both spellings and the retry text must be in the served page, not only in the source.
                     "b=$(printf '%s' \"$p\" | grep -c 'device_busy'); "
                     "w=$(printf '%s' \"$p\" | grep -c 'NPU busy, retrying'); "
                     "echo \"thinking=$t reasoning=$r picker=$k max_tokens=$m busy=$b retry-text=$w\"; "
                     "[ \"$t\" -ge 1 ] && [ \"$r\" -ge 1 ] && [ \"$k\" = 1 ] && [ \"$m\" = 1 ] && "
                     "[ \"$b\" -ge 1 ] && [ \"$w\" -ge 1 ] && "
                     "echo webapp-thinking-picker-busy",
                     "webapp-thinking-picker-busy"),
    # Cycle 18 item 4 (the owner: "when you first boot the headless there is no data to display on how to
    # connect, just the menu"): the screen a person sees must carry the CONNECT block - the address, the web UI,
    # the API base, the key's location, ssh and the mobile app - not just the menu. Read off tty1's own VGA
    # buffer, the same surface the U2 tty1 row uses, so this is the screen and not the script.
    # tr -s ' ': the screen is drawn by ONE OF TWO renderers now (the dialog menu, which collapses runs of spaces in
    # a --menu prompt, and the ratatui TUI, which does not), so the row must not depend on how many spaces sit
    # between "api" and its URL. Measured on both renders of the same facts.
    ("U2 menu connect", "s=$(1bit-tty1 1 | tr -s ' '); printf '%s\\n' \"$s\" | head -10; "
                     "for w in CONNECT 'web UI http://' 'api http://' 'ssh root@' 'Lemonade Mobile'; do "
                     "printf '%s' \"$s\" | grep -qF \"$w\" || echo missing-\"$w\"; done; "
                     "printf '%s' \"$s\" | grep -qE 'web UI http://[0-9]+\\.[0-9]+\\.[0-9]+\\.[0-9]+:13305' && "
                     "echo menu-connect-block",
                     "menu-connect-block"),
    # #1041 (engine 0c862e64): the console names the engine that is serving. It must not be asserted off LIVE facts:
    # measured on this box, `--status` with nothing loaded prints no engine line at all (the fact is `None` until a
    # model is loaded), so a row that ran `--status` and grepped `engine:` would be red on a healthy appliance and
    # nobody could act on it. The row renders the shipped binary's own frame with its own fixture instead: it proves
    # the IMAGE carries a console that can name the engine, and it goes red on any pre-#1041 TUI - measured against
    # the c24 image's own `/usr/local/bin/1bit-console-tui` (5261cf56...), whose frame carries no engine line, while
    # 4b369c10... prints `engine: llamacpp (gpu)` here. The second half of #1041 is visible next to it: no invented
    # `http://-:` on a box that has no address yet.
    ("U2 console engine", "1bit-console-tui --snapshot 80x25 --fixture 2>&1 | grep -o 'engine: [a-z]* ([a-z]*)' | head -1; "
                     "1bit-console-tui --status > /tmp/ct.txt 2>&1; echo status-rc=$?; "
                     "echo invented-urls=$(grep -c 'http://-:' /tmp/ct.txt)",
                     "engine: llamacpp (gpu)"),
    # Cycle 26 item 1, first half: NOTHING else may write to tty1 while the console owns it. The boot line carries no
    # `loglevel=`, so console_loglevel is 7 and every kernel message printed onto tty0 - which IS the screen. The c25
    # take proves the cost: 15 err + 5 warn lines (the 08:52:09Z NPU TDR and its ~18 `*ERROR* aie2_set_cmd_timeout:`
    # firmware-report lines) landed on top of the TUI. 1bit-console sets `dmesg -n 1` before the TUI starts; the ring
    # (32 MB) and /data/logs/dmesg.log are untouched, so the evidence is still there - only the screen is quiet.
    ("U2 console quiet", "awk '{print \"console-loglevel=\" $1; exit}' /proc/sys/kernel/printk; "
                     "pgrep -f '1bit-console-tui' > /dev/null && echo tui-running; "
                     "dmesg | wc -l | sed 's/^/kernel-lines=/'", "console-loglevel=1"),
    # Cycle 26 item 1, second half: the LOGS pane is the screen a person reads, so the 553 polling lines the pages
    # produce (measured on the c25 take) must not be what is on it. Seeded with the same shape the demo produces, so
    # the row measures the pane's rule rather than whether this boot happened to be polled.
    ("U2 log pane", "for i in 1 2 3 4 5; do echo \"2026-11-05 00:00:0$i.000 [Debug] (Server) GET /api/v1/models\" "
                     ">> /var/log/lemond-onebit.log; done; "
                     "echo '2026-11-05 00:00:09.000 [Debug] (Server) POST /api/v1/chat/completions' "
                     ">> /var/log/lemond-onebit.log; "
                     "1bit-console-tui --snapshot 100x37 > /tmp/pane.txt 2>&1; "
                     "echo hidden=$(grep -c 'debug lines hidden' /tmp/pane.txt) "
                     "raw=$(grep -c 'GET /api/v1/models' /tmp/pane.txt) "
                     "chat=$(grep -c 'POST /api/v1/chat' /tmp/pane.txt); "
                     "grep -q 'debug lines hidden' /tmp/pane.txt && "
                     "! grep -q 'GET /api/v1/models' /tmp/pane.txt && "
                     "grep -q 'POST /api/v1/chat' /tmp/pane.txt && echo pane-filtered",
                     "pane-filtered"),
    # Cycle 26 item 1's *board* row, in the form a machine can check: the brief asks for "a tty1 screenshot that shows the
    # TUI intact after 5 min of polling + 10 chats". /dev/vcs1 is that screenshot's text (the active VT is tty1), so the
    # same two assertions work here and on the board over ssh: the TUI is drawn on the screen, and no page poll has been
    # painted onto it. The static PANELS word is the layout; a poll line can only be there if something drew it.
    ("U2 console screen", "sleep 20; tr -d '\\000' < /dev/vcs1 > /tmp/scr.txt 2>/dev/null; "
                     "echo screen-chars=$(wc -c < /tmp/scr.txt) "
                     "panels=$(grep -c 'FANS / TEMPS' /tmp/scr.txt) "
                     "polls=$(grep -c 'GET /api/v1/models' /tmp/scr.txt) "
                     "hidden=$(grep -c 'debug lines hidden' /tmp/scr.txt); "
                     "grep -q 'FANS / TEMPS' /tmp/scr.txt && "
                     "! grep -q 'GET /api/v1/models' /tmp/scr.txt && echo screen-unpainted",
                     "screen-unpainted"),
    # The mechanism behind U3-lan and U7 (cycle 15's finding, and the row the c16 refactor folded away): inbound
    # connections from the LAN pass only if the appliance opened the ports AFTER Puppy's rc.firewall (which ends
    # in `-P INPUT DROP`) and let the RFC1918 ranges through tcpwrappers. Printing all three - the rules, the
    # listener, hosts.allow - is what tells "the image never opened them" apart from "something else answered".
    ("U3 inbound", "iptables -S INPUT 2> /dev/null | head -8; "
                     "r=$(iptables -S INPUT 2> /dev/null | grep -c dport); "
                     "l=$(netstat -lnt 2> /dev/null | grep -cE ':22 |:13305 '); "
                     "a=$(grep -c 1bit-lan /etc/hosts.allow 2> /dev/null); "
                     "echo \"dport-rules=$r listeners=$l hosts-allow-lan=${a:-0}\"; "
                     "[ \"$r\" -ge 2 ] && [ \"$l\" -ge 2 ] && [ \"${a:-0}\" -ge 1 ] && echo inbound-open",
                     "inbound-open"),
    # Cycle 17 item 3: the appliance's name is /etc/hostname, not the DHCP server's opinion - connman's
    # AllowHostnameUpdates defaults to true, which is the one path a name nobody typed can take.
    ("U1 hostname pin", "grep -n '^AllowHostnameUpdates' /etc/connman/main.conf; "
                     "grep -q '^AllowHostnameUpdates = false' /etc/connman/main.conf && echo hostname-dhcp-pinned",
                     "hostname-dhcp-pinned"),
    # Cycle 17 item 2: the boot's evidence is on the DATA partition, not in RAM.
    # Cycle 22 (TOS3-NOTE-c21-logs): the log has to be ON the partition AND the daemon has to be alive. The 4 Nov
    # failure was a boot whose /data mounted after 06onboard-logs' one-shot test: no log on the stick, no daemon, and
    # nothing failing. A 1bit-logs that only tested "can I mkdir" would have written the "persisted" log to RAM and
    # reported success, which is why the mount point is part of the marker.
    ("U3 boot logs", "grep -q ' /data ' /proc/mounts && echo data-is-mount; "
                     "pgrep -f '1bit-logs daemon' > /dev/null && echo logs-daemon-running; "
                     "ls -d /data/logs/*/ 2> /dev/null | tail -2; "
                     "grep -q cmdline /data/logs/*/BOOT 2> /dev/null && "
                     "grep -q ' /data ' /proc/mounts && pgrep -f '1bit-logs daemon' > /dev/null && "
                     "echo boot-logs-on-data", "boot-logs-on-data"),
    # The same mechanism, by hand, in the guest: the daemon is pointed at a directory that is NOT a mount point
    # (nothing may be written there - that is the RAM log), then a tmpfs is mounted over it late, which is /data
    # arriving after 06onboard-logs ran. The log must appear without anything restarting the daemon.
    ("U3 logs wait", "d=/tmp/logs-late; umount $d 2> /dev/null; rm -rf $d; mkdir -p $d; "
                     "ONEBIT_LOG_DATA=$d 1bit-logs daemon > /tmp/logs-late.out 2>&1 & "
                     "p=$!; sleep 4; pre=$(ls $d 2> /dev/null | wc -l); "
                     "mount -t tmpfs none $d; mrc=$?; sleep 6; "
                     "n=0; while [ $n -lt 6 ]; do [ -n \"$(find $d -name BOOT 2> /dev/null)\" ] && break; "
                     "sleep 3; n=$((n + 1)); done; "
                     "post=$(find $d -name BOOT 2> /dev/null | wc -l); "
                     "mnt=$(grep -c \" $(readlink -f $d) \" /proc/mounts); "
                     "alive=$(kill -0 $p 2> /dev/null && echo yes || echo no); "
                     "kill $p 2> /dev/null; umount $d 2> /dev/null; "
                     "echo \"logs-wait pre=$pre post=$post mount-rc=$mrc mount-lines=$mnt daemon-alive=$alive\"; "
                     "head -3 /tmp/logs-late.out; "
                     "[ \"$pre\" = 0 ] && [ \"$post\" -ge 1 ] && echo logs-wait-for-data", "logs-wait-for-data"),
    # Cycle 17 item 1: menu item 6 can never reset the machine - the guard is built and a reboot THROUGH it is
    # refused, which is the same call xwin's exit path makes (`exec reboot`) and the WM's shutdown menu makes.
    ("U2 desktop safe", "1bit-desktop --check | tail -3; 1bit-desktop --guard-test 2>&1 | tail -2",
                     "reboot-refused"),
    # Cycle 17 item 9: the desktop's first run is preset (zone, no Quick Setup, the browser's default-browser
    # prompt off) and the chat screen has a startup hook Puppy actually runs.
    ("U2 desktop preset", "cat /etc/timezone; readlink /etc/localtime; date; ls /etc/personal_settings_popup_disabled "
                     "/root/Startup/1bit-lemonade-webapp /etc/1bit/palemoon-prefs.js 2>&1; "
                     "grep -c checkDefaultBrowser /etc/1bit/palemoon-prefs.js; "
                     "grep -c 'defaults/pref/1bit-os.js' /usr/local/bin/1bit-lemonade-webapp; "
                     "[ \"$(readlink /etc/localtime)\" = /usr/share/zoneinfo/America/Moncton ] && "
                     "echo desktop-preset-ok", "desktop-preset-ok"),
    ("U1 sudo",      "id -un; sudo -n id -un 2>&1 | tail -2", "root"),
    # the wanted string must be evidence of an INSTALL, not the word appearing in an error: the previous
    # version matched "Unable to locate package neofetch" and reported a pass (measured 2026-11-02)
    # neofetch is not in the 26.04 archive at all (measured on this box: `apt-cache policy neofetch` and
    # `apt-cache search '^neofetch$'` are both empty), so the owner's exact command cannot pass on resolute.
    # The row stays, as a fact rather than a gate, and fastfetch is the packaged equivalent.
    ("U1 neofetch",  "apt install -y neofetch 2>&1 | tail -2; "
                     "command -v neofetch && echo neofetch-installed || echo neofetch-not-in-resolute", None),
    # Both apt rows wait for dpkg to be idle first: U1 fastfetch's install leaves a postinst running (Puppy's
    # menu/desktop hooks print `find: /usr/X11R7/bin`), and the row that follows was measured failing on the lock
    # rather than on the package - cowsay is in the 26.04 archive (`apt-cache policy cowsay`), so a red row here
    # would have been the harness, not the image. The tail is 3 lines so a real apt error is visible.
    ("U1 fastfetch", "for i in 1 2 3 4 5 6 7 8 9 10; do pgrep -x dpkg > /dev/null || break; sleep 3; done; "
                     "apt update 2>&1 | tail -2; apt install -y fastfetch 2>&1 | tail -3; "
                     "command -v fastfetch && echo fastfetch-installed", "fastfetch-installed", 600),
    ("U1 apt-any",   "for i in 1 2 3 4 5 6 7 8 9 10; do pgrep -x dpkg > /dev/null || break; sleep 3; done; "
                     "apt install -y --no-install-recommends cowsay 2>&1 | tail -3; "
                     "command -v cowsay && echo apt-install-works", "apt-install-works", 600),
    ("U3 service",   "n=$(ps | grep -c '[l]emond'); l=$(netstat -lntp 2>/dev/null | grep -c 13305); "
                     "echo \"lemond-procs=$n listening=$l\"; [ \"$n\" -ge 1 ] && [ \"$l\" -ge 1 ] && echo service-up",
                     "service-up"),
    ("U3 key",       "k=$(sed -n 's/^LEMONADE_API_KEY=//p' /etc/1bit/lemond.conf 2>/dev/null | head -1); "
                     "if [ -n \"$k\" ]; then echo \"auth-mode=keyed (${#k} hex chars)\"; "
                     "else echo 'auth-mode=blank (no LEMONADE_API_KEY line)'; fi",
                     "auth-mode=blank"),
    # Cycle 20, the owner's "blank key": blank is the SHIPPED state, so these rows assert the MODE and the mode's own
    # contract rather than a key nobody asked for. `U3 key` names what this image ships; `U3 auth` proves it (blank:
    # 200 with no header at all; keyed: 401 without the key, 200 with it) as one token, whichever mode is in force.
    ("U3 key file",  "readlink -f /etc/1bit/lemond.conf; "
                     "readlink -f /etc/1bit/lemond.conf | grep -q '/data/lemonade/lemond.conf' && echo key-file-on-data",
                     "key-file-on-data"),
    ("U3 auth",      "k=$(sed -n 's/^LEMONADE_API_KEY=//p' /etc/1bit/lemond.conf 2>/dev/null | head -1); "
                     "n=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:13305/api/v1/models); "
                     "if [ -n \"$k\" ]; then "
                     "y=$(curl -s -o /dev/null -w '%{http_code}' -H \"Authorization: Bearer $k\" http://127.0.0.1:13305/api/v1/models); "
                     "echo keyed no-key=$n with-key=$y; [ \"$n\" = 401 ] && [ \"$y\" = 200 ] && echo auth-mode-ok; "
                     "else echo blank keyless=$n; [ \"$n\" = 200 ] && echo auth-mode-ok; fi",
                     "auth-mode-ok"),

    ("U3 catalogue", "k=$(sed -n 's/^LEMONADE_API_KEY=//p' /etc/1bit/lemond.conf 2>/dev/null | head -1); "
                     "curl -s ${k:+-H \"Authorization: Bearer $k\"} http://127.0.0.1:13305/api/v1/models "
                     "| grep -o onebit | wc -l", None),
    # Cycle 26: the image shipped no models directory in lemond's config, so anything staged in /data/models was invisible
    # even though the files were on the medium (measured on the shipping payload: 213 catalogue rows without the key, 214
    # with it, the extra one `source: extra_models_dir`). This asks the booted appliance the two things that make that true.
    ("U3 models dir", "p=$(sed -n 's/.*\"extra_models_dir\": *\"\\([^\"]*\\)\".*/\\1/p' /data/lemonade/config/config.json 2>/dev/null | head -1); "
                     "echo \"path=${p:-<unset>}\"; "
                     "[ -n \"$p\" ] && [ -d \"$p\" ] && echo models-dir-seeded", "models-dir-seeded"),
    ("U3 api local", "k=$(sed -n 's/^LEMONADE_API_KEY=//p' /etc/1bit/lemond.conf 2>/dev/null | head -1); "
                     "curl -s -o /dev/null -w 'http=%{http_code}' ${k:+-H \"Authorization: Bearer $k\"} "
                     "http://127.0.0.1:13305/api/v1/models", "http=200"),
    ("U3 keyvalue",  'sed -n "s/^LEMONADE_API_KEY=//p" /etc/1bit/lemond.conf 2>/dev/null | head -1', None),
    # Cycle 20, pi-prs' note 2 on #934: item 1's mint is the ONE new write path in this image and it was reachable
    # only from a dialog. The menu carries its own selftest for it, driven on a throwaway conf with the restart
    # replaced by `true`, so this row proves the write (one 48-hex line, mode 600, the other lines kept) and the
    # removal (no line, no temp file) INSIDE the image without touching /etc/1bit or restarting Lemonade.
    ("U3 key toggle", "d=$(mktemp -d); 1bit-console-menu --mint-selftest \"$d\" | tail -2; rm -rf \"$d\"",
                     "mint-selftest-ok"),
    # Cycle 20 item 6 and item 5 in one row: the box's own Lemonade UI works THROUGH the key-injecting proxy (health
    # 200), a same-origin page is served, and a request that carries a foreign Origin is refused before the key is
    # attached - i.e. the proxy cannot be borrowed as a key-adding open relay by a page from anywhere else.
    ("U3 proxy",     "h=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/api/v1/health); "
                     "o=$(curl -s -o /dev/null -w '%{http_code}' -H 'Origin: http://localhost:8080' http://127.0.0.1:8080/api/v1/health); "
                     "x=$(curl -s -o /dev/null -w '%{http_code}' -H 'Origin: http://evil.example' http://127.0.0.1:8080/api/v1/health); "
                     "echo proxy-health=$h same-origin=$o cross-origin=$x; "
                     "[ \"$h\" = 200 ] && [ \"$o\" = 200 ] && [ \"$x\" = 403 ] && echo webapp-proxy-keyed-and-guarded",
                     "webapp-proxy-keyed-and-guarded"),
    ("U4 engine",    "command -v 1bit; 1bit --version 2>&1 | head -2", "1bit"),
    ("U4 addlist",   "grep -i '^ADDLIST' /etc/rc.d/MODULESCONFIG; lsmod | grep -c ec_su_axb35", "ec_su_axb35"),
    ("U4 package",   "ls /opt/1bit-package | tr '\\n' ' '; ls -l /usr/local/bin/1bit /usr/local/bin/lemond-onebit | tail -2",
                     "/opt/1bit-package"),
    # U3's CLI (cycle 12 item 2): the owner is told `lemonade` works from bash, so it has to be there and
    # it has to be the release package's binary, not something a package manager left behind.
    ("U3 cli",       "ls -l /usr/local/bin/lemonade; readlink /usr/local/bin/lemonade; "
                     "lemonade --version 2>&1 | head -2", "/opt/1bit-package/bin/lemonade"),
    # U4 (cycle 12 item 4): the release check ships in the appliance. Its GPU/NPU rows SKIP in the VM (no device), and
    # the board run is the one that has to be 0 FAIL. Cycle 21: this row no longer just RECORDS the result - the c20
    # image reached the owner with release-check saying `FAIL models` and every chat row SKIPped while this row printed
    # it as INFO. It now fails on the same line the board reads.
    ("U4 release-check", "/usr/local/bin/1bit-release-check --self-test 2>&1 | tail -1; "
                     "/usr/local/bin/1bit-release-check > /tmp/release-check.log 2>&1; "
                     "sed -n 's/^\\(FAIL\|SKIP\\)  *\\([a-z0-9-]*\\).*/\\1 \\2/p' /tmp/release-check.log "
                     "| tr '\\n' ' '; echo; "
                     "grep '^RESULT' /tmp/release-check.log; "
                     "grep -c '^PASS ' /tmp/release-check.log", "RESULT: PASS", 900),
    # Cycle 29 (#1166): the appliance now SHIPS `1bit-selftest`, the one-command proof the install sheet asks for - and
    # no row ran it, so a shipped-but-dead tool would have reached the board as a line in a document. This row does not
    # require PASS: the image boots with an EMPTY /data/models, so the tool's own documented answer here is
    # `RESULT: FAIL - no model to test`, and demanding PASS would red for correct behaviour. What it requires is that the
    # tool RUNS TO A VERDICT: PASS when a model is staged, SKIP naming the no-model reason when none is, and red when the
    # binary is absent or dies without a RESULT line - which is the failure this row exists for. Red/green proved on two
    # real artifacts, not on a fixture: c28's image (no such file) reds with `selftest-broken-missing`, c29's skips with
    # `selftest-skip-no-model` on its blank models dir.
    # The skip marker is assembled from two variables, never written whole, and that is not style: Puppy's shell echoes
    # the typed command into the row's own output, and `skipping()` matches a `*-skip-*` token ANYWHERE in the body - so a
    # literal marker in the command makes every run of the row a SKIP whatever it answered. Measured on this row's first
    # version, which printed `selftest-broken-missing` and still came back SKIP: the echo of its own command was the
    # marker. `$m-$sk-no-model` echoes without a contiguous `-skip-` and prints as `selftest-skip-no-model`.
    ("U4 selftest", "m=selftest; sk=skip; if [ ! -x /usr/local/bin/1bit-selftest ]; then echo $m-broken-missing; else "
                    "/usr/local/bin/1bit-selftest > /tmp/st.log 2>&1; grep -E '^RESULT' /tmp/st.log | tail -2; "
                    "v=$(sed -n 's/^RESULT: PASS.*/PASS/p;s/^RESULT: FAIL.*/FAIL/p' /tmp/st.log | head -1); "
                    "if [ \"$v\" = PASS ]; then echo $m-ok; "
                    "elif grep -q 'no model to test' /tmp/st.log; then echo $m-$sk-no-model; "
                    "else echo $m-broken-no-verdict; fi; fi", "selftest-ok", 300),
    # Item 10 (owner 2026-11-04): the appliance announces itself as 1bit-os.local, so http://1bit-os.local:13305 is a
    # link a phone can click. Two halves are asserted HERE: a responder is up, and the name resolves on the box.
    # Whether a PEER on the LAN sees it needs multicast from outside the guest, which a QEMU user-mode network does
    # not carry - that is the board's row, and the hand-off says so instead of implying this one covers it.
    ("U2 mdns", "tail -2 /var/log/mdns.log 2>/dev/null; pidof avahi-daemon >/dev/null 2>&1 && echo avahi-up; "
                "getent hosts 1bit-os.local", "1bit-os.local"),
    # U6 (cycle 12 item 5): the installer the release ships, and the tools it needs on this boot.
    ("U6 installer", "ls -l /usr/local/bin/1bit-install | tail -1; "
                     "ls /bin/1bit-install; sfdisk --version 2>&1 | head -1; "
                     "command -v efibootmgr mkfs.vfat mkfs.ext4; echo installer-present", "installer-present"),
    # Cycle 21 (owner: "the stick moves to Linux 7.4-rc1"). What this row can say is what the ARTIFACT carries: its
    # kernel release. BTF gets its OWN row below, because a row passes on ONE substring (`want in body`): with the BTF
    # probe folded in here, a board with no /sys/kernel/btf/vmlinux still printed PASS as long as uname matched - the
    # report-without-failing class this row exists to close (pi-prs' #989 verdict, 4 Nov).
    ("U4 kernel",   "uname -r", WANT_KREL),
    # BTF is a 7.4 fact worth a row because the 7.4 board boot showed it working (systemd attaches bpf-restrict-fs
    # instead of logging "Failed to load BPF object"). -s, not ls: an empty file is not a BTF blob.
    ("U4 btf",      "ls -l /sys/kernel/btf/vmlinux 2>&1 | awk '{print $5\" bytes\"}'; "
                    "[ -s /sys/kernel/btf/vmlinux ] && echo btf-vmlinux-present", "btf-vmlinux-present"),
    # OUR driver, never the in-tree one (owner word). The kernel ships an in-tree amdxdna as well, so presence proves
    # nothing: the assertion is the RESOLVED PATH - depmod gives updates/ priority, and a renamed or dropped module
    # would silently load the in-tree driver.
    ("U4 our driver", "modinfo -n amdxdna; modinfo -F srcversion amdxdna; modinfo -n ec_su_axb35",
                      "/updates/amdxdna.ko"),
    # Cycle 26: `path` and `signed` cannot tell our two builds apart - the shipping 0011v2 and the 0010 debugfs-hook build
    # share vermagic, signer and filename, and only srcversion differs (measured: EE1F36A2... vs 349FDC99... on the test
    # box). So the medium has to answer for the build it is supposed to carry, the way pi-release's `u5-amdxdna-oot` row
    # does; a hook build passing this gate is exactly the defect this row exists for. Any other cycle's medium passes its
    # own value in: AMDXDNA_SRCVERSION=<sv> vm-check.sh ...
    ("U4 driver build", f"sv=$(modinfo -F srcversion amdxdna 2> /dev/null); echo srcversion=$sv want={WANT_SV}; "
                      f"[ \"$sv\" = \"{WANT_SV}\" ] && echo driver-is-the-cycle-build", "driver-is-the-cycle-build"),
    # And the module has to be the one THIS kernel can load and this appliance trusts: vermagic must name the image's
    # release and the signer must be our MOK. Both are asserted in one token, because one substring per row is all the
    # harness compares - printing them and matching the path, as this row did before pi-prs' verdict, passed a module
    # built for another kernel or signed by someone else.
    ("U4 driver sig", "s=$(modinfo -F signer amdxdna); v=$(modinfo -F vermagic amdxdna | cut -d' ' -f1); "
                      "echo signer=$s; echo vermagic=$v; "
                      f"[ \"$s\" = 'strixhalo Secure Boot Kernel' ] && [ \"$v\" = '{WANT_KREL}' ] && "
                      "echo driver-signed-and-vermagic-ok", "driver-signed-and-vermagic-ok"),
    ("U3 log",       "tail -3 /var/log/lemond-onebit.log 2>&1", None),
    # BEFORE any in-VM fix runs: on an image that carries the fixes these two say so (root, and 1), on an
    # older image they say what is missing. The fix rows below then repair it so the login can still be
    # measured on that image - which is the difference between "the fix works" and "this artifact has it".
    ("image pre",    "ls -l /root/.ssh/authorized_keys | awk '{print \"key-owner=\"$3\"/\"$4}'; "
                     "echo hosts-lan=$(grep -c 1bit-lan /etc/hosts.allow); "
                     "ls /lib/modules/$(uname -r)/modules.dep >/dev/null 2>&1 && echo modules-tree=visible "
                     "|| echo modules-tree=MISSING", None),
    # the fix, measured before it ships: StrictModes wants root-owned keys, and the image's file was not
    ("U7 key-owner", "chown 0:0 /root/.ssh /root/.ssh/authorized_keys 2>&1; "
                     "ls -l /root/.ssh/authorized_keys | awk '{print $3\"/\"$4\"/\"$1}'; "
                     "/usr/sbin/sshd -t 2>&1 | head -2; echo key-owner-done", None),
    # the in-VM half of the fix, so it is measured before a rebuild: tcpwrappers is what closes the kex
    # Cycle 30: the repair writes the SHIPPED rule (addresses only) rather than appending a second allow line
    # behind Puppy's `ALL: LOCAL` - and it prints how many lines still carry a name test, which is **0** on a fixed
    # image and **2** on c29's (the stock `ALL: LOCAL` rule and the LAN rule that repeats `LOCAL`; each one costs a
    # reverse+forward lookup per connection, which is where the take's 780 auth.err lines came from).
    ("U7 hosts",     "grep -v '^#' /etc/hosts.deny | grep . ; grep -v '^#' /etc/hosts.allow | grep . ; "
                     "grep -q '1bit-lan' /etc/hosts.allow || "
                     "printf 'ALL: 127.0.0.1, 10.0.0.0/255.0.0.0, 172.16.0.0/255.240.0.0, "
                     "192.168.0.0/255.255.0.0  # 1bit-lan\\n' > /etc/hosts.allow; "
                     "echo name-rules=$(grep -c LOCAL /etc/hosts.allow); "
                     "grep -c '1bit-lan' /etc/hosts.allow", None),
    ("U7 listen",    "netstat -lntp 2>/dev/null | grep ':22 ' | head -2; "
                     "grep -iE '^(PermitRootLogin|DenyUsers|AllowUsers|Port|PasswordAuthentication)' "
                     "/etc/ssh/sshd_config /etc/ssh/sshd_config.d/*.conf 2>/dev/null | head -6", None),
    ("U7 sshd",      "ps | grep -c '[s]shd'; ls -l /root/.ssh/authorized_keys 2>&1 | tail -1; "
                     "ls /etc/ssh/ssh_host_* 2>&1 | head -3; /usr/sbin/sshd -t 2>&1 | head -3; echo sshd-checked", None),
    ("data mount",   "grep -c ' /data ' /proc/mounts; df -h /data 2>/dev/null | tail -1", "/data"),
    # Cycle 20: blank is the shipped mode, so there may be NO key file yet - what this row owes is that when one is
    # turned on it lands on /data (the symlink 05onboard-data makes), not that a key exists.
    ("data key",     "ls -l /etc/1bit/lemond.conf; readlink -f /etc/1bit/lemond.conf; "
                     "readlink -f /etc/1bit/lemond.conf | grep -q '/data/lemonade/lemond.conf' && echo key-path-on-data",
                     "key-path-on-data"),
    ("data ssh",     "ls -l /etc/ssh/ssh_host_ed25519_key; readlink -f /etc/ssh/ssh_host_ed25519_key", "/data/ssh/"),
    ("data state",   "ls /data; grep -c . /data/lemonade/config/user_models.json 2>/dev/null || echo no-registry", None),
    # release identity: the package reports "1bit 0.0.1" whatever was built, so the binary hash is what ties
    # the image to a payload. Compare it with `sha256sum <payload>/1bit/1bit` on the build machine.
    ("U4 engine sha", "sha256sum /opt/1bit-package/1bit/1bit | cut -c1-32", None),
    # the two paths pi-release asked for, asserted on a booted image rather than in a listing
    ("U4 hrx path",   "ls -l /opt/1bit-llama/llama-server 2>&1 | tail -1; "
                     "t=$(readlink -f /opt/1bit-llama/llama-server 2>/dev/null); echo \"resolves-to=${t:-nothing}\"; "
                     "/opt/1bit-llama/llama-server --version 2>&1 | head -2; "
                     "[ -x /opt/1bit-llama/llama-server ] "
                     "&& printf '%s' \"$t\" | grep -q '^/opt/1bit-package/1bit/hrx/llama/bin/llama-server$' "
                     "&& echo hrx-server-linked",
                     "hrx-server-linked"),
    # Cycle 26, item 5: the path row above passes for a payload whose HRX backend cannot load, because the binary and its
    # siblings live in one directory (`bin/` is BOTH the executable dir and the library dir, RUNPATH=$ORIGIN) and only the
    # loader knows whether they are all there. Measured on the payload as a bug of the opposite kind - every NEEDED library
    # resolves beside the binary (ldd: 0 `not found`, libggml-hrx.so.0 among them). A payload that loses one of them, or
    # ships a binary whose RUNPATH points at a build machine (this one carries /work-c22/hrx-toolchain paths too), fails at
    # the first HRX request with `invalid device: HRX0` - which is how the c25 take's downloaded backend failed, and the
    # reason the recipe must use this binary rather than one it downloads.
    ("U4 hrx libs",   "b=/opt/1bit-package/1bit/hrx/llama/bin/llama-server; "
                     "n=$(ldd \"$b\" 2>/dev/null | grep -c 'not found'); echo not-found=$n; "
                     "ldd \"$b\" 2>/dev/null | grep -c 'libggml-hrx' | sed 's/^/ggml-hrx-lines=/'; "
                     "[ -x \"$b\" ] && [ \"$n\" = 0 ] && echo hrx-backend-loadable",
                     "hrx-backend-loadable"),
    ("U4 npu sets",   "ls /opt/1bit-package/1bit/npu/kernels 2>/dev/null; "
                     "n=$(ls -1d /opt/1bit-package/1bit/npu/kernels/*/ 2>/dev/null | wc -l); "
                     "s=$(ls -1 /opt/1bit-package/1bit/npu/kernels/*/manifest.sig 2>/dev/null | wc -l); "
                     "echo \"sets=$n signed-manifests=$s\"; "
                     "[ \"$n\" -ge 1 ] && [ \"$s\" -eq \"$n\" ] && echo npu-sets-sealed",
                     "npu-sets-sealed"),
    # Cycle 23 (c22 board, 4 Nov): a chat that crosses ~512 positions wedged the NPU, and the fix is the hang
    # detector's timeout in /etc/modprobe.d/amdxdna.conf. The build asserts the FILE; this row asserts kmod's own
    # resolved view of it (`modprobe -c`), which is what the kernel will apply.
    # It does NOT assert the loaded value, and that is measured, not convenience: in this harness `modprobe amdxdna`
    # is refused `Key was rejected by service`, because sb-vars.sh enrolls ONE certificate in db (the one that signs
    # the kernel, /var/lib/shim-signed/mok/MOK-Kernel.pem, SKI 27:68:3E:38:…) while the modules are signed by a
    # DIFFERENT certificate with the same CN (sig_key 35:5C:A4:8A:…). The board trusts it - it loads this module - so
    # the runtime reading belongs there: /sys/module/amdxdna/parameters/tdr_timeout_ms must be 15000 on the board.
    # Measured and worth not misreading: in this VM `modprobe amdxdna` answers "Key was rejected by service", because
    # sb-vars.sh enrols our certificate in the firmware's **db**, and it is a CA:FALSE code-signing leaf (Key Usage:
    # Digital Signature, EKU: Code Signing). On the board the same certificate is in **MokList** (shim's import path) and the
    # module loads - this box runs Secure Boot with amdxdna loaded. So the rejection is a property of how this harness
    # enrols the key, not of the shipped driver, and the row asserts the watchdog CONFIG for that reason rather than a load.
("U5 npu tdr",    "o=$(modprobe -c 2>/dev/null | grep -c 'amdxdna.*tdr_timeout_ms=15000'); "
                      "c=$(grep -h 'tdr_timeout_ms=15000' /etc/modprobe.d/*.conf 2>/dev/null | grep -c amdxdna); "
                      "echo kmod-view=$o conf-file=$c; modprobe amdxdna 2>&1 | head -1; "
                      "echo runtime=$(cat /sys/module/amdxdna/parameters/tdr_timeout_ms 2>/dev/null || echo not-loaded); "
                      "[ \"$o\" -ge 1 ] && echo tdr-config-15000", "tdr-config-15000"),
    # U3 says "reachable on the LAN", so whether the appliance has an address at all is a row, not a
    # footnote: the cycle-2 image booted with no /data and answered nothing on the forwarded port, and
    # these two lines say whether that was the listener or the interface.
    # the durable assertion is the RULE, not the policy: whether rc.firewall has finished at the moment a
    # row runs is a race, but an ACCEPT for tcp/13305 is what makes U3 reachable either way.
    ("U3 port rule", "iptables -C INPUT -p tcp --dport 13305 -j ACCEPT && echo port-13305-open; "
                     "iptables -C INPUT -p tcp --dport 22 -j ACCEPT && echo port-22-open; "
                     "iptables -C INPUT -p tcp --dport 13305 -j ACCEPT && echo port-rule-present",
                     "port-rule-present"),
    # Cycle 23 (c22 board, 4 Nov): avahi logged "1bit-os.local is announced" and a raw mDNS query from ryzen got no
    # answer at all. The cause is in the same rc.firewall the two rows above work around: every NEW inbound UDP
    # packet goes to `udp_inbound`, which accepts only DHCP and RETURNs to the DROP policy, and a query on 5353 is
    # UDP - while the announcements themselves left fine (`-A OUTPUT -p ALL -j ACCEPT`). The durable assertion is
    # the rule, for the same reason as the ports above; whether the responder is up is read in the same row.
    ("U3 mdns rule", "iptables -S INPUT | grep -E -- '-p udp.*--dport 5353.*-j ACCEPT' | head -2; "
                     "iptables -C INPUT -p udp --dport 5353 -s 10.0.0.0/8 -j ACCEPT 2>/dev/null && echo udp-5353-open; "
                     "pidof avahi-daemon > /dev/null && echo avahi-up; tail -1 /var/log/mdns.log 2>&1",
                     "udp-5353-open"),
    # cycle 24: the outbound half, a row of its own rather than a second substring in the row above (one row matches
    # ONE substring, so a second token there would print and never be compared - the #989 lesson).
    # Cycle 25 (owner: "log verbose it all for proof"): four rows, one per claim that could otherwise be a sentence.
    # (1) the kernel ring cannot wrap: c23's did, and 1bit-logs could only mark the loss.
    ("boot ring",    "tr ' ' '\\n' < /proc/cmdline | grep '^log_buf_len='; "
                     "grep -q 'log_buf_len=32M' /proc/cmdline && echo ring-sized",
                     "ring-sized"),
    # (2) the boot's identity is one file, written once, and it carries every label a reviewer needs. Reading the
    # labels IS the check: a file that exists but says nothing is what a stub would produce.
    ("U5 boot proof", "p=$(1bit-proof path 2>/dev/null)/boot-proof.txt; ls -l \"$p\" 2>&1 | tail -1; "
                     "miss=\"\"; for k in cmdline uname secureboot.efivar module.amdxdna amdxdna.tdr_timeout_ms firmware pci.devices memtotal_kb timeline.dmesg sha256sums; do "
                     "grep -q \"^$k  \" \"$p\" 2>/dev/null || miss=\"$miss $k\"; done; "
                     "n=$(wc -l < \"$p\" 2>/dev/null); echo \"proof-lines=${n:-0} missing=${miss:-none}\"; "
                     "[ -z \"$miss\" ] && [ \"${n:-0}\" -ge 20 ] && echo boot-proof-complete",
                     "boot-proof-complete"),
    # (3) engine#3421: the thermal log never goes dark - every 10 s while any process holds the GPU or NPU open
    # (busy=<comm,...>), every 60 s when none does (busy=-). So a booted image has at least one line, and every line
    # names its busy state; an empty log, or lines without busy=, is the old engine-only gate (blind to loom-serve,
    # llama-server and /data/dev builds).
    ("U5 thermal log", "d=$(1bit-logs dir 2>/dev/null); n=$(wc -l < \"$d/thermal.log\" 2>/dev/null || echo 0); "
                     "nb=$(grep -vc ' busy=' \"$d/thermal.log\" 2>/dev/null); "
                     "echo \"thermal-lines=$n without-busy=${nb:-0} last=$(tail -1 \"$d/thermal.log\" 2>/dev/null)\"; "
                     "[ \"$n\" -gt 0 ] && [ \"${nb:-0}\" = 0 ] && echo thermal-log-alive",
                     "thermal-log-alive"),
    # (4) the artifact a release is attached to: the bundle exists, names this boot, and lists the boot proof inside
    # it. tar -tf through zstd is the only proof that the archive is readable rather than merely present.
    ("U5 proof bundle", "o=$(1bit-proof 2>&1); printf '%s\\n' \"$o\" | tail -3; "
                     "f=$(printf '%s\\n' \"$o\" | head -1); ls -l \"$f\" 2>/dev/null | awk '{print \"bytes=\" $5}'; "
                     "zstd -dc \"$f\" 2>/dev/null | tar -tf - 2>/dev/null | grep -c 'boot-proof.txt' | "
                     "sed 's/^/boot-proof-in-bundle=/'; "
                     "zstd -dc \"$f\" 2>/dev/null | tar -tf - 2>/dev/null | grep -q 'boot-proof.txt' && echo proof-bundle-ok",
                     "proof-bundle-ok"),
    ("U3 mdns out",  "iptables -S OUTPUT | grep -E -- '-p udp.*--dport 5353.*-j ACCEPT' | head -2; "
                     "iptables -C OUTPUT -p udp --dport 5353 -d 224.0.0.251 -j ACCEPT 2>/dev/null && echo udp-5353-out",
                     "udp-5353-out"),
    ("net addr",     "ip -4 -o addr show 2>/dev/null | tr -s ' '", None),
    ("net route",    "ip -4 route 2>/dev/null | head -3", None),
]
for idx, row in enumerate(rows):
    name, cmd, want = row[0], row[1], row[2]
    limit = row[3] if len(row) > 3 else 180
    # The sentinel is expanded by the shell, so the terminal's echo of the command line shows
    # "__DONE_$(date +%s%N)__" and only the real answer carries digits. A literal sentinel matched its own
    # echo: every row after the first came back with an empty body and was reported as a failure.
    # A row is sent once, and once again if it got no answer: a LINE THAT NEVER RAN must not move every row after
    # it one exchange out of step, which is what a silently discarded line looks like in a row table (measured on
    # the cycle-15 image before 21serial-console stopped using readline: row 1 waited its whole 180 s, and rows 2..n
    # each reported the PREVIOUS row's output). The resend is the harness being suspicious of its own transport.
    # The retry needs a sentinel that identifies THIS attempt, and the reason is a bug this retry caused on the
    # cycle-16 prepared copy (19 PASS / 19 FAIL, every row holding the previous row's answer): when the first line
    # HAD run but its answer was slow, the resend queued a second identical command, the row matched the first
    # answer, and the second answer became the next row's body. With a per-attempt token a stale answer can never
    # match, and whatever a duplicate leaves behind is dropped instead of being fed to the next row.
    out = None
    for attempt in (1, 2):
        # the token must NOT be a literal in the command line: the terminal echoes the line, so a fixed token
        # matched its own echo and every row came back empty (measured). `$(date +%s%N)` is expanded only when the
        # command RUNS, and the per-attempt number in front keeps a stale attempt from matching this one.
        s.sendall((cmd + "; echo __DONE_" + str(attempt) + "_$(date +%s%N)__\n").encode())
        out = read_until_re(("__DONE_" + str(attempt) + r"_[0-9]{10,}__").encode(), limit)
        if out is not None:
            if attempt == 2:
                time.sleep(0.3)
                buf = b""      # a duplicate's tail must not become the next row's body
            break
        if attempt == 1:
            print("INFO %-13s no answer in %ss, sending it again" % (name, limit), flush=True)
    if out is None:
        print("FAIL %-13s no answer" % name, flush=True)
        continue
    body = re.sub(r"__DONE_[0-9]{10,}__", "", out)
    body = re.sub(r"\x1b\][^\x07\x1b]*(\x07|\x1b\\)", "", body)   # OSC: bash 5.3 emits ]3008;…
    body = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", body)
    # ANY sentinel text that survived into the body is noise from a resend or a late duplicate: it made
    # `awk '{print $NF}'` pick a sentinel instead of the API key and turned U3 lan into a 401 (measured). Strip every
    # one of them before anything reads the body.
    body = re.sub(r"__DONE_[0-9]+_[0-9]{10,}__", "", body)
    # and keep only what came after the LAST echo of this command: on a resend the earlier attempt's output is
    # still in the stream, and reporting it as this row's answer is how a table starts lying.
    if cmd[:24] in body:
        body = body[body.rindex(cmd[:24]):]
    body = "\n".join(l.strip() for l in body.splitlines() if l.strip() and cmd[:24] not in l)
    level, flat = V.verdict(name, want, body)
    print("%-4s %-13s %s" % (level, name, flat), flush=True)
PY
driver_rc=$?
cat "$work/rows.txt"

# Cycle 14, item 6: the console says what it is waiting for. The two lines patch-init.sh puts in the initrd
# print the guest's own /proc/uptime, so the transcript answers "how long is the copy to RAM" without a
# stopwatch - and on the board, at USB speed, it is the number the owner was staring at.
prog1=$(grep -ao '1bit: loading the system at [0-9.]*s' "$work/serial.log" 2>/dev/null | tail -1)
prog2=$(grep -ao '1bit: system in RAM after [0-9.]*s' "$work/serial.log" 2>/dev/null | tail -1)
if [ -n "$prog1" ]; then
    echo "PASS U8 boot progress $prog1 | ${prog2:-no second line}"
else
    echo "FAIL U8 boot progress the console never said what it was doing (no progress line in the transcript)"
fi

# U3 over the network, from outside the guest. Cycle 20: blank mode is the shipped default, so an empty key is not a
# reason to SKIP - the probe then carries no Authorization header, which is what a stock-Lemonade client does.
key=$(awk '/^INFO U3 keyvalue/ {print $NF}' "$work/rows.txt" 2>/dev/null | tail -1)
if [ -n "${key:-}" ]; then
    code=$(curl -s -o /dev/null -m 10 -w '%{http_code}' -H "Authorization: Bearer $key" \
        "http://127.0.0.1:$hostport/api/v1/models" 2>/dev/null)
    mode=" with the image's key"
else
    code=$(curl -s -o /dev/null -m 10 -w '%{http_code}' \
        "http://127.0.0.1:$hostport/api/v1/models" 2>/dev/null)
    mode=" with no key (blank mode)"
fi
if [ "$code" = "200" ]; then
    echo "PASS U3 lan        http=200 on the forwarded :13305 (host :$hostport)$mode"
elif ! vm_alive; then
    echo "FAIL U3 lan        http=${code:-none} - $(vm_gone)"
else
    echo "FAIL U3 lan        http=${code:-none} on the forwarded :13305 (host :$hostport)$mode"
fi
# U7, over the wire: SSHKEY=<private key> and the key half of which must be in the image's keys.
if [ -n "${SSHKEY:-}" ] && [ -f "$SSHKEY" ]; then
    # the remote command prints a marker, and THAT is what the row matches: filtering the verbose stream for
    # debug lines once threw the command's own output away and the row failed while the login had worked.
    # Cycle 15: the same login also has to land in BASH, not in the console menu. The menu is inittab's tty1
    # surface and nothing else runs it, so this is the row that says so - a menu that also caught ssh would
    # make every remote administrator open a console UI first (measured: `$0` is /bin/bash and BASH_VERSION set).
    said=$(timeout 40 ssh -v -p "$sshport" -i "$SSHKEY" -o BatchMode=yes -o StrictHostKeyChecking=no \
        -o UserKnownHostsFile=/dev/null root@127.0.0.1 \
        'echo ONBOARD-SSH-OK; uname -r; command -v 1bit; echo ssh-shell=$0; \
         [ -n "$BASH_VERSION" ] && echo ssh-bash; 1bit-console-menu --status | head -1' 2>&1 | tr '\n' ' ')
    case $said in
    *ONBOARD-SSH-OK*ssh-bash*) echo "PASS U7 ssh        $(printf '%s' "$said" | tail -c 200)" ;;
    *ONBOARD-SSH-OK*) echo "FAIL U7 ssh        the login works but the shell is not bash: $(printf '%s' "$said" | tail -c 200)" ;;
    *) if vm_alive; then echo "FAIL U7 ssh        $(printf '%s' "$said" | tail -c 240)"
       else echo "FAIL U7 ssh        $(printf '%s' "$said" | tail -c 160) - $(vm_gone)"; fi ;;
    esac
else
    echo "SKIP U7 ssh        set SSHKEY=<private key> whose public half is in the image"
fi
vmqemu
vmserve_stop
echo "SKIP U4 board      HRX chat on the 8060S, the NPU through Lemonade, amdgpu/amdxdna binding: board rows"
echo "SKIP U6 board      an installer writing a firmware entry for a SECOND disk, and booting from it: needs the disk"
# OS updater U7 part 2: the signed in-system update end to end (install -> refusals -> --latest -> reboot -> rollback ->
# reboot) in its own VMs, with a THROWAWAY key, CA and release list (tools/update_vm_test.sh). Opt-in: three more VM
# boots and ~30 GB of scratch; it applies ryzen's memory rule itself (>= 16 GB free, MemoryMax=12G, the heavy lock).
case $iso in
*.img)
    if [ "${UPDATE_VM_TEST:-}" = 1 ]; then
        "$dir/../../../tools/update_vm_test.sh" "$iso" "$work/update-vm" > "$work/update-vm.log" 2>&1; urc=$?
        case $urc in
            0) echo "PASS UPD in-system  $(grep -c '^PASS' "$work/update-vm/rows.txt" 2> /dev/null) rows: install, refusals, --latest, reboot, rollback ($work/update-vm/rows.txt)" ;;
            3) echo "SKIP UPD in-system  refused to start: $(tail -1 "$work/update-vm.log" | cut -c1-120)" ;;
            *) echo "FAIL UPD in-system  rc=$urc: $(grep -m1 '^FAIL' "$work/update-vm/rows.txt" 2> /dev/null | cut -c1-140)" ;;
        esac
    else
        echo "SKIP UPD in-system  UPDATE_VM_TEST=1 runs tools/update_vm_test.sh on this image (three more VMs, ~30 GB scratch)"
    fi ;;
esac
echo "== $iso, transcript $work/serial.log"
[ "$driver_rc" = "0" ] || exit 2
grep -q '^FAIL' "$work/rows.txt" && exit 1
exit 0
