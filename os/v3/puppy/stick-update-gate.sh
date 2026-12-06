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
# stick-update-gate.sh <installed-disk.img> <installed-VARS.fd> <stick.img> <work-dir>
#
# engine#3909: the release stick updates an install on another disk in place. <installed-disk.img> is the target.img an
# install-probe.sh run leaves (an OLDER release installed: v2026.49 for v2026.50), <installed-VARS.fd> that run's
# firmware variables (its "1bit OS" entry for the disk), <stick.img> the new release's stick. Neither input is changed:
# the gate works on copies in <work-dir>. The VM is install-probe's (q35, Secure Boot on); the stick is a USB disk at
# bootindex 0 (so the firmware boots it while it is plugged in), the install a virtio disk at bootindex 1.
#
#   R0  stick alone: 1bit-stick-update finds no install and refuses; nothing to write
#   R1  stick + two copies of the install: refused, it does not pick one
#   B1  stick + install: the console installer offers the update; a target slot with its own save layer is refused;
#       the stick's own data partition is refused; a non-"update" answer writes nothing; then the update itself
#       (typed "update"): v2026.49 /1bit -> new release in /1bit-alt, BootNext at the install's firmware entry
#   B2  reboot with the stick STILL IN: BootNext brings up the INSTALL (its menu, not the stick's); /1bit-alt runs the new
#       release on the SAME save layer (the marker written before the update is there), PUPMODE=12. --rollback
#   B3  install alone: /1bit, the OLD release, same marker. --rollback again (default back on the alt index), and a
#       custom chainloader entry appended - strixhalo's shape: extra entries, default on /1bit-alt
#   B4  stick + install: a default on the custom entry is refused (not guessed); default restored; the update writes
#       /1bit (the slot that holds the save layer: left in place) and switches the default to /1bit's entry, custom entry kept
#   B5  install alone: /1bit runs the new release, same marker; --rollback puts the default back on the alt index EXACTLY
#   B6  install alone: /1bit-alt, same marker
#
# Exit: 0 every row passed, 1 a row failed, 2 the harness could not run.
set -uo pipefail
prog=$(basename "$0")
[ $# -ge 4 ] || { sed -n "/^# $prog /,/^# Exit:/p" "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
for f in "$1" "$2" "$3"; do [ -f "$f" ] || { echo "$prog: no such file: $f" >&2; exit 2; }; done
for t in qemu-system-x86_64 python3; do command -v "$t" > /dev/null || { echo "$prog: $t is missing" >&2; exit 2; }; done
mkdir -p "$4" || exit 2
work=$(cd "$4" && pwd)
cp --reflink=auto "$1" "$work/inst.img" && cp "$2" "$work/VARS.fd" && cp --reflink=auto "$3" "$work/stick.img" || exit 2
chmod u+w "$work/inst.img" "$work/VARS.fd" "$work/stick.img"

python3 - "$work" <<'PY'
import os, re, socket, subprocess, sys, time
work = sys.argv[1]
inst, stick, varsf = (os.path.join(work, n) for n in ("inst.img", "stick.img", "VARS.fd"))
ok = True

def say(kind, name, text):
    global ok
    if kind == "FAIL":
        ok = False
    print("%-4s %-10s %s" % (kind, name, text[:700]), flush=True)

class Vm:
    """one boot; drives = list of (file, kind, extra) with kind usb|virtio; downs = the GRUB entry to pick"""
    def __init__(self, tag, drives, downs):
        self.tag, self.s, self.buf, self.menu = tag, None, b"", b""
        self.path = os.path.join(work, "ser-" + tag)
        for f in (self.path, self.path + ".log"):
            if os.path.exists(f): os.unlink(f)
        q = ["qemu-system-x86_64", "-m", "4096", "-smp", "4", "-machine", "q35,smm=on",
             "-global", "driver=cfi.pflash01,property=secure,value=on",
             "-drive", "if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.secboot.fd",
             "-drive", "if=pflash,format=raw,file=" + varsf, "-device", "qemu-xhci",
             "-display", "none", "-vga", "std", "-serial", "unix:" + self.path + ",server,nowait"]
        for i, (f, kind, extra) in enumerate(drives):
            q += ["-drive", "file=%s,format=raw,if=none,id=d%d%s" % (f, i, extra)]
            q += ["-device", ("usb-storage,drive=d%d,bootindex=%d" if kind == "usb" else "virtio-blk-pci,drive=d%d,bootindex=%d") % (i, i)]
        self.proc = subprocess.Popen(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G", "--"] + q,
                                     stdout=open(os.path.join(work, "qemu-%s.out" % tag), "wb"), stderr=subprocess.STDOUT)
        t = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        end = time.time() + 120
        while True:
            try:
                t.connect(self.path); break
            except OSError:
                if time.time() > end:
                    say("FAIL", tag, "the VM never opened its serial socket"); return
                time.sleep(0.2)
        self.s = t
        self.log = open(self.path + ".log", "ab", buffering=0)
        if not self.boot(downs):
            self.s = None

    def boot(self, downs):
        m = self.until(b"Press enter to boot the selected OS", 300)
        if m is None:
            say("FAIL", self.tag, "no GRUB menu"); return False
        self.menu = m
        time.sleep(1.0)
        for attempt in (1, 2):
            self.s.sendall(b"\x1b[B" * downs); time.sleep(0.5)
            self.s.sendall(b"\r"); time.sleep(0.5); self.s.sendall(b"\r")
            for token in (b"21serial-console: root shell", b"root@1bit-os", b"bash-5.3#"):
                if self.until(token, 90 if attempt == 1 else 300) is not None:
                    self.buf = b""; self.s.sendall(b"\n"); time.sleep(1); return True
        say("FAIL", self.tag, "no root shell on entry %d" % downs); return False

    def until(self, token, timeout):
        end = time.time() + timeout
        while time.time() < end:
            i = self.buf.find(token)
            if i >= 0:
                out, self.buf = self.buf[:i + len(token)], self.buf[i + len(token):]
                return out
            self.s.settimeout(0.5)
            try:
                d = self.s.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                return None
            if not d:
                return None
            self.log.write(d); self.buf += d
        return None

    def val(self, token, cmdline, timeout=900):
        self.s.sendall(("echo __S__; echo " + token + "=$(" + cmdline + "); echo __E$?__$(date +%s%N)\n").encode())
        end = time.time() + timeout
        while time.time() < end:
            m = re.search(rb"__E[0-9]+__[0-9]{10,}", self.buf)
            if m:
                raw, self.buf = self.buf[:m.start()], self.buf[m.end():]
                text = re.sub(r"\x1b\[[0-9;=?]*[A-Za-z]|\x1b\][^\x07]*\x07", "", raw.decode("utf-8", "replace"))
                i = text.rfind("__S__")
                if i >= 0: text = text[i + 5:]
                f = re.findall(r"\b%s=(.*)" % token, text)
                return f[-1].strip() if f else ""
            self.s.settimeout(0.5)
            try:
                d = self.s.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                return ""
            if not d:
                return ""
            self.log.write(d); self.buf += d
        return ""

    def reboot_into(self, downs, cmd=b"sync; reboot\n"):
        """reboot (the same qemu, so BootNext and the plugged-in stick both count) and pick entry `downs`"""
        self.s.sendall(cmd)
        return self.boot(downs)

    def close(self):
        try: self.s.sendall(b"sync; poweroff -f\n"); time.sleep(3)
        except Exception: pass
        try: self.log.close()
        except Exception: pass
        try: self.s.close()
        except Exception: pass
        try: self.proc.wait(timeout=20)
        except Exception:
            subprocess.run(["pkill", "-f", "qemu-system-x86_64.*" + work], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def lines(s):
    return s.replace("; ", "\n")

STICK, INST = (stick, "usb", ""), (inst, "virtio", "")
# entries: stick 0 headless 1 desktop 2 install 3 update 4 serial; the installed v2026.49 disk 0 headless 1 desktop
# 2 install 3 serial, then the update's /1bit-alt 4 headless 5 serial, then the custom entry 6
ST_SERIAL, I_SERIAL, ALT_SERIAL = 4, 3, 5
SUB = "tr ' ' '\\n' < /proc/cmdline | sed -n 's/^psubdir=//p'"
PM = "sed -n 's/^PUPMODE=//p' /etc/rc.d/PUPSTATE | head -1"
TAG = "sed -n 's/^payload=lemonade-onebit-//p' /etc/1bit/release-identity | head -1"
MARK = "cat /root/pre-3909-marker 2>&1 | head -1"
ESPCFG = "mkdir -p /tmp/e; mount /dev/vda1 /tmp/e && "
def default_of(v):
    return v.val("DEF", ESPCFG + "sed -n 's/^set default=//p' /tmp/e/EFI/BOOT/grub.cfg; umount /tmp/e")

def installed_checks(v, row, slot, tag):
    sub, pm, t, mk = v.val("SUB", SUB), v.val("PM", PM), v.val("TAG", TAG), v.val("MARK", MARK)
    say("INFO", row, "psubdir=%s PUPMODE=%s release=%s marker=%s" % (sub, pm, t, mk))
    if sub == slot and pm == "12" and t == tag and mk == "3909-pre":
        say("PASS", row, "/%s runs %s on the same save layer (PUPMODE=12, the pre-update marker is there)" % (slot, tag))
    else:
        say("FAIL", row, "wanted /%s, PUPMODE=12, %s, marker 3909-pre" % (slot, tag))

# the tags the two disks carry, read off the images' own sets by the guests below
try:
    # ---- R0: the stick alone
    v = Vm("r0", [STICK], ST_SERIAL)
    if v.s:
        newtag = v.val("TAG", TAG)
        r = v.val("R0", "1bit-stick-update --plan > /tmp/r0 2>&1; echo rc=$? $(tail -1 /tmp/r0)")
        say("PASS" if r.startswith("rc=2") and "no installed 1bit OS" in r else "FAIL", "r0-none", r)
    v.close()
    # ---- R1: two installs (two read-only snapshots of the same disk)
    v = Vm("r1", [STICK, (inst, "virtio", ",snapshot=on"), (inst, "virtio", ",snapshot=on")], ST_SERIAL)
    if v.s:
        r = v.val("R1", "1bit-stick-update --plan > /tmp/r1 2>&1; echo rc=$? $(tail -1 /tmp/r1)")
        say("PASS" if r.startswith("rc=2") and "2 installed 1bit OS systems" in r else "FAIL", "r1-several", r)
    v.close()

    # ---- B1: stick + install
    v = Vm("b1", [STICK, INST], ST_SERIAL)
    if not v.s:
        raise SystemExit
    newtag = v.val("TAG", TAG)
    say("INFO", "b1", "the stick runs %s" % newtag)
    w = v.val("W", "mkdir -p /tmp/t && mount /dev/vda2 /tmp/t && s=$(ls -d /tmp/t/1bit/*save* | head -1) && "
                   "echo 3909-pre > $s/upper/root/pre-3909-marker && sync && umount /tmp/t && echo written")
    say("PASS" if w == "written" else "FAIL", "b1-marker", "the pre-update marker in the install's save layer: %s" % w)
    oldtag = v.val("OLD", "mount -o ro /dev/vda2 /tmp/t && unsquashfs -q -cat $(ls /tmp/t/1bit/puppy_*.sfs | head -1) "
                          "etc/1bit/release-identity | sed -n 's/^payload=lemonade-onebit-//p'; umount /tmp/t")
    say("INFO", "b1", "the install carries %s" % oldtag)
    r = v.val("OFFER", "printf 'q\\n' | 1bit-console-install 2>&1 | tr '\\n' '; '")
    say("PASS" if "already installed on this machine (/dev/vda2)" in r and "u  update the existing install" in r
        else "FAIL", "b1-offer", "the console installer offers the update: %s" % r[:300])
    # a target slot with a save layer of its own
    r = v.val("OWN", "mount /dev/vda2 /tmp/t && mkdir -p /tmp/t/1bit-alt/upup64rsave && umount /tmp/t; "
                     "1bit-stick-update --plan > /tmp/o 2>&1; echo rc=$? $(grep REFUSED /tmp/o | tail -1); "
                     "mount /dev/vda2 /tmp/t && rmdir /tmp/t/1bit-alt/upup64rsave /tmp/t/1bit-alt && umount /tmp/t")
    say("PASS" if r.startswith("rc=2") and "already holds a save layer" in r else "FAIL", "b1-ownlayer", r)
    # the stick's own data partition, named directly
    r = v.val("SELF", "1bit-update --target-data /dev/sda2 --dry-run /data/1bit > /tmp/s 2>&1; echo rc=$? $(tail -1 /tmp/s)")
    say("PASS" if r.startswith("rc=2") and "the stick's own data is never updated" in r else "FAIL", "b1-self", r)
    # the plan, and an answer that is not "update"
    r = v.val("PLAN", "1bit-stick-update --plan 2>&1 | tr '\\n' '; '")
    want = ["installed system: /dev/vda2", "GRUB boots /1bit by default, so /1bit-alt is written",
            "release: %s over the installed %s" % (newtag, oldtag), "is kept", "stick's own data is not touched"]
    miss = [x for x in want if x not in r]
    say("PASS" if not miss else "FAIL", "b1-plan", ("missing %s: " % miss if miss else "") + r[:600])
    r = v.val("NO", "printf 'yes\\n' | 1bit-stick-update --no-reboot > /tmp/n 2>&1; echo rc=$? $(tail -1 /tmp/n); "
                    "mount -o ro /dev/vda2 /tmp/t; ls /tmp/t/1bit-alt 2>&1 | head -1; umount /tmp/t")
    say("PASS" if r.startswith("rc=1") and "cancelled: nothing written" in r and "No such file" in r else "FAIL", "b1-cancel", r)
    up = v.val("UP", "printf 'update\\n' | 1bit-stick-update --no-reboot 2>&1 | tr '\\n' '; '", timeout=2400)
    say("INFO", "b1-update", up[:1500])
    good = ("UPDATED" in up and re.search(r"hashes: ([5-9]|[1-9][0-9]) file\(s\) of the set verified", up)
            and "BootNext = Boot" in up)
    say("PASS" if good else "FAIL", "b1-update", "typed 'update': the set verified and written to /1bit-alt, BootNext set")
    bn = v.val("BN", "efibootmgr | sed -n 's/^BootNext: //p'")
    say("INFO", "b1", "BootNext=%s" % bn)

    # ---- B2: reboot with the stick still plugged in: BootNext must bring up the INSTALL
    if not v.reboot_into(ALT_SERIAL):
        raise SystemExit
    say("PASS" if b"headless console, 1bit-alt" in v.menu else "FAIL", "b2-bootnext",
        "the menu after the reboot is the install's (it carries the /1bit-alt entries), not the stick's")
    installed_checks(v, "b2", "1bit-alt", newtag)
    d = default_of(v)
    say("PASS" if d == "4" else "FAIL", "b2-default", "the install's GRUB default is the /1bit-alt headless entry (4): %s" % d)
    r = v.val("RB", "1bit-update --rollback 2>&1 | tail -1")
    say("PASS" if "rolled back" in r else "FAIL", "b2-rollback", r)
    v.close()

    # ---- B3: the install alone, after --rollback: the OLD release on /1bit
    v = Vm("b3", [INST], I_SERIAL)
    if not v.s:
        raise SystemExit
    installed_checks(v, "b3", "1bit", oldtag)
    r = v.val("RB", "1bit-update --rollback 2>&1 | tail -1")
    d = default_of(v)
    say("PASS" if "rolled back" in r and d == "4" else "FAIL", "b3-rollback", "back to /1bit-alt: default %s (%s)" % (d, r))
    r = v.val("CUSTOM", ESPCFG + "printf 'menuentry \"custom (not 1bit)\" {\\n    chainloader /EFI/other/grubx64.efi\\n}\\n' "
                        ">> /tmp/e/EFI/BOOT/grub.cfg; grep -c '^menuentry' /tmp/e/EFI/BOOT/grub.cfg; umount /tmp/e")
    say("INFO", "b3", "a custom entry appended: %s entries (strixhalo's shape: default on /1bit-alt, extra entries)" % r)
    v.close()

    # ---- B4: stick + install, default on /1bit-alt with a custom entry
    v = Vm("b4", [STICK, INST], ST_SERIAL)
    if not v.s:
        raise SystemExit
    r = v.val("CDEF", ESPCFG + "sed -i 's/^set default=.*/set default=6/' /tmp/e/EFI/BOOT/grub.cfg; umount /tmp/e; "
                      "1bit-stick-update --plan > /tmp/c 2>&1; echo rc=$? $(grep REFUSED /tmp/c | tail -1); " + ESPCFG +
                      "sed -i 's/^set default=.*/set default=4/' /tmp/e/EFI/BOOT/grub.cfg; umount /tmp/e")
    say("PASS" if r.startswith("rc=2") and "not one of the two 1bit slots" in r else "FAIL", "b4-custom", r)
    r = v.val("PLAN", "1bit-stick-update --plan 2>&1 | tr '\\n' '; '")
    say("PASS" if "GRUB boots /1bit-alt by default, so /1bit is written" in r else "FAIL", "b4-plan", r[:400])
    up = v.val("UP", "printf 'update\\n' | 1bit-stick-update --no-reboot 2>&1 | tr '\\n' '; '", timeout=2400)
    say("INFO", "b4-update", up[:1500])
    say("PASS" if "UPDATED" in up and "left in place, no link needed" in up and "BootNext = Boot" in up else "FAIL",
        "b4-update", "/1bit written around the machine's own layer (left in place), BootNext set")
    d = default_of(v)
    n = v.val("N", ESPCFG + "grep -c 'custom (not 1bit)' /tmp/e/EFI/BOOT/grub.cfg; umount /tmp/e")
    say("PASS" if d == "0" and n == "1" else "FAIL", "b4-default", "default now /1bit's headless entry (0): %s; custom entry kept: %s" % (d, n))
    if not v.reboot_into(I_SERIAL):
        raise SystemExit
    installed_checks(v, "b5", "1bit", newtag)
    r = v.val("RB", "1bit-update --rollback 2>&1 | tail -1")
    d = default_of(v)
    say("PASS" if d == "4" else "FAIL", "b5-rollback", "--rollback puts the default back on the alt index exactly (4): %s (%s)" % (d, r))
    v.close()

    # ---- B6: the install alone, on /1bit-alt again
    v = Vm("b6", [INST], ALT_SERIAL)
    if v.s:
        installed_checks(v, "b6", "1bit-alt", newtag)
    v.close()
except SystemExit:
    say("FAIL", "harness", "a boot did not come up; the rows after it did not run")
    try: v.close()
    except Exception: pass
print("== %s" % ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
PY
