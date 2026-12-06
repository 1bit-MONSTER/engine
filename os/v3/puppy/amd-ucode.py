#!/usr/bin/env python3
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
# engine#3831 (owner 2026-12-06: "load it"): 1bit OS loads AMD's CPU microcode early, from an uncompressed cpio that
# sits in front of the gzip initrd. The kernel's early loader (CONFIG_MICROCODE=y, os/kernel/config-7.4.0-rc4-1bit)
# reads kernel/x86/microcode/AuthenticAMD.bin out of that first archive before anything else runs, and applies a patch
# only when it is newer than the one the BIOS loaded. AMD signs every patch and the CPU checks the signature, so the
# file needs no signature of ours; the boot chain signs vmlinuz only (sign-vmlinuz.sh), as before.
#
# The file is linux-firmware's amd-ucode/microcode_amd_fam1ah.bin (family 1Ah: Strix Halo is model 70h), at the commit
# and sha256 os/v3/puppy/pin.txt names (amd_ucode_*). Only that family is shipped: the appliance runs on Strix Halo.
#
#   amd-ucode.py fetch   --pin PIN --out FILE [--file LOCAL]   the pinned file (downloaded, or LOCAL), sha256-checked
#   amd-ucode.py prepend --pin PIN --ucode FILE [--license F] INITRD   put the early cpio (the file + AMD's licence,
#                                                             os/licenses/amd-ucode/LICENSE) in front of INITRD, in place
#                                                             (an early cpio already there is replaced, not stacked)
#   amd-ucode.py strip   INITRD                               the gzip initrd alone, to stdout (for zcat readers)
#   amd-ucode.py show    INITRD                               what the early cpio carries: one line per patch
#   amd-ucode.py list    FILE                                 the patches in a microcode container
#   amd-ucode.py --self-test
import hashlib
import io
import os
import struct
import sys
import tempfile
import urllib.request

UCODE_PATH = "kernel/x86/microcode/AuthenticAMD.bin"
# AMD's licence asks that a redistribution carry its notice "with the Software": it rides in the same cpio, beside the
# file (the kernel looks up AuthenticAMD.bin by name and ignores the rest). The release also carries os/licenses/amd-ucode.
LICENSE_PATH = "kernel/x86/microcode/LICENSE.amd-ucode"
DEFAULT_LICENSE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "licenses", "amd-ucode", "LICENSE")
GZIP_MAGIC = b"\x1f\x8b"


def pin_values(pin):
    v = {}
    with open(pin, encoding="utf-8") as f:
        lines = f.read().splitlines()
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, val = line.partition("=")
            v[k] = val
    for k in ("amd_ucode_commit", "amd_ucode_url", "amd_ucode_sha256", "amd_ucode_license_sha256"):
        if not v.get(k):
            raise SystemExit(f"amd-ucode: REFUSED: {pin} has no {k}")
    return v


def sig_fms(sig):
    fam, model, stepping = (sig >> 8) & 0xF, (sig >> 4) & 0xF, sig & 0xF
    if fam == 0xF:
        fam += (sig >> 20) & 0xFF
    return fam, (((sig >> 16) & 0xF) << 4) | model, stepping


def patches(data):
    """[(family, model, stepping, patch_level)] of an AMD microcode container; ValueError when it is not one."""
    out, off = [], 0
    while off < len(data):
        if len(data) - off < 12 or struct.unpack_from("<I", data, off)[0] != 0x00414D44:
            raise ValueError("not an AMD microcode container (no 'DMA' magic)")
        typ, ln = struct.unpack_from("<II", data, off + 4)
        off += 12
        if typ != 0 or off + ln > len(data):
            raise ValueError("container without an equivalence table")
        equiv = {}
        for i in range(0, ln - ln % 16, 16):
            cpu, _, _, eid, _ = struct.unpack_from("<IIIHH", data, off + i)
            if cpu:
                equiv[eid] = cpu
        off += ln
        while off + 8 <= len(data):
            t, l = struct.unpack_from("<II", data, off)
            if t != 1:
                break
            if off + 8 + l > len(data) or l < 26:
                raise ValueError("truncated patch section")
            level = struct.unpack_from("<I", data, off + 12)[0]
            eid = struct.unpack_from("<H", data, off + 8 + 24)[0]
            if eid in equiv:
                out.append(sig_fms(equiv[eid]) + (level,))
            off += 8 + l
    return out


def newc(entries):
    """A newc cpio of (name, mode, data) entries, deterministic (ino in order, uid/gid/mtime 0), padded to 512."""
    b = io.BytesIO()
    for ino, (name, mode, data) in enumerate(entries + [("TRAILER!!!", 0, b"")], 1):
        nm = name.encode() + b"\0"
        hdr = "070701" + "".join(f"{x:08X}" for x in (ino if name != "TRAILER!!!" else 0, mode, 0, 0,
                                                     2 if mode & 0o040000 else 1, 0, len(data), 0, 0, 0, 0, len(nm), 0))
        b.write(hdr.encode() + nm)
        b.write(b"\0" * (-(110 + len(nm)) % 4))
        b.write(data)
        b.write(b"\0" * (-len(data) % 4))
    raw = b.getvalue()
    return raw + b"\0" * (-len(raw) % 512)


def early_cpio(ucode, licence=b""):
    return newc([("kernel", 0o040755, b""), ("kernel/x86", 0o040755, b""), ("kernel/x86/microcode", 0o040755, b""),
                 (UCODE_PATH, 0o100644, ucode)] + ([(LICENSE_PATH, 0o100644, licence)] if licence else []))


def split(initrd):
    """(early cpio entries {name: data} or None, the gzip part). ValueError when neither shape is there."""
    if initrd[:2] == GZIP_MAGIC:
        return None, initrd
    if initrd[:6] != b"070701":
        raise ValueError("neither a gzip initrd nor an uncompressed cpio in front of one")
    off, files = 0, {}
    while True:
        if initrd[off:off + 6] != b"070701":
            raise ValueError(f"broken cpio header at byte {off}")
        f = [int(initrd[off + 6 + 8 * i: off + 14 + 8 * i], 16) for i in range(13)]
        size, namesize = f[6], f[11]
        name = initrd[off + 110: off + 110 + namesize - 1].decode(errors="replace")
        off += 110 + namesize
        off += -off % 4
        data = initrd[off: off + size]
        off += size + (-size % 4)
        if name == "TRAILER!!!":
            break
        files[name] = data
    while off < len(initrd) and initrd[off] == 0:
        off += 1
    rest = initrd[off:]
    if rest[:2] != GZIP_MAGIC:
        raise ValueError("the early cpio is not followed by a gzip initrd")
    return files, rest


def read_file(path):
    with open(path, "rb") as f:
        return f.read()


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def check_ucode(data, want_sha):
    if sha256(data) != want_sha:
        raise SystemExit(f"amd-ucode: REFUSED: sha256 {sha256(data)} is not the pinned {want_sha}")
    p = patches(data)
    if not p:
        raise SystemExit("amd-ucode: REFUSED: the pinned file carries no patch")
    return p


def fmt(p):
    return f"family {p[0]:#x} model {p[1]:#04x} stepping {p[2]}: patch {p[3]:#010x}"


def write_atomic(path, data):
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".amd-ucode.")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    if os.path.exists(path):
        os.chmod(tmp, os.stat(path).st_mode & 0o7777)
    os.replace(tmp, path)


def cmd_fetch(pin, out, local):
    v = pin_values(pin)
    if local:
        data = read_file(local)
    else:
        # git.kernel.org answers 403 to urllib's default User-Agent
        req = urllib.request.Request(v["amd_ucode_url"], headers={"User-Agent": "1bit-image-build"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
    for p in check_ucode(data, v["amd_ucode_sha256"]):
        print(f"amd-ucode: {fmt(p)}")
    write_atomic(out, data)
    print(f"amd-ucode: {out}: linux-firmware {v['amd_ucode_commit'][:12]} sha256 {v['amd_ucode_sha256'][:16]}")


def cmd_prepend(pin, ucode, initrd, licence_file):
    v = pin_values(pin)
    data = read_file(ucode)
    check_ucode(data, v["amd_ucode_sha256"])
    licence = read_file(licence_file or DEFAULT_LICENSE)
    if sha256(licence) != v["amd_ucode_license_sha256"]:
        raise SystemExit(f"amd-ucode: REFUSED: the licence file's sha256 {sha256(licence)} is not the pinned "
                         f"{v['amd_ucode_license_sha256']} (LICENSES/LICENSE.amd-ucode at the pinned commit)")
    old, gz = split(read_file(initrd))
    write_atomic(initrd, early_cpio(data, licence) + gz)
    print(f"amd-ucode: {initrd}: early microcode cpio {'replaced' if old is not None else 'added'} "
          f"({len(data)} B, linux-firmware {v['amd_ucode_commit'][:12]})")


def cmd_show(initrd):
    files, _ = split(read_file(initrd))
    if files is None or UCODE_PATH not in files:
        print("amd-ucode: no early microcode in this initrd")
        return 1
    u = files[UCODE_PATH]
    print(f"amd-ucode: early microcode {UCODE_PATH} {len(u)} B sha256 {sha256(u)}"
          + ("" if LICENSE_PATH in files else f" (WITHOUT {LICENSE_PATH})"))
    for p in patches(u):
        print(f"amd-ucode: {fmt(p)}")
    return 0


def self_test():
    rc = 0

    def check(what, ok):
        nonlocal rc
        print(("ok   " if ok else "FAIL ") + what)
        rc |= 0 if ok else 1

    # a container with one patch for family 1Ah model 70h stepping 0 (CPUID 0x00B70F00, equivalence id 0xB700)
    eq = struct.pack("<IIIHH", 0x00B70F00, 0, 0, 0xB700, 0) + b"\0" * 16
    patch = struct.pack("<II", 0x20251019, 0x0B700037) + b"\0" * 16 + struct.pack("<H", 0xB700) + b"\0" * 6
    cont = struct.pack("<III", 0x00414D44, 0, len(eq)) + eq + struct.pack("<II", 1, len(patch)) + patch
    check("a container's patch is read as family 1Ah model 70h stepping 0, patch 0x0b700037",
          patches(cont) == [(0x1A, 0x70, 0, 0x0B700037)])
    try:
        patches(b"not a container")
        check("junk is refused", False)
    except ValueError:
        check("junk is refused", True)
    gz = GZIP_MAGIC + b"\x08rest-of-a-gzip-initrd"
    both = early_cpio(cont) + gz
    files, rest = split(both)
    check("the early cpio comes first, 512-aligned, and carries the container at the kernel's path",
          len(both) - len(gz) == len(early_cpio(cont)) and len(early_cpio(cont)) % 512 == 0 and files[UCODE_PATH] == cont)
    check("strip gives back the gzip initrd byte for byte", rest == gz)
    check("a plain gzip initrd has no early cpio", split(gz) == (None, gz))
    check("the cpio is deterministic", early_cpio(cont) == early_cpio(cont))
    check("prepend replaces, never stacks", split(early_cpio(cont) + split(both)[1])[1] == gz)
    try:
        split(b"070701garbage")
        check("a broken cpio is refused", False)
    except ValueError:
        check("a broken cpio is refused", True)
    try:
        split(early_cpio(cont) + b"not-gzip")
        check("an early cpio not followed by gzip is refused", False)
    except ValueError:
        check("an early cpio not followed by gzip is refused", True)
    # the archive must read back with GNU cpio, when the host has it (the format the kernel's loader parses)
    import shutil
    import subprocess
    if shutil.which("cpio"):
        r = subprocess.run(["cpio", "-it", "--quiet"], input=early_cpio(cont, b"licence"), capture_output=True)
        check("GNU cpio lists the directories, the microcode and the licence", r.returncode == 0 and
              r.stdout.decode().split() == ["kernel", "kernel/x86", "kernel/x86/microcode", UCODE_PATH, LICENSE_PATH])
    print("amd-ucode self-test: " + ("ok" if rc == 0 else "FAIL"))
    return rc


def main(argv):
    if argv[:1] == ["--self-test"]:
        return self_test()
    args, opts = [], {}
    it = iter(argv[1:])
    for a in it:
        if a in ("--pin", "--out", "--file", "--ucode", "--license"):
            opts[a] = next(it, None)
        else:
            args.append(a)
    cmd = argv[0] if argv else ""
    try:
        if cmd == "fetch" and opts.get("--pin") and opts.get("--out"):
            cmd_fetch(opts["--pin"], opts["--out"], opts.get("--file"))
            return 0
        if cmd == "prepend" and opts.get("--pin") and opts.get("--ucode") and len(args) == 1:
            cmd_prepend(opts["--pin"], opts["--ucode"], args[0], opts.get("--license"))
            return 0
        if cmd == "strip" and len(args) == 1:
            sys.stdout.buffer.write(split(read_file(args[0]))[1])
            return 0
        if cmd == "show" and len(args) == 1:
            return cmd_show(args[0])
        if cmd == "list" and len(args) == 1:
            for p in patches(read_file(args[0])):
                print(fmt(p))
            return 0
    except (ValueError, OSError) as e:
        print(f"amd-ucode: REFUSED: {e}", file=sys.stderr)
        return 2
    print(__doc__ or "usage: see the header of amd-ucode.py", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
