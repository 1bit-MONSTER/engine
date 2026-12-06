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
# engine#3831 ("load it"): the early microcode cpio 1bit OS puts in front of its initrd (os/v3/puppy/amd-ucode.py, used
# by mkimage.sh). Offline: a crafted container and a pin naming its sha256 stand in for linux-firmware's file. Checks
# that the prepended initrd carries the microcode and AMD's licence at the kernel's path, that the gzip initrd behind
# it comes back byte for byte (the readers: mkimage.sh, usbgate.sh, patch-init.sh --verify), that a second prepend
# replaces rather than stacks, that a file or licence off the pin is refused, and that the real pin's licence matches.
set -u
root=$(cd "$(dirname "$0")/.." && pwd)
tool=$root/os/v3/puppy/amd-ucode.py
w=$(mktemp -d) || exit 2
trap 'rm -rf "$w"' EXIT
rc=0
ok() { echo "ok   $*"; }
bad() { echo "FAIL $*"; rc=1; }

python3 -I "$tool" --self-test > "$w/self.log" 2>&1 && ok "amd-ucode.py --self-test" || { cat "$w/self.log"; bad "amd-ucode.py --self-test"; }

# a container with one family 1Ah model 70h patch (0x0b700037), the layout linux-firmware's file has; and a second,
# equally VALID container (patch 0x0b700038) that is not the pinned file: only the sha256 check can refuse that one
mkcont() {
    python3 -I - "$1" "$2" << 'EOF'
import struct, sys
eq = struct.pack("<IIIHH", 0x00B70F00, 0, 0, 0xB700, 0) + b"\0" * 16
patch = struct.pack("<II", 0x20251019, int(sys.argv[2], 16)) + b"\0" * 16 + struct.pack("<H", 0xB700) + b"\0" * 6
open(sys.argv[1], "wb").write(struct.pack("<III", 0x00414D44, 0, len(eq)) + eq + struct.pack("<II", 1, len(patch)) + patch)
EOF
}
mkcont "$w/ucode.bin" 0x0b700037
mkcont "$w/other.bin" 0x0b700038
python3 -I "$tool" list "$w/other.bin" | grep -q 'patch 0x0b700038' && ok "the off-pin fixture is a valid container" ||
    bad "the off-pin fixture does not parse (it must, or the sha256 check is not what refuses it)"
printf 'AMD licence text\n' > "$w/LICENSE"
{
    echo "amd_ucode_commit=0000000000000000000000000000000000000000"
    echo "amd_ucode_url=file:///nonexistent"
    echo "amd_ucode_sha256=$(sha256sum < "$w/ucode.bin" | cut -d' ' -f1)"
    echo "amd_ucode_license_sha256=$(sha256sum < "$w/LICENSE" | cut -d' ' -f1)"
} > "$w/pin.txt"

# a gzip initrd with an /init, as Puppy packs it
mkdir -p "$w/tree"; printf '#!/bin/sh\necho the initrd init\n' > "$w/tree/init"
# The CI image has no cpio (engine CI: ubuntu:26.04 + its apt list), so the archives here are written and read by a small
# newc reader/writer of this test's own -- independent of amd-ucode.py's -- and GNU cpio is an extra cross-check where
# the host has it. Nothing below passes because a tool is missing: a check that needs one says SKIP and names it.
newc() {  # pack <out> <file>... (names relative to cwd) | list <archive> | get <archive> <name> <out>
    python3 -I - "$@" << 'EOF'
import gzip, sys
def entries(b):
    off = 0
    while True:
        if b[off:off + 6] != b"070701":
            raise SystemExit("not a newc archive at byte %d" % off)
        f = [int(b[off + 6 + 8 * i: off + 14 + 8 * i], 16) for i in range(13)]
        n = b[off + 110: off + 110 + f[11] - 1].decode()
        off += 110 + f[11]; off += -off % 4
        d = b[off: off + f[6]]; off += f[6] + (-f[6] % 4)
        if n == "TRAILER!!!":
            return
        yield n, d
op = sys.argv[1]
if op == "pack":
    out = b""
    for ino, n in enumerate(sys.argv[3:] + ["TRAILER!!!"], 1):
        d = b"" if n == "TRAILER!!!" else open(n, "rb").read()
        nm = n.encode() + b"\0"
        out += ("070701" + "".join("%08X" % x for x in (ino, 0o100755 if n == "init" else 0o100644, 0, 0, 1, 0, len(d),
                                                          0, 0, 0, 0, len(nm), 0))).encode() + nm
        out += b"\0" * (-len(out) % 4) + d + b"\0" * (-len(d) % 4)
    open(sys.argv[2], "wb").write(gzip.compress(out, 9, mtime=0))
elif op == "list":
    for n, _ in entries(open(sys.argv[2], "rb").read()):
        print(n)
elif op == "get":
    b = open(sys.argv[2], "rb").read()
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    for n, d in entries(b):
        if n == sys.argv[3]:
            open(sys.argv[4], "wb").write(d); break
    else:
        raise SystemExit("no %s in the archive" % sys.argv[3])
EOF
}
( cd "$w/tree" && newc pack "$w/initrd.gz" init )
cp "$w/initrd.gz" "$w/initrd.orig.gz"

python3 -I "$tool" fetch --pin "$w/pin.txt" --out "$w/fetched.bin" --file "$w/ucode.bin" > "$w/fetch.log" 2>&1 &&
    cmp -s "$w/fetched.bin" "$w/ucode.bin" && ok "fetch --file takes a local copy that matches the pin" ||
    { cat "$w/fetch.log"; bad "fetch --file"; }
python3 -I "$tool" fetch --pin "$w/pin.txt" --out "$w/x.bin" --file "$w/other.bin" > "$w/off.log" 2>&1 &&
    bad "fetch accepted a valid container that is not the pinned file" ||
    { grep -q 'is not the pinned' "$w/off.log" && [ ! -e "$w/x.bin" ] &&
        ok "fetch refuses a valid container off the pin, by its sha256" || { cat "$w/off.log"; bad "fetch off-pin refusal"; }; }
cp "$w/initrd.gz" "$w/pre-off.gz"
python3 -I "$tool" prepend --pin "$w/pin.txt" --ucode "$w/other.bin" --license "$w/LICENSE" "$w/pre-off.gz" > "$w/off2.log" 2>&1 &&
    bad "prepend accepted a valid container that is not the pinned file" ||
    { grep -q 'is not the pinned' "$w/off2.log" && cmp -s "$w/pre-off.gz" "$w/initrd.gz" &&
        ok "prepend refuses a valid container off the pin, by its sha256, and leaves the initrd alone" ||
        { cat "$w/off2.log"; bad "prepend off-pin refusal"; }; }
printf 'x' >> "$w/fetched.bin"
python3 -I "$tool" fetch --pin "$w/pin.txt" --out "$w/x.bin" --file "$w/fetched.bin" > /dev/null 2>&1 &&
    bad "fetch accepted a file off the pin" || ok "fetch refuses a file whose sha256 is not the pinned one"

python3 -I "$tool" prepend --pin "$w/pin.txt" --ucode "$w/ucode.bin" --license "$w/LICENSE" "$w/initrd.gz" > /dev/null &&
    ok "prepend" || bad "prepend"
[ "$(head -c 6 "$w/initrd.gz")" = 070701 ] && ok "the initrd now starts with a newc cpio" || bad "no cpio in front"
newc list "$w/initrd.gz" > "$w/list" 2>&1
grep -qx 'kernel/x86/microcode/AuthenticAMD.bin' "$w/list" && grep -qx 'kernel/x86/microcode/LICENSE.amd-ucode' "$w/list" &&
    ok "the first archive holds AuthenticAMD.bin and the licence at the kernel's path" || { cat "$w/list"; bad "cpio listing"; }
newc get "$w/initrd.gz" kernel/x86/microcode/AuthenticAMD.bin "$w/got.bin" > /dev/null 2>&1
cmp -s "$w/got.bin" "$w/ucode.bin" && ok "the microcode in the cpio is the pinned file" || bad "the microcode in the cpio differs"
if command -v cpio > /dev/null; then
    ( mkdir -p "$w/x" && cd "$w/x" && cpio -idm --quiet < "$w/initrd.gz" 2> /dev/null )
    cmp -s "$w/x/kernel/x86/microcode/AuthenticAMD.bin" "$w/ucode.bin" &&
        ok "GNU cpio reads the same microcode out of the first archive" || bad "GNU cpio reads a different microcode"
else
    echo "SKIP GNU cpio cross-check of the archive: needs cpio (the checks above read it without it)"
fi
python3 -I "$tool" show "$w/initrd.gz" | grep -q 'model 0x70 stepping 0: patch 0x0b700037' &&
    ok "show names the family 1Ah model 70h patch" || bad "show"
python3 -I "$tool" strip "$w/initrd.gz" | cmp -s - "$w/initrd.orig.gz" && ok "strip gives back the gzip initrd byte for byte" ||
    bad "strip"
python3 -I "$tool" strip "$w/initrd.gz" > "$w/stripped.gz"
newc get "$w/stripped.gz" init "$w/init.back" > /dev/null 2>&1
cmp -s "$w/init.back" "$w/tree/init" && ok "/init reads back out of the gzip initrd behind the early cpio" || bad "/init"
cp "$w/initrd.gz" "$w/once.gz"
python3 -I "$tool" prepend --pin "$w/pin.txt" --ucode "$w/ucode.bin" --license "$w/LICENSE" "$w/initrd.gz" > /dev/null
cmp -s "$w/initrd.gz" "$w/once.gz" && ok "a second prepend replaces the cpio (same bytes), never stacks" || bad "stacked"
printf 'other\n' > "$w/LICENSE2"
python3 -I "$tool" prepend --pin "$w/pin.txt" --ucode "$w/ucode.bin" --license "$w/LICENSE2" "$w/initrd.gz" > /dev/null 2>&1 &&
    bad "prepend accepted a licence off the pin" || ok "prepend refuses a licence whose sha256 is not the pinned one"
python3 -I "$tool" show "$w/initrd.orig.gz" > /dev/null && bad "show found microcode in a plain initrd" ||
    ok "show says a plain initrd has no early microcode"
# patch-init.sh --verify reads past the cpio: this /init is not Puppy's, so it must fail on the guard, not "no /init"
# (patch-init.sh itself extracts with cpio: the hosts that run it have it -- container-build.sh refuses to build without
# cpio, and mkimage.sh runs on the release host, where it fails closed with "carries no /init" if cpio were missing)
if command -v cpio > /dev/null && command -v zcat > /dev/null; then
    bash "$root/os/v3/puppy/patch-init.sh" --verify "$w/initrd.gz" > "$w/pi.log" 2>&1
    grep -q 'rescue guard' "$w/pi.log" && ! grep -q 'carries no /init' "$w/pi.log" &&
        ok "patch-init.sh --verify finds /init behind the early cpio" || { cat "$w/pi.log"; bad "patch-init.sh --verify"; }
else
    echo "SKIP patch-init.sh --verify behind the early cpio: needs cpio and zcat, which patch-init.sh itself runs"
fi

# the real pin: every key there, and the licence the release carries is the one it names
pin=$root/os/v3/puppy/pin.txt
for k in amd_ucode_commit amd_ucode_url amd_ucode_sha256 amd_ucode_license_sha256; do
    grep -q "^$k=." "$pin" || bad "pin.txt has no $k"
done
c=$(sed -n 's/^amd_ucode_commit=//p' "$pin")
sed -n 's/^amd_ucode_url=//p' "$pin" | grep -q "id=$c\$" && ok "amd_ucode_url names the pinned commit" ||
    bad "amd_ucode_url is not at amd_ucode_commit"
[ "$(sha256sum < "$root/os/licenses/amd-ucode/LICENSE" | cut -d' ' -f1)" = "$(sed -n 's/^amd_ucode_license_sha256=//p' "$pin")" ] &&
    ok "os/licenses/amd-ucode/LICENSE is the pinned licence" || bad "os/licenses/amd-ucode/LICENSE is not the pinned licence"

[ $rc -eq 0 ] && echo "amd_ucode: PASS" || echo "amd_ucode: FAIL"
exit $rc
