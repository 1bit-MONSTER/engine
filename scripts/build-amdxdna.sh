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
# build-amdxdna.sh --kver <ver> --headers <deb|dir> [--temporal-only] [--sign <mok-dir>] [--out <dir>]
#                 [--dry-run]
#
# Builds the out-of-tree amdxdna for one kernel, in a copy, the way the fleet's images build it: the pin's source
# plus the series in third_party/patches/amdxdna, signed with the box's own MOK when one is named.
#
# Why a script rather than a recipe in a document: the Makefile generates config_kernel.h through
# drivers/accel/tools/configure_kernel.sh, which is *beside* the driver rather than inside it, so a lone
# `cp -a drivers/accel/amdxdna` stages a tree that cannot build and fails with "config_kernel.h missing and
# configure_kernel.sh not found" -- a message that reads like a missing kernel header and is not. Staging here copies
# the tool, so the tree builds first time.
#
# The series order is not numeric: 0001 0002 0004 0005 0003 0008 0009 is the set that reproduces the driver the
# boards run (third_party/patches/amdxdna/README.md, fingerprint table). 0014 (--temporal-only) is carried but not
# installed by default; it changes the srcversion, so a build with it will not match a board running the plain series.
set -uo pipefail

E=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
XDNA=$E/third_party/xdna-driver
PATCHES=$E/third_party/patches/amdxdna
SERIES="0001 0002 0004 0005 0003 0008 0009"
KVER=""; HEADERS=""; OUT=""; MOK=""; T14=0; DRY=0
MODULE_VER_STR='2.21.0_20261104,526c6081974ea4f0f7dd22329186c5d6adb8fad5'

usage() { sed -n '18,30p' "${BASH_SOURCE[0]}"; exit "${1:-2}"; }
say() { echo "$(date -u +%FT%TZ) $*"; }
die() { say "ERROR: $*"; exit 3; }

while [ $# -gt 0 ]; do
  case "$1" in
    --kver)      KVER=${2:?}; shift 2 ;;
    --headers)   HEADERS=${2:?}; shift 2 ;;
    --out)       OUT=${2:?}; shift 2 ;;
    --sign)      MOK=${2:?}; shift 2 ;;
    --temporal-only) T14=1; shift ;;
    --dry-run)   DRY=1; shift ;;
    -h|--help)   usage 0 ;;
    *)           say "unknown argument: $1"; usage 2 ;;
  esac
done

[ -n "$KVER" ] || die "--kver is required (the running kernel's release, e.g. 7.4.0-rc4-1bit)"
[ -n "$HEADERS" ] || { [ "$DRY" = 1 ] || die "--headers is required (a linux-headers .deb or an extracted headers tree)"; }
[ -d "$XDNA/drivers/accel/amdxdna" ] || die "no driver source at $XDNA"
[ -d "$PATCHES" ] || die "no patches at $PATCHES"

OUT=${OUT:-$(mktemp -d "${TMPDIR:-/tmp}/amdxdna-$KVER.XXXXXX")}
mkdir -p "$OUT" || die "cannot create $OUT"

# resolve the kernel headers: accept a .deb (extracted to a copy) or a directory already holding Module.symvers
if [ -n "$HEADERS" ]; then
  if [ -f "$HEADERS" ]; then
    say "extract headers $(basename "$HEADERS")"
    dpkg-deb -x "$HEADERS" "$OUT/hdr" || die "cannot extract $HEADERS"
    KSRC=$(find "$OUT/hdr" -maxdepth 4 -type f -name Module.symvers -printf '%h\n' 2>/dev/null | head -1)
    [ -n "$KSRC" ] || die "no Module.symvers in $HEADERS (is it a headers package?)"
  else
    [ -d "$HEADERS" ] || die "--headers is neither a file nor a directory: $HEADERS"
    KSRC=$HEADERS
    [ -f "$KSRC/Module.symvers" ] || die "no Module.symvers in $HEADERS"
  fi
else
  KSRC=""
fi

say "stage the driver (copy: the checkout is never modified)"
mkdir -p "$OUT/xdna/drivers/accel"
cp -a "$XDNA/drivers/accel/amdxdna" "$OUT/xdna/drivers/accel/" || die "cannot copy the driver"
cp -a "$XDNA/include" "$OUT/xdna/" 2>/dev/null || true
mkdir -p "$OUT/xdna/drivers/accel/tools"
cp -a "$XDNA/drivers/accel/tools/configure_kernel.sh" "$OUT/xdna/drivers/accel/tools/" \
  || die "no configure_kernel.sh in the pin: the staged tree cannot generate config_kernel.h"

list="$SERIES"
[ "$T14" = 1 ] && list="$SERIES 0014"
say "apply: $list"
for s in $list; do
  p=$(ls "$PATCHES/$s"-*.patch 2>/dev/null | head -1)
  [ -f "$p" ] || die "missing patch $s in $PATCHES"
  ( cd "$OUT/xdna" && patch -p1 -s < "$p" ) || die "patch $s failed to apply"
  say "  $(basename "$p")"
done

if [ "$DRY" = 1 ]; then
  say "dry run: staged at $OUT/xdna (built tree, nothing compiled)"
  exit 0
fi

say "build against $KSRC"
make -C "$OUT/xdna/drivers/accel/amdxdna" modules KERNEL_VER="$KVER" KERNEL_SRC="$KSRC" ARCH=x86_64 \
     MODULE_VER_STR="$MODULE_VER_STR" -j"$(nproc)" > "$OUT/build.log" 2>&1
rc=$?
KO=$OUT/xdna/drivers/accel/amdxdna/amdxdna.ko
if [ $rc -ne 0 ] || [ ! -f "$KO" ]; then
  say "BUILD FAILED rc=$rc, last lines of $OUT/build.log:"; tail -20 "$OUT/build.log"; exit 4
fi

vm=$(modinfo -F vermagic "$KO")
case "$vm" in
  "$KVER "*) ;;
  *) say "vermagic mismatch: built [$vm] for --kver $KVER"; exit 5 ;;
esac
case "$vm" in
  *modversions*) ;;
  *) say "vermagic lacks modversions: [$vm] (a headers tree built with CONFIG_MODVERSIONS=n?)"; exit 6 ;;
esac

if [ -n "$MOK" ]; then
  # The fleet's key material is stored as PEM (MOK-Kernel.pem + MOK-Kernel.priv); sign-file wants a DER certificate.
  # Deriving it here rather than failing keeps a PEM-only key directory usable -- otherwise the build compiles for
  # minutes and then exits on "no MOK-Kernel.der", which reads like a missing key rather than a missing conversion.
  if [ ! -f "$MOK/MOK-Kernel.der" ] && [ -f "$MOK/MOK-Kernel.pem" ]; then
    command -v openssl >/dev/null 2>&1 || die "--sign: MOK-Kernel.pem present but openssl is not installed"
    openssl x509 -in "$MOK/MOK-Kernel.pem" -outform DER -out "$MOK/MOK-Kernel.der" \
      || die "--sign: could not convert MOK-Kernel.pem to DER"
    say "derived MOK-Kernel.der from MOK-Kernel.pem"
  fi
  for f in MOK-Kernel.priv MOK-Kernel.der; do
    [ -f "$MOK/$f" ] || die "--sign: no $f in $MOK"
  done
  sign="$KSRC/scripts/sign-file"
  [ -x "$sign" ] || die "--sign: no sign-file in $KSRC/scripts"
  "$sign" sha256 "$MOK/MOK-Kernel.priv" "$MOK/MOK-Kernel.der" "$KO" || die "signing failed"
  say "signed: $(modinfo -F signer "$KO")"
fi

say "built: srcversion=$(modinfo -F srcversion "$KO") vermagic=[$vm]"
say "temporal_only: $(modinfo -F parm "$KO" | grep -o 'temporal_only[^:]*' || echo 'not in this build')"
say "module: $KO"
