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
#
# build-lemonade.sh <prefix>
#
# Builds lemond and the lemonade CLI from third_party/lemonade (our fork of
# lemonade-sdk/lemonade, with the onebit recipe; docs/lemonade.md) into
# <prefix>/bin. Needs cmake, ninja and a C++ compiler. The web app is left out unless
# LEMONADE_WEB_APP=1 (needs node and npm; 1bit OS ships it, os/README.md): lemond then serves
# Lemonade's own UI from resources/web-app.
# Run it with the engine on PATH, or point the recipe at it:
#   LEMONADE_ONEBIT_BIN=/path/to/1bit <prefix>/bin/lemond
set -euo pipefail
# Fork Lemonade requires OpenSSL 3 (CMake: find_package(OpenSSL 3.0 REQUIRED COMPONENTS SSL Crypto)).
# pkg-config is absent for a /usr/local OpenSSL install (measured on strixhalo: headers in /usr/local/include,
# no openssl.pc, while CMake's find_package succeeds), so fall back to the compiler's header, then `openssl version`.
openssl_preflight() {
    _opc=${PKG_CONFIG:-pkg-config}
    _ov=
    if command -v "$_opc" > /dev/null 2>&1; then _ov=$("$_opc" --modversion openssl 2> /dev/null || true); fi
    case "$_ov" in 3.*|4.*) printf '%s' "$_ov"; return 0 ;; esac
    _occ=${CC:-cc}
    _oh=
    if command -v "$_occ" > /dev/null 2>&1; then
        _oh=$(printf '#include <openssl/opensslv.h>\nOPENSSL_VERSION_MAJOR\n' | \
              "$_occ" -E -P -I"${OPENSSL_INC:-/usr/local/include}" - 2> /dev/null | tail -1 | tr -dc '0-9' || true)
    fi
    case "$_oh" in 3|4) printf '%s.0' "$_oh"; return 0 ;; esac
    _ovc=$(${OPENSSL_BIN:-openssl} version 2> /dev/null | awk '{print $2}' || true)
    case "$_ovc" in 3.*|4.*) printf '%s' "$_ovc"; return 0 ;; esac
    printf '%s' "${_ov:-missing}"; return 1
}
if [ "${1:-}" = --self-test ]; then
    _tmp=$(mktemp -d); trap 'rm -rf "$_tmp"' EXIT
    mkdir -p "$_tmp/openssl"; printf '#define OPENSSL_VERSION_MAJOR 3\n' > "$_tmp/openssl/opensslv.h"
    _g=$(PKG_CONFIG=false OPENSSL_INC="$_tmp" openssl_preflight) || { echo "self-test FAIL: PKG_CONFIG=false with header present"; exit 1; }
    case "$_g" in 3.*) ;; *) echo "self-test FAIL: got $_g"; exit 1 ;; esac
    if (PKG_CONFIG=false OPENSSL_INC="$_tmp/none" CC=false OPENSSL_BIN=false openssl_preflight > /dev/null 2>&1); then
        echo "self-test FAIL: missing OpenSSL accepted"; exit 1
    fi
    echo "build-lemonade preflight self-test PASS (PKG_CONFIG=false + header present -> $_g; missing -> refused)"
    exit 0
fi
prefix=${1:?usage: build-lemonade.sh <prefix>}
root=$(cd "$(dirname "$0")/.." && pwd)
src=$root/third_party/lemonade
if [ ! -f "$src/CMakeLists.txt" ] && git -C "$root" rev-parse --git-dir > /dev/null 2>&1; then
    echo "fetching third_party/lemonade"
    git -C "$root" submodule update --init third_party/lemonade
fi
[ -f "$src/CMakeLists.txt" ] || { echo "third_party/lemonade is empty and could not be fetched: git submodule update --init third_party/lemonade"; exit 1; }
_openssl_v=$(openssl_preflight || true)
case "$_openssl_v" in
    3.*|4.*) ;;
    *) echo "build-lemonade: OpenSSL 3 development files are required (pkg-config openssl or compiler header reports '${_openssl_v:-missing}'); install libssl-dev / libssl3t64"; exit 1 ;;
esac
mkdir -p "$prefix/bin"
prefix=$(cd "$prefix" && pwd)
web=OFF; targets="lemond lemonade"
if [ "${LEMONADE_WEB_APP:-0}" = 1 ]; then web=ON; targets="$targets web-app"; fi
# __FILE__ is compiled into lemond and lemonade, and the shipped payload carried 139 build-machine paths because of it
# (engine#1461: lemond 126, lemonade 13, measured on the c32 image - every one naming the roll's own work directory, so the
# bytes differ between two rolls of the same commit). Rewrite both roots to stable relative ones: the tree this file is building
# from, and its build directory. -fdebug-prefix-map goes along with it because -g is on in Release here and the same string lives
# in the debug info.
mapflags="-ffile-prefix-map=$src=lemonade -fdebug-prefix-map=$src=lemonade"
mapflags="$mapflags -ffile-prefix-map=$prefix/build=build -fdebug-prefix-map=$prefix/build=build"
# The version lemond reports (5 Dec). The pinned fork commit carries no release tag, so Lemonade's tools/version.py made
# a dev string ("2026.51.0~1993.8457854c") for what is the v2026.50.5 release plus our commits. When the checkout IS the
# pin in config/lemonade-pin.json, stamp the release it carries, with the fork as semver build metadata
# ("2026.50.5+1bit.8457854c261e"), through version.py's own top-priority override, a .version file at the Lemonade root.
# The file lives only for the configure step (version.py runs there); any other checkout keeps version.py's answer.
lver=$(python3 -I - "$root/config/lemonade-pin.json" "$(git -C "$src" rev-parse HEAD 2> /dev/null || true)" <<'PYV' || true
import json, re, sys
pin = json.load(open(sys.argv[1]))
rel, fork = pin.get("lemonade", ""), pin.get("fork", "")
if fork and fork == sys.argv[2] and re.fullmatch(r"v\d{4}\.\d{1,2}\.\d+", rel):
    print(rel[1:] + "+1bit." + fork[:12])
PYV
)
vfile=''
if [ -n "$lver" ] && [ ! -e "$src/.version" ]; then
    vfile=$src/.version; printf '%s\n' "$lver" > "$vfile"; trap 'rm -f "$vfile"' EXIT
    echo "build-lemonade: Lemonade version $lver (config/lemonade-pin.json)"
fi
cmake -S "$src" -B "$prefix/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_WEB_APP=$web \
    "-DCMAKE_CXX_FLAGS=$mapflags" "-DCMAKE_C_FLAGS=$mapflags"
[ -z "$vfile" ] || { rm -f "$vfile"; trap - EXIT; }
cmake --build "$prefix/build" --target $targets
# count OCCURRENCES, not lines: a strings run glues paths to their neighbours (engine#1461 - one of lemonade's 13 did not start
# its line, so an anchored grep reports 145 of 146), and this line exists to be able to fail
echo "build-machine paths left in lemond: $(strings -a "$prefix/build/lemond" | grep -o -E '/home/|/wt/' | wc -l) occurrence(s)"
cp "$prefix/build/lemond" "$prefix/build/lemonade" "$prefix/bin/"
# engine#3287: Lemonade's CMake gives both binaries RUNPATH /usr/local/lib, a build-host directory the appliance does not
# use (it links its libraries statically or from the distro), and the release check's payload-runpath row fails on it.
# Measured on the AI MAX+ 395: lemond with the runpath removed serves the release check 38/38.
for b in lemond lemonade; do
    if readelf -d "$prefix/bin/$b" 2>/dev/null | grep -qE 'R(UN)?PATH'; then patchelf --remove-rpath "$prefix/bin/$b"; fi
done
# lemond reads resources/ (defaults.json, the model list) beside itself
rm -rf "$prefix/bin/resources" && cp -r "$prefix/build/resources" "$prefix/bin/"
[ -f "$prefix/bin/resources/strata_prepare.py" ] || { echo "build-lemonade: the fork's build/resources has no strata_prepare.py - a Strata catalogue row cannot start without it"; exit 1; }
echo "built $prefix/bin/lemond (lemonade $(git -C "$src" rev-parse --short=12 HEAD 2>/dev/null || echo unknown))"
