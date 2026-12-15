#!/bin/bash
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
# BACKLOG 12-14 (gufo, from #4452's red hw_gate; cause verified, not inferred) — two holes in what "green hw_gate"
# proves about a pinned SHA:
#   1. a `hw_gate` dispatch without `-f ref=` tested `main`, not the PR: workflow_dispatch.ref had `default: main`,
#      so run 49196711082 checked out `main` (HEAD 2bb1362, the pre-bump pair) and its status stood as the pin PR's
#      gate. The input must be required with NO default so an unnamed dispatch is refused;
#   2. scripts/hw-gate.sh keyed the persistent build tree on the source PATH + private flag only, so the runner's
#      fixed checkout path reused the previous pin's tree across a bump and `build` reported PASS in 5 s with
#      nothing recompiled. The key now carries the pinned llama.cpp and hrx-system gitlinks.
# This test lints both and drives the extracted key snippet across a pin change in a temporary git repo.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
wf="$root/.github/workflows/hw-gate.yml"
script="$root/scripts/hw-gate.sh"
fail=0
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1${2:+ — $2}"; fail=1; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# ---- 1. workflow_dispatch.ref: required, and NO default ------------------------------------------------
blk=$(awk '/^  workflow_dispatch:/{f=1} f{print} f&&/^  [a-z_]+:/&&!/^  workflow_dispatch:/{exit}' "$wf" | awk '/^      ref:/{g=1} g{print} g&&/^      [a-z_]+:/&&!/^      ref:/{exit}')
if [ -n "$blk" ]; then ok "hw-gate.yml: workflow_dispatch.ref block found"; else bad "hw-gate.yml: workflow_dispatch.ref block found"; fi
if printf "%s\n" "$blk" | grep -q "^        required: true$"; then ok "hw-gate.yml: the ref input is required"; else bad "hw-gate.yml: the ref input is required"; fi
if ! printf "%s\n" "$blk" | grep -qE "^        default:"; then ok "hw-gate.yml: the ref input has NO default (a dispatch without -f ref= must not silently test main)"; else bad "hw-gate.yml: the ref input still has a default"; fi

# ---- 2. the key snippet names both pinned gitlinks ----------------------------------------------------
snippet="$tmp/key.sh"
awk '/^  src=\$ROOT\/third_party\/llama\.cpp$/{f=1} f{print} f&&/^  key=\$\(printf/{exit}' "$script" > "$snippet"
if grep -q "^  key=\$(printf" "$snippet"; then ok "hw-gate.sh: the build key snippet is found"; else bad "hw-gate.sh: the build key snippet is found"; fi
if grep -q "ls-tree HEAD third_party/llama.cpp" "$snippet" && grep "^  key=\$(printf" "$snippet" | grep -q "llama="; then ok "hw-gate.sh: the key reads the pinned llama.cpp gitlink (ls-tree HEAD)"; else bad "hw-gate.sh: the key reads the pinned llama.cpp gitlink (ls-tree HEAD)"; fi
if grep -q "ls-tree HEAD third_party/hrx-system" "$snippet" && grep "^  key=\$(printf" "$snippet" | grep -q "hrx="; then ok "hw-gate.sh: the key reads the pinned hrx-system gitlink too"; else bad "hw-gate.sh: the key reads the pinned hrx-system gitlink too"; fi

# ---- 3. driven: one key per pinned pair, same pin -> same key -----------------------------------------
repo="$tmp/repo"; mkdir -p "$repo/third_party"
git -C "$repo" init -q
git -C "$repo" config user.email t@example.com; git -C "$repo" config user.name t
git -C "$repo" commit -q --allow-empty -m init
set_pins() {  # <llama sha> <hrx sha>
  git -C "$repo" update-index --add --cacheinfo "160000,$1,third_party/llama.cpp"
  git -C "$repo" update-index --add --cacheinfo "160000,$2,third_party/hrx-system"
  git -C "$repo" commit -q -m "pins $1 $2"
}
key_of() {  # <private>
  ( ROOT="$repo" PRIVATE="$1"; . "$snippet"; printf '%s' "$key" )
}
A=1111111111111111111111111111111111111111; B=2222222222222222222222222222222222222222
C=3333333333333333333333333333333333333333
set_pins "$A" "$A"
k1=$(key_of 0)
if [ ${#k1} = 10 ] && printf "%s" "$k1" | grep -qE "^[0-9a-f]{10}$"; then ok "driven: the key is a 10-hex sha1 prefix"; else bad "driven: the key is a 10-hex sha1 prefix" "k1=$k1"; fi
k1b=$(key_of 0)
if [ "$k1" = "$k1b" ]; then ok "driven: the same pins give the same key"; else bad "driven: the same pins give the same key" "k1=$k1 k1b=$k1b"; fi
set_pins "$B" "$A"
k2=$(key_of 0)
if [ "$k1" != "$k2" ]; then ok "driven: moving the llama.cpp pin moves the key (the old path-only key did not)"; else bad "driven: moving the llama.cpp pin moves the key" "k1=$k1 k2=$k2"; fi
set_pins "$B" "$C"
k3=$(key_of 0)
if [ "$k3" != "$k2" ]; then ok "driven: moving the hrx-system pin moves the key"; else bad "driven: moving the hrx-system pin moves the key" "k2=$k2 k3=$k3"; fi
k3b=$(key_of 1)
if [ "$k3" != "$k3b" ]; then ok "driven: the private flag still moves the key"; else bad "driven: the private flag still moves the key" "k3=$k3 k3b=$k3b"; fi
oldkey=$(printf '%s|private=%s' "$repo/third_party/llama.cpp" 0 | sha1sum | cut -c1-10)
if [ "$k1" != "$oldkey" ]; then ok "driven: the new key is not the old path-only key"; else bad "driven: the new key is not the old path-only key" "old=$oldkey new=$k1"; fi

# no git at all (a tarball checkout): the pins are empty, the key still computes rather than failing the build
nogit="$tmp/nogit"; mkdir -p "$nogit"
kng=$( ( ROOT="$nogit" PRIVATE=0; . "$snippet"; printf '%s' "$key" ) )
if [ ${#kng} = 10 ] && printf "%s" "$kng" | grep -qE "^[0-9a-f]{10}$"; then ok "driven: without git the key still computes (no crash, 10 hex)"; else bad "driven: without git the key still computes" "kng=$kng"; fi

[ "$fail" = 0 ] && echo "all checks passed" || { echo "FAILED"; exit 1; }
