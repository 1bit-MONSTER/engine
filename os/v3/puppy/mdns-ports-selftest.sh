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
# mdns-ports-selftest.sh [script] - the self-check for zz-onboard-ports' inbound rules, with a stub `iptables`.
#
# No root, no real ruleset, no device: the stub keeps a rule table in a file and answers `-C` from it, so this
# asserts what the shipped script actually issues. The mDNS block is the kind of code that fails silently (a rule
# with the wrong source, or one re-added on every boot), so it gets a check that runs anywhere:
#
#   * one insert per LAN range, four of them, with the four sources the file intends;
#   * one outbound insert to the mDNS group (224.0.0.251), which is intent rather than a fix: the shipped
#     rc.firewall already accepts all output, so this rule cannot change the verdict - it is asserted here so
#     nobody re-adds it per boot or drops it by accident;
#   * a second run against the same ruleset inserts nothing (`-C` first, which is what keeps a re-run a no-op);
#   * ssh (tcp/22) is still opened, and Lemonade (tcp/13305) to the three private ranges + link-local only: no any-source 13305 rule
#     is left, and one a previous run added is deleted (5 Dec).
#
# The measured behaviour on a booted image (`vm-check`'s `U3 mdns rule` row, and the counter test in #1016's body)
# is what proves the appliance accepts the packet; this proves the script's own shape.
set -u
prog=${0##*/}
here=$(cd "$(dirname "$0")" && pwd)
script=${1:-$here/embed/etc/init.d/zz-onboard-ports}
[ -f "$script" ] || { echo "$prog: no $script" >&2; exit 2; }

work=$(mktemp -d "${TMPDIR:-/tmp}/mdns-ports.XXXXXX") || exit 2
trap 'rm -rf "$work"' EXIT INT TERM
mkdir -p "$work/bin"
export CALLS="$work/calls" STATE="$work/state"
: > "$CALLS"; : > "$STATE"

cat > "$work/bin/iptables" <<'STUB'
#!/bin/sh
# the rule's identity is "<chain> <spec...>", so `-I INPUT 1 <spec>` and `-C INPUT <spec>` compare directly
echo "$*" >> "$CALLS"
cmd=$1; shift
chain=$1; shift
case $cmd in
  -C) grep -qxF "$chain $*" "$STATE" 2>/dev/null && exit 0; exit 1 ;;
  -I) shift; echo "$chain $*" >> "$STATE"; exit 0 ;;
  -D) grep -qxF "$chain $*" "$STATE" 2>/dev/null || exit 1
      grep -vxF "$chain $*" "$STATE" > "$STATE.n"; mv "$STATE.n" "$STATE"; exit 0 ;;
  -S) sed 's/^/-A /' "$STATE"; exit 0 ;;
  *)  exit 0 ;;
esac
STUB
chmod +x "$work/bin/iptables"
echo "INPUT -p tcp --dport 13305 -j ACCEPT" >> "$STATE"   # what an older script left: an any-source Lemonade rule
PATH="$work/bin:$PATH" sh "$script" > "$work/run1.log" 2>&1
i1=$(grep -c -- '^-I ' "$CALLS")
c1=$(grep -c -- '-dport 5353' "$CALLS")
in1=$(grep -c -- '^-I INPUT 1 -p udp --dport 5353 ' "$CALLS")
out1=$(grep -c -- '^-I OUTPUT 1 -p udp --dport 5353 ' "$CALLS")
PATH="$work/bin:$PATH" sh "$script" > "$work/run2.log" 2>&1
i2=$(grep -c -- '^-I ' "$CALLS")
in2=$(grep -c -- '^-I INPUT 1 -p udp --dport 5353 ' "$CALLS")
out2=$(grep -c -- '^-I OUTPUT 1 -p udp --dport 5353 ' "$CALLS")
c2=$(grep -c -- '-dport 5353' "$CALLS")

u2=$((in2 + out2))

echo "run 1: $i1 insert(s): $in1 inbound udp/5353, $out1 outbound, $c1 udp/5353 command(s)"
echo "run 2 (same ruleset): $((i2 - i1)) insert(s), $((c2 - c1)) udp/5353 command(s) - all -C, none -I"
fail=
[ "$i1" -ge 10 ] || fail="$fail first-run-inserts=$i1(expected 10: ssh, four tcp/13305, four inbound udp/5353, one outbound)"
[ "$in1" -eq 4 ] || fail="$fail inbound-udp5353-inserts=$in1(expected 4)"
[ "$out1" -eq 1 ] || fail="$fail outbound-udp5353-inserts=$out1(expected 1 to 224.0.0.251)"
[ "$u2" -eq $((in1 + out1)) ] || fail="$fail re-run-inserted-udp5353=$u2(not idempotent)"
[ "$((c2 - c1))" -eq 5 ] || fail="$fail re-run-udp5353-commands=$((c2 - c1))(expected 5 -C and no -I)"
for src in 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 169.254.0.0/16; do
    grep -qxF "INPUT -p udp --dport 5353 -s $src -j ACCEPT" "$STATE" || fail="$fail missing-rule-$src"
done
grep -qxF "OUTPUT -p udp --dport 5353 -d 224.0.0.251 -j ACCEPT" "$STATE" || fail="$fail missing-outbound-group-rule"
grep -qxF "INPUT -p tcp --dport 22 -j ACCEPT" "$STATE" || fail="$fail missing-ssh-rule"
grep -qxF "INPUT -p tcp --dport 13305 -j ACCEPT" "$STATE" && fail="$fail any-source-13305-rule-left"
for src in 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 169.254.0.0/16; do
    [ "$(grep -cxF "INPUT -p tcp --dport 13305 -s $src -j ACCEPT" "$STATE")" = 1 ] || fail="$fail lemonade-rule-$src-not-once"
done
[ "$(grep -c -- '--dport 13305' "$STATE")" = 4 ] || fail="$fail lemonade-rules=$(grep -c -- '--dport 13305' "$STATE")(expected 4)"
if [ -n "$fail" ]; then
    echo "RESULT: FAIL -$fail"
    exit 1
fi
echo "RESULT: PASS (tcp/13305 to the three private ranges + link-local only, the old any-source rule removed; four inbound udp/5353 rules, one outbound to the mDNS group, inserted once each; the re-run inserts nothing)"
