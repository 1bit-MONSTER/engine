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
# release_check_firewall_test.sh - the release-check lemonade-port row (lemonade_port_verdict) on the ruleset the image's
# OWN firewall script writes (engine#3912), so the row's test follows os/v3/puppy/embed/etc/init.d/zz-onboard-ports.
#
# The v2026.50 hardware run failed the row on a correct firewall: Puppy's base ICMP chain
# (`-A icmp_packets -p icmp -m icmp --icmp-type 11 -j ACCEPT`) read as a blanket ACCEPT. That run saved no full
# `iptables -S`. So this test builds it: Puppy's base rc.firewall state (not in this tree - it comes with the base SFS;
# the part below is written by hand from the rule the issue quotes plus the DROP policy, lo and conntrack rules the row
# already treats as baseline), then zz-onboard-ports runs against a fake `iptables` that keeps the rule list and prints
# it the way `iptables -S` does. The script's /etc paths are pointed into the scratch dir, and the script runs with a
# PATH of only the fake and cat/grep (under `unshare -rn` where allowed), after a probe that the fake really runs - else
# the test SKIPS - so the host's own iptables is never reachable, even as root or with a noexec TMPDIR.
#
#   1. the generated listing carries the script's four private-range tcp/13305 rules and the base ICMP chain
#   2. the row PASSES it
#   3. the same listing plus a blanket `-j ACCEPT`, plus tcp/13305 from 0/0, plus a jump to an accept-all chain: FAIL
#   4. the row's call site still feeds it `iptables -S`
#   5. with the fake unrunnable (a noexec TMPDIR) the test SKIPs, and a decoy iptables on the caller's PATH never runs
#
# usage: release_check_firewall_test.sh <path-to-release-check.sh>
set -u
rc=${1:?usage: release_check_firewall_test.sh <path-to-release-check.sh>}
root=$(cd "$(dirname "$0")/.." && pwd)
zz=$root/os/v3/puppy/embed/etc/init.d/zz-onboard-ports
command -v python3 > /dev/null || { echo "release_check_firewall_test: skip (no python3)"; exit 77; }
t=$(mktemp -d) || exit 1
trap 'rm -rf "${t:?}"' EXIT
bad=0
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; bad=$((bad + 1)); fi; }

# a fake iptables: -C/-I/-A/-D on a rule, -N, -S [chain]; the rule normalised to iptables -S order
mkdir -p "$t/bin"
py=$(command -v python3)
{ printf '#!%s\n' "$py"; cat; } > "$t/bin/iptables" << 'PY'
import os, sys
state = os.environ["FAKE_IPT_STATE"]
lines = open(state).read().splitlines() if os.path.exists(state) else []
a = [x for x in sys.argv[1:] if x not in ("-w",)]
def norm(chain, spec):
    d = {}; i = 0
    while i < len(spec):
        k = spec[i]
        if k in ("-s", "-d"):
            v = spec[i + 1]; d[k] = v if "/" in v else v + "/32"; i += 2
        elif k in ("-p", "--dport", "-j", "-i"):
            d[k] = spec[i + 1]; i += 2
        elif k == "-m":
            i += 2
        else:
            sys.exit("fake iptables: unsupported " + k)
    out = ["-A", chain]
    for k in ("-s", "-d", "-i"):
        if k in d: out += [k, d[k]]
    if "-p" in d: out += ["-p", d["-p"], "-m", d["-p"]] if "--dport" in d else ["-p", d["-p"]]
    if "--dport" in d: out += ["--dport", d["--dport"]]
    out += ["-j", d["-j"]]
    return " ".join(out)
op = a[0]
if op == "-S":
    for l in lines:
        if len(a) == 1 or l.split()[1] == a[1]: print(l)
    sys.exit(0)
if op == "-N":
    lines.append("-N " + a[1])
else:
    chain = a[1]; spec = a[2:]
    if op == "-I" and spec and spec[0].isdigit(): spec = spec[1:]
    r = norm(chain, spec)
    if op == "-C": sys.exit(0 if r in lines else 1)
    if op == "-D":
        if r not in lines: sys.exit(1)
        lines.remove(r)
    elif op == "-A": lines.append(r)
    elif op == "-I":
        heads = [i for i, l in enumerate(lines) if l.startswith("-A ")]
        lines.insert(heads[0] if heads else len(lines), r)
open(state, "w").write("\n".join(lines) + "\n")
PY
chmod +x "$t/bin/iptables"
[ "${FIREWALL_TEST_NOEXEC:-0}" = 1 ] && chmod -x "$t/bin/iptables"   # the noexec-TMPDIR arm below: exec of the fake fails
export FAKE_IPT_STATE=$t/state
# SAFETY (engine#3913 review): the script must never reach the host's iptables. With a noexec TMPDIR the fake could
# not run and the script fell through to /usr/sbin/iptables, which wrote the 13305/5353/22 rules for real. So:
#   - the script runs with a PATH of ONLY the fake's dir and a dir of the two other commands it uses (cat, grep), and
#     the script names no iptables by absolute path;
#   - it runs under `unshare -rn` (a private network namespace) when this host allows it;
#   - the fake must answer a probe first, else the test SKIPS (77): it never runs the script without a working fake.
mkdir -p "$t/tools"
for c in cat grep; do ln -s "$(command -v "$c")" "$t/tools/$c" || exit 1; done
SAFE_PATH=$t/bin:$t/tools
if grep -v '^[[:space:]]*#' "$zz" | grep -qE '/(usr/)?s?bin/(ip6?tables|xtables)'; then
    echo "FAIL zz-onboard-ports runs iptables by absolute path: this test cannot keep it off the host"; exit 1
fi
ns=
if unshare -rn true 2> /dev/null; then ns="$(command -v unshare) -rn"; fi
# Puppy's base rc.firewall (hand-written, see above)
printf '%s\n' '-P INPUT DROP' '-P FORWARD DROP' '-P OUTPUT ACCEPT' '-N icmp_packets' \
    '-A INPUT -i lo -j ACCEPT' '-A INPUT -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT' \
    '-A INPUT -p icmp -j icmp_packets' \
    '-A icmp_packets -p icmp -m icmp --icmp-type 0 -j ACCEPT' '-A icmp_packets -p icmp -m icmp --icmp-type 3 -j ACCEPT' \
    '-A icmp_packets -p icmp -m icmp --icmp-type 11 -j ACCEPT' > "$FAKE_IPT_STATE"
if [ "$(PATH=$SAFE_PATH iptables -S 2> /dev/null | head -1)" != "-P INPUT DROP" ]; then
    echo "release_check_firewall_test: skip (the fake iptables in $t/bin does not run here - a noexec TMPDIR? - so the shipped script is not run)"
    exit 77
fi
# the shipped script, its /etc paths in the scratch dir
mkdir -p "$t/etc/1bit"
sed -e "s#/etc/hosts.allow#$t/etc/hosts.allow#g" -e "s#/etc/1bit/#$t/etc/1bit/#g" "$zz" > "$t/zz"
# (comments dropped first: the script's commentary quotes /etc paths it never writes)
left=$(sed 's/#.*//' "$t/zz" | sed "s#$t/etc/##g" | grep '/etc/')
[ -z "$left" ]; check $? "every /etc path the script writes is redirected into the scratch dir${left:+: $left}"
[ -z "$left" ] || exit 1
shbin=$(command -v sh)
PATH=$SAFE_PATH $ns "$shbin" "$t/zz" > "$t/zz.out" 2>&1
check $? "zz-onboard-ports runs against the fake iptables only (PATH=$SAFE_PATH${ns:+, $ns}): $(sed -n '$p' "$t/zz.out")"
rules=$(PATH=$SAFE_PATH iptables -S)
n=0; for s in 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 169.254.0.0/16; do
    printf '%s\n' "$rules" | grep -qx -- "-A INPUT -s $s -p tcp -m tcp --dport 13305 -j ACCEPT" && n=$((n + 1)); done
[ "$n" = 4 ] && printf '%s\n' "$rules" | grep -qx -- '-A icmp_packets -p icmp -m icmp --icmp-type 11 -j ACCEPT'
check $? "the generated listing has the script's 4 private-range tcp/13305 rules and the base ICMP chain"

eval "$(sed -n '/^lemonade_port_verdict() {/,/^}/p' "$rc")"
v=$(lemonade_port_verdict "$rules")
case $v in PASS*) r=0 ;; *) r=1 ;; esac; check $r "the row PASSES the shipped ruleset ($v)"
for extra in '-A INPUT -j ACCEPT' '-A INPUT -p tcp -m tcp --dport 13305 -j ACCEPT' \
             '-N allow_all
-A INPUT -j allow_all
-A allow_all -j ACCEPT'; do
    v=$(lemonade_port_verdict "$(printf '%s\n%s\n' "$rules" "$extra")")
    case $v in FAIL*) r=0 ;; *) r=1 ;; esac; check $r "and FAILS it plus $(printf '%s' "$extra" | tr '\n' ';') (${v%% (*})"
done
grep -q 'LP=$(lemonade_port_verdict "$(iptables -S 2> /dev/null)")' "$rc"
check $? "the row's call site feeds lemonade_port_verdict the whole iptables -S"
# the noexec arm: this test again, its fake made unrunnable (what a noexec TMPDIR does), with a decoy `iptables` first
# on the caller's PATH standing in for the host's. It must SKIP and the decoy must never run.
if [ "${FIREWALL_TEST_NOEXEC:-0}" != 1 ]; then
    mkdir -p "$t/decoy"
    printf '#!/bin/sh\necho "$*" >> "%s/decoy.log"\nexit 1\n' "$t" > "$t/decoy/iptables"; chmod +x "$t/decoy/iptables"
    FIREWALL_TEST_NOEXEC=1 PATH=$t/decoy:$PATH bash "$0" "$rc" > "$t/noexec.out" 2>&1; nrc=$?
    [ "$nrc" = 77 ] && [ ! -e "$t/decoy.log" ]
    check $? "with the fake unrunnable (noexec TMPDIR) the test SKIPs (rc $nrc) and no iptables outside the scratch dir runs$( [ -e "$t/decoy.log" ] && printf ': the decoy ran: %s' "$(head -1 "$t/decoy.log")")"
fi
[ "$bad" = 0 ] && echo "release_check_firewall_test: all passed" || echo "release_check_firewall_test: $bad FAILED"
exit $((bad > 0))
