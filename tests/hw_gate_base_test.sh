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
# BACKLOG 12-14 hw-gate: a labelled/re-run gate on a PR uses the PR's test merge from its last push, so main's later
# gate fixes are absent until the branch is rebased - and nothing in the log said which base the verdict came from.
# The gate now prints its base sha (HEAD^1 of the PR merge) and warns when scripts/hw-gate.sh is not the base's copy.
# --base-line drives the same function with no device, no ticket and a throwaway git repo.
set -u

here=$(cd "$(dirname "$0")" && pwd)
gate=$here/../scripts/hw-gate.sh
T=$(mktemp -d "${TMPDIR:-/tmp}/hw-gate-base.XXXXXX") || exit 1
trap 'rm -rf "$T"' EXIT
fails=0
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1"; fails=$((fails + 1)); }
base_line() { bash "$gate" --base-line "$1"; }
g() { git -C "$T/repo" -c user.name=test -c user.email=test@example.invalid -c commit.gpgsign=false "$@"; }
mkdir -p "$T/repo/scripts"
printf 'a\n' > "$T/repo/scripts/hw-gate.sh"
printf 'x\n' > "$T/repo/other.txt"
g init -q -b main
g add -A && g commit -qm base
g branch base0

# 1. a PR merge whose branch changes a file other than the gate script: the base sha is HEAD^1, no warning
g checkout -q -b pr
printf 'y\n' > "$T/repo/other.txt"
g commit -qam pr
g checkout -q main
g merge -q --no-ff -m merge pr
out=$(base_line "$T/repo")
short=$(g rev-parse --short 'HEAD^1')
case $out in "base: $short (HEAD^1 of the PR merge)"*) ok "the PR merge's base sha is HEAD^1" ;; *) bad "base sha (got: $out)" ;; esac
case $out in *::warning::*) bad "no warning when the branch leaves scripts/hw-gate.sh alone (got: $out)" ;; *) ok "no warning when the branch leaves scripts/hw-gate.sh alone" ;; esac

# 2. the branch edits scripts/hw-gate.sh: the run is the branch script, and the warning says so
g checkout -q -b pr2 base0
printf 'b\n' > "$T/repo/scripts/hw-gate.sh"
g add -A && g commit -qm script
g checkout -q main
g merge -q --no-ff -m merge2 pr2
out=$(base_line "$T/repo")
short=$(g rev-parse --short 'HEAD^1')
case $out in *"::warning::scripts/hw-gate.sh differs from base $short's copy"*) ok "a modified gate script warns, naming the base" ;; *) bad "modified script warning (got: $out)" ;; esac

# 3. a dispatch / plain ref: no merge commit, so no PR base - said so rather than guessed
g checkout -q --detach base0
out=$(base_line "$T/repo")
short=$(g rev-parse --short HEAD)
case $out in "base: none (HEAD $short is not a merge commit"*) ok "no merge commit: base said as none" ;; *) bad "non-merge HEAD (got: $out)" ;; esac

# 4. the checkout carries the base branch ref and it has moved past the merge's base with a gate fix: warning
g checkout -q main
g branch -f origin_main_later HEAD
printf 'fixed\n' > "$T/repo/scripts/hw-gate.sh"
g add -A && g commit -qm fix
g update-ref refs/remotes/origin/main HEAD
g checkout -q --detach main~1
HW_GATE_BASE_REF=origin/main bash "$gate" --base-line "$T/repo" > "$T/out4"
out=$(cat "$T/out4")
short=$(g rev-parse --short refs/remotes/origin/main)
case $out in *"::warning::scripts/hw-gate.sh differs from origin/main ($short): main's later gate fixes are absent until the PR is rebased"*) ok "main moved past the merge base: the stale base is named" ;; *) bad "stale-base warning (got: $out)" ;; esac

# 5. the script the gate actually runs calls gate_base_lines in its startup note (text-level, the row wiring)
grep -q 'gate_base_lines "\$ROOT"' "$gate" && ok "the gate's startup note prints the base line" || bad "the startup note does not print the base line"

# 6. a depth-1 checkout (what the hw_gate job gets: actions/checkout has fetch-depth unset): rev-list is one word
#    even for the merge commit, so the base sha comes from the API (BACKLOG 12-15 line 225) and the base's copy of
#    the gate script is compared through the API as well. Stub gh answers commits/<head> and contents/<ref>.
g2() { git -C "$T/repo2" -c user.name=test -c user.email=test@example.invalid -c commit.gpgsign=false "$@"; }
mkdir -p "$T/repo2/scripts"
printf 'a\n' > "$T/repo2/scripts/hw-gate.sh"
g2 init -q -b main
g2 add -A && g2 commit -qm base
g2 checkout -q -b pr
printf 'b\n' > "$T/repo2/scripts/hw-gate.sh"
g2 add -A && g2 commit -qm script
g2 checkout -q main
g2 merge -q --no-ff -m merge pr
base2=$(g2 rev-parse HEAD^1)
head2=$(g2 rev-parse HEAD)
g2 branch merge-ref HEAD
git clone -q --depth 1 --branch merge-ref "file://$T/repo2" "$T/shallow"
if [ "$(git -C "$T/shallow" rev-parse --is-shallow-repository)" = true ] &&
   [ "$(git -C "$T/shallow" rev-list --parents -n 1 HEAD | wc -w)" = 1 ]; then
  ok "(precondition) the depth-1 clone is shallow with a one-word rev-list"
else
  bad "(precondition) the depth-1 clone is shallow with a one-word rev-list"
fi
mkdir -p "$T/bin"
b64=$(printf 'a\n' | base64)
printf '#!/bin/sh\ncase "$2" in\n  */commits/%s) echo "%s %s" ;;\n  */contents/scripts/hw-gate.sh?ref=%s) echo "%s" ;;\n  *) exit 1 ;;\nesac\n' \
  "$head2" "$base2" "$head2" "$base2" "$b64" > "$T/bin/gh"
chmod +x "$T/bin/gh"
short2=${base2:0:7}
out=$(PATH="$T/bin:$PATH" GITHUB_REPOSITORY=o/r bash "$gate" --base-line "$T/shallow")
case $out in "base: $short2 (first parent of the PR merge, from the API"*) ok "shallow: the base sha is read from the API" ;; *) bad "shallow base sha (got: $out)" ;; esac
case $out in *"::warning::scripts/hw-gate.sh differs from base $short2's copy"*) ok "shallow: a branch script that differs from the base's copy warns, naming the base" ;; *) bad "shallow differs warning (got: $out)" ;; esac

# 7. shallow checkout whose script equals the base's copy: no warning
cp -r "$T/shallow" "$T/shallow2"
printf 'a\n' > "$T/shallow2/scripts/hw-gate.sh"
out=$(PATH="$T/bin:$PATH" GITHUB_REPOSITORY=o/r bash "$gate" --base-line "$T/shallow2")
case $out in *::warning::*) bad "shallow: no warning when the script equals the base's copy (got: $out)" ;; *) ok "shallow: no warning when the script equals the base's copy" ;; esac

# 8. shallow checkout and the API gives nothing: says so (shallow, not "not a merge commit") and exits 0
mkdir -p "$T/bin2"
printf '#!/bin/sh\nexit 1\n' > "$T/bin2/gh"
chmod +x "$T/bin2/gh"
out=$(PATH="$T/bin2:$PATH" GITHUB_REPOSITORY=o/r bash "$gate" --base-line "$T/shallow")
case $out in "base: none (shallow checkout: HEAD "*) ok "shallow: an API failure says shallow, not 'not a merge commit'" ;; *) bad "shallow API failure (got: $out)" ;; esac
out=$(PATH="$T/bin2:$PATH" GITHUB_REPOSITORY=o/r bash "$gate" --base-line "$T/shallow"); rc=$?
[ "$rc" = 0 ] && ok "shallow: an API failure still exits 0" || bad "shallow API failure rc=$rc"

# 9. the gate step carries GH_TOKEN (the API read above has no token otherwise)
python3 - "$here/../.github/workflows/hw-gate.yml" <<'PY' && ok "the HRX hardware gate step passes GH_TOKEN" || bad "the gate step has no GH_TOKEN"
import re, sys
t = open(sys.argv[1]).read()
m = re.search(r"- name: HRX hardware gate\n(?:.*\n)*?\s+run: ", t)
sys.exit(0 if m and re.search(r"GH_TOKEN: \$\{\{ github\.token \}\}", m.group(0)) else 1)
PY

[ "$fails" = 0 ] || { echo "$fails FAIL"; exit 1; }
echo ok
