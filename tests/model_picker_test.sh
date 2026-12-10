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
# engine#3868: the console's model picker, on a CPU with a fake model list and a fake free space. No model, no
# partition, no dialog and no network - what is measured is the arithmetic a person's choice goes through: what a
# size reads like, what the licence says, what has passed the gate, what fits in the room left, and what the plan
# file holds when the choice is accepted (and that nothing is written when it is not).
#
# The menu is a POSIX sh script; --run 4 is its non-interactive Models screen, and every path it reads is an
# environment override, so a fake list costs nothing but a temporary directory.
set -u
here=$(cd "$(dirname "$0")" && pwd)
menu="$here/../os/v3/puppy/embed/usr/local/bin/1bit-console-menu"
[ -f "$menu" ] || { echo "model_picker_test: FAIL: no $menu"; exit 1; }

work=$(mktemp -d "${TMPDIR:-/tmp}/1bit-model-picker.XXXXXX") || exit 1
trap 'rm -rf "$work"' EXIT
fails=0
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1"; fails=$((fails + 1)); }
check() {   # what, got, want
    if [ "$2" = "$3" ]; then ok "$1"; else bad "$1"; printf '       got:  %s\n       want: %s\n' "$2" "$3"; fi
}
has() {     # what, haystack, needle
    case $2 in *"$3"*) ok "$1" ;; *) bad "$1"; printf '       missing: %s\n' "$3" ;; esac
}
lacks() {
    case $2 in *"$3"*) bad "$1"; printf '       present: %s\n' "$3" ;; *) ok "$1" ;; esac
}

# The list the picker writes at build time, with the three shapes that matter: a card that passed the gate, an
# untested community card, and an entry whose publisher states no licence at all. The last two are untested on
# purpose: the default set must stay exactly what it was, so a row added for a provenance arm cannot drift it. Every id is `org/name` and its name
# is only the last part, which is the point of engine#3868 part 2: the plan holds the id, never the file name.
cat > "$work/list.tsv" <<'TSV'
# id	name	bytes	licence	link	gate	accept
1bit-MONSTER/a-big-loom	a-big-loom	21474836480	card mit / weights apache-2.0	https://example.invalid/a-big	gate-pass	-
loom-fun/b-small-loom	b-small-loom	1073741824	card mit	-	untested	-
1bit-MONSTER/c-nolic-loom	c-nolic-loom	52428800	not stated by the publisher	https://example.invalid/c-nolic	gate-pass	weights licence gemma is not in PERMISSIVE
loom-fun/d-room-loom	d-room-loom	734003200	card mit	-	untested	-
loom-fun/c-other-loom	c-other-loom	1048576	card mit	-	untested	-
loom-fun/e-blank-loom	e-blank-loom	1048576	card mit	-	untested	-
TSV
mkdir -p "$work/models"

m() {   # run the Models screen non-interactively, with this list, this room and this plan path
    ONEBIT_MODEL_PICKER="${picker:-$work/list.tsv}" ONEBIT_MODELS_DIR="$work/models" ONEBIT_MODEL_PLAN="$work/plan.txt" \
        ONEBIT_MODEL_GET="${get:-/usr/local/bin/1bit-model-get}" \
        ONEBIT_MODELS_VERIFY="${verify:-/usr/local/bin/1bit-models-verify}" ONEBIT_PICK_VERIFY="${pverify:-}" \
        ONEBIT_PICK_AVAIL_MB="${avail:-4000}" ONEBIT_PICK_FETCH="${fetch:-}" ONEBIT_PICK_ONLINE="${online:-}" \
        STUB_LOG="${stub_log:-}" PATH="${ipbin:+$ipbin:}$PATH" sh "$menu" --run 4 "$@" 2>&1
}

# --- what a person reads -------------------------------------------------------------------------------------------
out=$(m)
has "a size reads in GB" "$out" "1bit-MONSTER/a-big-loom"
has "the row is the registry id, not the file name" "$(printf '%s\n' "$out" | grep '20.0 GB')" "1bit-MONSTER/a-big-loom"
case $out in *"20.0 GB"*) ok "20 GiB is written 20.0 GB, in the same unit as the plan's MB" ;; *) bad "20 GiB is written 20.0 GB" ;; esac
case $out in *"50 MB"*) ok "50 MiB is written 50 MB" ;; *) bad "50 MiB is written 50 MB" ;; esac
has "a licence with both terms is shown" "$out" "card mit / weights apache-2.0"
has "an entry whose publisher states no licence says so" "$out" "not stated by the publisher"
case $out in *"a-big-loom  "*) : ;; esac
has "the gate's verdict travels with the row" "$out" "untested"
has "the room left is measured against the models directory" "$out" "room: 4000 MB free on $work/models, reserving 512 MB"
has "the Models screen still reports what it listed" "$out" "models-listed"

# --- what this stick already carries -------------------------------------------------------------------------------
# The record is JSON and the menu has no parser, so the tool that writes it is asked for one line per model: bucket,
# origin, and how it got here. A bucket on the stick that the record does not name is UNRECORDED - the image may have
# carried it, or it went on before the record existed, and the record cannot tell those apart, so the row must not claim
# `shipped`. One the image shipped says so; one a fetch put here was fetched.
mkdir -p "$work/models/a-big-loom" "$work/models/b-small-loom" "$work/models/c-other-loom" \
    "$work/models/d-room-loom" "$work/models/e-blank-loom"
cat > "$work/record-stub" <<'STUB'
#!/bin/sh
printf 'b-small-loom\thub loom-fun/b-small-loom@r1\tfetched\n'
printf 'c-other-loom\trelease@r9\tfetched\n'
printf 'e-blank-loom\t\tfetched\n'
printf 'd-room-loom\trelease\tshipped\n'
STUB
chmod +x "$work/record-stub"
out=$(get="$work/record-stub" m)
has "a bucket the record does not name reads as unrecorded" "$out" "a-big-loom"
case $out in
    *"a-big-loom"*"(unrecorded)"*) ok "and the row says so" ;;
    *) bad "and the row says so"; printf '       got: %s\n' "$(printf '%s\n' "$out" | grep a-big-loom)" ;;
esac
case $out in
    *"b-small-loom"*"(fetched hub loom-fun/b-small-loom@r1)"*) ok "a bucket the record names reads as fetched, from where" ;;
    *) bad "a bucket the record names reads as fetched, from where"; printf '       got: %s\n' "$(printf '%s\n' "$out" | grep b-small-loom)" ;;
esac
# A fetch of the release's own files has the release for an origin: the row says that, not "hub ..." - the phrase is the
# record's, so the picker cannot disagree with `1bit-model-get --record` about where a model came from.
case $out in
    *"c-other-loom"*"(fetched release@r9)"*) ok "a fetch of the release's own bytes reads as fetched from the release" ;;
    *) bad "a fetch of the release's own bytes reads as fetched from the release"; printf '       got: %s\n' \
        "$(printf '%s\n' "$out" | grep c-other-loom)" ;;
esac
# An origin the record left empty does not become "fetched from nothing", and it is not filled in from the disk either.
case $out in
    *"e-blank-loom"*"(fetched)"*) ok "an entry with no origin still reads as fetched" ;;
    *) bad "an entry with no origin still reads as fetched"; printf '       got: %s\n' \
        "$(printf '%s\n' "$out" | grep e-blank-loom)" ;;
esac
case $out in
    *"d-room-loom"*"(shipped)"*) ok "a model the record says the image shipped reads as shipped" ;;
    *) bad "a model the record says the image shipped reads as shipped"; printf '       got: %s\n' \
        "$(printf '%s\n' "$out" | grep d-room-loom)" ;;
esac
# A tool that does not answer is not an empty record: no state, rather than every bucket "unrecorded" by default.
cat > "$work/record-fail" <<'FAIL'
#!/bin/sh
exit 1
FAIL
chmod +x "$work/record-fail"
out=$(get="$work/record-fail" m)
_row=$(printf '%s\n' "$out" | grep 'a-big-loom')
case $_row in
    *"("*) bad "a tool that does not answer produces no state at all" ;;
    *) ok "a tool that does not answer produces no state at all" ;;
esac
out=$(get="$work/record-stub" m)
_row=$(printf '%s\n' "$out" | grep '^ *1bit-MONSTER/c-nolic-loom')
case $_row in
    *"("*) bad "a model that is not on the stick carries no state" ;;
    *) ok "a model that is not on the stick carries no state" ;;
esac
rm -rf "$work/models/a-big-loom" "$work/models/b-small-loom"

# --- a selection that fits -----------------------------------------------------------------------------------------
avail=4000
m > /dev/null   # through m() without a selection first: the default must not write
[ ! -e "$work/plan.txt" ] && ok "the default plan is not written without being chosen" || bad "the default plan is not written without being chosen"
out=$(ONEBIT_PICK_SELECT="loom-fun/b-small-loom 1bit-MONSTER/c-nolic-loom" m)
has "a selection that fits says so" "$out" "selection: fits"
has "the total counts the models and the ones without a passing gate" "$out" "total: 2 model(s), 1074 MB, 1 without a passing gate"
[ ! -e "$work/plan.txt" ] && ok "reading a selection writes no plan" || bad "reading a selection writes no plan"

out=$(ONEBIT_PICK_WRITE=1 ONEBIT_PICK_SELECT="loom-fun/b-small-loom 1bit-MONSTER/c-nolic-loom" m)
has "a written plan says where it went" "$out" "wrote: $work/plan.txt"
check "the plan holds one header and one line per model, keyed by registry id" "$(cat "$work/plan.txt")" \
    "# models chosen on this machine: one line per model, registry id and MB separated by a TAB
loom-fun/b-small-loom	1024
1bit-MONSTER/c-nolic-loom	50"
rm -f "$work/plan.txt"

# --- a selection that does not fit ---------------------------------------------------------------------------------
avail=2000
out=$(ONEBIT_PICK_WRITE=1 ONEBIT_PICK_SELECT="1bit-MONSTER/a-big-loom" m)
has "a selection bigger than the room says so" "$out" "selection: does not fit"
has "and says by how much" "$out" "does not fit: short by 18992 MB"
[ ! -e "$work/plan.txt" ] && ok "a refused selection writes nothing" || bad "a refused selection writes nothing"

avail=4000
out=$(ONEBIT_PICK_WRITE=1 ONEBIT_PICK_SELECT="1bit-MONSTER/a-big-loom nope-not-a-model" m)
has "an unknown id is named as unknown" "$out" "nope-not-a-model  (not in this release's model list)"
has "and is not counted as a model" "$out" "total: 1 model(s), 20480 MB, 0 without a passing gate"
has "nor written into a plan" "$out" "selection: does not fit"
[ ! -e "$work/plan.txt" ] && ok "an unknown id writes nothing" || bad "an unknown id writes nothing"

# a name is not an identity (engine#3868 part 2): `b-small-loom` is a name in the list above, and choosing by it must
# install nothing rather than whichever entry happens to carry that name. It is named as unknown, counted as no model,
# and the plan it leaves behind holds the header only - which the build then refuses (see models_plan_check below).
out=$(ONEBIT_PICK_WRITE=1 ONEBIT_PICK_SELECT="b-small-loom" m)
has "a file name is not an id: the row it is not" "$out" "b-small-loom  (not in this release's model list)"
has "and it is counted as no model at all" "$out" "total: 0 model(s), 0 MB"
check "the plan a name alone writes holds no model" "$(grep -vc '^#' "$work/plan.txt")" "0"
check "which models_plan_check refuses" \
    "$(. "$here/../os/v3/puppy/models-plan-check.sh"; models_plan_check "$work/plan.txt" "$work/models" 8192 2>&1)" \
    "the model plan names no model"
rm -f "$work/plan.txt"

# --- the default plan: gated entries only, and only what fits ------------------------------------------------------
avail=4000
out=$(m)
has "the default names the gated entries that fit" "$out" "default (gated entries that fit): 1bit-MONSTER/c-nolic-loom"
case $out in *"default (gated entries that fit)"*b-small-loom*) bad "an untested card is not a default" ;; *) ok "an untested card is not a default" ;; esac
avail=100
out=$(m)
has "when nothing gated fits, the default says so" "$out" "default (gated entries that fit): none fits in the room left"

# --- no list at all ------------------------------------------------------------------------------------------------
out=$(picker="$work/absent.tsv" m)
has "a release with no model list says so instead of inventing one" "$out" "available in this release: no model list"
has "and names the file it looked for" "$out" "absent.tsv is missing"
has "and the screen still ends where it began" "$out" "models-listed"

# --- the same plan, checked by the build ----------------------------------------------------------------------------
# mkimage refuses a plan it cannot honour before it packs anything; the check lives in models-plan-check.sh, which
# this test sources, so the row below and the refusal a build prints are the same code.
. "$here/../os/v3/puppy/models-plan-check.sh"
staged=$work/staged; mkdir -p "$staged/b-small-loom" "$staged/c-nolic-loom"
: > "$staged/plain.gguf"
plan=$work/plan2.txt
printf 'loom-fun/b-small-loom\t1024\n1bit-MONSTER/c-nolic-loom\t50\n' > "$plan"
check "a plan keyed by registry id is accepted against a tree staged by name" "$(models_plan_check "$plan" "$staged" 8192 2>&1)" "2 model(s), 1074 MB of 8192 MB"
printf 'loom-fun/b-small-loom\t1024\n1bit-NOBODY/plain\t7\n' > "$plan"
check "an id is matched by its last component, a .gguf included" "$(models_plan_check "$plan" "$staged" 8192 2>&1)" "2 model(s), 1031 MB of 8192 MB"
printf '1bit-MONSTER/a-big-loom\t1024\nloom-fun/b-small-loom\t1024\n' > "$plan"
check "a plan naming a model the build did not stage is refused by id" \
    "$(models_plan_check "$plan" "$staged" 8192 2>&1)" \
    "the model plan names 1bit-MONSTER/a-big-loom, which MODELS did not carry"
printf 'loom-fun/b-small-loom\t4096\n1bit-MONSTER/c-nolic-loom\t8192\n' > "$plan"
check "a plan bigger than the partition is refused by bytes" \
    "$(models_plan_check "$plan" "$staged" 8192 2>&1)" \
    "the model plan needs 12288 MB and the data partition is 8192 MB (short by 4096 MB; raise data-mb)"
printf 'loom-fun/b-small-loom\t4097\n1bit-MONSTER/c-nolic-loom\t4096\n' > "$plan"
case $(models_plan_check "$plan" "$staged" 8192 2>&1) in
    *"short by 1 MB"*) ok "a plan that overflows the partition names the shortfall" ;;
    *) bad "a plan that overflows the partition names the shortfall" ;;
esac
printf 'loom-fun/b-small-loom\t1024\n' > "$plan"
[ "$(models_plan_check "$plan" "$staged" 8192 2>&1)" = "1 model(s), 1024 MB of 8192 MB" ] && ok "the boundary (exactly the partition) is accepted" || bad "the boundary (exactly the partition) is accepted"
printf '# header only\n' > "$plan"
check "a plan naming no model is refused" "$(models_plan_check "$plan" "$staged" 8192 2>&1)" "the model plan names no model"
printf 'loom-fun/b-small-loom\t\n' > "$plan"
check "a plan line with no MB is refused" "$(models_plan_check "$plan" "$staged" 8192 2>&1)" "the model plan's line for loom-fun/b-small-loom carries no MB"
rm -f "$plan"
check "a missing plan is refused" "$(models_plan_check "$plan" "$staged" 8192 2>&1)" "MODELS_PLAN=$plan is missing or empty"
# and the plan the picker itself writes, id-keyed, is one the build accepts
avail=4000
out=$(ONEBIT_PICK_WRITE=1 ONEBIT_PICK_SELECT="loom-fun/b-small-loom 1bit-MONSTER/c-nolic-loom" m)
has "the picker wrote its plan" "$out" "wrote: $work/plan.txt"
check "the plan the picker writes is one the build accepts" "$(models_plan_check "$work/plan.txt" "$staged" 8192 2>&1)" "2 model(s), 1074 MB of 8192 MB"

# --- the fetch, and the one thing that must not happen offline (engine#3868 acceptance 4) ----------------------------------
# A person's machine with no wire must be told WHICH models need the network, and the plan must survive it: the repair
# is to plug the cable in and run the same entry again. The stub stands in for 1bit-model-get and records its arguments,
# so "the tool never ran" is something this test can see rather than infer.
plan="$work/plan.txt"
cat > "$work/get-stub" << 'STUB'
#!/bin/sh
# every invocation is appended, because the picker legitimately asks the tool for the per-stick record (--record) before
# it ever thinks about fetching: what this file measures is which of those two things happened
printf '%s\n' "$*" >> "$STUB_LOG"
echo "1bit-model-get: would fetch $*"
STUB
chmod +x "$work/get-stub"
cat > "$work/get-refuse" << 'STUB'
#!/bin/sh
echo "1bit-model-get: refused loom-fun/b-small-loom: sha256 mismatch (want 11, got 22)" >&2
exit 3
STUB
chmod +x "$work/get-refuse"
avail=4000
out=$(ONEBIT_PICK_WRITE=1 ONEBIT_PICK_SELECT="loom-fun/b-small-loom 1bit-MONSTER/c-nolic-loom" m)
chosen=$(cat "$plan")

# no plan at all: that is the refusal, offline or not (the fetch never gets as far as the wire)
rm -f "$plan"
out=$(online=0 fetch=1 get="$work/get-stub" m)
has "a fetch with no plan says so" "$out" "no plan at $plan"
has "a fetch with no plan is not installed" "$out" "fetch: not installed"

# offline, with a plan: every model is NAMED, nothing is fetched, and the plan is exactly what the picker wrote
printf '%s\n' "$chosen" > "$plan"
rm -f "$work/get.args"
out=$(online=0 fetch=1 get="$work/get-stub" stub_log="$work/get.args" m)
has "with no network the fetch says what it needs" "$out" "needs network: "
has "and names the first model it cannot fetch" "$out" "loom-fun/b-small-loom"
has "and the second" "$out" "1bit-MONSTER/c-nolic-loom"
has "and says nothing was fetched" "$out" "- nothing was fetched."
has "and points at the menu that fixes it" "$out" "Network (menu 3)"
has "and says ROUTE, not address (pi-npuload, #4095)" "$out" "No route to the network from this machine."
has "an offline fetch reports not installed" "$out" "fetch: not installed"
check "an offline fetch asks the tool for the record and nothing else" "$(cat "$work/get.args" 2>/dev/null)" "--record"
check "an offline fetch leaves the plan exactly as it was" "$(cat "$plan")" "$chosen"

# online: the same plan, the same function, the tool runs once with the ids as words, and the report is the log's
rm -f "$work/get.args"
out=$(online=1 fetch=1 get="$work/get-stub" stub_log="$work/get.args" m)
has "an online fetch installs" "$out" "fetch: installed"
has "and says every file was verified" "$out" "installed: every file verified"
check "the record is read, then the models are handed over as words, in plan order" \
    "$(cat "$work/get.args" 2>/dev/null)" "--record
loom-fun/b-small-loom 1bit-MONSTER/c-nolic-loom"

# the probe itself, with no override: `pick_online` asks for a ROUTE, so an `ip` that has no v4 route but a v6 one must
# count as online (a v6-only machine is not offline), and one with neither must count as offline. `ip` is a stub on PATH,
# which is the only way to say "this machine's routing table" without owning the runner's network.
mkdir -p "$work/bin-v6only" "$work/bin-noroute"
cat > "$work/bin-v6only/ip" << 'STUB'
#!/bin/sh
case $1 in -6) exit 0 ;; *) exit 2 ;; esac
STUB
cat > "$work/bin-noroute/ip" << 'STUB'
#!/bin/sh
exit 2
STUB
chmod +x "$work/bin-v6only/ip" "$work/bin-noroute/ip"
printf '%s\n' "$chosen" > "$plan"
rm -f "$work/get.args"
out=$(fetch=1 get="$work/get-stub" stub_log="$work/get.args" ipbin="$work/bin-v6only" m)
has "a v6-only route counts as online" "$out" "fetch: installed"
[ -s "$work/get.args" ] && ok "and the fetch runs with no v4 route at all" || bad "and the fetch runs with no v4 route at all"
rm -f "$work/get.args"
out=$(fetch=1 get="$work/get-stub" stub_log="$work/get.args" ipbin="$work/bin-noroute" m)
has "no route at all reads as offline, from the probe itself" "$out" "needs network: "
check "and nothing is handed to the fetch (the record read is all it sees)" "$(cat "$work/get.args" 2>/dev/null)" "--record"

# a refusal from the tool is reported as one, with the tool's own line kept (a file that failed its sha256 is named)
out=$(online=1 fetch=1 get="$work/get-refuse" m)
has "a refused file makes the fetch fail" "$out" "fetch: not installed"
has "and the tool's reason survives" "$out" "sha256 mismatch (want 11, got 22)"

# engine#3868 acceptance 5, second half: the console NEVER accepts a licence for a person. NONINT (--run 4) hands the
# ids to the tool, the tool refuses with the registry's own sentence, and the console reports that refusal - there is no
# `--accept-licence` among the arguments the stub is given, which is the only thing here that would mean a machine
# accepted terms nobody was asked about. Accepting lives in the interactive path only, and the store it writes is the
# tool's own arms (model_get_test 22-25).
cat > "$work/get-lic-refuse" << 'STUB'
#!/bin/sh
printf '%s\n' "$*" >> "$STUB_LOG"
echo "1bit-model-get: REFUSED 1bit-MONSTER/c-nolic-loom: weights licence gemma is not in PERMISSIVE, and this machine has no acceptance for it" >&2
echo "1bit-model-get:    accept:  1bit-model-get --accept-licence 1bit-MONSTER/c-nolic-loom" >&2
exit 6
STUB
chmod +x "$work/get-lic-refuse"
printf '# models chosen on this machine: one line per model, registry id and MB separated by a TAB\n1bit-MONSTER/c-nolic-loom\t51\n' \
    > "$plan"
rm -f "$work/get.args"
out=$(online=1 fetch=1 get="$work/get-lic-refuse" stub_log="$work/get.args" m)
has "a licence refusal makes the fetch fail" "$out" "fetch: not installed"
has "and the registry's own sentence survives the console" "$out" "weights licence gemma is not in PERMISSIVE"
has "and the refusal names the command that records it" "$out" "--accept-licence 1bit-MONSTER/c-nolic-loom"
lacks "and the console never accepts on a person's behalf" "$(cat "$work/get.args" 2>/dev/null)" "--accept-licence"
check "the console asks the tool for the record, then hands it the ids as words" "$(cat "$work/get.args")" \
    "--record
1bit-MONSTER/c-nolic-loom"
rm -f "$plan"

# --- the check (engine#3868 part 2 step 3: verify is an ACTION, and the tool's own lines are what a person reads) ----
# The list must never hash: a row that ran `1bit-models-verify` would read 20 GB to draw a menu. So the check is its own
# item, and these arms hold what it prints - the tool's lines verbatim, then one line saying whether to act.
cat > "$work/verify-ok" << 'STUB'
#!/bin/sh
echo "verified  a-model  2 files match the release"
echo "verified after the cut  whole  1 file matches the release"
STUB
cat > "$work/verify-changed" << 'STUB'
#!/bin/sh
echo "changed  whole  1 file is not the release's bytes: whole.gguf"
echo "1bit-models-verify: 1 model is not the release's bytes" >&2
exit 1
STUB
chmod +x "$work/verify-ok" "$work/verify-changed"

out=$(pverify=1 verify="$work/nonexistent" m)
has "a check with no tool says so" "$out" "this release carries no $work/nonexistent"
has "and reports the check as failed" "$out" "verify: failed"

out=$(pverify=1 verify="$work/verify-ok" m)
has "the check keeps the tool's first line" "$out" "verified  a-model  2 files match the release"
has "and its second" "$out" "verified after the cut  whole  1 file matches the release"
has "and says every file is the release's bytes" "$out" "checked: every file is the release's bytes"
has "and reports the check as ok" "$out" "verify: ok"

out=$(pverify=1 verify="$work/verify-changed" m)
has "a changed file is named, not summarised away" "$out" "changed  whole  1 file is not the release's bytes: whole.gguf"
has "the tool's own reason survives" "$out" "1 model is not the release's bytes"
has "and the check says something is off" "$out" "checked: something is off"
has "and reports the check as failed" "$out" "verify: failed"

if [ "$fails" = 0 ]; then echo "model_picker_test: ok"; exit 0; fi
echo "model_picker_test: $fails FAILED"
exit 1
