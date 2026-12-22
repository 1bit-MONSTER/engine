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
# The plan executor (app/pm_plan.cpp, docs/zaya-plan.md "Running a plan") without a GPU:
# tests/fake_pm_backend.py plays the PM's llama-server (it answers /health and nothing else is asked of
# it), tests/fake_lemonade.py plays the experts, tests/fake_spawn_exec.py plays the worker executor, and
# the plan's commands run in a scratch workdir. Checks:
#   - a good plan runs in order and every subtask passes; each model-backed subtask went to the model the
#     roster names for its `kind`, with `budget.tokens` as its max_tokens, and every acceptance check
#     (file_exists, file_parses, test, diff_applies, json_schema) is decided by the engine;
#   - the run log is one JSONL line per start and end, and pm.run carries it by path;
#   - re-running the same plan_run skips every subtask it already passed: no new expert call, no new
#     worker proposal (a resumed run does not repeat a side effect that already happened);
#   - a failing acceptance stops the run with its diagnostic in pm.run, and the subtask after it is
#     not_run rather than silently attempted;
#   - an invalid plan is refused with the validator's own message and nothing runs;
#   - a `tool` command that is not allowlisted is refused by name;
#   - a `spawn_worker` subtask with no --pm-spawn-url is refused with a reason instead of hanging, and
#     with one it is passed on the executor's verdict (acceptance.checked false: no file was verified);
#   - the run log's path is a boundary: a run id with `..`, `/`, a NUL or 200 characters is refused by
#     name and adds no file anywhere, a --pm-plan-log that is not absolute is refused quoting the path,
#     a symlink standing where the log belongs is refused (O_NOFOLLOW) rather than followed, and a
#     legitimate nested --pm-plan-log directory is created and used;
#   - the four --pm-plan-* options need --pm.
#
# usage: tests/pm_plan_route.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: pm_plan_route.sh path/to/1bit}
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=tests/serve_port.sh
. "$here/serve_port.sh"   # serve_port_wait: read back the port serve bound instead of guessing one
scratch=$(mktemp -d)
pids=()
cleanup() {
    for p in "${pids[@]}"; do kill -9 "$p" 2>/dev/null; wait "$p" 2>/dev/null; done
    rm -rf "$scratch"
}
trap cleanup EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
freeport() { python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
jq() { python3 -c 'import json,sys; d=json.load(sys.stdin); print(eval(sys.argv[1]))' "$1"; }  # jq EXPR over stdin JSON as d

touch "$scratch/zaya.gguf"
work="$scratch/work"
mkdir -p "$work/build"
# diff_applies needs a work tree; json_schema's argument is a plan document, which the engine can validate
# against the same schema it validated the running plan with.
git -C "$work" init -q
printf 'hello\n' >"$work/hello.txt"
git -C "$work" add hello.txt
git -C "$work" -c user.name=t -c user.email=t@t commit -qm base
printf 'hello\n' >"$work/hello.txt"
printf -- '--- a/hello.txt\n+++ b/hello.txt\n@@ -1 +1 @@\n-hello\n+hello world\n' >"$work/build/patch.diff"
# json_schema's `path::schema`: a plan document the engine can validate against the schema it validated the
# running plan with (the path is filled in below, because it is the tree's own config/).
printf '{"plan":[{"id":"s1","kind":"tool","goal":"true","inputs":[],"deliverable":"x","acceptance":{"check":"file_exists","arg":"x"},"budget":{"tokens":1,"seconds":5}}]}' \
    >"$work/build/plan-echo.json"
schema_path=$(cd "$here/.." && pwd)/config/zaya-plan.schema.json

lem_port=$(freeport)
python3 "$here/fake_lemonade.py" "$lem_port" "$scratch/lemonade.jsonl" &
pids+=($!)
lemonade="http://127.0.0.1:$lem_port"

# serve NAME [extra args...]: a `1bit serve --pm` on the fake PM backend with the plan executor pointed at
# the scratch tree, ready, api in $api
serve() {
    local name=$1; shift
    local port
    "$bin" serve -m "$scratch/zaya.gguf" --device cpu --port 0 --alias ZAYA1-8B-PM \
        --llama-server "$here/fake_pm_backend.py" --pm --lemonade-url "$lemonade" \
        --pm-plan-workdir "$work" --pm-plan-log "$scratch/runs" \
        --pm-plan-allow "true,false,git,python3,ctest" "$@" >"$scratch/$name.log" 2>&1 &
    local spid=$!
    pids+=("$spid")
    port=$(serve_port_wait "$scratch/$name.log" "$spid") || { echo "serve $name never reported a port"; cat "$scratch/$name.log"; return 1; }
    api="http://127.0.0.1:$port"
    for _ in $(seq 1 100); do [ "$(curl -s -o /dev/null -w '%{http_code}' "$api/health")" = 200 ] && return 0; sleep 0.1; done
    echo "serve $name did not become ready"; cat "$scratch/$name.log"; return 1
}
# run_plan FILE [run id]: POST the plan document's subtask array (and `plan_run`), reply to stdout
run_plan() {
    local body
    body=$(python3 -c 'import json,sys
d = json.load(open(sys.argv[1]))
out = {"plan": d["plan"] if isinstance(d, dict) else d}
if len(sys.argv) > 2 and sys.argv[2]: out["plan_run"] = sys.argv[2]
print(json.dumps(out))' "$1" "${2:-}")
    curl -s "$api/v1/chat/completions" -H 'Content-Type: application/json' -d "$body"
}
lem_records() { [ -f "$scratch/lemonade.jsonl" ] && wc -l <"$scratch/lemonade.jsonl" || echo 0; }
status_of() { echo "$1" | jq "d['pm']['run']['subtasks'][$2]['status']"; }

# ---- the good plan: five subtasks, all five checks --------------------------------------------------
cat >"$scratch/good.json" <<'JSON'
{"plan":[
 {"id":"s1","kind":"code","goal":"Write a C function that reverses a UTF-8 string in place.","inputs":["C99"],
  "deliverable":"build/answer.txt","acceptance":{"check":"file_exists","arg":"build/answer.txt"},
  "budget":{"tokens":64,"seconds":60}},
 {"id":"s2","kind":"answer","goal":"Say in one line what s1 produced.","inputs":["s1"],
  "deliverable":"build/summary.txt","acceptance":{"check":"file_parses","arg":"build/summary.txt"},
  "budget":{"tokens":64,"seconds":60}},
 {"id":"s3","kind":"tool","goal":"true","inputs":[],"deliverable":"build/tool.log",
  "acceptance":{"check":"test","arg":"true"},"budget":{"tokens":1,"seconds":30}},
 {"id":"s4","kind":"tool","goal":"true","inputs":[],"deliverable":"build/apply.log",
  "acceptance":{"check":"diff_applies","arg":"build/patch.diff"},"budget":{"tokens":1,"seconds":30}},
 {"id":"s5","kind":"tool","goal":"true","inputs":[],"deliverable":"build/schema.log",
  "acceptance":{"check":"json_schema","arg":"build/plan-echo.json::@SCHEMA@"},
  "budget":{"tokens":1,"seconds":30}}
]}
JSON
sed -i "s#@SCHEMA@#$schema_path#" "$scratch/good.json"

serve good || fail=1
check "the ready line names the plan executor" 'grep -q "a request with a \"plan\" field runs the plan executor" "$scratch/good.log"'
before=$(lem_records)
reply=$(run_plan "$scratch/good.json" r-1)
echo "$reply" >"$scratch/r1.json"
check "a good plan: pm.run status passed" '[ "$(jq "d[\"pm\"][\"run\"][\"status\"]" <"$scratch/r1.json")" = passed ]'
check "  five subtasks, all passed" '[ "$(jq "d[\"pm\"][\"run\"][\"subtasks\"][0][\"status\"], d[\"pm\"][\"run\"][\"subtasks\"][1][\"status\"], d[\"pm\"][\"run\"][\"subtasks\"][2][\"status\"], d[\"pm\"][\"run\"][\"subtasks\"][3][\"status\"], d[\"pm\"][\"run\"][\"subtasks\"][4][\"status\"]" <"$scratch/r1.json")" = "('"'passed'"', '"'passed'"', '"'passed'"', '"'passed'"', '"'passed'"')" ]'
check "  the two model-backed subtasks called Lemonade" '[ "$(lem_records)" = $((before + 2)) ]'
check "  s1 went to the roster's code model, at budget.tokens" '[ "$(tail -2 "$scratch/lemonade.jsonl" | head -1 | jq "d[\"model\"]")" = Qwen3-Coder-30B-A3B-HRX ] && [ "$(tail -2 "$scratch/lemonade.jsonl" | head -1 | jq "d[\"max_tokens\"]")" = 64 ]'
check "  s2 went to the roster's answer model (the PM's own)" '[ "$(tail -1 "$scratch/lemonade.jsonl" | jq "d[\"model\"]")" = ZAYA1-8B-PM ]'
check "  s2's brief carried s1's deliverable's text" '[[ "$(tail -1 "$scratch/lemonade.jsonl" | jq "d[\"user\"]")" == *"s1"*"deliverable"*EXPERT_ANSWER* ]]'
check "  s1's deliverable is the expert's answer" '[[ "$(cat "$work/build/answer.txt")" == EXPERT_ANSWER* ]]'
check "  s2's deliverable is on disk" '[ -s "$work/build/summary.txt" ]'
check "  every acceptance check the schema allows was decided by the engine" '[ "$(jq "d[\"pm\"][\"run\"][\"subtasks\"][3][\"acceptance\"][\"ok\"], d[\"pm\"][\"run\"][\"subtasks\"][4][\"acceptance\"][\"ok\"]" <"$scratch/r1.json")" = "(True, True)" ]'
check "  the tool subtask's exit is in the report" '[ "$(jq "d[\"pm\"][\"run\"][\"subtasks\"][2][\"exit\"]" <"$scratch/r1.json")" = 0 ]'
check "  tokens are the backend's usage, summed" '[ "$(jq "d[\"pm\"][\"run\"][\"tokens\"], d[\"pm\"][\"run\"][\"tokens_reported\"]" <"$scratch/r1.json")" = "(14, 2)" ]'
check "  the deliverables are listed" '[ "$(jq "len(d[\"pm\"][\"run\"][\"deliverables\"])" <"$scratch/r1.json")" = 5 ]'
check "  the reply's content is the run summary" '[[ "$(jq "d[\"choices\"][0][\"message\"][\"content\"]" <"$scratch/r1.json")" == *"plan run r-1: passed"* ]]'
check "  X-1bit-PM says the run and its verdict" '[[ "$(curl -s -D - -o /dev/null "$api/v1/chat/completions" -H "Content-Type: application/json" -d "{\"plan\":[{\"id\":\"s1\",\"kind\":\"tool\",\"goal\":\"true\",\"inputs\":[],\"deliverable\":\"build/h.log\",\"acceptance\":{\"check\":\"test\",\"arg\":\"true\"},\"budget\":{\"tokens\":1,\"seconds\":10}}],\"plan_run\":\"hdr\"}" | tr -d "\r")" == *"X-1bit-PM: plan hdr passed"* ]]'

# the run log: a header line, one start and one end per subtask, and pm.run quotes the file
log="$scratch/runs/r-1.jsonl"
logcheck=$(python3 - "$log" <<'PY'
import json, sys
lines = [json.loads(l) for l in open(sys.argv[1])]
starts = [x for x in lines if x["phase"] == "start" and x["sub"] != "*"]
ends = [x for x in lines if x["phase"] == "end" and x["sub"] != "*"]
head = [x for x in lines if x["sub"] == "*"]
print("ok" if len(starts) == 5 and len(ends) == 5 and len(head) == 1 else
      "bad starts=%d ends=%d header=%d" % (len(starts), len(ends), len(head)))
PY
)
check "the run log has a header, one start and one end per subtask" '[ "$logcheck" = ok ]'
check "  its path is in pm.run" '[ "$(jq "d[\"pm\"][\"run\"][\"log\"]" <"$scratch/r1.json")" = "$(python3 -c "import os,sys; print(os.path.realpath(sys.argv[1]))" "$log")" ]'
check "  an end line carries kind, model, exit, acceptance, tokens and ms" 'python3 -c "import json,sys
e = [json.loads(l) for l in open(sys.argv[1])]
e = [x for x in e if x[\"sub\"] == \"s1\" and x[\"phase\"] == \"end\"][0]
sys.exit(0 if e[\"kind\"] == \"code\" and e[\"model\"] == \"Qwen3-Coder-30B-A3B-HRX\" and e[\"acceptance\"] == 1 and e[\"tokens\"] == 7 and e[\"ms\"] >= 0 and e[\"deliverable\"] == \"build/answer.txt\" else 1)" "$log"'

# ---- resume: the same run id does not repeat a passed subtask's side effects -------------------------
before=$(lem_records)
reply=$(run_plan "$scratch/good.json" r-1)
echo "$reply" >"$scratch/r1b.json"
check "a resumed run: no expert was called again" '[ "$(lem_records)" = "$before" ]'
check "  every subtask is skipped, and says it was resumed" '[ "$(jq "d[\"pm\"][\"run\"][\"subtasks\"][0][\"status\"], d[\"pm\"][\"run\"][\"subtasks\"][0][\"resumed\"], len(d[\"pm\"][\"run\"][\"subtasks\"])" <"$scratch/r1b.json")" = "('"'skipped'"', True, 5)" ]'
check "  and the run still reports passed" '[ "$(jq "d[\"pm\"][\"run\"][\"status\"]" <"$scratch/r1b.json")" = passed ]'
check "  the log grew by five end lines, all resumed" '[ "$(grep -c "\"resumed\":true" "$log")" = 5 ]'

# ---- a failing acceptance stops the run --------------------------------------------------------------
cat >"$scratch/bad-check.json" <<'JSON'
{"plan":[
 {"id":"s1","kind":"tool","goal":"true","inputs":[],"deliverable":"build/f1.log",
  "acceptance":{"check":"test","arg":"false"},"budget":{"tokens":1,"seconds":30}},
 {"id":"s2","kind":"tool","goal":"true","inputs":[],"deliverable":"build/f2.log",
  "acceptance":{"check":"test","arg":"true"},"budget":{"tokens":1,"seconds":30}}
]}
JSON
reply=$(run_plan "$scratch/bad-check.json" r-2)
echo "$reply" >"$scratch/r2.json"
check "a failing acceptance: the run is failed" '[ "$(jq "d[\"pm\"][\"run\"][\"status\"]" <"$scratch/r2.json")" = failed ]'
check "  s1 failed with the check's diagnostic" '[ "$(jq "d[\"pm\"][\"run\"][\"subtasks\"][0][\"status\"]" <"$scratch/r2.json")" = failed ] && [[ "$(jq "d[\"pm\"][\"run\"][\"subtasks\"][0][\"acceptance\"][\"diagnostic\"]" <"$scratch/r2.json")" == *"exit 1"* ]]'
check "  the run stopped at s1 and s2 is not_run" '[ "$(jq "d[\"pm\"][\"run\"][\"stopped\"][\"at\"], d[\"pm\"][\"run\"][\"subtasks\"][1][\"status\"]" <"$scratch/r2.json")" = "('"'s1'"', '"'not_run'"')" ]'
check "  the reply says so" '[[ "$(jq "d[\"choices\"][0][\"message\"][\"content\"]" <"$scratch/r2.json")" == *"Stopped at s1"* ]]'
check "  and no s2 deliverable was written" '[ ! -e "$work/build/f2.log" ]'

# ---- an invalid plan is refused with the validator's own message --------------------------------------
cat >"$scratch/invalid.json" <<'JSON'
{"plan":[{"id":"s1","kind":"edit","goal":"x","inputs":[],"deliverable":"build/x.log",
          "acceptance":{"check":"test","arg":"true"},"budget":{"tokens":1,"seconds":30}}]}
JSON
code=$(python3 -c 'import json,sys
d = json.load(open(sys.argv[1]))
print(json.dumps({"plan": d["plan"], "plan_run": "r-3"}))' "$scratch/invalid.json" |
    curl -s -o "$scratch/invalid.out" -w '%{http_code}' "$api/v1/chat/completions" -H 'Content-Type: application/json' -d @-)
check "an invalid plan is refused with HTTP 400" '[ "$code" = 400 ]'
check "  with the validator's message, pointing at the field" '[[ "$(jq "d[\"error\"][\"message\"]" <"$scratch/invalid.out")" == *"\$.plan[0].kind"* && "$(jq "d[\"error\"][\"message\"]" <"$scratch/invalid.out")" == *"is not one of"* ]]'
check "  and nothing ran" '[ ! -e "$scratch/runs/r-3.jsonl" ]'
code=$(curl -s -o "$scratch/noname.out" -w '%{http_code}' "$api/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"plan":{"plan":[{"id":"s1","kind":"tool","goal":"true","inputs":[],"deliverable":"x","acceptance":{"check":"test","arg":"true"},"budget":{"tokens":1,"seconds":5}}]}}')
check "the plan document itself is accepted as the field's value" '[ "$code" = 200 ]'

# ---- the runner's allowlist -------------------------------------------------------------------------
cat >"$scratch/not-allowed.json" <<'JSON'
{"plan":[{"id":"s1","kind":"tool","goal":"sh -c true","inputs":[],"deliverable":"build/na.log",
          "acceptance":{"check":"test","arg":"true"},"budget":{"tokens":1,"seconds":30}}]}
JSON
reply=$(run_plan "$scratch/not-allowed.json" r-4)
check "a command that is not allowlisted is refused by name" '[[ "$(echo "$reply" | jq "d[\"pm\"][\"run\"][\"subtasks\"][0][\"reason\"]")" == *"is not on the plan allowlist"* ]]'
check "  the tool subtask is failed" '[ "$(status_of "$reply" 0)" = failed ]'
cat >"$scratch/shell.json" <<'JSON'
{"plan":[{"id":"s1","kind":"tool","goal":"true; rm -rf build","inputs":[],"deliverable":"build/sh.log",
          "acceptance":{"check":"test","arg":"true"},"budget":{"tokens":1,"seconds":30}}]}
JSON
reply=$(run_plan "$scratch/shell.json" r-5)
check "a shell metacharacter is refused, not passed to a shell" '[[ "$(echo "$reply" | jq "d[\"pm\"][\"run\"][\"subtasks\"][0][\"reason\"]")" == *"shell character"* ]]'

# ---- a spawn subtask with no executor is refused, and does not hang ----------------------------------
cat >"$scratch/spawn.json" <<'JSON'
{"plan":[{"id":"s1","kind":"tool","goal":"spawn_worker worker=build-2 box=ryzen class=code task=write the tests",
          "inputs":[],"deliverable":"build/spawn.json",
          "acceptance":{"check":"file_exists","arg":"build/spawn.json"},"budget":{"tokens":1,"seconds":30}}]}
JSON
start=$(date +%s)
reply=$(run_plan "$scratch/spawn.json" r-6)
elapsed=$(( $(date +%s) - start ))
check "a spawn subtask with no executor is refused with a reason" '[[ "$(echo "$reply" | jq "d[\"pm\"][\"run\"][\"subtasks\"][0][\"reason\"]")" == *"no executor is configured"* ]]'
check "  and it did not hang (${elapsed}s)" '[ "$elapsed" -lt 10 ]'

# ---- with an executor: the proposal goes to it, and a resume does not send it again -------------------
spawn_port=$(freeport)
SPAWN_RECORD="$scratch/spawn.jsonl" python3 "$here/fake_spawn_exec.py" "$spawn_port" &
pids+=($!)
spawn="http://127.0.0.1:$spawn_port"
serve spawnok --pm-spawn-url "$spawn" || fail=1
reply=$(run_plan "$scratch/spawn.json" r-7)
echo "$reply" >"$scratch/r7.json"
check "with an executor the proposal is sent once" '[ "$(wc -l <"$scratch/spawn.jsonl")" = 1 ]'
check "  the subtask passes on the executor's verdict" '[ "$(jq "d[\"pm\"][\"run\"][\"subtasks\"][0][\"status\"]" <"$scratch/r7.json")" = passed ]'
check "  and says no file was checked (checked false)" '[ "$(jq "d[\"pm\"][\"run\"][\"subtasks\"][0][\"acceptance\"][\"checked\"]" <"$scratch/r7.json")" = False ]'
check "  pm.spawns records the worker" '[ "$(jq "d[\"pm\"][\"spawns\"][0][\"worker\"], d[\"pm\"][\"spawns\"][0][\"ok\"]" <"$scratch/r7.json")" = "('"'build-2'"', True)" ]'
reply=$(run_plan "$scratch/spawn.json" r-7)
check "a resumed run sends the proposal no second time" '[ "$(wc -l <"$scratch/spawn.jsonl")" = 1 ] && [ "$(status_of "$reply" 0)" = skipped ]'

# ---- without --pm a plan is refused, not forwarded into the model's prompt ---------------------------
"$bin" serve -m "$scratch/zaya.gguf" --device cpu --port 0 --llama-server "$here/fake_pm_backend.py" >"$scratch/nopm.log" 2>&1 &
nopid=$!
pids+=("$nopid")
noport=$(serve_port_wait "$scratch/nopm.log" "$nopid") || fail=1
code=$(curl -s -o "$scratch/nopm.out" -w '%{http_code}' "http://127.0.0.1:$noport/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model": "x", "messages": [{"role": "user", "content": "hi"}], "plan": [{"id": "s1"}]}')
check "a plan request without --pm is refused, not forwarded" '[ "$code" = 400 ] && [[ "$(jq "d[\"error\"][\"message\"]" <"$scratch/nopm.out")" == *"needs 1bit serve --pm"* ]]'
check "  an ordinary request to that serve still forwards" '[[ "$(curl -s "http://127.0.0.1:$noport/v1/chat/completions" -H "Content-Type: application/json" -d "{\"model\": \"x\", \"messages\": [{\"role\": \"user\", \"content\": \"hi\"}]}")" == *"Hi there"* ]]'

# ---- the options need --pm ---------------------------------------------------------------------------
out=$("$bin" serve -m "$scratch/zaya.gguf" --device cpu --pm-plan-log "$scratch/runs" --llama-server "$here/fake_pm_backend.py" 2>&1); rc=$?
check "--pm-plan-log without --pm is refused" '[ "$rc" != 0 ] && [[ "$out" == *"--pm-plan-* needs --pm"* ]]'
out=$("$bin" serve -m "$scratch/zaya.gguf" --device cpu --pm-plan-allow " " --pm --llama-server "$here/fake_pm_backend.py" 2>&1); rc=$?
check "--pm-plan-allow that names no command is refused" '[ "$rc" != 0 ] && [[ "$out" == *"names no command"* ]]'

# ---- the run log's path: a hostile run id or directory is refused, never written elsewhere -------------
# app/plan_run_log.h resolves --pm-plan-log once (created, then weakly_canonical), joins one file name onto
# it, and refuses unless the join's parent is still that directory; open() adds O_NOFOLLOW. The evidence
# here is the refusal AND the absence of the file the hostile name was aiming at.
cat >"$scratch/one.json" <<'JSON'
{"plan":[{"id":"s1","kind":"tool","goal":"true","inputs":[],"deliverable":"build/one.log",
  "acceptance":{"check":"test","arg":"true"},"budget":{"tokens":1,"seconds":10}}]}
JSON
# hostile_run RUN_AS_JSON: POST one tool subtask whose plan_run is that JSON fragment (a fragment, so a
# \u0000 escape survives the shell); the HTTP code goes to stdout and the body to $scratch/hostile.out
hostile_run() {
    printf '{"plan":[{"id":"s1","kind":"tool","goal":"true","inputs":[],"deliverable":"build/one.log","acceptance":{"check":"test","arg":"true"},"budget":{"tokens":1,"seconds":10}}],"plan_run":%s}' "$1" \
        >"$scratch/hostile.req"
    curl -s -o "$scratch/hostile.out" -w '%{http_code}' "$api/v1/chat/completions" \
        -H 'Content-Type: application/json' -d @"$scratch/hostile.req"
}
runs_before=$(ls -1 "$scratch/runs" | wc -l)
code=$(hostile_run '"../escaped"')
check "a run id with .. is refused, and says it is not a run id" '[ "$code" = 400 ] && [[ "$(jq "d[\"error\"][\"message\"]" <"$scratch/hostile.out")" == *"is not a run id"* ]]'
check "  and nothing was written above the log directory" '[ ! -e "$scratch/escaped.jsonl" ]'
code=$(hostile_run '"a/b"')
check "a run id with / is refused, and says it is not a run id" '[ "$code" = 400 ] && [[ "$(jq "d[\"error\"][\"message\"]" <"$scratch/hostile.out")" == *"is not a run id"* ]]'
check "  and no a/ directory was made under the log directory" '[ ! -e "$scratch/runs/a" ]'
code=$(hostile_run '"a\u0000b"')
# a NUL cannot appear in the shell's own string comparison (bash drops it from a command substitution), so
# the reason is checked in python: it names the id it refused, and that id still has the NUL in it
check "a run id with a NUL is refused, and the reason quotes it" '[ "$code" = 400 ] && python3 -c "import json,sys
m = json.load(open(sys.argv[1]))[\"error\"][\"message\"]
sys.exit(0 if \"is not a run id\" in m and chr(0) in m else 1)" "$scratch/hostile.out"'
code=$(hostile_run "$(python3 -c 'import json; print(json.dumps("r" * 200))')")
check "a 200-character run id is refused, and says it is not a run id" '[ "$code" = 400 ] && [[ "$(jq "d[\"error\"][\"message\"]" <"$scratch/hostile.out")" == *"is not a run id"* ]]'
check "no refused run id added a file to the log directory" '[ "$(ls -1 "$scratch/runs" | wc -l)" = "$runs_before" ]'

# a --pm-plan-log that is not absolute cannot name a file the executor may write
serve relative --pm-plan-log "rel-plan-runs" || fail=1
code=$(hostile_run '"rel"')
check "a relative --pm-plan-log is refused with HTTP 500, quoting the path" '[ "$code" = 500 ] && [[ "$(jq "d[\"error\"][\"message\"]" <"$scratch/hostile.out")" == *"\"rel-plan-runs\" is not an absolute path"* ]]'
check "  and no directory was made for it" '[ ! -e rel-plan-runs ]'

# a legitimate nested directory still works: created, resolved, and quoted in pm.run
serve nested --pm-plan-log "$scratch/deep/plan/runs" || fail=1
reply=$(run_plan "$scratch/one.json" v1.0.2_rc-1)
echo "$reply" >"$scratch/nested.json"
check "a nested --pm-plan-log directory is created and used" '[ -s "$scratch/deep/plan/runs/v1.0.2_rc-1.jsonl" ]'
check "  the run passed" '[ "$(jq "d[\"pm\"][\"run\"][\"status\"]" <"$scratch/nested.json")" = passed ]'
check "  and pm.run.log is the resolved path" '[ "$(jq "d[\"pm\"][\"run\"][\"log\"]" <"$scratch/nested.json")" = "$(python3 -c "import os,sys; print(os.path.realpath(sys.argv[1]))" "$scratch/deep/plan/runs")/v1.0.2_rc-1.jsonl" ]'

# a symlink standing where the log belongs is not followed (O_NOFOLLOW)
symdir="$scratch/symruns"
mkdir -p "$symdir"
ln -s "$scratch/outside.jsonl" "$symdir/sym.jsonl"
serve symlog --pm-plan-log "$symdir" || fail=1
reply=$(run_plan "$scratch/one.json" sym)
check "a run log that is a symlink is refused, not followed (O_NOFOLLOW)" '[[ "$(echo "$reply" | jq "d[\"error\"][\"message\"]")" == *"symbolic link"* ]]'
check "  and its target was not created" '[ ! -e "$scratch/outside.jsonl" ]'

if [ $fail -ne 0 ]; then for f in "$scratch"/*.log; do echo "--- $f"; cat "$f"; done; echo FAIL; exit 1; fi
echo PASS
