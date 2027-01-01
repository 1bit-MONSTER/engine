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
# `1bit serve --print-backend` (docs/serve.md, "One hop from Lemonade"), without a GPU: the
# llama-server serve would start, as one JSON line, for Lemonade's onebit recipe to start itself.
#   - argv names the backend, Lemonade's port, --alias and --cache-reuse; nothing else is printed on stdout,
#   - an embedding model keeps its role and gets no --cache-reuse,
#   - routes that need serve in the request path exit 5 (NPU directory, --pm, --laya, --embed),
#   - a model that does not fit exits 3, as serve does,
#   - nothing is started: the fake backend never runs,
#   - --device hrx: strict placement by default (GGML_HRX_STRICT=1 in env); --no-strict-device,
#     ONEBIT_STRICT_DEVICE=0 and a GGML_HRX_STRICT the caller set leave it out,
#   - --print-backend-env prints the same env as NAME=VALUE lines (scripts/lemonade-hrx),
#   - own-MTP drafting on hrx is opt-in (ONEBIT_DEFAULT_DRAFT=1): default starts the trunk alone; with
#     the switch on a GGUF with its own MTP head (<arch>.nextn_predict_layers > 0) drafts with it
#     (--spec-type draft-mtp, no -md); --no-mtp, ONEBIT_NO_MTP=1, --device cpu, --parallel 2, --embedding
#     and a file without the key leave it out,
#     16-token /completion prompt (" a" x 16, n_predict 0)) and "warmup" (the first one, for an older lemond),
#   - ONEBIT_WARMUP=long|short|none picks which warm-up request(s) the plan carries (engine#1539's bisect)
#   - a GGUF whose tensors are ROCmFP4 (ggml types 100/101) plans --dequant-rocmfp4 f16 and warns how far below
#     the 95 % same-top-1 bar the types are (engine#3851); a file without them gets neither,
#   - an hrx chat plan carries "warmup" (serve's warm-up request, for Lemonade to send before the
#     model counts as loaded); ONEBIT_NO_WARMUP=1, cpu and role servers have none.
#
# usage: tests/print_backend.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: print_backend.sh path/to/1bit}
here=$(cd "$(dirname "$0")" && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }
export FAKE_BACKEND_EVENTS="$scratch/events"

out=$("$bin" serve --help 2>&1); rc=$?
case "$out" in *"own-head drafting is off by default"*) help_optin=1 ;; *) help_optin=0 ;; esac
check "serve --help states own-head drafting is off by default (exit $rc)" \
    '[ "$rc" = 0 ] && [ "$help_optin" = 1 ]'

python3 - "$scratch" <<'PY'
import os, struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
def u32(k, v): return s(k) + struct.pack("<I", 4) + struct.pack("<I", v)
# tensor_info: name, n_dims, dims[n_dims], type (0 = F32), offset
def tensor(name, ty=0):
    return s(name) + struct.pack("<IQIQ", 1, 32 if ty in (100, 101) else 1, ty, 0)
kv = [s("general.architecture") + struct.pack("<I", 8) + s("qwen3"), u32("qwen3.block_count", 28),
      u32("qwen3.context_length", 40960), u32("qwen3.embedding_length", 1024), u32("qwen3.attention.head_count", 16),
      u32("qwen3.attention.head_count_kv", 8)]
# "mtp" carries the block its key declares, which is what a real MTP file looks like; "mtpclaim" is the
# engine#3792 shape - the key, no tensors behind it - and must not turn drafting on (docs/serve.md).
block = [tensor("blk.28.nextn.eh_proj.weight"), tensor("blk.28.nextn.enorm.weight"), tensor("blk.28.nextn.hnorm.weight")]
for name, size, extra, tens in (("huge", 4 << 40, [], []), ("small", 0, [], []),
                                ("q4", 0, [u32("general.file_type", 15)], []),
                                ("q6", 0, [u32("general.file_type", 18)], []),
                                ("mtp", 0, [u32("qwen3.nextn_predict_layers", 1)], block),
                                ("mtpclaim", 0, [u32("qwen3.nextn_predict_layers", 1)], []),
                                # ROCmFP4 can start in a later shard or appear in the main file.
                                ("late-00001-of-00002", 0, [s("split.count") + struct.pack("<IH", 2, 2)], [tensor("blk.0.attn_norm.weight")]),
                                ("late-00002-of-00002", 0, [], [tensor("blk.0.attn_q.weight", 101)]),
                                ("fp4", 0, [], [tensor("blk.0.attn_q.weight", 101), tensor("blk.1.attn_q.weight", 100)])):
    p = f"{sys.argv[1]}/{name}.gguf"
    with open(p, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tens), len(kv) + len(extra)) + b"".join(kv + extra) + b"".join(tens))
    if size:
        os.truncate(p, size)
with open(os.path.join(sys.argv[1], "lfm.gguf"), "wb") as f:
    fields = [s("general.architecture") + struct.pack("<I", 8) + s("lfm2"), u32("lfm2.context_length", 4096)]
    f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields)) + b"".join(fields))
PY

# Routing depends on the trusted manifest and checkpoint bytes, never the public alias.
python3 - "$bin" "$scratch" <<'PY' || fail=1
import hashlib, json, os, pathlib, subprocess, sys
root = pathlib.Path(sys.argv[2])
model = root / "small.gguf"
entry = dict(size=model.stat().st_size, architecture="qwen3", max_context=512,
             sha256=hashlib.sha256(model.read_bytes()).hexdigest(), argv=[sys.executable, "fixture.py"])
def plan(*args, **changes):
    manifest = json.dumps([{**entry, **changes}])
    result = subprocess.run([sys.argv[1], "serve", "-m", str(model), "--alias", "user.Any",
                             "--port", "43117", "--print-backend", *args],
                            env=dict(os.environ, ONEBIT_LOOM_WORKERS=manifest), capture_output=True)
    return json.loads(result.stdout) if not result.returncode else {}
for device in ("auto", "hrx"):
    launch = plan("--device", device, "--ctx-size", "256")
    assert launch["device"] == "loom"
    assert launch["argv"] == entry["argv"] + ["-m", str(model), "--port", "43117",
                                             "--alias", "user.Any", "--ctx-size", "256"]
for args in (["--device", "cpu"], ["--no-loom"]):
    assert plan(*args).get("device") != "loom"
for change in (dict(sha256="0"*64), dict(size=1), dict(architecture="other")):
    assert plan(**change).get("device") != "loom"
assert not plan("--ctx-size", "513")
assert not plan(argv=["relative"])
PY

plan() { "$bin" serve -m "$scratch/small.gguf" --device cpu --llama-server "$here/fake_backend.py" "$@" --print-backend 2>"$scratch/err"; }

out=$(plan --port 43117 --alias Qwen3-4B-1bit --ctx-size 4096); rc=$?
check "a .gguf prints its plan (exit $rc)" '[ "$rc" = 0 ]'
check "stdout is one JSON line" '[ "$(printf "%s\n" "$out" | wc -l)" = 1 ]'
get() { printf '%s' "$out" | python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }
check "argv[0] is the backend" '[ "$(get "d[\"argv\"][0]")" = "$here/fake_backend.py" ]'
check "the port is Lemonade's" '[ "$(get "d[\"port\"]")" = 43117 ] && [ "$(get "d[\"argv\"][d[\"argv\"].index(\"--port\")+1]")" = 43117 ]'
check "--alias carries Lemonade's name" '[ "$(get "d[\"argv\"][d[\"argv\"].index(\"--alias\")+1]")" = Qwen3-4B-1bit ]'
check "--cache-reuse 256" '[ "$(get "d[\"argv\"][d[\"argv\"].index(\"--cache-reuse\")+1]")" = 256 ]'
check "--ctx-size reaches -c" '[ "$(get "d[\"argv\"][d[\"argv\"].index(\"-c\")+1]")" = 4096 ]'
check "env is an object" '[ "$(get "type(d[\"env\"]).__name__")" = dict ]'
check "the backend was not started" '[ ! -e "$scratch/events" ]'

lfm_plan() {
    env -u LLAMA_ARG_CACHE_PROMPT "$@" "$bin" serve -m "$scratch/lfm.gguf" --device cpu \
        --llama-server "$here/fake_backend.py" --print-backend 2>"$scratch/lfm.err"
}
out=$(lfm_plan); rc=$?
check "LFM2 CPU defaults to a full prompt" \
    '[ "$rc" = 0 ] && [ "$(get "d[\"argv\"].count(\"--no-cache-prompt\")")" = 1 ]'
out=$(lfm_plan LLAMA_ARG_CACHE_PROMPT=1); rc=$?
check "LFM2 CPU preserves an explicit cache preference" \
    '[ "$rc" = 0 ] && [ "$(get "d[\"argv\"].count(\"--no-cache-prompt\")")" = 0 ]'

lfm_slots() {
    "$bin" serve -m "$scratch/lfm.gguf" --device cpu --llama-server "$here/fake_backend.py" \
        --print-backend "$@" 2>"$scratch/lfm-slots.err" | python3 -c '
import json,sys
args=json.load(sys.stdin)["argv"]
print("NP=" + ",".join(args[i+1] for i,x in enumerate(args) if x == "-np"))'
}
(
    unset LLAMA_ARG_N_PARALLEL LLAMA_ARG_CTX_SIZE LLAMA_ARG_KV_UNIFIED LLAMA_ARG_KV_UNIFIED_PER_SLOT
    [ "$(lfm_slots)" = NP=4 ] &&
    [ "$(lfm_slots --parallel 2)" = NP=2 ] &&
    [ "$(lfm_slots --ctx-size 4096)" = NP= ] &&
    [ "$(LLAMA_ARG_N_PARALLEL=2 lfm_slots)" = NP= ] &&
    [ "$(LLAMA_ARG_CTX_SIZE=4096 lfm_slots)" = NP= ] &&
    [ "$(LLAMA_ARG_KV_UNIFIED=1 lfm_slots)" = NP= ] &&
    [ "$(LLAMA_ARG_KV_UNIFIED_PER_SLOT=512 lfm_slots)" = NP= ]
)
rc=$?
check "LFM2 CPU isolates four automatic slots and respects explicit settings" '[ "$rc" = 0 ]'

attention_plan() {
    local model=$1; shift
    "$bin" serve -m "$scratch/$model.gguf" --device cpu --llama-server "$here/fake_backend.py" \
        --print-backend "$@" 2>"$scratch/fa.err" | python3 -c '
import json,sys
args=json.load(sys.stdin)["argv"]
print("FA=" + ",".join(args[i+1] for i,x in enumerate(args) if x == "-fa"))'
}
(
    unset LLAMA_ARG_FLASH_ATTN LLAMA_ARG_CACHE_TYPE_K LLAMA_ARG_CACHE_TYPE_V
    fail=0
    check "Qwen3 0.6B CPU Q4_K_M uses standard attention" '[ "$(attention_plan q4)" = "FA=off" ]'
    check "the explicit FA flag wins" '[ "$(attention_plan q4 --flash-attn on)" = "FA=on" ]'
    check "the FA environment wins" '[ "$(LLAMA_ARG_FLASH_ATTN=auto attention_plan q4)" = "FA=" ]'
    check "a quantized V cache keeps FA available" '[ "$(attention_plan q4 --ctv q8_0)" = "FA=" ]'
    check "other Qwen3 quants keep the backend default" '[ "$(attention_plan q6)" = "FA=" ]'
    exit "$fail"
) || fail=1

out=$(plan --port 43118 --embedding); rc=$?
check "an embedding model keeps its role, no --cache-reuse" \
    '[ "$rc" = 0 ] && [ "$(get "\"--embedding\" in d[\"argv\"] and \"--cache-reuse\" not in d[\"argv\"]")" = True ]'

mkdir -p "$scratch/npu-model"
"$bin" serve -m "$scratch/npu-model" --print-backend >"$scratch/out" 2>"$scratch/err"; rc=$?
check "an NPU directory needs serve (exit $rc)" '[ "$rc" = 5 ] && [ ! -s "$scratch/out" ] && grep -q "run 1bit serve itself" "$scratch/err"'
plan --port 43119 --pm >"$scratch/out"; rc=$?
check "--pm needs serve (exit $rc)" '[ "$rc" = 5 ] && [ ! -s "$scratch/out" ]'
plan --port 43120 --embed "$scratch/small.gguf" >"$scratch/out"; rc=$?
check "--embed needs serve (exit $rc)" '[ "$rc" = 5 ] && [ ! -s "$scratch/out" ]'

# strict placement on HRX (docs/serve.md, "Off-HRX placement: strict by default")
env_of() { printf '%s' "$out" | python3 -c "import json,sys; print(json.load(sys.stdin)['env'].get('$1', '-'))"; }

# engine#3590: an explicit --device cpu keeps the HRX runtime from starting (it opened /dev/kfd); auto is unchanged
out=$(env -u GGML_HRX_DISABLE "$bin" serve -m "$scratch/small.gguf" --device cpu --llama-server "$here/fake_backend.py" --port 43191 --print-backend 2>"$scratch/err"); rc=$?
check "cpu plan: GGML_HRX_DISABLE=1, and the argv excludes every offload device (exit $rc)" \
    '[ "$rc" = 0 ] && [ "$(env_of GGML_HRX_DISABLE)" = 1 ] && [ "$(get "d[\"argv\"][d[\"argv\"].index(\"--device\")+1]")" = none ]'
out=$(GGML_HRX_DISABLE=0 "$bin" serve -m "$scratch/small.gguf" --device cpu --llama-server "$here/fake_backend.py" --port 43192 --print-backend 2>"$scratch/err"); rc=$?
check "cpu plan: a GGML_HRX_DISABLE the caller set wins (exit $rc)" '[ "$rc" = 0 ] && [ "$(env_of GGML_HRX_DISABLE)" = - ]'
out=$(env -u GGML_HRX_DISABLE "$bin" serve -m "$scratch/small.gguf" --device auto --llama-server "$here/fake_backend.py" --port 43193 --print-backend 2>"$scratch/err"); rc=$?
check "auto plan: no GGML_HRX_DISABLE (only an explicit --device cpu sets it) (exit $rc)" '[ "$rc" = 0 ] && [ "$(env_of GGML_HRX_DISABLE)" = - ]'
out=$(env -u GGML_HRX_DISABLE -u GGML_HRX_STRICT -u ONEBIT_STRICT_DEVICE "$bin" serve -m "$scratch/small.gguf" --device hrx --llama-server "$here/fake_backend.py" --port 43194 --print-backend 2>"$scratch/err"); rc=$?
check "hrx plan: no GGML_HRX_DISABLE (exit $rc)" '[ "$rc" = 0 ] && [ "$(env_of GGML_HRX_DISABLE)" = - ]'
out=$(env -u GGML_HRX_STRICT -u ONEBIT_STRICT_DEVICE "$bin" serve -m "$scratch/small.gguf" --device hrx \
      --llama-server "$here/fake_backend.py" --no-mem-check --port 43122 --print-backend 2>"$scratch/err"); rc=$?
check "hrx plan: strict by default (exit $rc, GGML_HRX_STRICT=$(env_of GGML_HRX_STRICT))" \
    '[ "$rc" = 0 ] && [ "$(env_of GGML_HRX_STRICT)" = 1 ] && [ "$(env_of GGML_HRX_REPORT)" = 1 ] && [ "$(get "\"-lv\" in d[\"argv\"]")" = False ]'
out=$(env -u GGML_HRX_STRICT -u ONEBIT_STRICT_DEVICE "$bin" serve -m "$scratch/small.gguf" --device hrx \
      --llama-server "$here/fake_backend.py" --no-mem-check --port 43123 --no-strict-device --print-backend 2>"$scratch/err"); rc=$?
check "hrx plan: --no-strict-device leaves GGML_HRX_STRICT out (exit $rc)" '[ "$rc" = 0 ] && [ "$(env_of GGML_HRX_STRICT)" = - ]'
out=$(env -u GGML_HRX_STRICT ONEBIT_STRICT_DEVICE=0 "$bin" serve -m "$scratch/small.gguf" --device hrx \
      --llama-server "$here/fake_backend.py" --no-mem-check --port 43124 --print-backend 2>"$scratch/err"); rc=$?
check "hrx plan: ONEBIT_STRICT_DEVICE=0 leaves it out (exit $rc)" '[ "$rc" = 0 ] && [ "$(env_of GGML_HRX_STRICT)" = - ]'
out=$(GGML_HRX_STRICT=0 "$bin" serve -m "$scratch/small.gguf" --device hrx \
      --llama-server "$here/fake_backend.py" --no-mem-check --port 43125 --print-backend 2>"$scratch/err"); rc=$?
check "hrx plan: a GGML_HRX_STRICT the caller set wins (exit $rc)" '[ "$rc" = 0 ] && [ "$(env_of GGML_HRX_STRICT)" = - ]'
out=$(env -u GGML_HRX_STRICT -u ONEBIT_STRICT_DEVICE "$bin" serve -m "$scratch/small.gguf" --device hrx \
      --llama-server "$here/fake_backend.py" --no-mem-check --port 43126 --strict-device --print-backend 2>"$scratch/err"); rc=$?
check "hrx plan: --strict-device adds the every-graph report and -lv 4 (exit $rc)" \
    '[ "$rc" = 0 ] && [ "$(env_of GGML_HRX_STRICT)" = 1 ] && [ "$(env_of GGML_HRX_REPORT)" = 2 ] && [ "$(get "d[\"argv\"][d[\"argv\"].index(\"-lv\")+1]")" = 4 ]'
out=$(env -u GGML_HRX_STRICT -u ONEBIT_STRICT_DEVICE "$bin" serve -m "$scratch/small.gguf" --device cpu \
      --llama-server "$here/fake_backend.py" --no-mem-check --port 43127 --print-backend 2>"$scratch/err"); rc=$?
check "cpu plan: no strict placement (exit $rc)" '[ "$rc" = 0 ] && [ "$(env_of GGML_HRX_STRICT)" = - ]'
"$bin" serve -m "$scratch/small.gguf" --device hrx --strict-device --no-strict-device --print-backend >"$scratch/out" 2>"$scratch/err"; rc=$?
check "--strict-device with --no-strict-device is refused (exit $rc)" '[ "$rc" != 0 ] && grep -q "pick one" "$scratch/err"'
out=$(env -u GGML_HRX_STRICT -u ONEBIT_STRICT_DEVICE "$bin" serve -m "$scratch/small.gguf" --device hrx \
      --llama-server "$here/fake_backend.py" --no-mem-check --port 43128 --print-backend-env 2>"$scratch/err"); rc=$?
check "--print-backend-env: NAME=VALUE lines, strict on HRX (exit $rc)" \
    '[ "$rc" = 0 ] && printf "%s\n" "$out" | grep -qx GGML_HRX_STRICT=1 && ! printf "%s" "$out" | grep -q "[{}]"'
out=$(GGML_HRX_STRICT=0 "$bin" serve -m "$scratch/small.gguf" --device hrx \
      --llama-server "$here/fake_backend.py" --no-mem-check --port 43129 --print-backend-env 2>"$scratch/err"); rc=$?
check "--print-backend-env: a value the caller set is left out (exit $rc)" '[ "$rc" = 0 ] && ! printf "%s" "$out" | grep -q GGML_HRX_STRICT'

# engine#715: the save-area trio is part of the *plan*, not only of serve's own children. Both Lemonade paths start
# the backend from these two outputs (the one hop from the JSON env, lemonade-hrx from the NAME=VALUE lines), and a
# caller that exports nothing is the shipped launcher's own environment.
env -u HSA_USE_SVM -u HSA_USERPTR_FOR_PAGED_MEM -u HRX_ALLOW_NO_SVM -u HRX_SVM "$bin" serve -m "$scratch/small.gguf" \
    --device hrx --llama-server "$here/fake_backend.py" --no-mem-check --port 43140 --hrx-cwsr-placement=on \
    --print-backend-env >/dev/null 2>"$scratch/gate.err"
if grep -q "no HRX_ALLOW_NO_SVM gate" "$scratch/gate.err"; then
    echo "     (this build's hrx-system has no HRX_ALLOW_NO_SVM gate: the trio is not part of the plan)"
else
    out=$(env -u HSA_USE_SVM -u HSA_USERPTR_FOR_PAGED_MEM -u HRX_ALLOW_NO_SVM -u HRX_SVM "$bin" serve \
          -m "$scratch/small.gguf" --device hrx --llama-server "$here/fake_backend.py" --no-mem-check --port 43141 \
          --print-backend 2>"$scratch/err"); rc=$?
    check "hrx plan: the save-area trio is in env (exit $rc)" '[ "$rc" = 0 ] && [ "$(env_of HSA_USE_SVM)" = 0 ] &&
        [ "$(env_of HSA_USERPTR_FOR_PAGED_MEM)" = 0 ] && [ "$(env_of HRX_ALLOW_NO_SVM)" = 1 ]'
    out=$(env -u HSA_USE_SVM -u HSA_USERPTR_FOR_PAGED_MEM -u HRX_ALLOW_NO_SVM -u HRX_SVM "$bin" serve \
          -m "$scratch/small.gguf" --device hrx --llama-server "$here/fake_backend.py" --no-mem-check --port 43142 \
          --print-backend-env 2>"$scratch/err"); rc=$?
    check "--print-backend-env: the trio as NAME=VALUE lines (exit $rc)" '[ "$rc" = 0 ] &&
        printf "%s\n" "$out" | grep -qx HSA_USE_SVM=0 &&
        printf "%s\n" "$out" | grep -qx HSA_USERPTR_FOR_PAGED_MEM=0 &&
        printf "%s\n" "$out" | grep -qx HRX_ALLOW_NO_SVM=1'
    out=$(env -u HSA_USE_SVM -u HRX_ALLOW_NO_SVM -u HRX_SVM HSA_USERPTR_FOR_PAGED_MEM=5 "$bin" serve \
          -m "$scratch/small.gguf" --device hrx --llama-server "$here/fake_backend.py" --no-mem-check --port 43143 \
          --print-backend 2>"$scratch/err"); rc=$?
    check "hrx plan: a trio value the caller set is left out, the other two still arrive (exit $rc)" \
        '[ "$rc" = 0 ] && [ "$(env_of HSA_USERPTR_FOR_PAGED_MEM)" = - ] && [ "$(env_of HSA_USE_SVM)" = 0 ] &&
         [ "$(env_of HRX_ALLOW_NO_SVM)" = 1 ]'
    out=$(env -u HSA_USE_SVM -u HSA_USERPTR_FOR_PAGED_MEM -u HRX_ALLOW_NO_SVM HRX_SVM=1 ONEBIT_HRX_NO_TRIO_OK=1 "$bin" serve \
          -m "$scratch/small.gguf" --device hrx --llama-server "$here/fake_backend.py" --no-mem-check --port 43144 \
          --print-backend 2>"$scratch/err"); rc=$?
    check "hrx plan: HRX_SVM=1 keeps the trio out of the plan too (exit $rc)" '[ "$rc" = 0 ] && [ "$(env_of HSA_USE_SVM)" = - ]'
fi

# Own-MTP drafting is opt-in (ONEBIT_DEFAULT_DRAFT=1) on hrx (docs/serve.md, "Multi-token prediction")
mplan() { env -u ONEBIT_DEFAULT_DRAFT -u ONEBIT_NO_MTP -u ONEBIT_NO_WARMUP "$bin" serve -m "$scratch/$1.gguf" --device "$2" \
          --llama-server "$here/fake_backend.py" --no-mem-check --port 43130 "${@:3}" --print-backend 2>"$scratch/err"; }
mplan_sw() { env -u ONEBIT_NO_MTP -u ONEBIT_NO_WARMUP ONEBIT_DEFAULT_DRAFT=1 "$bin" serve -m "$scratch/$1.gguf" --device "$2" \
          --llama-server "$here/fake_backend.py" --no-mem-check --port 43130 "${@:3}" --print-backend 2>"$scratch/err"; }
spec() { get '" ".join(d["argv"][i+1] for i, a in enumerate(d["argv"]) if a == "--spec-type") or "-"'; }
out=$(mplan mtp hrx); rc=$?
check "hrx plan: default is NO drafter (exit $rc, --spec-type $(spec))" \
    '[ "$rc" = 0 ] && [ "$(spec)" = - ]'
out=$(mplan mtp hrx --mtp-max 6); rc=$?
check "hrx plan: --mtp-max alone implies no own-head draft either" '[ "$rc" = 0 ] && [ "$(spec)" = - ]'
out=$(env ONEBIT_DEFAULT_DRAFT=0 "$bin" serve -m "$scratch/mtp.gguf" --device hrx --llama-server "$here/fake_backend.py" \
      --no-mem-check --port 43132 --print-backend 2>"$scratch/err"); rc=$?
check "hrx plan: ONEBIT_DEFAULT_DRAFT=0 keeps the no-drafter default (exit $rc)" '[ "$rc" = 0 ] && [ "$(spec)" = - ]'
out=$(mplan_sw mtp hrx); rc=$?
check "hrx plan: ONEBIT_DEFAULT_DRAFT=1 restores the own MTP head (exit $rc, --spec-type $(spec))" \
    '[ "$rc" = 0 ] && [ "$(spec)" = draft-mtp ] && [ "$(get "\"-md\" in d[\"argv\"]")" = False ] && grep -q "own MTP head" "$scratch/err"'
out=$(mplan_sw mtp hrx --mtp-max 6); rc=$?
check "hrx plan: --mtp-max applies to the own head (switch on)" '[ "$rc" = 0 ] && [ "$(get "d[\"argv\"][d[\"argv\"].index(\"--spec-draft-n-max\")+1]")" = 6 ]'
out=$(mplan_sw mtp hrx --no-mtp); rc=$?
check "hrx plan: --no-mtp leaves it out with switch on (exit $rc)" '[ "$rc" = 0 ] && [ "$(spec)" = - ]'
out=$(env ONEBIT_DEFAULT_DRAFT=1 ONEBIT_NO_MTP=1 "$bin" serve -m "$scratch/mtp.gguf" --device hrx \
      --llama-server "$here/fake_backend.py" --no-mem-check --port 43131 --print-backend 2>"$scratch/err"); rc=$?
check "hrx plan: ONEBIT_NO_MTP=1 leaves it out with switch on (exit $rc)" '[ "$rc" = 0 ] && [ "$(spec)" = - ]'
# engine#3792: the key is a claim. A file that declares the head with no nextn tensor behind it must
# serve without a drafter (the graph would abort on the missing block, before the port binds).
out=$(mplan_sw mtpclaim hrx); rc=$?
check "hrx plan: a declared head with no tensors drafts nothing (exit $rc, --spec-type $(spec))" \
    '[ "$rc" = 0 ] && [ "$(spec)" = - ]'
check "  and serve says the key is unbacked" \
    'grep -q "no shard carries nextn.eh_proj/enorm/hnorm" "$scratch/err"'
# engine#679: the KV cache type, passed through and never defaulted (a quantised cache is an accuracy decision)
kv() { get '" ".join(d["argv"][i+1] for i, a in enumerate(d["argv"]) if a in ("-ctk", "-ctv")) or "-"'; }
out=$(mplan mtp hrx --ctk q8_0 --ctv q8_0); rc=$?
check "hrx plan: --ctk/--ctv reach llama-server as -ctk/-ctv (exit $rc, $(kv))" \
    '[ "$rc" = 0 ] && [ "$(kv)" = "q8_0 q8_0" ]'
out=$(mplan mtp hrx --ctk q8_0); rc=$?
check "hrx plan: a quantised cache warns that FA takes f16 K/V, so attention runs on the CPU" \
    '[ "$rc" = 0 ] && grep -q "take f16 K/V only, so attention will run on the CPU" "$scratch/err"'
out=$(mplan mtp hrx --ctk f16); rc=$?
check "hrx plan: f16 asked for explicitly warns about nothing" \
    '[ "$rc" = 0 ] && ! grep -q "attention will run on the CPU" "$scratch/err"'
out=$(mplan mtp hrx); rc=$?
check "hrx plan: no KV type asked for, none passed (the default stays llama-server's f16)" \
    '[ "$rc" = 0 ] && [ "$(kv)" = "-" ] && [ "$(get "\"-ctk\" in d[\"argv\"] or \"-ctv\" in d[\"argv\"]")" = False ]'
out=$(mplan small hrx); rc=$?
check "hrx plan: no MTP head, no drafter (exit $rc)" '[ "$rc" = 0 ] && [ "$(spec)" = - ]'
out=$(mplan mtp cpu); rc=$?
check "cpu plan: no default drafter (exit $rc)" '[ "$rc" = 0 ] && [ "$(spec)" = - ]'
out=$(mplan mtp hrx --parallel 2); rc=$?
check "hrx plan: --parallel 2, no default drafter (exit $rc)" '[ "$rc" = 0 ] && [ "$(spec)" = - ]'
out=$(mplan mtp hrx --embedding); rc=$?
check "hrx plan: an embedding server, no drafter and no warmup (exit $rc)" \
    '[ "$rc" = 0 ] && [ "$(spec)" = - ] && [ "$(get "\"warmup\" in d")" = False ]'
out=$(mplan small hrx); rc=$?
check "hrx plan: warmup is serve's request" \
    '[ "$(get "d[\"warmup\"][\"path\"]")" = /v1/chat/completions ] && [ "$(get "(d[\"warmup\"][\"body\"][\"max_tokens\"], d[\"warmup\"][\"body\"][\"temperature\"], d[\"warmup\"][\"body\"][\"cache_prompt\"])")" = "(8, 0, False)" ]'
check "hrx plan: warmups = [the chat request, a 16-token /completion], warmup = the first" \
    '[ "$(get "[w[\"path\"] for w in d[\"warmups\"]]")" = "['"'"'/v1/chat/completions'"'"', '"'"'/completion'"'"']" ] && [ "$(get "d[\"warmups\"][0] == d[\"warmup\"]")" = True ] && [ "$(get "(d[\"warmups\"][1][\"body\"][\"prompt\"].count(\"a\"), d[\"warmups\"][1][\"body\"][\"n_predict\"], d[\"warmups\"][1][\"body\"][\"cache_prompt\"])")" = "(16, 0, False)" ]'
out=$(ONEBIT_NO_WARMUP=1 "$bin" serve -m "$scratch/small.gguf" --device hrx --llama-server "$here/fake_backend.py" \
      --no-mem-check --port 43132 --print-backend 2>"$scratch/err"); rc=$?
check "hrx plan: ONEBIT_NO_WARMUP=1, no warmup (exit $rc)" '[ "$rc" = 0 ] && [ "$(get "\"warmup\" in d or \"warmups\" in d")" = False ]'
# engine#1539: the two warm-ups are not interchangeable (the first samples, the second does not), so which one a
# model cannot survive is now a selector rather than a rebuild. ONEBIT_WARMUP picks them; "none" is the spelling
# ONEBIT_NO_WARMUP already had, and an unknown value keeps the shipped pair rather than silently sending none.
for _sel in long short; do
    out=$(ONEBIT_WARMUP=$_sel "$bin" serve -m "$scratch/small.gguf" --device hrx --llama-server "$here/fake_backend.py" \
          --no-mem-check --port 43133 --print-backend 2>"$scratch/err"); rc=$?
    if [ "$_sel" = long ]; then _want=/v1/chat/completions; else _want=/completion; fi
    # A join, not print(list): python renders a one-element list as ['/completion'], quotes included, and comparing
    # against a bare [$_want] is a test that fails on a correct plan (found by running it).
    _got=$(get "' '.join(w[\"path\"] for w in d[\"warmups\"])")
    _mirrors=$(get "d[\"warmup\"] == d[\"warmups\"][0]")
    check "hrx plan: ONEBIT_WARMUP=$_sel sends only $_want (exit $rc)" \
        '[ "$rc" = 0 ] && [ "$_got" = "$_want" ] && [ "$_mirrors" = True ]'
done
out=$(ONEBIT_WARMUP=none "$bin" serve -m "$scratch/small.gguf" --device hrx --llama-server "$here/fake_backend.py" \
      --no-mem-check --port 43134 --print-backend 2>"$scratch/err"); rc=$?
check "hrx plan: ONEBIT_WARMUP=none, no warmup (exit $rc)" '[ "$rc" = 0 ] && [ "$(get "\"warmup\" in d or \"warmups\" in d")" = False ]'
out=$(ONEBIT_WARMUP=bogus "$bin" serve -m "$scratch/small.gguf" --device hrx --llama-server "$here/fake_backend.py" \
      --no-mem-check --port 43135 --print-backend 2>"$scratch/err"); rc=$?
check "hrx plan: an unknown ONEBIT_WARMUP keeps the shipped pair (exit $rc)" \
    '[ "$rc" = 0 ] && [ "$(get "len(d[\"warmups\"])")" = 2 ]'
# DECODE-BW: a speculating backend decodes the last token of a request without a draft, and that plain one-token step
# builds a host layout the verify pass does not use (Qwen3.8-27B Q4_K_M: ~5.6 GB, 10 s, inside a client request).
# The third warm-up (n_predict 2) makes that step at load; only plans that speculate carry it.
out=$(mplan mtp hrx); rc=$?
check "hrx plan, default (no drafting): warmups = the pair only (exit $rc)" \
    '[ "$rc" = 0 ] && [ "$(get "len(d[\"warmups\"])")" = 2 ]'
out=$(mplan_sw mtp hrx); rc=$?
check "hrx plan, own MTP head (switch on): warmups = the pair + a 2-token /completion (exit $rc)" \
    '[ "$rc" = 0 ] && [ "$(get "len(d[\"warmups\"])")" = 3 ] && [ "$(get "(d[\"warmups\"][2][\"path\"], d[\"warmups\"][2][\"body\"][\"n_predict\"], d[\"warmups\"][2][\"body\"][\"prompt\"].count(\"a\"))")" = "('"'"'/completion'"'"', 2, 16)" ]'
out=$(ONEBIT_WARMUP=spec mplan_sw mtp hrx); rc=$?
check "hrx plan, own MTP head (switch on): ONEBIT_WARMUP=spec sends only the 2-token request (exit $rc)" \
    '[ "$rc" = 0 ] && [ "$(get "[(w[\"path\"], w[\"body\"][\"n_predict\"]) for w in d[\"warmups\"]]")" = "[('"'"'/completion'"'"', 2)]" ]' 
out=$(ONEBIT_WARMUP=spec "$bin" serve -m "$scratch/small.gguf" --device hrx --llama-server "$here/fake_backend.py" \
      --no-mem-check --port 43136 --print-backend 2>"$scratch/err"); rc=$?
check "hrx plan without a drafter: ONEBIT_WARMUP=spec selects nothing (exit $rc)" \
    '[ "$rc" = 0 ] && [ "$(get "\"warmup\" in d or \"warmups\" in d")" = False ]'
out=$(mplan small cpu); rc=$?
check "cpu plan: no warmup (exit $rc)" '[ "$rc" = 0 ] && [ "$(get "\"warmup\" in d")" = False ]'

# engine#3851: serve requests portable F16 materialisation and warns about measured quality.
out=$("$bin" serve -m "$scratch/fp4.gguf" --device cpu --llama-server "$here/fake_backend.py" --no-mem-check \
      --port 43137 --print-backend 2>"$scratch/err"); rc=$?
check "a ROCmFP4 file plans --dequant-rocmfp4 f16 (exit $rc)" \
    '[ "$rc" = 0 ] && [ "$(get "d[\"argv\"][d[\"argv\"].index(\"--dequant-rocmfp4\")+1]")" = f16 ]'
check "  and warns how far below the 95 % bar, naming both types once" \
    '[ "$(grep -c "below this engine.s 95 % same-top-1 bar" "$scratch/err")" = 1 ] && grep -q "87.4 %" "$scratch/err" && grep -q "ggml type 100 x1, 101 x1" "$scratch/err"'
out=$("$bin" serve -m "$scratch/small.gguf" --device cpu --llama-server "$here/fake_backend.py" --no-mem-check \
      --port 43138 --print-backend 2>"$scratch/err"); rc=$?
check "a file without ROCmFP4 tensors gets no flag and no warning (exit $rc)" \
    '[ "$rc" = 0 ] && [ "$(get "\"--dequant-rocmfp4\" in d[\"argv\"]")" = False ] && ! grep -q ROCmFP4 "$scratch/err"'

# A later-only FP4 split needs writable storage even if a recipe or the environment requests mmap.
python3 - "$bin" "$scratch" "$here/fake_backend.py" <<'PY_FP4' || fail=1
import json, os, pathlib, subprocess, sys
binary, scratch, backend = sys.argv[1:]
root = pathlib.Path(scratch)
late = "late-00001-of-00002"
recipe = root / "load-mode.json"
recipe.write_text(json.dumps({"recipes": [{"id": "mmap", "args": ["-lm", "mmap"], "measured": "fixture"}]}))
for target, draft, mode in [(late, "", "mmap"), ("small", late, "auto"), ("fp4", late, None), ("small", "", None)]:
    args = [binary, "serve", "-m", str(root / (target + ".gguf")), "--device", "cpu", "--no-mem-check",
            "--llama-server", backend, "--print-backend", "--recipes", str(recipe)]
    if draft:
        args += ["--dflash", str(root / (draft + ".gguf"))]
    env = os.environ.copy()
    env.pop("LLAMA_ARG_LOAD_MODE", None)
    if mode:
        env["LLAMA_ARG_LOAD_MODE"] = mode
    argv = json.loads(subprocess.check_output(args, env=env))["argv"]
    modes = [argv[i+1] for i, a in enumerate(argv) if a in ("-lm", "--load-mode")]
    if late in (target, draft):
        assert modes == ["none"] and argv.count("--dequant-rocmfp4") == 1, argv
    else:
        assert modes == ["mmap"] and "--dequant-rocmfp4" not in argv, argv
print("ok   late-only ROCmFP4 target and draft select one writable load mode")
(root / "late-00002-of-00002.gguf").unlink()
for target, draft in [(late, ""), ("small", late)]:
    args = [binary, "serve", "-m", str(root / (target + ".gguf")), "--device", "cpu",
            "--llama-server", backend, "--print-backend"]
    if draft:
        args += ["--dflash", str(root / (draft + ".gguf"))]
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode != 0 and "incomplete GGUF tensor directory" in result.stderr, result
print("ok   incomplete target and draft splits refused before admission")
PY_FP4

if [ -r /proc/meminfo ]; then
    "$bin" serve -m "$scratch/huge.gguf" --device cpu --port 43121 --llama-server "$here/fake_backend.py" \
        --print-backend >"$scratch/out" 2>"$scratch/err"; rc=$?
    check "a model that does not fit exits 3 (exit $rc)" '[ "$rc" = 3 ] && [ ! -s "$scratch/out" ] && grep -q "does not fit" "$scratch/err"'
fi

exit $fail
