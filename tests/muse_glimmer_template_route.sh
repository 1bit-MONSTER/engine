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
# The template a Muse-Glimmer GGUF is SERVED with is the authors' official template (app/chat_template_override.h,
# docs/serve.md "Chat template"). Both published catalogue rows embed stale templates: unsloth's lacks the
# response_format schema instruction and the Reasoning effort -> Reasoning strength system normalisation; ggml-org's
# older revision lacks response_format. serve hands the llama-server child the authors' 10,621 B template instead.
# The row reads the plan serve really starts (--print-backend), takes the template the child would render -- the one
# on its command line, else the GGUF's own stale one -- and renders the official vectors with it. So the row is red
# wherever the child would still get a stale row template.
#   - both catalogue rows (their actual stale templates embedded): the child's template is
#     config/templates/muse-glimmer.jinja byte for byte and passes the official vectors,
#   - a template the user named (LLAMA_ARG_CHAT_TEMPLATE_FILE or LLAMA_ARG_CHAT_TEMPLATE) wins: serve adds none,
#   - another architecture keeps its own template: serve adds none.
# No model, no device, no port: every case ends in the plan.
#
# usage: tests/muse_glimmer_template_route.sh path/to/1bit path/to/muse_glimmer_template_test tests/data/muse-glimmer
set -uo pipefail

bin=${1:?usage: muse_glimmer_template_route.sh 1bit muse_glimmer_template_test DATA}
tester=${2:?usage: muse_glimmer_template_route.sh 1bit muse_glimmer_template_test DATA}
data=${3:?usage: muse_glimmer_template_route.sh 1bit muse_glimmer_template_test DATA}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
tpl="$root/config/templates/muse-glimmer.jinja"
want_sha=a76e17585a2ec4f00a4a398a17c9cdf9b9d8a870d5939e21c7ea0b234b92df99
want_lic_sha=cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30
command -v python3 >/dev/null || { echo "muse_glimmer_template_route: python3 is needed to write a GGUF header"; exit 1; }
scratch=$(mktemp -d "${TMPDIR:-/tmp}/muse-template.XXXXXX") || { echo "muse_glimmer_template_route: no temp dir"; exit 1; }
trap 'rm -rf "$scratch"' EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

check "authors' Muse-Glimmer template is shipped verbatim (sha256 $want_sha)" \
    '[ -f "$tpl" ] && [ "$(sha256sum "$tpl" | cut -d" " -f1)" = "$want_sha" ]'
check "Apache-2.0 licence shipped in full (sha256 $want_lic_sha)" \
    '[ -f "$root/config/templates/Muse-Glimmer.LICENSE" ] && [ "$(sha256sum "$root/config/templates/Muse-Glimmer.LICENSE" | cut -d" " -f1)" = "$want_lic_sha" ] && grep -q "Apache License" "$root/config/templates/Muse-Glimmer.LICENSE" && grep -q "Version 2.0" "$root/config/templates/Muse-Glimmer.LICENSE"'

# Header-only GGUFs for both catalogue rows, carrying each row's actual stale template, plus a non-Muse architecture.
python3 - "$scratch" "$data/stale_templates.json" "$data/other_templates.json" <<'PY'
import json, struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
def st(k, v): return s(k) + struct.pack("<I", 8) + s(v)
def write(path, arch, tpl):
    kv = [st("general.architecture", arch), st("tokenizer.chat_template", tpl)]
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))
stale = json.load(open(sys.argv[2]))
for name, row in stale.items():
    write(f"{sys.argv[1]}/{name}.gguf", "muse-glimmer", row["template"])
    open(f"{sys.argv[1]}/{name}.embedded.jinja", "w", encoding="utf-8", newline="").write(row["template"])
other = json.load(open(sys.argv[3]))
for name, row in other.items():
    write(f"{sys.argv[1]}/{name}.gguf", "muse-glimmer", row["template"])
    open(f"{sys.argv[1]}/{name}.embedded.jinja", "w", encoding="utf-8", newline="").write(row["template"])
stand_in = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
write(f"{sys.argv[1]}/qwen3.gguf", "qwen3", stand_in)
open(f"{sys.argv[1]}/qwen3.embedded.jinja", "w", encoding="utf-8", newline="").write(stand_in)
PY

plan() { local model=$1; shift; env "$@" "$bin" serve -m "$scratch/$model.gguf" --device cpu \
    --llama-server "$here/fake_backend.py" --no-mem-check --port 43197 --print-backend \
    >"$scratch/plan.json" 2>"$scratch/err"; }
child_template() { python3 - "$scratch/plan.json" "$scratch/$1.embedded.jinja" "$scratch/child.jinja" <<'PY'
import json, sys
argv = json.load(open(sys.argv[1]))["argv"]
hits = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--chat-template"]
if len(hits) > 1:
    print("multiple --chat-template arguments", len(hits)); sys.exit(1)
tpl = hits[0] if hits else open(sys.argv[2], encoding="utf-8").read()
open(sys.argv[3], "w", encoding="utf-8", newline="").write(tpl)
PY
}
has_override() { python3 -c 'import json,sys; sys.exit(0 if "--chat-template" in json.load(open(sys.argv[1]))["argv"] else 1)' "$scratch/plan.json"; }

for row in Muse-Glimmer-30B-GGUF Muse-Glimmer-30B-Loom; do
    plan "$row"; rc=$?
    check "$row: serve plans a child (exit $rc)" '[ "$rc" = 0 ]'
    check "$row: serve passes --chat-template once" '[ "$(python3 -c "import json,sys; a=json.load(open(sys.argv[1]))[\"argv\"]; print(sum(1 for x in a if x==\"--chat-template\"))" "$scratch/plan.json")" = 1 ]'
    child_template "$row"; trc=$?
    check "$row: the child template is config/templates/muse-glimmer.jinja, byte for byte (sha256)" \
        '[ "$trc" = 0 ] && [ "$(sha256sum <"$scratch/child.jinja" | cut -d" " -f1)" = "$want_sha" ]'
    "$tester" --data "$data" --template "$scratch/child.jinja" >"$scratch/render" 2>&1; rc=$?
    if [ "$rc" = 0 ]; then echo "ok   $row: the child template passes the official Muse-Glimmer vectors"; else echo "FAIL $row: the child template fails the official Muse-Glimmer vectors (rc=$rc)"; sed 's/^/    /' "$scratch/render" | head -20; fail=1; fi
    check "$row: the print path stays quiet about it (the plan's argv says it)" '! grep -q "chat template:" "$scratch/err"'
done

# Muse-Glimmer-1.5-30B shares general.architecture = muse-glimmer but ships a different, correct 17,034 B template
# (sha256 ea996e9c...). The override is gated on the two known stale 30B row digests, so 1.5 must keep its own template.
plan Muse-Glimmer-1.5-30B; rc=$?
check "Muse-Glimmer-1.5-30B: serve plans a child (exit $rc)" '[ "$rc" = 0 ]'
check "Muse-Glimmer-1.5-30B: shares arch but gets no --chat-template override" '! has_override'
child_template Muse-Glimmer-1.5-30B; trc=$?
check "Muse-Glimmer-1.5-30B: the child keeps its embedded 1.5 template (sha256 ea996e9c...)"     '[ "$trc" = 0 ] && [ "$(sha256sum <"$scratch/child.jinja" | cut -d" " -f1)" = "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3" ]'

echo '{{ "user template" }}' >"$scratch/user.jinja"
plan Muse-Glimmer-30B-GGUF LLAMA_ARG_CHAT_TEMPLATE_FILE="$scratch/user.jinja"; rc=$?
check "LLAMA_ARG_CHAT_TEMPLATE_FILE wins: serve adds no template (exit $rc)" '[ "$rc" = 0 ] && ! has_override'
plan Muse-Glimmer-30B-GGUF LLAMA_ARG_CHAT_TEMPLATE='{{ "user template" }}'; rc=$?
check "LLAMA_ARG_CHAT_TEMPLATE wins: serve adds no template (exit $rc)" '[ "$rc" = 0 ] && ! has_override'
plan qwen3; rc=$?
check "another architecture keeps its GGUF's template (exit $rc)" '[ "$rc" = 0 ] && ! has_override'

[ "$fail" = 0 ] && echo "muse_glimmer_template_route: all ok"
exit "$fail"
