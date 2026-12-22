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
# The template a deepseek4 GGUF is SERVED with encodes deepseek-ai's own test vectors (app/chat_template_override.h,
# docs/serve.md "Chat template"). The published DeepSeek-V4 GGUFs embed a template that does not; serve hands the
# llama-server child ours instead. The row reads the plan serve really starts (--print-backend), takes the template
# the child would render -- the one on its command line, else the GGUF's own -- and renders the vectors with it
# (deepseek4_template_test --template). So the row is red wherever the child would still get the GGUF's template.
#   - a deepseek4 GGUF: the child's template is config/templates/deepseek4.jinja byte for byte, and it passes
#     vectors 1 and 2 (whole conversation, serving prompt, and the request-field cases),
#   - a template the user named (LLAMA_ARG_CHAT_TEMPLATE_FILE or LLAMA_ARG_CHAT_TEMPLATE) wins: serve adds none,
#   - another architecture keeps its own template: serve adds none.
# No model, no device, no port: every case ends in the plan.
#
# usage: tests/deepseek4_template_route.sh path/to/1bit path/to/deepseek4_template_test tests/data/deepseek4 TOKENIZER.json
set -uo pipefail

bin=${1:?usage: deepseek4_template_route.sh 1bit deepseek4_template_test DATA TOKENIZER}
tester=${2:?usage: deepseek4_template_route.sh 1bit deepseek4_template_test DATA TOKENIZER}
data=${3:?usage: deepseek4_template_route.sh 1bit deepseek4_template_test DATA TOKENIZER}
tokenizer=${4:?usage: deepseek4_template_route.sh 1bit deepseek4_template_test DATA TOKENIZER}
here=$(cd "$(dirname "$0")" && pwd)
command -v python3 >/dev/null || { echo "deepseek4_template_route: python3 is needed to write a GGUF header"; exit 1; }
scratch=$(mktemp -d "${TMPDIR:-/tmp}/ds4-template.XXXXXX") || { echo "deepseek4_template_route: no temp dir"; exit 1; }
trap 'rm -rf "$scratch"' EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

# Fixtures: header-only GGUFs. The deepseek4 one embeds a stand-in template in the GGUF's place (what the published
# files do is the subject of the row, not their bytes): rendered as is, it cannot pass the vectors.
python3 - "$scratch" <<'PY'
import struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
def st(k, v): return s(k) + struct.pack("<I", 8) + s(v)
stand_in = ('{{ bos_token }}{% for m in messages %}{% if m["role"] == "user" %}<｜User｜>{{ m["content"] }}'
            '{% elif m["role"] == "assistant" %}<｜Assistant｜>{{ m["content"] }}<｜end▁of▁sentence｜>'
            '{% else %}{{ m["content"] }}{% endif %}{% endfor %}')
for name, arch in (("ds4", "deepseek4"), ("qwen", "qwen3")):
    kv = [st("general.architecture", arch), st("tokenizer.chat_template", stand_in)]
    with open(f"{sys.argv[1]}/{name}.gguf", "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))
open(f"{sys.argv[1]}/stand_in.jinja", "w", encoding="utf-8").write(stand_in)
PY

# plan MODEL [ENV...]: serve's plan for MODEL as JSON in $scratch/plan.json
plan() { local model=$1; shift; env "$@" "$bin" serve -m "$scratch/$model.gguf" --device cpu \
    --llama-server "$here/fake_backend.py" --no-mem-check --port 43196 --print-backend \
    >"$scratch/plan.json" 2>"$scratch/err"; }
# child_template OUT: the template the child renders -- its --chat-template, else the GGUF's (the stand-in)
child_template() { python3 - "$scratch/plan.json" "$scratch/stand_in.jinja" "$1" <<'PY'
import json, sys
argv = json.load(open(sys.argv[1]))["argv"]
tpl = argv[argv.index("--chat-template") + 1] if "--chat-template" in argv else open(sys.argv[2], encoding="utf-8").read()
open(sys.argv[3], "w", encoding="utf-8", newline="").write(tpl)
PY
}
has_override() { python3 -c 'import json,sys; sys.exit(0 if "--chat-template" in json.load(open(sys.argv[1]))["argv"] else 1)' "$scratch/plan.json"; }

plan ds4; rc=$?
check "a deepseek4 GGUF plans a child (exit $rc)" '[ "$rc" = 0 ]'
child_template "$scratch/child.jinja"
check "the child's template is config/templates/deepseek4.jinja, byte for byte (sha256)" \
    '[ "$(sha256sum <"$scratch/child.jinja" | cut -d" " -f1)" = "$(sha256sum <"$here/../config/templates/deepseek4.jinja" | cut -d" " -f1)" ]'
"$tester" --data "$data" --tokenizer "$tokenizer" --template "$scratch/child.jinja" >"$scratch/render" 2>&1; rc=$?
sed 's/^/    /' "$scratch/render"
[ "$rc" = 77 ] && { echo "skip: this build has no chat-template renderer (ONEBIT_JINJA=OFF)"; exit 77; }
check "the deepseek4 child's template encodes deepseek-ai's vectors 1 and 2 (exit $rc)" '[ "$rc" = 0 ]'
check "the print path stays quiet about it (the plan's argv says it)" '! grep -q "chat template:" "$scratch/err"'

echo '{{ "user template" }}' >"$scratch/user.jinja"
plan ds4 LLAMA_ARG_CHAT_TEMPLATE_FILE="$scratch/user.jinja"; rc=$?
check "LLAMA_ARG_CHAT_TEMPLATE_FILE wins: serve adds no template (exit $rc)" '[ "$rc" = 0 ] && ! has_override'
plan ds4 LLAMA_ARG_CHAT_TEMPLATE='{{ "user template" }}'; rc=$?
check "LLAMA_ARG_CHAT_TEMPLATE wins: serve adds no template (exit $rc)" '[ "$rc" = 0 ] && ! has_override'
plan qwen; rc=$?
check "another architecture keeps its GGUF's template (exit $rc)" '[ "$rc" = 0 ] && ! has_override'

[ "$fail" = 0 ] && echo "deepseek4_template_route: all ok"
exit "$fail"
