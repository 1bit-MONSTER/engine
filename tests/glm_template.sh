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
# GLM-5.3 / GLM-5.3-Flash official chat template override (app/glm_chat_template.h, config/templates/).
#   - the authors' templates are shipped verbatim with their licences and provenance (MIT for Flash,
#     the GLM-5.3 License for GLM-5.3);
#   - serve passes the authors' template to llama-server (--chat-template) for glm5-next and glm-dsa
#     when the GGUF's embedded template differs from the authors' sha256, and leaves other
#     architectures untouched;
#   - the served template sha256 is the authors' digest (the template-pin line names it);
#   - a GGUF already carrying the authors' exact bytes gets no override;
#   - template pins compare against the served digest; --template-pin-strict still refuses a mismatch.
#
# usage: tests/glm_template.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: glm_template.sh path/to/1bit}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

flash_tpl="$root/config/templates/glm-5.3-flash.chat_template.jinja"
glm53_tpl="$root/config/templates/glm-5.3.chat_template.jinja"
flash_sha=2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4
glm53_sha=0e2b6268ac54f04d2bc1157e8cfb896cb66f25c0b5e319ea12e56014c3914f24

check "authors' GLM-5.3-Flash template is shipped verbatim (sha256 $flash_sha)" \
  '[ "$(sha256sum "$flash_tpl" 2>/dev/null | cut -d" " -f1)" = "$flash_sha" ]'
check "authors' GLM-5.3 template is shipped verbatim (sha256 $glm53_sha)" \
  '[ "$(sha256sum "$glm53_tpl" 2>/dev/null | cut -d" " -f1)" = "$glm53_sha" ]'
check "GLM-5.3-Flash MIT licence shipped (Z.AI copyright)" \
  'grep -q "MIT License" "$root/config/templates/GLM-5.3-Flash.LICENSE" && grep -q "Copyright (c) 2026 Z.AI" "$root/config/templates/GLM-5.3-Flash.LICENSE"'
check "GLM-5.3 licence shipped (GLM-5.3 License, Z.AI copyright)" \
  'grep -q "GLM-5.3 License" "$root/config/templates/GLM-5.3.LICENSE" && grep -q "Copyright (c) 2026 Z.AI" "$root/config/templates/GLM-5.3.LICENSE"'

# Header-only GGUF fixtures: an older embedded template (the stale revision), the authors' exact
# template, and a qwen3 model that must not be touched.
python3 - "$scratch" "$flash_tpl" "$glm53_tpl" <<'PY'
import struct, sys, pathlib
scratch = pathlib.Path(sys.argv[1])
flash = pathlib.Path(sys.argv[2]).read_text()
glm53 = pathlib.Path(sys.argv[3]).read_text()
stale = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
def u32(k, v): return s(k) + struct.pack("<I", 4) + struct.pack("<I", v)
def st(k, v): return s(k) + struct.pack("<I", 8) + s(v)
def write(name, arch, tpl, extra=()):
    base = [st("general.architecture", arch), u32(f"{arch}.block_count", 46), u32(f"{arch}.context_length", 4096),
            u32(f"{arch}.embedding_length", 4096), u32(f"{arch}.attention.head_count", 64),
            u32(f"{arch}.attention.head_count_kv", 1)]
    if tpl is not None: base.append(st("tokenizer.chat_template", tpl))
    base += list(extra)
    with open(scratch / (name + ".gguf"), "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(base)) + b"".join(base))
write("flash-stale", "glm5-next", stale)
write("flash-official", "glm5-next", flash)
write("glm53-stale", "glm-dsa", stale)
write("qwen3", "qwen3", stale)
PY

run() { # prints stdout (JSON plan) and stderr separately
  local model=$1; shift
  "$bin" serve -m "$scratch/$model.gguf" --device cpu --llama-server "$here/fake_backend.py" \
      --no-mem-check --port 0 --print-backend "$@" >"$scratch/out.json" 2>"$scratch/err"
}
tpl_arg() { # <template file>
  python3 - "$scratch/out.json" "$1" <<'PY'
import hashlib, json, sys
plan = json.load(open(sys.argv[1]))
want = hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest()
argv = plan.get("argv", [])
hits = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--chat-template"]
if len(hits) != 1:
    print("count", len(hits)); sys.exit(1)
got = hashlib.sha256(hits[0].encode()).hexdigest()
print(got)
sys.exit(0 if got == want else 1)
PY
}

fixture_check() { # <plan.json> <source_vector_fixture.json> <shipped_template_file>
python3 - "$1" "$2" "$3" <<'PYF'
import hashlib, json, sys
plan = json.load(open(sys.argv[1])); fix = json.load(open(sys.argv[2]))
argv = plan.get("argv", [])
hits = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--chat-template"]
tpl = open(sys.argv[3], "rb").read().decode()
if len(hits) != 1: print("served --chat-template count", len(hits)); sys.exit(1)
served = hits[0]
sha = hashlib.sha256(served.encode()).hexdigest()
ok = (served == fix["template"] == tpl and
      sha == fix["template_sha256"] ==
      fix["provenance"]["official_files"]["chat_template.jinja"] ==
      hashlib.sha256(tpl.encode()).hexdigest())
if not ok:
    print("served/shipped/fixture mismatch", sha[:12], fix["template_sha256"][:12])
sys.exit(0 if ok else 1)
PYF
}

has() { grep -q -- "$1" "$2"; }
hasnt() { ! grep -q -- "$1" "$2"; }
report() { if "$@"; then echo "ok   $3"; else echo "FAIL $3"; fail=1; fi; }

run flash-stale; rc=$?
got=$(tpl_arg "$flash_tpl" 2>/dev/null); trc=$?
if fixture_check "$scratch/out.json" "$root/tests/data/source_vectors/glm/glm-5.3-flash.json" "$flash_tpl"; then fok=1; else fok=0; fi
if [ "$rc" = 0 ] && [ "$trc" = 0 ] && [ "$fok" = 1 ] && has "chat template override: glm5-next -> authors' zai-org/GLM-5.3-Flash" "$scratch/err" && has "template sha256=$flash_sha" "$scratch/err"; then
    echo "ok   glm5-next stale GGUF: serve passes the authors' GLM-5.3-Flash template (bytes sha $got, log line, pin sha)"
else
    echo "FAIL glm5-next stale GGUF: override missing or wrong (run rc=$rc, template bytes rc=$trc, fixture tie=$fok, got=$got)"; fail=1
fi

run glm53-stale; rc=$?
got=$(tpl_arg "$glm53_tpl" 2>/dev/null); trc=$?
if fixture_check "$scratch/out.json" "$root/tests/data/source_vectors/glm/glm-5.3.json" "$glm53_tpl"; then fok=1; else fok=0; fi
if [ "$rc" = 0 ] && [ "$trc" = 0 ] && [ "$fok" = 1 ] && has "chat template override: glm-dsa -> authors' zai-org/GLM-5.3" "$scratch/err" && has "template sha256=$glm53_sha" "$scratch/err"; then
    echo "ok   glm-dsa stale GGUF: serve passes the authors' GLM-5.3 template (bytes sha $got, log line, pin sha)"
else
    echo "FAIL glm-dsa stale GGUF: override missing or wrong (run rc=$rc, template bytes rc=$trc, fixture tie=$fok, got=$got)"; fail=1
fi

run flash-official; rc=$?
if [ "$rc" = 0 ] && hasnt "chat template override" "$scratch/err" && has "template sha256=$flash_sha" "$scratch/err"; then
    echo "ok   glm5-next GGUF already carrying the authors' exact template: no override, pin sha matches"
else
    echo "FAIL glm5-next GGUF carrying the authors' template was overridden or sha wrong (rc=$rc)"; fail=1
fi

run qwen3; rc=$?
if [ "$rc" = 0 ] && hasnt "chat template override" "$scratch/err" && python3 -c 'import json,sys; sys.exit(0 if "--chat-template" not in json.load(open(sys.argv[1]))["argv"] else 1)' "$scratch/out.json"; then
    echo "ok   non-GLM architecture: no --chat-template injected and no override line"
else
    echo "FAIL non-GLM architecture was changed (rc=$rc)"; fail=1
fi

printf '{"pins": {"flash-stale": {"sha256": "%s", "source": "zai-org/GLM-5.3-Flash"}}}\n' "$flash_sha" > "$scratch/pins-ok.json"
run flash-stale --template-pin "$scratch/pins-ok.json"; rc=$?
if [ "$rc" = 0 ] && hasnt "warning: template pin" "$scratch/err"; then
    echo "ok   a pin naming the authors' served digest matches silently"
else
    echo "FAIL a pin naming the authors' served digest did not match silently (rc=$rc)"; fail=1
fi

printf '{"pins": {"flash-stale": {"sha256": "%s", "source": "stale"}}}\n' \
  "0000000000000000000000000000000000000000000000000000000000000000" > "$scratch/pins-bad.json"
run flash-stale --template-pin "$scratch/pins-bad.json" --template-pin-strict; rc=$?
if [ "$rc" = 1 ] && has "template pin: flash-stale (flash-stale) expects 0000000000000000000000000000000000000000000000000000000000000000, the model carries $flash_sha" "$scratch/err"; then
    echo "ok   --template-pin-strict refuses a pin against the stale digest"
else
    echo "FAIL --template-pin-strict did not refuse the stale digest (rc=$rc)"; fail=1
fi

# Explicit request fields win over the template default: the shipped templates default clear_thinking
# to false and read reasoning_effort/clear_thinking from chat_template_kwargs; the golden render rows
# (tests/data/templates/glm53_flash.json, glm53.json) pin the exact bytes against Jinja2 for both the
# defaults and explicit clear_thinking=true / reasoning_effort=low / invalid inputs.
if has "set clear_thinking = clear_thinking if clear_thinking is defined else false" "$flash_tpl" && \
   has "set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined" "$flash_tpl"; then
    echo "ok   shipped Flash template follows the authors' clear_thinking default false and reasoning_effort fallback"
else
    echo "FAIL shipped Flash template defaults"; fail=1
fi
if has "set clear_thinking = clear_thinking if clear_thinking is defined else false" "$glm53_tpl" && \
   has "set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined" "$glm53_tpl"; then
    echo "ok   shipped GLM-5.3 template follows the authors' clear_thinking default false and reasoning_effort fallback"
else
    echo "FAIL shipped GLM-5.3 template defaults"; fail=1
fi

exit $fail
