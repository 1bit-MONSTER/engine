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
# GLM-5.3 / GLM-5.3-Flash source-vector golden renders + exact official token ids.
#   1. asserts each fixture's template bytes/template_sha256/provenance.official_files.chat_template.jinja
#      equal the shipped config/templates/ file (the same bytes serve passes as --chat-template);
#   2. decompresses the checked-in official tokenizer.json.gz into a private temp dir and asserts its
#      sha256 equals the official tokenizer.json sha pinned in both fixtures' provenance;
#   3. runs npu_template_test on the source-vector fixtures with that tokenizer: production
#      app/unified_prompt.h build_chat_prompt -> request_template_vars/messages_for_template ->
#      npu::render_chat_template, then npu::Tokenizer::encode, comparing prompt bytes + prompt sha256 +
#      exact integer token ids (fail on the first differing index, with ids and pieces).
#
# usage: tests/glm_template_render.sh path/to/npu_template_test
set -uo pipefail
bin=${1:?usage: glm_template_render.sh path/to/npu_template_test}
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
python3 - "$root" "$scratch" <<'PY'
import gzip, hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1]); scratch = pathlib.Path(sys.argv[2])
pairs = [
    ("config/templates/glm-5.3-flash.chat_template.jinja", "tests/data/source_vectors/glm/glm-5.3-flash.json",
     "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4"),
    ("config/templates/glm-5.3.chat_template.jinja", "tests/data/source_vectors/glm/glm-5.3.json",
     "0e2b6268ac54f04d2bc1157e8cfb896cb66f25c0b5e319ea12e56014c3914f24"),
]
tok_sha = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
for tpl_rel, fix_rel, official_sha in pairs:
    tpl = (root / tpl_rel).read_bytes()
    fix = json.loads((root / fix_rel).read_text())
    sha = hashlib.sha256(tpl).hexdigest()
    assert sha == official_sha, (tpl_rel, sha)
    assert sha == fix["template_sha256"], (fix_rel, "template_sha256")
    assert tpl.decode() == fix["template"], (fix_rel, "template bytes")
    assert fix["provenance"]["official_files"]["chat_template.jinja"] == sha, (fix_rel, "provenance template sha")
    assert fix["provenance"]["official_files"]["tokenizer.json"] == tok_sha, (fix_rel, "provenance tokenizer sha")
    assert fix["provenance"]["tokenizer"]["sha256"] == tok_sha, (fix_rel, "tokenizer sha")
    gz = root / fix["provenance"]["tokenizer"]["file"]
    assert hashlib.sha256(gz.read_bytes()).hexdigest() == fix["provenance"]["tokenizer"]["gzip_sha256"], (fix_rel, "gzip sha")
    print("ok  ", fix_rel, "template sha", sha[:12], "matches shipped", tpl_rel)
out = scratch / "tokenizer.json"
with gzip.open(root / "tests/data/source_vectors/glm/tokenizer.json.gz", "rb") as fi, open(out, "wb") as fo:
    while True:
        b = fi.read(1 << 20)
        if not b: break
        fo.write(b)
sha = hashlib.sha256(out.read_bytes()).hexdigest()
assert sha == tok_sha, ("decompressed tokenizer sha", sha)
print("ok   decompressed official tokenizer.json sha256", sha[:12], "matches provenance")
PY
rc=$?
if [ "$rc" != 0 ]; then echo "FAIL fixture/provenance checks"; exit 1; fi
"$bin" "$root/tests/data/source_vectors/glm/glm-5.3-flash.json" \
       "$root/tests/data/source_vectors/glm/glm-5.3.json" \
       --tokenizer "$scratch/tokenizer.json"
