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
# `1bit models installed` reads <models>/models.json, the per-stick record `1bit-model-get` writes (engine#4058):
# which buckets the machine carries, whether the image shipped each one or a fetch put it there, and where the bytes
# came from. The origin phrase is the one the appliance's `1bit-models-verify` prints, computed here from the record's
# own fields, so the two tools say the same words about the same stick.
#
# usage: models_installed_test.sh <path to 1bit>
set -u
bin=${1:?usage: models_installed_test.sh <1bit>}
work=$(mktemp -d "${TMPDIR:-/tmp}/1bit-models-installed.XXXXXX") || exit 1
trap 'rm -rf "$work"' EXIT INT TERM
fail=0
ok()   { printf 'ok   %s\n' "$1"; }
bad()  { printf 'FAIL %s\n' "$1"; fail=1; }
check() { [ "$2" = "$3" ] && ok "$1" || bad "$1 (got '$2', want '$3')"; }
has()  { case "$2" in *"$3"*) ok "$1" ;; *) bad "$1 (no '$3' in '$2')" ;; esac; }
run() { out=$("$@" 2>&1); rc=$?; }

# 1. no record at all: a machine that has fetched nothing says so, and --json is an empty list
mkdir -p "$work/none"
run "$bin" models installed --models-dir "$work/none"
check "no record exits 0" "$rc" 0
has "and names the path it looked for" "$out" "models.json"
run "$bin" models installed --models-dir "$work/none" --json
check "no record in JSON is exit 0" "$rc" 0
check "and an empty array" "$(printf '%s' "$out")" "[]"

# 2. a record with one fetched bundle (a Hub repository at a revision) and one the image shipped
mkdir -p "$work/stick"
cat > "$work/stick/models.json" <<'JSON'
{"format": 1, "shipped": ["shipped-model"],
 "models": {
   "shipped-model": [{"name": "w.gguf", "size": 2000000, "revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "path": "w.gguf"}],
   "hub-model": [{"name": "a.gguf", "size": 1000000, "repo": "ggml-org/tiny-llamas", "revision": "99dd1a73db5a37100bd4ae633f4cfce6560e1567", "path": "a.gguf"},
                 {"name": "b.gguf", "size": 3000000, "repo": "ggml-org/tiny-llamas", "revision": "99dd1a73db5a37100bd4ae633f4cfce6560e1567", "path": "b.gguf"}]
 }}
JSON
run "$bin" models installed --models-dir "$work/stick"
check "a record exits 0" "$rc" 0
has "the shipped bucket says shipped" "$out" "shipped-model"
has "and its origin is the release's revision" "$out" "release@aaaaaaaaaaaa"
has "the fetched bucket says fetched" "$out" "hub-model"
has "and names the repository and revision" "$out" "hub ggml-org/tiny-llamas@99dd1a73db5a"
has "with the file count" "$out" "2 file(s)"
has "and the total size" "$out" "0.00 GB"
run "$bin" models installed --models-dir "$work/stick" --json
check "JSON exits 0" "$rc" 0
check "and names both buckets" "$(printf '%s' "$out" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(",".join(sorted(x["name"] for x in d)))' 2>/dev/null)" "hub-model,shipped-model"
check "with shipped/fetched preserved" "$(printf '%s' "$out" | python3 -c 'import json,sys; d={x["name"]:x for x in json.load(sys.stdin)}; print(d["shipped-model"]["shipped"], d["hub-model"]["shipped"])' 2>/dev/null)" "True False"
check "and the byte totals" "$(printf '%s' "$out" | python3 -c 'import json,sys; d={x["name"]:x for x in json.load(sys.stdin)}; print(d["hub-model"]["bytes"], d["shipped-model"]["bytes"])' 2>/dev/null)" "4000000 2000000"

# 3. a record that is not JSON, and one with no `models` object: refused by name, not read as "nothing installed"
printf 'not json\n' > "$work/stick/models.json"
run "$bin" models installed --models-dir "$work/stick"
check "a malformed record exits 1" "$rc" 1
has "and says it is not JSON" "$out" "not readable JSON"
printf '{"shipped": []}\n' > "$work/stick/models.json"
run "$bin" models installed --models-dir "$work/stick"
check "a record with no models object exits 1" "$rc" 1
has "and says which object it wanted" "$out" "models"

[ "$fail" = 0 ] && printf '\nmodels_installed_test: PASS\n' || printf '\nmodels_installed_test: FAIL\n'
exit "$fail"
