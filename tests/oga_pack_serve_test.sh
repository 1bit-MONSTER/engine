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
# engine#3860 part 1, driven through the real binary: `1bit serve -m <Ryzen AI OGA pack dir>` imports the
# pack ONCE into the model cache, serves the container the second time without importing again, and leaves
# no cache entry when the import is refused.
#
# tests/oga_pack_test.cpp covers app/oga_pack.h on its own; this row covers the WIRING in app/serve.cpp,
# which that binary cannot see -- deleting the `if (oga::is_pack(o.model))` block there leaves the unit test
# green. No device, no NPU lane and no kernel set is needed: a host-only build imports the pack, then says
# this build has no NPU lane, and that refusal is the point at which the assertions below read the cache.
#
#   tests/oga_pack_serve_test.sh <path to 1bit> [<path to oga_pack_test>]
set -u
bin=${1:-}
here=$(cd "$(dirname "$0")" && pwd)
dump=${2:-}
[ -n "$bin" ] && [ -x "$bin" ] || { echo "oga_pack_serve_test: FAIL: no 1bit binary given"; exit 1; }
if [ -z "$dump" ]; then
    for d in ./oga_pack_test ./build/oga_pack_test ../build/oga_pack_test "$(dirname "$bin")/oga_pack_test"; do
        [ -x "$d" ] && { dump=$d; break; }
    done
fi
[ -n "$dump" ] && [ -x "$dump" ] || { echo "oga_pack_serve_test: FAIL: no oga_pack_test binary (it writes the pack)"; exit 1; }

work=$(mktemp -d "${TMPDIR:-/tmp}/1bit-oga-serve.XXXXXX") || exit 1
trap 'rm -rf "$work"' EXIT
fails=0
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1"; fails=$((fails + 1)); }
has() {  # what, haystack, needle
    case $2 in *"$3"*) ok "$1" ;; *) bad "$1"; printf '       missing: %s\n       in: %s\n' "$3" "$2" ;; esac
}
lacks() {
    case $2 in *"$3"*) bad "$1"; printf '       present: %s\n' "$3" ;; *) ok "$1" ;; esac
}
entries() {  # the cache entries, one per line (empty when the directory does not exist)
    [ -d "$1" ] || return 0
    for e in "$1"/*; do [ -d "$e" ] && basename "$e"; done
}

pack=$("$dump" --dump-pack "$work/pack") || { echo "oga_pack_serve_test: FAIL: the pack fixture was not written"; exit 1; }
pname=$(basename "$pack")
cache=$work/cache
serve() {  # serve <cache> <model dir> -> the two lines the binary prints, on stdout
    ONEBIT_Q4NX_CACHE="$1" "$bin" serve -m "$2" --device npu 2>&1
}

out=$(serve "$cache" "$pack")
has "the first start says it is importing the pack once" "$out" "importing the Ryzen AI pack $pname once"
has "and says where the container went" "$out" "-> $cache/oga-packs/"
has "and how the pack was identified" "$out" "sha "
[ "$(entries "$cache/oga-packs" | wc -l)" = 1 ] && ok "the cache holds exactly one entry" || bad "the cache holds exactly one entry"
entry=$(entries "$cache/oga-packs")
for f in model.q4nx config.json tokenizer.json; do
    [ -f "$cache/oga-packs/$entry/$f" ] && ok "the entry is a servable container: $f" || bad "the entry is a servable container: $f"
done
case $(ls -A "$cache/oga-packs") in *".tmp."*) bad "no half-written import directory is left behind" ;; *) ok "no half-written import directory is left behind" ;; esac

before=$(ls -l --time-style=full-iso "$cache/oga-packs/$entry/model.q4nx" 2>/dev/null)
out=$(serve "$cache" "$pack")
has "the second start says it is already imported" "$out" "is already imported (sha "
has "and reuses the same container" "$out" "$cache/oga-packs/$entry"
lacks "and does not import again" "$out" "importing the Ryzen AI pack"
[ "$(entries "$cache/oga-packs" | wc -l)" = 1 ] && ok "a second start adds no second entry" || bad "a second start adds no second entry"
[ "$before" = "$(ls -l --time-style=full-iso "$cache/oga-packs/$entry/model.q4nx" 2>/dev/null)" ] \
    && ok "and rewrites nothing in the container" || bad "and rewrites nothing in the container"

# A pack the importer refuses: the same fixture with one program truncated. Nothing may be cached -- a
# later start must import again, not serve a container that answers wrong text.
broken=$("$dump" --dump-broken-pack "$work/broken") || { echo "oga_pack_serve_test: FAIL: the broken fixture was not written"; exit 1; }
cache2=$work/cache2
out=$(serve "$cache2" "$broken"); rc=$?
[ "$rc" -ne 0 ] && ok "an import the importer refuses fails the start (rc=$rc)" || bad "an import the importer refuses fails the start"
has "the refusal says the pack could not be imported" "$out" "cannot import from this pack"
has "and says nothing was written" "$out" "nothing was imported"
[ -z "$(entries "$cache2/oga-packs")" ] && ok "and leaves no cache entry" || bad "and leaves no cache entry"
case $(ls -A "$cache2/oga-packs" 2>/dev/null) in *".tmp."*) bad "and no half-written import directory" ;; *) ok "and no half-written import directory" ;; esac

# engine#3861: a 1.8 `hybrid` pack keeps its matmul weights in model.bin, which the importer does not read, so
# serve swaps in the same model's readable pack from the same parent directory and says which one it used -- and
# with no readable pack beside it, the refusal names the three the zoo publishes instead of "weights absent".
# The hybrid is built here (genai_config.json + a graph with its data + model.bin, no dd_metastate_Llm_Token_*);
# the readable sibling is the same fixture pack, renamed to the 1.9 form the zoo publishes.
zoo=$work/zoo
mkdir -p "$zoo/Model_rai_1.8.0_hybrid" "$zoo/Model_rai_1.7.1_npu_4K" "$zoo/Model_rai_1.9.0_npu"
for f in genai_config.json model.onnx model.onnx.data model.bin; do
    : > "$zoo/Model_rai_1.8.0_hybrid/$f"
done
for d in Model_rai_1.7.1_npu_4K Model_rai_1.9.0_npu; do
    printf '{}' > "$zoo/$d/genai_config.json"
    : > "$zoo/$d/dd_metastate_Llm_Token_aie2_x.fconst"
    : > "$zoo/$d/model.bin"
done
cache3=$work/cache3
out=$(serve "$cache3" "$zoo/Model_rai_1.8.0_hybrid"); rc=$?
has "a 1.8 hybrid pack is served rather than refused" "$out" "is a 1.8 hybrid pack"
has "and the log says which pack was used instead" "$out" "Serving the same model's readable pack Model_rai_1.9.0_npu"
has "and the 1.7.1 readable pack beside it was not the one picked" "$out" "Model_rai_1.9.0_npu from $zoo/Model_rai_1.9.0_npu"
case $out in *Model_rai_1.7.1_npu_4K*) bad "the 1.9 pack outranks the 1.7.1 one" ;; *) ok "the 1.9 pack outranks the 1.7.1 one" ;; esac
[ "$rc" -ne 0 ] && ok "and the start still stops where the build has no NPU lane (rc=$rc)" \
    || bad "and the start still stops where the build has no NPU lane"
# The refusal side: the same hybrid with nothing readable beside it names what to fetch.
rm -rf "$zoo/Model_rai_1.7.1_npu_4K" "$zoo/Model_rai_1.9.0_npu"
cache4=$work/cache4
out=$(serve "$cache4" "$zoo/Model_rai_1.8.0_hybrid"); rc=$?
[ "$rc" -ne 0 ] && ok "a lone hybrid pack fails the start (rc=$rc)" || bad "a lone hybrid pack fails the start"
has "the refusal names the 1.9 pack to fetch" "$out" "amd/Model_rai_1.9.0_npu"
has "and the 1.7.1 and 1.8 alternatives" "$out" "_rai_1.7.1_npu_4K / _16K"
has "and where to put it" "$out" "same parent directory"
[ -z "$(entries "$cache4/oga-packs")" ] && ok "and nothing was cached for it" || bad "and nothing was cached for it"

if [ "$fails" = 0 ]; then echo "oga_pack_serve_test: ok"; exit 0; fi
echo "oga_pack_serve_test: $fails FAILED"
exit 1