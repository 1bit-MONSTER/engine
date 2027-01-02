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
# engine#3350 rc1: os/v3/puppy/stage-loom.sh puts the pinned hrx-loom server and the pinned Loom cards into a payload,
# and embed/usr/local/bin/1bit-loom-cards assembles a card on the data partition with its weights linked into the
# Hugging Face cache. Runs both on FAKES (a wheel built here, a two-file card), so no network, no 20 MB, no root, no
# device. Also checks the shipped loom-cards.pin is complete.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
stage=$here/os/v3/puppy/stage-loom.sh
boot=$here/os/v3/puppy/embed/usr/local/bin/1bit-loom-cards
t=$(mktemp -d) || exit 1
bad=0
trap 'rm -rf "${t:?}"' EXIT
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; bad=$((bad + 1)); fi; }
command -v python3 > /dev/null || { echo "loom_payload_test: needs python3"; exit 1; }

# a fake wheel: the three files stage-loom.sh keeps, one it must leave out, and the licence
python3 -I - "$t/w.whl" << 'PY'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1], "w")
z.writestr("hrx_loom-9.9.9.data/scripts/loom-serve", "#!/bin/sh\necho serve\n")
z.writestr("hrx_loom-9.9.9.data/scripts/libiree.so", "iree")
z.writestr("hrx_loom-9.9.9.data/scripts/libloomc.so", "loomc")
z.writestr("hrx_loom-9.9.9.data/scripts/loom-compile", "not shipped")
z.writestr("hrx_loom-9.9.9.dist-info/licenses/LICENSE", "Apache-2.0 WITH LLVM-exception\n")
z.close()
PY
python3 -I -c 'import zipfile,hashlib,sys; print(hashlib.sha256(zipfile.ZipFile(sys.argv[1]).read("hrx_loom-9.9.9.data/scripts/loom-serve")).hexdigest())' "$t/w.whl" > "$t/ssha"
printf 'version=9.9.9\nwheel=w.whl\nwheel_sha256=%s\nloom_serve_sha256=%s\n' "$(sha256sum "$t/w.whl" | cut -c1-64)" "$(cat "$t/ssha")" > "$t/loom.config"

# a fake card: model.json names two weight files by @checkpoint origin, the lock pins that checkpoint
c=$t/cardsrc/fake-loom
mkdir -p "$c/program"
printf '%s\n' '{"variants":{"gguf":{"services":{"chat":{"parameters":{"model":{"files":[{"path":"parameter/m.gguf","origin":"@checkpoint/m.gguf"}]},"draft":{"files":[{"path":"parameter/d.gguf","origin":"@checkpoint/d.gguf"}]}}}}}}}' > "$c/model.json"
printf '%s\n' '{"origins":{"checkpoint":{"requested":{"kind":"hf","repository":"org/Model-GGUF","revision":"abc123"},"resolved":{"revision":"abc123"}}},"files":[{"origin":"@checkpoint/m.gguf","size":1,"sha256":"1111111111111111111111111111111111111111111111111111111111111111"},{"origin":"@checkpoint/d.gguf","size":1,"sha256":"2222222222222222222222222222222222222222222222222222222222222222"}]}' > "$c/model.json.lock"
printf 'prog\n' > "$c/program/llm.loom"
{ echo "card fake-loom org/fake-loom r1"
  for f in model.json model.json.lock program/llm.loom; do echo "$(sha256sum "$c/$f" | cut -c1-64) $(stat -c %s "$c/$f") $f"; done; } > "$t/cards.pin"

P=$t/payload; mkdir -p "$P"
ONEBIT_LOOM_PIN=$t/loom.config ONEBIT_LOOM_CARDS_PIN=$t/cards.pin sh "$stage" "$P" --wheel "$t/w.whl" --cards-from "$t/cardsrc" 2> "$t/err"
check $? "stage-loom stages the pinned wheel and card (exit 0)"
[ -x "$P/loom/loom-serve" ] && [ -f "$P/loom/libiree.so" ] && [ -f "$P/loom/libloomc.so" ] && [ -f "$P/loom/LICENSE" ] && [ ! -e "$P/loom/loom-compile" ]
check $? "loom/ holds loom-serve, its two libraries and the LICENSE, and not the rest of the wheel"
cmp -s "$c/program/llm.loom" "$P/loom-cards/fake-loom/program/llm.loom" && [ ! -e "$P/loom-cards/fake-loom/parameter" ]
check $? "the card's files are staged byte for byte, without parameter/ (the weights)"
[ -z "$(find "$P/loom" "$P/loom-cards" -type l)" ] && [ -z "$(find "$P/loom" "$P/loom-cards" \( -perm -0020 -o -perm -0002 \) ! -type l)" ]
check $? "the payload holds no link (pack_outside_links) and nothing group/other-writable"

printf 'x' >> "$c/program/llm.loom"; P2=$t/p2; mkdir -p "$P2"
ONEBIT_LOOM_PIN=$t/loom.config ONEBIT_LOOM_CARDS_PIN=$t/cards.pin sh "$stage" "$P2" --wheel "$t/w.whl" --cards-from "$t/cardsrc" 2> "$t/err"
[ $? = 2 ] && grep -q "not its pinned sha256/size" "$t/err"; check $? "a card file that is not its pin is refused (exit 2)"
printf 'prog\n' > "$c/program/llm.loom"
sed 's/^wheel_sha256=.*/wheel_sha256=0000000000000000000000000000000000000000000000000000000000000000/' "$t/loom.config" > "$t/bad.config"
ONEBIT_LOOM_PIN=$t/bad.config ONEBIT_LOOM_CARDS_PIN=$t/cards.pin sh "$stage" "$P2" --wheel "$t/w.whl" --cards-from "$t/cardsrc" 2> "$t/err"
[ $? = 2 ] && grep -q "not the pinned wheel" "$t/err"; check $? "a wheel that is not the pin is refused (exit 2)"

# the boot helper
D=$t/data/loom-cards; HF=$t/hf
sh "$boot" "$P/loom-cards" "$D" "$HF" 2> "$t/err"; check $? "1bit-loom-cards assembles the card (exit 0)"
[ "$(readlink "$D/fake-loom/parameter/m.gguf")" = "$HF/hub/models--org--Model-GGUF/snapshots/abc123/m.gguf" ] &&
    [ "$(readlink "$D/fake-loom/parameter/d.gguf")" = "$HF/hub/models--org--Model-GGUF/snapshots/abc123/d.gguf" ]
check $? "before any pull, parameter/ links point at the lock's snapshot (model and draft)"
mkdir -p "$HF/hub/models--org--Model-GGUF/refs"; echo def456 > "$HF/hub/models--org--Model-GGUF/refs/main"
sh "$boot" "$P/loom-cards" "$D" "$HF" 2> /dev/null
[ "$(readlink "$D/fake-loom/parameter/m.gguf")" = "$HF/hub/models--org--Model-GGUF/snapshots/def456/m.gguf" ]
check $? "after a pull, they follow the revision refs/main names (the catalogue pulls the repo head)"
[ "$(readlink "$D/fake-loom/program/llm.loom")" = "$P/loom-cards/fake-loom/program/llm.loom" ]
check $? "the card's own files are links to the payload's copy"
touch "$D/fake-loom/stale"; sh "$boot" "$P/loom-cards" "$D" "$HF" 2> /dev/null
[ ! -e "$D/fake-loom/stale" ]; check $? "a rebuild leaves nothing an earlier boot left in the card"
printf '%s\n' '{"origins":{}}' > "$t/nolock.json"; cp -r "$P/loom-cards" "$t/broken"; chmod -R u+w "$t/broken"; cp "$t/nolock.json" "$t/broken/fake-loom/model.json.lock"
sh "$boot" "$t/broken" "$t/data2" "$HF" 2> "$t/err"; [ $? = 1 ] && grep -q "could not link its weights" "$t/err" && [ ! -e "$t/data2/fake-loom" ]
check $? "a card whose weights' origin is not pinned is refused, and not half-built"
sh "$boot" "$t/none" "$t/data3" "$HF"; check $? "no payload cards is not an error"

# Like Qwen4, a card whose weights use @quantized/ is never relinked by the @checkpoint/ handler.
# A moving repo head must not replace its pinned shard or companion on reboot.
q="$t/quant/q"
mkdir -p "$q"
sed 's/@checkpoint\//@quantized\//g' "$c/model.json" > "$q/model.json"
sed 's/checkpoint/quantized/g' "$c/model.json.lock" > "$q/model.json.lock"
sh "$boot" "$t/quant" "$D" "$HF" 2> "$t/err" &&
    [ "$(readlink "$D/q/parameter/m.gguf")" = "$HF/hub/models--org--Model-GGUF/snapshots/abc123/m.gguf" ] &&
    [ "$(readlink "$D/q/parameter/d.gguf")" = "$HF/hub/models--org--Model-GGUF/snapshots/abc123/d.gguf" ]
check $? "quantized links ignore divergent refs/main and keep the lock revision"

# hostile cards (a card is downloaded content; the helper runs as root at boot): nothing outside the card is touched
for shape in abs climb dirlink; do
    hc=$t/hostile-$shape/evil; rm -rf "${t:?}/hostile-$shape" "${t:?}/data-$shape" "${t:?}/victim-$shape"; mkdir -p "$hc" "$t/victim-$shape"
    ln -s "$t/victim-$shape/real-target" "$t/victim-$shape/link"     # a link the machine owns, outside the card
    case $shape in
        abs)     p="$t/victim-$shape/link" ;;
        climb)   p="../../victim-$shape/link" ;;
        dirlink) p="out/link" ;;
    esac
    printf '{"model":{"files":[{"path":"%s","origin":"@checkpoint/m.gguf"}]}}\n' "$p" > "$hc/model.json"
    printf '%s\n' '{"origins":{"checkpoint":{"requested":{"kind":"hf","repository":"org/M","revision":"r1"}}}}' > "$hc/model.json.lock"
    [ "$shape" = dirlink ] && ln -s "$t/victim-$shape" "$hc/out"
    sh "$boot" "$t/hostile-$shape" "$t/data-$shape" "$HF" 2> "$t/err.$shape"; rc=$?
    [ "$(readlink "$t/victim-$shape/link")" = "$t/victim-$shape/real-target" ] && [ "$(ls "$t/victim-$shape")" = link ]
    check $? "a card whose parameter path is $shape touches nothing outside the card"
    if [ "$shape" = dirlink ]; then
        # only regular files are carried over, so the card's directory link never reaches /data: out/ is made inside
        [ $rc = 0 ] && [ -d "$t/data-$shape/evil/out" ] && [ ! -L "$t/data-$shape/evil/out" ]
        check $? "a symlinked directory in a card is not carried over: its parameter/ entry lands inside the card"
    else
        [ $rc = 1 ] && [ ! -e "$t/data-$shape/evil" ]; check $? "a card whose parameter path is $shape is refused, not half-built"
    fi
done

# the shipped pin
pin=$here/os/v3/puppy/loom-cards.pin
ok=0
grep -qE '^card [A-Za-z0-9._-]+ [A-Za-z0-9._-]+/[A-Za-z0-9._-]+ [0-9a-f]{40}$' "$pin" || ok=1
for f in model.json model.json.lock; do grep -qE "^[0-9a-f]{64} [0-9]+ $f\$" "$pin" || ok=1; done
check $ok "the shipped loom-cards.pin names each card at a 40-hex revision, with model.json and its lock"

# the DEFAULT pin path is the repository's own config/loom.config (every other row sets ONEBIT_LOOM_PIN, which is how a
# path pointing at os/config/ shipped and failed every cut.sh from main). A wheel that is not the pinned one must be
# refused for its sha256 - which only happens when the real pin file was found and read.
mkdir -p "$t/Pdef"; ONEBIT_LOOM_CARDS_PIN=$t/cards.pin sh "$stage" "$t/Pdef" --wheel "$t/w.whl" --cards-from "$t/cardsrc" 2> "$t/errdef"; rc=$?
[ $rc = 2 ] && ! grep -q "no Loom pin file" "$t/errdef" && ! grep -q "has no wheel" "$t/errdef" && grep -qi "sha256" "$t/errdef"
check $? "with no ONEBIT_LOOM_PIN it reads the repository's config/loom.config ($(head -1 "$t/errdef" | cut -c1-90))"

# ── card-revision preflight: a fake pin and a fake curl, no network ────────────────────────────────────────────────
# Clean online fetch must fail early on an unpublished card pin (before wheel download or payload mutation), name every
# failing revision and print the exact LOOM_CARDS_FROM=<dir> line to seed the previous release's copies.
fb=$t/fakebin; mkdir -p "$fb"
cat > "$fb/curl" <<'FC'
#!/bin/sh
url= out= write=
while [ $# -gt 0 ]; do
    case $1 in
        -o) out=${2:-}; shift 2 ;;
        -w) write=${2:-}; shift 2 ;;
        --retry|--connect-timeout|--max-time) shift 2 ;;
        -*) shift ;;
        *) url=$1; shift ;;
    esac
done
printf '%s\n' "$url" >> "${FAKE_CURL_LOG:?}"
case $url in
    *"/api/models/"*)
        code=200
        case $url in *"${FAKE_CURL_BAD:-__none__}"*) code=404 ;; esac
        [ -n "$write" ] && printf '%s' "$code" ;;
    *)
        [ -n "$out" ] && printf '%s' "${FAKE_CURL_BODY:-}" > "$out"
        [ -n "$write" ] && printf '%s' 200 ;;
esac
exit 0
FC
chmod +x "$fb/curl"

# one good card pin for a normal staging run through the fake curl (body served for the card file)
good='card-data'
gsha=$(printf '%s' "$good" | sha256sum | cut -c1-64)
{
    echo "card ok-loom org/ok-loom aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    echo "$gsha 9 model.json"
} > "$t/pin-ok"
P3=$t/preflight-ok; mkdir -p "$P3"
: > "$t/curl-ok.log"
PATH="$fb:$PATH" FAKE_CURL_LOG="$t/curl-ok.log" FAKE_CURL_BODY="$good" \
    ONEBIT_LOOM_PIN="$t/loom.config" ONEBIT_LOOM_CARDS_PIN="$t/pin-ok" \
    sh "$stage" "$P3" --wheel "$t/w.whl" 2> "$t/err-ok"; rc=$?
[ $rc = 0 ] && grep -q "preflight ok: 1 pinned Loom card revision(s) reachable (HTTP 200)" "$t/err-ok" &&
    [ "$(cat "$P3/loom-cards/ok-loom/model.json" 2> /dev/null)" = "$good" ] &&
    grep -q "api/models/org/ok-loom/revision/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" "$t/curl-ok.log" &&
    grep -q "/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/model.json" "$t/curl-ok.log"
check $? "all-200 fake pin passes the preflight and stages the card through the same curl path"

P4=$t/preflight-bad; mkdir -p "$P4"; echo keep > "$P4/sentinel"
{
    echo "card ok-a org/ok-a bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    echo "card ok-b org/ok-b cccccccccccccccccccccccccccccccccccccccc"
    echo "card bad-loom org/bad-loom dddddddddddddddddddddddddddddddddddddddd"
} > "$t/pin-bad"
: > "$t/curl-bad.log"
PATH="$fb:$PATH" FAKE_CURL_LOG="$t/curl-bad.log" FAKE_CURL_BAD="org/bad-loom" \
    ONEBIT_LOOM_PIN="$t/loom.config" ONEBIT_LOOM_CARDS_PIN="$t/pin-bad" ONEBIT_LOOM_CARDS_SEED="$t/seed-cards" \
    sh "$stage" "$P4" --wheel "$t/w.whl" 2> "$t/err-bad"; rc=$?
[ $rc = 2 ] && grep -q "1 of 3 pinned Loom card revision(s) do not answer HTTP 200" "$t/err-bad" &&
    grep -q "bad-loom org/bad-loom@dddddddddddddddddddddddddddddddddddddddd HTTP 404" "$t/err-bad" &&
    grep -qx "LOOM_CARDS_FROM=$t/seed-cards" "$t/err-bad" &&
    [ "$(cat "$P4/sentinel")" = keep ] && [ ! -e "$P4/loom" ] && [ ! -e "$P4/loom-cards" ] &&
    [ "$(grep -c '/api/models/' "$t/curl-bad.log")" = 3 ] &&
    ! grep -q '/resolve/\|files.pythonhosted' "$t/curl-bad.log"
check $? "a bad fake pin fails before any work: all 3 revisions checked, 404 named, 3 files untouched, exact LOOM_CARDS_FROM line"

P5=$t/preflight-bad2; mkdir -p "$P5"
: > "$t/curl-def.log"
HOME="$t/fakehome" PATH="$fb:$PATH" FAKE_CURL_LOG="$t/curl-def.log" FAKE_CURL_BAD="org/bad-loom" \
    ONEBIT_LOOM_CARDS_PIN="$t/pin-bad" sh "$stage" --check-cards 2> "$t/err-def"; rc=$?
[ $rc = 2 ] && grep -qx "LOOM_CARDS_FROM=$t/fakehome/release-archive/v2026.51/loom-cards" "$t/err-def" &&
    [ "$(grep -c '/api/models/' "$t/curl-def.log")" = 3 ] && [ ! -e "$P5/loom" ]
check $? "--check-cards needs no payload and uses the default seed line (HOME/release-archive/v2026.51/loom-cards) when ONEBIT_LOOM_CARDS_SEED is unset"

P6=$t/preflight-skip; mkdir -p "$P6"
: > "$t/curl-skip.log"
PATH="$fb:$PATH" FAKE_CURL_LOG="$t/curl-skip.log" FAKE_CURL_BAD="org/bad-loom" \
    ONEBIT_LOOM_PIN="$t/loom.config" ONEBIT_LOOM_CARDS_PIN="$t/cards.pin" \
    sh "$stage" "$P6" --wheel "$t/w.whl" --cards-from "$t/cardsrc" 2> "$t/err-skip"; rc=$?
[ $rc = 0 ] && grep -q "preflight skipped (--cards-from" "$t/err-skip" && [ ! -s "$t/curl-skip.log" ] &&
    [ -f "$P6/loom-cards/fake-loom/model.json" ]
check $? "--cards-from skips the online preflight and makes no curl calls"

# cut.sh calls the preflight before its sudo/work steps and names the exact LOOM_CARDS_FROM line
cut=$here/os/v3/puppy/cut.sh
cl=$(grep -n 'stage-loom.sh" --check-cards' "$cut" | head -1 | cut -d: -f1)
sl=$(grep -n '^sudo -n true' "$cut" | head -1 | cut -d: -f1)
[ -n "$cl" ] && [ -n "$sl" ] && [ "$cl" -lt "$sl" ] && grep -q 'LOOM_CARDS_FROM=<dir> line above' "$cut" &&
    grep -q 'is not a directory' "$cut"
check $? "cut.sh runs the Loom card preflight before sudo/work and refuses with the LOOM_CARDS_FROM line"
sh "$stage" --help 2>&1 | grep -q -- '--check-cards'
check $? "stage-loom --help documents --check-cards"

echo "loom_payload_test: $([ $bad = 0 ] && echo ok || echo FAIL)"
[ $bad = 0 ]
