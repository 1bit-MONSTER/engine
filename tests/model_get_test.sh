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
# engine#3868 part 2: a download is installed only when its bytes match the manifest. No model, no GPU, no real
# network: a local python http server stands in for huggingface.co (ONEBIT_MODEL_BASE), and the fixture models are
# a few bytes each. What is measured is the write discipline - the `.part` name while the transfer is in flight, the
# rename on a match, the refusal (and the deleted .part) on a mismatch, and that a refusal never leaves a file where
# the appliance would serve from.
set -u
export PYTHONDONTWRITEBYTECODE=1   # running the embed python tools must not leave __pycache__ in the source tree
here=$(cd "$(dirname "$0")" && pwd)
get="$here/../os/v3/puppy/embed/usr/local/bin/1bit-model-get"
[ -f "$get" ] || { echo "model_get_test: FAIL: no $get"; exit 1; }
verify="$here/../os/v3/puppy/embed/usr/local/bin/1bit-models-verify"
[ -f "$verify" ] || { echo "model_get_test: FAIL: no $verify"; exit 1; }
command -v python3 > /dev/null || { echo "model_get_test: SKIP: no python3"; exit 0; }

work=$(mktemp -d "${TMPDIR:-/tmp}/1bit-model-get.XXXXXX") || exit 1
srv=
cleanup() { [ -n "$srv" ] && kill "$srv" 2> /dev/null; rm -rf "$work"; }
trap cleanup EXIT
fails=0
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1"; fails=$((fails + 1)); }
check() {   # what, got, want
    if [ "$2" = "$3" ]; then ok "$1"; else bad "$1"; printf '       got:  %s\n       want: %s\n' "$2" "$3"; fi
}
has() { case $2 in *"$3"*) ok "$1" ;; *) bad "$1"; printf '       missing: %s\n' "$3" ;; esac; }
nz() { if [ "$1" -ne 0 ]; then ok "$2"; else bad "$2"; fi; }

# ── the served tree: two card repos (one whose model.json names its origins, one that does not), a checkpoint
# repo, and a checkpoint repo whose file is NOT what the manifest pins (same name, one byte different - what a bad
# mirror or a truncated upload hands you)
serve=$work/serve
mkdir -p "$serve/up/card/resolve/r1/program" "$serve/up/card2/resolve/r1/program" "$serve/up/ckpt/resolve/rc" \
    "$serve/up/ckptbad/resolve/rc" "$serve/up/vision/resolve/rv" \
    "$serve/up/esc1/resolve/r1" "$serve/up/esc2/resolve/r1" "$serve/up/clashrel/resolve/r1"
printf 'tok\n' > "$serve/up/card/resolve/r1/tokenizer.json"
printf 'tok\n' > "$serve/up/card2/resolve/r1/tokenizer.json"
printf 'program\n' > "$serve/up/card/resolve/r1/program/p.loom"
printf 'program\n' > "$serve/up/card2/resolve/r1/program/p.loom"
printf 'WEIGHTS-1234567890\n' > "$serve/up/ckpt/resolve/rc/w.gguf"
printf 'WEIGHTS-1234567891\n' > "$serve/up/ckptbad/resolve/rc/w.gguf"   # one byte off
printf 'vision\n' > "$serve/up/vision/resolve/rv/v.bin"
# a release model whose bucket a repository of the same name would otherwise write into (review of #4051)
printf 'RELEASE-BYTES\n' > "$serve/up/clashrel/resolve/r1/w2.gguf"
python3 - "$work" "$serve" << 'PY'
import hashlib, json, os, sys
work, serve = sys.argv[1], sys.argv[2]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
size = lambda p: os.path.getsize(p)
variants = {"variants": {"v": {"services": {"s": {"parameters": {
    "model": {"files": [{"path": "parameter/renamed.gguf", "origin": "@checkpoint/w.gguf"}]}}}}}}}
# card A names its origins; card B (the nosource case) does not
a = dict(variants, origins={"checkpoint": {"kind": "hf", "repository": "up/ckpt", "revision": "rc"},
                            "vision": {"kind": "hf", "repository": "up/vision", "revision": "rv"}})
def card(doc, path=None):
    """`variants` with one file re-pointed at `path` - the shape a hostile or broken card uses to name a
    destination (review of #4031: `../../escaped.gguf` and an absolute path both wrote where they asked)."""
    if path is None:
        return doc
    return dict(doc, variants={"v": {"services": {"s": {"parameters": {"model": {"files": [
        {"path": path, "origin": "@checkpoint/w.gguf"}]}}}}}})
esc = {"checkpoint": {"kind": "hf", "repository": "up/ckpt", "revision": "rc"}}
for repo, doc in (("up/card", a), ("up/card2", variants),
                  ("up/esc1", card(dict(variants, origins=esc), "../../escaped.gguf")),
                  ("up/esc2", card(dict(variants, origins=esc), os.path.join(work, "outside", "ABSOLUTE.gguf")))):
    open(os.path.join(serve, repo, "resolve/r1/model.json"), "w").write(json.dumps(doc))
# name -> (served path, repo, revision, path inside the repo)
files = {   # served path (absolute), repo, revision, path inside the repo
    "model.json": (os.path.join(serve, "up/card/resolve/r1/model.json"), "up/card", "r1", "model.json"),
    "tokenizer.json": (os.path.join(serve, "up/card/resolve/r1/tokenizer.json"), "up/card", "r1", "tokenizer.json"),
    "program/p.loom": (os.path.join(serve, "up/card/resolve/r1/program/p.loom"), "up/card", "r1", "program/p.loom"),
    "@checkpoint/w.gguf": (os.path.join(serve, "up/ckpt/resolve/rc/w.gguf"), "up/ckpt", "rc", "w.gguf"),
    "@vision/v.bin": (os.path.join(serve, "up/vision/resolve/rv/v.bin"), "up/vision", "rv", "v.bin"),
}
def entry(name, ckpt_repo="up/ckpt", card="up/card", keep=tuple(files), vision_repo="up/vision"):
    out = []
    for fname in keep:
        served, repo, rev, path = files[fname]
        if fname == "@checkpoint/w.gguf" and ckpt_repo != "up/ckpt":
            repo = ckpt_repo
            served = os.path.join(serve, ckpt_repo, "resolve", rev, path)
        if card != "up/card" and not fname.startswith("@"):
            repo, served = card, os.path.join(serve, card, "resolve", rev, path)
        if fname == "@vision/v.bin":
            repo = vision_repo
        pinned = os.path.join(serve, "up/ckpt/resolve/rc/w.gguf") if fname == "@checkpoint/w.gguf" else served
        out.append({"name": fname, "path": path, "repo": repo, "revision": rev,
                    "sha256": sha(pinned), "size": size(pinned)})
    return {"name": name, "revision": "r1", "bytes": sum(f["size"] for f in out), "files": out}
allf = ("model.json", "tokenizer.json", "program/p.loom", "@checkpoint/w.gguf", "@vision/v.bin")
models = {
    "o/good": entry("good"),
    "o/lil-npu": entry("lil-npu"),
    "o/bad": entry("bad", ckpt_repo="up/ckptbad"),          # the mirror's bytes are not the pinned sha
    "o/via-card": entry("via-card", vision_repo=None),      # @vision/ resolved from the card's origins
    "o/nosource": entry("nosource", card="up/card2", vision_repo=None),  # nowhere to resolve it: no origins
    # a repo that is not served at all: the transfer fails and the .part stays for a resume
    "o/missing": {"name": "missing", "revision": "r1", "bytes": 19, "files": [
        {"name": "@checkpoint/w.gguf", "path": "w.gguf", "repo": "up/nothere", "revision": "rc",
         "sha256": sha(os.path.join(serve, "up/ckpt/resolve/rc/w.gguf")), "size": 19}]},
    # a card that names a destination outside its own directory, relative and absolute
    "o/esc-rel": entry("esc-rel", card="up/esc1", keep=("model.json", "@checkpoint/w.gguf")),
    "o/esc-abs": entry("esc-abs", card="up/esc2", keep=("model.json", "@checkpoint/w.gguf")),
    "loom-draft/x": entry("dup"),
    "loom-fun/x": entry("dup"),
    # named `clash`, the same name the repository hf/clash would give its own bucket: w2.gguf is RELEASE-BYTES here
    "x/clash": {"name": "clash", "revision": "r1", "bytes": 14, "files": [
        {"name": "w2.gguf", "path": "w2.gguf", "repo": "up/clashrel", "revision": "r1",
         "sha256": sha(os.path.join(serve, "up/clashrel/resolve/r1/w2.gguf")), "size": 14}]},
}
# engine#3868 acceptance 5: the licence the manifest carries, and the registry's own sentence when the terms need
# accepting before a fetch. `o/good` states a permissive licence with no reason; `o/nc` is the same card whose weights
# licence is not PERMISSIVE, and its sentence is verbatim what the registry writes (`licence.flag`). `key` is the
# vocabulary an acceptance is recorded in: the engine's `loom::licence_key`, so a store written on a box is read here.
models["o/good"]["licence"] = {"label": "card mit / weights apache-2.0", "link": "https://x/good",
                               "accept_reason": None, "key": None}
models["o/nc"] = entry("nc")
models["o/nc"]["licence"] = {"label": "card mit / weights gemma", "link": "https://x/nc",
                             "accept_reason": "weights licence gemma is not in PERMISSIVE", "key": "gemma"}
# Like the bundled Qwen4 card, this download offers multiple presets. The installed manifest
# covers exactly one, and a differently ordered lock stripped of the unused origin.
folder = os.path.join(serve, "up/preset/resolve/r1")
os.makedirs(folder)
sel = {"variant": "v", "service": "s", "programs": "p"}
source = dict(a, presets={"vision-mtp": sel, "other": {}}, programs={"p": {}, "other": {}})
installed = dict(a, presets={"vision-mtp": sel}, programs={"p": {}})
lock = {"files": [{"origin": "@unused/no.bin"}, {"origin": "@checkpoint/w.gguf"}]}
chosen_lock = {"files": [lock["files"][1]]}
preset = entry("preset", keep=("@checkpoint/w.gguf",))
for k, obj, chosen in [("model.json.lock", lock, chosen_lock), ("model.json", source, installed)]:
    path = os.path.join(folder, k)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)
    canonical = json.dumps(chosen, sort_keys=True, separators=(",", ":")).encode()
    open(os.path.join(work, k + ".expected"), "wb").write(canonical)
    preset["files"].append({"name": k, "repo": "up/preset", "revision": "r1",
                            "download": {"size": size(path), "sha256": sha(path), "preset": "vision-mtp"},
                            "sha256": hashlib.sha256(canonical).hexdigest()})
models["o/preset"] = preset
wrong = json.loads(json.dumps(preset))
wrong["name"] = "wrong"
wrong["files"][-1]["sha256"] = "0" * 64
models["o/wrong"] = wrong
# The picker and the boot helper use separate roots. Include a nested origin and a renamed local
# path, like Qwen4's quantized split GGUF and MTP companion, in a miniature signed card.
qd = os.path.join(serve, "up/mini/resolve/r1")
os.makedirs(qd)
qorigin = {"kind": "hf", "repository": "up/weights", "revision": "locked"}
qdoc = {"origins": {"quantized": qorigin}, "model": {"files": []}}
qlock = {"origins": {"quantized": {"requested": qorigin}}, "files": []}
mini = {"name": "mini", "revision": "r1", "files": []}
for path, rel, content in [("splits/one.gguf", "parameter/main.gguf", b"SHARD"), ("MTP/two.gguf", "parameter/mtp.gguf", b"DRAFT")]:
    origin = "@quantized/" + path
    src = os.path.join(serve, "up/weights/resolve/locked", path)
    os.makedirs(os.path.dirname(src), exist_ok=True)
    open(src, "wb").write(content)
    qdoc["model"]["files"].append({"origin": origin, "path": rel})
    qlock["files"].append({"origin": origin, "size": size(src), "sha256": sha(src)})
    mini["files"].append({"name": origin, "path": path, "size": size(src), "sha256": sha(src)})
for name, obj in [("model.json", qdoc), ("model.json.lock", qlock)]:
    src = os.path.join(qd, name)
    with open(src, "w") as fh:
        json.dump(obj, fh)
    mini["files"].append({"name": name, "repo": "up/mini", "revision": "r1", "size": size(src), "sha256": sha(src)})
models["up/mini"] = mini
json.dump({"format": 1, "models": models}, open(os.path.join(work, "models.json"), "w"), indent=1)
# the Hub's own API, for a repository the user names (engine#3868 part 2: the one source nothing of ours signs).
# python3 -m http.server drops the query string, so a static file stands in for ?recursive=true: what is exercised is
# the two requests and the digests they name, not the Hub's own paging.
commit = "f" * 40
def hub(repo, entries):
    d = os.path.join(serve, "api/models", repo)
    for sub in ("revision", "tree"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    open(os.path.join(d, "revision/main"), "w").write(json.dumps({"sha": commit}))
    open(os.path.join(d, "tree", commit), "w").write(json.dumps(entries))
def served(repo, path, body):
    p = os.path.join(serve, repo, "resolve", commit, path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").write(body)
    return p
def stated(path, size, oid):
    return {"type": "file", "path": path, "size": size, "oid": oid,
            "lfs": {"oid": oid, "size": size, "pointerSize": 134}}
w1 = served("hf/one", "w.gguf", b"HF-ONE-1234567890\n")           # one GGUF, digest stated
hub("hf/one", [{"type": "file", "path": "README.md", "size": 3, "oid": "0" * 40},
               stated("w.gguf", os.path.getsize(w1), sha(w1))])
wa = served("hf/two", "a.gguf", b"A" * 19)                          # two GGUFs: which quant is not our call
wb = served("hf/two", "b.gguf", b"B" * 19)
hub("hf/two", [stated("a.gguf", 19, sha(wa)), stated("b.gguf", 19, sha(wb))])
wn = served("hf/nodigest", "w.gguf", b"NODIGEST\n")                 # a non-LFS file: no digest stated at all
hub("hf/nodigest", [{"type": "file", "path": "w.gguf", "size": os.path.getsize(wn), "oid": sha(wn)}])
wbad = served("hf/bad", "w.gguf", b"HF-BAD-1234567890\n")          # stated digest, other bytes
hub("hf/bad", [stated("w.gguf", os.path.getsize(wbad), "b" * 64)])
wc = served("hf/clash", "w2.gguf", b"HF-CLASH-BYTES\n")            # the same file name as release model x/clash
hub("hf/clash", [stated("w2.gguf", os.path.getsize(wc), sha(wc))])
# a shard set: one model in two files, and the same set with its second shard absent (engine#4058)
s1 = served("hf/sharded", "w-00001-of-00002.gguf", b"SHARD-1\n")
s2 = served("hf/sharded", "w-00002-of-00002.gguf", b"SHARD-2\n")
hub("hf/sharded", [stated("w-00001-of-00002.gguf", 8, sha(s1)), stated("w-00002-of-00002.gguf", 8, sha(s2))])
st1 = served("hf/shardone", "w-00001-of-00002.gguf", b"LONE-1\n")
hub("hf/shardone", [stated("w-00001-of-00002.gguf", 7, sha(st1))])
# two GGUFs with one basename in different folders: a bucket names a file, so both cannot be installed (engine#4058)
b4 = served("hf/twobase", "q4/w.gguf", b"Q4-BYTES\n")
b5 = served("hf/twobase", "q5/w.gguf", b"Q5-BYTES\n")
hub("hf/twobase", [stated("q4/w.gguf", 9, sha(b4)), stated("q5/w.gguf", 9, sha(b5))])
# a repository that holds a same-basename pair AND an unrelated shard set: the pair must not block the set (#4058 review)
c1 = served("hf/mixed", "q4/w.gguf", b"MIX-Q4\n")
c2 = served("hf/mixed", "q5/w.gguf", b"MIX-Q5\n")
m1 = served("hf/mixed", "s-00001-of-00002.gguf", b"MIX-S1\n")
m2 = served("hf/mixed", "s-00002-of-00002.gguf", b"MIX-S2\n")
hub("hf/mixed", [stated("q4/w.gguf", 7, sha(c1)), stated("q5/w.gguf", 7, sha(c2)),
                 stated("s-00001-of-00002.gguf", 7, sha(m1)), stated("s-00002-of-00002.gguf", 7, sha(m2))])
# a transfer big enough to be killed mid-write: 3 MiB, so a server throttled to ~400 kB/s needs several seconds
# (engine#4058: the .part has to survive a kill and the next run has to resume it)
slowb = served("hf/slow", "big.gguf", bytes(range(256)) * (3 * 4096))
hub("hf/slow", [stated("big.gguf", 3145728, sha(slowb))])
# a listing the Hub would have to page (1000 entries is its ceiling) (engine#4058)
hub("hf/huge", [stated("f%03d.gguf" % i, 8, "%064x" % i) for i in range(1000)])
PY

# engine#3868 part 2 step 3: the manifest every digest comes from is signed, so the fixture carries the release shape -
# models.json.sha256 (one line) whose signature (--domain models) names the fixture key. A throwaway key, as in
# release_sign_test.sh; the runs below point the downloader at the tree's own verifier and at that public key.
py=$here/../tools/release_sign.py
python3 -c 'import os, sys; open(sys.argv[1], "wb").write(os.urandom(32))' "$work/seed" || exit 1
printf '%s  models.json\n' "$(sha256sum "$work/models.json" | cut -c1-64)" > "$work/models.json.sha256"
python3 -I "$py" sign "$work/models.json.sha256" --key "$work/seed" --key-id test-v1 --domain models \
    > /dev/null 2>&1 || { echo "model_get_test: FAIL: cannot sign the fixture manifest ($py)"; exit 1; }
python3 -I "$py" pubkey "$work/seed" > "$work/pub.hex" || exit 1

port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
python3 -m http.server "$port" --bind 127.0.0.1 --directory "$serve" > "$work/server.log" 2>&1 &
srv=$!
i=0
while [ $i -lt 50 ]; do
    curl -fs -m 1 -o /dev/null "http://127.0.0.1:$port/up/card/resolve/r1/tokenizer.json" && break
    i=$((i + 1)); sleep 0.1
done
[ $i -lt 50 ] || { echo "model_get_test: FAIL: the fixture server never answered"; exit 1; }

run() {   # run <models.json> <models dir> <args...>; $sig overrides the signature path (<json>.sha256.sig by default),
          # $pub and $ver the public key and the verifier (the fixture's own by default)
    json=$1; md=$2; shift 2
    out=$(ONEBIT_MODELS_JSON="$json" ONEBIT_MODELS_SIG="${sig:-$json.sha256.sig}" ONEBIT_MODELS_DIR="$md" \
        ONEBIT_LICENCE_STORE="${store:-$work/licences.json}" \
        ONEBIT_MODEL_BASE="http://127.0.0.1:$port" ONEBIT_MODELS_VERIFIER="${ver:-$py}" \
        ONEBIT_MODELS_PUB="${pub:-$work/pub.hex}" \
        python3 "$get" "$@" 2>&1)
    rc=$?
}

runv() {   # runv <models.json> <models dir>: the read side, against the same manifest a fetch would use
    out=$(ONEBIT_MODELS_JSON="$1" ONEBIT_MODELS_SIG="$1.sha256.sig" ONEBIT_MODELS_DIR="$2" \
        ONEBIT_MODELS_VERIFIER="$py" ONEBIT_MODELS_PUB="$work/pub.hex" \
        ONEBIT_MODEL_BASE="http://127.0.0.1:$port" python3 "$verify" 2>&1)
    rc=$?
}

# A raw descriptor must match the download pin AND produce the signed installed digest.
run "$work/models.json" "$work/presets" o/preset
check "multi-preset card installs" "$rc" 0
for doc in model.json model.json.lock; do
    cmp -s "$work/presets/preset/$doc" "$work/$doc.expected"
    check "only canonical $doc is installed" "$?" 0
done
runv "$work/models.json" "$work/presets"
check "canonical files pass independent on-stick verification" "$rc" 0
run "$work/models.json" "$work/presets" o/wrong
check "a bad canonical pin refuses the verified download" "$rc" 3
[ ! -d "$work/presets/wrong" ]; check "no weights installed after descriptor rejection" "$?" 0
sed -i 's/other/OTHER/' "$serve/up/preset/resolve/r1/model.json"
run "$work/models.json" "$work/tampered" o/preset
check "a changed raw file is refused even if its selected preset still matches" "$rc" 3
[ ! -d "$work/tampered/preset" ]; check "raw mismatch stops all further downloads" "$?" 0

# Real downloader to boot-helper handoff. No Hugging Face cache initially.
boot="$here/../os/v3/puppy/embed/usr/local/bin/1bit-loom-cards"
root="$work/mini-models"
live="$work/live/mini/parameter"
cache="$work/hub-home/hub/models--up--weights"
mkdir -p "$work/payload/mini"
cp "$serve/up/mini/resolve/r1/model.json"* "$work/payload/mini/"
run "$work/models.json" "$root" up/mini
check "picker installs the quantized card into its own tree" "$rc" 0
assemble_mini() {
    ONEBIT_MODELS_DIR="$root" sh "$boot" "$work/payload" "$work/live" "$work/hub-home" 2> "$work/mini.log"
}
assemble_mini && [ "$(cat "$live/main.gguf")" = SHARD ] && [ "$(cat "$live/mtp.gguf")" = DRAFT ]
check "boot reads the verified installed shard and MTP with an empty cache" "$?" 0
mkdir -p "$cache/refs" "$cache/snapshots/moved/splits"
echo moved > "$cache/refs/main"
printf OTHER > "$cache/snapshots/moved/splits/one.gguf"
assemble_mini && [ "$(cat "$live/main.gguf")" = SHARD ]
check "a moved cache head cannot supersede the verified picker bytes" "$?" 0
mkdir -p "$cache/snapshots/locked/splits"
printf SHARD > "$cache/snapshots/locked/splits/one.gguf"
assemble_mini && [ "$(readlink "$live/main.gguf")" = "$cache/snapshots/locked/splits/one.gguf" ] && [ "$(cat "$live/main.gguf")" = SHARD ]
check "a present locked snapshot retains precedence" "$?" 0
mv "$cache/snapshots/locked" "$cache/snapshots/parked"
printf OTHER > "$root/mini/parameter/main.gguf"
assemble_mini && [ "$(readlink "$live/main.gguf")" = "$cache/snapshots/locked/splits/one.gguf" ] && [ ! -e "$live/main.gguf" ]
check "wrong same-size picker bytes leave the locked HF target in place" "$?" 0
mv "$root/mini/parameter/mtp.gguf" "$work/outside-mtp"
ln -s "$work/outside-mtp" "$root/mini/parameter/mtp.gguf"
assemble_mini && [ "$(readlink "$live/mtp.gguf")" = "$cache/snapshots/locked/MTP/two.gguf" ] && [ ! -e "$live/mtp.gguf" ]
check "a link outside the installed card cannot supply a picker file" "$?" 0

# ── 1. a good download installs, and the card's own rename is honoured
md=$work/md-good
run "$work/models.json" "$md" o/good
check "a verified download exits 0" "$rc" 0
[ -f "$md/good/tokenizer.json" ] && ok "a card file is installed" || bad "a card file is installed"
[ -f "$md/good/parameter/renamed.gguf" ] && ok "the checkpoint is installed where the card links it" ||
    bad "the checkpoint is installed where the card links it"
[ -e "$md/good/parameter/w.gguf" ] && bad "not at the origin name instead" || ok "not at the origin name instead"
[ -e "$md/good/parameter/renamed.gguf.part" ] && bad "no .part left behind" || ok "no .part left behind"
has "it says the files were verified" "$out" "every file verified"

# ── 1b. the per-stick record (engine#3868 item 2): what was installed, and the repository and revision it came from
[ -f "$md/models.json.added" ] && ok "a model that installs is written to the stick's record of what fetches added" ||
    bad "a model that installs is written to the stick's record of what fetches added"
has "the record names the model" "$(cat "$md/models.json.added")" '"good"'
has "and the repository its checkpoint came from" "$(cat "$md/models.json.added")" '"repo": "up/ckpt"'
has "and the revision" "$(cat "$md/models.json.added")" '"revision": "rc"'
has "and the signed catalogue digest its bytes were verified against" "$(cat "$md/models.json.added")" \
    "\"against\": \"$(cut -c1-64 "$work/models.json.sha256")\""
[ -e "$md/models.json" ] && bad "and it writes no record the image did not write" ||
    ok "and it writes no record the image did not write"
check "the record is the only new thing in the models dir" "$(ls "$md" | grep -vc '^good$')" 1

# the same record as text a shell can join on - what the console's model picker reads, in the words the verifier
# prints after `recorded:`. It needs no manifest and no network: the record is the whole input.
rec=$(ONEBIT_MODELS_JSON="$work/nosuch.json" ONEBIT_MODELS_DIR="$md" python3 "$get" --record 2>&1)
check "the record reads out one line per model, bucket, origin and how it got here" "$rec" \
    "good$(printf '\t')hub up/card@r1, up/ckpt@rc, up/vision@rv$(printf '\t')fetched"
check "the record reads out even with no manifest to read" "$(ONEBIT_MODELS_JSON="$work/nosuch.json" \
    ONEBIT_MODELS_DIR="$md" python3 "$get" --record > /dev/null 2>&1; echo $?)" 0
check "and a stick with no record reads out nothing at all" \
    "$(ONEBIT_MODELS_DIR="$work/md-empty" python3 "$get" --record 2>&1)" ""

# ── 1b'. what the image ships (engine#3868 step 3, mkimage's half): mkimage stages <models>/<file>.gguf and
# <models>/<dir>/model.q4nx, and --record-staged writes them into the same record as `shipped`, so the picker can tell a
# model that came on the image from one fetched onto it afterwards - without it every shipped model read as unnamed.
ship="$work/shipped"
mkdir -p "$ship/models/lil-npu"
printf 'weights' > "$ship/models/lil.gguf"
printf 'q4nx' > "$ship/models/lil-npu/model.q4nx"
printf 'card' > "$ship/models/lil-npu/model.json"
printf 'read me' > "$ship/models/README"
st=$(ONEBIT_MODELS_DIR="$ship/models" python3 "$get" --record-staged 2>&1)
check "--record-staged records what the image staged" "$(ONEBIT_MODELS_DIR="$ship/models" \
    python3 "$get" --record 2>&1)" \
    "lil$(printf '\t')release$(printf '\t')shipped
lil-npu$(printf '\t')release$(printf '\t')shipped"
check "... and says how many it recorded" "$st" \
    "1bit-model-get: recorded 2 shipped model(s) in $ship/models/models.json"
check "... reading the flat file by name, and the NPU directory by every file in it" \
    "$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1]))["models"]; print(sorted(f["path"] for f in d["lil"]), sorted(f["path"] for f in d["lil-npu"]))' "$ship/models/models.json")" \
    "['lil.gguf'] ['lil-npu/model.json', 'lil-npu/model.q4nx']"
check "... leaving README and the record itself out of it" \
    "$(python3 -c 'import json,sys; print(sorted(json.load(open(sys.argv[1]))["models"]))' "$ship/models/models.json")" \
    "['lil', 'lil-npu']"
mkdir -p "$work/md-empty"
check "a models dir with nothing staged gets no record at all" \
    "$(ONEBIT_MODELS_DIR="$work/md-empty" python3 "$get" --record-staged 2>&1; ls "$work/md-empty")" \
    "1bit-model-get: no record written: $work/md-empty holds no *.gguf and no */model.q4nx"
# a fetch onto the same stick adds to the same record: the shipped list survives it, and the fetch's own entry is the
# one that says where the current bytes came from
run "$work/models.json" "$ship/models" o/good
check "a fetch onto a stick that already has a record keeps it" "$(ONEBIT_MODELS_DIR="$ship/models" \
    python3 "$get" --record 2>&1 | cut -f1,3 | tr '\n' ' ')" "good$(printf '\t')fetched lil$(printf '\t')shipped lil-npu$(printf '\t')shipped "
# ... and a fetch OF a bucket the image shipped takes it off that list: the bytes are the fetch's now, so a record that
# still said `shipped` would name a repository and an image in the same entry
run "$work/models.json" "$ship/models" o/lil-npu
check "a fetch of a bucket the image shipped leaves the image's record alone" \
    "$rc:$(python3 -c 'import json,sys; print(sorted(json.load(open(sys.argv[1]))["shipped"]))' "$ship/models/models.json")" \
    "0:['lil', 'lil-npu']"
check "... and the record then says fetched, with the fetch's origin" "$(ONEBIT_MODELS_DIR="$ship/models" \
    python3 "$get" --record 2>&1 | grep -F "lil-npu")" \
    "lil-npu$(printf '\t')hub up/card@r1, up/ckpt@rc, up/vision@rv$(printf '\t')fetched"

# ── 1c. installs that run at once all reach the record: it is one file, read-modified-written by every install on the
# stick, so without a lock two of them each add their model and the second write drops the first's (review of #4062,
# finding 2). Four distinct buckets, five rounds over: a lost entry in any round is a failure.
race() {   # race <models dir> <ident...>: install each ident at the same time, quietly
    pids=
    for i in "$@"; do
        ONEBIT_MODELS_JSON="$work/models.json" ONEBIT_MODELS_SIG="$work/models.json.sha256.sig" \
        ONEBIT_MODELS_DIR="$1" ONEBIT_MODEL_BASE="http://127.0.0.1:$port" \
        ONEBIT_MODELS_VERIFIER="$py" ONEBIT_MODELS_PUB="$work/pub.hex" \
        python3 "$get" "$i" > "$work/race-$(echo "$i" | tr / -).log" 2>&1 &
        pids="$pids $!"
    done
    wait $pids                     # `wait` bare would also wait for the fixture server
}
short=0
for round in 1 2 3 4 5; do
    rmd=$work/md-race-$round
    race "$rmd" o/good o/via-card loom-fun/x x/clash
    n=$(python3 -c 'import json, sys; print(len(json.load(open(sys.argv[1]))["models"]))' \
        "$rmd/models.json.added" 2> /dev/null || echo 0)
    [ "$n" = 4 ] || short=$((short + 1))
done
check "four installs at once all reach the record, in each of five rounds" "$short" 0

# and an install waits for that lock rather than writing through it: the lock is held here for three seconds, and the
# install started under it is still running one second in, and has written no record until it is let go
rmd=$work/md-held
mkdir -p "$rmd"
flag=$work/lock-held
python3 - "$rmd" "$flag" << 'HOLD' &
import fcntl, os, sys, time
held = os.open(sys.argv[1], os.O_RDONLY)
fcntl.flock(held, fcntl.LOCK_EX)
with open(sys.argv[2], "w") as fh:
    fh.write("held\n")
time.sleep(3)
HOLD
holder=$!
for _ in $(seq 40); do [ -e "$flag" ] && break; sleep 0.05; done
check "the models dir lock is held" "$([ -e "$flag" ] && echo yes || echo no)" yes
ONEBIT_MODELS_JSON="$work/models.json" ONEBIT_MODELS_SIG="$work/models.json.sha256.sig" \
ONEBIT_MODELS_DIR="$rmd" ONEBIT_MODEL_BASE="http://127.0.0.1:$port" \
ONEBIT_MODELS_VERIFIER="$py" ONEBIT_MODELS_PUB="$work/pub.hex" \
python3 "$get" o/good > "$work/held-install.log" 2>&1 &
under=$!
sleep 1
check "an install under the held lock is still waiting" "$(kill -0 "$under" 2> /dev/null && echo waiting || echo done)" waiting
check "and it has written no record yet" "$([ -e "$rmd/models.json.added" ] && echo written || echo none)" none
wait "$under"
wait "$holder"
check "it records once the lock is let go" \
    "$(python3 -c 'import json, sys; print(sorted(json.load(open(sys.argv[1]))["models"]))' "$rmd/models.json.added" \
        2> /dev/null)" "['good']"

# ── 1d. an install killed while it writes the record: the record is the old one, byte for byte, because the new one is
# only ever renamed into place; the model it had already fetched stays on the stick and is not in the record, since the
# install never got to say so; and the next install finishes the job. The record is seeded with 20000 entries first so
# that the dump takes long enough to be interrupted for certain, not by luck.
rmd=$work/md-kill
mkdir -p "$rmd"
python3 - "$rmd/models.json.added" << 'SEED'
import json, sys
models = {f"seed{i}": [{"name": "w.gguf", "sha256": "0" * 64, "size": 1}] for i in range(20000)}
with open(sys.argv[1], "w") as fh:
    json.dump({"format": 1, "models": models}, fh, indent=1, sort_keys=True)
    fh.write("\n")
SEED
before=$(sha256sum "$rmd/models.json.added" | cut -d' ' -f1)
ONEBIT_MODELS_JSON="$work/models.json" ONEBIT_MODELS_SIG="$work/models.json.sha256.sig" \
ONEBIT_MODELS_DIR="$rmd" ONEBIT_MODEL_BASE="http://127.0.0.1:$port" \
ONEBIT_MODELS_VERIFIER="$py" ONEBIT_MODELS_PUB="$work/pub.hex" \
python3 "$get" o/good > "$work/killed.log" 2>&1 &
kpi=$!
for _ in $(seq 300000); do                 # kill it in the window where the .part exists: that is inside the write
    [ -e "$rmd/models.json.added.part" ] && break
    kill -0 "$kpi" 2> /dev/null || break
done
kill -9 "$kpi" 2> /dev/null
wait "$kpi" 2> /dev/null
check "the install was killed with its .part half written" \
    "$([ -e "$rmd/models.json.added.part" ] && echo in-the-write || echo not-in-the-write)" in-the-write
check "and the record is byte for byte the one from before" \
    "$(sha256sum "$rmd/models.json.added" | cut -d' ' -f1)" "$before"
check "and the model it had fetched is on the stick" \
    "$([ -e "$rmd/good/parameter/renamed.gguf" ] && echo here || echo absent)" here
check "and that model is not in the record, which never claimed it" \
    "$(python3 -c 'import json, sys; print("good" in json.load(open(sys.argv[1]))["models"])' "$rmd/models.json.added")" False
out=$(ONEBIT_MODELS_JSON="$work/models.json" ONEBIT_MODELS_SIG="$work/models.json.sha256.sig" \
    ONEBIT_MODELS_DIR="$rmd" ONEBIT_MODEL_BASE="http://127.0.0.1:$port" \
    ONEBIT_MODELS_VERIFIER="$py" ONEBIT_MODELS_PUB="$work/pub.hex" python3 "$get" o/good 2>&1)
rc=$?
check "the next install of it succeeds" "$rc" 0
check "and it records what the killed one could not" \
    "$(python3 -c 'import json, sys; m = json.load(open(sys.argv[1]))["models"]; print("good" in m, len(m))' \
        "$rmd/models.json.added")" "True 20001"
check "and leaves no half-written record behind" \
    "$([ -e "$rmd/models.json.added.part" ] && echo left-over || echo gone)" gone

# ── 2. a corrupted download is refused, named, and leaves nothing behind
md=$work/md-bad
run "$work/models.json" "$md" o/bad
nz "$rc" "a corrupted download exits non-zero"
has "it says REFUSED and names the file" "$out" "REFUSED @checkpoint/w.gguf"
has "it prints the digest it got against the one it wanted" "$out" "sha256"
[ -e "$md/bad/parameter/renamed.gguf" ] && bad "the corrupted file is NOT at the destination" ||
    ok "the corrupted file is NOT at the destination"
[ -e "$md/bad/parameter/renamed.gguf.part" ] && bad "the corrupted .part is deleted" ||
    ok "the corrupted .part is deleted"

# ── 3. a transfer failure keeps the .part, so the next run resumes instead of starting over
md=$work/md-missing
run "$work/models.json" "$md" o/missing
nz "$rc" "a failed transfer exits non-zero"
has "it says the transfer failed" "$out" "transfer failed"
[ -e "$md/missing/parameter/renamed.gguf" ] && bad "nothing is installed from a failed transfer" ||
    ok "nothing is installed from a failed transfer"

# ── 4. an origin the card's own model.json supplies is used, not guessed
md=$work/md-via-card
run "$work/models.json" "$md" o/via-card
check "a card-resolved origin installs" "$rc" 0
[ -f "$md/via-card/parameter/v.bin" ] && ok "the card-resolved file is installed" ||
    bad "the card-resolved file is installed"

# ── 5. an origin neither the manifest nor the card can place is refused BY NAME, not silently skipped
md=$work/md-nosource
run "$work/models.json" "$md" o/nosource
nz "$rc" "a model with an unplaceable origin fails"
has "it names the file it cannot place" "$out" "NO SOURCE @vision/v.bin"
[ -e "$md/nosource/parameter/v.bin" ] && bad "nothing is installed under a guessed path" ||
    ok "nothing is installed under a guessed path"

# ── 6. a name two orgs carry: refused, both ids named (the picker's plan is written by name)
md=$work/md-dup
run "$work/models.json" "$md" dup
nz "$rc" "an ambiguous name is refused"
has "it names the first id" "$out" "loom-draft/x"
has "it names the second id" "$out" "loom-fun/x"
run "$work/models.json" "$md" loom-fun/x
check "the id itself still works" "$rc" 0

# ── 7. a card cannot write outside the model's own directory (review of #4031: both of these wrote, rc 0)
md=$work/md-esc-rel
run "$work/models.json" "$md" o/esc-rel
check "a card that climbs out of its directory exits 4" "$rc" 4
has "it says the path leaves the model directory" "$out" "leaves"
[ -e "$md/escaped.gguf" ] && bad "nothing is written one directory up" || ok "nothing is written one directory up"
md=$work/md-esc-abs
run "$work/models.json" "$md" o/esc-abs
check "a card that names an absolute path exits 4" "$rc" 4
[ -e "$work/outside/ABSOLUTE.gguf" ] && bad "nothing is written to an absolute path" ||
    ok "nothing is written to an absolute path"

# ── 8. a model this release does not carry
run "$work/models.json" "$work/md-none" nope
has "an unknown model is refused" "$out" "not in this release's manifest"

# ── 9. a manifest nobody signed is not read: nothing is fetched, and --allow-unsigned is how a hand-built image says so
# out loud. The count of what the fixture server handed out must not move across the refusals below - refusing after
# the transfer would be a different (and worse) thing than refusing before it.
before=$(grep -c 'GET /up/' "$work/server.log" 2> /dev/null || true)
cp "$work/models.json" "$work/unsigned.json"
md=$work/md-unsigned
run "$work/unsigned.json" "$md" o/good
check "a manifest with no signature exits 4" "$rc" 4
has "it says the manifest is not signed" "$out" "is not signed"
[ -d "$md/good" ] && bad "nothing is installed from an unsigned manifest" || ok "nothing is installed from an unsigned manifest"
moved=$(grep -c 'GET /up/' "$work/server.log" 2> /dev/null || true)
check "no file is fetched for an unsigned manifest" "$moved" "$before"
run "$work/unsigned.json" "$md" --allow-unsigned o/good
check "--allow-unsigned waives a missing signature" "$rc" 0
has "and says so rather than looking verified" "$out" "NOTE"
[ -f "$md/good/tokenizer.json" ] && ok "--allow-unsigned installs the model" || bad "--allow-unsigned installs the model"

# ── 10. a manifest changed after it was signed: refused, digest against digest, and the flag does not help. The trio
# lives in its own directory so the signed line still names it (models.json), as a real one does.
mkdir -p "$work/edited"
cp "$work/models.json" "$work/edited/models.json"
cp "$work/models.json.sha256" "$work/edited/models.json.sha256"
cp "$work/models.json.sha256.sig" "$work/edited/models.json.sha256.sig"
printf ' ' >> "$work/edited/models.json"
before=$(grep -c 'GET /up/' "$work/server.log" 2> /dev/null || true)
run "$work/edited/models.json" "$work/md-edited" o/good
check "a manifest changed after signing exits 4" "$rc" 4
has "it prints the digest it got against the signed one" "$out" "not the manifest this release key signed"
run "$work/edited/models.json" "$work/md-edited" --allow-unsigned o/good
nz "$rc" "--allow-unsigned does NOT waive a signature that does not hold"

# ── 11. a signature that is not this release's: another key, and a signature over the same digest made for another
# document (--domain), which is exactly what a re-used signing step would produce
python3 -c 'import os, sys; open(sys.argv[1], "wb").write(os.urandom(32))' "$work/other"
python3 -I "$py" sign "$work/models.json.sha256" --key "$work/other" --key-id other-v1 --domain models \
    --out "$work/other.sig" > /dev/null 2>&1
sig=$work/other.sig
run "$work/models.json" "$work/md-other" o/good
check "a signature from another key exits 4" "$rc" 4
has "it names the key that signed it instead" "$out" "not by this release key"
python3 -I "$py" sign "$work/models.json.sha256" --key "$work/seed" --key-id test-v1 --domain stick-set \
    --out "$work/stick.sig" > /dev/null 2>&1
sig=$work/stick.sig
run "$work/models.json" "$work/md-stick" o/good
check "a stick-set signature over the same digest exits 4" "$rc" 4
run "$work/models.json" "$work/md-stick" --allow-unsigned o/good
nz "$rc" "and --allow-unsigned does not waive it either"
sig=
# ── 12. the two paths a hand-built or woof image takes: no baked key, and a verifier that is not there. Both refuse
# before anything is fetched, and they name what they looked for.
pub=$work/no-pub.hex
run "$work/models.json" "$work/md-nopub" o/good
check "no release public key exits 4" "$rc" 4
has "it names the key it looked for" "$out" "no release public key at"
pub=
ver=$work/no-verifier.py
run "$work/models.json" "$work/md-nover" o/good
check "a verifier that cannot be imported exits 4" "$rc" 4
has "it says nothing is installed unverified" "$out" "nothing is installed unverified"
ver=
# ── 13. a signed document that names the manifest twice says nothing about which line is it: refused as ambiguous,
# not resolved to the first one
mkdir -p "$work/two"
cp "$work/models.json" "$work/two/models.json"
{ printf '%064d  os/models.json\n' 0; cat "$work/models.json.sha256"; } > "$work/two/models.json.sha256"
python3 -I "$py" sign "$work/two/models.json.sha256" --key "$work/seed" --key-id test-v1 --domain models \
    --out "$work/two/models.json.sha256.sig" > /dev/null 2>&1
run "$work/two/models.json" "$work/md-two" o/good
check "a signed document naming the manifest twice exits 4" "$rc" 4
has "it says it is ambiguous rather than tampered" "$out" "a signed document names each file once"
after=$(grep -c 'GET /up/' "$work/server.log" 2> /dev/null || true)
check "no file was fetched for any unverified manifest" "$after" "$before"
# ── 20. the read side: what a stick holds, against the same manifest and the same paths the download wrote. Read-only,
# so the fixture server's request count does not move and nothing on the stick is repaired.
mdv=$work/md-verify
cp -a "$work/md-good" "$mdv"
cp "$work/md-good/models.json.added" "$work/added-pristine.json"
requests=$(grep -c 'GET ' "$work/server.log" 2> /dev/null || true)
# engine#3868 signing (owner decision 2026-12-10): the record says what the IMAGE shipped, so only a record the release
# key signed may say `shipped`. A stick whose record carries no signature - a dev build, a woof build - has its bytes
# checked against the signed manifest all the same, and reads `unverifiable` rather than either `verified` or a failure.
runv "$work/models.json" "$mdv"
check "a stick whose record is not signed does not fail the verify" "$rc" 0
has "and its bytes are still the manifest's" "$out" "good: 5 of 5 file(s) match"
has "and it reads unverifiable, not verified" "$out" \
    "unverifiable          good: 5 of 5 file(s) match"
has "and says why the record cannot be checked" "$out" "there is no models.json"
has "and the summary counts it apart" "$out" \
    "1 model(s) on this stick: 0 verified, 0 verified after the cut, 0 changed, 0 missing, 0 unverified, 1 unverifiable"
check "verify fetched nothing" "$(grep -c 'GET ' "$work/server.log" 2> /dev/null || true)" "$requests"
has "it says where the record says the model came from" "$out" "recorded: hub up/card@r1, up/ckpt@rc, up/vision@rv"
out_recorded=$(printf '%s\n' "$out" | sed -n 's/.*recorded: \(hub [^;]*\).*/\1/p' | head -1)
check "the phrase the verifier prints is the whole of the line's tail" "$out_recorded" \
    "hub up/card@r1, up/ckpt@rc, up/vision@rv"
check "and the fetch tool reads that same phrase back out of the record" "$(printf '%s' "$rec" | cut -f2)" \
    "$out_recorded"
has "and the record file carries the catalogue digest its bytes were verified against" \
    "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["against"])' "$mdv/models.json.added")" \
    "$(cut -c1-64 "$work/models.json.sha256")"

# the same stick, signed the way mkimage.sh signs it at the cut: now the record can be read, and what it says about a
# model a fetch added is `added after the cut` - the fetch's own word, which is exactly what an unsigned delta is worth
signrec() {   # signrec <models dir>: models.json.sha256 + its signature, as `mkimage.sh` writes them
    ( cd "$1" && sha256sum models.json > models.json.sha256 ) || return 1
    python3 -I "$py" sign "$1/models.json.sha256" --key "$work/seed" --key-id test-v1 --domain stick-record \
        --out "$1/models.json.sha256.sig" > /dev/null 2>&1
}
# base_from_added <models dir> <shipped JSON list>: the image's own record, built from the fetch's entry so the two
# files name the same files; a model it lists as shipped stops being an entry a fetch added
base_from_added() {
    python3 - "$1" "$2" "$3" << 'PY2'
import json, sys
d, shipped, pristine = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
added = json.load(open(d + "/models.json.added"))
models = added["models"] or json.load(open(pristine))["models"]
doc = {"format": 1, "models": models, "shipped": shipped}
json.dump(doc, open(d + "/models.json", "w"), indent=1, sort_keys=True)
added["models"] = {k: v for k, v in added["models"].items() if k not in shipped}
json.dump(added, open(d + "/models.json.added", "w"), indent=1, sort_keys=True)
PY2
}
base_from_added "$mdv" '["good"]' "$work/added-pristine.json"
signrec "$mdv"
runv "$work/models.json" "$mdv"
check "a signed record verifies the same bytes" "$rc" 0
has "and the model the image shipped reads plain verified" "$out" "verified              good: 5 of 5 file(s) match"
has "and the NOTE names the signature that says so" "$out" "carries the release key's signature"
has "and the summary counts it as shipped" "$out" \
    "1 model(s) on this stick: 1 verified, 0 verified after the cut, 0 changed, 0 missing, 0 unverified, 0 unverifiable"
has "and still says where the appended entry says its bytes came from" "$out" \
    "recorded: hub up/card@r1, up/ckpt@rc, up/vision@rv"
check "the model is not called added after the cut" "$(printf '%s\n' "$out" | grep -c 'after the cut good:')" 0

# the image shipped NOTHING (or shipped something else) and this model is here anyway: signed record, so the answer is
# `verified after the cut` rather than a guess
base_from_added "$mdv" '[]' "$work/added-pristine.json"
signrec "$mdv"
runv "$work/models.json" "$mdv"
check "a model the signed record does not list as shipped still exits 0" "$rc" 0
has "and it is called verified after the cut" "$out" "verified after the cut good: 5 of 5 file(s) match"
has "and the summary counts it apart from the ones that shipped" "$out" \
    "1 model(s) on this stick: 0 verified, 1 verified after the cut, 0 changed"

# a signed record whose `shipped` list is absent cannot say which models the image carried, so it does not guess
python3 - "$mdv/models.json" << 'OLD'
import json, sys
p = sys.argv[1]
with open(p) as fh:
    doc = json.load(fh)
doc.pop("shipped", None)
with open(p, "w") as fh:
    json.dump(doc, fh)
OLD
signrec "$mdv"
runv "$work/models.json" "$mdv"
check "a signed record with no shipped list leaves the state alone" "$rc" 0
check "a record that cannot say does not guess" "$(printf '%s\n' "$out" | grep -c 'after the cut good:')" 0
has "and the model reads verified on the signed manifest alone" "$out" "verified              good: 5 of 5 file(s) match"

# a record EDITED after the cut: its digest is no longer the line the release key signed, so the shipped list it now
# carries is worth nothing - every model drops to unverifiable, and the tool says why instead of failing the stick
base_from_added "$mdv" '["good"]' "$work/added-pristine.json"
signrec "$mdv"
python3 - "$mdv/models.json" << 'TAMPER'
import json, sys
p = sys.argv[1]
with open(p) as fh:
    doc = json.load(fh)
doc["shipped"] = []
with open(p, "w") as fh:
    json.dump(doc, fh)
TAMPER
runv "$work/models.json" "$mdv"
check "a record rewritten after the cut does not fail the verify" "$rc" 0
has "and every model reads unverifiable" "$out" "unverifiable          good: 5 of 5 file(s) match"
has "and it names the rewrite as the reason" "$out" "the record was rewritten after the cut"
# a signature that is not this release key's is the same answer: broken, not trusted
base_from_added "$mdv" '["good"]' "$work/added-pristine.json"
signrec "$mdv"
printf 'nonsense\n' > "$mdv/models.json.sha256.sig"
runv "$work/models.json" "$mdv"
check "a record signature that does not verify does not fail the verify" "$rc" 0
has "and it reads unverifiable" "$out" "unverifiable          good: 5 of 5 file(s) match"

# a record that is not JSON at all is not obeyed and not fatal: the states stand on the signed manifest alone
base_from_added "$mdv" '["good"]' "$work/added-pristine.json"
printf 'not json at all\n' > "$mdv/models.json"
rm -f "$mdv/models.json.sha256" "$mdv/models.json.sha256.sig"
runv "$work/models.json" "$mdv"
check "an unreadable record does not fail the verify" "$rc" 0
has "and the signed manifest still decides" "$out" "good: 5 of 5 file(s) match"
has "and it says the record cannot be vouched for rather than guessing" "$out" \
    "is not a record this release can vouch for"

# a record entry with neither a repository nor a revision is the release's own, not an unknown: the release catalogue put
# the file there and there was nothing to fetch, so `recorded: release` is the answer, not "no origin recorded"
cp "$work/added-pristine.json" "$mdv/models.json.added"
python3 - "$mdv/models.json.added" << 'STRIP'
import json, sys
p = sys.argv[1]
with open(p) as fh:
    doc = json.load(fh)
for files in doc["models"].values():
    for f in files:
        f.pop("repo", None)
        f.pop("revision", None)
with open(p, "w") as fh:
    json.dump(doc, fh)
STRIP
base_from_added "$mdv" '["good"]' "$work/added-pristine.json"
signrec "$mdv"
runv "$work/models.json" "$mdv"
check "a record with no repository or revision still verifies" "$rc" 0
has "and it says the release put these bytes here" "$out" "recorded: release"
case $out in *"no origin recorded"*) bad "it never calls the origin unknown" ;;
    *) ok "it never calls the origin unknown" ;; esac

# a record entry that is not a file object at all is not an origin and not a crash: the record is that
# hand-editable, and this tool is the one that reports trust, so it drops the entry and says what it can (review of #4070)
cp "$work/added-pristine.json" "$mdv/models.json.added"
python3 - "$mdv/models.json.added" << 'JUNK'
import json, sys
p = sys.argv[1]
with open(p) as fh:
    doc = json.load(fh)
doc["models"]["good"] = ["junk"]
with open(p, "w") as fh:
    json.dump(doc, fh)
JUNK
base_from_added "$mdv" '["good"]' "$work/added-pristine.json"
signrec "$mdv"
runv "$work/models.json" "$mdv"
check "a hand-edited record entry does not fail the verify" "$rc" 0
has "and the manifest still decides" "$out" "good: 5 of 5 file(s) match"
has "and the entry that is not a file reads as the release's own" "$out" "recorded: release"

# the bytes are not the release's: `changed`, the file named, exit 1
# same length as the pinned file, so the digest is what decides and not the size
printf 'WEIGHTS-9999999999\n' > "$mdv/good/parameter/renamed.gguf"
runv "$work/models.json" "$mdv"
check "a file that is not the release's exits 1" "$rc" 1
has "it is called changed" "$out" "changed"
has "and the file is named" "$out" "@checkpoint/w.gguf (its sha256 is not the manifest's"
# a pinned file that is gone: `missing`, not `changed`, and named
rm -f "$mdv/good/parameter/renamed.gguf" "$mdv/good/tokenizer.json"
runv "$work/models.json" "$mdv"
check "an incomplete model exits 1" "$rc" 1
has "it is called missing" "$out" "missing"
has "and the absent file is named" "$out" "absent: tokenizer.json"
# a bucket the manifest does not name is REPORTED, and does not fail: a repository the user fetched is not a fault
mkdir -p "$work/md-notmine/stranger"
printf 'gguf\n' > "$work/md-notmine/stranger/w.gguf"
runv "$work/models.json" "$work/md-notmine"
check "a model not from the release does not fail" "$rc" 0
has "it is named as such" "$out" "not from the release  stranger: 1 file(s)"
has "and counted" "$out" \
    "1 model(s) on this stick: 0 verified, 0 verified after the cut, 0 changed, 0 missing, 0 unverified"
has "with the other bucket in its own count" "$out" "0 ambiguous, 1 not from the release"
check "a catalogue model the stick does not carry is not listed" "$(printf '%s\n' "$out" | wc -l | tr -d ' ')" 3
# the manifest still decides: an untrusted one stops the verify with 4, before any file is hashed
mkdir -p "$work/unsigned"
cp "$work/models.json" "$work/unsigned/models.json"
runv "$work/unsigned/models.json" "$mdv"
check "an unsigned manifest is refused before anything is checked" "$rc" 4
has "naming what is missing" "$out" "is not signed"
# a file inside a manifest-named bucket that the manifest does not pin is neither invisible nor harmless: it is the
# directory llama.cpp reads, so it is named, counted, and fails the run (review of #4055)
mde=$work/md-extra
cp -a "$work/md-good" "$mde"
printf 'stray shard\n' > "$mde/good/parameter/renamed-00002-of-00003.gguf"
runv "$work/models.json" "$mde"
check "a stray file in a verified bucket exits 1" "$rc" 1
has "it is called stray" "$out" "stray                 good: 5 of 5 file(s) match"
has "and the file is named" "$out" "1 file(s) the manifest does not name here: parameter/renamed-00002-of-00003.gguf"
has "and counted as its own state" "$out" \
    "0 changed, 0 missing, 0 unverified, 0 unverifiable, 1 with files the manifest does not name"
# a pinned file the manifest states no digest for cannot be called the release's bytes, and is not `changed` either
mdu=$work/md-undig
cp -a "$work/md-good" "$mdu"
python3 - "$work" << 'PY_VERIFY'
import json, sys
work = sys.argv[1]
doc = json.load(open(f"{work}/models.json"))
doc["models"]["o/good"]["files"] = [dict(f, sha256="") if f["name"] == "tokenizer.json" else f
                                    for f in doc["models"]["o/good"]["files"]]
json.dump(doc, open(f"{work}/nodigest.json", "w"), indent=1)
PY_VERIFY
printf '%s  nodigest.json\n' "$(sha256sum "$work/nodigest.json" | cut -c1-64)" > "$work/nodigest.json.sha256"
python3 -I "$py" sign "$work/nodigest.json.sha256" --key "$work/seed" --key-id test-v1 --domain models \
    > /dev/null 2>&1 || { echo "model_get_test: FAIL: cannot sign the nodigest fixture manifest"; exit 1; }
runv "$work/nodigest.json" "$mdu"
check "a pinned file with no digest exits 1" "$rc" 1
has "it is called unverified, not changed" "$out" "unverified            good: 4 of 5 file(s) match"
has "and says nobody compared its bytes" "$out" "no digest in the manifest, so unverified: tokenizer.json"

echo
# ── 14. a repository the user names: the one source nothing of ours signs. Its bytes are verified against the digest
# the HUB states for the commit the revision resolves to - and the install says which claim it rests on.
md=$work/md-hf
run "$work/models.json" "$md" hf/one
check "a repository id installs" "$rc" 0
check "into a bucket named after the repository" "$(cat "$md/one/w.gguf" 2> /dev/null)" "HF-ONE-1234567890"
has "it says the digest is the Hub's" "$out" "stated by the Hub"
has "and that it is not the release's digest" "$out" "not in this release's manifest"
# ── 15. nothing to verify against: a GGUF the Hub states no digest for is refused, and nothing is created
run "$work/models.json" "$work/md-hfnod" hf/nodigest
check "a GGUF with no stated digest exits 5" "$rc" 5
has "it says there is nothing to verify against" "$out" "no GGUF here carries a digest the Hub states"
check "and installs nothing" "$(ls "$work/md-hfnod" 2> /dev/null | wc -l | tr -d ' ')" 0
# ── 16. two GGUFs and no --file: refused and listed, because choosing a quant is not this tool's call
run "$work/models.json" "$work/md-hftwo" hf/two
check "two GGUFs and no --file exits 4" "$rc" 4
has "it lists what it could have taken" "$out" "b.gguf"
run "$work/models.json" "$work/md-hftwo" hf/two --file b.gguf
check "--file installs the one named" "$rc" 0
check "and only that one" "$(ls "$work/md-hftwo/two")" "b.gguf"
run "$work/models.json" "$work/md-hftwo2" hf/two --file c.gguf
check "a --file the repository does not have exits 4" "$rc" 4
# ── 17. the digest the Hub states and the bytes that arrive disagree: refused, .part deleted, nothing installed
run "$work/models.json" "$work/md-hfbad" hf/bad
check "bytes that are not the stated digest exit 3" "$rc" 3
has "it names the pair" "$out" "is not"
check "nothing was installed" "$(ls "$work/md-hfbad/bad" 2> /dev/null | wc -l | tr -d ' ')" 0
check "and no empty model directory is left behind (engine#4058)" \
    "$([ -e "$work/md-hfbad/bad" ] && echo there || echo absent)" absent
# ── 18. a repository the Hub does not have: refused with the request it made, not with a traceback
run "$work/models.json" "$work/md-hfnone" hf/nothere
check "a repository the Hub does not have exits 5" "$rc" 5
has "naming the request it made" "$out" "the Hub did not answer"

# ── 19. --file on a model the release names is a no-op the user would not notice, so it is refused: the release's
# digests install every file it lists, and picking one is a repository question
run "$work/models.json" "$work/md-hffile" o/good --file w.gguf
check "--file on a manifest model exits 4" "$rc" 4
has "it says why" "$out" "is installed whole"
check "and nothing was fetched" "$(ls "$work/md-hffile" 2> /dev/null | wc -l | tr -d ' ')" 0

echo
# ── 20. a repository whose name is a release model's name: its bucket is the SAME directory, so a fetch here would
# replace the release's signed bytes with the Hub's, report success, and leave the per-stick check blaming the release
# for the change. Refused, and the release's bytes are untouched (review of #4051).
md=$work/md-clash
run "$work/models.json" "$md" x/clash
check "the release model installs first" "$rc" 0
check "with the release's bytes" "$(cat "$md/clash/w2.gguf" 2> /dev/null)" "RELEASE-BYTES"
run "$work/models.json" "$md" hf/clash
check "a repository that would land in its bucket exits 4" "$rc" 4
has "it names the file it would have replaced" "$out" "$md/clash/w2.gguf is not this fetch's"
check "the release's bytes are untouched" "$(cat "$md/clash/w2.gguf" 2> /dev/null)" "RELEASE-BYTES"
check "and nothing else appeared in the bucket" "$(ls "$md/clash" | tr '\n' ' ')" "w2.gguf "
# the same repository fetched twice is not a collision: the second run finds its own bytes and reports them
run "$work/models.json" "$work/md-hf2" hf/one
check "a first fetch installs" "$rc" 0
run "$work/models.json" "$work/md-hf2" hf/one
check "fetching it again is not refused" "$rc" 0
has "it reports the file it already has" "$out" "have w.gguf"

echo
# ── 21. a shard set: llama.cpp loads the set or nothing, so --file on one shard installs the set it belongs to, and a
# set with a shard missing is refused instead of installed as a fragment that carries this tool's verification claim
# (engine#4058)
md=$work/md-sharded
run "$work/models.json" "$md" hf/sharded --file w-00001-of-00002.gguf
check "--file on one shard exits 0" "$rc" 0
check "and installs the whole set" "$(ls "$md/sharded" | tr '\n' ' ')" "w-00001-of-00002.gguf w-00002-of-00002.gguf "
check "with each shard's own bytes" "$(cat "$md/sharded/w-00002-of-00002.gguf")" "SHARD-2"
has "it says it took a set, not the file named" "$out" "2 shard(s) of one model"
run "$work/models.json" "$work/md-sharded2" hf/sharded
check "a complete set needs no --file" "$rc" 0
check "and installs the same two shards" "$(ls "$work/md-sharded2/sharded" | wc -l | tr -d ' ')" 2
run "$work/models.json" "$work/md-shardone" hf/shardone --file w-00001-of-00002.gguf
check "a set with a shard missing exits 4" "$rc" 4
has "it says a fragment is not loadable" "$out" "a shard on its own is not something llama.cpp can load"
has "and names the absent shard" "$out" "w-00002-of-00002.gguf"
check "and installs nothing" "$(ls "$work/md-shardone" 2> /dev/null | wc -l | tr -d ' ')" 0

# ── 24. two GGUFs with one basename: refused when the run would install both, installed when --file names the one
# wanted -- a bucket names a file, so the rule is about the files being installed, not about the repository
# (engine#4058 review; measured on ggml-org/models-moved, where checking the whole listing first made every --file in
# the repository uninstallable)
run "$work/models.json" "$work/md-twobase" hf/twobase
check "two GGUFs with one basename and no --file exit 4" "$rc" 4
has "it says one name cannot be both" "$out" "one name cannot be both"
check "and installs nothing" "$(ls "$work/md-twobase" 2> /dev/null | wc -l | tr -d ' ')" 0
run "$work/models.json" "$work/md-twobase2" hf/twobase --file q4/w.gguf
check "--file naming one of them installs it" "$rc" 0
check "and only that file" "$(ls "$work/md-twobase2/twobase" | tr '\n' ' ')" "w.gguf "
check "with the bytes the user asked for" "$(cat "$work/md-twobase2/twobase/w.gguf")" "Q4-BYTES"
# the real-Hub shape: a repository that holds two same-named GGUFs *and* an unrelated shard set. --file on the set
# installs it; the collision is not this run's problem.
run "$work/models.json" "$work/md-mixed" hf/mixed --file s-00001-of-00002.gguf
check "a collision elsewhere does not block --file on an unrelated set" "$rc" 0
check "and the whole set is installed" "$(ls "$work/md-mixed/mixed" | tr '\n' ' ')" "s-00001-of-00002.gguf s-00002-of-00002.gguf "

# ── 25. a tree listing the Hub would page: refused by name, not read as a repository with no GGUF (engine#4058)
run "$work/models.json" "$work/md-huge" hf/huge
check "a full tree page exits 5" "$rc" 5
has "it says the listing came back a full page" "$out" "came back a full page"
check "and installs nothing" "$(ls "$work/md-huge" 2> /dev/null | wc -l | tr -d ' ')" 0

# ── 26. a transfer killed mid-write: the .part survives, nothing is renamed into place, and the next run RESUMES it
# against a server that answers Range with 206, which python3 -m http.server cannot do (engine#4058)
port2=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
python3 "$here/range_server.py" --dir "$serve" --port "$port2" --bps 400000 > "$work/range.log" 2>&1 &
rngsrv=$!
i=0
while [ $i -lt 100 ]; do grep -q "^READY" "$work/range.log" 2> /dev/null && break; i=$((i + 1)); sleep 0.1; done
md=$work/md-slow
setsid env ONEBIT_MODELS_JSON="$work/models.json" ONEBIT_MODELS_SIG="$work/models.json.sha256.sig" \
    ONEBIT_MODELS_DIR="$md" ONEBIT_LICENCE_STORE="$work/licences.json" \
    ONEBIT_MODEL_BASE="http://127.0.0.1:$port2" ONEBIT_MODELS_VERIFIER="$py" ONEBIT_MODELS_PUB="$work/pub.hex" \
    python3 "$get" hf/slow --file big.gguf > "$work/slow1.out" 2>&1 &
toolpid=$!
i=0
partfile=$md/slow/big.gguf.part
while [ $i -lt 300 ]; do
    sz=$(stat -c %s "$partfile" 2> /dev/null || echo 0)
    [ "$sz" -gt 100000 ] && break
    i=$((i + 1)); sleep 0.1
done
kill -9 -"$toolpid" 2> /dev/null           # the whole group: the tool AND the curl it waits on
wait "$toolpid" 2> /dev/null
[ -e "$md/slow/big.gguf" ] && bad "a killed transfer leaves no final file" || ok "a killed transfer leaves no final file"
part=$(stat -c %s "$partfile" 2> /dev/null || echo 0)
if [ "$part" -gt 0 ] && [ "$part" -lt 3145728 ]; then ok "the .part survives the kill ($part of 3145728 bytes)"
else bad "no partial .part after the kill (got $part)"; fi
out=$(ONEBIT_MODELS_JSON="$work/models.json" ONEBIT_MODELS_SIG="$work/models.json.sha256.sig" \
    ONEBIT_MODELS_DIR="$md" ONEBIT_LICENCE_STORE="$work/licences.json" \
    ONEBIT_MODEL_BASE="http://127.0.0.1:$port2" ONEBIT_MODELS_VERIFIER="$py" ONEBIT_MODELS_PUB="$work/pub.hex" \
    python3 "$get" hf/slow --file big.gguf 2>&1)
rc=$?
check "the run after the kill exits 0" "$rc" 0
[ -e "$partfile" ] && bad "and removes the .part once verified" || ok "and removes the .part once verified"
check "with the file's own bytes" "$(sha256sum "$md/slow/big.gguf" 2> /dev/null | cut -c1-64)" "$(sha256sum "$serve/hf/slow/resolve/$(printf 'f%.0s' $(seq 40))/big.gguf" | cut -c1-64)"
has "the resumed request asked for a range, not the whole file again" "$(cat "$work/range.log")" "range=bytes="
has "and the server answered it 206" "$(cat "$work/range.log")" "-> 206"
kill "$rngsrv" 2> /dev/null

echo
# ── 22. a licence the registry does not put in PERMISSIVE (engine#3868 acceptance 5): the fetch is refused before any
# transfer, with the registry's own sentence kept VERBATIM, the terms, where they are, and the one command that records
# the acceptance - and nothing is created for a model nothing was fetched for
md=$work/md-nc
rm -f "$work/licences.json"
run "$work/models.json" "$md" o/nc
check "an unaccepted licence exits 6" "$rc" 6
has "and keeps the registry's own reason" "$out" "weights licence gemma is not in PERMISSIVE"
has "and names the terms" "$out" "card mit / weights gemma"
has "and where those terms are" "$out" "https://x/nc"
has "and the command that records the acceptance" "$out" "--accept-licence o/nc"
has "and says nothing was fetched" "$out" "nothing was fetched"
[ -e "$md/nc" ] && bad "no bucket is created for it" || ok "no bucket is created for it"
[ -e "$work/licences.json" ] && bad "refusing a licence writes no store" || ok "refusing a licence writes no store"

# 22b. the refusal is per model: the one whose terms need accepting is refused, and the rest of the same run installs
md=$work/md-mixed
run "$work/models.json" "$md" o/nc o/good
check "a mixed run exits 6" "$rc" 6
[ -f "$md/good/parameter/renamed.gguf" ] && ok "the model whose licence needs no acceptance is installed" ||
    bad "the model whose licence needs no acceptance is installed"
[ -e "$md/nc" ] && bad "and the refused model is not" || ok "and the refused model is not"

# 22c. a licence that needs no acceptance is never asked about, and no store is invented for it
run "$work/models.json" "$work/md-good3" o/good
check "a permissive licence fetches without a store" "$rc" 0
[ -e "$work/licences.json" ] && bad "and no store is created for it" || ok "and no store is created for it"

# ── 23. --accept-licence records it in the ENGINE's store shape AND vocabulary (same file, schema and key:
# `accepted.<licence key>` with `at` and `shown`), and then the same fetch that was refused goes through
rm -f "$work/licences.json"
run "$work/models.json" "$md" --accept-licence o/nc
check "accepting exits 0" "$rc" 0
has "and says what was accepted, in the registry's words" "$out" "accepted o/nc: weights licence gemma is not in PERMISSIVE"
has "and names the licence key the engine speaks in" "$out" 'recorded licence "gemma"'
python3 - "$work/licences.json" > "$work/schema.txt" 2>&1 << 'PY'
import json, re, sys
d = json.load(open(sys.argv[1]))
accepted = d.get("accepted") or {}
print("outer", sorted(accepted))
e = accepted.get("gemma") or {}
print("keys", sorted(e))
print("stamp", bool(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", e.get("at") or "")))
print("shown", e.get("shown"))
print("id-keyed", "o/nc" in accepted)
PY
has "the store is the engine's shape, keyed by the licence" "$(cat "$work/schema.txt")" "outer ['gemma']"
has "with the timestamp the engine writes" "$(cat "$work/schema.txt")" "stamp True"
has "and what the person was shown" "$(cat "$work/schema.txt")" "shown card mit / weights gemma"
has "and not by the model id, which the engine would never match" "$(cat "$work/schema.txt")" "id-keyed False"
run "$work/models.json" "$work/md-nc2" o/nc
check "after accepting, the fetch installs" "$rc" 0
[ -f "$work/md-nc2/nc/parameter/renamed.gguf" ] && ok "and the bytes are where the card links them" ||
    bad "and the bytes are where the card links them"

# ── 23b. a store the ENGINE wrote is honoured as it stands: `1bit models accept-licence gemma` on the box must satisfy
# the stick without a second acceptance, which is the whole reason the key is the licence and not the model id
rm -f "$work/licences.json"
printf '%s\n' '{"accepted": {"gemma": {"at": "2026-12-10T03:24:17Z", "shown": "gemma (https://x/nc)"}}}' \
    > "$work/licences.json"
run "$work/models.json" "$work/md-nc-engine" o/nc
check "an acceptance the engine wrote lets the fetch through" "$rc" 0
[ -f "$work/md-nc-engine/nc/parameter/renamed.gguf" ] && ok "and no second acceptance was asked for" ||
    bad "and no second acceptance was asked for"

# ── 23c. a manifest cut before the key existed (no `licence.key`) still gates, keyed by the model id: the shape this
# tool wrote before the review, so an older image's store keeps working
rm -f "$work/licences.json"
python3 - "$work/models.json" "$work/models-nokey.json" << 'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for m in d["models"].values():
    if isinstance(m.get("licence"), dict):
        m["licence"].pop("key", None)
json.dump(d, open(sys.argv[2], "w"), indent=1)
PY
cp "$work/models.json.sha256" "$work/models-nokey.json.sha256" 2>/dev/null || true
run "$work/models-nokey.json" "$work/md-nokey" --allow-unsigned --accept-licence o/nc
check "without a key in the manifest, accepting still exits 0" "$rc" 0
python3 - "$work/licences.json" > "$work/nokey.txt" << 'PY'
import json, sys
print("outer", sorted((json.load(open(sys.argv[1])).get("accepted") or {})))
PY
has "and the record falls back to the model id" "$(cat "$work/nokey.txt")" "outer ['o/nc']"

# ── 23d. ONEBIT_LICENCE_STORE may be a bare file name: the usage advertises the override, and dirname("store.json")
# is "" - makedirs on that fails, which made a documented knob unusable
rm -f "$work/store2.json"
( cd "$work" && ONEBIT_LICENCE_STORE=store2.json ONEBIT_MODELS_JSON="$work/models.json" \
    ONEBIT_MODELS_SIG="$work/models.json.sha256.sig" ONEBIT_MODELS_DIR="$work/md-rel" \
    ONEBIT_MODEL_BASE="http://127.0.0.1:$port" ONEBIT_MODELS_VERIFIER="$py" \
    ONEBIT_MODELS_PUB="$work/pub.hex" python3 "$get" --accept-licence o/nc > "$work/rel.out" 2>&1 )
rc=$?
check "a bare store name is taken relative to the working directory" "$rc" 0
[ -f "$work/store2.json" ] && ok "and the store is written there" || bad "and the store is written there"

# ── 24. accepting a licence that needs no acceptance records nothing and says so: a store entry would be a claim about
# a choice this machine never asked a person to make
rm -f "$work/licences.json"
run "$work/models.json" "$work/md-good3" --accept-licence o/good
check "accepting a permissive licence exits 0" "$rc" 0
has "and says no acceptance was needed" "$out" "no acceptance needed"
[ -e "$work/licences.json" ] && bad "and writes no store" || ok "and writes no store"

# ── 25. an id the manifest does not name is refused, not recorded: an acceptance of terms nobody can read is not one
run "$work/models.json" "$md" --accept-licence o/nosuch
check "--accept-licence on an unknown id exits 5" "$rc" 5
has "and says it is not in this release's manifest" "$out" "not in this release's manifest"
[ -e "$work/licences.json" ] && bad "and records nothing" || ok "and records nothing"

echo
if [ "$fails" -eq 0 ]; then echo "model_get_test: PASS"; else echo "model_get_test: $fails FAILED"; fi
[ "$fails" -eq 0 ] || exit 1
