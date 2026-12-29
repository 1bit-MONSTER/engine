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
# The Loom GPU route of `1bit serve` (app/loom_route.h, docs/loom-route.md), end to end without a GPU:
# tests/fake_loom_serve.py stands in for loom-serve and tests/fake_backend.py for llama-server.
#   - route chosen: a model with an entry (by name, and by sha256 + size) is served by loom-serve with the
#     entry's card; the reply comes back streamed and not, under the served name, with timings;
#   - field normalisation: llama-server's hints never reach loom-serve, n_predict becomes max_tokens, a real
#     `stop` is refused by serve with a 400 that names it, /v1/completions answers 501;
#   - fallback: no entry (the built-in, empty table; an entry for another model), --no-loom, a missing card,
#     and a llama.cpp-route option (--mtp) all take the llama-server route, the first two without a word;
#   - readiness failure: a card loom-serve fails to prepare ends serve at once with loom-serve's reason;
#   - a foreign process on the port is refused; a port taken before loom-serve binds it is relaunched.
#
# usage: tests/loom_route.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: loom_route.sh path/to/1bit}
here=$(cd "$(dirname "$0")" && pwd)
. "$here/serve_port.sh"
scratch=$(mktemp -d)
pid=
cleanup() {
    [ -n "$pid" ] && { kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; }
    [ -s "$scratch/impostor" ] && kill -9 "$(cat "$scratch/impostor")" 2>/dev/null
    rm -rf "$scratch"
}
trap cleanup EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

python3 - "$scratch" <<'PY'
import struct, sys
def gguf(path, arch="llama"):
    def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
    kv = [s("general.architecture") + struct.pack("<I", 8) + s(arch)]
    open(path, "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))
d = sys.argv[1]
gguf(d + "/plain.gguf")
gguf(d + "/other.gguf", "qwen3")
PY
mkdir -p "$scratch/cards/q"
echo '{"schema_version": 1, "model": {"id": "Org/Plain-Loom"}, "presets": {"chat": {"service": "chat", "execution": {"rows": 4, "draft_depth": 3}}}}' >"$scratch/cards/q/model.json"
size=$(stat -c %s "$scratch/plain.gguf")
sha=$(sha256sum "$scratch/plain.gguf" | cut -d' ' -f1)
cat >"$scratch/by-name.json" <<EOF
{"routes": [{"id": "plain-by-name", "card": "q", "gate": "test", "preset": "chat", "match": {"model": ["plain"]},
             "args": ["--memory_bytes=1000"], "env": {"FAKE_LOOM_ROUTE_ENV": "1"}}]}
EOF
cat >"$scratch/by-sha.json" <<EOF
{"routes": [{"id": "plain-by-sha", "card": "$scratch/cards/q", "gate": "test", "preset": "chat",
             "match": {"gguf_sha256": "$sha", "gguf_size": $size}}]}
EOF
cat >"$scratch/no-card.json" <<EOF
{"routes": [{"id": "plain-gone", "card": "gone", "gate": "test", "preset": "chat", "match": {"model": ["plain"]}}]}
EOF

loom=(--loom-serve "$here/fake_loom_serve.py" --llama-server "$here/fake_backend.py" --loom-cards "$scratch/cards")
start() {  # <log> <args...>: serve in the background on port 0; sets pid and api
    local log=$1; shift
    "$bin" serve --port 0 "$@" >"$log" 2>&1 &
    pid=$!
    local port
    port=$(serve_port_wait "$log" "$pid" 300) || { echo "FAIL serve never became ready ($*)"; cat "$log"; fail=1; return 1; }
    api="http://127.0.0.1:$port"
}
stop() { [ -n "$pid" ] && { kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; }; pid=; }
chat() { curl -s "$api/v1/chat/completions" -H 'Content-Type: application/json' -d "$1"; }

# --- route chosen, by name ------------------------------------------------------------------------
export FAKE_LOOM_LAST="$scratch/last.json"
# These cases serve FAKE GGUFs through fake backends. On a box whose GPU earns an in-process route (Intel Arc ->
# vulkan, engine#4980; NVIDIA -> cuda, engine#3883), `--device auto` would hand them to the in-process llama-serve,
# which cannot load a fake file ("serve never became ready", measured on sliger's Arc B580 and an RTX PRO 6000).
# Hide those devices so the fallback stays the fake llama-server these cases are about.
export CUDA_VISIBLE_DEVICES=
export GGML_VK_VISIBLE_DEVICES=
if start "$scratch/name.log" -m "$scratch/plain.gguf" --loom-routes "$scratch/by-name.json" "${loom[@]}"; then
    check "the entry is named in the log" 'grep -q "loom route plain-by-name: .*plain.gguf -> loom-serve card $scratch/cards/q/model.json (model Org/Plain-Loom; gate test)" "$scratch/name.log"'
    check "the backend is loom-serve" 'grep -q "plain on loom (.*fake_loom_serve.py)" "$scratch/name.log"'
    check "/v1/models names the device loom" '[[ "$(curl -s "$api/v1/models")" == *"\"device\":\"loom\""* ]]'
    check "/health is 200 (loom-serve /readyz)" '[ "$(curl -s -o /dev/null -w "%{http_code}" "$api/health")" = 200 ]'
    # engine#3743: /props answers on the Loom route with the drafter depth of the preset loom-serve was started with
    props=$(curl -s -w ' %{http_code}' "$api/props")
    check "/props is 200 on --device loom ($props)" '[[ "$props" == *" 200" ]]'
    check "/props names the card's preset, model and draft depth 3 (speculative.n_max 3)" \
        'python3 -c "import json,sys; p=json.loads(sys.argv[1].rsplit(\" \",1)[0]); l=p[\"loom\"]; sys.exit(not (l[\"preset\"]==\"chat\" and l[\"model\"]==\"Org/Plain-Loom\" and l[\"draft_depth\"]==3 and p[\"speculative\"]==dict(type=\"loom-draft\",n_max=3) and \"error\" not in p))" "$props"'
    # engine#4418: the two endpoints loom-serve serves are forwarded to it on this route, and the two it does not are
    # still refused by name. Without this arm the forwarding is a run (24/24 token-identical, measured once by hand)
    # rather than a pin: a later refactor could drop it and every other test would still pass.
    tok=$(curl -s -X POST "$api/tokenize" -H 'Content-Type: application/json' -d '{"content":"The capital of France is"}')
    check "/tokenize is forwarded to loom-serve and its ids come back unchanged ($tok)" \
        'python3 -c "import json,sys; t=json.loads(sys.argv[1])[\"tokens\"]; sys.exit(0 if t==[24,11,22,33] else 1)" "$tok"'
    detok=$(curl -s -X POST "$api/detokenize" -H 'Content-Type: application/json' -d '{"tokens":[7,8,9]}')
    check "/detokenize is forwarded too ($detok)" '[[ "$detok" == *"detok:7,8,9"* ]]'
    at=$(curl -s -X POST "$api/apply-template" -H 'Content-Type: application/json' -d '{}')
    check "/apply-template stays refused on the Loom route ($at)" \
        '[[ "$at" == *"not available on --device loom"* ]]'
    check "/slots stays 501 on --device loom" '[ "$(curl -s -o /dev/null -w "%{http_code}" "$api/slots")" = 501 ]'
    # the answer is the card as loom-serve loaded it: editing the file afterwards does not change /props
    cp "$scratch/cards/q/model.json" "$scratch/card.bak"
    echo '{"schema_version": 1, "model": {"id": "Org/Plain-Loom"}, "presets": {"chat": {"execution": {"draft_depth": 7}}}}' >"$scratch/cards/q/model.json"
    check "/props still reports the depth loaded at start (3), not the edited file's 7" \
        '[[ "$(curl -s "$api/props")" == *"\"n_max\":3"* ]]'
    cp "$scratch/card.bak" "$scratch/cards/q/model.json"
    reply=$(chat '{"model": "plain", "messages": [{"role": "user", "content": "hi"}], "cache_prompt": true, "id_slot": 0, "n_predict": 16, "temperature": 0}')
    check "a chat reply comes through ($reply)" '[[ "$reply" == *Paris* ]]'
    check "under the served name" '[[ "$reply" == *"\"model\":\"plain\""* ]]'
    check "with timings from usage (prompt_n 10, cache_n 2, predicted_n 8)" \
        'python3 -c "import json,sys; t=json.loads(sys.argv[1])[\"timings\"]; sys.exit(not (t[\"prompt_n\"]==10 and t[\"cache_n\"]==2 and t[\"predicted_n\"]==8))" "$reply"'
    sent=$(cat "$scratch/last.json")
    check "loom-serve got the card's model name" '[[ "$sent" == *"\"model\": \"Org/Plain-Loom\""* ]]'
    check "and none of llama-server's hints" '[[ "$sent" != *cache_prompt* && "$sent" != *id_slot* && "$sent" != *n_predict* ]]'
    check "n_predict arrived as max_tokens" '[[ "$sent" == *"\"max_tokens\": 16"* ]]'
    check "and no top_k serve did not get from the client (no greedy shortcut on loom)" '[[ "$sent" != *top_k* ]]'
    long_text=$(python3 -c 'print("The quick brown fox jumps over the lazy dog. " * 60)')
    reply=$(chat "{\"model\": \"plain\", \"messages\": [{\"role\": \"user\", \"content\": \"$long_text\"}], \"temperature\": 0}")
    check "a request body over 1 KB reaches loom-serve (no Expect: 100-continue, which loom-serve drops)" '[[ "$reply" == *Paris* ]]'
    stream=$(curl -sN "$api/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model": "plain", "stream": true, "messages": [{"role": "user", "content": "hi"}]}')
    check "a streamed reply comes through ($(grep -c '^data: {' <<<"$stream") chunks)" '[ "$(grep -c "^data: {" <<<"$stream")" = 9 ]'
    check "every chunk names the served model" '! grep -q "Org/Plain-Loom" <<<"$stream" && grep -q "\"model\":\"plain\"" <<<"$stream"'
    last=$(grep '^data: {' <<<"$stream" | tail -1 | cut -c7-)
    check "the final chunk carries finish_reason, usage and timings (llama-server's shape)" \
        'python3 -c "import json,sys; j=json.loads(sys.argv[1]); t=j[\"timings\"]; sys.exit(not (j[\"choices\"][0][\"finish_reason\"]==\"stop\" and j[\"usage\"][\"completion_tokens\"]==8 and t[\"prompt_ms\"]>0 and \"predicted_per_second\" in t))" "$last"'
    check "and the stream ends with [DONE]" '[ "$(grep -v "^$" <<<"$stream" | tail -n 1)" = "data: [DONE]" ]'
    sent=$(cat "$scratch/last.json")
    check "serve asked loom-serve for usage on the stream" '[[ "$sent" == *"\"include_usage\": true"* ]]'
    code=$(curl -s -o "$scratch/stop.json" -w '%{http_code}' "$api/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model": "plain", "messages": [{"role": "user", "content": "hi"}], "stop": ["\n"]}')
    check "a real stop list is refused by serve, by name ($code)" '[ "$code" = 400 ] && grep -q "\\\\\"stop\\\\\" is not supported on the Loom route" "$scratch/stop.json"'
    code=$(curl -s -o /dev/null -w '%{http_code}' "$api/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model": "plain", "messages": [{"role": "user", "content": "hi"}], "mirostat": 2}')
    check "a field loom-serve does not know gets loom-serve's own 400 ($code)" '[ "$code" = 400 ]'
    # engine#3254: the same refusal on a STREAMED request. loom-serve answers a refused request as one plain-JSON
    # object; the streamed path used to re-frame that as `data: {"error": …}` under serve's own 200, so a delta parser
    # counted zero pieces and the message was unreadable (this is what the gate's proxy arm reported as `pieces=0`).
    code=$(curl -s -o "$scratch/mirostream.json" -w '%{http_code}' "$api/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model": "plain", "stream": true, "messages": [{"role": "user", "content": "hi"}], "mirostat": 2}')
    check "a streamed request loom-serve refuses keeps loom-serve's status, not serve's 200 ($code)" '[ "$code" = 400 ]'
    check "and the refusal is the JSON body, not an SSE event no client reads" \
        'grep -q "unsupported chat field" "$scratch/mirostream.json" && ! grep -q "^data:" "$scratch/mirostream.json"'
    code=$(curl -s -o /dev/null -w '%{http_code}' "$api/v1/completions" -H 'Content-Type: application/json' -d '{"prompt": "hi"}')
    check "/v1/completions answers 501 on the Loom route ($code)" '[ "$code" = 501 ]'
    check "the entry's environment reached loom-serve" \
        'grep -qz "FAKE_LOOM_ROUTE_ENV=1" /proc/$(pgrep -P "$pid" -f fake_loom_serve.py | head -1)/environ'
    check "the entry's args reached loom-serve" 'pgrep -P "$pid" -af fake_loom_serve.py | grep -q -- "--memory_bytes=1000"'
    child=$(pgrep -P "$pid" -f fake_loom_serve.py | head -1)
    stop
    sleep 0.5
    check "loom-serve does not outlive serve" '! kill -0 "$child" 2>/dev/null'
fi

# --- route chosen, by sha256 + size (absolute card path) ----------------------------------------------
if start "$scratch/sha.log" -m "$scratch/plain.gguf" --loom-routes "$scratch/by-sha.json" "${loom[@]}"; then
    check "the checkpoint's sha256 selects its entry" 'grep -q "loom route plain-by-sha: .*sha256 $sha -> loom-serve" "$scratch/sha.log"'
    check "and serves" '[[ "$(chat "{\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}]}")" == *Paris* ]]'
    stop
fi

# --- fallback ---------------------------------------------------------------------------------------
if start "$scratch/builtin.log" -m "$scratch/plain.gguf" "${loom[@]}"; then
    check "the built-in (empty) table: llama-server, and not a word about loom" \
        'grep -q "plain on cpu\|plain on hrx" "$scratch/builtin.log" && ! grep -q "loom route\|on loom" "$scratch/builtin.log"'
    check "and the reply is llama-server's" '[[ "$(chat "{\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}]}")" == *fake_cache_prompt* ]]'
    stop
fi
if start "$scratch/other.log" -m "$scratch/other.gguf" --loom-routes "$scratch/by-name.json" "${loom[@]}"; then
    check "a model with no entry: llama-server, silently" \
        'grep -q "other on cpu\|other on hrx" "$scratch/other.log" && ! grep -q "loom route\|on loom" "$scratch/other.log"'
    stop
fi
if start "$scratch/noloom.log" -m "$scratch/plain.gguf" --loom-routes "$scratch/by-name.json" --no-loom "${loom[@]}"; then
    check "--no-loom keeps a matching model on llama-server" '! grep -q "on loom" "$scratch/noloom.log"'
    stop
fi
if start "$scratch/nocard.log" -m "$scratch/plain.gguf" --loom-routes "$scratch/no-card.json" "${loom[@]}"; then
    check "a missing card falls back, and says why" \
        'grep -q "loom route plain-gone matches .*, but its card is not usable (card path gone is not a model.json inside the cards directory): serving on the llama.cpp route" "$scratch/nocard.log" && ! grep -q "on loom" "$scratch/nocard.log"'
    stop
fi
touch "$scratch/head.gguf"
out=$("$bin" serve -m "$scratch/plain.gguf" --port 0 --device cpu --loom-routes "$scratch/by-name.json" "${loom[@]}" --mem-check 2>&1)
check "--device cpu never consults the table" '[[ "$out" != *"loom route"* ]]'
out=$("$bin" serve -m "$scratch/plain.gguf" --loom-routes "$scratch/by-name.json" "${loom[@]}" --mtp "$scratch/head.gguf" --print-backend 2>&1)
check "a llama.cpp-route option (--mtp) keeps the model there, and says so" \
    '[[ "$out" == *"but --mtp is a llama.cpp-route option: serving on the llama.cpp route"* ]]'
out=$("$bin" serve -m "$scratch/plain.gguf" --loom-routes "$scratch/by-name.json" "${loom[@]}" --print-backend 2>&1)
check "--print-backend on the Loom route says serve must stay in the path" '[[ "$out" == *"loom is not a llama-server"* ]]'
# BACKLOG (pi-glmacc 12-13): a matched route with no loom-serve installed launched the bare name, the child exited 127
# and serve never came up. It now keeps the llama.cpp route and names what it looked for.
nols=(--llama-server "$here/fake_backend.py" --loom-cards "$scratch/cards")
mkdir -p "$scratch/nolsbin" "$scratch/lsbin" && cp "$here/fake_loom_serve.py" "$scratch/lsbin/loom-serve"
out=$(env -u ONEBIT_LOOM_SERVE PATH="$scratch/nolsbin:/usr/bin:/bin" "$bin" serve -m "$scratch/plain.gguf" \
    --loom-routes "$scratch/by-name.json" "${nols[@]}" --print-backend 2>&1)
check "no loom-serve beside the binary or on PATH: the match falls back, and says why" \
    '[[ "$out" == *"loom route plain-by-name matches "*"but loom-serve is not installed"*"serving on the llama.cpp route"* ]] && [[ "$out" != *"loom is not a llama-server"* ]]'
out=$(env -u ONEBIT_LOOM_SERVE PATH="$scratch/lsbin:/usr/bin:/bin" "$bin" serve -m "$scratch/plain.gguf" \
    --loom-routes "$scratch/by-name.json" "${nols[@]}" --print-backend 2>&1)
check "a loom-serve on PATH still takes the Loom route" '[[ "$out" == *"loom is not a llama-server"* ]]'
out=$("$bin" serve -m "$scratch/plain.gguf" --loom-routes "$scratch/by-name.json" "${nols[@]}" \
    --loom-serve "$scratch/absent-loom-serve" --print-backend 2>&1)
check "a --loom-serve that does not exist falls back, and names the path" \
    '[[ "$out" == *"$scratch/absent-loom-serve"*"serving on the llama.cpp route"* ]] && [[ "$out" != *"loom is not a llama-server"* ]]'
# #4393 review asked whether access(X_OK) is blind to a noexec mount (exec fails there, 126). It is not: Linux
# faccessat refuses X_OK on a noexec mount, so the match falls back. This arm keeps it that way. A private noexec
# tmpfs needs a user namespace; without one the arm says it did not run rather than passing.
if unshare -rm true 2>/dev/null; then
    mkdir -p "$scratch/nx"
    out=$(unshare -rm sh -c 'mount -t tmpfs -o noexec none "$1" && cp "$2" "$1/loom-serve" && chmod +x "$1/loom-serve" &&
        shift 2 && exec "$@"' sh "$scratch/nx" "$here/fake_loom_serve.py" \
        "$bin" serve -m "$scratch/plain.gguf" --loom-routes "$scratch/by-name.json" "${nols[@]}" \
        --loom-serve "$scratch/nx/loom-serve" --print-backend 2>&1)
    check "a --loom-serve on a noexec mount is not runnable: the match falls back" \
        '[[ "$out" == *"$scratch/nx/loom-serve is not an executable file"*"serving on the llama.cpp route"* ]] && [[ "$out" != *"loom is not a llama-server"* ]]'
else
    echo "skip a --loom-serve on a noexec mount falls back (no unprivileged user namespace for a noexec tmpfs)"
fi
out=$(env -u ONEBIT_LOOM_SERVE PATH="$scratch/nolsbin:/usr/bin:/bin" "$bin" serve -m "$scratch/plain.gguf" \
    --loom-routes "$scratch/by-name.json" "${nols[@]}" --print-backend 2>&1)
check "the not-installed reason names both places beside the binary it looked" \
    '[[ "$out" == *"loom/loom-serve or ../loom/loom-serve"* ]]'
echo '{"routes": [{"id": "x", "card": "q", "match": {"model": ["plain"]}}]}' >"$scratch/bad.json"
out=$("$bin" serve -m "$scratch/plain.gguf" --port 0 --loom-routes "$scratch/bad.json" "${loom[@]}" 2>&1); rc=$?
check "a malformed table stops serve with the reason (rc $rc)" '[ "$rc" != 0 ] && [[ "$out" == *"\"gate\" is required"* ]]'

# --- engine#3840: untested community cards, only behind --allow-untested ---------------------------------
python3 - "$scratch" <<'PY'
import struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
kv = [s("general.architecture") + struct.pack("<I", 8) + s("llama"), s("general.name") + struct.pack("<I", 8) + s("community")]
open(sys.argv[1] + "/community.gguf", "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))
PY
csize=$(stat -c %s "$scratch/community.gguf")
csha=$(sha256sum "$scratch/community.gguf" | cut -d' ' -f1)
rev=0123456789abcdef0123456789abcdef01234567
# The registry pins (lock, card_files, card_json) come from the fake loom-fetch's own repo documents, through
# tools/loom_community.py: the same code the census runs, so the importer and serve's verifier are tested together.
pins=$(python3 "$here/fake_loom_fetch.py" --pins "$csha" "$csize")
registry() {  # <file> <weights licence or ""> <noncommercial true|false> [gated] [checkpoint file]
    python3 - "$1" "$2" "$3" "$csha" "$csize" "$rev" "$pins" "${4:-}" "${5:-community.gguf}" <<'PY'
import json, sys
out, lic, nc, csha, csize, rev, pins, gated, ckfile = sys.argv[1:]
pins = json.loads(pins)
e = {"id": "own/Community-loom", "revision": rev, "preset": "chat", "sdk": "0.2.0",
     "gate": {"status": "untested", "link": None},
     "checkpoint": {"origin": "checkpoint", "repo": "own/Community-GGUF", "revision": "b" * 40, "file": ckfile,
                    "sha256": csha, "size": int(csize)},
     "lock": pins["lock"], "card_files": pins["card_files"], "card_json": pins["card_json"],
     "licence": {"card": "mit", "weights": lic or None, "link": "https://huggingface.co/own/Community-GGUF/blob/b/README.md",
                 "noncommercial": nc == "true"}, "bytes": int(csize)}
if gated:
    e["checkpoint"]["gated"] = gated
if lic != "apache-2.0":
    e["licence"]["flag"] = "weights licence not permissive"
json.dump({"sdk": "0.3.0", "loads": ["0.2.0", "0.3.0"], "entries": [e], "excluded": []}, open(out, "w"))
PY
}
registry "$scratch/reg.json" apache-2.0 false
registry "$scratch/reg-nc.json" cc-by-nc-4.0 true
export ONEBIT_LOOM_FETCH="$here/fake_loom_fetch.py" FAKE_LOOM_FETCH_LOG="$scratch/fetch.log" ONEBIT_LOOM_SHA_CACHE=
export ONEBIT_LICENCE_STORE="$scratch/licences.json"
unset ONEBIT_LOOM_ALLOW_UNTESTED
comm=(--loom-serve "$here/fake_loom_serve.py" --llama-server "$here/fake_backend.py" --loom-cards "$scratch/ccards")
if start "$scratch/c-default.log" -m "$scratch/community.gguf" --loom-community "$scratch/reg.json" "${comm[@]}"; then
    check "without the opt-in an untested card is never the route" '! grep -q "on loom" "$scratch/c-default.log" && [ ! -e "$scratch/fetch.log" ]'
    check "and serve says one line about it, without hashing" \
        'grep -q "1 untested community Loom card(s) have the size of .*own/Community-loom.*--allow-untested=own/Community-loom" "$scratch/c-default.log" && ! grep -q "sha256 of" "$scratch/c-default.log"'
    stop
fi
if start "$scratch/c-other.log" -m "$scratch/community.gguf" --loom-community "$scratch/reg.json" --allow-untested=other/x "${comm[@]}"; then
    check "--allow-untested=ID for another entry keeps the llama.cpp route" \
        'grep -q "community:own/Community-loom@0123456789ab (UNTESTED) matches .*not named by --allow-untested" "$scratch/c-other.log" && ! grep -q "on loom" "$scratch/c-other.log"'
    stop
fi
FAKE_LOOM_FETCH_TAMPER=1 "$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg.json" --allow-untested "${comm[@]}" \
    --print-backend >"$scratch/c-tamper.log" 2>&1
check "a fetched card that does not match the registry's lock is refused and not installed" \
    'grep -q "does not match the registry.s lock: tokenizer.json: .* is not 15 bytes" "$scratch/c-tamper.log" && [ -z "$(ls "$scratch/ccards/community" 2>/dev/null | grep -v "^\.origin$")" ]'
FAKE_LOOM_FETCH_FAIL=1 "$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg.json" --allow-untested "${comm[@]}" \
    --print-backend >"$scratch/c-fail.log" 2>&1
check "a failed fetch (HF_HUB_OFFLINE unset) hints at the network, and falls back" \
    'grep -q "loom-fetch failed (rc 3); no network? Hugging Face is needed once for the card: run with --no-fetch (or HF_HUB_OFFLINE=1) until you are online" "$scratch/c-fail.log" && ! grep -q "on loom" "$scratch/c-fail.log"'
registry "$scratch/reg-gated.json" apache-2.0 false manual
FAKE_LOOM_FETCH_FAIL=1 "$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg-gated.json" --allow-untested "${comm[@]}" \
    --print-backend >"$scratch/c-gated.log" 2>&1
check "a gated checkpoint repo says so: the user's own HF login, never a proxy" \
    'grep -q "own/Community-GGUF is gated on Hugging Face: log in with your own account (.hf auth login.), 1bit never proxies or mirrors weights" "$scratch/c-gated.log"'
: >"$scratch/fetch.log"
registry "$scratch/reg-escape.json" apache-2.0 false "" ../../escape.gguf
"$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg-escape.json" --allow-untested "${comm[@]}" \
    --print-backend >"$scratch/c-escape.log" 2>&1
check "a checkpoint name with '..' is refused before any link is written (engine#3843 review)" \
    'grep -q "checkpoint file name .../../escape.gguf. is not a plain relative path" "$scratch/c-escape.log" && [ -z "$(find "$scratch" -name escape.gguf)" ] && [ ! -s "$scratch/fetch.log" ]'
: >"$scratch/fetch.log"
if start "$scratch/c-on.log" -m "$scratch/community.gguf" --loom-community "$scratch/reg.json" --allow-untested "${comm[@]}"; then
    check "--allow-untested serves the untested card on loom" 'grep -q "community on loom" "$scratch/c-on.log"'
    check "and the log says UNTESTED, not gated" 'grep -q "loom route community:own/Community-loom@0123456789ab is UNTESTED" "$scratch/c-on.log"'
    check "the card was fetched once, at its pinned commit, with the checkpoint from the user's file" \
        '[ "$(wc -l <"$scratch/fetch.log")" = 1 ] && grep -q "huggingface:own/Community-loom:chat@$rev .*--origin=checkpoint=$scratch/ccards/community/.origin/" "$scratch/fetch.log"'
    models=$(curl -s "$api/v1/models")
    check "/v1/models labels it untested, with its licence ($models)" \
        'python3 -c "import json,sys; m=json.loads(sys.argv[1])[\"data\"][0][\"loom\"]; sys.exit(not (m[\"route\"]==\"untested\" and m[\"card\"]==\"own/Community-loom\" and m[\"licence\"][\"weights\"]==\"apache-2.0\"))" "$models"'
    check "/props too" '[[ "$(curl -s "$api/props")" == *"\"route\":\"untested\""* ]]'
    check "and it answers" '[[ "$(chat "{\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}]}")" == *Paris* ]]'
    stop
fi
if start "$scratch/c-again.log" -m "$scratch/community.gguf" --loom-community "$scratch/reg.json" --allow-untested=own/Community-loom "${comm[@]}"; then
    check "a second start reuses the verified card (no second fetch), with the per-model opt-in" \
        'grep -q "community on loom" "$scratch/c-again.log" && [ "$(wc -l <"$scratch/fetch.log")" = 1 ]'
    stop
fi
card=$(ls -d "$scratch"/ccards/community/own__Community-loom@*)
cp -a "$card" "$scratch/card.good"
reinstall() { rm -rf "$card"; cp -a "$scratch/card.good" "$card"; }
edited() {  # <log name> <what> <expected reason>: serve refuses the edited install, and does not fetch again
    local log="$scratch/$1" reason=$3   # check() evals its condition in its own frame: pass these as locals
    : >"$scratch/fetch.log"
    "$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg.json" --allow-untested "${comm[@]}" --print-backend \
        >"$log" 2>&1
    check "$2" 'grep -q "the installed card at .* does not match the registry.s lock: $reason" "$log" && ! grep -q "on loom" "$log" && [ ! -s "$scratch/fetch.log" ]'
}
printf 'tokenizer-bytes-edited' >"$card/tokenizer.json"
edited c-edited.log "an installed card edited afterwards is refused" "tokenizer.json"
# the engine#3843 review's repro: model.json rewritten after install (a preset's execution changed, a program added
# to it) and an arbitrary program written beside it
reinstall
python3 - "$card/model.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
m["presets"]["chat"]["execution"]["rows"] = 64
m["programs"]["source"]["libraries"].append({"path": "program/evil.loom", "origin": "@document/program/evil.loom"})
json.dump(m, open(sys.argv[1], "w"))
PY
printf 'arbitrary-program' >"$card/program/evil.loom"
edited c-repro.log "a rewritten model.json with an added program is refused" "model.json is not the one the registry pinned"
reinstall
printf 'arbitrary-program' >"$card/program/extra.loom"
edited c-extra.log "an extra file in the card is refused" "unexpected file program/extra.loom"
reinstall
printf 'llm-program-BYTES' >"$card/program/llm.loom"
edited c-prog.log "a program edited at the same size is refused" "program/llm.loom: .* does not have the registry.s sha256"
reinstall
rm "$card/program/prepare.loom"
edited c-missing.log "a missing program is refused" "program/prepare.loom: .* is missing"
reinstall
python3 - "$card/model.json.lock" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
m["files"].append({"origin": "@document/program/evil.loom", "size": 17, "sha256": "0" * 64})
json.dump(m, open(sys.argv[1], "w"))
PY
edited c-lock.log "an edited model.json.lock is refused" "model.json.lock is not the one the registry pinned"
reinstall
if start "$scratch/c-reinstalled.log" -m "$scratch/community.gguf" --loom-community "$scratch/reg.json" --allow-untested "${comm[@]}"; then
    check "the untouched install still serves" 'grep -q "community on loom" "$scratch/c-reinstalled.log"'
    stop
fi
rm -rf "$scratch/ccards"
: >"$scratch/fetch.log"
"$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg-nc.json" --allow-untested "${comm[@]}" --print-backend \
    >"$scratch/c-nc.log" 2>&1
check "a non-commercial licence is shown by name and link, with its own line" \
    'grep -q "weights licence cc-by-nc-4.0 (https://huggingface.co/own/Community-GGUF/blob/b/README.md); non-commercial use only" "$scratch/c-nc.log" && grep -q "NON-COMMERCIAL USE ONLY" "$scratch/c-nc.log"'
check "and until it is accepted the card is neither fetched nor served" \
    'grep -q "is not accepted on this machine: read it, then run .1bit models accept-licence cc-by-nc-4.0. once" "$scratch/c-nc.log" && [ ! -s "$scratch/fetch.log" ]'
out=$("$bin" models list --loom-community "$scratch/reg-nc.json" 2>&1)
check "1bit models list shows UNTESTED, the licence and how to accept it" \
    '[[ "$out" == *"UNTESTED  own/Community-loom@0123456789ab"* && "$out" == *"non-commercial use only  [not accepted: 1bit models accept-licence cc-by-nc-4.0]"* ]]'
out=$("$bin" models accept-licence own/Community-loom --loom-community "$scratch/reg-nc.json" 2>&1); rc=$?
check "accept-licence by entry shows the terms and records the licence (rc $rc)" \
    '[ "$rc" = 0 ] && [[ "$out" == *"NON-COMMERCIAL USE ONLY"* ]] && grep -q "cc-by-nc-4.0" "$ONEBIT_LICENCE_STORE"'
if start "$scratch/c-nc2.log" -m "$scratch/community.gguf" --loom-community "$scratch/reg-nc.json" --allow-untested "${comm[@]}"; then
    check "once accepted, the flagged card is servable behind the opt-in" 'grep -q "community on loom" "$scratch/c-nc2.log"'
    stop
fi
out=$("$bin" models list --loom-community "$scratch/reg-nc.json" 2>&1)
check "and listed as accepted" '[[ "$out" == *"[accepted]"* ]]'
registry "$scratch/reg-unstated.json" "" false
out=$("$bin" models list --loom-community "$scratch/reg-unstated.json" 2>&1)
check "an unstated licence reads 'licence not stated by the publisher'" '[[ "$out" == *"licence: licence not stated by the publisher"* ]]'
# engine#3890: a routed card upstream republished stays gated at its pinned commit; the new commit is named, untested
python3 - "$scratch/reg.json" "$scratch/reg-moved.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
e = d["entries"][0]
e["gate"] = {"status": "gate-pass", "link": "https://example/gate", "route": "r"}
e["current"] = {"revision": "f" * 40, "gate": "untested", "note": "routed at 01234567; current ffffffff untested"}
json.dump(d, open(sys.argv[2], "w"))
PY
out=$("$bin" models list --loom-community "$scratch/reg-moved.json" 2>&1)
check "1bit models list labels the gated commit, and names upstream's newer one untested" \
    '[[ "$out" == *"gated     own/Community-loom@0123456789ab"* && "$out" == *"[gated at 01234567; current ffffffff untested]"* ]]'
out=$("$bin" models list --json --loom-community "$scratch/reg-moved.json" 2>&1)
check "and --json carries current.revision" '[[ "$out" == *"\"current\""*"ffffffffffffffffffffffffffffffffffffffff"* ]]'
out=$("$bin" models accept-licence nope/nope --loom-community "$scratch/reg-nc.json" 2>&1); rc=$?
check "accept-licence refuses a name no entry needs (rc $rc)" '[ "$rc" = 1 ]'

# --- engine#3877: a shipped route whose card is a GATED community package installs it on first use -------------
# The route table names the card by its repo name; nothing is installed under <cards>/Community-loom. The registry
# entry is gate-pass for this route, pinned at its gated commit, so serve fetches it there (same loom-fetch call and
# whole-card verification as the opt-in path), without --allow-untested, and labels it gated.
gated_registry() {  # <from> <to>: the entry made gate-pass for route community-gated
    python3 - "$1" "$2" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d["entries"][0]["gate"] = {"status": "gate-pass", "link": "https://example/gate", "route": "community-gated"}
json.dump(d, open(sys.argv[2], "w"))
PY
}
gated_registry "$scratch/reg.json" "$scratch/reg-gp.json"
gated_registry "$scratch/reg-nc.json" "$scratch/reg-gp-nc.json"
cat >"$scratch/routes-gp.json" <<EOF
{"routes": [{"id": "community-gated", "card": "Community-loom", "gate": "https://example/gate (test)", "preset": "chat",
             "match": {"gguf_sha256": "$csha", "gguf_size": $csize}}]}
EOF
gcomm=(--loom-routes "$scratch/routes-gp.json" --loom-serve "$here/fake_loom_serve.py" --llama-server "$here/fake_backend.py"
       --loom-cards "$scratch/gcards")
: >"$scratch/fetch.log"
"$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg-gp.json" --no-fetch "${gcomm[@]}" --print-backend \
    >"$scratch/g-nofetch.log" 2>&1
HF_HUB_OFFLINE=1 "$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg-gp.json" "${gcomm[@]}" --print-backend \
    >"$scratch/g-offline.log" 2>&1
check "--no-fetch / HF_HUB_OFFLINE: the uninstalled gated card is skipped with one line, nothing fetched" \
    '(for l in g-nofetch g-offline; do grep -q "loom route community-gated has the size of .*gated community card own/Community-loom@0123456789ab is not installed, and fetching is off" "$scratch/$l.log" || exit 1; ! grep -q "on loom" "$scratch/$l.log" || exit 1; done) && [ ! -s "$scratch/fetch.log" ]'
if start "$scratch/g-first.log" -m "$scratch/community.gguf" --loom-community "$scratch/reg-gp.json" "${gcomm[@]}"; then
    check "a gated community route installs its card on first use and serves, without --allow-untested" \
        'grep -q "community on loom" "$scratch/g-first.log" && [ "$(wc -l <"$scratch/fetch.log")" = 1 ] && grep -q "huggingface:own/Community-loom:chat@$rev --output=$scratch/gcards/community/own__Community-loom@0123456789ab.tmp-" "$scratch/fetch.log" && ! grep -q UNTESTED "$scratch/g-first.log"'
    models=$(curl -s "$api/v1/models")
    check "and it is labelled gated, with its community card and revision ($models)" \
        'python3 -c "import json,sys; m=json.loads(sys.argv[1])[\"data\"][0][\"loom\"]; sys.exit(not (m[\"route\"]==\"gated\" and m[\"source\"]==\"community\" and m[\"card\"]==\"own/Community-loom\" and m[\"revision\"]==sys.argv[2]))" "$models" "$rev"'
    check "and it answers" '[[ "$(chat "{\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}]}")" == *Paris* ]]'
    stop
fi
if start "$scratch/g-again.log" -m "$scratch/community.gguf" --loom-community "$scratch/reg-gp.json" --no-fetch "${gcomm[@]}"; then
    check "a second start re-verifies the installed card without fetching (even under --no-fetch)" \
        'grep -q "community on loom" "$scratch/g-again.log" && [ "$(wc -l <"$scratch/fetch.log")" = 1 ]'
    stop
fi
gcard=$scratch/gcards/community/own__Community-loom@0123456789ab
printf 'tokenizer-bytes-edited' >"$gcard/tokenizer.json"
: >"$scratch/fetch.log"
"$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg-gp.json" "${gcomm[@]}" --print-backend \
    >"$scratch/g-tamper.log" 2>&1
rm -rf "$scratch/gcards"
FAKE_LOOM_FETCH_TAMPER=1 "$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg-gp.json" "${gcomm[@]}" \
    --print-backend >"$scratch/g-tamper2.log" 2>&1
check "a tampered card is refused, installed or fetched, and the llama.cpp route serves" \
    'grep -q "community-gated (community card own/Community-loom@0123456789ab) matches .*the installed card at .* does not match the registry.s lock: tokenizer.json" "$scratch/g-tamper.log" && grep -q "the fetched card does not match the registry.s lock: tokenizer.json" "$scratch/g-tamper2.log" && ! grep -q "on loom" "$scratch/g-tamper.log" "$scratch/g-tamper2.log" && [ -z "$(ls "$scratch/gcards/community" 2>/dev/null | grep -v "^\.origin$")" ]'
rm -rf "$scratch/gcards"
: >"$scratch/fetch.log"
"$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg-gp-nc.json" "${gcomm[@]}" --print-backend \
    >"$scratch/g-flagged.log" 2>&1
check "a flagged-licence entry is never auto-installed without the opt-in" \
    '[ ! -s "$scratch/fetch.log" ] && ! grep -q "on loom" "$scratch/g-flagged.log" && grep -q "loom route community-gated has the size of .*card path Community-loom is not a model.json inside the cards directory" "$scratch/g-flagged.log"'
# the route smoke of 6 Dec: a root-owned ~/.cache/huggingface/hub killed a user-level loom-fetch with PermissionError.
# With HF_HOME unset and that default not writable, loom-fetch gets a writable HF_HOME under the cards directory; an
# HF_HOME the user set is kept. (As root every directory is writable, so the first case cannot be staged there.)
if [ "$(id -u)" != 0 ]; then
    rm -rf "$scratch/gcards"; : >"$scratch/fetch.log"; : >"$scratch/fetch-env.log"
    mkdir -p "$scratch/rohome/.cache/huggingface/hub"; chmod 555 "$scratch/rohome/.cache/huggingface/hub"
    HOME=$scratch/rohome FAKE_LOOM_FETCH_ENV_LOG=$scratch/fetch-env.log env -u HF_HOME -u XDG_CACHE_HOME \
        "$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg-gp.json" "${gcomm[@]}" --print-backend \
        >"$scratch/g-hfhome.log" 2>&1
    check "a default HF cache this user cannot write: loom-fetch gets HF_HOME under the cards dir, and the card installs" \
        '[ "$(cat "$scratch/fetch-env.log")" = "$scratch/gcards/community/.hf-home" ] && grep -q "the default Hugging Face cache is not writable by this user: loom-fetch uses HF_HOME=$scratch/gcards/community/.hf-home" "$scratch/g-hfhome.log" && [ -d "$scratch/gcards/community/.hf-home" ] && [ -f "$scratch/gcards/community/own__Community-loom@0123456789ab/model.json" ]'
    check "the fallback HF_HOME is 0700" '[ "$(stat -c %a "$scratch/gcards/community/.hf-home")" = 700 ]'
    # engine#3903 review: the user's login (default HF_TOKEN_PATH = $HF_HOME/token) survives the fallback
    rm -rf "$scratch/gcards"; : >"$scratch/fetch-env.log"; : >"$scratch/fetch-token.log"
    chmod 755 "$scratch/rohome/.cache/huggingface"; printf 'hf_test\n' >"$scratch/rohome/.cache/huggingface/token"
    HOME=$scratch/rohome FAKE_LOOM_FETCH_ENV_LOG=$scratch/fetch-env.log FAKE_LOOM_FETCH_TOKEN_LOG=$scratch/fetch-token.log \
        env -u HF_HOME -u XDG_CACHE_HOME -u HF_TOKEN_PATH -u HF_HUB_CACHE \
        "$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg-gp.json" "${gcomm[@]}" --print-backend \
        >"$scratch/g-hftoken.log" 2>&1
    check "with a login token in the default cache, loom-fetch gets HF_TOKEN_PATH pointing at it, and no copy" \
        '[ "$(cat "$scratch/fetch-env.log")" = "$scratch/gcards/community/.hf-home" ] && [ "$(cat "$scratch/fetch-token.log")" = "$scratch/rohome/.cache/huggingface/token" ] && [ ! -e "$scratch/gcards/community/.hf-home/token" ] && ! grep -q hf_test "$scratch/g-hftoken.log"'
    rm -f "$scratch/rohome/.cache/huggingface/token"
    # an HF_HOME the user set is kept even while the default is NOT writable (the case where the guard matters)
    rm -rf "$scratch/gcards"; : >"$scratch/fetch-env.log"
    HOME=$scratch/rohome HF_HOME=$scratch/myhf FAKE_LOOM_FETCH_ENV_LOG=$scratch/fetch-env.log env -u XDG_CACHE_HOME -u HF_HUB_CACHE \
        "$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg-gp.json" "${gcomm[@]}" --print-backend \
        >"$scratch/g-hfuser-ro.log" 2>&1
    check "an HF_HOME the user set is kept while the default cache is not writable" \
        '[ "$(cat "$scratch/fetch-env.log")" = "$scratch/myhf" ] && ! grep -q "not writable by this user" "$scratch/g-hfuser-ro.log"'
    chmod 755 "$scratch/rohome/.cache/huggingface/hub"
fi
rm -rf "$scratch/gcards"; : >"$scratch/fetch-env.log"
HF_HOME=$scratch/myhf FAKE_LOOM_FETCH_ENV_LOG=$scratch/fetch-env.log \
    "$bin" serve -m "$scratch/community.gguf" --loom-community "$scratch/reg-gp.json" "${gcomm[@]}" --print-backend \
    >"$scratch/g-hfuser.log" 2>&1
check "an HF_HOME the user set reaches loom-fetch unchanged" \
    '[ "$(cat "$scratch/fetch-env.log")" = "$scratch/myhf" ] && ! grep -q "not writable by this user" "$scratch/g-hfuser.log"'
# The release tarball / distro package layout (scripts/stage-loom-tools.sh; owner 2026-12-06 "we should have all the
# loom tools for it to work installed along side"): <prefix>/1bit with <prefix>/loom/loom-serve and loom/loom-fetch.
# With no --loom-serve and no ONEBIT_LOOM_SERVE / ONEBIT_LOOM_FETCH, serve finds both beside itself, fetches the gated
# card on first use with the package's loom-fetch and serves it on the package's loom-serve.
# The binary resolves a beside-exe tool from /proc/self/exe, so on a box where $scratch sits behind a symlink
# (/tmp -> /initrd/... on strixhalo) it logs the physical path while the arms compare $pfx. Resolve it once here,
# so the arms grep for the path the binary will actually print.
pfx=$scratch/pkg; rm -rf "$pfx" "$scratch/pcards"; mkdir -p "$pfx/loom"; pfx=$(cd "$pfx" && pwd -P)
cp "$bin" "$pfx/1bit"
for t in serve fetch; do
    printf '#!/bin/sh\necho "$0" >>"%s"\nexec python3 "%s" "$@"\n' "$scratch/pkg-tools.log" "$here/fake_loom_$t.py" >"$pfx/loom/loom-$t"
    chmod +x "$pfx/loom/loom-$t"
done
saved_fetch=$ONEBIT_LOOM_FETCH saved_bin=$bin saved_serve=${ONEBIT_LOOM_SERVE-}
unset ONEBIT_LOOM_FETCH ONEBIT_LOOM_SERVE
bin=$pfx/1bit
: >"$scratch/fetch.log"
if start "$scratch/p-first.log" -m "$scratch/community.gguf" --loom-community "$scratch/reg-gp.json" \
        --loom-routes "$scratch/routes-gp.json" --llama-server "$here/fake_backend.py" --loom-cards "$scratch/pcards"; then
    check "the package's own loom/loom-fetch installs the gated card on first use, with no ONEBIT_LOOM_* set" \
        '[ "$(wc -l <"$scratch/fetch.log")" = 1 ] && grep -qx "$pfx/loom/loom-fetch" "$scratch/pkg-tools.log" && grep -qF "fetching the card: \"$pfx/loom/loom-fetch\" \"huggingface:own/Community-loom:chat@" "$scratch/p-first.log"'
    check "and the package's own loom/loom-serve serves it" \
        'grep -q "community on loom ($pfx/loom/loom-serve)" "$scratch/p-first.log" && grep -qx "$pfx/loom/loom-serve" "$scratch/pkg-tools.log"'
    stop
fi
bin=$saved_bin
export ONEBIT_LOOM_FETCH=$saved_fetch
[ -z "$saved_serve" ] || export ONEBIT_LOOM_SERVE=$saved_serve
unset ONEBIT_LOOM_FETCH FAKE_LOOM_FETCH_LOG ONEBIT_LOOM_SHA_CACHE ONEBIT_LICENCE_STORE

# --- readiness failure --------------------------------------------------------------------------------
t0=$(date +%s)
FAKE_LOOM_FAIL=1 timeout 60 "$bin" serve -m "$scratch/plain.gguf" --port 0 --loom-routes "$scratch/by-name.json" "${loom[@]}" \
    >"$scratch/fail.log" 2>&1; rc=$?
took=$(( $(date +%s) - t0 ))
check "a card loom-serve fails to prepare ends serve at once (rc $rc, ${took}s), with loom-serve's reason" \
    '[ "$rc" = 1 ] && [ "$took" -lt 20 ] && grep -q "loom-serve: Org/Plain-Loom failed: .*PARSE/003" "$scratch/fail.log" && grep -q "did not become ready" "$scratch/fail.log"'

# --- the port -------------------------------------------------------------------------------------------
if [ "$(uname)" = Linux ]; then
    ONEBIT_FOREIGN_PORT_GRACE_S=1 FAKE_LOOM_IMPOSTOR="$scratch/impostor" timeout 30 "$bin" serve -m "$scratch/plain.gguf" \
        --port 0 --loom-routes "$scratch/by-name.json" "${loom[@]}" >"$scratch/impostor.log" 2>&1; rc=$?
    check "a port held by another process is refused (rc $rc)" \
        '[ "$rc" = 1 ] && grep -q "not from the backend serve started" "$scratch/impostor.log"'
    if [ -s "$scratch/impostor" ]; then
        imp=$(cat "$scratch/impostor")
        for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$imp" 2>/dev/null || break; sleep 0.2; done
        check "the impostor does not outlive the case" '! kill -0 "$imp" 2>/dev/null'
    fi
    export FAKE_LOOM_PORT_TAKEN_ONCE="$scratch/taken"
    if start "$scratch/taken.log" -m "$scratch/plain.gguf" --loom-routes "$scratch/by-name.json" "${loom[@]}"; then
        check "a port taken before loom-serve bound it is relaunched on a fresh --listen" \
            'grep -q "could not bind port .*relaunching on port" "$scratch/taken.log" && [[ "$(chat "{\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}]}")" == *Paris* ]]'
        stop
    fi
    unset FAKE_LOOM_PORT_TAKEN_ONCE
fi

# --- engine#3905: a renamed gated checkpoint, and a backend that cannot allocate ------------------------------------
# Inkling-2-Mini's gated GGUF saved as mainline-UD-Q4_K_XL.gguf (hermes, strixhalo) missed its route in silence: the route
# names its models, and neither the file's name nor an --alias was one of them. serve now names the route and the fix.
cp "$scratch/plain.gguf" "$scratch/renamed.gguf"
cat >"$scratch/named-sha.json" <<EOF
{"routes": [{"id": "plain-named-sha", "card": "$scratch/cards/q", "gate": "test", "preset": "chat",
             "match": {"gguf_sha256": "$sha", "gguf_size": $size, "model": ["plain"]}}]}
EOF
"$bin" serve -m "$scratch/renamed.gguf" --loom-routes "$scratch/named-sha.json" "${loom[@]}" --print-backend \
    >"$scratch/renamed.log" 2>&1
check "a renamed checkpoint with no --alias: serve names the route it missed and the --alias that takes it (engine#3905)" \
    'grep -q "loom route plain-named-sha has the size of $scratch/renamed.gguf, but neither its file name nor --alias is one of the route.s model names (plain).*pass --alias plain" "$scratch/renamed.log" && ! grep -q fake_loom_serve "$scratch/renamed.log"'
"$bin" serve -m "$scratch/renamed.gguf" --alias plain --loom-routes "$scratch/named-sha.json" "${loom[@]}" --print-backend \
    >"$scratch/renamed-alias.log" 2>&1
check "...and with --alias plain it takes the Loom route" \
    'grep -q "loom route plain-named-sha: $scratch/renamed.gguf sha256 $sha -> loom-serve card" "$scratch/renamed-alias.log" && ! grep -q "has the size of" "$scratch/renamed-alias.log"'
# llama.cpp dies at load because it cannot allocate its compute buffer: serve names memory, the context and the flag
cat >"$scratch/oom-llama.sh" <<'EOF'
#!/bin/sh
echo "E ggml_gallocr_reserve_n_impl: failed to allocate HRX0_HOST buffer of size 161198686720" >&2
echo "E graph_reserve: failed to allocate compute buffers" >&2
exit 1
EOF
chmod +x "$scratch/oom-llama.sh"
timeout 60 "$bin" serve -m "$scratch/plain.gguf" --device cpu --llama-server "$scratch/oom-llama.sh" --ctx-size 65536 --port 0 \
    >"$scratch/oom.log" 2>&1; rc=$?
check "a backend that cannot allocate at load: serve says out of memory, the ctx, llama.cpp's line and --ctx-size (rc $rc)" \
    '[ "$rc" = 1 ] && grep -q "backend 0 did not become ready: out of memory loading the model at ctx 65536 (llama.cpp: E ggml_gallocr_reserve_n_impl: failed to allocate HRX0_HOST buffer of size 161198686720); try a smaller context, e.g. --ctx-size 16384" "$scratch/oom.log"'
# The same failure when its lines reach serve only after serve has seen the child exit. The case above flaked under
# ctest -j4 (#4814): the reader thread had put the lines in the tail but not yet through the line callback, so serve
# printed the generic verdict. Here a subshell that still holds the child's stderr prints them 0.5 s after the exit.
cat >"$scratch/oom-late.sh" <<'EOF'
#!/bin/sh
( sleep 0.5
  echo "E ggml_gallocr_reserve_n_impl: failed to allocate HRX0_HOST buffer of size 161198686720" >&2
  echo "E graph_reserve: failed to allocate compute buffers" >&2 ) &
exit 1
EOF
chmod +x "$scratch/oom-late.sh"
timeout 60 "$bin" serve -m "$scratch/plain.gguf" --device cpu --llama-server "$scratch/oom-late.sh" --ctx-size 65536 --port 0 \
    >"$scratch/oom-late.log" 2>&1; rc=$?
check "...and when its lines arrive after serve saw the child exit, serve still says out of memory (rc $rc)" \
    '[ "$rc" = 1 ] && grep -q "backend 0 did not become ready: out of memory loading the model at ctx 65536 (llama.cpp: E ggml_gallocr_reserve_n_impl" "$scratch/oom-late.log"'
# ...and when the backend's last line has no newline: it is still read once the backend's stderr ends (cl-review on #4817)
cat >"$scratch/oom-nonl.sh" <<'EOF'
#!/bin/sh
printf '%s' "E ggml_gallocr_reserve_n_impl: failed to allocate HRX0_HOST buffer of size 161198686720" >&2
exit 1
EOF
chmod +x "$scratch/oom-nonl.sh"
timeout 60 "$bin" serve -m "$scratch/plain.gguf" --device cpu --llama-server "$scratch/oom-nonl.sh" --ctx-size 65536 --port 0 \
    >"$scratch/oom-nonl.log" 2>&1; rc=$?
check "...and when that line has no trailing newline, serve still says out of memory (rc $rc)" \
    '[ "$rc" = 1 ] && grep -q "backend 0 did not become ready: out of memory loading the model at ctx 65536 (llama.cpp: E ggml_gallocr_reserve_n_impl" "$scratch/oom-nonl.log"'

if [ $fail -ne 0 ]; then
    for f in "$scratch"/*.log; do echo "--- $f"; cat "$f"; done
    echo FAIL
    exit 1
fi
echo PASS
