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
# tests/serve_e2e_reference_test.sh — the opt-in per-model known-answer /
# reference-parity mode of tests/serve_e2e.sh (engine#4975 follow-up).
#
# The generic serve_e2e probe asks an English capital question and expects
# "Paris" plus >3 stream chunks. Task and locale fine-tunes (for example an
# OCR checkpoint that answers "巴黎。" in its own official transformers run,
# and answers a short counter prompt with one token) fail that generic probe
# even though they run correctly. This test keeps the default probe unchanged
# and pins the opt-in mode against a device-free fake server:
#   * default mode still requires Paris and the >3-chunk stream;
#   * reference mode checks the per-model expected answers and stream bar;
#   * mismatches, a too-short stream, a missing model entry and a malformed
#     config all fail closed instead of silently falling back to Paris.
#
# usage: bash tests/serve_e2e_reference_test.sh   (exit 0 = every arm passes, 1 = a failure)
set -uo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
e2e=$root/tests/serve_e2e.sh
[ -f "$e2e" ] || { echo "serve_e2e_reference_test: no $e2e" >&2; exit 2; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

cat > "$tmp/fake1bit" <<'PY'
#!/usr/bin/env python3
import http.server
import json
import os
import signal
import sys
import threading

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body, ctype="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, json.dumps({"status": "ok"}))
        elif self.path == "/v1/models":
            self.reply(200, json.dumps({"object": "list", "data": [{"id": "e2e-model"}]}))
        else:
            self.reply(404, "{}")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(n) or b"{}")
        messages = req.get("messages") or []
        prompt = messages[-1].get("content", "") if messages else ""
        if req.get("stream"):
            want = os.environ.get("FAKE_EXPECT_STREAM_PROMPT", "")
            if want and prompt != want:
                self.reply(400, json.dumps({"error": {"message": "unexpected stream prompt"}}))
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = int(os.environ.get("FAKE_STREAM_CHUNKS", "4"))
            for _ in range(max(0, chunks - 1)):
                chunk = {"id": "x", "object": "chat.completion.chunk", "model": "e2e-model",
                         "choices": [{"index": 0, "delta": {"content": "1"}, "finish_reason": None}]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode("utf-8"))
                self.wfile.flush()
            if chunks > 0:
                done = {"id": "x", "object": "chat.completion.chunk", "model": "e2e-model",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                self.wfile.write(("data: " + json.dumps(done) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        responses_path = os.environ.get("FAKE_RESPONSE_FILE", "")
        responses = json.load(open(responses_path)) if responses_path else {}
        content = responses.get(prompt, "Paris")
        body = {"id": "x", "object": "chat.completion", "model": "e2e-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        self.reply(200, json.dumps(body, ensure_ascii=False))

srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
port = srv.server_address[1]
print(f"1bit serve: ready on http://127.0.0.1:{port}", flush=True)

def stop(*_):
    threading.Thread(target=srv.shutdown, daemon=True).start()

signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
try:
    srv.serve_forever()
finally:
    srv.server_close()
PY
chmod +x "$tmp/fake1bit"

model="$tmp/DT-OCR-test.gguf"
: > "$model"
other_model="$tmp/Other-OCR-test.gguf"
absent_model="$tmp/Absent-test.gguf"
: > "$other_model"
: > "$absent_model"

python3 - "$tmp" <<'PY'
import json
import os
import sys

tmp = sys.argv[1]
config = {
    "about": "test fixture: expected answers recorded from the official transformers run",
    "models": {
        "DT-OCR-test.gguf": {
            "reference": "test/DT-OCR@0000 (transformers 5.27.1, bf16, CPU)",
            "answers": {
                "What is the capital of France? One word.": "巴黎。",
                "What is the capital of France? Answer in English, one word.": ["Paris.", "Paris"],
                "What is 2 + 2? Answer with one number.": "4",
                "What is the capital of Germany? One word.": "柏林。",
            },
            "stream_prompt": "Stream the known answer.",
            "stream_min_chunks": 3,
        },
        "Other-OCR-test.gguf": {
            "reference": "test/Other-OCR@0000 (transformers 5.27.1, bf16, CPU)",
            "answers": {"What is 2 + 2? Answer with one number.": "4"},
            "stream_min_chunks": 4,
        },
    },
}
with open(os.path.join(tmp, "reference.json"), "w") as f:
    json.dump(config, f, ensure_ascii=False, indent=1)
    f.write("\n")
with open(os.path.join(tmp, "bad-reference.json"), "w") as f:
    f.write("{not json\n")
responses = {
    "What is the capital of France? One word.": "巴黎。",
    "What is the capital of France? Answer in English, one word.": "Paris.",
    "What is 2 + 2? Answer with one number.": "4",
    "What is the capital of Germany? One word.": "柏林。",
}
with open(os.path.join(tmp, "responses.json"), "w") as f:
    json.dump(responses, f, ensure_ascii=False)
with open(os.path.join(tmp, "paris-responses.json"), "w") as f:
    json.dump({"What is the capital of France? One word.": "Paris"}, f)
with open(os.path.join(tmp, "mismatch-responses.json"), "w") as f:
    out = dict(responses)
    out["What is 2 + 2? Answer with one number."] = "5"
    json.dump(out, f, ensure_ascii=False)
PY

fails=0
pass_arm() { echo "ok   $*"; }
fail_arm() { echo "FAIL $*"; fails=$((fails + 1)); }

# run_arm <name> <want-rc> <needle> <responses> <stream-chunks> <model> <stream-prompt> <args...>
run_arm() {
    local name=$1 want=$2 needle=$3 responses=$4 chunks=$5 use_model=$6 stream_prompt=$7
    shift 7
    local out rc
    out=$(timeout 40 env \
        FAKE_RESPONSE_FILE="$tmp/$responses" \
        FAKE_STREAM_CHUNKS="$chunks" \
        FAKE_EXPECT_STREAM_PROMPT="$stream_prompt" \
        bash "$e2e" "$tmp/fake1bit" "$use_model" cpu "$@" 2>&1)
    rc=$?
    if [ "$rc" != "$want" ]; then
        fail_arm "$name: rc=$rc want=$want -- $out"
    elif [[ "$out" != *"$needle"* ]]; then
        fail_arm "$name: wanted '$needle' in output -- $out"
    else
        pass_arm "$name (rc=$rc)"
    fi
}

# The default probe is unchanged: Paris + >=4 chunks passes; the localized
# answer that the official OCR run produces still fails the generic probe.
run_arm "default Paris + 4 chunks passes" 0 "ok   cpu: answers Paris" \
    paris-responses.json 4 "$model" "Count to five."
run_arm "default localized answer still fails" 1 "FAIL cpu: answers Paris" \
    responses.json 4 "$model" "Count to five."

# Opt-in per-model reference parity: expected answers from the official run
# and a 3-chunk stream bar for a short answer. The stream prompt comes from
# the per-model entry (the fake returns 400 if it is not used).
run_arm "reference mode localized/short answer passes" 0 "ok   cpu: reference parity answers (4/4)" \
    responses.json 3 "$model" "Stream the known answer." \
    --reference-parity "$tmp/reference.json"
run_arm "reference mode keeps said line for registry_check" 0 "said: 巴黎。" \
    responses.json 3 "$model" "Stream the known answer." \
    --reference-parity "$tmp/reference.json"
run_arm "reference mode selects the entry by model basename" 0 "ok   cpu: reference parity answers (1/1)" \
    responses.json 4 "$other_model" "Count to five." \
    --reference-parity "$tmp/reference.json"

# Fail-closed arms.
run_arm "reference answer mismatch fails" 1 "FAIL cpu: reference answer" \
    mismatch-responses.json 3 "$model" "Stream the known answer." \
    --reference-parity "$tmp/reference.json"
run_arm "reference short stream fails" 1 "FAIL cpu: streams (2 chunks, bar 3)" \
    responses.json 2 "$model" "Stream the known answer." \
    --reference-parity "$tmp/reference.json"
run_arm "reference missing model entry fails" 1 "no entry for" \
    responses.json 4 "$absent_model" "Count to five." \
    --reference-parity "$tmp/reference.json"
run_arm "reference malformed config fails" 1 "reference parity config" \
    responses.json 4 "$model" "Count to five." \
    --reference-parity "$tmp/bad-reference.json"
run_arm "reference unreadable config fails early" 1 "reference parity config not readable" \
    responses.json 4 "$model" "Count to five." \
    --reference-parity "$tmp/no-such-reference.json"

if [ "$fails" -eq 0 ]; then echo "serve_e2e_reference_test: pass"; exit 0; fi
echo "serve_e2e_reference_test: $fails failure(s)"
exit 1
