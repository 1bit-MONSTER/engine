#!/usr/bin/env python3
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
# fake_parity_engine.py: a fake OpenAI-compatible engine for the parity-row CPU dry run (tests/parity_row_test.sh and
# docs/parity-rows/example.json): /v1/models, /v1/chat/completions with fixed `timings` and logprobs, no model at all.
#!/usr/bin/env python3
import argparse, json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--name", default="fake")
ap.add_argument("--prefill", type=float, default=100.0)
ap.add_argument("--decode", type=float, default=50.0)
ap.add_argument("--top", default="a")
ap.add_argument("--log", default="")
ap.add_argument("--counter", default="", help="file counting this engine's starts (one line per start)")
ap.add_argument("--fail-at", default="", help="comma list of start ordinals (1-based) at which to exit 3 before serving")
ap.add_argument("--decode-cycle", default="", help="comma list of decode tok/s values, one per start, cycling")
ap.add_argument("--no-models", action="store_true", help="404 on /v1/models (an engine whose readiness is its stdout line)")
ap.add_argument("--announce-ready", action="store_true", help="print 'ds4-server: listening on http://...' at start, like DwarfStar")
ap.add_argument("--require-think-false", action="store_true", help="400 unless the body carries top-level think:false (DwarfStar's spelling)")
ap.add_argument("--require-no-ctk", action="store_true", help="400 when chat_template_kwargs is sent (the default llama.cpp spelling)")
a = ap.parse_args()

# The arms that need a server to fail in a later round, or to drift in speed across the rounds, count their starts.
if a.counter:
    try:
        ordinal = len(open(a.counter).read().splitlines()) + 1
    except FileNotFoundError:
        ordinal = 1
    with open(a.counter, "a") as f:
        f.write("%d\n" % ordinal)
    if a.fail_at and ordinal in [int(x) for x in a.fail_at.split(",") if x.strip()]:
        sys.exit(3)
    if a.decode_cycle:
        vals = [float(x) for x in a.decode_cycle.split(",") if x.strip()]
        a.decode = vals[(ordinal - 1) % len(vals)]

class H(BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass
    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models" and not a.no_models:
            self._send({"data": [{"id": "fake-" + a.name}]})
        else:
            self.send_response(404); self.end_headers()
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if (a.require_think_false and body.get("think") is not False) or (a.require_no_ctk and "chat_template_kwargs" in body):
            data = json.dumps({"error": "bad chat body"}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if a.log:
            with open(a.log, "a") as f:
                f.write("%s %s %s\n" % (a.name, "timed" if body.get("max_tokens", 0) >= 64 else "short",
                                        "logprobs" if body.get("logprobs") else "plain"))
        reply = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                 "timings": {"prompt_per_second": a.prefill, "predicted_per_second": a.decode}}
        if body.get("logprobs"):
            toks = []
            other = "b" if a.top == "a" else "a"
            for i in range(int(body.get("max_tokens") or 4)):
                toks.append({"id": 100 + i, "token": "t%d" % i, "logprob": -0.05,
                             "top_logprobs": [{"id": (100 if a.top == "a" else 200) + i, "token": a.top, "logprob": -0.05},
                                              {"id": (200 if a.top == "a" else 100) + i, "token": other, "logprob": -2.0}]})
            reply["choices"][0]["logprobs"] = {"content": toks}
        self._send(reply)

if a.announce_ready:
    print("ds4-server: listening on http://127.0.0.1:%d" % a.port, flush=True)
ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
