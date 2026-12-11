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
# fake_backend.py: stands in for llama-server in tests/smoke_serve.sh, so
# `1bit serve`'s proxy is tested without a GPU. Takes llama-server's arguments
# (-m, --port, anything else ignored), answers /health, and replies to the
# OpenAI routes with a fixed answer, streamed or not. The reply names the
# backend's own model id ("fake-backend-id") so serve's rename is visible.
#
# GET /slots answers 200 like llama-server's, from "the main loop": once a request has asked for
# "fake_hang", the loop is wedged, so /slots never answers and the request gets no more bytes,
# while /health still answers 200 (what a hung GPU dispatch looks like; tests/watchdog_serve.sh).
import json, os, select, socket, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_COMPLETIONS = 0   # FAKE_PROMPT_PS_DROP_AFTER counts these (engine#4185)

port = int(sys.argv[sys.argv.index("--port") + 1])
WORDS = ["The", " capital", " of", " France", " is", " Paris", "."]
WEDGED = threading.Event()


def _text_of(value):
    """A template stringifies whatever it is handed; the fake keeps the bytes (a list or object as its JSON)
    because what the request-level arms need to see is whether the marker reached the prompt at all."""
    return value if isinstance(value, str) else json.dumps(value)


def _content_text(content):
    """What the chat template makes of one message's content: a string as-is, or the `text` of every part
    that carries it (the template's part loop keys on `text`, not on `type`), the way llama-server's
    /apply-template renders ChatML content parts. A part's `text` may itself be a list (minja stringifies it)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(_text_of(part["text"]) for part in content
                       if isinstance(part, dict) and "text" in part)
    return _text_of(content)


def _record_slot_action(action, body):
    """Write the slot action's request body where a test can read it (FAKE_SLOT_MARKER): the handoff's own
    contract is what tests/hybrid_route.sh and tests/hybrid_kvshare_route.sh assert, and it is not visible in
    the reply."""
    marker = os.environ.get("FAKE_SLOT_MARKER")
    if marker:
        with open(marker, "w") as f:
            json.dump({"action": action, "body": body}, f)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/metrics" and "--metrics" in sys.argv:
            body = b"# TYPE llamacpp:prompt_tokens_total counter\nllamacpp:prompt_tokens_total 12\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/slots":
            while WEDGED.is_set():
                time.sleep(1)
            self._json(200, [{"id": 0, "is_processing": False}])
        else:
            self._json(404, {"error": "not found"})

    def client_gone(self):
        r, _, _ = select.select([self.connection], [], [], 0)
        return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        # what `--device hybrid` asks of its backend (app/serve_hybrid.h, tests/hybrid_route.sh): the
        # templated prompt, its ids (one per character here), and a slot restore that counts the
        # ids in the provider's state file (which the fake provider writes as one id per line)
        if self.path == "/apply-template":
            self._json(200, {"prompt": "".join(_content_text(m.get("content")) for m in req.get("messages", []))})
            return
        if self.path == "/tokenize":
            content = req.get("content", "")
            # FAKE_TOKENIZE_LOG: one line per /tokenize call with the body's length. The guard in
            # app/serve_hybrid.h must tokenize the strings a template renders, not a base64 payload, and a length
            # is what shows the difference (tests/hybrid_route.sh).
            toklog = os.environ.get("FAKE_TOKENIZE_LOG")
            if toklog:
                with open(toklog, "a") as f:
                    f.write("%d\n" % len(content))
            if req.get("parse_special"):
                # engine#3997: a marker spelled out in the text is ONE id when specials are parsed and one
                # id per character when they are not, which is what serve's guard compares. The ids are
                # Qwen2/ChatML's (151644 <|im_start|>, 151645 <|im_end|>).
                # the sentinel itself is escaped first, or a message carrying the literal bytes of an encoded
                # marker would read as one with specials off too and the double would report "no difference"
                content = content.replace("\x00", "\x01")
                for marker, cid in (("<|im_start|>", 151644), ("<|im_end|>", 151645)):
                    content = content.replace(marker, "\x00%d\x00" % cid)
                tokens = []
                for part in content.split("\x00"):
                    if part.isdigit():
                        tokens.append(int(part))
                    else:
                        tokens.extend(ord(c) for c in part)
                self._json(200, {"tokens": tokens})
                return
            self._json(200, {"tokens": [ord(c) for c in content]})
            return
        if self.path.startswith("/slots/"):
            slot, _, action = self.path[len("/slots/"):].partition("?action=")
            if action == "share":
                # FAKE_KVSHARE_REFUSE=1: a decoder that cannot share its cache, which is what the real
                # server answers for a params/model mismatch (or for a hybrid cache on a pin without the
                # recurrent-state arm). tests/hybrid_kvshare_route.sh
                if os.environ.get("FAKE_KVSHARE_REFUSE"):
                    self._json(400, {"error": {"message": "the KV cache of a hybrid model cannot be shared"}})
                    return
                # the shared-KV protocol (fork 1bit-MONSTER/llama.cpp#164, engine ONEBIT_KV_SHARE=1):
                # connect to the engine's socket and send [uint32 length][JSON] with one fd, then report
                # the export id. No dma-buf here -- any readable fd proves the plumbing (the real one is
                # a dma-buf the provider mmaps). tests/hybrid_kvshare_route.sh
                path = str(req.get("socket", ""))
                import struct
                fd = os.open(__file__, os.O_RDONLY)  # a real fd the provider can pread()
                header = json.dumps({
                    "n_regions": 1,
                    "params": {"n_ctx": 4096, "n_batch": 2048, "n_ubatch": 512, "n_seq_max": 1,
                               "flash_attn": 1, "type_k": 1, "type_v": 1},
                    "regions": [{"offset": 0, "size": 4096, "layout": 1234567}],
                }).encode()
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    sock.connect(path)
                    sock.sendmsg([struct.pack("<I", len(header)) + header],
                                 [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack("<i", fd))])
                finally:
                    sock.close()
                    os.close(fd)
                _SHARE_ID = 7
                self._json(200, {"id_slot": int(slot), "share_id": _SHARE_ID, "n_regions": 1,
                                 "regions": [{"offset": 0, "size": 4096, "layout": 1234567}],
                                 "params": {"n_ctx": 4096, "n_batch": 2048, "n_ubatch": 512, "n_seq_max": 1,
                                            "flash_attn": 1, "type_k": 1, "type_v": 1},
                                 "timings": {"share_ms": 0.25}})
                return
            if action == "adopt":
                # FAKE_KVSHARE_ADOPT_REFUSE=1: the export happened and the provider wrote into it, but the cells
                # cannot be taken -- the real refusal when another sequence holds them. That is NOT a handshake
                # failure: the engine must not fall back to the file route and pay for the prompt twice.
                if os.environ.get("FAKE_KVSHARE_ADOPT_REFUSE"):
                    self._json(400, {"error": {"message": "Cannot adopt the shared cells: this slot's cache does not "
                                                           "hold the provider's prompt"}})
                    return
                # the cells are only meaningful for the export they were written into
                if req.get("share_id") != 7:
                    self._json(400, {"error": {"message": "adopt must quote the share_id"}})
                    return
                toks = req.get("tokens") or []
                _record_slot_action("adopt", req)
                self._json(200, {"id_slot": int(slot), "share_id": 7, "n_adopted": len(toks), "n_read": 0,
                                 "timings": {"adopt_ms": 0.1}})
                return
            if action != "restore":
                self._json(400, {"error": {"message": "Invalid action"}})
                return
            # the file name is a bare name inside --slot-save-path, as llama-server requires
            # (fs_validate_filename): no directory part, no "..", nothing outside that directory
            name = str(req.get("filename", ""))
            slot_dir = sys.argv[sys.argv.index("--slot-save-path") + 1]
            # the path comes from the directory listing, never from the request string itself
            path = None
            for entry in sorted(os.listdir(slot_dir)):
                if entry == name:
                    path = os.path.join(slot_dir, entry)
            if path is None:
                self._json(400, {"error": {"message": "Invalid filename"}})
                return
            with open(path) as f:
                n = sum(1 for line in f if line.strip())
            _record_slot_action("restore", dict(req, n_tokens_in_state_file=n))
            self._json(200, {"id_slot": int(slot), "filename": req["filename"], "n_restored": n, "n_read": 0,
                             "timings": {"restore_ms": 1.5}})
            return
        if req.get("fake_device_lost"):
            # what ggml-hrx logs after a GPU reset; the backend keeps running and fails every request
            print("graph_compute: launch HRX graph replay: hrx-system/runtime/src/iree/hal/drivers/amdgpu/system_event.c:129: "
                  "DATA_LOSS; AMDGPU hardware exception (reset type 0x00000001)", file=sys.stderr, flush=True)
            self._json(500, {"error": {"code": 500, "message": "Compute error.", "type": "server_error"}})
            return
        if req.get("fake_hang"):
            # streamed: two chunks, then nothing; not streamed: nothing at all
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for w in WORDS[:2]:
                    chunk = {"id": "x", "model": "fake-backend-id", "choices": [{"index": 0, "delta": {"content": w}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
            WEDGED.set()
            while True:
                time.sleep(1)
        # "fake_delay": N holds a non-streamed reply N seconds, noting in $FAKE_BACKEND_EVENTS
        # whether serve hung up first (it should once its own client has gone)
        delay = float(req.get("fake_delay", 0))
        if delay and not req.get("stream"):
            end = time.time() + delay
            while time.time() < end:
                if self.client_gone():
                    with open(os.environ["FAKE_BACKEND_EVENTS"], "a") as f:
                        f.write("cancelled\n")
                    return
                time.sleep(0.05)
            with open(os.environ["FAKE_BACKEND_EVENTS"], "a") as f:
                f.write("completed\n")
        if not req.get("stream"):
            text = "".join(WORDS)
            msg = {"message": {"role": "assistant", "content": text}} if "chat" in self.path else {"text": text}
            # llama-server's timings, fixed, for tools/bench.py (tests/bench_selftest.sh).
            # FAKE_PROMPT_PS_DROP_AFTER=N: from the (N+1)-th non-streamed completion on, prompt processing reports
            # 1/100 of the normal rate -- a box that went slow in the middle of a run, which is the shape engine#4185's
            # drift guard exists to catch (500 tok/s early, ~5 tok/s late, same process, same placement).
            global _COMPLETIONS
            _COMPLETIONS += 1
            drop_after = os.environ.get("FAKE_PROMPT_PS_DROP_AFTER")
            slow = drop_after not in (None, "") and _COMPLETIONS > int(drop_after)
            # FAKE_DECODE_PS_DROP_AFTER=N: the same, for decode only -- the 271 -> 26 tok/s shape a row can be red on
            # while its prefill stays normal (engine#4185's review, point 1).
            ddrop_after = os.environ.get("FAKE_DECODE_PS_DROP_AFTER")
            dslow = ddrop_after not in (None, "") and _COMPLETIONS > int(ddrop_after)
            timings = {"prompt_per_second": 500.0 if not slow else 5.0,
                       "predicted_per_second": 20.0 if not dslow else 2.0}
            # the slot the request was pinned to and whether it may reuse the slot's prompt
            # (what the hybrid handoff sets; tests/hybrid_route.sh reads them back)
            body = {"id": "x", "model": "fake-backend-id", "choices": [dict(index=0, finish_reason="stop", **msg)],
                    "timings": timings, "fake_id_slot": req.get("id_slot", -1),
                    "fake_cache_prompt": req.get("cache_prompt", None),
                    "fake_top_k": req.get("top_k", None), "fake_temperature": req.get("temperature", None)}
            # FAKE_NO_RATES=1: a backend that reports no timings and no usage, i.e. neither rate the drift guard compares
            # (engine#4185 review, point 2: "asked for the guard, got no rate" must not record as a clean row)
            if os.environ.get("FAKE_NO_RATES"):
                body.pop("timings", None)
            self._json(200, body)
            # "fake_exit": N: the backend exits with status N shortly after this reply, on its own
            # (a crashed backend; serve must notice and not wait its SIGTERM grace for a dead pid)
            if "fake_exit" in req:
                threading.Timer(0.2, os._exit, [int(req["fake_exit"])]).start()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for w in WORDS:
            chunk = {"id": "x", "model": "fake-backend-id", "choices": [{"index": 0, "delta": {"content": w}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.01)
        self.wfile.write(b"data: [DONE]\n\n")


if os.environ.get("FAKE_BACKEND_LOG_LINES"):
    # what llama.cpp and ggml-hrx write to stderr that serve's /metrics reads (tests/metrics_serve.sh)
    for line in ("trim_graph_programs: HRX graph program cache over its limit (65 programs, limit 64): kept the current one, flush 1",
                 "trim_graph_programs: HRX graph program cache over its limit (65 programs, limit 64): kept the current one, flush 2",
                 "ggml_hrx: CPU fallback: GET_ROWS x2, SOFTPLUS x1"):
        print(line, file=sys.stderr, flush=True)
time.sleep(0.5)  # a real backend takes a moment to load; serve must answer 503 meanwhile
if os.environ.get("FAKE_BACKEND_PORT_TAKEN_ONCE"):
    # engine#2537: the first launch finds its port taken (another process bound it between serve picking it and this
    # bind), as socketserver reports it; the marker makes the relaunch on serve's fresh port bind normally.
    marker = os.environ["FAKE_BACKEND_PORT_TAKEN_ONCE"]
    if not os.path.exists(marker):
        open(marker, "w").close()
        raise OSError(98, "Address already in use")
if os.environ.get("FAKE_BACKEND_IMPOSTOR"):
    # A process serve did not start answers on the port instead: this one detaches a server
    # (writing its pid to $FAKE_BACKEND_IMPOSTOR) and stays alive without listening itself.
    root = os.getpid()   # the process the tests kill; the setsid'd grandchild is not in its group
    if os.fork() == 0:
        os.setsid()
        if os.fork() == 0:
            # Die with the backend that spawned this impostor. Without this the detached listener outlives
            # `kill "$pid"; wait "$pid"` and keeps the port for the rest of the suite: measured on 2026-11-15,
            # LISTEN 0 5 127.0.0.1:PORT survived a kill -TERM of the parent. A test that starts a server must not
            # leave one behind, and the pid this impostor writes is only read by the test that asked for it.
            def die_with(pid: int) -> None:
                while True:
                    try:
                        os.kill(pid, 0)
                    except OSError:
                        os._exit(0)
                    time.sleep(0.2)
            threading.Thread(target=die_with, args=(root,), daemon=True).start()
            with open(os.environ["FAKE_BACKEND_IMPOSTOR"], "w") as f:
                f.write(str(os.getpid()))
            ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
        os._exit(0)
    while True:
        time.sleep(1)
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
