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
"""`1bit llama-serve`: the OpenAI surface, answered from llama.cpp in this process (engine#3848 item 1).

The whole point of the in-process route is that no child, no port handshake and no external model is
needed to exercise it, so this test builds its own model: a two-layer llama-architecture GGUF with a
259-token vocabulary (three specials plus the 256 byte tokens, so any byte of any prompt tokenizes) and
seeded weights.  That is 420 KB of fixture instead of a downloaded checkpoint, and it means the rows
below run in CI where no model is on disk.

What each arm is for:

  * the surface itself: /health, /v1/models, a one-shot chat, an SSE chat ending in [DONE];
  * `created` is a unix time, not 0 (a client that keys a cache or an expiry on it gets the epoch);
  * model output that is not valid UTF-8 must not take the server down -- nlohmann's dump() throws on
    an invalid string, and the first non-ASCII token used to terminate the process;
  * the two request errors: a prompt + max_tokens over n_ctx, and a body with no messages[];
  * `max_tokens: -1` (the OpenAI spelling of "no limit") decodes instead of returning an empty
    completion with finish_reason "length";
  * a prompt over 2048 tokens on the shipped --ctx 4096: a prompt is ONE llama_batch here, and
    llama_decode asserts n_tokens <= n_batch, which GGML_ABORTs the process -- not a 4xx, not a
    NDEBUG-gated assert.  This arm is the regression for that (review, 12-10);
  * the same on --ctx 1024, where the context CLAMPS the batch to the context size: the guard has to
    read llama_n_batch(s.ctx) and not the requested value, or a 1500-token prompt walks past it and
    aborts (review, 12-11).

usage: tests/llama_inproc_test.py path/to/1bit
       (numpy + gguf-py; no model on disk, no device: the server runs with --ngl 0)
"""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import numpy as np
except ImportError:                    # CI installs numpy (ci.yml); a bare host skips rather than fails
    print("skip: numpy is not installed")
    sys.exit(77)
# CI installs gguf from PyPI (engine's ci.yml); a tree that has the pinned fork has gguf-py under it, so
# the row also runs on a host where nothing was pip-installed.
try:
    import gguf  # noqa: F401
except ImportError:
    sys.path.insert(0, os.path.join(HERE, os.pardir, "third_party", "llama.cpp", "gguf-py"))
    try:
        import gguf  # noqa: F401
    except ImportError:
        print("skip: no gguf module and no third_party/llama.cpp/gguf-py")
        sys.exit(77)

from gguf import GGUFWriter, TokenType  # noqa: E402

FAIL = []


def check(ok, what, why=""):
    if ok:
        print("ok  ", what)
        return
    FAIL.append(what)
    print("FAIL", what, ("  -- " + why) if why else "")


# --- the fixture ------------------------------------------------------------------------------------
# Two layers, 64-wide, 4 heads of 16, and the smallest vocabulary that can tokenize anything: SPM with
# the 256 byte tokens llama.cpp falls back to for any character it has no token for.  Weights are seeded,
# so the decoded text is arbitrary -- every row below is about the surface and the guards, not the text.
N_LAYER, N_EMBD, N_HEAD, N_HEAD_KV, N_FF, N_ROT = 2, 64, 4, 4, 128, 16
TOKENS = ["<unk>", "<s>", "</s>"] + ["<0x%02X>" % i for i in range(256)]
TOKEN_TYPES = [TokenType.UNKNOWN, TokenType.CONTROL, TokenType.CONTROL] + [TokenType.BYTE] * 256
N_VOCAB = len(TOKENS)
CHAT_TEMPLATE = ("{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n"
                 "{% endfor %}assistant:")


def write_model(path, seed=7):
    rng = np.random.default_rng(seed)
    w = GGUFWriter(path, "llama")
    w.add_name("tiny-inproc")
    w.add_context_length(512)
    w.add_embedding_length(N_EMBD)
    w.add_block_count(N_LAYER)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_dimension_count(N_ROT)
    w.add_tokenizer_model("llama")
    w.add_token_list(TOKENS)
    w.add_token_types(TOKEN_TYPES)
    w.add_token_scores([0.0] * N_VOCAB)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_chat_template(CHAT_TEMPLATE)

    def rand(*shape, scale=0.02):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    # gguf-py writes a tensor's numpy shape reversed, so shape[-1] is the file's ne0: a weight of
    # {ne0, ne1} is written as (ne1, ne0). Norm weights are 1.0 so the fixture cannot overflow.
    w.add_tensor("token_embd.weight", rand(N_VOCAB, N_EMBD))
    w.add_tensor("output_norm.weight", np.ones(N_EMBD, np.float32))
    w.add_tensor("output.weight", rand(N_VOCAB, N_EMBD))
    for i in range(N_LAYER):
        w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(N_EMBD, np.float32))
        w.add_tensor(f"blk.{i}.attn_q.weight", rand(N_EMBD, N_EMBD))
        # llama.cpp's shapes: {n_embd, n_embd_head * n_head} for q, {n_embd, n_rot * n_head_kv} for k/v
        w.add_tensor(f"blk.{i}.attn_k.weight", rand(N_ROT * N_HEAD_KV, N_EMBD))
        w.add_tensor(f"blk.{i}.attn_v.weight", rand(N_ROT * N_HEAD_KV, N_EMBD))
        w.add_tensor(f"blk.{i}.attn_output.weight", rand(N_EMBD, N_EMBD))
        w.add_tensor(f"blk.{i}.ffn_norm.weight", np.ones(N_EMBD, np.float32))
        w.add_tensor(f"blk.{i}.ffn_gate.weight", rand(N_FF, N_EMBD))
        w.add_tensor(f"blk.{i}.ffn_up.weight", rand(N_FF, N_EMBD))
        w.add_tensor(f"blk.{i}.ffn_down.weight", rand(N_EMBD, N_FF))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


# --- the server -------------------------------------------------------------------------------------

class Server:
    """`1bit llama-serve --port 0`: the kernel picks the port and the server prints it, so nothing here
    picks a port and releases it before the server can take it (the rule engine#1485 set for `serve`)."""

    def __init__(self, binary, model, ctx, alias):
        self.port = None
        self.proc = subprocess.Popen(
            [binary, "llama-serve", "--model", model, "--ngl", "0", "--ctx", str(ctx),
             "--port", "0", "--alias", alias],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        deadline = time.time() + 120
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if line == "":                       # exited before it listened
                break
            if "listening on http://" in line:
                self.port = int(line.rsplit(":", 1)[1].split()[0])
                break
        if self.port is None:
            self.stop()
            raise SystemExit("1bit llama-serve never printed a port")

    def alive(self):
        return self.proc.poll() is None

    def request(self, path, body=None, timeout=180):
        """(status, headers, raw bytes) over a plain socket: no dependency, and SSE can be read as it
        arrives instead of after the stream closes."""
        payload = b"" if body is None else json.dumps(body).encode()
        method = "GET" if body is None else "POST"
        head = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1", "Connection: close"]
        if body is not None:
            head += ["Content-Type: application/json", f"Content-Length: {len(payload)}"]
        try:
            sock = socket.create_connection(("127.0.0.1", self.port), timeout=timeout)
        except OSError:
            # the server is gone (it crashed on an earlier arm): report it as status 0 so the arm fails
            # by name instead of the whole run dying on a traceback
            return 0, {}, b""
        try:
            sock.sendall(("\r\n".join(head) + "\r\n\r\n").encode() + payload)
            chunks = []
            while True:
                got = sock.recv(65536)
                if not got:
                    break
                chunks.append(got)
        finally:
            sock.close()
        raw = b"".join(chunks)
        header, _, rest = raw.partition(b"\r\n\r\n")
        lines = header.decode("latin-1").split("\r\n")
        if len(lines[0].split()) < 2:      # the server died before it could answer
            return 0, {}, b""
        status = int(lines[0].split()[1])
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        if headers.get("transfer-encoding", "").lower() == "chunked":
            rest = dechunk(rest)
        return status, headers, rest

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def dechunk(raw):
    out, i = b"", 0
    while i < len(raw):
        j = raw.find(b"\r\n", i)
        if j < 0:
            break
        n = int(raw[i:j].split(b";")[0], 16)
        if n == 0:
            break
        i = j + 2
        out += raw[i:i + n]
        i += n + 2
    return out


def chat(server, **body):
    body.setdefault("messages", [{"role": "user", "content": "hi"}])
    status, headers, raw = server.request("/v1/chat/completions", body)
    try:
        return status, headers, json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return status, headers, {"__raw__": raw}


def sse_events(server, body):
    body.setdefault("messages", [{"role": "user", "content": "hi"}])
    status, headers, raw = server.request("/v1/chat/completions", dict(body, stream=True))
    return status, headers, raw.decode("utf-8", "replace")


def main(argv):
    binary = argv[1] if len(argv) > 1 else "build/1bit"
    if not os.path.exists(binary):
        raise SystemExit(f"no {binary}: pass the path to the built 1bit")

    scratch = tempfile.mkdtemp(prefix="llama-inproc-")
    model = os.path.join(scratch, "tiny-inproc.gguf")
    try:
        write_model(model)
        small = Server(binary, model, 512, "tiny-inproc")
        try:
            # 1. the surface
            status, _, raw = small.request("/health")
            check(status == 200, "/health answers 200", f"status {status}")
            check(raw.strip() == b'{"status":"ok"}', "/health says ok", raw[:80].decode("latin-1"))

            now = int(time.time())
            status, _, body = small.request("/v1/models")
            data = body and json.loads(body).get("data", [])
            check(status == 200 and bool(data), "/v1/models answers 200 with one model",
                  f"status {status} body {body[:120]!r}")
            if data:
                entry = data[0]
                check(entry.get("id") == "tiny-inproc", "/v1/models names the --alias given",
                      f"id {entry.get('id')!r}")
                check(entry.get("object") == "model", "/v1/models entry is an object: model",
                      f"object {entry.get('object')!r}")
                check(abs(int(entry.get("created", 0)) - now) < 600,
                      "/v1/models `created` is a unix time, not 0",
                      f"created {entry.get('created')!r}")

            # 2. one-shot completion
            status, headers, body = chat(small, max_tokens=8)
            choice = (body.get("choices") or [{}])[0]
            usage = body.get("usage") or {}
            check(status == 200 and body.get("object") == "chat.completion",
                  "one-shot chat answers 200 chat.completion", f"status {status} body {str(body)[:120]}")
            check(headers.get("content-type", "").startswith("application/json"),
                  "one-shot chat is application/json", headers.get("content-type", ""))
            check(abs(int(body.get("created", 0)) - now) < 600,
                  "one-shot `created` is a unix time, not 0", f"created {body.get('created')!r}")
            check((choice.get("message") or {}).get("role") == "assistant",
                  "one-shot message role is assistant", f"choice {choice!r}")
            check(usage.get("prompt_tokens", 0) > 0,
                  "one-shot usage counts the prompt tokens", f"usage {usage!r}")
            check(usage.get("completion_tokens", 0) <= 8,
                  "one-shot obeys max_tokens", f"usage {usage!r}")
            check(choice.get("finish_reason") in ("stop", "length"),
                  "one-shot finish_reason is stop or length", f"finish {choice.get('finish_reason')!r}")
            # the seeded model emits arbitrary bytes, which is the point: one of these answers is not
            # valid UTF-8, and dumping it used to throw (nlohmann type_error.316) and kill the process
            check(small.alive(), "one-shot with non-UTF-8 model output leaves the server up",
                  f"exit code {small.proc.returncode}")

            # 3. SSE
            status, headers, text = sse_events(small, {"max_tokens": 4})
            events = [ln[len("data: "):] for ln in text.split("\n") if ln.startswith("data: ")]
            check(status == 200 and headers.get("content-type", "").startswith("text/event-stream"),
                  "SSE chat answers 200 text/event-stream",
                  f"status {status} type {headers.get('content-type', '')}")
            check(bool(events) and events[-1].strip() == "[DONE]",
                  "SSE stream ends with data: [DONE]", f"last event {events[-1][:60] if events else None!r}")
            deltas = []
            created_seen = []
            for ev in events[:-1]:
                try:
                    parsed = json.loads(ev)
                except json.JSONDecodeError:
                    check(False, "every SSE event is JSON", f"event {ev[:60]!r}")
                    continue
                deltas.append(((parsed.get("choices") or [{}])[0].get("delta") or {}))
                if "created" in parsed:
                    created_seen.append(parsed["created"])
            check(bool(created_seen) and all(abs(int(c) - now) < 600 for c in created_seen),
                  "every SSE chunk's `created` is a unix time, not 0", f"created {created_seen[:3]!r}")
            check(bool(deltas) and deltas[0].get("role") == "assistant",
                  "SSE starts with the assistant role delta", f"first delta {deltas[0] if deltas else None!r}")
            check(any("content" in d for d in deltas), "SSE carries at least one content delta",
                  f"{len(deltas)} deltas")

            # engine#3848 follow-up: decode runs on one persistent worker thread so the CPU backend's OpenMP team
            # is created once, not once per HTTP connection. Before the worker each fresh connection grew the
            # process by ~16 threads (35 -> 51 -> 67 -> 81 -> 97 on the 16-core box) and later requests slowed to
            # 0.72x the child; here three fresh-connection requests must not create another team.
            thread_dir = f"/proc/{small.proc.pid}/task"
            if os.path.isdir(thread_dir):
                chat(small, max_tokens=4)   # the team already exists after the first decode
                before = len(os.listdir(thread_dir))
                for _ in range(3):
                    fstatus, _, _ = chat(small, max_tokens=4)
                    check(fstatus == 200, "a follow-up chat answers 200", f"status {fstatus}")
                after = len(os.listdir(thread_dir))
                check(after - before <= 4,
                      "new connections reuse the inference thread's OpenMP team (no per-request thread growth)",
                      f"threads {before} -> {after} over 3 requests")

            # 3b. WRONG TYPES are requests errors, not crashes (review, 12-12): nlohmann's value()/get<T>()
            # throw type_error, and nothing installs an httplib exception handler, so one POST used to reach
            # std::terminate from a worker thread.
            for bad_body, label in (
                ({"max_tokens": "8"}, "max_tokens as a string"),
                ({"stream": 1}, "stream as a number"),
                ({"temperature": None}, "temperature as null"),
                ({"top_p": "high"}, "top_p as a string"),
            ):
                body = {"messages": [{"role": "user", "content": "hi"}]}
                body.update(bad_body)
                status, _, raw = small.request("/v1/chat/completions", body)
                check(status == 400, f"a wrong type is a 400: {label}",
                      f"status {status} body {raw[:120]!r}")
            check(small.alive(), "the server survives a wrong-typed body", f"exit code {small.proc.returncode}")

            # 4. the request errors
            status, _, body = chat(small, max_tokens=100000)
            msg = (body.get("error") or {}).get("message", "")
            check(status == 400 and "n_ctx" in msg,
                  "prompt + max_tokens over n_ctx is a 400 naming n_ctx", f"status {status} body {body!r}")
            status, _, raw = small.request("/v1/chat/completions", {"max_tokens": 4})
            check(status == 400 and b"messages[]" in raw,
                  "a body with no messages[] is a 400 naming messages[]", f"status {status} {raw[:80]!r}")
            status, _, body = chat(small, max_tokens=0)
            check(status == 400, "max_tokens 0 is a 400, not an empty completion",
                  f"status {status} body {body!r}")

            # 5a. the PAYLOAD matches what the child path answers (owner 12-13 15:00: one binary must not change what
            # a client sees). Measured on Qwen3-0.6B the child answers message.content="" with the reasoning in
            # message.reasoning_content; the in-process server used to return the reasoning inline, so an OpenAI client
            # reading `content` got an answer from one route and an empty string from the other. The toy model here does
            # not think, so the arms assert the SHAPE: `reasoning_content` appears only when there is reasoning, and
            # `usage.prompt_tokens_details.cached_tokens` is present and truthful (0: memory is cleared per request).
            status, _, raw = small.request("/v1/chat/completions",
                                           {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4,
                                            "temperature": 0})
            body = json.loads(raw)
            msg = (body.get("choices") or [{}])[0].get("message") or {}
            check("content" in msg, "the chat payload always carries content", f"{sorted(msg.keys())}")
            if "reasoning_content" in msg:
                check(msg["reasoning_content"] != "" and "<think>" not in msg["content"],
                      "when reasoning is split out it is not left inline in content", f"{msg!r}")
            usage = body.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            check(details.get("cached_tokens") == 0,
                  "usage reports cached_tokens truthfully instead of omitting the field",
                  f"usage {usage!r}")

            # 5. max_tokens: -1 means "no limit": it must decode, not return finish_reason length with 0
            status, _, body = chat(small, max_tokens=-1)
            usage = body.get("usage") or {}
            check(status == 200 and usage.get("completion_tokens", 0) > 0,
                  "max_tokens -1 decodes instead of returning an empty completion",
                  f"status {status} usage {usage!r}")

            # 5c. a request that omits the limit gets llama-server's default: no limit. The server used to
            # default to 256 here, which silently cut every client that leaves the field out (pr-agent got
            # "completion 256" on every review and failed with "Review response was truncated", 12-18).
            # At --ctx 512 and a 25-token prompt the answer can run to ~487 tokens; 256 would prove the cut.
            status, _, body = chat(small)
            usage = body.get("usage") or {}
            check(status == 200 and usage.get("completion_tokens", 0) > 256,
                  "a chat that omits max_tokens is not cut at 256 (llama-server's default is no limit)",
                  f"status {status} usage {usage!r}")
            check(small.alive(), "the server survives a no-limit chat", f"exit code {small.proc.returncode}")
        finally:
            small.stop()

        # 5b. the COMPLETION routes (engine#3847 / P2): `serve_child` answers /v1/health, /v1/completions and
        # /completion and the in-process surface did not, which is what makes "retire the child path" a route
        # question before a timing one. The prompt is used AS GIVEN here (llama.cpp tokenizes it with no chat
        # template), so the arms assert the response SHAPES rather than any particular text.
        small2 = Server(binary, model, 1024, "tiny-inproc")
        def post(path, payload):   # request() hands back raw bytes; the arms below read JSON
            st, _, r = small2.request(path, payload) if payload is not None else small2.request(path)
            try:
                return st, json.loads(r)
            except Exception:
                return st, {}
        try:
            # The PROPERTY, not the constant (review, 12-13): "answers like /health" has to stay true when the state
            # changes, so compare the two surfaces instead of pinning a body that a model-less server would also return.
            # The 503 "loading" branch is unreachable from here -- there is no route that unloads the model, and a server
            # started without one exits -- so what is asserted is the property plus the live state.
            sh, _, rawh = small2.request("/health")
            sv, _, rawv = small2.request("/v1/health")
            check(sh == 200 and sv == sh and rawv == rawh,
                  "/v1/health answers exactly like /health", f"/health {sh} {rawh[:60]!r} /v1/health {sv} {rawv[:60]!r}")
            check(rawv.strip() == b'{"status":"ok"}',
                  "/health is ok while a model is loaded (the 503 loading state is the other branch of one handler)",
                  f"body {rawv[:60]!r}")
            status, body = post("/v1/completions", {"prompt": "2 + 2 =", "max_tokens": 4, "temperature": 0})
            check(status == 200 and body.get("object") == "text_completion",
                  "/v1/completions answers an OpenAI text_completion", f"status {status} body {str(body)[:120]}")
            choice = (body.get("choices") or [{}])[0]
            check(isinstance(choice.get("text"), str) and choice.get("finish_reason") in ("stop", "length"),
                  "/v1/completions carries choices[].text and a finish_reason", f"{choice!r}")
            usage = body.get("usage") or {}
            check(usage.get("prompt_tokens", 0) > 0 and usage.get("completion_tokens", 0) > 0,
                  "/v1/completions reports usage", f"{usage!r}")
            status, body = post("/completion", {"prompt": "2 + 2 =", "n_predict": 4, "temperature": 0})
            check(status == 200 and isinstance(body.get("content"), str),
                  "/completion answers llama.cpp's content shape", f"status {status} body {str(body)[:120]}")
            status, body = post("/completion", {"prompt": "2 + 2 =", "temperature": 0})
            check(status == 200 and body.get("tokens_predicted", 0) > 256,
                  "/completion without n_predict is not cut at 256 (llama-server's default is no limit)",
                  f"status {status} tokens_predicted {body.get('tokens_predicted')!r}")
            check(body.get("tokens_predicted", 0) > 0 and body.get("tokens_evaluated", 0) > 0,
                  "/completion reports its counters", f"{body!r}")
            def raw_stream(**options):
                payload = dict(prompt="2 + 2 =", max_tokens=12, temperature=0, stream=True)
                payload.update(options)
                code, headers, raw = small2.request("/v1/completions", payload)
                check(code == 200 and headers.get("content-type", "").startswith("text/event-stream"),
                      "raw completions use SSE", f"{code} {raw[:100]!r}")
                if code != 200:
                    return []
                parts = raw.decode("utf-8").split("\n\n")
                check(parts[-2:] == ["data: [DONE]", ""] and raw.count(b"data: [DONE]") == 1,
                      "exactly one final DONE event", f"{raw[-80:]!r}")
                chunks = [json.loads(line[6:]) for line in parts[:-2] if line.startswith("data: ")]
                check(len({c["id"] for c in chunks}) == 1 and all(
                    c["object"] == "text_completion" and c["model"] == "tiny-inproc" and c["created"] > 0
                    for c in chunks), "stable OpenAI completion envelope", f"{chunks[:1]!r}")
                return chunks

            _, reference = post("/v1/completions", {"prompt": "2 + 2 =", "max_tokens": 12, "temperature": 0})
            chunks = raw_stream()
            if chunks:
                choices = [c["choices"][0] for c in chunks]
                check(len(choices) > 2 and all(c.get("usage") is None for c in chunks),
                      "multiple text chunks without unsolicited usage", f"{len(chunks)} chunks")
                check(all(c["finish_reason"] is None and c["index"] == 0 and c["logprobs"] is None
                          for c in choices[:-1]) and choices[-1]["finish_reason"] == "length",
                      "only the terminal chunk reports the length limit", f"{choices!r}")
                check("".join(c["text"] for c in choices) == reference["choices"][0]["text"],
                      "streamed text matches greedy JSON", f"{choices!r}")
            counted = raw_stream(stream_options={"include_usage": True})
            if counted:
                check(counted[-1]["choices"] == [] and counted[-1]["usage"] == reference["usage"]
                      and counted[-2]["choices"][0]["finish_reason"] == "length"
                      and all(c["usage"] is None for c in counted[:-1]),
                      "one final usage chunk after finish and before DONE", f"{counted[-2:]!r}")
            for options in ({"stream_options": []}, {"stream_options": {"include_usage": 1}},
                            {"max_tokens": 0}, {"stop": [""]}, {"prompt": "x" * 3000}):
                code, error = post("/v1/completions", dict({"prompt": "x", "stream": True}, **options))
                check(code == 400 and bool(error.get("error", {}).get("message")),
                      "invalid streaming input returns JSON before SSE starts", f"{code} {str(error)[:100]}")
            code, error = post("/completion", {"prompt": "x", "stream": True})
            check(code == 400 and "stream" in error["error"]["message"],
                  "legacy completion still rejects streaming", f"{code} {error!r}")
            status, body = post("/v1/completions", {"prompt": ["a", "b"]})
            msg = (body.get("error") or {}).get("message", "")
            check(status == 400 and "one prompt per request" in msg,
                  "a prompt ARRAY is refused rather than answering only the first", f"{status} {msg!r}")
            # `stop` is HONOURED, not dropped (review, 12-13). The arm cannot assume what the toy model writes, so it
            # derives the stop string from a greedy run of the SAME prompt: temperature 0 makes that reproducible, and a
            # stop at the first character must then produce an empty answer that says it stopped. Comparing against the
            # model's own output is what keeps this a test of the mechanism rather than of the fixture.
            status, ref = post("/completion", {"prompt": "2 + 2 =", "n_predict": 12, "temperature": 0})
            ref_text = ref.get("content") or ""
            check(status == 200 and bool(ref_text),
                  "a greedy run produces text for the stop arm to key on", f"status {status} text {ref_text!r}")
            if ref_text:
                first = ref_text[0]
                stopped = raw_stream(stop=[ref_text[:2]])
                if stopped:
                    check(all(not c["choices"][0]["text"] for c in stopped)
                          and stopped[-1]["choices"][0]["finish_reason"] == "stop",
                          "a stop spanning pieces never reaches the client", f"{stopped!r}")
                status, body = post("/completion", {"prompt": "2 + 2 =", "n_predict": 12,
                                                    "temperature": 0, "stop": [first]})
                check(status == 200 and body.get("content") == "" and body.get("stop") is True,
                      "a stop string ends the answer at its first occurrence and is not returned in it",
                      f"status {status} content {body.get('content')!r} stop {body.get('stop')!r}")
                status, body = post("/v1/completions", {"prompt": "2 + 2 =", "max_tokens": 12,
                                                       "temperature": 0, "stop": [first]})
                choice = (body.get("choices") or [{}])[0]
                check(status == 200 and choice.get("finish_reason") == "stop",
                      "a stop string is finish_reason stop on the OpenAI shape", f"{choice!r}")
            # Fields that would CHANGE the answer are refused with a message, not silently dropped -- the same rule as
            # the prompt array. cache_prompt is the exception: it can only cost speed here (the memory is
            # cleared per request), so it is accepted, and that asymmetry is deliberate.
            for payload, needle, label in (
                ({"prompt": "x", "grammar": 'root ::= "a"'}, "grammar", "grammar"),
                ({"prompt": "x", "json_schema": {"type": "object"}}, "json_schema", "json_schema"),
                ({"prompt": "x", "repeat_penalty": 1.2}, "repeat_penalty", "repeat_penalty"),
                ({"prompt": "x", "n_probs": 1}, "n_probs", "n_probs"),
                ({"prompt": "x", "n_keep": 4}, "n_keep", "n_keep"),
                ({"prompt": "x", "slot_id": 3}, "slot_id", "slot_id"),
            ):
                status, body = post("/v1/completions", payload)
                msg = (body.get("error") or {}).get("message", "")
                check(status == 400 and needle in msg,
                      f"{label} is refused with a message rather than silently ignored", f"{status} {msg[:60]!r}")
            status, _ = post("/v1/completions", {"prompt": "2 + 2 =", "max_tokens": 2, "cache_prompt": True})
            check(status == 200, "cache_prompt is accepted (it can only cost speed here, never change the answer)",
                  f"status {status}")
            status, body = post("/completion", {"prompt": "x", "n_predict": 0})
            msg = (body.get("error") or {}).get("message", "")
            check(status == 400 and msg.startswith("n_predict"),
                  "the zero-limit message names n_predict on /completion, the field that route has", f"{msg[:60]!r}")
            # the wrong-typed arm, on a route added after review: same lesson, same crash class as 3b.
            status, _, raw = small2.request("/completion", {"prompt": "x", "n_predict": "8"})
            check(status == 400, "a wrong-typed n_predict is a 400 on /completion", f"status {status} {raw[:80]!r}")
            check(small2.alive(), "the server survives the completion routes' bad bodies",
                  f"exit code {small2.proc.returncode}")
        finally:
            small2.stop()

        # 6. the batch cap. --ctx 4096 is the shipped default and the prompt below is ~2600 tokens: a
        # prompt is one llama_batch, so before the fix this aborted in llama_decode (GGML_ASSERT
        # n_tokens_all <= cparams.n_batch) instead of answering.
        big = Server(binary, model, 4096, "tiny-inproc")
        try:
            prompt = "x " * 650
            status, _, body = chat(big, messages=[{"role": "user", "content": prompt}], max_tokens=2)
            usage = body.get("usage") or {}
            check(status == 200 and usage.get("prompt_tokens", 0) > 2048,
                  "a prompt over 2048 tokens on --ctx 4096 answers instead of aborting",
                  f"status {status} prompt_tokens {usage.get('prompt_tokens')} body {str(body)[:120]}")
            check(big.alive(), "the server survives the long prompt",
                  f"exit code {big.proc.returncode}")
        finally:
            big.stop()

        # 7. the context CLAMPS the batch: llama-context.cpp keeps min(n_ctx, n_batch), so on --ctx 1024 the
        # effective batch is 1024 however large the request was. A guard reading the REQUESTED value (2048
        # here) thinks a 1523-token prompt fits and falls through to the n_ctx message -- so this arm asks
        # for one thing only: the refusal must be the BATCH one and it must name the effective batch.
        #
        # What this arm deliberately does not claim: that the pre-fix binary aborts. It cannot, on this
        # sizing -- n_batch is sized >= n_ctx, so the effective batch equals n_ctx and the n_ctx guard sits
        # in front of any prompt past it. The abort needs a batch smaller than the context, which is what
        # item 3's concurrency work may introduce; this row will then be the one that catches it.
        narrow = Server(binary, model, 1024, "tiny-inproc")
        try:
            status, _, body = chat(narrow, messages=[{"role": "user", "content": "x " * 375}], max_tokens=2)
            msg = (body.get("error") or {}).get("message", "")
            usage = body.get("usage") or {}
            check(status == 400 and "batch size" in msg,
                  "a prompt over the clamped batch on --ctx 1024 is a 400 naming the batch",
                  f"status {status} prompt_tokens {usage.get('prompt_tokens')} body {str(body)[:140]}")
            m = re.search(r"batch size (\d+)", msg)
            check(m is not None and m.group(1) == "1024",
                  "the refusal names the effective batch (1024), not the requested one (2048)", msg)
            check(narrow.alive(), "the server survives a prompt past the clamped batch",
                  f"exit code {narrow.proc.returncode}")
        finally:
            narrow.stop()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    print()
    if FAIL:
        print(f"{len(FAIL)} FAILED")
        return 1
    print("all arms passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
