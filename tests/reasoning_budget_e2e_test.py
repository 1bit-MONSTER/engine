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
"""`reasoning_budget_tokens` end to end on `1bit serve` (the default .gguf route) and `1bit llama-serve`.

One tiny synthetic thinking model (built here, ~440 KB, no download, no device: CPU only) exercises the
four promises of the reasoning budget on a build of the tree:

  1. the default .gguf route (`1bit serve`, embedded llama-server) honours `reasoning_budget_tokens`:
     the thinking block closes at the budget and the answer follows, with no close tag leaked;
  2. a budget on a route with no place to force a token is refused with a 400 naming the field
     (`/v1/completions` and `/completion`; the same sentence the in-process and NPU routes give);
  3. `1bit serve --reasoning-budget N` is the default when a chat request carries no field;
  4. the request field overrides the CLI default (0 and N > 0; -1 means "use the server default", the
     vendored llama-server's own rule), and the in-process `1bit llama-serve` follows the same rules.

The fixture: a 2-layer llama-architecture GGUF whose tokenizer has `<think>` / `</think>` as user-defined
tokens, the Qwen3 chat template from `tests/data/templates/qwen3_flm.json`, and weights that make the greedy
output deterministic -- `<think>` first (from the prompt's last token) and then only the byte token for 'A'.
The embedded llama-server and `1bit llama-serve` therefore answer "A"*N for a budget of N reasoning tokens
followed by "A"*M for the answer, and no real checkpoint is needed.

usage: tests/reasoning_budget_e2e_test.py <path to 1bit>
"""
import contextlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import numpy as np
except ImportError:  # CI installs numpy; a bare host skips rather than fails
    print("skip: numpy is not installed")
    sys.exit(77)
if importlib.util.find_spec("yaml") is None:
    # gguf.metadata imports yaml at module level; the system python can have numpy without PyYAML, so stub it
    # the way tests/hf2gguf_convert_test.py does (no import of yaml needed when it is absent).
    import types
    sys.modules["yaml"] = types.ModuleType("yaml")
try:
    importlib.import_module("gguf")
except ImportError:
    sys.path.insert(0, os.path.join(HERE, os.pardir, "third_party", "llama.cpp", "gguf-py"))
    try:
        importlib.import_module("gguf")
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


# --- fixture -----------------------------------------------------------------------------------------
# Same shape as tests/llama_inproc_test.py's tiny model (2 layers, 64 wide, 4 heads, len 16) with the tokens
# the reasoning budget needs and the Qwen3 template. NORMAL/byte tokens decode to their bytes; CONTROL tokens
# are specials that never reach content; USER_DEFINED tokens are matched as special when parse_special=true
# AND decoded as text when special=false -- which is how the real Qwen3 `<think>`/`</think>` pair behaves.
N_LAYER, N_EMBD, N_HEAD, N_HEAD_KV, N_FF, N_ROT = 2, 64, 4, 4, 128, 16
SPECIALS = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"]
TOKEN_TYPES = [TokenType.UNKNOWN, TokenType.CONTROL, TokenType.CONTROL, TokenType.CONTROL,
               TokenType.CONTROL, TokenType.CONTROL, TokenType.USER_DEFINED, TokenType.USER_DEFINED]
TOKENS = SPECIALS + ["<0x%02X>" % i for i in range(256)]
TOKEN_TYPES = TOKEN_TYPES + [TokenType.BYTE] * 256
N_VOCAB = len(TOKENS)
ID_A = len(SPECIALS) + 0x41      # the byte token 'A' -- the model's answer token
ID_THINK = SPECIALS.index("<think>")


def write_model(path, template):
    e0 = np.zeros(N_EMBD, np.float32); e0[0] = 1.0
    e1 = np.zeros(N_EMBD, np.float32); e1[1] = 1.0
    w = GGUFWriter(path, "llama")
    w.add_name("tiny-think")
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
    w.add_eos_token_id(4)  # <|im_end|>
    w.add_unk_token_id(0)
    w.add_chat_template(template)

    # Every token's embedding is e0, except the two tokens after which T must follow: <think>, </think> and T
    # itself. Output weight rows: <think> scores e0, T scores e1, every other row is zero. With all attention
    # and FFN weights zero the hidden state at each step is the current token's embedding, so the greedy token
    # after any prompt token is <think> (or T after <think>/</think>/T): think once, then 'A' forever.
    emb = np.tile(e0, (N_VOCAB, 1))
    for tid in (ID_THINK, SPECIALS.index("</think>"), ID_A):
        emb[tid] = e1
    w.add_tensor("token_embd.weight", emb)
    w.add_tensor("output_norm.weight", np.ones(N_EMBD, np.float32))
    outw = np.zeros((N_VOCAB, N_EMBD), np.float32)
    outw[ID_THINK] = e0
    outw[ID_A] = e1
    w.add_tensor("output.weight", outw)

    def zeros(*shape):
        return np.zeros(shape, np.float32)

    for i in range(N_LAYER):
        w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(N_EMBD, np.float32))
        w.add_tensor(f"blk.{i}.attn_q.weight", zeros(N_EMBD, N_EMBD))
        w.add_tensor(f"blk.{i}.attn_k.weight", zeros(N_ROT * N_HEAD_KV, N_EMBD))
        w.add_tensor(f"blk.{i}.attn_v.weight", zeros(N_ROT * N_HEAD_KV, N_EMBD))
        w.add_tensor(f"blk.{i}.attn_output.weight", zeros(N_EMBD, N_EMBD))
        w.add_tensor(f"blk.{i}.ffn_norm.weight", np.ones(N_EMBD, np.float32))
        w.add_tensor(f"blk.{i}.ffn_gate.weight", zeros(N_FF, N_EMBD))
        w.add_tensor(f"blk.{i}.ffn_up.weight", zeros(N_FF, N_EMBD))
        w.add_tensor(f"blk.{i}.ffn_down.weight", zeros(N_EMBD, N_FF))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


# --- server -----------------------------------------------------------------------------------------
class Server:
    def __init__(self, binary, model, mode="serve", extra=(), port_marker="1bit serve: ready on http://127.0.0.1:"):
        if mode == "serve":
            cmd = [binary, "serve", "-m", model, "--device", "cpu", "--port", "0", "--host", "127.0.0.1"]
        else:
            cmd = [binary, "llama-serve", "--model", model, "--ngl", "0", "--ctx", "512",
                   "--port", "0", "--alias", "tiny-think"]
        cmd += list(extra)
        log_fd, self.log_path = tempfile.mkstemp(prefix="reasoning-budget-", suffix=".log")
        self.log = os.fdopen(log_fd, "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, text=True)
        self.port = None
        # serve prints "1bit serve: ready on http://127.0.0.1:PORT" once the embedded llama-server answers; its own
        # "listening on http://127.0.0.1:PORT" line comes first on a different (internal) port, so match serve's line.
        marker = port_marker if mode == "serve" else "listening on http://127.0.0.1:"
        # Event wait (the server's own ready line) with a generous deadline: a loaded CI runner can take much
        # longer than a quiet box to start the embedded server; this is never a fixed sleep.
        deadline = time.time() + 600
        while time.time() < deadline:
            if self.proc.poll() is not None:
                break
            try:
                with open(self.log_path) as f:
                    text = f.read()
            except OSError:
                text = ""
            for line in text.splitlines():
                if marker in line:
                    tail = line.split(marker, 1)[1]
                    try:
                        self.port = int(tail.split()[0].split(":")[-1])
                    except ValueError:
                        self.port = None  # not the ready line's numeric port (e.g. a log line mentioning the marker)
                    break
            if self.port is not None:
                break
            time.sleep(0.1)
        if self.port is None:
            with open(self.log_path) as f:
                tail = "\n".join(f.read().splitlines()[-8:])
            self.stop()
            raise SystemExit("server never printed its port; log tail: " + tail)

    def alive(self):
        return self.proc.poll() is None

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=8)
        if not self.log.closed:
            self.log.close()
        with contextlib.suppress(OSError):
            os.unlink(self.log_path)

    def post(self, path, body, timeout=120):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")

    def chat(self, body):
        status, raw = self.post("/v1/chat/completions", body)
        try:
            return status, json.loads(raw)
        except ValueError:
            return status, raw


SERVERS = []


def start(*a, **k):
    s = Server(*a, **k)
    SERVERS.append(s)
    return s


def stop_all():
    for s in SERVERS:
        s.stop()
    SERVERS.clear()


def msg_of(status, body):
    if isinstance(body, dict):
        return body.get("choices", [{}])[0].get("message", {})
    return {}


def error_message(raw):
    try:
        parsed = json.loads(raw)
    except ValueError:
        return ""  # not JSON: the status check carries the verdict
    if isinstance(parsed, dict):
        return parsed.get("error", {}).get("message", "")
    return ""


def main(argv):
    binary = argv[1] if len(argv) > 1 else "build/1bit"
    if not os.path.exists(binary):
        raise SystemExit(f"no {binary}: pass the path to the built 1bit")
    with open(os.path.join(HERE, "data", "templates", "qwen3_flm.json")) as f:
        template = json.load(f)["template"]
    scratch = tempfile.mkdtemp(prefix="reasoning-budget-")
    model = os.path.join(scratch, "tiny-think.gguf")
    try:
        write_model(model, template)
        base = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "temperature": 0}

        # ---- 1. default .gguf route (`1bit serve`, embedded llama-server) honours the request field --------------
        srv = start(binary, model, "serve")
        try:
            st, b = srv.chat(base)
            m = msg_of(st, b)
            check(st == 200, "default route: a plain chat answers 200", f"status {st} body {b!r}")
            check((m.get("reasoning_content") or "") == "A" * 19 and (m.get("content") or "") == "",
                  "default route: no budget -> the whole reply stays in reasoning_content (no close, no content)",
                  f"reasoning {m.get('reasoning_content')!r} content {m.get('content')!r}")

            st, b = srv.chat(dict(base, reasoning_budget_tokens=8))
            m = msg_of(st, b)
            r, c = m.get("reasoning_content") or "", m.get("content") or ""
            check(st == 200 and r == "A" * 8 and c == "A" * 10,
                  "default route: reasoning_budget_tokens 8 closes the think block at 8 tokens and the answer follows",
                  f"status {st} reasoning {r!r} content {c!r}")
            check("<think>" not in c and "</think>" not in c and "</think>" not in r,
                  "default route: the forced closing tag is not leaked into reasoning_content or content",
                  f"reasoning {r!r} content {c!r}")

            st, b = srv.chat(dict(base, max_tokens=10, reasoning_budget_tokens=0))
            m = msg_of(st, b)
            check(st == 200 and not (m.get("reasoning_content") or "") and (m.get("content") or "").startswith("A"),
                  "default route: reasoning_budget_tokens 0 closes immediately (no reasoning_content, content follows)",
                  f"status {st} message {m!r}")

            # ---- 2. the 400 refusal text on a route without the hook (raw completions) -------------------------
            st, raw = srv.post("/v1/completions", {"model": "x", "prompt": "hi", "max_tokens": 5,
                                                   "reasoning_budget_tokens": 8})
            err = error_message(raw)
            want = ("reasoning_budget_tokens is only supported on /v1/chat/completions on this route "
                    "(a raw completion has no chat template or think block to budget)")
            check(st == 400 and err == want,
                  "raw /v1/completions refuses a budget with the 400 sentence naming the field", f"status {st} body {raw!r}")

            st, raw = srv.post("/completion", {"prompt": "hi", "n_predict": 5, "reasoning_budget_tokens": 8})
            err = error_message(raw)
            check(st == 400 and err == want,
                  "/completion refuses a budget with the same 400 sentence", f"status {st} body {raw!r}")

            st, raw = srv.post("/v1/completions", {"model": "x", "prompt": "hi", "max_tokens": 5,
                                                   "thinking_budget_tokens": 8})
            err = error_message(raw)
            check(st == 400 and err == "thinking_budget_tokens" + want[len("reasoning_budget_tokens"):],
                  "raw completion refusal names the alias spelling when the caller used thinking_budget_tokens",
                  f"status {st} body {raw!r}")

            st, raw = srv.post("/v1/completions", {"model": "x", "prompt": "hi", "max_tokens": 5,
                                                   "reasoning_budget_tokens": "eight"})
            check(st == 400 and "must be an integer" in raw,
                  "a non-integer reasoning_budget_tokens is a 400 (not ignored)", f"status {st} body {raw!r}")

            st, raw = srv.post("/v1/completions", {"model": "x", "prompt": "hi", "max_tokens": 5,
                                                   "reasoning_budget_tokens": -1})
            check(st == 200, "an unrestricted budget (-1) on a raw completion is neutral, not refused",
                  f"status {st} body {raw[:120]!r}")
        finally:
            stop_all()

        # ---- 3 + 4. `--reasoning-budget` CLI default, and the request field overrides it -----------------------
        srv = start(binary, model, "serve", extra=["--reasoning-budget", "6"])
        try:
            st, b = srv.chat(dict(base, max_tokens=24))
            m = msg_of(st, b)
            r, c = m.get("reasoning_content") or "", m.get("content") or ""
            check(st == 200 and r == "A" * 6 and c == "A" * 16,
                  "CLI default: --reasoning-budget 6 applies when the request carries no field",
                  f"status {st} reasoning {r!r} content {c!r}")

            st, b = srv.chat(dict(base, max_tokens=24, reasoning_budget_tokens=10))
            m = msg_of(st, b)
            r, c = m.get("reasoning_content") or "", m.get("content") or ""
            check(st == 200 and r == "A" * 10 and c == "A" * 12,
                  "request field overrides the CLI default: --reasoning-budget 6 + request 10 -> 10",
                  f"status {st} reasoning {r!r} content {c!r}")

            st, b = srv.chat(dict(base, max_tokens=24, reasoning_budget_tokens=2))
            m = msg_of(st, b)
            r, c = m.get("reasoning_content") or "", m.get("content") or ""
            check(st == 200 and r == "A" * 2 and c == "A" * 20,
                  "request field overrides the CLI default downward: 6 + request 2 -> 2",
                  f"status {st} reasoning {r!r} content {c!r}")

            st, b = srv.chat(dict(base, max_tokens=24, reasoning_budget_tokens=0))
            m = msg_of(st, b)
            r, c = m.get("reasoning_content") or "", m.get("content") or ""
            check(st == 200 and r == "" and c == "A" * 22,
                  "request field 0 overrides the CLI default: no reasoning_content",
                  f"status {st} reasoning {r!r} content {c!r}")

            st, b = srv.chat(dict(base, max_tokens=24, reasoning_budget_tokens=-1))
            m = msg_of(st, b)
            r = m.get("reasoning_content") or ""
            check(st == 200 and r == "A" * 6,
                  "request -1 means 'use the server default' (llama-server's rule): CLI 6 still applies",
                  f"status {st} reasoning {r!r}")

            # the CLI default cannot apply to a raw completion either: refused with the same 400 sentence
            st, raw = srv.post("/v1/completions", {"model": "x", "prompt": "hi", "max_tokens": 5})
            err = error_message(raw)
            check(st == 400 and err == want,
                  "CLI default: a raw /v1/completions with no field is refused with the same 400 (the default "
                  "cannot apply there)", f"status {st} body {raw!r}")
            st, raw = srv.post("/completion", {"prompt": "hi", "n_predict": 5})
            err = error_message(raw)
            check(st == 400 and err == want,
                  "CLI default: a raw /completion with no field is refused with the same 400",
                  f"status {st} body {raw!r}")
        finally:
            stop_all()

        # ---- 3 + 4 on the in-process `1bit llama-serve` route too --------------------------------------------
        ls = start(binary, model, "llama-serve", extra=["--reasoning-budget", "5"])
        try:
            st, b = ls.chat(dict(base, max_tokens=20))
            m = msg_of(st, b)
            r, c = m.get("reasoning_content") or "", m.get("content") or ""
            check(st == 200 and r == "A" * 5 and c == "A" * 13,
                  "llama-serve --reasoning-budget 5 applies when the request carries no field",
                  f"status {st} reasoning {r!r} content {c!r}")
            st, b = ls.chat(dict(base, max_tokens=20, reasoning_budget_tokens=8))
            m = msg_of(st, b)
            r = m.get("reasoning_content") or ""
            check(st == 200 and r == "A" * 8,
                  "llama-serve: request 8 overrides --reasoning-budget 5",
                  f"status {st} reasoning {r!r}")

            st, b = ls.chat(dict(base, max_tokens=20, reasoning_budget_tokens=-1))
            m = msg_of(st, b)
            r, c = m.get("reasoning_content") or "", m.get("content") or ""
            check(st == 200 and r == "A" * 5 and c == "A" * 13,
                  "llama-serve: request -1 means 'use the server default' (--reasoning-budget 5 still applies)",
                  f"status {st} reasoning {r!r} content {c!r}")

            st, raw = ls.post("/v1/completions", {"model": "tiny-think", "prompt": "hi", "max_tokens": 5,
                                                  "reasoning_budget_tokens": 8})
            err = error_message(raw)
            check(st == 400 and err == want,
                  "llama-serve raw /v1/completions refuses a budget with the same 400 sentence",
                  f"status {st} body {raw!r}")
            st, raw = ls.post("/v1/completions", {"model": "tiny-think", "prompt": "hi", "max_tokens": 5})
            err = error_message(raw)
            check(st == 400 and err == want,
                  "llama-serve --reasoning-budget 5 refuses a raw /v1/completions with no field with the same 400",
                  f"status {st} body {raw!r}")
        finally:
            stop_all()
    finally:
        stop_all()
        shutil.rmtree(scratch, ignore_errors=True)

    if FAIL:
        print(f"reasoning_budget_e2e_test: {len(FAIL)} FAILED")
        return 1
    print("reasoning_budget_e2e_test: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
