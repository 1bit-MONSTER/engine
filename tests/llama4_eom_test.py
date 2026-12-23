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
"""Llama 4's <|eom|> (official tokenizer id 200007) ends generation on the in-process GGUF route.

Official source: meta-llama/llama-models@0e0b8c519242d5833d8c11bffc1232b77ad7f301
models/llama4/tokenizer.py (sha256 606f0473...) puts <|eom|> at 200007 and lists stop_tokens =
[<|end_of_text|> 200001, <|eom|> 200007, <|eot|> 200008] (tokenizer.model sha256 d0bdbaf5...,
200,000 BPE ranks + 2,048 reserved specials = 202,048).  The fixture tests/data/source_vectors/llama4/
stop_tokens.json records those exact ids.  llama.cpp EOG auto-detect already covers <|eot|> 200008 and
<|end_of_text|> 200001, but looks for <|eom_id|> and misses <|eom|> 200007 (the GGUF carries eos=200008
and no eot/eom keys).  serve must treat the vocabulary's <|eom|> spelling as end-of-generation.

The synthetic GGUF puts the official tokens at those ids (vocab 200,009) and makes <|eom|> the greedy
argmax; base answers finish_reason "length" after n_predict, the fix answers stop with 0 completion tokens.
No device, no weights on disk: a ~13 MB fixture is written under a temp dir at test time.

usage: tests/llama4_eom_test.py path/to/1bit
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "data", "source_vectors", "llama4", "stop_tokens.json")
try:
    import numpy as np
except ImportError:
    print("skip: numpy is not installed")
    sys.exit(77)
try:
    from gguf import GGUFWriter, TokenType
except ImportError:
    sys.path.insert(0, os.path.join(HERE, os.pardir, "third_party", "llama.cpp", "gguf-py"))
    try:
        from gguf import GGUFWriter, TokenType
    except ImportError:
        print("skip: no gguf module and no third_party/llama.cpp/gguf-py")
        sys.exit(77)

FAIL = []


def check(ok, what, why=""):
    if ok:
        print("ok  ", what)
        return
    FAIL.append(what)
    print("FAIL", what, ("  -- " + why) if why else "")


N_VOCAB = 200009          # ids 0 .. 200008: includes the official 200007 <|eom|> and 200008 <|eot|>
N_EMBD = 8
N_HEAD = 1
N_HEAD_KV = 1
N_FF = 16
N_ROT = 8
N_LAYER = 1


def write_model(path, fixture):
    by_id = {int(t["id"]): t["text"] for t in fixture["tokens"]}
    eom = int(fixture["stop_tokens"]["eom"])
    bos = int(fixture["stop_tokens"]["end_of_text"]) - 1  # 200000 <|begin_of_text|>
    eot = int(fixture["stop_tokens"]["eot"])
    tokens = ["<unk>", "<s>", "</s>"] + ["<0x%02X>" % i for i in range(256)]
    tokens += ["<|filler_%d|>" % i for i in range(len(tokens), N_VOCAB)]
    types = [TokenType.UNKNOWN, TokenType.CONTROL, TokenType.CONTROL] + [TokenType.BYTE] * 256
    types += [TokenType.NORMAL] * (N_VOCAB - len(types))
    for tid, text in by_id.items():
        tokens[tid] = text
        types[tid] = TokenType.CONTROL
    assert tokens[eom] == "<|eom|>" and tokens[eot] == "<|eot|>" and tokens[bos] == "<|begin_of_text|>"
    w = GGUFWriter(path, "llama")
    w.add_name("llama4-eom-tiny")
    w.add_context_length(512)
    w.add_embedding_length(N_EMBD)
    w.add_block_count(N_LAYER)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_dimension_count(N_ROT)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_scores([0.0] * N_VOCAB)
    w.add_bos_token_id(bos)
    w.add_eos_token_id(eot)
    w.add_unk_token_id(0)
    # A deterministic model whose greedy argmax is <|eom|>: token rows are ones, attention/FFN are zero,
    # final RMSNorm keeps ones, and only the <|eom|> output row is non-zero (row sum 10 * N_EMBD).
    w.add_tensor("token_embd.weight", np.ones((N_VOCAB, N_EMBD), np.float32))
    w.add_tensor("output_norm.weight", np.ones(N_EMBD, np.float32))
    out = np.zeros((N_VOCAB, N_EMBD), np.float32)
    out[eom, :] = 10.0
    w.add_tensor("output.weight", out)
    for i in range(N_LAYER):
        w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(N_EMBD, np.float32))
        w.add_tensor(f"blk.{i}.attn_q.weight", np.zeros((N_EMBD, N_EMBD), np.float32))
        w.add_tensor(f"blk.{i}.attn_k.weight", np.zeros((N_ROT * N_HEAD_KV, N_EMBD), np.float32))
        w.add_tensor(f"blk.{i}.attn_v.weight", np.zeros((N_ROT * N_HEAD_KV, N_EMBD), np.float32))
        w.add_tensor(f"blk.{i}.attn_output.weight", np.zeros((N_EMBD, N_EMBD), np.float32))
        w.add_tensor(f"blk.{i}.ffn_norm.weight", np.ones(N_EMBD, np.float32))
        w.add_tensor(f"blk.{i}.ffn_gate.weight", np.zeros((N_FF, N_EMBD), np.float32))
        w.add_tensor(f"blk.{i}.ffn_up.weight", np.zeros((N_FF, N_EMBD), np.float32))
        w.add_tensor(f"blk.{i}.ffn_down.weight", np.zeros((N_EMBD, N_FF), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


class Server:
    def __init__(self, binary, model, alias, serve=False):
        if serve:
            # prod default route: `1bit serve` on CPU (embedded llama-server when built with it)
            self.proc = subprocess.Popen(
                [binary, "serve", "-m", model, "--device", "cpu", "--port", "0", "--alias", alias],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            self.port = None
            deadline = time.time() + 180
            seen = []
            while time.time() < deadline:
                line = self.proc.stdout.readline()
                if line == "":
                    break
                seen.append(line.rstrip())
                if "ready on http://" in line:
                    self.port = int(line.rsplit(":", 1)[1].split()[0])
                    break
            if self.port is None:
                self.stop()
                raise SystemExit("1bit serve never printed a ready port: " + " | ".join(seen[-8:]))
            return
        self.proc = subprocess.Popen(
            [binary, "llama-serve", "--model", model, "--ngl", "0", "--ctx", "512", "--port", "0", "--alias", alias],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.port = None
        deadline = time.time() + 180
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if line == "":
                break
            if "listening on http://" in line:
                self.port = int(line.rsplit(":", 1)[1].split()[0])
                break
        if self.port is None:
            self.stop()
            raise SystemExit("1bit llama-serve never printed a port")

    def request(self, path, body):
        payload = json.dumps(body).encode()
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=180)
        try:
            sock.sendall((f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                          f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n").encode() + payload)
            chunks = []
            while True:
                got = sock.recv(65536)
                if not got:
                    break
                chunks.append(got)
        finally:
            sock.close()
        raw = b"".join(chunks)
        head, _, rest = raw.partition(b"\r\n\r\n")
        status = int(head.split(b" ", 2)[1]) if head else 0
        return status, json.loads(rest) if rest else {}

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def main(argv):
    binary = argv[1] if len(argv) > 1 else "build/1bit"
    if not os.path.exists(binary):
        raise SystemExit(f"no {binary}: pass the path to the built 1bit")
    with open(FIXTURE, encoding="utf-8") as f:
        fixture = json.load(f)
    stops = fixture["stop_tokens"]
    check(stops == {"end_of_text": 200001, "eom": 200007, "eot": 200008},
          "fixture pins the official llama4 stop token ids (200001, 200007, 200008)")
    check(any(int(t["id"]) == 200007 and t["text"] == "<|eom|>" for t in fixture["tokens"]),
          "fixture names 200007 as <|eom|>")
    scratch = tempfile.mkdtemp(prefix="llama4-eom-")
    try:
        model = os.path.join(scratch, "llama4-eom-tiny.gguf")
        write_model(model, fixture)
        for serve in (False, True):
            label = "1bit serve" if serve else "1bit llama-serve"
            server = Server(binary, model, "llama4-eom-tiny", serve=serve)
            try:
                status, body = server.request("/completion", {"prompt": "hi", "n_predict": 4, "temperature": 0})
            finally:
                server.stop()
            check(status == 200, f"{label}: /completion answers 200", f"status {status} body {body}")
            check(body.get("stop") is True,
                  f"{label}: the greedy <|eom|> (200007) token ends generation (stop=true)",
                  f"body {body}")
            check(body.get("tokens_predicted", 0) <= 1,
                  f"{label}: no tokens are generated past the <|eom|> stop",
                  f"body {body}")
            check(body.get("content") == "",
                  f"{label}: the <|eom|> token is not returned as content",
                  f"body {body}")
        # The llama-server child route gets the same metadata override on its argv (a llama.cpp
        # --override-kv pair). --print-backend exposes that argv without starting a child.
        proc = subprocess.run([binary, "serve", "-m", model, "--device", "cpu", "--print-backend"],
                              capture_output=True, text=True, timeout=120)
        plan = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
        argv = plan.get("argv") or []
        pair = ["--override-kv", "tokenizer.ggml.eom_token_id=int:200007"]
        check(proc.returncode == 0 and any(argv[i:i + 2] == pair for i in range(len(argv) - 1)),
              "llama-server child argv carries the <|eom|> 200007 eom override",
              f"rc {proc.returncode} argv {argv} stderr {proc.stderr[-300:]}")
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
