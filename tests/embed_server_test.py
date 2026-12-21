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
# Copyright 2026 The 1bit Authors
#
#
#
"""engine#3848 PR 0: `1bit serve --device cpu` runs the fork's llama-server inside this process and
answers like the same-build child (no llama-server child process).

Bars from cl-strixguide's PR0 review (comment 7890620462):
  * 3 greedy prompts with non-empty content, streamed and not, equal to the same-build child
    (`1bit serve --llama-child --llama-server <same-build llama-server>`);
  * after stop/join no embedded server thread is left (`server_tid=... gone=1`), and serve exits 0.

usage: tests/embed_server_test.py path/to/1bit path/to/llama-server
"""
import concurrent.futures
import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import numpy as np
except ImportError:
    print("skip: numpy is not installed")
    sys.exit(77)
try:
    from gguf import GGUFWriter, GGUFType, TokenType
except ImportError:
    sys.path.insert(0, os.path.join(HERE, os.pardir, "third_party", "llama.cpp", "gguf-py"))
    try:
        from gguf import GGUFWriter, GGUFType, TokenType
    except ImportError:
        print("skip: no gguf module and no third_party/llama.cpp/gguf-py")
        sys.exit(77)


def write_model(path, seed=7, pooling=None):
    """Tiny seeded GGUF (original byte-token vocab so SPM tokenization works) whose output logits are
    engineered to pick printable-ASCII byte tokens: greedy output is always valid UTF-8, so both the
    non-streamed and SSE arms have non-empty content to compare."""
    tokens = ["<unk>", "<s>", "</s>"] + ["<0x%02X>" % i for i in range(256)]
    types = [TokenType.UNKNOWN, TokenType.CONTROL, TokenType.CONTROL] + [TokenType.BYTE] * 256
    n_vocab = len(tokens)
    w = GGUFWriter(path, "llama")
    w.add_name("tiny-embed")
    w.add_context_length(512)
    w.add_embedding_length(64)
    w.add_block_count(2)
    w.add_feed_forward_length(128)
    w.add_head_count(4)
    w.add_head_count_kv(4)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_dimension_count(16)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_scores([0.0] * n_vocab)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_chat_template("{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:")
    if pooling is not None:
        w.add_uint32("llama.pooling_type", pooling)
    emb = np.zeros((n_vocab, 64), np.float32)
    emb[:, 0] = 1.0
    out = np.zeros((n_vocab, 64), np.float32)
    for c in range(32, 127):       # printable ASCII byte tokens: id 3 + byte value
        out[3 + c, 0] = 10.0
    z = np.zeros((64, 64), np.float32)
    zff = np.zeros((128, 64), np.float32)
    zff2 = np.zeros((64, 128), np.float32)
    w.add_tensor("token_embd.weight", emb)
    w.add_tensor("output_norm.weight", np.ones(64, np.float32))
    w.add_tensor("output.weight", out)
    for i in range(2):
        w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(64, np.float32))
        w.add_tensor(f"blk.{i}.attn_q.weight", z)
        w.add_tensor(f"blk.{i}.attn_k.weight", z)
        w.add_tensor(f"blk.{i}.attn_v.weight", z)
        w.add_tensor(f"blk.{i}.attn_output.weight", z)
        w.add_tensor(f"blk.{i}.ffn_norm.weight", np.ones(64, np.float32))
        w.add_tensor(f"blk.{i}.ffn_gate.weight", zff)
        w.add_tensor(f"blk.{i}.ffn_up.weight", zff)
        w.add_tensor(f"blk.{i}.ffn_down.weight", zff2)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_lora(path, n_vocab, rank=4):
    """Tiny LoRA adapter GGUF for write_model(): one pair on output.weight that boosts the 'Z' token so the
    adapted model's greedy answer differs from the base model."""
    w = GGUFWriter(path, "llama")
    w.add_type(GGUFType.ADAPTER)
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", 2.0)
    a = np.zeros((rank, 64), np.float32)
    a[0, :] = 1.0
    b = np.zeros((n_vocab, rank), np.float32)
    b[3 + ord("Z"), 0] = 10.0
    w.add_tensor("output.weight.lora_a", a)
    w.add_tensor("output.weight.lora_b", b)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


FAIL = []


def check(ok, what, why=""):
    if ok:
        print("ok  ", what)
        return
    FAIL.append(what)
    print("FAIL", what, ("  -- " + why) if why else "")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def post(port, path, body=None, timeout=180):
    payload = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=payload,
                                 headers={"Content-Type": "application/json"} if body is not None else {})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return f.status, f.headers.get("Content-Type", ""), f.read()


def wait_health(port, proc, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            return False
        # not listening yet (connection refused) while the server starts or loads the model
        with contextlib.suppress(Exception):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as f:
                if f.status == 200:
                    return True
        time.sleep(0.1)
    return False


class Serve:
    def __init__(self, binary, model, extra, log_path):
        self.port = free_port()
        self.log_path = log_path
        self.log = open(log_path, "w")
        cmd = [binary, "serve", "-m", model, "--device", "cpu", "--no-loom",
               "--host", "127.0.0.1", "--port", str(self.port)] + extra
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        self.ready = wait_health(self.port, self.proc)

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                rc = self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                rc = self.proc.wait()
        else:
            rc = self.proc.returncode
        self.log.close()
        return rc

    def log_text(self):
        try:
            with open(self.log_path, encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return ""


def chat(port, prompt, stream):
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 16, "temperature": 0.0, "top_k": 1, "seed": 1234,
        "ignore_eos": True, "cache_prompt": False, "stream": stream,
    }
    status, ctype, raw = post(port, "/v1/chat/completions", body)
    if not stream:
        j = json.loads(raw)
        ch = j["choices"][0]
        msg = ch.get("message") or {}
        return status, msg.get("content", ""), msg.get("reasoning_content", ""), ch.get("finish_reason")
    # SSE: accumulate delta.content and delta.reasoning_content
    content, reasoning, finish = "", "", None
    for line in raw.decode("utf-8", "replace").splitlines():
        if not line.startswith("data: "):
            continue
        data = line[len("data: "):].strip()
        if data == "[DONE]":
            break
        ev = json.loads(data)
        ch = (ev.get("choices") or [{}])[0]
        d = ch.get("delta") or {}
        content += d.get("content") or ""
        reasoning += d.get("reasoning_content") or ""
        if ch.get("finish_reason") is not None:
            finish = ch.get("finish_reason")
    return status, content, reasoning, finish


def main(argv):
    if len(argv) < 3:
        raise SystemExit("usage: embed_server_test.py path/to/1bit path/to/llama-server")
    binary, child = argv[1], argv[2]
    if not os.path.exists(binary) or not os.path.exists(child):
        print("skip: 1bit or same-build llama-server binary missing")
        return 77
    scratch = tempfile.mkdtemp(prefix="embed-server-")
    model = os.path.join(scratch, "tiny-inproc.gguf")
    write_model(model)
    # engine#3848 RAG single-role row: one role per process; two role flags must be refused by name, not silently
    # keep the last one (--embedding + --reranking / --systemone).
    for combo in (["--embedding", "--reranking"], ["--reranking", "--systemone"], ["--systemone", "--embedding"]):
        r = subprocess.run([binary, "serve", "-m", model, "--device", "cpu", *combo, "--port", "0"],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
        check(r.returncode != 0 and "only one role per process" in r.stdout,
              f"role combination {' '.join(combo)} is refused by name", r.stdout[-300:])
    # engine#3848 parallel row / outside review: --mem-check on the embedded route is priced from its real
    # argv (-np N), so it must match the same-build child's estimate at the same slot count.
    mc_cmd = [binary, "serve", "-m", model, "--device", "cpu", "--no-loom", "--parallel", "8", "--mem-check"]
    mc_emb = subprocess.run(mc_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
    mc_child = subprocess.run(mc_cmd + ["--llama-child"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=30)
    def mem_price(out):
        # The line ends with ", free <X> GiB (MemAvailable <Y> GiB)"; that reading moves between the two
        # processes with box memory, so compare only the price itself ("need ... at ..."), not the whole
        # stdout (comparing full output made this row order/timing-sensitive; pin bump #4717 exposed it).
        return [line.split(", free ", 1)[0] for line in out.splitlines()
                if ": fits:" in line or ": does not fit:" in line]
    price_emb, price_child = mem_price(mc_emb.stdout), mem_price(mc_child.stdout)
    check(mc_emb.returncode == 0 and mc_child.returncode == 0 and bool(price_emb) and price_emb == price_child,
          "--mem-check --parallel 8 embedded prices the same as the child",
          f"embedded={price_emb!r} child={price_child!r} emb_rc={mc_emb.returncode} child_rc={mc_child.returncode}")
    emb = Serve(binary, model, [], os.path.join(scratch, "embed.log"))
    ref = Serve(binary, model, ["--llama-child", "--llama-server", child], os.path.join(scratch, "child.log"))
    try:
        check(emb.ready, "embedded 1bit serve becomes ready")
        check(ref.ready, "same-build child 1bit serve becomes ready")
        elog = emb.log_text()
        check("embedded in this process" in elog, "embedded route says it runs in this process",
              [l for l in elog.splitlines() if "1bit serve:" in l][:3])
        check("llama-server child" not in elog or "embedded in this process" in elog,
              "embedded route did not fall back to the child", elog[:200])
        if emb.ready and ref.ready:
            prompts = ["alpha", "beta gamma", "hello world"]
            for i, prompt in enumerate(prompts, 1):
                se, ce, re_, fe = chat(emb.port, prompt, False)
                sr, cr, rr, fr = chat(ref.port, prompt, False)
                check(se == 200 and sr == 200, f"prompt {i}: both non-stream answers 200", f"{se}/{sr}")
                check(bool(ce), f"prompt {i}: embedded non-stream content is non-empty", repr(ce[:80]))
                check((ce, re_, fe) == (cr, rr, fr), f"prompt {i}: non-stream equals same-build child",
                      f"embedded={ce!r}/{re_!r}/{fe!r} child={cr!r}/{rr!r}/{fr!r}")
                sse, cse, rse, fse = chat(emb.port, prompt, True)
                ssr, csr, rsr, fsr = chat(ref.port, prompt, True)
                check(sse == 200 and ssr == 200, f"prompt {i}: both streamed answers 200", f"{sse}/{ssr}")
                check((cse, rse) == (ce, re_), f"prompt {i}: streamed equals non-stream on embedded",
                      f"stream={cse!r}/{rse!r} nonstream={ce!r}/{re_!r}")
                check((cse, rse) == (csr, rsr), f"prompt {i}: streamed equals same-build child",
                      f"embedded={cse!r}/{rse!r} child={csr!r}/{rsr!r}")
        sidecar = os.path.join(scratch, "ple-sidecar")
        os.mkdir(sidecar)
        emb_ple = Serve(binary, model, ["--ple-sidecar", sidecar], os.path.join(scratch, "embed-ple.log"))
        ref_ple = Serve(binary, model, ["--llama-child", "--llama-server", child, "--ple-sidecar", sidecar],
                        os.path.join(scratch, "child-ple.log"))
        try:
            check(emb_ple.ready and ref_ple.ready, "--ple-sidecar embedded + same-build child become ready",
                  f"{emb_ple.ready}/{ref_ple.ready}")
            if emb_ple.ready and ref_ple.ready:
                e1 = chat(emb_ple.port, "hello world", False)
                c1 = chat(ref_ple.port, "hello world", False)
                check((e1[1], e1[2], e1[3]) == (c1[1], c1[2], c1[3]),
                      "--ple-sidecar embedded equals same-build child",
                      f"embedded={e1[1:]!r} child={c1[1:]!r}")
                plog = emb_ple.log_text()
                check("embedded in this process" in plog, "--ple-sidecar route is embedded")
                check("on the llama-server child: PLE" not in plog, "--ple-sidecar did not fall back to the child")
        finally:
            with contextlib.suppress(Exception):
                emb_ple.stop()
            with contextlib.suppress(Exception):
                ref_ple.stop()
        # engine#3848 RAG single-role row: --embedding and --reranking serve the model itself in the embedded server
        emb_role_model = os.path.join(scratch, "tiny-embedding-role.gguf")
        write_model(emb_role_model, pooling=1)
        # engine#3848 multi-instance RAG row: --embed + --rerank run beside chat in this process
        # (three embedded servers); the admission estimate prices all three from their real argv.
        rag_mc = [binary, "serve", "-m", model, "--device", "cpu", "--no-loom",
                  "--embed", emb_role_model, "--rerank", model, "--mem-check"]
        rag_mc_emb = subprocess.run(rag_mc, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
        rag_mc_child = subprocess.run(rag_mc + ["--llama-child", "--llama-server", child],
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
        rag_price_emb, rag_price_child = mem_price(rag_mc_emb.stdout), mem_price(rag_mc_child.stdout)
        check(rag_mc_emb.returncode == 0 and rag_mc_child.returncode == 0 and bool(rag_price_emb)
              and rag_price_emb == rag_price_child,
              "--mem-check --embed + --rerank embedded prices the same as the child",
              f"embedded={rag_price_emb!r} child={rag_price_child!r} emb_rc={rag_mc_emb.returncode} "
              f"child_rc={rag_mc_child.returncode}")
        check(rag_price_emb and rag_price_emb[0].count(": weights ") == 3,
              "--mem-check --embed + --rerank prices all three servers (chat, embed, rerank)",
              rag_price_emb)
        role_cases = [
            ("embedding", emb_role_model, "/v1/embeddings", {"input": "hello world"}),
            ("reranking", model, "/v1/rerank", {"query": "hello", "documents": ["hello world", "the cat"]}),
        ]
        for role, rmodel, rpath, rbody in role_cases:
            emb_r = Serve(binary, rmodel, ["--" + role], os.path.join(scratch, f"embed-{role}.log"))
            ref_r = Serve(binary, rmodel, ["--llama-child", "--llama-server", child, "--" + role],
                          os.path.join(scratch, f"child-{role}.log"))
            try:
                check(emb_r.ready and ref_r.ready, f"--{role} embedded + same-build child become ready",
                      f"{emb_r.ready}/{ref_r.ready}")
                if emb_r.ready and ref_r.ready:
                    se, _, re = post(emb_r.port, rpath, rbody)
                    sr, _, rr = post(ref_r.port, rpath, rbody)
                    check(se == 200 and sr == 200, f"--{role}: both answers 200", f"{se}/{sr}")
                    try:
                        je, jr = json.loads(re), json.loads(rr)
                    except Exception:
                        je, jr = re, rr
                    check(je == jr, f"--{role} embedded equals same-build child", f"embedded={re[:160]!r} child={rr[:160]!r}")
                    rlog = emb_r.log_text()
                    check("embedded in this process" in rlog, f"--{role} route is embedded")
                    check("on the llama-server child" not in rlog, f"--{role} did not fall back to the child")
            finally:
                with contextlib.suppress(Exception):
                    emb_r.stop()
                with contextlib.suppress(Exception):
                    ref_r.stop()
        # engine#3848 multi-instance RAG row: chat + --embed + --rerank in ONE process, no child.
        rag_emb = Serve(binary, model, ["--embed", emb_role_model, "--rerank", model],
                        os.path.join(scratch, "embed-rag.log"))
        rag_ref = Serve(binary, model, ["--llama-child", "--llama-server", child,
                                        "--embed", emb_role_model, "--rerank", model],
                        os.path.join(scratch, "child-rag.log"))
        try:
            check(rag_emb.ready and rag_ref.ready, "multi-instance RAG embedded + same-build child become ready",
                  f"{rag_emb.ready}/{rag_ref.ready}")
            if rag_emb.ready and rag_ref.ready:
                # One request on each of the three embedded servers at the same time: all are in one process.
                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                    f_chat = pool.submit(chat, rag_emb.port, "hello world", False)
                    f_emb = pool.submit(post, rag_emb.port, "/v1/embeddings", {"input": "hello world"})
                    f_rr = pool.submit(post, rag_emb.port, "/v1/rerank",
                                       {"query": "hello", "documents": ["hello world", "the cat"]})
                    rc_e = f_chat.result()
                    se, _, be = f_emb.result()
                    ke, _, re_ = f_rr.result()
                rc_r = chat(rag_ref.port, "hello world", False)
                check(rc_e[:4] == rc_r[:4], "multi-instance RAG: chat embedded equals same-build child",
                      f"embedded={rc_e!r} child={rc_r!r}")
                sr, _, br = post(rag_ref.port, "/v1/embeddings", {"input": "hello world"})
                check(se == 200 and sr == 200 and json.loads(be) == json.loads(br),
                      "multi-instance RAG: /v1/embeddings embedded equals same-build child",
                      f"status {se}/{sr} body={be[:160]!r}/{br[:160]!r}")
                kr, _, rrk = post(rag_ref.port, "/v1/rerank",
                                  {"query": "hello", "documents": ["hello world", "the cat"]})
                check(ke == 200 and kr == 200 and json.loads(re_) == json.loads(rrk),
                      "multi-instance RAG: /v1/rerank embedded equals same-build child",
                      f"status {ke}/{kr} body={re_[:160]!r}/{rrk[:160]!r}")
                rlog = rag_emb.log_text()
                check(rlog.count("embedded in this process") >= 3,
                      "multi-instance RAG: chat, --embed and --rerank all run embedded",
                      " | ".join(l for l in rlog.splitlines() if "1bit serve:" in l)[:500])
                check("on the llama-server child" not in rlog,
                      "multi-instance RAG: no server fell back to a llama-server child", rlog[:400])
            rag_emb.stop()
            rag_final = rag_emb.log_text()
            check(rag_final.count("embedded llama-server stopped") >= 3,
                  "multi-instance RAG: all three embedded servers stop and join",
                  " | ".join(l for l in rag_final.splitlines() if "embedded llama-server stopped" in l))
            check(rag_final.count("gone=1") >= 3,
                  "multi-instance RAG: every embedded server thread is gone after stop/join",
                  " | ".join(l for l in rag_final.splitlines() if "embedded llama-server stopped" in l))
        finally:
            with contextlib.suppress(Exception):
                rag_emb.stop()
            with contextlib.suppress(Exception):
                rag_ref.stop()
        lora = os.path.join(scratch, "tiny-lora.gguf")
        write_lora(lora, n_vocab=259)
        emb_lora = Serve(binary, model, ["--lora", lora], os.path.join(scratch, "embed-lora.log"))
        ref_lora = Serve(binary, model, ["--llama-child", "--llama-server", child, "--lora", lora],
                         os.path.join(scratch, "child-lora.log"))
        try:
            check(emb_lora.ready and ref_lora.ready, "--lora embedded + same-build child become ready",
                  f"{emb_lora.ready}/{ref_lora.ready}")
            if emb_lora.ready and ref_lora.ready:
                el = chat(emb_lora.port, "hello world", False)
                cl = chat(ref_lora.port, "hello world", False)
                base = chat(emb.port, "hello world", False)
                check((el[1], el[2], el[3]) == (cl[1], cl[2], cl[3]),
                      "--lora embedded equals same-build child", f"embedded={el[1:]!r} child={cl[1:]!r}")
                check((el[1], el[2]) != (base[1], base[2]),
                      "--lora adapter is applied (answer differs from the base model)",
                      f"lora={el[1:3]!r} base={base[1:3]!r}")
                llog = emb_lora.log_text()
                check("embedded in this process" in llog, "--lora route is embedded")
                check("on the llama-server child: --lora" not in llog, "--lora did not fall back to the child")
                check("tensor pair(s) match" in llog, "--lora adapter validation ran before launch")
        finally:
            with contextlib.suppress(Exception):
                emb_lora.stop()
            with contextlib.suppress(Exception):
                ref_lora.stop()
        # engine#3848 parallel row: --parallel N allocates N slots in the embedded server (one process)
        emb_par = Serve(binary, model, ["--parallel", "2"], os.path.join(scratch, "embed-par.log"))
        ref_par = Serve(binary, model, ["--llama-child", "--llama-server", child, "--parallel", "2"],
                        os.path.join(scratch, "child-par.log"))
        try:
            check(emb_par.ready and ref_par.ready, "--parallel 2 embedded + same-build child become ready",
                  f"{emb_par.ready}/{ref_par.ready}")
            if emb_par.ready and ref_par.ready:
                ep = chat(emb_par.port, "hello world", False)
                cp = chat(ref_par.port, "hello world", False)
                check((ep[1], ep[2], ep[3]) == (cp[1], cp[2], cp[3]),
                      "--parallel 2 embedded equals same-build child", f"embedded={ep[1:]!r} child={cp[1:]!r}")
                plog = emb_par.log_text()
                clog = ref_par.log_text()
                check("embedded in this process" in plog, "--parallel 2 route is embedded")
                check("on the llama-server child" not in plog, "--parallel 2 did not fall back to the child")
                check("n_slots = 2" in plog and "n_slots = 2" in clog,
                      "--parallel 2 allocates 2 slots in both", f"embedded={plog[-300:]!r}")
        finally:
            with contextlib.suppress(Exception):
                emb_par.stop()
            with contextlib.suppress(Exception):
                ref_par.stop()
        rc_emb = emb.stop()
        rc_ref = ref.stop()
        check(rc_emb == 0, "embedded 1bit serve exits 0 on SIGTERM", f"rc {rc_emb}")
        check(rc_ref == 0, "child-route 1bit serve exits 0 on SIGTERM", f"rc {rc_ref}")
        final_log = emb.log_text()
        check("embedded llama-server stopped" in final_log, "embedded server stop is logged", final_log[-400:])
        check("gone=1" in final_log, "embedded server thread is gone after stop/join",
              " | ".join(l for l in final_log.splitlines() if "embedded llama-server stopped" in l))
        check("llama-server child" not in final_log,
              "embedded run never started a llama-server child", final_log[:300])
    finally:
        with contextlib.suppress(Exception):
            emb.stop()
        with contextlib.suppress(Exception):
            ref.stop()
        shutil.rmtree(scratch, ignore_errors=True)
    print()
    if FAIL:
        print(f"{len(FAIL)} FAILED")
        return 1
    print("all embed_server arms passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
