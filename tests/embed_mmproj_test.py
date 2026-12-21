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
# engine#3848 --mmproj row: `1bit serve --device cpu --mmproj PROJ -m BASE` runs the fork llama-server
# embedded and answers a text prompt exactly like the same-build child. Needs two real GGUF paths
# (projector models are not synthesised in CI): ONEBIT_MMPROJ_TEST_BASE and ONEBIT_MMPROJ_TEST_MMPROJ;
# skips (77) otherwise.
import contextlib, json, os, signal, socket, subprocess, sys, tempfile, time, urllib.request

BASE = os.environ.get("ONEBIT_MMPROJ_TEST_BASE", "")
MMPROJ = os.environ.get("ONEBIT_MMPROJ_TEST_MMPROJ", "")
if not BASE or not MMPROJ or not os.path.isfile(BASE) or not os.path.isfile(MMPROJ):
    print("skip: set ONEBIT_MMPROJ_TEST_BASE and ONEBIT_MMPROJ_TEST_MMPROJ to real GGUFs")
    sys.exit(77)


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


class Serve:
    def __init__(self, binary, child, extra, log_path):
        self.port = free_port(); self.log_path = log_path; self.log = open(log_path, "w")
        cmd = [binary, "serve", "-m", BASE, "--device", "cpu", "--no-loom", "--ctx-size", "1024",
               "--mmproj", MMPROJ, "--host", "127.0.0.1", "--port", str(self.port)] + extra
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        self.ready = self._wait()

    def _wait(self, timeout=180):
        end = time.time() + timeout
        while time.time() < end:
            if self.proc.poll() is not None:
                return False
            with contextlib.suppress(Exception):
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as f:
                    if f.status == 200:
                        return True
            time.sleep(0.25)
        return False

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                rc = self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill(); rc = self.proc.wait()
        else:
            rc = self.proc.returncode
        self.log.close(); return rc

    def log_text(self):
        try:
            with open(self.log_path, encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return ""


def chat(port, prompt):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 8, "temperature": 0.0,
            "top_k": 1, "seed": 1234, "cache_prompt": False, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as f:
        j = json.loads(f.read())
    ch = j["choices"][0]; m = ch.get("message") or {}
    return m.get("content", ""), m.get("reasoning_content", ""), ch.get("finish_reason")


def main(argv):
    binary, child = argv[1], argv[2]
    scratch = tempfile.mkdtemp(prefix="embed-mmproj-")
    emb = Serve(binary, child, [], os.path.join(scratch, "embed.log"))
    ref = Serve(binary, child, ["--llama-child", "--llama-server", child], os.path.join(scratch, "child.log"))
    fail = []
    def check(ok, what, why=""):
        print(("ok   " if ok else "FAIL ") + what + ("" if ok else "  -- " + str(why)))
        if not ok: fail.append(what)
    try:
        check(emb.ready and ref.ready, "embedded + same-build child with --mmproj become ready", f"{emb.ready}/{ref.ready}")
        if emb.ready and ref.ready:
            for prompt in ("What is 2+2? Answer with one word.", "Name the capital of France in one word."):
                e = chat(emb.port, prompt); c = chat(ref.port, prompt)
                check(e == c and bool(e[0] or e[1]), f"prompt {prompt!r}: embedded equals same-build child", f"{e!r} vs {c!r}")
            log = emb.log_text()
            check("embedded in this process" in log, "--mmproj route is embedded")
            check("on the llama-server child" not in log, "--mmproj did not fall back to the child")
    finally:
        rc_e = emb.stop(); rc_c = ref.stop()
        check(rc_e == 0 and rc_c == 0, "both serve processes exit 0", f"{rc_e}/{rc_c}")
    if fail:
        print(f"{len(fail)} FAILED"); return 1
    print("all embed_mmproj arms passed"); return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
