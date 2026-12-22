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
# engine#3848 MoE streaming row: `1bit serve --device hrx --moe-slots N -m MODEL` runs the fork's
# routed-expert streamer in the embedded llama-server and answers greedy prompts exactly like the
# same-build --llama-child. Needs a real MoE GGUF and an HRX device: ONEBIT_MOE_STREAM_TEST_MODEL
# (and optional ONEBIT_MOE_STREAM_TEST_SLOTS, default 1024); skips (77) otherwise.
import contextlib, json, os, signal, socket, subprocess, sys, tempfile, time, urllib.request

MODEL = os.environ.get("ONEBIT_MOE_STREAM_TEST_MODEL", "")
SLOTS = os.environ.get("ONEBIT_MOE_STREAM_TEST_SLOTS", "1024")
if not MODEL or not os.path.isfile(MODEL):
    print("skip: set ONEBIT_MOE_STREAM_TEST_MODEL to a real MoE GGUF (HRX device needed)")
    sys.exit(77)


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


class Serve:
    def __init__(self, binary, extra, log_path):
        self.port = free_port(); self.log_path = log_path; self.log = open(log_path, "w")
        cmd = [binary, "serve", "-m", MODEL, "--device", "hrx", "--moe-slots", SLOTS, "--ctx-size", "512",
               "--no-loom", "--placement-report", "--host", "127.0.0.1", "--port", str(self.port)] + extra
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        self.ready = self._wait()

    def _wait(self, timeout=300):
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
    with urllib.request.urlopen(req, timeout=240) as f:
        j = json.loads(f.read())
    ch = j["choices"][0]; m = ch.get("message") or {}
    return m.get("content", ""), m.get("reasoning_content", ""), ch.get("finish_reason")


def main(argv):
    binary, child = argv[1], argv[2]
    scratch = tempfile.mkdtemp(prefix="embed-moe-stream-")
    fail = []
    def check(ok, what, why=""):
        print(("ok   " if ok else "FAIL ") + what + ("" if ok else "  -- " + str(why)))
        if not ok: fail.append(what)
    prompts = ("What is 2+2? Answer with one word.", "Name the capital of France in one word.")
    # One model at a time: a 17.7 GB MoE + slots in two processes would double the footprint for no reason.
    emb = Serve(binary, [], os.path.join(scratch, "embed.log"))
    try:
        er = emb.ready
        ereps = [chat(emb.port, p) for p in prompts] if er else []
        elog = emb.log_text()
    finally:
        rc_e = emb.stop()
    ref = Serve(binary, ["--llama-child", "--llama-server", child], os.path.join(scratch, "child.log"))
    try:
        rr = ref.ready
        rreps = [chat(ref.port, p) for p in prompts] if rr else []
        rlog = ref.log_text()
    finally:
        rc_c = ref.stop()
    check(er and rr, "embedded + same-build child with --moe-slots become ready", f"{er}/{rr}")
    if er and rr:
        for prompt, e, c in zip(prompts, ereps, rreps):
            check(e == c and bool(e[0] or e[1]), f"prompt {prompt!r}: embedded equals same-build child", f"{e!r} vs {c!r}")
        check("embedded in this process" in elog, "--moe-slots route is embedded")
        check("on the llama-server child" not in elog, "--moe-slots did not fall back to the child")
        check("HRX strict placement is off" in elog and "HRX strict placement is off" in rlog,
              "opt-in --moe-slots turns default strict placement off on both arms", f"embedded={elog[-400:]!r} child={rlog[-400:]!r}")
        # The fork's LLAMA_LOG_INFO is filtered by llama-server's logger even at -lv 4; the
        # placement report (--placement-report) shows the streamer's 48 CPU CUSTOM remap ops
        # (one per MoE layer) in the graph instead, which only exists when the streamer is active.
        check("placement_observer: placement:" in elog and "CUSTOM x " in elog and
              "placement_observer: placement:" in rlog and "CUSTOM x " in rlog,
              "the routed-expert streamer graph is active on both arms (CUSTOM ops in placement report)",
              f"embedded={elog[-600:]!r} child={rlog[-600:]!r}")
        check("expert streaming disabled" not in elog and "expert streaming disabled" not in rlog,
              "the streamer did not disable itself on either arm")
    # --moe-slots is HRX-only: the streamer is not built for the CPU route.
    r = subprocess.run([binary, "serve", "-m", MODEL, "--device", "cpu", "--moe-slots", SLOTS, "--no-loom",
                        "--port", str(free_port())], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       timeout=120)
    check(0 < r.returncode < 128 and "works with --device hrx" in r.stdout,
          "--moe-slots with --device cpu is refused by name", f"rc={r.returncode} out={r.stdout[-300:]!r}")
    check(rc_e == 0 and rc_c == 0, "both serve processes exit 0", f"{rc_e}/{rc_c}")
    if fail:
        print(f"{len(fail)} FAILED"); return 1
    print("all embed_moe_stream arms passed"); return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
