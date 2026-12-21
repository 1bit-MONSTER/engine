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
import base64, contextlib, json, os, signal, socket, struct, subprocess, sys, tempfile, time, urllib.request, zlib

BASE = os.environ.get("ONEBIT_MMPROJ_TEST_BASE", "")
MMPROJ = os.environ.get("ONEBIT_MMPROJ_TEST_MMPROJ", "")
TEXT_BASE = os.environ.get("ONEBIT_MMPROJ_TEST_TEXT_BASE", "")
if not BASE or not MMPROJ or not os.path.isfile(BASE) or not os.path.isfile(MMPROJ):
    print("skip: set ONEBIT_MMPROJ_TEST_BASE and ONEBIT_MMPROJ_TEST_MMPROJ to real GGUFs")
    sys.exit(77)


def tiny_png_data_url():
    """16x16 solid red PNG as a data URL (generated here, no image tool needed)."""
    w = h = 16
    raw = b"".join(b"\x00" + bytes([255, 0, 0]) * w for _ in range(h))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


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


def chat(port, prompt, image_url=None):
    content = prompt
    if image_url:
        content = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": image_url}}]
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": 8, "temperature": 0.0,
            "top_k": 1, "seed": 1234, "cache_prompt": False, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as f:
        j = json.loads(f.read())
    ch = j["choices"][0]; m = ch.get("message") or {}
    return m.get("content", ""), m.get("reasoning_content", ""), ch.get("finish_reason"), j.get("usage") or {}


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
                check(e[:3] == c[:3] and bool(e[0] or e[1]), f"prompt {prompt!r}: embedded equals same-build child", f"{e!r} vs {c!r}")
            # The projector path is exercised, not just launched: a 16x16 red PNG data URL must encode image
            # tokens (prompt_tokens above the text-only prompt) and answer the known colour identically on both arms.
            img_url = tiny_png_data_url()
            q = "What color is this image? Answer one word."
            text_e = chat(emb.port, q); text_c = chat(ref.port, q)
            img_e = chat(emb.port, q, img_url); img_c = chat(ref.port, q, img_url)
            check(img_e[:3] == img_c[:3], "image prompt: embedded equals same-build child", f"{img_e!r} vs {img_c!r}")
            check(bool(img_e[0]) and "red" in img_e[0].lower(), "image prompt: known answer names red", repr(img_e[0]))
            check(img_e[3].get("prompt_tokens", 0) > text_e[3].get("prompt_tokens", 0) and
                  img_c[3].get("prompt_tokens", 0) > text_c[3].get("prompt_tokens", 0),
                  "image prompt: image tokens > 0 (more prompt tokens than the same text-only prompt)",
                  f"text={text_e[3]} image={img_e[3]} child_text={text_c[3]} child_image={img_c[3]}")
            # Admission prices the projector file itself before launch (app/mem_admit.h add_llama_server's mmproj term).
            mc = subprocess.run([binary, "serve", "-m", BASE, "--device", "cpu", "--no-loom", "--ctx-size", "1024",
                                 "--mmproj", MMPROJ, "--mem-check"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
            check(mc.returncode == 0 and "mmproj " in mc.stdout,
                  "--mem-check prices the projector before launch", mc.stdout[-300:])
            log = emb.log_text()
            check("embedded in this process" in log, "--mmproj route is embedded")
            check("on the llama-server child" not in log, "--mmproj did not fall back to the child")
        # Mismatched/text-only model + --mmproj must be refused with a clear loader message, not a crash.
        if TEXT_BASE and os.path.isfile(TEXT_BASE):
            for tag, extra in (("embedded", []), ("child", ["--llama-child", "--llama-server", child])):
                r = subprocess.run([binary, "serve", "-m", TEXT_BASE, "--device", "cpu", "--no-loom",
                                    "--ctx-size", "512", "--mmproj", MMPROJ, "--port", str(free_port())] + extra,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
                ok = (0 < r.returncode < 128 and "mismatch between text model" in r.stdout and
                      (tag == "child" or "embedded in this process" in r.stdout))
                check(ok, f"mismatched text-only model + --mmproj refused with a message ({tag}), no crash",
                      f"rc={r.returncode} out={r.stdout[-400:]!r}")
        else:
            print("skip: ONEBIT_MMPROJ_TEST_TEXT_BASE not set; mismatched text-only model arm not run")
    finally:
        rc_e = emb.stop(); rc_c = ref.stop()
        check(rc_e == 0 and rc_c == 0, "both serve processes exit 0", f"{rc_e}/{rc_c}")
    if fail:
        print(f"{len(fail)} FAILED"); return 1
    print("all embed_mmproj arms passed"); return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
