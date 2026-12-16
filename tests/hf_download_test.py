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
"""tools/hf_download.py against a fake Hub serving a large streamed file (no network, ~5 s).

What it pins: a file several times bigger than the buffer lands with the right bytes and sha256 while the downloader's
peak RSS stays a fraction of the file size (the 2026-12-16 failure: hf_hub_download held 4.7-6.6 GiB RSS for a 5 GiB
GGUF and the RAM-window guard killed it), a `.part` resumes with a Range request and the hash still covers the whole
file, an already-verified file is not fetched again, and bytes that do not match the listing are deleted, never placed.
"""
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "..", "tools", "hf_download.py")

REPO = "org/fake-model-GGUF"
REV = "0123456789abcdef0123456789abcdef01234567"
FILE = "fake-model-Q4_K_M.gguf"
BLOCK = 1 << 20
NBLOCKS = 128  # 128 MiB: 32x the tool's 4 MiB buffer
TOTAL = BLOCK * NBLOCKS

fails = 0


def check(ok, what):
    global fails
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        fails += 1


def blocks():
    """The payload, generated block by block (never held whole in this test's memory either)."""
    for i in range(NBLOCKS):
        yield (hashlib.sha256(b"block-%d" % i).digest() * (BLOCK // 32))


def payload_sha():
    h = hashlib.sha256()
    for b in blocks():
        h.update(b)
    return h.hexdigest()


SHA = payload_sha()
REQS = []  # (path, range header)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *x):
        pass

    def _json(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        REQS.append((self.path, self.headers.get("Range")))
        if path == f"/api/models/{REPO}/tree/{REV}":
            self._json([{"type": "file", "path": FILE, "size": TOTAL, "oid": "0" * 40,
                         "lfs": {"oid": SHA, "size": TOTAL, "pointerSize": 135}}])
            return
        if path == f"/api/models/org/bad-model-GGUF/tree/{REV}":
            self._json([{"type": "file", "path": FILE, "size": TOTAL, "oid": "0" * 40,
                         "lfs": {"oid": "0" * 64, "size": TOTAL, "pointerSize": 135}}])
            return
        if path.endswith(f"/resolve/{REV}/{FILE}"):  # any repo, so the wrong-sha repo streams too
            start = 0
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                start = int(rng[6:].split("-")[0])
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{TOTAL - 1}/{TOTAL}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(TOTAL - start))
            self.end_headers()
            first = start // BLOCK
            off = start % BLOCK
            for i, b in enumerate(blocks()):
                if i < first:
                    continue
                if i == first:
                    b = b[off:]
                try:
                    self.wfile.write(b)
                except (BrokenPipeError, ConnectionResetError):
                    return
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()


def run_tool(args, env_extra=None):
    env = dict(os.environ)
    env.pop("HF_TOKEN", None)
    env.pop("HUGGING_FACE_HUB_TOKEN", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run([sys.executable, TOOL] + args, capture_output=True, text=True, env=env, timeout=300)


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    hub = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "hub")
            base = [REPO, FILE, REV, "--cache", cache, "--hub", hub]

            # 1. a 128 MiB file streams to the cache snapshot path with bounded RSS
            before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            r = run_tool(base + ["--log"])
            after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            check(r.returncode == 0, "the 128 MiB download exits 0 (%s)" % (r.stderr.strip()[:160] or "ok"))
            final = os.path.join(cache, "models--org--fake-model-GGUF", "snapshots", REV, FILE)
            check(os.path.exists(final) and os.path.getsize(final) == TOTAL, "the file is at the cache snapshot path")
            h = hashlib.sha256()
            with open(final, "rb") as f:
                for b in iter(lambda: f.read(BLOCK), b""):
                    h.update(b)
            check(h.hexdigest() == SHA, "the bytes hash to the listing's sha256")
            check(open(os.path.join(cache, "models--org--fake-model-GGUF", "refs", "main")).read().strip() == REV,
                  "refs/main names the revision")
            check(not os.path.exists(final + ".part"), "no .part is left behind")
            line = [x for x in r.stdout.splitlines() if x.startswith("HF_DOWNLOAD ")]
            info = json.loads(line[0][len("HF_DOWNLOAD "):]) if line else {}
            rss_mib = info.get("peak_rss_mib")
            child_mib = after / 1024.0
            check(isinstance(rss_mib, (int, float)) and rss_mib < 48.0 and rss_mib < TOTAL / (1024 * 1024) / 2.5,
                  "the downloader's own peak RSS is flat (%.1f MiB for a 128 MiB file, under 48 MiB)" % (rss_mib or -1))
            check(child_mib < 48.0 and child_mib < TOTAL / (1024 * 1024) / 2.5,
                  "the kernel's max RSS for the child says the same (%.1f MiB)" % child_mib)

            # 2. an already-verified file is not fetched again
            n = len(REQS)
            r = run_tool(base)
            new = [q for q in REQS[n:]]
            check(r.returncode == 0 and "already there" in r.stdout, "a second run finds the verified file already there")
            check(not any("/resolve/" in q[0] for q in new), "and makes no download request")

            # 3. a partial .part resumes with a Range request and verifies the whole file
            os.remove(final)
            half = (NBLOCKS // 2) * BLOCK
            with open(final + ".part", "wb") as f:
                for i, b in enumerate(blocks()):
                    if i * BLOCK >= half:
                        break
                    f.write(b)
            n = len(REQS)
            r = run_tool(base + ["--log"])
            ranges = [q[1] for q in REQS[n:] if "/resolve/" in q[0]]
            check(r.returncode == 0, "a resumed download exits 0")
            check(ranges == [f"bytes={half}-"], "the resume asked for the tail with a Range request (%s)" % ranges)
            h = hashlib.sha256()
            with open(final, "rb") as f:
                for b in iter(lambda: f.read(BLOCK), b""):
                    h.update(b)
            check(os.path.getsize(final) == TOTAL and h.hexdigest() == SHA,
                  "the resumed file is the full file with the right sha256")
            info = json.loads([x for x in r.stdout.splitlines() if x.startswith("HF_DOWNLOAD ")][0][len("HF_DOWNLOAD "):])
            check(info.get("resumed_from") == half, "and reports where it resumed from")

            # 4. bytes that do not match the listing are deleted, never placed
            bad_cache = os.path.join(d, "bad")
            r = run_tool(["org/bad-model-GGUF", FILE, REV, "--cache", bad_cache, "--hub", hub])
            bad_final = os.path.join(bad_cache, "models--org--bad-model-GGUF", "snapshots", REV, FILE)
            check(r.returncode == 1, "a sha256 mismatch exits 1")
            check(not os.path.exists(bad_final) and not os.path.exists(bad_final + ".part"),
                  "and neither the file nor the .part is left")
            check("deleted, not used" in r.stderr, "the reason is printed")

            # 5. --dest writes exactly where asked
            dst = os.path.join(d, "somewhere", "model.gguf")
            n = len(REQS)
            r = run_tool([REPO, FILE, REV, "--dest", dst, "--hub", hub])
            check(r.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) == TOTAL,
                  "--dest writes exactly the requested path")

            # 6. --selftest
            r = run_tool(["--selftest"])
            check(r.returncode == 0 and "FAIL" not in r.stdout, "tools/hf_download.py --selftest is green")
    finally:
        srv.shutdown()
        srv.server_close()
    print("hf_download_test: ok" if not fails else "hf_download_test: %d failure(s)" % fails)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
