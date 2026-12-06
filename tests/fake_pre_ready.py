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
# review fake (#3915): the real v2026.50 shape - the backend becomes READY (/health 200), then its first compute
# fails with the code_queue.c lines and every request returns 500. Later spawns delegate to tests/fake_backend.py.
import os, sys, http.server
mark = os.environ["FAKE_PUBLISH_MARK"]
with open(mark, "a") as f: f.write("spawn\n")
tests = os.environ["FAKE_TESTS_DIR"]
with open(mark) as _spawns:
    _count = sum(1 for _ in _spawns)
if _count > 1:
    os.execv(sys.executable, [sys.executable, os.path.join(tests, "fake_backend.py")] + sys.argv[1:])
import time
if os.environ.get("FAKE_PRE_READY"):
    sys.stderr.write("2.28.783 E load_kernel_executable: x: hrx-system/runtime/src/iree/hal/driver/amd/gpu/code_queue.c:350: DEADLINE_EXCEEDED; [wait for compute code publication] libamdf API status 0x00000007\n"); sys.stderr.flush(); time.sleep(0.3)
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _r(self, code, body=b'{}'):
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self): self._r(200, b'{"status":"ok"}')
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); self.rfile.read(n)
        sys.stderr.write("3.05.766.942 E load_kernel_executable: load gfx1151|8ab4|k: hrx-system/runtime/src/iree/hal/driver/amd/gpu/code_queue.c:350: DEADLINE_EXCEEDED; [wait for compute code publication] libamdf API status 0x00000007\n")
        sys.stderr.write("3.05.767.000 E load_kernel_executable: load gfx1151|8ab4|k2: hrx-system/runtime/src/iree/hal/driver/amd/gpu/code_queue.c:371: DEADLINE_EXCEEDED; [compute code publisher is closed] libamdf API status 0x00000007\n")
        sys.stderr.flush()
        self._r(500, b'{"error":{"code":500,"message":"Compute error.","type":"server_error"}}')
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
