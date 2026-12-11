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
"""A fixture CDN that honours `Range` and can be throttled, for tests/model_get_test.sh (engine#4058).

`python3 -m http.server` answers every request with a full 200, so `curl -C -` can never resume against it: a test of
the interrupted-transfer path needs a server that answers `206 Partial Content` with a `Content-Range`, and needs the
body to arrive slowly enough that the test can kill the client mid-write. Both are here and nothing else:

    range_server.py --dir <root> --port <n> [--bps <bytes per second>]

Every request is logged to stdout as one line (`GET <path> range=<header or none> -> <status>`), so the test can assert
that the second run really asked for a range instead of starting over.
"""
import argparse
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHUNK = 64 * 1024


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--bps", type=int, default=0, help="0 = unthrottled")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.dir)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):   # one line per request, parseable by the test
            sys.stdout.write("LOG " + (fmt % args) + "\n")
            sys.stdout.flush()

        def do_GET(self):
            path = os.path.abspath(os.path.join(root, self.path.split("?", 1)[0].lstrip("/")))
            if not path.startswith(root) or not os.path.isfile(path):
                self.send_error(404)
                return
            total = os.path.getsize(path)
            rng = self.headers.get("Range")
            start, status = 0, 200
            if rng and rng.startswith("bytes="):
                spec = rng[len("bytes="):].split(",")[0].strip()
                first, _, last = spec.partition("-")
                try:
                    if first == "":                      # a suffix range: the last N bytes
                        start = max(0, total - int(last))
                    else:
                        start = int(first)
                except ValueError:
                    self.send_error(400)
                    return
                if start >= total:
                    self.send_response(416)
                    self.send_header("Content-Range", "bytes */%d" % total)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    print("LOG GET %s range=%s -> 416" % (self.path, rng), flush=True)
                    return
                status = 206
            with open(path, "rb") as f:
                f.seek(start)
                body_len = total - start
                self.send_response(status)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(body_len))
                if status == 206:
                    self.send_header("Content-Range", "bytes %d-%d/%d" % (start, total - 1, total))
                self.end_headers()
                print("LOG GET %s range=%s -> %d" % (self.path, rng or "none", status), flush=True)
                sent = 0
                while sent < body_len:
                    chunk = f.read(min(CHUNK, body_len - sent))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        print("LOG GET %s client went away after %d B" % (self.path, start + sent), flush=True)
                        return
                    sent += len(chunk)
                    if a.bps > 0:
                        time.sleep(len(chunk) / float(a.bps))

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print("READY %d" % a.port, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()   # serve_forever() does not return; there is no status of its own to exit with
