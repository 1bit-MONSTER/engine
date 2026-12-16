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
"""Stream one Hugging Face file to disk with bounded memory (an HF download lanes can run under a RAM window).

usage: tools/hf_download.py REPO FILE REVISION [--cache DIR] [--dest FILE] [--hub URL] [--json FILE]
       tools/hf_download.py --selftest

Why this exists: `huggingface_hub.hf_hub_download` (its hf_xet path) held 4.7-6.6 GiB RSS for a 5 GiB GGUF and the
RAM-window guard killed the download mid-transfer (2026-12-16, /var/log/box-memguard.log, dl-lfm8.py). This does the
same job with one fixed chunk buffer -- the whole file is never in memory -- resumes a `.part` with a Range request,
and verifies the bytes against the Hub's own listing (the sha256 of an LFS file, or the git blob id of a plain one)
before the file is moved into place.

Where it lands: with `--cache DIR` (default $HF_LANE_CACHE, else ~/.cache/hf-lane/hub) at the HF cache snapshot path
`models--ORG--NAME/snapshots/REV/FILE` as a regular file (no symlink chain: lemond's guard refuses to write through
one, 2026-12-15), with `refs/main` = REV; or exactly at `--dest FILE`. A path already holding the verified bytes is
left alone. Exit: 0 verified, 1 the bytes/size do not match the listing (the `.part` is deleted), 2 usage or the
listing could not be read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

UA = "1bit-engine-hf-download"
DEFAULT_HUB = "https://huggingface.co"
DEFAULT_CACHE = os.environ.get("HF_LANE_CACHE") or os.path.expanduser("~/.cache/hf-lane/hub")
# One fixed buffer: a 96 MiB file streams through a 4 MiB read buffer, so RSS stays flat however big the file is.
CHUNK = 4 << 20


def _open(url: str, headers: dict | None = None, timeout: int = 120):
    h = {"User-Agent": UA, **(headers or {})}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        h.setdefault("Authorization", "Bearer " + token)
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout)


def tree_url(hub: str, repo: str, rev: str) -> str:
    return f"{hub.rstrip('/')}/api/models/{urllib.parse.quote(repo, safe='/')}/tree/{urllib.parse.quote(rev, safe='')}?recursive=1"


def resolve_url(hub: str, repo: str, rev: str, path: str) -> str:
    return f"{hub.rstrip('/')}/{urllib.parse.quote(repo, safe='/')}/resolve/{urllib.parse.quote(rev, safe='')}/{urllib.parse.quote(path)}"


def cache_file(cache: str, repo: str, rev: str, path: str) -> str:
    """The HF cache snapshot path hf_hub_download also uses, as a plain file (no blobs/ symlink chain)."""
    return os.path.join(cache, "models--" + repo.replace("/", "--"), "snapshots", rev, path)


def refs_main(cache: str, repo: str) -> str:
    return os.path.join(cache, "models--" + repo.replace("/", "--"), "refs", "main")


def entry_of(tree, path: str):
    """(size, digest, kind) of `path` from a Hub tree listing: digest is the LFS sha256, or the git blob id (sha1)
    of a plain file; (None, None, None) when the path is not listed."""
    for e in tree if isinstance(tree, list) else []:
        if not isinstance(e, dict) or e.get("path") != path:
            continue
        lfs = e.get("lfs") or {}
        if lfs.get("oid"):
            return e.get("size", lfs.get("size")), lfs["oid"], "sha256"
        oid = e.get("oid") or ""
        if oid:
            return e.get("size"), oid, "git-blob"
        return e.get("size"), None, None
    return None, None, None


def listing(hub: str, repo: str, rev: str, tries: int = 4):
    last = None
    for attempt in range(tries):
        try:
            with _open(tree_url(hub, repo, rev)) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (404, 401, 403):
                raise
            last = e
        except Exception as e:  # noqa: BLE001 - transient, back off and retry
            last = e
        time.sleep(1.0 * (attempt + 1))
    raise last if last is not None else RuntimeError(f"no listing attempt was made for {repo}@{rev}")


def range_header(have: int) -> dict:
    return {"Range": f"bytes={have}-"} if have > 0 else {}


def stream_to_part(url: str, part: str, chunk: int = CHUNK, open_fn=_open, timeout: int = 300):
    """Stream `url` into `part` (resuming from its size), hashing as it goes.

    Returns (size, sha256_hex, resumed_from). A server that ignores the Range header (200) restarts the file rather
    than appending a second copy. The hash starts with the bytes already on disk, so a resumed download verifies the
    whole file and not only its tail.
    """
    have = os.path.getsize(part) if os.path.exists(part) else 0
    h = hashlib.sha256()
    if have:
        with open(part, "rb") as f:
            for b in iter(lambda: f.read(chunk), b""):
                h.update(b)
    resumed = have
    with open_fn(url, range_header(have), timeout=timeout) as r:
        if have and getattr(r, "status", 200) != 206:  # the range was ignored: start over
            have, h, resumed = 0, hashlib.sha256(), 0
        with open(part, "ab" if have else "wb") as out:
            for b in iter(lambda: r.read(chunk), b""):
                out.write(b)
                h.update(b)
    return os.path.getsize(part), h.hexdigest(), resumed


def git_blob_sha1(part: str, chunk: int = CHUNK) -> str:
    size = os.path.getsize(part)
    g = hashlib.sha1(b"blob %d\0" % size)
    with open(part, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            g.update(b)
    return g.hexdigest()


def peak_rss_mib() -> float | None:
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        return None
    return None


def download(repo: str, path: str, rev: str, cache: str = DEFAULT_CACHE, dest: str | None = None,
             hub: str = DEFAULT_HUB, chunk: int = CHUNK, log=None) -> int:
    try:
        tree = listing(hub, repo, rev)
    except Exception as e:  # noqa: BLE001
        print(f"hf_download: cannot read the listing of {repo}@{rev[:12]}: {e}", file=sys.stderr)
        return 2
    size, digest, kind = entry_of(tree, path)
    if size is None:
        print(f"hf_download: {repo}@{rev[:12]} does not list {path}", file=sys.stderr)
        return 2
    final = dest or cache_file(cache, repo, rev, path)
    os.makedirs(os.path.dirname(final) or ".", exist_ok=True)
    if os.path.exists(final) and os.path.getsize(final) == size:
        got = git_blob_sha1(final, chunk) if kind == "git-blob" else _sha256_file(final, chunk)
        if digest is None or got == digest:
            print(f"{final}: {size} B already there, {got} = listing")
            if not dest:
                _write_refs(cache, repo, rev)
            return 0
    part = final + ".part"
    try:
        got_size, sha256, resumed = stream_to_part(resolve_url(hub, repo, rev, path), part, chunk=chunk)
    except urllib.error.HTTPError as e:
        print(f"hf_download: {repo}/{path}@{rev[:12]}: HTTP {e.code}", file=sys.stderr)
        return 2
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        print(f"hf_download: {repo}/{path}@{rev[:12]}: {e} (the .part stays for a resume)", file=sys.stderr)
        return 2
    if kind == "git-blob":
        got = git_blob_sha1(part, chunk)
    else:
        got = sha256
    ok = got_size == size and (digest is None or got == digest)
    if not ok:
        try:
            os.remove(part)
        except OSError:  # it was never created (the fetch failed before the first write)
            pass
        print(f"hf_download: {repo} {path} is {got_size} B {got[:12]}..., the listing says {size} B "
              f"{(digest or '?')[:12]}...: deleted, not used", file=sys.stderr)
        return 1
    os.replace(part, final)
    if not dest:
        _write_refs(cache, repo, rev)
    out = {"path": final, "repo": repo, "file": path, "revision": rev, "bytes": got_size, "sha256": sha256,
           "digest": got, "kind": kind, "resumed_from": resumed, "peak_rss_mib": peak_rss_mib()}
    print(f"{final}: {got_size} B, {got} = listing ({kind}{', resumed at %d' % resumed if resumed else ''}; "
          f"peak RSS {out['peak_rss_mib']} MiB)")
    if log:
        print("HF_DOWNLOAD " + json.dumps(out), flush=True)
    return 0


def _sha256_file(path: str, chunk: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _write_refs(cache: str, repo: str, rev: str) -> None:
    p = refs_main(cache, repo)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(rev + "\n")


def selftest() -> int:
    ok = True

    def chk(cond, what):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + what)
        if not cond:
            ok = False

    tree = [
        {"type": "file", "path": "config.json", "size": 12, "oid": "a" * 40},
        {"type": "file", "path": "m-Q4_K_M.gguf", "size": 5000, "oid": "b" * 40,
         "lfs": {"oid": "c" * 64, "size": 5000, "pointerSize": 135}},
    ]
    chk(entry_of(tree, "m-Q4_K_M.gguf") == (5000, "c" * 64, "sha256"), "an LFS entry gives its size and sha256")
    chk(entry_of(tree, "config.json") == (12, "a" * 40, "git-blob"), "a plain entry gives its git blob id")
    chk(entry_of(tree, "missing.gguf") == (None, None, None), "a path not in the listing is None")
    chk(cache_file("/c", "org/name", "rev1", "sub/f.gguf") == "/c/models--org--name/snapshots/rev1/sub/f.gguf",
        "the cache layout is the HF snapshot path")
    chk(range_header(0) == {} and range_header(7) == {"Range": "bytes=7-"}, "a resume asks for the bytes after the part")

    class Fake:
        """A readable stream that records the largest read requested from it: the chunk is the bound."""
        def __init__(self, data, status=200):
            self.data, self.pos, self.status, self.max_read = data, 0, status, 0

        def __enter__(self):
            return self

        def __exit__(self, *x):
            return False

        def read(self, n=-1):
            self.max_read = max(self.max_read, n if n and n > 0 else len(self.data))
            b = self.data[self.pos:self.pos + n] if n and n > 0 else self.data[self.pos:]
            self.pos += len(b)
            return b

    import tempfile
    payload = bytes(range(256)) * (1 << 14)  # 4 MiB
    with tempfile.TemporaryDirectory() as d:
        part = os.path.join(d, "f.part")
        fake = Fake(payload)

        def open_fake(url, headers=None, timeout=120):
            return fake

        size, sha, resumed = stream_to_part("http://x/f", part, chunk=1 << 20, open_fn=open_fake)
        chk(size == len(payload) and sha == hashlib.sha256(payload).hexdigest() and resumed == 0,
            "stream_to_part writes the file and its sha256")
        chk(fake.max_read <= (1 << 20), "the stream is read in the chunk size and never whole (%d B)" % fake.max_read)
        chk(git_blob_sha1(part) == hashlib.sha1(b"blob %d\0" % len(payload) + payload).hexdigest(),
            "a plain file's git blob id is computed by a streamed pass")
        # resume: half the file on disk, 206 with the tail, the hash covers the whole file
        with open(part, "wb") as f:
            f.write(payload[:len(payload) // 2])
        tail = Fake(payload[len(payload) // 2:], status=206)

        def open_tail(url, headers=None, timeout=120):
            chk(headers == {"Range": "bytes=%d-" % (len(payload) // 2)}, "resume sends the Range from the part's size")
            return tail

        size, sha, resumed = stream_to_part("http://x/f", part, chunk=1 << 20, open_fn=open_tail)
        chk(size == len(payload) and sha == hashlib.sha256(payload).hexdigest()
            and resumed == len(payload) // 2, "resume hashes the bytes already on disk with the new tail")
        # a 200 to a Range restarts rather than appending a second copy
        with open(part, "wb") as f:
            f.write(payload[:100])
        whole = Fake(payload, status=200)
        size, sha, resumed = stream_to_part("http://x/f", part, chunk=1 << 20,
                                           open_fn=lambda u, h=None, timeout=120: whole)
        chk(size == len(payload) and sha == hashlib.sha256(payload).hexdigest() and resumed == 0,
            "a 200 that ignored the Range starts the file over")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("repo", nargs="?")
    ap.add_argument("file", nargs="?")
    ap.add_argument("revision", nargs="?")
    ap.add_argument("--cache", default=DEFAULT_CACHE, help=f"HF cache root (default {DEFAULT_CACHE})")
    ap.add_argument("--dest", help="write exactly here instead of the cache snapshot path")
    ap.add_argument("--hub", default=DEFAULT_HUB, help="Hub base URL (default https://huggingface.co)")
    ap.add_argument("--chunk-bytes", type=int, default=CHUNK, help=f"stream read/write buffer (default {CHUNK})")
    ap.add_argument("--log", action="store_true", help="also print one HF_DOWNLOAD {json} line")
    ap.add_argument("--selftest", "--self-test", dest="selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not (a.repo and a.file and a.revision):
        ap.error("REPO FILE REVISION are required (or --selftest)")
    if a.chunk_bytes < 4096:
        ap.error("--chunk-bytes must be at least 4096")
    return download(a.repo, a.file, a.revision, cache=a.cache, dest=a.dest, hub=a.hub, chunk=a.chunk_bytes,
                    log=a.log)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
