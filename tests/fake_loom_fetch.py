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
# fake_loom_fetch.py: stands in for hrx-loom's loom-fetch in tests/loom_route.sh (engine#3840, community cards
# fetched on first use). It takes the arguments `1bit serve` passes (huggingface:REPO:PRESET@REV --output=DIR
# --origin=NAME=ROOT ...) and installs a small card into DIR the way loom-fetch 0.3.0 does (measured on strixhalo,
# engine#3843 review): the repo's model.json with only the selected preset and its own files rewritten to a
# "document" origin, the lock likewise, the programs and the tokenizer, parameter/<checkpoint> linked to
# ROOT/<checkpoint>, and an empty .loom-fetch.lock. No network.
#   fake_loom_fetch.py --pins CKSHA CKSIZE   print the registry pins of this card (lock, card_files, card_json), from
#                                            tools/loom_community.py, for a checkpoint of that sha256 + size
#   FAKE_LOOM_FETCH_LOG=FILE     append argv (one line per call), so a test can count fetches and read the pins
#   FAKE_LOOM_FETCH_ENV_LOG=FILE append the HF_HOME it was given ("-" when unset), one line per call
#   FAKE_LOOM_FETCH_TOKEN_LOG=FILE append the HF_TOKEN_PATH it was given ("-" when unset), one line per call
#   FAKE_LOOM_FETCH_TAMPER=1     write a tokenizer the registry does not pin
#   FAKE_LOOM_FETCH_FAIL=1       exit 3 without installing anything
#   FAKE_LOOM_FETCH_CKPT=NAME    the checkpoint file name (default community.gguf)
import hashlib
import json
import os
import sys

FILES = {"program/llm.loom": b"llm-program-bytes", "program/prepare.loom": b"prepare-program-bytes",
         "weights.loom": b"weights-bytes", "tokenizer.json": b"tokenizer-bytes"}


def repo_docs(ckpt, cksha, cksize):
    """The package repo's model.json and model.json.lock (two presets; the tokenizer is a locked asset)."""
    mj = {"schema_version": 1, "model": {"id": "Org/Community-Loom"},
          "programs": {"source": {"inputs": [{"path": "program/prepare.loom", "data": ["weights.loom"]}],
                                  "libraries": ["program/llm.loom"]}},
          "presets": {"chat": {"service": "chat", "variant": "gguf", "programs": "source",
                               "execution": {"rows": 4, "draft_depth": 0, "temperature": 0.7}},
                      "chat-16gb": {"service": "chat", "variant": "gguf", "programs": "source",
                                    "execution": {"rows": 2, "draft_depth": 0}}},
          "variants": {"gguf": {"services": {"chat": {"programs": ["source"], "parameters": {"model": {"files": [
              {"path": "parameter/" + ckpt, "format": "gguf", "origin": "@checkpoint/" + ckpt}]}},
              "tokenizers": {"text": "tokenizer.json"}}}}},
          "origins": {"checkpoint": {"kind": "hf", "repository": "own/Community-GGUF", "revision": "b" * 40}}}
    lock = {"schema_version": 2, "scope": "assets",
            "origins": {"checkpoint": {"requested": {"kind": "hf", "repository": "own/Community-GGUF", "revision": "b" * 40},
                                       "resolved": {"revision": "b" * 40}}},
            "files": [{"origin": "@checkpoint/" + ckpt, "size": cksize, "sha256": cksha},
                      {"origin": "tokenizer.json", "size": len(FILES["tokenizer.json"]),
                       "sha256": hashlib.sha256(FILES["tokenizer.json"]).hexdigest()}]}
    return mj, lock


def as_document(x, own):
    """loom-fetch's rewrite: a repo file path P -> {"path": P, "origin": "@document/P"} (in place in objects)."""
    if isinstance(x, str) and x in own:
        return {"path": x, "origin": "@document/" + x}
    if isinstance(x, dict):
        y = {k: (v if k == "path" else as_document(v, own)) for k, v in x.items()}
        if isinstance(x.get("path"), str) and x["path"] in own and "origin" not in x:
            y["path"], y["origin"] = x["path"], "@document/" + x["path"]
        return y
    if isinstance(x, list):
        return [as_document(v, own) for v in x]
    return x


args = sys.argv[1:]
ckpt = os.environ.get("FAKE_LOOM_FETCH_CKPT", "community.gguf")
if args[:1] == ["--pins"]:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    import loom_community as lc
    mj, lock = repo_docs(ckpt, args[1], int(args[2]))
    print(json.dumps({"lock": [[f["origin"], f["sha256"], f["size"]] for f in lock["files"]],
                      "card_files": [[p, hashlib.sha256(b).hexdigest(), len(b)] for p, b in sorted(FILES.items())],
                      "card_json": lc.installed_card_json(mj, lock, "chat")}))
    sys.exit(0)
if os.environ.get("FAKE_LOOM_FETCH_LOG"):
    with open(os.environ["FAKE_LOOM_FETCH_LOG"], "a") as f:
        f.write(" ".join(args) + "\n")
if os.environ.get("FAKE_LOOM_FETCH_ENV_LOG"):  # the HF_HOME loom-fetch was given ("-" = none)
    with open(os.environ["FAKE_LOOM_FETCH_ENV_LOG"], "a") as f:
        f.write(os.environ.get("HF_HOME", "-") + "\n")
if os.environ.get("FAKE_LOOM_FETCH_TOKEN_LOG"):  # the HF_TOKEN_PATH loom-fetch was given ("-" = none)
    with open(os.environ["FAKE_LOOM_FETCH_TOKEN_LOG"], "a") as f:
        f.write(os.environ.get("HF_TOKEN_PATH", "-") + "\n")
if os.environ.get("FAKE_LOOM_FETCH_FAIL"):
    print("loom-fetch: 401 Unauthorized (gated repository)", file=sys.stderr)
    sys.exit(3)
src = next(a for a in args if a.startswith("huggingface:"))
repo, rest = src[len("huggingface:"):].split(":", 1)
preset, rev = rest.split("@", 1)
out = next(a.split("=", 1)[1] for a in args if a.startswith("--output="))
origin = next(a.split("=", 1)[1] for a in args if a.startswith("--origin="))
name, root = origin.split("=", 1)
if os.path.exists(out):
    print("loom-fetch: output exists", file=sys.stderr)
    sys.exit(2)
user = os.path.join(root, ckpt)
with open(user, "rb") as f:
    cksha = hashlib.sha256(f.read()).hexdigest()
mj, lock = repo_docs(ckpt, cksha, os.path.getsize(user))
own = set(FILES)
mj = as_document(mj, own)
mj["presets"] = {preset: mj["presets"][preset]}
url = "https://huggingface.co/%s/resolve/%s/" % (repo, rev)
mj["origins"]["document"] = {"kind": "url", "url": url}
lock["origins"]["document"] = {"requested": {"kind": "url", "url": url}}
for f in lock["files"]:
    if not f["origin"].startswith("@"):
        f["origin"] = "@document/" + f["origin"]
os.makedirs(os.path.join(out, "parameter"))
os.makedirs(os.path.join(out, "program"))
with open(os.path.join(out, "model.json"), "w") as f:
    json.dump(mj, f, indent=2)
with open(os.path.join(out, "model.json.lock"), "w") as f:
    json.dump(lock, f, indent=2)
for p, b in FILES.items():
    if p == "tokenizer.json" and os.environ.get("FAKE_LOOM_FETCH_TAMPER"):
        b += b"-tampered"
    with open(os.path.join(out, p), "wb") as f:
        f.write(b)
open(os.path.join(out, ".loom-fetch.lock"), "w").close()
os.symlink(os.path.join(root, ckpt), os.path.join(out, "parameter", ckpt))
