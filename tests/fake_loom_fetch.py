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
# --origin=NAME=ROOT ...) and installs a minimal card into DIR: model.json (model.id Org/Community-Loom, preset
# chat), tokenizer.json ("tokenizer-bytes"), and parameter/<checkpoint> linked to ROOT/<checkpoint>, the way
# loom-fetch --materialize=auto shares an asset from an origin root. No network.
#   FAKE_LOOM_FETCH_LOG=FILE     append argv (one line per call), so a test can count fetches and read the pins
#   FAKE_LOOM_FETCH_TAMPER=1     write a tokenizer the registry's lock does not record
#   FAKE_LOOM_FETCH_FAIL=1       exit 3 without installing anything
#   FAKE_LOOM_FETCH_CKPT=NAME    the checkpoint file name (default community.gguf)
import json
import os
import sys

args = sys.argv[1:]
if os.environ.get("FAKE_LOOM_FETCH_LOG"):
    with open(os.environ["FAKE_LOOM_FETCH_LOG"], "a") as f:
        f.write(" ".join(args) + "\n")
if os.environ.get("FAKE_LOOM_FETCH_FAIL"):
    print("loom-fetch: 401 Unauthorized (gated repository)", file=sys.stderr)
    sys.exit(3)
out = next(a.split("=", 1)[1] for a in args if a.startswith("--output="))
origin = next(a.split("=", 1)[1] for a in args if a.startswith("--origin="))
name, root = origin.split("=", 1)
ckpt = os.environ.get("FAKE_LOOM_FETCH_CKPT", "community.gguf")
if os.path.exists(out):
    print("loom-fetch: output exists", file=sys.stderr)
    sys.exit(2)
os.makedirs(os.path.join(out, "parameter"))
card = {"schema_version": 1, "model": {"id": "Org/Community-Loom"},
        "presets": {"chat": {"service": "chat", "variant": "gguf", "execution": {"rows": 4, "draft_depth": 0}}},
        "variants": {"gguf": {"services": {"chat": {"parameters": {"model": {"files": [
            {"path": "parameter/" + ckpt, "format": "gguf", "origin": "@%s/%s" % (name, ckpt)}]}},
            "tokenizers": {"text": "tokenizer.json"}}}}}}
with open(os.path.join(out, "model.json"), "w") as f:
    json.dump(card, f)
with open(os.path.join(out, "tokenizer.json"), "w") as f:
    f.write("tokenizer-bytes" + ("-tampered" if os.environ.get("FAKE_LOOM_FETCH_TAMPER") else ""))
os.symlink(os.path.join(root, ckpt), os.path.join(out, "parameter", ckpt))
