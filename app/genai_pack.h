// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// engine#3859, last step: `1bit serve -m <ORT GenAI package>` serves the model the package describes,
// without the operator running `1bit onnx2gguf` first.
//
// The shape mirrors `app/oga_pack.h` (engine#3860) exactly, because it is the same problem: a directory
// is the thing an operator has, converting it once is a separate command, and a refusal that names
// neither the step nor the output sends them looking. So serve recognises the package (genai_config.json
// plus the decoder graph it names -- and NOT an OGA pack, which carries compiled dd_metastate_* programs),
// repacks it once into the model cache under the package's content hash, and hands the GGUF to the
// ordinary GGUF route. Second start reuses the cache; nothing here reads a weight, and no device is
// opened: the repack is `onnx::repack`'s, which is host-only.
#pragma once

#include <functional>
#include <string>

namespace onebit::genai {

// A directory `1bit onnx2gguf` would accept: `genai_config.json` naming a decoder graph that exists, and
// no compiled NPU programs (those are `1bit npu-pack`'s, and `oga::is_pack` owns them). One directory
// scan and one small JSON read; no weight is opened.
bool is_package(const std::string& dir);

// The cache key: sha256 over every file's relative path, size and mtime, plus the bytes of anything up
// to 1 MiB (genai_config.json, config.json, the tokenizer). The weights are hundreds of megabytes and a
// published package is immutable, so their bytes are identified by size+mtime -- `shortcut: a package
// rewritten in place with the same sizes and mtimes keeps its old GGUF; re-copy it or clear the entry`.
std::string content_hash(const std::string& dir);

struct Cached {
    std::string gguf;    // <cache root>/genai-packs/<hash>/model.gguf: what serve runs
    std::string hash;
    bool repacked = false;  // true when this call repacked it, false when an earlier one did
};

// What "repack" means, injected so the cache logic is testable without a real package: called with the
// package directory and the output path, and expected to throw on a package it cannot express.
using Repacker = std::function<void(const std::string& package, const std::string& out)>;

// Repack `package` into `cache_root` once. An existing entry is reused as is. The write goes to a
// temporary directory and is renamed into place, so a crash never leaves a GGUF that serve would accept;
// two starts racing on one package both repack and the loser keeps the winner's entry. Throws when the
// repacker refuses the package -- nothing is written then, and the message says so.
//
// Untested by choice: the race loser's branch (rename fails because another start finished first, and its entry
// is valid). Holding it needs two processes and a filesystem where rename is made to lose; the code returns the
// existing entry, and the arms here cover the two states it can otherwise be confused with -- a stale entry with
// no model.gguf (replaced) and a refused package (nothing cached).
Cached repack_once(const std::string& package, const std::string& cache_root, const Repacker& repack);

// The two lines serve prints, in `app/oga_pack.cpp`'s voice.
std::string repacked_line(const std::string& package_name, const Cached& c);
std::string reused_line(const std::string& package_name, const Cached& c);

}  // namespace onebit::genai
