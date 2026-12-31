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

// engine#3857 item 2 (owner 12-20, the full #3847 bar): `1bit serve -m <HF safetensors checkpoint dir>` serves
// the checkpoint without the operator running `1bit convert-hf` first.
//
// The shape mirrors `app/genai_pack.h` (engine#3859) exactly, because it is the same problem: a directory is what
// the operator has, converting it once is a separate command, and a refusal that names neither the step nor the
// output sends them looking. Serve recognises an HF safetensors checkpoint (config.json + *.safetensors, and NOT
// an NPU/Q4NX container, an OGA/GenAI package or a Loom card), converts it once into the model cache under the
// checkpoint's content hash (BF16 GGUF, app/hf2gguf.h), and hands that GGUF to the ordinary GGUF route. Second
// start reuses the cache; nothing here opens a device.
#pragma once

#include <functional>
#include <string>

namespace onebit::hf_pack {

// A directory `1bit convert-hf` would accept: config.json plus at least one *.safetensors file, and none of the
// other directory shapes serve already owns (model.q4nx/npu/, genai_config.json, dd_metastate_* programs, model.json
// Loom card). One directory scan; no weight is opened.
bool is_checkpoint(const std::string& dir);

// The source fingerprint: sha256 over every file's relative path, size and mtime, plus the bytes of anything up to 1 MiB
// (config.json, the tokenizer). The weights are hundreds of megabytes and a published checkpoint is immutable, so
// their bytes are identified by size+mtime -- `shortcut: a checkpoint rewritten in place with the same sizes and
// mtimes keeps its old GGUF; re-copy it or clear the entry`.
std::string content_hash(const std::string& dir);

struct Cached {
    std::string gguf;       // <cache root>/hf-checkpoints/<hash>/model.gguf: what serve runs
    std::string hash;  // source fingerprint plus any architecture-specific conversion revision
    bool quantised = false;  // also covers GPTQ metadata in a sidecar
    bool converted = false;  // true when this call converted it, false when an earlier one did
};

// What "convert" means, injected so the cache logic is testable without a real checkpoint: called with the
// checkpoint directory and the output path, and expected to throw on a checkpoint it cannot express.
using Converter = std::function<void(const std::string& checkpoint, const std::string& out)>;

// Convert `checkpoint` into `cache_root` once. An existing entry is reused as is. The write goes to a temporary
// directory and is renamed into place, so a crash never leaves a GGUF that serve would accept; two starts racing
// on one checkpoint both convert and the loser keeps the winner's entry. Throws when the converter refuses the
// checkpoint -- nothing is written then, and the message says so.
Cached convert_once(const std::string& checkpoint, const std::string& cache_root, const Converter& convert);

// The two lines serve prints, in the voice of app/genai_pack.cpp and app/oga_pack.cpp.
std::string converted_line(const std::string& checkpoint_name, const Cached& c);
std::string reused_line(const std::string& checkpoint_name, const Cached& c);

}  // namespace onebit::hf_pack
