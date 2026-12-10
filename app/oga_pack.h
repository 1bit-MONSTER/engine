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

// engine#3860 (part 1): `1bit serve -m <Ryzen AI OGA NPU pack>` is the documented way to run a pack
// from AMD's own model zoo. Until this, the only way was `1bit npu-pack import <pack> -o <dir>` and then
// `-m <dir>`, and a bare pack directory was refused as "not an NPU model directory" -- a refusal that
// named nothing about the import step that was missing.
//
// serve now recognises the pack (npu/pack_import.h's input: genai_config.json plus the compiled
// dd_metastate_*.fconst programs) and runs that import itself, ONCE: the container lands in the model
// cache under the pack's content hash, so the second start reuses it instead of importing gigabytes
// again. This file is the detection, the key, and the two messages; the import itself stays
// npu/pack_import.h's, and nothing here reads a weight.
#pragma once

#include <string>

namespace onebit::oga {

// A directory `1bit npu-pack import` would accept: genai_config.json at the root, and a dd_metastate_*
// compiler program (or the pack's weights) beside it or one directory down (the 1.8 packs keep the
// programs in decoder/ and name them from genai_config.json). Costs one directory scan, no file read.
bool is_pack(const std::string& dir);

// engine#3861: a `*_rai_1.8.0_hybrid` pack -- a graph whose external data does not carry the matmuls, and a
// `model.bin` beside it that does. The importer does not read `model.bin` (engine#1503) and says so by naming the
// missing Token `.fconst`, so this is the same two facts, opened rather than guessed from the name: `model.bin` at
// the root, and no `dd_metastate_Llm_Token_*.fconst` at the root or one directory down. Costs one scan.
bool is_hybrid_pack(const std::string& dir);

// The same base model's readable pack, beside `dir`: same parent directory, same name up to the first `_rai_`, a
// pack by `is_pack` and not itself hybrid. Preferred by what the zoo publishes it as -- `_rai_1.9.0_npu` first
// (measured serving on the NPU), then `_rai_1.7.1_npu_*`, then `_rai_1.8.0_npu_*`, then any other readable pack --
// and ties broken by name, so the answer does not depend on directory order. Returns false when there is none.
bool readable_sibling(const std::string& dir, std::string* out);

// engine#3864: a pack whose weights exist only inside the vendor's own compiled artifacts -- AMD's `-amdnpu`
// diffusers layout (`<component>/dd/*.fconst`, `.ctrlpkt`, `.super`: the "device dump" programs another runtime
// executes) and the gated `-medusa` image packs (`*.xar` beside its `*.meta`). Both are image models and no route
// here reads either, so serve names the family and the way out instead of reporting that model.q4nx is missing.
// Structure is the whole test and no file is read, so a clone whose LFS payloads were never fetched is refused
// the same way -- which is also why the message names a component (`unet/`) but not a model. Empty for anything
// else, an OGA pack included: that one has genai_config.json and is imported, not refused.
std::string vendor_pack_problem(const std::string& dir);

// The cache key: sha256 over every file's relative path, size and mtime, and the bytes of the files up
// to 1 MiB (config.json, genai_config.json, the tokenizer). The weights are gigabytes and a vendor pack
// is immutable, so their bytes are identified by size+mtime -- `shortcut: a pack rewritten in place
// with the same sizes and mtimes keeps its old container; re-copy it (cp changes mtime) or clear the
// cache entry`.
std::string content_hash(const std::string& dir);

struct Cached {
    std::string dir;   // <cache root>/oga-packs/<hash>: the Q4NX container serve runs
    std::string hash;
    bool imported = false;  // true when this call imported it, false when an earlier one did
    int tensors = 0;
    long long tiles = 0;
};

// Import `pack` into `cache_root` once. An existing entry with model.q4nx, config.json and tokenizer.json
// is reused as is (a pack can ship no tokenizer, and serve says so itself). The import goes to a temporary directory and is renamed into place, so a crash never
// leaves a container that serve would accept; two starts racing on one pack both import, and the loser
// keeps the winner's entry. Throws when the importer refuses the pack -- nothing is written then, and
// the message says so.
Cached import_once(const std::string& pack, const std::string& cache_root);

// The geometry the container declares, from its config.json: "hidden 3584, 28 layers, 28 heads, 4 kv
// heads, head dim 128, intermediate 18944". Empty when config.json cannot be read.
std::string shape(const std::string& container);

// The lines serve prints, here so a test can read them without a device.
std::string imported_line(const std::string& pack_name, const Cached& c);
std::string reused_line(const std::string& pack_name, const Cached& c);
// The refusal when no full-ELF kernel set resolves for the imported container: the shape, the flag that
// supplies one, and where the container is (so the next start does not import again).
std::string no_kernel_line(const std::string& pack_name, const std::string& shape, const std::string& container);

// engine#3861: the line serve prints when it swaps in the readable pack, and the refusal when there is none to
// swap in. Both are text only, so a test reads them with no device -- the swap itself is serve's.
std::string sibling_line(const std::string& hybrid_name, const std::string& used_name, const std::string& used_dir);
std::string hybrid_refusal(const std::string& hybrid_name);

}  // namespace onebit::oga
