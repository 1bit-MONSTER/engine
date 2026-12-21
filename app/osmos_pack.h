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

// engine#3855: `1bit serve -m <libosmos pack folder>` reads the pack's osmos.json and serves what it names.
//
// A libosmos pack (mrsirg97-rgb/libosmos, MIT) is a folder with osmos.json and the files it resolves: a stock
// GGUF (or split GGUF shards), an optional Engram/PLE table, picks/lsa maps, a drafter, and optionally a delta,
// patch or abliteration overlay. The format rules here are written from the public MIT tools
// (tools/install/manifest.py, layout.py, tools/convert/gguf_assemble.py, gguf_delta.py,
// tools/install/overlay_q4x.py at libosmos 0d26ae1); no libosmos code is linked or copied.
//
// The reader turns a pack into the same GGUF route the engine already uses:
//   * model/shards resolve to a stock GGUF (split shards by name), or when delta/patch are present the base
//     shards with replacement tensors/metadata assembled once into the model cache under the pack content hash,
//     using gguf_assemble's tensor-order / raw-metadata / offset-mod-4096 layout and byte-exact tensor copy;
//   * table/engram map to the existing --ple path; a GGUF drafter maps to --mtp/--dflash where this engine has
//     that route; optional libosmos-only sidecars are validated and named rather than silently dropped.
// No file is changed; no device is opened here.
#pragma once

#include <string>
#include <vector>

namespace onebit::osmos {

// True when `path` is a pack folder holding a regular osmos.json, or itself a file named osmos.json.
bool is_pack(const std::string& path);

struct Plan {
    // The GGUF (first shard) to hand to the ordinary GGUF route.
    std::string model;
    // Sidecars this engine can consume directly.
    std::vector<std::string> ple;  // --ple FILE,... (table / external engram)
    std::string mmproj;            // --mmproj (vision.mmproj)
    std::string mtp;               // --mtp HEAD.gguf
    std::string dflash;            // --dflash DRAFT.gguf
    // Human-readable lines for serve to print (no refusal line: prepare throws on an invalid/missing pack).
    std::vector<std::string> notes;
    // Cache details when delta/patch reconstruction ran.
    bool reconstructed = false;
    std::string hash;
    std::string cache_entry;
    // What was discovered, for tests and diagnostics.
    std::string pack_id;
    std::string drafter_kind;
    bool overlay_present = false;
    bool overlay_applied = false;
};

// Resolve `pack_path` (folder containing osmos.json, or path to osmos.json), validate its fields and files,
// reconstruct delta/patch into `cache_root/osmos-packs/<hash>/` if needed, and return what serve should use.
// Throws std::runtime_error with a named reason for an invalid manifest or missing file.
Plan prepare(const std::string& pack_path, const std::string& cache_root);

// The cache key: sha256 over the pack's sorted relative files (path, size, mtime, and bytes up to 1 MiB).
std::string content_hash(const std::string& pack_path);

}  // namespace onebit::osmos
