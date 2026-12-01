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

// path_guard.h -- where a path that came out of a DOWNLOADED PACK may point.
//
// A pack is third-party input: its graph.json and its ONNX side-files name paths (`OnnxTensor::location`,
// "external_data side file, relative to the graph's directory") that this importer then opens. CodeQL's
// cpp/path-injection family flags those joins, and the finding is real in the only way that matters here: a
// pack is a file someone else wrote, so `location: "../../../../home/<user>/.ssh/id_ed25519"` would be read by
// a tool whose whole job is to open a pack and write a container -- and the bytes end up in the container the
// user then ships to someone else.
//
// The check is deliberately a REJECT, not a canonicalise-and-compare. Rejecting `..`, absolute paths, drive
// letters and backslashes means the joined path cannot leave the root directory whatever the pack says, and
// it holds for a path that does not exist yet (the importer maps files it is about to read, not ones it wrote).
// Canonicalising instead would have to resolve symlinks on the pack's side, which is exactly the thing an
// attacker controls.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace onebit::npu {

// A single path component that may name a file the tool creates or opens: no separator, no `..`/`.`, no
// drive colon, no NUL or control character. Used for names that arrive from the ENVIRONMENT (`NPU_*_ELF`
// overrides), where a bare name is the whole contract.
inline bool is_plain_filename(std::string_view name) {
    if (name.empty() || name == "." || name == ".." || name.size() > 255) return false;
    for (const char c : name) {
        if (c == '/' || c == '\\' || c == ':' || c == '\0') return false;
        if (static_cast<unsigned char>(c) < 0x20) return false;
    }
    return true;
}

// A path that came out of pack content, validated as RELATIVE and normal.
//
// Accepted: "embedding.onnx.data", "sub/weights.bin", "onnx/model.onnx_data".
// Refused: "", ".", "..", "a/../b", "../x", "/etc/passwd", "C:x", "a\\b", "a//b", "a/", "a/./b".
//
// Returns the accepted path unchanged, so callers keep the exact spelling a pack declared (and the same
// error text they had before this guard existed) when it is safe.
inline std::optional<std::string> pack_relative_path(std::string_view rel) {
    if (rel.empty() || rel.size() > 4096) return std::nullopt;
    if (rel.front() == '/' || rel.front() == '\\') return std::nullopt;              // absolute
    if (rel.size() >= 2 && rel[1] == ':') return std::nullopt;                       // C:... (drive-relative)
    std::string out;
    out.reserve(rel.size());
    std::size_t start = 0;
    while (start <= rel.size()) {
        const std::size_t slash = rel.find('/', start);
        const std::string_view comp =
            rel.substr(start, slash == std::string_view::npos ? std::string_view::npos : slash - start);
        // An empty component is "", "a//b" or a trailing "/"; "." and ".." are the traversal itself.
        if (comp.empty() || comp == "." || comp == "..") return std::nullopt;
        for (const char c : comp) {
            if (c == '\\' || c == ':' || c == '\0') return std::nullopt;
            if (static_cast<unsigned char>(c) < 0x20) return std::nullopt;
        }
        if (!out.empty()) out.push_back('/');
        out.append(comp);
        if (slash == std::string_view::npos) break;
        start = slash + 1;
    }
    if (out.empty() || out.front() == '/') return std::nullopt;
    return out;
}

// `root` + "/" + a validated relative path. Empty when the relative path is refused. `root` is not
// canonicalised: the caller's spelling is preserved (a relative pack directory stays relative, as every
// existing message in the importer assumes), and containment is a property of the relative part.
inline std::optional<std::string> pack_file_path(const std::string& root, std::string_view rel) {
    const std::optional<std::string> safe = pack_relative_path(rel);
    if (!safe) return std::nullopt;
    if (root.empty()) return *safe;
    std::string joined = root;
    if (joined.back() != '/') joined.push_back('/');
    joined.append(*safe);
    return joined;
}

}  // namespace onebit::npu
