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
//
// engine#3848 item 3, step 3d: the container writer, twin of the `model.q4nx` half of pack().
#include "q4nx_container.h"

#include "forward/include/file_create.h"   // 0600, never through a symlink: a container holds weights (CodeQL cpp/world-writable-file-creation)

#include <sys/stat.h>

#include <cstdio>
#include <fstream>
#include <sstream>

namespace onebit::npu {
namespace {

constexpr uint64_t kAlign = 64;

// The converter builds its header with json.dumps(separators=(",", ":")) and no spaces, and the bytes
// are compared byte for byte, so this writes the same shape: insertion order, compact separators.
std::string json_escape(const std::string & s) {
    std::string out;
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

std::string join_u64(const std::vector<uint64_t> & v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i != 0) out += ",";
        out += std::to_string(v[i]);
    }
    out += "]";
    return out;
}

}  // namespace

std::string container_metadata_json(const std::string & source, const std::string & dtype8) {
    std::string out = "{\"format\":\"q4nx\",\"source\":\"" + json_escape(source) +
                      "\",\"converter\":\"tools/gguf_to_q4nx.py\"";
    if (!dtype8.empty()) {
        // the converter records the pattern (pack(): meta["dtype8"] = args.dtype8) so a round trip can
        // re-pack the same container; the key order matters because the header is compared byte for byte
        out += ",\"dtype8\":\"" + json_escape(dtype8) + "\"";
    }
    return out + "}";
}

bool write_container(const std::string & out_dir, const std::vector<Q4nxBlob> & blobs,
                     const std::string & source, const std::string & dtype8, Q4nxPackResult & result,
                     std::string & err) {
    result = Q4nxPackResult();
    if (blobs.empty()) {
        err = "write_container: no tensors";
        return false;
    }
    // 1. the table: 64-byte-aligned offsets, in the order the planner emitted the tensors
    std::vector<uint64_t> lo(blobs.size()), hi(blobs.size());
    uint64_t              off = 0;
    for (size_t i = 0; i < blobs.size(); ++i) {
        off += (kAlign - off % kAlign) % kAlign;
        lo[i] = off;
        off += blobs[i].bytes.size();
        hi[i] = off;
    }

    // 2. the header: the tensors in order, then __metadata__ (Python's dict keeps that order)
    std::string header = "{";
    for (size_t i = 0; i < blobs.size(); ++i) {
        if (i != 0) header += ",";
        header += "\"" + json_escape(blobs[i].name) + "\":{\"dtype\":\"" +
                  (blobs[i].bf16 ? "BF16" : "I8") + "\",\"shape\":" + join_u64(blobs[i].shape) +
                  ",\"data_offsets\":[" + std::to_string(lo[i]) + "," + std::to_string(hi[i]) + "]}";
    }
    header += ",\"__metadata__\":" + container_metadata_json(source, dtype8) + "}";
    const uint64_t pad = (kAlign - header.size() % kAlign) % kAlign;
    header.append(static_cast<size_t>(pad), ' ');

    if (mkdir(out_dir.c_str(), 0755) != 0) {
        struct stat st;
        if (stat(out_dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
            err = "write_container: cannot create " + out_dir;
            return false;
        }
    }
    const std::string path = out_dir + "/model.q4nx";
    // 0600 and O_NOFOLLOW: a container holds weights, which is the header's own test for "a dump, not a cache"
    // (file_create.h), and the file is created at a name a reader can predict.
    std::FILE * f = onebit_fopen_private_wb(path.c_str());
    if (f == nullptr) {
        err = "write_container: cannot write " + path;
        return false;
    }
    const uint64_t len = header.size();
    unsigned char  le[8];
    for (int i = 0; i < 8; ++i) {
        le[i] = static_cast<unsigned char>((len >> (8 * i)) & 0xff);
    }
    std::fwrite(le, 1, 8, f);
    std::fwrite(header.data(), 1, header.size(), f);

    // 3. the payload, at the offsets the table just published; the file is extended once so the pads
    // between blobs are zeros on disk without being written
    const uint64_t body = 8 + header.size();
    ::fseeko(f, static_cast<off_t>(body + off - 1), SEEK_SET);
    std::fputc('\0', f);
    for (size_t i = 0; i < blobs.size(); ++i) {
        ::fseeko(f, static_cast<off_t>(body + lo[i]), SEEK_SET);
        std::fwrite(blobs[i].bytes.data(), 1, blobs[i].bytes.size(), f);
        if (std::ferror(f)) {
            err = "write_container: short write at " + blobs[i].name;
            std::fclose(f);
            return false;
        }
    }
    if (std::fclose(f) != 0) {
        err = "write_container: closing " + path + " failed";
        return false;
    }
    result.header_bytes = header.size();
    result.file_bytes   = body + off;
    result.tensors      = blobs.size();
    return true;
}

}  // namespace onebit::npu
