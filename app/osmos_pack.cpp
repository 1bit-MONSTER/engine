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

#include "osmos_pack.h"

#include "hrx_runtime.h"        // sha256_hex
#include "q4nx_cache_sweep.h"   // the model-cache bound this entry respects

#include <nlohmann/json.hpp>

#include <unistd.h>  // getpid

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace onebit::osmos {
namespace {

constexpr const char* kOsmosPacksDir = "osmos-packs";
constexpr uint64_t kLayoutBlock = 4096;
constexpr const char* kDeltaKey = "osmos.delta";

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error(msg); }

std::vector<std::string> sorted_files(const std::string& dir) {
    std::vector<std::string> files;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
        std::error_code e2;
        if (!it->is_regular_file(e2)) continue;
        files.push_back(fs::relative(it->path(), dir, e2).generic_string());
    }
    std::sort(files.begin(), files.end());
    return files;
}

json read_json_file(const fs::path& p, const char* what) {
    std::ifstream f(p);
    if (!f) fail(std::string(what) + ": cannot read " + p.string());
    try {
        return json::parse(f);
    } catch (const std::exception& e) {
        fail(std::string(what) + ": " + e.what());
    }
}

std::string abs_joined(const fs::path& root, const std::string& rel) {
    if (rel.empty()) return {};
    std::error_code ec;
    fs::path p(rel);
    if (p.is_absolute()) return p.lexically_normal().string();
    return (root / p).lexically_normal().string();
}

// ----------------------------------------------------------------------------- GGUF raw reader / writer
// Keeps every metadata entry's raw bytes so a reconstructed shard carries unknown metadata verbatim.

struct RawKv {
    std::string key;
    uint32_t type = 0;
    std::string raw;  // key-len, key, type, value -- exactly as in the GGUF header
};

struct RawTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t rel_offset = 0;
    uint64_t abs_offset = 0;
    uint64_t nbytes = 0;
    std::string src_path;
};

struct RawGguf {
    std::string path;
    uint32_t version = 0;
    uint64_t align = 32;
    std::vector<RawKv> kv;
    std::vector<RawTensor> tensors;
    uint64_t data_start = 0;
};

uint32_t le32(const char* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}
uint64_t le64(const char* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

// GGML type -> (elements per block, bytes per block). Types a GGUF of ours can carry; unknown is refused.
bool ggml_type_size(uint32_t type, uint64_t& elems, uint64_t& bytes) {
    switch (type) {
        case 0: elems = 1; bytes = 4; return true;      // F32
        case 1: elems = 1; bytes = 2; return true;      // F16
        case 2: elems = 32; bytes = 18; return true;    // Q4_0
        case 3: elems = 32; bytes = 20; return true;    // Q4_1
        case 6: elems = 32; bytes = 22; return true;    // Q5_0
        case 7: elems = 32; bytes = 24; return true;    // Q5_1
        case 8: elems = 32; bytes = 34; return true;    // Q8_0
        case 9: elems = 32; bytes = 36; return true;    // Q8_1
        case 10: elems = 256; bytes = 84; return true;  // Q2_K
        case 11: elems = 256; bytes = 110; return true; // Q3_K
        case 12: elems = 256; bytes = 144; return true; // Q4_K
        case 13: elems = 256; bytes = 176; return true; // Q5_K
        case 14: elems = 256; bytes = 210; return true; // Q6_K
        case 15: elems = 256; bytes = 292; return true; // Q8_K
        case 16: elems = 256; bytes = 66; return true;  // IQ2_XXS
        case 17: elems = 256; bytes = 74; return true;  // IQ2_XS
        case 18: elems = 256; bytes = 98; return true;  // IQ3_XXS
        case 19: elems = 256; bytes = 50; return true;  // IQ1_S
        case 20: elems = 32; bytes = 18; return true;   // IQ4_NL
        case 21: elems = 256; bytes = 110; return true; // IQ3_S
        case 22: elems = 256; bytes = 82; return true;  // IQ2_S
        case 23: elems = 256; bytes = 136; return true; // IQ4_XS
        case 24: elems = 1; bytes = 1; return true;     // I8
        case 25: elems = 1; bytes = 2; return true;     // I16
        case 26: elems = 1; bytes = 4; return true;     // I32
        case 27: elems = 1; bytes = 8; return true;     // I64
        case 28: elems = 1; bytes = 8; return true;     // F64
        case 29: elems = 256; bytes = 56; return true;  // IQ1_M
        case 30: elems = 1; bytes = 2; return true;     // BF16
        case 34: elems = 256; bytes = 54; return true;  // TQ1_0
        case 35: elems = 256; bytes = 66; return true;  // TQ2_0
        case 39: elems = 32; bytes = 17; return true;   // MXFP4
        case 40: elems = 64; bytes = 36; return true;   // NVFP4
        case 41: elems = 128; bytes = 18; return true;  // Q1_0
        case 42: elems = 64; bytes = 18; return true;   // Q2_0
        case 100: elems = 32; bytes = 18; return true;  // ROCmFP4
        case 101: elems = 32; bytes = 17; return true;  // ROCmFP4_FAST
        default: return false;
    }
}

uint32_t scalar_kv_size(uint32_t t) {
    static const int s[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    return (t < 13 && s[t] > 0) ? static_cast<uint32_t>(s[t]) : 0;
}

uint64_t align_up(uint64_t v, uint64_t a) { return a ? ((v + a - 1) / a * a) : v; }

std::string read_bytes(std::ifstream& f, uint64_t n, const std::string& path) {
    if (n > (1ull << 31)) fail(path + ": GGUF string/header field too large (" + std::to_string(n) + " bytes)");
    std::string s(static_cast<size_t>(n), '\0');
    if (n && !f.read(s.data(), static_cast<std::streamsize>(n))) fail(path + ": short read in GGUF header");
    return s;
}

RawGguf parse_gguf(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail(path + ": cannot open GGUF");
    RawGguf g;
    g.path = path;
    auto read = [&](void* p, size_t n) {
        if (!f.read(static_cast<char*>(p), static_cast<std::streamsize>(n))) fail(path + ": short read in GGUF header");
    };
    char magic[4];
    read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) fail(path + ": not a GGUF file");
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    read(&version, 4);
    read(&n_tensors, 8);
    read(&n_kv, 8);
    if (version < 2 || version > 3) fail(path + ": GGUF version " + std::to_string(version) + " not supported");
    if (n_kv > (1ull << 24) || n_tensors > (1ull << 24)) fail(path + ": GGUF header counts out of range");
    g.version = version;
    g.align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::streampos start = f.tellg();
        std::string key = read_bytes(f, [&] {
            uint64_t n = 0;
            read(&n, 8);
            return n;
        }(), path);
        uint32_t type = 0;
        read(&type, 4);
        auto skip_value = [&](uint32_t t) {
            if (t == 8) {
                uint64_t n = 0;
                read(&n, 8);
                if (n && !f.seekg(static_cast<std::streamoff>(n), std::ios::cur)) fail(path + ": short read in GGUF string");
            } else if (t == 9) {
                uint32_t et = 0;
                uint64_t n = 0;
                read(&et, 4);
                read(&n, 8);
                if (et == 8) {
                    for (uint64_t j = 0; j < n; ++j) {
                        uint64_t m = 0;
                        read(&m, 8);
                        if (m && !f.seekg(static_cast<std::streamoff>(m), std::ios::cur))
                            fail(path + ": short read in GGUF string array");
                    }
                } else {
                    const uint32_t es = scalar_kv_size(et);
                    if (!es) fail(path + ": unsupported GGUF array element type " + std::to_string(et));
                    if (n > (1ull << 40) / es) fail(path + ": GGUF array too large");
                    if (n && !f.seekg(static_cast<std::streamoff>(n * es), std::ios::cur))
                        fail(path + ": short read in GGUF array");
                }
            } else {
                const uint32_t s = scalar_kv_size(t);
                if (!s) fail(path + ": unsupported GGUF metadata type " + std::to_string(t));
                if (!f.seekg(static_cast<std::streamoff>(s), std::ios::cur)) fail(path + ": short read in GGUF scalar");
            }
        };
        skip_value(type);
        const std::streampos end = f.tellg();
        RawKv kv;
        kv.key = key;
        kv.type = type;
        kv.raw.resize(static_cast<size_t>(end - start));
        f.seekg(start);
        read(kv.raw.data(), kv.raw.size());
        f.seekg(end);
        if (key == "general.alignment" && type == 4 && kv.raw.size() >= 4) {
            const uint64_t a = le32(kv.raw.data() + kv.raw.size() - 4);
            if (a && (a & (a - 1)) == 0 && a <= (1ull << 20)) g.align = a;
        }
        g.kv.push_back(std::move(kv));
    }
    std::vector<RawTensor> raw_tensors;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        RawTensor t;
        uint64_t nlen = 0;
        read(&nlen, 8);
        t.name = read_bytes(f, nlen, path);
        uint32_t nd = 0;
        read(&nd, 4);
        if (nd == 0 || nd > 8) fail(path + ": invalid GGUF tensor dimensions for " + t.name);
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) read(&t.dims[d], 8);
        read(&t.type, 4);
        read(&t.rel_offset, 8);
        uint64_t ne = 1;
        for (uint64_t d : t.dims) {
            if (d == 0 || ne > UINT64_MAX / d) fail(path + ": invalid tensor shape for " + t.name);
            ne *= d;
        }
        uint64_t per = 0, bytes = 0;
        if (!ggml_type_size(t.type, per, bytes)) fail(path + ": tensor " + t.name + " has GGML type " + std::to_string(t.type) + " not supported by the pack assembler");
        if (ne % per) fail(path + ": tensor " + t.name + " shape is not a whole number of " + std::to_string(t.type) + " blocks");
        t.nbytes = ne / per * bytes;
        t.src_path = path;
        raw_tensors.push_back(std::move(t));
    }
    const uint64_t data_start = align_up(static_cast<uint64_t>(f.tellg()), g.align);
    for (auto& t : raw_tensors) t.abs_offset = data_start + t.rel_offset;
    g.data_start = data_start;
    g.tensors = std::move(raw_tensors);
    return g;
}

bool kv_string(const RawKv& kv, std::string& out) {
    if (kv.type != 8) return false;
    // raw: u64 key_len, key bytes, u32 type, u64 str_len, str bytes
    if (kv.raw.size() < 8) return false;
    const uint64_t klen = le64(kv.raw.data());
    if (kv.raw.size() < 8 + klen + 4 + 8) return false;
    const uint64_t n = le64(kv.raw.data() + 8 + klen + 4);
    if (kv.raw.size() < 8 + klen + 4 + 8 + n) return false;
    out.assign(kv.raw.data() + 8 + klen + 4 + 8, static_cast<size_t>(n));
    return true;
}
bool kv_u32(const RawKv& kv, uint32_t& out) {
    if (kv.type != 4 || kv.raw.size() < 8) return false;
    const uint64_t klen = le64(kv.raw.data());
    if (klen > kv.raw.size() || kv.raw.size() < 8 + klen + 4 + 4) return false;
    out = le32(kv.raw.data() + 8 + klen + 4);
    return true;
}

std::string gguf_string_meta_raw(const RawGguf& g, const char* key) {
    for (const auto& kv : g.kv)
        if (kv.key == key) {
            std::string s;
            if (kv_string(kv, s)) return s;
        }
    return {};
}
bool gguf_u32_meta_raw(const RawGguf& g, const char* key, uint32_t& out) {
    for (const auto& kv : g.kv)
        if (kv.key == key) return kv_u32(kv, out);
    return false;
}

void copy_region(std::ifstream& src, uint64_t src_off, std::ofstream& dst, uint64_t dst_off, uint64_t nbytes,
                 const std::string& what) {
    if (!src) fail(what + ": source stream is not open");
    src.seekg(static_cast<std::streamoff>(src_off));
    if (!src) fail(what + ": cannot seek source at " + std::to_string(src_off));
    dst.seekp(static_cast<std::streamoff>(dst_off));
    if (!dst) fail(what + ": cannot seek output at " + std::to_string(dst_off));
    std::vector<char> buf(1u << 20);
    uint64_t left = nbytes;
    while (left) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(left, buf.size()));
        src.read(buf.data(), static_cast<std::streamsize>(n));
        if (!src) fail(what + ": short read from source");
        dst.write(buf.data(), static_cast<std::streamsize>(n));
        if (!dst) fail(what + ": short write to output");
        left -= n;
    }
}

uint64_t raw_info_size(const RawTensor& t) {
    return 8 + t.name.size() + 4 + 8 * t.dims.size() + 4 + 8;
}

std::vector<uint64_t> layout_offsets(const std::vector<RawTensor>& entries, uint64_t data0, uint64_t align) {
    std::vector<uint64_t> rel;
    rel.reserve(entries.size());
    uint64_t cur = 0;
    for (const auto& e : entries) {
        uint64_t r = align_up(cur, align);
        // Preserve each tensor's absolute offset modulo 4096 (gguf_assemble's layout): unchanged tensors can share
        // filesystem blocks, and the output is deterministic.
        const uint64_t want_mod = (e.abs_offset + kLayoutBlock - (data0 % kLayoutBlock)) % kLayoutBlock;
        r += (want_mod + kLayoutBlock - (r % kLayoutBlock)) % kLayoutBlock;
        rel.push_back(r);
        cur = r + e.nbytes;
    }
    return rel;
}

void write_gguf(const std::string& out_path, uint32_t version, uint64_t align, const std::vector<RawKv>& kv,
                const std::vector<RawTensor>& tensors, bool verify) {
    if (!align || (align & (align - 1))) fail(out_path + ": invalid GGUF alignment " + std::to_string(align));
    if (align < 32) align = 32;
    uint64_t header_len = 4 + 4 + 8 + 8;
    for (const auto& k : kv) header_len += k.raw.size();
    for (const auto& t : tensors) header_len += raw_info_size(t);
    const uint64_t data0 = align_up(header_len, align);
    const std::vector<uint64_t> rel = layout_offsets(tensors, data0, align);
    uint64_t end = 0;
    for (size_t i = 0; i < tensors.size(); ++i) end = std::max(end, rel[i] + tensors[i].nbytes);

    std::ofstream w(out_path, std::ios::binary | std::ios::trunc);  // file-create-ok: writes the assembled shard into serve's private temp cache entry, renamed into place
    if (!w) fail(out_path + ": cannot write output GGUF");
    auto put = [&](const void* p, size_t n) {
        if (!w.write(static_cast<const char*>(p), static_cast<std::streamsize>(n))) fail(out_path + ": write failed");
    };
    put("GGUF", 4);
    put(&version, 4);
    const uint64_t nt = tensors.size(), nkv = kv.size();
    put(&nt, 8);
    put(&nkv, 8);
    for (const auto& k : kv) put(k.raw.data(), k.raw.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const uint64_t nl = t.name.size();
        put(&nl, 8);
        put(t.name.data(), t.name.size());
        const uint32_t nd = static_cast<uint32_t>(t.dims.size());
        put(&nd, 4);
        for (uint64_t d : t.dims) put(&d, 8);
        put(&t.type, 4);
        put(&rel[i], 8);
    }
    const uint64_t here = static_cast<uint64_t>(w.tellp());
    if (here > data0) fail(out_path + ": header exceeds aligned data start");
    std::vector<char> zeros(static_cast<size_t>(data0 - here), '\0');
    if (!zeros.empty()) put(zeros.data(), zeros.size());
    w.close();
    if (!w) fail(out_path + ": final flush failed");
    // Size the file to data0 + end, then copy each tensor's bytes from its source at data0 + rel[i].
    {
        std::fstream out(out_path, std::ios::binary | std::ios::in | std::ios::out);
        if (!out) fail(out_path + ": cannot open output for tensor copies");
        if (end == 0) {
            out.seekp(static_cast<std::streamoff>(data0));
        } else {
            out.seekp(static_cast<std::streamoff>(data0 + end - 1));
            if (!out) fail(out_path + ": cannot extend output GGUF");
            out.put('\0');
        }
        if (!out) fail(out_path + ": cannot size output GGUF");
        std::string open_path;
        std::ifstream src;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            if (t.nbytes == 0) continue;
            if (open_path != t.src_path) {
                src.close();
                src.open(t.src_path, std::ios::binary);  // file-create-ok: read-only reopen of a tensor source
                if (!src) fail(t.src_path + ": cannot open tensor source");
                open_path = t.src_path;
            }
            // copy source region to output at data0 + rel[i]
            src.seekg(static_cast<std::streamoff>(t.abs_offset));
            if (!src) fail(t.src_path + ": cannot seek tensor " + t.name);
            out.seekp(static_cast<std::streamoff>(data0 + rel[i]));
            if (!out) fail(out_path + ": cannot seek output tensor " + t.name);
            std::vector<char> buf(1u << 20);
            uint64_t left = t.nbytes;
            while (left) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(left, buf.size()));
                src.read(buf.data(), static_cast<std::streamsize>(n));
                if (!src) fail(t.src_path + ": short read on tensor " + t.name);
                out.write(buf.data(), static_cast<std::streamsize>(n));
                if (!out) fail(out_path + ": short write on tensor " + t.name);
                left -= n;
            }
        }
    }
    if (verify) {
        RawGguf g = parse_gguf(out_path);
        if (g.tensors.size() != tensors.size()) fail(out_path + ": written output has wrong tensor count");
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& e = tensors[i];
            const auto& o = g.tensors[i];
            if (e.name != o.name || e.dims != o.dims || e.type != o.type || e.nbytes != o.nbytes)
                fail(out_path + ": written tensor metadata differs for " + e.name);
            if ((o.abs_offset % kLayoutBlock) != (e.abs_offset % kLayoutBlock))
                fail(out_path + ": written tensor " + e.name + " breaks the offset-mod-4096 layout");
            std::ifstream s(e.src_path, std::ios::binary), d(out_path, std::ios::binary);
            s.seekg(static_cast<std::streamoff>(e.abs_offset));
            d.seekg(static_cast<std::streamoff>(o.abs_offset));
            std::vector<char> a(1u << 20), b(1u << 20);
            uint64_t left = e.nbytes;
            while (left) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(left, a.size()));
                s.read(a.data(), static_cast<std::streamsize>(n));
                d.read(b.data(), static_cast<std::streamsize>(n));
                if (!s || !d) fail(out_path + ": short read verifying tensor " + e.name);
                if (std::memcmp(a.data(), b.data(), n) != 0)
                    fail(out_path + ": written tensor " + e.name + " bytes differ from its source");
                left -= n;
            }
        }
    }
}

RawGguf parse_repl(const std::string& path) {
    RawGguf g = parse_gguf(path);
    return g;
}

std::string basename_of(const std::string& p) { return fs::path(p).filename().string(); }

// Expand `<name>-00001-of-0000N.gguf` to its sibling shards when the pattern matches.
std::vector<std::string> shard_list_for(const std::string& model_path) {
    std::error_code ec;
    const fs::path p(model_path);
    if (!fs::is_regular_file(p, ec)) fail("model path does not exist: " + model_path);
    if (!p.has_filename()) fail("model path has no file name: " + model_path);
    const std::string name = p.filename().string();
    // Find "-NNNNN-of-MMMMM.gguf" suffix.
    const std::string suffix = ".gguf";
    if (name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        const std::string stem = name.substr(0, name.size() - suffix.size());
        const size_t pos = stem.rfind("-of-");
        if (pos != std::string::npos && pos >= 6 && pos + 4 + 5 == stem.size()) {
            bool digits = stem[pos - 6] == '-';
            for (size_t i = pos - 5; i < pos; ++i) digits = digits && std::isdigit(static_cast<unsigned char>(stem[i]));
            for (size_t i = pos + 4; i < stem.size(); ++i) digits = digits && std::isdigit(static_cast<unsigned char>(stem[i]));
            if (digits) {
                const int no = std::stoi(stem.substr(pos - 5, 5));
                const int count = std::stoi(stem.substr(pos + 4, 5));
                if (count >= 1 && count <= 99999 && no >= 1 && no <= count) {
                    const std::string prefix = stem.substr(0, pos - 6);
                    std::vector<std::string> out;
                    for (int i = 1; i <= count; ++i) {
                        char buf[64];
                        std::snprintf(buf, sizeof buf, "-%05d-of-%05d.gguf", i, count);
                        const fs::path q = p.parent_path() / (prefix + buf);
                        if (!fs::is_regular_file(q, ec))
                            fail("split GGUF shard missing beside " + model_path + ": " + q.string());
                        out.push_back(q.string());
                    }
                    return out;
                }
            }
        }
    }
    return {model_path};
}

// ----------------------------------------------------------------------------- manifest resolution

struct Resolved {
    std::string manifest_path;
    std::string root;
    std::string pack_id;
    std::string model_raw;
    std::vector<std::string> shards;
    std::vector<std::string> table, engram, delta, patch, overlay, drafter, picks, lsa, npu;
    std::string drafter_kind;
    std::string drafter_feature;
    std::string mmproj_raw;
    std::vector<std::string> recur;
    bool has_overlay = false;
};

std::vector<std::string> path_list_field(const json& m, const char* key, const fs::path& root) {
    if (!m.contains(key) || m[key].is_null()) return {};
    const auto& v = m[key];
    std::vector<std::string> rel;
    if (v.is_string()) {
        rel.push_back(v.get<std::string>());
    } else if (v.is_array()) {
        for (const auto& x : v) {
            if (!x.is_string()) fail(std::string("osmos.json: field ") + key + " must be a path or a list of paths");
            rel.push_back(x.get<std::string>());
        }
    } else {
        fail(std::string("osmos.json: field ") + key + " must be a path or a list of paths");
    }
    std::vector<std::string> out;
    for (const auto& s : rel) out.push_back(abs_joined(root, s));
    return out;
}

Resolved resolve_manifest(const std::string& pack_path) {
    std::error_code ec;
    fs::path mpath(pack_path);
    fs::path root;
    if (fs::is_directory(mpath, ec)) {
        root = mpath;
        mpath = mpath / "osmos.json";
    } else {
        root = mpath.parent_path();
        if (root.empty()) root = ".";
    }
    if (!fs::is_regular_file(mpath, ec)) fail("libosmos pack: missing " + mpath.string());
    json m = read_json_file(mpath, "osmos.json");
    if (!m.is_object()) fail("osmos.json: root is not an object");
    if (!m.contains("pack") || !m["pack"].is_string() || m["pack"].get<std::string>().empty())
        fail("osmos.json: no pack id");
    if (!m.contains("model") || !m["model"].is_string() || m["model"].get<std::string>().empty())
        fail("osmos.json: no model path");
    Resolved r;
    r.manifest_path = mpath.lexically_normal().string();
    r.root = root.lexically_normal().string();
    r.pack_id = m["pack"].get<std::string>();
    r.model_raw = m["model"].get<std::string>();
    for (const char* k : {"shards", "delta", "patch", "overlay", "picks", "lsa", "engram", "drafter"}) {
        if (!m.contains(k) || m[k].is_null()) continue;
        if (!m[k].is_string() && !m[k].is_array())
            fail(std::string("osmos.json: field ") + k + " must be a path or a list of paths");
    }
    r.shards = path_list_field(m, "shards", root);
    r.delta = path_list_field(m, "delta", root);
    r.patch = path_list_field(m, "patch", root);
    r.overlay = path_list_field(m, "overlay", root);
    r.picks = path_list_field(m, "picks", root);
    r.lsa = path_list_field(m, "lsa", root);
    r.engram = path_list_field(m, "engram", root);
    r.drafter = path_list_field(m, "drafter", root);
    if (m.contains("table") && !m["table"].is_null()) {
        const auto& t = m["table"];
        if (t.is_string()) {
            r.table.push_back(abs_joined(root, t.get<std::string>()));
        } else if (t.is_object()) {
            if (!t.contains("file") || !t["file"].is_string() || t["file"].get<std::string>().empty())
                fail("osmos.json: table has no file");
            if (t.contains("slot") && !t["slot"].is_null()) {
                const auto& s = t["slot"];
                if (!s.is_array() || s.size() != 2 || !s[0].is_number_integer() || !s[1].is_number_integer() ||
                    s[0].get<long long>() < 0 || s[1].get<long long>() <= 0)
                    fail("osmos.json: table slot must be [no, count] with non-negative integers and count > 0");
            }
            r.table.push_back(abs_joined(root, t["file"].get<std::string>()));
        } else {
            fail("osmos.json: table must be a path or {file, slot}");
        }
    }
    if (m.contains("drafter_kind") && !m["drafter_kind"].is_null()) {
        if (!m["drafter_kind"].is_string()) fail("osmos.json: drafter_kind must be a string");
        r.drafter_kind = m["drafter_kind"].get<std::string>();
        static const char* kinds[] = {"dspark", "mtp", "dfly", "dflash", "dflash2", "inline"};
        if (std::find(std::begin(kinds), std::end(kinds), r.drafter_kind) == std::end(kinds))
            fail("osmos.json: drafter_kind " + r.drafter_kind + " is not one of dspark/mtp/dfly/dflash/dflash2/inline");
    }
    if (m.contains("drafter_feature") && !m["drafter_feature"].is_null()) {
        if (!m["drafter_feature"].is_string()) fail("osmos.json: drafter_feature must be a string");
        r.drafter_feature = m["drafter_feature"].get<std::string>();
    }
    if (m.contains("vision") && !m["vision"].is_null()) {
        if (!m["vision"].is_object()) fail("osmos.json: vision must be an object");
        if (m["vision"].contains("mmproj") && m["vision"]["mmproj"].is_string())
            r.mmproj_raw = m["vision"]["mmproj"].get<std::string>();
        else if (m["vision"].contains("mmproj"))
            fail("osmos.json: vision.mmproj must be a path");
    }
    if (m.contains("recur") && !m["recur"].is_null()) {
        if (m["recur"].is_string()) r.recur.push_back(m["recur"].get<std::string>());
        else if (m["recur"].is_object() && m["recur"].contains("path") && m["recur"]["path"].is_string())
            r.recur.push_back(abs_joined(root, m["recur"]["path"].get<std::string>()));
    }
    if (m.contains("npu") && m["npu"].is_string() && !m["npu"].get<std::string>().empty())
        r.npu.push_back(abs_joined(root, m["npu"].get<std::string>()));
    // A string "inline" is the one non-path drafter value.
    if (r.drafter.size() == 1 && r.drafter[0].size() >= 7 && r.drafter[0].compare(r.drafter[0].size() - 6, 6, "inline") == 0 &&
        r.drafter_kind == "inline") {
        // keep path resolution below: encoded specially via raw string later
    }
    r.has_overlay = !r.overlay.empty();
    return r;
}

bool path_exists(const std::string& p) {
    std::error_code ec;
    return fs::exists(p, ec);
}

void require_paths(const std::vector<std::string>& v, const char* field) {
    for (const auto& p : v)
        if (!path_exists(p)) fail(std::string("osmos.json: ") + field + " file does not exist: " + p);
}

// Validate a DSpark drafter directory's json + bin index (libosmos dspark_index rules); no tensor is read.
void validate_dspark_dir(const std::string& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) fail("osmos.json: drafter is not a directory: " + dir);
    const fs::path jp = fs::path(dir) / "dspark.json";
    const fs::path bp = fs::path(dir) / "dspark.bin";
    if (!fs::is_regular_file(jp, ec)) fail("osmos drafter: missing dspark.json in " + dir);
    if (!fs::is_regular_file(bp, ec)) fail("osmos drafter: missing dspark.bin in " + dir);
    const uint64_t bsz = fs::file_size(bp, ec);
    if (ec) fail("osmos drafter: cannot stat dspark.bin in " + dir);
    json j = read_json_file(jp, "dspark.json");
    if (!j.is_object()) fail("dspark.json: not a JSON object");
    if (!j.contains("tensors") || !j["tensors"].is_array()) fail("dspark.json: tensors missing or not a list");
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto& row : j["tensors"]) {
        if (!row.is_array() || row.size() != 5) fail("dspark.json: a tensor entry it cannot read");
        const std::string name = row[0].is_string() ? row[0].get<std::string>() : "";
        if (name.empty() || name.size() >= 64 || name.find('\0') != std::string::npos)
            fail("dspark.json: invalid tensor name");
        if (!row[1].is_string()) fail("dspark.json: a tensor type is not a string");
        const std::string typ = row[1].get<std::string>();
        static const std::pair<const char*, uint64_t> kTypes[] = {
            {"F32", 4}, {"F16", 2}, {"Q4_0", 18}, {"Q4_1", 20}, {"Q5_1", 24}, {"Q8_0", 34}, {"Q4_K", 144},
            {"Q5_K", 176}, {"Q2_K", 84}, {"Q3_K", 110}, {"Q6_K", 210}, {"IQ2_XXS", 66}, {"IQ2_XS", 74},
            {"IQ3_XXS", 98}, {"IQ1_S", 50}, {"IQ3_S", 110}, {"IQ4_NL", 18}, {"IQ2_S", 82}, {"IQ4_XS", 136},
            {"I32", 4}, {"I64", 8}, {"IQ1_M", 56}, {"BF16", 2}, {"MXFP4", 17}, {"NVFP4", 36}, {"Q2_0", 18},
            {"MXFP8", 33}, {"FP8_128", 132}, {"F8_E4M3", 1}};
        bool known = false;
        for (const auto& [n, b] : kTypes) known = known || typ == n;
        if (!known) fail("dspark.json: a tensor of a type it does not know: " + typ);
        if (!row[2].is_number_unsigned() || !row[3].is_number_unsigned())
            fail("dspark.json: a tensor entry it cannot read");
        const uint64_t off = row[2].get<uint64_t>(), nb = row[3].get<uint64_t>();
        if (off > bsz || nb > bsz - off) fail("dspark.json: a tensor past the end of dspark.bin");
        if (!row[4].is_array() || row[4].empty() || row[4].size() > 4)
            fail("dspark.json: a tensor's dims it cannot read");
        uint64_t vals = 1;
        for (const auto& d : row[4]) {
            if (!d.is_number_unsigned() || d.get<uint64_t>() == 0) fail("dspark.json: invalid tensor dims");
            const uint64_t dv = d.get<uint64_t>();
            if (vals > UINT64_MAX / dv) fail("dspark.json: tensor dims overflow");
            vals *= dv;
        }
        ranges.emplace_back(off, off + nb);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i].first < ranges[i - 1].second) fail("dspark.json: two tensors' bytes overlap");
}

// Replace base shards with replacement tensors/metadata; returns output shard paths.
std::vector<std::string> reconstruct(const std::vector<std::string>& base_shards,
                                     const std::vector<std::string>& repl_paths,
                                     const std::vector<std::string>& out_paths, bool verify) {
    if (base_shards.size() != out_paths.size()) fail("internal: base/out shard count mismatch");
    std::vector<RawGguf> bases;
    bases.reserve(base_shards.size());
    for (const auto& p : base_shards) bases.push_back(parse_gguf(p));
    std::vector<RawTensor> replacements;
    std::vector<RawKv> meta_replace;
    for (const auto& rp : repl_paths) {
        RawGguf r = parse_repl(rp);
        for (auto t : r.tensors) {
            t.src_path = rp;
            t.abs_offset = r.data_start + t.rel_offset;
            replacements.push_back(std::move(t));
        }
        bool has_delta = false;
        for (const auto& k : r.kv)
            if (k.key == kDeltaKey) has_delta = true;
        if (has_delta) {
            for (const auto& k : r.kv) {
                if (k.key.rfind("general.alignment", 0) == 0 || k.key.rfind("split.", 0) == 0 ||
                    k.key == kDeltaKey || k.key == "general.architecture")
                    continue;
                meta_replace.push_back(k);
            }
        }
    }
    std::vector<std::string> base_names;
    for (const auto& b : bases)
        for (const auto& t : b.tensors) base_names.push_back(t.name);
    std::sort(base_names.begin(), base_names.end());
    for (const auto& r : replacements) {
        if (!std::binary_search(base_names.begin(), base_names.end(), r.name))
            fail("osmos delta/patch: replacement tensor the base does not have: " + r.name);
    }
    // Dedup replacements: later wins (patch after delta order is caller's order); require dims match base.
    std::vector<std::string> outputs;
    for (size_t si = 0; si < bases.size(); ++si) {
        const auto& b = bases[si];
        std::vector<RawTensor> entries;
        size_t changed = 0;
        for (const auto& t0 : b.tensors) {
            RawTensor t = t0;
            t.src_path = b.path;
            t.abs_offset = b.data_start + t0.rel_offset;
            const RawTensor* rep = nullptr;
            for (const auto& r : replacements)
                if (r.name == t.name) rep = &r;  // last replacement wins
            if (rep) {
                if (rep->dims != t.dims)
                    fail("osmos delta/patch: replacement dimension mismatch for " + t.name);
                t.type = rep->type;
                t.nbytes = rep->nbytes;
                t.src_path = rep->src_path;
                t.abs_offset = rep->abs_offset;
                ++changed;
            }
            entries.push_back(std::move(t));
        }
        std::vector<RawKv> kv = b.kv;
        bool meta_changed = false;
        if (si == 0 && !meta_replace.empty()) {
            for (const auto& mk : meta_replace) {
                bool found = false;
                for (auto& k : kv) {
                    if (k.key == mk.key) {
                        k = mk;
                        found = true;
                        break;
                    }
                }
                if (!found) kv.push_back(mk);
                meta_changed = true;
            }
        }
        if (changed == 0 && !meta_changed) {
            // unchanged shard: symlink to the base (or copy if symlink fails); no full copy.
            std::error_code ec;
            const fs::path op(out_paths[si]);
            fs::remove(op, ec);
            const std::string absbase = fs::absolute(b.path, ec).string();
            fs::create_symlink(absbase, op, ec);
            if (ec) {
                ec.clear();
                fs::copy_file(b.path, op, fs::copy_options::overwrite_existing, ec);
                if (ec) fail("osmos delta/patch: cannot link/copy unchanged shard " + b.path + ": " + ec.message());
            }
        } else {
            write_gguf(out_paths[si], b.version, b.align, kv, entries, verify);
        }
        outputs.push_back(out_paths[si]);
    }
    // Every replacement tensor must have matched a base tensor.
    for (const auto& r : replacements) {
        bool used = false;
        for (const auto& b : bases)
            for (const auto& t : b.tensors)
                if (t.name == r.name) used = true;
        if (!used) fail("osmos delta/patch: replacement tensor not applied: " + r.name);
    }
    return outputs;
}

}  // namespace

bool is_pack(const std::string& path) {
    std::error_code ec;
    const fs::path p(path);
    if (fs::is_directory(p, ec)) return fs::is_regular_file(p / "osmos.json", ec);
    return p.filename() == "osmos.json";
}

std::string content_hash(const std::string& pack_path) {
    std::error_code ec;
    fs::path p(pack_path);
    std::string dir = fs::is_directory(p, ec) ? p.string() : p.parent_path().string();
    if (dir.empty()) dir = ".";
    std::string blob;
    for (const std::string& rel : sorted_files(dir)) {
        const fs::path f = fs::path(dir) / rel;
        const uintmax_t size = fs::file_size(f, ec);
        if (ec) continue;
        const auto mtime = fs::last_write_time(f, ec);
        const long long secs = ec ? 0 : (long long)std::chrono::duration_cast<std::chrono::seconds>(
                                          mtime.time_since_epoch()).count();
        blob += rel;
        blob += '\0';
        blob += std::to_string(size);
        blob += '\0';
        blob += std::to_string(secs);
        blob += '\0';
        if (size <= (1u << 20)) {
            std::ifstream in(f, std::ios::binary);
            if (in) blob.append(std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()));
            blob += '\0';
        }
    }
    return sha256_hex(reinterpret_cast<const uint8_t*>(blob.data()), blob.size());
}

Plan prepare(const std::string& pack_path, const std::string& cache_root) {
    Resolved r = resolve_manifest(pack_path);
    Plan plan;
    plan.pack_id = r.pack_id;
    // Resolve model/shards.
    const std::string model_abs = abs_joined(r.root, r.model_raw);
    std::vector<std::string> base_shards = r.shards.empty() ? shard_list_for(model_abs) : r.shards;
    if (!r.shards.empty()) {
        for (const auto& p : base_shards)
            if (!path_exists(p)) fail("osmos.json: shard file does not exist: " + p);
    }
    require_paths(r.table, "table");
    require_paths(r.engram, "engram");
    require_paths(r.delta, "delta");
    require_paths(r.patch, "patch");
    require_paths(r.overlay, "overlay");
    require_paths(r.picks, "picks");
    require_paths(r.lsa, "lsa");
    require_paths(r.npu, "npu");
    if (r.drafter.size() == 1 && r.drafter[0] == abs_joined(r.root, "inline")) {
        // path_list_field turned "inline" into "<root>/inline"; restore below by checking raw manifest? handled
        // before via drafter_kind == inline? We detect raw string "inline" from manifest again.
    }
    // Re-read raw drafter string if it was the literal "inline".
    json m = read_json_file(r.manifest_path, "osmos.json");
    std::string drafter_inline;
    if (m.contains("drafter") && m["drafter"].is_string()) drafter_inline = m["drafter"].get<std::string>();
    const bool inline_drafter = drafter_inline == "inline";
    if (inline_drafter) r.drafter.clear();

    plan.ple = r.table;
    for (const auto& e : r.engram)
        if (std::find(plan.ple.begin(), plan.ple.end(), e) == plan.ple.end()) plan.ple.push_back(e);
    if (!r.mmproj_raw.empty()) {
        plan.mmproj = abs_joined(r.root, r.mmproj_raw);
        if (!path_exists(plan.mmproj)) fail("osmos.json: vision.mmproj does not exist: " + plan.mmproj);
    }

    // Optional abliteration overlay: only behind explicit opt-in (owner decision), otherwise ignored with a note.
    std::vector<std::string> repl_paths = r.delta;
    repl_paths.insert(repl_paths.end(), r.patch.begin(), r.patch.end());
    plan.overlay_present = r.has_overlay;
    if (r.has_overlay) {
        const char* ov = std::getenv("ONEBIT_OSMOS_OVERLAY");
        const bool opt_in = ov && (std::strcmp(ov, "1") == 0 || std::strcmp(ov, "true") == 0 || std::strcmp(ov, "TRUE") == 0);
        if (!opt_in) {
            plan.notes.push_back("1bit serve: libosmos pack " + r.pack_id + " has an overlay; not applied (set ONEBIT_OSMOS_OVERLAY=1 to opt in): " + r.overlay[0]);
        } else {
            // An already-decoded overlay (GGUF with model tensor names) is applied as a replacement. The installer's
            // derived overlay is this decoded GGUF; an XOR patch needs its key (not present in osmos.json), so refuse
            // it by name rather than silently applying a wrong one.
            for (const auto& op : r.overlay) {
                RawGguf g = parse_gguf(op);
                const std::string enc = gguf_string_meta_raw(g, "general.encrypt_type");
                if (enc == "xor") {
                    std::string key_path = op + ".key";
                    if (!path_exists(key_path)) fail("osmos overlay: " + op + " is an XOR patch and no " + key_path + " is present; use the pack's decoded overlay or pass the key beside it");
                    // Decode XOR patch variants into replacement tensors is not needed for the decoded overlay form;
                    // fail with a clear named reason rather than applying raw encrypted bytes.
                    fail("osmos overlay: XOR patch " + op + " needs --overlay decoding keyed by its patch file; the installed pack normally names the already-decoded overlay");
                }
                repl_paths.push_back(op);
                plan.overlay_applied = true;
            }
        }
    }

    // If nothing replaces base tensors, serve the stock GGUF directly.
    const fs::path model_out_dir = fs::path(cache_root) / kOsmosPacksDir;
    if (repl_paths.empty()) {
        plan.model = base_shards.empty() ? model_abs : base_shards[0];
        plan.notes.push_back("1bit serve: libosmos pack " + r.pack_id + ": serving its stock GGUF " +
                             plan.model);
    }
    if (!repl_paths.empty()) {
        plan.hash = content_hash(pack_path);
        std::error_code ec;
        fs::create_directories(model_out_dir, ec);
        if (ec) fail("osmos pack: cannot create model cache " + model_out_dir.string() + ": " + ec.message());
        const fs::path entry = model_out_dir / plan.hash;
        const std::string out_model = (entry / basename_of(base_shards[0])).string();
        if (fs::is_regular_file(out_model, ec)) {
            q4nx_cache_touch(entry.string());
            plan.model = out_model;
            plan.reconstructed = true;
            plan.cache_entry = entry.string();
            plan.notes.push_back("1bit serve: libosmos pack " + r.pack_id + " is already assembled (sha " +
                                 plan.hash.substr(0, 12) + "): serving " + out_model);
        } else {
            const fs::path tmp = model_out_dir / (plan.hash + ".tmp." + std::to_string(::getpid()));
            fs::remove_all(tmp, ec);
            fs::create_directories(tmp, ec);
            if (ec) fail("osmos pack: cannot create " + tmp.string() + ": " + ec.message());
            std::vector<std::string> out_paths;
            for (const auto& b : base_shards) out_paths.push_back((tmp / basename_of(b)).string());
            try {
                reconstruct(base_shards, repl_paths, out_paths, std::getenv("ONEBIT_OSMOS_VERIFY") != nullptr);
            } catch (const std::exception& e) {
                fs::remove_all(tmp, ec);
                fail("osmos pack " + r.pack_id + " assembly failed, so nothing was cached: " + e.what());
            }
            fs::remove_all(entry, ec);
            fs::rename(tmp, entry, ec);
            if (ec) {
                fs::remove_all(tmp, ec);
                if (!fs::is_regular_file(out_model, ec))
                    fail("osmos pack: cannot move assembled pack into cache at " + entry.string() + ": " + ec.message());
            }
            plan.model = out_model;
            plan.reconstructed = true;
            plan.cache_entry = entry.string();
            plan.notes.push_back("1bit serve: assembled libosmos pack " + r.pack_id + " (delta/patch, sha " +
                                 plan.hash.substr(0, 12) + ") -> " + out_model +
                                 " (on the next start it is reused)");
            q4nx_cache_evict(cache_root, entry.string(), q4nx_cache_bound_bytes(std::getenv("ONEBIT_Q4NX_CACHE_MAX_GIB")));
        }
    }

    // Optional sidecars: validate and map recognized ones; optional libosmos-only sidecars are named, not fatal.
    for (const auto& p : r.picks)
        plan.notes.push_back("1bit serve: libosmos pack " + r.pack_id + ": picks file present (" + p +
                             "); 1bit serve does not consume libosmos picks");
    for (const auto& p : r.lsa)
        plan.notes.push_back("1bit serve: libosmos pack " + r.pack_id + ": lsa map present (" + p +
                             "); 1bit serve does not consume libosmos lsa maps");
    for (const auto& p : r.npu)
        plan.notes.push_back("1bit serve: libosmos pack " + r.pack_id + ": npu kernels present (" + p +
                             "); use --device hrx or cpu");
    for (const auto& p : r.recur)
        plan.notes.push_back("1bit serve: libosmos pack " + r.pack_id + ": recur adapter present (" + p +
                             "); 1bit serve does not run it");

    // Drafter: inline (model's own MTP head), a GGUF (mtp/dflash/dflash2), a DSpark dir, or a dfly safetensors.
    plan.drafter_kind = r.drafter_kind;
    if (inline_drafter) {
        plan.drafter_kind = "inline";
        plan.notes.push_back("1bit serve: libosmos pack " + r.pack_id + ": drafter is inline (the model's own MTP head)");
    } else if (!r.drafter.empty()) {
        for (const auto& dp : r.drafter)
            if (!path_exists(dp)) fail("osmos.json: drafter path does not exist: " + dp);
        const std::string p = r.drafter[0];
        std::error_code ec;
        const bool is_dir = fs::is_directory(p, ec);
        if (r.drafter.size() > 1 || is_dir) {
            plan.drafter_kind = r.drafter_kind.empty() ? "dspark" : r.drafter_kind;
            validate_dspark_dir(p);
            plan.notes.push_back("1bit serve: libosmos pack " + r.pack_id + ": dspark drafter validated at " + p +
                                 "; 1bit serve does not run DSpark drafting — serving target without it");
        } else {
            const std::string low = [&] {
                std::string s = p;
                std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
                return s;
            }();
            const std::string ext = fs::path(p).extension().string();
            const std::string kind = !r.drafter_kind.empty() ? r.drafter_kind : (low.find("dflash") != std::string::npos ? "dflash" :
                                   low.find("mtp") != std::string::npos ? "mtp" : (ext == ".safetensors" ? "dfly" : ""));
            plan.drafter_kind = kind;
            if (kind == "mtp") {
                if (ext == ".gguf") plan.mtp = p;
                plan.notes.push_back("1bit serve: libosmos pack " + r.pack_id + ": MTP drafter " + p);
            } else if (kind == "dflash" || kind == "dflash2") {
                if (ext == ".gguf") plan.dflash = p;
                plan.notes.push_back("1bit serve: libosmos pack " + r.pack_id + ": DFlash drafter " + p);
            } else if (kind == "dfly") {
                plan.notes.push_back("1bit serve: libosmos pack " + r.pack_id + ": dfly safetensors drafter " + p +
                                     "; 1bit serve does not run it — serving target without drafting");
            } else {
                plan.notes.push_back("1bit serve: libosmos pack " + r.pack_id + ": drafter " + p +
                                     " is not a kind 1bit serve runs — serving target without drafting");
            }
        }
    }
    if (r.drafter.size() > 1 && r.drafter[0] != "") {
        // multi-file dspark already validated above; ensure missing handled
    }
    return plan;
}

}  // namespace onebit::osmos
