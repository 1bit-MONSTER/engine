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
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <map>
#include <array>
#include <stdexcept>

namespace onebit {

// Skipped bytes are read through (ignore), not seeked over: a seek drops the stream's buffer, and
// a tokenizer's 150K strings then cost a read and an lseek each.

// The string value of metadata key `key` in a GGUF's header, or "" when the file is not a GGUF, lacks
// the key, or stores something else under it. Reads only the key/value section (GGUF v2/v3, little
// endian); the tensors are never touched.
inline std::string gguf_string_meta(const std::string& path, const std::string& key) {
    std::ifstream f(path, std::ios::binary);
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), n)); };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(&magic, 4) || magic != 0x46554747u /* "GGUF" */ || !rd(&version, 4) || version < 2 ||
        !rd(&n_tensors, 8) || !rd(&n_kv, 8))
        return "";
    auto str = [&](std::string* out) {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (1u << 20)) return false;
        if (!out) return static_cast<bool>(f.ignore(static_cast<std::streamsize>(n)));
        out->resize(n);
        return rd(out->data(), n);
    };
    // bytes of each scalar value type: u8 i8 u16 i16 u32 i32 f32 bool (string) (array) u64 i64 f64
    auto scalar = [](uint32_t t) -> int {
        static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        return t < 13 ? size[t] : -1;
    };
    for (uint64_t i = 0; i < n_kv && i < 4096; ++i) {
        std::string k;
        uint32_t type = 0;
        if (!str(&k) || !rd(&type, 4)) return "";
        const bool want = k == key;
        if (type == 8) {  // string
            std::string v;
            if (!str(want ? &v : nullptr)) return "";
            if (want) return v;
        } else if (type == 9) {  // array: element type, count, elements
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd(&et, 4) || !rd(&n, 8)) return "";
            if (et == 8) {
                for (uint64_t j = 0; j < n; ++j)
                    if (!str(nullptr)) return "";
            } else if (scalar(et) > 0) {
                f.ignore(static_cast<std::streamsize>(n * scalar(et)));
            } else {
                return "";  // nested arrays do not occur in GGUF metadata
            }
        } else if (scalar(type) > 0) {
            f.ignore(static_cast<std::streamsize>(scalar(type)));
        } else {
            return "";
        }
        if (!f) return "";
    }
    return "";
}

// general.architecture from a GGUF's header, or "" when the file is not a GGUF or has none.
inline std::string gguf_architecture(const std::string& path) {
    return gguf_string_meta(path, "general.architecture");
}

// First index of the token text `token` in tokenizer.ggml.tokens, or -1 when the file is not a GGUF, has
// no string token array, or does not carry that spelling. Header only: the token strings are read one at
// a time and the tensors are never touched. The token is looked up by its text, never a hard-coded id:
// a conversion may lay the vocabulary out differently.
inline int gguf_token_id(const std::string& path, const std::string& token) {
    std::ifstream f(path, std::ios::binary);
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), n)); };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(&magic, 4) || magic != 0x46554747u /* "GGUF" */ || !rd(&version, 4) || version < 2 ||
        !rd(&n_tensors, 8) || !rd(&n_kv, 8))
        return -1;
    auto str = [&](std::string* out) {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (1u << 20)) return false;
        if (!out) return static_cast<bool>(f.ignore(static_cast<std::streamsize>(n)));
        out->resize(n);
        return rd(out->data(), n);
    };
    static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    auto scalar = [](uint32_t t) -> int { return t < 13 ? size[t] : -1; };
    for (uint64_t i = 0; i < n_kv && i < 4096; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!str(&key) || !rd(&type, 4)) return -1;
        if (type == 8) {
            if (!str(nullptr)) return -1;
        } else if (type == 9) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd(&et, 4) || !rd(&n, 8)) return -1;
            if (et == 8) {
                const bool wanted = key == "tokenizer.ggml.tokens";
                if (n > (1u << 24)) return -1;
                for (uint64_t j = 0; j < n; ++j) {
                    if (wanted) {
                        std::string v;
                        if (!str(&v)) return -1;
                        if (v == token) return static_cast<int>(j);
                    } else if (!str(nullptr)) {
                        return -1;
                    }
                }
                if (wanted) return -1;  // the token array is present and carries no match
            } else if (scalar(et) > 0) {
                f.ignore(static_cast<std::streamsize>(n * scalar(et)));
            } else {
                return -1;  // nested arrays do not occur in GGUF metadata
            }
        } else if (scalar(type) > 0) {
            f.ignore(static_cast<std::streamsize>(scalar(type)));
        } else {
            return -1;
        }
        if (!f) return -1;
    }
    return -1;
}

// Llama 4's tokenizer names its end-of-message token <|eom|> at official id 200007
// (meta-llama/llama-models@0e0b8c5 models/llama4/tokenizer.py; the authors' stop_tokens are
// <|end_of_text|> 200001, <|eom|> 200007 and <|eot|> 200008). llama.cpp's EOG auto-detect covers the
// other two spellings but looks for <|eom_id|>, so a GGUF carrying only the <|eom|> spelling does not
// stop there. serve finds it by text and hands llama.cpp its own eom metadata override, on both the
// in-process loader (app/llama_inproc.cpp) and the llama-server child (--override-kv, app/serve.cpp).
inline int gguf_llama4_eom_token_id(const std::string& path) {
    return gguf_token_id(path, "<|eom|>");
}

// The child's llama-server argv pair for that override, or empty when the vocabulary has no <|eom|>.
inline std::vector<std::string> gguf_llama4_eom_override_args(const std::string& path) {
    const int id = gguf_llama4_eom_token_id(path);
    if (id < 0) return {};
    return {"--override-kv", "tokenizer.ggml.eom_token_id=int:" + std::to_string(id)};
}

// Walks a GGUF header up to its tensor directory: the key/value section exactly as gguf_has_keys does,
// then the directory is left at the first tensor name.
inline bool gguf_skip_to_tensors(const std::string& path, std::ifstream& f, uint64_t& n_tensors) {
    f.open(path, std::ios::binary);
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), n)); };
    uint32_t magic = 0, version = 0;
    uint64_t n_kv = 0;
    if (!rd(&magic, 4) || magic != 0x46554747u /* "GGUF" */ || !rd(&version, 4) || version < 2 ||
        !rd(&n_tensors, 8) || !rd(&n_kv, 8))
        return false;
    auto str = [&](std::string* out) {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (1u << 20)) return false;
        if (!out) return static_cast<bool>(f.ignore(static_cast<std::streamsize>(n)));
        out->resize(n);
        return rd(out->data(), n);
    };
    static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    auto scalar = [](uint32_t t) -> int { return t < 13 ? size[t] : -1; };
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!str(&key) || !rd(&type, 4)) return false;
        if (type == 8) {
            if (!str(nullptr)) return false;
        } else if (type == 9) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd(&et, 4) || !rd(&n, 8)) return false;
            if (et == 8) {
                for (uint64_t j = 0; j < n; ++j)
                    if (!str(nullptr)) return false;
            } else if (scalar(et) > 0) {
                f.ignore(static_cast<std::streamsize>(n * scalar(et)));
            } else {
                return false;
            }
        } else if (scalar(type) > 0) {
            f.ignore(static_cast<std::streamsize>(scalar(type)));
        } else {
            return false;
        }
        if (!f) return false;
    }
    return true;
}

// Marks, in `seen`, every name in `wanted` that occurs in some tensor name of a directory already
// positioned at its first entry (a substring match, so "nextn.eh_proj" finds
// "blk.24.nextn.eh_proj.weight"). `seen` is carried in from the caller and keeps what an earlier
// call found: gguf-split cuts at tensor boundaries by SIZE, not by block, so the three tensors of one
// MTP block can straddle two shards and only the union across shards is evidence (review 7438717415).
// `ok` is set false when the directory could not be read to the end - a caller deciding whether a
// model HAS a tensor must not read that as "it does not have it" (engine#3792 review).
inline void gguf_tensor_names_seen(std::ifstream& f, uint64_t n_tensors, const std::vector<std::string>& wanted,
                                   std::vector<char>& seen, bool* ok) {
    if (ok) *ok = true;
    if (seen.size() != wanted.size()) seen.assign(wanted.size(), 0);
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), n)); };
    size_t left = 0;
    for (size_t w = 0; w < wanted.size(); ++w) left += !seen[w];
    for (uint64_t i = 0; i < n_tensors && left > 0; ++i) {
        // tensor_info: name, n_dims, dims[n_dims], type, offset
        uint64_t len = 0;
        if (!rd(&len, 8) || len > (1u << 20)) { if (ok) *ok = false; return; }
        std::string name(len, '\0');
        if (!rd(name.data(), len)) { if (ok) *ok = false; return; }
        uint32_t n_dims = 0;
        if (!rd(&n_dims, 4) || n_dims > 8) { if (ok) *ok = false; return; }  // a GGUF tensor has at most 8 dims
        f.ignore(static_cast<std::streamsize>(8 * n_dims + 4 + 8));
        if (!f) { if (ok) *ok = false; return; }
        for (size_t w = 0; w < wanted.size(); ++w)
            if (!seen[w] && name.find(wanted[w]) != std::string::npos) {
                seen[w] = 1;
                --left;
            }
    }
}

// True when every name in `wanted` occurs in some tensor name of this one file. An empty list is
// true. Reads the header and the tensor directory only - never a tensor's bytes.
// True when at least one of `wanted` is present (gguf_has_tensors wants them all).
inline bool gguf_has_any_tensor(const std::string& path, const std::vector<std::string>& wanted) {
    if (wanted.empty()) return true;
    std::ifstream f;
    uint64_t n_tensors = 0;
    if (!gguf_skip_to_tensors(path, f, n_tensors)) return false;
    std::vector<char> seen(wanted.size(), 0);
    gguf_tensor_names_seen(f, n_tensors, wanted, seen, nullptr);
    for (char c : seen)
        if (c) return true;
    return false;
}

inline bool gguf_has_tensors(const std::string& path, const std::vector<std::string>& wanted) {
    if (wanted.empty()) return true;
    std::ifstream f;
    uint64_t n_tensors = 0;
    if (!gguf_skip_to_tensors(path, f, n_tensors)) return false;
    std::vector<char> seen(wanted.size(), 0);
    gguf_tensor_names_seen(f, n_tensors, wanted, seen, nullptr);
    for (char c : seen)
        if (!c) return false;
    return true;
}

// Tensors of ggml types 100 and 101 in this GGUF: ROCmFP4 and its _FAST variant (32 weights in 16 bytes of 4-bit
// codes plus a 2- or 1-byte E4M3 scale). The portable path materialises these tensors as F16 during loading
// (--dequant-rocmfp4 f16, engine#3851).
// Reads the header and the tensor directory only. `ok` is false when the directory could not be read to the end, so
// a caller deciding whether a file HAS such tensors does not read a failed read as "it has none".
struct RocmFp4Budget {
    uint64_t retained = 0, converted = 0, expansion = 0, tied = 0;
    uint64_t extra() const { return expansion + tied; }
};

struct RocmFp4Use {
    struct Tensor {
        uint32_t type = 0;
        std::array<uint64_t, 4> ne{1, 1, 1, 1};
        uint64_t elements = 1;
    };
    std::map<std::string, Tensor> relevant; // includes scales in later shards

    RocmFp4Budget budget(bool mixed, bool duplicate_embedding) const {
        RocmFp4Budget b;
        if (!ok || !elements) return b;
        for (const auto& [name, t] : relevant) {
            if (t.type != 100 && t.type != 101) continue;
            const auto& d = t.ne;
            // Mirror llama_model_loader::prepare_rocmfp4_load and rocmfp4_expert_shape.
            if (mixed && name.size() >= 12 && name.compare(name.size()-12, 12, "_exps.weight") == 0 &&
                d[0] >= 32 && d[0] <= 32768 && d[0] % 32 == 0 && d[1] <= 262144 && d[2] <= 512 && d[3] == 1) {
                const auto base = name.substr(0, name.size()-7);
                const auto scale = relevant.find(base + ".scale");
                if (!relevant.count(base + ".input_scale") &&
                    (scale == relevant.end() || (scale->second.type == 0 &&
                     scale->second.ne == std::array<uint64_t, 4>{d[2], 1, 1, 1}))) {
                    ++b.retained;
                    continue;
                }
            }
            ++b.converted;
            b.expansion += 2 * t.elements - t.elements / 32 * (t.type == 100 ? 18 : 17);
        }
        const auto token = relevant.find("token_embd.weight");
        if (duplicate_embedding && !relevant.count("output.weight") && token != relevant.end()) {
            const auto& t = token->second;
            // Gemma 4 places the tied output on HRX and keeps input embeddings on host.
            if (t.elements > UINT64_MAX/8) throw std::overflow_error("embedding size overflow");
            if (t.type == 14) b.tied = t.elements / 256 * 210; // Q6_K
            else if (t.type == 1 || t.type == 30 || t.type == 100 || t.type == 101) b.tied = t.elements * 2;
            else b.tied = t.elements * 4; // F32 or a conservative bound for other quantizations
        }
        return b;
    }

    uint64_t tensors100 = 0, tensors101 = 0;
    uint64_t elements = 0;      // weights in those tensors
    uint64_t packed_bytes = 0;  // what the file holds for them: 18 or 17 bytes per 32 weights
    bool ok = false;            // every shard read, and its tensor directory was read to the end
    bool split = false;        // declared or inferred multi-shard model
    bool late_only = false;    // the first shard contains no ROCmFP4, but a later shard does
    bool present() const { return ok && (tensors100 || tensors101); }
    // What --dequant-rocmfp4 f16 makes them hold: 2 bytes per weight instead of the packed codes.
    uint64_t f16_bytes() const { return 2 * elements; }
    uint64_t extra_bytes() const { return f16_bytes() > packed_bytes ? f16_bytes() - packed_bytes : 0; }
};

// One shard's tensor directory into `use`; false when it could not be walked (a caller must not read a failed walk
// as "it has none": the cost of guessing wrong is a bare loader refusal naming a flag serve never passed).
inline bool gguf_rocmfp4_scan(const std::string& path, RocmFp4Use& use) {
    std::ifstream f;
    uint64_t n_tensors = 0;
    if (!gguf_skip_to_tensors(path, f, n_tensors)) return false;
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), n)); };
    for (uint64_t i = 0; i < n_tensors; ++i) {
        // tensor_info: name, n_dims, dims[n_dims], type, offset
        uint64_t len = 0, ne = 1;
        uint32_t n_dims = 0, type = 0;
        if (!rd(&len, 8) || len > (1u << 20)) return false;
        std::string name(len, '\0');
        if (!rd(name.data(), len) || !rd(&n_dims, 4) || !n_dims || n_dims > 4) return false;
        RocmFp4Use::Tensor tensor;
        for (uint32_t d = 0; d < n_dims; ++d) {
            auto& dim = tensor.ne[d];
            if (!rd(&dim, 8) || !dim) return false;
            if (ne > UINT64_MAX / dim) throw std::overflow_error("GGUF tensor size overflow");
            ne *= dim;
        }
        uint64_t offset;
        if (!rd(&type, 4) || !rd(&offset, 8)) return false;
        if (type == 100 || type == 101 || name == "token_embd.weight" || name == "output.weight" ||
            name.find("_exps.") != std::string::npos) {
            tensor.type = type;
            tensor.elements = ne;
            if (!use.relevant.emplace(name, tensor).second) return false;
        }
        if (type == 100 || type == 101) {
            if (ne > UINT64_MAX / 8 - use.elements) throw std::overflow_error("ROCmFP4 size overflow");
            ++(type == 100 ? use.tensors100 : use.tensors101);
            use.elements += ne;
            // 18 bytes per 32 weights for type 100, 17 for _FAST; ne is a multiple of 32 in practice
            use.packed_bytes += ne / 32 * (type == 100 ? 18 : 17);
        }
    }
    return true;
}


// Every tensor name in this file's directory, in file order. Header and directory only - no tensor
// bytes are read. Empty when the file is not a readable GGUF.
inline std::vector<std::string> gguf_tensor_names(const std::string& path) {
    std::vector<std::string> names;
    std::ifstream f;
    uint64_t n_tensors = 0;
    if (!gguf_skip_to_tensors(path, f, n_tensors)) return names;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        uint64_t len = 0;
        if (!f.read(reinterpret_cast<char*>(&len), 8) || len > (1u << 20)) return {};
        std::string name(len, '\0');
        if (!f.read(name.data(), static_cast<std::streamsize>(len))) return {};
        uint32_t n_dims = 0;
        if (!f.read(reinterpret_cast<char*>(&n_dims), 4) || n_dims > 8) return {};
        f.ignore(static_cast<std::streamsize>(8 * n_dims + 4 + 8));
        if (!f) return {};
        names.push_back(std::move(name));
    }
    return names;
}

// The shards of a split GGUF, or the path alone when the name does not say it is one. A split is
// written "<stem>-NNNNN-of-NNNNN.gguf"; the block's tensors can live in ANY shard (GLM-4.5-Air UD
// puts every nextn tensor in shard 2), so a caller must not conclude "absent" from shard 1.
inline std::vector<std::string> gguf_shards(const std::string& path) {
    std::vector<std::string> one{path};
    const size_t slash = path.find_last_of("/\\");
    const std::string dir = slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
    const std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
    // exactly "<stem>-NNNNN-of-NNNNN.gguf"
    if (name.size() < 21 || name.compare(name.size() - 5, 5, ".gguf") != 0) return one;
    const size_t of = name.rfind("-of-");
    if (of == std::string::npos || of < 7 || name.size() - 5 != of + 9) return one;
    const std::string idx = name.substr(of - 5, 5), cnt = name.substr(of + 4, 5);
    auto digits = [](const std::string& s) {
        for (char c : s) if (c < '0' || c > '9') return false;
        return !s.empty();
    };
    if (!digits(idx) || !digits(cnt)) return one;
    const int n = std::atoi(cnt.c_str());
    if (n < 2 || n > 99999) return one;
    // "<stem>-NNNNN-of-NNNNN.gguf": the stem ends one dash before the index
    const std::string base = dir + name.substr(0, of - 6);
    std::vector<std::string> out;
    out.reserve(size_t(n));
    for (int i = 1; i <= n; ++i) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "-%05d-of-%05d.gguf", i, n);
        out.push_back(base + buf);
    }
    return out;
}

// The tensors that head is made of - the ones llama.cpp's MTP graph reads (qwen35.cpp's graph_mtp
// asserts on each). A checkpoint can declare text_config.mtp_num_hidden_layers while shipping no
// mtp.* weights, and a converter that copies the config writes the key anyway, so the key alone is
// not evidence the head exists (engine#3792: serve enabled draft-mtp on such a file and the graph
// aborted before the server bound).
inline const std::vector<std::string>& gguf_mtp_block_tensors() {
    static const std::vector<std::string> names = {"nextn.eh_proj", "nextn.enorm", "nextn.hnorm"};
    return names;
}

// What the FILE says about that block, over every shard of a split (engine#3792 review: a split's
// nextn tensors can be in a later shard, so shard 1 alone would turn a real head off). Defined at
// the end of this header, beside gguf_int, because both read the metadata key.


// True when every key in `wanted` appears in the file's metadata section (GGUF v2/v3, little
// endian, same format assumptions as gguf_architecture). An empty list is true. Only the key/value
// header is read; the tensors are never touched, and the walk stops as soon as every key was seen.
inline bool gguf_has_keys(const std::string& path, const std::vector<std::string>& wanted) {
    if (wanted.empty()) return true;
    std::ifstream f(path, std::ios::binary);
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), n)); };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(&magic, 4) || magic != 0x46554747u /* "GGUF" */ || !rd(&version, 4) || version < 2 ||
        !rd(&n_tensors, 8) || !rd(&n_kv, 8))
        return false;
    auto str = [&](std::string* out) {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (1u << 20)) return false;
        if (!out) return static_cast<bool>(f.ignore(static_cast<std::streamsize>(n)));
        out->resize(n);
        return rd(out->data(), n);
    };
    static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    auto scalar = [](uint32_t t) -> int { return t < 13 ? size[t] : -1; };
    std::vector<bool> seen(wanted.size(), false);
    size_t left = wanted.size();
    for (uint64_t i = 0; i < n_kv && i < 4096 && left > 0; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!str(&key) || !rd(&type, 4)) return false;
        for (size_t w = 0; w < wanted.size(); ++w) {
            if (!seen[w] && wanted[w] == key) {
                seen[w] = true;
                --left;
            }
        }
        if (type == 8) {
            if (!str(nullptr)) return false;
        } else if (type == 9) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd(&et, 4) || !rd(&n, 8)) return false;
            if (et == 8) {
                for (uint64_t j = 0; j < n; ++j)
                    if (!str(nullptr)) return false;
            } else if (scalar(et) > 0) {
                f.ignore(static_cast<std::streamsize>(n * scalar(et)));
            } else {
                return false;
            }
        } else if (scalar(type) > 0) {
            f.ignore(static_cast<std::streamsize>(scalar(type)));
        } else {
            return false;
        }
        if (!f) return false;
    }
    return left == 0;
}

// The integer value of metadata key `key` (any GGUF integer type), or -1 when the file is not a
// GGUF, lacks the key, or stores something else under it.
inline long long gguf_int(const std::string& path, const std::string& key) {
    std::ifstream f(path, std::ios::binary);
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), n)); };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(&magic, 4) || magic != 0x46554747u || !rd(&version, 4) || version < 2 || !rd(&n_tensors, 8) || !rd(&n_kv, 8))
        return -1;
    auto str = [&](std::string* out) {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (1u << 20)) return false;
        if (!out) return static_cast<bool>(f.ignore(static_cast<std::streamsize>(n)));
        out->resize(n);
        return rd(out->data(), n);
    };
    static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    auto scalar = [](uint32_t t) -> int { return t < 13 ? size[t] : -1; };
    for (uint64_t i = 0; i < n_kv && i < 4096; ++i) {
        std::string k;
        uint32_t type = 0;
        if (!str(&k) || !rd(&type, 4)) return -1;
        if (k == key) {
            unsigned char b[8] = {};
            const int n = scalar(type);
            if (n <= 0 || type == 6 || type == 7 || type == 12 || !rd(b, n)) return -1;  // f32, bool, f64
            const bool is_signed = type == 1 || type == 3 || type == 5 || type == 11;
            long long v = 0;
            std::memcpy(&v, b, n);
            if (is_signed && n < 8 && (b[n - 1] & 0x80)) v -= 1LL << (8 * n);
            return v;
        }
        if (type == 8) {
            if (!str(nullptr)) return -1;
        } else if (type == 9) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd(&et, 4) || !rd(&n, 8)) return -1;
            if (et == 8) {
                for (uint64_t j = 0; j < n; ++j)
                    if (!str(nullptr)) return -1;
            } else if (scalar(et) > 0) {
                f.ignore(static_cast<std::streamsize>(n * scalar(et)));
            } else {
                return -1;
            }
        } else if (scalar(type) > 0) {
            f.ignore(static_cast<std::streamsize>(scalar(type)));
        } else {
            return -1;
        }
        if (!f) return -1;
    }
    return -1;
}

// Over every shard of a split, like gguf_mtp_block: a block's tensors can live in any shard, so reading the first one
// would report "not ROCmFP4" for a file that is. A split whose shard names did not derive (only one was read, while the
// metadata says there is more than one) is `ok = false`, for the same reason.
inline RocmFp4Use gguf_rocmfp4_use(const std::string& path) {
    RocmFp4Use use;
    const auto shards = gguf_shards(path);
    bool unknown = false, first_has_fp4 = false;
    use.split = shards.size() > 1;
    for (size_t i = 0; i < shards.size(); ++i) {
        if (!gguf_rocmfp4_scan(shards[i], use)) unknown = true;
        const auto count = gguf_int(shards[i], "split.count");
        if (count > 1) use.split = true;
        if (count > 0 && uint64_t(count) != shards.size()) unknown = true;
        if (i == 0) first_has_fp4 = use.tensors100 || use.tensors101;
    }
    use.ok = !unknown;
    use.late_only = use.present() && !first_has_fp4;
    return use;
}

// What the FILE says about an MTP block, over every shard of a split (engine#3792 review: a split's
// nextn tensors can be in a later shard - GLM-4.5-Air UD keeps them all in shard 2 - so shard 1
// alone would turn a real head off).
//   present: some shard carries all three tensors
//   absent:  every shard was readable and none carries them: the key is a claim with nothing behind it
//   unknown: a shard is missing or its header does not parse. NOT "absent" - a file we could not read
//            is not evidence that the tensors are not there, and the caller keeps the pre-check
//            behaviour (draft with the head the key declares) on this answer.
enum class MtpBlock { present, absent, unknown };

inline MtpBlock gguf_mtp_block(const std::string& path) {
    const auto shards = gguf_shards(path);
    const auto& wanted = gguf_mtp_block_tensors();
    std::vector<char> seen(wanted.size(), 0);   // carried across shards: the block can straddle them
    bool unknown = false;
    for (const auto& shard : shards) {
        std::ifstream f;
        uint64_t n_tensors = 0;
        if (!gguf_skip_to_tensors(shard, f, n_tensors)) { unknown = true; continue; }
        bool ok = true;
        gguf_tensor_names_seen(f, n_tensors, wanted, seen, &ok);
        if (!ok) unknown = true;
    }
    bool all = true;
    for (char c : seen) all = all && c;
    if (all) return MtpBlock::present;
    // a file that says it is split but whose shard names could not be derived: only one was read, so
    // the block cannot be ruled out
    if (shards.size() == 1 && gguf_int(path, "split.count") > 1) return MtpBlock::unknown;
    return unknown ? MtpBlock::unknown : MtpBlock::absent;
}

// The file's metadata says it carries an MTP head (<architecture>.nextn_predict_layers > 0).
inline bool gguf_declares_mtp_head(const std::string& path) {
    return gguf_int(path, gguf_architecture(path) + ".nextn_predict_layers") > 0;
}

// The file needs a per-layer-embedding (PLE, "engram") table it does not carry itself (engine#3852).
// A separate shard is only attached -- or looked for beside the model -- when the model SAYS it needs one:
// llama.cpp loads every --shard as another part of the same model, so attaching a file a model does not
// need is a load error, not a harmless extra. Three claims count, judged by the file's own header, which is
// what the *-00001-of-NNNNN.gguf bytes actually carry:
//   - llama.cpp's per-architecture engram pair (LLM_KV_ENGRAM_TOKEN_MAP / PAD_TOKEN_ID, src/llama-arch.cpp);
//   - a non-zero per-layer-embedding size (LLM_KV_EMBEDDING_LENGTH_PER_LAYER, "%s.embedding_length_per_layer_input",
//     and the per-layer-input Qwen3.5 shape "%s.per_layer_input_size");
//   - a per-layer-embedding size the header declares while this shard's tensor list holds no table: then the table
//     lives in a sibling and somebody must hand it over. Merely being a split is not evidence.
// All false: a sibling file is somebody else's and must not be attached.
inline bool gguf_needs_ple_table(const std::string& path) {
    // A split's later shards carry no `general.architecture` (unsloth's UD shard 2 has none) and can still hold the
    // table, so an empty arch must not short-circuit: the bare TENSOR name is read without one. Only the prefixed
    // metadata keys below go unanswered, and they are what the model's own shard (which has an arch) answers.
    const std::string arch = gguf_architecture(path);
    if (arch.empty()) return !gguf_has_any_tensor(path, {"per_layer_token_embd.weight"});
    static const char* text_keys[] = {"engram.token_map"};
    static const char* size_keys[] = {"engram.pad_token_id"};
    for (const char* k : text_keys) {
        if (!gguf_string_meta(path, arch + "." + k).empty()) return true;
    }
    for (const char* k : size_keys) {
        if (gguf_int(path, arch + "." + k) > 0) return true;
    }
    // Being a split is not evidence on its own: GLM-4.5-Air splits five ways with no per-layer table anywhere, and
    // the Qwen4 UD bundle puts the table inside one of its shards (`unsloth/Qwen3.8-Flash-Next-GGUF`
    // UD-Q4_K_XL, shard 4 of 4 carries per_layer_token_embd.weight), so llama.cpp loads it with no --ple at all.
    // What DOES mean "a table is needed and is not in this file": the header declares a per-layer-embedding size
    // and this shard's tensor list has no table. Then the table is in a sibling, and serve must be handed one.
    // A real PLE shard names the tensor with NO arch prefix: only metadata KEYS carry one. Checked against
    // PaoAI/Qwen4-35B-A3B-PaoAI-STRIX-GGUF `-PaoAI-PLE-Q8_0.gguf`, whose single tensor is exactly
    // `per_layer_token_embd.weight` (2 dims, Q8_0), and against unsloth's UD bundle, whose shard 4 carries the
    // same bare name -- and a UD shard 2 has no `general.architecture` at all, so this must not need one.
    if (gguf_has_any_tensor(path, {"per_layer_token_embd.weight"})) return false;
    const bool declares_size = gguf_int(path, arch + ".embedding_length_per_layer_input") > 0 ||
                               gguf_int(path, arch + ".per_layer_token_embd_size") > 0 ||
                               gguf_int(path, arch + ".per_layer_embedding_size") > 0;
    return declares_size;
}

}  // namespace onebit
