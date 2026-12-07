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

// app/hf2gguf.cpp — see app/hf2gguf.h. The GGUF container is written here directly
// (v3: magic, counts, key/values, tensor infos, aligned data) because `1bit` does
// not link ggml, and pulling ggml in for a writer would undo that.

#include "hf2gguf.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "safetensors.h"  // laya::Safetensors (onebit_laya)

namespace onebit::hf2gguf {
namespace {

namespace fs = std::filesystem;
using nlohmann::json;

// ---------------------------------------------------------------- generated map

struct Hf2GgufPair {
    const char* hf;
    const char* gguf;
};

struct Hf2GgufArch {
    const char* arch;
    const char* hf_archs[4];  // HF `architectures[0]` values that answer to this arch, "" terminated
    size_t map_len;
    const Hf2GgufPair* map;
    bool permute_qk;
};

#include "hf2gguf_map.inc"

// ---------------------------------------------------------------- GGUF container

enum GgufType : uint32_t {
    kU8 = 0, kI8 = 1, kU16 = 2, kI16 = 3, kU32 = 4, kI32 = 5, kF32 = 6,
    kBool = 7, kString = 8, kArray = 9, kU64 = 10, kI64 = 11, kF64 = 12,
};

// ggml tensor types (ggml/include/ggml.h): the exact ones this writer emits.
enum GgmlType : uint32_t { kGgmlF32 = 0, kGgmlF16 = 1, kGgmlBF16 = 30 };

constexpr uint32_t kGgufVersion = 3;
constexpr uint64_t kAlignment = 32;

struct GgufWriter {
    explicit GgufWriter(std::ostream& os) : out_(os) {}

    void u8(uint8_t v) { out_.write(reinterpret_cast<const char*>(&v), 1); }
    void u32(uint32_t v) { out_.write(reinterpret_cast<const char*>(&v), 4); }
    void u64(uint64_t v) { out_.write(reinterpret_cast<const char*>(&v), 8); }
    void str(const std::string& s) {
        u64(s.size());
        raw(s.data(), s.size());
    }
    void raw(const void* p, size_t n) { out_.write(static_cast<const char*>(p), static_cast<std::streamsize>(n)); }
    void kv_str(const std::string& k, const std::string& v) { ++kv_count; str(k); u32(kString); str(v); }
    void kv_u32(const std::string& k, uint32_t v) { ++kv_count; str(k); u32(kU32); u32(v); }
    void kv_u64(const std::string& k, uint64_t v) { ++kv_count; str(k); u32(kU64); u64(v); }
    void kv_bool(const std::string& k, bool v) {
        ++kv_count;
        str(k);
        u32(kBool);
        u8(v ? 1 : 0);
    }
    void kv_f32(const std::string& k, float v) {
        ++kv_count;
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        str(k);
        u32(kF32);
        u32(bits);
    }
    void kv_strs(const std::string& k, const std::vector<std::string>& v) {
        ++kv_count;
        str(k);
        u32(kArray);
        u32(kString);
        u64(v.size());
        for (const auto& s : v) str(s);
    }
    // token_type is I32 in every GGUF the fork writes (gguf-py: `tokenizer.ggml.token_type` -> int32); the
    // loader rejects U32 here ("invalid gguf type for tokenizer.ggml.token_type").
    void kv_i32s(const std::string& k, const std::vector<uint32_t>& v) {
        ++kv_count;
        str(k);
        u32(kArray);
        u32(kI32);
        u64(v.size());
        for (uint32_t x : v) u32(x);
    }
    void kv_u32s(const std::string& k, const std::vector<uint32_t>& v) {
        ++kv_count;
        str(k);
        u32(kArray);
        u32(kU32);
        u64(v.size());
        for (uint32_t x : v) u32(x);
    }
    void tensor_info(const std::string& name, const std::vector<uint64_t>& dims_rev, uint32_t type, uint64_t offset) {
        str(name);
        u32(static_cast<uint32_t>(dims_rev.size()));
        for (uint64_t d : dims_rev) u64(d);
        u32(type);
        u64(offset);
    }
    void pad_to_alignment() {
        const uint64_t pos = static_cast<uint64_t>(out_.tellp());
        const uint64_t rem = pos % kAlignment;
        if (rem == 0) return;
        static const char zeros[kAlignment] = {0};
        raw(zeros, static_cast<size_t>(kAlignment - rem));
    }

    std::ostream& out_;
    uint64_t kv_count = 0;  // key/values written so far (the header wants the count first)
};

// ---------------------------------------------------------------- dtype helpers

uint32_t element_size(const std::string& dtype) {
    if (dtype == "F32") return 4;
    if (dtype == "F16" || dtype == "BF16") return 2;
    throw std::runtime_error("checkpoint dtype " + dtype + " is not supported (F32, F16 and BF16 are)");
}

uint32_t ggml_type_for(const std::string& dtype) {
    if (dtype == "F32") return kGgmlF32;
    if (dtype == "F16") return kGgmlF16;
    if (dtype == "BF16") return kGgmlBF16;
    throw std::runtime_error("output dtype " + dtype + " is not supported");
}

uint16_t f32_to_bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;  // round to nearest even, as ggml_fp32_to_bf16 does
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t biased = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x7fffffu;
    if (biased == 0xffu) return static_cast<uint16_t>(sign | 0x7c00u | (mant != 0 ? 0x200u : 0u));
    const int32_t exp = static_cast<int32_t>(biased) - 127;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (exp < -24) return static_cast<uint16_t>(sign);
    if (exp < -14) {
        const uint32_t shift = static_cast<uint32_t>(-exp - 14);
        const uint32_t m = mant | 0x800000u;
        const uint32_t rounded = (m + (1u << (shift + 12)) - 1 + ((m >> (shift + 13)) & 1u)) >> (shift + 13);
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t rounded = (mant + 0x0fffu + ((mant >> 13) & 1u)) >> 13;
    const uint32_t half_exp = static_cast<uint32_t>(exp + 15);
    if (rounded >= 0x400u) return static_cast<uint16_t>(sign | ((half_exp + 1) << 10));
    return static_cast<uint16_t>(sign | (half_exp << 10) | rounded);
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++e;
            }
            u = sign | static_cast<uint32_t>((127 - 15 - e) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 0x1fu) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---------------------------------------------------------------- checkpoint side

struct TensorRef {
    const laya::Tensor* t = nullptr;
    std::string dtype;
};

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + p.string());
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

json read_json(const fs::path& p, bool required) {
    std::error_code ec;
    if (!fs::exists(p, ec)) {
        if (required) throw std::runtime_error("no " + p.filename().string() + " in " + p.parent_path().string());
        return json();
    }
    try {
        return json::parse(read_file(p));
    } catch (const json::exception& e) {
        throw std::runtime_error(p.filename().string() + " is not JSON: " + e.what());
    }
}

bool json_num(const json& j, const char* key, int64_t& out) {
    if (!j.is_object() || !j.contains(key)) return false;
    const auto& v = j[key];
    if (v.is_number_integer() || v.is_number_unsigned()) {
        out = v.get<int64_t>();
        return true;
    }
    return false;
}

double json_num(const json& j, const char* key, double fallback) {
    if (!j.is_object() || !j.contains(key) || !j[key].is_number()) return fallback;
    return j[key].get<double>();
}

int64_t json_int(const json& j, const char* key, int64_t fallback) {
    int64_t v = fallback;
    return json_num(j, key, v) ? v : fallback;
}

std::string json_str(const json& j, const char* key, const std::string& fallback = "") {
    if (!j.is_object() || !j.contains(key) || !j[key].is_string()) return fallback;
    return j[key].get<std::string>();
}

bool json_bool_default(const json& j, const char* key, bool fallback) {
    if (!j.is_object() || !j.contains(key) || !j[key].is_boolean()) return fallback;
    return j[key].get<bool>();
}

// The arch's q/k tensors are the two the reference converter permutes; a `_norm` or
// `attn_qkv` name never ends in `.attn_q`/`.attn_k`, so it is left alone.
bool split_needs_permute(const std::string& gguf_name) {
    std::string n = gguf_name;
    for (const char* suffix : {".weight", ".bias"}) {
        const size_t l = std::strlen(suffix);
        if (n.size() > l && n.compare(n.size() - l, l, suffix) == 0) {
            n.resize(n.size() - l);
            break;
        }
    }
    const auto ends = [&n](const char* tail) {
        const size_t l = std::strlen(tail);
        return n.size() >= l && n.compare(n.size() - l, l, tail) == 0;
    };
    return ends(".attn_q") || ends(".attn_k");
}

// `model.layers.7.self_attn.q_proj.weight` -> base `model.layers.{bid}.self_attn.q_proj`,
// block 7, suffix `.weight`. Only a segment of digits is a block index.
struct SplitName {
    std::string base;
    int64_t block = -1;
    std::string suffix;
};

SplitName split_name(const std::string& name) {
    SplitName out;
    std::string rest = name;
    for (const char* suffix : {".weight", ".bias"}) {
        const size_t n = std::strlen(suffix);
        if (rest.size() > n && rest.compare(rest.size() - n, n, suffix) == 0) {
            out.suffix = suffix;
            rest.resize(rest.size() - n);
            break;
        }
    }
    size_t end = rest.size();
    while (end > 0) {
        const size_t dot = rest.rfind('.', end - 1);
        if (dot == std::string::npos) break;
        const std::string seg = rest.substr(dot + 1, end - dot - 1);
        if (!seg.empty() &&
            std::all_of(seg.begin(), seg.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
            out.block = std::stoll(seg);
            out.base = rest.substr(0, dot) + ".{bid}" + rest.substr(end);
            return out;
        }
        if (dot == 0) break;
        end = dot;
    }
    out.base = rest;
    return out;
}

std::string expand(const std::string& tmpl, int64_t bid) {
    std::string s = tmpl;
    const std::string needle = "{bid}";
    const size_t at = s.find(needle);
    if (at != std::string::npos) s.replace(at, needle.size(), std::to_string(bid));
    return s;
}

const Hf2GgufArch* arch_for_hf(const std::string& hf_arch, const Hf2GgufArch* const* table, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        for (const char* name : table[i]->hf_archs) {
            if (name == nullptr || name[0] == '\0') break;
            if (hf_arch == name) return table[i];
        }
    }
    return nullptr;
}

// q/k permutation into GGUF layout (conversion/llama.py:185-190). `rows` is the output
// dimension, `cols` the input dimension (1 for a bias).
void permute_heads(std::vector<char>& data, uint32_t elem, int64_t rows, int64_t cols, int64_t n_head) {
    if (n_head <= 0) throw std::runtime_error("cannot permute q/k without a head count");
    if (rows % n_head != 0) throw std::runtime_error("q/k rows are not a multiple of the head count");
    const int64_t d = rows / n_head;
    if (d % 2 != 0) throw std::runtime_error("q/k head dimension is odd, so it cannot be permuted");
    const int64_t d2 = d / 2;
    std::vector<char> tmp(data.size());
    const size_t row_bytes = static_cast<size_t>(cols) * elem;
    for (int64_t h = 0; h < n_head; ++h) {
        for (int64_t s = 0; s < 2; ++s) {
            for (int64_t j = 0; j < d2; ++j) {
                const char* src = data.data() + ((h * d2 + j) * 2 + s) * static_cast<int64_t>(row_bytes);
                char* dst = tmp.data() + ((h * 2 + s) * d2 + j) * static_cast<int64_t>(row_bytes);
                std::memcpy(dst, src, row_bytes);
            }
        }
    }
    data.swap(tmp);
}

// ---------------------------------------------------------------- tokenizer

struct Tokenizer {
    std::vector<std::string> tokens;
    std::vector<uint32_t> types;
    std::vector<std::string> merges;
    int64_t bos = -1, eos = -1, unk = -1, pad = -1;
    bool add_bos = true, add_eos = false;
    std::string pre;
    std::string chat_template;
};

// llama.cpp's token types (gguf-py constants.TokenType): 1 NORMAL, 2 UNKNOWN, 3 CONTROL,
// 4 USER_DEFINED, 5 UNUSED.
bool looks_special(const std::string& t) {
    // The reference converter's does_token_look_special (conversion/base.py:1760): some checkpoints
    // mark a control token as "not special", and llama.cpp then treats its bytes as ordinary text.
    static const char* const kAlways[] = {"<pad>", "<mask>", "<2mass>", "[@BOS@]"};
    for (const char* a : kAlways) {
        if (t == a) return true;
    }
    const auto wrapped = [&t](const char* open, const char* close) {
        const size_t o = std::strlen(open), c = std::strlen(close);
        return t.size() >= o + c && t.compare(0, o, open) == 0 && t.compare(t.size() - c, c, close) == 0;
    };
    return wrapped("<|", "|>") || wrapped("<\xef\xbd\x9c", "\xef\xbd\x9c>") || wrapped("<unused", ">");
}

void load_tokenizer(const fs::path& dir, const json& cfg, Tokenizer& tok, const std::string& arch) {
    const json tj = read_json(dir / "tokenizer.json", true);
    const json tc = read_json(dir / "tokenizer_config.json", false);

    if (!tj.contains("model") || !tj["model"].is_object() || !tj["model"].contains("vocab")) {
        throw std::runtime_error("tokenizer.json has no model.vocab (a BPE tokenizer is expected)");
    }
    std::map<int64_t, std::string> base;
    for (const auto& [token, id] : tj["model"]["vocab"].items()) {
        if (!id.is_number_unsigned() && !id.is_number_integer()) continue;
        base[id.get<int64_t>()] = token;
    }
    if (base.empty()) throw std::runtime_error("tokenizer.json has an empty vocabulary");
    if (tj["model"].contains("merges") && tj["model"]["merges"].is_array()) {
        for (const auto& m : tj["model"]["merges"]) {
            if (m.is_string()) tok.merges.push_back(m.get<std::string>());
            else if (m.is_array() && m.size() == 2) tok.merges.push_back(m[0].get<std::string>() + " " + m[1].get<std::string>());
        }
    }

    struct Added {
        int64_t id;
        std::string content;
        bool special;
    };
    std::vector<Added> added;
    if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
        for (const auto& a : tj["added_tokens"]) {
            if (!a.is_object() || !a.contains("id")) continue;
            added.push_back(Added{a["id"].get<int64_t>(), json_str(a, "content"), a.value("special", false)});
        }
    }

    int64_t want = base.rbegin()->first + 1;
    for (const Added& a : added) want = std::max(want, a.id + 1);
    // config's vocab_size may reserve ids nothing names (Qwen3 reserves 267 of 151,936); the
    // reference fills those with [PAD<i>] and UNUSED, and a loader that sees a shorter table
    // would renumber nothing but would still disagree with the Python conversion byte for byte.
    (void)json_num(cfg, "vocab_size", want);
    tok.tokens.assign(static_cast<size_t>(want), std::string());
    tok.types.assign(static_cast<size_t>(want), 5);  // UNUSED
    for (const auto& [id, token] : base) {
        tok.tokens[static_cast<size_t>(id)] = token;
        tok.types[static_cast<size_t>(id)] = 1;  // NORMAL
    }
    for (const Added& a : added) {
        tok.tokens[static_cast<size_t>(a.id)] = a.content;
        tok.types[static_cast<size_t>(a.id)] = (a.special || looks_special(a.content)) ? 3 : 4;  // CONTROL / USER_DEFINED
    }
    for (size_t i = 0; i < tok.tokens.size(); ++i) {
        if (tok.types[i] == 5 && tok.tokens[i].empty()) tok.tokens[i] = "[PAD" + std::to_string(i) + "]";
    }

    // ids: config.json's own, else tokenizer_config.json's token text looked up in the table.
    auto id_from = [&](const char* cfg_key, const char* text_key) -> int64_t {
        int64_t v = -1;
        if (json_num(cfg, cfg_key, v)) return v;
        if (tc.is_object() && tc.contains(text_key) && tc[text_key].is_string()) {
            const std::string text = tc[text_key].get<std::string>();
            for (size_t i = 0; i < tok.tokens.size(); ++i) {
                if (tok.tokens[i] == text) return static_cast<int64_t>(i);
            }
        }
        return -1;
    };
    tok.bos = id_from("bos_token_id", "bos_token");
    tok.eos = id_from("eos_token_id", "eos_token");
    tok.unk = id_from("unk_token_id", "unk_token");
    tok.pad = id_from("pad_token_id", "pad_token");
    if (tc.is_object()) {
        tok.add_bos = json_bool_default(tc, "add_bos_token", true);
        tok.add_eos = json_bool_default(tc, "add_eos_token", false);
        if (tc.contains("chat_template")) {
            if (tc["chat_template"].is_string()) tok.chat_template = tc["chat_template"].get<std::string>();
            else if (tc["chat_template"].is_array() && !tc["chat_template"].empty() && tc["chat_template"][0].is_object() &&
                     tc["chat_template"][0].contains("template"))
                tok.chat_template = tc["chat_template"][0]["template"].get<std::string>();
        }
    }
    // tokenizer.ggml.pre: qwen3 pretokenizes like qwen2; llama like llama-bpe when it is a Llama-3
    // vocab, else the plain llama splitter.
    // qwen2 and qwen3 share the qwen2 splitter (conversion/qwen.py: Qwen3Model derives from Qwen2Model).
    if (arch == "qwen3" || arch == "qwen2") tok.pre = "qwen2";
    else if (arch == "llama")
        tok.pre = std::find(tok.tokens.begin(), tok.tokens.end(), "<|begin_of_text|>") != tok.tokens.end() ? "llama-bpe"
                                                                                                          : "default";
}

// ---------------------------------------------------------------- conversion

struct Ctx {
    const Hf2GgufArch* arch = nullptr;
    json cfg;
    json tcfg;
    int64_t n_layer = 0, hidden = 0, n_head = 0, n_kv = 0, ffn = 0, head_dim = 0;
    double eps = 0.0, rope_theta = 0.0;
    int64_t ctx_len = 0;
};

std::vector<std::string> safetensors_files(const fs::path& dir) {
    std::vector<std::string> files;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (e.path().extension() == ".safetensors") files.push_back(e.path().string());
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) throw std::runtime_error("no *.safetensors in " + dir.string());
    return files;
}

}  // namespace

std::string known_architectures() {
    std::string s;
    for (size_t i = 0; i < kHf2GgufArchCount; ++i) {
        const Hf2GgufArch* a = kHf2GgufArches[i];
        if (!s.empty()) s += ", ";
        s += a->arch;
        s += " (";
        for (const char* name : a->hf_archs) {
            if (name == nullptr || name[0] == '\0') break;
            s += name;
            s += ' ';
        }
        if (!s.empty() && s.back() == ' ') s.pop_back();
        s += ")";
    }
    return s;
}

std::string arch_for(const std::string& hf_arch) {
    const Hf2GgufArch* a = arch_for_hf(hf_arch, kHf2GgufArches, kHf2GgufArchCount);
    return a == nullptr ? std::string() : std::string(a->arch);
}

std::string gguf_name_for(const std::string& arch, const std::string& hf_name) {
    const Hf2GgufArch* a = nullptr;
    for (size_t i = 0; i < kHf2GgufArchCount; ++i) {
        if (arch == kHf2GgufArches[i]->arch) a = kHf2GgufArches[i];
    }
    if (a == nullptr) return std::string();
    const SplitName split = split_name(hf_name);
    for (size_t i = 0; i < a->map_len; ++i) {
        if (split.base == a->map[i].hf) {
            std::string out = expand(a->map[i].gguf, split.block);
            if (!split.suffix.empty()) out += split.suffix;
            return out;
        }
    }
    return std::string();
}

Result convert(const Options& opts) {
    const fs::path dir(opts.dir);
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) throw std::runtime_error(opts.dir + " is not a directory");

    json cfg = read_json(dir / "config.json", true);
    std::string hf_arch;
    if (cfg.contains("architectures") && cfg["architectures"].is_array() && !cfg["architectures"].empty() &&
        cfg["architectures"][0].is_string())
        hf_arch = cfg["architectures"][0].get<std::string>();
    if (hf_arch.empty()) throw std::runtime_error("config.json names no architectures[0], so this is not a checkpoint");

    const Hf2GgufArch* arch = arch_for_hf(hf_arch, kHf2GgufArches, kHf2GgufArchCount);
    if (arch == nullptr) {
        throw std::runtime_error("no tensor-name map for architecture " + hf_arch + ": this build converts " +
                                 known_architectures());
    }

    Ctx c;
    c.arch = arch;
    c.cfg = cfg;
    c.tcfg = read_json(dir / "tokenizer_config.json", false);
    c.n_layer = json_int(cfg, "num_hidden_layers", json_int(cfg, "n_layer", 0));
    c.hidden = json_int(cfg, "hidden_size", json_int(cfg, "n_embd", 0));
    c.n_head = json_int(cfg, "num_attention_heads", 0);
    c.n_kv = json_int(cfg, "num_key_value_heads", c.n_head);
    c.ffn = json_int(cfg, "intermediate_size", 0);
    c.eps = json_num(cfg, "rms_norm_eps", 0.0);
    c.rope_theta = json_num(cfg, "rope_theta", 10000.0);
    c.ctx_len = json_int(cfg, "max_position_embeddings", 0);
    c.head_dim = json_int(cfg, "head_dim", c.n_head > 0 ? c.hidden / c.n_head : 0);
    if (c.n_layer <= 0 || c.hidden <= 0 || c.n_head <= 0 || c.ffn <= 0 || c.head_dim <= 0) {
        throw std::runtime_error("config.json is missing a shape this converter needs (num_hidden_layers, "
                                "hidden_size, num_attention_heads, intermediate_size)");
    }

    // tensors: the checkpoint's own, in name order per file, all files at once
    std::vector<std::unique_ptr<laya::Safetensors>> opened;
    std::map<std::string, TensorRef> tensors;
    for (const auto& file : safetensors_files(dir)) {
        auto st = std::make_unique<laya::Safetensors>();
        const std::string path = file;
        if (!st->open(path)) throw std::runtime_error("cannot read " + path + ": " + st->error());
        for (const auto& name : st->names()) {
            tensors[name] = TensorRef{st->raw(name), tensors.count(name) ? tensors[name].dtype : std::string()};
        }
        opened.push_back(std::move(st));
    }
    for (auto& [name, ref] : tensors) ref.dtype = ref.t->dtype;

    Tokenizer tok;
    load_tokenizer(dir, cfg, tok, arch->arch);

    const std::string name = opts.name.empty() ? dir.filename().string() : opts.name;
    const std::string dtype = opts.dtype.empty() ? "bf16" : opts.dtype;

    // Plan every tensor before writing anything, so a refusal leaves no half file.
    struct Planned {
        std::string gguf_name;
        std::vector<uint64_t> dims_rev;
        const laya::Tensor* t = nullptr;
        std::string in_dtype, out_dtype;
    };
    std::vector<Planned> planned;
    size_t ignored = 0;
    for (const auto& [name_, ref] : tensors) {
        const SplitName split = split_name(name_);
        if (split.base == "model.rotary_emb.inv_freq" || split.base == "model.layers.{bid}.self_attn.rotary_emb.inv_freq") {
            ++ignored;  // derived from rope_theta at load, as the reference converter also drops it
            continue;
        }
        const char* gguf_tmpl = nullptr;
        for (size_t i = 0; i < arch->map_len; ++i) {
            if (split.base == arch->map[i].hf) {
                gguf_tmpl = arch->map[i].gguf;
                break;
            }
        }
        if (gguf_tmpl == nullptr) {
            throw std::runtime_error("no GGUF name for checkpoint tensor " + name_ + " (" + arch->arch +
                                     " map); refusing rather than dropping weights");
        }
        std::string out_name = expand(gguf_tmpl, split.block);
        if (!split.suffix.empty()) out_name += split.suffix;
        std::vector<uint64_t> dims_rev;
        for (auto it = ref.t->shape.rbegin(); it != ref.t->shape.rend(); ++it) dims_rev.push_back(static_cast<uint64_t>(*it));
        // The reference converter keeps 1-D tensors (norms) in F32 even for --outtype bf16/f16:
        // narrowing a per-channel scale costs accuracy for no bytes anyone reads in bulk.
        // The reference converter widens 1-D tensors (norms, biases) to F32 even for --outtype bf16/f16:
        // a per-channel scale is where narrowing costs the most and saves the least.
        const bool narrowable = dims_rev.size() >= 2 && split.suffix != ".bias";
        std::string out_dtype = dtype;
        if (dtype == "same") out_dtype = ref.dtype;
        else if (!narrowable) out_dtype = "F32";
        if (out_dtype == "F16" || out_dtype == "BF16" || out_dtype == "F32") {
            // already canonical
        } else if (out_dtype == "f32") out_dtype = "F32";
        if (out_dtype == "f16") out_dtype = "F16";
        if (out_dtype == "bf16") out_dtype = "BF16";
        planned.push_back(Planned{out_name, dims_rev, ref.t, ref.dtype, out_dtype});
    }
    if (planned.empty()) throw std::runtime_error("the checkpoint has no tensors this map knows");

    // general.file_type is one number, so it is the dtype every tensor shares; a mixed
    // set ("same" over a checkpoint that mixes dtypes) is reported as F32.
    // general.file_type names the conversion the operator asked for (the reference writes the
    // --outtype there), not the F32 norms it keeps alongside it.
    std::string uniform = dtype;
    if (dtype == "same") {
        for (const auto& p : planned) {
            if (uniform == "same") uniform = p.out_dtype;
            else if (uniform != p.out_dtype) {
                uniform.clear();
                break;
            }
        }
    }
    const uint32_t file_type = uniform == "F16" || uniform == "f16" ? 1u
                               : (uniform == "BF16" || uniform == "bf16") ? 32u
                                                                         : 0u;

    uint64_t kv_total = 0;
    std::ostringstream kvs;
    {
        GgufWriter kw(kvs);
        const std::string a = arch->arch;
        kw.kv_str("general.architecture", a);
        kw.kv_str("general.name", name);
        kw.kv_u32("general.file_type", file_type);
        kw.kv_u32("general.quantization_version", 2);
        // llama.cpp's loader declares these U32 (llama-model.cpp: LLM_KV_* are TENSOR_DIM/COUNT defaults); a u64
        // here loads nowhere: "key qwen3.context_length has wrong type u64 but expected type u32".
        kw.kv_u32(a + ".block_count", static_cast<uint32_t>(c.n_layer));
        kw.kv_u32(a + ".context_length", static_cast<uint32_t>(c.ctx_len > 0 ? c.ctx_len : 32768));
        kw.kv_u32(a + ".embedding_length", static_cast<uint32_t>(c.hidden));
        kw.kv_u32(a + ".feed_forward_length", static_cast<uint32_t>(c.ffn));
        kw.kv_u32(a + ".attention.head_count", static_cast<uint32_t>(c.n_head));
        kw.kv_u32(a + ".attention.head_count_kv", static_cast<uint32_t>(c.n_kv));
        kw.kv_f32(a + ".attention.layer_norm_rms_epsilon", static_cast<float>(c.eps));
        kw.kv_u32(a + ".attention.key_length", static_cast<uint32_t>(c.head_dim));
        kw.kv_u32(a + ".attention.value_length", static_cast<uint32_t>(c.head_dim));
        kw.kv_f32(a + ".rope.freq_base", static_cast<float>(c.rope_theta));
        kw.kv_u32(a + ".vocab_size", static_cast<uint32_t>(tok.tokens.size()));
        kw.kv_str("tokenizer.ggml.model", "gpt2");
        kw.kv_strs("tokenizer.ggml.tokens", tok.tokens);
        kw.kv_i32s("tokenizer.ggml.token_type", tok.types);
        kw.kv_strs("tokenizer.ggml.merges", tok.merges);
        kw.kv_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(std::max<int64_t>(tok.bos, 0)));
        kw.kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(std::max<int64_t>(tok.eos, 0)));
        if (tok.unk >= 0) kw.kv_u32("tokenizer.ggml.unknown_token_id", static_cast<uint32_t>(tok.unk));
        if (tok.pad >= 0) kw.kv_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(tok.pad));
        kw.kv_bool("tokenizer.ggml.add_bos_token", tok.add_bos);
        kw.kv_bool("tokenizer.ggml.add_eos_token", tok.add_eos);
        kw.kv_bool("tokenizer.ggml.clean_spaces", false);
        kw.kv_bool("tokenizer.ggml.normalizer.nfc", true);
        if (!tok.pre.empty()) kw.kv_str("tokenizer.ggml.pre", tok.pre);
        if (!tok.chat_template.empty()) kw.kv_str("tokenizer.chat_template", tok.chat_template);
        kv_total = kw.kv_count;
    }

    std::ofstream out(opts.out, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + opts.out);
    GgufWriter w(out);
    w.u32(0x46554747u);  // "GGUF"
    w.u32(kGgufVersion);
    w.u64(planned.size());
    w.u64(kv_total);
    w.raw(kvs.str().data(), kvs.str().size());

    // tensor infos, then the data (each tensor aligned to kAlignment, as the format asks)
    std::vector<uint64_t> offsets(planned.size(), 0);
    uint64_t cursor = 0;
    for (size_t i = 0; i < planned.size(); ++i) {
        const Planned& p = planned[i];
        uint64_t n_elem = 1;
        for (uint64_t d : p.dims_rev) n_elem *= d;
        const uint32_t elem = element_size(p.out_dtype);
        offsets[i] = cursor;
        w.tensor_info(p.gguf_name, p.dims_rev, ggml_type_for(p.out_dtype), cursor);
        cursor += n_elem * elem;
        cursor = (cursor + kAlignment - 1) / kAlignment * kAlignment;
    }
    w.pad_to_alignment();

    Result result;
    result.arch = arch->arch;
    result.ignored = ignored;
    for (size_t i = 0; i < planned.size(); ++i) {
        const Planned& p = planned[i];
        const uint32_t in_elem = element_size(p.in_dtype);
        const uint32_t out_elem = element_size(p.out_dtype);
        uint64_t n_elem = 1;
        std::vector<uint64_t> dims = p.dims_rev;  // reversed already
        for (uint64_t d : dims) n_elem *= d;
        const int64_t rows = dims.empty() ? 1 : static_cast<int64_t>(dims[0]);
        const int64_t cols = dims.size() < 2 ? 1 : static_cast<int64_t>(dims[1]);

        std::vector<char> data;
        // q/k permutation first, in the checkpoint's own dtype, then the cast: both are
        // layout-only, so the order does not change the numbers.
        const bool permute = arch->permute_qk && split_needs_permute(p.gguf_name);
        if (permute) {
            data.assign(p.t->data, p.t->data + p.t->bytes);
            const int64_t heads = (p.gguf_name.find(".attn_k") != std::string::npos) ? c.n_kv : c.n_head;
            permute_heads(data, in_elem, rows, cols, heads);
        }
        const void* src = permute ? static_cast<const void*>(data.data()) : static_cast<const void*>(p.t->data);
        const size_t src_bytes = permute ? data.size() : static_cast<size_t>(p.t->bytes);

        if (p.in_dtype == p.out_dtype) {
            w.raw(src, src_bytes);
        } else {
            std::vector<char> out(static_cast<size_t>(n_elem) * out_elem);
            const char* s = static_cast<const char*>(src);
            for (uint64_t k = 0; k < n_elem; ++k) {
                float f;
                if (p.in_dtype == "F32") {
                    float v;
                    std::memcpy(&v, s + k * 4, 4);
                    f = v;
                } else if (p.in_dtype == "F16") {
                    uint16_t h;
                    std::memcpy(&h, s + k * 2, 2);
                    f = f16_to_f32(h);
                } else {
                    uint16_t h;
                    std::memcpy(&h, s + k * 2, 2);
                    f = bf16_to_f32(h);
                }
                if (p.out_dtype == "F32") {
                    std::memcpy(out.data() + k * 4, &f, 4);
                } else if (p.out_dtype == "F16") {
                    const uint16_t h = f32_to_f16(f);
                    std::memcpy(out.data() + k * 2, &h, 2);
                } else {
                    const uint16_t h = f32_to_bf16(f);
                    std::memcpy(out.data() + k * 2, &h, 2);
                }
            }
            w.raw(out.data(), out.size());
        }
        w.pad_to_alignment();
        ++result.tensors;
        result.data_bytes += n_elem * out_elem;
    }
    return result;
}

}  // namespace onebit::hf2gguf
