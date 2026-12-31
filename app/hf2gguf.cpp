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
#include "hf_gptq.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "safetensors.h"  // laya::Safetensors (onebit_laya)

#if defined(_WIN32)
#include <process.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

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
enum GgmlType : uint32_t { kGgmlF32 = 0, kGgmlF16 = 1, kGgmlQ4_1 = 3, kGgmlQ8_0 = 8, kGgmlBF16 = 30, kGgmlMXFP4 = 39 };
// llama.cpp's general.file_type values (llama.h LLAMA_FTYPE_*), for a uniform file.
constexpr uint32_t kFtypeF32 = 0, kFtypeF16 = 1, kFtypeQ4_1 = 3, kFtypeQ8_0 = 7, kFtypeBF16 = 32;
// The only MXFP4 file type llama.h defines is MOSTLY_MXFP4_MOE (38); a dense MXFP4 file has no
// number of its own, and the converter upstream writes 38 for it too.
constexpr uint32_t kFtypeMxfp4 = 38;
constexpr uint64_t kQ8_0Block = 32;      // ggml Q8_0: 32 values, one f16 scale, 32 int8
constexpr uint64_t kQ8_0BlockBytes = 34;
constexpr uint64_t kQ4_1Block = 32;      // ggml Q4_1: 32 values, f16 d, f16 m, 16 packed nibbles
constexpr uint64_t kQ4_1BlockBytes = 20;
constexpr uint64_t kMxfp4Block = 32;     // ggml MXFP4: 32 values, one E8M0 byte, 16 packed E2M1
constexpr uint64_t kMxfp4BlockBytes = 17;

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
    // engine#3858: an FP8 checkpoint element is one byte. It is decoded (exactly) on the way
    // out, so everything downstream still sees f32.
    // engine#3858 slices 5 and 6: both OCP FP8 storage types Quark emits, and its int8 weight-only one,
    // are a single byte per value and decode exactly.
    if (dtype == "F8_E4M3" || dtype == "F8_E5M2") return 1;
    if (dtype == "I8") return 1;
    throw std::runtime_error("checkpoint dtype " + dtype +
                             " is not supported (F32, F16, BF16, F8_E4M3, F8_E5M2 and I8 are)");
}

// Bytes one tensor of `type` occupies: quantised types carry a block, not a uniform element.
uint64_t tensor_bytes(const std::string& type, uint64_t n_elem, uint64_t cols) {
    if (type == "Q8_0") {
        if (cols % kQ8_0Block != 0)
            throw std::runtime_error("Q8_0 needs a row length that is a multiple of 32, this tensor has " +
                                     std::to_string(cols));
        return n_elem / kQ8_0Block * kQ8_0BlockBytes;
    }
    if (type == "MXFP4") {
        if (cols % kMxfp4Block != 0)
            throw std::runtime_error("MXFP4 needs a row length that is a multiple of 32, this tensor has " +
                                     std::to_string(cols));
        return n_elem / kMxfp4Block * kMxfp4BlockBytes;
    }
    if (type == "Q4_1") {
        if (cols % kQ4_1Block != 0)
            throw std::runtime_error("Q4_1 needs a row length that is a multiple of 32, this tensor has " +
                                     std::to_string(cols));
        return n_elem / kQ4_1Block * kQ4_1BlockBytes;
    }
    return n_elem * element_size(type);
}

uint32_t ggml_type_for(const std::string& dtype) {
    if (dtype == "F32") return kGgmlF32;
    if (dtype == "F16") return kGgmlF16;
    if (dtype == "BF16") return kGgmlBF16;
    if (dtype == "Q8_0") return kGgmlQ8_0;
    if (dtype == "Q4_1") return kGgmlQ4_1;
    if (dtype == "MXFP4") return kGgmlMXFP4;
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
    // At exponent -25, values above the halfway point round to the smallest subnormal.
    if (exp < -25) return static_cast<uint16_t>(sign);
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
            // engine#3857 (found by the conversion accuracy gate's first run on a real OPT
            // checkpoint): the subnormal branch was one exponent low, so EVERY fp16 subnormal came
            // out at half its value -- silently, since halving a 4e-05 bias is not a load failure.
            // An fp16 subnormal is mant * 2^-24. Normalising it leaves m in [1024, 2048), i.e.
            // 1.<m> * 2^(-14 - e), so the f32 biased exponent is 127 - 14 - e. (127 - 15 - e asks for
            // 2^(-15-e), which is exactly half.) 3.88e-05 came back as 1.94e-05 on opt-125m.
            uint32_t m = mant;
            int32_t e = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++e;
            }
            u = sign | static_cast<uint32_t>((127 - 14 - e) << 23) | ((m & 0x3ffu) << 13);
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

// engine#3858: OCP FP8 E4M3 (Quark's and vLLM's FP8 storage type) -> f32, exactly.
// bias 7, no infinities: e == 15 && m == 7 is the only NaN, everything else is finite, and
// the subnormals are m/8 * 2^-6.
float fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (b & 0x80u) ? 0x80000000u : 0u;
    const uint32_t e = (b >> 3) & 0x0fu;
    const uint32_t m = b & 0x07u;
    if (e == 0) {
        // Subnormal: (m/8) * 2^-6, and the encoding has NO implicit leading 1 -- building an f32
        // with the exponent field set (as the normal path does) would give (1 + m/8) * 2^-6, which
        // is 2x..9x too large and makes 0x07 equal 0x0f. m * 2^-9 is exact in f32 (m <= 7).
        const float v = static_cast<float>(m) * 0x1p-9f;
        return (b & 0x80u) ? -v : v;
    }
    uint32_t u;
    if (e == 15 && m == 7) {
        u = sign | 0x7fc00000u;                     // the only NaN in E4M3 (there are no infinities)
    } else {
        u = sign | ((e + 127 - 7) << 23) | (m << 20);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// engine#3858 slice 5: OCP FP8 E5M2 (Quark's `fp8_e5m2`, the wider-range storage type) -> f32,
// exactly. bias 15, two mantissa bits: e == 0 is subnormal (m * 2^-16), e == 31 is inf when m == 0
// and NaN otherwise. Every finite E5M2 value fits BF16 bit-exactly (8 exponent bits, 7 mantissa), so
// `--dtype same` stores it with no rounding at all -- unlike E4M3, whose largest exponent (2^8) is
// also inside BF16's range, so both FP8 types are lossless there.
float fp8_e5m2_to_f32(uint8_t b) {
    const uint32_t sign = (b & 0x80u) ? 0x80000000u : 0u;
    const uint32_t e = (b >> 2) & 0x1fu;
    const uint32_t m = b & 0x03u;
    if (e == 0) {
        // m * 2^-16 is exact in f32 (m <= 3); the normal path would give (1 + m/4) * 2^-14.
        const float v = static_cast<float>(m) * 0x1p-16f;
        return (b & 0x80u) ? -v : v;
    }
    uint32_t u;
    if (e == 31) {
        u = sign | (m == 0 ? 0x7f800000u : 0x7fc00000u);   // inf, or a quiet NaN (no payload carried)
    } else {
        u = sign | ((e + 127 - 15) << 23) | (m << 21);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// One Q8_0 row: blocks of 32, each {f16 d, int8 q[32]}, x ~= q * d, d = amax / 127.
// Same rule as llama.cpp's quantize_row_q8_0_ref: round half away from zero, clamp to +-127.
void quantize_row_q8_0(const float* x, size_t n, char* out) {
    for (size_t b = 0; b + kQ8_0Block <= n; b += kQ8_0Block) {
        float amax = 0.0f;
        for (size_t i = 0; i < kQ8_0Block; ++i) amax = std::max(amax, std::fabs(x[b + i]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = f32_to_f16(d);
        std::memcpy(out, &dh, 2);
        int8_t* qs = reinterpret_cast<int8_t*>(out + 2);
        for (size_t i = 0; i < kQ8_0Block; ++i) {
            float q = std::round(x[b + i] * id);
            q = std::min(127.0f, std::max(-127.0f, q));
            qs[i] = static_cast<int8_t>(q);
        }
        out += kQ8_0BlockBytes;
    }
}

// engine#3858 slice 2: the two packed-int4 layouts. AWQ packs eight consecutive OUTPUT channels
// into one int32 at a fixed input index; GPTQ packs eight consecutive INPUT indices into one int32
// at a fixed output channel. The zero points are packed AWQ-style in both.
int64_t i64_at(const laya::Tensor* t, uint64_t i) {
    int64_t v;
    std::memcpy(&v, t->data + i * 8, 8);
    return v;
}

uint32_t i32_at(const laya::Tensor* t, uint64_t i) {
    int32_t v;
    std::memcpy(&v, t->data + i * 4, 4);
    return static_cast<uint32_t>(v);
}

uint32_t int4_weight(const laya::Tensor* qw, const std::string& family, uint64_t out, uint64_t i, uint64_t j) {
    if (family == "awq") {
        // autoawq concatenates the EVEN and the ODD output channels of a group of eight before
        // packing: nibbles 0..3 hold outputs (0,2,4,6) and nibbles 4..7 hold (1,3,5,7). So the nibble
        // for output j is not j&7 but ((j&7)>>1) + 4*((j&7)&1). Decoding with j&7 reads the right
        // count of wrong nibbles and produces an uncorrelated tensor, not a slightly lossy one.
        const uint64_t slot = (j & 7);
        const uint32_t nibble = static_cast<uint32_t>((slot >> 1) + 4 * (slot & 1));
        return (i32_at(qw, i * static_cast<uint64_t>(qw->shape[1]) + (j >> 3)) >> (4 * nibble)) & 0x0fu;
    }
    if (family == "ct") {
        // engine#3858 slice 3: compressed-tensors `pack-quantized`. `weight_packed` is [out, in/8] --
        // the packed axis is the INPUT one, the transpose of auto-gptq's qweight [in/8, out] -- so the
        // word index runs along `in` and the output channel picks the row (qw->shape[1] words per row).
        // pack_to_int32 packs a dense bit-stream along the last dim, which at 4 bits puts element i in
        // nibble i&7 of word i>>3: the same ascending order GPTQ uses, only the axis differs.
        return (i32_at(qw, j * static_cast<uint64_t>(qw->shape[1]) + (i >> 3)) >> (4 * (i & 7))) & 0x0fu;
    }
    return (i32_at(qw, (i >> 3) * out + j) >> (4 * (i & 7))) & 0x0fu;
}

uint32_t int4_zero(const laya::Tensor* qz, const std::string& family, uint64_t out, uint64_t j,
                   uint64_t group_row, bool gptq_v2) {
    // autoawq packs the ZEROS with the same even/odd interleave it packs the weights with, so the
    // nibble for output j is shared with int4_weight. AutoGPTQ's zeros are straight, and it
    // subtracts one before packing (quantizer.py: zeros = zeros - 1), so its nibble is z-1: 7 on a
    // symmetric int4 checkpoint is z = 8, not 7. GPTQModel's gptq_v2 uses the same
    // straight order but stores z itself (utils/model.py: convert_gptq_v1_to_v2_format_module).
    if (family == "ct") {
        // compressed-tensors adds 2^(bits-1) to every code before packing (helpers.py:
        // `offset = 1 << (num_bits - 1); value = value.to(torch.int32) + offset`), so a code of 8 is zero
        // and a SYMMETRIC export ships no zero-point tensor at all -- that implicit 8 is its whole zero
        // point. An ASYMMETRIC export packs `weight_zero_point` through the same helper (base.py:
        // `pack_to_int32(zero_point, num_bits, packed_dim=0)`), so its nibbles carry the same +8 and the
        // two offsets cancel: x = (code - zp_nibble) * s, with no further correction. The stored shape is
        // [ceil(out/8), groups] -- the packer transposes for packed_dim=0 and transposes back -- so the
        // word is (j >> 3) * groups + g and the nibble is j & 7.
        if (qz == nullptr) return 8;
        const uint64_t zg = static_cast<uint64_t>(qz->shape[1]);
        return (i32_at(qz, (j >> 3) * zg + group_row) >> (4 * (j & 7))) & 0x0fu;
    }
    const uint64_t slot = j & 7;
    const uint32_t nibble = family == "awq" ? static_cast<uint32_t>((slot >> 1) + 4 * (slot & 1))
                                            : static_cast<uint32_t>(slot);
    // engine#3858 hardening: the word stride is the qzeros tensor's own row length, not out/8;
    // the caller refuses an output width that is not a multiple of 8, so the two agree on valid files.
    const uint32_t raw = (i32_at(qz, group_row * static_cast<uint64_t>(qz->shape[1]) + (j >> 3)) >> (4 * nibble)) & 0x0fu;
    // AutoGPTQ packs (z - 1) for z in 1..15, so nibble 15 (z = 16) is not a value the packer writes; a
    // foreign or corrupt file carrying it would decode (code - 16) * s on every code with no refusal.
    if (family == "gptq" && !gptq_v2 && raw == 15)
        throw std::runtime_error("gptq qzeros group " + std::to_string(group_row) + " output " + std::to_string(j) +
                                 ": zero-point nibble 15 decodes to z = 16; auto-gptq packs z - 1 for z in 1..15");
    return family == "gptq" && !gptq_v2 ? raw + 1 : raw;
}

// engine#3858 slice 3: the scale tensor's orientation is family-specific too. AWQ/GPTQ ship
// `scales` as [groups, out]; compressed-tensors ships `weight_scale` as [out, groups], beside its
// [out, in/8] weight.
uint64_t int4_scale_at(const std::string& family, uint64_t groups, uint64_t out, uint64_t j, uint64_t g) {
    return family == "ct" ? j * groups + g : g * out + j;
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

bool ends_with(const std::string& s, const char* tail) {
    const size_t l = std::strlen(tail);
    return s.size() >= l && s.compare(s.size() - l, l, tail) == 0;
}

// What an architecture needs beyond the name table. Everything here is a property of the checkpoint format,
// not of the tensor names, so it cannot be read off the generated map.
struct ArchTraits {
    bool conv1d = false;         // HF Conv1D keeps a projection as [in, out]; ggml reads dims[0] as the input
    bool mask_buffers = false;   // `*.attn.bias` is a causal-mask buffer, not a weight
    bool rope = true;            // the arch has no rotary position encoding to declare
    bool kv_dims = true;         // write attention.head_count_kv / key_length / value_length
    bool ffn_is_4x = false;      // config.json has no intermediate_size: the MLP is 4x the embedding
    const char* eps_key = ".attention.layer_norm_rms_epsilon";
    const char* eps_json = "rms_norm_eps";
    double eps_default = 0.0;    // when config.json omits eps_json (OPT's reference falls back to 1e-5)
    const char* ctx_json = "max_position_embeddings";
    const char* pre = "";       // tokenizer.ggml.pre
    bool default_add_bos = true;  // when tokenizer_config.json is absent: llama.cpp's SPM/WPM default
    bool bpe_keys = true;         // write tokenizer.ggml.clean_spaces / normalizer.nfc (the reference does)
    // engine#3857 slice 11: GLM-4.6 (glm4_moe). Its NextN/MTP draft block is written as layers
    // `num_hidden_layers` and up, i.e. 93 blocks on a 92-layer card, so neither tensor table names them and
    // a converter that refuses unmapped names refuses the whole checkpoint. The reference drops them unless
    // it was asked for the draft head (conversion/glm.py filter_tensors: `is_mtp and cls.no_mtp`).
    bool drop_mtp = false;
    // engine#3857 (BACKLOG, hermes-3858): a `…ForConditionalGeneration` wrapper carries a vision tower the text
    // map does not name. Dropping it by PREFIX is what lets a multimodal checkpoint convert to the text model it
    // contains -- the same model, minus the tower -- and the count is reported so a reader sees what was left out
    // rather than having to trust that nothing was.
    bool drop_vision = false;
    // ... and its MoE carries keys qwen3moe's does not: the shared-expert count, how many leading layers are
    // dense, sigmoid gating, a routed scaling factor and top-k normalisation (conversion/glm.py:151-190).
    bool moe_kvs = false;
    // Only the families whose converter writes expert_gating_func do: GLM does (SIGMOID), Deepseek does not
    // (conversion/deepseek.py:319-390) -- writing it for both would put a key in a file the reference leaves
    // to llama.cpp's default.
    bool expert_sigmoid = false;
    // engine#3857 slice 12: Deepseek's MLA (conversion/deepseek.py DeepseekV2Model). It runs as one KV head
    // (key/value length are the compressed latents, not head_dim) and keeps K and V fused in `kv_b_proj`.
    bool mla = false;
    bool split_kv_b = false;
    // engine#3857 slice 13: V3.2 adds a sparse-attention indexer: four tensors per block that only the
    // "deepseek32" table names, plus its own head count / key length / top-k keys.
    bool dsa_indexer = false;
    // engine#3857 slice 12 review: choose tokenizer.ggml.pre by reading the pre-tokenizer RECIPE out of
    // tokenizer.json, rather than from the arch or from the pin's hash table (which this build cannot use).
    bool pre_from_recipe = false;
    // engine#3857 slice 14: gpt-oss stacks its experts on disk ([E, ...] tensors) and fuses gate+up, so the
    // three names per layer need a real transform rather than a map row (conversion/gpt_oss.py:93-123).
    bool stack_split = false;
    // engine#3857 slice 15: Qwen3.5-MoE -- interleaved MRoPE (required) and the linear-attention V-head
    // reorder. Its experts map to a FUSED `ffn_gate_up_exps`, so it is NOT stack_split.
    bool mrope = false;
    // engine#3857 slice 15: qwen35moe's experts are stacked AND gate/up are fused into one tensor, split into
    // CONTIGUOUS HALVES on dim -2 (conversion/qwen.py:107-123). That is a third shape beside gpt-oss's
    // interleaved-on-the-last-axis split, so it gets its own flag rather than reusing `stack_split`.
    bool split_gate_up_halves = false;
    // GLM picks its special tokens by NAME out of the tokenizer's added vocab, not by the ids in
    // config.json -- whose eos_token_id is an array of three (conversion/base.py _set_vocab_glm).
    const char* tok_bos = nullptr;
    const char* tok_eot = nullptr;
    const char* tok_eom = nullptr;
};

ArchTraits traits_for(const std::string& arch) {
    // engine#3857 step 2: gpt2 (conversion/gpt2.py). Its four projections are Conv1D, its per-layer
    // `attn.bias` is a 1024x1024 mask buffer, its norm is a LayerNorm rather than an RMS one and it has no
    // rope at all -- the reference writes gpt2.attention.layer_norm_epsilon and nothing else.
    if (arch == "gpt2") {
        ArchTraits t;
        t.conv1d = true;
        t.mask_buffers = true;
        t.rope = false;
        t.kv_dims = false;
        t.ffn_is_4x = true;
        t.eps_key = ".attention.layer_norm_epsilon";
        t.eps_json = "layer_norm_epsilon";
        t.ctx_json = "n_ctx";
        t.pre = "gpt-2";
        // llama.cpp's loader leaves a BPE model without BOS unless the file says otherwise
        // (llama-vocab.cpp:2144), and its writer emits neither clean_spaces nor normalizer.nfc for gpt2.
        t.default_add_bos = false;
        t.bpe_keys = false;
        return t;
    }
    // engine#3857: OPT (conversion/opt.py). A plain dense transformer -- no rope, LayerNorm rather than RMS,
    // ordinary [out, in] Linears (no Conv1D) -- whose tokenizer IS gpt2's byte-level BPE
    // (`get_vocab_base_pre` returns "gpt-2"), so the gpt2 vocab reader and pre-tokenizer apply unchanged.
    if (arch == "opt") {
        ArchTraits t;
        t.rope = false;
        t.kv_dims = false;
        t.eps_key = ".attention.layer_norm_epsilon";
        t.eps_json = "layer_norm_eps";
        // a real OPT config may omit the key entirely (hf-internal-testing/tiny-random-OPTForCausalLM does),
        // and conversion/opt.py's own fallback is 1e-5 -- writing 0.0 there would change the numerics.
        t.eps_default = 1e-5;
        t.ctx_json = "max_position_embeddings";
        t.pre = "gpt-2";
        t.bpe_keys = false;     // the reference writes neither clean_spaces nor normalizer.nfc for OPT
        return t;
    }
    // engine#3857 slice 11: GLM-4.6 (conversion/glm.py Glm4MoeModel). Everything else is the default: RMS norm
    // with `rms_norm_eps`, full rope at `rope_theta`, and `max_position_embeddings`.
    if (arch == "glm4moe") {
        ArchTraits t;
        t.drop_mtp = true;
        t.moe_kvs = true;
        t.expert_sigmoid = true;
        // Measured, not guessed: the pin picks `tokenizer.ggml.pre` by hashing a fixed check string through the
        // checkpoint's own tokenizer (conversion/base.py get_vocab_base_pre). GLM-4.6's tokenizer.json hashes to
        // a1336059…  -> that table's entry is "glm4" (conversion/base.py:1872).
        t.pre = "glm4";
        t.tok_bos = "[gMASK]";
        t.tok_eot = "<|user|>";
        t.tok_eom = "<|observation|>";
        return t;
    }
    // engine#3857 slice 12: Deepseek V2/V3, the MLA families (conversion/deepseek.py DeepseekV2Model).
    // V3.2 ("deepseek32") is the same converter with the sparse-attention indexer added
    // (conversion/deepseek.py:506-522, `DeepseekV32Model`), so one branch covers both and only the indexer
    // keys and the arch string differ between them.
    if (arch == "deepseek2" || arch == "deepseek32") {
        ArchTraits t;
        t.drop_mtp = true;
        t.moe_kvs = true;
        t.mla = true;
        t.split_kv_b = true;
        t.dsa_indexer = (arch == "deepseek32");
        // engine#3857 slice 12 review: llama.cpp REQUIRES `tokenizer.ggml.pre`, and a missing key is a behaviour:
        // the loader warns and picks `LLAMA_VOCAB_PRE_TYPE_DEFAULT`, whose arm in the BPE constructor is
        // src/llama-vocab.cpp:600 -- it installs the GENERIC regex set (`[\p{P}\$\+<=>^\~\|]+`, `'s|'t|…| ?\p{L}+|
        // ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)`, `\p{N}+`, `[0-9][0-9][0-9]`). So the text is split by a splitter
        // that is not Deepseek's -- no CJK range, no `\s+$`, digits in groups of three -- and the merges then see
        // different strings. (An earlier revision of this comment said the regex list "stays empty"; that was
        // wrong, and the difference matters: an empty list would merge whole lines, this one merges the wrong
        // pieces.) The pin chooses the value by hashing the checkpoint's tokenizer, which this build cannot do
        // (no BPE), so it reads the RECIPE out of tokenizer.json instead: see `pre_from_recipe` below, and
        // `Options::pre` for the case where the recipe cannot tell two tokenizers apart.
        t.pre_from_recipe = true;
        return t;
    }
    // engine#3857 slice 14: gpt-oss (conversion/gpt_oss.py). A dense-shaped transformer whose MLP is
    // experts-only and stored STACKED -- `mlp.experts.down_proj` is [E, ff, hidden] and `gate_up_proj` is
    // [E, hidden, 2*ff] -- so this is the first family where the map alone cannot name its tensors.
    // Its tokenizer is gpt2's byte-level BPE (`set_vocab` -> `_set_vocab_gpt2`), hence the gpt-2 pre, and its
    // norm is RMS. rope is yarn under `rope_parameters` (handled in read_ctx).
    if (arch == "gpt-oss") {
        ArchTraits t;
        t.kv_dims = true;
        t.rope = true;
        t.eps_key = ".attention.layer_norm_rms_epsilon";
        t.eps_json = "rms_norm_eps";
        t.ctx_json = "max_position_embeddings";
        t.pre = "gpt-2";
        t.default_add_bos = false;
        t.bpe_keys = false;
        t.stack_split = true;
        return t;
    }
    // engine#3857 slice 15: Qwen3.5-MoE (conversion/qwen.py:813-816 Qwen3_5MoeTextModel). A hybrid -- some
    // layers linear attention, the rest full -- and the linear ones carry a V-head order ggml does not use.
    // Its experts map to a FUSED `ffn_gate_up_exps`, so no stacked split is needed here.
    if (arch == "qwen35moe") {
        ArchTraits t;
        t.kv_dims = true;
        t.rope = true;
        t.eps_key = ".attention.layer_norm_rms_epsilon";
        t.eps_json = "rms_norm_eps";
        t.ctx_json = "max_position_embeddings";
        t.pre = "qwen2";
        t.mrope = true;
        t.split_gate_up_halves = true;
        t.drop_vision = true;   // `…ForConditionalGeneration` wrapper: the vision tower is dropped and counted
        return t;
    }
    return ArchTraits{};
}

// The four gpt2 projections that are Conv1D; `wte`/`wpe` are Embeddings and keep their layout.
// engine#3857: the linear_attn tensors whose V heads are reordered grouped->tiled. A PACKED one
// cannot use the element walk below: the reference has a SECOND implementation for it
// (`_transform_nvfp4_weight`, conversion/qwen.py:520-560) that permutes codes AND scales on the
// 16-column grid. The packed branches plan and `continue` before that walk, so without this check a
// quantised checkpoint converts with rc 0 to a model whose V heads are in the checkpoint's order --
// shape-valid, dtype-legal, and wrong. Refusing until that is ported is the honest answer.
bool is_linear_v_reorder_target(const std::string& n) {
    return ends_with(n, ".linear_attn.in_proj_qkv.weight") || ends_with(n, ".linear_attn.in_proj_z.weight") ||
           ends_with(n, ".linear_attn.in_proj_a.weight")  || ends_with(n, ".linear_attn.in_proj_b.weight") ||
           ends_with(n, ".linear_attn.A_log")             || ends_with(n, ".linear_attn.dt_bias") ||
           ends_with(n, ".linear_attn.dt_proj.weight")    || ends_with(n, ".linear_attn.dt_proj.bias") ||
           ends_with(n, ".linear_attn.conv1d.weight")     || ends_with(n, ".linear_attn.out_proj.weight");
}

// engine#3857 (BACKLOG, hermes-3858): the tensors of a vision tower bolted onto a text model. They are dropped by
// PREFIX and counted under ArchTraits::drop_vision, never silently: the map names no tower tensor, so before this
// a `…ForConditionalGeneration` checkpoint was refused outright even though its text half is the same model.
//
// Provenance of the list, so the next reader does not read it as evidence: `model.visual.` is the ONE prefix exercised
// by a fixture here (tests/hf2gguf_convert_test.py, the qwen35moe wrapper arm, and Qwen3.5-MoE's own reference filter
// names its tower under `model.visual`). `visual.`, `vision_tower.`/`model.vision_tower.`, `multi_modal_projector.` and
// `mlp1.` are LLaVA/InternVL spellings kept for the families this converter does not accept yet -- no checkpoint here
// has been seen through them. A family whose tower is spelled otherwise gets "unsupported architecture" today and needs
// its own prefix with its own fixture, which is why gpt-oss's wrapper class is not accepted in this build.
bool is_vision_tower_tensor(const std::string& hf_name) {
    static const char* kPrefixes[] = {"model.visual.", "visual.", "vision_tower.", "model.vision_tower.",
                                      "multi_modal_projector.", "model.multi_modal_projector.", "mlp1."};
    for (const char* p : kPrefixes)
        if (hf_name.rfind(p, 0) == 0) return true;
    return false;
}

bool is_conv1d_target(const std::string& gguf_name) {
    return gguf_name.find(".attn_qkv") != std::string::npos || gguf_name.find(".attn_output") != std::string::npos ||
           gguf_name.find(".ffn_up") != std::string::npos || gguf_name.find(".ffn_down") != std::string::npos;
}

// gpt2: HF's Conv1D stores a projection as [in, out] (row-major, `in` the outer dimension); ggml reads
// dims[0] as the contiguous input feature, so the same numbers have to be re-laid as [out, in].
// Layout only: a byte copy per element, so the element type does not change.
std::vector<char> transpose_out_in(const char* src, uint32_t elem, uint64_t in, uint64_t out) {
    std::vector<char> dst(static_cast<size_t>(in * out * elem));
    for (uint64_t o = 0; o < out; ++o)
        for (uint64_t i = 0; i < in; ++i)
            std::memcpy(dst.data() + (o * in + i) * elem, src + (i * out + o) * elem, elem);
    return dst;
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

// GPT-OSS stores per-head sinks as a bare parameter. openai-moe.cpp loads the weight.
std::string mapped_name(const std::string& tmpl, const SplitName& split) {
    const bool bare_sinks = tmpl == "blk.{bid}.attn_sinks" && split.suffix.empty();
    return expand(tmpl, split.block) + (bare_sinks ? ".weight" : split.suffix);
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

// Only these HF suffixes are permuted by LlamaModel.modify_tensors. The GGUF name
// alone cannot distinguish q_proj from q_proj_no_perm (likewise for keys).
bool needs_qk_permutation(const std::string& name) {
    return ends_with(name, "q_proj.weight") || ends_with(name, "q_proj.bias") ||
           ends_with(name, "k_proj.weight") || ends_with(name, "k_proj.bias");
}

// conversion/llama.py:185-190 reshapes [heads, 2, d/2, ...] then swaps axes 1 and 2.
// Each entry selects a source row for both the weight and any per-row scale.
std::vector<uint64_t> qk_row_order(uint64_t rows, int64_t heads) {
    if (heads <= 0) throw std::runtime_error("cannot permute q/k without a head count");
    if (rows % heads != 0) throw std::runtime_error("q/k rows are not a multiple of the head count");
    const uint64_t d = rows / heads;
    if (d % 2 != 0) throw std::runtime_error("q/k head dimension is odd, so it cannot be permuted");
    std::vector<uint64_t> order(rows);
    for (uint64_t i = 0; i < rows; ++i) {
        const uint64_t j = i % d;
        order[i] = i - j + (j % 2) * (d / 2) + j / 2;
    }
    return order;
}

// ---------------------------------------------------------------- tokenizer

struct Tokenizer {
    std::vector<std::string> tokens;
    std::vector<uint32_t> types;
    std::vector<std::string> merges;
    int64_t bos = -1, eos = -1, unk = -1, pad = -1;
    // engine#3857 slice 11: llama.cpp reads end-of-turn / end-of-message separately (tokenizer.ggml.eot_token_id
    // / eom_token_id), and GLM is the family that names them (conversion/base.py _set_vocab_glm).
    int64_t eot = -1, eom = -1;
    bool add_bos = true, add_eos = false;
    bool from_vocab_json = false;  // built from vocab.json + merges.txt rather than tokenizer.json
    bool pre_unrecognised = false;  // no recipe matched: the key is not written, and the caller says so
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

void load_tokenizer(const fs::path& dir, const json& cfg, Tokenizer& tok, const std::string& arch,
                    const std::string& pre_override = std::string()) {
    const json tj = read_json(dir / "tokenizer.json", false);
    const json tc = read_json(dir / "tokenizer_config.json", false);
    std::map<int64_t, std::string> base;

    // gpt2 ships its BPE as `vocab.json` (token -> id, already in the byte-level spelling gguf stores) and
    // `merges.txt` (whose first line is a `#version` header), and no tokenizer.json at all.
    if (tj.is_null()) {
        tok.from_vocab_json = true;
        const json vj = read_json(dir / "vocab.json", true);
        if (!vj.is_object() || vj.empty()) throw std::runtime_error("vocab.json is not a token -> id object");
        for (const auto& [token, id] : vj.items()) {
            if (!id.is_number_unsigned() && !id.is_number_integer()) continue;
            base[id.get<int64_t>()] = token;
        }
        // llama.cpp skips only the first line when it is the `#version` header (conversion/base.py
        // get_vocab_base: `merges[1:]`); gpt2's own list has eight merges that begin with a '#'.
        std::istringstream merges(read_file(dir / "merges.txt"));
        bool first = true;
        for (std::string line; std::getline(merges, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (first) {
                first = false;
                if (!line.empty() && line[0] == '#') continue;
            }
            if (line.empty()) continue;
            tok.merges.push_back(line);
        }
    } else {
        if (!tj.contains("model") || !tj["model"].is_object() || !tj["model"].contains("vocab")) {
            throw std::runtime_error("tokenizer.json has no model.vocab (a BPE tokenizer is expected)");
        }
        for (const auto& [token, id] : tj["model"]["vocab"].items()) {
            if (!id.is_number_unsigned() && !id.is_number_integer()) continue;
            base[id.get<int64_t>()] = token;
        }
        if (tj["model"].contains("merges") && tj["model"]["merges"].is_array()) {
            for (const auto& m : tj["model"]["merges"]) {
                if (m.is_string()) tok.merges.push_back(m.get<std::string>());
                else if (m.is_array() && m.size() == 2) tok.merges.push_back(m[0].get<std::string>() + " " + m[1].get<std::string>());
            }
        }
    }
    if (base.empty()) throw std::runtime_error("the checkpoint has an empty vocabulary");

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
    const int64_t id_max = want;  // one past the highest id the tokenizer itself names
    // config's vocab_size may reserve ids nothing names (Qwen3 reserves 267 of 151,936); the
    // reference fills those with [PAD<i>] and UNUSED, and a loader that sees a shorter table
    // would renumber nothing but would still disagree with the Python conversion byte for byte.
    //
    // engine#3857 slice 11: it may only ever LENGTHEN the table. A config that says less than the
    // tokenizer carries used to shrink it, and the assignment loop below then wrote past the end -- a
    // heap corruption, not a refusal (measured: GLM-4.6's real 151,365-id tokenizer in a directory whose
    // config still said vocab_size 9 aborted with `malloc(): invalid size`). A checkpoint whose two files
    // disagree is now named and refused.
    int64_t cfg_vocab = 0;
    if (json_num(cfg, "vocab_size", cfg_vocab) && cfg_vocab > 0) {
        if (cfg_vocab < id_max)
            throw std::runtime_error("config.json says vocab_size " + std::to_string(cfg_vocab) +
                                     " but the tokenizer names ids up to " + std::to_string(id_max - 1) +
                                     "; refusing rather than writing a table the checkpoint does not have");
        want = std::max(want, cfg_vocab);
    }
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

    auto token_id = [&](const char* text_key) -> int64_t {
        if (tc.is_object() && tc.contains(text_key) && tc[text_key].is_string()) {
            const std::string text = tc[text_key].get<std::string>();
            for (size_t i = 0; i < tok.tokens.size(); ++i) {
                if (tok.tokens[i] == text) return static_cast<int64_t>(i);
            }
        }
        return -1;
    };
    // ids: config.json's own, else tokenizer_config.json's token text looked up in the table.
    auto id_from = [&](const char* cfg_key, const char* text_key) -> int64_t {
        int64_t v = -1;
        if (json_num(cfg, cfg_key, v)) return v;
        // GLM-4.6 states `eos_token_id` as an ARRAY of three ids (151329, 151336, 151338): the first is the
        // stop token, the other two are the eot/eom nobody can tell apart without their names, which is why
        // traits.tok_eot/tok_eom resolve those by text below. Taking element [0] follows the reference
        // (conversion/base.py `_set_vocab_glm`), and it is this export's convention rather than a property of
        // the schema: an array whose first id is NOT the stop token would need a name here, so a family that
        // ships one should state which element it means instead of inheriting the index.
        if (cfg.is_object() && cfg.contains(cfg_key) && cfg[cfg_key].is_array() && !cfg[cfg_key].empty() &&
            (cfg[cfg_key][0].is_number_unsigned() || cfg[cfg_key][0].is_number_integer()))
            return cfg[cfg_key][0].get<int64_t>();
        return token_id(text_key);
    };
    tok.bos = id_from("bos_token_id", "bos_token");
    // BitNet 2B4T's tokenizer ends a chat turn at eot_id, while config.json names end_of_text.
    tok.eos = arch == "bitnet" ? token_id("eos_token") : -1;
    if (tok.eos < 0) tok.eos = id_from("eos_token_id", "eos_token");
    tok.unk = id_from("unk_token_id", "unk_token");
    tok.pad = id_from("pad_token_id", "pad_token");
    // "Add BOS" comes from tokenizer_config.json when it says so, and otherwise from the architecture: llama.cpp
    // leaves a BPE model without BOS (llama-vocab.cpp:2144) and defaults SPM/WPM to BOS (:2813/:2819). gpt2 is
    // the BPE family here, and its tokenizer_config.json -- which does exist -- has no add_bos_token key, so the
    // arch default has to apply on both branches rather than only when the file is missing.
    const ArchTraits traits = traits_for(arch);
    // engine#3857 slice 11: a family whose special tokens are known by NAME resolves them here. GLM-4.6's
    // config.json carries no bos at all and an ambiguous eos array, while the added vocab names exactly what
    // llama.cpp wants (bos [gMASK], eot <|user|>, eom <|observation|>; conversion/base.py:2640-2643). A name
    // that is missing is a refusal rather than a guess, which is what the reference does too (it indexes
    // get_added_vocab() and raises).
    const auto id_of_name = [&](const char* text, const char* what) -> int64_t {
        for (size_t i = 0; i < tok.tokens.size(); ++i) {
            if (tok.tokens[i] == text) return static_cast<int64_t>(i);
        }
        throw std::runtime_error(arch + " selects its " + what + " token by name and \"" + text +
                                 "\" is not in this checkpoint's vocabulary");
    };
    if (traits.tok_bos != nullptr) tok.bos = id_of_name(traits.tok_bos, "bos");
    if (traits.tok_eot != nullptr) tok.eot = id_of_name(traits.tok_eot, "eot");
    if (traits.tok_eom != nullptr) tok.eom = id_of_name(traits.tok_eom, "eom");
    // engine#3859: a tokenizer_config.json that says `bos_token: null` has no BOS to add. The reference
    // writer emits no `tokenizer.ggml.add_bos_token` key for these families and the loader leaves a BPE
    // model without one (llama-vocab.cpp:2144), so claiming one prepends a token the reference never
    // sees -- and then every comparison against it (perplexity, same-top-1) is answered about a
    // different sequence. `bos_token: null` is such a declaration, not a missing field.
    const bool declares_no_bos = tc.is_object() && tc.contains("bos_token") && tc["bos_token"].is_null();
    tok.add_bos = declares_no_bos ? false : traits.default_add_bos;
    if (tc.is_object()) {
        tok.add_bos = json_bool_default(tc, "add_bos_token",
                                        declares_no_bos ? false : traits.default_add_bos);
        tok.add_eos = json_bool_default(tc, "add_eos_token", false);
        if (tc.contains("chat_template")) {
            if (tc["chat_template"].is_string()) tok.chat_template = tc["chat_template"].get<std::string>();
            else if (tc["chat_template"].is_array() && !tc["chat_template"].empty() && tc["chat_template"][0].is_object() &&
                     tc["chat_template"][0].contains("template"))
                tok.chat_template = tc["chat_template"][0]["template"].get<std::string>();
        }
    }
    // engine#3857 slice 12 review: llama.cpp needs `tokenizer.ggml.pre` and has two Deepseek recipes. The pin
    // picks between them by hashing the checkpoint's own tokenizer; this build cannot run a BPE, so it reads
    // the RECIPE instead -- the pre_tokenizer block of tokenizer.json. Measured on the published files:
    //   V3 / V3.2  4 parts, Split "\p{N}{1,3}" first           -> llama.cpp's DEEPSEEK3_LLM table
    //   V2 / Coder 7 parts, Splits "[\r\n]" ... "\s+$" ...     -> DEEPSEEK_LLM / DEEPSEEK_CODER table
    // "deepseek-v3" and "joyai-llm" are the SAME regex table in src/llama-vocab.cpp:327-331, so the V3 recipe
    // is safe to name as deepseek-v3 whatever the card calls it. V2 and Coder-V2 are structurally identical
    // (verified against DeepSeek-V2-Lite and DeepSeek-Coder-V2-Lite-Instruct: 7 identical pretokenizers), and
    // the two tables are NOT the same shape -- an earlier revision of this comment said they "differ only in
    // clean_spaces", which is backwards: all three deepseek pre-types set `clean_spaces = false`
    // (:2516, :2521, :2526), and what differs is the regex list:
    //   DEEPSEEK_LLM   (:317)  "[\r\n]", " ?<latin ranges>+", " ?[!-/:-~…]+", "\s+$", "<CJK>+", "\p{N}+"
    //   DEEPSEEK_CODER (:351)  "[\r\n]", " ?\p{L}+", " ?\p{P}+", "<CJK>+", "\p{N}"
    // so a Coder checkpoint named deepseek-llm splits `_`, `\p{P}` runs and digits differently from its own
    // tokenizer. That is why `Options::pre` exists: the recipe cannot tell them apart and the operator can.
    if (traits.pre_from_recipe && !pre_override.empty()) {
        tok.pre = pre_override;
    } else if (traits.pre_from_recipe) {
        bool v3 = false, v2 = false;
        if (tj.is_object() && tj.contains("pre_tokenizer") && tj["pre_tokenizer"].is_object()) {
            const json& pt = tj["pre_tokenizer"];
            std::vector<const json*> parts;
            if (pt.contains("pretokenizers") && pt["pretokenizers"].is_array()) {
                for (const auto& p : pt["pretokenizers"]) parts.push_back(&p);
            } else {
                parts.push_back(&pt);
            }
            for (const json* p : parts) {
                if (!p->is_object() || json_str(*p, "type") != "Split" || !p->contains("pattern")) continue;
                const json& pat = (*p)["pattern"];
                const std::string re = pat.is_object() ? json_str(pat, "Regex") : std::string();
                if (re.find("\\p{N}{1,3}") != std::string::npos) v3 = true;
                if (re == "\\s+$" || re == "[\\r\\n]") v2 = true;
            }
        }
        if (v3) tok.pre = "deepseek-v3";
        else if (v2) tok.pre = "deepseek-llm";
        else tok.pre_unrecognised = true;  // reported on the conversion line, never silent
    }
    // tokenizer.ggml.pre: qwen3 pretokenizes like qwen2; llama like llama-bpe when it is a Llama-3
    // vocab, else the plain llama splitter.
    // qwen2 and qwen3 share the qwen2 splitter (conversion/qwen.py: Qwen3Model derives from Qwen2Model).
    if (arch == "qwen3" || arch == "qwen2") tok.pre = "qwen2";
    else if (arch == "gpt2") tok.pre = "gpt-2";
    // engine#3857 slice 11: measured, not guessed -- the pin picks this by hashing GLM-4.6's own tokenizer
    // (conversion/base.py get_vocab_base_pre: a1336059… -> "glm4", base.py:1872).
    else if (arch == "glm4moe") tok.pre = "glm4";
    else if (arch == "llama" || arch == "bitnet")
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
    // engine#3857: a MoE checkpoint. 0 experts means a dense checkpoint and none of these is written.
    int64_t n_expert = 0, n_expert_used = 0, moe_ffn = 0;
    // engine#3857 slice 11: GLM-4.6's MoE shape and its partial rope, all read from config.json.
    int64_t n_shared = 0, n_dense_first = 0, rope_dim = 0;
    double routed_scale = 0.0;
    bool norm_topk = false;
    // engine#3857 slice 12: MLA (Deepseek V2/V3) -- the latent ranks and the three head dims the fused
    // kv_b_proj is split by, plus yarn's log multiplier.
    int64_t kv_lora = 0, q_lora = 0, qk_nope = 0, qk_rope = 0, v_head = 0;
    int64_t n_kv_ckpt = 0;  // the checkpoint's own KV head count, which MLA's header must not carry
    double yarn_log_mul = 0.0;
    // engine#3857 slice 13: V3.2's sparse-attention indexer geometry.
    int64_t idx_heads = 0, idx_key = 0, idx_topk = 0;
    // engine#3857 slice 14: gpt-oss's sliding window. Written as `*.attention.sliding_window`
    // (gguf-py add_sliding_window), and its MoE has no dense sibling -- every layer is experts only -- so
    // `expert_feed_forward_length` comes from `intermediate_size` rather than `moe_intermediate_size`.
    int64_t sliding_window = 0;
    // engine#3857 slice 14 review: rope SCALING. The published gpt-oss card carries a top-level
    // `rope_theta: 150000` and `rope_scaling {rope_type: yarn, factor: 32,
    // original_max_position_embeddings: 4096, beta_fast: 32, beta_slow: 1, truncate: false}`; without
    // `rope.scaling.factor` the loader substitutes 1.0 and every position beyond the trained window is
    // wrong -- silently (conversion/base.py:1675-1695 writes these for any scaling type).
    std::string rope_type;      // "none" when the checkpoint asks for none
    double rope_factor = 0.0, yarn_beta_fast = 0.0, yarn_beta_slow = 0.0;
    int64_t rope_orig_ctx = 0;
    int yarn_truncate = -1;     // -1 = the checkpoint does not say
    // engine#3857 slice 15: Qwen3.5-MoE's linear-attention layers. HF stores the V heads GROUPED by K head
    // and ggml broadcasts them TILED, so linear_attn tensors are permuted when the two counts differ
    // (conversion/qwen.py:618-674). Equal counts means nothing to do, and that arm matters.
    int64_t lin_k_heads = 0, lin_v_heads = 0, lin_k_dim = 0, lin_v_dim = 0;
    // MRoPE: `{arch}.rope.dimension_sections` is REQUIRED by llama.cpp's qwen35 loaders and the reference
    // always writes it, defaulting to [11, 11, 10, 0] when the checkpoint omits it (qwen.py:676-689).
    std::vector<uint32_t> mrope_sections;
};

uint64_t space_available(const std::string& out) {
    std::error_code ec;
    fs::path dir = fs::path(out).parent_path();
    if (dir.empty()) dir = ".";
    const fs::space_info si = fs::space(dir, ec);
    if (ec) throw std::runtime_error("cannot read the free space of " + dir.string() + ": " + ec.message());
    return static_cast<uint64_t>(si.available);
}

// engine#3857: <out>.tmp.<pid> files are unambiguously this tool's, and nothing sweeps them, so the refusal can
// at least say how much they hold. Sizes only: deleting a live conversion's temp file would break the rename.
uint64_t stale_temp_bytes(const std::string& out) {
    const fs::path target(out);
    const fs::path dir = target.parent_path().empty() ? fs::path(".") : target.parent_path();
    const std::string prefix = target.filename().string() + ".tmp.";
    std::error_code ec;
    uint64_t total = 0;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.compare(0, prefix.size(), prefix) != 0) continue;
        const std::uintmax_t bytes = it->file_size(ec);
        if (ec) continue;
        total += bytes;
    }
    return total;
}

// engine#3857: a second conversion to the same --out must not write the first one's temp file, so the name
// carries the process id.
long current_pid() {
#if defined(_WIN32)
    return static_cast<long>(_getpid());
#else
    return static_cast<long>(::getpid());
#endif
}

// engine#3857: .tmp+rename protects against a process dying; only fsync protects against the page cache, where
// the rename can reach the disk before the data and the reader then finds a short file under the final name.
void sync_file(const std::string& path) {
#if defined(_WIN32)
    // No FlushFileBuffers yet: the Windows build does not promise a durable rename (--help says "synced" only
    // for the platforms that sync).
    (void)path;
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot reopen " + path + " to sync it: " + std::strerror(errno));
    if (::fsync(fd) != 0) {
        const int err = errno;
        ::close(fd);
        throw std::runtime_error("cannot sync " + path + ": " + std::strerror(err));
    }
    ::close(fd);
#endif
}

// The rename itself needs the directory synced, or the name can be lost on a crash after the data is safe.
void sync_parent(const std::string& path) {
#if defined(_WIN32)
    (void)path;
#else
    fs::path dir = fs::path(path).parent_path();
    if (dir.empty()) dir = ".";
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return;  // best effort: the file itself is already durable
    ::fsync(fd);
    ::close(fd);
#endif
}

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

// engine#3857: a conversion keeps the checkpoint and writes a second copy, so it can fill a disk and leave a
// truncated GGUF that still parses. Both numbers are computed before any file is created, and the refusal
// names them; pure arithmetic so the two call sites (auto, preflight) and the test agree.
std::string space_refusal(uint64_t need, uint64_t have, const std::string& quant, uint64_t stale_bytes) {
    if (need <= have) return "";
    // Advice that names the plan the operator is already on would be telling them to do what they just did
    // (auto picks q8_0 and the preflight still refuses), and q8_0 is larger than the packed plans, so pointing
    // a q4_1 operator at it would point the wrong way.
    const std::string advice =
        quant == "q8_0" ? "this is already the q8_0 plan: q4_1 or mxfp4 write about half of it"
        : (quant == "q4_1" || quant == "mxfp4") ? "this is already the smallest plan this build writes"
                                                : "an exact copy is one checkpoint, --quant q8_0 about half of one";
    std::string why = "it writes " + std::to_string(need) + " bytes and the directory has " + std::to_string(have) +
                      " free (" + advice + ")";
    // The temp name carries the pid, so an interrupted conversion is never reused and nothing sweeps it: say so,
    // because on the disk this guard exists for those leftovers are the difference between refusing and fitting.
    if (stale_bytes != 0)
        why += ". " + std::to_string(stale_bytes) + " bytes sit in " + "*.tmp.* files from interrupted conversions "
               "beside it; removing them frees that much";
    return why;
}

std::string quant_auto(uint64_t exact_bytes, uint64_t available) {
    // exact_bytes is what `--quant none` writes at the requested --dtype, not the checkpoint's file size:
    // --dtype f32 doubles it and a packed int4 checkpoint expands, so the caller scales it. 5 % covers the
    // header, per-tensor alignment and the tokenizer table.
    return available >= exact_bytes + exact_bytes / 20 ? "none" : "q8_0";
}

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
            return mapped_name(a->map[i].gguf, split);
        }
    }
    return std::string();
}

// engine#3857: a MoE checkpoint ships one tensor per expert -- `...layers.<b>.<mid>.experts.<E>.<proj>.weight` --
// while GGUF stores one 3-D tensor per projection, experts stacked in index order. The already-aggregated spelling
// (`mlp.experts.gate_proj`) parses as no expert here and goes through the ordinary map, which names it ffn_*_exps.
struct ExpertTensor {
    int64_t block = -1;
    int64_t index = -1;
    std::string proj;  // "gate", "up" or "down"
};

ExpertTensor expert_tensor(const std::string& name) {
    ExpertTensor out;
    const size_t lay = name.find(".layers.");
    if (lay == std::string::npos) return out;
    const size_t bpos = lay + 8;  // ".layers."
    const size_t bdot = name.find('.', bpos);
    if (bdot == std::string::npos) return out;
    for (const char ch : name.substr(bpos, bdot - bpos))
        if (ch < '0' || ch > '9') return out;  // "<...>layers.x.<...>" is not a block index
    const size_t exp = name.find(".experts.", bdot);
    if (exp == std::string::npos) return out;
    const size_t epos = exp + 9;  // ".experts."
    const size_t edot = name.find('.', epos);
    if (edot == std::string::npos || epos == edot) return out;
    for (const char ch : name.substr(epos, edot - epos))
        if (ch < '0' || ch > '9') return out;  // the aggregated spelling, not a per-expert one
    const std::string rest = name.substr(edot + 1);
    const char* proj = nullptr;
    if (rest == "gate_proj.weight") proj = "gate";
    else if (rest == "up_proj.weight") proj = "up";
    else if (rest == "down_proj.weight") proj = "down";
    if (proj == nullptr) return out;
    out.block = std::strtoll(name.substr(bpos, bdot - bpos).c_str(), nullptr, 10);
    out.index = std::strtoll(name.substr(epos, edot - epos).c_str(), nullptr, 10);
    out.proj = proj;
    return out;
}

// engine#3857 slice 11: the LAYER index of a name, i.e. the number after ".layers." (-1 when the name has no
// such segment). `split_name().block` is the trailing number, which for `…experts.<E>.<proj>.weight` is the
// expert, so a rule about layers must not use it.
int64_t layer_index_of(const std::string& name) {
    const size_t l = name.find(".layers.");
    if (l == std::string::npos) return -1;
    const size_t b = l + 8;  // ".layers."
    const size_t d = name.find('.', b);
    if (d == std::string::npos || d == b) return -1;
    for (size_t i = b; i < d; ++i) {
        if (name[i] < '0' || name[i] > '9') return -1;
    }
    return std::strtoll(name.substr(b, d - b).c_str(), nullptr, 10);
}

std::string canonical_dtype(const std::string& in) {
    if (in == "F16" || in == "F32" || in == "BF16") return in;
    if (in == "f32") return "F32";
    if (in == "f16") return "F16";
    if (in == "bf16") return "BF16";
    return in;
}


// engine#3857: a file written under a name nothing loads, renamed only once it is whole. Athrown
// exception removes it; a signal leaves it, which is harmless because nothing loads that name.
struct TmpFile {
    std::string path, final_path;
    bool keep = false;
    ~TmpFile() {
        if (keep) return;
        std::error_code ec;
        fs::remove(path, ec);
    }
};

// engine#3859: the shapes a GGUF carries, from the checkpoint's config.json. `convert()` and the
// repack writer (write_tensors, below) read them the same way, so they read them in one place.
Ctx read_ctx(const fs::path& dir, const json& cfg, const Hf2GgufArch* arch) {
    Ctx c;
    c.arch = arch;
    const ArchTraits traits = traits_for(arch->arch);
    c.cfg = cfg;
    c.tcfg = read_json(dir / "tokenizer_config.json", false);
    c.n_layer = json_int(cfg, "num_hidden_layers", json_int(cfg, "n_layer", 0));
    c.hidden = json_int(cfg, "hidden_size", json_int(cfg, "n_embd", 0));
    c.n_head = json_int(cfg, "num_attention_heads", json_int(cfg, "n_head", 0));
    c.n_kv = json_int(cfg, "num_key_value_heads", c.n_head);
    c.ffn = json_int(cfg, "intermediate_size", 0);
    if (c.ffn <= 0) c.ffn = json_int(cfg, "ffn_dim", 0);   // engine#3857: OPT names the MLP width ffn_dim
    // gpt2's config.json states no intermediate_size: the MLP is 4x the embedding (conversion/gpt2.py:23
    // `add_feed_forward_length(4 * n_embd)`), so deriving it is the reference's own arithmetic.
    if (c.ffn <= 0 && traits.ffn_is_4x && c.hidden > 0) c.ffn = 4 * c.hidden;
    c.eps = json_num(cfg, traits.eps_json, traits.eps_default);
    c.rope_theta = json_num(cfg, "rope_theta", 10000.0);
    c.ctx_len = json_int(cfg, traits.ctx_json, 0);
    c.head_dim = json_int(cfg, "head_dim", c.n_head > 0 ? c.hidden / c.n_head : 0);
    c.n_expert = json_int(cfg, "num_experts", json_int(cfg, "num_local_experts", json_int(cfg, "n_routed_experts", 0)));
    c.n_expert_used = json_int(cfg, "num_experts_per_tok", json_int(cfg, "moe_top_k", 0));
    c.moe_ffn = json_int(cfg, "moe_intermediate_size", 0);
    // engine#3857 slice 14: gpt-oss (see traits.stack_split below). Two things differ from every family
    // handled so far, both measured on openai/gpt-oss's own config.json:
    //   * `intermediate_size` IS the expert width -- there is no dense MLP and no `moe_intermediate_size`,
    //     so the MoE keys must take it from there or the generic MoE block throws "must state ...;
    //     moe_intermediate_size" on a perfectly good checkpoint.
    //   * rope lives under `rope_parameters` (transformers 5.x nesting), and there is NO top-level
    //     `rope_theta` -- so a reader that only knows `rope_scaling` silently converts with theta 10000
    //     instead of 150000, which is a wrong model rather than a refusal.
    if (traits.stack_split) {
        if (c.moe_ffn <= 0 && c.ffn > 0) c.moe_ffn = c.ffn;
        // openai-moe.cpp requires ATTENTION_SLIDING_WINDOW, stored as GGUF uint32.
        if (!cfg.contains("sliding_window") || !cfg["sliding_window"].is_number_integer() ||
            cfg["sliding_window"] <= 0 || cfg["sliding_window"] > UINT32_MAX)
            throw std::runtime_error("GPT-OSS requires sliding_window to be a positive uint32");
        c.sliding_window = cfg["sliding_window"].get<uint32_t>();
    }
    // engine#3857 slice 15: Qwen3.5-MoE's linear-attention geometry and its MRoPE sections.
    if (traits.mrope) {
        c.lin_k_heads = json_int(cfg, "linear_num_key_heads", 0);
        c.lin_v_heads = json_int(cfg, "linear_num_value_heads", 0);
        c.lin_k_dim = json_int(cfg, "linear_key_head_dim", 0);
        c.lin_v_dim = json_int(cfg, "linear_value_head_dim", 0);
        const json* rp2 = nullptr;
        if (cfg.contains("rope_parameters") && cfg["rope_parameters"].is_object()) rp2 = &cfg["rope_parameters"];
        else if (cfg.contains("rope_scaling") && cfg["rope_scaling"].is_object()) rp2 = &cfg["rope_scaling"];
        if (rp2 != nullptr && rp2->contains("mrope_section") && (*rp2)["mrope_section"].is_array())
            for (const auto& v : (*rp2)["mrope_section"])
                c.mrope_sections.push_back(static_cast<uint32_t>(v.is_number() ? v.get<int64_t>() : 0));
        while (c.mrope_sections.size() < 4) c.mrope_sections.push_back(0);
        if (c.mrope_sections[0] + c.mrope_sections[1] + c.mrope_sections[2] == 0)
            c.mrope_sections = {11u, 11u, 10u, 0u};
    }
    // engine#3857 slice 14 review: rope scaling, read from whichever object the checkpoint uses. MEASURED on
    // openai/gpt-oss-20b/config.json: it carries a top-level `rope_theta: 150000` and a `rope_scaling` object
    // ({rope_type yarn, factor 32, original_max_position_embeddings 4096, beta_fast 32, beta_slow 1,
    // truncate false}) with `rope_parameters: null` -- an earlier revision of this code claimed the reverse,
    // generalising from `hf-internal-testing/tiny-random-GptOssForCausalLM`, which is a transformers-5.x
    // re-save that nests the same fields under `rope_parameters`. Both spellings are supported; the published
    // one is the one that has to be right.
    const json* rs = nullptr;
    if (cfg.contains("rope_scaling") && cfg["rope_scaling"].is_object()) rs = &cfg["rope_scaling"];
    else if (cfg.contains("rope_parameters") && cfg["rope_parameters"].is_object()) rs = &cfg["rope_parameters"];
    if (rs != nullptr) {
        c.rope_type = json_str(*rs, "rope_type");
        if (c.rope_type.empty()) c.rope_type = json_str(*rs, "type");
        if (c.rope_type == "default") c.rope_type.clear();
        c.rope_factor = json_num(*rs, "factor", 0.0);
        c.rope_orig_ctx = json_int(*rs, "original_max_position_embeddings", 0);
        c.yarn_beta_fast = json_num(*rs, "beta_fast", 0.0);
        c.yarn_beta_slow = json_num(*rs, "beta_slow", 0.0);
        if (rs->contains("truncate") && (*rs)["truncate"].is_boolean())
            c.yarn_truncate = (*rs)["truncate"].get<bool>() ? 1 : 0;
        // the re-saved shape keeps `rope_theta` inside the same object
        if (json_num(cfg, "rope_theta", 0.0) <= 0.0) c.rope_theta = json_num(*rs, "rope_theta", c.rope_theta);
    }
    // engine#3857 slice 11: GLM-4.6's MoE keys and its partial rope (conversion/glm.py:151-190).
    c.n_shared = json_int(cfg, "n_shared_experts", 0);
    c.n_dense_first = json_int(cfg, "first_k_dense_replace", 0);
    c.routed_scale = json_num(cfg, "routed_scaling_factor", 0.0);
    c.norm_topk = json_bool_default(cfg, "norm_topk_prob", false);
    // A partial rope rotates only part of each head (GLM-4.6: 0.5 x head_dim); llama.cpp reads it as
    // `*.rope.dimension_count` and falls back to key_length when the key is absent.
    const double partial = json_num(cfg, "partial_rotary_factor", 1.0);
    if (partial > 0.0 && partial < 1.0) c.rope_dim = static_cast<int64_t>(c.head_dim * partial + 0.5);
    // engine#3857 slice 12: MLA. Deepseek declares its latent ranks plus the three head dims that the fused
    // kv_b_proj is split by (conversion/deepseek.py:340-362).
    c.kv_lora = json_int(cfg, "kv_lora_rank", 0);
    c.q_lora = json_int(cfg, "q_lora_rank", 0);
    c.qk_nope = json_int(cfg, "qk_nope_head_dim", 0);
    c.qk_rope = json_int(cfg, "qk_rope_head_dim", 0);
    c.v_head = json_int(cfg, "v_head_dim", 0);
    if (traits.mla) {
        if (c.kv_lora <= 0 || c.qk_nope <= 0 || c.qk_rope <= 0 || c.v_head <= 0)
            throw std::runtime_error("a deepseek2 (MLA) checkpoint must state kv_lora_rank, qk_nope_head_dim, "
                                     "qk_rope_head_dim and v_head_dim; the fused kv_b_proj cannot be split without them");
        // One KV head: llama.cpp decompresses the latents itself ("deepseek2 using MLA converts into MQA",
        // conversion/deepseek.py:326), so the file must not claim the checkpoint's 128 KV heads.
        c.n_kv = 1;
        c.n_kv_ckpt = json_int(cfg, "num_key_value_heads", 0);
        c.rope_dim = c.qk_rope;
        if (cfg.contains("rope_scaling") && cfg["rope_scaling"].is_object())
            c.yarn_log_mul = 0.1 * json_num(cfg["rope_scaling"], "mscale_all_dim", 0.0);
    }
    // engine#3857 slice 13: V3.2's indexer geometry (conversion/deepseek.py:516-521).
    if (traits.dsa_indexer) {
        c.idx_heads = json_int(cfg, "index_n_heads", 0);
        c.idx_key = json_int(cfg, "index_head_dim", 0);
        c.idx_topk = json_int(cfg, "index_topk", 0);
        if (c.idx_heads <= 0 || c.idx_key <= 0 || c.idx_topk <= 0)
            throw std::runtime_error("a deepseek32 (V3.2) checkpoint must state index_n_heads, index_head_dim and "
                                     "index_topk; its per-block indexer tensors size themselves from them");
    }
    if (c.n_layer <= 0 || c.hidden <= 0 || c.n_head <= 0 || c.ffn <= 0 || c.head_dim <= 0) {
        throw std::runtime_error("config.json is missing a shape this converter needs (num_hidden_layers, "
                                "hidden_size, num_attention_heads, intermediate_size)");
    }
    return c;
}

// The metadata block (general.*, the arch's geometry, the tokenizer), serialized. `*kv_count` is what
// the header states, and its size is part of the space preflight. One writer for both entry points: a
// repack whose metadata differed from a conversion's would load nowhere.
std::string metadata_block(const Ctx& c, const Tokenizer& tok, const std::string& name, uint32_t file_type,
                           uint64_t* kv_count) {
    const Hf2GgufArch* arch = c.arch;
    const ArchTraits traits = traits_for(arch->arch);
    std::ostringstream kvs;
    {
        GgufWriter kw(kvs);
        const std::string a = arch->arch;
        kw.kv_str("general.architecture", a);
        if (a == "bitnet" && c.cfg.contains("hidden_act") && !c.cfg.at("hidden_act").is_null()) {
            const auto act = c.cfg.at("hidden_act").get<std::string>();
            if (act != "relu2" && act != "silu")
                throw std::runtime_error("unsupported BitNet hidden activation " + act);
            kw.kv_str("bitnet.hidden_activation", act);
        }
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
        if (traits.kv_dims) {
            kw.kv_u32(a + ".attention.head_count_kv", static_cast<uint32_t>(c.n_kv));
            // engine#3857 slice 12: MLA declares the COMPRESSED latent lengths where a dense model has
            // head_dim, plus the decompressed MLA lengths next to them (conversion/deepseek.py:352-362).
            kw.kv_u32(a + ".attention.key_length",
                      static_cast<uint32_t>(traits.mla ? c.kv_lora + c.qk_rope : c.head_dim));
            kw.kv_u32(a + ".attention.value_length", static_cast<uint32_t>(traits.mla ? c.kv_lora : c.head_dim));
            if (traits.mla) {
                kw.kv_u32(a + ".attention.key_length_mla", static_cast<uint32_t>(c.qk_nope + c.qk_rope));
                kw.kv_u32(a + ".attention.value_length_mla", static_cast<uint32_t>(c.v_head));
                kw.kv_u32(a + ".attention.kv_lora_rank", static_cast<uint32_t>(c.kv_lora));
                if (c.q_lora > 0) kw.kv_u32(a + ".attention.q_lora_rank", static_cast<uint32_t>(c.q_lora));
            }
        }
        kw.kv_f32(a + traits.eps_key, static_cast<float>(c.eps));
        if (traits.rope) kw.kv_f32(a + ".rope.freq_base", static_cast<float>(c.rope_theta));
        // engine#3857 slice 14 review: the scaling TYPE and FACTOR, which the reference writes for every type
        // (conversion/base.py:1675-1695). Without the factor the loader uses 1.0 -- a 128k-trained yarn model
        // then computes positions as if it had never been scaled, and does so silently.
        if (traits.rope && !c.rope_type.empty()) {
            kw.kv_str(a + ".rope.scaling.type", c.rope_type);
            if (c.rope_factor > 0.0) kw.kv_f32(a + ".rope.scaling.factor", static_cast<float>(c.rope_factor));
            if (c.rope_orig_ctx > 0)
                kw.kv_u32(a + ".rope.scaling.original_context_length", static_cast<uint32_t>(c.rope_orig_ctx));
            if (c.rope_type == "yarn") {
                if (c.yarn_beta_fast > 0.0)
                    kw.kv_f32(a + ".rope.scaling.yarn_beta_fast", static_cast<float>(c.yarn_beta_fast));
                if (c.yarn_beta_slow > 0.0)
                    kw.kv_f32(a + ".rope.scaling.yarn_beta_slow", static_cast<float>(c.yarn_beta_slow));
                if (c.yarn_truncate >= 0) kw.kv_bool(a + ".rope.scaling.yarn_truncate", c.yarn_truncate != 0);
            }
        }
        if (traits.rope && c.yarn_log_mul > 0.0)
            kw.kv_f32(a + ".rope.scaling.yarn_log_multiplier", static_cast<float>(c.yarn_log_mul));
        // engine#3857 slice 13: V3.2's sparse-attention indexer (conversion/deepseek.py:516-521).
        if (traits.dsa_indexer) {
            kw.kv_u32(a + ".attention.indexer.head_count", static_cast<uint32_t>(c.idx_heads));
            kw.kv_u32(a + ".attention.indexer.key_length", static_cast<uint32_t>(c.idx_key));
            kw.kv_u32(a + ".attention.indexer.top_k", static_cast<uint32_t>(c.idx_topk));
        }
        if (traits.rope && c.rope_dim > 0 && c.rope_dim != c.head_dim)
            kw.kv_u32(a + ".rope.dimension_count", static_cast<uint32_t>(c.rope_dim));
        if (c.n_expert > 0) {
            if (c.n_expert_used <= 0 || c.moe_ffn <= 0)
                throw std::runtime_error("a MoE checkpoint must state num_experts_per_tok and moe_intermediate_size");
            kw.kv_u32(a + ".expert_count", static_cast<uint32_t>(c.n_expert));
            kw.kv_u32(a + ".expert_used_count", static_cast<uint32_t>(c.n_expert_used));
            kw.kv_u32(a + ".expert_feed_forward_length", static_cast<uint32_t>(c.moe_ffn));
        }
        // engine#3857 slice 11: GLM-4.6's own MoE keys (conversion/glm.py:157-190). Gated on the arch rather
        // than on the keys being present, so a qwen3moe file keeps writing exactly what it wrote before.
        if (traits.moe_kvs && c.n_expert > 0) {
            if (c.n_shared > 0) kw.kv_u32(a + ".expert_shared_count", static_cast<uint32_t>(c.n_shared));
            kw.kv_u32(a + ".leading_dense_block_count", static_cast<uint32_t>(c.n_dense_first));
            // gguf-py ExpertGatingFuncType: 1 SOFTMAX, 2 SIGMOID, 4 SQRTSOFTPLUS. GLM-4.6 gates with sigmoid,
            // and this is the family's documented value rather than a guess about the file: GLM-4.6's config.json
            // carries no gating key at all (checked: n_routed_experts, n_shared_experts, num_experts_per_tok,
            // norm_topk_prob, routed_scaling_factor are the whole MoE block), and the reference hardcodes it too --
            // conversion/glm.py:171-172 `add_expert_gating_func(ExpertGatingFuncType.SIGMOID)` with the comment
            // "sigmoid for GLM4_MOE". A NEW family must not copy this line: if its config names its gate
            // (`scoring_func`/`expert_gating_func` in some exports), read it and refuse a value that has no
            // ExpertGatingFuncType, or the model converts and then answers wrongly instead of refusing.
            //
            // engine#3857 slice 12: Deepseek is exactly that next family, and its converter writes NO such key
            // (conversion/deepseek.py:319-390) -- llama.cpp's default stands. So the write is gated on the trait
            // that means "this family hardcodes SIGMOID", which GLM sets and Deepseek does not.
            if (traits.expert_sigmoid) kw.kv_u32(a + ".expert_gating_func", 2u);
            if (c.routed_scale > 0.0) kw.kv_f32(a + ".expert_weights_scale", static_cast<float>(c.routed_scale));
            kw.kv_bool(a + ".expert_weights_norm", c.norm_topk);
        }
        // engine#3857 slice 15: MRoPE sections. Required by the qwen35 loaders, not optional.
        if (traits.mrope && !c.mrope_sections.empty())
            kw.kv_u32s(a + ".rope.dimension_sections", c.mrope_sections);
        // engine#3857 slice 14: gpt-oss alternates sliding and full attention (`layer_types`), and
        // llama.cpp reads the window from this key (gguf-py add_sliding_window -> attention.sliding_window).
        if (c.sliding_window > 0) kw.kv_u32(a + ".attention.sliding_window", static_cast<uint32_t>(c.sliding_window));
        kw.kv_u32(a + ".vocab_size", static_cast<uint32_t>(tok.tokens.size()));
        kw.kv_str("tokenizer.ggml.model", "gpt2");
        kw.kv_strs("tokenizer.ggml.tokens", tok.tokens);
        kw.kv_i32s("tokenizer.ggml.token_type", tok.types);
        kw.kv_strs("tokenizer.ggml.merges", tok.merges);
        kw.kv_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(std::max<int64_t>(tok.bos, 0)));
        kw.kv_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(std::max<int64_t>(tok.eos, 0)));
        // engine#3857 slice 11: the two ends llama.cpp separates from eos, when the family names them.
        if (tok.eot >= 0) kw.kv_u32("tokenizer.ggml.eot_token_id", static_cast<uint32_t>(tok.eot));
        if (tok.eom >= 0) kw.kv_u32("tokenizer.ggml.eom_token_id", static_cast<uint32_t>(tok.eom));
        if (tok.unk >= 0) kw.kv_u32("tokenizer.ggml.unknown_token_id", static_cast<uint32_t>(tok.unk));
        if (tok.pad >= 0) kw.kv_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(tok.pad));
        kw.kv_bool("tokenizer.ggml.add_bos_token", tok.add_bos);
        kw.kv_bool("tokenizer.ggml.add_eos_token", tok.add_eos);
        if (a == "bitnet") {
            if (c.tcfg.contains("clean_up_tokenization_spaces") && c.tcfg["clean_up_tokenization_spaces"].is_boolean())
                kw.kv_bool("tokenizer.ggml.clean_spaces", c.tcfg["clean_up_tokenization_spaces"].get<bool>());
            kw.kv_bool("tokenizer.ggml.add_sep_token", false);
        } else if (!tok.from_vocab_json && traits.bpe_keys) {
            kw.kv_bool("tokenizer.ggml.clean_spaces", false);
            kw.kv_bool("tokenizer.ggml.normalizer.nfc", true);
        }
        if (!tok.pre.empty()) kw.kv_str("tokenizer.ggml.pre", tok.pre);
        if (!tok.chat_template.empty()) kw.kv_str("tokenizer.chat_template", tok.chat_template);
        if (kv_count != nullptr) *kv_count = kw.kv_count;
    }
    return kvs.str();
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

    const Ctx c = read_ctx(dir, cfg, arch);
    const ArchTraits traits = traits_for(arch->arch);

    // tensors: the checkpoint's own, in name order per file, all files at once
    std::vector<std::unique_ptr<laya::Safetensors>> opened;
    std::map<std::string, TensorRef> tensors;
    uint64_t checkpoint_bytes = 0;   // engine#3857: what --quant auto sizes its decision against
    for (const auto& file : safetensors_files(dir)) {
        auto st = std::make_unique<laya::Safetensors>();
        const std::string path = file;
        std::error_code size_ec;
        const std::uintmax_t bytes = fs::file_size(path, size_ec);
        if (size_ec) throw std::runtime_error("cannot measure " + path + ": " + size_ec.message());
        checkpoint_bytes += bytes;
        if (!st->open(path)) throw std::runtime_error("cannot read " + path + ": " + st->error());
        for (const auto& name : st->names()) {
            tensors[name] = TensorRef{st->raw(name), tensors.count(name) ? tensors[name].dtype : std::string()};
        }
        opened.push_back(std::move(st));
    }
    for (auto& [name, ref] : tensors) ref.dtype = ref.t->dtype;

    Tokenizer tok;
    load_tokenizer(dir, cfg, tok, arch->arch, opts.pre);

    const std::string name = opts.name.empty() ? dir.filename().string() : opts.name;
    const std::string dtype = opts.dtype.empty() ? "bf16" : opts.dtype;
    std::string quant = opts.quant.empty() ? "none" : opts.quant;
    if (quant == "auto") {
        // The exact plan's size at the requested dtype: --dtype f32 doubles the checkpoint's bytes, and a packed
        // int4 checkpoint expands further, so this is a floor and the preflight below still has the last word.
        const uint64_t exact_bytes = checkpoint_bytes * (dtype == "f32" ? 2u : 1u);
        quant = quant_auto(exact_bytes, space_available(opts.out));
    }
    if (quant != "none" && quant != "q8_0" && quant != "q4_1" && quant != "mxfp4")
        throw std::runtime_error("--quant " + quant + " is not written yet (none, auto, q8_0, q4_1 and mxfp4 are; "
                                "engine#3858)");

    // engine#3858: a quantised checkpoint stores a weight plus the tensors that decode it
    // (`…weight_scale`, `…input_scale`, and for int4 a zero point). Those have no GGUF name of
    // their own -- they are folded into the weight -- so they are collected here, before the
    // map walk, and a scale whose weight is missing refuses by name instead of being dropped.
    auto ends_with = [](const std::string& s, const char* t) {
        const size_t n = std::strlen(t);
        return s.size() > n && s.compare(s.size() - n, n, t) == 0;
    };
    // Per-activation quantisation: nothing a static weight decode needs; the reference
    // converter drops these too.
    std::set<std::string> consumed;
    std::map<std::string, const laya::Tensor*> scale_of;

    // engine#3858 slice 2: the packed-int4 record per Linear, and the family the checkpoint declares.
    struct QuantRef {
        const laya::Tensor* qweight = nullptr;
        const laya::Tensor* qzeros = nullptr;
        const laya::Tensor* scales = nullptr;
        const laya::Tensor* g_idx = nullptr;
        const laya::Tensor* shape_t = nullptr;  // compressed-tensors `weight_shape` (engine#3858 slice 3)
        std::string family;
        bool quark_names = false;  // Quark's `weight`/`weight_scale`/`weight_zero_point` int4 (slice 7)
    };
    std::map<std::string, QuantRef> quant_of;
    // engine#3858 slice 4: MXFP4 weight name -> its E8M0 scale tensor.
    std::map<std::string, const laya::Tensor*> mxfp4_of;
    // engine#3858 slice 6: an I8 weight's scalar zero point, keyed by the checkpoint's weight name.
    std::map<std::string, const laya::Tensor*> zp_of;
    const auto layout = hf::resolve_gptq(dir, cfg);
    const bool gptq_v2 = layout == hf::GptqLayout::v2;
    std::string quant_method = layout == hf::GptqLayout::none ? "" : "gptq";
    // engine#3858 slice 4 review: an MXFP4 weight is detected by SHAPE -- a U8 weight beside a U8 scale of
    // [out, in/32] -- and a packed int4 with the same block width has exactly that shape, so the shape alone
    // cannot tell them apart. A Quark export declares what it quantised to (quantization_config
    // .global_quant_config.weight.dtype, "fp4", and .group_size, 32), which is the evidence the shape
    // detection is missing: hold the detection to it rather than repacking an int4 as E2M1 in silence.
    std::string declared_w_dtype;
    long long declared_w_group = -1;
    // engine#3858 slice 3: compressed-tensors declares its plan in `quantization_config.format` and
    // `config_groups.<name>.weights` ({num_bits, group_size, symmetric, type, strategy, actorder})
    // rather than Quark's `global_quant_config`. Read both; a checkpoint that carries neither is not
    // one of these families and the packed-int4 path below refuses it by name.
    std::string ct_format, ct_strategy, ct_type;
    long long ct_bits = -1, ct_group = -1;
    bool ct_symmetric = false, ct_known = false, ct_actorder = false;
    if (cfg.contains("quantization_config") && cfg["quantization_config"].is_object()) {
        const auto& qc = cfg["quantization_config"];
        if (qc.contains("quant_method") && qc["quant_method"].is_string())
            quant_method = qc["quant_method"].get<std::string>();
        if (qc.contains("global_quant_config") && qc["global_quant_config"].is_object()) {
            const auto& gq = qc["global_quant_config"];
            if (gq.contains("weight") && gq["weight"].is_object()) {
                const auto& wq = gq["weight"];
                if (wq.contains("dtype") && wq["dtype"].is_string()) {
                    declared_w_dtype = wq["dtype"].get<std::string>();
                    for (char& ch : declared_w_dtype)
                        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                }
                if (wq.contains("group_size") && wq["group_size"].is_number_integer())
                    declared_w_group = wq["group_size"].get<long long>();
            }
        }
        if (qc.contains("format") && qc["format"].is_string()) {
            ct_format = qc["format"].get<std::string>();
            for (char& ch : ct_format)
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        if (qc.contains("config_groups") && qc["config_groups"].is_object() && !qc["config_groups"].empty()) {
            // One group in every export seen, so the first one decides and the loop breaks. If a future
            // export splits its groups BY LAYER (group_0, group_1, ...), this read still describes every
            // tensor with group_0 -- and the intended safety net is the per-tensor shape cross-check below
            // (ct_group against the scale tensor's own `groups`, and `weight_scale` against
            // [out, in/group]), which refuses rather than mis-grouping. Do not delete those checks as
            // redundant: with this loop they are the only thing standing between a per-layer export and a
            // silently wrong group size.
            for (auto it = qc["config_groups"].begin(); it != qc["config_groups"].end(); ++it) {
                const auto& g = it.value();
                if (!g.is_object() || !g.contains("weights") || !g["weights"].is_object()) continue;
                const auto& wq = g["weights"];
                ct_known = true;
                if (wq.contains("num_bits") && wq["num_bits"].is_number_integer())
                    ct_bits = wq["num_bits"].get<long long>();
                if (wq.contains("group_size") && wq["group_size"].is_number_integer())
                    ct_group = wq["group_size"].get<long long>();
                if (wq.contains("symmetric") && wq["symmetric"].is_boolean())
                    ct_symmetric = wq["symmetric"].get<bool>();
                if (wq.contains("strategy") && wq["strategy"].is_string())
                    ct_strategy = wq["strategy"].get<std::string>();
                if (wq.contains("type") && wq["type"].is_string())
                    ct_type = wq["type"].get<std::string>();
                if (wq.contains("actorder") && !wq["actorder"].is_null())
                    ct_actorder = true;
                break;
            }
        }
    }
    for (const auto& [n, ref] : tensors) {
        if (ends_with(n, "_input_scale") || ends_with(n, "_input_zero_point") || ends_with(n, ".input_scale")) {
            consumed.insert(n);
            continue;
        }
        // engine#3858 slice 9: Quark's hadamard MXFP4 export ships `*.input_rotation` I8 matrices beside the
        // quantised weights -- the Hadamard rotation its quantiser applied to the input activations before
        // quantising. A GGUF file has no op to re-apply it, so dropping these tensors would produce a model
        // that loads and runs but computes different numbers. Named refusal instead of "no GGUF name".
        if (ends_with(n, ".input_rotation")) {
            uint64_t nrot = 0, rot_bytes = 0;
            for (const auto& [nn, rr] : tensors) {
                if (ends_with(nn, ".input_rotation")) { ++nrot; rot_bytes += rr.t->bytes; }
            }
            throw std::runtime_error(n + ": this export carries " + std::to_string(nrot) +
                                     " input_rotation matrices (" + std::to_string(rot_bytes / 1024) + " KiB): "
                                     "its weights were quantised AFTER a Hadamard rotation of the input "
                                     "activations, so a runtime has to rotate each activation block before the "
                                     "quantised matmuls. Measured on the published checkpoint, every one of "
                                     "those matrices is the unnormalised Sylvester-Walsh-Hadamard H64 (entries "
                                     "-1/+1, M M^T = 64 I) -- the family this engine folds under "
                                     "prism.hadamard.* (third_party/llama.cpp/src/llama-hadamard.h) -- but this "
                                     "converter does not emit those keys yet, so converting would silently drop "
                                     "the rotation and give a model that runs and computes different numbers. "
                                     "Refused rather than mis-decoded (engine#3858); folding the rotation into "
                                     "the GGUF is the follow-up. Convert a non-rotated export meanwhile.");
        }

        // engine#3858 slice 7: Quark's `real_quantized` int4/uint4 export writes the SAME layout autoawq
        // writes, under its own names: a plain `weight` that is I32 [in, out/8] (packed!), `weight_scale`
        // [groups, out], and `weight_zero_point` [groups, out/8]. Its default `pack_method: reorder` is not
        // a preshuffle: Pack_4_bits.pack applies order_map [0,2,4,6,1,3,5,7] within each group of eight
        // along the packed axis -- nibble i holds logical element order_map[i] -- which is exactly the
        // even/odd interleave this file already decodes for `awq`. So the family is "awq": only the names
        // (and the zero point being the real unsigned zero, not GPTQ's z+1) are new.
        if (quant_method == "quark" &&
            (ends_with(n, ".weight") || ends_with(n, ".weight_scale") || ends_with(n, ".weight_zero_point"))) {
            std::string base = n;
            int slot = 0;   // 0 weight, 1 scale, 2 zero point
            if (ends_with(n, ".weight_zero_point")) { base = n.substr(0, n.size() - 18); slot = 2; }
            else if (ends_with(n, ".weight_scale")) { base = n.substr(0, n.size() - 13); slot = 1; }
            else { base = n.substr(0, n.size() - 7); }
            const auto wit = tensors.find(base + ".weight");
            const bool packed = wit != tensors.end() && wit->second.t->dtype == "I32" &&
                                wit->second.t->shape.size() == 2;
            if (packed) {
                QuantRef& q = quant_of[base + ".weight"];
                q.family = "awq";
                q.quark_names = true;
                if (slot == 0) q.qweight = ref.t;                      // I32 [in, out/8]
                else if (slot == 1) q.scales = ref.t;                  // F16/BF16 [groups, out]
                else q.qzeros = ref.t;                                 // I32 [groups, out/8]
                consumed.insert(n);
                continue;
            }
        }
        // engine#3858 slice 2: a 4-bit weight-only Linear (AWQ, GPTQ) is stored as a packed
        // `qweight` beside `scales` and `qzeros` instead of a `weight`. The GGUF name belongs to
        // the dequantised weight, so the record is keyed by that weight's name.
        // engine#3858 slice 3: compressed-tensors pack-quantized. `weight_packed` I32 [out, in/8] beside
        // `weight_scale` [out, in/group], an optional `weight_zero_point` packed along its own first dim,
        // and `weight_shape` I64 [2] carrying the original 2-D shape. Matched before the generic `_scale`
        // rule below, which would go looking for a tensor named exactly `<base>.weight` that a packed
        // export does not have -- and before the `_zero_point` refusal, which is the W4A16 case this is.
        if (quant_method == "compressed-tensors" &&
            (ends_with(n, ".weight_packed") || ends_with(n, ".weight_zero_point") ||
             ends_with(n, ".weight_scale") || ends_with(n, ".weight_shape"))) {
            const std::string suffix = ends_with(n, ".weight_packed")        ? ".weight_packed"
                                       : ends_with(n, ".weight_zero_point") ? ".weight_zero_point"
                                       : ends_with(n, ".weight_scale")      ? ".weight_scale"
                                                                            : ".weight_shape";
            std::string base = n.substr(0, n.size() - suffix.size());
            if (!ends_with(base, ".weight")) base += ".weight";
            QuantRef& q = quant_of[base];
            q.family = quant_method == "compressed-tensors" ? "ct" : quant_method;
            if (suffix == ".weight_packed") q.qweight = ref.t;
            else if (suffix == ".weight_zero_point") q.qzeros = ref.t;
            else if (suffix == ".weight_scale") q.scales = ref.t;
            else q.shape_t = ref.t;
            consumed.insert(n);
            continue;
        }
        if (ends_with(n, ".qweight") || ends_with(n, ".qzeros") || ends_with(n, ".scales") ||
            ends_with(n, ".g_idx")) {
            const char* suffix = ends_with(n, ".qweight") ? ".qweight"
                                 : ends_with(n, ".qzeros") ? ".qzeros"
                                 : ends_with(n, ".scales") ? ".scales" : ".g_idx";
            std::string base = n.substr(0, n.size() - std::strlen(suffix));
            if (!ends_with(base, ".weight")) base += ".weight";   // "x.qweight" -> "x.weight", not "x.weight.weight"
            QuantRef& q = quant_of[base];
            q.family = quant_method;
            if (std::strcmp(suffix, ".qweight") == 0) q.qweight = ref.t;
            else if (std::strcmp(suffix, ".qzeros") == 0) q.qzeros = ref.t;
            else if (std::strcmp(suffix, ".scales") == 0) q.scales = ref.t;
            else q.g_idx = ref.t;
            consumed.insert(n);
            continue;
        }
        if (ends_with(n, "_zero_point")) {
            // engine#3858 slice 6: Quark's int8 export carries a SCALAR `weight_zero_point` beside an I8
            // weight (x = (q - zp) * s, zp one byte). That is not the packed int4 zero point, so it is
            // collected here; a zero point with any other shape stays refused, as before.
            const std::string base = n.substr(0, n.size() - std::strlen("_zero_point"));
            const auto bit = tensors.find(base);
            uint64_t zn = 1;
            for (int64_t d : ref.t->shape) zn *= static_cast<uint64_t>(d);
            if (bit != tensors.end() && bit->second.t->dtype == "I8" && zn == 1) {
                zp_of[base] = ref.t;
                consumed.insert(n);
                continue;
            }
            throw std::runtime_error("checkpoint tensor " + n +
                                     " is a compressed-tensors W4A16 zero point; this build decodes AWQ/GPTQ"
                                     " int4 only (engine#3858 slice 2, W4A16 is slice 3)");
        }
        if (ends_with(n, "_scale")) {
            // engine#3858 slice 4: Quark's MXFP4 stores the weight itself as U8 (two E2M1 codes per
            // byte along the input) with a U8 E8M0 weight_scale per 32 inputs. A U8 weight pair is
            // that format and nothing else this converter knows, so the dtype decides, not the name.
            const std::string base = n.substr(0, n.size() - 6);
            const auto bit = tensors.find(base);
            if (bit != tensors.end() && bit->second.t->dtype == "U8" && ref.t->dtype == "U8") {
                mxfp4_of[base] = ref.t;
                consumed.insert(n);
                continue;
            }
            const auto it = tensors.find(base);
            if (it == tensors.end())
                throw std::runtime_error("checkpoint tensor " + n + " is a scale whose weight " + base +
                                         " is not in the checkpoint");
            scale_of[base] = ref.t;
            consumed.insert(n);
        }
    }
    // Element read: the scale tensors are F16/F32 in every checkpoint seen, and a scale is
    // read one value at a time, so one small helper covers both.
    auto read_f32 = [](const laya::Tensor* t, uint64_t i) -> float {
        if (t->dtype == "F32") {
            float v;
            std::memcpy(&v, t->data + i * 4, 4);
            return v;
        }
        if (t->dtype == "F16") {
            uint16_t h;
            std::memcpy(&h, t->data + i * 2, 2);
            return f16_to_f32(h);
        }
        if (t->dtype == "BF16") {
            uint16_t h;
            std::memcpy(&h, t->data + i * 2, 2);
            return bf16_to_f32(h);
        }
        throw std::runtime_error("a scale tensor has dtype " + t->dtype + " (F16, BF16 and F32 decode)");
    };

    // Plan every tensor before writing anything, so a refusal leaves no half file.
    struct Planned {
        std::string gguf_name;
        std::vector<uint64_t> dims_rev;
        const laya::Tensor* t = nullptr;
        std::string in_dtype, out_dtype;
        const laya::Tensor* scale = nullptr;  // null when the weight carries no scale
        uint64_t scale_n = 0;                 // 1 per tensor, or one per row
        const QuantRef* qr = nullptr;         // set for a packed-int4 weight (engine#3858 slice 2)
        float zp = 0.0f;                      // I8's scalar zero point, applied inside decode (slice 6)
        uint64_t skip_bytes = 0;              // leading rows dropped from the source (OPT's padded positions)
        bool act_order = false;               // g_idx is not the identity, so group = g_idx[i] (slice 8)
        std::vector<char> owned;  // stacked expert bytes; when empty, `t` is the source
        // engine#3857 slice 14: a stacked MXFP4 expert split (gate/up) has to materialise the SCALE stream as
        // well as the codes, because both are interleaved on the same axis in the checkpoint. When empty,
        // `scale` is the source.
        std::vector<char> owned_scale;
        bool permute_qk = false;
        bool transpose = false;   // gpt2's Conv1D: re-lay [in, out] as [out, in] (dims swapped at plan time)
    };
    std::vector<Planned> planned;
    bool result_tensors_adjusted = false;   // a plan dropped source rows (OPT positions)
    std::map<std::pair<int64_t, std::string>, std::vector<std::pair<int64_t, const TensorRef*>>> experts;
    std::set<int64_t> router_blocks;
    std::map<int64_t, unsigned> map_exps;  // bit per projection that the map already stacked: 1 gate, 2 up, 4 down
    // engine#3857 slice 14: an MXFP4 stacked expert arrives as two tensors (`*_blocks`, then `*_scales`), so
    // the first is held here until its pair shows up.
    std::map<std::string, const TensorRef*> pending_mxfp4;
    // element count of a ggml-order shape
    const auto elems = [](const std::vector<uint64_t>& d) {
        uint64_t n = 1;
        for (uint64_t v : d) n *= v;
        return n;
    };
    size_t ignored = 0;
    // engine#3857 slice 11: the NextN/MTP block, counted so the conversion line can say how many tensors were
    // dropped on purpose instead of leaving "some tensors were skipped" to be taken on faith.
    size_t dropped_mtp = 0;
    // engine#3857: the vision tower of a ConditionalGeneration wrapper, counted like the MTP block above so the
    // conversion line can say what was left out instead of leaving it to be inferred from the tensor count.
    size_t dropped_vision = 0;
    for (const auto& [name_, ref] : tensors) {
        if (traits.drop_vision && is_vision_tower_tensor(name_)) {
            ++dropped_vision;
            continue;
        }
        if (consumed.count(name_)) {
            ++ignored;  // folded into its weight, or an activation scale nothing static needs
            continue;
        }
        const SplitName split = split_name(name_);
        // engine#3857 slice 11: GLM-4.6 writes its draft head as layers `num_hidden_layers` and up (93 blocks on
        // a 92-layer card). Neither tensor table names those blocks, so without this rule the converter refuses
        // the whole checkpoint; the reference drops them unless it was asked for the draft head
        // (conversion/glm.py filter_tensors: `is_mtp and cls.no_mtp`). Dropping is only correct while the header
        // says block_count = num_hidden_layers, which it does, and no `nextn_predict_layers` key is written.
        //
        // The index is the one after ".layers.", NOT split_name's `block`: for a per-expert name
        // (`…layers.<L>.mlp.experts.<E>.down_proj.weight`) split_name's block is the EXPERT index, and dropping
        // on that ate experts whose index was >= num_hidden_layers -- measured on the fixture (2 experts, 1
        // layer: expert 1 vanished) and it would have taken experts 92..159 of all 160 on the real card.
        if (traits.drop_mtp && layer_index_of(name_) >= c.n_layer) {
            ++dropped_mtp;
            continue;
        }
        // engine#3857 slice 12: Deepseek's MLA keeps K and V FUSED in `kv_b_proj` -- [n_kv*(v + qk_nope),
        // kv_lora] -- while llama.cpp wants them apart, with k transposed (conversion/deepseek.py:424-443:
        // `kv_b.view(n_kv, v + qk_nope, -1)`, split on that axis, `k_b.transpose(1, 2)`). One source tensor
        // becomes two, both byte copies in the checkpoint's own type, so no value changes; the names still
        // come from the fork's map (`…k_b_proj` -> blk.N.attn_k_b, `…v_b_proj` -> blk.N.attn_v_b).
        if (traits.split_kv_b && ends_with(name_, ".self_attn.kv_b_proj.weight")) {
            const laya::Tensor* t = ref.t;
            const uint64_t nkv = static_cast<uint64_t>(c.n_kv_ckpt);
            const uint64_t per = static_cast<uint64_t>(c.v_head + c.qk_nope);
            if (nkv == 0)
                throw std::runtime_error(name_ + ": MLA splits kv_b_proj over the checkpoint's KV heads, and "
                                         "config.json states no num_key_value_heads");
            if (t->shape.size() != 2 || static_cast<uint64_t>(t->shape[0]) != nkv * per)
                throw std::runtime_error(name_ + ": MLA's kv_b_proj is [n_kv*(v_head+qk_nope), kv_lora] = [" +
                                         std::to_string(nkv * per) + ", " + std::to_string(c.kv_lora) +
                                         "] on config.json, but the tensor is [" +
                                         std::to_string(t->shape.size() == 2 ? t->shape[0] : -1) + ", " +
                                         std::to_string(t->shape.size() == 2 ? t->shape[1] : -1) + "]");
            const uint64_t in = static_cast<uint64_t>(t->shape[1]);
            if (in != static_cast<uint64_t>(c.kv_lora))
                throw std::runtime_error(name_ + ": kv_b_proj's second dim is " + std::to_string(in) +
                                         " but config.json says kv_lora_rank " + std::to_string(c.kv_lora));
            const std::string in_dt = canonical_dtype(ref.dtype);
            const uint64_t elem = element_size(in_dt);
            std::vector<char> kb(static_cast<size_t>(nkv * in * static_cast<uint64_t>(c.qk_nope) * elem));
            std::vector<char> vb(static_cast<size_t>(nkv * static_cast<uint64_t>(c.v_head) * in * elem));
            const char* s = reinterpret_cast<const char*>(t->data);
            // k: (h, d, i) with the head's non-rope dim innermost, after the reference's transpose(1, 2)
            for (uint64_t h = 0; h < nkv; ++h)
                for (uint64_t d = 0; d < static_cast<uint64_t>(c.qk_nope); ++d)
                    for (uint64_t i = 0; i < in; ++i)
                        std::memcpy(kb.data() + ((h * in + i) * static_cast<uint64_t>(c.qk_nope) + d) * elem,
                                    s + ((h * per + d) * in + i) * elem, elem);
            // v: (h, v, i), untouched
            for (uint64_t h = 0; h < nkv; ++h)
                for (uint64_t v = 0; v < static_cast<uint64_t>(c.v_head); ++v)
                    for (uint64_t i = 0; i < in; ++i)
                        std::memcpy(vb.data() + ((h * static_cast<uint64_t>(c.v_head) + v) * in + i) * elem,
                                    s + ((h * per + static_cast<uint64_t>(c.qk_nope) + v) * in + i) * elem, elem);
            const std::string hfb = "model.layers." + std::to_string(split.block) + ".self_attn.";
            const std::string kb_name = gguf_name_for(arch->arch, hfb + "k_b_proj.weight");
            const std::string vb_name = gguf_name_for(arch->arch, hfb + "v_b_proj.weight");
            if (kb_name.empty() || vb_name.empty())
                throw std::runtime_error(std::string("the ") + arch->arch + " map has no name for the split K/V of " + name_);
            std::string sd = dtype == "same" ? in_dt : canonical_dtype(dtype);
            if (quant == "q8_0") sd = "Q8_0";
            for (const auto& [nm, dims, buf] :
                 std::vector<std::tuple<std::string, std::vector<uint64_t>, const std::vector<char>*>>{
                     {kb_name, {static_cast<uint64_t>(c.qk_nope), in, nkv}, &kb},
                     {vb_name, {in, static_cast<uint64_t>(c.v_head), nkv}, &vb}}) {
                if (sd == "Q8_0" && dims[0] % kQ8_0Block != 0)
                    throw std::runtime_error(nm + " would need a Q8_0 row length that is a multiple of 32, and its "
                                             "first dim is " + std::to_string(dims[0]) +
                                             "; convert MLA with --dtype f16/bf16/f32 instead");
                Planned p;
                p.gguf_name = nm;
                p.dims_rev = dims;
                p.t = nullptr;  // the bytes are ours
                p.in_dtype = in_dt;
                p.out_dtype = sd;
                p.owned = *buf;
                planned.push_back(std::move(p));
            }
            continue;
        }
        if (traits.mask_buffers &&
            (ends_with(name_, ".attn.bias") || ends_with(name_, ".attn.masked_bias"))) {
            ++ignored;  // gpt2's 1x1x1024x1024 causal mask (conversion/gpt2.py:31 drops it too)
            continue;
        }
        if (split.base == "model.rotary_emb.inv_freq" || split.base == "model.layers.{bid}.self_attn.rotary_emb.inv_freq") {
            ++ignored;  // derived from rope_theta at load, as the reference converter also drops it
            continue;
        }
        if (const ExpertTensor et = expert_tensor(name_); et.block >= 0) {
            experts[{et.block, et.proj}].push_back({et.index, &ref});
            continue;
        }
        // engine#3857 slice 14: gpt-oss stores its experts STACKED and fuses gate+up, so three names per
        // layer have to be transformed before the map can be asked -- and one of them (`down_proj`) IS in the
        // map, which is worse: it maps without the transpose and would write the wrong dims. The recipe is
        // conversion/gpt_oss.py:93-123, measured against a real checkpoint's tensor list:
        //   mlp.experts.gate_up_proj       [E, hidden, 2ff] -> transpose(-1,-2) -> [E, 2ff, hidden],
        //                                  then [:, ::2, :] = gate and [:, 1::2, :] = up
        //   mlp.experts.gate_up_proj_bias  [E, 2ff]         -> [..., ::2] / [..., 1::2], NO transpose
        //   mlp.experts.down_proj          [E, ff, hidden]  -> transpose(-1,-2) -> [E, hidden, ff]
        //   mlp.experts.down_proj_bias     [E, hidden]      -> renamed only
        // The transpose comes BEFORE the split for the weights, not after: splitting the last axis of
        // [E, hidden, 2ff] and then reversing would give (ff, hidden, E), while ffn_gate_exps/ffn_up_exps read
        // dims[0] as the INPUT feature -> (hidden, ff, E). down_exps is the mirror image: dims[0] is the ff axis.
        // engine#3857 slice 14, the MXFP4 half: the PUBLISHED gpt-oss checkpoints do not carry exact-dtype
        // experts at all -- they carry `*_blocks` (uint8, [E, n, m/32, 16]) and `*_scales` (uint8,
        // [E, n, m/32]), one E8M0 scale per 32 values, and the reference repacks them straight into ggml
        // MXFP4 (conversion/gpt_oss.py:49-82). Its `transform_nibble_layout` is byte-identical to this
        // converter's own writer transform (measured on random blocks in both directions), so the codes go
        // through the existing MXFP4 path untouched: what is needed here is pairing the two tensors and, for
        // the fused gate/up, splitting BOTH streams on the same axis.
        if (traits.stack_split) {
            const std::string ex = "model.layers.{bid}.mlp.experts.";
            const bool gu_blocks = split.base == ex + "gate_up_proj_blocks";
            const bool gu_scales = split.base == ex + "gate_up_proj_scales";
            const bool dn_blocks = split.base == ex + "down_proj_blocks";
            const bool dn_scales = split.base == ex + "down_proj_scales";
            if (gu_blocks || dn_blocks) {
                pending_mxfp4[split.base] = &ref;
                continue;
            }
            if (gu_scales || dn_scales) {
                // "…down_proj_scales" -> "…down_proj", and the stash is keyed by "…down_proj_blocks"
                const std::string stem = split.base.substr(0, split.base.size() - 7);
                const std::string base = stem;
                const auto pit = pending_mxfp4.find(stem + "_blocks");
                if (pit == pending_mxfp4.end())
                    throw std::runtime_error(name_ + ": the scales arrive before their *_blocks in this "
                                                       "checkpoint; the repack needs both halves of every block");
                const TensorRef& bref = *pit->second;
                const auto& bs = bref.t->shape;
                const auto& ss = ref.t->shape;
                if (bs.size() != 4 || ss.size() != 3 || bs[3] != 16)
                    throw std::runtime_error(name_ + ": a stacked MXFP4 expert must be blocks [E, n, groups, 16] "
                                                       "and scales [E, n, groups]");
                const uint64_t ne = static_cast<uint64_t>(bs[0]);
                const uint64_t rows = static_cast<uint64_t>(bs[1]);
                const uint64_t groups = static_cast<uint64_t>(bs[2]);
                if (static_cast<uint64_t>(ss[0]) != ne || static_cast<uint64_t>(ss[1]) != rows ||
                    static_cast<uint64_t>(ss[2]) != groups)
                    throw std::runtime_error(name_ + ": its scales are " + std::to_string(ss[0]) + "x" +
                                             std::to_string(ss[1]) + "x" + std::to_string(ss[2]) +
                                             " but the blocks are " + std::to_string(ne) + "x" +
                                             std::to_string(rows) + "x" + std::to_string(groups));
                const uint64_t m = groups * kMxfp4Block;
                const uint8_t* bd = bref.t->data;
                const uint8_t* sd = ref.t->data;
                const uint64_t row_codes = groups * 16;   // m/2 bytes
                const uint64_t row_scales = groups;
                const auto emit_mx = [&](const char* tensor, uint64_t n_out, std::vector<char> codes,
                                         std::vector<char> scales, unsigned bit) {
                    Planned p;
                    p.gguf_name = expand(std::string("blk.{bid}.") + tensor, split.block);
                    p.dims_rev = {m, n_out, ne};
                    p.t = bref.t;
                    p.in_dtype = "U8";
                    p.out_dtype = "MXFP4";
                    p.scale = ref.t;
                    p.owned = std::move(codes);
                    p.owned_scale = std::move(scales);
                    planned.push_back(std::move(p));
                    map_exps[split.block] |= bit;
                };
                if (!base.empty() && base == ex + "down_proj") {
                    std::vector<char> codes(bd, bd + ne * rows * row_codes);
                    std::vector<char> scales(sd, sd + ne * rows * row_scales);
                    emit_mx("ffn_down_exps.weight", rows, std::move(codes), std::move(scales), 4u);
                } else {
                    // gate/up are interleaved on dim 1 of the STACKED tensor: even rows are gate, odd are up
                    if (rows % 2 != 0)
                        throw std::runtime_error(name_ + ": the fused gate_up axis is not even, so it cannot be "
                                                           "split into gate and up");
                    const uint64_t ff = rows / 2;
                    std::vector<char> gcode(ne * ff * row_codes), ucode(ne * ff * row_codes);
                    std::vector<char> gscale(ne * ff * row_scales), uscale(ne * ff * row_scales);
                    for (uint64_t e = 0; e < ne; ++e)
                        for (uint64_t f = 0; f < ff; ++f) {
                            const uint64_t src_g = ((e * rows) + 2 * f) * row_codes;
                            const uint64_t src_u = ((e * rows) + 2 * f + 1) * row_codes;
                            const uint64_t dst = (e * ff + f) * row_codes;
                            std::memcpy(gcode.data() + dst, bd + src_g, row_codes);
                            std::memcpy(ucode.data() + dst, bd + src_u, row_codes);
                            const uint64_t sg = ((e * rows) + 2 * f) * row_scales;
                            const uint64_t su = ((e * rows) + 2 * f + 1) * row_scales;
                            const uint64_t ds = (e * ff + f) * row_scales;
                            std::memcpy(gscale.data() + ds, sd + sg, row_scales);
                            std::memcpy(uscale.data() + ds, sd + su, row_scales);
                        }
                    emit_mx("ffn_gate_exps.weight", ff, std::move(gcode), std::move(gscale), 1u);
                    emit_mx("ffn_up_exps.weight", ff, std::move(ucode), std::move(uscale), 2u);
                }
                continue;
            }
        }

        if (traits.stack_split) {
            const std::string ex = "model.layers.{bid}.mlp.experts.";
            const bool is_gu = split.base == ex + "gate_up_proj";
            const bool is_gub = split.base == ex + "gate_up_proj_bias";
            const bool is_dp = split.base == ex + "down_proj";
            const bool is_dpb = split.base == ex + "down_proj_bias";
            if ((is_gu || is_gub || is_dp || is_dpb) && split.suffix.empty()) {
                const uint32_t esz = element_size(ref.dtype);
                const auto& sh = ref.t->shape;
                const bool three_d = is_gu || is_dp;
                if (sh.size() != static_cast<size_t>(three_d ? 3 : 2))
                    throw std::runtime_error(name_ + ": a stacked expert " +
                                             std::string(three_d ? "weight must be 3-D [experts, a, b]"
                                                                 : "bias must be 2-D [experts, n]"));
                const uint64_t ne = static_cast<uint64_t>(sh[0]);
                // the same dtype resolution the ordinary path uses, so a stacked split writes what the rest
                // of the file writes -- minus a quantised target, which these are not (they are re-laid
                // elements, not a repack, so a block quantisation cannot be handed to them)
                std::string od = dtype == "same" ? std::string("BF16") : dtype;
                // --quant outranks --dtype in the ordinary path too (see the `--quant` lines there). Leaving
                // it out here wrote the experts as BF16 while the rest of the file and general.file_type said
                // Q8_0 -- caught by the arm below, which was written to prove the refusal fires.
                if (quant == "q4_1") od = "Q4_1";
                else if (quant == "q8_0") od = "Q8_0";
                if (od == "bf16") od = "BF16";
                else if (od == "f16") od = "F16";
                else if (od == "f32") od = "F32";
                if (od != "F32" && od != "F16" && od != "BF16")
                    throw std::runtime_error(name_ + ": a stacked expert tensor is re-laid element by element, so "
                                                          "--dtype must be f32/f16/bf16 (got " + od + ")");
                const char* base_src = reinterpret_cast<const char*>(ref.t->data);
                const auto elem = [&](uint64_t idx) { return base_src + idx * esz; };
                const auto emit = [&](const char* tensor, std::vector<uint64_t> dims, std::vector<char> bytes,
                                      unsigned bit) {
                    Planned p;
                    p.gguf_name = expand(std::string("blk.{bid}.") + tensor, split.block);
                    p.dims_rev = std::move(dims);
                    p.in_dtype = ref.dtype;
                    p.out_dtype = od;
                    p.owned = std::move(bytes);
                    planned.push_back(std::move(p));
                    map_exps[split.block] |= bit;
                };
                if (is_gu) {
                    const uint64_t hidden = static_cast<uint64_t>(sh[1]);
                    const uint64_t two = static_cast<uint64_t>(sh[2]);  // 2 * ff, gate/up interleaved
                    if (two % 2 != 0) throw std::runtime_error(name_ + ": the fused gate_up axis is not even");
                    const uint64_t ff = two / 2;
                    std::vector<char> gate(ne * ff * hidden * esz), up(ne * ff * hidden * esz);
                    for (uint64_t e = 0; e < ne; ++e)
                        for (uint64_t h = 0; h < hidden; ++h)
                            for (uint64_t f = 0; f < ff; ++f) {
                                const uint64_t src = (e * hidden + h) * two + 2 * f;
                                const uint64_t dst = (e * ff + f) * hidden + h;
                                std::memcpy(gate.data() + dst * esz, elem(src), esz);
                                std::memcpy(up.data() + dst * esz, elem(src + 1), esz);
                            }
                    emit("ffn_gate_exps.weight", {hidden, ff, ne}, std::move(gate), 1u);
                    emit("ffn_up_exps.weight", {hidden, ff, ne}, std::move(up), 2u);
                } else if (is_dp) {
                    const uint64_t ff = static_cast<uint64_t>(sh[1]);
                    const uint64_t hidden = static_cast<uint64_t>(sh[2]);
                    std::vector<char> down(ne * ff * hidden * esz);
                    for (uint64_t e = 0; e < ne; ++e)
                        for (uint64_t f = 0; f < ff; ++f)
                            for (uint64_t h = 0; h < hidden; ++h) {
                                const uint64_t src = (e * ff + f) * hidden + h;
                                const uint64_t dst = (e * hidden + h) * ff + f;
                                std::memcpy(down.data() + dst * esz, elem(src), esz);
                            }
                    emit("ffn_down_exps.weight", {ff, hidden, ne}, std::move(down), 4u);
                } else if (is_gub) {
                    const uint64_t two = static_cast<uint64_t>(sh[1]);
                    if (two % 2 != 0) throw std::runtime_error(name_ + ": the fused gate_up bias axis is not even");
                    const uint64_t ff = two / 2;
                    std::vector<char> gate(ne * ff * esz), up(ne * ff * esz);
                    for (uint64_t e = 0; e < ne; ++e)
                        for (uint64_t f = 0; f < ff; ++f) {
                            std::memcpy(gate.data() + (e * ff + f) * esz, elem(e * two + 2 * f), esz);
                            std::memcpy(up.data() + (e * ff + f) * esz, elem(e * two + 2 * f + 1), esz);
                        }
                    emit("ffn_gate_exps.bias", {ff, ne}, std::move(gate), 1u);
                    emit("ffn_up_exps.bias", {ff, ne}, std::move(up), 2u);
                } else {  // is_dpb: a rename in ggml's order -- nothing moves
                    const uint64_t hidden = static_cast<uint64_t>(sh[1]);
                    std::vector<char> down(ne * hidden * esz);
                    for (uint64_t e = 0; e < ne; ++e)
                        for (uint64_t h = 0; h < hidden; ++h)
                            std::memcpy(down.data() + (e * hidden + h) * esz, elem(e * hidden + h), esz);
                    emit("ffn_down_exps.bias", {hidden, ne}, std::move(down), 4u);
                }
                continue;
            }
        }

        // engine#3857 slice 15: qwen35moe's stacked experts. The reference SPLITS `gate_up_proj` before the
        // map ever sees it (conversion/qwen.py:107-123), and on a different axis from gpt-oss:
        //   mlp.experts.gate_up_proj  [E, 2*ff, n_embd] -> gate [..., :ff, :] and up [..., ff:, :]
        //                                                  CONTIGUOUS halves on dim -2, NO transpose
        //   mlp.experts.down_proj     [E, n_embd, n_ff] -> renamed only
        // ggml then reads the reversal: (n_embd, ff, E) for gate/up and (n_ff, n_embd, E) for down. Reusing
        // gpt-oss's interleaved split here would pair each gate row with an up row -- wrong weights, right
        // shapes, and nothing downstream would notice.
        if (traits.split_gate_up_halves) {
            const std::string ex = "model.layers.{bid}.mlp.experts.";
            const bool gu = split.base == ex + "gate_up_proj";
            const bool dn = split.base == ex + "down_proj";
            if ((gu || dn) && split.suffix.empty()) {
                const auto& sh = ref.t->shape;
                const uint32_t esz = element_size(ref.dtype);
                std::string od = dtype == "same" ? std::string("BF16") : dtype;
                if (od == "bf16") od = "BF16";
                else if (od == "f16") od = "F16";
                else if (od == "f32") od = "F32";
                if (od != "F32" && od != "F16" && od != "BF16")
                    throw std::runtime_error(name_ + ": a stacked expert tensor is re-laid element by element, so "
                                                          "--dtype must be f32/f16/bf16 (got " + od + ")");
                if (sh.size() != 3) throw std::runtime_error(name_ + ": a stacked expert must be 3-D [E, a, b]");
                const uint64_t ne = static_cast<uint64_t>(sh[0]);
                const char* src = reinterpret_cast<const char*>(ref.t->data);
                const auto emit_block = [&](const char* tensor, std::vector<uint64_t> dims, const char* from,
                                            unsigned bit) {
                    Planned p;
                    p.gguf_name = expand(std::string("blk.{bid}.") + tensor, split.block);
                    // size the buffer BEFORE moving `dims` into the plan: reading a moved-from vector gives
                    // an empty shape, so `elems()` returned 1 and every `down` tensor was written 4 bytes long
                    // while the header declared its full size -- the file came out short and gguf-py clipped
                    // the last tensors. A use-after-move that produces a plausible small number, not a crash.
                    const size_t n_bytes = static_cast<size_t>(elems(dims) * esz);
                    p.dims_rev = std::move(dims);
                    p.in_dtype = ref.dtype;
                    p.out_dtype = od;
                    p.owned.assign(from, from + n_bytes);
                    planned.push_back(std::move(p));
                    map_exps[split.block] |= bit;
                };
                if (dn) {
                    // [E, n_embd, n_ff] -- a rename; the reversal is already what ggml wants
                    const uint64_t n_embd = static_cast<uint64_t>(sh[1]);
                    const uint64_t n_ff = static_cast<uint64_t>(sh[2]);
                    emit_block("ffn_down_exps.weight", {n_ff, n_embd, ne}, src, 4u);
                } else {
                    const uint64_t two = static_cast<uint64_t>(sh[1]);
                    const uint64_t n_embd = static_cast<uint64_t>(sh[2]);
                    if (two % 2 != 0)
                        throw std::runtime_error(name_ + ": the fused gate_up axis is not even "
                                                           "(shape[-2] = " + std::to_string(two) + ")");
                    const uint64_t n_ff = two / 2;
                    const uint64_t slab = n_ff * n_embd;   // elements per expert, per half
                    std::vector<char> gate(ne * slab * esz), up(ne * slab * esz);
                    for (uint64_t e = 0; e < ne; ++e) {
                        std::memcpy(gate.data() + e * slab * esz, src + (e * two) * n_embd * esz, slab * esz);
                        std::memcpy(up.data() + e * slab * esz,
                                    src + (e * two + n_ff) * n_embd * esz, slab * esz);
                    }
                    Planned pg;
                    pg.gguf_name = expand("blk.{bid}.ffn_gate_exps.weight", split.block);
                    pg.dims_rev = {n_embd, n_ff, ne};
                    pg.in_dtype = ref.dtype;
                    pg.out_dtype = od;
                    pg.owned = std::move(gate);
                    planned.push_back(std::move(pg));
                    Planned pu;
                    pu.gguf_name = expand("blk.{bid}.ffn_up_exps.weight", split.block);
                    pu.dims_rev = {n_embd, n_ff, ne};
                    pu.in_dtype = ref.dtype;
                    pu.out_dtype = od;
                    pu.owned = std::move(up);
                    planned.push_back(std::move(pu));
                    map_exps[split.block] |= 3u;
                }
                continue;
            }
        }

        const char* gguf_tmpl = nullptr;
        for (size_t i = 0; i < arch->map_len; ++i) {
            if (split.base == arch->map[i].hf) {
                gguf_tmpl = arch->map[i].gguf;
                break;
            }
        }
        if (gguf_tmpl == nullptr) {
            // engine#3857 slice 12 review: name the table AND its provenance. A missing row here is often a
            // build with a different llama.cpp, not a converter defect, and the message has to say so.
            throw std::runtime_error("no GGUF name for checkpoint tensor " + name_ + " (" + arch->arch + " map: " +
                                     std::to_string(arch->map_len) + " rows from llama.cpp " + kHf2GgufMapPin +
                                     "); refusing rather than dropping weights");
        }
        std::string out_name = mapped_name(gguf_tmpl, split);
        if (out_name.find("ffn_gate_inp") != std::string::npos) router_blocks.insert(split.block);
        // a pre-stacked checkpoint (`mlp.experts.gate_proj`) reaches the map, not expert_tensor();
        // one bit per projection, so a partial export is still caught below
        if (out_name.find("_exps") != std::string::npos) {
            unsigned& bits = map_exps[split.block];
            if (out_name.find("ffn_gate_exps") != std::string::npos) bits |= 1u;
            else if (out_name.find("ffn_up_exps") != std::string::npos) bits |= 2u;
            else if (out_name.find("ffn_down_exps") != std::string::npos) bits |= 4u;
        }
        std::vector<uint64_t> dims_rev;
        for (auto it = ref.t->shape.rbegin(); it != ref.t->shape.rend(); ++it) dims_rev.push_back(static_cast<uint64_t>(*it));
        // gpt2: HF's Conv1D keeps a projection as [in_features, out_features] while ggml reads dims[0] as the
        // contiguous input feature, so the four projections are re-laid as [out, in] before anything reads
        // them (conversion/gpt2.py:36 transposes exactly these). `wte`/`wpe` are Embeddings and stay put.
        const bool conv1d = traits.conv1d && split.suffix == ".weight" && dims_rev.size() == 2 && is_conv1d_target(out_name);
        if (conv1d) std::swap(dims_rev[0], dims_rev[1]);
        // The reference converter widens 1-D tensors (norms, biases) to F32 even for --outtype bf16/f16:
        // a per-channel scale is where narrowing costs the most and saves the least.
        const bool narrowable = dims_rev.size() >= 2 && split.suffix != ".bias";
        // dims_rev is ggml's order: dims[0] is the contiguous input feature (the block dim for a quant),
        // dims[1] the output feature. A per-output-channel scale is one value per dims[1].
        uint64_t in_features = dims_rev.empty() ? 1 : dims_rev[0];
        uint64_t out_features = dims_rev.size() < 2 ? 1 : dims_rev[1];

        const laya::Tensor* scale = nullptr;
        uint64_t scale_n = 0;
        // engine#3858 slice 4: a Quark MXFP4 weight. Two codes per byte along the input, one E8M0
        // scale per 32 inputs -- the same block shape ggml MXFP4 uses, so --quant mxfp4 is a repack.
        const auto mit = mxfp4_of.find(name_);
        if (mit != mxfp4_of.end()) {
            const laya::Tensor* sc = mit->second;
            if (traits.mrope && c.lin_k_heads > 0 && c.lin_v_heads > 0 && c.lin_k_heads != c.lin_v_heads &&
                is_linear_v_reorder_target(name_))
                throw std::runtime_error(name_ + ": a PACKED (MXFP4) linear_attn tensor needs the grouped->tiled "
                                         "V-head reorder, and that moves codes AND scales on the 16-column grid "
                                         "(conversion/qwen.py:520-560), which is not ported; refusing rather than "
                                         "writing the checkpoint's own order (engine#3857)");
            // The declaration, when the checkpoint carries one, is checked before the shape: an int4 packed
            // at the same block width is shape-identical to MXFP4, and repacking it as E2M1 would be a silent
            // mis-decode of every value.
            if (!declared_w_dtype.empty() && declared_w_dtype != "fp4" && declared_w_dtype != "mxfp4")
                throw std::runtime_error(name_ + ": the weights are U8 with a U8 scale of [out, in/32] -- MXFP4's "
                                         "shape -- but quantization_config declares weight dtype \"" + declared_w_dtype +
                                         "\"; refusing rather than repacking it as MXFP4 (engine#3858)");
            if (declared_w_group > 0 && declared_w_group != static_cast<long long>(kMxfp4Block))
                throw std::runtime_error(name_ + ": quantization_config declares weight group_size " +
                                         std::to_string(declared_w_group) + " but the file has one E8M0 scale per " +
                                         std::to_string(kMxfp4Block) + " inputs; refusing");
            if (dims_rev.size() != 2 || sc->shape.size() != 2)
                throw std::runtime_error(name_ + ": an MXFP4 weight and its scale must both be 2-D");
            const uint64_t out_n = dims_rev[1];
            const uint64_t in_n = dims_rev[0] * 2;          // two codes per byte
            if (static_cast<uint64_t>(sc->shape[0]) != out_n || static_cast<uint64_t>(sc->shape[1]) != in_n / kMxfp4Block)
                throw std::runtime_error(name_ + ": the weight is " + std::to_string(out_n) + "x" +
                                         std::to_string(in_n) + " (packed) but its scale is not " +
                                         std::to_string(out_n) + "x" + std::to_string(in_n / kMxfp4Block));
            if (in_n % kMxfp4Block != 0)
                throw std::runtime_error(name_ + ": " + std::to_string(in_n) +
                                         " inputs is not a whole number of MXFP4 blocks");
            std::vector<uint64_t> dims_mx{in_n, out_n};
            const std::string mx_dtype = quant == "mxfp4" ? "MXFP4" : (dtype == "same" ? "BF16" : dtype);
            std::string canon = mx_dtype;
            if (canon == "bf16") canon = "BF16";
            if (canon == "f16") canon = "F16";
            if (canon == "f32") canon = "F32";
            planned.push_back(Planned{out_name, dims_mx, ref.t, "U8", canon, sc, 0, nullptr});
            planned.back().permute_qk = arch->permute_qk && needs_qk_permutation(name_);
            continue;
        }
        const auto it = scale_of.find(name_);
        if (it != scale_of.end()) {
            scale = it->second;
            uint64_t sn = 1;
            for (int64_t d : scale->shape) sn *= static_cast<uint64_t>(d);
            if (sn != 1 && sn != out_features)
                throw std::runtime_error("the scale of " + name_ + " has " + std::to_string(sn) +
                                         " values; per-tensor and per-output-channel are the shapes this decodes");
            scale_n = sn;
        }

        if (ref.dtype == "I8" && scale == nullptr)
            throw std::runtime_error(name_ + ": an int8 weight needs its weight_scale beside it; without one "
                                     "the decode would be the raw integer, which is not the stored weight "
                                     "(engine#3858 slice 6)");

        std::string out_dtype = dtype;
        if (quant == "q8_0" && narrowable) {
            out_dtype = "Q8_0";
        } else if (dtype == "same") {
            out_dtype = (ref.dtype == "F8_E4M3" || ref.dtype == "F8_E5M2" || ref.dtype == "I8")
                            ? "BF16" : ref.dtype;
        } else if (!narrowable || out_name.find("position_embd") != std::string::npos) {
            // llama.cpp keeps the position embedding in F32 at every --outtype (conversion/base.py: a POS_EMBD
            // tensor is not narrowed), so a file that narrowed it would score differently for no gain.
            out_dtype = "F32";
        }
        if (out_dtype == "f32") out_dtype = "F32";
        if (out_dtype == "f16") out_dtype = "F16";
        if (out_dtype == "bf16") out_dtype = "BF16";
        if (out_dtype != "F32" && out_dtype != "F16" && out_dtype != "BF16" && out_dtype != "Q8_0")
            throw std::runtime_error("output dtype " + out_dtype + " is not supported");
        if (out_dtype == "Q8_0" && in_features % kQ8_0Block != 0)
            throw std::runtime_error("Q8_0 blocks are 32 wide and " + name_ + " has " +
                                     std::to_string(in_features) + " input features; refusing rather than padding the weight");
        planned.push_back(Planned{out_name, dims_rev, ref.t, ref.dtype, out_dtype, scale, scale_n, nullptr});
        planned.back().permute_qk = arch->permute_qk && needs_qk_permutation(name_);
        // engine#3857 slice 15: Qwen3.5-MoE's linear-attention V heads. HF stores them GROUPED by K head and
        // ggml broadcasts them TILED, so the linear_attn tensors are permuted here -- same shape, same dtype,
        // different order -- exactly where the reference does it (conversion/qwen.py:618-674). The guard is
        // the reference's own: only when the two head counts differ, and only for `linear_attn.` tensors.
        if (traits.mrope && c.lin_k_heads > 0 && c.lin_v_heads > 0 && c.lin_k_heads != c.lin_v_heads &&
            name_.find("linear_attn.") != std::string::npos) {
            // grouped -> tiled: [n_k, n_v_per_k, hd] -> [n_v_per_k, n_k, hd]; perm[i] is the OLD index that
            // lands at new position i
            const auto order = [&](uint64_t n_v_per_k, uint64_t hd) {
                std::vector<uint64_t> perm;
                perm.reserve(static_cast<size_t>(c.lin_k_heads * n_v_per_k * hd));
                for (uint64_t i = 0; i < n_v_per_k; ++i)
                    for (uint64_t kk = 0; kk < static_cast<uint64_t>(c.lin_k_heads); ++kk)
                        for (uint64_t d = 0; d < hd; ++d)
                            perm.push_back((kk * n_v_per_k + i) * hd + d);
                return perm;
            };
            const uint64_t n_v = static_cast<uint64_t>(c.lin_v_heads);
            const uint64_t n_k = static_cast<uint64_t>(c.lin_k_heads);
            const uint64_t vdim = static_cast<uint64_t>(c.lin_v_dim);
            const uint64_t vperk = n_v / n_k;
            // The permutation exists because HF stores V heads GROUPED by K head and ggml broadcasts them TILED;
            // that only names a whole grid when every K head owns an integer number of V heads. Without this gate a
            // checkpoint with `linear_num_value_heads % linear_num_key_heads != 0` narrowed `order()` to the
            // truncated quotient (`count/hd/n_k`), and `permute_rows` then indexed `perm[r]` for `r` up to `n_v`:
            // past the end of the vector when the head width is 1 (a real out-of-bounds read), and silently reading
            // element indices out of the wrong row otherwise. Both are worse than refusing to convert. The q/k
            // permutation above (`cannot permute q/k without a head count`) refuses in the same shape.
            if (n_v % n_k != 0) {
                throw std::runtime_error("linear_attn has " + std::to_string(n_v) + " value heads, which is not a "
                                         "multiple of its " + std::to_string(n_k) + " key heads, so the grouped->tiled "
                                         "permutation has no whole grid and the V tensors cannot be ordered");
            }
            const uint8_t* sdata = ref.t->data;
            const uint32_t esz2 = element_size(ref.dtype);
            const uint64_t total = dims_rev.empty() ? 0 : [&] {
                uint64_t n = 1;
                for (uint64_t d : dims_rev) n *= d;
                return n;
            }();
            // the row width in the CHECKPOINT's own layout (its contiguous axis), i.e. ggml dims[0] -- and
            // the ROW COUNT is total / row_len. Conflating the two wrote past the buffer for every tensor
            // whose output axis is not its input axis (in_proj_a/b are [n_v, hidden]); it passed only for the
            // square ones. That was a `malloc(): invalid size` at conversion, caught by the first fixture.
            const uint64_t row_len = dims_rev.empty() ? 1 : dims_rev[0];
            const uint64_t n_rows = row_len == 0 ? 0 : total / row_len;
            // The permutation walks the V axis, which is a ROW axis for a 2-D projection, a CHANNEL axis for
            // conv1d ([conv_dim, 1, k], items of width k), and the whole tensor for a 1-D vector (A_log,
            // dt_proj.bias), where `row_len` is the vector's length and `n_rows` is 1. Passing `n_rows` for a
            // 1-D tensor is what made the first version of this divide to zero and segfault; the item view is
            // the one that is the same shape in all three cases.
            const uint64_t item_w = (dims_rev.size() == 1) ? esz2 : row_len * esz2;
            const uint64_t n_items = (dims_rev.size() == 1) ? total : n_rows;
            std::vector<char> perm_bytes;
            const auto permute_rows = [&](uint64_t first, uint64_t count, uint64_t hd) {
                // `count / hd` is n_v, not n_v_per_k. With one K head the two are the same, which is how the
                // first version of this passed: qwen35's real checkpoints have MORE value heads than key
                // heads, and there the first argument has to be n_v / n_k or `order()` builds a permutation
                // for the wrong grid -- it read past the end of the V block (indices 16..23 of a 16-row
                // block) and wrote a row order no checkpoint uses. Caught by giving the fixture K=2,V=4 and
                // comparing elements; a shape check cannot see either failure.
                const std::vector<uint64_t> perm = order(count / hd / static_cast<uint64_t>(c.lin_k_heads), hd);
                // the grid gate above makes this unreachable for a real checkpoint; it is here so a future change to
                // `order()` fails as a message instead of as an out-of-bounds read inside `perm[r]`
                if (perm.size() < count) {
                    throw std::runtime_error("linear_attn permutation covers " + std::to_string(perm.size()) + " of " +
                                             std::to_string(count) + " rows");
                }
                perm_bytes.assign(static_cast<size_t>(total * esz2), 0);
                std::memcpy(perm_bytes.data(), sdata, static_cast<size_t>(total * esz2));
                for (uint64_t r = 0; r < count; ++r)
                    std::memcpy(perm_bytes.data() + (first + r) * item_w,
                                sdata + (first + perm[r]) * item_w, item_w);
            };
            const auto permute_cols = [&](uint64_t hd) {
                const std::vector<uint64_t> perm = order(n_v / n_k, hd);
                if (perm.size() < row_len) {
                    throw std::runtime_error("linear_attn permutation covers " + std::to_string(perm.size()) + " of " +
                                             std::to_string(row_len) + " columns");
                }
                perm_bytes.assign(static_cast<size_t>(total * esz2), 0);
                const uint64_t rows = n_rows;
                for (uint64_t r = 0; r < rows; ++r)
                    for (uint64_t j = 0; j < row_len; ++j)
                        std::memcpy(perm_bytes.data() + (r * row_len + j) * esz2,
                                    sdata + (r * row_len + perm[j]) * esz2, esz2);
            };
            // the seven shapes the reference distinguishes, by tensor name
            if (ends_with(name_, ".linear_attn.in_proj_qkv.weight")) {
                const uint64_t qk = 2 * static_cast<uint64_t>(c.lin_k_heads) * static_cast<uint64_t>(c.lin_k_dim);
                permute_rows(qk, n_rows - qk, vdim);
            } else if (ends_with(name_, ".linear_attn.in_proj_z.weight")) {
                permute_rows(0, n_items, vdim);
            } else if (ends_with(name_, ".linear_attn.in_proj_a.weight") ||
                       ends_with(name_, ".linear_attn.in_proj_b.weight")) {
                permute_rows(0, n_items, 1);
            } else if (ends_with(name_, ".linear_attn.A_log") || ends_with(name_, ".linear_attn.dt_bias")) {
                permute_rows(0, n_items, 1);
            } else if (ends_with(name_, ".linear_attn.dt_proj.weight") ||
                       ends_with(name_, ".linear_attn.dt_proj.bias")) {
                permute_rows(0, n_items, 1);
            } else if (ends_with(name_, ".linear_attn.conv1d.weight")) {
                const uint64_t qk = 2 * static_cast<uint64_t>(c.lin_k_heads) * static_cast<uint64_t>(c.lin_k_dim);
                permute_rows(qk, n_rows - qk, vdim);
            } else if (ends_with(name_, ".linear_attn.out_proj.weight")) {
                permute_cols(vdim);
            }
            if (!perm_bytes.empty()) {
                // The writer's source choice is `permute/transpose ? data : (p.t ? p.t->data : p.owned)`, so
                // an `owned` buffer is only consulted when `t` is null. Leaving `t` set here meant the permuted
                // bytes were built, stored, and then IGNORED -- the file would have held the checkpoint's own
                // order and every arm would have disagreed. Clearing `t` is what makes `owned` the source.
                planned.back().t = nullptr;
                planned.back().owned = std::move(perm_bytes);
            }
        }
        if (ref.dtype == "I8") {
            // engine#3858 slice 6: one scalar zero point per tensor, so it is converted once here and
            // subtracted inside decode. Quark always writes it for int8, but a missing one means 0.
            const auto zit = zp_of.find(name_);
            if (zit != zp_of.end()) {
                const laya::Tensor* z = zit->second;
                if (z->dtype == "I8") {
                    planned.back().zp = static_cast<float>(static_cast<int8_t>(z->data[0]));
                } else if (z->dtype == "F32") {
                    float v; std::memcpy(&v, z->data, 4); planned.back().zp = v;
                } else if (z->dtype == "I32") {
                    int32_t v; std::memcpy(&v, z->data, 4); planned.back().zp = static_cast<float>(v);
                } else {
                    throw std::runtime_error(name_ + ": weight_zero_point has dtype " + z->dtype +
                                             ", and an int8 zero point is I8 or I32");
                }
            }
        }
        // engine#3857 OPT: `model.decoder.embed_positions.weight` carries TWO padding rows (offset = 2)
        // that the reference drops (conversion/opt.py:44 `data_torch[2:]`), so the runtime's 0-based
        // positions line up with the GGUF rows. dims_rev is {hidden, positions}: drop rows, skip bytes.
        if (arch->arch == "opt" && out_name.rfind("position_embd", 0) == 0 && dims_rev.size() == 2 &&
            dims_rev[1] > 2) {
            const uint64_t row_bytes = dims_rev[0] * element_size(ref.dtype);
            planned.back().skip_bytes = 2 * row_bytes;
            planned.back().dims_rev[1] -= 2;
            result_tensors_adjusted = true;
        }
        planned.back().transpose = conv1d;
    }
    // GPT-OSS *_blocks + *_scales bypass Quark's mxfp4_of table. Check the
    // actual plan so a floating-point checkpoint cannot claim packed output.
    const bool writes_mxfp4 = std::any_of(planned.begin(), planned.end(), [](const Planned& p) {
        return p.out_dtype == "MXFP4";
    });
    if (quant == "mxfp4" && !writes_mxfp4)
        throw std::runtime_error("--quant mxfp4 requires packed Quark weights or GPT-OSS expert blocks "
                                 "and scales: this checkpoint is not MXFP4 (engine#3858)");
    if (quant == "q4_1" && quant_of.empty())
        throw std::runtime_error("--quant q4_1 keeps a packed int4 checkpoint's own codes, and this "
                                 "checkpoint has no qweight/scales/weight_packed: it is not AWQ, GPTQ or compressed-tensors "
                                 "(engine#3858)");
    // engine#3858 slice 2: plan each packed-int4 Linear, validating the packing before writing.
    for (const auto& [wname, q] : quant_of) {
        const SplitName split = split_name(wname);
        const char* gguf_tmpl = nullptr;
        for (size_t i = 0; i < arch->map_len; ++i) {
            if (split.base == arch->map[i].hf) {
                gguf_tmpl = arch->map[i].gguf;
                break;
            }
        }
        if (gguf_tmpl == nullptr)
            throw std::runtime_error("no GGUF name for checkpoint tensor " + wname + " (" + arch->arch + " map: " +
                                     std::to_string(arch->map_len) + " rows from llama.cpp " + kHf2GgufMapPin + ")");
        if (traits.mrope && c.lin_k_heads > 0 && c.lin_v_heads > 0 && c.lin_k_heads != c.lin_v_heads &&
            is_linear_v_reorder_target(wname))
            throw std::runtime_error(wname + ": a PACKED linear_attn tensor needs the grouped->tiled V-head "
                                     "reorder, and that moves codes AND scales on the 16-column grid "
                                     "(conversion/qwen.py:520-560), which is not ported; refusing rather than "
                                     "writing the checkpoint's own order (engine#3857)");
        if (q.family.empty())
            throw std::runtime_error("checkpoint has " + wname + " but config.json declares no "
                                     "quantization_config.quant_method, so the packing cannot be known");
        const bool ct = q.family == "ct";
        if (q.family == "compressed-tensors")
            throw std::runtime_error(wname + ": the checkpoint declares compressed-tensors but stores AWQ/GPTQ's "
                                     "tensors (qweight/qzeros/scales, no weight_packed) -- that is its format "
                                     "\"gptq\"; this build decodes format \"pack-quantized\" "
                                     "(engine#3858 slice 3)");
        if (!ct && q.family != "awq" && q.family != "gptq")
            throw std::runtime_error("quantization_config.quant_method is \"" + q.family +
                                     "\"; this build decodes awq, gptq and compressed-tensors (engine#3858 "
                                     "slices 2 and 3)");
        if (ct) {
            // engine#3858 slice 3: a compressed-tensors export declares its plan in config_groups, and a
            // packed weight without that declaration has no group size -- refuse rather than invent one.
            if (!ct_known)
                throw std::runtime_error(wname + ": the checkpoint has packed weights but config.json carries no "
                                         "quantization_config.config_groups.weights, so the group size is not "
                                         "declared (engine#3858 slice 3)");
            if (ct_format != "pack-quantized")
                throw std::runtime_error(wname + ": quantization_config.format is \"" + ct_format +
                                         "\"; this build decodes compressed-tensors' pack-quantized layout "
                                         "(engine#3858 slice 3)");
            if (ct_bits != 4)
                throw std::runtime_error(wname + ": config_groups declares num_bits " + std::to_string(ct_bits) +
                                         "; this build decodes 4-bit packed weights (engine#3858 slice 3)");
            if (!ct_type.empty() && ct_type != "int")
                throw std::runtime_error(wname + ": config_groups declares weight type \"" + ct_type +
                                         "\"; only integer weights are packed int4 (engine#3858 slice 3)");
            if (!ct_strategy.empty() && ct_strategy != "group")
                throw std::runtime_error(wname + ": config_groups declares strategy \"" + ct_strategy +
                                         "\"; a Q4_1 block carries one scale, so only group-wise scales decode "
                                         "(engine#3858 slice 3)");
            if (ct_actorder)
                throw std::runtime_error(wname + ": config_groups sets actorder, which permutes the groups inside a "
                                         "32-wide Q4_1 block; refusing rather than writing a block with one d/m "
                                         "for two groups (engine#3858 slice 3)");
        }
        if (q.quark_names && q.qzeros == nullptr)
            throw std::runtime_error(wname + ": a SYMMETRIC Quark int4 export stores two's complement codes with "
                                     "no weight_zero_point; this build decodes the asymmetric (zero-point) layout "
                                     "only (engine#3858 slice 7)");
        // engine#3858 slice 7 review: `dtype: int4` is SIGNED -- Quark's unpack sign-extends when dtype is int4
        // (`mask = unpacked & 0x08; unpacked[mask] |= 0xF0`) while this path reads every nibble as unsigned and
        // subtracts the zero point, so an int4 checkpoint that carries weight_zero_point would decode 16 too
        // high on every negative code. All nine surveyed repos are uint4, so nothing breaks today -- refusing
        // keeps a future one from producing a plausible, wrong GGUF.
        if (q.quark_names && q.qzeros != nullptr && declared_w_dtype == "int4")
            throw std::runtime_error(wname + ": quantization_config declares weight dtype \"int4\" (two's "
                                     "complement) beside a weight_zero_point; this build decodes Quark's UNSIGNED "
                                     "uint4 layout, and reading signed codes that way is 16 too high on every "
                                     "negative value. Refusing rather than writing a plausible wrong GGUF "
                                     "(engine#3858 slice 7)");
        if (q.qweight == nullptr || q.scales == nullptr || (!ct && q.qzeros == nullptr))
            throw std::runtime_error("the packed weight " + wname + " is missing its " +
                                     (ct ? ".weight_scale" : (q.qweight ? (q.scales ? ".qzeros" : ".scales") : ".qweight")) +
                                     "; refusing rather than writing wrong numbers");
        if (q.qweight->shape.size() != 2 || q.scales->shape.size() != 2 ||
            (q.qzeros != nullptr && q.qzeros->shape.size() != 2))
            throw std::runtime_error(wname + ": the packed weight, its scales and its zero point must be 2-D");
        const uint64_t qw0 = static_cast<uint64_t>(q.qweight->shape[0]);
        const uint64_t qw1 = static_cast<uint64_t>(q.qweight->shape[1]);
        // compressed-tensors packs along the INPUT axis ([out, in/8]); auto-gptq packs along the input
        // axis too but transposed ([in/8, out]); autoawq packs the outputs.
        const uint64_t in    = ct ? qw1 * 8 : (q.family == "awq" ? qw0 : qw0 * 8);
        const uint64_t out_n = ct ? qw0 : (q.family == "awq" ? qw1 * 8 : qw1);
        const uint64_t groups = static_cast<uint64_t>(ct ? q.scales->shape[1] : q.scales->shape[0]);
        const uint64_t scale_out = static_cast<uint64_t>(ct ? q.scales->shape[0] : q.scales->shape[1]);
        if (groups == 0 || in % groups != 0)
            throw std::runtime_error(wname + ": " + std::to_string(in) + " inputs over " +
                                     std::to_string(groups) + " scale columns is not a whole group");
        const uint64_t group = in / groups;
        if (scale_out != out_n)
            throw std::runtime_error(wname + ": its scales cover " + std::to_string(scale_out) +
                                     " outputs but the weight has " + std::to_string(out_n));
        if (ct && ct_group > 0 && static_cast<uint64_t>(ct_group) != group)
            throw std::runtime_error(wname + ": config_groups declares group_size " + std::to_string(ct_group) +
                                     " but the scale tensor gives " + std::to_string(group) +
                                     " inputs per group; refusing rather than trusting either");
        if (q.qzeros != nullptr) {
            if (ct) {
                // engine#3858 slice 10: asymmetric pack-quantized. Measured on
                // cyankiwi/gemma-4-31B-it-AWQ-4bit -- weight [out, in/8], scale [out, groups],
                // weight_zero_point [ceil(out/8), groups] -- and confirmed against the writer:
                // base.py packs the zero point with the same `pack_to_int32`, so both carry the +8
                // offset and the decode is (code - zp) * s. Same orientation as the weight's rows:
                // word (j >> 3) * groups + g, nibble j & 7.
                if (static_cast<uint64_t>(q.qzeros->shape[0]) != (out_n + 7) / 8 ||
                    static_cast<uint64_t>(q.qzeros->shape[1]) != groups)
                    throw std::runtime_error(wname + ": weight_zero_point is " +
                                             std::to_string(q.qzeros->shape[0]) + " x " +
                                             std::to_string(q.qzeros->shape[1]) + " but the packed weight and "
                                             "its scales imply " + std::to_string((out_n + 7) / 8) + " x " +
                                             std::to_string(groups) + " (ceil(out/8) x groups)");
            } else if (out_n % 8 != 0 ||
                       static_cast<uint64_t>(q.qzeros->shape[0]) != groups ||
                       static_cast<uint64_t>(q.qzeros->shape[1]) != out_n / 8) {
                throw std::runtime_error(wname + ": qzeros is not " + std::to_string(groups) + " x " +
                                         std::to_string(out_n / 8) + " (the packed-zero layout is 8 outputs "
                                         "per word, so the output width must be a multiple of 8)");
            }
        } else if (!ct_symmetric) {
            throw std::runtime_error(wname + ": config_groups declares asymmetric weights but the checkpoint has "
                                     "no weight_zero_point, so the zero point would have to be invented "
                                     "(engine#3858 slice 3)");
        }
        if (ct && q.shape_t != nullptr) {
            // weight_shape is the exporter's own record of the pre-pack 2-D shape. In the checkpoints read
            // it is (out, in) -- measured on google/gemma-4-31B-it-qat-w4a16-ct, where down_proj packs to
            // [5376, 2688] and records (5376, 21504) -- but the packed and scale shapes above are what pin
            // the orientation, so a coherent (in, out) record is accepted too rather than refused over
            // element order. A record that is neither is a truncated or wrong one and is refused here.
            if (q.shape_t->shape.size() != 1 || q.shape_t->shape[0] != 2)
                throw std::runtime_error(wname + ": weight_shape is not a 2-element record");
            const int64_t s0 = i64_at(q.shape_t, 0), s1 = i64_at(q.shape_t, 1);
            const bool ok = (s0 == static_cast<int64_t>(out_n) && s1 == static_cast<int64_t>(in)) ||
                            (s0 == static_cast<int64_t>(in) && s1 == static_cast<int64_t>(out_n));
            if (!ok)
                throw std::runtime_error(wname + ": weight_shape is [" + std::to_string(s0) + ", " +
                                         std::to_string(s1) + "] but the packed weight and its scale say the "
                                         "pre-pack shape is [" + std::to_string(out_n) + ", " +
                                         std::to_string(in) + "] (out, in)");
        }
        // engine#3858 slice 8: act-order. GPTQ with desc_act writes `g_idx`, which says which group each
        // INPUT belongs to; the columns themselves are already in model order, so the decode is exact when
        // it reads the scale per column's own group. What such a file cannot be is a Q4_1/Q8_0 weight: a
        // 32-wide block would need one (d, m) for several groups. So the flag is carried and the quantised
        // targets are refused below, by name.
        bool act_order = false;
        if (q.g_idx != nullptr) {
            uint64_t gn = 1;
            for (int64_t d : q.g_idx->shape) gn *= static_cast<uint64_t>(d);
            if (gn != in)
                throw std::runtime_error(wname + ": g_idx holds " + std::to_string(gn) + " entries for " +
                                         std::to_string(in) + " inputs");
            for (uint64_t i = 0; i < in; ++i) {
                const int32_t gv = static_cast<int32_t>(i32_at(q.g_idx, i));
                if (gv < 0 || static_cast<uint64_t>(gv) >= groups)
                    throw std::runtime_error(wname + ": g_idx[" + std::to_string(i) + "] is " + std::to_string(gv) +
                                             " but the scales describe " + std::to_string(groups) + " groups");
                if (static_cast<uint64_t>(gv) != i / group) act_order = true;
            }
        }
        std::string out_name = mapped_name(gguf_tmpl, split);
        std::string out_dtype = dtype == "same" ? std::string("BF16") : dtype;
        if (quant == "q4_1") out_dtype = "Q4_1";
        else if (quant == "q8_0") out_dtype = "Q8_0";
        if (out_dtype == "bf16") out_dtype = "BF16";
        if (out_dtype == "f16") out_dtype = "F16";
        if (out_dtype == "f32") out_dtype = "F32";
        // A Q4_1 block is 32 wide and carries one (d, m); its alignment is required only when the
        // TARGET is Q4_1. The exact F16/BF16/F32 decode reads one group per column and works with a
        // group size that is not a multiple of 32 (e.g. group 16), so it must not be refused here.
        if (out_dtype == "Q4_1" && (in % kQ4_1Block != 0 || group % kQ4_1Block != 0))
            throw std::runtime_error(wname + ": group_size " + std::to_string(group) + " and " +
                                     std::to_string(in) + " inputs must both be multiples of 32 for Q4_1");
        if (act_order && (out_dtype == "Q4_1" || out_dtype == "Q8_0"))
            throw std::runtime_error(wname + ": act-order (g_idx) reorders which group each input reads, not " +
                                     "the column order, so the decode is exact per column -- but a 32-wide " +
                                     out_dtype + " block would need one scale for several groups. Two passes: " +
                                     "`1bit convert-hf ... --dtype bf16` (exact per column), then `llama-quantize` " +
                                     "on that GGUF for the quantised plan you wanted -- this converter has no " +
                                     "one-pass route for act-order (engine#3858 slice 8)");
        std::vector<uint64_t> dims_rev{in, out_n};
        planned.push_back(Planned{out_name, dims_rev, q.qweight, "I32", out_dtype, nullptr, 0, &q});
        planned.back().permute_qk = arch->permute_qk && needs_qk_permutation(wname);
        planned.back().act_order = act_order;
    }
    // one 3-D tensor per projection, experts in index order: {hidden, ff, n_expert} in ggml's order
    for (auto& [key, list] : experts) {
        std::sort(list.begin(), list.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < list.size(); ++i) {
            if (list[i].first != static_cast<int64_t>(i))
                throw std::runtime_error("the experts of blk." + std::to_string(key.first) + "." + key.second +
                                         " are not numbered 0..n-1; stacking them would misroute tokens");
        }
        const TensorRef& first = *list.front().second;
        if (c.n_expert > 0 && static_cast<int64_t>(list.size()) != c.n_expert)
            throw std::runtime_error("blk." + std::to_string(key.first) + "." + key.second + " has " +
                                     std::to_string(list.size()) + " experts on disk but config.json says " +
                                     std::to_string(c.n_expert) + "; the header is what sizes the expert axis");
        for (const auto& e : list) {
            const laya::Tensor* t = e.second->t;
            const std::string dt = canonical_dtype(e.second->dtype);
            if (dt != canonical_dtype(first.dtype) || t->shape != first.t->shape)
                throw std::runtime_error("the experts of blk." + std::to_string(key.first) + "." + key.second +
                                         " disagree in dtype or shape; stacking them would mislead the loader");
            uint64_t numel = 1;
            for (const auto d : t->shape) numel *= d;
            if (t->shape.size() == 2 && element_size(dt) > 0 && t->bytes != numel * element_size(dt))
                throw std::runtime_error("an expert tensor of blk." + std::to_string(key.first) +
                                         " has a shape its bytes do not fill (" + std::to_string(t->bytes) + " bytes)");
        }
        std::vector<uint64_t> dims_rev(first.t->shape.rbegin(), first.t->shape.rend());
        if (dims_rev.size() != 2)
            throw std::runtime_error("an expert tensor of blk." + std::to_string(key.first) + " is not 2-D");
        dims_rev.push_back(static_cast<uint64_t>(list.size()));
        Planned p;
        p.gguf_name = expand("blk.{bid}.ffn_" + key.second + "_exps.weight", key.first);
        p.dims_rev = dims_rev;
        p.in_dtype = canonical_dtype(first.dtype);
        p.out_dtype = dtype == "same" ? p.in_dtype : canonical_dtype(dtype);
        for (const auto& e : list) p.owned.insert(p.owned.end(), e.second->t->data, e.second->t->data + e.second->t->bytes);
        planned.push_back(std::move(p));
    }

    if (c.n_expert > 0) {
        for (const int64_t b : router_blocks) {
            const auto mi = map_exps.find(b);
            const unsigned from_map = mi == map_exps.end() ? 0u : mi->second;
            const bool gate = (from_map & 1u) != 0 || experts.count({b, "gate"}) != 0;
            const bool up = (from_map & 2u) != 0 || experts.count({b, "up"}) != 0;
            const bool down = (from_map & 4u) != 0 || experts.count({b, "down"}) != 0;
            if (!gate || !up || !down) {
                std::string missing;
                if (!gate) missing += " ffn_gate_exps";
                if (!up) missing += " ffn_up_exps";
                if (!down) missing += " ffn_down_exps";
                throw std::runtime_error("blk." + std::to_string(b) + " has a router but no" + missing +
                                         "; llama.cpp would refuse the file");
            }
        }
    }

    if (planned.empty()) throw std::runtime_error("the checkpoint has no tensors this map knows");

    // general.file_type names the conversion the operator asked for (the reference writes the
    // --outtype there), not the F32 norms it keeps alongside it.
    uint32_t file_type = kFtypeF32;
    if (quant == "q8_0") file_type = kFtypeQ8_0;
    else if (quant == "q4_1") file_type = kFtypeQ4_1;
    // conversion/base.py promotes float file types when the experts stay packed.
    else if (writes_mxfp4) file_type = kFtypeMxfp4;
    else if (dtype == "f16" || dtype == "F16") file_type = kFtypeF16;
    else if (dtype == "bf16" || dtype == "BF16") file_type = kFtypeBF16;

    uint64_t kv_total = 0;
    const std::string kvs = metadata_block(c, tok, name, file_type, &kv_total);

    // The tensor offsets are pure arithmetic over the plan, so they are computed before a file exists: the
    // header needs them, and their total is exactly how much data this conversion will write.
    std::vector<uint64_t> offsets(planned.size(), 0);
    uint64_t cursor = 0;
    for (size_t i = 0; i < planned.size(); ++i) {
        const Planned& p = planned[i];
        uint64_t n_elem = 1;
        for (uint64_t d : p.dims_rev) n_elem *= d;
        const uint64_t block_dim = p.dims_rev.empty() ? 1 : p.dims_rev[0];
        offsets[i] = cursor;
        cursor += tensor_bytes(p.out_dtype, n_elem, block_dim);
        cursor = (cursor + kAlignment - 1) / kAlignment * kAlignment;
    }

    // engine#3857: refuse before creating anything when the directory cannot hold the result. 96 bytes is the
    // per-tensor table entry (name, dims, type, offset) and 64 KiB covers magic, counts and slack.
    const uint64_t header_bytes = kvs.size() + planned.size() * 96 + 65536;
    if (const std::string why =
            space_refusal(cursor + header_bytes, space_available(opts.out), quant, stale_temp_bytes(opts.out));
        !why.empty())
        throw std::runtime_error("cannot write " + opts.out + ": " + why);

    // Written under a name nothing loads, and renamed only once the whole file is on disk: that name is what
    // protects the user from a half-written file. The destructor only adds that a thrown exception does not
    // leave the temp file behind; a signal does leave it, which is harmless because nothing loads that name.
    TmpFile tmp{opts.out + ".tmp." + std::to_string(current_pid()), opts.out};

    std::ofstream out(tmp.path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + tmp.path);
    GgufWriter w(out);
    w.u32(0x46554747u);  // "GGUF"
    w.u32(kGgufVersion);
    w.u64(planned.size());
    w.u64(kv_total);
    w.raw(kvs.data(), kvs.size());

    // tensor infos, then the data (each tensor aligned to kAlignment, as the format asks)
    for (size_t i = 0; i < planned.size(); ++i) {
        const Planned& p = planned[i];
        w.tensor_info(p.gguf_name, p.dims_rev, ggml_type_for(p.out_dtype), offsets[i]);
    }
    w.pad_to_alignment();

    Result result;
    result.arch = arch->arch;
    result.ignored = ignored;
    result.dropped_mtp = dropped_mtp;
    result.dropped_vision = dropped_vision;
    result.pre_unrecognised = tok.pre_unrecognised;
    for (size_t i = 0; i < planned.size(); ++i) {
        const Planned& p = planned[i];
        // A quantised and a packed-int4 tensor carry blocks, not uniform elements; tensor_bytes()
        // is the only thing that may size them.
        const uint32_t in_elem = (p.qr != nullptr || p.in_dtype == "U8") ? 0u : element_size(p.in_dtype);
        const uint32_t out_elem = (p.out_dtype == "Q8_0" || p.out_dtype == "Q4_1" || p.out_dtype == "MXFP4")
                                      ? 0u
                                      : element_size(p.out_dtype);
        uint64_t n_elem = 1;
        std::vector<uint64_t> dims = p.dims_rev;  // reversed already
        for (uint64_t d : dims) n_elem *= d;

        std::vector<char> data;
        // q/k permutation first, in the checkpoint's own dtype, then the cast: both are
        // layout-only, so the order does not change the numbers.
        // A packed int4 q/k would need its CODES permuted, not its floats; refuse rather than
        // permute garbage. (The qwen families do not permute at all.)
        if (p.qr != nullptr && p.permute_qk)
            throw std::runtime_error(p.gguf_name + " is a packed int4 attention projection whose q/k rows "
                                     "llama's converter permutes; this build does not permute packed codes");
        // a gpt2 Conv1D projection, from its plan: layout only, so this is done in the checkpoint's own type.
        if (p.transpose) {
            data = transpose_out_in(reinterpret_cast<const char*>(p.t->data), in_elem, dims[0], dims[1]);
        }
        std::vector<uint64_t> order;
        if (p.permute_qk) {
            if (dims.size() != 1 && dims.size() != 2)
                throw std::runtime_error(p.gguf_name + ": expected a q/k projection matrix or bias");
            // GGML dimensions are reversed: the output rows are last, including for a bias.
            const int64_t heads = ends_with(p.gguf_name, ".attn_k.weight") ||
                                  ends_with(p.gguf_name, ".attn_k.bias") ? c.n_kv : c.n_head;
            order = qk_row_order(dims.back(), heads);
        }
        // Packed MXFP4 has separate code and scale streams, handled row-wise below.
        const bool permute = p.permute_qk && p.in_dtype != "U8";
        if (permute) {
            const size_t stride = (dims.size() == 2 ? dims[0] : 1) * in_elem;
            data.resize(p.t->bytes);
            for (size_t r = 0; r < order.size(); ++r)
                std::memcpy(data.data() + r * stride, p.t->data + order[r] * stride, stride);
        }
        // a stacked expert tensor has no source file, only its own bytes
        const void* src = (permute || p.transpose) ? static_cast<const void*>(data.data())
                          : p.t != nullptr   ? static_cast<const void*>(p.t->data)
                                             : static_cast<const void*>(p.owned.data());
        const size_t src_bytes = ((permute || p.transpose)
                                      ? data.size()
                                      : (p.t != nullptr ? static_cast<size_t>(p.t->bytes) : p.owned.size())) -
                                 static_cast<size_t>(p.skip_bytes);
        const char* s = static_cast<const char*>(src);
        if (p.skip_bytes) s += p.skip_bytes;

        // engine#3858: one element of the checkpoint's own type as f32. FP8 stays exact; the
        // weight's scale is applied by the caller, per row.
        auto raw_decode = [&](uint64_t k) -> float {
            if (p.in_dtype == "F32") {
                float v;
                std::memcpy(&v, s + k * 4, 4);
                return v;
            }
            if (p.in_dtype == "F16") {
                uint16_t h;
                std::memcpy(&h, s + k * 2, 2);
                return f16_to_f32(h);
            }
            if (p.in_dtype == "BF16") {
                uint16_t h;
                std::memcpy(&h, s + k * 2, 2);
                return bf16_to_f32(h);
            }
            if (p.in_dtype == "F8_E5M2") return fp8_e5m2_to_f32(static_cast<uint8_t>(s[k]));
            if (p.in_dtype == "I8")
                return static_cast<float>(static_cast<int8_t>(s[k])) - p.zp;
            return fp8_e4m3_to_f32(static_cast<uint8_t>(s[k]));
        };
        // Match BitNet weight_quant on floating linear projections only.
        const bool ternary = std::string_view(arch->arch) == "bitnet" && dims.size() == 2 &&
                             p.gguf_name.rfind("blk.", 0) == 0;
        float inverse = 1.0f;
        if (ternary) {
            if (!n_elem || p.qr || p.scale || (p.in_dtype != "F32" && p.in_dtype != "F16" && p.in_dtype != "BF16"))
                throw std::runtime_error("expected floating BitNet projection " + p.gguf_name);
            double sum = 0;
            for (uint64_t k = 0; k < n_elem; ++k) sum += std::abs(raw_decode(k));
            inverse = 1.0f / std::max(static_cast<float>(sum / n_elem), 1e-5f);
        }
        auto decode = [&](uint64_t k) -> float {
            const float value = raw_decode(k);
            return ternary ? std::clamp(std::nearbyint(value * inverse), -1.0f, 1.0f) / inverse : value;
        };
        auto scale_of_row = [&](uint64_t r) -> float {
            if (p.scale == nullptr) return 1.0f;
            const uint64_t src_row = order.empty() ? r : order[r];
            return read_f32(p.scale, p.scale_n == 1 ? 0 : src_row);
        };

        if (p.qr != nullptr) {
            // engine#3858 slice 2: a packed-int4 weight. Q4_1 keeps the checkpoint's own codes and
            // carries the group's zero point in its m (x = q*s + (-z*s) = (q - z)*s), so the only
            // rounding is the f16 storage of s and -z*s -- nothing is re-quantised.
            const QuantRef& q = *p.qr;
            const uint64_t in = dims.empty() ? 1 : dims[0];
            const uint64_t out_n = dims.size() < 2 ? 1 : dims[1];
            // engine#3858 slice 3: the scale's group count lives on dim 1 for compressed-tensors
            // ([out, groups]) and on dim 0 for AWQ/GPTQ ([groups, out]).
            const uint64_t groups = static_cast<uint64_t>(q.family == "ct" ? q.scales->shape[1]
                                                                          : q.scales->shape[0]);
            const uint64_t group = in / groups;
            if (p.out_dtype == "Q4_1") {
                std::vector<char> out(static_cast<size_t>(tensor_bytes("Q4_1", in * out_n, in)));
                char* dst = out.data();   // not `w`: that is the GgufWriter in this scope
                for (uint64_t j = 0; j < out_n; ++j) {
                    for (uint64_t b = 0; b < in; b += kQ4_1Block) {
                        const uint64_t g = b / group;
                        const float sc = read_f32(q.scales, int4_scale_at(q.family, groups, out_n, j, g));
                        const uint32_t z = int4_zero(q.qzeros, q.family, out_n, j, g, gptq_v2);
                        const uint16_t d16 = f32_to_f16(sc);
                        const float neg = -static_cast<float>(z) * sc;
                        const uint16_t m16 = f32_to_f16(neg);
                        std::memcpy(dst, &d16, 2);
                        std::memcpy(dst + 2, &m16, 2);
                        uint8_t* qs = reinterpret_cast<uint8_t*>(dst + 4);
                        // ggml Q4_1 packs element t in the LOW nibble of qs[t] and element
                        // t + 16 in the HIGH one (dequantize_row_q4_1: y[j] = qs[j] & 0xF,
                        // y[j + qk/2] = qs[j] >> 4). Two consecutive elements per byte is the
                        // Q4_0/Q5_0 layout, not this one -- that mistake reads as 0.06 cosine.
                        for (uint64_t t = 0; t < kQ4_1Block / 2; ++t) {
                            const uint32_t lo = int4_weight(q.qweight, q.family, out_n, b + t, j);
                            const uint32_t hi = int4_weight(q.qweight, q.family, out_n, b + t + kQ4_1Block / 2, j);
                            qs[t] = static_cast<uint8_t>(lo | (hi << 4));
                        }
                        dst += kQ4_1BlockBytes;
                    }
                }
                w.raw(out.data(), out.size());
                result.data_bytes += out.size();
                w.pad_to_alignment();
                ++result.tensors;
                continue;
            }
            // engine#3858 hardening: a Q8_0 target re-quantises from the decoded row. Without this the
            // packed-int4 weight fell into the element loop below with out_elem == 0 (Q8_0 carries
            // blocks, not uniform elements) and wrote bf16 bytes into a zero-sized buffer -- SIGSEGV
            // on every `--quant q8_0` over an AWQ/GPTQ/compressed-tensors/Quark int4 checkpoint.
            if (p.out_dtype == "Q8_0") {
                if (in % kQ8_0Block != 0)
                    throw std::runtime_error(p.gguf_name + ": a packed-int4 weight re-quantised to Q8_0 needs a "
                                             "row length that is a multiple of 32, this tensor has " +
                                             std::to_string(in) + " inputs");
                std::vector<char> out(static_cast<size_t>(tensor_bytes("Q8_0", in * out_n, in)));
                std::vector<float> row(static_cast<size_t>(in));
                const uint64_t block_bytes = in / kQ8_0Block * kQ8_0BlockBytes;
                for (uint64_t j = 0; j < out_n; ++j) {
                    for (uint64_t i = 0; i < in; ++i) {
                        // slice 8: with act-order the group is per INPUT (g_idx[i]); the columns stay in model order.
                        const uint64_t g = q.g_idx != nullptr
                                               ? static_cast<uint64_t>(static_cast<int32_t>(i32_at(q.g_idx, i)))
                                               : i / group;
                        const uint32_t code = int4_weight(q.qweight, q.family, out_n, i, j);
                        const uint32_t z = int4_zero(q.qzeros, q.family, out_n, j, g, gptq_v2);
                        row[static_cast<size_t>(i)] = (static_cast<float>(code) - static_cast<float>(z)) *
                                                      read_f32(q.scales, int4_scale_at(q.family, groups, out_n, j, g));
                    }
                    quantize_row_q8_0(row.data(), static_cast<size_t>(in), out.data() + static_cast<size_t>(j) * block_bytes);
                }
                w.raw(out.data(), out.size());
                result.data_bytes += out.size();
                w.pad_to_alignment();
                ++result.tensors;
                continue;
            }
            // --dtype none/q8_0-style targets: dequantise honestly, (q - z) * s, through f32.
            std::vector<char> out(static_cast<size_t>(in * out_n) * out_elem);
            for (uint64_t i = 0; i < in; ++i) {
                // slice 8: with act-order the group is per INPUT (g_idx[i]); the columns stay in model order.
                const uint64_t g = q.g_idx != nullptr
                                       ? static_cast<uint64_t>(static_cast<int32_t>(i32_at(q.g_idx, i)))
                                       : i / group;
                for (uint64_t j = 0; j < out_n; ++j) {
                    const uint32_t code = int4_weight(q.qweight, q.family, out_n, i, j);
                    const uint32_t z = int4_zero(q.qzeros, q.family, out_n, j, g, gptq_v2);
                    const float v = (static_cast<float>(code) - static_cast<float>(z)) *
                                    read_f32(q.scales, int4_scale_at(q.family, groups, out_n, j, g));
                    const uint64_t k = j * in + i;   // row-major with `in` contiguous (ggml dims[0])
                    if (p.out_dtype == "F32") {
                        std::memcpy(out.data() + k * 4, &v, 4);
                    } else if (p.out_dtype == "F16") {
                        const uint16_t h = f32_to_f16(v);
                        std::memcpy(out.data() + k * 2, &h, 2);
                    } else {
                        const uint16_t h = f32_to_bf16(v);
                        std::memcpy(out.data() + k * 2, &h, 2);
                    }
                }
            }
            w.raw(out.data(), out.size());
            w.pad_to_alignment();
            ++result.tensors;
            result.data_bytes += static_cast<uint64_t>(in * out_n) * out_elem;
            continue;
        }

        if (p.in_dtype == "U8" && p.scale != nullptr) {
            // engine#3858 slice 4: Quark's MXFP4. Byte k of a row holds elements (2k low, 2k+1 high);
            // ggml's block byte t holds element t (low) and element t+16 (high). So the repack mixes
            // two of Quark's bytes into one and the E8M0 scale copies through unchanged -- the block
            // shape is the same 32, which is what makes --quant mxfp4 lossless.
            // engine#3857 slice 14: a stacked expert tensor arrives as (m, n, E); the packed layout is
            // row-major over (E, n), so every trailing axis after dim 1 flattens into rows. For the 2-D
            // Quark weights this loop is a no-op.
            uint64_t out_n = dims.size() < 2 ? 1 : dims[1];
            for (size_t k = 2; k < dims.size(); ++k) out_n *= dims[k];
            const uint64_t in_n = dims.empty() ? 1 : dims[0];
            // ... and the streams may be owned buffers rather than the source tensors, for the split case
            const uint8_t* w8 = p.owned.empty() ? p.t->data
                                                : reinterpret_cast<const uint8_t*>(p.owned.data());
            const uint8_t* s8 = p.owned_scale.empty() ? p.scale->data
                                                      : reinterpret_cast<const uint8_t*>(p.owned_scale.data());
            const uint64_t half_in = in_n / 2;
            const uint64_t blocks = in_n / kMxfp4Block;
            auto nibble = [](uint8_t byte, uint64_t which) -> uint8_t {
                return static_cast<uint8_t>(which ? ((byte >> 4) & 0x0fu) : (byte & 0x0fu));
            };
            if (p.out_dtype == "MXFP4") {
                std::vector<char> out(static_cast<size_t>(tensor_bytes("MXFP4", in_n * out_n, in_n)));
                char* dst = out.data();
                for (uint64_t j = 0; j < out_n; ++j) {
                    const uint64_t src_row = order.empty() ? j : order[j];
                    const uint8_t* qrow = w8 + src_row * half_in;
                    const uint8_t* srow = s8 + src_row * blocks;
                    for (uint64_t b = 0; b < blocks; ++b) {
                        const uint8_t* q = qrow + b * (kMxfp4Block / 2);
                        dst[0] = static_cast<char>(srow[b]);
                        uint8_t* o = reinterpret_cast<uint8_t*>(dst + 1);
                        for (uint64_t t = 0; t < kMxfp4Block / 2; ++t) {
                            const uint8_t lo = nibble(q[t / 2], t & 1);
                            const uint8_t hi = nibble(q[t / 2 + kMxfp4Block / 4], t & 1);
                            o[t] = static_cast<uint8_t>(lo | (hi << 4));
                        }
                        dst += kMxfp4BlockBytes;
                    }
                }
                w.raw(out.data(), out.size());
                result.data_bytes += out.size();
                w.pad_to_alignment();
                ++result.tensors;
                continue;
            }
            // Dequantise with ggml's own arithmetic, so an --dtype f32 file holds exactly what llama.cpp
            // would decode from an MXFP4 file: kvalues_mxfp4 is the OCP table doubled and
            // GGML_E8M0_TO_FP32_HALF halves the scale (ggml/src/ggml-impl.h: ggml_e8m0_to_fp32_half).
            // That matters at the two ends: e = 0 is the denormal 2^-128, not zero, and e = 0xFF is
            // 2^127, not NaN -- ggml does not special-case either, so neither do we here.
            static const float kE2M1Doubled[16] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
                                                   -0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};
            auto e8m0_half = [](uint8_t e) -> float {
                uint32_t bits;
                if (e < 2) {
                    bits = 0x00200000u << e;              // 2^-128, 2^-127
                } else {
                    bits = static_cast<uint32_t>(e - 1) << 23;   // 0.5 * 2^(e-127)
                }
                float f;
                std::memcpy(&f, &bits, sizeof(float));
                return f;
            };
            std::vector<char> out(static_cast<size_t>(in_n * out_n) * out_elem);
            for (uint64_t j = 0; j < out_n; ++j) {
                const uint64_t src_row = order.empty() ? j : order[j];
                const uint8_t* qrow = w8 + src_row * half_in;
                const uint8_t* srow = s8 + src_row * blocks;
                for (uint64_t b = 0; b < blocks; ++b) {
                    const float d = e8m0_half(srow[b]);
                    for (uint64_t t = 0; t < kMxfp4Block; ++t) {
                        const uint8_t byte = qrow[b * (kMxfp4Block / 2) + t / 2];
                        const float v = kE2M1Doubled[nibble(byte, t & 1)] * d;
                        const uint64_t k = j * in_n + b * kMxfp4Block + t;
                        if (p.out_dtype == "F32") {
                            std::memcpy(out.data() + k * 4, &v, 4);
                        } else if (p.out_dtype == "F16") {
                            const uint16_t h = f32_to_f16(v);
                            std::memcpy(out.data() + k * 2, &h, 2);
                        } else {
                            const uint16_t h = f32_to_bf16(v);
                            std::memcpy(out.data() + k * 2, &h, 2);
                        }
                    }
                }
            }
            w.raw(out.data(), out.size());
            w.pad_to_alignment();
            ++result.tensors;
            result.data_bytes += static_cast<uint64_t>(in_n * out_n) * out_elem;
            continue;
        }

        if (p.out_dtype == "Q8_0") {
            // dims is ggml's order: dims[0] = in features (the contiguous one, and the block dim),
            // dims[1] = out features (the scale's index). The checkpoint's memory is row-major with
            // a row per out feature, so its row length is dims[0].
            const uint64_t qcols = dims.empty() ? 1 : dims[0];
            const uint64_t qrows = dims.size() < 2 ? 1 : dims[1];
            std::vector<char> out(static_cast<size_t>(tensor_bytes("Q8_0", n_elem, qcols)));
            std::vector<float> row(static_cast<size_t>(qcols));
            const uint64_t block_bytes = qcols / kQ8_0Block * kQ8_0BlockBytes;
            for (uint64_t r = 0; r < qrows; ++r) {
                const float sc = scale_of_row(r);
                for (uint64_t cc = 0; cc < qcols; ++cc) row[static_cast<size_t>(cc)] = decode(r * qcols + cc) * sc;
                quantize_row_q8_0(row.data(), static_cast<size_t>(qcols),
                                  out.data() + static_cast<size_t>(r) * block_bytes);
            }
            w.raw(out.data(), out.size());
            result.data_bytes += out.size();
            w.pad_to_alignment();
            ++result.tensors;
            continue;
        }

        if (!ternary && p.in_dtype == p.out_dtype && p.scale == nullptr) {
            w.raw(src, src_bytes);
        } else {
            std::vector<char> out(static_cast<size_t>(n_elem) * out_elem);
            for (uint64_t k = 0; k < n_elem; ++k) {
                // uint64_t, not float: k/in_f is the row index, and a float quotient above 2^24
                // elements rounds to the neighbouring row (one row of down_proj off by a constant).
                const uint64_t in_f = dims.empty() ? 1 : static_cast<uint64_t>(dims[0]);
                const float f = decode(k) * scale_of_row(in_f > 0 ? k / in_f : 0);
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
    out.close();
    if (!out) throw std::runtime_error("short write to " + tmp.path + ": the disk may have filled");
    sync_file(tmp.path);
    fs::rename(tmp.path, tmp.final_path);
    tmp.keep = true;
    sync_parent(tmp.final_path);
    return result;
}


// ------------------------------------------------------------------ engine#3859: the repack's writer
//
// `1bit onnx2gguf` decodes an ORT GenAI package's MatMulNBits weights itself and hands them over
// already in their ggml type, so this entry point has no source file to stream from. Everything the
// format needs -- the metadata block from config.json, the offsets, the space preflight, the
// `.tmp.<pid>` file and the rename -- is the same code a conversion uses, which is why the two share
// read_ctx()/metadata_block() and TmpFile rather than growing a second container writer.
Result write_tensors(const Options& opts, const std::string& arch, std::vector<OutTensor> tensors,
                     double rope_theta) {
    const Hf2GgufArch* a = nullptr;
    for (size_t i = 0; i < kHf2GgufArchCount; ++i) {
        if (arch == kHf2GgufArches[i]->arch) a = kHf2GgufArches[i];
    }
    if (a == nullptr)
        throw std::runtime_error("no tensor-name map for architecture " + arch + ": this build converts " +
                                 known_architectures());
    if (tensors.empty()) throw std::runtime_error("there are no tensors to write");

    const fs::path dir = opts.dir;
    const json cfg = opts.config_json.empty() ? read_json(dir / "config.json", true) : json::parse(opts.config_json);
    Ctx c = read_ctx(dir, cfg, a);
    // engine#3859: a graph that carries its own cos_cache decides the rotary base, not config.json.
    if (rope_theta > 0.0) c.rope_theta = rope_theta;
    Tokenizer tok;
    load_tokenizer(dir, cfg, tok, a->arch, opts.pre);

    // What `general.file_type` says: the field is advisory (llama.cpp reads each tensor's own type),
    // so it names the widest quantisation the file carries, Q8_0 over Q4_1.
    bool any_q8 = false, any_q4 = false, any_bf16 = false, any_f16 = false;
    std::set<std::string> seen;
    std::vector<uint64_t> offsets(tensors.size(), 0);
    uint64_t cursor = 0, data_bytes = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const OutTensor& t = tensors[i];
        if (t.name.empty()) throw std::runtime_error("a tensor with no name reached the writer");
        if (!seen.insert(t.name).second) throw std::runtime_error("two tensors are named " + t.name);
        if (t.dims.empty()) throw std::runtime_error(t.name + ": a tensor with no dimensions");
        const std::string& dt = t.dtype;
        if (dt != "Q4_1" && dt != "Q8_0" && dt != "F32" && dt != "F16" && dt != "BF16")
            throw std::runtime_error(t.name + ": \"" + dt + "\" is not a type this writer emits");
        any_q8 = any_q8 || dt == "Q8_0";
        any_q4 = any_q4 || dt == "Q4_1";
        any_bf16 = any_bf16 || dt == "BF16";
        any_f16 = any_f16 || dt == "F16";
        uint64_t n_elem = 1;
        for (uint64_t d : t.dims) n_elem *= d;
        const uint64_t want = tensor_bytes(dt, n_elem, t.dims[0]);
        if (t.bytes.size() != want)
            throw std::runtime_error(t.name + ": " + std::to_string(t.bytes.size()) + " bytes of " + dt +
                                     " but its dims are " + std::to_string(want) + " bytes");
        offsets[i] = cursor;
        cursor += want;
        cursor = (cursor + kAlignment - 1) / kAlignment * kAlignment;
        data_bytes += want;
    }

    uint32_t file_type = kFtypeF32;
    if (any_q8) file_type = kFtypeQ8_0;
    else if (any_q4) file_type = kFtypeQ4_1;
    else if (any_bf16) file_type = kFtypeBF16;
    else if (any_f16) file_type = kFtypeF16;

    const std::string name = opts.name.empty() ? dir.filename().string() : opts.name;
    uint64_t kv_total = 0;
    const std::string kvs = metadata_block(c, tok, name, file_type, &kv_total);

    const uint64_t header_bytes = kvs.size() + tensors.size() * 96 + 65536;
    const std::string quant = any_q8 ? "q8_0" : "q4_1";
    if (const std::string why =
            space_refusal(cursor + header_bytes, space_available(opts.out), quant, stale_temp_bytes(opts.out));
        !why.empty())
        throw std::runtime_error("cannot write " + opts.out + ": " + why);

    TmpFile tmp{opts.out + ".tmp." + std::to_string(current_pid()), opts.out};
    std::ofstream out(tmp.path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + tmp.path);
    GgufWriter w(out);
    w.u32(0x46554747u);  // "GGUF"
    w.u32(kGgufVersion);
    w.u64(tensors.size());
    w.u64(kv_total);
    w.raw(kvs.data(), kvs.size());
    for (size_t i = 0; i < tensors.size(); ++i)
        w.tensor_info(tensors[i].name, tensors[i].dims, ggml_type_for(tensors[i].dtype), offsets[i]);
    w.pad_to_alignment();
    for (const OutTensor& t : tensors) {
        w.raw(t.bytes.data(), t.bytes.size());
        w.pad_to_alignment();
    }
    out.flush();
    if (!out) throw std::runtime_error("cannot write " + tmp.path + " (the disk is full?)");
    out.close();
    sync_file(tmp.path);
    std::error_code ec;
    fs::rename(tmp.path, tmp.final_path, ec);
    if (ec) throw std::runtime_error("cannot rename " + tmp.path + " to " + tmp.final_path + ": " + ec.message());
    sync_parent(tmp.final_path);
    tmp.keep = true;

    Result result;
    result.arch = a->arch;
    result.tensors = tensors.size();
    result.data_bytes = data_bytes;
    result.ignored = 0;
    return result;
}

}  // namespace onebit::hf2gguf