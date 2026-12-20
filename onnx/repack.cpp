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

// onnx/repack.cpp -- `1bit onnx2gguf`: an ORT GenAI package's MatMulNBits weights into a GGUF.
//
// The read half (onnx/genai.cpp) says what the package declares and where each weight lives. This
// half decodes those blocks and lays them out in the ggml type that holds them exactly:
//
//   * a 4-bit weight keeps its codes. ONNX MatMulNBits stores `w = (code - zp) * s` for a block of
//     `block_size` columns; ggml Q4_1 stores `w = d * q + m` for 32 at a time. With `d = s` and
//     `m = -zp * s`, `q` IS the code, so the decode is exact and the only rounding is the f16
//     storage of the pair -- the same bound engine#3858 states for an int4 checkpoint.
//   * an 8-bit weight goes to Q8_0 at block 32. Q8_0 is `w = d * q` with an int8 q and no zero point,
//     so a block keeps its ONNX codes exactly whenever `code - zp` fits an int8 (`d = s`,
//     `q = code - zp`); a block whose offsets do not fit an int8 is re-quantised to that block's own
//     amax/127 grid, which the write counts and bounds rather than claiming it is a bit copy.
//
// The decode of the 4-bit blocks is npu/pack_import.h's `decode_matmulnbits`, the same function
// `1bit npu-pack` has used since engine#1503 -- not a second unpack. The container is
// hf2gguf::write_tensors (app/hf2gguf.cpp), which shares its metadata, preflight and rename with
// `1bit convert-hf`.

#include "repack.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "genai.h"
#include "hf2gguf.h"
#include "file_map.h"       // map_file: an external initializer's side file (npu/file_map.h)
#include "pack_import.h"    // decode_matmulnbits, Q4 (npu/pack_import.h)

namespace onebit::onnx::repack {
namespace {

namespace fs = std::filesystem;

// ggml Q4_1 and Q8_0 block widths (ggml/include/ggml.h): 32 values to a block either way.
constexpr int64_t kBlock = 32;
constexpr int64_t kQ4_1Bytes = 20;   // f16 d, f16 m, 16 packed nibbles
constexpr int64_t kQ8_0Bytes = 34;   // f16 d, 32 int8

// f32 -> IEEE binary16, round to nearest even. The same conversion the GGUF writer uses; kept local
// because app/hf2gguf.cpp's is in an anonymous namespace.
uint16_t f32_to_f16(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 128) return uint16_t(sign | 0x7C00u | (mant ? 0x200u : 0u));   // inf / nan
    if (exp > 15) return uint16_t(sign | 0x7C00u);                            // overflow -> inf
    if (exp < -24) return uint16_t(sign);                                     // underflow -> 0
    if (exp < -14) {                                                          // subnormal
        const uint32_t shift = uint32_t(-exp - 14);
        const uint32_t m = (mant | 0x800000u) >> (shift + 13);
        uint32_t r = m & 0x3FFu;
        if ((mant & ((1u << (shift + 14)) - 1)) > (1u << (shift + 13))) r += 1;
        return uint16_t(sign | r);
    }
    uint16_t out = uint16_t(sign | uint32_t(exp + 15) << 10 | mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) out = uint16_t(out + 1);   // ties to even
    return out;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {   // subnormal
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | exp << 23 | mant << 13;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | mant << 13;
    } else {
        bits = sign | (exp + 127 - 15) << 23 | mant << 13;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

void put_f16(std::vector<char>& out, uint16_t h) {
    out.push_back(char(h & 0xFF));
    out.push_back(char(h >> 8));
}

// One initializer's bytes, inline or from the `external_data` side file the graph names.
class Source {
public:
    ~Source() {
        for (const auto& [path, m] : maps_) unmap(m.first, m.second);
    }

    template <typename Slab>
    const uint8_t* at(const Slab& s) {
        if (s.inline_data()) return s.p;
        auto it = maps_.find(s.location);
        if (it == maps_.end()) {
            // Resolved against the package directory, as ONNX defines it (relative to the graph).
            const fs::path path = fs::path(dir_) / s.location;
            size_t size = 0;
            std::string why;
            const uint8_t* base = onebit::npu::map_file(path.string(), size, &why);
            if (base == nullptr) throw std::runtime_error(path.string() + ": " + why);
            it = maps_.emplace(s.location, std::make_pair(base, size)).first;
        }
        if (s.off + 1 > it->second.second)
            throw std::runtime_error("an initializer starts past the end of " + s.location);
        return it->second.first + s.off;
    }

    void set_dir(const std::string& dir) { dir_ = dir; }

private:
    static void unmap(const uint8_t* p, size_t n) { onebit::npu::unmap_file(p, n); }
    std::string dir_;
    std::map<std::string, std::pair<const uint8_t*, size_t>> maps_;
};

float scale_at(const uint8_t* p, uint64_t index, const std::string& dtype) {
    if (dtype == "FLOAT") {
        float v;
        std::memcpy(&v, p + index * 4, 4);
        return v;
    }
    if (dtype == "FLOAT16") {
        uint16_t h;
        std::memcpy(&h, p + index * 2, 2);
        return f16_to_f32(h);
    }
    throw std::runtime_error("a weight's scales are " + dtype + "; only FLOAT and FLOAT16 decode here");
}

// Q4 (codes, scale, zero per 32-column group) -> Q4_1 blocks, row by row.
//
// ggml's Q4_1 packs element t in the LOW nibble of qs[t] and element t + 16 in the HIGH one
// (dequantize_row_q4_1: y[j] = qs[j] & 0xF, y[j + qk/2] = qs[j] >> 4). Two nibbles per byte in
// index order is the Q4_0 layout, and it reads as a plausible model with the wrong numbers.
std::vector<char> to_q4_1(const onebit::npu::pack_import::Q4& q) {
    const uint64_t rows = uint64_t(q.N), cols = uint64_t(q.K);
    std::vector<char> out;
    out.reserve(size_t(rows * (cols / uint64_t(kBlock)) * uint64_t(kQ4_1Bytes)));
    for (uint64_t n = 0; n < rows; ++n) {
        for (uint64_t b = 0; b < cols / uint64_t(kBlock); ++b) {
            const size_t g = size_t(n * (cols / 32) + b);
            put_f16(out, f32_to_f16(q.scale[g]));   // d
            put_f16(out, f32_to_f16(q.zero[g]));    // m = -zp * s
            for (uint64_t t = 0; t < uint64_t(kBlock) / 2; ++t) {
                const uint8_t lo = q.codes[size_t(n * cols + b * uint64_t(kBlock) + t)];
                const uint8_t hi = q.codes[size_t(n * cols + b * uint64_t(kBlock) + t + uint64_t(kBlock) / 2)];
                out.push_back(char(uint8_t((lo & 0x0F) | ((hi & 0x0F) << 4))));
            }
        }
    }
    return out;
}

// engine#3859: what an 8-bit weight costs on the way to Q8_0. Q8_0 is `w = d * q` with an int8 `q`
// and no zero point, while the ONNX block is `w = s * (code - zp)`. A block keeps every code exactly
// (`d = s`, `q = code - zp`) while those offsets fit an int8. In the pinned package they often do not:
// its `qzeros` run over the whole byte range (20..243 measured across the file), so `code - zp` reaches
// +-235 and about 30 % of blocks cannot be represented that way. Those blocks are re-quantised to their
// own `amax / 127` -- the same grid llama.cpp's quantizer would put the same values on -- which costs half
// a step (`1/(2*127)` = 3.94e-3 of the block's max) on every value in the block. Both counts are reported
// by the write, so the file never claims to be a pure code copy.

// An 8-bit weight as f16: exact to the half-precision storage bound (5e-4 relative), where Q8_0 costs a
// step of amax/127 on every block whose offsets do not fit an int8 -- and in this export most do not, so
// this is the accurate choice and Q8_0 is the small one.
std::vector<char> to_f16(const uint8_t* codes, const uint8_t* scales, const uint8_t* zeros, int64_t N, int64_t K,
                         int64_t onnx_block, const std::string& scale_dtype) {
    const uint64_t rows = uint64_t(N), cols = uint64_t(K);
    const uint64_t blocks_per_row = cols / uint64_t(onnx_block);
    std::vector<char> out;
    out.reserve(size_t(rows * cols * 2));
    for (uint64_t n = 0; n < rows; ++n) {
        for (uint64_t ob = 0; ob < blocks_per_row; ++ob) {
            const float s = scale_at(scales, n * blocks_per_row + ob, scale_dtype);
            const int zp = zeros != nullptr ? int(zeros[n * blocks_per_row + ob]) : 128;
            for (uint64_t t = 0; t < uint64_t(onnx_block); ++t) {
                const size_t k = size_t(n * cols + ob * uint64_t(onnx_block) + t);
                put_f16(out, f32_to_f16(float(int(codes[k]) - zp) * s));
            }
        }
    }
    return out;
}

struct Q8Stats {
    uint64_t exact_blocks = 0, requantised_blocks = 0;
    double worst_delta = 0.0;   // the largest |w - w'| / (that block's largest |w|) over re-quantised blocks
};

// An 8-bit weight's raw bytes -> Q8_0 blocks. `codes` is [N, K] one byte per value (bits 8), `zp` one
// byte per ONNX block, `scales` one f32/f16 per ONNX block.
std::vector<char> to_q8_0(const uint8_t* codes, const uint8_t* scales, const uint8_t* zeros, int64_t N, int64_t K,
                          int64_t onnx_block, const std::string& scale_dtype, Q8Stats* stats) {
    const uint64_t rows = uint64_t(N), cols = uint64_t(K);
    const uint64_t blocks_per_row = cols / uint64_t(onnx_block);
    std::vector<char> out;
    out.reserve(size_t(rows * (cols / uint64_t(kBlock)) * uint64_t(kQ8_0Bytes)));
    for (uint64_t n = 0; n < rows; ++n) {
        for (uint64_t ob = 0; ob < blocks_per_row; ++ob) {
            const float s = scale_at(scales, n * blocks_per_row + ob, scale_dtype);
            const int zp = zeros != nullptr ? int(zeros[n * blocks_per_row + ob]) : 128;
            for (uint64_t sub = 0; sub < uint64_t(onnx_block) / uint64_t(kBlock); ++sub) {
                const size_t base = size_t(n * cols + ob * uint64_t(onnx_block) + sub * uint64_t(kBlock));
                int offs[kBlock];
                float block_max = 0.0f;
                bool fits = true;
                for (int64_t t = 0; t < kBlock; ++t) {
                    offs[t] = int(codes[base + size_t(t)]) - zp;
                    if (offs[t] < -127 || offs[t] > 127) fits = false;
                    block_max = std::max(block_max, std::fabs(float(offs[t]) * s));
                }
                uint16_t d;
                int8_t q[kBlock];
                if (fits) {
                    // d = s keeps the ONNX block's own step, and q IS the ONNX code's offset: exact.
                    d = f32_to_f16(s);
                    for (int64_t t = 0; t < kBlock; ++t) q[t] = int8_t(offs[t]);
                    if (stats != nullptr) stats->exact_blocks += 1;
                } else {
                    // The offsets do not fit an int8 (this export's int8 blocks carry zp from 0 to 255,
                    // where `code - zp` reaches +-255), so the block is re-quantised to Q8_0's own
                    // symmetric grid -- the same thing llama.cpp's quantizer would do to these values.
                    d = f32_to_f16(block_max / 127.0f);
                    const float d32 = f16_to_f32(d);
                    for (int64_t t = 0; t < kBlock; ++t) {
                        const float wv = float(offs[t]) * s;
                        const float r = d32 != 0.0f ? std::round(wv / d32) : 0.0f;
                        q[t] = int8_t(std::max(-127.0f, std::min(127.0f, r)));
                        if (stats != nullptr && block_max > 0.0f)
                            stats->worst_delta = std::max(
                                stats->worst_delta, double(std::fabs(wv - float(q[t]) * d32) / block_max));
                    }
                    if (stats != nullptr) stats->requantised_blocks += 1;
                }
                put_f16(out, d);
                for (int64_t t = 0; t < kBlock; ++t) out.push_back(char(uint8_t(q[t])));
            }
        }
    }
    return out;
}

}  // namespace

Report repack(const std::string& dir, const std::string& out, bool int8_f16) {
    const onebit::onnx::genai::Model m = onebit::onnx::genai::read(dir);
    if (!m.refusals.empty()) {
        std::string why;
        for (const auto& r : m.refusals) why += "\n  " + r;
        throw std::runtime_error("this package has " + std::to_string(m.refusals.size()) +
                                 " weight(s) the repack cannot express, so nothing was written:" + why);
    }

    Source src;
    src.set_dir(dir);
    std::vector<onebit::hf2gguf::OutTensor> tensors;
    Q8Stats q8;
    Report rep;
    rep.arch = m.arch;
    for (const auto& w : m.weights) {
        onebit::hf2gguf::OutTensor t;
        t.name = w.gguf;
        t.dims = {uint64_t(w.K), uint64_t(w.N)};   // ggml order: dims[0] is the input width
        const uint8_t* codes = src.at(w.code);
        const uint8_t* scales = src.at(w.scales_at);
        const uint8_t* zeros = w.zeros_at.p != nullptr || !w.zeros_at.location.empty() ? src.at(w.zeros_at) : nullptr;
        if (w.bits == 4) {
            // decode_matmulnbits takes f32 scales; a f16 export is widened once, here.
            std::vector<float> sc(size_t(w.N) * size_t(w.K / w.block));
            for (size_t k = 0; k < sc.size(); ++k) sc[k] = scale_at(scales, k, w.scale_dtype);
            std::vector<uint8_t> zp;
            if (zeros != nullptr) zp.assign(zeros, zeros + size_t(w.N) * size_t((w.K / w.block) * w.bits + 7) / 8);
            const auto q = onebit::npu::pack_import::decode_matmulnbits(
                codes, sc.data(), zeros != nullptr ? zp.data() : nullptr, int(w.N), int(w.K), int(w.block));
            t.dtype = "Q4_1";
            t.bytes = to_q4_1(q);
            rep.q4_weights += 1;
        } else if (int8_f16) {
            t.dtype = "F16";
            t.bytes = to_f16(codes, scales, zeros, w.N, w.K, w.block, w.scale_dtype);
            rep.f16_weights += 1;
        } else {
            t.dtype = "Q8_0";
            t.bytes = to_q8_0(codes, scales, zeros, w.N, w.K, w.block, w.scale_dtype, &q8);
            rep.q8_weights += 1;
        }
        tensors.push_back(std::move(t));
    }
    for (const auto& p : m.passed) {
        onebit::hf2gguf::OutTensor t;
        t.name = p.gguf;
        const uint8_t* bytes = src.at(p.raw);
        uint64_t elem = 0;
        if (p.dtype == "FLOAT") {
            // llama.cpp keeps the norms it is given; every checkpoint route here writes them F32.
            t.dtype = "F32";
            elem = 4;
        } else if (p.dtype == "FLOAT16") {
            t.dtype = "F16";
            elem = 2;
        } else {
            throw std::runtime_error(p.onnx + ": a " + p.dtype + " tensor nothing quantises has no ggml type here");
        }
        if (p.transpose) {
            // ONNX MatMul weight [K, N] row-major -> ggml [ne0=K, ne1=N] with N rows of K.
            // `row_offset`/`rows` select the fused qkv_proj's q/k/v output rows.
            if (p.K <= 0 || p.N <= 0 || p.rows <= 0 || p.row_offset < 0 || p.row_offset + p.rows > p.N)
                throw std::runtime_error(p.onnx + ": bad MatMul transpose geometry");
            t.dims = {uint64_t(p.K), uint64_t(p.rows)};
            std::vector<char> out(static_cast<size_t>(uint64_t(p.K) * uint64_t(p.rows) * elem));
            const uint64_t srcN = static_cast<uint64_t>(p.N), K = static_cast<uint64_t>(p.K);
            for (uint64_t n = 0; n < static_cast<uint64_t>(p.rows); ++n) {
                const uint64_t src_col = static_cast<uint64_t>(p.row_offset) + n;
                for (uint64_t k = 0; k < K; ++k) {
                    const uint64_t si = (k * srcN + src_col) * elem;
                    const uint64_t di = (n * K + k) * elem;
                    std::memcpy(out.data() + di, bytes + si, static_cast<size_t>(elem));
                }
            }
            t.bytes = std::move(out);
        } else {
            for (auto it = p.dims.rbegin(); it != p.dims.rend(); ++it) t.dims.push_back(uint64_t(*it));
            t.bytes.assign(reinterpret_cast<const char*>(bytes), reinterpret_cast<const char*>(bytes) + p.bytes);
        }
        tensors.push_back(std::move(t));
    }

    onebit::hf2gguf::Options opt;
    opt.dir = dir;
    opt.out = out;
    opt.dtype = "bf16";
    opt.quant = "none";
    // engine#3859: higher-precision GenAI packages (Starling fp32 / xiaoyao fp16) ship no config.json;
    // synthesize the checkpoint metadata from genai_config + the graph geometry so the GGUF writer
    // stays the one conversion uses.
    std::error_code ec;
    if (!fs::exists(fs::path(dir) / "config.json", ec)) {
        nlohmann::json cfg;
        if (!m.hf_arch.empty()) cfg["architectures"] = nlohmann::json::array({m.hf_arch});
        cfg["model_type"] = m.model_type.empty() ? m.arch : m.model_type;
        cfg["num_hidden_layers"] = m.layers;
        cfg["hidden_size"] = m.hidden;
        cfg["num_attention_heads"] = m.heads;
        cfg["num_key_value_heads"] = m.kv_heads;
        cfg["head_dim"] = m.head_dim;
        if (m.intermediate > 0) cfg["intermediate_size"] = m.intermediate;
        cfg["rms_norm_eps"] = 1e-6;
        cfg["max_position_embeddings"] = m.context;
        cfg["rope_theta"] = m.rope_theta > 0.0 ? m.rope_theta : 10000.0;
        cfg["vocab_size"] = m.vocab;
        cfg["tie_word_embeddings"] = true;
        cfg["torch_dtype"] = "float32";
        // The token ids the package's own genai_config.json states (bos 151643 for Qwen3; the
        // tokenizer_config.json alone leaves bos at the writer's default 0).
        std::ifstream gin(fs::path(dir) / "genai_config.json");
        if (gin) {
            nlohmann::json gj;
            gin >> gj;
            if (gj.contains("model") && gj["model"].is_object()) {
                for (const char* k : {"bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"})
                    if (gj["model"].contains(k)) cfg[k] = gj["model"][k];
            }
        }
        opt.config_json = cfg.dump();
    }
    const auto r = onebit::hf2gguf::write_tensors(opt, m.arch, std::move(tensors), m.rope_theta);
    rep.tensors = r.tensors;
    rep.bytes = r.data_bytes;
    rep.q8_blocks = q8.exact_blocks + q8.requantised_blocks;
    rep.q8_blocks_exact = q8.exact_blocks;
    rep.q8_blocks_requantised = q8.requantised_blocks;
    rep.q8_worst_delta = q8.worst_delta;
    return rep;
}

int run(int argc, char** argv) {
    std::string dir, out;
    bool int8_f16 = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            std::printf("usage: 1bit onnx2gguf <genai package dir> [--out FILE.gguf]\n"
                        "\n"
                        "  Repacks an ORT GenAI text-generation package (genai_config.json + the decoder's\n"
                        "  .onnx, int4/int8 MatMulNBits weights) into a GGUF the normal route loads: a\n"
                        "  4-bit weight keeps its codes in Q4_1 (d = the block scale, m = -zero*scale, so\n"
                        "  the code IS the quantised value), an 8-bit one goes to Q8_0 at block 32 (every\n"
                        "  code kept where `code - zero` fits an int8, re-quantised to that block's own\n"
                        "  amax/127 where it does not, and both counts are printed), and every other\n"
                        "  tensor is copied unchanged. No ONNX Runtime is linked and no device is opened\n"
                        "  (engine#3859).\n");
            return 0;
        }
        if (a == "--int8") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "1bit onnx2gguf: --int8 needs a value (q8_0 or f16)\n");
                return 2;
            }
            const std::string v = argv[++i];
            if (v == "f16") int8_f16 = true;
            else if (v != "q8_0") {
                std::fprintf(stderr, "1bit onnx2gguf: --int8 %s is not q8_0 or f16\n", v.c_str());
                return 2;
            }
        } else if (a == "--out" || a == "-o") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "1bit onnx2gguf: --out needs a value\n");
                return 2;
            }
            out = argv[++i];
        } else if (!a.empty() && a[0] != '-') {
            dir = a;
        } else {
            std::fprintf(stderr, "1bit onnx2gguf: unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (dir.empty()) {
        std::fprintf(stderr, "usage: 1bit onnx2gguf <genai package dir> [--out FILE.gguf]\n");
        return 2;
    }
    if (out.empty()) {
        std::string base = dir;
        while (!base.empty() && base.back() == '/') base.pop_back();
        const size_t slash = base.find_last_of('/');
        out = (slash == std::string::npos ? base : base.substr(slash + 1)) + ".gguf";
    }
    try {
        const Report r = repack(dir, out, int8_f16);
        std::printf("1bit onnx2gguf: %s -> %s (%llu tensors, %.1f MB, %s)\n", dir.c_str(), out.c_str(),
                    static_cast<unsigned long long>(r.tensors),
                    static_cast<double>(r.bytes) / (1024.0 * 1024.0), r.arch.c_str());
        std::printf("  Q4_1 %llu weight(s), codes kept (the only rounding is the f16 (d, m) pair)\n",
                    static_cast<unsigned long long>(r.q4_weights));
        if (r.f16_weights) std::printf("  F16 %llu 8-bit weight(s) (exact to the half-precision bound)\n", static_cast<unsigned long long>(r.f16_weights));
        std::printf("  Q8_0 %llu weight(s): %llu of %llu blocks keep every code (d = s), %llu re-quantised "
                    "(d = amax/127), worst |dn| / max|w| %.2e\n",
                    static_cast<unsigned long long>(r.q8_weights),
                    static_cast<unsigned long long>(r.q8_blocks_exact),
                    static_cast<unsigned long long>(r.q8_blocks),
                    static_cast<unsigned long long>(r.q8_blocks_requantised), r.q8_worst_delta);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "1bit onnx2gguf: %s\n", e.what());
        return 1;
    }
}

}  // namespace onebit::onnx::repack