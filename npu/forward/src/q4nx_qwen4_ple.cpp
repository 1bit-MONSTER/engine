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
#include "q4nx_qwen4_ple.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <cstring>

namespace q4nx {
namespace {

// IEEE half -> float (the Q8_0 block scale; bf16's shift-by-16 is NOT the half decoder).
float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = (std::uint32_t)(h & 0x8000u) << 16;
    std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t mant = h & 0x3FFu;
    std::uint32_t f;
    if (exp == 0) {
        if (!mant) {
            f = sign;
        } else {                                  // subnormal: normalise
            int e = -1;
            do { mant <<= 1; ++e; } while (!(mant & 0x400u));
            f = sign | (std::uint32_t)(127 - 15 - e) << 23 | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 0x1F) {
        f = sign | 0x7F800000u | (mant << 13);    // inf / nan
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

void rms_norm(float* x, const std::vector<float>& weight, float eps) {
    const float ss = std::inner_product(x, x + weight.size(), x, 0.0f);
    const float inv = 1.0f / std::sqrt(ss / weight.size() + eps);
    for (std::size_t i = 0; i < weight.size(); ++i) {
        x[i] = x[i] * inv * weight[i];
    }
}

} // namespace

void ple_table_row(const PleState& s, std::uint64_t row, int width, float* dst) {
    if (s.tables[0]) {
        std::copy_n(s.tables[0] + row * std::size_t(width), std::size_t(width), dst);
        return;
    }
    if (!s.table_q8 || row >= s.table_rows || width <= 0 || (width % 32) != 0) {
        throw std::invalid_argument("invalid PLE table row read");
    }
    const std::uint8_t* p = s.table_q8 + row * std::size_t(width) / 32 * 34;
    for (int b = 0; b < width / 32; ++b) {
        // GGUF Q8_0 block: IEEE half d (2 bytes), then 32 int8 quants.
        std::uint16_t bits;
        std::memcpy(&bits, p + b * 34, 2);
        const float d = half_to_float(bits);
        const std::int8_t* q = reinterpret_cast<const std::int8_t*>(p + b * 34 + 2);
        for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * float(q[i]);
    }
}

void ple_step(PleState& s, const int* past, int n_past, int token, int pos, float* out,
              float* gate_out) {
    if (!out || !s.hidden || n_past < 0 || (!past && n_past) || pos < 0 ||
        (pos != 0 && pos != s.next_pos)) {
        throw std::invalid_argument("PLE needs a residual, output and consecutive positions");
    }
    if (s.ngram < 2 || s.ngram > 8 || s.heads < 1 || s.heads > 64 / (s.ngram - 1) ||
        s.H <= 0 || s.embed_dim <= 0 || s.conv_k <= 0 || !(s.eps > 0)) {
        throw std::invalid_argument("invalid PLE geometry");
    }
    const std::size_t groups = s.ngram - 1;
    const std::size_t count = groups * s.heads;
    const std::size_t H = s.H, E = s.embed_dim, K = s.conv_k;
    const std::size_t span = (K - 1) * s.ngram;
    if (E % count || s.tables.size() != 1 || (!s.tables[0] && !s.table_q8) ||
        s.layer_multipliers.size() != groups + 1 || s.head_offsets.size() != count ||
        s.head_vocab_sizes.size() != count || s.key_w.size() != H * E ||
        s.proj_w.size() != H * E || s.conv_w.size() != H * K ||
        s.norm_key_w.size() != H || s.norm_query_w.size() != H || s.norm_w.size() != H ||
        (pos && s.conv_hist.size() != span * H)) {
        throw std::invalid_argument("inconsistent PLE weights or history");
    }

    // llm_graph_input_ple::set_input. Each longer hash extends the preceding
    // unsigned 64-bit XOR. Only predecessor EOS cuts the current window.
    if (!past) {
        past = s.hist.data();
        n_past = static_cast<int>(s.hist.size());
    }
    n_past = pos == 0 ? 0 : n_past;
    const std::size_t width = E / count;
    std::vector<float> emb(E);
    std::uint64_t mixed = token * s.layer_multipliers[0];
    bool cut = false;
    for (int j = 1; j < s.ngram; ++j) {
        const int t = j <= n_past ? past[n_past - j] : -1;
        cut = cut || t < 0 || t == s.eos_token_id;
        mixed ^= (cut ? s.eos_token_id : t) * s.layer_multipliers[j];
        for (int g = 0; g < s.heads; ++g) {
            const int h = (j - 1) * s.heads + g;
            const auto vocab = s.head_vocab_sizes[h];
            if (!vocab || std::uint64_t(s.head_offsets[h]) + vocab > INT32_MAX) {
                throw std::invalid_argument("invalid PLE head range");
            }
            const auto row = s.head_offsets[h] + mixed % vocab;
            ple_table_row(s, row, int(width), emb.data() + h * width);
        }
    }
    std::vector<int> tail;
    for (int j = std::min(n_past, s.ngram - 2); j > 0; --j) {
        tail.push_back(past[n_past - j]);
    }
    tail.push_back(token);
    s.hist.swap(tail);

    // build_ple, restricted to one independent HC group.
    std::vector<float> key(H), query(s.hidden, s.hidden + H);
    for (std::size_t i = 0; i < H; ++i) {
        key[i] = std::inner_product(emb.begin(), emb.end(), s.key_w.data() + i * E, 0.0f);
        out[i] = std::inner_product(emb.begin(), emb.end(), s.proj_w.data() + i * E, 0.0f);
    }
    rms_norm(key.data(), s.norm_key_w, s.eps);
    rms_norm(query.data(), s.norm_query_w, s.eps);
    const float score = std::inner_product(key.begin(), key.end(), query.begin(), 0.0f)
                      * (1.0f / std::sqrt(float(H)));
    const float sign = (score > 0) - (score < 0);
    const float gate = 1.0f / (1.0f + std::exp(-sign * std::sqrt(std::max(std::abs(score), 1e-6f))));
    if (gate_out) *gate_out = gate;
    for (std::size_t i = 0; i < H; ++i) {
        out[i] *= gate;
    }
    std::vector<float> x(out, out + H);
    rms_norm(x.data(), s.norm_w, s.eps);

    // The oldest tap reads the slot we are about to overwrite. EOS affects
    // only the hash. Position zero starts a zero-padded convolution.
    if (pos == 0) s.conv_hist.assign(span * H, 0.0f);
    for (std::size_t i = 0; i < H; ++i) {
        float sum = 0;
        for (std::size_t k = 0; k + 1 < K; ++k) {
            const std::size_t slot = (pos + k * s.ngram) % span;
            sum += s.conv_w[i * K + k] * s.conv_hist[slot * H + i];
        }
        sum += s.conv_w[i * K + K - 1] * x[i];
        out[i] += sum / (1.0f + std::exp(-sum));
    }
    if (span) std::copy(x.begin(), x.end(), s.conv_hist.data() + (pos % span) * H);
    s.next_pos = std::int64_t(pos) + 1;
}

} // namespace q4nx
