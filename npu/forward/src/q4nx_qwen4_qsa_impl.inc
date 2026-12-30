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
// Qwen4 single-sequence text decode and prefill. The caller sets cur_layer_ and loads l.
#include "q4nx_qwen4_qsa.h"
#include <climits>
#include <map>
#include <mutex>

namespace {
struct QsaLayer {
    q4nx::QsaState state;
    std::vector<float> wq, wk;
};

// Different forwards may run concurrently. Each forward owns one sequence.
std::vector<QsaLayer>& qsa_layers(const Q4nxNpuForward* owner) {
    static std::mutex mutex;
    static std::map<const Q4nxNpuForward*, std::vector<QsaLayer>> layers;
    std::lock_guard<std::mutex> lock(mutex);
    return layers[owner];
}
} // namespace

bool Q4nxNpuForward::load_qsa_weights() {
    auto& layers = qsa_layers(this);
    layers.clear();
    const int H = c_.H, d = sem_.indexer_head_dim, heads = sem_.indexer_n_heads;
    const int pool = sem_.indexer_compress_ratio, budget = sem_.indexer_budget;
    if (H <= 0 || d <= 0 || heads <= 0 || heads > INT_MAX / d || sem_.indexer_kv_heads != 1 ||
        pool <= 1 || budget < pool || budget % pool || sem_.rotary_dim < 0 ||
        sem_.rotary_dim > d || sem_.rotary_dim % 2 || !(sem_.rope_theta > 0)) {
        err_ = "QSA: invalid indexer geometry (requires one index KV head)";
        return false;
    }
    std::vector<QsaLayer> loaded(c_.NL);
    for (int l = 0; l < (int)c_.NL; ++l) {
        if (l < sem_.n_layer_types && sem_.layer_types[l] != Q4NX_LAYER_FULL) continue;
        auto& layer = loaded[l];
        auto& s = layer.state;
        s.idx_dim = d;
        s.n_idx_heads = heads;
        s.idx_kv_heads = sem_.indexer_kv_heads;
        s.kpool = pool;
        s.top_k = budget;
        const std::string prefix = "model.layers." + std::to_string(l) + ".self_attn.indexer.";
        auto read = [&](const char* suffix, int rows, int cols, std::vector<float>& w) {
            const std::string name = prefix + suffix;
            TensorDesc* t = model_tensor_by_name(mw_, name.c_str());
            if (t && (!strcmp(t->dtype, "BF16") || !strcmp(t->dtype, "F32"))) {
                if (hc_decode_f32(mw_, t, (size_t)rows * cols, w)) return true;
            } else if (t && cols == H) {
                const auto* raw = model_tensor_data(mw_, t);
                w.resize((size_t)rows * cols);
                if (raw && !dequant_any(raw, t->data_size, rows, cols, w.data(), t)) return true;
            }
            err_ = "QSA: missing or invalid " + name;
            return false;
        };
        if (!read("index_q_proj.weight", heads * d, H, layer.wq) ||
            !read("index_k_proj.weight", d, H, layer.wk) ||
            !read("q_layernorm.weight", d, 1, s.index_q_norm) ||
            !read("k_layernorm.weight", d, 1, s.index_k_norm)) return false;
    }
    layers.swap(loaded);
    return true;
}

bool Q4nxNpuForward::qsa_step(int l, const std::vector<float>& xn, int pos, std::vector<float>& out, int rows) {
    auto& layers = qsa_layers(this);
    const int H = c_.H, nh = c_.NH;
    auto fail = [&](const char* msg) { err_ = std::string("QSA: ") + msg; return false; };
    if ((size_t)l >= layers.size() || layers[l].wq.empty() || cur_layer_ != l ||
        rows <= 0 || xn.size() != (size_t)H * rows || pos < 0 || pos > INT_MAX - rows) return fail("invalid layer or input");
    auto& layer = layers[l];
    auto& s = layer.state;
    const int iq = idx_of(Q4NX_DESIGN_QKV), io = idx_of(Q4NX_DESIGN_O);
    if (iq < 0 || io < 0 || nh <= 0 || !attn_gate_) return fail("missing gated attention design");
    const auto& g = designs_[iq];
    const auto& o = designs_[io];
    const int nq = g.q_rows / 2, hd = nq / nh, nk = g.k_rows;
    if (hd <= 0 || 2 * nh * hd != g.q_rows || nk <= 0 || nk % hd || nk != g.v_rows ||
        nh % (nk / hd) || sem_.rotary_dim > hd) return fail("invalid GQA geometry");
    const int nkv = nk / hd;
    if ((size_t)l >= kcache_.size() || (size_t)l >= vcache_.size() ||
        kcache_[l].size() != (size_t)pos * nk || vcache_[l].size() != (size_t)pos * nk)
        return fail("expected sequential text KV cache");
    if (!pos) {
        s.k_pool.clear();
        s.n_blocks = s.k_raw_count = 0;
    }
    if (s.n_blocks * s.kpool + s.k_raw_count != pos) return fail("indexer and KV out of sync");

    // The packer deinterleaves per-head Q/gate into [Q | gate | K | V].
    const bool pb = xd_ && xd_->pb16i();
    auto project_rows = [&](int role, const float* input, int input_width, const float* weights,
                            std::vector<float>& result, int key, const char* tag) {
        const auto& design = designs_[role];
        if (onebit::npu::row_stride(design.real_k, design.K) != input_width)
            return fail("invalid projection input stride");
        if (rows == 1)
            npu_gemm(role, input, design.K, design.N, weights, result, key, tag, design.real_k);
        else
            npu_gemm_rows(role, input, rows, design.K, design.N, weights, result, key, tag, design.real_k);
        if (!err_.empty()) return false;
        if (result.size() < (size_t)rows * design.N) return fail("short projection");
        return true;
    };
    std::vector<float> qkv;
    int stride = g.N;
    if (pb && xd_->role_split_qhalf() >= 0) {
        const int qr = xd_->role_split_qhalf(), kr = xd_->role_split_kv();
        if (kr < 0) return fail("missing split KV design");
        stride = 2 * (nq + nk);
        qkv.resize((size_t)rows * stride);
        int offset = 0;
        auto append = [&](int role, int key, const char* tag, int width) {
            const auto& a = designs_[role];
            std::vector<float> part;
            if (!project_rows(role, xn.data(), H, nullptr, part, key, tag)) return false;
            if (a.N < width) return fail("short split projection");
            for (int m = 0; m < rows; ++m)
                std::copy_n(part.data() + (size_t)m * a.N, width, qkv.data() + (size_t)m * stride + offset);
            offset += width;
            return true;
        };
        if (!append(qr, 10, "attn_q_h0", nq) || !append(qr, 11, "attn_q_h1", nq) ||
            !append(kr, 12, "attn_k", nk) || !append(kr, 13, "attn_v", nk)) return false;
    } else {
        Q4nxProjections p{};
        p.q = wq_.data(); p.k = wk_.data(); p.v = wv_.data();
        if (!pb && !weight_cached(0) && q4nx_assemble_B(&g, &p, B_.data())) return fail("assemble QKV");
        if (!project_rows(iq, xn.data(), H, B_.data(), qkv, 0, "attn_qkv")) return false;
    }
    if (stride < 2 * (nq + nk)) return fail("short QKV projection");

    // Project once, but append keys, pool blocks and select visible positions in
    // causal order. Computing a mask after all M appends would leak future rows.
    std::vector<float> contexts((size_t)rows * nq);
    for (int m = 0; m < rows; ++m, ++pos) {
        const float* row = qkv.data() + (size_t)m * stride;
        const float* hidden = xn.data() + (size_t)m * H;
        const float* gate = row + nq;
        std::vector<float> qkv_use(row, row + nq);
        qkv_use.insert(qkv_use.end(), gate + nq, gate + nq + 2 * nk);

        // q_out stops attention after Q/K normalization, RoPE and the normal KV append.
        std::vector<float> q, ctx(nq, 0.0f);
        if (!attention(qkv_use, pos, nullptr, ctx, hd, nkv, sem_.rope_theta, sem_.rotary_dim,
                       sem_.proportional_rope, 0, l, true, 0, &q)) return fail("KV append");

        auto project = [&](const std::vector<float>& w) {
            std::vector<float> y(w.size() / H);
            for (size_t i = 0; i < y.size(); ++i)
                y[i] = q4nx_attn::dot(w.data() + i * H, hidden, H);
            return y;
        };
        const auto iqry = project(layer.wq), ikey = project(layer.wk);
        q4nx::qsa_append_key(s, ikey.data(), pos, sem_.rope_theta, sem_.rotary_dim, sem_.eps);
        std::vector<float> mask(pos + 1);
        int total = 0;
        q4nx::qsa_mask(s, iqry.data(), s.n_idx_heads, mask.data(), &total);

        // One selection for all heads. Omit -inf logits, which have zero softmax mass.
        std::vector<int> visible;
        for (int t = 0; t < total; ++t)
            if (std::isfinite(mask[t])) visible.push_back(t);
        const float scale = sem_.attn_scaling_one ? 1.0f :
            1.0f / std::sqrt(sem_.query_pre_attn_scalar > 0 ? sem_.query_pre_attn_scalar : (float)hd);
        std::vector<float> scores(visible.size());
        for (int h = 0; h < nh; ++h) {
            const int kh = h / (nh / nkv);
            const float* keys = kcache_[l].data() + kh * hd;
            const float* values = vcache_[l].data() + kh * hd;
            float mx = -INFINITY;
            for (size_t i = 0; i < visible.size(); ++i) {
                const int t = visible[i];
                scores[i] = q4nx_attn::dot(q.data() + h * hd, keys + (size_t)t * nk, hd) * scale + mask[t];
                mx = std::max(mx, scores[i]);
            }
            float sum = 0;
            for (float& x : scores) { x = std::exp(x - mx); sum += x; }
            const float inv = 1.0f / sum;
            for (size_t i = 0; i < visible.size(); ++i)
                q4nx_attn::saxpy(scores[i] * inv, values + (size_t)visible[i] * nk, ctx.data() + h * hd, hd);
        }
        for (int i = 0; i < nq; ++i) ctx[i] *= 1.0f / (1.0f + expf(-gate[i]));
        apply_head_gate(l, hidden, ctx.data(), hd);
        std::copy(ctx.begin(), ctx.end(), contexts.begin() + (size_t)m * nq);
    }
    Q4nxProjections p{};
    p.o = wo_.data();
    if (!pb && !weight_cached(1) && q4nx_assemble_B(&o, &p, B_.data())) return fail("assemble O");
    if (!project_rows(io, contexts.data(), nq, B_.data(), out, 1, "attn_output")) return false;
    if (o.N < H) return fail("short output projection");
    if (o.N != H) {
        for (int m = 1; m < rows; ++m)
            std::memmove(out.data() + (size_t)m * H, out.data() + (size_t)m * o.N, H * sizeof(float));
        out.resize((size_t)rows * H);
    }
    return true;
}
