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
// audio_exec.cpp -- the host f32 executor for an audio pack's graph (see audio_exec.h for the contract).

#include "audio_exec.h"
#include "forward/include/file_create.h"   // engine#3864: dumps take 0600 and refuse a symlink (file_create_check)
#include "audio_parallel.h"

#include <cmath>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <cstdlib>
#include <limits>
#include <stdexcept>

#include "forward/include/audio_ops.h"
#include "file_map.h"
#include "path_guard.h"

namespace onebit::npu::pack_import {
// engine#1783: this TU is compiled TWICE -- once at the tree's own flags and once with -mavx2 -- and the two
// flavours are told apart only by this inline namespace, so every symbol mangles differently and both link.
// The 1.25x measured on this box is a WHOLE-TU effect (every elementwise/softmax/transpose loop, not just the
// four-row GEMM: a per-function clone of that alone measured 1.010x). See onebit_audio_exec_* in CMakeLists.
#ifndef ONEBIT_AUDIO_TU_SUFFIX
#define ONEBIT_AUDIO_TU_SUFFIX base
#endif
#define ONEBIT_JOIN2(a, b) a##b
#define ONEBIT_JOIN(a, b) ONEBIT_JOIN2(a, b)
inline namespace ONEBIT_JOIN(tu_, ONEBIT_AUDIO_TU_SUFFIX) {
namespace {

struct Tensor {
    std::vector<int64_t> dims;
    std::vector<float> data;      // f32 payload
    std::vector<int64_t> i64;     // int64 payload (tokens, indices, shapes); exactly one of the two is used
    std::vector<uint8_t> b;       // bool payload (a mask)
    size_t count() const { return i64.empty() ? (b.empty() ? data.size() : b.size()) : i64.size(); }
};

size_t nelem(const std::vector<int64_t>& d) {
    size_t n = 1;
    for (int64_t v : d) n *= size_t(v < 0 ? 0 : v);
    return n;
}

[[noreturn]] void fail(const std::string& why) { throw std::runtime_error(why); }

// numpy-style right-aligned broadcast of `small` against `big`; returns the result dims and, per output index, the source
// index. Only the two forms this graph uses: equal, or `small` has trailing dims of 1/size and fewer ranks.
struct Broadcast {
    std::vector<int64_t> dims;
    std::vector<size_t> stride_big, stride_small;   // 0 where the axis is broadcast
};

Broadcast plan_broadcast(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    Broadcast p;
    const size_t r = std::max(a.size(), b.size());
    p.dims.assign(r, 1);
    p.stride_big.assign(r, 0);
    p.stride_small.assign(r, 0);
    for (size_t i = 0; i < r; ++i) {
        const int64_t da = (i < r - a.size()) ? 1 : a[i - (r - a.size())];
        const int64_t db = (i < r - b.size()) ? 1 : b[i - (r - b.size())];
        if (da != db && da != 1 && db != 1) fail("broadcast mismatch " + std::to_string(da) + " vs " + std::to_string(db));
        p.dims[i] = da == 1 ? db : da;
    }
    size_t sb = 1, ss = 1;
    for (size_t i = r; i-- > 0;) {
        const int64_t da = (i < r - a.size()) ? 1 : a[i - (r - a.size())];
        const int64_t db = (i < r - b.size()) ? 1 : b[i - (r - b.size())];
        p.stride_big[i] = da == 1 ? 0 : sb;
        p.stride_small[i] = db == 1 ? 0 : ss;
        sb *= size_t(da);
        ss *= size_t(db);
    }
    return p;
}

// Flat index into `src` for the right-aligned broadcast of `src` against an output of dims `od` at multi-index `idx`.
// numpys rule: a missing or unit axis is read as index 0.
size_t bcast_index(const std::vector<int64_t>& od, const std::vector<int64_t>& src, const std::vector<size_t>& idx) {
    size_t off = 0, stride = 1;
    for (size_t i = src.size(); i-- > 0;) {
        const size_t from_right = src.size() - i;            // 1 = last axis
        const size_t oi = od.size() - from_right;            // the output axis it aligns with
        const int64_t d = src[i];
        const size_t k = (oi < od.size() && d != 1) ? idx[oi] : 0;
        off += k * stride;
        stride *= size_t(d);
    }
    return off;
}

// Elements per parallel unit of the elementwise loops below: large enough that a unit is not dominated by the fork, small
// enough that a [1, 1500, 768] activation splits into ~70 units.
constexpr size_t kElemUnit = 16384;

// engine#2366: one row (the output's last axis) at a time, the row's source offsets computed once from its index and then
// stepped by the last-axis strides, rows split over threads. Each element is still the one float operation of the serial
// loop on the same two operands, so the result is bit-identical at any thread count (tests/audio_parallel_test.cpp).
template <typename Op>
void broadcast_rows(const Tensor& a, const Tensor& b, const Broadcast& p, Tensor* out, Op op) {
    const size_t rank = p.dims.size();
    const size_t width = rank == 0 ? 1 : size_t(p.dims[rank - 1]);
    const size_t rows = width == 0 ? 0 : out->data.size() / width;
    const size_t sa = rank == 0 ? 0 : p.stride_big[rank - 1], sb = rank == 0 ? 0 : p.stride_small[rank - 1];
    const size_t rows_per_unit = std::max<size_t>(1, kElemUnit / std::max<size_t>(1, width));
    const float* ad = a.data.data();
    const float* bd = b.data.data();
    float* od = out->data.data();
    parallel_units((rows + rows_per_unit - 1) / rows_per_unit, [&](size_t u) {
        const size_t r0 = u * rows_per_unit, r1 = std::min(rows, r0 + rows_per_unit);
        for (size_t row = r0; row < r1; ++row) {
            size_t ia = 0, ib = 0, rem = row;
            for (size_t d = rank > 0 ? rank - 1 : 0; d-- > 0;) {   // the row's index on every axis but the last
                const size_t i = rem % size_t(p.dims[d]);
                rem /= size_t(p.dims[d]);
                ia += i * p.stride_big[d];
                ib += i * p.stride_small[d];
            }
            float* o = od + row * width;
            // A last-axis stride of 0 (a scalar, a column) is one value for the whole row: read it once, which lets the
            // loop vectorise (scalar Mul on 1x1500x3072, one thread: 1.39 -> 0.6 ms). Same operation per element.
            if (sb == 0) {
                const float y = bd[ib];
                for (size_t j = 0; j < width; ++j) o[j] = op(ad[ia + j * sa], y);
            } else if (sa == 0) {
                const float x = ad[ia];
                for (size_t j = 0; j < width; ++j) o[j] = op(x, bd[ib + j * sb]);
            } else {
                for (size_t j = 0; j < width; ++j) o[j] = op(ad[ia + j * sa], bd[ib + j * sb]);
            }
        }
    });
}

// engine#2366: equal dims (residual adds, the GELU chain) and a scalar operand need no index arithmetic at all, so they
// take a flat loop (#2383: 66.76 -> 7.10 ms for Add/Mul/Div on 1x1500x3072). Every other broadcast takes the row loop
// above. Both split over the executor's threads in kElemUnit ranges or row blocks, and each element is the serial loop's
// one float operation on the same operands, so the output is bit-identical at any thread count.
template <typename Op>
void broadcast_apply(const Tensor& a, const Tensor& b, const Broadcast& p, Tensor* out, Op op) {
    const size_t n = out->data.size();
    const float* ad = a.data.data();
    const float* bd = b.data.data();
    float* od = out->data.data();
    const bool equal = a.dims == p.dims && b.dims == p.dims;
    if (equal || b.data.size() == 1) {
        parallel_units((n + kElemUnit - 1) / kElemUnit, [&](size_t u) {
            const size_t i1 = std::min(n, (u + 1) * kElemUnit);
            if (equal) {
                for (size_t i = u * kElemUnit; i < i1; ++i) od[i] = op(ad[i], bd[i]);
            } else {
                const float y = bd[0];
                for (size_t i = u * kElemUnit; i < i1; ++i) od[i] = op(ad[i], y);
            }
        });
        return;
    }
    broadcast_rows(a, b, p, out, op);
}

// engine#3864: an operand can arrive as int64 (a shape) or bool (a mask built from `<`), and an arithmetic op over
// it is the cast to float the graph would have written explicitly. Materializing it here keeps every caller --
// Add/Sub/Mul/Div, and Pow which shares this -- from reading an empty `data` buffer as if it were payload, which
// is what a segfault three nodes downstream of the real mistake looked like.
Tensor as_f32(const Tensor& t) {
    if (!t.data.empty()) return t;
    Tensor c;
    c.dims = t.dims;
    c.data.resize(t.count(), 0.0f);
    if (!t.i64.empty())
        for (size_t i = 0; i < t.i64.size(); ++i) c.data[i] = float(t.i64[i]);
    else
        for (size_t i = 0; i < t.b.size(); ++i) c.data[i] = float(t.b[i]);
    return c;
}

void broadcast_binary(const Tensor& a_in, const Tensor& b_in, const std::string& op, Tensor* out) {
    const Tensor a_copy = a_in.data.empty() ? as_f32(a_in) : Tensor();
    const Tensor b_copy = b_in.data.empty() ? as_f32(b_in) : Tensor();
    const Tensor& a = a_in.data.empty() ? a_copy : a_in;
    const Tensor& b = b_in.data.empty() ? b_copy : b_in;
    const Broadcast p = plan_broadcast(a.dims, b.dims);
    out->dims = p.dims;
    out->data.resize(nelem(p.dims));
    if (op == "Add") broadcast_apply(a, b, p, out, [](float x, float y) { return x + y; });
    else if (op == "Sub") broadcast_apply(a, b, p, out, [](float x, float y) { return x - y; });
    else if (op == "Mul") broadcast_apply(a, b, p, out, [](float x, float y) { return x * y; });
    else broadcast_apply(a, b, p, out, [](float x, float y) { return x / y; });
}

// y[i] = f(x[i]) over kElemUnit-sized ranges on the executor's threads (engine#2366); per element the serial arithmetic.
template <typename Fn>
void map_elements(const std::vector<float>& x, std::vector<float>* y, Fn f) {
    y->resize(x.size());
    const float* xd = x.data();
    float* yd = y->data();
    const size_t n = x.size();
    parallel_units((n + kElemUnit - 1) / kElemUnit, [&](size_t u) {
        const size_t i1 = std::min(n, (u + 1) * kElemUnit);
        for (size_t i = u * kElemUnit; i < i1; ++i) yd[i] = f(xd[i]);
    });
}

std::vector<int64_t> dims_of(const OnnxInit& t) { return t.dims; }

// Copies an initializer to f32, following external_data into the pack's side file when the bytes are not inline.
void load_init_f32(const OnnxGraphInfo& g, const OnnxInit& t, Tensor* dst) {
    const uint8_t* src = t.raw;
    size_t len = t.raw_len;
    size_t size = 0;
    std::string why;
    const uint8_t* mapped = nullptr;
    if (!t.location.empty()) {
        // pack content: a relative path that cannot leave the graph's directory, or a refusal (path_guard.h)
        const std::optional<std::string> side = pack_file_path(g.dir, t.location);
        if (!side) fail("external_data " + t.location + ": location escapes the pack directory");
        mapped = map_file(*side, size, &why);
        if (mapped == nullptr) fail("external_data " + t.location + ": " + why);
        const uint64_t off = t.offset, want = t.length;
        if (off > size || want > size - off) fail("external_data " + t.location + ": range past the end");
        src = mapped + off;
        len = size_t(want);
        if (len == 0) len = size_t(size - off);
    }
    if (src == nullptr) fail("initializer '" + t.name + "' has no data");
    const size_t n = nelem(t.dims);
    if (t.dtype == 7) {   // INT64 -- indices and shape operands; the payload stays integer
        dst->i64.assign(n, 0);
        if (len < n * 8) fail("int64 initializer '" + t.name + "' is short");
        std::memcpy(dst->i64.data(), src, n * 8);
        if (mapped != nullptr) unmap_file(mapped, size);
        return;
    }
    dst->data.assign(n, 0.0f);
    if (t.dtype == 1) {   // FLOAT
        if (len < n * 4) fail("initializer '" + t.name + "' is short: " + std::to_string(len) + " < " + std::to_string(n * 4));
        std::memcpy(dst->data.data(), src, n * 4);
    } else if (t.dtype == 10) {  // FLOAT16
        if (len < n * 2) fail("f16 initializer '" + t.name + "' is short");
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, src + i * 2, 2);
            const uint32_t sign = uint32_t(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
            uint32_t bits;
            if (exp == 0) {
                bits = sign | (man ? (uint32_t(127 - 15) << 23) + (man << 13) : 0);
            } else if (exp == 31) {
                bits = sign | 0x7f800000u | (man << 13);
            } else {
                bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
            }
            std::memcpy(&dst->data[i], &bits, 4);
        }
    } else {
        fail("initializer '" + t.name + "' has dtype " + std::to_string(t.dtype) + ", which this executor does not load");
    }
    if (mapped != nullptr) unmap_file(mapped, size);
}

void load_init_i64(const OnnxGraphInfo& g, const OnnxInit& t, std::vector<int64_t>* dst) {
    const uint8_t* src = t.raw;
    size_t len = t.raw_len;
    size_t size = 0;
    std::string why;
    const uint8_t* mapped = nullptr;
    if (!t.location.empty()) {
        // pack content: a relative path that cannot leave the graph's directory, or a refusal (path_guard.h)
        const std::optional<std::string> side = pack_file_path(g.dir, t.location);
        if (!side) fail("external_data " + t.location + ": location escapes the pack directory");
        mapped = map_file(*side, size, &why);
        if (mapped == nullptr) fail("external_data " + t.location + ": " + why);
        if (t.offset > size || t.length > size - t.offset) fail("external_data range past the end");
        src = mapped + t.offset;
        len = size_t(t.length);
    }
    if (t.dtype != 7) fail("'" + t.name + "' is not INT64");
    const size_t n = nelem(t.dims);
    if (src == nullptr || len < n * 8) fail("int64 initializer '" + t.name + "' is short");
    dst->assign(n, 0);
    std::memcpy(dst->data(), src, n * 8);
    if (mapped != nullptr) unmap_file(mapped, size);
}

// engine#1783: the host GEMM's four-row inner loop, compiled twice and picked at run time. The box's own
// measurement (whisper-small encoder, 4 threads) is 1.269x min-over-repeats with AVX2+FMA over the SSE2
// baseline -- the loop is a plain `rr[j] += av * br[j]` reduction, so SSE2 gives 4-wide and AVX2+FMA 8-wide
// fused. It cannot be a build-wide flag: the compiler is chosen per repo, but the ISA is per box, and the
// appliance must keep running on whatever it is installed on (engine#2403).  ONEBIT_AUDIO_AVX2=0 forces the
// baseline, =1 requires AVX2+FMA (and fails loudly if the box has none), unset asks the CPU.
#define ONEBIT_HOST_GEMM_4ROWS_BODY \
    for (int64_t k = 0; k < K; ++k) { \
        const float v0 = a0[size_t(k)], v1 = a0[size_t(K) + size_t(k)]; \
        const float v2 = a0[size_t(2 * K) + size_t(k)], v3 = a0[size_t(3 * K) + size_t(k)]; \
        if ((v0 == 0.0f) && (v1 == 0.0f) && (v2 == 0.0f) && (v3 == 0.0f)) continue; \
        const float* br = bpp + size_t(k) * size_t(N); \
        for (int64_t j = 0; j < N; ++j) { \
            const float bv = br[j]; \
            r0[j] += v0 * bv; \
            r0[N + j] += v1 * bv; \
            r0[2 * N + j] += v2 * bv; \
            r0[3 * N + j] += v3 * bv; \
        } \
    }

void host_gemm_4rows_base(const float* a0, const float* bpp, float* r0, int64_t K, int64_t N) {
    ONEBIT_HOST_GEMM_4ROWS_BODY
}

// engine#1783: the same four-row body over columns [0, W) of B and R rows that are S floats apart, so one four-row unit
// can be split over threads by column (the incremental decode's single unit). Per element it is the body above: the
// same skip, the same multiply and add, the same k order.
#define ONEBIT_HOST_GEMM_4ROWS_COLS_BODY \
    for (int64_t k = 0; k < K; ++k) { \
        const float v0 = a0[size_t(k)], v1 = a0[size_t(K) + size_t(k)]; \
        const float v2 = a0[size_t(2 * K) + size_t(k)], v3 = a0[size_t(3 * K) + size_t(k)]; \
        if ((v0 == 0.0f) && (v1 == 0.0f) && (v2 == 0.0f) && (v3 == 0.0f)) continue; \
        const float* br = bpp + size_t(k) * size_t(S); \
        for (int64_t j = 0; j < W; ++j) { \
            const float bv = br[j]; \
            r0[j] += v0 * bv; \
            r0[S + j] += v1 * bv; \
            r0[2 * S + j] += v2 * bv; \
            r0[3 * S + j] += v3 * bv; \
        } \
    }

void host_gemm_4rows_cols_base(const float* a0, const float* bpp, float* r0, int64_t K, int64_t W, int64_t S) {
    ONEBIT_HOST_GEMM_4ROWS_COLS_BODY
}

#if defined(__x86_64__) && defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2")   // NOT fma: a fused multiply-add rounds once, the ordered SSE2 sum rounds twice
__attribute__((noinline)) void host_gemm_4rows_avx2(const float* a0, const float* bpp, float* r0, int64_t K, int64_t N) {
    ONEBIT_HOST_GEMM_4ROWS_BODY
}
__attribute__((noinline)) void host_gemm_4rows_cols_avx2(const float* a0, const float* bpp, float* r0, int64_t K, int64_t W,
                                                        int64_t S) {
    ONEBIT_HOST_GEMM_4ROWS_COLS_BODY
}
#pragma GCC pop_options
#endif

void (*host_gemm_4rows())(const float*, const float*, float*, int64_t, int64_t);
// The column-split body in the same flavour as host_gemm_4rows() picked.
void (*host_gemm_4rows_cols())(const float*, const float*, float*, int64_t, int64_t, int64_t) {
#if defined(__x86_64__) && defined(__GNUC__)
    static void (*pick)(const float*, const float*, float*, int64_t, int64_t, int64_t) =
        host_gemm_4rows() == &host_gemm_4rows_avx2 ? &host_gemm_4rows_cols_avx2 : &host_gemm_4rows_cols_base;
    return pick;
#else
    return &host_gemm_4rows_cols_base;
#endif
}

// The four-row body, if the box can run the fast one. Read once: the answer cannot change inside a process.
void (*host_gemm_4rows())(const float*, const float*, float*, int64_t, int64_t) {
#if defined(__x86_64__) && defined(__GNUC__)
    static void (*pick)(const float*, const float*, float*, int64_t, int64_t) = [] {
        const char* e = std::getenv("ONEBIT_AUDIO_AVX2");
        const bool fast = __builtin_cpu_supports("avx2");
        if (e != nullptr && e[0] == '1' && e[1] == '\0') {
            if (!fast) std::fprintf(stderr, "[audio] ONEBIT_AUDIO_AVX2=1 but this CPU has no AVX2: keeping the baseline\n");
            return fast ? &host_gemm_4rows_avx2 : &host_gemm_4rows_base;
        }
        if (e != nullptr && e[0] == '0' && e[1] == '\0') return &host_gemm_4rows_base;
        return fast ? &host_gemm_4rows_avx2 : &host_gemm_4rows_base;
    }();
    return pick;
#else
    return &host_gemm_4rows_base;
#endif
}

}  // namespace

namespace {


// engine#1783: MatMuls whose B is a rank-2 initializer and that read the same activation with the same K (whisper's q, k, v),
// keyed by the first one's 0-based index. The executor offers each group to the device as one product, and the device
// prefill walks the same groups, so both build the same key. Empty when ONEBIT_AUDIO_FUSE_QKV=0.
std::map<size_t, std::vector<size_t>> projection_groups(const OnnxGraphInfo& g,
                                                        const std::map<std::string, const OnnxInit*>& inits) {
    std::map<size_t, std::vector<size_t>> out;
    const char* fq = std::getenv("ONEBIT_AUDIO_FUSE_QKV");
    if (fq != nullptr && fq[0] == '0') return out;
    std::map<std::string, std::vector<size_t>> by_a;
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        const auto& m = g.nodes[i];
        if (m.op != "MatMul" || m.ins.size() < 2 || m.outs.empty() || inits.count(m.ins[1]) == 0) continue;
        if (inits.at(m.ins[1])->dims.size() != 2) continue;
        by_a[m.ins[0]].push_back(i);
    }
    for (auto& kv : by_a) {
        if (kv.second.size() < 2) continue;
        const int64_t k0 = inits.at(g.nodes[kv.second[0]].ins[1])->dims[0];
        bool same_k = true;
        for (size_t i : kv.second) same_k = same_k && inits.at(g.nodes[i].ins[1])->dims[0] == k0;
        if (same_k) out[kv.second[0]] = kv.second;
    }
    return out;
}

std::string projection_group_key(const OnnxGraphInfo& g, const std::vector<size_t>& members) {
    std::string key = "fused";
    for (size_t i : members) key += "|" + g.nodes[i].ins[1];
    return key;
}

bool run_graph_impl(const OnnxGraphInfo& g, std::map<std::string, Tensor> t, const std::string& out_name, AudioRunResult* out,
                    std::string* why, AudioGemm* dev = nullptr, DecoderStepCache* sc = nullptr,
                    const std::string& variant_input = std::string()) {
    try {

        std::map<std::string, const OnnxInit*> inits;
        for (const auto& ti : g.init_tensors) inits[ti.name] = &ti;

        auto need = [&](const std::string& name) -> const Tensor& {
            const auto it = t.find(name);
            if (it == t.end()) fail("node input '" + name + "' was never produced");
            return it->second;
        };
        auto init_f32 = [&](const std::string& name) -> const Tensor& {
            auto it = t.find(name);
            if (it != t.end()) return it->second;
            const auto ii = inits.find(name);
            if (ii == inits.end()) fail("'" + name + "' is neither a tensor nor an initializer");
            Tensor v;
            v.dims = dims_of(*ii->second);
            load_init_f32(g, *ii->second, &v);
            return t.emplace(name, std::move(v)).first->second;
        };

        // A node operand is either a tensor an earlier node produced or an initializer (a weight, an index vector, a
        // scalar attribute operand). `any_t` is the one spelling of that rule.
        auto any_t = [&](const std::string& name) -> const Tensor& {
            return t.count(name) != 0 ? need(name) : init_f32(name);
        };
        // engine#3864: a SHAPE operand (Shape/Reshape/Expand/ConstantOfShape targets, Range bounds) has to be read
        // as int64. `any_t` would materialize an int64 initializer through the f32 loader -- which reads the bytes
        // as floats and hands the op garbage -- so shape operands go through this instead, from a tensor an earlier
        // node produced or from the initializer's own i64 payload, with no payload load when only the dims are
        // needed.
        auto i64_operand = [&](const std::string& name, std::vector<int64_t>* vals, std::vector<int64_t>* dims,
                               const std::string& wheretxt) -> bool {
            auto ti = t.find(name);
            if (ti != t.end()) {
                if (dims != nullptr) *dims = ti->second.dims;
                if (vals != nullptr) {
                    if (!ti->second.i64.empty()) *vals = ti->second.i64;
                    else {
                        vals->clear();
                        for (float v : ti->second.data) vals->push_back(int64_t(v));
                        for (uint8_t v : ti->second.b) vals->push_back(int64_t(v));
                    }
                }
                return true;
            }
            auto ii = inits.find(name);
            if (ii == inits.end()) {
                fail(wheretxt + ": '" + name + "' is neither a tensor nor an initializer");
            }
            if (dims != nullptr) *dims = ii->second->dims;
            if (vals != nullptr) load_init_i64(g, *ii->second, vals);
            return true;
        };

        // ONEBIT_AUDIO_OP_TIMES=1 (engine#1783): wall time per op type over this graph, printed once at the end, so a
        // host split ("Conv 3.74 s, Softmax 2.56 s") is read from the executor that runs the window rather than inferred.
        const char* ot = std::getenv("ONEBIT_AUDIO_OP_TIMES");
        const bool op_times = ot != nullptr && ot[0] != '\0' && ot[0] != '0';
        std::map<std::string, std::pair<double, long>> op_ms;   // op -> (ms, calls)

        // engine#1783: offer one product to the device. True when the device ran it into `c`; false when the host must, with
        // the reason counted. A device without a `gemm` is no device.
        // engine#2366: the LM head is a 1x128x51865 GEMV issued through the device GEMM, measured at ~415 MB/s
        // (26.6 MB of weights per token, 512 B of activation). Whether the device beats the host at M=1 is an open
        // question no switch could ask, so this forces the host path and names itself in `host_why`, which
        // whisper_transcribe already prints as `host: N x <reason>`.
        const char* fh = std::getenv("ONEBIT_AUDIO_FORCE_HOST");
        const bool force_host = fh != nullptr && fh[0] != '\0' && fh[0] != '0';
        // engine#1783: ONEBIT_AUDIO_SKIP_CACHED_W=0 keeps loading every offered weight even when the device holds it.
        const char* scw = std::getenv("ONEBIT_AUDIO_SKIP_CACHED_W");
        const bool skip_cached_w = scw == nullptr || scw[0] != '0';
        auto device_has = [&](const std::string& key) {
            return dev != nullptr && !force_host && skip_cached_w && dev->cached && dev->cached(key);
        };
        // engine#1783: an offer that, when declined, counts nothing -- the caller then offers the products one by one
        // through `offer`, which counts each of them once (a fused q|k|v decline must not add a 75th refusal).
        auto try_device = [&](const std::string& key, const float* A, int64_t M, int64_t K, const float* B, int64_t N,
                              std::vector<float>* c, int products) -> bool {
            if (dev == nullptr || force_host || !dev->gemm) return false;
            std::string reason;
            if (!dev->gemm(key, A, M, K, B, N, c, &reason)) return false;
            if (c->size() != size_t(M) * size_t(N))
                fail("device gemm for '" + key + "' wrote " + std::to_string(c->size()) + " floats, not " +
                     std::to_string(M) + " x " + std::to_string(N));
            dev->device += products;
            return true;
        };
        auto offer = [&](const std::string& key, const float* A, int64_t M, int64_t K, const float* B, int64_t N,
                         std::vector<float>* c) -> bool {
            if (dev == nullptr) return false;
            if (force_host) {
                ++dev->host;
                ++dev->host_why["forced host (ONEBIT_AUDIO_FORCE_HOST)"];
                return false;
            }
            std::string reason;
            if (dev->gemm && dev->gemm(key, A, M, K, B, N, c, &reason)) {
                if (c->size() != size_t(M) * size_t(N))
                    fail("device gemm for '" + key + "' wrote " + std::to_string(c->size()) + " floats, not " +
                         std::to_string(M) + " x " + std::to_string(N));
                ++dev->device;
                return true;
            }
            ++dev->host;
            ++dev->host_why[reason.empty() ? std::string("declined without a reason") : reason];
            return false;
        };

        // Every node ends here, including the products the device ran (they leave the loop early), so ONEBIT_AUDIO_OP_TIMES
        // counts a device-run MatMul or Conv under its op like a host one.
        // ONEBIT_AUDIO_NODE_TIMES=1 (engine#2366): one line per node, in graph order, with the output shape. The op totals
        // below collapse the 72 projections and the 24 attention products into one `MatMul` row, and apportioning that row by
        // node count is how a 0.39 s family was reported as 1.7 s. The executor already times every node to build the totals,
        // so this costs a string per node and nothing else.
        const char* nt = std::getenv("ONEBIT_AUDIO_NODE_TIMES");
        // 1 = collect and print after the pass; 2 = also print as each node completes (engine#3864: the only
        // reading available when the graph faults part-way).
        const bool node_times = nt != nullptr && nt[0] != '\0' && nt[0] != '0';
        const bool node_times_flush = nt != nullptr && nt[0] == '2';
        std::vector<std::string> node_lines;
        auto finish_node = [&](const std::string& op, const std::string& name, Tensor& res,
                               std::chrono::steady_clock::time_point t0) {
            // engine#3864: a node whose declared dims and payload disagree corrupts whatever reads it next, and the
            // symptom surfaces in a LATER op (a broadcast over a short buffer is a segfault three nodes down). One
            // comparison per node makes the guilty node the one that is named -- which is the difference between a
            // backtrace that points at `broadcast_binary` and a message that points at the op that wrote it.
            {
                const size_t want = nelem(res.dims);
                const size_t have = res.count();
                if (want != have)
                    fail(op + " " + name + ": produced " + std::to_string(have) + " value(s) where its dims say " +
                         std::to_string(want));
            }
            if (node_times) {
                std::string shape;
                for (int64_t d : res.dims) shape += (shape.empty() ? "" : "x") + std::to_string(d);
                char line[220];
                std::snprintf(line, sizeof line, "[audio-node] %4d %-18s %-22s %9.3f ms\n", int(node_lines.size()) + 1,
                              op.c_str(), shape.c_str(),
                              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                node_lines.emplace_back(line);
                // engine#3864: with ONEBIT_AUDIO_NODE_TIMES=2 the lines go out as nodes complete instead of being
                // printed after a successful run -- which is the only way the last line is there to read when the
                // graph segfaults, the case this was added for.
                if (node_times_flush) std::fputs(line, stdout);
            }
            // engine#3864: ONEBIT_AUDIO_DUMP_NODES=<dir>[:<max>] writes each node's output (a little int32
            // header then the payload) beside a one-line index, so a graph that runs but computes the wrong
            // thing can be diffed against a reference executor's intermediates tensor by tensor. The only way to
            // find WHICH op is wrong once every op is implemented.
            if (const char* dump = std::getenv("ONEBIT_AUDIO_DUMP_NODES")) {
                static size_t dumped = 0;
                std::string dir = dump;
                size_t max = 64;
                const size_t colon = dir.rfind(':');
                if (colon != std::string::npos) {
                    max = size_t(std::atoi(dir.c_str() + colon + 1));
                    dir = dir.substr(0, colon);
                }
                if (dumped < max) {
                    const int32_t kind = !res.i64.empty() ? 1 : (!res.b.empty() ? 2 : 0);
                    char stem[64];
                    std::snprintf(stem, sizeof stem, "/%05zu", dumped);
                    // A node dump is activations: 0600, no symlink at the final component (file_create.h's rule, which
                    // `file_create_check` enforces -- the raw fopen here is what failed CI on #4172).
                    std::FILE* f = onebit_fopen_private_wb((dir + stem + ".bin").c_str());
                    if (f != nullptr) {
                        const int32_t nd = int32_t(res.dims.size());
                        std::fwrite(&nd, sizeof nd, 1, f);
                        std::fwrite(res.dims.data(), sizeof(int64_t), res.dims.size(), f);
                        std::fwrite(&kind, sizeof kind, 1, f);
                        if (kind == 1) std::fwrite(res.i64.data(), 8, res.i64.size(), f);
                        else if (kind == 2) std::fwrite(res.b.data(), 1, res.b.size(), f);
                        else std::fwrite(res.data.data(), sizeof(float), res.data.size(), f);
                        std::fclose(f);
                    }
                    std::FILE* idx = onebit_fopen_private_ab((dir + "/index.txt").c_str());
                    if (idx != nullptr) {
                        std::string shape;
                        for (int64_t d : res.dims) shape += (shape.empty() ? "" : "x") + std::to_string(d);
                        std::fprintf(idx, "%05zu %s %s %s\n", dumped, op.c_str(), name.c_str(), shape.c_str());
                        std::fclose(idx);
                    }
                    ++dumped;
                }
            }
            t[name] = std::move(res);
            if (op_times) {
                auto& e = op_ms[op];
                e.first += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                e.second++;
            }
        };

        // engine#2399: a tensor with exactly one use can be MOVED into its consumer instead of copied. Reshape
        // was deep-copying 4.6 MB per node (216 nodes, ~130 ms per encoder pass) to change a shape and no bytes.
        // A move changes no bits, so this cannot alter any result; the count makes it safe (a twice-used input,
        // e.g. Add(x, x), keeps its copy).
        std::map<std::string, int> use_count;
        for (const auto& n : g.nodes) {
            for (const auto& in : n.ins) {
                if (!in.empty()) ++use_count[in];
            }
        }
        // engine#2437: a graph OUTPUT is a use too. The fetch after the loop reads the requested tensor out of `t`
        // (`out_name`, else g.outputs[0]), so a tensor that is an output can never be "last used by a node" even
        // when it has exactly one node consumer -- moving it there leaves the fetch copying a moved-from (empty)
        // vector, and the run still returns true. Counting outputs keeps the invariant in one place: the count
        // answers "how many more users of `name` are there", and the fetch is one of them.
        for (const auto& o : g.outputs) {
            if (!o.empty()) ++use_count[o];
        }
        if (!out_name.empty()) ++use_count[out_name];
        // engine#1783: the decoder's step-invariant nodes (DecoderStepCache, audio_exec.h). A node is invariant when every
        // input is an initializer, a graph input other than `variant_input` (the token window), or an invariant node's
        // output; a node with no inputs (Constant) is invariant. The frontier -- invariant node outputs that a variant
        // node or the fetch reads -- gets one more use, so no consumer moves it out of `t` and it can be kept after the run.
        std::vector<char> invariant(g.nodes.size(), 0);
        std::vector<std::string> frontier;
        const std::string want_name = out_name.empty() ? (g.outputs.empty() ? std::string() : g.outputs[0]) : out_name;
        const bool step_cache = sc != nullptr && !variant_input.empty();
        if (step_cache) {
            std::set<std::string> inv, made;
            for (const auto& ti : g.init_tensors) inv.insert(ti.name);
            for (const auto& in : g.inputs)
                if (in != variant_input) inv.insert(in);
            for (size_t i = 0; i < g.nodes.size(); ++i) {
                bool ok = true;
                for (const auto& in : g.nodes[i].ins)
                    if (!in.empty() && inv.count(in) == 0) { ok = false; break; }
                if (!ok) continue;
                invariant[i] = 1;
                for (const auto& o : g.nodes[i].outs)
                    if (!o.empty()) { inv.insert(o); made.insert(o); }
            }
            std::set<std::string> fr;
            for (size_t i = 0; i < g.nodes.size(); ++i)
                if (!invariant[i])
                    for (const auto& in : g.nodes[i].ins)
                        if (!in.empty() && made.count(in) != 0) fr.insert(in);
            const std::string want_out = out_name.empty() ? (g.outputs.empty() ? std::string() : g.outputs[0]) : out_name;
            if (made.count(want_out) != 0) fr.insert(want_out);
            frontier.assign(fr.begin(), fr.end());
            for (const auto& nm : frontier) ++use_count[nm];
            // initializers are step-invariant too: kept loaded across steps, so none may be moved into a consumer
            for (const auto& ti : g.init_tensors) ++use_count[ti.name];
            sc->incremental_products = 0;
            if (sc->filled)
                for (auto& kv : sc->inits) {
                    Tensor x;
                    x.dims = std::move(kv.second.dims);
                    x.data = std::move(kv.second.data);
                    x.i64 = std::move(kv.second.i64);
                    x.b = std::move(kv.second.b);
                    t[kv.first] = std::move(x);
                }
            sc->inits.clear();
            if (sc->filled) {
                // start from the kept tensors: moved in here and back out after the run, never copied
                for (auto& kv : sc->frontier) {
                    Tensor x;
                    x.dims = std::move(kv.second.dims);
                    x.data = std::move(kv.second.data);
                    x.i64 = std::move(kv.second.i64);
                    x.b = std::move(kv.second.b);
                    t[kv.first] = std::move(x);
                }
                sc->frontier.clear();
            }
        }
        // engine#1783 incremental decode: this step's changed row, when the previous step's outputs are there to start from
        const bool inc_on = step_cache && sc->incremental && sc->filled && sc->changed_row >= 0 && !sc->prev.empty();
        auto sc_window = [&]() -> int64_t { return inc_on ? sc->window : -1; };
        auto take_prev = [&](const std::string& name, const std::vector<int64_t>& dims, std::vector<float>* data) {
            if (!inc_on) return false;
            const auto pv = sc->prev.find(name);
            if (pv == sc->prev.end() || pv->second.dims != dims || pv->second.data.size() != nelem(dims)) return false;
            *data = std::move(pv->second.data);
            sc->prev.erase(pv);
            ++sc->incremental_products;
            return true;
        };
        auto take_if_last = [&](const std::string& name) -> Tensor* {
            const auto c = use_count.find(name);
            const auto it = t.find(name);
            if (c == use_count.end() || c->second != 1 || it == t.end()) return nullptr;
            use_count[name] = 0;
            return &it->second;
        };

        // engine#1783: attention as one pass per (head, four-row group). The export spells it MatMul(q, k^T) -> Softmax ->
        // MatMul(p, v), and run one node at a time that materialises two 12 x 1500 x 1500 f32 tensors per encoder layer
        // (108 MB each: allocated, zero-filled, copied by Softmax, read back by the second product). Fused, a four-row group
        // computes its 4 x N scores with the SAME four-row body, runs the SAME softmax_row on each row, and accumulates p.v
        // with the SAME body again, so every output element sees the identical operations in the identical order: the
        // result is bit-identical to the unfused path (tests/audio_exec_test.cpp asserts it). Taken only when the scores and
        // the probabilities each have exactly one use, the batch axes match exactly (no broadcast), and Softmax is over the
        // last axis. ONEBIT_AUDIO_FUSED_ATTN=0 turns it off, for the A/B.
        struct AttnFuse { size_t softmax = 0, pv = 0; };   // 0-based node indices of the Softmax and the second MatMul
        std::map<size_t, AttnFuse> attn_fuse;              // keyed by the first MatMul's 0-based index
        std::vector<char> fused_away(g.nodes.size(), 0);
        size_t fused_groups = 0;   // reported in AudioRunResult::fused_attention_groups
        size_t npu_attn_groups = 0;   // of those, the ones the device ran (AudioRunResult::npu_attention_groups)
        // engine#1783: ONEBIT_AUDIO_NPU_ATTN=1 offers each fused group of batch 1 to dev->attn (bf16 on the device: not
        // bit-identical to the host's arithmetic, hence off by default; a decline runs the host's fused path).
        const bool npu_attn_on = [] {
            const char* e = std::getenv("ONEBIT_AUDIO_NPU_ATTN");
            return e != nullptr && e[0] == '1';
        }();
        // ONEBIT_AUDIO_NPU_ATTN_CHECK=1: every device group is also computed by the host's fused path and the two are
        // compared on stderr (max abs error, max |host|, NMSE); the device's output is the one kept.
        const bool npu_attn_check = [] {
            const char* e = std::getenv("ONEBIT_AUDIO_NPU_ATTN_CHECK");
            return e != nullptr && e[0] == '1';
        }();
        {
            const char* fa = std::getenv("ONEBIT_AUDIO_FUSED_ATTN");
            const bool on = fa == nullptr || fa[0] != '0';
            std::map<std::string, size_t> consumer;   // tensor -> its only consumer (meaningful when use_count == 1)
            for (size_t i = 0; i < g.nodes.size(); ++i)
                for (const auto& in : g.nodes[i].ins)
                    if (!in.empty()) consumer[in] = i;
            auto only_use = [&](const std::string& name, size_t* at) {
                const auto c = use_count.find(name);
                const auto it = consumer.find(name);
                if (c == use_count.end() || c->second != 1 || it == consumer.end()) return false;
                *at = it->second;
                return true;
            };
            for (size_t i = 0; on && i < g.nodes.size(); ++i) {
                const auto& m1 = g.nodes[i];
                if (m1.op != "MatMul" || m1.ins.size() < 2 || m1.outs.empty() || inits.count(m1.ins[1]) != 0) continue;
                size_t si = 0, pi = 0;
                if (!only_use(m1.outs[0], &si) || si <= i) continue;
                const auto& sm = g.nodes[si];
                if (sm.op != "Softmax" || sm.ins.empty() || sm.ins[0] != m1.outs[0] || sm.outs.empty()) continue;
                if (sm.attrs.count("axis") != 0 && sm.attrs.at("axis") != -1) continue;   // rank checked at run time
                if (!only_use(sm.outs[0], &pi) || pi <= si) continue;
                const auto& m2 = g.nodes[pi];
                if (m2.op != "MatMul" || m2.ins.size() < 2 || m2.ins[0] != sm.outs[0] || m2.outs.empty() ||
                    inits.count(m2.ins[1]) != 0)
                    continue;
                attn_fuse[i] = AttnFuse{si, pi};
            }
        }

        // engine#1783 incremental decode: every step-dependent output is kept for the next step, so none may be moved into
        // its consumer. Bumped after the attention plan above, which needs the single uses of the scores and
        // probabilities a fused group never materialises (the group's output is kept; its insides need not be).
        if (step_cache && sc->incremental) {
            std::set<std::string> fused_inside;
            for (const auto& kv : attn_fuse) {
                fused_inside.insert(g.nodes[kv.first].outs[0]);
                fused_inside.insert(g.nodes[kv.second.softmax].outs[0]);
            }
            for (size_t i = 0; i < g.nodes.size(); ++i)
                if (!invariant[i])
                    for (const auto& o : g.nodes[i].outs)
                        if (!o.empty() && fused_inside.count(o) == 0) ++use_count[o];
        }

        // engine#1783: projections that read the same activation (whisper's q, k and v all read the LayerNorm output) are
        // offered to the device as ONE product over their weights side by side, [K x (N1+N2+...)], and the result is
        // split back per node. Each output column depends only on its own weight column and on the row's activation scale,
        // so the split columns are the ones the separate launches produce (the encoder hash is unchanged). Offered only
        // with a device; a decline runs the nodes one by one as before. ONEBIT_AUDIO_FUSE_QKV=0 turns it off.
        std::map<size_t, std::vector<size_t>> proj_groups;   // first node (0-based) -> every node of its group, graph order
        if (dev != nullptr && !force_host) proj_groups = projection_groups(g, inits);
        std::map<std::string, Tensor> proj_pending;   // output name -> the result its group's fused product already made

        // engine#1783: a projection's elementwise tail folded into the device product (audio_epilogue.h). Taken for a MatMul
        // whose B is a rank-2 initializer, outside a q|k|v group, followed by Add(bias) and then either the five-node erf GELU
        // or Add(residual). Every intermediate must be used only inside the chain (the GELU input twice, both inside), the
        // constants must be scalar initializers, and the bias a 1-D initializer as wide as the product. The chain's nodes
        // are then skipped and its last output is the product's. ONEBIT_AUDIO_FOLD_EPILOGUE=0 turns it off.
        struct EpiPlan {
            std::string bias, res, out;   // bias initializer, residual tensor ("" = none), the chain's last output
            bool gelu = false;
            float gdiv = 0, gone = 0, ghalf = 0;
            std::vector<size_t> skip;     // 0-based nodes the fold replaces
        };
        std::map<size_t, EpiPlan> epi_plan;
        size_t folded = 0;   // reported in AudioRunResult::folded_epilogues
        if (dev != nullptr && !force_host && dev->gemm_ep) {
            const char* fe = std::getenv("ONEBIT_AUDIO_FOLD_EPILOGUE");
            if (fe == nullptr || fe[0] != '0') {
                std::map<std::string, std::vector<size_t>> users;
                for (size_t i = 0; i < g.nodes.size(); ++i)
                    for (const auto& in : g.nodes[i].ins)
                        if (!in.empty()) users[in].push_back(i);
                auto uses = [&](const std::string& nm) {
                    const auto c = use_count.find(nm);
                    return c == use_count.end() ? 0 : c->second;
                };
                auto only = [&](const std::string& nm, size_t* at) {
                    const auto it = users.find(nm);
                    if (uses(nm) != 1 || it == users.end() || it->second.size() != 1) return false;
                    *at = it->second[0];
                    return true;
                };
                auto scalar = [&](const std::string& nm, float* v) {
                    const auto ii = inits.find(nm);
                    if (ii == inits.end() || nelem(ii->second->dims) != 1) return false;
                    *v = init_f32(nm).data.at(0);
                    return true;
                };
                // the operand of a two-input node that is not `x`, or "" when `x` is not exactly one of them
                auto other = [](const OnnxNodeInfo& m, const std::string& x) -> std::string {
                    if (m.ins.size() != 2) return {};
                    if (m.ins[0] == x && m.ins[1] != x) return m.ins[1];
                    if (m.ins[1] == x && m.ins[0] != x) return m.ins[0];
                    return {};
                };
                std::vector<char> grouped(g.nodes.size(), 0);
                for (const auto& kv : proj_groups)
                    for (size_t i : kv.second) grouped[i] = 1;
                for (size_t i = 0; i < g.nodes.size(); ++i) {
                    const auto& m = g.nodes[i];
                    if (grouped[i] || m.op != "MatMul" || m.ins.size() < 2 || m.outs.empty() || inits.count(m.ins[1]) == 0) continue;
                    const auto& wd = inits.at(m.ins[1])->dims;
                    if (wd.size() != 2) continue;
                    EpiPlan ep;
                    size_t j = 0;
                    if (!only(m.outs[0], &j) || g.nodes[j].op != "Add" || g.nodes[j].outs.empty()) continue;
                    const std::string b = other(g.nodes[j], m.outs[0]);
                    if (b.empty() || inits.count(b) == 0 || inits.at(b)->dims != std::vector<int64_t>{wd[1]}) continue;
                    ep.bias = b;
                    ep.skip.push_back(j);
                    const std::string y = g.nodes[j].outs[0];
                    ep.out = y;
                    const auto uy = users.find(y);
                    if (uses(y) == 2 && uy != users.end() && uy->second.size() == 2) {
                        // GELU: Div(y, c) -> Erf -> Add(., one) -> Mul(half, .) -> Mul(y, .)
                        size_t d = uy->second[0], mu = uy->second[1];
                        if (g.nodes[d].op != "Div") std::swap(d, mu);
                        const auto& nd = g.nodes[d];
                        size_t e = 0, a1 = 0, h = 0, last = 0;
                        if (nd.op == "Div" && nd.ins.size() == 2 && nd.ins[0] == y && scalar(nd.ins[1], &ep.gdiv) &&
                            only(nd.outs[0], &e) && g.nodes[e].op == "Erf" && only(g.nodes[e].outs[0], &a1) &&
                            g.nodes[a1].op == "Add" && scalar(other(g.nodes[a1], g.nodes[e].outs[0]), &ep.gone) &&
                            only(g.nodes[a1].outs[0], &h) && g.nodes[h].op == "Mul" &&
                            scalar(other(g.nodes[h], g.nodes[a1].outs[0]), &ep.ghalf) && only(g.nodes[h].outs[0], &last) &&
                            last == mu && g.nodes[mu].op == "Mul" && other(g.nodes[mu], g.nodes[h].outs[0]) == y) {
                            ep.gelu = true;
                            for (size_t k : {d, e, a1, h, mu}) ep.skip.push_back(k);
                            ep.out = g.nodes[mu].outs[0];
                        } else {
                            continue;   // y is used twice but not as this GELU: leave the whole chain alone
                        }
                    } else if (uses(y) == 1 && uy != users.end() && uy->second.size() == 1) {
                        const auto& na = g.nodes[uy->second[0]];
                        const std::string rr = na.op == "Add" ? other(na, y) : std::string();
                        if (!rr.empty() && inits.count(rr) == 0 && !na.outs.empty()) {
                            ep.res = rr;
                            ep.skip.push_back(uy->second[0]);
                            ep.out = na.outs[0];
                        }
                    } else {
                        continue;   // the biased output is used outside a chain this fold knows
                    }
                    epi_plan[i] = ep;
                }
            }
        }
        // Runs plan `pl` for the product A x B (B may be null when the device holds it) and, on success, writes the chain's
        // last output. False = the device declined or the residual is not ready; the caller then runs the plain product.
        auto try_fold = [&](const EpiPlan& pl, const std::string& key, const Tensor& a, int64_t K, const float* B, int64_t N,
                            std::chrono::steady_clock::time_point t0) -> bool {
            onebit::audio::Epilogue e;
            const Tensor& bias = init_f32(pl.bias);
            e.bias = bias.data.data();
            e.gelu = pl.gelu;
            e.gelu_div = pl.gdiv;
            e.gelu_one = pl.gone;
            e.gelu_half = pl.ghalf;
            const int64_t rows = int64_t(a.data.size() / size_t(K));
            if (!pl.res.empty()) {
                if (t.count(pl.res) == 0) return false;
                const Tensor& rt = need(pl.res);
                std::vector<int64_t> want = a.dims;
                want.back() = N;
                if (rt.dims != want || rt.data.size() != size_t(rows) * size_t(N)) return false;
                e.res = rt.data.data();
                e.res_ld = N;
            }
            std::vector<float> c;
            std::string w;
            if (!dev->gemm_ep(key, a.data.data(), rows, K, B, N, &c, e, &w)) return false;
            if (c.size() != size_t(rows) * size_t(N))
                fail("device gemm_ep for '" + key + "' wrote " + std::to_string(c.size()) + " floats");
            ++dev->device;
            ++folded;
            Tensor out_t;
            out_t.dims = a.dims;
            out_t.dims.back() = N;
            out_t.data = std::move(c);
            for (size_t k : pl.skip) fused_away[k] = 1;
            finish_node("MatMul+epilogue", pl.out, out_t, t0);
            return true;
        };

        int node_index = 0;
        size_t skipped_invariant = 0;
        for (const auto& n : g.nodes) {
            ++node_index;
            if (step_cache && sc->filled && invariant[size_t(node_index - 1)]) { ++skipped_invariant; continue; }
            if (fused_away[size_t(node_index - 1)]) continue;   // computed inside the fused attention above it
            const auto op_t0 = std::chrono::steady_clock::now();
            if (!n.outs.empty()) {
                const auto pend = proj_pending.find(n.outs[0]);
                if (pend != proj_pending.end()) {   // made by its group's fused product
                    Tensor r = std::move(pend->second);
                    proj_pending.erase(pend);
                    finish_node(n.op, n.outs[0], r, op_t0);
                    continue;
                }
            }
            const auto grp = proj_groups.find(size_t(node_index - 1));
            if (grp != proj_groups.end() && t.count(n.ins[0]) != 0) {
                const Tensor& a = need(n.ins[0]);
                const auto& members = grp->second;
                const int64_t K = inits.at(n.ins[1])->dims[0];
                const std::string key = projection_group_key(g, members);
                int64_t ntot = 0;
                for (size_t i : members) ntot += inits.at(g.nodes[i].ins[1])->dims[1];
                if (a.dims.size() >= 2 && a.dims.back() == K && K > 0) {
                    std::vector<float> bcat;   // [K x ntot], only when the device does not hold it yet
                    if (!device_has(key)) {
                        bcat.assign(size_t(K) * size_t(ntot), 0.0f);
                        int64_t c0 = 0;
                        for (size_t i : members) {
                            const Tensor& w = init_f32(g.nodes[i].ins[1]);
                            const int64_t ni = w.dims[1];
                            for (int64_t k = 0; k < K; ++k)
                                std::copy(w.data.begin() + size_t(k) * size_t(ni), w.data.begin() + size_t(k + 1) * size_t(ni),
                                          bcat.begin() + size_t(k) * size_t(ntot) + size_t(c0));
                            c0 += ni;
                            t.erase(g.nodes[i].ins[1]);   // the per-node copy is not needed once it is in bcat
                        }
                    }
                    std::vector<float> c;
                    const int64_t rows = int64_t(a.data.size() / size_t(K));
                    if (try_device(key, a.data.data(), rows, K, bcat.empty() ? nullptr : bcat.data(), ntot, &c,
                                   int(members.size()))) {   // one launch, but every member is a product the device ran
                        int64_t c0 = 0;
                        Tensor mine;
                        for (size_t i : members) {
                            const int64_t ni = inits.at(g.nodes[i].ins[1])->dims[1];
                            Tensor r;
                            r.dims = a.dims;
                            r.dims.back() = ni;
                            r.data.resize(size_t(rows) * size_t(ni));
                            for (int64_t m = 0; m < rows; ++m)
                                std::copy(c.begin() + size_t(m) * size_t(ntot) + size_t(c0),
                                          c.begin() + size_t(m) * size_t(ntot) + size_t(c0 + ni),
                                          r.data.begin() + size_t(m) * size_t(ni));
                            c0 += ni;
                            if (i == size_t(node_index - 1)) mine = std::move(r);
                            else proj_pending[g.nodes[i].outs[0]] = std::move(r);
                        }
                        finish_node(n.op, n.outs[0], mine, op_t0);
                        continue;
                    }
                    // declined: the nodes run one by one below and count themselves
                }
            }
            const auto where = [&]() { return "node " + std::to_string(node_index) + " (" + n.op + ")"; };
            if (node_times_flush) {   // engine#3864: the last line before a fault is the node that faulted
                std::fprintf(stdout, "[audio-start] %4d %s\n", int(node_index), n.op.c_str());
                std::fflush(stdout);
            }
            if (n.outs.empty()) fail(where() + " has no output");
            const std::string& oname = n.outs[0];
            Tensor r;
            if (n.op == "MatMul" && n.ins.size() >= 2 && t.count(n.ins[1]) == 0 && inits.count(n.ins[1]) != 0 &&
                inits.at(n.ins[1])->dims.size() == 2 && device_has(n.ins[1])) {
                // engine#1783: the device holds this weight, so offer the product without loading the initializer. Same
                // offer as the branch below (same key, same rows), so the device computes the same thing; a decline falls
                // through to that branch, which loads the weight and runs it on the host.
                const Tensor& a = need(n.ins[0]);
                const std::vector<int64_t>& wd = inits.at(n.ins[1])->dims;
                const int64_t K = a.dims.empty() ? 0 : a.dims.back(), N = wd[1];
                if (a.dims.size() >= 2 && K == wd[0] && K > 0) {
                    const auto fp = epi_plan.find(size_t(node_index - 1));
                    if (fp != epi_plan.end() && try_fold(fp->second, n.ins[1], a, K, nullptr, N, op_t0)) continue;
                    std::vector<float> c;
                    if (try_device(n.ins[1], a.data.data(), int64_t(a.data.size() / size_t(K)), K, nullptr, N, &c, 1)) {
                        r.dims = a.dims;
                        r.dims.back() = N;
                        r.data = std::move(c);
                        finish_node(n.op, oname, r, op_t0);
                        continue;
                    }
                    // declined: the branch below loads the weight, offers again and counts the outcome once
                }
            }
            if (n.op == "MatMul") {
                const Tensor& a = need(n.ins[0]);
                const Tensor& b = t.count(n.ins[1]) != 0 ? need(n.ins[1]) : init_f32(n.ins[1]);
                if (a.dims.size() < 2 || b.dims.size() < 2) fail(where() + ": needs rank >= 2 on both sides");
                const size_t ra = a.dims.size(), rb = b.dims.size();
                const int64_t M = a.dims[ra - 2], K = a.dims.back(), K2 = b.dims[rb - 2], N = b.dims.back();
                if (K != K2) fail(where() + ": " + std::to_string(K) + " vs " + std::to_string(K2));
                // Attention's q.k^T and scores.v are 4-D: (batch, heads, M|K, K|N). The batch dims broadcast, the last two
                // are a plain GEMM, so one projection covers both the layer weights and the attention products.
                const std::vector<int64_t> ab(a.dims.begin(), a.dims.end() - 2), bb(b.dims.begin(), b.dims.end() - 2);
                const Broadcast bp = plan_broadcast(ab, bb);
                r.dims = bp.dims;
                r.dims.push_back(M);
                r.dims.push_back(N);
                // A projection (B a rank-2 weight) is one GEMM over every row of A, whatever A's leading axes are.
                if (dev != nullptr) {
                    if (rb == 2 && inits.count(n.ins[1]) != 0) {
                        const auto fp = epi_plan.find(size_t(node_index - 1));
                        if (fp != epi_plan.end() && try_fold(fp->second, n.ins[1], a, K, b.data.data(), N, op_t0)) continue;
                        std::vector<float> c;
                        if (offer(n.ins[1], a.data.data(), int64_t(a.data.size() / size_t(K)), K, b.data.data(), N, &c)) {
                            r.dims = a.dims;
                            r.dims.back() = N;
                            r.data = std::move(c);
                            finish_node(n.op, oname, r, op_t0);
                            continue;
                        }
                    } else {
                        ++dev->host;
                        ++dev->host_why["MatMul with an activation as B (attention product): not offered"];
                    }
                }
                const auto fz = attn_fuse.find(size_t(node_index - 1));
                if (fz != attn_fuse.end()) {
                    const auto& sm = g.nodes[fz->second.softmax];
                    const auto& m2 = g.nodes[fz->second.pv];
                    const Tensor& v = need(m2.ins[1]);
                    const size_t rv = v.dims.size();
                    // Only the exact shape family the plan was written for: equal batch axes on all three, v rows = N.
                    const bool fits = rb == ra && rv == ra && ab == bb &&
                                      std::vector<int64_t>(v.dims.begin(), v.dims.end() - 2) == ab && v.dims[rv - 2] == N &&
                                      M > 0 && N > 0 && v.dims.back() > 0 && K > 0;
                    if (fits) {
                        const int64_t D = v.dims.back();
                        if (dev != nullptr) {   // the second product is an activation-B MatMul too; count it as the unfused path does
                            ++dev->host;
                            ++dev->host_why["MatMul with an activation as B (attention product): not offered"];
                        }
                        Tensor o;
                        o.dims = ab;
                        o.dims.push_back(M);
                        o.dims.push_back(D);
                        std::vector<float> npu_out;   // ONEBIT_AUDIO_NPU_ATTN_CHECK: the device's result, kept past the host's
                        if (npu_attn_on && dev != nullptr && dev->attn && !step_cache && ab.size() == 2 && ab[0] == 1 &&
                            M == N && K == D) {
                            std::string aw;
                            o.data.resize(nelem(o.dims));
                            const bool ran = dev->attn(a.data.data(), b.data.data(), v.data.data(), ab[1], M, D,
                                                       o.data.data(), &aw);
                            if (ran && npu_attn_check) {
                                npu_out = std::move(o.data);
                                o.data.clear();
                                ++npu_attn_groups;
                            } else if (ran) {
                                // both products were counted as host ones above (the first by the MatMul, the second
                                // by this group); both ran on the device
                                const char* kWhy = "MatMul with an activation as B (attention product): not offered";
                                dev->host -= 2;
                                const auto hw = dev->host_why.find(kWhy);
                                if (hw != dev->host_why.end() && (hw->second -= 2) <= 0) dev->host_why.erase(hw);
                                dev->device += 2;
                                ++dev->attn_groups;
                                ++npu_attn_groups;
                                ++fused_groups;
                                fused_away[fz->second.softmax] = 1;
                                fused_away[fz->second.pv] = 1;
                                finish_node("MatMul+Softmax+MatMul@npu", m2.outs[0], o, op_t0);
                                continue;
                            }
                            if (!ran) {
                                ++dev->host_why["attention offered to the device, declined: " + aw];
                                o.data.clear();
                            }
                        }
                        const size_t batches = nelem(ab);
                        constexpr size_t kRowGroup = 4;
                        const size_t rows = size_t(M);
                        const size_t groups = (rows + kRowGroup - 1) / kRowGroup;
                        // engine#1783 incremental decode: only the unit holding the changed row, in every head
                        size_t inc_unit = size_t(-1);
                        if (M == sc_window() && size_t(sc->changed_row) < rows && take_prev(m2.outs[0], o.dims, &o.data))
                            inc_unit = size_t(sc->changed_row) / kRowGroup;
                        if (inc_unit == size_t(-1)) o.data.assign(nelem(o.dims), 0.0f);
                        parallel_units(inc_unit != size_t(-1) ? batches : batches * groups, [&](size_t u) {
                            if (inc_unit != size_t(-1)) u = u * groups + inc_unit;
                            const size_t bi = u / groups;
                            const size_t gi = u % groups;
                            const float* qp = a.data.data() + bi * size_t(M * K);
                            const float* kp = b.data.data() + bi * size_t(K * N);
                            const float* vp = v.data.data() + bi * size_t(N * D);
                            const int64_t i0 = int64_t(gi * kRowGroup), i1 = std::min<int64_t>(M, i0 + int64_t(kRowGroup));
                            std::vector<float> sc(size_t(i1 - i0) * size_t(N), 0.0f);   // this group's scores, then probabilities
                            float* o0 = o.data.data() + bi * size_t(M * D) + size_t(i0) * size_t(D);
                            // the bodies accumulate into the output: a unit recomputed over a kept product starts from 0
                            if (inc_unit != size_t(-1)) std::fill(o0, o0 + size_t(i1 - i0) * size_t(D), 0.0f);
                            // The first product: identical to the unfused MatMul's unit for these rows.
                            if (i1 - i0 == 4) {
                                host_gemm_4rows()(qp + size_t(i0) * size_t(K), kp, sc.data(), K, N);
                            } else {
                                for (int64_t i = i0; i < i1; ++i) {
                                    float* rr = sc.data() + size_t(i - i0) * size_t(N);
                                    for (int64_t k = 0; k < K; ++k) {
                                        const float av = qp[size_t(i) * size_t(K) + size_t(k)];
                                        if (av == 0.0f) continue;
                                        const float* br = kp + size_t(k) * size_t(N);
                                        for (int64_t j = 0; j < N; ++j) rr[j] += av * br[j];
                                    }
                                }
                            }
                            // Softmax: the unfused node's per-row call, on the same row.
                            for (int64_t i = i0; i < i1; ++i) audio::softmax_row(sc.data() + size_t(i - i0) * size_t(N), int(N));
                            // The second product: identical to the unfused MatMul's unit for these rows (K = N here).
                            if (i1 - i0 == 4) {
                                host_gemm_4rows()(sc.data(), vp, o0, N, D);
                            } else {
                                for (int64_t i = i0; i < i1; ++i) {
                                    float* rr = o0 + size_t(i - i0) * size_t(D);
                                    for (int64_t k = 0; k < N; ++k) {
                                        const float av = sc[size_t(i - i0) * size_t(N) + size_t(k)];
                                        if (av == 0.0f) continue;
                                        const float* br = vp + size_t(k) * size_t(D);
                                        for (int64_t j = 0; j < D; ++j) rr[j] += av * br[j];
                                    }
                                }
                            }
                        });
                        ++fused_groups;
                        fused_away[fz->second.softmax] = 1;
                        fused_away[fz->second.pv] = 1;
                        (void)sm;
                        if (!npu_out.empty()) {
                            double se = 0, sr = 0, mx = 0, mr = 0;
                            for (size_t x = 0; x < npu_out.size(); ++x) {
                                const double d = double(npu_out[x]) - double(o.data[x]);
                                se += d * d;
                                sr += double(o.data[x]) * double(o.data[x]);
                                mx = std::max(mx, std::fabs(d));
                                mr = std::max(mr, std::fabs(double(o.data[x])));
                            }
                            std::fprintf(stderr, "npu attention check: %s: max abs err %.3e, max |host| %.3e, rel %.3e, "
                                         "NMSE %.3e\n", m2.outs[0].c_str(), mx, mr, mr > 0 ? mx / mr : 0.0,
                                         sr > 0 ? se / sr : 0.0);
                            o.data = std::move(npu_out);
                        }
                        finish_node("MatMul+Softmax+MatMul", m2.outs[0], o, op_t0);
                        continue;
                    }
                }
                // Rows are independent, so the work splits over (batch, row) without touching any element's arithmetic.
                const size_t batches = nelem(bp.dims);
                const size_t rows = size_t(std::max<int64_t>(M, 1));
                // engine#1783 incremental decode: start from the previous step's product, recompute one row unit
                size_t inc_unit = size_t(-1);
                if (M == sc_window() && size_t(sc->changed_row) < rows && take_prev(oname, r.dims, &r.data))
                    inc_unit = size_t(sc->changed_row) / 4;
                if (inc_unit == size_t(-1)) r.data.assign(nelem(r.dims), 0.0f);
                // engine#2366: one row per unit streams every `b[k]` row once PER output row -- M passes over the whole
                // weight matrix. Grouping four rows per unit shares that streamed row; measured on a whisper projection
                // (M=1500 K=768 N=768, best of 3, one process): 189.8 -> 138.7 ms, 9.3 -> 12.8 GFLOP/s, 1.35x, and the
                // operands and their order are untouched so the result is bit-identical (max|diff| 0).
                // The zero-row skip is kept, but only when all four rows are zero in that k: skipping one of four would
                // change nothing arithmetically, yet the check is on the group so the common case reads one weight row.
                constexpr size_t kRowGroup = 4;
                const size_t groups = (rows + kRowGroup - 1) / kRowGroup;
                // engine#1783: only the unit holding the row the caller reads (DecoderStepCache::output_row)
                size_t only_unit = size_t(-1);
                if (sc != nullptr && sc->output_row >= 0 && batches == 1 && !n.outs.empty() && n.outs[0] == want_name &&
                    size_t(sc->output_row) < rows)
                    only_unit = size_t(sc->output_row) / kRowGroup;
                // engine#1783: ONE four-row unit left (the logits row read, or the incremental decode's unit in a 2-D
                // product): split it over threads by column with the column-split body; same arithmetic per element.
                const size_t one_unit = only_unit != size_t(-1) ? only_unit : (inc_unit != size_t(-1) && batches == 1 ? inc_unit : size_t(-1));
                if (one_unit != size_t(-1) && batches == 1 && bp.dims.size() == ra - 2 && size_t(M) >= (one_unit + 1) * kRowGroup &&
                    N >= 2048 && K > 0) {
                    const float* a0 = a.data.data() + one_unit * kRowGroup * size_t(K);
                    float* r0 = r.data.data() + one_unit * kRowGroup * size_t(N);
                    std::fill(r0, r0 + kRowGroup * size_t(N), 0.0f);
                    constexpr int64_t kCols = 1024;
                    const size_t chunks = size_t((N + kCols - 1) / kCols);
                    parallel_units(chunks, [&](size_t c) {
                        const int64_t j0 = int64_t(c) * kCols, w = std::min<int64_t>(kCols, N - j0);
                        host_gemm_4rows_cols()(a0, b.data.data() + size_t(j0), r0 + size_t(j0), K, w, N);
                    });
                    finish_node(n.op, oname, r, op_t0);
                    continue;
                }
                parallel_units(only_unit != size_t(-1) ? size_t(1) : (inc_unit != size_t(-1) ? batches : batches * groups),
                               [&](size_t u) {
                    if (only_unit != size_t(-1)) u = only_unit;
                    else if (inc_unit != size_t(-1)) u = u * groups + inc_unit;
                    const size_t bi = u / groups;
                    const size_t g = u % groups;
                    std::vector<size_t> idx(bp.dims.size(), 0);
                    size_t rem = bi;
                    for (size_t d = bp.dims.size(); d-- > 0;) {   // row-major unflatten of the batch index
                        const size_t dim = size_t(bp.dims[d] ? bp.dims[d] : 1);
                        idx[d] = rem % dim;
                        rem /= dim;
                    }
                    size_t oa = 0, ob = 0;
                    for (size_t d = 0; d < idx.size(); ++d) {
                        oa += idx[d] * bp.stride_big[d];
                        ob += idx[d] * bp.stride_small[d];
                    }
                    const float* ap = a.data.data() + oa * size_t(M * K);
                    const float* bpp = b.data.data() + ob * size_t(K * N);
                    const int64_t i0 = int64_t(g * kRowGroup), i1 = std::min<int64_t>(M, i0 + int64_t(kRowGroup));
                    float* r0 = r.data.data() + bi * size_t(M * N) + size_t(i0) * size_t(N);
                    // the bodies accumulate into the output: a unit recomputed over a kept product starts from 0
                    if (inc_unit != size_t(-1)) std::fill(r0, r0 + size_t(i1 - i0) * size_t(N), 0.0f);
                    if (i1 - i0 == 4) {
                        const float* a0 = ap + size_t(i0) * size_t(K);
                        host_gemm_4rows()(a0, bpp, r0, K, N);   // engine#1783: baseline or AVX2+FMA, picked once
                    } else {
                        for (int64_t i = i0; i < i1; ++i) {
                            float* rr = r0 + size_t(i - i0) * size_t(N);
                            for (int64_t k = 0; k < K; ++k) {
                                const float av = ap[size_t(i) * size_t(K) + size_t(k)];
                                if (av == 0.0f) continue;
                                const float* br = bpp + size_t(k) * size_t(N);
                                for (int64_t j = 0; j < N; ++j) rr[j] += av * br[j];
                            }
                        }
                    }
                });
            } else if (n.op == "Add" || n.op == "Mul" || n.op == "Div" || n.op == "Sub") {
                // An operand is either a tensor an earlier node produced or an initializer (a bias vector, the 1/sqrt(d)
                // scalar); init_f32() handles the second without a separate code path at every call site.
                auto operand = [&](const std::string& name) -> const Tensor& {
                    return t.count(name) != 0 ? need(name) : init_f32(name);
                };
                if (n.ins.size() < 2) fail(where() + ": needs two operands");
                broadcast_binary(operand(n.ins[0]), operand(n.ins[1]), n.op, &r);
            } else if (n.op == "Erf") {
                const Tensor& a = need(n.ins[0]);
                r.dims = a.dims;
                map_elements(a.data, &r.data, [](float v) { return std::erf(v); });
            } else if (n.op == "Gelu") {
                const Tensor& a = need(n.ins[0]);
                r.dims = a.dims;
                const auto ap = n.attrs.find("approximate");
                (void)ap;   // ONNX spells it as a string; the export here is 'none', which is what audio_ops::gelu_erf is
                map_elements(a.data, &r.data, [](float v) { return audio::gelu_erf(v); });
            } else if (n.op == "LayerNormalization") {
                const Tensor& a = need(n.ins[0]);
                const Tensor& scale = init_f32(n.ins[1]);
                const Tensor* bias = (n.ins.size() > 2 && !n.ins[2].empty()) ? &init_f32(n.ins[2]) : nullptr;
                const int64_t axis = n.attrs.count("axis") ? n.attrs.at("axis") : -1;
                if (axis != -1 && axis != int64_t(a.dims.size()) - 1) fail(where() + ": only the last axis is implemented");
                const int64_t nrm = a.dims.back();
                const float eps = n.attrs_float.count("epsilon") ? n.attrs_float.at("epsilon") : 1e-5f;
                if (int64_t(scale.data.size()) != nrm) fail(where() + ": scale is not the normalised width");
                r.dims = a.dims;
                r.data.resize(a.data.size());
                parallel_units(a.data.size() / size_t(nrm), [&](size_t row) {   // per row, as above (engine#1783)
                    audio::layer_norm(a.data.data() + row * size_t(nrm), scale.data.data(),
                                      bias != nullptr ? bias->data.data() : nullptr, int(nrm), eps,
                                      r.data.data() + row * size_t(nrm));
                });
            } else if (n.op == "Softmax") {
                const Tensor& a = need(n.ins[0]);
                const int64_t axis = n.attrs.count("axis") ? n.attrs.at("axis") : -1;
                if (axis != -1 && axis != int64_t(a.dims.size()) - 1) fail(where() + ": only the last axis is implemented");
                r = a;
                const int64_t nrm = a.dims.back();
                // engine#1783: rows are independent and each keeps its own serial arithmetic, so splitting them over
                // threads moves no bit (attention's 12 x 1500 rows of 1500 per layer were the serial term).
                parallel_units(r.data.size() / size_t(nrm), [&](size_t row) {
                    audio::softmax_row(r.data.data() + row * size_t(nrm), int(nrm));
                });
            } else if (n.op == "Transpose") {
                // `any_t`, not `need`: the operand can be an initializer. Whisper's tied output head is
                // Transpose(embed_tokens.weight); in the export's order the Gather loads that table first, but a sorted
                // graph runs the Transpose first, and `need` (produced tensors only) failed it at window 0 (BACKLOG 12-11).
                const Tensor& a = any_t(n.ins[0]);
                const auto it = n.attrs_list.find("perm");
                std::vector<int64_t> perm;
                if (it != n.attrs_list.end()) perm = it->second;
                else
                    for (size_t i = a.dims.size(); i-- > 0;) perm.push_back(int64_t(i));
                if (perm.size() != a.dims.size()) fail(where() + ": perm rank mismatch");
                r.dims.resize(perm.size());
                for (size_t i = 0; i < perm.size(); ++i) r.dims[i] = a.dims[size_t(perm[i])];
                r.data.resize(a.data.size());
                std::vector<size_t> in_stride(perm.size(), 1), out_stride(perm.size(), 1);
                for (size_t i = perm.size(); i-- > 1;) {
                    in_stride[i - 1] = in_stride[i] * size_t(a.dims[i]);
                    out_stride[i - 1] = out_stride[i] * size_t(r.dims[i]);
                }
                // engine#2366: the inner loop walked the output one element at a time and recomputed the source offset
                // with a dot product over all ranks (plus a carry) for every element. The output's LAST axis has a
                // constant source stride -- in_stride[perm[rank-1]] -- whatever the perm is, so it is one strided gather
                // per row: the offset is computed once, then stepped. Same reads, same writes, same order, so the result
                // is bit-identical; only the index arithmetic leaves the inner loop.
                const size_t rank = perm.size();
                const size_t width = rank == 0 ? 1 : size_t(r.dims[rank - 1]);
                const size_t rows_out = width == 0 ? 0 : r.data.size() / width;
                const size_t step = rank == 0 ? 0 : in_stride[size_t(perm[rank - 1])];
                parallel_units(rows_out, [&](size_t row) {
                    size_t src = 0, rem = row;
                    for (size_t d = rank; d-- > 1;) {
                        const size_t dim = size_t(r.dims[d - 1]);
                        src += (rem % dim) * in_stride[size_t(perm[d - 1])];
                        rem /= dim;
                    }
                    float* o = r.data.data() + row * width;
                    for (size_t j = 0; j < width; ++j) o[j] = a.data[src + j * step];
                });
            } else if (n.op == "Reshape") {
                const Tensor& a = need(n.ins[0]);
                std::vector<int64_t> want;
                auto ii = inits.find(n.ins[1]);
                if (ii != inits.end()) {
                    load_init_i64(g, *ii->second, &want);
                } else {
                    // engine#3864: the published exports COMPUTE the target (Shape -> Gather -> Concat), so the
                    // shape is a value in the node table and not an initializer. That chain is why this had to
                    // wait for Shape/Concat/Unsqueeze to exist.
                    i64_operand(n.ins[1], &want, nullptr, where());
                    if (want.empty()) fail(where() + ": the computed target shape is empty");
                }
                std::vector<int64_t> dims(want.size());
                int64_t infer = -1;
                size_t known = 1;
                for (size_t i = 0; i < want.size(); ++i) {
                    int64_t d = want[i];
                    if (d == 0) d = a.dims[i];
                    if (d == -1) {
                        if (infer >= 0) fail(where() + ": two -1");
                        infer = int64_t(i);
                        d = 1;
                    }
                    dims[i] = d;
                    known *= size_t(d);
                }
                // The payload can be int64 (a token window, a mask built from Shape) or bool, not only f32, and
                // the count to preserve is whichever one the tensor holds.
                const size_t count = a.count();
                if (infer >= 0) dims[size_t(infer)] = int64_t(count / std::max<size_t>(known, 1));
                if (nelem(dims) != count) fail(where() + ": reshape changes the element count");
                r.dims = dims;
                if (Tensor* src = take_if_last(n.ins[0])) {
                    r.data = std::move(src->data);          // engine#2399: same bits, no copy
                    r.i64 = std::move(src->i64);
                    r.b = std::move(src->b);
                } else {
                    r.data = a.data;
                    r.i64 = a.i64;
                    r.b = a.b;
                }
            } else if (n.op == "Conv") {
                const Tensor& a = need(n.ins[0]);
                // engine#1783: a weight the device already holds is not loaded; only its dims are read. The host path
                // below loads it if the device declines.
                const bool w_on_dev = t.count(n.ins[1]) == 0 && inits.count(n.ins[1]) != 0 && device_has(n.ins[1] + "#conv");
                const Tensor* wp = w_on_dev ? nullptr : &init_f32(n.ins[1]);
                const std::vector<int64_t>& wdims = w_on_dev ? inits.at(n.ins[1])->dims : wp->dims;
                const Tensor* bias = (n.ins.size() > 2 && !n.ins[2].empty()) ? &init_f32(n.ins[2]) : nullptr;
                const auto gs = n.attrs_list.find("strides");
                const auto gp = n.attrs_list.find("pads");
                const int stride = (gs != n.attrs_list.end() && !gs->second.empty()) ? int(gs->second[0]) : 1;
                const int pad = (gp != n.attrs_list.end() && !gp->second.empty()) ? int(gp->second[0]) : 0;
                if (a.dims.size() != 3 || wdims.size() != 3) fail(where() + ": only 1-D temporal Conv on (N,C,T)");
                const int64_t cin = a.dims[1], T = a.dims[2];
                const int64_t cout = wdims[0], k = wdims[2];
                if (wdims[1] != cin) fail(where() + ": kernel channels do not match the input");
                const int64_t tout = audio::conv1d_out_len(int(T), int(k), stride, pad);
                r.dims = {a.dims[0], cout, tout};
                r.data.resize(size_t(a.dims[0]) * size_t(cout) * size_t(tout));
                const auto ga = n.attrs.find("group");
                if (ga != n.attrs.end() && ga->second != 1) fail(where() + ": only group=1 is implemented");
                if (dev != nullptr) {
                    // The im2col GEMM: (tout, cin*k) x (cin*k, cout), then out[co][t] = bias[co] + C[t][co].
                    const int64_t kk = cin * k;
                    std::vector<float> bkn;
                    if (wp != nullptr) {
                        bkn.resize(size_t(kk) * size_t(cout));
                        audio::conv1d_weight_as_kn(wp->data.data(), int(cout), int(cin), int(k), bkn.data());
                    }
                    std::vector<float> acol(size_t(tout) * size_t(kk));
                    bool all = true;
                    for (int64_t n0 = 0; n0 < a.dims[0] && all; ++n0) {
                        audio::conv1d_im2col(a.data.data() + size_t(n0) * size_t(cin) * size_t(T), int(cin), int(T), int(k),
                                             stride, pad, acol.data());
                        std::vector<float> c;
                        if (!offer(n.ins[1] + "#conv", acol.data(), tout, kk, wp != nullptr ? bkn.data() : nullptr, cout, &c)) {
                            all = false;
                            break;
                        }
                        float* o = r.data.data() + size_t(n0) * size_t(cout) * size_t(tout);
                        for (int64_t co = 0; co < cout; ++co) {
                            const float bv = bias != nullptr ? bias->data[size_t(co)] : 0.0f;
                            for (int64_t tt = 0; tt < tout; ++tt)
                                o[size_t(co) * size_t(tout) + size_t(tt)] = bv + c[size_t(tt) * size_t(cout) + size_t(co)];
                        }
                    }
                    if (all) {
                        finish_node(n.op, oname, r, op_t0);
                        continue;
                    }
                }
                // engine#1783: one output channel per unit. conv1d with cout = 1 on that channel's weights, bias and output
                // row runs exactly the loop the full call runs for it, so the result is bit-identical; the mel stem's two
                // Convs were a serial 3.2 G multiply-adds per 30 s window.
                // engine#2366: four output channels per unit, not one. Per-channel calls make each output
                // element a single cin*k-long dependent float chain; four channels give four independent
                // accumulators and measured 2.63x on the [768,768,3] stride-2 stem (N=5 interleaved medians,
                // 1044 -> 398 ms) with a bit-identical result -- every channel still accumulates ci-outer /
                // j-inner in conv1d's order. The last 1..3 channels go through conv1d_channels' tail.
                if (wp == nullptr) wp = &init_f32(n.ins[1]);   // the device declined a weight it held: load it now
                const Tensor& w = *wp;
                const size_t co_blocks = (size_t(cout) + 3) / 4;
                const size_t units = size_t(a.dims[0]) * co_blocks;
                parallel_units(units, [&](size_t u) {
                    const size_t n0 = u / co_blocks, co = (u % co_blocks) * 4;
                    const size_t nco = std::min<size_t>(4, size_t(cout) - co);
                    audio::conv1d_channels(a.data.data() + n0 * size_t(cin) * size_t(T), int(cin), int(T),
                                           w.data.data() + co * size_t(cin) * size_t(k),
                                           bias != nullptr ? bias->data.data() + co : nullptr, int(nco), int(k),
                                           stride, pad, r.data.data() + (n0 * size_t(cout) + co) * size_t(tout));
                });
            } else if (n.op == "Gather") {
                // The token embedding: axis 0, indices are the int64 token window. engine#3864: gathering from a
                // SMALL int64 vector is how the published exports read a shape (`Shape -> Gather(2)` is one
                // dimension as a scalar), so the payload decides the branch -- values out of an i64 vector, or
                // rows out of a f32 table -- and both share the index rule, negative indices included.
                const Tensor& a = any_t(n.ins[0]);
                const Tensor& ix = any_t(n.ins[1]);
                if (ix.i64.empty()) fail(where() + ": indices are not int64");
                const int64_t axis = n.attrs.count("axis") ? n.attrs.at("axis") : 0;
                if (axis != 0) fail(where() + ": only axis 0 is implemented");
                if (a.dims.empty()) fail(where() + ": gathering from a scalar");
                const int64_t rows = a.dims[0];
                const size_t row = a.i64.empty() ? (a.data.size() / size_t(rows)) : (a.i64.size() / size_t(rows));
                r.dims = ix.dims;
                for (size_t i = 1; i < a.dims.size(); ++i) r.dims.push_back(a.dims[i]);
                if (!a.i64.empty()) r.i64.resize(ix.i64.size() * row);
                else r.data.resize(ix.i64.size() * row);
                for (size_t i = 0; i < ix.i64.size(); ++i) {
                    int64_t src = ix.i64[i];
                    if (src < 0) src += rows;
                    if (src < 0 || src >= rows) fail(where() + ": index out of range");
                    if (!a.i64.empty())
                        std::copy(a.i64.begin() + std::ptrdiff_t(size_t(src) * row),
                                  a.i64.begin() + std::ptrdiff_t((size_t(src) + 1) * row),
                                  r.i64.begin() + std::ptrdiff_t(i * row));
                    else
                        std::memcpy(r.data.data() + i * row, a.data.data() + size_t(src) * row, row * 4);
                }
            } else if (n.op == "Equal" || n.op == "Less") {
                // Both comparisons, one implementation: they differ in the operator and in nothing else, and both
                // need FULL broadcasting. The causal mask is `Less(positions[128,1], positions[1,128])`, so a
                // scalar-only broadcast produced a 128x1 result for an op that yields 128x128 -- the first place
                // the published decoder diverged from onnxruntime after the mask fill was fixed (engine#3864).
                // The KIND per operand is not a property of the node either: the same chain compares int64
                // positions against an int64 bound from Shape, then a float mask against a float constant, so
                // each element is promoted to double.
                const Tensor& a = any_t(n.ins[0]);
                const Tensor& b = any_t(n.ins[1]);
                const bool less = n.op == "Less";
                const Broadcast pb = plan_broadcast(a.dims, b.dims);
                r.dims = pb.dims;
                const size_t total = nelem(pb.dims);
                r.b.assign(total, 0);
                const auto num_at = [](const Tensor& t, size_t i) -> double {
                    if (!t.i64.empty()) return double(t.i64[i]);
                    if (!t.b.empty()) return double(t.b[i]);
                    return t.data.empty() ? 0.0 : double(t.data[i]);
                };
                if (a.count() == 0 || b.count() == 0) fail(where() + ": an operand is empty");
                std::vector<size_t> idx(pb.dims.size(), 0);
                for (size_t o = 0; o < total; ++o) {
                    const size_t ia = bcast_index(pb.dims, a.dims, idx);
                    const size_t ib = bcast_index(pb.dims, b.dims, idx);
                    if (ia >= a.count() || ib >= b.count()) fail(where() + ": an index is past the end of an operand");
                    r.b[o] = (less ? num_at(a, ia) < num_at(b, ib) : num_at(a, ia) == num_at(b, ib)) ? 1 : 0;
                    for (size_t d = idx.size(); d-- > 0;) {
                        if (++idx[d] < size_t(pb.dims[d])) break;
                        idx[d] = 0;
                    }
                }
            } else if (n.op == "Not") {
                const Tensor& a = any_t(n.ins[0]);
                if (a.b.empty()) fail(where() + ": operand is not a mask");
                r.dims = a.dims;
                r.b.resize(a.b.size());
                for (size_t i = 0; i < a.b.size(); ++i) r.b[i] = a.b[i] ? 0 : 1;
            } else if (n.op == "Where") {
                // The causal-mask pattern in this family is Where(mask, -inf_scalar, 0_scalar): the *condition* carries the
                // shape, so broadcasting only the two value operands would collapse the result to one element.
                const Tensor& c = any_t(n.ins[0]);
                const Tensor& a = any_t(n.ins[1]);
                const Tensor& bb2 = any_t(n.ins[2]);
                if (c.b.empty()) fail(where() + ": condition is not a mask");
                std::vector<int64_t> vals = plan_broadcast(a.dims, bb2.dims).dims;
                r.dims = plan_broadcast(vals, c.dims).dims;
                const size_t total = nelem(r.dims);
                // engine#3864: the two value operands are read through per-element accessors, so a Where whose
                // branches are one int64 token and one float constant -- which the mask algebra does produce --
                // does not read the empty payload of the wrong kind (it was a segfault on the decoder's mask).
                const bool use_i64 = !a.i64.empty() || !bb2.i64.empty();
                if (use_i64) r.i64.resize(total, 0);
                else r.data.resize(total, 0.0f);
                const auto num_f = [](const Tensor& t, size_t i) -> float {
                    if (!t.data.empty()) return t.data[i];
                    if (!t.i64.empty()) return float(t.i64[i]);
                    return t.b.empty() ? 0.0f : float(t.b[i]);
                };
                const auto num_i = [](const Tensor& t, size_t i) -> int64_t {
                    if (!t.i64.empty()) return t.i64[i];
                    if (!t.data.empty()) return int64_t(t.data[i]);
                    return t.b.empty() ? 0 : int64_t(t.b[i]);
                };
                if (c.b.size() != nelem(c.dims) || a.count() == 0 || bb2.count() == 0)
                    fail(where() + ": an operand is empty");
                std::vector<size_t> idx(r.dims.size(), 0);
                for (size_t o = 0; o < total; ++o) {
                    const size_t ci = bcast_index(r.dims, c.dims, idx);
                    const size_t ia = bcast_index(r.dims, a.dims, idx);
                    const size_t ib = bcast_index(r.dims, bb2.dims, idx);
                    if (ci >= c.b.size() || ia >= a.count() || ib >= bb2.count())
                        fail(where() + ": an index is past the end of an operand");
                    if (use_i64) r.i64[o] = c.b[ci] ? num_i(a, ia) : num_i(bb2, ib);
                    else r.data[o] = c.b[ci] ? num_f(a, ia) : num_f(bb2, ib);
                    for (size_t d = idx.size(); d-- > 0;) {
                        if (++idx[d] < size_t(r.dims[d])) break;
                        idx[d] = 0;
                    }
                }
            } else if (n.op == "Trilu") {
                // The causal mask. ONNX zeroes the masked triangle, which for the float form is the "large constant" the
                // following Equal/Where pair looks for; an int64 input is zeroed the same way.
                const Tensor& a = any_t(n.ins[0]);
                const int64_t k = n.attrs.count("k") ? n.attrs.at("k") : 0;
                const bool upper = n.attrs.count("upper") ? n.attrs.at("upper") != 0 : true;
                if (a.dims.size() < 2) fail(where() + ": needs a matrix");
                const int64_t R = a.dims[a.dims.size() - 2], C = a.dims.back();
                r.dims = a.dims;
                r.data = a.data;
                r.i64 = a.i64;
                const size_t mat = size_t(R * C);
                for (size_t base = 0; base + mat <= a.count(); base += mat) {
                    for (int64_t i = 0; i < R; ++i) {
                        for (int64_t j = 0; j < C; ++j) {
                            const bool keep = upper ? (j >= i + k) : (j <= i + k);
                            if (keep) continue;
                            if (!r.i64.empty()) r.i64[base + size_t(i * C + j)] = 0;
                            else r.data[base + size_t(i * C + j)] = 0.0f;
                        }
                    }
                }
            } else if (n.op == "Slice") {
                const Tensor& a = any_t(n.ins[0]);
                std::vector<int64_t> starts, ends, axes, steps;
                // engine#3864: the bounds can be COMPUTED (Shape -> Gather -> Concat), which is how the published
                // decoder slices its position block; they are read through the same int64 operand reader the other
                // shape ops use rather than demanding an initializer.
                auto shape_op = [&](size_t which, std::vector<int64_t>* dst) {
                    i64_operand(n.ins[which], dst, nullptr, where());
                };
                if (n.ins.size() < 3) fail(where() + ": needs starts/ends");
                shape_op(1, &starts);
                shape_op(2, &ends);
                if (n.ins.size() > 3) shape_op(3, &axes);
                if (n.ins.size() > 4) shape_op(4, &steps);
                if (axes.empty())
                    for (size_t i = 0; i < starts.size(); ++i) axes.push_back(int64_t(i));
                if (steps.empty())
                    for (size_t i = 0; i < starts.size(); ++i) steps.push_back(1);
                // Partial-rank slicing: an axis the node does not name is taken whole. Whisper's decoder slices one axis
                // at a time (the position embedding, the logits' last position), so a full-rank-only rule refuses it.
                std::vector<int64_t> from(a.dims.size(), 0), cnt = a.dims, step(a.dims.size(), 1);
                for (size_t i = 0; i < axes.size(); ++i) {
                    const size_t ax = size_t(axes[i]);
                    if (ax >= a.dims.size()) fail(where() + ": axis out of range");
                    int64_t st = starts[i] < 0 ? starts[i] + a.dims[ax] : starts[i];
                    int64_t en = ends[i] < 0 ? ends[i] + a.dims[ax] : ends[i];
                    st = std::max<int64_t>(0, std::min(st, a.dims[ax]));
                    en = std::max<int64_t>(st, std::min(en, a.dims[ax]));
                    from[ax] = st;
                    step[ax] = steps[i];
                    cnt[ax] = (en - st + steps[i] - 1) / steps[i];
                }
                for (size_t ax = 0; ax < step.size(); ++ax)
                    if (step[ax] != 1) fail(where() + ": only unit steps are implemented");
                r.dims = cnt;
                r.data.resize(nelem(cnt));
                r.i64.resize(a.i64.empty() ? 0 : nelem(cnt));
                std::vector<size_t> stride(a.dims.size(), 1);
                for (size_t i = a.dims.size(); i-- > 1;) stride[i - 1] = stride[i] * size_t(a.dims[i]);
                std::vector<int64_t> idx(cnt.size(), 0);
                for (size_t o = 0; o < nelem(cnt); ++o) {
                    size_t src = 0;
                    for (size_t d = 0; d < idx.size(); ++d) src += size_t(from[d] + idx[d]) * stride[d];
                    if (!a.i64.empty()) r.i64[o] = a.i64[src];
                    else r.data[o] = a.data[src];
                    for (size_t d = idx.size(); d-- > 0;) {
                        if (++idx[d] < cnt[d]) break;
                        idx[d] = 0;
                    }
                }
            } else if (n.op == "Shape") {
                // The input's dims as an int64 vector. The published exports build their Reshape targets out of it
                // (Shape -> Gather -> Unsqueeze -> Concat), which is how a dynamic-shape LayerNorm is spelled.
                std::vector<int64_t> d;
                i64_operand(n.ins[0], nullptr, &d, where());
                r.dims = {int64_t(d.size())};
                r.i64 = d;
            } else if (n.op == "Unsqueeze" || n.op == "Squeeze") {
                const Tensor& a = any_t(n.ins[0]);
                std::vector<int64_t> axes;
                auto ai = n.attrs_list.find("axes");
                if (ai != n.attrs_list.end()) {
                    axes = ai->second;
                } else if (n.ins.size() > 1) {          // opset 13+: axes is an input, usually an initializer
                    auto ii = inits.find(n.ins[1]);
                    if (ii != inits.end()) load_init_i64(g, *ii->second, &axes);
                }
                std::vector<int64_t> d = a.dims;
                if (n.op == "Unsqueeze") {
                    const int64_t rank = int64_t(d.size() + axes.size());
                    std::vector<int64_t> marks(size_t(rank), 0);
                    for (int64_t ax : axes) {
                        int64_t a2 = ax < 0 ? ax + rank : ax;
                        if (a2 < 0 || a2 >= rank) fail(where() + ": Unsqueeze axis out of range");
                        marks[size_t(a2)] = 1;
                    }
                    std::vector<int64_t> out;
                    size_t k = 0;
                    for (int64_t pos = 0; pos < rank; ++pos)
                        out.push_back(marks[size_t(pos)] ? 1 : d[k++]);
                    r.dims = out;
                } else {
                    if (axes.empty()) {                 // no axes: drop every 1
                        for (int64_t v : d)
                            if (v != 1) r.dims.push_back(v);
                    } else {
                        const int64_t rank = int64_t(d.size());
                        std::vector<int64_t> drop;
                        for (int64_t ax : axes) {
                            int64_t a2 = ax < 0 ? ax + rank : ax;
                            if (a2 < 0 || a2 >= rank) fail(where() + ": Squeeze axis out of range");
                            if (d[size_t(a2)] != 1) fail(where() + ": Squeeze on a dimension that is not 1");
                            drop.push_back(a2);
                        }
                        for (int64_t pos = 0; pos < rank; ++pos)
                            if (std::find(drop.begin(), drop.end(), pos) == drop.end()) r.dims.push_back(d[pos]);
                    }
                }
                r.data = a.data;
                r.i64 = a.i64;
                r.b = a.b;
            } else if (n.op == "Concat") {
                // Shape algebra mixes payload types in one chain: a `Shape` slice is int64, a `<`-derived mask is
                // bool, a `Cast`ed one is int64 again. Every input is materialized into the FIRST input's payload
                // type before anything is copied, so an int64 Concat never reads a float vector (or a bool one)
                // as if it were the same buffer -- that is what segfaulted before this.
                std::vector<Tensor> conv;
                conv.reserve(n.ins.size());
                const Tensor& first = any_t(n.ins[0]);
                const bool i64_out = !first.i64.empty();
                for (const auto& in : n.ins) {
                    const Tensor& t = any_t(in);
                    const size_t want = nelem(t.dims);
                    Tensor v;
                    v.dims = t.dims;
                    if (i64_out) {
                        if (!t.i64.empty()) {
                            v.i64 = t.i64;
                        } else if (!t.data.empty()) {
                            v.i64.resize(want);
                            for (size_t i = 0; i < want; ++i) v.i64[i] = int64_t(t.data[i]);
                        } else {
                            v.i64.resize(want);
                            for (size_t i = 0; i < want; ++i) v.i64[i] = i < t.b.size() ? int64_t(t.b[i]) : 0;
                        }
                    } else {
                        if (!t.data.empty()) {
                            v.data = t.data;
                        } else if (!t.i64.empty()) {
                            v.data.resize(want);
                            for (size_t i = 0; i < want; ++i) v.data[i] = float(t.i64[i]);
                        } else {
                            v.data.resize(want);
                            for (size_t i = 0; i < want; ++i) v.data[i] = i < t.b.size() ? float(t.b[i]) : 0.0f;
                        }
                    }
                    if (v.i64.size() != want && v.data.size() != want)
                        fail(where() + ": a Concat input's dims and payload disagree");
                    conv.push_back(std::move(v));
                }
                const size_t rank = conv[0].dims.size();
                int64_t axis = n.attrs.count("axis") ? n.attrs.at("axis") : 0;
                if (axis < 0) axis += int64_t(rank);
                if (rank == 0) {                        // scalars: a Concat of them is the vector of them
                    axis = 0;
                    r.dims = {int64_t(conv.size())};
                    if (i64_out) {
                        r.i64.clear();
                        for (const Tensor& t : conv) r.i64.push_back(t.i64.empty() ? 0 : t.i64[0]);
                    } else {
                        r.data.clear();
                        for (const Tensor& t : conv) r.data.push_back(t.data.empty() ? 0.0f : t.data[0]);
                    }
                } else {
                    if (axis < 0 || size_t(axis) >= rank) fail(where() + ": Concat axis out of range");
                    std::vector<int64_t> out(rank, 0);
                    for (const Tensor& t : conv) {
                        if (t.dims.size() != rank) fail(where() + ": inputs of different rank");
                        for (size_t d = 0; d < rank; ++d)
                            if (d != size_t(axis) && t.dims[d] != conv[0].dims[d])
                                fail(where() + ": inputs disagree on a dimension other than the axis");
                        out[size_t(axis)] += t.dims[size_t(axis)];
                    }
                    const size_t total = nelem(out);
                    r.dims = out;
                    if (i64_out) r.i64.assign(total, 0);
                    else r.data.assign(total, 0.0f);
                    const size_t inner = nelem(std::vector<int64_t>(out.begin() + std::ptrdiff_t(axis) + 1, out.end()));
                    const size_t outer = nelem(std::vector<int64_t>(out.begin(), out.begin() + std::ptrdiff_t(axis)));
                    size_t at = 0;
                    for (size_t o = 0; o < outer; ++o)
                        for (const Tensor& t : conv) {
                            const size_t slab = size_t(t.dims[size_t(axis)]) * inner;
                            if (at + slab > total) fail(where() + ": Concat writes past its output");
                            if ((o + 1) * slab > (i64_out ? t.i64.size() : t.data.size()))
                                fail(where() + ": Concat reads past an input");
                            if (i64_out)
                                std::copy(t.i64.begin() + std::ptrdiff_t(o * slab),
                                          t.i64.begin() + std::ptrdiff_t((o + 1) * slab),
                                          r.i64.begin() + std::ptrdiff_t(at));
                            else
                                std::copy(t.data.begin() + std::ptrdiff_t(o * slab),
                                          t.data.begin() + std::ptrdiff_t((o + 1) * slab),
                                          r.data.begin() + std::ptrdiff_t(at));
                            at += slab;
                        }
                }
            } else if (n.op == "ReduceMean") {
                const Tensor& a = any_t(n.ins[0]);
                const size_t rank = a.dims.size();
                std::vector<int64_t> axes;
                auto ai = n.attrs_list.find("axes");
                if (ai != n.attrs_list.end()) axes = ai->second;
                else if (n.ins.size() > 1) {
                    auto ii = inits.find(n.ins[1]);
                    if (ii != inits.end()) load_init_i64(g, *ii->second, &axes);
                }
                std::vector<bool> hit(rank, false);
                if (axes.empty()) std::fill(hit.begin(), hit.end(), true);
                for (int64_t ax : axes) {
                    int64_t a2 = ax < 0 ? ax + int64_t(rank) : ax;
                    if (a2 < 0 || size_t(a2) >= rank) fail(where() + ": ReduceMean axis out of range");
                    hit[size_t(a2)] = true;
                }
                const bool keep = !n.attrs.count("keepdims") || n.attrs.at("keepdims") != 0;
                std::vector<int64_t> out;
                for (size_t d = 0; d < rank; ++d) {
                    if (hit[d]) {
                        if (keep) out.push_back(1);
                    } else {
                        out.push_back(a.dims[d]);
                    }
                }
                r.dims = out;
                r.data.assign(nelem(out), 0.0f);
                // Map every input element onto its output cell, then divide by that cell's count.
                std::vector<size_t> in_stride(rank, 1), out_stride(out.size(), 1);
                for (size_t i = rank; i-- > 1;) in_stride[i - 1] = in_stride[i] * size_t(a.dims[i]);
                for (size_t i = out.size(); i-- > 1;) out_stride[i - 1] = out_stride[i] * size_t(out[i]);
                size_t counted = 0;
                std::vector<int64_t> idx(rank, 0);
                const size_t total = nelem(a.dims);
                for (size_t e = 0; e < total; ++e) {
                    size_t src = 0, dst = 0, od = 0;
                    for (size_t d = 0; d < rank; ++d) {
                        src += size_t(idx[d]) * in_stride[d];
                        if (hit[d]) {
                            ++counted;
                            if (keep) ++od;
                        } else {
                            dst += size_t(idx[d]) * out_stride[od++];
                        }
                    }
                    r.data[dst] += a.data[src];
                    for (size_t d = rank; d-- > 0;) {
                        if (++idx[d] < a.dims[d]) break;
                        idx[d] = 0;
                    }
                }
                const size_t denom = std::max<size_t>(1, counted / std::max<size_t>(1, nelem(out)));
                for (float& v : r.data) v /= float(denom);
            } else if (n.op == "Pow") {
                const Tensor& a = any_t(n.ins[0]);
                const Tensor& b = any_t(n.ins[1]);
                const Broadcast pb = plan_broadcast(a.dims, b.dims);
                r.dims = pb.dims;
                r.data.resize(nelem(pb.dims));
                broadcast_apply(a, b, pb, &r, [](float x, float y) { return std::pow(x, y); });
            } else if (n.op == "Sqrt") {
                const Tensor& a = any_t(n.ins[0]);
                r.dims = a.dims;
                map_elements(a.data, &r.data, [](float x) { return std::sqrt(x); });
            } else if (n.op == "Cast") {
                const Tensor& a = any_t(n.ins[0]);
                r.dims = a.dims;
                const int64_t to = n.attrs.count("to") ? n.attrs.at("to") : 1;
                if (to == 1 || to == 10) {                        // -> FLOAT
                    r.data.assign(nelem(a.dims), 0.0f);
                    if (!a.i64.empty()) {
                        for (size_t i = 0; i < a.i64.size(); ++i) r.data[i] = float(a.i64[i]);
                    } else if (!a.b.empty()) {                    // a mask casts to 0.0/1.0
                        for (size_t i = 0; i < a.b.size(); ++i) r.data[i] = float(a.b[i]);
                    } else {
                        r.data = a.data;
                    }
                } else if (to == 7 || to == 6) {                  // -> INT64 / INT32
                    r.i64.assign(nelem(a.dims), 0);
                    if (!a.i64.empty()) r.i64 = a.i64;
                    else if (!a.b.empty())
                        for (size_t i = 0; i < a.b.size(); ++i) r.i64[i] = int64_t(a.b[i]);
                    else
                        for (size_t i = 0; i < a.data.size(); ++i) r.i64[i] = int64_t(a.data[i]);
                } else if (to == 9) {                             // -> BOOL
                    r.b.assign(nelem(a.dims), 0);
                    if (!a.b.empty()) r.b = a.b;
                    else if (!a.i64.empty())
                        for (size_t i = 0; i < a.i64.size(); ++i) r.b[i] = a.i64[i] != 0;
                    else
                        for (size_t i = 0; i < a.data.size(); ++i) r.b[i] = a.data[i] != 0.0f;
                } else {
                    fail(where() + ": Cast to dtype " + std::to_string(to) + " is not implemented");
                }
            } else if (n.op == "ConstantOfShape") {
                std::vector<int64_t> dims;
                i64_operand(n.ins[0], &dims, nullptr, where());
                for (int64_t& d : dims)
                    if (d < 0) fail(where() + ": ConstantOfShape with a symbolic dimension");
                // The fill is a TENSOR attribute (dtype + one element), and it is not decoration: whisper builds
                // its attention mask as ConstantOfShape(-FLT_MAX), so filling zeros -- which this did, and does not
                // now -- left the decoder with no mask at all and made every token attend to every other. Measured
                // against onnxruntime on the same graph: this node was the first divergence, 3.4e+38 out.
                float v = 0.0f;
                auto vt = n.attrs_tensor.find("value");
                if (vt != n.attrs_tensor.end() && vt->second.raw != nullptr && vt->second.raw_len >= 4) {
                    if (vt->second.dtype == 1 || vt->second.dtype == 10) {
                        float f = 0.0f;
                        std::memcpy(&f, vt->second.raw, sizeof f);
                        v = f;
                    } else if (vt->second.dtype == 7 && vt->second.raw_len >= 8) {
                        int64_t i = 0;
                        std::memcpy(&i, vt->second.raw, sizeof i);
                        v = float(i);
                    } else if (vt->second.dtype == 6) {
                        int32_t i32 = 0;
                        std::memcpy(&i32, vt->second.raw, sizeof i32);
                        v = float(i32);
                    }
                }
                r.dims = dims;
                r.data.assign(nelem(dims), v);
            } else if (n.op == "Range") {
                std::vector<int64_t> vs, vl, vd;
                i64_operand(n.ins[0], &vs, nullptr, where());
                i64_operand(n.ins[1], &vl, nullptr, where());
                i64_operand(n.ins[2], &vd, nullptr, where());
                if (vs.empty() || vl.empty() || vd.empty()) fail(where() + ": Range needs three scalars");
                const double start = double(vs[0]);
                const double limit = double(vl[0]);
                const double delta = double(vd[0]);
                const bool i64_out = true;   // the exports' Ranges are index ranges (`arange`), always integral
                if (delta == 0.0) fail(where() + ": Range with a zero delta");
                const size_t n_rng = size_t(std::max<double>(0.0, std::ceil((limit - start) / delta)));
                if (n_rng > (size_t(1) << 24)) fail(where() + ": Range would produce " + std::to_string(n_rng) + " values");
                r.dims = {int64_t(n_rng)};
                if (i64_out) {
                    r.i64.resize(n_rng);
                    for (size_t i = 0; i < n_rng; ++i) r.i64[i] = int64_t(start + double(i) * delta);
                } else {
                    r.data.resize(n_rng);
                    for (size_t i = 0; i < n_rng; ++i) r.data[i] = float(start + double(i) * delta);
                }
            } else if (n.op == "Expand") {
                const Tensor& a = any_t(n.ins[0]);
                auto ii = inits.find(n.ins[1]);
                std::vector<int64_t> want;
                (void)ii;
                i64_operand(n.ins[1], &want, nullptr, where());
                if (want.size() < a.dims.size())
                    fail(where() + ": Expand target has rank " + std::to_string(want.size()) + " below the input's " +
                         std::to_string(a.dims.size()));
                for (int64_t v : want)
                    if (v <= 0) fail(where() + ": Expand target has a dimension of " + std::to_string(v));
                if (nelem(want) > (size_t(1) << 28)) fail(where() + ": Expand target is too large to materialize");
                const Broadcast pe = plan_broadcast(a.dims, want);
                if (pe.dims != want) fail(where() + ": Expand target is not a broadcast of the input");
                r.dims = want;
                // engine#3864: the payload kinds are three, not two -- the decoder expands a BOOL mask to the
                // attention shape, and the old float branch read `a.data` on it (empty) and produced garbage that
                // then flowed through Cast into the mask. One index walk, one destination per kind.
                if (!a.b.empty()) {
                    r.b.assign(nelem(want), 0);
                    std::vector<size_t> in_stride(a.dims.size(), 1);
                    for (size_t i = a.dims.size(); i-- > 1;) in_stride[i - 1] = in_stride[i] * size_t(a.dims[i]);
                    const size_t rank_e = want.size();
                    std::vector<int64_t> idx(rank_e, 0);
                    const size_t total = nelem(want);
                    const size_t lead = rank_e - a.dims.size();
                    for (size_t e = 0; e < total; ++e) {
                        size_t src = 0;
                        for (size_t d = 0; d < a.dims.size(); ++d) {
                            const int64_t v = idx[d + lead];
                            src += size_t(a.dims[d] == 1 ? 0 : v) * in_stride[d];
                        }
                        r.b[e] = a.b[src];
                        for (size_t d = rank_e; d-- > 0;) {
                            if (++idx[d] < want[d]) break;
                            idx[d] = 0;
                        }
                    }
                } else if (!a.i64.empty()) {
                    r.i64.assign(nelem(want), 0);
                    // reuse the float path on a copy, then re-index: indexes are small, so do it directly.
                    std::vector<size_t> in_stride(a.dims.size(), 1);
                    for (size_t i = a.dims.size(); i-- > 1;) in_stride[i - 1] = in_stride[i] * size_t(a.dims[i]);
                    const size_t rank_e = want.size();
                    std::vector<size_t> out_stride(rank_e, 1);
                    for (size_t i = rank_e; i-- > 1;) out_stride[i - 1] = out_stride[i] * size_t(want[i]);
                    std::vector<int64_t> idx(rank_e, 0);
                    const size_t total = nelem(want);
                    const size_t lead = rank_e - a.dims.size();
                    for (size_t e = 0; e < total; ++e) {
                        size_t src = 0;
                        for (size_t d = 0; d < a.dims.size(); ++d) {
                            const int64_t v = idx[d + lead];
                            src += size_t(a.dims[d] == 1 ? 0 : v) * in_stride[d];
                        }
                        r.i64[e] = a.i64[src];
                        for (size_t d = rank_e; d-- > 0;) {
                            if (++idx[d] < want[d]) break;
                            idx[d] = 0;
                        }
                    }
                } else {
                    r.data.assign(nelem(want), 0.0f);
                    std::vector<size_t> in_stride(a.dims.size(), 1);
                    for (size_t i = a.dims.size(); i-- > 1;) in_stride[i - 1] = in_stride[i] * size_t(a.dims[i]);
                    const size_t rank_e = want.size();
                    std::vector<int64_t> idx(rank_e, 0);
                    const size_t total = nelem(want);
                    const size_t lead = rank_e - a.dims.size();
                    for (size_t e = 0; e < total; ++e) {
                        size_t src = 0;
                        for (size_t d = 0; d < a.dims.size(); ++d) {
                            const int64_t v = idx[d + lead];
                            src += size_t(a.dims[d] == 1 ? 0 : v) * in_stride[d];
                        }
                        r.data[e] = a.data[src];
                        for (size_t d = rank_e; d-- > 0;) {
                            if (++idx[d] < want[d]) break;
                            idx[d] = 0;
                        }
                    }
                }
            } else {
                fail(where() + " is not implemented; the pack needs an op this executor does not have");
            }
            finish_node(n.op, oname, r, op_t0);
        }
        if (op_times) {
            std::vector<std::pair<double, std::string>> order;
            double total = 0.0;
            for (const auto& kv : op_ms) { order.push_back({kv.second.first, kv.first}); total += kv.second.first; }
            std::sort(order.rbegin(), order.rend());
            std::fprintf(stderr, "[audio-op] %zu nodes, %.1f ms, %zu thread(s)\n", g.nodes.size(), total, audio_thread_count());
            for (const auto& o : order)
                std::fprintf(stderr, "[audio-op] %-20s %6ld calls %10.1f ms\n", o.second.c_str(), op_ms[o.second].second, o.first);
        }
        if (node_times) {
            for (const auto& l : node_lines) std::fputs(l.c_str(), stderr);
            std::fprintf(stderr, "[audio-node] %zu node(s)\n", node_lines.size());
        }

        const std::string want = out_name.empty() ? (g.outputs.empty() ? std::string() : g.outputs[0]) : out_name;
        const auto it = t.find(want);
        if (it == t.end()) fail("output '" + want + "' was never produced");
        out->dims = it->second.dims;
        out->data = it->second.data;
        out->fused_attention_groups = fused_groups;
        out->folded_epilogues = folded;
        out->npu_attention_groups = npu_attn_groups;
        out->i64 = it->second.i64;
        out->b = it->second.b;
        if (step_cache) {
            for (const auto& nm : frontier) {
                const auto ft = t.find(nm);
                if (ft == t.end()) fail("step cache: invariant tensor '" + nm + "' was never produced");
                DecoderStepCache::Saved s;
                s.dims = std::move(ft->second.dims);
                s.data = std::move(ft->second.data);
                s.i64 = std::move(ft->second.i64);
                s.b = std::move(ft->second.b);
                sc->frontier[nm] = std::move(s);
            }
            if (!sc->filled) {
                sc->invariant_nodes = 0;
                for (char c : invariant) sc->invariant_nodes += size_t(c != 0);
            }
            for (const auto& ti : g.init_tensors) {
                const auto it2 = t.find(ti.name);
                if (it2 == t.end()) continue;
                DecoderStepCache::Saved s;
                s.dims = std::move(it2->second.dims);
                s.data = std::move(it2->second.data);
                s.i64 = std::move(it2->second.i64);
                s.b = std::move(it2->second.b);
                sc->inits[ti.name] = std::move(s);
            }
            if (sc->incremental) {
                sc->prev.clear();
                for (size_t i = 0; i < g.nodes.size(); ++i) {
                    if (invariant[i]) continue;
                    for (const auto& o : g.nodes[i].outs) {
                        const auto ot = t.find(o);
                        if (o.empty() || ot == t.end() || ot->second.data.empty()) continue;
                        DecoderStepCache::Saved s;
                        s.dims = ot->second.dims;
                        s.data = std::move(ot->second.data);
                        sc->prev[o] = std::move(s);
                    }
                }
            }
            sc->filled = true;
            (void)skipped_invariant;
        }
        return true;
    } catch (const std::exception& e) {
        if (sc != nullptr) { sc->filled = false; sc->frontier.clear(); sc->prev.clear(); sc->inits.clear(); }
        if (why != nullptr) *why = e.what();
        return false;
    }
}

}  // namespace

bool run_audio_graph(const OnnxGraphInfo& g, const float* mel, int64_t mel_bins, int64_t frames, const std::string& out_name,
                     AudioRunResult* out, std::string* why) {
    return run_audio_graph(g, mel, mel_bins, frames, out_name, out, why, nullptr);
}

bool run_audio_graph(const OnnxGraphInfo& g, const float* mel, int64_t mel_bins, int64_t frames, const std::string& out_name,
                     AudioRunResult* out, std::string* why, AudioGemm* dev) {
    std::map<std::string, Tensor> seed;
    Tensor in;
    in.dims = {1, mel_bins, frames};
    in.data.assign(mel, mel + size_t(mel_bins) * size_t(frames));
    if (g.inputs.empty()) {
        if (why != nullptr) *why = "graph declares no input";
        return false;
    }
    seed[g.inputs[0]] = std::move(in);
    return run_graph_impl(g, std::move(seed), out_name, out, why, dev);
}

bool run_decoder_graph(const OnnxGraphInfo& g, const int64_t* tokens, int64_t n_tokens, const float* xa,
                       const std::vector<int64_t>& xa_dims, const std::string& out_name, AudioRunResult* out,
                       std::string* why, DecoderStepCache* cache) {
    if (g.inputs.size() < 1) {
        if (why != nullptr) *why = "graph declares no input";
        return false;
    }
    std::map<std::string, Tensor> seed;
    Tensor toks;
    toks.dims = {1, n_tokens};
    toks.i64.assign(tokens, tokens + size_t(n_tokens));
    seed[g.inputs[0]] = std::move(toks);
    if (g.inputs.size() > 1) {
        if (xa == nullptr || xa_dims.empty()) {
            if (why != nullptr) *why = "the graph has a second input (cross-attention) but none was supplied";
            return false;
        }
        Tensor x;
        x.dims = xa_dims;
        x.data.assign(xa, xa + nelem(xa_dims));
        seed[g.inputs[1]] = std::move(x);
    }
    if (cache != nullptr) cache->window = n_tokens;
    return run_graph_impl(g, std::move(seed), out_name, out, why, nullptr, cache, cache != nullptr ? g.inputs[0] : std::string());
}

bool run_decoder_graph(const OnnxGraphInfo& g, const int64_t* tokens, int64_t n_tokens, const float* xa,
                       const std::vector<int64_t>& xa_dims, const std::string& out_name, AudioRunResult* out,
                       std::string* why) {
    return ONEBIT_JOIN(tu_, ONEBIT_AUDIO_TU_SUFFIX)::run_decoder_graph(g, tokens, n_tokens, xa, xa_dims, out_name, out, why, nullptr);
}


// engine#1783: offer every weight product of `g` once, with an all-zero activation of `rows` rows, so the device packs and
// caches each weight before the first window instead of during it. Same keys and the same B the executor builds (the fused
// groups, the projections, the Conv stems as im2col weights), so the executor finds every weight cached. The products'
// results are discarded. Returns the number of weights offered; a decline is not an error (the executor will run that
// product on the host, as it would have anyway).
int prefill_audio_device(const OnnxGraphInfo& g, int64_t rows, AudioGemm* dev, std::string* why) {
    if (dev == nullptr || !dev->gemm || rows <= 0) return 0;
    try {
        std::map<std::string, const OnnxInit*> inits;
        for (const auto& ti : g.init_tensors) inits[ti.name] = &ti;
        auto load = [&](const std::string& name) {
            Tensor v;
            v.dims = dims_of(*inits.at(name));
            load_init_f32(g, *inits.at(name), &v);
            return v;
        };
        int offered = 0;
        std::vector<float> zeros, c;
        auto offer = [&](const std::string& key, int64_t K, const float* B, int64_t N) {
            zeros.assign(size_t(rows) * size_t(K), 0.0f);
            std::string w;
            if (dev->cached && dev->cached(key)) return;
            if (dev->gemm(key, zeros.data(), rows, K, B, N, &c, &w)) ++offered;
        };
        std::vector<char> grouped(g.nodes.size(), 0);
        for (const auto& kv : projection_groups(g, inits)) {
            const auto& members = kv.second;
            const int64_t K = inits.at(g.nodes[members[0]].ins[1])->dims[0];
            int64_t ntot = 0;
            for (size_t i : members) ntot += inits.at(g.nodes[i].ins[1])->dims[1];
            std::vector<float> bcat(size_t(K) * size_t(ntot), 0.0f);
            int64_t c0 = 0;
            for (size_t i : members) {
                const Tensor w = load(g.nodes[i].ins[1]);
                const int64_t ni = w.dims[1];
                for (int64_t k = 0; k < K; ++k)
                    std::copy(w.data.begin() + size_t(k) * size_t(ni), w.data.begin() + size_t(k + 1) * size_t(ni),
                              bcat.begin() + size_t(k) * size_t(ntot) + size_t(c0));
                c0 += ni;
                grouped[i] = 1;
            }
            offer(projection_group_key(g, members), K, bcat.data(), ntot);
        }
        for (size_t i = 0; i < g.nodes.size(); ++i) {
            const auto& n = g.nodes[i];
            if (grouped[i] || n.ins.size() < 2 || inits.count(n.ins[1]) == 0) continue;
            const auto& d = inits.at(n.ins[1])->dims;
            if (n.op == "MatMul" && d.size() == 2) {
                const Tensor w = load(n.ins[1]);
                offer(n.ins[1], d[0], w.data.data(), d[1]);
            } else if (n.op == "Conv" && d.size() == 3) {
                const Tensor w = load(n.ins[1]);
                const int64_t cout = d[0], cin = d[1], k = d[2];
                std::vector<float> bkn(size_t(cin * k) * size_t(cout));
                audio::conv1d_weight_as_kn(w.data.data(), int(cout), int(cin), int(k), bkn.data());
                offer(n.ins[1] + "#conv", cin * k, bkn.data(), cout);
            }
        }
        return offered;
    } catch (const std::exception& e) {
        if (why != nullptr) *why = e.what();
        return -1;
    }
}

}  // namespace onebit::npu::pack_import

}  // inline namespace tu_<suffix>
