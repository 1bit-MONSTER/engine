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

// Memory admission for `1bit serve` (docs/serve.md, "Will it fit?"): before a llama-server starts,
// estimate what it will hold and refuse at once, with the numbers, when the box does not have it.
//
// ggml-hrx reports free memory == total, so llama.cpp's own --fit sees the whole GTT pool free
// whatever is loaded, and a load that cannot fit runs into an allocation failure or the box's OOM
// minutes later. The estimate follows tools/mem-budget/mem_budget.py (checked against HRX0 server
// logs) from the GGUF header alone, no weights read:
//   weights   all GGUF shards plus planned conversion and tied copies
//   KV        per attention layer: n_head_kv x (key + value length) x context x cache type bytes;
//             MLA (kv_lora_rank): kv_lora_rank + rope dims per token, no separate V; a hybrid
//             gated delta-net (qwen35*, qwen3next): one layer in full_attention_interval; per-layer
//             head_count_kv arrays: the layers with heads; sliding-window layers: the window
//   state     gated delta-net recurrent state, per sequence
//   compute   512 MiB (HRX measured 20-505 MiB)
//   extras    mmproj and draft / MTP files, and the KV of a draft model
// Refused when that need is larger than what is free: min(GTT free, MemAvailable) on HRX
// (the GTT pool is the same DRAM), MemAvailable on the CPU - and refused outright when the load
// would land past the GTT ceiling, whatever is free (engine #680): the ceiling is GTT total minus
// a 16 GiB reserve (GGML_HRX_GTT_RESERVE_MB, the knob ggml-hrx uses too), and #680 is a gfxhub page
// fault plus a MODE2 reset at 106.5 GiB of 120, i.e. 13.5 GiB of headroom was not enough once the
// runtime's own allocations landed. The HRX graph-program cache (cap 64, 2.2-8.7 GiB measured) and
// engine #315's 95 GiB zone still only warn inside the ceiling: they grow after load.
#pragma once

#include "fa_default.h"
#include "gguf_meta.h"
#include <optional>
#include "sysinfo.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

namespace onebit::admit {

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;

// The GTT reserve the ceiling keeps free for the driver and for what grows after load (engine #680).
// The same knob ggml-hrx reads (fork PR #166), so the pre-launch refusal and the allocation-time
// backstop cannot disagree about where the wall is.
constexpr uint64_t kGttReserveDefaultMiB = 16384;

// PRECEDENCE, stated once so a future change knows what it must match: the explicit knob (GGML_HRX_GTT_RESERVE_MB),
// then the 16 GiB cap, then a quarter of the pool. The fork's copy of this function carries the same three rules and
// must keep carrying them -- the planner refuses a load the allocation-time backstop would allow, or the reverse, if
// the two disagree.
//
// engine#2986: the 16 GiB default was sized on a 120 GiB GTT box (#680) and is right there, but it is a *fixed* number:
// on a machine whose GTT is 16 GiB (a 32 GB box) it leaves a ceiling of zero, so HRX refuses every model -- and on a 16 GB
// box (about 8 GiB GTT) it refuses before arithmetic. The reserve therefore scales with the pool it protects: a quarter of
// GTT, capped at the measured 16 GiB. For GTT >= 64 GiB that is exactly the old number (so #680's headroom is unchanged,
// bit for bit); below it the box keeps three quarters of its pool usable instead of losing all of it.
inline uint64_t gtt_reserve_bytes(uint64_t gtt_total) {
    // engine#2986 follow-up: only a whole, non-negative number of MiB is an override. std::atoll read an empty or mistyped
    // value ("", "abc") as 0, so GGML_HRX_GTT_RESERVE_MB= removed the reserve outright -- failing open. Anything else is
    // ignored and the default stands. Whitespace around the number is accepted on both ends ("512\n" from a file or a
    // shell substitution is 512), so the knob never half-works. The bound, 2^43 MiB, keeps the MiB-to-bytes product
    // inside 64 bits. The fork's pool_reserve_bytes parses it with the same rule and the same bound, written the same way.
    if (const char* e = std::getenv("GGML_HRX_GTT_RESERVE_MB")) {
        constexpr long long kMaxOverrideMiB = 1LL << 43;
        char* end = nullptr;
        const long long mb = std::strtoll(e, &end, 10);
        const bool digits = end != e;
        while (digits && std::isspace(static_cast<unsigned char>(*end))) ++end;
        if (digits && *end == '\0' && mb >= 0 && mb <= kMaxOverrideMiB) return uint64_t(mb) * kMiB;
    }
    // engine#2995 review: `gtt_total == 0` means the pool could not be READ, not that it is empty. Without this line
    // `quarter` is 0, `0 < cap` is true, and the function returns no reserve at all -- failing open on exactly the input
    // where the answer is unknown, so a 32 GB box whose GTT read fails would be admitted like a box with an infinite pool.
    // The measured-safe value is the right answer to "I cannot tell".
    if (gtt_total == 0) return kGttReserveDefaultMiB * kMiB;
    const uint64_t quarter = gtt_total / 4;
    const uint64_t cap     = kGttReserveDefaultMiB * kMiB;
    return quarter < cap ? quarter : cap;
}

// The metadata a size estimate needs: integer scalars, integer arrays and general.architecture.
struct GgufHeader {
    bool ok = false;
    std::string arch;
    std::map<std::string, long long> ints;
    std::map<std::string, std::vector<long long>> arrays;

    long long get(const std::string& key, long long dflt = -1) const {
        if (auto it = ints.find(arch + "." + key); it != ints.end()) return it->second;
        return dflt;
    }
    const std::vector<long long>* array(const std::string& key) const {
        auto it = arrays.find(arch + "." + key);
        return it == arrays.end() ? nullptr : &it->second;
    }
};

inline GgufHeader read_gguf_header(const std::string& path) {
    GgufHeader h;
    std::ifstream f(path, std::ios::binary);
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), std::streamsize(n))); };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(&magic, 4) || magic != 0x46554747u || !rd(&version, 4) || version < 2 || !rd(&n_tensors, 8) || !rd(&n_kv, 8))
        return h;
    auto str = [&](std::string* out) {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (1u << 20)) return false;
        if (!out) return static_cast<bool>(f.ignore(static_cast<std::streamsize>(n)));
        out->resize(n);
        return rd(out->data(), n);
    };
    static const int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    auto scalar = [](uint32_t t) { return t < 13 ? size[t] : -1; };
    // bool (7) counts as 0/1: gguf-py writes a list of Python bools, e.g. a sliding_window_pattern, as a bool array.
    // Without it the pattern was skipped and an unlisted arch priced every layer as windowed: a lower bound on an
    // admission gate, which is the unsafe direction (engine #1425, the #680 overrun class)
    auto is_int = [](uint32_t t) { return t <= 5 || t == 7 || t == 10 || t == 11; };
    auto as_int = [](uint32_t t, const unsigned char* b) {
        long long v = 0;
        const int n = size[t];
        std::memcpy(&v, b, size_t(n));
        const bool is_signed = t == 1 || t == 3 || t == 5 || t == 11;
        if (is_signed && n < 8 && (b[n - 1] & 0x80)) v -= 1LL << (8 * n);
        return v;
    };
    for (uint64_t i = 0; i < n_kv && i < 65536; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!str(&key) || !rd(&type, 4)) return h;
        if (type == 8) {
            std::string v;
            if (!str(key == "general.architecture" ? &v : nullptr)) return h;
            if (key == "general.architecture") h.arch = v;
        } else if (type == 9) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd(&et, 4) || !rd(&n, 8)) return h;
            if (et == 8) {
                for (uint64_t j = 0; j < n; ++j)
                    if (!str(nullptr)) return h;
            } else if (scalar(et) > 0) {
                if (is_int(et) && n <= 4096) {
                    std::vector<long long> v(n);
                    unsigned char b[8];
                    for (uint64_t j = 0; j < n; ++j) {
                        if (!rd(b, size_t(scalar(et)))) return h;
                        v[j] = as_int(et, b);
                    }
                    h.arrays[key] = std::move(v);
                } else {
                    f.ignore(static_cast<std::streamsize>(n * uint64_t(scalar(et))));
                }
            } else {
                return h;
            }
        } else if (scalar(type) > 0) {
            unsigned char b[8] = {};
            if (!rd(b, size_t(scalar(type)))) return h;
            if (is_int(type)) h.ints[key] = as_int(type, b);
        } else {
            return h;
        }
        if (!f) return h;
    }
    h.ok = true;
    return h;
}

// every shard of a split GGUF (name-00001-of-00003.gguf), or the file itself
inline std::vector<std::string> gguf_shards(const std::string& path) {
    static const std::regex split(R"((.*)-(\d{5})-of-(\d{5})\.gguf$)");
    std::smatch m;
    if (!std::regex_match(path, m, split)) return {path};
    std::vector<std::string> out;
    const int n = std::stoi(m[3]);
    for (int i = 1; i <= n; i++) {
        char part[32];
        std::snprintf(part, sizeof part, "-%05d-of-%05d.gguf", i, n);
        out.push_back(m[1].str() + part);
    }
    return out;
}

inline uint64_t file_bytes(const std::string& path) {
    uint64_t total = 0;
    for (const auto& p : gguf_shards(path)) {
        std::error_code ec;
        const auto n = std::filesystem::file_size(p, ec);
        if (!ec) total += n;
    }
    return total;
}

// bytes per element of a llama.cpp KV cache type
inline double cache_type_bytes(const std::string& t) {
    if (t == "f32") return 4;
    if (t == "q8_0") return 34.0 / 32;
    if (t == "q4_0" || t == "iq4_nl") return 18.0 / 32;
    if (t == "q4_1") return 20.0 / 32;
    if (t == "q5_0") return 22.0 / 32;
    if (t == "q5_1") return 24.0 / 32;
    return 2;  // f16, bf16
}

struct ModelNeed {
    std::string arch;
    long long n_ctx = 0;       // the context the estimate is for
    bool ctx_from_model = false;
    uint64_t weights = 0, kv = 0, state = 0;
    // The model has a sliding window this code cannot price: no pattern array this reader can use and the
    // architecture is not in the per-architecture list, so every layer is counted as windowed and kv is a LOWER
    // BOUND (engine#1425). The comment below has said so for a while; a planner cannot see a comment, and
    // admitting on a floor is the #680 overrun class -- so the check's message says it too.
    bool kv_lower_bound = false;
    long long n_head_max = 0;   // the most query heads any layer has (engine#3905: the non-FA attention buffer scales with it)
};

// One model's weights, KV and recurrent state for a context of n_ctx tokens (0: the model's own,
// as llama-server takes it) and n_seq sequences.
//
// `kv_unified`: llama-server shares ONE KV pool across slots when it is unified (`-kvu`, or no -np at
// all — measured 12-13: `llama-server -m granite-1b.gguf -ngl 0` with no -c and no -np loads
// `n_slots = 4, n_ctx_slot = 131072, kv_unified = 'true'`, one 131072-token pool, and `-np 4 -kvu`
// keeps it one pool). Without it each slot gets its own context: `-np 2` reports
// `kv_unified = 'false'` and allocates 2 x 131072, so the KV this prices has to be multiplied by
// n_seq or the estimate is short by the slot count. `--fit off` restores one pool at -np 4 -kvu;
// with --fit on it may instead shrink n_ctx_slot to --fit-ctx's 4096 floor, which only makes the
// real allocation SMALLER than this estimate.
inline ModelNeed model_need(const std::string& path, long long n_ctx, int n_seq, double k_bytes = 2, double v_bytes = 2,
                            bool kv_unified = true) {
    ModelNeed m;
    m.weights = file_bytes(path);
    const GgufHeader h = read_gguf_header(path);
    m.arch = h.arch;
    if (!h.ok || h.arch.empty()) return m;
    if (n_ctx <= 0) {
        n_ctx = std::max(0LL, h.get("context_length", 4096));
        m.ctx_from_model = true;
    }
    m.n_ctx = n_ctx;
    n_seq = std::max(1, n_seq);
    const long long n_layer_all = std::max(0LL, h.get("block_count", 0));
    const long long n_layer = std::max(0LL, n_layer_all - std::max(0LL, h.get("nextn_predict_layers", 0)));
    const long long n_head = std::max(1LL, h.get("attention.head_count", 1));
    m.n_head_max = n_head;
    if (const auto* per_layer = h.array("attention.head_count"))
        for (long long x : *per_layer) m.n_head_max = std::max(m.n_head_max, x);
    const long long n_embd = std::max(0LL, h.get("embedding_length", 0));
    const long long k_len = h.get("attention.key_length", n_embd / n_head);
    const long long v_len = h.get("attention.value_length", k_len);
    const long long kv_lora = h.get("attention.kv_lora_rank", 0);
    const long long swa = h.get("attention.sliding_window", 0);
    const long long swa_tokens = swa > 0 ? std::min(n_ctx, swa * n_seq + 512) : n_ctx;  // a window per sequence + a ubatch
    // the share of layers that attend over the full context: llama.cpp sets the sliding-window
    // pattern per architecture (one full layer in N); a pattern array in the file wins; an
    // architecture not listed counts every layer as windowed (the estimate stays a lower bound);
    // flint's loader requires the array, so flint always takes the file's pattern
    double full_share = 1;
    if (swa > 0) {
        long long every = 0;
        if (h.arch == "gpt-oss" || h.arch == "gemma2") every = 2;
        else if (h.arch == "cohere2" || h.arch == "exaone4" || h.arch == "smallthinker" || h.arch == "llama4") every = 4;
        else if (h.arch == "gemma3n") every = 5;
        else if (h.arch == "gemma3") every = 6;
        full_share = every > 0 ? 1.0 / double(every) : 0.0;
        m.kv_lower_bound = every == 0;
        if (const auto* pat = h.array("attention.sliding_window_pattern"); pat && !pat->empty()) {
            long long windowed = 0;
            for (long long x : *pat) windowed += x != 0;
            full_share = 1.0 - double(windowed) / double(pat->size());
            m.kv_lower_bound = false;   // the file said which layers are full
        }
    }
    const double tokens = full_share * double(n_ctx) + (1 - full_share) * double(swa_tokens);

    // heads with a KV cache, summed over the layers that have one
    long long head_layers = 0;
    if (const auto* per_layer = h.array("attention.head_count_kv")) {
        for (long long i = 0; i < std::min<long long>(n_layer, (long long) per_layer->size()); i++) head_layers += std::max(0LL, (*per_layer)[size_t(i)]);
    } else {
        long long attn_layers = n_layer;
        const bool delta_net = h.arch == "qwen35" || h.arch == "qwen35moe" || h.arch == "qwen3next";
        if (delta_net) {
            const long long every = std::max(1LL, h.get("full_attention_interval", 4));
            attn_layers = n_layer / every;
        }
        head_layers = attn_layers * std::max(0LL, h.get("attention.head_count_kv", n_head));
        if (delta_net) {
            // gated delta-net state per recurrent layer and sequence (f32): the S matrix of each
            // value head plus the convolution window
            const long long d_state = std::max(0LL, h.get("ssm.state_size", 0));
            const long long d_inner = std::max(0LL, h.get("ssm.inner_size", 0));
            const long long groups = std::max(0LL, h.get("ssm.group_count", 0));
            const long long conv = std::max(1LL, h.get("ssm.conv_kernel", 4));
            const long long rec_layers = n_layer - attn_layers;
            const uint64_t per_layer = uint64_t(d_state * d_inner + (conv - 1) * (d_inner + 2 * groups * d_state)) * 4;
            m.state = per_layer * uint64_t(std::max(0LL, rec_layers)) * uint64_t(n_seq);
        }
    }
    if (kv_lora > 0) {
        // MLA caches the compressed latent and the rope part once per token, V is a view of it
        const long long rope = std::max(0LL, h.get("rope.dimension_count", 0));
        m.kv = uint64_t(double(head_layers) * double(kv_lora + rope) * tokens * k_bytes);
    } else {
        m.kv = uint64_t(double(head_layers) * (double(k_len) * k_bytes + double(v_len) * v_bytes) * tokens);
    }
    // separate per-slot pools (no -kvu with an explicit -np): every slot holds its own context
    if (!kv_unified) m.kv *= uint64_t(n_seq);
    return m;
}

struct Need {
    std::vector<std::string> parts;   // "weights 4.7", for the message
    uint64_t total = 0;
    bool gpu = false;                  // a backend on HRX: the GTT pool counts too
    long long n_ctx = 0;
    bool ctx_from_model = false;
    bool fa_off = false;               // engine#3905: the main model's graph has no flash attention (scores scale with ctx)
    int contexts = 1;                  // llama_context instances: 1, or 2 when a drafter context is requested
    uint64_t host_scores = 0;          // HRX host score-buffer bytes priced for all contexts (above the FA key ceiling)
};

// engine#3905: llama.cpp's compute buffer is NOT a constant. Without flash attention every attention layer
// materialises its scores, n_head x n_ubatch x n_kv in f32, and the graph allocator reserves the worst case, where
// n_kv is the whole context. With a 1,048,576-token context that is the buffer that sank Inkling-2-Mini: the estimate
// said 33.27 GiB with a flat 0.50 GiB compute term, llama.cpp then asked for a 150.1 GiB host buffer
// (161198686720 B: 3.13 x 24 heads x 512 x 1048576 x 4 B) and graph_reserve failed. So the compute term is
// 512 MiB plus, when the graph has no flash attention, kNoFaScoreCopies[arch] x n_head x n_ubatch x n_ctx x 4 B:
// 2 (the scores and the softmax over them) for a plain graph, 3.25 for Inkling-2 (its per-head kq_b bias and relative
// attention keep a third copy alive; 3.13 measured). Flash attention (-fa on/auto on an architecture that has the
// node) tiles the scores, and the flat term stands.
constexpr uint64_t kComputeBase = 512 * kMiB;
inline double no_fa_score_copies(const std::string& arch) {
    if (arch == "inkling2" || arch == "inkling2_loop") return 3.25;
    // engine#4644: Nemotron-H/MoE on HRX: the FLASH_ATTN node is unsupported and llama.cpp resolves -fa off, so the
    // graph materialises the scores. Measured HRX0_HOST compute buffer: 68,626.52 MiB at 1,048,576 and 58,325.27 MiB
    // at 891,136 (linearly, 0.0654 MiB/token = 1.047 x 32 heads x 512 ubatch x 4 B); 1.05 stays on the safe side.
    if (arch == "nemotron_h" || arch == "nemotron_h_moe") return 1.05;
    return 2.0;
}
// the graph has no flash attention: -fa off given, or an architecture with no FA node at all (app/fa_default.h: its
// "on" and "auto" build the non-FA graph too), or an HRX launch of an architecture whose FA is unsupported on HRX
// (engine#4644: nemotron_h / nemotron_h_moe resolve off there; a CPU launch of the same model stays auto)
inline bool flash_attn_off(const std::string& fa_arg, const std::string& arch, bool hrx = false) {
    if (default_flash_attn(arch, hrx ? "hrx" : "") == "off") return true;
    return fa_arg == "off" || fa_arg == "0" || fa_arg == "false";
}
inline uint64_t compute_need(const ModelNeed& m, long long n_ubatch, bool fa_off) {
    if (!fa_off || m.n_ctx <= 0 || m.n_head_max <= 0) return kComputeBase;
    const double scores = no_fa_score_copies(m.arch) * double(m.n_head_max) * double(std::max(1LL, n_ubatch)) * double(m.n_ctx) * 4.0;
    return kComputeBase + uint64_t(scores);
}

// BACKLOG line 508: at a context above HRX's flash-attention key ceiling (dispatch-flash-attention.cpp
// is_supported_key_value_token_count <= 262144), llama.cpp resolves -fa to off even for an architecture whose
// default is auto. The non-FA attention graph materialises the F32 scores [n_head, n_ubatch, n_ctx] in the
// HRX0_HOST compute buffer -- measured qwen4exp at ctx 270336, ub 2048: pool_reserve charged 33792 MiB
// (= 16 heads * 2048 * 270336 * 4); the graph allocator took 37336 MiB (1.105x) and the MTP second context's
// reserve failed at 37056 MiB (1.097x). One host score buffer exists per llama_context, so a main + MTP / --mtp /
// DFlash launch needs contexts x that figure. 1.11 keeps the measured allocator overhead in the estimate.
constexpr long long kHrxFlashAttnMaxKv = 262144;
inline uint64_t host_score_need_bytes(const ModelNeed& m, long long n_ubatch) {
    if (m.n_ctx <= 0 || m.n_head_max <= 0 || n_ubatch <= 0) return 0;
    const uint64_t base = uint64_t(m.n_head_max) * uint64_t(n_ubatch) * uint64_t(m.n_ctx) * 4ull;
    return (base * 111ull + 99ull) / 100ull;
}

// How many llama_context instances llama-server will create for this argv: the main one, plus one drafter
// context when --spec-type names a draft-* type (serve's own MTP head adds `--spec-type draft-mtp` with no -md)
// or -md/--model-draft is present.
inline int server_context_count(const std::vector<std::string>& argv) {
    bool drafter = false;
    for (size_t i = 0; i < argv.size(); ++i) {
        if ((argv[i] == "-md" || argv[i] == "--model-draft") && i + 1 < argv.size() && !argv[i + 1].empty()) drafter = true;
        if (argv[i] == "--spec-type" && i + 1 < argv.size() && argv[i + 1].find("draft-") != std::string::npos) drafter = true;
    }
    return drafter ? 2 : 1;
}

inline std::string argv_value(const std::vector<std::string>& argv, std::initializer_list<const char*> names) {
    for (size_t i = 0; i + 1 < argv.size(); ++i)
        for (const char* n : names)
            if (argv[i] == n) return argv[i + 1];
    return "";
}
inline std::string env_nonempty(const char* name) {
    const char* v = std::getenv(name);
    return (v != nullptr && *v != '\0') ? std::string(v) : std::string();
}
inline long long server_ubatch(const std::vector<std::string>& argv) {
    std::string ub = argv_value(argv, {"-ub", "--ubatch-size"});
    std::string b  = argv_value(argv, {"-b", "--batch-size"});
    if (ub.empty()) ub = env_nonempty("LLAMA_ARG_UBATCH");
    if (b.empty()) b = env_nonempty("LLAMA_ARG_BATCH");
    long long n = ub.empty() ? 512 : std::atoll(ub.c_str());
    if (ub.empty() && !b.empty()) n = std::min(n, std::max(1LL, std::atoll(b.c_str())));
    return n;
}
inline bool argv_flag_present(const std::vector<std::string>& argv, std::initializer_list<const char*> flags) {
    for (const auto& a : argv)
        for (const char* f : flags)
            if (a == f) return true;
    return false;
}
// A functional one-pass ubatch (vision: an image is one ubatch, serve -b 4096 -ub 4096; RAG pooled roles:
// batch = ubatch, one pass per input) is not a recipe throughput lever and must not be lowered by preflight.
inline bool functional_ubatch_argv(const std::vector<std::string>& argv) {
    if (argv_flag_present(argv, {"--mmproj", "-mm", "--embedding", "--reranking", "--systemone"})) return true;
    const std::string b = argv_value(argv, {"-b", "--batch-size"});
    const std::string ub = argv_value(argv, {"-ub", "--ubatch-size"});
    return !b.empty() && b == ub;
}

// What one llama-server command line will hold, from its own arguments (after serve's flags and
// the recipes): -m, -c, -np, -ctk/-ctv, -md (a draft model), --mmproj, --device HRX0.
//
// An unset -c is priced at the model's own context on EVERY arm, because that is what every arm
// allocates. This used to price a child at 4096, on the premise that llama-server's --fit shrinks an
// unset context to what the CPU device reports free. Measured 12-13 on strixhalo against the installed
// llama-server (build 11291, 21d201d75): `-m Qwen3-0.6B-Q4_K_M.gguf --host 127.0.0.1 --port 18099
// -ngl 0 --jinja` with no -c loads `n_slots = 4, n_ctx_slot = 40960`. --fit's 4096 is `--fit-ctx`,
// "minimum ctx size that can be set by --fit" -- the floor it can shrink TO under pressure, not the
// value an unset context takes. So the child does not differ from an in-process route here, and the
// floor was under-estimating the KV by 10x on a 40k-context model: the direction that answers "fits"
// for something that will then OOM.
inline void add_llama_server(Need& need, const std::vector<std::string>& argv, bool force_hrx = false,
                             std::optional<uint64_t> weight_extra = {}) {
    auto arg = [&](std::initializer_list<const char*> names) -> std::string {
        for (size_t i = 0; i + 1 < argv.size(); i++)
            for (const char* n : names)
                if (argv[i] == n) return argv[i + 1];
        return "";
    };
    const std::string model = arg({"-m", "--model"});
    if (model.empty()) return;
    const std::string c = arg({"-c", "--ctx-size"}), np = arg({"-np", "--parallel"});
    const long long n_ctx = c.empty() ? 0 : std::atoll(c.c_str());
    const int n_seq = np.empty() ? 4 : std::max(1, std::atoi(np.c_str()));   // llama-server's own default: 4 slots
    // One shared KV pool per server unless the caller asked for separate ones: -kvu, or no -np at all.
    // Measured 12-13 on granite-1b: no -np -> kv_unified 'true' (one 131072-token pool for 4 slots);
    // an explicit -np 2 with no -kvu -> kv_unified 'false', 2 x 131072 -- a context per slot.
    // A presence test, not arg(): -kvu is a bare flag, so arg() would read the NEXT token as its value.
    auto has = [&](std::initializer_list<const char*> names) {
        for (const char* n : names)
            if (std::find(argv.begin(), argv.end(), n) != argv.end()) return true;
        return false;
    };
    const bool kv_unified = has({"-kvu", "--kv-unified"}) || np.empty();
    const double kb = cache_type_bytes(arg({"-ctk", "--cache-type-k"})), vb = cache_type_bytes(arg({"-ctv", "--cache-type-v"}));
    const bool gpu = force_hrx || arg({"--device", "-dev"}).rfind("HRX", 0) == 0;
    need.gpu = need.gpu || gpu;
    // 0 below = resolve from the model's own context_length, which is what an unset -c allocates on every
    // arm (see this function's header comment for the measurement that retired the 4096 CPU floor).
    const long long ctx = n_ctx;
    // The fork copies the target's conversion setting to an external drafter.
    // Price each independent allocation once. An own-head draft shares the target.
    const bool expand_fp4 = arg({"--dequant-rocmfp4"}) == "f16";
    auto priced_model = [&](const std::string& path, long long context, bool target) {
        ModelNeed priced = model_need(path, context, n_seq, kb, vb, kv_unified);
        uint64_t extra = 0;
        if (target && weight_extra) {
            extra = *weight_extra;
        } else if (expand_fp4) {
            const auto fp4 = gguf_rocmfp4_use(path);
            extra = fp4.budget(false, gpu && priced.arch == "gemma4").extra();
        }
        if (extra > UINT64_MAX - priced.weights) throw std::overflow_error("model weight size overflow");
        priced.weights += extra;
        return priced;
    };
    const ModelNeed m = priced_model(model, ctx, true);
    // the ubatch the scores are built for: -ub, else llama.cpp's 512 (never above -b)
    auto arg_or_env = [&](std::initializer_list<const char*> names, const char* envn) -> std::string {
        std::string v = arg(names);
        if (v.empty()) v = env_nonempty(envn);
        return v;
    };
    const std::string ub = arg_or_env({"-ub", "--ubatch-size"}, "LLAMA_ARG_UBATCH");
    const std::string b  = arg_or_env({"-b", "--batch-size"}, "LLAMA_ARG_BATCH");
    long long n_ubatch = ub.empty() ? 512 : std::atoll(ub.c_str());
    if (ub.empty() && !b.empty()) n_ubatch = std::min(n_ubatch, std::max(1LL, std::atoll(b.c_str())));
    const bool fa_off = flash_attn_off(arg({"-fa", "--flash-attn"}), m.arch, gpu);
    const uint64_t compute = compute_need(m, n_ubatch, fa_off);
    // HRX above the flash-attention key ceiling: the non-FA graph materialises one F32 score buffer per context
    // in HRX0_HOST (BACKLOG line 508). Price it even when the architecture's -fa default is not "off".
    const bool hrx_cap = gpu && m.n_ctx > kHrxFlashAttnMaxKv;
    const uint64_t host_main = (!fa_off && hrx_cap) ? host_score_need_bytes(m, n_ubatch) : 0;
    if (need.parts.empty()) need.fa_off = fa_off;
    if (need.n_ctx == 0) { need.n_ctx = m.n_ctx; need.ctx_from_model = m.ctx_from_model && n_ctx <= 0; }
    auto gib = [](uint64_t b) { char s[32]; std::snprintf(s, sizeof s, "%.2f", double(b) / double(kGiB)); return std::string(s); };
    const std::string name = std::filesystem::path(model).filename().string();
    std::string comp = "compute " + gib(compute);
    if (host_main) comp += " + host scores " + gib(host_main);
    need.parts.push_back(name + ": weights " + gib(m.weights) + " + KV/state " + gib(m.kv + m.state) + " + " + comp +
                         (m.kv_lower_bound ? " (KV/state is a LOWER BOUND: " + m.arch +
                                                 "'s sliding-window pattern is unknown, so full-attention layers are priced as windowed)"
                                           : std::string()));
    const int launch_contexts = server_context_count(argv);
    const bool first_launch = need.parts.size() == 1;   // just pushed the main model part
    need.total += m.weights + m.kv + m.state + compute + host_main;
    need.host_scores += host_main;
    need.contexts = (first_launch ? 0 : need.contexts) + launch_contexts;
    const std::string draft = arg({"-md", "--model-draft"});
    if (!draft.empty()) {
        const ModelNeed d = priced_model(draft, m.n_ctx, false);
        const bool fa_off_d = flash_attn_off(arg({"-fa", "--flash-attn"}), d.arch, gpu);
        const uint64_t compute_d = compute_need(d, n_ubatch, fa_off_d);
        const uint64_t host_d = (!fa_off_d && gpu && d.n_ctx > kHrxFlashAttnMaxKv) ? host_score_need_bytes(d, n_ubatch) : 0;
        need.parts.push_back("draft " + gib(d.weights + d.kv + d.state + compute_d + host_d));
        need.total += d.weights + d.kv + d.state + compute_d + host_d;
        need.host_scores += host_d;
    } else if (launch_contexts > 1) {
        // own MTP head in the same GGUF: the second context shares the weights, allocates its own compute/host score buffer.
        // Use THIS launch's context count, not need.contexts (the running total across backends/RAG launches).
        need.parts.push_back("MTP context " + gib(compute + host_main));
        need.total += compute + host_main;
        need.host_scores += host_main;
    }
    const std::string mmproj = arg({"--mmproj", "-mm"});
    if (!mmproj.empty()) {
        const uint64_t b = file_bytes(mmproj);
        need.parts.push_back("mmproj " + gib(b));
        need.total += b;
    }
}

struct Verdict {
    bool checked = false;   // the box said what it has (Linux)
    bool fits = true;
    uint64_t free = 0;
    std::string box;        // "GTT 20.1 of 120.0 GiB free, MemAvailable 40.1 GiB"
    std::vector<std::string> warnings;
    // engine #680: the GTT ceiling. `projected` is what GTT would hold after this load, `ceiling` is
    // what it may hold (total minus the reserve). over_ceiling refuses the load even when `free` says
    // there is room, because the fault line is absolute and not a matter of what is free right now.
    bool over_ceiling = false;
    uint64_t ceiling = 0, projected = 0;
    std::string ceiling_note;   // the numbers, for the refusal line
    // fits AND leaves the HRX graph-program cache its 4 GiB (no "little room left" warning): what a default
    // context is chosen for (engine#2986)
    bool roomy = false;
};

// reserve: kept free for everything else (default 1 GiB)
inline Verdict judge(const Need& need, const sysinfo::Memory& mem, uint64_t reserve = kGiB) {
    Verdict v;
    if (!mem.has_meminfo) return v;
    v.checked = true;
    auto gib = [](uint64_t b) { char s[32]; std::snprintf(s, sizeof s, "%.1f", double(b) / double(kGiB)); return std::string(s); };
    v.free = mem.mem_available;
    v.box = "MemAvailable " + gib(mem.mem_available) + " GiB";
    if (need.gpu && mem.has_gtt) {
        const uint64_t gtt_free = mem.gtt_total > mem.gtt_used ? mem.gtt_total - mem.gtt_used : 0;
        v.free = std::min(v.free, gtt_free);
        v.box = "GTT " + gib(gtt_free) + " of " + gib(mem.gtt_total) + " GiB free, " + v.box;
        const uint64_t gtt_reserve = gtt_reserve_bytes(mem.gtt_total);
        v.ceiling = mem.gtt_total > gtt_reserve ? mem.gtt_total - gtt_reserve : 0;
        v.projected = mem.gtt_used + need.total;
        v.over_ceiling = v.projected > v.ceiling;
        if (v.over_ceiling) {
            v.ceiling_note = "GTT after this load would reach " + gib(v.projected) + " GiB of the " + gib(v.ceiling) +
                             " GiB ceiling (" + gib(mem.gtt_total) + " GiB total, " + gib(gtt_reserve) +
                             " GiB reserve, GGML_HRX_GTT_RESERVE_MB), where engine #680 faulted; free GTT or raise the reserve";
        }
    }
    v.fits = need.total + reserve <= v.free && !v.over_ceiling;
    v.roomy = v.fits && !(need.gpu && need.total + reserve + 4 * kGiB > v.free);
    if (v.fits && need.gpu && need.total + reserve + 4 * kGiB > v.free)
        v.warnings.push_back("little room left for the HRX graph-program cache (it grows to 2-9 GiB as prompt shapes vary)");
    if (v.fits && need.gpu && mem.has_gtt && mem.gtt_used + need.total >= 95 * kGiB)
        v.warnings.push_back("GTT use after this load (~" + gib(mem.gtt_used + need.total) +
                             " GiB) is in the zone where engine #315's faults were seen (>= 95 GiB)");
    return v;
}

// engine#2986: the context serve gives an HRX llama-server that has no --ctx-size. llama-server takes the
// model's own context then (HRX0 reports its whole pool free, so --fit does not shrink it), and a model
// whose own context is far beyond the machine - LFM3-1.7B's 262,144 on a 16 GB laptop - either does not
// fit or leaves no room for what grows after load. The rule: the model's own context when its plan is
// roomy (fits and keeps the graph-program cache's 4 GiB); otherwise the largest context, in 256-token
// steps, whose plan is roomy; when none is, the floor - the context that leaves the most room - and if
// even that does not fit, the normal refusal names it. ctx == 0 means "leave the command line alone": an explicit --ctx-size, a CPU backend,
// a box that does not report its memory, or a model whose own context is roomy or not above the floor.
constexpr long long kDefaultCtxFloor = 4096;
// engine#3905: a model whose own context is beyond kDefaultCtxHuge (Inkling-2-Mini: 1,048,576) AND whose graph has
// no flash attention is served at kDefaultCtxCeiling (or the largest roomy context below it): its compute buffer alone
// grows by ~150 GiB per million tokens there, the term the estimate is least sure of. A model with flash attention is
// left to the engine#2986 rule above, unchanged: its own context when that is roomy, else the largest roomy context
// below it (Qwen4-35B-A3B on a 120 GiB box: 916,736 measured, 916,992 in the mem_admit fixture). --ctx-size still gives any model any context.
constexpr long long kDefaultCtxHuge = 262144;
constexpr long long kDefaultCtxCeiling = 65536;

struct CtxChoice {
    long long ctx = 0;                // the context to pass, 0 = none
    long long model_ctx = 0;          // the model's own
    uint64_t need_model = 0, need_ctx = 0;
    bool roomy = false;               // the chosen context keeps the program cache's room (false: the floor, which may not even fit)
    bool capped = false;              // engine#3905: the own context is above kDefaultCtxHuge with no flash attention: capped
};

inline CtxChoice default_ctx(const std::vector<std::string>& argv, const sysinfo::Memory& mem,
                             long long floor = kDefaultCtxFloor, bool device_is_hrx = false, std::optional<uint64_t> weight_extra = {}) {
    CtxChoice c;
    // engine#4644: the device can be passed explicitly (device_is_hrx) for a route whose argv does not carry
    // `--device HRX0` -- the in-process arm is priced from a synthesised command line. The argv sniff stays for
    // the child launches, which already name their device.
    bool gpu = device_is_hrx;
    for (size_t i = 0; i < argv.size(); i++) {
        if (argv[i] == "-c" || argv[i] == "--ctx-size") return c;   // the user's context wins, refused or not
        if ((argv[i] == "--device" || argv[i] == "-dev") && i + 1 < argv.size() && argv[i + 1].rfind("HRX", 0) == 0) gpu = true;
    }
    if (!gpu || !mem.has_meminfo || !mem.has_gtt) return c;
    auto plan = [&](long long ctx) {
        Need n;
        std::vector<std::string> a = argv;
        if (ctx > 0) { a.push_back("-c"); a.push_back(std::to_string(ctx)); }
        add_llama_server(n, a, device_is_hrx, weight_extra);
        n.gpu = true;   // engine#4644: this route is HRX (the device was passed explicitly): judge() prices the GTT pool
        return n;
    };
    const Need whole = plan(0);
    if (whole.parts.empty() || whole.n_ctx <= floor) return c;
    c.model_ctx = whole.n_ctx;
    c.need_model = whole.total;
    c.capped = whole.n_ctx > kDefaultCtxHuge && whole.fa_off;
    if (!c.capped && judge(whole, mem).roomy) return c;
    // the largest k*256 in [floor, model ctx) - or [floor, kDefaultCtxCeiling] for a huge one - whose plan is roomy;
    // the plan grows with the context
    long long lo = (floor + 255) / 256, hi = c.capped ? kDefaultCtxCeiling / 256 : (whole.n_ctx - 1) / 256, ctx = 0;
    while (lo <= hi) {
        const long long mid = lo + (hi - lo) / 2;
        if (judge(plan(mid * 256), mem).roomy) { ctx = mid * 256; lo = mid + 1; } else hi = mid - 1;
    }
    c.roomy = ctx > 0;
    if (ctx == 0) ctx = floor;
    c.ctx = ctx;
    c.need_ctx = plan(ctx).total;
    return c;
}

// engine#4980 follow-up: the Vulkan and CUDA arms are `1bit llama-serve` children and use the same
// default-context rule as the HRX routes: explicit --ctx-size wins; otherwise price the equivalent
// llama-server launch with the device forced GPU and use default_ctx's cap against the card's memory
// (onebit_llama_module_memory supplies the device figure on hosts without amdgpu GTT). If no priceable
// GPU pool is available, keep the conservative 4096 floor and let the caller log the model's own
// context; never pass --ctx 0 (which llama-serve would resolve to the model's raw advertised context).
struct GpuArmCtx {
    long long ctx = 0;        // value for `llama-serve --ctx`
    CtxChoice choice;         // default_ctx choice (ctx 0 when it left the model own context alone)
    long long model_ctx = 0;  // model's advertised context when default_ctx did not supply a cap
    bool no_pool = false;     // true: no priceable GPU pool, conservative floor used
};
inline GpuArmCtx llama_serve_gpu_arm_ctx(int explicit_ctx, const std::string& model, const std::string& device,
                                         const sysinfo::Memory& mem, std::optional<uint64_t> weight_extra = {}) {
    GpuArmCtx out;
    if (explicit_ctx > 0) { out.ctx = explicit_ctx; return out; }
    std::vector<std::string> priced = {"llama-server", "-m", model, "-ngl", "999"};
    const std::string fa = default_flash_attn(gguf_architecture(model), device);
    if (!fa.empty()) { priced.push_back("-fa"); priced.push_back(fa); }
    out.choice = default_ctx(priced, mem, kDefaultCtxFloor, /*device_is_hrx=*/true, weight_extra);
    if (out.choice.ctx > 0) {
        out.ctx = out.choice.ctx;
        return out;
    }
    const ModelNeed own = model_need(model, 0, 1);
    out.model_ctx = own.n_ctx > 0 ? own.n_ctx : kDefaultCtxFloor;
    if (!mem.has_gtt) {
        // No GPU memory reading: the old conservative 4096 floor. The caller prints the model's own context.
        out.ctx = kDefaultCtxFloor;
        out.no_pool = true;
        return out;
    }
    // The memory pool was priceable and default_ctx left the model's own context alone (roomy, or <= floor).
    out.ctx = out.model_ctx;
    return out;
}

// engine#4644: the one line serve prints when default_ctx chose a context on its own (the child route and
// the in-process route print the same text; `1bit serve: memory: ` is the caller's prefix).
inline std::string default_ctx_notice(const CtxChoice& c) {
    char t[512];
    if (c.capped)
        // engine#3905: a model whose own context is above kDefaultCtxHuge is capped by default, roomy or not
        std::snprintf(t, sizeof t,
                      "no --ctx-size: the model's own ctx %lld (%.2f GiB) is above %lld with no flash attention, so serving ctx %lld "
                      "(%.2f GiB) by default%s - pass --ctx-size to choose\n",
                      c.model_ctx, double(c.need_model) / double(kGiB), kDefaultCtxHuge, c.ctx, double(c.need_ctx) / double(kGiB),
                      c.roomy ? "" : ", the smallest it takes: no context leaves the graph-program cache its room");
    else
        std::snprintf(t, sizeof t,
                      "no --ctx-size: the model's own ctx %lld needs %.2f GiB, more than this machine has room for; serving ctx %lld "
                      "(%.2f GiB)%s - pass --ctx-size to choose\n",
                      c.model_ctx, double(c.need_model) / double(kGiB), c.ctx, double(c.need_ctx) / double(kGiB),
                      c.roomy ? "" : ", the smallest it takes: no context leaves the graph-program cache its room");
    return std::string(t);
}

// BACKLOG line 508: pre-flight reprice of the FINAL launch (after recipes and MTP/DFlash args), before admission.
// The non-FA host score buffers above are real allocations per context; when the final launch does not fit,
// demote ONE notch in the measured-safe order: lower ubatch (>512 -> 512), drop the drafter context, or lower
// ctx one 256-token step. One named line; ONEBIT_NO_PREFLIGHT_REPRICE=1 keeps the original launch.
enum class PreflightAction { none, ubatch, drafter, ctx };
struct PreflightChoice {
    bool changed = false;
    PreflightAction action = PreflightAction::none;
    long long old_ctx = 0, new_ctx = 0;
    long long old_ubatch = 0, new_ubatch = 0;
    int old_contexts = 1, new_contexts = 1;
    uint64_t need_before = 0, need_after = 0, free_before = 0;
    uint64_t host_before = 0, host_after = 0;
    std::string line;
};

inline bool preflight_disabled() {
    const char* e = std::getenv("ONEBIT_NO_PREFLIGHT_REPRICE");
    if (e == nullptr || *e == '\0') return false;
    const std::string v(e);
    return !(v == "0" || v == "false" || v == "off" || v == "no");
}
inline void argv_set_value(std::vector<std::string>& argv, std::initializer_list<const char*> names, const std::string& value) {
    bool found = false;
    for (size_t i = 0; i + 1 < argv.size(); ++i)
        for (const char* n : names)
            if (argv[i] == n) { argv[i + 1] = value; found = true; break; }
    if (!found) {
        argv.push_back(*names.begin());
        argv.push_back(value);
    }
}
inline void argv_remove_pairs(std::vector<std::string>& argv, std::initializer_list<const char*> flags) {
    std::vector<std::string> keep;
    keep.reserve(argv.size());
    for (size_t i = 0; i < argv.size();) {
        bool hit = false;
        for (const char* f : flags) if (argv[i] == f) { hit = true; break; }
        if (hit) { i += (i + 1 < argv.size()) ? 2 : 1; continue; }
        keep.push_back(argv[i]);
        ++i;
    }
    argv.swap(keep);
}
inline void preflight_drop_drafter(std::vector<std::string>& argv) {
    argv_remove_pairs(argv, {"--spec-type", "-md", "--model-draft", "-ngld", "--ngl-draft",
                             "--spec-draft-n-max", "--spec-draft-p-min", "-cd", "--ctx-size-draft",
                             "--draft-max", "--draft-min", "--draft-p-min"});
}

inline PreflightChoice preflight_reprice(std::vector<std::string>& argv, const sysinfo::Memory& mem,
                                         long long floor = kDefaultCtxFloor, bool allow_ctx_demote = true,
                                         bool ubatch_from_recipe = true, std::optional<uint64_t> weight_extra = {}) {
    PreflightChoice r;
    if (preflight_disabled()) return r;
    Need before;
    add_llama_server(before, argv, false, weight_extra);
    if (before.parts.empty() || !before.gpu) return r;
    const Verdict vb = judge(before, mem);
    if (!vb.checked || vb.roomy) return r;   // roomy = fits and leaves the graph-program cache its 4 GiB (BACKLOG line 508)
    r.old_ctx = before.n_ctx;
    r.old_ubatch = server_ubatch(argv);
    r.old_contexts = before.contexts;
    r.need_before = before.total;
    r.free_before = vb.free;
    r.host_before = before.host_scores;
    auto gib = [](uint64_t b) { char t[32]; std::snprintf(t, sizeof t, "%.2f", double(b) / double(kGiB)); return std::string(t); };
    auto try_candidate = [&](PreflightAction act, const std::vector<std::string>& cand, long long new_ctx,
                             long long new_ubatch, int new_contexts) -> bool {
        Need after;
        add_llama_server(after, cand, false, weight_extra);
        const Verdict va = judge(after, mem);
        if (after.parts.empty() || !va.checked || !va.roomy) return false;
        argv = cand;
        r.changed = true;
        r.action = act;
        r.new_ctx = new_ctx;
        r.new_ubatch = new_ubatch;
        r.new_contexts = new_contexts;
        r.need_after = after.total;
        r.host_after = after.host_scores;
        char buf[512];
        const char* what = act == PreflightAction::ubatch ? "lowered -ub" :
                           act == PreflightAction::drafter ? "dropped the drafter context" : "lowered ctx";
        if (act == PreflightAction::ubatch)
            std::snprintf(buf, sizeof buf, "%s %lld -> %lld", what, r.old_ubatch, r.new_ubatch);
        else if (act == PreflightAction::drafter)
            std::snprintf(buf, sizeof buf, "%s (%d -> %d context(s))", what, r.old_contexts, r.new_contexts);
        else
            std::snprintf(buf, sizeof buf, "%s %lld -> %lld", what, r.old_ctx, r.new_ctx);
        const std::string why = (r.need_before + kGiB > r.free_before)
            ? "needs " + gib(r.need_before) + " GiB > " + gib(r.free_before) + " GiB free"
            : "does not leave the graph-program cache its 4 GiB room (needs " + gib(r.need_before) +
              ", " + gib(r.free_before) + " GiB free)";
        const std::string ub_advice = "set LLAMA_ARG_UBATCH=" + std::to_string(r.old_ubatch) +
                                       " to keep it, or set ONEBIT_NO_PREFLIGHT_REPRICE=1";
        const std::string advice = act == PreflightAction::ubatch
                                       ? ub_advice
                                   : act == PreflightAction::drafter
                                       ? "pass --mtp/--dflash to keep it, or set ONEBIT_NO_PREFLIGHT_REPRICE=1"
                                       : "pass --ctx-size to keep it, or set ONEBIT_NO_PREFLIGHT_REPRICE=1";
        r.line = "preflight: priced for the final launch (ctx " + std::to_string(r.old_ctx) + ", -ub " + std::to_string(r.old_ubatch) +
                 ", " + std::to_string(r.old_contexts) + " context(s), host score buffers " + gib(r.host_before) +
                 " GiB): " + why + "; " + buf + " - " + advice + "\n";
        return true;
    };
    // 1. ubatch: the recipe's 2048 -> llama-server's 512 base (the throughput lever the recipe's measured field names).
    // Only a ubatch a recipe set is lowered; vision/RAG one-pass ubatches and explicit user ubatches keep their value.
    if (ubatch_from_recipe && !functional_ubatch_argv(argv) && r.old_ubatch > 512) {
        std::vector<std::string> cand = argv;
        argv_set_value(cand, {"-ub", "--ubatch-size"}, "512");
        if (try_candidate(PreflightAction::ubatch, cand, r.old_ctx, 512, r.old_contexts)) return r;
    }
    // 2. drafter context (own MTP head, --mtp or DFlash): its own host score buffer is the second context.
    if (r.old_contexts > 1) {
        std::vector<std::string> cand = argv;
        preflight_drop_drafter(cand);
        if (try_candidate(PreflightAction::drafter, cand, r.old_ctx, r.old_ubatch, 1)) return r;
    }
    // 3. one 256-token step down from the chosen context, never below the floor. Explicit --ctx-size is judged as
    // given (the existing default_ctx rule): serve passes allow_ctx_demote=false then.
    if (allow_ctx_demote && r.old_ctx > floor) {
        long long lowered = ((r.old_ctx - 1) / 256) * 256;
        if (lowered < floor) lowered = floor;
        if (lowered < r.old_ctx) {
            std::vector<std::string> cand = argv;
            argv_set_value(cand, {"-c", "--ctx-size"}, std::to_string(lowered));
            if (try_candidate(PreflightAction::ctx, cand, lowered, r.old_ubatch, r.old_contexts)) return r;
        }
    }
    return r;
}

// engine#3905: a backend that dies at load because llama.cpp could not allocate its buffers said only "backend 0
// did not become ready". alloc_failure_line picks the child's own line for it out of its log; start_failure_message
// is the one line serve prints then: memory, the context it ran at, and the flag to change.
inline bool alloc_failure_line(const std::string& l) {
    return l.find("failed to allocate") != std::string::npos || l.find("graph_reserve: failed") != std::string::npos ||
           l.find("failed to create context") != std::string::npos || l.find("failed to initialize the context") != std::string::npos ||
           l.find("out of memory") != std::string::npos || l.find("ErrorOutOfDeviceMemory") != std::string::npos;
}
// <the child's first allocation-failure line> <the -c the backend ran with, 0 = none> <i>
inline std::string start_failure_message(const std::string& child_line, long long ctx, size_t backend) {
    std::string why = child_line;
    while (!why.empty() && (why.back() == '\n' || why.back() == '\r' || why.back() == ' ')) why.pop_back();
    if (why.size() > 200) why = why.substr(0, 200) + "...";
    const std::string at = ctx > 0 ? "at ctx " + std::to_string(ctx) : "at the model's own context (no -c)";
    const long long smaller = ctx > 0 ? std::max(kDefaultCtxFloor, (ctx / 4) / 256 * 256) : 32768;
    return "backend " + std::to_string(backend) + " did not become ready: out of memory loading the model " + at +
           " (llama.cpp: " + why + "); try a smaller context, e.g. --ctx-size " + std::to_string(smaller) + " (engine#3905)";
}

}  // namespace onebit::admit
