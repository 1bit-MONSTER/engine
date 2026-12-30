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

// Depth-one Qwen4 MTP acceptance probe. The pinned llama.cpp fork provides
// the actual nextn graph (including its own QSA cache) and looped GGUF target.
// Every proposed token is checked by the target. No speculative KV rollback.
#include "llama.h"
#ifdef QWEN4_Q4NX
#include "q4nx_forward.h"
#include "rt.h"
#endif

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Floats = std::vector<float>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

int number(const std::string& s) {
    int n = 0;
    auto result = std::from_chars(s.data(), s.data() + s.size(), n);
    require(result.ec == std::errc() && result.ptr == s.data() + s.size() && n >= 0,
            "expected a nonnegative integer, got " + s);
    return n;
}

struct Options {
    std::string gguf, replay, q4nx, kernels, loop;
    std::vector<int> tokens;
    int generate = 0;
};

Options parse(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; i += 2) {
        std::string arg = argv[i];
        require(i + 1 < argc && *argv[i+1], "missing value for " + arg);
        std::string val = argv[i+1];
        if (arg == "--gguf") opt.gguf = val;
        else if (arg == "--replay") opt.replay = val;
        else if (arg == "--q4nx") opt.q4nx = val;
        else if (arg == "--device-kernels") opt.kernels = val;
        else if (arg == "--loop-adapter") opt.loop = val;
        else if (arg == "--generate") opt.generate = number(val);
        else if (arg == "--tokens") {
            size_t start = 0;
            while (true) {
                const auto end = val.find(',', start);
                opt.tokens.push_back(number(val.substr(start, end - start)));
                if (end == std::string::npos) break;
                start = end + 1;
            }
        } else throw std::runtime_error("unknown option " + arg);
    }
    require(!opt.gguf.empty() && !opt.tokens.empty(), "need --gguf MODEL --tokens ID,ID,...");
    require(opt.tokens.size() + opt.generate <= 4096, "probe maximum is 4096 tokens");
    require(opt.replay.empty() || (opt.q4nx.empty() && !opt.generate), "replay takes recorded tokens only");
    require(opt.loop.empty() || (opt.q4nx.empty() && opt.replay.empty()), "loop adapter requires the GGUF target");
    require(opt.kernels.empty() || !opt.q4nx.empty(), "--device-kernels requires --q4nx");
    require(opt.kernels.empty() || !std::getenv("NPU_INFER_HOST_GEMM"),
            "unset NPU_INFER_HOST_GEMM for --device-kernels");
#ifndef QWEN4_DEVICE
    require(opt.kernels.empty(), "device kernels require an ONEBIT_NPU build");
#endif
#ifndef QWEN4_Q4NX
    require(opt.q4nx.empty(), "--q4nx requires an ONEBIT_NPU_HOST build");
#endif
    return opt;
}

void finite_row(const float* p, size_t n) {
    require(p && n && std::all_of(p, p + n, [](float v) { return std::isfinite(v); }),
            "missing or nonfinite model output");
}

int argmax(const float* p, size_t n) {
    finite_row(p, n);
    return int(std::max_element(p, p + n) - p);
}

void read_row(const std::string& path, Floats& row) {
    std::ifstream f(path, std::ios::binary);
    require(f.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(float)) &&
            f.peek() == std::char_traits<char>::eof(), "missing or wrong-sized row " + path);
}

int step(llama_context* ctx, int token, llama_pos pos, size_t vocab, const Floats* state) {
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx), llama_batch_ext_free);
    require(bool(batch), "batch allocation failed");
    int i = llama_batch_ext_add_token(batch.get(), 0, token);
    require(i == 0 && llama_batch_ext_set_pos(batch.get(), i, &pos) &&
            llama_batch_ext_set_output_logits(batch.get(), i, true), "cannot prepare token");
    if (state) require(llama_batch_ext_set_embd_state(batch.get(), i, {state->data(), 1, state->size()}),
                       "cannot attach previous HC residual");
    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "GGUF decode failed");
    return argmax(llama_get_logits_ith(ctx, 0), vocab);
}

void run(const Options& opt) {
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.load_mtp = true;
    params.use_extra_bufts = false;
    params.loop_adapter = opt.loop.empty() ? nullptr : opt.loop.c_str();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(opt.gguf.c_str(), params), llama_model_free);
    require(bool(model), "could not load GGUF");
    char arch[64] = {};
    require(llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch)) > 0 &&
            std::string(arch) == "qwen4exp" && llama_model_n_layer_nextn(model.get()) == 1,
            "GGUF must contain Qwen4exp with exactly one nextn block");
    const auto* vocab = llama_model_get_vocab(model.get());
    const int nv = llama_vocab_n_tokens(vocab);
    const int width = llama_model_n_embd_out(model.get());
    require(nv > 0 && width > 0, "invalid model geometry");
    for (int tok : opt.tokens) require(tok < nv, "token outside vocabulary");
    const int prompt = int(opt.tokens.size());
    const int count = prompt + opt.generate;
    auto cp = llama_context_default_params();
    cp.n_ctx = std::max(256, count);
    cp.n_batch = cp.n_ubatch = 1;
    cp.n_threads = cp.n_threads_batch = 2;
    Context target(nullptr, llama_free);
    if (opt.replay.empty() && opt.q4nx.empty()) {
        target.reset(llama_init_from_model(model.get(), cp));
        require(bool(target), "GGUF target init failed");
        llama_set_embeddings_nextn(target.get(), true, false);
    }
#ifdef QWEN4_Q4NX
#ifdef QWEN4_DEVICE
    std::unique_ptr<xrt::device> device;
#endif
    Q4nxNpuForward q4nx;
    if (!opt.q4nx.empty()) {
        const auto file = opt.q4nx + "/model.q4nx";
#ifdef QWEN4_DEVICE
        if (!opt.kernels.empty()) {
            device = std::make_unique<xrt::device>(0);
            if (!q4nx.init(*device, file.c_str(), opt.kernels)) throw std::runtime_error(q4nx.last_error());
        } else
#endif
        if (!q4nx.init_host(file.c_str(), opt.q4nx + "/kernels")) throw std::runtime_error(q4nx.last_error());
    }
#endif
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = target.get();
    cp.n_rs_seq = 0;
    Context draft(llama_init_from_model(model.get(), cp), llama_free);
    require(bool(draft), "MTP init failed");
    Floats previous(width, 0.0f), logits(nv);
    const std::string layer = "/layer_" + std::to_string(llama_model_n_layer(model.get()) - 1) + "_hc_t";
    int next = -1, matches = 0, scored = 0;
    for (int pos = 0; pos < count; ++pos) {
        const int token = pos < prompt ? opt.tokens[pos] : next;
        // The first token has no predecessor. Warm the draft cache with zeros
        // exactly once. Subsequent rows use the target's previous pre-head HC.
        const int proposed = step(draft.get(), token, pos, nv, &previous);
        if (target) {
            next = step(target.get(), token, pos, nv, nullptr);
            const float* hc = llama_get_embeddings_nextn_ith(target.get(), 0);
            require(hc != nullptr, "target has no nextn embedding");
            std::copy_n(hc, width, previous.begin());
        } else {
            if (!opt.replay.empty()) {
                auto suffix = std::to_string(pos) + ".f32";
                read_row(opt.replay + layer + suffix, previous);
                read_row(opt.replay + "/logits_t" + suffix, logits);
            }
#ifdef QWEN4_Q4NX
            else {
                if (!q4nx.step(token, pos, logits)) throw std::runtime_error(q4nx.last_error());
                previous = q4nx.last_qwen4_hc();
                require(previous.size() == size_t(width) && logits.size() == size_t(nv),
                        "target and draft HC or vocabulary widths differ");
            }
#endif
            next = argmax(logits.data(), logits.size());
        }
        finite_row(previous.data(), previous.size());
        if (pos > 0) {
            ++scored;
            matches += proposed == next;
        }
        std::printf("pos=%d token=%d draft=%d target=%d\n", pos, token, proposed, next);
        if (pos + 1 >= prompt && llama_vocab_is_eog(vocab, next)) break;
    }
    std::printf("matches=%d scored=%d hc_width=%d\n", matches, scored, width);
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::puts("usage: qwen4_mtp --gguf MODEL --tokens ID,ID,... [--generate N]\n"
                  "       [--loop-adapter FILE | --replay DUMP_DIR"
#ifdef QWEN4_Q4NX
                  " | --q4nx MODEL_DIR"
#ifdef QWEN4_DEVICE
                  " [--device-kernels DIR]"
#endif
#endif
                  "]\n"
                  "Compare depth-one nextn predictions with greedy target choices.\n"
                  "Replay uses recorded tokens only. The loop adapter needs the GGUF target.");
        return 0;
    }
    try {
        auto options = parse(argc, argv);
        llama_backend_init();
        struct Cleanup { ~Cleanup() { llama_backend_free(); } } cleanup;
        run(options);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4_mtp: %s\n", e.what());
        return 1;
    }
}
