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
#include "gguf_meta.h"
#include "ggml-cpu.h"
#include "llama.h"
#include <charconv>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {
constexpr int capacity = 512;

int self_test() {
    auto * ctx = ggml_init({4 * 1024 * 1024, nullptr, false});
    if (!ctx) return 1;
    auto * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    auto * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    for (int i = 0; i < 4; ++i) {
        ggml_set_f32_1d(a, i, float(i + 1));
        ggml_set_f32_1d(b, i, float(4 - i));
    }
    auto * result = ggml_sum(ctx, ggml_mul(ctx, a, b));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    const bool ok = ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS &&
                    ggml_get_f32_1d(result, 0) == 20.0f;
    ggml_free(ctx);
    puts(ok ? "PASS CPU dot product = 20" : "FAIL CPU graph");
    return ok ? 0 : 1;
}

int generate(const char * path, const std::string & prompt, int count) {
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path, params), llama_model_free);
    if (!model || llama_model_has_encoder(model.get()) || !llama_model_has_decoder(model.get())) {
        fputs("Expected a supported decoder-only GGUF.\n", stderr);
        return 1;
    }
    const auto * vocab = llama_model_get_vocab(model.get());
    std::vector<llama_token> tokens(capacity);
    int n = llama_tokenize(vocab, prompt.data(), int(prompt.size()), tokens.data(), capacity, true, false);
    if (n <= 0 || n > capacity - count) {
        fputs("Prompt and completion must fit in 512 tokens.\n", stderr);
        return 1;
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = capacity;
    cp.n_threads = cp.n_threads_batch = 2;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) return 1;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(), llama_sampler_free);
    if (!batch || !sampler) return 1;
    int pos = 0;
    for (int step = 0; step < count; ++step) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < n; ++i) {
            const int idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            if (idx < 0) return 1;
            llama_batch_ext_set_pos(batch.get(), idx, &pos);
            ++pos;
        }
        llama_batch_ext_set_output_logits(batch.get(), n - 1, true);
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) return 1;
        const auto next = llama_sampler_sample(sampler.get(), ctx.get(), -1);
        if (llama_vocab_is_eog(vocab, next)) break;
        char piece[4096];
        const int bytes = llama_token_to_piece(vocab, next, piece, sizeof(piece), 0, false);
        if (bytes < 0) return 1;
        fwrite(piece, 1, bytes, stdout);
        fflush(stdout);
        tokens[0] = next;
        n = 1;
    }
    putchar('\n');
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (argc == 2 && cmd == "--version") {
        printf("1bit-preview 0.1 CPU | %s\n", llama_print_system_info());
        return 0;
    }
    if (argc == 2 && cmd == "--self-test") return self_test();
    if (argc == 3 && cmd == "inspect") {
        const auto arch = onebit::gguf_architecture(argv[2]);
        if (arch.empty()) {
            fputs("Cannot read GGUF architecture.\n", stderr);
            return 1;
        }
        printf("architecture=%s\n", arch.c_str());
        return 0;
    }
    if ((argc == 4 || argc == 5) && cmd == "generate") {
        int count = 16;
        if (argc == 5) {
            const char * end = argv[4] + std::strlen(argv[4]);
            const auto parsed = std::from_chars(argv[4], end, count);
            if (parsed.ec != std::errc{} || parsed.ptr != end || count < 1 || count > 128) {
                fputs("Token count must be 1 to 128.\n", stderr);
                return 2;
            }
        }
        llama_backend_init();
        const int status = generate(argv[2], argv[3], count);
        llama_backend_free();
        return status;
    }
    puts("1bit Windows x64 CPU preview (experimental)\n"
         "  1bit-preview --version\n"
         "  1bit-preview --self-test\n"
         "  1bit-preview inspect MODEL.gguf\n"
         "  1bit-preview generate MODEL.gguf \"prompt\" [1-128]");
    return argc == 1 || (argc == 2 && cmd == "--help") ? 0 : 2;
}
