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
// engine#3848 item 1: the pinned llama.cpp fork linked into this binary.
//
// This is the proof of the linkage, and it is deliberately small: it prints the ggml device roster
// (which is where ggml-hrx has to appear) and, given a GGUF, loads it with llama.cpp's own loader --
// in this process, no llama-server child, no python. Everything here is a public llama.h call, so the
// command dies at link time if the fork's library is not really in the binary.
#include "llama_backends.h"
#include "llama_probe.h"

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

int onebit_llama_probe_main(int argc, char ** argv) {
    const char * model  = nullptr;
    int          ngl    = 0;
    // argv[0] is the first argument after the command name: main.cpp passes argc-2/argv+2.
    for (int i = 0; i < argc; ++i) {
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("usage: 1bit llama-probe [--ngl N] [model.gguf]\n"
                        "  no argument: the ggml device roster (this is where the hrx device shows up)\n"
                        "  with a GGUF: load it in this process and print what llama.cpp sees\n");
            return 0;
        }
        else if (std::strcmp(argv[i], "--ngl") == 0 && i + 1 < argc) { ngl = std::atoi(argv[++i]); }
        else model = argv[i];
    }

    llama_backend_init();
    onebit::onebit_llama_load_out_of_tree_backends();  // P2: our module beside the binary, before the roster is printed
    std::printf("llama.cpp: %s\n", llama_print_system_info());

    const size_t n_dev = ggml_backend_dev_count();
    std::printf("ggml devices (%zu):\n", n_dev);
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        std::printf("  [%zu] %-12s %s\n", i, ggml_backend_dev_name(d), ggml_backend_dev_description(d));
    }

    // Device memory before/after a load is the honest proof that the layers really went to the device:
    // the roster alone only says the backend registered.
    auto devmem = [&](const char * when) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            size_t f = 0, t = 0;
            ggml_backend_dev_memory(d, &f, &t);
            if (t) std::printf("  %-6s %-12s free %.2f GiB / %.2f GiB (%s)\n", when,
                               ggml_backend_dev_name(d), f / 1073741824.0, t / 1073741824.0,
                               ggml_backend_dev_description(d));
        }
    };
    devmem("before");

    int rc = 0;
    if (model == nullptr) {
        std::printf("no model given: device roster only\n");
    } else {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = ngl;   // 0 = CPU only, 999 = every layer the device takes
        llama_model * m = llama_model_load_from_file(model, mp);
        if (m == nullptr) {
            std::fprintf(stderr, "llama-probe: cannot load %s\n", model);
            rc = 1;
        } else {
            char desc[256] = {0};
            llama_model_desc(m, desc, sizeof(desc));
            const llama_vocab * vocab = llama_model_get_vocab(m);
            std::printf("loaded %s\n  %s\n  params=%llu layers=%d n_embd=%d n_head=%d n_vocab=%d\n"
                        "  n_ctx_train=%d n_swa=%d\n",
                        model, desc,
                        (unsigned long long) llama_model_n_params(m), llama_model_n_layer(m),
                        llama_model_n_embd(m), llama_model_n_head(m),
                        vocab ? llama_vocab_n_tokens(vocab) : -1,
                        llama_model_n_ctx_train(m), llama_model_n_swa(m));
            devmem("after");
            llama_model_free(m);
        }
    }
    llama_backend_free();
    return rc;
}
