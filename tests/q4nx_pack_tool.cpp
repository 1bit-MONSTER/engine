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
// engine#3848 item 3, step 3d: the pipeline's entry point for the ctest row (`1bit pack` gets the same
// call behind a subcommand; this keeps the row from depending on the CLI's argument parsing).
#include <cstdio>
#include <string>

#include "q4nx_pack.h"

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: q4nx_pack_tool <in.gguf> <out dir> [--weight-layout rm|b8] [--dtype8 REGEX]\n");
        return 2;
    }
    onebit::npu::Q4nxPackOptions opt;
    opt.gguf    = argv[1];
    opt.out_dir = argv[2];
    // the one option the converter has that changes a recorded field (`1bit pack` parses the same flag;
    // this keeps the row from depending on the CLI)
    for (int i = 3; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--weight-layout") {
            opt.weight_layout = argv[++i];
        } else if (a == "--dtype8") {
            opt.dtype8 = argv[++i];
        }
    }
    onebit::npu::Q4nxPackSummary sum;
    std::string                  err;
    if (!onebit::npu::q4nx_pack(opt, sum, err)) {
        fprintf(stderr, "q4nx_pack: %s\n", err.c_str());
        return 1;
    }
    printf("q4nx_pack: %llu tensors (%llu exact, %llu requantised, %llu Q8), %llu bytes, tokenizer=%s\n",
           static_cast<unsigned long long>(sum.tensors), static_cast<unsigned long long>(sum.exact),
           static_cast<unsigned long long>(sum.requant), static_cast<unsigned long long>(sum.dtype8),
           static_cast<unsigned long long>(sum.file_bytes),
           sum.tokenizer_copied ? "copied" : "MISSING");
    return 0;
}
