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

// engine#3864: one image, in-process, from the readable diffusers weights.
//
// The compute is `third_party/stable-diffusion.cpp` (MIT, ggml) built only when ONEBIT_SD is on. This
// header is the engine-owned surface: a prompt and a size in, PNG bytes and timings out. It loads a
// full upstream diffusers directory or a single-file checkpoint; a vendor `dd/` pack is recognised by
// app/image_pack.h and refused with the upstream repository to fetch, never handed to the library.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace onebit::image {

struct GenOptions {
    std::string model;                 // diffusers dir, or one .safetensors/.ckpt
    std::string pack;                  // optional vendor pack: its readable text encoder substitutes for the model's
    std::string text_encoder;          // resolved from `pack` when set; clip_l_path
    std::string prompt;
    std::string negative;
    int width = 512;
    int height = 512;
    int steps = 1;
    int seed = 42;
    double cfg = 1.0;                  // SD-Turbo wants 1.0; SD1.5/SDXL usually 7.0-7.5
    std::string method = "euler_a";    // sample.method
    std::string scheduler;             // sample.scheduler, empty = the model's own
    std::string backend;               // context.backend, empty = the build's auto choice (ROCm0 in a HIP build)
    int threads = 0;                   // 0 = hardware concurrency
    int n = 1;                         // one image per call for now; the route starts here too
};

struct GenImage {
    int width = 0;
    int height = 0;
    int channels = 3;
    std::vector<uint8_t> rgb;          // height * width * channels, row-major (as sd.cpp returns it)
    std::vector<uint8_t> png;          // encoded PNG of the same pixels
};

struct GenTiming {
    double open_ms = 0.0;
    double generate_ms = 0.0;
};

// Generates `opts.n` images (only 1 is implemented; a larger n is refused by name). Returns false and
// sets `why` on any failure, including "this build has no image lane".
bool generate_image(const GenOptions& opts, std::vector<GenImage>* images, GenTiming* timing, std::string* why);

// `--pack`: the pack's readable text encoder file, or false with `why` when it is ONNX-only / absent.
// Shared by `1bit image` and `1bit serve` so both refuse the same way.
bool resolve_pack_text_encoder(const std::string& pack_dir, std::string* text_encoder, std::string* why);

// `1bit image`: parse, load, generate, write, print the timing. Returns 0 on success, 1 on a refused or
// failed generation, 2 on a usage error.
int run_image(int argc, char** argv);

}  // namespace onebit::image
