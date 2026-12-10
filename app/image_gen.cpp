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
// image_gen.cpp -- see image_gen.h. The engine side is deliberately thin: pack recognition, one
// prompt/size/seed translation into the library's option keys, the pixel copy and the PNG. Everything
// below ONEBIT_SD is third_party/stable-diffusion.cpp's C API (MIT).

#include "image_gen.h"

#include "image_pack.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

#ifdef ONEBIT_SD
#include "stable-diffusion.h"
#include "stb_image_write.h"
#endif

namespace onebit::image {
namespace {

double ms_since(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

#ifdef ONEBIT_SD
void png_sink(void* context, void* data, int size) {
    auto* out = static_cast<std::vector<uint8_t>*>(context);
    const auto* p = static_cast<const uint8_t*>(data);
    out->insert(out->end(), p, p + size);
}

bool set_str(sd_opt_t* o, const char* key, const std::string& v, std::string* why) {
    if (sd_opt_set_string(o, key, v.c_str()) == SD_STATUS_OK) return true;
    *why = std::string("option ") + key + ": " + sd_get_last_error();
    return false;
}
bool set_int(sd_opt_t* o, const char* key, int64_t v, std::string* why) {
    if (sd_opt_set_int(o, key, v) == SD_STATUS_OK) return true;
    *why = std::string("option ") + key + ": " + sd_get_last_error();
    return false;
}
bool set_float(sd_opt_t* o, const char* key, double v, std::string* why) {
    if (sd_opt_set_float(o, key, v) == SD_STATUS_OK) return true;
    *why = std::string("option ") + key + ": " + sd_get_last_error();
    return false;
}
#endif

}  // namespace

bool resolve_pack_text_encoder(const std::string& pack_dir, std::string* text_encoder, std::string* why) {
    text_encoder->clear();
    PackInfo info;
    if (!inspect_image_pack(pack_dir, &info) || !info.is_image) {
        *why = pack_dir + ": " + (info.problem.empty() ? "not an image pack" : info.problem);
        return false;
    }
    const Component* text = nullptr;
    for (const auto& c : info.components)
        if (c.name == "text_encoder") text = &c;
    if (text != nullptr) {
        for (const auto& rel : text->readable) {
            if (rel.size() > 12 && rel.compare(rel.size() - 12, 12, ".safetensors") == 0) {
                *text_encoder = pack_dir + "/" + rel;
                return true;
            }
        }
    }
    *why = pack_dir + " has no readable text encoder (.safetensors); its text encoder is ONNX-only or absent, "
                       "which this lane cannot load (1bit image-info " + pack_dir + ")";
    return false;
}

bool generate_image(const GenOptions& opts, std::vector<GenImage>* images, GenTiming* timing, std::string* why) {
    images->clear();
    *timing = GenTiming{};
    if (opts.n != 1) {
        *why = "n=" + std::to_string(opts.n) + " is not implemented: this slice generates one image per request";
        return false;
    }
    if (opts.prompt.empty()) {
        *why = "the prompt is empty";
        return false;
    }
#ifdef ONEBIT_SD
    sd_ctx_opt_t* ctx_opt = sd_ctx_opt_create();
    sd_ctx_t* ctx = nullptr;
    sd_img_gen_opt_t* gen = nullptr;
    sd_result_t* result = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    if (ctx_opt == nullptr || !set_str(ctx_opt, "model_path", opts.model, why) ||
        (!opts.text_encoder.empty() && !set_str(ctx_opt, "clip_l_path", opts.text_encoder, why)) ||
        (!opts.backend.empty() && !set_str(ctx_opt, "backend", opts.backend, why)) ||
        !set_int(ctx_opt, "n_threads", opts.threads > 0 ? opts.threads : int(std::thread::hardware_concurrency()), why)) {
        if (why->empty()) *why = sd_get_last_error();
        sd_opt_free(ctx_opt);
        return false;
    }
    if (sd_ctx_create(ctx_opt, &ctx) != SD_STATUS_OK) {
        *why = std::string("load ") + opts.model + ": " + sd_get_last_error();
        sd_opt_free(ctx_opt);
        return false;
    }
    sd_opt_free(ctx_opt);
    const auto t1 = std::chrono::steady_clock::now();

    gen = sd_img_gen_opt_create();
    if (gen == nullptr || !set_str(gen, "prompt", opts.prompt, why) || !set_int(gen, "width", opts.width, why) ||
        !set_int(gen, "height", opts.height, why) || !set_int(gen, "seed", opts.seed, why) ||
        !set_int(gen, "sample.steps", opts.steps, why) || !set_str(gen, "sample.method", opts.method, why) ||
        !set_float(gen, "sample.guidance.txt_cfg", opts.cfg, why)) {
        if (gen != nullptr) sd_opt_free(gen);
        sd_ctx_free(ctx);
        return false;
    }
    if (!opts.negative.empty() && !set_str(gen, "negative_prompt", opts.negative, why)) {
        sd_opt_free(gen);
        sd_ctx_free(ctx);
        return false;
    }
    if (!opts.scheduler.empty() && !set_str(gen, "sample.scheduler", opts.scheduler, why)) {
        sd_opt_free(gen);
        sd_ctx_free(ctx);
        return false;
    }
    if (sd_generate_image(ctx, gen, &result) != SD_STATUS_OK) {
        *why = std::string("generate: ") + sd_get_last_error();
        sd_opt_free(gen);
        sd_ctx_free(ctx);
        return false;
    }
    const auto t2 = std::chrono::steady_clock::now();
    const size_t n = sd_result_get_image_count(result);
    if (n == 0) {
        *why = "the library returned no image";
        sd_result_free(result);
        sd_opt_free(gen);
        sd_ctx_free(ctx);
        return false;
    }
    // One PNG setting for every image of this call (stb's global, so no per-pixel surprise). Level 6 is
    // the same every time, which keeps the bytes reproducible for a fixed seed.
    stbi_write_png_compression_level = 6;
    for (size_t i = 0; i < n; ++i) {
        const sd_tensor_t* t = sd_result_get_image(result, i);
        if (t == nullptr || sd_tensor_rank(t) != 3) {
            *why = "the library returned an image tensor with an unexpected rank";
            continue;
        }
        const int c = int(sd_tensor_dim(t, 0)), w = int(sd_tensor_dim(t, 1)), h = int(sd_tensor_dim(t, 2));
        const auto* src = static_cast<const uint8_t*>(sd_tensor_data(t));
        if ((c != 1 && c != 3 && c != 4) || w <= 0 || h <= 0 || src == nullptr) {
            *why = "the library returned an image tensor that is not 1, 3 or 4 channels with a positive shape";
            continue;
        }
        GenImage img;
        img.width = w;
        img.height = h;
        img.channels = 3;
        img.rgb.resize(size_t(w) * size_t(h) * 3);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t o = (size_t(y) * size_t(w) + size_t(x)) * 3;
                const size_t in = size_t(y) * size_t(w) * size_t(c) + size_t(x) * size_t(c);
                if (c >= 3) {
                    img.rgb[o + 0] = src[in + 0];
                    img.rgb[o + 1] = src[in + 1];
                    img.rgb[o + 2] = src[in + 2];
                } else {
                    img.rgb[o + 0] = img.rgb[o + 1] = img.rgb[o + 2] = src[in];
                }
            }
        }
        if (!stbi_write_png_to_func(png_sink, &img.png, w, h, 3, img.rgb.data(), w * 3)) {
            *why = "PNG encode failed";
            continue;
        }
        images->push_back(std::move(img));
    }
    timing->open_ms = ms_since(t0, t1);
    timing->generate_ms = ms_since(t1, t2);
    sd_result_free(result);
    sd_opt_free(gen);
    sd_ctx_free(ctx);
    return !images->empty();
#else
    (void)opts;
    *why = "this build has no image lane (ONEBIT_SD=OFF): rebuild with the image submodule "
           "(`git submodule update --init --recursive --depth 1 third_party/stable-diffusion.cpp`) "
           "and -DONEBIT_SD=ON (engine#3864)";
    return false;
#endif
}

namespace {

bool parse_int(const std::string& s, int* out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (end == nullptr || *end != '\0' || v < 0 || v > 1000000) return false;
    *out = int(v);
    return true;
}

bool parse_float(const std::string& s, double* out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end == nullptr || *end != '\0' || !std::isfinite(v)) return false;
    *out = v;
    return true;
}

bool parse_size(const std::string& s, int* w, int* h) {
    const size_t x = s.find('x');
    if (x == std::string::npos) return false;
    return parse_int(s.substr(0, x), w) && parse_int(s.substr(x + 1), h) && *w >= 64 && *h >= 64 && *w <= 4096 &&
           *h <= 4096;
}

void usage(FILE* out) {
    std::fprintf(out,
                 "usage: 1bit image <model> -p <prompt> [options]\n"
                 "\n"
                 "  <model>              an upstream diffusers directory (unet/, vae_decoder/, text_encoder/) or one\n"
                 "                       .safetensors/.ckpt checkpoint whose weights are readable. A vendor pack whose\n"
                 "                       UNet/VAE are dd/ programs is refused and names the upstream repository.\n"
                 "      --pack <dir>     a vendor pack: its readable text encoder is used with <model>'s UNet/VAE,\n"
                 "                       so a pack contributes what it actually carries (engine#3864)\n"
                 "  -p, --prompt <text>  the prompt\n"
                 "      --negative <t>   negative prompt\n"
                 "  -o, --out <file>     PNG to write (default: output.png)\n"
                 "      --steps <n>      sample steps (default: 1, for SD-Turbo; SD1.5 usual is 20)\n"
                 "  -s, --seed <n>       RNG seed (default: 42; the same seed gives the same pixels)\n"
                 "      --cfg <f>        guidance scale (default: 1.0; SD1.5/SDXL usual is 7.0-7.5)\n"
                 "      --size <WxH>     default: 512x512 (SDXL/Playground/SD3 want 1024x1024); 64..4096, and\n"
                 "                       use multiples of 8 so the latent grid is not rounded\n"
                 "      --method <m>     sample method (default: euler_a)\n"
                 "      --scheduler <s>  the model's scheduler override\n"
                 "      --backend <b>    context.backend (e.g. cpu, ROCm0); empty uses the build's auto choice\n"
                 "      --threads <n>    CPU threads (default: hardware concurrency)\n"
                 "  -h, --help           this text\n"
                 "\n"
                 "  Loads and runs in this process; no Python, no server, no device is opened (engine#3864).\n"
                 "  `1bit image-info <dir>` first tells you which parts of a pack are readable.\n");
}

}  // namespace

int run_image(int argc, char** argv) {
    if (argc == 1 && argv[0] != nullptr && (std::string(argv[0]) == "--help" || std::string(argv[0]) == "-h")) {
        usage(stdout);
        return 0;
    }
    GenOptions opts;
    std::string out = "output.png";
    int positional = 0;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "1bit image: %s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            usage(stdout);
            return 0;
        } else if (a == "--pack") {
            opts.pack = next("--pack");
        } else if (a == "-p" || a == "--prompt") {
            opts.prompt = next("--prompt");
        } else if (a == "--negative") {
            opts.negative = next("--negative");
        } else if (a == "-o" || a == "--out") {
            out = next("--out");
        } else if (a == "--steps") {
            if (!parse_int(next("--steps"), &opts.steps) || opts.steps < 1) {
                std::fprintf(stderr, "1bit image: --steps needs a positive integer\n");
                return 2;
            }
        } else if (a == "-s" || a == "--seed") {
            if (!parse_int(next("--seed"), &opts.seed)) {
                std::fprintf(stderr, "1bit image: --seed needs a non-negative integer\n");
                return 2;
            }
        } else if (a == "--cfg") {
            if (!parse_float(next("--cfg"), &opts.cfg) || opts.cfg <= 0.0 || opts.cfg > 100.0) {
                std::fprintf(stderr, "1bit image: --cfg needs a finite number in (0, 100]\n");
                return 2;
            }
        } else if (a == "--size") {
            if (!parse_size(next("--size"), &opts.width, &opts.height) || opts.width < 64 || opts.height < 64) {
                std::fprintf(stderr, "1bit image: --size needs <WxH> with both 64..4096\n");
                return 2;
            }
        } else if (a == "--method") {
            opts.method = next("--method");
        } else if (a == "--scheduler") {
            opts.scheduler = next("--scheduler");
        } else if (a == "--backend") {
            opts.backend = next("--backend");
        } else if (a == "--threads") {
            if (!parse_int(next("--threads"), &opts.threads)) {
                std::fprintf(stderr, "1bit image: --threads needs a non-negative integer\n");
                return 2;
            }
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "1bit image: unknown option %s (1bit image --help)\n", a.c_str());
            return 2;
        } else if (positional++ == 0) {
            opts.model = a;
        } else {
            std::fprintf(stderr, "1bit image: one model argument only (1bit image --help)\n");
            return 2;
        }
    }
    if (opts.model.empty()) {
        usage(stderr);
        return 2;
    }
    if (opts.prompt.empty()) {
        std::fprintf(stderr, "1bit image: -p/--prompt is required\n");
        return 2;
    }

    // A vendor pack is recognised before the library sees it: handing sd.cpp a directory whose UNet is
    // `dd/*.fconst` only fails deep inside with a missing-weight message, and the operator's next move
    // is the same sentence image-info prints.
    std::error_code ec;
    if (fs::is_directory(opts.model, ec)) {
        PackInfo info;
        inspect_image_pack(opts.model, &info);
        if (info.is_image && !info.can_generate()) {
            std::fprintf(stderr,
                         "1bit image: %s cannot generate: %s. Fetch %s and point this command at that directory\n"
                         "(1bit image-info %s prints the components)\n",
                         opts.model.c_str(),
                         [&] {
                             std::string m;
                             for (const auto& x : info.missing_readable()) m += (m.empty() ? "" : ", ") + x;
                             return "readable weights needed for " + m;
                         }().c_str(),
                         info.upstream.empty() ? "the same model's upstream diffusers repository" : info.upstream.c_str(),
                         opts.model.c_str());
            return 1;
        }
        if (!info.is_image) {
            std::fprintf(stderr, "1bit image: %s\n", info.problem.c_str());
            return 1;
        }
    }

    // A pack contributes its readable text encoder; the image model comes from <model>. That is the
    // literal "generate from one pack" assembly: pack text encoder + upstream UNet/VAE.
    if (!opts.pack.empty()) {
        std::string why;
        if (!resolve_pack_text_encoder(opts.pack, &opts.text_encoder, &why)) {
            std::fprintf(stderr, "1bit image: --pack %s\n", why.c_str());
            return 1;
        }
    }

    std::vector<GenImage> images;
    GenTiming timing;
    std::string why;
    if (!generate_image(opts, &images, &timing, &why)) {
        std::fprintf(stderr, "1bit image: %s\n", why.c_str());
        return 1;
    }
    std::ofstream f(out, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "1bit image: cannot write %s\n", out.c_str());
        return 1;
    }
    f.write(reinterpret_cast<const char*>(images[0].png.data()), std::streamsize(images[0].png.size()));
    f.close();
    std::printf("1bit image: %s %dx%d, %d step%s, seed %d -> %s (%zu B)\n", opts.model.c_str(), images[0].width,
                images[0].height, opts.steps, opts.steps == 1 ? "" : "s", opts.seed, out.c_str(), images[0].png.size());
#ifdef ONEBIT_SD_HIP
    const char* lane = "HIP";
#else
    const char* lane = "CPU";
#endif
    std::printf("1bit image: ctx create %.1f ms, generate %.1f ms (in-process, %s%s%s)\n", timing.open_ms, timing.generate_ms,
                lane, opts.backend.empty() ? "" : ", backend ", opts.backend.c_str());
    return 0;
}

}  // namespace onebit::image
