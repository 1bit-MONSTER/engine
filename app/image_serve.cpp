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
// image_serve.cpp -- see image_serve.h. The route is deliberately the OpenAI images shape and nothing
// more: one prompt -> one b64 PNG, one generation at a time, no streaming, no URL fetch. The model is
// fixed at startup (serve holds one model), so `model` in the body is informational.

#include "image_serve.h"

#include "image_gen.h"
#include "image_pack.h"
#if defined(ONEBIT_NPU_HOST)
#include "oga_pack.h"   // engine#3864: a vendor-compiled image pack is refused before this route picks a device
#endif

#include <nlohmann/json.hpp>
#include <httplib.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;

namespace onebit::image {
namespace {

std::string b64(const std::vector<uint8_t>& in) {
    static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        const uint32_t a = in[i], b = i + 1 < in.size() ? in[i + 1] : 0, c = i + 2 < in.size() ? in[i + 2] : 0;
        const uint32_t v = (a << 16) | (b << 8) | c;
        out.push_back(t[(v >> 18) & 63]);
        out.push_back(t[(v >> 12) & 63]);
        out.push_back(i + 1 < in.size() ? t[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < in.size() ? t[v & 63] : '=');
    }
    return out;
}

bool parse_int(const std::string& s, int* out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (end == nullptr || *end != '\0' || v < 0 || v > 1000000) return false;
    *out = int(v);
    return true;
}

bool parse_size(const std::string& s, int* w, int* h) {
    const size_t x = s.find('x');
    if (x == std::string::npos) return false;
    // 4096 is above every pipeline's native size (SDXL/Playground/SD3 are 1024); a larger request is a
    // typo or an attempt to make the server allocate a terabyte-scale latent, so it is refused by name.
    return parse_int(s.substr(0, x), w) && parse_int(s.substr(x + 1), h) && *w >= 64 && *h >= 64 && *w <= 4096 &&
           *h <= 4096;
}

void error_json(httplib::Response& res, int status, const std::string& message) {
    json j;
    j["error"] = {{"message", message}, {"type", "invalid_request_error"}};
    res.status = status;
    res.set_content(j.dump(), "application/json");
}

void usage(FILE* out) {
    std::fprintf(out,
                 "usage: 1bit serve -m <image dir> [--pack DIR] [--host H] [--port N] [--threads N] [--backend B]\n"
                 "\n"
                 "  -m is a readable diffusers directory (unet/ + vae/ or vae_decoder/ + text_encoder/) or a\n"
                 "  vendor pack with a readable text encoder; a dd-only pack is refused, naming the upstream\n"
                 "  repository. --pack takes the vendor pack's text encoder with -m's upstream UNet/VAE.\n"
                 "\n"
                 "  GET  /health\n"
                 "  GET  /v1/models\n"
                 "  POST /v1/images/generations   {prompt, n=1, size, steps, seed, cfg_scale, response_format}\n"
                 "                                -> {created, data:[{b64_json}]}\n"
                 "\n"
                 "  The build chooses CPU or HIP at startup; --backend overrides it. One generation at a\n"
                 "  time (engine#3864).\n");
}

}  // namespace

bool maybe_serve_image(int argc, char** argv, int* rc) {
    std::string model, pack, host = "127.0.0.1", backend, device, port_s, threads_s;
    int port = 8000, threads = 0;
    bool help = false;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "1bit serve: %s needs a value\n", what);
                return std::string();
            }
            return argv[++i];
        };
        if (a == "-m" || a == "--model") {
            model = next("--model");
        } else if (a == "--pack") {
            pack = next("--pack");
        } else if (a == "--host") {
            host = next("--host");
        } else if (a == "--port") {
            port_s = next("--port");
        } else if (a == "--threads") {
            threads_s = next("--threads");
        } else if (a == "--backend") {
            backend = next("--backend");
        } else if (a == "--device") {
            device = next("--device");
        } else if (a == "-h" || a == "--help") {
            help = true;
        }
    }
    std::error_code ec;
    if (!help && (model.empty() || !fs::is_directory(model, ec))) return false;  // not ours: run_serve handles it
    if (help) {
        // Only claim --help when -m already names an image model; otherwise this is serve's own help.
        if (model.empty() || !fs::is_directory(model, ec)) return false;
    }
    PackInfo info;
    inspect_image_pack(model, &info);
    // The device and numeric flags below belong to the IMAGE route only. An LLM `serve -m file.gguf
    // --device hrx` must fall through untouched: #4140's device sentence lives on that path.
    if (!info.is_image) return false;
    if (!port_s.empty() && !parse_int(port_s, &port)) {
        std::fprintf(stderr, "1bit serve: --port needs a non-negative integer\n");
        *rc = 2;
        return true;
    }
    if (!threads_s.empty() && !parse_int(threads_s, &threads)) {
        std::fprintf(stderr, "1bit serve: --threads needs a non-negative integer\n");
        *rc = 2;
        return true;
    }
    // The image lane's device names are its own: sd.cpp addresses the GPU as `gpu`/`hip`/`auto` (its
    // `backend` option also takes `ROCm0`), while the LLM route's set is `hrx`/`cpu` (#4140). `hip` is
    // accepted here because it is the library's name, not because the LLM route learned a third one.
    if (!device.empty()) {
        if (device == "cpu")
            backend = "cpu";
        else if (device != "gpu" && device != "hip" && device != "auto") {
#if defined(ONEBIT_NPU_HOST)
            // engine#3864: a vendor-compiled pack (`-amdnpu`, `-medusa`) is why `npu` was asked for, and the answer
            // is a different model rather than a different flag -- the structural refusal (app/oga_pack.cpp) says
            // which family it is and what to serve instead. Any OTHER device mistake on a readable pack keeps this
            // route's own sentence, and `serve -m <pack>` with no device still gets the image route's more specific
            // "cannot generate … fetch <upstream>" refusal, which names the exact repository.
            if (const std::string why = onebit::oga::vendor_pack_problem(model); !why.empty()) {
                std::fprintf(stderr, "1bit serve: %s\n", why.c_str());
                *rc = 1;
                return true;
            }
#endif
            std::fprintf(stderr, "1bit serve: image generation takes --device cpu|gpu|auto (got %s)\n", device.c_str());
            *rc = 2;
            return true;
        }
    }
    if (help) {
        usage(stdout);
        *rc = 0;
        return true;
    }
    if (!info.can_generate()) {
        std::string missing;
        for (const auto& m : info.missing_readable()) missing += (missing.empty() ? "" : ", ") + m;
        std::fprintf(stderr,
                     "1bit serve: %s cannot generate: readable weights needed for %s. Fetch %s and point -m at that\n"
                     "directory (1bit image-info %s prints the components)\n",
                     model.c_str(), missing.c_str(),
                     info.upstream.empty() ? "the same model's upstream diffusers repository" : info.upstream.c_str(),
                     model.c_str());
        *rc = 1;
        return true;
    }
    GenOptions base;
    base.model = model;
    base.threads = threads > 0 ? threads : 0;
    base.backend = backend;
    if (!pack.empty()) {
        std::string why;
        if (!resolve_pack_text_encoder(pack, &base.text_encoder, &why)) {
            std::fprintf(stderr, "1bit serve: --pack %s\n", why.c_str());
            *rc = 1;
            return true;
        }
    }
    const std::string model_id = fs::path(model).filename().string();
    const auto created = std::time(nullptr);
    httplib::Server svr;
    std::mutex one_at_a_time;

    svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(R"({"status":"ok"})", "application/json");
    });
    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        json j;
        j["object"] = "list";
        j["data"] = json::array({{{"id", model_id}, {"object", "model"}, {"created", created}}});
        res.set_content(j.dump(), "application/json");
    });
    svr.Post("/v1/images/generations", [&](const httplib::Request& req, httplib::Response& res) {
        // Every field read is inside the try: a valid JSON body with a wrong TYPE (`"n": "two"`,
        // `"size": 1024`, `"steps": "many"`) throws nlohmann's type_error, and that is a client mistake,
        // not a server fault. Without this it became an empty 500 -- the one status a client retries.
        json body;
        GenOptions o = base;
        try {
            body = json::parse(req.body);
            if (!body.is_object()) {
                error_json(res, 400, "the request body must be a JSON object");
                return;
            }
            o.prompt = body.value("prompt", "");
            if (o.prompt.empty()) {
                error_json(res, 400, "prompt is required");
                return;
            }
            const int n = body.value("n", 1);
            if (n != 1) {
                error_json(res, 400, "n=" + std::to_string(n) + " is not implemented: one image per request");
                return;
            }
            const std::string size = body.value("size", "");
            if (!size.empty() && !parse_size(size, &o.width, &o.height)) {
                error_json(res, 400, "size must be <WxH> with both 64..4096");
                return;
            }
            o.steps = body.value("steps", 1);
            o.seed = body.value("seed", 42);
            o.cfg = body.value("cfg_scale", 1.0);
            const std::string fmt = body.value("response_format", "b64_json");
            if (fmt != "b64_json") {
                error_json(res, 400, "response_format must be b64_json (no URL store in this build)");
                return;
            }
        } catch (const nlohmann::json::exception& e) {
            error_json(res, 400, std::string("the request body: ") + e.what());
            return;
        }
        std::vector<GenImage> images;
        GenTiming timing;
        std::string why;
        {
            // One generation at a time: SD's context and ggml buffers are not re-entrant, and the route
            // holds one model. The lock covers only generate_image (no route or callbacks under it).
            std::lock_guard<std::mutex> lock(one_at_a_time);
            if (!generate_image(o, &images, &timing, &why)) {
                error_json(res, 500, why);
                return;
            }
        }
        json j;
        j["created"] = created;
        j["data"] = json::array({{{"b64_json", b64(images[0].png)}}});
        res.set_content(j.dump(), "application/json");
        std::fprintf(stderr, "1bit image-serve: %dx%d, %d step(s), seed %d, generate %.1f ms\n", images[0].width,
                     images[0].height, o.steps, o.seed, timing.generate_ms);
    });
    svr.set_error_handler([](const httplib::Request&, httplib::Response& res) {
        if (res.status == 404) {
            json j;
            j["error"] = {{"message", "no such route"}, {"type", "invalid_request_error"}};
            res.set_content(j.dump(), "application/json");
        }
    });

    const int bound = port == 0 ? svr.bind_to_any_port(host) : (svr.bind_to_port(host, port) ? port : -1);
    if (bound <= 0) {
        std::fprintf(stderr, "1bit serve: cannot bind %s:%d\n", host.c_str(), port);
        *rc = 1;
        return true;
    }
    std::fprintf(stderr, "1bit image-serve: %s on http://%s:%d (in-process, images only)\n", model.c_str(),
                 host.c_str(), bound);
    std::fflush(stderr);
    *rc = svr.listen_after_bind() ? 0 : 1;
    return true;
}

}  // namespace onebit::image
