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
// tests/image_pack_test: engine#3864's image reader (`1bit image-info`), with fixture packs that carry
// the same shapes as the Hugging Face repositories and no real weights: a tiny valid safetensors table
// plus the vendor `dd/` extensions. No device, no network.
//
// It pins:
//  1. SD1.5 `-amdnpu`: text encoder readable, UNet+VAE dd-only, family/upstream, and that the directory
//     cannot generate by itself (the message says what to fetch);
//  2. SD-Turbo's SD2.1 geometry (cross_attention_dim 1024, text hidden 1024 x 23);
//  3. SDXL (`addition_embed_type=text_time`, cross 2048) and the name-based turbo hint;
//  4. FLUX.2's `Flux2Transformer2DModel`;
//  5. an SD3.5 layout (`common/` + `normal/`), not the flat one;
//  6. Kolors (SDXL geometry + chatglm text encoder);
//  7. a full upstream diffusers tree: all three components readable, so it CAN generate;
//  8. an upscaler: ONNX readable but not text-to-image;
//  9. a non-image directory and a missing path: refused, with a reason.

#include "image_pack.h"

#include "tmp_root.h"

#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
        ++failures;
    } else {
        std::fprintf(stderr, "ok   %s\n", what.c_str());
    }
}

bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

void write_file(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    f.write(s.data(), std::streamsize(s.size()));
}

// A valid safetensors container with one F32 tensor of four values.
void write_safetensors(const fs::path& p) {
    std::string header = R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
    while (header.size() % 8 != 0) header.push_back(' ');
    std::string out(8, '\0');
    const uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) out[size_t(i)] = char((n >> (8 * i)) & 0xff);
    out += header;
    out.append(16, '\0');
    write_file(p, out);
}


struct Fixture {
    fs::path root;

    explicit Fixture(const std::string& name) {
        static int n = 0;
        // The pack's directory name is part of the input (AMD's repositories are named after the model), so the
        // scratch parent carries the pid and this fixture's name is the last path component.
        root = ::onebit::test::tmp_root() /
               ("image_pack." + std::to_string(::getpid()) + "." + std::to_string(n++)) / name;
        fs::create_directories(root);
    }
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(root.parent_path(), ec);
    }

    void json(const std::string& rel, const std::string& body) const { write_file(root / rel, body); }
    void file(const std::string& rel, const std::string& body = "x") const { write_file(root / rel, body); }
    void weights(const std::string& rel) const { write_safetensors(root / rel); }
    std::string dir() const { return root.string(); }
};

void text_encoder(Fixture& f, const std::string& dir, int hidden, int layers, const std::string& model_type = "clip_text_model") {
    f.json(dir + "/config.json", "{\"hidden_size\":" + std::to_string(hidden) + ",\"num_hidden_layers\":" +
                                     std::to_string(layers) + ",\"model_type\":\"" + model_type + "\"}");
    f.weights(dir + "/model.safetensors");
}

void vae(Fixture& f, const std::string& dir) {
    f.json(dir + "/config.json", "{\"_class_name\":\"AutoencoderKL\",\"latent_channels\":4,\"scaling_factor\":0.18215}");
}

void dd(Fixture& f, const std::string& dir) {
    f.file(dir + "/dd/dd_metastate_x.fconst");
    f.file(dir + "/dd/dd_metastate_x.ctrlpkt");
    f.file(dir + "/dd/dd_metastate_x.state");
}

const onebit::image::Component* component(const onebit::image::PackInfo& info, const char* name) {
    for (const auto& c : info.components)
        if (c.name == name) return &c;
    return nullptr;
}

void test_sd15_vendor_pack() {
    Fixture f("stable-diffusion-1.5-amdnpu");
    f.json("scheduler/scheduler_config.json", "{\"_class_name\":\"EulerDiscreteScheduler\"}");
    text_encoder(f, "text_encoder", 768, 12);
    f.json("unet/config.json",
           R"({"_class_name":"UNet2DConditionModel","cross_attention_dim":768,"sample_size":64,"block_out_channels":[320,640,1280,1280]})");
    dd(f, "unet");
    // The real packs carry `dd/replaced.onnx`, a stub graph, beside the compiled program. It is under dd/,
    // so it must count as vendor, not as a readable UNet -- otherwise this directory would wrongly say it
    // can generate.
    f.file("unet/dd/replaced.onnx", "stub");
    f.json("vae_decoder/config.json", R"({"_class_name":"AutoencoderKL","latent_channels":4,"scaling_factor":0.18215})");
    dd(f, "vae_decoder");
    f.file("vae_decoder/dd/replaced.onnx", "stub");

    onebit::image::PackInfo info;
    check(onebit::image::inspect_image_pack(f.dir(), &info), "SD1.5: inspect succeeds");
    check(info.is_image, "SD1.5: is an image model");
    check(info.text_to_image, "SD1.5: is text-to-image");
    check(info.family == "SD 1.5", "SD1.5: family");
    check(info.unet_cross_attention_dim == 768, "SD1.5: cross_attention_dim 768");
    check(info.text_hidden_size == 768 && info.text_layers == 12, "SD1.5: text encoder geometry");
    check(info.upstream == "stable-diffusion-v1-5/stable-diffusion-v1-5", "SD1.5: upstream repo");
    check(!info.can_generate(), "SD1.5 pack: cannot generate from the pack alone");
    const auto missing = info.missing_readable();
    check(missing.size() == 2 && missing[0] == "unet/transformer" && missing[1] == "vae_decoder", "SD1.5: missing names");

    const auto* t = component(info, "text_encoder");
    const auto* u = component(info, "unet");
    const auto* v = component(info, "vae_decoder");
    check(t != nullptr && t->has_readable() && !t->vendor_only(), "SD1.5: text encoder readable");
    check(u != nullptr && u->vendor_only(), "SD1.5: unet is dd-only");
    check(v != nullptr && v->vendor_only(), "SD1.5: vae is dd-only");
    check(u != nullptr && u->readable.empty(), "SD1.5: dd/replaced.onnx is not a readable UNet");
    check(info.tables.size() == 1 && info.tables[0].tensors == 1 && info.tables[0].bytes == 16 &&
              info.tables[0].dtypes.at("F32") == 1,
          "SD1.5: safetensors header read");

    const std::string out = onebit::image::format_image_info(info);
    check(contains(out, "dd-only"), "SD1.5: message says dd-only");
    check(contains(out, "vendor-compiled"), "SD1.5: message says vendor-compiled");
    check(contains(out, "fetch: stable-diffusion-v1-5/stable-diffusion-v1-5"), "SD1.5: message names the upstream");
    check(contains(out, "can generate from this directory: no"), "SD1.5: message says it cannot generate");
}

void test_renamed_pack() {
    // The structure can identify a model when the directory name cannot. The fetch line must say that
    // rather than read as though nothing matched (review of #4151).
    Fixture f("my-sd15-copy");
    text_encoder(f, "text_encoder", 768, 12);
    f.json("unet/config.json", R"({"_class_name":"UNet2DConditionModel","cross_attention_dim":768,"sample_size":64})");
    dd(f, "unet");
    vae(f, "vae_decoder");
    dd(f, "vae_decoder");

    onebit::image::PackInfo info;
    check(onebit::image::inspect_image_pack(f.dir(), &info), "renamed: inspect succeeds");
    check(info.family == "SD 1.5", "renamed: family still from the config");
    check(info.upstream.empty(), "renamed: no upstream guessed from the name");
    const std::string out = onebit::image::format_image_info(info);
    check(contains(out, "the directory name did not identify the model"), "renamed: the message says the name did not identify it");
}

void test_sd_turbo() {
    Fixture f("sd-turbo-amdnpu");
    text_encoder(f, "text_encoder", 1024, 23);
    f.json("unet/config.json",
           R"({"_class_name":"UNet2DConditionModel","cross_attention_dim":1024,"sample_size":64,"block_out_channels":[320,640,1280,1280]})");
    dd(f, "unet");
    vae(f, "vae_decoder");
    dd(f, "vae_decoder");

    onebit::image::PackInfo info;
    check(onebit::image::inspect_image_pack(f.dir(), &info), "SD-Turbo: inspect succeeds");
    check(contains(info.family, "SD 2.1"), "SD-Turbo: SD2.1 geometry");
    check(info.upstream == "stabilityai/sd-turbo", "SD-Turbo: upstream");
    check(info.text_hidden_size == 1024 && info.text_layers == 23, "SD-Turbo: text encoder geometry");
}

void test_sdxl() {
    Fixture f("sdxl-turbo-amdnpu");
    text_encoder(f, "text_encoder", 768, 12);
    text_encoder(f, "text_encoder_2", 1280, 32);
    f.json("unet/config.json",
           R"({"_class_name":"UNet2DConditionModel","cross_attention_dim":2048,"sample_size":64,"addition_embed_type":"text_time"})");
    dd(f, "unet");
    vae(f, "vae_decoder");
    dd(f, "vae_decoder");

    onebit::image::PackInfo info;
    check(onebit::image::inspect_image_pack(f.dir(), &info), "SDXL: inspect succeeds");
    check(info.family == "SDXL", "SDXL: family");
    check(info.upstream == "stabilityai/sdxl-turbo", "SDXL: turbo upstream from the name");
    check(component(info, "text_encoder_2") != nullptr, "SDXL: second text encoder found");
    check(!info.can_generate(), "SDXL: dd-only unet blocks generation");
}

void test_flux2() {
    Fixture f("FLUX.2-klein-4B-amdnpu");
    text_encoder(f, "text_encoder", 2560, 36, "qwen3");
    f.json("transformer/config.json",
           R"({"_class_name":"Flux2Transformer2DModel","in_channels":128,"joint_attention_dim":7680,"patch_size":1})");
    dd(f, "transformer");
    f.weights("vae_decoder/model.safetensors");

    onebit::image::PackInfo info;
    check(onebit::image::inspect_image_pack(f.dir(), &info), "FLUX.2: inspect succeeds");
    check(info.family == "FLUX.2", "FLUX.2: family");
    check(info.upstream == "black-forest-labs/FLUX.2-klein-4B", "FLUX.2: upstream");
    check(info.transformer_in_channels == 128, "FLUX.2: transformer geometry");
    check(component(info, "transformer") != nullptr && component(info, "transformer")->vendor_only(), "FLUX.2: transformer dd-only");
}

void test_sd35_layout() {
    Fixture f("stable-diffusion-3.5-medium-amdnpu");
    text_encoder(f, "common/text_encoder", 768, 12);
    text_encoder(f, "common/text_encoder_2", 1280, 32);
    f.json("normal/transformer/config.json",
           R"({"_class_name":"SD3Transformer2DModel","in_channels":16,"joint_attention_dim":4096,"patch_size":2})");
    dd(f, "normal/transformer");
    vae(f, "common/vae_decoder");

    onebit::image::PackInfo info;
    check(onebit::image::inspect_image_pack(f.dir(), &info), "SD3.5: inspect succeeds");
    check(info.family == "SD3 / SD3.5", "SD3.5: family");
    check(component(info, "transformer") != nullptr && component(info, "transformer")->dir == "normal/transformer",
          "SD3.5: transformer found under normal/");
    check(component(info, "text_encoder") != nullptr && component(info, "text_encoder")->has_readable(),
          "SD3.5: text encoder found under common/");
}

void test_kolors() {
    Fixture f("kolors-1.8.0-amdnpu");
    text_encoder(f, "text_encoder", 4096, 28, "chatglm");
    f.json("unet/config.json",
           R"({"_class_name":"UNet2DConditionModel","cross_attention_dim":2048,"sample_size":128,"addition_embed_type":"text_time"})");
    dd(f, "unet");

    onebit::image::PackInfo info;
    check(onebit::image::inspect_image_pack(f.dir(), &info), "Kolors: inspect succeeds");
    check(info.family == "Kolors", "Kolors: chatglm text encoder distinguishes it from SDXL");
    check(info.upstream == "Kwai-Kolors/Kolors", "Kolors: upstream");
}

void test_full_upstream_tree() {
    Fixture f("stable-diffusion-v1-5");
    f.json("model_index.json", R"({"_class_name":"StableDiffusionPipeline"})");
    text_encoder(f, "text_encoder", 768, 12);
    f.json("unet/config.json", R"({"_class_name":"UNet2DConditionModel","cross_attention_dim":768,"sample_size":64})");
    f.weights("unet/diffusion_pytorch_model.safetensors");
    vae(f, "vae_decoder");
    f.weights("vae_decoder/diffusion_pytorch_model.safetensors");

    onebit::image::PackInfo info;
    check(onebit::image::inspect_image_pack(f.dir(), &info), "upstream: inspect succeeds");
    check(info.can_generate(), "upstream: all three components readable -> can generate");
    check(info.missing_readable().empty(), "upstream: nothing missing");
    const std::string out = onebit::image::format_image_info(info);
    check(contains(out, "can generate from this directory: yes"), "upstream: message says it can generate");
}

void test_upstream_vae_alias() {
    // A diffusers tree uses `vae/`, not AMD's `vae_decoder/`. Both must satisfy the same pipeline check,
    // otherwise `1bit image <upstream dir>` refuses a directory the library can actually load.
    Fixture f("sd15-upstream-vae");
    text_encoder(f, "text_encoder", 768, 12);
    f.json("unet/config.json", R"({"_class_name":"UNet2DConditionModel","cross_attention_dim":768,"sample_size":64})");
    f.weights("unet/diffusion_pytorch_model.safetensors");
    f.json("vae/config.json", R"({"_class_name":"AutoencoderKL","latent_channels":4,"scaling_factor":0.18215})");
    f.weights("vae/diffusion_pytorch_model.safetensors");

    onebit::image::PackInfo info;
    check(onebit::image::inspect_image_pack(f.dir(), &info), "upstream vae/: inspect succeeds");
    check(info.can_generate(), "upstream vae/: diffusers vae/ satisfies the pipeline check");
    const auto* v = component(info, "vae_decoder");
    check(v != nullptr && v->dir == "vae" && v->has_readable(), "upstream vae/: found under vae/");
}

void test_upscaler() {
    Fixture f("realesrgan-256x256-tiles-amdnpu");
    f.file("onnx-models/realesrgan_x4.onnx", "onnx");
    f.file("assets/sample.png", "png");

    onebit::image::PackInfo info;
    check(onebit::image::inspect_image_pack(f.dir(), &info), "upscaler: inspect succeeds");
    check(info.is_image, "upscaler: is an image model");
    check(!info.text_to_image, "upscaler: not text-to-image");
    check(info.family == "upscaler", "upscaler: family");
}

void test_not_image() {
    Fixture f("llm");
    f.json("config.json", R"({"model_type":"qwen3"})");
    f.file("model.q4nx");
    onebit::image::PackInfo info;
    check(onebit::image::inspect_image_pack(f.dir(), &info), "non-image: inspect returns a directory verdict");
    check(!info.is_image, "non-image: not an image model");
    check(contains(info.problem, "not an image model"), "non-image: problem names the reason");

    onebit::image::PackInfo missing;
    check(!onebit::image::inspect_image_pack(f.dir() + "/does-not-exist", &missing), "missing path: inspect false");
    check(contains(missing.problem, "not a directory"), "missing path: problem says not a directory");
}

}  // namespace

int main() {
    test_sd15_vendor_pack();
    test_renamed_pack();
    test_sd_turbo();
    test_sdxl();
    test_flux2();
    test_sd35_layout();
    test_kolors();
    test_full_upstream_tree();
    test_upstream_vae_alias();
    test_upscaler();
    test_not_image();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::fprintf(stderr, "all checks passed\n");
    return 0;
}
