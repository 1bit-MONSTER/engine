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
// image_pack.cpp -- see image_pack.h. Everything here is a scan: structure, two config fields and a
// safetensors header. No tensor is decoded, no device is opened and nothing is fetched.

#include "image_pack.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>

#include "safetensors.h"

namespace fs = std::filesystem;
using nlohmann::json;

namespace onebit::image {
namespace {

// The components an image pipeline is assembled from, in the order an operator reads them.
const char* const kComponentNames[] = {"text_encoder", "text_encoder_2", "text_encoder_3", "unet",
                                       "transformer", "vae_decoder", "vae_encoder", "controlnet"};

bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::char_traits<char>::length(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

bool is_vendor_file(const std::string& rel) {
    // AMD's compiled programs live under dd/ and carry these extensions. `.meta` alone is too generic, so it
    // counts only under dd/ (the _m1.0_npu shape) or in a name that says metastate.
    const std::string l = lower(rel);
    const bool under_dd = l.rfind("dd/", 0) == 0 || l.find("/dd/") != std::string::npos;
    return under_dd || ends_with(l, ".fconst") || ends_with(l, ".ctrlpkt") || ends_with(l, ".super") ||
           ends_with(l, ".state") || ends_with(l, ".xar");
}

bool is_readable_file(const std::string& rel) {
    const std::string l = lower(rel);
    return ends_with(l, ".safetensors") || ends_with(l, ".onnx") || ends_with(l, ".onnx.data") ||
           ends_with(l, ".gguf") || ends_with(l, ".bin");
}

bool read_json(const fs::path& p, json* out) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return false;
    std::ifstream f(p);
    if (!f) return false;
    try {
        f >> *out;
    } catch (const std::exception&) {
        return false;
    }
    return out->is_object();
}

std::string first_string(const json& j, const char* key) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_string()) return std::string();
    return it->get<std::string>();
}

int first_int(const json& j, const char* key) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_number_integer()) return 0;
    return it->get<int>();
}

std::vector<int> int_array(const json& j, const char* key) {
    std::vector<int> out;
    auto it = j.find(key);
    if (it == j.end() || !it->is_array()) return out;
    for (const auto& v : *it)
        if (v.is_number_integer()) out.push_back(v.get<int>());
    return out;
}

// `<root>/common/<name>` and `<root>/normal/<name>` are the SD3.5 layouts; FLUX splits the T5 into
// `text_encoder_3_gptq_v2/` or `text_encoder_3_int4/`. The first existing directory wins, in that order.
std::string find_component_dir(const fs::path& root, const std::string& name) {
    std::vector<std::string> candidates;
    if (name == "text_encoder_3")
        candidates = {"common/text_encoder_3_gptq_v2", "text_encoder_3_gptq_v2", "common/text_encoder_3_int4",
                      "text_encoder_3_int4", "common/text_encoder_3", "text_encoder_3"};
    else if (name == "vae_decoder")
        // diffusers' upstream tree names this directory `vae/`; AMD's packs use `vae_decoder/`.
        candidates = {"vae_decoder", "vae", "common/vae_decoder", "common/vae", "normal/vae_decoder", "normal/vae"};
    else
        candidates = {name, "common/" + name, "normal/" + name};
    std::error_code ec;
    for (const auto& c : candidates) {
        const fs::path p = root / c;
        if (fs::is_directory(p, ec)) return c;
    }
    return std::string();
}

std::string find_config(const fs::path& root, const std::string& component, const char* leaf = "config.json") {
    if (component.empty()) return std::string();
    std::error_code ec;
    for (const std::string& c : {component, component + "/dynamic"}) {
        const fs::path p = root / c / leaf;
        if (fs::is_regular_file(p, ec)) return p.string();
    }
    return std::string();
}

void scan_component(const fs::path& root, const std::string& rel_dir, Component* out) {
    out->dir = rel_dir;
    std::error_code ec;
    fs::recursive_directory_iterator it(root / rel_dir, fs::directory_options::skip_permission_denied, ec), end;
    for (; !ec && it != end; it.increment(ec)) {
        if (it.depth() >= 4) {
            it.disable_recursion_pending();
            continue;
        }
        if (!it->is_regular_file(ec) || ec) continue;
        std::error_code rec;
        const std::string rel = fs::relative(it->path(), root, rec).generic_string();
        if (rec || rel.empty()) continue;
        const uint64_t size = uint64_t(it->file_size(rec));
        if (is_vendor_file(rel)) {
            out->vendor.push_back(rel);
            out->vendor_bytes += size;
        } else if (is_readable_file(rel)) {
            out->readable.push_back(rel);
            out->readable_bytes += size;
        }
    }
    std::sort(out->readable.begin(), out->readable.end());
    std::sort(out->vendor.begin(), out->vendor.end());
}

// One header, not one decode. A 29 GB text encoder maps fine; only the JSON table is parsed.
bool read_tensor_table(const fs::path& root, const std::string& rel, TensorTable* out) {
    onebit::laya::Safetensors st;
    if (!st.open((root / rel).string())) return false;
    out->file = rel;
    for (const auto& name : st.names()) {
        const auto* t = st.raw(name);
        if (t == nullptr) continue;
        ++out->tensors;
        out->bytes += t->bytes;
        ++out->dtypes[t->dtype];
    }
    return out->tensors > 0;
}

const Component* find_component(const PackInfo& info, const char* name) {
    for (const auto& c : info.components)
        if (c.name == name) return &c;
    return nullptr;
}

std::string upstream_from_name(const std::string& dir) {
    std::string base = fs::path(dir).filename().string();
    const std::string n = lower(base);
    if (n.find("sd-turbo") != std::string::npos) return "stabilityai/sd-turbo";
    if (n.find("sdxl-turbo") != std::string::npos) return "stabilityai/sdxl-turbo";
    if (n.find("sdxl-base") != std::string::npos) return "stabilityai/stable-diffusion-xl-base-1.0";
    if (n.find("dreamshaper-xl") != std::string::npos) return "Lykon/dreamshaper-xl-lightning";
    if (n.find("playground-v2.5") != std::string::npos) return "playgroundai/playground-v2.5-1024px-aesthetic";
    if (n.find("segmind-vega") != std::string::npos) return "segmind/Segmind-Vega";
    if (n.find("ssd-1b") != std::string::npos) return "segmind/SSD-1B";
    if (n.find("controlnet-canny") != std::string::npos) return "lllyasviel/control_v11p_sd15_canny";
    if (n.find("flux.1-schnell") != std::string::npos) return "black-forest-labs/FLUX.1-schnell";
    if (n.find("flux.2-klein") != std::string::npos) return "black-forest-labs/FLUX.2-klein-4B";
    if (n.find("stable-diffusion-3.5") != std::string::npos) return "stabilityai/stable-diffusion-3.5-medium";
    if (n.find("stable-diffusion-3-medium") != std::string::npos) return "stabilityai/stable-diffusion-3-medium";
    if (n.find("kolors") != std::string::npos) return "Kwai-Kolors/Kolors";
    if (n.find("stable-diffusion-1.5") != std::string::npos) return "stable-diffusion-v1-5/stable-diffusion-v1-5";
    return std::string();
}

void set_family(PackInfo* info, const std::string& family, const std::string& evidence) {
    if (!info->family.empty()) return;
    info->family = family;
    info->family_evidence = evidence;
}

}  // namespace

std::vector<std::string> PackInfo::missing_readable() const {
    std::vector<std::string> missing;
    if (!text_to_image) return missing;
    const Component* text = find_component(*this, "text_encoder");
    if (text == nullptr || !text->has_readable()) missing.push_back("text_encoder");
    const Component* image = find_component(*this, "unet");
    if (image == nullptr || !image->has_readable()) {
        image = find_component(*this, "transformer");
        if (image == nullptr || !image->has_readable()) missing.push_back("unet/transformer");
    }
    const Component* vae = find_component(*this, "vae_decoder");
    if (vae == nullptr || !vae->has_readable()) missing.push_back("vae_decoder");
    return missing;
}

bool inspect_image_pack(const std::string& dir, PackInfo* out) {
    if (out == nullptr) return false;
    *out = PackInfo{};
    out->dir = dir;
    std::error_code ec;
    if (!fs::is_directory(fs::path(dir), ec)) {
        out->problem = dir + ": not a directory";
        return false;
    }
    const fs::path root(dir);

    json model_index;
    const bool has_index = read_json(root / "model_index.json", &model_index);

    // The components first: this is the part the refusal and the loader both need.
    for (const char* name : kComponentNames) {
        const std::string rel = find_component_dir(root, name);
        if (rel.empty()) continue;
        Component c;
        c.name = name;
        scan_component(root, rel, &c);
        if (c.present()) out->components.push_back(std::move(c));
    }

    const Component* unet = find_component(*out, "unet");
    const Component* transformer = find_component(*out, "transformer");
    const Component* vae = find_component(*out, "vae_decoder");
    const Component* text = find_component(*out, "text_encoder");
    const Component* controlnet = find_component(*out, "controlnet");

    // An upscaler is an image model but not a text-to-image pipeline: its ONNX files are fully readable.
    std::error_code up_ec;
    const bool upscaler = fs::is_directory(root / "onnx-models", up_ec) || fs::is_directory(root / "assets", up_ec);

    out->text_to_image = (unet != nullptr || transformer != nullptr) && !upscaler;

    if (!out->text_to_image && !upscaler) {
        out->problem = dir + " is not an image model directory: no unet/, transformer/, vae_decoder/ or onnx-models/";
        if (has_index) {
            const std::string cls = first_string(model_index, "_class_name");
            if (!cls.empty()) out->problem += " (model_index says " + cls + ")";
        }
        return true;
    }
    out->is_image = true;

    // Geometry from the components' own configs (absent fields stay 0).
    json j;
    const std::string unet_cfg = find_config(root, unet != nullptr ? unet->dir : std::string());
    if (!unet_cfg.empty() && read_json(unet_cfg, &j)) {
        out->unet_cross_attention_dim = first_int(j, "cross_attention_dim");
        out->unet_sample_size = first_int(j, "sample_size");
        out->unet_block_out_channels = int_array(j, "block_out_channels");
        out->unet_addition_embed_type = first_string(j, "addition_embed_type");
    }
    const std::string text_cfg = find_config(root, text != nullptr ? text->dir : std::string());
    json jt;
    if (!text_cfg.empty() && read_json(text_cfg, &jt)) {
        out->text_hidden_size = first_int(jt, "hidden_size");
        out->text_layers = first_int(jt, "num_hidden_layers");
    }
    const std::string vae_cfg = find_config(root, vae != nullptr ? vae->dir : std::string());
    json jv;
    if (!vae_cfg.empty() && read_json(vae_cfg, &jv)) {
        out->vae_latent_channels = first_int(jv, "latent_channels");
        auto it = jv.find("scaling_factor");
        if (it != jv.end() && it->is_number()) out->vae_scaling_factor = it->get<double>();
    }
    const std::string tr_cfg = find_config(root, transformer != nullptr ? transformer->dir : std::string());
    json jtr;
    if (!tr_cfg.empty() && read_json(tr_cfg, &jtr)) {
        out->transformer_class = first_string(jtr, "_class_name");
        out->transformer_in_channels = first_int(jtr, "in_channels");
        out->transformer_joint_attention_dim = first_int(jtr, "joint_attention_dim");
    }

    // Family: the transformer class is decisive; then the UNet's own shape. The directory name is used only
    // for the upstream repository, because several SDXL fine-tunes share the same geometry exactly.
    const std::string tr = lower(out->transformer_class);
    if (tr.find("flux2") != std::string::npos)
        set_family(out, "FLUX.2", "transformer._class_name=" + out->transformer_class);
    else if (tr.find("flux") != std::string::npos)
        set_family(out, "FLUX.1", "transformer._class_name=" + out->transformer_class);
    else if (tr.find("sd3") != std::string::npos || tr.find("stable_diffusion_3") != std::string::npos)
        set_family(out, "SD3 / SD3.5", "transformer._class_name=" + out->transformer_class);
    else if (out->unet_addition_embed_type == "text_time" && out->unet_cross_attention_dim == 2048)
        set_family(out, "SDXL", "unet.addition_embed_type=text_time, cross_attention_dim=2048");
    else if (out->unet_cross_attention_dim == 1024)
        set_family(out, "SD 2.1 / SD-Turbo", "unet.cross_attention_dim=1024, text hidden " +
                                                  std::to_string(out->text_hidden_size));
    else if (out->unet_cross_attention_dim == 768)
        set_family(out, "SD 1.5", "unet.cross_attention_dim=768, text hidden " + std::to_string(out->text_hidden_size));
    else if (upscaler)
        set_family(out, "upscaler", "onnx-models/ or assets/");
    else if (tr.find("kolors") != std::string::npos)
        set_family(out, "Kolors", "transformer._class_name=" + out->transformer_class);
    if (out->family == "SDXL" && text != nullptr) {
        json jt2;
        const std::string chatglm_cfg = find_config(root, text->dir);
        if (!chatglm_cfg.empty() && read_json(chatglm_cfg, &jt2) && first_string(jt2, "model_type") == "chatglm")
            out->family = "Kolors";
    }
    if (out->family.empty()) set_family(out, upscaler ? "upscaler" : "unknown", "no recognised config field");
    if (out->family == "SDXL" && out->unet_sample_size == 64)
        out->family_evidence += ", sample_size=64 (turbo/lightning class)";

    // Upstream: config `_name_or_path` first, then the repository/directory name.
    std::string upstream = upstream_from_name(dir);
    for (const json* cfg : {&jt, &jtr, &j}) {
        const std::string np = lower(first_string(*cfg, "_name_or_path"));
        if (np.empty()) continue;
        for (const char* needle : {"sd-turbo", "sdxl-turbo", "dreamshaper", "playground", "vega", "ssd-1b", "flux.1",
                                   "flux.2", "stable-diffusion-3.5", "stable-diffusion-3", "kolors", "stable-diffusion-1.5"}) {
            if (np.find(needle) == std::string::npos) continue;
            const std::string from_cfg = upstream_from_name(np);
            if (!from_cfg.empty()) upstream = from_cfg;
            break;
        }
        if (!upstream.empty() && np.find("sd-turbo") != std::string::npos) break;
    }
    out->upstream = upstream;

    // Summarise the readable tensor tables, at most one per component and three in total: a 35-repo
    // corpus should not spend seconds opening every shard of a 29 GB text encoder.
    for (const auto& c : out->components) {
        if (out->tables.size() >= 3) break;
        for (const auto& rel : c.readable) {
            if (!ends_with(rel, ".safetensors")) continue;
            TensorTable t;
            try {
                if (!read_tensor_table(root, rel, &t)) continue;
            } catch (const std::exception&) {
                continue;
            }
            out->tables.push_back(std::move(t));
            break;
        }
    }

    (void)controlnet;
    return true;
}

namespace {
std::string gb(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.2f GB", double(bytes) / (1000.0 * 1000.0 * 1000.0));
    return buf;
}
}  // namespace

std::string format_image_info(const PackInfo& info) {
    std::ostringstream o;
    o << "1bit image-info: " << info.dir << "\n";
    if (!info.is_image) {
        o << "  " << info.problem << "\n";
        return o.str();
    }
    o << "  family: " << info.family << "  (" << info.family_evidence << ")\n";
    o << "  prompt-to-image: " << (info.text_to_image ? "yes" : "no") << "\n";
    const auto missing = info.missing_readable();
    if (info.text_to_image) {
        o << "  can generate from this directory: " << (missing.empty() ? "yes" : "no");
        if (!missing.empty()) {
            o << "  (readable weights needed for:";
            for (const auto& m : missing) o << " " << m;
            o << ")\n";
        } else {
            o << "\n";
        }
    }
    o << "  components:\n";
    for (const auto& c : info.components) {
        const char* state = c.vendor_only() ? "dd-only" : (c.has_readable() ? (c.has_vendor() ? "readable+dd" : "readable") : "config-only");
        o << "    " << c.name;
        for (size_t i = c.name.size(); i < 18; ++i) o << ' ';
        o << state << "  " << c.readable.size() << " readable, " << c.vendor.size() << " dd  " << gb(c.readable_bytes)
          << " / " << gb(c.vendor_bytes) << "\n";
    }
    if (!info.tables.empty()) {
        o << "  readable tensor tables:\n";
        for (const auto& t : info.tables) {
            o << "    " << t.file << ": " << t.tensors << " tensors, " << t.bytes << " bytes";
            for (const auto& [dtype, n] : t.dtypes) o << ", " << dtype << "=" << n;
            o << "\n";
        }
    }
    uint64_t vendor_bytes = 0;
    for (const auto& c : info.components) vendor_bytes += c.vendor_bytes;
    if (vendor_bytes > 0) {
        o << "  vendor-compiled: " << gb(vendor_bytes)
          << " -- the image model is inside dd/ programs, not in a form this engine opens\n";
    }
    if (info.text_to_image && !missing.empty()) {
        if (!info.upstream.empty())
            o << "  fetch: " << info.upstream << " (its unet/, vae/ or transformer/, vae_decoder/)\n";
        else
            o << "  fetch: the directory name did not identify the model; fetch the same model's upstream\n"
                 "         diffusers repository (its unet/, vae/ or transformer/, vae_decoder/)\n";
        o << "  the pack's own text encoder, tokenizer/ and scheduler/ are readable and are what a pack can contribute\n";
    }
    return o.str();
}

int run_image_info(int argc, char** argv) {
    if (argc != 1 || argv[0] == nullptr || argv[0][0] == '-') {
        std::fprintf(stderr,
                     "usage: 1bit image-info <dir>\n"
                     "  reads an image pack's components, config geometry and safetensors headers; names which\n"
                     "  parts are readable and which upstream repository has the UNet/VAE this engine can open.\n"
                     "  No device, no weights decoded, no network (engine#3864)\n");
        return 2;
    }
    PackInfo info;
    const bool is_dir = inspect_image_pack(argv[0], &info);
    std::fputs(format_image_info(info).c_str(), stdout);
    if (!is_dir) return 1;
    return info.is_image ? 0 : 1;
}

}  // namespace onebit::image
