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

// engine#3864 (image half): what an image pack actually carries, before anything tries to run it.
//
// AMD's `*-amdnpu` and `*_m1.0_npu` repositories are diffusers trees where the text encoder is an ordinary
// `.safetensors`/`.onnx` pair and the UNet/VAE keep their weights inside the vendor's compiled `dd/` programs
// (`.fconst`/`.ctrlpkt`/`.super`/`.state`, or `.xar`+`meta`). This file is the scan, not a loader: it reads
// `config.json` and the safetensors tensor tables, names each component readable / vendor-only / absent, and
// says which upstream repository has the image model in a form this engine can open. No device, no weight is
// decoded, no network.
//
// It is also what `1bit image-info` prints, so an operator holding a 4 GB vendor artifact learns what to fetch
// instead of only that the directory is not servable.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace onebit::image {

// One component directory (`text_encoder/`, `unet/`, `vae_decoder/`, ...).
struct Component {
    std::string name;                    // "text_encoder", "unet", ...
    std::string dir;                     // path relative to the pack root, empty when absent
    std::vector<std::string> readable;   // relative paths of .safetensors/.onnx/.gguf files
    std::vector<std::string> vendor;     // relative paths of dd/ programs and .xar/.meta
    uint64_t readable_bytes = 0;
    uint64_t vendor_bytes = 0;

    bool present() const { return !dir.empty(); }
    bool has_readable() const { return !readable.empty(); }
    bool has_vendor() const { return !vendor.empty(); }
    // All weights in this component are vendor-compiled: the case the issue is about.
    bool vendor_only() const { return has_vendor() && !has_readable(); }
};

// One `.safetensors` header, summarised. The file itself is not read past its tensor table.
struct TensorTable {
    std::string file;                    // relative path
    size_t tensors = 0;
    uint64_t bytes = 0;                  // sum of the tensors' data_offsets spans
    std::map<std::string, size_t> dtypes;  // "F32" -> number of tensors
};

struct PackInfo {
    std::string dir;
    bool is_image = false;               // an image model, even if it cannot be generated from
    bool text_to_image = false;          // a prompt-to-image pipeline, not an upscaler
    std::string family;                  // "SD 1.5", "SD 2.1 / SD-Turbo", "SDXL", "SD3 / SD3.5", "FLUX.1", ...
    std::string upstream;                // repository that carries the readable UNet/VAE, when known
    std::string family_evidence;         // the fields the family was read from
    std::string problem;                 // set when the directory is not an image model

    std::vector<Component> components;
    std::vector<TensorTable> tables;

    // Best-effort geometry, from the components' own config.json. 0 = not present.
    int unet_cross_attention_dim = 0;
    int unet_sample_size = 0;
    std::vector<int> unet_block_out_channels;
    std::string unet_addition_embed_type;
    int text_hidden_size = 0;
    int text_layers = 0;
    int vae_latent_channels = 0;
    double vae_scaling_factor = 0.0;
    std::string transformer_class;
    int transformer_in_channels = 0;
    int transformer_joint_attention_dim = 0;

    // Components the prompt-to-image path still needs to find readable weights for.
    std::vector<std::string> missing_readable() const;
    bool can_generate() const { return is_image && text_to_image && missing_readable().empty(); }
};

// Structure + config + tensor-header scan. Returns false only when `dir` is not a directory; a directory that
// is not an image model comes back with is_image=false and problem set, so the caller can print the reason.
bool inspect_image_pack(const std::string& dir, PackInfo* out);

// The human-readable form `1bit image-info` prints (one block, no trailing newline requirement).
std::string format_image_info(const PackInfo& info);

// `1bit image-info <dir>`; returns 0 for an image pack (including one that still needs upstream weights),
// 1 for a directory that is not an image model, 2 for a usage error.
int run_image_info(int argc, char** argv);

}  // namespace onebit::image
