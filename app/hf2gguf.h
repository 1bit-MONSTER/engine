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

// app/hf2gguf.h — a Hugging Face safetensors checkpoint written out as a GGUF.
//
// engine#3857: the GPU route has no loader for the format most models on Hugging
// Face are published in (BF16/FP16 `model-*.safetensors` + `config.json`), and
// the fork's `convert_hf_to_gguf.py` is Python that we do not ship. This is the
// ahead-of-time converter built into `1bit convert-hf`: a native safetensors
// reader, the pinned fork's own tensor-name map (generated at build time by
// tools/hf2gguf/gen_tensor_map.py), and a GGUF v3 writer. Exact dtypes only --
// converting to a quant is a separate step that needs the GGUF route anyway.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace onebit::hf2gguf {

struct Options {
    std::string dir;    // the checkpoint directory (config.json + *.safetensors)
    std::string out;    // the GGUF to write
    std::string dtype;  // "bf16" (default), "f16", "f32", or "same" for the checkpoint's own types
    std::string name;   // general.name, default: the directory's basename
    // engine#3858: "none" (default) writes an exact-dtype GGUF and decodes any quantised
    // weight on the way; "q8_0" keeps the 2-D weights quantised, blocking them at 32.
    std::string quant;
    // engine#3857 slice 13 review: the pre-tokenizer llama.cpp should use, when the operator knows it and
    // the recipe cannot say. V2 and Coder-V2 carry byte-identical pre_tokenizer blocks (the pin tells them
    // apart by hashing, which this build cannot do), so without this a Coder checkpoint silently gets
    // `deepseek-llm` and a splitter that treats `_`, digits and punctuation differently from its own.
    std::string pre;
    // engine#3859: an ORT GenAI package with no config.json (Starling fp32 / xiaoyao fp16): the
    // repack synthesizes the checkpoint metadata from genai_config.json and the graph geometry.
    // Empty = read `<opts.dir>/config.json` as before.
    std::string config_json;
};

struct Result {
    std::string arch;         // general.architecture that was written
    size_t tensors = 0;       // tensors written
    uint64_t data_bytes = 0;  // bytes of tensor data (before alignment)
    size_t ignored = 0;       // checkpoint tensors skipped by name (rotary_emb.inv_freq etc.)
    size_t dropped_mtp = 0;   // engine#3857 slice 11: the NextN/MTP block dropped deliberately (GLM-4.6)
    size_t dropped_vision = 0;  // BACKLOG 12-12: a ConditionalGeneration wrapper's vision tower, dropped by prefix
    bool pre_unrecognised = false;  // engine#3857 slice 12: no pre-tokenizer recipe matched, so no `pre` key
};

// Throws std::runtime_error with a plain reason (the caller prints it and exits 1):
// unknown architecture, an unmapped tensor, a missing file, a shape that disagrees
// with config.json.
Result convert(const Options& opts);

// engine#3859: one tensor of a repack whose caller already decoded it and laid it out in its ggml
// type. A conversion streams from a mapped safetensors file; a repacked ORT GenAI package has no
// such file, because its weights are MatMulNBits blocks this build decodes. So the bytes come in
// here, and the container work below them -- metadata, offsets, preflight, temp file, rename -- is
// the one `convert()` uses.
struct OutTensor {
    std::string name;            // the GGUF tensor name
    std::vector<uint64_t> dims;  // ggml order: dims[0] is the input width
    std::string dtype;           // "Q4_1", "Q8_0", "F32", "F16" or "BF16"
    std::vector<char> bytes;     // tensor_bytes(dtype, ...) bytes, block-packed for a quant
};

// Writes `opts.out` from already-encoded tensors. `arch` is the `general.architecture` they belong
// to (it must be one this build has a map for: it selects the metadata set and the tokenizer rules).
// The metadata comes from `<opts.dir>/config.json` and the tokenizer files beside it, exactly as a
// conversion's does, so a repack and a conversion of one checkpoint declare the same model.
// `rope_theta` overrides the `rope_theta` config.json declares (0 = use config.json). A GenAI export bakes
// its RoPE tables in the graph and its config.json can still state the architecture default, so the caller
// passes the value it fitted from those tables (onnx/genai.h, `Model::rope_theta`).
Result write_tensors(const Options& opts, const std::string& arch, std::vector<OutTensor> tensors,
                     double rope_theta = 0.0);

// The arch names this build's table answers to, one per line, for `--help` and for
// the refusal to name what it does know.
std::string known_architectures();

// The arch a HF `architectures[0]` value maps to ("" if this build has no table for it), and
// the GGUF tensor name a checkpoint tensor maps to ("" if the arch's map has no entry).
// Both are what `convert()` itself consults; tests drive them directly.
std::string arch_for(const std::string& hf_arch);

// engine#3857: a conversion writes a second copy, so it refuses before creating a file when the directory
// cannot hold it ("" means it fits), and `--quant auto` picks between an exact copy and Q8_0 with those two
// numbers. Both are pure, so the test can hold the arithmetic rather than a 65 GB disk. `quant` is the plan
// about to be written, so the refusal can point at a smaller one instead of repeating what was just chosen, and
// `stale_bytes` (0 to omit) names what interrupted conversions left beside it.
std::string space_refusal(uint64_t need, uint64_t have, const std::string& quant, uint64_t stale_bytes = 0);
std::string quant_auto(uint64_t exact_bytes, uint64_t available);
std::string gguf_name_for(const std::string& arch, const std::string& hf_name);

}  // namespace onebit::hf2gguf