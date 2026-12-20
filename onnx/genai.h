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
// onnx/genai.h -- an ORT GenAI text-generation package, read the way the repack needs it: every
// quantised weight resolved to the initializer that carries it, every weight named as the GGUF tensor
// it will become, and everything the repack cannot express refused BY NAME (engine#3859).
//
// This is the source half of "repack at load, no ONNX Runtime linked". It reads no bytes of a weight:
// it decides *what* the package declares and *where* each weight lives (inline `raw_data`, or a side
// file through `external_data`), so a writer can stream it. The decode is not re-implemented:
// npu/pack_import.h's `decode_matmulnbits` -- the reader `1bit npu-pack` has used on Ryzen AI packs
// since #1503 -- takes exactly the (qweight, scales, zeros, N, K, block) a Weight records, so the
// write slice calls that rather than growing a second unpack.
//
// What the package is (docs/onnx.md, "ORT GenAI packages"): `genai_config.json` names the decoder's
// graph, the graph declares its weights as initializers, and each quantised projection is a
// `MatMulNBits` node whose inputs 1..3 are `qweight`, `scales` and (optionally) `qzeros`. An
// `onnx-community` int4 package is exactly that shape; a Ryzen AI pack is not, and `npu-pack` owns
// those.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace onebit::onnx::genai {

// The two ops that carry a quantised weight in this layout. `MatMulNBits` is a projection;
// `GatherBlockQuantized` is the embedding table, which the same export quantises the same way.
enum class Kind { kMatMulNBits, kGatherBlockQuantized };

// One quantised weight, resolved.
struct Weight {
    std::string node;   // the ONNX node's name; the graph sometimes leaves it out, then "/<op>"
    std::string onnx;   // the initializer that carries the codes
    std::string gguf;   // the tensor the repack writes ("" when the arch's map has no entry: a refusal)
    Kind kind = Kind::kMatMulNBits;
    int64_t bits = 0;   // the node's `bits` attribute
    int64_t block = 0;  // the node's `block_size` attribute, along K
    int64_t N = 0, K = 0;
    // The three initializers, by ONNX name. `zero` is "" when the node has no zeros input, which
    // means an implicit zero point of 2**(bits-1) -- the rule MatMulNBits itself applies.
    std::string code_dtype, scale_dtype, zero_dtype;
    uint64_t code_bytes = 0, scale_bytes = 0, zero_bytes = 0;
    bool external = false;   // the codes are in a side file (`external_data`), not in the .onnx

    // Where the three initializers' bytes are. `p` is set for an initializer whose data is inline;
    // for one that is external, `p` is null and (location, off) name the side file. The mapping the
    // graph was read through stays alive for the process (npu/onnx_graph.h says so), so `p` does not
    // dangle while the Model does.
    struct Slab {
        const uint8_t* p = nullptr;
        std::string location;
        uint64_t off = 0;
        bool inline_data() const { return p != nullptr; }
    };
    Slab code, scales_at, zeros_at;

    // The GGUF type the repack plans for this weight: "Q4_1" for a 4-bit weight (the codes go to
    // Q4_1 exactly, engine#3858's rule), "Q8_0" for an 8-bit one.
    std::string plan_dtype;
    uint64_t plan_bytes = 0;   // what that tensor occupies in the GGUF
};

// A tensor the repack copies unchanged (an f32 norm today): its ONNX name, the GGUF tensor it
// becomes, and its dtype as the graph states it (`FLOAT`).
struct Passed {
    std::string onnx, gguf, dtype;
    std::vector<int64_t> dims;
    uint64_t bytes = 0;
    bool external = false;
    // A plain `MatMul` weight in ORT's graph is stored [K, N] row-major while a ggml tensor is
    // [ne0=K, ne1=N] with N rows of K: `transpose` asks the repack to transpose it, and
    // `row_offset`/`rows` select a slice of the output rows (the fused qkv_proj split into q/k/v).
    // Non-MatMul tensors keep the old byte-for-byte copy path.
    bool transpose = false;
    int64_t K = 0, N = 0;
    int64_t row_offset = 0, rows = 0;
    // The same byte-addressing a Weight carries: inline (`raw`) or a side file, for a package whose
    // weights are `model.onnx.data`.
    struct Slab {
        const uint8_t* p = nullptr;
        std::string location;
        uint64_t off = 0;
        bool inline_data() const { return p != nullptr; }
    };
    Slab raw;
};

struct Model {
    std::string dir, graph;          // the package directory and the decoder graph inside it
    std::string arch, hf_arch;       // "qwen3" and the `architectures[0]` it came from
    std::string model_type;          // genai_config.json's model.type
    int64_t layers = 0, hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, vocab = 0, context = 0;
    int64_t intermediate = 0;        // MLP width, from the first mlp.gate_proj/up_proj weight (higher-precision exports have no config.json)
    // engine#3859: the rotary base, and where it came from. An exported graph carries precomputed
    // `cos_cache`/`sin_cache` (40960 x 64 for the pinned package) that were built with the theta the model
    // was TRAINED with, while the package's config.json can still declare the architecture default -- the
    // pinned one says 10000 and its caches fit 1e6. The cache is the authority (the same rule npu-pack
    // applies to Ryzen AI packs, engine#2561) and `rope_theta_source` says which won.
    double rope_theta = 0.0;
    std::string rope_theta_source;
    uint64_t graph_bytes = 0;        // the model.onnx file itself
    int64_t initializers = 0;        // every initializer the graph declares
    std::vector<Weight> weights;     // quantised weights, graph order
    std::vector<Passed> passed;      // tensors copied unchanged, name order
    std::vector<std::string> ignored;   // initializers nothing needs, each "name (why)"
    std::vector<std::string> refusals;  // what the repack cannot express, each "name: why"
    // The graph's lm_head is a Reshape of the embedding (`/lm_head/Reshape_tied_output`), so the
    // output weight is not a tensor of its own: llama.cpp ties output to token_embd, and the
    // repack writes no output.weight. `tie_source` names the initializer the head reads.
    bool tied_output = false;
    std::string tie_source;
    // Planned output: the tensors the repack would write, and their bytes.
    uint64_t plan_tensors = 0, plan_bytes = 0;
    uint64_t quant_bytes = 0;   // what the quantised weights occupy on disk today
};

// Reads a package. Throws std::runtime_error when the directory is not a GenAI package at all (no
// genai_config.json, no decoder graph, an unparsable graph, an architecture this build has no
// tensor-name map for). A weight it cannot repack is a refusal in `refusals`, never a throw: the
// listing still names every tensor that did resolve.
Model read(const std::string& dir);

// `1bit onnx-info <dir>`; argv[0] is the subcommand. Returns 0 when nothing was refused, 1 when the
// listing carries a refusal (so a script can gate on it), 2 on a usage error.
int run(int argc, char** argv);

}  // namespace onebit::onnx::genai
