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

// EXL3 S4 loader: read an EXL3 checkpoint directory's config + safetensors tables and map its tensors to explicit
// engine graph slots, with no kernels and no weight decode.  The format rules are the public MIT ExLlamaV3 layout
// (NOTICE, "EXL3 quantised models"); the inventory validation mirrors tools/exl3_inventory.py and the oracle
// (tools/exl3_oracle.py) is the test decoder.  The route is behind the default-off --exl3 / ONEBIT_EXL3=1 flag.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace onebit::exl3 {

struct Part {
    std::string tensor;                 // full HF tensor name in the shard
    std::string file;                   // shard file name beside the model directory
    std::string dtype;                  // safetensors dtype string
    std::vector<uint64_t> shape;
    uint64_t offset = 0;                // absolute byte offset in the shard file
    uint64_t bytes = 0;
};

struct Linear {
    std::string key;                    // HF base key, without .trellis/.suh/...
    std::string slot;                   // mapped graph slot
    std::string codebook;               // "3inst", "mcg" or "mul1"
    std::string scale_format;           // "suh+svh" (fp16) or "su+sv" (legacy int16 sign bits)
    double K = 0.0;                     // bits per weight from trellis.shape[2] / 16
    bool half = false;
    uint64_t tiles_in = 0;
    uint64_t tiles_out = 0;
    uint64_t in_features = 0;
    uint64_t out_features = 0;
    Part trellis;
    Part suh, svh, su, sv, mcg, mul1, bias;
    bool has_suh = false, has_svh = false, has_su = false, has_sv = false;
    bool has_mcg = false, has_mul1 = false, has_bias = false;
};

struct Tensor {
    std::string key;                    // full HF tensor name
    std::string slot;                   // mapped graph slot
    std::string feature;                // optional feature tag from the map (vision / mtp)
    Part part;
};

struct Plan {
    std::string path;
    std::string hf_class;
    std::string model_type;
    std::string graph;
    std::string config_sha256;
    std::string index_sha256;
    std::string content_sha256;         // canonical metadata digest (config + index/header + every tensor entry)
    std::vector<std::string> shards;
    uint64_t shard_bytes = 0;
    uint64_t payload_bytes = 0;
    std::map<std::string, std::string> geometry;
    std::vector<Linear> linears;
    std::vector<Tensor> tensors;        // non-EXL3 tensors, mapped
    std::vector<std::string> features;  // feature tags seen
    std::vector<std::string> unsupported_features;  // seen features listed as refused in the graph map
    std::vector<std::string> notes;
};

// True when `path` is a directory whose config.json (or quantization_config.json) positively names EXL3.
// A plain HF safetensors checkpoint returns false and keeps its existing route.
bool is_exl3_dir(const std::string& path);

// Default-off route gate: --exl3 or ONEBIT_EXL3=1 (0/empty = off).
bool enabled(bool flag);
bool enabled();

// Parse config.json + the safetensors index/headers, validate the EXL3 inventory, map every tensor through the
// explicit config/exl3-graphs.json table, and return the plan.  Throws std::runtime_error with an "EXL3: ..." reason
// for an unmapped class/tensor, missing geometry/tokenizer files, malformed shards/trellis, or bad scales.
// CPU only: reads headers and config; no tensor payload is decoded and no device is opened.
Plan prepare(const std::string& path);

// A one-line human summary for serve/logs, and the full plan as JSON for tests/diagnostics.
std::string summary(const Plan& plan);
std::string plan_json(const Plan& plan);

}  // namespace onebit::exl3
