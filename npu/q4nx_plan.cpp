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
// engine#3848 item 3, step 3b: the planner, twin of tools/gguf_to_q4nx.py's planned()/grid()/
// blob_shape()/blob_bytes().
#include "q4nx_plan.h"

#include <cstdio>

#include "q4nx_names.h"

namespace q4nx {
namespace {

const char * const kExpertParts[] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};

std::string uint_str(uint64_t v) { return std::to_string(v); }

bool is_expert_part(const std::string & part) {
    for (const char * p : kExpertParts) {
        if (part == p) {
            return true;
        }
    }
    return false;
}

uint64_t prod(const std::vector<uint64_t> & v) {
    uint64_t n = 1;
    for (uint64_t x : v) {
        n *= x;
    }
    return n;
}

std::string join_dimensions(const std::vector<uint64_t> & ne) {
    std::string out;
    for (size_t i = 0; i < ne.size(); ++i) {
        if (i != 0) {
            out += "x";
        }
        out += uint_str(ne[i]);
    }
    return out;
}

// The converter's own message for a dense 3-D weight, which is the shape a conv kernel would have had.
std::string dense_3d_error(const Tensor & t) {
    return t.name + ": 3-D tensor " + join_dimensions(t.ne) +
           " is not a routed expert stack (only ffn_down_exps, ffn_gate_exps, ffn_up_exps are); "
           "a dense 3-D weight cannot be tiled into 32 x 256 chunks";
}

}  // namespace

const char * kind_name(Kind k) {
    switch (k) {
        case Kind::tiles:        return "tiles";
        case Kind::expert_tiles: return "expert-tiles";
        case Kind::bf16:         return "bf16";
    }
    return "?";
}

bool kind_from_name(const std::string & s, Kind & out) {
    if (s == "tiles") {
        out = Kind::tiles;
        return true;
    }
    if (s == "expert-tiles") {
        out = Kind::expert_tiles;
        return true;
    }
    if (s == "bf16") {
        out = Kind::bf16;
        return true;
    }
    return false;
}

// A C1_G16 tensor's F16 companions: `.c1_rows` (the per-row scale) and `.c1_table` (the 256 (d, m)
// pairs). They are read by the packer beside the weight and have no Q4NX name of their own.
bool is_c1_companion(const std::string & name) {
    return (name.size() > 8 && name.compare(name.size() - 8, 8, ".c1_rows") == 0) ||
           (name.size() > 9 && name.compare(name.size() - 9, 9, ".c1_table") == 0);
}

bool is_expert_stack(const Tensor & t) {
    return t.ne.size() == 3 && is_expert_part(part_of(t.name));
}

bool grid(uint64_t rows, uint64_t cols, uint64_t & tile_rows, uint64_t & tile_cols, std::string & err) {
    if (rows % kRows != 0 || cols % kCols != 0) {
        err = uint_str(rows) + " x " + uint_str(cols) + " is not a whole number of 32 x 256 tiles";
        return false;
    }
    tile_rows = rows / kRows;
    tile_cols = cols / kCols;
    return true;
}

bool plan(const std::vector<Tensor> & tensors, std::vector<Planned> & out, std::string & err) {
    out.clear();
    bool has_output = false;
    const Tensor * embedding = nullptr;
    for (const Tensor & t : tensors) {
        if (t.name == "output.weight") {
            has_output = true;
        }
        if (t.name == "token_embd.weight") {
            embedding = &t;
        }
    }

    for (const Tensor & t : tensors) {
        if (is_c1_companion(t.name)) {
            continue;  // read beside its weight by the packer, never a container tensor
        }
        std::string q4nx_name;
        if (!hf_name(t.name, q4nx_name, err)) {
            return false;  // the converter names every tensor before it decides anything about it
        }
        const std::string part = part_of(t.name);
        Kind kind;
        if (t.ne.size() == 1 || t.name == "token_embd.weight" || is_router(part)) {
            // norms, the embedding, and the MoE router: the router runs on the host and its top-k has
            // to be the GGUF's own, so it cannot be a quantised tile.
            kind = Kind::bf16;
        } else if (is_expert_stack(t)) {
            kind = Kind::expert_tiles;
        } else {
            if (t.ne.size() == 3) {
                err = dense_3d_error(t);
                return false;
            }
            kind = Kind::tiles;
        }
        out.push_back({q4nx_name, t.name, kind});
    }

    // A tied embedding carries no output.weight, and the container needs one: lm_head is the same
    // tensor tiled (the Python appends it last, so the order here matters and the golden pins it).
    if (!has_output) {
        if (embedding == nullptr) {
            // The Python reaches `next(...)` and raises StopIteration here -- a crash, not a message.
            // This says what is wrong instead; no real file has neither tensor.
            err = "no output.weight and no token_embd.weight: the container has no output tensor";
            return false;
        }
        std::string q4nx_name;
        if (!hf_name(embedding->name, q4nx_name, err)) {
            return false;
        }
        out.push_back({"lm_head.weight", embedding->name, Kind::tiles});
    }
    return true;
}

bool blob_shape(const Tensor & t, Kind kind, uint64_t chunk, std::vector<uint64_t> & shape, std::string & err) {
    shape.clear();
    if (kind == Kind::bf16) {
        if (t.ne.size() == 2) {
            shape = {t.ne[1], t.ne[0]};  // the converter records bf16 as [ne1, ne0]
        } else {
            shape = {prod(t.ne)};
        }
        return true;
    }
    if (t.ne.size() < 2) {
        err = t.name + ": a tiled tensor needs two dimensions";
        return false;
    }
    const uint64_t k = t.ne[0];  // ne0: the tiled tensor's columns
    uint64_t       n = t.ne[1];  // ne1: its rows, times the expert count for a stack
    if (kind == Kind::expert_tiles) {
        if (t.ne.size() != 3) {
            err = t.name + ": an expert stack needs three dimensions";
            return false;
        }
        n *= t.ne[2];
    }
    uint64_t tile_rows = 0, tile_cols = 0;
    if (!grid(n, k, tile_rows, tile_cols, err)) {
        return false;
    }
    shape = {tile_rows, tile_cols, chunk};
    return true;
}

bool blob_bytes(const Tensor & t, Kind kind, uint64_t chunk, uint64_t & bytes, std::string & err) {
    std::vector<uint64_t> shape;
    if (!blob_shape(t, kind, chunk, shape, err)) {
        return false;
    }
    bytes = prod(shape) * (kind == Kind::bf16 ? 2 : 1);
    return true;
}

}  // namespace q4nx
