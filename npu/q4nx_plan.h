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
// engine#3848 item 3, step 3b: the planner -- what goes into a Q4NX container, at what size.
//
// `tools/gguf_to_q4nx.py` decides three things per tensor before a single weight is encoded:
//   * which tensors stay bf16 (norms, the token embedding, and the MoE router, which runs on the
//     host and whose top-k must be the GGUF's own);
//   * which are routed expert stacks, whose tile grid is the expert count times the per-expert grid;
//   * the recorded blob shape for the rest -- 32 x 256 tiles, so a shape that is not a whole number
//     of tiles is refused at plan time rather than written as a container nobody can load.
// That decision is the difference between a container the NPU runtime accepts and one it rejects at
// load with a shape error, which is why the C++ twin is gated on the Python's own answers and not on
// arithmetic that "obviously" matches.
//
// Shapes here are the GGUF's own order -- `ne` as the header stores it, ne0 first (ne0 = columns, the
// GGML convention), which is also what gguf-py's `t.shape` is: measured on Qwen3-0.6B's own header,
// `token_embd.weight` is (1024, 151936), `blk.0.attn_q.weight` (1024, 2048) and `blk.0.ffn_down.weight`
// (3072, 1024), i.e. ne0 first and not reversed. Do not "fix" this from the gguf_reader source.
//
// What the converter records is NOT that shape: a tiled tensor records [tile_rows, tile_cols, chunk]
// with tile_rows = ne1/32 and tile_cols = ne0/256 (attn_q above -> [64, 4, 5120]), and a bf16 tensor
// records [ne1, ne0] (token_embd -> [151936, 1024]). Rows and columns are swapped on purpose there, so
// the golden pins the recorded shape rather than anyone's reading of it.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace q4nx {

// The tile geometry the container is built on (tools/q4nx_pack.py: ROWS, COLS, TILE, Q8).
constexpr uint64_t kRows  = 32;
constexpr uint64_t kCols  = 256;
constexpr uint64_t kTile  = 5120;  // a q4_1 tile: 32 x 256 nibbles + one bf16 scale + one bf16 zero
constexpr uint64_t kChunkQ8 = 8704;  // a Q8 tile: 256 bf16 scales (512 B) + 32 x 256 int8 codes

enum class Kind { tiles, expert_tiles, bf16 };

const char * kind_name(Kind k);  // "tiles" / "expert-tiles" / "bf16", the converter's own spelling
bool kind_from_name(const std::string & s, Kind & out);

// A GGUF tensor as the planner needs it: its name and its dimensions, ne0 first.
struct Tensor {
    std::string           name;
    std::vector<uint64_t> ne;
};

struct Planned {
    std::string q4nx_name;
    std::string gguf_name;
    Kind        kind;
};

// A 3-D tensor whose part is one of ffn_{gate,up,down}_exps: [ne0, ne1, ne2] with one grid per expert.
bool is_expert_stack(const Tensor & t);

// A C1_G16 weight's F16 companions (`.c1_rows`, `.c1_table`): read beside the weight by the packer,
// never planned as a container tensor.
bool is_c1_companion(const std::string & name);

// The whole container's tensor list, in the converter's order:
//   * every tensor in `tensors`, named through q4nx::hf_name(), which is a refusal when a name has no
//     Q4NX spelling;
//   * plus `lm_head.weight` from the token embedding when the file carries no `output.weight` (a tied
//     embedding: the container always needs an output tensor).
// Returns false with the converter's own message for a name it cannot place, a dense 3-D weight, ...
bool plan(const std::vector<Tensor> & tensors, std::vector<Planned> & out, std::string & err);

// The tile grid for a rows x cols tensor, or false with the converter's message when it is not a whole
// number of 32 x 256 tiles.
bool grid(uint64_t rows, uint64_t cols, uint64_t & tile_rows, uint64_t & tile_cols, std::string & err);

// The shape the container records for this tensor's data, and the byte count that follows from it: a
// bf16 tensor records [ne0, ne1] (or [count] when it is 1-D) and is 2 bytes per element, a tiled one
// records [tile_rows, tile_cols, chunk] and is 1 byte per element of that shape.
bool blob_shape(const Tensor & t, Kind kind, uint64_t chunk, std::vector<uint64_t> & shape, std::string & err);
bool blob_bytes(const Tensor & t, Kind kind, uint64_t chunk, uint64_t & bytes, std::string & err);

}  // namespace q4nx
