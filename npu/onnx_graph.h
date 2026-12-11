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
// onnx_graph.h -- a *reader* of an ONNX graph, as opposed to the census walk in npu/pack_import.cpp, which keeps only
// the MatMul-family nodes because that is all a quantised LLM pack needs. An audio pack (the Whisper encoder) is a plain
// f32 graph: 32 transformer blocks of Conv/MatMul/Add/LayerNormalization/Gelu/Softmax/Transpose/Mul, and to execute it the
// engine needs every node in order, with its inputs, outputs and integer attributes, and the set of initializer names.
//
// Nothing here executes anything. It exists so the executor's ordering assumption -- "a node's inputs are graph inputs,
// initializers, or outputs of an earlier node" -- is a *checked* fact about a real pack rather than a hope, and so a pack
// that breaks it is refused by name.

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace onebit::npu::pack_import {

struct OnnxNodeInfo {
    std::string op;
    std::string name;
    std::vector<std::string> ins;
    std::vector<std::string> outs;
    std::map<std::string, int64_t> attrs;   // integer attributes only (axis, perm as a list is not an int attr)
    std::map<std::string, std::vector<int64_t>> attrs_list;   // `perm`, `pads`, `strides`, `dilations`
    std::map<std::string, float> attrs_float;                 // `alpha`, `epsilon` (as stored)
    // engine#3864: TENSOR attributes, which two ops carry instead of a scalar -- `Constant`'s value and
    // `ConstantOfShape`'s fill, i.e. whisper's -FLT_MAX mask. `raw` points into the same mapping an initializer's
    // does (the attribute is part of the protobuf), so no storage has to be owned here. Declared inline because
    // OnnxInit comes after this struct.
    struct TensorAttr {
        int dtype = 0;                  // TensorProto.DataType
        std::vector<int64_t> dims;
        const uint8_t* raw = nullptr;
        size_t raw_len = 0;
    };
    std::map<std::string, TensorAttr> attrs_tensor;
};

// One initializer: its shape, dtype and where its bytes are (inline `raw_data`, or a side file via external_data).
struct OnnxInit {
    std::string name;
    int dtype = 0;                     // TensorProto.DataType: 1 = FLOAT, 7 = INT64, 10 = FLOAT16, ...
    std::vector<int64_t> dims;
    const uint8_t* raw = nullptr;      // valid only while the mapped file is open; the caller copies what it needs
    size_t raw_len = 0;
    std::string location;              // external_data side file, relative to the graph's directory
    uint64_t offset = 0;
    uint64_t length = 0;
};

struct OnnxGraphInfo {
    std::string dir;                   // directory of the .onnx file, for resolving external_data
    std::vector<OnnxInit> init_tensors;
    std::vector<std::string> inputs;    // graph inputs, in declaration order
    // The declared shape of each input, parallel to `inputs`. A decoder's token window lives here (whisper-small exports 128,
    // large-v3 exports 448), and a reader that assumes one of them builds a mask the other cannot broadcast against.
    std::vector<std::vector<int64_t>> input_dims;
    std::vector<std::string> outputs;   // graph outputs
    std::vector<std::vector<int64_t>> output_dims;   // parallel to `outputs`; a decoder's vocabulary is the last of these
    // engine#3865: the FILE's order, unless the reader was asked to sort (`parse_onnx_graph(..., sort_nodes)`), in which
    // case it is topological. ONNX does NOT guarantee `graph.node` is sorted -- a sorted file is a property of the
    // exporter, and `amd/sesr` is a real graph that is not. A consumer that resolves inputs as it walks this vector
    // assumes topological order, so it must either ask for `sort_nodes` or handle the file order it is given.
    std::vector<OnnxNodeInfo> nodes;
    std::vector<std::string> initializers;   // weight/bias names
    std::vector<std::string> external;       // initializers whose data is in a side file (location set)
};

// Throws std::runtime_error with the path and the protobuf complaint on a malformed file.
// engine#3864 review (on the shared reader): folding `Constant` nodes into initializers changes what EVERY
// consumer of this function sees -- npu-pack, `1bit onnx-info`, the OGA importer -- and the RAI genre carries them
// (a 1.9 pack's model.onnx is 4 nodes, one of them a Constant). So it is opt-in: the audio executor asks for it,
// and a consumer that predates it keeps exactly the graph the file wrote.
// `sort_nodes` is OPT-IN and off by default, the same way `fold_constants` is: ONNX does not promise `graph.node`
// to be topologically sorted, so a reader has to be able to order one (engine#3865), but the audio executor's step
// cache depends on the file's own order today -- turning the sort on for it changed which tensor it replayed at
// step 2 and broke a route that worked, measured, not guessed. A new consumer asks for the sort; nobody is moved.
OnnxGraphInfo parse_onnx_graph(const std::string& path, bool fold_constants = false, bool sort_nodes = false);

}  // namespace onebit::npu::pack_import
