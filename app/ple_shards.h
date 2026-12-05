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

// The PLE ("engram") table a Qwen4-class model needs but does not carry (engine#3852, part of the
// catalog gap #3847): publishers ship it as its own GGUF -- PaoAI `*-PLE-Q8_0.gguf`, strata-engine
// `*-PLE-Q4.gguf`, unsloth `engram/*.gguf_file` -- and llama-server loads it with `--ple FILE`, an
// alias of `--shard` for "extra GGUF shards for the model, comma separated" (common/arg.cpp). This
// works out which files a serve hands over: what the caller named, or one sibling it found, and
// nothing when neither applies.
#pragma once

#include <string>
#include <vector>

namespace onebit {

// Splits one --ple/--shard value on commas, dropping empties and trimming nothing else (llama-server
// treats the value verbatim, paths may live on different drives).
void ple_split(const std::string& value, std::vector<std::string>& out);

struct PleShardPlan {
    std::vector<std::string> attach;  // the extra GGUF files, in order
    std::string note;                 // one line for stderr: which file was attached, and why; "" when none
    // The argv tail for llama-server: {"--ple", <csv>} or empty. One argument, not one per file: the
    // child takes the list itself and repeated flags are the same as one (common/arg.cpp).
    std::vector<std::string> argv() const;
};

// `requested` is every --ple/--shard value the caller gave. When it is empty and `needs_table`, one
// sibling of `model` is looked for in `dir`: `*-PLE-*.gguf`, or `engram/*.gguf` beneath it. The flag is
// app/gguf_meta.h's gguf_needs_ple_table, read once from -m's metadata: a model that needs no table costs
// no directory scan, and a neighbour -- a vision projector, another quant -- can never be attached to it. Two
// candidates that cannot be told apart throw (guessing the quantisation is how a serve would load the
// wrong table and look correct); a requested path that does not exist throws by name.
PleShardPlan ple_plan(const std::string& model, const std::vector<std::string>& requested, const std::string& dir,
                      bool needs_table);

}  // namespace onebit
