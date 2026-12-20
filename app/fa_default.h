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
#pragma once

// fa_default.h -- the flash-attention setting serve passes to llama-server when the user gave none (engine#3709,
// review of #3804).
//
// llama-server's own default is -fa auto, and auto resolves through a probe that turns flash attention off only when
// a FLASH_ATTN_EXT node lands off its layer's device (llama-context.cpp, llm_fused_op_flash_attn_probe). An
// architecture whose graph has NO FLASH_ATTN_EXT node gives the probe nothing to reject, so auto resolves to ON, and
// that graph is not the one -fa off builds. Inkling-2 is such an architecture: its attention adds a per-head kq_b
// bias, so llama.cpp never builds an FA node for it, and "on" builds the non-FA path with an f16 mask (the HRX sink
// softmax takes f32) and a transposed-V CONT. Measured at llama.cpp 2eaf63b48 under GGML_HRX_STRICT=1, decode:
// -fa 0 leaves 242 of 12370 nodes off HRX, -fa 1 leaves 338 (+ SOFT_MAX x 48, CONT x 48).
//
// For these architectures serve passes -fa off itself. A value the user gave always wins.

#include <string>

namespace onebit {

// the -fa value serve adds for this GGUF architecture when the user gave none, or "" for llama-server's own default
inline std::string default_flash_attn(const std::string & arch) {
    if (arch == "inkling2" || arch == "inkling2_loop") return "off";
    // engine#4644: Nemotron-H and its MoE variant have FLASH_ATTN nodes, but HRX does not support them and llama.cpp
    // resolves -fa auto to off at graph build ("resolve_fused_ops: Flash Attention not supported, set to disabled");
    // the graph actually built is the non-FA one (scores materialised, app/mem_admit.h). Pass off explicitly so the
    // estimate prices that graph and default_ctx caps the model's huge own context.
    if (arch == "nemotron_h" || arch == "nemotron_h_moe") return "off";
    return "";
}

}  // namespace onebit
