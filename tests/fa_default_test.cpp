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

// default_flash_attn (app/fa_default.h): the -fa value serve adds when the user gave none (engine#3709, #3804 review).

#include "fa_default.h"
#include <cstdio>
#include <string>

static int failures = 0;
static void expect(const char * what, const std::string & got, const std::string & want) {
    if (got != want) { ++failures; std::printf("FAIL %s: got [%s], want [%s]\n", what, got.c_str(), want.c_str()); }
    else std::printf("PASS %s\n", what);
}

int main() {
    // Inkling-2 has no FLASH_ATTN_EXT node, so llama-server's -fa auto resolves to on and builds the worse graph
    expect("inkling2 -> off", onebit::default_flash_attn("inkling2"), "off");
    expect("inkling2_loop -> off", onebit::default_flash_attn("inkling2_loop"), "off");
    // everything else keeps llama-server's own default
    expect("qwen3 -> llama-server default", onebit::default_flash_attn("qwen3"), "");
    expect("qwen35moe -> llama-server default", onebit::default_flash_attn("qwen35moe"), "");
    expect("unknown -> llama-server default", onebit::default_flash_attn(""), "");
    expect("prefix is not a match", onebit::default_flash_attn("inkling"), "");
    // engine#4644: Nemotron-H/MoE: the FA node is unsupported on HRX and llama.cpp resolves -fa auto to off
    expect("nemotron_h -> off", onebit::default_flash_attn("nemotron_h"), "off");
    expect("nemotron_h_moe -> off", onebit::default_flash_attn("nemotron_h_moe"), "off");
    expect("nemotron prefix is not a match", onebit::default_flash_attn("nemotron"), "");
    return failures == 0 ? 0 : 1;
}
