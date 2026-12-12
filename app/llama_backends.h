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
// llama_backends.h - the one binary's own backend discovery, shared by every path that starts the fork.
//
// P2 (owner 12-12 07:50): with GGML_BACKEND_DL the binary carries no backend at all, and llama.cpp's loader has no
// "hrx" in its name list, so OUR module is only reachable through GGML_BACKEND_PATH -- a silent CPU run if it is
// unset (measured 12-12: 29 of 29 layers on CPU, every endpoint still green). `1bit llama-serve` finds it beside the
// executable; `1bit llama-probe` did not, and printed a device roster with no HRX0 in it, which is exactly the kind
// of half-applied fix this header exists to prevent. Call it AFTER llama_backend_init(): that function calls
// ggml_backend_load_all() only when no backend is registered, so registering ours first would suppress the CPU one.
#ifndef ONEBIT_LLAMA_BACKENDS_H
#define ONEBIT_LLAMA_BACKENDS_H

#include <string>

namespace onebit {

// Registers libggml-hrx.so (and any other out-of-tree module) when the build is a dynamic-backend build and the
// module is not already registered. No-op otherwise, so every caller can call it unconditionally.
void onebit_llama_load_out_of_tree_backends();

// P3 (#4375, on #4367's fact): a FILE beside the binary is not a registered DEVICE. `ggml_vulkan_module_present()` in
// serve answers "is there something to load"; the roster answers "did it load", which is the difference #4369 had to
// spell for HRX ("say 'there but did not load' when the module is present, instead of 'missing'"). Both idempotent.
void onebit_llama_backends_ready();                // llama_backend_init() + the module beside the binary
bool onebit_llama_has_device(const char * needle); // roster name or description contains `needle` ("Vulkan", "HRX")
// The roster's own name for that device ("Vulkan0"), empty when nothing matches. llama-server takes THIS name on
// --device; the route's word for it ("vulkan") is not a device name and would be refused by the child.
std::string onebit_llama_device_name(const char * needle);

}  // namespace onebit

#endif  // ONEBIT_LLAMA_BACKENDS_H
