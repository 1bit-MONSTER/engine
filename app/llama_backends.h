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

#include <cstdint>
#include <string>

namespace onebit {

// Registers libggml-hrx.so (and any other out-of-tree module) when the build is a dynamic-backend build and the
// module is not already registered. No-op otherwise, so every caller can call it unconditionally.
void onebit_llama_load_out_of_tree_backends();

// P3 (#4375): a FILE beside the binary is not a registered DEVICE. `ggml_vulkan_module_present()` answers "is there
// something to load"; the roster answers "did it load" -- the difference #4369 had to spell for HRX ("there but did
// not load" instead of "missing"). Both idempotent.
void onebit_llama_backends_ready();                // llama_backend_init() + the module beside the binary
bool onebit_llama_has_device(const char * needle); // roster name or description contains `needle` ("Vulkan", "HRX")
// The roster's own name for that device ("Vulkan0"), empty when nothing matches. llama-server takes THIS name on
// --device; the route's word for it ("vulkan") is not a device name and the child would refuse it.
std::string onebit_llama_device_name(const char * needle);

// P3 (#4375 review, 12-17). Two things a route fact must not do: die on a module it is only ASKING about, and pay a
// full backend init to answer. Mapping a truncated file faults in the loader (SIGBUS, measured rc 135 on a 4 KiB
// copy), so the file is checked first -- magic, and that the section headers the loader walks are inside the file.
// `onebit_llama_module_device` loads ONLY the named module and asks IT for devices: no llama_backend_init, so an
// HRX build does not open libggml-hrx.so just to decide where a request would go.
bool onebit_llama_module_sane(const std::string & path, std::string * why = nullptr);
// The path gate onebit_llama_module_sane() applies before opening: absolute as written, no "..", canonical to an
// existing regular file named like a backend module (lib*.so, lib*.so.<version>, lib*.dylib, ggml-*.dll).
// Returns the canonical path, or "" with *why set when refused (CodeQL cpp/path-injection, alert #214).
std::string onebit_llama_module_path(const std::string & path, std::string * why = nullptr);
// `description`, when given, receives the matched device's own description ("Intel(R) Arc(tm) B580 Graphics (BMG
// G21)"): the route facts need the VENDOR of a Vulkan device, not just that one registered (engine#4980).
std::string onebit_llama_module_device(const std::string & path, const char * needle,
                                       std::string * description = nullptr);  // "" = not registered
struct DeviceMemory {
    bool ok = false;
    uint64_t free_bytes = 0, total_bytes = 0;
};
// Free/total memory of the registered device matching `needle` ("Vulkan", "CUDA"), from the backend's own
// ggml_backend_dev_memory. Used to size the default context of the Vulkan/CUDA arms against the card when
// the host has no amdgpu GTT pool (engine#4980 follow-up).
DeviceMemory onebit_llama_module_memory(const std::string & path, const char * needle);

}  // namespace onebit

#endif  // ONEBIT_LLAMA_BACKENDS_H
