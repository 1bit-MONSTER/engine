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
// llama_backends.cpp - see llama_backends.h for why this exists and why the call order matters.

#include "llama_backends.h"

#include "ggml-backend.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#endif

namespace onebit {

#if defined(ONEBIT_LLAMA_HRX_DL)

// engine#3848 / P2: the HRX backend is OUR out-of-tree module, and llama.cpp's loader only knows the upstream
// backend names (`ggml_backend_load_all()` walks a fixed list: blas, zendnn, cann, cuda, hip, metal, rpc, sycl,
// vulkan, virtgpu, opencl, hexagon, musa, openvino, cpu), so `libggml-hrx.so` is found only through
// `GGML_BACKEND_PATH`. Measured 12-12: with the module copied beside the binary and the variable unset, all 29
// layers came up on CPU and every endpoint still answered -- the ticket passed and the device was never used.
//
// So the binary looks for its own module, relative to itself, which is what makes "every layout" work: the build
// tree (`build/1bit` + `build/libggml-hrx.so`), an install (`bin/` + `bin/`), an appliance image, and a copy of
// both into a temp dir. An explicit path still wins if someone asks for one.
//
// ORDER MATTERS: this runs AFTER llama_backend_init(), because that calls `ggml_backend_load_all()` only when no
// backend is registered at all -- loading one module first would suppress the CPU backend and turn a DL build into
// "no backends are loaded".
std::string exe_dir() {
#if defined(_WIN32)
    // engine#3883 Windows: no /proc; the module beside 1bit.exe is found from GetModuleFileNameW
    wchar_t wbuf[32768];
    const DWORD wn = ::GetModuleFileNameW(nullptr, wbuf, DWORD(sizeof(wbuf) / sizeof(wbuf[0])));
    if (wn == 0 || wn >= sizeof(wbuf) / sizeof(wbuf[0])) return std::string();
    return std::filesystem::path(std::wstring(wbuf, wn)).parent_path().string();
#else
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return std::string();
    buf[n] = '\0';
    std::string p(buf);
    const size_t slash = p.rfind('/');
    return slash == std::string::npos ? std::string() : p.substr(0, slash);
#endif
}

bool backend_registered(const char * needle) {
    for (size_t i = 0; i < ggml_backend_reg_count(); i++) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(i);
        const char * nm = reg ? ggml_backend_reg_name(reg) : nullptr;
        if (nm != nullptr && std::strstr(nm, needle) != nullptr) return true;
    }
    return false;
}

void onebit_llama_load_out_of_tree_backends() {
    if (backend_registered("HRX")) return;  // GGML_BACKEND_PATH or an earlier open already did it
    const std::string dir = exe_dir();
    const char * dirs[] = {".", "../lib", "lib"};
    std::vector<std::string> cands;
    if (const char * explicit_path = std::getenv("ONEBIT_HRX_BACKEND")) cands.emplace_back(explicit_path);
    for (const char * d : dirs) {
        if (dir.empty()) continue;
        cands.push_back(dir + "/" + d + "/libggml-hrx.so");
    }
    // "Not there" and "there but unusable" are different problems with different fixes, and reporting the second as
    // the first sends an operator looking for a file that is already in place (review, 12-13). A wrong pin, an ABI
    // mismatch or a truncated copy all land here, and the dlopen failure behind them is the only clue there is.
    std::string present_but_failed;
    for (const std::string & c : cands) {
        if (::access(c.c_str(), R_OK) != 0) continue;
        if (ggml_backend_load(c.c_str()) != nullptr) {
            std::fprintf(stderr, "1bit: loaded the HRX backend module from %s\n", c.c_str());
            return;
        }
        if (present_but_failed.empty()) present_but_failed = c;
    }
    // Not fatal either way: a CPU-only box has no module and must keep working. The model line records where the
    // layers landed, which is the check that catches a silent CPU run.
    if (!present_but_failed.empty()) {
        std::fprintf(stderr,
                     "1bit: %s is there but did not load (wrong pin, ABI mismatch or a truncated copy -- the dlopen "
                     "error above says which); HRX stays unloaded, so the layers will land on the CPU\n",
                     present_but_failed.c_str());
        return;
    }
    std::fprintf(stderr, "1bit: no libggml-hrx.so beside %s (HRX stays unloaded; "
                         "set ONEBIT_HRX_BACKEND to point at one)\n",
                 dir.empty() ? "the binary" : dir.c_str());
}

#else
void onebit_llama_load_out_of_tree_backends() {}
#endif

// P3 (#4375 review, 18:09): these two live OUTSIDE the ONEBIT_LLAMA_HRX_DL guard on purpose. They touch no llama
// symbol -- they open an ELF, check it, and ask the module for its devices -- and serve.cpp calls them in every
// build, so keeping them inside the guard linked only with the option ON (main's default) and broke OFF, which is
// the configuration the option exists to offer.
// onebit_llama_module_sane lives in app/module_file.cpp -- it reads a file header and needs nothing from
// llama, so it compiles on its own (a test can feed it a Mach-O fixture without a Mac) (#4497 review).
// Its refusals moved with it: "cannot be opened", "is not an ELF file", "is truncated", "is not an ELF or
// Mach-O file" -- nothing was dropped here.

std::string onebit_llama_module_device(const std::string & path, const char * needle, std::string * description) {
    if (needle == nullptr || *needle == '\0') return {};
    if (!onebit_llama_module_sane(path)) return {};
    // engine#3883 (P4 on hardware, 12-29): opening one module into an EMPTY registry makes llama_backend_init()
    // skip ggml_backend_load_all() later, so a GGML_BACKEND_DL build serves with no CPU backend ("make_cpu_buft_list:
    // no CPU backend found"). Populate the registry the way llama.cpp would first, then ask it; open the file only
    // when the loader did not already register a backend with this device.
    if (ggml_backend_reg_count() == 0) ggml_backend_load_all();
    ggml_backend_reg_t reg = nullptr;
    for (size_t r = 0; r < ggml_backend_reg_count() && reg == nullptr; r++) {
        ggml_backend_reg_t cand = ggml_backend_reg_get(r);
        for (size_t i = 0; cand != nullptr && i < ggml_backend_reg_dev_count(cand); i++) {
            ggml_backend_dev_t d = ggml_backend_reg_dev_get(cand, i);
            const char * nm = d ? ggml_backend_dev_name(d) : nullptr;
            const char * de = d ? ggml_backend_dev_description(d) : nullptr;
            if ((nm != nullptr && std::strstr(nm, needle) != nullptr) ||
                (de != nullptr && std::strstr(de, needle) != nullptr)) { reg = cand; break; }
        }
    }
    if (reg == nullptr) reg = ggml_backend_load(path.c_str());
    if (reg == nullptr) return {};
    std::string found;
    for (size_t i = 0; i < ggml_backend_reg_dev_count(reg) && found.empty(); i++) {
        ggml_backend_dev_t d = ggml_backend_reg_dev_get(reg, i);
        if (d == nullptr) continue;
        const char * nm = ggml_backend_dev_name(d);
        const char * de = ggml_backend_dev_description(d);
        if ((nm != nullptr && std::strstr(nm, needle) != nullptr) ||
            (de != nullptr && std::strstr(de, needle) != nullptr)) {
            found = nm != nullptr ? nm : "";
            if (description != nullptr) *description = de != nullptr ? de : "";
        }
    }
    return found;
}

DeviceMemory onebit_llama_module_memory(const std::string & path, const char * needle) {
    DeviceMemory out;
    if (needle == nullptr || *needle == '\0' || !onebit_llama_module_sane(path)) return out;
    if (ggml_backend_reg_count() == 0) ggml_backend_load_all();
    auto scan = [&](ggml_backend_reg_t reg) -> bool {
        if (reg == nullptr) return false;
        for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
            ggml_backend_dev_t d = ggml_backend_reg_dev_get(reg, i);
            if (d == nullptr) continue;
            const char * nm = ggml_backend_dev_name(d);
            const char * de = ggml_backend_dev_description(d);
            if ((nm == nullptr || std::strstr(nm, needle) == nullptr) &&
                (de == nullptr || std::strstr(de, needle) == nullptr)) continue;
            size_t f = 0, t = 0;
            ggml_backend_dev_memory(d, &f, &t);
            if (t == 0) continue;
            out.ok = true;
            out.total_bytes = uint64_t(t);
            out.free_bytes = uint64_t(f) <= uint64_t(t) ? uint64_t(f) : uint64_t(t);
            return true;
        }
        return false;
    };
    for (size_t r = 0; r < ggml_backend_reg_count(); ++r)
        if (scan(ggml_backend_reg_get(r))) return out;
    if (scan(ggml_backend_load(path.c_str()))) return out;
    return out;
}

void onebit_llama_backends_ready() {
    llama_backend_init();  // idempotent in llama.cpp; a module can only be open once there is a registry
    onebit_llama_load_out_of_tree_backends();
}

std::string onebit_llama_device_name(const char * needle) {
    if (needle == nullptr || *needle == '\0') return {};
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (d == nullptr) continue;
        const char * nm = ggml_backend_dev_name(d);
        const char * de = ggml_backend_dev_description(d);
        if ((nm != nullptr && std::strstr(nm, needle) != nullptr) ||
            (de != nullptr && std::strstr(de, needle) != nullptr)) return nm != nullptr ? nm : std::string();
    }
    return {};
}

bool onebit_llama_has_device(const char * needle) {
    return !onebit_llama_device_name(needle).empty();
}

}  // namespace onebit
