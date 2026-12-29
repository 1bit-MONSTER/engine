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
// module_file.cpp -- the cheap "is this file worth handing to ggml's loader?" check.
//
// It used to know only ELF (#4375: a truncated module SIGBUSed the loader, measured rc 135, so the file is
// checked before it is mapped). That made every macOS build answer available.metal=false: the module beside
// the binary is a Mach-O libggml-metal.dylib, refused here as "is not an ELF file" before ggml could ever see
// it (#4497 review). Mach-O and the fat (universal) container are recognised now, with the same truncation
// contract as ELF.

#include "llama_backends.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

namespace onebit {

namespace {

unsigned int le32(const unsigned char * p) {
    return (unsigned int) p[0] | ((unsigned int) p[1] << 8) | ((unsigned int) p[2] << 16) |
           ((unsigned int) p[3] << 24);
}

unsigned int be32(const unsigned char * p) {
    return ((unsigned int) p[0] << 24) | ((unsigned int) p[1] << 16) | ((unsigned int) p[2] << 8) |
           (unsigned int) p[3];
}

// MH_MAGIC / MH_MAGIC_64 and the fat container, each in either byte order (a big-endian file read as
// little-endian yields the byte-swapped constant, and the check is the same for both).
bool macho_magic(unsigned int m) {
    return m == 0xfeedfaceu || m == 0xcefaedfeu ||   // 32-bit
           m == 0xfeedfacfu || m == 0xcffaedfeu ||   // 64-bit
           m == 0xcafebabeu || m == 0xbebafecau ||   // FAT_MAGIC
           m == 0xcafebabfu || m == 0xbfbafecau;     // FAT_MAGIC_64
}

}  // namespace

// The path gate before the fopen below (CodeQL cpp/path-injection, alert #214): the same shape user_libhsa()
// (app/serve.cpp, engine#3314) applies to IREE_HAL_AMDGPU_LIBHSA_PATH. The environment can name a backend module
// (GGML_BACKEND_PATH; ONEBIT_HRX_BACKEND feeds ggml_backend_load directly, app/llama_backends.cpp:71), so a path
// is accepted only when it is
//   * absolute as written, with no ".." component;
//   * canonical (symlinks resolved) to an existing regular file;
//   * named like a module the loader would accept: lib*.so, lib*.so.<version>, lib*.dylib, or ggml-*.dll.
// Anything else is refused with the reason and never opened. No network-reachable code sets either variable:
// both are read from the process environment only (app/serve.cpp:1761/1785/1826, app/llama_backends.cpp:71).
std::string onebit_llama_module_path(const std::string & path, std::string * why) {
    namespace fs = std::filesystem;
    const auto refuse = [why](const char * reason) -> std::string {
        if (why) *why = reason;
        return {};
    };
    if (path.empty()) return refuse("has no path");
    const fs::path given = fs::path(path).lexically_normal();
    if (!given.is_absolute() || !fs::path(path).is_absolute())
        return refuse("is not an absolute path to a shared object (lib*.so)");
    for (const auto & part : fs::path(path))
        if (part == "..") return refuse("has a '..' component, so it does not name one file");
    std::error_code ec;
    const fs::path real = fs::canonical(given, ec);
    if (ec) return refuse("does not resolve to an existing file");
    if (!fs::is_regular_file(real, ec) || ec) return refuse("is not a regular file");
    const std::string name = real.filename().string();
    const auto ends = [&name](const char * suffix) {
        const size_t n = std::strlen(suffix);
        return name.size() > n && name.compare(name.size() - n, n, suffix) == 0;
    };
    const bool named = (name.rfind("lib", 0) == 0 || name.rfind("ggml-", 0) == 0) &&
                       (ends(".so") || ends(".dylib") || ends(".dll") || name.find(".so.") != std::string::npos);
    if (!named) return refuse("is not named like a backend module (lib*.so, lib*.so.<version> or lib*.dylib)");
    return real.string();
}

bool onebit_llama_module_sane(const std::string & path, std::string * why) {
    const std::string real_path = onebit_llama_module_path(path, why);
    if (real_path.empty()) return false;
    std::FILE * f = std::fopen(real_path.c_str(), "rb");
    if (f == nullptr) { if (why) *why = "cannot be opened"; return false; }
    unsigned char eh[64];
    std::memset(eh, 0, sizeof(eh));
    const size_t got = std::fread(eh, 1, sizeof(eh), f);
    long size = -1;
    if (std::fseek(f, 0, SEEK_END) == 0) size = std::ftell(f);
    std::fclose(f);
    if (got < 4) {
        if (why) *why = "is too short to be a module (under 4 bytes)";
        return false;
    }

    const unsigned int magic = le32(eh);

    if (eh[0] == 0x7f && eh[1] == 'E' && eh[2] == 'L' && eh[3] == 'F') {
        if (got < sizeof(eh)) {
            if (why) *why = "is not an ELF file";
            return false;
        }
        const bool is64 = eh[4] == 2;
        unsigned long long off = 0, ent = 0, num = 0;
        if (is64) {
            std::memcpy(&off, eh + 40, 8); std::memcpy(&ent, eh + 58, 2); std::memcpy(&num, eh + 60, 2);
        } else {
            unsigned int o32 = 0; std::memcpy(&o32, eh + 32, 4); off = o32;
            unsigned short a = 0, b = 0; std::memcpy(&a, eh + 46, 2); std::memcpy(&b, eh + 48, 2); ent = a; num = b;
        }
        if (num == 0 || ent == 0) return true;  // no section table to fault on; the loader decides
        const unsigned long long need = off + num * ent;
        if (size >= 0 && (unsigned long long) size < need) {
            if (why) *why = "is truncated (" + std::to_string((long long) size) + " bytes, its section table ends at " +
                             std::to_string((long long) need) + ")";
            return false;
        }
        return true;
    }

    if (macho_magic(magic)) {
        const bool fat = magic == 0xcafebabeu || magic == 0xbebafecau || magic == 0xcafebabfu ||
                         magic == 0xbfbafecau;
        unsigned long long need = 0;
        if (fat) {
            const bool fat64 = magic == 0xcafebabfu || magic == 0xbfbafecau;
            // FAT_MAGIC is written big-endian (bytes CA FE BA BE): a little-endian read yields 0xbebafeca.
            // The count that follows is in the file's own order, which the magic has just told us.
            const bool be = magic == 0xbebafecau || magic == 0xbfbafecau;
            const unsigned int n = be ? be32(eh + 4) : le32(eh + 4);
            need = 8ull + (unsigned long long) n * (fat64 ? 32ull : 20ull);
        } else {
            const bool is64 = magic == 0xfeedfacfu || magic == 0xcffaedfeu;
            const unsigned long long hdr = is64 ? 32ull : 28ull;
            if (got < hdr) {
                if (why) *why = "is truncated (" + std::to_string((long long) got) + " bytes read of a " +
                                 std::to_string((long long) hdr) + "-byte Mach-O header)";
                return false;
            }
            // sizeofcmds: the header is written in the file's order (little-endian on Apple's own targets).
            const bool le = magic == 0xfeedfaceu || magic == 0xfeedfacfu;
            const unsigned int sc = le ? le32(eh + 20) : be32(eh + 20);
            need = hdr + (unsigned long long) sc;
        }
        if (size >= 0 && (unsigned long long) size < need) {
            if (why) *why = "is truncated (" + std::to_string((long long) size) + " bytes, its Mach-O header ends at " +
                             std::to_string((long long) need) + ")";
            return false;
        }
        return true;
    }

    // engine#3883 Windows: a PE image (ggml-*.dll). The DOS header's e_lfanew names the "PE\0\0" signature; the COFF
    // header after it gives the section count and the optional header's size, and the section table gives where each
    // section's raw bytes end. A file shorter than its last section's end is a half-copied module.
    if (eh[0] == 'M' && eh[1] == 'Z') {
        if (got < sizeof(eh)) {
            if (why) *why = "is truncated (" + std::to_string((long long) got) + " bytes, under a DOS header)";
            return false;
        }
        const unsigned long long lfanew = le32(eh + 0x3c);
        std::FILE * g = std::fopen(real_path.c_str(), "rb");
        if (g == nullptr) { if (why) *why = "cannot be opened"; return false; }
        const auto read_at = [g](unsigned long long off, unsigned char * out, size_t n) {
            return std::fseek(g, (long) off, SEEK_SET) == 0 && std::fread(out, 1, n, g) == n;
        };
        unsigned char coff[24];
        if (size < 0 || lfanew + sizeof(coff) > (unsigned long long) size || !read_at(lfanew, coff, sizeof(coff))) {
            std::fclose(g);
            if (why) *why = "is truncated (" + std::to_string((long long) size) + " bytes, its PE header is at " +
                             std::to_string(lfanew) + ")";
            return false;
        }
        if (!(coff[0] == 'P' && coff[1] == 'E' && coff[2] == 0 && coff[3] == 0)) {
            std::fclose(g);
            if (why) *why = "is an MZ file without a PE signature";
            return false;
        }
        const unsigned int nsec = (unsigned int) coff[6] | ((unsigned int) coff[7] << 8);
        const unsigned int opt = (unsigned int) coff[20] | ((unsigned int) coff[21] << 8);
        const unsigned long long table = lfanew + 24 + opt;
        unsigned long long need = table + 40ull * nsec;
        for (unsigned int i = 0; i < nsec && need <= (unsigned long long) size; ++i) {
            unsigned char sh[40];
            if (!read_at(table + 40ull * i, sh, sizeof(sh))) break;
            const unsigned long long end = (unsigned long long) le32(sh + 20) + le32(sh + 16);
            if (end > need) need = end;
        }
        std::fclose(g);
        if ((unsigned long long) size < need) {
            if (why) *why = "is truncated (" + std::to_string((long long) size) + " bytes, its PE sections end at " +
                             std::to_string(need) + ")";
            return false;
        }
        return true;
    }

    if (why) *why = "is not an ELF, Mach-O or PE file";
    return false;
}

}  // namespace onebit
