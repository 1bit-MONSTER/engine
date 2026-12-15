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

bool onebit_llama_module_sane(const std::string & path, std::string * why) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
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

    if (why) *why = "is not an ELF or Mach-O file";
    return false;
}

}  // namespace onebit
