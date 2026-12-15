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
// tests/module_file_test.cpp -- onebit_llama_module_sane against byte fixtures.
//
// #4497 review: the check knew only ELF, so on Apple every libggml-metal.dylib was refused as "is not an ELF
// file" before ggml's loader could see it -- facts.metal could never become true. That is checkable without a
// Mac: a 64-byte Mach-O header either passes the check or it does not. Fixtures below are headers only; the
// loader still decides whether a real module loads.

#include "llama_backends.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int fails = 0;
std::vector<std::string> written;
void check(bool ok, const char * what) {
    if (ok) {
        std::printf("PASS %s\n", what);
    } else {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

// 64 bytes of zeroes, filled in by the caller.
std::vector<unsigned char> blank(size_t n = 64) { return std::vector<unsigned char>(n, 0); }

// mkstemp: 0600, a name nobody can plant in advance, never through a symlink -- and no fopen("wb") site in the
// tree, which is what tools/ci/file_create_check.py refuses (the fixtures here are 64 bytes of header).
std::string write_tmp(const std::string & name, const std::vector<unsigned char> & bytes) {
    char tmpl[128];
    std::snprintf(tmpl, sizeof(tmpl), "/tmp/module_file_test_%s_XXXXXX", name.c_str());
    const int fd = ::mkstemp(tmpl);
    if (fd < 0) return "";
    const ssize_t want = (ssize_t) bytes.size();
    const ssize_t got = want > 0 ? ::write(fd, bytes.data(), (size_t) want) : 0;
    ::close(fd);
    if (got != want) return "";
    written.push_back(tmpl);
    return std::string(tmpl);
}

// ELF64 header: e_shoff at 40, e_shentsize at 58, e_shnum at 60.
std::vector<unsigned char> elf64(unsigned long long shoff, unsigned short entsize, unsigned short num) {
    std::vector<unsigned char> b = blank();
    b[0] = 0x7f; b[1] = 'E'; b[2] = 'L'; b[3] = 'F';
    b[4] = 2;
    std::memcpy(&b[40], &shoff, 8);
    std::memcpy(&b[58], &entsize, 2);
    std::memcpy(&b[60], &num, 2);
    return b;
}

// Mach-O 64 little-endian header: magic cf fa ed fe, ncmds at 16, sizeofcmds at 20.
std::vector<unsigned char> macho64(unsigned int sizeofcmds) {
    std::vector<unsigned char> b = blank();
    b[0] = 0xcf; b[1] = 0xfa; b[2] = 0xed; b[3] = 0xfe;
    std::memcpy(&b[20], &sizeofcmds, 4);
    return b;
}

// Fat container, big-endian: CA FE BA BE, nfat_arch (BE) at 4.
std::vector<unsigned char> fat(unsigned int nfat) {
    std::vector<unsigned char> b = blank();
    b[0] = 0xca; b[1] = 0xfe; b[2] = 0xba; b[3] = 0xbe;
    b[4] = (unsigned char) (nfat >> 24); b[5] = (unsigned char) (nfat >> 16);
    b[6] = (unsigned char) (nfat >> 8);  b[7] = (unsigned char) nfat;
    return b;
}

}  // namespace

int main() {
    std::string why;

    // ELF: unchanged behaviour.
    std::string p = write_tmp("elf_ok", elf64(0, 0, 0));
    check(onebit::onebit_llama_module_sane(p, &why), "ELF64 with no section table is sane");
    p = write_tmp("elf_trunc", elf64(0x1000, 64, 2));
    check(!onebit::onebit_llama_module_sane(p, &why) && why.find("is truncated") != std::string::npos,
          "an ELF whose section table is past the end is refused as truncated");

    // Mach-O: the case the review found missing.
    p = write_tmp("macho_ok", macho64(32));   // 32-byte header + 32 bytes of load commands = 64 = the file
    check(onebit::onebit_llama_module_sane(p, &why), "Mach-O 64 header fits its file -> sane (this was the blocker)");
    p = write_tmp("macho_trunc", macho64(4096));
    check(!onebit::onebit_llama_module_sane(p, &why) && why.find("is truncated") != std::string::npos,
          "a Mach-O whose load commands run past the end is refused as truncated");
    std::vector<unsigned char> shortm = macho64(32);
    shortm.resize(16);
    p = write_tmp("macho_short", shortm);
    check(!onebit::onebit_llama_module_sane(p, &why) && why.find("is truncated") != std::string::npos,
          "a 16-byte Mach-O header is refused as truncated, not mapped");

    // Fat container.
    p = write_tmp("fat_ok", fat(1));          // 8 + 1*20 = 28 <= 64
    check(onebit::onebit_llama_module_sane(p, &why), "fat container with one arch is sane");
    p = write_tmp("fat_trunc", fat(100));     // 8 + 2000 > 64
    check(!onebit::onebit_llama_module_sane(p, &why) && why.find("is truncated") != std::string::npos,
          "a fat container whose arch table runs past the end is refused as truncated");

    // Not a module at all.
    p = write_tmp("junk", blank(64));
    check(!onebit::onebit_llama_module_sane(p, &why) && why.find("is not an ELF or Mach-O file") != std::string::npos,
          "64 bytes of zeroes are neither ELF nor Mach-O");
    p = write_tmp("tiny", std::vector<unsigned char>{0x7f, 'E', 'L'});
    check(!onebit::onebit_llama_module_sane(p, &why) && why.find("too short") != std::string::npos,
          "three bytes are too short to be a module");

    for (const std::string & path : written) std::remove(path.c_str());
    if (fails != 0) { std::printf("module_file_test: %d failure(s)\n", fails); return 1; }
    std::printf("module_file_test: ok\n");
    return 0;
}
