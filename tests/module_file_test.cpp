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
#include <filesystem>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

int fails = 0;
std::vector<std::string> written;
std::string tmpdir;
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

// One private temp dir, and each fixture a module-named regular file inside it (lib<name>.so): the path gate
// (onebit_llama_module_path) requires an absolute path that canonicalises to a regular file named like a shared
// object. open(O_CREAT|O_EXCL, 0600), not fopen("wb") -- no fopen("wb") site in the tree, which is what
// tools/ci/file_create_check.py refuses.
std::string write_named(const std::string & name, const std::vector<unsigned char> & bytes) {
    if (tmpdir.empty()) {
#if defined(_WIN32)
        // engine#3883 Windows: "/tmp/..." has no drive, so it is not absolute there and the path gate refuses it.
        std::string t = std::filesystem::temp_directory_path().string() + "\\module_file_test_XXXXXX";
        if (::mkdtemp(t.data()) == nullptr) return "";
        tmpdir = t;
#else
        char d[] = "/tmp/module_file_test_XXXXXX";
        if (::mkdtemp(d) == nullptr) return "";
        tmpdir = d;
#endif
    }
    const std::string path = tmpdir + "/" + name;
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) return "";
    const ssize_t want = (ssize_t) bytes.size();
    const ssize_t got = want > 0 ? ::write(fd, bytes.data(), (size_t) want) : 0;
    ::close(fd);
    if (got != want) return "";
    written.push_back(path);
    return path;
}

std::string write_tmp(const std::string & name, const std::vector<unsigned char> & bytes) {
    return write_named("libmft_" + name + ".so", bytes);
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

// engine#3883 Windows: a PE image (what a ggml-*.dll is). "MZ", e_lfanew at 0x3c, "PE\0\0", the COFF header
// (NumberOfSections at +6, SizeOfOptionalHeader at +20), then 40-byte section headers whose PointerToRawData (+20)
// + SizeOfRawData (+16) say where each section's bytes end. One section here, `raw_end` bytes into the file.
std::vector<unsigned char> pe64(unsigned int raw_end, size_t file_size, bool good_sig = true) {
    std::vector<unsigned char> b(file_size, 0);
    b[0] = 'M'; b[1] = 'Z';
    const unsigned int lfanew = 0x40;
    std::memcpy(&b[0x3c], &lfanew, 4);
    b[lfanew] = 'P'; b[lfanew + 1] = good_sig ? 'E' : 'X';
    const unsigned short nsec = 1, opt = 0xf0;
    std::memcpy(&b[lfanew + 4 + 2], &nsec, 2);
    std::memcpy(&b[lfanew + 4 + 16], &opt, 2);
    const size_t sec = lfanew + 24 + opt;
    const unsigned int ptr = 0x200, raw = raw_end - ptr;
    std::memcpy(&b[sec + 16], &raw, 4);
    std::memcpy(&b[sec + 20], &ptr, 4);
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

    // engine#3883 Windows: ggml-*.dll modules are PE images.
    p = write_named("ggml-mft_pe_ok.dll", pe64(0x400, 0x400));
    check(onebit::onebit_llama_module_sane(p, &why), "a PE image whose sections fit its file is sane");
    p = write_named("ggml-mft_pe_trunc.dll", pe64(0x4000, 0x400));
    check(!onebit::onebit_llama_module_sane(p, &why) && why.find("is truncated") != std::string::npos,
          "a PE image cut short inside a section is truncated");
    p = write_named("ggml-mft_pe_sig.dll", pe64(0x400, 0x400, false));
    check(!onebit::onebit_llama_module_sane(p, &why) && why.find("PE signature") != std::string::npos,
          "an MZ file without its PE signature is refused");
    std::vector<unsigned char> mz = pe64(0x400, 0x400);
    const unsigned int far = 0x10000;
    std::memcpy(&mz[0x3c], &far, 4);
    p = write_named("ggml-mft_pe_lfanew.dll", mz);
    check(!onebit::onebit_llama_module_sane(p, &why) && why.find("is truncated") != std::string::npos,
          "an MZ file whose PE header lies past its end is truncated");

    // Not a module at all.
    p = write_tmp("junk", blank(64));
    check(!onebit::onebit_llama_module_sane(p, &why) && why.find("is not an ELF, Mach-O or PE file") != std::string::npos,
          "64 bytes of zeroes are neither ELF, Mach-O nor PE");
    p = write_tmp("tiny", std::vector<unsigned char>{0x7f, 'E', 'L'});
    check(!onebit::onebit_llama_module_sane(p, &why) && why.find("too short") != std::string::npos,
          "three bytes are too short to be a module");

    // The path gate (CodeQL cpp/path-injection, alert #214): the env that names a module is untrusted, so the
    // file is opened only through an absolute path, no "..", canonical to a regular file named like a shared object.
    std::string ok_mod = write_tmp("gate_ok", elf64(0, 0, 0));
    check(!ok_mod.empty() && onebit::onebit_llama_module_sane(ok_mod, &why), "a module-named fixture in the temp dir passes the gate");
    check(!onebit::onebit_llama_module_sane("libmft_relative.so", &why) && why.find("absolute") != std::string::npos,
          "a relative path is refused as not absolute");
    const std::string dotted = tmpdir + "/../" + tmpdir.substr(tmpdir.rfind('/') + 1) + "/" + "libmft_gate_ok.so";
    check(!onebit::onebit_llama_module_sane(dotted, &why) && why.find("'..'") != std::string::npos,
          "a path with a '..' component is refused");
    std::string txt = write_named("notes.txt", elf64(0, 0, 0));
    check(!onebit::onebit_llama_module_sane(txt, &why) && why.find("not named like a backend module") != std::string::npos,
          "an ELF file NOT named like a module (notes.txt) is refused");
    const std::string dirmod = tmpdir + "/libmft_dir.so";
    check(::mkdir(dirmod.c_str(), 0700) == 0, "made a directory named like a module");
    check(!onebit::onebit_llama_module_sane(dirmod, &why) && why.find("not a regular file") != std::string::npos,
          "a directory named lib*.so is refused as not a regular file");
#if !defined(_WIN32)   // POSIX symlinks: an NTFS symlink needs a privilege a test runner does not have (engine#3883)
    const std::string linkbad = tmpdir + "/libmft_link_txt.so";
    check(::symlink(txt.c_str(), linkbad.c_str()) == 0, "made a lib*.so symlink to notes.txt");
    check(!onebit::onebit_llama_module_sane(linkbad, &why) && why.find("not named like a backend module") != std::string::npos,
          "a lib*.so symlink to a non-module file is refused after canonicalising");
    const std::string linkok = tmpdir + "/libmft_link_ok.so";
    check(::symlink(ok_mod.c_str(), linkok.c_str()) == 0, "made a lib*.so symlink to the real module");
    check(onebit::onebit_llama_module_sane(linkok, &why), "a lib*.so symlink to a module-named regular file is accepted");
#endif
    const std::string gone = tmpdir + "/libmft_gone.so";
    check(!onebit::onebit_llama_module_sane(gone, &why) && why.find("does not resolve") != std::string::npos,
          "a missing absolute lib*.so path is refused");
    check(!onebit::onebit_llama_module_sane("", &why) && why.find("has no path") != std::string::npos,
          "an empty path is refused");

    for (const std::string & path : written) std::remove(path.c_str());
    if (!tmpdir.empty()) {
        std::remove((tmpdir + "/libmft_dir.so").c_str());
        std::remove((tmpdir + "/libmft_link_txt.so").c_str());
        std::remove((tmpdir + "/libmft_link_ok.so").c_str());
        ::rmdir(tmpdir.c_str());
    }
    if (fails != 0) { std::printf("module_file_test: %d failure(s)\n", fails); return 1; }
    std::printf("module_file_test: ok\n");
    return 0;
}
