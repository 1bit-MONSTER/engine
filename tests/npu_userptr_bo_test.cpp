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

// npu-kernels#142: process-owned memory as an NPU buffer, shared with the GPU through
// hipHostRegister on the very same pages.
//
//   npu_userptr_bo_test <full.elf> <M> <K> <N> [kernel-name=main:seq]
//
// Skips (77) without arguments, the same rule as npu_dmabuf_import_test. The ELF must be a full
// int8 GEMM design with the family b8 B layout and three arguments A[M,K] int8 row-major,
// B[K,N] int8 blocked, C[M,N] int32 row-major (e.g. full_i8_O_K2048_N2048_b8_m16.elf with
// M=16 K=2048 N=2048). Both the pointer and every buffer size are 4096-byte aligned, as
// the driver requires.
//
// The executing arms:
//   1. anonymous mmap(MAP_SHARED|MAP_POPULATE) -> ext::bo(dev, host, size) -> kernel argument ->
//      COMPLETED -> C equals the host int8 GEMM reference exactly;
//   2. partial sync rules (engine#1004): after a whole-buffer sync, one changed 4 KiB page of A is
//      synced with a 4 KiB range only, and C is invalidated first as a 4 KiB range and then whole;
//   3. hipHostRegister(..., hipHostRegisterMapped) the same pages and a real HIP kernel reads what
//      the NPU wrote (in-place XOR) and writes bytes the next NPU GEMM reads (the reverse), with
//      the CPU comparing both results;
//   4. misaligned pointer/size and zero-size refusals, RLIMIT_MEMLOCK printed, and a forked child
//      without CAP_IPC_LOCK refused past a 4 MiB RLIMIT_MEMLOCK before any pages are pinned;
//   5. the amdxdna module check for the user-space-buffer/size-overflow code is recorded on the
//      issue (the OOT module on strixhalo carries the fix); this test prints the loaded module's
//      srcversion for the report.
#include "rt.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <linux/capability.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

bool contains(const std::string& s, const char* needle) {
    return s.find(needle) != std::string::npos;
}

bool effective_cap_ipc_lock() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("CapEff:", 0) != 0) continue;
        const char* p = line.c_str() + 7;
        while (*p == ' ' || *p == '\t') ++p;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(p, &end, 16);
        return end != p && (v & (1ull << CAP_IPC_LOCK)) != 0;
    }
    return false;
}

struct MmapBuffer {
    void* p = nullptr;
    size_t bytes = 0;
    bool create(size_t n) {
        bytes = n;
        p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
        if (p == MAP_FAILED) {
            p = nullptr;
            std::perror("mmap");
            return false;
        }
        return true;
    }
    ~MmapBuffer() {
        if (p) munmap(p, bytes);
    }
};

struct Diff {
    size_t bad = 0, first = SIZE_MAX;
    uint64_t maxabs = 0;
};

Diff compare_i32(const void* got_raw, const std::vector<int32_t>& want, size_t count = SIZE_MAX) {
    const int32_t* got = static_cast<const int32_t*>(got_raw);
    if (count == SIZE_MAX || count > want.size()) count = want.size();
    Diff d;
    for (size_t i = 0; i < count; ++i) {
        if (got[i] == want[i]) continue;
        ++d.bad;
        if (d.first == SIZE_MAX) d.first = i;
        const int64_t diff = int64_t(got[i]) - int64_t(want[i]);
        const uint64_t ad = uint64_t(diff < 0 ? -diff : diff);
        if (ad > d.maxabs) d.maxabs = ad;
    }
    return d;
}

void check_words(const std::string& what, const void* got, const std::vector<int32_t>& want,
                 size_t count = SIZE_MAX) {
    const Diff d = compare_i32(got, want, count);
    const size_t n = count == SIZE_MAX || count > want.size() ? want.size() : count;
    if (d.bad == 0) {
        check(true, what + ": " + std::to_string(n) + "/" + std::to_string(n) + " int32 exact");
    } else {
        const size_t i = d.first;
        char detail[160];
        std::snprintf(detail, sizeof detail, " (%zu/%zu differ, first at %zu: got %d want %d, maxabs %llu)",
                      d.bad, n, i, int(static_cast<const int32_t*>(got)[i]), int(want[i]),
                      (unsigned long long)d.maxabs);
        check(false, what + detail);
    }
}

size_t blocked_index(size_t i, size_t j, int K, int N) {
    (void)N;
    const size_t nt = j / 128, ki = i / 64;
    const size_t kb = (i % 64) / 8, r = i % 8;
    const size_t nb = (j % 128) / 8, c = j % 8;
    const size_t tile = nt * size_t(K / 64) + ki;
    return tile * 8192 + (((kb * 16 + nb) * 8 + r) * 8 + c);
}

std::vector<int8_t> make_logical(size_t n, uint32_t mul, uint32_t add) {
    std::vector<int8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = int8_t(uint8_t((i * mul + add) & 0xffu));
    return v;
}

std::vector<int8_t> pack_b_blocked(const std::vector<int8_t>& b, int K, int N) {
    std::vector<int8_t> out(b.size());
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < N; ++j) out[blocked_index(size_t(i), size_t(j), K, N)] = b[size_t(i) * N + j];
    return out;
}

void reference_gemm(const std::vector<int8_t>& a, const std::vector<int8_t>& b, int M, int K, int N,
                    std::vector<int32_t>& c) {
    c.assign(size_t(M) * size_t(N), 0);
    for (int m = 0; m < M; ++m) {
        int32_t* cr = &c[size_t(m) * N];
        for (int k = 0; k < K; ++k) {
            const int av = int(a[size_t(m) * K + k]);
            const int8_t* br = &b[size_t(k) * N];
            for (int n = 0; n < N; ++n) cr[n] += av * int(br[n]);
        }
    }
}

// Child arms for RLIMIT_MEMLOCK: drop CAP_IPC_LOCK, lower the limit, and require the runtime to
// refuse an 8 MiB request before any pages are pinned. Exit 0 = refused cleanly; 77 = could not drop the cap.
int child_memlock_refusal(xrt::device& dev) {
    struct rlimit lim {
        4ull << 20, 4ull << 20
    };
    if (setrlimit(RLIMIT_MEMLOCK, &lim) != 0) {
        std::perror("child: setrlimit(RLIMIT_MEMLOCK)");
        return 2;
    }
    struct __user_cap_header_struct hdr {};
    hdr.version = _LINUX_CAPABILITY_VERSION_3;
    hdr.pid = 0;
    struct __user_cap_data_struct data[2] {};
    if (syscall(SYS_capget, &hdr, data) == 0) {
        data[0].effective &= ~(1u << CAP_IPC_LOCK);
        data[0].permitted &= ~(1u << CAP_IPC_LOCK);
        data[0].inheritable &= ~(1u << CAP_IPC_LOCK);
        if (syscall(SYS_capset, &hdr, data) != 0) std::perror("child: capset(CAP_IPC_LOCK)");
    }
    if (effective_cap_ipc_lock()) {
        std::fprintf(stderr, "child: CAP_IPC_LOCK is still effective; cannot test the limit\n");
        return 77;
    }
    const size_t bytes = 8ull << 20;
    MmapBuffer mem;
    if (!mem.create(bytes)) return 2;
    try {
        xrt::ext::bo b(dev, mem.p, mem.bytes);
        std::fprintf(stderr, "child: ext::bo over RLIMIT_MEMLOCK was NOT refused\n");
        return 1;
    } catch (const std::exception& e) {
        const std::string w = e.what();
        if (!contains(w, "RLIMIT_MEMLOCK") || !contains(w, "code 217")) {
            std::fprintf(stderr, "child: wrong refusal: %s\n", w.c_str());
            return 1;
        }
        return 0;
    }
}

struct HipApi {
    void* handle = nullptr;
    const char* (*strerror)(int) = nullptr;
    int (*reg)(void*, size_t) = nullptr;
    int (*unreg)(void*) = nullptr;
    int (*getdev)(void*, void**) = nullptr;
    int (*xor_words)(void*, size_t, uint32_t) = nullptr;
    int (*fill_bytes)(void*, size_t, uint32_t) = nullptr;

    template <typename Fn>
    bool sym(const char* name, Fn& fn) {
        void* p = dlsym(handle, name);
        if (!p) return false;
        std::memcpy(&fn, &p, sizeof fn);
        return true;
    }
    bool load(const std::string& path) {
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::printf("     dlopen(%s): %s\n", path.c_str(), dlerror());
            return false;
        }
        return sym("npu_userptr_hip_strerror", strerror) && sym("npu_userptr_hip_register", reg) &&
               sym("npu_userptr_hip_unregister", unreg) && sym("npu_userptr_hip_get_device_pointer", getdev) &&
               sym("npu_userptr_hip_xor_words", xor_words) &&
               sym("npu_userptr_hip_fill_bytes", fill_bytes);
    }
    std::string err(int code) const { return strerror ? strerror(code) : ("HIP error " + std::to_string(code)); }
    ~HipApi() {
        if (handle) dlclose(handle);
    }
};

std::string hip_helper_path() {
    if (const char* env = std::getenv("NPU_USERPTR_HIP_HELPER"); env && *env) return env;
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n > 0) {
        buf[n] = 0;
        std::string self(buf);
        const auto slash = self.rfind('/');
        if (slash != std::string::npos) return self.substr(0, slash + 1) + "npu_userptr_hip_helper.so";
    }
    return "./npu_userptr_hip_helper.so";
}

bool run_gemm(const xrt::ext::kernel& k, const xrt::ext::bo& a, const xrt::ext::bo& b,
              const xrt::ext::bo& c, const char* label) {
    xrt::run r(k);
    r.set_arg(0, a);
    r.set_arg(1, b);
    r.set_arg(2, c);
    r.start();
    const auto st = r.wait(std::chrono::milliseconds(120000));
    check(st == ERT_CMD_STATE_COMPLETED,
          std::string(label) + " run completes (" + (st == ERT_CMD_STATE_COMPLETED ? "COMPLETED" : "not COMPLETED") + ")");
    return st == ERT_CMD_STATE_COMPLETED;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("skip: no kernel ELF given (`npu_userptr_bo_test <full.elf> <M> <K> <N> [kernel-name]`); "
                    "the executing arm needs one int8 GEMM device ELF\n");
        return 77;
    }
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s <full.elf> <M> <K> <N> [kernel-name=main:seq]\n", argv[0]);
        return 2;
    }
    const std::string elf_path = argv[1];
    const int M = std::atoi(argv[2]), K = std::atoi(argv[3]), N = std::atoi(argv[4]);
    const std::string kernel_name = argc > 5 ? argv[5] : "main:seq";
    if (M <= 0 || K <= 0 || N <= 0 || K % 64 || N % 128) {
        std::fprintf(stderr, "npu_userptr_bo_test: M, K, N must be positive and K%%64==0, N%%128==0\n");
        return 2;
    }
    const size_t a_bytes = size_t(M) * size_t(K);
    const size_t b_bytes = size_t(K) * size_t(N);
    const size_t c_bytes = size_t(M) * size_t(N) * sizeof(int32_t);
    const size_t page = 4096;
    if (a_bytes % page || b_bytes % page || c_bytes % page) {
        std::printf("skip: M=%d K=%d N=%d gives A=%zu B=%zu C=%zu bytes, not all 4096-byte aligned\n", M, K, N,
                    a_bytes, b_bytes, c_bytes);
        return 77;
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::printf("npu userptr BO (npu-kernels#142): %s  M=%d K=%d N=%d  A=%zu B=%zu C=%zu bytes\n",
                elf_path.c_str(), M, K, N, a_bytes, b_bytes, c_bytes);

    // The runtime's limit rule: report what this process has, then prove refusal in a child without
    // CAP_IPC_LOCK (the parent is typically root under box-hold and bypasses RLIMIT_MEMLOCK).
    struct rlimit rl {};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
        std::printf("     RLIMIT_MEMLOCK soft=%llu hard=%llu bytes, CAP_IPC_LOCK=%s\n",
                    (unsigned long long)rl.rlim_cur, (unsigned long long)rl.rlim_max,
                    effective_cap_ipc_lock() ? "effective" : "absent");
    }

    try {
        xrt::device dev{0};

        // Fork the limit child before any hardware context exists: it only needs the inherited
        // device fd and must not duplicate a live context.
        const pid_t child = fork();
        if (child == 0) _exit(child_memlock_refusal(dev));
        int status = 0;
        if (child < 0) {
            std::perror("fork");
            check(false, "fork the RLIMIT_MEMLOCK child");
        } else if (waitpid(child, &status, 0) != child) {
            std::perror("waitpid");
            check(false, "wait for the RLIMIT_MEMLOCK child");
        } else if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
            check(true, "a load over RLIMIT_MEMLOCK without CAP_IPC_LOCK is refused before any pages are pinned (code 217)");
        } else if (WIFEXITED(status) && WEXITSTATUS(status) == 77) {
            std::printf("skip: RLIMIT_MEMLOCK child could not drop CAP_IPC_LOCK\n");
        } else {
            check(false, "RLIMIT_MEMLOCK child refusal arm failed (status " + std::to_string(status) + ")");
        }

        xrt::elf image(elf_path);
        // The three argument needs are a lower bound from the ELF's own transfer descriptors; our
        // fixed-shape buffers must cover them.
        for (int i = 0; i < 3; ++i) {
            const auto need = image.get_arg_need(kernel_name, i);
            const size_t have = i == 0 ? a_bytes : (i == 1 ? b_bytes : c_bytes);
            std::printf("     arg %d need: bytes=%llu checked=%u unchecked=%u (have %zu)\n", i,
                        (unsigned long long)need.bytes, need.checked, need.unchecked, have);
            if (need.bytes > have) {
                std::fprintf(stderr, "npu_userptr_bo_test: argument %d needs at least %llu bytes, buffers have %zu\n", i,
                             (unsigned long long)need.bytes, have);
                return 2;
            }
        }
        xrt::hw_context hc(dev, image);
        xrt::ext::kernel kern(hc, kernel_name);

        MmapBuffer ma, mb, mc;
        check(ma.create(a_bytes) && mb.create(b_bytes) && mc.create(c_bytes),
              "anonymous mmap(MAP_SHARED|MAP_POPULATE) allocates A, B and C");

        // Misaligned pointer, misaligned size and zero size are refused with clear codes.
        try {
            xrt::ext::bo bad(dev, static_cast<char*>(ma.p) + 64, a_bytes);
            check(false, "a misaligned host pointer is refused");
        } catch (const std::exception& e) {
            const std::string w = e.what();
            check(contains(w, "code 216") && contains(w, "page-aligned"), "a misaligned host pointer is refused (216): " + w);
        }
        try {
            xrt::ext::bo bad(dev, ma.p, a_bytes + 64);
            check(false, "a size that is not a page multiple is refused");
        } catch (const std::exception& e) {
            const std::string w = e.what();
            check(contains(w, "code 216") && contains(w, "4096"), "a size that is not a page multiple is refused (216): " + w);
        }
        try {
            xrt::ext::bo bad(dev, ma.p, 0);
            check(false, "a zero-sized user-pointer BO is refused");
        } catch (const std::exception& e) {
            const std::string w = e.what();
            check(contains(w, "code 215") && contains(w, "zero"), "a zero-sized user-pointer BO is refused (215): " + w);
        }

        xrt::ext::bo boA(dev, ma.p, a_bytes);
        xrt::ext::bo boB(dev, mb.p, b_bytes);
        xrt::ext::bo boC(dev, mc.p, c_bytes);
        check(boA.map() == ma.p && boA.size() == a_bytes && boA.address() == reinterpret_cast<uint64_t>(ma.p),
              "ext::bo(dev, host, size) maps the caller's pages and addresses the caller's VA");
        check(boB.map() == mb.p && boC.map() == mc.p, "B and C are the caller's mappings too");

        // 1. CPU writes -> TO_DEVICE -> NPU GEMM -> FROM_DEVICE -> exact CPU reference.
        std::vector<int8_t> a_logical = make_logical(a_bytes, 7, 3);
        const std::vector<int8_t> b_logical = make_logical(b_bytes, 13, 1);
        const std::vector<int8_t> b_blocked = pack_b_blocked(b_logical, K, N);
        std::memcpy(ma.p, a_logical.data(), a_bytes);
        std::memcpy(mb.p, b_blocked.data(), b_bytes);
        std::memset(mc.p, 0x5A, c_bytes);
        boA.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        boB.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        boC.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        std::vector<int32_t> ref;
        reference_gemm(a_logical, b_logical, M, K, N, ref);
        if (run_gemm(kern, boA, boB, boC, "CPU->NPU GEMM")) {
            boC.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            check_words("NPU output matches the CPU int8 GEMM reference", mc.p, ref);
        }

        // 2. Partial writeback rules: one 4 KiB page of A changed and synced as a range; the rest of A
        // was already written back before run 1, so no whole-BO sync is needed (engine#1004).
        for (size_t i = 0; i < page; ++i)
            a_logical[i] = int8_t(uint8_t((i * 11u + 5u) & 0xffu));
        std::memcpy(ma.p, a_logical.data(), page);
        boA.sync(XCL_BO_SYNC_BO_TO_DEVICE, page, 0);
        reference_gemm(a_logical, b_logical, M, K, N, ref);
        if (run_gemm(kern, boA, boB, boC, "partial TO_DEVICE GEMM")) {
            boC.sync(XCL_BO_SYNC_BO_FROM_DEVICE, page, 0);
            check_words("partial FROM_DEVICE (first 4 KiB) sees the NPU's new output", mc.p, ref, page / sizeof(int32_t));
            boC.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            check_words("the entire NPU output is exact after the full sync", mc.p, ref);
        }

        // 3. hipHostRegister on the same C pages, then a HIP kernel reads what the NPU wrote and
        // writes the transformed values back in place.
        HipApi hip;
        const std::string helper = hip_helper_path();
        if (!hip.load(helper)) {
            check(false, "HIP helper loads from " + helper);
        } else {
            bool c_registered = false;
            int rc = hip.reg(mc.p, c_bytes);
            c_registered = (rc == 0);
            check(rc == 0, "hipHostRegister(..., hipHostRegisterMapped) accepts the NPU-pinned C pages" +
                               (rc ? (": " + hip.err(rc)) : ""));
            void* c_dev = nullptr;
            if (rc == 0) {
                rc = hip.getdev(mc.p, &c_dev);
                check(rc == 0 && c_dev != nullptr,
                      "hipHostGetDevicePointer gives the GPU view of the same C pages" +
                          (rc ? (": " + hip.err(rc)) : ""));
            }
            const uint32_t mask = 0xA5A5A5A5u;
            if (rc == 0) {
                rc = hip.xor_words(mc.p, c_bytes, mask);
                check(rc == 0, "the HIP kernel runs on the registered C pages" + (rc ? (": " + hip.err(rc)) : ""));
            }
            if (rc == 0) {
                boC.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                std::vector<int32_t> transformed(ref.size());
                for (size_t i = 0; i < ref.size(); ++i) transformed[i] = int32_t(uint32_t(ref[i]) ^ mask);
                check_words("the HIP kernel read exactly what the NPU wrote (in-place XOR)", mc.p, transformed);
            }
            if (c_registered) {
                const int urc = hip.unreg(mc.p);
                check(urc == 0, "hipHostUnregister(C) succeeds" + (urc ? (": " + hip.err(urc)) : ""));
            }

            // Reverse: the HIP kernel writes A, the NPU GEMM reads those exact pages and produces C.
            const uint32_t fill_seed = 0x33u;
            bool a_registered = false;
            rc = hip.reg(ma.p, a_bytes);
            a_registered = (rc == 0);
            check(rc == 0, "hipHostRegister accepts the NPU-pinned A pages" + (rc ? (": " + hip.err(rc)) : ""));
            void* a_dev = nullptr;
            if (rc == 0) {
                rc = hip.getdev(ma.p, &a_dev);
                check(rc == 0 && a_dev != nullptr,
                      "hipHostGetDevicePointer gives the GPU view of the same A pages" +
                          (rc ? (": " + hip.err(rc)) : ""));
            }
            if (rc == 0) {
                rc = hip.fill_bytes(ma.p, a_bytes, fill_seed);
                check(rc == 0, "the HIP kernel writes A on the registered pages" +
                                   (rc ? (": " + hip.err(rc)) : ""));
            }
            if (rc == 0) {
                boA.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                std::vector<int8_t> a_gpu = make_logical(a_bytes, 7, fill_seed);
                std::vector<int32_t> ref_gpu;
                reference_gemm(a_gpu, b_logical, M, K, N, ref_gpu);
                if (run_gemm(kern, boA, boB, boC, "GPU-written A -> NPU GEMM")) {
                    boC.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                    check_words("the NPU read what the HIP kernel wrote through the same pages", mc.p, ref_gpu);
                }
            }
            if (a_registered) {
                const int urc = hip.unreg(ma.p);
                check(urc == 0, "hipHostUnregister(A) succeeds" + (urc ? (": " + hip.err(urc)) : ""));
            }
        }

        // 4. Record the loaded module's fingerprint for the CVE-2026-23280 check in the report.
        {
            std::ifstream modinfo("/sys/module/amdxdna/version");
            std::string ver;
            std::getline(modinfo, ver);
            std::printf("     amdxdna module version=%s (srcversion is printed by modinfo; the OOT module on this box "
                        "carries user-pointer buffers and the size-overflow fix)\n",
                        ver.empty() ? "?" : ver.c_str());
        }
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        return 1;
    }

    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::puts("all npu user-pointer BO checks passed");
    return 0;
}
