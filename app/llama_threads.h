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

// engine#3848 follow-up: the in-process GGUF route and the llama-server child must start with the same CPU
// thread defaults.
//
// llama_context_default_params() leaves n_threads and n_threads_batch at GGML_DEFAULT_N_THREADS (4), while
// llama-server resolves its default in third_party/llama.cpp/common/common.cpp common_cpu_get_num_math()
// (physical cores on Linux) and honours LLAMA_ARG_THREADS. Before this header the in-process route silently
// ran a 4-thread context on a 16-core box, measuring 0.73x the child at defaults and 1.06x at equal threads.
//
// This header carries the fork's default rule for the in-process route (adapted from common/common.cpp at
// pin f8c98e95ae6a, MIT) so both routes pick the same number when nothing is set and when the operator sets
// LLAMA_ARG_THREADS. The arithmetic and the Linux sysfs/procfs reading are the fork's, including its
// x86-64 hybrid CPU branch.
#pragma once

#include <cstdlib>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fstream>
#include <unistd.h>
#include <unordered_set>
#endif

#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__) && defined(__MACH__)
#include <sys/sysctl.h>
#endif

namespace onebit::llama_threads {

inline int hardware_threads() {
    const unsigned n = std::thread::hardware_concurrency();
    return n > 0 ? static_cast<int>(n) : 0;
}

// common_cpu_get_num_physical_cores' fallback when the platform query gives nothing.
inline int fallback_threads() {
    const int n = hardware_threads();
    return n > 0 ? (n <= 4 ? n : n / 2) : 4;
}

// The thread count llama-server uses for `-t` when the value is not positive (common/arg.cpp): the logical
// CPU count, not the physical-core default.
inline int env_nonpositive_threads() {
    return hardware_threads();
}

#if defined(__linux__)
// The physical CPU count as the fork reads it: one unique `thread_siblings` line per core. `sysfs_root`
// lets the host test point at a fixture tree without touching /sys.
inline int physical_cores_linux(const std::string & sysfs_root = "") {
    std::unordered_set<std::string> siblings;
    for (uint32_t cpu = 0; cpu < UINT32_MAX; ++cpu) {
        std::ifstream f(sysfs_root + "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                        "/topology/thread_siblings");
        if (!f.is_open()) break;
        std::string line;
        if (std::getline(f, line)) siblings.insert(line);
    }
    return siblings.empty() ? 0 : static_cast<int>(siblings.size());
}
#endif

#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
// The fork's hybrid CPU check (common/common.cpp): efficiency cores are skipped for lockstep threading.
inline bool hybrid_cpu() {
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__("movq\t%%rbx,%%rsi\n\t"
            "cpuid\n\t"
            "xchgq\t%%rbx,%%rsi"
            : "=a"(eax), "=S"(ebx), "=c"(ecx), "=d"(edx)
            : "0"(7u), "2"(0u));
    return (edx & (1u << 15)) != 0;
}

inline bool on_efficiency_core() {
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__("movq\t%%rbx,%%rsi\n\t"
            "cpuid\n\t"
            "xchgq\t%%rbx,%%rsi"
            : "=a"(eax), "=S"(ebx), "=c"(ecx), "=d"(edx)
            : "0"(0x1au), "2"(0u));
    return ((eax & 0xff000000u) >> 24) == 0x20;
}

inline int pin_cpu(int cpu) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    return pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
}

inline int count_math_cpus(int n_cpu) {
    int result = 0;
    for (int cpu = 0; cpu < n_cpu; ++cpu) {
        if (pin_cpu(cpu)) return -1;
        if (on_efficiency_core()) continue;
        ++cpu;  // hyperthreading is not useful for linear algebra
        ++result;
    }
    return result;
}
#endif

// common_cpu_get_num_math() at the fork pin: physical cores, except on x86-64 Linux hybrid CPUs where the
// efficiency cores are excluded.
inline int num_math(const std::string & sysfs_root = "") {
#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
    const long n_cpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_cpu >= 1 && hybrid_cpu()) {
        cpu_set_t affinity;
        if (!pthread_getaffinity_np(pthread_self(), sizeof(affinity), &affinity)) {
            const int result = count_math_cpus(static_cast<int>(n_cpu));
            pthread_setaffinity_np(pthread_self(), sizeof(affinity), &affinity);
            if (result > 0) return result;
        }
    }
#endif
#if defined(__linux__)
    if (const int cores = physical_cores_linux(sysfs_root); cores > 0) return cores;
#elif defined(__APPLE__) && defined(__MACH__)
    int cores = 0;
    size_t len = sizeof(cores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &cores, &len, nullptr, 0) == 0 && cores > 0) return cores;
    len = sizeof(cores);
    if (sysctlbyname("hw.physicalcpu", &cores, &len, nullptr, 0) == 0 && cores > 0) return cores;
#elif defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__)
    DWORD buffer_size = 0;
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &buffer_size) ||
        GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
        std::vector<char> buffer(buffer_size);
        if (GetLogicalProcessorInformationEx(
                RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()),
                &buffer_size)) {
            int cores = 0;
            PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info =
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
            while (buffer_size > 0) {
                if (info->Relationship == RelationProcessorCore) cores += static_cast<int>(info->Processor.GroupCount);
                buffer_size -= info->Size;
                info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(
                    reinterpret_cast<char *>(info) + info->Size);
            }
            if (cores > 0) return cores;
        }
    }
#endif
    return fallback_threads();
}

// The fork's `-t` handler for a value from LLAMA_ARG_THREADS: a positive integer is used as is; zero or a
// negative value becomes std::thread::hardware_concurrency() (common/arg.cpp); an unparsable value behaves
// as if the variable were absent here (llama-server would reject it at startup).
inline int from_env(const char * raw, const std::string & sysfs_root = "") {
    if (raw != nullptr && *raw != '\0') {
        char * end = nullptr;
        const long v = std::strtol(raw, &end, 10);
        if (end != raw && end != nullptr && *end == '\0') {
            if (v > 0) return static_cast<int>(v);
            const int logical = env_nonpositive_threads();
            if (logical > 0) return logical;
        }
    }
    return num_math(sysfs_root);
}

inline int default_threads(const std::string & sysfs_root = "", const char * env_threads = nullptr) {
    return from_env(env_threads != nullptr ? env_threads : std::getenv("LLAMA_ARG_THREADS"), sysfs_root);
}

}  // namespace onebit::llama_threads
