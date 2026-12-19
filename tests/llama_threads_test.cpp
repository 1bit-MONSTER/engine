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

// app/llama_threads.h (engine#3848 follow-up): the in-process route must default to the same CPU thread
// count as the llama-server child (common_cpu_get_num_math: physical cores; LLAMA_ARG_THREADS wins).
// This row checks the fake-sysfs core walk and the env rule without a model or a device; the live
// equality against the child's own `llama threadpool init, n_threads = N` line is in
// tests/inproc_default_test.sh.

#include "llama_threads.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

static int failures = 0;

static void expect(const char * what, int got, int want) {
    if (got != want) {
        ++failures;
        std::printf("FAIL %s: got %d, want %d\n", what, got, want);
    } else {
        std::printf("ok   %s (%d)\n", what, got);
    }
}

int main() {
    const int hw = onebit::llama_threads::hardware_threads();
    expect("hardware_threads is positive", hw > 0 ? 1 : 0, 1);
    expect("LLAMA_ARG_THREADS=7 wins", onebit::llama_threads::from_env("7"), 7);
    if (hw > 0) {
        expect("LLAMA_ARG_THREADS=0 is llama-server's hardware_concurrency", onebit::llama_threads::from_env("0"),
               hw);
    }

#if defined(__linux__)
    const std::filesystem::path root =
        std::filesystem::temp_directory_path() / ("onebit-llama-threads-" + std::to_string(hw));
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    // Five physical cores: cpu0/1 are siblings, cpu2/3, cpu4/5, cpu6/7, cpu8/9; cpu10 is absent.
    for (int cpu = 0; cpu < 10; ++cpu) {
        const auto dir = root / "sys/devices/system/cpu" / ("cpu" + std::to_string(cpu)) / "topology";
        std::filesystem::create_directories(dir, ec);
        std::ofstream f(dir / "thread_siblings");   // file-create-ok: the test's own fake-sysfs fixture, in a temp dir this test creates and removes
        f << (cpu / 2) * 2 << "-" << (cpu / 2) * 2 + 1 << "\n";
    }
    expect("fake sysfs: 10 logical CPUs / 5 sibling pairs = 5 physical cores",
           onebit::llama_threads::physical_cores_linux(root.string()), 5);
    expect("LLAMA_ARG_THREADS=7 still wins over the core walk", onebit::llama_threads::from_env("7", root.string()), 7);
    if (hw > 0) {
        expect("LLAMA_ARG_THREADS=0 still uses hardware_concurrency over the core walk",
               onebit::llama_threads::from_env("0", root.string()), hw);
    }
    bool hybrid = false;
#if defined(__x86_64__) && !defined(__ANDROID__)
    hybrid = onebit::llama_threads::hybrid_cpu();
#endif
    if (!hybrid) {
        expect("unset env: default follows the physical-core walk (not GGML_DEFAULT_N_THREADS=4)",
               onebit::llama_threads::from_env("", root.string()), 5);
        expect("default_threads(root) follows the same walk", onebit::llama_threads::default_threads(root.string(), ""),
               5);
    }
    std::filesystem::remove_all(root, ec);
#endif
    return failures == 0 ? 0 : 1;
}
