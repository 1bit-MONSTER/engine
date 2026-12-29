<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# 1bit on Windows x64 (engine#3883)

`1bit.exe` is the engine itself, `serve` included, cross-built on Linux with MinGW-w64 GCC 16. The engine needs
GCC 16 for `std::simd`, and Ubuntu's MinGW is older, so the toolchain is Fedora 44's mingw64 packages. They are
pinned by sha256 in `mingw-fc44.lock` and unpacked without root. Lemonade runs this binary as its `onebit` backend
(the 1bit-MONSTER/lemonade fork).

## Build, test, package

```bash
tools/windows/fetch-mingw.sh ~/mingw          # the pinned toolchain -> ~/mingw/root
export ONEBIT_MINGW_ROOT=~/mingw/root ONEBIT_WINE=$(command -v wine)
cmake -S . -B build-win -G Ninja -DCMAKE_TOOLCHAIN_FILE=tools/windows/mingw-gcc16.cmake -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=ON -DONEBIT_SD=OFF -DONEBIT_LLAMA_VULKAN_DL=ON -DVulkan_GLSLC_EXECUTABLE=$(command -v glslc)
cmake --build build-win --target onebit
tools/windows/wine-ctest.sh build-win -j8      # the Windows CTests under Wine
tools/windows/package-zip.sh build-win ~/mingw/root out   # out/1bit-windows-x64.zip + .sha256
```

`.github/workflows/windows-serve.yml` runs the same steps and uploads the zip as the `1bit-windows-x64` artifact.

## What is in the zip, and what is not

- `1bit.exe` sits beside the DLLs it imports and loads: `ggml-base.dll`, `ggml.dll`, `libllama.dll`, the
  `ggml-cpu-*.dll` variants (the loader picks the best one for the CPU) and `ggml-vulkan.dll`. The C++ runtime,
  winpthreads and PCRE2 are linked statically.
- There is no `vulkan-1.dll`. The GPU driver installs the Vulkan loader. Without one, `--device vulkan` refuses
  with "registered no device", and the CPU serves.
- `LICENSE` and `NOTICE` cover the engine. `licenses\` holds the licence of every component linked into these files.

## Routes on Windows

- **`--device auto` is the CPU.** The earned-family switch (Intel Arc to Vulkan, engine#4991) is off on Windows
  (`vulkan_earned_for_device`, Platform::Windows) until a measured Windows row earns it.
- **`--device vulkan` works when asked for explicitly.** It runs the in-binary `llama-serve` with
  `ggml-vulkan.dll`.
- **`--print-backend`** prints the plan Lemonade's onebit backend runs: argv[0] is this `1bit.exe` by its
  absolute path, then `llama-serve ... --ngl 0` on the CPU. Each argv element is one argument, and the launcher
  quotes it (tests/windows_print_backend_test.py).
- **Linux-only routes** (NPU, HRX, Loom, `--pm`) are refused or absent. Their unit tests are disabled in a Windows
  configuration only (CMakeLists.txt, end of file).

## CUDA on Windows: not built here

ggml-cuda on Windows needs MSVC (cl.exe, the Windows SDK) and the CUDA toolkit for Windows (nvcc, cudart,
cuBLAS). nvcc does not support MinGW as its host compiler. It would be a native Windows build (a windows-latest
runner, or an MSVC box) of `-DONEBIT_LLAMA_CUDA_DL=ON`, producing `ggml-cuda.dll` beside this `1bit.exe`. The
cuBLAS / cudart DLLs either ship beside it under NVIDIA's redistribution terms or come from an installed toolkit.
The engine itself needs C++26 `std::simd`, and whether MSVC's STL has it was not checked here. If it does not,
the dll would come from a ggml-only MSVC build loaded by this MinGW `1bit.exe`, which ggml's C ABI makes possible.
That cross-toolchain load is untested.
