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

# Windows x64 CPU preview

This standalone tester builds a small executable from the engine's GGUF metadata reader and its pinned llama.cpp CPU backend. It can run a tensor calculation, inspect model metadata and generate a raw text completion. It does not implement the full 1bit server, Lemonade routing, GPU acceleration or ONNX. It needs no service, account or model download for the self-test.

## Build from the engine root

Use a recent MinGW-w64 x64 C++ compiler, CMake 3.24 or newer, Ninja and Git. On Windows use a MinGW-w64 shell with the native x64 tools on PATH. This directory has its own CMake project. It does not change the main engine's GCC requirement.

```sh
git submodule update --init third_party/llama.cpp
cmake -S tools/windows-preview -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-win --target 1bit-preview --parallel 4
ctest --test-dir build-win --output-on-failure
```

To cross-compile from Linux, configure an empty build directory with the following command instead. Use the equivalent compiler names on your distribution.

```sh
cmake -S tools/windows-preview -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_C_COMPILER=x86_64-w64-mingw32-gcc-posix \
  -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++-posix \
  -DCMAKE_RC_COMPILER=x86_64-w64-mingw32-windres
cmake --build build-win --target 1bit-preview --parallel 4
```

To run the CTests on Linux, add `-DCMAKE_CROSSCOMPILING_EMULATOR=wine64` (or `wine`) to the configure command, then run `ctest --test-dir build-win --output-on-failure`. Let the tests share one Wine prefix and one `wineserver`; a sandbox that kills its process group on exit takes the shared `wineserver` down with it, so tests running in parallel then fail at random. CI does this in [`windows-preview.yml`](../../.github/workflows/windows-preview.yml) and uploads `1bit-preview.exe` with its SHA-256 as the `1bit-preview-windows-x64` artifact.

## Test on Windows

Run PowerShell in the directory containing the executable. Use a trusted local decoder-only model for the last three commands. Start with a simple ASCII path. The example prompt is a raw completion without a chat template.

```powershell
Get-FileHash .\1bit-preview.exe -Algorithm SHA256
.\1bit-preview.exe --version
.\1bit-preview.exe --self-test
$LASTEXITCODE
$model = 'C:\models\Qwen3-0.6B-Q4_K_M.gguf'
Get-FileHash $model -Algorithm SHA256
.\1bit-preview.exe inspect $model
.\1bit-preview.exe generate $model "The capital of France is" 12
```

A successful self-test prints `PASS CPU dot product = 20` and exits 0. Inspection should print the GGUF architecture. Repeat generation twice and compare text. The maximum completion is 128 tokens and the prompt plus completion must fit 512 tokens. A greedy continuation can be wrong even when the executable works.

Report the Windows build, CPU, source revision, executable hash, model identifier and hash if used, exit codes and first failure. Say whether the machine ran Windows directly or used Wine. Keep usernames, local paths and private prompts out of public logs. The preview is unsigned. Follow your organization's software policy and keep operating-system protections enabled.

The earlier Windows package was removed in [#431](https://github.com/1bit-MONSTER/engine/pull/431). This experiment uses the current fork pin and a separate build target. [Platform test instructions](../../docs/platform-testers.md) explain how to contribute results.
