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

# Help test 1bit on your hardware

Pick one row and reply on [engine #3883](https://github.com/1bit-MONSTER/engine/issues/3883). Please report a failed build or a CPU fallback too. The first reproducible failure is enough to start a collaboration.

| Host | Start here | Useful evidence |
|---|---|---|
| Windows 10 or 11 x64 | [Standalone CPU preview](../tools/windows-preview/README.md) | Build, run the model-free self-test, then try a local decoder-only GGUF. Report CPU, Windows build and exit code. |
| Apple Silicon | [Metal smoke](metal-smoke.md) | Report the module, selected route, planned device and live device. A Metal choice can still launch CPU. |
| Linux with NVIDIA | [CUDA smoke](cuda-tester.md) | Report toolkit, driver, GPU, model precision, offloaded layers and the paired CPU and CUDA result. |

## Native Windows result

On Windows x64 build 26300.9974 with an Intel Core i9-12900HK, the CPU preview from
`8c177fedd702` returned 20 on two dot-product self-tests. It identified a Qwen3-0.6B
Q4_K_M GGUF as `qwen3`. Two greedy runs of “The capital of France is” with a 12-token
limit produced byte-identical output beginning with “Paris”. A missing model and
an overlong prompt returned exit code 1. Invalid token counts returned 2.

This covers the standalone CPU preview. Windows server and GPU execution remain untested.
For replication, the GGUF SHA-256 was
`ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`.

## Prepare a checkout

Use the revision linked in the testing invitation. From the root of a fresh checkout record `git rev-parse HEAD` and `git submodule status third_party/llama.cpp` after initializing submodules. The Windows target needs only the pinned llama.cpp submodule. For the full engine use the [source build prerequisites](install.md). Apple and NVIDIA smoke scripts build the engine, so use GCC and G++ 16 or newer with C++26 support, CMake 3.24 or newer and the relevant GPU toolchain. Apple Clang alone cannot currently configure the root project. Record missing dependencies or unavailable submodules instead of changing pins.

Use a trusted local model. Keep the smoke test on a private development machine. A successful compile, a GPU visible in the device list, a model placed on the GPU and a correct answer are separate observations. Record only the steps you actually ran.

## Paste a short report

```text
Platform and OS build
CPU, GPU and memory
Compiler and GPU toolchain versions
Engine and llama.cpp revisions
Model name, quantization and SHA-256 if used
Command with local paths removed
Last successful step and first failing step
Exit code and relevant diagnostic or evidence line
Can you rerun a follow-up patch?
```

Remove credentials, local paths, private prompts, hostnames and identifying details. Please do not upload models or full logs. For security issues follow [SECURITY.md](../SECURITY.md) instead of posting publicly.
