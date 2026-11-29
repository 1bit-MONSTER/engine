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
# Credits

The short thanks is in the [README](../README.md#thank-you). Every third-party copyright and license is listed in
[NOTICE](../NOTICE).

## How to credit

Credit is welcome and, for the code, required: the Apache-2.0 license keeps the copyright
notices and the [NOTICE](../NOTICE) file with every copy. Three lines are enough:

```
1bit engine - https://github.com/1bit-MONSTER/engine - Copyright 2026 bong-water-water-bong - Apache-2.0
```

[CITATION.cff](../CITATION.cff) carries the same in citation form (GitHub shows it under
"Cite this repository"). If you build on a specific piece, name the file or the pull request it
came from; the history is public.

## What the engine is built on

The repositories this engine is built on, in order of importance:

| # | Repository | What it gives this engine | License |
|---|---|---|---|
| 1 | [amd/xdna-driver](https://github.com/amd/xdna-driver) | The XDNA 2 NPU kernel driver (`amdxdna`) the NPU engine runs on | GPL-2.0 (driver) |
| 2 | [Xilinx/XRT](https://github.com/Xilinx/XRT) | AMD's NPU runtime and its API, where the engine's NPU work started | Apache-2.0 (userspace) |
| 3 | [Xilinx/mlir-aie](https://github.com/Xilinx/mlir-aie) | IRON and aiecc: how our own NPU kernels are written and compiled | Apache-2.0 WITH LLVM-exception |
| 4 | [Xilinx/llvm-aie](https://github.com/Xilinx/llvm-aie) | Peano, the C++ compiler for the NPU's AI Engine cores | Apache-2.0 WITH LLVM-exception |
| 5 | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF inference on the Radeon iGPU through HRX (AMD's tested pair), and on the CPU | MIT |
| 6 | [ROCm/hrx-system](https://github.com/ROCm/hrx-system) (our fork [1bit-MONSTER/hrx-system](https://github.com/1bit-MONSTER/hrx-system) carries two commits) | HRX, AMD's HIP Runtime Extended, behind the HRX0 device, and its Loom compiler | Apache-2.0 |
| 7 | [ROCm/hrx-loom-library](https://github.com/ROCm/hrx-loom-library), [loom-fun/loom-skills](https://github.com/loom-fun/loom-skills), [loom-fun/weaver](https://github.com/loom-fun/weaver) | Loom: the kernel corpus for the HRX Loom compiler, and the tools and model cards for writing, tuning and serving Loom model programs on Strix Halo, where the GPU route is moving (in progress, [#3156](https://github.com/1bit-MONSTER/engine/issues/3156)) | MIT |
| 8 | [torvalds/linux](https://github.com/torvalds/linux) | The kernel, with `amdxdna` and `amdgpu` in-tree | GPL-2.0 WITH Linux-syscall-note |
| 9 | [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | Every model's `tokenizer.json`, byte-exact, behind our C ABI | Apache-2.0 |
| 10 | [NandhaKishorM/laya](https://github.com/NandhaKishorM/laya) | The router that decides where each request runs | Apache-2.0 |
| 11 | [ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM) | The Q4NX NPU model format and its models on Hugging Face (`FastFlowLM/*-NPU2`), which the engine's NPU route runs on its own kernels | MIT |
| 12 | [antirez/ds4](https://github.com/antirez/ds4) (DwarfStar) | **removed from the engine** (owner 2026-11-01, out of the tree 2026-11-02): antirez's CUDA kernels through a HIP shim plus hipBLAS are not our HIP kernels, and `--device ds4` now says it is gone. The fork [1bit-MONSTER/ds4](https://github.com/1bit-MONSTER/ds4) stays in the open as the reference for that work | MIT |

Also built on [nlohmann/json](https://github.com/nlohmann/json) (MIT)
and [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) (MIT).

Every third-party copyright and license is listed in [NOTICE](../NOTICE). Each project keeps its
own license; nothing here relicenses anyone's work.
