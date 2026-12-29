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

# CUDA tester handoff for engine #3883

The Linux ggml CUDA module is opt-in. Use a fresh build and a single-file, instruct-tuned Q6_K or Q8_0 GGUF that supports at least 8192 context tokens. Include its quantization in the filename. Keep only the intended NVIDIA card visible and record its index and compute capability.

```bash
set -o pipefail
git rev-parse HEAD
git submodule status third_party/llama.cpp
bash scripts/cuda-smoke.sh --engine "$PWD" --build build-cuda-test --model /path/to/model-Q6_K.gguf |& tee cuda-smoke.log
```

Share the commit IDs, host and toolchain lines, module and route checks, and the final `cuda-evidence` line. Review the log for local paths before sharing. On failure, include the arm number and the first diagnostic. Keep the model and raw prompt logs local.

Arm 6 records three requests per case after priming. The CPU and CUDA arms request 8192 tokens to accommodate the 3600-word needle. Both must run natively, and the CUDA child must report a positive GPU layer count and CUDA model memory. It reports partial placement as a fraction. The test checks all nine answers against the CPU golden. The in-process chat endpoint omits logprobs and clears its memory between requests. This test cannot establish same-top-1, actual KV reuse, full GPU residency or decode throughput. Leave default routing unchanged.

## Why the measurements stay separate

The June 2026 ZINC CUDA prefill plan pinned a dense Qwen3.5-9B Q4_K_M artifact and described a mix of attention and recurrent layers. The September NVIDIA and ZINC report at revision `c50b4add` recorded 167–173 decode tokens/s on an RTX 5090 for that model family, with only five prefill tokens. Those historical observations motivate pinning the model digest, keeping prompt lengths visible and separating prefill from decode. They do not qualify this engine's CUDA module. For a performance follow-up, record cold and warm prefill at fixed prompt lengths separately from generated-token counts and decode time.

Source documents are `MULTI_HOUR_EFFORT_20_CUDA_QWEN35_9B_PREFILL.md` and [NVIDIA and ZINC](https://github.com/1bit-MONSTER/engine/wiki/NVIDIA-and-ZINC). The current route is implemented in [serve.cpp](../app/serve.cpp) and [llama_inproc.cpp](../app/llama_inproc.cpp). The [compile workflow](../.github/workflows/cuda-compile.yml) covers a CPU-only build and no-device behavior.
