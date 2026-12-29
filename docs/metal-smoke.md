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

# Apple Metal tester handoff

Use a Mac with Xcode's Metal compiler, CMake, Python 3 and curl. Initialize the engine's pinned submodules. Use a fresh build directory and a small local GGUF. For a build that launches a child server, put a compatible llama-server on PATH or set ONEBIT_LLAMA_SERVER to its absolute path.

```sh
git rev-parse HEAD
git submodule status third_party/llama.cpp
xcrun -f metal
scripts/metal-smoke.sh --engine . --build build-metal --model /path/to/tiny.gguf
echo "smoke exit $?"
```

The smoke ignores GGML_BACKEND_PATH and checks the module next to 1bit. It requests the same metal,cpu order from the running server and the launch planner. A Mach-O bundle can have a .so suffix. The script also accepts .dylib, following the lookup order in app/serve.cpp.

| Exit | Interpretation |
|---|---|
| 0 | The module registered a device, the live and dry-run decisions selected Metal, and both the plan and /v1/models reported metal. |
| 1 | A check failed. Include the first failing arm and its diagnostic. |
| 2 | Incomplete or invalid invocation. A CPU launch after a Metal decision means the serving path is still missing. |

At the initial engine revision f929047f0, route_device_name(Metal) returns an empty string and route_device falls back to CPU. On a host with a working module, a successful CPU launch therefore yields an incomplete result. A positive simulated test is a check of the script only.

Share the engine and fork revisions, Apple chip, macOS version, module size, model identifier, exit code, and the lines for arms 3–5. Check logs for private paths or model details before sharing. A route report alone proves neither GPU execution nor numerical agreement. For a subsequent inference experiment, capture device placement and compare fixed inputs against CPU. Record cold startup separately from warmed prefill and decode.

## Research behind the checks

The April 2026 ZINC study *Why cold-CLI benchmarks lie about Apple Silicon LLM prefill* describes how process startup and mapped weights can dominate a short prompt. The Colibri M5 Max performance report tracks workload settings and fallback alongside throughput. For a follow-up, keep one server resident per backend, record prompt length, model hash, cache state and offloaded layers, then report first-request time separately from warm prefill and decode. See [Apple Metal and MLX](https://github.com/1bit-MONSTER/engine/wiki/Apple-Metal-and-MLX) for context. Prior measurements do not establish performance on this revision.
