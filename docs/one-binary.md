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

# One binary, whole box

One binary per OS. Every GPU backend is a run-time-loadable ggml module that sits beside `1bit`, and the
binary uses whatever the box can supply, in a fixed priority order. There is no second server per backend and
no per-backend build of the engine.

This page is the state of that plan: which routes exist, which of them are **on by default today**, how a route
earns real traffic, and every row that has been measured so far. The flags themselves are in
[serve.md](serve.md); the Loom gate in [loom-route.md](loom-route.md#gate); the
HRX runtime in [hrx.md](hrx.md).

## The routes, and what they do by default

| # | route | mechanism | shipped default |
| --- | --- | --- | --- |
| 1 | **Loom** | `loom-serve` behind `1bit serve`; a model is routed only when `config/loom-routes.json` has an entry matching that file's `gguf_sha256` and size (`app/loom_route.h`) | **ON for 21 model files** — Qwen2.5-Coder 1.5B/7B, Qwen2.5-0.5B, Qwen3 0.6B/1.7B/4B/4B-2507/8B, Qwen3.5 0.8B/4B/9B, Qwen3.8-27B, Qwen3-VL 4B/8B, Qwen4-35B-A3B, Inkling-2-Mini, Mellum2.1-12B, Spark-X2.5-4B, Granite-3.1-1B, SmolLM3-3B, Phi-3.5-mini. Every entry carries its gate link in the `gate` field; **any other file does not take this route** |
| 2 | **HIP / HRX** | the fork's ggml, with `libggml-hrx.so` as a ggml **backend module** loaded at run time (`ggml_backend_load_all()`) | **ON** (`ONEBIT_LLAMA_HRX_DL`), so the engine builds for dynamic backends; the HRX module itself needs the HRX tree (`ONEBIT_HRX`, **OFF**), otherwise the build has its CPU modules only |
| 3 | **Vulkan** | `libggml-vulkan.so` as the same kind of module, nothing Vulkan linked into `1bit` | **explicit-only** (`ONEBIT_LLAMA_VULKAN_DL`, **OFF**) — `GET /v1/route` reports `vulkan: true, vulkan_earned: false` until an operator names it in `--route-order` |
| 4 | **CPU** | the fork's CPU ggml, compiled into `1bit` and used in-process by `1bit llama-serve` (`ONEBIT_LLAMA_INPROC`, **ON**) | **ON**, and the always-present floor — with the DL build it picks from per-microarchitecture CPU modules at run time (`GGML_CPU_ALL_VARIANTS`) instead of `-march=native`. Since [#4392](https://github.com/1bit-MONSTER/engine/pull/4392) (merged 12-13) `1bit serve` handles a GGUF **in this process**: the route logs which path it took, and `--llama-child` restores the fork's `llama-server` child for one release |
| 5 | **CUDA** | `libggml-cuda.so` as the same kind of module, nothing CUDA linked into `1bit` | **OFF** (`ONEBIT_LLAMA_CUDA_DL`, default OFF) and unranked: `GET /v1/route` reports `cuda` (the module registered an NVIDIA device) and `cuda_earned: false` until a measured tok/s + same-top-1 row lands, and an operator names it in `--route-order` ([#4420](https://github.com/1bit-MONSTER/engine/pull/4420)). The module build and its clean no-device load are proved in CI ([#4406](https://github.com/1bit-MONSTER/engine/pull/4406), [#4412](https://github.com/1bit-MONSTER/engine/pull/4412)); `--device cuda` (and a `--route-order` that picks it) launches this binary's in-process `llama-serve --ngl 999` once a device registered. The [tester handoff](cuda-tester.md) covers the evidence to collect. The day-one proof script `scripts/cuda-smoke.sh` (arms 1-6, [#4533](https://github.com/1bit-MONSTER/engine/pull/4533)) is in the tree and has not run: there is no NVIDIA box on the fleet, so hardware proof waits for a 5090-class rental while no-hardware work continues. Roadmap P4 in [#3883](https://github.com/1bit-MONSTER/engine/issues/3883) |
| 6 | **Metal** | `libggml-metal.dylib` as the same kind of module, built by a macOS build of this tree (**not** a link into `1bit`) | **OFF** (`ONEBIT_LLAMA_METAL_DL`) and unranked: the option refuses at configure time on a host with no Metal rather than producing a binary without the module ([#4416](https://github.com/1bit-MONSTER/engine/pull/4416)), the route slot is in the order and names itself when skipped ([#4414](https://github.com/1bit-MONSTER/engine/pull/4414)), and the macOS compile row ([#4408](https://github.com/1bit-MONSTER/engine/pull/4408)) is **disabled until this repo can schedule a hosted macOS runner** — so no row here has ever run on Apple hardware. The day-one proof script `scripts/metal-smoke.sh` (arms 1–5, [#4472](https://github.com/1bit-MONSTER/engine/pull/4472)) is in the tree and has not run either: the owner parked hardware proof until an Apple box is rented (~12-30) while no-hardware work (the CPU contract test `tests/metal_smoke_test.sh`, docs, the script itself) continues |

The three GPU routes carry one cost between them, and it is why routes 2 and 3 are not both on by default:
`GGML_BACKEND_DL` makes `ggml-cpu` a module too, so the binary only works when the modules sit **beside** it,
and `GGML_NATIVE` cannot be used with it (`ggml-cpu/CMakeLists.txt:417` refuses the pair). The DL build trades
the native CPU build for ggml's own answer — per-microarchitecture CPU modules chosen at run time from the
host's features — which is also the only shape safe to ship to unknown hardware.

Other backend options, all **OFF** and all for a reason:

| option | what it would add |
| --- | --- |
| `ONEBIT_HRX` | the separate HRX `llama-server` and its Lemonade wiring — the sidecar the in-process route replaces |
| `ONEBIT_SD_HIP` | stable-diffusion.cpp's HIP backend (image generation) |
| `ONEBIT_LAYA_GGML` | Laya on HRX as the router's scorer |
| `ONEBIT_NPU`, `ONEBIT_NPU_ACCEL` | the NPU lane, against the closed-source NPU runtime — separate stack, see [npu.md](npu.md) |

`ONEBIT_HRX_BUILD_TESTS` is **ON** ([#4355](https://github.com/1bit-MONSTER/engine/pull/4355)), but the suites it
configures exist only in the **linked** configuration: the fork puts its whole HRX test block behind
`if (TARGET ggml-hrx AND NOT GGML_BACKEND_DL)` (`third_party/llama.cpp/tests/CMakeLists.txt:845` at the pin this
page is written against, `bc433d265`), because with DL on `ggml-hrx` is a module and CMake will not link a module
into a test executable: at that pin **26** `target_link_libraries(... ggml-hrx)` lines sit inside the guarded block,
and the count moves whenever the submodule moves. So the default build does not
produce those rows. [#4399](https://github.com/1bit-MONSTER/engine/pull/4399) is merged and says so at configure
time — *"ONEBIT_HRX_BUILD_TESTS is ON, but the HRX suites are not built in the dynamic-backend configuration …
Configure with `-DONEBIT_LLAMA_HRX_DL=OFF` to get test-hrx-ops and hrx-ops-test"* — instead of the
`ninja: error: unknown target 'test-hrx-ops'` that reads like a typo.

## How a route is earned

An option that is off does not become on because the code works, and a route that *can* run does not get
traffic because it is runnable: serve names the route it skipped and why, and keeps skipping it. A route earns
traffic when a measured row says it is at least as good as the route it would displace:

- **accuracy, same instrument as the route it is compared against** (route bar, orchestrator ruling 12-12).
  Per-position `same-top-1` against the CPU route's output on the same prompts must be **>= the HIP route's
  score on those prompts minus 2 points**, and **PPL within 1 %**. The 2-point allowance exists because HIP is
  the shipped default and sits on the measured floor of a differently-compiled CPU — the floor on that harness
  is ~85.6 %, HIP scores 88.02 % — so a route that cannot come within 2 points of HIP is not a drop-in for it.
- **a tok/s row, on the same prompts and the same model bytes.** Accuracy alone never promotes a route, and
  speed alone never does either.
- **quants are held to a different bar:** same-top-1 **>= 95 %** against full precision, with **mean KLD
  (nat/token)** recorded beside every row so the table can be read without re-running it —
  [#3904](https://github.com/1bit-MONSTER/engine/issues/3904) is the shape of such a table.
- **Loom adds one rule of its own** because it reports no logprobs: agreement with the CPU arbiter, counting
  only splits that are not near-ties, with KLD reported as "cannot tell" rather than filled in
  ([loom-route.md](loom-route.md#gate)).

Every row is void without proof that each arm ran on the hardware it claims: an arm whose log does not show
`layer 0 assigned to device …` cannot be compared, and an unprovable 82.81 % is exactly how that rule was
found.

## Measured rows so far

| row | result | where |
| --- | --- | --- |
| HIP vs CPU, same-top-1 (24 prompts × 24 tokens, per position) | **88.02 %** (87.50 % counting only non-near-tie splits) | [#3847](https://github.com/1bit-MONSTER/engine/issues/3847#issuecomment-7659872534) |
| Vulkan vs CPU, teacher-forced (KLD / same-top-1) | **0.009318 at 0.6B, 0.006000 at 4B — 1.03× and 1.02× the CPU-vs-CPU floor, against HIP's 1.63× and 1.46×; same-top-1 94.61 % / 96.77 % vs HIP's 93.58 % / 95.59 %** — at the floor, not below it, so the route is **undecided**, and it stays explicit-only because a 1.5× cap cannot fire while HIP is only 1.46–1.63× the floor | [#3847](https://github.com/1bit-MONSTER/engine/issues/3847#issuecomment-7663301332) |
| HIP (HRX) vs CPU, teacher-forced on a 35B MoE (KLD / same-top-1) | **Qwen4-35B-A3B Q4_K_M: mean KLD 0.026253, 1.06× the CPU-vs-CPU floor (0.024667); same-top-1 92.75 % vs the floor's 93.16 % (−0.42 points, about one standard error); PPL ratio 1.0017, within the 1 % bar** — `llama-perplexity --kl-divergence` on wiki.test.raw (`-c 512 -b 512 -ub 512 --chunks 16`, the hw-gate kld method), split GGUF sha256 `d37d1909…` + `419b9385…`, llama.cpp `21d201d7` + hrx-system `08f529eb` (the shipped `1bit` 87932a33 pins); placement 5,376 nodes with 6 off HRX, all by design. The free-running 61 % on the same model was compounding divergence, not a bad op | [#3847](https://github.com/1bit-MONSTER/engine/issues/3847#issuecomment-7670738552) |
| HRX in-process, device placement | **29/29 layers on HRX0** with `libggml-hrx.so` beside the binary, 1.0 s to listen, all four endpoints answering; with DL off the same binary put 29/29 on the CPU and `GGML_BACKEND_PATH` did nothing | [#4125](https://github.com/1bit-MONSTER/engine/pull/4125), [#4358](https://github.com/1bit-MONSTER/engine/pull/4358) |
| Vulkan module, build and load | `libggml-vulkan.so` built as a module and `1bit llama-probe` lists `Vulkan0` with nothing Vulkan linked into the engine (strixhalo 8060S, RADV/Mesa 26.0.8, Vulkan 1.4.335) | [#4362](https://github.com/1bit-MONSTER/engine/pull/4362) |
| CUDA, build only | the pinned fork compiles with `GGML_CUDA=ON` on a CPU runner | [#4328](https://github.com/1bit-MONSTER/engine/pull/4328) |
| CUDA module, build and clean no-device load | `libggml-cuda.so` built as a `GGML_BACKEND_DL` module beside the loader, `llama-cli` links no CUDA library and loads it with a clean "no CUDA-capable device is detected" | [#4412](https://github.com/1bit-MONSTER/engine/pull/4412) |
| CUDA route slot | `/v1/route` publishes `cuda` / `cuda_earned`; the three-way refusal names module / sanity / registered device; `--route-order cuda,cpu --print-backend` plans `"device":"cuda"` (in-process `llama-serve --ngl 999`) once a device registers | [#4420](https://github.com/1bit-MONSTER/engine/pull/4420), [#4601](https://github.com/1bit-MONSTER/engine/pull/4601) |
| quant ladder vs full precision, same-top-1 / mean KLD | Qwen4-35B-A3B: UD-Q4_K_XL 91.86 % / 0.0413 · UD-Q8_K_XL 93.95 % / 0.0186 · Q4_K_M 87.97 % / 0.0867 · UD-Q2_K_XL 86.01 % / 0.1161 | [#3904](https://github.com/1bit-MONSTER/engine/issues/3904) |

Reading the table: **one route has earned traffic, and it earns it per model file.** Loom serves the 21 entries
in `config/loom-routes.json`, each one gated and linked; every other model runs HIP through HRX where the build has that module, and CPU
otherwise. Vulkan is not behind on fidelity: scored teacher-forced it sits at the
CPU-vs-CPU floor and ahead of HIP, and it stays explicit-only only because the rule cannot separate it from HIP
yet — undecided, not refused. The free-running 82.81 % (73.26 %) that this row used to carry measured
**compounding divergence** (one flipped token changes every token after it), not per-token fidelity, which is what
KLD is for; the same instrument reported a floor of 85.6 % and moved a point when conditioned on confidence. CUDA and Metal have no measured row at all: CUDA is build-only, Metal is wired and unexecuted (see below). A model that is not in
the Loom table gets the same binary and the same routes, minus Loom — it goes to the fork's `llama-server`
route in-process ([#4392](https://github.com/1bit-MONSTER/engine/pull/4392), merged 12-13; `--llama-child` is the
one-release fallback).

## What this page does not cover

- **The NPU lane.** It has its own runtime and its own packs ([npu.md](npu.md)); it is not a ggml backend
  module and not part of this route order.
- **CUDA and Metal as working routes.** Neither is in a shipped build and neither appears in the tables above
  until it has a measured row. For CUDA that is a statement about *execution*, not wiring: the module build and its
  clean no-device load ([#4412](https://github.com/1bit-MONSTER/engine/pull/4412)) and the route slot
  ([#4420](https://github.com/1bit-MONSTER/engine/pull/4420), [#4601](https://github.com/1bit-MONSTER/engine/pull/4601))
  are merged, `scripts/cuda-smoke.sh` is ready for the rented hour — but no model has ever run on an NVIDIA device on
  this fleet, which is why no number appears here. For Metal that is now a statement about *execution* rather than about wiring:
  the route slot, the `ONEBIT_LLAMA_METAL_DL` option and a compile-plus-linkage row are all merged, the last one
  disabled because hosted macOS runners do not start for this repo. So Metal is **wired, documented, and refused**
  without a Metal device — and nothing has ever built or loaded it, which is exactly why no number for it appears
  anywhere on this page. Both halves stay on the roadmap in [#3883](https://github.com/1bit-MONSTER/engine/issues/3883)
  (CUDA as P4, Metal as P5): a route that is "in play" is a route with a lane measuring it, not one this page may
  quote a number for.
- **Which Loom program a given model uses, and how it is gated.** [loom-route.md](loom-route.md) owns that.
