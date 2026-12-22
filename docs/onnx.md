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
# ONNX Runtime in-process

`-DONEBIT_ORT=ON` links the distribution's ONNX Runtime into `1bit` and builds two things on top of
it: the `1bit ort-info` probe, which reports the pin and the execution providers this binary really
has, and `libonebit_ep.so`, a **plugin execution provider** that ORT loads by path at run time and
that runs the graph's matmuls through the engine's own kernels.

It is off by default, and CI builds without it: it needs the `libonnxruntime` dev package, and
nothing else in the engine depends on ONNX Runtime. ONNX Runtime is not modified, and the only
constants this repository uses are the ones its public headers declare.

A third ONNX-shaped thing needs none of this: an **ORT GenAI package** (`genai_config.json`, int4
`MatMulNBits` weights) is read by `1bit onnx-info` to plan a repack onto the GGUF route, with no ONNX
Runtime linked and no device opened — [onnx-genai.md](onnx-genai.md). **That route is below this
engine's 95 % same-top-1 bar against F32** on the recorded `Qwen3-0.6B-ONNX` package: **67.941 % ±
0.731 %** with the model config's rope base (`rope_theta = 1000000`) and **85.588 % ± 0.550 %** with
the package graph's baked base (`10000`), on the registry-standard 16 × 512 CPU window; the 95.196 %
ORT-CPU-EP row measures only the repack's own error on the same package. The ORT-linking path below is
what runs a graph *on* ONNX Runtime; that one never loads it.

## The pin

| what | value |
|------|-------|
| package | Ubuntu 26.04 `libonnxruntime1.23` + `libonnxruntime-dev`, `1.23.2+dfsg-6ubuntu1` |
| library | `/usr/lib/x86_64-linux-gnu/libonnxruntime.so.1.23.2` |
| sha256 | `9c8f6112e9dcf09ed4e621a1d0a7b6ba49575c7d09f27a652d24a22c8564b13c` |
| OrtApi | `v23`, negotiated with `OrtGetApiBase()->GetApi(ORT_API_VERSION)` |
| pkg-config | `libonnxruntime` (`-I/usr/include/onnxruntime -lonnxruntime`) |
| licence | MIT, recorded in `NOTICE` (linked at build time, never redistributed) |

The pin is a contract, not a preference: the plugin EP hands ORT a vtable of C function pointers
whose layout is fixed by `ORT_API_VERSION`, so a host built for another version would call through
the wrong offsets instead of failing. `1bit ort-info` prints both numbers, and the version the
headers compile against is checked against the version the loaded library serves.

Same version, our own build: `onnx/build_ort.sh` clones tag `v1.23.2`, patches the one `#include
<cstdint>` GCC 15 needs in `core/common/semver.h`, and installs to `~/vendor/onnxruntime-1.23.2`, so
`pkg-config` finds it by `PKG_CONFIG_PATH` alone — nothing in `onnx/` changes. The MIT notice covers
that build too (see `NOTICE`).

**The distro package is not always usable, and that is worth knowing before blaming a model.** On
Ubuntu 26.04's `libonnxruntime1.23` (the pin above) a session cannot be created at all: the package's
`libonnxruntime.so.1.23` links `libonnx.so.1`, both register the same ONNX schemas, and the process
prints **629 `Schema error: … already registered`** lines and then hangs or dies with
`terminate called without an active exception`. It reproduces on a plain ONNX language model, so it
is the package and not the graph. A build against the pinned/vendored ORT (`scripts/build-onnx.sh`
output, which has no `libonnx` dependency — point `PKG_CONFIG_PATH` at it) runs the same model. The
`ldd` check is one line: `libonnx` in the link is the fault.

## Building it

```bash
sudo apt install libonnxruntime-dev        # 1.23.2 on 26.04
cmake -S . -B build -DONEBIT_ORT=ON
cmake --build build -j"$(nproc)"
./build/1bit ort-info
```

That adds `onnx/` to the build: the probe, `libonebit_ep.so`, and the two tests below. The build
compiles against ORT 1.23's headers, so `-DONEBIT_ORT=OFF` produces a binary with no ORT symbols at
all — the option is a compile-time switch, not a runtime one.

## `1bit ort-info`

```text
onebit ort-info
  ortv    : 1.23.2
  api     : v23 (compile-time ORT_API_VERSION, negotiated above)
  lib     : /usr/lib/x86_64-linux-gnu/libonnxruntime.so.1.23
  builtin : 3
            [0] DnnlExecutionProvider
            [1] XnnpackExecutionProvider
            [2] CPUExecutionProvider
  eproster: 1 (partition order; first EP gets the node, no tie-break)
            [0] CPUExecutionProvider  vendor=Microsoft  device=CPU
```

The two lists answer different questions. `builtin` is what is compiled into the `.so` the loader
found — a distribution build carries DNNL and XNNPACK as well as the CPU EP, so "the CPU EP is the
only provider" is not an assumption this build may make. `eproster` is the `OrtEpDevice` roster, and
its order **is** the partition order: ORT offers a node to each provider in turn and the first one
that returns a kernel gets it, with no tie-break. That is why every integration in this repository
registers its own provider first and the CPU EP last.

## The plugin EP

`libonebit_ep.so` is a shared object ORT loads by path:

```c
api->RegisterExecutionProviderLibrary(env, "onebit_ep", "/path/to/libonebit_ep.so");
```

Registration must happen before the session is created; `GetEpDevices` then returns one
`OrtEpDevice` per hardware device the factory offers, and the caller appends them in the order it
wants nodes partitioned. Unregistering invalidates those handles.

What it claims today, and the four edges ORT enforces on any plugin:

- **Ops.** `ONEBIT_EP_OPS` (default `MatMul`). The rest of the target list — `Gemm`, `Add`,
  `Softmax`, `LayerNormalization`, `RMSNorm`, `Gather` — lands one at a time; anything unclaimed is
  offered to the next provider, so a graph never becomes unrunnable because of this EP.
- **Precision and rank.** float32 only, rank 2 or 3 (`ORT_NOT_IMPLEMENTED` otherwise). No sync
  streams yet: an execution stream request fails cleanly rather than pretending.
- **Data transfer must be non-null.** ORT calls through the vtable unconditionally, so a null
  `CreateDataTransfer` is a call to address 0. The allocator must be `OrtDeviceAllocator` and
  256-byte aligned — MLAS loads assume it, and an arena allocator is refused by name.
- **Teardown.** `ReleaseEpFactory` returns an `OrtStatus*` even though it "cannot fail"; ORT
  dereferences the result when it unloads the library, so returning void crashes at `ReleaseEnv`,
  long after the run that looked fine.

### MatMul on the NPU

With `-DONEBIT_EP_NPU=ON` and `-DONEBIT_NPU_RT_DIR=<dir with npu_rt.cpp and npu_rt_api.cpp>`, the
same MatMul kernel calls the NPU through the forward route's `I8Ctx` — the same weight packer and
the same activation quantiser the NPU lane uses (`packB`, per-row `amax/127`, readback and dequant
by `ascales[m] * group_scales[l][n]`), so a device result is comparable with the forward route's.
`docs/npu.md` covers the runtime and what ships in a release; the kernels are built one ELF per
projection shape, and the ELF names its own geometry, which is why the shape is configuration rather
than something the EP infers:

| variable | meaning |
|----------|---------|
| `ONEBIT_EP_NPU_ELF` | the full-ELF kernel for this K and N (e.g. `full_i8_O_K1024_N1024_m16.elf`) |
| `ONEBIT_EP_NPU_M`, `_K`, `_N` | the design dims that ELF was built for; a MatMul of another shape falls back to the host |
| `ONEBIT_EP_TRACE=1` | append one line per callback to `/tmp/onebit_ep_trace.<pid>.log` — the ownership evidence the tests read |

The fused A8W8 QDQ path has its own entry beside `gemm_f32`: with `ONEBIT_EP_NPU_ELFS="MxKxN=path,…"`
(one ELF per shape, because a QDQ group is claimed per (K, N)) `gemm_q8` hands the graph's int8 activations
and int8 weights to the kernel unchanged — no `packB`, no `amax/127`, since those bytes already carry the
graph's scales — and reads int32 accumulators back into the **same epilogue** the host path runs, so a device
result differs from the host one only if the accumulator does. A shape with no ELF falls back with
`npu_qdq_fallback … why=no QDQ kernel for KxN`, and a run is only a device run if that line is absent for
the shape you care about: `qdq rows=` is written by the shared epilogue either way. **An entry the runtime
cannot load costs that design and nothing else**: `init_elf` returning false marks the shape unavailable
(`no QDQ kernel for KxN: I8Ctx init_elf failed for <path> (MxKxN)`) while the other configured designs keep
running, and only a configuration in which *every* design is refused disables the device as a whole.

**A shape with no design is a build, not a limit.** All seven of Qwen3-0.6B's projection shapes are covered
on this box: o_proj (2048×1024) and down_proj (3072×1024) come with the xclbins, and q_proj (1024×2048),
k_proj/v_proj (1024×1024) and gate_proj/up_proj (1024×3072) were emitted from the iso-build design generator —
one `-M 128 -K <K> -N <N> -c 4` run of `n1_core_i8_v26.py` through the IRON/MLIR-AIE `aiecc` per shape, with
the `load_pdi` injection `generators/elf_emit.sh` documents. The generator and the resulting ELFs live in that
tree, never here. The proof's `quark-kv` and `quark-gu` cases are exactly the two shapes that had neither a
case nor a design, so a new shape is one line in the `Case[]` table plus one build. On this toolchain
`aiecc --full-elf-name` exits **0 and writes nothing**; `--get-full-elf` is the flag that emits the ELF (its
bundle is larger than the xclbin-derived ELFs beside it, and the runtime accepts it — the `|d| = 0` results
above are the evidence, not the file size).

**What the device leg is worth, measured.** `onebit_npu_gemm_q8_probe` puts one shape through the same
`gemm_q8_raw` and through the EP's own host loop with int8 operands, requires their exact int32 accumulators to
be identical, and times both — `repeats` calls *timed* on each leg after one untimed device warm-up, and the
min of three runs per cell. strixhalo, M=32 designs, `-O2` build, load 9–10 on 32 cores, in an `npu-hold`
ticket. **The array ramps**: in a ticket whose *first* measurement is a small-row cell, every device figure comes
out a uniform ~1.8× high and settles by the sixth configuration (measured, same shapes, same binary), so the
first shapes of a cold run are not quotable — the table below was taken after nine warm-up configurations of the
same shape.

| shape | rows | device ms/call | host ms/call | device vs host |
|---|---|---|---|---|
| 1024×2048 (q) | 1 | 1.501 | 0.158 | 9.5× **slower** |
| | 2 | 1.550 | 0.317 | 4.9× slower |
| | 4 | 1.526 | 0.669 | 2.3× slower |
| | 8 | 1.515 | 1.319 | 1.1× slower |
| | 16 | 1.529 | 2.550 | 1.7× faster |
| | 32 | 1.566 | 5.062 | 3.2× faster |
| 1024×1024 (k, v) | 1 / 32 | 0.781 / 0.824 | 0.078 / 2.529 | 10× slower / 3.1× faster |
| 1024×3072 (gate, up) | 1 / 32 | 2.440 / 2.425 | 0.235 / 7.765 | 10.4× slower / 3.2× faster |
| 2048×1024 (o) | 1 / 32 | 1.499 / 1.493 | 0.180 / 5.017 | 8.3× slower / 3.4× faster |
| 3072×1024 (down) | 1 / 32 | 2.209 / 2.311 | 0.250 / 7.602 | 8.8× slower / 3.3× faster |

A call costs the same at 1 row and at 32 — q_proj is 1.501 ms against 1.566 ms, i.e. 32× the work for 4 % more
time — so it is **dispatch-bound**: a decode step pays one launch per projection (196 of them on Qwen3-0.6B) and
at one row that launch costs about 10× the host loop it replaces (8.3–10.9× across the three takes below). This is therefore a **prefill** leg: at a full
32-row design the five projection shapes are 2.9–3.6× ahead of the host loop and at 16 rows 1.4–1.7×, while
**12 rows is the count where the margin is smallest** — 1.13–1.23× on a quiet box (k/v the floor at 1.13×)
and as little as break-even on a loaded one (k/v 0.98–1.06×), which is the same range the 45-cell sweep behind
this table measured from the other side (its worst shape at 0.86× of the host loop *time*, i.e. 1.16×). The
threshold is 16, where the five shapes are 1.53–1.64×, so nothing sits near that crossover on a box whose
timing moves with its load. Design M is not the lever — an M=128
design at one row measured 1.233 ms against M=32's 1.499 ms on 2048×1024 in this run and 1.606 vs 1.441 in an
earlier one, i.e. the two are within run-to-run variance at decode width and neither changes the picture. The
host column is a **lower bound**: it is the accumulation loop only, while the EP's real fallback then runs
`epilogue_row` (a float multiply and a `q8_quantize` per element), so the 12–16-row crossover is optimistic *for
the device*. A decode-side win would need fewer, longer launches (one launch covering many projections), not a
smaller design — and "What the device leg is worth at model level" below is the four-arm measurement that shows
the same thing from the graph's side: kernel-level wins of 1.5–1.9× do not survive 196 dispatch cycles per pass.
`docs/onnx-pack.md` quotes that model-level result rather than a device speedup, because the sign of it is not
what a speedup would claim.

*(An earlier revision of this table was ~5 % low on the device column: the probe timed `repeats-1` calls and
divided by `repeats`. The figures above are the corrected ones, and `repeats < 2` — which used to print
`device 0.000 ms/call` and a four-digit speedup — is now refused with exit 2.)*

**Re-measured on a second boot** (`main` `9eb991f`, the five M=32 designs, three rounds of 30 timed calls per
cell, `~/wt/qdq-quiet-timing.sh` + `~/wt/qdq-quiet-medians.py`): the table above reproduces — one row
**8.5–10.9× slower** (table: 8.3–10.4×), 16 rows **1.40–1.65× faster** across the five shapes (the table's
single q figure there is 1.7×), 32 rows **2.86–3.63×** (3.1–3.4×), and the device column stays flat between 1
and 32 rows (q: 1.693 ms at one row against 1.724 ms at 32). The box was
not quiet — load 5.2 at round 1 rising to 13.8 at round 3, another lane's `ort_run` at 382 % CPU — and *both*
columns move with it (round 3 against round 1 is 1.15–1.98× slower on the device and 1.51–3.39× on the
host), so the 1-, 12- and 16-row cells are quoted from rounds 1–2 only. A second estimator agrees with the first: taking each cell's **minimum**
over all three rounds (the least-contended sample) gives k/v 1.06× at 12 rows, the other four 1.13–1.19×, 16 rows
1.49–1.63× and 32 rows 3.00–3.17×, so the boundary sentence changed above is not an artefact of which average was
picked. Every one of those 75 probe runs also asserts the device's exact
int32 accumulators equal the host loop's, so it is a correctness re-check of `gemm_q8_raw` on five shapes at
five row counts (1, 12, 16, 32, 64) as well as a timing one.

**And then the box did go quiet, which moved one cell and changed why the threshold is 16.** A watcher held no ticket
until load1 stayed under 4 for five minutes, then took one 24 s window at **load 1.72–2.73**, 60 timed calls per
leg, three rounds. Same designs, same shapes:

| shape (K×N) | 1 row | 12 rows | 16 rows | 32 rows |
|---|---|---|---|---|
| q 1024×2048 | 0.10× | 1.18× | 1.56× | 3.07× |
| k/v 1024×1024 | 0.10× | **1.13×** | 1.55× | 3.00× |
| gate/up 1024×3072 | 0.10× | 1.19× | 1.53× | 3.09× |
| o 2048×1024 | 0.10× | 1.17× | 1.60× | 3.19× |
| down 3072×1024 | 0.10× | 1.23× | 1.64× | 3.17× |

So on a quiet box **every** shape is faster at 12 rows, k/v included (1.13×) — the loaded take above put k/v at
0.98–1.06× there, and both are real: the difference is the box, not the kernel. What makes the quiet run the one
to trust is its own internal spread: within a cell the host loop varies **1.00–1.09×** at load 1.7–2.7 against
**1.51–3.45×** at load 5–14. That is also the honest reason the threshold is 16 rather than 12: at 12 the
margin (1.13–1.23×) is smaller than the spread a busy box adds, and at 16 it is not. Reproduce with
`~/wt/qdq-quiet-watch.sh` (it waits for the load, then spends one short `npu-hold` ticket).

**What `gemm_q8` does with that number.** It routes by rows: below `kDeviceMinRows` — 16, declared once in
`onnx/ep/onebit_ep_kernel.h` — the host loop runs the multiply and the call never reaches the array; at or above
it the device does. 12 rows is where the margin is smallest — **1.13–1.23× on a quiet box, break-even for k/v on a
loaded one** — and 16 is the first count that keeps more margin than the box's load adds (1.53–1.64×), so the
threshold is one constant rather than one per (K, N). A host-routed call is a choice, not a
failure, and it does not look like one: it writes
`npu_qdq_host_rows m=… k=… n=… min=16` to the trace. "The device ran this shape" therefore stays exactly
"neither `npu_qdq_host_rows` nor `npu_qdq_fallback` was written for it" — an assertion a green `|d| = 0` line
alone has never been (see `docs/onnx-pack.md`). `onebit_ep_qdq_proof` asserts the routing of *every* fused case
against that same constant, and it asserts that a case at or above it did **not** fall back, so a decode-width
routing regression, a prefill-width one and a device that quietly declined to run are three different red lines:
with designs configured, `quark-stress` (64×1024×2048) and the three 32-row projection cases (`quark-o32`,
`quark-d32`, `quark-gu32`) must reach the array, and every 5–8 row case must log `npu_qdq_host_rows`. Those three
exist because the 5-row cases are host-routed by design: without them o_proj, down_proj and gate/up had no device
gate at all, while this page claimed the shapes were covered.

**What the device leg is worth at model level, and it is not yet a win.** The rows table above times one
shape; this times the graph. Four arms on one graph — the real Quark A8W8 export of `qwen3-0.6b.onnx`
(196 fused groups, the 197th being `lm_head`, whose weight is a `Cast`, so it stays float) — a Release build of
this tree (the EP targets carry no `-O2` of their own: a bare `cmake -S onnx -B` compiles the host loop
unoptimized, which inflates the device-against-host ratio by about 25× — measured, 129.6 ms against 5.0 ms for the
same probe call), one thread, a 32-token prompt, 8 generated tokens, quiet box
(load 1.17–1.35 for every arm), two runs each and the second quoted:

| arm | prefill 32 tokens | decode ms/token | tok/s |
|---|---|---|---|
| float32, CPU EP | 207 / 212 ms | 225.6 / 226.0 | 4.43 |
| A8W8, CPU EP | 635 / 645 ms | 625.1 / 628.1 | 1.59–1.60 |
| our EP, host kernel | 843 / 845 ms | 947.4 / 950.6 | 1.05–1.06 |
| our EP, **array** | 805 / 809 ms | **1073.7 / 1105.1** | 0.90–0.93 |

So at model level the array is **1.13–1.16× slower than the host kernel it replaces**, 1.7× behind the A8W8 CPU
EP and 4.8× behind float32; only the 32-token prefill is ahead of the host leg, by 4–5 %, and still 1.3× behind
the CPU EP. Correctness is exact where it matters: the device arm generated **the same ids as the host arm** and
its KL against float is the same number (5.6787 nats both; the A8W8 CPU EP's own arm scores 7.2085 with a
different continuation), and its trace is `qdq runs=1764` (= 196 groups × 9 passes), `host-rows policy=0`,
`device fallbacks=0`, `device-busy=0` — every fused group went to the array, and nothing was dressed up as one.
**These are the figures as published then, on a tree before #1047; the same two arms re-measured on the current tree
are 983.4–1000.2 against 1073.6–1088.8 ms/token in the device's favour on a quiet box (and 930.5 against 972.9 at
load 4.9–6.9 before it) — see "Where a pass actually goes, and the sign on the current tree" at the end of this
section, which is the number to quote, and which explains the difference rather than overwriting it.**
The 5-token counter-example is the other half of that claim: same binary, same designs, 8 tokens in 2159 ms
(3.70 tok/s), trace `host-rows policy=1764` and no device call at all, because a 5-token prompt never reaches 16
rows.

**Why the kernels being 1.5–1.9× ahead does not reach the model.** One probe per design at the decode width
(m=36, which is two blocks per launch — 32 rows + 4 — so it measures what a decode step really issues), 20 timed
calls each, same build and same window:

| shape | groups/pass | device ms/call | host ms/call | device ms/pass |
|---|---|---|---|---|
| q 1024×2048 | 28 | 3.663 | 5.629 | 102.6 |
| k/v 1024×1024 | 56 | 1.670 | 2.874 | 93.5 |
| gate/up 1024×3072 | 56 | 5.287 | 8.769 | 296.1 |
| o 2048×1024 | 28 | 3.292 | 5.638 | 92.2 |
| down 3072×1024 | 28 | 4.560 | 8.626 | 127.7 |
| **196 groups** | | | | **device 712.0, host 1209.0 (1.7×)** |

At m=32 the same probe reproduces the rows table's q cell — `device 1.632 / host 5.166` against the published
`1.566 / 5.062`, i.e. 4 % and 2 % — so the two measurements describe the same kernel. And the host column is a
**unit** measurement, not an additive one: it sums to 1209 ms/pass, which is *above* the whole host arm's 947
ms/token. The likely reason is that the probe's operands are synthetic int8 while the graph's are not and the
host loop skips `aik == 0` — a hypothesis, not something measured here. Either way the host column is a unit
measurement: do not subtract the two rows above to explain the arms, compare arms to arms.

**Which means the cause of the model-level loss is not established, only its sign.** Two explanations fit every
number on this page, and these measurements do not separate them:

1. **Non-kernel work per call.** 196 calls per pass, two launches each at 33–40 rows, each paying the A upload, two
   syncs, a wait, the weight writeback and the shared epilogue. Three of those are now priced on the array (below) and
   come to **0.43 ms/call** — 84 ms of a 1074 ms pass — so this candidate is no longer a guess, but it is also not yet
   the answer: what is left of the call inside `dev_call_ms` is the kernel plus the A writeback, the launch, the two
   syncs, the wait and the C readback, which that knob times as one number.
2. **The host loop is faster on real data than on the probe's.** The probe's host column (5.629 ms for q at 36
   rows) is what makes "the kernels are 1.7× ahead" true in isolation; if the graph's sparser activations let the
   `aik == 0` skip cut that by 30 %, the host arm's kernel time falls to ~850 ms/pass, the device's 712 ms
   becomes a far smaller win, and the two arms land where they are measured — the device slightly behind.

**What the per-call costs actually are, measured.** `onebit_npu_gemm_q8_probe` now prices a weight cache on the
array as a unit measurement: it times the same call twice, once with one weight (the cache hits) and once with a
different weight every call (the cache misses), which is what a model pass does — 28 weights of one shape go through
one kernel in a row. On the M=32 designs, 40 repeats, load 9.2, both legs exact against the host accumulators over
32768 values:

| shape | one cache slot | one packed image per weight | delta |
|---|---|---|---|
| q 1024×2048 | 1.660 → 1.906 ms/call | 1.693 → 1.747 ms/call | **+0.246 → +0.054** |
| o 2048×1024 | 1.839 → 2.076 ms/call | 1.875 → 1.942 ms/call | **+0.238 → +0.067** |

So the one-slot cache costs **0.24 ms/call** — the BO writeback of the whole image — and the ~0.06 ms that survives
resident weights is the pack loop itself. Keeping every weight resident removes the 0.24 ms (**~35 ms/pass**) for
**568 MiB** of int8 images (588 MiB with the per-context A/C BOs; 140 MiB for the two shapes that have an ELF here),
measured on the real export's 197 projected MatMuls, and the QDQ proof is bit-identical with and without it — that
trade was built, verified and **not** taken, because 3 % of a token is not worth 0.5 GiB of a shared box.

The shared epilogue, from `ONEBIT_EP_QDQ_PROF=1` on the device arm of the same export (two runs, identical ids, trace
`qdq rows=1764  fallbacks=0  device-busy=0`):

```
qdq_prof calls_dev=1764 calls_host=0 rows_dev=63504 dev_call_ms=9964.1 dev_epi_ms=237.2 host_ms=0.0
```

`dev_call_ms` is **5.65 ms/call** (1107 ms/pass) and `dev_epi_ms` is **0.134 ms/call** (26.4 ms/pass) — taken at load
11–14, so those absolute figures are not quotable as throughput, but the split is, since both terms come from one run.
With the graph's other nodes (~194 ms/pass at that load) the three terms add to the measured 1327 ms/token exactly,
which is what makes this a split rather than a guess: **the epilogue is 2.4 % of the arm, not the gap.**

So of candidate 1's non-kernel work, 0.43 ms/call is measured (writeback 0.24, epilogue 0.134, pack 0.06) and the
rest is not. **Candidate 2, on the other hand, can be measured without the array at all** — the host loop skips
`aik == 0`, so what matters is how many zeros the graph's own activations carry. Exposing every projected MatMul's int8
activation as a graph output and running one 32-token prefill at `ORT_ENABLE_BASIC` (which keeps the Q/DQ nodes) gives
the real bytes, and the same host loop timed on them against the probe's synthetic draw:

| host column for a whole pass, 196 groups | ms/pass |
|---|---|
| synthetic operands (the published probe column) | 1098.0 |
| the graph's real activations | **770.6 (1.42× faster)** |

The real tensors are **62.1 % nonzero** against the probe's ~99 %; layer 0 alone is 93.7 %, which is why one tensor is
not a sample of the pass and the whole pass was dumped (112 distinct tensors behind 196 MatMuls — q/k/v share one,
gate/up share one). `down_proj` is the extreme: its input is the SwiGLU product at 55.8 % nonzero, and the loop is
**1.76×** faster on it.

That is enough to price candidate 2 against the arms' own numbers, with one ratio named: the published synthetic
column is 1209 ms/pass at m=36 while this dump is at its 32 rows, and on the synthetic draw the two agree at 1.10×
(1098 here), so the graph's own operands put the **host loop at ~848 ms/pass** against a device multiply of
712 + ~47 ms of weight writeback = 759. **The array's kernel advantage is therefore ~1.12× at model level, not the
1.7× the synthetic column implies** — which is the direction the bound in the next paragraph allowed, and it is why the
device arm does not win: it saves ~90 ms/pass on the multiply and the two arms differ by 127 ms/token in the other
direction. What that 127 ms is made of is candidate 1's unpriced remainder, and it needs **both** arms profiled in one
window (`dev_call_ms/call` against `host_ms/call`) rather than another single-leg profile: the multiply is no longer
the place to look.

The bound that *is* rigorous, and it is tight enough to matter: the probe's host column sums to 1209 ms/pass
while the whole host arm — kernel plus every other node in the graph — is 947 ms/token, so the graph's real
operands make the host loop **at least 1.28× faster** than the probe's synthetic ones. The device's 1.7×
kernel-level advantage is therefore at most **1.33×**, and it could be none at all, which is the whole reason the
cause is stated as open rather than as dispatch.

The next step is the one comparison these numbers cannot make, not a redesign: **both arms with
`ONEBIT_EP_QDQ_PROF=1` in one window** — the device arm's `dev_call_ms/call` against the host arm's `host_ms/call` on
the graph's own int8 bytes, which prices candidate 2 directly. The call's own sections are timed as well —
the same line carries `dev_split_wpack` (weight pack into the BO + its upload, a cache miss), `dev_split_aupload`,
`dev_split_async` (the A flush), `dev_split_launch` (launch + wait), `dev_split_readback` (C invalidation + the copy
back) and `dev_split_other` (the device lock, the kernel lookup and the EP's own frame around the call, i.e. what the
five named sections do not account for) — so `dev_call_ms` adds up on the face of the line rather than leaving a reader
to attribute one residue by subtraction. `NPU_C_SYNC_PROF=1` (engine#988) still prints the C-sync counters per call
if a section needs separating further. These sections are timed only when the knob is on (a plain call pays one branch
per section), and they have now printed once: on a quiet box the launch plus its wait is **3.90 of a 4.32 ms call**
(90 %), the weight pack 0.25, the readback 0.036 and the epilogue 0.12 — the table below. So (1) is where the per-call
cost is. What a *fix* would
look like if (1) dominates is one launch covering many projections — a resident weight layout and a pass-level submission, rather
than the per-projection ELF this leg uses — which is also why the threshold discussion above stands unchanged:
`kDeviceMinRows` is about one call, and the model-level question is about 196 of them. Worth knowing before anyone
starts that work: the resident-weight half of it has now been measured and is worth 35 ms/pass for 568 MiB, i.e. the
sign of the model-level result does **not** turn on the weight path.

**Where a pass actually goes, and the sign on the current tree.** The same two EP arms, two runs each, back to back in
one `npu-hold` ticket with `ONEBIT_EP_QDQ_PROF=1` on both — this is the quiet-box repetition the rows above asked for,
load1 1.3 and 1.6 for the host arm and 3.3 and 2.8 for the device arm (the gate is load1 < 4; the 15-minute average was
still falling from 9.8, this lane's own build), identical ids, `fallbacks=0`, `device-busy=0`, and all 1764 fused calls
= 196 groups × 9 passes on the array:

| arm | decode | per pass, from the profile |
|---|---|---|
| our EP, **array** | 1000.2 / **983.4** ms/token | device calls 846.5 (`dev_call_ms` 7618.2 / 9), epilogue 23.6 (`dev_epi_ms` 212.1 / 9), other 113.4 |
| our EP, host kernel | 1073.6 / **1088.8** ms/token | host loop 978.9 (`host_ms` 8810.2 / 9), other 109.9 |

Both arms are accounted for (846.5 + 23.6 + 113.4 = 983.4; 978.9 + 109.9 = 1088.8), and "other" — attention, norms,
softmax, embed, ORT — is the part neither leg touches. It is also the noisiest row: 54 and 110 ms/pass on the host's two
runs, 119 and 113 on the device's, so a one-minute window's non-EP work moves by ~50 ms. That does not weaken the sign —
the 89 ms gap between the arms' means is larger than the spread on the row that is supposed to be identical — but it is
why the claim is the mean of two runs and not one. At the load the claim needs the array is
**8.3 % ahead** (mean of the two runs, 991.8 against 1081.2 ms/token; per call 4.32 against the host loop's 4.99), and the
32-token prefill is ahead by more, 725.5 / 746.3 ms against 1409.1 / 878.9 — those two host numbers are 60 % apart, so
prefill is "ahead, magnitude unsettled" rather than a ratio to quote. Two earlier windows reported 1.13–1.16× *behind*
at load 1.2–1.4 and 4.4 % ahead at load 4.9–6.9; the sign is now measured at the load the claim needs, and its magnitude
is small in every window.

**The call's own sections, first printing.** Per call over 1764 calls (run 2), against `dev_call_ms` = 4.32:

| section | ms/call | share |
|---|---|---|
| `dev_split_launch` (launch + `wait_kernel`) | **3.90** | 90 % |
| `dev_split_wpack` (weight pack + upload, a cache miss) | 0.25 | 5.8 % |
| `dev_split_other` (device lock, kernel lookup, EP frame) | 0.13 | 3 % |
| `dev_split_readback` (C invalidate + copy back) | 0.036 | 0.8 % |
| `dev_split_aupload` (A flush) | 0.004 | 0.1 % |
| `dev_split_async` | 0.004 | 0.1 % |

Read that against the correction this file's history already carries, not as a headline: `launch` + wait **contains the
kernel's own run time**, so 3.90 is not dispatch overhead waiting to be deleted — the probe prices q at m=36 at 3.460
ms/call device against 5.836 host, i.e. most of that section *is* the multiply. What the split does establish, by
subtraction, is that every other thing the leg does per call is **0.42 ms combined (9.8 % of `dev_call_ms`)** — the
weight path 0.25, `other` 0.13, the readback 0.036, both flushes 0.008 — plus the 0.12 epilogue the device arm pays
outside it; the weight path figure is corroborated independently (0.24 ms via #1047). Those are not where the
model-level advantage leaks, and no fix aimed at them can recover more than that. The remaining lever is the shape of the
submission — 196 per-projection ELF calls per pass — and its dispatch residue is what is left of that section once the
multiply the probe prices (3.460 ms/call for one shape in the same window) is taken out of the 4.32.

What differs between those sessions is **not** the code, as far as the repository can say: since the build the 1.13×
figures came from, exactly two commits touch this path — #1032, which adds the profiling that produced the numbers above,
and #1047, the weight re-pack, 0.24 ms/call = 47 ms/pass (~5 % of a token) — the closed-source NPU runtime the EP links against
is unchanged (files dated 2026-10-31), and the five design ELFs are byte-identical (md5s). Nor is the tree: the host arm
of the window above ran at load1 1.3–1.6, the same load as the 1.2–1.4 the loss was taken at, and there the array is
ahead — so the 1.13× loss does not reproduce at that load, although this window is not an arm-for-arm repeat of it
(its device arm ran at 2.8–3.3), and what produced it in that session this lane cannot say: its build lived in `/tmp`,
so it no longer exists to run beside this one. The
kernel is unchanged either way — the probe in the same window still measures q at m=36 at 3.460 ms/call device against
5.836 host, the 1.69× the rows table reports. So: the per-call multiply advantage is real, the model-level advantage is
small and now measured on a quiet box, and the per-call non-multiply work is priced at 0.42 ms (0.54 with the epilogue)
rather than guessed at.

**The device lock.** The NPU is shared, and the rule is that a plugin never evicts the owner's
serve. The EP takes `/tmp/1bit-npu-device.lock` with `flock(2)` **non-blocking** and holds it for the
life of the process; when the lock is held it does not queue — it reports `device busy` and runs the
matmul on the host instead, because an inference session must not block on another process. The open
itself matches `app/npu_device_lock.h` (engine#640): the fixed path, `O_CREAT|O_RDONLY|O_NOFOLLOW`
at 0644, since a read fd is enough for `flock` and the path is not something an environment variable
may name. The difference is only the contention policy — that helper queues by default, this one
always gives up.

### Numerics

The two backends are held to different tolerances, because they compute different things: the host
path is float32 and must match the CPU EP to `1e-5` relative; the device path is int8 by int8 into
int32, and is held to `2e-2` of the result's magnitude. The proof prints which backend it got, so a
silent fall back cannot be mistaken for a device pass.

## Any graph: `ort-run --input`

`ort-run` speaks two interfaces, and **which binary you are holding decides which one you get**
(engine#2000):

* **`--ids`** is the Qwen3 language model of [Qwen3-0.6B](#qwen3-06b) below.
* **`--input`** (with `--output`, `--dump-all`) is **any** ONNX graph: nothing about the graph's names,
  shapes or roles is assumed, so a vision model, an audio model and a one-op toy all take the same path.

Both are implemented once, in `onnx/ort_run.cpp`, and that file backs two entry points:

| entry point | built by | notes |
|---|---|---|
| `1bit ort-run` | `ninja onebit` **with `-DONEBIT_ORT=ON`** | dispatches to the same `onebit_ort_run_main` (`app/main.cpp`), whose parser handles `--input` (`onnx/ort_run.cpp`) |
| `build/onnx/ort_run` | `ninja -C build ort_run` | the standalone binary; **not** part of `ninja onebit` |

The trap is the guard, not the flags. `app/main.cpp` dispatches `ort-run` inside `#ifdef ONEBIT_ORT`, and
`onnx/` is added with `add_subdirectory(onnx)` under the same option — so in a configure without
`ONEBIT_ORT` there is no standalone binary *and* the subcommand does not exist:

```sh
$ 1bit ort-run --model m.onnx --input x=x.bin:float32:1x4x4   # ONEBIT_ORT not configured
1bit: unknown command 'ort-run'
```

Build the ONNX component before reaching for either form, and note where the standalone binary lands —
`add_executable(ort_run …)` lives in `onnx/CMakeLists.txt` and the root does not override
`CMAKE_RUNTIME_OUTPUT_DIRECTORY`, so a Ninja or Makefiles build puts it in the subdirectory (measured):

```sh
cmake -B build -DONEBIT_ORT=ON
ninja -C build ort_run      # -> build/onnx/ort_run
```

Earlier revisions of this page wrote the examples below as `build/ort_run`, which is not that path.

```sh
# one declared input, raw little-endian float32, NHWC 1x640x640x3
build/onnx/ort_run --model yolov8m.onnx \
  --input DetectionModel::input_0=x.bin:float32:1x640x640x3 \
  --dump-all out/
# the same, writing only what you name, and with our plugin EP asked first
build/onnx/ort_run --model m.onnx --ep build/ep/libonebit_ep.so \
  --input x=x.bin:float32:1x4x4 --output y=y.bin
```

| flag | meaning |
|---|---|
| `--input NAME=FILE:DTYPE:SHAPE` | repeatable. `FILE` holds the tensor raw, little-endian; `DTYPE` is `float32`, `float16`, `uint8`, `int8`, `int32` or `int64`; `SHAPE` is `1x640x640x3`. The file's size is checked against the declared shape **before** ORT sees it and a mismatch is refused by name: a short buffer is a wrong answer, not an error |
| `--output NAME=FILE` | repeatable; write that output to that path |
| `--dump-all DIR` | write every output as `DIR/<name>.bin` plus `DIR/outputs.txt`, one line per tensor with its dtype, shape, byte count and path |

Both kinds of graph keep the same EP ordering story: `--ep` libraries are registered in the order
given and the CPU EP is always appended last, so our EP is asked first and whatever it refuses falls
through. A graph the EP cannot help is still served — and the EP's `ONEBIT_EP_TRACE=1` log says how
many nodes it was offered and how many it claimed, which is the difference between "the plugin was
loaded" and "the plugin did work".

Two model-file traps are worth knowing before blaming the runner: a graph exported by python `onnx`
1.23 defaults to **IR version 14** and ONNX Runtime 1.23.2 refuses anything above **11**
(`Unsupported model IR version: 14, max supported IR version: 11`), and a graph with any `MatMul`
whose `K`/`N` no NPU ELF covers simply falls through to the CPU EP — which is the designed behaviour,
not an error.

`onnx/tests/ort_run_generic.sh` (ctest `ort_run_generic`, registered when python `onnx` is present)
writes a two-node `MatMul`+`Relu` model, runs this path on it, compares the tensor it writes with
numpy, and checks that a file whose size disagrees with the declared shape is refused.

## Qwen3-0.6B

The first real model through this path is Qwen3-0.6B, exported by `onnx/export_qwen3.py` into a plain
graph — opset 20, ai.onnx domain only, float32, `input_ids`/`attention_mask` int64 `[1, seq]` in and
`logits` float32 `[1, seq, vocab]` out, weights in one external-data sidecar. Attention is exported
with `attn_implementation="eager"` on purpose: a fused/SDPA attention block hides the matmuls inside
an op our EP does not claim, and then there is nothing to schedule.

```sh
python3 onnx/export_qwen3.py --model-dir ~/models/Qwen3-0.6B-hf --out ~/models/qwen3-0.6b.onnx --check
1bit ort-run --model ~/models/qwen3-0.6b.onnx --ep ./libonebit_ep.so --ids "9707 11 1879" -n 8 \
             --dump-logits /tmp/ort-logits
python3 onnx/compare_logits.py --forward /tmp/fwd-logits --ort /tmp/ort-logits
```

`--check` prints the operator census and every distinct `MatMul` `(K, N)` in the graph, which is both
the EP's binding table and the coverage picture: 254 `MatMul` nodes in six shapes. With the two `m16`
designs this engine shipped first, kernels cover `1024 x 2048` (q) and `1024 x 1024` (k, v) — 84 nodes;
with a design for every projection (the five M=32 designs, see
[onnx-pack.md](onnx-pack.md#what-the-graph-gives-us)) the EP claims all seven — **196 of 254**, which is
measured, not read off the table: `capability nodes=2113 claimed=196`, `1764` `matmul … npu=1` lines over
a nine-pass run (196 x 9). `ort-run` therefore reports what it actually did: an EP-on-NPU run and an
`ONEBIT_EP_OPS=none` control on the same graph, both with the CPU EP last.

The graph keeps no KV cache, so one decoding step re-runs the whole sequence: the tokens/s it prints
is that graph's rate, and it is not comparable to a KV-cached server. The comparison that matters is
against the forward route on the same token ids, which is what `compare_logits.py` does — per-step
KL(forward || ort) in nats plus top-1 agreement, over the two logits dumps
(`decode_logits_idx<N>.bin` from `1bit npu-run --dump-logits`, `logits_<N>.bin` from `ort-run`). The
measurements themselves are recorded in the state file for the deliverable, and the pack design they
feed is in [onnx-pack.md](onnx-pack.md).

### Two engines in one session

The NPU EP is not the only accelerator worth registering. `1bit ort-run` takes `--ep` once per
library and applies them **in the order given**, with the CPU EP always last:

```bash
# our NPU EP first, a GPU EP (HIP/ROCM plugin, when one is installed) second, CPU last
1bit ort-run --model qwen3-0.6b.onnx \
    --ep ./libonebit_ep.so --ep /path/to/libhip_ep.so --ids "9707 11 1879 374" -n 16
```

Order is priority, and the two engines cover different halves of the same graph: the NPU takes the
projection shapes it has an ELF for, the GPU EP takes what it supports, the CPU EP mops up. Two
rules make this work, and one of them is a bug we hit:

- each library is appended with its own `SessionOptionsAppendExecutionProvider_V2` call — the API
  rejects a single call whose device list mixes two EPs (`All OrtEpDevice values in ep_devices must
  have the same execution provider`);
- an EP must claim only what it can actually run. Our EP claims a MatMul only when both operands are
  float32 with rank 2 or 3, and with `ONEBIT_EP_NPU` only for `(K, N)` shapes an ELF is configured
  for **and** only while the device lock is ours. Claiming wider turned a graph that ran at
  13 tokens/s on the CPU EP into one that ran at 0.18 tokens/s on our naive host kernel, and, before
  the rank check, into a graph that refused to run at all (`only rank-2 and rank-3 MatMul are
  supported yet` on a rank-4 attention matmul).

### Quantised graphs (Quark A8W8 QDQ)

A Quark-quantised ONNX model is a *QDQ* graph (`DequantizeLinear` → `MatMul` → `QuantizeLinear` with
int8 tensors and float32 scales), and the `MatMul` inside it is the same int8 × int8 → int32 product
our device kernel already computes. The EP claims the whole group — both `DequantizeLinear` nodes, the
`MatMul` and the `QuantizeLinear` — as ONE fused node, so the dequantised float tensors are never
materialised: int8 activations and int8 weights go into the kernel, int8 output comes back with the
scales folded into one multiply per element. Per-tensor scales, the two per-axis forms the epilogue
can fold (`s_w[n]` along the weight's output axis, `s_x[m]` along the activation's row axis) and
**asymmetric zero points** are all supported: `Σ_k (a−zx)(w−zw)` costs the GEMM's own sum plus a
column sum of the weight (computed once per session), a row sum of the activation, and `K·zx·zw`, and
the output zero point is added after the round. A per-axis scale along **K** cannot
fold — it weights the products inside the sum — so such a graph is refused and stays on the per-node
path (see [onnx-pack.md](onnx-pack.md#a8w8-qdq-the-shape-quark-emits)). A zero point along K is the
same refusal by a shorter route: ONNX's `DequantizeLinear` requires the zero point and the scale to
have the same shape, so a 1-D zero point along K only arrives beside a 1-D scale along K, which is the
term above; and a K-long zero point beside a per-tensor scale is not a graph the CPU EP will run at all
(`onnx-pack.md` carries the message).
`ctest -R onebit_ep_qdq_proof`
checks six cases end to end: per-tensor, per-axis, asymmetric and asymmetric-per-axis all
int8-identical to the CPU EP (`worst |d| = 0` LSB, also on a 256×1024×1024 case), the per-K scale
refused and correct anyway, and ~6-7 MB less peak RSS for the run, which is exactly the three float
tensors it no longer allocates. The control, `ONEBIT_EP_QDQ=0`, runs the same graph through the
per-node path and asserts that the float kernel — not the fused one — is what ran.

### Integer-op exports (`ConvInteger`, `MatMulInteger`)

"Quantised ONNX" comes in two flavours, and only one of them is the QDQ graph above:

| flavour | ops | example | here |
|---|---|---|---|
| float weights + in-graph **Q/DQ** | `QuantizeLinear` / `DequantizeLinear` around float ops | Quark A8W8, AMD's `*_amdgpu` exports | runs; the EP claims the groups above |
| ONNX's own **integer ops** | `ConvInteger`, `MatMulInteger`, `DynamicQuantizeLinear` | Hugging Face Optimum / `Xenova` `model_int8.onnx` | loads only where the pin has the kernel |

The pinned runtime (1.23.2, CPU EP) has these kernels, measured by one-node graphs through `ort-run`
(activation x weight):

| op | uint8 x uint8 | uint8 x int8 | int8 x uint8 | int8 x int8 |
|---|---|---|---|---|
| `ConvInteger` | runs | **no kernel** | no kernel | no kernel |
| `MatMulInteger` | runs | runs | **no kernel** | runs |

`DynamicQuantizeLinear` always produces uint8, and these exporters write int8 weights, so a
`ConvInteger` export cannot create a session. `Xenova/yolov8n-pose`'s `onnx/model_int8.onnx` (73
`ConvInteger`, all int8 weights) is one; its `onnx/model.onnx` (fp32, 73 `Conv`) runs in 66 ms on the
CPU. This is the runtime's op coverage, not the model's or an EP's, and our EP would not claim a
convolution anyway (its seam is `MatMul`). `ort-run` says so when a session fails for a missing kernel,
and lists the other exports in the same directory, without checking them:

```
onebit-ort-run: FAIL create session: Could not find an implementation for ConvInteger(10) node with name '/model.0/conv/Conv_quant'
onebit-ort-run: the pinned ONNX Runtime has no CPU kernel for ConvInteger at this graph's input types: a runtime coverage gap, not a model or EP failure
onebit-ort-run:   ConvInteger runs only uint8 x uint8; DynamicQuantizeLinear feeds uint8, so an int8-weight export cannot load
onebit-ort-run:   other exports in .../onnx: model.onnx (not checked; a float or QDQ one uses no integer ops)
```

`ctest -R ort_run_generic` checks both sides: the uint8 x int8 graph is refused with those lines, and
the uint8 x uint8 graph runs and equals a numpy convolution.

## Verifying

```bash
cmake -S . -B build -DONEBIT_ORT=ON && cmake --build build -j && ctest --test-dir build -R "ort_info|onebit_ep"
```

Five tests, each proving a different claim:

| test | proves |
|------|--------|
| `ort_info` | the binary negotiated OrtApi v23 and can list its EP roster |
| `onebit_ep_proof` | a two-node graph (`MatMul` then `Relu`) built in memory through the Model Editor API runs with the plugin EP registered first and the CPU EP last, our EP takes the `MatMul` (the trace has a `matmul` line, which only `Compute` can write), and the result matches the CPU EP |
| `onebit_ep_proof_cpu_fallback` | with `ONEBIT_EP_OPS=none` the same graph is partitioned to the CPU EP (`claimed=0`), so the match above cannot come from the CPU running both sessions |
| `onebit_ep_qdq_proof` | the four-node A8W8 QDQ group is claimed as one fused node: the trace has a `qdq` line and no `matmul` line, the int8 output is identical to the CPU EP's per-tensor, per-axis, asymmetric and asymmetric-per-axis (`worst |d| = 0` LSB), a per-axis scale along K is refused, and the run's peak RSS is ~6-7 MB smaller than the CPU EP's |
| `onebit_ep_qdq_proof_unfused` | with `ONEBIT_EP_QDQ=0` the same graph goes through the per-node path (a `matmul` line, no `qdq` line), so the numbers above can only come from the fused kernel |
| `onebit_ep_qdq_proof_qdq_only` | with `ONEBIT_EP_QDQ_ONLY=1` (the mode a quantised model is measured in) the fused groups are still claimed and no single-node float MatMul is |

`onebit_npu_gemm_probe` (NPU builds only) is registered as a sixth test and **skips** when the
device is busy rather than failing someone else's run.

`ort-run --basic` keeps a quantised graph's `DequantizeLinear`/`QuantizeLinear` nodes instead of letting
ORT's graph transformations fold them back into float ops, which is what a quantised EP needs to see;
`ONEBIT_EP_QDQ_ONLY=1` restricts the EP to the fused groups so a measurement of a real quantised model
is not distorted by float matmuls landing on the host kernel. `ONEBIT_EP_QDQ_DEBUG=1` makes
`GetCapability` log why each `MatMul` was refused. `ONEBIT_EP_QDQ_PROF=1` has the fused path report where
its own wall time went, as one line per process at exit —
`qdq_prof calls_dev=… calls_host=… rows_dev=… rows_host=… dev_call_ms=… dev_epi_ms=… host_ms=…`, split into
the device call (kernel, BO writes, both syncs, the wait), the epilogue both legs share, and the host loop —
so two runs that differ only in the leg price that leg on the graph's own int8 bytes, which is the one thing
a per-call probe timing synthetic operands cannot do. On the device leg the call is split further, by the device
leg's own timers: `dev_split_wpack` (weight pack + upload, a cache miss — once per weight, not per call),
`dev_split_aupload`, `dev_split_async` (the A flush), `dev_split_launch` (launch + wait), `dev_split_readback`
(C invalidation + the copy back to the caller's buffer) and `dev_split_other`, which is `dev_call_ms` minus those
five. The sections are timed only when the knob is on. The line writes to the EP trace when `ONEBIT_EP_TRACE` is set
and to stderr when it is not: a knob whose only output can silently vanish is how a debugging session gets
lost, and this file already paid for that once.

The **float** `MatMul` path reports under the same knob, as a second line — `f32_prof calls=… wpacks=…
wpack_ms=… rows_ms=… call_ms=… other_ms=…` — and it exists for the same reason the fused one does: its per-call
cost could not be read off the per-design probe, which times `gemm_f32` with synthetic operands and a warm
weight cache (3.6 ms/call for q at m=36 above) while the graph hands the same function real 32-row activations.
At model level that came out 12.0 ms/call (21096.1 ms over 1764 calls), and one counter says where it went. So
the float leg counts `calls` and the **weight-cache misses** (`wpacks`), times `packB` and the runtime's own
`go_rows` (quantise + upload,
both syncs, launch, wait, readback, dequant — one number, because those steps live inside the runtime and are not
re-implemented here the way `gemm_q8_raw` re-implements the int8 ones), and `call_ms` is this file's frame around
it with `other` the difference. The fused leg's `qdq_prof` carries the same miss count as `dev_wpacks`.

**What the counter showed: the weight cache never hits, and that is structural, not a bug in the key.** On the
float32 graph with five M=32 designs, at load 1.2: `f32_prof calls=1764 wpacks=1764 wpack_ms=14103.7
rows_ms=6949.3 call_ms=21096.1` — 1764 calls, **1764 re-packs, two thirds of the run (14.1 of 21.1 s) inside
`packB`**. The fused A8W8 export on the same designs, same window: `calls_dev=1764 … dev_wpacks=1764
dev_split_wpack=771.1 dev_split_launch=6063.1`, i.e. the same miss on every call, costing 10 % because packing
int8 bytes is cheap and quantising floats is not. The first hypothesis — that ORT hands an EP node a different
weight pointer per call — was wrong, and a fix was written and thrown away: the cache holds **one** packed weight
per `(K, N)` kernel (`npu/ort/onebit_npu_gemm.cpp`, "one slot per kernel"), and Qwen3-0.6B has 196 weights across
five shapes — 28 for q/o/down, 56 for k/v and gate/up — so consecutive calls of one shape evict each other, and
keying the slot on the weight's identity changes nothing (196 packs per pass either way; measured). Making the
cache hit needs a packed slot per weight (440 MB of int8 projection weights resident — the five shapes'
196 weights — which the array does not have) or a cheaper `packB`; `wpack_ms` is the number that would price
the second, and it is the largest single line the float leg has.

## Status

The host path is done: it is what the tests assert, and it needs no hardware. The NPU path is
proven on XDNA 2 as well — the ELF loads, ORT hands the EP the `MatMul`, the kernel runs on the
device, and three consecutive runs give the same answer inside the int8 tolerance:
`max_abs = 9.893e-02` against `max|ref| = 20.414` (rel `4.846e-03`, gate `2e-2`), with the probe's
scale fit at `0.9999`. Coverage is a design per `(K, N)`, not a feature of the code: with the two `m16`
designs the EP takes q, k and v (84 of Qwen3-0.6B's 254 matmuls), and with a design for every shape —
the five M=32 designs on this box — it claims **196 of 254**, every one of which ran on the array.
Measured on 2026-11-05 on the float32 graph, one thread, a 32-token prompt and 8 generated tokens:
`capability nodes=2113 claimed=196`, then `1764` `matmul … npu=1` lines across nine passes (196 x 9 —
q 252, k/v 504, gate/up 504, o 252, down 252), no `npu_declined`, and the two arms generated **the same
ids** (`1096 6147 369 279 990 315 264 3175`), so the wider claim is a coverage result, not a tolerance
one. What stays on the CPU EP either way is `lm_head` (`1024 × 151936`, which needs a tiling of its own, so
no design exists for it) and attention's QK^T/AV, which the EP never claims because both operands are
rank-4 activations and its rank check declines them before any kernel question arises. That window does
**not** make the wider claim a speed claim: the control ran at load 16.07–16.47 and took 283.6 / 262.8 ms
of prefill and 322.8 / 335.4 ms per token, while the five-design arm ran at load 20.81–32.81 and took
2971.1 / 3374.0 ms and 3464.4 / 3863.6 ms per token. Both raw numbers are quoted with their load, and the
ratio between them is not a result; the float leg's own per-call cost (host-side `amax/127`
quantisation, then the readback and dequant) is what a fair window would have to price, and that window
has not been taken. The device backend is still off by default and is not part of any release, because
enabling it on a box where another process owns the NPU must stay an explicit decision.

The A8W8 QDQ group is claimed as one fused node and proven (`ctest -R onebit_ep_qdq_proof`, exact int8
match for per-tensor, per-axis and asymmetric zero points, ~6-7 MB less peak RSS per run). The device
leg of that group is built and measured (`ONEBIT_EP_NPU=ON`, see [onnx-pack.md](onnx-pack.md)): int8
activations and int8 weights go straight into the kernel's BOs and the int8 output is bit-identical to
the CPU EP's, so on that build a real model's shapes are the array's question and not the CPU's. A
default build still runs the same fused group on the host loop — the device backend is off by default,
which is the decision below, not a gap in the path.

The two-engine order is implemented and exercised with a single library; a *second* EP library was
not available to try it against (this ORT build ships no ROCM/HIP EP and there is no gfx1201 HIP EP
plugin on the box), so treat a real NPU+GPU session as designed but unmeasured.

The ops list is deliberately one entry long. A plugin EP that claims a node it cannot run makes a
graph fail where it used to work, so ops are added only with a passing proof beside them.

Not part of this, and never linked or shipped here: AMD's VitisAI execution provider wheel. This
engine talks to the NPU through its own runtime ([releases.md](releases.md#private-components)),
and an ORT graph served by `1bit` executes our EP's kernels, not VitisAI's.
