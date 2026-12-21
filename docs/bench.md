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

# How the numbers are measured: tools/bench.py

`tools/bench.py` measures `1bit serve` configurations against each other. It is how the serve
numbers in these docs are taken, and how a [recipe](recipes.md) earns its place.

```sh
tools/bench.py -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
    --config base= \
    --config dflash='--dflash Qwen3.8-27B-DFlash2-q8_0.gguf' \
    --rounds 2 --lock ~/.cache/lax-decode/box.lock --json one-server.json
```

## Method

- **The tool runs every measurement.** Each configuration gets its own fresh `1bit serve`,
  started, measured and stopped by the tool. A number in a table is one the tool measured, not
  a prediction or an earlier run.
- **The first `--config` is the baseline**, measured in the same run as the others. Every other
  row reports its change against that baseline's median.
- **Interleaved rounds.** With `--rounds N` the configurations run A B A B ..., so drift on a
  shared box (thermal, another job on the memory bus) hits all of them alike.
- **One lock for a shared box.** `--lock FILE` holds that flock for the whole run. Other jobs
  that take the same lock (big model loads, other benchmarks) cannot overlap it.
- **Best and median.** Each cell is the best and the median over all runs. The median is what
  the change is computed on.
- **What else was on the device.** Every round records who else held a *compute* queue
  (`/dev/kfd`, `/dev/accel*`), plus the sclk range and the card's own temperature (its hwmon, not
  the CPU's Tctl that `max()` over every sensor used to return), before and after the measurement;
  the `--json` carries them under `witness` and `box_shared`, and a shared round says so on stderr.
  `box_shared` is deduped by pid and is the same set the warning printed: `--strict-render` adds
  render-only holders to both, so the console and the record cannot disagree. A row taken beside
  another job is still a row, but you can see that it was not alone — two runs 25 minutes apart with
  identical counters were 2.2× apart on wall time because engine CI was sweeping the same iGPU
  queue. The same rule applies to `tools/device_holders.py --run -- CMD`, which is the ticket-shaped
  version of the witness: it exits 3 when the window was shared and the command succeeded, keeps the
  command's own status when it did not (a crash outranks a dirty window, and a silent 3 would hide
  it), and records `dropped_samples` so a witness that lost a `/proc` or sysfs read cannot pass a
  window off as clean without saying how many samples it dropped.
  ([engine#4109](https://github.com/1bit-MONSTER/engine/issues/4109)).
  A graphics-only holder (a browser's render node, which every desktop process has open) is
  reported and not counted as contention; `--strict-render` counts it too.

## The load mode is part of the measurement: `-lm mmap` versus `-lm none`

A prefill comparison whose arms differ in load mode is partly measuring the loader, not the kernel. Measured on one
`gpu-hold` ticket, ABBA order `A C C A` (A = `-lm mmap`, C = `-lm none`), `REPS=3` per slot, Qwen3-4B-Q4_K_M at
`-dev HRX0 -ngl 99 -fa 1 -p 512 -n 32` (engine#1668):

| arm | prefill pp512 | decode tg32 | own peak GTT |
|---|---:|---:|---:|
| `-lm mmap` (default) | 3 181.97 t/s | 77.98 t/s | 5 495 MiB |
| `-lm none` | **3 737.19 t/s** (1.1745×) | 76.69 t/s (0.9835×) | 6 099 MiB (+604) |

**Why, from the code rather than from the ratio.** llama.cpp's loader refuses to put a weight in the *device's host buffer
type* while mmap is on: `src/llama-model-loader.cpp:1277` redirects such a tensor to the plain CPU buffer type. HRX exposes
`HRX0_HOST` as exactly that host type (`ggml/src/ggml-hrx/ggml-hrx.cpp:885`, registered as the device's host buffer type at
`:1423`). So the two modes differ in *where three of the model's weights live and therefore where their matmuls run*:

- `-lm none`: those tensors keep `HRX0_HOST`, the backend materialises them into device buffers on first use, and their
  matmuls dispatch on HRX against device-resident weights — the +604 MiB of GTT and the faster prefill (prefill touches
  every weight, so it sees the difference; decode touches a few per token, which is why it moves only −1.6 %).
- `-lm mmap` (default): the same tensors are pushed to plain CPU buffers, so their matmuls execute on the CPU.

That also explains why the effect is invisible in the byte-for-byte identical decode rate and why the extra memory is BO
bytes rather than slack: three more ~306 MiB tensors become device-resident (3 → 6).

**The rule that follows:** record `-lm` in the row, hold it constant across the configurations of a comparison, and never
quote a prefill delta measured across it. `-lm none` is not a lever to ship on the strength of one measurement — it costs
GTT on a box where GTT is the scarce resource, and the honest statement is the mechanism above, not the percentage.

**How it is selected in a server (engine#1668).** The measurement above was taken with `llama-bench`/`llama-server` directly, and
`1bit serve` hard-coded `--load-mode mmap` for its child, so the lever could not be reached where prefill actually costs
time-to-first-token. It now passes that flag **only when the operator has not chosen a mode**: set `LLAMA_ARG_LOAD_MODE=none`
(the child's own variable, so there is one mechanism rather than two) and the flag is omitted, letting the environment value
ride. The default is unchanged, and the 604 MiB of GTT the `-lm none` row records is the price of asking — a per-model cost on
a box where the pool budget is the scarce resource (engine#1711), which is why this is an override and not a new default.

## What is measured

- **Prompt:** one long prompt (default: the first 8,000 characters of `docs/*.md`, about 1,800
  tokens; `--prompt-file` to change it), `--prompt-reps` times (default 5). It is reported as
  serve reports prompt tok/s, so context checkpoints and a drafter's own prompt pass are included.
- **Decode:** 256 greedy tokens (`--decode-tokens`) on three chat prompts, `--decode-reps` times
  each (default 3):
  - **code:** an ISO-8601 parser with tests;
  - **prose:** how a B-tree insert works;
  - **short:** a one-sentence translation.

  Drafters behave differently on the three, so all three are reported.
- Thinking is off and the prompt cache is off for every request.
- **Who times it.** Rates come from the backend's `timings` (llama-server's `prompt_per_second` and
  `predicted_per_second`) when the reply has them. The in-process GGUF route of `1bit serve` (no
  `--llama-child`) reports none, so bench.py times those requests itself:
  - prompt is `usage.prompt_tokens` over the wall time of a `max_tokens` 1 request. That includes one
    decode step and the HTTP hop, so it reads slightly low.
  - decode is streamed chunks minus one over the time from the first chunk to the last.

  The table names every client-timed config, and the JSON records `timing: "server"` or `"client"`
  per round. Compare client-timed rows with each other, not with server-timed ones.

`--json FILE` keeps every raw measurement with the configurations and the time. Serve's own log
for each configuration goes to `--log-dir` (default `bench-logs/`), including the
[recipes](recipes.md) it applied.

Each configuration's record also carries `served_through`: `/health`'s object when `1bit serve` went
through Lemonade's backend instead of loading natively (engine#3849 / #4695), or `null` for a native load.
A served-through row also says so on stderr and is not a native measurement (docs/serve.md, "Served through
Lemonade"). `tools/kat.py`'s report JSON carries the same field for the hw-gate per-model rows.

`tests/bench_selftest.sh` (ctest `bench_selftest`) runs the tool against `1bit serve` with
`tests/fake_backend.py` behind it, without a GPU.

## The prefill flash-attention ratio: `tools/fa_ratio.py`

Whether the HRX flash-attention path is worth anything for prefill is an end-to-end question here, because the two
instruments that would answer it per dispatch are closed on this hardware:

- `rocprofv3` records **nothing** for HRX — the runtime `dlopen`s its own ROCr and writes its own AQL packets, so a
  profiler that intercepts the system ROCr never attaches;
- the runtime's own HAL profiler (`HRX_PROFILE_MODE=dispatch` with `HRX_PROFILE_FILE`) produces **no file** on a shipped
  payload, and adding `HRX_GPU_DEBUG=1` — the only way its sink and begin paths report failure — prints nothing either,
  which means the sink-owning path is not executed there.

What is left is the comparison a user can make with the shipped binary: the same model and shape with `-fa 1` and with
`-fa 0`. `tools/fa_ratio.py` runs that comparison in **adjacent pairs** (one `-fa 1` and one `-fa 0` back to back, with
the pair order alternating so slow drift cancels) and reports the **median of the per-pair ratios**, not the level of any
arm — because on a shared box the levels move by an order of magnitude inside one ticket while a pair taken seconds
apart moves far less.

A run is only quoted when its own pairs agree: with fewer than three pairs, or with `max/min` of the ratios above
`--tolerance` (default 1.25), the tool prints `VOID` and exits 3. Measured on a Strix Halo box with a 0.6B model at
pp2048:

| run | pairs | median ratio | spread | verdict |
|---|---|---|---|---|
| quiet box | 4 | **1.273×** (1 774.17 / 1 388.34 tok/s) | 1.08× | ACCEPTED — the FA path is worth ~21 % of the `-fa 0` time, 0.156 ms per 2048-token forward |
| busy box (load 73, 20 GiB of foreign models resident) | 3 | — | 9.29× | VOID — the same arms spanned 161 to 1 773 tok/s |

Before it starts, the tool refuses a box that cannot produce a quotable run: a 1-minute load average above `--max-load`
(default 60), `/sys/class/drm/card0/device/gpu_busy_percent` above `--max-gpu-busy` (default 5), or another `llama-server`
**holding** more than `--max-resident-gtt-mib` of GTT (default 256) — three resident servers inflated an earlier measurement by up
to 15 %, and refusing beats averaging. The last test is by *held device memory*, not by existence, because the reference box runs
two permanent embed servers (`:8090`/`:8095`) that no lane may stop: measured there, six `llama-server` processes were up and only
three held GTT (5 492 MiB, 32 240 MiB, 298 MiB), so a server that exists but holds nothing does not block a run and
`--skip-preflight` stays the exception rather than the normal path. `--skip-preflight` exists for a deliberately contended run,
never for a number anyone intends to quote.

The verdict refuses a run that came out **short** as well as one that disagrees: if fewer pairs are usable than `--pairs` asked
for, it prints how many runs produced no rate row and returns VOID, because a silently short run is the same class of error as a
silently shifted pair.

`-fa 0` is usable only below roughly 5.4k context on this route (it segfaults above that), which is why the default shape
is pp2048. The self-test (`ctest fa_ratio_estimator`) exercises the estimator without a GPU: it accepts agreement, refuses
disagreement, and checks that a run whose row failed to parse cannot shift the arms of the pair after it.

**A bench table is only a measurement if its backend initialised (engine#2858).** A `llama-bench` run whose HRX runtime
failed to initialise still prints a complete results table, labelled `backend HRX`, from whatever path it fell back to.
Measured on a shipped bench tree on a box it was not built on: IQ1_S `pp512` **11.22** on 2026-11-18 and **73.61** on the
same tree a day later, while **both** logs carried the runtime's own sentence —

```
hrx_gpu_initialize(0) failed: … symbol 'hsa_amd_queue_create' not found in library
ggml_hrx: the HRX runtime did not initialise, so this backend registers no devices
```

— so neither number was an HRX measurement, and the table is the only artefact anybody keeps. Before a rate from a bench
log is quoted, check the log:

```
python3 tools/ci/hrx_bench_backend_check.py --log bench.log     # 0 initialised, 1 it did not, 2 cannot tell
```

`2` is not a pass: an empty log, or one with no result row and no runtime verdict, does not say a backend initialised.
The check exists because the failure is silent in the artefact — the table looks the same either way.

**The JSON says which build it measured, and the tree says which lowering (engine#2858).** `--json` writes a
`provenance` stanza: `engine_rev`/`engine_dirty` of this checkout, `binary_sha256` of the `--onebit` binary actually run,
and — when the binary sits in a build tree that carries `bench-stamp.txt` — that tree's own facts, including
`loom_or_iree_rev` read out of the code objects the build emitted. A tree without a stamp keeps the explicit string
`unknown` for each one; `stamp_matches_checkout` says whether the tree's recorded engine is this checkout, which is the
question that could not be asked at all when both sides of an 11.22-vs-56.5 comparison looked like real numbers.

## Third-party parity rows

A third-party engine measured against ours on the same file (prefill + decode tok/s over 3 alternating warm
rounds, same-top-1 + KLD vs a named reference, peak GTT/RAM, one TSV/markdown row) is `scripts/parity-row.sh`:
see [parity-row.md](parity-row.md).
