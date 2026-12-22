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
# HRX hardware gate

`ci.yml` runs on a GitHub runner with no GPU, so it cannot see an HRX kernel or pin that computes
the wrong thing. Eight HRX correctness bugs were found by hand within ten days: #308, #309, #310, #313, #318, #319, #369
and #370. The hardware gate checks every HRX pin bump, and every PR that asks for it, on the Strix Halo box before merge.
It gates the llama.cpp route, which stays as the GPU fallback while models move to Loom; a model's move to Loom
has its own gate ([#3158](https://github.com/1bit-MONSTER/engine/issues/3158)).

## When it runs

`.github/workflows/hw-gate.yml`, job `hw_gate`, on the self-hosted runner `strixhalo-bench`
(`[self-hosted, strixhalo, bench]`, the runner hrx-build.yml uses). It used to ask for the `pr-agent` label of
`strixhalo-engine`, which has been offline since the box was reinstalled as an appliance, so the job queued and never ran.
It runs on:

- **A labelled PR.** Add the label `hw-gate` to a PR from this repository. Adding the label starts
  the job, and every later push runs it again.
- **Every PR that bump-hrx opens** (branch `bump-hrx/*`).
- **By hand.** Actions -> hw-gate -> Run workflow, with a ref (a branch, tag, `pull/N/head`, or the **full
  40-character** commit SHA — a short SHA is not a ref, and `actions/checkout` fails before the job starts).
  The run posts the commit status `hw-gate` on the commit it checked, so a PR shows the result.

The runners this page names - `strixhalo-bench` now, `strixhalo-engine` before - are installed and
supervised as one recipe: a restart policy, an OOM guard and a dedicated user, so a build that dies cannot take the box's
other jobs with it. That install, and the 2026-11-08 outage that the missing restart policy turned into four hours, are in
[ci-runners.md](ci-runners.md).

A pin bump raised **by hand** must therefore do one of the two automated things: name its branch `bump-hrx/<sha>`
(the `bump-hrx` workflow's own convention) or add the `hw-gate` label. Neither is a formality - without one the job
does not run and the PR simply reads `hw_gate: skipping`, which looks like a pass in a list of ticks (engine#672: a
hand-raised llama.cpp bump on a `1bit/bump-hrx-<sha>` branch went to merge with no gate status until the label was
added; the gate then ran normally).

PRs from forks never run there: the runner is the owner's box.

## The HRX build check

The gate runs only when asked, and `ci.yml` builds the engine without `ONEBIT_HRX`. So until engine#1077 no job
compiled `ggml/src/ggml-hrx` at PR time, and every pin bump merged that week read `hw_gate: skipping`.
`.github/workflows/hrx-build.yml`, job `hrx_build`, closes that gap without the hardware: it configures the engine with
`-DONEBIT_HRX=ON` and builds `onebit`. That builds `llama_hrx` (the pinned llama.cpp with `GGML_HRX=ON`, and the pinned
hrx-system) through `cmake/hrx.cmake`, then links `onebit` with its HRX wiring.

- **When.** On every same-repo PR that changes an input of that build: the `third_party/llama.cpp` or
  `third_party/hrx-system` gitlink, `CMakeLists.txt`, a `cmake/tests-*.cmake` family file, `cmake/hrx.cmake`,
  `config/hrx-toolchain.config`, `config/hrx-system-hold.config`, `app/serve.cpp` (the HRX wiring) or the workflow itself. It also runs by hand
  (Actions -> hrx-build -> Run workflow). It needs no label.
- **Configure only, for a test registration.** A PR whose only change among those inputs is a ctest registration
  added to `CMakeLists.txt` or to a `cmake/tests-*.cmake` family file it includes (`add_test(...)`,
  `set_tests_properties(...)`, `set_property(TEST ...)`, with comments and blank lines) still configures with `-DONEBIT_HRX=ON` but skips the compile. Such a line creates no target and sets no
  flag. It is still evaluated at configure time, including inside `if(ONEBIT_HRX)` blocks that `ci.yml` never
  configures, which is why the configure stays. Files outside the inputs above (the new test's own script, docs) do not
  count: on their own they do not run this job. `tools/ci/hrx_build_scope.py` decides, and it builds whenever it is
  unsure: a line that is not a registration, a registration inside `foreach`/`function`/`macro`, a pure removal, a
  `CMakeLists.txt` entry with no changed lines (a mode change or rename), or a crash. Every changed line in **every**
  registration file is read, so a target change in a family file next to an `add_test` in `CMakeLists.txt` builds.
- **Where.** On the box's bench runner (`strixhalo-bench`, `[self-hosted, strixhalo, bench]`), with TheRock at
  `/opt/rocm-therock`, under the in-tree `scripts/thermal-run.sh` (it pins no cores; the build runs `-j 4`). That is not the gate's pr-agent runner, which a cold build would hold
  while every PR-Agent review queued behind it. It takes no GPU token and no NPU lock. Fork PRs never run it. It costs
  no GitHub Actions minutes. The token is read-only, and the build tree persists in `~/.cache/hrx-build/bench` on the
  box, so a later run rebuilds only what changed.
- **Memory.** The box is shared, and on Strix Halo GTT is host RAM. Before it compiles, the job waits for 24 GB of
  `MemAvailable` (`scripts/mem-wait.sh`, polled once a minute for up to 15 minutes). If memory doesn't free up, the job
  fails with the reading, and a re-run is the fix. The compile itself runs under `scripts/mem-guard.sh --term 12`,
  which stops the whole `thermal-run` scope if `MemAvailable` falls below 12 GB. **Exit 143 in a build step is
  that guard, not a compiler failure**: the step log has a `GUARD: MemAvailable N GB < 12 GB` line just above it, the
  runner is still alive, and a re-run once memory frees is the fix. On 2026-11-08 both self-hosted
  runners were OOM-killed, the second time 76 s after a restart handed this job a compile (engine#1504).
- **What it is not.** It is a compile and link check of the public plumbing only. It does not build the private HIP
  add-on (the gate builds that) and does not dispatch anything. Green means the pinned pair builds into the engine. It
  does not replace the `hw-gate` label on a pin bump.
- **Two trees: static and dynamic-backend (the shipped default).** The main tree is `-DONEBIT_HRX=ON
  -DONEBIT_LLAMA_HRX_DL=OFF` (`~/.cache/hrx-build/bench-build`), the only configuration in which the fork's HRX test
  suites (`test-hrx-ops`, `hrx-ops-test`) exist (engine#4575). A second tree, `~/.cache/hrx-build/bench-dl`, is
  configured `-DONEBIT_HRX=ON` with the default `ONEBIT_LLAMA_HRX_DL=ON` — the shipped shape, `libggml-hrx.so` a
  module beside `1bit` (engine#4356, BACKLOG 12-16) — and its `fork_ctest_known_fail` row runs against
  `tools/ci/ctest_known_fail_dl.txt`, which `tools/ci/fork_ctest_known_fail.sh` picks from the build tree's CMakeCache
  (`GGML_BACKEND_DL:BOOL=ON`). Under DL `ggml-cpu` is a module, so the four fork tests that assume a statically linked
  CPU backend (`test-sched-unplaced`, `test-backend-tensor-get-abort`, `test-kv-zero`, `test-hrx-no-device`) are
  triaged in that list with their reasons; any other failure there is new.

> **From 20:01 to 21:52Z on 2026-11-09 this job failed on every branch that ran it, and a red badge was not a signal** (engine #1733).
> Three errors sat in `third_party/llama.cpp`'s own HRX backend — `ggml-hrx.cpp:517,610,854`: a `void` return tested as
> `bool`, and two declarations that differ only in return type — on every branch measured (five of them), and #1681's pin bump
> failed the same way at 9m15s while its `build` was green. It was a property of the pin, and the pins say so:
>
> | | `hrx-system` | `llama.cpp` | result |
> |---|---|---|---|
> | red window, 20:01–21:52 (`8f124f906`; 13 of the 15 failing runs) | `7f4236924` | **`8f124f906`** | failure |
> | 21:00, 21:01 (`1bit/pack-blocked-*`) | `7f4236924` | `b970d85ba` | failure, **unexplained** (see below) |
> | first green, 21:41 (`bump-hrx/60ae4c935`) | `7f4236924` | **`60ae4c935`** | success |
> | green from 22:04 (`bump-hrx/831629fe` 00:21) | `7f4236924` | `831629fe9` | success |
>
> `hrx-system` is the same throughout and `llama.cpp` is not. At `8f124f906`, `ggml-hrx.cpp` declares `device_free_total`
> twice — `void` from #252's forward declaration at `:383`, `bool` from #240's eight hundred lines later — so the
> translation unit cannot compile. **The pin that closed the window is `60ae4c935`, from #1736**, which carries the fork
> fix (llama.cpp #260, `4e570337a`): it is green from 21:41Z, before `831629fe` existed. #1759's `831629fe` is a *later*
> bump (green at 00:21) and did not end the window — an earlier version of this paragraph credited it, which the runs
> contradict. The window closed because the pin moved, not because the failure was transient.
>
> **Two of the fifteen failing runs are not this failure**, and saying so is the point of a window: `21:00`
> (`1bit/pack-blocked-extract`, run 42698418833) and `21:01` (`1bit/pack-blocked-rowmajor`) ran on the **older** pin
> `b970d85ba` with the same `hrx-system` `7f4236924`, and I could not re-verify whether that pair built green earlier
> (those commits are no longer fetchable), while `gh run view 42698418833 --log-failed` returns nothing. So: thirteen runs
> on `8f124f906` are the redeclaration, two are unexplained, and neither is evidence for the other.
>
> One red run after the window is worth knowing about, because it is not this failure: `2026-11-10 02:23` on `1b02be9`
> (pin already `5514ebea`) failed in **"Wait for memory (or refuse)" with exit 75** — `gh run view 42742403894
> --log-failed` — a memory gate on the box, not a compile error. A red `hrx_build` on a pin newer than `60ae4c935` is
> therefore not evidence that this break returned.
>
> So read a red badge as meaningful, and treat a `llama.cpp` bump whose run leaves `hrx_build` red as a bump that has not
> landed — which is what the `hw-gate` label is for, and what #1768 did before merging (`hrx_build` pass, 1m10s). If a red
> run ever returns without the pin changing, that run's own log is the evidence.

## What it checks

`scripts/hw-gate.sh` builds this checkout's HRX pair (`third_party/llama.cpp` and
`third_party/hrx-system`) with the configuration of `cmake/hrx.cmake`, plus `test-backend-ops`
and `llama-perplexity`, with the private HIP kernels compiled in as the release builds them: the
private add-on at the commit the release config pins, fetched by
the private-fetch helper with the runner box's `gh` login and passed as
`GGML_HRX_HIP_ADDON_DIR`. A llama.cpp pin and an add-on pin that do not compile together fail
the build step (2026-10-20: an add-on pin used a kernel-side type the pinned
llama.cpp did not have yet), and so does a build whose `libggml-hrx.so` lacks the add-on. A box
that cannot read the add-on stops with exit 2; `HW_GATE_PRIVATE=0` gates the public plumbing
only. On a failed build the job log shows the compiler's error lines without their source
excerpts, since the log is public and the add-on's sources are not. It then runs six checks:

| check | what | catches |
|---|---|---|
| ops | one `test-backend-ops -b HRX0 -j 4` run over MUL_MAT, MUL_MAT_ID, FLASH_ATTN_EXT, GATED_DELTA_NET, SSM_CONV, GET_ROWS, ROPE, RMS_NORM, SOFT_MAX | a kernel that disagrees with the CPU (#310, #313, #370, the IQ ports) |
| fa-decode-q8 | the add-on's own long-context decode-attention check against a double-precision reference, quantised K with both cache value types and two head groupings, six runs in one hold | a mixed cache-type bug `test-backend-ops` cannot see: it has no `FLASH_ATTN_EXT` case with K and V of different types |
| kat | `tools/kat.py check` on five models (below), against `tests/golden/hw-gate/kat-<model>.json` | wrong answers, empty replies, NaN logprobs, nondeterminism, cached-prefix and multi-ubatch bugs, drift from the release pin (#308, #309, #315, #318, #319, #369) |
| kld | `llama-perplexity --kl-divergence` on wiki.test.raw, 512 tokens x 8 chunks, against base logits stored at the release pin | small numeric drift that greedy answers do not show |
| needle | `tests/hrx_long_prompt.py`: the 320-record vault-code needle (7.1K tokens on Qwen3, 7.4K on ZAYA1) on Qwen3-0.6B and ZAYA1-8B | #319, #369 |
| placement | every graph the server scheduled for each model (load, warmup, the kat prompts, the needle) is all on HRX, read from ggml-hrx's placement report | a pin that leaves a node on the CPU, which `1bit serve` now refuses to load by default ([serve.md](serve.md#off-hrx-placement-strict-by-default)) |

The models (`MODEL_TABLE` in the script, files under `~/models`):

| name | file | covers | kat repeats | needle |
|---|---|---|---|---|
| qwen3-0.6b | Qwen3-0.6B-Q4_K_M.gguf | small dense K-quant | 3 | yes |
| zaya1-8b | zaya1-8b-Q4_K_M.gguf | ZAYA1 (16 experts, 1 active per token), K-quant | 2 | yes |
| qwen3.8-27b | qwen38/UD-Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf | gated delta net + attention hybrid, Unsloth dynamic mix | 2 | no |
| qwen3.6-35b-a3b | qwen36/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf | qwen35moe: 256 experts, 8 active per token (MUL_MAT_ID with top-8 routing; IQ4_XS / IQ3_S experts) | 2 | no |
| qwen3-4b-iq4xs | Qwen3-4B-IQ4_XS.gguf | an IQ quant (IQ4_XS matmul and GET_ROWS) | 2 | no |
| qwen3-0.6b-kq8 | Qwen3-0.6B-Q4_K_M.gguf, served with `-fa on -ctk q8_0` | a q8_0 K cache with an f16 V cache | 2 | yes |
| qwen3-0.6b-kvq8 | Qwen3-0.6B-Q4_K_M.gguf, served with `-fa on -ctk q8_0 -ctv q8_0` | q8_0 K and V caches | 2 | yes |

The qwen3-coder-30b-a3b row (Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf, 128 experts) is out of the table until
#2494 closes (engine#2501): its multi-token prefill faults the GPU, so every gate run would reproduce that crash
trigger. The row stays in `MODEL_TABLE` as a comment; re-enable it when #2494 closes.

The last two rows give `llama-server` extra arguments (the fifth column of `MODEL_TABLE`). Their kat
needle (about 4.7K tokens) and the 7.1K-token needle decode past 1,024 KV cells, where the add-on's
split decode kernel (`fa_decode_q8_d128`) takes over from its prompt kernel; the short kat cases
decode through the prompt kernel with one query. Both bugs of gpu-kernels #11 showed only on that
path: a launch parameter registered on the wrong kernel (every long decode failed with "compiled
ABI does not match manifest", HTTP 500) and an f16 V read that covered dims 0..31 only. The rows
run kat, the needle and placement but not kld, since a KLD base is stored per model file and
recorded with the default f16 cache.

The per-model JSON the gate writes (`kat.py --out`) records the server's `/health` `served_through` object when the
route answered through Lemonade's fallback (engine#3849 / #4695), or `null` for a native route, so a fallback row
cannot be read as a native one. `tools/bench.py --json` records the same field per configuration.

kat repeats every case and fails on any of:
- a missing expected answer;
- an empty reply or a NaN logprob;
- two different texts for the same request;
- text that leaves the golden before token 8;
- a logprob more than 0.5 from the golden.

The gate calls kat with `--prime` (engine#4452): one request per case runs FIRST - the **fresh**
answer - and the repeats after it form the determinism pair. After the long pre-warm the fresh
request of a prompt could answer differently from the repeats (`varied-1620w` on zaya1-8b: the fresh
answer was the golden's `7341. Answer with the number only.`, the repeats said `7341.`).

That difference had a **named, not general** allowance for engine#4452: `KAT_KNOWN_FRESH_NONDET` in
`scripts/hw-gate.sh` passed `--known-fresh-nondet <cases>` to kat for the measured pair only, and the
gate reported its own row, `kat-first-request-nondet <model>`: **KNOWN** while the mismatch was seen,
**FAIL** ("the known mismatch is gone: drop the allowance") the day it disappeared. It did: the
zaya1-8b `varied-1620w` fresh answer and repeats agree on gpu-kernels #3 (the `fa_prompt_f16`
masked-V fix, pinned by engine#4598), so the allowance table, the row and the `--known-fresh-nondet`
pass-through were removed with that pin bump. Every case now keeps the golden-vs-repeat drift FAIL.

KLD thresholds live per model in `tests/golden/hw-gate/manifest.json` (`limits`). The defaults are:
- mean KLD at most 0.01;
- KLD p99 at most 0.2;
- the same top token at least 95% of the time.

A rerun at the recording pin gives 0 on every one.

The placement check reuses engine #390's report. The kat server runs with `GGML_HRX_REPORT=2`
(one line per graph) and `-lv 4` (llama-server drops the library's INFO lines below it), and with
`GGML_HRX_STRICT=0`, so a node off HRX is counted rather than aborting the server and losing the
kat. `tools/hw_gate_manifest.py placement` then reads the server log the way serve does:

```
placement_observer: placement: 512 nodes, 0 off HRX (none), 1 graph splits
```

Any graph with a node off HRX fails the check, with the worst graph's counts and op types
(`20 of 354 nodes off HRX (MUL_MAT x 20), 5 graph splits; 1 of 41 graphs had nodes off HRX`). A
log with no report at all fails too: the check saw nothing. With `--phases placement` alone the
server answers one short chat request instead of the kat, so a prompt graph and decode graphs are
scheduled. The judge's verdicts are in `tests/hw_gate_test.py` (ctest `hw_gate_judges`).

One `test-backend-ops` case has a history of intermittency (KNOWN-ISSUES.md, engine#370, **closed as not
reproducing**: `MUL_MAT(type_a=f32,type_b=f32,m=1,n=1,k=2048)`, about 1 run in 40 when it was seen). When that is the only
failing case, the case runs alone three more times and the check passes if all three are clean;
the summary says so.

## Box etiquette

The gate shares the box with other work. It takes the GPU nine times: once for all the ops, once
for the fa-decode-q8 runs, and once per `MODEL_TABLE` row (the server for kat and the needle, then
llama-perplexity for the KLD, in one hold).
Before the first of them it takes the fleet's GPU token, `~/GPU-TOKEN`: the file long GPU jobs
(Hyperloom, agents' benchmark holds) write their name into while they own the GPU. The gate waits
while another job holds it, up to `HW_GATE_TOKEN_WAIT` seconds (default 3600), logging the holder;
then it writes `hw-gate <run> pid <pid> <time>` into it and removes it on exit, only if the content
is still its own. A wait that times out fails the run with exit 2 and names the holder. Two gate
runs on 2026-10-20 (#481) died with "server failed (rc 137)" while Hyperloom held the token and
loaded models of its own. Hyperloom's own token_take waits while a `scripts/hw-gate.sh` process
exists, so the two take turns. `HW_GATE_TOKEN=none` skips the token for a caller that already
holds it.

On the appliance each device step also takes a `box-hold` ticket, by default for **both** devices
(`box-hold both`): a `gpu`-only ticket excludes lanes that hold a ticket but not a CPU job or a
`1bit serve` sharing the host threads, and one of those was making the 27B row 13x slow (engine#4452,
attempt 5). `HW_GATE_BOX_HOLD_DEV=gpu` restores the smaller ticket for a box that runs the gate beside
NPU work. A run shares one held ticket across its steps: it is sized from `HW_GATE_STEP_EST_S`
(default 600 s) and the longest step this run has measured, re-taken when the time left no longer
covers the next step, and released on exit. On the way out the gate releases the ticket and the GPU
token, then reaps every process it started that outlived its step and names each on stderr.

Each of those steps:
- **No NPU lock.** A GPU step takes no `~/npu.lock` at all (engine#682): the NPU and the GPU run at the same
  time on this box by measurement, not by assumption — engine#673 measured a GPU-busy NPU stream keeping
  ~87 % of its bandwidth (7.40 GB/s against 8.2–8.5 idle; 10.5–10.9 ms → 12.0 ms per launch; 160/160
  byte-exact, zero resets). The lock is what the **NPU phase** takes, below, because an NPU dispatch must
  not overlap another NPU dispatch.
- **Heat.** It waits for Tctl to drop to 75 C, then runs under the in-tree `scripts/thermal-run.sh` (the workflow sets `HW_GATE_THERMAL`; a by-hand run of the script defaults to `~/lb/thermal-run.sh`), which freezes it at 78 C and kills it at 93 C. The wait happens before the `box-hold` ticket is asked
  for, not inside it: inside, the wait came out of the step's own budget (run 49161498015 logged 3018 s of
  heat and memory waiting and `ops` was killed at 3084 s with most of that spent waiting). The `--cool`
  child is told the wait is done (`HW_GATE_COOLED=1`, a command prefix rather than an exported flag) so
  every step pays its own wait.
- **Memory.** It runs under `scripts/mem-guard.sh --term` (stops the step below 12 GB MemAvailable; `--term` because the guard's default SIGKILL ends `thermal-run` but leaves the step it started running, with its memory). Before a step starts, `tools/mem_budget.py` estimates it. A step that would take GTT to 95 GiB or more (the engine#315 fault zone), or past MemAvailable, is refused. The gate then waits for memory to free up and retries every minute, up to ten times (`HW_GATE_MEM_RETRIES`). It gives the GPU token back for each of those waits and takes it again before the next try, because the jobs holding the memory may be queued behind the token. Under the `gpu-hold` wrapper the ticket belongs to the wrapper and stays held.
- **Code publication.** A kernel publication that outlives its budget is retried once and reported as a
  warning (llama.cpp #589), but a cold JIT of a big kernel set can still outlast the library's 60 s default:
  run 48216654809 lost `kat qwen3.8-27b`, `kat qwen3.6-35b-a3b`, the needle and the `FLASH_ATTN_EXT
  kv=8192` ops cases to it. The gate exports `HRX_CODE_PUBLICATION_TIMEOUT_MS` (default 600000;
  `HW_GATE_CODE_PUBLICATION_TIMEOUT_MS`, or that variable itself, overrides it), so `test-backend-ops`,
  `llama-server` and `llama-perplexity` all get a budget they can meet; the library clamps it to
  [1 ms, 1 h] (engine#3916).
- **Keep-alive beside every GPU program.** An HRX code publication on an otherwise idle device can wait
  for another process to create and destroy KFD queues, so a fresh server's first long prefill stalled in
  120 s steps (engine#4452 comment 7726343982: 30/30 rounds with no second process on HRX0, 0/20 with an
  idle one). The gate starts `tools/hrx-keepalive.c` — built here with `cc -O2 … -ldl`, no ggml headers —
  for every device step, `--lib-dir` the step's binary directory and `--watch` the step's pid;
  `HW_GATE_HRX_KEEPALIVE=0` turns it off. `1bit serve` starts the same binary beside every HRX route
  (`ONEBIT_HRX_KEEPALIVE=0`). **A lane's own ticket is not covered:** before `test-backend-ops`,
  `llama-perplexity`, `llama-bench` or a bare `llama-server` inside a ticket, start
  `hrx-keepalive --lib-dir <dir holding the server's libggml> --watch <pid>` beside it (BACKLOG 12-15,
  pi-npuload). It opens HRX0 through the server's own `libggml`/`libggml-hrx.so`, submits no work, exits 0
  when the watched pid ends, and dies with its parent (`PR_SET_PDEATHSIG`).
- **Pre-warm.** After `/health` and before kat, the serve step sends one request with a deterministic
  ~3.3k-token prompt (`HW_GATE_WARM_CHARS`, default 13200; `max_tokens: 1`, `temperature: 0`,
  `cache_prompt: false`) so the HRX kernel publication is paid outside kat's 600 s request budget.
  Its duration is recorded as `warm-<model>-s` beside `t-<model>-loaded` and its timeout is
  `HW_GATE_WARM_TIMEOUT_S` (default 1500). A warm that fails is logged with its rc and does not
  fail the row. The warm stays in the server kat runs on: the publication is per-process, so a
  fresh server after the warm paid it again and the gate keeps one server per step.
- **Neighbours are named.** Before a step the gate lists every process on the device or the coder
  port that is not part of its own tree, and the host-CPU consumers of the last second: two
  `/proc/<pid>/stat` reads `HW_GATE_HOG_SAMPLE_S` apart (default 1 s), printed when at or above
  `HW_GATE_HOG_MIN_PCPU` (default 10 %), busiest five. Both are warnings, not gates: a slow row
  gets a suspect named beside its `rc=124`.
- **The PR-Agent model.** coder-llm (Vulkan, :8090) loses its device when long HRX dispatches starve it. The gate used to run on `strixhalo-engine`, the runner that also ran the pr-agent jobs, so no review generated during the gate; that runner is gone and the gate runs on `strixhalo-bench`. Before each step the gate waits for coder-llm's slots to be idle. Afterwards it reports any new `ring ... timeout` in the kernel log.

The build runs under thermal-run too, and resumes after a thermal kill. Build trees and ccache
persist under `~/.cache/hw-gate`, so a PR that does not move the pins rebuilds in seconds.

The build has its own memory check (engine#1504: on 2026-11-08 both self-hosted runners were OOM-killed 76 s
after a restart handed them a compile). Before it compiles, the gate waits for 24 GB of `MemAvailable`
(`scripts/mem-wait.sh`, polled once a minute for up to 10 minutes; `HW_GATE_BUILD_MEM_FLOOR`,
`HW_GATE_BUILD_MEM_WAIT`). If memory does not free up, the build is not started and the gate exits 2 with the
reading. The compile runs under `scripts/mem-guard.sh --term`, which stops the whole `thermal-run` scope
below 12 GB (`HW_GATE_MEM_FLOOR`). A guard stop is exit 2 too and is not resumed: a re-run once memory frees
is the fix. `tests/hw_gate_mem_test.sh` (ctest `hw_gate_mem`) checks all of it with a fake meminfo.

## Goldens: where they live

- **kat goldens are in git:** `tests/golden/hw-gate/kat-*.json`. They are the text and per-token logprobs of every case, a few KB per model.
- **KLD base logits are not in git.** They are 0.4-1.6 GB per model (`llama-perplexity` stores
  the whole vocabulary for every scored token), past GitHub's file limit, and only the gate box
  reads them. They live on that box under `~/.cache/hw-gate/kld/<model>.kld`.
  `tests/golden/hw-gate/manifest.json` pins each one: its sha256, the model file fingerprint
  (size + sha256 of the first 64 MiB), the text's sha256, and the pins it was recorded at. The gate
  refuses a base, model or text that does not match. A private repository would add a token and a
  multi-GB download to every run for no gain while the gate has one box.

Record them again only at a release pin, after the gate passes there:

```sh
scripts/hw-gate.sh --phases build,kat,kld --record   # writes kat-*.json, the .kld files and manifest.json
```

and commit the changed `tests/golden/hw-gate/` files in the same PR as the pin they belong to.

## Inputs on the appliance

On the 1bit OS appliance, the bench runner reads the gate's inputs from **`/data/ci/hw-gate/`** (orchestrator,
27 Nov). The tree is `root:root`, with directories 0755 and files 0644, so it is world-readable and no lane can change
what the gate compares against. The bench runner runs as `bcloud`, the lanes' own account, so "owned by the runner
account" and "not writable by lanes" cannot both hold there. Root ownership is what keeps the second.
`hw-gate.yml`'s prepare step wires the tree in:
- `HW_GATE_MODELS=/data/ci/hw-gate/models`;
- an empty or linked `$HW_GATE_STORE/kld` becomes a link to `/data/ci/hw-gate/kld`. A `kld` dir that holds files is
  left alone.

`tests/hw_gate_inputs_test.sh` drives that snippet. Before the tree existed, run 46014683686 SKIPped kld and all 8
model rows ("input absent"), and `placement` failed with "produced no result row".

Each file was checked against `tests/golden/hw-gate/manifest.json` (size, sha256 of the first 64 MiB, base and text
sha256) and its full sha256 recorded on the box (`sha256sum`, 2026-11-27):

| file (under `/data/ci/hw-gate/`) | bytes | sha256 | source |
|---|---|---|---|
| `models/Qwen3-0.6B-Q4_K_M.gguf` | 396,705,472 | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` | `unsloth/Qwen3-0.6B-GGUF` (`models/pins.json`), copied from the strixhalo backup |
| `models/Qwen3-4B-IQ4_XS.gguf` | 2,270,752,032 | `82aa8394fd5b43eea0c287c88ae932b22f90e192e1288cff94bc39e2d5a97c01` | `unsloth/Qwen3-4B-GGUF` (its LFS sha256), copied from the strixhalo backup |
| `models/zaya1-8b-Q4_K_M.gguf` | 5,567,582,048 | `339cac3addcf2b61abdb171a45f29dd11bb986a6741cf9119ae9a615edd44dcc` | `1bit-MONSTER/ZAYA1-8B-GGUF` (`models/pins.json`), copied from the strixhalo backup |
| `models/qwen38/UD-Q4_K_XL/Qwen3.8-27B-UD-Q4_K_XL.gguf` | 17,659,407,264 | `2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211` | `unsloth/Qwen3.8-27B-GGUF` (`models/pins.json`), copied from ryzen |
| `models/qwen36/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` | 17,730,509,792 | `649d7508507b84638732c4f52c24c8b15843c6dca2f3ff793ae07c14a67ebbb3` | `unsloth/Qwen3.6-35B-A3B-GGUF@a483e9e6cbd5`, downloaded and checked against the LFS sha256 |
| `models/qwen38/wikitext-2-raw/wiki.test.raw` | 1,290,590 | `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08` | wikitext-2-raw test split, copied from the strixhalo backup |
| `kld/qwen3-0.6b.kld` | 619,931,604 | `af6eb4309794905f9535be33cddc779e6ad1a749e03ee59fe2b0509fd971bada` | the dev box's `~/.cache/hw-gate/kld` (strixhalo backup) = manifest `base_sha256` |
| `kld/qwen3-4b-iq4xs.kld` | 619,931,604 | `63062b57e90d482347b72b7c4c9756a6dfd2272c51c074b5b237e47978b7d88e` | same |
| `kld/qwen3-coder-30b-a3b.kld` | 619,931,604 | `0d90e13f5fe99e22f64ddc50653596597b0860f4aab3d2f010735676d5a05c72` | same |
| `kld/qwen3.6-35b-a3b.kld` | 1,013,178,324 | `9a4b5a7b29debdaf2a47db9aeb8d1803aec8f14e33cd4cecf1548c05e0f2f2a1` | same |
| `kld/qwen3.8-27b.kld` | 1,013,178,324 | `8b54bd01647a21134e6d87a799b26ff72a28cf7fc4c89fc59413803085903695` | same |
| `kld/zaya1-8b.kld` | 1,069,596,564 | `08a731199f17c74b20e6205b52d75ae0274004b0ce21847f71c65c4c1aacd44b` | same |

The gate itself still checks each input against the manifest at run time, so this table records the files' origin;
the manifest decides what is accepted. Re-recording at a release pin (`--record`) writes the `.kld` files, which needs
a writable `kld` directory. Do it by hand as root on the box, then copy the new files into this store and update both
this table and the manifest in the pin's PR.

## Running it by hand

```sh
scripts/hw-gate.sh                                     # everything, on this checkout
scripts/hw-gate.sh --phases ops --models qwen3-0.6b    # a subset
scripts/hw-gate.sh --bin /path/to/llama.cpp/build/bin  # check binaries built elsewhere (no build)
```

The settings are environment variables at the top of the script: `HW_GATE_STORE`, `HW_GATE_MODELS`,
`HW_GATE_LOCK`, `HW_GATE_OPS`, `HW_GATE_MEM_FLOOR` and the others. Logs and `summary.md` go to
`$HW_GATE_OUT` (default `~/.cache/hw-gate/runs/<time>`). Exit code: 0 pass, 1 a check failed, 2
the box could not run the gate (lock timeout, a model or base file missing, memory refused).

## The NPU serve check (`tools/npu_serve_smoke.py`)

The `npu` phase above checks the NPU engine through a closed-source checker. It does not start `1bit serve`,
so it cannot see what engine#2102 and #2106 are about: a shipped binary whose serve quietly takes the
slow per-op route. That serve still answers, correctly, at about 2 tok/s where the fast route gives 80
to 100, so a check that asks "did it answer" passes on the wrong route.

`tools/npu_serve_smoke.py` starts the serve, sends three prompts with thinking off, stops the serve,
and asserts the four things the fallback fails:

| assertion | passes when |
|---|---|
| `route` | the serve log names the fast route and does not name the per-op forward |
| `rate` | the median decode rate is at least `--floor` tok/s (default 60; the two routes are 45× apart) |
| `first-token` | the median prompt time is at most `--first-token-ms` (default 600) |
| `content` | every reply has non-empty content that is not one character repeated |

```sh
npu-hold -l npu-smoke -t 10 -- tools/npu_serve_smoke.py --bin <1bit> --model <model dir> [--out <dir>]
tools/npu_serve_smoke.py --self-test        # the judging on the shape of each failure; no device, no binary
tools/npu_serve_smoke.py --judge <dir>      # judge a finished run's serve.log and reply_*.json again
```

It also prints one `load` line: the box's 1-minute load average as the run found it (kept in `load.json`, so
`--judge` reports the run's load and not today's). The fast route keeps about 1.5 CPU cores of host work per token and
`npu-hold` serialises the device, not the CPU. Measured on the shipped binary (#2106): 86-94 tok/s at 16, 32, 96 and
128 answer tokens on a quiet box, and 51-89 tok/s while a 10-job build ran beside it, on the same route with the same
answers. So the floor is not a function of answer length, and when the route and the content pass and only the timing
fails, the line says a busy box is the likely cause and to re-run on a quiet one. It never turns a FAIL into a PASS:
a starved box is something the release run should notice.


The two route texts are what the serve prints today (`on the private route dx`, `per-op forward`);
`--fast-route` and `--slow-route` change them when the serve's wording does, and a log that names
neither is a failure, not a pass. It prints one line per assertion and `RESULT: PASS` or `RESULT: FAIL` (exit 0 or 1). It takes no device
ticket of its own: run it under `npu-hold`, and the serve ends with the script. Logs and replies go to
`--out` (default `~/.cache/1bit/npu-serve-smoke`).

Measured on strixhalo, 2026-11-11, Qwen3-0.6B, one ticket each:

| binary | route taken | result |
|---|---|---|
| the 2026-11-07 release candidate, with the kernel set that ships beside it | fast | `PASS`: median 84.4 tok/s (98.4, 84.4, 82.1), first token 277 ms |
| a build of main without the private route, model-generic directory | per-op | `FAIL`: `route`, `rate` (median 1.9 tok/s) and `first-token` (1,063 ms) fail; `content` passes |

The second row is the point: its three answers were fine, and only the other three assertions say
the release would have shipped the slow route.

**In the gate: the `npuserve` phase.** `scripts/hw-gate.sh --phases npuserve` runs the check under the
same NPU claim as the `npu` phase and adds its row to the summary, with the four assertion lines as the
detail:

```sh
HW_GATE_NPU_SERVE_BIN=/path/to/1bit HW_GATE_NPU_SERVE_MODEL=/path/to/Qwen3-0.6B scripts/hw-gate.sh --phases npuserve
```

**One more variable decides whether that row can pass at all, and it is not a gate variable:** the serve needs to
resolve the NPU kernel set, so `ONEBIT_NPU_KERNELS=<dir of full_i8_*.elf>` (or a `<pack>/npu` directory, or a build
configured with `-DONEBIT_NPU_KERNELS_DIR=`) must name a set **whose dims match the pack**. Measured on strixhalo
2026-11-20 with an `ONEBIT_NPU=ON` binary built against the real `libnpu_rt_api.a`:

| `ONEBIT_NPU_KERNELS` | row | what the serve did |
|---|---|---|
| unset, pack has no `npu/` | **FAIL** | per-op route, median **2.5 tok/s** against the 30 floor, first token 850 ms — `content ok, 5 replies` |
| a 0.6B full-ELF set with a 0.6B pack | `tests/serve_e2e.sh` **PASS**, 20 s | the route's own kernel set, and the gate row passes the same way |

So a red `npuserve` with `route FAIL … the per-op forward` is usually the kernel set, not the binary: the answers are
right, and only the route/rate assertions say the release would have shipped the slow path — which is exactly what
this phase is for (engine#2102/#2106).

The three numbers that decide the rate assertion are all passed by the phase, so none is a default
hidden in another file: `HW_GATE_NPU_SERVE_FLOOR` (tok/s, default **30**), `HW_GATE_NPU_SERVE_MAX_TOKENS`
(answer length, default 96) and `HW_GATE_NPU_SERVE_REPLIES` (requests, default 5; the rate is their
median). `HW_GATE_NPU_SERVE_PORT` sets the port. The row is `PASS` only when the tool exits 0 **and**
printed `RESULT: PASS`, so a truncated log cannot pass, and it always carries the measured median rate
and first-token time.

The gate's floor is 30, not the demo's 60, because the box is shared. On the fast route the release
candidate's single replies have been measured between 48.8 and 101 tok/s depending on load; the slow
route is 1.9. A floor of 30 is fifteen times above the failure it guards against and under every fast
reply seen, so "slow machine" does not read as "slow route". The `route` assertion does not depend on
load at all. When the phase is named, a `FAIL` fails the gate like any other phase: it is blocking,
with no retry built in; a failed row shows which assertions failed and the numbers, so a rate-only
failure with `route ok` is recognisable as load and can be re-run.

If the NPU ticket ends while a request hangs, the ticket's TERM reaches the smoke script (a `flock` sits
between them), and the script stops the serve before it exits; the serve is also started so that the
kernel TERMs it if the script dies any other way. A `1bit serve` left holding the NPU after its ticket
is the failure this prevents.
Like `npu`, the phase is not in the default phases and skips when there is no NPU or the two settings
are absent; the release procedure has to name it and set them for it to gate anything. It has not been
added to the release script. `tests/hw_gate_npuserve_test.sh` drives the phase end to end against a
stand-in serve (fast, slow, a floor it misses, dead at start, unconfigured, no NPU, and the ticket's
kill sequence arriving mid-request) with no device.

## Measured

Strix Halo, 2026-10-12, at the release pin (main d2a56a4, llama.cpp 0e255d77, hrx-system
98d05d94), on a box shared with about ten other GPU jobs:

| step | holds the GPU lock |
|---|---|
| build, incremental (no pin change) | 6 s, no lock |
| build, cold (llama.cpp + hrx-system, 4 cores under thermal-run) | about 20 min, no lock |
| ops: 611/611 cases pass | 269 s |
| Qwen3-0.6B: kat (3 repeats) + needle | 67 s |
| ZAYA1-8B: kat (2 repeats) | 172 s |
| Qwen3.8-27B: kat (2 repeats) | 213 s |
| KLD: 0.6B / 8B / 27B, 4,096 tokens each | 6 / 24 / 29 s |

That is about 13 minutes of GPU time in all.

Strix Halo, 2026-10-20, performance power mode, main 55929b5 (llama.cpp 00f2a68d, hrx-system
82804197) plus this coverage change, a quiet box (3 s waiting in all):

| step | holds the GPU lock |
|---|---|
| ops: 611/611 cases pass | 20 s |
| Qwen3-0.6B: kat + needle + KLD | 20 s |
| ZAYA1-8B: kat + needle + KLD (the needle: 7,421-token prompt at 1,207 tok/s, about 8 s) | 70 s |
| Qwen3.8-27B: kat + KLD | 184 s |
| Qwen3-Coder-30B-A3B (MoE): kat + KLD | 38 s |
| Qwen3-4B IQ4_XS: kat + KLD | 31 s |

363 s of GPU time in all; the MoE model, the IQ model and the ZAYA1 needle add about 77 s of it.
Waiting for `~/npu.lock` used to cost more than the gate
itself: flock is not first-come-first-served, and with about ten jobs queueing, each acquisition
waited 10 to 60 minutes, twice cutting a candidate's gate short while an NPU serve held the lock.
Since engine#682 a GPU step takes no NPU lock, so that wait is gone; the summary keeps reporting
waiting (heat, memory) and the step's own time.

What the goldens record at the release pin:
- Qwen3-0.6B misses one short needle (`varied-720w`: "25"). The check holds that case to the golden's text instead of the answer.
- On `varied-1620w`, the cached path answers differently from a fresh request at a near-tie: top-2 margin 0.19, a WARN.
- ZAYA1-8B and Qwen3.8-27B answer every case.

The `qwen3.8-27b` row was re-recorded on 2026-11-16, off the release pin by orchestrator decision (UNSLOTH-UD31).
The reason is that the box moved to the file `models/pins.json` has named since 2026-11-12: unsloth's UD3.1
`Qwen3.8-27B-UD-Q4_K_XL.gguf`, sha256 `2a5f3565…`, 17,659,407,264 B. The row was previously recorded on the
pre-UD3.1 file, `3f227079…`, 17,559,178,144 B.

It was recorded at llama.cpp 148e7f329 / hrx-system 7f423692, with the private kernels at gpu-kernels aa5f0e90b. A
check run straight after it gives:

- kat 9/9 with 0 warnings, and every answer's text identical to the old file's goldens (only the logprobs moved);
- KLD mean 0.000001, p99 0.00004, same top 100 %.

The A/B measured the new file against the old base: mean KLD 0.0064, p99 0.065, same top 96.2 %. That is inside
the row's own `limits` in `manifest.json` (`max_mean_kld` 0.01, `max_kld_p99` 0.2, `min_same_top_p` 95.0), and it
is the size of the re-quantization, not a kernel change.

The `zaya1-8b` route (`kat` + `kld` goldens) was re-recorded on HRX at the engine pin bump that crosses the fork's
v1.1.1 sync (llama.cpp 48cf740cb9cf / hrx-system aa5d8466f50f, gpu-kernels fd64d3bee6; 2026-12-17). The reason is
upstream `12ab59798` (`ggml : switch to F32 src1 in the CPU backend`, upstream PR #31854, in the v1.1.1 sync): it is
a correction, not a kernel change — ZAYA1-8B's 40 F16 `cca_conv_grp.weight` tensors were the only F16 matmuls on that
path, so the old-pin CPU base carried the F16-src1 rounding error. The gate's base is an HRX-recorded golden
(`--device HRX0 -ngl 99`, `-c 512 --chunks 8 -b 512 -ub 512`, same GGUF + `wiki.test.raw`), and the HRX path was not
that CPU change, so it was recorded on the device at the new pin rather than substituted with a CPU `.kld`: the
corrected new-pin CPU logits (KLD 0.000000 / 100 % same top against themselves) differ from the device at 0.0403 /
92.9 % — the size of `12ab59798` — which is outside this row's `limits`. The re-record used
`scripts/hw-gate.sh --phases build,kat,kld --models zaya1-8b --record` and a check run straight after it gives:
kat 9/9 with 0 warnings; needle PASS (7341); KLD mean 0.000000, p99 0.00004, same top 100.00 % against the new
base (`[golden llama.cpp 48cf740cb9cf, tested 48cf740cb9cf: same commit]`). The old base (sha256 `017898e8…`) is
backed up at `~/backups/hw-gate-kld-017898e8…/zaya1-8b.kld` on the gate box.

The MoE and IQ rows (`qwen3-coder-30b-a3b`, `qwen3-4b-iq4xs`) were recorded on 2026-10-20 at
llama.cpp 00f2a68d / hrx-system 82804197 (`manifest.json` `recorded_at`; a submodule whose pin could not be read is
recorded as `null` and named on stderr, never as the string "unknown"). Both answer every kat case.
Each KLD verdict line ends with where its golden came from, e.g. `[golden llama.cpp 4a58da9b087d, tested
148e7f329ff9: golden is 227 commits behind the tested tree]` (engine#2643). A comparison across two trees is then
visible on the line that reports it. The relation is computed in `third_party/llama.cpp`. A clone that holds the
commits without the history between them (a `--depth` fetch) says `cannot place (no common history in this clone;
shallow=true)`, never "disjoint": #2643 first read an ancestor as a disjoint history that way. The golden's
*object* can be present in such a clone — this box holds 220 commits against ~11k in the fork — so the missing thing
is the ancestry between the two commits, past the shallow boundary, and that is what the line says.
**A base that cannot be placed is exit 2 (INCOMPLETE), not a PASS** — the numbers can be inside every limit and the
row still has not compared this run against a base from this tree, which is the third state `--phases` uses, not a
failure of the model. So a gate run from a shallow `third_party/llama.cpp` reports INCOMPLETE with the reason on the
line, and `git -C third_party/llama.cpp fetch --unshallow` makes it answerable: the same goldens then read
`golden is 227 commits behind the tested tree` and judge on their numbers. `diverged` and `AHEAD` stay relations a
row can be judged on — only a missing relation is INCOMPLETE.

The hw-gate workflow therefore unshallows that one submodule before the gate runs (engine#2713). A person running
the gate by hand can fetch the history and re-run; a labelled PR's gate cannot, and with the pair checked out at
`--depth 1` every KLD row was INCOMPLETE, so that check read red on any pin (engine#2692: 840 s in the gate, ops
3604/3604, kat/needle/placement green, `kld SKIP x5`). The fetch is guarded on `--is-shallow-repository`, so a
runner that already holds the history does nothing, and it is measured at 27 s and 366 MB on the gate box's own
clone (41 MB depth-1 `.git` against 407 MB unshallowed).
Their HRX base logits against a CPU run of the same file (`--device none`) give:

| model | mean KLD | KLD p99 | same top token |
|---|---|---|---|
| Qwen3-Coder-30B-A3B Q4_K_M | 0.0054 | 0.043 | 96.7% |
| Qwen3-4B IQ4_XS | 0.0054 | 0.057 | 96.4% |
| Qwen3-0.6B Q4_K_M (the release-pin base, for comparison) | 0.0080 | 0.039 | 95.8% |

That is the usual GPU-vs-CPU rounding gap of a 4-bit file, not a wrong kernel.

## Not covered yet

- **Lock fairness.** `~/npu.lock` is a plain flock, so a job that re-queues quickly can starve another
  NPU job. GPU steps are no longer behind it (engine#682); the NPU phase and any NPU serve still are.
- **Not exercised:** `1bit serve` itself (the gate talks to llama-server with serve's HRX flags),
  `--parallel`, `--mtp` / `--dflash`, vision, and contexts past 8K.
- **One copy of the KLD bases** on the box. A spare copy of the release-pin set is on ryzen
  `~/backups/hw-gate-kld-0e255d77`; the MoE and IQ bases are in `~/backups/hw-gate-kld-00f2a68d`.
- **An intermittent bug** that fires about once in 40 runs (#370's class) can pass a single gate
  run. kat repeats every case and the ops step re-runs a known flake, but only repeated runs
  catch such a bug reliably.
