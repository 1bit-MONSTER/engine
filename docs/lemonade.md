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
# Lemonade

[Lemonade](https://github.com/1bit-MONSTER/lemonade) provides the catalogue, downloads, router and UI. Choose the `onebit` recipe to use 1bit through Lemonade’s OpenAI-compatible API.

- **Linux** — the Lemonade OneBit archive includes the service and the engine. Supported embedded paths run inference in the service process. Other routes may launch a separate worker.
- **Windows x64** — the engine ZIP and matching service are separate. Follow the [Windows setup](#windows-x64-and-the-linux-backends) below.
- **Strix Halo** — [1bit OS](install.md) starts the service on boot. Use the [client guide](clients.md) to connect.

When a recipe launches [`1bit serve`](serve.md), Lemonade waits for health and forwards requests. The engine selects a backend and manages its worker. Operators can explicitly enable [direct launch for eligible GGUF plans](#the-recipe-that-runs-it).

The earlier HRX integration ran 31 Lemonade LLM tests on November 5, 2026. All 31 passed and two more were skipped.

On Strix Halo, `loom-serve` runs Loom model programs on HRX behind `1bit serve` for models that pass the A/B and accuracy gate
([#3158](https://github.com/1bit-MONSTER/engine/issues/3158)). 19 models have moved: `config/loom-routes.json`
routes exactly those, each by its model name, checkpoint size and sha256 together, to its own Loom card (5 under
`huggingface.co/1bit-MONSTER/`, 5 under `loom-fun/`, 9 under `loom-draft/`); every other model still runs on the
HRX `llama-server`. A route is added only after that model passed its gate - engine#3158 for the models
gated against the fallback, engine#3840 batch 1 for the community cards - and the card states the gate's
result. Lemonade still starts `1bit serve` or the backend it names, so the recipe and the API do not change; the HRX `llama-server` stays as
the fallback ([hrx.md](hrx.md#direction-loom-on-the-gpu)).

Recovery stays Lemonade's: when a backend hangs, `1bit serve` answers `/health` with 503 and, once
a request has had no progress for `--watchdog` seconds, kills its backend and exits non-zero
([serve.md, "When a backend hangs"](serve.md#when-a-backend-hangs)). Lemonade's BackendWatchdog
then loads the model again.

## Getting Lemonade with the engine

Two ways, and the rest of this page is what sits under them.

- **The appliance.** [1bit OS](os-v3.md) is Lemonade Server with the engine inside, on a USB stick that
  boots a Ryzen AI MAX+ 395 with Secure Boot on, and `1bit-install` puts the same system on a disk
  ([releases.md](releases.md)).
- **An Ubuntu that already runs Lemonade.** The `lemonade-onebit` package adds the engine as a Lemonade
  backend and nothing else changes; on Ubuntu 26.04 the engine plugs into the stock `lemond` from
  Lemonade's own PPA ([below](#ubuntu-2604-the-ppas-lemond)).

The fork's config API accepts `flm.runtime` only as `xrt` or `hrx` (writing another value through the API is rejected), and
an existing config without the key defaults to `xrt`; at startup a `config.json` value other than `hrx` is read as
`xrt` (`fastflowlm_server.cpp`), so an existing config keeps working after an upgrade.
Building `lemond` from this repository's fork needs OpenSSL 3 development files (`libssl-dev` on
Ubuntu); the built binary links `libssl.so.3` and `libcrypto.so.3`, and the appliance image ships
`libssl3t64` for them.

A moved Loom bundle is read from `extra_models_dir` only in its fetched cache layout: its `models--<org>--<repo>`
folder directly under `extra_models_dir`, with the weights beside `model.json` and `model.json.lock`. A bundle in a
subfolder, or one missing those weights or the lock, is not read there (with no complete managed copy it reads as not
downloaded and `pull` fetches it into `models_dir`); the managed copy wins when both exist, and the bundle's GGUFs are
not listed as imported models. The appliance stages its Loom cards in `/data/loom-cards`, which stays outside
`extra_models_dir`, so those cards are unaffected.

Either way, the models Lemonade routes to 1bit are served on the Radeon 8060S iGPU or on the XDNA 2 NPU
([models.md](models.md), [npu.md](npu.md), [the Strix Halo guide](https://1bit.gg/strix-halo.html)).

## How it got here

Step 1 first went the other way. `1bit lemonade` ran Lemonade v11.9.0's server
core inside the `1bit` process, and this repository carried Lemonade local
recipes for the engine (`onebit`, `mlx`, `zinc`, the `hrx_device` option).
A review[^geramyl] pointed out that the engine should be embedded into Lemonade, not
the reverse. So on 2026-09-23:

- `third_party/lemonade` and every local delta were removed. The engine no
  longer builds Lemonade's code or its fetched libraries.
- `1bit serve` took over what the local recipes did, for every device: NPU,
  Vulkan, HRX, ZINC and MLX.

## The recipe that runs it

One recipe in Lemonade runs the engine, `onebit`, in the same shape as its
`llama-server` recipe:

```
1bit serve -m <model> --port <p> [--device ...] [--ctx-size N] [--alias <name>]
```

Lemonade downloads and resolves GGUF checkpoints as for llamacpp, and its
backend selector picks the device (`hrx` or `npu`; unset,
the recipe sends `--device auto`). Replies already carry Lemonade's model name (`--alias`),
so requests pass through unchanged.

**Backend ownership for GGUF models**. Leave `LEMONADE_ONEBIT_ONE_HOP` unset to keep
`1bit serve` in the request path. Automatic selection can still query `--print-backend`
to report CPU placement. To supply a local table of validated Loom routes, set
`LEMONADE_ONEBIT_LOOM_ROUTES` to its JSON file path in the daemon environment.

Only `LEMONADE_ONEBIT_ONE_HOP=1` lets Lemonade launch an eligible HRX
`llama-server` directly after the engine checks the model. CPU and Loom plans still run
through the engine. See [the plan contract](serve.md#one-hop-from-lemonade---print-backend).

**A LoRA adapter rides the same argv** (engine#3969). A recipe that starts serve with
`--lora adapter.gguf` (or `--lora-scaled adapter.gguf SCALE`) gets it one hop too: `--print-backend`
carries the flag into the llama-server it prints, so Lemonade's own `llamacpp` recipe args are the whole
configuration — no serve-specific knob. The adapter is validated against the base before that line is
printed, so a recipe pointing at the wrong adapter fails at plan time, not in the middle of a load
([lora.md](lora.md#serving-an-unsloth-studio-adapter-1bit-serve---lora)).

The recipe lives in our Lemonade fork,
[1bit-MONSTER/lemonade](https://github.com/1bit-MONSTER/lemonade): upstream
Lemonade plus the `onebit` backend (fork PR #1). Build `lemond` from the fork and
put `1bit` on PATH (or set `$LEMONADE_ONEBIT_BIN`).

Lemonade has a second HRX recipe — upstream's `llamacpp-hrx`, which the `*-HRX` catalogue rows name — and
the release package serves that one too, with the same build. Which of those catalogue entries this engine
can actually open is the architecture question: 81 of Lemonade's 315 entries (52 `loom` + 29 `llamacpp-hrx`)
are advertised on this stack, and the loader's accepted set decides it. [model-coverage.md](model-coverage.md)
states that set and the 19 upstream architectures it does not yet carry. `lemond-onebit`
([scripts/lemond-onebit.sh](../scripts/lemond-onebit.sh)) sets `LEMONADE_HRX_HRX_BIN` to the package's
`1bit/lemonade-hrx` unless the caller already set it, so Lemonade starts the package's HRX
`llama-server` through the environment `1bit serve` builds for an HRX backend ([the Ubuntu section
below](#ubuntu-2604-the-ppas-lemond) has the mechanism) instead of downloading its own. Without that
path the first `-HRX` load downloads upstream's `hrx-b99` manylinux bundle, and on 1bit OS that
bundle registers no GPU: `llama-server --list-devices` prints `Available devices: (none)` and the load
fails with `--device: invalid device: HRX0` ([engine#3399](https://github.com/1bit-MONSTER/engine/issues/3399)).
Its recipe adds only `GGML_DISABLE_VULKAN` to the child, and lemond's environment names no HSA runtime to the
HRX HAL (`IREE_HAL_AMDGPU_LIBHSA_PATH` is unset), which is the state
[scripts/hrx-env.sh](../scripts/hrx-env.sh) measures as "the system ROCr, which with `HSA_USE_SVM=0`
registers no HRX0"; `lemonade-hrx` names it through `1bit serve --print-backend-env`, and that is the path
the board runs. The package launcher only sets a default: `LEMONADE_HRX_HRX_BIN=builtin` in lemond's
environment keeps Lemonade's own download.

Without the engine the recipe is still listed, but its models are not: `/api/v1/models?show_all=true`
answers **180 rows, 0 of them `onebit`**, against **207 rows, 27 `onebit` (4 of them `*-NPU-1bit`) with
`LEMONADE_ONEBIT_BIN` set** — measured on the packaged `lemond` of `lemonade-onebit-rc-2026-11-02`, the
release's own. `/api/v1/system-info` says why: the recipe's `hrx`/`npu` backends read `state: installable`,
"the 1bit binary was not found", against `installed`/`0.0.1` when it is. `/models` itself carries no
reason, so the row count is the check — which is the argument for starting lemond through the release
package's own `lemond-onebit` launcher: a unit that ran `bin/lemond` directly would serve an appliance
with no onebit models and no error.

The engine pins the Lemonade it is tested with: `third_party/lemonade` is the fork at a
fixed commit. It is never linked into the engine. `scripts/build-lemonade.sh` builds
`lemond` and the `lemonade` CLI from it:

```sh
scripts/build-lemonade.sh ~/.cache/lemonade-pin
LEMONADE_ONEBIT_BIN=$PWD/build/1bit ~/.cache/lemonade-pin/bin/lemond
```

`.github/workflows/bump-lemonade.yml` opens a PR here when the fork's `main` moves (after
the upstream release sync below). Before merging, rebuild and rerun the LLM suite on Strix Halo.

`config/lemonade-pin.json` records what is embedded: the upstream Lemonade release the fork carries and the fork commit
`third_party/lemonade` pins. The README's "Lemonade embedded" badge reads it from `main`, so no page writes the version
by hand. Every bump updates it in the same commit as the gitlink: `python3 tools/ci/lemonade_pin_check.py --write`
(the workflow does this, keeping the release), and a bump that lands a **release port** adds `--lemonade vYYYY.WW.N`.
`tools/ci/lemonade_pin_check.py --check` (a ctest row and a pre-PR row) fails a bump whose file does not match the gitlink.

On Strix Halo the recipe passes Lemonade's own LLM test suite
(`test/server_llm.py --wrapped-server onebit`) on HRX (the checklist below has the counts;
Vulkan passed too before RFC #213 stage 3 removed it). It is not proposed upstream yet: the plan is to embed the engine fully
in the fork first, then propose it upstream. The fork follows upstream's releases:
`.github/workflows/sync-lemonade-fork.yml` checks daily and **ports upstream's latest
release onto `main`** (never a pre-release, never `main` itself), so each engine release
carries the Lemonade release current when it was built. It ports rather than merges
because the fork's `main` follows upstream's `main`: a release tag is cut from a release
branch, so merging the tag's tree would revert every commit `main` has gained since that
branch was cut: the sync built fork #27's branch from the tag (`4eb0319ef`, 44 commits behind
`main`), and merging the tag was 530 files, +56,326/−128,510 against `main` — a revert of all
44, our onebit registration included. The branch was then replaced in place by the content-only port the
[PR](https://github.com/1bit-MONSTER/lemonade/pull/27) now shows (9 files, `a61ce765c`), and
[#642](https://github.com/1bit-MONSTER/engine/pull/642) changed the workflow so its fallback
starts from `main`. Concretely: the release's
own commits are cherry-picked onto `main` in order; a commit that applies cleanly and
still leaves `onebit` registered is pushed to `main`; a commit the fork also changed keeps
the fork's side, goes to a `sync/<tag>` branch and is listed in a PR in the fork, so a
sync branch can never revert `main`. It also keeps the fork's own copies of upstream's
workflows disabled. Lemonade asks for an RFC before a new backend.

## Embedding checklist

What "fully embedded" still needs, measured on Strix Halo. The runs use the pinned fork
(`third_party/lemonade`), the engine from `main`, and Lemonade's LLM suite
(`test/server_llm.py --wrapped-server onebit --backend <device>`).

| device | 2026-09-25, start | now |
|---|---|---|
| HRX | 19 / 31 | **31 / 31 run, all pass** (2 skipped; 2026-11-05, against the **ported** `lemond` `2026.47.0~1759.f44ff953` — the fork tip when the suite ran; the pin moves, so read `git ls-tree third_party/lemonade` for the one that ships today — not the c22 package that booted the board: `test/server_llm.py --wrapped-server onebit --backend hrx`, exit status 0, 110.6 s, every backend on `HRX0`, measured at load 28.5 with two foreign HRX clients resident, engine payload `lemonade-onebit-rc-2026-11-05-c25`) |
| NPU | 3 / 31 | in progress ([npu.md](npu.md)); the suite's small test models are GGUF |
| Vulkan (removed in RFC #213 stage 3) | 19 / 31 | 29 / 29 run, all pass, before its removal |

1. ~~**Declare what already works.**~~ Done (fork #6). The recipe now declares tool calls,
   `stop`, async, the Responses API, slots, tokenize, embeddings and reranking.
2. ~~**Test on the device asked for.**~~ Done (fork #6). The harness passes `--backend` to
   `onebit`.
3. ~~**Forward the rest of llama-server's API.**~~ Done (#69). `1bit serve` forwards
   `/v1/responses`, `/tokenize`, `/slots`, `/props` and `/metrics` on the llama-server devices.
4. ~~**Embedding and reranking models.**~~ Done (#70, fork #6). `1bit serve --embedding` /
   `--reranking`, and the recipe serves those modes.
5. ~~**Reranking on HRX.**~~ Done. jina-reranker-v1-tiny reranks on HRX (the suite's three
   rerank tests return the same top 3 as on Vulkan), and `1bit serve --rerank` runs on HRX (#281).
6. **The NPU from Lemonade.** The path works end to end: Lemonade downloads the Q4NX checkpoint
   repo, the recipe hands `1bit serve` the directory, and the engine runs it on the NPU (the
   experimental Qwen3.6-35B-A3B route builds with a closed add-on only,
   [npu.md](npu.md#add-on-routes)). Still open:
   - the NPU engine's kernels built from source, verified but not merged ([npu.md](npu.md));
   - ~~`reasoning_content`~~: done (#73), the NPU route splits the thinking out as llama-server does;
   - ~~models in our own Hugging Face repos~~: the 35B is `1bit-MONSTER/Qwen3.6-35B-A3B-NPU` (fork #8). (engine + fork)
7. **Beyond the LLM suite:**
   - the Laya router.

`echo` and generation parameters are skipped, because Lemonade's own llamacpp recipe
declares neither.

## Ubuntu 26.04: the PPA's lemond

On Ubuntu 26.04 Lemonade installs from its PPA, and that `lemond` (2026.44.1~26.04 on
2026-10-31; 2026.42.1~26.04 when this path was written) is upstream's,
with no `onebit` recipe. The fork's Debian 13 `.deb` does not install there either: it depends
on `libcpp-httplib0.41`, which 26.04 does not have. So on 26.04 the engine plugs into the stock
`lemond` through the HRX recipe it already has, `llamacpp-hrx`, with no patch to Lemonade:

- `lemond` looks for that recipe's `llama-server` in `LEMONADE_HRX_HRX_BIN`, then in `hrx.hrx_bin`
  in its `config.json`. A path there skips its download of its own HRX build.
- The engine package's systemd drop-in, `lemonade/1bit-hrx.conf`
  ([config/lemonade/1bit-hrx.conf](../config/lemonade/1bit-hrx.conf)), sets
  `LEMONADE_HRX_HRX_BIN` to `lemonade-hrx` in the package.
- `lemonade-hrx` ([scripts/lemonade-hrx](../scripts/lemonade-hrx)) runs the package's HRX
  `llama-server`, with our HIP kernels (the GPU route today, and the fallback once a model moves to
  Loom, [hrx.md](hrx.md#direction-loom-on-the-gpu)), on Lemonade's arguments. First it runs
  `1bit serve --print-backend-env`, which makes serve's load-time checks (architecture, memory)
  and prints the environment serve gives an HRX backend: strict placement (`GGML_HRX_STRICT=1`),
  TheRock's HSA runtime, CWSR placement (engine#315) and the ternary decode. It also fills in
  what Lemonade's arguments leave to llama-server's defaults with serve's values: `-ngl 99`,
  `--cache-reuse 256`, and `-kvu` above `--parallel 1`. A variable already set in `lemond`'s
  environment wins, as it does under serve.

That printed environment is also the only place where the save-area trio
(`HSA_USE_SVM=0`, `HSA_USERPTR_FOR_PAGED_MEM=0`, `HRX_ALLOW_NO_SVM=1`) can reach the backend
Lemonade starts, since the package's `lemond-onebit` launcher does not export it and neither path
can pass `--hrx-cwsr-placement` (engine#715, fixed in #816). So it is worth asking directly:

```sh
env -u HSA_USE_SVM -u HSA_USERPTR_FOR_PAGED_MEM -u HRX_ALLOW_NO_SVM \
  1bit serve -m <model.gguf> --device hrx --print-backend-env | grep -c '^HRX_ALLOW_NO_SVM=1'
```

`1` is the pass. `0` means the one-hop backend and `scripts/lemonade-hrx`'s exec'd
`llama-server` run without the trio, which is the configuration #715 page-faults in; nothing
warns when it happens. Measured on Strix Halo with the trio unset in the shell:
`lemonade-onebit-rc-2026-10-31c` (engine from before #794/#813) prints `0` and its serve log
still says "CWSR is off; save-area placement unchanged"; `lemonade-onebit-rc-2026-11-01b`
(save area placed in GTT by default) also prints `0`, because serve exported the trio into its
own environment before building the plan, and the plan's env filter keeps only names the
caller did not already have — that is the bug #816 removes. **`lemonade-onebit-rc-2026-11-03-c22`
(any package built after #816) prints `1`**, and `--print-backend`'s `env` carries the trio as
well, so the one-hop llama-server is started with all three while the caller exports none
(checked in its `/proc/<pid>/environ`), and the filter still leaves out a name the caller did
set (`GGML_HRX_STRICT=0` in the shell removes that line from the printed env).

To install:

```sh
sudo add-apt-repository ppa:lemonade-team/stable
sudo apt install lemonade-server
tar -I zstd -xf 1bit-<version>-linux-x86_64.tar.zst
sudo 1bit-<version>-linux-x86_64/install-lemonade-ppa.sh      # to /opt/1bit; restarts lemond
```

`install-lemonade-ppa.sh` ([scripts/install-lemonade-ppa.sh](../scripts/install-lemonade-ppa.sh))
copies the package to `/opt/1bit` (or the directory it is given, outside `/home`, since the
service runs with `ProtectHome=yes`). It writes the drop-in to
`/etc/systemd/system/lemond.service.d/1bit-hrx.conf` and reloads systemd. If the PPA's postinst
did not already add the `lemonade` user to `render`, the script does. HRX also needs TheRock in
`/opt/rocm-therock` ([hrx.md](hrx.md)).

To run `lemond` as yourself instead of as the service, set the same variable for it
(`LEMONADE_HRX_HRX_BIN=/opt/1bit/lemonade-hrx lemond`) or put the path in `hrx.hrx_bin` in its
`config.json`.

Lemonade's HRX catalog (the `*-HRX` models) then runs on the engine, and so does a GGUF you
register with `recipe: "llamacpp-hrx"`. Per-model arguments go in Lemonade's `hrx_args`, except
the ones Lemonade sets itself (`-m`, `--ctx-size`, `--device`, `--port`, `--jinja`,
`--metrics`). NPU model directories, `--pm` and `--laya` are not
llama-server, so they stay with `/opt/1bit/1bit serve` ([serve.md](serve.md)), outside the stock
`lemond`.

[scripts/check-ubuntu-2604-lemond.sh](../scripts/check-ubuntu-2604-lemond.sh) runs this whole path
in a clean `ubuntu:26.04` container: PPA, package, a model registered with `llamacpp-hrx`, a load
and a chat completion. It passes when `lemond` started `lemonade-hrx` rather than installing its
own HRX build, and when the `llama-server` it ran has `GGML_HRX_STRICT=1`. Without `--gpu` it
needs no GPU: a stand-in records the `llama-server` command and environment, then runs Ubuntu's
CPU llama.cpp. On Strix Halo, `--gpu` runs the real one on HRX0:

```sh
scripts/check-ubuntu-2604-lemond.sh out/1bit-<version>-linux-x86_64.tar.zst ~/models/Qwen3-0.6B-Q4_K_M.gguf --gpu
```

## Windows x64 and the Linux backends

The [RC2 Windows package](https://github.com/1bit-MONSTER/engine/releases/tag/v2026.53-rc2) includes the native engine and Vulkan DLLs. On Windows use `--device vulkan` explicitly with a working driver. CPU and auto select the CPU. For Lemonade use the separate matching service, select the `onebit` recipe and set `LEMONADE_ONEBIT_BIN` to the full path of the extracted `1bit.exe` in the service environment.

### Earlier Linux backend changes

The following historical section describes the October 2026 Linux configuration. See [current device selection](serve.md#removed-devices-and-flags) for subsequent changes.

#### Vulkan, ROCm, Metal and CUDA are Lemonade's

RFC #213 stage 3 focused the Linux build on HRX and the NPU. In that build the device list changed as follows.

- `1bit serve --device vulkan`, `--device rocm`, `--device zinc` and `--device mlx` exit at once
  with that reason, as do `--lean`, `--adaptive`, `--long-model`, `--prefill-device`, `--zinc` and
  `--mlx-server`
  ([serve.md](serve.md#removed-devices-and-flags)).
- An architecture only the removed Vulkan build ran (Zyphra Zamba, Zamba2 and BlackMamba, and a
  few upstream-only ones) is refused with a pointer to Lemonade's `llamacpp` recipe.
  Qwen3.8-Flash-Next (`qwen4exp`) runs on HRX since llama.cpp pin `e57beb97`.

In the earlier fork revision ([1bit-MONSTER/lemonade](https://github.com/1bit-MONSTER/lemonade),
`third_party/lemonade` at `80064ba72a98`, fork #15 on `main`), the `onebit` backend has two entries, `hrx` and `npu`
(`backend_versions.json`); its `vulkan` and `cuda` entries are gone. Lemonade offers `onebit`
models only on machines with `hrx` or `npu`. Lemonade's other recipes (its `llamacpp` Vulkan, ROCm
and CUDA backends, MLX and the rest) are Lemonade's own and unchanged.

## Which catalogue entries load

For GGUF recipes in Lemonade's `server_models.json`, `tools/lemonade_coverage.py` resolves the main
file and reads `general.architecture` from its header. The tool checks that key against
`registry/architectures.json`. A native load, working auxiliary files and numerical accuracy each
require separate evidence.

The table's `QUALITY` column shows `warning` for a recorded quality issue and `pending` for a
measurement within one standard error of the 95% threshold awaiting a decision. A dash means
neither annotation is present. Use `--json` to read the warning details.

| status | meaning |
|---|---|
| `supported` | the declared architecture is in `gguf_architectures.hrx` |
| `arch-not-accepted` | it is not, and the arch is named -- `1bit serve` refuses these with that arch in the message |
| `no-gguf` | the repo holds no file the entry can use; the report names what it does hold |
| `non-text` | the recipe does not serve a GGUF this engine can open (`whispercpp`, `sd-cpp`, `ryzenai-llm`, ...); the row says which, and for a recipe that serves a file of its own (`halogen`'s `.hgn` packs) which GGUF of the same model to serve instead |
| `fetch-failed` | the listing or the header could not be read; the HTTP code is named |

A `loom` entry names a **card**, and a card carries no GGUF: its `model.json` names
`parameter/<file>.gguf` with an origin (`@checkpoint/...` or `@quantized/...`) that resolves to the HF
repository and revision of the weights. That file is what gets read -- not the card's `program/*.loom`,
its drafter (`@drafter/...`) or its `mmproj`. A card that names nothing resolvable is `no-gguf`, with the
card's actual contents in the row.

Two files, both committed, both offline-readable: `registry/lemonade-catalogue.json` is the catalogue at a
pinned commit plus each entry's verdict, and `registry/lemonade-coverage.json` is the last set this engine
was measured to load. `--check` (the pre-PR row) fails on a status that leaves `supported` and on a new
entry that does not arrive `supported` — a new `non-text` row on a recipe that serves no text model at all
(`strata`, `thenoise`, `sd-cpp`, `vllm`, ...) is `new-non-text`, not red, while `onebit` and `ryzenai-llm`
(also `non-text`, but text engines whose models are not GGUF) stay red; it answers cannot-tell when either file is missing. Refreshing is
deliberate:

```sh
python3 tools/lemonade_coverage.py --refresh --write-snapshot
python3 tools/lemonade_coverage.py --refresh --write-snapshot --write-baseline   # after reading a red row
```

`.github/workflows/lemonade-coverage.yml` runs the refresh daily against the baseline, so an entry Lemonade
adds that we cannot load is a named red row the day it appears.

To check the exact Lemonade submodule catalogue for a release, initialize the pinned submodule and run

```sh
python3 tools/lemonade_coverage.py \
  --models-file third_party/lemonade/src/cpp/resources/server_models.json \
  --pin "$(git rev-parse HEAD:third_party/lemonade)" --check-against-baseline
```

This reads the local catalogue and resolves the model files via the cache or network.
`--check` alone compares the committed snapshot with the baseline.

The three `prism-ml/Bonsai-*` `Q1_0` checkpoints declare
`general.architecture = qwen3` and `general.file_type = 40` (`LLAMA_FTYPE_MOSTLY_Q1_0`) with the weight
tensors at ggml type 41, so they are accepted at the architecture and the quant both; the tool's
`--tensors` pass is what records that, and it is implied for a 1/2-bit file name.

## On its own

`1bit serve` also works without Lemonade, for any OpenAI client:

```sh
1bit serve -m ~/models/Qwen3-0.6B-Q4_K_M.gguf --port 8000      # --device auto: HRX0, else the CPU
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"messages": [{"role": "user", "content": "Hello"}]}'
```

[^geramyl]: The review came from [geramyL](https://github.com/Geramy), a moderator on Lemonade's Discord. Thank you.

## Installed Loom chat workers

Lemonade manages the API and the lifetime of `1bit serve`. The engine selects
and supervises the Loom worker, translates the model alias and supplies the model,
port and context. The worker handles tokenization, inference and streaming.

Set `ONEBIT_LOOM_WORKERS` in the Lemonade process environment to the JSON
array itself. Only the operator should supply this value. For example,
`export ONEBIT_LOOM_WORKERS="$(cat /etc/1bit/workers.json)"` reads a local
configuration before starting Lemonade. Keep this file outside downloads.
For example, after building the [BitNet worker](https://github.com/1bit-MONSTER/loom-kernels/tree/main/bitnet-i2s)
for the local GPU, adjust these paths to the installed interpreter and script.

```json
[
  {
    "architecture": "bitnet-b1.58",
    "size": 1187801280,
    "sha256": "4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162",
    "max_context": 512,
    "argv": ["/opt/bitnet/venv/bin/python3", "/opt/bitnet/serve.py"]
  }
]
```

The interpreter needs the worker dependencies and access to HIP. Keep the
matching tokenizer and compiled kernels beside the script. Register the
original local GGUF with Lemonade and load it with an explicit context.
With the default local API address, run the following after editing the path.

```sh
api=http://127.0.0.1:13305/api/v1
curl -fsS "$api/pull" -H 'Content-Type: application/json' \
  -d '{"model_name":"user.BitNet","checkpoint":"/models/ggml-model-i2_s.gguf","recipe":"onebit","labels":["chat"]}'
curl -fsS "$api/load" -H 'Content-Type: application/json' \
  -d '{"model_name":"user.BitNet","ctx_size":512,"onebit_backend":"hrx"}'
curl -N "$api/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"user.BitNet","messages":[{"role":"user","content":"What is the capital of Japan?"}],"temperature":0,"max_tokens":32,"stream":true}'
curl -fsS "$api/unload" -H 'Content-Type: application/json' -d '{"model_name":"user.BitNet"}'
```

For auto or hrx, the first matching architecture, byte count and SHA-256
wins before card lookup. The engine appends `-m PATH --port PORT --alias NAME
--ctx-size N` to argv. The worker must expose loopback health and chat
endpoints. Other models continue through normal routing. Use `--no-loom`
or `ONEBIT_NO_LOOM=1` to disable Loom. This example supports one greedy text
stream and 512 tokens total. Larger automatic contexts will fail to load.
