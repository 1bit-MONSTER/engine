// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// `1bit serve -m <model> [--port 8000] [--device auto|npu|hrx|hybrid|cpu] [--mtp HEAD] [--ple FILE,...]`
//                        [--npu-opt KEY=VALUE ...] [--npu-streams N] [--load-queue-ms N]
//                        [--prefill-provider PATH]
//
// The engine's one front door (docs/serve.md): one model per process behind an
// OpenAI-compatible API. It is how the engine runs inside Lemonade: Lemonade's
// onebit backend runs `1bit serve` the way it runs llama-server:
//
//   GET  /health, /v1/health     503 while the model loads, then 200 while the backend answers its own
//                                (503 when it has exited, stopped answering, or the watchdog fired)
//   GET  /v1/models              the one model
//   POST /v1/chat/completions    (stream or not)
//   POST /v1/completions
//   GET  /metrics                serve's own Prometheus metrics, then the backend's (app/serve_metrics.h)
//
// Which device runs the model follows from the model and --device:
//   an NPU model directory (model.q4nx + npu/)  -> the NPU fast lane, in process
//   a model a private NPU route serves          -> that route, in process, in builds with
//                                                  -DONEBIT_NPU_PRIVATE (docs/npu.md)
//   a .gguf, --device hrx                       -> the HRX build's llama-server on HRX0
//   a .gguf, --device cpu                       -> the same llama-server with no GPU layers
//   a .gguf, --device hybrid                    -> the HRX llama-server decodes; the prompt's KV comes
//                                                  from an external prefill provider (the NPU engine,
//                                                  ONEBIT_HYBRID_PREFILL; app/serve_hybrid.h, docs/hybrid.md)
//   a .1bp (1BP v5 package)                     -> refused: 1BP was retired 29 Nov 2026 (models are
//                                                  GGUF or Loom packages; docs/serve.md)
//   a .strata (a Strata pack, or one part of a split one) -> refused: no route here reads Strata's container;
//                                                  serve the same base model as GGUF (engine#3854, docs/serve.md)
//   a DSpark draft head (general.architecture      -> refused: an mtp.* drafter for a DeepSeek-V4-Flash
//     = "deepseek4-dspark")                           trunk, not a model; the trunk serves without drafting
//                                                  (engine#3850, docs/serve.md)
//   a libosmos pack (a folder with osmos.json) -> refused by structure: the pack is a stock GGUF plus side
//                                                  files libosmos' own runtime reads; serve that GGUF
//                                                  (engine#3855, docs/serve.md)
//   a .hgn / .hnpw (a halogen model file)       -> refused by name: the runtime that reads it is closed
//                                                  and the format has no public description; the same
//                                                  model is served as GGUF or Q4NX (docs/serve.md)
//   --laya with --device auto                   -> Laya classifies each conversation and the route
//                                                  policy picks the device (RFC #186, docs/laya.md)
//   --pm [--pm-experts FILE] [--pm-router model|laya] [--lemonade-url U] [--pm-spawn-url URL]
//                                              -> the model is the Project Manager: each chat
//                                                  completion runs a tool loop in which it answers,
//                                                  delegates to an expert model Lemonade runs, or
//                                                  asks --pm-spawn-url for an agent worker
//                                                  (app/pm.cpp, docs/pm.md). --pm-router laya asks
//                                                  the Laya router which expert the request fits,
//                                                  before the PM's first round. A request with a
//                                                  "plan" field runs the plan executor instead
//                                                  (app/pm_plan.cpp, docs/zaya-plan.md)
//   --mtp <head.gguf> on hrx or cpu             -> multi-token prediction: the model's MTP
//                                                  head drafts, the model verifies (docs/serve.md)
//   --dflash <draft.gguf> on hrx or cpu         -> a DFlash block-diffusion draft model
//                                                  drafts a block per step (docs/serve.md)
//   --ple FILE,... (alias --shard) on hrx or cpu -> the PLE/engram table a Qwen4-class model ships as
//                                                 its own GGUF; unset, a single sibling -PLE-*.gguf is
//                                                 attached when the model's metadata says its graph needs
//                                                 one (app/ple_shards.h, engine#3852)
//   --mmproj <mmproj.gguf> on hrx or cpu        -> images: the vision encoder runs beside the
//                                                  model, and chat messages may carry image parts
// For a .gguf, the engine starts that server as a private child on a loopback
// port and forwards the OpenAI routes to it, streaming included. `auto` picks
// HRX for a .gguf where the build has it, else the CPU (auto_gguf_device). The engine has
// no Vulkan, ROCm, Metal/MLX, ZINC or CUDA route: on the GPU it is HRX with HIP kernels.
// What HRX does not run, serve declines with a clear message, and Lemonade serves it with
// its own backends.
#include "serve_foreign.h"
#include "serve.h"

#include "built_path.h"

#include "gguf_meta.h"
#include "fa_default.h"   // the -fa serve adds when the user gave none (engine#3709)
#include "q4nx_cache.h"
#include "repack.h"  // onnx::repack: what serve runs once per GenAI package (engine#3859)
#include "hrx_archs.h"
#include "hrx_cwsr.h"
#include "hrx_runtime.h"
#include "hrx_strict.h"
#include "hrx_jit_cache.h"   // engine#3911: quarantine the HRX JIT cache, restart once cold
#include "mem_admit.h"
#include "pm.h"
#include "laya_checkpoint.h"
#include "loom_route.h"
#include "llama_backends.h"   // P3: the Vulkan fact is the roster, not a file
#if defined(ONEBIT_LLAMA_INPROC)
#include "llama_inproc.h"     // P2: the GGUF route serves from this process by default (owner 12-13 16:00)
#if defined(ONEBIT_LLAMA_EMBED)
#include "llama_embed.h"      // engine#3848 PR 0: embedded fork llama-server on loopback
#endif
#endif
#if !defined(ONEBIT_LLAMA_EMBED)
using llama_embed_handle = std::uint64_t;  // engine#3883: the member type exists where the embed (Linux) does not
#endif
#if !defined(_WIN32)
#include <sys/statvfs.h>  // `1bit models plan` measures the data partition instead of trusting a number in a flag
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>   // _NSGetExecutablePath for the Metal module question (P5, engine#3883)
#endif
#include "loom_community.h"  // untested community Loom cards behind --allow-untested (engine#3840)
#include "models_plan.h"     // what goes on the stick and whether it fits (engine#3868, part 2)
#include "loom_community_default.h"  // generated from registry/loom-community.json
#include "loom_routes_default.h"  // generated from config/loom-routes.json
#include "ple_shards.h"
#include "recipes.h"
#include "route_log.h"
#include "serve_metrics.h"
#include "serve_watchdog.h"
#include "serve_hybrid.h"
#include "sysinfo.h"
#include "chat_template_override.h"
#include "template_pin.h"
#include "glm_chat_template.h"
#include "sampling_defaults.h"
#include "reasoning_budget_field.h"

#ifdef ONEBIT_MOE
#include "gguf_index.h"
#endif

#ifdef ONEBIT_NPU
#include "forward_serve.h"
#include "unified.h"
#endif

#ifdef ONEBIT_NPU_HOST
#include "audio_verb.h"    // engine#3864 AUDIO VERB: /v1/audio/transcriptions over a Whisper ONNX pair
#include "genai_pack.h"  // engine#3859: an ORT GenAI package directory repacks itself on `serve -m`
#include "oga_pack.h"  // engine#3860: a Ryzen AI OGA pack directory imports itself on `serve -m`
#endif

#include "embed_serve.h"  // the embedding role served in-process from a 1-bit container (engine#1311)
#include "hf2gguf.h"  // engine#3857 item 2: an HF safetensors checkpoint converts itself on `serve -m`
#include "hf_pack.h"  // the cache layer of that conversion (app/hf_pack.cpp, mirrors genai_pack)
#include "osmos_pack.h"  // engine#3855: a libosmos pack (osmos.json) resolves itself on `serve -m`
#include "exl3_loader.h"  // engine#4166 S4: EXL3 checkpoint dir (--exl3, default off) parses/maps before hf_pack
#ifdef ONEBIT_LAYA
#include "encoder.h"
#include "models.h"
#include "policy.h"
#include "route.h"
#include "scorer.h"
#endif

#include <httplib.h>
#include "http_guard.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <functional>
#include <future>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <unordered_map>
#include <deque>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
// httplib.h brought in winsock2.h and windows.h
#include <process.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/klog.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#else
#include <fcntl.h>
#include <netinet/in.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#ifndef _WIN32
#include <pwd.h>
extern char** environ;
#endif

#if defined(ONEBIT_LLAMA_EMBED) && defined(__ELF__)
// Optional symbol supplied by the integrated loader. An older shared library
// must never get the packed discount just because an environment flag was set.
extern "C" bool llama_hrx_packed_experts_v1(void) __attribute__((weak));
#endif

namespace onebit {

namespace {

// engine#3626: the kernel log, for "was the GPU reset?" when a backend stalls. klogctl needs CAP_SYSLOG under
// dmesg_restrict=1, which serve has under lemond (root) on the appliance; anywhere else it returns "" and the stall
// is reported as before.
std::string kernel_log_text() {
#if defined(__linux__)
    const int n = ::klogctl(10 /* SYSLOG_ACTION_SIZE_BUFFER */, nullptr, 0);
    if (n <= 0) return "";
    std::string buf(size_t(n), '\0');
    const int r = ::klogctl(3 /* SYSLOG_ACTION_READ_ALL */, buf.data(), n);
    if (r <= 0) return "";
    buf.resize(size_t(r));
    return buf;
#else
    return "";
#endif
}
double boot_seconds() {   // the kernel log's clock
    double up = 0;
    if (FILE* f = std::fopen("/proc/uptime", "r")) {
        if (std::fscanf(f, "%lf", &up) != 1) up = 0;
        std::fclose(f);
    }
    return up;
}

using json = nlohmann::json;
namespace fs = std::filesystem;

struct Options {
    std::string model, host = "127.0.0.1", device = "auto", alias;
    // engine#3864 AUDIO VERB: the directory holding a Whisper ONNX pair + vocabulary. Empty means this serve
    // has no speech-to-text, and /v1/audio/transcriptions says which flag to pass rather than 404ing.
    std::string audio_model;
    int port = 8000, ctx_size = 0;
    std::string flash_attn;  // -fa on/off forwarded to the child llama-server
    std::string llama_server, hrx_libhsa;
    bool ssd_streaming_removed = false;  // --ssd-streaming: was --device ds4's knob, refused with a named message
    std::string mtp;
    // engine#3852: the PLE ("engram") table a Qwen4-class model ships as its OWN GGUF -- PaoAI
    // `-PLE-Q8_0.gguf`, strata-engine `-PLE-Q4.gguf`, unsloth `engram/*.gguf_file`. llama-server takes
    // it as `--ple FILE,...`, an alias of `--shard` (common/arg.cpp); serve passed nothing, so every
    // PLE-split model failed a load that could not find its table. Empty: app/ple_shards.h looks for one
    // sibling of -m when the model's metadata says its graph needs a table, and attaches nothing else.
    std::vector<std::string> ple;
    // engine#3853: the qwen4exp per-layer n-gram embedding table shipped outside the GGUF (CIRUPLE1
    // sidecar directory: ple.manifest.json + ple.payload.bin + ple.scale.bf16). Forwarded verbatim to
    // llama-server, which reads one checksummed page per lookup.
    std::string ple_sidecar;
    bool no_mtp = false;  // --no-mtp (or ONEBIT_NO_MTP=1): no drafting from the GGUF's own MTP head (own_mtp_head)
    std::string dflash;  // DFlash block-diffusion draft model for the target
    int moe_slots = 0;   // --moe-slots N: stream routed experts from the model file, N held in RAM (-1: auto)
    int moe_prefetch = 0;   // --moe-prefetch N: gate-ahead prefetch N MoE layers ahead (0: off)
    std::string moe_predict;  // --moe-predict off|router|block: what the prefetch predicts with (docs/moe-streaming.md)
    std::string moe_subst;  // --moe-subst R: a resident expert scoring at least R x a missing one takes its place
    std::string mmproj;  // a vision (or audio) projector: image parts in chat messages
    // engine#3969: llama.cpp LoRA adapter GGUFs applied to this base model, in the order given. A path with its
    // scale (--lora => 1.0, --lora-scaled => as given); llama.cpp's own loader validates each lora_a/lora_b pair
    // against the base tensor, and check_lora_adapters() below refuses a mismatch before a child is spawned.
    struct LoraFile { std::string path; float scale = 1.0f; };
    std::vector<LoraFile> loras;
    int mtp_max = 0;
    std::string mtp_p_min;
    // engine#679: the KV cache type. serve passed none, so every HRX serve ran llama-server's f16 default and the one
    // lever that matters most at long context (the KV read dominates decode past a few thousand tokens) could not be
    // asked for at all. Passed through verbatim; the DEFAULT is unchanged, because a quantised cache is an accuracy
    // decision that has to clear the KLD/top-token gate rather than a throughput one (docs/bench.md).
    std::string ctk;
    std::string ctv;
    int parallel = 0;
    // --reasoning-budget N: default thinking budget for chat requests that carry no reasoning_budget_tokens field
    // (-1 = none: unrestricted; 0 = close the block at once; N > 0 = close after N thinking tokens). Passed to the
    // llama-server backend (embedded or child) and to the NPU routes; a request field other than -1 overrides it.
    int reasoning_budget = -1;
    std::string embed, rerank;   // RAG: an embedding model and a reranker, served beside the chat model
    std::string role;            // "embedding" or "reranking": the model itself is served in that role
    std::vector<std::string> npu_opts;   // --npu-opt KEY=VALUE, for a private NPU route
    int load_queue_ms = 45000;           // --load-queue-ms N: how long a refused NPU context is queued
    int npu_streams = 1;   // --npu-streams N: N opted-in serves share the NPU (app/npu_device_lock.h)
    // engine #1785 (F5 flash serving): the prefix cache's knobs, so a serve route can size and gate it.
    // -1 means "not given" and the forward keeps its own default (slots 8, cache 4096 MB, min-gain 128);
    // the values and their meaning stay in app/npu_prefix_cache.h, this only carries them through.
    int prefix_slots    = -1;   // --prefix-slots N (0 = off)
    int prefix_cache_mb = -1;   // --prefix-cache-mb N
    int prefix_min_gain = -1;   // --prefix-min-gain N: tokens a prompt must add to be worth keeping
    bool prefix_pin = false;    // --prefix-pin: keep the part single-turn requests share (docs/npu.md)
    bool flash = false;         // --flash: the single-turn NPU profile = --ctx-size 1024 + --prefix-pin (engine#1785)
    std::string npu_target;  // --npu-target NAME: which NPU target serves the per-op route (empty = the build's default)
    std::string prefill_provider;        // --prefill-provider PATH (or ONEBIT_HYBRID_PREFILL): --device hybrid's prefill (docs/hybrid.md)
    std::string laya_model;              // --laya-model DIR: route each request by the Laya scorer (docs/laya.md)
    bool laya_auto = false;              // --laya: the same with the installed checkpoint (laya_checkpoint())
    std::string route_policy;            // --route-policy FILE: request class -> device (default: built in)
    std::string laya_models;             // --laya-models FILE: model auto routed per request (docs/laya-models.md)
    std::string recipes;                 // --recipes FILE: tuned backend settings (default: built in, docs/recipes.md)
    // The Loom GPU route (app/loom_route.h, docs/loom-route.md): --loom-routes FILE replaces the built-in table
    // (config/loom-routes.json), --loom-serve PATH (or ONEBIT_LOOM_SERVE) names the server, --loom-cards DIR (or
    // ONEBIT_LOOM_CARDS) is where a relative card resolves, --no-loom (or ONEBIT_NO_LOOM=1) keeps the llama.cpp route
    std::string route_order;             // --route-order loom,hip,vulkan,cpu (docs/serve.md, P1 "Loom first")
    std::string loom_routes, loom_serve, loom_cards;
    bool no_loom = false;
    // engine#4166 S4: --exl3 (or ONEBIT_EXL3=1) enables the default-off EXL3 loader slice: parse config.json +
    // safetensors index/headers, validate the EXL3 inventory and map tensors via config/exl3-graphs.json. No
    // kernels yet; without the flag the route is refused by name and nothing is converted.
    bool exl3 = false;
    // engine#3840: --allow-untested[=ID,...] (or ONEBIT_LOOM_ALLOW_UNTESTED) serves an UNTESTED community Loom card
    // from registry/loom-community.json (built in; --loom-community FILE replaces it). Never the default route.
    onebit::loom::UntestedOptIn allow_untested;
    std::string loom_community;
    // engine#3877: a shipped route whose card is a gated community package fetches that card on first use; --no-fetch
    // (or HF_HUB_OFFLINE=1) never fetches: such a route is skipped with one line, as when no card is installed
    bool no_fetch = false;
    bool no_recipes = false;             // --no-recipes: the backend gets serve's own flags only
    // --template-pin FILE: expected chat-template sha256 per model (default: config/template-pins.json,
    // built in); --no-template-pin logs the sha without comparing it; --template-pin-strict (or
    // ONEBIT_TEMPLATE_PIN_STRICT=1) refuses a model whose template is not the pinned one (docs/serve.md)
    std::string template_pin;
    bool no_template_pin = false;
    bool template_pin_strict = false;
    // --precise (or ONEBIT_PRECISE=1): every request re-prefills its whole conversation, so a follow-up turn
    // takes the same path a cold run of that conversation takes and comes out bitwise identical to it
    bool precise = false;
    bool pm = false;                     // --pm: the model is the Project Manager, delegating to experts (docs/pm.md)
    std::string pm_experts;              // --pm-experts FILE (default: config/pm-experts.json, built in)
    std::string pm_router;               // --pm-router model|laya: who picks the expert (default: model)
    std::string pm_spawn_url;            // --pm-spawn-url URL: the executor that starts agent workers (off by default)
    // The plan executor (app/pm_plan.cpp, docs/zaya-plan.md "Running a plan"): a request carrying a
    // `plan` field runs it. These four are its deployment knobs; all have a working default.
    std::string pm_plan_roster;          // --pm-plan-roster FILE: the roster `kind` resolves through (default: built in)
    std::string pm_plan_log;             // --pm-plan-log DIR: where run logs land (default: $XDG_STATE_HOME/1bit/plan-runs)
    std::string pm_plan_workdir;         // --pm-plan-workdir DIR: where a plan's commands and deliverables land
    std::string pm_plan_allow;           // --pm-plan-allow a,b,c: the commands a plan may run (default: built in)
    std::string lemonade_url = "http://127.0.0.1:8000";  // --lemonade-url: the Lemonade that runs the experts
    // engine#3849 serve-through fallback (owner 12-20): a GGUF serve cannot load natively is served by Lemonade's own
    // backend for that recipe instead of refused, and says so. --native-only keeps the refusal; --through RECIPE asks
    // for the fallback even where native works (A/B); --lemonade-cache names lemond's cache dir (its installed backends).
    bool native_only = false;
    std::string through;
    std::string lemonade_cache;
    bool mem_check = true;               // --no-mem-check (or ONEBIT_MEM_CHECK=0): skip the admission check
    bool mem_check_only = false;         // --mem-check: print the estimate and exit (0 fits, 3 does not)
    // strict placement on HRX (app/hrx_strict.h): the default refuses a graph with a node off HRX;
    // --strict-device adds the every-graph report, --no-strict-device / ONEBIT_STRICT_DEVICE=0 lets HRX fall back
    StrictDevice strict = StrictDevice::Default;
    bool placement_report = false;       // --placement-report: ask the backend for its off-HRX op counts
    bool print_backend = false;          // --print-backend: print the llama-server command and exit (Lemonade one hop)
    // engine#3847 / P2 (owner 12-13 16:00): the GGUF routes serve from THIS process by default, and the HRX
    // llama-server child is the fallback -- `--llama-child` asks for it, for one release, because the child is what
    // every measured expectation of the old surface was taken against. Features that only the child implements
    // (hybrid KV share, PLE, MoE streaming, RAG, laya tables, >1 slot) select it on their own and say why.
    bool llama_child = false;
    bool print_backend_env = false;      // --print-backend-env: only its environment, NAME=VALUE lines (lemonade-hrx)
    WatchdogConfig watchdog;             // --watchdog SECS, --watchdog-prompt-tps N (app/serve_watchdog.h)
    CwsrPlacement cwsr_placement = CwsrPlacement::Auto;  // --hrx-cwsr-placement (app/hrx_cwsr.h, engine#315)
};

// engine#3848 MoE streaming row: the fork streamer runs its expert pin/prefetch control ops on the CPU
// (GGML_OP_CUSTOM per MoE layer plus a GET_ROWS), which strict placement refuses. --moe-slots is an explicit
// opt-in flag, so when it is given without an explicit --strict-device (or ONEBIT_STRICT_DEVICE=1) run the
// opt-in HRX route with strict placement off and say so once; an explicit strict request still wins/fails.
static StrictDevice placement_strict(const Options& o) {
    if (o.moe_slots != 0 && o.strict == StrictDevice::Default) return StrictDevice::Off;
    return o.strict;
}

// HRX dlopens the HSA runtime, and a distro libhsa rejects gfx1151's
// A user-set IREE_HAL_AMDGPU_LIBHSA_PATH, when it names an HSA runtime: an absolute path with no "..", to a regular
// file whose name is libhsa-runtime64.so*. serve hashes the file it names (announce_hrx_runtime), so the value is
// checked before anything opens it (CodeQL cpp/path-injection); any other value is not used, and said so once.
std::string user_libhsa() {
    const char* v = std::getenv("IREE_HAL_AMDGPU_LIBHSA_PATH");
    if (!v || !*v) return "";
    const fs::path p = fs::path(v).lexically_normal();
    bool ok = p.is_absolute() && p.filename().string().rfind("libhsa-runtime64.so", 0) == 0;
    for (const auto& part : fs::path(v)) ok = ok && part != "..";   // as written, before normalising it away
    std::error_code ec;
    if (ok && fs::is_regular_file(p, ec)) return p.string();
    static bool warned = false;
    if (!warned) {
        warned = true;
        std::fprintf(stderr, "1bit serve: HRX: IREE_HAL_AMDGPU_LIBHSA_PATH=%s is not used: it must be the absolute path "
                             "of an existing libhsa-runtime64.so* file\n", v);
    }
    return "";
}

// PM4-emulation probe, so HRX registers no device (docs/hrx.md). Use, in order:
// --hrx-libhsa, a user-set IREE_HAL_AMDGPU_LIBHSA_PATH (docs/serve.md: serve keeps it, engine#3314),
// the build's configured runtime (ONEBIT_HRX_LIBHSA: a CMake definition, and CI's CMakeCache names it),
// then app/hrx_runtime.h's candidates - the image's pinned /opt/1bit/libhsa first, /opt/rocm-therock as
// the fallback (engine#3919) - and a recursive scan of /opt/rocm-therock last of all, for a box whose
// runtime sits deeper (a toolchain install, or an SDK tree). The build's own path is resolved BEFORE the
// two fixed directories, so the pinned copy can never hide the runtime a build was configured with.
constexpr const char* kLibhsaPinnedDir = "/opt/1bit/libhsa";
constexpr const char* kLibhsaTheRockDir = "/opt/rocm-therock";

struct LibhsaPick {
    std::string path;
    std::string note;   // the log's "which one, and why", empty when the user named it
};

LibhsaPick pick_hrx_libhsa(const std::string& option) {
    if (!option.empty()) return {option, ""};
    if (std::string user = user_libhsa(); !user.empty()) return {user, ""};
#ifdef ONEBIT_HRX_LIBHSA
    if (fs::exists(ONEBIT_HRX_LIBHSA)) return {ONEBIT_HRX_LIBHSA, ""};
#endif
    const auto candidates = hrx_libhsa_candidates(kLibhsaPinnedDir, kLibhsaTheRockDir);
    const auto exists = [](const std::string& p) {
        std::error_code ec;
        return fs::is_regular_file(p, ec);
    };
    if (const HrxLibhsaSource* hit = choose_hrx_libhsa(candidates, exists))
        return {hit->path, hrx_libhsa_note(*hit, kLibhsaPinnedDir)};
    std::error_code ec;
    for (fs::recursive_directory_iterator it(kLibhsaTheRockDir, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
        if (it.depth() > 6) { it.disable_recursion_pending(); continue; }
        if (it->path().filename() == "libhsa-runtime64.so.1")
            return {it->path().string(),
                    hrx_libhsa_note(HrxLibhsaSource{it->path().string(), false}, kLibhsaPinnedDir, kLibhsaTheRockDir)};
    }
    return {};
}

std::string hrx_libhsa(const std::string& option) { return pick_hrx_libhsa(option).path; }

// engine#315 candidate 1 (app/hrx_cwsr.h): the variables that put the CWSR save area in GTT, for
// every HRX backend's environment. Decided once per serve, on the first HRX backend, with one log line.
#if defined(ONEBIT_HRX_ALLOW_NO_SVM) && ONEBIT_HRX_ALLOW_NO_SVM
constexpr bool kHrxNoSvmGate = true;
#else
constexpr bool kHrxNoSvmGate = false;
#endif

// One decision per process, made once and kept: the line it logs names the variables the *user* had set, and that can
// only be answered before the trio is put into this process's own environment (apply_cwsr_env_to_self, engine#715).
// Recomputing it later reads our own exports and reports every variable as "kept from the environment", which is
// exactly what happened between #794 and this fix (tests/hrx_cwsr_route.sh's "and serve names it in the log").
const CwsrDecision& hrx_cwsr_decision(const Options& o) {
    constexpr bool gate = kHrxNoSvmGate;
    static const CwsrDecision d = [&] {
        return decide_cwsr_placement(o.cwsr_placement, read_cwsr_enable(), gate,
                                     [](const char* k) { return std::getenv(k); });
    }();
    return d;
}

const std::vector<std::string>& hrx_cwsr_env(const Options& o) { return hrx_cwsr_decision(o).env; }

// engine#713 criterion 4 (app/hrx_runtime.h, docs/hrx.md "The HSA runtime"): name the HSA runtime HRX will dlopen -
// path and sha256 - once per serve, at the first HRX backend. Three libhsa-runtime64.so.1 exist on a box and they are
// not interchangeable, so a run that silently fell back to another copy must be visible in the log. Printed before the
// CWSR decision line so the runtime is identified first.
void announce_hrx_runtime(const Options& o) {
    static bool announced = false;
    if (announced) return;
    announced = true;
    const LibhsaPick pick = pick_hrx_libhsa(o.hrx_libhsa);
    if (pick.path.empty()) {
        std::fprintf(stderr, "1bit serve: %s\n", hrx_no_runtime_line(kLibhsaPinnedDir, kLibhsaTheRockDir).c_str());
        return;
    }
    // engine#3919: the choice, and which of the two copies it is, in one line - a save layer's runtime is then
    // visible in the log and not only in the digest.
    std::fprintf(stderr, "1bit serve: %s\n",
                 hrx_runtime_line(pick.path, sha256_file(pick.path), pick.note).c_str());
}

// The decision line, printed at the first HRX backend that uses it. Deliberately NOT printed by hrx_cwsr_env(): that
// would also print on paths that must emit exactly one line (the memory refusal, tests/mem_admit_route.sh counts
// lines) and on routes that never touch HRX at all (engine#715).
void announce_cwsr_env(const Options& o) {
    static bool announced = false;
    if (announced) return;
    announced = true;
    std::fprintf(stderr, "1bit serve: %s\n", hrx_cwsr_decision(o).log.c_str());
}

// The llama-server --device hrx and cpu run: the HRX build's (HRX0 and the CPU, no Vulkan),
// else one on PATH. Resolution, first hit wins (engine #581, measured on the 1bit OS stick where
// Lemonade spawns `1bit serve` itself and the build tree does not exist, so the compiled-in
// relative path failed with "Failed to execute: hrx/llama/bin/llama-server"):
//   ONEBIT_LLAMA_SERVER, ONEBIT_HRX_LLAMA_SERVER (scripts/lemonade-hrx's name for the same thing),
//   the build's own server beside the executable when it exists, /opt/1bit-llama/llama-server
//   (where the OS image keeps it), then plain "llama-server" on PATH.
std::string default_llama_server() {
    namespace fs = std::filesystem;
    for (const char* name : {"ONEBIT_LLAMA_SERVER", "ONEBIT_HRX_LLAMA_SERVER"}) {
        if (const char* e = std::getenv(name); e && *e) return e;
    }
    std::error_code ec;
#ifdef ONEBIT_HRX_SERVER
    const std::string built = built_path(ONEBIT_HRX_SERVER);
    if (fs::exists(built, ec)) return built;
#endif
    if (fs::exists("/opt/1bit-llama/llama-server", ec)) return "/opt/1bit-llama/llama-server";
    return "llama-server";
}

// The devices this engine no longer has (RFC #213 stage 3, 2026-10-01: HRX + NPU only, zero
// Vulkan, zero ROCm; the core strip, 2026-10-04: no ZINC). Asked for by name, serve says so
// instead of failing somewhere later.
static bool ggml_vulkan_module_present(std::string * where = nullptr);  // defined beside launch_for; names the file
static bool ggml_vulkan_backend_available(std::string * description = nullptr); // the module is there AND registered a device (P3, #4375)
static bool ggml_cuda_module_present(std::string * where = nullptr);    // the same two questions for route 4 (P4)
static bool ggml_cuda_backend_available(std::string * description = nullptr);
static bool ggml_metal_module_present(std::string * where = nullptr);   // and for route 5 (P5, engine#3883)
static bool ggml_metal_backend_available(std::string * description = nullptr);

void refuse_removed_device(const std::string& device) {
    // RFC #213 (2026-10-01) removed the Vulkan route when the engine built no Vulkan llama.cpp. P3 reverses that for
    // route 3 only, and the owner ruled it on 12-15 10:00: explicit `--device vulkan` is allowed again, while the
    // DEFAULT route order still sends nothing to it until its measured tok/s + same-top-1 row lands (each route is
    // earned). ROCm stays removed: no route in the one-binary plan asks for it.
    if (device == "vulkan") {
        if (!ggml_vulkan_backend_available()) {
            // #4369's distinction, for the same reason: "no module", "a module that cannot even be mapped" and "a
            // module that mapped but registered no device" are three problems with three fixes (#4375 review).
            std::string where, why;
            if (!ggml_vulkan_module_present(&where))
                throw std::runtime_error("--device vulkan: no ggml-vulkan module beside this binary (build with "
                                         "-DONEBIT_LLAMA_VULKAN_DL=ON, P3)");
            if (!onebit::onebit_llama_module_sane(where, &why))
                throw std::runtime_error("--device vulkan: the ggml-vulkan module beside this binary " + why +
                                         " -- a half-copied module faults the loader, so it is checked before it is "
                                         "opened; reinstall it");
            throw std::runtime_error("--device vulkan: the ggml-vulkan module is there but registered no device (no "
                                     "Vulkan ICD? `1bit llama-probe` prints the device roster)");
        }
        return;
    }
    if (device == "rocm")
        throw std::runtime_error("--device " + device + " was removed: the engine's GPU route is HRX (--device hrx, or auto), "
                                 "and it builds no Vulkan or ROCm llama.cpp (RFC #213). Lemonade's own llamacpp backend "
                                 "serves Vulkan and ROCm (docs/lemonade.md)");
    if (device == "zinc")
        throw std::runtime_error("--device zinc was removed: the engine no longer builds ZINC (its GPU route is HRX, "
                                 "--device hrx, or auto). Lemonade's own llamacpp backends serve other GPUs (docs/lemonade.md)");
    if (device == "mlx")
        throw std::runtime_error("--device mlx was removed: the engine has no MLX or Metal route (its GPU route is HRX). "
                                 "Lemonade's own MLX backend serves Apple Silicon (docs/lemonade.md)");
    if (device == "onnx")
        throw std::runtime_error("--device onnx was removed: the engine ships no ONNX Runtime (its NPU route is its own "
                                 "engine, --device npu). Lemonade's own backends serve ONNX models where they exist "
                                 "(ryzenai-llm on Windows, onnxruntime on the CPU; docs/lemonade.md)");
    // engine#3883 route 4 (P4): CUDA is a route slot after Vulkan. It is allowed when a ggml-cuda module beside
    // this binary registered an NVIDIA device -- the same three-way distinction the Vulkan route uses -- and
    // refused with the exact missing fact otherwise. Runnable is still not ranked: the default order sends no
    // traffic here until a measured tok/s + same-top-1 row lands, mirroring Vulkan's owner ruling.
    if (device == "cuda" || device == "nvidia") {
        if (!ggml_cuda_backend_available()) {
            std::string where, why;
            if (!ggml_cuda_module_present(&where))
                throw std::runtime_error("--device " + device + ": no ggml-cuda module beside this binary (build with "
                                         "-DONEBIT_LLAMA_CUDA_DL=ON, P4)");
            if (!onebit::onebit_llama_module_sane(where, &why))
                throw std::runtime_error("--device " + device + ": the ggml-cuda module beside this binary " + why +
                                         " -- a half-copied module faults the loader, so it is checked before it is "
                                         "opened; reinstall it");
            throw std::runtime_error("--device " + device + ": the ggml-cuda module is there but registered no device "
                                     "(no NVIDIA driver/kernel module? `1bit llama-probe` prints the device roster)");
        }
        return;
    }
    // engine#3883 route 5 (P5): Metal is the same shape -- allowed when a ggml-metal module beside this binary
    // (a macOS build with -DONEBIT_LLAMA_METAL_DL=ON) registered a device, refused with the missing fact otherwise.
    // Runnable is not ranked: the default order sends nothing to it until its measured row clears the bar.
    if (device == "apple" || device == "mps")
        throw std::runtime_error("--device " + device + " is spelled --device metal (route 5, engine#3883)");
    if (device == "metal") {
        if (!ggml_metal_backend_available()) {
            std::string where, why;
            if (!ggml_metal_module_present(&where))
                throw std::runtime_error("--device metal: no ggml-metal module beside this binary (a macOS build "
                                         "with -DONEBIT_LLAMA_METAL_DL=ON, engine#3883 P5). On Apple silicon without "
                                         "one, Lemonade's MLX backend serves (docs/lemonade.md)");
            if (!onebit::onebit_llama_module_sane(where, &why))
                throw std::runtime_error("--device metal: the ggml-metal module beside this binary " + why +
                                         " -- a half-copied module faults the loader, so it is checked before it is "
                                         "opened; reinstall it");
            throw std::runtime_error("--device metal: the ggml-metal module is there but registered no device (no "
                                     "Metal GPU on this box? `1bit llama-probe` prints the device roster)");
        }
        return;
    }
    if (device == "ds4")
        throw std::runtime_error("--device ds4 was removed: DwarfStar ran antirez's CUDA kernels through a HIP shim plus "
                                 "hipBLAS, not our HIP kernels, and it is out of the shipped builds (owner 2026-11-01). "
                                 "DeepSeek V4.x, GLM 5.x and Qwen3.8-Flash-Next run on --device hrx (docs/serve.md)");
}

// An "H32" file: a Q4_0 whose matmul weights were rotated by a 32-point Walsh-Hadamard transform
// and stamped onebit.hadamard_q4_0 = 32 by the engine's former tools/hadamard_q4_0.py. The format
// is dropped (owner, 2026-10-03: slower and less accurate on HRX than UD-Q4_K_XL), so serve refuses
// it by name. Not to be confused with PrismML's own rotation (prism_hadamard below), which stays.
bool hadamard_q4_0(const std::string& model) {
    return model.size() > 5 && model.compare(model.size() - 5, 5, ".gguf") == 0 &&
           gguf_int(model, "onebit.hadamard_q4_0") == 32;
}

// A ternary model written as exact Q4_0 by tools/ternary_to_q4_0.py (each 128-value group of trits
// with one scale). HRX0 decodes it from a 2-bit repack of those weights (llama.cpp #54).
bool ternary_q4_0(const std::string& model) {
    return model.size() > 5 && model.compare(model.size() - 5, 5, ".gguf") == 0 &&
           gguf_int(model, "onebit.ternary_q4_0") == 128;
}

// A PrismML model (Ternary Bonsai): prism.hadamard.* says its weights are stored rotated by a
// Walsh-Hadamard transform. Our llama.cpp (the HRX build, src/llama-hadamard.cpp) rotates the
// activations to match; upstream llama.cpp would load the file and answer garbage.
bool prism_hadamard(const std::string& model) {
    return model.size() > 5 && model.compare(model.size() - 5, 5, ".gguf") == 0 &&
           gguf_int(model, "prism.hadamard.version") > 0;
}

// PrismML's own ternary types (general.file_type PQ2_0 / PTQ1_0 in its fork): only the HRX
// build reads them (llama.cpp #62); tools/ternary_to_q4_0.py writes the same weights as Q4_0
// for any other route. config/recipes.json's bonsai-ternary-mtp-n2 names this same set in
// match.file_type (it is the file's identity; prism.hadamard.version is only "rotated").
bool prism_ternary_types(const std::string& model) {
    const long long ft = gguf_int(model, "general.file_type");
    return ft == 128 || ft == 129 || ft == 141 || ft == 142 || ft == 143;
}

// A halogen model file (peonist-ai): .hgn runs on a GPU, .hnpw on an NPU, and the runtime that reads either is
// closed -- the weights are Apache-2.0, the format has no public description. Serve names the file and points at
// the same model in a form this engine reads, instead of failing somewhere inside llama.cpp (engine#3856).
bool halogen_file(const std::string& model) {
    const std::string ext = fs::path(model).extension().string();
    return ext == ".hgn" || ext == ".hnpw";
}

// A Strata pack (strata-engine): a container whose reader is Strata's own. Expert weights sit in Strata's S_K
// codecs with the precision chosen per expert, and a pack's geometry (q4_lite for the Qwen4 packs) is compiled
// into Strata's engine rather than described in the file, so no route here opens one. Two names decide without a
// read: `.strata`, and one part of a split pack (`<pack>.strata.part-aa` -- Ling-3.2-Air-SQ-96 ships that way).
// Any other name is decided by the magic: the first eight bytes are "STRATA\0\1" in all seven packs probed on
// 2026-12-07, over the four publishers and the Qwen4/Inkling/Hy4/Ling families, and a split pack's header is in
// its first part.
bool strata_file(const std::string& model) {
    const fs::path p(model);
    const std::string name = p.filename().string();
    if (p.extension() == ".strata" || name.find(".strata.part-") != std::string::npos)
        return !fs::is_directory(model);
    std::error_code ec;
    if (!fs::is_regular_file(model, ec)) return false;  // unreadable, absent or a directory: the name decides
    std::ifstream f(model, std::ios::binary);
    char magic[8] = {};
    return f.read(magic, 8) && std::memcmp(magic, "STRATA\0\1", 8) == 0;
}

// A libosmos pack (osmos.json, MIT) is read natively by app/osmos_pack.*: its model/shards are stock GGUF (or a
// delta/patch assembled once into the model cache), its Engram table maps to --ple, a GGUF drafter maps to
// --mtp/--dflash, and libosmos-only sidecars are validated and named rather than silently dropped.

// A DSpark draft head (antirez/deepseek-v4-gguf, general.architecture = "deepseek4-dspark"): an mtp.* block of
// three stages that taps a DeepSeek-V4-Flash trunk and drafts for it, so it cannot generate on its own. Judged by
// the header, which is the only thing that says what it is -- the container is an ordinary GGUF and the name is its
// publisher's, so neither the magic nor the file name would decide.
bool dspark_head(const std::string& model) {
    return gguf_architecture(model) == "deepseek4-dspark";
}

// A 1BP package (a retired model format: its first four bytes are "1BP\0"). Not to be confused with
// the 1BPKCRYP magic of a sealed NPU kernel set, which is current (tools/seal_manifest.py). Serve names
// the file instead of handing it to llama.cpp, which would fail on the magic.
bool onebp_file(const std::string& model) {
    std::ifstream f(model, std::ios::binary);
    char magic[4] = {};
    return f.read(magic, 4) && std::memcmp(magic, "1BP\0", 4) == 0;
}

// SIGTERM / SIGINT: stop serving and take the backend down with us.
std::atomic<bool> g_stop{false};
extern "C" void on_stop_signal(int) { g_stop = true; }

int free_port() {
#ifdef _WIN32
    // Winsock is started by httplib.h (its WSInit)
    const SOCKET s = ::socket(AF_INET, SOCK_STREAM, 0);
    const bool bad_socket = s == INVALID_SOCKET;
    auto close_socket = [&] { ::closesocket(s); };
    int len = sizeof(sockaddr_in);
#else
    const int s = ::socket(AF_INET, SOCK_STREAM, 0);
    const bool bad_socket = s < 0;
    auto close_socket = [&] { ::close(s); };
    socklen_t len = sizeof(sockaddr_in);
#endif
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    if (bad_socket || ::bind(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0 ||
        ::getsockname(s, reinterpret_cast<sockaddr*>(&a), &len) != 0) {
        if (!bad_socket) close_socket();
        throw std::runtime_error("cannot find a free loopback port");
    }
    const int port = ntohs(a.sin_port);
    close_socket();
    return port;
}

#if defined(__linux__)
// Who holds a loopback port: the backend serve started (or a process it started), or someone
// else. free_port() releases its port before the child binds it, so another local process could
// bind it first and answer the readiness probe; serve must not send it client requests.
enum class PortOwner { kOurs, kOther, kUnknown };

PortOwner port_owner(pid_t child, int port) {
    // the LISTEN sockets on the port (any address), by inode
    std::vector<std::string> inodes;
    bool readable = false;
    for (const char* table : {"/proc/net/tcp", "/proc/net/tcp6"}) {
        std::ifstream f(table);
        if (!f) continue;
        readable = true;
        std::string line;
        std::getline(f, line);  // header
        while (std::getline(f, line)) {
            // sl local_address rem_address st tx:rx tr:when retrnsmt uid timeout inode
            std::istringstream in(line);
            std::string sl, local, remote, st, txrx, trwhen, retr, uid, timeout, inode;
            if (!(in >> sl >> local >> remote >> st >> txrx >> trwhen >> retr >> uid >> timeout >> inode)) continue;
            const size_t colon = local.rfind(':');
            if (st != "0A" || colon == std::string::npos) continue;  // 0A: LISTEN
            if (std::strtol(local.c_str() + colon + 1, nullptr, 16) == port) inodes.push_back("socket:[" + inode + "]");
        }
    }
    if (!readable || inodes.empty()) return PortOwner::kUnknown;
    // the child and its descendants (a backend may be a wrapper that starts the real server)
    std::unordered_map<pid_t, pid_t> parent;
    std::error_code ec;
    for (const auto& ent : fs::directory_iterator("/proc", ec)) {
        const std::string name = ent.path().filename().string();
        if (name.empty() || name.find_first_not_of("0123456789") != std::string::npos) continue;
        std::ifstream st(ent.path() / "stat");
        std::string stat;
        std::getline(st, stat);
        const size_t close = stat.rfind(')');  // the command name may hold spaces and parentheses
        if (close == std::string::npos) continue;
        std::istringstream rest(stat.substr(close + 1));
        std::string state;
        long ppid = 0;
        if (rest >> state >> ppid) parent[pid_t(std::stol(name))] = pid_t(ppid);
    }
    for (const auto& [pid, _] : parent) {
        bool ours = false;
        for (pid_t p = pid, hops = 0; p > 1 && hops < 64; p = parent.count(p) ? parent[p] : 0, ++hops)
            if (p == child) { ours = true; break; }
        if (!ours) continue;
        const fs::path fds = fs::path("/proc") / std::to_string(pid) / "fd";
        for (const auto& fd : fs::directory_iterator(fds, ec)) {
            std::error_code lec;
            const std::string target = fs::read_symlink(fd.path(), lec).string();
            if (!lec && std::find(inodes.begin(), inodes.end(), target) != inodes.end()) return PortOwner::kOurs;
        }
    }
    return PortOwner::kOther;
}
#endif

// A child OpenAI-compatible server on a loopback port.
// The child's environment: ours, plus env_extra where a variable is not set (a value the user
// set wins), plus env_override in place of whatever was set (the few a route must own).
void merge_env(std::vector<std::string>& env_store, const std::vector<std::string>& env_extra,
               const std::vector<std::string>& env_override) {
    for (const auto& e : env_extra) {
        const std::string key = e.substr(0, e.find('=') + 1);
        bool present = false;
        for (const auto& have : env_store) present = present || have.rfind(key, 0) == 0;
        if (!present) env_store.push_back(e);
    }
    for (const auto& e : env_override) {
        const std::string key = e.substr(0, e.find('=') + 1);
        std::erase_if(env_store, [&](const std::string& have) { return have.rfind(key, 0) == 0; });
        env_store.push_back(e);
    }
}

// ONEBIT_BACKEND_PORT_GRACE_S: how long a backend launched with `--port 0` may stay silent before serve calls it a
// defect (default 60 s). A child that never prints its readiness line is indistinguishable from a slow one, and the
// two need different answers: one waits, the other is a launch that asked for a port it will never be told
// (engine#3130 -- a child that is not `1bit serve`, e.g. `--llama-server llama-server`, prints its own format).
// 0 means "no silence limit" and is the DEFAULT: a child in another server's format is now caught at once by
// looks_like_foreign_ready(), and a child that IS `1bit serve` prints its memory line within a second or two and then
// spends as long as the model needs loading -- a 27B can be quiet for minutes, and killing it there is the failure this
// knob would cause rather than prevent. Set it to bound a launch whose child is expected to be silent.
static int backend_port_grace_s() {
    if (const char* e = std::getenv("ONEBIT_BACKEND_PORT_GRACE_S"); e && *e) {
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end != e && *end == '\0' && v >= 0 && v <= 86400) return int(v);
        std::fprintf(stderr, "1bit serve: ONEBIT_BACKEND_PORT_GRACE_S=%s ignored (whole seconds, 0..86400); no silence limit\n", e);
    }
    return 0;
}

// ONEBIT_BACKEND_STOP_GRACE_S: how long Child::stop waits after SIGTERM before SIGKILL (default 30 s).
int stop_grace_s() {
    if (const char* e = std::getenv("ONEBIT_BACKEND_STOP_GRACE_S"); e && *e) {
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end && *end == '\0' && v >= 0 && v <= 86400) return int(v);
        std::fprintf(stderr, "1bit serve: ONEBIT_BACKEND_STOP_GRACE_S=%s ignored (whole seconds, 0..86400); using 30\n", e);
    }
    return 30;
}

// engine#3130 / ONEBIT_FOREIGN_PORT_GRACE_S: how long a backend port answered by a FOREIGN process is tolerated before
// serve refuses it (default 10 s). Both halves of that answer are real and they pull in opposite directions:
//   * a concurrent run's server (or a leftover) can answer the port serve picked for this backend *before* our child has
//     bound it. Our child is then on its way to EADDRINUSE, which is the cause engine#2537's relaunch handles -- refusing
//     at once made that failure terminal and serve exited 1 on a port it picked itself (main red at 44161f231);
//   * a port held for good must still be refused, promptly and with the same message -- `tests/smoke_serve.sh` pins
//     "a port held by another process is refused (rc 1)" and its own 30 s timeout is what caught an unbounded version of
//     this change (the build job of engine#3135).
// So the wait is bounded: inside the grace we keep polling (the child may bind and become the owner, or die and let the
// relaunch run), and at the end of it we refuse exactly as before.
int foreign_port_grace_s() {
    if (const char* e = std::getenv("ONEBIT_FOREIGN_PORT_GRACE_S"); e && *e) {
        char* end = nullptr;
        const long v = std::strtol(e, &end, 10);
        if (end && *end == '\0' && v >= 0 && v <= 86400) return int(v);
        std::fprintf(stderr, "1bit serve: ONEBIT_FOREIGN_PORT_GRACE_S=%s ignored (whole seconds, 0..86400); using 10\n", e);
    }
    return 10;
}

// engine#3130 (part 2): a backend launched with `--port 0` prints the port it bound, and that line is the only place
// the number exists -- `tests/serve_port.sh`'s `serve_port_from_log` parses the same line from shell, so the format is
// already a contract here ("1bit serve: ready on http://127.0.0.1:PORT"). Learning it is what lets a launch stop
// choosing a port and releasing it before the child binds, which is free_port()'s release-then-bind race (engine#1070).
// False when the line is not that line, or carries no usable port.
static bool parse_backend_ready_port(const std::string& line, int& port) {
    static const char kMarker[] = " ready on http://";
    if (line.compare(0, 5, "1bit ") != 0) return false;   // the backend's own line, not model log chatter
    const size_t at = line.find(kMarker);
    if (at == std::string::npos) return false;
    const size_t colon = line.find(':', at + sizeof kMarker - 1);
    if (colon == std::string::npos) return false;
    size_t end = colon + 1;
    while (end < line.size() && std::isdigit(static_cast<unsigned char>(line[end]))) end++;
    if (end == colon + 1) return false;
    const int parsed = std::atoi(line.substr(colon + 1, end - colon - 1).c_str());
    if (parsed <= 0 || parsed > 65535) return false;
    port = parsed;
    return true;
}

// engine#3130 (follow-up to #3164): a readiness line in ANOTHER server's format. The grace that bounds a silent child
// must not bound a child that is talking: `--llama-server llama-server` is the mistake the grace exists for, and it
// announces itself in llama.cpp's own words ("listening on http://..."), while a `1bit serve` child prints the format
// parse_backend_ready_port reads. Recognizing the former lets the wait refuse at once, instead of waiting out a grace
// sized for a child that is loading.
// engine#3171: the predicate and the "is this line ours" rule live in app/serve_foreign.h so the nested case can be
// pinned by a device-free test; this TU keeps only the wiring.
using onebit::serve::foreign_refuses;
using onebit::serve::is_own_line;
using onebit::serve::looks_like_foreign_ready;

#ifdef _WIN32
// Windows: CreateProcess into a job object that kills its processes when its last handle
// closes, so the backend dies with `1bit serve` for any reason (Linux: PR_SET_PDEATHSIG).
class Child {
public:
    Child(const std::vector<std::string>& argv, const std::vector<std::string>& env_extra, int port,
          std::string ready_path = "/health", std::function<void(const std::string&)> on_line = nullptr,
          const std::vector<std::string>& env_override = {}, bool embed = false)
        : port_(port), learned_port_(std::make_shared<std::atomic<int>>(port)),
          ready_path_(std::move(ready_path)) {
        (void)on_line;  // the backend's stderr is its own on Windows
        if (embed) throw std::runtime_error("embedded llama-server is a Linux route (engine#3848)");
        // the command line, each argument quoted the way CommandLineToArgvW reads it back
        std::string cmd;
        for (const auto& a : argv) {
            if (!cmd.empty()) cmd += ' ';
            cmd += '"';
            size_t bs = 0;
            for (char ch : a) {
                if (ch == '\\') { bs++; continue; }
                if (ch == '"') cmd.append(bs * 2 + 1, '\\');
                else cmd.append(bs, '\\');
                bs = 0;
                cmd += ch;
            }
            cmd.append(bs * 2, '\\');
            cmd += '"';
        }
        // our environment plus env_extra (a value the user set wins), as a double-NUL block
        std::vector<std::string> env_store;
        if (char* block = ::GetEnvironmentStringsA()) {
            for (char* e = block; *e; e += std::strlen(e) + 1) env_store.emplace_back(e);
            ::FreeEnvironmentStringsA(block);
        }
        merge_env(env_store, env_extra, env_override);
        std::string env_block;
        for (const auto& e : env_store) { env_block += e; env_block += '\0'; }
        env_block += '\0';
        job_ = ::CreateJobObjectA(nullptr, nullptr);
        if (job_) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
            li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            ::SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &li, sizeof li);
        }
        STARTUPINFOA si{};
        si.cb = sizeof si;
        PROCESS_INFORMATION pi{};
        if (!::CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_SUSPENDED, env_block.data(), nullptr,
                              &si, &pi))
            throw std::runtime_error("cannot start " + argv[0] + " (error " + std::to_string(::GetLastError()) + ")");
        if (job_) ::AssignProcessToJobObject(job_, pi.hProcess);   // before it runs: its children join too
        ::ResumeThread(pi.hThread);
        ::CloseHandle(pi.hThread);
        proc_ = pi.hProcess;
    }
    ~Child() {
        stop();
        if (job_) ::CloseHandle(job_);
    }
    Child(const Child&) = delete;
    Child& operator=(const Child&) = delete;

    void stop() {
        if (!proc_) return;
        ::TerminateProcess(proc_, 1);   // no SIGTERM on Windows; llama-server keeps no state to flush
        ::WaitForSingleObject(proc_, 5000);
        if (DWORD code = 0; ::GetExitCodeProcess(proc_, &code) && code != STILL_ACTIVE) exit_code_ = int(code);
        ::CloseHandle(proc_);
        proc_ = nullptr;
    }

    bool alive() const { return proc_ && ::WaitForSingleObject(proc_, 0) == WAIT_TIMEOUT; }

    bool kill_now(std::chrono::seconds wait) {
        if (!proc_) return true;
        ::TerminateProcess(proc_, 1);
        const bool gone = ::WaitForSingleObject(proc_, DWORD(wait.count() * 1000)) == WAIT_OBJECT_0;
        if (gone) {
            if (DWORD code = 0; ::GetExitCodeProcess(proc_, &code)) exit_code_ = int(code);
            ::CloseHandle(proc_);
            proc_ = nullptr;
        }
        return gone;
    }
    int pid() const { return proc_ ? int(::GetProcessId(proc_)) : -1; }

#else
class Child {
public:
    // on_line, where given, sees every complete line the backend writes to its stderr (Linux)
    Child(const std::vector<std::string>& argv, const std::vector<std::string>& env_extra, int port,
          std::string ready_path = "/health", std::function<void(const std::string&)> on_line = nullptr,
          const std::vector<std::string>& env_override = {}, bool embed = false)
        : port_(port), learned_port_(std::make_shared<std::atomic<int>>(port)),
          ready_path_(std::move(ready_path)) {
        if (embed) {
#if defined(ONEBIT_LLAMA_EMBED)
            std::string err;
            embed_handle_ = onebit_llama_embed_start(argv, env_extra, env_override, err);
            if (embed_handle_ == 0)
                throw std::runtime_error("cannot start embedded llama-server: " + err);
            embed_ = true;
            return;
#else
            throw std::runtime_error("embedded llama-server is not built in this binary");
#endif
        }
        std::vector<char*> args;
        for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
        args.push_back(nullptr);
        std::vector<std::string> env_store;
        for (char** e = environ; *e; ++e) env_store.emplace_back(*e);
        merge_env(env_store, env_extra, env_override);
        std::vector<char*> envp;
        for (auto& e : env_store) envp.push_back(e.data());
        envp.push_back(nullptr);
#if defined(__linux__)
        // The backend's stderr comes through serve (passed on unchanged), so serve keeps its last
        // lines for a watchdog report and can read what it says (docs/serve.md).
        int err[2] = {-1, -1};
        const bool tee = ::pipe2(err, O_CLOEXEC) == 0;
        const pid_t parent = ::getpid();
        pid_ = ::fork();
        if (pid_ < 0) throw std::runtime_error("cannot fork for " + argv[0] + ": " + std::strerror(errno));
        if (pid_ == 0) {
            // The kernel ends the child when `1bit serve` dies for any reason,
            // SIGKILL included, so a backend is never left running on its own.
            // SIGKILL, not SIGTERM: this only fires when serve is already dead, so its stop path (SIGTERM, a
            // grace, then SIGKILL) cannot run, and a llama-server stuck in HRX code publication ignores SIGTERM --
            // one SIGKILLed serve left such a backend holding ~37 GiB of GTT for 23 min with no ticket, and the
            // next GPU job failed POOL_EXHAUSTED (BACKLOG cl-3849 12-12; tests/serve_backend_orphan_test.sh).
            // The backend keeps no state that a SIGTERM would flush.
            ::prctl(PR_SET_PDEATHSIG, SIGKILL);
            if (::getppid() != parent) ::_exit(127);  // parent already gone
            if (tee) ::dup2(err[1], 2);
            ::execvpe(args[0], args.data(), envp.data());
            ::_exit(127);
        }
        if (tee) {
            ::close(err[1]);
            // detached: a backend stuck in the kernel keeps the pipe open, and serve must still exit
            std::thread([fd = err[0], tail = tail_, on_line = std::move(on_line), learned = learned_port_,
                         last_line = last_line_ns_, foreign = foreign_ready_, own = own_line_, drained = drained_] {
                char buf[4096];
                auto handle = [&](const std::string& line) {
                    if (on_line) on_line(line);
                    // engine#3130 part 2: the port only this thread can see -- the child's own readiness line.
                    last_line->store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                     std::memory_order_relaxed);
                    int parsed_port = 0;
                    if (is_own_line(line)) own->store(true, std::memory_order_relaxed);
                    if (parse_backend_ready_port(line, parsed_port)) learned->store(parsed_port);
                    // engine#3130 follow-up: a child that is talking is not the mistake the grace is for.
                    else if (looks_like_foreign_ready(line)) foreign->store(true, std::memory_order_relaxed);
                };
                for (;;) {
                    const ssize_t n = ::read(fd, buf, sizeof buf);
                    if (n < 0 && errno == EINTR) continue;
                    if (n <= 0) break;
                    for (ssize_t done = 0; done < n;) {
                        const ssize_t w = ::write(2, buf + done, size_t(n - done));
                        if (w < 0 && errno == EINTR) continue;
                        if (w <= 0) break;
                        done += w;
                    }
                    for (const std::string& line : tail->feed(buf, size_t(n))) handle(line);
                }
                // a last line the child wrote with no newline is still a line once its stderr ends
                for (const std::string& line : tail->finish()) handle(line);
                drained->store(true);   // every line has been through the tail and on_line (#4814)
                ::close(fd);
            }).detach();
            reader_ = true;
        }
#else
        // No parent-death signal outside Linux: the SIGTERM/SIGINT handler
        // below still takes the child down with a normal stop.
        if (::posix_spawnp(&pid_, args[0], nullptr, nullptr, args.data(), envp.data()) != 0)
            throw std::runtime_error("cannot start " + argv[0] + ": " + std::strerror(errno));
#endif
    }
    ~Child() { stop(); }
    Child(const Child&) = delete;
    Child& operator=(const Child&) = delete;

    // SIGTERM to the child itself (it shares our process group, so no group signal: that would
    // reach serve and every other backend), then a wait before SIGKILL: a backend that holds an
    // NPU hardware context must get to close it itself.
    // Killing such a process outright, with a live context after an earlier firmware timeout,
    // took the kernel down on amdxdna 0.17.0 (2026-10-11, list_del corruption in
    // amdxdna_client_cleanup). The wait is ONEBIT_BACKEND_STOP_GRACE_S (30 s by default: a
    // backend busy in a long dispatch); the escalation stays, a hung backend for ever is worse.
    // A child that already exited (reaped by alive()) needs nothing: no signal, no wait.
    void stop() {
#if defined(ONEBIT_LLAMA_EMBED)
        if (embed_) { onebit_llama_embed_stop(embed_handle_); return; }
#endif
        if (pid_ <= 0 || reap(WNOHANG)) return;
        ::kill(pid_, SIGTERM);
        const int grace = stop_grace_s();
        for (int i = 0; i < grace * 10; i++) {
            if (reap(WNOHANG)) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        std::fprintf(stderr, "1bit serve: backend pid %d ignored SIGTERM for %d s; sending SIGKILL "
                             "(on amdxdna, killing a process that holds an NPU context can take the kernel down; "
                             "ONEBIT_BACKEND_STOP_GRACE_S sets this wait)\n", int(pid_), grace);
        ::kill(pid_, SIGKILL);
        reap(0);
    }

    bool alive() const {
#if defined(ONEBIT_LLAMA_EMBED)
        if (embed_) return onebit_llama_embed_running(embed_handle_);
#endif
        return pid_ > 0 && !reap(WNOHANG);
    }

    // how the child ended ("exit 3", "signal 6"), "" while it runs or before it was reaped
    std::string exit_text() const {
#if defined(ONEBIT_LLAMA_EMBED)
        if (embed_) return onebit_llama_embed_running(embed_handle_) ? std::string() : "embedded llama-server thread ended";
#endif
        if (!exited_) return "";
        if (WIFEXITED(status_)) return "exit " + std::to_string(WEXITSTATUS(status_));
        if (WIFSIGNALED(status_)) return "signal " + std::to_string(WTERMSIG(status_));
        return "gone";
    }

    // The watchdog's stop: SIGKILL at once (a wedged GPU process does not act on SIGTERM), then
    // up to `wait` for it to go. False when it is still there (stuck in the kernel).
    bool kill_now(std::chrono::seconds wait) {
#if defined(ONEBIT_LLAMA_EMBED)
        if (embed_) { (void) wait; onebit_llama_embed_stop(embed_handle_); return true; }
#endif
        if (reap(WNOHANG)) return true;
        ::kill(pid_, SIGKILL);
        const auto end = std::chrono::steady_clock::now() + wait;
        while (std::chrono::steady_clock::now() < end) {
            if (reap(WNOHANG)) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        return false;
    }
    int pid() const {
#if defined(ONEBIT_LLAMA_EMBED)
        // An embedded instance is a thread in THIS process: report the process pid for diagnostics and
        // watchdog lines. wait_ready skips port_owner for embed_; nothing signal-based targets this value.
        if (embed_) return int(::getpid());
#endif
        return int(pid_);
    }
#endif
    // the backend's last stderr lines (empty where serve does not pass its stderr through)
    std::vector<std::string> last_lines(size_t n) const { return tail_->last(n); }
    // #4814: the reader puts a chunk's lines in the tail before it runs on_line for them, and a child that prints its
    // reason and exits at once is seen dead before that. A verdict on a child that is gone first waits, bounded, for
    // the reader to reach EOF, so it reads every line the child wrote. At once where there is no reader (Windows).
    void wait_output_drained(std::chrono::milliseconds max) const {
        if (!reader_) return;
        const auto end = std::chrono::steady_clock::now() + max;
        while (!drained_->load() && std::chrono::steady_clock::now() < end)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    // engine#3911 follow-up: how the child's own process ended, when it never reached ready (-1 = still
    // running, or nothing was ever started). This is what makes a silent exit attributable. It reaps first
    // because the not-ready verdict usually reads it while the child is still an unreaped zombie, and it
    // decodes the code: status_ holds the raw wait status (exit(3) would otherwise print as 768).
    int exit_status() const {
#if defined(ONEBIT_LLAMA_EMBED)
        if (embed_) return onebit_llama_embed_exit_status(embed_handle_);
#endif
#ifdef _WIN32
        if (!proc_) return exit_code_;
        DWORD code = 0;
        if (!::GetExitCodeProcess(proc_, &code) || code == STILL_ACTIVE) return -1;
        return int(code);
#else
        if (!exited_ && pid_ > 0) reap(WNOHANG);
        if (!exited_) return -1;
        if (WIFEXITED(status_)) return WEXITSTATUS(status_);
        if (WIFSIGNALED(status_)) return 128 + WTERMSIG(status_);
        return -1;
#endif
    }
    const std::string& ready_path() const { return ready_path_; }
    // A backend whose ready path answers 200 before its model is loaded (loom-serve: GET /v1/status lists the card
    // while it prepares) also says, in that body, whether the model is ready yet: `check` reads it and answers 1
    // (ready), 0 (not yet) or -1 (failed for good, with the reason in its second argument). `health` is then the
    // path serve's /health probes once the model is up, where the ready path is not the cheap one.
    void set_ready_check(std::function<int(const std::string&, std::string&)> check, std::string health = "") {
        ready_check_ = std::move(check);
        health_path_ = std::move(health);
    }
    const std::string& health_path() const { return health_path_.empty() ? ready_path_ : health_path_; }

    // Polls the child's ready path (/health; /v1/models for servers without one, which answer
    // only once the model is loaded) until it answers 200, it exits, or time runs out.
    bool wait_ready(std::chrono::seconds timeout, const std::atomic<bool>& stop) const {
        // engine#3130 (part 2): a backend launched with `--port 0` has no port until it prints one, so the client is
        // built when the port appears rather than before the loop; `client_port` tracks which port `c` talks to.
        int                              client_port = -1;
        std::unique_ptr<httplib::Client> c;
        // when this wait first found no port at all (engine#3130): 0 until then
        std::chrono::steady_clock::time_point silent_since{};
        const long long                          start_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        // engine#3848 multi-instance follow-up: the sequential embedded startup calls wait_ready once
        // before the normal readiness loop calls it again, so an alive-but-hung embedded load must
        // share ONE timeout budget across those calls instead of waiting 600 s + 600 s before the
        // failure is reported. Child processes keep the old per-call deadline (relaunches call it
        // again after a fresh child is started).
        const auto wait_now = std::chrono::steady_clock::now();
        if (embed_ && embed_deadline_.time_since_epoch().count() == 0) embed_deadline_ = wait_now + timeout;
        const auto end = (embed_ && embed_deadline_.time_since_epoch().count() != 0) ? embed_deadline_ : wait_now + timeout;
        const auto foreign_grace = std::chrono::seconds(foreign_port_grace_s());
        // A previous call already spent the grace on this child (the relaunch loop calls wait_ready again after it
        // breaks), so the second refusal is immediate: the smoke case must exit well inside its 30 s budget.
        const bool waited_before = port_foreign_;
        auto       foreign_since = std::chrono::steady_clock::time_point{};
        while (std::chrono::steady_clock::now() < end) {
            if (!alive() || stop) return false;
            if (port() <= 0) {
                // engine#3130: nothing to poll yet -- that is the launch's starting state. Two things are worth refusing
                // here and a third is not: (a) a child announcing a port in another server's format is the mistake this
                // grace exists for, and it says so at once; (b) a child that has printed NOTHING for the grace is not a
                // server; (c) a child that is printing lines is loading, and wait_ready's own timeout (900 s for a model
                // load) is the budget for it -- a number sized for (a) must not kill a 27B mid-load.
                if (foreign_refuses(foreign_ready_->load(), own_line_->load())) {
                    std::fprintf(stderr,
                                 "1bit serve: pid %d announced a port in a format `1bit serve` does not print; this launch "
                                 "was given `--port 0`, so the child must report the port it bound (engine#3130)\n",
                                 pid());
                    return false;
                }
                const long long last = last_line_ns_->load();
                const auto      now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
                const auto      quiet_s = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::duration(now_ns - (last != 0 ? last : start_ns))).count();
                if (silent_since.time_since_epoch().count() == 0) silent_since = std::chrono::steady_clock::now();
                const int grace_s = backend_port_grace_s();
                if (grace_s > 0 && quiet_s >= grace_s) {
                    std::fprintf(stderr,
                                 "1bit serve: pid %d has printed nothing for %lld s and has not reported a port; this "
                                 "launch was given `--port 0`, so the child must report the port it bound "
                                 "(ONEBIT_BACKEND_PORT_GRACE_S sets this wait)\n", pid(), (long long)quiet_s);
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
                continue;
            }
            if (port() != client_port) {
                client_port = port();
                c = std::make_unique<httplib::Client>("127.0.0.1", client_port);
                c->set_connection_timeout(1);
            }
            if (auto r = c->Get(ready_path_); r && r->status == 200) {
#if defined(__linux__)
                if (!embed_ && port_owner(pid_, port()) == PortOwner::kOther) {
                    // engine#3130: something else owns this port. Two cases, one answer each: our child may still bind it
                    // (or die with EADDRINUSE and let #2537's relaunch fire) -- so keep polling -- but a port held for
                    // good must be refused, so the wait is bounded by ONEBIT_FOREIGN_PORT_GRACE_S. Printed on the first
                    // sighting and again at the refusal, not every 250 ms.
                    const auto now = std::chrono::steady_clock::now();
                    if (!port_foreign_) {
                        port_foreign_ = true;
                        foreign_since = now;
                        std::fprintf(stderr,
                                     "1bit serve: port %d answers, but not from the backend serve started (pid %d); waiting "
                                     "up to %d s for it (engine#3130)\n",
                                     port(), int(pid_), int(foreign_grace.count()));
                    }
                    if (waited_before || now - foreign_since >= foreign_grace) {
                        std::fprintf(stderr,
                                     "1bit serve: port %d is still not the backend serve started (pid %d) after %d s; "
                                     "refusing to use it\n",
                                     port(), int(pid_), int(foreign_grace.count()));
                        return false;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(250));
                    continue;
                }
#endif
                if (ready_check_) {
                    std::string why;
                    const int state = ready_check_(r->body, why);
                    if (state < 0) {
                        std::fprintf(stderr, "1bit serve: %s\n", why.c_str());
                        return false;
                    }
                    if (state == 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(250));
                        continue;
                    }
                }
                if (embed_) embed_deadline_ = {};
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }
        return false;
    }

    int port() const { return learned_port_->load(); }

private:
#ifdef _WIN32
    HANDLE proc_ = nullptr, job_ = nullptr;
    // engine#3883 Windows step 1: the members the shared methods below read. Windows has no embedded instance
    // (the constructor refuses embed) and no /proc to tell who owns a port, so these keep their defaults.
    bool embed_ = false;
    mutable std::chrono::steady_clock::time_point embed_deadline_{};
    mutable bool port_foreign_ = false;
    mutable int exit_code_ = -1;   // the child's exit code once it is gone and its handle closed (exit_status)
#else
    // Every waitpid on the child goes through here, so alive() and stop() agree: once the child
    // is reaped (options WNOHANG to poll, 0 to wait) its status is kept and pid_ is -1. True once
    // the child is gone. ECHILD (reaped elsewhere) counts as gone with no status.
    bool reap(int options) const {
        if (pid_ <= 0) return true;
        int status = 0;
        pid_t r;
        while ((r = ::waitpid(pid_, &status, options)) < 0 && errno == EINTR) {}
        if (r == 0) return false;
        if (r == pid_) { exited_ = true; status_ = status; }
        pid_ = -1;
        return true;
    }
    bool embed_ = false;          // engine#3848 PR 0: the instance is a thread in this process, not a child pid
    llama_embed_handle embed_handle_ = 0;  // engine#3848 multi-instance: this instance's embedded handle
    mutable std::chrono::steady_clock::time_point embed_deadline_{};  // one wait budget across startup waits
    mutable pid_t pid_ = -1;      // the running child; -1 once reaped (or never started)
    mutable bool exited_ = false; // reaped with a status (status_)
    mutable int status_ = 0;
    // engine#3130: answered at least once by a process that is NOT this child. Such an answer is tolerated for
    // ONEBIT_FOREIGN_PORT_GRACE_S (see foreign_port_grace_s) and then refused, and a second call to wait_ready refuses
    // at once -- both because a port that is held for good must still fail fast with the message smoke_serve greps for.
    mutable bool port_foreign_ = false;
#endif
    // engine#3130 (part 2): the port this child actually bound. Written by the detached stderr drain thread (which
    // cannot capture `this`), read by wait_ready()/port(); shared and atomic for that reason. Equal to the launch
    // port unless the launch passed 0 and the child reported its own.
    std::shared_ptr<std::atomic<int>> learned_port_ = std::make_shared<std::atomic<int>>(0);
    // engine#3130 follow-up: what the drain thread has seen, so wait_ready can tell a loading child (lines, no port yet)
    // from a binary that will never print one. Both are written by the detached thread, hence shared and atomic.
    std::shared_ptr<std::atomic<long long>> last_line_ns_ = std::make_shared<std::atomic<long long>>(0);
    std::shared_ptr<std::atomic<bool>> foreign_ready_ = std::make_shared<std::atomic<bool>>(false);
    // engine#3171: a child that has printed a `1bit ` line IS our own format, whatever else reaches the pipe. A nested
    // `1bit serve` child tees its own child's lines unchanged, so llama-server's "listening on http://..." arrives in
    // THIS reader -- and on the `--laya-models` rail, which is the one that launches its child with `--port 0`, that
    // grandchild line was taken for a foreign backend and the launch was refused while it was working.
    std::shared_ptr<std::atomic<bool>> own_line_ = std::make_shared<std::atomic<bool>>(false);
    // #4814: set by the reader thread at EOF (see wait_output_drained); reader_ says whether there is one
    std::shared_ptr<std::atomic<bool>> drained_ = std::make_shared<std::atomic<bool>>(false);
    bool reader_ = false;
    int port_;
    std::string ready_path_;
    std::function<int(const std::string&, std::string&)> ready_check_;
    std::string health_path_;
    std::shared_ptr<LineTail> tail_ = std::make_shared<LineTail>();
};

std::string model_id(const Options& o) {
    if (!o.alias.empty()) return o.alias;
    fs::path p(o.model);
    if (!p.has_filename()) p = p.parent_path();
    // Only a .gguf loses its extension: "Qwen3-0.6B-4bit" is a name, not a stem.
    return p.extension() == ".gguf" ? p.stem().string() : p.filename().string();
}

// For the two GLM architectures the third-party GGUF's embedded template is an older revision than
// the authors' file: serve passes the authors' verbatim template (config/templates/, compiled in as
// generated/glm_templates_default.h) to llama-server as --chat-template instead. A GGUF that already
// carries the exact authors' template bytes is left alone. Explicit request fields (chat_template_kwargs:
// clear_thinking, reasoning_effort) are handed to llama-server unchanged and win over template defaults.
const onebit::GlmOfficialTemplate* glm_template_override_for(const std::string& model) {
    const auto* t = onebit::glm_official_chat_template(gguf_architecture(model));
    if (!t) return nullptr;
    if (onebit::gguf_chat_template_sha(model) == t->sha256) return nullptr;
    return t;
}

// A GGUF's tokenizer.chat_template is a Jinja2 program that runs on every request, so it can rewrite
// the system context with no weight change at all (app/template_pin.h). Every load therefore names its
// sha256 in one line: a model re-pulled with a different template has to be visible in the log. When the
// model has a pin (config/template-pins.json, docs/serve.md "Chat template"), the sha is compared with
// the pinned one: a mismatch warns, and --template-pin-strict refuses the load.
//
// Silent for a model with no template and no pin: nothing runs, nothing to compare. That also keeps the
// header-only fixtures of the route tests on their exact line counts (tests/mem_admit_route.sh).
void announce_template(const Options& o) {
    namespace fs = std::filesystem;
    // A .gguf and a Q4NX model directory both carry a template (metadata key, tokenizer_config.json);
    // anything else (a retired 1BP package) carries none this engine reads.
    if (fs::path(o.model).extension() != ".gguf" && !fs::is_directory(o.model)) return;
    TemplatePins pins;
    if (!o.no_template_pin) {
        std::string text = kDefaultTemplatePinsJson;
        if (!o.template_pin.empty()) {
            std::ifstream in(o.template_pin, std::ios::binary);
            if (!in) throw std::runtime_error("--template-pin: cannot read " + o.template_pin);
            text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        std::string err;
        if (!pins.parse(text, err))
            throw std::runtime_error((o.template_pin.empty() ? std::string("built-in template pins") : o.template_pin) +
                                     ": " + err);
    }
    const std::string id = model_id(o);
    TemplateVerdict v = template_verdict(o.model, {id, fs::path(o.model).filename().string()}, pins);
    if (const auto* gt = glm_template_override_for(o.model)) {
        std::fprintf(stderr,
                     "1bit serve: chat template override: %s -> authors' %s %s sha256=%s (embedded sha256=%s)\n",
                     gguf_architecture(o.model).c_str(), gt->source, gt->file, gt->sha256,
                     v.sha256.empty() ? "none" : v.sha256.c_str());
        v.sha256 = gt->sha256;
    }
    if (v.sha256.empty() && v.key.empty()) return;
    std::fprintf(stderr, "1bit serve: template sha256=%s (%s)\n", v.sha256.empty() ? "none" : v.sha256.c_str(),
                 id.c_str());
    if (!v.mismatch()) return;
    const std::string msg = "template pin: " + id + " (" + v.key + ") expects " + v.pinned + ", the model carries " +
                            (v.sha256.empty() ? std::string("none") : v.sha256) +
                            " in tokenizer.chat_template (docs/serve.md \"Chat template\")";
    if (!o.template_pin_strict) {
        std::fprintf(stderr, "1bit serve: warning: %s\n", msg.c_str());
        return;
    }
    throw std::runtime_error(msg + ": refused, --template-pin-strict");
}

// Forwards an OpenAI POST to the child: the model id becomes the child's (a
// child that rejects ids it did not load gets none), and replies carry ours.
// Counts a request against a backend from the moment it is routed until its reply
// (streamed or not) is complete; the exit summary reports these counts.
struct InFlight {
    explicit InFlight(std::atomic<int>* n) : n_(n) { if (n_) ++*n_; }
    ~InFlight() { if (n_) --*n_; }
    InFlight(const InFlight&) = delete;
    InFlight& operator=(const InFlight&) = delete;
private:
    std::atomic<int>* n_;
};

// whether a request body asks for a streamed reply
bool wants_stream(const std::string& body) {
    try {
        return json::parse(body).value("stream", false);
    } catch (const std::exception&) {
        return false;
    }
}

// watch, where given, tracks the request for the progress watchdog (app/serve_watchdog.h).
// body_override, where given, is the JSON body to send in place of the request's (hybrid: id_slot and
// cache_prompt added); on_first_byte, where given, runs when the first byte of the reply arrives.
void forward(int port, std::shared_ptr<InFlight> held, int draft_max, const std::string& our_id, bool drop_model,
             const std::string& set_model, bool precise, const httplib::Request& req, httplib::Response& res,
             ProgressWatch* watch = nullptr, const json* body_override = nullptr,
             std::function<void()> on_first_byte = nullptr) {
    json body;
    try {
        body = body_override ? *body_override : json::parse(req.body);
    } catch (const std::exception&) {
        res.status = 400;
        res.set_content(R"({"error":{"message":"request body is not JSON"}})", "application/json");
        return;
    }
    if (drop_model) body.erase("model");
    // Greedy short-circuit (issue #560): a request that asks for temperature 0 gets argmax by way of
    // top_k 1 unless it names its own top_k. That skips the full-vocabulary top-p / min-p chain, which
    // on a 262147-entry vocab costs about 2.1 ms per token (ZAYA1-8B: 118 -> 153 tok/s). A request that
    // states any other temperature is untouched.
    if (body.contains("temperature") && body["temperature"].is_number() &&
        body["temperature"].get<double>() <= 0.0 && !body.contains("top_k"))
        body["top_k"] = 1;
    // --precise: a follow-up turn differs from a cold run of the same conversation because its new tokens form a
    // different batch than the cold prefill does (different kernels, different reduction order), and a near-tie
    // then flips. The only way to make the two bitwise identical is to take the cold path: re-prefill the whole
    // conversation instead of continuing from the KV cache. That is what this costs - the TTFT of the whole
    // conversation on every turn - which is why it is off by default.
    if (precise) body["cache_prompt"] = false;
    // MTP by load: a request's own draft length wins; otherwise the router's (see post)
    if (draft_max >= 0 && !body.contains("speculative.n_max")) body["speculative.n_max"] = draft_max;
    if (!set_model.empty()) body["model"] = set_model;
    const bool stream = body.value("stream", false);
    const std::string payload = body.dump();
    const std::string path = req.path;
    if (!stream) {
        // nothing arrives until the whole answer does: the backend's probe is the only progress
        const auto tracked = watch ? watch->begin(port, "POST " + path, req.body.size(), true) : nullptr;
        httplib::Client c("127.0.0.1", port);
        c.set_read_timeout(3600);
        // The backend learns of a client that hung up only when serve closes its own connection:
        // wait for the reply on another thread and close it as soon as the client is gone.
        auto pending = std::async(std::launch::async, [&] { return c.Post(path, payload, "application/json"); });
        bool closed = false;
        while (pending.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready)
            if (!closed && req.is_connection_closed()) {
                closed = true;
                c.stop();
            }
        auto r = pending.get();
        if (on_first_byte) on_first_byte();
        if (!r) {
            res.status = 502;
            res.set_content(R"({"error":{"message":"backend did not answer"}})", "application/json");
            return;
        }
        res.status = r->status;
        try {
            json out = json::parse(r->body);
            if (out.is_object() && out.contains("model")) out["model"] = our_id;
            res.set_content(out.dump(), "application/json");
        } catch (const std::exception&) {
            res.set_content(r->body, r->get_header_value("Content-Type"));
        }
        return;
    }
    // Streaming: relay the child's SSE bytes as they arrive.
    const size_t prompt_bytes = req.body.size();
    res.set_chunked_content_provider("text/event-stream", [port, path, payload, held, watch, prompt_bytes, on_first_byte](size_t, httplib::DataSink& sink) {
        const auto tracked = watch ? watch->begin(port, "POST " + path + " (streamed)", prompt_bytes, false) : nullptr;
        httplib::Client c("127.0.0.1", port);
        c.set_read_timeout(3600);
        bool first = true;
        c.Post(path, httplib::Headers{}, payload, "application/json",
               [&sink, &tracked, &first, &on_first_byte](const char* data, size_t n) {
                   if (first && on_first_byte) on_first_byte();
                   first = false;
                   if (tracked) ProgressWatch::progress(*tracked, n);
                   return sink.write(data, n);
               });
        sink.done();
        return true;
    });
}

// llama-server's own routes that are not chat or completions (/slots, /props, /metrics):
// method, query string and body pass through unchanged; the reply comes back as it is.
void relay(int port, const httplib::Request& req, httplib::Response& res) {
    std::string path = req.path;
    if (!req.params.empty()) {
        std::string query;
        for (const auto& [k, v] : req.params)
            query += (query.empty() ? "?" : "&") + httplib::encode_query_component(k) + "=" + httplib::encode_query_component(v);
        path += query;
    }
    httplib::Client c("127.0.0.1", port);
    c.set_read_timeout(3600);
    const std::string type = req.get_header_value("Content-Type").empty() ? "application/json" : req.get_header_value("Content-Type");
    auto r = req.method == "GET" ? c.Get(path) : c.Post(path, req.body, type);
    if (!r) {
        res.status = 502;
        res.set_content(R"({"error":{"message":"backend did not answer"}})", "application/json");
        return;
    }
    res.status = r->status;
    res.set_content(r->body, r->get_header_value("Content-Type").empty() ? "application/json" : r->get_header_value("Content-Type"));
}

// engine#2537: the line a backend prints when its listening port is already bound. Python's socketserver
// ("OSError: [Errno 98] Address already in use"), llama-server ("couldn't bind HTTP server socket") and
// loom-serve ("socket.c:195: FAILED_PRECONDITION; bind failed (errno 98)", hrx-loom 0.1.0).
inline bool port_in_use_line(const std::string& line) {
    return line.find("Address already in use") != std::string::npos ||
           line.find("couldn't bind HTTP server socket") != std::string::npos ||
           line.find("bind failed (errno 98)") != std::string::npos;
}

// loom-serve's listen flag for a loopback port (it takes --listen=HOST:PORT, not --port)
inline std::string loom_listen_arg(int port) { return "--listen=127.0.0.1:" + std::to_string(port); }

// Rewrite the value after "--port" in a backend's argv (or loom-serve's --listen=127.0.0.1:PORT); the launch
// built it with the port serve first picked.
inline void set_port_arg(std::vector<std::string>& argv, int port) {
    for (size_t k = 0; k < argv.size(); ++k) {
        if (k + 1 < argv.size() && argv[k] == "--port") { argv[k + 1] = std::to_string(port); return; }
        if (argv[k].rfind("--listen=127.0.0.1:", 0) == 0) { argv[k] = loom_listen_arg(port); return; }
    }
}

constexpr int kPortTakenRetries = 2;

struct Launch {
    std::optional<uint64_t> weight_extra; // same plan for default context, preflight retries and final admission
    std::string device;
    int port = 0;
    std::vector<std::string> argv, env;
    // engine#4644: the default context default_ctx chose for an HRX launch, when the command line carries none.
    // The in-process arm has no `-c` in its descriptive argv, so the choice travels here (0 = the model's own).
    long long ctx = 0;
    // true: this backend runs in THIS process (onebit_llama_inproc_open), not as a child. argv/env are then a
    // description for --print-backend rather than something to exec.
    bool inproc = false;
    // engine#3848 PR 0: the fork's own llama-server runs in THIS process on `port` (app/llama_embed.h).
    // argv/env are the real child command line; serve forwards HTTP to `port` exactly as for a child.
    bool embed = false;
    bool drop_model = false;
    std::string set_model;
    bool mtp = false;
    // engine#4756 review: true when this launch's -ub was added by a recipe; preflight only lowers recipe ubatches
    // (vision --mmproj and pooled-role one-pass ubatches are functional, not throughput levers).
    bool recipe_ubatch = false;
    std::string ready_path = "/health";
    std::vector<std::string> env_override;  // set in place of the inherited value (Child)
    bool hybrid = false;     // --device hybrid: the prompt's KV comes from the prefill provider (app/serve_hybrid.h)
    std::string slot_dir;    // hybrid: the backend's --slot-save-path, where the handoff files go
    bool loom_worker = false; // operator-installed OpenAI worker, /health readiness
    bool loom = false;       // the Loom GPU route: loom-serve, not llama-server (app/loom_route.h)
    std::string loom_model;  // loom: the card's model.id, which every request must name
    std::string loom_props;  // loom: the /props answer, from the card as loom-serve was started with it (engine#3743)
    std::string loom_label;  // loom, engine#3840: {"route": "untested", ...} for a community card the user opted into
    // engine#3849 serve-through: Lemonade's own backend serves this file, not this engine. The JSON object /health and
    // --print-backend carry as "served_through" ({recipe, backend, version, binary, reason}); empty for a native launch.
    std::string through;
};

// A Child for this launch, with the launch's readiness rule: loom-serve answers /v1/status at once and lists the
// card while it prepares, so the card's registration state decides (app/loom_route.h, loom_ready).
template <class OnLine>
std::unique_ptr<Child> start_child(const Launch& b, OnLine&& on_line) {
    auto c = std::make_unique<Child>(b.argv, b.env, b.port, b.ready_path, std::forward<OnLine>(on_line), b.env_override,
                                     b.embed);
    if (b.loom)
        c->set_ready_check(
            [id = b.loom_model](const std::string& body, std::string& why) {
                switch (loom::loom_ready(body, id, why)) {
                    case loom::LoomReady::kReady: return 1;
                    case loom::LoomReady::kFailed: return -1;
                    default: return 0;
                }
            },
            "/readyz");
    return c;
}

// One line per request, from the values this process actually has. `tokens` comes from the response's `usage` object,
// which llama-server sends for a non-streamed reply; a streamed reply carries it only in its final SSE chunk, and parsing
// the whole stream here to recover it would cost more than the line is worth - the backend's own line has it (lemond
// surfaces that at log_level=debug). Status and wall time are always real.
// the request body decides how the reply leaves this process, and that changes what the line can honestly say
static bool request_is_stream(const std::string& body) {
    if (body.find("stream") == std::string::npos) return false;
    try {
        return json::parse(body).value("stream", false);
    } catch (const std::exception&) {
        return false;
    }
}

static void log_request_line(const std::string& path, const Launch& b, const httplib::Response& r,
                             const std::chrono::steady_clock::time_point& t0, const char* how, bool stream) {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (stream) {
        // measured, not assumed: httplib runs the content provider after the handler returns, so here the status is
        // still unset and the elapsed time is the hand-off. Reporting "-1 in 0.0 ms" for a healthy stream (the first cut
        // did) looks exactly like a failure, so a stream says what it actually is.
        std::fprintf(stderr, "1bit serve: request %s -> %s :%d stream handed over in %.1f ms | tokens n/a (the backend's"
                             " own line has them) | %s\n", path.c_str(), b.device.c_str(), b.port, ms, how);
        return;
    }
    long pt = -1, ct = -1;
    if (!r.body.empty() && r.body.front() == '{') {
        try {
            const json out = json::parse(r.body);
            if (out.contains("usage") && out["usage"].is_object()) {
                const json& u = out["usage"];
                if (u.contains("prompt_tokens") && u["prompt_tokens"].is_number()) pt = u["prompt_tokens"].get<long>();
                if (u.contains("completion_tokens") && u["completion_tokens"].is_number())
                    ct = u["completion_tokens"].get<long>();
            }
        } catch (const std::exception&) {
        }
    }
    char tok[80] = "tokens n/a";
    if (pt >= 0 && ct >= 0) {
        // one decimal, formatted here: a raw double in a %s slot printed 17 digits in the first cut of this line
        char tps[24] = "";
        if (ct > 0 && ms > 0) std::snprintf(tps, sizeof tps, " %.1f tok/s", ct * 1000.0 / ms);
        std::snprintf(tok, sizeof tok, "prompt %ld completion %ld%s", pt, ct, tps);
    }
    std::fprintf(stderr, "1bit serve: request %s -> %s :%d status %d in %.1f ms | %s | %s\n", path.c_str(),
                 b.device.c_str(), b.port, r.status, ms, tok, how);
}

// A GGUF that carries its own MTP head (<architecture>.nextn_predict_layers > 0: Unsloth's Qwen3.8-27B
// UD-Q4_K_XL holds it as blk.64.nextn.*) drafts with it on HRX only when ONEBIT_DEFAULT_DRAFT=1 is set
// (the v2026.52 release switch below; own-head drafting is off by default). That is what Lemonade's own
// llamacpp recipe does for a model with the "mtp" label (Lemonade reads the same key): `--spec-type
// draft-mtp` and no -md, so llama-server loads the head from the model file. Lemonade's standard benchmark
// (P1, 2026-10-21) had Lemonade's Qwen3.8-27B entry drafting at 24-28 tok/s while the onebit recipe ran it
// without a drafter at 11-12. Not when another drafter is asked for (--mtp, --dflash), for a role server
// (--embedding, --reranking), with a user-asked --parallel > 1 (llama-server drafts per slot; the -np 4
// -kvu default that serve imposes for a gated delta-net model *is* measured: qwen38-27b-nvfp4-plain,
// 2026-12-01, one greedy request gave the same ids and the same 80/139 acceptance as one slot, on four
// prompts, so the guard is about a slot count the user asked for rather than that default), or
// with --no-mtp / ONEBIT_NO_MTP=1.
//
// Release switch (v2026.52): own-head drafting is opt-in, ONEBIT_DEFAULT_DRAFT=1 (or build with
// -DONEBIT_DEFAULT_DRAFT_ON=1) restores the old default.  The GPU route's verify batch is not
// batch-invariant yet (HRX k=3 vs single-token target logits differ by 0.65 maxabs), so drafting
// can change the greedy token stream rather than only the speed.  The speed feature returns as
// the default when the route is batch-invariant.
#ifndef ONEBIT_DEFAULT_DRAFT_ON
#define ONEBIT_DEFAULT_DRAFT_ON 0
#endif
static bool defaults_to_draft() {
    if (const char* e = std::getenv("ONEBIT_DEFAULT_DRAFT")) return std::string(e) == "1";
    return ONEBIT_DEFAULT_DRAFT_ON != 0;
}
bool own_mtp_head(const Options& o, const std::string& device) {
    if (!defaults_to_draft()) return false;
    if (device != "hrx" || o.no_mtp || !o.mtp.empty() || !o.dflash.empty() || !o.role.empty() || o.parallel > 1)
        return false;
    if (const char* e = std::getenv("ONEBIT_NO_MTP"); e && *e && std::string(e) != "0") return false;
    if (fs::path(o.model).extension() != ".gguf") return false;
    if (!gguf_declares_mtp_head(o.model)) return false;
    // The key is a claim; the tensors are what the graph reads. A checkpoint can declare
    // text_config.mtp_num_hidden_layers while shipping no mtp.* weights, and a converter that copies
    // the config writes the key anyway (microsoft/Sico-GUI, engine#3792). Trusting the key cost a
    // GGML_ASSERT inside qwen35.cpp's graph_mtp - an abort ~1 s into the load, before the port bound,
    // which a probe sees only as "serve never reported a port". A split GGUF is searched shard by
    // shard first (its tensors can be in the last one), and a header that cannot be read is not
    // evidence of absence, so that case keeps the head the key declares.
    switch (gguf_mtp_block(o.model)) {
        case MtpBlock::present:
            return true;
        case MtpBlock::unknown:
            std::fprintf(stderr,
                         "1bit serve: %s declares %s.nextn_predict_layers and its MTP block could not be read "
                         "(a shard is missing or a header does not parse): drafting with the head the key "
                         "declares, as before this check\n", o.model.c_str(), gguf_architecture(o.model).c_str());
            return true;
        case MtpBlock::absent:
        default:
            std::fprintf(stderr,
                         "1bit serve: %s declares %s.nextn_predict_layers but no shard carries nextn.eh_proj/"
                         "enorm/hnorm tensors: serving without a drafter\n",
                         o.model.c_str(), gguf_architecture(o.model).c_str());
            return false;
    }
}

// A model with its own MTP head that this route/config will NOT draft with. Not an error (cpu is documented as
// no-own-MTP; --parallel > 1 is an operator choice; hybrid takes no drafter), but it must not be silent: serving
// the trunk with the head unused is the no-op the audit found (acceptance 0, no drafted tokens). Returns the
// reason text, or empty when something else (another drafter, --no-mtp, a role) already explains it.
static std::string own_mtp_not_drafted(const Options& o, const std::string& device) {
    // With own-head drafting opt-in (the release default), serving the trunk without drafting is
    // the expected default, not a warning.
    if (!defaults_to_draft()) return {};
    if (o.no_mtp || !o.mtp.empty() || !o.dflash.empty() || !o.role.empty()) return {};
    if (const char* e = std::getenv("ONEBIT_NO_MTP"); e && *e && std::string(e) != "0") return {};
    if (fs::path(o.model).extension() != ".gguf") return {};
    if (!gguf_declares_mtp_head(o.model)) return {};
    if (gguf_mtp_block(o.model) == MtpBlock::absent) return {};
    if (device == "cpu") return "cpu has no own-MTP drafting in 1bit serve (use --device hrx, or --mtp HEAD.gguf for an explicit head file)";
    if (device == "hybrid") return "hybrid restores a KV cache and takes no drafter";
    if (device == "hrx" && o.parallel > 1) return "--parallel > 1 turns drafting off";
    return {};
}

// The backend process for one device: its command line and environment.
#ifdef ONEBIT_MOE
uint64_t mem_available() {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    unsigned long long kb = 0;
    while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
    std::fclose(f);
    return uint64_t(kb) << 10;
}

// --moe-slots auto: as many experts as fit in free memory beside the tensors the GPU holds, keeping
// a reserve (8 GiB or 15% of free memory) for the KV cache, buffers and everything else. The
// streamer gives every MoE layer an equal share, so the cache costs slots x the mean expert size.
[[maybe_unused]] int auto_moe_slots(const std::string& model) {
    const auto idx = moe::GgufIndex::open(model);
    if (idx.experts.empty()) throw std::runtime_error("--moe-slots: " + model + " has no routed experts");
    double mean = 0;
    for (const auto& [layer, parts] : idx.experts) mean += double(idx.expert_bytes(layer));
    mean /= double(idx.experts.size());
    uint64_t all = 0, experts = 0, mapped = 0;
    for (const auto& t : idx.tensors) {
        all += t.bytes;
        if (t.name.find("_exps.") != std::string::npos) experts += t.bytes;
        else if (t.name.rfind("per_layer_token_embd", 0) == 0) mapped += t.bytes;  // stays file-backed
    }
    const double gib = double(1ull << 30);
    const uint64_t others = all - experts - mapped, avail = mem_available();
    const uint64_t reserve = std::max<uint64_t>(8ull << 30, avail / 100 * 15);
    const int64_t total = int64_t(idx.n_expert) * int64_t(idx.experts.size());
    const int64_t floor = 64 * int64_t(idx.experts.size());  // decode batches stream only above ~8 x top-k per layer
    const double room = double(avail) - double(others) - double(reserve);
    int64_t n = room > 0 ? int64_t(room / mean) : 0;
    n = std::min(n, total);
    if (n < floor) {
        std::fprintf(stderr, "1bit serve: --moe-slots auto: only %.1f GiB free for experts; using %lld slots (%.1f GiB) anyway\n",
                     std::max(0.0, room) / gib, (long long) floor, floor * mean / gib);
        n = floor;
    }
    std::fprintf(stderr, "1bit serve: --moe-slots auto: %lld of %lld experts (%.1f GiB); %.1f GiB free, %.1f GiB of other tensors on the GPU\n",
                 (long long) n, (long long) total, n * mean / gib, avail / gib, others / gib);
    return int(n);
}
#endif

// The GGUF architectures our llama.cpp builds a model for, on HRX0 or on the CPU: generated from
// registry/architectures.json (gguf_architectures.hrx, tools/registry_build.py), so a pin bump that
// regenerates the registry moves this list too - the 2026-11-05 bump to 817d0815b is what added the Zyphra
// family (zamba2, zamba, blackmamba) to it. Anything else (Qwen3.8-Flash-Next's qwen4exp, the upstream-only
// architectures the removed Vulkan build ran) serve declines with a clear message, and Lemonade's own
// llamacpp backend serves it. An empty architecture (a file serve cannot read) is left to llama-server.
std::size_t hrx_arch_count() { return sizeof(kHrxGgufArchs) / sizeof(kHrxGgufArchs[0]); }

bool hrx_missing_arch(const std::string& arch) {
    if (arch.empty()) return false;
    for (const char* a : kHrxGgufArchs)
        if (arch == a) return false;
    return true;
}

// A name one prefix away from an accepted one is the rename case (zaya -> zaya1, engine#3702): the file is
// readable and the family is the same, so the error should say so instead of only "not accepted". One name
// must be a PREFIX of the other (min length 4), so a shared stem like "qwen" does not suggest a sibling
// family by accident.
std::string hrx_arch_close(const std::string& arch) {
    std::string best;
    for (const char* a : kHrxGgufArchs) {
        const std::string s(a);
        const std::size_t shorter = std::min(s.size(), arch.size());
        if (shorter < 4 || s.compare(0, shorter, arch, 0, shorter) != 0) continue;
        if (shorter > best.size()) best = s;
    }
    return best;
}

std::string missing_arch_reason(const std::string& arch) {
    const std::string close = hrx_arch_close(arch);
    return "architecture \"" + arch + "\" is not one the pinned llama.cpp builds a model for (" +
        std::to_string(hrx_arch_count()) + " accepted, registry/architectures.json)" +
        (close.empty() ? "" : "; did you mean \"" + close + "\"?") +
        "\n    The runtime is not the limit: this engine runs the graphs its llama.cpp builds, and the loader is "
        "the part that tracks upstream. tools/ci/arch_drift_check.py names the architectures upstream has that the "
        "pin does not carry; docs/model-coverage.md states what is served.";
}

void refuse_missing_arch(const std::string& model) {
    const std::string arch = gguf_architecture(model);
    if (!hrx_missing_arch(arch)) return;
    throw std::runtime_error(model + ": " + missing_arch_reason(arch) +
                             " Until the pin carries it, Lemonade's llamacpp backend serves this file.");
}

// engine#3849 serve-through fallback (owner decision 12-20). A GGUF whose architecture the pinned llama.cpp does not
// build (refuse_missing_arch) is handed to Lemonade's own `llamacpp` backend -- the plain Vulkan `llama-server` lemond
// installs and pins in its cache (`<cache>/bin/llamacpp/vulkan/`, version.txt) -- instead of refused. It runs as
// serve's child, so dispatch, /health and restarts are the child route's; it is never in-process and never native.
// Not through lemond's HTTP API: under lemond's `onebit` recipe, asking the same lemond to load a second LLM would
// evict this serve (max one LLM). Container recipes (gufo, ds4, rocmfpx, halogen, nathanw, halobox) are not covered:
// the appliance ships no container runtime (os/mini/release-check.sh, owner 5 Dec; #3849 design comment).
std::vector<std::string> lemonade_cache_dirs(const Options& o) {
    std::vector<std::string> dirs;
    auto env = [](const char* k) { const char* v = std::getenv(k); return std::string(v ? v : ""); };
    if (!o.lemonade_cache.empty()) dirs.push_back(o.lemonade_cache);
    if (const std::string v = env("LEMONADE_CACHE_DIR"); !v.empty()) dirs.push_back(v);
    if (const std::string v = env("CACHE_DIRECTORY"); !v.empty()) dirs.push_back(v);
    if (const std::string v = env("XDG_CACHE_HOME"); !v.empty()) dirs.push_back(v + "/lemonade");
    if (const std::string v = env("HOME"); !v.empty()) dirs.push_back(v + "/.cache/lemonade");
    dirs.push_back("/var/cache/lemonade");
    return dirs;
}

// Native stays the default: only a GGUF the pinned llama.cpp refuses by architecture goes through, unless the
// operator asked (--through) or said no (--native-only).
bool through_wanted(const Options& o, const std::string& device) {
    const bool gguf_route = (device == "hrx" || device == "cpu") && fs::path(o.model).extension() == ".gguf";
    // never silent: a --through that reached a launch it cannot apply to is refused, not dropped (refuse_unserved_through
    // stops the known cases earlier; this catches a route that resolves its device later)
    if (!o.through.empty() && !gguf_route)
        throw std::runtime_error("--through llamacpp cannot serve " + o.model + " on " + device +
                                 ": only a GGUF on hrx or cpu goes through (engine#3849)");
    if (!gguf_route) return false;
    if (!o.through.empty()) return true;
    return !o.native_only && hrx_missing_arch(gguf_architecture(o.model));
}

std::vector<std::string> lora_argv(const Options& o);
void check_lora_adapters(const Options& o);

Launch through_launch(const Options& o, const std::string& device, int child_port) {
    const std::string arch = gguf_architecture(o.model);
    const bool asked = !o.through.empty();
    const std::string reason = asked ? "--through llamacpp asked for it"
                                     : "architecture \"" + arch + "\" is not one the pinned llama.cpp builds a model for";
    std::string bin, version, tried;
    for (const std::string& d : lemonade_cache_dirs(o)) {
#if defined(_WIN32)
        // engine#3883 Windows: Lemonade's Windows llamacpp backend is llama-server.exe; the CRT's access() has no X_OK
        // (an executable is any regular file there)
        const fs::path b = fs::path(d) / "bin" / "llamacpp" / "vulkan" / "llama-server.exe";
        tried += (tried.empty() ? "" : ", ") + b.string();
        std::error_code ec;
        if (fs::is_regular_file(b, ec)) {
#else
        const fs::path b = fs::path(d) / "bin" / "llamacpp" / "vulkan" / "llama-server";
        tried += (tried.empty() ? "" : ", ") + b.string();
        std::error_code ec;
        if (fs::is_regular_file(b, ec) && ::access(b.c_str(), X_OK) == 0) {
#endif
            bin = b.string();
            std::ifstream v(b.parent_path() / "version.txt");
            std::getline(v, version);
            break;
        }
    }
    if (bin.empty()) {
        const std::string why = "the serve-through fallback found no Lemonade llamacpp (vulkan) backend: tried " + tried +
                                ". Install it with `lemonade backends install llamacpp:vulkan`, or name lemond's cache "
                                "dir with --lemonade-cache (engine#3849, docs/serve.md \"Served through Lemonade\")";
        if (asked) throw std::runtime_error(o.model + ": " + why);
        try {
            refuse_missing_arch(o.model);
        } catch (const std::runtime_error& e) {
            throw std::runtime_error(std::string(e.what()) + "\n    " + why + "; --native-only refuses without looking.");
        }
    }
    // cl-strixguide review of #4695 (1): an option Lemonade's plain llama-server cannot honour is refused by name, never
    // dropped -- the "accepted and silently ignored" failure inproc_route_possible was written to stop. What it does take
    // is passed the way launch_for passes it to our own child.
    std::vector<std::string> cannot;
    if (!o.mtp.empty() || o.mtp_max > 0 || !o.mtp_p_min.empty()) cannot.push_back("--mtp");
    if (!o.dflash.empty()) cannot.push_back("--dflash");
    if (!o.ple.empty() || !o.ple_sidecar.empty()) cannot.push_back("--ple/--ple-sidecar");
    if (o.moe_slots != 0 || o.moe_prefetch != 0 || !o.moe_predict.empty() || !o.moe_subst.empty())
        cannot.push_back("--moe-slots/--moe-prefetch/--moe-predict/--moe-subst");
    if (o.prefix_slots >= 0 || o.prefix_cache_mb >= 0 || o.prefix_min_gain >= 0 || o.prefix_pin)
        cannot.push_back("--prefix-*");
    if (!o.llama_server.empty()) cannot.push_back("--llama-server (the fallback runs Lemonade's own binary)");
    if (!o.hrx_libhsa.empty()) cannot.push_back("--hrx-libhsa");
    if (o.precise) cannot.push_back("--precise");
    if (o.reasoning_budget >= 0) cannot.push_back("--reasoning-budget");
    if (!cannot.empty()) {
        std::string names;
        for (const auto& c : cannot) names += (names.empty() ? "" : ", ") + c;
        // A local Lemonade installation should not hide the native architecture diagnostics.
        const std::string detail = asked ? reason : missing_arch_reason(arch);
        throw std::runtime_error(o.model + ": served through Lemonade llamacpp (" + detail + "), which cannot honour " +
                                 names + ". Refused rather than ignored: drop " + (cannot.size() > 1 ? "them" : "it") +
                                 " (engine#3849, docs/serve.md \"Served through Lemonade\").");
    }
    Launch l;
    // device stays the route's own string (serve_child keys its routes off it); `through` marks it as not HRX's, and
    // every HRX-only step (keepalive, HRX ctx rule, HRX pricing, warm-up, strict check) skips a through launch.
    l.device = device;
    l.port = child_port;
    l.argv = {bin, "-m", o.model, "--host", "127.0.0.1", "--port", std::to_string(child_port), "--jinja", "--metrics"};
    if (device == "cpu") l.argv.insert(l.argv.end(), {"-ngl", "0"});
    else l.argv.insert(l.argv.end(), {"-ngl", "99"});
    if (o.ctx_size > 0) l.argv.insert(l.argv.end(), {"-c", std::to_string(o.ctx_size)});
    if (!o.alias.empty()) l.argv.insert(l.argv.end(), {"--alias", o.alias});
    if (o.parallel > 0) l.argv.insert(l.argv.end(), {"-np", std::to_string(o.parallel)});
    if (!o.flash_attn.empty()) l.argv.insert(l.argv.end(), {"-fa", o.flash_attn});
    if (!o.ctk.empty()) l.argv.insert(l.argv.end(), {"-ctk", o.ctk});
    if (!o.ctv.empty()) l.argv.insert(l.argv.end(), {"-ctv", o.ctv});
    if (!o.mmproj.empty()) l.argv.insert(l.argv.end(), {"--mmproj", o.mmproj});
    if (!o.loras.empty()) {
        check_lora_adapters(o);   // the same by-name refusal of a wrong adapter the native child gets
        const std::vector<std::string> la = lora_argv(o);
        l.argv.insert(l.argv.end(), la.begin(), la.end());
    }
    l.ready_path = "/health";
    l.through = json{{"recipe", "llamacpp"}, {"backend", "vulkan"}, {"version", version}, {"binary", bin},
                     {"native", false}, {"reason", reason}}.dump();
    std::fprintf(stderr, "1bit serve: %s served through Lemonade llamacpp (vulkan %s, %s): not native (%s); "
                         "--native-only refuses instead (engine#3849)\n",
                 o.model.c_str(), version.empty() ? "?" : version.c_str(), bin.c_str(), reason.c_str());
    return l;
}

bool delta_net_arch(const std::string& arch) {
    return arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3next";
}

// The shared-KV treatment every HRX server with more than one slot needs (engine#3125).
//
// HRX runs attention on the GPU only with one KV stream: `-kvu` shares one cache across the slots
// (per-slot streams are 4-D and its flash attention falls back to the CPU: Qwen3-4B, 4 slots,
// 39 -> 153 tok/s). AMD's Qwen attention path (`qwen.attention`) builds its mask from positions and
// ignores the other sequences, so under `-kvu` the answers bleed into each other; it is turned off
// for these servers.
//
// It used to be applied only when `--parallel` was given explicitly, because the unasked case was
// clamped to one slot for gated delta-net models. That clamp is replaced by an explicit `-np 4` (see
// serve_child), so the treatment has to cover the unasked case too: a multi-slot server with
// `qwen.attention` still on is the bleed this function exists to prevent.
//
// Correcting an earlier claim in this comment: llama-server's default is NOT several slots --
// `common/common.h:477` is `n_parallel = 1`, and the 4-slot + `kv_unified = true` resolution in
// `tools/server/server.cpp:126-131` fires only for `n_parallel < 0`, i.e. an explicit `-np -1`, which
// `serve` never passes. So an unasked server that passes no `-np` gets ONE slot; that is why the
// unasked gated delta-net case has to choose its slot count rather than simply stop clamping.
void apply_shared_kv(std::vector<std::string>& argv, std::vector<std::string>& env) {
    argv.push_back("-kvu");
    bool merged = false;
    for (std::string& e : env)
        if (e.rfind("GGML_HRX_DISABLE_DISPATCH=", 0) == 0) { e += ",qwen.attention"; merged = true; }
    if (!merged) env.push_back("GGML_HRX_DISABLE_DISPATCH=qwen.attention");
}

std::string auto_gguf_device(const Options& o);

// engine#3958: one wording for a GGUF asked for the NPU, used by the NPU build's guard and by the
// llama.cpp argv builder that a build without -DONEBIT_NPU falls through to. The row asserts this text in
// both builds, so the refusal cannot differ by configuration.
static std::string npu_gguf_refusal(const std::string& model) {
    return std::string("GGUF has no NPU converter: ") + model + " is a GGUF, and --device npu serves Q4NX packs.\n"
           "    Run `1bit models list --device npu` to see the NPU entries this image can serve, or pass\n"
           "    --device hrx to run the GGUF on the GPU (docs/npu.md says what the NPU path takes).\n"
           "    A development checkout with tools/gguf_to_q4nx.py can repack it with ONEBIT_GGUF_NPU_REPACK=1.";
}

// engine#3969: the adapter arguments llama.cpp takes, from the Options both GGUF routes build their vector from.
// The helper-process route appends these to its child's argv; the in-process GGUF route (engine#3848 phase 1) reads
// the same Options, so one place keeps --lora/--lora-scaled identical on both.
std::vector<std::string> lora_argv(const Options& o) {
    std::vector<std::string> a;
    for (const auto& l : o.loras) {
        if (l.scale == 1.0f) {
            a.push_back("--lora");
            a.push_back(l.path);
        } else {
            char scale[32];
            std::snprintf(scale, sizeof scale, "%g", static_cast<double>(l.scale));
            // llama.cpp's --lora-scaled takes ONE argument, FNAME:SCALE (its parser rejects a separate scale), so the
            // two-argument form serve accepts is folded here rather than passed through.
            a.push_back("--lora-scaled");
            a.push_back(l.path + ":" + scale);
        }
    }
    return a;
}

// engine#3969: refuse an adapter whose tensors are not in this base, by name, BEFORE a child is spawned. llama.cpp
// says the same thing when it loads the adapter ("LoRA tensor '<name>' does not exist in base model (hint: maybe
// wrong base model?)", src/llama-adapter.cpp) but by then serve's only report is a generic "did not become ready".
// Reads both tensor directories' headers; never a tensor's bytes.
void check_lora_adapters(const Options& o) {
    if (o.loras.empty()) return;
    if (std::filesystem::path(o.model).extension() != ".gguf")
        throw std::runtime_error("--lora: an adapter applies to a GGUF base model, and this serve's model is " + o.model);
    std::set<std::string> base;
    for (const auto& shard : gguf_shards(o.model))
        for (const auto& n : gguf_tensor_names(shard)) base.insert(n);
    if (base.empty())
        throw std::runtime_error("--lora: cannot read the tensor directory of " + o.model + " (is it a GGUF?)");
    for (const auto& l : o.loras) {
        const std::vector<std::string> names = gguf_tensor_names(l.path);
        if (names.empty())
            throw std::runtime_error("--lora " + l.path + ": not a readable GGUF adapter (no tensor directory)");
        // llama.cpp refuses this itself ("expect general.type to be 'adapter'"), after the base has been loaded.
        const std::string type = gguf_string_meta(l.path, "general.type");
        if (type != "adapter")
            throw std::runtime_error("--lora " + l.path + ": not a llama.cpp LoRA adapter GGUF (general.type is '" +
                                     type + "', not 'adapter')");
        std::set<std::string> targets;
        std::vector<std::string> missing;
        for (const auto& n : names) {
            // llama.cpp pairs <base tensor name>.lora_a with .lora_b; another suffix is named by its loader.
            if (n.size() <= 7 || (n.compare(n.size() - 7, 7, ".lora_a") != 0 && n.compare(n.size() - 7, 7, ".lora_b") != 0))
                continue;
            const std::string target = n.substr(0, n.size() - 7);
            targets.insert(target);
            if (!base.count(target) && missing.size() < 3) missing.push_back(target);
        }
        if (targets.empty())
            throw std::runtime_error("--lora " + l.path + ": no .lora_a/.lora_b tensor pairs to apply");
        if (!missing.empty()) {
            std::string m = "--lora " + l.path + ": LoRA tensor '" + missing[0] +
                            "' does not exist in base model (hint: maybe wrong base model?)";
            if (targets.size() > missing.size())
                m += "; at least " + std::to_string(missing.size()) + " of " + std::to_string(targets.size()) +
                     " tensors mismatch";
            throw std::runtime_error(m);
        }
        std::fprintf(stderr, "1bit serve: --lora %s: %zu tensor pair(s) match %s, scale %g\n",
                     l.path.c_str(), targets.size(), o.model.c_str(), static_cast<double>(l.scale));
    }
}

// This binary's own path, which is where ggml looks for its backend modules (`ggml_get_executable_path`) and what the
// vulkan/cuda/metal arms start as their child. Linux reads /proc/self/exe; macOS has no /proc and answers through
// _NSGetExecutablePath, which may return a path with ../ in it -- hence canonical() there; Windows asks
// GetModuleFileNameW (engine#3883 Windows step 1), wide so a profile directory with non-ASCII characters survives.
static fs::path onebit_self_executable_path() {
    std::error_code ec;
#if defined(__APPLE__)
    char buf[4096];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) == 0) {
        const fs::path p = fs::canonical(fs::path(buf), ec);
        if (!ec) return p;
    }
    return {};
#elif defined(_WIN32)
    std::wstring buf(MAX_PATH, L'\0');
    for (;;) {
        const DWORD n = ::GetModuleFileNameW(nullptr, buf.data(), DWORD(buf.size()));
        if (n == 0) return {};
        if (n < buf.size()) { buf.resize(n); return fs::path(buf); }
        if (buf.size() >= 32768) return {};   // the longest path Windows has
        buf.resize(buf.size() * 2);           // truncated: ERROR_INSUFFICIENT_BUFFER, try a bigger buffer
    }
#else
    const fs::path p = fs::read_symlink("/proc/self/exe", ec);
    return ec ? fs::path{} : p;
#endif
}

// The file name ggml gives a backend module on this platform (ggml-backend-reg.cpp backend_filename_prefix/_extension:
// `ggml-` + `.dll` on Windows, where ggml/CMakeLists.txt also drops MinGW's `lib` prefix; `libggml-` + `.so` elsewhere).
static std::string ggml_module_file_name(const char* backend) {
#if defined(_WIN32)
    return std::string("ggml-") + backend + ".dll";
#else
    return std::string("libggml-") + backend + ".so";
#endif
}

// P3 (owner ruling 12-15 10:00, RFC #213): is a ggml-vulkan backend MODULE reachable from this binary? ggml
// resolves modules from the executable's own directory (`ggml_backend_load_best` -> `ggml_get_executable_path`),
// and `GGML_BACKEND_PATH` names one directly. This asks the same two places that the loader will use, without
// opening the module -- so `facts.vulkan` is a fact about this install rather than a constant about shipped builds.
// #4367 asks the filesystem; a file can be beside the binary and still not come up (a box with no Vulkan ICD, a module
// built against a different loader). #4369 had to name exactly that gap for HRX, so route 3's fact asks the same
// question the HRX message asks -- "did it register" -- and not "is there a file". Cheap when there is no module (the
// filesystem answer short-circuits), and llama_backend_init is idempotent when there is one.
static bool ggml_vulkan_backend_available(std::string * description) {
    std::string where;
    if (!ggml_vulkan_module_present(&where)) return false;
    // Only the Vulkan module, and only its own registry: llama_backend_init() would also open libggml-hrx.so in an
    // HRX-DL build and create a Vulkan instance to answer a question about where a request WOULD go (#4375 review).
    return !onebit::onebit_llama_module_device(where, "Vulkan", description).empty();
}

static bool ggml_vulkan_module_present(std::string * where) {
    std::error_code ec;
    const char* env = std::getenv("GGML_BACKEND_PATH");
    if (env != nullptr && *env != '\0' && fs::exists(env, ec)) {
        if (where != nullptr) *where = env;
        return true;
    }
    const fs::path self = onebit_self_executable_path();
    if (self.empty()) return false;
    const fs::path beside = self.parent_path() / ggml_module_file_name("vulkan");
    if (!fs::exists(beside, ec)) return false;
    if (where != nullptr) *where = beside.string();
    return true;
}

// P4 (engine#3883 route 4): the same two questions for ggml-cuda. ggml resolves backend modules from the
// executable's directory, and the module registers through its own `ggml_backend_cuda_reg()`, so asking its
// registry ("did it register a CUDA device") is the fact the route needs -- a file beside the binary is only half.
static bool ggml_cuda_backend_available(std::string * description) {
    std::string where;
    if (!ggml_cuda_module_present(&where)) return false;
    return !onebit::onebit_llama_module_device(where, "CUDA", description).empty();
}

static bool ggml_cuda_module_present(std::string * where) {
    std::error_code ec;
    const char* env = std::getenv("GGML_BACKEND_PATH");
    if (env != nullptr && *env != '\0' && fs::exists(env, ec)) {
        if (where != nullptr) *where = env;
        return true;
    }
    const fs::path self = onebit_self_executable_path();
    if (self.empty()) return false;
    const fs::path beside = self.parent_path() / ggml_module_file_name("cuda");
    if (!fs::exists(beside, ec)) return false;
    if (where != nullptr) *where = beside.string();
    return true;
}

// engine#4980 follow-up: price the Vulkan/CUDA default context against the registered device's own memory
// (ggml_backend_dev_memory) so NVIDIA CUDA and Intel Arc hosts -- which have no amdgpu GTT pool -- are capped
// by the card, not by the model's raw context. Returns host memory unchanged when the device reports no figure,
// and the arm's helper then keeps the conservative 4096 floor.
static sysinfo::Memory gpu_arm_memory(const std::string& device) {
    // P5: metal is the same question asked of ggml-metal ("MTL<n>"; its memory is the GPU's recommended working set)
    const char* needle = device == "cuda" ? "CUDA" : device == "metal" ? "MTL" : "Vulkan";
    std::string where;
    const bool present = device == "cuda"  ? ggml_cuda_module_present(&where)
                       : device == "metal" ? ggml_metal_module_present(&where)
                                           : ggml_vulkan_module_present(&where);
    if (!present) return sysinfo::memory();
    const onebit::DeviceMemory dm = onebit::onebit_llama_module_memory(where, needle);
    if (!dm.ok || dm.total_bytes == 0) return sysinfo::memory();
    sysinfo::Memory mem;
    mem.has_meminfo = true;
    mem.mem_total = dm.total_bytes;
    mem.mem_available = dm.free_bytes;
    // default_ctx prices a GPU launch against this pool (gtt_free = total - used = free, ceiling = total - reserve).
    mem.has_gtt = true;
    mem.gtt_total = dm.total_bytes;
    mem.gtt_used = dm.total_bytes > dm.free_bytes ? dm.total_bytes - dm.free_bytes : 0;
    mem.card = device;
    return mem;
}

// P5 (engine#3883 route 5, #4472 review): the same two questions for ggml-metal, which is what /v1/route's
// `available.metal` was missing -- the key has been emitted since #4414 while `facts.metal` had no writer outside
// the unit test, so the map answered `false` on every run, macOS included, and a correct Metal build could not be
// told from a missing module.
//
// ggml resolves modules from the executable's own directory (`ggml_get_executable_path`), so the file question is
// asked there (and through GGML_BACKEND_PATH, as for vulkan/cuda). On Linux that directory is /proc/self/exe;
// macOS has no /proc and answers through _NSGetExecutablePath, which may return a path with ../ in it -- hence
// canonical() there. The device question is the registry, as for the other two: name "MTL<n>" and the GPU name as
// the description (ggml-metal-device.m:1302), so the needle is "MTL".
static bool ggml_metal_module_present(std::string * where) {
    std::error_code ec;
    const char* env = std::getenv("GGML_BACKEND_PATH");
    if (env != nullptr && *env != '\0' && fs::exists(env, ec)) {
        if (where != nullptr) *where = env;
        return true;
    }
    const fs::path self = onebit_self_executable_path();
    if (self.empty()) return false;
    // .dylib is the Apple name; .so is checked too so an ELF test tree beside the binary answers the same question.
    for (const char * name : {"libggml-metal.dylib", "libggml-metal.so"}) {
        const fs::path beside = self.parent_path() / name;
        if (fs::exists(beside, ec)) {
            if (where != nullptr) *where = beside.string();
            return true;
        }
    }
    return false;
}

static bool ggml_metal_backend_available(std::string * description) {
    std::string where;
    if (!ggml_metal_module_present(&where)) return false;
    return !onebit::onebit_llama_module_device(where, "MTL", description).empty();
}

// engine#3848 item 1 / P2: with ONEBIT_LLAMA_HRX_DL the HRX tree builds `ggml-hrx` as a ggml MODULE, so the
// llama-server in that tree carries no embedded backend -- and ggml's loader has no "hrx" in its name list (the same
// gap app/llama_backends.h names for the in-process loader), so the child dies on its own command line with
// `error while handling argument "--device": invalid device: HRX0` (measured 12-13 on `1bit serve --device hrx`).
// The module sits beside that server, in the tree that built it, so name it explicitly rather than leaving the child
// to guess. A tree built WITHOUT DL has the backend linked in and nothing to name: the file's absence is the signal.
static std::vector<std::string> hrx_backend_module_env(const std::string& server_path) {
    std::vector<std::string> out;
    // An explicit path wins, as it does in-process -- but an EMPTY one is not a path: `GGML_BACKEND_PATH=` is how a
    // wrapper clears a variable it does not want, and treating that as "the operator meant this" left the child with
    // `invalid device: HRX0` (measured 12-13 on a harness that set it empty).
    if (const char * explicit_path = std::getenv("GGML_BACKEND_PATH"); explicit_path != nullptr && *explicit_path != '\0')
        return out;
    std::error_code ec;
    const fs::path beside = fs::path(server_path).parent_path() / "libggml-hrx.so";
    if (!fs::exists(beside, ec)) return out;
    out.push_back("GGML_BACKEND_PATH=" + beside.string());
    return out;
}

#if defined(__linux__)
// engine#4452 (comment 7726343982): an HRX code publication on an otherwise idle device can be left unexecuted until
// ANOTHER process creates and destroys KFD queues -- on the appliance that was the console TUI's 121 s probe, so a
// first long prefill took 121, 242 ... 1100 s. Measured: fresh 27B servers stalled in 30/30 rounds with no second
// process on HRX0 and in 0/20 with an idle second process holding queues. A KFD process is one per address space, so
// serve cannot do this from its own process (the model may be in it): tools/hrx-keepalive.c is that second process.
// It opens HRX0 through the HRX server's own libggml/libggml-hrx (--lib-dir), holds it idle, and dies with serve
// (PR_SET_PDEATHSIG + a parent poll; Child adds its own). One per serve, started before the backends load, since a
// publication can stall inside the load too. ONEBIT_HRX_KEEPALIVE=0 turns it off; ONEBIT_HRX_KEEPALIVE_BIN names
// the binary (default: hrx-keepalive beside this executable). A missing binary or a keep-alive that cannot open the
// device is reported and changes nothing else. A mitigation: the runtime cause is still open on engine#4452.
static std::unique_ptr<Child> start_hrx_keepalive(const Options& o, const Launch& hrx) {
    if (const char* off = std::getenv("ONEBIT_HRX_KEEPALIVE"); off != nullptr && std::string(off) == "0") {
        std::fprintf(stderr, "1bit serve: hrx-keepalive off (ONEBIT_HRX_KEEPALIVE=0); HRX code publications may wait "
                             "for another process on an idle device (engine#4452)\n");
        return nullptr;
    }
    std::error_code ec;
    fs::path bin;
    if (const char* b = std::getenv("ONEBIT_HRX_KEEPALIVE_BIN"); b != nullptr && *b != '\0') bin = b;
    else bin = onebit_self_executable_path().parent_path() / "hrx-keepalive";
    const fs::path lib_dir = fs::path(o.llama_server.empty() ? default_llama_server() : o.llama_server).parent_path();
    if (bin.empty() || !fs::exists(bin, ec) || lib_dir.empty() || !fs::exists(lib_dir, ec)) {
        std::fprintf(stderr, "1bit serve: hrx-keepalive not started (binary '%s', HRX libraries '%s'): HRX code "
                             "publications may wait for another process on an idle device (engine#4452)\n",
                     bin.string().c_str(), lib_dir.string().c_str());
        return nullptr;
    }
    // the HRX launch's environment, so the keep-alive loads the same HSA runtime and backend module as the server
    return std::make_unique<Child>(std::vector<std::string>{bin.string(), "--lib-dir", lib_dir.string()}, hrx.env, 0,
                                   "/health", nullptr, hrx.env_override);
}
#endif

// P2 (owner 12-13 16:00): can this request be served from THIS process, or does it need the llama-server child?
//
// The measured answer is "yes" for a plain GGUF on hrx/cpu: the payload comparison on main (`Qwen3-0.6B`, both routes on
// HRX0) is field-for-field identical, down to the 135 characters of reasoning, with the child's only edge being its
// prompt-prefix cache (warm 0.094 s vs 0.107 s) -- a cache, not a different answer (engine#3847).
//
// Everything else still needs the child, and says so rather than silently behaving differently: a child-only feature
// the caller asked for wins and the route falls back with a printed reason. The list is the argv the child gets and
// this process has no equivalent for.
static bool inproc_route_possible(const Options& o, const std::string& device, std::string& why_not) {
#if !defined(ONEBIT_LLAMA_INPROC)
    why_not = "this build has no in-process llama (ONEBIT_LLAMA_INPROC=OFF)";
    return false;
#else
    if (o.llama_child) { why_not = "--llama-child"; return false; }
    // --print-backend exists to hand a CALLER the command it will start (Lemonade's onebit recipe, one HTTP hop) -- the
    // in-process route has no such command, so those modes keep asking the child's question. Printing an in-process
    // descriptor instead would be a plan nobody can exec, which is the failure these rows caught (build, 12-13).
    if (o.print_backend || o.print_backend_env) { why_not = "--print-backend"; return false; }
    // `--llama-server PATH` names the binary a CHILD would be started from, so it selects the child by construction --
    // the in-process route has no use for it, and ignoring it would silently discard the operator's instruction (the
    // OOM-message row drives exactly this: it hands serve a backend that fails to allocate and expects serve to report
    // the child's own line).
    if (!o.llama_server.empty()) { why_not = "--llama-server"; return false; }
    if (device != "hrx" && device != "cpu") { why_not = "--device " + device; return false; }
    // A GGUF carrying its own MTP head with ONEBIT_DEFAULT_DRAFT=1 drafts on HRX (own_mtp_head). The in-process route
    // has no drafting loop, so handing it such a model served the trunk with the head silently unused -- no acceptance,
    // no drafted tokens, only llama's "unused tensor blk.NN.nextn..." lines in the log. A silent MTP no-op is a wrong
    // route, not a slower one: hand the model to the child, which adds --spec-type draft-mtp, and print why. With the
    // release default (drafting opt-in, own_mtp_head false) the in-process route serves the trunk as requested.
    // This check comes before the HRX-device probe: on a build without the module the same model still belongs to
    // the child, and the reason the operator needs to see is the MTP head, not the missing device.
    if (own_mtp_head(o, device)) {
        why_not = "a model with its own MTP head is the child's (in-process would serve it without drafting)";
        return false;
    }
    // engine#4611 follow-up (orchestrator 12-17 06:20): an in-process route that ASKED for hrx but has NO HRX device
    // in THIS process used to load the whole model on the CPU and still print "on hrx (1bit)". Measured 12-17 on the
    // shipped package 1bit (a build without ONEBIT_LLAMA_HRX_DL): `1bit llama-probe` -> "ggml devices (1): [0] CPU",
    // `load_tensors: layer N assigned to device CPU` for every layer, Swift-1.5 IQ2_XS answered at 8.0 tok/s on the
    // CPU. The child route HAS HRX (the hrx llama-server), so ask the roster - after the module is loaded - and fall
    // back to the child with the reason printed (launch_for names it on the "on the llama-server child" line).
    if (device == "hrx") {
        onebit::onebit_llama_backends_ready();
        if (!onebit::onebit_llama_has_device("HRX")) {
            why_not = "no HRX device in this process (libggml-hrx.so is not loaded: a build without "
                      "ONEBIT_LLAMA_HRX_DL, or the module is not beside the binary)";
            return false;
        }
    }
    // engine#3848 MoE streaming row: on HRX source builds (ONEBIT_MOE_STREAMING_HRX) the embedded fork server
    // gets the same --moe-slots argv/env as the child and streams the routed experts in this process; the older
    // inproc_cfg route (no ONEBIT_LLAMA_EMBED) and builds without the streamer keep the child/refusal. The
    // streamer is HRX-only; a cpu launch falls through to launch_for's child branch, which names the rule.
    if (o.moe_slots != 0 || o.moe_prefetch != 0 || !o.moe_predict.empty()) {
#if !defined(ONEBIT_LLAMA_EMBED) || !defined(ONEBIT_MOE_STREAMING_HRX)
        why_not = "MoE streaming is the child's";
        return false;
#else
        if (device != "hrx") { why_not = "MoE streaming works only with --device hrx"; return false; }
#endif
    }
    // engine#3848 multi-instance RAG: --embed/--rerank run beside the chat server in this process on
    // ONEBIT_LLAMA_EMBED builds (up to 3 instances); the older inproc_cfg route has no RAG role and keeps the child.
#if !defined(ONEBIT_LLAMA_EMBED)
    if (!o.embed.empty() || !o.rerank.empty()) { why_not = "RAG (--embed/--rerank) is the child's"; return false; }
    // the older inproc_cfg route has no llama-common reasoning-budget sampler; the child llama-server has
    if (o.reasoning_budget >= 0) {
        why_not = "--reasoning-budget is the child's (this in-process route has no reasoning-budget sampler)";
        return false;
    }
#endif
    // engine#3848 parallel row: on ONEBIT_LLAMA_EMBED the fork server allocates the N slots itself (-np N,
    // one process); the older inproc_cfg route (no ONEBIT_LLAMA_EMBED) carries one slot and keeps the refusal.
#if !defined(ONEBIT_LLAMA_EMBED)
    if (o.parallel > 1) { why_not = "--parallel > 1 is the child's (this in-process route carries one slot)"; return false; }
#endif
    // engine#3848 multi-instance RAG follow-up: --laya builds and routes one backend per device (hrx + cpu);
    // the embedded route now runs chat + RAG instances but the device router's lazy per-device backends
    // are not wired to it yet, so --laya keeps its child backends as it had before the embed.
    if (o.laya_auto || !o.laya_model.empty()) {
        why_not = "--laya routes among devices; the embedded route is not enabled for the device router";
        return false;
    }
    // The three below change WHAT A REQUEST MEANS rather than how fast it is, and none of them exists in inproc_cfg
    // (app/llama_inproc.h: model, alias, ngl, n_ctx) -- so the in-process route must hand them to the child instead of
    // accepting the request and ignoring the flag.
    // --lora/--lora-scaled are the embedded fork server's row (engine#3848): on a build with ONEBIT_LLAMA_EMBED the
    // launch reaches check_lora_adapters() and the embedded server gets the same --lora argv the child does. The older
    // inproc_cfg route (no ONEBIT_LLAMA_EMBED, non-Linux) has no adapter support, so it keeps the refusal rather than
    // accepting a valid --lora and serving the unadapted weights with no validation and no log line.
#if !defined(ONEBIT_LLAMA_EMBED)
    if (!o.loras.empty()) { why_not = "LoRA adapters are the child's (this in-process route carries no adapter support)"; return false; }
#endif
    // engine#3848 --mmproj row: on ONEBIT_LLAMA_EMBED the embedded fork server gets the same --mmproj argv
    // (with the -b 4096 -ub 4096 batch the launch already sets); the older inproc_cfg route (no
    // ONEBIT_LLAMA_EMBED) carries no projector and keeps the refusal.
#if !defined(ONEBIT_LLAMA_EMBED)
    if (!o.mmproj.empty()) { why_not = "a vision/audio projector is the child's (this in-process route carries no projector)"; return false; }
#endif
    // engine#3848 --mtp row: on ONEBIT_LLAMA_EMBED the embedded fork server gets the same explicit MTP
    // drafter argv the child does (--spec-type draft-mtp -md HEAD.gguf -ngld 99) and drafts in this process.
    // A GGUF carrying its own MTP head still takes the child's own_mtp_head rule above; the older inproc_cfg
    // route on builds without ONEBIT_LLAMA_EMBED has no drafter and keeps the refusal.
#if !defined(ONEBIT_LLAMA_EMBED)
    if (!o.mtp.empty()) { why_not = "an MTP drafter is the child's (this in-process route carries no drafter)"; return false; }
#endif
    // engine#3848 --dflash row: on ONEBIT_LLAMA_EMBED the embedded fork server gets the same explicit
    // DFlash drafter argv the child does (--spec-type draft-dflash -md DRAFT -ngld 99, plus the recipe's
    // --spec-draft-n-max) and drafts in this process; the older inproc_cfg route (no ONEBIT_LLAMA_EMBED)
    // carries no drafter and keeps the refusal.
#if !defined(ONEBIT_LLAMA_EMBED)
    if (!o.dflash.empty()) { why_not = "a DFlash drafter is the child's (this in-process route carries no drafter)"; return false; }
#endif
    // engine#3848 RAG single-role row: --embedding/--reranking serve the model itself in that role and run in
    // the embedded server (the role flag is appended to the same argv the child gets once launch_for returns).
    // RAG beside a chat model (--embed/--rerank) uses the multi-instance embedded route (inproc_route_possible
    // above), and the --systemone decision role keeps the child path; the older inproc_cfg route (no
    // ONEBIT_LLAMA_EMBED) has no role support, so it keeps the refusal too.
#if !defined(ONEBIT_LLAMA_EMBED)
    if (!o.role.empty()) { why_not = "a RAG role (--" + o.role + ") is the child's (this in-process route carries no role support)"; return false; }
#else
    if (!o.role.empty() && o.role != "embedding" && o.role != "reranking") {
        why_not = "the --" + o.role + " decision role is the child's";
        return false;
    }
#endif
    // These two carry no weight of their own but still change what the operator asked FOR, and neither exists in
    // inproc_cfg: `--flash-attn` names the kernel path the child was measured on, and `--prefix-cache-mb` asks for the
    // child's prefix cache -- the one thing this PR's own numbers credit to the child (warm 0.094 s vs 0.107 s). Both
    // were accepted and silently ignored on the default route, so they belong here with the rest rather than in the log
    // as a surprise later (review, 12-13).
    if (!o.flash_attn.empty()) { why_not = "--flash-attn names the child's kernel path"; return false; }
    if (o.prefix_cache_mb >= 0) { why_not = "--prefix-cache-mb asks for the child's prefix cache"; return false; }
    return true;
#endif
}

// The in-process llama-serve surface (the vulkan, cuda and metal arms below) takes --model, --ngl, --ctx, --alias and
// --reasoning-budget and nothing else (`1bit llama-serve --help`). Everything the hrx/cpu llama-server arm forwards
// beyond that is named here, so the explicit arms REFUSE it and the `auto` switches keep the previous device instead
// of starting a child that silently drops a projector, a drafter or the slot count (review on #4995). Returns the
// first such flag as the operator spells it, or "" when the surface can serve the request as asked.
static std::string inproc_arm_unsupported(const Options& o) {
    if (!o.mmproj.empty()) return "--mmproj";
    if (!o.mtp.empty()) return "--mtp";
    if (!o.dflash.empty()) return "--dflash";
    if (o.parallel > 1) return "--parallel " + std::to_string(o.parallel);
    if (!o.role.empty()) return "--" + o.role;
    if (!o.ple.empty()) return "--ple";
    if (!o.ple_sidecar.empty()) return "--ple-sidecar";
    if (!o.loras.empty()) return "--lora";
    if (o.moe_slots != 0) return "--moe-slots";
    if (o.moe_prefetch != 0) return "--moe-prefetch";
    if (!o.moe_predict.empty()) return "--moe-predict";
    if (!o.moe_subst.empty()) return "--moe-subst";
    if (!o.flash_attn.empty()) return "--flash-attn";
    if (!o.ctk.empty()) return "--ctk";
    if (!o.ctv.empty()) return "--ctv";
    if (!o.recipes.empty()) return "--recipes";
    return "";
}

static void refuse_inproc_unsupported(const Options& o, const std::string& device) {
    const std::string bad = inproc_arm_unsupported(o);
    if (!bad.empty())
        throw std::runtime_error("--device " + device + " does not take " + bad + " yet: the in-process llama-serve "
                                 "surface serves --model, --ctx-size, --alias and --reasoning-budget only, and it "
                                 "would drop the rest silently. Serve it on --device cpu (or hrx), or drop " + bad);
}

std::string hybrid_provider(const Options& o) {
    if (!o.prefill_provider.empty()) return o.prefill_provider;
    const char* provider = std::getenv("ONEBIT_HYBRID_PREFILL");
    return provider ? provider : "";
}

Launch launch_for(const Options& o, const std::string& device, int child_port) {
    if (through_wanted(o, device)) return through_launch(o, device, child_port);
    if (const std::string why = own_mtp_not_drafted(o, device); !why.empty())
        std::fprintf(stderr, "1bit serve: %s carries its own MTP head; serving without drafting: %s\n",
                     o.model.c_str(), why.c_str());
    std::string why_not;
#if defined(ONEBIT_LLAMA_EMBED)
    // engine#3848 PR 0: the fork's own llama-server runs in this process on the loopback port; build the
    // real child command line below and mark the launch embedded at the end. The child-only feature
    // reasons still select the child (each feature PR removes its own reason on top of this base).
    const bool want_embed = inproc_route_possible(o, device, why_not);
#else
    if (inproc_route_possible(o, device, why_not)) {
        // The default route for a GGUF: this process, no child. argv is a description for --print-backend and for the
        // one line serve logs, not something to exec (Launch::inproc).
        Launch l;
        // The device stays what the route chose: `llama` in serve_child keys off this string to decide which routes this
        // device implements, and "cpu in-process" made every sibling route fall to the blanket "not available on --device"
        // 501 instead of the one that names the flag (measured 12-13). The in-process fact is `l.inproc`, and the start-up
        // line says it in words.
        l.device = device;
        l.port = child_port;
        l.inproc = true;
        l.argv = {"1bit", "in-process", o.model};
        return l;
    }
#endif
    // The modes and the flags that NAME the child are not fall-backs: --print-backend exists to print the child's plan,
    // --llama-server names the binary, and --llama-child asked for it -- so none of them adds a line to stderr (the
    // template-pin row counts lines on that path -- CI, 12-13). A feature forced onto the child is a fall-back, and says so.
    const bool asked_for_child = o.llama_child || o.print_backend || o.print_backend_env || !o.llama_server.empty();
    if (!asked_for_child && !why_not.empty() && (device == "hrx" || device == "cpu"))
        std::fprintf(stderr, "1bit serve: %s on the llama-server child: %s\n", o.model.c_str(), why_not.c_str());
    Launch l;
    l.device = device;
    l.port = child_port;
    std::vector<std::string>& argv = l.argv;
    std::vector<std::string>& env = l.env;
    std::vector<std::string>& env_override = l.env_override;  // owned values that must beat what the caller inherited
    std::string& set_model = l.set_model;
    if (o.ssd_streaming_removed) throw std::runtime_error("--ssd-streaming was removed with --device ds4 (2026-11-02)");
    if (o.npu_streams != 1 && device != "npu") throw std::runtime_error("--npu-streams works with --device npu");
    // engine#3852 review: only the hrx and cpu routes spawn llama-server, the one child that takes --ple.
    // Saying so here (rather than only in the launch arm below) means the npu and hybrid routes refuse by name
    // instead of dropping the flag on the floor.
    if (!o.ple.empty() && device != "hrx" && device != "cpu")
        throw std::runtime_error("--ple/--shard: only the hrx and cpu routes load llama-server; " + device +
                                 " takes its model from its own pack, so name the table inside the pack instead");
    // engine#3969: an adapter is llama.cpp's, and only the hrx and cpu routes load llama-server.
    if (!o.loras.empty() && device != "hrx" && device != "cpu")
        throw std::runtime_error("--lora: only the hrx and cpu routes load llama-server; " + device +
                                 " takes its weights from its own pack, which cannot carry a llama.cpp adapter");
    if (o.npu_streams < 1 || o.npu_streams > 16)  // 16 = the device's hwctx limit (app/npu_device_lock.h)
        throw std::runtime_error("--npu-streams takes 1..16 (the device's hwctx limit), not " + std::to_string(o.npu_streams));
    if (device == "hybrid") {
        // Hybrid (docs/hybrid.md, app/serve_hybrid.h): llama-server decodes on HRX (the CPU in a build
        // without HRX, so the path runs anywhere), from a KV cache an external prefill provider computed
        // and serve restored into its one slot. The handoff is a sequence-state file in --slot-save-path.
        // Nothing else is handed over: no drafter, no images, no second slot.
        if (!o.mtp.empty() || !o.dflash.empty() || !o.mmproj.empty() || !o.ple_sidecar.empty() || o.parallel > 1 || !o.role.empty() || o.moe_slots != 0 || !o.loras.empty())
            throw std::runtime_error("--device hybrid takes no --mtp, --dflash, --mmproj, --ple-sidecar, --lora, --moe-slots, --parallel > 1 or a role: "
                                     "one slot, decoding from the provider's KV (docs/hybrid.md)");
#if defined(_WIN32)
        throw std::runtime_error("--device hybrid is a Linux route");
#else
        Options one = o;
        // hybrid is a CHILD route by construction: the slot directory and --slot-save-path below are llama-server flags,
        // and the KV handoff is a child's slot file. Without this the in-process default hands back a Launch with no child
        // to save into (review, 12-13).
        one.llama_child = true;
        one.parallel = 1;
        one.ple.clear();     // refused above for the hybrid device; never forwarded through the recursion
        one.no_mtp = true;   // the slot's KV comes from the provider; the GGUF's own MTP head would draft over it unverified
        Launch l = launch_for(one, auto_gguf_device(o), child_port);
        // HRX selects the allocation class on its first buffer. Offer exportable memory only to
        // a shared-KV hybrid decoder. As in hybrid::Prefill, even "0" opts in. An operator's HRX setting wins.
        if (const char* share = std::getenv("ONEBIT_KV_SHARE");
            l.device == "hrx" && share && *share && !hybrid_provider(o).empty())
            l.env.emplace_back("GGML_HRX_EXPORTABLE=1");
        char dir[] = "/tmp/1bit-hybrid-XXXXXX";
        if (!::mkdtemp(dir)) throw std::runtime_error(std::string("--device hybrid: cannot make a slot directory: ") + std::strerror(errno));
        l.slot_dir = dir;
        l.argv.insert(l.argv.end(), {"--slot-save-path", l.slot_dir});
        l.device = "hybrid";
        l.hybrid = true;
        return l;
#endif
    }
    if (device == "vulkan") {
        refuse_inproc_unsupported(o, device);
        // P3 route 3 (owner ruling 12-15 on RFC #213): the one binary serves a GGUF on Vulkan through ITS OWN
        // in-process surface, not through llama-server. That is not a shortcut -- it is the only arrangement that
        // can work: ggml resolves backend modules from the EXECUTABLE's directory, so `libggml-vulkan.so` beside
        // `1bit` is a module `1bit` opens and an external /opt/1bit-llama/llama-server cannot (it would need its own
        // copy beside itself, which is a second packaging problem and not the one-binary design).
        //
        // --ngl controls layer count. With both modules installed, automatic placement can
        // choose HRX even after Vulkan registered. Pin the first visible Vulkan device.
        //
        // It returns early on purpose: llama-serve is not llama-server, and passing it llama-server's flags (-np,
        // -ctk, -ot, recipe settings) would be refused by its own parser at startup. Anything the operator asked for
        // that this surface cannot honour should be a refusal here, not a child that dies with a usage line.
        std::string self;
#if defined(__linux__) || defined(_WIN32)
        // engine#3883 Windows step 1: GetModuleFileNameW there; Child starts it (CreateProcessA, UTF-8 by the manifest)
        self = onebit_self_executable_path().string();
        if (self.empty()) throw std::runtime_error("--device vulkan: cannot find this binary (/proc/self/exe, GetModuleFileNameW)");
#else
        throw std::runtime_error("--device vulkan: the in-process Vulkan route runs on Linux and Windows (it starts this binary)");
#endif
        // The flags this surface actually takes, and the same ngl the measurement used.
        //
        // engine#4980 follow-up: --ctx is the same default-context rule as every other route (admit::default_ctx),
        // not a literal 4096. An explicit --ctx-size wins; otherwise pass the cap chosen against this machine's GPU
        // pool, or the model's own context bounded by kDefaultCtxCeiling where no amdgpu GTT pool exists to price.
        // This keeps the OOM guard from #4373 -- a huge advertised context is capped, never passed raw as --ctx 0.
        const admit::GpuArmCtx arm_ctx = admit::llama_serve_gpu_arm_ctx(o.ctx_size, o.model, device, gpu_arm_memory(device));
        if (arm_ctx.no_pool)
            std::fprintf(stderr, "1bit serve: memory: no GPU memory reading for %s; serving ctx %lld by default "
                                 "(model's own ctx %lld; pass --ctx-size N to choose)\n",
                         device.c_str(), arm_ctx.ctx, arm_ctx.model_ctx);
        else if (arm_ctx.choice.ctx > 0)
            std::fprintf(stderr, "1bit serve: memory: %s", admit::default_ctx_notice(arm_ctx.choice).c_str());
        argv = {self, "llama-serve", "--model", o.model, "--host", "127.0.0.1", "--port", std::to_string(child_port),
                "--device", "Vulkan0", "--ngl", "999", "--ctx", std::to_string(arm_ctx.ctx)};
        if (!o.alias.empty()) argv.insert(argv.end(), {"--alias", o.alias});
        if (o.reasoning_budget >= 0)
            argv.insert(argv.end(), {"--reasoning-budget", std::to_string(o.reasoning_budget)});
        l.ready_path = "/health";
        return l;
    }
    if (device == "cuda") {
        refuse_inproc_unsupported(o, device);
        // P4 route 4 (engine#3883), the same arrangement as Vulkan and for the same reason: ggml resolves backend
        // modules from the EXECUTABLE's directory, so `libggml-cuda.so` beside `1bit` is a module `1bit` opens and
        // an external llama-server cannot. `refuse_removed_device` has already proved a CUDA device registered, so
        // this branch only names the argv; a box with no NVIDIA device never reaches it.
        std::string self;
#if defined(__linux__) || defined(_WIN32)
        // engine#3883 Windows step 1: GetModuleFileNameW there; Child starts it (CreateProcessA, UTF-8 by the manifest)
        self = onebit_self_executable_path().string();
        if (self.empty()) throw std::runtime_error("--device cuda: cannot find this binary (/proc/self/exe, GetModuleFileNameW)");
#else
        throw std::runtime_error("--device cuda: the in-process CUDA route runs on Linux and Windows (it starts this binary)");
#endif
        // Same default-context rule as the Vulkan arm above (engine#4980 follow-up): explicit --ctx-size wins;
        // otherwise admit::default_ctx's cap, or the model's own bounded context where default_ctx cannot price the pool.
        const admit::GpuArmCtx arm_ctx = admit::llama_serve_gpu_arm_ctx(o.ctx_size, o.model, device, gpu_arm_memory(device));
        if (arm_ctx.no_pool)
            std::fprintf(stderr, "1bit serve: memory: no GPU memory reading for %s; serving ctx %lld by default "
                                 "(model's own ctx %lld; pass --ctx-size N to choose)\n",
                         device.c_str(), arm_ctx.ctx, arm_ctx.model_ctx);
        else if (arm_ctx.choice.ctx > 0)
            std::fprintf(stderr, "1bit serve: memory: %s", admit::default_ctx_notice(arm_ctx.choice).c_str());
        argv = {self, "llama-serve", "--model", o.model, "--host", "127.0.0.1", "--port", std::to_string(child_port),
                "--ngl", "999", "--ctx", std::to_string(arm_ctx.ctx)};
        if (!o.alias.empty()) argv.insert(argv.end(), {"--alias", o.alias});
        if (o.reasoning_budget >= 0)
            argv.insert(argv.end(), {"--reasoning-budget", std::to_string(o.reasoning_budget)});
        l.ready_path = "/health";
        return l;
    }
    if (device == "metal") {
        refuse_inproc_unsupported(o, device);
        // P5 route 5 (engine#3883), the Vulkan/CUDA arrangement on macOS: ggml resolves backend modules from the
        // EXECUTABLE's directory, so `libggml-metal.so` beside `1bit` (ggml's DL modules keep the .so name on
        // macOS) is a module this binary opens and an external llama-server cannot. macOS has no /proc, so the
        // binary is found through _NSGetExecutablePath (onebit_self_executable_path, the same helper the module
        // check uses). `refuse_removed_device` has already proved a Metal device registered.
        //
        // Measured before it was written (12-29, Apple M4, Qwen3-0.6B Q8_0): `1bit llama-serve --ngl 999` loads the
        // module and answers the known-answer suite 9/9, so this arm starts the code that produced the route's row.
        std::string self;
#if defined(__APPLE__)
        self = onebit_self_executable_path().string();
        if (self.empty()) throw std::runtime_error("--device metal: cannot find this binary (_NSGetExecutablePath)");
#else
        throw std::runtime_error("--device metal: the in-process Metal route is a macOS route (it starts this binary)");
#endif
        // Same default-context rule as the Vulkan and CUDA arms (#4994): explicit --ctx-size wins; otherwise
        // admit::default_ctx's cap against the Metal device's memory, or the model's own bounded context.
        const admit::GpuArmCtx arm_ctx = admit::llama_serve_gpu_arm_ctx(o.ctx_size, o.model, device, gpu_arm_memory(device));
        if (arm_ctx.no_pool)
            std::fprintf(stderr, "1bit serve: memory: no GPU memory reading for %s; serving ctx %lld by default "
                                 "(model's own ctx %lld; pass --ctx-size N to choose)\n",
                         device.c_str(), arm_ctx.ctx, arm_ctx.model_ctx);
        else if (arm_ctx.choice.ctx > 0)
            std::fprintf(stderr, "1bit serve: memory: %s", admit::default_ctx_notice(arm_ctx.choice).c_str());
        argv = {self, "llama-serve", "--model", o.model, "--host", "127.0.0.1", "--port", std::to_string(child_port),
                "--ngl", "999", "--ctx", std::to_string(arm_ctx.ctx)};
        if (!o.alias.empty()) argv.insert(argv.end(), {"--alias", o.alias});
        if (o.reasoning_budget >= 0)
            argv.insert(argv.end(), {"--reasoning-budget", std::to_string(o.reasoning_budget)});
        l.ready_path = "/health";
        return l;
    }
#if defined(_WIN32)
    // engine#3883 Windows step 1: Windows ships no llama-server (the Windows drop is 1bit.exe and its ggml DLLs), so a
    // CPU child -- the plan --print-backend hands Lemonade's onebit backend -- is this binary's own llama-serve surface
    // with no GPU layers, the same arrangement as the vulkan/cuda arms above. A llama-server the operator named
    // (--llama-server, ONEBIT_LLAMA_SERVER, ONEBIT_HRX_LLAMA_SERVER) still wins.
    if (device == "cpu" && o.llama_server.empty() && !std::getenv("ONEBIT_LLAMA_SERVER") &&
        !std::getenv("ONEBIT_HRX_LLAMA_SERVER")) {
        if (const std::string bad = inproc_arm_unsupported(o); !bad.empty())
            throw std::runtime_error("--device cpu on Windows does not take " + bad + " yet: Windows has no llama-server, "
                                     "and the in-process llama-serve surface serves --model, --ctx-size, --alias and "
                                     "--reasoning-budget only (it would drop the rest silently). Drop " + bad +
                                     ", or name a llama-server with --llama-server");
        refuse_missing_arch(o.model);
        const std::string self = onebit_self_executable_path().string();
        if (self.empty()) throw std::runtime_error("--device cpu: cannot find this binary (GetModuleFileNameW)");
        // the GPU arms' default-context rule, priced against host memory: an explicit --ctx-size wins, otherwise the
        // model's own context bounded by kDefaultCtxCeiling (a huge advertised context is never passed raw)
        const admit::GpuArmCtx arm_ctx = admit::llama_serve_gpu_arm_ctx(o.ctx_size, o.model, device, sysinfo::memory());
        argv = {self, "llama-serve", "--model", o.model, "--host", "127.0.0.1", "--port", std::to_string(child_port),
                "--ngl", "0", "--ctx", std::to_string(arm_ctx.ctx)};
        if (!o.alias.empty()) argv.insert(argv.end(), {"--alias", o.alias});
        if (o.reasoning_budget >= 0)
            argv.insert(argv.end(), {"--reasoning-budget", std::to_string(o.reasoning_budget)});
        l.ready_path = "/health";
        return l;
    }
#endif
    if (device == "hrx" || device == "cpu") {
        // --device cpu: llama-server with no GPU layers (what --device auto falls back to where
        // HRX has no route for a request, and in a build without HRX)
        refuse_missing_arch(o.model);
        argv = {o.llama_server.empty() ? default_llama_server() : o.llama_server,
                "-m", o.model, "--host", "127.0.0.1", "--port", std::to_string(child_port)};
        argv.push_back("--metrics");   // its /metrics, appended to serve's own
        if (device == "cpu") argv.insert(argv.end(), {"-ngl", "0", "--jinja"});
        else argv.insert(argv.end(), {"--device", "HRX0", "-ngl", "99", "--jinja"});
        if (const auto* gt = glm_template_override_for(o.model)) {
            // after --jinja: llama-server accepts a custom Jinja template with --jinja in effect
            argv.push_back("--chat-template");
            argv.push_back(gt->text);
        }
        // The authors' prompt encoding where the GGUF's own template does not produce it (app/chat_template_override.h):
        // DeepSeek-V4's published GGUFs fail deepseek-ai's test vectors, our config/templates/deepseek4.jinja passes
        // them; Muse-Glimmer's two stale 30B row digests get the authors' 30B template but Muse-Glimmer-1.5-30B (same
        // arch, its own template) keeps its own. A template the user named for the child (LLAMA_ARG_CHAT_TEMPLATE[_FILE])
        // wins, so serve stays out.
        const auto model_arch = gguf_architecture(o.model);
        if (const auto* tpl = official_chat_template(model_arch);
            tpl && !user_sets_chat_template() &&
            official_template_replaces_embedded(tpl, gguf_chat_template_sha(o.model))) {
            argv.insert(argv.end(), {"--chat-template", tpl->text});
            if (!o.print_backend)  // the print modes stay quiet (the template-pin row counts their lines); argv shows it
                std::fprintf(stderr, "1bit serve: chat template: %s uses %s (sha256=%s, follows %s) in place of the GGUF's "
                                 "(docs/serve.md \"Chat template\")\n",
                         tpl->arch, tpl->source, tpl->sha256().c_str(), tpl->follows);
        }
        if (o.reasoning_budget >= 0)
            argv.insert(argv.end(), {"--reasoning-budget", std::to_string(o.reasoning_budget)});
        // engine#3590: an explicit --device cpu keeps the HRX runtime from starting (it opened /dev/kfd with nothing
        // offloaded). Only when asked for by name: auto's CPU fallback is unchanged. A value the caller set wins.
        if (device == "cpu" && o.device == "cpu") {
            env.push_back("GGML_HRX_DISABLE=1");
            // Zero GPU layers still permits llama.cpp to select a GPU for individual host ops.
            // Exclude all offload devices for this model, without masking other routes' devices.
            argv.insert(argv.end(), {"--device", "none", "--no-op-offload"});
            if (!o.mmproj.empty()) argv.push_back("--no-mmproj-offload");
        }
        // On LFM2, restoring a shared prefix can change a greedy CPU reply. Default only this
        // decoder to a full prefill. The operator and each request can still opt in to reuse.
        if (device == "cpu" && o.role.empty() && model_arch == "lfm2") {
            if (std::getenv("LLAMA_ARG_CACHE_PROMPT") == nullptr)
                argv.push_back("--no-cache-prompt");
            // Auto uses four slots in one KV pool. Interleaved requests can change reduction
            // order there. Give each slot its own native context and price all four in admission.
            // A caller-supplied context would be divided across slots, so leave it untouched.
            if (o.parallel == 0 && o.ctx_size == 0 && !std::getenv("LLAMA_ARG_N_PARALLEL") &&
                !std::getenv("LLAMA_ARG_CTX_SIZE") && !std::getenv("LLAMA_ARG_KV_UNIFIED") &&
                !std::getenv("LLAMA_ARG_KV_UNIFIED_PER_SLOT"))
                argv.insert(argv.end(), {"-np", "4"});
        }
        // The target and an external drafter inherit the same loader options.
        const auto fp4 = gguf_rocmfp4_use(o.model);
        const auto& draft_path = o.mtp.empty() ? o.dflash : o.mtp;
        const auto draft_fp4 = draft_path.empty() ? RocmFp4Use{} : gguf_rocmfp4_use(draft_path);
        // The pinned loader decides whether to disable mmap before opening shard two.
        // Without a writable destination a later-only F16 conversion aborts (engine#3849).
        const bool fp4_no_mmap = fp4.late_only || draft_fp4.late_only;
        for (const auto* use : {&fp4, &draft_fp4}) {
            if (!use->ok && (use->split || use->tensors100 || use->tensors101))
                throw std::runtime_error("incomplete GGUF tensor directory, cannot estimate memory");
        }
        if (fp4.present() || draft_fp4.present()) {
            argv.insert(argv.end(), {"--dequant-rocmfp4", "f16"});
            if (fp4_no_mmap) {
                argv.insert(argv.end(), {"--load-mode", "none"});
                std::fprintf(stderr, "1bit serve: ROCmFP4 begins in a later shard, using --load-mode none "
                                     "for writable F16 tensors\n");
            }
            auto report_fp4 = [&](const std::string& path, const RocmFp4Use& use, bool target) {
                if (!use.present()) return;
                const auto header = admit::read_gguf_header(path);
                bool mixed = false;
#if defined(ONEBIT_LLAMA_EMBED) && defined(__ELF__)
                const char* strict = std::getenv("GGML_HRX_STRICT");
                const bool strict_hrx = strict ? std::strcmp(strict, "1") == 0 : strict_for(placement_strict(o), device);
                const auto layers = header.get("block_count", 0);
                // This HRX launch names HRX0 alone and sets -ngl 99 (including the output layer).
                mixed = target && want_embed && device == "hrx" && strict_hrx && layers > 0 && layers < 99 &&
                        admit::env_nonempty("LLAMA_HRX_PACKED_EXPERTS") == "1" &&
                        llama_hrx_packed_experts_v1 && llama_hrx_packed_experts_v1();
#endif
                const auto budget = use.budget(mixed, device == "hrx" && header.arch == "gemma4");
                if (target) l.weight_extra = budget.extra();
                std::fprintf(stderr,
                             "1bit serve: warning: %s carries ROCmFP4 tensors (ggml type 100 x%llu, 101 x%llu), "
                             "budgeting %llu packed and %llu F16 (--dequant-rocmfp4 f16), "
                             "+%.2f GiB conversion and +%.2f GiB tied weights (engine#3851, docs/serve.md)\n",
                             path.c_str(), static_cast<unsigned long long>(use.tensors100),
                             static_cast<unsigned long long>(use.tensors101),
                             static_cast<unsigned long long>(budget.retained),
                             static_cast<unsigned long long>(budget.converted),
                             double(budget.expansion) / admit::kGiB, double(budget.tied) / admit::kGiB);
            };
            report_fp4(o.model, fp4, true);
            report_fp4(draft_path, draft_fp4, false);
            std::fprintf(stderr,
                         "1bit serve: warning: those types are below this engine's 95 %% same-top-1 bar: 87.4 %% (type "
                         "100) and 72.3 %% (type 101) of the Q8_0 top-1 tokens survive on qwen2.5-0.5b over 32,768 "
                         "wikitext-2 positions, mean KLD 0.059 / 0.218, PPL 16.02 / 18.93 against 15.27 (fork #581); a "
                         "Q4_0 or Q4_K_M file of the same model is the better choice\n");
        }
        if (o.ctx_size > 0) { argv.push_back("-c"); argv.push_back(std::to_string(o.ctx_size)); }
        if (!o.flash_attn.empty()) {
            argv.insert(argv.end(), {"-fa", o.flash_attn});
        } else if (device == "cpu" && o.role.empty() && model_arch == "qwen3" &&
                   o.ctk.empty() && o.ctv.empty() && !std::getenv("LLAMA_ARG_CACHE_TYPE_K") &&
                   !std::getenv("LLAMA_ARG_CACHE_TYPE_V") && !std::getenv("LLAMA_ARG_FLASH_ATTN") &&
                   gguf_int(o.model, "qwen3.embedding_length") == 1024 &&
                   gguf_int(o.model, "general.file_type") == 15) {
            // Qwen3 0.6B Q4_K_M on x86 CPU: the last prompt token takes a different
            // shape on a prefix hit. Standard attention kept the same greedy decision
            // with 20/21 tokens reused. Leave requested KV formats and FA policies alone.
            argv.insert(argv.end(), {"-fa", "off"});
        } else if (const std::string fa = default_flash_attn(model_arch, device); !fa.empty()) {
            // engine#3709 (#3804 review): llama-server's -fa auto resolves to ON for an architecture with no FA node,
            // which builds the worse graph; app/fa_default.h says which and why. A value the user gave wins (above).
#if defined(ONEBIT_LLAMA_EMBED)
            if (want_embed)
                std::fprintf(stderr, "1bit serve: -fa %s for %s in-process (llama's default resolves to %s here; "
                                     "engine#3709)\n", fa.c_str(), gguf_architecture(o.model).c_str(),
                             fa == "off" ? "on" : "off");
#endif
            argv.insert(argv.end(), {"-fa", fa});
        }
        if (o.moe_slots != 0) {
            // --moe-slots (docs/moe-streaming.md): the HRX source build's fork carries the routed-expert
            // streamer (fork #764/#767, ONEBIT_MOE_STREAMING_HRX) and reads ONEBIT_MOE_FILE / ONEBIT_MOE_SLOTS;
            // builds without it (non-HRX, binary drop) refuse instead of loading every expert.
#ifndef ONEBIT_MOE_STREAMING_HRX
            throw std::runtime_error("--moe-slots is not available in this build: expert streaming is built only in "
                                     "HRX source builds (ONEBIT_MOE_STREAMING_HRX, docs/moe-streaming.md); "
                                     "leave --moe-slots off");
#else
            if (device != "hrx") throw std::runtime_error("--moe-slots works with --device hrx");
            // routed experts stay in the file (memory-mapped, never read whole); N of them are cached in
            // GPU buffers and streamed in as the router asks (docs/moe-streaming.md)
            env.push_back("ONEBIT_MOE_FILE=" + std::filesystem::absolute(o.model).string());
            int slots = o.moe_slots;
            if (slots < 0) {
#ifdef ONEBIT_MOE
                slots = auto_moe_slots(o.model);
#else
                throw std::runtime_error("--moe-slots auto needs a Linux build (ONEBIT_MOE)");
#endif
            }
            env.push_back("ONEBIT_MOE_SLOTS=" + std::to_string(slots));
            // off unless asked: where the drive is the limit, wrong guesses cost more than right ones save
            env.push_back("ONEBIT_MOE_PREFETCH=" + std::to_string(o.moe_prefetch));
            // what the prefetch predicts with: the gate-ahead router (the streamer's old form,
            // wrong on hyper-connections) or the next layer's own block (docs/moe-streaming.md,
            // "Predicting the next layer's experts"). Untested on device: off by default.
            if (!o.moe_predict.empty()) env.push_back("ONEBIT_MOE_PREDICT=" + o.moe_predict);
            if (!o.moe_subst.empty()) env.push_back("ONEBIT_MOE_SUBST=" + o.moe_subst);
            // the experts stay file-backed: without these, llama.cpp copies every one into RAM
            // (a pinned host buffer, or a CPU repack), which is what streaming avoids
            // (per_layer_token_embd: Qwen3.8-Flash-Next's 26.8 GiB table, only ever row-gathered)
            argv.insert(argv.end(), {"-ot", "exps=CPU,per_layer_token_embd=CPU", "--no-host", "--no-repack"});
            // engine#1668: `-lm none` is +17.5 % prefill at -1.6 % decode for ~604 MiB more GTT (docs/bench.md),
            // and prefill is what a served model pays for TTFT -- but this site hard-coded `--load-mode mmap`,
            // and an explicit flag beats the child's own LLAMA_ARG_LOAD_MODE, so the measured lever could not be
            // selected in a server at all. Default unchanged (mmap when the operator has not asked for something
            // else); setting LLAMA_ARG_LOAD_MODE=none in the environment now reaches the child, with the GTT cost
            // that implies documented beside the measurement.
            if (!fp4_no_mmap && std::getenv("LLAMA_ARG_LOAD_MODE") == nullptr) {
                argv.insert(argv.end(), {"--load-mode", "mmap"});
            }
#endif
        }
        if (device == "hrx") {
            // env_override for the same reason as the module below: `pick_hrx_libhsa` takes --hrx-libhsa FIRST and the
            // environment second (app/hrx_runtime.h), so serve has already decided -- and a stale inherited value that
            // won the merge would make the log's "HSA runtime <path>" line name one file while the child opened another
            // (review, 12-13: the same bug as GGML_BACKEND_PATH, two lines up).
            const std::string hsa = hrx_libhsa(o.hrx_libhsa);
            if (!hsa.empty()) env_override.push_back("IREE_HAL_AMDGPU_LIBHSA_PATH=" + hsa);
            // env_override, not env: merge_env() keeps the INHERITED value when the key is already present, so an empty
            // or stale GGML_BACKEND_PATH= in the caller's environment would silently win over the module beside the
            // server (measured 12-13: the child came back "invalid device: HRX0" with the file right there).
            for (const auto& e : hrx_backend_module_env(o.llama_server.empty() ? default_llama_server() : o.llama_server))
                env_override.push_back(e);
            announce_hrx_runtime(o);
            announce_cwsr_env(o);
            // The CWSR trio deliberately stays on `env` (inherited value wins): app/hrx_cwsr.h:29-36 documents the rule
            // as "a variable the user set still wins, as for every serve variable", and decide_cwsr_placement() has
            // already consulted this environment before emitting anything -- so the entry it produces is the one the
            // user did not set, and letting the inherited value win is the documented behaviour rather than an accident
            // that merely looks like the two lines above it (review, 12-13).
            for (const auto& e : hrx_cwsr_env(o)) env.push_back(e);  // engine#315 (app/hrx_cwsr.h)
            // engine #390 (docs/serve.md, "Off-HRX placement"): the backend's placement observer
            // prints one line per graph when GGML_HRX_REPORT is set, and refuses the graph with
            // GGML_HRX_STRICT. Both are off in the backend by default; serve turns strict on for
            // every HRX load unless --no-strict-device (app/hrx_strict.h), and a value the user sets
            // in the environment wins (Child keeps it; --print-backend leaves it out of env).
            // GGML_HRX_REPORT=2 = every graph: the warmup graph alone is not the model (census
            // 2026-10-20, finding 1: LFM2 --parallel 4 and ZAYA1-8B kept 20 and 3 nodes on the CPU in
            // prompt and multi-sequence graphs while the warmup report said all on HRX).
            // engine#3848 MoE streaming row: --moe-slots's streamer control ops are CPU CUSTOM/GET_ROWS
            // nodes, so placement_strict() turns the default strict off for the opt-in route.
            const StrictDevice strict = placement_strict(o);
            if (o.moe_slots != 0 && strict != o.strict)
                std::fprintf(stderr, "1bit serve: --moe-slots: streamer pin/prefetch control nodes run on the CPU; "
                                     "HRX strict placement is off for this opt-in route (pass --strict-device to "
                                     "require every node on HRX)\n");
            for (const auto& e : hrx_placement_env(strict, o.placement_report)) env.push_back(e);
            // llama-server drops the library's INFO lines below verbosity 4 (common/log.cpp maps
            // GGML_LOG_LEVEL_INFO to its trace level), so the report reaches serve only when a flag
            // reads it; the default strict abort is an error line and needs no verbosity
            if (hrx_placement_verbose(strict, o.placement_report)) argv.insert(argv.end(), {"-lv", "4"});
        }
        // tools/ternary_to_q4_0.py stamped it: HRX0 reads its decode projections at 2.125 bits per weight
        // instead of 4.5 (llama.cpp #54; the upload checks every block and refuses a non-ternary one).
        // A GGML_HRX_TERNARY_Q4_0 the user sets wins.
        // The Q4_0 copy stays resident for prompt batches, so the packed copy is extra GPU memory: about 30% of
        // the file (+4.0 GiB for Bonsai-2-27B, measured; only the decode kernels' projections are packed).
        if (device == "hrx" && ternary_q4_0(o.model) && !std::getenv("GGML_HRX_TERNARY_Q4_0")) {
            env.push_back("GGML_HRX_TERNARY_Q4_0=1");
            std::fprintf(stderr, "1bit serve: ternary Q4_0 file: HRX0 decodes from a 2-bit copy of its weights, "
                                 "about 30%% of the file size in extra GPU memory (GGML_HRX_TERNARY_Q4_0=0 turns it off)\n");
        }
        // HRX0 decodes through flash_attention_decode_split since its q8 pack race was fixed
        // (llama.cpp 00adc2b, #123/#140); it is faster once there is context. A
        // GGML_HRX_DISABLE_DISPATCH the user sets wins, and ONEBIT_HRX_DECODE_SPLIT=0 turns it off.
        const char* keep_split = std::getenv("ONEBIT_HRX_DECODE_SPLIT");
        if (device == "hrx" && keep_split && std::string(keep_split) == "0")
            env.push_back("GGML_HRX_DISABLE_DISPATCH=decode_split");
        // engine#3125: Qwen3.5 / Qwen3.8 (gated delta net) used to be clamped to one slot here unless `--parallel` was
        // given, on the recorded reason that a second concurrent request failed (HTTP 500) at the multi-sequence
        // softplus / GATED_DELTA_NET. Measured 2026-11-21 through this gate on Qwen3.8-27B (arch `qwen35`), two
        // simultaneous requests with distinct expected words, `--device hrx --no-strict-device`:
        //   `--parallel 4` -> `n_slots = 4, kv_unified = true`, both 200, each its own answer, no cross-talk, 1.1 s each
        //   `--parallel 2` -> the same at 2 slots
        //   one slot (the old clamp) -> the second request took 2.0 s against the first's 1.1 s, i.e. queueing
        // and the matcher side agrees and always did: `kMaximumSequences = 8`
        // (`dispatch_registration/llm/dispatch-gated-delta-net.cpp:53`), with the 2- and 3-sequence ops rows passing.
        //
        // So the unasked case CHOOSES several slots rather than merely dropping the clamp: an unpassed `-np` is one
        // slot (`common/common.h:477`), which would have left #3125's symptom -- a second request queued -- exactly as
        // it was while still turning a fused dispatch off. 4 is llama-server's own auto value
        // (`tools/server/server.cpp:128-131`, `n_parallel < 0`), and `-np 4 -kvu` with `qwen.attention` off is the
        // configuration measured above, so the default path is the measured path.
        if (device == "hrx" && o.parallel == 0 && delta_net_arch(gguf_architecture(o.model))) {
            argv.insert(argv.end(), {"-np", "4"});
            apply_shared_kv(argv, env);
        }
    } else {
        refuse_removed_device(device);
        if (device == "npu") throw std::runtime_error(npu_gguf_refusal(o.model));
        throw std::runtime_error("--device " + device + " cannot run a .gguf (hrx or cpu)");
    }
    if (o.parallel == 1) {
        // one slot, asked for explicitly: llama-server's own default is several (auto resolves to 4 + unified KV).
        argv.insert(argv.end(), {"-np", "1"});
    }
    // engine#679: the KV cache type, independent of the slot count (see Options::ctk: passed through, never defaulted).
    // ... and on hrx it is a foot-gun rather than a lever, because both HRX flash-attention matchers require f16 K/V
    // (dispatch-flash-attention.cpp:247 and :332) and no registration accepts a quantised K or V. A quantised cache
    // therefore does not read less -- it makes the matchers DECLINE and attention runs on the CPU. Warn once, in the
    // same voice as the other placement warnings, rather than let a "smaller KV" flag turn into a large slowdown with
    // no reason printed. Not refused: the cpu route serves quantised caches legitimately, and a future HRX K/V-quant
    // matcher should not need this warning edited to become reachable.
    if (device == "hrx" && ((!o.ctk.empty() && o.ctk != "f16") || (!o.ctv.empty() && o.ctv != "f16"))) {
        std::fprintf(stderr,
                     "1bit serve: --ctk %s / --ctv %s on --device hrx: the HRX flash-attention matchers take f16 K/V "
                     "only, so attention will run on the CPU (slower, not faster)\n",
                     o.ctk.empty() ? "f16" : o.ctk.c_str(), o.ctv.empty() ? "f16" : o.ctv.c_str());
    }
    if (!o.ctk.empty()) { argv.push_back("-ctk"); argv.push_back(o.ctk); }
    if (!o.ctv.empty()) { argv.push_back("-ctv"); argv.push_back(o.ctv); }
    if (o.parallel > 1) {
        // continuous batching: N requests decode together, one read of the weights per step
        // for all of them; llama-server splits --ctx-size across the slots
        argv.insert(argv.end(), {"-np", std::to_string(o.parallel)});
        // G9: multi-sequence gated delta net - the HRX matchers hold kMaximumSequences 8 now, so these architectures
        // take --parallel like every other llama.cpp model
        if (device == "hrx") apply_shared_kv(argv, env);
    }
    if (!o.mtp.empty() && !o.dflash.empty()) throw std::runtime_error("--mtp and --dflash are two drafters; pick one");
    const bool own_mtp = own_mtp_head(o, device);
    if (own_mtp)
        std::fprintf(stderr, "1bit serve: %s carries its own MTP head: drafting with it (--spec-type draft-mtp; "
                             "--no-mtp or ONEBIT_NO_MTP=1 turns it off)\n", o.model.c_str());
    if (!o.mtp.empty() || !o.dflash.empty() || own_mtp) {
        // the MTP head (--mtp) or a DFlash block-diffusion draft model (--dflash) drafts tokens
        // on the same device; the model checks them in one batch
        l.mtp = true;
        if (!o.mtp.empty()) argv.insert(argv.end(), {"--spec-type", "draft-mtp", "-md", o.mtp, "-ngld", "99"});
        else if (own_mtp) argv.insert(argv.end(), {"--spec-type", "draft-mtp"});  // the head is in -m (own_mtp_head)
        else argv.insert(argv.end(), {"--spec-type", "draft-dflash", "-md", o.dflash, "-ngld", "99"});
        if (o.mtp_max > 0) { argv.push_back("--spec-draft-n-max"); argv.push_back(std::to_string(o.mtp_max)); }        // DFlash drafts a whole block per step and only pays with full blocks; llama-server's
        // default draft length is 3. The longest draft is the drafter's block minus its anchor
        // token, and the draft length also sets how many recurrent states a hybrid model keeps
        // for rollback: asking for 16 against DFlash2's block of 8 made every prompt write 16
        // snapshots (Qwen3.8-27B-H32, 1,838-token prompt: 452-457 tok/s against 456-464).
        else if (!o.dflash.empty()) {
            const long long block = gguf_int(o.dflash, gguf_architecture(o.dflash) + ".block_size");
            argv.insert(argv.end(), {"--spec-draft-n-max", block > 1 ? std::to_string(block - 1) : "16"});
        }
        // without --mtp-p-min, recipe dflash-p-min-0 keeps DFlash blocks whole (config/recipes.json)
        if (!o.mtp_p_min.empty()) { argv.push_back("--spec-draft-p-min"); argv.push_back(o.mtp_p_min); }
    }
    if (!o.mmproj.empty()) {
        // an image is decoded as one ubatch: models that attend to it bidirectionally (ZAYA1-VL,
        // Gemma 3) need all of it in one, and Qwen2.5-VL towers cap an image at 4096 tokens
        argv.insert(argv.end(), {"--mmproj", o.mmproj, "-b", "4096", "-ub", "4096"});
        // engine#4975, #5047, #5025: these processors require 65536 pixels, but their original
        // projectors omit the floor. With 16px patches and 2x2 merging that is 64 tokens.
        // Keep caller limits and newer projector metadata authoritative.
        const auto projector_name = gguf_string_meta(o.mmproj, "general.name");
        const bool same_name =
            (projector_name == "DT-OCR-1.0" ||
             projector_name == "Uni-Merge-Qwen3.5-0.8B-DomainMix-24in1" ||
             projector_name == "Uni-Merge-Qwen3.5-0.8B-DomainMix-32in1") &&
            gguf_string_meta(o.model, "general.name") == projector_name;
        // The 27B publisher uses a generic projector name. Check its merger and output width too.
        const bool merge_27b =
            projector_name == "Champ_Dl" &&
            gguf_string_meta(o.model, "general.name") == "Uni-Merge-Qwen3.8-27B-General-10in1" &&
            gguf_string_meta(o.mmproj, "clip.projector_type") == "qwen3vl_merger" &&
            gguf_int(o.mmproj, "clip.vision.projection_dim") == 5120;
        if (!std::getenv("LLAMA_ARG_IMAGE_MIN_TOKENS") && !std::getenv("LLAMA_ARG_IMAGE_MAX_TOKENS") &&
            (same_name || merge_27b) && gguf_architecture(o.model) == "qwen35" &&
            gguf_architecture(o.mmproj) == "clip" && gguf_string_meta(o.mmproj, "general.type") == "mmproj" &&
            gguf_int(o.mmproj, "clip.vision.patch_size") == 16 &&
            gguf_int(o.mmproj, "clip.vision.spatial_merge_size") == 2 &&
            gguf_int(o.mmproj, "clip.vision.image_min_pixels") < 0 &&
            gguf_int(o.mmproj, "clip.vision.image_max_pixels") < 0)
            argv.insert(argv.end(), {"--image-min-tokens", "64"});
    }
    if (!o.loras.empty()) {
        // engine#3969: the adapter is checked against THIS base before the child spawns, so a wrong adapter is named
        // ("LoRA tensor '...' does not exist in base model") instead of surfacing as "backend did not become ready".
        check_lora_adapters(o);
        const std::vector<std::string> la = lora_argv(o);
        argv.insert(argv.end(), la.begin(), la.end());
    }
    if (o.device == "hrx" || o.device == "cpu" || o.device == "auto") {
        // engine#3852: -m carries the weights, --ple the table beside them (app/ple_shards.h): what the
        // caller named, or one sibling the model's own metadata says it needs, and a refusal -- never a
        // guess -- when two candidates cannot be told apart. The npu/hybrid refusal is up in launch_for,
        // before any arm runs: this arm is only entered for hrx, cpu and auto.
        const PleShardPlan ple = ple_plan(o.model, o.ple, fs::path(o.model).parent_path().string(),
                                          gguf_needs_ple_table(o.model));
        if (!ple.note.empty()) std::fprintf(stderr, "1bit serve: %s\n", ple.note.c_str());
        const std::vector<std::string> tail = ple.argv();
        argv.insert(argv.end(), tail.begin(), tail.end());
        // engine#3852/#3847: the Q4 PLE split measured below the 95 % same-top-1 bar; say so on load.
        if (!tail.empty()) {
            std::string csv;
            for (const auto& p : ple.attach) csv += (csv.empty() ? "" : ",") + p;
            std::fprintf(stderr,
                         "1bit serve: warning: %s carries its PLE (engram) table in a separate GGUF (--ple %s): "
                         "this family is below this engine's 95 %% same-top-1 bar: 90.662 %% against F32 "
                         "(engine#3852, engine#3847, docs/serve.md)\n",
                         o.model.c_str(), csv.c_str());
        }
    }
    if (!o.ple_sidecar.empty()) {
        // engine#3853: the PLE table is outside the GGUF; llama-server pages it and checks each page
        argv.insert(argv.end(), {"--ple-sidecar", o.ple_sidecar});
        // engine#3853/#3847: the CIRU IU4 row measured below the 95 % same-top-1 bar; say so on load.
        std::fprintf(stderr,
                     "1bit serve: warning: %s is a CIRU IU4 model (C1 tensor types, CIRUPLE1 paged sidecar): "
                     "below this engine's 95 %% same-top-1 bar: 88 %% (engine#3853, engine#3847, docs/serve.md)\n",
                     o.model.c_str());
    }
    if (std::filesystem::path(o.model).extension() == ".gguf") {
        // engine#4170/#3847 (owner 12-24: accepted with warning): tools/hgn_to_gguf.py writes the container's tag as
        // halogen.source.tag; a model converted from a halogen .hgn container measured below the bar, so say so.
        const std::string hgn_tag = gguf_string_meta(o.model, "halogen.source.tag");
        if (!hgn_tag.empty())
            std::fprintf(stderr,
                         "1bit serve: warning: %s was converted from a halogen .hgn container (%s): below this "
                         "engine's 95 %% same-top-1 bar: 88.0-89.9 %% against the same base model's GGUF "
                         "(engine#4170, engine#3847, docs/serve.md)\n",
                         o.model.c_str(), hgn_tag.c_str());
    }
    if ((device == "hrx" || device == "cpu") && !o.no_recipes &&
        std::filesystem::path(o.model).extension() == ".gguf") {
        // tuned settings for this model and route (config/recipes.json, docs/recipes.md); what
        // serve set above wins over a recipe
        Recipes recipes;
        std::string text = default_recipes_json(), err;
        if (!o.recipes.empty()) {
            std::ifstream in(o.recipes, std::ios::binary);
            if (!in) throw std::runtime_error("--recipes: cannot read " + o.recipes);
            text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        if (!recipes.parse(text, err))
            throw std::runtime_error((o.recipes.empty() ? std::string("built-in recipes") : o.recipes) + ": " + err);
        RecipeFacts facts;
        facts.device = device;
        facts.architecture = gguf_architecture(o.model);
        facts.moe = gguf_int(o.model, facts.architecture + ".expert_count") > 0;
        facts.drafter = !o.dflash.empty() ? "dflash" : (!o.mtp.empty() || own_mtp) ? "mtp" : "none";
        // the quantisation is a value, not a key: a recipe that names file types pays for this read (the header only)
        if (recipes.needs_file_type()) facts.file_type = gguf_int(o.model, "general.file_type");
        if (recipes.needs_gguf_keys()) {
            // only recipes that match on the file's metadata keys pay for this read (the header alone)
            for (const auto& rec : recipes.list)
                for (const auto& key : rec.gguf_keys)
                    if (std::find(facts.gguf_keys.begin(), facts.gguf_keys.end(), key) == facts.gguf_keys.end() &&
                        gguf_has_keys(o.model, {key}))
                        facts.gguf_keys.push_back(key);
        }
        const size_t recipe_argv_before = argv.size();
        for (const auto& line : recipes.apply(facts, argv, env))
            std::fprintf(stderr, "1bit serve: recipe %s\n", line.c_str());
        for (size_t i = recipe_argv_before; i < argv.size(); ++i)
            if (argv[i] == "-ub" || argv[i] == "--ubatch-size") l.recipe_ubatch = true;
    }
    // Llama 4's end-of-message token is spelled <|eom|> (official id 200007), which llama.cpp's EOG
    // auto-detect misses (app/gguf_meta.h): when the GGUF vocabulary carries it, give the llama-server
    // route (embedded or child) the same eom metadata override the in-process loader sets, so both
    // stop there.
    const std::vector<std::string> eom_args = gguf_llama4_eom_override_args(o.model);
    argv.insert(argv.end(), eom_args.begin(), eom_args.end());
#if defined(ONEBIT_LLAMA_EMBED)
    if (want_embed) {
        l.embed = true;
        l.inproc = false;
    }
#endif
    return l;
}

// engine#4644: ONE default-context rule for both HRX routes (child and in-process). The child's argv already
// names its device; the in-process arm's argv is a description only ("1bit in-process <model>"), so it is
// priced from the equivalent child command line (with the -fa it will load with) and the device is passed
// explicitly to default_ctx instead of sniffed from argv. --ctx-size still wins (default_ctx returns 0 then)
// and a CPU launch is never capped. The chosen context is appended to a child's argv or kept on the Launch
// for the in-process load; the same "serving ctx N by default" line is printed for both.
static admit::CtxChoice hrx_apply_default_ctx(Launch& l, const Options& o, const sysinfo::Memory& box_memory, bool report) {
    std::vector<std::string> priced = l.argv;
    if (l.inproc) {
        priced = {"llama-server", "-m", o.model, "-ngl", "999", "--device", "HRX0"};
        const std::string fa = default_flash_attn(gguf_architecture(o.model), "hrx");
        if (!fa.empty()) { priced.push_back("-fa"); priced.push_back(fa); }
        // --ctx-size always wins: name it so default_ctx leaves the command line alone (it returns 0 on -c)
        if (o.ctx_size > 0) { priced.push_back("-c"); priced.push_back(std::to_string(o.ctx_size)); }
    }
    const admit::CtxChoice c = admit::default_ctx(priced, box_memory, admit::kDefaultCtxFloor, /*device_is_hrx=*/true, l.weight_extra);
    if (c.ctx > 0) {
        if (l.inproc) l.ctx = c.ctx;
        else { l.argv.push_back("-c"); l.argv.push_back(std::to_string(c.ctx)); }
        if (report) std::fprintf(stderr, "1bit serve: memory: %s", admit::default_ctx_notice(c).c_str());
    }
    return c;
}

// ---------------------------------------------------------------------------------------------------
// The Loom GPU route (app/loom_route.h, docs/loom-route.md). A .gguf served on the GPU whose entry in the route
// table matches is served by loom-serve with the entry's card; anything else takes the llama.cpp route above,
// unchanged. A model whose file size matches no entry is never read (the size is compared before any hash).

std::string default_loom_serve(const Options& o) {
    // the package's own loom-serve beside this binary: <exe dir>/loom/loom-serve (the release tarball and the
    // .deb/.rpm/pacman packages, scripts/stage-loom-tools.sh), else <exe dir>/../loom/loom-serve (the 1bit OS payload,
    // engine#3528). default_loom_fetch takes the loom-fetch beside whichever is found.
    std::string beside;
    std::error_code ec;
    const fs::path self = fs::read_symlink("/proc/self/exe", ec);
    if (!ec && !self.empty()) {
        for (const fs::path& p : {self.parent_path() / "loom" / "loom-serve",
                                  self.parent_path().parent_path() / "loom" / "loom-serve"}) {
            if (fs::is_regular_file(p, ec)) { beside = p.string(); break; }
        }
    }
    return loom::default_loom_serve_path(o.loom_serve, std::getenv("ONEBIT_LOOM_SERVE"), beside);
}

std::string loom_cards_dir(const Options& o) {
    std::error_code ec;
    return loom::default_cards_dir(o.loom_cards, std::getenv("ONEBIT_LOOM_CARDS"), fs::is_directory("/data/loom-cards", ec),
                                   std::getenv("XDG_CACHE_HOME"), std::getenv("HOME"));
}

loom::LoomRoutes load_loom_routes(const Options& o) {
    std::string text = kDefaultLoomRoutesJson, err;
    if (!o.loom_routes.empty()) {
        std::ifstream in(o.loom_routes, std::ios::binary);
        if (!in) throw std::runtime_error("--loom-routes: cannot read " + o.loom_routes);
        text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    loom::LoomRoutes t;
    if (!t.parse(text, err))
        throw std::runtime_error((o.loom_routes.empty() ? std::string("built-in loom routes") : o.loom_routes) + ": " + err);
    return t;
}

// The NPU embedding route is shipped disabled: `--embedding -m <Loom card>` takes loom-serve on
// xdna only when this is set. Unset keeps the existing embedding route, so a shipped card path is
// not silently treated as a Loom package.
bool loom_embed_enabled() {
    const char* e = std::getenv("ONEBIT_LOOM_EMBED");
    return e && *e && std::string(e) != "0" && std::string(e) != "false";
}

// Resolve an `--embedding` model path to a Loom embedding card: a directory means its model.json,
// and the card must name a model.id, an embedding service and one preset (app/loom_route.h).
bool loom_embedding_card_path(const std::string& path, std::string& card, std::string& model_id, std::string& preset,
                              std::string& why) {
    std::error_code ec;
    fs::path p = fs::path(path).lexically_normal();
    if (fs::is_directory(p, ec)) p /= "model.json";
    if (p.filename() != "model.json" || !fs::is_regular_file(p, ec)) {
        why = path + " is not a model.json";
        return false;
    }
    card = p.string();
    return loom::loom_card_embedding(card, model_id, preset, why);
}

// What a matched entry cannot carry: the llama.cpp route's own options. The ones that change what is served
// (another drafter, a projector, a role, expert streaming) keep the model on that route; the ones that only
// tune llama-server are named and left out (the card sets context, rows and drafting itself).
std::string loom_blocker(const Options& o) {
    // --ple/--shard is llama-server's flag: the Loom route takes its model from its own pack, so it would be dropped
    // silently here unless named (engine#3852 review).
    if (!o.ple.empty()) return "--ple/--shard";
    if (!o.mtp.empty()) return "--mtp";
    if (!o.ple_sidecar.empty()) return "--ple-sidecar";
    if (!o.dflash.empty()) return "--dflash";
    if (!o.mmproj.empty()) return "--mmproj";
    if (!o.loras.empty()) return "--lora";   // engine#3969: the Loom route's pack cannot carry a llama.cpp adapter
    if (o.moe_slots != 0) return "--moe-slots";
    if (!o.role.empty()) return "--" + o.role;
    if (!o.embed.empty() || !o.rerank.empty()) return "--embed/--rerank";
    if (o.pm) return "--pm";
    if (o.laya_auto || !o.laya_model.empty()) return "--laya";
    return "";
}

std::string loom_sha_of(const std::string& path) {
    // engine#3619: a verified digest is cached by (device, inode, size, mtime_ns); app/loom_route.h says when
    const auto t0 = std::chrono::steady_clock::now();
    const loom::CachedSha h = loom::sha256_of_file_cached(
        path, loom::default_sha_cache_dir(std::getenv("ONEBIT_LOOM_SHA_CACHE"), std::getenv("XDG_STATE_HOME"),
                                          std::getenv("HOME")));
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (h.cached) {
        char when[32] = "?";
        const time_t t = time_t(h.verified);
        if (struct tm tm {}; gmtime_r(&t, &tm)) std::strftime(when, sizeof when, "%Y-%m-%dT%H:%M:%SZ", &tm);
        std::fprintf(stderr, "1bit serve: loom route: sha256 of %s (cached, verified %s) in %.3f s\n", path.c_str(),
                     when, s);
    } else {
        std::fprintf(stderr, "1bit serve: loom route: sha256 of %s (size matches an entry) in %.1f s\n", path.c_str(), s);
    }
    if (!h.note.empty()) std::fprintf(stderr, "1bit serve: loom route: %s\n", h.note.c_str());
    return h.sha;
}

// The Loom launch for a matched route (a gated entry of config/loom-routes.json, or a community card the user opted
// into: `label` is then its {"route": "untested", ...} JSON, shown in the log, /v1/models and /props).
std::optional<Launch> loom_launch_from_route(const Options& o, int child_port, const loom::LoomRoute& r,
                                             const std::string& sha, const std::string& label) {
    if (const std::string b = loom_blocker(o); !b.empty()) {
        std::fprintf(stderr, "1bit serve: loom route %s matches %s, but %s is a llama.cpp-route option: serving on the "
                             "llama.cpp route (docs/loom-route.md)\n", r.id.c_str(), o.model.c_str(), b.c_str());
        return std::nullopt;
    }
    const std::string loom_serve = default_loom_serve(o);
    if (std::string why; !loom::loom_serve_runnable(loom_serve, std::getenv("PATH"), why)) {
        std::fprintf(stderr, "1bit serve: loom route %s matches %s, but %s: serving on the llama.cpp route "
                             "(docs/loom-route.md)\n", r.id.c_str(), o.model.c_str(), why.c_str());
        return std::nullopt;
    }
    const std::string card = loom::loom_card_path(r, loom_cards_dir(o));
    std::string why = "card path " + r.card + " is not a model.json inside the cards directory";
    const std::string loom_model = card.empty() ? std::string() : loom::loom_card_model_id(card, why);
    if (loom_model.empty()) {
        std::fprintf(stderr, "1bit serve: loom route %s matches %s, but its card is not usable (%s): serving on the "
                             "llama.cpp route (docs/loom-route.md)\n", r.id.c_str(), o.model.c_str(), why.c_str());
        return std::nullopt;
    }
    {
        std::string lwhy;
        bool refused = false;
        if (const int n = loom::loom_link_card_parameters(card, o.model, lwhy, &refused); n > 0)
            std::fprintf(stderr, "1bit serve: loom route %s: %d card weight link(s) now point beside %s\n", r.id.c_str(), n,
                         o.model.c_str());
        if (!lwhy.empty()) std::fprintf(stderr, "1bit serve: loom route %s: %s\n", r.id.c_str(), lwhy.c_str());
        if (refused) {
            std::fprintf(stderr, "1bit serve: loom route %s matches %s, but its card is not usable (a weight link it needs is missing "
                                 "or wrong; the reason is on the line above): serving on the llama.cpp route "
                                 "(docs/loom-route.md)\n", r.id.c_str(), o.model.c_str());
            return std::nullopt;
        }
    }
    if (o.reasoning_budget >= 0)
        throw std::runtime_error("--reasoning-budget: the Loom route has no sampler that could force the closing "
                                 "think tag, so a CLI default would be silently ignored; drop --reasoning-budget or "
                                 "serve the model on the llama.cpp route");
    Launch l;
    l.device = "loom";
    l.loom = true;
    l.port = child_port;
    l.loom_model = loom_model;
    {
        json props = loom::loom_props(card, r.preset, loom_model, o.model);  // read once, at launch
        props["loom"]["route"] = label.empty() ? json{{"route", "gated"}, {"gate", r.gate}} : json::parse(label);
        l.loom_props = props.dump();
    }
    l.ready_path = "/v1/status";
    l.loom_label = label;
    l.argv = {loom_serve, "--model=" + card, "--device=" + loom::loom_device_uri(r.device, read_cwsr_enable()),
              loom_listen_arg(child_port), "--heartbeat_ms=0"};
    l.argv.push_back("--preset=" + r.preset);  // required by the table: a card with several presets refuses to start without one
    for (const auto& a : r.args) l.argv.push_back(a);
    // the same ROCr HRX gets (a distro libhsa rejects gfx1151's probe, docs/hrx.md); the entry's own variables after it
    if (const std::string hsa = hrx_libhsa(o.hrx_libhsa); !hsa.empty()) l.env.push_back("IREE_HAL_AMDGPU_LIBHSA_PATH=" + hsa);
    for (const auto& e : r.env) l.env.push_back(e);
    std::string ignored;
    if (o.ctx_size > 0) ignored += " --ctx-size";
    if (!o.flash_attn.empty()) ignored += " -fa";
    if (o.parallel > 0) ignored += " --parallel";
    if (o.mtp_max > 0 || !o.mtp_p_min.empty()) ignored += " --mtp-max/--mtp-p-min";
    std::fprintf(stderr, "1bit serve: loom route %s: %s%s%s -> loom-serve card %s (model %s; gate %s)%s%s\n", r.id.c_str(),
                 o.model.c_str(), sha.empty() ? "" : " sha256 ", sha.c_str(), card.c_str(), loom_model.c_str(), r.gate.c_str(),
                 ignored.empty() ? "" : "; the card sets these, not applied:", ignored.c_str());
    return l;
}

std::optional<Launch> community_launch_for(const Options& o, int child_port, const std::vector<std::string>& names);
loom::LoomCommunity load_loom_community(const std::string& flag);
std::string ensure_community_card(const Options& o, const loom::CommunityEntry& e, const std::string& dir,
                                  const std::string& tag);

// engine#3877: --no-fetch, or an offline machine (HF_HUB_OFFLINE=1): no Loom card is ever fetched
bool loom_fetch_off(const Options& o) {
    if (o.no_fetch) return true;
    const char* off = std::getenv("HF_HUB_OFFLINE");
    return off && *off && std::string(off) != "0" && std::string(off) != "false";
}

// The Loom launch for this model, or nothing (the llama.cpp route serves it). Only for the GPU route: --device auto
// or hrx, a .gguf, no --no-loom / ONEBIT_NO_LOOM=1.
// An operator can install a compiled Loom worker for an exact checkpoint.
// Only this process's configuration supplies code paths. Never look for an
// executable in a model download or take a command from the GGUF or request.
static std::optional<Launch> installed_loom_worker(const Options& o, int port) {
    const char* config = std::getenv("ONEBIT_LOOM_WORKERS");
    if (!config || !*config || !o.llama_server.empty() || o.llama_child) return std::nullopt;
    const json workers = json::parse(config);
    if (!workers.is_array()) throw std::runtime_error("ONEBIT_LOOM_WORKERS must contain an array");
    std::error_code ec;
    const auto size = fs::file_size(o.model, ec);
    if (ec) return std::nullopt;
    std::string hash;
    for (const auto& entry : workers) {
        if (entry.at("size").get<uint64_t>() != size ||
            entry.at("architecture").get<std::string>() != gguf_architecture(o.model)) continue;
        const auto sha = entry.at("sha256").get<std::string>();
        if (sha.size() != 64) throw std::runtime_error("invalid Loom worker checkpoint SHA-256");
        if (hash.empty()) hash = loom::sha256_of_file(o.model);
        if (hash != sha) continue;
        const int cap = entry.at("max_context").get<int>();
        if (cap <= 0 || o.ctx_size > cap)
            throw std::runtime_error("installed Loom worker supports at most " + std::to_string(cap) + " context tokens");
        if (o.parallel > 1 || !o.role.empty() || !o.mmproj.empty() || !o.loras.empty() ||
            !o.mtp.empty() || !o.dflash.empty() || !o.ple.empty() || !o.ple_sidecar.empty() ||
            !o.ctk.empty() || !o.ctv.empty() || o.reasoning_budget >= 0 || !o.flash_attn.empty() ||
            !o.audio_model.empty() || o.moe_slots || !o.embed.empty() || !o.rerank.empty())
            throw std::runtime_error("installed Loom worker supports single-slot text chat only");
        Launch l;
        l.argv = entry.at("argv").get<std::vector<std::string>>();
        if (l.argv.empty() || !fs::path(l.argv.front()).is_absolute() || !fs::is_regular_file(l.argv.front()))
            throw std::runtime_error("installed Loom worker requires an absolute executable path");
        l.loom_worker = true;
        l.device = "loom";
        l.port = port;
        l.ctx = o.ctx_size > 0 ? o.ctx_size : cap;
        l.argv.insert(l.argv.end(), {"-m", fs::absolute(o.model).string(), "--port", std::to_string(port),
                                     "--alias", model_id(o), "--ctx-size", std::to_string(l.ctx)});
        return l;
    }
    return std::nullopt;
}

std::optional<Launch> loom_launch_for(const Options& o, int child_port) {
    if (o.device != "auto" && o.device != "hrx") return std::nullopt;
    if (fs::path(o.model).extension() != ".gguf") return std::nullopt;
    if (o.no_loom) return std::nullopt;
    if (const char* e = std::getenv("ONEBIT_NO_LOOM"); e && *e && std::string(e) != "0") return std::nullopt;
    if (auto worker = installed_loom_worker(o, child_port)) return worker;
    loom::LoomRoutes table = load_loom_routes(o);
    // engine#3877: a route whose card is a gated community package (registry gate-pass for this route, unflagged) and
    // is not installed under <cards>/<card> resolves to that package's community directory, fetched on first use.
    std::optional<loom::LoomCommunity> reg;
    std::map<std::string, loom::CommunityEntry> community;  // route id -> its gated community entry
    // An entry whose card is not installed can only fall back, so it is dropped before matching: the sha256 of a
    // multi-GB file (3.3 s for a 1.1 GB GGUF on ryzen) is then paid only when the route could actually be taken.
    {
        std::error_code ec;
        const uint64_t model_size = fs::file_size(o.model, ec);
        std::vector<loom::LoomRoute> usable;
        for (const auto& r : table.routes) {
            const std::string c = loom::loom_card_path(r, loom_cards_dir(o));
            std::string why = "card path " + r.card + " is not a model.json inside the cards directory";
            if (!c.empty() && !loom::loom_card_model_id(c, why).empty()) {
                usable.push_back(r);
                continue;
            }
            if (!reg) {
                try {
                    reg = load_loom_community(o.loom_community);
                } catch (const std::exception& x) {
                    std::fprintf(stderr, "1bit serve: community Loom registry not read (%s): routes to community cards "
                                         "need their card installed\n", x.what());
                    reg = loom::LoomCommunity{};
                }
            }
            if (const loom::CommunityEntry* ce = loom::gated_community_for_route(*reg, r)) {
                const std::string dir = loom::community_card_dir(".", *ce);  // ./community/<owner>__<name>@<rev12>
                if (!dir.empty()) {
                    std::error_code e2;
                    const bool installed = fs::is_regular_file(fs::path(loom_cards_dir(o)) / dir / "model.json", e2);
                    if (installed || !loom_fetch_off(o)) {
                        loom::LoomRoute cr = r;
                        cr.card = fs::path(dir).lexically_normal().string();
                        community[r.id] = *ce;
                        usable.push_back(cr);
                        continue;
                    }
                    why = "its gated community card " + ce->id + "@" + ce->revision.substr(0, 12) +
                          " is not installed, and fetching is off (--no-fetch or HF_HUB_OFFLINE)";
                }
            }
            // the one line the skip owes the user (docs/loom-route.md), still without a hash: an entry with no sha256 is
            // matched for real (by name; the matcher hashes nothing for it), one with a sha256 is only said to share the size
            if (r.sha256.empty()) {
                loom::LoomRoutes one;
                one.routes = {r};
                const std::vector<std::string> names = loom::loom_route_names(o.alias, o.model);
                if (loom::match_loom_route(one, o.model, names, [](const std::string&) { return std::string(); }, nullptr))
                    std::fprintf(stderr, "1bit serve: loom route %s matches %s, but its card is not usable (%s): serving on the "
                                         "llama.cpp route (docs/loom-route.md)\n", r.id.c_str(), o.model.c_str(), why.c_str());
            } else if (!ec && r.size == model_size) {
                std::fprintf(stderr, "1bit serve: loom route %s has the size of %s, but its card is not usable (%s): serving on "
                                     "the llama.cpp route (docs/loom-route.md)\n", r.id.c_str(), o.model.c_str(), why.c_str());
            }
        }
        table.routes = std::move(usable);
    }
    const std::vector<std::string> names = loom::loom_route_names(o.alias, o.model);
    if (table.routes.empty()) return community_launch_for(o, child_port, names);
    std::string sha;
    const loom::LoomRoute* r = loom::match_loom_route(table, o.model, names, loom_sha_of, &sha);
    if (!r) {
        // engine#3905: a gated checkpoint saved under another file name, with no --alias, missed its route in silence
        if (const loom::LoomRoute* skipped = loom::name_skipped_loom_route(table, o.model, names)) {
            std::string want;
            for (const auto& m : skipped->models) want += (want.empty() ? "" : ", ") + m;
            std::fprintf(stderr, "1bit serve: loom route %s has the size of %s, but neither its file name nor --alias is one of "
                                 "the route's model names (%s), so the checkpoint is not checked against it: serving on the "
                                 "llama.cpp route; pass --alias %s (or keep the file's own name) to take the Loom route "
                                 "(docs/loom-route.md)\n",
                         skipped->id.c_str(), o.model.c_str(), want.c_str(), skipped->models.front().c_str());
        }
        return community_launch_for(o, child_port, names);
    }
    if (const auto ce = community.find(r->id); ce != community.end()) {
        // engine#3877: the gated community card, installed on first use at its gated commit and verified every start
        const loom::CommunityEntry& e = ce->second;
        const std::string tag = r->id + " (community card " + e.id + "@" + e.revision.substr(0, 12) + ")";
        if (const std::string b = loom_blocker(o); !b.empty()) return loom_launch_from_route(o, child_port, *r, sha, "");
        const std::string dir = (fs::path(loom_cards_dir(o)) / r->card).string();
        if (const std::string bad = ensure_community_card(o, e, dir, tag); !bad.empty()) {
            std::fprintf(stderr, "1bit serve: loom route %s matches %s, but %s: serving on the llama.cpp route "
                                 "(docs/loom-route.md \"Community packages\")\n", tag.c_str(), o.model.c_str(), bad.c_str());
            return std::nullopt;
        }
        return loom_launch_from_route(o, child_port, *r, sha, loom::community_gated_route_json(e, r->gate).dump());
    }
    return loom_launch_from_route(o, child_port, *r, sha, "");
}

int run_program(const std::vector<std::string>& argv, bool quiet);
std::string command_text(const std::vector<std::string>& argv);

// registry/loom-community.json: built in, or --loom-community FILE / ONEBIT_LOOM_COMMUNITY. Throws on a malformed file
// (a file the user named), and is empty-but-valid if the built-in copy cannot be read.
loom::LoomCommunity load_loom_community(const std::string& flag) {
    std::string text = kDefaultLoomCommunityJson, err, src = "built-in registry/loom-community.json";
    std::string path = flag;
    if (path.empty())
        if (const char* e = std::getenv("ONEBIT_LOOM_COMMUNITY"); e && *e) path = e;
    if (!path.empty()) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("--loom-community: cannot read " + path);
        text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        src = path;
    }
    loom::LoomCommunity c;
    if (!c.parse(text, err)) throw std::runtime_error(src + ": " + err);
    return c;
}

std::string licence_store_path() {
    return loom::default_licence_store(std::getenv("ONEBIT_LICENCE_STORE"), std::getenv("XDG_CONFIG_HOME"), std::getenv("HOME"));
}

// loom-fetch: ONEBIT_LOOM_FETCH, else beside the loom-serve serve would run, else on PATH
std::string default_loom_fetch(const Options& o) {
    if (const char* e = std::getenv("ONEBIT_LOOM_FETCH"); e && *e) return e;
    std::error_code ec;
    const fs::path serve = default_loom_serve(o);
    if (serve.has_parent_path()) {
        const fs::path f = serve.parent_path() / "loom-fetch";
        if (fs::is_regular_file(f, ec)) return f.string();
    }
    return "loom-fetch";
}

// A community card at `dir` (community_card_dir), installed and verified: "" when it is ready to serve, else the reason
// (one clause of the caller's line). First use fetches it at the entry's pinned commit (unless fetching is off); every
// start verifies the whole installed directory against the registry (engine#3843, engine#3877).
std::string ensure_community_card(const Options& o, const loom::CommunityEntry& e, const std::string& dir,
                                  const std::string& tag) {
    // the checkpoint origin is the user's own file, linked from a persistent origin directory; a registry file name
    // that would put that link anywhere else ("..", an absolute path) is refused before anything is written
    const fs::path origin = fs::path(loom_cards_dir(o)) / "community" / ".origin" / fs::path(dir).filename();
    const auto links = loom::community_origin_targets(origin.string(), e, o.model);
    if (links.empty()) return "its checkpoint file name '" + e.ck_file + "' is not a plain relative path";
    std::error_code ec;
    if (!fs::is_regular_file(fs::path(dir) / "model.json", ec)) {
        if (loom_fetch_off(o)) return "its card is not installed, and fetching is off (--no-fetch or HF_HUB_OFFLINE)";
        // first use: fetch the card at its pinned commit; loom-fetch reads the checkpoint origin from the links, so it
        // downloads only the card and its companions, with the user's HF login
        for (const auto& [link_path, target] : links) {
            const fs::path link(link_path);
            fs::create_directories(link.parent_path(), ec);
            fs::remove(link, ec);
            fs::create_symlink(target, link, ec);
            if (ec) return "cannot link the checkpoint for loom-fetch (" + ec.message() + ")";
        }
        const std::string tmp = dir + ".tmp-" + std::to_string(::getpid());
        fs::remove_all(tmp, ec);
        std::vector<std::string> argv = loom::community_fetch_argv(default_loom_fetch(o), e, tmp, origin.string());
        // a default HF cache this user cannot write to (root-owned ~/.cache/huggingface) would kill loom-fetch with
        // PermissionError: give the child a writable HF_HOME under the cards directory instead (only when HF_HOME is unset)
        // (and, when the user's login token sits in that default, HF_TOKEN_PATH pointing at it, so the fetch keeps it)
        if (const auto env = loom::community_fetch_env(std::getenv("HF_HOME"), std::getenv("HF_HUB_CACHE"),
                                                       std::getenv("HF_TOKEN_PATH"), std::getenv("XDG_CACHE_HOME"),
                                                       std::getenv("HOME"), loom_cards_dir(o));
            !env.empty()) {
            const std::string hf = env[0].substr(std::string("HF_HOME=").size());
            fs::create_directories(hf, ec);
            fs::permissions(hf, fs::perms::owner_all, fs::perm_options::replace, ec);  // 0700: a cache of this user's
            std::fprintf(stderr, "1bit serve: loom route %s: the default Hugging Face cache is not writable by this user: "
                                 "loom-fetch uses HF_HOME=%s%s (set HF_HOME to choose another)\n", tag.c_str(), hf.c_str(),
                         env.size() > 1 ? ", with the login token from the default cache (HF_TOKEN_PATH)" : "");
            argv.insert(argv.begin(), "env");
            argv.insert(argv.begin() + 1, env.begin(), env.end());
        }
        std::fprintf(stderr, "1bit serve: loom route %s: first use, fetching the card: %s\n", tag.c_str(), command_text(argv).c_str());
        if (const int rc = run_program(argv, false); rc != 0) {
            fs::remove_all(tmp, ec);
            return "loom-fetch failed (rc " + std::to_string(rc) + ")" +
                   (e.ck_gated ? std::string("; ") + e.ck_repo + " is gated on Hugging Face: log in with your own "
                                 "account (`hf auth login`), 1bit never proxies or mirrors weights"
                               : std::string("; no network? Hugging Face is needed once for the card: run with --no-fetch "
                                             "(or HF_HUB_OFFLINE=1) until you are online"));
        }
        if (const std::string bad = loom::verify_community_card(tmp, e, loom_sha_of); !bad.empty()) {
            fs::remove_all(tmp, ec);
            return "the fetched card does not match the registry's lock: " + bad;
        }
        fs::create_directories(fs::path(dir).parent_path(), ec);
        fs::rename(tmp, dir, ec);
        if (ec && !fs::is_regular_file(fs::path(dir) / "model.json")) {  // another serve may have won the rename
            fs::remove_all(tmp, ec);
            return "cannot install the card at " + dir;
        }
        fs::remove_all(tmp, ec);
    }
    // every start: the installed card still matches the lock (hashes are cached by file identity, so this is cheap)
    if (const std::string bad = loom::verify_community_card(dir, e, loom_sha_of); !bad.empty())
        return "the installed card at " + dir + " does not match the registry's lock: " + bad;
    return "";
}

// engine#3840: an UNTESTED community card for this .gguf, only when the user opted in. Never the default route: without
// the opt-in this costs no hash and says one line when an entry has the file's size. Every refusal is one line and the
// llama.cpp route.
std::optional<Launch> community_launch_for(const Options& o, int child_port, const std::vector<std::string>& names) {
    loom::UntestedOptIn optin = o.allow_untested;
    if (const char* e = std::getenv("ONEBIT_LOOM_ALLOW_UNTESTED"); e && *e) optin.add(e);
    const loom::LoomCommunity reg = load_loom_community(o.loom_community);
    if (!optin.any()) {
        const auto cands = loom::community_size_candidates(reg, o.model);
        if (!cands.empty())
            std::fprintf(stderr, "1bit serve: %zu untested community Loom card(s) have the size of %s (e.g. %s): "
                                 "`--allow-untested=%s` serves it on Loom if the sha256 matches; serving on the llama.cpp "
                                 "route (docs/loom-route.md \"Community packages\")\n", cands.size(), o.model.c_str(),
                         cands[0]->id.c_str(), cands[0]->id.c_str());
        return std::nullopt;
    }
    const loom::CommunityEntry* e = loom::match_community(reg, o.model, loom_sha_of);
    if (!e) return std::nullopt;
    const std::string tag = "community:" + e->id + "@" + e->revision.substr(0, 12);
    auto refuse = [&](const std::string& why) {
        std::fprintf(stderr, "1bit serve: loom route %s (UNTESTED) matches %s, but %s: serving on the llama.cpp route "
                             "(docs/loom-route.md \"Community packages\")\n", tag.c_str(), o.model.c_str(), why.c_str());
        return std::optional<Launch>();
    };
    if (!optin.allows(*e, names))
        return refuse("it is not named by --allow-untested (add " + e->id + ")");
    if (const std::string b = loom_blocker(o); !b.empty()) return refuse(b + " is a llama.cpp-route option");
    std::fprintf(stderr, "1bit serve: loom route %s: weights licence %s\n", tag.c_str(), loom::licence_label(*e).c_str());
    if (e->noncommercial)
        std::fprintf(stderr, "1bit serve: loom route %s: NON-COMMERCIAL USE ONLY under the weights licence\n", tag.c_str());
    if (const std::string key = loom::licence_key(*e); !key.empty() && !loom::licence_accepted(licence_store_path(), key))
        return refuse("its weights licence (" + loom::licence_label(*e) + ") is not accepted on this machine: read it, then "
                      "run `1bit models accept-licence " + key + "` once");
    const std::string dir = loom::community_card_dir(loom_cards_dir(o), *e);
    if (dir.empty()) return refuse("no cards directory for it");
    if (const std::string bad = ensure_community_card(o, *e, dir, tag); !bad.empty()) return refuse(bad);
    loom::LoomRoute r;
    r.id = tag;
    r.card = dir;
    r.preset = e->preset;
    r.device = "amdgpu://";
    r.args = {"--pool_backing=fixed"};  // what every shipped route runs with
    r.gate = "UNTESTED: not gated by 1bit, served because the user opted in (--allow-untested)";
    std::fprintf(stderr, "1bit serve: loom route %s is UNTESTED: not gated by 1bit (engine#3840); the llama.cpp route stays "
                         "the default without --allow-untested\n", tag.c_str());
    return loom_launch_from_route(o, child_port, r, e->sha256, loom::community_route_json(*e).dump());
}

// One request to loom-serve (POST /v1/chat/completions; the route serves no other generation path). The body is
// made acceptable to loom-serve and the reply made to read like llama-server's (app/loom_route.h).
// engine#3875: on_abandoned, where given, runs when this request is given up before loom-serve sent a byte of it
// (the client hung up, or serve's own first-byte bound ran out). loom-serve may still be prefilling it, so the caller
// checks that its slot frees and restarts it if not (see LoomCancel in serve()).
void forward_loom(int port, std::shared_ptr<InFlight> held, const std::string& our_id, const std::string& loom_model,
                  const httplib::Request& req, httplib::Response& res, ProgressWatch* watch,
                  std::function<void(const std::string&)> on_abandoned = nullptr) {
    json body;
    try {
        body = json::parse(req.body);
    } catch (const std::exception&) {
        res.status = 400;
        res.set_content(R"({"error":{"message":"request body is not JSON"}})", "application/json");
        return;
    }
    const loom::LoomRequest lr = loom::loom_request(body, loom_model);
    if (!lr.ok) {
        res.status = 400;
        res.set_content(json{{"error", {{"message", lr.error}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
        return;
    }
    const std::string payload = body.dump();
    const std::string path = req.path;
    if (!lr.stream) {
        const auto tracked = watch ? watch->begin(port, "POST " + path, req.body.size(), true) : nullptr;
        httplib::Client c("127.0.0.1", port);
        c.set_read_timeout(3600);
        auto pending = std::async(std::launch::async, [&] { return c.Post(path, payload, "application/json"); });
        bool closed = false;
        while (pending.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready)
            if (!closed && req.is_connection_closed()) {
                closed = true;
                c.stop();
            }
        auto r = pending.get();
        if (closed && on_abandoned) on_abandoned("the client hung up before the reply");
        if (!r) {
            res.status = 502;
            res.set_content(R"({"error":{"message":"backend did not answer"}})", "application/json");
            return;
        }
        res.status = r->status;
        try {
            json out = json::parse(r->body);
            loom::loom_reply(out, our_id);
            res.set_content(out.dump(), "application/json");
        } catch (const std::exception&) {
            res.set_content(r->body, r->get_header_value("Content-Type"));
        }
        return;
    }
    const size_t prompt_bytes = req.body.size();
    const bool client_usage = lr.client_usage;
    // engine#3254: the upstream STATUS decides whether there is a stream at all, and a content provider runs after
    // this handler's status is already sent -- so the first body bytes are read here, synchronously. loom-serve
    // answers a refused request as one small plain-JSON object; that used to leave this process answering 200 with
    // the refusal re-framed as an SSE event no delta parser reads, which is why the gate's proxy arm reported
    // `pieces=0` and never saw the message. A JSON body is now this handler's status and body; only a real SSE
    // reply installs the provider, which drains the same pump.
    struct Pump {
        std::mutex m;
        std::condition_variable cv;
        std::deque<std::string> q;
        bool done = false, failed = false, abort = false;
        int status = 0;
    };
    auto pump = std::make_shared<Pump>();
    auto first = std::make_shared<std::string>();
    // The client is SHARED so `abort_upstream` can interrupt it: a flag alone is only observed when bytes arrive, and a
    // "sent nothing" upstream never sends any, which would leave the task inside Post() for the 3600 s read timeout --
    // and the 504 path's `return` blocks in the future's destructor until exactly that task finishes (engine#3254
    // review, measured: the status was decided at 60 s and delivered up to an hour later). `Client::stop()` is
    // httplib's own cancellation path for this.
    auto client = std::make_shared<httplib::Client>("127.0.0.1", port);
    // Everything the task needs is copied in: `path`/`payload` are this function's locals and the frame is gone by the
    // time the task can still be inside Post() on the streamed path, so a reference capture here was a use-after-return
    // that "usually" won the race (review, #3255).
    auto upstream = std::make_shared<std::future<void>>(std::async(std::launch::async, [client, path, payload, pump] {
        client->set_read_timeout(3600);
        auto r = client->Post(path, httplib::Headers{}, payload, "application/json", [pump](const char* data, size_t n) {
            {
                std::lock_guard<std::mutex> g(pump->m);
                if (pump->abort) return false;   // the client is gone: stop reading the upstream
                pump->q.emplace_back(data, n);
            }
            pump->cv.notify_all();
            return true;
        });
        {
            std::lock_guard<std::mutex> g(pump->m);
            pump->failed = !r;
            pump->status = r ? r->status : 502;
            pump->done = true;
        }
        pump->cv.notify_all();
    }));
    // A proxy whose client has gone away must stop the upstream too: the provider sets `abort` when a write fails, and
    // `stop()` is what makes an in-flight Post() return instead of waiting for bytes that will never come.
    auto abort_upstream = [pump, client] {
        {
            std::lock_guard<std::mutex> g(pump->m);
            pump->abort = true;
        }
        client->stop();
        pump->cv.notify_all();
    };
    // What a stream looks like, decided from COMPLETE lines (app/loom_route.h): a first chunk can end mid-marker, and
    // guessing from `"da"` is how a stream became a "refusal" and got handed back as an unreadable non-stream body.
    // The first-byte wait is BOUNDED: a loom-serve that accepts the POST and then says nothing must not hold the client's
    // connection with no status line sent, which is worse than the 200 it used to get (review, #3255).
    constexpr int kLoomFirstByteSecs = 60;
    loom::StreamShape shape = loom::StreamShape::NeedMore;
    {
        std::unique_lock<std::mutex> g(pump->m);
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(kLoomFirstByteSecs);
        while (true) {
            // engine#3875: wait in 100 ms steps, so a client that hangs up during a long prefill is seen now, not when
            // the first byte or the bound arrives
            const auto step = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(100));
            if (!pump->cv.wait_until(g, step, [&] { return !pump->q.empty() || pump->done; })) {
                if (std::chrono::steady_clock::now() < deadline && !req.is_connection_closed()) continue;
                const bool hung_up = std::chrono::steady_clock::now() < deadline;
                g.unlock();
                abort_upstream();
                if (on_abandoned)
                    on_abandoned(hung_up ? "the client hung up before the first byte"
                                         : "loom-serve sent nothing within " + std::to_string(kLoomFirstByteSecs) + " s");
                if (hung_up) {   // nobody reads this answer; 499 (nginx's "client closed request") is for the log line
                    res.status = 499;
                    res.set_content(R"({"error":{"message":"the client closed the connection"}})", "application/json");
                    return;
                }
                res.status = 504;
                res.set_content(json{{"error", {{"message", "loom-serve accepted the request and sent nothing "
                                                             "readable within " +
                                                             std::to_string(kLoomFirstByteSecs) + " s"}}}}.dump(),
                                "application/json");
                return;
            }
            while (!pump->q.empty()) {
                *first += std::move(pump->q.front());
                pump->q.pop_front();
            }
            shape = loom::loom_stream_shape(*first);
            if (shape != loom::StreamShape::NeedMore || pump->done) break;
        }
    }
    if (shape != loom::StreamShape::Sse) {
        // not a stream: loom-serve refused the request (or ignored `stream`). Answer with its status and body. The
        // status is settled here, but the BODY can still stall: an upstream that sends one complete non-SSE line and
        // then goes quiet without terminating the body would hold this handler with no status line sent, and the only
        // bound left on that path is the client's 3600 s read timeout -- the same failure the first-byte bound above
        // exists to remove, one branch over. So bound the body with the same constant and the same cancellation path
        // (`abort_upstream` shares the Client, so `stop()` makes an in-flight Post() return instead of waiting for bytes
        // that will never come; measured on a stalling stub upstream: 60.0 s to a 504 instead of 70.0 s of silence for
        // a 70 s stall, i.e. the bound instead of the stall) -- engine#3268.
        if (upstream->wait_for(std::chrono::seconds(kLoomFirstByteSecs)) != std::future_status::ready) {
            abort_upstream();
            res.status = 504;
            res.set_content(json{{"error", {{"message", "loom-serve sent " + std::to_string(first->size()) +
                                                        " bytes of a non-stream body and neither finished nor closed "
                                                        "it within " +
                                                        std::to_string(kLoomFirstByteSecs) + " s"}}}}.dump(),
                            "application/json");
            return;
        }
        std::string all = *first;
        {
            std::lock_guard<std::mutex> g(pump->m);
            for (const auto& c : pump->q) all += c;
            pump->q.clear();
        }
        if (pump->failed) {
            res.status = 502;
            res.set_content(R"({"error":{"message":"loom-serve did not answer"}})", "application/json");
            return;
        }
        res.status = pump->status;
        try {
            json out = json::parse(all);
            loom::loom_reply(out, our_id);
            res.set_content(out.dump(), "application/json");
        } catch (const std::exception&) {
            res.set_content(all, "application/json");
        }
        return;
    }
    res.set_chunked_content_provider("text/event-stream", [port, path, payload, held, watch, prompt_bytes, our_id,
                                                           client_usage, pump, first, upstream,
                                                           abort_upstream](size_t, httplib::DataSink& sink) {
        const auto tracked = watch ? watch->begin(port, "POST " + path + " (streamed)", prompt_bytes, false) : nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        loom::LoomSse sse(our_id, client_usage, [t0] {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        });
        auto push = [&](const std::string& bytes) {
            if (bytes.empty()) return true;
            if (tracked) ProgressWatch::progress(*tracked, bytes.size());
            const std::string out = sse.feed(bytes.data(), bytes.size());
            return out.empty() || sink.write(out.data(), out.size());
        };
        if (!push(*first)) {
            abort_upstream();
            return false;
        }
        std::unique_lock<std::mutex> g(pump->m);
        for (;;) {
            if (!pump->q.empty()) {
                std::string c = std::move(pump->q.front());
                pump->q.pop_front();
                g.unlock();
                const bool ok = push(c);
                g.lock();
                if (!ok) {
                    g.unlock();
                    abort_upstream();
                    return false;
                }
                continue;
            }
            if (pump->done) break;
            pump->cv.wait_for(g, std::chrono::milliseconds(100));
        }
        g.unlock();
        const std::string tail = sse.finish();
        if (!tail.empty()) sink.write(tail.data(), tail.size());
        sink.done();
        return true;
    });
}

// A small llama-server for one RAG role: --embedding for /v1/embeddings, --reranking for
// /v1/rerank. Batch = ubatch: an embedding or rerank input is one pass. On HRX where the build has
// it (docs/hrx.md), else the CPU. HRX serves 2048-token sequences (the largest prompt chunk its
// matmul kernels take in one pass); more than one per batch works on the matcher side up to
// `kMaximumSequences = 8` and was measured through `1bit serve` on 2026-11-21 (engine#3125), so a
// multi-sequence batch is a server setting now rather than a capability limit.
std::string rag_device(const Options& o) {
#if defined(ONEBIT_HRX_SERVER)
    // engine#3848 multi-instance RAG: the embedding/rerank server follows the chat device so all
    // embedded instances share one process environment. An explicit --device cpu (or auto's CPU
    // guard fallback) keeps RAG on CPU too; GGML_HRX_DISABLE=1 cannot belong to only one instance.
    if (o.device == "cpu") return "cpu";
    if (o.device == "auto" && auto_gguf_device(o) == "cpu") return "cpu";
    return "hrx";
#else
    (void)o;
    return "cpu";
#endif
}

Launch rag_launch(const Options& o, const std::string& model, const char* role, int port) {
    Launch l;
    const std::string device = rag_device(o);
    l.device = device + " " + role;
    l.port = port;
    const std::string server = o.llama_server.empty() ? default_llama_server() : o.llama_server;
    if (device == "hrx") {
        l.argv = {server, "-m", model, "--host", "127.0.0.1", "--port", std::to_string(port),
                  "--device", "HRX0", "-ngl", "99", "-c", "2048", "-b", "2048", "-ub", "2048", "-np", "1",
                  std::string("--") + role};
        // the same ROCr the chat server gets, or the RAG server cannot open HRX0 ("invalid device: HRX0")
        if (const std::string hsa = hrx_libhsa(o.hrx_libhsa); !hsa.empty())
            l.env_override.push_back("IREE_HAL_AMDGPU_LIBHSA_PATH=" + hsa);
        for (const auto& e : hrx_backend_module_env(server)) l.env_override.push_back(e);
        announce_hrx_runtime(o);
        announce_cwsr_env(o);
        for (const auto& e : hrx_cwsr_env(o)) l.env.push_back(e);  // engine#315 (app/hrx_cwsr.h)
        // strict placement, as the model's own backend (app/hrx_strict.h); no report, no -lv 4
        if (strict_for(placement_strict(o), "hrx")) l.env.push_back("GGML_HRX_STRICT=1");
    } else
        l.argv = {server, "-m", model, "--host", "127.0.0.1", "--port", std::to_string(port),
                  "-ngl", "0", "-c", "8192", "-b", "8192", "-ub", "8192", "-np", "4",
                  std::string("--") + role};
    if (device == "cpu" && o.device == "cpu")
        l.argv.insert(l.argv.end(), {"--device", "none", "--no-op-offload"});
#if defined(ONEBIT_LLAMA_EMBED)
    // engine#3848 multi-instance RAG: this RAG server runs in the same process as the chat server and
    // the other RAG role (up to 3 instances). --llama-child/--llama-server/--print-backend stay the
    // child's, as for the chat server.
    const bool asked_for_child = o.llama_child || o.print_backend || o.print_backend_env || !o.llama_server.empty();
    if (!asked_for_child) l.embed = true;
#else
    (void)o;
#endif
    return l;
}

// The devices a .gguf can run on, in the order the Laya router offers them. The NPU runs Q4NX
// model directories, not .gguf files (docs/npu.md), so it is not a candidate here; an NPU
// model directory routes to npu in run_serve. The GPU route is HRX (RFC #213 stage 3: no
// Vulkan, no ROCm; no ZINC since the core strip), with the CPU beside it; a build without HRX
// (CI, Windows) offers the CPU only. A candidate's backend starts only when the policy picks it.
// The llama-server device a route in the order runs on (P1). Vulkan maps to the device name the fork's
// llama-server knows; no shipped build has the module, so pick_route only reaches it if a build grows one.
std::string route_device(loom::RouteKind k) {
    // The mapping lives in loom_route.h (loom::route_device_name) so the unit test can hold every RouteKind to the
    // device it launches: this switch had no Cuda case, so `--route-order cuda,cpu` printed `-> cuda` (the pick) and
    // then launched `dev = "cpu"` (engine#3883 ledger 5.1). Metal answers "metal" since P5's launch arm (the
    // in-process llama-serve on macOS); only Loom answers "", and it is its own backend.
    const char * dev = loom::route_device_name(k);
    return (dev != nullptr && *dev != '\0') ? std::string(dev) : "cpu";
}

std::vector<std::string> gguf_devices() {
    std::vector<std::string> devices;
#if defined(ONEBIT_HRX_SERVER) && !defined(_WIN32)
    devices.push_back("hrx");
#endif
    devices.push_back("cpu");
    return devices;
}

// --device auto for a .gguf: HRX where the build has it, else the CPU (Windows, and builds
// without HRX). What used to fall back to Vulkan (engine #271) has no GPU route left:
//  - an architecture our llama.cpp does not map (hrx_missing_arch): refused, on every device;
//  - --moe-slots: HRX source builds stream routed experts on HRX0 (docs/moe-streaming.md); other builds
//    refuse it in launch_for by name;
//  - --parallel N > 1 on a gated delta-net model: HRX0 with one slot and a warning (serve_child). The
//    matcher takes up to 8 sequences at the pin, so that clamp is the limit rather than the kernel --
//    recorded as engine#3125 with what still needs measuring.
//  - --mmproj: HRX0. UNVERIFIED: HRX vision is an open RFC #213 gate, to be checked on ZAYA1-VL;
//    if it fails there, this goes back to the CPU.
// --mtp now runs on HRX0 (it drafts slower there than Vulkan did: verify batches of 2-4 tokens).
std::string auto_gguf_device(const Options& o) {
#if defined(_WIN32) || !defined(ONEBIT_HRX_SERVER)
    (void)o;
    return "cpu";  // no GPU route in a build without HRX (or on Windows)
#else
    (void)o;
    return "hrx";
#endif
}

// The text the Laya scorer routes on: a completion's prompt, or a chat request's messages
// joined the way the request reads.
// A conversation's identity for the Laya class cache: the messages up to and including the
// first user message (the system prompt and the opening request stay the same on every turn),
// or the whole prompt for /v1/completions.
size_t conversation_key(const httplib::Request& req) {
    json body;
    try {
        body = json::parse(req.body);
    } catch (const std::exception&) {
        return std::hash<std::string>{}(req.body);
    }
    std::string head;
    if (body.contains("messages") && body["messages"].is_array()) {
        for (const auto& m : body["messages"]) {
            if (!m.is_object()) continue;
            const std::string role = m.contains("role") && m["role"].is_string() ? m["role"].get<std::string>() : "";
            head += role + ":" + (m.contains("content") ? m["content"].dump() : "") + "\n";
            if (role == "user") break;
        }
    } else if (body.contains("prompt")) {
        head = body["prompt"].dump();
    }
    // model and role come from the client: a null or non-string one must not throw
    const std::string model = body.contains("model") && body["model"].is_string() ? body["model"].get<std::string>() : "";
    return std::hash<std::string>{}(model + "\n" + head);
}

#ifdef ONEBIT_LAYA
// The router's fast scorer: ggmlc's laya (our fork, third_party/ggmlc, -DONEBIT_LAYA_GGML=ON) on
// HRX0, AMD's backend, built against third_party/llama.cpp's ggml (its HRX kernels for ModernBERT,
// fork #31), with the typed-decisions checkpoint compiled to a GGUF (mys/laya-typed-decisions-GGUF,
// pinned in config/laya.json, fetched by scripts/fetch-laya.sh into <laya dir>/gguf/). Q8_0
// classifies tests/laya_route_cases.json as well as the C++ scorer on the safetensors (95.5%) in
// 25 ms a decision (15 at a steady 64 tokens) instead of about 540 ms. Used when the binary and the GGUF are both there.
constexpr const char* kLayaGguf = "laya_typed_decisions_q8_0.gguf";

std::string laya_ggml_bin() {
    if (const char* e = std::getenv("ONEBIT_LAYA_GGML"); e && *e) return e;
#ifdef ONEBIT_LAYA_GGML_BIN
    if (std::filesystem::exists(built_path(ONEBIT_LAYA_GGML_BIN))) return built_path(ONEBIT_LAYA_GGML_BIN);
#endif
    return "";
}

// --laya-model FILE.gguf, or the pinned GGUF under the Laya directory ("" when there is none)
std::string laya_gguf(const std::string& given) {
    namespace fs = std::filesystem;
    if (given.size() > 5 && given.compare(given.size() - 5, 5, ".gguf") == 0) {
        if (!fs::exists(given)) throw std::runtime_error("laya: no such file " + given);
        return given;
    }
    const std::string dir = laya_home(given);
    for (const fs::path p : {fs::path(dir) / "gguf" / kLayaGguf, fs::path(dir) / kLayaGguf})
        if (fs::exists(p)) return p.string();
    return "";
}

#if defined(__linux__)
// `laya daemon`: one JSON request per line on its stdin, one answer per line on its stdout (its
// log goes to our stderr). Pipes rather than its `serve`, which listens on every interface.
class LayaDaemon {
public:
    // env: NAME=VALUE entries set in the daemon's environment (one the user already set wins)
    explicit LayaDaemon(const std::vector<std::string>& argv, const std::vector<std::string>& env = {}) {
        int in[2], out[2];
        if (::pipe2(in, O_CLOEXEC) != 0 || ::pipe2(out, O_CLOEXEC) != 0)
            throw std::runtime_error(std::string("laya: pipe: ") + std::strerror(errno));
        std::signal(SIGPIPE, SIG_IGN);  // a daemon that died fails a write, not the server
        std::vector<char*> args;
        for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
        args.push_back(nullptr);
        const pid_t parent = ::getpid();
        pid_ = ::fork();
        if (pid_ < 0) throw std::runtime_error(std::string("laya: fork: ") + std::strerror(errno));
        if (pid_ == 0) {
            ::prctl(PR_SET_PDEATHSIG, SIGTERM);
            if (::getppid() != parent) ::_exit(127);
            for (const auto& e : env) {
                const size_t eq = e.find('=');
                if (eq != std::string::npos) ::setenv(e.substr(0, eq).c_str(), e.c_str() + eq + 1, 0);
            }
            ::dup2(in[0], 0);
            ::dup2(out[1], 1);
            ::execvp(args[0], args.data());
            ::_exit(127);
        }
        ::close(in[0]);
        ::close(out[1]);
        to_ = in[1];
        from_ = out[0];
        std::string line;
        json ready;
        if (!read_line(line, std::chrono::seconds(300)) || !(ready = json::parse(line, nullptr, false)).is_object() ||
            ready.value("status", "") != "ready")
            throw std::runtime_error("laya: " + argv[0] + " did not start: " + line);
    }
    ~LayaDaemon() {
        if (to_ >= 0) ::close(to_);
        if (from_ >= 0) ::close(from_);
        if (pid_ > 0) {
            ::kill(pid_, SIGTERM);
            ::waitpid(pid_, nullptr, 0);
        }
    }
    LayaDaemon(const LayaDaemon&) = delete;
    LayaDaemon& operator=(const LayaDaemon&) = delete;

    // one request at a time; false when the daemon is gone or took longer than 30 s
    bool ask(const std::string& request, json& answer) {
        std::lock_guard<std::mutex> lock(mu_);
        const std::string line = request + "\n";
        for (size_t done = 0; done < line.size();) {
            const ssize_t n = ::write(to_, line.data() + done, line.size() - done);
            if (n <= 0) return false;
            done += size_t(n);
        }
        std::string reply;
        if (!read_line(reply, std::chrono::seconds(30))) return false;
        answer = json::parse(reply, nullptr, false);
        return answer.is_object();
    }

private:
    bool read_line(std::string& line, std::chrono::milliseconds timeout) {
        const auto end = std::chrono::steady_clock::now() + timeout;
        for (;;) {
            if (const size_t nl = buf_.find('\n'); nl != std::string::npos) {
                line = buf_.substr(0, nl);
                buf_.erase(0, nl + 1);
                return true;
            }
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(end - std::chrono::steady_clock::now());
            if (left.count() <= 0) return false;
            pollfd p{from_, POLLIN, 0};
            if (::poll(&p, 1, int(left.count())) <= 0) return false;
            char tmp[4096];
            const ssize_t n = ::read(from_, tmp, sizeof tmp);
            if (n <= 0) return false;
            buf_.append(tmp, size_t(n));
        }
    }

    pid_t pid_ = -1;
    int to_ = -1, from_ = -1;
    std::string buf_;
    std::mutex mu_;
};

// One choice question asked of the GGUF daemon, as the C++ scorer's score() asks it: the answer's
// class, confidence and probabilities in the question's option order (empty label on failure).
onebit::laya::RequestClass classify_question_gguf(LayaDaemon& d, const onebit::laya::Question& q, const std::string& state) {
    onebit::laya::RequestClass out;
    nlohmann::ordered_json criteria = nlohmann::ordered_json::object();
    for (const auto& [key, desc] : q.criteria) criteria[key] = desc;
    nlohmann::ordered_json req = {{"state", state},
                                  {"questions", {{"cls", {{"type", q.type}, {"instructions", q.instructions}, {"criteria", criteria}}}}}};
    json answer;
    if (!d.ask(req.dump(), answer)) return out;
    const json* a = answer.contains("answers") && answer["answers"].contains("cls") ? &answer["answers"]["cls"] : nullptr;
    if (!a || !a->contains("choice") || !(*a)["choice"].is_string()) return out;
    out.label = (*a)["choice"].get<std::string>();
    out.confidence = a->value("confidence", 0.0f);
    if (a->contains("probabilities") && (*a)["probabilities"].is_object())
        for (const auto& [key, desc] : q.criteria)
            if ((*a)["probabilities"].contains(key)) out.probabilities.emplace_back(key, (*a)["probabilities"][key].get<float>());
    return out;
}

// classify_request (laya/route.cpp) through the daemon: the same size gate for long_doc and the
// same question, asked of the GGUF
onebit::laya::RequestClass classify_request_gguf(LayaDaemon& d, const std::string& state) {
    if (state.size() >= onebit::laya::kLongDocChars) {
        onebit::laya::RequestClass out;
        out.label = "long_doc";
        out.confidence = 1.0f;
        out.probabilities = {{"long_doc", 1.0f}};
        return out;
    }
    int variant = 0;
    if (const char* v = std::getenv("ONEBIT_LAYA_CLASS_VARIANT")) variant = std::atoi(v);
    onebit::laya::Question q = onebit::laya::request_class_question(variant);
    q.criteria.erase(std::remove_if(q.criteria.begin(), q.criteria.end(), [](const auto& c) { return c.first == "long_doc"; }),
                     q.criteria.end());
    return classify_question_gguf(d, q, state);
}

// classify_with_table (laya/models.cpp) through the daemon: the table's size gate, then its question
onebit::laya::RequestClass classify_table_gguf(LayaDaemon& d, const onebit::laya::ModelTable& t, const std::string& state) {
    if (t.size_gated(state)) {
        onebit::laya::RequestClass out;
        out.label = t.size_gate_class;
        out.confidence = 1.0f;
        out.probabilities = {{t.size_gate_class, 1.0f}};
        return out;
    }
    return classify_question_gguf(d, t.laya_question(), state);
}
#endif
#endif

// With head_only, a chat request contributes only what conversation_key() covers (the messages
// through the first user message): the class cached under a key must not depend on anything
// the key leaves out, or one client's later turns could decide another client's routing.
std::string request_state(const httplib::Request& req, bool head_only = false) {
    json body;
    try {
        body = json::parse(req.body);
    } catch (const std::exception&) {
        return "";
    }
    if (body.contains("prompt") && body["prompt"].is_string()) return body["prompt"].get<std::string>();
    std::string out;
    if (body.contains("messages") && body["messages"].is_array())
        for (const auto& m : body["messages"]) {
            if (!m.is_object()) continue;
            const bool user = m.contains("role") && m["role"].is_string() && m["role"].get<std::string>() == "user";
            if (!m.contains("content")) {
                if (head_only && user) break;
                continue;
            }
            auto add = [&](const std::string& t) {
                if (t.empty()) return;
                if (!out.empty()) out += "\n";
                out += t;
            };
            const auto& c = m["content"];
            if (c.is_string()) add(c.get<std::string>());
            else if (c.is_array())
                for (const auto& part : c)
                    if (part.is_object() && part.value("type", "") == "text") add(part.value("text", ""));
            if (head_only && user) break;
        }
    return out;
}

#ifdef ONEBIT_LAYA
// The Laya scorer serve routes with (docs/laya.md): with ONEBIT_LAYA_DEVICE=npu the C++ scorer with
// its encoder on the NPU (a private add-on, laya/encoder.h); else ggmlc's GGUF scorer as a daemon on
// HRX0 when the binary and the GGUF are there; else the C++ scorer on the CPU. `note` ends the log line.
#if defined(__linux__)
void start_laya_scorer(const Options& o, const std::string& policy_note, std::unique_ptr<onebit::laya::Scorer>& scorer,
                       std::unique_ptr<LayaDaemon>& laya_daemon) {
#else
void start_laya_scorer(const Options& o, const std::string& policy_note, std::unique_ptr<onebit::laya::Scorer>& scorer) {
#endif
    // ONEBIT_LAYA_DEVICE=npu: the C++ scorer with its encoder on the NPU, from a private add-on
    // (laya/encoder.h, docs/laya.md); else the GGUF scorer, on HRX0 unless it names another
    const char* dev = std::getenv("ONEBIT_LAYA_DEVICE");
    const bool laya_npu = dev && std::string(dev) == "npu";
    const std::string gguf = laya_npu ? "" : laya_gguf(o.laya_model), bin = laya_npu ? "" : laya_ggml_bin();
#if defined(__linux__)
    if (!gguf.empty() && !bin.empty()) {
        // the GGUF scorer, with the HSA runtime HRX needs (docs/hrx.md)
        std::vector<std::string> env;
        if (const std::string hsa = hrx_libhsa(o.hrx_libhsa); !hsa.empty()) env.push_back("IREE_HAL_AMDGPU_LIBHSA_PATH=" + hsa);
        if (!dev || !*dev || std::string(dev) == "hrx") {
            announce_hrx_runtime(o);
            announce_cwsr_env(o);
        }
        for (const auto& e : hrx_cwsr_env(o)) env.push_back(e);  // engine#315 (app/hrx_cwsr.h)
        laya_daemon = std::make_unique<LayaDaemon>(std::vector<std::string>{
            bin, "daemon", gguf, "--family", "typed-decisions", "--device", dev && *dev ? dev : "hrx"}, env);
        std::fprintf(stderr, "1bit serve: laya: %s through %s%s\n", gguf.c_str(), bin.c_str(), policy_note.c_str());
    }
#endif
    if (!gguf.empty() && gguf == o.laya_model && bin.empty())
        throw std::runtime_error("laya: a GGUF needs ggmlc's laya (build with -DONEBIT_LAYA_GGML=ON, or set ONEBIT_LAYA_GGML)");
#if defined(__linux__)
    if (!laya_daemon)
#endif
    {
        const onebit::laya::EncoderFactory* f = laya_npu ? onebit::laya::find_encoder("npu") : nullptr;
        if (laya_npu && !f)
            throw std::runtime_error("laya: ONEBIT_LAYA_DEVICE=npu needs a build with the NPU add-on "
                                     "(-DONEBIT_NPU_PRIVATE=<npu-kernels checkout>, docs/laya.md)");
        const std::string ckpt = laya_checkpoint(o.laya_model);
        scorer = std::make_unique<onebit::laya::Scorer>();
        if (!scorer->load(ckpt)) throw std::runtime_error("laya: " + scorer->error());
        if (f) {
            std::string err;
            onebit::laya::EncoderFn fn = (*f)(ckpt, &err);
            if (!fn) throw std::runtime_error("laya: the NPU encoder: " + err);
            scorer->set_encoder(std::move(fn));
        }
        std::fprintf(stderr, "1bit serve: laya: checkpoint %s%s%s\n", ckpt.c_str(),
                     laya_npu ? " (encoder on the NPU)" : "", policy_note.c_str());
    }
}

#endif

// --print-backend (docs/serve.md, "One hop from Lemonade"): a route that needs serve in the
// request path. Exit 5 tells Lemonade's onebit recipe to run `1bit serve` as before.
constexpr int kServeOnly = 5;
int serve_only(const std::string& why) {
    std::fprintf(stderr, "1bit serve: --print-backend: %s; run 1bit serve itself\n", why.c_str());
    return kServeOnly;
}

// The warm-up requests (warm_backend, below): HRX only, and ONEBIT_NO_WARMUP=1 (or ONEBIT_WARMUP=none)
// turns them off; ONEBIT_WARMUP picks which of the two, which is how engine#1539's bisect runs. serve sends
// them itself; --print-backend hands the same requests to Lemonade as the plan's "warmups" ([{path, body}],
// in order; "warmup" is the first one, for a lemond that reads only that), and Lemonade's onebit recipe
// sends them once the backend is ready, before it marks the model loaded.
// ONEBIT_WARMUP selects which warm-up requests are sent (engine#1539's bisect): "" or "both" = the shipped set (the
// pair, plus warmup_spec_body when the backend speculates), "long" = only the sampling chat request, "short" = only the
// 16-token /completion prompt, "spec" = only the speculative last-step request, "none" = none of them (the
// spelling ONEBIT_NO_WARMUP already had). The two requests are not interchangeable -- the first samples and the
// second does not -- so which one a model cannot survive is a question one load can answer instead of a rebuild.
static std::string warmup_selection() {
    const char* which = getenv("ONEBIT_WARMUP");
    return which ? std::string(which) : std::string();
}

static bool warmup_wanted(const std::string& device) {
    const std::string dev = device.substr(0, device.find(' '));
    return getenv("ONEBIT_NO_WARMUP") == nullptr && warmup_selection() != "none" &&
           (dev == "hrx" || dev == "hybrid");
}

static const char* const kWarmupPath = "/v1/chat/completions";

static json warmup_body() {
    std::string text = "warm up the decode and prefill shapes";
    for (int i = 0; i < 60; ++i) text += " lorem ipsum dolor sit amet";
    return json{ { "messages", json::array({ { { "role", "user" }, { "content", text } } }) },
                 { "temperature", 0 }, { "max_tokens", 8 }, { "cache_prompt", false } };
}

// The second warm-up request: one 16-token prompt, " a" 16 times (one token each in the byte-level BPE
// vocabularies of the models we serve; a BOS makes it 17, still inside the range below). n_predict 0: the
// prompt is the work. (Token ids instead of text ended in a 500 on Qwen3.5-4B: id 100 is a lone UTF-8
// byte there, which llama-server's output parser rejects.)
// The first request whose batch holds 13 to 20 tokens takes HRX's small-batch matmul kernels, and they
// read the weights in a layout ggml-hrx builds on the host the first time it needs it (re-quantizing the
// affected tensors: 6.1 s of CPU, +1.0 GiB of GTT on Qwen3.8-27B UD-Q4_K_XL). A chat request splits its
// prompt at the last user message and before its last 4 tokens, so short chats land there: Lemonade's
// chat-short prompt (67 tokens) runs as 50 + 13 + 4, and its first time after a load cost 2.43 s against
// 0.53 s later, with lemond on 4 cores. This request moves that build to load time (2.1 s on 4 cores).
// On a fresh server, 13-20 tokens cost 2.03-2.07 s the first time; 1-12 cost 0.1-0.5 s and 21-512 cost
// 0.45-1.23 s (docs/serve.md, "Warm-up").
static constexpr int kWarmupShortTokens = 16;

static json warmup_short_body() {
    std::string prompt;
    for (int i = 0; i < kWarmupShortTokens; ++i) prompt += " a";
    return json{ { "prompt", prompt }, { "n_predict", 0 },
                 { "temperature", 0 }, { "cache_prompt", false } };
}

// The third warm-up request, sent only when the backend speculates (--mtp, an own MTP head, --dflash): the same
// 16-token prompt, n_predict 2. A speculating server decodes the LAST token of a request without a draft
// (llama-server's get_n_draft_max() is n_remaining - 1 = 0 there), so that step runs the plain one-token decode
// program, and the first time it runs, ggml-hrx builds the layout that program reads for any weight the verify pass
// reads in another one. On Qwen3.8-27B Q4_K_M that is the mixed layers' Q6_K ffn weights: 76 host copies, ~5.6 GB,
// 10.4 s, paid by whichever client request first ends on such a step. With n_predict 2 the second token is that
// step, so the build happens here instead (DECODE-BW 11-15: the duplicates appeared during this request, and the
// next perf.py pass decoded 23.55 tok/s instead of absorbing the 10 s).
static json warmup_spec_body() {
    json body = warmup_short_body();
    body["n_predict"] = 2;
    return body;
}

static json warmup_requests(bool speculative) {
    // An unrecognised value is the shipped set, not "none": a typo must not quietly disable a warm-up that moves a
    // measured 2 s off the client's first request. Normalised here so a caller cannot see the two states differently.
    std::string sel = warmup_selection();
    if (sel != "long" && sel != "short" && sel != "spec" && sel != "none") sel = "both";
    const bool want_chat  = sel == "both" || sel == "long";
    const bool want_short = sel == "both" || sel == "short";
    const bool want_spec  = speculative && (sel == "both" || sel == "spec");
    json out = json::array();
    if (want_chat)  out.push_back(json{ { "path", kWarmupPath },    { "body", warmup_body() } });
    if (want_short) out.push_back(json{ { "path", "/completion" },  { "body", warmup_short_body() } });
    if (want_spec)  out.push_back(json{ { "path", "/completion" },  { "body", warmup_spec_body() } });
    return out;
}

// --print-backend: the llama-server serve would start for this model, as one JSON line on stdout,
// after every check serve makes before a load (architecture, memory, recipes). Lemonade starts it
// on the port it chose (--port) and talks to it directly: one HTTP hop and two processes instead of
// two and three. What serve added on the request path is the backend's own there: /health answers
// 503 while the main loop is stalled with work queued (llama.cpp fork #111), so Lemonade's
// BackendWatchdog resets a hung GPU; strict placement (the HRX default) is GGML_HRX_STRICT in the backend; replies carry
// Lemonade's name through --alias. env holds only what the caller's environment does not set
// already, so a value the user set still wins, as it does under serve.
int print_backend(const Options& o, const Launch& l) {
    // P3 route 3: the vulkan device IS a llama.cpp surface -- our own in-process one (llama-serve), which is why
    // --print-backend must be able to show it: it is the one place a route's child argv can be inspected without a
    // device, and a route that cannot be inspected is a route nobody can debug from a ticket.
    const bool llama = l.device.rfind("hrx", 0) == 0 || l.device.rfind("cpu", 0) == 0 ||
                       l.device.rfind("vulkan", 0) == 0 || l.device.rfind("cuda", 0) == 0 ||
                       l.device.rfind("metal", 0) == 0;
    if (!llama && !l.loom_worker) return serve_only("--device " + l.device + " is not a llama-server");
    std::vector<std::string> argv = l.argv;
    auto has = [&argv](const char* flag) { return std::find(argv.begin(), argv.end(), flag) != argv.end(); };
    if (!o.alias.empty() && !has("--alias")) argv.insert(argv.end(), {"--alias", o.alias});
    // serve's proxy reused nothing between requests; the backend can shift a cached prefix into
    // place when a conversation's history changes in the middle (chunks of at least 256 tokens).
    // A recipe's own --cache-reuse wins; recurrent models ignore it (llama.cpp checks can_shift).
    // ... but not for the in-process surface: llama-serve has no --cache-reuse, and handing it one would kill the
    // child at startup with its usage line. The vulkan arm's flags are the surface's own, by construction.
    // cuda and metal are the same in-process llama-serve surface as vulkan: llama-serve has no --cache-reuse either
    // ... and the Windows cpu child is that surface too (argv[1] is `llama-serve`, engine#3883 Windows step 1).
    const bool llama_serve = argv.size() > 1 && argv[1] == "llama-serve";
    if (!l.loom_worker && o.role.empty() && !llama_serve && l.device.rfind("vulkan", 0) != 0 &&
        l.device.rfind("cuda", 0) != 0 && l.device.rfind("metal", 0) != 0 && !has("--cache-reuse"))
        argv.insert(argv.end(), {"--cache-reuse", "256"});
    json env = json::object();
    // A value the user set wins for the entries serve merely *offers* -- and the entries serve OWNS (`env_override`,
    // the same channel Child uses) are added afterwards so the plan a caller starts the backend from matches what the
    // child would really get. Before this, the HSA path needed a special case here (engine#3314) precisely because it
    // was pushed as an offer while being serve's own decision; with it in env_override the rule is one line for every
    // owned variable, including the HRX module beside the server.
    for (const std::string& e : l.env) {
        const auto eq = e.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = e.substr(0, eq);
        if (!std::getenv(key.c_str())) env[key] = e.substr(eq + 1);
    }
    for (const std::string& e : l.env_override) {
        const auto eq = e.find('=');
        if (eq == std::string::npos) continue;
        env[e.substr(0, eq)] = e.substr(eq + 1);
    }
    if (o.print_backend_env) {
        // --print-backend-env: the same environment as NAME=VALUE lines, for a caller that starts the
        // backend with an argv of its own (lemonade-hrx: stock Lemonade's HRX recipe, docs/lemonade.md)
        for (const auto& [key, value] : env.items()) std::printf("%s=%s\n", key.c_str(), value.get<std::string>().c_str());
        return 0;
    }
    json out = json::object();
    out["device"] = l.device;
    out["port"] = l.port;
    out["argv"] = argv;
    out["env"] = env;
    // engine#3849: the one-hop plan names who serves it, so lemond's log says it too (never counted native)
    if (!l.through.empty()) out["served_through"] = json::parse(l.through);
    // a chat backend on HRX: the request Lemonade sends before it marks the model loaded (warmup_wanted). Not for a
    // served-through backend: the warm-up builds HRX programs, and Lemonade's Vulkan llama-server has none.
    if (o.role.empty() && warmup_wanted(l.device) && l.through.empty()) {
        json warmups = warmup_requests(l.mtp);
        if (!warmups.empty()) {  // ONEBIT_WARMUP=spec on a backend that does not speculate selects none of them
            out["warmup"]  = warmups[0];
            out["warmups"] = std::move(warmups);
        }
    }
    std::printf("%s\n", out.dump().c_str());
    return 0;
}

// The backend's first request after a load pays a one-time cost that is not its steady state. Measured on
// Qwen3.8-27B (engine main, three fresh loads): request 1 decoded 5 % slower than requests 2-3 (11.72-11.75
// against 12.41-12.46 tok/s) and prefilled 20 % slower (869-945 against 714-733 ms); on Qwen3-4B with a cold
// model file request 1 decoded 23 % slower (54.67 against 71-72 tok/s). It is not llama.cpp's warmup
// (--no-warmup changes nothing), not the GPU ramping (9 s of GPU load before the first request changes
// nothing) and not prompt caching (measured with cache_prompt off): it is HRX's per-shape command-program
// build and the first touch of that shape's buffers, paid by whichever request uses the shape first.
// One synthetic request here moves that cost to load time: with it, the first measured request on the 27B
// decoded 12.47 tok/s, the same as the later ones. Only the decode shape and this prompt length are covered;
// a client prompt of another length still builds its own prefill program once (~130-200 ms on the 27B).
// HRX only, and ONEBIT_NO_WARMUP=1 turns it off.
static void warm_backend(int port, const std::string& device, bool speculative) {
    if (!warmup_wanted(device)) {
        return;
    }
    httplib::Client c("127.0.0.1", port);
    c.set_connection_timeout(5);
    c.set_read_timeout(600);
    for (const auto & w : warmup_requests(speculative)) {
        const std::string path = w["path"].get<std::string>();
        const auto t0 = std::chrono::steady_clock::now();
        const auto r  = c.Post(path, w["body"].dump(), "application/json");
        const long ms = (long) std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        if (!r || r->status != 200) {
            std::fprintf(stderr, "1bit serve: warm-up request %s on port %d failed (%d)\n", path.c_str(), port,
                         r ? r->status : -1);
        } else {
            std::fprintf(stderr, "1bit serve: warm-up request %s on port %d took %ld ms\n", path.c_str(), port, ms);
        }
    }
}

#if defined(ONEBIT_LAYA) && !defined(_WIN32)
// The text Laya decides a --laya-models request on: the last user message (each game step is its own
// decision; the system prompt is the same on every one), or a completion's prompt.
std::string last_user_text(const json& body) {
    if (body.contains("prompt") && body["prompt"].is_string()) return body["prompt"].get<std::string>();
    if (!body.contains("messages") || !body["messages"].is_array()) return "";
    for (auto it = body["messages"].rbegin(); it != body["messages"].rend(); ++it) {
        const json& m = *it;
        if (!m.is_object() || !m.contains("role") || !m["role"].is_string() || m["role"].get<std::string>() != "user") continue;
        if (!m.contains("content")) return "";
        const json& c = m["content"];
        if (c.is_string()) return c.get<std::string>();
        std::string out;
        if (c.is_array())
            for (const auto& part : c)
                if (part.is_object() && part.value("type", "") == "text") out += (out.empty() ? "" : "\n") + part.value("text", "");
        return out;
    }
    return "";
}

// --laya-models FILE (docs/laya-models.md): several models behind one port. Each table row is its own
// `1bit serve -m <model> --device <device>` child (so the NPU and HRX routes are exactly what they are
// alone); a request with any model name that is not a row's alias (`auto` by convention) is classified
// by Laya with the table's own question, and the class's row answers it. The decision is in the
// reply's X-1bit-Route* headers, its `route` object (non-streamed), GET /v1/route/decisions and /metrics.
int serve_models(const Options& o) {
    if (!o.model.empty()) throw std::runtime_error("--laya-models names its models in the table; drop -m");
    if (o.pm || !o.role.empty() || !o.embed.empty() || !o.rerank.empty())
        throw std::runtime_error("--laya-models does not combine with --pm, --embedding/--reranking, --embed or --rerank");
    if (o.device != "auto") throw std::runtime_error("--laya-models: each row names its device; drop --device");
    if (o.print_backend) return serve_only("--laya-models routes each request in serve");
    const onebit::laya::ModelTable table = onebit::laya::load_model_table(o.laya_models);
    std::unique_ptr<onebit::laya::Scorer> scorer;
#if defined(__linux__)
    std::unique_ptr<LayaDaemon> laya_daemon;
    start_laya_scorer(o, ", models " + o.laya_models, scorer, laya_daemon);
#else
    start_laya_scorer(o, ", models " + o.laya_models, scorer);
#endif
    const std::vector<onebit::laya::ModelRow> rows = table.backends();
    std::string self;
    {
        std::error_code ec;
        self = fs::read_symlink("/proc/self/exe", ec).string();
        if (ec || self.empty()) throw std::runtime_error("--laya-models: cannot find this binary (/proc/self/exe)");
    }
    struct Backend {
        onebit::laya::ModelRow row;
        int port = 0;
        std::vector<std::string> argv;
    };
    std::vector<Backend> backends;
    for (const auto& r : rows) {
        if (!fs::exists(r.model)) throw std::runtime_error("--laya-models: " + r.alias + ": no such model " + r.model);
        if (!r.bin.empty() && !fs::exists(r.bin)) throw std::runtime_error("--laya-models: " + r.alias + ": no such binary " + r.bin);
        Backend b;
        b.row = r;
        // engine#3130 (part 2): ask the child for the port it bound instead of choosing one here and releasing it before
        // the child can take it (free_port()'s release-then-bind race, engine#1070). The child prints it on its own
        // readiness line, which Child learns (parse_backend_ready_port) and wait_ready() polls.
        b.port = 0;
        b.argv = {r.bin.empty() ? self : r.bin, "serve", "-m", r.model, "--device", r.device, "--port", std::to_string(b.port),
                  "--host", "127.0.0.1", "--alias", r.alias};
        b.argv.insert(b.argv.end(), r.args.begin(), r.args.end());
        if (o.reasoning_budget >= 0)
            b.argv.insert(b.argv.end(), {"--reasoning-budget", std::to_string(o.reasoning_budget)});
        backends.push_back(std::move(b));
    }
    std::fprintf(stderr, "1bit serve: laya-models: %zu classes, %zu backends (%s)\n", table.classes.size(), backends.size(),
                 o.laya_models.c_str());
    for (const auto& [cls, r] : table.rows)
        std::fprintf(stderr, "1bit serve: laya-models: %s -> %s on %s\n", cls.c_str(), r.alias.c_str(), r.device.c_str());

    std::atomic<bool> ready{false};
    ServeMetrics metrics("laya-models");
    Lifecycle lifecycle("laya-models");
    RouteLog log;
    httplib::Server srv;
    install_request_guard(srv, o.host);
    std::vector<std::unique_ptr<Child>> children;
    std::mutex scorer_mu, cache_mu;
    std::unordered_map<std::string, onebit::laya::RequestClass> cache;  // state -> class
    std::deque<std::string> cache_order;
    std::vector<std::atomic<int>> inflight(backends.size());

    auto health = [&](const httplib::Request&, httplib::Response& res) {
        if (!ready) {
            res.status = 503;
            res.set_content(R"({"status":"loading"})", "application/json");
            return;
        }
        for (const auto& c : children)
            if (!c->alive()) {
                res.status = 503;
                res.set_content(json{{"status", "error"}, {"error", "backend on port " + std::to_string(c->port()) + " exited"}}.dump(),
                                "application/json");
                return;
            }
        res.set_content(R"({"status":"ok"})", "application/json");
    };
    srv.Get("/health", health);
    srv.Get("/v1/health", health);
    srv.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        json data = json::array({{{"id", "auto"}, {"object", "model"}, {"owned_by", "1bit"}, {"device", "laya"}}});
        for (const auto& b : backends)
            data.push_back({{"id", b.row.alias}, {"object", "model"}, {"owned_by", "1bit"}, {"device", b.row.device}});
        res.set_content(json{{"object", "list"}, {"data", data}}.dump(), "application/json");
    });
    srv.Get("/v1/route/table", [&](const httplib::Request&, httplib::Response& res) {
        json classes = json::array();
        for (const auto& [cls, desc] : table.classes) {
            const auto& r = *table.row_for(cls);
            classes.push_back({{"class", cls}, {"description", desc}, {"model", r.alias}, {"device", r.device}});
        }
        res.set_content(json{{"question", table.question}, {"default", table.fallback},
                             {"min_confidence", table.min_confidence}, {"classes", classes}}.dump(), "application/json");
    });
    srv.Get("/v1/route/decisions", [&](const httplib::Request& q, httplib::Response& res) {
        long since = 0;
        size_t limit = 100;
        try {
            if (q.has_param("since")) since = std::stol(q.get_param_value("since"));
            if (q.has_param("limit")) limit = size_t(std::max(1L, std::min(512L, std::stol(q.get_param_value("limit")))));
        } catch (const std::exception&) {
            res.status = 400;
            res.set_content(R"({"error":{"message":"since and limit are integers"}})", "application/json");
            return;
        }
        res.set_content(log.recent(since, limit).dump(), "application/json");
    });
    srv.Get("/metrics", [&](const httplib::Request&, httplib::Response& r) {
        // engine#3743: then each backend's loom-serve series (its draft counters among them), which the child's own
        // /metrics carries one hop down (route_log.h backend_loom_series); only once every backend is up and its port known
        std::vector<std::pair<std::string, std::string>> bodies;
        if (ready)
            for (const auto& b : backends) {
                if (b.port <= 0) continue;   // the laya table has no in-process arm: every row here is a child
                httplib::Client c("127.0.0.1", b.port);
                c.set_connection_timeout(1);
                c.set_read_timeout(3);
                if (auto br = c.Get("/metrics"); br && br->status == 200) bodies.emplace_back(b.row.alias, br->body);
            }
        r.set_content(metrics.render(lifecycle) + log.render() + onebit::backend_loom_series(bodies),
                      "text/plain; version=0.0.4; charset=utf-8");
    });
    auto post = [&](const httplib::Request& q, httplib::Response& r) {
        if (!ready) {
            r.status = 503;
            r.set_content(R"({"error":{"message":"models are loading"}})", "application/json");
            return;
        }
        RouteDecision d;
        d.id = log.next_id();
        d.t_unix = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        const json body = json::parse(q.body, nullptr, false);
        if (!body.is_object()) {
            r.status = 400;
            r.set_content(R"({"error":{"message":"request body is not JSON"}})", "application/json");
            return;
        }
        d.stream = body.value("stream", false);
        const std::string asked = body.contains("model") && body["model"].is_string() ? body["model"].get<std::string>() : "";
        const onebit::laya::ModelRow* row = table.by_alias(asked);
        if (row) {
            d.cls = "pinned";
        } else {
            const std::string state = last_user_text(body);
            d.state = bounded_state(state, d.state_len);   // the log carries what was classified (#1313)
            onebit::laya::RequestClass cls;
            {
                std::lock_guard<std::mutex> lock(cache_mu);
                if (const auto c = cache.find(state); c != cache.end()) {
                    cls = c->second;
                    d.cached = true;
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (!d.cached) {
                std::lock_guard<std::mutex> lock(scorer_mu);  // the scorer is not reentrant
#if defined(__linux__)
                if (laya_daemon) cls = classify_table_gguf(*laya_daemon, table, state);
                else
#endif
                cls = onebit::laya::classify_with_table(*scorer, table, state);
            }
            d.router_ms = d.cached ? 0.0 : std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (cls.label.empty()) {
                r.status = 502;
                r.set_content(R"({"error":{"message":"laya routing failed"}})", "application/json");
                return;
            }
            if (!d.cached) {
                std::lock_guard<std::mutex> lock(cache_mu);
                if (cache.size() >= 4096) {
                    cache.erase(cache_order.front());
                    cache_order.pop_front();
                }
                if (cache.emplace(state, cls).second) cache_order.push_back(state);
            }
            d.laya_class = cls.label;
            d.confidence = cls.confidence;
            if (table.size_gated(state)) {
                // the gate decides by size alone: min_confidence is for Laya's answers
                d.cls = cls.label;
                row = table.row_for(cls.label);
            } else {
                row = &table.pick(cls.label, cls.confidence, &d.cls);
            }
        }
        const size_t i = table.backend_index(*row);
        d.model = row->alias;
        d.device = row->device;
        char route_hdr[160], ms_hdr[32];
        std::snprintf(route_hdr, sizeof route_hdr, "%s %.2f %s", d.cls.c_str(), d.confidence, d.device.c_str());
        std::snprintf(ms_hdr, sizeof ms_hdr, "%.1f", d.router_ms);
        std::fprintf(stderr, "1bit serve: laya-models: #%ld %s -> %s | %s %.1f ms\n", d.id, route_hdr, d.model.c_str(),
                     d.cls == "pinned" ? "pinned" : d.cached ? "cached" : "classified", d.router_ms);
        auto held = std::make_shared<InFlight>(&inflight[i]);
        const auto t_req = std::chrono::steady_clock::now();
        forward(backends[i].port, held, -1, d.model, false, "", o.precise, q, r);
        r.set_header("X-1bit-Route", route_hdr);  // class, Laya confidence, device (the --laya format)
        r.set_header("X-1bit-Route-Model", d.model);
        r.set_header("X-1bit-Route-Ms", ms_hdr);
        r.set_header("X-1bit-Route-Id", std::to_string(d.id));
        if (!d.stream) {
            d.status = r.status;
            d.request_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req).count();
            read_reply_stats(r.body, d);
            json out = json::parse(r.body, nullptr, false);
            if (out.is_object()) {
                json route = {{"id", d.id}, {"class", d.cls}, {"laya_class", d.laya_class}, {"confidence", d.confidence},
                              {"model", d.model}, {"device", d.device}, {"router_ms", d.router_ms}, {"cached", d.cached},
                              {"request_ms", d.request_ms}};
                out["route"] = route;
                r.set_content(out.dump(), "application/json");
            }
        }
        log.add(d);
    };
    srv.Post("/v1/chat/completions", post);
    srv.Post("/v1/completions", post);
    // llama.cpp's own path for the same handler, exactly as /embeddings and /rerank are registered beside their /v1
    // forms below. Two things depend on it: the short and spec warm-ups post here (engine#2853 -- they were 404ing
    // against a server that never had the route, so the warm-up they promise moved nothing), and a client written
    // for llama-server uses it.
    srv.Post("/completion", post);

    // --port 0 means "whatever the kernel gives me", and this is the only place that knows which port that was. cpp-httplib's
    // bind_to_port() answers bool; the port comes back from bind_to_any_port(), which is the same bind_internal(host, 0, ...)
    // path. Tests use it so that nothing picks a port and releases it before serve binds (the release-then-bind race behind
    // engine #1444/#1485).
    const int bound_port = o.port == 0 ? srv.bind_to_any_port(o.host) : (srv.bind_to_port(o.host, o.port) ? o.port : -1);
    if (bound_port < 0)
        throw std::runtime_error("cannot listen on " + o.host + ":" + std::to_string(o.port));
    std::thread listener([&] { srv.listen_after_bind(); });
    struct Stop {
        httplib::Server& s;
        std::thread& t;
        ~Stop() { s.stop(); if (t.joinable()) t.join(); }
    } stop{srv, listener};
    struct sigaction sa{};
    sa.sa_handler = on_stop_signal;
    ::sigaction(SIGTERM, &sa, nullptr);
    ::sigaction(SIGINT, &sa, nullptr);
    auto line = [&metrics](const std::string& l) { metrics.backend_line(l); };
    for (const auto& b : backends) {
        std::fprintf(stderr, "1bit serve: laya-models: starting %s on %s (port %d%s%s)\n", b.row.alias.c_str(), b.row.device.c_str(),
                     b.port, b.row.bin.empty() ? "" : ", ", b.row.bin.c_str());
        children.push_back(std::make_unique<Child>(b.argv, std::vector<std::string>{}, b.port, "/health", line));
    }
    for (size_t i = 0; i < children.size(); ++i) {
        if (!children[i]->wait_ready(std::chrono::seconds(900), g_stop)) {
            if (g_stop) return 0;
            std::fprintf(stderr, "1bit serve: laya-models: %s did not become ready\n", backends[i].row.alias.c_str());
            return 1;
        }
        // engine#3130 (part 2): this launch passed `--port 0`, so the row's port is the one the child printed, not the 0
        // it was started with -- every forward below reads `backends[i].port`.
        backends[i].port = children[i]->port();
    }
    ready = true;
    lifecycle.count_start();
    std::fprintf(stderr, "1bit serve: ready on http://%s:%d (laya-models: model auto is routed per request)\n", o.host.c_str(),
                 bound_port);
    auto all_alive = [&] {
        for (auto& c : children) if (!c->alive()) return false;
        return true;
    };
    while (all_alive() && !g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(200));
    if (!g_stop) {
        for (size_t i = 0; i < children.size(); ++i)
            if (!children[i]->alive())
                std::fprintf(stderr, "1bit serve: laya-models: %s exited (%s)\n", backends[i].row.alias.c_str(),
                             children[i]->exit_text().c_str());
        return 1;
    }
    return 0;
}
#endif

// engine#3849 "never silent" (review of #4695): --through llamacpp is honoured for exactly one case -- one plain GGUF
// chat model on --device auto, hrx or cpu -- and refused by name everywhere else, instead of the flag being dropped
// by a route that never asks for it (an NPU directory, a Loom card, --laya, --pm, a RAG role or server, laya-models).
// `package_ok`: before run_serve resolves a genai package to its GGUF, a package directory is still a GGUF to come.
void refuse_unserved_through(const Options& o, bool package_ok) {
    if (o.through.empty()) return;
    // cl-review of #4695 at d4c9a236: the two ask opposite things; through_wanted read --through first and dropped
    // --native-only without a word
    if (o.native_only)
        throw std::runtime_error("--through llamacpp and --native-only contradict each other: --native-only refuses "
                                 "what is not native, --through asks for the fallback. Pass one (engine#3849).");
    std::string why;
    const bool gguf = fs::path(o.model).extension() == ".gguf";
    if (o.device != "auto" && o.device != "hrx" && o.device != "cpu") why = "--device " + o.device + " is not a GGUF route";
    else if (!o.laya_models.empty()) why = "--laya-models routes among several models";
    else if (o.laya_auto || !o.laya_model.empty()) why = "--laya routes each request among devices";
    else if (o.pm) why = "--pm runs its own tool loop";
    else if (!o.role.empty()) why = "--" + o.role + " serves the model in a RAG role";
    else if (!o.embed.empty() || !o.rerank.empty()) why = "--embed/--rerank run more servers behind serve";
    else if (!gguf && !(package_ok && genai::is_package(o.model))) why = o.model + " is not a .gguf file";
    if (!why.empty())
        throw std::runtime_error("--through llamacpp serves one plain GGUF chat model on --device auto, hrx or cpu: " +
                                 why + ". Refused rather than ignored (engine#3849, docs/serve.md \"Served through Lemonade\").");
}

int serve_child(const Options& given) {
    Options o = given;
    refuse_unserved_through(o, false);
    if (hadamard_q4_0(o.model))
        throw std::runtime_error(o.model + " is an H32 file (onebit.hadamard_q4_0, a Hadamard-rotated Q4_0): the engine "
                                 "dropped that format; use the model's UD-Q4_K_XL (or another standard) GGUF instead");
    if (o.device == "auto" && o.parallel > 1 && delta_net_arch(gguf_architecture(o.model)) &&
        auto_gguf_device(o) == "hrx") {
        // One slot on HRX0 for a gated delta-net model on the auto path, said aloud -- but the reason is no longer
        // "no multi-sequence kernel": the fork's matcher accepts up to 8 sequences at the pin and the Loom kernel
        // declares more, so this clamp is what limits it. Kept until the engine path is measured at >1 slot
        // (engine#3125); --device cpu still honors --parallel.
        std::fprintf(stderr, "1bit serve: --parallel %d on %s: HRX0 is served with one slot (the gated delta-net "
                             "matcher takes up to 8 sequences at the pin, so this clamp is the limiter); "
                             "--device cpu keeps --parallel %d\n",
                     o.parallel, gguf_architecture(o.model).c_str(), o.parallel);
        o.parallel = 1;
    }
    if (prism_ternary_types(o.model) && !prism_hadamard(o.model)) {
        // PQ2_0 / PTQ1_0 without a rotation (e.g. Ternary-Bonsai-1.7B): only the HRX build reads the types
        if (o.device == "auto") o.device = "hrx";
        if (o.device != "hrx")
            throw std::runtime_error(o.model + " stores PrismML's ternary types: it runs on --device hrx, or convert it "
                                     "with tools/ternary_to_q4_0.py (the same weights as Q4_0), docs/hrx.md");
        if (o.laya_auto || !o.laya_model.empty())
            throw std::runtime_error("--laya routes among devices; a file in PrismML's ternary types runs on hrx only");
        std::fprintf(stderr, "1bit serve: %s stores PrismML's ternary types: HRX route\n", o.model.c_str());
    }
    if (prism_hadamard(o.model)) {
        // a rotated file has one route: our llama.cpp on HRX, which rotates the activations
        if (o.device == "auto") o.device = "hrx";
        if (o.device != "hrx")
            throw std::runtime_error(o.model + " is Hadamard-folded (prism.hadamard): it runs on --device hrx only, docs/hrx.md");
        if (o.laya_auto || !o.laya_model.empty())
            throw std::runtime_error("--laya routes among devices; a Hadamard-folded file runs on hrx only");
        std::fprintf(stderr, "1bit serve: %s is Hadamard-folded (prism.hadamard): HRX route\n", o.model.c_str());
    }
    if (onebp_file(o.model)) {
        // 1BP was retired 29 Nov 2026: a 1BP package has no route. Say that, with the way out, instead of
        // letting llama.cpp fail on the magic.
        throw std::runtime_error(o.model + " is a 1BP package: 1BP was retired 29 Nov 2026; models are GGUF or "
            "Loom packages. Convert the model to GGUF and serve it on --device hrx (docs/serve.md)");
    }
    if (o.print_backend) {
        // --print-backend (docs/serve.md, "One hop from Lemonade"): only a lone llama-server can be
        // started by Lemonade itself; these need serve in the request path
        if (o.device == "hybrid") return serve_only("--device hybrid hands each prompt's KV to llama-server in serve");
        if (o.pm) return serve_only("--pm runs its tool loop in serve");
        if (o.laya_auto || !o.laya_model.empty()) return serve_only("--laya routes each request in serve");
        if (!o.embed.empty() || !o.rerank.empty()) return serve_only("--embed and --rerank run more servers behind serve");
    }
    // --pm (docs/pm.md): the model is the Project Manager. Its chat completions run the tool loop
    // in app/pm.cpp against the one backend; the experts are Lemonade's models, reached by URL.
    pm::Config pm_cfg;
    // --pm-router (docs/pm.md, "Routing with Laya"): "laya" asks the engine's Laya router which
    // expert a request fits, before the PM's first round. The default, and any unset value, stays
    // the PM's own choice, so --pm alone behaves exactly as before.
    const bool pm_laya = o.pm && o.pm_router == "laya";
    if (o.pm) {
        if (o.laya_auto || (!o.laya_model.empty() && !pm_laya))
            throw std::runtime_error("--pm does not combine with --laya: the Project Manager routes among models, Laya among devices");
        if (!o.role.empty()) throw std::runtime_error("--pm does not combine with --embedding/--reranking");
        pm_cfg = pm::load_config(o.pm_experts, o.lemonade_url);
        pm_cfg.router = pm::parse_router(o.pm_router);
        pm_cfg.spawn_url = o.pm_spawn_url;
        // The plan executor (app/pm_plan.cpp): a request carrying `plan` runs it instead of the tool loop.
        pm_cfg.plan.roster = o.pm_plan_roster;
        pm_cfg.plan.log_dir = o.pm_plan_log;
        if (!o.pm_plan_workdir.empty()) pm_cfg.plan.workdir = o.pm_plan_workdir;
        if (!o.pm_plan_allow.empty()) {
            std::stringstream in(o.pm_plan_allow);
            std::string item;
            while (std::getline(in, item, ',')) {
                const size_t a = item.find_first_not_of(" \t");
                const size_t b = item.find_last_not_of(" \t");
                if (a == std::string::npos) continue;
                pm_cfg.plan.allow.push_back(item.substr(a, b - a + 1));
            }
            if (pm_cfg.plan.allow.empty())
                throw std::runtime_error("--pm-plan-allow: \"" + o.pm_plan_allow +
                                         "\" names no command (a comma-separated list, e.g. \"ctest,git,python3\")");
        }
    } else if (!o.pm_router.empty() || !o.pm_plan_roster.empty() || !o.pm_plan_log.empty() ||
               !o.pm_plan_workdir.empty() || !o.pm_plan_allow.empty()) {
        if (!o.pm_router.empty()) throw std::runtime_error("--pm-router needs --pm");
        throw std::runtime_error("--pm-plan-* needs --pm: it configures the plan executor that --pm runs");
    }
    std::vector<Launch> backends;
    nlohmann::json     route_json;   // GET /v1/route: the --route-order decision as data (owner 12-12, P1)
    std::optional<loom::RouteFacts> route_facts;  // what the box can run, computed with or without the flag
    // --laya / --laya-model with --device auto (RFC #186): Laya classifies each conversation
    // (code, prose, short, long_doc; laya/route.h) and the route policy (config/route-policy.json
    // or --route-policy) maps the class to one of the devices this build can run the .gguf on.
    // A device's backend starts when it is first picked (one model is not loaded on every
    // device at once). Opt-in: the built-in policy sends every class to HRX (the engine's one GPU
    // route); a row changes only with a measured net gain.
    // An explicit CPU route needs no accelerators to decide admission or print its plan.
    // A live server still measures every device for /v1/route after admission succeeds.
    const bool defer_device_probe = o.device == "cpu" && o.route_order.empty();
    std::string vulkan_description, cuda_description, metal_description;
    const auto probe_devices = [&](loom::RouteFacts& facts) {
        // P3 (owner ruling 12-15 10:00, RFC #213): the Vulkan fact is measured, not asserted. A ggml-vulkan module
        // beside the binary means the route CAN run. It is NOT ranked for default traffic until its measured tok/s +
        // same-top-1 row lands ("each route is earned"), so `vulkan_earned` follows the operator naming the route in
        // --route-order, not the module's presence.
        facts.vulkan_module = ggml_vulkan_module_present();
        facts.vulkan        = ggml_vulkan_backend_available(&vulkan_description);
        // engine#4980: an Intel Arc device is the one family with a measured row, so the route is earned for it
        // without the operator naming it; every other Vulkan device keeps the 12-15 rule (named, or not ranked).
        facts.vulkan_earned = facts.vulkan && loom::vulkan_earned_for_device(vulkan_description);
        facts.cuda_module   = ggml_cuda_module_present();
        facts.cuda          = ggml_cuda_backend_available(&cuda_description);
        // engine#3883 P4: NVIDIA is the family with a measured >= 95 % row (loom::cuda_earned_for_device).
        facts.cuda_earned   = facts.cuda && loom::cuda_earned_for_device(cuda_description);
        // P5 (engine#3883 route 5): the Metal fact is measured the same way as P3/P4 -- the module beside the
        // binary, then whether it registered a device. `available.metal` in /v1/route reads this, and #4472's
        // arm 5a stops refusing once it can.
        facts.metal_module  = ggml_metal_module_present();
        facts.metal         = ggml_metal_backend_available(&metal_description);
        // engine#3883 P5: Apple M-series is the family with a measured >= 95 % row (loom::metal_earned_for_device).
        facts.metal_earned  = facts.metal && loom::metal_earned_for_device(metal_description);
#if defined(ONEBIT_LLAMA_HRX_DL) && defined(ONEBIT_HRX_SERVER)
        // The package also ships the HRX server on hosts without an AMD GPU.
        // Rank HIP only if the colocated module registered a device (#3883).
        // A child-only build has no such roster, so keep its server check.
        if (facts.hip) {
            const auto self = onebit_self_executable_path();
            std::error_code ec;
            if (!self.empty() && fs::exists(self.parent_path() / ggml_module_file_name("hrx"), ec)) {
                onebit::onebit_llama_backends_ready();
                facts.hip = onebit::onebit_llama_has_device("HRX");
            }
        }
#endif
    };
    const bool laya = (!o.laya_model.empty() || o.laya_auto) && o.device == "auto" && !o.pm;
#ifdef ONEBIT_LAYA
    std::unique_ptr<onebit::laya::Scorer> scorer;
#if defined(__linux__)
    std::unique_ptr<LayaDaemon> laya_daemon;
#endif
    std::vector<std::string> laya_devices;
    onebit::laya::RoutePolicy policy;
    // --pm-router laya shares the scorer with the device router: same checkpoint, same
    // classify_request (laya/route.cpp), one instance.
    if (laya || pm_laya) {
        if (laya && !o.role.empty())
            throw std::runtime_error("--laya does not combine with --embedding/--reranking");
        if (laya) policy = onebit::laya::load_route_policy(o.route_policy);
        // the route policy is the device router's; --pm-router laya only uses the classifier
        const std::string policy_note = laya ? (o.route_policy.empty() ? ", policy built in" : ", policy " + o.route_policy) : "";
#if defined(__linux__)
        start_laya_scorer(o, policy_note, scorer, laya_daemon);
#else
        start_laya_scorer(o, policy_note, scorer);
#endif
        if (laya) {
            for (const std::string& dev : gguf_devices()) {
                try {
                    // engine#3130: a `--laya` child is llama-server on every branch of launch_for (`gguf_devices()` is
                    // hrx/cpu only), so it cannot tell us the port it bound and keeps free_port() -- a llama-server
                    // handed `--port 0` is what engine#3171's refusal refuses. The rail that does pass `--port 0` to our
                    // own serve is `--laya-models`, which reads the port back once the child is ready (engine#3168).
                    // An earlier version of this line read /proc/self/exe and passed 0 whenever this process could be
                    // resolved; that branch never fired, so it is deleted rather than repaired (engine#3130).
                    backends.push_back(launch_for(o, dev, free_port()));
                    laya_devices.push_back(dev);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "1bit serve: laya: %s is not a candidate: %s\n", dev.c_str(), e.what());
                }
            }
            if (backends.empty()) throw std::runtime_error("laya: no device in this build can run " + o.model);
        }
        if (pm_laya) {
            // The PM's router: one Laya decision per request, timed for the reply's `pm.routing`.
            // The GGUF scorer when serve has one (25 ms a decision), else the C++ scorer on the
            // safetensors (a few hundred); both answered by the same classify_request.
#if defined(__linux__)
            if (laya_daemon) {
                LayaDaemon* d = laya_daemon.get();
                pm_cfg.classify = [d](const std::string& state, pm::RouteHint& out) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const onebit::laya::RequestClass c = classify_request_gguf(*d, state);
                    out.ms = long(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
                    out.label = c.label;
                    out.confidence = c.confidence;
                    return !c.label.empty();
                };
            }
#endif
            if (!pm_cfg.classify) {
                onebit::laya::Scorer* s = scorer.get();
                pm_cfg.classify = [s](const std::string& state, pm::RouteHint& out) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const onebit::laya::RequestClass c = onebit::laya::classify_request(*s, state);
                    out.ms = long(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
                    out.label = c.label;
                    out.confidence = c.confidence;
                    return !c.label.empty();
                };
            }
        }
    }
#else
    if (pm_laya) throw std::runtime_error("--pm-router laya is not part of this build (-DONEBIT_LAYA=ON, docs/laya.md)");
    if (laya) throw std::runtime_error("--laya-model is not part of this build (-DONEBIT_LAYA=ON, docs/laya.md)");
#endif
    if (laya) {
        // the candidates are prepared above
    } else if (!o.role.empty()) {
        // The model is an embedding or reranking model (Lemonade loads them as models of their
        // own). The NPU Loom route is opt-in (ONEBIT_LOOM_EMBED=1) and only for --embedding: the
        // card's own embedding service runs on loom-serve/xdna. Everything else stays llama-server
        // on the device asked for, in that role; an input is one pass, so the batch covers the context.
        refuse_removed_device(o.device);
        std::string card, card_id, card_preset, card_why;
        const bool is_card = o.role == "embedding" &&
                             loom_embedding_card_path(o.model, card, card_id, card_preset, card_why);
        if (is_card && loom_embed_enabled() && o.device != "auto" && o.device != "npu")
            throw std::runtime_error("a Loom embedding card runs on --device npu (or auto), not " + o.device);
        const bool card_ok = is_card && loom_embed_enabled() && (o.device == "auto" || o.device == "npu");
        if (card_ok) {
            if (o.print_backend) return serve_only("--embedding of a Loom card runs loom-serve behind serve");
            if (o.reasoning_budget >= 0)
                throw std::runtime_error("--reasoning-budget: --embedding of a Loom card has no thinking block to "
                                         "budget; drop --reasoning-budget");
            Launch l;
            l.device = "npu embedding";
            l.loom = true;
            l.port = free_port();
            l.loom_model = card_id;
            l.ready_path = "/v1/status";
            l.argv = {default_loom_serve(o), "--model=" + card, "--device=xdna://0?columns=8",
                      loom_listen_arg(l.port), "--pool_backing=fixed", "--workers=4"};
            if (!card_preset.empty()) l.argv.push_back("--preset=" + card_preset);
            std::fprintf(stderr, "1bit serve: %s on npu (loom-serve card %s, model %s)\n", o.model.c_str(), card.c_str(),
                         card_id.c_str());
            backends.push_back(std::move(l));
        } else {
            const std::string dev = o.device == "auto" ? rag_device(o) : o.device;
            if (dev != "hrx" && dev != "cpu")
                throw std::runtime_error("--" + o.role + " runs on llama-server devices (hrx, cpu), not " + dev);
            if (!o.mtp.empty() || !o.dflash.empty())
                throw std::runtime_error("--" + o.role + " does not combine with --mtp or --dflash");
            Launch l = launch_for(o, dev, o.print_backend ? o.port : free_port());
            const std::string batch = std::to_string(o.ctx_size > 0 ? o.ctx_size : 8192);
            // A decision model takes no llama.cpp flag: the backend reads <arch>.decision.type off the GGUF and opens
            // /v1/systemone by itself (tools/server/server-decision.cpp), so only the pooled roles pass their name on.
            if (o.role != "systemone") l.argv.push_back("--" + o.role);
            for (const std::string& a : {std::string("-b"), batch, std::string("-ub"), batch}) l.argv.push_back(a);
            l.device = dev + " " + o.role;
            backends.push_back(std::move(l));
        }
    } else {
        // the Loom GPU route: this model has an entry in config/loom-routes.json (it passed the gate)
        // engine#3849: an explicit --through is the operator's choice, so the Loom route is not tried for it
        auto loom_launch = o.through.empty() ? loom_launch_for(o, o.print_backend ? o.port : free_port())
                                             : std::optional<Launch>{};
        // --route-order (owner 12-12, P1): the one binary tries Loom, then HIP through HRX, then Vulkan, then the
        // CPU, and this flag restates the order so a route can be measured against another from the same binary.
        // Facts come from what this box actually has: the Loom match above, the build's HRX server, whether a
        // ggml-vulkan module sits beside the binary (and whether the operator ranked it), and a CPU that cannot fail. The winning route and every route skipped before it go
        // on one line, so a fallback is auditable instead of inferred from the absence of a message.
        std::optional<loom::RouteKind> route_chosen;
        // The facts are knowable without --route-order and GET /v1/route answers them in that case too (#4365
        // review: `available` may be reported when it was computed, never as four guesses).
        loom::RouteFacts facts;
        facts.loom   = loom_launch.has_value();
        facts.hip    = auto_gguf_device(o) == "hrx";
        if (!defer_device_probe) probe_devices(facts);
        route_facts  = facts;
        if (!o.route_order.empty()) {
            std::vector<loom::RouteKind> order;
            std::string route_err;
            if (!loom::parse_route_order(o.route_order, order, route_err)) throw std::runtime_error(route_err);
            // Naming a route in an EXPLICIT order selects it; the built-in order (`auto`, empty or whitespace-only)
            // names nothing, so there a route is ranked only where its device family earned it (above). Review on
            // #4993: `--route-order " "` parsed as auto and used to earn every route in it.
            facts.vulkan_earned = facts.vulkan_earned ||
                                  loom::route_order_names(o.route_order, loom::RouteKind::Vulkan);
            facts.cuda_earned   = facts.cuda_earned ||
                                  loom::route_order_names(o.route_order, loom::RouteKind::Cuda);
            facts.metal_earned  = facts.metal_earned ||
                                  loom::route_order_names(o.route_order, loom::RouteKind::Metal);
            const loom::RouteDecision d = loom::pick_route(order, facts);
            // BACKLOG 364's rule: refuse before the route line is printed, so a command that never ran does not leave
            // `route order X -> metal` in the log. The in-process routes serve a narrower surface (review on #4995).
            if (d.kind == loom::RouteKind::Vulkan || d.kind == loom::RouteKind::Cuda || d.kind == loom::RouteKind::Metal)
                refuse_inproc_unsupported(o, loom::route_kind_name(d.kind));
            std::fprintf(stderr, "1bit serve: route order %s -> %s\n", o.route_order.c_str(), d.why.c_str());
            route_chosen = d.kind;
            route_json   = loom::route_decision_json(order, facts, d, o.route_order);
        }
        if (loom_launch && (!route_chosen || *route_chosen == loom::RouteKind::Loom)) {
            backends.push_back(std::move(*loom_launch));
        } else {
            std::string dev = route_chosen ? route_device(*route_chosen)
                                           : (o.device == "auto" ? auto_gguf_device(o) : o.device);
            // engine#4980: with no --route-order, `auto` on a box whose GPU is an Intel Arc used to mean "hrx" in an
            // HRX build (there is no AMD device to run it) or "cpu" otherwise -- 6.3 tok/s on an 8B where the earned
            // Vulkan route measured 67.0. The default order already ranks HIP above Vulkan, so HRX keeps the GPU
            // whenever it registered a device; the roster is asked only once the Intel device is known, so an AMD
            // box (no earned Vulkan device) pays nothing for this and is decided exactly as before.
            // engine#3883 P4: CUDA takes the same switch for an NVIDIA device, ranked after Vulkan as in the default
            // order (Loom > HIP > Vulkan > CUDA > CPU): an earned Intel Arc wins over an earned NVIDIA card in the
            // rare box with both, and HRX keeps the GPU whenever it registered a device.
            // Linux and Windows: the module check finds libggml-<backend>.so / ggml-<backend>.dll beside this binary and
            // the arms start it as their child on both (engine#3883 Windows step 1). On Windows no device family is
            // earned yet (loom::vulkan_earned_for_device / cuda_earned_for_device have no Windows row), so there this
            // block stays inert and auto keeps the CPU until step 3's measured row lands; explicit --device works.
#if defined(__linux__) || defined(_WIN32)
            const std::string inproc_bad = inproc_arm_unsupported(o);
            const char* earned_arm = facts.vulkan_earned ? "vulkan" : facts.cuda_earned ? "cuda" : nullptr;
            if (!route_chosen && o.device == "auto" && earned_arm != nullptr && !inproc_bad.empty())
                std::fprintf(stderr, "1bit serve: device auto stays %s: %s is not served by the %s arm yet\n",
                             dev.c_str(), inproc_bad.c_str(), earned_arm);
            if (!route_chosen && o.device == "auto" && earned_arm != nullptr && inproc_bad.empty()) {
                bool hrx_device = false;
                if (dev == "hrx") {
                    onebit::onebit_llama_backends_ready();
                    hrx_device = onebit::onebit_llama_has_device("HRX");
                }
                const char* hrx_note = dev == "hrx" ? "no HRX device registered" : "this build has no HRX server";
                if (!hrx_device && facts.vulkan_earned) {
                    std::fprintf(stderr, "1bit serve: device auto -> vulkan (%s: the Vulkan route is earned for "
                                         "Intel Arc, engine#4980; %s)\n",
                                 vulkan_description.c_str(), hrx_note);
                    dev = "vulkan";
                } else if (!hrx_device) {
                    std::fprintf(stderr, "1bit serve: device auto -> cuda (%s: the CUDA route is earned for "
                                         "NVIDIA, engine#3883; %s)\n",
                                 cuda_description.c_str(), hrx_note);
                    dev = "cuda";
                }
            }
#endif
            // engine#3883 P5: the same for Metal on macOS -- an Apple M-series device is earned (95.44 % same top-1 on
            // Qwen3-8B Q4_K_M), so `auto` serves a GGUF on it instead of the CPU. No HRX on Apple, so nothing ranks
            // above it in a macOS build.
#if defined(__APPLE__)
            if (!route_chosen && o.device == "auto" && facts.metal_earned && dev == "cpu" &&
                !inproc_arm_unsupported(o).empty()) {
                std::fprintf(stderr, "1bit serve: device auto stays cpu: %s is not served by the metal arm yet\n",
                             inproc_arm_unsupported(o).c_str());
            } else if (!route_chosen && o.device == "auto" && facts.metal_earned && dev == "cpu") {
                std::fprintf(stderr, "1bit serve: device auto -> metal (%s: the Metal route is earned for Apple "
                                     "M-series, engine#3883)\n", metal_description.c_str());
                dev = "metal";
            }
#endif
            backends.push_back(launch_for(o, dev, o.print_backend ? o.port : free_port()));
        }
    }
    const std::string device = laya ? "laya" : backends[0].device;
    const bool drop_model = backends[0].drop_model;
    const std::string set_model = backends[0].set_model;

    // --device hybrid (app/serve_hybrid.h, docs/hybrid.md): the prefill provider, when named; without one
    // the backend prefills every prompt itself (said once), so the device still serves.
    std::unique_ptr<hybrid::Prefill> hybrid_prefill;
    struct SlotDirGuard {
        std::string dir;
        ~SlotDirGuard() { if (!dir.empty()) { std::error_code ec; fs::remove_all(dir, ec); } }
    } slot_dir_guard{backends[0].hybrid ? backends[0].slot_dir : ""};
    if (backends[0].hybrid) {
        if (o.pm) throw std::runtime_error("--device hybrid does not combine with --pm (the tool loop forwards its own requests)");
        std::string provider = hybrid_provider(o);
        std::string elfs;
        if (const char* e = std::getenv("ONEBIT_HYBRID_ELFS"); e && *e) elfs = e;
        if (provider.empty()) {
            std::fprintf(stderr, "1bit serve: hybrid: no prefill provider (--prefill-provider or ONEBIT_HYBRID_PREFILL): "
                                 "the %s backend prefills every prompt itself (docs/hybrid.md)\n", auto_gguf_device(o).c_str());
        } else {
            hybrid_prefill = std::make_unique<hybrid::Prefill>(provider, elfs, backends[0].slot_dir, o.model);
            std::fprintf(stderr, "1bit serve: hybrid: prefill by %s%s%s, decode on %s\n", provider.c_str(),
                         elfs.empty() ? "" : " --elfs ", elfs.c_str(), auto_gguf_device(o).c_str());
        }
    }

    std::vector<Launch> rag;   // [0] embedding, then rerank, if given
    // A 1-bit encoder container has no llama-server: it is served by this process (app/embed_serve.h), so it
    // takes a placeholder entry with port 0 and rag_route answers it here. Everything else is unchanged.
    std::vector<std::string> rag_inproc;   // index-aligned with rag: container dir, or empty for a child
    auto rag_add = [&](const std::string& model, const char* role) {
        if (embed_serve::container(model)) {
            Launch inproc;
            const std::string want = o.device == "auto" ? "" : o.device;
            if (!want.empty() && want != "npu" && want != "cpu")
                throw std::runtime_error(std::string("--") + role + " of a 1-bit embedding container runs on "
                                         "--device npu or cpu, not " + want);
            inproc.device = (want.empty() ? std::string("cpu") : want) + " " + role;
            inproc.port = 0;
            rag.push_back(std::move(inproc));
            rag_inproc.push_back(model);
        } else {
            rag.push_back(rag_launch(o, model, role, free_port()));
            rag_inproc.emplace_back();
        }
    };
    if (!o.embed.empty()) rag_add(o.embed, "embedding");
    if (!o.rerank.empty()) rag_add(o.rerank, "reranking");
    std::vector<std::unique_ptr<onebit::embed_serve::Backend>> rag_embed(rag.size());
    for (size_t i = 0; i < rag.size(); ++i) {
        if (rag_inproc[i].empty()) continue;
        auto be = std::make_unique<onebit::embed_serve::Backend>();
        const std::string want = rag[i].device.substr(0, rag[i].device.find(' '));
        std::string why;
        if (!be->load(rag_inproc[i], want, why))
            throw std::runtime_error(rag_inproc[i] + ": " + why);
        std::fprintf(stderr, "1bit serve: %s on %s (%s), in-process: /v1/embeddings\n", be->id().c_str(),
                     be->device().c_str(), rag_inproc[i].c_str());
        rag_embed[i] = std::move(be);
    }
    auto stem = [](const std::string& m) { return fs::path(m).stem().string(); };

    const std::string id = model_id(o);
    onebit::SamplingDefaults sampling_defaults;
    {
        std::string err;
        if (!sampling_defaults.parse(onebit::default_sampling_defaults_json(), err))
            throw std::runtime_error("built-in sampling defaults (registry/sampling-defaults.json): " + err);
    }
    const onebit::SamplingRule* sampling_rule =
        sampling_defaults.find(onebit::sampling_facts(o.model, o.alias));
    if (sampling_rule)
        std::fprintf(stderr, "1bit serve: sampling defaults %s: %s\n", sampling_rule->id.c_str(),
                     sampling_rule->summary().c_str());

    // Memory admission (app/mem_admit.h): before any llama-server starts, refuse a load the box
    // has no room for, in one line with the numbers, so Lemonade shows why instead of an
    // allocation failure or an OOM minutes later. laya counts its first device.
    if (o.mem_check || o.mem_check_only) {
        const sysinfo::Memory box_memory = sysinfo::memory();
        // engine#2986: no --ctx-size on HRX and the model's own context is beyond this machine -> the largest
        // context that fits with room (app/mem_admit.h, default_ctx), said in one line
        // pi-npuload/cl-review on #4695: the HRX context rule prices an HRX llama-server; a through launch is Lemonade's
        // Vulkan binary, so it keeps the -c the user gave (or llama-server's own default)
        if (!backends.empty() && backends[0].device.rfind("hrx", 0) == 0 && backends[0].through.empty())
            hrx_apply_default_ctx(backends[0], o, box_memory, /*report=*/true);
        // BACKLOG line 508: re-price the FINAL launch (recipes applied, MTP/DFlash args, chosen ctx) with the HRX host
        // score-buffer estimate; if it does not fit, demote one notch (ubatch -> drafter -> ctx step) and say so in
        // one named line. ONEBIT_NO_PREFLIGHT_REPRICE=1 keeps the original launch for an operator-measured box.
        auto preflight_launch = [&](Launch& b) {
            if (b.inproc || !b.through.empty() || b.device.rfind("hrx", 0) != 0) return;
            const admit::PreflightChoice pc = admit::preflight_reprice(b.argv, box_memory, admit::kDefaultCtxFloor,
                                                                      /*allow_ctx_demote=*/o.ctx_size == 0,
                                                                      /*ubatch_from_recipe=*/b.recipe_ubatch, b.weight_extra);
            if (!pc.changed) return;
            if (pc.action == admit::PreflightAction::drafter) b.mtp = false;
            if (!pc.line.empty()) std::fprintf(stderr, "1bit serve: memory: %s", pc.line.c_str());
        };
        for (auto& b : backends) preflight_launch(b);
        for (auto& b : rag) preflight_launch(b);
        admit::Need need;
        std::vector<const Launch*> launches;
        if (!backends.empty()) launches.push_back(&backends[0]);
        for (const auto& b : rag) launches.push_back(&b);
        for (const Launch* l : launches)
            // The estimate is about the MODEL and the ctx, not about who runs it -- but it reads a llama-server argv, so an
            // in-process launch (whose argv is "1bit in-process <model>") used to come out as "no estimate", which made
            // `--mem-check` answer 0 for a model that does not fit. Synthesising the equivalent argv keeps ONE
            // estimator: the numbers a child would have been admitted with (measured by CI's mem_admit_route, 12-13).
            if (l->inproc) {
                // `-c` only when the user named one, as the child arm builds it. The estimator now prices an unset `-c`
                // at the model's own context on every arm (app/mem_admit.h: measured against the pinned llama-server,
                // which allocates n_ctx_train with no -c), so this line and a CPU child's line price the same way.
                std::vector<std::string> as_child = {"llama-server", "-m", o.model, "-ngl", "999"};
                // engine#4644: the in-process route is priced at the context it will actually load with -- the
                // user's --ctx-size, else the default_ctx cap kept on the Launch -- and it names its HRX device
                // so the estimate is judged against the GTT pool like the child's (not only MemAvailable).
                const long long ctx = o.ctx_size > 0 ? o.ctx_size : l->ctx;
                if (ctx > 0) { as_child.push_back("-c"); as_child.push_back(std::to_string(ctx)); }
                // Carry the slot count too: l->inproc is the older one-slot route on builds without
                // ONEBIT_LLAMA_EMBED (which refuses --parallel > 1), while the embedded route of
                // ONEBIT_LLAMA_EMBED builds has l->inproc=false and is priced from its real argv below.
                // Keeping -np here means a future parallel-capable inproc route cannot be priced at
                // llama-server's default 4 slots while launching N (and HRX shares one pool via -kvu).
                if (o.parallel > 1) {
                    as_child.insert(as_child.end(), {"-np", std::to_string(o.parallel)});
                    if (l->device.rfind("hrx", 0) == 0) as_child.push_back("-kvu");
                }
                if (l->device.rfind("hrx", 0) == 0) as_child.insert(as_child.end(), {"--device", "HRX0"});
                admit::add_llama_server(need, as_child);
            } else if (!l->through.empty()) {
                // engine#3849: a through child is priced as the plain llama-server it is -- its own argv, no
                // `--device HRX0`, so the estimate is not judged as an HRX load (review of #4695)
                admit::add_llama_server(need, l->argv);
            } else if (l->device.rfind("hrx", 0) == 0 || l->device.rfind("cpu", 0) == 0) {
                admit::add_llama_server(need, l->argv, false, l->weight_extra);
            }
        const admit::Verdict v = admit::judge(need, box_memory);
        if (!need.parts.empty() && v.checked) {
            auto gib = [](uint64_t b) { char t[32]; std::snprintf(t, sizeof t, "%.2f", double(b) / double(admit::kGiB)); return std::string(t); };
            std::string parts;
            for (const auto& p : need.parts) parts += (parts.empty() ? "" : "; ") + p;
            const std::string ctx = need.ctx_from_model ? "the model's own ctx " + std::to_string(need.n_ctx) + " (no --ctx-size)"
                                                        : "ctx " + std::to_string(need.n_ctx);
            const std::string line = "need " + gib(need.total) + " GiB (" + parts + ") at " + ctx + ", free " + gib(v.free) +
                                     " GiB (" + v.box + ")";
            if (o.mem_check_only) {
                std::printf("%s: %s: %s\n", id.c_str(), v.fits ? "fits" : "does not fit", line.c_str());
                if (v.over_ceiling) std::printf("%s: %s\n", id.c_str(), v.ceiling_note.c_str());
                for (const auto& w : v.warnings) std::printf("%s: warning: %s\n", id.c_str(), w.c_str());
                return v.fits ? 0 : 3;
            }
            if (!v.fits) {
                // exit 3, the same as --mem-check's "does not fit": Lemonade's loader logs the exit
                // code and fails the load at once ("1bit serve failed to start"), with this line in
                // its log. engine #680: a load past the GTT ceiling is refused here, before any
                // backend exists, because that is the line where the device faulted.
                std::fprintf(stderr, "1bit serve: %s does not fit: %s%s%s; free memory, lower --ctx-size, or pass --no-mem-check\n",
                             id.c_str(), line.c_str(), v.over_ceiling ? "; " : "",
                             v.over_ceiling ? v.ceiling_note.c_str() : "");
                return 3;
            }
            std::fprintf(stderr, "1bit serve: memory: %s\n", line.c_str());
            for (const auto& w : v.warnings) std::fprintf(stderr, "1bit serve: memory: warning: %s\n", w.c_str());
        } else if (o.mem_check_only) {
            std::printf("%s: no estimate (%s)\n", id.c_str(), need.parts.empty() ? "not a llama-server model" : "the box reports no memory");
            return 0;
        }
    }
    if (o.print_backend) return print_backend(o, backends[0]);
    if (defer_device_probe && route_facts) {
        // An explicit CPU serve must disable HRX before measuring the other routes.
        // The Vulkan probe can initialize the entire ggml registry, including HRX,
        // before the embedded server applies its environment. Keep caller overrides.
#if defined(_WIN32)
        if (std::getenv("GGML_HRX_DISABLE") == nullptr && _putenv_s("GGML_HRX_DISABLE", "1") != 0)
#else
        if (::setenv("GGML_HRX_DISABLE", "1", 0) != 0)
#endif
            throw std::runtime_error("cannot set GGML_HRX_DISABLE before CPU route discovery");
        probe_devices(*route_facts);
    }
    std::atomic<bool> ready{false};
    // the placement line is reprinted whenever a graph reports more nodes off HRX than every graph
    // before it: the worst graph is the one worth acting on, and it is not always the first (the
    // warmup graph is scheduled before any request).
    std::atomic<long> placement_worst{-1};
    ProgressWatch watch(o.watchdog);
    const double serve_boot0 = boot_seconds();   // engine#3626: a GPU reset logged after this took our backend's queues
    ServeMetrics metrics(device);   // GET /metrics (app/serve_metrics.h)
    Lifecycle lifecycle(id);
    std::mutex wedged_mu;
    std::string wedged;   // set by the watchdog: why the backend is taken down
    // engine#2537: free_port() releases the port before the backend binds it, and a backend takes a moment before it
    // binds (a model load; tests/fake_backend.py sleeps 0.5 s), so under load another process can be handed the same
    // port in between. The backend then dies with EADDRINUSE; this records that, so serve names it and relaunches the
    // backend on a fresh port instead of reporting "did not become ready". One flag per backend: a single shared one said that
    // *some* backend printed EADDRINUSE, so a second backend's taken port could relaunch a first one that failed otherwise.
    std::vector<std::unique_ptr<std::atomic<bool>>> port_taken;
    // engine#3905: the child's own line when it could not allocate its buffers at load, for the not-ready message
    std::string alloc_failure;
    auto backend_line = [&metrics, &placement_worst, &wedged_mu, &wedged, &alloc_failure](const std::string& line) {
        metrics.backend_line(line);
        if (admit::alloc_failure_line(line)) {
            std::lock_guard<std::mutex> lock(wedged_mu);
            if (alloc_failure.empty()) alloc_failure = line;
        }
        if (device_lost_line(line)) {
            std::lock_guard<std::mutex> lock(wedged_mu);
            if (wedged.empty()) wedged = "GPU reset: device lost - the backend lost its GPU: " + line.substr(0, 200);
        }
        const auto report = metrics.placement();
        // engine #390: the backend's placement report becomes serve's own line at load.
        if (!report) return;
        const long off = report->cpu_fallback_total.value_or(0);
        if (off > placement_worst.load() && placement_worst.exchange(off) < off)
            std::fprintf(stderr, "1bit serve: HRX placement: %s\n", placement_summary(*report).c_str());
    };

    httplib::Server srv;
    install_request_guard(srv, o.host);  // Host / Origin (app/http_guard.h)
    std::vector<std::unique_ptr<Child>> children;
    std::mutex start_mu;
    auto all_alive = [&] {
        std::lock_guard<std::mutex> lock(start_mu);
        for (auto& c : children) if (!c->alive()) return false;
        return true;
    };
    // /health: 503 while loading; once loaded, 503 too when a backend has exited, does not answer
    // its own health route within 1.5 s, or the watchdog found it wedged. Lemonade's BackendWatchdog
    // probes this route and reloads a backend that fails it.
    auto health = [&](const httplib::Request&, httplib::Response& res) {
        auto fail = [&](const std::string& why) {
            res.status = 503;
            res.set_content(json{{"status", "error"}, {"error", why}}.dump(), "application/json");
        };
        if (!ready) {
            res.status = 503;
            res.set_content(R"({"status":"loading"})", "application/json");
            return;
        }
        {
            std::lock_guard<std::mutex> lock(wedged_mu);
            if (!wedged.empty()) return fail("backend wedged: " + wedged);
        }
#if defined(ONEBIT_LLAMA_INPROC)
        // P2 default (owner 12-13 16:00): when the model is THIS process there is no child to probe, and "ok" has to
        // mean the model is loaded -- the rule #4388 gave `1bit llama-serve`, and the reason it exists: a supervisor
        // must not get 200 from a server that answers 503 on every request.
        for (const auto& b : backends)
            if (b.inproc && !onebit_llama_inproc_ready()) return fail("in-process model is not loaded");
#endif
        std::vector<std::pair<int, std::string>> probes;  // port, health route
        {
            // a laya backend starting holds start_mu for as long as it loads: do not wait on it
            std::unique_lock<std::mutex> lock(start_mu, std::try_to_lock);
            if (lock.owns_lock())
                for (const auto& c : children) {
                    if (!c->alive()) return fail("backend on port " + std::to_string(c->port()) + " exited");
                    probes.emplace_back(c->port(), c->health_path());
                }
        }
        for (const auto& [port, path] : probes) {
            // Lemonade's BackendWatchdog gives the whole probe 2 s and wants a 200 (curl timeout,
            // HttpClient::is_reachable): ask the backend for 1.5 s at most, so serve answers first
            httplib::Client c("127.0.0.1", port);
            c.set_connection_timeout(std::chrono::milliseconds(500));
            c.set_read_timeout(std::chrono::seconds(1));
            auto r = c.Get(path);
            if (!r) return fail("backend on port " + std::to_string(port) + " does not answer " + path);
            if (r->status != 200)
                return fail("backend on port " + std::to_string(port) + " answers " + path + " with " + std::to_string(r->status));
        }
        res.status = 200;
        // engine#3849: a model Lemonade's backend serves says so on every probe; a native one has no such key
        for (const auto& b : backends)
            if (!b.through.empty()) {
                res.set_content(json{{"status", "ok"}, {"served_through", json::parse(b.through)}}.dump(), "application/json");
                return;
            }
        res.set_content(R"({"status":"ok"})", "application/json");
    };
    srv.Get("/health", health);
    srv.Get("/v1/health", health);
    // cl-strixguide review of #4695 (2): a client behind Lemonade never sees the load line or /health, so every reply
    // of a served-through serve names its backend (next to X-1bit-Route*), streamed replies included: httplib runs the
    // post-routing handler before it writes the headers.
    for (const auto& b : backends)
        if (!b.through.empty()) {
            const json t = json::parse(b.through);
            const std::string hdr = t.value("recipe", "") + "/" + t.value("backend", "") + "/" + t.value("version", "");
            srv.set_post_routing_handler([hdr](const httplib::Request&, httplib::Response& r) {
                r.set_header("X-1bit-Served-Through", hdr);
            });
            metrics.set_served_through(t.value("recipe", ""), t.value("backend", ""), t.value("version", ""));
            break;
        }
    srv.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        json data = json::array({{{"id", id}, {"object", "model"}, {"owned_by", "1bit"}, {"device", device}}});
        // engine#3840: a community card the user opted into says so where clients list models
        if (!backends.empty() && !backends[0].loom_label.empty()) data[0]["loom"] = json::parse(backends[0].loom_label);
        if (!o.embed.empty()) data.push_back({{"id", stem(o.embed)}, {"object", "model"}, {"owned_by", "1bit"},
                                              {"device", rag.empty() ? rag_device(o) : rag[0].device.substr(0, rag[0].device.find(' '))},
                                              {"role", "embedding"}});
        if (!o.rerank.empty()) data.push_back({{"id", stem(o.rerank)}, {"object", "model"}, {"owned_by", "1bit"}, {"device", rag_device(o)}, {"role", "rerank"}});
        res.set_content(json{{"object", "list"}, {"data", data}}.dump(), "application/json");
    });
    // laya: the backends by index, started on first use (under start_mu; a start waits for
    // the backend to be ready, up to 600 s)

    std::vector<Child*> started(backends.size(), nullptr);
    auto ensure = [&](size_t i) -> bool {
        std::lock_guard<std::mutex> lock(start_mu);
        if (started[i]) return true;
        const Launch& b = backends[i];
        std::fprintf(stderr, "1bit serve: %s on %s (%s), picked by laya\n", id.c_str(), b.device.c_str(), b.argv[0].c_str());
        auto c = std::make_unique<Child>(b.argv, b.env, b.port, b.ready_path, backend_line, b.env_override);
        if (!c->wait_ready(std::chrono::seconds(600), g_stop)) return false;
        warm_backend(b.port, b.device, b.mtp);
        started[i] = c.get();
        children.push_back(std::move(c));
        return true;
    };
    std::vector<std::atomic<int>> inflight(backends.size());
    std::vector<std::atomic<long>> routed(backends.size());
    std::mutex route_mu;
    // engine#3875: a Loom request given up before loom-serve sent a byte (the client hung up during a long prefill)
    // may keep loom-serve's slot for minutes, because loom-serve only sees the closed connection when the running
    // prefill chunk ends. The handler queues the event here; the worker below (started once the backends are up)
    // probes loom-serve, and if it has not freed its slot within loom_cancel_secs it kills the child and starts it
    // again on the same port. While it restarts, the Loom route answers 503 with Retry-After.
    struct LoomCancel {
        using tp = std::chrono::steady_clock::time_point;
        struct Event {
            size_t backend;
            std::string how;
            tp at;      // when the request was given up
            tp start;   // when the given-up request itself started (to tell it from the others in flight)
        };
        // When each Loom request in flight started, per backend (review of #3895): a request that started before the
        // given-up one may be a client's legitimate long prompt that loom-serve serves AHEAD of it, so the restart waits
        // for it. One that started after is queued behind the abandoned prompt, and the restart is what frees it.
        std::mutex fm;
        std::vector<std::multiset<tp>> started;
        struct Token {
            LoomCancel* c;
            size_t b;
            tp t;
            ~Token() {
                std::lock_guard<std::mutex> g(c->fm);
                auto it = c->started[b].find(t);
                if (it != c->started[b].end()) c->started[b].erase(it);
            }
        };
        std::unique_ptr<Token> enter(size_t b) {
            const tp t = std::chrono::steady_clock::now();
            std::lock_guard<std::mutex> g(fm);
            started[b].insert(t);
            return std::unique_ptr<Token>(new Token{this, b, t});
        }
        // when the requests in flight on backend b started, except one entry at `self` (the given-up request, if its
        // handler has not returned yet)
        std::vector<tp> starts_except(size_t b, tp self) {
            std::lock_guard<std::mutex> g(fm);
            std::vector<tp> out;
            bool skipped = false;
            for (const tp t : started[b]) {
                if (!skipped && t == self) { skipped = true; continue; }
                out.push_back(t);
            }
            return out;
        }
        // requests in flight on backend b that started before `start` (the given-up request's own start; not itself)
        int older_than(size_t b, tp start) {
            std::lock_guard<std::mutex> g(fm);
            int n = 0;
            for (const tp t : started[b]) {
                if (t >= start) break;
                ++n;
            }
            return n;
        }
        std::mutex m;
        std::condition_variable cv;
        std::deque<Event> q;
        std::atomic<bool> restarting{false};
        std::atomic<long> restarts{0};
        double secs = loom::loom_cancel_secs(std::getenv("ONEBIT_LOOM_CANCEL_SECS"));
    } loom_cancel;
    loom_cancel.started.resize(backends.size());
    auto loom_abandoned = [&loom_cancel](size_t pick, std::chrono::steady_clock::time_point start) {
        return [&loom_cancel, pick, start](const std::string& how) {
            if (loom_cancel.secs <= 0) return;
            {
                std::lock_guard<std::mutex> g(loom_cancel.m);
                if (!loom_cancel.q.empty() || loom_cancel.restarting) return;   // one check at a time is enough
                loom_cancel.q.push_back({pick, how, std::chrono::steady_clock::now(), start});
            }
            loom_cancel.cv.notify_all();
        };
    };
#ifdef ONEBIT_LAYA
    std::mutex scorer_mu, class_mu;
    std::unordered_map<size_t, onebit::laya::RequestClass> class_cache;  // conversation -> class
    std::deque<size_t> class_order;
#endif
    auto post_impl = [&](const httplib::Request& q, httplib::Response& r) {
        if (!ready) {
            r.status = 503;
            r.set_content(R"({"error":{"message":"model is loading"}})", "application/json");
            return;
        }
        // A reasoning budget on a raw completion has no chat template or think block to budget, and the llama-server
        // backend would accept the field (or its --reasoning-budget argv default, which only applies on chat) and
        // ignore it: refuse it here for /v1/completions and /completion with the same sentence the in-process and NPU
        // routes give. `budget_on` covers both a field in the body and the route default (--reasoning-budget N), so
        // the refusal is the same on every route; a request -1 is neutral when no default is set.
        if (q.path != "/v1/chat/completions" &&
            (o.reasoning_budget >= 0 ||
             q.body.find("reasoning_budget_tokens") != std::string::npos ||
             q.body.find("thinking_budget_tokens") != std::string::npos)) {
            const json b = json::parse(q.body, nullptr, false);
            const onebit::ReasoningBudgetRequest rb = onebit::parse_reasoning_budget(b);
            if (rb.invalid) {
                r.status = 400;
                r.set_content(json{{"error", {{"message", rb.error}}}}.dump(), "application/json");
                return;
            }
            const long long eff = onebit::effective_reasoning_budget(rb, o.reasoning_budget);
            if (eff >= 0) {
                const std::string key = rb.present ? rb.key : std::string("reasoning_budget_tokens");
                r.status = 400;
                r.set_content(json{{"error", {{"message", onebit::reasoning_budget_raw_completion_refusal(key)}}}}.dump(),
                                "application/json");
                return;
            }
        }
        // A request carrying a plan is the executor's (app/pm_plan.cpp), and the executor runs under --pm
        // (docs/pm.md "Running a plan"). Without it the field used to be forwarded to llama-server and
        // silently ignored; say so instead. Only a body that mentions the key is parsed, so an ordinary
        // request pays a substring search and nothing else.
        if (!o.pm && q.path == "/v1/chat/completions" && q.body.find("\"plan\"") != std::string::npos) {
            const json plan_body = json::parse(q.body, nullptr, false);
            if (plan_body.is_object() && plan_body.contains("plan")) {
                r.status = 400;
                r.set_content(R"JSON({"error":{"message":"plan: a request with a plan field needs 1bit serve --pm: the plan executor runs in the Project Manager (docs/pm.md)"}})JSON",
                              "application/json");
                return;
            }
        }
        // the first backend until it is full, then the one with the fewest in flight;
        // choosing and reserving are one step, or a burst of requests all read "empty"
        std::shared_ptr<InFlight> held;
        size_t pick = 0;
        if (o.pm && q.path == "/v1/chat/completions") {
            // the Project Manager's tool loop (app/pm.cpp); /v1/completions forwards as usual
            {
                std::lock_guard<std::mutex> lock(route_mu);
                held = std::make_shared<InFlight>(&inflight[0]);
            }
            ++routed[0];
            pm::handle_chat(pm_cfg, backends[0].port, id, drop_model, set_model, q, r);
            return;
        }
#ifdef ONEBIT_LAYA
        if (laya) {
            // one decision per conversation: later turns reuse the class of the first
            const size_t key = conversation_key(q);
            onebit::laya::RequestClass cls;
            bool fresh = false;
            {
                std::lock_guard<std::mutex> lock(class_mu);
                if (const auto c = class_cache.find(key); c != class_cache.end()) cls = c->second;
            }
            // item 5: the DECISION is what a demo shows, so it is timed and logged on every turn, not only the first one
            // of a conversation (a cached class is still a routing decision, and its ms is the reason later turns are
            // cheap - the scorer costs 15-25 ms and a cache hit costs nothing).
            const auto t_laya = std::chrono::steady_clock::now();
            if (cls.label.empty()) {
                std::lock_guard<std::mutex> lock(scorer_mu);  // the scorer is not reentrant
#if defined(__linux__)
                if (laya_daemon) cls = classify_request_gguf(*laya_daemon, request_state(q, true));
                else
#endif
                cls = onebit::laya::classify_request(*scorer, request_state(q, true));
                fresh = true;
            }
            const double laya_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_laya).count();
            if (cls.label.empty()) {
                r.status = 502;
                r.set_content(R"({"error":{"message":"laya routing failed"}})", "application/json");
                return;
            }
            if (fresh) {
                std::lock_guard<std::mutex> lock(class_mu);
                if (class_cache.size() >= 4096) {  // oldest conversation first
                    class_cache.erase(class_order.front());
                    class_order.pop_front();
                }
                if (class_cache.emplace(key, cls).second) class_order.push_back(key);
            }
            const std::string dev = policy.pick(cls.label, cls.confidence, laya_devices);
            const auto it = std::find(laya_devices.begin(), laya_devices.end(), dev);
            if (it == laya_devices.end()) {
                r.status = 502;
                r.set_content(R"({"error":{"message":"laya routing failed"}})", "application/json");
                return;
            }
            char route_hdr[96];
            std::snprintf(route_hdr, sizeof route_hdr, "%s %.2f %s", cls.label.c_str(), cls.confidence, dev.c_str());
            std::fprintf(stderr, "1bit serve: laya: %s | %s %.1f ms\n", route_hdr,
                         fresh ? "classified" : "cached", laya_ms);
            pick = size_t(it - laya_devices.begin());
            if (!ensure(pick)) {
                r.status = 503;
                r.set_content(json{{"error", {{"message", backends[pick].device + " did not become ready"}}}}.dump(), "application/json");
                return;
            }
            held = std::make_shared<InFlight>(&inflight[pick]);
            ++routed[pick];
            const auto t_laya_req = std::chrono::steady_clock::now();
            forward(backends[pick].port, held, -1, id, backends[pick].drop_model, backends[pick].set_model, o.precise, q, r, &watch);
            // item 3 for the routed path: same line, with the class and confidence that chose this device
            log_request_line(q.path, backends[pick], r, t_laya_req, route_hdr, request_is_stream(q.body));
            r.set_header("X-1bit-Route", route_hdr);  // class, Laya confidence, device
            return;
        }
#endif
        {
            std::lock_guard<std::mutex> lock(route_mu);
            held = std::make_shared<InFlight>(&inflight[pick]);
        }
        ++routed[pick];
        if (q.path == "/v1/chat/completions" && !backends[pick].loom) {
            // engine#3997: user and tool text is tokenized with the template's markers, specials on, so a
            // marker typed inside a message would become the real control token. The Loom route is left
            // alone: loom-serve renders and tokenizes the chat itself, so there is no prompt of ours to
            // inspect (the same hole exists there and is the runtime's to close).
            const auto t_guard = std::chrono::steady_clock::now();
            std::string why;
            json chat_body = json::object();
            try {
                chat_body = json::parse(q.body);
            } catch (const std::exception&) {
                // not JSON: the forward below answers that, as it always has
            }
            if (hybrid::Prefill::chat_content_has_control(backends[pick].port, chat_body, &why)) {
                r.status = 400;
                r.set_content(json{{"error", {{"message", why}}}}.dump(), "application/json");
                log_request_line(q.path, backends[pick], r, t_guard, "control-token", request_is_stream(q.body));
                return;
            }
        }
        if (backends[pick].hybrid && hybrid_prefill) {
            // the handoff (app/serve_hybrid.h): template + tokenize on the backend, the provider's prefill,
            // restore into slot 0, then the request pinned to that slot. One slot: one request at a time,
            // held through its decode so the next handoff cannot replace a KV still in use.
            json body;
            try {
                body = json::parse(q.body);
            } catch (const std::exception&) {
                r.status = 400;
                r.set_content(R"({"error":{"message":"request body is not JSON"}})", "application/json");
                return;
            }
            // The lock is held until the backend has started on the slot (its first byte): from then
            // on llama-server itself defers a restore into a busy slot. httplib runs the handler and
            // the streamed reply on one thread, so the unlock is on the locking thread.
            auto slot = std::make_shared<std::unique_lock<std::mutex>>(hybrid_prefill->slot_mutex());
            const auto t0 = std::chrono::steady_clock::now();
            const hybrid::Outcome h = hybrid_prefill->prepare(backends[pick].port, q.path, body);
            if (!h.handed_over) {
                std::fprintf(stderr, "1bit serve: hybrid: %s; the backend prefills this request itself\n", h.why.c_str());
                slot->unlock();
                forward(backends[pick].port, held, -1, id, drop_model, set_model, o.precise, q, r, &watch);
                return;
            }
            const size_t n = h.n_tokens;
            const double prefill_ms = h.prefill_ms, restore_ms = h.restore_ms, share_ms = h.share_ms;
            forward(backends[pick].port, held, -1, id, drop_model, set_model, o.precise, q, r, &watch, &body,
                    [t0, n, prefill_ms, restore_ms, share_ms, slot] {
                        const double ttft = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                        // share_ms is the target-1 fd handoff (0 on the file route, where restore_ms is the file)
                        std::fprintf(stderr, "1bit serve: hybrid: %zu prompt tokens: prefill %.0f ms, restore %.0f ms,"
                                     " share %.3f ms, first byte %.0f ms\n",
                                     n, prefill_ms, restore_ms, share_ms, ttft);
                        if (slot->owns_lock()) slot->unlock();
                    });
            log_request_line(q.path, backends[pick], r, t0, "hybrid", request_is_stream(q.body));
            return;
        }
        const bool req_stream = request_is_stream(q.body);
        const auto t_req = std::chrono::steady_clock::now();
#if defined(ONEBIT_LLAMA_INPROC)
        if (backends[pick].inproc) {
            // P2 default (owner 12-13 16:00): the same handlers `1bit llama-serve` registers, so the two entry points
            // cannot answer differently -- one implementation, two callers.
            const auto t_in = std::chrono::steady_clock::now();
            // Only three paths can reach `post` (it is registered for exactly these three), so the last arm is
            // /completion and not "everything else" -- a future route added to this handler must get its own arm rather
            // than inheriting llama.cpp's completion shape (review, 12-13).
            // Line comments only, never block comments: tmp_path_check.py strips block comments with a non-greedy regex
            // BEFORE line comments, so an unbalanced open/close pair blinds it to the rest of this file and every
            // baseline line reads as stale. Writing the pair in prose has the same effect -- it was found that way.
            if (q.path == "/v1/chat/completions") {
                onebit_llama_inproc_chat(q, r);
            } else if (q.path == "/v1/completions") {
                onebit_llama_inproc_completion(q, r, true);   // the OpenAI shape
            } else {
                onebit_llama_inproc_completion(q, r, false);  // /completion, the third registration
            }
            log_request_line(q.path, backends[pick], r, t_in, "in-process", request_is_stream(q.body));
            return;
        }
#endif
        if (backends[pick].loom) {
            // loom-serve serves chat completions only (hrx-loom 0.1.0 has no text-completion endpoint)
            if (q.path != "/v1/chat/completions") {
                r.status = 501;
                r.set_content(json{{"error", {{"message", q.path + " is not available on the Loom route (loom-serve serves "
                                                          "/v1/chat/completions); --no-loom serves this model on llama-server"},
                                              {"type", "not_implemented"}}}}.dump(), "application/json");
                return;
            }
            if (loom_cancel.restarting) {
                r.status = 503;
                r.set_header("Retry-After", "10");
                r.set_content(json{{"error", {{"message", "loom-serve is restarting: a request a client gave up on held its "
                                                          "slot (engine#3875); retry shortly"}}}}.dump(), "application/json");
                return;
            }
            const auto loom_token = loom_cancel.enter(pick);
            forward_loom(backends[pick].port, held, id, backends[pick].loom_model, q, r, &watch,
                         loom_abandoned(pick, loom_token->t));
            log_request_line(q.path, backends[pick], r, t_req, "loom", req_stream);
            return;
        }
        forward(backends[pick].port, held, -1, id, drop_model, set_model, o.precise, q, r, &watch);
        // Cycle 25, TOS3-C25-VERBOSE item 3: one line per request with what THIS process can see - the backend it went to
        // and that backend's device, the status, the wall time, and the token counts when the backend reported them.
        // Queue wait is NOT here on purpose: the queue is Lemonade's (lemond, engine#1031), so by the time a request
        // reaches this process it has already been dequeued, and inventing a number for a wait this side never sat in
        // would be exactly the kind of claim that reads as evidence. llama-server's own line (visible at log_level=debug)
        // carries the prefill/decode split, which is the finer-grained figure for the same request.
        log_request_line(q.path, backends[pick], r, t_req, "direct", req_stream);
    };
    auto post = [&](const httplib::Request& q_in, httplib::Response& r) {
        if (!sampling_rule) {
            post_impl(q_in, r);
            return;
        }
        std::string body = q_in.body;
        if (!onebit::apply_sampling_defaults_to_body(body, *sampling_rule)) {
            post_impl(q_in, r);
            return;
        }
        httplib::Request q_mod = q_in;
        q_mod.body = std::move(body);
        post_impl(q_mod, r);
    };
    srv.Post("/v1/chat/completions", post);
    srv.Post("/v1/completions", post);
    // llama.cpp's own path for the same handler, exactly as /embeddings and /rerank are registered beside their /v1
    // forms below. Two things depend on it: the short and spec warm-ups post here (engine#2853 -- they were 404ing
    // against a server that never had the route, so the warm-up they promise moved nothing), and a client written
    // for llama-server uses it.
    srv.Post("/completion", post);
    // The rest of llama-server's API, for the devices that run llama-server (Lemonade's
    // llamacpp backend, which the onebit recipe inherits, forwards these to us). They go to
    // the first backend; the NPU answers 501.
    const bool llama = device == "hrx" || device == "cpu" || device == "hybrid" ||
                       (laya && (backends[0].device == "hrx" || backends[0].device == "cpu"));
    auto unsupported = [&](const httplib::Request& q, httplib::Response& r) {
        r.status = 501;
        r.set_content(json{{"error", {{"message", q.path + " is not available on --device " + device},
                                      {"type", "not_implemented"}}}}.dump(), "application/json");
    };
    // P2 (owner 12-13 16:00): with the in-process default there is no child behind these routes, and forwarding to an
    // unbound port answered 502 "backend did not answer" -- a message that names neither the child nor the one flag that
    // would serve the request (review, 12-13). A route the server chose not to implement says so, and says how.
    auto child_only = [&](const httplib::Request& q, httplib::Response& r) {
        if (!backends.empty() && backends[0].inproc) {
            r.status = 501;
            r.set_content(json{{"error", {{"message", q.path + " needs the llama-server child (--llama-child): the "
                                                      "in-process route does not implement it"},
                                          {"type", "not_implemented"}}}}.dump(), "application/json");
            return true;
        }
        return false;
    };
    auto first = [&](const httplib::Request& q, httplib::Response& r) {
        if (child_only(q, r)) return;
        if (!ready) {
            r.status = 503;
            r.set_content(R"({"error":{"message":"model is loading"}})", "application/json");
            return;
        }
        if (laya && !ensure(0)) {
            r.status = 503;
            r.set_content(R"({"error":{"message":"backend did not become ready"}})", "application/json");
            return;
        }
        relay(backends[0].port, q, r);
    };
    auto first_json = [&](const httplib::Request& q, httplib::Response& r) {
        if (child_only(q, r)) return;
        if (!ready) {
            r.status = 503;
            r.set_content(R"({"error":{"message":"model is loading"}})", "application/json");
            return;
        }
        if (laya && !ensure(0)) {
            r.status = 503;
            r.set_content(R"({"error":{"message":"backend did not become ready"}})", "application/json");
            return;
        }
        forward(backends[0].port, nullptr, -1, id, drop_model, set_model, o.precise, q, r, &watch);
    };
    // On the Loom route these answer "unsupported" today, although loom-serve has /tokenize and /detokenize of its own
    // (its route table lists both). That made the gate's own validity rule unexecutable through 1bit -- "Loom's prompt
    // token count must equal ours (/apply-template + /tokenize)" needs the second half on the same server -- and it hid
    // the endpoints a token-id accuracy comparison would use. They are forwarded to the sidecar unchanged, and only the
    // two it actually serves: /apply-template and /v1/responses stay unsupported there, so pretending otherwise would
    // turn a clear refusal into a 404 from behind us.
    const bool loom_backend = !backends.empty() && backends[0].loom;
    if (loom_backend) {
        for (const char* path : {"/tokenize", "/detokenize"}) {
            srv.Post(path, [&, path](const httplib::Request& q, httplib::Response& r) {
                httplib::Client c("127.0.0.1", backends[0].port);
                c.set_read_timeout(30);
                if (auto br = c.Post(path, q.body, "application/json")) {
                    r.status = br->status;
                    r.set_content(br->body, br->get_header_value("content-type", "application/json"));
                } else {
                    r.status = 502;
                    r.set_content(R"({"error":{"message":"loom-serve did not answer "})" + std::string(path) + R"("}})",
                                  "application/json");
                }
            });
        }
        // The other two keep a named refusal: a 404 from no-handler was worse than the 501 this route gave before the
        // forwarding existed, and the test arm asserts the wording rather than a status alone.
        for (const char* path : {"/v1/responses", "/apply-template"})
            srv.Post(path, httplib::Server::Handler(unsupported));
    } else {
        srv.Post("/v1/responses", llama ? httplib::Server::Handler(first_json) : httplib::Server::Handler(unsupported));
        for (const char* path : {"/tokenize", "/detokenize", "/apply-template"})
            srv.Post(path, llama ? httplib::Server::Handler(first_json) : httplib::Server::Handler(unsupported));
    }
    // engine#3743: on the Loom route /props answers from the card loom-serve was started with (its preset's execution
    // block: draft_depth is the drafter depth it loaded) instead of a 501. cpp-httplib takes the first handler that
    // matches, so the generic one is not registered for /props there.
    const bool loom_props_route = !backends.empty() && backends[0].loom;
    for (const char* path : {"/slots", "/props"}) {
        if (loom_props_route && std::string(path) == "/props") continue;
        srv.Get(path, llama ? httplib::Server::Handler(first) : httplib::Server::Handler(unsupported));
    }
    if (loom_props_route)
        srv.Get("/props", [&](const httplib::Request&, httplib::Response& r) {
            if (!ready) {
                r.status = 503;
                r.set_content(R"({"error":{"message":"model is loading"}})", "application/json");
                return;
            }
            r.set_content(backends[0].loom_props, "application/json");
        });
    // GET /v1/route (owner 12-12, P1): which route serves this model, as data rather than a start-up line --
    // the winner, the order asked for, every route skipped before it and why, and what this box can run. Empty
    // when --route-order was not given: serve then uses the built-in order, which is what the field would say.
    srv.Get("/v1/route", [&](const httplib::Request&, httplib::Response& r) {
        if (route_json.empty()) {
            // no --route-order: serve chose a device without ranking it (--device/--laya), so the field names no
            // order and no winner -- kind null, not "cpu", because "unranked" and "ranked, cpu won" are different
            // facts. available is still answered: it was computed above either way.
            r.set_content(loom::route_unranked_json(route_facts ? &*route_facts : nullptr).dump(), "application/json");
            return;
        }
        r.set_content(route_json.dump(), "application/json");
    });
    // what only the engine sees (app/serve_metrics.h: GTT, Tctl, CPU fallbacks, program-cache
    // flushes, backend starts and watchdog kills; Lemonade already reports requests, TTFT and
    // tok/s), then the backend's own where it has them (llama-server runs with --metrics)
    srv.Get("/metrics", [&](const httplib::Request&, httplib::Response& r) {
        std::string text = metrics.render(lifecycle);
        int port = 0;
        bool inproc = false;
        {
            std::unique_lock<std::mutex> lock(start_mu, std::try_to_lock);
            if (ready && lock.owns_lock() && (!laya || started[0])) port = backends[0].port;
            if (!backends.empty()) inproc = backends[0].inproc;
        }
        // An in-process route has a port it reserved and never bound (Launch::port is the child's), so probing it spends
        // the whole connection timeout waiting for a listener that does not exist -- 1 s on every /metrics request, which
        // is what this route pays for a backend half it does not have (review on #4419, found while correcting a docs
        // sentence). The response was always correct: engine series, empty backend section, 200.
        if (port && !inproc) {
            httplib::Client c("127.0.0.1", port);
            c.set_connection_timeout(1);
            c.set_read_timeout(3);
            if (auto br = c.Get("/metrics"); br && br->status == 200) text += br->body;
        }
        r.set_content(text, "text/plain; version=0.0.4; charset=utf-8");
    });
    srv.Post(R"(/slots/(\d+))", llama ? httplib::Server::Handler(first) : httplib::Server::Handler(unsupported));
    // RAG: embeddings and rerank go to their own backends, the reply names the model served
    auto rag_route = [&](size_t i, const std::string& model) {
        return [&, i, model](const httplib::Request& q, httplib::Response& r) {
            if (!ready) {
                r.status = 503;
                r.set_content(R"({"error":{"message":"model is loading"}})", "application/json");
                return;
            }
            if (i < rag_embed.size() && rag_embed[i]) {   // a 1-bit embedding container: no llama-server
                int status = 500;
                r.set_content(rag_embed[i]->embeddings(q.body, status), "application/json");
                r.status = status;
                return;
            }
            forward(rag[i].port, nullptr, -1, stem(model), true, "", false, q, r);
        };
    };
    if (!o.role.empty()) {
        auto h = [&](const httplib::Request& q, httplib::Response& r) {
            if (!ready) {
                r.status = 503;
                r.set_content(R"({"error":{"message":"model is loading"}})", "application/json");
                return;
            }
            if (backends[0].loom)
                forward(backends[0].port, nullptr, -1, id, false, backends[0].loom_model, false, q, r);
            else
                forward(backends[0].port, nullptr, -1, id, true, "", false, q, r);
        };
        if (o.role == "embedding")
            for (const char* path : {"/v1/embeddings", "/embeddings"}) srv.Post(path, h);
        else if (o.role == "systemone")
            for (const char* path : {"/v1/systemone", "/systemone"}) srv.Post(path, h);
        else
            for (const char* path : {"/v1/rerank", "/rerank", "/v1/reranking", "/reranking"}) srv.Post(path, h);
    }
    size_t next_rag = 0;
    if (!o.embed.empty()) {
        auto h = rag_route(next_rag++, o.embed);
        srv.Post("/v1/embeddings", h);
        srv.Post("/embeddings", h);
    }
    if (!o.rerank.empty()) {
        auto h = rag_route(next_rag++, o.rerank);
        srv.Post("/v1/rerank", h);
        srv.Post("/rerank", h);
    }
    // engine#3864 AUDIO VERB (owner said yes 12-10): POST /v1/audio/transcriptions, OpenAI's shape -- a multipart
    // form with `file`, `model` and `response_format`. The model is opened ONCE, here, because that is the whole
    // difference between this and `tools/whisper_transcribe`: the harness prices a load (two graph parses plus the
    // vocabulary) into every run, and a served verb must not. Without --audio-model the route still answers, with
    // the flag to pass: a 404 would send the caller looking at their URL.
#ifdef ONEBIT_NPU_HOST
    {
        auto transcriber = std::make_shared<onebit::audio::Transcriber>();
        bool have_audio = false;
        if (!o.audio_model.empty()) {
            onebit::audio::AudioModelFiles files;
            std::string why;
            if (!onebit::audio::find_audio_model(o.audio_model, &files, &why))
                throw std::runtime_error("--audio-model: " + why);
            const auto t0 = std::chrono::steady_clock::now();
            if (!onebit::audio::Transcriber::open(files, transcriber.get(), &why))
                throw std::runtime_error("--audio-model " + o.audio_model + ": " + why);
            const double load_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "1bit serve: audio: Whisper from %s (%s), opened in %.3f s\n", o.audio_model.c_str(),
                         transcriber->describe().c_str(), load_s);
            have_audio = true;
        }
        auto audio = [transcriber, have_audio](const httplib::Request& q, httplib::Response& r) {
            r.set_header("Access-Control-Allow-Origin", "*");
            auto fail = [&](int status, const std::string& message) {
                r.status = status;
                r.set_content("{\"error\":{\"message\":" + json(message).dump() + "}}", "application/json");
            };
            if (!have_audio) {
                fail(503,
                     "this 1bit serve has no audio model: start it with --audio-model <dir> holding encoder_model.onnx, "
                     "decoder_model.onnx and vocab.json (onnx-community/whisper-* publishes both under onnx/)");
                return;
            }
            if (!q.is_multipart_form_data()) {
                fail(400, "expected a multipart/form-data request with a `file` field holding a 16 kHz WAV");
                return;
            }
            // The two things that can be answered without decoding -- the format and a request with no file -- are
            // answered first: a `srt` refusal after a full window of encoder and decoder work is the same answer
            // for a minute of CPU (engine#3864 review).
            std::string format = q.form.has_field("response_format") ? q.form.get_field("response_format") : std::string();
            if (format.empty()) format = q.get_param_value("response_format");   // ?response_format=text
            if (format == "srt" || format == "vtt") {
                // The decode is greedy with <|notimestamps|>, so there are no segment times to report. Saying that
                // is the honest answer; inventing one timestamp per window would be a lie a caller could ship.
                fail(400, "response_format " + format +
                              " needs timestamps, and this decode runs with <|notimestamps|>: ask for json, text or "
                              "verbose_json (a timestamped decode is a different prompt, not a formatting choice)");
                return;
            }
            // cpp-httplib (the pin at CMakeLists.txt) parses the body into `Request::form`, so the parts are read
            // from there; the 0.63+ `has_file`/`get_file_value` spellings on Request do not exist in it.
            std::string why;
            const std::string file = q.form.has_file("file") ? q.form.get_file("file").content : std::string();
            if (file.empty()) {
                fail(400, "the multipart request has no non-empty `file` field");
                return;
            }
            std::vector<float> pcm;
            if (!onebit::audio::wav_to_pcm16k(file, &pcm, &why)) {
                fail(400, why);
                return;
            }
            // OpenAI's `language`: the multilingual prompt carries the code as a token, so passing it through is
            // the difference between transcribing French and translating it. This is the one refusal in the
            // handler that is the CALLER's (unknown code, non-`en` on an English-only model), so it is resolved
            // before the decode and answered 400; everything `run()` can fail on is this build's, and is a 500.
            const std::string language =
                q.form.has_field("language") ? q.form.get_field("language") : q.get_param_value("language");
            std::vector<int64_t> prompt;
            if (!transcriber->language_prompt(language, &prompt, &why)) {
                fail(400, why);
                return;
            }
            std::string text;
            std::vector<int64_t> ids;
            if (!transcriber->run(pcm, prompt, &text, &ids, &why)) {
                fail(500, why);   // the encoder/decoder, or an op this build does not have
                return;
            }
            const double duration = double(pcm.size()) / 16000.0;
            if (format == "text") {
                r.set_content(text, "text/plain; charset=utf-8");
            } else if (format == "verbose_json") {
                r.set_content(json({{"text", text}, {"task", "transcribe"},
                                    {"language", language.empty() ? "en" : language}, {"duration", duration},
                                    {"tokens", ids.size()}})
                                  .dump(),
                              "application/json");
            } else {
                r.set_content(json({{"text", text}}).dump(), "application/json");
            }
        };
        for (const char* path : {"/v1/audio/transcriptions", "/audio/transcriptions"}) srv.Post(path, audio);
    }
#endif


    // --port 0 means "whatever the kernel gives me", and this is the only place that knows which port that was. cpp-httplib's
    // bind_to_port() answers bool; the port comes back from bind_to_any_port(), which is the same bind_internal(host, 0, ...)
    // path. Tests use it so that nothing picks a port and releases it before serve binds (the release-then-bind race behind
    // engine #1444/#1485).
    const int bound_port = o.port == 0 ? srv.bind_to_any_port(o.host) : (srv.bind_to_port(o.host, o.port) ? o.port : -1);
    if (bound_port < 0)
        throw std::runtime_error("cannot listen on " + o.host + ":" + std::to_string(o.port));
    std::thread listener([&] { srv.listen_after_bind(); });
    struct Stop {
        httplib::Server& s;
        std::thread& t;
        ~Stop() { s.stop(); if (t.joinable()) t.join(); }
    } stop{srv, listener};

#ifdef _WIN32
    std::signal(SIGTERM, on_stop_signal);
    std::signal(SIGINT, on_stop_signal);
#else
    struct sigaction sa{};
    sa.sa_handler = on_stop_signal;
    ::sigaction(SIGTERM, &sa, nullptr);
    ::sigaction(SIGINT, &sa, nullptr);
#endif
    for (size_t k = 0; k < backends.size(); ++k) port_taken.push_back(std::make_unique<std::atomic<bool>>(false));
    // engine#3911: per backend, the child's own compute-code publication line and its one restart.
    std::vector<std::unique_ptr<std::atomic<bool>>> jit_failed;
    for (size_t k = 0; k < backends.size(); ++k) jit_failed.push_back(std::make_unique<std::atomic<bool>>(false));
    std::vector<char> jit_recovered(backends.size(), 0);   // one recovery per backend, quarantined or plain
    std::vector<char> jit_reported(backends.size(), 0);    // engine#3911: the 'not retrying again' line is
                                                          // once per backend, not once per failing request
    std::vector<std::string> jit_note(backends.size());    // guarded by wedged_mu
    // backend i's line callback: the shared one, plus backend i's own port-taken flag (engine#2537)
    auto line_for = [&backend_line, &port_taken, &jit_failed, &jit_note, &wedged_mu](size_t i) {
        return [&backend_line, &jit_note, &wedged_mu, idx = i, flag = port_taken[i].get(),
                jit = jit_failed[i].get()](const std::string& l) {
            backend_line(l);
            if (port_in_use_line(l)) *flag = true;
            if (jit_cache::publication_failure_line(l)) {   // engine#3911: at any time, ready or not
                std::lock_guard<std::mutex> lock(wedged_mu);
                if (idx < jit_note.size() && jit_note[idx].empty()) jit_note[idx] = l;
                jit->store(true, std::memory_order_release);
            }
        };
    };
#if defined(__linux__)
    // engine#4452: one idle second process on HRX0 for as long as this serve runs (start_hrx_keepalive)
    std::unique_ptr<Child> hrx_keepalive;
    for (const auto& b : backends)
        // a through child is Lemonade's Vulkan llama-server, not an HRX process: no hrx-keepalive on HRX0 for it
        if ((b.device == "hrx" || b.device == "hybrid") && b.through.empty()) { hrx_keepalive = start_hrx_keepalive(o, b); break; }
#endif
    if (!laya) {
        for (size_t k = 0; k < backends.size(); ++k) {
            auto& b = backends[k];  // mutable: the fall-back below clears `inproc`, or dispatch would keep answering from
                                    // the route that just failed to load (measured 12-13: 503 "model is loading" forever)
            std::fprintf(stderr, "1bit serve: %s on %s (%s%s)\n", id.c_str(), b.device.c_str(), b.argv[0].c_str(),
                         b.embed ? ", embedded in this process" : "");
#if defined(ONEBIT_LLAMA_EMBED)
            if (b.embed && b.device == "cpu") {
                std::string dis = "1";
                if (const char * env = std::getenv("GGML_HRX_DISABLE")) dis = env;
                else {
                    for (const auto & kv : b.env) {
                        if (kv.rfind("GGML_HRX_DISABLE=", 0) == 0) { dis = kv.substr(17); break; }
                    }
                }
                std::fprintf(stderr, "1bit serve: %s embedded in this process on cpu: ngl 0, GGML_HRX_DISABLE=%s\n",
                             id.c_str(), dis.c_str());
            }
#endif
#if defined(ONEBIT_LLAMA_INPROC)
            if (b.inproc) {
                // P2 default: the model lives in this process. `ngl` follows the device the route chose: 999 asks the
                // loader for every layer the backend takes, which is what the child's `-ngl 99` did.
                // `default_flash_attn(arch)` is the same value the child would have been started with; the user's own
                // --flash-attn never reaches here (it selects the child above), so this is exactly the child's input.
                const std::string fa = default_flash_attn(gguf_architecture(o.model), b.device);
                // Saying it aloud is the only way an arm can see it without a device: the resolved flash_attn_type is not
                // observable from outside, and this is a case where the two routes would otherwise differ silently
                // (engine#3709: AUTO resolves to ON for an architecture with no FA node).
                if (!fa.empty())
                    std::fprintf(stderr, "1bit serve: -fa %s for %s in-process (llama's default resolves to %s here; "
                                         "engine#3709)\n", fa.c_str(), gguf_architecture(o.model).c_str(),
                                 fa == "off" ? "on" : "off");
                // 0 means "the model's own context": the child arm this replaced passes `-c` only when the user named one
                // and therefore runs at n_ctx_train (40960 on Qwen3-0.6B), so a literal here made the default route
                // refuse any prompt past it while the fallback served it (review on #4392). The loader resolves it.
                // The cpu route is the child's `-ngl 0` (launch_for): a literal 999 here put every layer of a `--device cpu`
                // serve on HRX, 4-5 GiB of GTT per process (BACKLOG, cl-3849 12-13 18:5xZ). An explicit --device cpu also
                // keeps the HRX runtime from starting in THIS process, the same rule engine#3590 applies to the child's
                // env -- including that a GGML_HRX_DISABLE the caller set wins (overwrite 0). auto's CPU fallback gets
                // ngl 0 only: it shares this process with routes that may want the device.
                const bool on_cpu = b.device == "cpu";
                if (on_cpu && o.device == "cpu") setenv("GGML_HRX_DISABLE", "1", 0);
                if (on_cpu) {
                    const char* dis = std::getenv("GGML_HRX_DISABLE");
                    std::fprintf(stderr, "1bit serve: %s in-process on cpu: ngl 0, GGML_HRX_DISABLE=%s\n", id.c_str(),
                                 dis != nullptr ? dis : "unset");
                }
                // engine #390: the llama-server child gets hrx_placement_env in ITS environment (launch_for); this
                // process must ask for the same policy or strict placement is off on the default route (measured
                // 12-17: Swift-1.5 IQ2_XS, 68 of 144 routed-expert tensors iq2_s -- the child route refuses it at
                // load, the in-process route loaded it and ran those GEMMs on the CPU at 8.0 tok/s). A value the
                // caller set still wins (overwrite 0), the child's rule.
                if (!on_cpu) apply_hrx_placement_env(o.strict, o.placement_report);
                // engine#4644: the default context default_ctx chose for this arm (0 = the model's own); --ctx-size wins.
                const long long chosen_ctx = o.ctx_size > 0 ? o.ctx_size : b.ctx;
                inproc_cfg cfg{ o.model.c_str(), id.c_str(), on_cpu ? 0 : 999, int(chosen_ctx), fa.c_str(),
                                o.reasoning_budget };
                std::string err;
                if (onebit_llama_inproc_open(cfg, err)) {
                    std::fprintf(stderr, "1bit serve: %s served in this process (no child; --llama-child asks for the "
                                         "llama-server path)\n", id.c_str());
                    continue;
                }
                // "the child is the fallback" has to mean this: a file the in-process loader refuses -- a header-only or
                // partial GGUF is the case that found it (build's `smoke_serve`, 12-13) -- is served by the child rather
                // than refused, and the reason is printed so the difference is visible instead of mysterious.
                //
                // `b.port` is load-bearing: it is the free_port() the in-process route never bound, and the child must
                // bind exactly that number because `forward()` dials it. Do not "clean up" the unused port on the
                // in-process Launch without moving this too (review, 12-13).
                std::fprintf(stderr, "1bit serve: in-process load failed (%s); falling back to the llama-server child\n",
                             err.c_str());
                Options o_child = o;
                o_child.llama_child = true;
                Launch fb = launch_for(o_child, b.device, b.port);
                // engine#4644: the fallback child keeps the context this arm was capped to (free memory may have
                // moved since startup, and the arm's choice must not change on the fallback); without one, the
                // same cap rule applies.
                if (fb.device.rfind("hrx", 0) == 0) {
                    if (b.ctx > 0) { fb.argv.push_back("-c"); fb.argv.push_back(std::to_string(b.ctx)); }
                    else hrx_apply_default_ctx(fb, o_child, sysinfo::memory(), /*report=*/true);
                }
                std::fprintf(stderr, "1bit serve: %s on %s (%s), fallback\n", id.c_str(), fb.device.c_str(),
                             fb.argv.empty() ? "?" : fb.argv[0].c_str());
                b.inproc = false;   // dispatch must go to the child now, not to the model that is not in this process
                children.push_back(start_child(fb, line_for(k)));
                continue;
            }
#endif
            children.push_back(start_child(b, line_for(k)));
            // engine#3848 multi-instance RAG: load embedded servers one at a time. The fork's fit step
            // replaces the process-global log callback while it measures memory (common_fit_log_scope),
            // so two embedded servers loading concurrently race on that callback (llama.cpp #760 makes
            // the scope thread-local; until the engine pin carries it, wait for this server's /health
            // before starting the next one). The wait loop below still owns readiness failures/messages.
            if (b.embed && !children.back()->wait_ready(std::chrono::seconds(600), g_stop)) {
                if (g_stop) return 0;
            }
        }
    }
    for (const auto& b : rag) {
        if (b.port == 0) continue;   // in-process: the encoder is this process (app/embed_serve.h)
        std::fprintf(stderr, "1bit serve: %s on %s (%s%s)\n", b.argv[2].c_str(), b.device.c_str(), b.argv[0].c_str(),
                     b.embed ? ", embedded in this process" : "");
        children.push_back(std::make_unique<Child>(b.argv, b.env, b.port, "/health", nullptr, b.env_override, b.embed));
        if (b.embed && !children.back()->wait_ready(std::chrono::seconds(600), g_stop)) {
            if (g_stop) return 0;
        }
    }
    // Launch::device is "hrx", or "hrx reranking" for a role or RAG server: the device is the first word
    // engine#3849: a served-through child is Lemonade's Vulkan llama-server, not HRX: no HRX warm-up, no HRX placement
    auto on_device = [](const Launch& b) {
        return b.through.empty() ? b.device.substr(0, b.device.find(' ')) : std::string("lemonade");
    };
    // engine#3911: ONE owner per child. children[i] belongs to the startup loop below until that loop has
    // finished with index i - it sits inside children[i]->wait_ready() for up to 600 s and does not hold
    // start_mu - so the loop ITSELF recovers a pre-ready publication failure (the real order: llama-server
    // prints the code_queue lines during its load, 35-41 ms before it reports ready). The restarter thread is
    // started only after the loop AND the warm-up requests, so it can never free a child in use.
    //
    // What a recovery does, in this order, and why:
    //   1. decide whether the cache holds an entry of ours (quarantine() moves nothing otherwise);
    //   2. only then stop the child, and ALWAYS start a new one - a plain restart when there was nothing to
    //      move. Resetting first and returning on "nothing to move" left a null child behind: SIGSEGV, rc 139.
    //      That path is the likely real-world one (an empty or cold cache that still hits the #3916 stall).
    auto recover_publication_failure = [&](size_t i) -> bool {
        if (i >= backends.size() || i >= children.size()) return false;
        std::string why;
        {
            std::lock_guard<std::mutex> lock(wedged_mu);
            why = i < jit_note.size() ? jit_note[i] : std::string();
        }
        jit_recovered[i] = 1;
        std::fprintf(stderr, "1bit serve: backend %zu (%s) reported a compute-code publication failure\n", i,
                     backends[i].device.c_str());
        const std::string dir = jit_cache::cache_dir();
        jit_cache::Quarantine q;
        const bool cache_off = jit_cache::disabled();
        if (!cache_off) q = jit_cache::quarantine(dir);   // decides, and moves, before anything is stopped
        if (cache_off) {
            std::fprintf(stderr, "1bit serve: the HRX JIT cache is off (GGML_HRX_JIT_CACHE=0), so nothing is "
                                 "quarantined; restarting backend %zu once (engine#3911)\n", i);
        } else if (q.moved == 0) {
            std::fprintf(stderr, "1bit serve: %s\n", jit_cache::no_quarantine_message(i, dir).c_str());
        } else {
            std::fprintf(stderr, "1bit serve: %s\n", jit_cache::message(i, dir, q, why).c_str());
        }
        if (children[i]) children[i].reset();   // the caller owns this child; decide first, stop second
        children[i] = start_child(backends[i], line_for(i));
        if (!children[i]->wait_ready(std::chrono::seconds(600), g_stop)) {
            std::fprintf(stderr, "1bit serve: %s\n", jit_cache::retry_failed_message(i).c_str());
            return false;
        }
        std::fprintf(stderr, "1bit serve: backend %zu is up again%s (engine#3911)\n", i,
                     q.moved > 0 ? " on a cold HRX JIT cache" : " after a plain restart");
        return true;
    };
    for (size_t i = 0; i < children.size(); i++) {
        // engine#2537: a backend that died because its port was taken is relaunched on a fresh one, twice at most. Only that
        // cause is retried: any other failure to start still fails serve, below.
        for (int retry = 1; !laya && i < backends.size() && retry <= kPortTakenRetries; ++retry) {
            if (children[i]->wait_ready(std::chrono::seconds(600), g_stop) || g_stop) break;
            if (children[i]->alive() || !*port_taken[i]) break;
            const int taken = backends[i].port;
            backends[i].port = free_port();
            set_port_arg(backends[i].argv, backends[i].port);
            std::fprintf(stderr, "1bit serve: backend %zu could not bind port %d (address already in use: another process took it "
                                 "after serve picked it); relaunching on port %d (%d of %d)\n",
                         i, taken, backends[i].port, retry, kPortTakenRetries);
            // cleared only here, before the relaunch: a backend can print its EADDRINUSE while serve is still waiting on an
            // earlier backend, and clearing the flag before this backend's wait would drop that line
            *port_taken[i] = false;
            children[i] = start_child(backends[i], line_for(i));
        }
        if (!children[i]->wait_ready(std::chrono::seconds(600), g_stop)) {
            if (g_stop) return 0;
            // #4814: a child that printed its reason and exited may still have those lines in the reader thread,
            // not yet through backend_line; read them all before naming the failure (bounded: a grandchild can
            // hold the pipe open)
            if (i < children.size() && children[i] && !children[i]->alive())
                children[i]->wait_output_drained(std::chrono::milliseconds(2000));
            // engine#3911: the real order - the publication lines arrive during load, before ready, so they are
            // waiting here. This loop owns the child, so it does the recovery. A failure after that recovery is
            // named once, never once per request.
            if (!laya && i < backends.size() && i < jit_note.size() && !jit_note[i].empty()) {
                if (jit_recovered[i]) {
                    if (!jit_reported[i]) {   // once per backend, however many requests fail afterwards
                        jit_reported[i] = 1;
                        std::fprintf(stderr, "1bit serve: backend %zu reported another compute-code publication "
                                             "failure after its recovery; not retrying again (engine#3911)\n", i);
                    }
                } else if (recover_publication_failure(i)) {
                    continue;
                }
            }
            if (!laya && i < port_taken.size() && *port_taken[i] && !children[i]->alive()) {
                std::fprintf(stderr, "1bit serve: backend %zu could not bind port %d: address already in use, after %d relaunches "
                                     "on fresh ports; giving up\n", i, children[i]->port(), kPortTakenRetries);
                return 1;
            }
            // a strict HRX backend (app/hrx_strict.h) that refused a node said which; serve says it again
            if (const std::string why = metrics.strict_refusal(); !why.empty())
                std::fprintf(stderr, "1bit serve: %s\n", strict_refusal_message(why).c_str());
            else if (std::string af = [&] { std::lock_guard<std::mutex> lock(wedged_mu); return alloc_failure; }();
                     !af.empty() && i < backends.size()) {
                long long ctx = 0;
                for (size_t k = 0; k + 1 < backends[i].argv.size(); ++k)
                    if (backends[i].argv[k] == "-c" || backends[i].argv[k] == "--ctx-size") ctx = std::atoll(backends[i].argv[k + 1].c_str());
                std::fprintf(stderr, "1bit serve: %s\n", admit::start_failure_message(af, ctx, i).c_str());
            } else {
                std::fprintf(stderr, "1bit serve: backend %zu did not become ready\n", i);
                // engine#3911 follow-up: this verdict used to stand alone. A child that dies before its first
                // line (a loom-serve that exits on a load error) then leaves the operator nothing to read, and
                // the two branches that own `wedged`/`alloc_failure` do not cover 'it simply died'. Say what it
                // printed, or say that it printed nothing and with what status it went away.
                const std::vector<std::string> tail =
                    (i < children.size() && children[i]) ? children[i]->last_lines(6) : std::vector<std::string>{};
                const int st = (i < children.size() && children[i]) ? children[i]->exit_status() : -1;
                if (tail.empty()) {
                    std::fprintf(stderr, "1bit serve:   its child printed nothing that reached serve's log");
                    if (st >= 0) std::fprintf(stderr, " (it exited with status %d)", st);
                    std::fprintf(stderr, "; run that backend directly to see why\n");
                } else {
                    for (const auto& l : tail) std::fprintf(stderr, "1bit serve:   its child said: %s\n", l.c_str());
                }
            }
            return 1;
        }
        // engine#3130: a launch that passed `--port 0` learns the row's port from the child once it is ready.
        if (i < backends.size() && backends[i].port == 0) backends[i].port = children[i]->port();
    }
    // one synthetic request per backend, now that it is ready: the first client request would otherwise pay
    // the one-time per-shape cost (see warm_backend). A decision model has no /completion to warm: it answers
    // /v1/systemone only and rejects a chat request with 501, which showed up as a failed warm-up on engine#3741.
    if (!laya && o.role != "systemone") {
        for (size_t i = 0; i < children.size() && i < backends.size(); i++) {
            warm_backend(children[i]->port(), on_device(backends[i]), backends[i].mtp);
        }
    }
    // engine#3911: from here on the startup loop has finished with every child (and the warm-up has run), so the
    // restarter owns them. It is JOINED on every return path (JitStopper): a detached thread reading these
    // locals aborted serve with rc 134 when an early return destroyed them.
    std::atomic<bool> jit_stop{false};
    std::thread jit_restarter([&] {
        for (;;) {
            if (jit_stop.load(std::memory_order_acquire) || g_stop) break;
            bool did = false;
            for (size_t i = 0; i < jit_failed.size(); ++i) {
                if (!jit_failed[i]->load(std::memory_order_acquire)) continue;
                jit_failed[i]->store(false, std::memory_order_release);   // claim this failure
                did = true;
                if (jit_recovered[i]) {
                    if (!jit_reported[i]) {   // once per backend, however many requests fail afterwards
                        jit_reported[i] = 1;
                        std::fprintf(stderr, "1bit serve: backend %zu reported another compute-code publication "
                                             "failure after its recovery; not retrying again (engine#3911)\n", i);
                    }
                    continue;
                }
                std::lock_guard<std::mutex> lock(start_mu);
                recover_publication_failure(i);
            }
            if (!did) std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    });
    struct JitStopper {
        std::atomic<bool>& stop;
        std::thread&       thread;
        ~JitStopper() {
            stop.store(true, std::memory_order_release);
            if (thread.joinable()) thread.join();
        }
    } jit_stopper{jit_stop, jit_restarter};
    // engine #390: --strict-device. GGML_HRX_STRICT=1 makes the backend abort at load on the first
    // node off HRX, so a backend that reached ready while its report names off-HRX nodes ignored it.
    if (o.strict == StrictDevice::On || o.placement_report) {
        const bool hrx_run = std::any_of(backends.begin(), backends.end(),
                                         [&](const Launch& b) { return on_device(b) == "hrx"; });
        const auto report = metrics.placement();
        if (o.strict == StrictDevice::On && report && report->cpu_fallback_total.value_or(0) > 0) {
            std::fprintf(stderr, "1bit serve: %s\n", placement_refusal(*report).c_str());
            return 1;
        }
        if (!hrx_run)
            // --device auto that landed on the CPU, an NPU directory: no HRX backend, so no
            // placement report and nothing for either flag to check.
            std::fprintf(stderr, "1bit serve: %s: no HRX backend in this run, nothing to check\n",
                         o.strict == StrictDevice::On ? "--strict-device" : "--placement-report");
        else if (!report && std::all_of(backends.begin(), backends.end(), [&](const Launch& b) {
                     return on_device(b) != "hrx" || b.embed || b.inproc;
                 }))
            // Only child stderr goes through backend_line(). Embedded HRX writes
            // placement_observer directly to the process log, including after readiness.
            std::fprintf(stderr, "1bit serve: HRX placement: see placement_observer in the in-process backend log\n");
        else if (!report)
            // both --placement-report and --strict-device pass GGML_HRX_REPORT=2 and -lv 4, so a missing
            // line means the backend never spoke, not that the verbosity was wrong
            std::fprintf(stderr, "1bit serve: HRX placement: the backend printed no placement line "
                                 "(GGML_HRX_REPORT=2 and -lv 4 were passed to it)\n");
    }
    ready = true;
    lifecycle.count_start();
    std::fprintf(stderr, "1bit serve: ready on http://%s:%d%s\n", o.host.c_str(), bound_port,
                 laya ? " (laya routes each request; a device's backend starts when first picked)" : "");
    if (o.pm) {
    std::string experts;
    for (const auto& e : pm_cfg.experts) experts += (experts.empty() ? "" : ", ") + e.key + "=" + e.id;
    std::fprintf(stderr, "1bit serve: pm: %s is the project manager; experts through %s: %s (%s, %d rounds max)\n",
                 id.c_str(), o.lemonade_url.c_str(), experts.empty() ? "none" : experts.c_str(),
                 o.pm_experts.empty() ? "config/pm-experts.json" : o.pm_experts.c_str(), pm_cfg.max_rounds);
    std::fprintf(stderr, "1bit serve: pm: a request with a \"plan\" field runs the plan executor; roster %s, workdir %s, log %s\n",
                 o.pm_plan_roster.empty() ? "config/laya-models-pm.json" : o.pm_plan_roster.c_str(),
                 pm_cfg.plan.workdir.c_str(),
                 o.pm_plan_log.empty() ? "$XDG_STATE_HOME/1bit/plan-runs" : o.pm_plan_log.c_str());
        if (pm_cfg.router == "laya") {
            std::string routes;
            for (const auto& [label, key] : pm_cfg.routes)
                routes += (routes.empty() ? "" : ", ") + label + "=" + (key.empty() ? std::string("pm") : key);
            std::fprintf(stderr, "1bit serve: pm: router laya: %s (min confidence %.2f)\n",
                         routes.empty() ? "no class routed" : routes.c_str(), pm_cfg.routes_min_confidence);
        }
        if (!o.pm_spawn_url.empty())
            std::fprintf(stderr, "1bit serve: pm: agent workers (spawn_worker) through %s\n", o.pm_spawn_url.c_str());
    }
    // The progress watchdog (app/serve_watchdog.h): while requests are in flight, probe each busy
    // backend's main loop (GET /slots answers only between llama-server's decode steps) and look
    // for a request with no progress past its limit.
    std::atomic<bool> watchdog_quit{false};
    ProgressWatch::Stall stall;
    std::thread watchdog_thread;
    if (watch.enabled()) {
        watchdog_thread = std::thread([&] {
            using clock = std::chrono::steady_clock;
            const double secs = o.watchdog.secs;
            const auto every = std::chrono::duration<double>(std::clamp(secs / 4, 0.25, 5.0));
            const auto timeout = std::chrono::milliseconds(int64_t(std::clamp(secs / 2, 0.5, 10.0) * 1000));
            std::unordered_map<int, int> probe;   // port -> 1 answers /slots, -1 has none, 0 not known yet
            std::unordered_map<int, clock::time_point> last;
            while (!watchdog_quit && !g_stop) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                for (const int port : watch.busy_ports()) {
                    if (probe[port] < 0 || clock::now() - last[port] < every) continue;
                    last[port] = clock::now();
                    httplib::Client c("127.0.0.1", port);
                    c.set_connection_timeout(timeout);
                    c.set_read_timeout(timeout);
                    if (auto r = c.Get("/slots")) {
                        if (r->status == 200) {
                            probe[port] = 1;
                            watch.alive(port);
                        } else if (probe[port] == 0) {
                            probe[port] = -1;   // llama-server --no-slots
                        }
                    }
                }
                if (auto st = watch.stalled([&](int port) { return probe[port] >= 0; })) {
                    std::lock_guard<std::mutex> lock(wedged_mu);
                    stall = *st;
                    char why[256];
                    std::snprintf(why, sizeof why, "%s made no progress for %.0f s", st->what.c_str(), st->idle);
                    wedged = why;
                    return;
                }
            }
        });
    }
    struct JoinWatchdog {
        std::atomic<bool>& quit;
        std::thread& t;
        ~JoinWatchdog() { quit = true; if (t.joinable()) t.join(); }
    } join_watchdog{watchdog_quit, watchdog_thread};
    // engine#3875: the Loom cancel worker (see LoomCancel above). One event at a time: probe loom-serve with a one-token
    // request; an answer within the deadline means its slot is free. No answer means it is still on the abandoned
    // prompt: kill it and start it again, under start_mu so the main loop never sees a dead child. A request queued
    // behind the abandoned prompt (lemond queues per model, so this is rare) gets 502 from the kill and can retry;
    // it would otherwise have waited for the whole abandoned prefill.
    std::atomic<bool> loom_cancel_quit{false};
    std::thread loom_cancel_thread;
    const bool any_loom = std::any_of(backends.begin(), backends.end(), [](const Launch& b) { return b.loom; });
    if (any_loom && !laya && loom_cancel.secs > 0) {
        std::fprintf(stderr, "1bit serve: loom route: a request given up before its first byte gets %.0f s to free "
                             "loom-serve's slot, then loom-serve is restarted (ONEBIT_LOOM_CANCEL_SECS; engine#3875)\n",
                     loom_cancel.secs);
        loom_cancel_thread = std::thread([&] {
            using clock = std::chrono::steady_clock;
            for (;;) {
                LoomCancel::Event ev;
                {
                    std::unique_lock<std::mutex> g(loom_cancel.m);
                    loom_cancel.cv.wait_for(g, std::chrono::milliseconds(200),
                                            [&] { return !loom_cancel.q.empty() || loom_cancel_quit || g_stop; });
                    if (loom_cancel_quit || g_stop) return;
                    if (loom_cancel.q.empty()) continue;
                    ev = loom_cancel.q.front();
                    loom_cancel.q.pop_front();
                }
                const Launch& b = backends[ev.backend];
                const int port = b.port;
                const auto deadline = ev.at + std::chrono::milliseconds(int64_t(loom_cancel.secs * 1000));
                bool answered = false, killed = false, ok = false;
                int old_pid = -1, new_pid = -1;
                auto t_kill = clock::now();
                std::vector<LoomCancel::tp> probes;   // when each probe was sent: loom-serve lists those too
                while (!answered && clock::now() < deadline && !loom_cancel_quit && !g_stop) {
                    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - clock::now());
                    httplib::Client c("127.0.0.1", port);
                    c.set_connection_timeout(std::chrono::milliseconds(std::clamp<int64_t>(left.count(), 100, 2000)));
                    c.set_read_timeout(std::chrono::milliseconds(std::max<int64_t>(left.count(), 100)));
                    probes.push_back(clock::now());
                    if (auto r = c.Post("/v1/chat/completions", loom::loom_cancel_probe(b.loom_model).dump(), "application/json"))
                        answered = true;   // any answer: loom-serve took the next request
                    else
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                if (loom_cancel_quit || g_stop) return;
                if (answered) {
                    std::fprintf(stderr, "1bit serve: loom route: %s; loom-serve took the next request %.1f s later: "
                                         "its slot is free\n", ev.how.c_str(),
                                 std::chrono::duration<double>(clock::now() - ev.at).count());
                    continue;
                }
                // Review of #3895: kill only when loom-serve can be shown to still be on the given-up request X, and
                // never a request another client started before X. Both are checked under start_mu, right before the
                // kill. loom-serve's own inventory (GET /v1/requests, app/loom_route.h loom_hold) says whether X is
                // the one request it is serving; X queued, or served beside another request, means look again in a
                // second; X gone means loom-serve moved on; no answer we can read means no restart.
                bool said_wait = false;
                for (;;) {
                    if (loom_cancel_quit || g_stop) return;
                    const double after = std::chrono::duration<double>(clock::now() - ev.at).count();
                    std::unique_lock<std::mutex> lock(start_mu);
                    loom::LoomHoldVerdict v;
                    if (const int older = loom_cancel.older_than(ev.backend, ev.start); older > 0) {
                        v.hold = loom::LoomHold::kWait;
                        v.why = std::to_string(older) + " request(s) that started before it are still in flight";
                    } else {
                        const auto now = clock::now();
                        httplib::Client c("127.0.0.1", port);
                        c.set_connection_timeout(std::chrono::seconds(2));
                        c.set_read_timeout(std::chrono::seconds(2));
                        auto r = c.Get("/v1/requests", httplib::Headers{{"X-Loom-Model", b.loom_model}});
                        if (!r || r->status != 200) {
                            v.why = r ? "loom-serve answers /v1/requests with " + std::to_string(r->status)
                                      : std::string("loom-serve did not answer /v1/requests");
                        } else {
                            auto age = [&](LoomCancel::tp t) { return std::chrono::duration<double>(now - t).count(); };
                            std::vector<double> others;
                            for (const auto t : loom_cancel.starts_except(ev.backend, ev.start)) others.push_back(age(t));
                            for (const auto t : probes) others.push_back(age(t));
                            try {
                                v = loom::loom_hold(json::parse(r->body), age(ev.start), others);
                            } catch (const std::exception&) {
                                v.why = "loom-serve's /v1/requests answer is not JSON";
                            }
                        }
                    }
                    if (v.hold == loom::LoomHold::kWait) {
                        lock.unlock();
                        if (!said_wait)
                            std::fprintf(stderr, "1bit serve: loom route: %s; loom-serve has not freed its slot %.0f s later, "
                                                 "but %s: not restarting it; looking again every second\n",
                                         ev.how.c_str(), after, v.why.c_str());
                        said_wait = true;
                        std::this_thread::sleep_for(std::chrono::seconds(1));
                        continue;
                    }
                    if (v.hold == loom::LoomHold::kGone) {
                        std::fprintf(stderr, "1bit serve: loom route: %s; %.0f s later %s: loom-serve moved on, nothing to "
                                             "restart\n", ev.how.c_str(), after, v.why.c_str());
                        break;
                    }
                    if (v.hold == loom::LoomHold::kUnknown) {
                        std::fprintf(stderr, "1bit serve: loom route: %s; loom-serve has not freed its slot %.0f s later, "
                                             "but serve cannot tell whether it is still on that request (%s): not "
                                             "restarting it (engine#3875 known limit)\n",
                                     ev.how.c_str(), after, v.why.c_str());
                        break;
                    }
                    loom_cancel.restarting = true;
                    killed = true;
                    t_kill = clock::now();
                    for (size_t i = 0; i < children.size() && i < backends.size(); ++i) {
                        if (i != ev.backend) continue;
                        old_pid = children[i]->pid();
                        const int others = inflight[i].load();
                        std::fprintf(stderr, "1bit serve: loom route: %s; loom-serve (pid %d) has not freed its slot "
                                             "%.0f s later (limit %.0f s; %s): killing it and starting it again%s\n",
                                     ev.how.c_str(), old_pid, after, loom_cancel.secs, v.why.c_str(),
                                     others > 0 ? (" (" + std::to_string(others) + " request(s) queued behind it get an "
                                                  "error and can retry)").c_str() : "");
                        if (!children[i]->kill_now(std::chrono::seconds(10)))
                            std::fprintf(stderr, "1bit serve: loom route: pid %d did not exit after SIGKILL\n", old_pid);
                        *port_taken[i] = false;
                        children[i] = start_child(backends[i], line_for(i));
                        new_pid = children[i]->pid();
                        ok = children[i]->wait_ready(std::chrono::seconds(600), g_stop);
                        if (ok) warm_backend(children[i]->port(), on_device(backends[i]), backends[i].mtp);
                    }
                    break;
                }
                if (!killed) continue;
                loom_cancel.restarting = false;
                loom_cancel.restarts++;
                const double took = std::chrono::duration<double>(clock::now() - t_kill).count();
                if (ok) {
                    std::fprintf(stderr, "1bit serve: loom route: loom-serve restarted (pid %d -> %d), ready %.1f s after the "
                                         "kill, %.1f s after the request was given up\n",
                                 old_pid, new_pid, took, std::chrono::duration<double>(clock::now() - ev.at).count());
                } else if (!g_stop) {
                    // the main loop sees this and exits non-zero, so Lemonade (or systemd) loads the model again
                    std::lock_guard<std::mutex> wl(wedged_mu);
                    wedged = "loom-serve did not become ready again after a restart for an abandoned request (engine#3875)";
                    return;
                }
            }
        });
    }
    struct JoinLoomCancel {
        std::atomic<bool>& quit;
        std::thread& t;
        ~JoinLoomCancel() { quit = true; if (t.joinable()) t.join(); }
    } join_loom_cancel{loom_cancel_quit, loom_cancel_thread};
    auto is_wedged = [&] {
        std::lock_guard<std::mutex> lock(wedged_mu);
        return !wedged.empty();
    };
    while (all_alive() && !g_stop && !is_wedged()) std::this_thread::sleep_for(std::chrono::milliseconds(200));
    if (is_wedged() && !g_stop) {
        // Kill the wedged backend and exit non-zero: Lemonade's BackendWatchdog sees the process go
        // and loads the model again. Say why, with what the box and the backend said last.
        lifecycle.count_watchdog_kill();
        std::lock_guard<std::mutex> lock(start_mu);
        Child* bad = nullptr;
        for (auto& c : children) if (c->port() == stall.port) bad = c.get();
        if (stall.what.empty()) {
            // not a stall: the backend said it lost its GPU (backend_line)
            std::string why;
            {
                std::lock_guard<std::mutex> wl(wedged_mu);
                why = wedged;
            }
            if (!bad && !children.empty()) bad = children.front().get();
            std::fprintf(stderr, "1bit serve: watchdog: %s (%s backend, pid %d); killing it and exiting so it is "
                                 "started again\n", why.c_str(), device.c_str(), bad ? bad->pid() : -1);
        } else {
            // engine#3626: a backend whose queues a GPU reset took may hang instead of saying so; the kernel log does
            // Only a reset since this backend's last progress (reset_blame_since): a reset that only took another
            // process's queues, hours earlier, is not why this one stalled.
            const double since = reset_blame_since(boot_seconds(), stall.idle, serve_boot0);
            if (const std::string reset = gpu_reset_in_klog(kernel_log_text(), since); !reset.empty())
                std::fprintf(stderr, "1bit serve: watchdog: GPU reset: device lost - the kernel log says, since this backend's "
                                     "last progress: %s\n", reset.substr(0, 200).c_str());
            std::fprintf(stderr, "1bit serve: watchdog: %s on the %s backend (port %d, pid %d) made no progress for %.0f s "
                                 "(limit %.0f s; %llu bytes received in %.0f s); killing it and exiting so Lemonade reloads it\n",
                         stall.what.c_str(), device.c_str(), stall.port, bad ? bad->pid() : -1, stall.idle, stall.limit,
                         (unsigned long long) stall.bytes, stall.age);
        }
        if (const auto t = sysinfo::tctl_celsius()) std::fprintf(stderr, "1bit serve: watchdog: Tctl %.1f C\n", *t);
        if (bad) {
            const auto lines = bad->last_lines(12);
            if (!lines.empty()) std::fprintf(stderr, "1bit serve: watchdog: the backend's last lines:\n");
            for (const auto& l : lines) std::fprintf(stderr, "1bit serve: watchdog: | %s\n", l.c_str());
            if (!bad->kill_now(std::chrono::seconds(10)))
                std::fprintf(stderr, "1bit serve: watchdog: pid %d did not exit after SIGKILL (stuck in the kernel; "
                                     "a GPU reset may be needed)\n", bad->pid());
        }
        for (auto& c : children) if (c.get() != bad) c->kill_now(std::chrono::seconds(5));
        return 1;
    }
    if (backends.size() > 1) {
        std::fprintf(stderr, "1bit serve: requests routed:");
        for (size_t i = 0; i < backends.size(); i++) std::fprintf(stderr, " %s %ld", backends[i].device.c_str(), routed[i].load());
        std::fprintf(stderr, "\n");
    }
    if (g_stop) {
        std::fprintf(stderr, "1bit serve: stopping\n");
        std::lock_guard<std::mutex> lock(start_mu);
        for (auto& c : children) c->stop();
        return 0;
    }
    lifecycle.count_backend_exit();
    std::string how;
#ifndef _WIN32
    {
        std::lock_guard<std::mutex> lock(start_mu);
        for (auto& c : children) if (how.empty() && !c->alive()) how = c->exit_text();
    }
#endif
    std::fprintf(stderr, "1bit serve: a %s backend exited%s%s\n", device.c_str(), how.empty() ? "" : ": ", how.c_str());
    // a graph only a request schedules (a long prompt, a multi-sequence batch) is checked then
    if (const std::string why = metrics.strict_refusal(); !why.empty())
        std::fprintf(stderr, "1bit serve: %s\n", strict_refusal_message(why).c_str());
    return 1;
}

// Runs argv[0] with argv and no shell, and returns its exit code (-1 if it could not run).
// quiet sends the child's stdout and stderr to /dev/null.
int run_program(const std::vector<std::string>& argv, bool quiet) {
    std::vector<char*> args;
    for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
#if defined(_WIN32)
    (void) quiet;
    return static_cast<int>(_spawnvp(_P_WAIT, args[0], args.data()));
#else
    const pid_t pid = ::fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        if (quiet) {
            const int null_fd = ::open("/dev/null", O_WRONLY);
            if (null_fd >= 0) {
                ::dup2(null_fd, 1);
                ::dup2(null_fd, 2);
                ::close(null_fd);
            }
        }
        ::execvp(args[0], args.data());
        ::_exit(127);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0)
        if (errno != EINTR) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

std::string command_text(const std::vector<std::string>& argv) {
    std::string text;
    for (const auto& a : argv) text += (text.empty() ? "\"" : " \"") + a + "\"";
    return text;
}

// The Q4NX cache root: $ONEBIT_Q4NX_CACHE, else ~/.cache/1bit/q4nx. With HOME unset this used to
// be /tmp/.cache, which every local user can write; a cached directory there would be served
// (weights, tokenizer, kernel directory) without knowing who made it. The home directory now
// comes from the user database instead, and serve refuses rather than guess.
// engine#2263: one resolution (app/q4nx_cache.h), shared with `1bit q4nx-cache evict`, so the command sweeps this directory.
std::string q4nx_cache_root() {
    std::string root = q4nx_cache_default_root();
    if (root.empty()) throw std::runtime_error("no home directory for the Q4NX cache: set HOME or ONEBIT_Q4NX_CACHE");
    return root;
}

// Repack a GGUF into a Q4NX model directory with the FLM_Q4NX_Converter
// (Python), cached by GGUF stem so a repeated serve reuses the conversion.
// Override the tool paths with ONEBIT_Q4NX_PYTHON / ONEBIT_Q4NX_CONVERTER and
// the cache root with ONEBIT_Q4NX_CACHE.
// engine#1956: the cache is regenerable scratch, not user data, and nothing ever removed an old entry -- measured at 104 G in
// 29 entries on one box, which closed two lanes' build gates the same day. The bound is a size, not an age, because a busy
// day imports more packs than any age window expires; ONEBIT_Q4NX_CACHE_MAX_GIB=0 restores the old unbounded behaviour.
// The order is least-recently-USED: a cache hit touches its entry (q4nx_cache_touch), here and in npu/q4nx_device.cpp.
// The entry just written is never a candidate, and neither is one younger than the sweep's age window (a serve may be reading
// it) -- see app/q4nx_cache.h for why that is a heuristic rather than a guarantee.
static void q4nx_cache_sweep(const std::string& cache, const std::string& keep) {
    q4nx_cache_touch(keep);              // a reused entry counts as used now: the sweep is LRU by this, not by creation
    q4nx_cache_evict(cache, keep, q4nx_cache_bound_bytes(std::getenv("ONEBIT_Q4NX_CACHE_MAX_GIB")));
}

std::string repack_gguf(const std::string& gguf) {
    const std::string stem = fs::path(gguf).stem().string();
    const std::string cache = q4nx_cache_root();
    const std::string out = cache + "/" + stem;

    const char* py = std::getenv("ONEBIT_Q4NX_PYTHON");
    const std::string python = py ? py : "python3";
    const char* rp = std::getenv("ONEBIT_Q4NX_REPACK");
#ifdef ONEBIT_NPU_REPACK_SCRIPT
    // the package keeps it beside 1bit (scripts/package-linux.sh); a build tree has it at the
    // path CMake wrote, ../src/scripts/repack_gguf.py, which no install layout can mirror
    const std::string script = rp ? rp : packaged_path("scripts/repack_gguf.py", ONEBIT_NPU_REPACK_SCRIPT);
#else
    const std::string script = rp ? rp : "";
#endif
    const char* cv = std::getenv("ONEBIT_Q4NX_CONVERTER");

    // A cache HIT used to return whatever is on disk, which bypasses the repack
    // and therefore the repack's declared-scale guard -- so a dir produced by an
    // older converter (e.g. before the MiniCPM4 embedding_scale / residual_scale
    // / logit_scale fix) would be served silently forever, and the guard would
    // only ever protect freshly built artifacts.  Validate the hit with the same
    // metadata-only scan instead: it reads the GGUF header and config.json, no
    // reconversion and no NPU, so a hit costs milliseconds.  On failure the dir
    // is discarded and rebuilt rather than served.  The provenance-stamp
    // comparison (converter path + commit, q/k-reorder flag) folds into this same
    // gate; until it lands this catches the declared-vs-carried half.
    bool cache_present = fs::exists(out + "/model.q4nx");
    if (cache_present) {
        // Provenance half (docs/npu.md).  Reuse only a dir the converter this build
        // would use now produced: the cache cannot tell, and neither can the
        // declared-vs-carried scan.  The comparison lives in the repack script because
        // that is where the converter resolution lives.  Exit 0 current, 2 cannot tell
        // (fail open, so a missing converter cannot brick serving), else stale.
        const int stamp_rc = script.empty()
                                 ? 2
                                 : run_program({ python, script, "--check-stamp", out }, true);
        if (stamp_rc == 2) {
            static bool stamp_warned = false;
            if (!stamp_warned) {
                stamp_warned = true;
                std::fprintf(stderr, "\n1bit serve: ============================================================\n"
                                     "1bit serve: WARNING: the Q4NX provenance stamp could not be checked\n"
                                     "1bit serve:   for this process, so cached dirs are reused UNVERIFIED.\n"
                                     "1bit serve: ============================================================\n\n");
            }
        } else if (stamp_rc != 0) {
            std::fprintf(stderr, "1bit serve: cached Q4NX dir %s FAILED the provenance check; "
                                 "discarding and re-repacking\n", out.c_str());
            fs::remove_all(out);
            cache_present = false;
        }
    }
    if (cache_present) {
        const char* ck = std::getenv("ONEBIT_Q4NX_CHECK");
        std::string checker = ck ? ck : "";
        if (checker.empty() && !script.empty())
            checker = (fs::path(script).parent_path() / "check_repack_config.py").string();
        if (checker.empty() || !fs::exists(checker)) {
            // This is the ONE state where the guard does not apply, and it applies
            // to every dir for the whole process -- so say it once, unmissably,
            // rather than repeating a line that gets lost in serve output.  A baked
            // path that resolves to a moved/removed checkout must be obvious.
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr,
                    "\n1bit serve: ============================================================\n"
                    "1bit serve: WARNING: the Q4NX declared-scale guard is INACTIVE for\n"
                    "1bit serve:   this process.  No check_repack_config.py was found at\n"
                    "1bit serve:   '%s' and ONEBIT_Q4NX_CHECK is unset, so cached Q4NX\n"
                    "1bit serve:   dirs are reused WITHOUT validation.\n"
                    "1bit serve: ============================================================\n\n",
                    checker.empty() ? "(unresolved)" : checker.c_str());
            }
            q4nx_cache_touch(out);       // a hit is a use: without this the sweep's order is by creation
            return out;
        }
        if (run_program({ python, checker, gguf, out }, true) == 0) {
            q4nx_cache_touch(out);
            return out;
        }
        std::fprintf(stderr, "1bit serve: cached Q4NX dir %s FAILED the declared-scale scan; "
                             "discarding and re-repacking\n", out.c_str());
        fs::remove_all(out);
    }

    if (python.find('/') != std::string::npos && !fs::exists(python))
        throw std::runtime_error("Q4NX repack python not found: " + python + " (set ONEBIT_Q4NX_PYTHON)");
    if (!fs::exists(script)) throw std::runtime_error("Q4NX repack script not found: " + script + " (set ONEBIT_Q4NX_REPACK)");

    std::fprintf(stderr, "1bit serve: repacking %s -> %s ...\n", gguf.c_str(), out.c_str());
    fs::create_directories(out);
    std::vector<std::string> repack = { python, script, gguf, out };
    if (cv) repack.push_back(cv);
    const int rc = run_program(repack, false);
    if (rc != 0 || !fs::exists(out + "/model.q4nx"))
        throw std::runtime_error("GGUF repack failed (rc=" + std::to_string(rc) + "): " + command_text(repack));
    q4nx_cache_sweep(cache, out);        // engine#1956: after the new entry exists, and never evicting it
    return out;
}

// Repack a GGUF into the Q4NX layout the fused lane reads, with
// tools/gguf_to_q4nx.py (docs/npu.md, "From a GGUF").  This is a DIFFERENT
// layout from repack_gguf()'s: the per-op forward's full_i8_*.elf designs read
// the converter's packing, the lane reads the q4_1 tile packing this packer
// writes.  The two are not interchangeable -- the same repacked directory
// answers " Paris" through the forward and the wrong tokens through the lane
// (evidence/gguf-npu-six/task3-fusion-feasibility.md) -- so it goes to its own
// cache dir and the two never alias.
//
// Returns the directory, or "" when the lane layout cannot be produced for this
// GGUF (an architecture the packer does not model, or a missing tool/tokenizer),
// so the caller falls back to the per-op forward instead of failing.
std::string repack_gguf_lane(const std::string& gguf, const std::string& lane_dir) {
    const std::string stem = fs::path(gguf).stem().string();
    const std::string cache = q4nx_cache_root();
    const std::string out = cache + "/" + stem + "-lane";

    const char* py = std::getenv("ONEBIT_Q4NX_PYTHON");
    const std::string python = py ? py : "python3";
    const char* lp = std::getenv("ONEBIT_Q4NX_LANE_PACK");
#ifdef ONEBIT_NPU_LANE_PACK_SCRIPT
    const std::string script = lp ? lp : packaged_path("tools/gguf_to_q4nx.py", ONEBIT_NPU_LANE_PACK_SCRIPT);
#else
    const std::string script = lp ? lp : "";
#endif
    if (script.empty() || !fs::exists(script)) {
        std::fprintf(stderr, "1bit serve: lane layout packer not found (%s); using the per-op forward\n",
                     script.empty() ? "(unset ONEBIT_Q4NX_LANE_PACK)" : script.c_str());
        return {};
    }
    // The GGUF's own vocabulary is not converted to a tokenizer.json; the lane
    // reads the model directory's.  Take it from the lane's model directory (a
    // lane kernel dir is conventionally <model dir>/npu) unless told otherwise.
    std::string tok = std::getenv("ONEBIT_NPU_LANE_TOKENIZER") ? std::getenv("ONEBIT_NPU_LANE_TOKENIZER") : "";
    if (tok.empty()) {
        const fs::path parent = fs::path(lane_dir).parent_path();
        if (fs::exists(parent / "tokenizer.json")) tok = parent.string();
    }
    const bool cached = fs::exists(out + "/model.q4nx") && !std::getenv("ONEBIT_Q4NX_LANE_REPACK");
    if (!cached) {
        if (fs::exists(out)) fs::remove_all(out);
        std::fprintf(stderr, "1bit serve: repacking %s -> %s (fused-lane layout) ...\n", gguf.c_str(), out.c_str());
        fs::create_directories(out);
        std::vector<std::string> cmd = { python, script, "pack", gguf, out };
        if (!tok.empty()) { cmd.push_back("--tokenizer"); cmd.push_back(tok); }
        const int rc = run_program(cmd, true);
        if (rc != 0 || !fs::exists(out + "/model.q4nx")) {
            fs::remove_all(out);
            std::fprintf(stderr, "1bit serve: %s is not packable in the fused-lane layout (rc=%d); "
                                 "using the per-op forward\n", gguf.c_str(), rc);
            return {};
        }
    }
    // A lane model directory must carry a tokenizer.json (npu/tokenizer.cpp).
    if (!fs::exists(out + "/tokenizer.json")) {
        if (tok.empty() || !fs::exists(fs::path(tok) / "tokenizer.json")) {
            std::fprintf(stderr, "1bit serve: fused-lane layout has no tokenizer (set "
                                 "ONEBIT_NPU_LANE_TOKENIZER); using the per-op forward\n");
            return {};
        }
        fs::copy_file(fs::path(tok) / "tokenizer.json", fs::path(out) / "tokenizer.json",
                      fs::copy_options::overwrite_existing);
        if (fs::exists(fs::path(tok) / "tokenizer_config.json"))
            fs::copy_file(fs::path(tok) / "tokenizer_config.json", fs::path(out) / "tokenizer_config.json",
                          fs::copy_options::overwrite_existing);
    }
    q4nx_cache_sweep(cache, out);        // engine#1956: the lane layout lands in the same cache, so it sweeps too
    return out;
}

void usage(FILE* out) {
    std::fprintf(out,
                 "usage: 1bit serve -m <model> [--port 8000] [--host 127.0.0.1]\n"
                 "                  [--device auto|npu|hrx|hybrid|cpu] [--ctx-size N] [--alias NAME]\n"
                 "                  [--llama-server PATH] [--hrx-libhsa PATH]\n"
                 "                  [--prefill-provider PATH]   --device hybrid: the program that prefills each prompt\n"
                 "                  (the NPU engine) and writes its KV for llama-server, which decodes it on HRX\n"
                 "                  (or ONEBIT_HYBRID_PREFILL; ONEBIT_HYBRID_ELFS passes --elfs; docs/hybrid.md)\n"
                 "                  [--hrx-cwsr-placement=auto|on|off]   engine#315: HRX backends get HSA_USE_SVM=0\n"
                 "                  HSA_USERPTR_FOR_PAGED_MEM=0 HRX_ALLOW_NO_SVM=1, which puts the CWSR save area in\n"
                 "                  GTT. auto (the default) always does this; off, or HRX_SVM=1, turns it off (docs/hrx.md)\n"
                 "                  [--mtp HEAD.gguf] [--mtp-max N] [--mtp-p-min P]   multi-token prediction (hrx, cpu)\n"
                 "                  [--ple-sidecar DIR]   qwen4exp per-layer n-gram table from a CIRUPLE1 sidecar\n"
                 "                                    (ple.manifest.json + ple.payload.bin + ple.scale.bf16): one\n"
                 "                                    SHA-256-checked 4 KiB page per lookup (engine#3853)\n"
                 "                  [--precise]             re-prefill each request in full: follow-up turns come out\n"
                 "                                          identical to a cold run, at the cost of the TTFT (ONEBIT_PRECISE=1)\n"
                 "                  [--reasoning-budget N]  default thinking budget for chat requests that carry no\n"
                 "                                          reasoning_budget_tokens field: -1 no default (unrestricted), 0 close\n"
                 "                                          the think block at once, N > 0 tokens. A request field 0/N overrides\n"
                 "                                          it; a request -1 means 'use this default' (unlimited only when no\n"
                 "                                          --reasoning-budget is set)\n"
                 "                  [--no-mtp]   own-head drafting is off by default on hrx; with ONEBIT_DEFAULT_DRAFT=1\n"
                 "                  a GGUF's own MTP head drafts with it; this flag (or ONEBIT_NO_MTP=1) turns that off\n"
                 "                  [--dflash DRAFT.gguf]   DFlash draft model instead of --mtp; --mtp-max/--mtp-p-min apply\n"
                 "                  [--moe-slots N|auto] [--moe-subst R] [--moe-prefetch N]   stream MoE experts from the file,\n"
                 "                                    N held in RAM (auto: what fits); R: resident experts stand in for missing\n"
                 "                                    ones; prefetch N layers ahead (default 0). Opt-in on HRX source builds\n"
                 "                                    only; streamed path loses fused o_proj/routed_ffn (docs/moe-streaming.md)\n"
                 "                  [--moe-predict off|router|block]   what the prefetch predicts the next layer's experts with:\n"
                 "                                    router (cheap) or block (that layer's own mixer block; untested on\n"
                 "                                    device). Only with --moe-slots. Default off\n"
                 "                  [--mmproj MMPROJ.gguf]   images in chat messages (hrx, cpu)\n"
                 "                  [--audio-model DIR]   speech to text: a Whisper ONNX pair + vocabulary in DIR\n"
                 "                                    (encoder_model.onnx, decoder_model.onnx, vocab.json; the\n"
                 "                                    published exports keep the two graphs under onnx/), served at\n"
                 "                                    POST /v1/audio/transcriptions on this process's llama-server\n"
                 "                                    route, so not with --device npu/--pm/--laya/--embed/--rerank.\n"
                 "                                    Absent from a -DONEBIT_NPU_HOST=OFF build (docs/serve.md)\n"
"                  [--lora ADAPTER.gguf]   a llama.cpp LoRA adapter on this GGUF base, e.g. one Unsloth\n"
"                                    Studio saved (hrx, cpu); repeatable. Its tensors are checked against\n"
"                                    the base first, so a wrong adapter is refused by name\n"
"                  [--lora-scaled ADAPTER.gguf SCALE]   the same at a scale other than 1; SCALE or\n"
                 "                                    ADAPTER.gguf:SCALE (docs/lora.md)\n"
                 "                  [--ple FILE,...] (alias --shard)   extra GGUF file(s) for the model: the PLE/engram\n"
                 "                                    table a Qwen4-class model ships as its own GGUF (PaoAI -PLE-*, unsloth\n"
                 "                                    engram/*). Unset, one sibling -PLE-*.gguf is attached when the model's\n"
                 "                                    metadata says its graph needs a table (engine#3852)\n"
                 "                  [--parallel N]   N requests decoded together (continuous batching)\n"
                 "                  [--ctk T] [--ctv T]   KV cache types (f16 default; q8_0 halves the KV read at long context —\n"
                 "                                    an accuracy decision, so it is asked for and never defaulted)\n"

                 "                  [--embed MODEL.gguf] [--rerank MODEL.gguf]   RAG: /v1/embeddings and /v1/rerank\n"
                 "                  [--embedding | --reranking]   serve the model itself as an embedding or reranking model\n"
                 "                  ONEBIT_LOOM_EMBED=1 with --embedding -m <Loom card directory>: serve the card on xdna\n"
                 "                                    (disabled by default; docs/loom-route.md)\n"
                 "                  [--npu-opt KEY=VALUE ...]   an option for a private NPU route (docs/npu.md)\n"
                 "                  [--kernels DIR]   with -m <Ryzen AI OGA pack dir>: the full-ELF designs built for the\n"
                 "                  container the pack imports to (same setting as ONEBIT_NPU_KERNELS; docs/npu.md)\n"
                 "                  [--npu-streams N]   with --device npu: this serve is one of N sharing the NPU\n"
                 "                  (default 1, the device exclusive; docs/npu.md)\n"
                 "                  [--prefix-slots N] [--prefix-cache-mb N] [--prefix-min-gain N]   the prompt prefix cache\n"
                 "                  (docs/npu.md; 0 slots turns it off). Unset keeps the forward's defaults: 8 / 4096 / 128\n"
                 "                  [--prefix-pin]   keep the part a request shares with the previous one (one system prompt, many questions)\n"
                 "                  [--flash]   with --device npu: the single-turn profile, --ctx-size 1024 plus --prefix-pin\n"
                 "                  (a system turn shorter than --prefix-min-gain, 128 by default, is not pinned)\n"
                 "                  [--load-queue-ms N]   a load refused because another client holds the NPU array\n"
                 "                  waits at most N ms for it to free before the driver is called dead\n"
                 "                  (default 45000; 0 refuses at once; docs/npu.md)\n"
                 "                  [--laya | --laya-model DIR] [--route-policy FILE]   with --device auto, Laya classifies\n"
                 "                  each conversation and the route policy picks its device (docs/laya.md)\n"
                 "                  [--laya-models FILE (no -m) --laya]   several models behind one port: Laya picks\n"
                 "                  the model and its device for each request with model auto (docs/laya-models.md)\n"                 "                  [--recipes FILE | --no-recipes]   tuned llama-server settings per model and route\n"
                 "                  (default: config/recipes.json, built in; docs/recipes.md)\n"
                 "                  [--loom-routes FILE] [--loom-serve PATH] [--loom-cards DIR] [--no-loom]   the GPU\n"
                 "                  route per model: a .gguf with an entry (default: config/loom-routes.json, built in: the\n"
                 "                  models that passed the gate) is served by loom-serve (ONEBIT_LOOM_SERVE) with\n"
                 "                  its Loom card (relative cards under ONEBIT_LOOM_CARDS); any other model, or --no-loom\n"
                 "                  (ONEBIT_NO_LOOM=1), takes the llama.cpp route (docs/loom-route.md)\n"
                 "                  [--exl3]   with -m <EXL3 checkpoint dir>: enable the default-off EXL3 loader (also\n"
                 "                  ONEBIT_EXL3=1): parse config + safetensors index, validate the EXL3 inventory and\n"
                 "                  map tensors to graph slots; loader only, no EXL3 kernels yet (docs/serve.md)\n"
                 "                  [--allow-untested[=ID,...]] [--loom-community FILE]   also serve an UNTESTED community\n"
                 "                  Loom card (registry/loom-community.json, built in) for this .gguf: every entry, or the\n"
                 "                  named ones (ONEBIT_LOOM_ALLOW_UNTESTED); fetched on first use and sha256-checked; a\n"
                 "                  non-permissive licence must be accepted once (`1bit models accept-licence`)\n"
                 "                  [--no-fetch]   never fetch a Loom card (HF_HUB_OFFLINE=1 too): a route whose gated\n"
                 "                  community card is not installed yet takes the llama.cpp route, with one line\n"
                 "                  [--template-pin FILE | --no-template-pin] [--template-pin-strict]   a GGUF's\n"
                 "                  tokenizer.chat_template is a program that runs on every request: the load logs\n"
                 "                  its sha256, and a pin (default: config/template-pins.json, built in) is compared\n"
                 "                  with it -- a mismatch warns, --template-pin-strict (ONEBIT_TEMPLATE_PIN_STRICT=1)\n"
                 "                  refuses the load (docs/serve.md, \"Chat template\")\n"
                 "                  [--pm [--pm-experts FILE] [--pm-router model|laya] [--lemonade-url URL]]   Project Manager: the model answers or\n"
                 "                  delegates each chat to an expert model Lemonade runs (default experts:\n"
                 "                  config/pm-experts.json, built in; URL default http://127.0.0.1:8000; docs/pm.md)\n"
                 "                  [--pm-spawn-url URL]   with --pm: the tool spawn_worker asks this executor, a local\n"
                 "                  http:// URL (off by default), to start a long-running agent worker (docs/pm.md)\n"
                 "                  [--pm-plan-roster FILE] [--pm-plan-log DIR] [--pm-plan-workdir DIR]\n"
                 "                  [--pm-plan-allow a,b,c]   with --pm: a request carrying a \"plan\" field runs the\n"
                 "                  plan executor (roster default config/laya-models-pm.json, built in; log default\n"
                 "                  $XDG_STATE_HOME/1bit/plan-runs; commands allowlisted, docs/zaya-plan.md)\n"
                 "                  [--no-mem-check | --mem-check]   before a .gguf loads, serve estimates its memory and\n"
                 "                  refuses one that does not fit (--no-mem-check or ONEBIT_MEM_CHECK=0: skip;\n"
                 "                  --mem-check: print the estimate and exit, 0 fits, 3 does not; docs/serve.md)\n"
                 "                  [--watchdog SECS] [--watchdog-prompt-tps N]   a request with no progress from its backend\n"
                 "                  for SECS (default 120, or $ONEBIT_WATCHDOG_SECS; 0 = off), plus prompt tokens / N\n"
                 "                  (default 50) before its first byte, kills the backend and exits non-zero so Lemonade\n"
                 "                  reloads it (docs/serve.md)\n"
                 "                  [--placement-report]   every graph: the op types HRX placed on the CPU, their\n"
                 "                  counts and the graph split count; prints the worst graph again when a later\n"
                 "                  one has more off HRX (passes -lv 4 to llama-server; engine #390)\n"
                 "                  [--strict-device | --no-strict-device]   on HRX a node that would run on the CPU\n"
                 "                  refuses the load by default, naming its op and shape; --strict-device adds the\n"
                 "                  every-graph report (as --placement-report) and checks it; --no-strict-device\n"
                 "                  (or ONEBIT_STRICT_DEVICE=0) lets HRX leave such nodes on the CPU (engine #390)\n"
                 "                  [--print-backend]   print the llama-server serve would start (argv and env, one\n"
                 "                  JSON line) and exit: 0 printed, 3 does not fit, 5 the route needs serve itself\n"
                 "                  (NPU, --pm, --laya, --embed/--rerank); Lemonade's onebit recipe starts\n"
                 "                  it directly, one hop (docs/serve.md)\n"
                 "                  [--llama-child]   serve the GGUF route with the HRX llama-server child instead of\n"
                 "                  in this process. The default since 12-13: one process, one binary, no child;\n"
                 "                  features only the child implements (--systemone,\n"
                 "                  MoE streaming, RAG beside a chat model) select it on their own\n"
                 "                  and say why. Kept for one release (engine#3847)\n"
                 "                  [--native-only]   refuse a GGUF this engine cannot load natively instead of\n"
                 "                  serving it through Lemonade's own backend (the default, engine#3849)\n"
                 "                  [--through llamacpp]   serve through Lemonade's llamacpp (vulkan) backend even\n"
                 "                  where native works, for an A/B; never counted native (docs/serve.md)\n"
                 "                  [--lemonade-cache DIR]   lemond's cache dir, where its backends are installed\n"
                 "                  (default: $LEMONADE_CACHE_DIR, $CACHE_DIRECTORY, $XDG_CACHE_HOME/lemonade,\n"
                 "                  ~/.cache/lemonade, /var/cache/lemonade)\n"
                 "                  [--print-backend-env]   as --print-backend, but only the environment, one\n"
                 "                  NAME=VALUE line each (lemonade-hrx, stock Lemonade's HRX recipe: docs/lemonade.md)\n"
                 "  <model>: an NPU model directory (model.q4nx + npu/, or one a private NPU route serves),\n"
                 "           or a .gguf file\n");
}

}  // namespace

// `1bit models`: the community Loom cards (registry/loom-community.json) and the licences accepted on this machine
// (engine#3840). `list` shows each entry's gate label and weights licence; `accept-licence` records one licence once.
int run_models(int argc, char** argv) {
    std::vector<std::string> args(argv, argv + argc);
    std::string file, models_dir = "/data/models";
    bool json_out = false, all = false, allow_untested = false, room_only = false;
    uint64_t data_mb = 0, used_mb = 0;
    bool data_given = false, used_given = false;  // 0 is a legal --used-mb: an empty stick
    std::vector<std::string> select, rest;
    const auto parse_mb = loom::plan_parse_mb;  // digits only: empty, signed or trailing text is a usage error
    if (const char* d = std::getenv("ONEBIT_MODELS_DIR"); d && *d) models_dir = d;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--loom-community" && i + 1 < args.size()) file = args[++i];
        else if (args[i] == "--json") json_out = true;
        else if (args[i] == "--all") all = true;
        // engine#3868 part 2: the plan's inputs. --data-mb/--used-mb exist for tests and for an image build, where the
        // partition is a number mkimage.sh is about to create; otherwise both are measured on --models-dir.
        else if (args[i] == "--models-dir" && i + 1 < args.size()) models_dir = args[++i];
        else if (args[i] == "--data-mb" && i + 1 < args.size()) {
            // digits only: strtoull alone turns "-5" into 1.8e19 MB (everything fits) and "204800x" into 204800
            if (!parse_mb(args[++i], data_mb)) {
                std::fprintf(stderr, "1bit models plan: --data-mb wants a count of MiB, got %s\n", args[i].c_str());
                return 2;
            }
            data_given = true;
        }
        else if (args[i] == "--used-mb" && i + 1 < args.size()) {
            if (!parse_mb(args[++i], used_mb)) {
                std::fprintf(stderr, "1bit models plan: --used-mb wants a count of MiB, got %s\n", args[i].c_str());
                return 2;
            }
            used_given = true;
        }
        else if (args[i] == "--select" && i + 1 < args.size()) {
            std::string list = args[++i];
            size_t at = 0;
            while (at <= list.size()) {
                const size_t comma = list.find(',', at);
                const std::string one = list.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
                if (!one.empty()) select.push_back(one);
                if (comma == std::string::npos) break;
                at = comma + 1;
            }
        } else if (args[i] == "--allow-untested") allow_untested = true;
        else if (args[i] == "--room-mb") room_only = true;
        else rest.push_back(args[i]);
    }
    const std::string sub = rest.empty() ? "" : rest[0];
    auto usage = [] {
        std::fprintf(stderr,
                     "usage: 1bit models list [--all] [--json] [--loom-community FILE]\n"
                     "         community Loom cards: gate label (gated / UNTESTED / gate-fail), size, weights licence\n"
                     "         (--all: also gate-fail entries)\n"
                     "       1bit models accept-licence <licence | OWNER/REPO>   accept a weights licence once, on this machine,\n"
                     "         so `1bit serve --allow-untested` may serve cards under it (stored in ONEBIT_LICENCE_STORE,\n"
                     "         default ~/.config/1bit/accepted-licences.json)\n"
                     "       1bit models licences   the licences accepted here\n"
                     "       1bit models installed [--json] [--models-dir DIR]\n"
                     "         what this machine carries, from <models>/models.json (the record 1bit-model-get writes):\n"
                     "         bucket, `shipped` or `fetched`, where the bytes came from, and the file count/size\n"
                     "       1bit models plan [--select id[,id]] [--allow-untested] [--json] [--models-dir DIR]\n"
                     "                        [--data-mb N] [--used-mb N] [--room-mb]\n"
                     "         what would go on this machine and whether it fits: size, licence and gate per model, the\n"
                     "         reserve kept for KV/cache/logs (16 GiB or a quarter of the partition, whichever is larger),\n"
                     "         the default set (gated entries that fit), and why nothing fits when nothing does\n"
                     "         (--models-dir: where the partition is measured, default ONEBIT_MODELS_DIR or /data/models;\n"
                     "          --data-mb/--used-mb: numbers instead of a measurement; --room-mb: print the room and exit\n"
                     "          without consulting refusals, for the console's sh)\n");
        return 2;
    };
    const std::string store = licence_store_path();
    if (sub == "licences") {
        const json j = loom::read_licence_store(store);
        if (json_out) { std::printf("%s\n", j.dump(1).c_str()); return 0; }
        for (const auto& [k, v] : j["accepted"].items())
            std::printf("%s  accepted %s\n", k.c_str(), v.value("at", "?").c_str());
        return 0;
    }
    // engine#4058: `<models>/models.json` is the per-stick record `1bit-model-get` writes: which buckets this machine
    // carries, and for each whether the image shipped it or a fetch put it there, with the repository/revision the
    // bytes were verified against. The appliance's `1bit-models-verify` prints its own lines from the same fields; the
    // engine could not read the record at all, so the console's picker had nothing to join against.
    if (sub == "installed") {
        const std::string path = models_dir + "/models.json";
        std::ifstream f(path);
        if (!f) {
            if (json_out) { std::printf("[]\n"); return 0; }
            std::printf("1bit models installed: no record at %s (nothing has been fetched onto this machine, and the "
                        "image's own models carry no record)\n", path.c_str());
            return 0;
        }
        json doc;
        try {
            doc = json::parse(f);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "1bit models installed: %s is not readable JSON (%s)\n", path.c_str(), e.what());
            return 1;
        }
        const json* models = doc.contains("models") && doc["models"].is_object() ? &doc["models"] : nullptr;
        if (models == nullptr) {
            std::fprintf(stderr, "1bit models installed: %s carries no `models` object, so it is not a record this "
                                 "build can read\n", path.c_str());
            return 1;
        }
        std::vector<std::string> shipped;
        if (doc.contains("shipped") && doc["shipped"].is_array())
            for (const auto& s : doc["shipped"])
                if (s.is_string()) shipped.push_back(s.get<std::string>());
        json out = json::array();
        std::vector<std::string> names;
        for (const auto& kv : models->items()) names.push_back(kv.key());
        std::sort(names.begin(), names.end());
        for (const auto& name : names) {
            const json& files = (*models)[name];
            // The origin phrase is the one `1bit-models-verify` prints: the repositories and revisions a fetch was told
            // to use, the release's own revision, or the release alone.
            std::set<std::string> repos, revs;
            uint64_t bytes = 0, count = 0;
            if (files.is_array())
                for (const auto& f : files) {
                    if (!f.is_object()) continue;
                    ++count;
                    bytes += f.value("size", uint64_t(0));
                    const std::string repo = f.value("repo", std::string());
                    const std::string rev = f.value("revision", std::string());
                    if (!repo.empty() && !rev.empty()) repos.insert(repo + "@" + rev.substr(0, 12));
                    else if (!rev.empty()) revs.insert(rev.substr(0, 12));
                }
            std::string origin;
            if (!repos.empty()) {
                origin = "hub ";
                bool first = true;
                for (const auto& r : repos) { origin += (first ? "" : ", ") + r; first = false; }
            } else if (!revs.empty()) {
                origin = "release@";
                bool first = true;
                for (const auto& r : revs) { origin += (first ? "" : ", ") + r; first = false; }
            } else {
                origin = "release";
            }
            const bool shipped_on_image = std::find(shipped.begin(), shipped.end(), name) != shipped.end();
            if (json_out) {
                out.push_back({{"name", name}, {"origin", origin}, {"shipped", shipped_on_image},
                               {"files", count}, {"bytes", bytes}});
                continue;
            }
            std::printf("%-32s %-10s %-40s %llu file(s), %.2f GB\n", name.c_str(),
                        shipped_on_image ? "shipped" : "fetched", origin.c_str(),
                        static_cast<unsigned long long>(count), double(bytes) / 1e9);
        }
        if (json_out) std::printf("%s\n", out.dump(1).c_str());
        else if (names.empty()) std::printf("1bit models installed: %s names no model\n", path.c_str());
        return 0;
    }
    loom::LoomCommunity reg;
    try {
        reg = load_loom_community(file);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "1bit models: %s\n", e.what());
        return 1;
    }
    if (sub == "list") {
        json out = json::array();
        for (const auto& e : reg.entries) {
            if (e.gate == "gate-fail" && !all) continue;
            const std::string key = loom::licence_key(e);
            const bool ok = loom::licence_accepted(store, key);
            const std::string label = e.gate == "gate-pass" ? "gated" : e.gate == "untested" ? "UNTESTED" : "gate-fail";
            if (json_out) {
                json row = {{"id", e.id}, {"revision", e.revision}, {"gate", label}, {"gate_link", e.gate_link},
                            {"checkpoint", e.ck_repo + "/" + e.ck_file}, {"bytes", e.bytes},
                            {"licence", loom::licence_json(e)}, {"licence_key", key}, {"licence_accepted", ok}};
                if (!e.current_revision.empty()) row["current"] = {{"revision", e.current_revision}, {"gate", "untested"}};
                out.push_back(std::move(row));
                continue;
            }
            // engine#3890: the gate label belongs to the pinned commit; upstream's newer commit is named, untested
            const std::string moved = e.current_revision.empty() ? std::string()
                : "  [" + label + " at " + e.revision.substr(0, 8) + "; current " + e.current_revision.substr(0, 8) + " untested]";
            std::printf("%-9s %-60s %6.1f GB  licence: %s%s%s\n", label.c_str(), (e.id + "@" + e.revision.substr(0, 12)).c_str(),
                        double(e.bytes) / 1e9, loom::licence_label(e).c_str(),
                        key.empty() ? "" : ok ? "  [accepted]" : ("  [not accepted: 1bit models accept-licence " + key + "]").c_str(),
                        moved.c_str());
        }
        if (json_out) std::printf("%s\n", out.dump(1).c_str());
        else std::printf("UNTESTED = not gated by 1bit: served only with `1bit serve --allow-untested`, never by default\n");
        return 0;
    }
    if (sub == "plan") {
        // The partition is measured, not assumed (engine#3868 acceptance 1: "the plan is computed against real free
        // space"). A caller that knows better - an image build about to create the partition - passes the numbers.
        if (!data_given || !used_given) {
#if defined(_WIN32)
            // engine#3883 Windows: no statvfs; std::filesystem::space asks the volume (GetDiskFreeSpaceExW)
            std::error_code sec;
            fs::path probe = models_dir.empty() ? fs::current_path(sec).root_path() : fs::path(models_dir);
            fs::space_info si = fs::space(probe, sec);
            if (sec && probe.has_parent_path()) si = fs::space(probe.parent_path(), sec);  // not created yet: its parent
            if (sec) {
                std::fprintf(stderr, "1bit models plan: cannot measure %s; pass --data-mb and --used-mb\n",
                             probe.string().c_str());
                return 1;
            }
            const uint64_t total_mb = uint64_t(si.capacity) / loom::kMiB;
            const uint64_t avail_mb = uint64_t(si.available) / loom::kMiB;
#else
            struct statvfs st = {};
            const std::string probe = models_dir.empty() ? "/" : models_dir;
            if (::statvfs(probe.c_str(), &st) != 0) {
                // the models dir may not exist yet on a fresh stick: measure its parent instead of refusing
                std::string parent = probe;
                while (parent.size() > 1 && parent.back() != '/') parent.pop_back();
                if (!parent.empty() && parent != probe && ::statvfs(parent.c_str(), &st) == 0) {
                    // fall through with the parent's numbers
                } else {
                    std::fprintf(stderr, "1bit models plan: cannot measure %s; pass --data-mb and --used-mb\n", probe.c_str());
                    return 1;
                }
            }
            const uint64_t unit = uint64_t(st.f_frsize ? st.f_frsize : st.f_bsize);
            const uint64_t total_mb = unit ? (uint64_t(st.f_blocks) * unit) / loom::kMiB : 0;
            const uint64_t avail_mb = unit ? (uint64_t(st.f_bavail) * unit) / loom::kMiB : 0;
#endif
            if (!data_given) data_mb = total_mb;
            if (!used_given) used_mb = total_mb > avail_mb ? total_mb - avail_mb : 0;
        }
        const loom::ModelPlan plan =
            loom::plan_models(reg, loom::licence_accepted_keys(store), select, allow_untested, data_mb, used_mb);
        if (room_only) {
            std::printf("%llu\n", (unsigned long long)plan.room_mb);
            return 0;
        }
        if (json_out) {
            std::printf("%s\n", plan.to_json().dump(1).c_str());
            return plan.fits ? 0 : 1;
        }
        std::printf("data:    %llu MB on %s\n", (unsigned long long)data_mb, models_dir.c_str());
        std::printf("used:    %llu MB already there\n", (unsigned long long)used_mb);
        std::printf("reserve: %llu MB for KV/cache/logs (16 GiB floor, or a quarter of the partition)\n",
                    (unsigned long long)plan.reserve_mb);
        std::printf("room:    %llu MB for models\n", (unsigned long long)plan.room_mb);
        size_t not_selected = 0;
        for (const auto& r : plan.rows) {
            const double gb = double(r.bytes) / 1e9;
            if (!r.refused.empty()) {
                std::printf("  %-8s %-44s %6.1f GB  licence: %s\n    refused: %s\n", "-", r.id.c_str(), gb,
                            r.licence.c_str(), r.refused.c_str());
                continue;
            }
            if (!r.selected) {
                // the registry is long (577 entries): the default set and the refusals are what a person reads
                ++not_selected;
                continue;
            }
            std::printf("  %-8s %-44s %6.1f GB  licence: %s\n", r.by_default ? "default" : "select", r.id.c_str(), gb,
                        r.licence.c_str());
        }
        if (not_selected)
            std::printf("  (%zu entry(s) not selected: size, licence or gate - `1bit models list` shows them)\n",
                        not_selected);
        std::printf("total:   %zu model(s), %llu MB\n", plan.selected(), (unsigned long long)plan.selected_mb);
        if (!plan.fits) {
            if (plan.refused() > 0)
                std::printf("does not fit: %zu model(s) could not go on the stick (the refusals above)\n",
                            plan.refused());
            else if (plan.min_default_mb == 0)
                std::printf("does not fit: the registry carries no gated entry, so there is nothing to put on the stick\n"
                            "            (`1bit models list --all` shows every entry and its gate)\n");
            else if (plan.room_mb == 0)
                std::printf("does not fit: the reserve alone is %llu MB of a %llu MB partition: grow the data partition\n"
                            "            (the picker on the stick may grow data-mb as far as the medium allows)\n",
                            (unsigned long long)plan.reserve_mb, (unsigned long long)plan.data_mb);
            else
                std::printf("does not fit: no default model fits in the %llu MB that is left (the smallest is %llu MB;\n"
                            "            name one with --select to see its own refusal)\n",
                            (unsigned long long)plan.room_mb, (unsigned long long)plan.min_default_mb);
            return 1;
        }
        std::printf("fits:    %llu MB used, %llu MB left\n", (unsigned long long)plan.selected_mb,
                    (unsigned long long)(plan.room_mb - plan.selected_mb));
        return 0;
    }
    if (sub == "accept-licence" && rest.size() == 2) {
        const std::string want = rest[1];
        const loom::CommunityEntry* shown = nullptr;
        std::string key;
        for (const auto& e : reg.entries)
            if (e.id == want) { shown = &e; key = loom::licence_key(e); break; }
        if (!shown)
            for (const auto& e : reg.entries)
                if (loom::licence_key(e) == want) { shown = &e; key = want; break; }
        if (!shown) {
            std::fprintf(stderr, "1bit models: %s is neither a community entry nor a licence one of them needs "
                                 "(`1bit models list` shows them)\n", want.c_str());
            return 1;
        }
        if (key.empty()) {
            std::printf("%s: its licences are permissive (%s); nothing to accept\n", shown->id.c_str(),
                        loom::licence_label(*shown).c_str());
            return 0;
        }
        std::printf("licence: %s\n", key.c_str());
        std::printf("terms:   %s\n", loom::licence_label(*shown).c_str());
        if (shown->noncommercial) std::printf("NON-COMMERCIAL USE ONLY: these weights may not be used commercially\n");
        if (shown->licence_weights.empty())
            std::printf("the publisher states no licence for these weights: you accept using them as published, at your own risk\n");
        std::string why;
        if (!loom::accept_licence(store, key, loom::licence_label(*shown), why)) {
            std::fprintf(stderr, "1bit models: %s\n", why.c_str());
            return 1;
        }
        std::printf("accepted on this machine (%s); it covers every card under this licence\n", store.c_str());
        return 0;
    }
    return usage();
}

int run_serve(int argc, char** argv) {
    Options o;
    auto parse_reasoning_budget = [](const std::string& v) -> int {
        try {
            size_t pos = 0;
            const long long n = std::stoll(v, &pos);
            if (pos == v.size() && n >= -1 && n <= 0x7fffffffLL) return int(n);
        } catch (...) {}
        throw std::runtime_error("--reasoning-budget takes -1 (no default/unrestricted), 0 (close the thinking block "
                                 "at once) or N > 0 tokens, not '" + v + "'");
    };
    if (const char* e = std::getenv("ONEBIT_MEM_CHECK"); e && std::string(e) == "0") o.mem_check = false;
    // ONEBIT_PRECISE=1 is the same as --precise (every request re-prefills its conversation in full)
    if (const char* e = std::getenv("ONEBIT_PRECISE"); e && *e && std::string(e) != "0") o.precise = true;
    if (const char* e = std::getenv("ONEBIT_WATCHDOG_SECS"); e && *e) o.watchdog.secs = std::atof(e);
    // ONEBIT_TEMPLATE_PIN_STRICT=1 is the same as --template-pin-strict
    if (const char* e = std::getenv("ONEBIT_TEMPLATE_PIN_STRICT"); e && *e && std::string(e) != "0") o.template_pin_strict = true;
    // ONEBIT_STRICT_DEVICE=0 / 1 (app/hrx_strict.h); a flag on the command line wins
    o.strict = strict_from_env(std::getenv("ONEBIT_STRICT_DEVICE"));
    bool strict_flag = false, no_strict = false;
    for (int i = 0; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "-m" || a == "--model") o.model = next();
        else if (a == "-p" || a == "--port") o.port = std::stoi(next());
        else if (a == "--host") o.host = next();
        else if (a == "--device") o.device = next();
        else if (a == "-c" || a == "--ctx-size") o.ctx_size = std::stoi(next());
        else if (a == "-fa" || a == "--flash-attn") o.flash_attn = next();
        else if (a == "--alias") o.alias = next();
        else if (a == "--llama-server") o.llama_server = next();
        else if (a == "--zinc")
            throw std::runtime_error("--zinc was removed with the engine's ZINC build (docs/serve.md)");
        else if (a == "--ds4") { (void) next(); throw std::runtime_error("--ds4 was removed with --device ds4 (2026-11-02)"); }
        else if (a == "--ssd-streaming") o.ssd_streaming_removed = true;
        else if (a == "--hrx-libhsa") o.hrx_libhsa = next();
        else if (a == "--hrx-cwsr-placement") o.cwsr_placement = parse_cwsr_placement(next());
        else if (a.rfind("--hrx-cwsr-placement=", 0) == 0)
            o.cwsr_placement = parse_cwsr_placement(a.substr(std::string("--hrx-cwsr-placement=").size()));
        else if (a == "--mlx-server")
            throw std::runtime_error("--mlx-server was removed with the engine's MLX route; Lemonade's own MLX backend serves Apple Silicon (docs/lemonade.md)");
        else if (a == "--prefill-device" || a == "--prefill-min-tokens" || a == "--lean" || a == "--adaptive" ||
                 a == "--adaptive-at" || a == "--long-model" || a == "--long-from")
            // RFC #213 stage 3: these ran on the Vulkan and ROCm builds the engine no longer ships
            throw std::runtime_error(a + " was removed with the engine's Vulkan and ROCm builds (RFC #213); "
                                     "Lemonade's own llamacpp backend serves Vulkan and ROCm (docs/serve.md)");
        else if (a == "--mtp") o.mtp = next();
        else if (a == "--no-mtp") o.no_mtp = true;
        else if (a == "--precise") o.precise = true;
        else if (a == "--reasoning-budget") o.reasoning_budget = parse_reasoning_budget(next());
        else if (a.rfind("--reasoning-budget=", 0) == 0)
            o.reasoning_budget = parse_reasoning_budget(a.substr(std::string("--reasoning-budget=").size()));
        else if (a == "--dflash") o.dflash = next();
        else if (a == "--moe-slots") {
            const std::string v = next();
            o.moe_slots = v == "auto" ? -1 : std::stoi(v);
        }
        else if (a == "--moe-prefetch") o.moe_prefetch = std::stoi(next());
        else if (a == "--moe-predict") {
            o.moe_predict = next();
            if (o.moe_predict != "off" && o.moe_predict != "router" && o.moe_predict != "block") {
                throw std::runtime_error("--moe-predict takes off, router or block, not '" + o.moe_predict + "'");
            }
        }
        else if (a == "--moe-subst") o.moe_subst = next();
        else if (a == "--mmproj") o.mmproj = next();
        // engine#3969: a llama.cpp LoRA adapter GGUF on this base GGUF (e.g. one Unsloth Studio saved).
        // --lora FILE applies it at scale 1; --lora-scaled FILE SCALE takes llama.cpp's own two arguments.
        else if (a == "--lora") {
            const std::string f = next();
            o.loras.push_back({f, 1.0f});
        }
        else if (a == "--lora-scaled") {
            // serve takes the two-argument form the issue names (--lora-scaled FILE SCALE); llama.cpp's own flag is
            // ONE argument, FNAME:SCALE (its arg parser rejects two), so that form is accepted too and the child gets
            // the single argument lora_argv() builds. A missing scale is serve's error, not llama.cpp's usage dump.
            std::string f = next();
            std::string s;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                s = next();
            } else {
                const size_t colon = f.rfind(':');
                if (colon == std::string::npos || colon + 1 == f.size())
                    throw std::runtime_error("--lora-scaled " + f + ": give a scale (--lora-scaled FILE SCALE, or FILE:SCALE)");
                s = f.substr(colon + 1);
                f = f.substr(0, colon);
            }
            float scale = 1.0f;
            try {
                size_t used = 0;
                scale = std::stof(s, &used);
                if (used != s.size()) throw std::invalid_argument(s);
            } catch (const std::exception&) {
                throw std::runtime_error("--lora-scaled " + f + ": the scale must be a number, not '" + s + "'");
            }
            o.loras.push_back({f, scale});
        }
        else if (a == "--ple" || a == "--shard") ple_split(next(), o.ple);   // repeatable, comma separated
        else if (a == "--ple-sidecar") o.ple_sidecar = next();
        else if (a == "--mtp-max") o.mtp_max = std::stoi(next());
        else if (a == "--mtp-p-min") o.mtp_p_min = next();
        // engine#679: the KV cache type, passed straight to llama-server (see Options::ctk for why it is not a default).
        else if (a == "--ctk") o.ctk = next();
        else if (a == "--ctv") o.ctv = next();
        else if (a == "--parallel") o.parallel = std::stoi(next());
        else if (a == "--embed") o.embed = next();
        // One role per process: --embedding, --reranking and --systemone each replace the model's serving role;
        // giving two of them silently kept the last one, so refuse the combination by name instead.
        else if (a == "--embedding" || a == "--embeddings") {
            if (!o.role.empty() && o.role != "embedding")
                throw std::runtime_error("--embedding: only one role per process (already --" + o.role + ")");
            o.role = "embedding";
        }
        else if (a == "--reranking") {
            if (!o.role.empty() && o.role != "reranking")
                throw std::runtime_error("--reranking: only one role per process (already --" + o.role + ")");
            o.role = "reranking";
        }
        // engine#3741: a decision model (modern-bert + <arch>.decision.type, Laya/Julia-1) answers
        // /v1/systemone; the backend detects the model itself, so this names the role, not a flag.
        else if (a == "--systemone") {
            if (!o.role.empty() && o.role != "systemone")
                throw std::runtime_error("--systemone: only one role per process (already --" + o.role + ")");
            o.role = "systemone";
        }
        else if (a == "--audio-model") o.audio_model = next();
        else if (a == "--rerank") o.rerank = next();
        else if (a == "--npu-opt") o.npu_opts.push_back(next());
        else if (a == "--load-queue-ms") o.load_queue_ms = std::stoi(next());
        else if (a == "--npu-streams") o.npu_streams = std::stoi(next());
        else if (a == "--prefix-slots")    o.prefix_slots    = std::stoi(next());
        else if (a == "--prefix-cache-mb") o.prefix_cache_mb = std::stoi(next());
        else if (a == "--prefix-min-gain") o.prefix_min_gain = std::stoi(next());
        else if (a == "--prefix-pin") o.prefix_pin = true;
        else if (a == "--flash") o.flash = true;
        else if (a == "--npu-target") o.npu_target = next();
        else if (a == "--kernels") {
            // The one variable both kernel-resolution sites read (the model-generic container below, and
            // the forward serve spawns, which inherits it), so the flag needs no second plumb.
            const std::string dir = next();
            setenv("ONEBIT_NPU_KERNELS", dir.c_str(), 1);
        }
        else if (a == "--prefill-provider") o.prefill_provider = next();
        else if (a == "--laya-model") o.laya_model = next();
        else if (a == "--laya") o.laya_auto = true;
        else if (a == "--route-policy") o.route_policy = next();
        else if (a == "--laya-models") o.laya_models = next();
        else if (a == "--recipes") o.recipes = next();
        else if (a == "--no-recipes") o.no_recipes = true;
        else if (a == "--route-order") o.route_order = next();
        else if (a.rfind("--route-order=", 0) == 0) o.route_order = a.substr(14);
        else if (a == "--loom-routes") o.loom_routes = next();
        else if (a == "--loom-serve") o.loom_serve = next();
        else if (a == "--loom-cards") o.loom_cards = next();
        else if (a == "--no-loom") o.no_loom = true;
        else if (a == "--exl3") o.exl3 = true;
        else if (a == "--no-fetch") o.no_fetch = true;
        else if (a == "--allow-untested") o.allow_untested.add("");
        else if (a.rfind("--allow-untested=", 0) == 0) o.allow_untested.add(a.substr(17));
        else if (a == "--loom-community") o.loom_community = next();
        else if (a == "--template-pin") o.template_pin = next();
        else if (a == "--no-template-pin") o.no_template_pin = true;
        else if (a == "--template-pin-strict") o.template_pin_strict = true;
        else if (a == "--pm") o.pm = true;
        else if (a == "--pm-experts") o.pm_experts = next();
        else if (a == "--pm-router") o.pm_router = next();
        else if (a == "--pm-spawn-url") o.pm_spawn_url = next();
        else if (a == "--pm-plan-roster") o.pm_plan_roster = next();
        else if (a == "--pm-plan-log") o.pm_plan_log = next();
        else if (a == "--pm-plan-workdir") o.pm_plan_workdir = next();
        else if (a == "--pm-plan-allow") o.pm_plan_allow = next();
        else if (a == "--no-mem-check") o.mem_check = false;
        else if (a == "--mem-check") o.mem_check_only = true;
        else if (a == "--strict-device") {
            if (no_strict) throw std::runtime_error("--strict-device and --no-strict-device: pick one");
            o.strict = StrictDevice::On;
            strict_flag = true;
        }
        else if (a == "--no-strict-device") {
            if (strict_flag) throw std::runtime_error("--strict-device and --no-strict-device: pick one");
            o.strict = StrictDevice::Off;
            no_strict = true;
        }
        else if (a == "--placement-report") o.placement_report = true;
        else if (a == "--print-backend") o.print_backend = true;
        else if (a == "--llama-child") o.llama_child = true;
        else if (a == "--print-backend-env") o.print_backend = o.print_backend_env = true;
        else if (a == "--watchdog") o.watchdog.secs = std::stod(next());
        else if (a == "--watchdog-prompt-tps") o.watchdog.prompt_tps = std::stod(next());
        else if (a == "--lemonade-url") o.lemonade_url = next();
        else if (a == "--native-only") o.native_only = true;
        else if (a == "--through") {
            o.through = next();
            if (o.through != "llamacpp")
                throw std::runtime_error("--through " + o.through + ": the serve-through fallback covers the llamacpp recipe "
                                         "so far (engine#3849); the other recipes are listed in docs/serve.md");
        }
        else if (a == "--lemonade-cache") o.lemonade_cache = next();
        else if (a == "-h" || a == "--help") { usage(stdout); return 0; }
        else throw std::runtime_error("unknown option " + a);

    }
    // --flash is a name for two settings, so that the profile is one word and its parts stay visible: a 1024-token
    // context and the pinned shared prefix. It refuses what contradicts it instead of quietly winning or losing.
    if (o.flash) {
        if (o.ctx_size != 0 && o.ctx_size != 1024)
            throw std::runtime_error("--flash fixes the context at 1024 tokens; drop --ctx-size " + std::to_string(o.ctx_size));
        if (o.prefix_slots == 0) throw std::runtime_error("--flash needs the prefix cache; drop --prefix-slots 0");
        if (o.device != "npu") throw std::runtime_error("--flash is a profile of --device npu");
        o.ctx_size = 1024;
        o.prefix_pin = true;
    }
    if (!o.laya_models.empty()) {
#if defined(ONEBIT_LAYA) && !defined(_WIN32)
        if (o.laya_model.empty() && !o.laya_auto) throw std::runtime_error("--laya-models needs --laya or --laya-model DIR");
        refuse_unserved_through(o, false);
        return serve_models(o);
#else
        throw std::runtime_error("--laya-models is not part of this build (Linux, -DONEBIT_LAYA=ON; docs/laya-models.md)");
#endif
    }
    if (o.model.empty()) { usage(stderr); return 2; }
    if (o.watchdog.secs < 0 || o.watchdog.prompt_tps < 0)
        throw std::runtime_error("--watchdog and --watchdog-prompt-tps take a number >= 0 (0 turns it off)");
    if (o.strict == StrictDevice::On && (o.device == "cpu" || o.device == "npu"))
        throw std::runtime_error("--strict-device needs --device hrx or auto: it refuses a graph that is not all on HRX");
    if (o.reasoning_budget >= 0 && (!o.role.empty() || !o.embed.empty() || !o.rerank.empty())) {
        const std::string what = !o.role.empty() ? "--" + o.role : (!o.embed.empty() ? "--embed" : "--rerank");
        throw std::runtime_error("--reasoning-budget: " + what + " runs a model in a RAG role, where there is no "
                                 "thinking block to budget; drop --reasoning-budget");
    }
    // BACKLOG 364 (hermes-review 12-12): this refusal used to live in launch_for(), which runs AFTER the caller
    // printed its route decision -- so a command that never ran still left `1bit serve: route order X -> Y` in the
    // log. Two knobs that answer the same question cannot both be honoured (--device names the route, --route-order
    // ranks them); it belongs with the other combination refusals, where nothing has been announced yet.
    if (!o.route_order.empty() && o.device != "auto")
        throw std::runtime_error("--route-order ranks the routes, so it works with --device auto (the default); --device " +
                                 o.device + " already names one");
    refuse_removed_device(o.device);
    // engine#3853 review: the external PLE table is read by llama.cpp's qwen4exp loader. The NPU lane has no
    // reader for it, and ignoring the flag there would serve a model whose embedding table nobody loaded.
    if (!o.ple_sidecar.empty() && o.device == "npu")
        throw std::runtime_error("--device npu takes no --ple-sidecar: the CIRUPLE1 table is read on the "
                                 "llama.cpp route (--device hrx or cpu)");
    // engine#3969 review: an adapter is llama.cpp's (llama_adapter_lora_init), and the NPU lane has no loader for one.
    // Ignored, serve would start the base and drop the user's LoRA silently -- the failure this flag exists to avoid,
    // moved to a device. Named here, next to the PLE table, for the same reason.
    if (!o.loras.empty() && o.device == "npu")
        throw std::runtime_error("--device npu takes no --lora: a llama.cpp LoRA adapter is applied by llama.cpp's own "
                                 "loader (--device hrx or cpu)");
    // engine#3864 review: --audio-model is registered by serve_child, which serves a GGUF or onebp model on
    // llama-server. An NPU pack directory, the RAG roles, --pm and --laya each start their own server in this
    // process and return before that, so the flag would be accepted, open nothing, and leave
    // /v1/audio/transcriptions a 404 -- the failure the route's own 503 exists to prevent. Refused by name, in the
    // same place and for the same reason as the two lines above.
    if (!o.audio_model.empty()) {
        std::string route;
        if (o.device == "npu") route = "--device npu";
        else if (o.pm) route = "--pm";
        else if (o.laya_auto || !o.laya_model.empty()) route = "--laya";
        else if (!o.embed.empty()) route = "--embed";
        else if (!o.rerank.empty()) route = "--rerank";
        else if (o.device == "hybrid") route = "--device hybrid";
        if (!route.empty())
            throw std::runtime_error("--audio-model is served on the llama-server route, and " + route +
                                     " runs its own server: use one or the other (--audio-model needs --device hrx or "
                                     "cpu, docs/serve.md)");
    }
    // A load names its GGUF's chat-template sha256 (and can refuse it): before every route below,
    // including --print-backend, which names what would load (docs/serve.md "Chat template").
    announce_template(o);
    // engine#315: --hrx-cwsr-placement=on in a build without the gate fails here, not at the first backend
    if (o.cwsr_placement == CwsrPlacement::On) (void) hrx_cwsr_env(o);
    // engine#715: both halves are for an HRX route only. --device cpu/npu/auto-with-no-HRX must not gain a line here,
    // and the memory refusal (tests/mem_admit_route.sh) must stay exactly one line, so the refusal comes first and
    // prints nothing of its own beyond the refusal itself.
    const bool cwsr_route = o.device == "hrx" || o.device == "auto";
    // engine#715: refuse a *deliberate* opt-out from the save-area trio on an HRX route. Narrow on purpose: the
    // condition is the user's own choice (--hrx-cwsr-placement=off or HRX_SVM=1), not "the trio happens to be empty",
    // because the trio is also empty in a build whose hrx-system has no HRX_ALLOW_NO_SVM gate -- that build logs its
    // own line and cannot start HRX0 at all, and refusing there made every stubbed route test in CI fail (nine of
    // them, 2026-11-02). ONEBIT_HRX_NO_TRIO_OK=1 is the acknowledgement for a box whose ROCr does not need the
    // placement.
    const bool cwsr_opted_out = o.cwsr_placement == CwsrPlacement::Off ||
                                [] { const char* v = std::getenv("HRX_SVM"); return v != nullptr && std::string(v) == "1"; }();
    if (cwsr_route && cwsr_opted_out && !cwsr_env_present(hrx_cwsr_env(o))) {
        const char* ok = std::getenv("ONEBIT_HRX_NO_TRIO_OK");
        if (!ok || std::string(ok) != "1")
            throw std::runtime_error(
                    std::string("this serve would start HRX without the save-area variables that keep ROCr from page-")
                    + "faulting on the first graph replay (engine#715, docs/hrx.md), because you asked for it with "
                    + "--hrx-cwsr-placement=off or HRX_SVM=1: either drop that, or set " + kCwsrRecipe
                    + " yourself, or set ONEBIT_HRX_NO_TRIO_OK=1 if this box's ROCr does not need them.");
    }
    // --hrx-libhsa names the runtime even when the user's environment names another (engine#3314): a backend gets
    // serve's environment plus the variables it does not already have (merge_env), so without this the inherited
    // value won and the runtime line named a file the backend never opened. Put in serve's own environment, every
    // child inherits it however it is spawned. Not in the --print-backend modes, which start nothing here: there the
    // printed plan carries it (print_backend below).
    // A user value that user_libhsa() rejects is not used (it says so) - so it must not reach a child either: inherited, it
    // would beat the runtime serve chose and names in its log, exactly the mismatch above. Drop it from serve's own
    // environment, in every mode: then the launch paths' IREE_HAL_AMDGPU_LIBHSA_PATH (merge_env's env_extra) is the one
    // a backend gets, and --print-backend-env prints it, because the variable is no longer set here.
    if (const char* v = std::getenv("IREE_HAL_AMDGPU_LIBHSA_PATH"); v && *v && o.hrx_libhsa.empty() && user_libhsa().empty()) {
#ifdef _WIN32
        (void) _putenv_s("IREE_HAL_AMDGPU_LIBHSA_PATH", "");
#else
        (void) ::unsetenv("IREE_HAL_AMDGPU_LIBHSA_PATH");
#endif
    }
    if (!o.hrx_libhsa.empty() && !o.print_backend) {
#ifdef _WIN32
        (void) _putenv_s("IREE_HAL_AMDGPU_LIBHSA_PATH", o.hrx_libhsa.c_str());
#else
        (void) ::setenv("IREE_HAL_AMDGPU_LIBHSA_PATH", o.hrx_libhsa.c_str(), 1);
#endif
    }
    if (cwsr_route && !o.print_backend) {
        // silent on purpose: the decision line announce_cwsr_env() prints at the first HRX backend already tells the
        // operator the placement happened, and a second line here makes every path that counts output lines (the
        // memory refusal, tests/mem_admit_route.sh) wrong for no diagnostic gain.
        (void) apply_cwsr_env_to_self(hrx_cwsr_env(o));
        // ... and NOT in the --print-backend / --print-backend-env modes: those start no backend here, the caller
        // does, and it starts it with the plan's env -- which leaves out every variable already in *this* process
        // (the "a value the caller set wins" filter below). Exporting the trio to ourselves first therefore hid it
        // from Lemonade's two spawn paths (the one hop and scripts/lemonade-hrx), the exact configuration
        // engine#715 is about: measured on the 2026-11-01b package, --print-backend-env printed GGML_HRX_STRICT and
        // the libhsa path and no trio. Printed, and a value the caller set still wins by the same filter.
    }
    if (halogen_file(o.model)) {
        // engine#3856: refused by name, before any route or flag decides -- the runtime that reads a halogen file is
        // closed and the format has no public description, so there is nothing to fall back to. The way out is the
        // same base model in a form this engine reads (halogen models are Qwen3.8, Qwen3.5 and LFM3 checkpoints) and
        // it is named here rather than in the generic "expected an NPU model directory or a .gguf file" line.
        throw std::runtime_error(o.model + " is a halogen model file (.hgn on a GPU, .hnpw on an NPU): the runtime "
            "that reads it is not this engine and the format has no public description, so it cannot be loaded here. "
            "Serve the same base model as GGUF (--device hrx or cpu) or as a Q4NX model directory -- model.q4nx plus "
            "npu/ -- on --device npu (docs/serve.md, docs/npu.md)");
    }
    if (strata_file(o.model)) {
        // engine#3854: refused by name and by magic, before any route or flag decides. A Strata pack is a container
        // with its own reader (the S_K codecs and the pack's compiled geometry), and the way out is the same base
        // model as GGUF -- each of the four bases ships one -- named here rather than in the generic line below.
        throw std::runtime_error(o.model + " is a Strata pack (strata-engine): its expert weights are in Strata's "
            "S_K codecs under a geometry Strata's engine compiles in, and no route here reads that container, so it "
            "cannot be loaded. Serve the same base model as GGUF (--device hrx or cpu) -- Qwen4-35B-A3B, "
            "Inkling-2-Mini, Hy4-Flash and Ling-3.2-Air each have one. Qwen4-35B-A3B's -PLE-*.gguf beside the pack "
            "is only its PLE table -- attach it with --ple beside that GGUF, it is not a model (docs/serve.md)");
    }
    if (onebit::osmos::is_pack(o.model)) {
        // engine#3855: libosmos pack (osmos.json). Its model/shards are stock GGUF (or delta/patch reconstructed
        // once into the model cache); the pack reader maps table/engram to --ple, a GGUF drafter to --mtp/--dflash,
        // and names sidecars this engine does not consume instead of silently dropping them.
        if (o.device == "npu")
            throw std::runtime_error("--device npu serves an NPU pack or a Q4NX model directory; " +
                                     fs::path(o.model).filename().string() +
                                     " is a libosmos pack whose model is a GGUF, which the llama.cpp devices serve -- "
                                     "pass --device hrx or cpu (nothing was assembled)");
        onebit::osmos::Plan plan = onebit::osmos::prepare(o.model, q4nx_cache_root());
        for (const auto& note : plan.notes) std::fprintf(stderr, "%s\n", note.c_str());
        // engine#3855/#3847: the libosmos pack row measured below the 95 % same-top-1 bar; say so on load.
        std::fprintf(stderr,
                     "1bit serve: warning: %s is a libosmos pack (osmos.json): below this engine's 95 %% same-top-1 bar: "
                     "91.667 %% against F32 (engine#3855, engine#3847, docs/serve.md)\n",
                     o.model.c_str());
        o.model = plan.model;
        if (o.ple.empty()) o.ple = plan.ple;
        else o.ple.insert(o.ple.end(), plan.ple.begin(), plan.ple.end());
        if (o.mmproj.empty()) o.mmproj = plan.mmproj;
        if (o.mtp.empty()) o.mtp = plan.mtp;
        if (o.dflash.empty()) o.dflash = plan.dflash;
    }
#ifdef ONEBIT_NPU_HOST
    // engine#3864: a vendor-compiled image pack is refused by name and structure, before any route decides.
    // AMD's `-amdnpu` diffusers layout keeps the UNet/VAE weights in `dd/*.fconst` programs another runtime
    // executes, and the `-medusa` packs keep theirs in a `.xar`; no route here reads either. Named here rather than
    // in the generic "expected an NPU model directory or a .gguf file" line, because the answer is a different
    // model, not a different flag. (app/oga_pack.cpp is host-only, hence the guard.)
    if (const std::string why = oga::vendor_pack_problem(o.model); !why.empty()) throw std::runtime_error(why);
#endif
    if (dspark_head(o.model)) {
        // engine#3850: the head is a drafter, not a model. Naming the kind is the whole point -- handed to the
        // generic line below, this file reads as a model that failed to load.
        throw std::runtime_error(o.model + " is a DSpark draft head (general.architecture = deepseek4-dspark): "
            "an mtp.* block of three stages that taps a DeepSeek-V4-Flash trunk and drafts for it, so it cannot "
            "generate on its own. No flag here takes this kind of drafter yet -- --mtp is the trunk's own MTP head "
            "and --dflash a DFlash draft model -- so serve the trunk (deepseek4, GGUF): it runs without drafting "
            "(engine#3850, docs/serve.md)");
    }
    // The opt-in Loom embedding card is a directory, but it is not an NPU model directory: the
    // card is served by loom-serve, and serve_child's role branch builds that launch. Dispatch it
    // before the NPU-directory rules below (and before --print-backend's directory refusal).
    if (o.role == "embedding" && loom_embed_enabled()) {
        std::string card, card_id, card_preset, card_why;
        if (loom_embedding_card_path(o.model, card, card_id, card_preset, card_why)) return serve_child(o);
    }
    // engine#4166 S4: an EXL3 checkpoint directory is detected positively before hf_pack, because it is a
    // safetensors directory that hf2gguf must never touch (EXL3 is a Loom-native route; no conversion). The loader
    // slice is default-off (--exl3 / ONEBIT_EXL3=1), parses config/index/headers and maps tensors only; no kernels.
    if (onebit::exl3::is_exl3_dir(o.model)) {
        const std::string dirname = fs::path(o.model).filename().string();
        if (!onebit::exl3::enabled(o.exl3))
            throw std::runtime_error("EXL3: " + dirname + " is an EXL3 quantised checkpoint; EXL3 loading is off by "
                                     "default (pass --exl3 or set ONEBIT_EXL3=1); nothing was converted");
        if (!(o.device.empty() || o.device == "auto" || o.device == "hrx"))
            throw std::runtime_error("EXL3 requires the Loom route; --device " + o.device +
                                     " has no EXL3 decoder (nothing converted)");
        const char* no_loom_env = std::getenv("ONEBIT_NO_LOOM");
        if (o.no_loom || (no_loom_env && *no_loom_env && std::string(no_loom_env) != "0"))
            throw std::runtime_error("EXL3 requires the Loom route; --no-loom / ONEBIT_NO_LOOM=1 has no EXL3 decoder "
                                     "(nothing converted)");
        if (!o.through.empty())
            throw std::runtime_error("EXL3 requires the Loom route; --through " + o.through +
                                     " has no EXL3 decoder (nothing converted)");
        const onebit::exl3::Plan plan = onebit::exl3::prepare(o.model);
        std::fprintf(stderr, "%s\n", onebit::exl3::summary(plan).c_str());
        if (o.print_backend) {
            std::printf("%s\n", onebit::exl3::plan_json(plan).c_str());
            return 0;
        }
        throw std::runtime_error("EXL3: mapped " + plan.hf_class + " -> " + plan.graph +
                                 " with the S4 loader, but native EXL3 Loom kernels are not wired in this build yet "
                                 "(loader only: nothing decoded, nothing converted)");
    }
    // engine#3857 item 2 (owner 12-20, the full #3847 bar): a Hugging Face safetensors checkpoint directory
    // (config.json + *.safetensors) is converted once into the model cache (BF16 GGUF, app/hf2gguf.h) and served
    // from there -- no manual `1bit convert-hf` step. Same shape as the ORT GenAI hook (engine#3859) above:
    // before the directory classification, because until it is converted the directory is not a container any
    // route reads. A checkpoint this build has no tensor-name map for throws out of hf2gguf::convert, the same
    // "no tensor-name map for architecture ..." refusal convert-hf prints, and nothing is cached.
    if (hf_pack::is_checkpoint(o.model)) {
        if (o.device == "npu")
            throw std::runtime_error("--device npu serves an NPU pack or a Q4NX model directory; " +
                                     fs::path(o.model).filename().string() +
                                     " is a Hugging Face safetensors checkpoint, which this converts to a GGUF -- "
                                     "pass --device hrx or cpu (nothing was converted)");
        const std::string checkpoint_name = fs::path(o.model).filename().string();
        const hf_pack::Cached cached = hf_pack::convert_once(
            o.model, q4nx_cache_root(), [](const std::string& dir, const std::string& out) {
                onebit::hf2gguf::Options opt;
                opt.dir = dir;
                opt.out = out;
                // empty dtype = convert-hf's default (bf16, exact)
                const onebit::hf2gguf::Result r = onebit::hf2gguf::convert(opt);
                std::fprintf(stderr, "  %zu tensors, %.1f MB, %s\n", r.tensors,
                             static_cast<double>(r.data_bytes) / (1024.0 * 1024.0), r.arch.c_str());
            });
        std::fprintf(stderr, "%s\n", (cached.converted ? hf_pack::converted_line(checkpoint_name, cached)
                                                       : hf_pack::reused_line(checkpoint_name, cached))
                                         .c_str());
        // Warn on every start, including cache hits and sidecar-only GPTQ checkpoints.
        // Use the same metadata decision as the conversion cache (engine#3858/#3847).
        if (cached.quantised)
            std::fprintf(stderr,
                         "1bit serve: warning: %s is a Hugging Face quantised safetensors checkpoint: below this "
                         "engine's 95 %% same-top-1 bar against the F32 parent: 69.4-84.8 %% for the 4-bit families, "
                         "93.824 %% for Quark FP8 (arm (a) vs vLLM-ROCm 98.0-99.5 %%; engine#3858, engine#3847, "
                         "docs/serve.md)\n",
                         checkpoint_name.c_str());
        o.model = cached.gguf;
    }
    if (o.print_backend) {
        if (fs::is_directory(o.model)) return serve_only("an NPU model directory runs in serve's own process");
        if (o.device == "npu") return serve_only("--device npu runs in serve's own process");
    }

    refuse_unserved_through(o, true);   // every route below is decided by the model: a non-GGUF one cannot go through
    if (embed_serve::container(o.model) || (o.role == "embedding" && embed_serve::forward_encoder(o.model))) {
        // `--embedding -m <container> [--device npu|cpu]`: a 1-bit encoder container is served in-process by the
        // engine's own encoder, so it must be dispatched BEFORE the NPU-directory rules below (those are about
        // q4nx/forward-serve directories, which do not run on the host). app/embed_serve.h.
        if (!o.role.empty() && o.role != "embedding")
            throw std::runtime_error(o.model + " is a 1-bit embedding container: it serves as --embedding, not as --" +
                                     o.role);
        const std::string want = o.device == "auto" ? "" : o.device;
#ifdef ONEBIT_NPU
        const std::string dev = want.empty() ? "npu" : want;
#else
        const std::string dev = want.empty() ? "cpu" : want;
#endif
        return embed_serve::serve_only(o.model, o.host, o.port, dev, o.alias);
    }
#ifdef ONEBIT_NPU_HOST
    // engine#3859: an ORT GenAI package (`genai_config.json` + the decoder graph it names) is a GGUF waiting
    // to be made. `1bit onnx2gguf` is that step by hand; serve runs it once, into the model cache under the
    // package's content hash, and hands the result to the GGUF route -- which is the only route it belongs
    // on (hrx or cpu), and where the directory itself could never go. Set before the directory is classified.
    if (genai::is_package(o.model)) {
        // #4152 review: the refusal that knows a GGUF is not an NPU route lives inside the llama-server argv
        // builder (npu_gguf_refusal), which runs AFTER this hook -- so `serve -m <package> --device npu` would
        // spend minutes repacking, write the entry, sweep the cache (evicting the operator's own packs), and only
        // then throw a message that says the model "is a GGUF" (true only because the repack just made it one).
        // Refused here instead, by name, before anything is read or written; the argv builder's check stays as
        // the backstop for a path that reaches it another way.
        if (o.device == "npu")
            throw std::runtime_error("--device npu serves a directory that is an NPU pack or an ONNX vision route; " +
                                     fs::path(o.model).filename().string() +
                                     " is an ORT GenAI text-generation package, which this repacks into a GGUF for "
                                     "the llama.cpp devices -- pass --device hrx or cpu (nothing was repacked)");
        const std::string package_name = fs::path(o.model).filename().string();
        const genai::Cached cached = genai::repack_once(o.model, q4nx_cache_root(), [](const std::string& dir,
                                                                                    const std::string& out) {
            const onnx::repack::Report r = onnx::repack::repack(dir, out);
            std::fprintf(stderr, "  %llu tensors, %llu Q4_1 + %llu Q8_0, %.1f MB\n",
                         static_cast<unsigned long long>(r.tensors),
                         static_cast<unsigned long long>(r.q4_weights + r.f16_weights),
                         static_cast<unsigned long long>(r.q8_weights),
                         static_cast<double>(r.bytes) / (1024.0 * 1024.0));
        });
        std::fprintf(stderr, "%s\n",
                     (cached.repacked ? genai::repacked_line(package_name, cached)
                                      : genai::reused_line(package_name, cached))
                         .c_str());
        o.model = cached.gguf;
    }
#endif
    if (fs::is_directory(o.model)) {
        if (!o.mmproj.empty()) throw std::runtime_error("--mmproj works on the llama.cpp devices (hrx, cpu)");
        if (o.device != "auto" && o.device != "npu")
            throw std::runtime_error("an NPU model directory runs on --device npu");
        // engine#3860: a Ryzen AI OGA pack (`genai_config.json` + the compiled dd_metastate_* programs) is
        // what `1bit npu-pack import` reads.  serve runs that step itself now, once: the container lands in
        // the model cache under the pack's content hash, and every later start reuses it.  Set before the
        // directory is classified below, because until then it is not a container at all.
        [[maybe_unused]] std::string pack_name, pack_shape;
#ifdef ONEBIT_NPU_HOST
        if (oga::is_pack(o.model)) {
            pack_name = fs::path(o.model).filename().string();
            // engine#3861: a 1.8 `hybrid` pack keeps its matmul weights in `model.bin`, which the importer does not
            // read (#1503), and the same model ships as a pack the importer does read. Serve that one, say which it
            // was, and when there is none name the three the zoo publishes instead of failing on "weights absent".
            if (oga::is_hybrid_pack(o.model)) {
                std::string sibling;
                if (!oga::readable_sibling(o.model, &sibling))
                    throw std::runtime_error(oga::hybrid_refusal(pack_name));
                const std::string used = fs::path(sibling).filename().string();
                std::fprintf(stderr, "%s\n", oga::sibling_line(pack_name, used, sibling).c_str());
                o.model = sibling;
                pack_name = used;
            }
            const oga::Cached cached = oga::import_once(o.model, q4nx_cache_root());
            std::fprintf(stderr, "%s\n", (cached.imported ? oga::imported_line(pack_name, cached)
                                                          : oga::reused_line(pack_name, cached)).c_str());
            o.model = cached.dir;
            pack_shape = oga::shape(o.model);
        }
#endif
#ifdef ONEBIT_NPU
        npu::PrivateOptions opts;
        for (const auto& kv : o.npu_opts) npu::parse_private_option(kv, opts);
        // engine#1129: a THIRD shape of NPU model directory.  `npu_model_kind()` knows two -- a private
        // route (a build-time addon, e.g. dx) and the fast lane (a fixed set of shape-specific lane
        // kernels) -- so a MODEL-GENERIC container (model.q4nx + config.json + tokenizer.json + plan.json,
        // i.e. exactly what our converter and packer emit, and what we publish) satisfied neither and was
        // refused before the device was even opened.  Lemonade's onebit backend drives `serve -m <dir>`, so
        // every container of that shape was invisible to it while `forward-serve -m model.q4nx --kernels
        // <dir>` ran the very same directory correctly.  The kernels are the whole test: if a full-ELF
        // directory resolves, this is the per-op forward's model and it goes to the same in-process route a
        // GGUF repack takes; if none resolves the refusal below still names the way out.
        if (npu_model_kind(o.model, opts) == NpuModel::None) {
            std::string kernels;
            if (const char* env = std::getenv("ONEBIT_NPU_KERNELS")) kernels = env;
            if (kernels.empty() && fs::is_directory(fs::path(o.model) / "npu")) kernels = (fs::path(o.model) / "npu").string();
#ifdef ONEBIT_NPU_KERNELS_DIR
            if (kernels.empty()) kernels = ONEBIT_NPU_KERNELS_DIR;
#endif
            const bool model_generic = fs::exists(fs::path(o.model) / "model.q4nx") &&
                                       fs::exists(fs::path(o.model) / "config.json") &&
                                       fs::exists(fs::path(o.model) / "tokenizer.json");
            if (model_generic && !kernels.empty() && fs::is_directory(kernels)) {
                // engine#1740 (W6): --npu-opt is for a PRIVATE route, and this branch is the per-op forward, which
                // cannot consume one. #1868 made the option refuse when no add-on is linked; with an add-on linked the
                // option was still accepted here and then bypassed by the CONTAINER TYPE, silently -- a W6 run asked for
                // the fused route, got per-op, and produced *identical* numbers, which reads as "no gain" rather than
                // "wrong route". Refusing is the only answer that cannot be misread.
                if (!o.npu_opts.empty()) {
                    std::string keys;
                    for (const auto& kv : o.npu_opts) keys += (keys.empty() ? "" : ", ") + kv.substr(0, kv.find('='));
                    std::fprintf(stderr,
                                 "1bit serve: --npu-opt %s was given, but %s is a model-generic container, which serves "
                                 "through the per-op forward: the option has no effect here (it applies to a private "
                                 "route's own model directory). Drop it, or serve the model directory that route "
                                 "expects.\n", keys.c_str(), o.model.c_str());
                    return 2;
                }
                std::fprintf(stderr,
                             "1bit serve: %s is a model-generic container: serving it through the per-op forward "
                             "(kernels %s)\n", o.model.c_str(), kernels.c_str());
                // engine#3193: without the private add-on, the packs a release build serves on its private route (dense
                // Qwen3 of a shipped shape) reach this line, and the log said only "per-op forward" -- so a measurement
                // of such a build read as the release's speed. Say which build it is.
                if (!npu::private_routes_available())
                    std::fprintf(stderr,
                                 "1bit serve: this build links no private NPU route (-DONEBIT_NPU_PRIVATE, "
                                 "docs/releases.md \"Private components\"): a pack a release build serves on one is "
                                 "served here on the per-op forward instead\n");
                std::vector<std::string> fargs = {"-m", (fs::path(o.model) / "model.q4nx").string(),
                                                  "--kernels", kernels, "-p", std::to_string(o.port),
                                                  "--host", o.host};
                if (!o.alias.empty()) { fargs.push_back("--alias"); fargs.push_back(o.alias); }
                if (o.reasoning_budget >= 0) { fargs.push_back("--reasoning-budget"); fargs.push_back(std::to_string(o.reasoning_budget)); }
                if (o.npu_streams > 1) { fargs.push_back("--npu-streams"); fargs.push_back(std::to_string(o.npu_streams)); }
                // The forward owns the list of compiled targets and the refusal (app/forward_serve.cpp); serve
                // only carries the operator's choice through, so there is one place that says which names exist.
                if (!o.npu_target.empty()) { fargs.push_back("--npu-target"); fargs.push_back(o.npu_target); }
                // engine #1785: the prefix cache's knobs, passed only when the operator set them, so the
                // forward's own defaults stay the single source of truth for what "unset" means.
                if (o.prefix_slots    >= 0) { fargs.push_back("--prefix-slots");    fargs.push_back(std::to_string(o.prefix_slots)); }
                if (o.prefix_cache_mb >= 0) { fargs.push_back("--prefix-cache-mb"); fargs.push_back(std::to_string(o.prefix_cache_mb)); }
                if (o.prefix_min_gain >= 0) { fargs.push_back("--prefix-min-gain"); fargs.push_back(std::to_string(o.prefix_min_gain)); }
                if (o.prefix_pin) fargs.push_back("--prefix-pin");
                // The context limit reaches this route too: it used to stop here, so `serve --ctx-size N` on a
                // model-generic container was accepted and the forward kept the model's own limit.
                if (o.ctx_size > 0) { fargs.push_back("--ctx-size"); fargs.push_back(std::to_string(o.ctx_size)); }
                // engine#2434: the queue window for a refused NPU context, as the unified routes get it.
                fargs.push_back("--load-queue-ms"); fargs.push_back(std::to_string(o.load_queue_ms));
                std::vector<char*> fav;
                for (auto& a : fargs) fav.push_back(a.data());
                return run_forward_serve(int(fav.size()), fav.data());
            }
            // An imported pack is a refusal about a shape, not about a missing directory: name the shape the
            // pack asked for and the flag that supplies a set built for it.
            if (model_generic && !pack_name.empty())
                throw std::runtime_error(oga::no_kernel_line(pack_name, pack_shape, o.model));
            if (model_generic)
                throw std::runtime_error(
                    o.model + " is a model-generic Q4NX container (model.q4nx + config.json + tokenizer.json), which the "
                    "per-op forward serves, but no NPU kernel (full ELF) directory resolves for it: set ONEBIT_NPU_KERNELS "
                    "to a directory of full_i8_*.elf designs (docs/npu.md), put one in " + o.model + "/npu, or configure the "
                    "build with -DONEBIT_NPU_KERNELS_DIR=<dir>");
        }
        if (const std::string why = npu_model_problem(o.model, opts); !why.empty()) throw std::runtime_error(why);
#ifdef ONEBIT_LAYA
        // A Q4NX model directory runs on the NPU only; with --laya-model the router is still asked
        // (with npu its only candidate), so every device the engine serves goes through Laya.
        if (!o.laya_model.empty()) {
            onebit::laya::Scorer scorer;
            if (!scorer.load(o.laya_model)) throw std::runtime_error("laya: " + scorer.error());
            const std::string dev = onebit::laya::route_device(scorer, o.model, {"npu"});
            std::fprintf(stderr, "1bit serve: laya routes %s to %s (Q4NX model directory)\n", model_id(o).c_str(), dev.c_str());
        }
#endif
        // The in-process route keeps one context and takes the exclusive device lock (app/unified.cpp, engine#612),
        // so --npu-streams could only queue here: refused by name instead of silently ignored.
        if (o.npu_streams > 1)
            throw std::runtime_error(
                "--npu-streams is not supported on the in-process NPU route (a .q4nx model directory): it holds one "
                "context and the exclusive NPU device lock (app/unified.cpp, engine#612), so N streams would only queue. "
                "Drop --npu-streams.");
        // The NPU serves in process (unified.cpp).
        std::vector<std::string> args = {"-m", o.model, "-p", std::to_string(o.port), "--host", o.host};
        if (!o.alias.empty()) { args.push_back("--alias"); args.push_back(o.alias); }
        if (o.reasoning_budget >= 0) { args.push_back("--reasoning-budget"); args.push_back(std::to_string(o.reasoning_budget)); }
        args.push_back("--load-queue-ms"); args.push_back(std::to_string(o.load_queue_ms));
        for (const auto& kv : o.npu_opts) { args.push_back("--opt"); args.push_back(kv); }
        std::vector<char*> av;
        for (auto& s : args) av.push_back(s.data());
        return run_unified(int(av.size()), av.data());
#else
        throw std::runtime_error("this build has no NPU lane (configure with -DONEBIT_NPU=ON -DONEBIT_NPU_RT_DIR=<NPU runtime>)");
#endif
    }
#ifdef ONEBIT_NPU
    if (fs::path(o.model).extension() == ".gguf" && o.device == "npu") {
        // engine#3958: a release ships no GGUF->Q4NX converter, so this pairing could only end in a repack
        // failure, a retry storm and a driver hint that is not the problem. Refuse before ANY pack below --
        // the fused-lane and dx paths pack first and would print "repacking ..." before the refusal otherwise.
        // The development path (a checkout with tools/gguf_to_q4nx.py) stays available behind an explicit opt-in.
        if (!std::getenv("ONEBIT_GGUF_NPU_REPACK")) {
            throw std::runtime_error(npu_gguf_refusal(o.model));
        }
        // Fused-lane first (opt-in via ONEBIT_NPU_LANE_DIR): pack the GGUF in the
        // lane's Q4NX layout and serve it through the fast lane (one launch per
        // layer, npu/lane.cpp) instead of the per-op forward (~100+ launches per
        // token).  The two layouts differ, so the lane gets its own pack and its
        // own cache dir.  Anything the lane cannot serve -- an architecture the
        // lane-layout packer does not model, a missing tokenizer, no kernel set --
        // returns "" and falls through to the unchanged per-op forward, so this
        // cannot regress a model the lane does not cover.
        {
            std::string lane;
            if (const char* env = std::getenv("ONEBIT_NPU_LANE_DIR")) lane = env;
            if (!lane.empty() && fs::exists(fs::path(lane) / "layer_ctx1.elf")) {
                const std::string ldir = repack_gguf_lane(o.model, lane);
                if (!ldir.empty()) {
                    std::error_code ec;
                    if (!fs::exists(fs::path(ldir) / "npu"))
                        fs::create_directory_symlink(lane, fs::path(ldir) / "npu", ec);
                    if (!ec && fs::exists(fs::path(ldir) / "npu" / "layer_ctx1.elf")) {
                        std::fprintf(stderr, "1bit serve: routing %s to the NPU fast lane (fused layer) from %s\n",
                                     o.model.c_str(), lane.c_str());
                        std::vector<std::string> args = {"-m", ldir, "-p", std::to_string(o.port), "--host", o.host};
                        if (!o.alias.empty()) { args.push_back("--alias"); args.push_back(o.alias); }
                        args.push_back("--load-queue-ms"); args.push_back(std::to_string(o.load_queue_ms));
                        std::vector<char*> av;
                        for (auto& s : args) av.push_back(s.data());
                        return run_unified(int(av.size()), av.data());
                    }
                    if (ec) std::fprintf(stderr, "1bit serve: lane routing skipped (%s)\n", ec.message().c_str());
                }
            }
        }
        // Fused dx route (addons/npu-dx, one NPU launch per layer): pack the GGUF in
        // the dx (q4_1 tile) layout and serve it through the private dx route instead
        // of the per-op forward (~100+ launches per token).  The dx kernels are
        // shape-parameterised (layer1.elf per layer) and serve dense qwen2/qwen3 the
        // fast lane cannot.  Opt-in via ONEBIT_NPU_DX_KERNELS (or -DONEBIT_NPU_DX_KERNELS).
        // Anything the dx route cannot serve -- no kernel set, a mismatched q/k flavour,
        // a missing tokenizer -- returns "" and falls through to the per-op forward.
        {
            std::string dxk;
            if (const char* env = std::getenv("ONEBIT_NPU_DX_KERNELS")) dxk = env;
#ifdef ONEBIT_NPU_DX_KERNELS_DEFAULT
            if (dxk.empty()) dxk = ONEBIT_NPU_DX_KERNELS_DEFAULT;
#endif
            if (!dxk.empty()) {
                // The dx layout packer copies an external tokenizer.json (it does not
                // convert the GGUF's own vocabulary); the per-op forward's repack
                // produces one, so reuse that (cached) directory when none is set.
                if (!std::getenv("ONEBIT_NPU_LANE_TOKENIZER")) {
                    try {
                        const std::string fwd = repack_gguf(o.model);
                        if (fs::exists(fs::path(fwd) / "tokenizer.json"))
                            setenv("ONEBIT_NPU_LANE_TOKENIZER", fwd.c_str(), 0);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "1bit serve: dx tokenizer reuse skipped (%s)\n", e.what());
                    }
                }
                const std::string ldir = repack_gguf_lane(o.model, dxk);
                if (!ldir.empty()) {
                    if (o.npu_streams > 1)
                        throw std::runtime_error(
                            "--npu-streams is not supported on the fused dx route: it holds one context and the exclusive "
                            "NPU device lock (app/unified.cpp, engine#612), so N streams would only queue. Drop "
                            "--npu-streams, or drop ONEBIT_NPU_DX_KERNELS to use the model-generic forward, which does "
                            "stream.");
                    std::fprintf(stderr, "1bit serve: routing %s to the fused dx route (one launch per layer) from %s\n",
                                 o.model.c_str(), dxk.c_str());
                    std::vector<std::string> args = {"-m", ldir, "-p", std::to_string(o.port), "--host", o.host};
                    if (!o.alias.empty()) { args.push_back("--alias"); args.push_back(o.alias); }
                    args.push_back("--load-queue-ms"); args.push_back(std::to_string(o.load_queue_ms));
                    std::vector<char*> av;
                    for (auto& s : args) av.push_back(s.data());
                    return run_unified(int(av.size()), av.data());
                }
            }
        }
        // GGUF-on-NPU (docs/npu.md, "Open"): repack the GGUF into a Q4NX model
        // directory, then serve it through the model-generic forward in process.
        const std::string dir = repack_gguf(o.model);
        // Resolve the full-ELF directory the forward loads. An empty value
        // makes it look for "/full_i8_*.elf", so it is an error, not a default.
        std::string kernels;
        if (const char* env = std::getenv("ONEBIT_NPU_KERNELS")) kernels = env;
        if (kernels.empty() && fs::is_directory(fs::path(dir) / "npu")) kernels = (fs::path(dir) / "npu").string();
#ifdef ONEBIT_NPU_KERNELS_DIR
        if (kernels.empty()) kernels = ONEBIT_NPU_KERNELS_DIR;
#endif
        if (kernels.empty() || !fs::is_directory(kernels)) {
            throw std::runtime_error(
                "no NPU kernel (full ELF) directory for " + o.model +
                ": set ONEBIT_NPU_KERNELS to a directory of full_i8_*.elf designs (docs/npu.md), or\n"
                "    configure the build with -DONEBIT_NPU_KERNELS_DIR=<dir>");
        }
        std::vector<std::string> args = {"-m", dir + "/model.q4nx", "--kernels", kernels,
                                         "-p", std::to_string(o.port), "--host", o.host};
        if (!o.alias.empty()) { args.push_back("--alias"); args.push_back(o.alias); }
        if (o.reasoning_budget >= 0) { args.push_back("--reasoning-budget"); args.push_back(std::to_string(o.reasoning_budget)); }
        if (o.npu_streams > 1) { args.push_back("--npu-streams"); args.push_back(std::to_string(o.npu_streams)); }
        args.push_back("--load-queue-ms"); args.push_back(std::to_string(o.load_queue_ms));   // engine#2434
        std::vector<char*> av;
        for (auto& s : args) av.push_back(s.data());
        return run_forward_serve(int(av.size()), av.data());
    }
#endif
    if (fs::path(o.model).extension() == ".gguf" || onebp_file(o.model)) return serve_child(o);
    throw std::runtime_error(o.model + ": expected an NPU model directory or a .gguf file");
}

}  // namespace onebit
