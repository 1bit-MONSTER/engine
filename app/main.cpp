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
// 1bit: the engine binary. Subcommands:
//
//   1bit serve -m <model>            one model on any device (NPU, HRX, CPU)
//                                    behind an OpenAI-compatible API; how the
//                                    engine runs inside Lemonade (docs/serve.md).
//   1bit unified -m <model dir>      one native model on the NPU fast lane behind
//                                    OpenAI endpoints; serve's NPU route.
//   1bit npu-run [options]           token ids in, token ids out, on the NPU fast
//                                    lane (docs/npu.md); for checks and benchmarks.
//   1bit pack <model.gguf> <out dir> a GGUF -> a Q4NX directory, no python (engine#3848 item 3)
//   1bit npu-pack <info|import>      turns a Ryzen AI OGA NPU model pack into a Q4NX
//                                    model directory (docs/npu.md, "OGA packs").
//   1bit moe-cache [options]         replays an expert trace through the MoE expert
//                                    cache against the model file (docs/moe-streaming.md).
//   1bit ort-info                    the ONNX Runtime this binary links (pin, API version,
//                                    built-in EPs and the device roster it can register),
//                                    -DONEBIT_ORT builds (docs/onnx.md).
//   1bit ort-run <model.onnx>        run a plain ONNX model through ORT with our plugin EP first
//                                    and the CPU EP last (docs/onnx.md, "Qwen3-0.6B").
//   1bit <command> [options]         a command a private NPU add-on registered
//                                    (-DONEBIT_NPU_PRIVATE builds; docs/npu.md).
//
// See docs/PORTING.md for what lands next.

#ifdef ONEBIT_ORT
// onnx/ort_info.cpp: prints the ORT build we link and the EP roster, then exits.
int onebit_ort_info_main(int argc, char** argv);
// onnx/ort_run.cpp: a plain ONNX model through ORT with the plugin EP registered first.
int onebit_ort_run_main(int argc, char** argv);
#endif
#ifdef ONEBIT_NPU_HOST
#include "hf2gguf.h"       // 1bit convert-hf: a HF safetensors checkpoint -> GGUF (engine#3857)
#include "image_pack.h"   // 1bit image-info: what an image pack carries and what to fetch (engine#3864)
#include "image_gen.h"    // 1bit image: one image from readable diffusers weights, in-process (engine#3864)
#include "image_serve.h"  // 1bit serve -m <image dir>: /v1/images/generations in-process (engine#3864)
#include "q4nx_cache.h"
#include "q4nx_pack.h"  // 1bit pack: a GGUF -> a Q4NX directory, in this process (engine#3848 item 3)
#include "genai.h"        // 1bit onnx-info: an ORT GenAI package's repack plan (engine#3859)
#include "repack.h"       // 1bit onnx2gguf: that plan, decoded into a GGUF (engine#3859)
#include "pack_import.h"  // 1bit npu-pack: an OGA NPU pack -> a Q4NX model directory
#include "vision_pack.h"  // 1bit npu-pack vision: a pack's vision component (engine#1788)
#endif
// These two do not need the NPU host: what gates them is the option that compiles their .cpp files
// (CMakeLists.txt's ONEBIT_LLAMA_INPROC), and the subcommands below are gated on the same macro. Including
// them under ONEBIT_NPU_HOST meant `-DONEBIT_NPU_HOST=OFF -DONEBIT_LLAMA_INPROC=ON` called
// onebit_llama_probe_main() with no declaration at all (review, 12-10).
#ifdef ONEBIT_LLAMA_INPROC
#include "llama_inproc.h"  // 1bit llama-serve: the OpenAI surface from in-process llama.cpp (engine#3848)
#include "llama_probe.h"  // 1bit llama-probe: the linked llama.cpp fork (engine#3848)
#endif
#ifdef ONEBIT_NPU
#include "forward_serve.h"
#include "generate.h"
#include "model.h"
#include "private_route.h"
#include "unified.h"
#endif
#ifdef ONEBIT_LAYA
#include "laya_checkpoint.h"
#include "laya_first.h"
#include "policy.h"
#include "route.h"
#include "route_serve.h"
#include "route_eval.h"
#include "scorer.h"
#endif
#include "serve.h"
#ifdef ONEBIT_MOE
#include "cache_bench.h"
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <memory>
#include <string>
#include <vector>

namespace {

#include "onebit_build_stamp.h"  // generated: where this binary came from (engine#2858)

constexpr const char* kVersion = "0.0.1";

void usage(FILE* out) {
    std::fprintf(out,
                 "usage: 1bit <command> [options]\n"
                 "\n"
                 "commands:\n"
                 "  serve -m <model>            one model on any device, OpenAI-compatible API\n"
                 "  models list | accept-licence <licence|repo> | licences   community Loom cards (untested ones are\n"
                 "                              served only with serve --allow-untested) and accepted licences\n"
#ifdef ONEBIT_NPU
                 "  unified -m <model dir>      serve one NPU model (OpenAI endpoints)\n"
                 "  npu-run [options]           generate on the NPU fast lane (npu-run --help)\n"
                 "  forward-serve -m <model.q4nx> --kernels <dir>  serve a repacked GGUF on the NPU\n"
#endif
#ifdef ONEBIT_NPU_HOST
                 "  pack <model.gguf> <out dir> repack a GGUF into a Q4NX directory, in this process\n"
                 "  npu-pack <info|import> <pack dir>  import a Ryzen AI OGA NPU pack (npu-pack --help)\n"
                 "  npu-pack vision <pack dir>         read a pack's vision component (vision_weight.q4nx)\n"
                 "  onnx-info <dir>             an ORT GenAI package's repack plan (onnx-info --help)\n"
                 "  onnx2gguf <dir>             repack that package into a GGUF (onnx2gguf --help)\n"
#endif
                 "  image <model> -p <text>    generate one image in-process (1bit image --help, engine#3864)\n"
                 "  image-info <dir>            an image pack's components, geometry and the upstream weights to fetch (engine#3864)\n"
                 "  convert-hf <dir>            a Hugging Face BF16/FP16 safetensors checkpoint -> GGUF\n"
                 "                              (llama, qwen2, qwen3, qwen3moe; convert-hf --help)\n"
#ifdef ONEBIT_LAYA
                 "  route [options]             pick a device for a request via the Laya scorer\n"
#endif
#ifdef ONEBIT_MOE
                 "  moe-cache [options]         replay an expert trace through the MoE expert cache\n"
#endif
#ifdef ONEBIT_LLAMA_INPROC
                 "  llama-probe [model.gguf]    the linked llama.cpp: ggml device roster, then load a GGUF\n"
                 "  llama-serve --model M.gguf  OpenAI surface served from llama.cpp in this process\n"
                 "                              in THIS process (engine#3848)\n"
#endif
#ifdef ONEBIT_ORT
                 "  ort-info                    the ONNX Runtime this binary links (pin, EP roster)\n"
                 "  ort-run <model.onnx>        a plain ONNX model through ORT, our EP before the CPU\n"
#endif
                 "  version                     print the version\n"
                 "  help                        show this help\n");
#ifdef ONEBIT_NPU
    for (const auto& c : onebit::npu::private_commands())
        std::fprintf(out, "  %-27s %s\n", (c.name + " [options]").c_str(), c.help.c_str());
#endif
}

#ifdef ONEBIT_NPU
// Token ids in, token ids out. Prints one id per line on stdout and the timing
// on stderr; --dump-logits writes each step's logits as float32
// (decode_logits_idx<N>.bin, N = decode step), for comparison with a reference; --dump-rows
// (sealed route) writes every row's float32 vocabulary-wide logits to <dir>/row_<i>.bin.
int run_npu(int argc, char** argv) {
    std::string model_dir, kernel_dir, ids, dump, dump_rows;
    onebit::npu::GenerateOptions opt;
    opt.max_tokens = 24;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--model") model_dir = next();
        else if (a == "--kernels") kernel_dir = next();
        else if (a == "--ids") ids = next();
        else if (a == "-n") opt.max_tokens = std::stoi(next());
        else if (a == "--repetition-penalty") opt.repetition_penalty = std::stof(next());
        else if (a == "--no-eos") opt.stop_at_eos = false;
        else if (a == "--dump-logits") dump = next();
        else if (a == "--dump-rows") dump_rows = next();
        else if (a == "--help" || a == "-h") {
            std::printf("usage: 1bit npu-run --model <dir> --kernels <dir> --ids \"<id> <id> ...\"\n"
                        "                    [-n 24] [--repetition-penalty 1.1] [--no-eos] [--dump-logits <dir>] [--dump-rows <dir>]\n"
                        "  --model    directory with model.q4nx and config.json\n"
                        "  --kernels  the pack's kernel directory. Two generations are driven: the per-role lane set\n"
                        "             (layer_ctx{1,2,17}.elf, lmhead.elf, layer.pdi) as a token loop, and the sealed set\n"
                        "             (SEALED-*/full_i8_*) through the in-tree forward as ONE multi-row pass, printing each\n"
                        "             row's choice (engine#1862; -n does not apply to the sealed route)\n"
                        "  --dump-rows <dir>  sealed route: write every row's float32 vocabulary-wide logits to\n"
                        "             <dir>/row_<i>.bin (i = the id's position in --ids) -- per-position distributions\n"
                        "             for a KLD comparison against a reference (tools/npu_kld_score.py)\n");
            return 0;
        } else throw std::runtime_error("unknown option " + a);
    }
    if (model_dir.empty() || kernel_dir.empty() || ids.empty()) throw std::runtime_error("--model, --kernels and --ids are required");
    std::vector<int> prompt;
    std::istringstream in(ids);
    for (int t; in >> t;) prompt.push_back(t);

    // engine#1862: a kernel directory from the sealed/full-ELF generation has no layer_ctx*.elf, and the bare
    // "cannot read <dir>/layer_ctx1.elf" from npu/lane.cpp reads as a missing file rather than a different route.
    // Name the generation that IS there, and the command that drives it.
    {
        namespace fs = std::filesystem;
        if (!fs::exists(fs::path(kernel_dir) / "layer_ctx1.elf")) {
            int sealed = 0;
            std::error_code ec;
            for (const auto& ent : fs::directory_iterator(kernel_dir, ec)) {
                const std::string name = ent.path().filename().string();
                if (ent.path().extension() == ".elf" &&
                    (name.rfind("SEALED-", 0) == 0 || name.rfind("full_i8_", 0) == 0))
                    ++sealed;
            }
            if (sealed > 0) {
                // engine#1862: this is every pack on disk, so refuse-and-redirect was the wrong answer for the CLI that
                // exists to hand N ids to ONE pass. The sealed set is driven by the same in-tree forward `forward-serve`
                // uses; run the ids through it and print each row's choice.
                std::fprintf(stderr, "1bit npu-run: sealed kernel set (%d ELF(s)), one multi-row pass through the "
                                     "in-tree forward\n", sealed);
                return onebit::run_forward_ids(model_dir, kernel_dir, prompt, opt.max_tokens,
                                               opt.repetition_penalty, std::getenv("NPU_INFER_HOST_GEMM") != nullptr,
                                               dump_rows);
            }
            throw std::runtime_error("no kernel set in " + kernel_dir +
                                     ": neither layer_ctx1.elf (the per-role set npu-run drives) nor a SEALED-*/full_i8_* "
                                     "ELF (the sealed set) is present");
        }
    }

    const onebit::npu::Model model(model_dir);
    if (!dump_rows.empty())
        throw std::runtime_error("--dump-rows: the per-role lane set (layer_ctx*.elf) does not take it; --dump-rows is the "
                                 "sealed (SEALED-*/full_i8_*) route's. Use --dump-logits for the lane set's steps");
    auto t0 = std::chrono::steady_clock::now();
    onebit::npu::Lane lane(model, kernel_dir);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::vector<float> lg;
    if (!dump.empty())
        opt.on_logits = [&](int step, onebit::npu::Lane& l) {
            l.logits(lg);
            std::ofstream(dump + "/decode_logits_idx" + std::to_string(step) + ".bin", std::ios::binary)
                .write(reinterpret_cast<const char*>(lg.data()), std::streamsize(lg.size() * sizeof(float)));
        };
    const auto r = onebit::npu::generate(lane, model, prompt, opt);
    for (int t : r.tokens) std::printf("%d\n", t);
    std::fprintf(stderr, "load %.0f ms | prefill %zu tokens %.1f ms | decode %zu tokens %.1f ms/token (%.1f tok/s)%s\n",
                 load_ms, prompt.size(), r.prefill_ms, r.tokens.size(), r.decode_ms / double(r.tokens.size()),
                 1000.0 * double(r.tokens.size()) / r.decode_ms, r.stopped_at_eos ? " | stopped at EOS" : "");
    return 0;
}
#endif

#ifdef ONEBIT_LAYA
// One request in, one device out (RFC #186): Laya classifies the request (laya/route.h) and the
// route policy (config/route-policy.json or --route-policy) picks among --devices. --classify
// also prints the class and Laya's confidence. --serve keeps the scorer resident and answers one
// decision per stdin line (app/route_serve.cpp), which is the form the fork calls per request.
int run_route(int argc, char** argv) {
    std::string laya_model, state, policy_path, devices_str = "npu,hrx,cpu";
    bool classify = false, serve = false, json_out = false;
    onebit::RouteEvalOptions ev;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--laya-model") laya_model = next();
        else if (a == "--state") state = next();
        else if (a == "--devices") devices_str = next();
        else if (a == "--route-policy") policy_path = next();
        else if (a == "--classify") classify = true;
        else if (a == "--json") json_out = true;
        else if (a == "--serve") serve = true;
        else if (a == "--laya-models") ev.table = next();
        else if (a == "--eval") ev.eval_cases = next();
        else if (a == "--dump-encoder") ev.dump_cases = next();
        else if (a == "--out") ev.out_dir = next();
        else if (a == "--per-case") ev.per_case = next();
        else if (a == "--rotate") ev.rotate = true;
        else if (a == "--help" || a == "-h") {
            std::printf("usage: 1bit route [--laya-model <dir>] --state <text> [--devices npu,hrx,cpu]\n"
                        "                  [--route-policy FILE] [--classify]\n"
                        "  Laya classifies the request (code, prose, short, long_doc) and the route policy\n"
                        "  picks one of the devices; --classify prints \"<class> <confidence> <device>\"\n"
                        "  and --json prints the same decision as one JSON line\n"
                        "usage: 1bit route --serve [--laya-model <dir>] [--devices npu,hrx,cpu]\n"
                        "                  [--route-policy FILE]\n"
                        "  Resident: loads the scorer once, then reads one {\"state\": \"<text>\"} per line\n"
                        "  on stdin and writes one {\"class\",\"confidence\",\"device\",\"decision_ms\"}\n"
                        "  per line on stdout, after a first {\"ready\":true,\"load_ms\":N} line; EOF exits\n"
                        "usage: 1bit route --laya-models FILE [--laya-model <dir>] --eval CASES.jsonl [--json]\n"
                        "                  [--per-case OUT.jsonl]\n"
                        "  The table's question over labelled states ({\"state\",\"label\"} per line), the path\n"
                        "  serve --laya-models takes: accuracy, per-class recall and precision, confusion,\n"
                        "  confidence, ECE, log loss and decision time\n"
                        "usage: 1bit route --laya-models FILE [--laya-model <dir>] --dump-encoder CASES.jsonl\n"
                        "                  --out DIR [--rotate]\n"
                        "  Writes the decision head's input for each case (DIR/h.f32, DIR/cases.jsonl,\n"
                        "  DIR/dump.json) for a head-only fine-tune; --rotate adds every option order\n");
            return 0;
        } else throw std::runtime_error("unknown option " + a);
    }
    if (!ev.table.empty()) {
        if (serve || !state.empty() || classify)
            throw std::runtime_error("--laya-models takes --eval or --dump-encoder, not --state, --classify or --serve");
        ev.laya_model = laya_model;
        ev.json = json_out;
        return onebit::run_route_eval(ev);
    }
    if (!ev.eval_cases.empty() || !ev.dump_cases.empty()) throw std::runtime_error("--eval and --dump-encoder need --laya-models FILE");
    if (!serve && state.empty()) throw std::runtime_error("--state <text> is required");

    std::vector<std::string> devices;
    std::string cur;
    for (std::istringstream ss(devices_str); std::getline(ss, cur, ',');)
        if (!cur.empty()) devices.push_back(cur);
    if (devices.empty()) throw std::runtime_error("--devices is empty");
    if (serve) return onebit::run_route_serve(laya_model, devices, policy_path);

    // One resolution chain for `serve --laya` and this command (app/laya_checkpoint.h), so the two
    // cannot disagree about where the checkpoint is.
    try {
        laya_model = onebit::laya_checkpoint(laya_model);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "1bit route: %s\n", e.what());
        return 1;
    }
    const onebit::laya::RoutePolicy policy = onebit::laya::load_route_policy(policy_path);
    const auto t0 = std::chrono::steady_clock::now();
    onebit::laya::Scorer scorer;
    if (!scorer.load(laya_model)) {
        std::fprintf(stderr, "1bit route: %s\n", scorer.error().c_str());
        return 1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const onebit::laya::RequestClass cls = onebit::laya::classify_request(scorer, state);
    if (cls.label.empty()) {
        std::fprintf(stderr, "1bit route: %s\n", scorer.error().c_str());
        return 1;
    }
    const std::string device = policy.pick(cls.label, cls.confidence, devices);
    const auto t2 = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (json_out)
        std::printf("%s\n", onebit::route_json_line(cls.label, cls.confidence, device, ms(t1, t2)).c_str());
    else if (classify) std::printf("%s %.2f %s\n", cls.label.c_str(), cls.confidence, device.c_str());
    else std::printf("%s\n", device.c_str());
    std::fprintf(stderr, "1bit route: scorer loaded in %.0f ms, decision in %.0f ms\n", ms(t0, t1), ms(t1, t2));
    return 0;
}
#endif

}  // namespace

int main(int argc, char** argv) {
#ifdef ONEBIT_NPU_PRIVATE
    onebit::npu::register_private_addon();
#endif
    if (argc < 2) {
        usage(stderr);
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "serve") {
        // engine#3864: an image model takes the OpenAI image route in this process; every other model,
        // including a GGUF path, falls through to run_serve exactly as before.
        int image_rc = 0;
        if (onebit::image::maybe_serve_image(argc - 2, argv + 2, &image_rc)) return image_rc;
        try {
            return onebit::run_serve(argc - 2, argv + 2);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "1bit serve: %s\n", e.what());
            return 1;
        }
    }
    if (cmd == "models") return onebit::run_models(argc - 2, argv + 2);
    if (cmd == "image-info") return onebit::image::run_image_info(argc - 2, argv + 2);
    if (cmd == "image") return onebit::image::run_image(argc - 2, argv + 2);
    if (cmd == "convert-hf") {
        // engine#3857: ahead-of-time conversion, so the GPU route can serve the format most
        // models on Hugging Face are published in. Pure CPU: no device is opened here.
        try {
            std::string dir, out, dtype = "bf16", name, quant = "none", pre;
            for (int i = 0; i < argc - 2; ++i) {
                const std::string a = argv[i + 2];
                auto next = [&]() -> std::string {
                    if (i + 3 >= argc) throw std::runtime_error(a + " needs a value");
                    const int at = i + 3;
                    ++i;
                    return argv[at];
                };
                if (a == "--out" || a == "-o") out = next();
                else if (a == "--dtype") dtype = next();
                else if (a == "--name") name = next();
                else if (a == "--quant") quant = next();
                else if (a == "--tokenizer-pre") pre = next();
                else if (a == "--help" || a == "-h") {
                    std::printf("usage: 1bit convert-hf <checkpoint dir> [--out FILE.gguf] [--dtype bf16|f16|f32|same]\n"
                                "                         [--quant none|auto|q8_0|q4_1|mxfp4] [--name NAME]\n"
                                "                         [--tokenizer-pre NAME]\n"
                                "\n"
                                "  Writes <model>.gguf from a Hugging Face checkpoint directory (config.json +\n"
                                "  *.safetensors). --dtype is the exact dtype to write; --quant q8_0 keeps the 2-D\n"
                                "  weights quantised at block 32 instead, --quant q4_1 keeps a 4-bit weight-only\n"
                                "  checkpoint (AWQ / GPTQ) in its own codes (engine#3858). Quantised checkpoints are\n"
                                "  decoded exactly on the way: FP8 E4M3 with its weight_scale, AWQ/GPTQ int4 with its\n"
                                "  scales and zero points, and Quark MXFP4 (E2M1 + E8M0 at block 32, --quant mxfp4 keeps it\n"
                                "  bit-exact) -- refusing by name the packings it cannot express.\n"
                                "  --quant auto writes the exact dtype when the output directory has room for it and\n"
                                "  q8_0 when it does not (counted at the size --dtype will write, so f32 needs twice\n"
                                "  the checkpoint). Either way the file is written under <out>.tmp.<pid>, fsynced\n"
                                "  (POSIX) and renamed at the end, so an interrupted conversion leaves nothing a loader would\n"
                                "  read, and a conversion the directory cannot hold is refused before it starts\n"
                                "  (the checkpoint stays on disk too, so the pair costs two of them).\n"
                                "  --tokenizer-pre names llama.cpp's pre-tokenizer (tokenizer.ggml.pre) when the\n"
                                "  checkpoint's own recipe cannot decide it. Deepseek V2 and Coder-V2 carry identical\n"
                                "  pre_tokenizer blocks, so a Coder checkpoint converts as deepseek-llm unless this says\n"
                                "  otherwise; without any pre-tokenizer llama.cpp splits with its generic rules.\n"
                                "  architectures with a tensor-name map in this build: %s\n",
                                onebit::hf2gguf::known_architectures().c_str());
                    return 0;
                } else if (dir.empty() && a.size() > 0 && a[0] != '-') {
                    dir = a;
                } else {
                    throw std::runtime_error("unknown argument " + a);
                }
            }
            if (dir.empty()) throw std::runtime_error("a checkpoint directory is needed (convert-hf --help)");
            if (out.empty()) {
                std::string base = dir;
                while (!base.empty() && base.back() == '/') base.pop_back();
                const size_t slash = base.find_last_of('/');
                out = (slash == std::string::npos ? base : base.substr(slash + 1)) + ".gguf";
            }
            onebit::hf2gguf::Options opt;
            opt.dir = dir;
            opt.out = out;
            opt.dtype = dtype;
            opt.quant = quant;
            opt.pre = pre;
            opt.name = name;
            const onebit::hf2gguf::Result r = onebit::hf2gguf::convert(opt);
            // The count, not just the fact: "dropped" without a number asks the operator to trust the
            // converter, and the number is the only thing that distinguishes "the draft head" from "a rule
            // that ate a layer" (engine#3857 slice 11 review).
            const std::string dropped_mtp = r.dropped_mtp
                                                ? ", NextN/MTP block dropped (" + std::to_string(r.dropped_mtp) + " tensors)"
                                                : std::string();
            // engine#3857 slice 12 review: an unrecognised pre-tokenizer leaves no `tokenizer.ggml.pre`, and
            // llama.cpp then merges across whitespace. That is never silent: it is on the line below.
            // BACKLOG 12-12: a ConditionalGeneration wrapper carries a vision tower the map does not name; it is
            // dropped by prefix, and the count is on the line for the same reason the MTP count is.
            const std::string dropped_vision =
                r.dropped_vision ? ", vision tower dropped (" + std::to_string(r.dropped_vision) + " tensors)"
                                 : std::string();
            const std::string pre_warn = r.pre_unrecognised
                                             ? std::string(", pre-tokenizer UNRECOGNISED: no pre key, "
                                                           "llama.cpp will degrade")
                                             : std::string();
            std::printf("1bit convert-hf: %s -> %s (%zu tensors, %.1f MB, %s%s%s%s%s)\n", opt.dir.c_str(),
                        opt.out.c_str(), r.tensors, static_cast<double>(r.data_bytes) / (1024.0 * 1024.0),
                        r.arch.c_str(), dropped_mtp.c_str(), dropped_vision.c_str(), pre_warn.c_str(),
                        r.ignored ? ", some derived tensors dropped" : "");
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "1bit convert-hf: %s\n", e.what());
            return 1;
        }
    }
    if (cmd == "q4nx-cache") {
        // engine#1788 / disk pressure: the sweep as a command, because a serve start is otherwise the only trigger and
        // nothing serves while the NPU is off. Deliberately outside every #ifdef -- host only, no device.
        return ::run_q4nx_cache(argc - 2, argv + 2);
    }
#ifdef ONEBIT_NPU_HOST
    if (cmd == "pack") {
        // engine#3848 item 3: the repack without python. `--weight-layout b8` is the one option the
        // converter has that a packer must pass through (the container records which kernel family the
        // codes are for); everything else it decides from the file.
        onebit::npu::Q4nxPackOptions opt;
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--tokenizer" && i + 1 < argc) {
                opt.tokenizer_dir = argv[++i];
            } else if (a == "--dtype8" && i + 1 < argc) {
                opt.dtype8 = argv[++i];
            } else if (a == "--weight-layout" && i + 1 < argc) {
                // the converter's own choices (tools/gguf_to_q4nx.py: choices=("rm","b8")): this field
                // tells forward-serve which kernel family to build for, so a typo has to fail here and
                // not become metadata the runtime has to interpret
                opt.weight_layout = argv[++i];
                if (opt.weight_layout != "rm" && opt.weight_layout != "b8") {
                    std::fprintf(stderr,
                                 "1bit pack: --weight-layout must be rm or b8 (got '%s'): it records which "
                                 "kernel family the codes are for, so a value no family implements would "
                                 "be metadata the runtime cannot act on\n",
                                 opt.weight_layout.c_str());
                    return 2;
                }
            } else if (a == "-h" || a == "--help") {
                std::printf("usage: 1bit pack <model.gguf> <out dir> [--tokenizer DIR] [--weight-layout rm|b8]\n"
                            "                     [--dtype8 REGEX]\n"
                            "  writes <out dir>/model.q4nx and config.json, and copies tokenizer.json and\n"
                            "  tokenizer_config.json from the GGUF's directory (or --tokenizer) when they are\n"
                            "  there: a directory without them is one `1bit forward-serve` refuses, and this\n"
                            "  says so on stderr rather than reporting a success nobody can serve.\n"
                            "  --dtype8 REGEX stores the tensors whose Q4NX name matches as Q8 chunks instead of\n"
                            "  q4_1 (a tensor already exact at 4 bits keeps q4_1: 8 bits would only grow it).\n");
                return 0;
            } else if (a[0] == '-') {
                std::fprintf(stderr, "1bit pack: unknown argument %s\n", a.c_str());
                return 2;
            } else if (opt.gguf.empty()) {
                opt.gguf = a;
            } else if (opt.out_dir.empty()) {
                opt.out_dir = a;
            } else {
                std::fprintf(stderr, "1bit pack: unexpected extra argument %s\n", a.c_str());
                return 2;
            }
        }
        if (opt.gguf.empty() || opt.out_dir.empty()) {
            std::fprintf(stderr,
                         "usage: 1bit pack <model.gguf> <out dir> [--tokenizer DIR] [--weight-layout rm|b8]\n");
            return 2;
        }
        onebit::npu::Q4nxPackSummary sum;
        std::string                  err;
        if (!onebit::npu::q4nx_pack(opt, sum, err)) {
            std::fprintf(stderr, "1bit pack: %s\n", err.c_str());
            return 1;
        }
        std::printf("1bit pack: %s -> %s: %llu tensors (%llu exact, %llu requantised, %llu Q8), %llu bytes\n",
                    opt.gguf.c_str(), opt.out_dir.c_str(), static_cast<unsigned long long>(sum.tensors),
                    static_cast<unsigned long long>(sum.exact), static_cast<unsigned long long>(sum.requant),
                    static_cast<unsigned long long>(sum.dtype8),
                    static_cast<unsigned long long>(sum.file_bytes));
        if (!sum.tokenizer_copied) {
            std::fprintf(stderr,
                         "1bit pack: WARNING: no tokenizer.json beside %s: the directory has model.q4nx and "
                         "config.json only, and 1bit forward-serve will refuse it (pass --tokenizer DIR)\n",
                         opt.gguf.c_str());
        }
        return 0;
    }
    if (cmd == "npu-pack") {
        try {
            // `npu-pack vision <pack dir>`: the vision component of a two-component pack (engine#1788), read by
            // npu/vision_pack.h rather than the OGA importer, which knows nothing of it.
            if (argc >= 3 && std::string(argv[2]) == "vision") {
                if (argc != 4 || argv[3][0] == '-') {
                    std::fprintf(stderr, "usage: 1bit npu-pack vision <pack dir>\n"
                                         "  reads the pack's vision component (config.json's vision_model_weight, default\n"
                                         "  vision_weight.q4nx): every tensor placed, the tower's geometry from the tensors'\n"
                                         "  own shapes, and each config.json field the tensors overrule\n");
                    return argc == 4 ? 0 : 2;
                }
                return onebit::npu::vision::print_info(argv[3]);
            }
            return onebit::npu::pack_import::run(argc - 2, argv + 2);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "1bit npu-pack: %s\n", e.what());
            return 1;
        }
    }
    if (cmd == "onnx-info")
        // engine#3859: an ORT GenAI package's repack plan, refused by name. Reads files and maps a
        // graph; no device, no ONNX Runtime (the ORT-linking path is `ort-run`, #647).
        return onebit::onnx::genai::run(argc - 1, argv + 1);
    if (cmd == "onnx2gguf")
        // engine#3859: the write. Decodes the package's MatMulNBits weights into Q4_1/Q8_0 and
        // containerises them with the convert-hf writer; no device, no ONNX Runtime.
        return onebit::onnx::repack::run(argc - 1, argv + 1);
#endif
#ifdef ONEBIT_NPU
    if (cmd == "unified") {
        try {
            return onebit::run_unified(argc - 2, argv + 2);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "1bit unified: %s\n", e.what());
            return 1;
        }
    }
    if (cmd == "npu-run") {
        try {
            return run_npu(argc - 2, argv + 2);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "1bit npu-run: %s\n", e.what());
            return 1;
        }
    }
    if (cmd == "forward-serve") {
        try {
            return onebit::run_forward_serve(argc - 2, argv + 2);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "1bit forward-serve: %s\n", e.what());
            return 1;
        }
    }
    if (const auto* c = onebit::npu::find_private_command(cmd)) {
        try {
            return c->run(argc - 2, argv + 2);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "1bit %s: %s\n", cmd.c_str(), e.what());
            return 1;
        }
    }
#endif
    if (cmd == "laya-first") {
        try {
            return onebit::run_laya_first(argc - 2, argv + 2);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "1bit laya-first: %s\n", e.what());
            return 1;
        }
    }
#ifdef ONEBIT_LAYA
    if (cmd == "route") {
        try {
            return run_route(argc - 2, argv + 2);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "1bit route: %s\n", e.what());
            return 1;
        }
    }
#endif
#ifdef ONEBIT_MOE
    if (cmd == "moe-cache") {
        try {
            return onebit::moe::run_moe_cache(argc - 2, argv + 2);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "1bit moe-cache: %s\n", e.what());
            return 1;
        }
    }
#endif
#ifdef ONEBIT_LLAMA_INPROC
    if (cmd == "llama-probe") {
        return onebit_llama_probe_main(argc - 2, argv + 2);
    }
    if (cmd == "llama-serve") {
        return onebit_llama_serve_main(argc - 2, argv + 2);
    }
#endif
#ifdef ONEBIT_ORT
    if (cmd == "ort-info") {
        return onebit_ort_info_main(argc - 1, argv + 1);
    }
    if (cmd == "ort-run") {
        return onebit_ort_run_main(argc - 1, argv + 1);
    }
#endif
    if (cmd == "version" || cmd == "--version") {
        std::printf("1bit %s (%s)\n", kVersion, kBuildStamp);
        return 0;
    }
    if (cmd == "help" || cmd == "--help" || cmd == "-h") {
        usage(stdout);
        return 0;
    }
    std::fprintf(stderr, "1bit: unknown command '%s'\n\n", cmd.c_str());
    usage(stderr);
    return 2;
}
