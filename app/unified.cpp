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

// `1bit unified -m <model dir> -p <port>`: one native model on the NPU, behind OpenAI
// endpoints. It is `1bit serve`'s NPU route (serve.cpp). The model decides the path
// (npu_model_kind): Qwen2/Qwen3 dense models run on the fast lane (docs/npu.md), a model
// a private add-on registered a route for on that route (npu/private_route.h).
//
//   GET  /health, /v1/health    200 once the model is on the device
//   GET  /v1/models             the one model
//   POST /v1/chat/completions   ChatML prompt, greedy decoding, optional SSE stream
//   POST /v1/completions        raw prompt
//
// Requests run one at a time: the device holds one cache. The fast lane rewrites it from
// position 0 per request; a private route may reuse it (usage.prompt_tokens_details).
#include "unified.h"
#include "npu_queue.h"
#include "think_split.h"
#include "reasoning_budget.h"        // reasoning_budget_tokens, honoured on chat completions (forced close tag)
#include "reasoning_budget_field.h"  // the request-field parsing and its 400s
#include "repetition_penalty_field.h"
#include "think_template.h"  // engine#2135: what enable_thinking can mean, read off the pack's template

#include "generate.h"
#include "model.h"
#include "private_route.h"
#include "npu_tool_grammar.h"  // engine#3193: the private-route tools refusal
#include "npu_template.h"     // engine#3193: the container's own chat template (#963 option 2)
#include "npu_stop_tokens.h"    // engine#3937: config.json's ids are a number OR a list, never a thrown type error
#include "tokenizer.h"

#include <httplib.h>
#include "http_guard.h"
#include "npu_device_lock.h"  // engine#612: one process owns the array unless the operator says otherwise
#include "npu_load_retry.h"   // engine #1010: an evict->load race is transient, a cold NPU context is not
#include "serve_watchdog.h"  // npu_run_failed: a failed runlist means this process's NPU context is dead
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>

namespace onebit {

namespace {

using json = nlohmann::json;

// The device is held by another request for longer than this serve will wait: a refusal with a status
// code (503 + Retry-After), never a silent pause and never a 500.
struct DeviceBusy : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Engine {
    std::string id;
    std::unique_ptr<npu::Model> model;
    std::unique_ptr<npu::Tokenizer> tok;
    std::unique_ptr<npu::Lane> lane;  // the fast lane, or
    std::unique_ptr<npu::PrivateSession> priv;  // a private route's session
    int max_context = npu::Lane::kMaxContext;
    int reasoning_budget = -1;     // --reasoning-budget N: default when the chat request carries no field (-1 = none)
    float default_penalty = 1.1f;  // greedy 0.6B models loop without it
    bool open_think = false;       // the template opens "<think>\n" when thinking is on
    ThinkTemplate think_tmpl;      // engine#2135: the pack's own chat_template, as far as thinking goes
    // engine#3193: the container's template, rendered the same way `1bit forward-serve` renders it. This path used to
    // hand-roll ChatML, which is #963's defect on the route Lemonade drives: the FLM Qwen3 template emits an empty
    // system turn ("<|im_start|>system\n<|im_end|>\n") that ChatML omits -- 22 tokens served where 27 are rendered,
    // and on Qwen3-1.7B that five-token difference turns "the first five primes" into "3, 5, 7, 11, 13".
    npu::ChatTemplate tmpl;
    std::string bos_text, eos_text;
    // Admission to the device: one request at a time, or a private route's max_concurrent() (engine#3318). Timed: the
    // wait for it is bounded (engine#911).
    DeviceSlots mu;
    // How long a STREAMED request may wait for the device before it is told the device is busy (engine#1024).
    // The one-device lock below serialises generations, and an *unbounded, silent* wait is what made a
    // second request look like a hung answer: measured on this box, a 48-token probe queued 10.04 s with
    // zero bytes on the wire and then answered in 51 ms, so Lemonade's proxy gave up at ~6 s ("0 chunks
    // in 5.9 s / backend did not send [DONE]", engine#911). 5 s then answered before that proxy did - but
    // on the appliance a single user's first request IS a whole generation (c23 board 2026-11-04: a
    // 1000-token row held the device 14 s and the owner's chat got 503 "the NPU is busy"). So a stream, which
    // can be told it is queueing (one empty delta a second, app/npu_queue.h), waits for a full generation; the
    // 503 is only for a wait past this.
    int queue_ms = 300000;
    // How long a NON-STREAMED request may wait. It cannot be told anything while it waits - an empty body is not
    // a signal - so a long wait would be exactly the #911 shape again, just longer. It keeps the old short bound
    // and answers 503 + Retry-After, which a client (Lemonade's BackendWatchdog included) can act on.
    int queue_ms_plain = 5000;

    // reused: prompt tokens already on the device (a private route's); cache: where from,
    // empty when none.
    npu::GenerateResult generate(const std::vector<int>& ids, const npu::GenerateOptions& opt, size_t& reused,
                                 std::string& cache) {
        reused = 0;
        cache.clear();
        if (lane) return npu::generate(*lane, *model, ids, opt);
        npu::PrivateRequest pr;
        pr.max_tokens = opt.max_tokens;
        pr.repetition_penalty = opt.repetition_penalty;
        pr.penalty_window = opt.penalty_window;
        pr.on_token = opt.on_token;
        auto r = priv->generate(ids, pr);
        npu::GenerateResult out;
        out.tokens = std::move(r.tokens);
        out.prefill_ms = r.prefill_ms;
        out.decode_ms = r.decode_ms;
        out.stopped_at_eos = r.stopped_at_eos;
        reused = r.reused;
        cache = std::move(r.cache);
        return out;
    }
};

// The chat scaffold for the model families the lane serves. Hugging Face ships
// the template as Jinja; ChatML is what Qwen2 and Qwen3 render it to for plain
// text messages, with generation starting after "<|im_start|>assistant\n".
// The pack's chat template, or "" when it has none this can read: tokenizer_config.json's `chat_template` (a string,
// or a list of {name, template} where "default" wins), else chat_template.jinja. Only think_template_of() reads it;
// "" makes that rule change nothing (engine#2135).
std::string read_chat_template(const std::string& model_dir) {
    try {
        std::ifstream f(model_dir + "/tokenizer_config.json");
        if (f) {
            const json cfg = json::parse(f, nullptr, /*allow_exceptions=*/false);
            if (cfg.is_object() && cfg.contains("chat_template")) {
                const json& t = cfg["chat_template"];
                if (t.is_string()) return t.get<std::string>();
                if (t.is_array()) {
                    std::string first;
                    for (const auto& one : t) {
                        if (!one.is_object() || !one.contains("template") || !one["template"].is_string()) continue;
                        if (one.value("name", "") == "default") return one["template"].get<std::string>();
                        if (first.empty()) first = one["template"].get<std::string>();
                    }
                    if (!first.empty()) return first;
                }
            }
        }
        std::ifstream j(model_dir + "/chat_template.jinja");
        if (j) return std::string((std::istreambuf_iterator<char>(j)), std::istreambuf_iterator<char>());
    } catch (const std::exception&) {
    }
    return {};
}

// `think`: what follows the assistant prefix (think_template.h decides it from the request and the pack's template):
// an opened block (Qwen3.6's template opens one when thinking is on), the empty block Qwen3's template emits for
// enable_thinking false, or nothing.
std::string chatml(const json& messages, ThinkPrompt think = ThinkPrompt::none) {
    std::string p;
    for (const auto& m : messages) {
        std::string content;
        const auto& c = m.at("content");
        if (c.is_string()) {
            content = c;
        } else if (c.is_array()) {  // [{type: text, text: ...}, ...]
            for (const auto& part : c)
                if (part.value("type", "") == "text") content += part.value("text", "");
        }
        p += "<|im_start|>" + m.at("role").get<std::string>() + "\n" + content + "<|im_end|>\n";
    }
    p += "<|im_start|>assistant\n";
    // chat_template_kwargs.enable_thinking = false on a template with the switch: what Qwen3's own template emits, an
    // empty think block, so the model answers directly. On a template without it, think_plan() never asks for this.
    if (think == ThinkPrompt::empty_block) p += "<think>\n\n</think>\n\n";
    else if (think == ThinkPrompt::open) p += "<think>\n";
    return p;
}

// The longest prefix of `s` that does not end inside a UTF-8 sequence.
size_t complete_utf8(const std::string& s) {
    size_t lead = s.size();
    while (lead > 0 && s.size() - lead < 4 && (static_cast<unsigned char>(s[lead - 1]) & 0xC0) == 0x80) --lead;
    if (lead == 0) return s.size();
    const unsigned char c = static_cast<unsigned char>(s[lead - 1]);
    const size_t need = (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
    return s.size() - (lead - 1) >= need ? s.size() : lead - 1;
}

std::string now_id(const char* prefix) {
    static std::atomic<unsigned> n{0};
    return std::string(prefix) + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + "-" +
           std::to_string(n++);
}

// on_run_failed: the request that ends with a failed NPU runlist is answered with its error frame, and
// this asks the process to leave once that frame is out (app/serve_watchdog.h, npu_run_failed).
void handle_generate(Engine& e, const httplib::Request& req, httplib::Response& res, bool chat,
                     const std::function<void(const std::string&)>& on_run_failed) {
    json body;
    try {
        body = json::parse(req.body);
    } catch (const std::exception&) {
        res.status = 400;
        res.set_content(R"({"error":{"message":"request body is not JSON"}})", "application/json");
        return;
    }
    const auto penalty = parse_repetition_penalty(body, e.default_penalty);
    if (!penalty) {
        res.status = 400;
        res.set_content(R"({"error":{"message":"repetition_penalty must be a positive finite number"}})",
                        "application/json");
        return;
    }
    // engine#3193: a private route's session generates its own tokens and cannot carry a tool grammar, so a
    // request with `tools`/`tool_choice` used to be answered as prose -- silently the wrong shape, where the
    // per-op forward emits a real tool_calls. Refused rather than ignored, like the over-context case below.
    // engine#3287: except tools that are only OFFERED (tool_choice absent/"auto"/"none"), which are dropped first: a plain
    // answer is a correct reply to those on every route (npu_tool_grammar.h), and the Lemonade page offers 19 of them
    // with every chat. A demanded call ("required", a named function) still reaches the refusal.
    std::size_t tools_ignored = 0;
    // Reasoning budget (`reasoning_budget_tokens`, the llama.cpp route's field): honoured here on chat completions
    // by forcing the closing think tag into the context (app/reasoning_budget.h). A wrong type is refused, and a
    // budget on a raw completion is refused by name (there is no chat template / think block to budget there).
    const onebit::ReasoningBudgetRequest rb = onebit::parse_reasoning_budget(body);
    if (rb.invalid) {
        res.status = 400;
        res.set_content(json{{"error", {{"message", rb.error}}}}.dump(), "application/json");
        return;
    }
    const long long eff_tokens = onebit::effective_reasoning_budget(rb, e.reasoning_budget);
    const bool budget_on = eff_tokens >= 0;
    const std::string budget_field = rb.present ? rb.key : std::string("reasoning_budget_tokens");
    std::string budget_message;
    if (budget_on) {
        if (!chat) {
            res.status = 400;
            res.set_content(json{{"error", {{"message", onebit::reasoning_budget_raw_completion_refusal(budget_field)}}}}.dump(),
                            "application/json");
            return;
        }
        if (e.priv) {
            // the private NPU route generates through its own session and cannot force a token: refuse, never ignore
            res.status = 400;
            res.set_content(json{{"error", {{"message", budget_field + " is not supported on the private NPU route (it cannot force tokens); drop it (and any --reasoning-budget), or send chat_template_kwargs.enable_thinking: false"}}}}.dump(),
                            "application/json");
            return;
        }
        if (body.contains("reasoning_budget_message") && !body["reasoning_budget_message"].is_null()) {
            if (!body["reasoning_budget_message"].is_string()) {
                res.status = 400;
                res.set_content(json{{"error", {{"message", "reasoning_budget_message must be a string"}}}}.dump(),
                                "application/json");
                return;
            }
            budget_message = body["reasoning_budget_message"].get<std::string>();
        }
    }
    if (chat) {
        tools_ignored = npu::npu_drop_offered_tools(body);
        if (tools_ignored) {
            res.set_header("X-1bit-Tools-Ignored", std::to_string(tools_ignored));
            std::fprintf(stderr, "1bit unified: %s: ignored %zu offered tool(s) (tool_choice auto/none): this route answers "
                                 "without tool calls (engine#3287)\n", e.id.c_str(), tools_ignored);
        }
    }
    if (chat) {
        // engine#3193: which NPU path this model is on decides the sentence, because the two have different
        // (equally real) reasons and different ways out -- e.priv is set only on the private route.
        const std::string why = npu::npu_constraint_refusal(body, e.id, e.priv != nullptr);
        if (!why.empty()) {
            res.status = 400;
            res.set_content(json{{"error", {{"message", why}}}}.dump(), "application/json");
            return;
        }
    }
    std::string prompt;
    bool split_reasoning = false, think_opened = false;
    ThinkPrompt plan_prompt = ThinkPrompt::none;
    try {
        bool thinking = true;
        if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object())
            thinking = body["chat_template_kwargs"].value("enable_thinking", true);
        // engine#2135: the prompt and the split follow the pack's template, not only the request's flag.
        const ThinkPlan plan = think_plan(chat, thinking, body.value("reasoning_format", std::string("auto")) == "none",
                                          e.open_think, e.think_tmpl);
        if (chat && e.tmpl.present() && npu::renderer_built()) {
            // engine#3193: the container's template, not ChatML. `request_template_vars` carries the request's
            // chat_template_kwargs/tools exactly as the per-op forward passes them, so the two routes agree token for
            // token; an omitted enable_thinking stays undefined so the template's own default applies.
            nlohmann::ordered_json ordered = nlohmann::ordered_json::parse(req.body);
            // the same drop as above, on the copy the template sees: dropped tools must not reach the prompt
            if (tools_ignored) npu::npu_drop_offered_tools(ordered);
            prompt = npu::render_chat_template(e.tmpl, npu::messages_for_template(ordered.at("messages")),
                                               /*add_generation_prompt=*/true,
                                               npu::request_template_vars(ordered), e.bos_text, e.eos_text);
        } else {
            prompt = chat ? chatml(body.at("messages"), plan.prompt) : body.at("prompt").get<std::string>();
        }
        split_reasoning = chat && plan.split;
        think_opened = plan.start_inside;
        plan_prompt = plan.prompt;
    } catch (const std::exception& ex) {
        res.status = 400;
        res.set_content(json{{"error", {{"message", std::string("bad request: ") + ex.what()}}}}.dump(), "application/json");
        return;
    }
    npu::GenerateOptions opt;
    opt.max_tokens = body.value("max_completion_tokens", body.value("max_tokens", 1024));
    opt.repetition_penalty = *penalty;
    const bool stream = body.value("stream", false);
    // stream_options.include_usage: a last chunk with no choices carries the usage, as OpenAI's.
    const bool stream_usage = stream && body.contains("stream_options") && body["stream_options"].is_object() &&
                              body["stream_options"].value("include_usage", false);
    const std::string id = now_id(chat ? "chatcmpl-" : "cmpl-");
    const long created = long(std::chrono::duration_cast<std::chrono::seconds>(
                                  std::chrono::system_clock::now().time_since_epoch()).count());
    const std::string object = chat ? (stream ? "chat.completion.chunk" : "chat.completion") : "text_completion";

    // A prompt this long cannot fit the context whatever it tokenizes to.
    if (prompt.size() > size_t(e.max_context) * 16) {
        res.status = 400;
        res.set_content(R"({"error":{"message":"prompt longer than the context"}})", "application/json");
        return;
    }
    auto run = [&e, prompt, opt, rb, budget_on, eff_tokens, budget_message, think_opened, plan_prompt](
                   const std::function<bool(const std::string&)>& on_text,
                   const std::function<void()>& on_queue, int wait_ms) mutable {
        // The tokenizer is const and keeps no per-call state, so it runs before the lock.
        const auto ids = e.tok->encode(prompt);
        if (ids.empty()) throw std::runtime_error("empty prompt");
        const int room = e.max_context - int(ids.size());
        if (room < 1) throw std::runtime_error("prompt longer than the context");
        if (!wait_for_device(e.mu, wait_ms, on_queue))
            throw DeviceBusy(e.mu.capacity() == 1 ? "the NPU is busy with another request"
                                                  : "the NPU is busy with " + std::to_string(e.mu.capacity()) +
                                                        " other requests");
        std::unique_lock<DeviceSlots> lock(e.mu, std::adopt_lock);
        opt.max_tokens = std::min(opt.max_tokens, room);
        std::string pending;
        // Reasoning budget, when the request asked for one: Q4NX packs use Qwen's <think> tags (ThinkSplit's pair);
        // the forced tokens are the optional message + the model's own closing tag, emitted instead of sampling so
        // they enter the context and the answer continues after them, as the vendored sampler does.
        std::unique_ptr<onebit::ReasoningBudget> budget;
        if (budget_on) {
            budget = std::make_unique<onebit::ReasoningBudget>(onebit::make_reasoning_budget(
                int(std::min<long long>(eff_tokens, 0x7fffffffLL)), "<think>", "</think>", budget_message,
                [&e](const std::string& s) { return e.tok->encode(s); }, think_opened,
                !think_opened && plan_prompt == ThinkPrompt::empty_block));
        }
        opt.on_force = [&](int, int & tok) {
            if (budget && budget->forcing()) {
                tok = budget->next_forced();
                return true;
            }
            return false;
        };
        opt.on_token = [&](int t) {
            const std::string piece = e.tok->decode(t);
            if (budget) budget->accept(t, piece);
            pending += piece;
            const size_t n = complete_utf8(pending);
            if (n == 0) return true;
            const std::string out = pending.substr(0, n);
            pending.erase(0, n);
            return on_text(out);
        };
        size_t reused = 0;
        std::string cache;
        auto r = e.generate(ids, opt, reused, cache);
        if (!pending.empty()) on_text(pending);
        return std::make_tuple(r, ids.size(), reused, cache);
    };
    // By value: for a stream, httplib calls the content provider after this
    // handler has returned.
    auto chunk = [id, object, created, model = e.id, chat](const std::string& text, const json& finish,
                                                           bool reasoning = false) {
        json c{{"id", id}, {"object", object}, {"created", created}, {"model", model}};
        c["choices"] = json::array({chat ? json{{"index", 0},
                                                {"delta", {{reasoning ? "reasoning_content" : "content", text}}},
                                                {"finish_reason", finish}}
                                         : json{{"index", 0}, {"text", text}, {"finish_reason", finish}}});
        return "data: " + c.dump() + "\n\n";
    };

    // engine#2111: a chat reply also says how many completion tokens were reasoning (OpenAI's
    // completion_tokens_details.reasoning_tokens), so content "" with finish_reason "length" can be told apart from a
    // model that said nothing: the budget ran out inside the thinking block. Counted over the generated ids (the end
    // token excluded, as completion_tokens excludes it) with this route's own splitter; 0 when nothing is split.
    auto usage = [&e, chat, split_reasoning, think_opened](const npu::GenerateResult& r, size_t n_prompt, size_t n_cached) {
        const size_t completion = r.tokens.size() - (r.stopped_at_eos ? 1 : 0);
        json u{{"prompt_tokens", n_prompt},
               {"completion_tokens", completion},
               {"total_tokens", n_prompt + completion},
               {"prompt_tokens_details", {{"cached_tokens", n_cached}}}};
        if (chat) {
            int reasoning = 0;
            if (split_reasoning) {
                std::vector<std::string> pieces;
                pieces.reserve(completion);
                for (size_t i = 0; i < completion; ++i) pieces.push_back(e.tok->decode(r.tokens[i]));
                reasoning = think_reasoning_tokens(pieces, think_opened);
            }
            u["completion_tokens_details"] = {{"reasoning_tokens", reasoning}};
        }
        return u;
    };
    auto timings = [](const npu::GenerateResult& r, const std::string& cache) {
        json t{{"prompt_ms", r.prefill_ms},
               {"predicted_ms", r.decode_ms},
               {"predicted_per_second", r.tokens.empty() ? 0.0 : 1000.0 * double(r.tokens.size()) / r.decode_ms}};
        if (!cache.empty()) t["cache"] = cache;
        return t;
    };

    if (stream) {
        res.set_chunked_content_provider("text/event-stream", [run, chunk, usage, timings, stream_usage, id, object, created,
                                                               split_reasoning, think_opened, on_run_failed,
                                                               queue_ms = e.queue_ms,
                                                               model = e.id](size_t, httplib::DataSink& sink) mutable {
            try {
                ThinkSplit split(think_opened);
                bool ok = true;
                auto emit = [&](bool reasoning, const std::string& t) {
                    const std::string c = chunk(t, nullptr, reasoning);
                    ok = ok && sink.write(c.data(), c.size());
                };
                // The 200 and the SSE headers are already on the wire, so a request that has to queue says so:
                // an empty content delta every second is inert for an OpenAI client and for the appliance page
                // (which only counts a chunk it can print), and it keeps a proxy's no-data timer from firing
                // while the device finishes the previous generation (engine#911, engine#1024).
                auto queued = [&] {
                    const std::string c = chunk("", nullptr);
                    sink.write(c.data(), c.size());
                };
                auto [r, n_prompt, n_cached, cache] = run([&](const std::string& t) {
                    if (split_reasoning) split.feed(t, emit);
                    else emit(false, t);
                    return ok;
                }, queued, queue_ms);
                if (split_reasoning) split.flush(emit);
                std::string end = chunk("", r.stopped_at_eos ? "stop" : "length");
                if (stream_usage) {
                    const json u{{"id", id},       {"object", object},
                                 {"created", created}, {"model", model},
                                 {"choices", json::array()}, {"usage", usage(r, n_prompt, n_cached)},
                                 {"timings", timings(r, cache)}};
                    end += "data: " + u.dump() + "\n\n";
                }
                end += "data: [DONE]\n\n";
                sink.write(end.data(), end.size());
            } catch (const std::exception& ex) {
                // The 200 and the SSE headers are already on the wire, so an error event inside the stream is all the
                // client can be told. The server's own stderr is where the appliance keeps its evidence, and without
                // this line a failed generation left "200 OK" behind and no reason at all (c21 board 2026-11-04:
                // "code 614, state 8" reached the page, nothing reached /data/logs).
                std::fprintf(stderr, "1bit unified: the generation failed after the stream started: %s\n", ex.what());
                const std::string err = "data: " + json{{"error", {{"message", ex.what()}}}}.dump() + "\n\n";
                sink.write(err.data(), err.size());
                // A stream that ends without [DONE] is what Lemonade reports as a hung backend, so every
                // refusal closes the stream properly, whatever ended it.
                const std::string done = "data: [DONE]\n\n";
                sink.write(done.data(), done.size());
                if (npu_run_failed(ex.what())) on_run_failed(ex.what());
            }
            sink.done();
            return true;
        });
        return;
    }
    try {
        std::string text, reasoning;
        ThinkSplit split(think_opened);
        auto emit = [&](bool r, const std::string& t) { (r ? reasoning : text) += t; };
        auto [r, n_prompt, n_cached, cache] = run([&](const std::string& t) {
            if (split_reasoning) split.feed(t, emit);
            else text += t;
            return true;
        }, nullptr, e.queue_ms_plain);
        if (split_reasoning) split.flush(emit);
        json out{{"id", id}, {"object", object}, {"created", created}, {"model", e.id}};
        const char* finish = r.stopped_at_eos ? "stop" : "length";
        json message{{"role", "assistant"}, {"content", text}};
        if (!reasoning.empty()) message["reasoning_content"] = reasoning;
        out["choices"] = json::array({chat ? json{{"index", 0}, {"message", message}, {"finish_reason", finish}}
                                           : json{{"index", 0}, {"text", text}, {"finish_reason", finish}}});
        out["usage"] = usage(r, n_prompt, n_cached);
        out["timings"] = timings(r, cache);
        res.set_content(out.dump(), "application/json");
    } catch (const DeviceBusy& ex) {
        res.status = 503;
        res.set_header("Retry-After", "1");
        res.set_content(json{{"error", {{"message", ex.what()}, {"type", "device_busy"}}}}.dump(),
                        "application/json");
    } catch (const std::exception& ex) {
        res.status = 500;
        res.set_content(json{{"error", {{"message", ex.what()}}}}.dump(), "application/json");
        if (npu_run_failed(ex.what())) on_run_failed(ex.what());
    }
}

}  // namespace

std::string npu_kernel_dir(const std::string& model_dir) { return model_dir + "/npu"; }

namespace {

bool has_lane_kernels(const std::string& dir) {
    namespace fs = std::filesystem;
    for (const char* f : {"npu/layer_ctx1.elf", "npu/layer_ctx2.elf", "npu/layer_ctx17.elf", "npu/lmhead.elf", "npu/layer.pdi"})
        if (!fs::exists(fs::path(dir) / f)) return false;
    return true;
}

bool has_model_files(const std::string& dir) {
    namespace fs = std::filesystem;
    for (const char* f : {"model.q4nx", "config.json", "tokenizer.json"})
        if (!fs::exists(fs::path(dir) / f)) return false;
    return true;
}

}  // namespace

std::string npu_model_problem(const std::string& dir, const npu::PrivateOptions& opts) {
    if (!has_model_files(dir)) return dir + " is not an NPU model directory (model.q4nx, config.json, tokenizer.json)";
    std::string why;
    if (npu::route_for(dir, opts, &why)) return "";
    if (!why.empty()) return dir + ": " + why;
    // no route, or an optional one declined: the fast lane's directory
    if (const std::string missing = npu::private_route_missing(npu::model_type_of(dir)); !missing.empty())
        return dir + ": " + missing;
    if (!has_lane_kernels(dir)) return dir + " is not an NPU model directory (the fast lane needs npu/)";
    return "";
}

NpuModel npu_model_kind(const std::string& dir, const npu::PrivateOptions& opts) {
    if (!npu_model_problem(dir, opts).empty()) return NpuModel::None;
    std::string why;
    return npu::route_for(dir, opts, &why) ? NpuModel::Private : NpuModel::Lane;
}

bool is_npu_model_dir(const std::string& dir, const npu::PrivateOptions& opts) {
    return npu_model_kind(dir, opts) != NpuModel::None;
}

int run_unified(int argc, char** argv) {
    std::string model_dir, host = "127.0.0.1", alias;
    int port = 8000, queue_ms = 300000, queue_ms_plain = 5000, load_queue_ms = 45000, reasoning_budget = -1;
    npu::PrivateOptions opts;
    auto parse_budget = [](const std::string& v) -> int {
        try {
            size_t pos = 0;
            const long long n = std::stoll(v, &pos);
            if (pos == v.size() && n >= -1 && n <= 0x7fffffffLL) return int(n);
        } catch (...) {}
        throw std::runtime_error("--reasoning-budget takes -1 (no default/unrestricted), 0 (close the thinking block "
                                 "at once) or N > 0 tokens, not '" + v + "'");
    };
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "-m" || a == "--model") model_dir = next();
        else if (a == "-p" || a == "--port") port = std::stoi(next());
        else if (a == "--host") host = next();
        else if (a == "--alias") alias = next();
        else if (a == "--opt") npu::parse_private_option(next(), opts);
        else if (a == "--queue-ms") queue_ms = std::stoi(next());
        else if (a == "--queue-ms-plain") queue_ms_plain = std::stoi(next());
        else if (a == "--load-queue-ms") load_queue_ms = std::stoi(next());
        else if (a == "--reasoning-budget") reasoning_budget = parse_budget(next());
        else if (a.rfind("--reasoning-budget=", 0) == 0)
            reasoning_budget = parse_budget(a.substr(std::string("--reasoning-budget=").size()));
        else if (a == "--help" || a == "-h") {
            std::printf("usage: 1bit unified -m <model dir> [-p 8000] [--host 127.0.0.1] [--alias NAME]\n"
                        "                    [--opt KEY=VALUE ...]\n"
                        "  <model dir> holds model.q4nx, config.json, tokenizer.json, and for the fast lane\n"
                        "              npu/ (its kernels); a model a private route serves needs no npu/\n"
                        "  --queue-ms N a streamed request waits at most N ms for the device before 503\n"
                        "              (default 300000, a full generation; 0 refuses at once)\n"
                        "  --queue-ms-plain N the same for a non-streamed request, which cannot be told it is\n"
                        "              queueing, so it keeps a short bound (default 5000)\n"
                        "  --load-queue-ms N a load refused because another client holds the NPU array waits at\n"
                        "              most N ms for it to free before the driver is called dead (default 45000;\n"
                        "              0 refuses at once). The refusal shares code 102 with a dead array, and only\n"
                        "              time tells them apart (engine #1085, a per-client partition)\n"
                        "  --opt       an option for a private route (docs/npu.md, \"Private routes\")\n"
                        "  --reasoning-budget N  default thinking budget for chat requests without the field\n"
                        "              (-1 no default/unrestricted, 0 close at once, N > 0 tokens; a request\n"
                        "              field 0/N overrides it, a request -1 means use this default)\n");
            return 0;
        } else throw std::runtime_error("unknown option " + a);
    }
    if (queue_ms < 0) throw std::runtime_error("--queue-ms takes 0 (refuse at once) or more, not " +
                                               std::to_string(queue_ms));
    if (queue_ms_plain < 0) throw std::runtime_error("--queue-ms-plain takes 0 (refuse at once) or more, not " +
                                                     std::to_string(queue_ms_plain));
    if (load_queue_ms < 0) throw std::runtime_error("--load-queue-ms takes 0 (refuse at once) or more, not " +
                                                    std::to_string(load_queue_ms));
    if (model_dir.empty()) throw std::runtime_error("-m <model dir> is required");
    // Lemonade hands over the checkpoint path, which may name the container file.
    if (std::filesystem::is_regular_file(model_dir)) model_dir = std::filesystem::path(model_dir).parent_path().string();

    Engine e;
    e.queue_ms = queue_ms;
    e.queue_ms_plain = queue_ms_plain;
    e.reasoning_budget = reasoning_budget;
    e.id = alias.empty() ? std::filesystem::path(model_dir).filename().string() : alias;
    httplib::Server srv;
    install_request_guard(srv, host);  // Host / Origin (app/http_guard.h)
    std::atomic<bool> ready{false};
    // A failed NPU runlist leaves this process's context dead and no later request can heal it (measured on
    // the c22 board: every request after the first 614 got 614 and TDR'd the array again, while a fresh
    // process on the same device answered 200). Answer the failing request, stop accepting, and exit
    // non-zero: Lemonade's BackendWatchdog then starts a fresh backend on the power-cycled array, which is
    // the same contract serve has for a backend that lost its device (app/serve_watchdog.h).
    std::atomic<bool> run_failed{false};
    auto on_run_failed = [&srv, &run_failed](const std::string& what) {
        if (run_failed.exchange(true)) return;
        std::fprintf(stderr, "1bit unified: the NPU's run did not complete (%s); exiting 1 so the backend is reloaded\n",
                     what.c_str());
        srv.stop();  // only the listening socket: this response still goes out, and the workers are joined
    };
    // /health must never take e.mu or touch the device: Lemonade's BackendWatchdog probes it with a
    // 2 s timeout while a request is ACTIVE, and three consecutive failures reset the backend (kill +
    // reload), i.e. they would end a healthy turn. Measured under a 512-token generation in flight:
    // 200 in 0.3-1.0 ms on six consecutive probes, while a chat request in the same window got 503.
    srv.Get("/v1/health", [&](const httplib::Request&, httplib::Response& res) {
        res.status = ready ? 200 : 503;
        res.set_content(json{{"status", ready ? "ok" : "loading"}, {"model", e.id}, {"device", "npu"}}.dump(),
                        "application/json");
    });
    srv.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        res.status = ready ? 200 : 503;
        res.set_content(json{{"status", ready ? "ok" : "loading"}, {"model", e.id}, {"device", "npu"}}.dump(),
                        "application/json");
    });
    srv.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(json{{"object", "list"}, {"data", json::array({{{"id", e.id}, {"object", "model"}, {"owned_by", "1bit"}}})}}.dump(),
                        "application/json");
    });
    srv.Post("/v1/chat/completions", [&](const httplib::Request& q, httplib::Response& r) {
        if (!ready) { r.status = 503; return; }
        handle_generate(e, q, r, true, on_run_failed);
    });
    srv.Post("/v1/completions", [&](const httplib::Request& q, httplib::Response& r) {
        if (!ready) { r.status = 503; return; }
        handle_generate(e, q, r, false, on_run_failed);
    });
    // Who may have the NPU (app/npu_device_lock.h, engine#612).  This route had no cross-process lock while
    // `forward-serve` took one, and it is the SHIPPED front door: `1bit serve -m <q4nx dir> --device npu` lands
    // here, and so does the payload's Lemonade backend.  Two such processes then dispatch at the same instant, which
    // is the measured wedge: two serves, both `code 614 ... state 8, run 0 of 28`, one TDR (DPU PC 0xffffffff) and
    // hwctx_num = 2 (evidence hrx-study/evidence/fabric/npu-longctx/two-client-20261105-034608, engine#1051).
    // Exclusive, like every other route: a second backend waits HERE -- it does not dispatch on a live context -- and
    // takes the device when this one exits, which a failed run makes it do (the exit-1 path above).  Taking it before
    // the model is opened matters: opening a context is the other half of what the lock is protecting.  The fd stays
    // open for the life of the process; closing it, or exiting, releases the lock.
    const int lock_fd = std::getenv("NPU_NO_DEVICE_LOCK") ? -1 : take_npu_device_lock(1);
    (void)lock_fd;
    if (!srv.bind_to_port(host, port)) throw std::runtime_error("cannot listen on " + host + ":" + std::to_string(port));
    // Serve /v1/health (503 until ready) while the model loads.
    std::thread listener([&] { srv.listen_after_bind(); });
    struct Stop {
        httplib::Server& s;
        std::thread& t;
        ~Stop() {
            if (t.joinable()) {
                s.stop();
                t.join();
            }
        }
    } stop{srv, listener};

    std::fprintf(stderr, "1bit unified: loading %s on the NPU\n", model_dir.c_str());
    const auto t0 = std::chrono::steady_clock::now();
    if (const std::string why = npu_model_problem(model_dir, opts); !why.empty()) throw std::runtime_error(why);
    const NpuModel kind = npu_model_kind(model_dir, opts);
    // A context refused because another client owns the array waits this long before it is called dead
    // (engine #1085 / decision 2026-11-05 item 2: code 102 is the same for "busy" and "dead", so we queue).
    onebit::LoadRetryPolicy load_policy;
    load_policy.refusal_window_s = load_queue_ms / 1000.0;
    e.model = std::make_unique<npu::Model>(model_dir);
    e.tok = std::make_unique<npu::Tokenizer>(model_dir + "/tokenizer.json");
    // engine#3193: the container's template (config.json's chat_template, chat_template.jinja, tokenizer_config), the
    // same loader and renderer the per-op forward uses, so both routes ask the model the same question.
    e.tmpl = npu::load_chat_template(model_dir);
    // engine#3193: the bos/eos STRINGS the template renders ({{ bos_token }}/{{ eos_token }}), taken the way
    // `1bit forward-serve` takes them -- config.json's bos_token_id, else tokenizer_config.json's bos_token text. A hard
    // "" here was wrong for the Qwen3-0.6B pack (bos_token_id 151643): it flipped p3 from 391 to 409 on the release
    // gate, which is a prompt difference the per-op route does not have.
    {
        int bos = -1, eos = -1;
        if (const auto cfg = npu::read_json_or_null(model_dir + "/config.json"); cfg.is_object()) {
            // engine#3937: `json::value(key, -1)` throws `type must be number, but is array` on the list form, and the
            // importer writes `eos_token_id` as a list for every container it writes (`[151645]`), so this is where a
            // serve on an imported container died at load. A list answers -1, and the tokenizer_config.json fallback
            // below then names the token the template renders (Llama-3.2's list is [128001, 128008, 128009] and the
            // token it renders is the last one, <|eot_id|>, so taking the first element would be a wrong prompt).
            bos = npu::token_id_scalar(cfg, "bos_token_id");
            eos = npu::token_id_scalar(cfg, "eos_token_id");
        }
        const nlohmann::json tc = npu::read_json_or_null(model_dir + "/tokenizer_config.json");
        if (bos < 0 || eos < 0) {
            const std::string bt = npu::special_token_text(tc, "bos_token");
            const std::string et = npu::special_token_text(tc, "eos_token");
            if (bos < 0 && !bt.empty()) bos = e.tok->token_id(bt);
            if (eos < 0 && !et.empty()) eos = e.tok->token_id(et);
        }
        if (bos >= 0) e.bos_text = e.tok->decode(bos);
        if (eos >= 0) e.eos_text = e.tok->decode(eos);
    }
    std::fprintf(stderr, "1bit unified: template sha256=%s (%s)\n",
                 e.tmpl.sha256.empty() ? "none" : e.tmpl.sha256.c_str(),
                 e.tmpl.present() ? e.tmpl.source.c_str() : "no template: the chat route renders ChatML");
    if (kind == NpuModel::Private) {
        std::string why;
        if (e.reasoning_budget >= 0)
            throw std::runtime_error("--reasoning-budget: the private NPU route's session cannot force tokens (it has "
                                     "no place to put the closing think tag), so a CLI default would be silently "
                                     "ignored; drop --reasoning-budget");
        const npu::PrivateRoute* rp = npu::route_for(model_dir, opts, &why);
        if (!rp) throw std::runtime_error(model_dir + ": the private route no longer serves it" + (why.empty() ? "" : ": " + why));
        const npu::PrivateRoute& route = *rp;
        // Engine #1010: a load that starts right after an evict can hit the previous backend's hardware context still
        // being torn down. Retry briefly (and log each reason) instead of exiting 1 inside 100 ms with nothing to say.
        open_with_retry(load_policy, "opening the private route's NPU context",
                        [&] { e.priv = route.open(*e.model, *e.tok, model_dir, opts); });
        e.max_context = e.priv->max_context();
        // engine#3318: a route whose session serves several requests at once admits that many (before `ready`, so no
        // request has been admitted at the old capacity).
        e.mu.set_capacity(std::max(1, e.priv->max_concurrent()));
        e.default_penalty = e.priv->default_repetition_penalty();
        e.open_think = e.priv->opens_think();
        e.think_tmpl = think_template_of(read_chat_template(model_dir));
        if (e.think_tmpl.known && !e.think_tmpl.has_switch)
            std::fprintf(stderr, "1bit unified: the chat template has no enable_thinking switch%s; enable_thinking false %s\n",
                         e.think_tmpl.opens_think ? " and opens <think> itself" : "",
                         e.think_tmpl.opens_think ? "is served as thinking on" :
                         e.think_tmpl.mentions_think ? "keeps the empty block" : "adds nothing to the prompt");
        std::fprintf(stderr, "1bit unified: on the private route %s%s%s\n", route.name.c_str(),
                     e.priv->describe().empty() ? "" : ": ", e.priv->describe().c_str());
    } else {
        const std::string type = e.model->dims().model_type;
        if (type != "qwen3" && type != "qwen2")
            throw std::runtime_error("model_type '" + type + "': the fast lane serves the Qwen2/Qwen3 layer kernel only");
        open_with_retry(load_policy, "opening the layer lane's NPU context",
                        [&] { e.lane = std::make_unique<npu::Lane>(*e.model, npu_kernel_dir(model_dir)); });
    }
    ready = true;
    std::fprintf(stderr, "1bit unified: %s ready in %.0f ms on %s:%d\n", e.id.c_str(),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), host.c_str(),
                 port);
    listener.join();
    return run_failed ? 1 : 0;
}

}  // namespace onebit
